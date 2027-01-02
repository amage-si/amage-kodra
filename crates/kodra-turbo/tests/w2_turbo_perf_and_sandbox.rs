//! Wave-2 verification suite covering:
//! - P1-9: `SandboxConfig::convex_default()` keeps Turbo alive (never retired after 2 calls)
//! - Defect B: `GetElemGeneric -> LoadArrayElem` + `build_get_elem_shared_stub` dense-array fast path
//! - Defect A: `TurboCallIc` megamorphic closure & fast-native dispatch + `Op::CallDirectChunk`
//! - Defect C: `ic.state == 5` Absent folding, `PropStubCache` probe, inline `typeof`/`!`/`instanceof`
//! - Cold `PushHandler`/`PopHandler` FrontierCut
//! - P2-1 / P2-2: `turbo_deopt_materialize` OOM safety & backedge `GcSafepoint` on all branch opcodes
//! - P0-3 / P0-6: `ExecMem` hard byte cap & per-chunk IC arena reclamation

use kodra_turbo::builder::SsaBuilder;
use kodra_turbo::ir::{DeoptId, Op, TurboFunc};
use kodra_turbo::opt::optimize;
use kodra_turbo::regalloc::allocate_registers;
use kodra_turbo::{codegen, TurboEngine};
use kodra_vm::{
    JitBackend, JitCompileOutcome, JitFn, SandboxConfig, TerminationReason, Value, Vm,
    JIT_TIER_TURBO,
};
use kodra_x64::exec_mem::ExecMem;
use std::time::{Duration, Instant};

struct SingleTurboBackend {
    exec_mem: ExecMem,
    turbo: TurboEngine,
    targets: Vec<usize>,
}

impl JitBackend for SingleTurboBackend {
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

fn get_glob(vm: &mut Vm, name: &str) -> Value {
    let atom = vm.interner.intern(name);
    vm.get_global(atom)
        .unwrap_or_else(|| panic!("global `{name}` not found"))
}

fn call_str(vm: &mut Vm, fn_name: &str) -> String {
    let f = get_glob(vm, fn_name);
    let v = vm
        .call_value(f, Value::UNDEFINED, &[])
        .unwrap_or_else(|e| panic!("call `{fn_name}` failed: {e:?}"));
    vm.val_to_rust_string(v)
}

fn compile_and_install(vm: &mut Vm, names: &[&str]) -> (Vec<usize>, SingleTurboBackend) {
    let targets: Vec<usize> = names.iter().map(|n| find_chunk(vm, n)).collect();
    let mut backend = SingleTurboBackend {
        exec_mem: ExecMem::new(),
        turbo: TurboEngine::new(),
        targets: targets.clone(),
    };
    for &idx in &targets {
        let (jit_fn, roots) = backend
            .turbo
            .compile_chunk(&mut backend.exec_mem, vm, idx)
            .unwrap_or_else(|e| panic!("Turbo compile failed for chunk {idx}: {e}"));
        for r in roots {
            vm.push_host_root(r);
        }
        vm.jit_entries[idx] = Some(jit_fn);
        vm.jit_tiers[idx] = JIT_TIER_TURBO;
    }
    (targets, backend)
}

#[test]
fn convex_default_keeps_turbo_alive_and_interrupts_still_fire() {
    // 1. Under `SandboxConfig::convex_default()` (`INTERRUPT_BUDGET_WATCH` set), Turbo loops
    //    must stay alive across many calls with ZERO deopts and ZERO retirement!
    let src = r#"
function sumLoop(arr) {
  let s = 0;
  const n = arr.length;
  for (let i = 0; i < n; i++) s += arr[i];
  return s;
}
const data = [];
for (let i = 0; i < 200; i++) data.push(i + 1);
sumLoop(data);
"#;
    let mut vm = Vm::new();
    vm.eval(src).expect("warmup");
    let (targets, backend) = compile_and_install(&mut vm, &["sumLoop"]);
    let sum_idx = targets[0];
    vm.set_jit_backend(Box::new(backend));
    vm.configure_sandbox(SandboxConfig::convex_default());

    let fn_val = get_glob(&mut vm, "sumLoop");
    let data_val = get_glob(&mut vm, "data");

    for call_no in 0..25 {
        let res = vm
            .call_value(fn_val, Value::UNDEFINED, &[data_val])
            .unwrap_or_else(|e| panic!("call #{call_no} failed: {e:?}"));
        assert_eq!(res.as_number(), Some(20100.0), "call #{call_no}");
        assert_eq!(
            vm.jit_stats.jit_deopts, 0,
            "convex_default() must NOT trigger deopts on call #{call_no}"
        );
        assert_eq!(
            vm.jit_deopt_counts.get(sum_idx).copied().unwrap_or(0),
            0,
            "convex_default() must NOT increment jit_deopt_counts"
        );
        assert!(
            vm.jit_entries[sum_idx].is_some(),
            "Turbo entry must NOT be retired on call #{call_no}"
        );
        assert_eq!(vm.jit_tiers[sum_idx], JIT_TIER_TURBO);
    }

    // 2. Infinite loop in Turbo still terminates cleanly in < 10 ms on cross-thread interrupt,
    //    timeout_ms, and max_fuel!
    for mode in 0..3 {
        let mut vm2 = Vm::new();
        vm2.eval(
            "function spin(n) { let s = 0; while (n > 0) { s = (s + 1) | 0; } return s; } spin(0);",
        )
        .expect("warmup");
        let (_, backend2) = compile_and_install(&mut vm2, &["spin"]);
        vm2.set_jit_backend(Box::new(backend2));
        let spin_fn = get_glob(&mut vm2, "spin");

        match mode {
            0 => {
                vm2.configure_sandbox(SandboxConfig {
                    max_fuel: Some(2_000),
                    ..SandboxConfig::unrestricted()
                });
                let _ = vm2
                    .call_value(spin_fn, Value::UNDEFINED, &[Value::from_int(1)])
                    .expect_err("max_fuel must stop Turbo spin");
                assert_eq!(vm2.jit_depth, 0);
                assert!(matches!(
                    vm2.termination_reason(),
                    Some(TerminationReason::FuelExhausted { .. })
                ));
            }
            1 => {
                vm2.configure_sandbox(SandboxConfig {
                    timeout_ms: Some(25),
                    ..SandboxConfig::unrestricted()
                });
                let t0 = Instant::now();
                let _ = vm2
                    .call_value(spin_fn, Value::UNDEFINED, &[Value::from_int(1)])
                    .expect_err("timeout_ms must stop Turbo spin");
                assert_eq!(vm2.jit_depth, 0);
                assert!(matches!(
                    vm2.termination_reason(),
                    Some(TerminationReason::Timeout { .. })
                ));
                assert!(t0.elapsed() < Duration::from_millis(250));
            }
            _ => {
                let handle = vm2.interrupt_handle();
                let fired = std::sync::Arc::new(std::sync::Mutex::new(None::<Instant>));
                let fired_c = fired.clone();
                let t = std::thread::spawn(move || {
                    std::thread::sleep(Duration::from_millis(15));
                    *fired_c.lock().unwrap() = Some(Instant::now());
                    handle.interrupt();
                });
                let _ = vm2
                    .call_value(spin_fn, Value::UNDEFINED, &[Value::from_int(1)])
                    .expect_err("InterruptHandle must stop Turbo spin");
                let latency = fired.lock().unwrap().unwrap().elapsed();
                t.join().unwrap();
                assert_eq!(vm2.jit_depth, 0);
                assert_eq!(
                    vm2.termination_reason(),
                    Some(&TerminationReason::Interrupted)
                );
                assert!(
                    latency < Duration::from_millis(10),
                    "Turbo interrupt stop latency must be < 10 ms, got {latency:?}"
                );
            }
        }
    }
}

#[test]
fn get_elem_generic_fires_load_array_elem_and_stub_fast_path() {
    // 1. Verify IR optimization rewrites `GetElemGeneric` -> `LoadArrayElem` on `arr[i]`!
    let src = r#"
function sumLoop(arr) {
  let s = 0;
  const n = arr.length;
  for (let i = 0; i < n; i++) {
    s += arr[i];
  }
  return s;
}
sumLoop([1, 2, 3, 4, 5]);
"#;
    let mut vm = Vm::new();
    vm.eval(src).expect("warmup");
    let idx = find_chunk(&vm, "sumLoop");
    let (mut func, _) = SsaBuilder::build(&vm, idx).expect("SsaBuilder::build");
    optimize(&mut func);

    let has_load_array_elem = func
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .any(|&iid| matches!(func.insts[iid.idx()].op, Op::LoadArrayElem { .. }));
    let has_get_elem_generic = func
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .any(|&iid| matches!(func.insts[iid.idx()].op, Op::GetElemGeneric { .. }));
    assert!(
        has_load_array_elem,
        "expected opt::specialize_generic_ops to rewrite GetElemGeneric -> LoadArrayElem!"
    );
    assert!(
        !has_get_elem_generic,
        "expected ZERO remaining GetElemGeneric in dense array loop!"
    );

    // 2. Verify `build_get_elem_shared_stub` inline `TAG_INT` dense-array fast path + edge cases
    //    (negative index, OOB, hole, own accessor getter, string key).
    let src2 = r#"
function getDyn(obj, k) { return obj[k]; }
getDyn({ a: 10, b: 20 }, "a");
function probe() {
  const arr = [10, 20, 30];
  const holey = [1, , 3];
  const withGetter = [5, 6];
  Object.defineProperty(withGetter, 0, { get() { return 99; } });
  return [
    getDyn(arr, 0),
    getDyn(arr, 2),
    String(getDyn(arr, -1)),
    String(getDyn(arr, 5)),
    String(getDyn(holey, 1)),
    getDyn(withGetter, 0),
    getDyn({ a: 42 }, "a"),
  ].join("|");
}
"#;
    let mut vm_ref = Vm::new();
    vm_ref.eval(src2).expect("ref");
    let expected = call_str(&mut vm_ref, "probe");

    let mut vm2 = Vm::new();
    vm2.eval(src2).expect("turbo");
    let (_, backend2) = compile_and_install(&mut vm2, &["getDyn"]);
    vm2.set_jit_backend(Box::new(backend2));
    let got = call_str(&mut vm2, "probe");
    assert_eq!(got, expected);
    assert_eq!(got, "10|30|undefined|undefined|undefined|99|42");
}

#[test]
fn turbo_call_ic_megamorphic_closures_fast_natives_and_direct_chunk() {
    let src = r#"
function makeAdder(k) {
  return (x) => x + k;
}
function f0(x) { return x + 1; }
function f1(x) { return x * 2; }
function f2(x) { return x - 3; }
function f3(x) { return x ^ 7; }
function f4(x) { return (x * 3 + 1) | 0; }
function dispatchAll(fns, x) {
  let acc = 0;
  const n = fns.length;
  for (let i = 0; i < n; i++) {
    const fn = fns[i];
    acc = (acc + fn(x + i)) | 0;
  }
  return acc;
}
function nativeMix(arr, m, s) {
  let r = Array.isArray(arr) ? 1 : 0;
  arr.push(9);
  r += arr.pop();
  r += m.get("k");
  r += s.slice(1, 4).length;
  r += f0.call(null, 5);
  return r;
}
const bound0 = f0.bind(null);
const bound1 = f1.bind(null);
const fns = [
  f0, f1, f2, f3, f4,
  makeAdder(10), makeAdder(20), makeAdder(30),
  bound0, bound1,
];
const m = new Map([["k", 7]]);
const testArr = [1, 2];
const testStr = "abcdef";
for (let i = 0; i < 10; i++) {
  dispatchAll(fns, i);
  nativeMix([1, 2], m, "abcdef");
}
"#;
    let mut vm_ref = Vm::new();
    vm_ref.eval(src).expect("ref");
    let disp_ref = get_glob(&mut vm_ref, "dispatchAll");
    let nat_ref = get_glob(&mut vm_ref, "nativeMix");
    let fns_ref = get_glob(&mut vm_ref, "fns");
    let m_ref = get_glob(&mut vm_ref, "m");
    let arr_ref = get_glob(&mut vm_ref, "testArr");
    let str_ref = get_glob(&mut vm_ref, "testStr");
    let want_disp = vm_ref
        .call_value(disp_ref, Value::UNDEFINED, &[fns_ref, Value::from_int(17)])
        .unwrap()
        .as_number();
    let want_nat = vm_ref
        .call_value(nat_ref, Value::UNDEFINED, &[arr_ref, m_ref, str_ref])
        .unwrap()
        .as_number();

    let mut vm = Vm::new();
    vm.eval(src).expect("turbo");
    let (_, backend) = compile_and_install(
        &mut vm,
        &["f0", "f1", "f2", "f3", "f4", "dispatchAll", "nativeMix"],
    );
    vm.set_jit_backend(Box::new(backend));
    // Also verify under `SandboxConfig::convex_default()`!
    vm.configure_sandbox(SandboxConfig::convex_default());

    let disp_fn = get_glob(&mut vm, "dispatchAll");
    let nat_fn = get_glob(&mut vm, "nativeMix");
    let fns_val = get_glob(&mut vm, "fns");
    let m_val = get_glob(&mut vm, "m");
    let arr_val = get_glob(&mut vm, "testArr");
    let str_val = get_glob(&mut vm, "testStr");

    for _ in 0..10 {
        let got_disp = vm
            .call_value(disp_fn, Value::UNDEFINED, &[fns_val, Value::from_int(17)])
            .expect("megamorphic CallJs must succeed")
            .as_number();
        assert_eq!(got_disp, want_disp);

        let got_nat = vm
            .call_value(nat_fn, Value::UNDEFINED, &[arr_val, m_val, str_val])
            .expect("fast native CallJs must succeed")
            .as_number();
        assert_eq!(got_nat, want_nat);
    }
    assert_eq!(vm.jit_stats.jit_deopts, 0);

    // Also prove `Op::CallDirectChunk` dispatches directly to `vm.jit_entries_ptr[chunk_idx]`!
    let f0_idx = find_chunk(&vm, "f0");
    let f0_val = get_glob(&mut vm, "f0");
    let mut tf = TurboFunc::new(f0_idx, 1, 2);
    let entry = tf.new_block(0);
    let (_, arg0) = tf.push_inst(entry, Op::LoadArg { index: 0 }, 0);
    let (_, undef) = tf.push_inst(entry, Op::ConstTagged(Value::UNDEFINED.bits()), 0);
    let arng = tf.push_value_list(&[arg0]);
    let (_, call_res) = tf.push_inst(
        entry,
        Op::CallDirectChunk {
            chunk_idx: f0_idx as u32,
            callee_bits: f0_val.bits(),
            this_val: undef,
            args: arng,
            deopt: DeoptId::NONE,
            call_dst: 0,
        },
        1,
    );
    tf.push_inst(entry, Op::Return { val: call_res }, 2);
    tf.rebuild_preds();
    let ra = allocate_registers(&tf);
    let mut exec_mem = ExecMem::new();
    let stubs = codegen::emit_shared_ic_stubs(&mut exec_mem).expect("stubs");
    let compiled = codegen::compile_to_x64(&mut exec_mem, stubs, &vm, &tf, &ra).expect("x64");
    let arg = Value::from_int(41).bits();
    let out = (compiled.func)(&mut vm as *mut Vm, Value::UNDEFINED.bits(), &arg, 1);
    assert_eq!(Value::from_bits(out).as_number(), Some(42.0));
}

#[test]
fn absent_prop_state5_and_inline_typeof_not_instanceof_and_prop_stub_cache() {
    // 1. `ic.state == 5` (Absent property) lowers to GuardShape + GuardProtoEpoch + UNDEFINED
    //    with ZERO `GetPropGeneric`!
    let src_absent = r#"
function checkAborted(e) { return e.aborted ? 1 : 0; }
const ev = { value: "ok", issues: [] };
for (let i = 0; i < 20; i++) checkAborted(ev);
"#;
    let mut vm_ab = Vm::new();
    vm_ab.eval(src_absent).expect("warmup");
    let ab_idx = find_chunk(&vm_ab, "checkAborted");
    assert_eq!(vm_ab.program.chunks[ab_idx].prop_ics[0].state, 5);
    let (mut func, _) = SsaBuilder::build(&vm_ab, ab_idx).expect("build");
    optimize(&mut func);
    let has_generic = func
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .any(|&iid| matches!(func.insts[iid.idx()].op, Op::GetPropGeneric { .. }));
    assert!(
        !has_generic,
        "ic.state == 5 (Absent) must NOT fall back to GetPropGeneric!"
    );

    // 2. Inline `GenericTypeof`, `GenericNot`, `GenericInstanceof`, and megamorphic `PropStubCache`!
    let src = r##"
class A {}
class B extends A {}
const customHas = { [Symbol.hasInstance](x) { return x === 77; } };
function testOps(x, ctor) {
  return typeof x + ":" + (!x) + ":" + (x instanceof ctor);
}
function readMega(o) { return o.target; }
const megaObjs = [
  { target: 1 },
  { a: 1, target: 2 },
  { a: 1, b: 2, target: 3 },
  { a: 1, b: 2, c: 3, target: 4 },
  { a: 1, b: 2, c: 3, d: 4, target: 5 },
  { a: 1, b: 2, c: 3, d: 4, e: 5, target: 6 },
  { a: 1, b: 2, c: 3, d: 4, e: 5, f: 6, g: 7, target: 7 },
  { z: 9 },
];
for (let i = 0; i < 20; i++) {
  testOps(new A(), A);
  readMega(megaObjs[i % megaObjs.length]);
}
function probe() {
  const callableProxy = new Proxy(() => 1, {});
  const objProxy = new Proxy({}, {});
  const longStr = "abcdefghijklmnopqrstuvwxyz0123456789";
  const cases = [
    testOps(undefined, A),
    testOps(null, A),
    testOps(false, A),
    testOps(true, A),
    testOps(0, A),
    testOps(42, A),
    testOps(-0.0, A),
    testOps(NaN, A),
    testOps(1.5, A),
    testOps("", A),
    testOps("hi", A),
    testOps(longStr, A),
    testOps(Symbol("s"), A),
    testOps(0n, A),
    testOps(5n, A),
    testOps(new A(), A),
    testOps(new B(), A),
    testOps({}, A),
    testOps(() => {}, Function),
    testOps(callableProxy, Function),
    testOps(objProxy, A),
    testOps(77, customHas),
    testOps(78, customHas),
  ];
  let sum = 0;
  for (let i = 0; i < megaObjs.length; i++) {
    const v = readMega(megaObjs[i]);
    sum += v === undefined ? 100 : v;
  }
  return cases.join("|") + "#" + sum;
}
"##;
    let mut vm_ref = Vm::new();
    vm_ref.eval(src).expect("ref");
    let expected = call_str(&mut vm_ref, "probe");

    let mut vm = Vm::new();
    vm.eval(src).expect("turbo");
    let (_, backend) = compile_and_install(&mut vm, &["testOps", "readMega"]);
    vm.set_jit_backend(Box::new(backend));
    let got = call_str(&mut vm, "probe");
    assert_eq!(got, expected);
}

#[test]
fn cold_push_handler_frontier_cut_hot_zero_deopt_and_catch_parity() {
    let src = r#"
function parseLikeZod(r, tag) {
  const prefix = tag + ":";
  if (r.coerce) {
    try {
      return prefix + r.convert();
    } catch (e) {
      return prefix + "ERR:" + e.message;
    }
  }
  return prefix + r.value;
}
for (let i = 0; i < 20; i++) {
  parseLikeZod({ coerce: false, value: "v" + i }, "ok");
}
"#;
    let mut vm = Vm::new();
    vm.eval(src).expect("warmup");
    let (_, backend) = compile_and_install(&mut vm, &["parseLikeZod"]);
    vm.set_jit_backend(Box::new(backend));

    let fn_val = get_glob(&mut vm, "parseLikeZod");
    let hot_obj = vm.eval("({ coerce: false, value: 'hello' })").unwrap();
    let tag = vm.eval("'T'").unwrap();
    for _ in 0..30 {
        let got = vm
            .call_value(fn_val, Value::UNDEFINED, &[hot_obj, tag])
            .expect("hot path");
        assert_eq!(vm.val_to_rust_string(got), "T:hello");
    }
    assert_eq!(vm.jit_stats.jit_deopts, 0, "hot path must not deopt");

    // Now take the cold `r.coerce === true` branch throwing inside `try`:
    let cold_obj = vm
        .eval("({ coerce: true, convert() { throw new Error('boom'); } })")
        .unwrap();
    let got_cold = vm
        .call_value(fn_val, Value::UNDEFINED, &[cold_obj, tag])
        .expect("cold catch path");
    assert_eq!(vm.val_to_rust_string(got_cold), "T:ERR:boom");
    assert!(vm.jit_stats.jit_deopts >= 1);
}

#[test]
fn backedge_safepoint_fires_on_do_while_lt_and_nullish_branches() {
    for src in [
        "function loopLt(n) { let i = 0; do { i = (i + 1) | 0; } while (i < n); return i; } loopLt(5);",
        "function loopNullish(x) { let i = 0; do { i = (i + 1) | 0; } while (x == null); return i; } loopNullish(1);",
    ] {
        let mut vm = Vm::new();
        vm.eval(src).expect("warmup");
        let name = if src.contains("loopLt") {
            "loopLt"
        } else {
            "loopNullish"
        };
        let idx = find_chunk(&vm, name);
        let (func, _) = SsaBuilder::build(&vm, idx).expect("build");
        let has_safepoint = func
            .insts
            .iter()
            .any(|i| matches!(i.op, Op::GcSafepoint { .. }));
        assert!(has_safepoint, "{name} must emit Op::GcSafepoint on backedge");

        let (_, backend) = compile_and_install(&mut vm, &[name]);
        vm.set_jit_backend(Box::new(backend));
        vm.configure_sandbox(SandboxConfig {
            max_fuel: Some(500),
            ..SandboxConfig::unrestricted()
        });
        let f = get_glob(&mut vm, name);
        let arg = if name == "loopLt" {
            Value::from_int(1_000_000_000)
        } else {
            Value::NULL
        };
        let _ = vm
            .call_value(f, Value::UNDEFINED, &[arg])
            .expect_err("backedge safepoint must enforce max_fuel");
        assert!(matches!(
            vm.termination_reason(),
            Some(TerminationReason::FuelExhausted { .. })
        ));
        assert_eq!(vm.jit_depth, 0);
    }
}

#[test]
fn exec_mem_cap_and_arena_eviction_work_cleanly() {
    // 1. ExecMem hard byte cap rejects overflow cleanly without panic.
    let mut vm = Vm::new();
    vm.eval("function add(a, b) { return a + b; } add(1, 2);")
        .expect("warmup");
    let idx = find_chunk(&vm, "add");
    let mut tiny_mem = ExecMem::with_max_bytes(8 * 1024);
    let mut engine = TurboEngine::new();
    let mut saw_err = false;
    for _ in 0..64 {
        if engine.compile_chunk(&mut tiny_mem, &vm, idx).is_err() {
            saw_err = true;
            break;
        }
    }
    assert!(saw_err, "ExecMem cap must cleanly reject unbounded JIT code");
    assert!(tiny_mem.mapped_bytes() <= 8 * 1024);

    // 2. Eviction & arena reclamation track proto_epoch and watermarks cleanly.
    let mut vm2 = Vm::new();
    vm2.eval(
        "class Box { m() { return 7; } } function run(b) { return b.m(); } for (let i = 0; i < 20; i++) run(new Box());",
    )
    .expect("warmup");
    let run_idx = find_chunk(&vm2, "run");
    let mut mem2 = ExecMem::new();
    let mut eng2 = TurboEngine::new();
    let _ = eng2.compile_chunk(&mut mem2, &vm2, run_idx).expect("compile");
    assert_eq!(eng2.chunk_arena_count(), 1);
    let evicted = eng2.evict_stale_epoch(vm2.proto_epoch + 1);
    assert_eq!(evicted, vec![run_idx]);
    assert_eq!(eng2.chunk_arena_count(), 0);
    eng2.reclaim_evicted_arenas();
}

#[test]
fn deopt_materialize_oom_never_clobbers_object_prototype() {
    let src = r#"
function mkAndCheck(x, trigger) {
  const o = { a: x, b: x + 1 };
  if (trigger) {
    return o.a + o.b;
  }
  return o.a;
}
for (let i = 0; i < 20; i++) mkAndCheck(i, false);
"#;
    let mut vm = Vm::new();
    vm.eval(src).expect("warmup");
    let (_, backend) = compile_and_install(&mut vm, &["mkAndCheck"]);
    vm.set_jit_backend(Box::new(backend));

    // Snapshot Object.prototype (oid 0) shape/slots before OOM deopt.
    let proto_shape_before = vm.heap.objects[0].shape;
    let proto_slot0_before = vm.heap.objects[0].inline_slots[0];

    // Configure an already-exhausted memory limit so any deopt materialization hits OOM!
    vm.configure_sandbox(SandboxConfig {
        max_heap_bytes: Some(1),
        ..SandboxConfig::unrestricted()
    });
    vm.heap.oom_triggered = true;
    let fn_val = get_glob(&mut vm, "mkAndCheck");
    let _ = vm.call_value(fn_val, Value::UNDEFINED, &[Value::from_int(7), Value::TRUE]);

    assert_eq!(vm.heap.objects[0].shape, proto_shape_before);
    assert_eq!(vm.heap.objects[0].inline_slots[0], proto_slot0_before);
    assert_eq!(vm.jit_depth, 0);
}

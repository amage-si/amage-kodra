use kodra_diag::json::{write_jit_trace_json, write_vm_stats_json, JsonWriter};
use kodra_diag::render::{render_diagnostic, RenderOptions};
use kodra_diag::{FramePrecision, FrameTier, JitTraceOutcome};
use kodra_jit::{CraneliftJit, LazyCraneliftJit};
use kodra_vm::{EvalSource, Vm};

#[test]
fn lazy_jit_compiles_tiers_records_stats_and_bounded_trace() {
    let mut vm = Vm::new();
    vm.jit_enabled = true;
    vm.trace_jit = true;
    vm.set_jit_backend(Box::new(LazyCraneliftJit::new()));

    // Before running any hot function, Cranelift hasn't even initialized yet!
    let stats0 = vm.stats_snapshot();
    assert_eq!(stats0.jit.compile_attempts, 0);

    let src = r#"
function addInt(n) {
    let s = 0;
    for (let i = 0; i < n; i++) s = (s + i) | 0;
    return s;
}
function withObj(o) {
    return o.x + o.y;
}
function withEval() {
    return arguments.length;
}
let acc = 0;
for (let i = 0; i < 20; i++) {
    acc += addInt(100);
    acc += withObj({ x: i, y: 2 });
    acc += withEval(1, 2);
}
acc;
"#;
    let val = vm
        .eval_with_source(EvalSource::js("hot.js", src))
        .expect("hot workload must succeed");
    assert!(val.as_int().unwrap_or(0) > 0);

    let stats = vm.stats_snapshot();
    assert!(stats.jit.compile_attempts >= 3, "stats: {:?}", stats.jit);
    assert!(stats.jit.compiled_chunks >= 2, "stats: {:?}", stats.jit);
    assert!(stats.jit.rejected_chunks >= 1, "withEval should be ineligible");
    assert!(stats.jit.jit_entry_calls > 0);

    let events = &vm.jit_trace.events;
    assert!(
        events
            .iter()
            .any(|e| e.name == "addInt" && matches!(e.outcome, JitTraceOutcome::Compiled(_))),
        "expected Compiled trace for addInt, got: {events:?}"
    );
    assert!(
        events.iter().any(|e| e.name == "withEval"
            && matches!(e.outcome, JitTraceOutcome::Ineligible(_))),
        "expected Ineligible trace for withEval, got: {events:?}"
    );
    assert!(events.iter().all(|e| e.file.as_deref() == Some("hot.js")));

    let mut jw = JsonWriter::new();
    write_jit_trace_json(&mut jw, &vm.jit_trace);
    let trace_json = jw.finish();
    assert!(trace_json.contains("\"event\":\"compiled\""), "got: {trace_json}");
    assert!(trace_json.contains("\"event\":\"ineligible\""), "got: {trace_json}");

    let mut sw = JsonWriter::new();
    write_vm_stats_json(&mut sw, &stats);
    assert!(sw.finish().contains("\"compiled_chunks\":"));
}

#[test]
fn jit_arithmetic_exception_parity_symbol_plus_number() {
    let src = r#"
function add(a, b) {
    return a + b;
}
for (let i = 0; i < 20; i++) {
    add(i, 1);
}
add(Symbol("x"), 1);
"#;
    // Interpreter
    let mut vm_i = Vm::new();
    vm_i.jit_enabled = false;
    let err_i = vm_i
        .eval_with_source(EvalSource::js("sym.js", src))
        .expect_err("interpreter must throw TypeError on Symbol + 1");
    assert_eq!(err_i.kind, "TypeError");

    // Hot JIT (must NOT silently return NaN!)
    let mut vm_j = Vm::new();
    vm_j.jit_enabled = true;
    vm_j.set_jit_backend(Box::new(CraneliftJit::new().expect("jit")));
    let err_j = vm_j
        .eval_with_source(EvalSource::js("sym.js", src))
        .expect_err("hot JIT MUST throw TypeError on Symbol + 1!");
    assert_eq!(err_j.kind, "TypeError");
    assert_eq!(vm_j.jit_depth, 0);
}

#[test]
fn jit_stack_frames_honesty_direct_jit_attribution_and_no_duplicate_deopt_frames() {
    // 1. DirectJit callee throwing via slow-path MUST attribute to callee (not caller!)
    let src = r#"
class Service {
    constructor(n) { this.n = n; }
    explode(v) {
        return v.missing;
    }
    run(v) {
        return this.explode(v);
    }
}
const svc = new Service(1);
for (let i = 0; i < 20; i++) {
    svc.run({ missing: i });
}
svc.run(null);
"#;
    let mut vm = Vm::new();
    vm.jit_enabled = true;
    vm.set_jit_backend(Box::new(CraneliftJit::new().expect("jit")));
    let err = vm
        .eval_with_source(EvalSource::js("svc.js", src))
        .expect_err("must throw TypeError");
    assert_eq!(vm.jit_depth, 0);
    let diag = vm.runtime_error_to_diagnostic(&err);
    assert_eq!(
        diag.frames[0].function_name, "explode",
        "DirectJit slow-path MUST attribute top frame to `explode`, got: {:?}",
        diag.frames
    );
    assert_eq!(diag.frames[0].line, Some(5));
    assert_eq!(diag.frames[0].tier, FrameTier::Jit);
    assert_eq!(diag.frames[0].precision, FramePrecision::Partial);

    let rendered = render_diagnostic(&diag, &vm.sources, &RenderOptions::default());
    assert!(rendered.contains("[jit/partial]"), "got:\n{rendered}");

    // 2. Speculative pure_i32 deopt into interpreter on bailout + throw MUST NOT duplicate frames!
    let deopt_src = r#"
function calc(n) {
    let s = 0;
    for (let i = 0; i < n; i++) {
        s = s + i;
    }
    return s;
}
for (let i = 0; i < 20; i++) {
    calc(10);
}
// Passing a Symbol triggers pure_i32 arg-tag bailout -> jit_deopt_interp -> TypeError in interpreter
calc(Symbol("boom"));
"#;
    let mut vm2 = Vm::new();
    vm2.jit_enabled = true;
    vm2.trace_jit = true;
    vm2.set_jit_backend(Box::new(LazyCraneliftJit::new()));
    let err2 = vm2
        .eval_with_source(EvalSource::js("deopt.js", deopt_src))
        .expect_err("must throw TypeError on Symbol + number after deopt");
    assert_eq!(vm2.jit_depth, 0);
    assert!(
        vm2.stats_snapshot().jit.jit_deopts >= 1,
        "expected pure_i32 deopt to be counted, stats: {:?}",
        vm2.stats_snapshot().jit
    );
    let diag2 = vm2.runtime_error_to_diagnostic(&err2);
    let calc_count = diag2
        .frames
        .iter()
        .filter(|f| f.function_name == "calc")
        .count();
    assert_eq!(
        calc_count, 1,
        "deopt trampoline must NOT duplicate `calc` frame! frames: {:?}",
        diag2.frames
    );
}

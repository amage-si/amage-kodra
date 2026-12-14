use kodra_diag::codes;
use kodra_diag::json::{
    diagnostic_to_json, write_output_events_json, write_value_summary_json, write_vm_stats_json,
    JsonWriter,
};
use kodra_diag::render::{render_diagnostic, RenderOptions};
use kodra_diag::{OffsetMap, OffsetMapping, OffsetSegment, OutputStream, Phase};
use kodra_vm::modules::{
    check_module_graph, compile_module_for_disasm, eval_module_loaded, eval_module_source,
};
use kodra_vm::{EvalSource, InMemoryModuleLoader, LoadedModule, Vm};

fn eval_named(vm: &mut Vm, file: &str, src: &str) -> Result<kodra_vm::Value, kodra_vm::RuntimeError> {
    vm.eval_with_source(EvalSource::js(file, src))
}

#[test]
fn multi_frame_stack_trace_and_v8_error_stack_format() {
    let mut vm = Vm::new();
    let src = r#"function leaf(x) {
    return x.boom;
}
function middle(v) {
    return leaf(v);
}
function entry() {
    return middle(null);
}
entry();
"#;
    let err = eval_named(&mut vm, "app.js", src).expect_err("must throw TypeError");
    assert_eq!(err.kind, "TypeError");
    let diag = vm.runtime_error_to_diagnostic(&err);

    assert_eq!(diag.code, Some(codes::E3002_TYPE_ERROR));
    assert!(
        diag.message.contains("reading 'boom'"),
        "expected property name in message, got: {}",
        diag.message
    );
    // Exact frame order: leaf -> middle -> entry -> top-level
    let fn_names: Vec<&str> = diag.frames.iter().map(|f| f.function_name.as_str()).collect();
    assert!(
        fn_names.starts_with(&["leaf", "middle", "entry"]),
        "unexpected frames: {fn_names:?}"
    );
    assert_eq!(diag.frames[0].file.as_deref(), Some("app.js"));
    assert_eq!(diag.frames[0].line, Some(2));
    assert_eq!(diag.frames[1].line, Some(5));
    assert_eq!(diag.frames[2].line, Some(8));

    // Human render (plain and ANSI)
    let plain = render_diagnostic(&diag, &vm.sources, &RenderOptions::default());
    assert!(plain.contains("TypeError[KODRA_E3002]"));
    assert!(plain.contains("--> app.js:2:"));
    assert!(plain.contains("return x.boom;"));
    assert!(plain.contains("at leaf (app.js:2:"));
    assert!(plain.contains("at middle (app.js:5:"));
    assert!(plain.contains("at entry (app.js:8:"));
    assert!(!plain.contains("\x1b["), "plain output must have no ANSI escapes");

    let colored = render_diagnostic(
        &diag,
        &vm.sources,
        &RenderOptions {
            color: true,
            ..RenderOptions::default()
        },
    );
    assert!(colored.contains("\x1b["));

    // Valid JSON v1 output
    let json = diagnostic_to_json(&diag, &vm.sources);
    assert!(json.contains("\"code\":\"KODRA_E3002\""));
    assert!(json.contains("\"file\":\"app.js\""));
    assert!(json.contains("\"function\":\"leaf\""));
    // Validate RFC 8259 by parsing with Kodra's own JSON.parse!
    let mut check_vm = Vm::new();
    let parse_src = format!("JSON.parse({:?}).frames[0].function", json);
    let parsed = check_vm.eval(&parse_src).expect("Diagnostic JSON must be valid JSON");
    assert_eq!(check_vm.heap.str_ref(parsed.as_str_id().unwrap()), "leaf");
}

#[test]
fn creation_site_stack_immutability_on_rethrow_and_primitive_throws() {
    let mut vm = Vm::new();
    let src = r#"function makeErr() {
    return new Error("origin");
}
function rethrower() {
    const e = makeErr();
    try {
        throw e;
    } catch (caught) {
        throw caught;
    }
}
rethrower();
"#;
    let err = eval_named(&mut vm, "rethrow.js", src).expect_err("must rethrow");
    let diag = vm.runtime_error_to_diagnostic(&err);
    assert_eq!(
        diag.frames[0].function_name, "makeErr",
        "rethrow must preserve original creation-site stack, got: {:?}",
        diag.frames
    );
    assert_eq!(diag.frames[0].line, Some(2));

    // Primitive throw must still capture throw-site frames
    let prim_src = r#"function failWithString() {
    throw "raw-failure";
}
function wrapper() {
    failWithString();
}
wrapper();
"#;
    let prim_err = eval_named(&mut vm, "prim.js", prim_src).expect_err("must throw primitive");
    let prim_diag = vm.runtime_error_to_diagnostic(&prim_err);
    assert!(prim_diag.message.contains("raw-failure"));
    assert_eq!(
        prim_diag.frames.first().map(|f| f.function_name.as_str()),
        Some("failWithString")
    );
    assert_eq!(prim_diag.frames[0].line, Some(2));
}

#[test]
fn error_prototype_stack_spec_and_own_shadowing() {
    let mut vm = Vm::new();
    let src = r#"
function inner() {
    return new TypeError("bad");
}
const e = inner();
const s1 = e.stack;
const desc = Object.getOwnPropertyDescriptor(Error.prototype, "stack");
const fromGetter = desc.get.call(e);
Object.defineProperty(e, "stack", { value: 123, configurable: true, writable: true });
const shadowed = e.stack;
const stillRealFromGetter = desc.get.call(e);
const nonError = desc.get.call({});
JSON.stringify({
    hasInner: s1.includes("at inner (stack_spec.js:3:"),
    getterMatches: fromGetter === s1,
    shadowed,
    stillReal: typeof stillRealFromGetter === "string" && stillRealFromGetter.includes("at inner"),
    nonErrorUndefined: nonError === undefined
});
"#;
    let val = eval_named(&mut vm, "stack_spec.js", src).expect("spec script must run");
    let out = vm.heap.str_ref(val.as_str_id().unwrap());
    assert!(out.contains("\"hasInner\":true"), "got: {out}");
    assert!(out.contains("\"getterMatches\":true"), "got: {out}");
    assert!(out.contains("\"shadowed\":123"), "got: {out}");
    assert!(out.contains("\"stillReal\":true"), "got: {out}");
    assert!(out.contains("\"nonErrorUndefined\":true"), "got: {out}");
}

#[test]
fn error_cause_chain_cycle_safety_and_no_getter_execution() {
    let mut vm = Vm::new();
    // 1. Multi-level cause chain
    let src = r#"
function dbFail() {
    return new Error("connection refused");
}
function repoFail() {
    return new Error("failed to load user", { cause: dbFail() });
}
throw new Error("request failed", { cause: repoFail() });
"#;
    let err = eval_named(&mut vm, "cause.js", src).expect_err("must throw");
    let diag = vm.runtime_error_to_diagnostic(&err);
    assert_eq!(diag.causes.len(), 1);
    assert_eq!(diag.causes[0].message, "failed to load user");
    assert_eq!(diag.causes[0].causes.len(), 1);
    assert_eq!(diag.causes[0].causes[0].message, "connection refused");
    let rendered = render_diagnostic(&diag, &vm.sources, &RenderOptions::default());
    assert!(rendered.contains("Caused by:"));
    assert!(rendered.contains("connection refused"));

    // 2. Cyclic cause must NEVER infinite-loop
    let cycle_src = r#"
const a = new Error("A");
const b = new Error("B", { cause: a });
a.cause = b;
throw a;
"#;
    let err2 = eval_named(&mut vm, "cycle.js", cycle_src).expect_err("must throw");
    let diag2 = vm.runtime_error_to_diagnostic(&err2);
    assert_eq!(diag2.causes.len(), 1);
    assert_eq!(diag2.causes[0].causes.len(), 0);

    // 3. Accessor getter on `cause` must NEVER be invoked during diagnostics!
    let getter_src = r#"
globalThis.__causeGetterRan = false;
const e = new Error("top");
Object.defineProperty(e, "cause", {
    get() {
        globalThis.__causeGetterRan = true;
        return new Error("side-effect");
    }
});
throw e;
"#;
    let err3 = eval_named(&mut vm, "getter.js", getter_src).expect_err("must throw");
    let diag3 = vm.runtime_error_to_diagnostic(&err3);
    assert!(diag3.causes.is_empty());
    let ran = vm.eval("globalThis.__causeGetterRan").unwrap();
    assert_eq!(ran.as_bool(), Some(false), "diagnostic MUST NOT run cause getter!");
}

#[test]
fn smart_suggestions_reference_error_and_call_this_with_complex_args_and_proxy_safety() {
    // 1. ReferenceError typo (local & global case mismatch)
    let mut vm = Vm::new();
    let err = eval_named(
        &mut vm,
        "ref.js",
        "function run() { const usuario = 1; return usaurio; }\nrun();\n",
    )
    .expect_err("must throw ReferenceError");
    let diag = vm.runtime_error_to_diagnostic(&err);
    assert_eq!(diag.code, Some(codes::E3001_REFERENCE_ERROR));
    assert_eq!(diag.hint.as_deref(), Some("Did you mean 'usuario'?"));
    assert_eq!(
        diag.suggestions.first().and_then(|s| s.replacement.as_deref()),
        Some("usuario")
    );

    let err_global = eval_named(&mut vm, "math.js", "math.floor(1.5);")
        .expect_err("must throw ReferenceError for `math`");
    let diag_global = vm.runtime_error_to_diagnostic(&err_global);
    assert_eq!(diag_global.hint.as_deref(), Some("Did you mean 'Math'?"));

    // 2. CallThis typo with complex arguments (`usuario.salavr(config.timeout)`)
    // MUST suggest `salvar`, NEVER `timeout`!
    let err_call = eval_named(
        &mut vm,
        "call.js",
        r#"
const config = { timeout: 5000 };
const usuario = { salvar(ms) { return ms; } };
usuario.salavr(config.timeout);
"#,
    )
    .expect_err("must throw TypeError");
    let diag_call = vm.runtime_error_to_diagnostic(&err_call);
    assert_eq!(diag_call.code, Some(codes::E3002_TYPE_ERROR));
    assert!(
        diag_call.message.contains("'salavr' is not a function"),
        "got: {}",
        diag_call.message
    );
    assert_eq!(
        diag_call.hint.as_deref(),
        Some("Did you mean 'salvar'?"),
        "must suggest 'salvar', not 'timeout'! got: {:?}",
        diag_call.hint
    );

    // 3. Existing non-callable property (`obj.count()`) -> clear message, no misleading typo
    let err_nonfn = eval_named(&mut vm, "nonfn.js", "const obj = { count: 42 }; obj.count();")
        .expect_err("must throw TypeError");
    let diag_nonfn = vm.runtime_error_to_diagnostic(&err_nonfn);
    assert!(
        diag_nonfn.message.contains("'count' is not a function (got number)"),
        "got: {}",
        diag_nonfn.message
    );
    assert!(diag_nonfn.hint.is_none());

    // 4. Proxy receiver safety: MUST NOT trigger `ownKeys` or `getPrototypeOf` trap during diagnostics!
    let err_proxy = eval_named(
        &mut vm,
        "proxy.js",
        r#"
globalThis.__trapRan = false;
const p = new Proxy({ salvar() {} }, {
    ownKeys() { globalThis.__trapRan = true; return ["salvar"]; },
    getPrototypeOf() { globalThis.__trapRan = true; return Object.prototype; },
});
p.salavr();
"#,
    )
    .expect_err("must throw TypeError on proxy missing method");
    let _diag_proxy = vm.runtime_error_to_diagnostic(&err_proxy);
    let trap_ran = vm.eval("globalThis.__trapRan").unwrap();
    assert_eq!(
        trap_ran.as_bool(),
        Some(false),
        "diagnostics must NEVER invoke Proxy traps!"
    );
}

#[test]
fn constructor_async_generator_and_stack_overflow_bounded_frames() {
    let mut vm = Vm::new();

    // Constructor frame (`new Widget`)
    let err_ctor = eval_named(
        &mut vm,
        "ctor.js",
        "function Widget() { throw new Error('ctor boom'); }\nnew Widget();\n",
    )
    .expect_err("must throw");
    let diag_ctor = vm.runtime_error_to_diagnostic(&err_ctor);
    assert!(diag_ctor.frames[0].is_constructor);
    assert_eq!(diag_ctor.frames[0].function_name, "Widget");
    let rendered = render_diagnostic(&diag_ctor, &vm.sources, &RenderOptions::default());
    assert!(rendered.contains("at new Widget (ctor.js:1:"), "got:\n{rendered}");

    // Generator frame
    let err_gen = eval_named(
        &mut vm,
        "gen.js",
        "function* stream() { yield 1; throw new Error('gen boom'); }\nconst g = stream(); g.next(); g.next();\n",
    )
    .expect_err("must throw");
    let diag_gen = vm.runtime_error_to_diagnostic(&err_gen);
    assert_eq!(diag_gen.frames[0].function_name, "stream");

    // Stack overflow bounded capture
    let ovf_err = std::thread::Builder::new()
        .stack_size(8 * 1024 * 1024)
        .spawn(move || {
            let mut vm_ovf = Vm::new();
            vm_ovf.max_stack_frames = 12;
            let err = eval_named(&mut vm_ovf, "ovf.js", "function rec() { return rec(); }\nrec();\n")
                .expect_err("must overflow");
            let diag = vm_ovf.runtime_error_to_diagnostic(&err);
            (diag.code, diag.frames.len(), diag.frames_truncated, diag.omitted_frames)
        })
        .unwrap()
        .join()
        .unwrap();
    assert_eq!(ovf_err.0, Some(codes::E3008_STACK_OVERFLOW));
    assert_eq!(ovf_err.1, 12);
    assert!(ovf_err.2, "frames_truncated must be true");
    assert!(ovf_err.3 > 0, "omitted_frames must be > 0");
}

#[test]
fn gc_p0_2_safety_native_depth_and_pending_exception_across_finally() {
    // 1. collect_garbage() must refuse while inside a real native call (`native_depth > 0`)
    fn trigger_gc_native(
        vm: &mut Vm,
        _this: kodra_vm::Value,
        _args: &[kodra_vm::Value],
    ) -> Result<kodra_vm::Value, kodra_vm::Value> {
        let before = vm.heap.total_gc_runs;
        vm.collect_garbage();
        Ok(kodra_vm::Value::from_int((vm.heap.total_gc_runs - before) as i32))
    }
    let mut vm = Vm::new();
    let atom = vm.interner.intern("__tryGcInNative");
    let fn_oid = vm.heap.alloc_native_fn(atom, trigger_gc_native);
    vm.set_global(atom, kodra_vm::Value::from_obj_id(fn_oid));
    let delta = vm.eval("__tryGcInNative()").expect("native call ok");
    assert_eq!(
        delta.as_int(),
        Some(0),
        "GC MUST NOT run when native_depth > 0"
    );
    // Outside native call, explicit GC must run normally
    let before_top = vm.heap.total_gc_runs;
    vm.collect_garbage();
    assert_eq!(vm.heap.total_gc_runs, before_top + 1);

    // 2. Pending exception across `finally` under aggressive GC pressure must stay alive and intact!
    let mut vm2 = Vm::new();
    vm2.gc_threshold = 64; // force frequent GC inside `finally`
    let src = r#"
function churn() {
    let acc = 0;
    for (let i = 0; i < 400; i++) {
        const tmp = { a: i, b: "str_" + i };
        acc += tmp.a;
    }
    return acc;
}
function boom() {
    try {
        const x = null;
        return x.missingProp;
    } finally {
        churn();
    }
}
boom();
"#;
    let err = eval_named(&mut vm2, "finally_gc.js", src).expect_err("must rethrow original TypeError");
    let diag = vm2.runtime_error_to_diagnostic(&err);
    assert_eq!(diag.kind, "TypeError");
    assert!(
        diag.message.contains("missingProp"),
        "original pending exception must survive GC in finally! got: {}",
        diag.message
    );
    assert!(vm2.heap.total_gc_runs > 0, "GC should actually have run during finally churn");
}

#[test]
fn es_modules_clean_stack_ts_offset_map_missing_export_hint_and_check_graph() {
    // 1. Module stack trace hides internal factory/helper frames and uses original TS source via OffsetMap
    let mut vm = Vm::new();
    let orig_ts = "const label: string = 'ok';\nexport function run(): number {\n  return (null as any).fail();\n}\nrun();\n";
    // Simulate a lowered executable JS whose column shifted slightly, mapped back via OffsetMap
    let exec_js = "const label         = 'ok';\nexport function run()         {\n  return (null       ).fail();\n}\nrun();\n";
    let map = OffsetMap::new(vec![OffsetSegment {
        exec_start: 0,
        mapping: OffsetMapping::Linear { orig_start: 0 },
    }]);
    let loaded = LoadedModule::lowered(orig_ts.to_owned(), exec_js.to_owned(), map);
    let err = eval_module_loaded(&mut vm, "main.ts", loaded).expect_err("must throw");
    let diag = vm.runtime_error_to_diagnostic(&err);
    assert_eq!(diag.frames[0].function_name, "run");
    assert_eq!(diag.frames[0].file.as_deref(), Some("main.ts"));
    assert_eq!(diag.frames[0].line, Some(3));
    for f in &diag.frames {
        assert!(
            !f.function_name.starts_with('\x01'),
            "internal module helper leaked into stack: {:?}",
            diag.frames
        );
    }
    let rendered = render_diagnostic(&diag, &vm.sources, &RenderOptions::default());
    assert!(
        rendered.contains("(null as any).fail()"),
        "renderer must display ORIGINAL .ts snippet! got:\n{rendered}"
    );

    // 2. Missing named export gives `KODRA_E4003` + "Did you mean 'computeTotal'?"
    let mut vm2 = Vm::new();
    let mut loader = InMemoryModuleLoader::new();
    loader.insert("math.js", "export function computeTotal(a, b) { return a + b; }\n");
    vm2.module_state.loader = Some(Box::new(loader));
    let err2 = eval_module_source(&mut vm2, "entry.js", "import { computTotal } from './math.js';\n")
        .expect_err("must fail with missing export");
    let diag2 = vm2.runtime_error_to_diagnostic(&err2);
    assert_eq!(diag2.code, Some(codes::E4003_MISSING_EXPORT));
    assert_eq!(
        diag2.hint.as_deref(),
        Some("Did you mean 'computeTotal'?"),
        "got: {:?}",
        diag2.hint
    );

    // 3. `check_module_graph` validates without executing module bodies!
    let mut vm3 = Vm::new();
    let mut loader3 = InMemoryModuleLoader::new();
    loader3.insert(
        "dep.js",
        "globalThis.__sideEffect = true;\nexport const answer = 42;\n",
    );
    loader3.insert(
        "ok.js",
        "import { answer } from './dep.js';\nglobalThis.__entryRan = answer;\n",
    );
    vm3.module_state.loader = Some(Box::new(loader3));
    let checked = check_module_graph(&mut vm3, "ok.js", None).expect("check must succeed");
    assert_eq!(checked.len(), 2);
    assert_eq!(
        vm3.eval("typeof globalThis.__sideEffect === 'undefined' && typeof globalThis.__entryRan === 'undefined'")
            .unwrap()
            .as_bool(),
        Some(true),
        "check_module_graph MUST NOT execute module bodies"
    );

    // 4. `compile_module_for_disasm` produces chunks with valid `source_id`
    let prog = compile_module_for_disasm(&mut vm3, "ok.js", None).expect("disasm compile ok");
    let dis = kodra_bytecode::disassemble_program_with_sources(&prog, &vm3.interner, &vm3.sources);
    assert!(dis.contains("ok.js:"), "disasm should include source locations:\n{dis}");
}

#[test]
fn console_output_events_budget_stderr_pending_await_and_value_summary() {
    // 1. Chronological stdout/stderr + separate_stderr + byte budget truncation
    let mut vm = Vm::new();
    vm.capture_output = true;
    vm.separate_stderr = true;
    vm.record_output_events = true;
    vm.max_output_bytes = 20;
    vm.eval(r#"console.log("A"); console.error("B"); console.warn("C"); console.log("12345678901234567890");"#)
        .expect("console script ok");
    assert_eq!(vm.output_lines, vec!["A"]);
    assert_eq!(vm.stderr_lines, vec!["B", "C"]);
    assert_eq!(vm.output_events.len(), 3);
    assert_eq!(vm.output_events[0].stream, OutputStream::Stdout);
    assert_eq!(vm.output_events[1].stream, OutputStream::Stderr);
    assert_eq!(vm.output_events[2].stream, OutputStream::Stderr);
    assert!(vm.output_truncated, "4th line should trip byte budget");

    let mut w = JsonWriter::new();
    write_output_events_json(&mut w, &vm.output_events);
    let ev_json = w.finish();
    assert!(ev_json.contains("\"stream\":\"stderr\""));

    // 2. `fail_on_pending_await` rejects unsettled Promise instead of returning `undefined`
    let mut vm_await = Vm::new();
    vm_await.fail_on_pending_await = true;
    let err_p = eval_named(
        &mut vm_await,
        "hang.js",
        "async function f() { return await new Promise(() => {}); }\nconst p = f();\np;\n",
    );
    // Async function returns a rejected Promise when `await` fails
    let p_val = err_p.expect("async function returns Promise");
    assert!(vm_await.unsettled_awaits >= 1, "unsettled_awaits counter must increment");
    let p_oid = p_val.as_obj_id().expect("must be Promise object");
    let p_data = &vm_await.heap.promises[vm_await.heap.objects[p_oid as usize].extra as usize];
    assert_eq!(
        p_data.state,
        kodra_vm::heap::PromiseState::Rejected,
        "pending await with fail_on_pending_await=true must reject!"
    );
    let rej_err = vm_await.runtime_error_from_thrown(p_data.result, Phase::Runtime);
    let rej_diag = vm_await.runtime_error_to_diagnostic(&rej_err);
    assert_eq!(rej_diag.code, Some(codes::E3009_UNSETTLED_AWAIT));

    // 3. Discriminated ValueSummary for special JS values (never runs Proxy traps or crashes on cycles)
    let mut vm_val = Vm::new();
    for (expr, exp_kind, exp_disp) in [
        ("undefined", "undefined", "undefined"),
        ("null", "null", "null"),
        ("-0", "number", "-0"),
        ("NaN", "number", "NaN"),
        ("Infinity", "number", "Infinity"),
        ("123456789012345678901234567890n", "bigint", "123456789012345678901234567890n"),
        ("Symbol('tag')", "symbol", "Symbol(tag)"),
        ("new Proxy({}, { get() { throw new Error('trap'); } })", "proxy", "[Proxy]"),
        ("(() => { const o = { a: 1 }; o.self = o; return o; })()", "object", "{ a, self }"),
    ] {
        let v = vm_val.eval(expr).expect("expr eval ok");
        let s = vm_val.format_value_summary(v);
        assert_eq!(s.kind, exp_kind, "expr `{expr}`");
        assert_eq!(s.display, exp_disp, "expr `{expr}`");
        let mut jw = JsonWriter::new();
        write_value_summary_json(&mut jw, &s);
        let js = jw.finish();
        assert!(js.contains(&format!("\"type\":\"{exp_kind}\"")));
    }

    // 4. VmStats snapshot + JSON serialization
    let stats = vm_val.stats_snapshot();
    assert!(stats.runtime.chunks_total > 0);
    let mut sw = JsonWriter::new();
    write_vm_stats_json(&mut sw, &stats);
    let sj = sw.finish();
    assert!(sj.contains("\"jit\":{"));
    assert!(sj.contains("\"gc\":{"));
    assert!(sj.contains("\"runtime\":{"));
}

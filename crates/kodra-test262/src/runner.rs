use crate::frontmatter::Frontmatter;
use kodra_ast::{atoms, Interner};
use kodra_jit::CraneliftJit;
use kodra_vm::{JitBackend, JitFn, ObjKind, RuntimeError, Value, Vm};
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::cell::RefCell;
use std::fs;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::panic::{self, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

pub const PROTOCOL_PREFIX: &str = "@@K262@@\t";
const DONE_OK_MARKER: &str = "__KODRA_DONE_OK__";
const DONE_ERR_PREFIX: &str = "__KODRA_DONE_ERR__:";
const WORKER_RECYCLE_TESTS: usize = 400;

thread_local! {
    static LAST_PANIC_LOC: RefCell<Option<String>> = const { RefCell::new(None) };
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    Passed,
    Failed(String),
    TimedOut,
    Panicked(String),
    Crashed(String),
    Skipped(String),
}

#[derive(Debug, Clone)]
pub struct TestResult {
    pub rel_path: String,
    pub suite: String,
    pub is_async: bool,
    pub outcome: Outcome,
}

#[derive(Debug, Clone)]
pub struct DiscoveredTest {
    pub rel_path: String,
    pub suite: String,
    pub skip_reason: Option<String>,
    pub is_async: bool,
}

/// Lazily initializes `CraneliftJit` only if a test actually warms up a function past `jit_threshold`.
/// Runtime semantics are 100% identical to eager `CraneliftJit::new()`, without allocating two
/// Cranelift `JITModule`s for short scripts that never trigger JIT compilation.
struct LazyJit {
    inner: Option<CraneliftJit>,
    failed: bool,
}

impl LazyJit {
    fn new() -> Self {
        Self {
            inner: None,
            failed: false,
        }
    }
}

impl JitBackend for LazyJit {
    fn compile_chunk(&mut self, vm: &Vm, chunk_idx: usize) -> Option<JitFn> {
        if self.failed {
            return None;
        }
        if self.inner.is_none() {
            match CraneliftJit::new() {
                Ok(jit) => self.inner = Some(jit),
                Err(_) => {
                    self.failed = true;
                    return None;
                }
            }
        }
        self.inner.as_mut().unwrap().compile_chunk(vm, chunk_idx)
    }
}

pub fn read_file_lossy(path: &Path) -> Result<String, std::io::Error> {
    let bytes = fs::read(path)?;
    Ok(match String::from_utf8(bytes) {
        Ok(s) => s,
        Err(e) => String::from_utf8_lossy(e.as_bytes()).into_owned(),
    })
}

pub fn load_harness_cache(root: &Path) -> FxHashMap<String, String> {
    let mut cache = FxHashMap::default();
    let harness_dir = root.join("harness");
    if let Ok(entries) = fs::read_dir(&harness_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) == Some("js") {
                if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                    if let Ok(src) = read_file_lossy(&path) {
                        cache.insert(name.to_owned(), src);
                    }
                }
            }
        }
    }
    cache
}

pub fn discover_tests(
    root: &Path,
    suites: &[String],
    filter: Option<&str>,
    skip_async: bool,
) -> Vec<DiscoveredTest> {
    let test_root = root.join("test");
    let mut raw_paths: Vec<(String, String, PathBuf)> = Vec::new();

    for suite in suites {
        let base = if suite == "all" {
            test_root.clone()
        } else {
            test_root.join(suite)
        };
        if !base.exists() {
            eprintln!("warning: suite path not found: {}", base.display());
            continue;
        }
        collect_js_files(&test_root, &base, suite, filter, &mut raw_paths);
    }

    raw_paths.sort_by(|a, b| a.0.cmp(&b.0));
    raw_paths.dedup_by(|a, b| a.0 == b.0);

    raw_paths
        .into_par_iter()
        .map(|(rel_path, suite, full_path)| {
            let src = read_file_lossy(&full_path).unwrap_or_default();
            let fm = Frontmatter::parse(&src);
            let skip_reason = if skip_async && fm.is_async() {
                Some("async".to_owned())
            } else {
                None
            };
            DiscoveredTest {
                rel_path,
                suite,
                skip_reason,
                is_async: fm.is_async(),
            }
        })
        .collect()
}

fn suite_bucket_for_rel(rel_path: &str, requested_suite: &str) -> String {
    if requested_suite != "all" {
        return requested_suite.to_owned();
    }
    let mut parts = rel_path.split('/');
    match (parts.next(), parts.next()) {
        (Some(a), Some(b)) => format!("{a}/{b}"),
        (Some(a), None) => a.to_owned(),
        _ => "unknown".to_owned(),
    }
}

fn collect_js_files(
    test_root: &Path,
    dir: &Path,
    requested_suite: &str,
    filter: Option<&str>,
    out: &mut Vec<(String, String, PathBuf)>,
) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_dir() {
            collect_js_files(test_root, &path, requested_suite, filter, out);
        } else if ft.is_file() {
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if !name.ends_with(".js") || name.ends_with("_FIXTURE.js") {
                continue;
            }
            let Ok(rel) = path.strip_prefix(test_root) else {
                continue;
            };
            let rel_str = rel.to_string_lossy().replace('\\', "/");
            if let Some(f) = filter {
                if !rel_str.contains(f) {
                    continue;
                }
            }
            let suite = suite_bucket_for_rel(&rel_str, requested_suite);
            out.push((rel_str, suite, path));
        }
    }
}

fn native_print(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let mut parts = Vec::with_capacity(args.len());
    for &a in args {
        parts.push(vm.val_to_rust_string(a));
    }
    vm.output_lines.push(parts.join(" "));
    Ok(Value::UNDEFINED)
}

fn native_done(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    if vm.is_truthy(arg) {
        let (_kind, detail) = inspect_thrown_value(vm, arg);
        vm.output_lines.push(format!("{DONE_ERR_PREFIX}{detail}"));
    } else {
        vm.output_lines.push(DONE_OK_MARKER.to_owned());
    }
    Ok(Value::UNDEFINED)
}

fn install_test262_host_globals(vm: &mut Vm, is_async: bool) {
    let print_atom = vm.interner.intern("print");
    let print_fn = Value::from_obj_id(vm.heap.alloc_native_fn(print_atom, native_print));
    vm.set_global(print_atom, print_fn);
    vm.heap.set_own_prop(vm.global_obj, print_atom, print_fn);

    kodra_vm::proxy_reflect::install_test262_host_object(vm);

    if is_async {
        let done_atom = vm.interner.intern("$DONE");
        let done_fn = Value::from_obj_id(vm.heap.alloc_native_fn(done_atom, native_done));
        vm.set_global(done_atom, done_fn);
        vm.heap.set_own_prop(vm.global_obj, done_atom, done_fn);
    }
}

fn inspect_thrown_value(vm: &Vm, thrown: Value) -> (String, String) {
    if let Some(oid) = thrown.as_obj_id() {
        let obj = &vm.heap.objects[oid as usize];
        if obj.kind == ObjKind::Error {
            let e = &vm.heap.errors[obj.extra as usize];
            let kind = e.name.to_string();
            let msg = e.message.to_string();
            let detail = if msg.is_empty() {
                kind.clone()
            } else {
                format!("{kind}: {msg}")
            };
            return (kind, detail);
        }

        let mut kind = vm
            .heap
            .get_prop_chain(oid, atoms::NAME)
            .and_then(|(v, _, _)| {
                if v.is_undefined() || v.is_null() {
                    None
                } else {
                    Some(vm.val_to_rust_string(v))
                }
            })
            .unwrap_or_default();

        let msg = vm
            .heap
            .get_prop_chain(oid, atoms::MESSAGE)
            .and_then(|(v, _, _)| {
                if v.is_undefined() {
                    None
                } else {
                    Some(vm.val_to_rust_string(v))
                }
            })
            .unwrap_or_default();

        if kind.is_empty() {
            if let Some((ctor_val, _, _)) = vm.heap.get_prop_chain(oid, atoms::CONSTRUCTOR) {
                if let Some(ctor_oid) = ctor_val.as_obj_id() {
                    let ctor_obj = &vm.heap.objects[ctor_oid as usize];
                    match ctor_obj.kind {
                        ObjKind::Closure => {
                            let cl = &vm.heap.closures[ctor_obj.extra as usize];
                            if let Some(name_atom) =
                                vm.program.chunks[cl.chunk_idx as usize].name
                            {
                                kind = vm.interner.resolve(name_atom).to_owned();
                            }
                        }
                        ObjKind::NativeFn => {
                            let nf = &vm.heap.native_fns[ctor_obj.extra as usize];
                            kind = vm.interner.resolve(nf.name).to_owned();
                        }
                        _ => {}
                    }
                    if kind.is_empty() {
                        if let Some((cn, _, _)) = vm.heap.get_prop_chain(ctor_oid, atoms::NAME) {
                            if !cn.is_undefined() {
                                kind = vm.val_to_rust_string(cn);
                            }
                        }
                    }
                }
            }
        }

        if !kind.is_empty() {
            let detail = if msg.is_empty() {
                kind.clone()
            } else {
                format!("{kind}: {msg}")
            };
            return (kind, detail);
        }
        if !msg.is_empty() {
            return ("Error".to_owned(), format!("Error: {msg}"));
        }
    }

    let s = vm.val_to_rust_string(thrown);
    let kind = infer_error_kind_from_text(&s);
    (kind, format!("Uncaught {s}"))
}

fn inspect_runtime_error(vm: &Vm, err: &RuntimeError) -> (String, String) {
    if err.thrown != Value::UNDEFINED && err.thrown != Value::EMPTY {
        let (kind, detail) = inspect_thrown_value(vm, err.thrown);
        if !detail.is_empty() {
            return (kind, detail);
        }
    }
    let kind = infer_error_kind_from_text(&err.message);
    (kind, err.message.clone())
}

fn infer_error_kind_from_text(msg: &str) -> String {
    let trimmed = msg.strip_prefix("Uncaught ").unwrap_or(msg).trim();
    for known in [
        "SyntaxError",
        "TypeError",
        "ReferenceError",
        "RangeError",
        "URIError",
        "EvalError",
        "AggregateError",
        "Test262Error",
        "Error",
    ] {
        if let Some(rest) = trimmed.strip_prefix(known) {
            if rest.is_empty() || rest.starts_with(':') || rest.starts_with(' ') {
                return known.to_owned();
            }
        }
    }
    String::new()
}

fn matches_expected_error(expected: &str, actual_kind: &str, actual_detail: &str) -> bool {
    if expected.is_empty() {
        return true;
    }
    if actual_kind == expected {
        return true;
    }
    let stripped = actual_detail
        .strip_prefix("Uncaught ")
        .unwrap_or(actual_detail)
        .trim();
    if let Some(rest) = stripped.strip_prefix(expected) {
        if rest.is_empty() || rest.starts_with(':') || rest.starts_with(' ') {
            return true;
        }
    }
    false
}

fn extract_panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    let msg = if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_owned()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic payload".to_owned()
    };
    let loc = LAST_PANIC_LOC.with(|cell| cell.borrow_mut().take());
    match loc {
        Some(l) => format!("[panic @ {l}] {msg}"),
        None => format!("[panic] {msg}"),
    }
}

pub fn execute_single_test(
    root: &Path,
    rel_path: &str,
    harness_cache: &FxHashMap<String, String>,
    use_jit: bool,
    skip_async: bool,
) -> Outcome {
    let full_path = root.join("test").join(rel_path);
    let src = match read_file_lossy(&full_path) {
        Ok(s) => s,
        Err(e) => return Outcome::Failed(format!("[io] cannot read test: {e}")),
    };
    let fm = Frontmatter::parse(&src);

    if skip_async && fm.is_async() {
        return Outcome::Skipped("async".to_owned());
    }

    let test_src = if !fm.is_module() && fm.is_only_strict() && !fm.is_raw() {
        format!("\"use strict\";\n{src}")
    } else {
        src
    };

    LAST_PANIC_LOC.with(|cell| *cell.borrow_mut() = None);
    kodra_vm::proxy_reflect::clear_realm_registry();
    let res = panic::catch_unwind(AssertUnwindSafe(|| {
        execute_inner(&full_path, &test_src, &fm, harness_cache, use_jit)
    }));
    kodra_vm::proxy_reflect::clear_realm_registry();
    match res {
        Ok(outcome) => outcome,
        Err(payload) => Outcome::Panicked(extract_panic_message(payload)),
    }
}

fn execute_inner(
    full_path: &Path,
    test_src: &str,
    fm: &Frontmatter,
    harness_cache: &FxHashMap<String, String>,
    use_jit: bool,
) -> Outcome {
    // 1. Negative parse / early errors: test ONLY the test source itself (never harness!)
    if let Some(neg) = &fm.negative {
        if neg.phase == "parse" || neg.phase == "early" {
            let mut interner = Interner::new();
            let ast = if fm.is_module() {
                kodra_parser::parse_module(test_src, &mut interner)
            } else {
                kodra_parser::parse(test_src, &mut interner)
            };
            let ast = match ast {
                Ok(ast) => ast,
                Err(_) => return Outcome::Passed,
            };
            match kodra_bytecode::compile(&ast, &mut interner) {
                Ok(_) => {
                    let expected = if neg.error_type.is_empty() {
                        "Error"
                    } else {
                        &neg.error_type
                    };
                    return Outcome::Failed(format!(
                        "[negative:{}] Expected {} error, but parse+compile succeeded",
                        neg.phase, expected
                    ));
                }
                Err(_) => return Outcome::Passed,
            }
        }
    }

    // 2. Fresh VM for execution (always configure FileSystemModuleLoader at test dir so
    // both static ES modules and dynamic `import()` in scripts resolve relative fixtures!)
    let mut vm = Vm::new();
    vm.capture_output = true;
    vm.jit_enabled = use_jit;
    if use_jit {
        match std::env::var("KODRA_APEX").ok().as_deref() {
            Some("cranelift") | Some("0") => {
                vm.set_jit_backend(Box::new(LazyJit::new()));
            }
            _ => {
                // Default in v0.9.0: 100% Zero-Cranelift Kodra Apex (Baseline + Sync Gen + Apex v2 + Loop Compiler + OSR).
                vm.set_jit_backend(Box::new(kodra_apex::ApexBackend::new()));
            }
        }
    }
    let test_dir = full_path.parent().unwrap_or_else(|| Path::new("."));
    vm.module_state.loader = Some(Box::new(kodra_vm::FileSystemModuleLoader::new(test_dir)));
    install_test262_host_globals(&mut vm, fm.is_async());

    // 3. Load & execute harness scripts unless `raw`
    if !fm.is_raw() {
        let mut harness_files: Vec<&str> = Vec::with_capacity(2 + fm.includes.len());
        harness_files.push("assert.js");
        harness_files.push("sta.js");
        for inc in &fm.includes {
            let s = inc.as_str();
            if s == "assert.js" || s == "sta.js" || s == "doneprintHandle.js" {
                continue;
            }
            if !harness_files.contains(&s) {
                harness_files.push(s);
            }
        }

        for hname in harness_files {
            let Some(hsrc) = harness_cache.get(hname) else {
                return Outcome::Failed(format!("[harness:{hname}] missing harness file"));
            };
            let ast = match kodra_parser::parse(hsrc, &mut vm.interner) {
                Ok(a) => a,
                Err(e) => return Outcome::Failed(format!("[harness:{hname}] [parse] {e}")),
            };
            let compiled = match kodra_bytecode::compile(&ast, &mut vm.interner) {
                Ok(c) => c,
                Err(e) => return Outcome::Failed(format!("[harness:{hname}] [compile] {e}")),
            };
            if let Err(err) = vm.run_program(compiled) {
                let (_kind, detail) = inspect_runtime_error(&vm, &err);
                return Outcome::Failed(format!("[harness:{hname}] [runtime] {detail}"));
            }
        }
    }

    // 4. Parse, compile, and run the test source (as ES module if `flags: [module]`, else script)
    let run_res = if fm.is_module() {
        let canonical = full_path
            .canonicalize()
            .unwrap_or_else(|_| full_path.to_path_buf());
        let mod_id = canonical.to_string_lossy().into_owned();
        kodra_vm::modules::eval_module_source(&mut vm, &mod_id, test_src)
            .map(|_| Value::UNDEFINED)
    } else {
        let ast = match kodra_parser::parse(test_src, &mut vm.interner) {
            Ok(a) => a,
            Err(e) => return Outcome::Failed(format!("[parse] {e}")),
        };
        let compiled = match kodra_bytecode::compile(&ast, &mut vm.interner) {
            Ok(c) => c,
            Err(e) => return Outcome::Failed(format!("[compile] {e}")),
        };
        vm.run_program(compiled)
    };

    match (&fm.negative, run_res) {
        (Some(neg), Err(err)) => {
            let (kind, detail) = inspect_runtime_error(&vm, &err);
            if matches_expected_error(&neg.error_type, &kind, &detail) {
                Outcome::Passed
            } else {
                Outcome::Failed(format!(
                    "[runtime] Expected {} but got {}",
                    neg.error_type, detail
                ))
            }
        }
        (None, Err(err)) => {
            let (_kind, detail) = inspect_runtime_error(&vm, &err);
            Outcome::Failed(format!("[runtime] {detail}"))
        }
        (neg_opt, Ok(_)) => {
            if fm.is_async() {
                let mut done_err: Option<String> = None;
                let mut done_ok = false;
                for line in &vm.output_lines {
                    if let Some(msg) = line.strip_prefix(DONE_ERR_PREFIX) {
                        done_err = Some(msg.to_owned());
                        break;
                    }
                    if line == DONE_OK_MARKER {
                        done_ok = true;
                    }
                }
                if let Some(msg) = done_err {
                    if let Some(neg) = neg_opt {
                        let kind = infer_error_kind_from_text(&msg);
                        if matches_expected_error(&neg.error_type, &kind, &msg) {
                            return Outcome::Passed;
                        }
                        return Outcome::Failed(format!(
                            "[async] Expected {} but got {}",
                            neg.error_type, msg
                        ));
                    }
                    return Outcome::Failed(format!("[async] {msg}"));
                }
                if done_ok {
                    if let Some(neg) = neg_opt {
                        return Outcome::Failed(format!(
                            "[runtime] Expected {} but async test succeeded",
                            neg.error_type
                        ));
                    }
                    return Outcome::Passed;
                }
                Outcome::Failed("[async] $DONE was never called".to_owned())
            } else if let Some(neg) = neg_opt {
                Outcome::Failed(format!(
                    "[runtime] Expected {} but execution succeeded",
                    neg.error_type
                ))
            } else {
                Outcome::Passed
            }
        }
    }
}

/// Entry point for `--worker` persistent child process.
pub fn run_worker_loop(root: &Path, use_jit: bool, skip_async: bool) {
    panic::set_hook(Box::new(|info| {
        let loc = info
            .location()
            .map(|l| format!("{}:{}", l.file(), l.line()));
        LAST_PANIC_LOC.with(|cell| *cell.borrow_mut() = loc);
    }));

    let harness_cache = load_harness_cache(root);
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut out = BufWriter::new(stdout.lock());

    for line_res in stdin.lock().lines() {
        let Ok(line) = line_res else {
            break;
        };
        let rel_path = line.trim();
        if rel_path.is_empty() {
            continue;
        }
        let outcome = execute_single_test(root, rel_path, &harness_cache, use_jit, skip_async);
        let (code, msg) = match outcome {
            Outcome::Passed => ("PASS", String::new()),
            Outcome::Failed(m) => ("FAIL", sanitize_ipc(&m)),
            Outcome::Panicked(m) => ("PANIC", sanitize_ipc(&m)),
            Outcome::Skipped(r) => ("SKIP", sanitize_ipc(&r)),
            Outcome::TimedOut => ("TIMEOUT", String::new()),
            Outcome::Crashed(m) => ("CRASH", sanitize_ipc(&m)),
        };
        if writeln!(out, "{PROTOCOL_PREFIX}{code}\t{msg}").is_err() || out.flush().is_err() {
            break;
        }
    }
}

fn sanitize_ipc(s: &str) -> String {
    let mut out = String::with_capacity(s.len().min(512));
    for ch in s.chars() {
        if out.len() >= 480 {
            out.push_str("...");
            break;
        }
        match ch {
            '\n' | '\r' | '\t' => out.push(' '),
            c if c.is_control() => {}
            c => out.push(c),
        }
    }
    out
}

struct WorkerProc {
    child: Child,
    stdin: Option<ChildStdin>,
    rx: Receiver<Option<String>>,
    reader_thread: Option<JoinHandle<()>>,
    tests_run: usize,
}

impl WorkerProc {
    fn spawn(exe: &Path, root: &Path, use_jit: bool, skip_async: bool) -> std::io::Result<Self> {
        let mut cmd = Command::new(exe);
        cmd.arg("--worker").arg("--root").arg(root);
        if use_jit {
            cmd.arg("--jit");
        } else {
            cmd.arg("--no-jit");
        }
        if skip_async {
            cmd.arg("--skip-async");
        }
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());

        let mut child = cmd.spawn()?;
        let stdin = child.stdin.take();
        let stdout = child.stdout.take().expect("worker stdout piped");

        let (tx, rx) = mpsc::channel::<Option<String>>();
        let reader_thread = thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            let mut buf = String::new();
            loop {
                buf.clear();
                match reader.read_line(&mut buf) {
                    Ok(0) | Err(_) => {
                        let _ = tx.send(None);
                        break;
                    }
                    Ok(_) => {
                        if tx.send(Some(buf.clone())).is_err() {
                            break;
                        }
                    }
                }
            }
        });

        Ok(Self {
            child,
            stdin,
            rx,
            reader_thread: Some(reader_thread),
            tests_run: 0,
        })
    }

    fn run_test(&mut self, rel_path: &str, timeout: Duration) -> Result<Outcome, bool> {
        let Some(stdin) = self.stdin.as_mut() else {
            return Err(true);
        };
        if writeln!(stdin, "{rel_path}").is_err() || stdin.flush().is_err() {
            return Err(true);
        }

        let deadline = Instant::now() + timeout;
        loop {
            let now = Instant::now();
            if now >= deadline {
                return Ok(Outcome::TimedOut);
            }
            let remaining = deadline - now;
            match self.rx.recv_timeout(remaining) {
                Ok(Some(line)) => {
                    let trimmed = line.trim_end_matches(['\r', '\n']);
                    if let Some(rest) = trimmed.strip_prefix(PROTOCOL_PREFIX) {
                        self.tests_run += 1;
                        return Ok(parse_worker_response(rest));
                    }
                    // Ignore any stray non-protocol stdout line and keep waiting until deadline.
                }
                Ok(None) | Err(RecvTimeoutError::Disconnected) => {
                    // Worker crashed / exited unexpectedly!
                    return Err(true);
                }
                Err(RecvTimeoutError::Timeout) => {
                    return Ok(Outcome::TimedOut);
                }
            }
        }
    }

    fn kill_and_reap(&mut self) -> Option<ExitStatus> {
        self.stdin.take();
        let _ = self.child.kill();
        let status = self.child.wait().ok();
        if let Some(h) = self.reader_thread.take() {
            let _ = h.join();
        }
        status
    }

    fn shutdown_graceful(&mut self) -> Option<ExitStatus> {
        self.stdin.take();
        let status = self.child.wait().ok();
        if let Some(h) = self.reader_thread.take() {
            let _ = h.join();
        }
        status
    }
}

impl Drop for WorkerProc {
    fn drop(&mut self) {
        self.stdin.take();
        if self.child.try_wait().ok().flatten().is_none() {
            let _ = self.child.kill();
        }
        let _ = self.child.wait();
        if let Some(h) = self.reader_thread.take() {
            let _ = h.join();
        }
    }
}

fn parse_worker_response(rest: &str) -> Outcome {
    let (code, msg) = rest.split_once('\t').unwrap_or((rest, ""));
    match code {
        "PASS" => Outcome::Passed,
        "FAIL" => Outcome::Failed(msg.to_owned()),
        "PANIC" => Outcome::Panicked(msg.to_owned()),
        "SKIP" => Outcome::Skipped(msg.to_owned()),
        "TIMEOUT" => Outcome::TimedOut,
        "CRASH" => Outcome::Crashed(msg.to_owned()),
        other => Outcome::Crashed(format!("Invalid worker protocol code: {other}")),
    }
}

fn describe_exit_status(status: Option<ExitStatus>) -> String {
    let Some(st) = status else {
        return "unknown status".to_owned();
    };
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(sig) = st.signal() {
            let name = match sig {
                4 => "SIGILL",
                6 => "SIGABRT",
                7 => "SIGBUS",
                8 => "SIGFPE",
                9 => "SIGKILL",
                11 => "SIGSEGV",
                _ => "SIGNAL",
            };
            return format!("signal {sig} ({name})");
        }
    }
    match st.code() {
        Some(c) => format!("exit code {c}"),
        None => "terminated".to_owned(),
    }
}

pub fn run_all_tests(
    root: &Path,
    discovered: Vec<DiscoveredTest>,
    use_jit: bool,
    skip_async: bool,
    timeout_ms: u64,
    jobs: usize,
) -> Vec<TestResult> {
    let mut skipped_results = Vec::new();
    let mut to_eval = Vec::with_capacity(discovered.len());
    for d in discovered {
        if let Some(reason) = d.skip_reason {
            skipped_results.push(TestResult {
                rel_path: d.rel_path,
                suite: d.suite,
                is_async: d.is_async,
                outcome: Outcome::Skipped(reason),
            });
        } else {
            to_eval.push(d);
        }
    }

    let total_eval = to_eval.len();
    if total_eval == 0 {
        return skipped_results;
    }

    let exe = std::env::current_exe().expect("cannot locate current executable");
    let timeout = Duration::from_millis(timeout_ms);
    let worker_count = jobs.max(1).min(total_eval);
    let next_idx = AtomicUsize::new(0);
    let done_count = AtomicUsize::new(0);
    let pass_count = AtomicUsize::new(0);
    let started = Instant::now();

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(worker_count)
        .build()
        .expect("failed to build rayon thread pool");

    let eval_batches: Vec<Vec<TestResult>> = pool.install(|| {
        (0..worker_count)
            .into_par_iter()
            .map(|_| {
                let mut local_results = Vec::with_capacity(total_eval / worker_count + 32);
                let mut worker: Option<WorkerProc> = None;

                loop {
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    if idx >= total_eval {
                        break;
                    }
                    let task = &to_eval[idx];

                    if worker
                        .as_ref()
                        .is_some_and(|w| w.tests_run >= WORKER_RECYCLE_TESTS)
                    {
                        if let Some(mut w) = worker.take() {
                            w.shutdown_graceful();
                        }
                    }

                    if worker.is_none() {
                        match WorkerProc::spawn(&exe, root, use_jit, skip_async) {
                            Ok(w) => worker = Some(w),
                            Err(e) => {
                                local_results.push(TestResult {
                                    rel_path: task.rel_path.clone(),
                                    suite: task.suite.clone(),
                                    is_async: task.is_async,
                                    outcome: Outcome::Crashed(format!("Worker spawn failed: {e}")),
                                });
                                done_count.fetch_add(1, Ordering::Relaxed);
                                continue;
                            }
                        }
                    }

                    let w = worker.as_mut().unwrap();
                    let outcome = match w.run_test(&task.rel_path, timeout) {
                        Ok(Outcome::TimedOut) => {
                            let mut dead = worker.take().unwrap();
                            dead.kill_and_reap();
                            Outcome::TimedOut
                        }
                        Ok(other) => other,
                        Err(_) => {
                            let mut dead = worker.take().unwrap();
                            let st = dead.shutdown_graceful();
                            Outcome::Crashed(format!(
                                "Worker crashed ({})",
                                describe_exit_status(st)
                            ))
                        }
                    };

                    if matches!(outcome, Outcome::Passed) {
                        pass_count.fetch_add(1, Ordering::Relaxed);
                    }
                    let completed = done_count.fetch_add(1, Ordering::Relaxed) + 1;
                    if completed % 2500 == 0 || completed == total_eval {
                        let secs = started.elapsed().as_secs_f64().max(0.001);
                        let passed = pass_count.load(Ordering::Relaxed);
                        let pct = (passed as f64 / completed as f64) * 100.0;
                        eprintln!(
                            "[kodra-test262] {completed}/{total_eval} ({:.1}%) | {:.0} tests/s | pass {passed} ({pct:.2}%)",
                            (completed as f64 / total_eval as f64) * 100.0,
                            completed as f64 / secs,
                        );
                    }

                    local_results.push(TestResult {
                        rel_path: task.rel_path.clone(),
                        suite: task.suite.clone(),
                        is_async: task.is_async,
                        outcome,
                    });
                }

                if let Some(mut w) = worker.take() {
                    w.shutdown_graceful();
                }
                local_results
            })
            .collect()
    });

    let mut all = skipped_results;
    all.reserve(total_eval);
    for batch in eval_batches {
        all.extend(batch);
    }
    all.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
    all
}

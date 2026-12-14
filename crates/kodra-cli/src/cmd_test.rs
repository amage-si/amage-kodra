//! `kodra test` — Parallel isolated process-per-file JS/TS test runner with
//! rich `describe`/`test`/`it`/`beforeEach`/`afterEach`/`expect`/`assert` API.

use crate::args::{
    TestOpts, TestWorkerOpts, EXIT_CLI_ERROR, EXIT_CODE_ERROR, EXIT_INTERNAL_ERROR, EXIT_OK,
};
use crate::cmd_run::{configure_cli_loader, make_vm};
use crate::diag_bridge::{render_human, source_kind_for_path};
use crate::json::{parse_json, JsonVal, JsonWriter, SCHEMA_VERSION};
use crate::loader::{build_loaded_module, is_module_path, source_looks_like_esm};
use kodra_ts::{is_dts_path, is_ts_path, is_tsx_path};
use kodra_vm::EvalSource;
use std::collections::HashSet;
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Mutex};
use std::time::{Duration, Instant};

const EVT_PREFIX: &str = "\x1eKODRA_EVT:";
const MAX_OUTPUT_BYTES_PER_TEST: usize = 65_536;

const IGNORED_DIRS: &[&str] = &[
    ".git",
    "node_modules",
    "target",
    ".next",
    "dist",
    "build",
    ".turbo",
    ".cache",
];

#[derive(Debug, Clone)]
struct DiscoveredTest {
    id: u64,
    suite: Vec<String>,
    name: String,
    full_name: String,
}

#[derive(Debug, Clone)]
struct TestCaseResult {
    file: String,
    suite: Vec<String>,
    name: String,
    full_name: String,
    status: String, // "pass" | "fail" | "skip" | "timeout" | "crash" | "not_run"
    duration_us: u64,
    stdout: String,
    stderr: String,
    error_message: Option<String>,
    error_diff: Option<String>,
    error_stack: Option<String>,
}

#[derive(Debug, Clone)]
struct FileRunResult {
    file: String,
    load_error: Option<String>,
    tests: Vec<TestCaseResult>,
    duration_us: u64,
}

pub fn cmd_test(opts: TestOpts) -> i32 {
    let started = Instant::now();

    let mut files: Vec<PathBuf> = Vec::new();
    let mut visited_dirs: HashSet<PathBuf> = HashSet::new();
    for p in &opts.paths {
        let path = PathBuf::from(p);
        if !path.exists() {
            let msg = format!("Test path not found: '{p}'");
            return emit_test_cli_error(&opts, &msg, started, EXIT_CLI_ERROR);
        }
        if path.is_file() {
            files.push(path);
        } else if path.is_dir() {
            collect_test_files(&path, &mut visited_dirs, &mut files);
        }
    }
    files.sort();
    files.dedup();

    if files.is_empty() {
        let exit_code = if opts.fail_on_empty {
            EXIT_CODE_ERROR
        } else {
            EXIT_OK
        };
        return emit_test_report(&opts, Vec::new(), started, exit_code);
    }

    let exe = match std::env::current_exe() {
        Ok(e) => e,
        Err(e) => {
            return emit_test_cli_error(
                &opts,
                &format!("Cannot locate kodra binary for test workers: {e}"),
                started,
                EXIT_INTERNAL_ERROR,
            );
        }
    };

    let num_files = files.len();
    let next_idx = AtomicUsize::new(0);
    let bailed = AtomicBool::new(false);
    let results: Mutex<Vec<(usize, FileRunResult)>> = Mutex::new(Vec::with_capacity(num_files));
    let jobs = opts.jobs.min(num_files.max(1));

    std::thread::scope(|s| {
        for _ in 0..jobs {
            s.spawn(|| loop {
                if opts.bail && bailed.load(Ordering::Relaxed) {
                    break;
                }
                let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                if idx >= num_files {
                    break;
                }
                let file_str = files[idx].to_string_lossy().into_owned();
                let res = run_file_worker(&exe, &file_str, &opts);
                let has_failure = res.load_error.is_some()
                    || res.tests.iter().any(|t| {
                        matches!(t.status.as_str(), "fail" | "timeout" | "crash")
                    });
                if has_failure && opts.bail {
                    bailed.store(true, Ordering::Relaxed);
                }
                results.lock().unwrap().push((idx, res));
            });
        }
    });

    let mut ordered = results.into_inner().unwrap();
    ordered.sort_by_key(|(idx, _)| *idx);
    let file_results: Vec<FileRunResult> = ordered.into_iter().map(|(_, r)| r).collect();

    let total_tests: usize = file_results.iter().map(|f| f.tests.len()).sum();
    let any_failed = file_results.iter().any(|f| {
        f.load_error.is_some()
            || f.tests.iter().any(|t| {
                matches!(
                    t.status.as_str(),
                    "fail" | "timeout" | "crash" | "not_run"
                )
            })
    });

    let exit_code = if any_failed || (opts.fail_on_empty && total_tests == 0) {
        EXIT_CODE_ERROR
    } else {
        EXIT_OK
    };

    emit_test_report(&opts, file_results, started, exit_code)
}

fn run_file_worker(exe: &Path, file: &str, opts: &TestOpts) -> FileRunResult {
    let file_started = Instant::now();
    let mut cmd = Command::new(exe);
    cmd.arg("__test-worker").arg(file);
    if let Some(ref f) = opts.filter {
        cmd.arg("--filter").arg(f);
    }
    if opts.list_only {
        cmd.arg("--list");
    }
    if !opts.use_jit {
        cmd.arg("--no-jit");
    }
    if opts.bail {
        cmd.arg("--bail");
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            return FileRunResult {
                file: file.to_owned(),
                load_error: Some(format!("Failed to spawn test worker: {e}")),
                tests: Vec::new(),
                duration_us: file_started.elapsed().as_micros() as u64,
            };
        }
    };

    let stdout = child.stdout.take().unwrap();
    let stderr = child.stderr.take().unwrap();

    // Concurrent stderr drain (capped at 16 KiB so worker can never deadlock on full pipe!)
    let stderr_handle = std::thread::spawn(move || {
        let mut buf = String::new();
        let mut reader = BufReader::new(stderr);
        let mut line = String::new();
        while reader.read_line(&mut line).unwrap_or(0) > 0 {
            if buf.len() < 16_384 {
                buf.push_str(&line);
            }
            line.clear();
        }
        buf
    });

    // Dedicated protocol line reader thread on stdout
    let (tx, rx) = mpsc::channel::<Option<String>>();
    let stdout_handle = std::thread::spawn(move || {
        let reader = BufReader::new(stdout);
        for line in reader.lines() {
            match line {
                Ok(l) => {
                    if tx.send(Some(l)).is_err() {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
        let _ = tx.send(None);
    });

    let deadline = file_started + Duration::from_millis(opts.timeout_ms);
    let mut discovered: Vec<DiscoveredTest> = Vec::new();
    let mut finished: Vec<TestCaseResult> = Vec::new();
    let mut finished_ids: HashSet<u64> = HashSet::new();
    let mut active_id: Option<u64> = None;
    let mut file_finished = false;
    let mut load_error: Option<String> = None;
    let mut timed_out = false;

    loop {
        let now = Instant::now();
        if now >= deadline {
            timed_out = true;
            break;
        }
        let rem = deadline - now;
        match rx.recv_timeout(rem) {
            Ok(Some(line)) => {
                if let Some(payload) = line.strip_prefix(EVT_PREFIX) {
                    if let Some(val) = parse_json(payload) {
                        handle_worker_event(
                            file,
                            &val,
                            &mut discovered,
                            &mut finished,
                            &mut finished_ids,
                            &mut active_id,
                            &mut file_finished,
                            &mut load_error,
                        );
                    }
                }
            }
            Ok(None) => break, // Worker stdout closed (EOF)
            Err(mpsc::RecvTimeoutError::Timeout) => {
                timed_out = true;
                break;
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }

    if timed_out {
        let _ = child.kill();
    }
    let exit_status = child.wait().ok();
    let _ = stdout_handle.join();
    let worker_stderr = stderr_handle.join().unwrap_or_default();

    if timed_out {
        let msg = format!("Timed out after {} ms", opts.timeout_ms);
        if let Some(aid) = active_id {
            if let Some(d) = discovered.iter().find(|t| t.id == aid) {
                if !finished_ids.contains(&aid) {
                    finished_ids.insert(aid);
                    finished.push(TestCaseResult {
                        file: file.to_owned(),
                        suite: d.suite.clone(),
                        name: d.name.clone(),
                        full_name: d.full_name.clone(),
                        status: "timeout".to_owned(),
                        duration_us: opts.timeout_ms * 1000,
                        stdout: String::new(),
                        stderr: worker_stderr.clone(),
                        error_message: Some(msg.clone()),
                        error_diff: None,
                        error_stack: None,
                    });
                }
            }
        } else if load_error.is_none() {
            load_error = Some(format!("File load/discovery timed out after {} ms", opts.timeout_ms));
        }
        mark_remaining_not_run(file, &discovered, &finished_ids, &mut finished);
    } else if !file_finished && !opts.list_only {
        let crash_msg = match exit_status {
            Some(st) => {
                let tail = worker_stderr.trim();
                if tail.is_empty() {
                    format!("Test worker exited unexpectedly ({st})")
                } else {
                    format!("Test worker crashed ({st}): {tail}")
                }
            }
            None => "Test worker terminated unexpectedly".to_owned(),
        };
        if let Some(aid) = active_id {
            if let Some(d) = discovered.iter().find(|t| t.id == aid) {
                if !finished_ids.contains(&aid) {
                    finished_ids.insert(aid);
                    finished.push(TestCaseResult {
                        file: file.to_owned(),
                        suite: d.suite.clone(),
                        name: d.name.clone(),
                        full_name: d.full_name.clone(),
                        status: "crash".to_owned(),
                        duration_us: file_started.elapsed().as_micros() as u64,
                        stdout: String::new(),
                        stderr: worker_stderr.clone(),
                        error_message: Some(crash_msg.clone()),
                        error_diff: None,
                        error_stack: None,
                    });
                }
            }
        } else if load_error.is_none() {
            load_error = Some(crash_msg);
        }
        mark_remaining_not_run(file, &discovered, &finished_ids, &mut finished);
    } else if opts.list_only {
        for d in &discovered {
            finished.push(TestCaseResult {
                file: file.to_owned(),
                suite: d.suite.clone(),
                name: d.name.clone(),
                full_name: d.full_name.clone(),
                status: "listed".to_owned(),
                duration_us: 0,
                stdout: String::new(),
                stderr: String::new(),
                error_message: None,
                error_diff: None,
                error_stack: None,
            });
        }
    }

    FileRunResult {
        file: file.to_owned(),
        load_error,
        tests: finished,
        duration_us: file_started.elapsed().as_micros() as u64,
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_worker_event(
    file: &str,
    val: &JsonVal,
    discovered: &mut Vec<DiscoveredTest>,
    finished: &mut Vec<TestCaseResult>,
    finished_ids: &mut HashSet<u64>,
    active_id: &mut Option<u64>,
    file_finished: &mut bool,
    load_error: &mut Option<String>,
) {
    let Some(ev) = val.get("event").and_then(|v| v.as_str()) else {
        return;
    };
    match ev {
        "TEST_DISCOVERED" => {
            let id = val.get("id").and_then(|v| v.as_u64()).unwrap_or(0);
            let name = val
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_owned();
            let full_name = val
                .get("full_name")
                .and_then(|v| v.as_str())
                .unwrap_or(&name)
                .to_owned();
            let suite: Vec<String> = val
                .get("suite")
                .and_then(|v| v.as_arr())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|x| x.as_str().map(str::to_owned))
                        .collect()
                })
                .unwrap_or_default();
            discovered.push(DiscoveredTest {
                id,
                suite,
                name,
                full_name,
            });
        }
        "TEST_STARTED" => {
            *active_id = val.get("id").and_then(|v| v.as_u64());
        }
        "TEST_FINISHED" => {
            let id = val.get("id").and_then(|v| v.as_u64()).unwrap_or(0);
            *active_id = None;
            let meta = discovered.iter().find(|d| d.id == id);
            let suite = meta.map(|m| m.suite.clone()).unwrap_or_default();
            let name = meta.map(|m| m.name.clone()).unwrap_or_default();
            let full_name = meta.map(|m| m.full_name.clone()).unwrap_or_else(|| name.clone());
            finished_ids.insert(id);
            finished.push(TestCaseResult {
                file: file.to_owned(),
                suite,
                name,
                full_name,
                status: val
                    .get("status")
                    .and_then(|v| v.as_str())
                    .unwrap_or("fail")
                    .to_owned(),
                duration_us: val.get("duration_us").and_then(|v| v.as_u64()).unwrap_or(0),
                stdout: val
                    .get("stdout")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_owned(),
                stderr: val
                    .get("stderr")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_owned(),
                error_message: val
                    .get("error_message")
                    .and_then(|v| v.as_str())
                    .map(str::to_owned),
                error_diff: val
                    .get("error_diff")
                    .and_then(|v| v.as_str())
                    .map(str::to_owned),
                error_stack: val
                    .get("error_stack")
                    .and_then(|v| v.as_str())
                    .map(str::to_owned),
            });
        }
        "FILE_FINISHED" => {
            *file_finished = true;
            if let Some(err) = val.get("error").and_then(|v| v.as_str()) {
                *load_error = Some(err.to_owned());
            }
        }
        _ => {}
    }
}

fn mark_remaining_not_run(
    file: &str,
    discovered: &[DiscoveredTest],
    finished_ids: &HashSet<u64>,
    finished: &mut Vec<TestCaseResult>,
) {
    for d in discovered {
        if !finished_ids.contains(&d.id) {
            finished.push(TestCaseResult {
                file: file.to_owned(),
                suite: d.suite.clone(),
                name: d.name.clone(),
                full_name: d.full_name.clone(),
                status: "not_run".to_owned(),
                duration_us: 0,
                stdout: String::new(),
                stderr: String::new(),
                error_message: Some("Not executed because an earlier test in this file timed out or crashed".to_owned()),
                error_diff: None,
                error_stack: None,
            });
        }
    }
}

// ==================== Internal Worker Process (`kodra __test-worker`) ====================

pub fn cmd_test_worker(opts: TestWorkerOpts) -> i32 {
    emit_evt(|w| {
        w.key_str("event", "FILE_STARTED");
        w.key_str("file", &opts.file);
    });

    let raw_src = match fs::read_to_string(&opts.file) {
        Ok(s) => s,
        Err(e) => {
            emit_file_finished(&opts.file, Some(&format!("Cannot read '{}': {e}", opts.file)));
            return EXIT_CODE_ERROR;
        }
    };

    let is_ts = is_ts_path(&opts.file) || is_dts_path(&opts.file) || is_tsx_path(&opts.file);
    let loaded = match build_loaded_module(&opts.file, raw_src, false) {
        Ok(l) => l,
        Err(e) => {
            emit_file_finished(&opts.file, Some(&e.message));
            return EXIT_CODE_ERROR;
        }
    };

    let mut vm = make_vm(opts.use_jit, true);
    vm.fail_on_pending_await = true;
    vm.max_output_bytes = MAX_OUTPUT_BYTES_PER_TEST;
    configure_cli_loader(&mut vm, Some(&opts.file), is_ts);

    // Install test harness API (`describe`, `test`, `it`, `expect`, `assert`, hooks)
    if let Err(e) = vm.eval(TEST_HARNESS_JS) {
        emit_file_finished(&opts.file, Some(&format!("Internal test harness error: {e}")));
        return EXIT_INTERNAL_ERROR;
    }

    // Load & discover tests in the target file (preserving original `.ts` source for stack traces!)
    let is_mod = is_module_path(&opts.file) || source_looks_like_esm(loaded.executable_str());
    let load_res = if is_mod {
        let canonical = fs::canonicalize(&opts.file)
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|_| opts.file.clone());
        kodra_vm::modules::eval_module_loaded(&mut vm, &canonical, loaded).map(|_| ())
    } else {
        let kind = source_kind_for_path(&opts.file, is_ts, false);
        let original = match &loaded.transform {
            kodra_vm::SourceTransform::Identity => None,
            _ => Some(loaded.original_source.as_str()),
        };
        vm.eval_with_source(EvalSource {
            filename: &opts.file,
            executable: loaded.executable_str(),
            original,
            kind,
            offset_map: loaded.offset_map(),
        })
        .map(|_| ())
    };

    if let Err(e) = load_res {
        let diag = vm.runtime_error_to_diagnostic(&e);
        let rendered = render_human(&diag, &vm.sources, false);
        emit_file_finished(&opts.file, Some(rendered.trim()));
        return EXIT_CODE_ERROR;
    }

    // Read discovered tests metadata
    let count_val = vm.eval("globalThis.__kodraTestState.tests.length");
    let total = match count_val {
        Ok(v) => v.as_int().unwrap_or(0) as usize,
        Err(e) => {
            emit_file_finished(&opts.file, Some(&e.message));
            return EXIT_INTERNAL_ERROR;
        }
    };

    let has_only = vm
        .eval("globalThis.__kodraTestState.hasOnly")
        .ok()
        .is_some_and(|v| v == kodra_vm::Value::TRUE);

    struct Meta {
        id: usize,
        skip: bool,
        only: bool,
    }
    let mut metas = Vec::with_capacity(total);
    for id in 0..total {
        let meta_json = vm
            .eval(&format!("JSON.stringify(globalThis.__kodraTestMeta({id}))"))
            .ok()
            .map(|v| vm.val_to_rust_string(v))
            .unwrap_or_default();
        if let Some(parsed) = parse_json(&meta_json) {
            let name = parsed
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_owned();
            let full_name = parsed
                .get("fullName")
                .and_then(|v| v.as_str())
                .unwrap_or(&name)
                .to_owned();
            let suite: Vec<String> = parsed
                .get("suite")
                .and_then(|v| v.as_arr())
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_str().map(str::to_owned))
                        .collect()
                })
                .unwrap_or_default();
            let skip = parsed.get("skip").and_then(|v| v.as_bool()).unwrap_or(false);
            let only = parsed.get("only").and_then(|v| v.as_bool()).unwrap_or(false);

            if let Some(ref flt) = opts.filter {
                if !full_name.contains(flt.as_str()) {
                    continue;
                }
            }

            emit_evt(|w| {
                w.key_str("event", "TEST_DISCOVERED");
                w.key_u64("id", id as u64);
                w.key_arr("suite", |w| {
                    for s in &suite {
                        w.str_val(s);
                    }
                });
                w.key_str("name", &name);
                w.key_str("full_name", &full_name);
            });

            metas.push(Meta {
                id,
                skip,
                only,
            });
        }
    }

    if opts.list_only {
        emit_file_finished(&opts.file, None);
        return EXIT_OK;
    }

    let mut any_fail = false;
    for m in &metas {
        if m.skip || (has_only && !m.only) {
            emit_evt(|w| {
                w.key_str("event", "TEST_FINISHED");
                w.key_u64("id", m.id as u64);
                w.key_str("status", "skip");
                w.key_u64("duration_us", 0);
                w.key_str("stdout", "");
                w.key_str("stderr", "");
            });
            continue;
        }

        emit_evt(|w| {
            w.key_str("event", "TEST_STARTED");
            w.key_u64("id", m.id as u64);
        });

        vm.output_lines.clear();
        vm.stderr_lines.clear();
        vm.output_events.clear();
        vm.output_bytes_recorded = 0;
        vm.output_truncated = false;
        vm.unsettled_awaits = 0;
        let t0 = Instant::now();
        let run_res = vm.eval(&format!("globalThis.__kodraRunOne({})", m.id));
        let dur_us = t0.elapsed().as_micros() as u64;

        let mut captured_stdout = vm.output_lines.join("\n");
        let stdout_trunc = truncate_utf8_with_notice(&mut captured_stdout, MAX_OUTPUT_BYTES_PER_TEST);
        let mut captured_stderr = vm.stderr_lines.join("\n");
        let stderr_trunc = truncate_utf8_with_notice(&mut captured_stderr, MAX_OUTPUT_BYTES_PER_TEST);
        if vm.output_truncated && !stdout_trunc && !stderr_trunc {
            let target = if !captured_stdout.is_empty() || captured_stderr.is_empty() {
                &mut captured_stdout
            } else {
                &mut captured_stderr
            };
            if !target.is_empty() {
                target.push('\n');
            }
            target.push_str("...[output truncated]");
        }

        match run_res {
            Err(e) => {
                any_fail = true;
                emit_evt(|w| {
                    w.key_str("event", "TEST_FINISHED");
                    w.key_u64("id", m.id as u64);
                    w.key_str("status", "fail");
                    w.key_u64("duration_us", dur_us);
                    w.key_str("stdout", &captured_stdout);
                    w.key_str("stderr", &captured_stderr);
                    w.key_str("error_message", &e.message);
                });
                if opts.bail {
                    break;
                }
            }
            Ok(_) => {
                let res_json = vm
                    .eval("JSON.stringify(globalThis.__kodraLastOutcome)")
                    .ok()
                    .map(|v| vm.val_to_rust_string(v))
                    .unwrap_or_default();
                let parsed = parse_json(&res_json);
                let settled = parsed
                    .as_ref()
                    .and_then(|p| p.get("settled"))
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let passed = parsed
                    .as_ref()
                    .and_then(|p| p.get("ok"))
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);

                if settled && passed && vm.unsettled_awaits == 0 {
                    emit_evt(|w| {
                        w.key_str("event", "TEST_FINISHED");
                        w.key_u64("id", m.id as u64);
                        w.key_str("status", "pass");
                        w.key_u64("duration_us", dur_us);
                        w.key_str("stdout", &captured_stdout);
                        w.key_str("stderr", &captured_stderr);
                    });
                } else {
                    any_fail = true;
                    let (msg, diff, stack) = if !settled || vm.unsettled_awaits > 0 {
                        (
                            "Async test returned a Promise or awaited a Promise that never settled (KODRA_E3009)".to_owned(),
                            None,
                            None,
                        )
                    } else {
                        let p = parsed.as_ref();
                        let msg = p
                            .and_then(|x| x.get("message"))
                            .and_then(|v| v.as_str())
                            .unwrap_or("Test failed")
                            .to_owned();
                        let diff = p
                            .and_then(|x| x.get("diff"))
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.is_empty())
                            .map(str::to_owned);
                        let stack = p
                            .and_then(|x| x.get("stack"))
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.is_empty())
                            .map(str::to_owned);
                        (msg, diff, stack)
                    };
                    emit_evt(|w| {
                        w.key_str("event", "TEST_FINISHED");
                        w.key_u64("id", m.id as u64);
                        w.key_str("status", "fail");
                        w.key_u64("duration_us", dur_us);
                        w.key_str("stdout", &captured_stdout);
                        w.key_str("stderr", &captured_stderr);
                        w.key_str("error_message", &msg);
                        if let Some(ref d) = diff {
                            w.key_str("error_diff", d);
                        }
                        if let Some(ref st) = stack {
                            w.key_str("error_stack", st);
                        }
                    });
                    if opts.bail {
                        break;
                    }
                }
            }
        }
    }

    // Run afterAll hooks
    let _ = vm.eval("globalThis.__kodraRunAfterAll()");

    emit_file_finished(&opts.file, None);
    if any_fail {
        EXIT_CODE_ERROR
    } else {
        EXIT_OK
    }
}

fn truncate_utf8_with_notice(s: &mut String, max_bytes: usize) -> bool {
    if s.len() > max_bytes {
        let mut end = max_bytes;
        while end > 0 && !s.is_char_boundary(end) {
            end -= 1;
        }
        s.truncate(end);
        s.push_str("\n...[output truncated]");
        true
    } else {
        false
    }
}

fn emit_evt<F: FnOnce(&mut JsonWriter)>(f: F) {
    let mut w = JsonWriter::new();
    w.begin_obj();
    f(&mut w);
    w.end_obj();
    println!("{EVT_PREFIX}{}", w.finish());
}

fn emit_file_finished(file: &str, err: Option<&str>) {
    emit_evt(|w| {
        w.key_str("event", "FILE_FINISHED");
        w.key_str("file", file);
        w.key_opt_str("error", err);
    });
}

// ==================== Discovery & Reporting ====================

fn collect_test_files(dir: &Path, visited: &mut HashSet<PathBuf>, out: &mut Vec<PathBuf>) {
    let canon = dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf());
    if !visited.insert(canon) {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if p.is_dir() {
            if !IGNORED_DIRS.contains(&name_str.as_ref()) {
                collect_test_files(&p, visited, out);
            }
        } else if p.is_file() && is_test_filename(&name_str) {
            out.push(p);
        }
    }
}

fn is_test_filename(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    for pat in [
        ".test.js",
        ".test.mjs",
        ".test.ts",
        ".test.mts",
        ".spec.js",
        ".spec.mjs",
        ".spec.ts",
        ".spec.mts",
    ] {
        if lower.ends_with(pat) {
            return true;
        }
    }
    false
}

fn emit_test_cli_error(opts: &TestOpts, msg: &str, started: Instant, exit_code: i32) -> i32 {
    if opts.json {
        let mut w = JsonWriter::new();
        w.begin_obj();
        w.key_u32("schema_version", SCHEMA_VERSION);
        w.key_str("command", "test");
        w.key_bool("ok", false);
        w.key_i64("exit_code", exit_code as i64);
        w.key_str("error", msg);
        w.key_u64("duration_us", started.elapsed().as_micros() as u64);
        w.end_obj();
        println!("{}", w.finish());
    } else {
        eprintln!("error: {msg}");
    }
    exit_code
}

fn emit_test_report(
    opts: &TestOpts,
    files: Vec<FileRunResult>,
    started: Instant,
    exit_code: i32,
) -> i32 {
    let elapsed_us = started.elapsed().as_micros() as u64;
    let mut passed = 0u64;
    let mut failed = 0u64;
    let mut skipped = 0u64;
    let mut timed_out = 0u64;
    let mut crashed = 0u64;
    let mut not_run = 0u64;

    for f in &files {
        if f.load_error.is_some() {
            failed += 1;
        }
        for t in &f.tests {
            match t.status.as_str() {
                "pass" => passed += 1,
                "fail" => failed += 1,
                "skip" => skipped += 1,
                "timeout" => timed_out += 1,
                "crash" => crashed += 1,
                "not_run" => not_run += 1,
                _ => {}
            }
        }
    }

    if opts.json {
        let mut w = JsonWriter::new();
        w.begin_obj();
        w.key_u32("schema_version", SCHEMA_VERSION);
        w.key_str("command", "test");
        w.key_bool("ok", exit_code == EXIT_OK);
        w.key_i64("exit_code", exit_code as i64);
        w.key_bool("list_only", opts.list_only);
        w.key_usize("files_total", files.len());
        w.key_u64("passed", passed);
        w.key_u64("failed", failed);
        w.key_u64("skipped", skipped);
        w.key_u64("timed_out", timed_out);
        w.key_u64("crashed", crashed);
        w.key_u64("not_run", not_run);
        w.key_u64("duration_us", elapsed_us);

        w.key_arr("files", |w| {
            for f in &files {
                w.begin_obj();
                w.key_str("file", &f.file);
                w.key_opt_str("load_error", f.load_error.as_deref());
                w.key_u64("duration_us", f.duration_us);
                w.key_usize("tests_count", f.tests.len());
                w.end_obj();
            }
        });

        w.key_arr("tests", |w| {
            for f in &files {
                for t in &f.tests {
                    w.begin_obj();
                    w.key_str("file", &t.file);
                    w.key_arr("suite", |w| {
                        for s in &t.suite {
                            w.str_val(s);
                        }
                    });
                    w.key_str("name", &t.name);
                    w.key_str("full_name", &t.full_name);
                    w.key_str("status", &t.status);
                    w.key_u64("duration_us", t.duration_us);
                    if !t.stdout.is_empty() {
                        w.key_str("stdout", &t.stdout);
                    }
                    if !t.stderr.is_empty() {
                        w.key_str("stderr", &t.stderr);
                    }
                    if t.error_message.is_some() {
                        w.key_obj("error", |w| {
                            w.key_opt_str("message", t.error_message.as_deref());
                            w.key_opt_str("diff", t.error_diff.as_deref());
                            w.key_opt_str("stack", t.error_stack.as_deref());
                        });
                    } else {
                        w.key_null("error");
                    }
                    w.end_obj();
                }
            }
        });
        w.end_obj();
        println!("{}", w.finish());
        return exit_code;
    }

    let (green, red, yellow, cyan, bold, dim, reset) = if opts.color {
        (
            "\x1b[32m", "\x1b[31m", "\x1b[33m", "\x1b[36m", "\x1b[1m", "\x1b[2m", "\x1b[0m",
        )
    } else {
        ("", "", "", "", "", "", "")
    };

    if opts.list_only {
        for f in &files {
            for t in &f.tests {
                println!("{cyan}{}{reset} :: {}", f.file, t.full_name);
            }
        }
        return exit_code;
    }

    for f in &files {
        let file_bad = f.load_error.is_some()
            || f.tests
                .iter()
                .any(|t| matches!(t.status.as_str(), "fail" | "timeout" | "crash"));
        let badge = if file_bad {
            format!("{red}{bold}FAIL{reset}")
        } else {
            format!("{green}{bold}PASS{reset}")
        };
        println!(
            "{badge} {} {dim}({:.2} ms){reset}",
            f.file,
            f.duration_us as f64 / 1000.0
        );
        if let Some(ref le) = f.load_error {
            println!("  {red}✗ load error:{reset} {le}");
        }
        for t in &f.tests {
            let ms = t.duration_us as f64 / 1000.0;
            match t.status.as_str() {
                "pass" => println!("  {green}✓{reset} {} {dim}({ms:.2} ms){reset}", t.full_name),
                "skip" => println!("  {yellow}○{reset} {} {dim}(skipped){reset}", t.full_name),
                "not_run" => println!("  {yellow}-{reset} {} {dim}(not run){reset}", t.full_name),
                st => {
                    println!("  {red}✗{reset} {} {red}[{st}]{reset} {dim}({ms:.2} ms){reset}", t.full_name);
                    if let Some(ref msg) = t.error_message {
                        for line in msg.lines() {
                            println!("      {red}{line}{reset}");
                        }
                    }
                    if let Some(ref diff) = t.error_diff {
                        for line in diff.lines() {
                            println!("      {line}");
                        }
                    }
                }
            }
        }
    }

    let ms = elapsed_us as f64 / 1000.0;
    println!();
    if exit_code == EXIT_OK {
        println!(
            "{green}{bold}Tests:{reset} {green}{passed} passed{reset}, {yellow}{skipped} skipped{reset} across {} file(s) in {ms:.2} ms",
            files.len()
        );
    } else {
        println!(
            "{red}{bold}Tests:{reset} {red}{failed} failed{reset}, {red}{timed_out} timed out{reset}, {red}{crashed} crashed{reset}, {green}{passed} passed{reset}, {yellow}{skipped} skipped{reset}, {yellow}{not_run} not run{reset} across {} file(s) in {ms:.2} ms",
            files.len()
        );
    }

    exit_code
}

// ==================== Injected JS Test Harness ====================

const TEST_HARNESS_JS: &str = r#"
(function () {
  const MAX_DEPTH = 64;
  const MAX_FMT_LEN = 2048;

  const rootSuite = {
    name: null,
    parent: null,
    beforeAll: [],
    afterAll: [],
    beforeEach: [],
    afterEach: [],
    beforeAllRan: false,
    skip: false,
    only: false,
  };
  let curSuite = rootSuite;
  const state = {
    tests: [],
    allSuites: [rootSuite],
    hasOnly: false,
  };
  globalThis.__kodraTestState = state;
  globalThis.__kodraLastOutcome = null;

  function makeAssertionError(message, diff) {
    const err = new Error(message);
    err.name = "AssertionError";
    if (diff) err.__kodraDiff = diff;
    return err;
  }

  function safeFormat(val, depth, seen) {
    if (depth === undefined) depth = 0;
    if (!seen) seen = new Set();
    if (val === undefined) return "undefined";
    if (val === null) return "null";
    const t = typeof val;
    if (t === "boolean") return val ? "true" : "false";
    if (t === "number") return Object.is(val, -0) ? "-0" : String(val);
    if (t === "bigint") return String(val) + "n";
    if (t === "symbol") return String(val);
    if (t === "string") return JSON.stringify(val);
    if (t === "function") return "[Function" + (val.name ? ": " + val.name : "") + "]";
    if (seen.has(val)) return "[Circular]";
    if (depth >= 8) return "[Object]";
    if (val instanceof Date) return "Date(" + val.toISOString() + ")";
    if (val instanceof RegExp) return String(val);
    if (val instanceof Error) return val.name + ": " + val.message;
    seen.add(val);
    let out;
    if (Array.isArray(val)) {
      const items = [];
      const lim = Math.min(val.length, 32);
      for (let i = 0; i < lim; i++) {
        if (!Object.prototype.hasOwnProperty.call(val, i)) items.push("<empty>");
        else items.push(safeFormat(val[i], depth + 1, seen));
      }
      if (val.length > lim) items.push("... " + (val.length - lim) + " more");
      out = "[" + items.join(", ") + "]";
    } else if (val instanceof Map) {
      const items = [];
      let c = 0;
      for (const [k, v] of val) {
        if (c++ >= 20) { items.push("..."); break; }
        items.push(safeFormat(k, depth + 1, seen) + " => " + safeFormat(v, depth + 1, seen));
      }
      out = "Map(" + val.size + ") { " + items.join(", ") + " }";
    } else if (val instanceof Set) {
      const items = [];
      let c = 0;
      for (const v of val) {
        if (c++ >= 20) { items.push("..."); break; }
        items.push(safeFormat(v, depth + 1, seen));
      }
      out = "Set(" + val.size + ") { " + items.join(", ") + " }";
    } else if (ArrayBuffer.isView(val)) {
      const len = val.length !== undefined ? val.length : val.byteLength;
      out = (val.constructor ? val.constructor.name : "TypedArray") + "(" + len + ")";
    } else {
      const keys = Object.keys(val);
      const items = [];
      const lim = Math.min(keys.length, 24);
      for (let i = 0; i < lim; i++) {
        const k = keys[i];
        const desc = Object.getOwnPropertyDescriptor(val, k);
        if (desc && (desc.get || desc.set)) {
          items.push(k + ": [Getter/Setter]");
        } else {
          items.push(k + ": " + safeFormat(val[k], depth + 1, seen));
        }
      }
      if (keys.length > lim) items.push("... " + (keys.length - lim) + " more");
      out = "{ " + items.join(", ") + " }";
    }
    seen.delete(val);
    if (out.length > MAX_FMT_LEN) out = out.slice(0, MAX_FMT_LEN) + "...";
    return out;
  }

  function deepEqual(a, b, strict, depth, pairs) {
    if (Object.is(a, b)) return true;
    if (!strict && a === b) return true; // +0 === -0 in non-strict toEqual
    if (a === null || b === null || typeof a !== "object" || typeof b !== "object") {
      return false;
    }
    if (depth > MAX_DEPTH) return false;

    let seenSet = pairs.get(a);
    if (seenSet) {
      if (seenSet.has(b)) return true;
      seenSet.add(b);
    } else {
      seenSet = new Set();
      seenSet.add(b);
      pairs.set(a, seenSet);
    }

    if (strict && Object.getPrototypeOf(a) !== Object.getPrototypeOf(b)) return false;

    if (a instanceof Date || b instanceof Date) {
      if (!(a instanceof Date && b instanceof Date)) return false;
      return Object.is(a.getTime(), b.getTime());
    }
    if (a instanceof RegExp || b instanceof RegExp) {
      if (!(a instanceof RegExp && b instanceof RegExp)) return false;
      return a.source === b.source && a.flags === b.flags;
    }
    if (ArrayBuffer.isView(a) || ArrayBuffer.isView(b)) {
      if (!(ArrayBuffer.isView(a) && ArrayBuffer.isView(b))) return false;
      if (a.byteLength !== b.byteLength) return false;
      if (strict && a.constructor !== b.constructor) return false;
      const ua = new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
      const ub = new Uint8Array(b.buffer, b.byteOffset, b.byteLength);
      for (let i = 0; i < ua.length; i++) if (ua[i] !== ub[i]) return false;
      return true;
    }
    if (a instanceof ArrayBuffer || b instanceof ArrayBuffer) {
      if (!(a instanceof ArrayBuffer && b instanceof ArrayBuffer)) return false;
      if (a.byteLength !== b.byteLength) return false;
      const ua = new Uint8Array(a);
      const ub = new Uint8Array(b);
      for (let i = 0; i < ua.length; i++) if (ua[i] !== ub[i]) return false;
      return true;
    }
    if (a instanceof Map || b instanceof Map) {
      if (!(a instanceof Map && b instanceof Map)) return false;
      if (a.size !== b.size) return false;
      for (const [k, v] of a) {
        if (!b.has(k) || !deepEqual(v, b.get(k), strict, depth + 1, pairs)) return false;
      }
      return true;
    }
    if (a instanceof Set || b instanceof Set) {
      if (!(a instanceof Set && b instanceof Set)) return false;
      if (a.size !== b.size) return false;
      for (const v of a) {
        if (!b.has(v)) return false;
      }
      return true;
    }
    if (Array.isArray(a) || Array.isArray(b)) {
      if (!(Array.isArray(a) && Array.isArray(b))) return false;
      if (a.length !== b.length) return false;
      for (let i = 0; i < a.length; i++) {
        if (strict && (Object.prototype.hasOwnProperty.call(a, i) !== Object.prototype.hasOwnProperty.call(b, i))) return false;
        if (!deepEqual(a[i], b[i], strict, depth + 1, pairs)) return false;
      }
      return true;
    }

    const keysA = Object.keys(a);
    const keysB = Object.keys(b);
    if (strict) {
      if (keysA.length !== keysB.length) return false;
      for (let i = 0; i < keysA.length; i++) {
        const k = keysA[i];
        if (!Object.prototype.hasOwnProperty.call(b, k)) return false;
        if (!deepEqual(a[k], b[k], true, depth + 1, pairs)) return false;
      }
      return true;
    } else {
      const allKeys = new Set(keysA);
      for (let i = 0; i < keysB.length; i++) allKeys.add(keysB[i]);
      for (const k of allKeys) {
        const hasA = Object.prototype.hasOwnProperty.call(a, k);
        const hasB = Object.prototype.hasOwnProperty.call(b, k);
        if (hasA && hasB) {
          if (!deepEqual(a[k], b[k], false, depth + 1, pairs)) return false;
        } else if (hasA && a[k] !== undefined) {
          return false;
        } else if (hasB && b[k] !== undefined) {
          return false;
        }
      }
      return true;
    }
  }

  function makeDiff(expected, received) {
    return "Expected: " + safeFormat(expected) + "\nReceived: " + safeFormat(received);
  }

  function suitePath(suite) {
    const out = [];
    let cur = suite;
    while (cur && cur.name !== null) {
      out.push(cur.name);
      cur = cur.parent;
    }
    out.reverse();
    return out;
  }

  function suiteChain(suite) {
    const out = [];
    let cur = suite;
    while (cur) {
      out.push(cur);
      cur = cur.parent;
    }
    out.reverse();
    return out;
  }

  function defineSuite(name, fn, skip, only) {
    const child = {
      name: String(name),
      parent: curSuite,
      beforeAll: [],
      afterAll: [],
      beforeEach: [],
      afterEach: [],
      beforeAllRan: false,
      skip: skip || curSuite.skip,
      only: only || curSuite.only,
    };
    if (only) state.hasOnly = true;
    state.allSuites.push(child);
    const prev = curSuite;
    curSuite = child;
    try {
      fn();
    } finally {
      curSuite = prev;
    }
  }

  function describe(name, fn) { defineSuite(name, fn, false, false); }
  describe.skip = function (name, fn) { defineSuite(name, fn, true, false); };
  describe.only = function (name, fn) { defineSuite(name, fn, false, true); };

  function defineTest(name, fn, skip, only) {
    if (only) state.hasOnly = true;
    const sp = suitePath(curSuite);
    const nm = String(name);
    const fullName = sp.length > 0 ? sp.join(" > ") + " > " + nm : nm;
    state.tests.push({
      suite: curSuite,
      suiteNames: sp,
      name: nm,
      fullName: fullName,
      fn: fn,
      skip: skip || curSuite.skip || typeof fn !== "function",
      only: only || curSuite.only,
    });
  }

  function test(name, fn) { defineTest(name, fn, false, false); }
  test.skip = function (name, fn) { defineTest(name, fn, true, false); };
  test.only = function (name, fn) { defineTest(name, fn, false, true); };

  function beforeEach(fn) { curSuite.beforeEach.push(fn); }
  function afterEach(fn) { curSuite.afterEach.push(fn); }
  function beforeAll(fn) { curSuite.beforeAll.push(fn); }
  function afterAll(fn) { curSuite.afterAll.push(fn); }

  function buildMatchers(actual, negated) {
    function check(cond, msg, diff) {
      const ok = negated ? !cond : cond;
      if (!ok) {
        throw makeAssertionError(negated ? "Expected NOT: " + msg : msg, diff);
      }
    }
    return {
      toBe(expected) {
        check(Object.is(actual, expected), "expect(received).toBe(expected)", makeDiff(expected, actual));
      },
      toEqual(expected) {
        check(deepEqual(actual, expected, false, 0, new Map()), "expect(received).toEqual(expected)", makeDiff(expected, actual));
      },
      toStrictEqual(expected) {
        check(deepEqual(actual, expected, true, 0, new Map()), "expect(received).toStrictEqual(expected)", makeDiff(expected, actual));
      },
      toBeTruthy() {
        check(Boolean(actual), "expect(received).toBeTruthy()", "Received: " + safeFormat(actual));
      },
      toBeFalsy() {
        check(!Boolean(actual), "expect(received).toBeFalsy()", "Received: " + safeFormat(actual));
      },
      toBeNull() {
        check(actual === null, "expect(received).toBeNull()", makeDiff(null, actual));
      },
      toBeUndefined() {
        check(actual === undefined, "expect(received).toBeUndefined()", makeDiff(undefined, actual));
      },
      toBeDefined() {
        check(actual !== undefined, "expect(received).toBeDefined()", "Received: undefined");
      },
      toBeNaN() {
        check(Number.isNaN(actual), "expect(received).toBeNaN()", "Received: " + safeFormat(actual));
      },
      toBeGreaterThan(n) {
        check(actual > n, "expect(received).toBeGreaterThan(" + n + ")", "Received: " + safeFormat(actual));
      },
      toBeGreaterThanOrEqual(n) {
        check(actual >= n, "expect(received).toBeGreaterThanOrEqual(" + n + ")", "Received: " + safeFormat(actual));
      },
      toBeLessThan(n) {
        check(actual < n, "expect(received).toBeLessThan(" + n + ")", "Received: " + safeFormat(actual));
      },
      toBeLessThanOrEqual(n) {
        check(actual <= n, "expect(received).toBeLessThanOrEqual(" + n + ")", "Received: " + safeFormat(actual));
      },
      toBeCloseTo(expected, digits) {
        const d = digits === undefined ? 2 : digits;
        const pass = Math.abs(actual - expected) < Math.pow(10, -d) / 2;
        check(pass, "expect(received).toBeCloseTo(" + expected + ", " + d + ")", makeDiff(expected, actual));
      },
      toContain(item) {
        let ok = false;
        if (typeof actual === "string") ok = actual.includes(String(item));
        else if (Array.isArray(actual)) ok = actual.includes(item);
        else if (actual instanceof Set) ok = actual.has(item);
        check(ok, "expect(received).toContain(expected)", makeDiff(item, actual));
      },
      toHaveLength(len) {
        const got = actual != null ? actual.length : undefined;
        check(got === len, "expect(received).toHaveLength(" + len + ")", makeDiff(len, got));
      },
      toMatch(pattern) {
        const s = String(actual);
        const ok = pattern instanceof RegExp ? pattern.test(s) : s.includes(String(pattern));
        check(ok, "expect(received).toMatch(" + safeFormat(pattern) + ")", "Received: " + safeFormat(s));
      },
      toHaveProperty(key, val) {
        const has = actual != null && Object.prototype.hasOwnProperty.call(actual, key);
        if (arguments.length >= 2) {
          check(has && deepEqual(actual[key], val, false, 0, new Map()), "expect(received).toHaveProperty(" + safeFormat(key) + ")", makeDiff(val, has ? actual[key] : undefined));
        } else {
          check(has, "expect(received).toHaveProperty(" + safeFormat(key) + ")", "Received: " + safeFormat(actual));
        }
      },
      toBeInstanceOf(ctor) {
        check(actual instanceof ctor, "expect(received).toBeInstanceOf(" + (ctor && ctor.name ? ctor.name : "ctor") + ")", "Received: " + safeFormat(actual));
      },
      toThrow(expected) {
        if (typeof actual !== "function") {
          throw makeAssertionError("expect(received).toThrow() requires a function", "Received: " + safeFormat(actual));
        }
        let threw = false;
        let caught;
        try {
          actual();
        } catch (e) {
          threw = true;
          caught = e;
        }
        if (expected === undefined) {
          check(threw, "expect(fn).toThrow()", threw ? "Threw: " + safeFormat(caught) : "Function did not throw");
          return;
        }
        let matched = false;
        if (threw) {
          const msg = caught && caught.message !== undefined ? String(caught.message) : String(caught);
          if (typeof expected === "string") matched = msg.includes(expected);
          else if (expected instanceof RegExp) matched = expected.test(msg);
          else if (typeof expected === "function") matched = caught instanceof expected;
        }
        check(threw && matched, "expect(fn).toThrow(" + safeFormat(expected) + ")", threw ? "Threw: " + safeFormat(caught) : "Function did not throw");
      },
    };
  }

  function expect(actual) {
    const m = buildMatchers(actual, false);
    m.not = buildMatchers(actual, true);
    return m;
  }

  function assert(cond, msg) {
    if (!cond) throw makeAssertionError(msg || "Assertion failed", "Received falsy value: " + safeFormat(cond));
  }
  assert.ok = assert;
  assert.equal = function (a, b, msg) {
    if (a != b) throw makeAssertionError(msg || "assert.equal failed", makeDiff(b, a));
  };
  assert.strictEqual = function (a, b, msg) {
    if (!Object.is(a, b)) throw makeAssertionError(msg || "assert.strictEqual failed", makeDiff(b, a));
  };
  assert.notEqual = function (a, b, msg) {
    if (a == b) throw makeAssertionError(msg || "assert.notEqual failed", "Both values equal: " + safeFormat(a));
  };
  assert.notStrictEqual = function (a, b, msg) {
    if (Object.is(a, b)) throw makeAssertionError(msg || "assert.notStrictEqual failed", "Both values strictly equal: " + safeFormat(a));
  };
  assert.deepEqual = function (a, b, msg) {
    if (!deepEqual(a, b, false, 0, new Map())) throw makeAssertionError(msg || "assert.deepEqual failed", makeDiff(b, a));
  };
  assert.deepStrictEqual = function (a, b, msg) {
    if (!deepEqual(a, b, true, 0, new Map())) throw makeAssertionError(msg || "assert.deepStrictEqual failed", makeDiff(b, a));
  };
  assert.throws = function (fn, expected, msg) {
    try {
      expect(fn).toThrow(expected);
    } catch (e) {
      if (msg) e.message = msg + ": " + e.message;
      throw e;
    }
  };
  assert.fail = function (msg) {
    throw makeAssertionError(msg || "assert.fail()");
  };

  globalThis.describe = describe;
  globalThis.test = test;
  globalThis.it = test;
  globalThis.beforeEach = beforeEach;
  globalThis.afterEach = afterEach;
  globalThis.beforeAll = beforeAll;
  globalThis.afterAll = afterAll;
  globalThis.expect = expect;
  globalThis.assert = assert;

  globalThis.__kodraTestMeta = function (id) {
    const t = state.tests[id];
    return {
      name: t.name,
      fullName: t.fullName,
      suite: t.suiteNames,
      skip: t.skip,
      only: t.only,
    };
  };

  globalThis.__kodraRunOne = function (id) {
    const t = state.tests[id];
    const chain = suiteChain(t.suite);
    globalThis.__kodraLastOutcome = { settled: false, ok: false, message: "", diff: "", stack: "" };

    function isThenable(v) {
      return v !== null && (typeof v === "object" || typeof v === "function") && typeof v.then === "function";
    }

    function runSteps(steps, idx, onDone, onFail) {
      while (idx < steps.length) {
        let res;
        try {
          res = steps[idx]();
        } catch (e) {
          onFail(e);
          return;
        }
        idx++;
        if (isThenable(res)) {
          res.then(
            function () { runSteps(steps, idx, onDone, onFail); },
            function (e) { onFail(e); }
          );
          return;
        }
      }
      onDone();
    }

    const beforeSteps = [];
    for (let i = 0; i < chain.length; i++) {
      if (!chain[i].beforeAllRan) {
        chain[i].beforeAllRan = true;
        for (let j = 0; j < chain[i].beforeAll.length; j++) {
          beforeSteps.push(chain[i].beforeAll[j]);
        }
      }
    }
    for (let i = 0; i < chain.length; i++) {
      for (let j = 0; j < chain[i].beforeEach.length; j++) {
        beforeSteps.push(chain[i].beforeEach[j]);
      }
    }
    beforeSteps.push(t.fn);

    const afterSteps = [];
    for (let i = chain.length - 1; i >= 0; i--) {
      for (let j = 0; j < chain[i].afterEach.length; j++) {
        afterSteps.push(chain[i].afterEach[j]);
      }
    }

    function finishErr(err) {
      const msg = err && err.message !== undefined ? (err.name ? err.name + ": " + err.message : String(err.message)) : String(err);
      const diff = err && err.__kodraDiff ? String(err.__kodraDiff) : "";
      const stack = err && err.stack ? String(err.stack) : "";
      globalThis.__kodraLastOutcome = { settled: true, ok: false, message: msg, diff: diff, stack: stack };
    }

    function runAfter(hadErr, origErr) {
      runSteps(
        afterSteps,
        0,
        function () {
          if (hadErr) finishErr(origErr);
          else globalThis.__kodraLastOutcome = { settled: true, ok: true, message: "", diff: "", stack: "" };
        },
        function (afterErr) {
          finishErr(hadErr ? origErr : afterErr);
        }
      );
    }

    runSteps(
      beforeSteps,
      0,
      function () { runAfter(false, null); },
      function (err) { runAfter(true, err); }
    );
  };

  globalThis.__kodraRunAfterAll = function () {
    for (let i = state.allSuites.length - 1; i >= 0; i--) {
      const s = state.allSuites[i];
      if (s.beforeAllRan) {
        for (let j = 0; j < s.afterAll.length; j++) {
          try { s.afterAll[j](); } catch (_) {}
        }
      }
    }
  };
})();
"#;

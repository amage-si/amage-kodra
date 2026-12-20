//! `kodra run`, `kodra eval`, `kodra disasm`, and `kodra explain` subcommands
//! wired end-to-end into Pilar 1 (`kodra-diag`, `LazyCraneliftJit`, `LoadedModule`,
//! `EvalSource`, `VmStats`, `TraceBuffer`, and `disassemble_program_with_sources`).

use crate::args::{
    DisasmOpts, EvalOpts, RunOpts, SandboxCliOpts, EXIT_CLI_ERROR, EXIT_CODE_ERROR, EXIT_OK,
    EXIT_TIMEOUT,
};
use crate::diag_bridge::{
    diag_cli_error, diag_from_compile_error, diag_from_parse_error, diag_from_runtime_error,
    diag_from_ts_error, diag_io_error, format_vm_stats_human, render_human, source_kind_for_path,
    ts_offset_map,
};
use crate::loader::{build_loaded_module, is_module_path, source_looks_like_esm, CliModuleLoader};
use crate::ts_hints::convert_ts_type_table_with_code;
use kodra_ast::Interner;
use kodra_diag::codes;
use kodra_diag::json::{
    write_diagnostic_json, write_jit_trace_json, write_output_events_json,
    write_value_summary_json, write_vm_stats_json, JsonWriter, SCHEMA_VERSION,
};
use kodra_diag::{Diagnostic, SourceTable};
use kodra_jit::LazyCraneliftJit;
use kodra_ts::{is_dts_path, is_ts_path, is_tsx_path, strip_typescript_with_options, StripOptions};
use kodra_vm::{EvalSource, LoadedModule, SandboxConfig, TerminationReason, Vm};
use std::env;
use std::fs;
use std::io::Read;
use std::path::Path;
use std::time::Instant;

const DEFAULT_JSON_OUTPUT_BUDGET: usize = 4 * 1024 * 1024;

pub fn make_vm(use_jit: bool, capture_output: bool) -> Vm {
    let mut vm = Vm::new();
    vm.jit_enabled = use_jit;
    vm.capture_output = capture_output;
    vm.separate_stderr = true;
    if capture_output {
        vm.record_output_events = true;
        vm.max_output_bytes = DEFAULT_JSON_OUTPUT_BUDGET;
    }
    if use_jit {
        match env::var("KODRA_APEX").ok().as_deref() {
            Some("cranelift") | Some("0") => {
                // Opt-in Cranelift Tier-2 fallback for head-to-head comparisons.
                vm.set_jit_backend(Box::new(LazyCraneliftJit::new()));
            }
            Some("hybrid") => {
                vm.set_jit_backend(Box::new(kodra_apex::HybridApexBackend::new(
                    LazyCraneliftJit::new(),
                )));
            }
            _ => {
                // Default in v0.9.0: 100% Zero-Cranelift Kodra Apex
                // (Baseline + Shape-Supercompiler v2 + O(N) Register-Pinned Loop Compiler + OSR).
                vm.set_jit_backend(Box::new(kodra_apex::ApexBackend::new()));
            }
        }
    }
    vm
}

fn apply_sandbox_cli_opts(vm: &mut Vm, opts: &SandboxCliOpts, json_mode: bool) {
    if !opts.is_active() {
        return;
    }
    let mut cfg = if opts.sandbox {
        SandboxConfig::convex_default()
    } else {
        SandboxConfig::unrestricted()
    };
    if let Some(ms) = opts.timeout_ms {
        cfg.timeout_ms = Some(ms);
    }
    if let Some(fuel) = opts.max_fuel {
        cfg.max_fuel = Some(fuel);
    }
    if let Some(mb) = opts.max_heap_mb {
        cfg.max_heap_bytes = Some(mb.saturating_mul(1024 * 1024));
    }
    if opts.no_eval {
        cfg.allow_eval = false;
    }
    if let Some(seed) = opts.seed {
        cfg.rng_seed = Some(seed);
    }
    if let Some(now) = opts.fixed_now_ms {
        cfg.fixed_now_ms = Some(now);
    }
    // Keep `--json` machine streams captured inside JSON; allow human CLI stdout otherwise.
    cfg.capture_console = json_mode;
    if json_mode {
        vm.record_output_events = true;
    }
    vm.configure_sandbox(cfg);
}

pub(crate) fn exit_code_for_runtime_error(err: &kodra_vm::RuntimeError) -> i32 {
    match err.termination {
        Some(TerminationReason::Timeout { .. }) => EXIT_TIMEOUT,
        _ => EXIT_CODE_ERROR,
    }
}

pub fn configure_cli_loader(vm: &mut Vm, file_path: Option<&str>, force_ts: bool) {
    let base_dir = file_path
        .and_then(|p| Path::new(p).parent())
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| env::current_dir().unwrap_or_default());
    vm.module_state.loader = Some(Box::new(CliModuleLoader::new(base_dir, force_ts)));
}

pub fn cmd_run(opts: RunOpts) -> i32 {
    let started = Instant::now();
    let is_ts = opts.force_ts
        || is_ts_path(&opts.file)
        || is_dts_path(&opts.file)
        || is_tsx_path(&opts.file);

    let raw_src = match fs::read_to_string(&opts.file) {
        Ok(s) => s,
        Err(e) => {
            let diag = diag_io_error(format!("Cannot read '{}': {e}", opts.file));
            return emit_run_error(
                "run",
                opts.json,
                opts.color,
                &diag,
                &SourceTable::new(),
                None,
                opts.show_stats,
                opts.trace_jit,
                started,
                EXIT_CLI_ERROR,
            );
        }
    };

    let mut vm = make_vm(opts.use_jit, opts.json);
    apply_sandbox_cli_opts(&mut vm, &opts.sandbox, opts.json);
    vm.trace_jit = opts.trace_jit;
    vm.trace_jit_stderr = opts.trace_jit && !opts.json;
    configure_cli_loader(&mut vm, Some(&opts.file), opts.force_ts);

    let (exec_src, offset_map, type_hints, transformed) = if is_ts {
        match strip_typescript_with_options(
            &raw_src,
            &StripOptions {
                filename: Some(opts.file.clone()),
            },
        ) {
            Ok(out) => {
                let hints = convert_ts_type_table_with_code(
                    &out.type_table,
                    &out.code,
                    Some(&mut vm.interner),
                );
                let hints = if hints.is_empty() { None } else { Some(hints) };
                (out.code, ts_offset_map(&out.offset_segments), hints, true)
            }
            Err(e) => {
                let kind = source_kind_for_path(&opts.file, true, opts.force_module);
                let sid = vm.sources.register(&opts.file, &raw_src, kind, None);
                let diag = diag_from_ts_error(&e, sid);
                return emit_run_error(
                    "run",
                    opts.json,
                    opts.color,
                    &diag,
                    &vm.sources,
                    Some(&vm),
                    opts.show_stats,
                    opts.trace_jit,
                    started,
                    EXIT_CODE_ERROR,
                );
            }
        }
    } else {
        (raw_src.clone(), None, None, false)
    };

    let is_mod = opts.force_module
        || is_module_path(&opts.file)
        || (is_ts && source_looks_like_esm(&exec_src));

    let res = if is_mod {
        let canonical = fs::canonicalize(&opts.file)
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|_| opts.file.clone());
        let mut loaded = if transformed {
            match offset_map {
                Some(map) => LoadedModule::lowered(raw_src, exec_src, map),
                None => LoadedModule::erased(raw_src, exec_src),
            }
        } else {
            LoadedModule::js(raw_src)
        };
        if let Some(hints) = type_hints {
            loaded = loaded.with_type_hints(hints);
        }
        kodra_vm::modules::eval_module_loaded(&mut vm, &canonical, loaded)
            .map(kodra_vm::Value::from_obj_id)
    } else {
        let kind = source_kind_for_path(&opts.file, is_ts, false);
        let original = if transformed {
            Some(raw_src.as_str())
        } else {
            None
        };
        if let Some(hints) = type_hints {
            vm.set_pending_type_hints(Some(hints));
        }
        vm.eval_with_source(EvalSource {
            filename: &opts.file,
            executable: &exec_src,
            original,
            kind,
            offset_map,
        })
    };

    let elapsed = started.elapsed();
    let elapsed_us = elapsed.as_micros() as u64;
    let elapsed_ms = elapsed.as_secs_f64() * 1000.0;

    match res {
        Ok(val) => {
            if !is_mod {
                if let Some(diag) = unhandled_rejected_promise_diag(&vm, val) {
                    return emit_run_error(
                        "run",
                        opts.json,
                        opts.color,
                        &diag,
                        &vm.sources,
                        Some(&vm),
                        opts.show_stats,
                        opts.trace_jit,
                        started,
                        EXIT_CODE_ERROR,
                    );
                }
            }
            if opts.json {
                let mut w = JsonWriter::new();
                w.begin_obj();
                w.key_u32("schema_version", SCHEMA_VERSION);
                w.key_str("command", "run");
                w.key_bool("ok", true);
                w.key_i64("exit_code", EXIT_OK as i64);
                w.key("result");
                if is_mod {
                    w.null_val();
                } else {
                    let s = vm.format_value_summary(val);
                    write_value_summary_json(&mut w, &s);
                }
                write_captured_streams(&mut w, &vm);
                w.key_arr("diagnostics", |_| {});
                if opts.show_stats {
                    let stats = vm.stats_snapshot();
                    w.key("stats");
                    write_vm_stats_json(&mut w, &stats);
                } else {
                    w.key_null("stats");
                }
                if opts.trace_jit {
                    w.key("jit_trace");
                    write_jit_trace_json(&mut w, &vm.jit_trace);
                }
                w.key_u64("duration_us", elapsed_us);
                w.end_obj();
                println!("{}", w.finish());
            } else {
                if opts.show_time {
                    eprintln!(
                        "[kodra{}] {elapsed_ms:.3} ms",
                        if opts.use_jit { "+jit" } else { "-interp" },
                    );
                }
                if opts.show_stats {
                    let stats = vm.stats_snapshot();
                    eprintln!("{}", format_vm_stats_human(&stats, elapsed_ms));
                }
            }
            EXIT_OK
        }
        Err(e) => {
            let diag = diag_from_runtime_error(&vm, &e);
            let exit_code = exit_code_for_runtime_error(&e);
            emit_run_error(
                "run",
                opts.json,
                opts.color,
                &diag,
                &vm.sources,
                Some(&vm),
                opts.show_stats,
                opts.trace_jit,
                started,
                exit_code,
            )
        }
    }
}

pub(crate) fn unhandled_rejected_promise_diag(vm: &Vm, val: kodra_vm::Value) -> Option<Diagnostic> {
    let oid = val.as_obj_id()?;
    let obj = vm.heap.objects.get(oid as usize)?;
    if obj.kind != kodra_vm::heap::ObjKind::Promise {
        return None;
    }
    let pd = vm.heap.promises.get(obj.extra as usize)?;
    if pd.state != kodra_vm::heap::PromiseState::Rejected {
        return None;
    }
    if kodra_vm::builtins::is_promise_handled(vm, oid) {
        return None;
    }
    let reason_str = vm.val_to_rust_string(pd.result);
    Some(Diagnostic::error(
        "UnhandledPromiseRejection",
        kodra_diag::Phase::Runtime,
        Some(kodra_diag::codes::E3007_UNCAUGHT_ERROR),
        format!("Unhandled promise rejection: {reason_str}"),
    ))
}

pub fn cmd_eval(opts: EvalOpts) -> i32 {
    let started = Instant::now();

    let raw_src = if opts.from_stdin {
        let mut buf = String::new();
        if let Err(e) = std::io::stdin().read_to_string(&mut buf) {
            let diag = diag_io_error(format!("Failed reading stdin: {e}"));
            return emit_run_error(
                "eval",
                opts.json,
                opts.color,
                &diag,
                &SourceTable::new(),
                None,
                opts.show_stats,
                opts.trace_jit,
                started,
                EXIT_CLI_ERROR,
            );
        }
        buf
    } else {
        opts.code.clone().unwrap_or_default()
    };

    let virtual_name = opts
        .stdin_filename
        .clone()
        .unwrap_or_else(|| "<eval>".to_owned());
    let is_ts = opts.force_ts
        || opts
            .stdin_filename
            .as_deref()
            .is_some_and(|f| is_ts_path(f) || is_dts_path(f) || is_tsx_path(f));

    let mut vm = make_vm(opts.use_jit, opts.json);
    apply_sandbox_cli_opts(&mut vm, &opts.sandbox, opts.json);
    vm.trace_jit = opts.trace_jit;
    vm.trace_jit_stderr = opts.trace_jit && !opts.json;
    configure_cli_loader(&mut vm, opts.stdin_filename.as_deref(), is_ts);

    let (exec_src, offset_map, type_hints, transformed) = if is_ts {
        match strip_typescript_with_options(
            &raw_src,
            &StripOptions {
                filename: opts.stdin_filename.clone(),
            },
        ) {
            Ok(out) => {
                let hints = convert_ts_type_table_with_code(
                    &out.type_table,
                    &out.code,
                    Some(&mut vm.interner),
                );
                let hints = if hints.is_empty() { None } else { Some(hints) };
                (out.code, ts_offset_map(&out.offset_segments), hints, true)
            }
            Err(e) => {
                let kind = source_kind_for_path(&virtual_name, true, opts.force_module);
                let sid = vm.sources.register(&virtual_name, &raw_src, kind, None);
                let diag = diag_from_ts_error(&e, sid);
                return emit_run_error(
                    "eval",
                    opts.json,
                    opts.color,
                    &diag,
                    &vm.sources,
                    Some(&vm),
                    opts.show_stats,
                    opts.trace_jit,
                    started,
                    EXIT_CODE_ERROR,
                );
            }
        }
    } else {
        (raw_src.clone(), None, None, false)
    };

    let is_mod = opts.force_module
        || opts.stdin_filename.as_deref().is_some_and(is_module_path)
        || (is_ts && source_looks_like_esm(&exec_src));

    let res = if is_mod {
        let cwd = env::current_dir().unwrap_or_default();
        let id = opts
            .stdin_filename
            .clone()
            .unwrap_or_else(|| cwd.join("<eval>.mjs").to_string_lossy().into_owned());
        let mut loaded = if transformed {
            match offset_map {
                Some(map) => LoadedModule::lowered(raw_src, exec_src, map),
                None => LoadedModule::erased(raw_src, exec_src),
            }
        } else {
            LoadedModule::js(raw_src)
        };
        if let Some(hints) = type_hints {
            loaded = loaded.with_type_hints(hints);
        }
        kodra_vm::modules::eval_module_loaded(&mut vm, &id, loaded)
            .map(kodra_vm::Value::from_obj_id)
    } else {
        let kind = source_kind_for_path(&virtual_name, is_ts, false);
        let original = if transformed {
            Some(raw_src.as_str())
        } else {
            None
        };
        if let Some(hints) = type_hints {
            vm.set_pending_type_hints(Some(hints));
        }
        vm.eval_with_source(EvalSource {
            filename: &virtual_name,
            executable: &exec_src,
            original,
            kind,
            offset_map,
        })
    };

    let elapsed = started.elapsed();
    let elapsed_us = elapsed.as_micros() as u64;
    let elapsed_ms = elapsed.as_secs_f64() * 1000.0;

    match res {
        Ok(val) => {
            if !is_mod {
                if let Some(diag) = unhandled_rejected_promise_diag(&vm, val) {
                    return emit_run_error(
                        "eval",
                        opts.json,
                        opts.color,
                        &diag,
                        &vm.sources,
                        Some(&vm),
                        opts.show_stats,
                        opts.trace_jit,
                        started,
                        EXIT_CODE_ERROR,
                    );
                }
            }
            if opts.json {
                let mut w = JsonWriter::new();
                w.begin_obj();
                w.key_u32("schema_version", SCHEMA_VERSION);
                w.key_str("command", "eval");
                w.key_bool("ok", true);
                w.key_i64("exit_code", EXIT_OK as i64);
                w.key("result");
                if is_mod {
                    w.null_val();
                } else {
                    let s = vm.format_value_summary(val);
                    write_value_summary_json(&mut w, &s);
                }
                write_captured_streams(&mut w, &vm);
                w.key_arr("diagnostics", |_| {});
                if opts.show_stats {
                    let stats = vm.stats_snapshot();
                    w.key("stats");
                    write_vm_stats_json(&mut w, &stats);
                } else {
                    w.key_null("stats");
                }
                if opts.trace_jit {
                    w.key("jit_trace");
                    write_jit_trace_json(&mut w, &vm.jit_trace);
                }
                w.key_u64("duration_us", elapsed_us);
                w.end_obj();
                println!("{}", w.finish());
            } else {
                if !is_mod && !val.is_undefined() {
                    println!("{}", vm.val_to_rust_string(val));
                }
                if opts.show_time {
                    eprintln!(
                        "[kodra{}] {elapsed_ms:.3} ms",
                        if opts.use_jit { "+jit" } else { "-interp" },
                    );
                }
                if opts.show_stats {
                    let stats = vm.stats_snapshot();
                    eprintln!("{}", format_vm_stats_human(&stats, elapsed_ms));
                }
            }
            EXIT_OK
        }
        Err(e) => {
            let diag = diag_from_runtime_error(&vm, &e);
            let exit_code = exit_code_for_runtime_error(&e);
            emit_run_error(
                "eval",
                opts.json,
                opts.color,
                &diag,
                &vm.sources,
                Some(&vm),
                opts.show_stats,
                opts.trace_jit,
                started,
                exit_code,
            )
        }
    }
}

pub fn cmd_disasm(opts: DisasmOpts) -> i32 {
    let raw_src = match fs::read_to_string(&opts.file) {
        Ok(s) => s,
        Err(e) => {
            let diag = diag_io_error(format!("Cannot read '{}': {e}", opts.file));
            eprint!("{}", render_human(&diag, &SourceTable::new(), opts.color));
            return EXIT_CLI_ERROR;
        }
    };
    let is_ts = opts.force_ts
        || is_ts_path(&opts.file)
        || is_dts_path(&opts.file)
        || is_tsx_path(&opts.file);

    let loaded = match build_loaded_module(&opts.file, raw_src, opts.force_ts) {
        Ok(l) => l,
        Err(err) => {
            let mut sources = SourceTable::new();
            let sid = sources.register(
                &opts.file,
                err.original_source.as_deref().unwrap_or(""),
                source_kind_for_path(&opts.file, true, opts.force_module),
                None,
            );
            let mut diag = Diagnostic::error(
                "TypeScriptError",
                kodra_diag::Phase::TypeScript,
                err.code,
                err.message,
            );
            if let Some(sp) = err.span {
                diag = diag.with_primary(kodra_diag::SourceSpan::new(sid, sp), "");
            }
            if let Some(h) = err.hint {
                diag = diag.with_hint(h);
            }
            eprint!("{}", render_human(&diag, &sources, opts.color));
            return EXIT_CODE_ERROR;
        }
    };

    let is_mod = opts.force_module
        || is_module_path(&opts.file)
        || (is_ts && source_looks_like_esm(loaded.executable_str()))
        || source_looks_like_esm(loaded.executable_str());

    if is_mod {
        let mut vm = make_vm(false, false);
        configure_cli_loader(&mut vm, Some(&opts.file), opts.force_ts);
        let canonical = fs::canonicalize(&opts.file)
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|_| opts.file.clone());
        match kodra_vm::modules::compile_module_for_disasm(&mut vm, &canonical, Some(loaded)) {
            Ok(prog) => {
                print!(
                    "{}",
                    kodra_bytecode::disassemble_program_with_sources(
                        &prog,
                        &vm.interner,
                        &vm.sources
                    )
                );
                return EXIT_OK;
            }
            Err(e) => {
                let diag = vm.runtime_error_to_diagnostic(&e);
                eprint!("{}", render_human(&diag, &vm.sources, opts.color));
                return EXIT_CODE_ERROR;
            }
        }
    }

    let mut sources = SourceTable::new();
    let kind = source_kind_for_path(&opts.file, is_ts, false);
    let sid = sources.register(&opts.file, &loaded.original_source, kind, loaded.offset_map());
    let mut interner = Interner::new();
    let ast = match kodra_parser::parse(loaded.executable_str(), &mut interner) {
        Ok(a) => a,
        Err(e) => {
            let diag = diag_from_parse_error(&e, sid);
            eprint!("{}", render_human(&diag, &sources, opts.color));
            return EXIT_CODE_ERROR;
        }
    };
    let mut prog = match kodra_bytecode::compile(&ast, &mut interner) {
        Ok(p) => p,
        Err(e) => {
            let diag = diag_from_compile_error(&e, sid);
            eprint!("{}", render_human(&diag, &sources, opts.color));
            return EXIT_CODE_ERROR;
        }
    };
    prog.set_source_id(sid);
    print!(
        "{}",
        kodra_bytecode::disassemble_program_with_sources(&prog, &interner, &sources)
    );
    EXIT_OK
}

pub fn cmd_explain(code: &str, json: bool, color: bool) -> i32 {
    if let Some(info) = codes::explain(code) {
        if json {
            let mut w = JsonWriter::new();
            w.begin_obj();
            w.key_u32("schema_version", SCHEMA_VERSION);
            w.key_str("command", "explain");
            w.key_bool("ok", true);
            w.key_str("code", info.code);
            w.key_str("title", info.title);
            w.key_str("phase", info.phase.as_str());
            w.key_str("explanation", info.explanation);
            w.key_str("example", info.example);
            w.key_str("fix", info.fix);
            w.end_obj();
            println!("{}", w.finish());
        } else {
            let (bold, cyan, green, dim, reset) = if color {
                ("\x1b[1m", "\x1b[36m", "\x1b[32m", "\x1b[2m", "\x1b[0m")
            } else {
                ("", "", "", "", "")
            };
            println!(
                "{bold}{cyan}{}{reset} — {bold}{}{reset} {dim}(phase: {}){reset}\n",
                info.code,
                info.title,
                info.phase.as_str()
            );
            println!("{}\n", info.explanation);
            println!("{bold}Example:{reset}");
            for line in info.example.lines() {
                println!("  {line}");
            }
            println!("\n{bold}{green}How to fix:{reset}\n  {}", info.fix);
        }
        EXIT_OK
    } else {
        let sample_codes: Vec<&str> = codes::all_codes()
            .iter()
            .take(8)
            .map(|c| c.code)
            .collect();
        let diag = diag_cli_error(
            format!("Unknown diagnostic code '{code}'"),
            Some(format!(
                "Known codes include: {}, ...",
                sample_codes.join(", ")
            )),
        );
        let empty = SourceTable::new();
        if json {
            let mut w = JsonWriter::new();
            w.begin_obj();
            w.key_u32("schema_version", SCHEMA_VERSION);
            w.key_str("command", "explain");
            w.key_bool("ok", false);
            w.key_i64("exit_code", EXIT_CLI_ERROR as i64);
            w.key_arr("diagnostics", |w| {
                write_diagnostic_json(w, &diag, &empty);
            });
            w.end_obj();
            println!("{}", w.finish());
        } else {
            eprint!("{}", render_human(&diag, &empty, color));
        }
        EXIT_CLI_ERROR
    }
}

fn write_captured_streams(w: &mut JsonWriter, vm: &Vm) {
    let stdout_joined = vm.output_lines.join("\n");
    let stderr_joined = vm.stderr_lines.join("\n");
    w.key_str("stdout", &stdout_joined);
    w.key_str("stderr", &stderr_joined);
    w.key_bool("output_truncated", vm.output_truncated);
    w.key("output");
    write_output_events_json(w, &vm.output_events);
}

#[allow(clippy::too_many_arguments)]
fn emit_run_error(
    command: &str,
    json: bool,
    color: bool,
    diag: &Diagnostic,
    sources: &SourceTable,
    vm: Option<&Vm>,
    show_stats: bool,
    trace_jit: bool,
    started: Instant,
    exit_code: i32,
) -> i32 {
    if json {
        let mut w = JsonWriter::new();
        w.begin_obj();
        w.key_u32("schema_version", SCHEMA_VERSION);
        w.key_str("command", command);
        w.key_bool("ok", false);
        w.key_i64("exit_code", exit_code as i64);
        w.key_null("result");
        if let Some(vm) = vm {
            write_captured_streams(&mut w, vm);
        } else {
            w.key_str("stdout", "");
            w.key_str("stderr", "");
            w.key_bool("output_truncated", false);
            w.key_arr("output", |_| {});
        }
        w.key_arr("diagnostics", |w| {
            write_diagnostic_json(w, diag, sources);
        });
        if show_stats {
            if let Some(vm) = vm {
                let stats = vm.stats_snapshot();
                w.key("stats");
                write_vm_stats_json(&mut w, &stats);
            } else {
                w.key_null("stats");
            }
        } else {
            w.key_null("stats");
        }
        if trace_jit {
            if let Some(vm) = vm {
                w.key("jit_trace");
                write_jit_trace_json(&mut w, &vm.jit_trace);
            }
        }
        w.key_u64("duration_us", started.elapsed().as_micros() as u64);
        w.end_obj();
        println!("{}", w.finish());
    } else {
        eprint!("{}", render_human(diag, sources, color));
    }
    exit_code
}

#[cfg(test)]
mod sandbox_cli_tests {
    use super::*;
    use crate::args::{parse_cli, Command, EXIT_CODE_ERROR, EXIT_OK, EXIT_TIMEOUT};
    use kodra_diag::codes;
    use kodra_diag::json::write_diagnostic_json;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn parse_sandbox_flags_for_eval_and_run() {
        let cmd = parse_cli(&args(&[
            "eval",
            "--sandbox",
            "--timeout-ms",
            "50",
            "--max-fuel=10000",
            "--max-heap-mb",
            "32",
            "--no-eval",
            "--seed",
            "42",
            "--fixed-now-ms",
            "1700000000000",
            "--json",
            "1 + 1",
        ]))
        .expect("parse eval sandbox flags");
        let Command::Eval(opts) = cmd else {
            panic!("expected Eval command");
        };
        assert!(opts.sandbox.sandbox);
        assert_eq!(opts.sandbox.timeout_ms, Some(50));
        assert_eq!(opts.sandbox.max_fuel, Some(10_000));
        assert_eq!(opts.sandbox.max_heap_mb, Some(32));
        assert!(opts.sandbox.no_eval);
        assert_eq!(opts.sandbox.seed, Some(42));
        assert_eq!(opts.sandbox.fixed_now_ms, Some(1_700_000_000_000.0));
        assert!(opts.json);

        let rcmd = parse_cli(&args(&[
            "run",
            "--sandbox",
            "--timeout-ms=25",
            "--max-fuel",
            "500",
            "--max-heap-mb=16",
            "--no-eval",
            "--seed=7",
            "--fixed-now-ms=1000",
            "script.ts",
        ]))
        .expect("parse run sandbox flags");
        let Command::Run(ropts) = rcmd else {
            panic!("expected Run command");
        };
        assert_eq!(ropts.file, "script.ts");
        assert!(ropts.sandbox.sandbox);
        assert_eq!(ropts.sandbox.timeout_ms, Some(25));
        assert_eq!(ropts.sandbox.max_fuel, Some(500));
        assert_eq!(ropts.sandbox.max_heap_mb, Some(16));
        assert!(ropts.sandbox.no_eval);
        assert_eq!(ropts.sandbox.seed, Some(7));
        assert_eq!(ropts.sandbox.fixed_now_ms, Some(1000.0));
    }

    #[test]
    fn diag_from_runtime_error_maps_all_sandbox_codes_in_human_and_json() {
        let vm = Vm::new();
        let cases = [
            (
                TerminationReason::Timeout {
                    elapsed_ms: 55,
                    limit_ms: 50,
                },
                codes::E8001_TIMEOUT,
                "SandboxTimeoutError",
            ),
            (
                TerminationReason::FuelExhausted { limit: 1000 },
                codes::E8002_FUEL_EXHAUSTED,
                "SandboxFuelError",
            ),
            (
                TerminationReason::OutOfMemory {
                    used_bytes: 2_000_000,
                    limit_bytes: 1_000_000,
                },
                codes::E8003_OUT_OF_MEMORY,
                "SandboxMemoryError",
            ),
            (
                TerminationReason::Interrupted,
                codes::E8004_INTERRUPTED,
                "SandboxInterruptError",
            ),
            (
                TerminationReason::RegExpStepLimit { limit: 10_000 },
                codes::E8005_REGEXP_STEP_LIMIT,
                "SandboxRegExpError",
            ),
            (
                TerminationReason::BigIntBitLimit {
                    bits: 2_000_000,
                    limit_bits: 1_048_576,
                },
                codes::E8006_BIGINT_BIT_LIMIT,
                "SandboxBigIntError",
            ),
        ];
        for (reason, expected_code, expected_kind) in cases {
            let mut err =
                kodra_vm::RuntimeError::simple(reason.message(), kodra_vm::Value::UNDEFINED);
            err.termination = Some(reason);
            let diag = diag_from_runtime_error(&vm, &err);
            assert_eq!(diag.code, Some(expected_code));
            assert_eq!(diag.kind, expected_kind);
            assert!(diag.hint.is_some(), "expected fix hint for {expected_code}");

            let human = render_human(&diag, &vm.sources, false);
            assert!(human.contains(expected_code), "human missing {expected_code}: {human}");
            assert!(human.contains(expected_kind), "human missing {expected_kind}: {human}");

            let mut w = JsonWriter::new();
            write_diagnostic_json(&mut w, &diag, &vm.sources);
            let json = w.finish();
            assert!(json.contains(expected_code), "json missing {expected_code}: {json}");
            assert!(json.contains(expected_kind), "json missing {expected_kind}: {json}");
        }
    }

    #[test]
    fn cli_eval_sandbox_timeout_fuel_no_eval_and_determinism() {
        // Timeout returns EXIT_TIMEOUT (124)
        let Command::Eval(opts_to) =
            parse_cli(&args(&["eval", "--timeout-ms", "25", "--json", "while (true) {}"]))
                .unwrap()
        else {
            unreachable!()
        };
        assert_eq!(cmd_eval(opts_to), EXIT_TIMEOUT);

        // Fuel exhaustion returns EXIT_CODE_ERROR (1)
        let Command::Eval(opts_fuel) =
            parse_cli(&args(&["eval", "--max-fuel", "200", "--json", "while (true) {}"]))
                .unwrap()
        else {
            unreachable!()
        };
        assert_eq!(cmd_eval(opts_fuel), EXIT_CODE_ERROR);

        // `--no-eval` blocks `eval('1+1')`
        let Command::Eval(opts_ne) =
            parse_cli(&args(&["eval", "--no-eval", "--json", "eval('1+1')"])).unwrap()
        else {
            unreachable!()
        };
        assert_eq!(cmd_eval(opts_ne), EXIT_CODE_ERROR);

        // `--sandbox --seed --fixed-now-ms` succeeds cleanly
        let Command::Eval(opts_ok) = parse_cli(&args(&[
            "eval",
            "--sandbox",
            "--seed",
            "99",
            "--fixed-now-ms",
            "1700000000000",
            "--json",
            "Date.now() + (Math.random() > 0 ? 1 : 0)",
        ]))
        .unwrap()
        else {
            unreachable!()
        };
        assert_eq!(cmd_eval(opts_ok), EXIT_OK);
    }
}

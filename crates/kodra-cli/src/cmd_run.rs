//! `kodra run`, `kodra eval`, `kodra disasm`, and `kodra explain` subcommands
//! wired end-to-end into Pilar 1 (`kodra-diag`, `LazyCraneliftJit`, `LoadedModule`,
//! `EvalSource`, `VmStats`, `TraceBuffer`, and `disassemble_program_with_sources`).

use crate::args::{DisasmOpts, EvalOpts, RunOpts, EXIT_CLI_ERROR, EXIT_CODE_ERROR, EXIT_OK};
use crate::diag_bridge::{
    diag_cli_error, diag_from_compile_error, diag_from_parse_error, diag_from_ts_error,
    diag_io_error, format_vm_stats_human, render_human, source_kind_for_path, ts_offset_map,
};
use crate::loader::{build_loaded_module, is_module_path, source_looks_like_esm, CliModuleLoader};
use kodra_ast::Interner;
use kodra_diag::codes;
use kodra_diag::json::{
    write_diagnostic_json, write_jit_trace_json, write_output_events_json,
    write_value_summary_json, write_vm_stats_json, JsonWriter, SCHEMA_VERSION,
};
use kodra_diag::{Diagnostic, SourceTable};
use kodra_jit::LazyCraneliftJit;
use kodra_ts::{is_dts_path, is_ts_path, is_tsx_path, strip_typescript_with_options, StripOptions};
use kodra_vm::{EvalSource, LoadedModule, Vm};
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
        // LazyCraneliftJit avoids Cranelift initialization cost on cold/short scripts!
        vm.set_jit_backend(Box::new(LazyCraneliftJit::new()));
    }
    vm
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
    vm.trace_jit = opts.trace_jit;
    vm.trace_jit_stderr = opts.trace_jit && !opts.json;
    configure_cli_loader(&mut vm, Some(&opts.file), opts.force_ts);

    let (exec_src, offset_map, transformed) = if is_ts {
        match strip_typescript_with_options(
            &raw_src,
            &StripOptions {
                filename: Some(opts.file.clone()),
            },
        ) {
            Ok(out) => (out.code, ts_offset_map(&out.offset_segments), true),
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
        (raw_src.clone(), None, false)
    };

    let is_mod = opts.force_module
        || is_module_path(&opts.file)
        || (is_ts && source_looks_like_esm(&exec_src));

    let res = if is_mod {
        let canonical = fs::canonicalize(&opts.file)
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|_| opts.file.clone());
        let loaded = if transformed {
            match offset_map {
                Some(map) => LoadedModule::lowered(raw_src, exec_src, map),
                None => LoadedModule::erased(raw_src, exec_src),
            }
        } else {
            LoadedModule::js(raw_src)
        };
        kodra_vm::modules::eval_module_loaded(&mut vm, &canonical, loaded)
            .map(kodra_vm::Value::from_obj_id)
    } else {
        let kind = source_kind_for_path(&opts.file, is_ts, false);
        let original = if transformed {
            Some(raw_src.as_str())
        } else {
            None
        };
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
            let diag = vm.runtime_error_to_diagnostic(&e);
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
                EXIT_CODE_ERROR,
            )
        }
    }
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
    vm.trace_jit = opts.trace_jit;
    vm.trace_jit_stderr = opts.trace_jit && !opts.json;
    configure_cli_loader(&mut vm, opts.stdin_filename.as_deref(), is_ts);

    let (exec_src, offset_map, transformed) = if is_ts {
        match strip_typescript_with_options(
            &raw_src,
            &StripOptions {
                filename: opts.stdin_filename.clone(),
            },
        ) {
            Ok(out) => (out.code, ts_offset_map(&out.offset_segments), true),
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
        (raw_src.clone(), None, false)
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
        let loaded = if transformed {
            match offset_map {
                Some(map) => LoadedModule::lowered(raw_src, exec_src, map),
                None => LoadedModule::erased(raw_src, exec_src),
            }
        } else {
            LoadedModule::js(raw_src)
        };
        kodra_vm::modules::eval_module_loaded(&mut vm, &id, loaded)
            .map(kodra_vm::Value::from_obj_id)
    } else {
        let kind = source_kind_for_path(&virtual_name, is_ts, false);
        let original = if transformed {
            Some(raw_src.as_str())
        } else {
            None
        };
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
            let diag = vm.runtime_error_to_diagnostic(&e);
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
                EXIT_CODE_ERROR,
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

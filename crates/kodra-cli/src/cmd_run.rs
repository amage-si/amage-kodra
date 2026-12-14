//! `kodra run`, `kodra eval`, `kodra disasm`, and `kodra explain` subcommands.

use crate::args::{
    DisasmOpts, EvalOpts, RunOpts, EXIT_CLI_ERROR, EXIT_CODE_ERROR, EXIT_OK,
};
use crate::diag_bridge::{
    explain_code, format_vm_stats_human, summarize_value, write_value_summary_json,
    write_vm_stats_json, CliDiag,
};
use crate::json::JsonWriter;
use crate::loader::{is_module_path, source_looks_like_esm, CliModuleLoader};
use kodra_ast::Interner;
use kodra_jit::CraneliftJit;
use kodra_ts::{is_dts_path, is_ts_path, is_tsx_path, strip_typescript_with_options, StripOptions};
use kodra_vm::Vm;
use std::env;
use std::fs;
use std::io::Read;
use std::path::Path;
use std::time::Instant;

pub fn make_vm(use_jit: bool, capture_output: bool) -> Vm {
    let mut vm = Vm::new();
    vm.jit_enabled = use_jit;
    vm.capture_output = capture_output;
    if use_jit {
        match CraneliftJit::new() {
            Ok(jit) => vm.set_jit_backend(Box::new(jit)),
            Err(e) => {
                if !capture_output {
                    eprintln!("warning: JIT disabled ({e})");
                }
            }
        }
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
    let is_ts = opts.force_ts || is_ts_path(&opts.file) || is_dts_path(&opts.file) || is_tsx_path(&opts.file);

    // ULTRA-FAST PATH for pure JS without JSON/stats/trace (preserves 2.15 ms startup & benchmark speed!)
    if !is_ts && !opts.json && !opts.show_stats && !opts.trace_jit && !opts.force_module && !is_module_path(&opts.file) {
        let src = match fs::read_to_string(&opts.file) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("error: cannot read '{}': {e}", opts.file);
                return EXIT_CLI_ERROR;
            }
        };
        let mut vm = make_vm(opts.use_jit, false);
        configure_cli_loader(&mut vm, Some(&opts.file), false);
        return match vm.eval(&src) {
            Ok(_) => {
                if opts.show_time {
                    eprintln!(
                        "[kodra{}] {:.3} ms",
                        if opts.use_jit { "+jit" } else { "-interp" },
                        started.elapsed().as_secs_f64() * 1000.0
                    );
                }
                EXIT_OK
            }
            Err(e) => {
                eprintln!("{e}");
                EXIT_CODE_ERROR
            }
        };
    }

    let raw_src = match fs::read_to_string(&opts.file) {
        Ok(s) => s,
        Err(e) => {
            let diag = CliDiag::simple(
                "KODRA_E7001",
                "IoError",
                "cli",
                format!("Cannot read '{}': {e}", opts.file),
            );
            return emit_run_error("run", opts.json, opts.color, diag, None, started, EXIT_CLI_ERROR);
        }
    };

    let exec_src = if is_ts {
        match strip_typescript_with_options(
            &raw_src,
            &StripOptions {
                filename: Some(opts.file.clone()),
            },
        ) {
            Ok(out) => out.code,
            Err(e) => {
                let diag = CliDiag::from_ts_error(&e, &opts.file, &raw_src);
                return emit_run_error("run", opts.json, opts.color, diag, None, started, EXIT_CODE_ERROR);
            }
        }
    } else {
        raw_src.clone()
    };

    let is_mod = opts.force_module
        || is_module_path(&opts.file)
        || (is_ts && source_looks_like_esm(&exec_src));

    let mut vm = make_vm(opts.use_jit, opts.json);
    configure_cli_loader(&mut vm, Some(&opts.file), opts.force_ts);

    let res = if is_mod {
        let canonical = fs::canonicalize(&opts.file)
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|_| opts.file.clone());
        kodra_vm::modules::eval_module_source(&mut vm, &canonical, &exec_src)
            .map(kodra_vm::Value::from_obj_id)
    } else {
        vm.eval(&exec_src)
    };

    let elapsed = started.elapsed();
    let elapsed_us = elapsed.as_micros() as u64;
    let elapsed_ms = elapsed.as_secs_f64() * 1000.0;

    match res {
        Ok(val) => {
            if opts.json {
                let mut w = JsonWriter::new();
                w.begin_object();
                w.kv_u64("schema_version", 1);
                w.kv_str("command", "run");
                w.kv_bool("ok", true);
                w.kv_i64("exit_code", EXIT_OK as i64);
                w.key("result");
                if is_mod {
                    w.null();
                } else {
                    let s = summarize_value(&vm, val);
                    write_value_summary_json(&mut w, &s);
                }
                write_captured_output(&mut w, &vm);
                w.key("diagnostics");
                w.begin_array();
                w.end_array();
                w.key("stats");
                if opts.show_stats {
                    write_vm_stats_json(&mut w, &vm);
                } else {
                    w.null();
                }
                w.kv_u64("duration_us", elapsed_us);
                w.end_object();
                println!("{}", w.into_string());
            } else {
                if opts.show_time {
                    eprintln!(
                        "[kodra{}] {elapsed_ms:.3} ms",
                        if opts.use_jit { "+jit" } else { "-interp" },
                    );
                }
                if opts.show_stats {
                    eprintln!("{}", format_vm_stats_human(&vm, elapsed_ms));
                }
            }
            EXIT_OK
        }
        Err(e) => {
            let mut diag = CliDiag::simple(
                classify_runtime_code(&e.message),
                extract_error_kind(&e.message),
                "runtime",
                e.message,
            );
            diag.file = Some(opts.file.clone());
            emit_run_error("run", opts.json, opts.color, diag, Some(&vm), started, EXIT_CODE_ERROR)
        }
    }
}

pub fn cmd_eval(opts: EvalOpts) -> i32 {
    let started = Instant::now();

    let raw_src = if opts.from_stdin {
        let mut buf = String::new();
        if let Err(e) = std::io::stdin().read_to_string(&mut buf) {
            let diag = CliDiag::simple("KODRA_E7001", "IoError", "cli", format!("Failed reading stdin: {e}"));
            return emit_run_error("eval", opts.json, opts.color, diag, None, started, EXIT_CLI_ERROR);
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

    // ULTRA-FAST PATH for `kodra eval "1+1"` (preserves 2.15 ms cold startup!)
    if !is_ts && !opts.json && !opts.show_stats && !opts.trace_jit && !opts.force_module && opts.stdin_filename.is_none() {
        let mut vm = make_vm(opts.use_jit, false);
        configure_cli_loader(&mut vm, None, false);
        return match vm.eval(&raw_src) {
            Ok(val) => {
                if !val.is_undefined() {
                    println!("{}", vm.val_to_rust_string(val));
                }
                if opts.show_time {
                    eprintln!(
                        "[kodra{}] {:.3} ms",
                        if opts.use_jit { "+jit" } else { "-interp" },
                        started.elapsed().as_secs_f64() * 1000.0
                    );
                }
                EXIT_OK
            }
            Err(e) => {
                eprintln!("{e}");
                EXIT_CODE_ERROR
            }
        };
    }

    let exec_src = if is_ts {
        match strip_typescript_with_options(
            &raw_src,
            &StripOptions {
                filename: opts.stdin_filename.clone(),
            },
        ) {
            Ok(out) => out.code,
            Err(e) => {
                let diag = CliDiag::from_ts_error(&e, &virtual_name, &raw_src);
                return emit_run_error("eval", opts.json, opts.color, diag, None, started, EXIT_CODE_ERROR);
            }
        }
    } else {
        raw_src.clone()
    };

    let is_mod = opts.force_module
        || opts.stdin_filename.as_deref().is_some_and(is_module_path)
        || (is_ts && source_looks_like_esm(&exec_src));

    let mut vm = make_vm(opts.use_jit, opts.json);
    configure_cli_loader(&mut vm, opts.stdin_filename.as_deref(), is_ts);

    let res = if is_mod {
        let cwd = env::current_dir().unwrap_or_default();
        let id = opts
            .stdin_filename
            .clone()
            .unwrap_or_else(|| cwd.join("<eval>.mjs").to_string_lossy().into_owned());
        kodra_vm::modules::eval_module_source(&mut vm, &id, &exec_src)
            .map(kodra_vm::Value::from_obj_id)
    } else {
        vm.eval(&exec_src)
    };

    let elapsed = started.elapsed();
    let elapsed_us = elapsed.as_micros() as u64;
    let elapsed_ms = elapsed.as_secs_f64() * 1000.0;

    match res {
        Ok(val) => {
            if opts.json {
                let mut w = JsonWriter::new();
                w.begin_object();
                w.kv_u64("schema_version", 1);
                w.kv_str("command", "eval");
                w.kv_bool("ok", true);
                w.kv_i64("exit_code", EXIT_OK as i64);
                w.key("result");
                if is_mod {
                    w.null();
                } else {
                    let s = summarize_value(&vm, val);
                    write_value_summary_json(&mut w, &s);
                }
                write_captured_output(&mut w, &vm);
                w.key("diagnostics");
                w.begin_array();
                w.end_array();
                w.key("stats");
                if opts.show_stats {
                    write_vm_stats_json(&mut w, &vm);
                } else {
                    w.null();
                }
                w.kv_u64("duration_us", elapsed_us);
                w.end_object();
                println!("{}", w.into_string());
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
                    eprintln!("{}", format_vm_stats_human(&vm, elapsed_ms));
                }
            }
            EXIT_OK
        }
        Err(e) => {
            let mut diag = CliDiag::simple(
                classify_runtime_code(&e.message),
                extract_error_kind(&e.message),
                "runtime",
                e.message,
            );
            diag.file = Some(virtual_name);
            emit_run_error("eval", opts.json, opts.color, diag, Some(&vm), started, EXIT_CODE_ERROR)
        }
    }
}

pub fn cmd_disasm(opts: DisasmOpts) -> i32 {
    let raw_src = match fs::read_to_string(&opts.file) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: cannot read '{}': {e}", opts.file);
            return EXIT_CLI_ERROR;
        }
    };
    let is_ts = opts.force_ts || is_ts_path(&opts.file) || is_dts_path(&opts.file) || is_tsx_path(&opts.file);
    let exec_src = if is_ts {
        match strip_typescript_with_options(
            &raw_src,
            &StripOptions {
                filename: Some(opts.file.clone()),
            },
        ) {
            Ok(out) => out.code,
            Err(e) => {
                let diag = CliDiag::from_ts_error(&e, &opts.file, &raw_src);
                eprint!("{}", diag.render_human(opts.color));
                return EXIT_CODE_ERROR;
            }
        }
    } else {
        raw_src.clone()
    };

    let is_mod = opts.force_module
        || is_module_path(&opts.file)
        || (is_ts && source_looks_like_esm(&exec_src));

    let mut interner = Interner::new();
    let ast = if is_mod {
        kodra_parser::parse_module(&exec_src, &mut interner)
    } else {
        kodra_parser::parse(&exec_src, &mut interner)
    };
    let ast = match ast {
        Ok(a) => a,
        Err(e) => {
            let diag = CliDiag::from_span_error(
                "KODRA_E1001",
                "SyntaxError",
                "parse",
                e.message,
                &opts.file,
                &raw_src,
                e.span.start,
                e.span.end,
            );
            eprint!("{}", diag.render_human(opts.color));
            return EXIT_CODE_ERROR;
        }
    };
    let prog = match kodra_bytecode::compile(&ast, &mut interner) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("{e}");
            return EXIT_CODE_ERROR;
        }
    };
    print!("{}", kodra_bytecode::disassemble_program(&prog, &interner));
    EXIT_OK
}

pub fn cmd_explain(code: &str, json: bool, color: bool) -> i32 {
    if let Some(info) = explain_code(code) {
        if json {
            let mut w = JsonWriter::new();
            w.begin_object();
            w.kv_u64("schema_version", 1);
            w.kv_str("command", "explain");
            w.kv_bool("ok", true);
            w.kv_str("code", info.code);
            w.kv_str("title", info.title);
            w.kv_str("category", info.category);
            w.kv_str("summary", info.summary);
            w.kv_str("example", info.example);
            w.kv_str("fix", info.fix);
            w.end_object();
            println!("{}", w.into_string());
        } else {
            let (bold, cyan, green, dim, reset) = if color {
                ("\x1b[1m", "\x1b[36m", "\x1b[32m", "\x1b[2m", "\x1b[0m")
            } else {
                ("", "", "", "", "")
            };
            println!("{bold}{cyan}{}{reset} — {bold}{}{reset} {dim}({}){reset}\n", info.code, info.title, info.category);
            println!("{}\n", info.summary);
            println!("{bold}Example:{reset}\n  {}\n", info.example);
            println!("{bold}{green}How to fix:{reset}\n  {}", info.fix);
        }
        EXIT_OK
    } else {
        let diag = CliDiag::simple(
            "KODRA_E7001",
            "CliError",
            "cli",
            format!("Unknown diagnostic code '{code}'"),
        )
        .with_hint(Some(
            "Known codes include KODRA_E1001, KODRA_E2001..E2003, KODRA_E3001..E3003, KODRA_E4001, KODRA_E5001, KODRA_E6001, KODRA_E7001.".to_owned(),
        ));
        if json {
            let mut w = JsonWriter::new();
            w.begin_object();
            w.kv_u64("schema_version", 1);
            w.kv_str("command", "explain");
            w.kv_bool("ok", false);
            w.kv_i64("exit_code", EXIT_CLI_ERROR as i64);
            w.key("diagnostics");
            w.begin_array();
            diag.write_json(&mut w);
            w.end_array();
            w.end_object();
            println!("{}", w.into_string());
        } else {
            eprint!("{}", diag.render_human(color));
        }
        EXIT_CLI_ERROR
    }
}

fn write_captured_output(w: &mut JsonWriter, vm: &Vm) {
    let stdout_joined = vm.output_lines.join("\n");
    w.kv_str("stdout", &stdout_joined);
    w.kv_str("stderr", "");
    w.key("output");
    w.begin_array();
    for line in &vm.output_lines {
        w.begin_object();
        w.kv_str("stream", "stdout");
        w.kv_str("text", line);
        w.end_object();
    }
    w.end_array();
}

fn emit_run_error(
    command: &str,
    json: bool,
    color: bool,
    diag: CliDiag,
    vm: Option<&Vm>,
    started: Instant,
    exit_code: i32,
) -> i32 {
    if json {
        let mut w = JsonWriter::new();
        w.begin_object();
        w.kv_u64("schema_version", 1);
        w.kv_str("command", command);
        w.kv_bool("ok", false);
        w.kv_i64("exit_code", exit_code as i64);
        w.kv_null("result");
        if let Some(vm) = vm {
            write_captured_output(&mut w, vm);
        } else {
            w.kv_str("stdout", "");
            w.kv_str("stderr", "");
            w.key("output");
            w.begin_array();
            w.end_array();
        }
        w.key("diagnostics");
        w.begin_array();
        diag.write_json(&mut w);
        w.end_array();
        w.kv_null("stats");
        w.kv_u64("duration_us", started.elapsed().as_micros() as u64);
        w.end_object();
        println!("{}", w.into_string());
    } else {
        eprint!("{}", diag.render_human(color));
    }
    exit_code
}

fn classify_runtime_code(msg: &str) -> &'static str {
    if msg.starts_with("ReferenceError") {
        "KODRA_E3001"
    } else if msg.starts_with("TypeError") {
        "KODRA_E3002"
    } else if msg.starts_with("RangeError") {
        "KODRA_E3003"
    } else if msg.starts_with("SyntaxError") {
        "KODRA_E1001"
    } else {
        "KODRA_E3007"
    }
}

fn extract_error_kind(msg: &str) -> String {
    if let Some((k, _)) = msg.split_once(':') {
        let k = k.trim();
        if !k.is_empty() && k.len() <= 32 && k.chars().all(|c| c.is_ascii_alphanumeric()) {
            return k.to_owned();
        }
    }
    "RuntimeError".to_owned()
}

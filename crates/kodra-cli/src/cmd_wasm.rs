//! `kodra wasm build` — Expose `kodra-wasm-aot` directly from the CLI (without linking Wasmtime!).

use crate::args::{WasmBuildOpts, WasmMode, EXIT_CLI_ERROR, EXIT_CODE_ERROR, EXIT_OK};
use crate::diag_bridge::CliDiag;
use crate::json::JsonWriter;
use kodra_ast::Interner;
use kodra_ts::{is_dts_path, is_ts_path, is_tsx_path, strip_typescript_with_options, StripOptions};
use kodra_wasm_aot::{
    compile_chunk_dynamic, compile_chunk_to_wasm_with_options, compile_program_dynamic,
    compile_program_to_wasm_detailed, CompileOptions, DynamicCompileOptions, LowerStrategy,
};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

struct ExcludedFn {
    name: String,
    reason: String,
}

pub fn cmd_wasm_build(opts: WasmBuildOpts) -> i32 {
    let started = Instant::now();
    let mode_str = match opts.mode {
        WasmMode::Standalone => "standalone",
        WasmMode::Dynamic => "dynamic",
    };

    let raw_src = match fs::read_to_string(&opts.file) {
        Ok(s) => s,
        Err(e) => {
            let diag = CliDiag::simple(
                "KODRA_E7001",
                "IoError",
                "cli",
                format!("Cannot read '{}': {e}", opts.file),
            );
            return emit_wasm_error(&opts, mode_str, diag, started, EXIT_CLI_ERROR);
        }
    };

    let is_ts = opts.force_ts
        || is_ts_path(&opts.file)
        || is_dts_path(&opts.file)
        || is_tsx_path(&opts.file);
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
                return emit_wasm_error(&opts, mode_str, diag, started, EXIT_CODE_ERROR);
            }
        }
    } else {
        raw_src.clone()
    };

    let mut interner = Interner::new();
    let ast = match kodra_parser::parse(&exec_src, &mut interner) {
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
            return emit_wasm_error(&opts, mode_str, diag, started, EXIT_CODE_ERROR);
        }
    };

    let program = match kodra_bytecode::compile(&ast, &mut interner) {
        Ok(p) => p,
        Err(e) => {
            let diag = CliDiag::from_span_error(
                "KODRA_E5001",
                "CompileError",
                "compile",
                e.message,
                &opts.file,
                &raw_src,
                e.span.start,
                e.span.end,
            );
            return emit_wasm_error(&opts, mode_str, diag, started, EXIT_CODE_ERROR);
        }
    };

    let report = match opts.mode {
        WasmMode::Standalone => {
            compile_program_to_wasm_detailed(&program, &interner, CompileOptions::default())
        }
        WasmMode::Dynamic => {
            compile_program_dynamic(&program, &interner, DynamicCompileOptions::default())
        }
    };

    let report = match report {
        Ok(r) => r,
        Err(e) => {
            let hint = if opts.mode == WasmMode::Standalone {
                Some("Try `--mode dynamic` if functions use objects, strings, arrays, or JSON.".to_owned())
            } else {
                None
            };
            let diag = CliDiag::simple("KODRA_E5001", "WasmAotError", "wasm-aot", e.to_string())
                .with_hint(hint);
            return emit_wasm_error(&opts, mode_str, diag, started, EXIT_CODE_ERROR);
        }
    };

    // Diagnose EVERY named chunk that was NOT exported so agents never get silent omissions!
    let exported_chunks: HashSet<usize> = report.exports.iter().map(|e| e.chunk_idx).collect();
    let exported_names: HashSet<&str> = report.exports.iter().map(|e| e.name.as_str()).collect();
    let mut excluded: Vec<ExcludedFn> = Vec::new();
    for cidx in 1..program.chunks.len() {
        if exported_chunks.contains(&cidx) {
            continue;
        }
        if let Some(atom) = program.chunks[cidx].name {
            let fname = interner.resolve(atom).to_owned();
            if fname.starts_with('\x01') {
                continue;
            }
            let reason = match opts.mode {
                WasmMode::Standalone => {
                    match compile_chunk_to_wasm_with_options(
                        &program,
                        cidx,
                        &fname,
                        CompileOptions::default(),
                    ) {
                        Ok(_) => "duplicate export name".to_owned(),
                        Err(err) => err.to_string(),
                    }
                }
                WasmMode::Dynamic => {
                    match compile_chunk_dynamic(
                        &program,
                        cidx,
                        &fname,
                        DynamicCompileOptions::default(),
                    ) {
                        Ok(_) => "duplicate export name".to_owned(),
                        Err(err) => err.to_string(),
                    }
                }
            };
            excluded.push(ExcludedFn {
                name: fname,
                reason,
            });
        }
    }

    // Enforce `--require-export` and `--strict`
    let mut policy_diags: Vec<CliDiag> = Vec::new();
    for req in &opts.require_exports {
        if !exported_names.contains(req.as_str()) {
            let reason = excluded
                .iter()
                .find(|ex| &ex.name == req)
                .map(|ex| format!(" (excluded: {})", ex.reason))
                .unwrap_or_else(|| " (function not found in source)".to_owned());
            policy_diags.push(CliDiag::simple(
                "KODRA_E5001",
                "WasmExportError",
                "wasm-aot",
                format!("Required export '{req}' was not produced{reason}"),
            ));
        }
    }
    if opts.strict && !excluded.is_empty() {
        for ex in &excluded {
            policy_diags.push(CliDiag::simple(
                "KODRA_E5001",
                "WasmStrictError",
                "wasm-aot",
                format!("Function '{}' excluded under --strict: {}", ex.name, ex.reason),
            ));
        }
    }

    let out_path = opts.output.clone().unwrap_or_else(|| {
        let p = Path::new(&opts.file);
        let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("out");
        let parent = p.parent().unwrap_or_else(|| Path::new(""));
        if parent.as_os_str().is_empty() {
            PathBuf::from(format!("{stem}.wasm"))
        } else {
            parent.join(format!("{stem}.wasm"))
        }
    });

    let ok = policy_diags.is_empty();
    if ok {
        if let Err(e) = fs::write(&out_path, &report.wasm_bytes) {
            let diag = CliDiag::simple(
                "KODRA_E7001",
                "IoError",
                "cli",
                format!("Cannot write '{}': {e}", out_path.display()),
            );
            return emit_wasm_error(&opts, mode_str, diag, started, EXIT_CLI_ERROR);
        }
    }

    let elapsed_us = started.elapsed().as_micros() as u64;
    let exit_code = if ok { EXIT_OK } else { EXIT_CODE_ERROR };

    if opts.json {
        let mut w = JsonWriter::new();
        w.begin_object();
        w.kv_u64("schema_version", 1);
        w.kv_str("command", "wasm build");
        w.kv_bool("ok", ok);
        w.kv_i64("exit_code", exit_code as i64);
        w.kv_str("input", &opts.file);
        w.kv_str("output", &out_path.to_string_lossy());
        w.kv_str("mode", mode_str);
        w.kv_str(
            "abi",
            match opts.mode {
                WasmMode::Standalone => "kodra-nanbox-v1",
                WasmMode::Dynamic => "kodra-dynamic-host-v1",
            },
        );
        w.kv_u64("size_bytes", report.wasm_bytes.len() as u64);
        w.key("exports");
        w.begin_array();
        for exp in &report.exports {
            w.begin_object();
            w.kv_str("name", &exp.name);
            w.kv_u64("param_count", exp.param_count as u64);
            w.kv_bool("pure_i32_fast_path", exp.used_i32_fast_path);
            w.kv_bool("has_this_param", exp.has_this_param);
            w.kv_str(
                "strategy",
                match exp.strategy {
                    LowerStrategy::Structured => "structured",
                    LowerStrategy::BrTable => "br_table",
                },
            );
            w.end_object();
        }
        w.end_array();
        w.key("excluded");
        w.begin_array();
        for ex in &excluded {
            w.begin_object();
            w.kv_str("function", &ex.name);
            w.kv_str("reason", &ex.reason);
            w.end_object();
        }
        w.end_array();
        w.key("imports");
        w.begin_array();
        for imp in &report.imported_host_fns {
            w.str_val(imp);
        }
        w.end_array();
        w.key("diagnostics");
        w.begin_array();
        for d in &policy_diags {
            d.write_json(&mut w);
        }
        w.end_array();
        w.kv_u64("duration_us", elapsed_us);
        w.end_object();
        println!("{}", w.into_string());
    } else {
        for d in &policy_diags {
            eprint!("{}", d.render_human(opts.color));
        }
        if ok {
            let (green, cyan, yellow, dim, reset) = if opts.color {
                ("\x1b[32m", "\x1b[36m", "\x1b[33m", "\x1b[2m", "\x1b[0m")
            } else {
                ("", "", "", "", "")
            };
            println!(
                "{green}wasm build ok{reset}: {} -> {} ({} bytes, mode={mode_str}, {:.2} ms)",
                opts.file,
                out_path.display(),
                report.wasm_bytes.len(),
                elapsed_us as f64 / 1000.0
            );
            println!("  {cyan}exports{reset} ({}):", report.exports.len());
            for exp in &report.exports {
                let strat = match exp.strategy {
                    LowerStrategy::Structured => "structured",
                    LowerStrategy::BrTable => "br_table",
                };
                let i32_tag = if exp.used_i32_fast_path { ", pure-i32" } else { "" };
                println!(
                    "    - {}({} params) {dim}[{strat}{i32_tag}]{reset}",
                    exp.name, exp.param_count
                );
            }
            if !report.imported_host_fns.is_empty() {
                println!(
                    "  {cyan}imports{reset} ({}): kodra.[{}]",
                    report.imported_host_fns.len(),
                    report.imported_host_fns.join(", ")
                );
            }
            if !excluded.is_empty() {
                println!("  {yellow}excluded{reset} ({}):", excluded.len());
                for ex in &excluded {
                    println!("    - {}: {}", ex.name, ex.reason);
                }
            }
        }
    }

    exit_code
}

fn emit_wasm_error(
    opts: &WasmBuildOpts,
    mode_str: &str,
    diag: CliDiag,
    started: Instant,
    exit_code: i32,
) -> i32 {
    if opts.json {
        let mut w = JsonWriter::new();
        w.begin_object();
        w.kv_u64("schema_version", 1);
        w.kv_str("command", "wasm build");
        w.kv_bool("ok", false);
        w.kv_i64("exit_code", exit_code as i64);
        w.kv_str("input", &opts.file);
        w.kv_str("mode", mode_str);
        w.kv_u64("size_bytes", 0);
        w.key("exports");
        w.begin_array();
        w.end_array();
        w.key("excluded");
        w.begin_array();
        w.end_array();
        w.key("imports");
        w.begin_array();
        w.end_array();
        w.key("diagnostics");
        w.begin_array();
        diag.write_json(&mut w);
        w.end_array();
        w.kv_u64("duration_us", started.elapsed().as_micros() as u64);
        w.end_object();
        println!("{}", w.into_string());
    } else {
        eprint!("{}", diag.render_human(opts.color));
    }
    exit_code
}

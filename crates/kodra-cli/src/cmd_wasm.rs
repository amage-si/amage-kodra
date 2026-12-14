//! `kodra wasm build` — Expose `kodra-wasm-aot` directly from the CLI (without linking Wasmtime!),
//! wired into Pilar 1's `kodra-diag` diagnostics and JSON v1 schema.

use crate::args::{WasmBuildOpts, WasmMode, EXIT_CLI_ERROR, EXIT_CODE_ERROR, EXIT_OK};
use crate::diag_bridge::{
    diag_from_compile_error, diag_from_parse_error, diag_from_ts_error, diag_io_error,
    render_human, source_kind_for_path, ts_offset_map,
};
use kodra_ast::Interner;
use kodra_diag::codes;
use kodra_diag::json::{write_diagnostic_json, JsonWriter, SCHEMA_VERSION};
use kodra_diag::{Diagnostic, Phase, SourceTable};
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

    let mut sources = SourceTable::new();
    let raw_src = match fs::read_to_string(&opts.file) {
        Ok(s) => s,
        Err(e) => {
            let diag = diag_io_error(format!("Cannot read '{}': {e}", opts.file));
            return emit_wasm_error(&opts, mode_str, &diag, &sources, started, EXIT_CLI_ERROR);
        }
    };

    let is_ts = opts.force_ts
        || is_ts_path(&opts.file)
        || is_dts_path(&opts.file)
        || is_tsx_path(&opts.file);
    let (exec_src, offset_map) = if is_ts {
        match strip_typescript_with_options(
            &raw_src,
            &StripOptions {
                filename: Some(opts.file.clone()),
            },
        ) {
            Ok(out) => (out.code, ts_offset_map(&out.offset_segments)),
            Err(e) => {
                let sid = sources.register(
                    &opts.file,
                    &raw_src,
                    source_kind_for_path(&opts.file, true, false),
                    None,
                );
                let diag = diag_from_ts_error(&e, sid);
                return emit_wasm_error(&opts, mode_str, &diag, &sources, started, EXIT_CODE_ERROR);
            }
        }
    } else {
        (raw_src.clone(), None)
    };

    let sid = sources.register(
        &opts.file,
        &raw_src,
        source_kind_for_path(&opts.file, is_ts, false),
        offset_map,
    );

    let mut interner = Interner::new();
    let ast = match kodra_parser::parse(&exec_src, &mut interner) {
        Ok(a) => a,
        Err(e) => {
            let diag = diag_from_parse_error(&e, sid);
            return emit_wasm_error(&opts, mode_str, &diag, &sources, started, EXIT_CODE_ERROR);
        }
    };

    let program = match kodra_bytecode::compile(&ast, &mut interner) {
        Ok(p) => p,
        Err(e) => {
            let diag = diag_from_compile_error(&e, sid);
            return emit_wasm_error(&opts, mode_str, &diag, &sources, started, EXIT_CODE_ERROR);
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
            let mut diag = Diagnostic::error(
                "WasmAotError",
                Phase::Wasm,
                Some(codes::E5004_WASM_INELIGIBLE),
                e.to_string(),
            );
            if opts.mode == WasmMode::Standalone {
                diag = diag.with_hint(
                    "Try `--mode dynamic` if functions use objects, strings, arrays, or JSON.",
                );
            }
            return emit_wasm_error(&opts, mode_str, &diag, &sources, started, EXIT_CODE_ERROR);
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
                WasmMode::Standalone => match compile_chunk_to_wasm_with_options(
                    &program,
                    cidx,
                    &fname,
                    CompileOptions::default(),
                ) {
                    Ok(_) => "duplicate export name".to_owned(),
                    Err(err) => err.to_string(),
                },
                WasmMode::Dynamic => match compile_chunk_dynamic(
                    &program,
                    cidx,
                    &fname,
                    DynamicCompileOptions::default(),
                ) {
                    Ok(_) => "duplicate export name".to_owned(),
                    Err(err) => err.to_string(),
                },
            };
            excluded.push(ExcludedFn {
                name: fname,
                reason,
            });
        }
    }

    let mut policy_diags: Vec<Diagnostic> = Vec::new();
    for req in &opts.require_exports {
        if !exported_names.contains(req.as_str()) {
            let reason = excluded
                .iter()
                .find(|ex| &ex.name == req)
                .map(|ex| format!(" (excluded: {})", ex.reason))
                .unwrap_or_else(|| " (function not found in source)".to_owned());
            policy_diags.push(Diagnostic::error(
                "WasmExportError",
                Phase::Wasm,
                Some(codes::E5004_WASM_INELIGIBLE),
                format!("Required export '{req}' was not produced{reason}"),
            ));
        }
    }
    if opts.strict && !excluded.is_empty() {
        for ex in &excluded {
            policy_diags.push(Diagnostic::error(
                "WasmStrictError",
                Phase::Wasm,
                Some(codes::E5004_WASM_INELIGIBLE),
                format!(
                    "Function '{}' excluded under --strict: {}",
                    ex.name, ex.reason
                ),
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
            let diag = diag_io_error(format!("Cannot write '{}': {e}", out_path.display()));
            return emit_wasm_error(&opts, mode_str, &diag, &sources, started, EXIT_CLI_ERROR);
        }
    }

    let elapsed_us = started.elapsed().as_micros() as u64;
    let exit_code = if ok { EXIT_OK } else { EXIT_CODE_ERROR };

    if opts.json {
        let mut w = JsonWriter::new();
        w.begin_obj();
        w.key_u32("schema_version", SCHEMA_VERSION);
        w.key_str("command", "wasm build");
        w.key_bool("ok", ok);
        w.key_i64("exit_code", exit_code as i64);
        w.key_str("input", &opts.file);
        w.key_str("output", &out_path.to_string_lossy());
        w.key_str("mode", mode_str);
        w.key_str(
            "abi",
            match opts.mode {
                WasmMode::Standalone => "kodra-nanbox-v1",
                WasmMode::Dynamic => "kodra-dynamic-host-v1",
            },
        );
        w.key_usize("size_bytes", report.wasm_bytes.len());
        w.key_arr("exports", |w| {
            for exp in &report.exports {
                w.begin_obj();
                w.key_str("name", &exp.name);
                w.key_u64("param_count", exp.param_count as u64);
                w.key_bool("pure_i32_fast_path", exp.used_i32_fast_path);
                w.key_bool("has_this_param", exp.has_this_param);
                w.key_str(
                    "strategy",
                    match exp.strategy {
                        LowerStrategy::Structured => "structured",
                        LowerStrategy::BrTable => "br_table",
                    },
                );
                w.end_obj();
            }
        });
        w.key_arr("excluded", |w| {
            for ex in &excluded {
                w.begin_obj();
                w.key_str("function", &ex.name);
                w.key_str("reason", &ex.reason);
                w.end_obj();
            }
        });
        w.key_arr("imports", |w| {
            for imp in &report.imported_host_fns {
                w.str_val(imp);
            }
        });
        w.key_arr("diagnostics", |w| {
            for d in &policy_diags {
                write_diagnostic_json(w, d, &sources);
            }
        });
        w.key_u64("duration_us", elapsed_us);
        w.end_obj();
        println!("{}", w.finish());
    } else {
        for d in &policy_diags {
            eprint!("{}", render_human(d, &sources, opts.color));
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
                let i32_tag = if exp.used_i32_fast_path {
                    ", pure-i32"
                } else {
                    ""
                };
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
    diag: &Diagnostic,
    sources: &SourceTable,
    started: Instant,
    exit_code: i32,
) -> i32 {
    if opts.json {
        let mut w = JsonWriter::new();
        w.begin_obj();
        w.key_u32("schema_version", SCHEMA_VERSION);
        w.key_str("command", "wasm build");
        w.key_bool("ok", false);
        w.key_i64("exit_code", exit_code as i64);
        w.key_str("input", &opts.file);
        w.key_str("mode", mode_str);
        w.key_u64("size_bytes", 0);
        w.key_arr("exports", |_| {});
        w.key_arr("excluded", |_| {});
        w.key_arr("imports", |_| {});
        w.key_arr("diagnostics", |w| {
            write_diagnostic_json(w, diag, sources);
        });
        w.key_u64("duration_us", started.elapsed().as_micros() as u64);
        w.end_obj();
        println!("{}", w.finish());
    } else {
        eprint!("{}", render_human(diag, sources, opts.color));
    }
    exit_code
}

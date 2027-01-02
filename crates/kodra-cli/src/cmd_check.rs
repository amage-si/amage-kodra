//! `kodra check` — Fast parallel syntax, real ES module graph/export validation
//! (`kodra_vm::modules::check_module_graph`), and bytecode compilation without execution.

use crate::args::{CheckOpts, EXIT_CLI_ERROR, EXIT_CODE_ERROR, EXIT_OK};
use crate::cmd_run::{configure_cli_loader, make_vm};
use crate::diag_bridge::{
    diag_from_compile_error, diag_from_parse_error, diag_io_error, render_human,
    source_kind_for_path,
};
use crate::loader::{build_loaded_module, is_module_path, source_looks_like_esm};
use kodra_ast::Interner;
use kodra_diag::json::{write_diagnostic_json, JsonWriter, SCHEMA_VERSION};
use kodra_diag::{Diagnostic, Phase, Severity, SourceSpan, SourceTable};
use kodra_ts::{is_dts_path, is_ts_path, is_tsx_path};
use std::collections::HashSet;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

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

struct FileCheckOutput {
    diags: Vec<Diagnostic>,
    sources: SourceTable,
}

pub fn cmd_check(opts: CheckOpts) -> i32 {
    let started = Instant::now();

    if opts.from_stdin {
        let mut src = String::new();
        if let Err(e) = std::io::stdin().read_to_string(&mut src) {
            let out = FileCheckOutput {
                diags: vec![diag_io_error(format!("Failed reading stdin: {e}"))],
                sources: SourceTable::new(),
            };
            return emit_check_report(&opts, 0, vec![out], started, EXIT_CLI_ERROR);
        }
        let vname = opts
            .stdin_filename
            .clone()
            .unwrap_or_else(|| if opts.force_ts { "<stdin>.ts" } else { "<stdin>.js" }.to_owned());
        let out = check_source(
            &vname,
            &src,
            opts.force_ts,
            opts.force_module,
            opts.stdin_filename.as_deref(),
        );
        let code = if out.diags.is_empty() {
            EXIT_OK
        } else {
            EXIT_CODE_ERROR
        };
        return emit_check_report(&opts, 1, vec![out], started, code);
    }

    let mut files: Vec<PathBuf> = Vec::new();
    let mut visited_dirs: HashSet<PathBuf> = HashSet::new();
    let mut io_outs: Vec<FileCheckOutput> = Vec::new();

    for p in &opts.paths {
        let path = PathBuf::from(p);
        if !path.exists() {
            io_outs.push(FileCheckOutput {
                diags: vec![diag_io_error(format!("Path not found: '{p}'"))],
                sources: SourceTable::new(),
            });
            continue;
        }
        if path.is_file() {
            files.push(path);
        } else if path.is_dir() {
            collect_check_files(&path, &mut visited_dirs, &mut files);
        }
    }
    files.sort();
    files.dedup();

    if !io_outs.is_empty() && files.is_empty() {
        return emit_check_report(&opts, 0, io_outs, started, EXIT_CLI_ERROR);
    }

    let num_files = files.len();
    let next_idx = AtomicUsize::new(0);
    let err_count = AtomicUsize::new(io_outs.len());
    let results: Mutex<Vec<(usize, FileCheckOutput)>> = Mutex::new(Vec::with_capacity(num_files));
    let jobs = opts.jobs.min(num_files.max(1));

    std::thread::scope(|s| {
        for _ in 0..jobs {
            s.spawn(|| loop {
                if opts.max_errors > 0 && err_count.load(Ordering::Relaxed) >= opts.max_errors {
                    break;
                }
                let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                if idx >= num_files {
                    break;
                }
                let path = &files[idx];
                let path_str = path.to_string_lossy().into_owned();
                let out = match fs::read_to_string(path) {
                    Ok(src) => check_source(
                        &path_str,
                        &src,
                        opts.force_ts,
                        opts.force_module,
                        Some(&path_str),
                    ),
                    Err(e) => FileCheckOutput {
                        diags: vec![diag_io_error(format!("Cannot read '{path_str}': {e}"))],
                        sources: SourceTable::new(),
                    },
                };
                if !out.diags.is_empty() {
                    err_count.fetch_add(out.diags.len(), Ordering::Relaxed);
                    results.lock().unwrap().push((idx, out));
                }
            });
        }
    });

    let mut grouped = results.into_inner().unwrap();
    grouped.sort_by_key(|(idx, _)| *idx);
    let mut all_outs = io_outs;
    for (_, o) in grouped {
        all_outs.push(o);
    }

    let total_errors: usize = all_outs
        .iter()
        .flat_map(|o| o.diags.iter())
        .filter(|d| d.severity == Severity::Error)
        .count();
    let exit_code = if total_errors == 0 {
        EXIT_OK
    } else {
        EXIT_CODE_ERROR
    };
    emit_check_report(&opts, num_files, all_outs, started, exit_code)
}

fn check_source(
    display_name: &str,
    raw_src: &str,
    force_ts: bool,
    force_module: bool,
    resolve_from: Option<&str>,
) -> FileCheckOutput {
    if is_dts_path(display_name) {
        return FileCheckOutput {
            diags: Vec::new(),
            sources: SourceTable::new(),
        };
    }

    let is_ts = force_ts || is_ts_path(display_name);
    let loaded = match build_loaded_module(display_name, raw_src.to_owned(), force_ts) {
        Ok(l) => l,
        Err(err) => {
            let mut sources = SourceTable::new();
            let sid = sources.register(
                display_name,
                raw_src,
                source_kind_for_path(display_name, true, force_module),
                None,
            );
            let mut diag = Diagnostic::error(
                "TypeScriptError",
                Phase::TypeScript,
                err.code,
                err.message,
            );
            if let Some(sp) = err.span {
                diag = diag.with_primary(SourceSpan::new(sid, sp), "");
            }
            if let Some(h) = err.hint {
                diag = diag.with_hint(h);
            }
            return FileCheckOutput {
                diags: vec![diag],
                sources,
            };
        }
    };

    let is_mod = force_module
        || is_module_path(display_name)
        || source_looks_like_esm(loaded.executable_str());

    if is_mod {
        // Real module graph check via Pilar 1's shared module preparation pipeline
        // (`resolve -> load -> transform -> parse -> link -> lower -> compile`, ZERO execution)!
        let mut vm = make_vm(false, false);
        configure_cli_loader(&mut vm, resolve_from, force_ts);
        let entry_id = resolve_from
            .and_then(|p| fs::canonicalize(p).ok())
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|| display_name.to_owned());

        match kodra_vm::modules::check_module_graph(&mut vm, &entry_id, Some(loaded)) {
            Ok(_) => {
                return FileCheckOutput {
                    diags: Vec::new(),
                    sources: std::mem::replace(&mut vm.sources, SourceTable::new()),
                };
            }
            Err(e) => {
                let diag = vm.runtime_error_to_diagnostic(&e);
                return FileCheckOutput {
                    diags: vec![diag],
                    sources: std::mem::replace(&mut vm.sources, SourceTable::new()),
                };
            }
        }
    }

    // Script check: parse + compile with independent Interner
    let mut sources = SourceTable::new();
    let sid = sources.register(
        display_name,
        &loaded.original_source,
        source_kind_for_path(display_name, is_ts, false),
        loaded.offset_map(),
    );
    let mut interner = Interner::new();
    let ast = match kodra_parser::parse(loaded.executable_str(), &mut interner) {
        Ok(a) => a,
        Err(e) => {
            return FileCheckOutput {
                diags: vec![diag_from_parse_error(&e, sid)],
                sources,
            };
        }
    };
    if let Err(e) = kodra_bytecode::compile(&ast, &mut interner) {
        return FileCheckOutput {
            diags: vec![diag_from_compile_error(&e, sid)],
            sources,
        };
    }

    FileCheckOutput {
        diags: Vec::new(),
        sources,
    }
}

fn collect_check_files(dir: &Path, visited: &mut HashSet<PathBuf>, out: &mut Vec<PathBuf>) {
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
                collect_check_files(&p, visited, out);
            }
        } else if p.is_file() && is_checkable_file(&name_str) {
            out.push(p);
        }
    }
}

fn is_checkable_file(name: &str) -> bool {
    if is_dts_path(name) || is_tsx_path(name) {
        return false;
    }
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".js")
        || lower.ends_with(".mjs")
        || lower.ends_with(".ts")
        || lower.ends_with(".mts")
}

fn emit_check_report(
    opts: &CheckOpts,
    files_checked: usize,
    outputs: Vec<FileCheckOutput>,
    started: Instant,
    exit_code: i32,
) -> i32 {
    let elapsed_us = started.elapsed().as_micros() as u64;
    let mut errors = 0usize;
    let mut warnings = 0usize;
    let mut shown = 0usize;
    let max_err = opts.max_errors;

    for out in &outputs {
        for d in &out.diags {
            if max_err > 0 && shown >= max_err {
                break;
            }
            match d.severity {
                Severity::Error => errors += 1,
                Severity::Warning => warnings += 1,
                Severity::Note => {}
            }
            shown += 1;
        }
    }

    if opts.json {
        let mut w = JsonWriter::new();
        w.begin_obj();
        w.key_u32("schema_version", SCHEMA_VERSION);
        w.key_str("command", "check");
        w.key_bool("ok", exit_code == EXIT_OK);
        w.key_i64("exit_code", exit_code as i64);
        w.key_obj("checks", |w| {
            w.key_bool("syntax", true);
            w.key_bool("module_resolution", true);
            w.key_bool("module_linking", true);
            w.key_bool("bytecode", true);
            w.key_bool("type_checking", false);
        });
        w.key_usize("files_checked", files_checked);
        w.key_usize("errors", errors);
        w.key_usize("warnings", warnings);
        w.key_arr("diagnostics", |w| {
            let mut count = 0usize;
            for out in &outputs {
                for d in &out.diags {
                    if max_err > 0 && count >= max_err {
                        break;
                    }
                    write_diagnostic_json(w, d, &out.sources);
                    count += 1;
                }
            }
        });
        w.key_u64("duration_us", elapsed_us);
        w.end_obj();
        println!("{}", w.finish());
    } else {
        let mut count = 0usize;
        for out in &outputs {
            for d in &out.diags {
                if max_err > 0 && count >= max_err {
                    break;
                }
                eprint!("{}", render_human(d, &out.sources, opts.color));
                count += 1;
            }
        }
        if !opts.quiet {
            let ms = elapsed_us as f64 / 1000.0;
            let (green, red, reset) = if opts.color {
                ("\x1b[32m", "\x1b[31m", "\x1b[0m")
            } else {
                ("", "", "")
            };
            if errors == 0 {
                println!(
                    "{green}check ok{reset}: {files_checked} file(s) checked in {ms:.2} ms (syntax + module graph/exports + bytecode; type-checking: off)"
                );
            } else {
                eprintln!(
                    "{red}check failed{reset}: {errors} error(s), {warnings} warning(s) across {files_checked} file(s) in {ms:.2} ms"
                );
            }
        }
    }
    exit_code
}

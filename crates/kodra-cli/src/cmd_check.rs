//! `kodra check` — Fast parallel syntax, module resolution, and bytecode validation (no execution).

use crate::args::{CheckOpts, EXIT_CLI_ERROR, EXIT_CODE_ERROR, EXIT_OK};
use crate::diag_bridge::CliDiag;
use crate::json::JsonWriter;
use crate::loader::{is_module_path, source_looks_like_esm, CliModuleLoader};
use kodra_ast::{Interner, StmtKind};
use kodra_ts::{is_dts_path, is_ts_path, is_tsx_path, strip_typescript_with_options, StripOptions};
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

pub fn cmd_check(opts: CheckOpts) -> i32 {
    let started = Instant::now();

    if opts.from_stdin {
        let mut src = String::new();
        if let Err(e) = std::io::stdin().read_to_string(&mut src) {
            let diag = CliDiag::simple("KODRA_E7001", "IoError", "cli", format!("Failed reading stdin: {e}"));
            return emit_check_report(&opts, 0, vec![diag], started, EXIT_CLI_ERROR);
        }
        let vname = opts
            .stdin_filename
            .clone()
            .unwrap_or_else(|| if opts.force_ts { "<stdin>.ts" } else { "<stdin>.js" }.to_owned());
        let diags = check_source(&vname, &src, opts.force_ts, opts.force_module, opts.stdin_filename.as_deref());
        let code = if diags.is_empty() { EXIT_OK } else { EXIT_CODE_ERROR };
        return emit_check_report(&opts, 1, diags, started, code);
    }

    // Discover all files deterministically (sorted, skipping ignored dirs, symlink-cycle safe)
    let mut files: Vec<PathBuf> = Vec::new();
    let mut visited_dirs: HashSet<PathBuf> = HashSet::new();
    let mut io_diags: Vec<CliDiag> = Vec::new();

    for p in &opts.paths {
        let path = PathBuf::from(p);
        if !path.exists() {
            io_diags.push(CliDiag::simple(
                "KODRA_E7001",
                "IoError",
                "cli",
                format!("Path not found: '{p}'"),
            ));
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

    if !io_diags.is_empty() && files.is_empty() {
        return emit_check_report(&opts, 0, io_diags, started, EXIT_CLI_ERROR);
    }

    // Parallel check across `opts.jobs` worker threads (independent Interner per worker!)
    let num_files = files.len();
    let next_idx = AtomicUsize::new(0);
    let err_count = AtomicUsize::new(io_diags.len());
    let results: Mutex<Vec<(usize, Vec<CliDiag>)>> = Mutex::new(Vec::with_capacity(num_files));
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
                let diags = match fs::read_to_string(path) {
                    Ok(src) => check_source(
                        &path_str,
                        &src,
                        opts.force_ts,
                        opts.force_module,
                        Some(&path_str),
                    ),
                    Err(e) => vec![CliDiag::simple(
                        "KODRA_E7001",
                        "IoError",
                        "cli",
                        format!("Cannot read '{path_str}': {e}"),
                    )],
                };
                if !diags.is_empty() {
                    err_count.fetch_add(diags.len(), Ordering::Relaxed);
                    results.lock().unwrap().push((idx, diags));
                }
            });
        }
    });

    // Reassemble diagnostics in deterministic file order
    let mut grouped = results.into_inner().unwrap();
    grouped.sort_by_key(|(idx, _)| *idx);
    let mut all_diags = io_diags;
    for (_, ds) in grouped {
        all_diags.extend(ds);
    }
    if opts.max_errors > 0 && all_diags.len() > opts.max_errors {
        all_diags.truncate(opts.max_errors);
    }

    let exit_code = if all_diags.is_empty() {
        EXIT_OK
    } else {
        EXIT_CODE_ERROR
    };
    emit_check_report(&opts, num_files, all_diags, started, exit_code)
}

fn check_source(
    display_name: &str,
    raw_src: &str,
    force_ts: bool,
    force_module: bool,
    resolve_from: Option<&str>,
) -> Vec<CliDiag> {
    if is_dts_path(display_name) {
        return Vec::new(); // Skip ambient .d.ts files during directory checks
    }
    let is_ts = force_ts || is_ts_path(display_name);
    let exec_src = if is_ts {
        match strip_typescript_with_options(
            raw_src,
            &StripOptions {
                filename: Some(display_name.to_owned()),
            },
        ) {
            Ok(out) => out.code,
            Err(e) => return vec![CliDiag::from_ts_error(&e, display_name, raw_src)],
        }
    } else {
        raw_src.to_owned()
    };

    let is_mod = force_module
        || is_module_path(display_name)
        || (is_ts && source_looks_like_esm(&exec_src))
        || source_looks_like_esm(&exec_src);

    let mut interner = Interner::new();
    let ast = if is_mod {
        kodra_parser::parse_module(&exec_src, &mut interner)
    } else {
        kodra_parser::parse(&exec_src, &mut interner)
    };
    let ast = match ast {
        Ok(a) => a,
        Err(e) => {
            return vec![CliDiag::from_span_error(
                "KODRA_E1001",
                "SyntaxError",
                "parse",
                e.message,
                display_name,
                raw_src,
                e.span.start,
                e.span.end,
            )];
        }
    };

    let mut diags = Vec::new();

    // Check bytecode compilation
    if let Err(e) = kodra_bytecode::compile(&ast, &mut interner) {
        diags.push(CliDiag::from_span_error(
            "KODRA_E5001",
            "CompileError",
            "compile",
            e.message,
            display_name,
            raw_src,
            e.span.start,
            e.span.end,
        ));
    }

    // Check static ES module import/re-export resolution
    if is_mod {
        let base_dir = resolve_from
            .and_then(|p| Path::new(p).parent())
            .filter(|p| !p.as_os_str().is_empty())
            .map(Path::to_path_buf)
            .unwrap_or_else(|| std::env::current_dir().unwrap_or_default());
        let loader = CliModuleLoader::new(base_dir, force_ts);
        for stmt in &ast.body {
            let spec_and_span = match &stmt.kind {
                StmtKind::Import(decl) => Some((decl.source.as_ref(), decl.span)),
                StmtKind::ExportNamed(decl) => decl.source.as_deref().map(|s| (s, decl.span)),
                StmtKind::ExportAll(decl) => Some((decl.source.as_ref(), decl.span)),
                _ => None,
            };
            if let Some((spec, span)) = spec_and_span {
                if let Err(msg) = loader.resolve_path(spec, resolve_from) {
                    diags.push(CliDiag::from_span_error(
                        "KODRA_E4001",
                        "ModuleResolutionError",
                        "module",
                        msg,
                        display_name,
                        raw_src,
                        span.start,
                        span.end,
                    ));
                }
            }
        }
    }

    diags
}

fn collect_check_files(dir: &Path, visited: &mut HashSet<PathBuf>, out: &mut Vec<PathBuf>) {
    let canon = dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf());
    if !visited.insert(canon) {
        return; // Symlink cycle guard!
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
    diags: Vec<CliDiag>,
    started: Instant,
    exit_code: i32,
) -> i32 {
    let elapsed_us = started.elapsed().as_micros() as u64;
    let errors = diags.iter().filter(|d| d.severity == "error").count();
    let warnings = diags.iter().filter(|d| d.severity == "warning").count();

    if opts.json {
        let mut w = JsonWriter::new();
        w.begin_object();
        w.kv_u64("schema_version", 1);
        w.kv_str("command", "check");
        w.kv_bool("ok", exit_code == EXIT_OK);
        w.kv_i64("exit_code", exit_code as i64);
        w.key("checks");
        w.begin_object();
        w.kv_bool("syntax", true);
        w.kv_bool("module_resolution", true);
        w.kv_bool("bytecode", true);
        w.kv_bool("type_checking", false);
        w.end_object();
        w.kv_u64("files_checked", files_checked as u64);
        w.kv_u64("errors", errors as u64);
        w.kv_u64("warnings", warnings as u64);
        w.key("diagnostics");
        w.begin_array();
        for d in &diags {
            d.write_json(&mut w);
        }
        w.end_array();
        w.kv_u64("duration_us", elapsed_us);
        w.end_object();
        println!("{}", w.into_string());
    } else {
        for d in &diags {
            eprint!("{}", d.render_human(opts.color));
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
                    "{green}check ok{reset}: {files_checked} file(s) checked in {ms:.2} ms (syntax + modules + bytecode; type-checking: off)"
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

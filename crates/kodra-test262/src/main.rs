mod frontmatter;
mod report;
mod runner;

use std::env;
use std::path::PathBuf;
use std::process;
use std::time::Instant;

fn default_test262_root() -> PathBuf {
    if let Ok(p) = env::var("TEST262_ROOT") {
        if !p.is_empty() {
            return PathBuf::from(p);
        }
    }
    if let Ok(home) = env::var("HOME") {
        if !home.is_empty() {
            return PathBuf::from(home).join(".cache/kodra/test262");
        }
    }
    PathBuf::from(".cache/kodra/test262")
}

const CORE_SUITES: &[&str] = &[
    "language/types",
    "language/literals",
    "language/expressions",
    "language/statements",
    "built-ins/Array",
    "built-ins/Object",
    "built-ins/String",
    "built-ins/Number",
    "built-ins/Math",
    "built-ins/JSON",
    "built-ins/Map",
    "built-ins/Set",
    "built-ins/Date",
    "built-ins/Promise",
    "built-ins/Boolean",
    "built-ins/Error",
    "built-ins/Function",
    "built-ins/RegExp",
];

struct CliConfig {
    root: PathBuf,
    suites: Vec<String>,
    use_jit: bool,
    timeout_ms: u64,
    top_failures: usize,
    json_path: Option<PathBuf>,
    filter: Option<String>,
    jobs: usize,
    skip_async: bool,
    worker_mode: bool,
}

fn usage() -> ! {
    eprintln!(
        "kodra-test262 — Official TC39 Test262 Runner for Kodra\n\
         Usage:\n  \
         kodra-test262 [options]\n\n\
         Options:\n  \
         --root <path>           Path to tc39/test262 checkout (default: $TEST262_ROOT or ~/.cache/kodra/test262)\n  \
         --suite <subpath>       Suite subpath (repeatable or comma-separated; 'core' or 'all'; default: core)\n  \
         --jit                   Enable 4-Tier Apex JIT (default)\n  \
         --no-jit                Run interpreter only (disable JIT)\n  \
         --timeout-ms <ms>       Per-test timeout in milliseconds (default: 1500)\n  \
         --top-failures <N>      Number of top failure clusters to display (default: 25)\n  \
         --json <path>           Write full JSON report for before/after diffs\n  \
         --filter <substring>    Run only test paths containing substring\n  \
         --jobs, -j <N>          Number of parallel worker processes (default: CPU count)\n  \
         --skip-async            Skip flags:[async] tests instead of running with $DONE hook\n  \
         --help, -h              Show this help"
    );
    process::exit(2);
}

fn parse_args() -> CliConfig {
    let args: Vec<String> = env::args().skip(1).collect();
    let default_jobs = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8);

    let mut cfg = CliConfig {
        root: default_test262_root(),
        suites: Vec::new(),
        use_jit: true,
        timeout_ms: 1500,
        top_failures: 25,
        json_path: None,
        filter: None,
        jobs: default_jobs,
        skip_async: false,
        worker_mode: false,
    };

    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "--help" | "-h" => usage(),
            "--worker" => cfg.worker_mode = true,
            "--jit" => cfg.use_jit = true,
            "--no-jit" => cfg.use_jit = false,
            "--skip-async" => cfg.skip_async = true,
            "--root" => {
                i += 1;
                let Some(val) = args.get(i) else { usage() };
                cfg.root = PathBuf::from(val);
            }
            "--suite" => {
                i += 1;
                let Some(val) = args.get(i) else { usage() };
                for part in val.split(',') {
                    let s = part.trim().trim_matches('/');
                    if s.is_empty() {
                        continue;
                    }
                    if s == "core" {
                        for &cs in CORE_SUITES {
                            cfg.suites.push(cs.to_owned());
                        }
                    } else {
                        cfg.suites.push(s.to_owned());
                    }
                }
            }
            "--timeout-ms" => {
                i += 1;
                let Some(val) = args.get(i) else { usage() };
                cfg.timeout_ms = val.parse().unwrap_or_else(|_| {
                    eprintln!("error: invalid --timeout-ms '{val}'");
                    process::exit(2);
                });
            }
            "--top-failures" => {
                i += 1;
                let Some(val) = args.get(i) else { usage() };
                cfg.top_failures = val.parse().unwrap_or_else(|_| {
                    eprintln!("error: invalid --top-failures '{val}'");
                    process::exit(2);
                });
            }
            "--json" => {
                i += 1;
                let Some(val) = args.get(i) else { usage() };
                cfg.json_path = Some(PathBuf::from(val));
            }
            "--filter" => {
                i += 1;
                let Some(val) = args.get(i) else { usage() };
                cfg.filter = Some(val.clone());
            }
            "--jobs" | "-j" => {
                i += 1;
                let Some(val) = args.get(i) else { usage() };
                cfg.jobs = val.parse().unwrap_or_else(|_| {
                    eprintln!("error: invalid --jobs '{val}'");
                    process::exit(2);
                });
            }
            other => {
                eprintln!("error: unknown argument '{other}'");
                usage();
            }
        }
        i += 1;
    }

    if cfg.suites.is_empty() {
        cfg.suites = CORE_SUITES.iter().map(|&s| s.to_owned()).collect();
    }

    cfg
}

fn main() {
    let cfg = parse_args();

    if cfg.worker_mode {
        runner::run_worker_loop(&cfg.root, cfg.use_jit, cfg.skip_async);
        return;
    }

    if !cfg.root.join("test").is_dir() || !cfg.root.join("harness").is_dir() {
        eprintln!(
            "error: Test262 root '{}' must contain 'test/' and 'harness/' directories",
            cfg.root.display()
        );
        process::exit(1);
    }

    let started = Instant::now();
    let discovered = runner::discover_tests(
        &cfg.root,
        &cfg.suites,
        cfg.filter.as_deref(),
        cfg.skip_async,
    );
    let total_disc = discovered.len();
    let to_eval = discovered.iter().filter(|d| d.skip_reason.is_none()).count();
    eprintln!(
        "[kodra-test262] Discovered {total_disc} tests ({to_eval} to evaluate, {} skipped) across {} suites — spawning {} workers ({}, timeout={}ms)...",
        total_disc - to_eval,
        cfg.suites.len(),
        cfg.jobs.min(to_eval.max(1)),
        if cfg.use_jit { "JIT" } else { "no-JIT" },
        cfg.timeout_ms
    );

    let results = runner::run_all_tests(
        &cfg.root,
        discovered,
        cfg.use_jit,
        cfg.skip_async,
        cfg.timeout_ms,
        cfg.jobs,
    );

    let elapsed = started.elapsed().as_secs_f64();
    let rep = report::build_report(&results, cfg.top_failures, elapsed, cfg.use_jit, cfg.timeout_ms);
    report::print_report(&rep);

    if let Some(json_path) = &cfg.json_path {
        if let Err(e) = report::write_json_report(json_path, &rep, &results) {
            eprintln!("error: failed to write JSON report to '{}': {e}", json_path.display());
            process::exit(1);
        }
        eprintln!("[kodra-test262] Wrote JSON report to {}", json_path.display());
    }
}

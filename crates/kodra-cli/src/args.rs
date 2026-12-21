//! Zero-dependency CLI argument parser and help/version metadata for `kodra`.

use crate::json::{JsonWriter, SCHEMA_VERSION};
use std::env;
use std::io::IsTerminal;
use std::path::PathBuf;

pub const KODRA_VERSION: &str = "0.12.0";

pub const EXIT_OK: i32 = 0;
pub const EXIT_CODE_ERROR: i32 = 1;
pub const EXIT_CLI_ERROR: i32 = 2;
pub const EXIT_INTERNAL_ERROR: i32 = 3;
pub const EXIT_TIMEOUT: i32 = 124;

#[derive(Debug, Clone, Default)]
pub struct SandboxCliOpts {
    pub sandbox: bool,
    pub timeout_ms: Option<u64>,
    pub max_fuel: Option<u64>,
    pub max_heap_mb: Option<usize>,
    pub no_eval: bool,
    pub seed: Option<u64>,
    pub fixed_now_ms: Option<f64>,
}

impl SandboxCliOpts {
    pub fn is_active(&self) -> bool {
        self.sandbox
            || self.timeout_ms.is_some()
            || self.max_fuel.is_some()
            || self.max_heap_mb.is_some()
            || self.no_eval
            || self.seed.is_some()
            || self.fixed_now_ms.is_some()
    }
}

#[derive(Debug, Clone)]
pub enum Command {
    Run(RunOpts),
    Eval(EvalOpts),
    Profile(ProfileOpts),
    Check(CheckOpts),
    Test(TestOpts),
    TestWorker(TestWorkerOpts),
    WasmBuild(WasmBuildOpts),
    Repl(ReplOpts),
    Disasm(DisasmOpts),
    Explain { code: String, json: bool, color: bool },
    Version { json: bool },
    Help { topic: Option<String>, json: bool },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorMode {
    Auto,
    Always,
    Never,
}

#[derive(Debug, Clone)]
pub struct ProfileOpts {
    pub file: String,
    pub top: usize,
    pub force_ts: bool,
    pub force_module: bool,
    pub use_jit: bool,
    pub json: bool,
    pub color: bool,
}

#[derive(Debug, Clone)]
pub struct RunOpts {
    pub file: String,
    pub force_ts: bool,
    pub force_module: bool,
    pub use_jit: bool,
    pub show_time: bool,
    pub show_stats: bool,
    pub trace_jit: bool,
    pub json: bool,
    pub color: bool,
    pub sandbox: SandboxCliOpts,
    #[allow(dead_code)]
    pub script_args: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct EvalOpts {
    pub code: Option<String>,
    pub from_stdin: bool,
    pub stdin_filename: Option<String>,
    pub force_ts: bool,
    pub force_module: bool,
    pub use_jit: bool,
    pub show_time: bool,
    pub show_stats: bool,
    pub trace_jit: bool,
    pub json: bool,
    pub color: bool,
    pub sandbox: SandboxCliOpts,
}

#[derive(Debug, Clone)]
pub struct CheckOpts {
    pub paths: Vec<String>,
    pub from_stdin: bool,
    pub stdin_filename: Option<String>,
    pub force_ts: bool,
    pub force_module: bool,
    pub jobs: usize,
    pub max_errors: usize,
    pub quiet: bool,
    pub json: bool,
    pub color: bool,
}

#[derive(Debug, Clone)]
pub struct TestOpts {
    pub paths: Vec<String>,
    pub filter: Option<String>,
    pub timeout_ms: u64,
    pub bail: bool,
    pub jobs: usize,
    pub list_only: bool,
    pub fail_on_empty: bool,
    pub use_jit: bool,
    pub json: bool,
    pub color: bool,
}

#[derive(Debug, Clone)]
pub struct TestWorkerOpts {
    pub file: String,
    pub filter: Option<String>,
    pub list_only: bool,
    pub use_jit: bool,
    pub bail: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WasmMode {
    Standalone,
    Dynamic,
}

#[derive(Debug, Clone)]
pub struct WasmBuildOpts {
    pub file: String,
    pub output: Option<PathBuf>,
    pub mode: WasmMode,
    pub force_ts: bool,
    pub require_exports: Vec<String>,
    pub strict: bool,
    pub json: bool,
    pub color: bool,
}

#[derive(Debug, Clone)]
pub struct ReplOpts {
    pub force_ts: bool,
    pub use_jit: bool,
    pub color: bool,
}

#[derive(Debug, Clone)]
pub struct DisasmOpts {
    pub file: String,
    pub force_ts: bool,
    pub force_module: bool,
    pub color: bool,
}

#[derive(Debug)]
pub struct CliArgError {
    pub command: String,
    pub message: String,
    pub hint: Option<String>,
    pub json: bool,
}

pub fn default_color(no_color_flag: bool, json: bool) -> bool {
    if no_color_flag || json {
        return false;
    }
    if env::var_os("NO_COLOR").is_some() {
        return false;
    }
    if env::var("FORCE_COLOR").is_ok_and(|v| v != "0" && !v.is_empty()) {
        return true;
    }
    std::io::stderr().is_terminal()
}

pub fn resolve_color_mode(mode: ColorMode, json: bool) -> bool {
    if json {
        return false;
    }
    match mode {
        ColorMode::Always => true,
        ColorMode::Never => false,
        ColorMode::Auto => {
            if env::var_os("NO_COLOR").is_some() {
                return false;
            }
            if env::var("FORCE_COLOR").is_ok_and(|v| v != "0" && !v.is_empty()) {
                return true;
            }
            std::io::stdout().is_terminal()
        }
    }
}

pub fn default_jobs() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 16))
        .unwrap_or(4)
}

pub fn parse_cli(raw_args: &[String]) -> Result<Command, CliArgError> {
    let want_json = raw_args.iter().any(|a| a == "--json");
    if raw_args.is_empty() {
        return Ok(Command::Help {
            topic: None,
            json: false,
        });
    }

    let first = raw_args[0].as_str();
    match first {
        "--version" | "-V" | "version" => Ok(Command::Version { json: want_json }),
        "--help" | "-h" | "help" => {
            let topic = raw_args
                .get(1)
                .filter(|s| !s.starts_with('-'))
                .cloned();
            Ok(Command::Help {
                topic,
                json: want_json,
            })
        }
        "run" => parse_run(&raw_args[1..], false),
        "eval" | "-e" => parse_eval(&raw_args[1..]),
        "profile" => parse_profile(&raw_args[1..]),
        "check" => parse_check(&raw_args[1..]),
        "test" => parse_test(&raw_args[1..]),
        "__test-worker" => parse_test_worker(&raw_args[1..]),
        "wasm" => parse_wasm(&raw_args[1..]),
        "repl" => parse_repl(&raw_args[1..]),
        "disasm" => parse_disasm(&raw_args[1..]),
        "explain" => parse_explain(&raw_args[1..]),
        other => {
            // Shorthand: `kodra [flags...] <file.js|mjs|ts|mts>`
            if !other.starts_with('-') && std::fs::metadata(other).is_ok() {
                return parse_run(raw_args, true);
            }
            // Check if a flag precedes a file shorthand (`kodra --ts app.ts`)
            if other.starts_with('-') {
                let mut has_file = false;
                for a in raw_args {
                    if a == "--" {
                        break;
                    }
                    if !a.starts_with('-') && std::fs::metadata(a).is_ok() {
                        has_file = true;
                        break;
                    }
                }
                if has_file {
                    return parse_run(raw_args, true);
                }
            }
            Err(CliArgError {
                command: "cli".to_owned(),
                message: format!("Unknown command or file '{other}'"),
                hint: Some("Run `kodra --help` to see available commands.".to_owned()),
                json: want_json,
            })
        }
    }
}

fn try_parse_sandbox_flag(
    cmd: &str,
    args: &[String],
    i: &mut usize,
    want_json: bool,
    out: &mut SandboxCliOpts,
) -> Result<bool, CliArgError> {
    let raw = args[*i].as_str();
    let (flag, inline_val) = match raw.split_once('=') {
        Some((k, v)) => (k, Some(v)),
        None => (raw, None),
    };
    let take_val = |args: &[String],
                    i: &mut usize,
                    inline_val: Option<&str>,
                    flag_name: &str|
     -> Result<String, CliArgError> {
        if let Some(v) = inline_val {
            *i += 1;
            return Ok(v.to_owned());
        }
        *i += 1;
        let Some(v) = args.get(*i) else {
            return Err(CliArgError {
                command: cmd.to_owned(),
                message: format!("Missing value for `{flag_name}`"),
                hint: None,
                json: want_json,
            });
        };
        *i += 1;
        Ok(v.clone())
    };

    match flag {
        "--sandbox" => {
            if inline_val.is_some() {
                return Err(CliArgError {
                    command: cmd.to_owned(),
                    message: "`--sandbox` does not accept a value".to_owned(),
                    hint: None,
                    json: want_json,
                });
            }
            out.sandbox = true;
            *i += 1;
            Ok(true)
        }
        "--no-eval" => {
            if inline_val.is_some() {
                return Err(CliArgError {
                    command: cmd.to_owned(),
                    message: "`--no-eval` does not accept a value".to_owned(),
                    hint: None,
                    json: want_json,
                });
            }
            out.no_eval = true;
            *i += 1;
            Ok(true)
        }
        "--timeout-ms" => {
            let v = take_val(args, i, inline_val, "--timeout-ms")?;
            let ms = v.parse::<u64>().map_err(|_| CliArgError {
                command: cmd.to_owned(),
                message: format!("Invalid `--timeout-ms` value '{v}'"),
                hint: Some("Provide a non-negative integer in milliseconds (e.g. --timeout-ms 100).".to_owned()),
                json: want_json,
            })?;
            out.timeout_ms = Some(ms);
            Ok(true)
        }
        "--max-fuel" => {
            let v = take_val(args, i, inline_val, "--max-fuel")?;
            let fuel = v.parse::<u64>().map_err(|_| CliArgError {
                command: cmd.to_owned(),
                message: format!("Invalid `--max-fuel` value '{v}'"),
                hint: Some("Provide a non-negative integer fuel budget (e.g. --max-fuel 100000).".to_owned()),
                json: want_json,
            })?;
            out.max_fuel = Some(fuel);
            Ok(true)
        }
        "--max-heap-mb" => {
            let v = take_val(args, i, inline_val, "--max-heap-mb")?;
            let mb = v.parse::<usize>().ok().filter(|&n| n >= 1).ok_or_else(|| CliArgError {
                command: cmd.to_owned(),
                message: format!("Invalid `--max-heap-mb` value '{v}'"),
                hint: Some("Provide a positive integer >= 1 (megabytes).".to_owned()),
                json: want_json,
            })?;
            out.max_heap_mb = Some(mb);
            Ok(true)
        }
        "--seed" => {
            let v = take_val(args, i, inline_val, "--seed")?;
            let seed = v.parse::<u64>().map_err(|_| CliArgError {
                command: cmd.to_owned(),
                message: format!("Invalid `--seed` value '{v}'"),
                hint: Some("Provide an unsigned 64-bit integer PRNG seed (e.g. --seed 42).".to_owned()),
                json: want_json,
            })?;
            out.seed = Some(seed);
            Ok(true)
        }
        "--fixed-now-ms" => {
            let v = take_val(args, i, inline_val, "--fixed-now-ms")?;
            let now = v.parse::<f64>().ok().filter(|n| n.is_finite()).ok_or_else(|| CliArgError {
                command: cmd.to_owned(),
                message: format!("Invalid `--fixed-now-ms` value '{v}'"),
                hint: Some("Provide a finite epoch timestamp in milliseconds (e.g. --fixed-now-ms 1700000000000).".to_owned()),
                json: want_json,
            })?;
            out.fixed_now_ms = Some(now);
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn parse_run(args: &[String], shorthand: bool) -> Result<Command, CliArgError> {
    let want_json = args.iter().any(|a| a == "--json");
    let mut force_ts = false;
    let mut force_module = false;
    let mut use_jit = true;
    let mut show_time = false;
    let mut show_stats = false;
    let mut trace_jit = false;
    let mut json = false;
    let mut no_color = false;
    let mut sandbox = SandboxCliOpts::default();
    let mut file: Option<String> = None;
    let mut script_args = Vec::new();
    let mut after_dd = false;

    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if after_dd {
            script_args.push(a.clone());
            i += 1;
            continue;
        }
        if a == "--" {
            after_dd = true;
            i += 1;
            continue;
        }
        if file.is_some() && !a.starts_with('-') {
            script_args.push(a.clone());
            i += 1;
            continue;
        }
        if try_parse_sandbox_flag("run", args, &mut i, want_json, &mut sandbox)? {
            continue;
        }
        match a.as_str() {
            "--help" | "-h" => {
                return Ok(Command::Help {
                    topic: Some("run".to_owned()),
                    json: want_json,
                });
            }
            "--ts" => force_ts = true,
            "--module" | "--esm" => force_module = true,
            "--jit" => use_jit = true,
            "--no-jit" => use_jit = false,
            "--time" => show_time = true,
            "--stats" => show_stats = true,
            "--trace-jit" => trace_jit = true,
            "--json" => json = true,
            "--no-color" => no_color = true,
            flag if flag.starts_with('-') => {
                if file.is_some() && !shorthand {
                    script_args.push(a.clone());
                } else {
                    return Err(CliArgError {
                        command: "run".to_owned(),
                        message: format!("Unknown option '{flag}' for `kodra run`"),
                        hint: Some("Use `--` to pass flags to the script itself.".to_owned()),
                        json: want_json,
                    });
                }
            }
            pos => {
                if file.is_none() {
                    file = Some(pos.to_owned());
                } else {
                    script_args.push(pos.to_owned());
                }
            }
        }
        i += 1;
    }

    let Some(file) = file else {
        return Err(CliArgError {
            command: "run".to_owned(),
            message: "Missing file path for `kodra run`".to_owned(),
            hint: Some("Example: `kodra run app.ts` or `kodra app.js`".to_owned()),
            json: want_json,
        });
    };

    Ok(Command::Run(RunOpts {
        file,
        force_ts,
        force_module,
        use_jit,
        show_time,
        show_stats,
        trace_jit,
        json,
        color: default_color(no_color, json),
        sandbox,
        script_args,
    }))
}

fn parse_eval(args: &[String]) -> Result<Command, CliArgError> {
    let want_json = args.iter().any(|a| a == "--json");
    let mut force_ts = false;
    let mut force_module = false;
    let mut use_jit = true;
    let mut show_time = false;
    let mut show_stats = false;
    let mut trace_jit = false;
    let mut json = false;
    let mut no_color = false;
    let mut sandbox = SandboxCliOpts::default();
    let mut from_stdin = false;
    let mut stdin_filename: Option<String> = None;
    let mut code: Option<String> = None;
    let mut after_dd = false;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if !after_dd {
            if a == "--" {
                after_dd = true;
                i += 1;
                continue;
            }
            if try_parse_sandbox_flag("eval", args, &mut i, want_json, &mut sandbox)? {
                continue;
            }
            match a {
                "--help" | "-h" => {
                    return Ok(Command::Help {
                        topic: Some("eval".to_owned()),
                        json: want_json,
                    });
                }
                "--ts" => {
                    force_ts = true;
                    i += 1;
                    continue;
                }
                "--module" | "--esm" => {
                    force_module = true;
                    i += 1;
                    continue;
                }
                "--jit" => {
                    use_jit = true;
                    i += 1;
                    continue;
                }
                "--no-jit" => {
                    use_jit = false;
                    i += 1;
                    continue;
                }
                "--time" => {
                    show_time = true;
                    i += 1;
                    continue;
                }
                "--stats" => {
                    show_stats = true;
                    i += 1;
                    continue;
                }
                "--trace-jit" => {
                    trace_jit = true;
                    i += 1;
                    continue;
                }
                "--json" => {
                    json = true;
                    i += 1;
                    continue;
                }
                "--no-color" => {
                    no_color = true;
                    i += 1;
                    continue;
                }
                "--stdin" => {
                    from_stdin = true;
                    i += 1;
                    continue;
                }
                "--stdin-filename" => {
                    i += 1;
                    let Some(name) = args.get(i) else {
                        return Err(CliArgError {
                            command: "eval".to_owned(),
                            message: "Missing value for `--stdin-filename`".to_owned(),
                            hint: None,
                            json: want_json,
                        });
                    };
                    stdin_filename = Some(name.clone());
                    i += 1;
                    continue;
                }
                "-" => {
                    from_stdin = true;
                    i += 1;
                    continue;
                }
                flag if flag.starts_with('-') => {
                    return Err(CliArgError {
                        command: "eval".to_owned(),
                        message: format!("Unknown option '{flag}' for `kodra eval`"),
                        hint: Some("Use `--` before code starting with `-`.".to_owned()),
                        json: want_json,
                    });
                }
                _ => {}
            }
        }
        if code.is_none() {
            code = Some(a.to_owned());
        } else {
            return Err(CliArgError {
                command: "eval".to_owned(),
                message: format!("Unexpected extra argument '{a}' for `kodra eval`"),
                hint: None,
                json: want_json,
            });
        }
        i += 1;
    }

    if code.is_none() && !from_stdin {
        // If stdin is piped (not a TTY), automatically read stdin!
        if !std::io::stdin().is_terminal() {
            from_stdin = true;
        } else {
            return Err(CliArgError {
                command: "eval".to_owned(),
                message: "Missing code argument for `kodra eval`".to_owned(),
                hint: Some("Pass inline code (`kodra eval \"1+1\"`) or `-` to read from stdin.".to_owned()),
                json: want_json,
            });
        }
    }

    Ok(Command::Eval(EvalOpts {
        code,
        from_stdin,
        stdin_filename,
        force_ts,
        force_module,
        use_jit,
        show_time,
        show_stats,
        trace_jit,
        json,
        color: default_color(no_color, json),
        sandbox,
    }))
}

fn parse_check(args: &[String]) -> Result<Command, CliArgError> {
    let want_json = args.iter().any(|a| a == "--json");
    let mut paths = Vec::new();
    let mut from_stdin = false;
    let mut stdin_filename = None;
    let mut force_ts = false;
    let mut force_module = false;
    let mut jobs = default_jobs();
    let mut max_errors = 200usize;
    let mut quiet = false;
    let mut json = false;
    let mut no_color = false;
    let mut after_dd = false;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if !after_dd {
            match a {
                "--" => {
                    after_dd = true;
                    i += 1;
                    continue;
                }
                "--help" | "-h" => {
                    return Ok(Command::Help {
                        topic: Some("check".to_owned()),
                        json: want_json,
                    });
                }
                "--ts" => {
                    force_ts = true;
                    i += 1;
                    continue;
                }
                "--module" | "--esm" => {
                    force_module = true;
                    i += 1;
                    continue;
                }
                "--stdin" | "-" => {
                    from_stdin = true;
                    i += 1;
                    continue;
                }
                "--stdin-filename" => {
                    i += 1;
                    let Some(v) = args.get(i) else {
                        return Err(CliArgError {
                            command: "check".to_owned(),
                            message: "Missing value for `--stdin-filename`".to_owned(),
                            hint: None,
                            json: want_json,
                        });
                    };
                    stdin_filename = Some(v.clone());
                    from_stdin = true;
                    i += 1;
                    continue;
                }
                "--jobs" | "-j" => {
                    i += 1;
                    let Some(v) = args.get(i) else {
                        return Err(CliArgError {
                            command: "check".to_owned(),
                            message: "Missing value for `--jobs`".to_owned(),
                            hint: None,
                            json: want_json,
                        });
                    };
                    jobs = v.parse::<usize>().ok().filter(|&n| n >= 1).ok_or_else(|| {
                        CliArgError {
                            command: "check".to_owned(),
                            message: format!("Invalid `--jobs` value '{v}'"),
                            hint: Some("Provide a positive integer >= 1.".to_owned()),
                            json: want_json,
                        }
                    })?;
                    i += 1;
                    continue;
                }
                "--max-errors" => {
                    i += 1;
                    let Some(v) = args.get(i) else {
                        return Err(CliArgError {
                            command: "check".to_owned(),
                            message: "Missing value for `--max-errors`".to_owned(),
                            hint: None,
                            json: want_json,
                        });
                    };
                    max_errors = v.parse::<usize>().map_err(|_| CliArgError {
                        command: "check".to_owned(),
                        message: format!("Invalid `--max-errors` value '{v}'"),
                        hint: None,
                        json: want_json,
                    })?;
                    i += 1;
                    continue;
                }
                "--quiet" | "-q" => {
                    quiet = true;
                    i += 1;
                    continue;
                }
                "--json" => {
                    json = true;
                    i += 1;
                    continue;
                }
                "--no-color" => {
                    no_color = true;
                    i += 1;
                    continue;
                }
                flag if flag.starts_with('-') => {
                    return Err(CliArgError {
                        command: "check".to_owned(),
                        message: format!("Unknown option '{flag}' for `kodra check`"),
                        hint: None,
                        json: want_json,
                    });
                }
                _ => {}
            }
        }
        paths.push(a.to_owned());
        i += 1;
    }

    if paths.is_empty() && !from_stdin {
        paths.push(".".to_owned());
    }

    Ok(Command::Check(CheckOpts {
        paths,
        from_stdin,
        stdin_filename,
        force_ts,
        force_module,
        jobs,
        max_errors,
        quiet,
        json,
        color: default_color(no_color, json),
    }))
}

fn parse_test(args: &[String]) -> Result<Command, CliArgError> {
    let want_json = args.iter().any(|a| a == "--json");
    let mut paths = Vec::new();
    let mut filter = None;
    let mut timeout_ms = 5_000u64;
    let mut bail = false;
    let mut jobs = default_jobs();
    let mut list_only = false;
    let mut fail_on_empty = false;
    let mut use_jit = true;
    let mut json = false;
    let mut no_color = false;
    let mut after_dd = false;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if !after_dd {
            match a {
                "--" => {
                    after_dd = true;
                    i += 1;
                    continue;
                }
                "--help" | "-h" => {
                    return Ok(Command::Help {
                        topic: Some("test".to_owned()),
                        json: want_json,
                    });
                }
                "--filter" | "-f" => {
                    i += 1;
                    let Some(v) = args.get(i) else {
                        return Err(CliArgError {
                            command: "test".to_owned(),
                            message: "Missing value for `--filter`".to_owned(),
                            hint: None,
                            json: want_json,
                        });
                    };
                    filter = Some(v.clone());
                    i += 1;
                    continue;
                }
                "--timeout" | "--timeout-ms" => {
                    i += 1;
                    let Some(v) = args.get(i) else {
                        return Err(CliArgError {
                            command: "test".to_owned(),
                            message: "Missing value for `--timeout`".to_owned(),
                            hint: None,
                            json: want_json,
                        });
                    };
                    timeout_ms = v.parse::<u64>().ok().filter(|&n| n >= 10).ok_or_else(|| {
                        CliArgError {
                            command: "test".to_owned(),
                            message: format!("Invalid `--timeout` value '{v}' (expected ms >= 10)"),
                            hint: None,
                            json: want_json,
                        }
                    })?;
                    i += 1;
                    continue;
                }
                "--jobs" | "-j" => {
                    i += 1;
                    let Some(v) = args.get(i) else {
                        return Err(CliArgError {
                            command: "test".to_owned(),
                            message: "Missing value for `--jobs`".to_owned(),
                            hint: None,
                            json: want_json,
                        });
                    };
                    jobs = v.parse::<usize>().ok().filter(|&n| n >= 1).ok_or_else(|| {
                        CliArgError {
                            command: "test".to_owned(),
                            message: format!("Invalid `--jobs` value '{v}'"),
                            hint: None,
                            json: want_json,
                        }
                    })?;
                    i += 1;
                    continue;
                }
                "--bail" => {
                    bail = true;
                    i += 1;
                    continue;
                }
                "--list" => {
                    list_only = true;
                    i += 1;
                    continue;
                }
                "--fail-on-empty" => {
                    fail_on_empty = true;
                    i += 1;
                    continue;
                }
                "--jit" => {
                    use_jit = true;
                    i += 1;
                    continue;
                }
                "--no-jit" => {
                    use_jit = false;
                    i += 1;
                    continue;
                }
                "--json" => {
                    json = true;
                    i += 1;
                    continue;
                }
                "--no-color" => {
                    no_color = true;
                    i += 1;
                    continue;
                }
                flag if flag.starts_with('-') => {
                    return Err(CliArgError {
                        command: "test".to_owned(),
                        message: format!("Unknown option '{flag}' for `kodra test`"),
                        hint: None,
                        json: want_json,
                    });
                }
                _ => {}
            }
        }
        paths.push(a.to_owned());
        i += 1;
    }

    if paths.is_empty() {
        paths.push(".".to_owned());
    }

    Ok(Command::Test(TestOpts {
        paths,
        filter,
        timeout_ms,
        bail,
        jobs,
        list_only,
        fail_on_empty,
        use_jit,
        json,
        color: default_color(no_color, json),
    }))
}

fn parse_test_worker(args: &[String]) -> Result<Command, CliArgError> {
    let mut file = None;
    let mut filter = None;
    let mut list_only = false;
    let mut use_jit = true;
    let mut bail = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--filter" => {
                i += 1;
                filter = args.get(i).cloned();
            }
            "--list" => list_only = true,
            "--no-jit" => use_jit = false,
            "--bail" => bail = true,
            other => {
                if file.is_none() {
                    file = Some(other.to_owned());
                }
            }
        }
        i += 1;
    }
    let Some(file) = file else {
        return Err(CliArgError {
            command: "__test-worker".to_owned(),
            message: "Missing test file for internal worker".to_owned(),
            hint: None,
            json: true,
        });
    };
    Ok(Command::TestWorker(TestWorkerOpts {
        file,
        filter,
        list_only,
        use_jit,
        bail,
    }))
}

fn parse_wasm(args: &[String]) -> Result<Command, CliArgError> {
    let want_json = args.iter().any(|a| a == "--json");
    let Some(sub) = args.first().map(|s| s.as_str()) else {
        return Ok(Command::Help {
            topic: Some("wasm".to_owned()),
            json: want_json,
        });
    };
    if matches!(sub, "--help" | "-h") {
        return Ok(Command::Help {
            topic: Some("wasm".to_owned()),
            json: want_json,
        });
    }
    if sub != "build" {
        return Err(CliArgError {
            command: "wasm".to_owned(),
            message: format!("Unknown `kodra wasm` subcommand '{sub}'"),
            hint: Some("Usage: `kodra wasm build <file.js|ts> [-o out.wasm] [--mode standalone|dynamic]`".to_owned()),
            json: want_json,
        });
    }

    let mut file: Option<String> = None;
    let mut output: Option<PathBuf> = None;
    let mut mode = WasmMode::Standalone;
    let mut force_ts = false;
    let mut require_exports = Vec::new();
    let mut strict = false;
    let mut json = false;
    let mut no_color = false;

    let mut i = 1;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "--help" | "-h" => {
                return Ok(Command::Help {
                    topic: Some("wasm".to_owned()),
                    json: want_json,
                });
            }
            "-o" | "--out" | "--output" => {
                i += 1;
                let Some(v) = args.get(i) else {
                    return Err(CliArgError {
                        command: "wasm build".to_owned(),
                        message: "Missing output path after `-o`".to_owned(),
                        hint: None,
                        json: want_json,
                    });
                };
                output = Some(PathBuf::from(v));
            }
            "--mode" => {
                i += 1;
                let Some(v) = args.get(i).map(|s| s.as_str()) else {
                    return Err(CliArgError {
                        command: "wasm build".to_owned(),
                        message: "Missing value for `--mode` (standalone | dynamic)".to_owned(),
                        hint: None,
                        json: want_json,
                    });
                };
                mode = match v {
                    "standalone" => WasmMode::Standalone,
                    "dynamic" | "dynamic-host" => WasmMode::Dynamic,
                    _ => {
                        return Err(CliArgError {
                            command: "wasm build".to_owned(),
                            message: format!("Invalid `--mode` '{v}'"),
                            hint: Some("Use `--mode standalone` or `--mode dynamic`.".to_owned()),
                            json: want_json,
                        });
                    }
                };
            }
            "--ts" => force_ts = true,
            "--require-export" => {
                i += 1;
                let Some(v) = args.get(i) else {
                    return Err(CliArgError {
                        command: "wasm build".to_owned(),
                        message: "Missing function name for `--require-export`".to_owned(),
                        hint: None,
                        json: want_json,
                    });
                };
                require_exports.push(v.clone());
            }
            "--strict" => strict = true,
            "--json" => json = true,
            "--no-color" => no_color = true,
            flag if flag.starts_with('-') => {
                return Err(CliArgError {
                    command: "wasm build".to_owned(),
                    message: format!("Unknown option '{flag}' for `kodra wasm build`"),
                    hint: None,
                    json: want_json,
                });
            }
            pos => {
                if file.is_none() {
                    file = Some(pos.to_owned());
                } else {
                    return Err(CliArgError {
                        command: "wasm build".to_owned(),
                        message: format!("Unexpected extra argument '{pos}'"),
                        hint: None,
                        json: want_json,
                    });
                }
            }
        }
        i += 1;
    }

    let Some(file) = file else {
        return Err(CliArgError {
            command: "wasm build".to_owned(),
            message: "Missing input file for `kodra wasm build`".to_owned(),
            hint: Some("Example: `kodra wasm build fib.ts -o fib.wasm`".to_owned()),
            json: want_json,
        });
    };

    Ok(Command::WasmBuild(WasmBuildOpts {
        file,
        output,
        mode,
        force_ts,
        require_exports,
        strict,
        json,
        color: default_color(no_color, json),
    }))
}

fn parse_repl(args: &[String]) -> Result<Command, CliArgError> {
    let want_json = args.iter().any(|a| a == "--json");
    let mut force_ts = false;
    let mut use_jit = true;
    let mut no_color = false;

    for a in args {
        match a.as_str() {
            "--help" | "-h" => {
                return Ok(Command::Help {
                    topic: Some("repl".to_owned()),
                    json: want_json,
                });
            }
            "--ts" => force_ts = true,
            "--jit" => use_jit = true,
            "--no-jit" => use_jit = false,
            "--no-color" => no_color = true,
            other => {
                return Err(CliArgError {
                    command: "repl".to_owned(),
                    message: format!("Unknown option '{other}' for `kodra repl`"),
                    hint: None,
                    json: want_json,
                });
            }
        }
    }

    Ok(Command::Repl(ReplOpts {
        force_ts,
        use_jit,
        color: default_color(no_color, false),
    }))
}

fn parse_disasm(args: &[String]) -> Result<Command, CliArgError> {
    let want_json = args.iter().any(|a| a == "--json");
    let mut file = None;
    let mut force_ts = false;
    let mut force_module = false;
    let mut no_color = false;

    for a in args {
        match a.as_str() {
            "--help" | "-h" => {
                return Ok(Command::Help {
                    topic: Some("disasm".to_owned()),
                    json: want_json,
                });
            }
            "--ts" => force_ts = true,
            "--module" | "--esm" => force_module = true,
            "--no-color" => no_color = true,
            flag if flag.starts_with('-') => {
                return Err(CliArgError {
                    command: "disasm".to_owned(),
                    message: format!("Unknown option '{flag}' for `kodra disasm`"),
                    hint: None,
                    json: want_json,
                });
            }
            pos => {
                if file.is_none() {
                    file = Some(pos.to_owned());
                }
            }
        }
    }

    let Some(file) = file else {
        return Err(CliArgError {
            command: "disasm".to_owned(),
            message: "Missing file path for `kodra disasm`".to_owned(),
            hint: None,
            json: want_json,
        });
    };

    Ok(Command::Disasm(DisasmOpts {
        file,
        force_ts,
        force_module,
        color: default_color(no_color, false),
    }))
}

fn parse_explain(args: &[String]) -> Result<Command, CliArgError> {
    let want_json = args.iter().any(|a| a == "--json");
    let mut code = None;
    let mut json = false;
    let mut no_color = false;

    for a in args {
        match a.as_str() {
            "--help" | "-h" => {
                return Ok(Command::Help {
                    topic: Some("explain".to_owned()),
                    json: want_json,
                });
            }
            "--json" => json = true,
            "--no-color" => no_color = true,
            flag if flag.starts_with('-') => {
                return Err(CliArgError {
                    command: "explain".to_owned(),
                    message: format!("Unknown option '{flag}' for `kodra explain`"),
                    hint: None,
                    json: want_json,
                });
            }
            pos => {
                if code.is_none() {
                    code = Some(pos.to_owned());
                }
            }
        }
    }

    let Some(code) = code else {
        return Err(CliArgError {
            command: "explain".to_owned(),
            message: "Missing diagnostic code for `kodra explain`".to_owned(),
            hint: Some("Example: `kodra explain KODRA_E3001`".to_owned()),
            json: want_json,
        });
    };

    Ok(Command::Explain {
        code,
        json,
        color: default_color(no_color, json),
    })
}

fn parse_profile(args: &[String]) -> Result<Command, CliArgError> {
    let want_json = args.iter().any(|a| a == "--json");
    let mut file: Option<String> = None;
    let mut top: usize = 15;
    let mut force_ts = false;
    let mut force_module = false;
    let mut use_jit = true;
    let mut json = false;
    let mut color_mode = ColorMode::Auto;
    let mut after_dd = false;

    let mut i = 0;
    while i < args.len() {
        let raw = args[i].as_str();
        if !after_dd {
            if raw == "--" {
                after_dd = true;
                i += 1;
                continue;
            }
            let (flag, inline_val) = match raw.split_once('=') {
                Some((k, v)) => (k, Some(v)),
                None => (raw, None),
            };
            match flag {
                "--help" | "-h" => {
                    return Ok(Command::Help {
                        topic: Some("profile".to_owned()),
                        json: want_json,
                    });
                }
                "--top" => {
                    let v = if let Some(v) = inline_val {
                        v.to_owned()
                    } else {
                        i += 1;
                        let Some(v) = args.get(i) else {
                            return Err(CliArgError {
                                command: "profile".to_owned(),
                                message: "Missing value for `--top`".to_owned(),
                                hint: Some("Provide a positive integer >= 1 (e.g. --top 10).".to_owned()),
                                json: want_json,
                            });
                        };
                        v.clone()
                    };
                    top = v.parse::<usize>().ok().filter(|&n| n >= 1).ok_or_else(|| {
                        CliArgError {
                            command: "profile".to_owned(),
                            message: format!("Invalid `--top` value '{v}'"),
                            hint: Some("Provide a positive integer >= 1 (e.g. --top 10).".to_owned()),
                            json: want_json,
                        }
                    })?;
                    i += 1;
                    continue;
                }
                "--color" => {
                    let v = if let Some(v) = inline_val {
                        v.to_owned()
                    } else {
                        i += 1;
                        let Some(v) = args.get(i) else {
                            return Err(CliArgError {
                                command: "profile".to_owned(),
                                message: "Missing value for `--color` (auto | always | never)".to_owned(),
                                hint: None,
                                json: want_json,
                            });
                        };
                        v.clone()
                    };
                    color_mode = match v.as_str() {
                        "auto" => ColorMode::Auto,
                        "always" => ColorMode::Always,
                        "never" => ColorMode::Never,
                        _ => {
                            return Err(CliArgError {
                                command: "profile".to_owned(),
                                message: format!("Invalid `--color` value '{v}'"),
                                hint: Some("Use `--color auto`, `--color always`, or `--color never`.".to_owned()),
                                json: want_json,
                            });
                        }
                    };
                    i += 1;
                    continue;
                }
                "--no-color" if inline_val.is_none() => {
                    color_mode = ColorMode::Never;
                    i += 1;
                    continue;
                }
                "--ts" if inline_val.is_none() => {
                    force_ts = true;
                    i += 1;
                    continue;
                }
                "--module" | "--esm" if inline_val.is_none() => {
                    force_module = true;
                    i += 1;
                    continue;
                }
                "--jit" if inline_val.is_none() => {
                    use_jit = true;
                    i += 1;
                    continue;
                }
                "--no-jit" if inline_val.is_none() => {
                    use_jit = false;
                    i += 1;
                    continue;
                }
                "--json" if inline_val.is_none() => {
                    json = true;
                    i += 1;
                    continue;
                }
                f if f.starts_with('-') => {
                    return Err(CliArgError {
                        command: "profile".to_owned(),
                        message: format!("Unknown option '{raw}' for `kodra profile`"),
                        hint: Some("Run `kodra profile --help` to see available options.".to_owned()),
                        json: want_json,
                    });
                }
                _ => {}
            }
        }
        if file.is_none() {
            file = Some(raw.to_owned());
        } else {
            return Err(CliArgError {
                command: "profile".to_owned(),
                message: format!("Unexpected extra argument '{raw}' for `kodra profile`"),
                hint: None,
                json: want_json,
            });
        }
        i += 1;
    }

    let Some(file) = file else {
        return Err(CliArgError {
            command: "profile".to_owned(),
            message: "Missing file path for `kodra profile`".to_owned(),
            hint: Some("Example: `kodra profile app.ts`".to_owned()),
            json: want_json,
        });
    };

    Ok(Command::Profile(ProfileOpts {
        file,
        top,
        force_ts,
        force_module,
        use_jit,
        json,
        color: resolve_color_mode(color_mode, json),
    }))
}

pub fn print_version(json: bool) {
    if json {
        let mut w = JsonWriter::new();
        w.begin_obj();
        w.key_u32("schema_version", SCHEMA_VERSION);
        w.key_str("command", "version");
        w.key_bool("ok", true);
        w.key_str("version", KODRA_VERSION);
        w.key_str("engine", "amage-kodra");
        w.key_arr("features", |w| {
            for feat in [
                "typescript",
                "typed-ts",
                "deegen-baseline",
                "kodra-apex",
                "kodra-turbo",
                "cranelift-jit",
                "resharp-simd",
                "wasm-aot",
                "esm",
                "profiler",
                "test-runner",
                "repl",
                "diagnostics-v1",
            ] {
                w.str_val(feat);
            }
        });
        w.end_obj();
        println!("{}", w.finish());
    } else {
        println!(
            "kodra {KODRA_VERSION} (amage-kodra · 4-Tier Turbo Zero-Cranelift · RE# SIMD · Typed TS · Wasm AOT)"
        );
    }
}

pub fn print_help(topic: Option<&str>, json: bool) {
    if json {
        let mut w = JsonWriter::new();
        w.begin_obj();
        w.key_u32("schema_version", SCHEMA_VERSION);
        w.key_str("command", "help");
        w.key_bool("ok", true);
        w.key_str("version", KODRA_VERSION);
        w.key_opt_str("topic", topic);
        w.key_arr("commands", |w| {
            for (name, summary) in [
                ("run", "Execute a JavaScript or TypeScript file (.js, .mjs, .ts, .mts)"),
                ("eval", "Evaluate inline JS/TS code or stdin (`-`)"),
                ("profile", "Profile execution phases, JIT tiers, inline caches, and hot functions"),
                ("check", "Validate syntax, modules, and bytecode compilation without executing"),
                ("test", "Run isolated parallel JS/TS test suites with expect/assert"),
                ("wasm build", "Compile JS/TS functions AOT to WebAssembly (.wasm)"),
                ("repl", "Start an interactive multi-line JS/TS REPL"),
                ("disasm", "Disassemble bytecode with source locations"),
                ("explain", "Show detailed explanation and fix guidance for a KODRA_E* code"),
            ] {
                w.begin_obj();
                w.key_str("name", name);
                w.key_str("summary", summary);
                w.end_obj();
            }
        });
        w.end_obj();
        println!("{}", w.finish());
        return;
    }

    match topic {
        Some("profile") => println!(
            "kodra profile — Profile execution phases, JIT tiers, inline caches & hot functions\n\n\
             USAGE:\n  \
             kodra profile [OPTIONS] <file.js|mjs|ts|mts>\n\n\
             OPTIONS:\n  \
             --top <N>                    Show top N hot functions (default: 15)\n  \
             --ts                         Strip/lower TypeScript regardless of extension\n  \
             --module, --esm              Force ES module mode (automatic for .mjs/.mts)\n  \
             --no-jit                     Run in interpreter-only mode\n  \
             --json                       Emit strict single-JSON profile report on stdout\n  \
             --color auto|always|never    Control ANSI colors (default: auto; respects NO_COLOR)\n  \
             --no-color                   Alias for `--color never`"
        ),
        Some("run") => println!(
            "kodra run — Execute a JavaScript or TypeScript file\n\n\
             USAGE:\n  \
             kodra run [OPTIONS] <file.js|mjs|ts|mts> [-- script-args...]\n  \
             kodra [OPTIONS] <file.js|mjs|ts|mts>\n\n\
             OPTIONS:\n  \
             --ts                     Strip/lower TypeScript regardless of extension\n  \
             --module, --esm          Force ES module mode (automatic for .mjs/.mts)\n  \
             --no-jit                 Run in interpreter-only mode\n  \
             --sandbox                Enable production Convex-default sandbox limits\n  \
             --timeout-ms <N>         CPU execution timeout in milliseconds (KODRA_E8001)\n  \
             --max-fuel <N>           Deterministic fuel tick budget (KODRA_E8002)\n  \
             --max-heap-mb <N>        Hard isolate heap limit in MiB (KODRA_E8003)\n  \
             --no-eval                Disallow eval() and Function constructors\n  \
             --seed <N>               Deterministic PRNG seed for Math.random() / crypto\n  \
             --fixed-now-ms <N>       Fixed epoch timestamp (ms) for Date.now() / new Date()\n  \
             --time                   Print elapsed execution time to stderr\n  \
             --stats                  Print VM, GC, and JIT statistics\n  \
             --trace-jit              Trace JIT compilation and deopt events\n  \
             --json                   Emit strict single-JSON agent output on stdout\n  \
             --no-color               Disable ANSI colors"
        ),
        Some("eval") => println!(
            "kodra eval — Evaluate inline code or stdin\n\n\
             USAGE:\n  \
             kodra eval [OPTIONS] <code | ->\n  \
             kodra -e [OPTIONS] <code>\n\n\
             OPTIONS:\n  \
             --ts                     Enable native TypeScript stripping\n  \
             --module, --esm          Evaluate as an ES module\n  \
             --stdin, -               Read code from stdin\n  \
             --stdin-filename <path>  Virtual filename for diagnostics & relative imports\n  \
             --no-jit                 Disable Cranelift JIT\n  \
             --sandbox                Enable production Convex-default sandbox limits\n  \
             --timeout-ms <N>         CPU execution timeout in milliseconds (KODRA_E8001)\n  \
             --max-fuel <N>           Deterministic fuel tick budget (KODRA_E8002)\n  \
             --max-heap-mb <N>        Hard isolate heap limit in MiB (KODRA_E8003)\n  \
             --no-eval                Disallow eval() and Function constructors\n  \
             --seed <N>               Deterministic PRNG seed for Math.random() / crypto\n  \
             --fixed-now-ms <N>       Fixed epoch timestamp (ms) for Date.now() / new Date()\n  \
             --time                   Print elapsed time\n  \
             --stats                  Print VM/GC/JIT stats\n  \
             --trace-jit              Trace JIT compilation events\n  \
             --json                   Emit strict single-JSON output\n  \
             --no-color               Disable ANSI colors"
        ),
        Some("check") => println!(
            "kodra check — Fast syntax, module-graph & bytecode check (no execution)\n\n\
             USAGE:\n  \
             kodra check [OPTIONS] [files/dirs...]\n\n\
             OPTIONS:\n  \
             --ts                     Force TypeScript mode\n  \
             --module, --esm          Force ES module mode\n  \
             --stdin, -               Check source from stdin\n  \
             --stdin-filename <path>  Virtual path for stdin (e.g. src/app.ts)\n  \
             --jobs, -j <N>           Parallel worker threads (default: CPU count)\n  \
             --max-errors <N>         Stop collecting after N diagnostics (default: 200)\n  \
             --quiet, -q              Suppress OK summary on stdout\n  \
             --json                   Emit strict JSON check report\n  \
             --no-color               Disable ANSI colors"
        ),
        Some("test") => println!(
            "kodra test — Parallel isolated JS/TS test runner\n\n\
             USAGE:\n  \
             kodra test [OPTIONS] [paths...]\n\n\
             OPTIONS:\n  \
             --filter, -f <substr>    Run only tests whose full name contains <substr>\n  \
             --timeout <ms>           Per-file timeout in milliseconds (default: 5000)\n  \
             --jobs, -j <N>           Parallel worker processes (default: CPU count)\n  \
             --bail                   Stop starting new files after first failure\n  \
             --list                   Discover and list tests without running them\n  \
             --fail-on-empty          Exit 1 if zero tests match\n  \
             --no-jit                 Disable JIT inside test workers\n  \
             --json                   Emit strict JSON test report\n  \
             --no-color               Disable ANSI colors"
        ),
        Some("wasm") => println!(
            "kodra wasm build — Compile JS/TS AOT to WebAssembly (.wasm)\n\n\
             USAGE:\n  \
             kodra wasm build [OPTIONS] <file.js|ts>\n\n\
             OPTIONS:\n  \
             -o, --out <path>           Output .wasm path (default: <stem>.wasm)\n  \
             --mode standalone|dynamic  Standalone zero-import or DynamicHost ABI (default: standalone)\n  \
             --ts                       Force TypeScript stripping\n  \
             --require-export <name>    Fail if function <name> is not exported (repeatable)\n  \
             --strict                   Fail if any named function is excluded from Wasm AOT\n  \
             --json                     Emit strict JSON build report\n  \
             --no-color                 Disable ANSI colors"
        ),
        Some("repl") => println!(
            "kodra repl — Interactive JavaScript / TypeScript REPL\n\n\
             USAGE:\n  \
             kodra repl [--ts] [--no-jit] [--no-color]\n\n\
             REPL COMMANDS:\n  \
             .help           Show REPL commands\n  \
             .stats          Show live VM, GC, and JIT statistics\n  \
             .disasm <expr>  Disassemble expression bytecode\n  \
             .type <expr>    Inspect runtime value type, class, and shape\n  \
             .ts             Toggle TypeScript mode\n  \
             .reset          Reset VM and JIT state\n  \
             .exit           Exit REPL"
        ),
        Some("disasm") => println!(
            "kodra disasm — Disassemble bytecode with source locations\n\n\
             USAGE:\n  \
             kodra disasm [--ts] [--module|--esm] [--no-color] <file.js|mjs|ts|mts>"
        ),
        Some("explain") => println!(
            "kodra explain — Explain a KODRA diagnostic error code\n\n\
             USAGE:\n  \
             kodra explain [--json] [--no-color] <KODRA_E*>"
        ),
        _ => println!(
            "kodra {KODRA_VERSION} — AMAGE JavaScript & TypeScript Engine\n\n\
             USAGE:\n  \
             kodra <file.js|mjs|ts|mts> [options]\n  \
             kodra <command> [options]\n\n\
             COMMANDS:\n  \
             run         Execute a JS or TS file (.js, .mjs, .ts, .mts)\n  \
             eval, -e    Evaluate inline code or stdin (`-`)\n  \
             profile     Profile execution phases, JIT tiers, ICs, and hot functions\n  \
             check       Fast syntax, module & bytecode validation (no execution)\n  \
             test        Parallel isolated test runner with expect/assert\n  \
             wasm build  Compile JS/TS AOT to WebAssembly (.wasm)\n  \
             repl        Interactive multi-line JS/TS REPL\n  \
             disasm      Disassemble register bytecode with source lines\n  \
             explain     Explain a diagnostic code (e.g. KODRA_E3001)\n\n\
             GLOBAL OPTIONS:\n  \
             --json      Strict single-JSON machine output (ideal for coding agents)\n  \
             --no-color  Disable ANSI colors (also respects NO_COLOR)\n  \
             --version   Show version (supports --json)\n  \
             --help      Show help (use `kodra <cmd> --help` for details)"
        ),
    }
}

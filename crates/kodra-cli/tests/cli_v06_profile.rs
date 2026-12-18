use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn kodra_bin() -> &'static str {
    env!("CARGO_BIN_EXE_kodra")
}

fn make_tmp_dir(tag: &str) -> PathBuf {
    let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "kodra_cli_v06_{tag}_{}_{}",
        std::process::id(),
        n
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn run_kodra(args: &[&str]) -> Output {
    Command::new(kodra_bin())
        .args(args)
        .output()
        .expect("failed to execute kodra")
}

fn stdout_str(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn stderr_str(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

// ==================== Strict Zero-Dependency RFC 8259 JSON Parser ====================

#[derive(Debug, Clone)]
enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    fn get(&self, key: &str) -> Option<&Json> {
        if let Json::Obj(entries) = self {
            entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
        } else {
            None
        }
    }

    fn as_str(&self) -> Option<&str> {
        if let Json::Str(s) = self {
            Some(s.as_str())
        } else {
            None
        }
    }

    fn as_bool(&self) -> Option<bool> {
        if let Json::Bool(b) = self {
            Some(*b)
        } else {
            None
        }
    }

    fn as_f64(&self) -> Option<f64> {
        if let Json::Num(n) = self {
            Some(*n)
        } else {
            None
        }
    }

    fn as_u64(&self) -> Option<u64> {
        self.as_f64().filter(|n| *n >= 0.0).map(|n| n as u64)
    }

    fn as_arr(&self) -> Option<&[Json]> {
        if let Json::Arr(a) = self {
            Some(a.as_slice())
        } else {
            None
        }
    }
}

fn parse_json(input: &str) -> Result<Json, String> {
    struct P<'a> {
        b: &'a [u8],
        i: usize,
    }
    impl<'a> P<'a> {
        fn ws(&mut self) {
            while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\n' | b'\r')
            {
                self.i += 1;
            }
        }
        fn peek(&self) -> Option<u8> {
            self.b.get(self.i).copied()
        }
        fn val(&mut self) -> Result<Json, String> {
            self.ws();
            match self.peek().ok_or("unexpected EOF")? {
                b'"' => Ok(Json::Str(self.str()?)),
                b'{' => self.obj(),
                b'[' => self.arr(),
                b't' if self.b.get(self.i..self.i + 4) == Some(b"true") => {
                    self.i += 4;
                    Ok(Json::Bool(true))
                }
                b'f' if self.b.get(self.i..self.i + 5) == Some(b"false") => {
                    self.i += 5;
                    Ok(Json::Bool(false))
                }
                b'n' if self.b.get(self.i..self.i + 4) == Some(b"null") => {
                    self.i += 4;
                    Ok(Json::Null)
                }
                b'-' | b'0'..=b'9' => self.num(),
                c => Err(format!("unexpected byte '{}' at {}", c as char, self.i)),
            }
        }
        fn str(&mut self) -> Result<String, String> {
            self.i += 1;
            let mut s = String::new();
            while self.i < self.b.len() {
                let c = self.b[self.i];
                if c == b'"' {
                    self.i += 1;
                    return Ok(s);
                }
                if c == b'\\' {
                    self.i += 1;
                    let e = *self.b.get(self.i).ok_or("unterminated escape")?;
                    self.i += 1;
                    match e {
                        b'"' => s.push('"'),
                        b'\\' => s.push('\\'),
                        b'/' => s.push('/'),
                        b'b' => s.push('\x08'),
                        b'f' => s.push('\x0C'),
                        b'n' => s.push('\n'),
                        b'r' => s.push('\r'),
                        b't' => s.push('\t'),
                        b'u' => {
                            let hex = std::str::from_utf8(
                                self.b.get(self.i..self.i + 4).ok_or("bad \\u")?,
                            )
                            .map_err(|_| "bad utf8")?;
                            self.i += 4;
                            let code = u32::from_str_radix(hex, 16).map_err(|_| "bad hex")?;
                            s.push(char::from_u32(code).unwrap_or('\u{FFFD}'));
                        }
                        _ => return Err("unknown escape".into()),
                    }
                } else if c.is_ascii() {
                    s.push(c as char);
                    self.i += 1;
                } else {
                    let rest = std::str::from_utf8(&self.b[self.i..]).map_err(|_| "bad utf8")?;
                    let ch = rest.chars().next().ok_or("eof")?;
                    s.push(ch);
                    self.i += ch.len_utf8();
                }
            }
            Err("unterminated string".into())
        }
        fn num(&mut self) -> Result<Json, String> {
            let start = self.i;
            if self.peek() == Some(b'-') {
                self.i += 1;
            }
            while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                self.i += 1;
            }
            if self.peek() == Some(b'.') {
                self.i += 1;
                while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                    self.i += 1;
                }
            }
            if matches!(self.peek(), Some(b'e' | b'E')) {
                self.i += 1;
                if matches!(self.peek(), Some(b'+' | b'-')) {
                    self.i += 1;
                }
                while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                    self.i += 1;
                }
            }
            let slice = std::str::from_utf8(&self.b[start..self.i]).map_err(|_| "bad num")?;
            let n = slice.parse::<f64>().map_err(|_| format!("bad num '{slice}'"))?;
            Ok(Json::Num(n))
        }
        fn arr(&mut self) -> Result<Json, String> {
            self.i += 1;
            let mut v = Vec::new();
            self.ws();
            if self.peek() == Some(b']') {
                self.i += 1;
                return Ok(Json::Arr(v));
            }
            loop {
                v.push(self.val()?);
                self.ws();
                match self.peek() {
                    Some(b',') => self.i += 1,
                    Some(b']') => {
                        self.i += 1;
                        return Ok(Json::Arr(v));
                    }
                    _ => return Err(format!("expected ',' or ']' at {}", self.i)),
                }
            }
        }
        fn obj(&mut self) -> Result<Json, String> {
            self.i += 1;
            let mut v = Vec::new();
            self.ws();
            if self.peek() == Some(b'}') {
                self.i += 1;
                return Ok(Json::Obj(v));
            }
            loop {
                self.ws();
                if self.peek() != Some(b'"') {
                    return Err(format!("expected key at {}", self.i));
                }
                let k = self.str()?;
                self.ws();
                if self.peek() != Some(b':') {
                    return Err(format!("expected ':' at {}", self.i));
                }
                self.i += 1;
                let val = self.val()?;
                v.push((k, val));
                self.ws();
                match self.peek() {
                    Some(b',') => self.i += 1,
                    Some(b'}') => {
                        self.i += 1;
                        return Ok(Json::Obj(v));
                    }
                    _ => return Err(format!("expected ',' or '}}' at {}", self.i)),
                }
            }
        }
    }

    let mut p = P {
        b: input.as_bytes(),
        i: 0,
    };
    let v = p.val()?;
    p.ws();
    if p.i != p.b.len() {
        return Err(format!("trailing bytes at {}", p.i));
    }
    Ok(v)
}

// ==================== Tests ====================

#[test]
fn version_reports_060_and_help_documents_profile() {
    let ver = run_kodra(&["--version"]);
    assert_eq!(ver.status.code(), Some(0));
    let vs = stdout_str(&ver);
    assert!(
        vs.contains(
            "kodra 0.6.0 (amage-kodra · Deegen Baseline + Cranelift Tier-2 · RE# SIMD · Typed TS · Wasm AOT)"
        ),
        "unexpected --version output:\n{vs}"
    );

    let ver_json = run_kodra(&["--version", "--json"]);
    assert_eq!(ver_json.status.code(), Some(0));
    let parsed = parse_json(&stdout_str(&ver_json)).expect("valid --version --json");
    assert_eq!(parsed.get("schema_version").and_then(Json::as_u64), Some(1));
    assert_eq!(parsed.get("version").and_then(Json::as_str), Some("0.6.0"));
    assert_eq!(parsed.get("ok").and_then(Json::as_bool), Some(true));

    let help = run_kodra(&["--help"]);
    assert_eq!(help.status.code(), Some(0));
    assert!(stdout_str(&help).contains("profile"));

    let phelp = run_kodra(&["profile", "--help"]);
    assert_eq!(phelp.status.code(), Some(0));
    let phs = stdout_str(&phelp);
    assert!(phs.contains("--top"));
    assert!(phs.contains("--color"));
    assert!(phs.contains("--no-jit"));

    let help_json = run_kodra(&["--help", "--json"]);
    assert_eq!(help_json.status.code(), Some(0));
    let hj = parse_json(&stdout_str(&help_json)).expect("valid --help --json");
    let cmds = hj.get("commands").and_then(Json::as_arr).unwrap();
    assert!(cmds
        .iter()
        .any(|c| c.get("name").and_then(Json::as_str) == Some("profile")));
}

#[test]
fn profile_human_output_on_hot_js_script_with_megamorphic_insight() {
    let dir = make_tmp_dir("human_js");
    let file = dir.join("hot_workload.js");
    fs::write(
        &file,
        r#"
function hotSum(n) {
    let acc = 0;
    for (let i = 0; i < n; i++) {
        acc += (i * 3) ^ (i >> 1);
    }
    return acc;
}

function readMegamorphic(o) {
    return o.val + 1;
}

const shapes = [
    { val: 1, a: 1 },
    { val: 2, b: 1 },
    { val: 3, c: 1 },
    { val: 4, d: 1 },
    { val: 5, e: 1 },
    { val: 6, f: 1 },
];

let total = 0;
for (let r = 0; r < 200; r++) {
    total += hotSum(200);
    total += readMegamorphic(shapes[r % shapes.length]);
}
if (total === 0) throw new Error("unreachable");
"#,
    )
    .unwrap();

    // Plain output (`--color never`)
    let out = run_kodra(&["profile", "--color", "never", file.to_str().unwrap()]);
    assert_eq!(out.status.code(), Some(0), "stderr: {}", stderr_str(&out));
    let s = stdout_str(&out);
    assert!(!s.contains("\x1b["), "expected no ANSI codes with --color never:\n{s}");
    assert!(
        s.contains("kodra 0.6.0 · profile ·"),
        "expected profile header:\n{s}"
    );
    assert!(s.contains("Phases"), "expected Phases bar:\n{s}");
    assert!(s.contains("ts-strip 0.00 ms"), "expected 0.00 ms ts-strip for JS:\n{s}");
    assert!(s.contains("JIT") && s.contains("base=") && s.contains("opt=") && s.contains("promo="), "expected JIT summary:\n{s}");
    assert!(s.contains("GC/Mem") && s.contains("runs=") && s.contains("shapes="), "expected GC/Mem summary:\n{s}");
    assert!(
        s.contains("Function") && s.contains("Location") && s.contains("Calls") && s.contains("Tier") && s.contains("PropICs") && s.contains("TypedTS"),
        "expected hot function table columns:\n{s}"
    );
    assert!(s.contains("hotSum"), "expected hotSum in hot table:\n{s}");
    assert!(
        s.contains("Tier-2 Opt") || s.contains("Baseline") || s.contains("Interp"),
        "expected tier label in table:\n{s}"
    );
    assert!(
        s.contains("readMegamorphic") && s.contains("mega)"),
        "expected megamorphic IC badge for readMegamorphic:\n{s}"
    );
    assert!(
        s.contains("Insights") && s.contains("megamorphic property IC"),
        "expected actionable megamorphic IC insight:\n{s}"
    );

    // Forced color (`--color always`)
    let colored = run_kodra(&["profile", "--color=always", file.to_str().unwrap()]);
    assert_eq!(colored.status.code(), Some(0));
    assert!(
        stdout_str(&colored).contains("\x1b["),
        "expected ANSI escapes with --color=always"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn profile_json_on_benchmark_20_typescript_real_service() {
    let bench = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/20_typescript_real_service.ts");
    assert!(bench.exists(), "missing benchmark file at {}", bench.display());

    let out = run_kodra(&["profile", "--json", bench.to_str().unwrap()]);
    assert_eq!(out.status.code(), Some(0), "stderr: {}", stderr_str(&out));
    let raw = stdout_str(&out);
    let json = parse_json(&raw)
        .unwrap_or_else(|e| panic!("invalid JSON from `kodra profile --json`: {e}\nraw:\n{raw}"));

    assert_eq!(json.get("schema_version").and_then(Json::as_u64), Some(1));
    assert_eq!(json.get("command").and_then(Json::as_str), Some("profile"));
    assert_eq!(json.get("ok").and_then(Json::as_bool), Some(true));
    assert_eq!(json.get("exit_code").and_then(Json::as_u64), Some(0));

    let hints_count = json
        .get("ts_hints_extracted")
        .and_then(Json::as_u64)
        .expect("ts_hints_extracted");
    assert!(
        hints_count >= 5,
        "expected ts_hints_extracted >= 5 on benchmark 20, got {hints_count}"
    );

    // Verify all phase timings are present and non-negative
    let phases = json.get("phases").expect("phases object");
    for key in [
        "read_ms",
        "ts_strip_ms",
        "exec_ms",
        "jit_compile_ms",
        "gc_pause_ms",
        "total_ms",
    ] {
        let v = phases
            .get(key)
            .and_then(Json::as_f64)
            .unwrap_or_else(|| panic!("missing phase key '{key}'"));
        assert!(v >= 0.0, "phase '{key}' must be non-negative, got {v}");
    }

    // Verify VM stats structure
    let stats = json.get("stats").expect("stats object");
    assert!(stats.get("jit").is_some());
    assert!(stats.get("gc").is_some());
    assert!(stats.get("runtime").is_some());

    // Verify hot_chunks contains `summarize` and `computeFee`
    let chunks = json
        .get("hot_chunks")
        .and_then(Json::as_arr)
        .expect("hot_chunks array");
    assert!(!chunks.is_empty(), "expected non-empty hot_chunks");
    let names: Vec<&str> = chunks
        .iter()
        .filter_map(|c| c.get("name").and_then(Json::as_str))
        .collect();
    assert!(
        names.contains(&"summarize"),
        "expected 'summarize' in hot_chunks: {names:?}"
    );
    assert!(
        names.contains(&"computeFee"),
        "expected 'computeFee' in hot_chunks: {names:?}"
    );

    // Verify insights mentions extracted TypeScript TypeHints
    let insights = json
        .get("insights")
        .and_then(Json::as_arr)
        .expect("insights array");
    assert!(
        insights
            .iter()
            .any(|ins| ins.get("kind").and_then(Json::as_str) == Some("ts_type_hints")),
        "expected ts_type_hints insight in: {insights:?}"
    );
}

#[test]
fn profile_no_jit_top_limit_and_ts_module_imports() {
    let dir = make_tmp_dir("no_jit_and_top");
    let lib = dir.join("helpers.ts");
    fs::write(
        &lib,
        r#"
export function f1(x: number): number { return x + 1; }
export function f2(x: number): number { return x + 2; }
export function f3(x: number): number { return x + 3; }
export function f4(x: number): number { return x + 4; }
export function f5(x: number): number { return x + 5; }
"#,
    )
    .unwrap();
    let entry = dir.join("entry.ts");
    fs::write(
        &entry,
        r#"
import { f1, f2, f3, f4, f5 } from "./helpers.js";
function driver(n: number): number {
    let s: number = 0;
    for (let i: number = 0; i < n; i++) {
        s += f1(i) + f2(i) + f3(i) + f4(i) + f5(i);
    }
    return s;
}
driver(120);
"#,
    )
    .unwrap();

    // `--no-jit --json`
    let no_jit = run_kodra(&["profile", "--no-jit", "--json", entry.to_str().unwrap()]);
    assert_eq!(no_jit.status.code(), Some(0), "stderr: {}", stderr_str(&no_jit));
    let nj = parse_json(&stdout_str(&no_jit)).expect("valid --no-jit --json");
    assert_eq!(nj.get("ok").and_then(Json::as_bool), Some(true));
    assert_eq!(nj.get("jit_enabled").and_then(Json::as_bool), Some(false));
    let compiled = nj
        .get("stats")
        .and_then(|s| s.get("jit"))
        .and_then(|j| j.get("compiled_chunks"))
        .and_then(Json::as_u64);
    assert_eq!(compiled, Some(0));
    let chunks = nj.get("hot_chunks").and_then(Json::as_arr).unwrap();
    assert!(!chunks.is_empty());
    for ch in chunks {
        assert_eq!(ch.get("tier").and_then(Json::as_str), Some("interp"));
        assert_eq!(ch.get("tier_label").and_then(Json::as_str), Some("Interp"));
    }

    // `--no-jit` human output
    let nj_human = run_kodra(&["profile", "--no-jit", "--color=never", entry.to_str().unwrap()]);
    assert_eq!(nj_human.status.code(), Some(0));
    let nhs = stdout_str(&nj_human);
    assert!(nhs.contains("disabled (--no-jit)"), "got:\n{nhs}");
    assert!(nhs.contains("Interp"), "got:\n{nhs}");

    // `--top 3 --json`
    let top3 = run_kodra(&["profile", "--top", "3", "--json", entry.to_str().unwrap()]);
    assert_eq!(top3.status.code(), Some(0), "stderr: {}", stderr_str(&top3));
    let t3 = parse_json(&stdout_str(&top3)).expect("valid --top 3 --json");
    assert_eq!(t3.get("top").and_then(Json::as_u64), Some(3));
    let t3_chunks = t3.get("hot_chunks").and_then(Json::as_arr).unwrap();
    assert_eq!(t3_chunks.len(), 3, "expected exactly 3 hot chunks with --top 3");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn profile_missing_file_and_error_handling() {
    let missing = "/tmp/kodra_definitely_missing_profile_target_99999.js";

    // Human missing-file error
    let hout = run_kodra(&["profile", "--color", "never", missing]);
    assert_ne!(hout.status.code(), Some(0));
    let herr = stderr_str(&hout);
    assert!(herr.contains("KODRA_E7002"), "expected E7002 in:\n{herr}");
    assert!(herr.contains("Cannot read"), "expected Cannot read in:\n{herr}");

    // JSON missing-file error
    let jout = run_kodra(&["profile", "--json", missing]);
    assert_ne!(jout.status.code(), Some(0));
    let js = stdout_str(&jout);
    let parsed = parse_json(&js).unwrap_or_else(|e| panic!("invalid error JSON: {e}\n{js}"));
    assert_eq!(parsed.get("schema_version").and_then(Json::as_u64), Some(1));
    assert_eq!(parsed.get("command").and_then(Json::as_str), Some("profile"));
    assert_eq!(parsed.get("ok").and_then(Json::as_bool), Some(false));
    let diags = parsed.get("diagnostics").and_then(Json::as_arr).unwrap();
    assert_eq!(diags.len(), 1);
    assert_eq!(
        diags[0].get("code").and_then(Json::as_str),
        Some("KODRA_E7002")
    );

    // Invalid `--top 0` with `--json`
    let bad_top = run_kodra(&["profile", "--top", "0", "--json", missing]);
    assert_eq!(bad_top.status.code(), Some(2));
    let bt = parse_json(&stdout_str(&bad_top)).expect("valid CLI error JSON");
    assert_eq!(bt.get("ok").and_then(Json::as_bool), Some(false));

    // Invalid `--color` with `--json`
    let bad_col = run_kodra(&["profile", "--color", "rainbow", "--json", missing]);
    assert_eq!(bad_col.status.code(), Some(2));
    let bc = parse_json(&stdout_str(&bad_col)).expect("valid CLI error JSON");
    assert_eq!(bc.get("ok").and_then(Json::as_bool), Some(false));

    // Runtime exception inside profiled script
    let dir = make_tmp_dir("runtime_err");
    let boom = dir.join("boom.ts");
    fs::write(&boom, "function fail(x: number): never { throw new Error('boom-' + x); }\nfail(7);\n").unwrap();
    let rout = run_kodra(&["profile", "--json", boom.to_str().unwrap()]);
    assert_eq!(rout.status.code(), Some(1));
    let rj = parse_json(&stdout_str(&rout)).expect("valid runtime error JSON");
    assert_eq!(rj.get("ok").and_then(Json::as_bool), Some(false));
    assert_eq!(rj.get("command").and_then(Json::as_str), Some("profile"));
    let rdiags = rj.get("diagnostics").and_then(Json::as_arr).unwrap();
    assert!(!rdiags.is_empty());
    assert!(stdout_str(&rout).contains("boom-7"));

    let _ = fs::remove_dir_all(&dir);
}

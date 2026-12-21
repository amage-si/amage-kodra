use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn kodra_bin() -> &'static str {
    env!("CARGO_BIN_EXE_kodra")
}

fn make_tmp_dir(tag: &str) -> PathBuf {
    let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "kodra_cli_v04_{tag}_{}_{}",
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

fn run_kodra_stdin(args: &[&str], stdin_data: &str) -> Output {
    let mut child = Command::new(kodra_bin())
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to spawn kodra");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(stdin_data.as_bytes())
        .unwrap();
    child.wait_with_output().unwrap()
}

fn stdout_str(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn stderr_str(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

#[test]
fn version_help_explain_and_strict_json_cli_errors() {
    let ver = run_kodra(&["--version", "--json"]);
    assert_eq!(ver.status.code(), Some(0));
    let s = stdout_str(&ver);
    assert!(s.contains("\"schema_version\":1"));
    assert!(s.contains("\"version\":\"0.11.0\""));
    assert!(s.contains("\"typescript\""));

    let help = run_kodra(&["--help", "--json"]);
    assert_eq!(help.status.code(), Some(0));
    assert!(stdout_str(&help).contains("\"wasm build\""));

    let exp = run_kodra(&["explain", "KODRA_E2002", "--json"]);
    assert_eq!(exp.status.code(), Some(0));
    assert!(stdout_str(&exp).contains("\"Unsupported TypeScript construct\""));

    // Invalid CLI flag with --json MUST emit valid JSON on stdout and exit 2!
    let bad = run_kodra(&["run", "--bogus-flag", "--json"]);
    assert_eq!(bad.status.code(), Some(2));
    let bs = stdout_str(&bad);
    assert!(bs.trim().starts_with('{') && bs.trim().ends_with('}'));
    assert!(bs.contains("\"ok\":false"));
    assert!(bs.contains("\"exit_code\":2"));

    // Unhandled rejected top-level promise MUST exit non-zero, while handled one exits 0!
    let unrej = run_kodra(&["eval", "Promise.reject(new Error('boom'))", "--json"]);
    assert_eq!(unrej.status.code(), Some(1), "got: {}", stdout_str(&unrej));
    assert!(stdout_str(&unrej).contains("UnhandledPromiseRejection"));
    let hrej = run_kodra(&["eval", "const p = Promise.reject('ok'); p.catch(() => {}); p"]);
    assert_eq!(hrej.status.code(), Some(0), "stderr: {}", stderr_str(&hrej));
}

#[test]
fn run_multifile_typescript_esm_and_json_stats() {
    let dir = make_tmp_dir("run_ts_esm");
    fs::write(
        dir.join("math.ts"),
        r#"
export interface Pair { a: number; b: number }
export enum Op { Add = 1, Mul = 2 }
export function calc(p: Pair, op: Op): number {
    return op === Op.Add ? p.a + p.b : p.a * p.b;
}
"#,
    )
    .unwrap();
    fs::write(
        dir.join("util.ts"),
        r#"
export class Box<T> {
    constructor(public readonly value: T) {}
}
"#,
    )
    .unwrap();
    let entry = dir.join("app.ts");
    // Imports `.js` resolving to `.ts` AND extensionless `./util`!
    fs::write(
        &entry,
        r#"
import type { Pair } from "./math.js";
import { calc, Op } from "./math.js";
import { Box } from "./util";

const p: Pair = { a: 6, b: 7 };
const b = new Box<number>(calc(p, Op.Mul));
console.log("answer=" + b.value);
"#,
    )
    .unwrap();

    // Shorthand `kodra app.ts`
    let out = run_kodra(&[entry.to_str().unwrap()]);
    assert_eq!(out.status.code(), Some(0), "stderr: {}", stderr_str(&out));
    assert_eq!(stdout_str(&out).trim(), "answer=42");

    // `kodra run app.ts --json --stats`
    let jout = run_kodra(&["run", entry.to_str().unwrap(), "--json", "--stats"]);
    assert_eq!(jout.status.code(), Some(0));
    let js = stdout_str(&jout);
    assert!(js.contains("\"ok\":true"));
    assert!(js.contains("\"stdout\":\"answer=42\""));
    assert!(js.contains("\"modules_loaded\":3"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn eval_ts_stdin_and_discriminated_bigint_json() {
    let out = run_kodra(&[
        "eval",
        "--ts",
        "--json",
        "const a: bigint = 100n; const b: bigint = 23n; a + b",
    ]);
    assert_eq!(out.status.code(), Some(0));
    let s = stdout_str(&out);
    assert!(s.contains("\"ok\":true"));
    assert!(s.contains("\"type\":\"bigint\""));
    assert!(s.contains("\"display\":\"123n\""));

    // Read TS from stdin with `--stdin-filename`
    let sout = run_kodra_stdin(
        &["eval", "-", "--stdin-filename", "snippet.ts", "--json"],
        "const x: number = 21; x * 2",
    );
    assert_eq!(sout.status.code(), Some(0));
    let ss = stdout_str(&sout);
    assert!(ss.contains("\"type\":\"number\""));
    // `--` terminates option parsing so code starting with `-` works in `eval`
    let dd = run_kodra(&["eval", "--json", "--", "-10 + 52"]);
    assert_eq!(dd.status.code(), Some(0));
    assert!(stdout_str(&dd).contains("\"value\":42"));
}

#[test]
fn check_directory_modules_and_stdin_filename() {
    let dir = make_tmp_dir("check_dir");
    fs::write(dir.join("ok.ts"), "export const x: number = 1;\n").unwrap();
    fs::write(
        dir.join("main.ts"),
        "import { x } from './ok.js';\nconsole.log(x);\n",
    )
    .unwrap();

    let ok = run_kodra(&["check", dir.to_str().unwrap(), "--json"]);
    assert_eq!(ok.status.code(), Some(0), "out: {}", stdout_str(&ok));
    let oks = stdout_str(&ok);
    assert!(oks.contains("\"ok\":true"));
    assert!(oks.contains("\"files_checked\":2"));
    assert!(oks.contains("\"type_checking\":false"));

    // Add a broken import -> check MUST catch it!
    fs::write(
        dir.join("broken.ts"),
        "import { nope } from './does_not_exist.ts';\nconsole.log(nope);\n",
    )
    .unwrap();
    let bad = run_kodra(&["check", dir.to_str().unwrap(), "--json"]);
    assert_eq!(bad.status.code(), Some(1));
    let bads = stdout_str(&bad);
    assert!(bads.contains("\"ok\":false"));
    assert!(bads.contains("\"KODRA_E4001\""));

    // Check stdin with unsupported TS construct
    let stdin_bad = run_kodra_stdin(
        &["check", "--stdin", "--stdin-filename", "bad.ts", "--json"],
        "const x = <number>y;",
    );
    assert_eq!(stdin_bad.status.code(), Some(1));
    assert!(stdout_str(&stdin_bad).contains("\"KODRA_E2002\""));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn wasm_build_standalone_dynamic_and_strict_policy() {
    let dir = make_tmp_dir("wasm_build");
    let ts_file = dir.join("calc.ts");
    let out_wasm = dir.join("calc.wasm");
    fs::write(
        &ts_file,
        r#"
function fib(n: number): number {
    if (n < 2) return n;
    return fib(n - 1) + fib(n - 2);
}
function makeObj(x: number): { x: number } {
    return { x };
}
"#,
    )
    .unwrap();

    // Standalone: fib exported, makeObj excluded with reason!
    let standalone = run_kodra(&[
        "wasm",
        "build",
        ts_file.to_str().unwrap(),
        "-o",
        out_wasm.to_str().unwrap(),
        "--mode",
        "standalone",
        "--json",
    ]);
    assert_eq!(
        standalone.status.code(),
        Some(0),
        "out: {}",
        stdout_str(&standalone)
    );
    let ss = stdout_str(&standalone);
    assert!(ss.contains("\"ok\":true"));
    assert!(ss.contains("\"name\":\"fib\""));
    assert!(ss.contains("\"function\":\"makeObj\""));
    assert!(out_wasm.exists());
    assert!(fs::metadata(&out_wasm).unwrap().len() > 20);

    // `--strict` MUST fail because `makeObj` was excluded in standalone mode!
    let strict_fail = run_kodra(&[
        "wasm",
        "build",
        ts_file.to_str().unwrap(),
        "--mode",
        "standalone",
        "--strict",
        "--json",
    ]);
    assert_eq!(strict_fail.status.code(), Some(1));
    assert!(stdout_str(&strict_fail).contains("\"WasmStrictError\""));

    // Dynamic mode exports BOTH `fib` and `makeObj`!
    let dyn_out = dir.join("calc_dyn.wasm");
    let dynamic = run_kodra(&[
        "wasm",
        "build",
        ts_file.to_str().unwrap(),
        "-o",
        dyn_out.to_str().unwrap(),
        "--mode",
        "dynamic",
        "--require-export",
        "makeObj",
        "--json",
    ]);
    assert_eq!(
        dynamic.status.code(),
        Some(0),
        "out: {}",
        stdout_str(&dynamic)
    );
    let ds = stdout_str(&dynamic);
    assert!(ds.contains("\"ok\":true"));
    assert!(ds.contains("\"name\":\"makeObj\""));
    assert!(ds.contains("\"imports\":["));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_runner_parallel_ts_async_hooks_and_hard_timeout() {
    let dir = make_tmp_dir("test_runner");
    fs::write(
        dir.join("helper.ts"),
        "export function mul(a: number, b: number): number { return a * b; }\n",
    )
    .unwrap();
    fs::write(
        dir.join("math.test.ts"),
        r#"
import { mul } from "./helper.js";

describe("Math Suite", () => {
    let base: number = 0;
    beforeEach(() => { base = 10; });

    test("sync arithmetic and expect matchers", () => {
        expect(mul(6, 7)).toBe(42);
        expect({ a: 1, b: [2, 3], m: new Map([["k", 9]]) }).toEqual({ a: 1, b: [2, 3], m: new Map([["k", 9]]) });
        expect(() => { throw new TypeError("bad input"); }).toThrow("bad input");
        expect([1, 2, 3]).toContain(2);
        expect(base).toBe(10);
        assert.strictEqual(1 + 1, 2);
    });

    it("async promise resolves cleanly", async () => {
        const val: number = await Promise.resolve(base * 3);
        expect(val).toBe(30);
    });

    test.skip("skipped test", () => {
        expect(1).toBe(2);
    });
});
"#,
    )
    .unwrap();

    // Run passing suite in JSON mode
    let ok = run_kodra(&["test", dir.to_str().unwrap(), "--json"]);
    assert_eq!(ok.status.code(), Some(0), "out: {}", stdout_str(&ok));
    let oks = stdout_str(&ok);
    assert!(oks.contains("\"ok\":true"));
    assert!(oks.contains("\"passed\":2"));
    assert!(oks.contains("\"skipped\":1"));
    assert!(oks.contains("\"failed\":0"));

    // `--list` discovers without running
    let listed = run_kodra(&["test", dir.to_str().unwrap(), "--list", "--json"]);
    assert_eq!(listed.status.code(), Some(0));
    assert!(stdout_str(&listed).contains("\"list_only\":true"));

    // `--filter` runs only matching test
    let flt = run_kodra(&["test", dir.to_str().unwrap(), "--filter", "async", "--json"]);
    assert_eq!(flt.status.code(), Some(0));
    assert!(stdout_str(&flt).contains("\"passed\":1"));

    // Returning an unsettled Promise MUST FAIL (no false green!)
    let bad_async = dir.join("dangling.test.ts");
    fs::write(
        &bad_async,
        r#"
test("unresolved returned promise fails", () => {
    return new Promise(() => {});
});
"#,
    )
    .unwrap();
    let d_out = run_kodra(&["test", bad_async.to_str().unwrap(), "--json"]);
    assert_eq!(d_out.status.code(), Some(1), "out: {}", stdout_str(&d_out));
    assert!(stdout_str(&d_out).contains("never settled"));

    // Deep equality edge cases: NaN, cycles, TypedArray, Date, RegExp, Object.create(null), sparse arrays
    let eq_file = dir.join("deep_eq.test.ts");
    fs::write(
        &eq_file,
        r#"
test("deep equality handles special values and cycles safely", () => {
    expect(NaN).toBe(NaN);
    expect(new Date(1000)).toEqual(new Date(1000));
    expect(/abc/gi).toEqual(/abc/gi);
    expect(new Uint8Array([1, 2, 3])).toEqual(new Uint8Array([1, 2, 3]));
    const a: any = Object.create(null); a.x = 1; a.self = a;
    const b: any = Object.create(null); b.x = 1; b.self = b;
    expect(a).toEqual(b);
    expect({ a: 1, b: undefined }).toEqual({ a: 1 });
    expect({ a: 1, b: undefined }).not.toStrictEqual({ a: 1 });
    class A { x = 1; }
    class B { x = 1; }
    expect(new A()).toEqual(new B());
    expect(new A()).not.toStrictEqual(new B());
    expect(0).not.toStrictEqual(-0);
    expect(0).toEqual(-0);
});
"#,
    )
    .unwrap();
    let eq_out = run_kodra(&["test", eq_file.to_str().unwrap(), "--json"]);
    assert_eq!(eq_out.status.code(), Some(0), "out: {}", stdout_str(&eq_out));
    assert!(stdout_str(&eq_out).contains("\"passed\":1"));

    // `--fail-on-empty` fails when filter matches nothing
    let empty = run_kodra(&[
        "test",
        eq_file.to_str().unwrap(),
        "--filter",
        "no_such_test_xyz",
        "--fail-on-empty",
        "--json",
    ]);
    assert_eq!(empty.status.code(), Some(1));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_runner_hard_timeout_kills_worker_and_marks_remaining_not_run() {
    let dir = make_tmp_dir("test_timeout");
    let hang = dir.join("hang.test.js");
    fs::write(
        &hang,
        r#"
test("infinite loop", () => {
    while (true) {}
});
test("should not be marked pass", () => {
    expect(true).toBe(true);
});
"#,
    )
    .unwrap();
    let t_out = run_kodra(&["test", hang.to_str().unwrap(), "--timeout", "250", "--json"]);
    assert_eq!(t_out.status.code(), Some(1));
    let ts = stdout_str(&t_out);
    assert!(ts.contains("\"timed_out\":1"), "got: {ts}");
    assert!(ts.contains("\"not_run\":1"), "got: {ts}");
    assert!(ts.contains("\"passed\":0"), "got: {ts}");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn repl_multiline_persistence_and_dot_commands() {
    let script = "\
let x: number = 10
function add(a: number, b: number): number {
    return a + b;
}
add(x, 32)
_ + 8
.type 42
.stats
.disasm 1 + 2
.reset
typeof x
.exit
";
    let out = run_kodra_stdin(&["repl", "--ts", "--no-color"], script);
    assert_eq!(out.status.code(), Some(0), "stderr: {}", stderr_str(&out));
    let s = stdout_str(&out);
    assert!(s.contains("42"), "expected 42 in:\n{s}");
    assert!(s.contains("50"), "expected _ + 8 == 50 in:\n{s}");
    assert!(s.contains("number (42)"), "expected .type output in:\n{s}");
    assert!(s.contains("[kodra stats]"), "expected .stats output in:\n{s}");
    assert!(s.contains("VM and JIT state reset"), "expected .reset in:\n{s}");
    assert!(s.contains("\"undefined\""), "expected x undefined after .reset in:\n{s}");
}

#[test]
fn disasm_supports_typescript_files() {
    let dir = make_tmp_dir("disasm_ts");
    let f = dir.join("sample.ts");
    fs::write(
        &f,
        "function sq(n: number): number { return n * n; }\nsq(9);\n",
    )
    .unwrap();
    let out = run_kodra(&["disasm", f.to_str().unwrap()]);
    assert_eq!(out.status.code(), Some(0), "stderr: {}", stderr_str(&out));
    let s = stdout_str(&out);
    assert!(s.contains("sq"));
    assert!(s.contains("sample.ts:1:"), "expected original .ts line annotation in disasm:\n{s}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn p1_p2_integrated_ts_stack_trace_original_snippets_and_suggestions() {
    let dir = make_tmp_dir("p1_p2_ts_diag");
    fs::write(
        dir.join("billing.ts"),
        "export interface Item { price: number }\n\
         export function calcTotal(items: Item[]): number {\n\
           const totalAmount: number = items.length;\n\
           return totalAmunt + 1;\n\
         }\n",
    )
    .unwrap();
    let entry = dir.join("entry.ts");
    fs::write(
        &entry,
        "import { calcTotal } from \"./billing.js\";\n\
         function runBilling(): number {\n\
           return calcTotal([{ price: 10 }]);\n\
         }\n\
         runBilling();\n",
    )
    .unwrap();

    // Human output must show ORIGINAL `.ts` line + exact line 4 + suggestion `totalAmount` + stack frames!
    let hout = run_kodra(&["run", "--no-color", entry.to_str().unwrap()]);
    assert_eq!(hout.status.code(), Some(1));
    let err = stderr_str(&hout);
    assert!(err.contains("KODRA_E3001"), "expected E3001 in:\n{err}");
    assert!(err.contains("totalAmount"), "expected Did-you-mean 'totalAmount' in:\n{err}");
    assert!(err.contains("billing.ts:4:"), "expected billing.ts:4 in:\n{err}");
    assert!(err.contains("runBilling"), "expected stack frame runBilling in:\n{err}");

    // JSON output must include structured `suggestions`, `frames`, and original `snippet`!
    let jout = run_kodra(&["run", "--json", entry.to_str().unwrap()]);
    assert_eq!(jout.status.code(), Some(1));
    let js = stdout_str(&jout);
    assert!(js.contains("\"code\":\"KODRA_E3001\""), "got: {js}");
    assert!(js.contains("\"replacement\":\"totalAmount\""), "got: {js}");
    assert!(js.contains("\"line\":4"), "got: {js}");
    assert!(js.contains("\"function\":\"runBilling\""), "got: {js}");

    // Lowered enum runtime error maps straight back to the exact line inside the original `.ts` enum!
    let enum_err = dir.join("enum_boom.ts");
    fs::write(
        &enum_err,
        "function boom(): number { throw new TypeError(\"enum-fail\"); }\n\
         enum Status {\n\
           Ok = 1,\n\
           Bad = boom(),\n\
         }\n",
    )
    .unwrap();
    let eout = run_kodra(&["run", "--json", enum_err.to_str().unwrap()]);
    assert_eq!(eout.status.code(), Some(1));
    let es = stdout_str(&eout);
    assert!(es.contains("enum-fail"), "got: {es}");
    assert!(es.contains("\"line\":4"), "expected enum member boom() on line 4 in:\n{es}");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn p1_p2_integrated_jit_trace_chronological_streams_and_module_export_check() {
    let dir = make_tmp_dir("p1_p2_obs");
    let hot = dir.join("hot.ts");
    fs::write(
        &hot,
        "function sumLoop(n: number): number {\n\
           let s: number = 0;\n\
           for (let i: number = 0; i < n; i++) s += i;\n\
           return s;\n\
         }\n\
         console.log(\"A\");\n\
         console.error(\"B\");\n\
         console.log(\"C=\" + (sumLoop(50) + sumLoop(50) + sumLoop(50)));\n",
    )
    .unwrap();

    let out = run_kodra(&["run", "--json", "--stats", "--trace-jit", hot.to_str().unwrap()]);
    assert_eq!(out.status.code(), Some(0), "stderr: {}", stderr_str(&out));
    let s = stdout_str(&out);
    assert!(s.contains("\"ok\":true"), "got: {s}");
    // Chronological stdout -> stderr -> stdout ordering preserved!
    assert!(
        s.contains("{\"stream\":\"stdout\",\"text\":\"A\"},{\"stream\":\"stderr\",\"text\":\"B\"},{\"stream\":\"stdout\",\"text\":\"C=3675\"}"),
        "expected chronological output events in:\n{s}"
    );
    assert!(s.contains("\"stderr\":\"B\""), "got: {s}");
    assert!(s.contains("\"jit_trace\":{"), "expected jit_trace in:\n{s}");
    assert!(s.contains("\"event\":\"compiled\""), "expected compiled event in:\n{s}");
    assert!(
        s.contains("\"tier\":\"spec_loop\"")
            || s.contains("\"tier\":\"pure_i32\"")
            || s.contains("\"tier\":\"boxed_opt\""),
        "expected compiled JIT tier in:\n{s}"
    );

    // `kodra check` catches missing named export (`KODRA_E4003`) WITHOUT executing user code!
    fs::write(
        dir.join("lib.ts"),
        "throw new Error(\"MUST NOT EXECUTE DURING CHECK\");\n\
         export function calculateTotal(): number { return 1; }\n",
    )
    .unwrap();
    let consumer = dir.join("consumer.ts");
    fs::write(
        &consumer,
        "import { calculate } from \"./lib.js\";\nconsole.log(calculate());\n",
    )
    .unwrap();
    let chk = run_kodra(&["check", consumer.to_str().unwrap(), "--json"]);
    assert_eq!(chk.status.code(), Some(1), "out: {}", stdout_str(&chk));
    let cs = stdout_str(&chk);
    assert!(cs.contains("\"code\":\"KODRA_E4003\""), "expected missing export E4003 in:\n{cs}");
    assert!(!cs.contains("MUST NOT EXECUTE"), "check must never execute code!");

    // Pending `await new Promise(() => {})` inside `kodra test` MUST fail via `fail_on_pending_await`!
    let pend_test = dir.join("pending_await.test.ts");
    fs::write(
        &pend_test,
        "test(\"pending await fails explicitly\", async () => {\n\
           await new Promise(() => {});\n\
         });\n",
    )
    .unwrap();
    let tout = run_kodra(&["test", pend_test.to_str().unwrap(), "--json"]);
    assert_eq!(tout.status.code(), Some(1), "out: {}", stdout_str(&tout));
    let ts = stdout_str(&tout);
    assert!(ts.contains("\"failed\":1"), "got: {ts}");
    assert!(ts.contains("\"passed\":0"), "got: {ts}");

    // TS syntax in a plain `.js` file produces `KODRA_E1004` hinting `--ts`!
    let js_with_ts = dir.join("oops.js");
    fs::write(&js_with_ts, "const count: number = 42;\n").unwrap();
    let jerr = run_kodra(&["run", "--json", js_with_ts.to_str().unwrap()]);
    assert_eq!(jerr.status.code(), Some(1));
    let jerrs = stdout_str(&jerr);
    assert!(jerrs.contains("\"code\":\"KODRA_E1004\""), "got: {jerrs}");
    assert!(jerrs.contains("--ts"), "got: {jerrs}");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn review_fixes_utf8_test_truncation_and_repl_const_ts_snippet() {
    let dir = make_tmp_dir("review_fixes");

    // 1. Multibyte UTF-8 output > 64 KiB where byte 65536 lands mid-codepoint MUST truncate cleanly without panic.
    let utf8_test = dir.join("utf8_trunc.test.ts");
    fs::write(
        &utf8_test,
        "test(\"single huge utf8 line mid-codepoint truncation\", () => {\n\
           const huge: string = \"a\" + \"😀\".repeat(17000);\n\
           console.log(huge);\n\
           expect(huge.length).toBeGreaterThan(10000);\n\
         });\n\
         test(\"multi-line combined stdout+stderr budget truncation\", () => {\n\
           const chunk: string = \"x\" + \"😀ação-\".repeat(200);\n\
           for (let i: number = 0; i < 45; i++) {\n\
             console.log(chunk);\n\
             console.error(chunk);\n\
           }\n\
           expect(chunk.length).toBeGreaterThan(100);\n\
         });\n",
    )
    .unwrap();
    let tout = run_kodra(&["test", utf8_test.to_str().unwrap(), "--json"]);
    assert_eq!(tout.status.code(), Some(0), "stderr: {}", stderr_str(&tout));
    let ts = stdout_str(&tout);
    assert!(ts.contains("\"passed\":2"), "got: {ts}");
    assert!(ts.contains("...[output truncated]"), "expected truncation notice in: {ts}");

    // 2. REPL `const x: number = missingVar;` preserves 1:1 byte offsets and shows original `.ts` snippet.
    let rout = run_kodra_stdin(
        &["repl", "--ts", "--no-color"],
        "const totalAmount: number = 10\nconst broken: number = totalAmunt + 1\n.exit\n",
    );
    assert_eq!(rout.status.code(), Some(0));
    let rerr = stderr_str(&rout);
    assert!(rerr.contains("KODRA_E3001"), "expected E3001 in:\n{rerr}");
    assert!(
        rerr.contains("const broken: number = totalAmunt + 1"),
        "expected original `.ts` `const` snippet in:\n{rerr}"
    );
    assert!(
        rerr.contains("totalAmount"),
        "expected Did-you-mean suggestion in:\n{rerr}"
    );

    let _ = fs::remove_dir_all(&dir);
}

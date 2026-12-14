use crate::runner::{Outcome, TestResult};
use rustc_hash::FxHashMap;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Default, Clone)]
pub struct SuiteStats {
    pub discovered: usize,
    pub skipped: usize,
    pub evaluated: usize,
    pub passed: usize,
    pub failed: usize,
    pub timed_out: usize,
    pub panicked: usize,
    pub crashed: usize,
    pub async_evaluated: usize,
    pub async_passed: usize,
}

impl SuiteStats {
    pub fn pass_rate(&self) -> f64 {
        if self.evaluated == 0 {
            0.0
        } else {
            (self.passed as f64 / self.evaluated as f64) * 100.0
        }
    }

    pub fn record(&mut self, r: &TestResult) {
        self.discovered += 1;
        match &r.outcome {
            Outcome::Skipped(_) => {
                self.skipped += 1;
            }
            Outcome::Passed => {
                self.evaluated += 1;
                self.passed += 1;
                if r.is_async {
                    self.async_evaluated += 1;
                    self.async_passed += 1;
                }
            }
            Outcome::Failed(_) => {
                self.evaluated += 1;
                self.failed += 1;
                if r.is_async {
                    self.async_evaluated += 1;
                }
            }
            Outcome::TimedOut => {
                self.evaluated += 1;
                self.timed_out += 1;
                if r.is_async {
                    self.async_evaluated += 1;
                }
            }
            Outcome::Panicked(_) => {
                self.evaluated += 1;
                self.panicked += 1;
                if r.is_async {
                    self.async_evaluated += 1;
                }
            }
            Outcome::Crashed(_) => {
                self.evaluated += 1;
                self.crashed += 1;
                if r.is_async {
                    self.async_evaluated += 1;
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct FailureCluster {
    pub reason: String,
    pub count: usize,
    pub examples: Vec<String>,
}

pub struct Report {
    pub overall: SuiteStats,
    pub skipped_by_reason: BTreeMap<String, usize>,
    pub per_suite: BTreeMap<String, SuiteStats>,
    pub top_failures: Vec<FailureCluster>,
    pub elapsed_secs: f64,
    pub use_jit: bool,
    pub timeout_ms: u64,
}

pub fn build_report(
    results: &[TestResult],
    top_n: usize,
    elapsed_secs: f64,
    use_jit: bool,
    timeout_ms: u64,
) -> Report {
    let mut overall = SuiteStats::default();
    let mut skipped_by_reason: BTreeMap<String, usize> = BTreeMap::new();
    let mut per_suite: BTreeMap<String, SuiteStats> = BTreeMap::new();
    let mut clusters: FxHashMap<String, (usize, Vec<String>)> = FxHashMap::default();

    for r in results {
        overall.record(r);
        per_suite.entry(r.suite.clone()).or_default().record(r);

        let key = match &r.outcome {
            Outcome::Passed => None,
            Outcome::Skipped(reason) => {
                *skipped_by_reason.entry(reason.clone()).or_insert(0) += 1;
                None
            }
            Outcome::Failed(msg) => Some(normalize_error(msg)),
            Outcome::Panicked(msg) => Some(normalize_error(msg)),
            Outcome::TimedOut => Some(format!("[timeout] Exceeded {timeout_ms}ms")),
            Outcome::Crashed(msg) => Some(format!("[crash] {msg}")),
        };

        if let Some(norm) = key {
            let entry = clusters.entry(norm).or_insert_with(|| (0, Vec::new()));
            entry.0 += 1;
            if entry.1.len() < 2 {
                entry.1.push(r.rel_path.clone());
            }
        }
    }

    let mut top_failures: Vec<FailureCluster> = clusters
        .into_iter()
        .map(|(reason, (count, examples))| FailureCluster {
            reason,
            count,
            examples,
        })
        .collect();
    top_failures.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.reason.cmp(&b.reason)));
    top_failures.truncate(top_n);

    Report {
        overall,
        skipped_by_reason,
        per_suite,
        top_failures,
        elapsed_secs,
        use_jit,
        timeout_ms,
    }
}

/// Normalize dynamic byte offsets, Atom IDs, literal payloads, and assertion value diffs
/// so related root causes cluster cleanly while preserving exact missing builtins/syntax/panics.
pub fn normalize_error(raw: &str) -> String {
    let mut s = strip_byte_spans(raw);
    s = normalize_token_payloads(&s);
    s = normalize_guillemets(&s);
    s = normalize_panic_indices(&s);
    if s.len() > 200 {
        let mut cut = 200;
        while !s.is_char_boundary(cut) {
            cut -= 1;
        }
        s.truncate(cut);
        s.push_str("...");
    }
    s
}

/// Replace ` at 123..456:` with `:`.
fn strip_byte_spans(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i..].starts_with(b" at ") {
            let mut j = i + 4;
            let d1_start = j;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j > d1_start && j + 2 <= bytes.len() && &bytes[j..j + 2] == b".." {
                j += 2;
                let d2_start = j;
                while j < bytes.len() && bytes[j].is_ascii_digit() {
                    j += 1;
                }
                if j > d2_start && j < bytes.len() && bytes[j] == b':' {
                    out.push(':');
                    i = j + 1;
                    continue;
                }
            }
        }
        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Replace `Ident(Atom(123))`, `Int(-42)`, `Float(3.14)`, `Str("...")`, `RegExp(...)`, `Template*(...)`
/// with their token variant names so parser syntax mismatches group cleanly.
fn normalize_token_payloads(input: &str) -> String {
    let mut s = input.to_owned();
    for prefix in [
        "Ident(",
        "Int(",
        "Float(",
        "Str(",
        "TemplateNoSub(",
        "TemplateHead(",
        "TemplateMid(",
        "TemplateTail(",
        "RegExp(",
    ] {
        let label = &prefix[..prefix.len() - 1];
        loop {
            let Some(pos) = s.find(prefix) else {
                break;
            };
            let rest = &s[pos + prefix.len()..];
            let mut depth = 1usize;
            let mut in_str = false;
            let mut escape = false;
            let mut end_rel = None;
            for (idx, ch) in rest.char_indices() {
                if in_str {
                    if escape {
                        escape = false;
                    } else if ch == '\\' {
                        escape = true;
                    } else if ch == '"' {
                        in_str = false;
                    }
                    continue;
                }
                match ch {
                    '"' => in_str = true,
                    '(' => depth += 1,
                    ')' => {
                        depth -= 1;
                        if depth == 0 {
                            end_rel = Some(idx);
                            break;
                        }
                    }
                    _ => {}
                }
            }
            if let Some(end) = end_rel {
                let end_abs = pos + prefix.len() + end + 1;
                s.replace_range(pos..end_abs, label);
            } else {
                break;
            }
        }
    }
    s
}

/// Normalize `«actual»` values inside Test262 `Expected SameValue(«...», «...»)` messages.
fn normalize_guillemets(input: &str) -> String {
    if !input.contains('«') {
        return input.to_owned();
    }
    // If it's a SameValue / NotSameValue assertion, strip dynamic values inside «...»
    // and collapse custom per-test prefixes before "Expected SameValue(" so all generic
    // SameValue failures don't explode into thousands of unique 1-count buckets.
    if let Some(ev_pos) = input.find("Expected SameValue(") {
        let prefix = if let Some(b_end) = input.find("Test262Error:") {
            &input[..b_end + "Test262Error:".len()]
        } else {
            &input[..ev_pos]
        };
        let suffix = &input[ev_pos..];
        let norm_suffix = replace_guillemet_spans(suffix);
        if prefix.ends_with("Test262Error:") {
            return format!("{prefix} {norm_suffix}");
        }
        return format!("{prefix}{norm_suffix}");
    }
    replace_guillemet_spans(input)
}

fn replace_guillemet_spans(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(start) = rest.find('«') {
        out.push_str(&rest[..start]);
        let after = &rest[start + '«'.len_utf8()..];
        if let Some(end) = after.find('»') {
            out.push_str("«...»");
            rest = &after[end + '»'.len_utf8()..];
        } else {
            out.push('«');
            rest = after;
        }
    }
    out.push_str(rest);
    out
}

/// Normalize `index out of bounds: the len is 123 but the index is 456` so identical panic sites cluster.
fn normalize_panic_indices(input: &str) -> String {
    if !input.starts_with("[panic") {
        return input.to_owned();
    }
    if let Some(pos) = input.find("index out of bounds: the len is ") {
        return format!("{}index out of bounds", &input[..pos]);
    }
    if let Some(pos) = input.find("byte index ") {
        if input[pos..].contains("is not a char boundary") {
            return format!("{}byte index <N> is not a char boundary", &input[..pos]);
        }
        if input[pos..].contains("is out of bounds") {
            return format!("{}byte index <N> is out of bounds", &input[..pos]);
        }
    }
    input.to_owned()
}

pub fn print_report(report: &Report) {
    let o = &report.overall;
    let mode = if report.use_jit { "JIT enabled" } else { "Interpreter only (--no-jit)" };
    let rate = if report.elapsed_secs > 0.0 {
        o.evaluated as f64 / report.elapsed_secs
    } else {
        0.0
    };

    println!("==========================================================================================");
    println!(" KODRA TC39 TEST262 REPORT ({mode}, timeout={}ms)", report.timeout_ms);
    println!("==========================================================================================");
    println!(
        " Discovered: {:>6} | Skipped: {:>5} | Evaluated: {:>6} | Elapsed: {:.2}s ({:.0} tests/s)",
        o.discovered, o.skipped, o.evaluated, report.elapsed_secs, rate
    );
    if !report.skipped_by_reason.is_empty() {
        let reasons: Vec<String> = report
            .skipped_by_reason
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        println!(" Skipped breakdown: {}", reasons.join(", "));
    }
    println!(
        " Passed:     {:>6} ({:>6.2}%) | Failed: {:>6} | TimedOut: {:>4} | Panicked: {:>4} | Crashed: {:>4}",
        o.passed,
        o.pass_rate(),
        o.failed,
        o.timed_out,
        o.panicked,
        o.crashed
    );
    if o.async_evaluated > 0 {
        let async_pct = (o.async_passed as f64 / o.async_evaluated as f64) * 100.0;
        println!(
            " Async ($DONE): {}/{} passed ({:.2}%)",
            o.async_passed, o.async_evaluated, async_pct
        );
    }

    println!();
    println!(
        "{:<24} {:>7} {:>6} {:>7} {:>7} {:>7} {:>5} {:>5} {:>5} {:>8}",
        "Suite", "Total", "Skip", "Eval", "Pass", "Fail", "Time", "Panic", "Crash", "Pass %"
    );
    println!("{}", "-".repeat(94));
    for (suite, st) in &report.per_suite {
        println!(
            "{:<24} {:>7} {:>6} {:>7} {:>7} {:>7} {:>5} {:>5} {:>5} {:>7.2}%",
            suite,
            st.discovered,
            st.skipped,
            st.evaluated,
            st.passed,
            st.failed,
            st.timed_out,
            st.panicked,
            st.crashed,
            st.pass_rate()
        );
    }
    println!("{}", "-".repeat(94));
    println!(
        "{:<24} {:>7} {:>6} {:>7} {:>7} {:>7} {:>5} {:>5} {:>5} {:>7.2}%",
        "TOTAL",
        o.discovered,
        o.skipped,
        o.evaluated,
        o.passed,
        o.failed,
        o.timed_out,
        o.panicked,
        o.crashed,
        o.pass_rate()
    );

    println!();
    println!("Top {} Failure Clusters:", report.top_failures.len());
    println!("{}", "-".repeat(94));
    for (idx, c) in report.top_failures.iter().enumerate() {
        println!("{:>2}. [{:>5}x] {}", idx + 1, c.count, c.reason);
        for ex in &c.examples {
            println!("       e.g. {ex}");
        }
    }
}

pub fn write_json_report(path: &Path, report: &Report, results: &[TestResult]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    let mut out = String::with_capacity(64 * 1024);
    out.push_str("{\n");
    out.push_str(&format!("  \"jit_enabled\": {},\n", report.use_jit));
    out.push_str(&format!("  \"timeout_ms\": {},\n", report.timeout_ms));
    out.push_str(&format!("  \"elapsed_secs\": {:.3},\n", report.elapsed_secs));

    // overall
    let o = &report.overall;
    out.push_str("  \"overall\": ");
    write_stats_json(&mut out, o);
    out.push_str(",\n");

    // skipped_by_reason
    out.push_str("  \"skipped_by_reason\": {");
    for (i, (k, v)) in report.skipped_by_reason.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(&format!("\"{}\": {}", json_escape(k), v));
    }
    out.push_str("},\n");

    // suites
    out.push_str("  \"suites\": {\n");
    for (i, (suite, st)) in report.per_suite.iter().enumerate() {
        if i > 0 {
            out.push_str(",\n");
        }
        out.push_str(&format!("    \"{}\": ", json_escape(suite)));
        write_stats_json(&mut out, st);
    }
    out.push_str("\n  },\n");

    // top_failures
    out.push_str("  \"top_failures\": [\n");
    for (i, c) in report.top_failures.iter().enumerate() {
        if i > 0 {
            out.push_str(",\n");
        }
        out.push_str("    {\"count\": ");
        out.push_str(&c.count.to_string());
        out.push_str(", \"reason\": \"");
        out.push_str(&json_escape(&c.reason));
        out.push_str("\", \"examples\": [");
        for (j, ex) in c.examples.iter().enumerate() {
            if j > 0 {
                out.push_str(", ");
            }
            out.push('"');
            out.push_str(&json_escape(ex));
            out.push('"');
        }
        out.push_str("]}");
    }
    out.push_str("\n  ],\n");

    // per-test status map for exact before/after diffs
    out.push_str("  \"tests\": {\n");
    for (i, r) in results.iter().enumerate() {
        if i > 0 {
            out.push_str(",\n");
        }
        let (status, err) = match &r.outcome {
            Outcome::Passed => ("pass", None),
            Outcome::Failed(m) => ("fail", Some(m.as_str())),
            Outcome::TimedOut => ("timeout", None),
            Outcome::Panicked(m) => ("panic", Some(m.as_str())),
            Outcome::Crashed(m) => ("crash", Some(m.as_str())),
            Outcome::Skipped(s) => ("skip", Some(s.as_str())),
        };
        out.push_str("    \"");
        out.push_str(&json_escape(&r.rel_path));
        out.push_str("\": {\"status\": \"");
        out.push_str(status);
        out.push('"');
        if let Some(e) = err {
            out.push_str(", \"detail\": \"");
            out.push_str(&json_escape(e));
            out.push('"');
        }
        out.push('}');
    }
    out.push_str("\n  }\n}\n");

    fs::write(path, out)
}

fn write_stats_json(out: &mut String, st: &SuiteStats) {
    out.push_str(&format!(
        "{{\"discovered\": {}, \"skipped\": {}, \"evaluated\": {}, \"passed\": {}, \"failed\": {}, \"timed_out\": {}, \"panicked\": {}, \"crashed\": {}, \"pass_rate\": {:.4}, \"async_evaluated\": {}, \"async_passed\": {}}}",
        st.discovered,
        st.skipped,
        st.evaluated,
        st.passed,
        st.failed,
        st.timed_out,
        st.panicked,
        st.crashed,
        st.pass_rate(),
        st.async_evaluated,
        st.async_passed,
    ));
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_parser_and_test262_errors() {
        assert_eq!(
            normalize_error("[parse] SyntaxError at 142..155: Expected Semi, got Ident(Atom(99))"),
            "[parse] SyntaxError: Expected Semi, got Ident"
        );
        assert_eq!(
            normalize_error("[runtime] Test262Error: x Expected SameValue(«1», «2») to be true"),
            "[runtime] Test262Error: Expected SameValue(«...», «...») to be true"
        );
        assert_eq!(
            normalize_error("[panic @ crates/kodra-vm/src/vm.rs:1500] index out of bounds: the len is 4 but the index is 9"),
            "[panic @ crates/kodra-vm/src/vm.rs:1500] index out of bounds"
        );
    }
}

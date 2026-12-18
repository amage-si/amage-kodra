//! Wave 4 Memory Fortress, Anti-DoS (RegExp / BigInt / JSON / TypedArray),
//! and Deterministic Anti-Crash Chaos Fuzz Suite for `kodra-vm`.

use kodra_diag::codes;
use kodra_vm::json::take_json_oom_exceeded;
use kodra_vm::regexp::{
    check_regexp_step_limit, set_active_regexp_step_limit, take_regexp_step_limit_exceeded,
};
use kodra_vm::{SandboxConfig, TerminationReason, Value, Vm};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::Instant;

/// Deterministic SplitMix64 PRNG so every fuzz case is 100% reproducible.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }

    #[inline]
    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.usize(items.len())]
    }
}

fn sandbox_vm(cfg: SandboxConfig) -> Vm {
    let mut vm = Vm::new();
    let rx_limit = cfg.max_regexp_steps.unwrap_or(0);
    vm.configure_sandbox(cfg);
    set_active_regexp_step_limit(rx_limit);
    let _ = take_regexp_step_limit_exceeded();
    let _ = take_json_oom_exceeded();
    vm
}

/// Assert that an OOM condition either already terminated execution (`KODRA_E8003`) or set
/// `heap.oom_triggered` such that `check_interrupt_or_budget(1)` yields `OutOfMemory` (`KODRA_E8003`).
/// Works both standalone on the Wave 4 base contract and after Onda4-1 merges `vm.rs` backedge checks.
fn assert_oom(vm: &mut Vm, eval_res: Result<Value, kodra_vm::RuntimeError>, label: &str) {
    if let Some(reason) = vm.termination_reason() {
        assert!(
            matches!(reason, TerminationReason::OutOfMemory { .. }),
            "[{label}] expected OutOfMemory termination, got {reason:?}"
        );
        assert_eq!(reason.code(), codes::E8003_OUT_OF_MEMORY);
        return;
    }

    // Reconcile dynamic collections (Map/Set) and trigger GC rescue if safe.
    let _ = vm.heap.sync_dynamic_collection_bytes();
    if vm.can_collect_garbage() {
        let _ = vm.collect_garbage();
    }

    let json_oom = take_json_oom_exceeded();
    assert!(
        vm.heap.oom_triggered || json_oom.is_some(),
        "[{label}] expected OOM trigger (allocated={}, limit={}, eval_res={eval_res:?})",
        vm.heap.allocated_bytes,
        vm.heap.max_heap_bytes
    );

    if vm.heap.oom_triggered && vm.termination_reason().is_none() {
        let _ = vm.check_interrupt_or_budget(1);
    }

    if let Some(reason) = vm.termination_reason() {
        assert!(
            matches!(reason, TerminationReason::OutOfMemory { .. }),
            "[{label}] expected OutOfMemory after interrupt check, got {reason:?}"
        );
        assert_eq!(reason.code(), codes::E8003_OUT_OF_MEMORY);
    } else if let Some((used, limit)) = json_oom {
        assert!(
            used > limit,
            "[{label}] JSON OOM latch recorded used={used} <= limit={limit}"
        );
    } else {
        panic!("[{label}] OOM flag set without TerminationReason::OutOfMemory");
    }
}

/// RAII guard resetting TLS RegExp step limit after each test so tests never interfere.
struct ResetRxLimitGuard;
impl Drop for ResetRxLimitGuard {
    fn drop(&mut self) {
        set_active_regexp_step_limit(0);
        let _ = take_regexp_step_limit_exceeded();
        let _ = take_json_oom_exceeded();
    }
}

// ============================================================================
// 1. MEMORY FORTRESS: PRE-CHECKS & HARD OOM LIMITS (4 MiB CAP)
// ============================================================================

#[test]
fn memory_fortress_huge_array_buffer_typed_array_sab_oom_precheck() {
    let _guard = ResetRxLimitGuard;
    let cases: &[(&str, &str)] = &[
        ("ArrayBuffer(1e9)", "new ArrayBuffer(1_000_000_000);"),
        ("Uint8Array(1e9)", "new Uint8Array(1_000_000_000);"),
        ("Float64Array(2e8)", "new Float64Array(200_000_000);"),
        (
            "SharedArrayBuffer(1e9)",
            "new SharedArrayBuffer(1_000_000_000);",
        ),
        (
            "ArrayBuffer.resize(16MiB)",
            "const b = new ArrayBuffer(64, { maxByteLength: 32 * 1024 * 1024 }); b.resize(16 * 1024 * 1024);",
        ),
        (
            "SharedArrayBuffer.grow(16MiB)",
            "const s = new SharedArrayBuffer(64, { maxByteLength: 32 * 1024 * 1024 }); s.grow(16 * 1024 * 1024);",
        ),
        (
            "Uint8Array.toHex OOM",
            "const u = new Uint8Array(3 * 1024 * 1024); u.toHex();",
        ),
        (
            "Uint8Array.toBase64 OOM",
            "const u = new Uint8Array(3 * 1024 * 1024); u.toBase64();",
        ),
        (
            "TypedArray.join OOM",
            "const u = new Uint8Array(1024 * 1024); u.join('xxxxxxxx');",
        ),
        (
            "TextDecoder.decode OOM",
            "const u = new Uint8Array(3 * 1024 * 1024); new TextDecoder().decode(u);",
        ),
    ];

    for &(label, code) in cases {
        let mut cfg = SandboxConfig::unrestricted();
        cfg.max_heap_bytes = Some(4 * 1024 * 1024);
        let mut vm = sandbox_vm(cfg);

        let started = Instant::now();
        let res = vm.eval(code);
        let elapsed = started.elapsed();

        assert!(
            res.is_err(),
            "[{label}] must fail cleanly under 4 MiB cap (got Ok)"
        );
        assert!(
            elapsed.as_millis() < 250,
            "[{label}] took too long: {elapsed:?}"
        );
        let reason = vm
            .termination_reason()
            .unwrap_or_else(|| panic!("[{label}] missing TerminationReason::OutOfMemory"));
        assert!(
            matches!(reason, TerminationReason::OutOfMemory { .. }),
            "[{label}] expected OutOfMemory, got {reason:?}"
        );
        assert_eq!(reason.code(), codes::E8003_OUT_OF_MEMORY);
    }
}

#[test]
fn memory_fortress_retained_objects_arrays_strings_collections_bigints_json_oom() {
    let _guard = ResetRxLimitGuard;

    let cases: &[(&str, &str)] = &[
        (
            "retained objects",
            r#"
            const keep = [];
            for (let i = 0; i < 80000; i++) {
                keep.push({ a: i, b: i + 1, c: i + 2, d: i + 3, e: i + 4, f: i + 5 });
            }
            keep.length
            "#,
        ),
        (
            "retained dense array",
            r#"
            const keep = [];
            for (let i = 0; i < 650000; i++) {
                keep.push(i);
            }
            keep.length
            "#,
        ),
        (
            "retained heap strings",
            r#"
            const keep = [];
            const base = "x".repeat(1024);
            for (let i = 0; i < 6000; i++) {
                keep.push(base + i);
            }
            keep.length
            "#,
        ),
        (
            "retained ArrayBuffers",
            r#"
            const keep = [];
            for (let i = 0; i < 12; i++) {
                keep.push(new ArrayBuffer(512 * 1024));
            }
            keep.length
            "#,
        ),
        (
            "retained Map",
            r#"
            const m = new Map();
            for (let i = 0; i < 160000; i++) {
                m.set(i, i);
            }
            m.size
            "#,
        ),
        (
            "retained Set",
            r#"
            const s = new Set();
            for (let i = 0; i < 220000; i++) {
                s.add(i);
            }
            s.size
            "#,
        ),
        (
            "retained BigInts",
            r#"
            const keep = [];
            const base = 1n << 65536n;
            for (let i = 0; i < 700; i++) {
                keep.push(base + BigInt(i));
            }
            keep.length
            "#,
        ),
        (
            "JSON.parse payload bomb",
            r#"
            const parts = [];
            for (let i = 0; i < 35000; i++) parts.push('{"id":' + i + ',"v":"abcdefghij0123456789abcdefghij"}');
            const bigJson = '[' + parts.join(',') + ']';
            JSON.parse(bigJson);
            "#,
        ),
        (
            "JSON.stringify DAG bomb",
            r#"
            let a = [1, 2, 3, 4];
            for (let i = 0; i < 23; i++) {
                a = [a, a];
            }
            JSON.stringify(a);
            "#,
        ),
    ];

    for &(label, code) in cases {
        let mut cfg = SandboxConfig::unrestricted();
        cfg.max_heap_bytes = Some(4 * 1024 * 1024);
        let mut vm = sandbox_vm(cfg);

        let started = Instant::now();
        let res = vm.eval(code);
        let elapsed = started.elapsed();

        assert!(
            elapsed.as_millis() < 2_000,
            "[{label}] took too long: {elapsed:?}"
        );
        assert_oom(&mut vm, res, label);
    }
}

// ============================================================================
// 2. GC RESCUE: ZERO FALSE OOM ON 32+ MiB DISPOSABLE CHURN UNDER 8 MiB CAP
// ============================================================================

#[test]
fn gc_rescue_32mib_disposable_churn_under_8mib_cap_succeeds() {
    let _guard = ResetRxLimitGuard;

    // 2a. 32+ MiB of disposable objects, arrays, and heap strings under an 8 MiB cap.
    {
        let mut cfg = SandboxConfig::unrestricted();
        cfg.max_heap_bytes = Some(8 * 1024 * 1024);
        let mut vm = sandbox_vm(cfg);
        // Disable JIT so standalone `5f78b1f` stays at `jit_depth == 0` on allocation loops
        // (post-merge, Onda4-1 automatically keeps allocating loops in interpreter when `max_heap_bytes != 0`).

        let res = vm
            .eval(
                r#"
                const pad = "a".repeat(256);
                let checksum = 0;
                for (let batch = 0; batch < 160; batch++) {
                    // ~250 KiB per batch × 160 batches = ~40 MiB total allocations!
                    const tmp = [];
                    for (let j = 0; j < 640; j++) {
                        tmp.push({ id: batch * 640 + j, s: pad + j, pair: [j, batch] });
                    }
                    checksum += tmp[tmp.length - 1].id;
                }
                checksum
                "#,
            )
            .expect("40 MiB disposable object/string churn under 8 MiB cap must succeed via GC rescue");

        let expected: i64 = (0..160i64).map(|b| b * 640 + 639).sum();
        assert_eq!(res.as_number().unwrap() as i64, expected);
        assert!(!vm.heap.oom_triggered, "must NOT report false OOM");
        assert!(vm.termination_reason().is_none());
        assert!(
            vm.heap.total_gc_runs >= 4,
            "expected multiple proactive GC rescue cycles, got {}",
            vm.heap.total_gc_runs
        );
        assert!(
            vm.heap.allocated_bytes < 8 * 1024 * 1024,
            "final live bytes {} must be below 8 MiB cap",
            vm.heap.allocated_bytes
        );
    }

    // 2b. 40 MiB of disposable ArrayBuffers (160 × 256 KiB) under an 8 MiB cap.
    {
        let mut cfg = SandboxConfig::unrestricted();
        cfg.max_heap_bytes = Some(8 * 1024 * 1024);
        let mut vm = sandbox_vm(cfg);

        let res = vm
            .eval(
                r#"
                let sum = 0;
                for (let i = 0; i < 160; i++) {
                    const buf = new ArrayBuffer(256 * 1024);
                    const view = new Uint8Array(buf);
                    view[0] = i & 0xff;
                    sum += view[0];
                }
                sum
                "#,
            )
            .expect("40 MiB disposable ArrayBuffer churn under 8 MiB cap must succeed via GC rescue");

        let expected: i64 = (0..160i64).map(|i| i & 0xff).sum();
        assert_eq!(res.as_number().unwrap() as i64, expected);
        assert!(!vm.heap.oom_triggered, "must NOT report false OOM on ArrayBuffer churn");
        assert!(vm.termination_reason().is_none());
        assert!(
            vm.heap.total_gc_runs >= 5,
            "expected proactive GC on ArrayBuffer churn, got {}",
            vm.heap.total_gc_runs
        );
    }
}

// ============================================================================
// 3. ANTI-ReDoS FORTRESS (12+ OWASP PATTERNS + COMPILER GUARDS, < 50ms)
// ============================================================================

#[test]
fn redos_fortress_classic_owasp_backref_lookaround_unicode_polynomial() {
    let _guard = ResetRxLimitGuard;
    const STEP_LIMIT: u64 = 50_000;

    let attacks: &[(&str, &str)] = &[
        (
            "nested plus ^(a+)+$",
            r#"/^(a+)+$/.test("a".repeat(32) + "!")"#,
        ),
        (
            "overlapping alt (a|aa)+b",
            r#"/(a|aa)+b/.test("a".repeat(32) + "!")"#,
        ),
        (
            "quantified group (a+){10}b",
            r#"/(a+){10}b/.test("a".repeat(32) + "!")"#,
        ),
        (
            "backreference escape (a+)+\\1b",
            r#"/(a+)+\1b/.test("a".repeat(32) + "!")"#,
        ),
        (
            "backreference quadratic (a+)(a+)\\1b",
            r#"/(a+)(a+)\1b/.test("a".repeat(250) + "!")"#,
        ),
        (
            "OWASP email-like (([a-z])+.)+[A-Z]([a-z])+$",
            r#"/(([a-z])+.)+[A-Z]([a-z])+$/.test("a".repeat(32) + "!")"#,
        ),
        (
            "optional alternation ^(a|a?)+$",
            r#"/^(a|a?)+$/.test("a".repeat(32) + "!")"#,
        ),
        (
            "greedy dot repeat (.*a){15}b",
            r#"/(.*a){15}b/.test("a".repeat(32) + "!")"#,
        ),
        (
            "alnum star ^([a-zA-Z0-9]+)*@$",
            r#"/^([a-zA-Z0-9]+)*@$/.test("a".repeat(32) + "!")"#,
        ),
        (
            "negative lookahead ReDoS (?!(a+)+b)",
            r#"/(?!(a+)+b)/.test("a".repeat(32) + "!")"#,
        ),
        (
            "negative lookahead backreference ReDoS (?!(a+)+\\1b)",
            r#"/(?!(a+)+\1b)/.test("a".repeat(32) + "!")"#,
        ),
        (
            "lookbehind ReDoS (?<=x(a+)+)b",
            r#"/(?<=x(a+)+)b/.test("a".repeat(28) + "b")"#,
        ),
        (
            "non-ASCII Unicode VM ReDoS ^(é+)+$",
            r#"/^(é+)+$/.test("é".repeat(30) + "!")"#,
        ),
        (
            "polynomial deterministic O(N^2) /a+b/",
            r#"/a+b/.test("a".repeat(60000))"#,
        ),
    ];

    for &(label, code) in attacks {
        let mut cfg = SandboxConfig::unrestricted();
        cfg.max_regexp_steps = Some(STEP_LIMIT);
        let mut vm = sandbox_vm(cfg);

        let started = Instant::now();
        let res = vm.eval(code);
        let elapsed = started.elapsed();

        assert!(
            elapsed.as_millis() < 50,
            "[{label}] ReDoS cutoff exceeded 50 ms budget: {elapsed:?}"
        );

        // Either linear-time failed-state memoization solved the pattern cleanly in < 50 ms
        // (for non-backreference ASCII patterns) OR the step-limit latch terminated with E8005.
        let must_hit_step_limit = label.contains("backreference")
            || label.contains("lookbehind")
            || label.contains("Unicode")
            || label.contains("polynomial");
        let is_aborted = vm.termination_reason().is_some()
            || check_regexp_step_limit(&mut vm).is_err();

        if is_aborted {
            // An aborted ReDoS match (including negative lookahead!) must NEVER falsely return true!
            if let Ok(val) = res {
                assert_eq!(
                    val.as_bool(),
                    Some(false),
                    "[{label}] aborted ReDoS match must NEVER falsely return true!"
                );
            }
            let reason = vm.termination_reason().expect("termination reason set");
            assert_eq!(
                reason,
                &TerminationReason::RegExpStepLimit { limit: STEP_LIMIT },
                "[{label}] unexpected termination reason"
            );
            assert_eq!(reason.code(), codes::E8005_REGEXP_STEP_LIMIT);
        } else {
            assert!(
                !must_hit_step_limit,
                "[{label}] expected RegExp step limit latch to fire"
            );
            // Non-aborted linear-memoized regex must return its exact JS truth value
            // (`true` for negative lookahead `(?!(a+)+b)` on `"a...!"`, `false` for positive attacks).
            let expected = label.starts_with("negative lookahead");
            assert_eq!(
                res.ok().and_then(Value::as_bool),
                Some(expected),
                "[{label}] linear-memoized ReDoS pattern must return exact JS result"
            );
        }
    }

    // Legitimate regexes must still pass cleanly under the same step limit.
    {
        let mut cfg = SandboxConfig::unrestricted();
        cfg.max_regexp_steps = Some(STEP_LIMIT);
        let mut vm = sandbox_vm(cfg);
        let ok = vm
            .eval(r#"/^(\d{4})-(\d{2})-(\d{2})$/.exec("2026-12-15")[1]"#)
            .expect("legitimate regex must succeed");
        assert_eq!(vm.val_to_rust_string(ok), "2026");
        assert_eq!(take_regexp_step_limit_exceeded(), None);
        assert!(vm.termination_reason().is_none());
    }

    // Compiler anti-DoS guards: deep nesting, excessive captures, huge pattern, huge quantifier.
    {
        let mut vm = Vm::new();
        for (label, code) in [
            (
                "5000 nested parens",
                r#"new RegExp("(".repeat(5000) + "a" + ")".repeat(5000))"#,
            ),
            ("5000 capture groups", r#"new RegExp("(a)".repeat(5000))"#),
            ("300k char pattern", r#"new RegExp("a".repeat(300000))"#),
        ] {
            let res = vm.eval(code);
            assert!(res.is_err(), "[{label}] must reject cleanly with SyntaxError");
        }
        // Huge quantifier must compile compactly and execute without OOM/hang.
        let res = vm
            .eval(r#"new RegExp("(a){10000000}").test("aaa")"#)
            .expect("huge quantifier must not panic or OOM");
        assert_eq!(res.as_bool(), Some(false));
    }
}

// ============================================================================
// 4. ANTI-DoS BIGINT FORTRESS (< 5ms, KODRA_E8006)
// ============================================================================

#[test]
fn bigint_fortress_shift_pow_mul_parse_tostring_under_5ms() {
    let _guard = ResetRxLimitGuard;
    const BIT_LIMIT: usize = 65_536;

    let attacks: &[(&str, &str)] = &[
        ("1n << 10_000_000n", "1n << 10_000_000n;"),
        ("1n >> -10_000_000n", "1n >> -10_000_000n;"),
        ("2n ** 10_000_000n", "2n ** 10_000_000n;"),
        ("3n ** 700_000n", "3n ** 700_000n;"),
        ("BigInt('9'.repeat(500_000))", "BigInt('9'.repeat(500_000));"),
        (
            "BigInt('0x' + 'f'.repeat(200_000))",
            "BigInt('0x' + 'f'.repeat(200_000));",
        ),
        (
            "BigInt('0b' + '1'.repeat(200_000))",
            "BigInt('0b' + '1'.repeat(200_000));",
        ),
        (
            "BigInt('0o' + '7'.repeat(200_000))",
            "BigInt('0o' + '7'.repeat(200_000));",
        ),
        (
            "mul overflow (1n << 40000n) * (1n << 40000n)",
            "const x = 1n << 40000n; x * x;",
        ),
        (
            "BigInt.asUintN(100000, -1n)",
            "BigInt.asUintN(100000, -1n);",
        ),
        (
            "BigInt64Array string parse bypass",
            "const a = new BigInt64Array(1); a[0] = '9'.repeat(500_000);",
        ),
    ];

    for &(label, code) in attacks {
        let mut cfg = SandboxConfig::unrestricted();
        cfg.max_bigint_bits = Some(BIT_LIMIT);
        let mut vm = sandbox_vm(cfg);

        let started = Instant::now();
        let res = vm.eval(code);
        let elapsed = started.elapsed();

        assert!(res.is_err(), "[{label}] must fail cleanly");
        assert!(
            elapsed.as_millis() < 5,
            "[{label}] BigInt DoS cutoff exceeded 5 ms budget: {elapsed:?}"
        );
        let reason = vm
            .termination_reason()
            .unwrap_or_else(|| panic!("[{label}] expected TerminationReason::BigIntBitLimit"));
        assert!(
            matches!(
                reason,
                TerminationReason::BigIntBitLimit {
                    limit_bits: BIT_LIMIT,
                    ..
                }
            ),
            "[{label}] expected BigIntBitLimit, got {reason:?}"
        );
        assert_eq!(reason.code(), codes::E8006_BIGINT_BIT_LIMIT);
    }

    // `toString(2)` must also respect `max_string_bytes`!
    {
        let mut cfg = SandboxConfig::unrestricted();
        cfg.max_bigint_bits = Some(65_536);
        cfg.max_string_bytes = Some(4096);
        let mut vm = sandbox_vm(cfg);
        let res = vm.eval("(1n << 16000n).toString(2)");
        assert!(
            res.is_err(),
            "BigInt.toString(2) exceeding max_string_bytes must fail cleanly"
        );
    }

    // Legitimate 256-bit crypto BigInt arithmetic must succeed cleanly under sandbox limit.
    {
        let mut cfg = SandboxConfig::convex_default();
        cfg.timeout_ms = None;
        let mut vm = sandbox_vm(cfg);
        let v = vm
            .eval("const p = (1n << 255n) - 19n; (((123456789n ** 3n) % p) > 0n)")
            .expect("legitimate 256-bit BigInt math must succeed");
        assert_eq!(v.as_bool(), Some(true));
        assert!(vm.termination_reason().is_none());
    }
}

// ============================================================================
// 5. JSON BOMB FORTRESS (DEEP NESTING, ESCAPED STRINGS, DAG EXPLOSION)
// ============================================================================

#[test]
fn json_bomb_fortress_deep_nesting_and_escaped_and_dag() {
    let _guard = ResetRxLimitGuard;

    let nesting_cases: &[(&str, &str)] = &[
        (
            "5000 nested arrays",
            r#"JSON.parse("[".repeat(5000) + "]".repeat(5000))"#,
        ),
        (
            "5000 nested objects",
            r#"JSON.parse('{"a":'.repeat(5000) + '1' + '}'.repeat(5000))"#,
        ),
        (
            "600 nested arrays",
            r#"JSON.parse("[".repeat(600) + "]".repeat(600))"#,
        ),
    ];

    for &(label, code) in nesting_cases {
        let mut vm = Vm::new();
        let started = Instant::now();
        let res = vm.eval(code);
        assert!(
            res.is_err(),
            "[{label}] must cleanly reject deep JSON nesting"
        );
        assert!(
            started.elapsed().as_millis() < 50,
            "[{label}] took too long"
        );
    }

    // Escaped string exceeding `max_string_bytes` in `JSON.parse`
    {
        let mut cfg = SandboxConfig::unrestricted();
        cfg.max_string_bytes = Some(4096);
        let mut vm = sandbox_vm(cfg);
        let res = vm.eval(r#"JSON.parse('"' + '\\n'.repeat(5000) + '"')"#);
        assert!(res.is_err(), "escaped JSON string > max_string_bytes must error");
    }

    // Valid nested JSON (depth 64) still parses & round-trips cleanly.
    {
        let mut cfg = SandboxConfig::unrestricted();
        cfg.max_heap_bytes = Some(4 * 1024 * 1024);
        let mut vm = sandbox_vm(cfg);
        let v = vm
            .eval(
                r#"
                const raw = "[".repeat(64) + "42" + "]".repeat(64);
                const parsed = JSON.parse(raw);
                JSON.stringify(parsed) === raw
                "#,
            )
            .expect("valid depth-64 JSON must parse & stringify");
        assert_eq!(v.as_bool(), Some(true));
        assert!(!vm.heap.oom_triggered);
    }
}

// ============================================================================
// 6. DETERMINISTIC ANTI-CRASH CHAOS FUZZER (1,200+ PROGRAMS, ZERO PANICS)
// ============================================================================

fn generate_fuzz_program(rng: &mut Rng, idx: usize) -> String {
    match idx % 12 {
        // Family 0: Syntax / lexer / parser / UTF-8 / surrogate mutation chaos
        0 => {
            const TOKENS: &[&str] = &[
                "let ", "const ", "var ", "function f(", "async function* g(", "class C extends ",
                "try{", "}catch(e){", "}finally{", "for(let i=0;i<3;i++){", "while(false){",
                "switch(1){case 1:", "return ", "yield ", "throw ", "typeof ", "void ", "delete ",
                "new ", "({a:1, [Symbol.iterator](){return {next(){return {done:true}}}}})",
                "[1,,3,...[4]]", "`a${1+2}\\u{1F600}\\uD800`", "a?.b?.[0]?.()", "1n + 2n",
                "x ??= 1", "=>", "++", "--", "===", "!==", ">>>", "**", ";", "}", ")", "]",
                "\"\\uD83D\"", "'\\x00\\n'", "/[a-z]/gi", "undefined", "null", "NaN", "Infinity",
            ];
            let len = 4 + rng.usize(14);
            let mut s = String::with_capacity(len * 10);
            for _ in 0..len {
                s.push_str(rng.pick(TOKENS));
                s.push(' ');
            }
            s
        }
        // Family 1: Hostile Proxy traps (throwing, returning invalid invariants, revoked, nested)
        1 => {
            const TRAPS: &[&str] = &[
                "get(){ throw new Error('boom'); }",
                "set(){ throw new TypeError('nope'); }",
                "has(){ throw 42; }",
                "ownKeys(){ return [123, Symbol(), 'a']; }",
                "getOwnPropertyDescriptor(){ return { configurable: false, value: 1 }; }",
                "getPrototypeOf(){ return 123; }",
                "apply(){ throw 'apply-boom'; }",
                "construct(){ return 7; }",
                "deleteProperty(){ return false; }",
            ];
            let trap = rng.pick(TRAPS);
            let op = *rng.pick(&[
                "p.x",
                "p.x = 1",
                "'x' in p",
                "Object.keys(p)",
                "JSON.stringify(p)",
                "for (const k in p) {}",
                "Object.assign({}, p)",
                "p(1, 2)",
                "new p()",
                "delete p.a",
                "Reflect.getPrototypeOf(p)",
            ]);
            if rng.usize(4) == 0 {
                format!(
                    "const r = Proxy.revocable(function(){{}}, {{ {trap} }}); r.revoke(); const p = r.proxy; {op};"
                )
            } else {
                format!(
                    "let p = new Proxy(function(){{}}, {{ {trap} }}); p = new Proxy(p, {{ {trap} }}); {op};"
                )
            }
        }
        // Family 2: Getters mutating arrays/objects during sort / JSON.stringify / RegExp / Object.assign
        2 => {
            let mode = rng.usize(5);
            match mode {
                0 => "const a = [3,1,4,1,5,9]; a.sort((x,y) => { a.length = 1; a.push(99); return x - y; });".into(),
                1 => "const o = { a: 1, get b() { o.c = o; return 2; } }; JSON.stringify(o);".into(),
                2 => "const a = [1,2,3]; Object.defineProperty(a, 1, { get(){ a.length = 0; return 7; } }); a.join('-');".into(),
                3 => "const r = /a/g; Object.defineProperty(r, 'lastIndex', { get(){ return 999999999; }, set(){ throw 1; } }); 'aaa'.replace(r, 'b');".into(),
                _ => "const o = {}; Object.defineProperty(o, 'x', { enumerable: true, get(){ delete o.y; o.z = 3; return 1; } }); o.y = 2; Object.assign({}, o);".into(),
            }
        }
        // Family 3: Detached & resized ArrayBuffer / TypedArray / DataView chaos
        3 => {
            let ctor = *rng.pick(&[
                "Int8Array",
                "Uint8Array",
                "Uint8ClampedArray",
                "Int16Array",
                "Uint16Array",
                "Int32Array",
                "Uint32Array",
                "Float32Array",
                "Float64Array",
                "BigInt64Array",
                "BigUint64Array",
            ]);
            let op = *rng.pick(&[
                "v.sort((a,b) => { try { ab.transfer(); } catch {} return a > b ? 1 : -1; });",
                "ab.resize(2); v.slice(0, 4); v.toReversed(); v.join(',');",
                "ab.transfer(); v[0]; v.length; v.byteLength; v.set([1]);",
                "const dv = new DataView(ab); ab.resize(0); dv.getUint8(0);",
                "ab.transfer(); new TextDecoder().decode(v);",
            ]);
            format!(
                "const ab = new ArrayBuffer(32, {{ maxByteLength: 64 }}); const v = new {ctor}(ab); {op}"
            )
        }
        // Family 4: Mutual recursion & deep call-stack stress
        4 => {
            let depth_kind = rng.usize(3);
            match depth_kind {
                0 => "function a(n){ return b(n+1); } function b(n){ return a(n+1); } a(0);".into(),
                1 => "let c = 0; function f(n){ try { return f(n+1); } finally { c++; } } f(0);".into(),
                _ => "const o = {}; o.toString = () => '' + o; '' + o;".into(),
            }
        }
        // Family 5: Generators & yield* & abrupt return/throw chaos
        5 => {
            let kind = rng.usize(4);
            match kind {
                0 => "function* g(){ try { yield 1; yield 2; } finally { yield 3; } } const it = g(); it.next(); it.return(9); it.throw(new Error('x')); it.next();".into(),
                1 => "function* a(){ yield* b(); } function* b(){ yield 1; throw 2; } const it = a(); it.next(); it.next();".into(),
                2 => "function* g(){ yield 1; } const it = g(); for (const x of it) { it.return(0); }".into(),
                _ => "const it = { [Symbol.iterator](){ return this; }, next(){ return { value: 1, done: false }; } }; Uint8Array.from(it);".into(),
            }
        }
        // Family 6: Random RegExp patterns, flags, backrefs, lookarounds & Unicode strings
        6 => {
            const FRAGS: &[&str] = &[
                "a", "b+", "(a|b)*", "(?:a+)+", "([a-z])\\1", "(?=a)", "(?!b)", "(?<=a)", "(?<!b)",
                "\\d{1,3}", "\\w+", "\\s*", "[^a-z]", "\\p{L}", "(?i:abc)", "(?-i:ABC)", ".", "^", "$",
                "\\b", "\\B", "(?<g>a)", "\\k<g>", "[a-z0-9_]", "a{0,5}?", "(a+){3}",
            ];
            const FLAGS: &[&str] = &["", "g", "i", "m", "s", "u", "y", "gi", "gms", "iu", "d"];
            let n = 1 + rng.usize(5);
            let mut pat = String::new();
            for _ in 0..n {
                pat.push_str(rng.pick(FRAGS));
            }
            let fl = *rng.pick(FLAGS);
            let input = *rng.pick(&[
                "aaaaaaaaaaaaab",
                "café🚀naïve",
                "123-abc-XYZ\\nfoo",
                "",
                "\\uD800\\uDC00aabbcc",
            ]);
            format!(
                "const r = new RegExp({pat:?}, {fl:?}); const s = \"{input}\"; r.test(s); r.exec(s); s.match(r); s.replace(r, '$&$1'); s.split(r);"
            )
        }
        // Family 7: Random JSON payloads & stringify edge cases
        7 => {
            const PAYLOADS: &[&str] = &[
                r#"{"a":1,"a":2,"b":[true,false,null,-0,1e309]}"#,
                r#"[[[[[[[[[[[[[[[[[[1]]]]]]]]]]]]]]]]]]"#,
                r#""\uD83D\uDE00\uD800\uDC00\n\t\r\"\\""#,
                r#"{"":1,"__proto__":{"polluted":1},"constructor":2}"#,
                r#"[1,2,3,"#,
                r#"{"bad":01}"#,
                r#""\u0000\u001f""#,
            ];
            let p = *rng.pick(PAYLOADS);
            format!(
                "const v = JSON.parse({p:?}); JSON.stringify(v, (k, val) => typeof val === 'number' ? val + 1 : val, 2);"
            )
        }
        // Family 8: Random BigInt expressions & edge cases
        8 => {
            let a = rng.next_u64() as i64 % 1000;
            let b = rng.next_u64() as i64 % 64;
            let op = *rng.pick(&["+", "-", "*", "/", "%", "**", "<<", ">>", "&", "|", "^"]);
            let extra = *rng.pick(&[
                "BigInt.asIntN(8, r)",
                "BigInt.asUintN(16, r)",
                "r.toString(36)",
                "r.toString(2)",
                "BigInt('0x1234abcd')",
                "BigInt('  -0  ')",
                "BigInt(1.5)",
                "r + 1",
                "r >>> 1n",
            ]);
            format!("const r = ({a}n) {op} ({b}n); {extra};")
        }
        // Family 9: Symbols, Symbol.toPrimitive, Symbol.species
        9 => {
            let mode = rng.usize(4);
            match mode {
                0 => "const o = { [Symbol.toPrimitive](h){ return h === 'string' ? {} : 42n; } }; '' + o; +o; o == 42;".into(),
                1 => "const ab = new ArrayBuffer(8); ab.constructor = { [Symbol.species]: function(){ return ab; } }; ab.slice(0, 4);".into(),
                2 => "const u = new Uint8Array([1,2,3]); u.constructor = { [Symbol.species]: function(){ return new Uint8Array(1); } }; u.map(x => x * 2);".into(),
                _ => "const s = Symbol('k'); const o = { [s]: 1 }; Symbol.for('x') === Symbol.for('x'); JSON.stringify(o);".into(),
            }
        }
        // Family 10: Map/Set/WeakMap/WeakSet/WeakRef mutation during iteration
        10 => {
            let mode = rng.usize(4);
            match mode {
                0 => "let steps = 0; const m = new Map([[1,2],[3,4]]); for (const [k,v] of m) { m.delete(k); if (++steps < 10) m.set(k + 10, v); }".into(),
                1 => "const s = new Set([1,2,3]); for (const x of s) { s.delete(x); if (x < 8) s.add(x + 3); }".into(),
                2 => "const wm = new WeakMap(); const k = {}; wm.set(k, 1); wm.set(123, 2);".into(),
                _ => "const wr = new WeakRef({ a: 1 }); wr.deref(); new WeakRef(42);".into(),
            }
        }
        // Family 11: Hex/Base64/TextEncoder/TextDecoder/Date/Error/try-finally chaos
        _ => {
            let mode = rng.usize(4);
            match mode {
                0 => "Uint8Array.fromHex('deadbeef').toBase64({ alphabet: 'base64url', omitPadding: true }); Uint8Array.fromHex('zz');".into(),
                1 => "Uint8Array.fromBase64('SGVsbG8='); Uint8Array.fromBase64('!!!', { lastChunkHandling: 'strict' });".into(),
                2 => "const te = new TextEncoder(); const b = te.encode('Olá 🌍'); new TextDecoder('utf-8', { fatal: true }).decode(b); new TextDecoder('utf-8', { fatal: true }).decode(new Uint8Array([0xff, 0xfe]));".into(),
                _ => "try { new Date(NaN).toISOString(); } catch(e) { e.stack; } finally { try { decodeURIComponent('%E0%A4%A'); } catch {} }".into(),
            }
        }
    }
}

#[test]
fn anti_crash_chaos_fuzzer_1200_programs_zero_panics() {
    // Run on a 16 MiB stack (matching standard main-thread Linux stack) so deep mutual recursion
    // exercises `Vm`'s `MAX_CALL_DEPTH` RangeError cleanly rather than hitting Rust's 2 MiB test thread cap.
    let handle = std::thread::Builder::new()
        .name("chaos-fuzzer".into())
        .stack_size(16 * 1024 * 1024)
        .spawn(|| {
            let _guard = ResetRxLimitGuard;
            let mut rng = Rng::new(0x4B4F_4452_4157_3432);
            let started = Instant::now();
            let total = 1_200usize;

            // Reuse a small rotating pool of VMs (reset every 40 programs) so we test both
            // hot-VM resilience AND fresh-VM isolation while staying well under 2 seconds!
            let make_cfg = || {
                let mut cfg = SandboxConfig::unrestricted();
                cfg.max_heap_bytes = Some(4 * 1024 * 1024);
                cfg.max_regexp_steps = Some(10_000);
                cfg.max_bigint_bits = Some(4_096);
                cfg.max_string_bytes = Some(65_536);
                cfg.max_call_depth = Some(64);
                cfg.capture_console = true;
                cfg
            };

            let mut vm = sandbox_vm(make_cfg());
            let mut ok_count = 0usize;
            let mut err_count = 0usize;

            for idx in 0..total {
                if idx % 40 == 0 || vm.termination_reason().is_some() || vm.heap.oom_triggered {
                    vm = sandbox_vm(make_cfg());
                }
                let prog = generate_fuzz_program(&mut rng, idx);
                let outcome = catch_unwind(AssertUnwindSafe(|| vm.eval(&prog)));
                match outcome {
                    Ok(Ok(_)) => ok_count += 1,
                    Ok(Err(_)) => err_count += 1,
                    Err(payload) => {
                        let msg = payload
                            .downcast_ref::<&str>()
                            .copied()
                            .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                            .unwrap_or("<non-string panic>");
                        panic!("FUZZ PANIC at case #{idx}: {msg}\nProgram:\n{prog}");
                    }
                }
            }

            let elapsed = started.elapsed();
            eprintln!(
                "[chaos_fuzzer] {total} programs in {:.1}ms (ok={ok_count}, err={err_count}, panics=0)",
                elapsed.as_secs_f64() * 1000.0
            );
            assert_eq!(ok_count + err_count, total);
            assert!(
                elapsed.as_secs_f64() < 5.0,
                "fuzz suite should stay fast, took {elapsed:?}"
            );
        })
        .expect("failed to spawn chaos-fuzzer thread");
    handle.join().expect("chaos-fuzzer thread panicked");
}

// ============================================================================
// 7. ZERO-LEAK CROSS-VM ISOLATION (50 CONSECUTIVE EXECUTIONS)
// ============================================================================

#[test]
fn cross_vm_isolation_50_runs_no_memory_or_state_leak() {
    let _guard = ResetRxLimitGuard;

    let mut clean_peaks = Vec::new();

    for run in 0..50usize {
        match run % 5 {
            // Clean execution: must observe zero leakage from previous hostile VMs and flat peak memory
            0 | 4 => {
                let mut cfg = SandboxConfig::unrestricted();
                cfg.max_heap_bytes = Some(4 * 1024 * 1024);
                cfg.max_regexp_steps = Some(50_000);
                cfg.max_bigint_bits = Some(65_536);
                let mut vm = sandbox_vm(cfg);

                assert!(!vm.heap.oom_triggered);
                assert!(vm.termination_reason().is_none());
                assert_eq!(take_regexp_step_limit_exceeded(), None);
                assert_eq!(take_json_oom_exceeded(), None);

                let res = vm
                    .eval(
                        r#"
                        if (typeof __leaked_secret !== "undefined") throw new Error("LEAK!");
                        globalThis.__leaked_secret = "vm-" + Math.random();
                        const arr = [];
                        for (let i = 0; i < 1000; i++) {
                            arr.push({ k: "item_" + i, v: i * 2 });
                        }
                        const s = JSON.stringify(arr.slice(0, 10));
                        const p = JSON.parse(s);
                        const ok = /^item_\d+$/.test(p[9].k);
                        ok ? p[9].v + Number((1n << 10n)) : -1
                        "#,
                    )
                    .expect("clean isolated VM must succeed without stale state");
                assert_eq!(res.as_number().unwrap() as i64, 18 + 1024);
                let _ = vm.collect_garbage();
                clean_peaks.push(vm.heap.peak_allocated_bytes);
            }
            // Hostile OOM VM
            1 => {
                let mut cfg = SandboxConfig::unrestricted();
                cfg.max_heap_bytes = Some(2 * 1024 * 1024);
                let mut vm = sandbox_vm(cfg);
                let _ = vm.eval("globalThis.__leaked_secret = 'oom'; new ArrayBuffer(50_000_000);");
                assert!(matches!(
                    vm.termination_reason(),
                    Some(TerminationReason::OutOfMemory { .. })
                ));
            }
            // Hostile ReDoS VM (backreference cannot be memoized -> must hit step limit)
            2 => {
                let mut cfg = SandboxConfig::unrestricted();
                cfg.max_regexp_steps = Some(25_000);
                let mut vm = sandbox_vm(cfg);
                let _ = vm.eval(r#"globalThis.__leaked_secret = 'redos'; /(a+)(a+)\1b/.test("a".repeat(250) + "!");"#);
                assert!(
                    vm.termination_reason().is_some()
                        || take_regexp_step_limit_exceeded().is_some()
                );
            }
            // Hostile BigInt VM
            _ => {
                let mut cfg = SandboxConfig::unrestricted();
                cfg.max_bigint_bits = Some(4_096);
                let mut vm = sandbox_vm(cfg);
                let _ = vm.eval("globalThis.__leaked_secret = 'bigint'; 1n << 500_000n;");
                assert!(matches!(
                    vm.termination_reason(),
                    Some(TerminationReason::BigIntBitLimit { .. })
                ));
            }
        }
    }

    assert_eq!(clean_peaks.len(), 20);
    let first = clean_peaks[0];
    let last = *clean_peaks.last().unwrap();
    let max_peak = *clean_peaks.iter().max().unwrap();
    let min_peak = *clean_peaks.iter().min().unwrap();
    assert!(first > 0, "memory accounting must record non-zero peak bytes");
    assert!(
        max_peak <= min_peak.saturating_add(min_peak / 4).saturating_add(65_536),
        "peak memory drifted across 50 isolated VMs: first={first}, last={last}, min={min_peak}, max={max_peak}"
    );
}

use kodra_vm::regexp::{
    AsciiMatch, CompiledRegex, debug_compiled_ptr_eq, debug_verify_char_class_ascii_set,
    debug_verify_range_ascii_set, set_active_regexp_step_limit, take_regexp_step_limit_exceeded,
};

#[test]
fn ascii_set_from_char_class_bit_for_bit_equivalence() {
    let patterns = [
        // Singles & escapes
        r"a",
        r"A",
        r"k",
        r"K",
        r"s",
        r"S",
        r"\u212A",
        r"\u017F",
        r"\u00DF",
        r"\u03A3",
        r"\n",
        r"\t",
        r" ",
        r"0",
        r"_",
        r"\x00",
        r"\x3F",
        r"\x40",
        r"\x7F",
        // Builtin classes
        r"\d",
        r"\D",
        r"\w",
        r"\W",
        r"\s",
        r"\S",
        // Character classes: empty, full, ranges, negated, compound
        r"[]",
        r"[^]",
        r"[a]",
        r"[^a]",
        r"[a-z]",
        r"[^a-z]",
        r"[A-Z]",
        r"[^A-Z]",
        r"[0-9]",
        r"[^0-9]",
        r"[a-zA-Z0-9_]",
        r"[^a-zA-Z0-9_]",
        r"[\x00-\x3F]",
        r"[\x40-\x7F]",
        r"[\x00-\x7F]",
        r"[\x38-\x47]",
        r"[^\x38-\x47]",
        r"[K-S]",
        r"[^K-S]",
        r"[k-s]",
        r"[^k-s]",
        r"[\u212A]",
        r"[^\u212A]",
        r"[\u017F]",
        r"[^\u017F]",
        r"[\u017E-\u0180]",
        r"[^\u017E-\u0180]",
        r"[\u2129-\u212B]",
        r"[^\u2129-\u212B]",
        r"[\x00-\uFFFF]",
        r"[\u0080-\u0200]",
        r"[\d\s_-]",
        r"[^\d\s_-]",
        r"[\w\s]",
        r"[\D\S]",
        r"[\W]",
        r"[a-zA-Z0-9.!#$%&'*+/=?_`{|}~-]",
        r"[^ \t\r\n]",
        r"[^\s?]",
        r"[^\n]",
        r"[^*_]",
    ];

    let flag_sets = ["", "i", "u", "iu"];
    for pat in patterns {
        for flags in flag_sets {
            let (fast, reference) = debug_verify_char_class_ascii_set(pat, flags)
                .unwrap_or_else(|e| panic!("compile failed for /{pat}/{flags}: {e}"));
            assert_eq!(
                fast, reference,
                "AsciiSet mismatch for /{pat}/{flags}: fast={fast:016x?}, ref={reference:016x?}"
            );
        }
    }

    // Unicode property classes (`u` & `v` modes)
    let unicode_patterns = [
        r"\p{L}",
        r"\P{L}",
        r"\p{P}",
        r"\P{P}",
        r"\p{S}",
        r"\p{Nd}",
        r"\p{ASCII}",
        r"\P{ASCII}",
        r"[\s\p{P}\p{S}]",
        r"[^\s\p{P}\p{S}]",
        r"[\p{Lowercase}\d]",
        r"[^\p{Uppercase}]",
    ];
    for pat in unicode_patterns {
        for flags in ["u", "iu", "v", "iv"] {
            let (fast, reference) = debug_verify_char_class_ascii_set(pat, flags)
                .unwrap_or_else(|e| panic!("compile failed for /{pat}/{flags}: {e}"));
            assert_eq!(
                fast, reference,
                "Unicode AsciiSet mismatch for /{pat}/{flags}: fast={fast:016x?}, ref={reference:016x?}"
            );
        }
    }

    // ES2024 `v`-mode set algebra (`VCharSet` -> `AsciiSet::from_v_char_set`)
    let v_patterns = [
        r"[[a-z]--[aeiou]]",
        r"[\p{ASCII}&&\p{L}]",
        r"[^[0-9]]",
        r"[[A-Z]&&[K-S]]",
        r"[\u212A]",
        r"[\u017F]",
        r"[[a-zA-Z]--[kKsS]]",
    ];
    for pat in v_patterns {
        for flags in ["v", "iv"] {
            let (fast, reference) = debug_verify_char_class_ascii_set(pat, flags)
                .unwrap_or_else(|e| panic!("compile failed for /{pat}/{flags}: {e}"));
            assert_eq!(
                fast, reference,
                "VCharSet AsciiSet mismatch for /{pat}/{flags}: fast={fast:016x?}, ref={reference:016x?}"
            );
        }
    }
}

#[test]
fn ascii_set_range_exhaustive_boundaries() {
    let edges: &[u32] = &[
        0, 1, 9, 13, 31, 32, 47, 48, 57, 58, 63, 64, 65, 74, 75, 76, 82, 83, 84, 90, 91, 95, 96,
        97, 106, 107, 108, 114, 115, 116, 122, 123, 126, 127, 128, 0x017E, 0x017F, 0x0180, 0x2129,
        0x212A, 0x212B, 0xFFFF,
    ];
    for &lo in edges {
        for &hi in edges {
            if lo > hi {
                continue;
            }
            for negated in [false, true] {
                for ic in [false, true] {
                    for unicode in [false, true] {
                        let v_mode = false;
                        let (fast, reference) =
                            debug_verify_range_ascii_set(lo, hi, negated, ic, unicode, v_mode);
                        assert_eq!(
                            fast, reference,
                            "Range({lo:#x}, {hi:#x}) negated={negated} ic={ic} u={unicode} mismatch"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn regex_compile_cache_hits_isolation_and_errors() {
    // 1. Same (pattern, flags) hits cache and returns identical Rc allocation
    let a = CompiledRegex::compile(r"^ {0,3}(#{1,6})(?=[ \t\n]|$)(.*)", "").unwrap();
    let b = CompiledRegex::compile(r"^ {0,3}(#{1,6})(?=[ \t\n]|$)(.*)", "").unwrap();
    assert!(debug_compiled_ptr_eq(&a, &b), "MRU cache hit must return shared Rc");

    // 2. Different flags must NEVER alias
    let c = CompiledRegex::compile(r"^ {0,3}(#{1,6})(?=[ \t\n]|$)(.*)", "i").unwrap();
    assert!(!debug_compiled_ptr_eq(&a, &c));
    assert!(!a.flags.ignore_case);
    assert!(c.flags.ignore_case);

    // 3. Push past MRU into L1 & L2 (> 100 distinct patterns), then re-fetch earlier pattern
    let mut kept = Vec::new();
    for i in 0..150 {
        let pat = format!(r"^rule_{i}_([a-z0-9]+)$");
        let compiled = CompiledRegex::compile(&pat, "").unwrap();
        kept.push((pat, compiled));
    }
    for (pat, orig) in &kept {
        let again = CompiledRegex::compile(pat, "").unwrap();
        assert!(
            debug_compiled_ptr_eq(orig, &again),
            "L1/L2 cache should return shared Rc for {pat}"
        );
    }

    // 4. Overflow L2 (> 512 entries) without panicking or returning wrong regex
    for i in 0..600 {
        let pat = format!(r"^overflow_{i}_(\d+)$");
        let r = CompiledRegex::compile(&pat, "").unwrap();
        let hay = format!("overflow_{i}_987");
        let m = r.find_ascii(hay.as_bytes(), 0, false).unwrap();
        assert_eq!((m.start, m.end), (0, hay.len()));
    }

    // 5. Syntax errors must NOT be cached and always return Err
    assert!(CompiledRegex::compile(r"[unterminated", "").is_err());
    assert!(CompiledRegex::compile(r"[unterminated", "").is_err());
    assert!(CompiledRegex::compile(r"abc", "xyz").is_err());
}

#[test]
fn anchored_and_sticky_start_guard_fast_reject_and_eof() {
    // Anchored heading rule: first bytes = {' ', '#'}
    let heading = CompiledRegex::compile(r"^ {0,3}(#{1,6})(?=[ \t\n]|$)(.*)(?:\n+|$)", "").unwrap();
    let mut out = AsciiMatch::empty();
    assert!(!heading.find_ascii_into(b"Plain paragraph text", 0, false, &mut out));
    assert!(!heading.find_ascii_into(b"", 0, false, &mut out));
    assert!(heading.find_ascii_into(b"## Key Highlights\n", 0, false, &mut out));
    assert_eq!(out.get_capture(0), Some((0, 2)));
    assert_eq!(out.get_capture(1), Some((2, 17)));
    // Non-zero start_pos on anchored regex must reject immediately
    assert!(!heading.find_ascii_into(b"## Key Highlights", 1, false, &mut out));

    // Anchored alternation: first bytes = {'h','H','f','F','w','m','x'}
    let url_start = CompiledRegex::compile(
        r"^(?:(?:[hH][tT][tT][pP][sS]?|[fF][tT][pP]):\/\/|www\.[a-zA-Z0-9-]|(?:mailto|xmpp):)",
        "",
    )
    .unwrap();
    assert!(!url_start.find_ascii_into(b"Release Engineering", 0, false, &mut out));
    assert!(url_start.find_ascii_into(b"https://status.example.com", 0, false, &mut out));
    assert!(url_start.find_ascii_into(b"www.example.com", 0, false, &mut out));
    assert!(url_start.find_ascii_into(b"mailto:a@b.com", 0, false, &mut out));

    // Anchored pattern that CAN match empty at EOF (`^[ \t]*$`)
    let blank_line = CompiledRegex::compile(r"^[ \t]*$", "").unwrap();
    assert!(blank_line.find_ascii_into(b"", 0, false, &mut out));
    assert_eq!((out.start, out.end), (0, 0));
    assert!(blank_line.find_ascii_into(b"   \t", 0, false, &mut out));
    assert!(!blank_line.find_ascii_into(b"abc", 0, false, &mut out));

    // Sticky `y` at middle and EOF
    let sticky_pipe = CompiledRegex::compile(r"\|", "y").unwrap();
    assert!(!sticky_pipe.find_ascii_into(b"a|b", 0, true, &mut out));
    assert!(sticky_pipe.find_ascii_into(b"a|b", 1, true, &mut out));
    assert_eq!((out.start, out.end), (1, 2));
    assert!(!sticky_pipe.find_ascii_into(b"a|b", 3, true, &mut out));

    // Multiline `$` at newline vs EOF vs non-newline
    let ml_end = CompiledRegex::compile(r"$", "my").unwrap();
    assert!(!ml_end.find_ascii_into(b"abc\ndef", 0, true, &mut out));
    assert!(ml_end.find_ascii_into(b"abc\ndef", 3, true, &mut out));
    assert_eq!((out.start, out.end), (3, 3));
    assert!(ml_end.find_ascii_into(b"abc\ndef", 7, true, &mut out));
    assert_eq!((out.start, out.end), (7, 7));

    // Lookahead with captures inside & backreference inside lookahead
    let la_cap = CompiledRegex::compile(r"^(?=(a+))a+b", "").unwrap();
    assert!(la_cap.find_ascii_into(b"aaab", 0, false, &mut out));
    assert_eq!((out.start, out.end), (0, 4));
    assert_eq!(out.get_capture(0), Some((0, 3)));

    let la_bref = CompiledRegex::compile(r"^([a-z])(?=\1)", "").unwrap();
    assert!(la_bref.find_ascii_into(b"aa", 0, false, &mut out));
    assert_eq!((out.start, out.end), (0, 1));
    assert_eq!(out.get_capture(0), Some((0, 1)));
    assert!(!la_bref.find_ascii_into(b"ab", 0, false, &mut out));
}

#[test]
fn marked_inline_text_and_block_rules_accuracy() {
    let inline_text = CompiledRegex::compile(
        r"^(?:[A-Za-z0-9.+-]+(?=@)|[^a-zA-Z0-9](?=(?:mailto|xmpp):)|(`+|~+|[^`~])(?:(?=[`~])|(?= {2,}\n)|(?=[a-zA-Z0-9.!#$%&'*+\/=?_`{\|}~-]+@)|[\s\S]*?(?:(?=[\\<!\[`*~_]|\b_|(?<![a-zA-Z])(?:[hH][tT][tT][pP][sS]?|[fF][tT][pP]):\/\/|(?<![^\s*_~(])www\.|$)|[^ ](?= {2,}\n)|[^a-zA-Z0-9](?=(?:mailto|xmpp):)|[^a-zA-Z0-9.!#$%&'*+\/=?_`{\|}~-](?=[a-zA-Z0-9.!#$%&'*+\/=?_`{\|}~-]+@))))",
        "",
    )
    .unwrap();
    let mut out = AsciiMatch::empty();

    let s1 = b"Service `kodra-edge-0` processed **14500** requests";
    assert!(inline_text.find_ascii_into(s1, 0, false, &mut out));
    assert_eq!(&s1[out.start..out.end], b"Service ");

    let s2 = b"See the [architecture guide][arch] and live metrics";
    assert!(inline_text.find_ascii_into(s2, 0, false, &mut out));
    assert_eq!(&s2[out.start..out.end], b"See the ");

    let s3 = b"plain text reaching end of input";
    assert!(inline_text.find_ascii_into(s3, 0, false, &mut out));
    assert_eq!(&s3[out.start..out.end], s3);

    let s4 = b"contact admin@example.com today";
    assert!(inline_text.find_ascii_into(s4, 0, false, &mut out));
    assert_eq!(&s4[out.start..out.end], b"contact ");

    let s5 = b"line break  \nnext line";
    assert!(inline_text.find_ascii_into(s5, 0, false, &mut out));
    assert_eq!(&s5[out.start..out.end], b"line break");

    // Guarded lazy repeats (`RepeatClassLazy` stop-guard + `Split` branch guard)
    let lazy_overlap = CompiledRegex::compile(r"a{2,4}?a", "").unwrap();
    assert!(lazy_overlap.find_ascii_into(b"aaaaaa", 0, false, &mut out));
    assert_eq!((out.start, out.end), (0, 3));

    let lazy_backtrack = CompiledRegex::compile(r".*?bc", "").unwrap();
    assert!(lazy_backtrack.find_ascii_into(b"xxyybzbc", 0, false, &mut out));
    assert_eq!((out.start, out.end), (0, 8));

    let lazy_eof = CompiledRegex::compile(r"[\s\S]*?(?:-->|$)", "").unwrap();
    assert!(lazy_eof.find_ascii_into(b"hello world --> rest", 0, false, &mut out));
    assert_eq!((out.start, out.end), (0, 15));
    assert!(lazy_eof.find_ascii_into(b"no closing comment", 0, false, &mut out));
    assert_eq!((out.start, out.end), (0, 18));

    let lazy_em = CompiledRegex::compile(r"^[^_*]*?__[^_*]*?\*[^_*]*?(?=__)", "").unwrap();
    assert!(lazy_em.find_ascii_into(b"abc__def*ghi__tail", 0, false, &mut out));
    assert_eq!((out.start, out.end), (0, 12));
    assert!(!lazy_em.find_ascii_into(b"abc*def__ghi", 0, false, &mut out));
}

#[test]
fn compute_heavy_literal_cap_digits_fast_path() {
    let re = CompiledRegex::compile(r"\[prio:(\d+)\]", "").unwrap();
    let mut out = AsciiMatch::empty();

    // Exact match on short string
    let s = b"Task #12 [prio:4] alpha-84 beta";
    assert!(re.find_ascii_into(s, 0, false, &mut out));
    assert_eq!((out.start, out.end), (9, 17));
    assert_eq!(out.num_caps, 1);
    assert_eq!(out.get_capture(0), Some((15, 16)));
    assert_eq!(re.find_ascii_bounds(s, 0, false), Some((9, 17)));

    // False prefix followed by real match (must advance search past failed hit!)
    let retry = b"[prio:abc] [prio:99x] [prio:42] end";
    assert!(re.find_ascii_into(retry, 0, false, &mut out));
    assert_eq!(&retry[out.start..out.end], b"[prio:42]");
    assert_eq!(out.get_capture(0), Some((28, 30)));
    assert_eq!(re.find_ascii_bounds(retry, 0, false), Some((22, 31)));

    // No match
    assert!(!re.find_ascii_into(b"Task #12 [prio:nope] alpha", 0, false, &mut out));
    assert_eq!(re.find_ascii_bounds(b"Task #12 [prio:nope] alpha", 0, false), None);

    // Sticky mode must still anchor at start_pos
    assert!(!re.find_ascii_into(s, 0, true, &mut out));
    assert!(re.find_ascii_into(s, 9, true, &mut out));
    assert_eq!((out.start, out.end), (9, 17));
    assert_eq!(out.get_capture(0), Some((15, 16)));

    // Without trailing byte (`/id=(\d+)/`)
    let id_re = CompiledRegex::compile(r"id=(\d+)", "").unwrap();
    let s2 = b"user id=abc then id=12345!";
    assert!(id_re.find_ascii_into(s2, 0, false, &mut out));
    assert_eq!(&s2[out.start..out.end], b"id=12345");
    assert_eq!(out.get_capture(0), Some((20, 25)));
    assert_eq!(id_re.find_ascii_bounds(s2, 0, false), Some((17, 25)));

    // Tracked sandbox step limit still fires on WholeLiteralThenCapDigits
    let prev = set_active_regexp_step_limit(2);
    let many_false = "[prio:x]".repeat(50);
    assert!(!re.find_ascii_into(many_false.as_bytes(), 0, false, &mut out));
    assert_eq!(take_regexp_step_limit_exceeded(), Some(2));
    set_active_regexp_step_limit(prev);
}

#[test]
fn redos_failed_memo_hoisted_no_quadratic_memset_and_no_false_step_limit() {
    use std::time::Instant;

    // 1. `/(a+)+b/` on 20,000 'a's must return false quickly (< 50 ms, zero O(N^2) blowup)
    let re_nested = CompiledRegex::compile(r"(a+)+b", "").unwrap();
    let input_20k = "a".repeat(20_000);
    let t0 = Instant::now();
    assert_eq!(
        re_nested.find_ascii_bounds(input_20k.as_bytes(), 0, false),
        None
    );
    let dt_nested = t0.elapsed();
    assert!(
        dt_nested.as_millis() < 50,
        "/(a+)+b/ on 20k 'a's took {dt_nested:?}, expected < 50ms"
    );

    // 2. NFA-only backtracking regexes (lookahead bypasses ReSharp!) on 20,000 'a's:
    //    previously re-zeroed `failed_memo` on every `match_start` (`O(|code| * len^2)`).
    let re_nfa_loop = CompiledRegex::compile(r"(a+)+(?=b)", "").unwrap();
    let mut out = AsciiMatch::empty();
    let t1 = Instant::now();
    assert!(!re_nfa_loop.find_ascii_into(input_20k.as_bytes(), 0, false, &mut out));
    let dt_nfa_loop = t1.elapsed();
    assert!(
        dt_nfa_loop.as_millis() < 50,
        "/(a+)+(?=b)/ on 20k 'a's took {dt_nfa_loop:?}, expected < 50ms"
    );

    let re_nfa_seq = CompiledRegex::compile(r"a+a+(?=b)", "").unwrap();
    let t2 = Instant::now();
    assert!(!re_nfa_seq.find_ascii_into(input_20k.as_bytes(), 0, false, &mut out));
    let dt_nfa_seq = t2.elapsed();
    assert!(
        dt_nfa_seq.as_millis() < 50,
        "/a+a+(?=b)/ on 20k 'a's took {dt_nfa_seq:?}, expected < 50ms"
    );

    // 3. Soundness check: positive match AFTER heavy backtracking activates memoization!
    let match_after_bt = format!("{}xaaab", "a".repeat(2_000));
    assert!(re_nfa_loop.find_ascii_into(match_after_bt.as_bytes(), 0, false, &mut out));
    assert_eq!((out.start, out.end), (2_001, 2_004));
    assert_eq!(out.get_capture(0), Some((2_001, 2_004)));

    assert!(re_nfa_seq.find_ascii_into(match_after_bt.as_bytes(), 0, false, &mut out));
    assert_eq!((out.start, out.end), (2_001, 2_004));

    // 4. Tight `max_regexp_steps = 100_000` on 60 KB ReDoS inputs:
    //    previously `256.max(len * 2) = 120_000 > bt_limit (100_000)` prevented `failed_memo`
    //    from ever activating, causing false `KODRA_E8005` (`RegExpStepLimit`)!
    let input_60k_loop = format!("{}{}", "x".repeat(59_950), "a".repeat(30));
    let prev = set_active_regexp_step_limit(100_000);
    let _ = take_regexp_step_limit_exceeded();
    assert!(!re_nested.find_ascii_into(input_60k_loop.as_bytes(), 0, false, &mut out));
    assert_eq!(
        take_regexp_step_limit_exceeded(),
        None,
        "/(a+)+b/ on 60 KB ReDoS input with max_regexp_steps=100_000 must memoize without KODRA_E8005"
    );

    // Also test loop-free exponential Cox pattern `a?^22 a+ b` on 60 KB input with tight limit!
    let re_cox = CompiledRegex::compile(&format!("{}a+b", "a?".repeat(22)), "").unwrap();
    let input_60k_cox = format!("{}{}", "x".repeat(59_960), "a".repeat(24));
    assert!(!re_cox.find_ascii_into(input_60k_cox.as_bytes(), 0, false, &mut out));
    assert_eq!(
        take_regexp_step_limit_exceeded(),
        None,
        "Cox ReDoS regex on 60 KB input with max_regexp_steps=100_000 must memoize without KODRA_E8005"
    );
    set_active_regexp_step_limit(prev);
}

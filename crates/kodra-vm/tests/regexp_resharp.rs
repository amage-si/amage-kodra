use std::time::Instant;

use kodra_vm::regexp::{set_active_regexp_step_limit, AsciiMatch, CompiledRegex};

/// Differential oracle: compares `ReSharpEngine` (active when `step_limit == 0`) against the
/// reference bytecode/NFA VM (active when `step_limit != 0`) across `find_ascii_bounds` AND
/// `find_ascii_into` (including dirty buffer reuse) for all start positions and both sticky modes.
fn assert_resharp_parity(pattern: &str, flags: &str, inputs: &[&str]) {
    let re = CompiledRegex::compile(pattern, flags)
        .unwrap_or_else(|e| panic!("failed to compile /{pattern}/{flags}: {e}"));

    for &input in inputs {
        let bytes = input.as_bytes();
        assert!(input.is_ascii(), "ASCII parity helper requires ASCII input");
        let len = bytes.len();
        let mut starts = vec![0usize, len];
        if len >= 1 {
            starts.push(1);
            starts.push(len - 1);
        }
        if len >= 2 {
            starts.push(len / 2);
        }
        if len <= 24 {
            starts.extend(0..=len);
        }
        starts.push(len + 1);
        starts.sort_unstable();
        starts.dedup();

        for &start_pos in &starts {
            for sticky in [false, true] {
                // 1. Run with ReSharpEngine active (`step_limit == 0`)
                set_active_regexp_step_limit(0);
                let rs_bounds = re.find_ascii_bounds(bytes, start_pos, sticky);
                let mut rs_match = AsciiMatch::empty();
                // Dirty the buffer to verify ReSharp resets captures cleanly on reuse
                for slot in &mut rs_match.inline_caps {
                    *slot = (77, 88);
                }
                rs_match.start = 99;
                rs_match.end = 100;
                rs_match.num_caps = 16;
                let rs_ok = re.find_ascii_into(bytes, start_pos, sticky, &mut rs_match);

                // 2. Run with reference bytecode/NFA engine (`step_limit != 0` bypasses ReSharp)
                set_active_regexp_step_limit(5_000_000);
                let ref_bounds = re.find_ascii_bounds(bytes, start_pos, sticky);
                let mut ref_match = AsciiMatch::empty();
                let ref_ok = re.find_ascii_into(bytes, start_pos, sticky, &mut ref_match);
                set_active_regexp_step_limit(0);

                assert_eq!(
                    rs_bounds, ref_bounds,
                    "find_ascii_bounds mismatch for /{pattern}/{flags} on {input:?} start={start_pos} sticky={sticky}"
                );
                assert_eq!(
                    rs_ok, ref_ok,
                    "find_ascii_into matched-bool mismatch for /{pattern}/{flags} on {input:?} start={start_pos} sticky={sticky}"
                );
                if rs_ok {
                    assert_eq!(
                        (rs_match.start, rs_match.end, rs_match.num_caps),
                        (ref_match.start, ref_match.end, ref_match.num_caps),
                        "find_ascii_into span/num_caps mismatch for /{pattern}/{flags} on {input:?} start={start_pos} sticky={sticky}"
                    );
                    for k in 0..ref_match.num_caps {
                        assert_eq!(
                            rs_match.get_capture(k),
                            ref_match.get_capture(k),
                            "capture[{k}] mismatch for /{pattern}/{flags} on {input:?} start={start_pos} sticky={sticky}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn regexp_resharp_lookaheads_positive_negative_and_nested_parity() {
    let cases: &[(&str, &str, &[&str])] = &[
        (r"a(?=b)", "", &["", "a", "ab", "ba", "bab", "aaab", "ac"]),
        (r"a(?!b)", "", &["", "a", "ab", "ac", "ba", "aba", "abab"]),
        (r"(?=a)a", "", &["", "a", "ba", "b"]),
        (r"(?!a)[a-z]", "", &["", "a", "b", "ab", "aa", "aac"]),
        (r"^(?!foo)[a-z]+$", "", &["", "foo", "foobar", "fo", "bar", "f", "fooo"]),
        (r"^(?=foo)[a-z]+$", "", &["", "foo", "foobar", "fo", "bar", "f"]),
        (r"(?=a(?=ab))a", "", &["", "a", "ab", "aab", "xaab"]),
        (r"(?!a(?!b))a", "", &["", "a", "ab", "ac", "xab", "xac"]),
        (r"a(?=b(?!c))", "", &["", "a", "ab", "abc", "abd", "xabd"]),
        (r"a(?=$)", "", &["", "a", "ab", "ba"]),
        (r"a(?!$)", "", &["", "a", "ab", "ba"]),
        (r"a(?=\b)", "", &["", "a", "a ", "ab", "ba", "ba!"]),
        (r"a(?!\b)", "", &["", "a", "a ", "ab", "ba", "ba!"]),
        (r"((?=a)a)+", "", &["", "a", "aaa", "baab"]),
        (r"((?!xy)x)+z", "", &["", "xz", "xxz", "xyz", "xxyz", "z"]),
        (r"((?=xy)x)*y", "", &["", "y", "xy", "xxy", "xz", "xyz"]),
        (r"(?=a)", "", &["", "a", "ba", "bbb", "bbab"]),
        (r"(?!a)", "", &["", "a", "aa", "b", "ab", "ba"]),
        (r"(?=(a))a", "", &["", "a", "ba", "bb"]),
        (r"(?!(a))b", "", &["", "a", "b", "ab", "ba"]),
        (r"a(?=bc)b", "", &["", "a", "ab", "abc", "abd", "xabc"]),
        (r"a(?=.*b)a...c", "", &["", "a123cb", "a1b2c", "axb_c", "a1234"]),
        (
            r#"[<>"']|&(?!(#\d{1,7}|#[Xx][a-fA-F0-9]{1,6}|\w+);)"#,
            "",
            &[
                "",
                "plain ascii text without entities or html",
                "hello <world>",
                "quote \"here\" and 'there'",
                "a &amp; b &lt; c &#123; d &#x1F600; e",
                "a &amp; b &raw c",
                "trailing &amp",
                "trailing &",
                "&#12345678; too many digits",
                "&#x1234567; too many hex",
                "&#x123456; valid hex",
                "xxxxxxxxxxxxxxxx&amp;yyyyyyyyyyyyyyyy&bad!zzzz",
            ],
        ),
        (
            r"^((?![*_])[\s\p{P}\p{S}])",
            "u",
            &["", "*", "_", "!", " ", ".", "~", "a", "(", "[", "-", "a!"],
        ),
        (
            r"(?!\*)(?!~)[\p{P}\p{S}]",
            "u",
            &["", "*", "~", "!", "_", "abc", "abc*def~ghi!jkl"],
        ),
    ];

    for &(pat, flags, inputs) in cases {
        assert_resharp_parity(pat, flags, inputs);
    }
}

#[test]
fn regexp_resharp_leftmost_first_lazy_and_ambiguous_quantifier_parity() {
    let cases: &[(&str, &str, &[&str])] = &[
        (r"a|ab", "", &["", "a", "ab", "bab", "b"]),
        (r"ab|a", "", &["", "a", "ab", "bab", "b"]),
        (r"|a", "", &["", "a", "ba"]),
        (r"a|", "", &["", "a", "ba"]),
        (r"a+?", "", &["", "a", "aaa", "baaa"]),
        (r"a*?", "", &["", "a", "aaa", "b"]),
        (r"a??", "", &["", "a", "aa", "b"]),
        (r"a{1,3}?", "", &["", "a", "aa", "aaaa"]),
        (r"(?:aba?)+", "", &["", "ab", "aba", "abab", "ababa", "ababab"]),
        (r"a+(?:ab)?", "", &["", "a", "aa", "aab", "aaab", "aaaab"]),
        (r"(a|ab)(b|bc)", "", &["", "ab", "abc", "abb", "abbc", "xabbc"]),
        (r"(a|ab)(c|bc)", "", &["", "ac", "abc", "abbc"]),
        (r"(?:a?){2}", "", &["", "a", "aa", "aaa", "b"]),
        (r"(?:a|ab)$", "", &["", "a", "ab", "xab", "xa", "b"]),
        (r"^(?:a|ab)$", "", &["", "a", "ab", "abc", "b"]),
        (r"^.*?x", "", &["", "x", "ax", "axbx", "abc"]),
        (r"^.*x", "", &["", "x", "ax", "axbx", "abc"]),
        (
            r"(?:\s|\/\/.*|\/\*[^]*?\*\/)*",
            "g",
            &[
                "",
                "   abc",
                "/* a */ /* b */ x",
                "// comment\n  /* block */ code",
                "code",
            ],
        ),
    ];

    for &(pat, flags, inputs) in cases {
        assert_resharp_parity(pat, flags, inputs);
    }
}

#[test]
fn regexp_resharp_anchors_sticky_multiline_word_boundary_and_modifiers_parity() {
    let cases: &[(&str, &str, &[&str])] = &[
        (r"^abc", "", &["", "abc", "xabc", "x\nabc", "abcdef"]),
        (r"abc$", "", &["", "abc", "abcx", "abc\nx", "xabc"]),
        (r"^abc$", "", &["", "abc", "abc\n", "\nabc", "abcd"]),
        (r"^abc", "m", &["", "abc", "xabc", "x\nabc", "x\rabc", "x\nabc\ny"]),
        (r"abc$", "m", &["", "abc", "abcx", "abc\nx", "abc\rx", "x\nabc\ny"]),
        (r"^abc$", "m", &["", "abc", "x\nabc\ny", "x\nabcd\ny", "x\r\nabc\r\ny"]),
        (r"\bword\b", "", &["", "word", "a word!", "sword", "words", "foo_word", "word_bar", "123 word 456"]),
        (r"\Bword\B", "", &["", "word", "sword", "words", "swords", "1word2", " word "]),
        (r"\b", "", &["", "a", "!", "a b", "  ", "a!b"]),
        (r"\B", "", &["", "a", "!", "ab", "  ", "a!b"]),
        (r"(?i:abc)def", "", &["abcdef", "ABCdef", "ABCDEF", "abCdef", "xABCdefy"]),
        (r"(?-i:abc)def", "i", &["abcdef", "abcDEF", "ABCdef", "ABCDEF"]),
        (r"(?m:^abc)", "", &["abc", "x\nabc", "xabc"]),
        (r"(?-m:^abc)", "m", &["abc", "x\nabc", "xabc"]),
        (r"(?s:a.b)", "", &["axb", "a\nb", "a\rb", "ab"]),
        (r"(?-s:a.b)", "s", &["axb", "a\nb", "a\rb", "ab"]),
        (r"\r\n?|\n|\u2028|\u2029", "", &["", "abc", "\r", "\n", "\r\n", "a\rb", "a\nb", "a\r\nb"]),
        (r"foo", "y", &["", "foo", "xfoo", "foofoo"]),
        (r" \|", "y", &["", " |", "|", "a | b", " | c | d"]),
    ];

    for &(pat, flags, inputs) in cases {
        assert_resharp_parity(pat, flags, inputs);
    }
}

#[test]
fn regexp_resharp_unicode_props_casefold_and_v_flag_on_ascii_parity() {
    let cases: &[(&str, &str, &[&str])] = &[
        (r"[\p{L}\p{N}]", "u", &["", "!!!", "abc", "123", "---a---", "   9   "]),
        (r"[\p{P}\p{S}]", "u", &["", "abc123", "hello!", "a+b", "  *  ", "foo_bar"]),
        (r"[\s\p{P}\p{S}]", "u", &["", "abc", "abc def", "abc!def"]),
        (r"[^\s\p{P}\p{S}]", "u", &["", " !*+", "  a  ", "0"]),
        (r"^[\p{ASCII}--[0-9]]+$", "v", &["", "abcXYZ_-!", "abc1", "0"]),
        (r"^[\p{ASCII}&&\p{Lu}]+$", "v", &["", "ABC", "ABc", "123"]),
        (r"\P{Ll}", "iu", &["", "a", "A", "1", "abc", "ABC"]),
        (r"\P{Ll}", "iv", &["", "a", "A", "1", "abc", "ABC"]),
        (r"^\w+$", "iu", &["", "ksKS_09", "ks!", "abc"]),
        (r"^\w+$", "iv", &["", "ksKS_09", "ks!", "abc"]),
        (r"\u212A", "iu", &["", "k", "K", "abc", "abKcd", "abkcd"]),
        (r"\u017F", "iu", &["", "s", "S", "abc", "abScd", "abscd"]),
        (r"[\uD800-\uDBFF]", "", &["", "hello", "12345678901234567890"]),
        (r"\p{Script=Greek}", "u", &["", "hello", "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]),
        (r"^[\q{a|b|c}]+$", "v", &["", "abc", "aabbcc", "abcd"]),
    ];

    for &(pat, flags, inputs) in cases {
        assert_resharp_parity(pat, flags, inputs);
    }
}

#[test]
fn regexp_resharp_simd_boundaries_0_to_80_bytes_all_alignments() {
    let patterns: &[(&str, &str)] = &[
        (r"z", ""),
        (r"[zy]", ""),
        (r"[zyx]", ""),
        (r"[^ ]", ""),
        (r"[<>&]", ""),
        (r#"[<>"'&]"#, ""),
        (r"[^ \t\r\n]", ""),
        (r"&#", ""),
        (r"token=tok_\d+", "g"),
        (r"http://", "i"),
        (r"^[A-Z0-9-]+$", ""),
        (r"^[a-z]+$", ""),
        (r"[a-z]{3,}", ""),
        (r"\d", ""),
        (r"\d+", ""),
        (r"^[0-9]+$", ""),
        (r"[\x00-\x7d]", ""),
    ];

    let mut inputs: Vec<String> = Vec::new();
    for len in [0usize, 1, 2, 7, 8, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 65, 79, 80] {
        // Pure filler (spaces, 'a', 'A', '5', '~')
        inputs.push(" ".repeat(len));
        inputs.push("a".repeat(len));
        inputs.push("A".repeat(len));
        inputs.push("5".repeat(len));
        inputs.push("~".repeat(len));
        if len >= 2 {
            // Put target markers at key SIMD boundary offsets
            for pos in [0, 1, 7, 8, 15, 16, 17, 31, 32, 33, 48, 63, 64, len - 1] {
                if pos < len {
                    let mut b = vec![b' '; len];
                    b[pos] = b'z';
                    inputs.push(String::from_utf8(b).unwrap());

                    let mut bd = vec![b'x'; len];
                    bd[pos] = b'7';
                    inputs.push(String::from_utf8(bd).unwrap());

                    let mut bn = vec![b'5'; len];
                    bn[pos] = b'/';
                    inputs.push(String::from_utf8(bn).unwrap());

                    let mut b2 = vec![b'a'; len];
                    b2[pos] = b'&';
                    if pos + 1 < len {
                        b2[pos + 1] = b'#';
                    }
                    inputs.push(String::from_utf8(b2).unwrap());
                }
            }
        }
        if len >= 14 {
            let mut s = "x".repeat(len - 13);
            s.push_str("token=tok_123");
            inputs.push(s);
            let mut s2 = "x".repeat(len - 8);
            s2.push_str("HtTp://a");
            inputs.push(s2);
        }
    }

    let refs: Vec<&str> = inputs.iter().map(|s| s.as_str()).collect();
    for &(pat, flags) in patterns {
        assert_resharp_parity(pat, flags, &refs);
    }
}

#[test]
fn regexp_resharp_realworld_marked_acorn_zod_and_log_parser_parity() {
    let marked_url_start =
        r"^(?:(?:[hH][tT][tT][pP][sS]?|[fF][tT][pP]):\/\/|www\.[a-zA-Z0-9-]|(?:mailto|xmpp):)";
    let marked_num_ref = r"&#(?:(\d{1,7})|[Xx]([A-Fa-f0-9]{1,6}));";
    let marked_em_l =
        r"^(?:\*+(?:((?!\*)(?!~)[\p{P}\p{S}])|([^\s*]))?)|^_+(?:((?!_)(?!~)[\p{P}\p{S}])|([^\s_]))?";
    let marked_lheading = r"^(?! {0,3}(?:[*+-]|\d{1,9}[.)]) |(?: {4}| {0,3}\t)| {0,3}>| {0,3}#{1,6}(?:[ \t\n]|$))((?:.|\n(?![ \t]*\n| {0,3}>))+?)\n {0,3}(=+|-+)[ \t]*(?:\n+|$)";
    let marked_newline = r"^(?:[ \t]*(?:\n|$))+";
    let acorn_keywords = r"^(?:break|case|catch|continue|debugger|default|do|else|finally|for|function|if|return|switch|throw|try|var|while|with|null|true|false|instanceof|typeof|void|delete|new|in|this|const|class|extends|export|import|super)$";
    let zod_email = r"^(?:[A-Za-z0-9_'+\-]+\.)*[A-Za-z0-9_'+\-]*[A-Za-z0-9_+-]@(?:[A-Za-z0-9][A-Za-z0-9\-]*\.)+[A-Za-z]{2,}$";
    let line_re = r#"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z)\s+(\d+\.\d+\.\d+\.\d+)\s+"(GET|POST|PUT|DELETE)\s+(\/[^\s?]+)(\?[^\s"]+)?\s+HTTP\/2"\s+(\d{3})\s+(\d+)ms\s+uid=(u_\d+)$"#;

    assert_resharp_parity(
        marked_url_start,
        "",
        &[
            "",
            "Executive Summary: Service kodra-edge-0",
            "https://status.example.com/cluster/0",
            "HTTP://example.com",
            "ftp://files.example.com",
            "www.example.com",
            "www.!bad",
            "mailto:user@example.com",
            "xmpp:bot@example.com",
            "hello world",
            "http:missing-slashes",
        ],
    );

    assert_resharp_parity(
        marked_num_ref,
        "",
        &[
            "",
            "plain text without entities at all 1234567890",
            "hello &#123; world",
            "hello &#x1F600; world",
            "hello &#XAbCdEf; world",
            "bad &#; and &#x; and &#12345678;",
            "partial &#123 no semi",
        ],
    );

    assert_resharp_parity(
        marked_em_l,
        "u",
        &[
            "",
            "normal text",
            "*italic*",
            "**bold**",
            "*!punct*",
            "*~tilde*",
            "* space",
            "_under_",
            "__double__",
            "_!punct_",
            "_ space",
        ],
    );

    assert_resharp_parity(
        marked_lheading,
        "",
        &[
            "",
            "Regular paragraph\nwith two lines\n",
            "Title Line\n===\n",
            "Subtitle Line\n   ---\n\n",
            "# Not lheading\n===\n",
            "> Quote\n---\n",
            "- list item\n---\n",
            "First\nSecond\n---\n",
            "Para 1\n\nPara 2\n===\n",
        ],
    );

    assert_resharp_parity(
        marked_newline,
        "",
        &[
            "",
            "\n",
            "   \n\t\n# Heading",
            "   ",
            "   hello\n",
            "# Heading\n\n",
            "\n\n\n",
        ],
    );

    assert_resharp_parity(
        acorn_keywords,
        "",
        &[
            "",
            "i",
            "in",
            "instanceof",
            "instance",
            "for",
            "format",
            "const",
            "constructor",
            "return",
            "super",
            "PipelineService_0",
            "execute",
            "async",
            "await",
            "class",
            "export",
            "import",
        ],
    );

    assert_resharp_parity(
        zod_email,
        "",
        &[
            "",
            "User.0@Example-Corp.COM",
            "not-an-email",
            "a@b.co",
            "a..b@c.com",
            ".a@c.com",
            "a.@c.com",
            "a@b.c",
            "user+tag_1@sub.domain-2.org",
        ],
    );

    assert_resharp_parity(
        line_re,
        "",
        &[
            "",
            r#"2026-12-14T12:00:01Z 10.0.0.0 "GET /api/v1/orders/checkout?tenant=0&token=tok_100000 HTTP/2" 200 1ms uid=u_0"#,
            r#"2026-12-14T12:00:01Z 10.0.0.1 "PUT /healthz HTTP/2" 204 5ms uid=u_7"#,
            r#"2026-12-14T12:00:01Z 10.0.0.1 "GET /healthz HTTP/2" 200 5ms uid=u_7x"#,
            "not a log line at all",
        ],
    );
}

#[test]
fn regexp_resharp_linear_time_anti_redos_proof_on_long_non_matches() {
    set_active_regexp_step_limit(0);

    // 1. Classic exponential ReDoS patterns rejected in linear O(n) time via RE# DFA
    let evil1 = CompiledRegex::compile(r"(a+)+b", "").unwrap();
    let evil2 = CompiledRegex::compile(r"(a|aa)+b", "").unwrap();
    let evil3 = CompiledRegex::compile(r"^(?!foo)(?:a|aa)+b$", "").unwrap();
    let evil4 = CompiledRegex::compile(r"a+b", "").unwrap();

    let big_a = format!("{}!", "a".repeat(20_000));
    let t0 = Instant::now();
    assert_eq!(evil1.find_ascii_bounds(big_a.as_bytes(), 0, false), None);
    assert_eq!(evil2.find_ascii_bounds(big_a.as_bytes(), 0, false), None);
    assert_eq!(evil3.find_ascii_bounds(big_a.as_bytes(), 0, false), None);
    assert_eq!(evil4.find_ascii_bounds(big_a.as_bytes(), 0, false), None);
    let mut out = AsciiMatch::empty();
    assert!(!evil1.find_ascii_into(big_a.as_bytes(), 0, false, &mut out));
    assert!(!evil3.find_ascii_into(big_a.as_bytes(), 0, false, &mut out));
    let elapsed_ms = t0.elapsed().as_millis();
    assert!(
        elapsed_ms < 200,
        "RE# linear DFA should reject 20k-byte ReDoS non-matches in <200ms, took {elapsed_ms}ms"
    );

    // 2. Long multi-paragraph markdown without setext underline rejected linearly by lheading
    let lheading = CompiledRegex::compile(
        r"^(?! {0,3}(?:[*+-]|\d{1,9}[.)]) |(?: {4}| {0,3}\t)| {0,3}>| {0,3}#{1,6}(?:[ \t\n]|$))((?:.|\n(?![ \t]*\n| {0,3}>))+?)\n {0,3}(=+|-+)[ \t]*(?:\n+|$)",
        "",
    )
    .unwrap();
    let long_md = "Normal paragraph line with words and numbers 12345\n".repeat(400);
    let t1 = Instant::now();
    assert_eq!(lheading.find_ascii_bounds(long_md.as_bytes(), 0, false), None);
    assert!(!lheading.find_ascii_into(long_md.as_bytes(), 0, false, &mut out));
    let elapsed_md = t1.elapsed().as_millis();
    assert!(
        elapsed_md < 200,
        "RE# lheading rejection on 20kB markdown should take <200ms, took {elapsed_md}ms"
    );
}

#[test]
fn regexp_resharp_modifier_lookahead_and_pair_tail_edge_cases() {
    // 1. Mixed case-sensitivity modifiers must never merge into a single case-mode literal
    assert_resharp_parity(
        r"(?i:a)(?-i:b)",
        "",
        &["", "ab", "Ab", "aB", "AB", "xAb", "xAB", "xxab"],
    );
    assert_resharp_parity(
        r"(?-i:a)(?i:b)",
        "i",
        &["", "ab", "Ab", "aB", "AB", "xaB", "xAb"],
    );

    // 2. Positive lookahead with required literals must NOT falsely require spine order
    assert_resharp_parity(
        r"(?=.*b)a",
        "",
        &["", "a", "b", "ab", "ba", "xxxa_b", "xxxb_a"],
    );
    assert_resharp_parity(
        r"(?=.*z)x.*y",
        "",
        &["", "xyz", "xzy", "zxy", "xy", "zx", "zy", "x___z___y", "x___y___z"],
    );

    // 3. Exhaustive 2-byte SIMD pair scanner tail coverage across lengths 2..=68
    let mut pair_inputs: Vec<String> = Vec::new();
    for len in [2usize, 3, 15, 16, 17, 18, 31, 32, 33, 34, 47, 48, 49, 63, 64, 65, 68] {
        // Pure filler + false leading byte '&' at end
        let mut only_first = vec![b'x'; len];
        only_first[len - 1] = b'&';
        pair_inputs.push(String::from_utf8(only_first).unwrap());

        // Exact match right at the last 2 bytes (len - 2 .. len)
        let mut at_tail = vec![b'x'; len];
        at_tail[len - 2] = b'&';
        at_tail[len - 1] = b'#';
        pair_inputs.push(String::from_utf8(at_tail).unwrap());

        // False '&' earlier + real "&#" right at tail
        if len >= 4 {
            let mut false_then_tail = vec![b'x'; len];
            false_then_tail[0] = b'&';
            false_then_tail[len / 2] = b'&';
            false_then_tail[len - 2] = b'&';
            false_then_tail[len - 1] = b'#';
            pair_inputs.push(String::from_utf8(false_then_tail).unwrap());
        }
    }
    let pair_refs: Vec<&str> = pair_inputs.iter().map(|s| s.as_str()).collect();
    assert_resharp_parity(r"&#", "", &pair_refs);
    assert_resharp_parity(r"&#(?:(\d{1,7})|[Xx]([A-Fa-f0-9]{1,6}));", "", &pair_refs);
    assert_resharp_parity(r"ab", "i", &["x".repeat(33).as_str(), &format!("{}AB", "x".repeat(32)), &format!("{}aB", "x".repeat(63))]);
}

#[test]
fn regexp_resharp_ascii_lookbehind_single_and_fixed_width_parity() {
    // 1. Single-byte, class, fixed-width multi-byte, empty, and non-ASCII lookbehinds
    // (assert_resharp_parity checks ALL start_pos including 0, mid-string, EOF, and sticky /y!)
    let cases: &[(&str, &str, &[&str])] = &[
        (r"(?<=a)b", "", &["", "b", "ab", "aab", "bb", "xab", "ba"]),
        (r"(?<!a)b", "", &["", "b", "ab", "cb", "bb", "aab", "abc"]),
        (r"(?<=a)b", "i", &["", "b", "ab", "Ab", "aB", "AB", "cb"]),
        (r"(?<!a)b", "i", &["", "b", "ab", "Ab", "aB", "AB", "cb"]),
        (r"(?<=[a-z])\d+", "", &["", "123", "a123", "A123", "9a45b6", "z0"]),
        (r"(?<![a-zA-Z])https?:\/\/", "", &["", "http://a", "xhttp://a", " https://a", "9http://a", "Ahttps://b"]),
        (r"(?<![^\s*_~(])www\.", "", &["", "www.a", " www.a", "*www.a", "_www.a", "~www.a", "(www.a", "xwww.a"]),
        (r"(?<!`)`+", "", &["", "`", "``", "a`b", "a``b", "```"]),
        (r"(?<=foo)bar", "", &["", "bar", "foobar", "fobar", "xfoobar", "fooba"]),
        (r"(?<!foo)bar", "", &["", "bar", "foobar", "xbar", "fooxbar", "ooobar"]),
        (r"(?<=\d{4})-", "", &["", "-", "123-", "2026-", "a2026-12-18", "12-3456-78"]),
        (r"(?<=a|b)c", "", &["", "c", "ac", "bc", "dc", "xac", "xbc"]),
        (r"(?<!a|b)c", "", &["", "c", "ac", "bc", "dc", "xac", "xdc"]),
        (r"(?<=)a", "", &["", "a", "ba", "b"]),
        (r"(?<!)a", "", &["", "a", "ba", "b"]),
        (r"(?<=\u00e9)a", "", &["", "a", "ba", "aa"]),
        (r"(?<!\u00e9)a", "", &["", "a", "ba", "aa"]),
        (r"(?<=^)a", "", &["", "a", "ba", "aa"]),
        (r"(?<=foo)(?=bar)bar", "", &["", "bar", "foobar", "foobaz", "xfoobar"]),
    ];
    for &(pat, flags, inputs) in cases {
        assert_resharp_parity(pat, flags, inputs);
    }

    // Explicit sticky /y check with start_pos > 0 where lookbehind MUST inspect bytes[start_pos - 1]
    let re_pos = CompiledRegex::compile(r"(?<=a)b", "y").unwrap();
    let re_neg = CompiledRegex::compile(r"(?<!a)b", "y").unwrap();
    let mut m = AsciiMatch::empty();
    assert!(!re_pos.find_ascii_into(b"b", 0, true, &mut m));
    assert!(re_pos.find_ascii_into(b"ab", 1, true, &mut m));
    assert_eq!((m.start, m.end), (1, 2));
    assert!(re_neg.find_ascii_into(b"b", 0, true, &mut m));
    assert_eq!((m.start, m.end), (0, 1));
    assert!(!re_neg.find_ascii_into(b"ab", 1, true, &mut m));
    assert!(re_neg.find_ascii_into(b"cb", 1, true, &mut m));
    assert_eq!((m.start, m.end), (1, 2));

    // 2. Real-world `marked` `inline.text`, `inline.blockSkip`, and `inline.link` exact patterns
    let marked_inline_text = r#"^(?:[A-Za-z0-9.+-]+(?=@)|[^a-zA-Z0-9](?=(?:mailto|xmpp):)|(`+|~+|[^`~])(?:(?=[`~])|(?= {2,}\n)|(?=[a-zA-Z0-9.!#$%&'*+\/=?_`{\|}~-]+@)|[\s\S]*?(?:(?=[\\<!\[`*~_]|\b_|(?<![a-zA-Z])(?:[hH][tT][tT][pP][sS]?|[fF][tT][pP]):\/\/|(?<![^\s*_~(])www\.|$)|[^ ](?= {2,}\n)|[^a-zA-Z0-9](?=(?:mailto|xmpp):)|[^a-zA-Z0-9.!#$%&'*+\/=?_`{\|}~-](?=[a-zA-Z0-9.!#$%&'*+\/=?_`{\|}~-]+@))))"#;
    let marked_inline_block_skip = r#"\[(?:[^\[\]`]|(?<a>`+)[^`]+\k<a>(?!`))*?\]\((?:\\[\s\S]|[^\\\(\)]|\((?:\\[\s\S]|[^\\\(\)])*\))*\)|(?<!`)()(?<b>`+)[^`]+\k<b>(?!`)|<(?! )(?:[^<>]*?>|(?=[^<>]*<))"#;
    let marked_inline_link = r#"^!?\[((?:\[(?:\[(?:\\[\s\S]|[^\[\]\\])*\]|\\[\s\S]|[^\[\]\\])*\]|\\[\s\S]|`+(?!`)[^`]*?`+(?!`)|``+(?=\])|[^\[\]\\`])*?)\]\([ \t\n]*(<(?:\\.|[^\n<>\\])*>|(?!<)(?:\\[^ \t\n\x00-\x1f]|\\(?=[ \t\n])|[^ \t\n\x00-\x1f\\()]|\((?:\\[^ \t\n\x00-\x1f]|\\(?=[ \t\n])|[^ \t\n\x00-\x1f\\()]|\((?:\\[^ \t\n\x00-\x1f]|\\(?=[ \t\n])|[^ \t\n\x00-\x1f\\()]|\((?:\\[^ \t\n\x00-\x1f]|\\(?=[ \t\n])|[^ \t\n\x00-\x1f\\()])*\))*\))*\))+|(?=\)))(?:(?:[ \t]+(?:\n[ \t]*)?|\n[ \t]*)("(?:\\[\s\S]|[^"\\])*"|'(?:\\[\s\S]|[^'\\])*'|\((?:\\[\s\S]|[^()\\])*\)))?[ \t\n]*\)"#;

    let md_inputs = &[
        "",
        "Plain paragraph with no special tokens at all",
        "Visit https://example.com/docs and www.example.org today",
        "nothttp://fake and xwww.fake stay text",
        "Email user@example.com or mailto:a@b.com right here",
        "Line with hard break  \nnext line",
        "Some *bold* and _italic_ and `code` and [link](https://a.b)",
        "``code span`` and `single` and <span>tag</span> and < not tag",
        "[click `code` here](https://example.com/a(b)c \"Title\") rest",
        "![alt text](<https://example.com/img.png> 'img title')",
        "[empty]() trailing",
        "[unclosed(link",
    ];
    assert_resharp_parity(marked_inline_text, "", md_inputs);
    assert_resharp_parity(marked_inline_block_skip, "g", md_inputs);
    assert_resharp_parity(marked_inline_link, "", md_inputs);
}

#[test]
fn regexp_heap_compiled_cache_invalidation_and_gc_reuse() {
    use kodra_vm::Vm;

    let mut vm = Vm::new();
    let res = vm
        .eval(
            r#"
            // 1. Warm up cached RegExp across exec/test/replace/match/split/search
            const re = /foo(\d+)/g;
            let out = [];
            out.push(re.test("foo12"));
            out.push(re.lastIndex);
            re.lastIndex = 0;
            out.push(re.exec("xxfoo99yy")[1]);
            out.push("a foo1 b foo2".replace(re, "BAR"));
            out.push("a foo1 b foo2".match(re).join(","));
            out.push("xfoo7y".search(re));
            out.push("afoo1bfoo2c".split(re).join("|"));

            // 2. RegExp.prototype.compile must invalidate Heap::regexp_compiled immediately!
            const mutRe = /alpha/;
            out.push(mutRe.test("alpha"));
            out.push(mutRe.test("beta"));
            if (typeof mutRe.compile === "function") {
                mutRe.compile("beta", "i");
                out.push(mutRe.test("alpha"));
                out.push(mutRe.test("BETA"));
                out.push(mutRe.exec("zzBETAqq")[0]);
            } else {
                out.push(false, true, "BETA");
            }
            out.join(";");
            "#,
        )
        .expect("regexp cache eval");
    assert_eq!(
        vm.val_to_rust_string(res),
        "true;5;99;a BAR b BAR;foo1,foo2;1;a|1|b|2|c;true;false;false;true;BETA"
    );

    // 3. Allocate many dead RegExps, run GC to populate `free_regexps`, then allocate new RegExps
    // reusing those exact slots and verify NO stale compiled regex survives reuse!
    let _ = vm
        .eval(
            r#"
            for (let i = 0; i < 128; i++) {
                const tmp = new RegExp("dead_pattern_" + i);
                tmp.test("dead_pattern_" + i);
            }
            "#,
        )
        .expect("alloc dead regexps");
    let stats = vm.collect_garbage();
    assert!(stats.freed_objects > 0);
    let res2 = vm
        .eval(
            r#"
            let ok = 0;
            for (let i = 0; i < 128; i++) {
                const fresh = new RegExp("^live_" + i + "$");
                if (fresh.test("live_" + i) && !fresh.test("dead_pattern_" + i)) ok++;
            }
            ok;
            "#,
        )
        .expect("reuse freed regexp slots");
    assert_eq!(res2.as_int(), Some(128));
}

#[test]
fn array_sort_pure_multi_field_radix_stability_and_edge_cases() {
    use kodra_vm::Vm;

    let mut vm = Vm::new();
    let res = vm
        .eval(
            r#"
            // 1. Multi-field object sort with ties, i32::MIN/MAX, exact-i32 f64, and ES2019 stability
            const rows = [];
            for (let i = 0; i < 120; i++) {
                const u = ((i * 2654435761) >>> 0);
                rows.push({
                    seq: i,
                    p: i % 4 === 0 ? -2147483648 : (i % 4 === 1 ? 2147483647 : (u % 3) - 1),
                    ts: 1700000000 + (i % 7),
                    tag: i % 5,
                });
            }
            function cmpRows(a, b) {
                if (a.p !== b.p) return a.p - b.p;
                if (a.ts !== b.ts) return b.ts - a.ts;
                return a.tag - b.tag;
            }
            const sorted = rows.slice().sort(cmpRows);
            let ok = true;
            for (let i = 1; i < sorted.length; i++) {
                const c = cmpRows(sorted[i - 1], sorted[i]);
                if (c > 0) ok = false;
                // Ties MUST preserve original `seq` order (ES2019 stability)!
                if (c === 0 && sorted[i - 1].seq >= sorted[i].seq) ok = false;
            }

            // 2. `const d = a.k - b.k; if (d !== 0) return d;` tie-breaker form
            const sorted2 = rows.slice().sort((a, b) => {
                const d1 = a.p - b.p;
                if (d1 !== 0) return d1;
                const d2 = b.ts - a.ts;
                if (d2) return d2;
                return a.tag - b.tag;
            });
            for (let i = 0; i < sorted.length; i++) {
                if (sorted[i].seq !== sorted2[i].seq) ok = false;
            }

            // 3. Pure numeric ascending & descending (including i32::MIN/MAX and -0.0 preservation!)
            const nums = [];
            for (let i = 0; i < 80; i++) {
                nums.push(i === 10 ? -2147483648 : i === 20 ? 2147483647 : ((i * 37) % 50) - 25);
            }
            const asc = nums.slice().sort((a, b) => a - b);
            const desc = nums.slice().sort((a, b) => b - a);
            for (let i = 1; i < asc.length; i++) {
                if (asc[i - 1] > asc[i]) ok = false;
                if (desc[i - 1] < desc[i]) ok = false;
            }
            if (asc[0] !== -2147483648 || asc[asc.length - 1] !== 2147483647) ok = false;
            if (desc[0] !== 2147483647 || desc[desc.length - 1] !== -2147483648) ok = false;

            // -0.0 vs +0.0 Object.is stability must NEVER be corrupted!
            const zeros = new Array(40).fill(0);
            zeros[0] = -0;
            zeros[1] = 0;
            zeros[2] = -0;
            zeros.sort((a, b) => a - b);
            if (!Object.is(zeros[0], -0) || !Object.is(zeros[1], 0) || !Object.is(zeros[2], -0)) {
                ok = false;
            }

            // 4. Bailout safety: own getter side effects MUST still run!
            let getterHits = 0;
            const withGetter = [];
            for (let i = 0; i < 40; i++) {
                if (i === 17) {
                    const obj = { k: 0 };
                    Object.defineProperty(obj, "k", {
                        get() { getterHits++; return 5; },
                        enumerable: true,
                        configurable: true,
                    });
                    withGetter.push(obj);
                } else {
                    withGetter.push({ k: 40 - i });
                }
            }
            withGetter.sort((a, b) => a.k - b.k);
            if (getterHits === 0) ok = false;
            for (let i = 1; i < withGetter.length; i++) {
                if (withGetter[i - 1].k > withGetter[i].k) ok = false;
            }

            // 5. Bailout safety: floats, mixed shapes, and throwing comparator unwinding cleanly
            const mixed = [];
            for (let i = 0; i < 40; i++) {
                mixed.push(i % 2 === 0 ? { k: (40 - i) + 0.5 } : { k: 40 - i, extra: i });
            }
            mixed.sort((a, b) => a.k - b.k);
            for (let i = 1; i < mixed.length; i++) {
                if (mixed[i - 1].k > mixed[i].k) ok = false;
            }

            let caught = false;
            let throws = 0;
            try {
                const arr = Array.from({ length: 64 }, (_, i) => 64 - i);
                arr.sort((a, b) => {
                    throws++;
                    if (throws === 20) throw new Error("boom");
                    return a - b;
                });
            } catch (e) {
                caught = e.message === "boom";
            }
            if (!caught) ok = false;

            ok;
            "#,
        )
        .expect("array_sort edge cases eval");
    assert_eq!(res.as_bool(), Some(true));
    assert_eq!(vm.jit_depth, 0, "JitClosureGuard must restore jit_depth to 0 on throw");
    // GC must run cleanly after a thrown sort comparator!
    let _ = vm.collect_garbage();
}

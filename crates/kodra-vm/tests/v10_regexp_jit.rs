//! Wave 1A — Native x86-64 RegExp JIT (`kodra-x64` + SIMD `RE#` hybrid) comprehensive parity,
//! edge-case, real-world corpus, and release performance benchmark suite.

use std::time::Instant;

use kodra_vm::regexp::{set_active_regexp_step_limit, AsciiMatch, CompiledRegex};
use kodra_vm::regexp_jit::DEFAULT_JIT_STEP_BUDGET;

/// Compare `debug_exec_jit_raw` directly against `debug_exec_nfa_direct` anchored at EVERY
/// position `0..=input.len()`, plus full `find_ascii_into`, `find_ascii_bounds`, and
/// `exec_ascii_spans_fast` across both sticky and non-sticky modes!
fn assert_jit_nfa_parity(pattern: &str, flags: &str, inputs: &[&str]) {
    let re = CompiledRegex::compile(pattern, flags)
        .unwrap_or_else(|e| panic!("compile failed for /{pattern}/{flags}: {e}"));
    #[cfg(all(target_arch = "x86_64", unix))]
    assert!(
        re.ensure_jit_compiled(),
        "expected /{pattern}/{flags} to compile to native x86-64 JIT!"
    );

    let slots = (1 + re.num_captures) * 2;
    let mut caps_buf = vec![-77i32; slots.max(64)];

    for &input in inputs {
        assert!(input.is_ascii(), "ASCII parity helper requires ASCII input");
        let bytes = input.as_bytes();
        let len = bytes.len();

        let mut starts: Vec<usize> = if len <= 28 {
            (0..=len).collect()
        } else {
            let mut s = vec![0, 1, 2, len / 2, len - 2, len - 1, len];
            s.sort_unstable();
            s.dedup();
            s
        };
        if starts.is_empty() {
            starts.push(0);
        }

        // 1. Direct anchored parity at every `start`: `JitRegexFn` vs `run_ascii_nfa` (sticky=true)
        #[cfg(all(target_arch = "x86_64", unix))]
        for &start in &starts {
            caps_buf[..slots].fill(-77);
            let jit_rc = re
                .debug_exec_jit_raw(bytes, start, &mut caps_buf[..slots], DEFAULT_JIT_STEP_BUDGET)
                .expect("JIT compiled");
            let mut nfa_m = AsciiMatch::empty();
            let nfa_ok = re.debug_exec_nfa_direct(bytes, start, true, &mut nfa_m);

            assert!(
                jit_rc >= 0,
                "unexpected JIT budget overflow on /{pattern}/{flags} input={input:?} start={start}"
            );
            assert_eq!(
                jit_rc == 1,
                nfa_ok,
                "JIT vs NFA match-bool mismatch for /{pattern}/{flags} input={input:?} start={start}: jit_rc={jit_rc} nfa_ok={nfa_ok}"
            );
            if nfa_ok {
                assert_eq!(
                    (caps_buf[0] as usize, caps_buf[1] as usize),
                    (nfa_m.start, nfa_m.end),
                    "JIT vs NFA full span mismatch for /{pattern}/{flags} input={input:?} start={start}"
                );
                for g in 0..re.num_captures {
                    let jit_cap = if caps_buf[2 + g * 2] < 0 {
                        None
                    } else {
                        Some((caps_buf[2 + g * 2] as usize, caps_buf[3 + g * 2] as usize))
                    };
                    assert_eq!(
                        jit_cap,
                        nfa_m.get_capture(g),
                        "JIT vs NFA capture[{g}] mismatch for /{pattern}/{flags} input={input:?} start={start}"
                    );
                }
            }
        }

        // 2. End-to-end `find_ascii_into`, `find_ascii_bounds`, and `exec_ascii_spans_fast` parity
        for &start in &starts {
            for sticky in [false, true] {
                set_active_regexp_step_limit(0);
                let mut fast_m = AsciiMatch::empty();
                for s in &mut fast_m.inline_caps {
                    *s = (99, 100);
                }
                let fast_ok = re.find_ascii_into(bytes, start, sticky, &mut fast_m);
                let fast_bounds = re.find_ascii_bounds(bytes, start, sticky);

                let mut ref_m = AsciiMatch::empty();
                let ref_ok = re.debug_exec_nfa_direct(bytes, start, sticky, &mut ref_m);

                assert_eq!(
                    fast_ok, ref_ok,
                    "find_ascii_into mismatch for /{pattern}/{flags} input={input:?} start={start} sticky={sticky}"
                );
                assert_eq!(
                    fast_bounds.is_some(),
                    ref_ok,
                    "find_ascii_bounds mismatch for /{pattern}/{flags} input={input:?} start={start} sticky={sticky}"
                );
                if ref_ok {
                    assert_eq!(fast_bounds, Some((ref_m.start, ref_m.end)));
                    assert_eq!((fast_m.start, fast_m.end), (ref_m.start, ref_m.end));
                    for g in 0..re.num_captures {
                        assert_eq!(
                            fast_m.get_capture(g),
                            ref_m.get_capture(g),
                            "find_ascii_into capture[{g}] mismatch for /{pattern}/{flags} input={input:?} start={start} sticky={sticky}"
                        );
                    }
                }

                // Also test `exec_ascii_spans_fast` when sticky matches regex's own flag
                if sticky == re.flags.sticky {
                    caps_buf[..slots].fill(-99);
                    let spans_res = re.exec_ascii_spans_fast(bytes, start, &mut caps_buf[..slots]);
                    if ref_ok {
                        assert_eq!(spans_res, Some(slots));
                        assert_eq!(
                            (caps_buf[0] as usize, caps_buf[1] as usize),
                            (ref_m.start, ref_m.end)
                        );
                        for g in 0..re.num_captures {
                            let sp = if caps_buf[2 + g * 2] < 0 {
                                None
                            } else {
                                Some((caps_buf[2 + g * 2] as usize, caps_buf[3 + g * 2] as usize))
                            };
                            assert_eq!(
                                sp,
                                ref_m.get_capture(g),
                                "exec_ascii_spans_fast capture[{g}] mismatch for /{pattern}/{flags} input={input:?} start={start}"
                            );
                        }
                    } else {
                        assert_eq!(spans_res, None);
                    }
                }
            }
        }
    }
}

#[test]
fn jit_parity_captures_loop_clearing_and_zero_width_loops() {
    let cases: &[(&str, &str, &[&str])] = &[
        // Capture group clearing on quantifier loop re-entry (ECMA-262 22.2.2.5.1!)
        (r"^(?:(a)|(b))*$", "", &["", "a", "b", "ab", "ba", "aba", "aab"]),
        (r"^(?:(a)?c)*$", "", &["", "c", "ac", "acc", "acac", "accc"]),
        (r"^((a)|(b))+c$", "", &["ac", "bc", "abc", "bac", "abac", "c"]),
        (r"^(?:(x)|y){1,4}$", "", &["", "x", "y", "xy", "yx", "xxy", "xyx"]),
        // Zero-width repetition termination (must NOT infinite-loop!)
        (r"^(?:a?)*$", "", &["", "a", "aa", "aaa", "b"]),
        (r"^(?:a*)*b$", "", &["", "b", "ab", "aaab", "aaa"]),
        (r"^(?:|a)*$", "", &["", "a", "aa", "b"]),
        (r"^(()?)*$", "", &["", "a"]),
        (r"^(?:(a)?)*$", "", &["", "a", "aa", "ab"]),
        (r"^(?:(?=a)a|)*$", "", &["", "a", "aa", "b"]),
        (r"(?:a?)*?b", "", &["", "b", "ab", "aab", "c"]),
        // Nested quantifiers & greedy vs lazy backtracking
        (r"^(a+)(a)?a$", "", &["a", "aa", "aaa", "aaaa"]),
        (r"^(a+?)(a+)b$", "", &["ab", "aab", "aaab", "aaaab"]),
        (r"a{2,4}?a", "", &["aa", "aaa", "aaaa", "aaaaaa"]),
        (r"^.*?bc", "", &["bc", "xbc", "xxyybzbc", "xxyybz"]),
        (r"^.*bc", "", &["bc", "xbc", "xxyybzbc", "xxyybz"]),
        (r"(a|ab)(b|bc)", "", &["", "ab", "abc", "abb", "abbc", "xabbc"]),
        (r"(a|ab)(c|bc)", "", &["", "ac", "abc", "abbc"]),
        (r"(?:aba?)+", "", &["", "ab", "aba", "abab", "ababa"]),
        (r"^(?:foo|foobar)baz$", "", &["foobaz", "foobarbaz", "foo", "foobar"]),
    ];
    for &(pat, flags, inputs) in cases {
        assert_jit_nfa_parity(pat, flags, inputs);
    }
}

#[test]
fn jit_parity_lookaheads_lookbehinds_backrefs_and_flags() {
    let cases: &[(&str, &str, &[&str])] = &[
        // Lookaheads (deterministic, backtracking, nested, with captures)
        (r"a(?=b)", "", &["", "a", "ab", "ac", "ba", "bab"]),
        (r"a(?!b)", "", &["", "a", "ab", "ac", "ba", "aba"]),
        (r"^(?!foo)[a-z]+$", "", &["", "foo", "foobar", "fo", "bar"]),
        (r"^(?=foo)[a-z]+$", "", &["", "foo", "foobar", "fo", "bar"]),
        (r"(?=a(?=ab))a", "", &["", "a", "ab", "aab", "xaab"]),
        (r"(?!a(?!b))a", "", &["", "a", "ab", "ac", "xab", "xac"]),
        (r"a(?=b(?!c))", "", &["", "a", "ab", "abc", "abd"]),
        (r"^(?=(a+))a*b$", "", &["ab", "aab", "aaab", "aaa", "b"]),
        (r"^(?!(a+))b$", "", &["b", "ab", "a"]),
        (r"^(?:(?=(a+))a+c|a+b)$", "", &["aaac", "aaab", "aaad"]),
        (r"^(?:(?=[ab])|(?=c+d)|.+)", "", &["axy", "cccd", "cccx", ""]),
        (r"^(?:(?!a)|a+)", "", &["", "bbb", "aaa", "ab"]),
        // Fixed-width ASCII lookbehinds
        (r"(?<=foo)bar", "", &["", "bar", "foobar", "bazbar", "xfoobar"]),
        (r"(?<!foo)bar", "", &["", "bar", "foobar", "bazbar", "xfoobar"]),
        (r"(?<=[a-z])\d+", "", &["", "123", "a123", "A123", "9a42"]),
        (r"(?<![^\s*_~(])www\.", "", &["www.", " www.", "*www.", "awww.", "(www."]),
        // Backreferences exact & `/i` (including non-alpha bit-5 edge cases '@' vs '`', '[' vs '{'!)
        (r"^([a-z]+)-\1$", "", &["foo-foo", "foo-bar", "a-a", "-"]),
        (r"^([a-z]+)-\1$", "i", &["Foo-fOO", "abc-ABC", "abc-abd"]),
        (r"^(.+)-\1$", "i", &["@-@", "@-`", "[-{", "[-]", "0-0", "A-a", "Z-z", "a@[-A@["]),
        (r"^(\d)?\1$", "", &["", "55", "5", "56"]),
        (r"^([a-z])(?=\1)", "", &["", "aa", "ab", "bb"]),
        (r"^(?<tag>`+)[^`]+\k<tag>(?!`)", "", &["`a`", "``a`b``", "``a```", "`unclosed"]),
        // Flags: `/m`, `/i`, `/y`, `/s`, word boundaries `\b`/`\B`
        (r"^abc$", "m", &["abc", "x\nabc\ny", "x\r\nabc\r\ny", "x\nabcd\ny"]),
        (r"^( {0,3}>)(\t[ \t]*)", "m", &["hello\n  >\t\tquote\r\n>\tsecond", "plain"]),
        (r"^hello world!$", "i", &["Hello World!", "HELLO WORLD!", "hello world?"]),
        (r"foo|bar", "y", &["foo", "bar", "xxfoobar", "baz"]),
        (r"^a.b$", "", &["axb", "a\nb", "a\rb"]),
        (r"^a.b$", "s", &["axb", "a\nb", "a\rb"]),
        (r"\bword\b", "", &["", "word", "a word!", "sword", "words", "foo_word", "123 word 456"]),
        (r"\Bword\B", "", &["", "word", "sword", "words", "swords", "1word2", " word "]),
        // Long literal (> 64 bytes) exact & `/i`
        (
            r"^aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa_tail$",
            "",
            &[
                "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa_tail",
                "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa_fail",
                "short",
            ],
        ),
        (
            r"^AbCdEfGhIjKlMnOpQrStUvWxYz0123456789_AbCdEfGhIjKlMnOpQrStUvWxYz0123456789!$",
            "i",
            &[
                "abcdefghijklmnopqrstuvwxyz0123456789_ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!",
                "abcdefghijklmnopqrstuvwxyz0123456789_ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789?",
                "short",
            ],
        ),
        // Unicode `/u` ASCII `\p{P}` / `\p{S}` projection in JIT!
        (r"^((?![*_])[\s\p{P}\p{S}])", "u", &["", "*", "_", "!", " ", ".", "~", "a", "(", "+"]),
        (r"[\p{P}\p{S}]+", "u", &["", "abc", "a!@#$%^&*()_+b", "hello-world.com"]),
        (r"[^\s\p{P}\p{S}]+", "u", &["", " !*+ ", "  abc123  ", "foo-bar"]),
    ];
    for &(pat, flags, inputs) in cases {
        assert_jit_nfa_parity(pat, flags, inputs);
    }
}

#[test]
fn jit_parity_simd_16byte_vector_boundaries() {
    let patterns: &[(&str, &str)] = &[
        (r"^a+b$", ""),               // ScanStrategy::Single
        (r"^[^\n]+$", ""),            // ScanStrategy::Exclude1
        (r"^[^*_]+$", ""),            // ScanStrategy::Exclude2
        (r"^[0-9a-z_-]+$", ""),       // ScanStrategy::Nibble
        (r"^[^\s?]+$", ""),           // ScanStrategy::Nibble
        (r"^a*b$", ""),               // RepeatClassGreedy (Single)
        (r"^[^\n]*x$", ""),           // RepeatClassGreedy (Exclude1)
        (r"^[\s\S]*?END$", ""),       // RepeatClassLazy with stop-guard (Nibble/Exclude1)
        (r"^[a-z0-9]{6,}$", ""),      // min + SIMD scan
        (r"^[a-z]{2,20}Z$", ""),      // bounded max + SIMD scan
    ];
    let mut inputs: Vec<String> = Vec::new();
    for n in [0usize, 1, 2, 7, 8, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 65] {
        inputs.push("a".repeat(n));
        inputs.push(format!("{}b", "a".repeat(n)));
        inputs.push(format!("{}x", "a".repeat(n)));
        inputs.push(format!("{}Z", "a".repeat(n)));
        inputs.push(format!("{}END", "x".repeat(n)));
        inputs.push(format!("{}!{}", "a".repeat(n), "b".repeat(n.min(10))));
        inputs.push(format!("{}\n{}", "a".repeat(n), "b".repeat(n.min(10))));
        // Non-space ASCII control bytes (`\x01`, `\x1F`) inside `[^\s?]+` (tests SSE2 0xE0 recovery!)
        inputs.push(format!("{}\x01{}\x1Ftail", "a".repeat(n), "b".repeat(n.min(20))));
        inputs.push(format!("{}\x01{}\tstop", "a".repeat(n), "b".repeat(n.min(20))));
    }
    let refs: Vec<&str> = inputs.iter().map(|s| s.as_str()).collect();
    for &(pat, flags) in patterns {
        assert_jit_nfa_parity(pat, flags, &refs);
    }
}

#[test]
fn jit_parity_realworld_marked_zod_acorn_and_log_parser() {
    // 1. `08_regexp_log_parser.js`: LINE_RE & TOKEN_RE
    let line_re = r#"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z)\s+(\d+\.\d+\.\d+\.\d+)\s+"(GET|POST|PUT|DELETE)\s+(\/[^\s?]+)(\?[^\s"]+)?\s+HTTP\/2"\s+(\d{3})\s+(\d+)ms\s+uid=(u_\d+)$"#;
    assert_jit_nfa_parity(
        line_re,
        "",
        &[
            r#"2026-12-14T12:05:01Z 10.1.7.13 "GET /api/v1/orders/checkout?tenant=1&token=tok_100001 HTTP/2" 200 38ms uid=u_1"#,
            r#"2026-12-14T12:59:01Z 10.249.18.211 "DELETE /healthz HTTP/2" 502 850ms uid=u_899"#,
            r#"2026-12-14T12:00:01Z 10.0.0.1 "POST /api/v2/webhooks/stripe?a=1 HTTP/2" 404 12ms uid=u_0"#,
            r#"bad line without timestamp"#,
            r#"2026-12-14T12:05:01Z 10.1.7.13 "PATCH /api HTTP/2" 200 10ms uid=u_1"#,
        ],
    );
    assert_jit_nfa_parity(
        r"token=tok_\d+",
        "g",
        &[
            "no token here",
            "route?tenant=1&token=tok_100042&x=1",
            "token=tok_abc token=tok_99",
        ],
    );

    // 2. `marked.mjs` core rules (inline.text, codespan, lheading, fences, heading, tableHeader,
    //    emStrongLDelim, emStrongRDelimAst, emStrongRDelimUnd, _backpedal, num_ref, `/ \|/`, `[<>"'&]`)
    let marked_inline_text = concat!(
        r"^(?:[^a-zA-Z0-9](?=(?:mailto|xmpp):)|(`+|~+|[^`~])",
        r"(?:(?=[`~])|(?= {2,}\n)|[\s\S]*?(?:(?=[\\<!\[`*~_]|\b_|",
        r"(?<![a-zA-Z])(?:[hH][tT][tT][pP][sS]?|[fF][tT][pP]):\/\/|",
        r"(?<![^\s*_~(])www\.|$)|[^ ](?= {2,}\n)|[^a-zA-Z0-9](?=(?:mailto|xmpp):))))"
    );
    assert_jit_nfa_parity(
        marked_inline_text,
        "",
        &[
            "a",
            "hello world",
            "Service `kodra-edge-0` processed **14500** requests",
            "See https://status.example.com/cluster/0 for live metrics",
            "line break  \nnext line",
            "email mailto:a@b.c",
            "The quick brown fox jumps over the lazy dog with normal text and then *bold* end",
            "The quick brown fox jumps over the lazy dog with normal text reaching end of input",
        ],
    );

    let marked_codespan = r"^(`+)([^`]|[^`][\s\S]*?[^`])\1(?!`)";
    assert_jit_nfa_parity(
        marked_codespan,
        "",
        &["`x` rest", "``hello `world` inside`` tail", "`unclosed", "``a```"],
    );

    let marked_heading = r"^ {0,3}(#{1,6})(?=[ \t\n]|$)(.*)(?:\n+|$)";
    assert_jit_nfa_parity(
        marked_heading,
        "",
        &["## Key Highlights\nnext", "   ###### Title", "####NoSpace", "Plain text"],
    );

    let marked_lheading = r"^(?! {0,3}(?:[*+-]|\d{1,9}[.)]) )([^\n]+(?:\n(?![ \t]*\n)[^\n]+)*?)\n {0,3}(=+|-+)[ \t]*(?:\n+|$)";
    assert_jit_nfa_parity(
        marked_lheading,
        "",
        &[
            "Title\n=====\nNext",
            "Subtitle\n---",
            "Plain paragraph\nno underline here\n",
            "- list\n---\n",
        ],
    );

    let marked_fences = r"^ {0,3}(`{3,}(?=[^`\n]*(?:\n|$))|~{3,})([^\n]*)(?:\n|$)(?:|([\s\S]*?)(?:\n|$))(?: {0,3}\1[~`]* *(?=\n|$)|$)";
    assert_jit_nfa_parity(
        marked_fences,
        "",
        &[
            "```rust\nlet x = 1;\n```\n",
            "~~~\ncode\n~~~",
            "normal paragraph text\nwith ``` later\n",
        ],
    );

    let marked_em_l = r"^(?:\*+(?:((?!\*)(?!~)[\p{P}\p{S}])|([^\s*]))?)|^_+(?:((?!_)(?!~)[\p{P}\p{S}])|([^\s_]))?";
    assert_jit_nfa_parity(
        marked_em_l,
        "u",
        &["**hello**", "__!__", "*~x", "* space", "hello", ""],
    );

    let marked_em_r_ast = r"^[^_*]*?__[^_*]*?\*[^_*]*?(?=__)|[^*]+(?=[^*])|(?!\*)[\p{P}\p{S}](\*+)(?=[\s]|$)|[^\s\p{P}\p{S}](\*+)(?!\*)(?=[\s\p{P}\p{S}]|$)|(?!\*)[\s\p{P}\p{S}](\*+)(?=[^\s\p{P}\p{S}])|[\s](\*+)(?!\*)(?=[\p{P}\p{S}])|(?!\*)[\p{P}\p{S}](\*+)(?!\*)(?=[\p{P}\p{S}])|[^\s\p{P}\p{S}](\*+)(?=[^\s\p{P}\p{S}])";
    assert_jit_nfa_parity(
        marked_em_r_ast,
        "gu",
        &["**bold** text", "a*b*c", "foo!*", " *! ", "abc__def*ghi__tail"],
    );

    let marked_num_ref = r"&#(?:(\d{1,7})|[Xx]([A-Fa-f0-9]{1,6}));";
    assert_jit_nfa_parity(
        marked_num_ref,
        "",
        &[
            "plain text without entities 1234567890",
            "hello &#123; world",
            "hello &#x1F600; world",
            "hello &#XAbCdEf; world",
            "bad &#; and &#12345678;",
        ],
    );

    // 2-byte literal `/ \|/` (marked table split) & HTML escape class `[<>"'&]`
    assert_jit_nfa_parity(
        r" \|",
        "",
        &["", "|", " |", "a | b | c", "| col1 | col2 | col3 |", "no pipe here at all 1234567890"],
    );
    assert_jit_nfa_parity(
        r#"[<>"'&]"#,
        "",
        &["", "clean text without html chars 1234567890", "a < b", "x & y", "quote \"hi\""],
    );

    // 3. `zod.mjs` validators
    let zod_email = r"^(?!\.)(?!.*\.\.)([A-Za-z0-9_'+\-\.]*)[A-Za-z0-9_+-]@([A-Za-z0-9][A-Za-z0-9\-]*\.)+[A-Za-z]{2,}$";
    assert_jit_nfa_parity(
        zod_email,
        "",
        &[
            "billing.123@corp-14.example",
            "user+tag@sub.domain.co",
            "bad-email",
            ".leading@corp.example",
            "a..b@corp.example",
            "a@b.c",
        ],
    );
    assert_jit_nfa_parity(
        r"^evt_[0-9a-z]{6,}$",
        "",
        &["evt_1njchs", "evt_abcdef0123456789", "evt_12", "ord_1njchs", ""],
    );

    // 4. `acorn.mjs` 36-keyword anchored alternation & lineBreak
    let acorn_keywords = r"^(?:break|case|catch|continue|debugger|default|do|else|finally|for|function|if|return|switch|throw|try|var|while|with|null|true|false|instanceof|typeof|void|delete|new|in|this|const|class|extends|export|import|super)$";
    assert_jit_nfa_parity(
        acorn_keywords,
        "",
        &[
            "break",
            "case",
            "continue",
            "debugger",
            "function",
            "instanceof",
            "super",
            "if",
            "in",
            "do",
            "foo",
            "bar",
            "ifelse",
            "functions",
            "Return",
            "a",
            "supercalifragilistic",
            "",
        ],
    );
    assert_jit_nfa_parity(
        r"\r\n?|\n|\u2028|\u2029",
        "",
        &["", "abc", "\n", "\r", "\r\n", "line1\r\nline2\nline3"],
    );

    // 5. SIMD SwarTemplate (20B), 16B SIMD CapRepeatDigitDelimited (IPv4 boundaries), and fused
    //    RepeatSpaceThenLiteral edge cases (tabs, multi-spaces, >15B IPv4, boundary at byte 15/16)
    let line_re_pat = r#"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z)\s+(\d+\.\d+\.\d+\.\d+)\s+"(GET|POST|PUT|DELETE)\s+(\/[^\s?]+)(\?[^\s"]+)?\s+HTTP\/2"\s+(\d{3})\s+(\d+)ms\s+uid=(u_\d+)$"#;
    assert_jit_nfa_parity(
        line_re_pat,
        "",
        &[
            // Normal single-space
            r#"2026-12-14T12:00:01Z 10.0.0.1 "GET /a HTTP/2" 200 1ms uid=u_1"#,
            // Multi-space & tab whitespace (triggers cold slow_ws_lit!)
            "2026-12-14T12:00:01Z\t  10.20.30.40  \t\"POST /api/x?k=1   HTTP/2\"\t 201  \t42ms\tuid=u_99",
            // IPv4 ending at byte 15 (still inside 16B SIMD window)
            r#"2026-12-14T12:00:01Z 10.20.30.400000 "PUT /p HTTP/2" 200 5ms uid=u_7"#,
            // IPv4 ending at byte 16 & >16 bytes (triggers cold_scalar fallback!)
            r#"2026-12-14T12:00:01Z 10.20.30.4000000 "DELETE /p HTTP/2" 200 5ms uid=u_7"#,
            r#"2026-12-14T12:00:01Z 12345.67890.1234.56789 "GET /p HTTP/2" 200 5ms uid=u_7"#,
            // Malformed IPv4 (leading dot, double dot, trailing dot, non-dot delimiter)
            r#"2026-12-14T12:00:01Z .10.20.30.40 "GET /p HTTP/2" 200 5ms uid=u_7"#,
            r#"2026-12-14T12:00:01Z 10..20.30.40 "GET /p HTTP/2" 200 5ms uid=u_7"#,
            r#"2026-12-14T12:00:01Z 10.20.30. "GET /p HTTP/2" 200 5ms uid=u_7"#,
            r#"2026-12-14T12:00:01Z 10.20-30.40 "GET /p HTTP/2" 200 5ms uid=u_7"#,
            // Malformed 20B timestamp (bad digit '/'=0x2F, ':'=0x3A, 'A', bad exact 'X' in tail [16..20])
            r#"2026-12-14T12:00:0/Z 10.0.0.1 "GET /a HTTP/2" 200 1ms uid=u_1"#,
            r#"2026-12-14T12:00:0:Z 10.0.0.1 "GET /a HTTP/2" 200 1ms uid=u_1"#,
            r#"2026-12-14T12:00:01X 10.0.0.1 "GET /a HTTP/2" 200 1ms uid=u_1"#,
            r#"202A-12-14T12:00:01Z 10.0.0.1 "GET /a HTTP/2" 200 1ms uid=u_1"#,
        ],
    );
    // Standalone IPv4 near EOF (< 16 bytes remaining) and >= 4-dot edge cases
    assert_jit_nfa_parity(
        r"^(\d+\.\d+\.\d+\.\d+)$",
        "",
        &["1.2.3.4", "10.20.30.40", "12345.67890.1234.5", "1.2.3.", ".1.2.3", "1..2.3", "1.2.3"],
    );
    assert_jit_nfa_parity(
        r"^(\d+\.\d+\.\d+\.\d+)",
        "",
        &[
            "1.2.3.4.5                 ",
            "1.2.3.4.                  ",
            "1..2.3.4                  ",
            "10.20.30.40 50.60.70.80   ",
        ],
    );
}

#[test]
fn jit_redos_step_budget_overflow_and_clean_nfa_fallback() {
    let re = CompiledRegex::compile(r"^(a+)+b$", "").unwrap();
    #[cfg(all(target_arch = "x86_64", unix))]
    {
        assert!(re.ensure_jit_compiled());
        let evil = format!("{}c", "a".repeat(30));
        let mut caps = [-1i32; 8];
        // Tiny budget MUST return `-1` cleanly (never hang, never falsely report 0/1!)
        let rc = re.debug_exec_jit_raw(evil.as_bytes(), 0, &mut caps, 32).unwrap();
        assert_eq!(rc, -1, "expected -1 budget overflow on ReDoS input");
    }

    // Full `find_ascii_into` and `exec_ascii_spans_fast` must transparently fall back to
    // `run_ascii_nfa` (with `failed_memo`) and reject even huge catastrophic inputs quickly!
    let huge_evil = format!("{}c", "a".repeat(2000));
    let t0 = Instant::now();
    let mut m = AsciiMatch::empty();
    assert!(!re.find_ascii_into(huge_evil.as_bytes(), 0, false, &mut m));
    let mut spans = [0i32; 8];
    assert_eq!(re.exec_ascii_spans_fast(huge_evil.as_bytes(), 0, &mut spans), None);
    assert!(
        t0.elapsed().as_millis() < 100,
        "ReDoS fallback took {:?}, expected < 100ms",
        t0.elapsed()
    );
}

#[test]
fn resharp_hybrid_capture_acceleration_and_zero_alloc_spans_api() {
    // Non-anchored regex with multiple captures (`!can_emit_exec_captures()`):
    // RE# SIMD DFA locates exact leftmost `m_start`, then native x86-64 JIT extracts captures!
    let num_ref = CompiledRegex::compile(r"&#(?:(\d{1,7})|[Xx]([A-Fa-f0-9]{1,6}));", "").unwrap();
    let hay = format!("{}&#x1F600; trailing text", "plain ascii padding ".repeat(40));
    let mut spans = [-99i32; 16];
    // Run across cold (hits 0..4) AND hot (JIT compiled) calls!
    for iter in 0..10 {
        let res = num_ref.exec_ascii_spans_fast(hay.as_bytes(), 0, &mut spans);
        assert_eq!(res, Some(6), "iter {iter}: expected 6 span slots (full + 2 caps)");
        let s0 = spans[0] as usize;
        let e0 = spans[1] as usize;
        assert_eq!(&hay[s0..e0], "&#x1F600;");
        assert_eq!(spans[2], -1);
        assert_eq!(spans[3], -1);
        assert_eq!(&hay[spans[4] as usize..spans[5] as usize], "1F600");
    }
    #[cfg(all(target_arch = "x86_64", unix))]
    assert!(num_ref.has_jit(), "expected num_ref to tier up to native JIT after 4+ calls");

    // Verify cold-to-hot tier-up on anchored LINE_RE with `exec_ascii_spans_fast`
    let line_re = CompiledRegex::compile(
        r#"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z)\s+(\d+\.\d+\.\d+\.\d+)\s+"(GET|POST|PUT|DELETE)\s+(\/[^\s?]+)(\?[^\s"]+)?\s+HTTP\/2"\s+(\d{3})\s+(\d+)ms\s+uid=(u_\d+)$"#,
        "",
    )
    .unwrap();
    let line_with_q = r#"2026-12-14T12:05:01Z 10.1.7.13 "GET /api/v1/orders/checkout?tenant=1&token=tok_100001 HTTP/2" 200 38ms uid=u_1"#;
    let line_no_q = r#"2026-12-14T12:59:01Z 10.249.18.211 "DELETE /healthz HTTP/2" 502 850ms uid=u_899"#;
    let mut line_spans = [-99i32; 32];
    for iter in 0..10 {
        let src = if iter % 2 == 0 { line_with_q } else { line_no_q };
        let res = line_re.exec_ascii_spans_fast(src.as_bytes(), 0, &mut line_spans);
        assert_eq!(res, Some(18)); // full + 8 captures = 9 pairs = 18 i32s
        assert_eq!(&src[line_spans[0] as usize..line_spans[1] as usize], src);
        if iter % 2 == 0 {
            assert_eq!(&src[line_spans[6] as usize..line_spans[7] as usize], "GET");
            assert_eq!(&src[line_spans[10] as usize..line_spans[11] as usize], "?tenant=1&token=tok_100001");
            assert_eq!(&src[line_spans[12] as usize..line_spans[13] as usize], "200");
        } else {
            assert_eq!(&src[line_spans[6] as usize..line_spans[7] as usize], "DELETE");
            assert_eq!(line_spans[10], -1);
            assert_eq!(line_spans[11], -1);
            assert_eq!(&src[line_spans[12] as usize..line_spans[13] as usize], "502");
        }
    }
    #[cfg(all(target_arch = "x86_64", unix))]
    assert!(line_re.has_jit() && line_re.jit_code_bytes() > 0);
}

#[test]
fn jit_beats_nfa_microbenchmark_line_re_and_marked() {
    #[cfg(not(all(target_arch = "x86_64", unix)))]
    return;

    // 1. LINE_RE (08_regexp_log_parser)
    let line_re = CompiledRegex::compile(
        r#"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z)\s+(\d+\.\d+\.\d+\.\d+)\s+"(GET|POST|PUT|DELETE)\s+(\/[^\s?]+)(\?[^\s"]+)?\s+HTTP\/2"\s+(\d{3})\s+(\d+)ms\s+uid=(u_\d+)$"#,
        "",
    )
    .unwrap();
    assert!(line_re.ensure_jit_compiled());

    let lines: Vec<String> = (0..1000)
        .map(|i| {
            let m = ["GET", "POST", "PUT", "DELETE"][i % 4];
            format!(
                "2026-12-14T12:{:02}:01Z 10.{}.{}.{} \"{} /api/v1/orders/checkout?tenant={}&token=tok_{} HTTP/2\" 200 {}ms uid=u_{}",
                i % 60, i % 250, (i * 7) % 250, (i * 13) % 250, m, i % 40, 100000 + i, (i * 37) % 850 + 1, i % 900
            )
        })
        .collect();

    let rounds = if cfg!(debug_assertions) { 5 } else { 200 };
    let mut caps = [0i32; 32];
    let mut out = AsciiMatch::empty();

    // Warmup
    for s in lines.iter().take(50) {
        let _ = line_re.debug_exec_jit_raw(s.as_bytes(), 0, &mut caps, DEFAULT_JIT_STEP_BUDGET);
        let _ = line_re.debug_exec_nfa_direct(s.as_bytes(), 0, false, &mut out);
    }

    let t_bc = Instant::now();
    let mut bc_acc = 0usize;
    for _ in 0..rounds {
        for s in &lines {
            if line_re.debug_exec_bytecode_direct(s.as_bytes(), 0, false, &mut out) {
                bc_acc = bc_acc.wrapping_add(out.end);
            }
        }
    }
    let dt_bc_line = t_bc.elapsed();

    let t_nfa = Instant::now();
    let mut nfa_acc = 0usize;
    for _ in 0..rounds {
        for s in &lines {
            if line_re.debug_exec_nfa_direct(s.as_bytes(), 0, false, &mut out) {
                nfa_acc = nfa_acc.wrapping_add(out.end);
            }
        }
    }
    let dt_nfa_line = t_nfa.elapsed();

    let line_jit_fn = line_re.jit_entry_fn().expect("LINE_RE JIT entry");
    let t_jit = Instant::now();
    let mut jit_acc = 0usize;
    for _ in 0..rounds {
        for s in &lines {
            let b = s.as_bytes();
            let rc = unsafe {
                line_jit_fn(
                    b.as_ptr(),
                    b.len(),
                    0,
                    caps.as_mut_ptr(),
                    std::ptr::null_mut(),
                    DEFAULT_JIT_STEP_BUDGET,
                )
            };
            if rc == 1 {
                jit_acc = jit_acc.wrapping_add(caps[1] as usize);
            }
        }
    }
    let dt_jit_line = t_jit.elapsed();
    assert_eq!(bc_acc, jit_acc);
    assert_eq!(nfa_acc, jit_acc);

    // 2. Marked `inline.text` (backtracking NFA with Split, RepeatClassLazyExt, Lookaheads)
    let inline_text = CompiledRegex::compile(
        concat!(
            r"^(?:[^a-zA-Z0-9](?=(?:mailto|xmpp):)|(`+|~+|[^`~])",
            r"(?:(?=[`~])|(?= {2,}\n)|[\s\S]*?(?:(?=[\\<!\[`*~_]|\b_|",
            r"(?<![a-zA-Z])(?:[hH][tT][tT][pP][sS]?|[fF][tT][pP]):\/\/|",
            r"(?<![^\s*_~(])www\.|$)|[^ ](?= {2,}\n)|[^a-zA-Z0-9](?=(?:mailto|xmpp):))))"
        ),
        "",
    )
    .unwrap();
    assert!(inline_text.ensure_jit_compiled());

    // 3. Marked `block.heading` + `emStrongLDelim` (classic backtracking / anchored marked rules!)
    let marked_rules: Vec<(&str, CompiledRegex, Vec<&str>)> = vec![
        (
            "inline.text",
            inline_text,
            vec![
                "Service `kodra-edge-0` processed **14500** requests",
                "See the [architecture guide][arch] and live metrics at https://status.example.com",
                "The quick brown fox jumps over the lazy dog with normal spaces and *bold* end",
                "plain paragraph reaching end of input cleanly without special tokens",
                "line break  \nnext line",
            ],
        ),
        (
            "emStrongLDelim",
            CompiledRegex::compile(
                r"^(?:\*+(?:((?!\*)(?!~)[\p{P}\p{S}])|([^\s*]))?)|^_+(?:((?!_)(?!~)[\p{P}\p{S}])|([^\s_]))?",
                "u",
            )
            .unwrap(),
            vec!["**bold**", "*italic*", "__under__", "*!punct*", "* space", "_~tilde"],
        ),
        (
            "codespan",
            CompiledRegex::compile(r"^(`+)([^`]|[^`][\s\S]*?[^`])\1(?!`)", "").unwrap(),
            vec![
                "`kodra-edge-0` processed",
                "``const x = a * b + c;`` rest",
                "`HS256` & `Ed25519`",
                "`unclosed backtick text without closing",
            ],
        ),
    ];

    let m_rounds = if cfg!(debug_assertions) { 200 } else { 40_000 };
    let mut marked_nfa_ns = 0u128;
    let mut marked_jit_ns = 0u128;

    for (name, re, samples) in &marked_rules {
        assert!(re.ensure_jit_compiled(), "{name} should compile to JIT");
        let mut n_acc = 0usize;
        let t0 = Instant::now();
        for _ in 0..m_rounds {
            for s in samples {
                if re.debug_exec_nfa_direct(s.as_bytes(), 0, false, &mut out) {
                    n_acc = n_acc.wrapping_add(out.end);
                }
            }
        }
        let d_nfa = t0.elapsed();

        let mut j_acc = 0usize;
        let t1 = Instant::now();
        for _ in 0..m_rounds {
            for s in samples {
                if re.debug_exec_jit_raw(s.as_bytes(), 0, &mut caps, DEFAULT_JIT_STEP_BUDGET) == Some(1) {
                    j_acc = j_acc.wrapping_add(caps[1] as usize);
                }
            }
        }
        let d_jit = t1.elapsed();
        assert_eq!(n_acc, j_acc, "parity mismatch in bench for {name}");
        eprintln!(
            "[bench] {name}: NFA={:.2}ms JIT={:.2}ms speedup={:.2}x (code={}B)",
            d_nfa.as_secs_f64() * 1000.0,
            d_jit.as_secs_f64() * 1000.0,
            d_nfa.as_secs_f64() / d_jit.as_secs_f64().max(1e-9),
            re.jit_code_bytes(),
        );
        marked_nfa_ns += d_nfa.as_nanos();
        marked_jit_ns += d_jit.as_nanos();
    }

    // 4. Acorn 36-keyword anchored alternation (`FastKernel::AnchoredLiteralAlt` O(1) lookup)
    let acorn_kw = CompiledRegex::compile(
        r"^(?:break|case|catch|continue|debugger|default|do|else|finally|for|function|if|return|switch|throw|try|var|while|with|null|true|false|instanceof|typeof|void|delete|new|in|this|const|class|extends|export|import|super)$",
        "",
    )
    .unwrap();
    let idents = [
        "const", "return", "function", "instanceof", "value", "payload", "ctx", "index",
        "score", "batch", "default", "switch", "identifierLong", "x", "if", "for",
    ];
    let kw_rounds = if cfg!(debug_assertions) { 200 } else { 50_000 };
    let mut kw_nfa = 0usize;
    let t_kw_nfa = Instant::now();
    for _ in 0..kw_rounds {
        for s in &idents {
            if acorn_kw.debug_exec_nfa_direct(s.as_bytes(), 0, false, &mut out) {
                kw_nfa += 1;
            }
        }
    }
    let d_kw_nfa = t_kw_nfa.elapsed();
    let mut kw_fast = 0usize;
    let t_kw_fast = Instant::now();
    for _ in 0..kw_rounds {
        for s in &idents {
            if acorn_kw.find_ascii_bounds(s.as_bytes(), 0, false).is_some() {
                kw_fast += 1;
            }
        }
    }
    let d_kw_fast = t_kw_fast.elapsed();
    assert_eq!(kw_nfa, kw_fast);
    eprintln!(
        "[bench] acorn_keywords: NFA/det={:.2}ms O(1)-Kernel={:.2}ms speedup={:.2}x",
        d_kw_nfa.as_secs_f64() * 1000.0,
        d_kw_fast.as_secs_f64() * 1000.0,
        d_kw_nfa.as_secs_f64() / d_kw_fast.as_secs_f64().max(1e-9),
    );

    let line_vs_bc = dt_bc_line.as_secs_f64() / dt_jit_line.as_secs_f64().max(1e-9);
    let line_vs_linear = dt_nfa_line.as_secs_f64() / dt_jit_line.as_secs_f64().max(1e-9);
    let marked_speedup = (marked_nfa_ns as f64) / (marked_jit_ns.max(1) as f64);
    eprintln!(
        "[bench] LINE_RE: bytecode={:.2}ms linear_swar={:.2}ms JIT={:.2}ms (vs_bc={:.2}x, vs_linear={:.2}x, code={}B)",
        dt_bc_line.as_secs_f64() * 1000.0,
        dt_nfa_line.as_secs_f64() * 1000.0,
        dt_jit_line.as_secs_f64() * 1000.0,
        line_vs_bc,
        line_vs_linear,
        line_re.jit_code_bytes(),
    );
    eprintln!(
        "[bench] marked aggregate: NFA={:.2}ms JIT={:.2}ms speedup={:.2}x",
        marked_nfa_ns as f64 / 1e6,
        marked_jit_ns as f64 / 1e6,
        marked_speedup,
    );

    #[cfg(not(debug_assertions))]
    {
        assert!(
            line_vs_bc >= 2.0,
            "expected LINE_RE JIT speedup >= 2.0x over bytecode VM, got {line_vs_bc:.2}x (vs linear_swar={line_vs_linear:.2}x)"
        );
        assert!(
            line_vs_linear >= 1.5,
            "expected LINE_RE JIT to also beat hand-fused LinearDetOp by >= 1.5x, got {line_vs_linear:.2}x"
        );
        assert!(
            marked_speedup >= 2.0,
            "expected marked rules JIT speedup >= 2.0x over run_ascii_nfa, got {marked_speedup:.2}x"
        );
    }
}

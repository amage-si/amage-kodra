//! Wave 8.2B — `RE#` / NFA RegExp Turbo comprehensive correctness & stress tests.

use kodra_vm::regexp::{AsciiMatch, CompiledRegex};

fn exec_ascii<'a>(
    pat: &str,
    flags: &str,
    input: &'a str,
    start: usize,
) -> Option<(&'a str, Vec<Option<&'a str>>)> {
    let re = CompiledRegex::compile(pat, flags).expect("compile failed");
    let mut m = AsciiMatch::empty();
    let sticky = re.flags.sticky;
    if !re.find_ascii_into(input.as_bytes(), start, sticky, &mut m) {
        return None;
    }
    let full = &input[m.start..m.end];
    let mut caps = Vec::with_capacity(m.num_caps);
    for i in 0..m.num_caps {
        caps.push(m.get_capture(i).map(|(s, e)| &input[s..e]));
    }
    Some((full, caps))
}

fn bounds_ascii(pat: &str, flags: &str, input: &str, start: usize) -> Option<(usize, usize)> {
    let re = CompiledRegex::compile(pat, flags).expect("compile failed");
    re.find_ascii_bounds(input.as_bytes(), start, re.flags.sticky)
}

#[test]
fn anchored_start_rejection_and_acceptance() {
    // Alternation `^a|^b`
    assert_eq!(exec_ascii("^a|^b", "", "apple", 0), Some(("a", vec![])));
    assert_eq!(exec_ascii("^a|^b", "", "banana", 0), Some(("b", vec![])));
    assert_eq!(exec_ascii("^a|^b", "", "cherry", 0), None);
    assert_eq!(exec_ascii("^a|^b", "", "apple", 1), None);
    assert_eq!(bounds_ascii("^a|^b", "", "banana", 0), Some((0, 1)));
    assert_eq!(bounds_ascii("^a|^b", "", "cherry", 0), None);

    // Optional leading byte `^a?b`
    assert_eq!(exec_ascii("^a?b", "", "ab", 0), Some(("ab", vec![])));
    assert_eq!(exec_ascii("^a?b", "", "b", 0), Some(("b", vec![])));
    assert_eq!(exec_ascii("^a?b", "", "a", 0), None);
    assert_eq!(exec_ascii("^a?b", "", "cab", 0), None);

    // Case-insensitive `i`
    assert_eq!(exec_ascii("^abc", "i", "AbCdef", 0), Some(("AbC", vec![])));
    assert_eq!(exec_ascii("^abc", "i", "xAbC", 0), None);

    // Empty-matchable anchored `^a*` and `^$`
    assert_eq!(exec_ascii("^a*", "", "bbb", 0), Some(("", vec![])));
    assert_eq!(exec_ascii("^a*", "", "", 0), Some(("", vec![])));
    assert_eq!(exec_ascii("^a*", "", "aaab", 0), Some(("aaa", vec![])));
    assert_eq!(exec_ascii("^a*", "", "aaab", 1), None);
    assert_eq!(exec_ascii("^$", "", "", 0), Some(("", vec![])));
    assert_eq!(exec_ascii("^$", "", "a", 0), None);

    // Sticky `y`
    assert_eq!(exec_ascii("foo|bar", "y", "xxfoobar", 0), None);
    assert_eq!(exec_ascii("foo|bar", "y", "xxfoobar", 2), Some(("foo", vec![])));
    assert_eq!(exec_ascii("foo|bar", "y", "xxfoobar", 5), Some(("bar", vec![])));
    assert_eq!(exec_ascii("a?$", "y", "a", 1), Some(("", vec![])));
    assert_eq!(exec_ascii("a?$", "y", "a", 0), Some(("a", vec![])));
    assert_eq!(exec_ascii("a?$", "y", "ab", 0), None);
}

#[test]
fn multiline_anchored_start_prefilter() {
    // Multiline `^` with `m` flag (tests `Prefilter::AnchoredStartMl` on det & NFA paths)
    let re_det = CompiledRegex::compile("^( {0,3}>)(\\t[ \\t]*)", "gm").unwrap();
    let mut m = AsciiMatch::empty();
    let s = "hello\n  >\t\tquote\r\n>\tsecond";
    assert!(re_det.find_ascii_into(s.as_bytes(), 0, false, &mut m));
    assert_eq!(&s[m.start..m.end], "  >\t\t");
    assert_eq!(m.get_capture(0).map(|(a, b)| &s[a..b]), Some("  >"));
    assert_eq!(m.get_capture(1).map(|(a, b)| &s[a..b]), Some("\t\t"));
    assert!(re_det.find_ascii_into(s.as_bytes(), m.end, false, &mut m));
    assert_eq!(&s[m.start..m.end], ">\t");
    assert!(!re_det.find_ascii_into(s.as_bytes(), m.end, false, &mut m));

    // Mid-line start_pos must skip to next line start
    assert_eq!(bounds_ascii("^bar", "m", "foo\nbar\nbaz", 1), Some((4, 7)));
    assert_eq!(bounds_ascii("^bar", "m", "foo\nbar\nbaz", 4), Some((4, 7)));
    assert_eq!(bounds_ascii("^bar", "m", "foo\nbar\nbaz", 5), None);

    // Trailing newline + empty line `/^$/gm`
    assert_eq!(bounds_ascii("^$", "gm", "a\n", 0), Some((2, 2)));
    assert_eq!(bounds_ascii("^$", "gm", "a\n", 2), Some((2, 2)));
    assert_eq!(bounds_ascii("^$", "gm", "a\nb", 3), None);
    assert_eq!(bounds_ascii("^$", "gm", "", 0), Some((0, 0)));

    // `\r\n` boundary (`^` matches after `\r` AND after `\n` per ECMA-262)
    assert_eq!(bounds_ascii("^\\n", "m", "a\r\nb", 0), Some((2, 3)));
    assert_eq!(bounds_ascii("^b", "m", "a\r\nb", 0), Some((3, 4)));

    // Backtracking multiline `^` (exercises NFA `Prefilter::AnchoredStartMl`)
    assert_eq!(
        exec_ascii("^(a+?)a$", "m", "xx\naaa\nyy", 0),
        Some(("aaa", vec![Some("aa")]))
    );
}

#[test]
fn leftmost_first_alternation_and_terminal_lookahead_order() {
    // ECMA-262 leftmost-first order MUST be preserved (`a|ab` matches `"a"`, NOT `"ab"`)
    assert_eq!(exec_ascii("(a|ab)", "", "ab", 0), Some(("a", vec![Some("a")])));
    assert_eq!(exec_ascii("(ab|a)", "", "ab", 0), Some(("ab", vec![Some("ab")])));
    assert_eq!(exec_ascii("(?:a|ab)c", "", "abc", 0), Some(("abc", vec![])));
    assert_eq!(exec_ascii("(?:foo|foobar)", "", "foobar", 0), Some(("foo", vec![])));
    assert_eq!(exec_ascii("(?:foobar|foo)", "", "foobar", 0), Some(("foobar", vec![])));
    assert_eq!(bounds_ascii("a|ab", "", "ab", 0), Some((0, 1)));
    assert_eq!(bounds_ascii("ab|a", "", "ab", 0), Some((0, 2)));

    // Terminal capture-free lookahead branches in `Alt` at `END_OF_MATCH`
    assert_eq!(
        exec_ascii("^(?:(?=[ab])|(?=c+d)|.+)", "", "axy", 0),
        Some(("", vec![]))
    );
    assert_eq!(
        exec_ascii("^(?:(?=[ab])|(?=c+d)|.+)", "", "cccd", 0),
        Some(("", vec![]))
    );
    assert_eq!(
        exec_ascii("^(?:(?=[ab])|(?=c+d)|.+)", "", "cccx", 0),
        Some(("cccx", vec![]))
    );
    assert_eq!(
        exec_ascii("^(?:(?!a)|a+)", "", "bbb", 0),
        Some(("", vec![]))
    );
    assert_eq!(
        exec_ascii("^(?:(?!a)|a+)", "", "", 0),
        Some(("", vec![]))
    );
    assert_eq!(
        exec_ascii("^(?:(?!a)|a+)", "", "aaa", 0),
        Some(("aaa", vec![]))
    );

    // ByteOrEof / ClassOrEof / RepeatBytePlusOrEof
    assert_eq!(exec_ascii("^foo(?:\\n|$)", "", "foo\nbar", 0), Some(("foo\n", vec![])));
    assert_eq!(exec_ascii("^foo(?:\\n|$)", "", "foo", 0), Some(("foo", vec![])));
    assert_eq!(exec_ascii("^foo(?:\\n|$)", "", "foobar", 0), None);
    assert_eq!(exec_ascii("^foo(?:\\n+|$)", "", "foo\n\nbar", 0), Some(("foo\n\n", vec![])));
    assert_eq!(exec_ascii("^foo(?:\\n+|$)", "", "foo", 0), Some(("foo", vec![])));
    assert_eq!(exec_ascii("^foo(?:[ \\t]|$)", "", "foo\t", 0), Some(("foo\t", vec![])));
    assert_eq!(exec_ascii("^foo(?:[ \\t]|$)", "", "foo", 0), Some(("foo", vec![])));
    assert_eq!(exec_ascii("^foo(?:[ \\t]|$)", "", "foox", 0), None);
}

#[test]
fn lazy_vs_greedy_and_possessive_promotion_edge_cases() {
    // Lazy at END_OF_MATCH must match shortest (0 chars for `*?`, 1 for `+?`), NEVER possessive!
    assert_eq!(exec_ascii("a*?", "", "aaa", 0), Some(("", vec![])));
    assert_eq!(exec_ascii("a+?", "", "aaa", 0), Some(("a", vec![])));

    // Lazy before disjoint follow `(?:\n|$)` CAN safely run possessively
    assert_eq!(
        exec_ascii("([^\\n]*?)(?:\\n|$)", "", "hello\nworld", 0),
        Some(("hello\n", vec![Some("hello")]))
    );
    assert_eq!(
        exec_ascii("([^\\n]*?)(?:\\n|$)", "", "hello", 0),
        Some(("hello", vec![Some("hello")]))
    );

    // Bounded lazy quantifiers
    assert_eq!(exec_ascii("a{0,2}?b", "", "aaab", 0), Some(("aab", vec![])));
    assert_eq!(exec_ascii("a{0,2}?b", "", "ab", 0), Some(("ab", vec![])));
    assert_eq!(exec_ascii("a{0,2}?b", "", "b", 0), Some(("b", vec![])));
    assert_eq!(exec_ascii("a{2,4}?b", "", "aaaaab", 0), Some(("aaaab", vec![])));
    assert_eq!(exec_ascii("a{2,4}?b", "", "ab", 0), None);

    // Greedy possessive before always-empty continuation (`can_always_succeed_empty`)
    assert_eq!(
        exec_ascii("^(a+)(a)?", "", "aaa", 0),
        Some(("aaa", vec![Some("aaa"), None]))
    );
    assert_eq!(
        exec_ascii("^(a+)(b)?", "", "aaab", 0),
        Some(("aaab", vec![Some("aaa"), Some("b")]))
    );
    assert_eq!(
        exec_ascii("^(a+)(b)?", "", "aaac", 0),
        Some(("aaa", vec![Some("aaa"), None]))
    );
    // Must NOT promote when followed by required token after optional!
    assert_eq!(
        exec_ascii("^(a+)(a)?a$", "", "aaa", 0),
        Some(("aaa", vec![Some("aa"), None]))
    );
    assert_eq!(
        exec_ascii("^(a+)(b)?a$", "", "aaa", 0),
        Some(("aaa", vec![Some("aa"), None]))
    );
}

#[test]
fn lookaheads_lookbehinds_backrefs_and_unicode_fallback() {
    // Folded single-byte lookahead `(?!A)B` & `(?=A)B`
    assert_eq!(exec_ascii("^(?!a)[a-z]+", "", "bcd", 0), Some(("bcd", vec![])));
    assert_eq!(exec_ascii("^(?!a)[a-z]+", "", "abcd", 0), None);
    assert_eq!(exec_ascii("^(?=[ab])[b-z]", "", "b", 0), Some(("b", vec![])));
    assert_eq!(exec_ascii("^(?=[ab])[b-z]", "", "c", 0), None);

    // `(?=A*B)` where `A ⊆ B` vs `A ⊈ B`
    assert_eq!(exec_ascii("^x(?=~*(?:a|~))", "", "x~~~a", 0), Some(("x", vec![])));
    assert_eq!(exec_ascii("^x(?=~*(?:a|~))", "", "x~b", 0), Some(("x", vec![])));
    assert_eq!(exec_ascii("^x(?=~*(?:a|~))", "", "xb", 0), None);
    assert_eq!(exec_ascii("^x(?=~*a)", "", "x~~~a", 0), Some(("x", vec![])));
    assert_eq!(exec_ascii("^x(?=~*a)", "", "x~~~b", 0), None);

    // Captures inside positive/negative lookahead
    assert_eq!(
        exec_ascii("(?=(a+))a*b", "", "aaab", 0),
        Some(("aaab", vec![Some("aaa")]))
    );
    assert_eq!(
        exec_ascii("(?!(a+))b", "", "b", 0),
        Some(("b", vec![None]))
    );

    // Lookbehinds (fixed-width ASCII fast path & general)
    assert_eq!(exec_ascii("(?<=foo)bar", "", "foobar", 0), Some(("bar", vec![])));
    assert_eq!(exec_ascii("(?<=foo)bar", "", "bazbar", 0), None);
    assert_eq!(exec_ascii("(?<!foo)bar", "", "bazbar", 0), Some(("bar", vec![])));
    assert_eq!(exec_ascii("(?<!foo)bar", "", "foobar", 0), None);
    assert_eq!(exec_ascii("(?<=[a-z]+)123", "", "abc123", 0), Some(("123", vec![])));

    // Backreferences & named backreferences
    assert_eq!(
        exec_ascii("^([a-z]+)-\\1$", "", "foo-foo", 0),
        Some(("foo-foo", vec![Some("foo")]))
    );
    assert_eq!(exec_ascii("^([a-z]+)-\\1$", "", "foo-bar", 0), None);
    assert_eq!(
        exec_ascii("^([a-z]+)-\\1$", "i", "Foo-fOO", 0),
        Some(("Foo-fOO", vec![Some("Foo")]))
    );
    assert_eq!(
        exec_ascii("^(?<tag>`+)[^`]+\\k<tag>(?!`)", "", "``code``x", 0),
        Some(("``code``", vec![Some("``")]))
    );

    // Non-ASCII / Unicode fallback parity (`test_str`)
    let re_u = CompiledRegex::compile("\\p{L}+", "u").unwrap();
    assert_eq!(re_u.test_str("123 café 456", 0, false), Some((4, 8)));
    let re_emoji = CompiledRegex::compile("^\\p{Emoji}+$", "u").unwrap();
    assert!(re_emoji.test_str("🚀🔥", 0, false).is_some());
    assert!(re_emoji.test_str("abc", 0, false).is_none());
    let re_v = CompiledRegex::compile("^[\\p{ASCII}--[0-9]]+$", "v").unwrap();
    assert_eq!(re_v.test_str("hello", 0, false), Some((0, 5)));
    assert_eq!(re_v.test_str("hello1", 0, false), None);
}

#[test]
fn lazy_stop_guard_and_marked_inline_text_edge_cases() {
    // Exact Marked GFM `inline.text` pattern (exercises `RepeatClassLazyExt`, narrow + wide
    // multi-byte clauses, SSSE3 16-byte SIMD loop, scalar tail, and terminal lookahead `Alt`)
    let inline_text = concat!(
        r"^(?:[^a-zA-Z0-9](?=(?:mailto|xmpp):)|(`+|~+|[^`~])",
        r"(?:(?=[`~])|(?= {2,}\n)|[\s\S]*?(?:(?=[\\<!\[`*~_]|\b_|",
        r"(?<![a-zA-Z])(?:[hH][tT][tT][pP][sS]?|[fF][tT][pP]):\/\/|",
        r"(?<![^\s*_~(])www\.|$)|[^ ](?= {2,}\n)|[^a-zA-Z0-9](?=(?:mailto|xmpp):))))"
    );

    // Short strings, near-EOF lengths 1..=20, and false triggers (`"  "`, `"ht"`, `"ww"`, `" m"`)
    assert_eq!(exec_ascii(inline_text, "", "a", 0).map(|x| x.0), Some("a"));
    assert_eq!(exec_ascii(inline_text, "", "ab", 0).map(|x| x.0), Some("ab"));
    assert_eq!(exec_ascii(inline_text, "", "a  ", 0).map(|x| x.0), Some("a  "));
    assert_eq!(exec_ascii(inline_text, "", "a  \nrest", 0).map(|x| x.0), Some("a"));
    assert_eq!(exec_ascii(inline_text, "", "a  x", 0).map(|x| x.0), Some("a  x"));
    assert_eq!(exec_ascii(inline_text, "", "hello world", 0).map(|x| x.0), Some("hello world"));
    assert_eq!(exec_ascii(inline_text, "", "hello **bold**", 0).map(|x| x.0), Some("hello "));
    assert_eq!(exec_ascii(inline_text, "", "see http and ftp and ww", 0).map(|x| x.0), Some("see http and ftp and ww"));
    assert_eq!(exec_ascii(inline_text, "", "see https://example.com", 0).map(|x| x.0), Some("see "));
    assert_eq!(exec_ascii(inline_text, "", "see HTTP://x", 0).map(|x| x.0), Some("see "));
    assert_eq!(exec_ascii(inline_text, "", "see ftp://x", 0).map(|x| x.0), Some("see "));
    assert_eq!(exec_ascii(inline_text, "", "see www.example.com", 0).map(|x| x.0), Some("see "));
    assert_eq!(exec_ascii(inline_text, "", "email mailto:a@b.c", 0).map(|x| x.0), Some("email "));
    assert_eq!(exec_ascii(inline_text, "", " mailto:a@b.c", 0).map(|x| x.0), Some(" "));
    assert_eq!(exec_ascii(inline_text, "", "chat xmpp:a@b", 0).map(|x| x.0), Some("chat "));
    assert_eq!(exec_ascii(inline_text, "", "a`code`", 0).map(|x| x.0), Some("a"));
    assert_eq!(exec_ascii(inline_text, "", "```text", 0).map(|x| x.0), Some("```text"));

    // Long strings (> 64 bytes) hitting SSSE3 `skip_to_stop_ssse3` AND scalar tail
    let long_plain = "The quick brown fox jumps over the lazy dog with normal spaces and letters ht ww m x ";
    let long_with_url = format!("{long_plain}https://kodra.dev/bench");
    assert_eq!(
        exec_ascii(inline_text, "", &long_with_url, 0).map(|x| x.0),
        Some(long_plain)
    );
    let long_with_br = format!("{long_plain}end  \nnext line");
    assert_eq!(
        exec_ascii(inline_text, "", &long_with_br, 0).map(|x| x.0),
        Some(format!("{long_plain}end").as_str())
    );
    let long_with_star = format!("{long_plain}and *italic*");
    assert_eq!(
        exec_ascii(inline_text, "", &long_with_star, 0).map(|x| x.0),
        Some(format!("{long_plain}and ").as_str())
    );
    let long_eof = format!("{long_plain}tail");
    assert_eq!(
        exec_ascii(inline_text, "", &long_eof, 0).map(|x| x.0),
        Some(long_eof.as_str())
    );
}

#[test]
fn marked_tokenizers_and_zod_validators() {
    // 1. Codespan (backref-guarded `RepeatClassLazyExt`)
    let codespan = r"^(`+)([^`]|[^`][\s\S]*?[^`])\1(?!`)";
    assert_eq!(
        exec_ascii(codespan, "", "`x` rest", 0),
        Some(("`x`", vec![Some("`"), Some("x")]))
    );
    assert_eq!(
        exec_ascii(codespan, "", "``hello `world` inside`` tail", 0),
        Some((
            "``hello `world` inside``",
            vec![Some("``"), Some("hello `world` inside")]
        ))
    );
    assert_eq!(exec_ascii(codespan, "", "`unclosed backtick text", 0), None);
    assert_eq!(exec_ascii(codespan, "", "``a```", 0), None);

    // 2. Setext heading `block.lheading` (exercises `RequiredFactor::LinePrefix` with `run_to_eol`)
    let lheading = r"^(?! {0,3}(?:[*+-]|\d{1,9}[.)]) )([^\n]+(?:\n(?![ \t]*\n)[^\n]+)*?)\n {0,3}(=+|-+)[ \t]*(?:\n+|$)";
    assert_eq!(
        exec_ascii(lheading, "", "Title\n=====\nNext", 0),
        Some(("Title\n=====\n", vec![Some("Title"), Some("=====")]))
    );
    assert_eq!(
        exec_ascii(lheading, "", "Subtitle\n---", 0),
        Some(("Subtitle\n---", vec![Some("Subtitle"), Some("---")]))
    );
    assert_eq!(exec_ascii(lheading, "", "Plain paragraph\nno underline here\n", 0), None);
    assert_eq!(exec_ascii(lheading, "", "Title\n=== not pure underline\n", 0), None);

    // 3. Fenced code block (`block.fences`)
    let fences = r"^ {0,3}(`{3,}(?=[^`\n]*(?:\n|$))|~{3,})([^\n]*)(?:\n|$)(?:|([\s\S]*?)(?:\n|$))(?: {0,3}\1[~`]* *(?=\n|$)|$)";
    assert_eq!(
        exec_ascii(fences, "", "```rust\nlet x = 1;\n```\n", 0),
        Some((
            "```rust\nlet x = 1;\n```",
            vec![Some("```"), Some("rust"), Some("let x = 1;")]
        ))
    );
    assert_eq!(exec_ascii(fences, "", "normal paragraph text\nwith ``` later\n", 0), None);

    // 4. Marked `tableHeader` (exercises `RequiredFactor::LinePrefix` with `first_only`)
    let table_hdr = r"^ *([^\n ].*)\n {0,3}((?:\| *)?:?-+:? *(?:\| *:?-+:? *)*(?:\| *)?)(?:\n|$)";
    assert_eq!(
        exec_ascii(table_hdr, "", "| a | b |\n|---|---|\n| 1 | 2 |", 0).map(|x| x.0),
        Some("| a | b |\n|---|---|\n")
    );
    assert_eq!(exec_ascii(table_hdr, "", "just text\nmore text\n|---|---|\n", 0), None);

    // 5. Marked `emStrongLDelim` & `emStrongRDelimAst` & `_backpedal`
    let em_l = r"^(?:\*+(?:((?!\*)(?!~)[\p{P}\p{S}])|([^\s*]))?)|^_+(?:((?!_)(?!~)[\p{P}\p{S}])|([^\s_]))?";
    assert_eq!(
        exec_ascii(em_l, "u", "**hello**", 0),
        Some(("**h", vec![None, Some("h"), None, None]))
    );
    assert_eq!(
        exec_ascii(em_l, "u", "__!__", 0),
        Some(("__!", vec![None, None, Some("!"), None]))
    );
    assert_eq!(exec_ascii(em_l, "u", "hello", 0), None);

    let backpedal = r#"(?:[^?!.,:;*_'"~()&]+|\([^)]*\)|&(?![a-zA-Z0-9]+;$)|[?!.,:;*_'"~)]+(?!$))+"#;
    assert_eq!(
        bounds_ascii(backpedal, "", "https://example.com/path/to/resource(1).", 0),
        Some((0, 39))
    );

    // 6. Zod `email()`, `evt_*`, `SKU-*`, `^\d{4}$`
    let zod_email = r"^(?!\.)(?!.*\.\.)([A-Za-z0-9_'+\-\.]*)[A-Za-z0-9_+-]@([A-Za-z0-9][A-Za-z0-9\-]*\.)+[A-Za-z]{2,}$";
    assert!(bounds_ascii(zod_email, "", "billing.123@corp-14.example", 0).is_some());
    assert!(bounds_ascii(zod_email, "", "bad-email", 0).is_none());
    assert!(bounds_ascii(zod_email, "", ".leading@corp.example", 0).is_none());
    assert!(bounds_ascii(zod_email, "", "a..b@corp.example", 0).is_none());
    assert!(bounds_ascii(r"^evt_[0-9a-z]{6,}$", "", "evt_1njchs", 0).is_some());
    assert!(bounds_ascii(r"^evt_[0-9a-z]{6,}$", "", "evt_12", 0).is_none());
    assert!(bounds_ascii(r"^[A-Z0-9-]+$", "", "SKU-142", 0).is_some());
    assert!(bounds_ascii(r"^\d{4}$", "", "4821", 0).is_some());
}

#[test]
fn streak_reset_zero_alloc_and_redos_safety_stress() {
    // 1. Verify `mode_c_match_streak` engages on repeated hits AND resets cleanly on non-match
    let re = CompiledRegex::compile(r"^(a+)+b$", "").unwrap();
    let mut m = AsciiMatch::empty();
    for _ in 0..32 {
        assert!(re.find_ascii_into(b"aaaaaaaaaab", 0, false, &mut m));
        assert_eq!((m.start, m.end), (0, 11));
        assert_eq!(m.get_capture(0), Some((0, 10)));
    }
    // Non-match must reset streak AND reject catastrophic ReDoS input linearly!
    let evil = format!("{}c", "a".repeat(60));
    assert!(!re.find_ascii_into(evil.as_bytes(), 0, false, &mut m));
    assert!(re.find_ascii_bounds(evil.as_bytes(), 0, false).is_none());
    // Still works cleanly after reset
    assert!(re.find_ascii_into(b"aaaaab", 0, false, &mut m));
    assert_eq!((m.start, m.end), (0, 6));

    // 2. Repeated execution stress on `NoMatchOnly` (`_backpedal` & `/^\||\| *$/g`)
    let pipe_re = CompiledRegex::compile(r"^\||\| *$", "g").unwrap();
    for _ in 0..50 {
        let mut p = 0;
        let line = b"| col1 | col2 |  ";
        let mut hits = Vec::new();
        while let Some((s, e)) = pipe_re.find_ascii_bounds(line, p, false) {
            hits.push((s, e));
            p = if e == s { e + 1 } else { e };
        }
        assert_eq!(hits, vec![(0, 1), (14, 17)]);
        assert!(pipe_re.find_ascii_bounds(b"no pipes here", 0, false).is_none());
    }

    // 3. Repeated zero-alloc `find_ascii_into` stress with varying capture counts (0, 1, 6, 20)
    let re20 = CompiledRegex::compile(
        r"^(a)(b)(c)(d)(e)(f)(g)(h)(i)(j)(k)(l)(m)(n)(o)(p)(q)(r)(s)(t)$",
        "",
    )
    .unwrap();
    for _ in 0..100 {
        assert!(re20.find_ascii_into(b"abcdefghijklmnopqrst", 0, false, &mut m));
        assert_eq!(m.num_caps, 20);
        assert_eq!(m.get_capture(0), Some((0, 1)));
        assert_eq!(m.get_capture(19), Some((19, 20)));
        assert!(!re20.find_ascii_into(b"abcdefghijklmnoxxxx", 0, false, &mut m));
    }
}

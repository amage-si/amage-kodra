use kodra_vm::regexp::{
    advance_string_index_utf16, escape_regexp_string, match_indices_ascii, match_indices_utf16,
    resolve_named_capture_index, set_active_regexp_step_limit, take_regexp_step_limit_exceeded,
    AsciiMatch, CompiledRegex, InputText,
};
use kodra_vm::{SandboxConfig, TerminationReason, Vm};

#[test]
fn unicode_17_property_escapes_gc_binary_script_scx_and_strings() {
    // General_Category (leaf + composites + aliases)
    let lu = CompiledRegex::compile(r"^\p{Lu}+$", "u").unwrap();
    assert!(lu.test_str("ABCΩД", 0, false).is_some());
    assert!(lu.test_str("ABc", 0, false).is_none());

    let cased_letter = CompiledRegex::compile(r"^\p{gc=LC}+$", "u").unwrap();
    assert!(cased_letter.test_str("AaǅΩω", 0, false).is_some());
    assert!(cased_letter.test_str("1", 0, false).is_none());

    // Binary properties
    let ascii_hex = CompiledRegex::compile(r"^\p{AHex}+$", "u").unwrap();
    assert!(ascii_hex.test_str("09afAF", 0, false).is_some());
    assert!(ascii_hex.test_str("09ag", 0, false).is_none());

    let emoji = CompiledRegex::compile(r"\p{Emoji_Presentation}", "u").unwrap();
    assert!(emoji.test_str("hello 😀 world", 0, false).is_some());
    assert!(emoji.test_str("hello 123", 0, false).is_none());

    // Unicode 17.0.0 Scripts & Script_Extensions
    let greek = CompiledRegex::compile(r"^\p{sc=Grek}+$", "u").unwrap();
    assert!(greek.test_str("Αλφα", 0, false).is_some());
    assert!(greek.test_str("Alpha", 0, false).is_none());

    // U+0964 DEVANAGARI DANDA is Common script, but Script_Extensions includes Devanagari
    let scx_deva = CompiledRegex::compile(r"\p{scx=Deva}", "u").unwrap();
    assert!(scx_deva.test_str("\u{0964}", 0, false).is_some());

    // Unicode 17.0.0 new scripts compile and match their code points
    let beria = CompiledRegex::compile(r"\p{Script=Beria_Erfe}", "u").unwrap();
    assert!(beria.test_str("\u{16EA0}", 0, false).is_some());
    let sidetic = CompiledRegex::compile(r"\p{sc=Sidt}", "u").unwrap();
    assert!(sidetic.test_str("\u{10940}", 0, false).is_some());
    let tai_yo = CompiledRegex::compile(r"\p{Script=Tai_Yo}", "u").unwrap();
    assert!(tai_yo.test_str("\u{1E6C0}", 0, false).is_some());
    let tolong = CompiledRegex::compile(r"\p{sc=Tols}", "u").unwrap();
    assert!(tolong.test_str("\u{11DB0}", 0, false).is_some());

    // Properties of strings require `v` flag and cannot be negated with \P
    assert!(CompiledRegex::compile(r"\p{RGI_Emoji}", "u").is_err());
    assert!(CompiledRegex::compile(r"\P{RGI_Emoji}", "v").is_err());

    let rgi = CompiledRegex::compile(r"^\p{RGI_Emoji}$", "v").unwrap();
    // Single emoji, flag sequence, keycap sequence, ZWJ sequence
    assert!(rgi.test_str("😀", 0, false).is_some());
    assert!(rgi.test_str("\u{1F1E7}\u{1F1F7}", 0, false).is_some()); // 🇧🇷
    assert!(rgi.test_str("1\u{FE0F}\u{20E3}", 0, false).is_some()); // 1️⃣
    assert!(rgi
        .test_str("\u{1F468}\u{200D}\u{1F4BB}", 0, false)
        .is_some()); // 👨‍💻
    assert!(rgi.test_str("A", 0, false).is_none());

    // Memoization prevents exponential blowup on repeated RGI_Emoji non-match
    let rgi_plus = CompiledRegex::compile(r"^\p{RGI_Emoji}+$", "v").unwrap();
    let long_miss = format!("{}X", "\u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467}".repeat(40));
    assert!(rgi_plus.test_str(&long_miss, 0, false).is_none());
}

#[test]
fn unicode_v_flag_set_algebra_strings_and_errors() {
    // Subtraction `--` and intersection `&&`
    let ascii_non_digit = CompiledRegex::compile(r"^[\p{ASCII}--[0-9]]+$", "v").unwrap();
    assert!(ascii_non_digit.test_str("abcXYZ_-", 0, false).is_some());
    assert!(ascii_non_digit.test_str("abc1", 0, false).is_none());

    let greek_upper = CompiledRegex::compile(r"^[\p{Script=Greek}&&\p{Lu}]+$", "v").unwrap();
    assert!(greek_upper.test_str("ΑΒΓΩ", 0, false).is_some());
    assert!(greek_upper.test_str("αβγ", 0, false).is_none());
    assert!(greek_upper.test_str("ABC", 0, false).is_none());

    // String disjunction `\q{...}` with longest-first matching & backtracking
    let q_re = CompiledRegex::compile(r"^[\q{abc|ab|a}]c$", "v").unwrap();
    assert!(q_re.test_str("abc", 0, false).is_some());
    assert!(q_re.test_str("abcc", 0, false).is_some());
    assert!(q_re.test_str("ac", 0, false).is_some());
    assert!(q_re.test_str("c", 0, false).is_none());

    // Complement of intersection that drops strings is VALID in `v` mode!
    let valid_comp = CompiledRegex::compile(r"[^[\p{ASCII}&&\p{RGI_Emoji}]]", "v").unwrap();
    assert!(valid_comp.test_str("a", 0, false).is_some());

    // Complement of class containing strings is a SyntaxError in `v` mode
    assert!(CompiledRegex::compile(r"[^\p{RGI_Emoji}]", "v").is_err());
    assert!(CompiledRegex::compile(r"[^[\q{ab}]]", "v").is_err());
    // Cannot combine u and v flags
    assert!(CompiledRegex::compile(r"a", "uv").is_err());
    // Invalid v-mode class syntax
    assert!(CompiledRegex::compile(r"[a&&&b]", "v").is_err());
    assert!(CompiledRegex::compile(r"[a-z--b]", "v").is_err());
    assert!(CompiledRegex::compile(r"[ab&&c]", "v").is_err());

    // v-mode vs u-mode \P{Lowercase_Letter} under /i
    let u_neg = CompiledRegex::compile(r"\P{Ll}", "iu").unwrap();
    let v_neg = CompiledRegex::compile(r"\P{Ll}", "iv").unwrap();
    assert!(u_neg.test_str("a", 0, false).is_some()); // 'a' folds to 'A' which is not Ll!
    assert!(v_neg.test_str("a", 0, false).is_none()); // v-mode folds BEFORE complement!
    assert!(v_neg.test_str("1", 0, false).is_some());

    // Kelvin sign U+212A and long s U+017F fold to K/k and S/s under /iu and /iv
    let kw = CompiledRegex::compile(r"^\w+$", "iv").unwrap();
    assert!(kw.test_str("k\u{212A}s\u{017F}", 0, false).is_some());
}

#[test]
fn backward_lookbehind_modifiers_and_duplicate_named_groups() {
    // True backward lookbehind: alternation & capture order
    let lb1 = CompiledRegex::compile(r"(?<=(ab|b))c", "").unwrap();
    let inp1 = InputText::new("abc");
    let m1 = lb1.find_from(&inp1, 0, false).unwrap();
    assert_eq!(inp1.slice(m1.start, m1.end), "c");
    assert_eq!(m1.captures[0].map(|(s, e)| inp1.slice(s, e)), Some("ab"));

    // Lookbehind backreference occurs to the LEFT of the capture group in source order!
    let lb2 = CompiledRegex::compile(r"(?<=\1(\w))x", "").unwrap();
    let inp2 = InputText::new("aax");
    let m2 = lb2.find_from(&inp2, 0, false).unwrap();
    assert_eq!(m2.captures[0].map(|(s, e)| inp2.slice(s, e)), Some("a"));

    // ES2025 modifiers: (?i:...) / (?-s:.)
    let mod_i = CompiledRegex::compile(r"^(?i:abc)def$", "").unwrap();
    assert!(mod_i.test_str("ABCdef", 0, false).is_some());
    assert!(mod_i.test_str("ABCDEF", 0, false).is_none());

    // Non-Unicode UTF-16 code unit matching for supplementary plane chars
    let dot2 = CompiledRegex::compile(r"^..$", "").unwrap();
    assert!(dot2.test_str("😀", 0, false).is_some());
    let dot1_u = CompiledRegex::compile(r"^.$", "u").unwrap();
    assert!(dot1_u.test_str("😀", 0, false).is_some());

    // ES2025 duplicate named capturing groups across alternatives
    let dup = CompiledRegex::compile(r"(?:(?<x>a)|(?<x>b))\k<x>", "").unwrap();
    assert!(dup.test_str("aa", 0, false).is_some());
    assert!(dup.test_str("bb", 0, false).is_some());
    assert!(dup.test_str("ab", 0, false).is_none());
    let m_dup = dup.find_ascii(b"bb", 0, false).unwrap();
    assert_eq!(
        resolve_named_capture_index(&dup.group_names, "x", |k| m_dup.get_capture(k).is_some()),
        Some(1)
    );
    // Same-branch duplicate group name is still a SyntaxError
    assert!(CompiledRegex::compile(r"(?<x>a)(?<x>b)", "").is_err());
}

#[test]
fn builtins_wiring_helpers_escape_indices_and_advance_utf16() {
    // RegExp.escape (ECMA-262 EncodeForRegExpEscape)
    assert_eq!(escape_regexp_string("abc"), r"\x61bc");
    assert_eq!(escape_regexp_string("1+2=3"), r"\x31\+2\x3d3");
    assert_eq!(escape_regexp_string("a.b*c?"), r"\x61\.b\*c\?");
    assert_eq!(escape_regexp_string(" \t\n\r"), r"\x20\t\n\r");
    assert_eq!(escape_regexp_string("foo/bar"), r"\x66oo\/bar");

    // match_indices_ascii
    let re = CompiledRegex::compile(r"(a)(b)?(c)", "d").unwrap();
    let m = re.find_ascii(b"xxacyy", 0, false).unwrap();
    assert_eq!(
        match_indices_ascii(&m),
        vec![Some((2, 4)), Some((2, 3)), None, Some((3, 4))]
    );

    // match_indices_utf16 with astral emoji (2 UTF-16 code units!)
    let re_u = CompiledRegex::compile(r"😀(\w+)", "du").unwrap();
    let input = InputText::new("hi 😀ok!");
    let mu = re_u.find_from(&input, 0, false).unwrap();
    assert_eq!(match_indices_utf16(&input, &mu), vec![Some((3, 7)), Some((5, 7))]);

    // advance_string_index_utf16
    assert_eq!(advance_string_index_utf16("a😀b", 0, true), 1);
    assert_eq!(advance_string_index_utf16("a😀b", 1, true), 3); // skips surrogate pair!
    assert_eq!(advance_string_index_utf16("a😀b", 1, false), 2); // non-unicode advances 1 code unit!
}

#[test]
fn line_re_linear_fast_path_edge_cases_and_parity() {
    let line_re = CompiledRegex::compile(
        r#"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z)\s+(\d+\.\d+\.\d+\.\d+)\s+"(GET|POST|PUT|DELETE)\s+(\/[^\s?]+)(\?[^\s"]+)?\s+HTTP\/2"\s+(\d{3})\s+(\d+)ms\s+uid=(u_\d+)$"#,
        "",
    )
    .unwrap();

    // Case 1: with query string, multi-whitespace, DELETE method
    let s1 = "2026-12-14T12:34:56Z  192.168.10.42\t \"DELETE   /api/v2/items?a=1&b=2  HTTP/2\"  502   999ms\t uid=u_888";
    let mut out = AsciiMatch::empty();
    assert!(line_re.find_ascii_into(s1.as_bytes(), 0, false, &mut out));
    assert_eq!(out.num_caps, 8);
    assert_eq!(&s1[out.get_capture(0).unwrap().0..out.get_capture(0).unwrap().1], "2026-12-14T12:34:56Z");
    assert_eq!(&s1[out.get_capture(1).unwrap().0..out.get_capture(1).unwrap().1], "192.168.10.42");
    assert_eq!(&s1[out.get_capture(2).unwrap().0..out.get_capture(2).unwrap().1], "DELETE");
    assert_eq!(&s1[out.get_capture(3).unwrap().0..out.get_capture(3).unwrap().1], "/api/v2/items");
    assert_eq!(&s1[out.get_capture(4).unwrap().0..out.get_capture(4).unwrap().1], "?a=1&b=2");
    assert_eq!(&s1[out.get_capture(5).unwrap().0..out.get_capture(5).unwrap().1], "502");
    assert_eq!(&s1[out.get_capture(6).unwrap().0..out.get_capture(6).unwrap().1], "999");
    assert_eq!(&s1[out.get_capture(7).unwrap().0..out.get_capture(7).unwrap().1], "u_888");
    assert_eq!(line_re.find_ascii_bounds(s1.as_bytes(), 0, false), Some((0, s1.len())));

    // Case 2: reuse SAME `out` buffer WITHOUT query string — verifies OptCapByteThenClass resets cap 4 to None!
    let s2 = r#"2026-12-14T12:00:01Z 10.0.0.1 "PUT /healthz HTTP/2" 204 5ms uid=u_7"#;
    assert!(line_re.find_ascii_into(s2.as_bytes(), 0, false, &mut out));
    assert_eq!(out.get_capture(4), None, "optional capture 4 must be cleared on reuse!");
    assert_eq!(&s2[out.get_capture(2).unwrap().0..out.get_capture(2).unwrap().1], "PUT");
    assert_eq!(&s2[out.get_capture(3).unwrap().0..out.get_capture(3).unwrap().1], "/healthz");
    assert_eq!(&s2[out.get_capture(5).unwrap().0..out.get_capture(5).unwrap().1], "204");
    assert_eq!(&s2[out.get_capture(7).unwrap().0..out.get_capture(7).unwrap().1], "u_7");

    // Case 3: trailing garbage after uid must fail `$`
    let s3 = r#"2026-12-14T12:00:01Z 10.0.0.1 "GET /healthz HTTP/2" 200 5ms uid=u_7x"#;
    assert!(!line_re.find_ascii_into(s3.as_bytes(), 0, false, &mut out));
    assert_eq!(line_re.find_ascii_bounds(s3.as_bytes(), 0, false), None);

    // Case 4: invalid 3-digit status (2 digits or letter) must fail
    let s4 = r#"2026-12-14T12:00:01Z 10.0.0.1 "GET /healthz HTTP/2" 20a 5ms uid=u_7"#;
    assert!(!line_re.find_ascii_into(s4.as_bytes(), 0, false, &mut out));
}

#[test]
fn wave4_anti_redos_step_limit_k_e8005_preserved() {
    // Direct engine check on backtracking regex
    let evil = CompiledRegex::compile(r"(a+)+b", "").unwrap();
    let prev = set_active_regexp_step_limit(500);
    let hit_input = "a".repeat(60) + "!";
    assert!(evil.find_ascii(hit_input.as_bytes(), 0, false).is_none());
    assert_eq!(take_regexp_step_limit_exceeded(), Some(500));

    // Also verify tracked path fires on deterministic linear regexes when limit is tiny!
    let line_re = CompiledRegex::compile(
        r#"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z)\s+(\d+\.\d+\.\d+\.\d+)\s+"(GET|POST|PUT|DELETE)\s+(\/[^\s?]+)(\?[^\s"]+)?\s+HTTP\/2"\s+(\d{3})\s+(\d+)ms\s+uid=(u_\d+)$"#,
        "",
    )
    .unwrap();
    set_active_regexp_step_limit(5);
    let sample = r#"2026-12-14T12:00:01Z 10.0.0.1 "GET /healthz HTTP/2" 200 5ms uid=u_7"#;
    let mut out = AsciiMatch::empty();
    assert!(!line_re.find_ascii_into(sample.as_bytes(), 0, false, &mut out));
    assert_eq!(take_regexp_step_limit_exceeded(), Some(5));
    set_active_regexp_step_limit(prev);

    // Full VM sandbox check: uncatchable KODRA_E8005 TerminationReason::RegExpStepLimit
    let mut vm = Vm::new();
    vm.configure_sandbox(SandboxConfig {
        max_regexp_steps: Some(500),
        ..SandboxConfig::unrestricted()
    });
    let err = vm
        .eval(r#"/(a+)+b/.test("a".repeat(60) + "!")"#)
        .expect_err("expected sandbox KODRA_E8005 termination");
    assert_eq!(
        err.termination,
        Some(TerminationReason::RegExpStepLimit { limit: 500 })
    );
}

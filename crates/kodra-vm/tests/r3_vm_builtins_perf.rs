use kodra_vm::regexp::{AsciiMatch, CompiledRegex};
use kodra_vm::vm::Vm;

fn run_str(src: &str) -> String {
    let mut vm = Vm::new();
    let v = vm
        .eval(src)
        .unwrap_or_else(|e| panic!("eval failed for `{src}`: {:?}", e));
    vm.val_to_rust_string(v)
}

#[test]
fn lazy_regexp_ctor_validation_clone_and_first_exec_parity() {
    let out = run_str(
        r#"
        let errs = 0;
        for (const [p, f] of [["[unclosed", ""], ["(abc", ""], ["abc", "z"], ["abc", "gg"], ["\\p{Invalid}", "u"]]) {
            try { new RegExp(p, f); } catch (e) { if (e instanceof SyntaxError) errs++; }
        }
        // Valid lazy regexes: inspect metadata without executing
        const r1 = new RegExp("foo(\\d+)", "ig");
        const r2 = new RegExp(r1);
        const r3 = new RegExp(r1, "m");
        const meta = [r1.source, r1.flags, r2.source, r2.flags, r3.flags].join("|");
        // Now execute both original & clone
        const m1 = r1.exec("XXFOO42yy");
        const m2 = r2.exec("foo99");
        const m3 = r3.test("a\nfoo7");
        // Subclass
        class MyRe extends RegExp {}
        const sub = new MyRe("bar(\\w+)", "i");
        const ms = sub.exec("BARxyz");
        // Giant pattern (> 8192 bytes)
        const big = new RegExp("a".repeat(9000) + "b");
        const bigOk = big.test("a".repeat(9000) + "b") && !big.test("a".repeat(8999) + "b");
        [errs, meta, m1[0], m1[1], r1.lastIndex, m2[1], m3, sub instanceof MyRe, ms[1], bigOk].join(",");
        "#,
    );
    assert_eq!(out, "5,foo(\\d+)|gi|foo(\\d+)|gi|m,FOO42,42,7,99,true,true,xyz,true");
}

#[test]
fn lazy_unicode_rxcompiler_parity_across_modes() {
    let out = run_str(
        r#"
        // Regex compiled on ASCII first, then executed on Unicode (BMP, CJK, surrogate pairs, /u, /v)
        const reAsciiFirst = /^\p{L}+$/u;
        const a1 = reAsciiFirst.test("Hello");
        const u1 = reAsciiFirst.test("OláMundo日本語");
        const u2 = reAsciiFirst.test("Hello123");

        const reWord = /([a-zA-Z\u00C0-\u017F]+)-(\d+)/gu;
        const mA = reWord.exec("test-1");
        reWord.lastIndex = 0;
        const mU = reWord.exec("café-42 naïve-9");
        const mU2 = reWord.exec("café-42 naïve-9");

        // /v unicodeSets + FastPath AnchoredPlusVClass
        const reV = /^[\p{Script=Greek}]+$/v;
        const v1 = reV.test("αβγδε");
        const v2 = reV.test("abc");

        // Case-insensitive /iu + surrogate pairs
        const reEmoji = /🚀(\w+)/gu;
        const em = reEmoji.exec("hi 🚀kodra!");

        // Non-unicode BMP class on non-ASCII string
        const reNonU = /^[^\s]+$/;
        const nu1 = reNonU.test("ação");
        const nu2 = reNonU.test("a ção");

        [a1, u1, u2, mA[1], mU[1], mU[2], mU2[1], v1, v2, em[1], em.index, nu1, nu2].join("|");
        "#,
    );
    assert_eq!(out, "true|true|false|test|café|42|naïve|true|false|kodra|3|true|false");
}

#[test]
fn wide2_lazy_guard_jit_and_followspec_inline_differential_parity() {
    // Patterns exercising:
    // - 2-byte wide lazy guards (`fast_wide2_inline_sets`)
    // - 3-byte wide lazy guards (`fast_wide3_inline_sets`)
    // - > 6 FollowSpec clauses collapse in `FollowSpec::union`
    // - Backreferences + capture-first tracking in `AsciiCompiler::emit_node`
    // - Multi-candidate prefilters (`SingleByte`, `FirstBytes`, `LiteralPrefix`, `AnchoredStartMl`)
    let cases: &[(&str, &str, &[&str])] = &[
        (
            r"^.+?(?=\n\n|$)",
            "s",
            &[
                "hello world\nstill paragraph\n\nnext para",
                "short\n\n",
                "no double newline here",
                "\n\nleading",
                "a\nb\nc\n\nd",
            ],
        ),
        (
            r"^[\s\S]+?(?=--|\r\n|\n#|$)",
            "",
            &[
                "plain text - single dash - then -- stop",
                "line1\r\nline2",
                "line1\n#heading",
                "only text",
                "a-b-c--d",
            ],
        ),
        (
            r"^.{1,16}?(?=ab|cd|ef|gh|ij|kl|mn|op|qr)",
            "s",
            &[
                "0123456789ab",
                "01234567890123456789ab",
                "01234mn99",
                "xqr",
                "zzzzzzzzzzzzzzzzzzzz",
            ],
        ),
        (
            r"^(`{3,})([\s\S]*?)\1",
            "",
            &[
                "```js\ncode\n```after",
                "````\n```inner```\n````done",
                "```unclosed",
            ],
        ),
        (
            r"foo(\d+)|bar([a-z]+)",
            "",
            &[
                "foo! foo? bar99 bar_ok foo123",
                "zzzzzzbar123barabc",
                "no match at all",
            ],
        ),
        (
            r"^#{1,6} (.+)$",
            "m",
            &[
                "intro\n## Heading Two\nbody",
                "# First\nsecond",
                "####### not a heading\n### Real",
            ],
        ),
    ];

    for &(pat, flags, inputs) in cases {
        let re = CompiledRegex::compile(pat, flags)
            .unwrap_or_else(|e| panic!("compile `{pat}`/{flags} failed: {e}"));
        let _ = re.ensure_jit_compiled();
        for &hay in inputs {
            let hb = hay.as_bytes();
            let mut ref_m = AsciiMatch::empty();
            let ref_ok = re.debug_exec_nfa_direct(hb, 0, re.flags.sticky, &mut ref_m);

            let mut spans = std::mem::MaybeUninit::<[i32; 64]>::uninit();
            let fast_slots = re.exec_ascii_spans_fast_lazy_unchecked(hb, 0, &mut spans);
            assert_eq!(
                fast_slots.is_some(),
                ref_ok,
                "match mismatch for /{pat}/{flags} on {hay:?}"
            );
            if let Some(slots) = fast_slots {
                let sp = unsafe { std::slice::from_raw_parts(spans.as_ptr() as *const i32, slots) };
                assert_eq!(
                    (sp[0] as usize, sp[1] as usize),
                    (ref_m.start, ref_m.end),
                    "bounds mismatch for /{pat}/{flags} on {hay:?}"
                );
                for ci in 0..re.num_captures {
                    let got = if sp[2 + ci * 2] < 0 {
                        None
                    } else {
                        Some((sp[2 + ci * 2] as usize, sp[3 + ci * 2] as usize))
                    };
                    assert_eq!(
                        got,
                        ref_m.get_capture(ci),
                        "cap {ci} mismatch for /{pat}/{flags} on {hay:?}"
                    );
                }
            }
            let bounds = re.find_ascii_bounds_unchecked(hb, 0, re.flags.sticky);
            assert_eq!(
                bounds,
                ref_ok.then_some((ref_m.start, ref_m.end)),
                "find_ascii_bounds mismatch for /{pat}/{flags} on {hay:?}"
            );
        }
    }
}

#[test]
fn zero_refcell_short_str_l1_multi_vm_and_gc_safety() {
    // VM 1 populates FAST_SHORT_STR_L1 with short slices, runs GC, verifies Map lookup
    let script1 = r#"
        const m = new Map();
        const src = "alpha,beta,gamma,delta,epsilon,zeta,eta,theta";
        const parts = src.split(",");
        for (let i = 0; i < parts.length; i++) m.set(parts[i], i + 1);
        const re = /(\w+),(\w+)/g;
        let sum = 0;
        let hit;
        while ((hit = re.exec(src)) !== null) {
            sum += (m.get(hit[1]) || 0) + (m.get(hit[2]) || 0);
        }
        // Short slice via String.prototype.slice & substring
        const s1 = src.slice(0, 5);
        const s2 = src.substring(6, 10);
        sum + "|" + m.get(s1) + "|" + m.get(s2);
    "#;
    let mut vm1 = Vm::new();
    let r1 = vm1.eval(script1).expect("vm1 eval");
    assert_eq!(vm1.val_to_rust_string(r1), "36|1|2");
    vm1.collect_garbage();

    // VM 2 runs on the SAME thread (inherits warm TLS FAST_SHORT_STR_L1 entries from VM 1!)
    // and allocates completely different strings at overlapping string IDs!
    let mut vm2 = Vm::new();
    let r2 = vm2
        .eval(
            r#"
            const junk = [];
            for (let i = 0; i < 64; i++) junk.push("noise_" + i);
            const src = "alpha,beta,gamma,delta";
            const a = src.slice(0, 5);
            const b = src.slice(6, 10);
            const m = new Map([[a, "A"], [b, "B"]]);
            const parts = src.split(",");
            [a, b, m.get(parts[0]), m.get(parts[1]), parts.length].join(":");
            "#,
        )
        .expect("vm2 eval");
    assert_eq!(vm2.val_to_rust_string(r2), "alpha:beta:A:B:4");
    vm2.collect_garbage();
    let r2_post_gc = vm2
        .eval(r#""alpha,beta".slice(0, 5) === "alpha" && "alpha,beta".split(",")[1] === "beta""#)
        .expect("vm2 post-gc eval");
    assert_eq!(vm2.val_to_rust_string(r2_post_gc), "true");
}

#[test]
fn regexp_replace_fp2_fp3_fp4_and_streak_gate_parity() {
    let out = run_str(
        r#"
        // 1. FP2 pure-ASCII single BMP class callback replace (short, >16 matches, >512B output)
        const escMap = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
        const escRe = /[&<>"']/g;
        const escFn = (c) => escMap[c];
        const rShort = '<div class="a">&\'x\'</div>'.replace(escRe, escFn);
        const many = "<>&\"'".repeat(25); // 125 matches, > 512B output
        const rMany = many.replace(escRe, escFn);
        const rManyOk = rMany === "&lt;&gt;&amp;&quot;&#39;".repeat(25);

        // Adaptive cb_replace_match_streak: 8 consecutive matches then 2 misses then match again!
        let streakOk = true;
        for (let i = 0; i < 8; i++) {
            if ("a<b".replace(escRe, escFn) !== "a&lt;b") streakOk = false;
        }
        escRe.lastIndex = 5;
        if ("clean text".replace(escRe, escFn) !== "clean text" || escRe.lastIndex !== 0) streakOk = false;
        if ("clean again".replace(escRe, escFn) !== "clean again") streakOk = false;
        if ("x>y".replace(escRe, escFn) !== "x&gt;y") streakOk = false;

        // 2. FP2 non-ASCII BMP class callback replace with long ASCII prefix (SSE2 skip_ascii) + surrogate offset
        const prefix = "a".repeat(40) + "🚀" + "b".repeat(20) + "é" + "c".repeat(20) + "ü";
        const offsets = [];
        const rUni = prefix.replace(/[éü]/g, (m, off) => {
            offsets.push(m + "@" + off);
            return m.toUpperCase();
        });
        const uniOk = rUni.endsWith("É" + "c".repeat(20) + "Ü") && offsets.join(",") === "é@62,ü@83";

        // 3. FP3 general ASCII callback replace with captures (Marked escapeReplaceNoEncode style)
        const noEncRe = /[<>"']|&(?!(#\d{1,7}|#[Xx][a-fA-F0-9]{1,6}|\w+);)/g;
        const rNoEnc = "a &amp; b & c <d>".replace(noEncRe, (m) => escMap[m]);

        // 4. FP4 / str_replace_fast_jit `$`-template replaces (stack <= 512B AND > 512B heap, unmatched cap)
        const rTpl1 = "foo=12 bar=34".replace(/(\w+)=(\d+)(x)?/g, "[$2:$1:$3:$$]");
        const rTplBig = ("k=9 ").repeat(180).replace(/(\w+)=(\d+)/g, "$2=$1");
        const rTplBigOk = rTplBig === ("9=k ").repeat(180);
        const rTplBacktick = "ab[X]cd".replace(/\[(\w)\]/, "<$`|$&|$'|$1>");

        // 5. Exception thrown inside FP2 callback propagates cleanly
        let threw = false;
        try {
            "a<b>".replace(escRe, () => { throw new Error("boom"); });
        } catch (e) {
            threw = e.message === "boom";
        }

        [rShort, rManyOk, streakOk, uniOk, rNoEnc, rTpl1, rTplBigOk, rTplBacktick, threw].join("|");
        "#,
    );
    assert_eq!(
        out,
        "&lt;div class=&quot;a&quot;&gt;&amp;&#39;x&#39;&lt;/div&gt;|true|true|true|a &amp; b &amp; c &lt;d&gt;|[12:foo::$] [34:bar::$]|true|ab<ab|[X]|cd|X>cd|true"
    );
}

#[test]
fn regexp_split_and_str_split_fastpaths_parity() {
    let out = run_str(
        r#"
        // 0-cap stack (<= 32) and heap (> 32)
        const s1 = "a, b,  c,d".split(/,\s*/).join("|");
        const s2 = "a,b,c,d".split(/,/, 2).join("|");
        const s3 = "a,b,c".split(/,/, 0).length;
        const big = Array.from({ length: 45 }, (_, i) => "x" + i).join(",");
        const sBig = big.split(/,/).length;

        // Capture-bearing split (including unmatched optional capture -> undefined)
        const sCap = "a-b=c".split(/(-)|(=)/).map((x) => (x === undefined ? "U" : x)).join("|");

        // Sticky /y RegExp MUST split normally per ECMA-262 22.2.6.13!
        const sSticky0 = "a-b-c".split(/-/y).join("|");
        const sSticky1 = "a-b-c".split(/(-)/y).join("|");

        // Empty string & zero-width splits
        const sEmpty1 = "".split(/a/).length;
        const sEmpty2 = "".split(/a?/).length;
        const sZeroW = "abc".split(/(?:)/).join("|");

        // String.prototype.split with int, negative int (-1 -> 2^32-1), 0, and float limits
        const strLimNeg = "p,q,r".split(",", -1).join("|");
        const strLim2 = "p,q,r".split(",", 2).join("|");
        const strLim0 = "p,q,r".split(",", 0).length;
        const strLimFloat = "p,q,r".split(",", 2.9).join("|");

        [
            s1, s2, s3, sBig, sCap, sSticky0, sSticky1, sEmpty1, sEmpty2, sZeroW,
            strLimNeg, strLim2, strLim0, strLimFloat
        ].join(";");
        "#,
    );
    assert_eq!(
        out,
        "a|b|c|d;a|b;0;45;a|-|U|b|U|=|c;a|b|c;a|-|b|-|c;1;0;a|b|c;p|q|r;p|q;0;p|q"
    );
}

#[test]
fn direct_ascii_fast_and_2byte_start_guard_parity() {
    let out = run_str(
        r#"
        // 1. DirectAsciiFast::ShortLiteral sticky & unanchored (short <24B & long >=32B)
        const stickyPipe = / \|/y;
        stickyPipe.lastIndex = 3;
        const mStickyMiss = stickyPipe.exec("abc x|");
        stickyPipe.lastIndex = 3;
        const mStickyHit = stickyPipe.exec("abc |def");
        const unanch2Short = /\\\|/.exec("a\\|b");
        const unanch2Long = /\\\|/.exec("x".repeat(40) + "\\|tail");

        // 2. DirectAsciiFast::SingleByte & SingleClass (short & long)
        const sbShort = /\|/.exec("ab|cd");
        const sbLong = /\|/.exec("a".repeat(40) + "|z");
        const scShort = /[^ \t\r\n]/.exec("   x");
        const scLong = /[^ \t\r\n]/.exec(" ".repeat(40) + "!");

        // 3. DirectAsciiFast::AnchoredSingleClass (0-cap & 1-cap full match, Marked inline style)
        const anc1 = /^((?![*_])[\s\p{P}\p{S}])/u;
        const mAncHit = anc1.exec("!abc");
        const mAncMissStar = anc1.exec("*abc");
        const mAncMissEmpty = anc1.exec("");

        // 4. 2-byte start_guard_second sound rejection & 1-byte match preservation
        const urlRe = /^(?:(?:[hH][tT][tT][pP][sS]?|[fF][tT][pP]):\/\/|www\.[a-zA-Z0-9-]|(?:mailto|xmpp):)/;
        const u1 = urlRe.test("hello world");
        const u2 = urlRe.test("https://example.com");
        const u3 = urlRe.test("www.kodra.dev");
        const u4 = urlRe.test("h"); // len 1 must reject cleanly
        const ml1 = /^a$/m.test("b\na"); // 1-byte multiline match MUST NOT be rejected!
        const opt1 = /^(?:a|bc)/.test("a"); // 1-byte branch MUST NOT be rejected!

        // 5. ctor_lru compiled upgrade across repeated `new RegExp(pat, flags)`
        const dyn1 = new RegExp("num=(\\d+)", "g");
        const d1 = dyn1.exec("num=7")[1];
        const dyn2 = new RegExp("num=(\\d+)", "g");
        const d2 = dyn2.exec("num=42")[1];

        [
            mStickyMiss === null,
            mStickyHit[0] === " |" && stickyPipe.lastIndex === 5,
            unanch2Short.index,
            unanch2Long.index,
            sbShort.index,
            sbLong.index,
            scShort[0],
            scLong[0],
            mAncHit[0] === "!" && mAncHit[1] === "!",
            mAncMissStar === null,
            mAncMissEmpty === null,
            u1, u2, u3, u4, ml1, opt1,
            d1, d2
        ].join("|");
        "#,
    );
    assert_eq!(
        out,
        "true|true|1|40|2|40|x|!|true|true|true|false|true|true|false|true|true|7|42"
    );
}


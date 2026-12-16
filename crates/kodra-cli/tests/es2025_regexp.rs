use kodra_jit::CraneliftJit;
use kodra_vm::Vm;
use std::process::Command;

fn run_kodra(src: &str, use_jit: bool) -> Result<String, String> {
    let mut vm = Vm::new();
    vm.capture_output = true;
    vm.jit_enabled = use_jit;
    if use_jit {
        vm.set_jit_backend(Box::new(CraneliftJit::new().expect("CraneliftJit init")));
    }
    vm.eval(src).map_err(|e| format!("{e}"))?;
    Ok(vm.output_lines.join("\n"))
}

fn run_node(src: &str) -> String {
    let out = Command::new("node")
        .arg("-e")
        .arg(src)
        .output()
        .expect("node v24 must be installed for V8 parity tests");
    assert!(
        out.status.success(),
        "node failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout)
        .trim_end_matches('\n')
        .to_owned()
}

fn assert_v8_parity(name: &str, src: &str) {
    let v8 = run_node(src);
    let interp = run_kodra(src, false);
    let jit = run_kodra(src, true);

    let mut failures = Vec::new();
    match &interp {
        Ok(out) if out == &v8 => {}
        Ok(out) => failures.push(format!(
            "interpreter diverged from V8:\n--- V8 ---\n{v8}\n--- Kodra Interp ---\n{out}"
        )),
        Err(err) => failures.push(format!("interpreter error: {err}")),
    }
    match &jit {
        Ok(out) if out == &v8 => {}
        Ok(out) => failures.push(format!(
            "JIT diverged from V8:\n--- V8 ---\n{v8}\n--- Kodra JIT ---\n{out}"
        )),
        Err(err) => failures.push(format!("JIT error: {err}")),
    }
    if !failures.is_empty() {
        panic!("[{name}] V8 parity failure:\n{}", failures.join("\n\n"));
    }
}

fn assert_syntax_error_parity(name: &str, src: &str) {
    let node_out = Command::new("node")
        .arg("-e")
        .arg(src)
        .output()
        .expect("node v24 must be installed");
    assert!(
        !node_out.status.success(),
        "[{name}] expected Node/V8 to reject invalid syntax: {src}"
    );
    let kodra_res = run_kodra(src, false);
    assert!(
        kodra_res.is_err(),
        "[{name}] expected Kodra to reject invalid syntax: {src}, got Ok({kodra_res:?})"
    );
}

#[test]
fn parity_regexp_quantifiers_anchors_and_backtracking() {
    assert_v8_parity(
        "regexp_quantifiers_anchors_backtracking",
        r#"
        function run() {
          const out = [];
          // Dot & dotAll (s)
          out.push(/a.b/.test("a\nb"));
          out.push(/a.b/s.test("a\nb"));
          out.push(/a.b/.test("axb"));

          // Anchors ^ $ and multiline (m)
          out.push(/^foo/.test("foo\nbar"));
          out.push(/^bar/.test("foo\nbar"));
          out.push(/^bar/m.test("foo\nbar"));
          out.push(/foo$/.test("foo\nbar"));
          out.push(/foo$/m.test("foo\nbar"));

          // Word boundaries \b \B
          out.push(/\bcat\b/.test("the cat sat"));
          out.push(/\bcat\b/.test("concatenate"));
          out.push(/\Bcat\B/.test("concatenate"));
          out.push(/\Bcat\B/.test("the cat sat"));

          // Greedy vs lazy quantifiers
          out.push(/a+/.exec("aaaa")[0]);
          out.push(/a+?/.exec("aaaa")[0]);
          out.push(/a+a/.exec("aaaa")[0]);
          out.push(/a+?a/.exec("aaaa")[0]);
          out.push(/a+?b/.exec("aaab")[0]);
          out.push(/<.*>/.exec("<a><b>")[0]);
          out.push(/<.*?>/.exec("<a><b>")[0]);
          out.push(/a{2,4}/.exec("aaaaa")[0]);
          out.push(/a{2,4}?/.exec("aaaaa")[0]);
          out.push(/a{3}/.exec("aaaaa")[0]);
          out.push(/a{3,}/.exec("aaaaa")[0]);
          out.push(/a??b/.exec("ab")[0]);
          out.push(/a?b/.exec("ab")[0]);

          // True backtracking & zero-width loop edge cases
          out.push(/(a|ab)c/.exec("abc")[0]);
          out.push(/(ab|a)c/.exec("abc")[0]);
          const z1 = /(a*)*/.exec("");
          out.push(z1[0] + "|" + String(z1[1]));
          const z2 = /(a*)+/.exec("");
          out.push(z2[0] + "|" + String(z2[1]));
          const z3 = /(?:(a)|(b))*/.exec("ab");
          out.push(z3[0] + "|" + String(z3[1]) + "|" + String(z3[2]));
          const z4 = /(a?){2,3}/.exec("");
          out.push(z4[0] + "|" + String(z4[1]));

          return out.join(",");
        }
        for (let i = 0; i < 3; i++) console.log(run());
        "#,
    );
}

#[test]
fn parity_regexp_char_classes_escapes_and_flags() {
    assert_v8_parity(
        "regexp_char_classes_escapes_flags",
        r#"
        const out = [];
        out.push(/[a-z0-9_]+/.exec("!!foo_42!!")[0]);
        out.push(/[^0-9]+/.exec("123abc456")[0]);
        out.push(/[^]/.test("\n"));
        out.push(/[-a]/.test("-"), /[a-]/.test("-"));
        out.push(/[\b]/.test("\x08"), /[\b]/.test("b"));
        out.push(/\d+-\D+-\w+-\W+-\s+-\S+/.exec("12-xy-ab_3-!!-  -zz")[0]);
        out.push(/\n\r\t\f\v\0/.test("\n\r\t\f\v\0"));
        out.push(/\x41\u0042/.exec("AB")[0]);
        out.push(/\u{1F600}/u.test("hi 😀!"));
        out.push(/\.\*\+\?\\\/\(\)\[\]/.test(".*?\\/()[]"));
        out.push(/[a-f]+/i.exec("0xDeAdBeEf")[0]);
        out.push(/^hello$/i.test("HeLLo"));
        out.push(/a\/b/.test("a/b"));

        // Properties & canonical flags order
        const r1 = /a\/b/migsu;
        out.push(r1.source, r1.flags, r1.global, r1.ignoreCase, r1.multiline, r1.dotAll, r1.unicode, r1.sticky, r1.toString());
        const r2 = new RegExp("", "yi");
        out.push(r2.source, r2.flags, r2.sticky, r2.ignoreCase, r2.global, r2.toString());
        const r3 = new RegExp("a/b", "g");
        out.push(r3.source, r3.toString());
        const r4 = new RegExp(r1, "i");
        out.push(r4.source, r4.flags, r4.global, r4.ignoreCase);
        const r5 = RegExp(r1);
        out.push(r5.source, r5.flags);

        // Invalid syntax & flags -> SyntaxError
        const badCases = [
          () => new RegExp("["),
          () => new RegExp("("),
          () => new RegExp("*abc"),
          () => new RegExp("a", "z"),
          () => new RegExp("a", "gg"),
          () => new RegExp("[z-a]"),
          () => new RegExp("a{5,2}"),
        ];
        for (const fn of badCases) {
          try {
            fn();
            out.push("NOERR");
          } catch (e) {
            out.push(e.name + ":" + (e instanceof SyntaxError) + ":" + (e instanceof Error));
          }
        }
        console.log(out.join("|"));
        "#,
    );
}

#[test]
fn parity_regexp_groups_backrefs_lookaround_and_last_index() {
    assert_v8_parity(
        "regexp_groups_backrefs_lookaround",
        r#"
        const out = [];

        // Capturing, non-capturing, nested captures
        const m1 = /((a)(?:b)(c))/.exec("xxabcyy");
        out.push(m1[0], m1[1], m1[2], m1[3], m1.index, m1.input);

        // Backreferences (including unmatched backref = empty string & case-insensitive)
        out.push(/(\w+)\s+\1/.exec("the the cat")[0]);
        out.push(/(\w+)\s+\1/i.exec("Hello HELLO")[0]);
        out.push(/(a)?\1b/.exec("b")[0]);
        out.push(/(a)?\1b/.exec("aab")[0]);
        out.push(/(a)(b)(c)(d)(e)(f)(g)(h)(i)\9\1/.exec("abcdefghija") === null);
        out.push(/(a)(b)(c)(d)(e)(f)(g)(h)(i)\9\1/.exec("abcdefghiia")[0]);

        // Named groups & named backrefs
        const mNamed = /(?<word>\w+)=\k<word>/.exec("foo=foo");
        out.push(mNamed[0], mNamed[1], mNamed.groups.word);

        // Positive & negative lookahead
        out.push(/foo(?=bar)/.exec("foobar")[0]);
        out.push(/foo(?=bar)/.exec("foobaz") === null);
        out.push(/foo(?!bar)/.exec("foobaz")[0]);
        out.push(/foo(?!bar)/.exec("foobar") === null);
        const laCap = /(?=(a+))a*b/.exec("aaab");
        out.push(laCap[0], laCap[1]);

        // Positive & negative lookbehind
        out.push(/(?<=\$)\d+/.exec("price $42")[0]);
        out.push(/(?<!\$)\d+/.exec("price $42 and 99")[0]);

        // Global exec loop & lastIndex sync
        const rg = /\d+/g;
        const found = [];
        let m;
        while ((m = rg.exec("a10b200c3")) !== null) {
          found.push(m[0] + "@" + m.index + "->" + rg.lastIndex);
        }
        out.push(found.join(";"), rg.lastIndex);

        // Sticky (y) flag & manual lastIndex
        const ry = /\w+/y;
        ry.lastIndex = 4;
        const my1 = ry.exec("foo bar baz");
        const my2 = ry.exec("foo bar baz"); // space at 7 fails sticky!
        out.push(my1[0] + "@" + my1.index, String(my2), ry.lastIndex);

        // test() updates lastIndex for g and y
        const rt = /ab/g;
        out.push(rt.test("ab_ab"), rt.lastIndex, rt.test("ab_ab"), rt.lastIndex, rt.test("ab_ab"), rt.lastIndex);

        // ReDoS safety (must finish cleanly without hanging)
        out.push(/(a+)+b/.test("aaaaaaaaaaaaaaaaaaaa!"));

        console.log(out.join("|"));
        "#,
    );
}

#[test]
fn parity_string_match_matchall_search_replace_and_split() {
    assert_v8_parity(
        "string_regexp_methods",
        r#"
        const out = [];

        // String.prototype.match
        out.push("a1b22c333".match(/\d+/g).join(","));
        const mOne = "a1b22".match(/(\w)(\d+)/);
        out.push(mOne[0], mOne[1], mOne[2], mOne.index, mOne.input);
        out.push(String("abc".match(/\d+/g)));
        out.push("hello world".match("wor")[0]);
        out.push("ab".match(/a*/g).join("|"));

        // String.prototype.matchAll
        const rxAll = /(\w)=(\d+)/g;
        rxAll.lastIndex = 2;
        const allPairs = [];
        for (const m of "x=1 a=20 b=300".matchAll(rxAll)) {
          allPairs.push(m[1] + ":" + m[2] + "@" + m.index);
        }
        out.push(allPairs.join(";"), rxAll.lastIndex);
        let maErr = "";
        try { "abc".matchAll(/a/); } catch (e) { maErr = e.name + ":" + (e instanceof TypeError); }
        out.push(maErr);

        // String.prototype.search
        const rxSearch = /world/g;
        rxSearch.lastIndex = 99;
        out.push("hello world".search(rxSearch), rxSearch.lastIndex, "hello".search(/xyz/));

        // String.prototype.replace & replaceAll with patterns, $ substitutions, and functions
        out.push("abc".replace("b", "[$&|$`|$'|$$|$1]"));
        out.push("John Smith".replace(/(\w+)\s+(\w+)/, "$2, $1"));
        out.push("a1 b22 c333".replace(/([a-z])(\d+)/g, "$1:$2($&)"));
        out.push("a1 b22".replaceAll(/([a-z])(\d+)/g, "$2-$1"));
        out.push("ab".replaceAll("", "-"));
        out.push("foo bar baz".replace(/(\w+)/g, (match, p1, off, str) => p1.toUpperCase() + "@" + off + "/" + str.length));
        out.push("hello world".replace("world", (m, off, s) => m.toUpperCase() + ":" + off + ":" + s.length));
        out.push("2026-12-13".replace(/(?<y>\d{4})-(?<m>\d{2})-(?<d>\d{2})/, "$<d>/$<m>/$<y>"));
        out.push("a".replace(/(a)|(b)/, "[$1][$2]"));
        let raErr = "";
        try { "abc".replaceAll(/a/, "x"); } catch (e) { raErr = e.name + ":" + (e instanceof TypeError); }
        out.push(raErr);

        // String.prototype.split with RegExp, captures, and limit
        out.push("a, b;  c".split(/[,;]\s*/).join("|"));
        out.push("a1b2c".split(/(\d)/).join("|"));
        out.push("a1b2c".split(/(\d)/, 3).join("|"));
        out.push("a,b;c".split(/(,)|(;)/).map(x => String(x)).join("|"));
        out.push("camelCaseWord".split(/(?=[A-Z])/).join("-"));
        out.push("".split(/(?:)/).length, "".split(/a/).length, "a,b".split(/,/, 0).length);

        console.log(out.join(" || "));
        "#,
    );
}

#[test]
fn parity_object_descriptors_integrity_and_prototypes() {
    assert_v8_parity(
        "object_descriptors_integrity",
        r#"
        const out = [];

        // defineProperties + create(proto, props)
        const base = { inherited: 10 };
        const obj = Object.create(base, {
          a: { value: 1, writable: true, enumerable: true, configurable: true },
          b: { value: 2, writable: true, enumerable: true, configurable: true },
        });
        Object.defineProperties(obj, {
          c: { value: 3 },
          doubleA: { get() { return this.a * 2; } },
        });
        out.push(obj.inherited, obj.a, obj.b, obj.c, obj.doubleA);
        out.push(base.isPrototypeOf(obj), Object.prototype.isPrototypeOf(obj), obj.isPrototypeOf(base));

        // getOwnPropertyDescriptor & getOwnPropertyDescriptors
        const dA = Object.getOwnPropertyDescriptor(obj, "a");
        const dAcc = Object.getOwnPropertyDescriptor(obj, "doubleA");
        const dMiss = Object.getOwnPropertyDescriptor(obj, "inherited");
        const dArrLen = Object.getOwnPropertyDescriptor([10, 20], "length");
        const dArr0 = Object.getOwnPropertyDescriptor([10, 20], 0);
        const dStrLen = Object.getOwnPropertyDescriptor("hi", "length");
        const dStr1 = Object.getOwnPropertyDescriptor("hi", 1);
        out.push(dA.value, dA.enumerable, typeof dAcc.get, String(dAcc.set), String(dMiss));
        out.push(dArrLen.value, dArrLen.enumerable, dArrLen.configurable, dArr0.value, dArr0.enumerable);
        out.push(dStrLen.value, dStrLen.writable, dStr1.value, dStr1.enumerable);

        const descs = Object.getOwnPropertyDescriptors({ x: 7, y: 8 });
        out.push(descs.x.value, descs.y.value);

        // propertyIsEnumerable, hasOwnProperty, hasOwn, valueOf
        out.push(
          obj.propertyIsEnumerable("a"),
          obj.propertyIsEnumerable("inherited"),
          [1, 2].propertyIsEnumerable(0),
          [1, 2].propertyIsEnumerable("length"),
          Object.hasOwn(obj, "a"),
          Object.hasOwn(obj, "inherited"),
          obj.valueOf() === obj
        );

        // preventExtensions, seal, freeze, isExtensible, isSealed, isFrozen
        const o1 = { k: 1 };
        out.push(Object.isExtensible(o1), Object.isSealed(o1), Object.isFrozen(o1));
        Object.preventExtensions(o1);
        out.push(Object.isExtensible(o1), Object.isSealed(o1), Object.isFrozen(o1));
        let extErr = false;
        try { Object.defineProperty(o1, "newKey", { value: 9 }); } catch (e) { extErr = e instanceof TypeError; }
        out.push(extErr);

        const empty = {};
        Object.preventExtensions(empty);
        out.push(Object.isExtensible(empty), Object.isSealed(empty), Object.isFrozen(empty));

        const o2 = { k: 1 };
        Object.seal(o2);
        out.push(Object.isExtensible(o2), Object.isSealed(o2), Object.isFrozen(o2));

        const o3 = { k: 1 };
        Object.freeze(o3);
        out.push(Object.isExtensible(o3), Object.isSealed(o3), Object.isFrozen(o3));

        // Primitives
        out.push(Object.isExtensible(42), Object.isSealed(42), Object.isFrozen(42));

        console.log(out.join(","));
        "#,
    );
}

#[test]
fn parity_es2025_array_string_number_boolean_error_uri_and_math() {
    assert_v8_parity(
        "es2025_builtins_suite",
        r#"
        const out = [];

        // Array: copyWithin, toSpliced, toReversed, toSorted, with, entries/keys/values, flat(Infinity)
        out.push([1, 2, 3, 4, 5].copyWithin(0, 3).join("-"));
        out.push([1, 2, 3, 4, 5].copyWithin(0, 3, 4).join("-"));
        out.push([1, 2, 3, 4, 5].copyWithin(-2, -3, -1).join("-"));
        out.push([1, 2, 3, 4, 5].copyWithin(2, 0, 3).join("-"));
        const orig = [10, 20, 30, 40];
        out.push(orig.toSpliced(1, 2, 99, 100).join("-"));
        out.push(orig.toSpliced(-1, 1).join("-"));
        out.push(orig.toSpliced(2).join("-"));
        out.push(orig.toSpliced().join("-"));
        out.push(orig.join("-"));
        out.push([1, [2, [3, [4, [5]]]]].flat(Infinity).join("-"));

        // String: substr, trimLeft, trimRight, localeCompare, valueOf, normalize, isWellFormed, toWellFormed, String.raw
        out.push("abcdefgh".substr(2, 3), "abcdefgh".substr(-3, 2), "abcdefgh".substr(5), "abcdefgh".substr(2, -1));
        out.push("  hi  ".trimLeft(), "  hi  ".trimRight());
        out.push(
          Math.sign("a".localeCompare("b")),
          Math.sign("b".localeCompare("a")),
          "a".localeCompare("a"),
          Math.sign("a".localeCompare("A")),
          Math.sign("a".localeCompare("B"))
        );
        out.push("abc".valueOf(), "abc".normalize("NFC"), "abc".isWellFormed(), "abc".toWellFormed());
        let normErr = false;
        try { "a".normalize("BAD"); } catch (e) { normErr = e instanceof RangeError; }
        out.push(normErr);
        out.push(String.raw({ raw: ["a", "b", "c"] }, 1, 2));
        out.push(String.raw`Hi\n${2 + 3}\t\\end`);

        // Number: toExponential, toPrecision, valueOf, toString(radix)
        out.push(
          (77.1234).toExponential(),
          (77.1234).toExponential(2),
          (0).toExponential(),
          (-0).toExponential(2),
          (100).toExponential(),
          (Infinity).toExponential(2)
        );
        out.push(
          (123.456).toPrecision(),
          (123.456).toPrecision(4),
          (123.456).toPrecision(2),
          (0.000123).toPrecision(2),
          (0.000000123).toPrecision(2),
          (0).toPrecision(3),
          (NaN).toPrecision(2)
        );
        out.push((42).valueOf(), (0.5).toString(2), (-255.75).toString(16), (123456).toString(36));
        let radErr = 0;
        for (const r of [1, 37, 0, -2, NaN, Infinity]) {
          try { (10).toString(r); } catch (e) { if (e instanceof RangeError) radErr++; }
        }
        out.push(radErr);

        // Boolean
        out.push(
          Boolean(0), Boolean(1), Boolean(""), Boolean("x"),
          Boolean.prototype.toString.call(true),
          Boolean.prototype.toString.call(false),
          Boolean.prototype.valueOf.call(true),
          true.valueOf(), false.valueOf()
        );

        // Error hierarchy & Error.isError & Error.prototype.toString
        const e0 = new Error("base");
        const e1 = new TypeError("t");
        const e2 = new RangeError("r");
        const e3 = new ReferenceError("ref");
        const e4 = new SyntaxError("syn");
        const e5 = new URIError("uri");
        const e6 = new EvalError("ev");
        out.push(
          Error.isError(e0), Error.isError(e1), Error.isError(e5), Error.isError({}), Error.isError(null),
          e1 instanceof TypeError, e1 instanceof Error, e1 instanceof RangeError,
          e5 instanceof URIError, e5 instanceof Error,
          e6 instanceof EvalError, e6 instanceof Error,
          e0.toString(), e1.toString(), e5.toString(), new Error().toString(), new EvalError().toString()
        );

        // encodeURI / decodeURI
        const uri = "https://example.com/a b?q=1&x=é#frag";
        const encUri = encodeURI(uri);
        out.push(encUri, decodeURI(encUri));
        out.push(decodeURI("https://example.com/a%20b%2Fc%3Fd%23e"));
        let badUri = 0;
        for (const bad of ["%", "%2", "%ZZ", "%E0%A4%A"]) {
          try { decodeURI(bad); } catch (e) { if (e instanceof URIError && e instanceof Error) badUri++; }
        }
        out.push(badUri);

        // Function
        function myNamedFn(a, b) { return a + b; }
        out.push(typeof Function, myNamedFn instanceof Function, myNamedFn.name, myNamedFn.bind(null).name);
        out.push(typeof Function.prototype.toString.call(myNamedFn));

        // Complete Math coverage
        out.push(
          Math.acosh(1),
          Math.asinh(0),
          Math.atanh(0),
          Math.expm1(0),
          Math.log1p(0),
          Math.abs(Math.acosh(2) - Math.log(2 + Math.sqrt(3))) < 1e-12,
          Math.abs(Math.asinh(1) - Math.log(1 + Math.SQRT2)) < 1e-12,
          Math.abs(Math.atanh(0.5) - 0.5 * Math.log(3)) < 1e-12,
          Math.abs(Math.expm1(1) - (Math.E - 1)) < 1e-12,
          Math.abs(Math.log1p(1) - Math.LN2) < 1e-12
        );
        out.push(
          Math.f16round(1.5),
          Math.f16round(1.337),
          Math.f16round(65504),
          Math.f16round(65520),
          Math.f16round(1e-8),
          Object.is(Math.f16round(-0), -0),
          Math.f16round(2 ** -24),
          Math.f16round(2 ** -25),
          Number.isNaN(Math.f16round(NaN))
        );
        out.push(
          Object.is(Math.round(-0.5), -0),
          Object.is(Math.round(-0.1), -0),
          Math.round(0.49999999999999994),
          Number.isNaN(Math.pow(1, Infinity)),
          Number.isNaN(Math.pow(-1, -Infinity)),
          Math.pow(NaN, 0)
        );

        console.log(out.join("|"));
        "#,
    );
}

#[test]
fn parity_lexer_and_parser_edge_cases() {
    assert_v8_parity(
        "lexer_parser_hardening",
        r#"
        const out = [];

        // Contextual keywords as property names AND identifiers
        const from = 1;
        const as = 2;
        const of = 3;
        const get = 4;
        const set = 5;
        const static = 6;
        const target = 7;
        const meta = 8;
        const async = 9;
        const yield = 10;
        const await = 11;
        out.push(from + as + of + get + set + static + target + meta + async + yield + await);

        const obj = { from: 1, async: 2, default: 3, of: 4, as: 5, get: 6, set: 7, static: 8, target: 9, meta: 10, let: 11, yield: 12, await: 13 };
        out.push(obj.of, obj.from, obj.async, obj.default, obj.let, obj.yield, obj.await);

        // Arrow with single parameter named `async`
        const fAsyncParam = async => async * 3;
        out.push(fAsyncParam(7));

        // Unicode identifier escape sequences
        const \u0061 = 10;
        const b\u{63} = 20;
        out.push(a + bc, \u{61} + \u0062c);

        // Numeric literal edge cases
        out.push(010, 077, 08, 09, 0b101, 0o77, 0xFF, 1e+5, .5, 5., 1_000_000, 0xFF_00, 0b1010_0101, 0o7_7, 123..toString(16));

        // Regex vs division disambiguation
        function retRx() { return /abc/g; }
        out.push(retRx().test("xxabcxx"));
        let condHit = false;
        if (true) /xyz/.test("123xyz");
        if (true) condHit = /xyz/.test("123xyz");
        out.push(condHit);
        const rxArr = [/a/, /b/];
        out.push(rxArr[0].test("a"), rxArr[1].test("b"));
        const xRx = /a\/b/i;
        out.push(xRx.test("A/B"));
        const eqRx = /=foo/i;
        out.push(eqRx.test("=FOO"));
        const numA = 100, numB = 5, numC = 2;
        out.push(numA / numB / numC);

        // `do { ... } while (...)` without trailing semicolon (ASI!) followed by regex
        let dw = 0;
        do { dw++; } while (dw < 3)
        /abc/.test("abc");
        out.push(dw);

        // `new.target` expression in normal function call
        function checkTarget() { return typeof new.target; }
        out.push(checkTarget());

        // Empty statements, `for (;;)`, labeled loops with break & continue
        ; ;
        let emptyIf = 0;
        if (false); else emptyIf = 1;
        let inf = 0;
        for (;;) {
          inf++;
          if (inf === 4) break;
        }
        let pairs = [];
        outer: for (let i = 0; i < 3; i++) {
          for (let j = 0; j < 3; j++) {
            if (j === 1) continue outer;
            if (i === 2) break outer;
            pairs.push(i + ":" + j);
          }
        }
        out.push(emptyIf, inf, pairs.join(","));

        // Optional catch binding (ES2019)
        let caughtNoParam = false;
        let finRan = false;
        try {
          throw new Error("ignored");
        } catch {
          caughtNoParam = true;
        } finally {
          finRan = true;
        }
        out.push(caughtNoParam, finRan);

        console.log(out.join("|"));
        "#,
    );
}

#[test]
fn parity_lexer_syntax_error_rejections() {
    assert_syntax_error_parity("empty_binary", "0b");
    assert_syntax_error_parity("empty_octal", "0o");
    assert_syntax_error_parity("empty_hex", "0x");
    assert_syntax_error_parity("double_underscore", "1__0");
    assert_syntax_error_parity("leading_zero_underscore", "0_1");
    assert_syntax_error_parity("trailing_underscore", "1_");
    assert_syntax_error_parity("invalid_binary_digit", "0b12");
    assert_syntax_error_parity("invalid_octal_digit", "0o78");
    assert_syntax_error_parity("invalid_hex_trailing_ident", "0x1g");
    assert_syntax_error_parity("duplicate_regex_flag", "/abc/gg");
    assert_syntax_error_parity("invalid_regex_flag", "/abc/z");
}

#[test]
fn parity_regexp_jit_hot_loops_and_tricky_edge_cases() {
    assert_v8_parity(
        "regexp_jit_hot_loops_and_edges",
        r##"
        // Hot function compiled by Cranelift JIT exercising RegExp properties, exec, replace, split
        function parseLogLine(line) {
          const re = /^\[(\w+)\]\s+(\d{4}-\d{2}-\d{2})\s+([^:]+):\s*(.*)$/;
          const m = re.exec(line);
          if (!m) return "INVALID";
          const level = m[1].toLowerCase();
          const date = m[2].replace(/(\d{4})-(\d{2})-(\d{2})/, "$3/$2/$1");
          const tags = m[3].split(/\s*,\s*/).join("+");
          const msg = m[4].replace(/\b(\d+)\b/g, (n) => "#" + (Number(n) * 2));
          return level + "|" + date + "|" + tags + "|" + msg;
        }

        const lines = [
          "[INFO] 2026-12-13 auth, api: login user 42 took 15ms",
          "[WARN] 2026-12-14 db , cache: retry 3 of 5",
          "not a valid log line",
          "[ERROR] 2026-01-02 billing: invoice 100 failed with code 503",
        ];
        for (let round = 0; round < 4; round++) {
          const res = lines.map(parseLogLine);
          if (round === 0 || round === 3) {
            console.log(res.join(" ;; "));
          }
        }

        // Stateful global regex in a hot JIT loop verifying lastIndex accessor stays uncached/live
        function countTokens(text) {
          const rx = /[a-z]+/gi;
          let count = 0;
          let lastEnd = 0;
          while (rx.test(text)) {
            count++;
            lastEnd = rx.lastIndex;
          }
          return count + ":" + lastEnd + ":" + rx.lastIndex;
        }
        for (let i = 0; i < 4; i++) {
          console.log(countTokens("Alpha 123 Beta 456 Gamma!"));
        }

        // Empty-match alternation, Unicode emoji indices, and complex lookaround
        const em = /😀(\w+)/.exec("hi 😀ok!");
        console.log(em[0], em[1], em.index);
        console.log("ab".replace(/(?=.)/g, "|"));
        console.log("foobar foobaz".match(/foo(?=bar)/g).join(","));
        console.log("100USD 200EUR 300USD".match(/\d+(?=USD)/g).join(","));
        console.log("$10 €20 $30".match(/(?<=\$)\d+/g).join(","));
        "##,
    );
}

#[test]
fn parity_regexp_unicode_properties_v_flag_modifiers_lookbehind_and_dup_names() {
    assert_v8_parity(
        "regexp_unicode_v_modifiers_lookbehind_dupnames",
        r#"
        const out = [];

        // Unicode property escapes: General_Category, Binary, Script, Script_Extensions
        out.push(/^\p{Lu}+$/u.test("ABCΩД"), /^\p{Lu}+$/u.test("ABc"));
        out.push(/^\p{gc=LC}+$/u.test("AaǅΩω"), /^\p{AHex}+$/u.test("09afAF"));
        out.push(/^\p{sc=Grek}+$/u.test("Αλφα"), /\p{scx=Deva}/u.test("\u0964"));
        out.push(/\p{Emoji_Presentation}/u.test("hi 😀!"), /\P{ASCII}/u.test("café"));

        // ES2024 `v` flag (unicodeSets): set subtraction, intersection, \q{} string disjunction, RGI_Emoji
        out.push(/^[\p{ASCII}--[0-9]]+$/v.test("abcXYZ_-"), /^[\p{ASCII}--[0-9]]+$/v.test("abc1"));
        out.push(/^[\p{Script=Greek}&&\p{Lu}]+$/v.test("ΑΒΓΩ"), /^[\p{Script=Greek}&&\p{Lu}]+$/v.test("αβγ"));
        out.push(/^[\q{abc|ab|a}]c$/v.test("abc"), /^[\q{abc|ab|a}]c$/v.test("abcc"), /^[\q{abc|ab|a}]c$/v.test("c"));
        out.push(/^\p{RGI_Emoji}$/v.test("😀"), /^\p{RGI_Emoji}$/v.test("\u{1F1E7}\u{1F1F7}"));
        out.push(/^\p{RGI_Emoji}$/v.test("1\uFE0F\u20E3"), /^\p{RGI_Emoji}$/v.test("\u{1F468}\u200D\u{1F4BB}"));
        out.push(/[^[\p{ASCII}&&\p{RGI_Emoji}]]/v.test("a"));

        // u-mode vs v-mode \P{Ll} under /i & Kelvin/long-s folding
        out.push(/\P{Ll}/iu.test("a"), /\P{Ll}/iv.test("a"), /\P{Ll}/iv.test("1"));
        out.push(/^\w+$/iv.test("k\u212As\u017F"), /^\w+$/iu.test("k\u212As\u017F"));

        // ES2025 modifiers: (?i:...), (?-s:...), (?m:...) + non-Unicode UTF-16 dot
        out.push(/^(?i:abc)def$/.test("ABCdef"), /^(?i:abc)def$/.test("ABCDEF"));
        out.push(/^(?-s:.)+$/s.test("a\nb"), /^(?s:.)+$/.test("a\nb"));
        out.push(/^..$/.test("😀"), /^.$/u.test("😀"));

        // True backward lookbehind (alternations, captures, backreferences inside lookbehind)
        const lb1 = /(?<=(ab|b))c/.exec("abc");
        out.push(lb1[0], lb1[1]);
        const lb2 = /(?<=\1(\w))x/.exec("aax");
        out.push(lb2[0], lb2[1]);
        const lb3 = /(?<=(a+))b/.exec("aaab");
        out.push(lb3[0], lb3[1]);

        // ES2025 duplicate named capture groups across branches (backref + replace $<name>)
        out.push(/(?:(?<x>a)|(?<x>b))\k<x>/.test("aa"), /(?:(?<x>a)|(?<x>b))\k<x>/.test("bb"));
        out.push(/(?:(?<x>a)|(?<x>b))\k<x>/.test("ab"));
        out.push("2026-12".replace(/(?<v>\d{4})-(?<m>\d{2})|(?<m>\d{2})\/(?<v>\d{4})/, "$<v>:$<m>"));
        out.push("12/2026".replace(/(?<v>\d{4})-(?<m>\d{2})|(?<m>\d{2})\/(?<v>\d{4})/, "$<v>:$<m>"));

        console.log(out.join("|"));
        "#,
    );

    // ES2024 `v`-flag early syntax error parity
    assert_syntax_error_parity("v_flag_with_u", "/a/uv");
    assert_syntax_error_parity("v_negated_string_prop", r"/[^\p{RGI_Emoji}]/v");
    assert_syntax_error_parity("v_negated_q_string", r"/[^[\q{ab}]]/v");
    assert_syntax_error_parity("v_triple_amp", "/[a&&&b]/v");
    assert_syntax_error_parity("v_mixed_range_sub", "/[a-z--b]/v");
    assert_syntax_error_parity("dup_named_same_branch", "/(?<x>a)(?<x>b)/");
}

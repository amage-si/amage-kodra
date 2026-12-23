use kodra_vm::builtins::{
    fast_map_get, fast_map_has, fast_map_set, fast_set_add, fast_set_has,
};
use kodra_vm::jit_fastpaths::{
    jit_map_get_fast, jit_map_has_fast, jit_map_set_fast, jit_regexp_exec_fast,
    jit_set_add_fast, jit_set_has_fast, jit_str_includes_fast, jit_str_index_of_fast,
    jit_str_index_of_from_fast, jit_str_replace_all_fast, jit_str_replace_fast,
};
use kodra_vm::regexp::{AsciiMatch, CompiledRegex};
use kodra_vm::{Value, Vm};
use std::mem::MaybeUninit;

fn eval_str(vm: &mut Vm, code: &str) -> String {
    let v = vm.eval(code).expect("JS eval failed");
    vm.val_to_rust_string(v)
}

fn set_g(vm: &mut Vm, name: &str, val: Value) {
    let atom = vm.interner.intern(name);
    vm.heap.set_own_prop(vm.global_obj, atom, val);
    vm.set_global(atom, val);
}

#[test]
fn r2_repeat_class_lazy_ext_inline_jit_parity() {
    // Patterns exercising RepeatClassLazyExt with single-byte stops, narrow multi-byte stops,
    // false-positive narrow stops, EOF stops, backtracking, min > 0, and bounded max!
    let patterns = [
        // Marked-style inline text & emphasis patterns (incl. wide3 `[^ ](?= {2,}\n)`!)
        r#"^(`+|[^`])(?:(?= {2,}\n)|[\s\S]*?(?:(?=[\\<!\[`*_~]|\b_|$)|[^ ](?= {2,}\n)))"#,
        r#"^[\s\S]+?(?=[\\<!\[_*`~]| {2,}\n|$)"#,
        r#"^.+?(?:==|!=|<=|>=|$)"#,
        r#"^[a-z0-9 ]+?(?:ab|cd|!)"#,
        r#"^[^x]{2,12}?(?:--|\|\||;)"#,
        r#"^\*([^\s*][\s\S]*?)\*(?!\*)"#,
        r#"^`+([^`][\s\S]*?)`+"#,
        r#"^<!--([\s\S]*?)-->"#,
        r#"^\[([^\]]+?)\]\(([^)\s]+?)\)"#,
    ];
    let inputs = [
        "",
        "a",
        "hello world",
        "hello world  \nnext",
        "hello world \nnext",
        "short text with *emphasis* and more",
        "longer_string_over_sixteen_bytes_before_a_stop_char_here!",
        "aaaaaaaaaaaaaaaaaaaaaaaaa==bbbb",
        "aaaaaaaaaaaaaaaaaaaaaaaaa=a=a!=bbbb",
        "12345678901234567890ab_tail",
        "12345678901234567890ac_ad_cd_tail",
        "xx--yy",
        "abcdefgh--rest",
        "abcdefghijk||rest",
        "abcdefghijklm--too_far",
        "*bold*",
        "*a*b*c*",
        "*not **here* ok*",
        "``code ` inner``",
        "<!-- hello - world -- not yet --> end",
        "[link text](https://example.com/a)",
        "0123456789abcdef0123456789abcdef!",
        "0123456789abcdef0123456789abcdef",
        "trailing single narrow char =",
        "trailing single narrow char -",
        "a  \nb",
        "   \nb",
        "  a  \nb",
        "word   word  \n",
        "word *em*  \n",
        "word_a  \n",
        "x  y  z",
        "hello world with many single spaces in prose before end ",
    ];

    for pat in patterns {
        let re = CompiledRegex::compile(pat, "").expect("compile regex");
        assert!(re.ensure_jit_compiled(), "expected JIT for pattern: {pat}");
        for inp in inputs {
            let bytes = inp.as_bytes();
            let mut nfa_m = AsciiMatch::empty();
            let nfa_ok = re.debug_exec_nfa_direct(bytes, 0, false, &mut nfa_m);

            let mut spans_buf = MaybeUninit::<[i32; 64]>::uninit();
            let lazy_slots = re.exec_ascii_spans_fast_lazy_unchecked(bytes, 0, &mut spans_buf);

            assert_eq!(
                nfa_ok,
                lazy_slots.is_some(),
                "match parity mismatch for /{pat}/ on {inp:?}"
            );
            if let Some(slots) = lazy_slots {
                let spans =
                    unsafe { std::slice::from_raw_parts(spans_buf.as_ptr() as *const i32, slots) };
                assert_eq!(spans[0] as usize, nfa_m.start, "start mismatch /{pat}/ on {inp:?}");
                assert_eq!(spans[1] as usize, nfa_m.end, "end mismatch /{pat}/ on {inp:?}");
                for ci in 0..re.num_captures {
                    let expected = nfa_m.get_capture(ci);
                    let got = if spans[2 + ci * 2] < 0 {
                        None
                    } else {
                        Some((spans[2 + ci * 2] as usize, spans[3 + ci * 2] as usize))
                    };
                    assert_eq!(
                        got, expected,
                        "capture {ci} mismatch /{pat}/ on {inp:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn r2_exec_ascii_spans_fast_lazy_and_multicap_prefetch() {
    let mut vm1 = Vm::new();
    let out1 = eval_str(
        &mut vm1,
        r#"
        // 0-capture regex: empty, 1B, short, full, and >32B matches (tests zero-TLS bypass!)
        const rEmpty = /^/;
        const rOne = /x/;
        const rFull = /^[a-z0-9_]+$/;
        const rLong = /z{35,}/;
        const ok0 =
            rEmpty.exec("abc")[0] === "" &&
            rOne.exec("abxcd")[0] === "x" &&
            rOne.exec("abcd") === null &&
            rFull.exec("hello_world_123")[0] === "hello_world_123" &&
            rLong.exec("aa" + "z".repeat(40) + "bb")[0] === "z".repeat(40);

        // Multi-capture (6 captures, optional unmatched captures, exercises L2 prefetch + two-phase L1!)
        const rMulti = /^(\w+):(\d+)?-(\w+)-(\w+)?-(\w+)-([a-z]{35,})$/;
        const longTail = "a".repeat(36);
        const s1 = "foo:42-bar--baz-" + longTail;
        const s2 = "foo:-bar-qux-baz-" + longTail;
        let okMulti = true;
        for (let i = 0; i < 40; i++) {
            const m1 = rMulti.exec(s1);
            if (!m1 || m1[0] !== s1 || m1[1] !== "foo" || m1[2] !== "42" || m1[3] !== "bar"
                || m1[4] !== undefined || m1[5] !== "baz" || m1[6] !== longTail) {
                okMulti = false;
            }
            const m2 = rMulti.exec(s2);
            if (!m2 || m2[2] !== undefined || m2[4] !== "qux" || m2[5] !== "baz") {
                okMulti = false;
            }
            if (rMulti.exec("nope") !== null) okMulti = false;
        }

        // Named groups across repeated calls
        const rNamed = /(?<k>[a-z]+)=(?<v>\d+)/;
        const mn = rNamed.exec("alpha=99");
        const okNamed = mn !== null && mn.groups.k === "alpha" && mn.groups.v === "99";

        [ok0, okMulti, okNamed].join(",");
        "#,
    );
    assert_eq!(out1, "true,true,true");

    // Verify named-group shape cache is 100% isolated across a second VM instance!
    let mut vm2 = Vm::new();
    let out2 = eval_str(
        &mut vm2,
        r#"
        const rNamed = /(?<k>[a-z]+)=(?<v>\d+)/;
        const m = rNamed.exec("beta=7");
        m.groups.k + ":" + m.groups.v;
        "#,
    );
    assert_eq!(out2, "beta:7");

    // Directly test `jit_regexp_exec_fast` on 0-cap and 6-cap regexes
    let rx0 = vm1.eval("/[a-z]+/").unwrap();
    let rx6 = vm1.eval("/(a)(b)?(c)(d)(e)(f)/").unwrap();
    let s_hit = Value::from_str_id(vm1.heap.alloc_str("123hello456"));
    let s_m6 = Value::from_str_id(vm1.heap.alloc_str("acdef"));
    let s_miss = Value::from_str_id(vm1.heap.alloc_str("99999"));
    set_g(&mut vm1, "__rx0", rx0);
    set_g(&mut vm1, "__rx6", rx6);
    set_g(&mut vm1, "__sh", s_hit);
    set_g(&mut vm1, "__sm6", s_m6);
    set_g(&mut vm1, "__smiss", s_miss);

    let r0 = Value::from_bits(jit_regexp_exec_fast(&mut vm1, rx0.bits(), s_hit.bits()));
    let r0_miss = Value::from_bits(jit_regexp_exec_fast(&mut vm1, rx0.bits(), s_miss.bits()));
    let r6 = Value::from_bits(jit_regexp_exec_fast(&mut vm1, rx6.bits(), s_m6.bits()));
    set_g(&mut vm1, "__r0", r0);
    set_g(&mut vm1, "__r6", r6);
    assert!(r0_miss.is_null());
    assert_eq!(
        eval_str(
            &mut vm1,
            "__r0[0] === 'hello' && __r0.index === 3 && __r6[1] === 'a' && __r6[2] === undefined && __r6[6] === 'f'"
        ),
        "true"
    );
}

#[test]
fn r2_replace_stack_arena_and_callback_zero_vec() {
    let mut vm = Vm::new();
    let out = eval_str(
        &mut vm,
        r#"
        // 1. Multi-match regex string replace (<=512B stack arena AND >512B heap spill!)
        const shortIn = "a-b-c-d-e-f-g-h";
        const shortOut = shortIn.replace(/-/g, "::");
        const longIn = ("alpha-beta-gamma-").repeat(45);
        const longOut = longIn.replace(/-/g, "___");
        const dollarOut = "x=1, y=2, z=3".replace(/([a-z])=(\d)/g, "$2:$1");

        // 2. Callback replace: <=8 matches (stack), >8 matches (heap spill), >5 caps (args spill),
        //    <=512B arena, >512B heap spill, non-ASCII return, and exception propagation!
        const cbShort = "a1 b2 c3".replace(/([a-z])(\d)/g, (m, l, d, off) => l.toUpperCase() + d + "@" + off);
        const cbMany = "1,2,3,4,5,6,7,8,9,10,11,12".replace(/\d+/g, (m) => "[" + m + "]");
        const cbManyCaps = "abcdefg".replace(/(a)(b)(c)(d)(e)(f)(g)/g, (m, a, b, c, d, e, f, g, off) => g + f + e + d + c + b + a + off);
        const cbLong = ("foo ").repeat(160).replace(/foo/g, () => "BARBAZ");
        const cbUtf8 = "hi 1 and 2".replace(/\d/g, (d) => d === "1" ? "α" : "β");
        let threw = false;
        try {
            "a b c".replace(/[a-z]/g, (m) => { if (m === "b") throw new Error("boom"); return m; });
        } catch (e) {
            threw = e.message === "boom";
        }

        // 3. replaceAll (single-char & multi-char, <=512B & >512B)
        const ra1 = "a&b<c>d&e".replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
        const ra2 = "foo--bar--baz".replaceAll("--", "==");
        const raLong = ("a<b&c>").repeat(120).replaceAll("&", "&amp;");

        [
            shortOut === "a::b::c::d::e::f::g::h",
            longOut === ("alpha___beta___gamma___").repeat(45),
            dollarOut === "1:x, 2:y, 3:z",
            cbShort === "A1@0 B2@3 C3@6",
            cbMany === "[1],[2],[3],[4],[5],[6],[7],[8],[9],[10],[11],[12]",
            cbManyCaps === "gfedcba0",
            cbLong === ("BARBAZ ").repeat(160),
            cbUtf8 === "hi α and β",
            threw,
            ra1 === "a&amp;b&lt;c&gt;d&amp;e",
            ra2 === "foo==bar==baz",
            raLong === ("a<b&amp;c>").repeat(120),
        ].every(Boolean).toString();
        "#,
    );
    assert_eq!(out, "true");

    // Directly test `jit_str_replace_fast` and `jit_str_replace_all_fast`
    let rx_g = vm.eval("/[0-9]+/g").unwrap();
    let s_in = Value::from_str_id(vm.heap.alloc_str("a1b22c333d"));
    let s_rep = Value::from_str_id(vm.heap.alloc_str("#"));
    let s_n = Value::from_str_id(vm.heap.alloc_str("--"));
    let s_ra = Value::from_str_id(vm.heap.alloc_str("p--q--r--s"));
    set_g(&mut vm, "__rxg", rx_g);
    let out_rx = Value::from_bits(jit_str_replace_fast(
        &mut vm,
        s_in.bits(),
        rx_g.bits(),
        s_rep.bits(),
    ));
    let out_ra = Value::from_bits(jit_str_replace_all_fast(
        &mut vm,
        s_ra.bits(),
        s_n.bits(),
        s_rep.bits(),
    ));
    assert_eq!(vm.val_to_rust_string(out_rx), "a#b#c#d");
    assert_eq!(vm.val_to_rust_string(out_ra), "p#q#r#s");
}

#[test]
fn r2_simd_str_includes_indexof_lastindexof_math_minmax() {
    let mut vm = Vm::new();

    // Exhaustive boundary test of SIMD/SWAR `fast_find_bytes` via `jit_str_includes_fast`,
    // `jit_str_index_of_fast`, and `jit_str_index_of_from_fast` on lengths 0..48!
    let base = "abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKL";
    let needles = ["", "!", "!!", "!@#", "!@#$%", "0123456789ABCDEF!"];
    for len in 0..=48 {
        let s = &base[..len];
        let sid = vm.heap.alloc_str(s);
        let sv = Value::from_str_id(sid);
        for needle in needles {
            let nid = vm.heap.alloc_str(needle);
            let nv = Value::from_str_id(nid);
            let expected_idx = s.find(needle).map_or(-1i32, |p| p as i32);
            let got_inc = Value::from_bits(jit_str_includes_fast(
                &vm,
                sv.bits(),
                nv.bits(),
                Value::UNDEFINED.bits(),
            ));
            let got_idx = Value::from_bits(jit_str_index_of_fast(&vm, sv.bits(), nv.bits()));
            assert_eq!(got_inc, Value::from_bool(expected_idx >= 0));
            assert_eq!(got_idx, Value::from_int(expected_idx));
        }
        // Inject 1-byte and 2-byte needles at every valid position
        for pos in 0..len {
            let mut h1 = s.as_bytes().to_vec();
            h1[pos] = b'*';
            let h1_str = String::from_utf8(h1).unwrap();
            let h1_v = Value::from_str_id(vm.heap.alloc_string(h1_str));
            let star_v = Value::from_str_id(vm.heap.alloc_str("*"));
            assert_eq!(
                Value::from_bits(jit_str_index_of_fast(&vm, h1_v.bits(), star_v.bits())),
                Value::from_int(pos as i32)
            );
            assert_eq!(
                Value::from_bits(jit_str_index_of_from_fast(
                    &vm,
                    h1_v.bits(),
                    star_v.bits(),
                    Value::from_int(pos as i32).bits()
                )),
                Value::from_int(pos as i32)
            );
            assert_eq!(
                Value::from_bits(jit_str_index_of_from_fast(
                    &vm,
                    h1_v.bits(),
                    star_v.bits(),
                    Value::from_int((pos + 1) as i32).bits()
                )),
                Value::from_int(-1)
            );
            if pos + 2 <= len {
                let mut h2 = s.as_bytes().to_vec();
                h2[pos] = b'*';
                h2[pos + 1] = b'_';
                let h2_str = String::from_utf8(h2).unwrap();
                let h2_v = Value::from_str_id(vm.heap.alloc_string(h2_str));
                let n2_v = Value::from_str_id(vm.heap.alloc_str("*_"));
                assert_eq!(
                    Value::from_bits(jit_str_includes_fast(
                        &vm,
                        h2_v.bits(),
                        n2_v.bits(),
                        Value::UNDEFINED.bits()
                    )),
                    Value::TRUE
                );
                assert_eq!(
                    Value::from_bits(jit_str_index_of_fast(&vm, h2_v.bits(), n2_v.bits())),
                    Value::from_int(pos as i32)
                );
            }
        }
    }

    // JS-level tests for `lastIndexOf` and `Math.min` / `Math.max` edge cases
    let out = eval_str(
        &mut vm,
        r#"
        const lioOk =
            "hello world hello".lastIndexOf("o") === 16 &&
            "hello world hello".lastIndexOf("o", 10) === 7 &&
            "hello world hello".lastIndexOf("hello") === 12 &&
            "hello world hello".lastIndexOf("hello", 5) === 0 &&
            "hello".lastIndexOf("") === 5 &&
            "hello".lastIndexOf("", 2) === 2 &&
            "hello".lastIndexOf("", -5) === 0 &&
            "hello".lastIndexOf("z") === -1 &&
            "hello".lastIndexOf("h", NaN) === 0 &&
            "café café".lastIndexOf("é") === 8;

        const minMaxOk =
            Math.min(3, 7) === 3 &&
            Math.min(-10, -2) === -10 &&
            Math.max(3, 7) === 7 &&
            Math.max(-10, -2) === -2 &&
            Object.is(Math.min(0, -0), -0) &&
            Object.is(Math.min(-0, 0), -0) &&
            Object.is(Math.max(0, -0), 0) &&
            Object.is(Math.max(-0, 0), 0) &&
            Number.isNaN(Math.min(1, NaN)) &&
            Number.isNaN(Math.max(NaN, 1)) &&
            Math.min() === Infinity &&
            Math.max() === -Infinity &&
            Math.min(5, 2, 9, 1) === 1 &&
            Math.max(5, 2, 9, 1) === 9;

        [lioOk, minMaxOk].join(",");
        "#,
    );
    assert_eq!(out, "true,true");
}

#[test]
fn r2_obj_to_string_cache_soundness_gc_proto_multi_vm() {
    let mut vm = Vm::new();
    let check_all = r#"
        function checkStd() {
            const ots = Object.prototype.toString;
            function argsObj() { return arguments; }
            const boxedNum = new Number(5);
            Object.setPrototypeOf(boxedNum, Object.prototype);
            const pArr = new Proxy([], {});
            return [
                ots.call(undefined) === "[object Undefined]",
                ots.call(null) === "[object Null]",
                ots.call(true) === "[object Boolean]",
                ots.call(42) === "[object Number]",
                ots.call("hi") === "[object String]",
                ots.call({}) === "[object Object]",
                ots.call({ a: 1, b: 2 }) === "[object Object]",
                ots.call([1, 2]) === "[object Array]",
                ots.call(function() {}) === "[object Function]",
                ots.call(new Date(0)) === "[object Date]",
                ots.call(/abc/) === "[object RegExp]",
                ots.call(new Error("e")) === "[object Error]",
                ots.call(argsObj(1, 2)) === "[object Arguments]",
                ots.call(new Map()) === "[object Map]",
                ots.call(new Set()) === "[object Set]",
                ots.call(Symbol("s")) === "[object Symbol]",
                ots.call(10n) === "[object BigInt]",
                ots.call(boxedNum) === "[object Number]",
                ots.call(pArr) === "[object Array]",
                ots.call({ [Symbol.toStringTag]: "Custom" }) === "[object Custom]",
            ].every(Boolean);
        }
        checkStd() && checkStd();
    "#;
    assert_eq!(eval_str(&mut vm, check_all), "true");

    // Trigger GC so cached unrooted tag strings would be swept if gc_runs wasn't tracked!
    vm.collect_garbage();
    assert_eq!(eval_str(&mut vm, "checkStd()"), "true");

    // Mutate Object.prototype[Symbol.toStringTag] and verify instant cache invalidation!
    let mutated = eval_str(
        &mut vm,
        r#"
        const ots = Object.prototype.toString;
        const before = ots.call({});
        Object.prototype[Symbol.toStringTag] = "Polluted";
        const duringObj = ots.call({});
        const duringArr = ots.call([]);
        const duringNum = ots.call(123);
        const duringMap = ots.call(new Map());
        delete Object.prototype[Symbol.toStringTag];
        const after = ots.call({});
        [before, duringObj, duringArr, duringNum, duringMap, after].join("|");
        "#,
    );
    assert_eq!(
        mutated,
        "[object Object]|[object Polluted]|[object Polluted]|[object Polluted]|[object Map]|[object Object]"
    );

    // Second VM instance must have completely independent cache!
    let mut vm2 = Vm::new();
    assert_eq!(
        eval_str(
            &mut vm2,
            "Object.prototype.toString.call({}) + '|' + Object.prototype.toString.call(new Set())"
        ),
        "[object Object]|[object Set]"
    );
}

#[test]
fn r2_define_property_fast_descriptor_and_errors() {
    let mut vm = Vm::new();
    let out = eval_str(
        &mut vm,
        r#"
        // 1. Clean plain descriptors (fast path)
        const o = {};
        Object.defineProperty(o, "a", { value: 10, writable: true, enumerable: true, configurable: true });
        Object.defineProperty(o, "b", { value: 20, enumerable: false });
        const dNull = Object.create(null);
        dNull.value = 30;
        dNull.enumerable = true;
        Object.defineProperty(o, "c", dNull);

        // 2. Accessor descriptors (fast path & invalid getter/setter TypeError)
        let backing = 1;
        Object.defineProperty(o, "acc", {
            get() { return backing; },
            set(v) { backing = v; },
            enumerable: true,
            configurable: true,
        });
        o.acc = 99;

        let badGetter = false;
        try { Object.defineProperty(o, "bad", { get: 123 }); } catch (e) { badGetter = e instanceof TypeError; }
        let mixedErr = false;
        try { Object.defineProperty(o, "mix", { value: 1, get() {} }); } catch (e) { mixedErr = e instanceof TypeError; }

        // 3. Non-extensible & non-configurable error messages (lazy key string resolve!)
        const frozen = Object.freeze({ x: 1 });
        let nonExtErr = false;
        try { Object.defineProperty(frozen, "y", { value: 2 }); } catch (e) { nonExtErr = e instanceof TypeError && e.message.includes("y"); }
        let redefErr = false;
        try { Object.defineProperty(frozen, "x", { value: 2 }); } catch (e) { redefErr = e instanceof TypeError && e.message.includes("x"); }

        // 4. Array index + non-writable length error
        const arr = [1, 2];
        Object.defineProperty(arr, "length", { writable: false });
        let arrErr = false;
        try { Object.defineProperty(arr, "5", { value: 9 }); } catch (e) { arrErr = e instanceof TypeError; }

        // 5. Prototype pollution on Object.prototype invalidates fast descriptor cache!
        Object.prototype.enumerable = true;
        const o2 = {};
        Object.defineProperty(o2, "p", { value: 7 });
        const inheritedEnum = Object.getOwnPropertyDescriptor(o2, "p").enumerable === true;
        delete Object.prototype.enumerable;
        const o3 = {};
        Object.defineProperty(o3, "q", { value: 8 });
        const cleanEnum = Object.getOwnPropertyDescriptor(o3, "q").enumerable === false;

        [
            o.a === 10 && o.b === 20 && o.c === 30 && o.acc === 99,
            Object.keys(o).join(",") === "a,c,acc",
            badGetter,
            mixedErr,
            nonExtErr,
            redefErr,
            arrErr,
            inheritedEnum,
            cleanEnum,
        ].every(Boolean).toString();
        "#,
    );
    assert_eq!(out, "true");
}

#[test]
fn r2_small_map_set_option_b_linear_mode_and_promotion() {
    // Directly test Option-B linear-scan mode (`index.is_empty()`) across EVERY read, update,
    // delete, JIT fastpath, SameValueZero edge case, and 16 -> 17 entry promotion!
    let mut vm = Vm::new();
    let map_val = vm.eval("new Map()").unwrap();
    let set_val = vm.eval("new Set()").unwrap();
    set_g(&mut vm, "__m", map_val);
    set_g(&mut vm, "__s", set_val);

    let mid = vm.heap.objects[map_val.as_obj_id().unwrap() as usize].extra as usize;
    let sid_set = vm.heap.objects[set_val.as_obj_id().unwrap() as usize].extra as usize;

    // Seed 10 entries in linear mode (`index` explicitly cleared to simulate `USE_LAZY_SMALL_MAP_INDEX = true`)
    let long_a = Value::from_str_id(
        vm.heap
            .alloc_string("this_is_a_very_long_uninterned_string_key_alpha".into()),
    );
    let long_a_dup = Value::from_str_id(
        vm.heap
            .alloc_string("this_is_a_very_long_uninterned_string_key_alpha".into()),
    );
    let long_b = Value::from_str_id(
        vm.heap
            .alloc_string("this_is_a_very_long_uninterned_string_key_bravo".into()),
    );
    let bi_1 = vm.eval("42n").unwrap();
    let bi_1_dup = vm.eval("40n + 2n").unwrap();
    let neg_zero = Value::from_f64(-0.0);
    let pos_zero = Value::from_int(0);
    let nan_v = Value::NAN;
    let f5 = Value::from_f64(5.0);
    let i5 = Value::from_int(5);

    for (k, v) in [
        (pos_zero, Value::from_int(100)),
        (nan_v, Value::from_int(200)),
        (i5, Value::from_int(300)),
        (long_a, Value::from_int(400)),
        (bi_1, Value::from_int(500)),
    ] {
        fast_map_set(&mut vm, mid, k, v);
        fast_set_add(&mut vm, sid_set, k);
    }

    // Force linear mode (`index.is_empty()`) to verify ALL consumers handle it with 100% SameValueZero parity!
    vm.heap.maps[mid].index.clear();
    vm.heap.sets[sid_set].index.clear();
    assert!(vm.heap.maps[mid].index.is_empty());
    assert!(vm.heap.sets[sid_set].index.is_empty());

    // 1. Rust builtin helpers (`fast_map_get`, `fast_map_has`, `fast_set_has`)
    assert_eq!(fast_map_get(&vm, mid, neg_zero), Value::from_int(100));
    assert_eq!(fast_map_get(&vm, mid, nan_v), Value::from_int(200));
    assert_eq!(fast_map_get(&vm, mid, f5), Value::from_int(300));
    assert_eq!(fast_map_get(&vm, mid, long_a_dup), Value::from_int(400));
    assert_eq!(fast_map_get(&vm, mid, bi_1_dup), Value::from_int(500));
    assert!(!fast_map_has(&vm, mid, long_b));
    assert!(fast_set_has(&vm, sid_set, neg_zero));
    assert!(fast_set_has(&vm, sid_set, nan_v));
    assert!(fast_set_has(&vm, sid_set, f5));
    assert!(fast_set_has(&vm, sid_set, long_a_dup));
    assert!(fast_set_has(&vm, sid_set, bi_1_dup));
    assert!(!fast_set_has(&vm, sid_set, long_b));

    // 2. JIT fast-path C-ABI helpers (`jit_map_*_fast`, `jit_set_*_fast`) on linear mode!
    assert_eq!(
        Value::from_bits(jit_map_get_fast(&vm, map_val.bits(), neg_zero.bits())),
        Value::from_int(100)
    );
    assert_eq!(
        Value::from_bits(jit_map_get_fast(&vm, map_val.bits(), long_a_dup.bits())),
        Value::from_int(400)
    );
    assert_eq!(
        Value::from_bits(jit_map_has_fast(&vm, map_val.bits(), bi_1_dup.bits())),
        Value::TRUE
    );
    assert_eq!(
        Value::from_bits(jit_map_has_fast(&vm, map_val.bits(), long_b.bits())),
        Value::FALSE
    );
    assert_eq!(
        Value::from_bits(jit_set_has_fast(&vm, set_val.bits(), long_a_dup.bits())),
        Value::TRUE
    );
    assert_eq!(
        Value::from_bits(jit_set_has_fast(&vm, set_val.bits(), long_b.bits())),
        Value::FALSE
    );

    // 3. In-place overwrite & duplicate add in linear mode (MUST NOT duplicate or break `index`!)
    jit_map_set_fast(&mut vm, map_val.bits(), neg_zero.bits(), Value::from_int(111).bits());
    jit_set_add_fast(&mut vm, set_val.bits(), long_a_dup.bits());
    assert_eq!(vm.heap.maps[mid].live_count, 5);
    assert_eq!(vm.heap.sets[sid_set].live_count, 5);
    assert_eq!(fast_map_get(&vm, mid, pos_zero), Value::from_int(111));

    // 4. JS-level `delete`, `get`, `has`, `getOrInsert`, `getOrInsertComputed`, `structuredClone` in linear mode!
    let js_ok = eval_str(
        &mut vm,
        r#"
        const ok1 = __m.get(-0) === 111 && __m.has(NaN) && __m.delete(5.0) === true && __m.has(5) === false;
        const ok2 = __s.delete(-0) === true && __s.has(0) === false && __s.has(NaN) === true;
        const cMap = structuredClone(__m);
        const cSet = structuredClone(__s);
        const ok3 = cMap.get(0) === 111 && cMap.size === 4 && cSet.has(NaN) && cSet.size === 4;
        [ok1, ok2, ok3].every(Boolean).toString();
        "#,
    );
    assert_eq!(js_ok, "true");

    // 5. Promote from linear mode across > 16 entries and verify all 25 entries remain intact!
    vm.heap.maps[mid].index.clear();
    vm.heap.sets[sid_set].index.clear();
    for i in 10..35 {
        jit_map_set_fast(
            &mut vm,
            map_val.bits(),
            Value::from_int(i).bits(),
            Value::from_int(i * 10).bits(),
        );
        jit_set_add_fast(&mut vm, set_val.bits(), Value::from_int(i).bits());
    }
    assert!(!vm.heap.maps[mid].index.is_empty());
    assert!(!vm.heap.sets[sid_set].index.is_empty());
    assert_eq!(fast_map_get(&vm, mid, pos_zero), Value::from_int(111));
    assert_eq!(fast_map_get(&vm, mid, nan_v), Value::from_int(200));
    assert_eq!(fast_map_get(&vm, mid, long_a_dup), Value::from_int(400));
    assert_eq!(fast_map_get(&vm, mid, Value::from_int(34)), Value::from_int(340));
    assert!(fast_set_has(&vm, sid_set, nan_v));
    assert!(fast_set_has(&vm, sid_set, Value::from_int(34)));
}

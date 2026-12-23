use kodra_vm::jit_fastpaths::{
    jit_construct_fill_ic_with_uv, jit_object_keys_fast, jit_regexp_exec_spans_fast,
    jit_regexp_test_fast, jit_str_index_of_fast, jit_str_index_of_from_fast, jit_str_slice2_fast,
    jit_str_slice_fast, jit_str_substring_fast, ConstructIcCell, CONSTRUCT_DIRECT_OK_WITH_UV,
};
use kodra_vm::jit_v06_helpers::jit_array_spread;
use kodra_vm::{SandboxConfig, Value, Vm};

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
fn p2_regexp_static_ascii_trie_and_edge_cases() {
    let mut vm = Vm::new();
    let out = eval_str(
        &mut vm,
        r#"
        const kw = /^(?:break|case|catch|continue|debugger|default|do|else|finally|for|function|if|return|switch|throw|try|var|while|with|null|true|false|instanceof|typeof|void|delete|new|in|this|const|class|extends|export|import|super)$/;
        const hits = ["break","function","return","const","super","in","if"].every(w => kw.test(w) && kw.exec(w)[0] === w);
        const misses = ["","brea","breaks","function1","Function","const_","SUPER","café","🔥"].every(w => !kw.test(w) && kw.exec(w) === null);

        // Case-insensitive ASCII trie
        const ci = /^(?:true|false|null)$/i;
        const ciOk = ci.test("TRUE") && ci.test("False") && ci.exec("NuLl")[0] === "NuLl" && !ci.test("tru") && !ci.test("nulls");

        // Empty-branch alternation
        const withEmpty = /^(?:|foo|bar)$/;
        const emptyOk = withEmpty.test("") && withEmpty.test("foo") && withEmpty.test("bar") && !withEmpty.test("baz");

        // Multiline must NOT mis-classify as whole-string trie
        const ml = /^(?:foo|bar)$/m;
        const mlOk = ml.test("xxx\nfoo\nyyy") && ml.exec("a\nbar\nb")[0] === "bar";

        // Unicode /iu case folding (Kelvin sign U+212A folds to 'k')
        const uniI = /^(?:k|s)$/iu;
        const uniOk = uniI.test("k") && uniI.test("K") && uniI.test("\u212A") && uniI.test("\u017F") && !uniI.test("x");

        // Global + sticky lastIndex tracking on trie
        const reG = /^(?:alpha|beta)$/g;
        const m1 = reG.exec("alpha");
        const li1 = reG.lastIndex;
        const m2 = reG.exec("alpha");
        const li2 = reG.lastIndex;
        const gOk = m1 !== null && m1[0] === "alpha" && li1 === 5 && m2 === null && li2 === 0;

        // Top-level ^a$|^b$ form
        const topAlt = /^yes$|^no$/;
        const topOk = topAlt.test("yes") && topAlt.test("no") && !topAlt.test("yesno") && !topAlt.test("xno");

        [hits, misses, ciOk, emptyOk, mlOk, uniOk, gOk, topOk].join(",");
        "#,
    );
    assert_eq!(out, "true,true,true,true,true,true,true,true");
}

#[test]
fn p2_regexp_short_miss_swar_prefilters_and_sandbox_limit() {
    let mut vm = Vm::new();
    let out = eval_str(
        &mut vm,
        r#"
        // Marked-style unanchored <16B patterns (all target chars < 64, 2-byte literal, 2-3 byte sets)
        const esc = /[<>"']|&(?!(#\d{1,7}|#[Xx][a-fA-F0-9]{1,6}|\w+);)/;
        const ncr = /&#(x[0-9a-f]+|[0-9]+);/i;
        const two = /[<>]/;
        const three = /[<>&]/;
        const hiOnly = /[A-Z_]/;

        // Test every boundary length 0..32 (misses and hits at every position)
        let ok = true;
        const letters = "abcdefghijklmnopqrstuvwxyzabcdef";
        for (let len = 0; len <= 32; len++) {
            const s = letters.slice(0, len);
            if (esc.test(s) || ncr.test(s) || two.test(s) || three.test(s) || hiOnly.test(s)) {
                ok = false;
            }
            for (let pos = 0; pos < len; pos++) {
                const withLt = s.slice(0, pos) + "<" + s.slice(pos + 1);
                if (!esc.test(withLt) || !two.test(withLt) || !three.test(withLt)) ok = false;
                const withUp = s.slice(0, pos) + "Z" + s.slice(pos + 1);
                if (!hiOnly.test(withUp)) ok = false;
            }
        }
        // Valid HTML entity should NOT trigger esc, raw & should trigger esc
        const entOk = !esc.test("foo&amp;bar") && !esc.test("a&#123;b") && esc.test("a&b") && esc.exec("hello>world").index === 5;
        const ncrOk = ncr.test("abc&#65;def") && ncr.exec("abc&#x41;def")[1] === "x41" && !ncr.test("Architecture") && !ncr.test("a&b#c");

        [ok, entOk, ncrOk].join(",");
        "#,
    );
    assert_eq!(out, "true,true,true");

    // Verify sandbox step limit is still respected cleanly.
    let mut svm = Vm::new();
    svm.configure_sandbox(SandboxConfig {
        max_regexp_steps: Some(500),
        ..SandboxConfig::unrestricted()
    });
    assert!(
        svm.eval(r#"/(a+)+b/.test("aaaaaaaaaaaaaaaaaaaaaaaaac")"#).is_err(),
        "sandbox max_regexp_steps must reject catastrophic backtracking"
    );
}

#[test]
fn p2_regexp_named_groups_cached_spans_and_ctor_lru() {
    let code = r#"
        const re = /(?<a>[a-z]+)-(?<b>\d+)(?:-(?<opt>[A-Z]+))?/;
        let sum = 0;
        let protoNull = true;
        for (let i = 0; i < 64; i++) {
            const s = i % 2 === 0 ? `foo-${i}-BAR` : `baz-${i}`;
            const m = re.exec(s);
            if (!m || !m.groups) throw new Error("missing groups");
            if (Object.getPrototypeOf(m.groups) !== null) protoNull = false;
            if (i % 2 === 0) {
                if (m.groups.a !== "foo" || m.groups.b !== String(i) || m.groups.opt !== "BAR") throw new Error("bad match even");
            } else {
                if (m.groups.a !== "baz" || m.groups.b !== String(i) || m.groups.opt !== undefined || !("opt" in m.groups)) throw new Error("bad match odd");
            }
            sum += Number(m.groups.b);
        }
        // ES2025 duplicate named groups
        const dup = /(?:(?<x>\d+)|(?<x>[a-z]+))/;
        const dupOk = dup.exec("123").groups.x === "123" && dup.exec("abc").groups.x === "abc";

        // new RegExp LRU & fast clone semantics
        const r1 = new RegExp("foo(\\d+)", "gi");
        const r2 = new RegExp("foo(\\d+)", "ig"); // canonical flags "gi"
        r1.exec("foo1 foo2");
        const rClone = new RegExp(r1); // must have fresh lastIndex === 0
        const rOverride = new RegExp(r1, "i"); // override flags
        const ctorOk =
            r1.flags === "gi" &&
            r2.flags === "gi" &&
            r1.lastIndex === 4 &&
            rClone.lastIndex === 0 &&
            rClone.flags === "gi" &&
            rClone.source === r1.source &&
            rOverride.flags === "i" &&
            rOverride.exec("FOO9")[1] === "9";

        globalThis.__namedRe = re;
        globalThis.__idxRe = /(?<a>[a-z]+)/d;
        globalThis.__testStr = "hello-42-XYZ";

        [sum === 2016, protoNull, dupOk, ctorOk].join(",");
    "#;
    // Run across TWO independent VMs to verify multi-VM ABA-safety of named_groups_shapes cache!
    let mut vm1 = Vm::new();
    assert_eq!(eval_str(&mut vm1, code), "true,true,true,true");
    let mut vm2 = Vm::new();
    assert_eq!(eval_str(&mut vm2, code), "true,true,true,true");

    // Verify `jit_regexp_exec_spans_fast` ALLOWS named groups (returns 4 groups: full + 3 caps)
    // and still bails (`-2`) on `hasIndices` (`d` flag)!
    let re_val = vm1.eval("__namedRe").unwrap();
    let idx_re_val = vm1.eval("__idxRe").unwrap();
    let str_val = vm1.eval("__testStr").unwrap();
    let mut spans = [-1i32; 16];
    let rc = jit_regexp_exec_spans_fast(
        &mut vm1 as *mut Vm,
        re_val.bits(),
        str_val.bits(),
        spans.as_mut_ptr(),
        8,
    );
    assert_eq!(rc, 4, "named-group regex must succeed on spans fastpath");
    assert_eq!(&spans[..8], &[0, 12, 0, 5, 6, 8, 9, 12]);

    let rc_d = jit_regexp_exec_spans_fast(
        &mut vm1 as *mut Vm,
        idx_re_val.bits(),
        str_val.bits(),
        spans.as_mut_ptr(),
        8,
    );
    assert_eq!(rc_d, -2, "d-flag regex must bail out of spans fastpath");

    // Verify `jit_regexp_test_fast` returns true/false cleanly with zero-TLS unchecked path.
    let t_res = jit_regexp_test_fast(&mut vm1 as *mut Vm, re_val.bits(), str_val.bits());
    assert_eq!(t_res, Value::TRUE.bits());
}

#[test]
fn p2_fast_map_set_ctors_and_edge_cases() {
    let mut vm = Vm::new();
    let out = eval_str(
        &mut vm,
        r#"
        // Small (<=16) and larger (>16) dense array Map & Set construction
        const mSmall = new Map([["a", 1], ["b", 2], ["a", 3], [-0, "z"], [NaN, "n1"], [NaN, "n2"]]);
        const mSmallOk = mSmall.size === 4 && mSmall.get("a") === 3 && mSmall.get(0) === "z" && mSmall.get(NaN) === "n2";

        const bigEntries = [];
        for (let i = 0; i < 40; i++) bigEntries.push(["k" + i, i * 10]);
        const mBig = new Map(bigEntries);
        const mBigOk = mBig.size === 40 && mBig.get("k0") === 0 && mBig.get("k39") === 390;

        // Custom getter pair
        let getterCalls = 0;
        const customPair = { get 0() { getterCalls++; return "gk"; }, get 1() { getterCalls++; return 99; } };
        const mGetter = new Map([customPair]);
        const getterOk = mGetter.get("gk") === 99 && getterCalls === 2;

        // Non-object entry must throw TypeError
        let mapThrew = false;
        try { new Map([["ok", 1], 42]); } catch (e) { mapThrew = e instanceof TypeError; }
        let holeThrew = false;
        try { new Map([, ["a", 1]]); } catch (e) { holeThrew = e instanceof TypeError; }

        // Set dense + holes + prototype hole fallback
        const sDense = new Set([1, 2, 2, -0, +0, NaN, NaN, "x"]);
        const sDenseOk = sDense.size === 5 && sDense.has(0) && sDense.has(NaN) && sDense.has("x");
        const holey = [10, , 30];
        const sHole = new Set(holey);
        const sHoleOk = sHole.size === 3 && sHole.has(10) && sHole.has(undefined) && sHole.has(30);

        // Overridden Map.prototype.set / Set.prototype.add must NOT be bypassed
        let customAdds = 0;
        class SubSet extends Set {
            add(v) { customAdds++; return super.add(v); }
        }
        const ss = new SubSet([1, 2, 3]);
        const subOk = customAdds === 3 && ss.size === 3;

        // Own [Symbol.iterator] on array must NOT be bypassed
        const weirdArr = [1, 2, 3];
        weirdArr[Symbol.iterator] = function* () { yield 99; };
        const sWeird = new Set(weirdArr);
        const weirdOk = sWeird.size === 1 && sWeird.has(99);

        [mSmallOk, mBigOk, getterOk, mapThrew, holeThrew, sDenseOk, sHoleOk, subOk, weirdOk].join(",");
        "#,
    );
    assert_eq!(out, "true,true,true,true,true,true,true,true,true");
}

#[test]
fn p2_zero_temp_vec_array_spread_and_overrides() {
    let mut vm = Vm::new();
    let out = eval_str(
        &mut vm,
        r#"
        // ASCII string spread + Unicode surrogate pair spread
        const sAscii = [..."**OK**"];
        const asciiOk = sAscii.length === 6 && sAscii.join("|") === "*|*|O|K|*|*";
        const sEmpty = [...""];
        const emptyOk = sEmpty.length === 0;
        const sUni = [..."a🔥b"];
        const uniOk = sUni.length === 3 && sUni[0] === "a" && sUni[1] === "🔥" && sUni[2] === "b";

        // Dense array, holey array, Set, Map, and collection iterators
        const a1 = [1, 2, 3];
        const aSpread = [0, ...a1, 4];
        const arrOk = aSpread.join(",") === "0,1,2,3,4";

        const holey = [10, , 30];
        const hSpread = [...holey];
        const holeyOk = hSpread.length === 3 && hSpread[0] === 10 && hSpread[1] === undefined && (1 in hSpread) && hSpread[2] === 30;

        const set = new Set(["p", "q", "r"]);
        set.delete("q");
        const setOk = [...set].join(",") === "p,r";

        const map = new Map([["a", 1], ["b", 2], ["c", 3]]);
        map.delete("b");
        const mapOk = JSON.stringify([...map]) === '[["a",1],["c",3]]';
        const mkOk = [...map.keys()].join(",") === "a,c";
        const mvOk = [...map.values()].join(",") === "1,3";
        const meOk = JSON.stringify([...map.entries()]) === '[["a",1],["c",3]]';

        // Partially consumed iterator
        const it = set.values();
        it.next();
        const partialOk = [...it].join(",") === "r";

        // Own [Symbol.iterator] override on array must NOT use fast path
        const ovArr = [1, 2];
        ovArr[Symbol.iterator] = function* () { yield 7; yield 8; };
        const ovOk = [...ovArr].join(",") === "7,8";

        [asciiOk, emptyOk, uniOk, arrOk, holeyOk, setOk, mapOk, mkOk, mvOk, meOk, partialOk, ovOk].join(",");
        "#,
    );
    assert_eq!(out, "true,true,true,true,true,true,true,true,true,true,true,true");

    // Also exercise `jit_array_spread` directly via C-ABI on ASCII string, Array, Set, Map, Map.keys().
    let arr = vm.eval("[]").unwrap();
    let s = vm.eval("'abc'").unwrap();
    let src_arr = vm.eval("[1, 2]").unwrap();
    let src_set = vm.eval("new Set(['x'])").unwrap();
    let src_map = vm.eval("new Map([['k', 9]])").unwrap();
    let src_keys = vm.eval("new Map([['m', 1], ['n', 2]]).keys()").unwrap();
    assert_eq!(jit_array_spread(&mut vm as *mut Vm, arr.bits(), s.bits()), Value::UNDEFINED.bits());
    assert_eq!(jit_array_spread(&mut vm as *mut Vm, arr.bits(), src_arr.bits()), Value::UNDEFINED.bits());
    assert_eq!(jit_array_spread(&mut vm as *mut Vm, arr.bits(), src_set.bits()), Value::UNDEFINED.bits());
    assert_eq!(jit_array_spread(&mut vm as *mut Vm, arr.bits(), src_map.bits()), Value::UNDEFINED.bits());
    assert_eq!(jit_array_spread(&mut vm as *mut Vm, arr.bits(), src_keys.bits()), Value::UNDEFINED.bits());
    set_g(&mut vm, "__spreadOut", arr);
    assert_eq!(
        eval_str(&mut vm, "JSON.stringify(__spreadOut)"),
        r#"["a","b","c",1,2,"x",["k",9],"m","n"]"#
    );
}

#[test]
fn p2_jit_fastpaths_indexof_object_keys_slice_and_named_ctor() {
    let mut vm = Vm::new();

    // 1. 1-byte ASCII needle `indexOf` on ASCII & Unicode haystacks
    let ascii = vm.eval("'alpha.beta.gamma'").unwrap();
    let dot = vm.eval("'.'").unwrap();
    let missing = vm.eval("'z'").unwrap();
    let empty = vm.eval("''").unwrap();
    assert_eq!(
        jit_str_index_of_fast(&vm as *const Vm, ascii.bits(), dot.bits()),
        Value::from_int(5).bits()
    );
    assert_eq!(
        jit_str_index_of_fast(&vm as *const Vm, ascii.bits(), missing.bits()),
        Value::from_int(-1).bits()
    );
    assert_eq!(
        jit_str_index_of_fast(&vm as *const Vm, ascii.bits(), empty.bits()),
        Value::from_int(0).bits()
    );
    assert_eq!(
        jit_str_index_of_from_fast(&vm as *const Vm, ascii.bits(), dot.bits(), Value::from_int(6).bits()),
        Value::from_int(10).bits()
    );
    // UTF-16 offset after surrogate pair 🔥 (len_utf16 == 2): "a🔥.b" -> '.' at UTF-16 index 3
    let uni = vm.eval("'a🔥.b'").unwrap();
    assert_eq!(
        jit_str_index_of_from_fast(&vm as *const Vm, uni.bits(), dot.bits(), Value::from_int(0).bits()),
        Value::from_int(3).bits()
    );

    // 2. `jit_object_keys_fast` on dense, holey, big (>256), and extra-prop Arrays + across GC
    let dense = vm.eval("[10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]").unwrap();
    set_g(&mut vm, "__dense", dense);
    let holey = vm.eval("[10, , 30]").unwrap();
    let extra = vm.eval("(() => { const a = [1, 2]; a.foo = 3; return a; })()").unwrap();
    let big = vm.eval("Array.from({ length: 270 }, (_, i) => i)").unwrap();

    let kd = Value::from_bits(jit_object_keys_fast(&mut vm as *mut Vm, dense.bits()));
    let kh = Value::from_bits(jit_object_keys_fast(&mut vm as *mut Vm, holey.bits()));
    let ke = jit_object_keys_fast(&mut vm as *mut Vm, extra.bits());
    let kb = Value::from_bits(jit_object_keys_fast(&mut vm as *mut Vm, big.bits()));

    set_g(&mut vm, "__kd", kd);
    set_g(&mut vm, "__kh", kh);
    set_g(&mut vm, "__kb", kb);
    assert_eq!(ke, Value::EMPTY.bits(), "array with extra own prop must fall back");
    assert_eq!(
        eval_str(&mut vm, "__kd.join(',')"),
        "0,1,2,3,4,5,6,7,8,9,10,11"
    );
    assert_eq!(eval_str(&mut vm, "__kh.join(',')"), "0,2");
    assert_eq!(eval_str(&mut vm, "__kb.length + ':' + __kb[0] + ':' + __kb[269]"), "270:0:269");

    // Trigger GC and re-query `jit_object_keys_fast` to verify `SMALL_ARRAY_KEY_SIDS` invalidation!
    vm.collect_garbage();
    let kd2 = Value::from_bits(jit_object_keys_fast(&mut vm as *mut Vm, dense.bits()));
    set_g(&mut vm, "__kd2", kd2);
    assert_eq!(
        eval_str(&mut vm, "__kd2.join(',')"),
        "0,1,2,3,4,5,6,7,8,9,10,11"
    );

    // 3. `jit_str_slice_fast` / `jit_str_slice2_fast` / `jit_str_substring_fast`
    let long_s = vm.eval("'0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'").unwrap();
    let s1 = Value::from_bits(jit_str_slice_fast(&mut vm as *mut Vm, long_s.bits(), Value::from_int(0).bits(), Value::from_int(1).bits()));
    let s20 = Value::from_bits(jit_str_slice2_fast(&mut vm as *mut Vm, long_s.bits(), Value::from_int(10).bits(), Value::from_int(30).bits()));
    let s55 = Value::from_bits(jit_str_substring_fast(&mut vm as *mut Vm, long_s.bits(), Value::from_int(5).bits(), Value::from_int(60).bits()));
    assert_eq!(vm.val_to_rust_string(s1), "0");
    assert_eq!(vm.val_to_rust_string(s20), "abcdefghijklmnopqrst");
    assert_eq!(vm.val_to_rust_string(s55).len(), 55);

    // 4. `jit_construct_fill_ic_with_uv` allows named function expression (`LoadSuperCtor(flags=2)`).
    // Note: clear `skip_jit` on the compiled chunk directly to isolate `jit_fastpaths.rs`'s
    // `LoadSuperCtor(flags=2)` acceptance from `kodra-bytecode/src/compiler.rs:1354` (sibling branch).
    let ctor = vm
        .eval(
            r#"
            (function() {
                var Node = function Node(x) {
                    this.x = x;
                    this.isSelf = (Node === this.constructor);
                };
                return Node;
            })()
            "#,
        )
        .unwrap();
    if let Some(coid) = ctor.as_obj_id() {
        let cid = vm.heap.objects[coid as usize].extra as usize;
        let cidx = vm.heap.closures[cid].chunk_idx as usize;
        vm.program.chunks[cidx].skip_jit = false;
    }
    let mut cell = ConstructIcCell::EMPTY;
    let arg = Value::from_int(42).bits();
    let inst_bits = jit_construct_fill_ic_with_uv(
        &mut vm as *mut Vm,
        &mut cell as *mut ConstructIcCell,
        ctor.bits(),
        &arg as *const u64,
        1,
        0,
    );
    let inst = Value::from_bits(inst_bits);
    set_g(&mut vm, "__inst", inst);
    assert_eq!(eval_str(&mut vm, "__inst.x + ':' + __inst.isSelf"), "42:true");
    assert!(
        cell.direct_ok == 1 || cell.direct_ok == CONSTRUCT_DIRECT_OK_WITH_UV,
        "named function expression ctor must populate direct_ok (got {})",
        cell.direct_ok
    );
}

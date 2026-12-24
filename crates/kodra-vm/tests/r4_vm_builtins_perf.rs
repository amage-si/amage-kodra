//! R4 VM Builtins & C-ABI Fastpath Soundness, UTF-16 Surrogate Parity, and Checkpoint Isolation Suite.

use kodra_vm::jit_fastpaths::{
    jit_map_get_fast, jit_map_has_fast, jit_map_set_fast, jit_object_assign2_fast,
    jit_regexp_exec_fast, jit_regexp_test_fast, jit_set_add_fast, jit_set_has_fast,
    jit_str_char_at_fast, jit_str_char_code_at_fast, jit_str_code_point_at_fast,
    jit_str_includes_fast, jit_str_index_of_fast, jit_str_match_fast, jit_str_replace_fast,
    jit_str_slice_fast, jit_str_substring_fast,
};
use kodra_vm::{Value, Vm};

fn run_str(src: &str) -> String {
    let mut vm = Vm::new();
    let v = vm
        .eval(src)
        .unwrap_or_else(|e| panic!("eval failed for `{src}`: {:?}", e));
    vm.val_to_rust_string(v)
}

#[test]
fn utf16_non_ascii_bmp_and_surrogate_pair_string_regexp_parity() {
    let out = run_str(
        r#"
        const city = "São Paulo, SP";
        const astral = "a😀b🚀c"; // UTF-16 units: 'a'(0), hi(1), lo(2), 'b'(3), hi(4), lo(5), 'c'(6) -> len 7
        const cjk = "東京タワー,JP";

        const sub1 = city.substr(1, 2); // "ão"
        const sub2 = city.substr(-2); // "SP"
        const sub3 = astral.substr(1, 2); // "😀"
        const sub4 = astral.substr(3, 3); // "b🚀"
        const subMid = astral.substr(2, 2).length; // lone low surrogate (\uFFFD) + 'b' -> length 2

        const sl1 = astral.slice(1, 3); // "😀"
        const sl2 = astral.slice(-3, -1); // "🚀"
        const ss1 = astral.substring(6, 3); // "b🚀"

        const idx1 = astral.indexOf("b"); // 3
        const idx2 = astral.indexOf("c", 2); // 6 (from mid-surrogate!)
        const lidx1 = astral.lastIndexOf("b"); // 3
        const lidx2 = astral.lastIndexOf("c"); // 6
        const lidx3 = city.lastIndexOf("P"); // 12
        const inc1 = astral.includes("🚀", 4); // true
        const inc2 = astral.includes("🚀", 5); // false (past high surrogate!)

        // CSV-like non-ASCII quote stripping (`/"([^]*?)"/gm`) & double-quote unescaping (`/""/g`)
        const csv = [
            'id,city,note',
            '1,"São Paulo, SP","promo ""relâmpago"" 😀"',
            '2,"Curitiba, PR","linha\nquebrada 🚀"',
            '3,"東京, JP","ok"'
        ].join("\r\n");
        const stripped = csv.replace(/"([^]*?)"/gm, "");
        const hasCrLf = stripped.split("\r\n").length === 4;
        const unescaped = 'promo ""relâmpago"" 😀'.replace(/""/g, '"');

        // Sticky & global RegExp exec/test on non-ASCII + astral strings
        const rxQuote = /"([^]*?)"/g;
        const m1 = rxQuote.exec(csv);
        const m2 = rxQuote.exec(csv);
        const m3 = rxQuote.exec(csv);
        const rxLitY = /""/y;
        rxLitY.lastIndex = 6;
        const my = rxLitY.exec('promo ""relâmpago""');

        // Anchored start-guard pre-reject on non-ASCII string
        const numRx = /^\s*-?(\d+\.?|\.\d+|\d+\.\d+)([eE][-+]?\d+)?\s*$/;
        const isoRx = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$/;
        const ancReject = !numRx.test(city) && !isoRx.test(city) && !numRx.test(astral);

        // Full-Unicode repeated exec loop (`CachedInputText` path)
        const uniWords = [];
        const rxUni = /\p{L}+/gu;
        let mu;
        while ((mu = rxUni.exec("São Paulo 東京")) !== null) {
            uniWords.push(mu[0] + "@" + mu.index);
        }

        [
            astral.length,
            sub1, sub2, sub3 === "😀", sub4 === "b🚀", subMid,
            sl1 === "😀", sl2 === "🚀", ss1 === "b🚀",
            idx1, idx2, lidx1, lidx2, lidx3, inc1, inc2,
            hasCrLf, unescaped === 'promo "relâmpago" 😀',
            m1[1] === "São Paulo, SP", m2[1] === "promo " && m3[1] === "relâmpago",
            my !== null && rxLitY.lastIndex === 8,
            ancReject,
            cjk.split(",")[1],
            uniWords.join("|")
        ].join(",");
        "#,
    );
    assert_eq!(
        out,
        "7,ão,SP,true,true,2,true,true,true,3,6,3,6,12,true,false,true,true,true,true,true,true,JP,São@0|Paulo@4|東京@10"
    );
}

#[test]
fn jit_fastpaths_utf16_c_abi_direct_parity() {
    let mut vm = Vm::new();
    let s_val = vm.eval(r#""a😀São,b""#).unwrap(); // 'a'(0), '😀'(1..3), 'S'(3), 'ã'(4), 'o'(5), ','(6), 'b'(7) -> len 8
    let comma = vm.eval(r#"",""#).unwrap();
    let sao = vm.eval(r#""São""#).unwrap();
    let rx_q = vm.eval(r#"/"([^]*?)"/gm"#).unwrap();
    let rx_num = vm.eval(r#"/^\d+$/"#).unwrap();
    let csv_s = vm.eval(r#"'x,"São, SP",y'"#).unwrap();
    let empty_s = vm.eval(r#""""#).unwrap();

    let p = &mut vm as *mut Vm;
    let pc = &vm as *const Vm;

    assert_eq!(
        Value::from_bits(jit_str_index_of_fast(pc, s_val.bits(), comma.bits())).as_int(),
        Some(6)
    );
    assert_eq!(
        Value::from_bits(jit_str_index_of_fast(pc, s_val.bits(), sao.bits())).as_int(),
        Some(3)
    );
    assert_eq!(
        Value::from_bits(jit_str_includes_fast(
            pc,
            s_val.bits(),
            sao.bits(),
            Value::from_int(3).bits()
        )),
        Value::TRUE
    );
    assert_eq!(
        Value::from_bits(jit_str_includes_fast(
            pc,
            s_val.bits(),
            sao.bits(),
            Value::from_int(4).bits()
        )),
        Value::FALSE
    );
    assert_eq!(
        Value::from_bits(jit_str_char_code_at_fast(
            pc,
            s_val.bits(),
            Value::from_int(4).bits()
        ))
        .as_int(),
        Some(0x00E3)
    );
    assert_eq!(
        Value::from_bits(jit_str_code_point_at_fast(
            pc,
            s_val.bits(),
            Value::from_int(1).bits()
        ))
        .as_int(),
        Some(0x1F600)
    );

    let ch_s = Value::from_bits(jit_str_char_at_fast(p, s_val.bits(), Value::from_int(4).bits()));
    assert_eq!(vm.val_to_rust_string(ch_s), "ã");

    let sl = Value::from_bits(jit_str_slice_fast(
        p,
        s_val.bits(),
        Value::from_int(3).bits(),
        Value::from_int(-2).bits(),
    ));
    assert_eq!(vm.val_to_rust_string(sl), "São");

    let ss = Value::from_bits(jit_str_substring_fast(
        p,
        s_val.bits(),
        Value::from_int(1).bits(),
        Value::from_int(6).bits(),
    ));
    assert_eq!(vm.val_to_rust_string(ss), "😀São");

    assert_eq!(
        Value::from_bits(jit_regexp_test_fast(p, rx_num.bits(), s_val.bits())),
        Value::FALSE
    );
    let rep = Value::from_bits(jit_str_replace_fast(
        p,
        csv_s.bits(),
        rx_q.bits(),
        empty_s.bits(),
    ));
    assert_eq!(vm.val_to_rust_string(rep), "x,,y");

    // Named-group C-ABI fastpath: 0-alloc `NULL` on miss in `jit_regexp_exec_fast`, full `groups` in `jit_str_match_fast`
    let rx_named = vm.eval(r#"/(?<year>\d{4})-(?<month>\d{2})/"#).unwrap();
    let s_no_date = vm.eval(r#""plain ascii markdown line""#).unwrap();
    let s_date = vm.eval(r#""date 2026-12""#).unwrap();
    assert_eq!(
        jit_regexp_exec_fast(&mut vm as *mut Vm, rx_named.bits(), s_no_date.bits()),
        Value::NULL.bits()
    );
    let m_hit = Value::from_bits(jit_str_match_fast(
        &mut vm as *mut Vm,
        s_date.bits(),
        rx_named.bits(),
    ));
    assert!(m_hit.is_obj());
}

#[test]
fn frozen_array_concat_and_freeze_parity() {
    let out = run_str(
        r#"
        "use strict";
        let schema = Object.freeze([]);
        for (let i = 0; i < 20; i++) {
            schema = Object.freeze(schema.concat({ tag: "t" + i, id: i }));
        }
        const pair = schema.concat(Object.freeze([{ tag: "extra1" }, { tag: "extra2" }]), 99);
        let frozeThrows = false;
        try { schema.push({ tag: "bad" }); } catch (e) { frozeThrows = e instanceof TypeError; }

        // Respect Symbol.isConcatSpreadable overrides!
        const spreadObj = { 0: "a", 1: "b", length: 2, [Symbol.isConcatSpreadable]: true };
        const nonSpreadArr = Object.freeze([10, 20]);
        const customArr = [1, 2];
        customArr[Symbol.isConcatSpreadable] = false;
        const c1 = Object.freeze(["x"]).concat(spreadObj);
        const c2 = nonSpreadArr.concat(customArr);

        [
            Object.isFrozen(schema),
            !Object.isFrozen(pair),
            schema.length,
            schema[19].tag,
            pair.length,
            pair[20].tag,
            pair[22],
            frozeThrows,
            c1.join("|"),
            c2.length,
            Array.isArray(c2[2])
        ].join(",");
        "#,
    );
    assert_eq!(
        out,
        "true,true,20,t19,23,extra1,99,true,x|a|b,3,true"
    );
}

#[test]
fn array_hof_direct_jit_this_arg_bound_and_native_parity() {
    let out = run_str(
        r#"
        const base = Object.freeze([1, 2, 3, 4, 5, 6]);
        const ctx = { bias: 100, limit: 104 };
        function addBias(x) { return x + this.bias; }
        function overLimit(x) { return x + this.bias >= this.limit; }
        const boundAdd = function(x) { return x * this.mul; }.bind({ mul: 10 });

        let sumMap = 0, found = 0, foundIdx = -1, lastFound = 0, filtLen = 0, someOk = false, everyOk = false, eachAcc = 0;
        for (let r = 0; r < 40; r++) {
            const m = base.map(addBias, ctx);
            const mb = base.map(boundAdd);
            sumMap = m[0] + m[5] + mb[2]; // 101 + 106 + 30 = 237
            found = base.find(overLimit, ctx); // 4
            foundIdx = base.findIndex(overLimit, ctx); // 3
            lastFound = base.findLast(overLimit, ctx); // 6
            filtLen = base.filter(overLimit, ctx).length; // 3 (4,5,6)
            someOk = base.some(overLimit, ctx); // true
            everyOk = base.every(function(x) { return x + this.bias > 100; }, ctx); // true
            eachAcc = 0;
            base.forEach(function(x) { eachAcc += x + this.bias; }, ctx); // 621
        }

        // NativeFn callbacks (Boolean, String, Number)
        const mixed = [0, "hi", "", 42, null, false, "ok", undefined];
        const truthy = mixed.filter(Boolean);
        const bools = [0, 1, ""].map(Boolean);
        const hasTruthy = [0, "", null, "yes"].some(Boolean);
        const allTruthy = [1, "a", true].every(Boolean);

        // flatMap + Array.from(generator, mapFn, thisArg)
        function* genTokens(n) {
            for (let i = 1; i <= n; i++) yield i;
        }
        const fromGen = Array.from(genTokens(5), addBias, ctx);
        const fm = base.flatMap(function(x) { return [x, x + this.bias]; }, ctx);

        // Exception propagation from HOF callback
        let caught = false;
        try {
            base.map(x => { if (x === 4) throw new RangeError("boom"); return x; });
        } catch (e) {
            caught = e instanceof RangeError && e.message === "boom";
        }

        [
            sumMap, found, foundIdx, lastFound, filtLen, someOk, everyOk, eachAcc,
            truthy.join("|"), bools.join("|"), hasTruthy, allTruthy,
            fromGen.join("|"), fm.length, fm[1], caught
        ].join(",");
        "#,
    );
    assert_eq!(
        out,
        "237,4,3,6,3,true,true,621,hi|42|ok,false|true|false,true,true,101|102|103|104|105,12,101,true"
    );
}

#[test]
fn map_set_small_and_large_4way_hint_and_checkpoint_isolation() {
    let mut vm = Vm::new();
    vm.eval(
        r#"
        globalThis.smallMap = new Map();
        for (let i = 0; i < 12; i++) smallMap.set("s_" + i, i * 10);
        globalThis.largeMap = new Map();
        globalThis.largeSet = new Set();
        for (let i = 0; i < 14000; i++) {
            const k = "key_" + (i * 3);
            largeMap.set(k, i);
            if ((i & 1) === 0) largeSet.add(k);
        }
        "#,
    )
    .unwrap();

    let map_val = vm.eval("largeMap").unwrap();
    let set_val = vm.eval("largeSet").unwrap();
    let k100 = vm.eval(r#""key_300""#).unwrap();
    let k_new = vm.eval(r#""key_new_after_ckpt""#).unwrap();

    // Prime the 4-way 64K large hint cache before taking checkpoint
    assert_eq!(
        Value::from_bits(jit_map_get_fast(&vm as *const Vm, map_val.bits(), k100.bits())).as_int(),
        Some(100)
    );
    assert_eq!(
        Value::from_bits(jit_map_has_fast(&vm as *const Vm, map_val.bits(), k100.bits())),
        Value::TRUE
    );
    assert_eq!(
        Value::from_bits(jit_set_has_fast(&vm as *const Vm, set_val.bits(), k100.bits())),
        Value::TRUE
    );

    let ckpt = vm.capture_request_checkpoint();

    // Mutate inside request via C-ABI fastpaths
    jit_map_set_fast(
        &mut vm as *mut Vm,
        map_val.bits(),
        k100.bits(),
        Value::from_int(99999).bits(),
    );
    jit_map_set_fast(
        &mut vm as *mut Vm,
        map_val.bits(),
        k_new.bits(),
        Value::from_int(777).bits(),
    );
    jit_set_add_fast(&mut vm as *mut Vm, set_val.bits(), k_new.bits());
    assert_eq!(
        Value::from_bits(jit_map_get_fast(&vm as *const Vm, map_val.bits(), k100.bits())).as_int(),
        Some(99999)
    );
    assert_eq!(
        Value::from_bits(jit_set_has_fast(&vm as *const Vm, set_val.bits(), k_new.bits())),
        Value::TRUE
    );

    // Restore checkpoint and verify zero cross-request hint leakage!
    vm.restore_request_checkpoint(&ckpt);
    assert_eq!(
        Value::from_bits(jit_map_get_fast(&vm as *const Vm, map_val.bits(), k100.bits())).as_int(),
        Some(100)
    );
    assert_eq!(
        Value::from_bits(jit_map_has_fast(&vm as *const Vm, map_val.bits(), k_new.bits())),
        Value::FALSE
    );
    assert_eq!(
        Value::from_bits(jit_set_has_fast(&vm as *const Vm, set_val.bits(), k_new.bits())),
        Value::FALSE
    );
    let check_all = vm
        .eval(
            r#"
            let sum = 0, hits = 0;
            for (let i = 0; i < 14000; i++) {
                const k = "key_" + (i * 3);
                sum += largeMap.get(k);
                if (largeSet.has(k)) hits++;
            }
            smallMap.get("s_11") + ":" + sum + ":" + hits
            "#,
        )
        .unwrap();
    assert_eq!(vm.val_to_rust_string(check_all), "110:97993000:7000");
}

#[test]
fn regexp_named_groups_tostring_define_prop_and_assign_ic_parity() {
    let mut vm = Vm::new();
    let res = vm
        .eval(
            r#"
            // 1. Named capture groups in `exec` & `match` (including unmatched optional & duplicate group names)
            const dateRx = /(?<year>\d{4})-(?<month>\d{2})(?:-(?<day>\d{2}))?/;
            let gSummary = "";
            for (let i = 0; i < 30; i++) {
                const m1 = dateRx.exec("release 2026-12");
                const m2 = "2026-12-24".match(dateRx);
                const miss = dateRx.exec("no-date");
                gSummary = [
                    Object.getPrototypeOf(m1.groups) === null,
                    m1.groups.year,
                    m1.groups.month,
                    m1.groups.day === undefined,
                    m2.groups.day,
                    miss === null
                ].join("|");
            }
            const dupRx = /(?:(?<tok>[a-z]+)|(?<tok>\d+))/;
            const d1 = dupRx.exec("123").groups.tok;
            const d2 = dupRx.exec("abc").groups.tok;

            // 2. RegExp.prototype.toString TLS cache + custom receiver
            const rxTs = /foo\/bar\n/gim;
            let tsOk = true;
            for (let i = 0; i < 20; i++) {
                if (rxTs.toString() !== "/foo\\/bar\\n/gim") tsOk = false;
            }
            const customTs = RegExp.prototype.toString.call({ source: "a", flags: "u" });

            // 3. Object.defineProperty data-descriptor IC (inline + overflow >6 slots, enumerable flip, Symbol key, non-configurable)
            const symTag = Symbol("tag");
            const objs = [];
            for (let i = 0; i < 30; i++) {
                const o = { p0: 0, p1: 1, p2: 2, p3: 3, p4: 4, p5: 5 }; // 6 inline slots full -> overflow!
                const enumFlag = (i & 1) === 0;
                Object.defineProperty(o, "_hidden", { value: i * 2, enumerable: enumFlag, writable: true, configurable: true });
                Object.defineProperty(o, "fixed", { value: 7, enumerable: true, writable: false, configurable: false });
                Object.defineProperty(o, symTag, { value: "sym" + i, enumerable: false, configurable: true });
                objs.push(o);
            }
            let nonCfgThrows = false;
            try {
                Object.defineProperty(objs[0], "fixed", { value: 8 });
            } catch (e) {
                nonCfgThrows = e instanceof TypeError;
            }

            // 4. 3-arg and 4-arg Object.assign shape-merge IC (both inline & >6-slot overflow targets!)
            const baseTag = {
                kind: "scalar", default: false, format: "plain",
                f1: 1, f2: 2, f3: 3, f4: 4, f5: 5
            };
            Object.defineProperty(baseTag, "_secret", { value: 99, enumerable: false });
            let mergedOk = true;
            for (let i = 0; i < 30; i++) {
                const merged = Object.assign({}, baseTag, { default: true, idx: i }, { extra: "ok" });
                if (merged.kind !== "scalar" || merged.default !== true || merged.idx !== i || merged.extra !== "ok" || merged.f5 !== 5 || ("_secret" in merged)) {
                    mergedOk = false;
                }
            }

            // 5. String.prototype.at & Object.getOwnPropertyDescriptor(str, idx) UTF-16 surrogate parity
            const em = "a😀b";
            const atOk = em.at(0) === "a" && em.at(3) === "b" && em.at(-1) === "b" && Object.getOwnPropertyDescriptor(em, "3").value === "b";

            [
                gSummary, d1, d2, tsOk, customTs,
                Object.keys(objs[0]).slice(6).join("+"), // "_hidden+fixed"
                Object.keys(objs[1]).slice(6).join("+"), // "fixed"
                objs[29]._hidden + ":" + objs[29][symTag],
                nonCfgThrows,
                mergedOk && atOk
            ].join(",")
            "#,
        )
        .unwrap();
    assert_eq!(
        vm.val_to_rust_string(res),
        "true|2026|12|true|24|true,123,abc,true,/a/u,_hidden+fixed,fixed,58:sym29,true,true"
    );

    // Verify `jit_object_assign2_fast` + `RequestCheckpoint` isolation on `AssignMergeIc` & `DefinePropIc`
    vm.eval(r#"globalThis.ckptBase = { a: 1, b: 2 };"#).unwrap();
    let ckpt = vm.capture_request_checkpoint();
    let dst = vm.eval("({ a: 10, b: 20 })").unwrap();
    let patch = vm.eval("({ b: 99, c: 30 })").unwrap();
    let assigned = Value::from_bits(jit_object_assign2_fast(
        &mut vm as *mut Vm,
        dst.bits(),
        patch.bits(),
    ));
    assert_eq!(assigned.bits(), dst.bits());
    let check_req = vm
        .eval(
            r#"
            Object.defineProperty(ckptBase, "injected", { value: 42, enumerable: true, configurable: true });
            ckptBase.injected
            "#,
        )
        .unwrap();
    assert_eq!(check_req.as_int(), Some(42));

    vm.restore_request_checkpoint(&ckpt);
    let after_restore = vm.eval(r#""injected" in ckptBase"#).unwrap();
    assert_eq!(after_restore, Value::FALSE);
}

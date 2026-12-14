use kodra_jit::CraneliftJit;
use kodra_vm::Vm;

fn run_both(src: &str) -> String {
    let interp = eval_once(src, false).unwrap_or_else(|e| panic!("interp failed: {e}"));
    let jit = eval_once(src, true).unwrap_or_else(|e| panic!("jit failed: {e}"));
    assert_eq!(interp, jit, "interp vs JIT divergence");
    interp
}

fn eval_once(src: &str, use_jit: bool) -> Result<String, String> {
    let mut vm = Vm::new();
    vm.capture_output = true;
    vm.jit_enabled = use_jit;
    if use_jit {
        vm.set_jit_backend(Box::new(CraneliftJit::new().expect("CraneliftJit init")));
    }
    let val = vm.eval(src).map_err(|e| format!("{e}"))?;
    if vm.output_lines.is_empty() {
        Ok(vm.val_to_rust_string(val))
    } else {
        Ok(vm.output_lines.join("\n"))
    }
}

#[test]
fn phase2_error_subclasses_boolean_symbol_and_iterator_prototypes() {
    let out = run_both(
        r#"
        const res = [];
        // All 6 Error subclass prototypes + inheritance + instanceof + Error.isError + cause
        const ctors = [TypeError, ReferenceError, RangeError, SyntaxError, URIError, EvalError];
        for (const C of ctors) {
          const e = new C("msg");
          res.push(
            (e instanceof C) + ":" +
            (e instanceof Error) + ":" +
            (Object.getPrototypeOf(e) === C.prototype) + ":" +
            (Object.getPrototypeOf(C.prototype) === Error.prototype) + ":" +
            (C.prototype.constructor === C) + ":" +
            (C.prototype.message === "") + ":" +
            Error.isError(e)
          );
        }
        // JSON.parse throws real SyntaxError
        let jsonErr = "";
        try { JSON.parse("{bad"); } catch (e) { jsonErr = e.name + ":" + (e instanceof SyntaxError) + ":" + (e instanceof Error); }
        res.push(jsonErr);

        // Error options.cause
        const causeErr = new Error("outer", { cause: 42 });
        res.push(causeErr.cause + ":" + Object.keys(causeErr).length);

        // Boolean.prototype & boxed Boolean
        res.push(
          Boolean.prototype.valueOf() + ":" +
          Boolean.prototype.toString() + ":" +
          (Boolean.prototype.constructor === Boolean) + ":" +
          Object.prototype.toString.call(true) + ":" +
          Object.prototype.toString.call(Object(false))
        );

        // Iterators: Array, Map, Set, String with live mutation + permanent exhaustion
        const arr = [10, 20];
        const it = arr.entries();
        const s1 = it.next();
        arr.push(30);
        const s2 = it.next();
        const s3 = it.next();
        const s4 = it.next();
        arr.push(40);
        const s5 = it.next(); // permanently exhausted
        res.push(
          s1.value.join("=") + "," + s1.done + "|" +
          s2.value.join("=") + "," + s2.done + "|" +
          s3.value.join("=") + "," + s3.done + "|" +
          String(s4.value) + "," + s4.done + "|" +
          String(s5.value) + "," + s5.done
        );

        const m = new Map([["a", 1], ["b", 2]]);
        const mit = m.entries();
        const m1 = mit.next();
        const m2 = mit.next();
        const m3 = mit.next();
        res.push(m1.value.join(":") + "|" + m2.value.join(":") + "|" + m3.done);

        const s = new Set(["x", "y"]);
        const sit = s.values();
        res.push(sit.next().value + "|" + sit.next().value + "|" + sit.next().done);

        // Map.prototype.size & Set.prototype.size accessors
        const mSizeDesc = Object.getOwnPropertyDescriptor(Map.prototype, "size");
        const sSizeDesc = Object.getOwnPropertyDescriptor(Set.prototype, "size");
        res.push(mSizeDesc.get.call(m) + ":" + sSizeDesc.get.call(s));

        res.join("\n");
        "#,
    );
    let lines: Vec<&str> = out.lines().collect();
    for i in 0..6 {
        assert_eq!(lines[i], "true:true:true:true:true:true:true", "Error ctor #{i}");
    }
    assert_eq!(lines[6], "SyntaxError:true:true");
    assert_eq!(lines[7], "42:0");
    assert_eq!(lines[8], "false:false:true:[object Boolean]:[object Boolean]");
    assert_eq!(lines[9], "0=10,false|1=20,false|2=30,false|undefined,true|undefined,true");
    assert_eq!(lines[10], "a:1|b:2|true");
    assert_eq!(lines[11], "x|y|true");
    assert_eq!(lines[12], "2:2");
}

#[test]
fn symbol_global_registry_well_known_symbols_and_tags() {
    let out = run_both(
        r#"
        const out = [];
        const s1 = Symbol("alpha");
        const s2 = Symbol("alpha");
        const s3 = Symbol();
        out.push(
          (typeof s1 === "symbol") + ":" +
          (s1 !== s2) + ":" +
          Object.getOwnPropertyDescriptor(Symbol.prototype, "description").get.call(s1) + ":" +
          String(Object.getOwnPropertyDescriptor(Symbol.prototype, "description").get.call(s3)) + ":" +
          Symbol.prototype.toString.call(s1) + ":" +
          String(s1)
        );

        // Global registry Symbol.for / Symbol.keyFor
        const g1 = Symbol.for("shared.key");
        const g2 = Symbol.for("shared.key");
        out.push((g1 === g2) + ":" + Symbol.keyFor(g1) + ":" + String(Symbol.keyFor(s1)));

        // Well-known symbols exist and are distinct symbols
        const wks = [
          Symbol.iterator, Symbol.asyncIterator, Symbol.toStringTag, Symbol.species,
          Symbol.hasInstance, Symbol.toPrimitive, Symbol.isConcatSpreadable,
          Symbol.match, Symbol.matchAll, Symbol.replace, Symbol.search, Symbol.split,
          Symbol.unscopables, Symbol.dispose, Symbol.asyncDispose
        ];
        out.push(wks.every(x => typeof x === "symbol") + ":" + new Set(wks).size);

        // [Symbol.toStringTag] honored by Object.prototype.toString
        out.push(
          Object.prototype.toString.call(new Map()) + "|" +
          Object.prototype.toString.call(new Set()) + "|" +
          Object.prototype.toString.call(Promise.resolve(1)) + "|" +
          Object.prototype.toString.call(JSON) + "|" +
          Object.prototype.toString.call(Math) + "|" +
          Object.prototype.toString.call(Symbol("x"))
        );

        // Symbol property keys hidden from Object.keys / Object.getOwnPropertyNames, returned by Object.getOwnPropertySymbols
        const o = { a: 1 };
        Object.defineProperty(o, s1, { value: 99, enumerable: true, configurable: true, writable: true });
        out.push(
          Object.keys(o).join(",") + "|" +
          Object.getOwnPropertyNames(o).join(",") + "|" +
          (Object.getOwnPropertySymbols(o).length === 1 && Object.getOwnPropertySymbols(o)[0] === s1) + "|" +
          Object.getOwnPropertyDescriptor(o, s1).value
        );

        // Symbol.keyFor non-symbol throws TypeError
        let kfErr = "";
        try { Symbol.keyFor("nope"); } catch (e) { kfErr = e.name + ":" + (e instanceof TypeError); }
        out.push(kfErr);

        out.join("\n");
        "#,
    );
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines[0], "true:true:alpha:undefined:Symbol(alpha):Symbol(alpha)");
    assert_eq!(lines[1], "true:shared.key:undefined");
    assert_eq!(lines[2], "true:15");
    assert_eq!(lines[3], "[object Map]|[object Set]|[object Promise]|[object JSON]|[object Math]|[object Symbol]");
    assert_eq!(lines[4], "a|a|true|99");
    assert_eq!(lines[5], "TypeError:true");
}

#[test]
fn generic_array_methods_coercion_species_and_length_guards() {
    let out = run_both(
        r#"
        const out = [];
        // Generic array-like operations
        const like = { length: 3, 0: "a", 1: "b", 2: "c" };
        out.push(Array.prototype.join.call(like, "-"));
        out.push(Array.prototype.slice.call(like, 1).join(","));
        out.push(Array.prototype.map.call(like, x => x.toUpperCase()).join(","));
        out.push(Array.prototype.filter.call(like, x => x !== "b").join(","));
        out.push(Array.prototype.reduce.call(like, (a, b) => a + b, ""));
        out.push(Array.prototype.reduceRight.call(like, (a, b) => a + b, ""));
        out.push(Array.prototype.indexOf.call(like, "c") + ":" + Array.prototype.includes.call(like, "b"));
        out.push(Array.prototype.at.call(like, -1));

        const mut = { length: 2, 0: 1, 1: 2 };
        Array.prototype.push.call(mut, 3, 4);
        const popped = Array.prototype.pop.call(mut);
        const shifted = Array.prototype.shift.call(mut);
        Array.prototype.unshift.call(mut, 9);
        out.push(popped + ":" + shifted + ":" + mut.length + ":" + Array.prototype.join.call(mut, ","));

        // String primitive receiver on generic Array methods
        out.push(Array.prototype.map.call("abc", c => c + "!").join(""));

        // Array(n) RangeError validation & large-length safety (no OOM crash!)
        let rangeErr = "";
        try { new Array(-1); } catch (e) { rangeErr = e.name + ":" + (e instanceof RangeError); }
        let fracErr = "";
        try { new Array(1.5); } catch (e) { fracErr = e.name + ":" + (e instanceof RangeError); }
        out.push(rangeErr + "|" + fracErr);

        // Symbol coercion throws TypeError
        let symErr = "";
        try { [1, 2, 3].copyWithin(Symbol(), 0); } catch (e) { symErr = e.name + ":" + (e instanceof TypeError); }
        out.push(symErr);

        // Abrupt ToPrimitive propagates custom error
        let abruptErr = "";
        try {
          [1, 2, 3].slice({ valueOf() { throw new RangeError("custom-abrupt"); } });
        } catch (e) {
          abruptErr = e.name + ":" + e.message;
        }
        out.push(abruptErr);

        // Re-entrant shrink during copyWithin must not panic
        const shrinkArr = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
        shrinkArr.copyWithin(0, { valueOf() { shrinkArr.length = 3; return 1; } });
        out.push(shrinkArr.length + ":" + shrinkArr.slice(0, 3).join(","));

        // ArraySpeciesCreate poisoned constructor getter propagates error
        let speciesErr = "";
        const spArr = [1, 2];
        Object.defineProperty(spArr, "constructor", {
          get() { throw new RangeError("poisoned-ctor"); }
        });
        try { spArr.filter(() => true); } catch (e) { speciesErr = e.name + ":" + e.message; }
        out.push(speciesErr);

        out.join("\n");
        "#,
    );
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines[0], "a-b-c");
    assert_eq!(lines[1], "b,c");
    assert_eq!(lines[2], "A,B,C");
    assert_eq!(lines[3], "a,c");
    assert_eq!(lines[4], "abc");
    assert_eq!(lines[5], "cba");
    assert_eq!(lines[6], "2:true");
    assert_eq!(lines[7], "c");
    assert_eq!(lines[8], "4:1:3:9,2,3");
    assert_eq!(lines[9], "a!b!c!");
    assert_eq!(lines[10], "RangeError:true|RangeError:true");
    assert_eq!(lines[11], "TypeError:true");
    assert_eq!(lines[12], "RangeError:custom-abrupt");
    assert_eq!(lines[13], "3:1,2,");
    assert_eq!(lines[14], "RangeError:poisoned-ctor");
}

#[test]
fn eval_function_ctor_regexp_unicode_props_modifiers_and_es2025_set_map_json() {
    let out = run_both(
        r#"
        const out = [];
        // Global eval & Function constructor
        out.push(eval("21 * 2") + ":" + eval(123) + ":" + String(eval()));
        let evalSyn = "";
        try { eval("function("); } catch (e) { evalSyn = e.name + ":" + (e instanceof SyntaxError); }
        out.push(evalSyn);

        const add = new Function("a", "b", "return a + b;");
        out.push(add(17, 25) + ":" + add.length);

        // RegExp Annex B lone `{` in non-u mode vs SyntaxError in u mode
        out.push(new RegExp("a{b").test("a{b") + ":" + new RegExp("a{1,2").test("a{1,2"));
        let loneU = "";
        try { new RegExp("a{b", "u"); } catch (e) { loneU = e.name + ":" + (e instanceof SyntaxError); }
        out.push(loneU);

        // RegExp Unicode property escapes \p{...} & \P{...} + strict rejection of invalid binary=value
        out.push(
          /^\p{ASCII}+$/u.test("hello123") + ":" +
          /^\p{ASCII}+$/u.test("olá") + ":" +
          /^\p{ASCII_Hex_Digit}+$/u.test("deadBEEF09") + ":" +
          /^\p{Lowercase}+$/u.test("abc") + ":" +
          /^\P{ASCII}+$/u.test("αβγ")
        );
        let badProp = "";
        try { new RegExp("\\p{ASCII=True}", "u"); } catch (e) { badProp = e.name + ":" + (e instanceof SyntaxError); }
        let unkProp = "";
        try { new RegExp("\\p{NoSuchProp}", "u"); } catch (e) { unkProp = e.name + ":" + (e instanceof SyntaxError); }
        out.push(badProp + "|" + unkProp);

        // ES2025 RegExp modifiers (?ims-ims:...)
        out.push(
          /^(?i:abc)def$/.test("ABCdef") + ":" +
          /^(?i:abc)def$/.test("ABCDEF") + ":" +
          /^(?-i:abc)def$/i.test("abcDEF") + ":" +
          /^(?-i:abc)def$/i.test("ABCdef") + ":" +
          /(?s:.)/.test("\n")
        );

        // ES2025 Set methods (with both Set and Map / set-like records)
        const sA = new Set([1, 2, 3]);
        const sB = new Set([2, 3, 4]);
        out.push(
          [...sA.union(sB)].join(",") + "|" +
          [...sA.intersection(sB)].join(",") + "|" +
          [...sA.difference(sB)].join(",") + "|" +
          [...sA.symmetricDifference(sB)].join(",") + "|" +
          new Set([1, 2]).isSubsetOf(sA) + ":" +
          sA.isSupersetOf(new Set([1, 3])) + ":" +
          sA.isDisjointFrom(new Set([9, 10]))
        );

        // Map.prototype.getOrInsert / getOrInsertComputed / Map.groupBy
        const mp = new Map([["x", 1]]);
        out.push(
          mp.getOrInsert("x", 99) + ":" +
          mp.getOrInsert("y", 2) + ":" +
          mp.getOrInsertComputed("z", k => k.length * 10) + ":" +
          mp.size
        );
        const grouped = Map.groupBy([1, 2, 3, 4], n => (n % 2 === 0 ? "e" : "o"));
        out.push(grouped.get("o").join(",") + "|" + grouped.get("e").join(","));

        // JSON.stringify with clean metadata (no \u0001pmeta leak!), replacer, and JSON.rawJSON
        const cleanObj = { a: 1, b: 2 };
        Object.defineProperty(cleanObj, "hidden", { value: 99, enumerable: false });
        out.push(
          JSON.stringify(cleanObj) + "|" +
          JSON.stringify({ a: 1, b: 2, c: 3 }, ["c", "a"]) + "|" +
          JSON.stringify({ n: JSON.rawJSON("12345678901234567890") }) + "|" +
          JSON.isRawJSON(JSON.rawJSON("42")) + ":" + JSON.isRawJSON({})
        );

        // Function metadata descriptors (writable: false, enumerable: false, configurable: true)
        const fnDescLen = Object.getOwnPropertyDescriptor(Array.prototype.slice, "length");
        const fnDescName = Object.getOwnPropertyDescriptor(Array.prototype.slice, "name");
        out.push(
          fnDescLen.value + ":" + fnDescLen.writable + ":" + fnDescLen.enumerable + ":" + fnDescLen.configurable + "|" +
          fnDescName.value + ":" + fnDescName.writable + ":" + fnDescName.enumerable + ":" + fnDescName.configurable
        );

        out.join("\n");
        "#,
    );
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines[0], "42:123:undefined");
    assert_eq!(lines[1], "SyntaxError:true");
    assert_eq!(lines[2], "42:2");
    assert_eq!(lines[3], "true:true");
    assert_eq!(lines[4], "SyntaxError:true");
    assert_eq!(lines[5], "true:false:true:true:true");
    assert_eq!(lines[6], "SyntaxError:true|SyntaxError:true");
    assert_eq!(lines[7], "true:false:true:false:true");
    assert_eq!(lines[8], "1,2,3,4|2,3|1|1,4|true:true:true");
    assert_eq!(lines[9], "1:2:10:3");
    assert_eq!(lines[10], "1,3|2,4");
    assert_eq!(lines[11], "{\"a\":1,\"b\":2}|{\"c\":3,\"a\":1}|{\"n\":12345678901234567890}|true:false");
    assert_eq!(lines[12], "2:false:false:true|slice:false:false:true");
}

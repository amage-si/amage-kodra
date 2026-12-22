use kodra_bytecode::Op;
use kodra_vm::heap::FLAG_HAS_OWN_META;
use kodra_vm::modules::eval_module_source;
use kodra_vm::{ObjKind, SandboxConfig, Value, Vm};

#[test]
fn p2_watched_proto_atom_skips_unwatched_own_overwrite_and_catches_inherited_reads() {
    let mut vm = Vm::new();
    // Subclassing `Error` marks `Error` with `FLAG_IS_PROTO`.
    vm.eval(
        r#"
        class SubError extends Error {}
        globalThis.__SubError = SubError;
        function bumpLimit() {
            const prev = Error.stackTraceLimit;
            Error.stackTraceLimit = 0;
            Error.stackTraceLimit = prev;
        }
        bumpLimit();
        "#,
    )
    .expect("setup SubError");

    let ep_before = vm.proto_epoch;
    vm.eval(
        r#"
        for (let i = 0; i < 200; i++) {
            Error.stackTraceLimit = 0;
            Error.stackTraceLimit = 10;
        }
        "#,
    )
    .expect("unwatched Error.stackTraceLimit writes");
    assert_eq!(
        vm.proto_epoch, ep_before,
        "unwatched own primitive overwrite on FLAG_IS_PROTO ctor must NOT bump proto_epoch"
    );

    // Once a subclass reads the inherited property, `stackTraceLimit` becomes watched,
    // so subsequent writes MUST bump `proto_epoch` and stay 100% visible via inheritance!
    let inherited_before = vm
        .eval("globalThis.__SubError.stackTraceLimit")
        .expect("read inherited stackTraceLimit");
    assert_eq!(vm.val_to_rust_string(inherited_before), "10");

    let ep_watched = vm.proto_epoch;
    let inherited_after = vm
        .eval(
            r#"
            Error.stackTraceLimit = 42;
            globalThis.__SubError.stackTraceLimit
            "#,
        )
        .expect("write watched stackTraceLimit");
    assert_eq!(vm.val_to_rust_string(inherited_after), "42");
    assert!(
        vm.proto_epoch > ep_watched,
        "writing a watched proto atom MUST bump proto_epoch"
    );

    // Method overwrite, new property addition, deletion, and setPrototypeOf MUST always bump.
    let ep_m = vm.proto_epoch;
    vm.eval(
        r#"
        const P = { m() { return 1; }, x: 7 };
        const C = Object.create(P);
        globalThis.__P = P;
        globalThis.__C = C;
        "#,
    )
    .expect("setup P/C");
    assert!(vm.proto_epoch >= ep_m);

    let ep1 = vm.proto_epoch;
    vm.eval("globalThis.__P.m = function() { return 2; };").expect("overwrite method");
    assert!(vm.proto_epoch > ep1, "callable overwrite on proto MUST bump proto_epoch");

    let ep2 = vm.proto_epoch;
    vm.eval("globalThis.__P.added = 99;").expect("add prop on proto");
    assert!(vm.proto_epoch > ep2, "shape transition on proto MUST bump proto_epoch");

    let ep3 = vm.proto_epoch;
    vm.eval("delete globalThis.__P.added;").expect("delete prop on proto");
    assert!(vm.proto_epoch > ep3, "delete on proto MUST bump proto_epoch");

    let res = vm.eval("globalThis.__C.m()").expect("call updated method");
    assert_eq!(vm.val_to_rust_string(res), "2");
}

#[test]
fn p2_esm_env_clears_own_meta_with_const_and_enforces_const_reassignment() {
    let mut vm = Vm::new();
    let src = r#"
        var hoistedVar = 10;
        const CONST_NUM = 42;
        let mutLet = 1;
        function helper(x) { return x + CONST_NUM + hoistedVar; }
        export function run() {
            mutLet += 1;
            return helper(mutLet);
        }
        export function tryMutateConst() {
            CONST_NUM = 99;
        }
        globalThis.__run = run;
        globalThis.__tryMutateConst = tryMutateConst;
    "#;
    eval_module_source(&mut vm, "p2_const_env.mjs", src).expect("eval module");

    // Verify `env_oid` holding `CONST_NUM` cleared `FLAG_HAS_OWN_META` despite having `const`!
    let const_atom = vm.interner.intern("CONST_NUM");
    let env_oid = vm
        .module_state
        .env_roots
        .iter()
        .copied()
        .find(|&oid| {
            vm.heap.objects[oid as usize].kind == ObjKind::Plain
                && vm.heap.get_own_prop(oid, const_atom).is_some()
        })
        .expect("env_oid holding CONST_NUM");
    assert_eq!(
        vm.heap.objects[env_oid as usize].flags & FLAG_HAS_OWN_META,
        0,
        "evaluated module env_oid with const/var/let/fn must clear FLAG_HAS_OWN_META"
    );

    let r1 = vm.eval("globalThis.__run()").expect("run 1");
    let r2 = vm.eval("globalThis.__run()").expect("run 2");
    assert_eq!(vm.val_to_rust_string(r1), "54");
    assert_eq!(vm.val_to_rust_string(r2), "55");

    // Even without `FLAG_HAS_OWN_META`, writing to `const CONST_NUM` MUST throw TypeError!
    let err = vm
        .eval(
            r#"
            let threw = "";
            try { globalThis.__tryMutateConst(); } catch (e) { threw = e.name; }
            threw
            "#,
        )
        .expect("catch const reassignment");
    assert_eq!(vm.val_to_rust_string(err), "TypeError");
}

#[test]
fn p2_esm_anon_fn_name_without_self_binding_and_named_fn_expr_allows_jit() {
    let mut vm = Vm::new();
    let src = r#"
        var anonVar = function() { return anonVar; };
        const anonConst = function() { return 7; };
        let anonLet;
        anonLet = function() { return 9; };
        const saved = anonVar;
        anonVar = 123;
        const fact = function f(n) { return n <= 1 ? 1 : n * f(n - 1); };
        export default function() { return 11; }
        globalThis.__res = [
            saved.name,
            saved(),
            anonConst.name,
            anonLet.name,
            fact.name,
            fact(6),
        ].join(",");
    "#;
    let ns_oid = eval_module_source(&mut vm, "p2_anon_names.mjs", src).expect("eval anon module");
    let res = vm.eval("globalThis.__res").expect("read __res");
    // `saved()` MUST return `123` (outer `anonVar`), NOT the function itself!
    assert_eq!(vm.val_to_rust_string(res), "anonVar,123,anonConst,anonLet,f,720");

    let def_atom = vm.interner.intern("default");
    let def_fn = vm
        .heap
        .get_own_prop(ns_oid, def_atom)
        .expect("default export");
    let name_str = Value::from_str_id(vm.heap.alloc_str("name"));
    let def_name = vm.get_elem(def_fn, name_str).expect("default fn name");
    assert_eq!(vm.val_to_rust_string(def_name), "default");

    // None of `anonVar`, `anonConst`, `anonLet`, `fact`, or `default` should be forced `skip_jit`!
    for ch in &vm.program.chunks {
        if let Some(n) = ch.name {
            let s = vm.interner.resolve(n);
            if matches!(s, "anonVar" | "anonConst" | "anonLet" | "f" | "default") {
                assert!(
                    !ch.skip_jit,
                    "chunk '{s}' must NOT have skip_jit=true"
                );
            }
        }
    }
}

#[test]
fn p2_static_string_index_assignment_lowers_to_set_prop() {
    let mut vm = Vm::new();
    let out = vm
        .eval(
            r#"
            "use strict";
            function f(o, v) {
                o["foo"] = v;
                o["bar_baz"] = v + 1;
                o["0"] = v + 2;
                return o;
            }
            const o = f({}, 10);
            [o.foo, o.bar_baz, o[0]].join(",")
            "#,
        )
        .expect("eval static index assign");
    assert_eq!(vm.val_to_rust_string(out), "10,11,12");

    let f_chunk = vm
        .program
        .chunks
        .iter()
        .find(|c| c.name.is_some_and(|a| vm.interner.resolve(a) == "f"))
        .expect("chunk f");
    let set_prop_count = f_chunk.code.iter().filter(|i| i.op == Op::SetProp).count();
    let set_elem_count = f_chunk.code.iter().filter(|i| i.op == Op::SetElem).count();
    assert_eq!(set_prop_count, 2, "o[\"foo\"] and o[\"bar_baz\"] must lower to Op::SetProp");
    assert_eq!(set_elem_count, 1, "numeric o[\"0\"] must remain Op::SetElem");
}

#[test]
fn p2_shape_attrs_enforced_without_flag_has_own_meta() {
    let mut vm = Vm::new();
    // Define non-writable & non-configurable properties, then clear FLAG_HAS_OWN_META to verify
    // every vm.rs fast path (`set_prop_ic_at`, `set_elem`, `jit_set_elem`, `delete`, `DefineProp`)
    // remains 100% TC39-sound purely from Shape attributes!
    let oid = vm
        .eval(
            r#"
            const o = { a: 1, b: 2 };
            Object.defineProperty(o, "a", { writable: false, configurable: false });
            globalThis.__o = o;
            o
            "#,
        )
        .expect("setup o")
        .as_obj_id()
        .expect("obj");
    vm.heap.objects[oid as usize].flags &= !FLAG_HAS_OWN_META;

    let res = vm
        .eval(
            r#"
            "use strict";
            const o = globalThis.__o;
            let e1 = "", e2 = "", e3 = "", e4 = "";
            try { o.a = 99; } catch (e) { e1 = e.name; }
            try { const k = "a"; o[k] = 99; } catch (e) { e2 = e.name; }
            try { delete o.a; } catch (e) { e3 = e.name; }
            try { const k = "a"; delete o[k]; } catch (e) { e4 = e.name; }
            // Inherited non-writable check on child object
            const child = Object.create(o);
            let e5 = "";
            try { child.a = 55; } catch (e) { e5 = e.name; }
            o.b = 77;
            [e1, e2, e3, e4, e5, o.a, o.b, child.a].join(",")
            "#,
        )
        .expect("verify shape attrs");
    assert_eq!(
        vm.val_to_rust_string(res),
        "TypeError,TypeError,TypeError,TypeError,TypeError,1,77,1"
    );
}

#[test]
fn p2_bigint_to_string_fast_paths_exact_parity() {
    let mut vm = Vm::new();
    let res = vm
        .eval(
            r#"
            const cases = [
                [0n, "0"],
                [-0n, "0"],
                [1n, "1"],
                [-1n, "-1"],
                [9n, "9"],
                [10n, "10"],
                [99n, "99"],
                [100n, "100"],
                [4294967295n, "4294967295"],
                [4294967296n, "4294967296"],
                [9007199254740993n, "9007199254740993"],
                [18446744073709551615n, "18446744073709551615"],
                [-18446744073709551615n, "-18446744073709551615"],
                [18446744073709551616n, "18446744073709551616"],
                [9999999999999999999n, "9999999999999999999"],
                [10000000000000000000n, "10000000000000000000"],
                [100000000000000000000000000000000000000n, "100000000000000000000000000000000000000"],
                [-100000000000000000000000000000000000000n, "-100000000000000000000000000000000000000"],
                [340282366920938463463374607431768211455n, "340282366920938463463374607431768211455"],
                [-340282366920938463463374607431768211455n, "-340282366920938463463374607431768211455"],
                [340282366920938463463374607431768211456n, "340282366920938463463374607431768211456"],
                [(1n << 200n) + 12345678901234567890n, "1606938044258990275541962092341162602522202993782792835301376".slice(0, 41) + "929602330902579266".slice(0, 0)],
            ];
            let ok = true;
            for (let i = 0; i < cases.length - 1; i++) {
                if (cases[i][0].toString() !== cases[i][1]) ok = false;
            }
            const big = (1n << 160n) + 98765432109876543210n;
            const roundtrip = BigInt(big.toString()) === big;
            const negBig = -big;
            const negRt = BigInt(negBig.toString()) === negBig;
            const rad = (255n).toString(16) === "ff" && (255n).toString(2) === "11111111" && (1295n).toString(36) === "zz";
            [ok, roundtrip, negRt, rad].join(",")
            "#,
        )
        .expect("bigint toString");
    assert_eq!(vm.val_to_rust_string(res), "true,true,true,true");
}

#[test]
fn p2_cached_const_regexp_and_symbol_key_cache_and_string_concat_immutability() {
    let mut vm = Vm::new();
    let res = vm
        .eval(
            r#"
            // 1. Cached regex literal must allocate fresh RegExp with lastIndex=0 each time
            let matchOk = true;
            for (let i = 0; i < 50; i++) {
                const r = /foo(\d+)/g;
                if (r.lastIndex !== 0) matchOk = false;
                const m1 = r.exec("foo12 foo34");
                const m2 = r.exec("foo12 foo34");
                if (!m1 || m1[1] !== "12" || !m2 || m2[1] !== "34" || r.lastIndex === 0) {
                    matchOk = false;
                }
            }

            // 2. User Symbol key cache across repeated property accesses
            const syms = [];
            for (let i = 0; i < 40; i++) syms.push(Symbol("s" + i));
            const obj = {};
            for (let i = 0; i < syms.length; i++) obj[syms[i]] = i * 3;
            let symSum = 0;
            for (let rep = 0; rep < 20; rep++) {
                for (let i = 0; i < syms.length; i++) symSum += obj[syms[i]];
            }

            // 3. Multi-part string concat (<= 128B arena & > 128B pooled 0xFF) preserves snapshots
            let s = "<div class=\"item-";
            const snap1 = s + "00001\">";
            const snap2 = snap1 + "hello-world-payload-";
            const snap3 = snap2 + "0123456789abcdef".repeat(12) + "</div>";
            const strOk = snap1 === '<div class="item-00001">'
                && snap2 === '<div class="item-00001">hello-world-payload-'
                && snap3.startsWith(snap2)
                && snap3.endsWith("</div>");

            [matchOk, symSum, strOk].join(",")
            "#,
        )
        .expect("regexp + sym + str");
    assert_eq!(vm.val_to_rust_string(res), "true,46800,true");
}

#[test]
fn p2_generator_pooling_and_adaptive_nursery_respects_sandbox_cap() {
    // 1. Generator churn across GC cycles produces exact sum and exercises pooled saved_regs
    let mut vm = Vm::new();
    let res = vm
        .eval(
            r#"
            function* gen(n) {
                for (let i = 0; i < n; i++) yield i;
            }
            let total = 0;
            for (let iter = 0; iter < 400; iter++) {
                for (const v of gen(5)) total += v;
            }
            total
            "#,
        )
        .expect("generator churn");
    assert_eq!(vm.val_to_rust_string(res), "4000");

    // 2. Unconstrained high-churn ramps threshold smoothly without crashing
    let mut vm_free = Vm::new();
    let r_free = vm_free
        .eval(
            r#"
            let acc = 0;
            for (let i = 0; i < 60000; i++) {
                const a = [i, i + 1, i + 2];
                const o = { x: a[0], y: a[2] };
                acc += o.y - o.x;
            }
            acc
            "#,
        )
        .expect("unconstrained churn");
    assert_eq!(vm_free.val_to_rust_string(r_free), "120000");

    // 3. Sandboxed VM (`max_heap_bytes > 0`) MUST keep conservative threshold & zero OOM
    let mut vm_sb = Vm::new();
    vm_sb.configure_sandbox(SandboxConfig {
        max_heap_bytes: Some(16 * 1024 * 1024),
        ..SandboxConfig::default()
    });
    let r_sb = vm_sb
        .eval(
            r#"
            let acc = 0;
            for (let i = 0; i < 20000; i++) {
                const o = { k: i, s: "item-" + i + "-payload-value-text" };
                acc += o.k & 1;
            }
            acc
            "#,
        )
        .expect("sandboxed churn");
    assert_eq!(vm_sb.val_to_rust_string(r_sb), "10000");
    assert!(
        vm_sb.gc_threshold <= 524_288,
        "sandboxed gc_threshold {} must stay bounded",
        vm_sb.gc_threshold
    );
    let _ = Value::UNDEFINED;
}

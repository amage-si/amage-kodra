use kodra_vm::{FileSystemModuleLoader, InMemoryModuleLoader, Vm};
use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

fn run_in_memory(files: &[(&str, &str)], entry: &str) -> Vec<String> {
    let mut loader = InMemoryModuleLoader::new();
    for &(id, src) in files {
        loader.insert(id, src);
    }
    let mut vm = Vm::new();
    vm.capture_output = true;
    vm.jit_enabled = false;
    vm.module_state.loader = Some(Box::new(loader));
    kodra_vm::modules::eval_module(&mut vm, entry)
        .unwrap_or_else(|e| panic!("eval_module('{entry}') failed: {e}"));
    std::mem::take(&mut vm.output_lines)
}

fn eval_in_memory_err(files: &[(&str, &str)], entry: &str) -> String {
    let mut loader = InMemoryModuleLoader::new();
    for &(id, src) in files {
        loader.insert(id, src);
    }
    let mut vm = Vm::new();
    vm.capture_output = true;
    vm.jit_enabled = false;
    vm.module_state.loader = Some(Box::new(loader));
    match kodra_vm::modules::eval_module(&mut vm, entry) {
        Ok(_) => panic!("expected error for '{entry}', but succeeded"),
        Err(e) => e.message,
    }
}

#[test]
fn named_default_alias_and_string_exports() {
    let out = run_in_memory(
        &[
            (
                "math.js",
                r#"
                export const PI = 3;
                export let factor = 2;
                export function mul(a, b) { return a * b; }
                const hidden = 42;
                export { hidden as answer, hidden as "str-key" };
                export default function greet(who) { return "hi " + who; }
                "#,
            ),
            (
                "main.js",
                r#"
                import greet, { PI, factor as f, mul, answer, "str-key" as sk } from "./math.js";
                console.log(greet("kodra"));
                console.log(PI, f, mul(PI, f), answer, sk);
                "#,
            ),
        ],
        "main.js",
    );
    assert_eq!(out, vec!["hi kodra", "3 2 6 42 42"]);
}

#[test]
fn namespace_object_semantics_and_reexports() {
    let out = run_in_memory(
        &[
            (
                "a.js",
                r#"
                export const z = 1;
                export const a = 2;
                export default "ignored-by-star";
                "#,
            ),
            (
                "b.js",
                r#"
                export const m = 3;
                export { a as alpha } from "./a.js";
                export * from "./a.js";
                export * as sub from "./a.js";
                "#,
            ),
            (
                "main.js",
                r#"
                import * as ns from "./b.js";
                console.log(Object.getPrototypeOf(ns) === null);
                console.log(ns[Symbol.toStringTag]);
                console.log(Object.prototype.toString.call(ns));
                console.log(Object.keys(ns).join(","));
                console.log(ns.a, ns.alpha, ns.m, ns.z, ns.default === undefined);
                console.log(ns.sub.default, ns.sub.a);
                console.log(Object.isExtensible(ns));
                let threw = false;
                try { ns.a = 99; } catch (e) { threw = e instanceof TypeError; }
                console.log(threw);
                const desc = Object.getOwnPropertyDescriptor(ns, "m");
                console.log(desc.value, desc.writable, desc.enumerable, desc.configurable);
                "#,
            ),
        ],
        "main.js",
    );
    assert_eq!(
        out,
        vec![
            "true",
            "Module",
            "[object Module]",
            "a,alpha,m,sub,z",
            "2 2 3 1 true",
            "ignored-by-star 2",
            "false",
            "true",
            "3 true true false",
        ]
    );
}

#[test]
fn live_bindings_across_imports_namespaces_and_reexports() {
    let out = run_in_memory(
        &[
            (
                "counter.js",
                r#"
                export let count = 0;
                export function inc() { count += 1; }
                export function setCount(v) { count = v; }
                export const FIXED = 10;
                "#,
            ),
            (
                "reexport.js",
                r#"
                export { count as liveCount, inc } from "./counter.js";
                export * from "./counter.js";
                "#,
            ),
            (
                "main.js",
                r#"
                import { count, inc, setCount, FIXED } from "./counter.js";
                import * as ns from "./counter.js";
                import { liveCount } from "./reexport.js";
                import * as reNs from "./reexport.js";

                console.log(count, ns.count, liveCount, reNs.count);
                inc();
                inc();
                console.log(count, ns.count, liveCount, reNs.count);
                console.log(Object.getOwnPropertyDescriptor(ns, "count").value);
                setCount(99);
                console.log(count, ns.count, liveCount, reNs.liveCount);

                let impWriteErr = false;
                try { count = 5; } catch (e) { impWriteErr = e instanceof TypeError; }
                let constImportErr = false;
                try { FIXED = 20; } catch (e) { constImportErr = e instanceof TypeError; }
                console.log(impWriteErr, constImportErr);
                "#,
            ),
        ],
        "main.js",
    );
    assert_eq!(
        out,
        vec![
            "0 0 0 0",
            "2 2 2 2",
            "2",
            "99 99 99 99",
            "true true",
        ]
    );
}

#[test]
fn circular_dependencies_with_hoisted_functions_and_this_undefined() {
    let out = run_in_memory(
        &[
            (
                "a.js",
                r#"
                import { bFn, getBThis } from "./b.js";
                export const topThisIsUndef = (this === undefined);
                export function aFn(n) {
                    if (n <= 0) return 0;
                    return n + bFn(n - 1);
                }
                export const sum5 = bFn(5);
                export const bCallThisUndef = getBThis();
                "#,
            ),
            (
                "b.js",
                r#"
                import { aFn } from "./a.js";
                export function bFn(n) {
                    if (n <= 0) return 0;
                    return n + aFn(n - 1);
                }
                export function getBThis() {
                    return this === undefined;
                }
                export const initFromA = aFn(3);
                "#,
            ),
            (
                "main.js",
                r#"
                import { sum5, topThisIsUndef, bCallThisUndef } from "./a.js";
                import { initFromA } from "./b.js";
                console.log(sum5, initFromA, topThisIsUndef, bCallThisUndef);
                "#,
            ),
        ],
        "main.js",
    );
    assert_eq!(out, vec!["15 6 true true"]);
}

#[test]
fn circular_tdz_throws_reference_error() {
    let msg = eval_in_memory_err(
        &[
            (
                "a.js",
                r#"
                import { b } from "./b.js";
                export const a = 1;
                console.log(b);
                "#,
            ),
            (
                "b.js",
                r#"
                import { a } from "./a.js";
                export const b = a + 1;
                "#,
            ),
        ],
        "a.js",
    );
    assert!(
        msg.contains("ReferenceError"),
        "expected ReferenceError for circular TDZ, got: {msg}"
    );
}

#[test]
fn import_meta_and_dynamic_import_in_memory_bundle() {
    let out = run_in_memory(
        &[
            (
                "src/lib/helper.js",
                r#"
                export const metaUrl = import.meta.url;
                export function getMeta() { return import.meta; }
                export let value = 7;
                export function bump() { value += 1; }
                export function loadSibling() { return import("./sibling.js"); }
                "#,
            ),
            (
                "src/lib/sibling.js",
                r#"
                export const tag = "from-sibling";
                export const sibUrl = import.meta.url;
                "#,
            ),
            (
                "src/main.js",
                r#"
                import { metaUrl, getMeta, loadSibling } from "./lib/helper.js";
                console.log(import.meta.url.endsWith("src/main.js"));
                console.log(metaUrl.endsWith("src/lib/helper.js"));
                console.log(import.meta !== getMeta());
                console.log(Object.getPrototypeOf(import.meta) === null);

                const p1 = import("./lib/helper.js");
                const p2 = import("./lib/helper.js");
                console.log(p1 !== p2);

                const ns1 = await p1;
                const ns2 = await p2;
                console.log(ns1 === ns2, ns1.value);
                ns1.bump();
                console.log(ns2.value);

                const sib = await loadSibling();
                console.log(sib.tag, sib.sibUrl.endsWith("src/lib/sibling.js"));

                let missingRejected = false;
                try {
                    await import("./does-not-exist.js");
                } catch (e) {
                    missingRejected = e instanceof Error;
                }
                let symRejected = false;
                try {
                    await import(Symbol("bad"));
                } catch (e) {
                    symRejected = e instanceof TypeError;
                }
                console.log(missingRejected, symRejected);
                "#,
            ),
        ],
        "src/main.js",
    );
    assert_eq!(
        out,
        vec![
            "true",
            "true",
            "true",
            "true",
            "true",
            "true 7",
            "8",
            "from-sibling true",
            "true true",
        ]
    );
}

#[test]
fn filesystem_module_loader_and_dynamic_import_from_script() {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("kodra_esm_test_{stamp}_{}", std::process::id()));
    let sub = dir.join("sub");
    fs::create_dir_all(&sub).unwrap();

    fs::write(
        sub.join("dep.mjs"),
        r#"
        export let n = 10;
        export function add(k) { n += k; return n; }
        export default "fs-ok";
        "#,
    )
    .unwrap();
    fs::write(
        dir.join("entry.mjs"),
        r#"
        import def, { n, add } from "./sub/dep.mjs";
        console.log(def, n, add(5), n);
        console.log(import.meta.url.startsWith("file://"));
        "#,
    )
    .unwrap();

    // 1. Run .mjs entry directly via FileSystemModuleLoader
    let mut vm = Vm::new();
    vm.capture_output = true;
    vm.module_state.loader = Some(Box::new(FileSystemModuleLoader::new(&dir)));
    let entry_path = dir.join("entry.mjs");
    kodra_vm::modules::eval_module(&mut vm, entry_path.to_str().unwrap()).unwrap();
    assert_eq!(vm.output_lines, vec!["fs-ok 10 15 15", "true"]);

    // 2. Dynamic import() from classic script mode
    let mut vm2 = Vm::new();
    vm2.capture_output = true;
    vm2.module_state.loader = Some(Box::new(FileSystemModuleLoader::new(&dir)));
    vm2.eval(
        r#"
        import("./sub/dep.mjs").then(m => {
            console.log(m.default, m.n, m.add(7), m.n);
        });
        "#,
    )
    .unwrap();
    assert_eq!(vm2.output_lines, vec!["fs-ok 10 17 17"]);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn ambiguous_star_exports_and_early_syntax_errors() {
    // Ambiguous star export: namespace omits it, explicit import rejects with SyntaxError
    let out = run_in_memory(
        &[
            ("a.js", "export const x = 1; export const aOnly = 10;"),
            ("b.js", "export const x = 2; export const bOnly = 20;"),
            ("c.js", "export * from './a.js'; export * from './b.js';"),
            (
                "main.js",
                r#"
                import * as ns from "./c.js";
                console.log(Object.keys(ns).join(","));
                console.log("x" in ns, ns.aOnly, ns.bOnly);
                "#,
            ),
        ],
        "main.js",
    );
    assert_eq!(out, vec!["aOnly,bOnly", "false 10 20"]);

    let err = eval_in_memory_err(
        &[
            ("a.js", "export const x = 1;"),
            ("b.js", "export const x = 2;"),
            ("c.js", "export * from './a.js'; export * from './b.js';"),
            ("main.js", "import { x } from './c.js';"),
        ],
        "main.js",
    );
    assert!(err.contains("SyntaxError"), "expected SyntaxError, got: {err}");

    // Diamond star export is NOT ambiguous!
    let out_diamond = run_in_memory(
        &[
            ("base.js", "export const shared = 123;"),
            ("left.js", "export * from './base.js';"),
            ("right.js", "export * from './base.js';"),
            ("top.js", "export * from './left.js'; export * from './right.js';"),
            ("main.js", "import { shared } from './top.js'; console.log(shared);"),
        ],
        "main.js",
    );
    assert_eq!(out_diamond, vec!["123"]);

    // Early syntax errors in script & module parsing
    let mut interner = kodra_ast::Interner::new();
    assert!(kodra_parser::parse("import.meta;", &mut interner).is_err());
    assert!(kodra_parser::parse("new import('./a.js');", &mut interner).is_err());
    assert!(kodra_parser::parse("import();", &mut interner).is_err());
    assert!(kodra_parser::parse("import x from './a.js';", &mut interner).is_err());
    assert!(kodra_parser::parse("export const x = 1;", &mut interner).is_err());
    assert!(kodra_parser::parse_module("export const x = 1; export const x = 2;", &mut interner).is_err());
    assert!(kodra_parser::parse_module("export { missing };", &mut interner).is_err());
    assert!(kodra_parser::parse_module("if (true) { export const x = 1; }", &mut interner).is_err());
    assert!(kodra_parser::parse_module("import data from './a.json' with { type: 'json' };", &mut interner).is_ok());
}

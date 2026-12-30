use kodra_vm::modules::{eval_module, eval_module_source};
use kodra_vm::{InMemoryModuleLoader, ObjKind, Vm, FLAG_HAS_OWN_META};
use std::time::Instant;

fn eval_str(vm: &mut Vm, src: &str) -> String {
    let v = vm.eval(src).unwrap_or_else(|e| panic!("eval failed: {e}"));
    vm.val_to_rust_string(v)
}

fn eval_mod_with_loader(files: &[(&str, &str)], entry: &str) -> (Vm, u32) {
    let mut vm = Vm::new();
    let mut loader = InMemoryModuleLoader::new();
    for &(id, src) in files {
        loader.insert(id, src);
    }
    vm.module_state.loader = Some(Box::new(loader));
    let ns_val = eval_module(&mut vm, entry)
        .unwrap_or_else(|e| panic!("eval_module({entry}) failed: {e}"));
    let ns_oid = ns_val.as_obj_id().expect("module namespace object");
    (vm, ns_oid)
}

/// Count how many plain module env/imp objects in `env_roots` (excluding `init_oid`s, which only
/// hold setter-only accessors) still have `shape.has_own_accessor == true`.
fn count_getter_env_objects_with_accessors(vm: &Vm) -> usize {
    vm.module_state
        .env_roots
        .iter()
        .copied()
        .filter(|&oid| {
            let obj = vm.heap.objects[oid as usize];
            if obj.kind != ObjKind::Plain || !vm.heap.shapes.get(obj.shape).has_own_accessor {
                return false;
            }
            // Distinguish env/live/imp objects (which install getter accessors) from init_oid (setter-only).
            vm.heap
                .accessors
                .iter()
                .any(|(&(o, _), acc)| o == oid && acc.getter.is_some())
        })
        .count()
}

// ============================================================================
// 1. ESM Binding Materialization & `live_env_oid` Split
// ============================================================================

#[test]
fn esm_private_and_exported_non_mutated_bindings_materialize_cleanly() {
    let (mut vm, ns_oid) = eval_mod_with_loader(
        &[
            (
                "./lib.mjs",
                r#"
                var hoistedVar = 10;
                hoistedVar = 15;
                var privVar = 20;
                let privLet = 30;
                function privFn(x) { privVar += x; privLet += x; return privVar + privLet; }
                class PrivBox { constructor(v) { this.v = v; } }

                export var expVar = 100;
                expVar = 105;
                export let expLet = 200;
                export function expFn(n) {
                    const b = new PrivBox(n);
                    return hoistedVar + expVar + expLet + privFn(b.v);
                }
                export class ExpPair {
                    constructor(a, b) { this.sum = a + b; }
                }
                export default function defFn() { return expVar + expLet; }
                "#,
            ),
            (
                "./main.mjs",
                r#"
                import defFn, { expVar, expLet, expFn, ExpPair } from "./lib.mjs";
                export const r1 = expFn(5);
                export const r2 = expFn(1);
                export const r3 = new ExpPair(expVar, expLet).sum;
                export const r4 = defFn();
                export const assignErr = (() => {
                    try {
                        expVar = 999;
                        return "no-error";
                    } catch (e) {
                        return e.name;
                    }
                })();
                "#,
            ),
        ],
        "./main.mjs",
    );

    let a_r1 = vm.intern_atom("r1");
    let a_r2 = vm.intern_atom("r2");
    let a_r3 = vm.intern_atom("r3");
    let a_r4 = vm.intern_atom("r4");
    let a_err = vm.intern_atom("assignErr");

    assert_eq!(vm.heap.get_own_prop(ns_oid, a_r1).unwrap().as_int(), Some(380)); // 15+105+200+(25+35)
    assert_eq!(vm.heap.get_own_prop(ns_oid, a_r2).unwrap().as_int(), Some(382)); // 15+105+200+(26+36)
    assert_eq!(vm.heap.get_own_prop(ns_oid, a_r3).unwrap().as_int(), Some(305));
    assert_eq!(vm.heap.get_own_prop(ns_oid, a_r4).unwrap().as_int(), Some(305));
    let err_v = vm.heap.get_own_prop(ns_oid, a_err).unwrap();
    assert_eq!(vm.val_to_rust_string(err_v), "TypeError");

    // ZERO getter accessors may remain on EITHER `./lib.mjs`'s env_oid OR `./main.mjs`'s env_oid/imp_oid!
    assert_eq!(
        count_getter_env_objects_with_accessors(&vm),
        0,
        "All non-exported and never-reassigned exported bindings + importer slots must be materialized"
    );

    // `./lib.mjs` had ZERO `const` bindings, so its `env_oid` must also clear `FLAG_HAS_OWN_META`!
    let a_priv = vm.intern_atom("privVar");
    let lib_env_oid = vm
        .module_state
        .env_roots
        .iter()
        .copied()
        .find(|&oid| vm.heap.get_own_prop(oid, a_priv).is_some())
        .expect("lib env_oid");
    assert_eq!(
        vm.heap.objects[lib_env_oid as usize].flags & FLAG_HAS_OWN_META,
        0,
        "Non-const env_oid must clear FLAG_HAS_OWN_META for 1-cycle SetProp ICs"
    );
}

#[test]
fn esm_exported_mutated_live_bindings_split_to_live_env_oid() {
    let (mut vm, ns_oid) = eval_mod_with_loader(
        &[
            (
                "./counter.mjs",
                r#"
                var p0 = 1, p1 = 2, p2 = 3, p3 = 4;
                export var staticBase = 100;
                export let counter = 0;
                export var total = 10;
                export let destructured = 5;
                export let postfixVal = 7;

                export function inc(delta) {
                    counter += delta;
                    total = total + delta;
                    [destructured] = [destructured + delta];
                    postfixVal++;
                    p0 += 1;
                    return p0 + p1 + p2 + p3 + staticBase;
                }
                export function snapshot() {
                    return `${counter},${total},${destructured},${postfixVal}`;
                }
                "#,
            ),
            (
                "./consumer.mjs",
                r#"
                import * as ns from "./counter.mjs";
                import { counter, total, destructured, postfixVal, staticBase, inc, snapshot } from "./counter.mjs";

                const s0 = `${counter},${total},${destructured},${postfixVal}|${ns.counter},${ns.total},${ns.destructured},${ns.postfixVal}`;
                const h1 = inc(3);
                const s1 = `${counter},${total},${destructured},${postfixVal}|${ns.counter},${ns.total},${ns.destructured},${ns.postfixVal}|${snapshot()}`;
                const h2 = inc(4);
                const s2 = `${counter},${total},${destructured},${postfixVal}|${ns.counter},${ns.total},${ns.destructured},${ns.postfixVal}|${snapshot()}`;
                export const result = JSON.stringify({ s0, s1, s2, h1, h2, staticBase });
                "#,
            ),
        ],
        "./consumer.mjs",
    );

    let a_res = vm.intern_atom("result");
    let res = vm.val_to_rust_string(vm.heap.get_own_prop(ns_oid, a_res).unwrap());
    assert_eq!(
        res,
        r#"{"s0":"0,10,5,7|0,10,5,7","s1":"3,13,8,8|3,13,8,8|3,13,8,8","s2":"7,17,12,9|7,17,12,9|7,17,12,9","h1":111,"h2":112,"staticBase":100}"#
    );

    // Crucial invariant: `./counter.mjs`'s main `env_oid` (holding `p0..p3`, `staticBase`, `inc`, `snapshot`)
    // MUST have `has_own_accessor == false`, because `counter`/`total`/`destructured`/`postfixVal`
    // live on the separate `live_env_oid`!
    let a_p0 = vm.intern_atom("p0");
    let counter_env_oid = vm
        .module_state
        .env_roots
        .iter()
        .copied()
        .find(|&oid| vm.heap.get_own_prop(oid, a_p0).is_some())
        .expect("counter env_oid");
    assert!(
        !vm.heap.shapes.get(vm.heap.objects[counter_env_oid as usize].shape).has_own_accessor,
        "counter.mjs main env_oid must stay accessor-free even when exported mutable bindings exist"
    );
}

#[test]
fn esm_circular_imports_hoisted_var_and_tdz() {
    // 1. Valid circular graph with hoisted `var` and `function`
    let (mut vm, ns_oid) = eval_mod_with_loader(
        &[
            (
                "./a.mjs",
                r#"
                import { readFromB, bVal } from "./b.mjs";
                export var aHoisted = 42;
                export function getA() { return aHoisted; }
                export const log = [readFromB(), bVal];
                "#,
            ),
            (
                "./b.mjs",
                r#"
                import { aHoisted, getA } from "./a.mjs";
                const seenDuringInit = aHoisted;
                export var bVal = 99;
                export function readFromB() {
                    return `${seenDuringInit}:${aHoisted}:${getA()}`;
                }
                "#,
            ),
        ],
        "./a.mjs",
    );
    let a_log = vm.intern_atom("log");
    let log_val = vm.heap.get_own_prop(ns_oid, a_log).unwrap();
    let log_oid = log_val.as_obj_id().unwrap();
    let arr = &vm.heap.arrays[vm.heap.objects[log_oid as usize].extra as usize];
    assert_eq!(vm.val_to_rust_string(arr[0]), "undefined:42:42");
    assert_eq!(arr[1].as_int(), Some(99));
    // After SCC completes, BOTH a.mjs and b.mjs env_oid/imp_oid are accessor-free!
    assert_eq!(count_getter_env_objects_with_accessors(&vm), 0);

    // 2. Circular TDZ on `export let` MUST still throw `ReferenceError`!
    let mut vm2 = Vm::new();
    let mut loader2 = InMemoryModuleLoader::new();
    loader2.insert(
        "./tdz_a.mjs",
        r#"
        import { readTdz } from "./tdz_b.mjs";
        export let tdzExport = 123;
        export const out = readTdz();
        "#,
    );
    loader2.insert(
        "./tdz_b.mjs",
        r#"
        import { tdzExport } from "./tdz_a.mjs";
        export const early = tdzExport;
        export function readTdz() { return early; }
        "#,
    );
    vm2.module_state.loader = Some(Box::new(loader2));
    let err = eval_module(&mut vm2, "./tdz_a.mjs").expect_err("TDZ must throw ReferenceError");
    assert!(
        err.to_string().contains("ReferenceError"),
        "expected ReferenceError for circular TDZ, got: {err}"
    );

    // 3. Local non-exported `let` TDZ accessed from hoisted function during circular init!
    let mut vm3 = Vm::new();
    let mut loader3 = InMemoryModuleLoader::new();
    loader3.insert(
        "./ltdz_a.mjs",
        r#"
        import "./ltdz_b.mjs";
        let privateTdz = 77;
        export function peekPrivate() { return privateTdz; }
        "#,
    );
    loader3.insert(
        "./ltdz_b.mjs",
        r#"
        import { peekPrivate } from "./ltdz_a.mjs";
        export const oops = peekPrivate();
        "#,
    );
    vm3.module_state.loader = Some(Box::new(loader3));
    let err3 = eval_module(&mut vm3, "./ltdz_a.mjs").expect_err("local TDZ must throw ReferenceError");
    assert!(
        err3.to_string().contains("ReferenceError"),
        "expected ReferenceError for local non-exported TDZ, got: {err3}"
    );
}

#[test]
fn esm_direct_eval_bailout_preserves_live_bindings() {
    let (mut vm, ns_oid) = eval_mod_with_loader(
        &[
            (
                "./ev.mjs",
                r#"
                var localState = 10;
                export let secret = 1;
                export function bump() {
                    secret = 777;
                    return eval("1 + 1") + localState;
                }
                "#,
            ),
            (
                "./main.mjs",
                r#"
                import * as ns from "./ev.mjs";
                import { secret, bump } from "./ev.mjs";
                const before = `${secret}:${ns.secret}`;
                const evalRes = bump();
                const after = `${secret}:${ns.secret}:${evalRes}`;
                export const out = `${before}->${after}`;
                "#,
            ),
        ],
        "./main.mjs",
    );
    let a_out = vm.intern_atom("out");
    let out_v = vm.heap.get_own_prop(ns_oid, a_out).unwrap();
    assert_eq!(vm.val_to_rust_string(out_v), "1:1->777:777:12");

    // Because `./ev.mjs` contains a direct `eval(...)`, its non-const local binding `localState`
    // must conservatively bail out of materialization and stay on `live_env_oid` with accessors intact.
    let a_local = vm.intern_atom("localState");
    let ev_live_oid = vm
        .module_state
        .env_roots
        .iter()
        .copied()
        .find(|&oid| vm.heap.get_own_prop(oid, a_local).is_some())
        .expect("ev.mjs live_env_oid");
    assert!(
        vm.heap.shapes.get(vm.heap.objects[ev_live_oid as usize].shape).has_own_accessor,
        "direct eval() bailout must keep non-const bindings live with accessors"
    );
}

#[test]
fn esm_dynamic_import_of_already_evaluated_module_materializes_importer() {
    let (mut vm, ns_oid) = eval_mod_with_loader(
        &[
            (
                "./base.mjs",
                r#"
                export var answer = 42;
                export function mul(x) { return x * answer; }
                "#,
            ),
            (
                "./late.mjs",
                r#"
                import { answer, mul } from "./base.mjs";
                export const val = mul(2) + answer;
                "#,
            ),
            (
                "./entry.mjs",
                r#"
                import { answer } from "./base.mjs";
                export let got = 0;
                import("./late.mjs").then((m) => { got = m.val + answer; });
                "#,
            ),
        ],
        "./entry.mjs",
    );
    let a_got = vm.intern_atom("got");
    assert_eq!(vm.heap.get_own_prop(ns_oid, a_got).unwrap().as_int(), Some(168));
}

#[test]
fn esm_request_checkpoint_hermetic_with_materialized_and_live_bindings() {
    let mut vm = Vm::new();
    let mut loader = InMemoryModuleLoader::new();
    loader.insert(
        "./state.mjs",
        r#"
        let privateHits = 0;
        export var baseWeight = 10;
        export let exportedHits = 0;
        export function handle(n) {
            privateHits += n;
            exportedHits += n * 2;
            return `${privateHits}:${exportedHits}:${baseWeight}`;
        }
        "#,
    );
    loader.insert(
        "./app.mjs",
        r#"
        import { exportedHits, baseWeight, handle } from "./state.mjs";
        globalThis.__invoke = (n) => `${handle(n)}|imp=${exportedHits}:${baseWeight}`;
        "#,
    );
    vm.module_state.loader = Some(Box::new(loader));
    eval_module(&mut vm, "./app.mjs").expect("eval app.mjs");

    let ckpt = vm.capture_request_checkpoint();

    // Request 1
    let r1a = eval_str(&mut vm, "__invoke(3)");
    let r1b = eval_str(&mut vm, "__invoke(2)");
    assert_eq!(r1a, "3:6:10|imp=6:10");
    assert_eq!(r1b, "5:10:10|imp=10:10");

    // Restore checkpoint -> Request 2 must observe pristine 0 state!
    vm.restore_request_checkpoint(&ckpt);
    let r2 = eval_str(&mut vm, "__invoke(1)");
    assert_eq!(r2, "1:2:10|imp=2:10");

    // Restore checkpoint -> Request 3 must observe pristine 0 state!
    vm.restore_request_checkpoint(&ckpt);
    let r3 = eval_str(&mut vm, "__invoke(4)");
    assert_eq!(r3, "4:8:10|imp=8:10");
}

// ============================================================================
// 2. `Utf16StrCache` Surrogate Pairs, 50 KB Unicode O(N) Speed & GC Soundness
// ============================================================================

#[test]
fn utf16_surrogate_pairs_and_checkpoint_boundary_exactness() {
    let mut vm = Vm::new();
    // Place `😀` (U+1F600, 4 UTF-8 bytes, 2 UTF-16 units: 0xD83D, 0xDE00) at:
    // - index 0 (start of string)
    // - index 63 (straddling the 64-unit checkpoint boundary: high at 63, low at 64!)
    // - index 128 (exactly on checkpoint 128!)
    // Plus 2-byte `é` (U+00E9), 3-byte em-dash `—` (U+2014) and CJK `中` (U+4E2D), and `𠮷` (U+20BB7).
    let res = eval_str(
        &mut vm,
        r#"
        const pad61 = "a".repeat(61);
        const s = "😀" + pad61 + "😀" + "b".repeat(61) + "—中" + "😀" + "é𠮷z";
        // Verify length: 2 + 61 + 2 + 61 + 2 + 2 + 1 + 2 + 1 = 134
        const len = s.length;

        // Sequential charCodeAt + random backward/forward jumps across checkpoints
        const codes = [];
        for (let i = 0; i < s.length; i++) codes.push(s.charCodeAt(i));

        const check = {
            len,
            c0: s.charCodeAt(0),        // 0xD83D (55357)
            c1: s.charCodeAt(1),        // 0xDE00 (56320)
            c63: s.charCodeAt(63),      // 0xD83D (straddling checkpoint 64!)
            c64: s.charCodeAt(64),      // 0xDE00 (checkpoint 64 LOW surrogate!)
            c65: s.charCodeAt(65),      // 'b' (98)
            c126: s.charCodeAt(126),    // '—' (8212)
            c127: s.charCodeAt(127),    // '中' (20013)
            c128: s.charCodeAt(128),    // 0xD83D
            c129: s.charCodeAt(129),    // 0xDE00
            c130: s.charCodeAt(130),    // 'é' (233)
            c131: s.charCodeAt(131),    // 0xD842 (55362)
            c132: s.charCodeAt(132),    // 0xDFB7 (57271)
            c133: s.charCodeAt(133),    // 'z' (122)
            cOob: Number.isNaN(s.charCodeAt(134)),
            cNeg: Number.isNaN(s.charCodeAt(-1)),
            // Reverse random jumps back to checkpoint 64 and 0
            jump64: s.charCodeAt(64),
            jump63: s.charCodeAt(63),
            jump1: s.charCodeAt(1),
            jump0: s.charCodeAt(0),
            // codePointAt
            cp0: s.codePointAt(0),      // 0x1F600 (128512)
            cp1: s.codePointAt(1),      // 0xDE00  (56320)
            cp63: s.codePointAt(63),    // 0x1F600 (128512)
            cp64: s.codePointAt(64),    // 0xDE00  (56320)
            cp131: s.codePointAt(131),  // 0x20BB7 (134071)
            cp132: s.codePointAt(132),  // 0xDFB7  (57271)
            cpOob: s.codePointAt(134) === undefined,
            // slice & substring on char boundaries AND mid-surrogate
            sliceEmoji: s.slice(63, 65),
            sliceAscii: s.slice(65, 70),
            sliceTail: s.slice(-3),
            sliceMidStart: s.slice(64, 67),  // "\uDE00bb" (ECMA-262 well-formed lone surrogate)
            sliceMidEnd: s.slice(62, 64),    // "a\uD83D" (ECMA-262 well-formed lone surrogate)
            subSwap: s.substring(65, 63),
            // indexOf before, on low surrogate, and after emoji
            idxFirst: s.indexOf("😀"),
            idxSecondFrom1: s.indexOf("😀", 1),
            idxSecondFrom2: s.indexOf("😀", 2),
            idxThirdFrom64: s.indexOf("😀", 64),
            idxDash: s.indexOf("—"),
            idxZ: s.indexOf("z", 64),
            idxEmptyAt64: s.indexOf("", 64),
            // startsWith & endsWith
            sw63: s.startsWith("😀", 63),
            sw64Bad: s.startsWith("😀", 64),
            sw64Empty: s.startsWith("", 64),
            sw65: s.startsWith("bbb", 65),
            sw126: s.startsWith("—中😀", 126),
            ew65: s.endsWith("😀", 65),
            ew64Bad: s.endsWith("😀", 64),
            ew64Empty: s.endsWith("", 64),
            ew128: s.endsWith("—中", 128),
            // charAt
            ch65: s.charAt(65),
            ch126: s.charAt(126),
            ch63Len: s.charAt(63).length,
            ch64Len: s.charAt(64).length,
            chOob: s.charAt(999),
            seqMatch: codes[63] === 0xD83D && codes[64] === 0xDE00 && codes[131] === 0xD842 && codes[132] === 0xDFB7,
        };
        JSON.stringify(check);
        "#,
    );

    let expected = serde_json_like_check();
    assert_eq!(res, expected);
}

fn serde_json_like_check() -> String {
    concat!(
        r#"{"len":134,"c0":55357,"c1":56832,"c63":55357,"c64":56832,"c65":98,"#,
        r#""c126":8212,"c127":20013,"c128":55357,"c129":56832,"c130":233,"c131":55362,"c132":57271,"c133":122,"#,
        r#""cOob":true,"cNeg":true,"jump64":56832,"jump63":55357,"jump1":56832,"jump0":55357,"#,
        r#""cp0":128512,"cp1":56832,"cp63":128512,"cp64":56832,"cp131":134071,"cp132":57271,"cpOob":true,"#,
        r#""sliceEmoji":"😀","sliceAscii":"bbbbb","sliceTail":"𠮷z","sliceMidStart":"\ude00bb","sliceMidEnd":"a\ud83d","subSwap":"😀","#,
        r#""idxFirst":0,"idxSecondFrom1":63,"idxSecondFrom2":63,"idxThirdFrom64":128,"idxDash":126,"idxZ":133,"idxEmptyAt64":64,"#,
        r#""sw63":true,"sw64Bad":false,"sw64Empty":true,"sw65":true,"sw126":true,"#,
        r#""ew65":true,"ew64Bad":false,"ew64Empty":true,"ew128":true,"#,
        r#""ch65":"b","ch126":"—","ch63Len":1,"ch64Len":1,"chOob":"","seqMatch":true}"#,
    )
    .to_owned()
}

#[test]
fn utf16_50kb_unicode_sequential_loop_is_linear_and_fast() {
    let mut vm = Vm::new();
    let block = "Kodra Architecture — Part 42 🚀 日本語 café 0123456789abcdef\n";
    let big = block.repeat(800); // > 50 KB UTF-8, > 48k UTF-16 units
    let mut expected_h: u32 = 2166136261;
    let mut expected_u16_len = 0usize;
    for u in big.encode_utf16() {
        expected_h ^= u as u32;
        expected_h = expected_h.wrapping_mul(16777619);
        expected_u16_len += 1;
    }

    // 1. Direct C-ABI JIT fast-path sequential loop (`jit_str_length_fast` + `jit_str_char_code_at_method_fast`):
    // proves O(N) performance (< 5 ms!) for JIT-compiled `for (let i = 0; i < s.length; i++) s.charCodeAt(i)`!
    let sid = vm.heap.alloc_string(big.clone());
    let str_bits = kodra_vm::Value::from_str_id(sid).bits();
    let t_jit = Instant::now();
    let mut jit_h: u32 = 2166136261;
    let mut i = 0i32;
    loop {
        let len_bits = kodra_vm::jit_fastpaths::jit_str_length_fast(&vm as *const Vm, str_bits);
        let len = kodra_vm::Value::from_bits(len_bits).as_int().unwrap();
        if i >= len {
            break;
        }
        let c_bits = kodra_vm::jit_fastpaths::jit_str_char_code_at_method_fast(
            &vm as *const Vm,
            str_bits,
            kodra_vm::Value::from_int(i).bits(),
        );
        let code = kodra_vm::Value::from_bits(c_bits).as_int().unwrap() as u32;
        jit_h ^= code;
        jit_h = jit_h.wrapping_mul(16777619);
        i += 1;
    }
    let jit_ms = t_jit.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(i as usize, expected_u16_len);
    assert_eq!(jit_h, expected_h);
    assert!(
        jit_ms < 5.0,
        "50 KB Unicode JIT fast-path loop must run in < 5 ms (took {jit_ms:.2} ms)"
    );

    // 2. Also verify `builtins::str_char_code_at` & `str_slice` in interpreter JS loop (O(N), zero string clones!)
    let t_interp = Instant::now();
    let res = eval_str(
        &mut vm,
        r#"
        const block = "Kodra Architecture — Part 42 🚀 日本語 café 0123456789abcdef\n";
        const big = block.repeat(800);
        function fnv1a(str) {
            let h = 2166136261 >>> 0;
            const n = str.length;
            for (let i = 0; i < n; i++) {
                h ^= str.charCodeAt(i);
                h = Math.imul(h, 16777619) >>> 0;
            }
            return h >>> 0;
        }
        const h1 = fnv1a(big);
        const h2 = fnv1a(big);
        const asciiSub = big.slice(0, 18);
        JSON.stringify({ len: big.length, eq: h1 === h2, h1, asciiSub });
        "#,
    );
    let interp_ms = t_interp.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(
        res,
        format!(
            r#"{{"len":{expected_u16_len},"eq":true,"h1":{expected_h},"asciiSub":"Kodra Architecture"}}"#
        )
    );
    assert!(
        interp_ms < 50.0,
        "50 KB Unicode interpreter charCodeAt loop must be O(N) (took {interp_ms:.2} ms)"
    );

    // 3. Also test `jit_str_slice2_fast`, `jit_str_index_of_from_fast`, `jit_str_starts_with_pos_fast` on non-ASCII!
    let needle_sid = vm.heap.alloc_str("🚀");
    let needle_bits = kodra_vm::Value::from_str_id(needle_sid).bits();
    let idx_bits = kodra_vm::jit_fastpaths::jit_str_index_of_from_fast(
        &vm as *const Vm,
        str_bits,
        needle_bits,
        kodra_vm::Value::from_int(0).bits(),
    );
    let first_rocket = kodra_vm::Value::from_bits(idx_bits).as_int().unwrap();
    assert_eq!(first_rocket, 29);
    let sw_bits = kodra_vm::jit_fastpaths::jit_str_starts_with_pos_fast(
        &vm as *const Vm,
        str_bits,
        needle_bits,
        kodra_vm::Value::from_int(first_rocket).bits(),
    );
    assert_eq!(kodra_vm::Value::from_bits(sw_bits), kodra_vm::Value::TRUE);
    let slice_bits = kodra_vm::jit_fastpaths::jit_str_slice2_fast(
        &mut vm as *mut Vm,
        str_bits,
        kodra_vm::Value::from_int(0).bits(),
        kodra_vm::Value::from_int(18).bits(),
    );
    let slice_sid = kodra_vm::Value::from_bits(slice_bits).as_str_id().unwrap();
    assert_eq!(vm.heap.str_ref(slice_sid), "Kodra Architecture");
    assert!(vm.heap.strings[slice_sid as usize].is_ascii_fast());
}

#[test]
fn utf16_cache_invalidates_cleanly_across_gc_and_slot_reuse() {
    let mut vm = Vm::new();
    // Phase 1: allocate and cache 300 distinct non-ASCII strings (also exercises >256 eviction!)
    let r1 = eval_str(
        &mut vm,
        r#"
        let sum = 0;
        for (let i = 0; i < 300; i++) {
            const s = "—".repeat(20 + (i % 10)) + "😀" + String(i);
            sum += s.length + s.charCodeAt(0) + s.charCodeAt(20 + (i % 10));
        }
        String(sum);
        "#,
    );
    // Force full mark-sweep GC so those temporary strings are swept into `free_strings`!
    let stats = vm.collect_garbage();
    assert!(stats.total_runs >= 1);

    // Phase 2: allocate NEW non-ASCII strings of different lengths/contents that reuse freed `sid`s!
    let r2 = eval_str(
        &mut vm,
        r#"
        let ok = true;
        for (let i = 0; i < 300; i++) {
            const s = "中".repeat(5 + (i % 7)) + "𠮷" + "x".repeat(i % 15);
            const expectedLen = (5 + (i % 7)) + 2 + (i % 15);
            if (s.length !== expectedLen) ok = false;
            if (s.charCodeAt(0) !== 0x4E2D) ok = false;
            if (s.charCodeAt(5 + (i % 7)) !== 0xD842) ok = false;
            if (s.charCodeAt(6 + (i % 7)) !== 0xDFB7) ok = false;
        }
        String(ok);
        "#,
    );
    assert!(!r1.is_empty());
    assert_eq!(r2, "true");
}

#[test]
fn utf16_ascii_slice_of_unicode_parent_is_marked_ascii() {
    let mut vm = Vm::new();
    let v = vm
        .eval(
            r#"
            const doc = "Header — " + "abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789" + " 🚀";
            doc.slice(9, 81);
            "#,
        )
        .expect("eval slice");
    let sid = v.as_str_id().expect("string result");
    assert_eq!(
        vm.heap.str_ref(sid),
        "abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    );
    assert!(
        vm.heap.strings[sid as usize].is_ascii_fast(),
        "Pure ASCII slice extracted from a Unicode parent must have is_ascii_fast() == true"
    );
}

// ============================================================================
// 3. `own_property_keys_ordered` Fast Path & ECMA-262 Order Parity
// ============================================================================

#[test]
fn own_property_keys_ordered_with_meta_indices_symbols_and_accessors() {
    let mut vm = Vm::new();
    let res = eval_str(
        &mut vm,
        r#"
        // 1. Plain object with FLAG_HAS_OWN_META (non-enumerable data props, NO accessors)
        const metaObj = {};
        Object.defineProperty(metaObj, "hidden", { value: 1, enumerable: false, writable: true, configurable: true });
        metaObj.alpha = 2;
        Object.defineProperty(metaObj, "beta", { value: 3, enumerable: true, writable: false, configurable: true });

        // 2. Object with canonical array indices + strings + symbols
        const sym1 = Symbol("s1");
        const sym2 = Symbol("s2");
        const mixed = { b: 1, "10": 2, a: 3, "2": 4, "0": 5 };
        mixed[sym1] = 6;
        mixed[sym2] = 7;

        // 3. Object with accessor converted back to data (preserving insertion order via STORE_KEY_ORDER)
        const accObj = { first: 1 };
        Object.defineProperty(accObj, "mid", { get() { return 2; }, enumerable: true, configurable: true });
        accObj.last = 3;
        Object.defineProperty(accObj, "mid", { value: 22, writable: true, enumerable: true, configurable: true });

        // 4. Error object (non-Plain, no own accessors)
        const err = new Error("boom");
        err.code = "E_TEST";

        JSON.stringify({
            metaKeys: Object.keys(metaObj),
            metaNames: Object.getOwnPropertyNames(metaObj),
            mixedKeys: Object.keys(mixed),
            mixedOwn: Reflect.ownKeys(mixed).map(k => typeof k === "symbol" ? k.description : k),
            accKeys: Object.keys(accObj),
            accVal: accObj.mid,
            errKeys: Object.keys(err),
        });
        "#,
    );
    assert_eq!(
        res,
        r#"{"metaKeys":["alpha","beta"],"metaNames":["hidden","alpha","beta"],"mixedKeys":["0","2","10","b","a"],"mixedOwn":["0","2","10","b","a","s1","s2"],"accKeys":["first","mid","last"],"accVal":22,"errKeys":["code"]}"#
    );
}

#[test]
fn esm_eval_module_source_inline_materializes() {
    let mut vm = Vm::new();
    let ns_oid = eval_module_source(
        &mut vm,
        "inline_test.mjs",
        r#"
        var x = 21;
        function doubleX() { return x * 2; }
        export const answer = doubleX();
        "#,
    )
    .expect("eval_module_source");
    let a = vm.intern_atom("answer");
    assert_eq!(vm.heap.get_own_prop(ns_oid, a).unwrap().as_int(), Some(42));
    assert_eq!(count_getter_env_objects_with_accessors(&vm), 0);
}

#[test]
fn esm_unobservable_tdz_elision_keeps_all_observable_tdz_and_const_errors() {
    // 1. Self-referential initializer `const x = x + 1;` MUST still throw ReferenceError
    let mut vm1 = Vm::new();
    let err1 = eval_module_source(&mut vm1, "tdz_self.mjs", "const x = x + 1;")
        .expect_err("self-ref TDZ must throw");
    assert!(err1.to_string().contains("ReferenceError"), "got: {err1}");

    // 2. Hoisted function reading later `const` before init MUST still throw ReferenceError
    let mut vm2 = Vm::new();
    let err2 = eval_module_source(
        &mut vm2,
        "tdz_hoist.mjs",
        "f(); const late = 10; function f() { return late; }",
    )
    .expect_err("hoisted-fn TDZ must throw");
    assert!(err2.to_string().contains("ReferenceError"), "got: {err2}");

    // 3. Reassignment to TDZ-elided `const` AFTER init MUST still throw TypeError
    let mut vm3 = Vm::new();
    let err3 = eval_module_source(&mut vm3, "const_assign.mjs", "const c = 5; c = 6;")
        .expect_err("const reassign must throw");
    assert!(err3.to_string().contains("TypeError"), "got: {err3}");

    // 4. `class C extends C {}` MUST still throw ReferenceError
    let mut vm4 = Vm::new();
    let err4 = eval_module_source(&mut vm4, "class_self.mjs", "class C extends C {}")
        .expect_err("self-extending class TDZ must throw");
    assert!(err4.to_string().contains("ReferenceError"), "got: {err4}");
}

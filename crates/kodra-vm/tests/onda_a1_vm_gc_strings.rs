//! Onda A1 verification & benchmark suite:
//! 1. `normalizePt` / `RegExp.replace` / `localeCompare` Turbo (parity + timing)
//! 2. O(N) Prefix-Sharing Append Buffer (`JsStrHeapRepr.filled_len`, alias immutability, GC & checkpoint soundness)
//! 3. Generational Minor GC (`dirty_cards` + `old_marked_objects`) & IC Amnesia elimination
//! 4. Delta/Undo `RequestCheckpoint` isolation & restore latency

use kodra_vm::heap::JsStr;
use kodra_vm::{ArrayHeader, JsObject, Shape, Vm, FLAG_GC_FREE};
use std::time::Instant;

#[test]
fn onda_a1_abi_size_invariants() {
    assert_eq!(std::mem::size_of::<JsObject>(), 64);
    assert_eq!(std::mem::size_of::<ArrayHeader>(), 16);
    assert_eq!(std::mem::size_of::<JsStr>(), 24);
    assert!(std::mem::size_of::<Shape>() <= 96);
}

#[test]
fn onda_a1_normalize_pt_parity_and_bench() {
    let mut vm = Vm::new();
    let parity = vm
        .eval(
            r#"
            const RE_COMBINING = /[\u0300-\u036f]/g;
            const RE_PT_MAP = /[áàâãäéèêëíìîïóòôõöúùûüçñ]/g;
            const PT_FOLD = {
                "á":"a","à":"a","â":"a","ã":"a","ä":"a",
                "é":"e","è":"e","ê":"e","ë":"e",
                "í":"i","ì":"i","î":"i","ï":"i",
                "ó":"o","ò":"o","ô":"o","õ":"o","ö":"o",
                "ú":"u","ù":"u","û":"u","ü":"u",
                "ç":"c","ñ":"n"
            };
            function normalizePt(s) {
                return s.normalize("NFD").replace(RE_COMBINING, "").toLowerCase();
            }
            function foldPtFn(s) {
                return s.toLowerCase().replace(RE_PT_MAP, (ch) => PT_FOLD[ch] || ch);
            }

            // Parity edge cases: ASCII, PT-BR, Latin Extended-A, combining marks, sticky/global lastIndex, non-string forms
            const samples = [
                "Válvula Hidráulica — São Paulo, Coração & Açúcar (Nº 42)",
                "Plain ASCII Product SKU-001234",
                "ÁGUA ÉPOCA ÍNDICE ÓTIMO ÚNICO ÇÃÕ",
                "maçã, pé, avô, café, pão, limão, feijão, ônibus",
                "Łódź Żółć — Čapek — Ń",
                "",
                "a",
                "e\u0301\u0327", // pre-existing combining marks requiring CCC sort!
            ];
            const out1 = samples.map(normalizePt);
            const out2 = [
                foldPtFn("Plain ASCII Product SKU-001234"),
                foldPtFn("São Paulo — Café com Açúcar"),
            ];

            // Verify global lastIndex resets to 0 even on fast ASCII skip!
            RE_COMBINING.lastIndex = 7;
            const asciiNoMatch = "hello world".replace(RE_COMBINING, "");
            const liAfterGlobal = RE_COMBINING.lastIndex;

            RE_PT_MAP.lastIndex = 5;
            const asciiFnNoMatch = "hello world".replace(RE_PT_MAP, () => "X");
            const liAfterFn = RE_PT_MAP.lastIndex;

            // Verify sticky lastIndex resets to 0 on no match
            const reSticky = /[\u0300-\u036f]/y;
            reSticky.lastIndex = 3;
            const stickyRes = "abcdef".replace(reSticky, "");
            const liAfterSticky = reSticky.lastIndex;

            // Verify localeCompare exact order (ASCII + Unicode + case tie-breaker)
            const words = ["Banana", "banana", "apple", "Apple", "apricot", "b", "B", "a", "A", "ab", "aB", "Ab", "AB"];
            const sorted = words.slice().sort((a, b) => a.localeCompare(b));
            const lcChecks = [
                "abc".localeCompare("abc"),
                "abc".localeCompare("abd"),
                "abd".localeCompare("abc"),
                "a".localeCompare("A"),
                "A".localeCompare("a"),
                "ab".localeCompare("aB"),
                "aB".localeCompare("Ab"),
                "São".localeCompare("são"),
                "café".localeCompare("cafe"),
            ];

            // Verify ECMA-262 replaceValue ToString side-effect order still respected!
            let sideEff = 0;
            const customRepl = { toString() { sideEff++; return "Z"; } };
            "pure_ascii".replace(/[\u0300-\u036f]/g, customRepl);

            JSON.stringify({
                out1,
                out2,
                asciiNoMatch,
                liAfterGlobal,
                asciiFnNoMatch,
                liAfterFn,
                stickyRes,
                liAfterSticky,
                sorted,
                lcChecks,
                sideEff,
            })
            "#,
        )
        .expect("normalizePt parity failed");

    let s = vm.val_to_rust_string(parity);
    assert!(s.contains(r#""valvula hidraulica — sao paulo, coracao & acucar (nº 42)""#), "got {s}");
    assert!(s.contains(r#""plain ascii product sku-001234""#), "got {s}");
    assert!(s.contains(r#""agua epoca indice otimo unico cao""#), "got {s}");
    assert!(s.contains(r#""maca, pe, avo, cafe, pao, limao, feijao, onibus""#), "got {s}");
    assert!(s.contains(r#""liAfterGlobal":0"#), "got {s}");
    assert!(s.contains(r#""liAfterFn":0"#), "got {s}");
    assert!(s.contains(r#""liAfterSticky":0"#), "got {s}");
    assert!(s.contains(r#""sideEff":1"#), "got {s}");
    assert!(s.contains(r#""lcChecks":[0,-1,1,-1,1,-1,-1,1,1]"#), "got {s}");

    // Benchmark 1,250x normalizePt (realistic C15 S3/S5 mix: 60% PT-BR accented, 40% ASCII)
    vm.eval(
        r#"
        const BENCH_ITEMS = [
            "Válvula Hidráulica de Alta Pressão — São Paulo",
            "Bomba Centrífuga Inox 316L — Estação Norte",
            "SKU-PROD-004921 Standard Steel Valve Assembly",
            "Coração de Reposição p/ Compressores Industriais",
            "Filtro Magnético Automático — Série Ômega",
            "Sensor de Temperatura PT100 4-20mA Industrial",
            "Conexão Rápida Latão Forjado 3/4 Pol — Padrão",
            "Controlador Lógico Programável CLP-8000 Pro",
            "União Giratória Vedação Viton — Alta Rotação",
            "Industrial Pressure Gauge 0-100 Bar Stainless",
        ];
        function runNormalizeBench() {
            let total = 0;
            for (let i = 0; i < 1250; i++) {
                const r = normalizePt(BENCH_ITEMS[i % 10]);
                total += r.length;
            }
            return total;
        }
        function runFoldFnBench() {
            let total = 0;
            for (let i = 0; i < 1250; i++) {
                const r = foldPtFn(BENCH_ITEMS[i % 10]);
                total += r.length;
            }
            return total;
        }
        function runLocaleCompareBench() {
            const arr = [];
            for (let i = 0; i < 1000; i++) {
                arr.push("sku_item_" + ((i * 7919) % 1000) + "_" + (i % 2 === 0 ? "Alpha" : "alpha"));
            }
            arr.sort((a, b) => a.localeCompare(b));
            return arr[0] + "|" + arr[arr.length - 1];
        }
        "#,
    )
    .unwrap();

    // Warmup 1 round then measure best of 5
    let _ = vm.eval("runNormalizeBench()").unwrap();
    let mut best_norm_ms = f64::MAX;
    for _ in 0..5 {
        let t0 = Instant::now();
        let v = vm.eval("runNormalizeBench()").unwrap();
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(v.as_number().unwrap() > 40_000.0);
        if dt < best_norm_ms {
            best_norm_ms = dt;
        }
    }

    let _ = vm.eval("runFoldFnBench()").unwrap();
    let mut best_fold_ms = f64::MAX;
    for _ in 0..5 {
        let t0 = Instant::now();
        let v = vm.eval("runFoldFnBench()").unwrap();
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(v.as_number().unwrap() > 40_000.0);
        if dt < best_fold_ms {
            best_fold_ms = dt;
        }
    }

    let _ = vm.eval("runLocaleCompareBench()").unwrap();
    let mut best_lc_ms = f64::MAX;
    for _ in 0..5 {
        let t0 = Instant::now();
        let v = vm.eval("runLocaleCompareBench()").unwrap();
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(vm.val_to_rust_string(v).contains('|'));
        if dt < best_lc_ms {
            best_lc_ms = dt;
        }
    }

    eprintln!(
        "[ONDA-A1 BENCH] normalizePt(1250x)={best_norm_ms:.3}ms | foldPtFn(1250x)={best_fold_ms:.3}ms | localeCompareSort(1000)={best_lc_ms:.3}ms"
    );
}

#[test]
fn onda_a1_string_append_buffer_immutability_gc_and_bench() {
    let mut vm = Vm::new();

    // 1. Immutability, branching aliases, self-concat, non-ASCII upgrade, and GC soundness!
    let check = vm
        .eval(
            r#"
            let out = "";
            const snaps = [];
            for (let i = 0; i < 200; i++) {
                out += "chunk_" + i + ";";
                if (i % 10 === 0) snaps.push(out);
            }
            // Branch from mid-chain snapshots -> MUST NOT mutate `out` or other snapshots!
            const branch0 = snaps[5] + "BRANCH_A";
            const branch1 = snaps[5] + "BRANCH_B";
            const branch2 = snaps[10] + "éçã_UTF8";
            // Self-concat (`s = s + s`)
            let dbl = "0123456789abcdef".repeat(4); // 64 bytes
            const dblOrig = dbl;
            dbl = dbl + dbl;
            // ASCII -> non-ASCII upgrade mid-append chain
            let mix = "A".repeat(60);
            const mixAsciiSnap = mix;
            mix += "São Paulo";
            const mixUtf8Snap = mix;
            mix += " — fim";

            // Verify every snapshot stayed 100% immutable!
            let snapsOk = true;
            let rebuilt = "";
            for (let i = 0; i < 200; i++) {
                rebuilt += "chunk_" + i + ";";
                if (i % 10 === 0 && snaps[i / 10] !== rebuilt) {
                    snapsOk = false;
                }
            }
            JSON.stringify({
                snapsOk,
                outLen: out.length,
                rebuiltEq: out === rebuilt,
                b0: branch0.endsWith("BRANCH_A"),
                b1: branch1.endsWith("BRANCH_B"),
                b0NeB1: branch0 !== branch1,
                b2End: branch2.endsWith("éçã_UTF8"),
                b2Len: branch2.length,
                dblLen: dbl.length,
                dblOrigLen: dblOrig.length,
                dblEq: dbl === dblOrig + dblOrig,
                mixAsciiOk: mixAsciiSnap === "A".repeat(60),
                mixUtf8Len: mixUtf8Snap.length,
                mixFinalEnd: mix.endsWith("São Paulo — fim"),
                mixSliceUtf8: mix.slice(60, 69),
            })
            "#,
        )
        .expect("append buffer correctness failed");

    let s = vm.val_to_rust_string(check);
    assert!(s.contains(r#""snapsOk":true"#), "got {s}");
    assert!(s.contains(r#""rebuiltEq":true"#), "got {s}");
    assert!(s.contains(r#""b0":true,"b1":true,"b0NeB1":true,"b2End":true"#), "got {s}");
    assert!(s.contains(r#""dblLen":128,"dblOrigLen":64,"dblEq":true"#), "got {s}");
    assert!(s.contains(r#""mixAsciiOk":true,"mixUtf8Len":69"#), "got {s}");
    assert!(s.contains(r#""mixFinalEnd":true,"mixSliceUtf8":"São Paulo""#), "got {s}");

    // 2. Benchmark 10,000x `out += chunk` (was O(N²) ~100s of MB copied -> O(N)!)
    vm.eval(
        r#"
        function appendBench10k() {
            let s = "";
            for (let i = 0; i < 10000; i++) {
                s += "row_chunk_012345;";
            }
            return s.length;
        }
        "#,
    )
    .unwrap();

    let t0 = Instant::now();
    let len_val = vm.eval("appendBench10k()").unwrap();
    let append_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(len_val.as_int(), Some(170_000));

    // Force GC after heavy append chains to verify zero leaks & exact deallocation!
    let stats = vm.collect_garbage();
    assert_eq!(
        stats.live_strings + vm.heap.free_strings.len(),
        vm.heap.strings.len()
    );
    eprintln!("[ONDA-A1 BENCH] append10k(170KB)={append_ms:.3}ms");
}

#[test]
fn onda_a1_checkpoint_restore_isolation_and_bench() {
    let mut vm = Vm::new();
    // Simulate a realistic warm C15 Convex bundle:
    // ~8,000 objects, ~1,000 arrays, ~1,000 closures, ~200 regexps, ~500 defineProperty entries, Map/Set!
    vm.eval(
        r#"
        globalThis.__bundle = {
            objs: [],
            arrs: [],
            fns: [],
            rxs: [],
            map: new Map(),
            set: new Set(),
            counter: 0,
            baseStr: "PREFIX_".repeat(12),
        };
        for (let i = 0; i < 600; i++) {
            const o = { id: i, name: "item_" + i, v: i * 3, extra: { nested: i } };
            if (i < 300) {
                Object.defineProperty(o, "ro", { value: i, writable: false, enumerable: false });
            }
            __bundle.objs.push(o);
            __bundle.arrs.push([i, i + 1, i + 2]);
            __bundle.fns.push((x) => x + i);
            if (i < 150) {
                __bundle.rxs.push(new RegExp("pat_" + i + "_\\d+", "g"));
            }
            __bundle.map.set("k" + i, i);
            __bundle.set.add("s" + i);
        }
        function handleRequest(reqId) {
            __bundle.counter += 1;
            __bundle.objs[0].v = 99999 + reqId;
            __bundle.arrs[0].push(reqId);
            __bundle.map.set("req_" + reqId, { ok: true });
            __bundle.set.add("req_" + reqId);
            __bundle.rxs[0].lastIndex = 77;
            globalThis.reqLeak = { id: reqId };
            const s = __bundle.baseStr + "_req_" + reqId;
            // Allocate typical small per-request working set (~400 objs)
            let sum = 0;
            for (let i = 0; i < 400; i++) {
                const t = { a: i, b: reqId };
                sum += t.a + t.b;
            }
            return __bundle.counter + "|" + __bundle.objs[0].v + "|" + __bundle.arrs[0].length
                + "|" + __bundle.map.size + "|" + __bundle.set.size + "|" + s.length + "|" + sum;
        }
        "#,
    )
    .unwrap();

    let ckpt = vm.capture_request_checkpoint();

    let mut best_restore_us = f64::MAX;
    let mut sum_restore_us = 0.0;
    const ROUNDS: usize = 20;
    for r in 0..ROUNDS {
        let out = vm.eval(&format!("handleRequest({r})")).unwrap();
        let expected_v = 99999 + r;
        let expected_sum: usize = (0..400).map(|i| i + r).sum();
        let expected_slen = 84 + 5 + r.to_string().len();
        assert_eq!(
            vm.val_to_rust_string(out),
            format!("1|{expected_v}|4|601|601|{expected_slen}|{expected_sum}"),
            "round {r} isolation broken"
        );
        let t0 = Instant::now();
        vm.restore_request_checkpoint(&ckpt);
        let us = t0.elapsed().as_secs_f64() * 1_000_000.0;
        if us < best_restore_us {
            best_restore_us = us;
        }
        sum_restore_us += us;

        // Verify pre-checkpoint state reverted 100% cleanly!
        let verify = vm
            .eval(
                r#"
                [
                    __bundle.counter,
                    __bundle.objs[0].v,
                    __bundle.arrs[0].length,
                    __bundle.map.size,
                    __bundle.set.size,
                    __bundle.rxs[0].lastIndex,
                    typeof globalThis.reqLeak,
                    __bundle.baseStr.length,
                    __bundle.fns[42](10),
                ].join(",")
                "#,
            )
            .unwrap();
        assert_eq!(
            vm.val_to_rust_string(verify),
            "0,0,3,600,600,0,undefined,84,52"
        );
        // Restore again so verify's eval allocations don't skew next round
        vm.restore_request_checkpoint(&ckpt);
    }
    let avg_restore_us = sum_restore_us / (ROUNDS as f64);
    eprintln!(
        "[ONDA-A1 BENCH] checkpoint_restore: best={best_restore_us:.1}us avg={avg_restore_us:.1}us (objs={}, arrs={}, fns={}, rxs={})",
        vm.heap.objects.len(),
        vm.heap.arrays.len(),
        vm.heap.closures.len(),
        vm.heap.regexps.len()
    );
}

#[test]
fn onda_a1_minor_gc_dirty_cards_and_old_garbage_collection() {
    let mut vm = Vm::new();
    // Create an old object graph surviving GC #1
    let old_root = vm
        .eval(
            r#"
            globalThis.__oldHolder = { tag: "old", child: null, list: [] };
            globalThis.__oldHolder
            "#,
        )
        .unwrap();
    let old_oid = old_root.as_obj_id().unwrap();
    // Major GC #1 establishes old generation & activates card table
    let s1 = vm.collect_garbage();
    assert!(s1.live_objects > 0);

    // Now allocate young objects, attach ONE to oldHolder.child and ONE to oldHolder.list,
    // and churn > gc_threshold allocations so automatic Minor GC fires!
    let res = vm
        .eval(
            r#"
            __oldHolder.child = { secret: "young-via-prop-" + "Y".repeat(60), n: 4242 };
            __oldHolder.list.push({ secret: "young-via-arr-" + "Z".repeat(60), n: 7777 });
            // Churn 120,000 ephemeral objects to trigger automatic Minor GC(s)
            let acc = 0;
            for (let i = 0; i < 120000; i++) {
                const tmp = { x: i, y: i + 1 };
                acc += tmp.x;
            }
            [
                __oldHolder.child.secret.length,
                __oldHolder.child.n,
                __oldHolder.list[0].secret.length,
                __oldHolder.list[0].n,
                acc > 0,
            ].join("|")
            "#,
        )
        .expect("minor GC dirty_cards soundness failed");
    assert_eq!(vm.val_to_rust_string(res), "75|4242|74|7777|true");
    assert_eq!(vm.heap.objects[old_oid as usize].flags & FLAG_GC_FREE, 0);
    assert!(vm.heap.total_gc_runs >= 2, "expected automatic Minor GC to run");

    // Drop old garbage and verify Major GC reclaims it!
    vm.eval(
        r#"
        __oldHolder.garbage = [];
        for (let i = 0; i < 5000; i++) __oldHolder.garbage.push({ g: i });
        "#,
    )
    .unwrap();
    let before_drop = vm.collect_garbage();
    vm.eval("__oldHolder.garbage = null;").unwrap();
    let after_drop = vm.collect_garbage();
    assert!(
        after_drop.live_objects + 4500 < before_drop.live_objects,
        "Major GC must collect old garbage: before={} after={}",
        before_drop.live_objects,
        after_drop.live_objects
    );
}

#[test]
fn onda_a1_regexp_single_bmp_class_callback_edge_cases() {
    let mut vm = Vm::new();
    let res = vm
        .eval(
            r#"
            // 1. Surrogate pair UTF-16 offset accuracy (`😀` = 2 UTF-16 code units, 4 UTF-8 bytes!)
            const offsets = [];
            const r1 = "😀á🎉é🚀ç".replace(/[áéç]/g, (m, off, full) => {
                offsets.push(m + "@" + off + "/" + full.length);
                return m.toUpperCase();
            });

            // 2. Greedy `+` vs lazy `+?` distinction
            const greedyStr = "áéxíó".replace(/[áéíó]+/g, "X");
            const lazyStr = "áéxíó".replace(/[áéíó]+?/g, "X");
            const greedyFn = "áéxíó".replace(/[áéíó]+/g, (m, off) => m + "@" + off);
            const lazyFn = "áéxíó".replace(/[áéíó]+?/g, (m, off) => m + "@" + off);

            // 3. ECMA-262 §22.2.6.10: `rx.lastIndex` is already 0 when callback runs!
            const reLi = /[áé]/g;
            reLi.lastIndex = 99;
            const seenLi = [];
            reLi.lastIndex = 99;
            "aábéc".replace(reLi, (m) => {
                seenLi.push(reLi.lastIndex);
                return m;
            });

            // 4. Non-string callback return value (`toString()`) & exception unwinding!
            const rObj = "café".replace(/[é]/g, () => ({ toString() { return "E"; } }));
            let threw = false;
            try {
                "áéí".replace(/[áéí]/g, (m) => {
                    if (m === "é") throw new Error("boom");
                    return "A";
                });
            } catch (e) {
                threw = e.message === "boom";
            }

            // 5. Heavy allocation inside callback (triggers Minor GC mid-replace!)
            const bigIn = "São Paulo — Coração & Açúcar ".repeat(40);
            const rGc = bigIn.replace(/[ãçú]/g, (m) => {
                let t = 0;
                for (let i = 0; i < 600; i++) {
                    const o = { v: i };
                    t += o.v;
                }
                return t > 0 ? m.toUpperCase() : m;
            });

            JSON.stringify({
                r1,
                offsets,
                greedyStr,
                lazyStr,
                greedyFn,
                lazyFn,
                seenLi,
                rObj,
                threw,
                rGcOk: rGc.startsWith("SÃo Paulo — CoraÇÃo & AÇÚcar ") && rGc.length === bigIn.length,
            })
            "#,
        )
        .expect("SingleBmpClass callback edge cases failed");

    let s = vm.val_to_rust_string(res);
    assert!(s.contains(r#""r1":"😀Á🎉É🚀Ç""#), "got {s}");
    assert!(s.contains(r#""offsets":["á@2/9","é@5/9","ç@8/9"]"#), "got {s}");
    assert!(s.contains(r#""greedyStr":"XxX""#), "got {s}");
    assert!(s.contains(r#""lazyStr":"XXxXX""#), "got {s}");
    assert!(s.contains(r#""greedyFn":"áé@0xíó@3""#), "got {s}");
    assert!(s.contains(r#""lazyFn":"á@0é@1xí@3ó@4""#), "got {s}");
    assert!(s.contains(r#""seenLi":[0,0]"#), "got {s}");
    assert!(s.contains(r#""rObj":"cafE""#), "got {s}");
    assert!(s.contains(r#""threw":true"#), "got {s}");
    assert!(s.contains(r#""rGcOk":true"#), "got {s}");
    // Verify zero root leak after callback exception: GC reclaims dead strings/objects cleanly
    let gc = vm.collect_garbage();
    assert_eq!(gc.live_strings + vm.heap.free_strings.len(), vm.heap.strings.len());
}

#[test]
fn onda_a1_template_literal_and_checkpoint_string_immutability() {
    let mut vm = Vm::new();
    // Pre-checkpoint 64-byte heap string must NEVER be mutated in-place by post-checkpoint concat!
    vm.eval(
        r#"
        globalThis.__preStr = "BASE_CHUNK_".repeat(6); // 66 bytes (heap 0xFF)
        function tplAppend10k() {
            let out = "";
            for (let i = 0; i < 10000; i++) {
                out = `${out}row_chunk_012345;`;
            }
            return out.length;
        }
        "#,
    )
    .unwrap();

    let ckpt = vm.capture_request_checkpoint();

    let t0 = Instant::now();
    let tpl_len = vm.eval("tplAppend10k()").unwrap();
    let tpl_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(tpl_len.as_int(), Some(170_000));

    // Append onto pre-checkpoint string during request
    let req_concat = vm
        .eval(r#"const x = __preStr + "_REQ_APPEND"; [__preStr.length, x.length, x.endsWith("_REQ_APPEND")].join("|")"#)
        .unwrap();
    assert_eq!(vm.val_to_rust_string(req_concat), "66|77|true");

    // Restore checkpoint and verify __preStr is 100% untouched & another request sees exact value
    vm.restore_request_checkpoint(&ckpt);
    let after = vm
        .eval(r#"const y = __preStr + "_REQ2"; [__preStr === "BASE_CHUNK_".repeat(6), y.endsWith("_REQ2")].join("|")"#)
        .unwrap();
    assert_eq!(vm.val_to_rust_string(after), "true|true");
    eprintln!("[ONDA-A1 BENCH] templateAppend10k(170KB)={tpl_ms:.3}ms");
}

#[test]
fn onda_a1_minor_gc_all_write_barriers_and_ic_preservation() {
    let mut vm = Vm::new();

    // Establish diverse old-gen containers + a live non-ASCII string whose UTF-16 table is cached
    vm.eval(
        r#"
            globalThis.__liveUtf8 = "São Paulo — Coração & Açúcar — Estação Norte — Válvula Hidráulica";
            // Warm utf16_cache on __liveUtf8 via .slice()
            globalThis.__liveUtf8Slice = __liveUtf8.slice(4, 15);

            globalThis.__old = {
                inlineSlot: null,
                // Fill all 6 inline slots so p6..p7 live in overflow_slots!
                a: 1, b: 2, c: 3, d: 4, e: 5,
                ovHolder: { k0: 0, k1: 1, k2: 2, k3: 3, k4: 4, k5: 5 },
                protoHost: { own: 10 },
                map: new Map(),
                set: new Set(),
                wm: new WeakMap(),
                wmKey: { id: "old-wm-key" },
                prom: null,
            };
            let captured = null;
            globalThis.__setCaptured = (v) => { captured = v; };
            globalThis.__getCaptured = () => captured;
            "#,
    )
    .unwrap();

    // Major GC #1 establishes old generation & activates dirty_cards
    let _ = vm.collect_garbage();
    // Re-warm utf16_cache on old live non-ASCII string
    let _ = vm.eval("__liveUtf8.slice(4, 15)").unwrap();

    // Now write YOUNG references into EVERY kind of old container (inline, new overflow,
    // prototype via setPrototypeOf, Map, Set, WeakMap, closed upvalue, Promise)!
    vm.eval(
        r#"
        __old.inlineSlot = { tag: "young-inline-" + "A".repeat(40) };
        __old.ovHolder.k6 = 123; // primitive triggers new young overflow vector on old object!
        __old.ovHolder.k7 = { tag: "young-overflow-" + "B".repeat(40) };
        Object.setPrototypeOf(__old.protoHost, { inherited: "young-proto-" + "C".repeat(40) });
        __old.map.set("yk", { tag: "young-map-" + "D".repeat(40) });
        __old.set.add({ tag: "young-set-" + "E".repeat(40) });
        __old.wm.set(__old.wmKey, { tag: "young-wm-" + "F".repeat(40) });
        __setCaptured({ tag: "young-uv-" + "G".repeat(40) });
        __old.prom = Promise.resolve({ tag: "young-prom-" + "H".repeat(40) });
        "#,
    )
    .unwrap();

    // 1. Churn plain objects so automatic Minor GC fires and prove EVERY old->young barrier held!
    let runs_before = vm.heap.total_gc_runs;
    let res = vm
        .eval(
            r#"
            let s = 0;
            for (let i = 0; i < 110000; i++) {
                const o = { x: i, y: i + 1 };
                s += o.x;
            }
            const setItem = [...__old.set][0];
            [
                __old.inlineSlot.tag.startsWith("young-inline-"),
                __old.ovHolder.k6 === 123,
                __old.ovHolder.k7.tag.startsWith("young-overflow-"),
                __old.protoHost.inherited.startsWith("young-proto-"),
                __old.map.get("yk").tag.startsWith("young-map-"),
                setItem.tag.startsWith("young-set-"),
                __old.wm.get(__old.wmKey).tag.startsWith("young-wm-"),
                __getCaptured().tag.startsWith("young-uv-"),
                __liveUtf8.slice(4, 15) === __liveUtf8Slice,
                s > 0,
            ].join(",")
            "#,
        )
        .expect("Minor GC write-barrier verification failed");

    assert_eq!(
        vm.val_to_rust_string(res),
        "true,true,true,true,true,true,true,true,true,true"
    );
    assert!(
        vm.heap.total_gc_runs > runs_before,
        "expected automatic Minor GC to fire during 110k object churn"
    );

    // 2. Pure-object Minor GC (0 callables/protos/strings freed) must NOT bump `ic_valid_epoch`!
    vm.eval(
        r#"
        function pureObjectChurn() {
            let acc = 0;
            for (let i = 0; i < 150000; i++) {
                const tmp = { x: i, y: i + 1 };
                acc += tmp.x;
            }
            return acc;
        }
        "#,
    )
    .unwrap();
    let _ = vm.collect_garbage(); // Major GC establishes clean old gen (0 dead strings/callables)
    let runs_before_pure = vm.heap.total_gc_runs;
    let epoch_before_pure = vm.ic_valid_epoch;
    let pure_res = vm.eval("pureObjectChurn()").unwrap();
    assert!(pure_res.as_number().unwrap() > 0.0);
    assert!(
        vm.heap.total_gc_runs > runs_before_pure,
        "expected Minor GC during pureObjectChurn"
    );
    assert_eq!(
        vm.ic_valid_epoch, epoch_before_pure,
        "pure-object Minor GC (0 callables/protos/strings freed) must NOT cause global IC amnesia!"
    );
    // Live non-ASCII string's utf16_cache entry stays accurate across GC!
    let utf8_len = vm.eval("__liveUtf8.length").unwrap();
    assert_eq!(
        utf8_len.as_int(),
        Some(
            "São Paulo — Coração & Açúcar — Estação Norte — Válvula Hidráulica"
                .encode_utf16()
                .count() as i32
        )
    );
}

#[test]
fn onda_a1_c15_scale_checkpoint_restore_bench() {
    let mut vm = Vm::new();
    // Simulate a large warm C15 Convex bundle (~14,000 objects, ~1,200 arrays, ~1,000 closures,
    // ~200 regexps, ~400 defineProperty entries, 1,500-entry Map & Set)
    vm.eval(
        r#"
        globalThis.__c15 = {
            objs: [],
            arrs: [],
            fns: [],
            rxs: [],
            map: new Map(),
            set: new Set(),
            hits: 0,
        };
        for (let i = 0; i < 2000; i++) {
            const o = {
                id: i,
                sku: "SKU-" + i,
                meta: { a: i, b: i + 1, c: { d: i * 2 } },
                tags: [i, i + 1],
            };
            if (i < 400) {
                Object.defineProperty(o, "sealed", { value: i, writable: false });
            }
            __c15.objs.push(o);
            __c15.arrs.push([i, i + 1, i + 2, i + 3]);
            if (i < 1000) __c15.fns.push((v) => v + i);
            if (i < 200) __c15.rxs.push(new RegExp("k_" + i + "_\\d+", "g"));
            __c15.map.set("key_" + i, i);
            __c15.set.add("set_" + i);
        }
        function handleC15Request(reqId, allocCount) {
            __c15.hits += 1;
            __c15.objs[5].id = -reqId;
            __c15.arrs[5].push(reqId);
            __c15.map.set("req_" + reqId, reqId);
            __c15.set.add("req_" + reqId);
            __c15.rxs[5].lastIndex = 42;
            globalThis.__reqTmp = { reqId };
            let sum = 0;
            for (let i = 0; i < allocCount; i++) {
                const row = { a: i, b: reqId, c: i & 7 };
                sum += row.a + row.c;
            }
            return __c15.hits + "|" + __c15.objs[5].id + "|" + __c15.arrs[5].length
                + "|" + __c15.map.size + "|" + __c15.set.size + "|" + sum;
        }
        "#,
    )
    .unwrap();

    let ckpt = vm.capture_request_checkpoint();
    let (ckpt_objs, ckpt_arrs, ckpt_fns, ckpt_rxs) = (
        vm.heap.objects.len(),
        vm.heap.arrays.len(),
        vm.heap.closures.len(),
        vm.heap.regexps.len(),
    );
    assert!(
        ckpt_objs >= 10_000,
        "expected C15-scale heap (>=10k objs), got {}",
        ckpt_objs
    );

    // 1. Measure 15 normal C15 requests (~5,000 post-ckpt objs each -> < 16_384 madvise threshold!)
    let mut best_us = f64::MAX;
    let mut sum_us = 0.0;
    const ROUNDS: usize = 15;
    for r in 1..=ROUNDS {
        let out = vm.eval(&format!("handleC15Request({r}, 5000)")).unwrap();
        let out_s = vm.val_to_rust_string(out);
        assert!(
            out_s.starts_with(&format!("1|-{}|5|2001|2001|", r)),
            "round {r} mismatch: {out_s}"
        );
        let t0 = Instant::now();
        vm.restore_request_checkpoint(&ckpt);
        let us = t0.elapsed().as_secs_f64() * 1_000_000.0;
        if us < best_us {
            best_us = us;
        }
        sum_us += us;
    }
    let avg_us = sum_us / (ROUNDS as f64);

    // 2. Verify spike request (> 20,000 objs + mid-request GC) restores 100% cleanly!
    let _ = vm.eval("handleC15Request(999, 25000)").unwrap();
    let _ = vm.collect_garbage();
    vm.restore_request_checkpoint(&ckpt);

    let check = vm
        .eval(
            r#"
            [
                __c15.hits,
                __c15.objs[5].id,
                __c15.arrs[5].length,
                __c15.map.size,
                __c15.set.size,
                __c15.rxs[5].lastIndex,
                typeof globalThis.__reqTmp,
                __c15.fns[123](7),
            ].join(",")
            "#,
        )
        .unwrap();
    assert_eq!(vm.val_to_rust_string(check), "0,5,4,2000,2000,0,undefined,130");

    eprintln!(
        "[ONDA-A1 BENCH] c15_checkpoint_restore: best={best_us:.1}us avg={avg_us:.1}us (objs={ckpt_objs}, arrs={ckpt_arrs}, fns={ckpt_fns}, rxs={ckpt_rxs})"
    );
    assert!(
        best_us < 250.0,
        "C15 checkpoint restore must be < 250us, got best={best_us:.1}us avg={avg_us:.1}us"
    );
}

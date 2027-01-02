//! FRENTE 1 — Heavy Torture Suite for Resumable Async Functions, Sync/Async Generators,
//! Lexical Closures, `saved_upvalues`, `CloseUpvalues`, Register Reuse, Concurrency,
//! Exceptions, GC, Classes, and Sandbox Limits (110 heavy parity tests).
//!
//! Every parity test validates exact output identity between:
//!   1. Reference Interpreter (`jit_enabled = false`)
//!   2. Native Baseline + Resumable Gen JIT (`jit_threshold = 1`, `missing_stub_enabled = true`)
//! plus concrete assertions on the resulting values and zero `jit_depth` leakage.

use kodra_baseline::BaselineJit;
use kodra_vm::{
    GenJitFn, JitBackend, JitCompileOutcome, JitFn, SandboxConfig, TerminationReason, Value, Vm,
};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

struct AsyncBaselineBackend {
    baseline: BaselineJit,
    compiled_normal: Arc<AtomicUsize>,
    compiled_async_gen: Arc<AtomicUsize>,
}

impl AsyncBaselineBackend {
    fn new(compiled_normal: Arc<AtomicUsize>, compiled_async_gen: Arc<AtomicUsize>) -> Self {
        Self {
            baseline: BaselineJit::new(),
            compiled_normal,
            compiled_async_gen,
        }
    }
}

impl JitBackend for AsyncBaselineBackend {
    fn compile_chunk(&mut self, vm: &Vm, chunk_idx: usize) -> Option<JitFn> {
        match self.compile_chunk_baseline(vm, chunk_idx) {
            JitCompileOutcome::Compiled { func, .. } => Some(func),
            _ => None,
        }
    }

    fn supports_baseline(&self) -> bool {
        self.baseline.is_supported()
    }

    fn vm_ic_ptrs(&self) -> kodra_vm::JitBackendVmPtrs {
        kodra_vm::JitBackendVmPtrs {
            baseline_ic_bases_ptr: self.baseline.ic_bases_ptr(),
            ..Default::default()
        }
    }

    fn compile_chunk_baseline(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
        let out = self.baseline.compile_chunk(vm, chunk_idx);
        if matches!(out, JitCompileOutcome::Compiled { .. }) {
            self.compiled_normal.fetch_add(1, Ordering::Relaxed);
        }
        out
    }

    fn compile_chunk_generator(&mut self, vm: &Vm, chunk_idx: usize) -> Option<(GenJitFn, u16)> {
        match self.baseline.compile_generator_chunk(vm, chunk_idx) {
            Ok(code) => {
                self.compiled_async_gen.fetch_add(1, Ordering::Relaxed);
                Some((code.func, code.num_regs))
            }
            Err(_) => None,
        }
    }
}

fn eval_async_parity(src: &str) -> (String, usize) {
    // 1. Reference interpreter
    let mut ivm = Vm::new();
    ivm.jit_enabled = false;
    ivm.eval(src)
        .unwrap_or_else(|e| panic!("interpreter eval failed: {e}"));
    ivm.drain_microtasks();
    let iv = ivm
        .eval("globalThis.__out")
        .expect("interpreter __out lookup");
    let iref = ivm.val_to_rust_string(iv);

    // 2. Native Baseline + Async/Gen Resumable JIT
    let cn = Arc::new(AtomicUsize::new(0));
    let ca = Arc::new(AtomicUsize::new(0));
    let mut jvm = Vm::new();
    jvm.jit_threshold = 1;
    jvm.missing_stub_enabled = true;
    jvm.set_jit_backend(Box::new(AsyncBaselineBackend::new(cn, ca.clone())));
    jvm.eval(src)
        .unwrap_or_else(|e| panic!("jit eval failed: {e}"));
    jvm.drain_microtasks();
    assert_eq!(jvm.jit_depth, 0, "jit_depth leaked after async eval");
    let jv = jvm.eval("globalThis.__out").expect("jit __out lookup");
    let jout = jvm.val_to_rust_string(jv);

    assert_eq!(jout, iref, "JIT/Interpreter parity mismatch!\nSRC:\n{src}");
    assert_ne!(
        jout, "pending",
        "async test never settled (__out remained \"pending\")"
    );
    assert!(
        !jout.starts_with("UNCAUGHT:"),
        "unexpected uncaught async rejection: {jout}"
    );
    (jout, ca.load(Ordering::Relaxed))
}

fn eval_async_parity_gc(src: &str, gc_threshold: usize) -> (String, usize, usize) {
    // 1. Reference interpreter
    let mut ivm = Vm::new();
    ivm.jit_enabled = false;
    ivm.eval(src)
        .unwrap_or_else(|e| panic!("interpreter eval failed: {e}"));
    ivm.drain_microtasks();
    let iv = ivm
        .eval("globalThis.__out")
        .expect("interpreter __out lookup");
    let iref = ivm.val_to_rust_string(iv);

    // 2. Native Baseline + Gen JIT under aggressive GC threshold
    let cn = Arc::new(AtomicUsize::new(0));
    let ca = Arc::new(AtomicUsize::new(0));
    let mut jvm = Vm::new();
    jvm.jit_threshold = 1;
    jvm.missing_stub_enabled = true;
    jvm.gc_threshold = gc_threshold;
    jvm.set_jit_backend(Box::new(AsyncBaselineBackend::new(cn, ca.clone())));
    let gc_before = jvm.heap.total_gc_runs;
    jvm.eval(src)
        .unwrap_or_else(|e| panic!("jit gc eval failed: {e}"));
    jvm.drain_microtasks();
    assert_eq!(jvm.jit_depth, 0, "jit_depth leaked after gc eval");
    let gc_runs = jvm.heap.total_gc_runs.saturating_sub(gc_before);
    let jv = jvm.eval("globalThis.__out").expect("jit __out lookup");
    let jout = jvm.val_to_rust_string(jv);

    assert_eq!(
        jout, iref,
        "JIT(GC)/Interpreter parity mismatch!\nSRC:\n{src}"
    );
    assert_ne!(jout, "pending", "async gc test never settled");
    assert!(
        !jout.starts_with("UNCAUGHT:"),
        "unexpected uncaught async rejection: {jout}"
    );
    (jout, ca.load(Ordering::Relaxed), gc_runs)
}

fn eval_sync_gen_parity(src: &str) -> (String, usize) {
    // 1. Reference interpreter
    let mut ivm = Vm::new();
    ivm.jit_enabled = false;
    let iv = ivm
        .eval(src)
        .unwrap_or_else(|e| panic!("interpreter sync eval failed: {e}"));
    let iref = ivm.val_to_rust_string(iv);

    // 2. Native Baseline + Gen JIT
    let cn = Arc::new(AtomicUsize::new(0));
    let ca = Arc::new(AtomicUsize::new(0));
    let mut jvm = Vm::new();
    jvm.jit_threshold = 1;
    jvm.missing_stub_enabled = true;
    jvm.set_jit_backend(Box::new(AsyncBaselineBackend::new(cn, ca.clone())));
    let jv = jvm
        .eval(src)
        .unwrap_or_else(|e| panic!("jit sync eval failed: {e}"));
    assert_eq!(jvm.jit_depth, 0, "jit_depth leaked after sync eval");
    let jout = jvm.val_to_rust_string(jv);

    assert_eq!(
        jout, iref,
        "JIT/Interpreter sync parity mismatch!\nSRC:\n{src}"
    );
    (jout, ca.load(Ordering::Relaxed))
}

// ============================================================================
// SECTION A (20 tests): Lexical Blocks, `saved_upvalues`, `CloseUpvalues` &
// Register Reuse (`previewOrderDraft` family)
// ============================================================================

#[test]
fn sec_a01_if_elseif_else_five_branch_chain_uninit_let_reuse() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function fiveBranchReuse(branch, assignLater) {
            let saved = null;
            let picked = null;
            if (branch === 0) {
                const a0 = await tick({ tag: "B0", v: 10 });
                saved = () => a0.tag + ":" + a0.v;
                picked = await tick(a0.v + 1);
            } else if (branch === 1) {
                const a1 = await tick({ tag: "B1", v: 20 });
                const f1 = (x) => a1.v + x;
                saved = () => a1.tag + ":" + f1(2);
                picked = await tick(f1(3));
            } else if (branch === 2) {
                const a2 = await tick({ tag: "B2", v: 30 });
                let m2 = a2.v;
                saved = () => a2.tag + ":" + m2;
                m2 += await tick(4);
                picked = m2;
            } else if (branch === 3) {
                const a3 = await tick({ tag: "B3", v: 40 });
                saved = () => a3.tag + ":" + a3.v;
                const aux = await tick([a3.v, 5]);
                picked = aux[0] + aux[1];
            } else {
                const a4 = await tick({ tag: "B4", v: 50 });
                saved = () => a4.tag + ":" + a4.v;
                picked = await tick(a4.v + 6);
            }

            // Sibling block declaring uninitialized `let` reusing the closed branch slot(s).
            {
                let uninitSlot;
                const beforeAwaitType = typeof uninitSlot;
                const probe = await tick(assignLater ? "ASSIGNED_" + branch : undefined);
                const afterAwaitType = typeof uninitSlot;
                if (probe !== undefined) {
                    uninitSlot = probe;
                }
                const snap = uninitSlot;
                uninitSlot = "MUTATED_LOCAL";
                return {
                    branch,
                    picked,
                    beforeAwaitType,
                    afterAwaitType,
                    snap: snap === undefined ? "UNDEF" : snap,
                    finalLocal: uninitSlot,
                    closureAfterReuse: saved(),
                };
            }
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let round = 0; round < 3; round++) {
                for (let b = 0; b < 5; b++) {
                    out.push(await fiveBranchReuse(b, (b + round) % 2 === 1));
                }
            }
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(!out.contains("\"afterAwaitType\":\"object\""), "leaked: {out}");
    assert!(out.contains("\"closureAfterReuse\":\"B0:10\""), "got {out}");
    assert!(out.contains("\"closureAfterReuse\":\"B2:34\""), "got {out}");
    assert!(out.contains("\"closureAfterReuse\":\"B4:50\""), "got {out}");
    assert!(out.contains("\"snap\":\"UNDEF\""), "got {out}");
    assert!(out.contains("\"snap\":\"ASSIGNED_3\""), "got {out}");
}

#[test]
fn sec_a02_if_elseif_chain_initialized_let_const_destructuring_reuse() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function chainDestructReuse(mode, seed) {
            const readers = [];
            if (mode === 0) {
                const p = await tick({ id: "M0", n: seed });
                readers.push(() => p.id + "=" + p.n);
                await tick(0);
            } else if (mode === 1) {
                let p = await tick({ id: "M1", n: seed + 1 });
                let q = seed * 2;
                readers.push(() => p.id + "=" + p.n + "/" + q);
                q += await tick(5);
            } else if (mode === 2) {
                const [u, v] = await tick([seed + 10, seed + 20]);
                readers.push(() => "M2=" + (u + v));
                await tick(1);
            } else if (mode === 3) {
                const { k, m } = await tick({ k: "K" + seed, m: seed + 30 });
                readers.push(() => k + ":" + m);
                await tick(2);
            } else {
                const z = await tick("M4_" + seed);
                readers.push(() => z);
                await tick(3);
            }

            // Sibling 1: initialized let + const
            let s1;
            {
                let x = seed + 100;
                const y = await tick(seed + 200);
                x += y;
                s1 = x;
            }
            // Sibling 2: object destructuring { a, b } across await
            let s2;
            {
                const { a, b } = await tick({ a: "A" + mode, b: seed * 3 });
                const extra = await tick(1);
                s2 = a + ":" + (b + extra);
            }
            // Sibling 3: array destructuring [x, y] across await
            let s3;
            {
                const [x, y] = await tick([mode * 10, seed * 10]);
                await tick(0);
                s3 = x + y;
            }
            return { mode, r: readers.map((f) => f()), s1, s2, s3 };
        }

        globalThis.__out = "pending";
        (async () => {
            const res = [];
            for (let i = 0; i < 10; i++) {
                res.push(await chainDestructReuse(i % 5, i + 1));
            }
            globalThis.__out = JSON.stringify(res);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(out.contains("\"r\":[\"M0=1\"],\"s1\":302,\"s2\":\"A0:4\",\"s3\":10"), "got {out}");
    assert!(out.contains("\"r\":[\"M1=3/9\"],\"s1\":304,\"s2\":\"A1:7\",\"s3\":30"), "got {out}");
    assert!(out.contains("\"r\":[\"M4_10\"],\"s1\":320,\"s2\":\"A4:31\",\"s3\":140"), "got {out}");
}

#[test]
fn sec_a03_yield_dst_multi_register_reuse_1_2_4_8_slots() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function multiWidthReuse(tag) {
            const closures = [];

            // Width 1
            {
                const c0 = await tick("W1_" + tag);
                closures.push(() => c0);
                await tick(0);
            }
            let r1;
            {
                const n0 = await tick("R1_" + tag);
                r1 = n0;
            }

            // Width 2
            {
                const c0 = await tick("W2a_" + tag);
                const c1 = await tick("W2b_" + tag);
                closures.push(() => c0 + "+" + c1);
                await tick(0);
            }
            let r2;
            {
                const n0 = await tick("R2a_" + tag);
                const n1 = await tick("R2b_" + tag);
                r2 = n0 + "+" + n1;
            }

            // Width 4
            {
                const c0 = await tick(tag + 1);
                const c1 = await tick(tag + 2);
                const c2 = await tick(tag + 3);
                const c3 = await tick(tag + 4);
                closures.push(() => [c0, c1, c2, c3].join(","));
                await tick(0);
            }
            let r4;
            {
                const n0 = await tick(tag + 101);
                const n1 = await tick(tag + 102);
                const n2 = await tick(tag + 103);
                const n3 = await tick(tag + 104);
                r4 = [n0, n1, n2, n3].join(",");
            }

            // Width 8
            {
                const c0 = await tick("a" + tag);
                const c1 = await tick("b" + tag);
                const c2 = await tick("c" + tag);
                const c3 = await tick("d" + tag);
                const c4 = await tick("e" + tag);
                const c5 = await tick("f" + tag);
                const c6 = await tick("g" + tag);
                const c7 = await tick("h" + tag);
                closures.push(() => [c0, c1, c2, c3, c4, c5, c6, c7].join("-"));
                await tick(0);
            }
            let r8;
            {
                const n0 = await tick("A" + tag);
                const n1 = await tick("B" + tag);
                const n2 = await tick("C" + tag);
                const n3 = await tick("D" + tag);
                const n4 = await tick("E" + tag);
                const n5 = await tick("F" + tag);
                const n6 = await tick("G" + tag);
                const n7 = await tick("H" + tag);
                r8 = [n0, n1, n2, n3, n4, n5, n6, n7].join("-");
            }

            return {
                closed: closures.map((f) => f()),
                reused: [r1, r2, r4, r8],
            };
        }

        globalThis.__out = "pending";
        (async () => {
            const all = [];
            for (let i = 0; i < 8; i++) {
                all.push(await multiWidthReuse(i));
            }
            globalThis.__out = JSON.stringify(all);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(
        out.contains("\"closed\":[\"W1_7\",\"W2a_7+W2b_7\",\"8,9,10,11\",\"a7-b7-c7-d7-e7-f7-g7-h7\"]"),
        "got {out}"
    );
    assert!(
        out.contains("\"reused\":[\"R1_7\",\"R2a_7+R2b_7\",\"108,109,110,111\",\"A7-B7-C7-D7-E7-F7-G7-H7\"]"),
        "got {out}"
    );
}

#[test]
fn sec_a04_nested_3_level_blocks_outer_open_middle_inner_closed_sibling_reuse() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function nested3Levels(seed) {
            let l1 = seed * 10;
            const getL1 = () => l1;
            let getL2 = null;
            let getL3 = null;
            {
                let l2 = await tick(seed * 100);
                getL2 = () => l1 + ":" + l2;
                {
                    let l3 = await tick("L3_" + seed);
                    getL3 = () => l1 + ":" + l2 + ":" + l3;
                    l1 += await tick(1);
                    l2 += await tick(2);
                    l3 = l3 + "_done";
                }
                // L3 closed; sibling at L2 reuses L3's slot while L1 & L2 stay open
                {
                    let reuseL3;
                    const tBefore = typeof reuseL3;
                    const v = await tick("SIB_L3_" + seed);
                    l1 += 3;
                    l2 += 4;
                    reuseL3 = tBefore + ":" + v;
                    if (reuseL3.indexOf("undefined:") !== 0) throw new Error("BAD_L3:" + reuseL3);
                }
            }
            // L2 & L3 both closed; outer sibling reuses their slots while L1 mutates post-await!
            let sibOut;
            {
                let u1;
                let u2;
                const d = await tick(seed + 5);
                l1 += d;
                sibOut = [typeof u1, typeof u2, d];
                u1 = "overwrite1";
                u2 = "overwrite2";
            }
            l1 += 1000;
            return {
                l1: getL1(),
                l2: getL2(),
                l3: getL3(),
                sibOut,
            };
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let i = 1; i <= 6; i++) {
                out.push(await nested3Levels(i));
            }
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    // For seed=1: l1 = 10 + 1 + 3 + 6 + 1000 = 1020; l2 = 100 + 2 + 4 = 106; l3 = "L3_1_done"
    assert!(
        out.contains("\"l1\":1020,\"l2\":\"1020:106\",\"l3\":\"1020:106:L3_1_done\",\"sibOut\":[\"undefined\",\"undefined\",6]"),
        "got {out}"
    );
    // For seed=6: l1 = 60 + 1 + 3 + 11 + 1000 = 1075; l2 = 600 + 2 + 4 = 606
    assert!(
        out.contains("\"l1\":1075,\"l2\":\"1075:606\",\"l3\":\"1075:606:L3_6_done\""),
        "got {out}"
    );
}

#[test]
fn sec_a05_nested_4_level_blocks_deep_mixed_capture_and_post_await_mutation() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function nested4Levels(seed) {
            let v1 = seed;
            const readers = [() => "v1=" + v1];
            {
                let v2 = await tick(seed + 10);
                readers.push(() => "v2=" + v2 + "/" + v1);
                {
                    let v3 = await tick(seed + 20);
                    readers.push(() => "v3=" + v3 + "/" + v2);
                    {
                        let v4 = await tick(seed + 30);
                        readers.push(() => "v4=" + v4 + "/" + v3);
                        v4 += await tick(1);
                        v1 += 1;
                    }
                    // L4 closed, L3 sibling reuses L4 slot
                    {
                        let r4;
                        const x = await tick("r4_" + seed);
                        if (typeof r4 !== "undefined") throw new Error("LEAK_R4");
                        r4 = x;
                        v3 += 2;
                    }
                }
                // L3 closed, L2 sibling reuses L3/L4 slots
                {
                    let r3a;
                    let r3b = await tick(seed * 2);
                    if (typeof r3a !== "undefined") throw new Error("LEAK_R3A");
                    r3a = r3b + 1;
                    v2 += 3;
                }
            }
            // L2 closed, L1 sibling reuses L2/L3/L4 slots while mutating v1
            let finType;
            {
                let r2a;
                let r2b;
                let r2c;
                await tick(0);
                finType = typeof r2a + "," + typeof r2b + "," + typeof r2c;
                r2a = 111;
                r2b = 222;
                r2c = 333;
                v1 += await tick(10);
            }
            return { finType, vals: readers.map((f) => f()) };
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let i = 1; i <= 5; i++) out.push(await nested4Levels(i));
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    // seed=1: v1=1+1+10=12, v2=11+3=14, v3=21+2=23, v4=31+1=32
    assert!(
        out.contains("\"finType\":\"undefined,undefined,undefined\",\"vals\":[\"v1=12\",\"v2=14/12\",\"v3=23/14\",\"v4=32/23\"]"),
        "got {out}"
    );
}

#[test]
fn sec_a06_pre_mid_post_await_closures_and_multi_mutations() {
    let src = r##"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function multiPhaseClosures(base) {
            let a = base;
            let b = base * 2;
            let c = "init";
            let d = 1;

            // Pre-await #1 closures
            const preRead = () => [a, b, c, d].join(":");
            const preBump = (k) => { a += k; d *= 2; };

            preBump(3);
            a = await tick(a + 10);

            // Between await #1 and #2
            const mid1Read = () => a + b + d;
            b += await tick(5);
            c = "mid_" + base;

            // Inner block between await #2 and #3 that closes and gets reused
            let closedMid;
            {
                let temp = await tick("TMP_" + base);
                closedMid = () => temp + ":" + c;
                temp = temp + "!";
            }

            // Between await #2 and #3 closure
            const mid2Read = () => c + "#" + a + "#" + d;
            {
                let reused;
                const x = await tick(base + 50);
                if (typeof reused !== "undefined") throw new Error("LEAK");
                reused = x;
                b += reused;
            }

            // Post-final-await mutation + closure
            a += 100;
            c = c + "_end";
            d += 7;
            const postRead = () => [a, b, c, d].join(":");

            return {
                pre: preRead(),
                mid1: mid1Read(),
                mid2: mid2Read(),
                post: postRead(),
                closedMid: closedMid(),
            };
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let i = 1; i <= 6; i++) out.push(await multiPhaseClosures(i));
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "##;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    // base=1: a=(1+3)+10+100=114, b=2+5+51=58, c="mid_1_end", d=1*2+7=9; mid1=114+58+9=181
    assert!(
        out.contains("\"pre\":\"114:58:mid_1_end:9\",\"mid1\":181,\"mid2\":\"mid_1_end#114#9\",\"post\":\"114:58:mid_1_end:9\",\"closedMid\":\"TMP_1!:mid_1_end\""),
        "got {out}"
    );
}

#[test]
fn sec_a07_same_name_shadowing_captured_uninit_reinit_across_awaits() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function shadowStorm(id) {
            let x = "OUTER_" + id;
            const getOuter = () => x;
            let getB1 = null;
            let b2Trace = null;
            let getB3 = null;

            {
                const x = await tick("BLK1_" + id);
                getB1 = () => x;
                await tick(1);
            }
            {
                let x;
                const t1 = typeof x;
                const v = await tick("BLK2_" + id);
                const t2 = typeof x;
                x = v;
                const t3 = typeof x;
                b2Trace = [t1, t2, t3, x];
            }
            {
                let x = await tick("BLK3_" + id);
                getB3 = () => x;
                await tick(2);
                x = x + "_mut";
            }
            x = x + "_final";
            return {
                outer: getOuter(),
                b1: getB1(),
                b2: b2Trace,
                b3: getB3(),
            };
        }

        globalThis.__out = "pending";
        (async () => {
            const res = [];
            for (let i = 0; i < 6; i++) res.push(await shadowStorm(i));
            globalThis.__out = JSON.stringify(res);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(
        out.contains("\"outer\":\"OUTER_0_final\",\"b1\":\"BLK1_0\",\"b2\":[\"undefined\",\"undefined\",\"string\",\"BLK2_0\"],\"b3\":\"BLK3_0_mut\""),
        "got {out}"
    );
    assert!(
        out.contains("\"outer\":\"OUTER_5_final\",\"b1\":\"BLK1_5\",\"b2\":[\"undefined\",\"undefined\",\"string\",\"BLK2_5\"],\"b3\":\"BLK3_5_mut\""),
        "got {out}"
    );
}

#[test]
fn sec_a08_switch_cases_block_closures_await_break_default_and_post_reuse() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function switchBlockReuse(code, n) {
            let fn = null;
            let fallLog = [];
            switch (code) {
                case "A": {
                    const msg = await tick("CASE_A_" + n);
                    fn = () => msg;
                    fallLog.push("A");
                    break;
                }
                case "B": {
                    let acc = await tick(n * 10);
                    fn = () => "B:" + acc;
                    acc += await tick(5);
                    fallLog.push("B");
                    break;
                }
                case "C":
                    fallLog.push("C_fall");
                case "D": {
                    const tag = await tick("CD_" + code + "_" + n);
                    fn = () => tag;
                    fallLog.push("D");
                    break;
                }
                default: {
                    const def = await tick("DEF_" + code + "_" + n);
                    fn = () => def;
                    fallLog.push("DEF");
                    break;
                }
            }
            // Post-switch block reusing registers from the case blocks
            let postUninit;
            {
                let slotA;
                let slotB;
                const v = await tick(n + 1);
                postUninit = [typeof slotA, typeof slotB, v];
                slotA = "dirtyA";
                slotB = "dirtyB";
            }
            return { code, closure: fn(), fallLog, postUninit };
        }

        globalThis.__out = "pending";
        (async () => {
            const keys = ["A", "B", "C", "D", "Z"];
            const out = [];
            for (let r = 0; r < 3; r++) {
                for (const k of keys) {
                    out.push(await switchBlockReuse(k, r + 1));
                }
            }
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(out.contains("\"code\":\"A\",\"closure\":\"CASE_A_1\",\"fallLog\":[\"A\"],\"postUninit\":[\"undefined\",\"undefined\",2]"), "got {out}");
    assert!(out.contains("\"code\":\"B\",\"closure\":\"B:35\""), "got {out}");
    assert!(out.contains("\"code\":\"C\",\"closure\":\"CD_C_2\",\"fallLog\":[\"C_fall\",\"D\"]"), "got {out}");
    assert!(out.contains("\"code\":\"Z\",\"closure\":\"DEF_Z_3\""), "got {out}");
}

#[test]
fn sec_a09_labeled_block_early_break_closes_upvalues_before_later_await() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function labeledBreakClose(early, seed) {
            let getOuter = null;
            let getInner = null;
            let reachedEnd = false;

            outerBlk: {
                const oVal = await tick("O_" + seed);
                getOuter = () => oVal;
                innerBlk: {
                    let iVal = await tick("I_" + seed);
                    getInner = () => iVal;
                    iVal = iVal + "_1";
                    if (early === 1) break innerBlk;
                    if (early === 2) break outerBlk;
                    iVal = iVal + "_2";
                    await tick(0);
                }
                reachedEnd = true;
            }

            // Reusing registers after early labeled break!
            let post;
            {
                let a;
                let b;
                const x = await tick("POST_" + early + "_" + seed);
                post = [typeof a, typeof b, x];
                a = 999;
                b = 888;
            }
            return {
                early,
                reachedEnd,
                o: getOuter(),
                i: getInner(),
                post,
            };
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let s = 0; s < 4; s++) {
                for (let e = 0; e <= 2; e++) {
                    out.push(await labeledBreakClose(e, s));
                }
            }
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(out.contains("\"early\":0,\"reachedEnd\":true,\"o\":\"O_0\",\"i\":\"I_0_1_2\",\"post\":[\"undefined\",\"undefined\",\"POST_0_0\"]"), "got {out}");
    assert!(out.contains("\"early\":1,\"reachedEnd\":true,\"o\":\"O_2\",\"i\":\"I_2_1\""), "got {out}");
    assert!(out.contains("\"early\":2,\"reachedEnd\":false,\"o\":\"O_3\",\"i\":\"I_3_1\""), "got {out}");
}

#[test]
fn sec_a10_closure_capturing_eight_locals_across_distinct_blocks_called_throughout() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function eightLocalsAcrossBlocks(k) {
            let a = k + 1;
            let b = k + 2;
            const log = [];
            let bigFn = null;
            {
                let c = k + 3;
                let d = k + 4;
                {
                    let e = k + 5;
                    let f = k + 6;
                    {
                        let g = k + 7;
                        let h = k + 8;
                        bigFn = (delta) => {
                            a += delta;
                            d += delta;
                            g += delta;
                            return a + b + c + d + e + f + g + h;
                        };
                        log.push(bigFn(0)); // before 1st await
                        e += await tick(10);
                        log.push(bigFn(1)); // between awaits
                        h += await tick(20);
                    }
                    // g, h closed; sibling reuses their slots
                    {
                        let u1;
                        let u2;
                        await tick(0);
                        if (typeof u1 !== "undefined" || typeof u2 !== "undefined") throw new Error("LEAK");
                        u1 = 1000;
                        u2 = 2000;
                    }
                    log.push(bigFn(2));
                }
                c += await tick(30);
                log.push(bigFn(0));
            }
            b += await tick(40);
            log.push(bigFn(0));
            return log;
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let k = 0; k < 5; k++) out.push(await eightLocalsAcrossBlocks(k));
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    // k=0: sum(1..8)=36; +10(e)+3(delta=1*3)=49; +20(h)+6(delta=2*3)=75; +30(c)=105; +40(b)=145
    assert!(out.starts_with("[[36,49,75,105,145]"), "got {out}");
}

#[test]
fn sec_a11_param_destructuring_object_array_defaults_plus_block_capture_reuse() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function destructParams(
            { id, nested: { rate = 10 } = {}, tags: [t0, t1 = "def"] = ["x"] },
            [p0, p1 = p0 * 2]
        ) {
            const readParams = () => `${id}:${rate}:${t0}:${t1}:${p0}:${p1}`;
            let blockReader = null;
            {
                const bonus = await tick(rate + p1);
                blockReader = () => id + "=>" + bonus;
                await tick(0);
            }
            let reusedRes;
            {
                let emptySlot;
                const v = await tick(p0 + 1);
                reusedRes = [typeof emptySlot, v];
                emptySlot = "clobber";
            }
            rate += 5;
            p1 += 1;
            return {
                params: readParams(),
                block: blockReader(),
                reusedRes,
            };
        }

        globalThis.__out = "pending";
        (async () => {
            const inputs = [
                [{ id: "A", nested: { rate: 20 }, tags: ["tA", "tB"] }, [3]],
                [{ id: "B" }, [4, 9]],
                [{ id: "C", nested: {}, tags: ["only"] }, [5]],
                [{ id: "D", nested: { rate: 1 }, tags: ["p", "q"] }, [7, 2]],
                [{ id: "E" }, [2]],
            ];
            const out = [];
            for (const [o, a] of inputs) {
                out.push(await destructParams(o, a));
            }
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(out.contains("\"params\":\"A:25:tA:tB:3:7\",\"block\":\"A=>26\",\"reusedRes\":[\"undefined\",4]"), "got {out}");
    assert!(out.contains("\"params\":\"B:15:x:def:4:10\",\"block\":\"B=>19\""), "got {out}");
}

#[test]
fn sec_a12_conditional_capture_only_one_branch_allocates_closure() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function halfCaptured(capture, n) {
            let fn = null;
            let direct = null;
            if (capture) {
                const capObj = await tick({ kind: "CAP", n });
                fn = () => capObj.kind + ":" + capObj.n;
                direct = await tick(capObj.n * 2);
            } else {
                // Same register range, NO closure allocation in this branch!
                const plain = await tick("PLAIN_" + n);
                direct = await tick(plain + "!");
            }
            {
                let check;
                const extra = await tick(n + 100);
                const t = typeof check;
                check = extra;
                return {
                    capture,
                    direct,
                    t,
                    check,
                    fnVal: fn ? fn() : "none",
                };
            }
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let i = 0; i < 10; i++) {
                out.push(await halfCaptured(i % 2 === 0, i));
            }
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(!out.contains("\"t\":\"object\""), "got {out}");
    assert!(!out.contains("\"t\":\"string\""), "got {out}");
    assert!(out.contains("\"capture\":true,\"direct\":16,\"t\":\"undefined\",\"check\":108,\"fnVal\":\"CAP:8\""), "got {out}");
    assert!(out.contains("\"capture\":false,\"direct\":\"PLAIN_9!\",\"t\":\"undefined\",\"check\":109,\"fnVal\":\"none\""), "got {out}");
}

#[test]
fn sec_a13_chained_preview_order_draft_else_if_commission_variants() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function draftPipeline(tier, hasInd, hasTax, hasDisc) {
            let tierMatch = null;
            let auditFn = null;
            if (tier === "gold") {
                const row = await tick({ id: "g1", pct: 15, label: "GOLD_ROW" });
                const matcher = (xs) => xs.find((x) => x.id === row.id);
                auditFn = () => row.label + ":" + row.pct;
                tierMatch = matcher(await tick([{ id: "g1", ok: 1 }]));
            } else if (tier === "silver") {
                const row = await tick({ id: "s1", pct: 10, label: "SILVER_ROW" });
                const matcher = (xs) => xs.find((x) => x.id === row.id);
                auditFn = () => row.label + ":" + row.pct;
                tierMatch = matcher(await tick([{ id: "s1", ok: 2 }]));
            } else if (tier === "bronze") {
                const row = await tick({ id: "b1", pct: 5, label: "BRONZE_ROW" });
                const matcher = (xs) => xs.find((x) => x.id === row.id);
                auditFn = () => row.label + ":" + row.pct;
                tierMatch = matcher(await tick([{ id: "b1", ok: 3 }]));
            } else {
                const row = await tick({ id: "d1", pct: 0, label: "STD_ROW" });
                auditFn = () => row.label;
                tierMatch = await tick({ id: "d1", ok: 0 });
            }

            let indOut = null;
            if (true) {
                let industryCommissionRate;
                const r = await tick(hasInd ? 7.5 : undefined);
                if (typeof industryCommissionRate !== "undefined") throw new Error("LEAK_IND");
                if (r !== undefined) industryCommissionRate = r;
                indOut = [typeof industryCommissionRate, industryCommissionRate ?? -1];
            }

            let taxOut = null;
            if (true) {
                let taxOverrideRate;
                const r = await tick(hasTax ? 18 : undefined);
                if (typeof taxOverrideRate !== "undefined") throw new Error("LEAK_TAX");
                if (r !== undefined) taxOverrideRate = r;
                taxOut = [typeof taxOverrideRate, taxOverrideRate ?? -1];
            }

            let discOut = null;
            if (true) {
                let manualDiscountRate;
                const r = await tick(hasDisc ? 3.25 : undefined);
                if (typeof manualDiscountRate !== "undefined") throw new Error("LEAK_DISC");
                if (r !== undefined) manualDiscountRate = r;
                discOut = [typeof manualDiscountRate, manualDiscountRate ?? -1];
            }

            return {
                tier,
                ok: tierMatch ? tierMatch.ok : -1,
                audit: auditFn(),
                indOut,
                taxOut,
                discOut,
            };
        }

        globalThis.__out = "pending";
        (async () => {
            const tiers = ["gold", "silver", "bronze", "std"];
            const out = [];
            for (let i = 0; i < 8; i++) {
                out.push(await draftPipeline(tiers[i % 4], (i & 1) !== 0, (i & 2) !== 0, (i & 4) !== 0));
            }
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(!out.contains("LEAK_"), "got {out}");
    assert!(out.contains("\"tier\":\"gold\",\"ok\":1,\"audit\":\"GOLD_ROW:15\",\"indOut\":[\"undefined\",-1]"), "got {out}");
    assert!(out.contains("\"tier\":\"std\",\"ok\":0,\"audit\":\"STD_ROW\",\"indOut\":[\"number\",7.5],\"taxOut\":[\"number\",18],\"discOut\":[\"number\",3.25]"), "got {out}");
}

#[test]
fn sec_a14_closure_factory_returned_and_invoked_after_async_completion() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function makeCellPairs(seed) {
            const pairs = [];
            {
                let x = await tick(seed * 10);
                pairs.push({
                    read: () => x,
                    write: (v) => { x = v; },
                });
                await tick(0);
            }
            {
                let y = await tick("Y_" + seed);
                pairs.push({
                    read: () => y,
                    write: (v) => { y = v; },
                });
                await tick(0);
            }
            {
                let z;
                const w = await tick(seed + 1);
                if (typeof z !== "undefined") throw new Error("LEAK_Z");
                z = w * 100;
                pairs.push({
                    read: () => z,
                    write: (v) => { z = v; },
                });
            }
            return pairs;
        }

        globalThis.__out = "pending";
        (async () => {
            const p1 = await makeCellPairs(1);
            const p2 = await makeCellPairs(2);
            const p3 = await makeCellPairs(3);
            // Mutate p1 cells AFTER p2 & p3 ran on the exact same compiled chunk!
            p1[0].write(999);
            p2[1].write("CHANGED_2");
            p3[2].write(777);
            const snap = [p1, p2, p3].map((ps) => ps.map((p) => p.read()));
            globalThis.__out = JSON.stringify(snap);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert_eq!(
        out,
        "[[999,\"Y_1\",200],[20,\"CHANGED_2\",300],[30,\"Y_3\",777]]"
    );
}

#[test]
fn sec_a15_tdz_and_block_scoped_const_let_reuse_across_five_sibling_blocks() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function fiveSiblings(n) {
            const log = [];
            let fn1, fn2, fn4;

            // Block 1: const captured
            {
                const k = await tick("K1_" + n);
                fn1 = () => k;
                log.push(k);
            }
            // Block 2: let captured + mutated post-await
            {
                let v = await tick(n * 5);
                fn2 = () => v;
                v += await tick(2);
                log.push(v);
            }
            // Block 3: non-capturing uninitialized let across await
            {
                let slot;
                const d = await tick(n + 10);
                log.push(typeof slot + ":" + d);
                slot = d * 2;
            }
            // Block 4: destructure { p, q }, capture only p
            {
                const { p, q } = await tick({ p: "P" + n, q: n * 3 });
                fn4 = () => p;
                const extra = await tick(q + 1);
                log.push(extra);
            }
            // Block 5: Promise.all destructuring [u, v] reusing slots
            {
                const [u, v] = await Promise.all([tick(n + 100), tick(n + 200)]);
                log.push(u + v);
            }

            return { log, fns: [fn1(), fn2(), fn4()] };
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let i = 1; i <= 5; i++) out.push(await fiveSiblings(i));
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(
        out.contains("\"log\":[\"K1_1\",7,\"undefined:11\",4,302],\"fns\":[\"K1_1\",7,\"P1\"]"),
        "got {out}"
    );
    assert!(
        out.contains("\"log\":[\"K1_5\",27,\"undefined:15\",16,310],\"fns\":[\"K1_5\",27,\"P5\"]"),
        "got {out}"
    );
}

#[test]
fn sec_a16_closure_mutating_outer_local_from_inside_awaited_promise_then() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function thenMutator(seed) {
            let state = seed;
            const log = [];
            let closedInner = null;

            {
                const innerSecret = "SEC_" + seed;
                closedInner = () => innerSecret + "@" + state;
                await Promise.resolve().then(() => {
                    state += 10;
                    log.push("in_then_1:" + state);
                });
            }

            // Inner block closed; reuse register while another `.then` mutates `state`!
            {
                let reused;
                const val = await Promise.resolve(seed * 2).then((v) => {
                    state += v;
                    return v + 1;
                });
                log.push("reused_type:" + typeof reused);
                reused = val;
                log.push("reused_val:" + reused);
            }

            return { state, closed: closedInner(), log };
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let i = 1; i <= 6; i++) out.push(await thenMutator(i));
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    // seed=1: state=1+10+2=13; seed=6: state=6+10+12=28
    assert!(
        out.contains("\"state\":13,\"closed\":\"SEC_1@13\",\"log\":[\"in_then_1:11\",\"reused_type:undefined\",\"reused_val:3\"]"),
        "got {out}"
    );
    assert!(
        out.contains("\"state\":28,\"closed\":\"SEC_6@28\""),
        "got {out}"
    );
}

#[test]
fn sec_a17_nested_arrow_closures_two_levels_capturing_async_block_locals() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function nestedArrows(seed) {
            let outerX = seed * 10;
            let maker1 = null;
            let maker2 = null;

            {
                let a = await tick(seed + 1);
                const b = await tick("B" + seed);
                maker1 = (k) => {
                    const mid = k + a;
                    return (m) => `${b}:${outerX}:${a}:${mid}:${m}`;
                };
                a += 5;
            }
            {
                let r1;
                let r2;
                const v = await tick(seed * 3);
                if (typeof r1 !== "undefined" || typeof r2 !== "undefined") throw new Error("LEAK");
                r1 = v;
                r2 = v + 1;
                maker2 = () => () => r1 + r2 + outerX;
            }
            outerX += await tick(7);
            return {
                m1: maker1(100)(200),
                m2: maker2()(),
            };
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let i = 1; i <= 5; i++) out.push(await nestedArrows(i));
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    // seed=1: outerX=17, a=2+5=7, mid=107, r1=3, r2=4 -> m2=24
    assert!(
        out.contains("\"m1\":\"B1:17:7:107:200\",\"m2\":24"),
        "got {out}"
    );
    // seed=5: outerX=57, a=6+5=11, mid=111, r1=15, r2=16 -> m2=88
    assert!(
        out.contains("\"m1\":\"B5:57:11:111:200\",\"m2\":88"),
        "got {out}"
    );
}

#[test]
fn sec_a18_block_with_await_in_default_and_destructuring_assignment_target() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function destructAssignReuse(seed) {
            let getB1 = null;
            {
                const a = await tick("OBJ_A_" + seed);
                const b = await tick("OBJ_B_" + seed);
                getB1 = () => a + "|" + b;
                await tick(0);
            }
            let outObj;
            {
                let x;
                let y;
                const pre = typeof x + "," + typeof y;
                ({ a: x, b: y } = await tick({ a: seed + 10, b: seed + 20 }));
                const [u, v] = await tick([x * 2, y * 2]);
                outObj = { pre, x, y, u, v };
            }
            return { b1: getB1(), outObj };
        }

        globalThis.__out = "pending";
        (async () => {
            const res = [];
            for (let i = 0; i < 6; i++) res.push(await destructAssignReuse(i));
            globalThis.__out = JSON.stringify(res);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(
        out.contains("\"b1\":\"OBJ_A_0|OBJ_B_0\",\"outObj\":{\"pre\":\"undefined,undefined\",\"x\":10,\"y\":20,\"u\":20,\"v\":40}"),
        "got {out}"
    );
    assert!(
        out.contains("\"b1\":\"OBJ_A_5|OBJ_B_5\",\"outObj\":{\"pre\":\"undefined,undefined\",\"x\":15,\"y\":25,\"u\":30,\"v\":50}"),
        "got {out}"
    );
}

#[test]
fn sec_a19_multiple_awaits_inside_short_circuit_and_ternary_with_captured_blocks() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function shortCircuitBlocks(flag, n) {
            let fn = null;
            let evalCount = 0;
            const counted = async (v) => { evalCount++; return await tick(v); };

            {
                const base = await counted(n);
                fn = () => "BASE_" + base;
                const andRes = (await counted(flag ? 1 : 0)) && (await counted(base + 10));
                const nullRes = (await counted(flag ? null : "HIT")) ?? (await counted("FALLBACK_" + base));
                const ternRes = (await counted(flag)) ? (await counted("T_" + base)) : (await counted("F_" + base));
                if (!andRes && flag) throw new Error("BAD_AND");
                evalCount += andRes ? 100 : 0;
                evalCount += nullRes.length;
                evalCount += ternRes.length;
            }
            {
                let clean;
                const after = await tick(evalCount);
                return {
                    flag,
                    cleanType: typeof clean,
                    after,
                    closed: fn(),
                };
            }
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let i = 0; i < 6; i++) {
                out.push(await shortCircuitBlocks(i % 2 === 0, i + 1));
            }
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 2, "expected both async fns compiled, got {compiled}");
    assert!(!out.contains("\"cleanType\":\"string\""), "got {out}");
    assert!(out.contains("\"flag\":true,\"cleanType\":\"undefined\",\"after\":120,\"closed\":\"BASE_1\""), "got {out}");
    assert!(out.contains("\"flag\":false,\"cleanType\":\"undefined\",\"after\":11,\"closed\":\"BASE_2\""), "got {out}");
}

#[test]
fn sec_a20_eight_way_register_reuse_stress_loop_over_single_compiled_chunk() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function eightWayStress(runId) {
            const fns = [];
            // Block 1: 8 captured locals mutated across 2 awaits
            {
                let v0 = await tick(runId * 10 + 0);
                let v1 = await tick(runId * 10 + 1);
                let v2 = await tick(runId * 10 + 2);
                let v3 = await tick(runId * 10 + 3);
                let v4 = await tick(runId * 10 + 4);
                let v5 = await tick(runId * 10 + 5);
                let v6 = await tick(runId * 10 + 6);
                let v7 = await tick(runId * 10 + 7);
                fns.push(() => v0, () => v1, () => v2, () => v3, () => v4, () => v5, () => v6, () => v7);
                const bump = await tick(1);
                v0 += bump;
                v7 += bump;
            }
            // Block 2: 8 uninitialized `let`s, half assigned post-await
            let b2Types;
            let b2Vals;
            {
                let u0, u1, u2, u3, u4, u5, u6, u7;
                const s = await tick(runId);
                b2Types = [u0, u1, u2, u3, u4, u5, u6, u7].map((x) => typeof x).join(",");
                if (s % 2 === 0) {
                    u0 = s; u2 = s + 2; u4 = s + 4; u6 = s + 6;
                } else {
                    u1 = s + 1; u3 = s + 3; u5 = s + 5; u7 = s + 7;
                }
                b2Vals = [u0 ?? -1, u1 ?? -1, u2 ?? -1, u3 ?? -1, u4 ?? -1, u5 ?? -1, u6 ?? -1, u7 ?? -1];
            }
            // Block 3: 8 const await results reusing the exact same slots
            let b3Sum;
            {
                const w0 = await tick(1);
                const w1 = await tick(2);
                const w2 = await tick(3);
                const w3 = await tick(4);
                const w4 = await tick(5);
                const w5 = await tick(6);
                const w6 = await tick(7);
                const w7 = await tick(8);
                b3Sum = w0 + w1 + w2 + w3 + w4 + w5 + w6 + w7;
            }
            return {
                id: runId,
                closed: fns.map((f) => f()),
                allUndef: b2Types === "undefined,undefined,undefined,undefined,undefined,undefined,undefined,undefined",
                b2Vals,
                b3Sum,
            };
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let i = 0; i < 20; i++) out.push(await eightWayStress(i));
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(!out.contains("\"allUndef\":false"), "stale slot leaked: {out}");
    assert!(
        out.contains("\"id\":0,\"closed\":[1,1,2,3,4,5,6,8],\"allUndef\":true,\"b2Vals\":[0,-1,2,-1,4,-1,6,-1],\"b3Sum\":36"),
        "got {out}"
    );
    assert!(
        out.contains("\"id\":19,\"closed\":[191,191,192,193,194,195,196,198],\"allUndef\":true,\"b2Vals\":[-1,20,-1,22,-1,24,-1,26],\"b3Sum\":36"),
        "got {out}"
    );
}

// ============================================================================
// SECTION B (20 tests): Loops `for`, `for..of`, `for..in`, `while`, `do..while`
// inside `async` and `function*`
// ============================================================================

#[test]
fn sec_b01_for_let_capture_i_and_inner_with_await_continue_break() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function forLetTorture(seed) {
            const getters = [];
            for (let i = 0; i < 12; i++) {
                let inner = i * 10 + seed;
                getters.push(() => `${i}:${inner}`);
                if (i % 3 === 0) continue;
                if (i === 10) break;
                const delta = await tick(5);
                inner += delta;
            }
            let after;
            {
                let reused;
                const v = await tick("POST_" + seed);
                after = [typeof reused, v];
                reused = "clobber";
            }
            return { vals: getters.map((f) => f()), after };
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let s = 1; s <= 5; s++) out.push(await forLetTorture(s));
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(
        out.contains("\"vals\":[\"0:1\",\"1:16\",\"2:26\",\"3:31\",\"4:46\",\"5:56\",\"6:61\",\"7:76\",\"8:86\",\"9:91\",\"10:101\"],\"after\":[\"undefined\",\"POST_1\"]"),
        "got {out}"
    );
}

#[test]
fn sec_b02_for_let_mutation_of_loop_var_inside_body_and_post_await() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function mutateLoopVar(offset) {
            const preClosures = [];
            const postClosures = [];
            for (let i = 0; i < 8; i++) {
                preClosures.push(() => i + offset);
                const inc = await tick(i === 2 ? 1 : 0);
                if (inc > 0) {
                    i += inc;
                }
                postClosures.push(() => i + offset);
            }
            {
                let clean;
                await tick(0);
                if (typeof clean !== "undefined") throw new Error("LEAK");
                clean = 42;
            }
            return {
                pre: preClosures.map((f) => f()),
                post: postClosures.map((f) => f()),
            };
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let o = 0; o < 5; o++) out.push(await mutateLoopVar(o * 10));
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(
        out.contains("\"pre\":[0,1,3,4,5,6,7],\"post\":[0,1,3,4,5,6,7]"),
        "got {out}"
    );
    assert!(
        out.contains("\"pre\":[40,41,43,44,45,46,47],\"post\":[40,41,43,44,45,46,47]"),
        "got {out}"
    );
}

#[test]
fn sec_b03_for_labeled_continue_and_break_outer_with_closures_and_await() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function labeledNestedFor(tag) {
            const fns = [];
            outer: for (let i = 0; i < 4; i++) {
                const outerSnap = await tick(tag + i);
                for (let j = 0; j < 4; j++) {
                    let innerSnap = j * 2;
                    fns.push(() => `${outerSnap}:${i}:${j}:${innerSnap}`);
                    if (i === 1 && j === 2) continue outer;
                    if (i === 3 && j === 1) break outer;
                    innerSnap += await tick(1);
                }
            }
            let after;
            {
                let x;
                const y = await tick("OK");
                after = typeof x + ":" + y;
                x = 123;
            }
            return { len: fns.length, first: fns[0](), mid: fns[6](), last: fns[fns.length - 1](), after };
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let r = 0; r < 5; r++) out.push(await labeledNestedFor("R" + r + "_"));
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    // Pair index 6 is (1,2) which hit continue outer before innerSnap+=1 -> innerSnap=4
    // Last pair is (3,1) which hit break outer before innerSnap+=1 -> innerSnap=2
    assert!(
        out.contains("\"len\":13,\"first\":\"R0_0:0:0:1\",\"mid\":\"R0_1:1:2:4\",\"last\":\"R0_3:3:1:2\",\"after\":\"undefined:OK\""),
        "got {out}"
    );
}

#[test]
fn sec_b04_for_of_array_const_and_object_destructuring_continue_break_return() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function forOfVariants(earlyReturn) {
            const fns1 = [];
            for (const item of [10, 20, 30, 40, 50]) {
                fns1.push(() => item * 2);
                if (item === 20) continue;
                await tick(item);
                if (item === 40) break;
            }

            const objs = [
                { id: "a", val: 1 },
                { id: "b", val: 2 },
                { id: "c", val: 3 },
                { id: "d", val: 4 },
            ];
            const fns2 = [];
            for (let { id, val } of objs) {
                val += await tick(10);
                fns2.push(() => id + "=" + val);
                if (id === "b") continue;
                if (earlyReturn && id === "c") {
                    return { early: true, f1: fns1.map((f) => f()), f2: fns2.map((f) => f()) };
                }
            }

            let post;
            {
                let slot;
                const x = await tick("DONE");
                post = [typeof slot, x];
                slot = "overwrite";
            }
            return { early: false, f1: fns1.map((f) => f()), f2: fns2.map((f) => f()), post };
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let i = 0; i < 6; i++) out.push(await forOfVariants(i % 2 === 1));
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(
        out.contains("\"early\":false,\"f1\":[20,40,60,80],\"f2\":[\"a=11\",\"b=12\",\"c=13\",\"d=14\"],\"post\":[\"undefined\",\"DONE\"]"),
        "got {out}"
    );
    assert!(
        out.contains("\"early\":true,\"f1\":[20,40,60,80],\"f2\":[\"a=11\",\"b=12\",\"c=13\"]"),
        "got {out}"
    );
}

#[test]
fn sec_b05_for_of_throw_inside_loop_and_catch_with_closed_iter_closures() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function forOfThrowRecover(boomId) {
            const objs = [
                { id: "k1", val: 10 },
                { id: "k2", val: 20 },
                { id: "k3", val: 30 },
                { id: "k4", val: 40 },
            ];
            const fns = [];
            let caught = "none";
            try {
                for (let { id, val } of objs) {
                    const extra = await tick(val + 1);
                    fns.push(() => `${id}:${val}:${extra}`);
                    if (id === boomId) {
                        throw new Error("BOOM_" + id);
                    }
                    val += 100;
                }
            } catch (e) {
                caught = e.message;
            }
            let after;
            {
                let clean;
                const y = await tick("RECOVERED");
                after = [typeof clean, y];
                clean = 999;
            }
            return { caught, vals: fns.map((f) => f()), after };
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (const b of ["k2", "k3", "none", "k1", "k4"]) {
                out.push(await forOfThrowRecover(b));
            }
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(
        out.contains("\"caught\":\"BOOM_k2\",\"vals\":[\"k1:110:11\",\"k2:20:21\"],\"after\":[\"undefined\",\"RECOVERED\"]"),
        "got {out}"
    );
    assert!(
        out.contains("\"caught\":\"none\",\"vals\":[\"k1:110:11\",\"k2:120:21\",\"k3:130:31\",\"k4:140:41\"]"),
        "got {out}"
    );
}

#[test]
fn sec_b06_for_in_const_and_let_with_prototype_chain_mutation_and_await() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function forInProtoAsync(round) {
            const proto = { p1: 100 + round, p2: 200 + round };
            const obj = Object.create(proto);
            obj.a = 1;
            obj.b = 2;
            obj.c = 3;
            obj.d = 4;

            const constClosures = [];
            for (const k in obj) {
                const v = await tick(obj[k]);
                constClosures.push(() => k + "=" + v);
                if (k === "a") {
                    delete obj.c; // deleted before visited -> must not be visited!
                    continue;
                }
                if (k === "p1") break;
            }

            const obj2 = Object.create({ inh: 9 });
            obj2.x = 7;
            obj2.y = 8;
            const letClosures = [];
            for (let k in obj2) {
                const snap = await tick(obj2[k]);
                letClosures.push(() => k + ":" + snap);
                k = k.toUpperCase();
            }

            let post;
            {
                let empty;
                await tick(0);
                post = typeof empty;
                empty = "mut";
            }
            return {
                c: constClosures.map((f) => f()),
                l: letClosures.map((f) => f()),
                post,
            };
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let r = 0; r < 5; r++) out.push(await forInProtoAsync(r));
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(
        out.contains("\"c\":[\"a=1\",\"b=2\",\"d=4\",\"p1=100\"],\"l\":[\"X:7\",\"Y:8\",\"INH:9\"],\"post\":\"undefined\""),
        "got {out}"
    );
}

#[test]
fn sec_b07_nested_3_level_while_for_of_for_closures_all_levels_continue_outer() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function tripleLoopAsync(seed) {
            const fns = [];
            let w = 0;
            outer: while (w < 4) {
                const curW = w;
                w++;
                const wTag = await tick("W" + curW);
                for (const mid of ["A", "B", "C"]) {
                    let midAcc = seed;
                    for (let k = 0; k < 3; k++) {
                        let inner = k + 1;
                        fns.push(() => `${wTag}:${mid}:${k}:${midAcc}:${inner}`);
                        const add = await tick(1);
                        midAcc += add;
                        inner += add;
                        if (curW === 1 && mid === "B" && k === 0) {
                            continue outer;
                        }
                        if (curW === 3 && mid === "A" && k === 1) {
                            break outer;
                        }
                    }
                }
            }
            {
                let clean;
                await tick(0);
                if (typeof clean !== "undefined") throw new Error("LEAK");
                clean = 1;
            }
            return {
                count: fns.length,
                first: fns[0](),
                last: fns[fns.length - 1](),
            };
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let s = 0; s < 4; s++) out.push(await tripleLoopAsync(s));
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    // curW=0: 3*3=9; curW=1: A(3)+B(1)=4; curW=2: 3*3=9; curW=3: A(2)=2 => total 24!
    // first (s=0): W0:A:0:3:2 (midAcc mutated 3 times in A -> 0+3=3, inner=1+1=2)
    // last (s=0): W3:A:1:2:3 (midAcc mutated 2 times -> 0+2=2, inner=2+1=3)
    assert!(
        out.contains("\"count\":24,\"first\":\"W0:A:0:3:2\",\"last\":\"W3:A:1:2:3\""),
        "got {out}"
    );
}

#[test]
fn sec_b08_do_while_with_closures_await_continue_break_and_post_reuse() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function doWhileTorture(seed) {
            const fns = [];
            let n = 0;
            do {
                let cur = n;
                n++;
                const fetched = await tick(cur * 10 + seed);
                fns.push(() => `${cur}->${fetched}`);
                if (cur === 2) continue;
                if (cur === 5) break;
                // Nested do..while inside outer do..while
                let inner = 0;
                do {
                    inner++;
                    if (inner === 1) continue;
                    await tick(inner);
                } while (inner < 2);
            } while (n < 8);

            let after;
            {
                let slotA;
                let slotB;
                const done = await tick(n);
                after = [typeof slotA, typeof slotB, done];
                slotA = "x";
                slotB = "y";
            }
            return { vals: fns.map((f) => f()), after };
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let s = 1; s <= 5; s++) out.push(await doWhileTorture(s));
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(
        out.contains("\"vals\":[\"0->1\",\"1->11\",\"2->21\",\"3->31\",\"4->41\",\"5->51\"],\"after\":[\"undefined\",\"undefined\",6]"),
        "got {out}"
    );
}

#[test]
fn sec_b09_for_of_map_and_set_with_await_closures_and_mid_iteration_mutations() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function mapSetAsync(seed) {
            const m = new Map([["a", seed + 1], ["b", seed + 2], ["c", seed + 3]]);
            const mFns = [];
            let addedMap = false;
            for (const [k, v] of m) {
                const extra = await tick(v * 2);
                mFns.push(() => `${k}:${v}:${extra}`);
                if (!addedMap && k === "a") {
                    addedMap = true;
                    m.set("dyn", seed + 99);
                }
                if (k === "b") continue;
            }

            const s = new Set(["x", "y", "z"]);
            const sFns = [];
            let addedSet = false;
            for (const item of s) {
                const tag = await tick(item.toUpperCase());
                sFns.push(() => `${item}->${tag}`);
                if (!addedSet && item === "x") {
                    addedSet = true;
                    s.add("w");
                }
                if (item === "z") break;
            }

            {
                let clean;
                await tick(0);
                if (typeof clean !== "undefined") throw new Error("LEAK");
                clean = 1;
            }
            return {
                m: mFns.map((f) => f()),
                s: sFns.map((f) => f()),
            };
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let i = 0; i < 5; i++) out.push(await mapSetAsync(i));
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(
        out.contains("\"m\":[\"a:1:2\",\"b:2:4\",\"c:3:6\",\"dyn:99:198\"],\"s\":[\"x->X\",\"y->Y\",\"z->Z\"]"),
        "got {out}"
    );
}

#[test]
fn sec_b10_for_of_utf16_string_accents_and_emojis_across_await() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function utf16StringIter(stopAt) {
            const text = "São😀Pa🚀loçé🎉";
            const fns = [];
            let wideCount = 0;
            let idx = 0;
            for (const ch of text) {
                const curIdx = idx++;
                const len = await tick(ch.length);
                if (len === 2) wideCount++;
                fns.push(() => `${curIdx}:${ch}:${len}`);
                if (ch === "o") continue;
                if (curIdx === stopAt) break;
            }
            let after;
            {
                let clean;
                await tick(0);
                after = typeof clean;
                clean = "mut";
            }
            return {
                count: fns.length,
                wideCount,
                items: fns.map((f) => f()),
                after,
            };
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (const stop of [99, 6, 99, 4, 99]) {
                out.push(await utf16StringIter(stop));
            }
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(
        out.contains("\"count\":12,\"wideCount\":3"),
        "got {out}"
    );
    assert!(out.contains("\"3:😀:2\""), "got {out}");
    assert!(out.contains("\"6:🚀:2\""), "got {out}");
    assert!(out.contains("\"11:🎉:2\""), "got {out}");
    assert!(out.contains("\"after\":\"undefined\""), "got {out}");
}

#[test]
fn sec_b11_for_of_typed_arrays_int32_uint8_float64_with_await_and_closures() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function typedArrayAsync(seed) {
            const i32 = new Int32Array([seed, -seed - 1, 100, 200, 300]);
            const u8 = new Uint8Array([1, 2, 255, 4]);
            const f64 = new Float64Array([1.5, 2.25, 3.75]);

            const fns = [];
            let sumI32 = 0;
            for (const v of i32) {
                const x = await tick(v);
                fns.push(() => x);
                if (x === 100) {
                    i32[4] = 999; // live mutation of future element!
                    continue;
                }
                sumI32 += x;
            }

            let sumU8 = 0;
            for (const b of u8) {
                const x = await tick(b);
                if (x === 255) break;
                sumU8 += x;
            }

            let sumF64 = 0;
            for (const f of f64) {
                sumF64 += await tick(f);
            }

            return { sumI32, sumU8, sumF64, lastI32: fns[fns.length - 1]() };
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let s = 1; s <= 5; s++) out.push(await typedArrayAsync(s));
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    // seed=1: i32=[1,-2,100(continue,sets i32[4]=999),200,999] -> sumI32 = 1-2+200+999 = 1198; sumU8 = 1+2 = 3; sumF64 = 7.5
    assert!(
        out.contains("\"sumI32\":1198,\"sumU8\":3,\"sumF64\":7.5,\"lastI32\":999"),
        "got {out}"
    );
}

#[test]
fn sec_b12_for_of_custom_iterator_return_called_on_break_return_and_throw() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        function makeTrackedIterable(limit, events) {
            return {
                [Symbol.iterator]() {
                    let i = 0;
                    return {
                        next() {
                            if (i < limit) {
                                i++;
                                return { value: i * 10, done: false };
                            }
                            events.push("exhausted");
                            return { value: undefined, done: true };
                        },
                        return() {
                            events.push("return_at_" + i);
                            return { value: undefined, done: true };
                        },
                    };
                },
            };
        }

        async function runMode(mode) {
            const events = [];
            const fns = [];
            const iterable = makeTrackedIterable(5, events);
            try {
                for (const x of iterable) {
                    const v = await tick(x + 1);
                    fns.push(() => `${x}:${v}`);
                    if (mode === "break" && x === 20) break;
                    if (mode === "return" && x === 30) {
                        return { mode, events, vals: fns.map((f) => f()) };
                    }
                    if (mode === "throw" && x === 20) {
                        throw new Error("ABORT_20");
                    }
                }
            } catch (e) {
                events.push("caught:" + e.message);
            }
            return { mode, events, vals: fns.map((f) => f()) };
        }

        globalThis.__out = "pending";
        (async () => {
            const modes = ["normal", "break", "return", "throw"];
            const out = [];
            for (let r = 0; r < 3; r++) {
                for (const m of modes) out.push(await runMode(m));
            }
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(out.contains("\"mode\":\"normal\",\"events\":[\"exhausted\"]"), "got {out}");
    assert!(out.contains("\"mode\":\"break\",\"events\":[\"return_at_2\"]"), "got {out}");
    assert!(out.contains("\"mode\":\"return\",\"events\":[\"return_at_3\"]"), "got {out}");
    assert!(out.contains("\"mode\":\"throw\",\"events\":[\"return_at_2\",\"caught:ABORT_20\"]"), "got {out}");
}

#[test]
fn sec_b13_for_await_of_custom_async_iterable_closures_break_continue_try_catch() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        // Compiled async helper invoked from inside the `for await` consumer!
        async function transformItem(x, bias) {
            let local = await tick(x + bias);
            const reader = () => local * 2;
            local += await tick(1);
            return reader();
        }

        function makeAsyncIterable(limit, failAt, events) {
            return {
                [Symbol.asyncIterator]() {
                    let i = 0;
                    return {
                        async next() {
                            i++;
                            if (i === failAt) {
                                await tick(0);
                                throw new Error("ASYNC_NEXT_FAIL_" + i);
                            }
                            if (i <= limit) {
                                const val = await tick(i * 10);
                                return { value: val, done: false };
                            }
                            events.push("done");
                            return { value: undefined, done: true };
                        },
                        async return() {
                            await tick(0);
                            events.push("async_return_" + i);
                            return { value: undefined, done: true };
                        },
                    };
                },
            };
        }

        async function consumeAsyncIter(mode) {
            const events = [];
            const fns = [];
            const it = makeAsyncIterable(6, mode === "fail" ? 3 : -1, events);
            try {
                for await (const x of it) {
                    const t = await transformItem(x, 5);
                    fns.push(() => `${x}=>${t}`);
                    if (x === 20) continue;
                    if (mode === "break" && x === 40) break;
                }
            } catch (e) {
                events.push("caught:" + e.message);
            }
            let post;
            {
                let clean;
                const y = await tick("POST_" + mode);
                post = [typeof clean, y];
                clean = 1;
            }
            return { mode, events, vals: fns.map((f) => f()), post };
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (const m of ["all", "break", "fail", "all", "break"]) {
                out.push(await consumeAsyncIter(m));
            }
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "expected helper async fns compiled, got {compiled}");
    // transformItem(10, 5): (10+5+1)*2 = 32
    assert!(
        out.contains("\"mode\":\"all\",\"events\":[\"done\"],\"vals\":[\"10=>32\",\"20=>52\",\"30=>72\",\"40=>92\",\"50=>112\",\"60=>132\"],\"post\":[\"undefined\",\"POST_all\"]"),
        "got {out}"
    );
    assert!(
        out.contains("\"mode\":\"break\",\"events\":[\"async_return_4\"],\"vals\":[\"10=>32\",\"20=>52\",\"30=>72\",\"40=>92\"]"),
        "got {out}"
    );
    assert!(
        out.contains("\"mode\":\"fail\",\"events\":[\"caught:ASYNC_NEXT_FAIL_3\"],\"vals\":[\"10=>32\",\"20=>52\"]"),
        "got {out}"
    );
}

#[test]
fn sec_b14_for_await_of_sync_iterable_of_promises_and_values_with_closures() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function computeBonus(v) {
            const snap = await tick(v * 3);
            const fn = () => snap + 1;
            await tick(0);
            return fn();
        }

        async function consumeSyncPromises(stopVal) {
            const list = [Promise.resolve(10), 20, tick(30), tick(40), Promise.resolve(50)];
            const fns = [];
            for await (const val of list) {
                if (val === 20) continue;
                const b = await computeBonus(val);
                fns.push(() => `${val}:${b}`);
                if (val === stopVal) break;
            }
            let after;
            {
                let empty;
                await tick(0);
                after = typeof empty;
                empty = 7;
            }
            return { vals: fns.map((f) => f()), after };
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (const s of [40, 99, 30, 40]) out.push(await consumeSyncPromises(s));
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(
        out.contains("\"vals\":[\"10:31\",\"30:91\",\"40:121\"],\"after\":\"undefined\""),
        "got {out}"
    );
    assert!(
        out.contains("\"vals\":[\"10:31\",\"30:91\",\"40:121\",\"50:151\"]"),
        "got {out}"
    );
}

#[test]
fn sec_b15_sync_generator_for_let_for_of_for_in_while_closures_and_yield() {
    let src = r#"
        function* allLoopsGen(seed) {
            const fns = [];
            for (let i = 0; i < 4; i++) {
                let v = i + seed;
                fns.push(() => "F:" + i + ":" + v);
                if (i === 1) continue;
                const sent = yield v;
                v += sent;
            }
            for (const x of [10, 20, 30]) {
                fns.push(() => "O:" + x);
                if (x === 20) break;
                yield x;
            }
            const obj = { a: 1, b: 2, c: 3 };
            for (const k in obj) {
                fns.push(() => "I:" + k + "=" + obj[k]);
                if (k === "b") continue;
                yield k;
            }
            let w = 0;
            while (w < 2) {
                const cur = w++;
                fns.push(() => "W:" + cur);
                yield cur;
            }
            let clean;
            const tail = yield "TAIL";
            return {
                cleanType: typeof clean,
                tail,
                closures: fns.map((f) => f()),
            };
        }

        const results = [];
        for (let r = 0; r < 6; r++) {
            const g = allLoopsGen(r);
            const yielded = [];
            let step = g.next();
            let k = 1;
            while (!step.done) {
                yielded.push(step.value);
                step = g.next(k * 10);
                k++;
            }
            results.push({ yielded, ret: step.value });
        }
        JSON.stringify(results[5]);
    "#;
    let (out, compiled) = eval_sync_gen_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    // r=5: for(i=0..3) yields 5(sent 10->15), skips 1, yields 7(sent 20->27), yields 8(sent 30->38)
    // for..of yields 10, breaks at 20
    // for..in yields "a", skips "b", yields "c"
    // while yields 0, 1
    // tail yields "TAIL", receives 90
    assert!(
        out.contains("\"yielded\":[5,7,8,10,\"a\",\"c\",0,1,\"TAIL\"]"),
        "got {out}"
    );
    assert!(
        out.contains("\"cleanType\":\"undefined\",\"tail\":90"),
        "got {out}"
    );
    assert!(
        out.contains("\"F:0:15\",\"F:1:6\",\"F:2:27\",\"F:3:38\",\"O:10\",\"O:20\",\"I:a=1\",\"I:b=2\",\"I:c=3\",\"W:0\",\"W:1\""),
        "got {out}"
    );
}

#[test]
fn sec_b16_sync_generator_nested_loops_labeled_break_continue_and_custom_iter_return() {
    let src = r#"
        function makeIter(log) {
            return {
                [Symbol.iterator]() {
                    let n = 0;
                    return {
                        next() {
                            n++;
                            if (n <= 5) return { value: n, done: false };
                            return { value: undefined, done: true };
                        },
                        return() {
                            log.push("iter_closed_at_" + n);
                            return { value: undefined, done: true };
                        },
                    };
                },
            };
        }

        function* nestedGen(log, mode) {
            outer: for (let i = 0; i < 3; i++) {
                for (const x of makeIter(log)) {
                    yield `${i}:${x}`;
                    if (mode === "continue" && i === 0 && x === 2) continue outer;
                    if (mode === "break" && i === 1 && x === 3) break outer;
                }
            }
            return "END_" + mode;
        }

        const out = [];
        for (let r = 0; r < 5; r++) {
            const log1 = [];
            const seq1 = [];
            for (const v of nestedGen(log1, "continue")) seq1.push(v);

            const log2 = [];
            const seq2 = [];
            for (const v of nestedGen(log2, "break")) seq2.push(v);

            const log3 = [];
            const g3 = nestedGen(log3, "external_return");
            const first = g3.next().value;
            const ret = g3.return("FORCE");

            out.push({
                s1Len: seq1.length,
                log1,
                s2Len: seq2.length,
                log2,
                ext: [first, ret.value, ret.done, log3],
            });
        }
        JSON.stringify(out[4]);
    "#;
    let (out, compiled) = eval_sync_gen_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(
        out.contains("\"s1Len\":12,\"log1\":[\"iter_closed_at_2\"],\"s2Len\":8,\"log2\":[\"iter_closed_at_3\"],\"ext\":[\"0:1\",\"FORCE\",true,[\"iter_closed_at_1\"]]"),
        "got {out}"
    );
}

#[test]
fn sec_b17_async_await_free_fast_for_of_followed_by_await_inside_for_of_same_fn() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function hybridForOf(seed) {
            // Phase 1: await-free fast zero-alloc array for..of (80 elems)
            const arr = [];
            for (let i = 0; i < 80; i++) arr.push(i + seed);
            let fastSum = 0;
            for (const x of arr) {
                fastSum += x;
            }

            // Suspension boundary
            const factor = await tick(2);

            // Phase 2: await-inside for..of (heap-materialized iterator + closures)
            const fns = [];
            let slowSum = 0;
            for (const x of [10, 20, 30, 40]) {
                const v = await tick(x * factor);
                fns.push(() => `${x}->${v}`);
                slowSum += v;
            }

            // Phase 3: await-free fast ASCII string for..of AFTER awaits!
            let asciiSum = 0;
            for (const ch of "ABCDEFGH") {
                asciiSum += ch.charCodeAt(0);
            }

            // Phase 4: uninitialized `let` register reuse after all iterators finished
            let post;
            {
                let clean;
                const d = await tick(asciiSum);
                post = [typeof clean, d];
                clean = -1;
            }
            return { fastSum, slowSum, fns: fns.map((f) => f()), post };
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let s = 0; s < 5; s++) out.push(await hybridForOf(s));
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    // s=0: sum(0..79) = 79*80/2 = 3160; slowSum = (10+20+30+40)*2 = 200; asciiSum = 65+66+67+68+69+70+71+72 = 548
    assert!(
        out.contains("\"fastSum\":3160,\"slowSum\":200,\"fns\":[\"10->20\",\"20->40\",\"30->60\",\"40->80\"],\"post\":[\"undefined\",548]"),
        "got {out}"
    );
}

#[test]
fn sec_b18_for_let_complex_update_expression_with_await_and_closure() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function awaitInHeaderAndUpdate(seed) {
            const fns = [];
            for (
                let i = 0, acc = seed;
                await tick(i < 5);
                i = await tick(i + 1), acc += i
            ) {
                fns.push(() => `${i}:${acc}`);
            }
            return fns.map((f) => f());
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let s = 1; s <= 5; s++) out.push(await awaitInHeaderAndUpdate(s));
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(
        out.starts_with("[[\"0:1\",\"1:2\",\"2:4\",\"3:7\",\"4:11\"]"),
        "got {out}"
    );
}

#[test]
fn sec_b19_for_of_destructuring_nested_defaults_rest_with_await_and_closures() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function deepDestructForOf(records) {
            const fns = [];
            for (const { id, meta: { tag = "none" } = {}, nums: [first, ...rest] } of records) {
                if (id === "skip") continue;
                const sumRest = await tick(rest.reduce((a, b) => a + b, 0));
                fns.push(() => `${id}|${tag}|${first}|${sumRest}|${rest.length}`);
            }
            let after;
            {
                let slot;
                const ok = await tick(fns.length);
                after = [typeof slot, ok];
                slot = "x";
            }
            return { items: fns.map((f) => f()), after };
        }

        globalThis.__out = "pending";
        (async () => {
            const recs = [
                { id: "r1", meta: { tag: "vip" }, nums: [10, 1, 2, 3] },
                { id: "skip", meta: { tag: "bad" }, nums: [99] },
                { id: "r2", nums: [20, 4, 5] },
                { id: "r3", meta: {}, nums: [30] },
            ];
            const out = [];
            for (let i = 0; i < 5; i++) out.push(await deepDestructForOf(recs));
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(
        out.contains("\"items\":[\"r1|vip|10|6|3\",\"r2|none|20|9|2\",\"r3|none|30|0|0\"],\"after\":[\"undefined\",3]"),
        "got {out}"
    );
}

#[test]
fn sec_b20_sync_gen_and_async_interleaved_loop_stress_multiple_rounds() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        function* matrixGen(seed) {
            const genClosures = [];
            for (let r = 0; r < 3; r++) {
                let c = 0;
                while (c < 3) {
                    const cell = seed * 100 + r * 10 + c;
                    genClosures.push(() => cell);
                    yield cell;
                    c++;
                }
            }
            yield genClosures.reduce((acc, f) => acc + f(), 0);
        }

        async function consumeGen(seed) {
            const asyncClosures = [];
            let total = 0;
            for (const v of matrixGen(seed)) {
                const w = await tick(v + 1);
                asyncClosures.push(() => v + ":" + w);
                total += w;
            }
            {
                let clean;
                await tick(0);
                if (typeof clean !== "undefined") throw new Error("LEAK");
                clean = 0;
            }
            return {
                seed,
                total,
                count: asyncClosures.length,
                first: asyncClosures[0](),
                last: asyncClosures[asyncClosures.length - 1](),
            };
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let s = 1; s <= 8; s++) out.push(await consumeGen(s));
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 2, "expected both sync gen & async consumer compiled, got {compiled}");
    // seed=1: cells are 100,101,102, 110,111,112, 120,121,122 -> sum = 9*100 + 3*(0+10+20) + 3*(0+1+2) = 900+90+9 = 999
    // last yielded is 999; total = (999 + 999) + 10 = 2008!
    assert!(
        out.contains("\"seed\":1,\"total\":2008,\"count\":10,\"first\":\"100:101\",\"last\":\"999:1000\""),
        "got {out}"
    );
}

// ============================================================================
// SECTION C (20 tests): Concurrency, Re-entrancy, Combinators, Thenables &
// GC Pressure on the SAME Compiled Gen JIT `async` Function
// ============================================================================

#[test]
fn sec_c01_promise_all_10_concurrent_same_chunk_interleaved_delays() {
    let src = r#"
        function ticks(n, v) {
            let p = Promise.resolve();
            for (let i = 0; i < n; i++) p = p.then(() => {});
            return p.then(() => v);
        }

        const delays = [1, 3, 2, 5, 1, 2, 5, 3, 1, 2];

        async function concurrentWorker10(id) {
            let own = id * 100;
            const getOwn = () => own;
            let branchFn = null;

            if (id % 2 === 0) {
                const secret = await ticks(delays[id], "EVEN_" + id);
                branchFn = () => secret + ":" + own;
                own += await ticks(delays[(id + 3) % 10], 7);
            } else {
                const secret = await ticks(delays[id], "ODD_" + id);
                branchFn = () => secret + ":" + own;
                own += await ticks(delays[(id + 5) % 10], 11);
            }

            // Reused uninitialized slot across another staggered await
            let reused;
            const extra = await ticks((id % 3) + 1, id + 1);
            if (typeof reused !== "undefined") throw new Error("LEAK_" + id);
            reused = extra * 10;
            own += reused;

            return { id, own: getOwn(), branch: branchFn(), reused };
        }

        globalThis.__out = "pending";
        (async () => {
            const tasks = [];
            for (let i = 0; i < 10; i++) tasks.push(concurrentWorker10(i));
            const res = await Promise.all(tasks);
            globalThis.__out = JSON.stringify(res);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    // id=0: own=0+7+10=17; id=9: own=900+11+100=1011
    assert!(
        out.contains("\"id\":0,\"own\":17,\"branch\":\"EVEN_0:17\",\"reused\":10"),
        "got {out}"
    );
    assert!(
        out.contains("\"id\":9,\"own\":1011,\"branch\":\"ODD_9:1011\",\"reused\":100"),
        "got {out}"
    );
}

#[test]
fn sec_c02_promise_all_20_concurrent_same_chunk_closure_mutation_isolation() {
    let src = r#"
        function ticks(n, v) {
            let p = Promise.resolve();
            for (let i = 0; i < n; i++) p = p.then(() => {});
            return p.then(() => v);
        }

        const registry = [];

        async function isolatedWorker20(id) {
            let state = id * 10;
            let closedReader = null;
            {
                const token = await ticks((id % 5) + 1, "TOK_" + id);
                closedReader = () => token + "/" + state;
                registry.push({ id, readClosed: closedReader, readOpen: () => state });
                await ticks(((19 - id) % 4) + 1, 0);
            }
            {
                let slotA;
                let slotB;
                const d = await ticks((id % 3) + 1, id + 5);
                if (typeof slotA !== "undefined" || typeof slotB !== "undefined") {
                    throw new Error("SLOT_CORRUPT_" + id);
                }
                slotA = "A_" + id;
                slotB = d;
                state += slotB;
            }
            return `${id}:${state}:${closedReader()}`;
        }

        globalThis.__out = "pending";
        (async () => {
            const promises = [];
            for (let i = 0; i < 20; i++) promises.push(isolatedWorker20(i));
            const results = await Promise.all(promises);
            // Verify EVERY registered closure matches its exact owner after all 20 settled!
            let mismatches = 0;
            for (const entry of registry) {
                const expectedState = entry.id * 10 + (entry.id + 5);
                if (entry.readOpen() !== expectedState) mismatches++;
                if (entry.readClosed() !== `TOK_${entry.id}/${expectedState}`) mismatches++;
            }
            globalThis.__out = JSON.stringify({
                len: results.length,
                regLen: registry.length,
                mismatches,
                first: results[0],
                last: results[19],
            });
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert_eq!(
        out,
        "{\"len\":20,\"regLen\":20,\"mismatches\":0,\"first\":\"0:5:TOK_0/5\",\"last\":\"19:214:TOK_19/214\"}"
    );
}

#[test]
fn sec_c03_promise_all_50_concurrent_same_chunk_high_fanout_torture() {
    let src = r#"
        function ticks(n, v) {
            let p = Promise.resolve();
            for (let i = 0; i < n; i++) p = p.then(() => {});
            return p.then(() => v);
        }

        async function fanout50(id) {
            const d1 = ((id * 7) % 5) + 1;
            const d2 = ((id * 3) % 4) + 1;
            let fn1 = null;
            {
                const a = await ticks(d1, id * 2);
                const b = await ticks(d2, id * 3);
                fn1 = () => a + b;
            }
            let sum = 0;
            for (const x of [1, 2, 3, 4]) {
                sum += await ticks(1, x + id);
            }
            let reused;
            const check = await ticks(1, typeof reused);
            reused = sum;
            return { id, f: fn1(), sum, check };
        }

        globalThis.__out = "pending";
        (async () => {
            const ps = [];
            for (let i = 0; i < 50; i++) ps.push(fanout50(i));
            const res = await Promise.all(ps);
            const badCheck = res.filter((r) => r.check !== "undefined").length;
            const totalF = res.reduce((acc, r) => acc + r.f, 0);
            const totalSum = res.reduce((acc, r) => acc + r.sum, 0);
            globalThis.__out = JSON.stringify({
                count: res.length,
                badCheck,
                totalF,
                totalSum,
                r0: res[0],
                r49: res[49],
            });
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    // sum(0..49) = 49*50/2 = 1225; totalF = 5 * 1225 = 6125;
    // sum per id = 10 + 4*id -> totalSum = 50*10 + 4*1225 = 500 + 4900 = 5400!
    assert_eq!(
        out,
        "{\"count\":50,\"badCheck\":0,\"totalF\":6125,\"totalSum\":5400,\"r0\":{\"id\":0,\"f\":0,\"sum\":10,\"check\":\"undefined\"},\"r49\":{\"id\":49,\"f\":245,\"sum\":206,\"check\":\"undefined\"}}"
    );
}

#[test]
fn sec_c04_direct_async_recursion_fibonacci_and_binary_tree_depth_8() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function asyncFib(n) {
            let fn = null;
            {
                const captured = await tick(n);
                fn = () => captured;
            }
            if (fn() <= 1) return fn();
            let clean;
            const [a, b] = await Promise.all([asyncFib(n - 1), asyncFib(n - 2)]);
            if (typeof clean !== "undefined") throw new Error("FIB_LEAK");
            clean = a + b;
            return clean;
        }

        async function asyncTreeCount(depth) {
            if (depth <= 0) return 0;
            let readDepth = null;
            {
                const d = await tick(depth);
                readDepth = () => d;
            }
            if (readDepth() === 1) return 1;
            let slot;
            const left = await asyncTreeCount(depth - 1);
            const right = await asyncTreeCount(depth - 1);
            if (typeof slot !== "undefined") throw new Error("TREE_LEAK");
            slot = 1 + left + right;
            return slot;
        }

        globalThis.__out = "pending";
        (async () => {
            const fib8 = await asyncFib(8);
            const fib9 = await asyncFib(9);
            const tree8 = await asyncTreeCount(8);
            globalThis.__out = JSON.stringify({ fib8, fib9, tree8 });
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 2, "expected both recursive async fns compiled, got {compiled}");
    assert_eq!(out, "{\"fib8\":21,\"fib9\":34,\"tree8\":255}");
}

#[test]
fn sec_c05_mutual_async_recursion_ping_pong_with_closures_and_blocks() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function ping(n, tag) {
            let reader = null;
            {
                const p = await tick("P" + n);
                reader = () => `${tag}:${p}`;
            }
            if (n <= 0) return [reader()];
            let clean;
            const rest = await pong(n - 1, tag);
            if (typeof clean !== "undefined") throw new Error("PING_LEAK");
            clean = reader();
            rest.push(clean);
            return rest;
        }

        async function pong(n, tag) {
            let reader = null;
            {
                const q = await tick("Q" + n);
                reader = () => `${tag}:${q}`;
            }
            if (n <= 0) return [reader()];
            let clean;
            const rest = await ping(n - 1, tag);
            if (typeof clean !== "undefined") throw new Error("PONG_LEAK");
            clean = reader();
            rest.push(clean);
            return rest;
        }

        globalThis.__out = "pending";
        (async () => {
            const tasks = [];
            for (let i = 0; i < 6; i++) tasks.push(ping(12, "T" + i));
            const all = await Promise.all(tasks);
            globalThis.__out = JSON.stringify({
                count: all.length,
                len0: all[0].length,
                head0: all[0][0],
                tail0: all[0][all[0].length - 1],
                tail5: all[5][all[5].length - 1],
            });
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 2, "expected both ping & pong compiled, got {compiled}");
    // ping(12)->pong(11)->...->ping(0): 13 entries total; base is ping(0)="T0:P0", last pushed is "T0:P12"
    assert_eq!(
        out,
        "{\"count\":6,\"len0\":13,\"head0\":\"T0:P0\",\"tail0\":\"T0:P12\",\"tail5\":\"T5:P12\"}"
    );
}

#[test]
fn sec_c06_promise_all_settled_mixed_fulfill_and_reject_with_shared_and_local_state() {
    let src = r#"
        function ticks(n, v) {
            let p = Promise.resolve();
            for (let i = 0; i < n; i++) p = p.then(() => {});
            return p.then(() => v);
        }

        let sharedCount = 0;

        async function maybeFail(id) {
            let fn = null;
            {
                const label = await ticks((id % 3) + 1, "JOB_" + id);
                fn = () => label;
            }
            sharedCount++;
            if (id % 2 === 1) {
                await ticks(1, 0);
                throw new Error("FAIL_" + fn());
            }
            let reused;
            const bonus = await ticks(2, id * 10);
            if (typeof reused !== "undefined") throw new Error("LEAK");
            reused = bonus;
            return fn() + "=" + reused;
        }

        globalThis.__out = "pending";
        (async () => {
            const ps = [];
            for (let i = 0; i < 12; i++) ps.push(maybeFail(i));
            const settled = await Promise.allSettled(ps);
            const summary = settled.map((s) =>
                s.status === "fulfilled"
                    ? "OK:" + s.value
                    : "ERR:" + s.reason.message
            );
            globalThis.__out = JSON.stringify({ sharedCount, summary });
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(out.contains("\"sharedCount\":12"), "got {out}");
    assert!(
        out.contains("\"OK:JOB_0=0\",\"ERR:FAIL_JOB_1\",\"OK:JOB_2=20\",\"ERR:FAIL_JOB_3\""),
        "got {out}"
    );
    assert!(
        out.contains("\"OK:JOB_10=100\",\"ERR:FAIL_JOB_11\""),
        "got {out}"
    );
}

#[test]
fn sec_c07_promise_race_winner_and_losers_continue_cleanly_without_corruption() {
    let src = r#"
        function ticks(n, v) {
            let p = Promise.resolve();
            for (let i = 0; i < n; i++) p = p.then(() => {});
            return p.then(() => v);
        }

        const finished = [];

        async function racer(name, delay) {
            let fn = null;
            {
                const id = await ticks(delay, name);
                fn = () => id + "@" + delay;
            }
            let slot;
            const v = await ticks(1, delay * 10);
            if (typeof slot !== "undefined") throw new Error("LEAK_" + name);
            slot = fn() + "=" + v;
            finished.push(slot);
            return slot;
        }

        globalThis.__out = "pending";
        (async () => {
            const winners = [];
            for (let r = 0; r < 3; r++) {
                const pA = racer("slow_" + r, 5);
                const pB = racer("fast_" + r, 1);
                const pC = racer("mid_" + r, 3);
                const w = await Promise.race([pA, pB, pC]);
                winners.push(w);
                await Promise.all([pA, pB, pC]);
            }
            globalThis.__out = JSON.stringify({ winners, finishedCount: finished.length, last: finished[finished.length - 1] });
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert_eq!(
        out,
        "{\"winners\":[\"fast_0@1=10\",\"fast_1@1=10\",\"fast_2@1=10\"],\"finishedCount\":9,\"last\":\"slow_2@5=50\"}"
    );
}

#[test]
fn sec_c08_promise_any_first_fulfill_and_all_rejected_aggregate_error() {
    let src = r#"
        function ticks(n, v) {
            let p = Promise.resolve();
            for (let i = 0; i < n; i++) p = p.then(() => {});
            return p.then(() => v);
        }

        async function task(name, delay, ok) {
            let tagFn = null;
            {
                const t = await ticks(delay, name);
                tagFn = () => t;
            }
            if (!ok) throw new Error("REJ_" + tagFn());
            return "WIN_" + tagFn();
        }

        async function runAnyCases(round) {
            const win = await Promise.any([
                task("a" + round, 1, false),
                task("b" + round, 2, false),
                task("c" + round, 3, true),
                task("d" + round, 5, true),
            ]);

            let aggInfo = "none";
            try {
                await Promise.any([
                    task("x" + round, 1, false),
                    task("y" + round, 2, false),
                    task("z" + round, 1, false),
                ]);
            } catch (e) {
                aggInfo = [
                    e instanceof AggregateError,
                    e.name,
                    e.errors.length,
                    e.errors.map((x) => x.message).join(","),
                ].join("|");
            }
            return { win, aggInfo };
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let r = 0; r < 4; r++) out.push(await runAnyCases(r));
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 2, "compiled={compiled}");
    assert!(
        out.contains("\"win\":\"WIN_c0\",\"aggInfo\":\"true|AggregateError|3|REJ_x0,REJ_y0,REJ_z0\""),
        "got {out}"
    );
    assert!(
        out.contains("\"win\":\"WIN_c3\",\"aggInfo\":\"true|AggregateError|3|REJ_x3,REJ_y3,REJ_z3\""),
        "got {out}"
    );
}

#[test]
fn sec_c09_interleaved_all_allsettled_race_any_orchestrator() {
    let src = r#"
        function ticks(n, v) {
            let p = Promise.resolve();
            for (let i = 0; i < n; i++) p = p.then(() => {});
            return p.then(() => v);
        }

        async function step(tag, delay, val, shouldFail) {
            let capture = null;
            {
                const s = await ticks(delay, tag);
                capture = () => s;
            }
            if (shouldFail) throw new Error("E_" + capture());
            const v = await ticks(1, val);
            return capture() + ":" + v;
        }

        async function orchestrate(round) {
            const shared = new Map();
            // Stage 1: Promise.all
            const s1 = await Promise.all([
                step("A", 2, round + 1, false),
                step("B", 1, round + 2, false),
            ]);
            shared.set("s1", s1.join(","));

            // Stage 2: Promise.allSettled
            const s2 = await Promise.allSettled([
                step("C", 1, round + 3, true),
                step("D", 2, round + 4, false),
            ]);
            shared.set("s2", s2.map((x) => x.status).join(","));

            // Stage 3: Promise.race
            const pSlow = step("SLOW", 4, 99, false);
            const pFast = step("FAST", 1, round + 5, false);
            const s3 = await Promise.race([pSlow, pFast]);
            await pSlow;
            shared.set("s3", s3);

            // Stage 4: Promise.any
            const s4 = await Promise.any([
                step("F1", 1, 0, true),
                step("OK1", 2, round + 6, false),
            ]);
            shared.set("s4", s4);

            return [shared.get("s1"), shared.get("s2"), shared.get("s3"), shared.get("s4")].join(" | ");
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let r = 0; r < 4; r++) out.push(await orchestrate(r));
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 2, "compiled={compiled}");
    assert!(
        out.contains("\"A:1,B:2 | rejected,fulfilled | FAST:5 | OK1:6\""),
        "got {out}"
    );
    assert!(
        out.contains("\"A:4,B:5 | rejected,fulfilled | FAST:8 | OK1:9\""),
        "got {out}"
    );
}

#[test]
fn sec_c10_array_map_async_parallel_and_reduce_async_sequential_pipeline() {
    let src = r#"
        function ticks(n, v) {
            let p = Promise.resolve();
            for (let i = 0; i < n; i++) p = p.then(() => {});
            return p.then(() => v);
        }

        async function runPipelines(round) {
            const nums = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
            const parOrder = [];
            const parRes = await Promise.all(
                nums.map(async (x, idx) => {
                    let fn = null;
                    {
                        const v = await ticks((12 - x) % 4 + 1, x * 2 + round);
                        fn = () => `${idx}:${v}`;
                    }
                    let clean;
                    const y = await ticks(1, x);
                    if (typeof clean !== "undefined") throw new Error("MAP_LEAK");
                    clean = fn();
                    parOrder.push(x);
                    return y + x + round;
                })
            );

            const seqOrder = [];
            const seqSum = await nums.reduce(async (accP, x) => {
                const acc = await accP;
                let snapFn = null;
                {
                    const v = await ticks(1, x * 3);
                    snapFn = () => v;
                }
                seqOrder.push(x);
                return acc + snapFn();
            }, Promise.resolve(round));

            return {
                parSum: parRes.reduce((a, b) => a + b, 0),
                parLen: parOrder.length,
                seqSum,
                seqOrdered: seqOrder.join(",") === "1,2,3,4,5,6,7,8,9,10,11,12",
            };
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let r = 0; r < 4; r++) out.push(await runPipelines(r));
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 2, "compiled={compiled}");
    // sum(1..12)=78; r=0: parSum=2*78=156; seqSum=3*78=234
    assert!(
        out.contains("\"parSum\":156,\"parLen\":12,\"seqSum\":234,\"seqOrdered\":true"),
        "got {out}"
    );
}

#[test]
fn sec_c11_custom_thenables_resolve_reject_nested_promise_and_multi_call_guard() {
    let src = r#"
        async function testThenables(round) {
            const log = [];
            // 1. Custom async thenable
            const t1 = {
                then(resolve) {
                    Promise.resolve().then(() => resolve("T1_" + round));
                },
            };
            const r1 = await t1;
            log.push(r1);

            // 2. Multi-settle thenable (second resolve & reject MUST be ignored!)
            const t2 = {
                then(resolve, reject) {
                    resolve("FIRST_" + round);
                    resolve("SECOND_IGNORED");
                    reject(new Error("REJECT_IGNORED"));
                },
            };
            const r2 = await t2;
            log.push(r2);

            // 3. Nested thenable -> Promise -> thenable unwrapping
            const t3 = {
                then(resolve) {
                    resolve(
                        Promise.resolve({
                            then(res2) {
                                Promise.resolve().then(() => res2(round * 10 + 7));
                            },
                        })
                    );
                },
            };
            const r3 = await t3;
            log.push("NESTED:" + r3);

            // 4. Rejecting thenable
            const t4 = {
                then(_resolve, reject) {
                    Promise.resolve().then(() => reject("CUSTOM_REJ_" + round));
                },
            };
            try {
                await t4;
                log.push("UNREACHABLE");
            } catch (e) {
                log.push("CAUGHT:" + e);
            }
            return log.join("|");
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let r = 0; r < 5; r++) out.push(await testThenables(r));
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(
        out.contains("\"T1_0|FIRST_0|NESTED:7|CAUGHT:CUSTOM_REJ_0\""),
        "got {out}"
    );
    assert!(
        out.contains("\"T1_4|FIRST_4|NESTED:47|CAUGHT:CUSTOM_REJ_4\""),
        "got {out}"
    );
}

#[test]
fn sec_c12_thenable_throwing_getter_and_throwing_then_method() {
    let src = r#"
        async function badThenables(round) {
            let saved = null;
            {
                const seed = await Promise.resolve("S" + round);
                saved = () => seed;
            }
            const res = [];

            // 1. Getter `.then` throws synchronously -> await rejects!
            const badGetter = {
                get then() {
                    throw new TypeError("GETTER_BOOM_" + round);
                },
            };
            try {
                await badGetter;
                res.push("BAD1");
            } catch (e) {
                res.push(e.name + ":" + e.message);
            }

            // 2. `.then()` method throws synchronously before resolving -> await rejects!
            const badMethod = {
                then() {
                    throw new RangeError("METHOD_BOOM_" + round);
                },
            };
            try {
                await badMethod;
                res.push("BAD2");
            } catch (e) {
                res.push(e.name + ":" + e.message);
            }

            // 3. `.then()` resolves then throws -> resolution wins!
            const resolveThenThrow = {
                then(resolve) {
                    resolve("RESOLVED_" + round);
                    throw new Error("IGNORED_AFTER_RESOLVE");
                },
            };
            res.push(await resolveThenThrow);

            // 4. Sibling uninit let reuse after exception paths
            let clean;
            await Promise.resolve(0);
            res.push("clean=" + typeof clean);
            res.push("saved=" + saved());
            return res.join("|");
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let r = 0; r < 5; r++) out.push(await badThenables(r));
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(
        out.contains("\"TypeError:GETTER_BOOM_0|RangeError:METHOD_BOOM_0|RESOLVED_0|clean=undefined|saved=S0\""),
        "got {out}"
    );
    assert!(
        out.contains("\"TypeError:GETTER_BOOM_4|RangeError:METHOD_BOOM_4|RESOLVED_4|clean=undefined|saved=S4\""),
        "got {out}"
    );
}

#[test]
fn sec_c13_await_primitives_int_f64_string_null_undef_bigint_symbol_plain_obj() {
    let src = r#"
        async function awaitAllPrimitives(n) {
            const vInt = await (42 + n);
            const vF64 = await (3.125 + n * 0.5);
            const vNeg0 = await (-0);
            const vNaN = await NaN;
            const vStr = await ("hello_" + n);
            const vEmpty = await "";
            const vTrue = await true;
            const vFalse = await false;
            const vNull = await null;
            const vUndef = await undefined;
            const vBig = await (9007199254740993n + BigInt(n));
            const sym = Symbol("k" + n);
            const vSym = await sym;
            const plain = { x: n, y: "plain" };
            const vPlain = await plain;
            const nonFnThen = { then: 123, ok: true };
            const vNonFn = await nonFnThen;

            return {
                vInt,
                vF64,
                isNeg0: Object.is(vNeg0, -0),
                isNaN: Number.isNaN(vNaN),
                vStr,
                vEmpty,
                vTrue,
                vFalse,
                vNull,
                vUndef: typeof vUndef,
                vBig: vBig.toString(),
                sameSym: vSym === sym,
                samePlain: vPlain === plain,
                sameNonFn: vNonFn === nonFnThen && vNonFn.then === 123,
            };
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let i = 0; i < 6; i++) out.push(await awaitAllPrimitives(i));
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(
        out.contains("\"vInt\":42,\"vF64\":3.125,\"isNeg0\":true,\"isNaN\":true,\"vStr\":\"hello_0\",\"vEmpty\":\"\",\"vTrue\":true,\"vFalse\":false,\"vNull\":null,\"vUndef\":\"undefined\",\"vBig\":\"9007199254740993\",\"sameSym\":true,\"samePlain\":true,\"sameNonFn\":true"),
        "got {out}"
    );
}

#[test]
fn sec_c14_gc_torture_3500_allocs_between_awaits_10_concurrent_open_and_closed_upvalues() {
    let src = r#"
        function deferred() {
            let resolve;
            const promise = new Promise((r) => { resolve = r; });
            return { promise, resolve };
        }

        const gates = [];

        async function suspendedWorker(id) {
            let openVal = "OPEN_" + id;
            let openCount = id * 10;
            const readOpen = () => openVal + ":" + openCount;
            let closedFn = null;
            {
                const closedObj = { k: "CLOSED_" + id, arr: [id, id + 1, id + 2] };
                closedFn = () => closedObj.k + ":" + closedObj.arr.join(",");
                await Promise.resolve();
            }
            // Suspend at external gate while holding BOTH open & closed upvalues!
            const gate = deferred();
            gates.push(gate);
            const resumedPayload = await gate.promise;
            openVal = openVal + "_" + resumedPayload;
            openCount += 100;

            let clean;
            const tail = await Promise.resolve(id + 1);
            if (typeof clean !== "undefined") throw new Error("GC_LEAK_" + id);
            clean = tail;

            return {
                id,
                open: readOpen(),
                closed: closedFn(),
                clean,
            };
        }

        globalThis.__out = "pending";
        (async () => {
            const workers = [];
            for (let i = 0; i < 10; i++) workers.push(suspendedWorker(i));
            // Let all 10 reach their gate suspension point
            await Promise.resolve();
            await Promise.resolve();

            // Allocate 3,500+ objects, strings, arrays & closures to trigger dozens of GC cycles!
            let churn = 0;
            for (let i = 0; i < 3600; i++) {
                const tmpObj = { i, s: "gc_payload_string_" + i + "_end", xs: [i, i + 1] };
                const tmpFn = () => tmpObj.xs[0] + tmpObj.s.length;
                churn += tmpFn() & 1;
            }

            // Resume all 10 suspended workers in reverse order!
            for (let i = gates.length - 1; i >= 0; i--) {
                gates[i].resolve("G" + i);
            }
            const res = await Promise.all(workers);
            globalThis.__out = JSON.stringify({
                gatesLen: gates.length,
                churnPos: churn > 0,
                first: res[0],
                last: res[9],
            });
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled, gc_runs) = eval_async_parity_gc(src, 128);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(gc_runs > 0, "expected multiple GC runs during suspension, got {gc_runs}");
    assert!(
        out.contains("\"gatesLen\":10,\"churnPos\":true"),
        "got {out}"
    );
    assert!(
        out.contains("\"id\":0,\"open\":\"OPEN_0_G0:100\",\"closed\":\"CLOSED_0:0,1,2\",\"clean\":1"),
        "got {out}"
    );
    assert!(
        out.contains("\"id\":9,\"open\":\"OPEN_9_G9:190\",\"closed\":\"CLOSED_9:9,10,11\",\"clean\":10"),
        "got {out}"
    );
}

#[test]
fn sec_c15_gc_torture_nested_async_recursion_with_string_and_closure_churn() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function gcRec(depth, prefix) {
            let live = prefix + "_d" + depth;
            const fns = [];
            for (let i = 0; i < 400; i++) {
                const s = "churn_" + depth + "_" + i;
                if (i === 0 || i === 399) {
                    fns.push(() => s + ":" + live);
                }
            }
            const step = await tick(depth);
            if (depth <= 1) {
                return [fns[0](), fns[1](), step].join("|");
            }
            let reused;
            const child = await gcRec(depth - 1, prefix);
            if (typeof reused !== "undefined") throw new Error("GC_REC_LEAK");
            reused = fns[1]();
            return step + ">" + child.length + ">" + reused;
        }

        globalThis.__out = "pending";
        (async () => {
            const res = await Promise.all([gcRec(7, "A"), gcRec(7, "B")]);
            globalThis.__out = JSON.stringify(res);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled, gc_runs) = eval_async_parity_gc(src, 96);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(gc_runs > 0, "expected GC runs during recursive churn, got {gc_runs}");
    assert!(out.contains("churn_7_399:A_d7"), "got {out}");
    assert!(out.contains("churn_7_399:B_d7"), "got {out}");
}

#[test]
fn sec_c16_async_reentrancy_calling_same_fn_from_inside_await_callback() {
    let src = r#"
        const trace = [];

        async function reentrantFn(depth) {
            let local = "D" + depth;
            const reader = () => local;
            trace.push("enter:" + depth);

            // Custom thenable synchronously re-enters `reentrantFn(depth - 1)` inside `.then()`!
            const childPromise = await {
                then(resolve) {
                    if (depth > 0) {
                        const sub = reentrantFn(depth - 1);
                        resolve(sub);
                    } else {
                        resolve("LEAF");
                    }
                },
            };

            let clean;
            const fin = await Promise.resolve(reader() + "(" + childPromise + ")");
            if (typeof clean !== "undefined") throw new Error("REENT_LEAK");
            clean = fin;
            trace.push("exit:" + depth);
            return clean;
        }

        globalThis.__out = "pending";
        (async () => {
            const r1 = await reentrantFn(5);
            const r2 = await reentrantFn(3);
            globalThis.__out = JSON.stringify({ r1, r2, traceLen: trace.length });
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert_eq!(
        out,
        "{\"r1\":\"D5(D4(D3(D2(D1(D0(LEAF))))))\",\"r2\":\"D3(D2(D1(D0(LEAF))))\",\"traceLen\":20}"
    );
}

#[test]
fn sec_c17_async_shared_closure_race_ordered_microtask_barrier() {
    let src = r#"
        function deferred() {
            let resolve;
            const promise = new Promise((r) => { resolve = r; });
            return { promise, resolve };
        }

        const b1 = [];
        const b2 = [];

        async function barrierTask(id) {
            let acc = id * 100;
            let closed1 = null;
            {
                const g1 = deferred();
                b1[id] = g1;
                const v1 = await g1.promise;
                closed1 = () => `B1_${id}_${v1}`;
                acc += v1;
            }
            let reused1;
            const g2 = deferred();
            b2[id] = g2;
            const v2 = await g2.promise;
            if (typeof reused1 !== "undefined") throw new Error("BARRIER_LEAK_" + id);
            reused1 = v2;
            acc += reused1;
            return `${id}:${acc}:${closed1()}`;
        }

        globalThis.__out = "pending";
        (async () => {
            const tasks = [];
            for (let i = 0; i < 8; i++) tasks.push(barrierTask(i));

            // Resume barrier 1 in REVERSE order: 7, 6, ..., 0
            for (let i = 7; i >= 0; i--) {
                b1[i].resolve(i + 1);
            }
            await Promise.resolve();
            await Promise.resolve();

            // Resume barrier 2 in ZIGZAG order: 0, 7, 1, 6, 2, 5, 3, 4
            const zigzag = [0, 7, 1, 6, 2, 5, 3, 4];
            for (let k = 0; k < zigzag.length; k++) {
                const idx = zigzag[k];
                b2[idx].resolve((k + 1) * 10);
            }
            const res = await Promise.all(tasks);
            globalThis.__out = JSON.stringify(res);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    // id=0: 0 + 1 + 10 = 11 -> "0:11:B1_0_1"
    // id=7: 700 + 8 + 20 = 728 -> "7:728:B1_7_8"
    // id=4: 400 + 5 + 80 = 485 -> "4:485:B1_4_5"
    assert!(out.contains("\"0:11:B1_0_1\""), "got {out}");
    assert!(out.contains("\"7:728:B1_7_8\""), "got {out}");
    assert!(out.contains("\"4:485:B1_4_5\""), "got {out}");
}

#[test]
fn sec_c18_async_closures_passed_across_concurrent_invocations() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function crossInvoke(id, peerFn) {
            let local = "L_" + id;
            const myReader = () => local;
            const myMutator = (suffix) => { local = local + suffix; return local; };

            const before = peerFn ? peerFn("_pre" + id) : "root";
            await tick(id);
            local = local + "_mid";
            const after = peerFn ? peerFn("_post" + id) : "root";

            if (id < 4) {
                const child = await crossInvoke(id + 1, myMutator);
                return { id, self: myReader(), before, after, child };
            }
            return { id, self: myReader(), before, after };
        }

        globalThis.__out = "pending";
        (async () => {
            const [r1, r2] = await Promise.all([crossInvoke(0, null), crossInvoke(0, null)]);
            globalThis.__out = JSON.stringify({ same: JSON.stringify(r1) === JSON.stringify(r2), r1 });
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(out.contains("\"same\":true"), "got {out}");
    assert!(out.contains("\"self\":\"L_0_mid_pre1_post1\""), "got {out}");
    assert!(out.contains("\"self\":\"L_4_mid\""), "got {out}");
}

#[test]
fn sec_c19_async_pipeline_fanout_fanin_diamond_dag() {
    let src = r#"
        function ticks(n, v) {
            let p = Promise.resolve();
            for (let i = 0; i < n; i++) p = p.then(() => {});
            return p.then(() => v);
        }

        async function dagNode(name, delay, inputs) {
            let snapFn = null;
            {
                const sum = await ticks(delay, inputs.reduce((a, b) => a + b, 0));
                snapFn = () => `${name}=${sum}`;
            }
            let reused;
            const val = await ticks(1, inputs.reduce((a, b) => a + b, 0) + name.length);
            if (typeof reused !== "undefined") throw new Error("DAG_LEAK_" + name);
            reused = val;
            return { tag: snapFn(), val: reused };
        }

        async function runDiamond(seed) {
            const root = await dagNode("root", 1, [seed]);
            const [bA, bB, bC] = await Promise.all([
                dagNode("bA", 3, [root.val, 10]),
                dagNode("bB", 1, [root.val, 20]),
                dagNode("bC", 2, [root.val, 30]),
            ]);
            const merge = await dagNode("merge", 1, [bA.val, bB.val, bC.val]);
            const [l1, l2] = await Promise.all([
                dagNode("l1", 2, [merge.val, 1]),
                dagNode("l2", 1, [merge.val, 2]),
            ]);
            const fin = await dagNode("fin", 1, [l1.val, l2.val]);
            return { fin: fin.val, tags: [root.tag, merge.tag, fin.tag] };
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let s = 1; s <= 5; s++) out.push(await runDiamond(s));
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 2, "compiled={compiled}");
    // seed=1: root=1+4=5; bA=15+2=17, bB=25+2=27, bC=35+2=37; merge=81+5=86; l1=87+2=89, l2=88+2=90; fin=179+3=182
    assert!(
        out.contains("\"fin\":182,\"tags\":[\"root=1\",\"merge=81\",\"fin=179\"]"),
        "got {out}"
    );
}

#[test]
fn sec_c20_async_self_warming_concurrent_burst_from_cold_to_hot() {
    let src = r#"
        function ticks(n, v) {
            let p = Promise.resolve();
            for (let i = 0; i < n; i++) p = p.then(() => {});
            return p.then(() => v);
        }

        // Cold function fired 16 times synchronously BEFORE any invocation settles!
        async function burstColdToHot(id) {
            let fn = null;
            {
                const a = await ticks((id % 4) + 1, id * 3);
                fn = () => a + 1;
                await ticks(1, 0);
            }
            let reused;
            const b = await ticks(1, id * 5);
            if (typeof reused !== "undefined") throw new Error("BURST_LEAK_" + id);
            reused = b;
            return fn() + reused;
        }

        globalThis.__out = "pending";
        (async () => {
            const ps = [];
            for (let i = 0; i < 16; i++) ps.push(burstColdToHot(i));
            const res = await Promise.all(ps);
            globalThis.__out = JSON.stringify(res);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    // result[i] = (3*i + 1) + 5*i = 8*i + 1
    assert_eq!(
        out,
        "[1,9,17,25,33,41,49,57,65,73,81,89,97,105,113,121]"
    );
}

// ============================================================================
// SECTION D (20 tests): `try / catch / finally` & Exceptions in `async` and
// `function*`
// ============================================================================

#[test]
fn sec_d01_try_captured_block_reject_catch_captured_e_await_finally_await() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));
        const rejectTick = (msg) =>
            new Promise((_, rej) => Promise.resolve().then(() => rej(new Error(msg))));

        async function fullTryCatchFinally(tag, shouldReject) {
            const log = [];
            let tryReader = null;
            let catchReader = null;
            let finReader = null;

            try {
                {
                    const secret = await tick("TRY_" + tag);
                    tryReader = () => secret;
                    log.push("in_try:" + secret);
                }
                if (shouldReject) {
                    await rejectTick("BOOM_" + tag);
                    log.push("UNREACHABLE");
                } else {
                    log.push("ok:" + (await tick(tag * 10)));
                }
            } catch (e) {
                catchReader = () => e.message;
                const extra = await tick("RECOVER_" + tag);
                log.push("in_catch:" + catchReader() + ":" + extra);
            } finally {
                const finVal = await tick("FIN_" + tag);
                finReader = () =>
                    finVal + "|" + tryReader() + "|" + (catchReader ? catchReader() : "no_err");
                log.push("in_fin:" + finVal);
            }

            let reused;
            const tail = await tick("AFTER_" + tag);
            if (typeof reused !== "undefined") throw new Error("D01_LEAK");
            reused = tail;
            return { log, fin: finReader(), reused };
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let i = 0; i < 6; i++) {
                out.push(await fullTryCatchFinally(i, i % 2 === 0));
            }
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(
        out.contains("\"log\":[\"in_try:TRY_0\",\"in_catch:BOOM_0:RECOVER_0\",\"in_fin:FIN_0\"],\"fin\":\"FIN_0|TRY_0|BOOM_0\",\"reused\":\"AFTER_0\""),
        "got {out}"
    );
    assert!(
        out.contains("\"log\":[\"in_try:TRY_1\",\"ok:10\",\"in_fin:FIN_1\"],\"fin\":\"FIN_1|TRY_1|no_err\",\"reused\":\"AFTER_1\""),
        "got {out}"
    );
}

#[test]
fn sec_d02_catch_destructuring_object_and_array_with_closure_await_and_reuse() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));
        const rejVal = (v) => new Promise((_, rej) => Promise.resolve().then(() => rej(v)));

        async function catchDestruct(mode, n) {
            let fnObj = null;
            let fnArr = null;
            try {
                await rejVal({ code: 400 + n, detail: { msg: "BAD_" + mode } });
            } catch ({ code, detail: { msg } }) {
                fnObj = () => `${code}:${msg}`;
                const extra = await tick(code + 1);
                if (extra !== 401 + n) throw new Error("MISMATCH");
            }

            try {
                await rejVal(["ARR_" + mode, n * 5]);
            } catch ([tag, num]) {
                fnArr = () => `${tag}=${num}`;
                await tick(num);
            }

            let reusedA;
            let reusedB;
            const post = await tick("OK_" + n);
            const types = typeof reusedA + "," + typeof reusedB;
            reusedA = "x";
            reusedB = "y";
            return { o: fnObj(), a: fnArr(), types, post };
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let i = 0; i < 6; i++) out.push(await catchDestruct("M" + i, i));
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(
        out.contains("\"o\":\"400:BAD_M0\",\"a\":\"ARR_M0=0\",\"types\":\"undefined,undefined\",\"post\":\"OK_0\""),
        "got {out}"
    );
    assert!(
        out.contains("\"o\":\"405:BAD_M5\",\"a\":\"ARR_M5=25\",\"types\":\"undefined,undefined\",\"post\":\"OK_5\""),
        "got {out}"
    );
}

#[test]
fn sec_d03_return_inside_try_intercepted_by_finally_with_await() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function returnSnapshotVsClosure(seed, log) {
            let x = seed;
            const getX = () => x;
            try {
                const v = await tick(x + 10);
                x = v;
                log.push("try_ret:" + x);
                return { snap: x, readLater: getX };
            } finally {
                const bump = await tick(100);
                x += bump;
                log.push("fin_ran:" + x);
            }
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let s = 1; s <= 5; s++) {
                const log = [];
                const r = await returnSnapshotVsClosure(s, log);
                out.push({ snap: r.snap, live: r.readLater(), log });
            }
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(
        out.contains("\"snap\":11,\"live\":111,\"log\":[\"try_ret:11\",\"fin_ran:111\"]"),
        "got {out}"
    );
    assert!(
        out.contains("\"snap\":15,\"live\":115,\"log\":[\"try_ret:15\",\"fin_ran:115\"]"),
        "got {out}"
    );
}

#[test]
fn sec_d04_return_inside_try_overridden_by_return_and_throw_in_finally() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function overrideReturn(n, log) {
            let fn = null;
            try {
                const a = await tick("TRY_" + n);
                fn = () => a;
                log.push("before_try_return");
                return "FROM_TRY_" + n;
            } finally {
                const b = await tick("FIN_" + n);
                log.push("override:" + fn() + "+" + b);
                return "FROM_FINALLY_" + n;
            }
        }

        async function overrideWithThrow(n, log) {
            try {
                await tick(n);
                log.push("try_returning");
                return "LOST_" + n;
            } finally {
                const tag = await tick("FIN_THROW_" + n);
                log.push("throwing:" + tag);
                throw new Error(tag);
            }
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let i = 0; i < 4; i++) {
                const l1 = [];
                const r1 = await overrideReturn(i, l1);
                const l2 = [];
                let r2 = "no_err";
                try {
                    await overrideWithThrow(i, l2);
                } catch (e) {
                    r2 = e.message;
                }
                out.push({ r1, l1, r2, l2 });
            }
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 2, "compiled={compiled}");
    assert!(
        out.contains("\"r1\":\"FROM_FINALLY_0\",\"l1\":[\"before_try_return\",\"override:TRY_0+FIN_0\"],\"r2\":\"FIN_THROW_0\",\"l2\":[\"try_returning\",\"throwing:FIN_THROW_0\"]"),
        "got {out}"
    );
}

#[test]
fn sec_d05_throw_sync_before_first_await_vs_throw_after_first_await() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function multiThrowPoints(stage, log) {
            let captured = "S_" + stage;
            const read = () => captured;
            try {
                if (stage === 0) {
                    throw new TypeError("SYNC_BEFORE_AWAIT:" + read());
                }
                captured = await tick(captured + "_A1");
                if (stage === 1) {
                    throw new RangeError("AFTER_AWAIT_1:" + read());
                }
                captured = await tick(captured + "_A2");
                if (stage === 2) {
                    throw new Error("AFTER_AWAIT_2:" + read());
                }
                return "OK:" + read();
            } finally {
                log.push("fin:" + read());
            }
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let round = 0; round < 3; round++) {
                for (let st = 0; st <= 3; st++) {
                    const log = [];
                    let syncThrew = false;
                    let p;
                    try {
                        p = multiThrowPoints(st, log);
                    } catch (_e) {
                        syncThrew = true;
                    }
                    let outcome;
                    try {
                        outcome = "RES:" + (await p);
                    } catch (e) {
                        outcome = "REJ:" + e.name + ":" + e.message;
                    }
                    out.push({ st, syncThrew, outcome, log });
                }
            }
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(!out.contains("\"syncThrew\":true"), "async fn must NEVER throw synchronously: {out}");
    assert!(out.contains("\"outcome\":\"REJ:TypeError:SYNC_BEFORE_AWAIT:S_0\",\"log\":[\"fin:S_0\"]"), "got {out}");
    assert!(out.contains("\"outcome\":\"REJ:RangeError:AFTER_AWAIT_1:S_1_A1\",\"log\":[\"fin:S_1_A1\"]"), "got {out}");
    assert!(out.contains("\"outcome\":\"REJ:Error:AFTER_AWAIT_2:S_2_A1_A2\""), "got {out}");
    assert!(out.contains("\"outcome\":\"RES:OK:S_3_A1_A2\""), "got {out}");
}

#[test]
fn sec_d06_promise_all_rejection_inside_try_catch_with_partial_completions() {
    let src = r#"
        function ticks(n, v) {
            let p = Promise.resolve();
            for (let i = 0; i < n; i++) p = p.then(() => {});
            return p.then(() => v);
        }
        function rejectTicks(n, msg) {
            let p = Promise.resolve();
            for (let i = 0; i < n; i++) p = p.then(() => {});
            return p.then(() => { throw new Error(msg); });
        }

        async function subWork(name, delay, shouldFail, doneLog) {
            let fn = null;
            {
                const k = await ticks(delay, name);
                fn = () => k;
            }
            if (shouldFail) {
                await rejectTicks(1, "SUB_FAIL_" + fn());
            }
            doneLog.push(fn());
            return fn();
        }

        async function batchTryCatch(round) {
            const doneLog = [];
            let caught = "none";
            const pSlow = subWork("slow_" + round, 4, false, doneLog);
            try {
                await Promise.all([
                    subWork("ok_" + round, 1, false, doneLog),
                    subWork("bad_" + round, 1, true, doneLog),
                    pSlow,
                ]);
            } catch (e) {
                caught = e.message;
            }
            // Wait for slow sibling to complete cleanly too!
            const slowRes = await pSlow;
            let clean;
            await ticks(1, 0);
            if (typeof clean !== "undefined") throw new Error("D06_LEAK");
            clean = slowRes;
            return { caught, slowRes: clean, doneCount: doneLog.length };
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let r = 0; r < 5; r++) out.push(await batchTryCatch(r));
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 2, "compiled={compiled}");
    assert!(
        out.contains("\"caught\":\"SUB_FAIL_bad_0\",\"slowRes\":\"slow_0\",\"doneCount\":2"),
        "got {out}"
    );
    assert!(
        out.contains("\"caught\":\"SUB_FAIL_bad_4\",\"slowRes\":\"slow_4\",\"doneCount\":2"),
        "got {out}"
    );
}

#[test]
fn sec_d07_nested_3_level_try_catch_finally_with_await_in_every_level() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function threeLevelTry(mode) {
            const log = [];
            try {
                const l1 = await tick("L1");
                log.push(l1);
                try {
                    const l2 = await tick("L2");
                    log.push(l2);
                    try {
                        const l3 = await tick("L3");
                        log.push(l3);
                        if (mode !== "ok") {
                            throw new Error("ERR_" + mode);
                        }
                    } catch (e3) {
                        log.push("c3:" + e3.message);
                        await tick(0);
                        if (mode === "rethrow_mid" || mode === "rethrow_top") {
                            throw e3;
                        }
                    } finally {
                        log.push(await tick("f3"));
                    }
                } catch (e2) {
                    log.push("c2:" + e2.message);
                    await tick(0);
                    if (mode === "rethrow_top") {
                        throw new Error("WRAPPED_" + e2.message);
                    }
                } finally {
                    log.push(await tick("f2"));
                }
            } catch (e1) {
                log.push("c1:" + e1.message);
                await tick(0);
            } finally {
                log.push(await tick("f1"));
            }
            return log.join(">");
        }

        globalThis.__out = "pending";
        (async () => {
            const modes = ["ok", "inner", "rethrow_mid", "rethrow_top"];
            const out = [];
            for (let r = 0; r < 2; r++) {
                for (const m of modes) out.push(await threeLevelTry(m));
            }
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(out.contains("\"L1>L2>L3>f3>f2>f1\""), "got {out}");
    assert!(out.contains("\"L1>L2>L3>c3:ERR_inner>f3>f2>f1\""), "got {out}");
    assert!(out.contains("\"L1>L2>L3>c3:ERR_rethrow_mid>f3>c2:ERR_rethrow_mid>f2>f1\""), "got {out}");
    assert!(out.contains("\"L1>L2>L3>c3:ERR_rethrow_top>f3>c2:ERR_rethrow_top>f2>c1:WRAPPED_ERR_rethrow_top>f1\""), "got {out}");
}

#[test]
fn sec_d08_try_finally_inside_loop_with_break_and_continue_across_await() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function loopTryFinally(seed) {
            const log = [];
            const fns = [];
            for (let i = 0; i < 6; i++) {
                try {
                    const v = await tick(i + seed);
                    fns.push(() => `${i}:${v}`);
                    if (i === 2) {
                        log.push("cont_" + i);
                        continue;
                    }
                    if (i === 4) {
                        log.push("brk_" + i);
                        break;
                    }
                    log.push("body_" + i);
                } finally {
                    log.push(await tick("fin_" + i));
                }
            }
            let clean;
            await tick(0);
            return { log, vals: fns.map((f) => f()), cleanType: typeof clean };
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let s = 0; s < 5; s++) out.push(await loopTryFinally(s));
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(
        out.contains("\"log\":[\"body_0\",\"fin_0\",\"body_1\",\"fin_1\",\"cont_2\",\"fin_2\",\"body_3\",\"fin_3\",\"brk_4\",\"fin_4\"],\"vals\":[\"0:0\",\"1:1\",\"2:2\",\"3:3\",\"4:4\"],\"cleanType\":\"undefined\""),
        "got {out}"
    );
}

#[test]
fn sec_d09_finally_triggered_by_break_continue_return_inside_for_of_with_await_and_closure() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function forOfFinallyAbrupt(mode, log) {
            const fns = [];
            try {
                for (const item of ["A", "B", "C", "D"]) {
                    try {
                        const snap = await tick(item + "_" + mode);
                        fns.push(() => snap);
                        if (item === "B" && mode === "continue") continue;
                        if (item === "C" && mode === "break") break;
                        if (item === "B" && mode === "return") {
                            return { mode, vals: fns.map((f) => f()) };
                        }
                        log.push("ok:" + item);
                    } finally {
                        log.push(await tick("inFin:" + item));
                    }
                }
            } finally {
                log.push(await tick("outFin:" + mode));
            }
            return { mode, vals: fns.map((f) => f()) };
        }

        globalThis.__out = "pending";
        (async () => {
            const modes = ["continue", "break", "return"];
            const out = [];
            for (let r = 0; r < 2; r++) {
                for (const m of modes) {
                    const log = [];
                    const res = await forOfFinallyAbrupt(m, log);
                    out.push({ res, log });
                }
            }
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(
        out.contains("\"mode\":\"return\",\"vals\":[\"A_return\",\"B_return\"]},\"log\":[\"ok:A\",\"inFin:A\",\"inFin:B\",\"outFin:return\"]"),
        "got {out}"
    );
    assert!(
        out.contains("\"mode\":\"break\",\"vals\":[\"A_break\",\"B_break\",\"C_break\"]},\"log\":[\"ok:A\",\"inFin:A\",\"ok:B\",\"inFin:B\",\"inFin:C\",\"outFin:break\"]"),
        "got {out}"
    );
}

#[test]
fn sec_d10_optional_catch_binding_no_param_with_await_closures_and_reuse() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));
        const rej = (m) => new Promise((_, r) => Promise.resolve().then(() => r(new Error(m))));

        async function optCatch(fail, n) {
            let fnTry = null;
            let fnCatch = null;
            let finRan = false;
            try {
                const s = await tick("TRY_" + n);
                fnTry = () => s;
                if (fail) await rej("HIDDEN_" + n);
            } catch {
                const r = await tick("RECOVER_" + n);
                fnCatch = () => r;
            } finally {
                await tick(0);
                finRan = true;
            }
            let reused;
            const after = await tick(n * 2);
            const t = typeof reused;
            reused = after;
            return {
                tTry: fnTry(),
                tCatch: fnCatch ? fnCatch() : "none",
                finRan,
                t,
                reused,
            };
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let i = 0; i < 6; i++) out.push(await optCatch(i % 2 === 0, i));
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(
        out.contains("\"tTry\":\"TRY_0\",\"tCatch\":\"RECOVER_0\",\"finRan\":true,\"t\":\"undefined\",\"reused\":0"),
        "got {out}"
    );
    assert!(
        out.contains("\"tTry\":\"TRY_5\",\"tCatch\":\"none\",\"finRan\":true,\"t\":\"undefined\",\"reused\":10"),
        "got {out}"
    );
}

#[test]
fn sec_d11_rejection_propagating_through_5_nested_async_functions_and_rethrow() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function f5(tag, log) {
            const v = await tick("f5:" + tag);
            log.push(v);
            throw new Error("ROOT_" + tag);
        }
        async function f4(tag, log) {
            try {
                return await f5(tag, log);
            } finally {
                log.push(await tick("f4_fin:" + tag));
            }
        }
        async function f3(tag, log) {
            const pre = await tick("f3:" + tag);
            log.push(pre);
            return await f4(tag, log);
        }
        async function f2(tag, log) {
            let fn = null;
            try {
                const s = await tick("f2:" + tag);
                fn = () => s;
                return await f3(tag, log);
            } catch (e) {
                log.push("f2_caught:" + e.message + "@" + fn());
                await tick(0);
                throw new Error("F2_WRAP(" + e.message + ")");
            }
        }
        async function f1(tag, log) {
            try {
                return await f2(tag, log);
            } catch (e) {
                log.push("f1_rethrow:" + e.message);
                throw e;
            }
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let i = 0; i < 4; i++) {
                const log = [];
                let topErr = "none";
                try {
                    await f1("T" + i, log);
                } catch (e) {
                    topErr = e.message;
                }
                out.push({ topErr, log });
            }
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 5, "expected all 5 nested async fns compiled, got {compiled}");
    assert!(
        out.contains("\"topErr\":\"F2_WRAP(ROOT_T0)\",\"log\":[\"f3:T0\",\"f5:T0\",\"f4_fin:T0\",\"f2_caught:ROOT_T0@f2:T0\",\"f1_rethrow:F2_WRAP(ROOT_T0)\"]"),
        "got {out}"
    );
}

#[test]
fn sec_d12_catch_throws_new_error_and_finally_preserves_or_replaces_it() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));
        const rej = (m) => new Promise((_, r) => Promise.resolve().then(() => r(new Error(m))));

        async function catchThrows(replaceInFinally, log) {
            try {
                await rej("E1");
            } catch (e) {
                const snap = await tick("E2:" + e.message);
                log.push("catch_throw:" + snap);
                throw new Error(snap);
            } finally {
                log.push(await tick("fin_start"));
                if (replaceInFinally) {
                    throw new RangeError("E3_FIN");
                }
            }
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let i = 0; i < 6; i++) {
                const log = [];
                let err = "none";
                try {
                    await catchThrows(i % 2 === 1, log);
                } catch (e) {
                    err = e.name + ":" + e.message;
                }
                out.push({ err, log });
            }
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(
        out.contains("\"err\":\"Error:E2:E1\",\"log\":[\"catch_throw:E2:E1\",\"fin_start\"]"),
        "got {out}"
    );
    assert!(
        out.contains("\"err\":\"RangeError:E3_FIN\",\"log\":[\"catch_throw:E2:E1\",\"fin_start\"]"),
        "got {out}"
    );
}

#[test]
fn sec_d13_inner_try_catch_swallowing_error_inside_outer_finally_preserves_outer_return() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));
        const rej = (m) => new Promise((_, r) => Promise.resolve().then(() => r(new Error(m))));

        async function preserveOuterReturn(n, log) {
            try {
                const v = await tick("KEEP_" + n);
                return v;
            } finally {
                try {
                    await rej("INNER_SWALLOWED_" + n);
                } catch (e) {
                    log.push("swallowed:" + e.message);
                    await tick(0);
                }
            }
        }

        async function preserveOuterThrow(n, log) {
            try {
                await rej("OUTER_ERR_" + n);
            } finally {
                try {
                    await rej("INNER_SWALLOWED_" + n);
                } catch {
                    log.push("swallowed_no_param:" + n);
                    await tick(0);
                }
            }
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let i = 0; i < 4; i++) {
                const l1 = [];
                const r1 = await preserveOuterReturn(i, l1);
                const l2 = [];
                let r2 = "no_err";
                try {
                    await preserveOuterThrow(i, l2);
                } catch (e) {
                    r2 = e.message;
                }
                out.push({ r1, l1, r2, l2 });
            }
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 2, "compiled={compiled}");
    assert!(
        out.contains("\"r1\":\"KEEP_0\",\"l1\":[\"swallowed:INNER_SWALLOWED_0\"],\"r2\":\"OUTER_ERR_0\",\"l2\":[\"swallowed_no_param:0\"]"),
        "got {out}"
    );
}

#[test]
fn sec_d14_try_catch_finally_with_labeled_break_escaping_nested_try_blocks() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function labeledEscapeTry(doBreak, seed) {
            const log = [];
            let fn = null;
            blk: {
                try {
                    const outer = await tick("O_" + seed);
                    fn = () => outer;
                    try {
                        log.push(await tick("inner_try"));
                        if (doBreak) break blk;
                        log.push("no_break");
                    } finally {
                        log.push(await tick("fin_inner"));
                    }
                    log.push("after_inner");
                } finally {
                    log.push(await tick("fin_outer"));
                }
                log.push("end_blk");
            }
            let reused;
            await tick(0);
            return { log, fn: fn(), reusedType: typeof reused };
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let i = 0; i < 6; i++) out.push(await labeledEscapeTry(i % 2 === 0, i));
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(
        out.contains("\"log\":[\"inner_try\",\"fin_inner\",\"fin_outer\"],\"fn\":\"O_0\",\"reusedType\":\"undefined\""),
        "got {out}"
    );
    assert!(
        out.contains("\"log\":[\"inner_try\",\"no_break\",\"fin_inner\",\"after_inner\",\"fin_outer\",\"end_blk\"],\"fn\":\"O_1\",\"reusedType\":\"undefined\""),
        "got {out}"
    );
}

#[test]
fn sec_d15_async_bailout_at_try_catch_after_closed_upvalues_and_multiple_awaits() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));
        const rej = (m) => new Promise((_, r) => Promise.resolve().then(() => r(new Error(m))));

        async function bailoutAfterClosedBlocks(seed, fail) {
            const readers = [];
            // 3 native-JIT lexical blocks opening & closing upvalues BEFORE try/catch bailout!
            {
                const a = await tick("A_" + seed);
                readers.push(() => a);
                await tick(0);
            }
            {
                let b = await tick(seed * 10);
                readers.push(() => b);
                b += await tick(5);
            }
            {
                const [c1, c2] = await tick([seed + 1, seed + 2]);
                readers.push(() => c1 + c2);
                await tick(0);
            }

            // Bailout into interpreter for try/catch/finally while checking reused register cleanliness!
            let tryResult;
            try {
                let uninitInTry;
                const probe = await tick("PROBE_" + seed);
                if (typeof uninitInTry !== "undefined") throw new Error("CORRUPT_IN_TRY");
                if (fail) await rej("BAIL_ERR_" + seed);
                uninitInTry = probe;
                tryResult = "OK:" + uninitInTry;
            } catch (e) {
                let uninitInCatch;
                const rec = await tick("REC");
                if (typeof uninitInCatch !== "undefined") throw new Error("CORRUPT_IN_CATCH");
                uninitInCatch = e.message + ":" + rec;
                tryResult = "CATCH:" + uninitInCatch;
            } finally {
                await tick(0);
            }

            // Post-try native-resumed block reusing registers again!
            let postClean;
            const fin = await tick("END_" + seed);
            return {
                readers: readers.map((f) => f()),
                tryResult,
                postCleanType: typeof postClean,
                fin,
            };
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let i = 0; i < 8; i++) out.push(await bailoutAfterClosedBlocks(i, i % 2 === 1));
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(!out.contains("CORRUPT_"), "got {out}");
    assert!(
        out.contains("\"readers\":[\"A_0\",5,3],\"tryResult\":\"OK:PROBE_0\",\"postCleanType\":\"undefined\",\"fin\":\"END_0\""),
        "got {out}"
    );
    assert!(
        out.contains("\"readers\":[\"A_1\",15,5],\"tryResult\":\"CATCH:BAIL_ERR_1:REC\",\"postCleanType\":\"undefined\",\"fin\":\"END_1\""),
        "got {out}"
    );
}

#[test]
fn sec_d16_sync_gen_try_catch_finally_with_yield_and_external_throw() {
    let src = r#"
        function* tryYieldGen(log) {
            try {
                const a = yield "y1";
                log.push("after_y1:" + a);
                const b = yield "y2";
                log.push("after_y2:" + b);
                return "normal:" + a + ":" + b;
            } catch (e) {
                log.push("caught:" + e);
                const c = yield "catch_y:" + e;
                log.push("after_catch:" + c);
                return "recovered:" + c;
            } finally {
                log.push("fin_enter");
                const d = yield "fin_y";
                log.push("fin_exit:" + d);
            }
        }

        const out = [];
        for (let r = 0; r < 6; r++) {
            // Case 1: throw at y1 -> catch yields -> finally yields -> return recovered
            const l1 = [];
            const g1 = tryYieldGen(l1);
            const s1 = g1.next();
            const s2 = g1.throw("E1");
            const s3 = g1.next("C_VAL");
            const s4 = g1.next("F_VAL");

            // Case 2: normal completion through finally yield
            const l2 = [];
            const g2 = tryYieldGen(l2);
            const n1 = g2.next();
            const n2 = g2.next("A");
            const n3 = g2.next("B");
            const n4 = g2.next("FIN_N");

            out.push({
                c1: [s1.value, s2.value, s3.value, s4.value, s4.done, l1],
                c2: [n1.value, n2.value, n3.value, n4.value, n4.done, l2],
            });
        }
        JSON.stringify(out[5]);
    "#;
    let (out, compiled) = eval_sync_gen_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert_eq!(
        out,
        "{\"c1\":[\"y1\",\"catch_y:E1\",\"fin_y\",\"recovered:C_VAL\",true,[\"caught:E1\",\"after_catch:C_VAL\",\"fin_enter\",\"fin_exit:F_VAL\"]],\"c2\":[\"y1\",\"y2\",\"fin_y\",\"normal:A:B\",true,[\"after_y1:A\",\"after_y2:B\",\"fin_enter\",\"fin_exit:FIN_N\"]]}"
    );
}

#[test]
fn sec_d17_sync_gen_throw_into_suspended_yield_caught_vs_uncaught_and_finally_yield() {
    let src = r#"
        function* nestedTryGen(log) {
            try {
                try {
                    yield "inner1";
                } catch (e) {
                    log.push("inner_catch:" + e);
                    yield "inner_recover:" + e;
                }
                yield "outer_zone";
            } catch (e) {
                log.push("outer_catch:" + e);
                yield "outer_recover:" + e;
            } finally {
                log.push("outer_fin");
            }
            return "END";
        }

        function* finallyYieldRethrow(log) {
            try {
                yield "start";
            } finally {
                log.push("fin_before_yield");
                yield "from_fin";
                log.push("fin_after_yield");
            }
        }

        const results = [];
        for (let r = 0; r < 5; r++) {
            const l1 = [];
            const g1 = nestedTryGen(l1);
            const a1 = g1.next().value;
            const a2 = g1.throw("IN_ERR").value;
            const a3 = g1.next().value;
            const a4 = g1.throw("OUT_ERR").value;
            const a5 = g1.next();

            const l2 = [];
            const g2 = finallyYieldRethrow(l2);
            const b1 = g2.next().value;
            const b2 = g2.throw("RETHROW_ME");
            let rethrown = "none";
            try {
                g2.next();
            } catch (e) {
                rethrown = String(e);
            }
            results.push({
                a: [a1, a2, a3, a4, a5.value, a5.done, l1],
                b: [b1, b2.value, b2.done, rethrown, l2],
            });
        }
        JSON.stringify(results[4]);
    "#;
    let (out, compiled) = eval_sync_gen_parity(src);
    assert!(compiled >= 2, "compiled={compiled}");
    assert_eq!(
        out,
        "{\"a\":[\"inner1\",\"inner_recover:IN_ERR\",\"outer_zone\",\"outer_recover:OUT_ERR\",\"END\",true,[\"inner_catch:IN_ERR\",\"outer_catch:OUT_ERR\",\"outer_fin\"]],\"b\":[\"start\",\"from_fin\",false,\"RETHROW_ME\",[\"fin_before_yield\",\"fin_after_yield\"]]}"
    );
}

#[test]
fn sec_d18_sync_gen_captured_closures_with_try_catch_finally_and_yield() {
    let src = r#"
        // Compiled sibling sync generator without handlers (runs native Gen JIT!)
        function* nativeHelperGen(seed) {
            let acc = seed;
            const read = () => acc;
            yield read();
            acc += 10;
            yield read();
            return read();
        }

        // Sync generator with BOTH captured closures AND try/catch/finally (clean fallback parity!)
        function* capturedTryGen(seed, log) {
            let state = seed;
            const getState = () => state;
            const bump = (d) => { state += d; return state; };
            try {
                const h = nativeHelperGen(seed);
                yield h.next().value;
                yield bump(5);
                yield h.next().value;
            } catch (e) {
                log.push("caught:" + e + ":" + getState());
                state += 100;
                yield getState();
            } finally {
                log.push("fin:" + getState());
                state += 1;
            }
            return getState();
        }

        const out = [];
        for (let r = 0; r < 5; r++) {
            const log = [];
            const g = capturedTryGen(r * 10, log);
            const s1 = g.next().value;
            const s2 = g.next().value;
            const s3 = g.throw("ERR_" + r).value;
            const s4 = g.next();
            out.push([s1, s2, s3, s4.value, s4.done, log.join("|")].join(","));
        }
        out.join(" || ");
    "#;
    let (out, compiled) = eval_sync_gen_parity(src);
    assert!(compiled >= 1, "expected nativeHelperGen compiled, got {compiled}");
    // r=0: s1=0, s2=5, throw->caught:ERR_0:5, state=105, s3=105, fin:105, state=106, s4.value=106
    assert!(
        out.starts_with("0,5,105,106,true,caught:ERR_0:5|fin:105"),
        "got {out}"
    );
    assert!(
        out.ends_with("40,45,145,146,true,caught:ERR_4:45|fin:145"),
        "got {out}"
    );
}

#[test]
fn sec_d19_async_try_catch_rethrow_inside_promise_all_with_gc_pressure() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));
        const rej = (m) => new Promise((_, r) => Promise.resolve().then(() => r(new Error(m))));

        async function gcUnwindWorker(id) {
            let fn = null;
            const log = [];
            try {
                const payload = { id, text: "payload_" + id + "_alive" };
                fn = () => payload.text;
                // Allocate garbage before rejecting
                for (let i = 0; i < 300; i++) {
                    const g = { i, s: "tmp_" + id + "_" + i };
                    if (g.i === -1) log.push(g.s);
                }
                if (id % 2 === 0) {
                    await rej("GC_ERR_" + id);
                } else {
                    log.push("ok:" + (await tick(id * 10)));
                }
            } catch (e) {
                for (let i = 0; i < 200; i++) {
                    const g = [id, i, "catch_churn_" + i];
                    if (g.length === 0) log.push("x");
                }
                const rec = await tick(e.message);
                log.push("caught:" + rec);
            } finally {
                log.push("fin:" + fn());
            }
            return log.join("|");
        }

        globalThis.__out = "pending";
        (async () => {
            const ps = [];
            for (let i = 0; i < 8; i++) ps.push(gcUnwindWorker(i));
            const res = await Promise.all(ps);
            globalThis.__out = JSON.stringify(res);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled, gc_runs) = eval_async_parity_gc(src, 128);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(gc_runs > 0, "expected GC runs during exception unwind, got {gc_runs}");
    assert!(
        out.contains("\"caught:GC_ERR_0|fin:payload_0_alive\""),
        "got {out}"
    );
    assert!(
        out.contains("\"ok:70|fin:payload_7_alive\""),
        "got {out}"
    );
}

#[test]
fn sec_d20_async_catch_param_shadowing_outer_captured_var_with_await() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));
        const rej = (m) => new Promise((_, r) => Promise.resolve().then(() => r(m)));

        async function catchParamShadow(id) {
            let e = "OUTER_" + id;
            const getOuter = () => e;
            let getInner = null;

            try {
                await tick(0);
                await rej("INNER_" + id);
            } catch (e) {
                getInner = () => e;
                const extra = await tick("_MUT_" + id);
                e = e + extra;
            }

            let reused;
            await tick(1);
            return {
                outer: getOuter(),
                outerDirect: e,
                inner: getInner(),
                reusedType: typeof reused,
            };
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let i = 0; i < 6; i++) out.push(await catchParamShadow(i));
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(
        out.contains("\"outer\":\"OUTER_0\",\"outerDirect\":\"OUTER_0\",\"inner\":\"INNER_0_MUT_0\",\"reusedType\":\"undefined\""),
        "got {out}"
    );
    assert!(
        out.contains("\"outer\":\"OUTER_5\",\"outerDirect\":\"OUTER_5\",\"inner\":\"INNER_5_MUT_5\",\"reusedType\":\"undefined\""),
        "got {out}"
    );
}

// ============================================================================
// SECTION E (20 tests): Sync Generators (`function*`), `yield*` & Async
// Generators (`async function*`)
// ============================================================================

#[test]
fn sec_e01_sync_gen_blocks_captured_closures_register_reuse_and_complex_next_vals() {
    let src = r#"
        function* complexBlocksGen(seed) {
            let fn1 = null;
            let fn2 = null;
            {
                let a = { k: "B1_" + seed, n: seed * 10 };
                fn1 = () => a.k + ":" + a.n;
                const sent1 = yield { step: 1, v: a.n };
                a.n += sent1.delta;
            }
            let reusedCheck;
            {
                let cleanSlot;
                const preType = typeof cleanSlot;
                const sent2 = yield { step: 2, preType };
                const postType = typeof cleanSlot;
                cleanSlot = sent2.arr.reduce((x, y) => x + y, 0);
                fn2 = () => cleanSlot;
                reusedCheck = preType + "/" + postType + "/" + cleanSlot;
            }
            let sentFnRes;
            {
                let anotherClean;
                const sent3 = yield "need_fn";
                sentFnRes = typeof anotherClean + ":" + sent3.cb(seed);
                anotherClean = "done";
            }
            return {
                fn1: fn1(),
                fn2: fn2(),
                reusedCheck,
                sentFnRes,
            };
        }

        const out = [];
        for (let r = 0; r < 8; r++) {
            const g = complexBlocksGen(r);
            const s1 = g.next();
            const s2 = g.next({ delta: 5 });
            const s3 = g.next({ arr: [r, r + 1, r + 2] });
            const s4 = g.next({ cb: (x) => x * 100 });
            out.push({ s1: s1.value, s2: s2.value, s3: s3.value, ret: s4.value, done: s4.done });
        }
        JSON.stringify(out[7]);
    "#;
    let (out, compiled) = eval_sync_gen_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert_eq!(
        out,
        "{\"s1\":{\"step\":1,\"v\":70},\"s2\":{\"step\":2,\"preType\":\"undefined\"},\"s3\":\"need_fn\",\"ret\":{\"fn1\":\"B1_7:75\",\"fn2\":24,\"reusedCheck\":\"undefined/undefined/24\",\"sentFnRes\":\"undefined:700\"},\"done\":true}"
    );
}

#[test]
fn sec_e02_yield_star_3_level_chain_closures_all_levels_and_next_forwarding() {
    let src = r#"
        function* genC(base) {
            let cVal = base;
            const readC = () => cVal;
            const s1 = yield "C1:" + readC();
            cVal += s1;
            const s2 = yield "C2:" + readC();
            cVal += s2;
            return readC();
        }
        function* genB(base) {
            let bVal = base * 10;
            const readB = () => bVal;
            const fromC = yield* genC(base + 1);
            bVal += fromC;
            yield "B_MID:" + readB();
            return readB();
        }
        function* genA(base) {
            let aVal = base * 100;
            const readA = () => aVal;
            const fromB = yield* genB(base);
            aVal += fromB;
            return readA();
        }

        const out = [];
        for (let r = 1; r <= 6; r++) {
            const g = genA(r);
            const y1 = g.next().value;
            const y2 = g.next(10).value;
            const y3 = g.next(20).value;
            const fin = g.next();
            out.push([y1, y2, y3, fin.value, fin.done].join("|"));
        }
        out.join(" || ");
    "#;
    let (out, compiled) = eval_sync_gen_parity(src);
    assert!(compiled >= 3, "expected all 3 yield* levels compiled, got {compiled}");
    // r=1: cVal starts 2 -> +10=12 -> +20=32; bVal=10+32=42; aVal=100+42=142
    assert!(out.starts_with("C1:2|C2:12|B_MID:42|142|true"), "got {out}");
    // r=6: cVal starts 7 -> +10=17 -> +20=37; bVal=60+37=97; aVal=600+97=697
    assert!(out.ends_with("C1:7|C2:17|B_MID:97|697|true"), "got {out}");
}

#[test]
fn sec_e03_yield_star_3_level_return_propagation_with_finally_cleanup() {
    let src = r#"
        function* genC(log) {
            try {
                yield "C1";
                yield "C2";
            } finally {
                log.push("C_fin");
            }
        }
        function* genB(log, overrideRet) {
            try {
                return yield* genC(log);
            } finally {
                log.push("B_fin");
                if (overrideRet) return "OVERRIDE_B";
            }
        }
        function* genA(log, overrideRet) {
            try {
                return yield* genB(log, overrideRet);
            } finally {
                log.push("A_fin");
            }
        }

        const out = [];
        for (let r = 0; r < 6; r++) {
            const log1 = [];
            const g1 = genA(log1, false);
            const a1 = g1.next().value;
            const r1 = g1.return("STOP");
            const after1 = g1.next();

            const log2 = [];
            const g2 = genA(log2, true);
            const a2 = g2.next().value;
            const r2 = g2.return("STOP");

            out.push({
                c1: [a1, r1.value, r1.done, after1.done, log1],
                c2: [a2, r2.value, r2.done, log2],
            });
        }
        JSON.stringify(out[5]);
    "#;
    let (out, compiled) = eval_sync_gen_parity(src);
    assert!(compiled >= 3, "compiled={compiled}");
    assert_eq!(
        out,
        "{\"c1\":[\"C1\",\"STOP\",true,true,[\"C_fin\",\"B_fin\",\"A_fin\"]],\"c2\":[\"C1\",\"OVERRIDE_B\",true,[\"C_fin\",\"B_fin\",\"A_fin\"]]}"
    );
}

#[test]
fn sec_e04_yield_star_3_level_throw_propagation_caught_in_middle_level() {
    let src = r#"
        function* genC(log) {
            try {
                yield "C_STEP";
                yield "C_NEVER";
            } finally {
                log.push("C_fin");
            }
        }
        function* genB(log) {
            try {
                yield* genC(log);
                return "B_NORMAL";
            } catch (e) {
                log.push("B_caught:" + e);
                const sent = yield "B_RECOVER:" + e;
                return "B_DONE:" + sent;
            } finally {
                log.push("B_fin");
            }
        }
        function* genA(log) {
            try {
                const res = yield* genB(log);
                log.push("A_got:" + res);
                yield "A_TAIL:" + res;
                return "A_OK";
            } finally {
                log.push("A_fin");
            }
        }

        const out = [];
        for (let r = 0; r < 6; r++) {
            const log = [];
            const g = genA(log);
            const s1 = g.next().value;
            const s2 = g.throw("DEEP_ERR").value;
            const s3 = g.next("FIX").value;
            const s4 = g.next();
            out.push([s1, s2, s3, s4.value, s4.done, log.join(",")].join("|"));
        }
        out[5];
    "#;
    let (out, compiled) = eval_sync_gen_parity(src);
    assert!(compiled >= 3, "compiled={compiled}");
    assert_eq!(
        out,
        "C_STEP|B_RECOVER:DEEP_ERR|A_TAIL:B_DONE:FIX|A_OK|true|C_fin,B_caught:DEEP_ERR,B_fin,A_got:B_DONE:FIX,A_fin"
    );
}

#[test]
fn sec_e05_yield_star_over_array_utf16_string_set_and_map() {
    let src = r#"
        function* multiIterableDelegate() {
            yield* [10, 20];
            yield* "Café😀🚀";
            yield* new Set(["s1", "s2"]);
            yield* new Map([["k1", 1], ["k2", 2]]);
            return "ALL_DONE";
        }

        const out = [];
        for (let r = 0; r < 6; r++) {
            const items = [];
            const g = multiIterableDelegate();
            let s = g.next();
            while (!s.done) {
                items.push(s.value);
                s = g.next();
            }
            out.push({ count: items.length, items, ret: s.value });
        }
        JSON.stringify(out[5]);
    "#;
    let (out, compiled) = eval_sync_gen_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert_eq!(
        out,
        "{\"count\":12,\"items\":[10,20,\"C\",\"a\",\"f\",\"é\",\"😀\",\"🚀\",\"s1\",\"s2\",[\"k1\",1],[\"k2\",2]],\"ret\":\"ALL_DONE\"}"
    );
}

#[test]
fn sec_e06_yield_star_custom_iterator_with_next_return_throw_hooks() {
    let src = r#"
        function makeCustomIter(log, hasThrow) {
            return {
                [Symbol.iterator]() {
                    let i = 0;
                    const it = {
                        next(v) {
                            i++;
                            log.push("next:" + i + ":" + v);
                            if (i <= 2) return { value: "V" + i, done: false };
                            return { value: "CUSTOM_DONE:" + v, done: true };
                        },
                        return(v) {
                            log.push("ret:" + v);
                            return { value: "CUSTOM_RET:" + v, done: true };
                        },
                    };
                    if (hasThrow) {
                        it.throw = function(e) {
                            log.push("thr:" + e);
                            return { value: "CUSTOM_THR:" + e, done: false };
                        };
                    }
                    return it;
                },
            };
        }

        function* delegateCustom(it) {
            const r = yield* it;
            return "GOT:" + r;
        }

        const out = [];
        for (let r = 0; r < 5; r++) {
            // 1. Normal completion with sent values
            const l1 = [];
            const g1 = delegateCustom(makeCustomIter(l1, true));
            const n1 = g1.next().value;
            const n2 = g1.next("A").value;
            const n3 = g1.next("B");

            // 2. External .return() forwarded
            const l2 = [];
            const g2 = delegateCustom(makeCustomIter(l2, true));
            g2.next();
            const r2 = g2.return("STOP");

            // 3. External .throw() forwarded when .throw exists
            const l3 = [];
            const g3 = delegateCustom(makeCustomIter(l3, true));
            g3.next();
            const t3 = g3.throw("BOOM");
            const t3End = g3.next("AFTER");

            // 4. External .throw() when custom iterator has NO .throw -> calls .return() + throws TypeError!
            const l4 = [];
            const g4 = delegateCustom(makeCustomIter(l4, false));
            g4.next();
            let err4 = "none";
            try {
                g4.throw("NO_THROW_HOOK");
            } catch (e) {
                err4 = e.name;
            }

            out.push({
                c1: [n1, n2, n3.value, n3.done, l1],
                c2: [r2.value, r2.done, l2],
                c3: [t3.value, t3.done, t3End.value, l3],
                c4: [err4, l4],
            });
        }
        JSON.stringify(out[4]);
    "#;
    let (out, compiled) = eval_sync_gen_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(
        out.contains("\"c1\":[\"V1\",\"V2\",\"GOT:CUSTOM_DONE:B\",true,[\"next:1:undefined\",\"next:2:A\",\"next:3:B\"]]"),
        "got {out}"
    );
    assert!(
        out.contains("\"c2\":[\"CUSTOM_RET:STOP\",true,[\"next:1:undefined\",\"ret:STOP\"]]"),
        "got {out}"
    );
    assert!(
        out.contains("\"c3\":[\"CUSTOM_THR:BOOM\",false,\"V2\",[\"next:1:undefined\",\"thr:BOOM\",\"next:2:AFTER\"]]"),
        "got {out}"
    );
    assert!(
        out.contains("\"c4\":[\"TypeError\",[\"next:1:undefined\",\"ret:undefined\"]]"),
        "got {out}"
    );
}

#[test]
fn sec_e07_recursive_binary_tree_inorder_traversal_with_yield_star_and_node_closures() {
    let src = r#"
        function buildTree(lo, hi) {
            if (lo > hi) return null;
            const mid = (lo + hi) >> 1;
            return { val: mid, left: buildTree(lo, mid - 1), right: buildTree(mid + 1, hi) };
        }

        function* inOrder(node, depth) {
            if (!node) return 0;
            const nodeVal = node.val;
            const nodeDepth = depth;
            const describe = () => `${nodeVal}@${nodeDepth}`;
            const leftCount = yield* inOrder(node.left, depth + 1);
            yield { val: nodeVal, desc: describe };
            const rightCount = yield* inOrder(node.right, depth + 1);
            return 1 + leftCount + rightCount;
        }

        const root = buildTree(1, 15);
        const rounds = [];
        for (let r = 0; r < 5; r++) {
            const g = inOrder(root, 0);
            const vals = [];
            const descs = [];
            let s = g.next();
            while (!s.done) {
                vals.push(s.value.val);
                descs.push(s.value.desc());
                s = g.next();
            }
            rounds.push({ count: s.value, sum: vals.reduce((a, b) => a + b, 0), first: descs[0], mid: descs[7], last: descs[14] });
        }
        JSON.stringify(rounds[4]);
    "#;
    let (out, compiled) = eval_sync_gen_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert_eq!(
        out,
        "{\"count\":15,\"sum\":120,\"first\":\"1@3\",\"mid\":\"8@0\",\"last\":\"15@3\"}"
    );
}

#[test]
fn sec_e08_sync_gen_try_finally_premature_return_with_yield_inside_finally() {
    let src = r#"
        function* finallyYieldGen(log) {
            try {
                yield "T1";
                yield "T2";
            } finally {
                log.push("fin_enter");
                const fromFin = yield "FIN_Y1";
                log.push("fin_got:" + fromFin);
                yield "FIN_Y2:" + fromFin;
                log.push("fin_exit");
            }
        }

        const out = [];
        for (let r = 0; r < 6; r++) {
            const log = [];
            const g = finallyYieldGen(log);
            const s1 = g.next();
            const s2 = g.return("DONE_" + r);
            const s3 = g.next("MID");
            const s4 = g.next();
            out.push([
                s1.value, s1.done,
                s2.value, s2.done,
                s3.value, s3.done,
                s4.value, s4.done,
                log.join(",")
            ].join("|"));
        }
        out[5];
    "#;
    let (out, compiled) = eval_sync_gen_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert_eq!(
        out,
        "T1|false|FIN_Y1|false|FIN_Y2:MID|false|DONE_5|true|fin_enter,fin_got:MID,fin_exit"
    );
}

#[test]
fn sec_e09_sync_gen_yield_star_mixed_tail_and_non_tail_with_live_array_mutation() {
    let src = r#"
        function* leafTail(arr) {
            let sum = 0;
            for (const x of arr) {
                sum += x;
                yield x;
            }
            return sum;
        }
        function* tailDelegator(arr) {
            return yield* leafTail(arr);
        }
        function* nonTailOuter(seed) {
            let acc = seed;
            const readAcc = () => acc;
            const live = [1, 2];
            const g1 = yield* tailDelegator(live);
            acc += g1;
            const r2 = yield* tailDelegator([10, 20]);
            acc += r2;
            return readAcc();
        }

        const out = [];
        for (let r = 0; r < 8; r++) {
            const live = [1, 2];
            const g = tailDelegator(live);
            const seen = [];
            seen.push(g.next().value);
            live.push(3, 4); // mutate array mid-delegation!
            let s = g.next();
            while (!s.done) { seen.push(s.value); s = g.next(); }

            const g2 = nonTailOuter(r);
            const vals2 = [];
            let s2 = g2.next();
            while (!s2.done) { vals2.push(s2.value); s2 = g2.next(); }
            out.push({ liveSeen: seen, liveRet: s.value, vals2, ret2: s2.value });
        }
        JSON.stringify(out[7]);
    "#;
    let (out, compiled) = eval_sync_gen_parity(src);
    assert!(compiled >= 3, "compiled={compiled}");
    assert_eq!(
        out,
        "{\"liveSeen\":[1,2,3,4],\"liveRet\":10,\"vals2\":[1,2,10,20],\"ret2\":40}"
    );
}

#[test]
fn sec_e10_async_gen_basic_stream_multi_await_yield_and_for_await_consumption() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        // Compiled async helper called from inside async generator & consumer
        async function enrich(x, bias) {
            const a = await tick(x * 2);
            const fn = () => a + bias;
            await tick(0);
            return fn();
        }

        async function* asyncStream(n, bias) {
            const fns = [];
            for (let i = 1; i <= n; i++) {
                const pre = await tick(i);
                const val = await enrich(pre, bias);
                fns.push(() => `${i}:${val}`);
                yield val;
                await tick(0);
            }
            yield fns.map((f) => f()).join(",");
        }

        globalThis.__out = "pending";
        (async () => {
            const rounds = [];
            for (let r = 0; r < 4; r++) {
                const items = [];
                for await (const v of asyncStream(4, r)) {
                    items.push(v);
                }
                rounds.push(items);
            }
            globalThis.__out = JSON.stringify(rounds);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "expected helper async fn compiled, got {compiled}");
    assert!(
        out.starts_with("[[2,4,6,8,\"1:2,2:4,3:6,4:8\"]"),
        "got {out}"
    );
    assert!(
        out.ends_with("[5,7,9,11,\"1:5,2:7,3:9,4:11\"]]"),
        "got {out}"
    );
}

#[test]
fn sec_e11_async_gen_manual_next_sending_values_and_closures() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function* interactiveAsyncGen(seed) {
            let acc = seed;
            const read = () => acc;
            const a = yield await tick("ASK1:" + read());
            acc += await tick(a);
            const b = yield await tick("ASK2:" + read());
            acc += await tick(b * 2);
            return { finalAcc: read(), a, b };
        }

        // Compiled async driver consuming the async generator manually via .next(v)
        async function driveManual(seed) {
            const ag = interactiveAsyncGen(seed);
            const r1 = await ag.next();
            const r2 = await ag.next(10);
            const r3 = await ag.next(7);
            const r4 = await ag.next();
            return {
                r1, r2, r3,
                r4Done: r4.done,
                r4Undef: r4.value === undefined,
            };
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let s = 1; s <= 5; s++) out.push(await driveManual(s));
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    // s=1: acc=1 -> +10=11 -> +14=25
    assert!(
        out.contains("\"r1\":{\"value\":\"ASK1:1\",\"done\":false},\"r2\":{\"value\":\"ASK2:11\",\"done\":false},\"r3\":{\"value\":{\"finalAcc\":25,\"a\":10,\"b\":7},\"done\":true},\"r4Done\":true,\"r4Undef\":true"),
        "got {out}"
    );
}

#[test]
fn sec_e12_async_gen_try_finally_and_premature_return_with_await_in_finally() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function* guardedStream(log) {
            try {
                yield await tick(10);
                yield await tick(20);
                yield await tick(30);
            } finally {
                log.push(await tick("ag_fin_ran"));
            }
        }

        async function testManualReturn() {
            const log = [];
            const ag = guardedStream(log);
            const s1 = await ag.next();
            const s2 = await ag.return("STOPPED");
            const s3 = await ag.next();
            return { s1, s2, s3Done: s3.done, log };
        }

        globalThis.__out = "pending";
        (async () => {
            const manual = [];
            for (let i = 0; i < 3; i++) manual.push(await testManualReturn());

            const breakLog = [];
            const seen = [];
            for await (const v of guardedStream(breakLog)) {
                seen.push(v);
                if (v === 20) break;
            }
            globalThis.__out = JSON.stringify({ manual: manual[2], seen, breakLog });
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert_eq!(
        out,
        "{\"manual\":{\"s1\":{\"value\":10,\"done\":false},\"s2\":{\"value\":\"STOPPED\",\"done\":true},\"s3Done\":true,\"log\":[\"ag_fin_ran\"]},\"seen\":[10,20],\"breakLog\":[\"ag_fin_ran\"]}"
    );
}

#[test]
fn sec_e13_async_gen_throw_caught_and_uncaught_with_closures() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function* catchableAg(tag, log) {
            let state = tag;
            const getState = () => state;
            try {
                yield await tick("READY:" + getState());
                yield "UNREACHABLE";
            } catch (e) {
                log.push("caught:" + e.message);
                state = state + "_REC";
                yield await tick("RECOVERED:" + getState());
            } finally {
                log.push("fin:" + getState());
            }
            return "DONE:" + getState();
        }

        async function* uncaughtAg(log) {
            try {
                yield await tick("START");
            } finally {
                log.push("uncaught_fin");
            }
        }

        async function runCase(tag) {
            const l1 = [];
            const g1 = catchableAg(tag, l1);
            const a1 = await g1.next();
            const a2 = await g1.throw(new Error("BOOM_" + tag));
            const a3 = await g1.next();

            const l2 = [];
            const g2 = uncaughtAg(l2);
            const b1 = await g2.next();
            let bErr = "none";
            try {
                await g2.throw(new RangeError("FATAL_" + tag));
            } catch (e) {
                bErr = e.name + ":" + e.message;
            }
            const bAfter = await g2.next();
            return {
                c1: [a1.value, a2.value, a3.value, a3.done, l1],
                c2: [b1.value, bErr, bAfter.done, bAfter.value === undefined, l2],
            };
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let i = 0; i < 4; i++) out.push(await runCase("T" + i));
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(
        out.contains("\"c1\":[\"READY:T0\",\"RECOVERED:T0_REC\",\"DONE:T0_REC\",true,[\"caught:BOOM_T0\",\"fin:T0_REC\"]],\"c2\":[\"START\",\"RangeError:FATAL_T0\",true,true,[\"uncaught_fin\"]]"),
        "got {out}"
    );
}

#[test]
fn sec_e14_async_gen_yield_star_to_another_async_gen_3_levels() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function* agC(seed, log) {
            let c = seed;
            const read = () => c;
            try {
                const s1 = yield await tick("C1:" + read());
                c += s1;
                yield await tick("C2:" + read());
                return read();
            } finally {
                log.push("C_fin");
            }
        }
        async function* agB(seed, log) {
            try {
                const r = yield* agC(seed, log);
                return r + 100;
            } finally {
                log.push("B_fin");
            }
        }
        async function* agA(seed, log) {
            try {
                const r = yield* agB(seed, log);
                yield await tick("A_END:" + r);
                return r + 1000;
            } finally {
                log.push("A_fin");
            }
        }

        async function runAgChain(seed) {
            const l1 = [];
            const g1 = agA(seed, l1);
            const y1 = await g1.next();
            const y2 = await g1.next(5);
            const y3 = await g1.next();
            const fin = await g1.next();

            const l2 = [];
            const g2 = agA(seed, l2);
            const p1 = await g2.next();
            const ret = await g2.return("ABORT");

            return {
                normal: [y1.value, y2.value, y3.value, fin.value, fin.done, l1],
                abort: [p1.value, ret.value, ret.done, l2],
            };
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let s = 1; s <= 3; s++) out.push(await runAgChain(s));
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(
        out.contains("\"normal\":[\"C1:1\",\"C2:6\",\"A_END:106\",1106,true,[\"C_fin\",\"B_fin\",\"A_fin\"]],\"abort\":[\"C1:1\",\"ABORT\",true,[\"C_fin\",\"B_fin\",\"A_fin\"]]"),
        "got {out}"
    );
}

#[test]
fn sec_e15_async_gen_yield_star_to_sync_gen_and_sync_array_of_promises() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        // Compiled sync generator yielding both plain values AND Promises!
        function* syncSource(seed) {
            yield Promise.resolve("P_" + seed);
            yield "PLAIN_" + seed;
            yield tick("TICK_" + seed);
            return "SYNC_RET_" + seed;
        }

        async function* asyncWrapper(seed) {
            const ret = yield* syncSource(seed);
            yield "GOT_RET:" + ret;
            yield* [Promise.resolve("A1"), "A2", tick("A3")];
            return "WRAP_DONE";
        }

        async function collectManual(seed) {
            const ag = asyncWrapper(seed);
            const items = [];
            let s = await ag.next();
            while (!s.done) {
                items.push(s.value);
                s = await ag.next();
            }
            return { items, ret: s.value };
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let s = 1; s <= 4; s++) out.push(await collectManual(s));
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 2, "expected syncSource + collectManual compiled, got {compiled}");
    assert!(
        out.contains("\"items\":[\"P_1\",\"PLAIN_1\",\"TICK_1\",\"GOT_RET:SYNC_RET_1\",\"A1\",\"A2\",\"A3\"],\"ret\":\"WRAP_DONE\""),
        "got {out}"
    );
}

#[test]
fn sec_e16_async_gen_queued_concurrent_next_calls_fifo_order() {
    let src = r#"
        function ticks(n, v) {
            let p = Promise.resolve();
            for (let i = 0; i < n; i++) p = p.then(() => {});
            return p.then(() => v);
        }

        async function* fifoStream(id) {
            const a = yield await ticks(3, "Y1_" + id);
            const b = yield await ticks(2, "Y2_" + a);
            const c = yield await ticks(1, "Y3_" + b);
            return "FIN_" + c;
        }

        async function fireQueued(id) {
            const ag = fifoStream(id);
            // Queue 4 .next() calls synchronously WITHOUT awaiting between them!
            const p1 = ag.next("ign");
            const p2 = ag.next("S1_" + id);
            const p3 = ag.next("S2_" + id);
            const p4 = ag.next("S3_" + id);
            const res = await Promise.all([p1, p2, p3, p4]);
            return res.map((x) => `${x.value}:${x.done}`);
        }

        globalThis.__out = "pending";
        (async () => {
            const out = await Promise.all([fireQueued(0), fireQueued(1), fireQueued(2), fireQueued(3)]);
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert!(
        out.contains("[\"Y1_0:false\",\"Y2_S1_0:false\",\"Y3_S2_0:false\",\"FIN_S3_0:true\"]"),
        "got {out}"
    );
    assert!(
        out.contains("[\"Y1_3:false\",\"Y2_S1_3:false\",\"Y3_S2_3:false\",\"FIN_S3_3:true\"]"),
        "got {out}"
    );
}

#[test]
fn sec_e17_10_concurrent_sync_gen_instances_interleaved_next_with_gc_stress() {
    let src = r#"
        function* subStep(id, k) {
            yield `${id}:${k}:sub`;
            return id + k;
        }

        function* interleavedGen(id) {
            let state = id * 10;
            let closedFn = null;
            {
                const obj = { tag: "G_" + id, val: id + 1 };
                closedFn = () => obj.tag + "=" + obj.val;
                const s1 = yield "S1:" + state;
                state += s1;
            }
            const subRet = yield* subStep(id, state);
            let clean;
            const s2 = yield "S2:" + subRet;
            if (typeof clean !== "undefined") throw new Error("GEN_GC_LEAK_" + id);
            clean = s2;
            return `${id}|${state}|${subRet}|${clean}|${closedFn()}`;
        }

        globalThis.__out = "pending";
        (async () => {
            const gens = [];
            for (let i = 0; i < 10; i++) gens.push(interleavedGen(i));

            // Step 1 on all 10
            const step1 = gens.map((g) => g.next().value);

            // Force GC churn while all 10 generators are suspended!
            let trash = 0;
            for (let i = 0; i < 2500; i++) {
                const o = { i, s: "gen_gc_noise_" + i };
                trash += o.s.length & 1;
            }

            // Step 2 (into yield*) in REVERSE order
            const step2 = [];
            for (let i = 9; i >= 0; i--) step2[i] = gens[i].next(i + 1).value;

            // More GC churn while all 10 are suspended inside `yield*`!
            for (let i = 0; i < 2000; i++) {
                const a = [i, "ys_noise_" + i];
                trash += a.length & 1;
            }

            // Step 3 & Final return interleaved
            const step3 = gens.map((g) => g.next().value);
            const finals = gens.map((g, i) => g.next(i * 100).value);

            globalThis.__out = JSON.stringify({
                trashOk: trash >= 0,
                step1_0: step1[0],
                step2_9: step2[9],
                step3_5: step3[5],
                final0: finals[0],
                final9: finals[9],
            });
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled, gc_runs) = eval_async_parity_gc(src, 128);
    assert!(compiled >= 2, "expected both sync gens compiled, got {compiled}");
    assert!(gc_runs > 0, "expected GC runs while 10 sync gens suspended, got {gc_runs}");
    // id=0: state=0+1=1, subRet=0+1=1, clean=0 -> "0|1|1|0|G_0=1"
    // id=9: state=90+10=100, subRet=9+100=109, clean=900 -> "9|100|109|900|G_9=10"
    // id=5: state=50+6=56, subRet=5+56=61 -> "S2:61"
    assert_eq!(
        out,
        "{\"trashOk\":true,\"step1_0\":\"S1:0\",\"step2_9\":\"9:100:sub\",\"step3_5\":\"S2:61\",\"final0\":\"0|1|1|0|G_0=1\",\"final9\":\"9|100|109|900|G_9=10\"}"
    );
}

#[test]
fn sec_e18_sync_gen_for_of_destructuring_and_yield_star_pipeline_4_stages() {
    let src = r#"
        function* source(n, bias) {
            for (let i = 1; i <= n; i++) {
                yield { id: i, v: i * 10 + bias };
            }
        }
        function* filterEven(stream) {
            for (const { id, v } of stream) {
                const check = () => (id % 2) === 0;
                if (check()) yield { id, v };
            }
        }
        function* mapScale(stream, mult) {
            for (const { id, v } of stream) {
                let scaled = v * mult;
                const read = () => scaled;
                yield { id, out: read() };
            }
        }
        function* batchPairs(stream) {
            let buf = [];
            for (const item of stream) {
                buf.push(item.id + ":" + item.out);
                if (buf.length === 2) {
                    yield* [buf.join("+")];
                    buf = [];
                }
            }
            if (buf.length > 0) yield buf.join("+");
        }

        const out = [];
        for (let r = 0; r < 10; r++) {
            const batches = [];
            for (const b of batchPairs(mapScale(filterEven(source(10, r)), 2))) {
                batches.push(b);
            }
            out.push(batches.join("|"));
        }
        out[0] + " ## " + out[9];
    "#;
    let (out, compiled) = eval_sync_gen_parity(src);
    assert!(compiled >= 4, "expected all 4 pipeline generators compiled, got {compiled}");
    // r=0: even ids 2,4,6,8,10 -> v=20,40,60,80,100 -> *2 = 40,80,120,160,200
    // r=9: even ids 2,4,6,8,10 -> v=29,49,69,89,109 -> *2 = 58,98,138,178,218
    assert_eq!(
        out,
        "2:40+4:80|6:120+8:160|10:200 ## 2:58+4:98|6:138+8:178|10:218"
    );
}

#[test]
fn sec_e19_async_gen_pipeline_transform_filter_take_with_break_cleanup() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function computeVal(i) {
            const x = await tick(i * 10);
            const fn = () => x + 1;
            await tick(0);
            return fn();
        }

        async function* asyncSource(limit, log) {
            try {
                for (let i = 1; i <= limit; i++) {
                    yield await computeVal(i);
                }
            } finally {
                log.push("src_closed");
            }
        }
        async function* asyncFilter(stream, log) {
            try {
                for await (const x of stream) {
                    if ((x % 20) === 1) yield x; // 21, 41, 61, ...
                }
            } finally {
                log.push("filter_closed");
            }
        }
        async function* asyncTake(stream, count, log) {
            let taken = 0;
            try {
                for await (const x of stream) {
                    yield x;
                    taken++;
                    if (taken >= count) break;
                }
            } finally {
                log.push("take_closed:" + taken);
            }
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let r = 0; r < 3; r++) {
                const log = [];
                const got = [];
                for await (const v of asyncTake(asyncFilter(asyncSource(20, log), log), 4, log)) {
                    got.push(v);
                }
                out.push({ got, log });
            }
            globalThis.__out = JSON.stringify(out[2]);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    // computeVal(i) = 10*i + 1: 11, 21, 31, 41, 51, 61, 71, 81 -> %20 === 1 gives 21, 41, 61, 81
    assert_eq!(
        out,
        "{\"got\":[21,41,61,81],\"log\":[\"src_closed\",\"filter_closed\",\"take_closed:4\"]}"
    );
}

#[test]
fn sec_e20_sync_gen_yield_into_captured_and_reused_slot_with_closure_mutators() {
    let src = r#"
        function* yieldDstCaptureReuse(tag) {
            let readFirst = null;
            let mutateFirst = null;
            {
                let x = "INIT_" + tag;
                readFirst = () => x;
                mutateFirst = (nv) => { x = nv; };
                // Yield directly into a captured local register!
                x = yield "SEND_TO_CAPTURED";
                yield "CAPTURED_NOW:" + readFirst();
            }
            // Block closed! Now sibling block reuses the exact same register as `yield_dst`!
            {
                const reused = yield "SEND_TO_REUSED";
                const second = yield "AFTER_REUSED:" + reused;
                mutateFirst(readFirst() + "_MUT");
                return {
                    closedCaptured: readFirst(),
                    reused,
                    second,
                };
            }
        }

        const out = [];
        for (let r = 0; r < 8; r++) {
            const g = yieldDstCaptureReuse(r);
            const s1 = g.next().value;
            const s2 = g.next("CAP_" + r).value;
            const s3 = g.next().value;
            const s4 = g.next("OVERWRITE_" + r).value;
            const s5 = g.next("SECOND_" + r);
            out.push({ s1, s2, s3, s4, ret: s5.value, done: s5.done });
        }
        JSON.stringify(out[7]);
    "#;
    let (out, compiled) = eval_sync_gen_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    assert_eq!(
        out,
        "{\"s1\":\"SEND_TO_CAPTURED\",\"s2\":\"CAPTURED_NOW:CAP_7\",\"s3\":\"SEND_TO_REUSED\",\"s4\":\"AFTER_REUSED:OVERWRITE_7\",\"ret\":{\"closedCaptured\":\"CAP_7_MUT\",\"reused\":\"OVERWRITE_7\",\"second\":\"SECOND_7\"},\"done\":true}"
    );
}

// ============================================================================
// SECTION F (10 tests): Classes (`async`/`*`/`async *`/`super`/`#private`),
// `this`/`arguments`, Rest/Spread, High Register Pressure & Sandbox Limits
// ============================================================================

#[test]
fn sec_f01_class_async_method_static_async_sync_gen_and_async_gen_methods() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        class Service {
            constructor(name, base) {
                this.name = name;
                this.base = base;
            }
            async fetch(x) {
                let closedFn = null;
                {
                    const snap = await tick(this.base + x);
                    closedFn = () => `${this.name}:${snap}`;
                    await tick(0);
                }
                let clean;
                const bonus = await tick(x * 2);
                if (typeof clean !== "undefined") throw new Error("CLASS_LEAK");
                clean = bonus;
                return closedFn() + "+" + clean;
            }
            static async batch(list) {
                const fns = [];
                const out = [];
                for (const item of list) {
                    const v = await tick(item * 10);
                    fns.push(() => v);
                    out.push(v);
                }
                return out.reduce((a, b) => a + b, 0) + fns[0]();
            }
            *items(n) {
                for (let i = 1; i <= n; i++) {
                    const tag = () => `${this.name}#${this.base + i}`;
                    yield tag();
                }
                return n;
            }
            async *stream(n) {
                for (let i = 1; i <= n; i++) {
                    const v = await tick(this.base * i);
                    yield `${this.name}@${v}`;
                }
            }
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let r = 1; r <= 6; r++) {
                const svc = new Service("S" + r, r * 10);
                const fetched = await svc.fetch(5);
                const batched = await Service.batch([1, 2, 3]);
                const syncItems = [];
                for (const it of svc.items(3)) syncItems.push(it);
                const asyncItems = [];
                for await (const s of svc.stream(3)) asyncItems.push(s);
                out.push({ fetched, batched, syncItems, asyncItems });
            }
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 3, "expected async, static async, and sync gen methods compiled, got {compiled}");
    assert!(
        out.contains("\"fetched\":\"S1:15+10\",\"batched\":70,\"syncItems\":[\"S1#11\",\"S1#12\",\"S1#13\"],\"asyncItems\":[\"S1@10\",\"S1@20\",\"S1@30\"]"),
        "got {out}"
    );
    assert!(
        out.contains("\"fetched\":\"S6:65+10\",\"batched\":70,\"syncItems\":[\"S6#61\",\"S6#62\",\"S6#63\"],\"asyncItems\":[\"S6@60\",\"S6@120\",\"S6@180\"]"),
        "got {out}"
    );
}

#[test]
fn sec_f02_derived_class_super_method_and_super_prop_in_async_and_arrow_this() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        class BaseCalc {
            constructor(prefix) {
                this.prefix = prefix;
            }
            get factor() {
                return 3;
            }
            async baseCompute(x) {
                const v = await tick(x * 10);
                const read = () => this.prefix + ":" + v;
                await tick(0);
                return read();
            }
        }

        class DerivedCalc extends BaseCalc {
            constructor(prefix, bonus) {
                super(prefix);
                this.bonus = bonus;
            }
            async compute(x) {
                // Arrow capturing `this` BEFORE await
                const readThis = () => `${this.prefix}+${this.bonus}`;
                let closedSuper = null;
                {
                    const baseRes = await super.baseCompute(x);
                    const f = super.factor;
                    closedSuper = () => `${baseRes}*${f}`;
                    await tick(0);
                }
                let clean;
                const extra = await tick(x * super.factor + this.bonus);
                if (typeof clean !== "undefined") throw new Error("DERIVED_LEAK");
                clean = extra;
                this.bonus += 1;
                return {
                    beforeAfterThis: readThis(),
                    superRes: closedSuper(),
                    clean,
                };
            }
        }

        globalThis.__out = "pending";
        (async () => {
            const d = new DerivedCalc("DRV", 5);
            const out = [];
            for (let i = 1; i <= 6; i++) out.push(await d.compute(i));
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 2, "expected BaseCalc.baseCompute & DerivedCalc.compute compiled, got {compiled}");
    // i=1: bonus starts 5, clean = 1*3 + 5 = 8, then bonus becomes 6 -> readThis()="DRV+6"
    assert!(
        out.contains("\"beforeAfterThis\":\"DRV+6\",\"superRes\":\"DRV:10*3\",\"clean\":8"),
        "got {out}"
    );
    // i=6: bonus starts 10, clean = 6*3 + 10 = 28, then bonus becomes 11 -> readThis()="DRV+11"
    assert!(
        out.contains("\"beforeAfterThis\":\"DRV+11\",\"superRes\":\"DRV:60*3\",\"clean\":28"),
        "got {out}"
    );
}

#[test]
fn sec_f03_class_private_fields_read_and_mutated_before_and_after_await() {
    let src = r##"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        class Vault {
            #balance;
            #secret;
            #log;

            constructor(id, initial) {
                this.id = id;
                this.#balance = initial;
                this.#secret = "SEC_" + id;
                this.#log = [];
            }

            static inspect(vault) {
                return `${vault.id}:${vault.#balance}:${vault.#secret}:${vault.#log.length}`;
            }

            async transfer(amount) {
                const preBal = this.#balance;
                const readPriv = () => `${this.#secret}@${this.#balance}`;
                let closedFn = null;
                {
                    const delta = await tick(amount);
                    this.#balance += delta;
                    this.#log.push("add:" + delta);
                    closedFn = () => preBal + "->" + this.#balance;
                }
                let reused;
                const fee = await tick(1);
                if (typeof reused !== "undefined") throw new Error("PRIV_LEAK");
                this.#balance -= fee;
                this.#log.push("fee:" + fee);
                reused = readPriv();
                return {
                    id: this.id,
                    closed: closedFn(),
                    reused,
                    inspected: Vault.inspect(this),
                };
            }
        }

        async function runVaults() {
            const vaults = [];
            for (let i = 0; i < 6; i++) vaults.push(new Vault("V" + i, i * 100));
            const r1 = await Promise.all(vaults.map((v, i) => v.transfer((i + 1) * 10)));
            const r2 = await Promise.all(vaults.map((v, i) => v.transfer(5 + i)));
            return { r1_0: r1[0], r2_0: r2[0], r2_5: r2[5] };
        }

        globalThis.__out = "pending";
        runVaults()
            .then((res) => { globalThis.__out = JSON.stringify(res); })
            .catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "##;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    // V0: start 0 -> r1(+10,-1)=9 -> r2(+5,-1)=13
    // V5: start 500 -> r1(+60,-1)=559 -> r2(+10,-1)=568
    assert!(
        out.contains("\"r1_0\":{\"id\":\"V0\",\"closed\":\"0->9\",\"reused\":\"SEC_V0@9\",\"inspected\":\"V0:9:SEC_V0:2\"}"),
        "got {out}"
    );
    assert!(
        out.contains("\"r2_0\":{\"id\":\"V0\",\"closed\":\"9->13\",\"reused\":\"SEC_V0@13\",\"inspected\":\"V0:13:SEC_V0:4\"}"),
        "got {out}"
    );
    assert!(
        out.contains("\"r2_5\":{\"id\":\"V5\",\"closed\":\"559->568\",\"reused\":\"SEC_V5@568\",\"inspected\":\"V5:568:SEC_V5:4\"}"),
        "got {out}"
    );
}

#[test]
fn sec_f04_async_rest_params_default_exprs_and_spread_calls_with_closures() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function sumSpread(...nums) {
            let total = 0;
            for (const n of nums) total += await tick(n);
            return total;
        }

        async function restAndDefaults(a, b = a * 2, { k = b + 1 } = {}, ...rest) {
            const readParams = () => `${a}:${b}:${k}:${rest.length}`;
            let closedFn = null;
            {
                const sub = await sumSpread(...rest, a, b);
                closedFn = () => sub + k;
                await tick(0);
            }
            let reused;
            const expanded = [a, b, ...rest];
            const tail = await tick(expanded.join(","));
            if (typeof reused !== "undefined") throw new Error("REST_LEAK");
            reused = tail;
            return {
                params: readParams(),
                closed: closedFn(),
                reused,
            };
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [
                await restAndDefaults(3),
                await restAndDefaults(4, 10),
                await restAndDefaults(2, undefined, { k: 50 }, 5, 6, 7),
                await restAndDefaults(1, 2, undefined, 10, 20),
                await restAndDefaults(5, 3, { k: 9 }, 1, 2, 3, 4),
            ];
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 2, "expected both rest/spread async fns compiled, got {compiled}");
    // Case 0: a=3, b=6, k=7, rest=[] -> sub=3+6=9 -> closed=16
    assert!(
        out.contains("\"params\":\"3:6:7:0\",\"closed\":16,\"reused\":\"3,6\""),
        "got {out}"
    );
    // Case 2: a=2, b=4, k=50, rest=[5,6,7] -> sub=5+6+7+2+4=24 -> closed=74
    assert!(
        out.contains("\"params\":\"2:4:50:3\",\"closed\":74,\"reused\":\"2,4,5,6,7\""),
        "got {out}"
    );
}

#[test]
fn sec_f05_async_arguments_object_with_closures_await_and_compiled_caller() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        // Uses `arguments` (clean interpreter fallback) while invoked from compiled async caller!
        async function withArgs(a, b) {
            const readArgs = () => `${arguments.length}:${arguments[0]}:${arguments[2]}`;
            const spread = [...arguments];
            let closedFn = null;
            {
                const sum = await tick(spread.reduce((x, y) => x + y, 0));
                closedFn = () => sum + (a || 0) + (b || 0);
                await tick(0);
            }
            let reused;
            const lenAfter = await tick(arguments.length);
            if (typeof reused !== "undefined") throw new Error("ARGS_LEAK");
            reused = lenAfter;
            return {
                sig: readArgs(),
                closed: closedFn(),
                reused,
            };
        }

        // Compiled async driver exercising varying arities (0, 1, 2, 5 args)
        async function driveArgs(round) {
            const r0 = await withArgs();
            const r1 = await withArgs(10 + round);
            const r2 = await withArgs(1, 2);
            const r5 = await withArgs(1, 2, 3, 4, 5 + round);
            return { r0, r1, r2, r5 };
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let r = 0; r < 6; r++) out.push(await driveArgs(r));
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "expected driveArgs compiled, got {compiled}");
    // r=0: r0={sig:"0:undefined:undefined", closed:0, reused:0}; r5={sig:"5:1:3", closed:(15)+1+2=18, reused:5}
    assert!(
        out.contains("\"r0\":{\"sig\":\"0:undefined:undefined\",\"closed\":0,\"reused\":0}"),
        "got {out}"
    );
    assert!(
        out.contains("\"r5\":{\"sig\":\"5:1:3\",\"closed\":18,\"reused\":5}"),
        "got {out}"
    );
}

#[test]
fn sec_f06_high_register_pressure_28_locals_8_sequential_awaits_closed_blocks() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function highRegPressure28(seed) {
            // 28 distinct local variables live across 8 sequential awaits!
            let v01 = seed + 1, v02 = seed + 2, v03 = seed + 3, v04 = seed + 4;
            let v05 = seed + 5, v06 = seed + 6, v07 = seed + 7, v08 = seed + 8;
            let v09 = seed + 9, v10 = seed + 10, v11 = seed + 11, v12 = seed + 12;
            let v13 = seed + 13, v14 = seed + 14, v15 = seed + 15, v16 = seed + 16;
            let v17 = seed + 17, v18 = seed + 18, v19 = seed + 19, v20 = seed + 20;
            let v21 = seed + 21, v22 = seed + 22, v23 = seed + 23, v24 = seed + 24;
            let v25 = seed + 25, v26 = seed + 26, v27 = seed + 27, v28 = seed + 28;

            const readers = [];
            {
                const b1 = await tick(v01 + v28);
                readers.push(() => b1);
            }
            v02 += await tick(1);
            {
                const b2 = await tick(v05 + v24);
                readers.push(() => b2);
            }
            v10 += await tick(2);
            {
                let u1, u2;
                const b3 = await tick(v12 + v17);
                if (typeof u1 !== "undefined" || typeof u2 !== "undefined") throw new Error("PRESSURE_LEAK_1");
                u1 = b3; u2 = v15;
                readers.push(() => u1 + u2);
            }
            v20 += await tick(3);
            {
                let u3, u4;
                const b4 = await tick(v25 + v26);
                if (typeof u3 !== "undefined" || typeof u4 !== "undefined") throw new Error("PRESSURE_LEAK_2");
                u3 = b4; u4 = 0;
                readers.push(() => u3 + u4);
            }
            const lastTick = await tick(4);

            const sum28 =
                v01 + v02 + v03 + v04 + v05 + v06 + v07 + v08 +
                v09 + v10 + v11 + v12 + v13 + v14 + v15 + v16 +
                v17 + v18 + v19 + v20 + v21 + v22 + v23 + v24 +
                v25 + v26 + v27 + v28 + lastTick;

            return { sum28, r: readers.map((f) => f()) };
        }

        globalThis.__out = "pending";
        (async () => {
            const out = [];
            for (let s = 0; s < 6; s++) out.push(await highRegPressure28(s));
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;
    let (out, compiled) = eval_async_parity(src);
    assert!(compiled >= 1, "compiled={compiled}");
    // s=0: sum(1..28) = 28*29/2 = 406; +1(v02)+2(v10)+3(v20)+4(lastTick) = 416!
    // readers: b1=1+28=29; b2=5+24=29; b3+v15=29+15=44; b4=25+26=51
    assert!(
        out.contains("\"sum28\":416,\"r\":[29,29,44,51]"),
        "got {out}"
    );
}

#[test]
fn sec_f07_realistic_preview_order_draft_20_runs_same_vm_bigint_map_set_try_catch() {
    let setup = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        const SCALE = 10000n;
        function mulBps(amountScaled, bps) {
            return (amountScaled * BigInt(bps)) / 10000n;
        }

        async function fetchCatalog(region) {
            return await tick([
                { sku: "VALV_01", unitScaled: 1250000n, category: "hidraulica", region },
                { sku: "BOMB_02", unitScaled: 4800000n, category: "motores", region },
                { sku: "SELO_03", unitScaled: 350000n, category: "vedacao", region },
            ]);
        }

        async function previewOrderDraft(req) {
            const warnings = [];
            let tierRule = null;
            let ruleAudit = null;

            if (req.tier === "enterprise") {
                const row = await tick({ id: "ent", discountBps: 1200, tag: "ENT_RULE" });
                const findMatch = (xs) => xs.find((x) => x.id === row.id);
                ruleAudit = () => row.tag + ":" + row.discountBps;
                tierRule = findMatch(await tick([{ id: "ent", bps: row.discountBps }]));
            } else if (req.tier === "partner") {
                const row = await tick({ id: "prt", discountBps: 800, tag: "PRT_RULE" });
                const findMatch = (xs) => xs.find((x) => x.id === row.id);
                ruleAudit = () => row.tag + ":" + row.discountBps;
                tierRule = findMatch(await tick([{ id: "prt", bps: row.discountBps }]));
            } else if (req.tier === "direct") {
                const row = await tick({ id: "dir", discountBps: 300, tag: "DIR_RULE" });
                ruleAudit = () => row.tag + ":" + row.discountBps;
                tierRule = await tick({ id: "dir", bps: row.discountBps });
            } else {
                const row = await tick({ id: "std", discountBps: 0, tag: "STD_RULE" });
                ruleAudit = () => row.tag + ":" + row.discountBps;
                tierRule = { id: "std", bps: 0 };
            }

            // Reused uninitialized `let` slots across `await` (exact incident 94e1fafa shape!)
            let commissionBps = 500;
            if (req.checkIndustry) {
                let customerIndustryCommissionRate;
                const fetched = await tick(req.industryOverrideBps);
                if (typeof customerIndustryCommissionRate !== "undefined") {
                    throw new Error("COMMISSION_SLOT_CORRUPTED");
                }
                if (fetched !== undefined) {
                    customerIndustryCommissionRate = fetched;
                    commissionBps = customerIndustryCommissionRate;
                }
            }

            const catalog = await fetchCatalog(req.region);
            const catMap = new Map();
            for (const c of catalog) catMap.set(c.sku, c);

            const seenCategories = new Set();
            let subtotalScaled = 0n;
            for (const line of req.lines) {
                try {
                    const prod = catMap.get(line.sku);
                    if (!prod) throw new Error("UNKNOWN_SKU:" + line.sku);
                    if (line.qty <= 0) throw new RangeError("BAD_QTY:" + line.qty);
                    seenCategories.add(prod.category);
                    subtotalScaled += prod.unitScaled * BigInt(line.qty);
                } catch (e) {
                    warnings.push(e.message);
                }
            }

            const discountScaled = mulBps(subtotalScaled, tierRule.bps);
            const netScaled = subtotalScaled - discountScaled;
            const commissionScaled = mulBps(netScaled, commissionBps);

            return JSON.stringify({
                id: req.id,
                audit: ruleAudit(),
                commissionBps,
                categories: seenCategories.size,
                subtotal: (subtotalScaled / SCALE).toString(),
                discount: (discountScaled / SCALE).toString(),
                net: (netScaled / SCALE).toString(),
                commission: (commissionScaled / SCALE).toString(),
                warnings,
            });
        }

        const tiers = ["enterprise", "partner", "direct", "standard"];
        globalThis.__runOrder = (i) => {
            const req = {
                id: i,
                tier: tiers[i % 4],
                region: i % 2 === 0 ? "SP" : "MG",
                checkIndustry: true,
                industryOverrideBps: i % 3 === 0 ? 750 : undefined,
                lines: [
                    { sku: "VALV_01", qty: (i % 5) + 1 },
                    { sku: "BOMB_02", qty: (i % 3) + 1 },
                    { sku: i % 4 === 0 ? "INVALID_SKU" : "SELO_03", qty: 2 },
                ],
            };
            globalThis.__out = "pending";
            previewOrderDraft(req)
                .then((res) => { globalThis.__out = res; })
                .catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
        };
    "#;

    let mut ivm = Vm::new();
    ivm.jit_enabled = false;
    ivm.eval(setup).expect("interp setup");

    let cn = Arc::new(AtomicUsize::new(0));
    let ca = Arc::new(AtomicUsize::new(0));
    let mut jvm = Vm::new();
    jvm.jit_threshold = 1;
    jvm.missing_stub_enabled = true;
    jvm.set_jit_backend(Box::new(AsyncBaselineBackend::new(cn, ca.clone())));
    jvm.eval(setup).expect("jit setup");

    let mut first_out = String::new();
    let mut last_out = String::new();
    for i in 0..20 {
        let call = format!("globalThis.__runOrder({i});");
        ivm.eval(&call).expect("interp run");
        ivm.drain_microtasks();
        let iv = ivm.eval("globalThis.__out").unwrap();
        let iref = ivm.val_to_rust_string(iv);

        jvm.eval(&call).expect("jit run");
        jvm.drain_microtasks();
        assert_eq!(jvm.jit_depth, 0, "jit_depth leaked on run {i}");
        let jv = jvm.eval("globalThis.__out").unwrap();
        let jout = jvm.val_to_rust_string(jv);

        assert_eq!(jout, iref, "mismatch on previewOrderDraft run {i}");
        assert!(!jout.contains("UNCAUGHT:"), "run {i} failed: {jout}");
        assert!(!jout.contains("COMMISSION_SLOT_CORRUPTED"), "run {i}: {jout}");
        if i == 0 {
            first_out = jout;
        } else if i == 19 {
            last_out = jout;
        }
    }
    assert!(
        ca.load(Ordering::Relaxed) >= 2,
        "expected previewOrderDraft + fetchCatalog compiled, got {}",
        ca.load(Ordering::Relaxed)
    );
    // Run 0: tier=enterprise(1200 bps), commissionBps=750, lines=VALV_01(1*125)+BOMB_02(1*480)+INVALID -> subtotal=605
    assert!(
        first_out.contains("\"id\":0,\"audit\":\"ENT_RULE:1200\",\"commissionBps\":750,\"categories\":2,\"subtotal\":\"605\",\"discount\":\"72\",\"net\":\"532\",\"commission\":\"39\",\"warnings\":[\"UNKNOWN_SKU:INVALID_SKU\"]"),
        "got {first_out}"
    );
    // Run 19: 19%4=3(standard,0 bps), 19%3=1(undefined -> default 500 bps), lines=VALV(5*125=625)+BOMB(2*480=960)+SELO(2*35=70) -> subtotal=1655
    assert!(
        last_out.contains("\"id\":19,\"audit\":\"STD_RULE:0\",\"commissionBps\":500,\"categories\":3,\"subtotal\":\"1655\",\"discount\":\"0\",\"net\":\"1655\",\"commission\":\"82\",\"warnings\":[]"),
        "got {last_out}"
    );
}

#[test]
fn sec_f08_sandbox_max_fuel_async_gen_loop_terminates_cleanly_without_panic() {
    let mut vm = Vm::new();
    vm.configure_sandbox(SandboxConfig {
        max_fuel: Some(80_000),
        ..SandboxConfig::default()
    });
    vm.jit_threshold = 1;
    vm.missing_stub_enabled = true;
    let cn = Arc::new(AtomicUsize::new(0));
    let ca = Arc::new(AtomicUsize::new(0));
    vm.set_jit_backend(Box::new(AsyncBaselineBackend::new(cn, ca.clone())));

    let res = vm.eval(
        r#"
        globalThis.__caught = 0;
        async function fuelSpin() {
            let captured = await Promise.resolve(1);
            const reader = () => captured;
            try {
                while (true) {
                    captured = (captured + 1) | 0;
                    if (reader() < 0) break;
                }
            } catch (_e) {
                globalThis.__caught = 1;
            }
            return captured;
        }
        fuelSpin();
    "#,
    );
    vm.drain_microtasks();
    assert!(
        res.is_err() || vm.is_sandbox_terminated(),
        "infinite loop inside async Gen JIT must terminate under max_fuel"
    );
    assert!(
        matches!(
            vm.termination_reason(),
            Some(TerminationReason::FuelExhausted { .. })
        ),
        "expected FuelExhausted, got {:?}",
        vm.termination_reason()
    );
    let caught_sym = vm.interner.intern("__caught");
    assert_eq!(
        vm.get_global(caught_sym),
        Some(Value::from_int(0)),
        "FuelExhausted must be uncatchable by JS try/catch"
    );
    assert!(ca.load(Ordering::Relaxed) >= 1, "expected fuelSpin compiled");

    // Reset sandbox cleanly and prove VM recovers for a normal async request!
    vm.reset_for_reuse();
    assert!(vm.termination_reason().is_none());
    vm.eval(
        r#"
        globalThis.__recovered = "pending";
        async function healthyAfterReset(x) {
            const a = await Promise.resolve(x + 10);
            const b = await Promise.resolve(a * 2);
            return b;
        }
        healthyAfterReset(11).then((v) => { globalThis.__recovered = String(v); });
    "#,
    )
    .expect("eval after reset_for_reuse");
    vm.drain_microtasks();
    assert!(!vm.is_sandbox_terminated());
    let rec = vm.eval("globalThis.__recovered").expect("read __recovered");
    assert_eq!(vm.val_to_rust_string(rec), "42");
}

#[test]
fn sec_f09_sandbox_max_heap_bytes_async_oom_terminates_cleanly_without_panic() {
    let mut vm = Vm::new();
    vm.configure_sandbox(SandboxConfig {
        max_heap_bytes: Some(2 * 1024 * 1024),
        ..SandboxConfig::default()
    });
    vm.jit_threshold = 1;
    vm.missing_stub_enabled = true;
    let cn = Arc::new(AtomicUsize::new(0));
    let ca = Arc::new(AtomicUsize::new(0));
    vm.set_jit_backend(Box::new(AsyncBaselineBackend::new(cn, ca.clone())));

    let res = vm.eval(
        r#"
        globalThis.__caught = 0;
        async function oomBomb() {
            const seed = await Promise.resolve("oom_");
            const sink = [];
            try {
                for (let i = 0; i < 200000; i++) {
                    sink.push({ id: i, buf: new Array(256).fill(seed + i) });
                }
            } catch (_e) {
                globalThis.__caught = 1;
            }
            return sink.length;
        }
        oomBomb();
    "#,
    );
    vm.drain_microtasks();
    assert!(
        res.is_err() || vm.is_sandbox_terminated(),
        "unbounded allocation inside async Gen JIT must terminate under max_heap_bytes"
    );
    assert!(
        matches!(
            vm.termination_reason(),
            Some(TerminationReason::OutOfMemory { .. })
        ),
        "expected OutOfMemory, got {:?}",
        vm.termination_reason()
    );
    let caught_sym = vm.interner.intern("__caught");
    assert_eq!(
        vm.get_global(caught_sym),
        Some(Value::from_int(0)),
        "OutOfMemory must be uncatchable by JS try/catch"
    );
    assert!(ca.load(Ordering::Relaxed) >= 1, "expected oomBomb compiled");
}

#[test]
fn sec_f10_sandbox_realistic_preview_order_draft_under_fuel_and_heap_limits() {
    let src = r#"
        const tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));

        async function sandboxedDraft(reqId, tier) {
            let audit = null;
            let bps = 0;
            if (tier === "vip") {
                const row = await tick({ id: "v", bps: 1000, tag: "VIP" });
                audit = () => row.tag + ":" + row.bps;
                bps = (await tick([row])).find((x) => x.id === row.id).bps;
            } else if (tier === "pro") {
                const row = await tick({ id: "p", bps: 500, tag: "PRO" });
                audit = () => row.tag + ":" + row.bps;
                bps = (await tick([row])).find((x) => x.id === row.id).bps;
            } else {
                const row = await tick({ id: "s", bps: 0, tag: "STD" });
                audit = () => row.tag + ":" + row.bps;
                bps = row.bps;
            }

            let overrideRate;
            const ext = await tick(reqId % 2 === 0 ? 250 : undefined);
            if (typeof overrideRate !== "undefined") throw new Error("SANDBOX_SLOT_LEAK");
            if (ext !== undefined) overrideRate = ext;

            const totals = new Map();
            const cats = new Set();
            let gross = 0n;
            for (const item of [
                { cat: "A", cents: 15000n },
                { cat: "B", cents: 25000n },
                { cat: "A", cents: 10000n },
            ]) {
                gross += item.cents;
                cats.add(item.cat);
                totals.set(item.cat, (totals.get(item.cat) || 0n) + item.cents);
            }
            const disc = (gross * BigInt(bps)) / 10000n;
            const net = gross - disc;
            return `${reqId}|${audit()}|${overrideRate ?? -1}|${cats.size}|${totals.get("A").toString()}|${net.toString()}`;
        }

        globalThis.__out = "pending";
        (async () => {
            const tiers = ["vip", "pro", "std"];
            const out = [];
            for (let i = 0; i < 10; i++) {
                out.push(await sandboxedDraft(i, tiers[i % 3]));
            }
            globalThis.__out = JSON.stringify(out);
        })().catch((e) => { globalThis.__out = "UNCAUGHT:" + e.message; });
    "#;

    let cfg = SandboxConfig {
        max_fuel: Some(5_000_000),
        max_heap_bytes: Some(16 * 1024 * 1024),
        max_bigint_bits: Some(4096),
        ..SandboxConfig::default()
    };

    // 1. Sandboxed Interpreter
    let mut ivm = Vm::new();
    ivm.jit_enabled = false;
    ivm.configure_sandbox(cfg.clone());
    ivm.eval(src).expect("sandboxed interpreter eval");
    ivm.drain_microtasks();
    assert!(!ivm.is_sandbox_terminated(), "interpreter unexpectedly terminated: {:?}", ivm.termination_reason());
    let iv = ivm.eval("globalThis.__out").unwrap();
    let iref = ivm.val_to_rust_string(iv);

    // 2. Sandboxed Baseline + Gen JIT
    let cn = Arc::new(AtomicUsize::new(0));
    let ca = Arc::new(AtomicUsize::new(0));
    let mut jvm = Vm::new();
    jvm.jit_threshold = 1;
    jvm.missing_stub_enabled = true;
    jvm.configure_sandbox(cfg);
    jvm.set_jit_backend(Box::new(AsyncBaselineBackend::new(cn, ca.clone())));
    jvm.eval(src).expect("sandboxed jit eval");
    jvm.drain_microtasks();
    assert!(!jvm.is_sandbox_terminated(), "jit unexpectedly terminated: {:?}", jvm.termination_reason());
    assert_eq!(jvm.jit_depth, 0, "jit_depth leaked");
    let jv = jvm.eval("globalThis.__out").unwrap();
    let jout = jvm.val_to_rust_string(jv);

    assert_eq!(jout, iref, "sandboxed JIT vs Interpreter mismatch");
    assert!(ca.load(Ordering::Relaxed) >= 1, "expected sandboxedDraft compiled");
    // gross=50000n; i=0 (vip, 1000 bps -> net=45000, override=250); i=9 (vip, 1000 bps -> net=45000, override=-1)
    assert!(jout.contains("\"0|VIP:1000|250|2|25000|45000\""), "got {jout}");
    assert!(jout.contains("\"9|VIP:1000|-1|2|25000|45000\""), "got {jout}");
}

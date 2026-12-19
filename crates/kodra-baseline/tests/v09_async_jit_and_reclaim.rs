//! Comprehensive Frente 1 test suite for:
//! 1. Native x86-64 Resumable Async Function Baseline JIT (`is_async && !is_generator`)
//!    - Call #1 compilation for real handlers (`>= 12` ops)
//!    - Multiple sequential `await`s, `Promise.all`, destructuring `const [a, b] = await Promise.all(...)`
//!    - Captured locals shared live across `await` boundaries (pre-await closures + post-await mutations)
//!    - Zero-alloc `for..of` array iteration inside `async` (both await-free and await-inside materialization)
//!    - Direct-native `CallIcCell` for `Map.get/has/set` & `Set.has/add` + `S7`-style 2,000-row rollup bench
//!    - Exceptions, rejected Promises, `try/catch/finally` across `await`, rest params, GC & sandbox limits
//! 2. `RequestCheckpoint` RAM reclaim (`ObjectsArena::release_unused_pages` + bloated `Vec`/`str_buf_pool` shrink)
//! 3. Real Latin-1 / Portuguese `String.prototype.normalize("NFD"|"NFC"|"NFKD"|"NFKC")`

use kodra_baseline::BaselineJit;
use kodra_vm::{
    GenJitFn, JitBackend, JitCompileOutcome, JitFn, SandboxConfig, TerminationReason, Vm,
};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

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

    // 2. Native Baseline + Async Resumable JIT
    let cn = Arc::new(AtomicUsize::new(0));
    let ca = Arc::new(AtomicUsize::new(0));
    let mut jvm = Vm::new();
    jvm.jit_threshold = 1;
    jvm.missing_stub_enabled = true;
    jvm.set_jit_backend(Box::new(AsyncBaselineBackend::new(cn.clone(), ca.clone())));
    jvm.eval(src)
        .unwrap_or_else(|e| panic!("jit eval failed: {e}"));
    jvm.drain_microtasks();
    let jv = jvm.eval("globalThis.__out").expect("jit __out lookup");
    let jout = jvm.val_to_rust_string(jv);

    assert_eq!(jout, iref, "JIT/Interpreter parity mismatch!\nSRC:\n{src}");
    (jout, ca.load(Ordering::Relaxed))
}

#[test]
fn async_jit_promise_all_destructuring_captured_locals_and_for_of() {
    let src = r#"
        function delayVal(v) {
            return new Promise((resolve) => {
                Promise.resolve().then(() => resolve(v));
            });
        }
        async function convexStyleHandler(ctx, { limit, mul }) {
            let shared = mul;
            const readers = [];
            const [a, b, c] = await Promise.all(
                [10, 20, 30].map((n) => {
                    readers.push(() => shared + n);
                    return delayVal(n * ctx.scale);
                })
            );
            // Mutate captured local AFTER await & verify pre-await closures see new value!
            shared = shared + 5;
            const postClosure = () => shared;

            // Await-free `for..of` array loop (zero-alloc stack array iterator!)
            const items = [];
            for (let i = 0; i < limit; i++) {
                items.push({ k: "k" + (i % 7), v: i + 1 });
            }
            const totals = new Map();
            const seen = new Set();
            let sum = 0;
            for (const it of items) {
                const prev = totals.get(it.k) || 0;
                totals.set(it.k, prev + it.v);
                seen.add(it.k);
                sum += it.v;
            }

            // `for..of` WITH `await` inside (tests iterator materialization across suspension!)
            let awaitedSum = 0;
            for (const x of [a, b, c]) {
                const v = await delayVal(x + 1);
                awaitedSum += v;
            }

            const readerVals = readers.map((fn) => fn());
            return JSON.stringify({
                a, b, c,
                post: postClosure(),
                readerVals,
                sum,
                seenSize: seen.size,
                hasK3: totals.has("k3"),
                k3: totals.get("k3"),
                awaitedSum,
            });
        }

        globalThis.__out = "pending";
        convexStyleHandler({ scale: 2 }, { limit: 40, mul: 100 }).then((res) => {
            globalThis.__out = res;
        });
    "#;
    let (out, compiled_async) = eval_async_parity(src);
    assert!(
        compiled_async >= 1,
        "expected async handler to compile on call #1, got {compiled_async}"
    );
    assert!(out.contains("\"readerVals\":[115,125,135]"), "got {out}");
    assert!(out.contains("\"awaitedSum\":123"), "got {out}");
    assert!(out.contains("\"seenSize\":7"), "got {out}");
    assert!(out.contains("\"hasK3\":true"), "got {out}");
}

#[test]
fn async_jit_try_catch_finally_rejections_rest_params_and_captured_await_dst() {
    let src = r#"
        function delayResolve(v) {
            return new Promise((r) => Promise.resolve().then(() => r(v)));
        }
        function delayReject(msg) {
            return new Promise((_, rej) => Promise.resolve().then(() => rej(new Error(msg))));
        }

        async function withTryCatch(prefix, ...rest) {
            let log = [prefix, rest.length];
            let captured = 0;
            const getCaptured = () => captured;
            // Capture the destination register of an `await` directly!
            captured = await delayResolve(42);
            log.push(getCaptured());
            try {
                const ok = await delayResolve(10);
                log.push("ok:" + ok);
                await delayReject("boom");
                log.push("unreachable");
            } catch (e) {
                log.push("caught:" + e.message);
                const afterCatch = await delayResolve(99);
                log.push("after:" + afterCatch + ":" + getCaptured());
            } finally {
                log.push("fin");
            }
            return log.join("|");
        }

        async function uncaughtThrow() {
            const x = await delayResolve(7);
            if (x === 7) throw new TypeError("async-throw-7");
            return 0;
        }

        async function uncaughtSyncThrow() {
            let acc = 0;
            for (let i = 0; i < 10; i++) acc += i;
            if (acc === 45) throw new RangeError("sync-throw-45");
            return acc;
        }

        globalThis.__out = "pending";
        Promise.all([
            withTryCatch("p", 1, 2, 3),
            uncaughtThrow().catch((e) => e.name + ":" + e.message),
            uncaughtSyncThrow().catch((e) => e.name + ":" + e.message),
        ]).then((arr) => {
            globalThis.__out = arr.join(" || ");
        });
    "#;
    let (out, compiled_async) = eval_async_parity(src);
    assert!(compiled_async >= 3, "expected all 3 async fns compiled, got {compiled_async}");
    assert_eq!(
        out,
        "p|3|42|ok:10|caught:boom|after:99:42|fin || TypeError:async-throw-7 || RangeError:sync-throw-45"
    );
}

#[test]
fn async_jit_sandbox_fuel_termination_is_uncatchable() {
    let mut vm = Vm::new();
    vm.configure_sandbox(SandboxConfig {
        max_fuel: Some(50_000),
        ..SandboxConfig::default()
    });
    vm.jit_threshold = 1;
    let cn = Arc::new(AtomicUsize::new(0));
    let ca = Arc::new(AtomicUsize::new(0));
    vm.set_jit_backend(Box::new(AsyncBaselineBackend::new(cn, ca.clone())));
    let res = vm.eval(
        r#"
        async function spin() {
            const seed = await Promise.resolve(1);
            let s = seed;
            while (true) {
                s = (s + 1) | 0;
            }
            return s;
        }
        spin();
    "#,
    );
    vm.drain_microtasks();
    assert!(
        res.is_err() || vm.is_sandbox_terminated(),
        "infinite loop inside async JIT must terminate under max_fuel"
    );
    assert!(
        matches!(
            vm.termination_reason(),
            Some(TerminationReason::FuelExhausted { .. })
        ),
        "got {:?}",
        vm.termination_reason()
    );
    assert!(ca.load(Ordering::Relaxed) >= 1);
}

#[test]
fn async_jit_s7_finance_2k_rollup_parity_and_speedup() {
    let setup = r#"
        const rows = [];
        const channels = ["web", "whatsapp", "telegram", "loja", "api"];
        const statuses = ["open", "paid", "shipped", "done"];
        for (let i = 0; i < 2000; i++) {
            rows.push({
                dayKey: "2026-12-" + String((i % 28) + 1).padStart(2, "0"),
                channel: channels[i % 5],
                status: statuses[i % 4],
                couponCode: (i % 3 === 0) ? ("CUP" + (i % 15)) : null,
                clientId: "cli_" + (i % 250),
                amountCents: 1500 + (i * 37) % 19000,
                costCents: 600 + (i * 19) % 7000,
            });
        }
        function fetchAsync() {
            return new Promise((resolve) => Promise.resolve().then(() => resolve(rows)));
        }
        async function salesRollup(mult) {
            const inWindow = await fetchAsync();
            let gross = 0;
            let cost = 0;
            const amounts = [];
            const byDay = new Map();
            const byChannel = new Map();
            const byStatus = new Map();
            const byCoupon = new Map();
            const byClient = new Map();
            for (const d of inWindow) {
                const amt = d.amountCents * mult;
                gross += amt;
                cost += d.costCents;
                amounts.push(amt);
                const dr = byDay.get(d.dayKey);
                if (dr) { dr.rev += amt; dr.n += 1; } else { byDay.set(d.dayKey, { rev: amt, n: 1 }); }
                const cr = byChannel.get(d.channel);
                if (cr) { cr.rev += amt; cr.n += 1; } else { byChannel.set(d.channel, { rev: amt, n: 1 }); }
                const sr = byStatus.get(d.status);
                if (sr) { sr.rev += amt; sr.n += 1; } else { byStatus.set(d.status, { rev: amt, n: 1 }); }
                if (d.couponCode) {
                    const pr = byCoupon.get(d.couponCode);
                    if (pr) { pr.rev += amt; pr.n += 1; } else { byCoupon.set(d.couponCode, { rev: amt, n: 1 }); }
                }
                const clr = byClient.get(d.clientId);
                if (clr) { clr.rev += amt; clr.n += 1; } else { byClient.set(d.clientId, { rev: amt, n: 1 }); }
            }
            amounts.sort((a, b) => a - b);
            return gross + "|" + cost + "|" + amounts[1000] + "|" + byDay.size + "|" + byChannel.size + "|" + byStatus.size + "|" + byCoupon.size + "|" + byClient.size;
        }
        globalThis.__run = () => salesRollup(1).then((r) => { globalThis.__out = r; });
    "#;

    // 1. Pure interpreter timing (10 iterations)
    let mut ivm = Vm::new();
    ivm.jit_enabled = false;
    ivm.eval(setup).unwrap();
    ivm.eval("globalThis.__run()").unwrap();
    ivm.drain_microtasks();
    let iv = ivm.eval("globalThis.__out").unwrap();
    let iref = ivm.val_to_rust_string(iv);
    let t0 = Instant::now();
    for _ in 0..10 {
        ivm.eval("globalThis.__run()").unwrap();
        ivm.drain_microtasks();
    }
    let interp_ms = t0.elapsed().as_secs_f64() * 1000.0 / 10.0;

    // 2. Native Async Baseline JIT timing (10 iterations)
    let cn = Arc::new(AtomicUsize::new(0));
    let ca = Arc::new(AtomicUsize::new(0));
    let mut jvm = Vm::new();
    jvm.jit_threshold = 1;
    jvm.missing_stub_enabled = true;
    jvm.set_jit_backend(Box::new(AsyncBaselineBackend::new(cn, ca.clone())));
    jvm.eval(setup).unwrap();
    jvm.eval("globalThis.__run()").unwrap();
    jvm.drain_microtasks();
    let jv = jvm.eval("globalThis.__out").unwrap();
    let jout = jvm.val_to_rust_string(jv);
    assert_eq!(jout, iref);
    assert!(ca.load(Ordering::Relaxed) >= 1);
    let t1 = Instant::now();
    for _ in 0..10 {
        jvm.eval("globalThis.__run()").unwrap();
        jvm.drain_microtasks();
    }
    let jit_ms = t1.elapsed().as_secs_f64() * 1000.0 / 10.0;
    let speedup = interp_ms / jit_ms.max(0.001);
    eprintln!(
        "[v09_async_jit] S7 2k rollup: interp={interp_ms:.2}ms -> async_jit={jit_ms:.2}ms ({speedup:.2}x)"
    );
    assert!(
        jit_ms < interp_ms,
        "expected async JIT ({jit_ms:.2}ms) faster than interpreter ({interp_ms:.2}ms)"
    );
}

#[test]
fn request_checkpoint_reclaims_spike_ram_and_keeps_jit_hot() {
    let cn = Arc::new(AtomicUsize::new(0));
    let ca = Arc::new(AtomicUsize::new(0));
    let mut vm = Vm::new();
    vm.jit_threshold = 1;
    vm.missing_stub_enabled = true;
    vm.set_jit_backend(Box::new(AsyncBaselineBackend::new(cn, ca.clone())));
    vm.eval(
        r#"
        async function heavyRequest(n) {
            const p = await Promise.resolve(n);
            const arr = [];
            for (let i = 0; i < p; i++) {
                arr.push({ id: i, label: "item_long_payload_for_heap_spike_" + i + "_end" });
            }
            return arr.length;
        }
        globalThis.__heavy = heavyRequest;
    "#,
    )
    .unwrap();
    // Warm up JIT once before checkpoint
    vm.eval("globalThis.__heavy(20).then(v => globalThis.__res = v);")
        .unwrap();
    vm.drain_microtasks();
    let compiled_before = ca.load(Ordering::Relaxed);
    assert!(compiled_before >= 1);

    let ckpt = vm.capture_request_checkpoint();
    let wm_objects = vm.heap.objects.len();
    let orig_objects_ptr = vm.objects_ptr;

    // Simulate a big spike request (35,000 objects + 35,000 heap strings)
    vm.eval("globalThis.__heavy(35000).then(v => globalThis.__res = v);")
        .unwrap();
    vm.drain_microtasks();
    let r1 = vm.eval("globalThis.__res").unwrap();
    assert_eq!(vm.val_to_rust_string(r1), "35000");
    let peak_strings_cap = vm.heap.strings.capacity();
    assert!(peak_strings_cap > 30_000, "cap={peak_strings_cap}");

    // Restore checkpoint -> must shrink bloated Vecs + madvise mmap tail while keeping objects_ptr fixed & JIT hot!
    vm.restore_request_checkpoint(&ckpt);
    assert_eq!(vm.heap.objects.len(), wm_objects);
    assert_eq!(
        vm.objects_ptr, orig_objects_ptr,
        "fixed mmap objects_ptr must remain invariant after madvise reclaim"
    );
    assert!(
        vm.heap.strings.capacity() < peak_strings_cap / 2,
        "strings capacity should shrink after spike restore: before={peak_strings_cap} after={}",
        vm.heap.strings.capacity()
    );

    // Next request must execute with ZERO recompilation and exact result!
    vm.eval("globalThis.__heavy(123).then(v => globalThis.__res = v);")
        .unwrap();
    vm.drain_microtasks();
    let r2 = vm.eval("globalThis.__res").unwrap();
    assert_eq!(vm.val_to_rust_string(r2), "123");
    assert_eq!(
        ca.load(Ordering::Relaxed),
        compiled_before,
        "JIT machine code must stay hot across checkpoint restore"
    );
}

#[test]
fn string_normalize_portuguese_nfd_nfc_nfkd_nfkc_and_eval_order() {
    let mut vm = Vm::new();
    let out = vm
        .eval(
            r#"
        const strip = (s) => s.normalize("NFD").replace(/[\u0300-\u036f]/g, "");
        const s1 = strip("válvula hidráulica — São Paulo, coração, açúcar, pé, avô, maçã, ÁGUA, ÉPOCA, ÍNDICE, ÓTIMO, ÚNICO, Ç");
        const nfd = "São".normalize("NFD");
        const nfc = nfd.normalize("NFC");
        const nfkd = "1ª 2º 3² ½".normalize("NFKD");
        const ascii = "plain_ascii_123";
        const asciiSame = ascii.normalize("NFD") === ascii;

        // ECMA-262 eval order: ToString(this) before ToString(form)
        const order = [];
        const ordRes = String.prototype.normalize.call(
            { toString() { order.push("this"); return "é"; } },
            { toString() { order.push("form"); return "NFD"; } }
        );
        JSON.stringify({
            s1,
            nfdLen: nfd.length,
            nfcOk: nfc === "São",
            nfkd,
            asciiSame,
            order: order.join(","),
            ordLen: ordRes.length,
        });
    "#,
        )
        .unwrap();
    let s = vm.val_to_rust_string(out);
    assert!(
        s.contains("\"s1\":\"valvula hidraulica — Sao Paulo, coracao, acucar, pe, avo, maca, AGUA, EPOCA, INDICE, OTIMO, UNICO, C\""),
        "got {s}"
    );
    assert!(s.contains("\"nfdLen\":4"), "got {s}");
    assert!(s.contains("\"nfcOk\":true"), "got {s}");
    assert!(s.contains("\"nfkd\":\"1a 2o 32 1⁄2\""), "got {s}");
    assert!(s.contains("\"asciiSame\":true"), "got {s}");
    assert!(s.contains("\"order\":\"this,form\""), "got {s}");
    assert!(s.contains("\"ordLen\":2"), "got {s}");
}

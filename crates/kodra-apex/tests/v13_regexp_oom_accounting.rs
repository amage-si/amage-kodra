//! Permanent sandbox `--max-heap-mb` accounting regressions for shared `Rc<CompiledRegexInner>`
//! instances across Interpreter and JIT (`ApexBackend`).
//!
//! Verifies:
//! 1. Repeated regex literals (and cached `new RegExp`) inside `Array.prototype.map`
//!    (`native_depth > 0`, where GC MUST NOT run) only charge each shared `CompiledRegexInner`
//!    once (plus any lazy `OnceCell` growth) instead of multiplying `approx_bytes()` by every
//!    wrapper allocation.
//! 2. `reconcile_sandbox_memory_after_gc` deduplicates live `RegExp` wrappers sharing one
//!    `Rc<CompiledRegexInner>` so pre-GC and post-GC byte accounting stay consistent.
//! 3. `RequestCheckpoint` save/restore keeps `charged_regexp_inners` synchronized across requests
//!    even when thread-local `REGEX_CACHE` entries remain warm.
//! 4. Honest OOM control: genuinely distinct live compiled regexes still hit
//!    `TerminationReason::OutOfMemory` under a memory cap.

use kodra_apex::ApexBackend;
use kodra_vm::{SandboxConfig, TerminationReason, Vm};

const MIB: usize = 1024 * 1024;

fn make_sandboxed_vm(jit: bool, max_heap_mb: usize) -> Vm {
    let mut vm = Vm::new();
    vm.jit_enabled = jit;
    if jit {
        vm.set_jit_backend(Box::new(ApexBackend::new()));
    }
    let mut cfg = SandboxConfig::default();
    cfg.max_heap_bytes = Some(max_heap_mb * MIB);
    vm.configure_sandbox(cfg);
    vm
}

#[test]
fn regexp_literals_inside_array_map_dedup_shared_engine_without_unsafe_gc() {
    let setup = r#"
        const N = 6000;
        const rows = new Array(N);
        for (let i = 0; i < N; i++) {
            rows[i] = {
                id: i,
                label: "Rec_" + i + "_Áéîõü-Zone#" + (i % 97),
            };
        }
        function normalizeKey(s) {
            return s
                .normalize("NFD")
                .replace(/[\u0300-\u036f]/g, "")
                .toUpperCase()
                .replace(/[^A-Z0-9]/g, "");
        }
        function buildIndex() {
            const idx = new Map();
            for (let i = 0; i < rows.length; i++) {
                idx.set(normalizeKey(rows[i].label), rows[i].id);
            }
            return idx.size;
        }
    "#;

    for jit in [false, true] {
        for cap_mb in [16usize, 64usize] {
            let mut vm = make_sandboxed_vm(jit, cap_mb);
            vm.eval(setup).expect("setup");
            let gc_before = vm.heap.total_gc_runs;
            // Executes inside Array.prototype.map (native_depth == 1 -> 0 GCs allowed).
            let res = vm.eval("[1].map(() => buildIndex())[0]");
            assert!(
                res.is_ok(),
                "jit={jit} cap_mb={cap_mb} unexpectedly failed: {:?} (termination={:?}, alloc={}, peak={})",
                res.err(),
                vm.sandbox.termination,
                vm.heap.allocated_bytes,
                vm.heap.peak_allocated_bytes,
            );
            assert_eq!(vm.val_to_rust_string(res.unwrap()), "6000");
            assert_eq!(
                vm.heap.total_gc_runs, gc_before,
                "jit={jit} cap_mb={cap_mb} MUST NOT run GC inside native Array.prototype.map"
            );
            assert!(
                vm.sandbox.termination.is_none(),
                "jit={jit} cap_mb={cap_mb} terminated unexpectedly: {:?}",
                vm.sandbox.termination
            );
            assert!(
                vm.heap.peak_allocated_bytes < 12 * MIB,
                "jit={jit} cap_mb={cap_mb} peak_allocated_bytes too high (possible regex overcount): {}",
                vm.heap.peak_allocated_bytes
            );
        }
    }
}

#[test]
fn regexp_literals_and_cached_ctor_direct_loop_under_tight_cap() {
    let script = r#"
        function normalizeDirect(s) {
            const a = s
                .normalize("NFD")
                .replace(/[\u0300-\u036f]/g, "")
                .toUpperCase()
                .replace(/[^A-Z0-9]/g, "");
            const dyn1 = new RegExp("[^A-Z0-9]", "g");
            const dyn2 = new RegExp(dyn1);
            return a.replace(dyn2, "").length;
        }
        let sum = 0;
        for (let i = 0; i < 8000; i++) {
            sum += normalizeDirect("Item_" + i + "_Äöü-" + (i % 53));
        }
        sum
    "#;

    for jit in [false, true] {
        let mut vm = make_sandboxed_vm(jit, 16);
        let res = vm.eval(script);
        assert!(
            res.is_ok(),
            "jit={jit} direct loop failed: {:?} (termination={:?}, alloc={}, peak={})",
            res.err(),
            vm.sandbox.termination,
            vm.heap.allocated_bytes,
            vm.heap.peak_allocated_bytes,
        );
        let n: i64 = vm.val_to_rust_string(res.unwrap()).parse().unwrap();
        assert!(n > 80_000, "unexpected normalized char sum: {n}");
        assert!(vm.sandbox.termination.is_none());
    }
}

#[test]
fn shared_live_regexps_deduplicated_before_and_after_gc_reconciliation() {
    let script = r#"
        globalThis.__live_res = [];
        for (let i = 0; i < 10000; i++) {
            const r1 = /[^A-Z0-9]/g;
            const r2 = /[\u0300-\u036f]/g;
            if (i < 16) {
                // Warm lazy jit_compiled and unicode_compiled OnceCells on the shared Rc.
                "abc-123".replace(r1, "");
                "Áéî".normalize("NFD").replace(r2, "");
            }
            globalThis.__live_res.push(r1, r2);
        }
        globalThis.__live_res.length
    "#;

    for jit in [false, true] {
        let mut vm = make_sandboxed_vm(jit, 32);
        let res = vm.eval(script).expect("10k shared live regexps must fit in 32 MiB");
        assert_eq!(vm.val_to_rust_string(res), "20000");
        let pre_gc_bytes = vm.heap.allocated_bytes;
        assert!(
            pre_gc_bytes < 8 * MIB,
            "jit={jit} pre-GC allocated_bytes overcounted shared engines: {pre_gc_bytes}"
        );

        let _stats = vm.collect_garbage();
        let post_gc_bytes = vm.heap.allocated_bytes;
        assert!(
            post_gc_bytes < 8 * MIB,
            "jit={jit} post-GC reconciled allocated_bytes overcounted shared engines: {post_gc_bytes}"
        );
        // Must still reflect 20,000 real RegExp wrappers (~2.2+ MiB), not zeroed out!
        assert!(
            post_gc_bytes > 1 * MIB,
            "jit={jit} post-GC allocated_bytes suspiciously low: {post_gc_bytes}"
        );
    }
}

#[test]
fn honest_oom_control_distinct_live_compiled_regexps_still_oom() {
    let script = r#"
        const kept = [];
        for (let i = 0; i < 12000; i++) {
            const re = new RegExp("(?:tok_" + i + "_a|tok_" + i + "_b)[0-9]+", "g");
            re.test("tok_" + i + "_a42");
            kept.push(re);
        }
        kept.length
    "#;

    for jit in [false, true] {
        let mut vm = make_sandboxed_vm(jit, 8);
        let res = vm.eval(script);
        assert!(
            res.is_err(),
            "jit={jit} distinct live compiled regexps MUST hit OOM under 8 MiB (alloc={}, peak={})",
            vm.heap.allocated_bytes,
            vm.heap.peak_allocated_bytes,
        );
        assert!(
            matches!(
                vm.sandbox.termination,
                Some(TerminationReason::OutOfMemory { .. })
            ),
            "jit={jit} expected OutOfMemory termination, got {:?}",
            vm.sandbox.termination
        );
    }
}

#[test]
fn request_checkpoint_restore_keeps_regexp_accounting_accurate_across_requests() {
    let setup = r#"
        function runBatch(count) {
            return [1].map(() => {
                let total = 0;
                for (let i = 0; i < count; i++) {
                    const s = ("Row_" + i + "_Áéî-99")
                        .normalize("NFD")
                        .replace(/[\u0300-\u036f]/g, "")
                        .toUpperCase()
                        .replace(/[^A-Z0-9]/g, "");
                    total += s.length;
                }
                return total;
            })[0];
        }
    "#;

    for jit in [false, true] {
        let mut vm = make_sandboxed_vm(jit, 16);
        vm.eval(setup).expect("setup");
        let ckpt = vm.capture_request_checkpoint();

        // Request 1 warms REGEX_CACHE + const_regexp_cache and charges shared engines once.
        let r1 = vm.eval("runBatch(5000)").expect("request 1");
        let s1 = vm.val_to_rust_string(r1);
        assert!(vm.heap.peak_allocated_bytes < 12 * MIB);

        // Restore checkpoint: resets allocated_bytes and rebuilds charged_regexp_inners.
        vm.restore_request_checkpoint(&ckpt);
        let base_alloc = vm.heap.allocated_bytes;

        // A single distinct cached pattern from a fresh request must still charge > 1 KiB
        // (proving restore cleared request-1 entries from charged_regexp_inners).
        let _ = vm
            .eval(r#"const r = new RegExp("distinct_ckpt_probe_[0-9]+", "g"); r.test("distinct_ckpt_probe_1")"#)
            .expect("probe 1");
        let after_req1_probe = vm.heap.allocated_bytes;
        assert!(
            after_req1_probe > base_alloc + 1024,
            "jit={jit} probe 1 must charge compiled regex engine (delta={})",
            after_req1_probe.saturating_sub(base_alloc)
        );

        vm.restore_request_checkpoint(&ckpt);
        let base_alloc2 = vm.heap.allocated_bytes;
        let _ = vm
            .eval(r#"const r = new RegExp("distinct_ckpt_probe_[0-9]+", "g"); r.test("distinct_ckpt_probe_1")"#)
            .expect("probe 2");
        let after_req2_probe = vm.heap.allocated_bytes;
        assert!(
            after_req2_probe > base_alloc2 + 1024,
            "jit={jit} probe 2 after checkpoint restore must still charge cached engine once (delta={})",
            after_req2_probe.saturating_sub(base_alloc2)
        );

        vm.restore_request_checkpoint(&ckpt);
        let r2 = vm.eval("runBatch(5000)").expect("request 2");
        assert_eq!(vm.val_to_rust_string(r2), s1);
        assert!(vm.heap.peak_allocated_bytes < 12 * MIB);
    }
}

#[test]
fn checkpoint_restore_preserves_lazy_module_regexp_compilation_charge() {
    for jit in [false, true] {
        // Distinct pattern namespace per tier so thread-local REGEXP_VM_CACHE starts cold.
        let tag = if jit { "jit" } else { "interp" };
        let setup = format!(
            r#"
            globalThis.__modRes = [];
            for (let i = 0; i < 64; i++) {{
                globalThis.__modRes.push(new RegExp("(?:mod_lazy_{tag}_" + i + "_x|mod_lazy_{tag}_" + i + "_y)[0-9]+", "g"));
            }}
            function warmModuleRegexes() {{
                let hits = 0;
                for (let i = 0; i < globalThis.__modRes.length; i++) {{
                    const re = globalThis.__modRes[i];
                    for (let k = 0; k < 6; k++) {{
                        re.lastIndex = 0;
                        if (re.test("mod_lazy_{tag}_" + i + "_x123")) hits++;
                    }}
                }}
                return hits;
            }}
        "#
        );

        let mut vm = make_sandboxed_vm(jit, 32);
        vm.eval(&setup).expect("setup");
        let ckpt = vm.capture_request_checkpoint();
        let before_warm = vm.heap.allocated_bytes;

        // Request 1 compiles all 64 module-level RegExps (and warms lazy JIT OnceCells).
        let hits = vm.eval("warmModuleRegexes()").expect("warm");
        assert_eq!(vm.val_to_rust_string(hits), "384");

        // Restore checkpoint: `regexp_compiled[0..rx_wm]` stays warm, so `allocated_bytes` MUST
        // reflect the retained compiled engines instead of silently dropping back to `before_warm`.
        vm.restore_request_checkpoint(&ckpt);
        let after_restore = vm.heap.allocated_bytes;
        assert!(
            after_restore > before_warm + 64 * 1024,
            "jit={jit} checkpoint restore undercounted retained compiled module regexes: before={before_warm}, after={after_restore}"
        );
    }
}

#[test]
fn lazy_oncecell_growth_on_uncloned_distinct_regexps_is_charged() {
    for jit in [false, true] {
        // Distinct pattern namespace per tier so thread-local REGEXP_VM_CACHE starts cold.
        let tag = if jit { "jit" } else { "interp" };
        let setup = format!(
            r#"
            const res = [];
            for (let i = 0; i < 128; i++) {{
                // Distinct patterns executed once on ASCII (no Unicode engine yet, no JIT yet).
                const re = new RegExp("u_lazy_{tag}_" + i + "[a-z]+", "g");
                re.test("u_lazy_{tag}_" + i + "abc");
                res.push(re);
            }}
            globalThis.__lazyRes = res;
        "#
        );
        let trigger = format!(
            r#"
            let c = 0;
            for (let k = 0; k < 6; k++) {{
                for (let i = 0; i < globalThis.__lazyRes.length; i++) {{
                    const re = globalThis.__lazyRes[i];
                    re.lastIndex = 0;
                    if (re.test("u_lazy_{tag}_" + i + "abc")) c++;
                    re.lastIndex = 0;
                    if (re.test("é_u_lazy_{tag}_" + i + "abc")) c++;
                }}
            }}
            c
        "#
        );

        let mut vm = make_sandboxed_vm(jit, 32);
        vm.eval(&setup).expect("setup");
        let after_ascii = vm.heap.allocated_bytes;

        // Trigger lazy `unicode_compiled` (+4 KiB each) and lazy `jit_compiled` (+4 KiB each)
        // WITHOUT cloning any RegExp object and WITHOUT running GC.
        let _ = vm.eval(&trigger).expect("trigger lazy growth");
        let after_lazy = vm.heap.allocated_bytes;
        assert!(
            after_lazy > after_ascii + 128 * 2048,
            "jit={jit} lazy OnceCell growth on uncloned distinct regexps was not charged promptly: before={after_ascii}, after={after_lazy}"
        );
    }
}


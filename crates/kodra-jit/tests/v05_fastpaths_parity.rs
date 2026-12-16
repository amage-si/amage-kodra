use kodra_jit::CraneliftJit;
use kodra_vm::{SandboxConfig, TerminationReason, Vm};

fn run_kodra(src: &str, use_jit: bool) -> String {
    let mut vm = Vm::new();
    vm.capture_output = true;
    vm.jit_enabled = use_jit;
    if use_jit {
        vm.set_jit_backend(Box::new(CraneliftJit::new().expect("CraneliftJit init")));
    }
    vm.eval(src)
        .unwrap_or_else(|e| panic!("kodra(jit={use_jit}) failed: {e}\nsource:\n{src}"));
    vm.output_lines.join("\n")
}

fn assert_interp_jit_parity(name: &str, src: &str, expected: &str) {
    let interp = run_kodra(src, false);
    let jit = run_kodra(src, true);
    assert_eq!(
        interp, expected,
        "[{name}] interpreter output mismatch\ninterp:\n{interp}\nexpected:\n{expected}"
    );
    assert_eq!(
        jit, interp,
        "[{name}] JIT output diverged from interpreter\njit:\n{jit}\ninterp:\n{interp}"
    );
}

#[test]
fn map_set_fastpaths_resize_delete_edge_keys_and_proto_invalidation() {
    assert_interp_jit_parity(
        "map_set_fastpaths",
        r#"
        function runMapSet(n) {
          const m = new Map();
          const s = new Set();
          for (let i = 0; i < n; i++) {
            const k = "k_" + i;
            m.set(k, i * 3);
            s.add(k);
          }
          // Update existing keys & check long uninterned (>32B) keys
          const longKey = "long_uninterned_key_exceeding_32_bytes_prefix_" + n;
          m.set(longKey, 777);
          s.add(longKey);

          let sum = 0;
          for (let i = 0; i < n; i++) {
            const k = "k_" + i;
            if (m.has(k) && s.has(k)) {
              const v = m.get(k);
              m.set(k, v + 1);
              sum += m.get(k);
            }
          }
          sum += m.get(longKey) + (s.has(longKey) ? 10 : 0);

          // Delete & re-probe to verify L1 hint table never returns deleted entries
          m.delete("k_10");
          s.delete("k_10");
          const afterDel = (m.has("k_10") ? 1 : 0) + (m.get("k_10") === undefined ? 2 : 0) + (s.has("k_10") ? 4 : 0);

          // Edge keys: -0 / +0, NaN, int, BigInt, null, undefined
          m.set(-0, 100);
          m.set(NaN, 200);
          m.set(42, 300);
          m.set(99n, 400);
          m.set(null, 500);
          m.set(undefined, 600);
          const edgeSum = m.get(+0) + m.get(NaN) + m.get(42) + m.get(99n) + m.get(null) + m.get(undefined);

          m.clear();
          s.clear();
          const afterClear = m.size + s.size + (m.has("k_0") ? 1 : 0) + (s.has("k_0") ? 2 : 0);
          return sum + "|" + afterDel + "|" + edgeSum + "|" + afterClear;
        }
        // Warm up across multiple sizes (64, 1024, 2048 hint-table tiers)
        console.log(runMapSet(40));
        console.log(runMapSet(80));
        console.log(runMapSet(1200));

        // Prototype epoch invalidation check
        function getFromMap(mp, k) { return mp.get(k); }
        const mp = new Map([["a", 11]]);
        for (let i = 0; i < 10; i++) getFromMap(mp, "a");
        const beforeMut = getFromMap(mp, "a");
        const origGet = Map.prototype.get;
        Map.prototype.get = function(k) { return origGet.call(this, k) + 1000; };
        const afterMut = getFromMap(mp, "a");
        Map.prototype.get = origGet;
        console.log(beforeMut + "," + afterMut);
        "#,
        "3167|2|2100|0\n10347|2|2100|0\n2160187|2|2100|0\n11,1011",
    );
}

#[test]
fn string_intrinsics_unicode_replace_all3_and_45kb_char_code_at() {
    assert_interp_jit_parity(
        "string_intrinsics_and_replace_all3",
        r#"
        function escapeHtml(s) {
          return s.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
        }
        // Overlapping chain MUST NOT fuse as disjoint!
        function overlapChain(s) {
          return s.replaceAll("a", "b").replaceAll("b", "c").replaceAll("c", "d");
        }
        function specialSub(s) {
          return s.replaceAll("x", "[$&]");
        }
        function trimFn(s) { return s.trim(); }
        function lowerFn(s) { return s.toLowerCase(); }
        function tagFilter(t) { return t.startsWith("amage-") || t === "oferta-dia"; }
        function endsFn(t) { return t.endsWith(".ts"); }
        function lenGt0(w) { return w.length > 0; }
        function scanAscii(s) {
          let h = 0;
          for (let i = 0; i < s.length; i++) {
            h = (h + s.charCodeAt(i)) | 0;
          }
          return h;
        }
        function sliceAndChar(s, i, j) {
          return s.charAt(i).charCodeAt(0) + "|" + s.charCodeAt(i) + "|" + s.codePointAt(i) + "|" + s.slice(i, j) + "|" + s.substring(i, j) + "|" + s.indexOf("b");
        }

        // Warmup all JIT fast paths
        for (let i = 0; i < 10; i++) {
          escapeHtml("  Promoção & Entrega <Rápida>  ");
          overlapChain("abc");
          specialSub("axb");
          trimFn("  hi  ");
          lowerFn("ÁÉÍÓÚ — ABC");
          tagFilter("amage-1");
          endsFn("main.ts");
          lenGt0("x");
          scanAscii("hello");
          sliceAndChar("abcde", 1, 4);
        }

        const longHtml = "x".repeat(260) + "&<>";
        console.log(escapeHtml("Promoção & Entrega <Rápida>"));
        console.log(escapeHtml("no-special-chars"));
        console.log(escapeHtml(longHtml).length);
        console.log(overlapChain("a-b-c"));
        console.log(specialSub("axb"));
        console.log("[" + trimFn("  ok  ") + "][" + trimFn("\u00A0nb\uFEFF") + "][" + trimFn("clean") + "]");
        console.log(lowerFn("Promoção — RÁPIDA") + "|" + lowerFn("ΩMEGA"));
        console.log(tagFilter("amage-9"), tagFilter("oferta-dia"), tagFilter("other"), endsFn("a.ts"), endsFn("a.js"));
        console.log(lenGt0(""), lenGt0("a"), lenGt0("😀"), lenGt0([]), lenGt0([1]), lenGt0({ length: 2 }));
        console.log(sliceAndChar("abcdef", 1, 4));
        console.log(sliceAndChar("a😀b", 1, 3));
        console.log(sliceAndChar("abc", -2, 10));

        // 45 KB ASCII O(1) charCodeAt regression (acorn R3/L3)
        const big = "abcdefghij".repeat(4500);
        console.log(scanAscii(big));

        // Prototype mutation invalidates String.prototype fast paths
        const origSw = String.prototype.startsWith;
        String.prototype.startsWith = function() { return true; };
        console.log(tagFilter("never-matches"));
        String.prototype.startsWith = origSw;
        "#,
        "Promoção &amp; Entrega &lt;Rápida&gt;\nno-special-chars\n273\nd-d-d\na[x]b\n[ok][nb][clean]\npromoção — rápida|ωmega\ntrue true false true false\nfalse true true false true true\n98|98|98|bcd|bcd|1\n55357|55357|128512|😀b|😀b|3\nNaN|NaN|undefined|bc|abc|1\n4567500\ntrue",
    );
}

#[test]
fn array_join_and_filter_map_reduce_fusion_edge_cases() {
    assert_interp_jit_parity(
        "arr_join_and_fmr",
        r#"
        function runFmr(arr, mul, init) {
          return arr
            .filter((x) => x.ok)
            .map((x) => x.v * mul)
            .reduce((acc, v) => acc + v, init);
        }
        // Must NOT mis-fuse when callback inspects post-filter index!
        function runFmrWithIdx(arr) {
          return arr
            .filter((x) => x.ok)
            .map((x, idx) => x.v + idx * 100)
            .reduce((acc, v) => acc + v, 0);
        }
        // Truthy non-boolean filter predicate (must bail cleanly to exact JS semantics)
        function runFmrTruthy(arr) {
          return arr
            .filter((x) => x.flag)
            .map((x) => x.v + 1)
            .reduce((acc, v) => acc + v, 0);
        }
        function joinArr(a, sep) { return a.join(sep); }

        const items = [
          { ok: true, v: 2, flag: 1 },
          { ok: false, v: 99, flag: 0 },
          { ok: true, v: 5, flag: "yes" },
          { ok: true, v: 10, flag: "" },
        ];
        for (let i = 0; i < 12; i++) {
          runFmr(items, 2, 0);
          runFmrWithIdx(items);
          runFmrTruthy(items);
          joinArr(["a", "b", "c"], "-");
        }
        console.log(runFmr(items, 3, 10));
        console.log(runFmrWithIdx(items));
        console.log(runFmrTruthy(items));

        // Empty array and non-array-shape (custom property on array) bailout parity
        const empty = [];
        const customArr = [{ ok: true, v: 4 }, { ok: true, v: 6 }];
        customArr.extra = 1;
        console.log(runFmr(empty, 2, 7) + "|" + runFmr(customArr, 2, 0));

        // Join edge cases: empty, single, mixed null/undefined/holes/numbers
        console.log("[" + joinArr([], ",") + "][" + joinArr(["only"], "|") + "][" + joinArr(["a", null, undefined, 42, "z"], "-") + "]");

        // Prototype mutation invalidates FMR fusion
        const origFilter = Array.prototype.filter;
        Array.prototype.filter = function() { return [{ ok: true, v: 100 }]; };
        console.log(runFmr(items, 2, 0));
        Array.prototype.filter = origFilter;
        "#,
        "61\n317\n9\n7|20\n[][only][a---42-z]\n200",
    );
}

#[test]
fn pure_obj_cmp2_sort_overflow_floats_and_deopt_parity() {
    assert_interp_jit_parity(
        "pure_obj_cmp2",
        r#"
        function cmpRecord(a, b) {
          if (a.priority !== b.priority) return a.priority - b.priority;
          if (a.createdAt !== b.createdAt) return b.createdAt - a.createdAt;
          return a.id - b.id;
        }

        const recs = [
          { id: 1, priority: 2, createdAt: 100 },
          { id: 2, priority: 1, createdAt: 50 },
          { id: 3, priority: 1, createdAt: 200 },
          { id: 4, priority: 1, createdAt: 200 },
          { id: 0, priority: 1, createdAt: 200 },
        ];
        // Warmup cmpRecord into compile_pure_obj_cmp2
        for (let i = 0; i < 10; i++) recs.slice().sort(cmpRecord);

        const sorted = recs.slice().sort(cmpRecord);
        console.log(sorted.map((r) => r.id).join(","));

        // Direct calls: i32 overflow (2e9 - (-2e9) = 4e9), floats, NaN, -0/+0, mixed shape & short-circuit
        const bigA = { id: 1, priority: 2000000000, createdAt: 0 };
        const bigB = { id: 2, priority: -2000000000, createdAt: 0 };
        console.log(cmpRecord(bigA, bigB));

        const fltA = { id: 1, priority: 1.5, createdAt: 10 };
        const fltB = { id: 2, priority: 1.25, createdAt: 10 };
        console.log(cmpRecord(fltA, fltB));

        const zeroA = { id: 3, priority: -0, createdAt: 10.5 };
        const zeroB = { id: 4, priority: +0, createdAt: 10.5 };
        console.log(cmpRecord(zeroA, zeroB));

        const nanA = { id: 1, priority: NaN, createdAt: 1 };
        const nanB = { id: 2, priority: NaN, createdAt: 2 };
        console.log(Number.isNaN(cmpRecord(nanA, nanB)));

        // Short-circuit: priority differs so non-numeric createdAt must NOT trigger coercion error
        const scA = { id: 1, priority: 5, createdAt: { valueOf() { throw new Error("must not run"); } } };
        const scB = { id: 2, priority: 2, createdAt: 0 };
        console.log(cmpRecord(scA, scB));

        // Different shape (extra property) triggers clean deopt to interpreter
        const diffA = { id: 10, priority: 1, createdAt: 50, extra: true };
        const diffB = { id: 20, priority: 1, createdAt: 50 };
        console.log(cmpRecord(diffA, diffB));
        "#,
        "0,3,4,2,1\n4000000000\n0.25\n-1\ntrue\n3\n-10",
    );
}

#[test]
fn fmr_inline_loop_enforces_wave4_sandbox_fuel_limit() {
    let mut vm = Vm::new();
    vm.jit_enabled = true;
    vm.set_jit_backend(Box::new(CraneliftJit::new().expect("CraneliftJit init")));
    // First warm up and compile `runBig` cleanly with generous fuel
    vm.eval(
        r#"
        const BIG = [];
        for (let i = 0; i < 20000; i++) BIG.push({ ok: true, v: i & 7 });
        function runBig(arr) {
          return arr.filter((x) => x.ok).map((x) => x.v + 1).reduce((s, v) => s + v, 0);
        }
        for (let w = 0; w < 10; w++) runBig(BIG.slice(0, 100));
        "#,
    )
    .expect("warmup should succeed");

    // Now install tight fuel budget and ensure FMR fast path terminates uncatchably with FuelExhausted!
    vm.configure_sandbox(SandboxConfig {
        max_fuel: Some(500),
        ..SandboxConfig::default()
    });
    let err = vm
        .eval(
            r#"
            try {
              let total = 0;
              for (let r = 0; r < 100; r++) total += runBig(BIG);
              total;
            } catch (e) {
              "caught:" + e;
            }
            "#,
        )
        .expect_err("expected FuelExhausted termination, got Ok");
    assert!(
        matches!(err.termination, Some(TerminationReason::FuelExhausted { .. })),
        "FMR fast path must honor Wave 4 uncatchable FuelExhausted, got {:?}",
        err.termination
    );
    assert_eq!(vm.jit_depth, 0, "jit_depth must unwind cleanly to 0");
}

#[test]
fn sparse_array_hole_get_elem_never_leaks_empty_sentinel() {
    // Directly inject a `Value::EMPTY` sparse hole into a dense array's backing storage
    // (simulating `@t262-core`'s sparse-hole representation) and verify JIT `Op::GetElem`
    // branches to `slow` instead of leaking `Value::EMPTY`!
    let mut outputs = Vec::new();
    for use_jit in [false, true] {
        let mut vm = Vm::new();
        vm.capture_output = true;
        vm.jit_enabled = use_jit;
        if use_jit {
            vm.set_jit_backend(Box::new(CraneliftJit::new().expect("CraneliftJit init")));
        }
        vm.eval(
            r#"
            globalThis.__arr = [10, 20, 30];
            function readAll(arr) {
              const out = [];
              for (let i = 0; i < arr.length; i++) {
                const v = arr[i];
                out.push(v === undefined ? "U" : typeof v + ":" + String(v));
              }
              return out.join(",");
            }
            for (let w = 0; w < 10; w++) readAll([1, 2, 3, 4]);
            "#,
        )
        .unwrap();

        // Punch a raw `Value::EMPTY` hole at index 1 of `globalThis.__arr`
        let atom = vm.interner.intern("__arr");
        let arr_val = vm
            .heap
            .get_own_prop(vm.global_obj, atom)
            .expect("__arr global");
        let arr_oid = arr_val.as_obj_id().expect("__arr obj");
        let aid = vm.heap.objects[arr_oid as usize].extra as usize;
        vm.heap.arrays[aid][1] = kodra_vm::Value::EMPTY;

        vm.eval("console.log(readAll(globalThis.__arr));").unwrap();
        if use_jit {
            assert!(
                vm.jit_stats.compiled_chunks >= 1,
                "readAll should have been JIT-compiled"
            );
        }
        outputs.push(vm.output_lines.join("\n"));
    }
    assert_eq!(
        outputs[1], outputs[0],
        "JIT Op::GetElem must branch to slow on Value::EMPTY and match interpreter exactly"
    );
}

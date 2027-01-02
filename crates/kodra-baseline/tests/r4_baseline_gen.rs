//! Phase 2 (`r4-baseline-gen`) regression & soundness test suite:
//! 1. Multi-root lockstep `yield*` pool recycling (cross-root LIFO reuse, 16-slot + 64-slot ring
//!    overflow, GC stress, and `RequestCheckpoint` isolation).
//! 2. Basic-block property CSE (`BbPropCse`) soundness across own inline/overflow slots, getters
//!    with side effects, Proxies, mid-block mutations, and sync generators.
//! 3. Unified `get_prop_cold` thunk soundness (Ways 0..3, overflow, proto data, negative lookup,
//!    cached proto callable, direct prototype getter, `PropStubCache`, `TAG_STR` methods, getter throw).
//! 4. Inline ASCII x86-64 `str.charCodeAt(i)` / `str.charAt(i)` + non-ASCII / OOB / monkey-patch fallback.
//! 5. Live-VM `OnceLock` extraction (`orig_array_hof_ptrs`, `orig_str_iter_fn`, `orig_gen_native_ptrs`)
//!    with prototype mutation & monkey-patch soundness.
//! 6. Stale `overflow_headers_ptr` sync across generator/`yield*` resume (fixes #91 partial-guard bug).

use kodra_baseline::BaselineJit;
use kodra_vm::{GenJitFn, JitBackend, JitCompileOutcome, JitFn, Vm};

struct BaselineOnlyJit(BaselineJit);

impl BaselineOnlyJit {
    fn new() -> Self {
        Self(BaselineJit::new())
    }
}

impl JitBackend for BaselineOnlyJit {
    fn compile_chunk(&mut self, vm: &Vm, chunk_idx: usize) -> Option<JitFn> {
        match self.compile_chunk_baseline(vm, chunk_idx) {
            JitCompileOutcome::Compiled { func, .. } => Some(func),
            _ => None,
        }
    }

    fn supports_baseline(&self) -> bool {
        self.0.is_supported()
    }

    fn vm_ic_ptrs(&self) -> kodra_vm::JitBackendVmPtrs {
        kodra_vm::JitBackendVmPtrs {
            baseline_ic_bases_ptr: self.0.ic_bases_ptr(),
            ..Default::default()
        }
    }

    fn compile_chunk_baseline(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
        self.0.compile_chunk(vm, chunk_idx)
    }

    fn compile_chunk_generator(&mut self, vm: &Vm, chunk_idx: usize) -> Option<(GenJitFn, u16)> {
        self.0
            .compile_generator_chunk(vm, chunk_idx)
            .ok()
            .map(|c| (c.func, c.num_regs))
    }
}

fn eval_baseline_vs_interp(src: &str) -> String {
    let mut vm_i = Vm::new();
    vm_i.jit_enabled = false;
    let v_i = vm_i.eval(src).expect("interp run");
    let s_i = vm_i.val_to_rust_string(v_i);

    for threshold in [1u32, 4u32] {
        let mut vm_j = Vm::new();
        vm_j.jit_threshold = threshold;
        vm_j.missing_stub_enabled = true;
        vm_j.set_jit_backend(Box::new(BaselineOnlyJit::new()));
        let v_j = vm_j.eval(src).expect("baseline jit run");
        let s_j = vm_j.val_to_rust_string(v_j);
        assert_eq!(
            s_i, s_j,
            "Baseline JIT (threshold={threshold}) diverged from interpreter!\nJS:\n{src}"
        );
    }
    s_i
}

#[test]
fn r4_multi_root_lockstep_yield_star_cross_root_recycling_and_gc() {
    // Models yaml's 3-stage concurrent lockstep pipeline (`compose -> parse -> lex`) where
    // multiple root generators interleave `yield*` child allocations in the same GC epoch.
    let src = r#"
        class Lexer {
            constructor(src) {
                this.a = 0; this.b = 1; this.c = 2; this.d = 3; this.e = 4; this.f = 5;
                this.buffer = src;
                this.pos = 0;
                this.type = "init";
                this.indent = 0;
            }
            *subEmit(ch, n) {
                for (let k = 0; k < n; k++) {
                    yield ch + ":" + k;
                }
                return n;
            }
            *lex() {
                while (this.pos < this.buffer.length) {
                    const ch = this.buffer[this.pos];
                    const code = this.buffer.charCodeAt(this.pos);
                    const ch2 = this.buffer.charAt(this.pos);
                    if (ch !== ch2) throw new Error("charAt mismatch");
                    this.type = code > 96 ? "lower" : "other";
                    if (this.type === "lower" || this.type === "other") {
                        const cnt = yield* this.subEmit(this.buffer[this.pos], (code & 1) + 1);
                        this.indent += cnt;
                    }
                    this.pos = this.pos + 1;
                }
            }
        }
        function* parser(lexIter) {
            for (const tok of lexIter) {
                yield* (function* inner(t) {
                    yield "[" + t + "]";
                    if (t.endsWith(":0")) yield "<" + t + ">";
                })(tok);
            }
        }
        function* composer(src) {
            const lex = new Lexer(src);
            for (const node of parser(lex.lex())) {
                yield* (function* emit(x) { yield x; })(node);
            }
        }

        let acc = 0;
        for (let r = 0; r < 60; r++) {
            const g1 = composer("abcDEF123xyz");
            const g2 = composer("pqRS789uvw");
            const g3 = composer("mnOP456rst");
            // Interleave 3 concurrent root generators in lockstep!
            while (true) {
                const a = g1.next();
                const b = g2.next();
                const c = g3.next();
                if (!a.done) acc = (acc * 31 + a.value.length) | 0;
                if (!b.done) acc = (acc * 31 + b.value.length) | 0;
                if (!c.done) acc = (acc * 31 + c.value.length) | 0;
                if (a.done && b.done && c.done) break;
            }
        }
        acc;
    "#;
    let out = eval_baseline_vs_interp(src);
    assert!(!out.is_empty());
}

#[test]
fn r4_bb_prop_cse_soundness_inline_overflow_getters_proxies_and_generators() {
    let src = r#"
        // 1. Plain object inline + overflow repeated loads in same BB
        function sumProps(o) {
            return o.x + o.x + o.ov1 + o.ov1 + o.ov2 + o.ov2;
        }
        const plain = { a: 1, b: 2, c: 3, d: 4, e: 5, x: 7, ov1: 11, ov2: 13 };
        let s1 = 0;
        for (let i = 0; i < 200; i++) s1 += sumProps(plain);

        // 2. Getter with side effects MUST be called EVERY time (never CSE'd!)
        let getterCalls = 0;
        const withGetter = {
            a: 1, b: 2, c: 3, d: 4, e: 5, f: 6,
            get x() { getterCalls++; return getterCalls; },
            get ov1() { getterCalls++; return getterCalls * 2; },
            get ov2() { getterCalls++; return getterCalls * 3; },
        };
        let s2 = 0;
        for (let i = 0; i < 50; i++) s2 += sumProps(withGetter);

        // 3. Proxy trap MUST fire EVERY time (never CSE'd!)
        let proxyTraps = 0;
        const prox = new Proxy(plain, {
            get(t, p) {
                proxyTraps++;
                return t[p] + proxyTraps;
            }
        });
        let s3 = 0;
        for (let i = 0; i < 40; i++) s3 += sumProps(prox);

        // 4. Intervening getter on another property mutating cached property MUST invalidate CSE!
        function readMutated(obj) {
            const v1 = obj.val;
            const trigger = obj.mutator;
            const v2 = obj.val;
            return v1 * 100 + trigger * 10 + v2;
        }
        let s4 = 0;
        for (let i = 0; i < 60; i++) {
            const m = {
                val: 1,
                get mutator() { this.val = 9; return 2; }
            };
            s4 += readMutated(m);
        }

        // 5. Same pattern inside a sync generator with `this.prop` overflow fields
        class Reader {
            constructor(buf) {
                this.p0 = 0; this.p1 = 1; this.p2 = 2; this.p3 = 3; this.p4 = 4; this.p5 = 5;
                this.buffer = buf;
                this.pos = 0;
                this.tag = "ok";
            }
            *scan() {
                while (this.pos < this.buffer.length) {
                    const c1 = this.buffer[this.pos];
                    const c2 = this.buffer[this.pos];
                    const k1 = this.tag;
                    const k2 = this.tag;
                    if (c1 !== c2 || k1 !== k2) throw new Error("gen cse mismatch");
                    yield this.buffer.charCodeAt(this.pos);
                    this.pos++;
                }
            }
        }
        let s5 = 0;
        for (let i = 0; i < 30; i++) {
            const r = new Reader("hello_world_0123456789_abcdef");
            for (const code of r.scan()) s5 += code;
        }

        [s1, s2, getterCalls, s3, proxyTraps, s4, s5].join(",");
    "#;
    let out = eval_baseline_vs_interp(src);
    // getterCalls must be 50 * 6 = 300; proxyTraps must be 40 * 6 = 240; s4 must be 60 * (100+20+9) = 7740
    assert!(out.contains(",300,"), "getterCalls violated: {out}");
    assert!(out.contains(",240,"), "proxyTraps violated: {out}");
    assert!(out.contains(",7740,"), "intervening getter mutation violated: {out}");
}

#[test]
fn r4_unified_get_prop_cold_thunk_all_ways_getters_stub_cache_and_str_prim() {
    let src = r#"
        // Exercise Ways 0..3, megamorphic PropStubCache (10 shapes!), overflow, proto data,
        // negative lookup, cached proto callable, direct prototype getter & throwing getter.
        const proto = {
            pData: 42,
            pMethod() { return this.v + 1; },
            get pGetter() { return this.v * 3; },
            get pBoom() { throw new RangeError("boom:" + this.v); }
        };
        const objs = [];
        for (let i = 0; i < 10; i++) {
            const o = Object.create(proto);
            o["k" + i] = i;
            o.v = i + 1;
            // Push `ov` into overflow slots for half of the shapes
            if (i % 2 === 0) {
                o.f1 = 1; o.f2 = 2; o.f3 = 3; o.f4 = 4; o.f5 = 5; o.f6 = 6;
                o.ov = 100 + i;
            }
            objs.push(o);
        }
        function probeAll(arr) {
            let sum = 0;
            for (let r = 0; r < 25; r++) {
                for (let i = 0; i < arr.length; i++) {
                    const o = arr[i];
                    sum += o.v;
                    sum += o.pData;
                    sum += o.pMethod();
                    sum += o.pGetter;
                    sum += (o.ov === undefined ? 0 : o.ov);
                    sum += (o.missingProp === undefined ? 1 : 0);
                }
            }
            return sum;
        }
        let caught = 0;
        function probeThrow(o) {
            try { return o.pBoom; } catch (e) { caught += e.message.length; return -1; }
        }
        let tsum = 0;
        for (let i = 0; i < 30; i++) tsum += probeThrow(objs[i % objs.length]);

        // String primitive method lookup via `get_prop_cold` + inline `charCodeAt` / `charAt`
        function strProbe(s) {
            let h = 0;
            for (let i = 0; i < s.length + 2; i++) {
                const cc = s.charCodeAt(i);
                const ch = s.charAt(i);
                h += Number.isNaN(cc) ? -7 : cc;
                h += ch.length;
            }
            return h;
        }
        let ss = 0;
        const samples = [
            "ascii_long_heap_string_for_inline_charcodeat_fast_path_0123456789",
            "short",
            "São Paulo — café 🚀 UTF-8 non-ascii string!",
        ];
        for (let r = 0; r < 25; r++) {
            for (let i = 0; i < samples.length; i++) ss += strProbe(samples[i]);
        }
        // Monkey-patch `String.prototype.charCodeAt` must immediately bypass inline fast path!
        const origCC = String.prototype.charCodeAt;
        String.prototype.charCodeAt = function(idx) { return 999 + idx; };
        const patched = "ascii_long_heap_string_for_inline_charcodeat_fast_path_0123456789".charCodeAt(3);
        String.prototype.charCodeAt = origCC;

        [probeAll(objs), tsum, caught, ss, patched].join(",");
    "#;
    let out = eval_baseline_vs_interp(src);
    assert!(out.ends_with(",1002"), "monkey-patched charCodeAt failed: {out}");
}

#[test]
fn r4_request_checkpoint_isolation_and_overflow_headers_sync_on_gen_resume() {
    // 1. Stress `overflow_headers` reallocation while inside a sync generator + `yield*` chain
    //    (guards against stale `vm.overflow_headers_ptr` across generator resume — #91!).
    let src = r#"
        function* makeOverflowObjects(n) {
            for (let i = 0; i < n; i++) {
                // 10 properties forces overflow allocation & repeated `overflow_headers` growth!
                const o = { a: i, b: i+1, c: i+2, d: i+3, e: i+4, f: i+5, g: i+6, h: i+7, j: i+8, k: i+9 };
                yield o;
            }
        }
        function* relay(n) {
            yield* makeOverflowObjects(n);
        }
        let sum = 0;
        for (const o of relay(2600)) {
            sum = (sum + o.g + o.h + o.j + o.k) | 0;
        }
        sum;
    "#;
    let expected = eval_baseline_vs_interp(src);

    // 2. Verify `RequestCheckpoint` restore cleanly isolates `GenHotTls` + `InternalYsPool` +
    //    `OnceLock` live extraction across multiple request restores.
    let mut vm = Vm::new();
    vm.jit_threshold = 2;
    vm.missing_stub_enabled = true;
    vm.set_jit_backend(Box::new(BaselineOnlyJit::new()));
    vm.eval("globalThis.__seed = 1;").expect("boot");
    let ckpt = vm.capture_request_checkpoint();

    for _ in 0..3 {
        vm.restore_request_checkpoint(&ckpt);
        let v = vm.eval(src).expect("req run");
        let s = vm.val_to_rust_string(v);
        assert_eq!(s, expected, "RequestCheckpoint restore diverged!");
    }

    // 3. Verify `Array.prototype.some` monkey-patching still works after live-VM `OnceLock` init.
    let mut vm2 = Vm::new();
    vm2.jit_threshold = 1;
    vm2.set_jit_backend(Box::new(BaselineOnlyJit::new()));
    let v = vm2
        .eval(
            r#"
        const arr = [1, 2, 3, 4];
        const a = arr.some(x => x === 3);
        const orig = Array.prototype.some;
        Array.prototype.some = function() { return "patched"; };
        const b = arr.some(x => x === 3);
        Array.prototype.some = orig;
        a + ":" + b;
    "#,
        )
        .expect("mp run");
    assert_eq!(vm2.val_to_rust_string(v), "true:patched");
}

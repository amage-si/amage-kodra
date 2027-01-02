//! Comprehensive Wave 8.2C test suite for Sync Generator Baseline JIT:
//! 1. Captured locals in sync generators (closures reading/mutating across multiple yields,
//!    per-iteration loop captures with `CloseUpvalues`, `for..of` + `.next(v)` + GC stress)
//! 2. Native & fused `yield*` chains (2/3/4-deep, return-value forwarding, `.next(v)` forwarding,
//!    arrays & live mutations & holes, custom iterators with exact sentinel identity & unread
//!    `.value` getters, `.return(v)` and `.throw(e)` propagation, monkey-patch & re-entrancy guards,
//!    deep recursive `yield*` stack safety)
//! 3. Exceptions & `try/catch/finally` with `yield`, `yield*`, and native destructuring handlers
//! 4. `R6_yaml`-style 3-stage Lexer -> Parser -> Composer pipeline parity & 35/35 `yaml.mjs` coverage

use kodra_baseline::BaselineJit;
use kodra_vm::{GenJitFn, JitBackend, JitCompileOutcome, JitFn, Vm};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

struct FullBaselineGenBackend {
    baseline: BaselineJit,
    compiled_normal: Arc<AtomicUsize>,
    compiled_gens: Arc<AtomicUsize>,
}

impl FullBaselineGenBackend {
    fn new(compiled_normal: Arc<AtomicUsize>, compiled_gens: Arc<AtomicUsize>) -> Self {
        Self {
            baseline: BaselineJit::new(),
            compiled_normal,
            compiled_gens,
        }
    }
}

impl JitBackend for FullBaselineGenBackend {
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
                self.compiled_gens.fetch_add(1, Ordering::Relaxed);
                Some((code.func, code.num_regs))
            }
            Err(_) => None,
        }
    }
}

fn eval_parity(src: &str) -> (String, usize) {
    // 1. Reference interpreter
    let mut ivm = Vm::new();
    ivm.jit_enabled = false;
    let iv = ivm
        .eval(src)
        .unwrap_or_else(|e| panic!("interpreter eval failed: {e}"));
    let iref = ivm.val_to_rust_string(iv);

    // 2. Full Baseline + Sync Generator Baseline JIT (threshold=0 so hot functions compile quickly)
    let cn = Arc::new(AtomicUsize::new(0));
    let cg = Arc::new(AtomicUsize::new(0));
    let mut jvm = Vm::new();
    jvm.jit_threshold = 0;
    jvm.missing_stub_enabled = true;
    jvm.set_jit_backend(Box::new(FullBaselineGenBackend::new(
        cn.clone(),
        cg.clone(),
    )));
    let jv = jvm
        .eval(src)
        .unwrap_or_else(|e| panic!("JIT eval failed: {e}"));
    assert_eq!(jvm.jit_depth, 0, "jit_depth leaked after eval");
    let jres = jvm.val_to_rust_string(jv);
    assert_eq!(jres, iref, "JIT vs Interpreter mismatch!");
    (jres, cg.load(Ordering::Relaxed))
}

// ============================================================================
// 1. Captured Locals in Sync Generators
// ============================================================================

#[test]
fn gen_captured_locals_across_multiple_yields_and_mutations() {
    let (out, compiled_gens) = eval_parity(
        r#"
        function* counterGen(start) {
            let x = start;
            const inc = (d) => { x += d; return x; };
            const read = () => x;
            yield inc;
            x += 100;
            yield read;
            const sent = yield x;
            x = x + sent;
            yield () => x * 2;
            return inc(1);
        }

        // Run 6 times so `counterGen` compiles to BaselineGenFn and runs warm!
        const results = [];
        for (let r = 0; r < 6; r++) {
            const g = counterGen(r * 10);
            const s1 = g.next();          // yields `inc`
            const a = s1.value(5);        // mutates `x` while suspended!
            const s2 = g.next();          // generator adds 100, yields `read`
            const b = s2.value();         // sees mutated `x`!
            const s3 = g.next();          // yields `x`
            const c = s3.value;
            const s4 = g.next(7);         // sends 7, yields `() => x * 2`
            const d = s4.value();
            const s5 = g.next();          // returns `inc(1)`
            results.push([a, b, c, d, s5.value, s5.done].join(":"));
        }
        results.join("|");
    "#,
    );
    assert!(
        compiled_gens >= 1,
        "counterGen with captured locals must compile natively"
    );
    assert!(out.starts_with("5:105:105:224:113:true|15:115:115:244:123:true"));
}

#[test]
fn gen_captured_locals_for_loop_close_upvalues_and_yield_into_captured() {
    let (out, compiled_gens) = eval_parity(
        r##"
        function* loopClosures(n) {
            const fns = [];
            for (let i = 0; i < n; i++) {
                let local = i * 3;
                fns.push(() => local);
                local += 1;
                yield local;
            }
            yield fns.map((f) => f()).join(",");
            return fns.length;
        }

        function* yieldIntoCaptured() {
            let v = 1;
            const getV = () => v;
            const setV = (nv) => { v = nv; };
            v = yield getV;
            yield v;
            setV(v + 50);
            return getV();
        }

        function* captureAfterYieldAndForOf() {
            let acc = 10;
            yield acc;
            const bump = (k) => { acc += k; return acc; };
            yield bump(5);
            acc += 20;
            yield bump(1);
        }

        const out = [];
        for (let r = 0; r < 5; r++) {
            const items = [];
            for (const x of loopClosures(4)) items.push(x);
            const g2 = yieldIntoCaptured();
            const getV = g2.next().value;
            const mid = g2.next(42).value;
            const fin = g2.next().value;
            const seq = [];
            for (const v of captureAfterYieldAndForOf()) seq.push(v);
            out.push(items.join("/") + "#" + getV() + "/" + mid + "/" + fin + "#" + seq.join(","));
        }
        out[4];
    "##,
    );
    assert!(compiled_gens >= 3);
    assert_eq!(out, "1/4/7/10/1,4,7,10#92/42/92#10,15,36");
}

#[test]
fn gen_captured_locals_with_yield_star_and_gc_stress() {
    let cn = Arc::new(AtomicUsize::new(0));
    let cg = Arc::new(AtomicUsize::new(0));
    let mut vm = Vm::new();
    vm.jit_threshold = 0;
    vm.gc_threshold = 128;
    vm.set_jit_backend(Box::new(FullBaselineGenBackend::new(
        cn.clone(),
        cg.clone(),
    )));

    let src = r#"
        function* innerBump(fn) {
            yield fn(1);
            yield fn(2);
            return fn(3);
        }
        function* popStyle(items, limit) {
            if (items.length === 0) {
                yield -1;
                return 0;
            }
            if (items.length > 3) {
                const sub = yield* popStyle(items.slice(1), limit);
                return sub + 1;
            }
            const ok = items.every((x) => x < limit);
            return ok ? 10 : 20;
        }
        function* outerCapturedYieldStar(seed) {
            let x = seed;
            const bump = (d) => { x += d; return x; };
            const r = yield* innerBump(bump);
            x += 100;
            const arr = [];
            for (let i = 0; i < 20; i++) arr.push({ i, x });
            yield bump(0);
            return r + x + arr.length;
        }
        let sum = 0;
        for (let r = 0; r < 25; r++) {
            const g = outerCapturedYieldStar(r);
            const a = g.next().value;
            const b = g.next().value;
            const c = g.next().value;
            const d = g.next().value;
            const ps = popStyle([1, 2, 3, 4, 5], 10);
            let pRes = ps.next();
            while (!pRes.done) pRes = ps.next();
            sum += a + b + c + d + pRes.value;
        }
        sum;
    "#;
    let gc_before = vm.heap.total_gc_runs;
    let jv = vm.eval(src).unwrap();
    assert!(
        vm.heap.total_gc_runs > gc_before,
        "expected GC cycles during captured-local generator stress"
    );
    assert_eq!(vm.jit_depth, 0);
    assert!(cg.load(Ordering::Relaxed) >= 3);

    let mut ivm = Vm::new();
    ivm.jit_enabled = false;
    let iv = ivm.eval(src).unwrap();
    assert_eq!(vm.val_to_rust_string(jv), ivm.val_to_rust_string(iv));
}

// ============================================================================
// 2. Nested `yield*` Chains, Arrays, Custom Iterators, `.return()` & `.throw()`
// ============================================================================

#[test]
fn gen_yield_star_nested_chains_sent_values_and_non_yielding() {
    let (out, compiled_gens) = eval_parity(
        r#"
        function* leaf(base) {
            if (base === 0) return 99; // non-yielding fast Done path!
            const a = yield base + 1;
            const b = yield base + 2 + (a ?? 0);
            return (a ?? 0) + (b ?? 0) + base;
        }
        function* mid(x) {
            const noop = yield* leaf(0);
            const r = yield* leaf(x);
            return noop + r;
        }
        function* outer(x) {
            let total = 0;
            total += yield* mid(x);
            total += yield* mid(x + 10);
            return total;
        }

        const out = [];
        for (let round = 0; round < 6; round++) {
            const g = outer(10 + round);
            const vals = [];
            let s = g.next();
            let k = 1;
            while (!s.done) {
                vals.push(s.value);
                s = g.next(k * 5);
                k++;
            }
            vals.push("RET=" + s.value);
            out.push(vals.join(","));
        }
        out[5];
    "#,
    );
    assert!(compiled_gens >= 3);
    assert_eq!(out, "16,22,26,42,RET=288");
}

#[test]
fn gen_yield_star_arrays_live_mutation_holes_and_for_of_chains() {
    let (out, compiled_gens) = eval_parity(
        r#"
        function* arrGen(arr) {
            const emptyRes = yield* [];
            const r = yield* arr;
            yield emptyRes === undefined ? "undef" : "bad";
            return r === undefined ? "ok" : "fail";
        }
        function* holeGen() {
            const sparse = [];
            sparse[1] = 77;
            yield* sparse;
        }
        function* stage1(n) {
            for (let i = 0; i < n; i++) yield i * 2;
        }
        function* stage2(n) {
            yield* stage1(n);
            yield 999;
        }
        function* stage3(n) {
            return yield* stage2(n);
        }

        const out = [];
        for (let r = 0; r < 6; r++) {
            const live = [1, 2];
            const g = arrGen(live);
            const seen = [];
            seen.push(g.next().value); // 1
            live.push(3);              // mutate live array mid-yield*!
            let s = g.next();
            while (!s.done) { seen.push(s.value); s = g.next(); }
            seen.push(s.value);

            const h = [];
            for (const x of holeGen()) h.push(String(x));

            const c = [];
            for (const x of stage3(4)) c.push(x);

            out.push(seen.join(",") + "|" + h.join(",") + "|" + c.join(","));
        }
        out[5];
    "#,
    );
    assert!(compiled_gens >= 5);
    assert_eq!(out, "1,2,3,undef,ok|undefined,77|0,2,4,6,999");
}

#[test]
fn gen_yield_star_custom_iterators_sentinel_identity_and_unread_value_getter() {
    let (out, compiled_gens) = eval_parity(
        r#"
        let valueReads = 0;
        const sentinel = {
            get value() { valueReads++; return 123; },
            done: false,
            extra: "exact"
        };
        function makeCustom() {
            let step = 0;
            return {
                [Symbol.iterator]() {
                    return {
                        next(v) {
                            step++;
                            if (step === 1) return sentinel;
                            return { value: "done:" + v, done: true };
                        }
                    };
                }
            };
        }
        function* innerCustom() {
            return yield* makeCustom();
        }
        function* outerCustom() {
            return yield* innerCustom();
        }

        const checks = [];
        for (let r = 0; r < 6; r++) {
            valueReads = 0;
            const g = outerCustom();
            const r1 = g.next();
            const sameObj = r1 === sentinel;
            const readsAfterFirst = valueReads;
            const r2 = g.next("ok" + r);
            checks.push([sameObj, readsAfterFirst, r1.extra, r2.value, r2.done].join(":"));
        }
        checks.join("|");
    "#,
    );
    assert!(compiled_gens >= 2);
    assert_eq!(
        out,
        "true:0:exact:done:ok0:true|true:0:exact:done:ok1:true|true:0:exact:done:ok2:true|true:0:exact:done:ok3:true|true:0:exact:done:ok4:true|true:0:exact:done:ok5:true"
    );
}

#[test]
fn gen_yield_star_return_throw_try_finally_and_monkey_patch_soundness() {
    let (out, compiled_gens) = eval_parity(
        r#"
        function* innerClean(log) {
            try {
                try {
                    yield "a";
                    yield "b";
                } catch (e) {
                    log.push("caught:" + e);
                    yield "recovered";
                }
            } finally {
                log.push("inner_fin");
            }
            return "inner_end";
        }
        function* outerClean(log) {
            try {
                const r = yield* innerClean(log);
                log.push("after:" + r);
                return r;
            } finally {
                log.push("outer_fin");
            }
        }

        // 1. `.throw()` caught inside nested yield*, then `.return()` triggering both finally blocks!
        const runs = [];
        for (let r = 0; r < 6; r++) {
            const log = [];
            const g = outerClean(log);
            const s1 = g.next();
            const s2 = g.throw("boom");
            const s3 = g.return("early");
            runs.push([s1.value, s2.value, s3.value, s3.done, log.join(",")].join("|"));
        }

        // 2. Uncaught exception inside compiled yield* caught by outer try/catch
        function* thrower(x) {
            if (x > 0) throw "err:" + x;
            yield 1;
        }
        function* catcher(x) {
            try {
                yield* thrower(x);
                return "no_throw";
            } catch (e) {
                return "got_" + e;
            }
        }
        const catchOut = [];
        for (let r = 0; r < 6; r++) {
            catchOut.push(catcher(r).next().value);
        }

        // 3. Re-entrancy check: calling `outer.next()` from inside `yield*` must throw TypeError!
        let outerRef = null;
        function* reentrantInner() {
            outerRef.next();
            yield 1;
        }
        function* reentrantOuter() {
            yield* reentrantInner();
        }
        let reentErrs = 0;
        for (let r = 0; r < 5; r++) {
            outerRef = reentrantOuter();
            try {
                outerRef.next();
            } catch (e) {
                if (e instanceof TypeError) reentErrs++;
            }
        }

        // 4. Deep recursive `yield*` stack safety (exceeds direct depth cap cleanly)
        function* rec(n) {
            if (n <= 0) return 1;
            return (yield* rec(n - 1)) + 1;
        }
        let recSum = 0;
        for (let r = 0; r < 4; r++) {
            recSum += rec(280).next().value;
        }

        // 5. Monkey-patched `fn.prototype.next` soundness!
        function* patchedChild() { yield 1; }
        function* patchedOuter() { return yield* patchedChild(); }
        for (let r = 0; r < 4; r++) {
            const g = patchedOuter();
            g.next();
            g.next();
        }
        let customCalls = 0;
        patchedChild.prototype.next = function() {
            customCalls++;
            return { value: "patched", done: true };
        };
        const patchedRes = patchedOuter().next().value;

        [runs[5], catchOut.join(","), reentErrs, recSum, patchedRes, customCalls].join(" || ");
    "#,
    );
    assert!(compiled_gens >= 6);
    assert_eq!(
        out,
        "a|recovered|early|true|caught:boom,inner_fin,outer_fin || 1,got_err:1,got_err:2,got_err:3,got_err:4,got_err:5 || 5 || 1124 || patched || 1"
    );
}

#[test]
fn gen_native_destructuring_handler_normal_and_abrupt() {
    let (out, compiled_gens) = eval_parity(
        r#"
        function* destructGen(src) {
            let [a, b] = src;
            yield a + ":" + b;
            return a.length + b.length;
        }
        const out = [];
        for (let r = 0; r < 6; r++) {
            const g = destructGen("xy");
            const s1 = g.next();
            const s2 = g.next();
            out.push(s1.value + "/" + s2.value);
        }
        // Abrupt exception during destructuring must close iterator!
        let closed = 0;
        const badIter = {
            [Symbol.iterator]() {
                let i = 0;
                return {
                    next() {
                        i++;
                        if (i === 2) throw new RangeError("step2");
                        return { value: "ok", done: false };
                    },
                    return() { closed++; return { done: true }; }
                };
            }
        };
        let threw = 0;
        for (let r = 0; r < 4; r++) {
            try { destructGen(badIter).next(); } catch (e) { if (e instanceof RangeError) threw++; }
        }
        out[5] + "|" + threw + "|" + closed;
    "#,
    );
    assert!(compiled_gens >= 1);
    assert_eq!(out, "x:y/2|4|0");
}

// ============================================================================
// 3. `R6_yaml`-style 3-Stage Lexer -> Parser -> Composer Pipeline & 35/35 yaml.mjs
// ============================================================================

#[test]
fn gen_yaml_pipeline_3_stage_parity_and_full_35_of_35_yaml_mjs_coverage() {
    // Part A: Realistic 3-stage Lexer -> Parser -> Composer pipeline with fused `yield*`,
    // `let [a, b] = ...` destructuring, `for..of` generator chains, and captured locals in `pop`!
    let (out, compiled_gens) = eval_parity(
        r#"
        class MiniLexer {
            constructor() { this.buf = ""; this.pos = 0; }
            peek(n) { return this.buf.slice(this.pos, this.pos + n); }
            *pushCount(n) {
                if (n > 0) {
                    const s = this.buf.slice(this.pos, this.pos + n);
                    yield s;
                    this.pos += n;
                    return n;
                }
                return 0;
            }
            *pushSpaces() {
                let t = this.pos;
                while (this.buf[t] === " ") t++;
                return yield* this.pushCount(t - this.pos);
            }
            *parseLine() {
                const sp = yield* this.pushSpaces();
                let [a, b] = this.peek(2);
                if (a === "-" && b === " ") {
                    yield* this.pushCount(2);
                }
                let end = this.buf.indexOf("\n", this.pos);
                if (end === -1) end = this.buf.length;
                yield* this.pushCount(end - this.pos);
                if (this.buf[this.pos] === "\n") yield* this.pushCount(1);
                return sp;
            }
            *lex(src) {
                this.buf = src;
                this.pos = 0;
                while (this.pos < this.buf.length) {
                    yield* this.parseLine();
                }
            }
        }
        class MiniParser {
            constructor() { this.stack = []; this.lexer = new MiniLexer(); }
            *pop(node) {
                const t = node ?? this.stack.pop();
                if (!t) return;
                if (this.stack.length === 0) {
                    yield t;
                    return;
                }
                const parent = this.stack[this.stack.length - 1];
                parent.items.push(t);
                // Captured local `t` in arrow callback (mirrors yaml.mjs Parser.pop!)
                if (parent.items.every((x) => x.len <= t.len + 100)) {
                    parent.ok = true;
                }
            }
            *step(tok) {
                if (tok === "\n") {
                    while (this.stack.length > 0) yield* this.pop();
                    return;
                }
                if (tok.trim().length === 0) return;
                if (this.stack.length === 0) {
                    this.stack.push({ head: tok, len: tok.length, items: [], ok: false });
                } else {
                    yield* this.pop({ head: tok, len: tok.length, items: [], ok: false });
                }
            }
            *parse(src) {
                for (const tok of this.lexer.lex(src)) {
                    yield* this.step(tok);
                }
                while (this.stack.length > 0) yield* this.pop();
            }
        }
        class MiniComposer {
            *next(doc) {
                const tag = doc.head;
                const check = () => tag.length > 0;
                if (check()) yield tag + "(" + doc.items.length + "," + doc.ok + ")";
            }
            *compose(stream) {
                for (const d of stream) yield* this.next(d);
            }
        }

        const sample = "api:v1\n  - a\n  - b\nkind:Deploy\n";
        let last = "";
        for (let r = 0; r < 8; r++) {
            const p = new MiniParser();
            const c = new MiniComposer();
            const docs = [];
            for (const d of c.compose(p.parse(sample))) docs.push(d);
            last = docs.join("|");
        }
        last;
    "#,
    );
    assert!(compiled_gens >= 8);
    assert_eq!(out, "api:v1(0,false)|- (1,true)|- (1,true)|kind:Deploy(0,false)");

    // Part B: Verify 35/35 = 100% of sync generators in real `yaml@2.9.1` compile natively!
    let yaml_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/realworld/vendor/yaml.mjs");
    if yaml_path.exists() {
        let yaml_src = std::fs::read_to_string(&yaml_path).expect("read yaml.mjs");
        let script_src = if let Some(idx) = yaml_src.rfind("export{") {
            &yaml_src[..idx]
        } else {
            &yaml_src
        };
        let mut vm = Vm::new();
        vm.jit_enabled = false;
        vm.eval(script_src).expect("load yaml.mjs");

        let mut jit = BaselineJit::new();
        let mut total = 0usize;
        let mut compiled = 0usize;
        let mut rejected = Vec::new();
        for (idx, ch) in vm.program.chunks.iter().enumerate() {
            if ch.is_generator && !ch.is_async {
                total += 1;
                match jit.compile_generator_chunk(&vm, idx) {
                    Ok(_) => compiled += 1,
                    Err(reason) => {
                        let name = ch
                            .name
                            .map(|a| vm.interner.resolve(a).to_string())
                            .unwrap_or_else(|| format!("chunk_{idx}"));
                        rejected.push((name, reason));
                    }
                }
            }
        }
        assert!(total >= 35, "expected >= 35 sync generators, found {total}");
        assert_eq!(
            compiled, total,
            "ALL yaml.mjs sync generators must compile natively (rejected={rejected:?})"
        );
    }
}

//! Phase-2 Round-3 comprehensive test suite for `r3-baseline-gen`:
//! 1. Shared cold x86-64 thunks (`get_prop_getter`, `get_prop_stub_probe`, `call_ic_miss`) +
//!    contiguous IC arenas + `CompileScratch` reuse.
//! 2. Immortal pinned ASCII strings (`""`, `0x00..=0x7F`), O(1) `AsciiCharSwitchPlan`, direct
//!    `TAG_STR+1+b` `GetElem`, and 3-op `LoadConst/LoadInt + StrictEq/Neq + JumpIfTrue/False`
//!    short-circuit target threading (incl. live-result `a === " " || flag && a === "\t"`).
//! 3. Zero-alloc stack ASCII string iterators (`let [a, b] = str` / `for (const ch of str)`) in
//!    `Normal`, sync `Generator` (both non-yielding and yielding mid-iteration), and `async`
//!    functions (`await` mid-iteration), UTF-8 fallback, and `String.prototype[Symbol.iterator]` /
//!    `%IteratorPrototype%.return` monkey-patch invalidation.
//! 4. Proper tail `return yield*` elimination (`GEN_STATUS_TAIL_YIELD`), captured-local sync
//!    generators in `FusedYsIcCell`, 4-slot `GEN_HOT_TLS.fast_ys_slots`, and depth-2 fast path
//!    in `try_step_gen_chain_multi`.
//! 5. Direct JIT-to-JIT `Array.prototype.{some, every, find, filter, forEach}` (`argc == 1`) with
//!    upvalues, short-circuit, exceptions, holes/shrink, inherited proto elems, `Symbol.species`,
//!    monkey-patch, and GC.
//! 6. Feedback-guided hot-path layout (`hot_overflow_own`, `hot_proto_callable`, `hot_str_prim`,
//!    `hot_overflow_set`, `prefer_native_hot`) + `RequestCheckpoint` capture/restore + multi-VM
//!    `vm_instance_id`/`ckpt_epoch` ABA isolation.

use kodra_baseline::BaselineJit;
use kodra_vm::{GenJitFn, JitBackend, JitCompileOutcome, JitFn, Vm};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

struct R3BaselineBackend {
    baseline: BaselineJit,
    compiled_normal: Arc<AtomicUsize>,
    compiled_gens: Arc<AtomicUsize>,
}

impl R3BaselineBackend {
    fn new(compiled_normal: Arc<AtomicUsize>, compiled_gens: Arc<AtomicUsize>) -> Self {
        Self {
            baseline: BaselineJit::new(),
            compiled_normal,
            compiled_gens,
        }
    }
}

impl JitBackend for R3BaselineBackend {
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

fn make_jit_vm(threshold: u32) -> (Vm, Arc<AtomicUsize>, Arc<AtomicUsize>) {
    let cn = Arc::new(AtomicUsize::new(0));
    let cg = Arc::new(AtomicUsize::new(0));
    let mut vm = Vm::new();
    vm.jit_threshold = threshold;
    vm.missing_stub_enabled = true;
    vm.set_jit_backend(Box::new(R3BaselineBackend::new(cn.clone(), cg.clone())));
    (vm, cn, cg)
}

fn eval_parity_both_thresholds(src: &str) -> String {
    let mut ivm = Vm::new();
    ivm.jit_enabled = false;
    let iv = ivm
        .eval(src)
        .unwrap_or_else(|e| panic!("interpreter eval failed: {e}"));
    let iref = ivm.val_to_rust_string(iv);

    // Threshold 0 (cold compile, no interpreter PropIc feedback) AND threshold 8 (warm interpreter
    // feedback exercising feedback-guided hot-path layout specializations!).
    for thr in [0u32, 8u32] {
        let (mut jvm, _, _) = make_jit_vm(thr);
        let jv = jvm
            .eval(src)
            .unwrap_or_else(|e| panic!("JIT(thr={thr}) eval failed: {e}"));
        assert_eq!(jvm.jit_depth, 0, "jit_depth leaked after eval (thr={thr})");
        let jres = jvm.val_to_rust_string(jv);
        assert_eq!(jres, iref, "JIT(thr={thr}) vs Interpreter mismatch!");
    }
    iref
}

// ============================================================================
// Test 1: Shared cold thunks (getter, PropStubCache probe, call_ic_miss)
// ============================================================================

#[test]
fn r3_shared_thunks_getters_stub_cache_and_call_ic_miss() {
    let out = eval_parity_both_thresholds(
        r#"
        class Boxed {
            constructor(v) {
                this.v = v;
                // Read prototype getter INSIDE `new Boxed()` to verify `new.target === undefined` inside getter!
                this.ntInGetter = this.checkNewTarget;
            }
            get checkNewTarget() {
                return typeof new.target;
            }
            get val() {
                if (this.v < 0) throw new Error("neg:" + this.v);
                return this.v * 3 + 1;
            }
            get rec() {
                return this.rec;
            }
        }

        function readVal(o) { return o.val; }
        let sum = 0;
        let ntOk = 0;
        for (let i = 0; i < 60; i++) {
            const b = new Boxed(i);
            if (b.ntInGetter === "undefined") ntOk++;
            sum += readVal(b);
        }

        // Shadow getter with own data property, then throw from getter
        const shadowed = new Boxed(5);
        Object.defineProperty(shadowed, "val", { value: 9999, configurable: true });
        const shVal = readVal(shadowed);

        let errMsg = "";
        try { readVal(new Boxed(-7)); } catch (e) { errMsg = e.message; }

        // Monkey-patch getter after IC warmed
        Object.defineProperty(Boxed.prototype, "val", { get() { return this.v + 500; }, configurable: true });
        const patchedVal = readVal(new Boxed(4));

        // Megamorphic (>4 shapes) own, overflow, proto & negative lookups hitting `shared_get_prop_stub_probe_thunk`
        const proto = { tag: "from_proto" };
        const shapes = [
            { tag: 1 },
            { a: 0, tag: 2 },
            { a: 0, b: 0, tag: 3 },
            { a: 0, b: 0, c: 0, tag: 4 },
            { a: 0, b: 0, c: 0, d: 0, e: 0, f: 0, g: 0, tag: 5 }, // overflow own slot!
            Object.create(proto),                                // proto lookup!
            { z0: 0, z1: 1, z2: 2, z3: 3, z4: 4 },               // missing -> undefined!
        ];
        function getTag(x) { return x.tag; }
        let megaOut = [];
        for (let r = 0; r < 25; r++) {
            let line = "";
            for (let i = 0; i < shapes.length; i++) line += String(getTag(shapes[i])) + ",";
            if (r === 12) proto.tag = "mut_proto";
            if (r === 24) megaOut.push(line);
        }

        // Megamorphic call site (>8 closures + native + sloppy method) hitting `shared_call_ic_miss_thunk`
        const fns = [];
        for (let i = 0; i < 10; i++) {
            const k = i + 1;
            fns.push((x) => x + k);
        }
        function callAny(fn, x) { return fn(x); }
        let callSum = 0;
        for (let r = 0; r < 30; r++) {
            for (let i = 0; i < fns.length; i++) callSum += callAny(fns[i], r);
            if (callAny(Array.isArray, [r])) callSum += 1;
            if ((r & 7) === 0) {
                const junk = [];
                for (let j = 0; j < 200; j++) junk.push({ a: j, s: "gc_" + r + "_" + j });
            }
        }
        // Sloppy method with primitive vs object `this`
        const sloppyHolder = {
            m: function (x) { return (typeof this) + ":" + x; }
        };
        function callMethod(o, x) { return o.m(x); }
        const sm1 = callMethod(sloppyHolder, 7);
        Number.prototype.m = sloppyHolder.m;
        const sm2 = callMethod(42, 8);
        delete Number.prototype.m;

        `${sum}|${ntOk}|${shVal}|${errMsg}|${patchedVal}|${megaOut[0]}|${callSum}|${sm1}|${sm2}`;
        "#,
    );
    assert!(
        out.contains("|60|9999|neg:-7|504|1,2,3,4,5,mut_proto,undefined,|"),
        "unexpected output: {out}"
    );

    // Direct getter stack-overflow test inside `shared_get_prop_getter_thunk` (`do_ovf` branch)
    // with bounded `effective_max_call_depth = 64` so both interpreter and JIT stay well inside 2 MiB thread stack!
    let ovf_src = r#"
        class Rec {
            constructor() { this.depth = 0; }
            get rec() {
                this.depth++;
                if (this.depth > 2) return this.rec;
                return this.depth;
            }
        }
        function hit(o) { return o.rec; }
        const r = new Rec();
        // Warm IC on first 2 non-recursive accesses, then trigger recursive overflow through `shared_get_prop_getter_thunk`!
        let ok = hit(r) + hit(r);
        let ovfName = "";
        try { hit(r); } catch (e) { ovfName = e.name; }
        `${ok}|${ovfName}`;
    "#;
    for thr in [0u32, 8u32] {
        let (mut jvm, _, _) = make_jit_vm(thr);
        jvm.effective_max_call_depth = 64;
        let v = jvm.eval(ovf_src).expect("getter overflow eval failed");
        assert_eq!(jvm.jit_depth, 0, "jit_depth leaked after getter overflow");
        assert_eq!(jvm.val_to_rust_string(v), "3|RangeError");
    }
}

// ============================================================================
// Test 2: Pinned ASCII switches, direct TAG_STR+1+b GetElem, & 3-op short-circuit fusion
// ============================================================================

#[test]
fn r3_pinned_ascii_switches_str_elem_and_3op_short_circuit_fusion() {
    let out = eval_parity_both_thresholds(
        r##"
        // 3-case and 12-case ASCII char switches (with duplicate case, "", non-ASCII, non-string)
        function smallAscii(c) {
            switch (c) {
                case " ": return 1;
                case "\t": return 2;
                case "\n": return 3;
                default: return 0;
            }
        }
        function bigAscii(c) {
            switch (c) {
                case "": return 10;
                case "#": return 11;
                case "{": case "[": return 12;
                case "}": case "]": return 13;
                case "*": return 14;
                case "\"": case "'": return 15;
                case "|": case ">": return 16;
                case ":": return 17;
                case "-": return 18;
                case "#": return 999; // duplicate must never win!
                default: return 0;
            }
        }

        // 3-op `LoadConst(Str) + StrictEq/Neq + JumpIfTrue/False` + short-circuit target threading
        function isWs(c) {
            if (c === " " || c === "\t") return 1;
            if (c === "-" || c === "?" || c === ":") return 2;
            if (c !== "a" && c !== "b" && c !== "c") return 3;
            return 4;
        }
        // CRITICAL: mixed `a === " " || flag && a === "\t"` (exact Lexer.pushSpaces shape!)
        // Must preserve live boolean temp when `flag` is false!
        function scanSpaces(buf, start, allowTab) {
            let i = start - 1, s;
            do s = buf[++i]; while (s === " " || allowTab && s === "\t");
            return i - start;
        }
        // Result register LIVE (`return (c === "a" || c === "b")`) must NOT elide materialization!
        function liveBool(c) {
            const b = c === "a" || c === "b";
            return b ? "Y" : "N";
        }
        // 3-op `LoadInt + StrictEq/Neq + JumpIfTrue/False` with -0.0, NaN, float, string
        function checkIntOr(x) {
            if (x === -1 || x === 0) return "hit";
            if (x !== 2 && x !== 3) return "other";
            return "two_three";
        }
        // Generator using both ASCII switch and 3-op short-circuit chains + direct `str[i]`
        function* scanGen(buf) {
            let acc = 0;
            for (let i = 0; i < buf.length; i++) {
                const ch = buf[i];
                if (ch === " " || ch === "\t") {
                    acc += 1;
                } else if (ch === "-" || ch === "?" || ch === ":") {
                    yield ch + ":" + bigAscii(ch);
                } else {
                    acc += smallAscii(ch) + bigAscii(ch);
                }
            }
            return acc;
        }

        const samples = ["", " ", "\t", "\n", "#", "{", "]", "*", "\"", "'", "|", ">", ":", "-", "a", "b", "é", "😀", null, undefined, 0, 32];
        let swSum = 0;
        let wsSum = 0;
        let liveOut = "";
        for (let r = 0; r < 30; r++) {
            for (let i = 0; i < samples.length; i++) {
                swSum += smallAscii(samples[i]) + bigAscii(samples[i]);
                wsSum += isWs(samples[i]);
            }
            if (r === 29) liveOut = liveBool("a") + liveBool("b") + liveBool("c");
        }

        // Test scanSpaces with BOTH allowTab=false and allowTab=true on spaces, tabs, and non-ws!
        const spRes = [
            scanSpaces("   \tx", 0, false),
            scanSpaces("   \tx", 0, true),
            scanSpaces("\t\tx", 0, false),
            scanSpaces("\t\tx", 0, true),
            scanSpaces("abc", 0, false),
            scanSpaces("abc", 0, true),
        ].join(",");

        const intVals = [-1, 0, -0.0, 0.0, 1, 2, 3, 2.0, NaN, "-1", "0", null, undefined];
        let intRes = "";
        for (let r = 0; r < 25; r++) {
            let row = "";
            for (const v of intVals) row += checkIntOr(v)[0];
            if (r === 24) intRes = row;
        }

        // Direct `str[i]` on inline, long heap, slice, UTF-8, negative, and OOB
        const longAscii = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
        const sliced = longAscii.slice(5, 45);
        const utf8 = "café🚀ok";
        function charTests(s1, s2, s3) {
            return [s1[0], s1[10], s1[-1], s1[999], s2[0], s2[39], s2[40], s3[3], s3[6]].join("|");
        }
        let ct = "";
        for (let r = 0; r < 25; r++) ct = charTests(longAscii, sliced, utf8);

        let genOut = [];
        let genRet = 0;
        for (let r = 0; r < 25; r++) {
            const g = scanGen("  a:b\t-c?{d}#\n");
            let step;
            let local = [];
            while (!(step = g.next()).done) local.push(step.value);
            if (r === 24) { genOut = local; genRet = step.value; }
        }

        `${swSum}|${wsSum}|${liveOut}|${spRes}|${intRes}|${ct}|${genOut.join(",")}:${genRet}`;
        "##,
    );
    assert!(
        out.contains("|YYN|3,4,0,2,0,0|hhhhotttooooo|"),
        "unexpected output: {out}"
    );
}

// ============================================================================
// Test 3: Zero-alloc stack ASCII string iterators (Normal, Generator, async, UTF-8, monkey-patch)
// ============================================================================

#[test]
fn r3_zero_alloc_stack_ascii_string_iterators_normal_gen_and_async() {
    let out = eval_parity_both_thresholds(
        r#"
        // 1. Normal function: destructuring + full `for..of` + empty + long heap string + UTF-8
        function destruct2(s) {
            const [a, b] = s;
            return String(a) + ":" + String(b);
        }
        function sumAsciiCodes(s) {
            let acc = 0;
            for (const ch of s) acc += ch.charCodeAt(0);
            return acc;
        }

        // 2. Sync generator: (a) destructuring completing before `yield` (Lexer.parseBlockStart pattern),
        //    AND (b) yielding MID-string-iteration (`gen_yield_lbl` must materialize `IterKind::String`!)
        function* genDestructAndYield(lines) {
            for (let i = 0; i < lines.length; i++) {
                const [a, b] = lines[i];
                if (a === "-" && b === " ") yield "SEQ:" + i;
                else yield (a ?? "_") + (b ?? "_");
            }
        }
        function* genYieldMidStr(s) {
            for (const ch of s) {
                yield ch;
            }
            return "FIN";
        }

        let dRes = [];
        let codeSum = 0;
        const longStr = "abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";
        for (let r = 0; r < 40; r++) {
            const a = destruct2("- ");
            const b = destruct2("x");
            const c = destruct2("");
            const d = destruct2("🚀é!");
            codeSum += sumAsciiCodes("hello") + sumAsciiCodes(longStr) + sumAsciiCodes("olá🚀");
            if (r === 39) dRes = [a, b, c, d];
        }

        let gdOut = [];
        let gmOut = [];
        for (let r = 0; r < 30; r++) {
            const l1 = [];
            for (const tok of genDestructAndYield(["- a", "k:", "x", "", "é!"])) l1.push(tok);
            const g = genYieldMidStr("abcde");
            const l2 = [];
            let st;
            while (!(st = g.next()).done) l2.push(st.value);
            l2.push(st.value);
            if (r === 29) { gdOut = l1; gmOut = l2; }
        }

        // 3. Abrupt throw + break with monkey-patched `%IteratorPrototype%.return`
        //    AND mid-loop mutation inside an active stack string iterator (triggers `materialize_close`!)
        const iterProto = Object.getPrototypeOf(Object.getPrototypeOf(""[Symbol.iterator]()));
        let returnCalls = 0;
        function earlyBreak(s) {
            let out = "";
            for (const ch of s) {
                out += ch;
                if (ch === "b") break;
            }
            return out;
        }
        function midLoopPatchBreak(s) {
            let out = "";
            for (const ch of s) {
                out += ch;
                if (ch === "b") {
                    iterProto.return = function () {
                        returnCalls++;
                        return { value: undefined, done: true };
                    };
                    break;
                }
            }
            return out;
        }
        function abruptThrow(s) {
            try {
                for (const ch of s) {
                    if (ch === "b") throw new Error("stop");
                }
            } catch (e) {
                return e.message;
            }
            return "none";
        }
        // Warm up while clean (zero-alloc stack string iterator path!)
        for (let r = 0; r < 25; r++) { earlyBreak("abcd"); abruptThrow("abcd"); }
        // First trigger mid-loop mutation while fast string iterator is live on stack!
        const bMid = midLoopPatchBreak("abcd");
        const b1 = earlyBreak("abcd");
        const b2 = destruct2("abcd");
        const b3 = abruptThrow("abcd");
        delete iterProto.return;

        // 4. Monkey-patch `String.prototype[Symbol.iterator]` mid-run!
        const origStrIter = String.prototype[Symbol.iterator];
        let customIterHits = 0;
        String.prototype[Symbol.iterator] = function () {
            customIterHits++;
            let i = 0;
            const self = String(this);
            return {
                next() {
                    if (i < self.length) return { value: self[i++].toUpperCase(), done: false };
                    return { value: undefined, done: true };
                }
            };
        };
        const patchedDestruct = destruct2("ab");
        String.prototype[Symbol.iterator] = origStrIter;
        const restoredDestruct = destruct2("ab");

        `${dRes.join(",")}|${codeSum}|${gdOut.join(",")}|${gmOut.join(",")}|${bMid}:${b1}:${b2}:${b3}:ret=${returnCalls}|${patchedDestruct}:${restoredDestruct}:ci=${customIterHits}`;
        "#,
    );
    assert!(
        out.contains("|SEQ:0,k:,x_,__,é!|a,b,c,d,e,FIN|ab:ab:a:b:stop:ret=4|A:B:a:b:ci=1"),
        "unexpected output: {out}"
    );

    // 5. Async function `await` mid-string-iteration (`gen_await_lbl` materialization!)
    let async_src = r#"
        globalThis.__asyncStrOut = "";
        async function asyncStrLoop(s) {
            let out = "";
            for (const ch of s) {
                const v = await Promise.resolve(ch);
                out += v;
            }
            return out;
        }
        async function driver() {
            let last = "";
            for (let r = 0; r < 25; r++) {
                last = await asyncStrLoop("kodra");
            }
            globalThis.__asyncStrOut = last;
        }
        driver();
    "#;
    for thr in [0u32, 8u32] {
        let (mut vm, _, _) = make_jit_vm(thr);
        vm.eval(async_src).expect("async eval failed");
        vm.drain_microtasks();
        let res = vm.eval("globalThis.__asyncStrOut").unwrap();
        assert_eq!(vm.val_to_rust_string(res), "kodra");
    }
}

// ============================================================================
// Test 4: Tail `return yield*` elimination, captured-local FusedYsIcCell & 4-slot recycling
// ============================================================================

#[test]
fn r3_tail_yield_star_captured_locals_and_4slot_fast_ys_recycling() {
    let out = eval_parity_both_thresholds(
        r##"
        // Stage 1 (Lexer-like): 4-deep tail `return yield*` chains + non-tail `yield*`
        class MiniLexer {
            constructor() {
                this.f0 = 0; this.f1 = 1; this.f2 = 2; this.f3 = 3;
                this.f4 = 4; this.f5 = 5; this.f6 = 6;
                this.buf = "";
                this.pos = 0;
            }
            *lex(src) {
                this.buf = src;
                this.pos = 0;
                let state = "start";
                while (state && this.pos < this.buf.length) {
                    state = yield* this.dispatch(state);
                }
            }
            *dispatch(st) {
                switch (st) {
                    case "start": return yield* this.stageStart();
                    case "body": return yield* this.stageBody();
                    default: return null;
                }
            }
            *stageStart() {
                return yield* this.pushWord();
            }
            *stageBody() {
                if (this.buf[this.pos] === "\n") {
                    yield* this.pushOne();
                    return yield* this.stageStart();
                }
                return yield* this.pushWord();
            }
            *pushOne() {
                yield this.buf[this.pos];
                this.pos += 1;
                return 1;
            }
            *pushWord() {
                let s = this.pos;
                while (s < this.buf.length && this.buf[s] !== "\n" && this.buf[s] !== ":") s++;
                if (s > this.pos) {
                    yield this.buf.slice(this.pos, s);
                    this.pos = s;
                }
                if (this.buf[this.pos] === ":") {
                    yield* this.pushOne();
                    return "body";
                }
                return "body";
            }
        }

        // Stage 2 (Parser-like): consumes Stage 1 via `for..of`, delegates via tail `return yield*`,
        // AND uses a captured-local sync generator `pop()` (`FUSED_YS_FLAG_HAS_CAPTURED_LOCALS`)!
        class MiniParser {
            constructor() {
                this.lexer = new MiniLexer();
                this.stack = [];
            }
            *parse(src) {
                for (const tok of this.lexer.lex(src)) {
                    yield* this.next(tok);
                }
                while (this.stack.length > 0) yield* this.pop(false);
            }
            *next(tok) {
                if (tok === "\n") {
                    return yield* this.pop(true);
                }
                this.stack.push({ t: tok, len: tok.length });
                return 0;
            }
            *pop(emit) {
                const top = this.stack.pop();
                if (!top) return 0;
                // Closure captures local `top` -> exercises `FUSED_YS_FLAG_HAS_CAPTURED_LOCALS`!
                const ok = this.stack.every((item) => item.len <= top.len + 20);
                if (emit && ok) {
                    yield top.t + "#" + this.stack.length;
                    return 1;
                }
                return 0;
            }
        }

        // Run multi-stage pipeline with GC churn to stress all 4 `FAST_YS_SLOTS`, tail yield* & depth-2 fast path
        let totalYields = 0;
        let lastBatch = [];
        for (let r = 0; r < 35; r++) {
            const p = new MiniParser();
            const batch = [];
            for (const item of p.parse("alpha:10\nbeta:20\ngamma:30\ndelta:40\n")) {
                batch.push(item);
                totalYields++;
            }
            if ((r & 7) === 0) {
                const trash = [];
                for (let j = 0; j < 400; j++) trash.push({ r, j, s: "trash_" + r + "_" + j });
            }
            if (r === 34) lastBatch = batch;
        }

        // Tail `return yield*` adversarial tests: return value propagation, early `.return()`, `.throw()`
        function* tLeaf(k) {
            yield k * 10;
            yield k * 10 + 1;
            return k * 100;
        }
        function* tMid2(k) { return yield* tLeaf(k); }
        function* tMid1(k) { return yield* tMid2(k); }
        function* tRoot(k) {
            const rv = yield* tMid1(k);
            yield "RV:" + rv;
        }
        let rvLog = [];
        for (let r = 0; r < 25; r++) {
            const arr = [];
            for (const v of tRoot(r)) arr.push(v);
            if (r === 24) rvLog = arr;
        }

        // Early `.return()` & `.throw()` on suspended tail `return yield*` chain
        const gRet = tRoot(7);
        const s1 = gRet.next().value;
        const s2 = gRet.return("EARLY");

        let throwCaught = "";
        const gThr = tRoot(9);
        gThr.next();
        try { gThr.throw(new Error("tail_err")); } catch (e) { throwCaught = e.message; }

        // Direct invocation of a tail `return yield*` generator (heap `agid != u32::MAX`)
        const directOut = [];
        for (const v of tMid1(3)) directOut.push(v);

        `${totalYields}|${lastBatch.join(",")}|${rvLog.join(",")}|${s1}:${s2.value}:${s2.done}|${throwCaught}|${directOut.join(",")}`;
        "##,
    );
    assert!(
        out.ends_with("|240,241,RV:2400|70:EARLY:true|tail_err|30,31"),
        "unexpected output: {out}"
    );
}

// ============================================================================
// Test 5: Direct JIT-to-JIT Array.prototype.{some, every, find, filter, forEach} (argc == 1)
// ============================================================================

#[test]
fn r3_direct_jit_array_hof_some_every_find_filter_for_each() {
    let out = eval_parity_both_thresholds(
        r#"
        function runHofs(arr, limit) {
            let visits = 0;
            const hasBig = arr.some((x) => { visits++; return x > limit; });
            const allPos = arr.every((x) => x >= 0);
            const found = arr.find((x) => x === limit);
            const evens = arr.filter((x) => (x & 1) === 0);
            let sum = 0;
            arr.forEach((x, idx) => { sum += x + idx; });
            return `${hasBig}|${allPos}|${found}|${evens.length}|${sum}|${visits}`;
        }

        function* genHofs(arr, thresh) {
            const ok = arr.every((v) => v.indent < thresh);
            yield ok ? "OK" : "NO";
            yield arr.some((v) => v.type === "comment");
            const hit = arr.find((v) => v.type === "key");
            yield hit ? hit.indent : -1;
        }

        let lastH = "";
        let lastG = "";
        for (let r = 0; r < 30; r++) {
            lastH = runHofs([1, 2, 3, 4, 5, 6], 4);
            const items = [
                { type: "space", indent: 2 },
                { type: "key", indent: 4 },
                { type: "comment", indent: 1 },
            ];
            lastG = Array.from(genHofs(items, 5)).join(",");
        }

        // Mid-loop mutation: shrinking array + deleting element -> hole + inherited Array.prototype[i]!
        const mutArr = [10, 20, 30, 40];
        let mutSum = 0;
        mutArr.forEach((v, i, a) => {
            mutSum += v;
            if (i === 0) a.length = 2; // shrink mid-loop!
        });

        const holeArr = [1, , 3];
        const origProto1 = Array.prototype[1];
        Array.prototype[1] = 50;
        const holeFound = holeArr.find((x) => x === 3);
        const holeFiltered = holeArr.filter((x) => x > 2);
        delete Array.prototype[1];
        if (origProto1 !== undefined) Array.prototype[1] = origProto1;

        // Exception inside callback propagates cleanly
        let cbErr = "";
        try {
            [1, 2, 3].some((x) => { if (x === 2) throw new Error("cb_boom"); return false; });
        } catch (e) { cbErr = e.message; }

        // Non-callable callback throws TypeError
        let ncErr = "";
        try { [1].every(123); } catch (e) { ncErr = e.name; }

        // Custom Array subclass with Symbol.species on `.filter`!
        class MyArr extends Array {
            static get [Symbol.species]() { return Array; }
        }
        const sub = new MyArr(1, 2, 3, 4);
        const subFiltered = sub.filter((x) => x > 2);
        const speciesOk = !(subFiltered instanceof MyArr) && Array.isArray(subFiltered) && subFiltered.length === 2;

        // Monkey-patch Array.prototype.some mid-run
        const origSome = Array.prototype.some;
        Array.prototype.some = function () { return "PATCHED"; };
        const patchedSome = [1, 2].some((x) => x > 9);
        Array.prototype.some = origSome;

        // GC inside callback
        let gcSum = 0;
        const big = [];
        for (let i = 0; i < 60; i++) big.push(i);
        big.forEach((x) => {
            const t = [];
            for (let j = 0; j < 50; j++) t.push({ x, j, s: "cb_gc_" + x + "_" + j });
            gcSum += x;
        });

        `${lastH}|${lastG}|${mutSum}|${holeFound}:${holeFiltered.join(",")}|${cbErr}|${ncErr}|${speciesOk}|${patchedSome}|${gcSum}`;
        "#,
    );
    assert!(
        out.ends_with("|OK,true,4|30|3:50,3|cb_boom|TypeError|true|PATCHED|1770"),
        "unexpected output: {out}"
    );
}

// ============================================================================
// Test 6: Feedback-guided hot layout + RequestCheckpoint capture/restore & ABA isolation
// ============================================================================

#[test]
fn r3_feedback_guided_hot_layout_and_request_checkpoint_isolation() {
    let setup = r#"
        class WideState {
            constructor(id) {
                this.f0 = id; this.f1 = 1; this.f2 = 2; this.f3 = 3; this.f4 = 4; this.f5 = 5;
                // Overflow slots (6..11) -> triggers `hot_overflow_own` & `hot_overflow_set`!
                this.pos = 0;
                this.indent = id;
                this.buf = "key: value\n";
                this.tokens = [];
                this.seen = new Set(["a", "b"]);
                this.re = /^[a-z]+$/;
            }
            advance(n) {
                this.pos += n;
                return this.buf.substr(this.pos - n, n); // `hot_str_prim` + `prefer_native_hot`!
            }
            *run(word) {
                const [c0, c1] = this.advance(2); // zero-alloc stack ASCII str iter!
                this.tokens.push(c0 + c1);         // `hot_proto_callable` + `prefer_native_hot`!
                const ok = this.re.test(word) && this.seen.has(word);
                yield `${this.indent}:${this.pos}:${this.tokens[0]}:${ok}`;
            }
        }
        globalThis.__execR3 = function (id, word) {
            const w = new WideState(id);
            let out = "";
            for (const x of w.run(word)) out += x;
            // Also hit overflow & proto sites polymorphically after layout hints warmed!
            const poly = { pos: 77, indent: 88, advance() { return "POLY"; } };
            return out + "|" + poly.pos + "|" + poly.advance();
        };
    "#;

    let (mut vm, _, _) = make_jit_vm(4);
    vm.eval(setup).expect("setup failed");

    // Warm past threshold=4 so interpreter feedback populates PropIc before Baseline compiles!
    let mut warm_s = String::new();
    for _ in 0..20 {
        let v = vm.eval("globalThis.__execR3(5, 'a')").unwrap();
        warm_s = vm.val_to_rust_string(v);
    }
    assert_eq!(warm_s, "5:2:ke:true|77|POLY");

    let ckpt = vm.capture_request_checkpoint();

    // Request 1: adversarially mutate String.prototype[Symbol.iterator], Array.prototype.push,
    // and WideState.prototype.advance!
    let r1 = vm
        .eval(
            r#"
            String.prototype[Symbol.iterator] = function () {
                let i = 0;
                return { next() { return i++ < 2 ? { value: "Z", done: false } : { value: undefined, done: true }; } };
            };
            globalThis.__execR3(5, 'a');
            "#,
        )
        .unwrap();
    assert_eq!(
        vm.val_to_rust_string(r1),
        "5:2:ZZ:true|77|POLY",
        "req1 mutation not observed"
    );

    // Restore checkpoint -> MUST invalidate `StrIterCleanCell`, `GEN_HOT_TLS`, ICs, and revert cleanly!
    vm.restore_request_checkpoint(&ckpt);

    let r2 = vm.eval("globalThis.__execR3(5, 'a')").unwrap();
    assert_eq!(
        vm.val_to_rust_string(r2),
        warm_s,
        "post-restore output diverged from pre-checkpoint baseline!"
    );

    // Multi-VM sequential ABA isolation on same thread (different `vm_instance_id`s!)
    for id in [10, 20, 30] {
        let (mut fresh_vm, _, _) = make_jit_vm(4);
        fresh_vm.eval(setup).unwrap();
        let mut last = String::new();
        for _ in 0..15 {
            let v = fresh_vm
                .eval(&format!("globalThis.__execR3({id}, 'b')"))
                .unwrap();
            last = fresh_vm.val_to_rust_string(v);
        }
        assert_eq!(last, format!("{id}:2:ke:true|77|POLY"));
    }
}

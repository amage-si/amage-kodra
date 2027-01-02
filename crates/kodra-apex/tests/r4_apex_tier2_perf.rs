//! Round 4 Tier-2 (`kodra-apex::loop_compiler`) Optimization & Soundness Verification Suite:
//! - Outlier-clustered `IntSwitchPlan` (dense ASCII cluster + sparse Unicode outliers + `f64` `-0.0` / `10.0`)
//! - Self-healing O(1) Constant-Property / Enum `switch` (`LoopPropSwitchCell` `DenseObj`, `DenseInt`,
//!   `HashBits`, live mutation self-healing, getter/Proxy fallback, & `RequestCheckpoint::restore`)
//! - Inline pure prototype getters (`<= 32` ops, depth-1 + depth-2 `this` & general receivers + dynamic shadowing)
//! - Way-0 `OwnOverflow` / `ProtoInline` / `Missing` CSE-preserving `MonoGetFast::None` & `MonoSetFast::None`
//!   + `< TAG_STR` write-barrier skip + `> 8,500` overflow objects Minor/Major GC stress (`0x2000` boundary!)
//! - Empty-string `"" + str` / `str + ""` identity fast path, `fast_array_destructs` on `captured_locals`,
//!   `Op::CreateClass` & `Op::DefineMethod` in Tier-2, `FusedMapSet` (`Map.{get,has,set}`, `Set.{has,add}`),
//!   inner-loop `VirtualMatch` v2, and zero-alloc `VirtualObjKeysPlan` (`Object.keys(obj)` + `obj[k]` slot fusion).

use kodra_apex::ApexBackend;
use kodra_vm::{
    GenJitFn, JitBackend, JitCmp2Fn, JitCompileOutcome, JitFn, JitFn1, JitOsrFn, Vm,
};

struct LoopOnly {
    inner: ApexBackend,
}

impl JitBackend for LoopOnly {
    fn supports_baseline(&self) -> bool {
        self.inner.supports_baseline()
    }
    fn vm_ic_ptrs(&self) -> kodra_vm::JitBackendVmPtrs {
        self.inner.vm_ic_ptrs()
    }
    fn compile_chunk(&mut self, vm: &Vm, chunk_idx: usize) -> Option<JitFn> {
        self.inner.compile_chunk(vm, chunk_idx)
    }
    fn compile_chunk_baseline(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
        self.inner.compile_chunk_baseline(vm, chunk_idx)
    }
    fn compile_chunk_opt(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
        self.inner.apex.compile_loop_chunk(vm, chunk_idx)
    }
    fn take_last_fast_entries(&mut self) -> (Option<JitFn1>, Option<JitCmp2Fn>) {
        self.inner.apex.take_last_loop_fast_entries()
    }
    fn compile_chunk_osr(&mut self, vm: &Vm, chunk_idx: usize, pc: usize) -> Option<JitOsrFn> {
        self.inner.compile_chunk_osr(vm, chunk_idx, pc)
    }
    fn take_last_osr_entry(&mut self) -> Option<(JitFn, Option<JitFn1>, Option<JitCmp2Fn>)> {
        self.inner.take_last_osr_entry()
    }
    fn compile_chunk_generator(&mut self, vm: &Vm, chunk_idx: usize) -> Option<(GenJitFn, u16)> {
        self.inner.compile_chunk_generator(vm, chunk_idx)
    }
    fn on_request_checkpoint_restore(&mut self, obj_wm: usize, str_wm: usize) {
        self.inner.on_request_checkpoint_restore(obj_wm, str_wm);
    }
    fn on_chunks_truncated(&mut self, chunks_len: usize) {
        self.inner.on_chunks_truncated(chunks_len);
    }
    fn on_proto_epoch_bumped(&mut self, epoch: u64) {
        self.inner.on_proto_epoch_bumped(epoch);
    }
    fn fast_tier2_promotion(&self) -> bool {
        true
    }
}

fn assert_interp_and_tier2_parity(script: &str) {
    let mut interp = Vm::new();
    interp.jit_enabled = false;
    let exp = interp.eval(script).expect("interpreter eval failed");
    let exp_s = interp.val_to_rust_string(exp);

    let mut loop_vm = Vm::new();
    loop_vm.set_jit_backend(Box::new(LoopOnly {
        inner: ApexBackend::new(),
    }));
    let got_loop = loop_vm.eval(script).expect("loop_compiler eval failed");
    let got_loop_s = loop_vm.val_to_rust_string(got_loop);
    assert_eq!(got_loop_s, exp_s, "Tier-2 loop_compiler mismatch vs interpreter");

    let mut apex_vm = Vm::new();
    apex_vm.set_jit_backend(Box::new(ApexBackend::new()));
    let got_apex = apex_vm.eval(script).expect("ApexBackend eval failed");
    let got_apex_s = apex_vm.val_to_rust_string(got_apex);
    assert_eq!(got_apex_s, exp_s, "ApexBackend mismatch vs interpreter");
}

#[test]
fn r4_outlier_clustered_int_switch_and_f64_edge_cases() {
    assert_interp_and_tier2_parity(
        r#"
        function skipSpaceClassify(ch) {
            switch (ch) {
                case 9:
                case 11:
                case 12:
                    return 1;
                case 10:
                    return 2;
                case 13:
                    return 3;
                case 32:
                    return 4;
                case 47:
                    return 5;
                case 160:
                    return 6;
                case 8232:
                case 8233:
                    return 7;
                case 0:
                    return 8;
                default:
                    return 99;
            }
        }
        const samples = [
            9, 10, 11, 12, 13, 32, 47, 160, 8232, 8233, 0, -0.0,
            10.0, 8232.0, 10.5, NaN, Infinity, -1, 65, "32", null, undefined, {}
        ];
        let acc = 0;
        for (let r = 0; r < 120; r++) {
            for (let i = 0; i < samples.length; i++) {
                acc = (acc * 31 + skipSpaceClassify(samples[i])) | 0;
            }
        }
        String(acc);
        "#,
    );
}

#[test]
fn r4_prop_switch_dense_obj_dense_int_hash_mutation_getter_and_checkpoint() {
    assert_interp_and_tier2_parity(
        r#"
        function makeParserModule() {
            function Tok(name) { this.label = name; }
            // > 8 properties on `env` so `env.tt` & `env.ctx` live in `OwnOverflow` slots,
            // exercising `PropSwitchPlan` + `BB-ShapeCSE` (`ov_ptr_cached`) dominance!
            const env = {
                p0: 0, p1: 1, p2: 2, p3: 3, p4: 4, p5: 5,
                tt: {
                    _break: new Tok("break"),
                    _case: new Tok("case"),
                    _const: new Tok("const"),
                    _continue: new Tok("continue"),
                    _debugger: new Tok("debugger"),
                    _default: new Tok("default"),
                    _do: new Tok("do"),
                    _else: new Tok("else"),
                    _for: new Tok("for"),
                    _function: new Tok("function"),
                    _if: new Tok("if"),
                    _return: new Tok("return"),
                    _switch: new Tok("switch"),
                    _throw: new Tok("throw"),
                    _try: new Tok("try"),
                    _var: new Tok("var"),
                    _while: new Tok("while"),
                },
                ctx: { bonus: 5 },
            };
            function dispatchStmt(t) {
                switch (t) {
                    case env.tt._break:
                    case env.tt._continue: return 1;
                    case env.tt._debugger: return 2;
                    case env.tt._do: return 3;
                    case env.tt._for: return 4;
                    case env.tt._function: return 5;
                    case env.tt._if: return 6;
                    case env.tt._return: return 7;
                    case env.tt._switch: return 8;
                    case env.tt._throw: return 9;
                    case env.tt._try: return 10;
                    case env.tt._var:
                    case env.tt._const: return 11;
                    case env.tt._while: return 12 + env.ctx.bonus;
                    case env.tt._case:
                    case env.tt._default:
                    case env.tt._else: return 13;
                    default: return 0;
                }
            }
            return { Tok, env, dispatchStmt };
        }

        const m = makeParserModule();
        const toks = Object.values(m.env.tt);
        toks.push(new m.Tok("ident"), null, 42);
        let h = 0;
        for (let r = 0; r < 100; r++) {
            for (let i = 0; i < toks.length; i++) {
                h = (h * 17 + m.dispatchStmt(toks[i])) | 0;
            }
        }
        // Mutate one watched token singleton -> must self-heal via FLAG_IS_PROTO + proto_epoch!
        const oldFor = m.env.tt._for;
        const newFor = new m.Tok("for2");
        m.env.tt._for = newFor;
        const afterMutOld = m.dispatchStmt(oldFor);
        const afterMutNew = m.dispatchStmt(newFor);

        // Install an observable getter on env.tt._return -> must fall back to exact JS arm order!
        let getterHits = 0;
        const origRet = m.env.tt._return;
        Object.defineProperty(m.env.tt, "_return", {
            get() {
                getterHits++;
                return origRet;
            },
            configurable: true,
        });
        // Matching `_break` happens BEFORE `_return`, so getter must NOT run!
        const earlyHit = m.dispatchStmt(m.env.tt._break);
        const hitsAfterEarly = getterHits;
        // Matching `_while` happens AFTER `_return`, so getter MUST run once!
        const lateHit = m.dispatchStmt(m.env.tt._while);
        const hitsAfterLate = getterHits;

        // DenseInt TS-style enum switch
        const SyntaxKind = { Id: 10, Lit: 11, Call: 14, Bin: 18, If: 22, Block: 25 };
        function classifyKind(k) {
            switch (k) {
                case SyntaxKind.Id: return 1;
                case SyntaxKind.Lit: return 2;
                case SyntaxKind.Call: return 3;
                case SyntaxKind.Bin: return 4;
                case SyntaxKind.If: return 5;
                case SyntaxKind.Block: return 6;
                default: return -1;
            }
        }
        let kh = 0;
        for (let r = 0; r < 100; r++) {
            kh += classifyKind(10) + classifyKind(18.0) + classifyKind(25) + classifyKind(99);
        }

        `${h}|${afterMutOld}|${afterMutNew}|${earlyHit}|${hitsAfterEarly}|${lateHit}|${hitsAfterLate}|${kh}`;
        "#,
    );

    // Also verify `LoopPropSwitchCell` across `RequestCheckpoint::capture()` & `restore()`!
    let mut vm = Vm::new();
    vm.set_jit_backend(Box::new(LoopOnly {
        inner: ApexBackend::new(),
    }));
    vm.eval(
        r#"
        globalThis.Tokens = { A: { k: 1 }, B: { k: 2 }, C: { k: 3 }, D: { k: 4 }, E: { k: 5 } };
        function sw(x) {
            switch (x) {
                case Tokens.A: return 10;
                case Tokens.B: return 20;
                case Tokens.C: return 30;
                case Tokens.D: return 40;
                case Tokens.E: return 50;
                default: return -1;
            }
        }
        for (let i = 0; i < 60; i++) sw(Tokens.C);
        "#,
    )
    .unwrap();
    let ckpt = vm.capture_request_checkpoint();
    let r1 = vm
        .eval(
            r#"
            const freshD = { k: 400 };
            Tokens.D = freshD;
            let s = 0;
            for (let i = 0; i < 40; i++) s += sw(freshD);
            s;
            "#,
        )
        .unwrap();
    assert_eq!(r1.as_int(), Some(1600));
    vm.restore_request_checkpoint(&ckpt);
    let r2 = vm
        .eval(
            r#"
            let s = 0;
            for (let i = 0; i < 40; i++) s += sw(Tokens.D) + sw({ k: 400 });
            s;
            "#,
        )
        .unwrap();
    assert_eq!(r2.as_int(), Some(40 * (40 - 1)));
}

#[test]
fn r4_inline_prototype_getters_depth2_and_shadowing() {
    assert_interp_and_tier2_parity(
        r#"
        function BigParser(input) {
            // > 12 fields so overflow slots + CSE + getters interact!
            this.p0 = 1; this.p1 = 2; this.p2 = 3; this.p3 = 4; this.p4 = 5; this.p5 = 6;
            this.p6 = 7; this.p7 = 8; this.p8 = 9; this.p9 = 10;
            this.input = input;
            this.pos = 0;
            this.scopeStack = [{ flags: 1 }, { flags: 6 }];
        }
        BigParser.prototype.currentVarScope = function() {
            return this.scopeStack[this.scopeStack.length - 1];
        };
        Object.defineProperties(BigParser.prototype, {
            inGenerator: { get: function() { return (this.currentVarScope().flags & 2) > 0; }, configurable: true },
            inAsync: { get: function() { return (this.currentVarScope().flags & 4) > 0; }, configurable: true },
            canAwait: { get: function() { return this.inAsync && !this.inGenerator; }, configurable: true },
        });
        BigParser.prototype.step = function() {
            this.pos = (this.pos + 1) | 0;
            let v = this.p8 + this.p9;
            if (this.inGenerator) v += 100;
            if (this.inAsync) v += 200;
            if (this.canAwait) v += 400;
            return v + this.pos;
        };

        // General non-`this` receiver getter (both built-in-colliding `.size` & custom `.count`)
        class Pool {
            constructor() { this.map = new Map([["a", 1], ["b", 2], ["c", 3]]); }
            get size() { return this.map.size; }
            get count() { return this.map.size; }
        }
        function sumPoolAndParser(p, pool) {
            let s = 0;
            for (let i = 0; i < 120; i++) {
                s += p.step() + pool.size + pool.count;
            }
            return s;
        }

        const p = new BigParser("hello");
        const pool = new Pool();
        const a = sumPoolAndParser(p, pool);

        // Shadow `inGenerator` on `p` with an own property -> must invalidate shape guard cleanly!
        Object.defineProperty(p, "inGenerator", { value: false, configurable: true });
        const b = sumPoolAndParser(p, pool);

        // Redefine `Pool.prototype.size` & `count` getters -> must bump proto_epoch and fall back!
        Object.defineProperty(Pool.prototype, "size", { get() { return 77; } });
        Object.defineProperty(Pool.prototype, "count", { get() { return 55; } });
        const c = sumPoolAndParser(p, pool);

        `${a}|${b}|${c}`;
        "#,
    );
}

#[test]
fn r4_overflow_8192_realloc_cse_nested_jit_and_cold_way0_preservation() {
    // Regression test for > 8,192 overflow objects (`0x2000` boundary!) created/mutated across
    // nested `Array.prototype.filter`/`map` callbacks (`jit_depth > 1`) + cold Way-0 `OwnOverflow`!
    assert_interp_and_tier2_parity(
        r#"
        function Ver(maj, min, pat, raw) {
            this.a0 = 0; this.a1 = 1; this.a2 = 2; this.a3 = 3; this.a4 = 4; this.a5 = 5;
            this.major = maj;
            this.minor = min;
            this.patch = pat;
            this.raw = raw;
        }
        Ver.prototype.format = function(coldFlag) {
            let p = this.patch;
            if (coldFlag) {
                this.raw = this.raw + "!";
                p = this.patch + this.minor;
            }
            return this.major + "." + this.minor + "." + p;
        };

        const list = [];
        for (let i = 0; i < 300; i++) {
            list.push(new Ver(i & 3, (i >> 2) & 3, i & 7, "v" + i));
        }
        function runBatch(items, cold) {
            let s = 0;
            for (let idx = 0; idx < items.length; idx++) {
                // Allocate fresh 10-prop overflow objects inside direct JS-to-JS `jit_depth >= 1`
                // so total overflow allocations cross the 8,192 (`0x2000`) capacity boundary!
                const v = items[idx];
                const tmp = new Ver(v.major, v.minor, (v.patch + idx) & 15, v.raw);
                s += tmp.format(cold).length;
            }
            return s;
        }
        let totalLen = 0;
        for (let round = 0; round < 35; round++) {
            const cold = round === 30;
            totalLen += runBatch(list, cold);
        }
        String(totalLen);
        "#,
    );
}

#[test]
fn r4_virtual_object_keys_fused_map_set_inner_vmatch_empty_str_and_classes() {
    assert_interp_and_tier2_parity(
        r#"
        // 1. Zero-alloc `Object.keys(node)` + `node[k]` direct slot load (both inline & overflow shapes + Array fallback!)
        function walk(node, acc) {
            if (!node || typeof node !== "object") return;
            if (typeof node.type === "string") acc.count++;
            const keys = Object.keys(node);
            for (let i = 0; i < keys.length; i++) {
                const k = keys[i];
                if (k === "type" || k === "start" || k === "end") continue;
                const v = node[k];
                if (Array.isArray(v)) {
                    for (let j = 0; j < v.length; j++) walk(v[j], acc);
                } else if (v && typeof v === "object") {
                    walk(v, acc);
                } else if (typeof v === "number") {
                    acc.numSum += v;
                }
            }
        }
        function makeOverflowNode(v) {
            return {
                type: "Big", start: 0, end: 10,
                f3: 1, f4: 2, f5: 3, f6: 4, f7: v,
                child: { type: "Leaf", start: 1, end: 2, val: v * 2 }
            };
        }
        const root = {
            type: "Program",
            start: 0,
            end: 100,
            body: [makeOverflowNode(3), makeOverflowNode(5), makeOverflowNode(7)]
        };
        const acc = { count: 0, numSum: 0 };
        for (let r = 0; r < 80; r++) walk(root, acc);
        // Also pass an Array directly to `walk` (`Object.keys([10, 20])` fallback!)
        walk([10, 20], acc);

        // 2. Fused `Map.{get,has,set}` & `Set.{has,add}` preserving `BB-ShapeCSE` on `ObjKind::Plain`
        function trackGraph(items) {
            const seen = new Set();
            const memo = new Map();
            let total = 0;
            for (let i = 0; i < items.length; i++) {
                const it = items[i];
                const base = it.x + it.y;
                if (!seen.has(it.id)) {
                    seen.add(it.id);
                    memo.set(it.id, base + it.z);
                }
                if (memo.has(it.id)) {
                    total += memo.get(it.id) + it.z;
                }
            }
            return total + seen.size + memo.size;
        }
        const graphItems = [];
        for (let i = 0; i < 60; i++) {
            graphItems.push({ id: i & 15, x: i, y: i * 2, z: 3 });
        }
        let gTotal = 0;
        for (let r = 0; r < 80; r++) gTotal += trackGraph(graphItems);

        // 3. Inner-loop `VirtualMatch` (`re.exec(s)` read inside a nested `for` loop!) + `"" + slice`
        const RE = /^([a-z]+):(\d+),(\d+)/;
        function parseTokens(lines) {
            let sum = 0;
            let words = "";
            for (let i = 0; i < lines.length; i++) {
                const m = RE.exec(lines[i]);
                if (m !== null) {
                    let w = "";
                    w = w + m[1];
                    w = w + "";
                    for (let rep = 0; rep < 3; rep++) {
                        sum += Number(m[2]) + Number(m[3]) + m[0].length + m.index;
                    }
                    if (i === 0) words = w;
                }
            }
            return `${words}:${sum}`;
        }
        const sampleLines = ["foo:12,34", "skip", "bar:56,78", "baz:9,10"];
        let tokOut = "";
        for (let r = 0; r < 80; r++) tokOut = parseTokens(sampleLines);

        // 4. `fast_array_destructs` with `captured_locals` + `Op::CreateClass` / `Op::DefineMethod` in Tier-2 loop
        function destructAndClasses(pairs) {
            let s = 0;
            for (let i = 0; i < pairs.length; i++) {
                const [a, b] = pairs[i];
                const snap = () => a + b;
                class Local extends Object {
                    val() { return snap(); }
                }
                s += new Local().val();
            }
            return s;
        }
        const pairs = [[1, 2], [3, 4], [5, 6]];
        let clsSum = 0;
        for (let r = 0; r < 50; r++) clsSum += destructAndClasses(pairs);

        `${acc.count}|${acc.numSum}|${gTotal}|${tokOut}|${clsSum}`;
        "#,
    );
}

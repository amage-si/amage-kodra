//! Round 3 Tier-2 (`kodra-apex::loop_compiler`, `bb_cse`, `micro_inline`) Verification Suite:
//! 1. Shared per-slab cold call / inline-miss thunks & direct 3-insn permanent-OID `Math.*` guard
//!    (monomorphic, 4-way poly, megamorphic, BoundFn, sloppy `this`, GC gen reset, exceptions, monkey-patch)
//! 2. `ShapeSplitRegion` `Move`-aliased method inlining + cached `ov_data_ptr` + `ta_hoist` across
//!    pure inlined calls + `skipped_prop_cache` / `cached_split_props` + adversarial bailouts
//! 3. Ultra-lean shared `self_entry_lbl` + `HoistedSelfBinding` (global & ESM/env with
//!    `FLAG_HAS_OWN_META` + post-warmup shape transitions!) + `SelfPropLeaf` zero-frame peel +
//!    `bb_cse` mono-narrowing after `StartPolyGroup` + 2-insn self-move `UseCachedProp` +
//!    `FusedAddBitOr(Add|Sub|BitXor)` + adversarial mid-recursion Proxy/monkey-patch/overflow/fuel
//! 4. `MonoSetFast::PolyOwn` 2..3-way inline & overflow writable own stores + adversarial bailouts
//! 5. Zero-`Vm::new()` `OnceLock` intrinsic extractors soundness under early prototype mutation
//! 6. `RequestCheckpoint` isolation across all Round 3 paths + `callee_hints_cache` invalidation

#![cfg(all(target_arch = "x86_64", unix))]

use kodra_apex::ApexBackend;
use kodra_vm::{
    GenJitFn, JitBackend, JitCmp2Fn, JitCompileOutcome, JitFn, JitFn1, JitOsrFn, SandboxConfig,
    TerminationReason, Vm,
};

struct LoopOnlyBackend {
    inner: ApexBackend,
}

impl LoopOnlyBackend {
    fn new() -> Self {
        Self {
            inner: ApexBackend::new(),
        }
    }
}

impl JitBackend for LoopOnlyBackend {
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

fn make_vm_interp() -> Vm {
    let mut vm = Vm::new();
    vm.jit_enabled = false;
    vm
}

fn make_vm_loop_tier2() -> Vm {
    let mut vm = Vm::new();
    vm.set_jit_backend(Box::new(LoopOnlyBackend::new()));
    vm
}

fn make_vm_apex() -> Vm {
    let mut vm = Vm::new();
    vm.set_jit_backend(Box::new(ApexBackend::new()));
    vm
}

fn eval_str(vm: &mut Vm, code: &str) -> String {
    let v = vm.eval(code).expect("JS eval must succeed");
    vm.val_to_rust_string(v)
}

fn assert_tier2_and_apex_parity(code: &str, label: &str) -> String {
    let mut vm_i = make_vm_interp();
    let mut vm_l = make_vm_loop_tier2();
    let mut vm_a = make_vm_apex();
    let r_i = eval_str(&mut vm_i, code);
    let r_l = eval_str(&mut vm_l, code);
    let r_a = eval_str(&mut vm_a, code);
    assert_eq!(
        r_l, r_i,
        "[{label}] Tier-2 LoopCompiler mismatch vs Interpreter!\nLoop:   {r_l}\nInterp: {r_i}"
    );
    assert_eq!(
        r_a, r_i,
        "[{label}] Apex mismatch vs Interpreter!\nApex:   {r_a}\nInterp: {r_i}"
    );
    r_l
}

// ============================================================================
// 1. Shared Cold Call / Inline-Miss Thunks & Direct 3-Insn Math.* OID Guard
// ============================================================================

#[test]
fn r3_shared_cold_call_and_inline_miss_thunks_parity() {
    let code = r#"
        globalThis.__sloppyTag = 77;
        function sloppyReader(x) { return (this === globalThis ? this.__sloppyTag : this.v) + x; }
        function makeAdder(k) { return function(x) { return x + k; }; }

        const fns = [
            makeAdder(1),
            makeAdder(2),
            makeAdder(3),
            makeAdder(4),
            makeAdder(5),
            makeAdder(6),
            sloppyReader.bind({ v: 100 }),
            sloppyReader,
        ];

        function dispatchMega(arr, doThrow) {
            let acc = 0;
            for (let i = 0; i < arr.length; i++) {
                const fn = arr[i];
                if (doThrow && i === 3) {
                    try {
                        acc += (function() { throw new Error("boom-" + i); })();
                    } catch (e) {
                        acc += e.message.length;
                    }
                }
                acc += fn(i);
            }
            return acc;
        }

        // Inline-miss polymorphic method site (3 warm shapes -> 4th/5th/getter shapes hit inline_miss_prop/call!)
        class A { constructor(x) { this.x = x; } calc(w) { return this.x * w + 1; } }
        class B { constructor(x) { this.y = 1; this.x = x; } calc(w) { return this.x * w + 2; } }
        class C { constructor(x) { this.z = 2; this.y = 1; this.x = x; } calc(w) { return this.x * w + 3; } }
        class D { constructor(x) { this.w = 3; this.z = 2; this.x = x; } calc(w) { return this.x * w + 4; } }

        function runMethods(list) {
            let s = 0;
            for (let i = 0; i < list.length; i++) {
                s += list[i].calc(2);
            }
            return s;
        }

        // Direct 3-insn Math.* OID guard + monkey-patch fallback
        function mathMix(n) {
            let s = 0;
            for (let i = 1; i <= n; i++) {
                const a = Math.imul(i, 7);
                const b = Math.min(a, i * 3 + 5);
                const c = Math.max(b, i - 2);
                const d = Math.floor(c * 0.5) + Math.ceil(i * 0.25) + Math.trunc(-i * 0.3) + Math.round(i * 0.5) + Math.abs(-i);
                s = (s + d) | 0;
            }
            return s;
        }

        // Warm all sites into Tier-2
        const warmFns = [];
        for (let i = 0; i < 64; i++) warmFns.push(fns[i % fns.length]);
        let r1 = 0;
        for (let t = 0; t < 60; t++) r1 += dispatchMega(warmFns, t === 59);

        const warmObjs = [];
        for (let i = 0; i < 90; i++) {
            warmObjs.push(i % 3 === 0 ? new A(i) : i % 3 === 1 ? new B(i) : new C(i));
        }
        let r2 = 0;
        for (let t = 0; t < 60; t++) r2 += runMethods(warmObjs);
        // Trigger inline_miss_prop_thunk + inline_miss_call_thunk with 4th shape, getter, & thrown error
        const advObjs = [
            new A(5), new B(6), new C(7), new D(8),
            { x: 9, get calc() { return function(w) { return this.x * w + 100; }; } },
        ];
        r2 += runMethods(advObjs);
        let caughtMiss = "";
        try {
            runMethods([{ calc() { throw new TypeError("miss-exc"); } }]);
        } catch (e) {
            caughtMiss = e.message;
        }

        let r3 = 0;
        for (let t = 0; t < 60; t++) r3 = (r3 + mathMix(30)) | 0;
        // Monkey-patch Math.min & Math.imul and verify direct OID guard immediately falls back!
        const origMin = Math.min;
        const origImul = Math.imul;
        Math.min = (a, b) => a + b + 1;
        Math.imul = (a, b) => (a - b) | 0;
        const r3Patched = mathMix(10);
        Math.min = origMin;
        Math.imul = origImul;
        const r3Restored = mathMix(10);

        [r1, r2, caughtMiss, r3, r3Patched, r3Restored].join("|");
    "#;
    assert_tier2_and_apex_parity(code, "r3_shared_cold_call_and_inline_miss_thunks_parity");
}

// ============================================================================
// 2. ShapeSplitRegion Move-Alias + Overflow Cache + ta_hoist + Adversarial
// ============================================================================

#[test]
fn r3_shape_split_move_alias_ov_cache_ta_hoist_and_adversarial_bailouts() {
    let code = r#"
        class Ev1 {
            constructor(id, a, f, s, meta) {
                this.id = id; this.kind = 1; this.tenantId = id % 13;
                this.amount = a; this.fee = f; this.settled = s; this.meta = meta;
            }
            netAmount() { return this.settled === 1 ? this.amount - this.fee : this.amount * 0.5; }
            score(w) { return this.netAmount() * w + (this.tenantId % 7); }
        }
        class Ev2 {
            constructor(id, a, f, p, meta) {
                this.tenantId = id % 13; this.reason = (id % 5) + 1; this.id = id;
                this.fee = f; this.amount = a; this.kind = 2; this.partial = p; this.meta = meta;
            }
            netAmount() { return this.partial === 1 ? -(this.amount * 0.5 + this.fee) : -(this.amount + this.fee); }
            score(w) { return this.netAmount() * w - this.reason * 2; }
        }
        class Ev3 {
            constructor(id, u, p, tier, meta) {
                this.units = u; this.unitPrice = p; this.amount = u * p;
                this.id = id; this.kind = 3; this.tenantId = id % 13; this.tier = tier; this.meta = meta;
            }
            netAmount() { return this.amount * (this.tier === 2 ? 0.9 : 1.0); }
            score(w) { return this.netAmount() * w + this.units * 0.25; }
        }

        function aggregate(events) {
            let gross = 0, weighted = 0, prio = 0, kinds = 0;
            const len = events.length;
            for (let i = 0; i < len; i++) {
                const ev = events[i];
                gross += ev.amount;
                prio += ev.meta.priority + ev.meta.source;
                weighted += ev.score(1.05);
                kinds += ev.kind;
            }
            return Math.round(gross * 100) + "|" + Math.round(weighted * 100) + "|" + prio + "|" + kinds;
        }

        const list = [];
        for (let i = 0; i < 300; i++) {
            const m = i % 3;
            if (m === 0) list.push(new Ev1(i, 10 + i * 0.25, 1.5, i % 2, { source: 1, priority: i % 4 }));
            else if (m === 1) list.push(new Ev2(i, 20 + i * 0.5, 2.0, i % 3 === 0 ? 1 : 0, { priority: i % 4, extra: 1, source: 2 }));
            else list.push(new Ev3(i, 5 + (i % 10), 1.25, i % 3, { region: 1, source: 3, priority: i % 4, shard: 7 }));
        }

        // Warm into Tier-2 with ShapeSplitRegion + ta_hoist + Move-aliased score()
        let baseRes = "";
        for (let pass = 0; pass < 30; pass++) baseRes = aggregate(list);

        // Adversarial #1: 4th shape + getter returning different shapes on consecutive `.meta` accesses!
        let metaTick = 0;
        const getterEv = {
            amount: 42.5,
            kind: 9,
            get meta() {
                metaTick++;
                return metaTick % 2 === 1 ? { priority: 10, source: 20 } : { extra: 0, source: 30, priority: 40 };
            },
            score(w) { return 100 * w; },
        };
        // Adversarial #2: Proxy mutating `events.length = 0` mid-loop (tests ta_hoist invalidation!)
        const truncList = [list[0], null, list[1]];
        truncList[1] = new Proxy(list[1], {
            get(target, prop, recv) {
                if (prop === "amount") truncList.length = 0;
                return Reflect.get(target, prop, recv);
            }
        });
        const adv1 = aggregate([list[0], getterEv, list[2]]);
        let adv2 = "";
        try {
            adv2 = aggregate(truncList);
        } catch (e) {
            adv2 = "err:" + e.name;
        }

        // Adversarial #3: Prototype mutation mid-run (invalidates hoisted proto_epoch!)
        const origScore = Ev1.prototype.score;
        Ev1.prototype.score = function(w) { return w * 1000; };
        const adv3 = aggregate([list[0], list[1], list[2]]);
        Ev1.prototype.score = origScore;
        const adv4 = aggregate([list[0], list[1], list[2]]);

        [baseRes, adv1, metaTick, adv2, adv3, adv4].join("::");
    "#;
    assert_tier2_and_apex_parity(
        code,
        "r3_shape_split_move_alias_ov_cache_ta_hoist_and_adversarial_bailouts",
    );
}

// ============================================================================
// 3. HoistedSelfBinding + SelfPropLeaf + bb_cse Mono-Narrowing + Adversarial
// ============================================================================

#[test]
fn r3_self_entry_hoisted_binding_leaf_peel_and_mono_cse_narrowing() {
    // 3a. Global self-recursion + ESM-like module-env with accessor (`FLAG_HAS_OWN_META`) + post-warmup shape transitions!
    let code = r#"
        function buildTree(depth, seed) {
            if (depth === 0) return { tag: 0, val: ((seed * 37 + 11) % 101) - 50 };
            const op = (depth + seed) % 4;
            return {
                tag: 1,
                op,
                left: buildTree(depth - 1, (seed * 2 + 1) & 0xffff),
                right: buildTree(depth - 1, (seed * 2 + 2) & 0xffff),
            };
        }

        function evalTree(node) {
            if (node.tag === 0) return node.val;
            const l = evalTree(node.left);
            const r = evalTree(node.right);
            if (node.op === 0) return (l + r) | 0;
            if (node.op === 1) return (l - r) | 0;
            if (node.op === 2) return Math.imul(l, r);
            return (l ^ r) | 0;
        }

        // SelfLeafRet::Param0 variant (`if (node.tag === 0) return node;`)
        function identityLeafTransform(node) {
            if (node.tag === 0) return node;
            return {
                tag: 1,
                op: (node.op + 1) & 3,
                left: identityLeafTransform(node.right),
                right: identityLeafTransform(node.left),
            };
        }

        // Simulate ESM module environment object WITH an `import`-style live-binding accessor
        // (`FLAG_HAS_OWN_META`!) AND post-warmup shape transitions (`env.extra1 = ...`)!
        const env = {};
        Object.defineProperty(env, "importedConst", { get() { return 7; }, enumerable: true });
        env.evalEnv = function evalEnv(node) {
            if (node.tag === 0) return node.val;
            const l = env.evalEnv(node.left);
            const r = env.evalEnv(node.right);
            if (node.op === 0) return (l + r) | 0;
            if (node.op === 1) return (l - r) | 0;
            if (node.op === 2) return Math.imul(l, r);
            return (l ^ r) | 0;
        };

        // Warm all 4 functions well past Tier-2 promotion
        let acc = 0;
        for (let i = 0; i < 40; i++) {
            const t = buildTree(5, i + 1);
            const t2 = identityLeafTransform(t);
            acc = (acc + evalTree(t) + evalTree(t2) + env.evalEnv(t)) | 0;
        }

        // Transition `env`'s shape AFTER warmup (`S_WARM -> S_FINAL`, overflow properties!)
        env.late1 = 1; env.late2 = 2; env.late3 = 3; env.late4 = 4; env.late5 = 5;
        const postTrans = env.evalEnv(buildTree(5, 9));

        // Adversarial #1: Monkey-patch global `evalTree` BEFORE top-level call
        const savedEval = evalTree;
        evalTree = function(n) { return n.tag === 0 ? n.val * 10 : 999; };
        const patchedTop = savedEval(buildTree(3, 2)); // top call is savedEval, recursive calls MUST invoke patched evalTree!
        evalTree = savedEval;

        // Adversarial #2: Proxy on `node.left` mutates BOTH `evalTree` AND parent `node.op` MID-recursion!
        // ECMA-262 order: `evalTree(node.left)` evaluates `evalTree` BEFORE `node.left`, so the
        // `node.left` call itself MUST still call `savedEval`, while `node.right` MUST call the
        // patched `evalTree`, AND parent's `node.op` CSE MUST be invalidated!
        const log = [];
        const treeMut = {
            tag: 1,
            op: 0,
            left: null,
            right: { tag: 0, val: 5 },
        };
        const leftTarget = { tag: 0, val: 3 };
        let fired = false;
        treeMut.left = new Proxy(leftTarget, {
            get(target, prop, recv) {
                if (!fired && prop === "tag") {
                    fired = true;
                    treeMut.op = 1; // mutate parent node's op (must invalidate CSE!)
                    treeMut.extraShapeProp = 123; // mutate parent node's shape!
                    evalTree = function(n) { log.push("patched:" + n.val); return n.val * 100; };
                }
                return Reflect.get(target, prop, recv);
            }
        });
        const midMutRes = savedEval(treeMut);
        evalTree = savedEval;

        // Adversarial #3: Monkey-patch `Math.imul` mid-recursion via getter on `node.right`
        const savedImul = Math.imul;
        const imulTree = {
            tag: 1,
            op: 2,
            left: { tag: 0, val: 6 },
            get right() {
                Math.imul = (a, b) => (a + b + 50) | 0;
                return { tag: 0, val: 7 };
            },
        };
        const imulMutRes = evalTree(imulTree);
        Math.imul = savedImul;

        [acc, postTrans, patchedTop, midMutRes, log.join(","), imulMutRes].join("|");
    "#;
    assert_tier2_and_apex_parity(
        code,
        "r3_self_entry_hoisted_binding_leaf_peel_and_mono_cse_narrowing",
    );

    // 3b. Stack overflow `RangeError` inside hoisted self-recursion (parity at depth 200 +
    // default depth 4096 proving `emit_hoisted_self_call`'s `max_direct_depth` guard prevents
    // OS stack overflow on 2 MiB test threads!).
    let ovf_code = r#"
        function evalOvf(node) {
            if (node.tag === 0) return node.val;
            const l = evalOvf(node.left);
            const r = evalOvf(node.right);
            return (l + r) | 0;
        }
        const ok = { tag: 1, left: { tag: 0, val: 2 }, right: { tag: 0, val: 3 } };
        let warm = 0;
        for (let i = 0; i < 60; i++) warm += evalOvf(ok);
        const cycle = { tag: 1, left: null, right: { tag: 0, val: 1 } };
        cycle.left = cycle;
        let caught = "none";
        try {
            evalOvf(cycle);
        } catch (e) {
            caught = e.name;
        }
        warm + "|" + caught;
    "#;
    {
        let mut vm_i = make_vm_interp();
        let mut vm_l = make_vm_loop_tier2();
        let mut vm_a = make_vm_apex();
        vm_i.effective_max_call_depth = 200;
        vm_l.effective_max_call_depth = 200;
        vm_a.effective_max_call_depth = 200;
        let r_i = eval_str(&mut vm_i, ovf_code);
        let r_l = eval_str(&mut vm_l, ovf_code);
        let r_a = eval_str(&mut vm_a, ovf_code);
        assert_eq!(r_l, r_i);
        assert_eq!(r_a, r_i);
        assert!(r_l.ends_with("|RangeError"), "expected RangeError, got {r_l}");

        let mut vm_l_def = make_vm_loop_tier2();
        let r_def = eval_str(&mut vm_l_def, ovf_code);
        assert!(
            r_def.ends_with("|RangeError"),
            "Tier-2 hoisted self-call default depth must catch RangeError without OS stack overflow, got {r_def}"
        );
    }

    // 3c. Sandbox fuel termination inside hoisted self-recursion!
    let mut vm = make_vm_loop_tier2();
    let mut cfg = SandboxConfig::unrestricted();
    cfg.max_fuel = Some(50_000);
    vm.configure_sandbox(cfg);
    let err = vm
        .eval(
            r#"
        function spin(node) {
            if (node.tag === 0) return node.val;
            const l = spin(node.left);
            const r = spin(node.right);
            return (l + r) | 0;
        }
        const leaf = { tag: 0, val: 1 };
        const small = { tag: 1, left: leaf, right: leaf };
        for (let i = 0; i < 40; i++) spin(small);
        let deep = leaf;
        for (let i = 0; i < 25; i++) deep = { tag: 1, left: deep, right: deep };
        spin(deep);
    "#,
        )
        .expect_err("deep hoisted self-recursion must terminate when sandbox fuel is exhausted");
    assert!(
        matches!(err.termination, Some(TerminationReason::FuelExhausted { .. })),
        "expected FuelExhausted, got: {:?}",
        err.termination
    );
}

// ============================================================================
// 4. MonoSetFast::PolyOwn (2..3-way Inline & Overflow Stores + Adversarial)
// ============================================================================

#[test]
fn r3_poly_own_set_prop_inline_overflow_and_adversarial_descriptors() {
    let code = r#"
        function updateInline(list) {
            for (let i = 0; i < list.length; i++) {
                const o = list[i];
                o.v = (o.v || 0) + i;
            }
        }
        function updateOverflow(list) {
            for (let i = 0; i < list.length; i++) {
                const o = list[i];
                o.tail = { n: i }; // tests GC write barrier + overflow write!
            }
        }

        const inl = [];
        const ovf = [];
        for (let i = 0; i < 90; i++) {
            const m = i % 3;
            if (m === 0) {
                inl.push({ v: 1 });
                ovf.push({ a: 1, b: 2, c: 3, d: 4, e: 5, tail: null });
            } else if (m === 1) {
                inl.push({ a: 1, v: 2 });
                ovf.push({ x: 1, a: 1, b: 2, c: 3, d: 4, tail: null });
            } else {
                inl.push({ a: 1, b: 2, v: 3 });
                ovf.push({ y: 1, x: 2, a: 1, b: 2, c: 3, d: 4, tail: null });
            }
        }

        for (let t = 0; t < 40; t++) {
            updateInline(inl);
            updateOverflow(ovf);
        }

        // Adversarial: 4th shape, read-only property, prototype setter, Proxy trap
        const ro = {};
        Object.defineProperty(ro, "v", { value: 55, writable: false });
        let setterHit = 0;
        const protoWithSet = {};
        Object.defineProperty(protoWithSet, "v", {
            get() { return setterHit; },
            set(val) { setterHit += val; },
        });
        const child = Object.create(protoWithSet);
        const shape4 = { p: 1, q: 2, r: 3, v: 10 };
        let proxyHit = 0;
        const prox = new Proxy({ v: 5 }, {
            set(t, k, val) { proxyHit += val; t[k] = val; return true; }
        });
        updateInline([ro, child, shape4, prox]);

        const inlSum = inl.reduce((a, o) => a + o.v, 0);
        const ovfSum = ovf.reduce((a, o) => a + o.tail.n, 0);
        [inlSum, ovfSum, ro.v, setterHit, shape4.v, proxyHit].join("|");
    "#;
    assert_tier2_and_apex_parity(
        code,
        "r3_poly_own_set_prop_inline_overflow_and_adversarial_descriptors",
    );
}

// ============================================================================
// 5. Zero-Vm::new() OnceLock Intrinsic Extractors Under Early Proto Mutation
// ============================================================================

#[test]
fn r3_oncelock_zero_vm_new_soundness_under_early_proto_mutation() {
    let code = r#"
        // Mutate built-in prototypes BEFORE any hot Tier-2 compilation occurs!
        const origMap = Array.prototype.map;
        Array.prototype.map = function(fn) { return ["patched-map", this.length]; };
        const origTest = RegExp.prototype.test;
        RegExp.prototype.test = function(s) { return s === "magic"; };
        const origSizeDesc = Object.getOwnPropertyDescriptor(Map.prototype, "size");
        Object.defineProperty(Map.prototype, "size", { get() { return 999; }, configurable: true });
        const origMin = Math.min;
        Math.min = function(a, b) { return a + b; };

        function hot() {
            const arr = [];
            const m = new Map([["a", 1]]);
            let hits = 0;
            let mapRes = "";
            let minSum = 0;
            for (let i = 0; i < 80; i++) {
                if (/abc/.test(i === 0 ? "magic" : "abc")) hits++;
                mapRes = arr.map(x => x).join(":");
                minSum += Math.min(i, 2) + m.size;
            }
            return hits + "|" + mapRes + "|" + minSum;
        }
        const resPatched = hot();

        // Restore and re-run on the same VM
        Array.prototype.map = origMap;
        RegExp.prototype.test = origTest;
        Object.defineProperty(Map.prototype, "size", origSizeDesc);
        Math.min = origMin;
        const resRestored = hot();

        resPatched + "::" + resRestored;
    "#;
    assert_tier2_and_apex_parity(
        code,
        "r3_oncelock_zero_vm_new_soundness_under_early_proto_mutation",
    );
}

// ============================================================================
// 6. RequestCheckpoint Isolation & callee_hints_cache Invalidation
// ============================================================================

#[test]
fn r3_request_checkpoint_isolation_and_callee_hints_invalidation() {
    let setup = r#"
        class ItemA {
            constructor(v) { this.a = 1; this.v = v; this.c = 2; this.d = 3; this.e = 4; this.ov = v * 2; }
            score() { return this.v + this.ov; }
        }
        class ItemB {
            constructor(v) { this.b = 1; this.a = 1; this.v = v; this.c = 2; this.d = 3; this.ov = v * 3; }
            score() { return this.v + this.ov; }
        }
        function walk(node) {
            if (node.tag === 0) return node.val;
            const l = walk(node.left);
            const r = walk(node.right);
            return (l + r) | 0;
        }
        function sumItems(items) {
            let s = 0;
            for (let i = 0; i < items.length; i++) {
                const it = items[i];
                s += it.v + it.ov + it.score();
            }
            return s;
        }
        const preItems = [];
        for (let i = 0; i < 60; i++) preItems.push(i % 2 === 0 ? new ItemA(i) : new ItemB(i));
        for (let t = 0; t < 40; t++) {
            sumItems(preItems);
            walk({ tag: 1, left: { tag: 0, val: t }, right: { tag: 0, val: 1 } });
        }
    "#;

    let req1_adversarial = r#"
        // Request 1 compiles request-local helpers (populating callee_hints_cache), mutates
        // prototypes, and monkey-patches `walk`!
        function reqHelper(x) { return x + 1.5; }
        function reqCaller(n) {
            let s = 0;
            for (let i = 0; i < n; i++) s += reqHelper(i);
            return s;
        }
        for (let t = 0; t < 50; t++) reqCaller(20);
        ItemA.prototype.score = () => -9999;
        walk = () => -7777;
        reqCaller(10) + "|" + sumItems(preItems) + "|" + walk({ tag: 1, left: { tag: 0, val: 3 }, right: { tag: 0, val: 4 } });
    "#;

    let req2_clean = r#"
        // Request 2 defines DIFFERENT request-local functions at the EXACT SAME chunk indices
        // as Request 1 (verifying `forget_chunks_from` clears `callee_hints_cache`!) and runs
        // pre-checkpoint `sumItems` + `walk` (verifying ICs & hoisted bindings are 100% isolated!).
        function reqHelper(x) { return (x * 3) | 0; }
        function reqCaller(n) {
            let s = 0;
            for (let i = 0; i < n; i++) s += reqHelper(i);
            return s;
        }
        let r = 0;
        for (let t = 0; t < 50; t++) r = reqCaller(20);
        r + "|" + sumItems(preItems) + "|" + walk({ tag: 1, left: { tag: 0, val: 3 }, right: { tag: 0, val: 4 } });
    "#;

    let mut vm_i = make_vm_interp();
    vm_i.eval(setup).expect("interp setup");
    let expected_req2 = eval_str(&mut vm_i, req2_clean);

    let mut vm_l = make_vm_loop_tier2();
    vm_l.eval(setup).expect("tier2 setup");
    let ckpt = vm_l.capture_request_checkpoint();

    let _ = eval_str(&mut vm_l, req1_adversarial);
    vm_l.restore_request_checkpoint(&ckpt);
    let actual_req2 = eval_str(&mut vm_l, req2_clean);

    assert_eq!(
        actual_req2, expected_req2,
        "RequestCheckpoint restore leaked stale Tier-2 IC or callee_hints_cache state!"
    );
}

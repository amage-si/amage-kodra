//! Avião Heavy Torture Suite — FRENTE 2: Compiler & Language Semantics Torture.
//!
//! 120 heavy, non-trivial tests covering:
//! - Section A (20): Lexical Scope, TDZ & Closures in Control Structures
//! - Section B (20): Destructuring, Spread, Rest & ES6 Parameter Scope Split
//! - Section C (20): Self-Assignment, Register Clobber & Evaluation Order
//! - Section D (20): Optional Chaining `?.`, Nullish Coalescing `??` & Logical Assignment (`&&=`, `||=`, `??=`)
//! - Section E (20): Classes, Inheritance, Derived Constructors, `super` & `#private`
//! - Section F (20): Control Flow, `try/catch/finally`, Operators & Edge Semantics
//!
//! Every single test executes hot (350–500 calls/iterations) across ALL 5 TIERS
//! (`Interpreter`, `Baseline`, `Loop`, `Turbo`, `Apex`) via a `Pinned` `JitBackend` harness,
//! asserting bit-exact parity across all 5 tiers (distinguishing `-0.0` vs `+0.0`, `NaN`,
//! strings, booleans, BigInt, Symbol, and thrown exception kind + message) AND asserting
//! the concrete expected ECMAScript result.

use kodra_apex::ApexBackend;
use kodra_vm::{
    GenJitFn, JitBackend, JitCmp2Fn, JitCompileOutcome, JitFn, JitFn1, JitOsrFn, Value, Vm,
};

const CANONICAL_NAN_BITS: u64 = 0x7ff8_0000_0000_0000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tier {
    Interpreter,
    /// Tier-1 Baseline only.
    Baseline,
    /// Tier-2 `loop_compiler` for every promoted chunk.
    Loop,
    /// Tier-3 `kodra-turbo` for every promoted chunk it accepts.
    Turbo,
    /// Shipping `ApexBackend` policy.
    Apex,
}

const TIERS: [Tier; 5] = [
    Tier::Interpreter,
    Tier::Baseline,
    Tier::Loop,
    Tier::Turbo,
    Tier::Apex,
];

/// [`ApexBackend`] with the optimizing compiler choice pinned per tier.
struct Pinned {
    inner: ApexBackend,
    tier: Tier,
    last_roots: Vec<Value>,
}

impl JitBackend for Pinned {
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
        self.last_roots.clear();
        match self.tier {
            Tier::Baseline => JitCompileOutcome::Ineligible("pinned to Tier-1"),
            Tier::Loop => self.inner.apex.compile_loop_chunk(vm, chunk_idx),
            _ => match self.inner.apex.compile_turbo_chunk_with_roots(vm, chunk_idx) {
                Some((func, roots)) => {
                    self.last_roots = roots;
                    JitCompileOutcome::Compiled {
                        func,
                        tier: kodra_diag::JitTier::BoxedOpt,
                    }
                }
                None => self.inner.compile_chunk_opt(vm, chunk_idx),
            },
        }
    }
    fn take_last_jit_roots(&mut self) -> Vec<Value> {
        if !self.last_roots.is_empty() {
            std::mem::take(&mut self.last_roots)
        } else {
            self.inner.take_last_jit_roots()
        }
    }
    fn take_last_fast_entries(&mut self) -> (Option<JitFn1>, Option<JitCmp2Fn>) {
        match self.tier {
            Tier::Loop => self.inner.apex.take_last_loop_fast_entries(),
            _ => self.inner.take_last_fast_entries(),
        }
    }
    fn take_last_compiled_osr(&mut self) -> Option<JitOsrFn> {
        match self.tier {
            Tier::Loop => self.inner.apex.take_last_loop_compiled_osr(),
            _ => self.inner.take_last_compiled_osr(),
        }
    }
    fn compile_chunk_osr(&mut self, vm: &Vm, chunk_idx: usize, pc: usize) -> Option<JitOsrFn> {
        match self.tier {
            Tier::Baseline => None,
            _ => self.inner.compile_chunk_osr(vm, chunk_idx, pc),
        }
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

fn make_vm(tier: Tier) -> Vm {
    let mut vm = Vm::new();
    match tier {
        Tier::Interpreter => vm.jit_enabled = false,
        Tier::Baseline | Tier::Loop | Tier::Turbo => vm.set_jit_backend(Box::new(Pinned {
            inner: ApexBackend::new(),
            tier,
            last_roots: Vec::new(),
        })),
        Tier::Apex => vm.set_jit_backend(Box::new(ApexBackend::new())),
    }
    vm
}

#[inline]
fn canonical_f64_bits(f: f64) -> u64 {
    if f.is_nan() {
        CANONICAL_NAN_BITS
    } else {
        f.to_bits()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum EvalOutcome {
    Undefined,
    Null,
    Bool(bool),
    /// Exact IEEE-754 64-bit pattern (`+0.0` = 0, `-0.0` = 0x8000_0000_0000_0000, `NaN` = CANONICAL_NAN_BITS).
    NumberBits(u64),
    Str(String),
    BigInt(String),
    Symbol(String),
    Object(String),
    Thrown {
        kind: String,
        thrown_str: String,
    },
}

fn eval_outcome(vm: &mut Vm, src: &str) -> EvalOutcome {
    match vm.eval(src) {
        Ok(v) => {
            if v.is_undefined() {
                EvalOutcome::Undefined
            } else if v.is_null() {
                EvalOutcome::Null
            } else if let Some(b) = v.as_bool() {
                EvalOutcome::Bool(b)
            } else if let Some(f) = v.as_number() {
                EvalOutcome::NumberBits(canonical_f64_bits(f))
            } else if let Some(sid) = v.as_str_id() {
                EvalOutcome::Str(vm.heap.str_ref(sid).to_owned())
            } else if v.is_bigint() {
                EvalOutcome::BigInt(vm.val_to_rust_string(v))
            } else if v.is_sym() {
                EvalOutcome::Symbol(vm.val_to_rust_string(v))
            } else {
                EvalOutcome::Object(vm.val_to_rust_string(v))
            }
        }
        Err(err) => EvalOutcome::Thrown {
            kind: err.kind,
            thrown_str: vm.val_to_rust_string(err.thrown),
        },
    }
}

fn run_all_tiers(src: &str) -> EvalOutcome {
    let ref_out = eval_outcome(&mut make_vm(Tier::Interpreter), src);
    for &tier in &TIERS[1..] {
        let got = eval_outcome(&mut make_vm(tier), src);
        assert_eq!(
            got, ref_out,
            "Tier {tier:?} diverged from Interpreter!\n  tier_got: {got:?}\n  interp:   {ref_out:?}\n--- JS ---\n{src}"
        );
    }
    ref_out
}

fn assert_tiers_str(src: &str, expected: &str) {
    let out = run_all_tiers(src);
    assert_eq!(
        out,
        EvalOutcome::Str(expected.to_owned()),
        "Expected Str({expected:?}), got {out:?}\n--- JS ---\n{src}"
    );
}

fn assert_tiers_num(src: &str, expected: f64) {
    let out = run_all_tiers(src);
    let want_bits = canonical_f64_bits(expected);
    assert_eq!(
        out,
        EvalOutcome::NumberBits(want_bits),
        "Expected NumberBits({expected:?} / 0x{want_bits:016x}), got {out:?}\n--- JS ---\n{src}"
    );
}

fn assert_tiers_bool(src: &str, expected: bool) {
    let out = run_all_tiers(src);
    assert_eq!(
        out,
        EvalOutcome::Bool(expected),
        "Expected Bool({expected}), got {out:?}\n--- JS ---\n{src}"
    );
}

fn assert_tiers_throws(src: &str, expected_kind: &str) {
    let out = run_all_tiers(src);
    match &out {
        EvalOutcome::Thrown { kind, .. } if kind == expected_kind => {}
        _ => panic!(
            "Expected Thrown(kind={expected_kind:?}), got {out:?}\n--- JS ---\n{src}"
        ),
    }
}

// ============================================================================
// SECTION A (20 tests): Lexical Scope, TDZ & Closures in Control Structures
// ============================================================================

#[test]
fn sec_a_01_five_level_let_const_shadowing_closures() {
    assert_tiers_num(
        r##"
        function fiveLevel(base) {
            let x = base;
            const c = base + 1;
            const f1 = () => x + c;
            let f2, f3, f4, f5;
            {
                let x = base * 2;
                const c = base + 2;
                f2 = () => x + c;
                {
                    let x = base * 3;
                    const c = base + 3;
                    f3 = () => x + c;
                    {
                        let x = base * 4;
                        const c = base + 4;
                        f4 = () => x + c;
                        {
                            let x = base * 5;
                            const c = base + 5;
                            f5 = () => x + c;
                            x += 50;
                        }
                        x += 40;
                    }
                    x += 30;
                }
                x += 20;
            }
            x += 10;
            return f1() + f2() + f3() + f4() + f5();
        }
        let total = 0;
        for (let i = 0; i < 400; i++) {
            const r = fiveLevel(i);
            const want = 20 * i + 165;
            if (r !== want) throw new Error("iter " + i + ": " + r + " != " + want);
            total += r;
        }
        total;
        "##,
        1_662_000.0,
    );
}

#[test]
fn sec_a_02_block_tdz_typeof_vs_undeclared() {
    assert_tiers_str(
        r##"
        function checkTdz(i) {
            const u = typeof __aviao_totally_undeclared_ident__;
            if (u !== "undefined") throw new Error("undeclared typeof: " + u);
            let hit1 = "none";
            {
                try {
                    void typeof x;
                } catch (e) {
                    hit1 = e.name;
                }
                let x = i + 1;
                if (typeof x !== "number" || x !== i + 1) throw new Error("after let x");
            }
            let hit2 = "none";
            {
                const reader = () => y;
                try {
                    reader();
                } catch (e) {
                    hit2 = e.name;
                }
                const y = i * 2 + 3;
                if (reader() !== i * 2 + 3) throw new Error("after const y");
            }
            return u + ":" + hit1 + ":" + hit2;
        }
        let last = "";
        for (let i = 0; i < 400; i++) {
            last = checkTdz(i);
            if (last !== "undefined:ReferenceError:ReferenceError") {
                throw new Error("iter " + i + ": " + last);
            }
        }
        last + ":400";
        "##,
        "undefined:ReferenceError:ReferenceError:400",
    );
}

#[test]
fn sec_a_03_default_param_tdz_forward_and_self_ref() {
    assert_tiers_str(
        r##"
        function fwd(a = b, b = 1) { return a + b; }
        function ok(a = 1, b = a + 2, c = a * 10 + b) { return c; }
        function selfRef(x = x) { return x; }

        let total = 0;
        let refErrs = 0;
        for (let i = 0; i < 400; i++) {
            try { fwd(); } catch (e) { if (e.name === "ReferenceError") refErrs++; }
            try { selfRef(); } catch (e) { if (e.name === "ReferenceError") refErrs++; }
            const r1 = fwd(i);
            const r2 = fwd(i, 5);
            const r3 = ok();
            const r4 = ok(i);
            const r5 = selfRef(i);
            if (r1 !== i + 1 || r2 !== i + 5 || r3 !== 13 || r4 !== 11 * i + 2 || r5 !== i) {
                throw new Error("mismatch at " + i);
            }
            total += r1 + r2 + r3 + r4 + r5;
        }
        total + ":" + refErrs;
        "##,
        "1125600:800",
    );
}

#[test]
fn sec_a_04_for_let_init_tdz_and_outer_shadow() {
    assert_tiers_str(
        r##"
        let x = 777;
        function testForTdz(i) {
            let hits = 0;
            try {
                for (let x = (() => x)(); false; ) {}
            } catch (e) {
                if (e.name === "ReferenceError") hits++;
            }
            try {
                for (let a = b, b = 1; false; ) {}
            } catch (e) {
                if (e.name === "ReferenceError") hits++;
            }
            let sum = 0;
            for (let a = i, b = a + 3; a < i + 4; a++, b += 2) {
                sum += a + b;
            }
            if (x !== 777) throw new Error("outer x clobbered");
            return [hits, sum];
        }
        let totalHits = 0;
        let totalSum = 0;
        for (let i = 0; i < 400; i++) {
            const [h, s] = testForTdz(i);
            if (h !== 2 || s !== 8 * i + 30) throw new Error("iter " + i);
            totalHits += h;
            totalSum += s;
        }
        totalSum + ":" + totalHits;
        "##,
        "650400:800",
    );
}

#[test]
fn sec_a_05_switch_shared_lexical_scope_tdz_and_fallthrough() {
    assert_tiers_str(
        r##"
        function sw(mode, val) {
            const fns = [];
            let tdz = "none";
            switch (mode) {
                case 0:
                    let shared = val * 2;
                    fns.push(() => shared + 1);
                case 1:
                    if (mode === 1) {
                        try {
                            void typeof shared;
                        } catch (e) {
                            tdz = e.name;
                        }
                    } else {
                        shared += 10;
                        fns.push(() => shared + 2);
                    }
                    break;
                case 2:
                    let other = val + 5;
                    try {
                        void shared;
                    } catch (e) {
                        tdz = e.name;
                    }
                    fns.push(() => other);
                    break;
            }
            return tdz + ":" + fns.map((f) => f()).join(",");
        }
        for (let i = 0; i < 400; i++) {
            const m = i % 3;
            const got = sw(m, i);
            let want;
            if (m === 0) want = "none:" + (2 * i + 11) + "," + (2 * i + 12);
            else if (m === 1) want = "ReferenceError:";
            else want = "ReferenceError:" + (i + 5);
            if (got !== want) throw new Error("iter " + i + ": " + got + " != " + want);
        }
        "ok:400";
        "##,
        "ok:400",
    );
}

#[test]
fn sec_a_06_catch_shadows_var_and_let_with_closure_mutation() {
    assert_tiers_str(
        r##"
        function testCatch(i) {
            var e = "outerVar:" + i;
            let outerLet = "outerLet:" + i;
            let capBefore, capAfter;
            try {
                throw "err:" + i;
            } catch (e) {
                capBefore = () => e;
                e = e + ":mut";
                capAfter = () => e;
            }
            if (capBefore() !== "err:" + i + ":mut") throw new Error("capBefore");
            if (capAfter() !== "err:" + i + ":mut") throw new Error("capAfter");
            if (e !== "outerVar:" + i) throw new Error("outerVar mutated");
            {
                let e = "blkLet:" + i;
                let innerCap;
                try {
                    throw i * 3;
                } catch (e) {
                    innerCap = () => e;
                    e += 7;
                }
                if (innerCap() !== i * 3 + 7) throw new Error("innerCap");
                if (e !== "blkLet:" + i) throw new Error("blkLet mutated");
            }
            return e + "|" + outerLet + "|" + capBefore();
        }
        for (let i = 0; i < 400; i++) {
            const got = testCatch(i);
            const want = "outerVar:" + i + "|outerLet:" + i + "|err:" + i + ":mut";
            if (got !== want) throw new Error("iter " + i + ": " + got);
        }
        "ok:400";
        "##,
        "ok:400",
    );
}

#[test]
fn sec_a_07_catch_destructured_param_and_annex_b_var_inside_catch() {
    assert_tiers_str(
        r##"
        function testDestrCatch(i) {
            let cap;
            try {
                throw { code: i, msg: "m" + i };
            } catch ({ code, msg }) {
                cap = () => code + ":" + msg;
                code += 100;
            }
            return cap();
        }
        function testAnnexCatch(i) {
            var e = "outer:" + i;
            let cap;
            try {
                throw "thrown:" + i;
            } catch (e) {
                cap = () => e;
                var e = "rebound:" + i;
            }
            return e + "|" + cap();
        }
        for (let i = 0; i < 400; i++) {
            const d = testDestrCatch(i);
            if (d !== (i + 100) + ":m" + i) throw new Error("destr " + i + ": " + d);
            const a = testAnnexCatch(i);
            if (a !== "outer:" + i + "|rebound:" + i) throw new Error("annex " + i + ": " + a);
        }
        "ok:400";
        "##,
        "ok:400",
    );
}

#[test]
fn sec_a_08_unwind_multi_block_closures_via_break_label() {
    assert_tiers_num(
        r##"
        function runBreakUnwind(n) {
            const fns = [];
            for (let i = 0; i < n; i++) {
                outer: {
                    let a = i;
                    fns.push(() => a);
                    {
                        let b = i * 2;
                        fns.push(() => a + b);
                        {
                            let c = i * 3;
                            fns.push(() => a + b + c);
                            {
                                let d = i * 4;
                                fns.push(() => a + b + c + d);
                                if (i % 2 === 0) break outer;
                                d += 1;
                            }
                            c += 1;
                        }
                        b += 1;
                    }
                    a += 1;
                }
            }
            let total = 0;
            for (let i = 0; i < n; i++) {
                const k = i * 4;
                const v0 = fns[k]();
                const v1 = fns[k + 1]();
                const v2 = fns[k + 2]();
                const v3 = fns[k + 3]();
                if (i % 2 === 0) {
                    if (v0 !== i || v1 !== 3 * i || v2 !== 6 * i || v3 !== 10 * i) {
                        throw new Error("even iter " + i + ": " + [v0, v1, v2, v3]);
                    }
                } else {
                    if (v0 !== i + 1 || v1 !== 3 * i + 2 || v2 !== 6 * i + 3 || v3 !== 10 * i + 4) {
                        throw new Error("odd iter " + i + ": " + [v0, v1, v2, v3]);
                    }
                }
                total += v0 + v1 + v2 + v3;
            }
            return total;
        }
        runBreakUnwind(400);
        "##,
        1_598_000.0,
    );
}

#[test]
fn sec_a_09_unwind_multi_block_closures_via_continue_label() {
    assert_tiers_str(
        r##"
        function runContinueUnwind(n) {
            const fns = [];
            outer: for (let i = 0; i < n; i++) {
                for (let j = 0; j < 2; j++) {
                    let a = i * 10;
                    {
                        let b = a + j;
                        {
                            let c = b + 5;
                            fns.push(() => a + b + c);
                            if (j === 0 && i % 3 === 0) continue outer;
                            c += 100;
                        }
                        b += 10;
                    }
                    a += 1;
                }
            }
            let idx = 0;
            for (let i = 0; i < n; i++) {
                if (i % 3 === 0) {
                    const got = fns[idx++]();
                    const want = 30 * i + 5;
                    if (got !== want) throw new Error("m3 iter " + i + ": " + got + " != " + want);
                } else {
                    const g0 = fns[idx++]();
                    const g1 = fns[idx++]();
                    if (g0 !== 30 * i + 116 || g1 !== 30 * i + 118) {
                        throw new Error("nm3 iter " + i + ": " + g0 + "," + g1);
                    }
                }
            }
            return "ok:" + idx;
        }
        runContinueUnwind(390);
        "##,
        "ok:650",
    );
}

#[test]
fn sec_a_10_unwind_multi_block_closures_via_return_and_throw() {
    assert_tiers_str(
        r##"
        function stepUnwind(i, out) {
            let a = i + 1;
            out.push(() => a);
            {
                let b = i + 2;
                out.push(() => a + b);
                {
                    let c = i + 3;
                    out.push(() => a + b + c);
                    {
                        let d = i + 4;
                        out.push(() => a + b + c + d);
                        if (i % 2 === 0) {
                            return a + b + c + d;
                        }
                        throw a + b + c + d;
                    }
                }
            }
        }
        const fns = [];
        let retSum = 0;
        let throwSum = 0;
        for (let i = 0; i < 400; i++) {
            try {
                retSum += stepUnwind(i, fns);
            } catch (v) {
                throwSum += v;
            }
        }
        for (let i = 0; i < 400; i++) {
            const k = i * 4;
            if (
                fns[k]() !== i + 1 ||
                fns[k + 1]() !== 2 * i + 3 ||
                fns[k + 2]() !== 3 * i + 6 ||
                fns[k + 3]() !== 4 * i + 10
            ) {
                throw new Error("corrupt closure at " + i);
            }
        }
        retSum + ":" + throwSum + ":" + fns.length;
        "##,
        "161200:162000:1600",
    );
}

#[test]
fn sec_a_11_for_let_per_iteration_binding_init_test_update_body() {
    assert_tiers_str(
        r##"
        function runForLet(offset) {
            let initFn;
            const testFns = [];
            const updFns = [];
            const bodyFns = [];
            for (
                let i = offset, _ = (initFn = () => i);
                (testFns.push(() => i), i < offset + 5);
                (updFns.push(() => i), i++)
            ) {
                bodyFns.push(() => i);
                if (i === offset + 2) {
                    i += 1;
                    continue;
                }
            }
            return [
                initFn(),
                testFns.map((f) => f()).join(","),
                updFns.map((f) => f()).join(","),
                bodyFns.map((f) => f()).join(","),
            ].join("|");
        }
        for (let o = 0; o < 350; o++) {
            const got = runForLet(o);
            const want =
                o +
                "|" +
                [o, o + 1, o + 3, o + 4, o + 5].join(",") +
                "|" +
                [o + 1, o + 3, o + 4, o + 5].join(",") +
                "|" +
                [o, o + 1, o + 3, o + 4].join(",");
            if (got !== want) throw new Error("offset " + o + ": " + got + " != " + want);
        }
        "ok:350";
        "##,
        "ok:350",
    );
}

#[test]
fn sec_a_12_for_let_multi_declarator_mutations_and_continue() {
    assert_tiers_str(
        r##"
        function multiForLet(base) {
            const fns = [];
            for (let i = 0, j = base; i < 6; i++, j -= 3) {
                fns.push(() => i * 100 + j);
                if (i === 2) {
                    j += 10;
                    continue;
                }
            }
            return fns.map((f) => f()).join(",");
        }
        for (let b = 0; b < 400; b++) {
            const got = multiForLet(b);
            const want = [
                b,
                100 + b - 3,
                200 + b + 4,
                300 + b + 1,
                400 + b - 2,
                500 + b - 5,
            ].join(",");
            if (got !== want) throw new Error("base " + b + ": " + got + " != " + want);
        }
        "ok:400";
        "##,
        "ok:400",
    );
}

#[test]
fn sec_a_13_for_of_let_const_break_continue_labeled_closures() {
    assert_tiers_str(
        r##"
        function runForOf(base) {
            const fns1 = [];
            const arr = [base + 1, base + 2, base + 3, base + 4, base + 5];
            for (let x of arr) {
                if (x === base + 5) break;
                fns1.push(() => x);
                if ((x - base) % 2 === 0) {
                    x *= 10;
                    if (x === (base + 2) * 10) continue;
                }
            }
            const fns2 = [];
            outer: for (const a of [base + 10, base + 20]) {
                for (const b of [1, 2, 3]) {
                    fns2.push(() => a + b);
                    if (b === 2) continue outer;
                }
            }
            return fns1.map((f) => f()).join(",") + "|" + fns2.map((f) => f()).join(",");
        }
        for (let i = 0; i < 400; i++) {
            const got = runForOf(i);
            const want =
                [i + 1, (i + 2) * 10, i + 3, (i + 4) * 10].join(",") +
                "|" +
                [i + 11, i + 12, i + 21, i + 22].join(",");
            if (got !== want) throw new Error("iter " + i + ": " + got + " != " + want);
        }
        "ok:400";
        "##,
        "ok:400",
    );
}

#[test]
fn sec_a_14_for_of_destructuring_closures_and_custom_iterable() {
    assert_tiers_str(
        r##"
        function runForOfDestr(n) {
            const fns = [];
            for (const [k, v] of [["a", n], ["b", n + 1], ["c", n + 2]]) {
                fns.push(() => k + "=" + v);
            }
            let closed = false;
            const custom = {
                [Symbol.iterator]() {
                    let idx = 0;
                    const items = [
                        { k: "x", v: n },
                        { k: "y", v: undefined },
                        { k: "z", v: n + 9 },
                    ];
                    return {
                        next() {
                            if (idx >= items.length) return { done: true, value: undefined };
                            return { done: false, value: items[idx++] };
                        },
                        return() {
                            closed = true;
                            return { done: true, value: undefined };
                        },
                    };
                },
            };
            const fns2 = [];
            for (let { k, v = 99 } of custom) {
                fns2.push(() => k + ":" + v);
                v += 1;
                if (k === "y") break;
            }
            return (
                fns.map((f) => f()).join(",") +
                "|" +
                fns2.map((f) => f()).join(",") +
                "|" +
                closed
            );
        }
        for (let i = 0; i < 400; i++) {
            const got = runForOfDestr(i);
            const want =
                "a=" + i + ",b=" + (i + 1) + ",c=" + (i + 2) + "|x:" + (i + 1) + ",y:100|true";
            if (got !== want) throw new Error("iter " + i + ": " + got + " != " + want);
        }
        "ok:400";
        "##,
        "ok:400",
    );
}

#[test]
fn sec_a_15_for_in_let_const_proto_delete_and_closures() {
    assert_tiers_str(
        r##"
        function runForIn(i) {
            const proto = { p1: i, p2: i + 1 };
            const obj = Object.create(proto);
            obj.a = 1;
            obj.b = 2;
            obj.c = 3;
            const fns1 = [];
            for (let k in obj) {
                fns1.push(() => k);
                if (k === "a") {
                    delete obj.b;
                    k = k + "!";
                    continue;
                }
                if (k === "p1") break;
                k = k + "!";
            }
            const fns2 = [];
            const plain = { x: 1, y: 2, z: 3 };
            for (const ck in plain) {
                if (ck === "y") continue;
                fns2.push(() => ck);
            }
            return fns1.map((f) => f()).join(",") + "|" + fns2.map((f) => f()).join(",");
        }
        for (let i = 0; i < 400; i++) {
            const got = runForIn(i);
            if (got !== "a!,c!,p1|x,z") throw new Error("iter " + i + ": " + got);
        }
        "ok:400";
        "##,
        "ok:400",
    );
}

#[test]
fn sec_a_16_while_do_while_block_closures_continue_break() {
    assert_tiers_str(
        r##"
        function runWhileDo(base) {
            const fnsW = [];
            let i = 0;
            while (i < 6) {
                let captured = base + i * 3;
                i++;
                if (i === 3) {
                    captured += 50;
                    fnsW.push(() => captured);
                    continue;
                }
                if (i === 5) {
                    fnsW.push(() => captured);
                    break;
                }
                fnsW.push(() => captured);
            }
            const fnsD = [];
            let j = 0;
            do {
                let d = base * 2 + j;
                j++;
                fnsD.push(() => d);
                if (j === 2) {
                    d += 100;
                    continue;
                }
                if (j === 4) break;
            } while (j < 10);
            return fnsW.map((f) => f()).join(",") + "|" + fnsD.map((f) => f()).join(",");
        }
        for (let b = 0; b < 400; b++) {
            const got = runWhileDo(b);
            const want =
                [b, b + 3, b + 56, b + 9, b + 12].join(",") +
                "|" +
                [2 * b, 2 * b + 101, 2 * b + 2, 2 * b + 3].join(",");
            if (got !== want) throw new Error("base " + b + ": " + got + " != " + want);
        }
        "ok:400";
        "##,
        "ok:400",
    );
}

#[test]
fn sec_a_17_var_hoisting_vs_let_block_in_if_for_try_switch() {
    assert_tiers_str(
        r##"
        function checkHoistVsBlock(i) {
            const pre = [typeof vIf, typeof vFor, typeof vTry, typeof vSw].join(",");
            let outer = "outer:" + i;
            if (i % 2 === 0) {
                var vIf = 10 + i;
                let outer = "if:" + i;
                if (outer !== "if:" + i) throw new Error("if let");
            }
            for (var vFor = 0; vFor < 3; vFor++) {
                let outer = "for:" + vFor;
                if (outer !== "for:" + vFor) throw new Error("for let");
            }
            try {
                var vTry = 20 + i;
                let outer = "try:" + i;
                if (outer !== "try:" + i) throw new Error("try let");
            } catch (_) {}
            switch (1) {
                case 1:
                    var vSw = 30 + i;
                    let outer = "sw:" + i;
                    if (outer !== "sw:" + i) throw new Error("sw let");
                    break;
            }
            return [pre, String(vIf), vFor, vTry, vSw, outer].join("|");
        }
        for (let i = 0; i < 400; i++) {
            const got = checkHoistVsBlock(i);
            const wantVIf = i % 2 === 0 ? String(10 + i) : "undefined";
            const want =
                "undefined,undefined,undefined,undefined|" +
                wantVIf +
                "|3|" +
                (20 + i) +
                "|" +
                (30 + i) +
                "|outer:" +
                i;
            if (got !== want) throw new Error("iter " + i + ": " + got + " != " + want);
        }
        "ok:400";
        "##,
        "ok:400",
    );
}

#[test]
fn sec_a_18_annex_b_sloppy_fn_decl_in_block_vs_strict() {
    assert_tiers_str(
        r##"
        function sloppyBlockFn(flag, n) {
            const before = typeof f;
            if (flag) {
                function f() { return 42 + n; }
            }
            const after = typeof f === "function" ? f() : String(f);
            return before + ":" + after;
        }
        function strictBlockFn(flag, n) {
            "use strict";
            let outer = () => 1 + n;
            let inside = -1;
            if (flag) {
                function outer() { return 99 + n; }
                inside = outer();
            }
            return inside + ":" + outer();
        }
        for (let i = 0; i < 400; i++) {
            const flag = i % 2 === 0;
            const s1 = sloppyBlockFn(flag, i);
            const w1 = flag ? "undefined:" + (42 + i) : "undefined:undefined";
            if (s1 !== w1) throw new Error("sloppy " + i + ": " + s1 + " != " + w1);
            const s2 = strictBlockFn(flag, i);
            const w2 = flag ? (99 + i) + ":" + (1 + i) : "-1:" + (1 + i);
            if (s2 !== w2) throw new Error("strict " + i + ": " + s2 + " != " + w2);
        }
        "ok:400";
        "##,
        "ok:400",
    );
}

#[test]
fn sec_a_19_nested_closures_over_loop_and_catch_upvalues_mixed() {
    assert_tiers_str(
        r##"
        function runMixed(base) {
            const fns = [];
            for (let i = 0; i < 6; i++) {
                try {
                    let t = (base + i) * 10;
                    fns.push(() => i + t);
                    if (i % 2 === 1) throw (base + i) * 100;
                } catch (e) {
                    let c = e + 1;
                    fns.push(() => i + e + c);
                    e += 2;
                } finally {
                    let fin = (base + i) * 1000;
                    fns.push(() => i + fin);
                }
            }
            return fns.map((f) => f()).join(",");
        }
        for (let b = 0; b < 350; b++) {
            const got = runMixed(b);
            const wantArr = [];
            for (let i = 0; i < 6; i++) {
                wantArr.push(i + (b + i) * 10);
                if (i % 2 === 1) {
                    const e0 = (b + i) * 100;
                    wantArr.push(i + (e0 + 2) + (e0 + 1));
                }
                wantArr.push(i + (b + i) * 1000);
            }
            const want = wantArr.join(",");
            if (got !== want) throw new Error("base " + b + ": " + got + " != " + want);
        }
        "ok:350";
        "##,
        "ok:350",
    );
}

#[test]
fn sec_a_20_let_const_reassignment_const_typeerror_and_upvalue_const() {
    assert_tiers_str(
        r##"
        function tortureConst(i) {
            const c = i + 5;
            const tryUpval = () => { c = 999; };
            let errs = 0;
            try { c = 0; } catch (e) { if (e.name === "TypeError") errs++; }
            try { c += 1; } catch (e) { if (e.name === "TypeError") errs++; }
            try { c++; } catch (e) { if (e.name === "TypeError") errs++; }
            try { tryUpval(); } catch (e) { if (e.name === "TypeError") errs++; }
            if (c !== i + 5) throw new Error("const mutated at " + i);
            return errs;
        }
        let total = 0;
        for (let i = 0; i < 400; i++) {
            total += tortureConst(i);
        }
        "ok:400:" + total;
        "##,
        "ok:400:1600",
    );
}

// ============================================================================
// SECTION B (20 tests): Destructuring, Spread, Rest & ES6 Parameter Scope Split
// ============================================================================

#[test]
fn sec_b_01_deep_array_destructuring_3_levels_holes_and_rest() {
    assert_tiers_str(
        r##"
        function unpack(arr) {
            const [a, , , [b, [c, , ...innerRest], d], ...outerRest] = arr;
            return (
                a +
                ":" +
                b +
                ":" +
                c +
                ":" +
                innerRest.join(",") +
                ":" +
                d +
                ":" +
                outerRest.join(",")
            );
        }
        for (let i = 0; i < 400; i++) {
            const src = [
                i,
                999,
                888,
                [i + 1, [i + 2, 777, i + 3, i + 4], i + 5],
                i + 6,
                i + 7,
            ];
            const got = unpack(src);
            const want =
                i +
                ":" +
                (i + 1) +
                ":" +
                (i + 2) +
                ":" +
                (i + 3) +
                "," +
                (i + 4) +
                ":" +
                (i + 5) +
                ":" +
                (i + 6) +
                "," +
                (i + 7);
            if (got !== want) throw new Error("iter " + i + ": " + got + " != " + want);
        }
        "ok:400";
        "##,
        "ok:400",
    );
}

#[test]
fn sec_b_02_array_destructuring_defaults_side_effects_undef_vs_null() {
    assert_tiers_str(
        r##"
        function runDefaults(i) {
            let calls = 0;
            const def = (tag) => {
                calls++;
                return tag + i;
            };
            const src = [undefined, null, false, 0, -0, "", NaN, ,];
            const [
                a = def("A"),
                b = def("B"),
                c = def("C"),
                d = def("D"),
                e = def("E"),
                f = def("F"),
                g = def("G"),
                h = def("H"),
                k = def("K"),
            ] = src;
            if (calls !== 3) throw new Error("calls=" + calls);
            if (a !== "A" + i || h !== "H" + i || k !== "K" + i) throw new Error("undef defaults");
            if (b !== null || c !== false || d !== 0 || f !== "") throw new Error("non-undef");
            if (!Object.is(e, -0)) throw new Error("lost -0");
            if (!Number.isNaN(g)) throw new Error("lost NaN");
            return calls;
        }
        let sum = 0;
        for (let i = 0; i < 400; i++) sum += runDefaults(i);
        "ok:" + sum;
        "##,
        "ok:1200",
    );
}

#[test]
fn sec_b_03_array_destructuring_custom_iterable_and_iterator_close() {
    assert_tiers_str(
        r##"
        function makeIter(base) {
            const state = { nexts: 0, returns: 0 };
            const iterable = {
                [Symbol.iterator]() {
                    let k = 0;
                    return {
                        next() {
                            state.nexts++;
                            if (k >= 4) return { done: true, value: undefined };
                            return { done: false, value: base + k++ };
                        },
                        return() {
                            state.returns++;
                            return { done: true, value: undefined };
                        },
                    };
                },
            };
            return { iterable, state };
        }
        function testBoth(i) {
            const r1 = makeIter(i);
            const [a, b] = r1.iterable;
            const r2 = makeIter(i * 10);
            const [c, ...rest] = r2.iterable;
            if (a !== i || b !== i + 1 || r1.state.nexts !== 2 || r1.state.returns !== 1) {
                throw new Error("early close failed at " + i);
            }
            if (
                c !== i * 10 ||
                rest.length !== 3 ||
                r2.state.nexts !== 5 ||
                r2.state.returns !== 0
            ) {
                throw new Error("exhausted close failed at " + i);
            }
            return a + b + c + rest[2];
        }
        let total = 0;
        for (let i = 0; i < 400; i++) total += testBoth(i);
        "ok:" + total;
        "##,
        "ok:1757200",
    );
}

#[test]
fn sec_b_04_deep_object_destructuring_rename_and_default_obj() {
    assert_tiers_str(
        r##"
        function extract(src) {
            const {
                a: x = 1,
                b: {
                    c: y = 2,
                    d: { e: z = 3 } = {},
                } = {},
            } = src ?? {};
            return x * 100 + y * 10 + z;
        }
        for (let i = 0; i < 400; i++) {
            const m = i % 4;
            let got, want;
            if (m === 0) {
                got = extract({ a: 4, b: { c: 5, d: { e: 6 } } });
                want = 456;
            } else if (m === 1) {
                got = extract({ a: 4, b: { c: 5 } });
                want = 453;
            } else if (m === 2) {
                got = extract({ a: 4 });
                want = 423;
            } else {
                got = extract(undefined);
                want = 123;
            }
            if (got !== want) throw new Error("iter " + i + ": " + got + " != " + want);
        }
        "ok:400";
        "##,
        "ok:400",
    );
}

#[test]
fn sec_b_05_object_destructuring_computed_key_and_default_order() {
    assert_tiers_str(
        r##"
        function runOrder(i) {
            const log = [];
            const kf = (n, name) => {
                log.push("k" + n);
                return name;
            };
            const df = (n) => {
                log.push("d" + n);
                return n * 100 + i;
            };
            const src = { p: 10 + i, q: undefined, r: null };
            const {
                [kf(1, "p")]: a = df(1),
                [kf(2, "q")]: b = df(2),
                [kf(3, "r")]: c = df(3),
            } = src;
            if (a !== 10 + i || b !== 200 + i || c !== null) throw new Error("vals at " + i);
            return log.join(",");
        }
        for (let i = 0; i < 400; i++) {
            const got = runOrder(i);
            if (got !== "k1,k2,d2,k3") throw new Error("iter " + i + ": " + got);
        }
        "ok:400";
        "##,
        "ok:400",
    );
}

#[test]
fn sec_b_06_object_destructuring_rest_own_enumerable_and_order() {
    assert_tiers_str(
        r##"
        const SYM = Symbol("keep");
        function runObjRest(i) {
            const log = [];
            const proto = { inherited: 999 };
            const obj = Object.create(proto);
            obj.a = i;
            obj.dyn = i + 1;
            obj.k1 = i + 2;
            obj.k2 = i + 3;
            Object.defineProperty(obj, "hidden", { value: 77, enumerable: false });
            obj[SYM] = i + 4;
            const pick = () => {
                log.push("pick");
                return "dyn";
            };
            const { a, [pick()]: b, ...rest } = obj;
            if (a !== i || b !== i + 1) throw new Error("extracted");
            if (log.join(",") !== "pick") throw new Error("pick order");
            const keys = Object.keys(rest).join(",");
            if (keys !== "k1,k2") throw new Error("rest keys: " + keys);
            if ("a" in rest || "dyn" in rest || "inherited" in rest || "hidden" in rest) {
                throw new Error("unexpected key in rest");
            }
            if (rest[SYM] !== i + 4) throw new Error("missing symbol in rest");
            return rest.k1 + rest.k2 + rest[SYM];
        }
        let sum = 0;
        for (let i = 0; i < 400; i++) sum += runObjRest(i);
        "ok:" + sum;
        "##,
        "ok:243000",
    );
}

#[test]
fn sec_b_07_assignment_destructuring_swap_and_4_cycle() {
    assert_tiers_num(
        r##"
        function runCycles(n) {
            let a = -0, b = 1, c = 2, d = 3;
            let x = 10, y = -0;
            for (let i = 0; i < n; i++) {
                [a, b, c, d] = [b, c, d, a];
                [x, y] = [y, x];
            }
            if (a !== 1 || b !== 2 || c !== 3) throw new Error("4-cycle mismatch");
            if (!Object.is(d, -0)) throw new Error("d lost -0");
            if (!Object.is(x, -0) || y !== 10) throw new Error("swap mismatch");
            return d;
        }
        runCycles(401);
        "##,
        -0.0,
    );
}

#[test]
fn sec_b_08_assignment_destructuring_member_and_computed_targets() {
    assert_tiers_str(
        r##"
        function assignTargets(i) {
            const o = {};
            const arr = [];
            let idx = 0;
            ({ a: o.x, b: arr[idx++] } = { a: i, b: i * 2 });
            [o.y, arr[idx++], ...o.tail] = [i * 3, i * 4, i * 5, i * 6];
            if (idx !== 2) throw new Error("idx=" + idx);
            if (o.x !== i || o.y !== i * 3 || arr[0] !== i * 2 || arr[1] !== i * 4) {
                throw new Error("targets mismatch at " + i);
            }
            if (o.tail.length !== 2 || o.tail[0] !== i * 5 || o.tail[1] !== i * 6) {
                throw new Error("tail mismatch at " + i);
            }
            return o.x + o.y + arr[0] + arr[1] + o.tail[0] + o.tail[1];
        }
        let sum = 0;
        for (let i = 0; i < 400; i++) sum += assignTargets(i);
        "ok:" + sum;
        "##,
        "ok:1675800",
    );
}

#[test]
fn sec_b_09_assignment_destructuring_self_reading_default() {
    assert_tiers_str(
        r##"
        function selfDefault(i) {
            let x = i + 10;
            [x = x + 5] = [undefined];
            if (x !== i + 15) throw new Error("step1 at " + i + ": " + x);
            ({ k: x = x * 2 } = {});
            if (x !== 2 * i + 30) throw new Error("step2 at " + i + ": " + x);
            let called = 0;
            [x = (called++, x + 1000)] = [i];
            if (x !== i || called !== 0) throw new Error("step3 at " + i);
            return x;
        }
        let total = 0;
        for (let i = 0; i < 400; i++) total += selfDefault(i);
        "ok:" + total;
        "##,
        "ok:79800",
    );
}

#[test]
fn sec_b_10_param_destructuring_with_earlier_param_refs() {
    assert_tiers_str(
        r##"
        function calc([a, b = a * 2], { x = a + b, y = x + a } = {}, z = y * 2) {
            return a + b + x + y + z;
        }
        let total = 0;
        for (let i = 0; i < 400; i++) {
            const r1 = calc([i]);
            if (r1 !== 18 * i) throw new Error("r1 at " + i + ": " + r1);
            const r2 = calc([i, 5], { x: 10 });
            if (r2 !== 4 * i + 45) throw new Error("r2 at " + i + ": " + r2);
            total += r1 + r2;
        }
        "ok:" + total;
        "##,
        "ok:1773600",
    );
}

#[test]
fn sec_b_11_param_scope_split_closure_with_var_and_block_let() {
    assert_tiers_str(
        r##"
        function withVar(x, fn = () => x) {
            var x = 99;
            return fn() * 1000 + x;
        }
        function withBlockLet(x, fn = () => x) {
            {
                let x = 99;
                return fn() * 1000 + x;
            }
        }
        function withAssign(x, fn = () => x) {
            x = 99;
            return fn() * 1000 + x;
        }
        for (let i = 0; i < 400; i++) {
            const r1 = withVar(i);
            const r2 = withBlockLet(i);
            const r3 = withAssign(i);
            if (r1 !== i * 1000 + 99) throw new Error("withVar " + i + ": " + r1);
            if (r2 !== i * 1000 + 99) throw new Error("withBlockLet " + i + ": " + r2);
            if (r3 !== 99099) throw new Error("withAssign " + i + ": " + r3);
        }
        "ok:400";
        "##,
        "ok:400",
    );
}

#[test]
fn sec_b_12_param_scope_split_default_mutates_param_vs_body_var() {
    assert_tiers_str(
        r##"
        function splitMut(x = 1, setX = (v) => { x = v; }, getX = () => x) {
            var x = 50;
            setX(x + 27);
            return getX() * 1000 + x;
        }
        let earlySyntaxErr = false;
        try {
            eval("function bad(x) { let x = 1; }");
        } catch (e) {
            earlySyntaxErr = e.name === "SyntaxError";
        }
        if (!earlySyntaxErr) throw new Error("expected early SyntaxError");
        for (let i = 0; i < 400; i++) {
            const r = splitMut(i);
            if (r !== 77050) throw new Error("iter " + i + ": " + r);
        }
        "ok:400:SyntaxError";
        "##,
        "ok:400:SyntaxError",
    );
}

#[test]
fn sec_b_13_array_spread_generator_holes_and_set() {
    assert_tiers_str(
        r##"
        function* gen(n) {
            yield n;
            yield n + 1;
        }
        function build(n) {
            const s = new Set([n + 2, n + 3, n + 2]);
            const arr = [1, ...gen(n), , ...s, 9];
            if (arr.length !== 7) throw new Error("len=" + arr.length);
            if (3 in arr) throw new Error("expected hole at index 3");
            if (arr[0] !== 1 || arr[1] !== n || arr[2] !== n + 1 || arr[4] !== n + 2 || arr[5] !== n + 3 || arr[6] !== 9) {
                throw new Error("bad elems at " + n);
            }
            return arr[1] + arr[2] + arr[4] + arr[5];
        }
        let sum = 0;
        for (let i = 0; i < 400; i++) sum += build(i);
        "ok:" + sum;
        "##,
        "ok:321600",
    );
}

#[test]
fn sec_b_14_call_spread_multiple_iterables_and_this() {
    assert_tiers_str(
        r##"
        const receiver = {
            bias: 7,
            combine(...xs) {
                let s = this.bias;
                for (let i = 0; i < xs.length; i++) s += xs[i];
                return s * 10 + arguments.length;
            },
        };
        function step(i) {
            const a1 = [i, i + 1];
            const a2 = [i + 2, i + 3];
            const st = new Set([i + 4, i + 5, i + 4]);
            return receiver.combine(1, ...a1, 2, ...a2, ...st);
        }
        for (let i = 0; i < 400; i++) {
            const got = step(i);
            // args: 1, i, i+1, 2, i+2, i+3, i+4, i+5 => count = 8, sum = 6*i + 18, + bias 7 = 6*i + 25
            const want = (6 * i + 25) * 10 + 8;
            if (got !== want) throw new Error("iter " + i + ": " + got + " != " + want);
        }
        "ok:400";
        "##,
        "ok:400",
    );
}

#[test]
fn sec_b_15_new_construct_spread_multi_segments() {
    assert_tiers_str(
        r##"
        class Base {
            constructor(...xs) {
                this.xs = xs;
            }
        }
        class Sub extends Base {
            constructor(tag, ...rest) {
                super(tag, ...rest, tag * 2);
            }
        }
        function makeSub(i) {
            const custom = {
                [Symbol.iterator]() {
                    let k = 0;
                    return {
                        next() {
                            return k < 2
                                ? { done: false, value: i + 3 + k++ }
                                : { done: true, value: undefined };
                        },
                    };
                },
            };
            const inst = new Sub(i, ...[i + 1, i + 2], ...custom);
            const xs = inst.xs;
            if (
                xs.length !== 6 ||
                xs[0] !== i ||
                xs[1] !== i + 1 ||
                xs[2] !== i + 2 ||
                xs[3] !== i + 3 ||
                xs[4] !== i + 4 ||
                xs[5] !== i * 2
            ) {
                throw new Error("bad Sub at " + i + ": " + xs.join(","));
            }
            return xs[5];
        }
        let sum = 0;
        for (let i = 0; i < 400; i++) sum += makeSub(i);
        "ok:" + sum;
        "##,
        "ok:159600",
    );
}

#[test]
fn sec_b_16_object_spread_getters_non_enum_and_nullish() {
    assert_tiers_str(
        r##"
        function spreadObj(i) {
            const log = [];
            const proto = { protoProp: 55 };
            const a = Object.create(proto);
            a.k = 99;
            Object.defineProperty(a, "g", {
                enumerable: true,
                get() {
                    log.push("ga");
                    return i;
                },
            });
            Object.defineProperty(a, "hidden", { value: 123, enumerable: false });
            const b = { m: 2 };
            Object.defineProperty(b, "g", {
                enumerable: true,
                get() {
                    log.push("gb");
                    return i + 10;
                },
            });
            const r = { ...a, k: 1, ...b, ...null, ...undefined };
            if (log.join(",") !== "ga,gb") throw new Error("getter order: " + log);
            const desc = Object.getOwnPropertyDescriptor(r, "g");
            if (!desc || desc.get !== undefined || desc.value !== i + 10) {
                throw new Error("g must be data prop");
            }
            if (r.k !== 1 || r.m !== 2 || "hidden" in r || "protoProp" in r) {
                throw new Error("unexpected props at " + i);
            }
            return r.g + r.k + r.m;
        }
        let sum = 0;
        for (let i = 0; i < 400; i++) sum += spreadObj(i);
        "ok:" + sum;
        "##,
        "ok:85000",
    );
}

#[test]
fn sec_b_17_rest_params_and_arguments_strict_vs_sloppy() {
    assert_tiers_str(
        r##"
        function sloppySimple(a, b) {
            a = 99;
            return arguments[0] + ":" + b + ":" + arguments.length;
        }
        function strictSimple(a, b) {
            "use strict";
            a = 99;
            return arguments[0] + ":" + b + ":" + arguments.length;
        }
        function sloppyDefault(a, b = 1) {
            a = 99;
            return arguments[0] + ":" + b + ":" + arguments.length;
        }
        function sloppyRest(a, ...r) {
            a = 99;
            return arguments[0] + ":" + r.length + ":" + arguments.length;
        }
        for (let i = 0; i < 400; i++) {
            if (sloppySimple(i, 2) !== "99:2:2") throw new Error("sloppySimple " + i);
            if (strictSimple(i, 2) !== i + ":2:2") throw new Error("strictSimple " + i);
            if (sloppyDefault(i) !== i + ":1:1") throw new Error("sloppyDefault " + i);
            if (sloppyRest(i, 7, 8) !== i + ":2:3") throw new Error("sloppyRest " + i);
        }
        "ok:400";
        "##,
        "ok:400",
    );
}

#[test]
fn sec_b_18_function_length_with_defaults_rest_and_destructuring() {
    assert_tiers_str(
        r##"
        function f1(a, b, c) { return arguments.length; }
        function f2(a, b = 1, c) { return arguments.length; }
        function f3(a, ...r) { return arguments.length + r.length; }
        function f4({ a }, [b], c = 1, d) { return arguments.length; }
        function f5(...r) { return r.length; }
        const arrow = (a, b, c = 1) => a + b + c;
        class K {
            m(a, b = 1, ...r) {
                return arguments.length;
            }
        }
        const k = new K();
        function check(i) {
            const lens = [
                f1.length,
                f2.length,
                f3.length,
                f4.length,
                f5.length,
                arrow.length,
                K.prototype.m.length,
            ].join(",");
            if (lens !== "3,1,1,2,0,2,1") throw new Error("fn.length=" + lens);
            const calls =
                f1(i) +
                f2(i, 2, 3) +
                f3(i, 1, 2) +
                f4({ a: 1 }, [2]) +
                f5(1, 2, 3) +
                k.m(1, 2, 3, 4);
            // 1 + 3 + (3+2) + 2 + 3 + 4 = 18
            if (calls !== 18) throw new Error("calls=" + calls);
            return calls;
        }
        let sum = 0;
        for (let i = 0; i < 400; i++) sum += check(i);
        "ok:" + sum;
        "##,
        "ok:7200",
    );
}

#[test]
fn sec_b_19_destructuring_null_undefined_throws_typeerror() {
    assert_tiers_throws(
        r##"
        function probeErrors() {
            let te = 0;
            try { const { a } = null; void a; } catch (e) { if (e.name === "TypeError") te++; }
            try { const { a } = undefined; void a; } catch (e) { if (e.name === "TypeError") te++; }
            try { const [x] = null; void x; } catch (e) { if (e.name === "TypeError") te++; }
            try { const [x] = undefined; void x; } catch (e) { if (e.name === "TypeError") te++; }
            try { const [x] = 42; void x; } catch (e) { if (e.name === "TypeError") te++; }
            try { const [x] = {}; void x; } catch (e) { if (e.name === "TypeError") te++; }
            return te;
        }
        let total = 0;
        for (let i = 0; i < 400; i++) total += probeErrors();
        if (total !== 2400) throw new Error("total=" + total);
        // Uncaught TypeError from promoted hot helper:
        function boom(v) { const { a } = v; return a; }
        for (let i = 0; i < 400; i++) boom({ a: i });
        boom(null);
        "##,
        "TypeError",
    );
}

#[test]
fn sec_b_20_nested_spread_rest_pipeline_polymorphic() {
    assert_tiers_str(
        r##"
        const TAG = Symbol("tag");
        function transform(item, i) {
            const { drop, nested: [head = -0, ...tail] = [], ...rest } = item;
            const rebuilt = {
                ...rest,
                [TAG]: i,
                sum: (drop ?? 0) + tail.reduce((acc, v) => acc + v, 0),
                items: [head, ...tail, i],
            };
            return rebuilt;
        }
        let negZeros = 0;
        let checksum = 0;
        for (let i = 0; i < 400; i++) {
            const src =
                i % 2 === 0
                    ? { drop: i, a: 1, nested: [undefined, 2, 3] }
                    : { drop: null, b: 2, nested: [-0, 4, 5] };
            const out = transform(src, i);
            if ("drop" in out) throw new Error("drop leaked");
            if (out[TAG] !== i) throw new Error("symbol lost");
            if (Object.is(out.items[0], -0)) negZeros++;
            checksum += out.sum + out.items.length;
        }
        negZeros + ":" + checksum;
        "##,
        "400:44200",
    );
}

// ============================================================================
// SECTION C (20 tests): Self-Assignment, Register Clobber & Evaluation Order
// ============================================================================

#[test]
fn sec_c_01_self_assign_object_spread_overwrite() {
    assert_tiers_str(
        r##"
        function step(x, i) {
            x = { ...x, a: x.a + 1, b: (x.b + i) % 1000 };
            return x;
        }
        let state = { a: 0, b: 1, tag: "keep" };
        for (let i = 0; i < 400; i++) {
            state = step(state, i);
        }
        state.a + ":" + state.b + ":" + state.tag;
        "##,
        "400:801:keep",
    );
}

#[test]
fn sec_c_02_self_assign_object_computed_key_and_spread() {
    assert_tiers_str(
        r##"
        function advanceBefore(x, nextK) {
            x = { [x.k]: x.v, ...x, k: nextK, v: x.v + 3 };
            return x;
        }
        function advanceAfter(x, nextK) {
            x = { ...x, [x.k]: x.v, k: nextK, v: x.v + 3 };
            return x;
        }
        let a = { k: "slot0", v: 1 };
        let b = { k: "slot0", v: 1 };
        for (let i = 0; i < 400; i++) {
            const nk = "slot" + ((i + 1) % 8);
            a = advanceBefore(a, nk);
            b = advanceAfter(b, nk);
        }
        const aSlots = [a.slot0, a.slot1, a.slot2, a.slot3, a.slot4, a.slot5, a.slot6, a.slot7].join(",");
        const bSlots = [b.slot0, b.slot1, b.slot2, b.slot3, b.slot4, b.slot5, b.slot6, b.slot7].join(",");
        a.k + "|" + a.v + "|" + aSlots + "||" + b.k + "|" + b.v + "|" + bSlots;
        "##,
        "slot0|1201|1,4,7,10,13,16,19,22||slot0|1201|1177,1180,1183,1186,1189,1192,1195,1198",
    );
}

#[test]
fn sec_c_03_self_assign_array_spread_and_length() {
    assert_tiers_num(
        r##"
        function grow(x) {
            x = [...x, x.length, ...x];
            x = [x[0], , ...x];
            return x;
        }
        let total = 0;
        for (let i = 0; i < 400; i++) {
            const r = grow([i, i + 1]);
            if (r.length !== 7 || 1 in r) throw new Error("bad array at " + i);
            const s = r[0] + r[2] + r[3] + r[4] + r[5] + r[6];
            if (s !== 5 * i + 4) throw new Error("bad sum at " + i + ": " + s);
            total += s;
        }
        total;
        "##,
        400_600.0,
    );
}

#[test]
fn sec_c_04_self_assign_inc_dec_all_four_forms() {
    assert_tiers_num(
        r##"
        function testIncDec(n) {
            let a = n; a = a++;
            let b = n; b = ++b;
            let c = n; c = c--;
            let d = n; d = --d;

            let u = n;
            const getU = () => u;
            u = u++;
            if (getU() !== n) throw new Error("upval post-inc");
            u = ++u;
            if (getU() !== n + 1) throw new Error("upval pre-inc");
            u = u--;
            if (getU() !== n + 1) throw new Error("upval post-dec");
            u = --u;
            if (getU() !== n) throw new Error("upval pre-dec");

            const o = { p: n };
            o.p = o.p++;
            if (o.p !== n) throw new Error("prop post-inc");
            o.p = ++o.p;
            if (o.p !== n + 1) throw new Error("prop pre-inc");
            o.p = o.p--;
            if (o.p !== n + 1) throw new Error("prop post-dec");
            o.p = --o.p;
            if (o.p !== n) throw new Error("prop pre-dec");

            return a + b + c + d + getU() + o.p;
        }
        let sum = 0;
        for (let i = 0; i < 400; i++) {
            const r = testIncDec(i);
            if (r !== 6 * i) throw new Error("iter " + i + ": " + r);
            sum += r;
        }
        sum;
        "##,
        478_800.0,
    );
}

#[test]
fn sec_c_05_self_assign_chained_inc_dec_expression() {
    assert_tiers_num(
        r##"
        function chain(n) {
            let x = n;
            x = (x++) + (++x) + (x++);
            if (x !== 3 * n + 4) throw new Error("x=" + x);
            let y = n + 5;
            y = (--y) + (y--) + (++y);
            if (y !== 3 * n + 12) throw new Error("y=" + y);
            return x + y;
        }
        let total = 0;
        for (let i = 0; i < 400; i++) total += chain(i);
        total;
        "##,
        485_200.0,
    );
}

#[test]
fn sec_c_06_self_assign_elem_compound_into_key_var() {
    assert_tiers_str(
        r##"
        function step(o, arr, i) {
            let x = "a";
            x = (o[x] += 1);
            let idx = i % 4;
            idx = (arr[idx] += 2);
            return x + idx;
        }
        const o = { a: 0 };
        const arr = [0, 0, 0, 0];
        let total = 0;
        for (let i = 0; i < 400; i++) {
            total += step(o, arr, i);
        }
        total + "|" + o.a + "|" + arr.join(",");
        "##,
        "120600|400|200,200,200,200",
    );
}

#[test]
fn sec_c_07_compound_computed_key_evaluated_once() {
    assert_tiers_str(
        r##"
        function runOnce(i) {
            const log = [];
            let backing = i;
            const o = {
                get k() {
                    log.push("get");
                    return backing;
                },
                set k(v) {
                    log.push("set:" + v);
                    backing = v;
                },
            };
            let keyCalls = 0;
            const keyFn = () => {
                keyCalls++;
                log.push("key");
                return "k";
            };
            const valFn = () => {
                log.push("val");
                return 5;
            };
            o[keyFn()] += valFn();
            if (keyCalls !== 1) throw new Error("keyCalls=" + keyCalls);
            const want = "key,get,val,set:" + (i + 5);
            if (log.join(",") !== want) throw new Error("iter " + i + ": " + log.join(","));
            return backing;
        }
        let sum = 0;
        for (let i = 0; i < 400; i++) sum += runOnce(i);
        "ok:" + sum;
        "##,
        "ok:81800",
    );
}

#[test]
fn sec_c_08_left_to_right_elem_assign_with_postinc() {
    assert_tiers_str(
        r##"
        function runLtr(n) {
            const o = [n, n + 10, n + 20, n + 30];
            let i = 0;
            o[i++] = o[i++] + 1;
            if (i !== 2 || o[0] !== n + 11 || o[1] !== n + 10) {
                throw new Error("postinc ltr failed at " + n);
            }
            const log = [];
            const idx = (v) => {
                log.push(v);
                return v;
            };
            o[idx(2)] = o[idx(0)] + o[idx(3)];
            if (log.join(",") !== "2,0,3" || o[2] !== 2 * n + 41) {
                throw new Error("idx order failed at " + n);
            }
            return o[2];
        }
        let sum = 0;
        for (let i = 0; i < 400; i++) sum += runLtr(i);
        "ok:" + sum;
        "##,
        "ok:176000",
    );
}

#[test]
fn sec_c_09_call_args_mutate_local_and_upvalue_in_order() {
    assert_tiers_str(
        r##"
        function pack(a, b, c, d, e) {
            return a + "," + b + "," + c + "," + d + "," + e;
        }
        function runArgs(n) {
            let x = n;
            x = pack(x, (x = 10), x + 1, (x *= 2), x);
            if (x !== n + ",10,11,20,20") throw new Error("local args " + n + ": " + x);

            let u = n;
            const peek = () => u;
            const r = pack(u, (u = 7), peek() + 1, (u += 5), peek());
            if (r !== n + ",7,8,12,12") throw new Error("upval args " + n + ": " + r);
            return x + "|" + r;
        }
        let last = "";
        for (let i = 0; i < 400; i++) last = runArgs(i);
        last;
        "##,
        "399,10,11,20,20|399,7,8,12,12",
    );
}

#[test]
fn sec_c_10_template_literal_mutation_eval_order() {
    assert_tiers_str(
        r##"
        function runTpl(n) {
            let x = n;
            let u = n;
            const bump = () => ++u;
            const obj = {
                toString() {
                    x += 100;
                    return "O(" + x + ")";
                },
            };
            const s = `${x}:${(x = x + 1)}:${x}:${obj}:${x}:${bump()}:${u}`;
            const want =
                n +
                ":" +
                (n + 1) +
                ":" +
                (n + 1) +
                ":O(" +
                (n + 101) +
                "):" +
                (n + 101) +
                ":" +
                (n + 1) +
                ":" +
                (n + 1);
            if (s !== want) throw new Error("iter " + n + ": " + s + " != " + want);
            return s;
        }
        let last = "";
        for (let i = 0; i < 400; i++) last = runTpl(i);
        last;
        "##,
        "399:400:400:O(500):500:400:400",
    );
}

#[test]
fn sec_c_11_class_self_reassign_extends_super_static() {
    assert_tiers_str(
        r##"
        function buildChain(seed) {
            let C = class {
                static v = seed;
                m() {
                    return 10;
                }
            };
            C = class extends C {
                static v = C.v + 1;
                m() {
                    return super.m() + this.constructor.v;
                }
            };
            C = class extends C {
                static v = C.v + 1;
                m() {
                    return super.m() + this.constructor.v;
                }
            };
            C = class extends C {
                static v = C.v + 1;
                m() {
                    return super.m() + this.constructor.v;
                }
            };
            C = class extends C {
                static v = C.v + 1;
                m() {
                    return super.m() + C.v;
                }
            };
            return C.v + ":" + new C().m();
        }
        for (let i = 0; i < 400; i++) {
            const got = buildChain(i);
            const want = (i + 4) + ":" + (4 * i + 26);
            if (got !== want) throw new Error("iter " + i + ": " + got + " != " + want);
        }
        "ok:400";
        "##,
        "ok:400",
    );
}

#[test]
fn sec_c_12_destructuring_self_assign_object_and_rest_drop() {
    assert_tiers_str(
        r##"
        function runDestrSelf(n) {
            let x = n + 3;
            let y = n + 1;
            ({ a: x, b: y } = { a: y + x, b: x - y });
            if (x !== 2 * n + 4 || y !== 2) throw new Error("xy at " + n);

            let obj = { a: n, b: n + 5, c: 7 };
            let drop = -1;
            ({ drop, ...obj } = { ...obj, drop: obj.a, next: obj.b + 1 });
            if (drop !== n || "drop" in obj || obj.a !== n || obj.next !== n + 6 || obj.c !== 7) {
                throw new Error("rest drop at " + n);
            }
            return x + y + drop + obj.next;
        }
        let total = 0;
        for (let i = 0; i < 400; i++) total += runDestrSelf(i);
        // x+y+drop+next = (2n+4) + 2 + n + (n+6) = 4n + 12
        "ok:" + total;
        "##,
        "ok:324000",
    );
}

#[test]
fn sec_c_13_compound_arithmetic_ops_local_and_upvalue() {
    assert_tiers_str(
        r##"
        function testArith(n) {
            let loc = n + 4;
            loc += 6;
            loc -= 2;
            loc *= 3;
            loc /= 2;
            loc %= 17;
            loc **= 2;

            let up = n + 4;
            const readUp = () => up;
            up += 6;
            up -= 2;
            up *= 3;
            up /= 2;
            up %= 17;
            up **= 2;

            if (loc !== readUp()) throw new Error("local vs upval mismatch at " + n);

            let nz = -0;
            nz += -0;
            if (!Object.is(nz, -0)) throw new Error("nz lost -0");
            let nanV = 0;
            nanV /= 0;
            if (!Number.isNaN(nanV)) throw new Error("nanV not NaN");
            return loc;
        }
        let sum = 0;
        for (let i = 0; i < 400; i++) sum += testArith(i);
        // Period of ((n+8)*1.5)%17 is 34 (since 3*(n+8)/2 mod 17 depends on n mod 34)
        let refSum = 0;
        for (let i = 0; i < 400; i++) {
            const v = (((i + 8) * 3) / 2) % 17;
            refSum += v * v;
        }
        if (sum !== refSum) throw new Error("sum mismatch");
        "ok:400:" + sum;
        "##,
        "ok:400:37272",
    );
}

#[test]
fn sec_c_14_compound_bitwise_ops_local_and_upvalue() {
    assert_tiers_str(
        r##"
        function testBitwise() {
            let a = 1;
            a <<= 31;
            if (a !== -2147483648) throw new Error("shl");
            a >>= 1;
            if (a !== -1073741824) throw new Error("shr");
            a >>>= 1;
            if (a !== 1610612736) throw new Error("ushr");
            a &= 0x2fffffff;
            if (a !== 536870912) throw new Error("and");
            a |= 0x55;
            if (a !== 536870997) throw new Error("or");
            a ^= 0xff;
            if (a !== 536871082) throw new Error("xor");

            let u = 1;
            const getU = () => u;
            u <<= 31;
            u >>= 1;
            u >>>= 1;
            u &= 0x2fffffff;
            u |= 0x55;
            u ^= 0xff;
            if (getU() !== 536871082) throw new Error("upval bitwise");

            let b = NaN;
            b |= 7;
            let c = -1;
            c >>>= 0;
            return a + ":" + b + ":" + c;
        }
        let last = "";
        for (let i = 0; i < 400; i++) last = testBitwise();
        last;
        "##,
        "536871082:7:4294967295",
    );
}

#[test]
fn sec_c_15_compound_ops_object_props_and_accessors() {
    assert_tiers_str(
        r##"
        function testPropCompound(seed) {
            let gets = 0, sets = 0;
            let raw = seed + 2;
            const o = {
                d: seed + 2,
                get a() { gets++; return raw; },
                set a(v) { sets++; raw = v; },
            };
            o.d += 4; o.a += 4;
            o.d -= 1; o.a -= 1;
            o.d *= 2; o.a *= 2;
            o.d /= 2; o.a /= 2;
            o.d %= 13; o.a %= 13;
            o.d **= 2; o.a **= 2;
            o.d <<= 2; o.a <<= 2;
            o.d >>= 1; o.a >>= 1;
            o.d >>>= 1; o.a >>>= 1;
            o.d &= 0xff; o.a &= 0xff;
            o.d |= 0x10; o.a |= 0x10;
            o.d ^= 0x05; o.a ^= 0x05;
            if (gets !== 12 || sets !== 12) throw new Error("counts " + gets + "," + sets);
            if (o.d !== raw) throw new Error("data vs accessor mismatch at " + seed);
            return o.d;
        }
        let ok = 0;
        for (let i = 0; i < 400; i++) {
            const v = testPropCompound(i);
            const expected = (((((((i + 5) % 13) ** 2) << 2) >> 1) >>> 1) & 0xff | 0x10) ^ 0x05;
            if (v !== expected) throw new Error("iter " + i + ": " + v + " != " + expected);
            ok++;
        }
        "ok:" + ok;
        "##,
        "ok:400",
    );
}

#[test]
fn sec_c_16_compound_ops_array_elements_and_holes() {
    assert_tiers_str(
        r##"
        function testElemCompound(i) {
            const a = [i + 2, , , , , 3.5];
            a[0] += 3;
            a[0] *= 2;
            a[0] -= 4;
            a[1] += 1;
            a[2] |= 5;
            a[3] >>>= 0;
            a[4] **= 0;
            a[5] *= 2;
            a[5] /= 7;
            if (a[0] !== (i + 5) * 2 - 4) throw new Error("a[0]");
            if (!Number.isNaN(a[1])) throw new Error("a[1] hole += 1");
            if (a[2] !== 5) throw new Error("a[2] hole |= 5");
            if (a[3] !== 0) throw new Error("a[3] hole >>>= 0");
            if (a[4] !== 1) throw new Error("a[4] hole **= 0");
            if (a[5] !== 1) throw new Error("a[5] float");
            return a[0] + a[2] + a[4] + a[5];
        }
        let sum = 0;
        for (let i = 0; i < 400; i++) sum += testElemCompound(i);
        // a[0] = 2i + 6; + 5 + 1 + 1 = 2i + 13
        "ok:" + sum;
        "##,
        "ok:164800",
    );
}

#[test]
fn sec_c_17_eval_order_binary_lhs_mutates_rhs_and_valueof() {
    assert_tiers_str(
        r##"
        function testEvalOrder(n) {
            let x = 0;
            const r1 = (x = 10 + n, x) + (x = 20 + n, x);
            if (r1 !== 2 * n + 30 || x !== 20 + n) throw new Error("seq add");

            const objB = { n: 5, valueOf() { return this.n; } };
            const objA = { valueOf() { objB.n = 50 + n; return 1; } };
            const r2 = objA + objB;
            if (r2 !== 51 + n) throw new Error("valueOf order: " + r2);

            const f1 = (v) => "F1:" + v;
            const f2 = () => "F2:" + n;
            let f = f1;
            const r3 = (f = f2, f1)(f());
            if (r3 !== "F1:F2:" + n) throw new Error("callee order: " + r3);
            return r1 + r2;
        }
        let total = 0;
        for (let i = 0; i < 400; i++) total += testEvalOrder(i);
        // r1 + r2 = (2i+30) + (i+51) = 3i + 81
        "ok:" + total;
        "##,
        "ok:271800",
    );
}

#[test]
fn sec_c_18_eval_order_member_object_mutated_by_index_and_rhs() {
    assert_tiers_str(
        r##"
        function testBaseLatch(n) {
            const o1 = { k: 0, v: 10 + n };
            const o2 = { k: 0, v: 100 };
            let ref = o1;
            ref[(ref = o2, "k")] = ((ref.k = 99), 7 + n);
            if (o1.k !== 7 + n || o2.k !== 99 || ref !== o2) {
                throw new Error("base latch assign failed at " + n);
            }
            let r = o1;
            r[(r = o2, "v")] += ((r.v = 50), 3);
            if (o1.v !== 13 + n || o2.v !== 50) {
                throw new Error("base latch compound failed at " + n);
            }
            return o1.k + o1.v;
        }
        let sum = 0;
        for (let i = 0; i < 400; i++) sum += testBaseLatch(i);
        // o1.k + o1.v = (7+i) + (13+i) = 2i + 20
        "ok:" + sum;
        "##,
        "ok:167600",
    );
}

#[test]
fn sec_c_19_self_assign_register_pressure_16_live_locals() {
    assert_tiers_num(
        r##"
        function pressure16(iters) {
            let v0 = 0, v1 = 1, v2 = 2, v3 = 3, v4 = 4, v5 = 5, v6 = 6, v7 = 7;
            let v8 = 8, v9 = 9, v10 = 10, v11 = 11, v12 = 12, v13 = 13, v14 = 14, v15 = 15;
            const probe = () => v0 + v7 + v15;
            for (let i = 0; i < iters; i++) {
                const t = v0;
                v0 = v1 + 1;
                v1 = v2 + 1;
                v2 = v3 + 1;
                v3 = v4 + 1;
                v4 = v5 + 1;
                v5 = v6 + 1;
                v6 = v7 + 1;
                v7 = v8 + 1;
                v8 = v9 + 1;
                v9 = v10 + 1;
                v10 = v11 + 1;
                v11 = v12 + 1;
                v12 = v13 + 1;
                v13 = v14 + 1;
                v14 = v15 + 1;
                v15 = t + 1;
                v0 = v0++;
                v8 = (v8 += 2) - 2;
            }
            if (probe() !== 400 + 407 + 415) throw new Error("probe=" + probe());
            return (
                v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7 +
                v8 + v9 + v10 + v11 + v12 + v13 + v14 + v15
            );
        }
        pressure16(400);
        "##,
        6520.0,
    );
}

#[test]
fn sec_c_20_neg_zero_and_nan_preservation_in_self_assign() {
    assert_tiers_num(
        r##"
        function checkIeee(i) {
            let z = 0;
            z = -z;
            if (!Object.is(z, -0)) throw new Error("neg 0 at " + i);
            z += -0;
            if (!Object.is(z, -0)) throw new Error("add -0 at " + i);
            z = z * 1;
            if (!Object.is(z, -0)) throw new Error("mul 1 at " + i);
            let p = z;
            p += 0;
            if (!Object.is(p, 0)) throw new Error("-0 + +0 must be +0 at " + i);
            let w = 0;
            w *= -1;
            if (!Object.is(w, -0)) throw new Error("0 *= -1 at " + i);
            let q = -1;
            q /= Infinity;
            if (!Object.is(q, -0)) throw new Error("-1 / Inf at " + i);
            let nan = 0;
            nan = nan / nan;
            nan += i;
            if (!Number.isNaN(nan)) throw new Error("NaN lost at " + i);
            return w;
        }
        let res = 0;
        for (let i = 0; i < 400; i++) res = checkIeee(i);
        res;
        "##,
        -0.0,
    );
}

// ============================================================================
// SECTION D (20 tests): Optional Chaining `?.`, `??` & Logical Assignment
// ============================================================================

#[test]
fn sec_d_01_optional_member_deep_chain_and_short_circuit() {
    assert_tiers_str(
        r##"
        function probe(a, side) {
            const r1 = a?.b?.c?.d;
            const r2 = a?.[side()];
            const r3 = a?.b?.c?.fn(side());
            return [r1, r2, r3];
        }
        let sideCount = 0;
        const side = () => {
            sideCount++;
            return "b";
        };
        let hits = 0;
        for (let i = 0; i < 400; i++) {
            const m = i % 4;
            if (m === 0) {
                const [r1, r2, r3] = probe(null, side);
                if (r1 !== undefined || r2 !== undefined || r3 !== undefined) throw new Error("null");
            } else if (m === 1) {
                const [r1, r2, r3] = probe(undefined, side);
                if (r1 !== undefined || r2 !== undefined || r3 !== undefined) throw new Error("undef");
            } else if (m === 2) {
                const [r1, r2, r3] = probe({ b: null }, side);
                if (r1 !== undefined || r2 !== null || r3 !== undefined) throw new Error("b=null");
            } else {
                const obj = { b: { c: { d: i, fn(k) { return k + ":" + i; } } } };
                const [r1, r2, r3] = probe(obj, side);
                if (r1 !== i || r2 !== obj.b || r3 !== "b:" + i) throw new Error("full");
                hits++;
            }
        }
        // m=2 calls side once (100 times), m=3 calls side twice (200 times) => 300
        hits + ":" + sideCount;
        "##,
        "100:300",
    );
}

#[test]
fn sec_d_02_optional_chain_never_short_circuits_falsy_non_nullish() {
    assert_tiers_str(
        r##"
        function testFalsy(i) {
            const z = 0;
            const nz = -0;
            const em = "";
            const fl = false;
            const nn = NaN;
            const r =
                z?.toFixed(1) +
                "|" +
                nz?.toFixed(1) +
                "|" +
                em?.length +
                "|" +
                fl?.toString() +
                "|" +
                nn?.toString();
            const o = { z, em, fl, nn };
            if (o?.z?.toFixed(0) !== "0" || o?.em?.length !== 0 || o?.fl?.valueOf() !== false) {
                throw new Error("nested falsy at " + i);
            }
            return r;
        }
        let last = "";
        for (let i = 0; i < 400; i++) {
            last = testFalsy(i);
            if (last !== "0.0|0.0|0|false|NaN") throw new Error("iter " + i + ": " + last);
        }
        last + ":400";
        "##,
        "0.0|0.0|0|false|NaN:400",
    );
}

#[test]
fn sec_d_03_optional_call_and_nested_arguments_short_circuit() {
    assert_tiers_str(
        r##"
        function testOptCall(i) {
            let side = 0;
            const bump = () => ++side;
            const n1 = null;
            const u1 = undefined;
            if (n1?.(bump(), bump()) !== undefined) throw new Error("null call");
            if (u1?.(bump(), bump()) !== undefined) throw new Error("undef call");
            const o1 = { m: undefined };
            if (o1?.m?.(bump()) !== undefined) throw new Error("o.m undef");
            if (side !== 0) throw new Error("side ran on nullish: " + side);

            let te = 0;
            const notFn = 42;
            try {
                notFn?.(bump());
            } catch (e) {
                if (e.name === "TypeError") te++;
            }
            // Per ECMA-262 EvaluateCall, arguments evaluate before IsCallable throws TypeError!
            if (side !== 1) throw new Error("expected arg eval before TypeError: side=" + side);
            const real = (a, b) => a + b + i;
            const got = real?.(bump(), bump());
            if (got !== 5 + i || te !== 1) throw new Error("real/te mismatch at " + i);
            return got;
        }
        let sum = 0;
        for (let i = 0; i < 400; i++) sum += testOptCall(i);
        // sum(i + 5) = 79800 + 2000 = 81800
        "ok:" + sum;
        "##,
        "ok:81800",
    );
}

#[test]
fn sec_d_04_delete_optional_chain_nullish_and_existing() {
    assert_tiers_str(
        r##"
        "use strict";
        function testDelOpt(i) {
            let side = 0;
            const keyFn = () => { side++; return "k"; };
            const n = null;
            const u = undefined;
            if (delete n?.b?.c !== true) throw new Error("delete null?.b?.c");
            if (delete u?.b?.c !== true) throw new Error("delete undef?.b?.c");
            if (delete n?.[keyFn()] !== true) throw new Error("delete null?.[key]");
            if (delete u?.[keyFn()] !== true) throw new Error("delete undef?.[key]");
            if (side !== 0) throw new Error("side ran on delete nullish");

            const o = { b: { c: i, k: i + 1 } };
            if (delete o?.b?.c !== true || "c" in o.b) throw new Error("delete existing prop");
            if (delete o?.b?.[keyFn()] !== true || "k" in o.b || side !== 1) {
                throw new Error("delete existing elem");
            }

            const locked = { b: Object.defineProperty({}, "x", { value: 1, configurable: false }) };
            let te = 0;
            try {
                delete locked?.b?.x;
            } catch (e) {
                if (e.name === "TypeError") te++;
            }
            if (te !== 1 || locked.b.x !== 1) throw new Error("strict non-config delete");
            return side + te;
        }
        let total = 0;
        for (let i = 0; i < 400; i++) total += testDelOpt(i);
        "ok:" + total;
        "##,
        "ok:800",
    );
}

#[test]
fn sec_d_05_grouped_optional_chain_limits_short_circuit() {
    assert_tiers_throws(
        r##"
        function probeGrouped(a) {
            return (a?.b).c;
        }
        function probeUngrouped(a) {
            return a?.b.c;
        }
        let ok = 0;
        let errs = 0;
        for (let i = 0; i < 400; i++) {
            if (i % 2 === 0) {
                const v = probeGrouped({ b: { c: i } });
                if (v !== i) throw new Error("grouped ok");
                if (probeUngrouped({ b: { c: i } }) !== i) throw new Error("ungrouped ok");
                ok++;
            } else {
                if (probeUngrouped(null) !== undefined) throw new Error("ungrouped null");
                try {
                    probeGrouped(null);
                } catch (e) {
                    if (e.name === "TypeError") errs++;
                }
            }
        }
        if (ok !== 200 || errs !== 200) throw new Error("counts " + ok + "," + errs);
        // Now throw uncaught TypeError from hot promoted probeGrouped:
        probeGrouped(undefined);
        "##,
        "TypeError",
    );
}

#[test]
fn sec_d_06_optional_method_preserves_this_vs_grouped_loses_this() {
    assert_tiers_str(
        r##"
        "use strict";
        function testThis(i) {
            const obj = {
                tag: i + 10,
                method(x) {
                    return this === undefined ? -1 : this.tag + x;
                },
            };
            const r1 = obj?.method(5);
            const r2 = obj?.["method"](5);
            const r3 = obj?.method?.(5);
            // Per ES2020, (obj?.method) still evaluates to a Reference Record when non-nullish:
            const r4 = (obj?.method)(5);
            // Comma / detached binding calls GetValue and loses `this`:
            const r5 = (0, obj?.method)(5);
            const detached = obj?.method;
            const r6 = detached(5);
            if (r1 !== i + 15 || r2 !== i + 15 || r3 !== i + 15 || r4 !== i + 15) {
                throw new Error("lost this at " + i + ": " + [r1, r2, r3, r4]);
            }
            if (r5 !== -1 || r6 !== -1) {
                throw new Error("detached should lose this at " + i + ": " + [r5, r6]);
            }
            // When nullish, obj?.method(5) short-circuits, while (obj?.method)(5) throws TypeError:
            const nil = null;
            if (nil?.method(5) !== undefined) throw new Error("nil short-circuit");
            let te = 0;
            try {
                (nil?.method)(5);
            } catch (e) {
                if (e.name === "TypeError") te++;
            }
            if (te !== 1) throw new Error("grouped nil should throw TypeError");
            return r1 + r5 + te;
        }
        let sum = 0;
        for (let i = 0; i < 400; i++) sum += testThis(i);
        // sum((i + 15) + (-1) + 1) = sum(i + 15) = 79800 + 6000 = 85800
        "ok:" + sum;
        "##,
        "ok:85800",
    );
}

#[test]
fn sec_d_07_optional_chain_with_private_member_access() {
    assert_tiers_str(
        r##"
        class Box {
            #val;
            constructor(v) {
                this.#val = v;
            }
            #doubled() {
                return this.#val * 2;
            }
            static read(other) {
                return other?.#val;
            }
            static call(other) {
                return other?.#doubled();
            }
        }
        let sum = 0;
        let te = 0;
        for (let i = 0; i < 400; i++) {
            if (Box.read(null) !== undefined || Box.read(undefined) !== undefined) {
                throw new Error("nullish private read");
            }
            if (Box.call(null) !== undefined || Box.call(undefined) !== undefined) {
                throw new Error("nullish private call");
            }
            const b = new Box(i);
            const r = Box.read(b);
            const d = Box.call(b);
            if (r !== i || d !== i * 2) throw new Error("valid private at " + i);
            try {
                Box.read({});
            } catch (e) {
                if (e.name === "TypeError") te++;
            }
            sum += r + d;
        }
        sum + ":" + te;
        "##,
        "239400:400",
    );
}

#[test]
fn sec_d_08_nullish_coalescing_chain_and_short_circuit() {
    assert_tiers_num(
        r##"
        function testNullish(i) {
            let rhsCalls = 0;
            const rhs = () => { rhsCalls++; return 999; };
            if ((0 ?? rhs()) !== 0) throw new Error("0");
            if (("" ?? rhs()) !== "") throw new Error("empty");
            if ((false ?? rhs()) !== false) throw new Error("false");
            if (!Number.isNaN(NaN ?? rhs())) throw new Error("NaN");
            const nz = null ?? undefined ?? -0 ?? rhs();
            if (!Object.is(nz, -0)) throw new Error("-0");
            if (rhsCalls !== 0) throw new Error("rhs ran on non-nullish");
            const hit = null ?? undefined ?? null ?? rhs();
            if (hit !== 999 || rhsCalls !== 1) throw new Error("rhs missed at " + i);
            return nz;
        }
        let out = 0;
        for (let i = 0; i < 400; i++) out = testNullish(i);
        out;
        "##,
        -0.0,
    );
}

#[test]
fn sec_d_09_nullish_coalescing_precedence_and_optional_combo() {
    assert_tiers_str(
        r##"
        function evalCombo(a, b, c, defFn) {
            const p1 = (a ?? b) || c;
            const p2 = a || (b ?? c);
            const p3 = a?.b?.c ?? defFn();
            const p4 = (a?.b ?? c)?.d ?? defFn();
            return [p1, p2, p3, p4].join(",");
        }
        let defCalls = 0;
        const defFn = () => { defCalls++; return 77; };
        for (let i = 0; i < 400; i++) {
            const m = i % 4;
            if (m === 0) {
                const r = evalCombo(0, 5, { d: 8 }, defFn);
                // p1: (0 ?? 5) || {d:8} = 0 || {d:8} -> "[object Object]"
                // p2: 0 || (5 ?? {d:8}) = 5
                // p3: (0)?.b?.c ?? 77 = 77 (defCalls+1)
                // p4: (0?.b ?? {d:8})?.d ?? 77 = 8
                if (r !== "[object Object],5,77,8") throw new Error("m0: " + r);
            } else if (m === 1) {
                const r = evalCombo(null, "", { d: 9 }, defFn);
                // p1: "" || {d:9} -> "[object Object]"
                // p2: null || "" -> ""
                // p3: 77 (defCalls+1)
                // p4: 9
                if (r !== "[object Object],,77,9") throw new Error("m1: " + r);
            } else if (m === 2) {
                const r = evalCombo({ b: { c: 0, d: false } }, 1, { d: 2 }, defFn);
                // p1: obj, p2: obj, p3: 0, p4: false (0 defCalls!)
                if (r !== "[object Object],[object Object],0,false") throw new Error("m2: " + r);
            } else {
                const r = evalCombo(undefined, undefined, null, defFn);
                // p1: null, p2: null, p3: 77 (+1), p4: 77 (+1)
                if (r !== ",,77,77") throw new Error("m3: " + r);
            }
        }
        // defCalls: m0=100, m1=100, m2=0, m3=200 => 400
        "ok:" + defCalls;
        "##,
        "ok:400",
    );
}

#[test]
fn sec_d_10_logical_and_assign_local_and_upvalue() {
    assert_tiers_num(
        r##"
        function testAndAssign(i) {
            let calls = 0;
            const rhs = (v) => { calls++; return v; };

            let f1 = false; f1 &&= rhs(1);
            let f2 = 0; f2 &&= rhs(2);
            let f3 = -0; f3 &&= rhs(3);
            let f4 = ""; f4 &&= rhs(4);
            let f5 = null; f5 &&= rhs(5);
            let f6 = undefined; f6 &&= rhs(6);
            let f7 = NaN; f7 &&= rhs(7);
            if (calls !== 0) throw new Error("and-assign ran rhs on falsy");
            if (!Object.is(f3, -0) || !Number.isNaN(f7)) throw new Error("falsy altered");

            let t1 = 1; t1 &&= rhs(i + 10);
            let u = "yes";
            const readU = () => u;
            u &&= rhs(i + 20);
            let uFalsy = -0;
            const readUF = () => uFalsy;
            uFalsy &&= rhs(999);

            if (calls !== 2 || t1 !== i + 10 || readU() !== i + 20 || !Object.is(readUF(), -0)) {
                throw new Error("truthy/upval mismatch at " + i);
            }
            return readUF();
        }
        let out = 0;
        for (let i = 0; i < 400; i++) out = testAndAssign(i);
        out;
        "##,
        -0.0,
    );
}

#[test]
fn sec_d_11_logical_or_assign_local_and_upvalue() {
    assert_tiers_str(
        r##"
        function testOrAssign(i) {
            let calls = 0;
            const rhs = (v) => { calls++; return v; };

            let t1 = 1; t1 ||= rhs(99);
            let t2 = "ok"; t2 ||= rhs(99);
            let t3 = true; t3 ||= rhs(99);
            let uT = 7;
            const readUT = () => uT;
            uT ||= rhs(99);
            if (calls !== 0 || t1 !== 1 || t2 !== "ok" || t3 !== true || readUT() !== 7) {
                throw new Error("or-assign ran rhs on truthy");
            }

            let f1 = 0; f1 ||= rhs(i + 1);
            let f2 = -0; f2 ||= rhs(i + 2);
            let f3 = ""; f3 ||= rhs(i + 3);
            let f4 = false; f4 ||= rhs(i + 4);
            let f5 = null; f5 ||= rhs(i + 5);
            let f6 = undefined; f6 ||= rhs(i + 6);
            let f7 = NaN; f7 ||= rhs(i + 7);
            let uF = 0;
            const readUF = () => uF;
            uF ||= rhs(i + 8);
            if (calls !== 8 || readUF() !== i + 8) throw new Error("falsy count " + calls);
            return f1 + f2 + f3 + f4 + f5 + f6 + f7 + readUF();
        }
        let sum = 0;
        for (let i = 0; i < 400; i++) sum += testOrAssign(i);
        // sum(8i + 36) = 8*79800 + 36*400 = 638400 + 14400 = 652800
        "ok:" + sum;
        "##,
        "ok:652800",
    );
}

#[test]
fn sec_d_12_logical_nullish_assign_local_and_upvalue() {
    assert_tiers_str(
        r##"
        function testNullishAssign(i) {
            let calls = 0;
            const rhs = (v) => { calls++; return v; };

            let a = 0; a ??= rhs(1);
            let b = -0; b ??= rhs(2);
            let c = ""; c ??= rhs(3);
            let d = false; d ??= rhs(4);
            let e = NaN; e ??= rhs(5);
            let uKeep = -0;
            const getKeep = () => uKeep;
            uKeep ??= rhs(6);
            if (calls !== 0 || !Object.is(b, -0) || !Object.is(getKeep(), -0) || !Number.isNaN(e)) {
                throw new Error("nullish-assign ran on non-nullish");
            }

            let n1 = null; n1 ??= rhs(i + 1);
            let n2 = undefined; n2 ??= rhs(i + 2);
            let uNull = null;
            const getNull = () => uNull;
            uNull ??= rhs(i + 3);
            if (calls !== 3 || n1 !== i + 1 || n2 !== i + 2 || getNull() !== i + 3) {
                throw new Error("nullish-assign failed at " + i);
            }
            return n1 + n2 + getNull();
        }
        let sum = 0;
        for (let i = 0; i < 400; i++) sum += testNullishAssign(i);
        // sum(3i + 6) = 239400 + 2400 = 241800
        "ok:" + sum;
        "##,
        "ok:241800",
    );
}

#[test]
fn sec_d_13_logical_assign_prop_getter_setter_short_circuit() {
    assert_tiers_str(
        r##"
        function makeSpy(init) {
            let val = init;
            const s = { gets: 0, sets: 0, val: () => val };
            const obj = {
                get p() { s.gets++; return val; },
                set p(v) { s.sets++; val = v; },
            };
            return { obj, s };
        }
        function runSpy(i) {
            let rhsCalls = 0;
            const rhs = (v) => { rhsCalls++; return v; };

            // &&= short-circuit vs assign
            const a1 = makeSpy(0);
            a1.obj.p &&= rhs(10);
            if (a1.s.gets !== 1 || a1.s.sets !== 0 || rhsCalls !== 0) throw new Error("&&= sc");
            const a2 = makeSpy(5);
            a2.obj.p &&= rhs(i + 1);
            if (a2.s.gets !== 1 || a2.s.sets !== 1 || rhsCalls !== 1 || a2.s.val() !== i + 1) {
                throw new Error("&&= set");
            }

            // ||= short-circuit vs assign
            const b1 = makeSpy(5);
            b1.obj.p ||= rhs(20);
            if (b1.s.gets !== 1 || b1.s.sets !== 0 || rhsCalls !== 1) throw new Error("||= sc");
            const b2 = makeSpy(0);
            b2.obj.p ||= rhs(i + 2);
            if (b2.s.gets !== 1 || b2.s.sets !== 1 || rhsCalls !== 2 || b2.s.val() !== i + 2) {
                throw new Error("||= set");
            }

            // ??= short-circuit vs assign
            const c1 = makeSpy(0);
            c1.obj.p ??= rhs(30);
            if (c1.s.gets !== 1 || c1.s.sets !== 0 || rhsCalls !== 2) throw new Error("??= sc");
            const c2 = makeSpy(null);
            c2.obj.p ??= rhs(i + 3);
            if (c2.s.gets !== 1 || c2.s.sets !== 1 || rhsCalls !== 3 || c2.s.val() !== i + 3) {
                throw new Error("??= set");
            }
            return a2.s.val() + b2.s.val() + c2.s.val();
        }
        let sum = 0;
        for (let i = 0; i < 400; i++) sum += runSpy(i);
        // sum(3i + 6) = 241800
        "ok:" + sum;
        "##,
        "ok:241800",
    );
}

#[test]
fn sec_d_14_logical_assign_computed_key_evaluated_once() {
    assert_tiers_str(
        r##"
        function testComputedLogical(i) {
            let keyCalls = 0, rhsCalls = 0, gets = 0, sets = 0;
            let raw = i % 2 === 0 ? 0 : null;
            const o = {
                get k() { gets++; return raw; },
                set k(v) { sets++; raw = v; },
            };
            const kfn = () => { keyCalls++; return "k"; };
            const rfn = (v) => { rhsCalls++; return v; };

            o[kfn()] ??= rfn(i + 10);
            if (keyCalls !== 1 || gets !== 1) throw new Error("??= key/get");
            if (i % 2 === 0) {
                if (sets !== 0 || rhsCalls !== 0 || raw !== 0) throw new Error("??= even sc");
            } else {
                if (sets !== 1 || rhsCalls !== 1 || raw !== i + 10) throw new Error("??= odd set");
            }

            o[kfn()] ||= rfn(i + 20);
            if (keyCalls !== 2 || gets !== 2) throw new Error("||= key/get");
            if (i % 2 === 0) {
                if (sets !== 1 || rhsCalls !== 1 || raw !== i + 20) throw new Error("||= even set");
            } else {
                if (sets !== 1 || rhsCalls !== 1 || raw !== i + 10) throw new Error("||= odd sc");
            }

            o[kfn()] &&= rfn(raw + 1);
            if (keyCalls !== 3 || gets !== 3 || sets !== 2 || rhsCalls !== 2) {
                throw new Error("&&= final counts at " + i);
            }
            return raw;
        }
        let sum = 0;
        for (let i = 0; i < 400; i++) sum += testComputedLogical(i);
        // even i (200): i + 21; odd i (200): i + 11 => sum(i) + 200*21 + 200*11 = 79800 + 4200 + 2200 = 86200
        "ok:" + sum;
        "##,
        "ok:86200",
    );
}

#[test]
fn sec_d_15_logical_assign_array_elements_holes_and_falsy() {
    assert_tiers_str(
        r##"
        function testArrLogical(iter) {
            let idxCalls = 0, rhsCalls = 0;
            const at = (k) => { idxCalls++; return k; };
            const make = (v) => { rhsCalls++; return v; };

            const a = [, undefined, null, 0, "", false, NaN, 7];
            for (let k = 0; k < 8; k++) a[at(k)] ??= make(100 + k);
            if (idxCalls !== 8 || rhsCalls !== 3) throw new Error("??= counts");
            if (a[0] !== 100 || a[1] !== 101 || a[2] !== 102) throw new Error("??= filled");
            if (a[3] !== 0 || a[4] !== "" || a[5] !== false || !Number.isNaN(a[6]) || a[7] !== 7) {
                throw new Error("??= preserved falsy");
            }

            const b = [, undefined, null, 0, "", false, NaN, 7];
            for (let k = 0; k < 8; k++) b[at(k)] ||= make(200 + k);
            if (idxCalls !== 16 || rhsCalls !== 10) throw new Error("||= counts");
            if (b[0] !== 200 || b[6] !== 206 || b[7] !== 7) throw new Error("||= values");

            const c = [, undefined, null, 0, "", false, NaN, 7];
            for (let k = 0; k < 8; k++) c[at(k)] &&= make(300 + iter);
            if (idxCalls !== 24 || rhsCalls !== 11) throw new Error("&&= counts");
            if (0 in c) throw new Error("hole should remain hole on &&= short-circuit");
            if (c[7] !== 300 + iter) throw new Error("&&= truthy slot");
            return c[7];
        }
        let sum = 0;
        for (let i = 0; i < 400; i++) sum += testArrLogical(i);
        // sum(300 + i) = 120000 + 79800 = 199800
        "ok:" + sum;
        "##,
        "ok:199800",
    );
}

#[test]
fn sec_d_16_logical_assign_const_throws_only_when_not_short_circuited() {
    assert_tiers_str(
        r##"
        function testConstLogical(i) {
            const a = 1 + i;
            a ||= 999;
            const c = 0;
            c &&= 999;
            const e = 0;
            e ??= 999;

            let errs = 0;
            const b = 0;
            try { b ||= 1; } catch (ex) { if (ex.name === "TypeError") errs++; }
            const d = 1;
            try { d &&= 2; } catch (ex) { if (ex.name === "TypeError") errs++; }
            const f = null;
            try { f ??= 3; } catch (ex) { if (ex.name === "TypeError") errs++; }

            if (a !== 1 + i || c !== 0 || e !== 0 || b !== 0 || d !== 1 || f !== null) {
                throw new Error("const corrupted");
            }
            return errs;
        }
        let total = 0;
        for (let i = 0; i < 400; i++) total += testConstLogical(i);
        "ok:" + total;
        "##,
        "ok:1200",
    );
}

#[test]
fn sec_d_17_logical_assign_non_writable_prop_strict_short_circuit() {
    assert_tiers_str(
        r##"
        "use strict";
        function testNonWritable(i) {
            const o = {};
            Object.defineProperty(o, "k", { value: 5 + i, writable: false, configurable: true });
            Object.defineProperty(o, "z", { value: 0, writable: false, configurable: true });
            o.k ||= 99;
            o.k ??= 99;
            o.z &&= 99;
            o.z ??= 99;

            let te = 0;
            try { o.k &&= 99; } catch (e) { if (e.name === "TypeError") te++; }
            try { o.z ||= 99; } catch (e) { if (e.name === "TypeError") te++; }
            if (o.k !== 5 + i || o.z !== 0 || te !== 2) throw new Error("strict non-writable");
            return te;
        }
        let total = 0;
        for (let i = 0; i < 400; i++) total += testNonWritable(i);
        "ok:" + total;
        "##,
        "ok:800",
    );
}

#[test]
fn sec_d_18_optional_chain_inside_logical_assign_rhs_and_nested() {
    assert_tiers_str(
        r##"
        function testNestedCombo() {
            const cache = {};
            let fallbacks = 0;
            const fb = (i) => { fallbacks++; return 1000 + i; };
            function resolve(key, input, idx, i) {
                return (cache[key] ??= input?.nested?.items?.[idx] ?? fb(i));
            }
            let sum = 0;
            for (let i = 0; i < 400; i++) {
                const k = "k" + (i % 50);
                const input =
                    i % 3 === 0
                        ? null
                        : i % 3 === 1
                            ? { nested: { items: [i * 2, undefined] } }
                            : { nested: null };
                const v = resolve(k, input, i % 2, i);
                sum += v;
            }
            return fallbacks + ":" + Object.keys(cache).length + ":" + (sum > 0);
        }
        // First 50 iterations populate cache k0..k49:
        // For i in 0..50: input hits nested.items[0] ONLY when i%3===1 AND i%2===0 => i%6===4 (i = 4,10,16,22,28,34,40,46 => 8 keys!)
        // Remaining 50 - 8 = 42 keys call fb(i)!
        testNestedCombo();
        "##,
        "42:50:true",
    );
}

#[test]
fn sec_d_19_logical_assign_target_object_latched_before_rhs() {
    assert_tiers_str(
        r##"
        function testLatch(i) {
            const o1 = {};
            const o2 = {};
            let o = o1;
            o.v ??= ((o = o2), 42 + i);
            if (o !== o2 || o1.v !== 42 + i || o2.v !== undefined) {
                throw new Error("prop latch failed at " + i);
            }

            const a1 = [0];
            const a2 = [0];
            let a = a1;
            let kCalls = 0;
            a[(kCalls++, 0)] ||= ((a = a2), 99 + i);
            if (a !== a2 || kCalls !== 1 || a1[0] !== 99 + i || a2[0] !== 0) {
                throw new Error("elem latch failed at " + i);
            }
            return o1.v + a1[0];
        }
        let sum = 0;
        for (let i = 0; i < 400; i++) sum += testLatch(i);
        // sum(2i + 141) = 159600 + 56400 = 216000
        "ok:" + sum;
        "##,
        "ok:216000",
    );
}

#[test]
fn sec_d_20_optional_chain_deep_polymorphic_shape_churn() {
    assert_tiers_num(
        r##"
        function deepRead(o, x) {
            return o?.a?.b?.c?.m?.(x) ?? -0;
        }
        const shapes = [
            { a: { b: { c: { m(x) { return x + 1; } } } } },
            { tag: 1, a: { b: { c: { m(x) { return x + 2; } } } } },
            { a: { extra: 2, b: { c: { m(x) { return x + 3; } } } } },
            { a: { b: { extra: 3, c: { m(x) { return x + 4; } } } } },
            { a: { b: { c: { m: null } } } },
            { a: { b: null } },
            null,
            undefined,
        ];
        let sum = 0;
        let negZeros = 0;
        let last = 0;
        for (let i = 0; i < 480; i++) {
            const v = deepRead(shapes[i % 8], i);
            if (Object.is(v, -0)) negZeros++;
            else sum += v;
            last = v;
        }
        // 480 / 8 = 60 cycles; 4 nullish shapes per cycle => 240 -0s; last is i=479 => 479%8=7 => undefined => -0
        if (negZeros !== 240) throw new Error("negZeros=" + negZeros);
        // Check sum for m=0..3: for cycle k=0..59, i = 8k+0, 8k+1, 8k+2, 8k+3
        // values: (8k+1), (8k+3), (8k+5), (8k+7) => per cycle = 32k + 16
        // sum_{k=0}^{59} (32k + 16) = 32*(59*60/2) + 16*60 = 32*1770 + 960 = 56640 + 960 = 57600
        if (sum !== 57600) throw new Error("sum=" + sum);
        last;
        "##,
        -0.0,
    );
}

// ============================================================================
// SECTION E (20 tests): Classes, Inheritance, Derived Ctors, `super` & `#private`
// ============================================================================

#[test]
fn sec_e_01_four_level_inheritance_super_call_and_methods() {
    assert_tiers_num(
        r##"
        class A {
            constructor(x) { this.a = x; }
            m(v) { return this.a + v; }
        }
        class B extends A {
            constructor(x) { super(x + 1); this.b = x * 2; }
            m(v) { return super.m(v) + this.b; }
        }
        class C extends B {
            constructor(x) { super(x + 2); this.c = x * 3; }
            m(v) { return super.m(v) + this.c; }
        }
        class D extends C {
            constructor(x) { super(x + 3); this.d = x * 4; }
            m(v) { return super.m(v) + this.d; }
        }
        let sum = 0;
        for (let i = 0; i < 400; i++) {
            const inst = new D(i);
            if (!(inst instanceof D && inst instanceof C && inst instanceof B && inst instanceof A)) {
                throw new Error("instanceof chain broken at " + i);
            }
            const r = inst.m(10);
            if (r !== 10 * i + 35) throw new Error("iter " + i + ": " + r);
            sum += r;
        }
        sum;
        "##,
        812_000.0,
    );
}

#[test]
fn sec_e_02_four_level_super_getter_setter_and_computed() {
    assert_tiers_num(
        r##"
        const K1 = Symbol("k1");
        const K2 = "dynMethod";
        class A {
            constructor() { this._v = 0; }
            get val() { return this._v + 1; }
            set val(v) { this._v = v * 2; }
            [K1]() { return this._v + 100; }
        }
        class B extends A {
            get val() { return super.val + 10; }
            set val(v) { super.val = v + 1; }
            [K2]() { return super[K1]() + 20; }
        }
        class C extends B {
            bump(x) {
                super.val = x;
                return super.val;
            }
        }
        class D extends C {
            run(x) {
                const a = super.bump(x);
                const b = super[K2]();
                return a + b;
            }
        }
        let sum = 0;
        for (let i = 0; i < 400; i++) {
            const d = new D();
            const r = d.run(i);
            // B.set(i) -> A.set(i+1) => _v = 2i + 2
            // B.get -> A.get + 10 = (2i + 3) + 10 = 2i + 13
            // B[K2] -> A[K1] + 20 = (2i + 102) + 20 = 2i + 122
            if (r !== 4 * i + 135 || d._v !== 2 * i + 2) throw new Error("iter " + i + ": " + r);
            sum += r;
        }
        sum;
        "##,
        373_200.0,
    );
}

#[test]
fn sec_e_03_derived_ctor_conditional_super_branches() {
    assert_tiers_str(
        r##"
        class Base {
            constructor(a, b) {
                this.a = a;
                this.b = b;
            }
        }
        class Cond extends Base {
            constructor(x, mode) {
                if (mode === 0) {
                    super(x, 1);
                } else if (mode === 1) {
                    const init = () => super(x, 2);
                    init();
                } else {
                    super(x, 3);
                }
                this.tag = this.a + this.b;
            }
        }
        let sum = 0;
        for (let i = 0; i < 400; i++) {
            const m = i % 3;
            const c = new Cond(i, m);
            const want = i + m + 1;
            if (c.tag !== want || !(c instanceof Cond) || !(c instanceof Base)) {
                throw new Error("iter " + i + ": " + c.tag + " != " + want);
            }
            sum += c.tag;
        }
        // m=0: 134 times (+1), m=1: 133 times (+2), m=2: 133 times (+3) => 134 + 266 + 399 = 799
        // sum = 79800 + 799 = 80599
        "ok:" + sum;
        "##,
        "ok:80599",
    );
}

#[test]
fn sec_e_04_derived_ctor_explicit_object_return_overrides_this() {
    assert_tiers_str(
        r##"
        class Base {
            constructor(x) { this.x = x; }
        }
        class OverrideWithSuper extends Base {
            constructor(x) {
                super(x);
                return { custom: x * 2 };
            }
        }
        class OverrideNoSuper extends Base {
            constructor(x) {
                return { noSuper: x * 3 };
            }
        }
        class ReturnFn extends Base {
            constructor(x) {
                return () => x + 7;
            }
        }
        let sum = 0;
        for (let i = 0; i < 400; i++) {
            const a = new OverrideWithSuper(i);
            const b = new OverrideNoSuper(i);
            const c = new ReturnFn(i);
            if (a instanceof OverrideWithSuper || a.custom !== i * 2) throw new Error("a");
            if (b instanceof OverrideNoSuper || b.noSuper !== i * 3) throw new Error("b");
            if (typeof c !== "function" || c() !== i + 7) throw new Error("c");
            sum += a.custom + b.noSuper + c();
        }
        // sum(6i + 7) = 6*79800 + 2800 = 478800 + 2800 = 481600
        "ok:" + sum;
        "##,
        "ok:481600",
    );
}

#[test]
fn sec_e_05_derived_ctor_primitive_return_throws_typeerror() {
    assert_tiers_throws(
        r##"
        class Base {
            constructor(v) { this.v = v; }
        }
        class PrimReturn extends Base {
            constructor(v, ret) {
                super(v);
                return ret;
            }
        }
        let te = 0;
        let okSum = 0;
        const prims = [42, "hi", null, false, Symbol("s")];
        for (let i = 0; i < 400; i++) {
            const ok = new PrimReturn(i, undefined);
            if (!(ok instanceof PrimReturn) || ok.v !== i) throw new Error("undef return");
            okSum += ok.v;
            const bad = prims[i % prims.length];
            try {
                new PrimReturn(i, bad);
            } catch (e) {
                if (e.name === "TypeError") te++;
            }
        }
        if (te !== 400 || okSum !== 79800) throw new Error("counts " + te + "," + okSum);
        // Uncaught TypeError from promoted derived ctor:
        new PrimReturn(1, 123);
        "##,
        "TypeError",
    );
}

#[test]
fn sec_e_06_derived_ctor_this_before_super_and_double_super_ref_error() {
    assert_tiers_throws(
        r##"
        class Base {
            constructor(x) { this.x = x; }
        }
        class ThisBeforeSuper extends Base {
            constructor(x, bad) {
                if (bad) this.early = 1;
                super(x);
            }
        }
        class DoubleSuper extends Base {
            constructor(x, bad) {
                super(x);
                if (bad) super(x + 1);
            }
        }
        class MissingSuper extends Base {
            constructor(x, bad) {
                if (!bad) super(x);
            }
        }
        let re = 0;
        for (let i = 0; i < 400; i++) {
            if (new ThisBeforeSuper(i, false).x !== i) throw new Error("ok1");
            if (new DoubleSuper(i, false).x !== i) throw new Error("ok2");
            if (new MissingSuper(i, false).x !== i) throw new Error("ok3");
            try { new ThisBeforeSuper(i, true); } catch (e) { if (e.name === "ReferenceError") re++; }
            try { new DoubleSuper(i, true); } catch (e) { if (e.name === "ReferenceError") re++; }
            try { new MissingSuper(i, true); } catch (e) { if (e.name === "ReferenceError") re++; }
        }
        if (re !== 1200) throw new Error("re=" + re);
        // Uncaught ReferenceError from promoted derived ctor:
        new ThisBeforeSuper(0, true);
        "##,
        "ReferenceError",
    );
}

#[test]
fn sec_e_07_field_and_ctor_initialization_exact_order() {
    assert_tiers_str(
        r##"
        let trace = [];
        const log = (s) => { trace.push(s); return s; };
        class Base {
            bf1 = log("bf1");
            bf2 = log("bf2");
            constructor() {
                log("bctor");
            }
        }
        class Mid extends Base {
            mf1 = log("mf1");
            constructor() {
                log("mpre");
                super();
                log("mpost");
            }
        }
        class Leaf extends Mid {
            lf1 = log("lf1");
            constructor() {
                log("lpre");
                super();
                log("lpost");
            }
        }
        const want = "lpre,mpre,bf1,bf2,bctor,mf1,mpost,lf1,lpost";
        for (let i = 0; i < 400; i++) {
            trace = [];
            const inst = new Leaf();
            const got = trace.join(",");
            if (got !== want || inst.bf1 !== "bf1" || inst.mf1 !== "mf1" || inst.lf1 !== "lf1") {
                throw new Error("iter " + i + ": " + got);
            }
        }
        want + ":400";
        "##,
        "lpre,mpre,bf1,bf2,bctor,mf1,mpost,lf1,lpost:400",
    );
}

#[test]
fn sec_e_08_static_fields_methods_getters_setters_inheritance() {
    assert_tiers_str(
        r##"
        class Base {
            static count = 10;
            static get dbl() { return this.count * 2; }
            static set dbl(v) { this.count = v / 2; }
            static calc(x) { return this.count + x; }
        }
        class Sub extends Base {
            static count = 20;
            static calc(x) { return super.calc(x) + super.dbl; }
        }
        let sum = 0;
        for (let i = 0; i < 400; i++) {
            const v = Sub.calc(i);
            if (v !== i + 60) throw new Error("Sub.calc at " + i + ": " + v);
            Sub.dbl = 60;
            if (Sub.count !== 30 || Base.count !== 10) throw new Error("static setter receiver");
            Sub.count = 20;
            sum += v;
        }
        // sum(i + 60) = 79800 + 24000 = 103800
        "ok:" + sum;
        "##,
        "ok:103800",
    );
}

#[test]
fn sec_e_09_multiple_static_blocks_and_this_and_private() {
    assert_tiers_str(
        r##"
        function makeClass(seed) {
            const trace = [];
            class C {
                static #secret = seed;
                static a = seed + 1;
                static {
                    let local = 10;
                    this.#secret += local;
                    trace.push("b1:" + this.#secret + ":" + this.a);
                }
                static {
                    let local = 5;
                    this.finalVal = this.#secret * 2 + local;
                    trace.push("b2:" + this.finalVal);
                }
                static reveal() {
                    return this.#secret;
                }
            }
            return C.finalVal + "|" + C.reveal() + "|" + trace.join(",");
        }
        for (let i = 0; i < 400; i++) {
            const got = makeClass(i);
            const want =
                (2 * i + 25) +
                "|" +
                (i + 10) +
                "|b1:" +
                (i + 10) +
                ":" +
                (i + 1) +
                ",b2:" +
                (2 * i + 25);
            if (got !== want) throw new Error("iter " + i + ": " + got + " != " + want);
        }
        "ok:400";
        "##,
        "ok:400",
    );
}

#[test]
fn sec_e_10_private_fields_read_write_compound_and_isolation() {
    assert_tiers_str(
        r##"
        class Alpha {
            #x;
            #y = null;
            constructor(v) { this.#x = v; }
            bump(d) {
                this.#x += d;
                this.#x++;
                this.#y ??= this.#x * 2;
                this.#y ||= 999;
                this.#y &&= this.#y + 1;
                return this.#x + this.#y;
            }
            static peek(o) { return o.#x; }
        }
        class Beta {
            #x;
            constructor(v) { this.#x = v * 10; }
            getX() { return this.#x; }
        }
        let sum = 0;
        let isoErrs = 0;
        for (let i = 0; i < 400; i++) {
            const a = new Alpha(i);
            const b = new Beta(i);
            const r = a.bump(3);
            // #x = i + 4, #y = (i+4)*2 + 1 = 2i + 9 => sum = 3i + 13
            if (r !== 3 * i + 13 || Alpha.peek(a) !== i + 4 || b.getX() !== i * 10) {
                throw new Error("iter " + i + ": " + r);
            }
            try { Alpha.peek(b); } catch (e) { if (e.name === "TypeError") isoErrs++; }
            sum += r;
        }
        // sum(3i + 13) = 239400 + 5200 = 244600
        sum + ":" + isoErrs;
        "##,
        "244600:400",
    );
}

#[test]
fn sec_e_11_private_methods_getters_setters_and_compound() {
    assert_tiers_num(
        r##"
        class Vault {
            #n;
            constructor(n) { this.#n = n; }
            #mul(k) { return k * 2; }
            get #scaled() { return this.#n * 2; }
            set #scaled(v) { this.#n = v / 2; }
            step(k) {
                this.#scaled += this.#mul(k);
                return this.#scaled;
            }
        }
        let sum = 0;
        for (let i = 0; i < 400; i++) {
            const v = new Vault(i);
            const r = v.step(3);
            if (r !== 2 * i + 6) throw new Error("iter " + i + ": " + r);
            sum += r;
        }
        // sum(2i + 6) = 159600 + 2400 = 162000
        sum;
        "##,
        162_000.0,
    );
}

#[test]
fn sec_e_12_private_static_fields_methods_and_subclass_trap() {
    assert_tiers_str(
        r##"
        class Base {
            static #s = 10;
            static #bump(x) {
                this.#s += x;
                return this.#s;
            }
            static get #val() {
                return this.#s;
            }
            static add(x) {
                return this.#bump(x) + this.#val;
            }
        }
        class Sub extends Base {}
        let sum = 0;
        let subErrs = 0;
        for (let i = 0; i < 400; i++) {
            sum += Base.add(1);
            try {
                Sub.add(1);
            } catch (e) {
                if (e.name === "TypeError") subErrs++;
            }
        }
        sum + ":" + subErrs;
        "##,
        "168400:400",
    );
}

#[test]
fn sec_e_13_private_in_brand_check_instances_subclasses_foreign() {
    assert_tiers_str(
        r##"
        class Owner {
            #tag = 1;
            static has(o) { return #tag in o; }
        }
        class Child extends Owner {}
        class Unrelated {
            #tag = 2;
        }
        class OverrideChild extends Owner {
            constructor() { return {}; }
        }
        let primErrs = 0;
        for (let i = 0; i < 400; i++) {
            if (Owner.has(new Owner()) !== true) throw new Error("owner");
            if (Owner.has(new Child()) !== true) throw new Error("child");
            if (Owner.has({}) !== false) throw new Error("plain");
            if (Owner.has(Object.create(Owner.prototype)) !== false) throw new Error("proto-only");
            if (Owner.has(new Unrelated()) !== false) throw new Error("unrelated");
            if (Owner.has(new OverrideChild()) !== false) throw new Error("override");
            try { Owner.has(null); } catch (e) { if (e.name === "TypeError") primErrs++; }
            try { Owner.has(42); } catch (e) { if (e.name === "TypeError") primErrs++; }
        }
        "ok:400:" + primErrs;
        "##,
        "ok:400:800",
    );
}

#[test]
fn sec_e_14_private_access_on_foreign_object_throws_typeerror() {
    assert_tiers_throws(
        r##"
        class Secret {
            #x = 5;
            #m() { return this.#x * 3; }
            static getX(o) { return o.#x; }
            static setX(o, v) { o.#x = v; }
            static callM(o) { return o.#m(); }
        }
        class Other {
            #x = 9;
        }
        let errs = 0;
        for (let i = 0; i < 400; i++) {
            const s = new Secret();
            Secret.setX(s, i);
            if (Secret.getX(s) !== i || Secret.callM(s) !== i * 3) throw new Error("valid secret");
            const foreign = i % 3 === 0 ? {} : i % 3 === 1 ? new Other() : Object.create(Secret.prototype);
            try { Secret.getX(foreign); } catch (e) { if (e.name === "TypeError") errs++; }
            try { Secret.setX(foreign, 1); } catch (e) { if (e.name === "TypeError") errs++; }
            try { Secret.callM(foreign); } catch (e) { if (e.name === "TypeError") errs++; }
        }
        if (errs !== 1200) throw new Error("errs=" + errs);
        // Uncaught TypeError from promoted static method:
        Secret.getX(new Other());
        "##,
        "TypeError",
    );
}

#[test]
fn sec_e_15_computed_class_methods_accessors_fields_eval_order() {
    assert_tiers_str(
        r##"
        const SYM = Symbol("symMethod");
        function makeAndRun(i) {
            const log = [];
            const k = (name) => {
                log.push(name);
                return name;
            };
            class Dyn {
                [k("m1")](x) { return x + 1; }
                get [k("acc")]() { return this._a; }
                set [k("acc")](v) { this._a = v * 2; }
                static [k("sm")]() { return 7; }
                [SYM]() { return 11; }
                [k("f1")] = 10 + i;
            }
            const d = new Dyn();
            d.acc = i + 3;
            const val = d.m1(i) + d.acc + Dyn.sm() + d[SYM]() + d.f1;
            // (i+1) + (2i+6) + 7 + 11 + (10+i) = 4i + 35
            if (val !== 4 * i + 35) throw new Error("val at " + i + ": " + val);
            if (log.length !== 5) throw new Error("computed key count: " + log.join(","));
            return val;
        }
        let sum = 0;
        for (let i = 0; i < 400; i++) sum += makeAndRun(i);
        // sum(4i + 35) = 319200 + 14000 = 333200
        "ok:" + sum;
        "##,
        "ok:333200",
    );
}

#[test]
fn sec_e_16_computed_object_literal_methods_accessors_side_effects() {
    assert_tiers_str(
        r##"
        const S = Symbol("s");
        const proto = { base() { return 100; } };
        function buildObj(i) {
            const log = [];
            const k = (t) => { log.push("k:" + t); return t; };
            const v = (t) => { log.push("v:" + t); return t; };
            const o = {
                [k("a")]: v(i),
                get [k("p")]() { return this._p; },
                set [k("p")](x) { this._p = x + 5; },
                [k("m")]() { return super.base() + this.a + this.p; },
                [S]: i * 2,
            };
            Object.setPrototypeOf(o, proto);
            o.p = i;
            if (log.join(",") !== "k:a,v:" + i + ",k:p,k:p,k:m") {
                throw new Error("order: " + log.join(","));
            }
            const r = o.m() + o[S];
            // (100 + i + (i+5)) + 2i = 4i + 105
            if (r !== 4 * i + 105) throw new Error("r at " + i + ": " + r);
            return r;
        }
        let sum = 0;
        for (let i = 0; i < 400; i++) sum += buildObj(i);
        // sum(4i + 105) = 319200 + 42000 = 361200
        "ok:" + sum;
        "##,
        "ok:361200",
    );
}

#[test]
fn sec_e_17_new_target_regular_ctor_derived_and_arrow() {
    assert_tiers_str(
        r##"
        function reg() {
            const a = () => new.target;
            return { nt: new.target, ant: a() };
        }
        class Base {
            constructor() {
                const arrow = () => new.target;
                this.nt = new.target;
                this.ant = arrow();
            }
        }
        class Sub extends Base {
            constructor() {
                super();
                this.snt = new.target;
            }
        }
        class Other {}
        for (let i = 0; i < 400; i++) {
            const rCall = reg();
            if (rCall.nt !== undefined || rCall.ant !== undefined) throw new Error("reg call");
            const rNew = new reg();
            if (rNew.nt !== reg || rNew.ant !== reg) throw new Error("reg new");
            const b = new Base();
            if (b.nt !== Base || b.ant !== Base) throw new Error("base");
            const s = new Sub();
            if (s.nt !== Sub || s.ant !== Sub || s.snt !== Sub) throw new Error("sub");
            const rc = Reflect.construct(Base, [], Other);
            if (rc.nt !== Other || rc.ant !== Other || !(rc instanceof Other)) {
                throw new Error("reflect.construct");
            }
        }
        "ok:400";
        "##,
        "ok:400",
    );
}

#[test]
fn sec_e_18_class_methods_non_enumerable_and_strict_mode() {
    assert_tiers_str(
        r##"
        class StrictCheck {
            m() { return this; }
            get g() { return 1; }
            static sm() { return 2; }
            badAssign() { __undeclared_strict_target__ = 1; }
        }
        let te = 0;
        let re = 0;
        for (let i = 0; i < 400; i++) {
            if (Object.keys(StrictCheck.prototype).length !== 0) throw new Error("proto enum");
            if (Object.keys(StrictCheck).length !== 0) throw new Error("static enum");
            const inst = new StrictCheck();
            const detached = inst.m;
            if (detached() !== undefined) throw new Error("class method must be strict");
            try { StrictCheck(); } catch (e) { if (e.name === "TypeError") te++; }
            try { inst.badAssign(); } catch (e) { if (e.name === "ReferenceError") re++; }
        }
        te + ":" + re;
        "##,
        "400:400",
    );
}

#[test]
fn sec_e_19_class_expression_inner_name_immutable_and_shadowing() {
    assert_tiers_str(
        r##"
        function testInnerClass(i) {
            let Alias = class Inner {
                static tag = i + 1;
                who() { return Inner.tag; }
                tryMut() { Inner = 123; }
            };
            const inst = new Alias();
            Alias = null;
            if (inst.who() !== i + 1) throw new Error("inner name broken at " + i);
            let te = 0;
            try {
                inst.tryMut();
            } catch (e) {
                if (e.name === "TypeError") te++;
            }
            if (te !== 1 || inst.who() !== i + 1) throw new Error("inner name mutable at " + i);
            return inst.who();
        }
        let sum = 0;
        for (let i = 0; i < 400; i++) sum += testInnerClass(i);
        // sum(i + 1) = 79800 + 400 = 80200
        "ok:" + sum;
        "##,
        "ok:80200",
    );
}

#[test]
fn sec_e_20_subclass_extending_null_and_dynamic_mixin_chain() {
    assert_tiers_num(
        r##"
        class Root {
            constructor(base) { this.base = base; }
            calc(x) { return this.base + x; }
        }
        const withAdd = (Base, k) =>
            class extends Base {
                constructor(base) { super(base); }
                calc(x) { return super.calc(x) + k; }
            };
        const Mixed = withAdd(withAdd(withAdd(Root, 1), 2), 3);

        class NullSub extends null {
            constructor(v) {
                const o = Object.create(new.target.prototype);
                o.v = v;
                return o;
            }
            getV() { return this.v * 2; }
        }

        let sum = 0;
        for (let i = 0; i < 400; i++) {
            const m = new Mixed(i);
            const n = new NullSub(i);
            if (Object.getPrototypeOf(NullSub.prototype) !== null) throw new Error("null proto");
            const r1 = m.calc(10);
            const r2 = n.getV();
            if (r1 !== i + 16 || r2 !== i * 2) throw new Error("iter " + i);
            sum += r1 + r2;
        }
        // sum(3i + 16) = 239400 + 6400 = 245800
        sum;
        "##,
        245_800.0,
    );
}

// ============================================================================
// SECTION F (20 tests): Control Flow, `try/catch/finally`, Operators & Edges
// ============================================================================

#[test]
fn sec_f_01_try_catch_finally_return_override_and_preserve() {
    assert_tiers_num(
        r##"
        function retOverride(i) {
            try { return i; } finally { return i + 100; }
        }
        function catchRetOverride(i) {
            try { throw i; } catch (e) { return e + 1; } finally { return i + 200; }
        }
        function retSnapshot(i) {
            let x = i;
            try {
                return x;
            } finally {
                x = 9999;
            }
        }
        let sum = 0;
        for (let i = 0; i < 400; i++) {
            const a = retOverride(i);
            const b = catchRetOverride(i);
            const c = retSnapshot(i);
            if (a !== i + 100 || b !== i + 200 || c !== i) {
                throw new Error("iter " + i + ": " + [a, b, c]);
            }
            sum += a + b + c;
        }
        sum;
        "##,
        359_400.0,
    );
}

#[test]
fn sec_f_02_try_finally_break_and_continue_override() {
    assert_tiers_num(
        r##"
        function finBreak(n) {
            let seen = 0;
            for (let i = 0; i < 5; i++) {
                try {
                    seen += 1;
                    if (i === 2) return 999;
                } finally {
                    if (i === 2) break;
                }
            }
            return seen + n;
        }
        function finCont(n) {
            let count = 0;
            for (let i = 0; i < 5; i++) {
                try {
                    count += 1;
                    if (i === 1) break;
                } finally {
                    if (i === 1) continue;
                }
            }
            return count + n;
        }
        function finRet(n) {
            for (let i = 0; i < 5; i++) {
                try {
                    if (i === 2) break;
                } finally {
                    if (i === 2) return 100 + n;
                }
            }
            return -1;
        }
        let sum = 0;
        for (let i = 0; i < 400; i++) {
            const a = finBreak(i);
            const b = finCont(i);
            const c = finRet(i);
            if (a !== i + 3 || b !== i + 5 || c !== i + 100) {
                throw new Error("iter " + i + ": " + [a, b, c]);
            }
            sum += a + b + c;
        }
        sum;
        "##,
        282_600.0,
    );
}

#[test]
fn sec_f_03_try_catch_finally_throw_overrides_return_and_throw() {
    assert_tiers_throws(
        r##"
        function fromRet(i) {
            try { return i; } finally { throw "finFromRet:" + i; }
        }
        function fromThrow(i) {
            try { throw "tryErr"; } finally { throw "finFromThrow:" + i; }
        }
        function fromCatch(i) {
            try { throw "tryErr"; } catch (e) { throw "catchErr:" + e; } finally { throw "finFromCatch:" + i; }
        }
        function uncaughtFin() {
            try { return 1; } finally { throw new TypeError("finally-wins"); }
        }
        for (let i = 0; i < 400; i++) {
            let e1 = "", e2 = "", e3 = "";
            try { fromRet(i); } catch (e) { e1 = e; }
            try { fromThrow(i); } catch (e) { e2 = e; }
            try { fromCatch(i); } catch (e) { e3 = e; }
            if (e1 !== "finFromRet:" + i || e2 !== "finFromThrow:" + i || e3 !== "finFromCatch:" + i) {
                throw new Error("iter " + i + ": " + [e1, e2, e3]);
            }
            try { uncaughtFin(); } catch (_) {}
        }
        uncaughtFin();
        "##,
        "TypeError",
    );
}

#[test]
fn sec_f_04_three_level_nested_try_finally_break_outer_order() {
    assert_tiers_str(
        r##"
        function testBreakOrder() {
            let log = "";
            outer: {
                try {
                    try {
                        try {
                            break outer;
                        } finally {
                            log += "3";
                        }
                    } finally {
                        log += "2";
                    }
                } finally {
                    log += "1";
                }
            }
            return log;
        }
        function testContinueOrder() {
            let log = "";
            outer: for (let k = 0; k < 2; k++) {
                try {
                    try {
                        try {
                            continue outer;
                        } finally {
                            log += "c";
                        }
                    } finally {
                        log += "b";
                    }
                } finally {
                    log += "a";
                }
            }
            return log;
        }
        function testReturnOrder() {
            let log = "";
            function inner() {
                try {
                    try {
                        try {
                            return "R";
                        } finally {
                            log += "3";
                        }
                    } finally {
                        log += "2";
                    }
                } finally {
                    log += "1";
                }
            }
            return inner() + ":" + log;
        }
        for (let i = 0; i < 400; i++) {
            if (testBreakOrder() !== "321") throw new Error("break order");
            if (testContinueOrder() !== "cbacba") throw new Error("continue order");
            if (testReturnOrder() !== "R:321") throw new Error("return order");
        }
        "ok:321:cbacba:R:321:400";
        "##,
        "ok:321:cbacba:R:321:400",
    );
}

#[test]
fn sec_f_05_switch_32_cases_mixed_types_dynamic_default_middle() {
    assert_tiers_str(
        r##"
        function bigSwitch(v, dynLog) {
            const dyn = (n) => {
                dynLog.push(n);
                return n;
            };
            let out = "";
            switch (v) {
                case 0: out = "i0"; break;
                case 1: out = "i1"; break;
                case 2: out = "i2"; break;
                case 3: out = "i3"; break;
                case 4: out = "i4"; break;
                case 5: out = "i5"; break;
                case 6: out = "i6"; break;
                case 7: out = "i7"; break;
                case 8: out = "i8"; break;
                case 9: out = "i9"; break;
                case 10: out = "i10"; break;
                case 11: out = "i11"; break;
                case 12: out = "i12"; break;
                case 13: out = "i13"; break;
                case 14: out = "i14"; break;
                case 15: out = "i15"; break;
                default:
                    out += "DEF>";
                case "afterDef":
                    out += "AFTER";
                    break;
                case "s0": out = "S0"; break;
                case "s1": out = "S1"; break;
                case "s2": out = "S2"; break;
                case "s3": out = "S3"; break;
                case "s4": out = "S4"; break;
                case "s5": out = "S5"; break;
                case "s6": out = "S6"; break;
                case "s7": out = "S7"; break;
                case dyn(100): out = "D100"; break;
                case dyn(101): out = "D101"; break;
                case dyn(102): out = "D102"; break;
                case dyn(103): out = "D103"; break;
                case dyn(104): out = "D104"; break;
                case dyn(105): out = "D105"; break;
                case dyn(106): out = "D106"; break;
                case dyn(107): out = "D107"; break;
            }
            return out;
        }
        const probes = [0, -0, 7, 15, "afterDef", "s3", "s7", 102, 107, "unmatched"];
        for (let i = 0; i < 400; i++) {
            const p = probes[i % probes.length];
            const log = [];
            const got = bigSwitch(p, log);
            const m = i % probes.length;
            if (m === 0 || m === 1) {
                if (got !== "i0" || log.length !== 0) throw new Error("zero " + got + ":" + log);
            } else if (m === 2) {
                if (got !== "i7" || log.length !== 0) throw new Error("i7");
            } else if (m === 3) {
                if (got !== "i15" || log.length !== 0) throw new Error("i15");
            } else if (m === 4) {
                if (got !== "AFTER" || log.length !== 0) throw new Error("afterDef");
            } else if (m === 5) {
                if (got !== "S3" || log.length !== 0) throw new Error("S3");
            } else if (m === 6) {
                if (got !== "S7" || log.length !== 0) throw new Error("S7");
            } else if (m === 7) {
                if (got !== "D102" || log.join(",") !== "100,101,102") throw new Error("D102:" + log);
            } else if (m === 8) {
                if (got !== "D107" || log.length !== 8) throw new Error("D107");
            } else {
                if (got !== "DEF>AFTER" || log.length !== 8) throw new Error("def:" + got + ":" + log);
            }
        }
        "ok:400";
        "##,
        "ok:400",
    );
}

#[test]
fn sec_f_06_switch_strict_equality_nan_and_neg_zero() {
    assert_tiers_str(
        r##"
        function classify(v) {
            switch (v) {
                case NaN: return "matched-nan";
                case 0: return "zero";
                case "0": return "str-zero";
                case false: return "false";
                case null: return "null";
                case undefined: return "undef";
                default: return "default";
            }
        }
        for (let i = 0; i < 400; i++) {
            if (classify(NaN) !== "default") throw new Error("NaN matched");
            if (classify(-0) !== "zero") throw new Error("-0 missed zero");
            if (classify(0) !== "zero") throw new Error("+0 missed zero");
            if (classify("0") !== "str-zero") throw new Error("str-zero");
            if (classify(false) !== "false") throw new Error("false");
            if (classify(null) !== "null") throw new Error("null");
            if (classify(undefined) !== "undef") throw new Error("undef");
        }
        "ok:400";
        "##,
        "ok:400",
    );
}

#[test]
fn sec_f_07_instanceof_proto_chain_bound_and_errors() {
    assert_tiers_str(
        r##"
        function C0() {}
        function C1() {}
        C1.prototype = Object.create(C0.prototype);
        function C2() {}
        C2.prototype = Object.create(C1.prototype);
        function C3() {}
        C3.prototype = Object.create(C2.prototype);
        const BoundC1 = C1.bind(null);
        const BoundC0 = C0.bind(null);

        function probe(inst, nullObj) {
            if (!(inst instanceof C3 && inst instanceof C2 && inst instanceof C1 && inst instanceof C0)) {
                throw new Error("chain");
            }
            if (!(inst instanceof BoundC1 && inst instanceof BoundC0)) {
                throw new Error("bound");
            }
            if (nullObj instanceof Object || nullObj instanceof C0) {
                throw new Error("null-proto");
            }
            if ((42 instanceof Object) || ("abc" instanceof String) || (null instanceof Object)) {
                throw new Error("prim");
            }
            let errs = 0;
            try { void ({} instanceof 123); } catch (e) { if (e.name === "TypeError") errs++; }
            try { void ({} instanceof {}); } catch (e) { if (e.name === "TypeError") errs++; }
            try { void ({} instanceof null); } catch (e) { if (e.name === "TypeError") errs++; }
            return errs;
        }
        const inst = new C3();
        const nullObj = Object.create(null);
        let total = 0;
        for (let i = 0; i < 400; i++) total += probe(inst, nullObj);
        "ok:" + total;
        "##,
        "ok:1200",
    );
}

#[test]
fn sec_f_08_instanceof_symbol_has_instance_override() {
    assert_tiers_str(
        r##"
        class Even {
            static [Symbol.hasInstance](x) {
                return typeof x === "number" && x % 2 === 0;
            }
        }
        const AlwaysYes = {
            [Symbol.hasInstance](x) {
                return x === "yes" ? 1 : 0;
            },
        };
        const BadHI = {
            [Symbol.hasInstance]: 42,
        };
        function testHI(i) {
            const isEv = i instanceof Even;
            if (isEv !== (i % 2 === 0)) throw new Error("Even at " + i);
            if (("yes" instanceof AlwaysYes) !== true) throw new Error("AlwaysYes true");
            if (("no" instanceof AlwaysYes) !== false) throw new Error("AlwaysYes false");
            let te = 0;
            try {
                void ({} instanceof BadHI);
            } catch (e) {
                if (e.name === "TypeError") te++;
            }
            if (te !== 1) throw new Error("BadHI did not throw");
            return isEv ? 1 : 0;
        }
        let evens = 0;
        for (let i = 0; i < 400; i++) evens += testHI(i);
        "ok:" + evens;
        "##,
        "ok:200",
    );
}

#[test]
fn sec_f_09_in_operator_own_inherited_symbol_index_and_error() {
    assert_tiers_str(
        r##"
        const SYM = Symbol("inSym");
        const proto = { inherited: 1, [SYM]: 2 };
        function testIn(i) {
            const obj = Object.create(proto);
            obj.own = i;
            const arr = [10, , 30];
            let proxyHits = 0;
            const px = new Proxy({ a: 1 }, {
                has(target, key) {
                    proxyHits++;
                    return key === "virtual" || key in target;
                },
            });
            if (!("own" in obj) || !("inherited" in obj) || !(SYM in obj) || ("missing" in obj)) {
                throw new Error("obj in failed");
            }
            if (!(0 in arr) || (1 in arr) || !(2 in arr) || (3 in arr)) {
                throw new Error("arr hole in failed");
            }
            if (!("virtual" in px) || !("a" in px) || ("nope" in px) || proxyHits !== 3) {
                throw new Error("proxy has failed");
            }
            let te = 0;
            try { void ("a" in 1); } catch (e) { if (e.name === "TypeError") te++; }
            try { void ("a" in null); } catch (e) { if (e.name === "TypeError") te++; }
            try { void ("a" in undefined); } catch (e) { if (e.name === "TypeError") te++; }
            try { void ("a" in "str"); } catch (e) { if (e.name === "TypeError") te++; }
            return te;
        }
        let total = 0;
        for (let i = 0; i < 400; i++) total += testIn(i);
        "ok:" + total;
        "##,
        "ok:1600",
    );
}

#[test]
fn sec_f_10_delete_configurable_nonconfigurable_hole_and_nonref() {
    assert_tiers_str(
        r##"
        function sloppyDeleteNonCfg(o) {
            return delete o.fixed;
        }
        function strictDeleteNonCfg(o) {
            "use strict";
            return delete o.fixed;
        }
        function runDel(i) {
            const proto = { p: 1 };
            const o = Object.create(proto);
            o.a = i;
            Object.defineProperty(o, "fixed", { value: 77, configurable: false });

            if (delete o.a !== true || "a" in o) throw new Error("delete own");
            if (delete o.p !== true || proto.p !== 1) throw new Error("delete inherited");
            if (sloppyDeleteNonCfg(o) !== false || o.fixed !== 77) throw new Error("sloppy fixed");
            let te = 0;
            try {
                strictDeleteNonCfg(o);
            } catch (e) {
                if (e.name === "TypeError") te++;
            }
            if (te !== 1 || o.fixed !== 77) throw new Error("strict fixed");

            const arr = [10, 20, 30];
            if (delete arr[1] !== true || arr.length !== 3 || (1 in arr) || arr[1] !== undefined) {
                throw new Error("delete array elem");
            }
            let side = 0;
            const r = delete (side++, 123);
            if (r !== true || side !== 1) throw new Error("delete non-ref");
            return side + te;
        }
        let sum = 0;
        for (let i = 0; i < 400; i++) sum += runDel(i);
        "ok:" + sum;
        "##,
        "ok:800",
    );
}

#[test]
fn sec_f_11_tagged_templates_raw_escapes_and_interpolations() {
    assert_tiers_str(
        r##"
        function inspectTag(strings, ...vals) {
            if (strings.length !== vals.length + 1) throw new Error("len mismatch");
            if (strings.raw.length !== strings.length) throw new Error("raw len");
            return (
                strings[0].length +
                "," +
                strings[1].length +
                "," +
                strings[2].length +
                "|" +
                strings.raw[0].length +
                "," +
                strings.raw[1].length +
                "," +
                strings.raw[2].length +
                "|" +
                strings[2] +
                "|" +
                vals.join(":")
            );
        }
        function runTagged(i) {
            let order = 0;
            const bump = (k) => {
                order = order * 10 + k;
                return i + k;
            };
            const res = inspectTag`a\nb${bump(1)}c\td\\e${bump(2)}\u0041`;
            if (order !== 12) throw new Error("interp order: " + order);
            return res;
        }
        for (let i = 0; i < 400; i++) {
            const got = runTagged(i);
            const want = "3,5,1|4,7,6|A|" + (i + 1) + ":" + (i + 2);
            if (got !== want) throw new Error("iter " + i + ": " + got + " != " + want);
        }
        "ok:400";
        "##,
        "ok:400",
    );
}

#[test]
fn sec_f_12_tagged_templates_callsite_caching_and_identity() {
    assert_tiers_bool(
        r##"
        function capture(strings, v) {
            return { strings, raw: strings.raw, v };
        }
        function siteA(x) {
            return capture`head:${x}:tail`;
        }
        function siteB(x) {
            return capture`head:${x}:tail`;
        }
        const firstA = siteA(0);
        const firstB = siteB(0);
        if (firstA.strings === firstB.strings) {
            throw new Error("distinct call sites must not share template object");
        }
        if (!Object.isFrozen(firstA.strings) || !Object.isFrozen(firstA.raw)) {
            throw new Error("template object and raw array must be frozen");
        }
        for (let i = 1; i < 400; i++) {
            const curA = siteA(i);
            const curB = siteB(i);
            if (curA.strings !== firstA.strings || curA.raw !== firstA.raw) {
                throw new Error("call-site A template object not cached at iter " + i);
            }
            if (curB.strings !== firstB.strings || curB.raw !== firstB.raw) {
                throw new Error("call-site B template object not cached at iter " + i);
            }
            if (curA.v !== i || curB.v !== i) throw new Error("interp value mismatch");
        }
        true;
        "##,
        true,
    );
}

#[test]
fn sec_f_13_comma_void_and_typeof_complete_matrix() {
    assert_tiers_str(
        r##"
        const callableProxy = new Proxy(() => 1, {});
        const objectProxy = new Proxy({}, {});
        class K {}
        function checkAll(i) {
            let log = "";
            const commaRes = ((log += "a"), (log += "b"), (log += "c"), i + 7);
            const voidRes = void (log += "v");
            if (commaRes !== i + 7 || voidRes !== undefined || log !== "abcv") {
                throw new Error("comma/void failed at " + i);
            }
            const types = [
                typeof undefined,
                typeof true,
                typeof 42,
                typeof NaN,
                typeof -0,
                typeof 10n,
                typeof "hi",
                typeof Symbol("s"),
                typeof null,
                typeof {},
                typeof [],
                typeof function () {},
                typeof (() => {}),
                typeof K,
                typeof callableProxy,
                typeof objectProxy,
            ].join(",");
            return types;
        }
        const want =
            "undefined,boolean,number,number,number,bigint,string,symbol,object,object,object,function,function,function,function,object";
        for (let i = 0; i < 400; i++) {
            const got = checkAll(i);
            if (got !== want) throw new Error("iter " + i + ": " + got);
        }
        "ok:400";
        "##,
        "ok:400",
    );
}

#[test]
fn sec_f_14_exponentiation_right_assoc_and_ieee754_edges() {
    assert_tiers_num(
        r##"
        function checkPow(i) {
            if (2 ** 3 ** 2 !== 512) throw new Error("right assoc");
            if ((2 ** 3) ** 2 !== 64) throw new Error("left grouped");
            if ((-2) ** 3 !== -8 || (-2) ** 2 !== 4) throw new Error("neg base");
            const nz = (-0) ** 3;
            const pz = (-0) ** 2;
            if (!Object.is(nz, -0)) throw new Error("(-0)**3 must be -0");
            if (!Object.is(pz, 0)) throw new Error("(-0)**2 must be +0");
            if (!Number.isNaN(1 ** Infinity)) throw new Error("1**Inf");
            if (!Number.isNaN((-1) ** Infinity)) throw new Error("(-1)**Inf");
            if (NaN ** 0 !== 1 || 0 ** 0 !== 1) throw new Error("x**0");
            if (i < 0) return 0;
            return nz;
        }
        let out = 0;
        for (let i = 0; i < 400; i++) out = checkPow(i);
        out;
        "##,
        -0.0,
    );
}

#[test]
fn sec_f_15_abstract_equality_complete_table() {
    assert_tiers_bool(
        r##"
        function checkEq(i) {
            const objVal = { valueOf() { return 7; } };
            const objStr = { toString() { return "9"; } };
            const emptyArr = [];
            const oneArr = [1];
            const checks = [
                null == undefined,
                !(null == 0),
                !(undefined == false),
                0 == "",
                0 == "0",
                false == "0",
                false == "",
                emptyArr == !emptyArr,
                "" == emptyArr,
                0 == emptyArr,
                oneArr == 1,
                1n == 1,
                !(1n === 1),
                0n == false,
                0n == -0,
                1n == "1",
                !(NaN == NaN),
                NaN != NaN,
                -0 == +0,
                -0 === +0,
                objVal == 7,
                objStr == 9,
                BigInt(i) == i,
            ];
            for (let k = 0; k < checks.length; k++) {
                if (!checks[k]) throw new Error("eq failed at iter " + i + " check " + k);
            }
            return true;
        }
        let ok = false;
        for (let i = 0; i < 400; i++) ok = checkEq(i);
        ok;
        "##,
        true,
    );
}

#[test]
fn sec_f_16_object_is_edge_values_and_bit_parity() {
    assert_tiers_num(
        r##"
        function checkObjectIs(i) {
            if (Object.is(-0, +0) !== false) throw new Error("-0 vs +0");
            if (Object.is(-0, -0) !== true) throw new Error("-0 vs -0");
            if (Object.is(+0, +0) !== true) throw new Error("+0 vs +0");
            if (Object.is(NaN, NaN) !== true) throw new Error("NaN vs NaN");
            if (Object.is(0 / 0, Number.NaN) !== true) throw new Error("0/0 vs NaN");
            if (Object.is(1n, 1n) !== true) throw new Error("1n vs 1n");
            if (Object.is(1n, 1) !== false) throw new Error("1n vs 1");
            if (Object.is(null, undefined) !== false) throw new Error("null vs undef");
            if (Object.is(i, i) !== true) throw new Error("i vs i");
            return 0 / 0;
        }
        let res = 0;
        for (let i = 0; i < 400; i++) res = checkObjectIs(i);
        res;
        "##,
        f64::NAN,
    );
}

#[test]
fn sec_f_17_define_property_getter_setter_and_object_prototype() {
    assert_tiers_num(
        r##"
        const proto = {};
        Object.defineProperty(proto, "acc", {
            enumerable: true,
            configurable: true,
            get() { return (this._acc ?? 0) + 1; },
            set(v) { this._acc = v * 2; },
        });
        function step(i) {
            const child = Object.create(proto);
            Object.defineProperty(child, "ro", {
                value: i + 5,
                writable: false,
                enumerable: false,
                configurable: false,
            });
            child.acc = i;
            const d = Object.getOwnPropertyDescriptor(child, "ro");
            if (!d || d.writable !== false || d.enumerable !== false || d.configurable !== false) {
                throw new Error("descriptor mismatch");
            }
            if (Object.prototype.hasOwnProperty.call(proto, "_acc")) {
                throw new Error("setter wrote to proto instead of receiver");
            }
            if (child.acc !== i * 2 + 1 || child.ro !== i + 5) {
                throw new Error("values mismatch at " + i);
            }
            return child.acc + child.ro;
        }
        let sum = 0;
        for (let i = 0; i < 400; i++) sum += step(i);
        // sum(3i + 6) = 239400 + 2400 = 241800
        sum;
        "##,
        241_800.0,
    );
}

#[test]
fn sec_f_18_proto_literal_vs_computed_proto_key() {
    assert_tiers_str(
        r##"
        const base = { inherited: 77 };
        function checkProto(i) {
            const lit = { __proto__: base, x: i };
            if (Object.getPrototypeOf(lit) !== base) throw new Error("lit proto");
            if (Object.prototype.hasOwnProperty.call(lit, "__proto__")) {
                throw new Error("lit should not have own __proto__");
            }
            if (lit.inherited !== 77) throw new Error("lit inherited");

            const comp = { ["__proto__"]: base, x: i };
            if (Object.getPrototypeOf(comp) !== Object.prototype) throw new Error("comp proto");
            if (!Object.prototype.hasOwnProperty.call(comp, "__proto__")) {
                throw new Error("comp must have own __proto__");
            }
            if (comp.__proto__ !== base || comp.inherited !== undefined) {
                throw new Error("comp props");
            }

            const nullProto = { __proto__: null, k: i };
            if (Object.getPrototypeOf(nullProto) !== null || nullProto.toString !== undefined) {
                throw new Error("null proto");
            }
            return lit.inherited + nullProto.k;
        }
        let sum = 0;
        for (let i = 0; i < 400; i++) sum += checkProto(i);
        // sum(77 + i) = 30800 + 79800 = 110600
        "ok:" + sum;
        "##,
        "ok:110600",
    );
}

#[test]
fn sec_f_19_recursive_named_fn_expr_immutable_strict_vs_sloppy() {
    assert_tiers_str(
        r##"
        let strictHolder = function fact(n) {
            "use strict";
            if (n <= 1) return 1;
            let te = 0;
            try {
                fact = 123;
            } catch (e) {
                if (e.name === "TypeError") te = 1;
            }
            if (te !== 1) throw new Error("strict NFE binding was mutable");
            return n * fact(n - 1);
        };
        const strictFact = strictHolder;
        strictHolder = null;

        let sloppyHolder = function sumDown(n) {
            if (n <= 0) return 0;
            sumDown = 999;
            return n + sumDown(n - 1);
        };
        const sloppySum = sloppyHolder;
        sloppyHolder = null;

        let total = 0;
        for (let i = 0; i < 400; i++) {
            const f = strictFact(6);
            const s = sloppySum(5);
            if (f !== 720 || s !== 15) throw new Error("iter " + i + ": " + f + "," + s);
            total += f + s;
        }
        // 400 * 735 = 294000
        "ok:" + total;
        "##,
        "ok:294000",
    );
}

#[test]
fn sec_f_20_grand_gauntlet_compiler_semantics_torture() {
    assert_tiers_str(
        r##"
        class BaseNode {
            #score;
            constructor(s) {
                this.#score = s;
                this.nt = new.target;
            }
            get #scaled() { return this.#score * 2; }
            set #scaled(v) { this.#score = v / 2; }
            bump(d) {
                this.#scaled += d * 2;
                return this.#score;
            }
            static hasBrand(o) { return #score in o; }
        }
        class LeafNode extends BaseNode {
            constructor(s, tag) {
                super(s);
                this.tag = tag;
            }
            bump(d) {
                return super.bump(d) + 1;
            }
        }
        function paramSplit(x, fn = () => x) {
            var x = 10;
            return fn() + x;
        }
        function runGauntlet(iter) {
            const node = new LeafNode(iter, "t" + (iter % 4));
            if (!BaseNode.hasBrand(node) || node.nt !== LeafNode) throw new Error("class");
            let state = { a: iter, b: 2 };
            state = { ...state, a: state.a + 1, b: state.b * 3 };
            const { a, ...rest } = state;
            let optVal = (iter % 2 === 0 ? { nested: { v: a } } : null)?.nested?.v ?? -0;
            optVal ??= 999;

            const closures = [];
            let finLog = "";
            outer: for (let k = 0; k < 3; k++) {
                try {
                    let loc = k + rest.b;
                    closures.push(() => k + loc);
                    if (k === 1) break outer;
                } finally {
                    finLog += "F";
                }
            }
            if (finLog !== "FF") throw new Error("finLog=" + finLog);
            const cSum = closures[0]() + closures[1]();
            // k=0: 0 + 6 = 6; k=1: 1 + 7 = 8 => cSum = 14
            const bumped = node.bump(2);
            // score becomes iter + 2, LeafNode.bump returns iter + 3
            const ps = paramSplit(iter);
            // iter + 10
            let sw = 0;
            switch (iter % 3) {
                case 0: sw = 1; break;
                default: sw = 2;
                case 2: sw += 3; break;
            }
            // m=0 => 1, m=1 => default(2)+3=5, m=2 => 3
            const nzCheck = iter % 2 === 0 ? optVal : Object.is(optVal, -0) ? 0 : -999;
            return cSum + bumped + ps + sw + nzCheck;
        }
        let total = 0;
        for (let i = 0; i < 400; i++) {
            const v = runGauntlet(i);
            const sw = i % 3 === 0 ? 1 : i % 3 === 1 ? 5 : 3;
            const nz = i % 2 === 0 ? i + 1 : 0;
            const want = 14 + (i + 3) + (i + 10) + sw + nz;
            if (v !== want) throw new Error("gauntlet iter " + i + ": " + v + " != " + want);
            total += v;
        }
        "gauntlet:400:" + total;
        "##,
        "gauntlet:400:211598",
    );
}

// ============================================================================
// BUG-33 & BUG-34 Regression Suite: ES2022 Class Field Lexical `this` & `super`
// ============================================================================

#[test]
fn e21_class_field_arrow_this_no_ctor_triggers_pattern() {
    // Exact `convex-helpers/server/triggers` pattern that failed in production (BUG-33):
    // a class with no explicit constructor defines an arrow function field capturing `this`,
    // then passes `triggers.wrapDB` detached (standalone call with `this === undefined`).
    assert_tiers_str(
        r##"
        class Triggers {
            registered = {};
            register(table, fn) {
                if (!this.registered[table]) this.registered[table] = [];
                this.registered[table].push(fn);
            }
            wrapDB = (ctx) => {
                const self = this;
                return {
                    ...ctx,
                    db: {
                        patch(table, id, val) {
                            const list = self.registered[table] || [];
                            let hits = 0;
                            for (const cb of list) hits += cb(id, val);
                            return hits;
                        },
                    },
                };
            };
        }
        function customCtx(modifyCtx) {
            return (ctx) => modifyCtx(ctx);
        }
        const triggers = new Triggers();
        triggers.register("produtos", (id, val) => id + val);
        triggers.register("produtos", (id, val) => val * 2);
        const apply = customCtx(triggers.wrapDB);
        let sum = 0;
        for (let i = 0; i < 400; i++) {
            const wrapped = apply({ user: "u" + i, db: {} });
            sum += wrapped.db.patch("produtos", i, 3);
            sum += wrapped.db.patch("batimentos", i, 5);
        }
        "triggers:" + sum;
        "##,
        "triggers:83400",
    );
}

#[test]
fn e22_class_field_arrow_this_explicit_ctor() {
    assert_tiers_str(
        r##"
        class Box {
            scale = 3;
            compute = (x) => this.base + x * this.scale;
            constructor(base) {
                this.base = base;
            }
        }
        let sum = 0;
        for (let i = 0; i < 400; i++) {
            const b = new Box(i);
            const fn = b.compute;
            sum += fn(2);
        }
        "explicit:" + sum;
        "##,
        "explicit:82200",
    );
}

#[test]
fn e23_class_field_arrow_inside_outer_method_no_this_leak() {
    // Regression: when a class sits inside a method whose own `\x01this` IS captured,
    // a field arrow `() => this.tag` must capture the INNER instance, never the outer method's `this`.
    assert_tiers_str(
        r##"
        const host = {
            tag: "OUTER",
            run(i) {
                const keepOuter = () => this.tag;
                class Inner {
                    tag = "INNER_" + i;
                    read = () => this.tag;
                }
                const f = new Inner().read;
                return keepOuter() + "|" + f();
            },
        };
        let last = "";
        for (let i = 0; i < 400; i++) {
            last = host.run(i);
        }
        last;
        "##,
        "OUTER|INNER_399",
    );
}

#[test]
fn e24_derived_class_field_arrow_this_default_and_explicit_ctor() {
    assert_tiers_str(
        r##"
        class Base {
            base = 10;
            constructor(a) { this.a = a; }
        }
        class SubDefault extends Base {
            delta = 5;
            read = () => this.base + this.a + this.delta;
        }
        class SubExplicit extends Base {
            delta = 7;
            read = () => this.base + this.a + this.delta + this.extra;
            constructor(a, extra) {
                super(a);
                this.extra = extra;
            }
        }
        let sum = 0;
        for (let i = 0; i < 400; i++) {
            const f1 = new SubDefault(i).read;
            const f2 = new SubExplicit(i, 3).read;
            sum += f1() + f2();
        }
        "derived:" + sum;
        "##,
        "derived:173600",
    );
}

#[test]
fn e25_nested_arrow_and_private_field_in_class_field() {
    assert_tiers_str(
        r##"
        class Vault {
            #pin = 11;
            make = () => () => (k) => this.#pin + k;
            constructor(bump) { this.#pin += bump; }
        }
        let sum = 0;
        for (let i = 0; i < 400; i++) {
            const f = new Vault(i).make;
            sum += f()()(4);
        }
        "vault:" + sum;
        "##,
        "vault:85800",
    );
}

#[test]
fn e26_derived_3level_instance_field_super_prop_direct_and_arrow() {
    // BUG-34: `init_fields` must have `home_proto = B.prototype` so `super.label()`
    // inside B's instance field resolves to A.prototype even when instantiated via `new C()`.
    assert_tiers_str(
        r##"
        class A {
            label() { return "A:" + this.id; }
        }
        class B extends A {
            id = 0;
            direct = super.label();
            deferred = () => super.label();
            constructor(id) {
                super();
                this.id = id;
            }
        }
        class C extends B {
            label() { return "C_WRONG:" + this.id; }
        }
        let last = "";
        for (let i = 0; i < 400; i++) {
            const c = new C(i);
            const f = c.deferred;
            last = c.direct + "|" + f();
        }
        last;
        "##,
        "A:0|A:399",
    );
}

#[test]
fn e27_derived_3level_static_field_and_static_block_super_prop() {
    // BUG-34: static field initializers & static blocks must have `home_proto = Sub`
    // so `super.who()` resolves `get_proto(Sub) === Base` (1 hop, not 2!).
    assert_tiers_str(
        r##"
        let last = "";
        for (let i = 0; i < 400; i++) {
            class Base {
                static who() { return "Base:" + this.tag + ":" + i; }
            }
            class Sub extends Base {
                static tag = "Sub";
                static fDirect = super.who();
                static fArrow = () => super.who();
                static bDirect;
                static bArrow;
                static {
                    this.bDirect = super.who();
                    this.bArrow = () => super.who();
                }
            }
            const fa = Sub.fArrow;
            const ba = Sub.bArrow;
            last = Sub.fDirect + "|" + fa() + "|" + Sub.bDirect + "|" + ba();
        }
        last;
        "##,
        "Base:Sub:399|Base:Sub:399|Base:Sub:399|Base:Sub:399",
    );
}

#[test]
fn e28_non_derived_class_instance_and_static_field_super_prop() {
    assert_tiers_str(
        r##"
        class Plain {
            hasOwn = () => super.hasOwnProperty;
            static bindFn = () => super.bind;
        }
        let ok = 0;
        for (let i = 0; i < 400; i++) {
            const p = new Plain();
            const h = p.hasOwn;
            const b = Plain.bindFn;
            if (h() === Object.prototype.hasOwnProperty && b() === Function.prototype.bind) {
                ok++;
            }
        }
        "plain:" + ok;
        "##,
        "plain:400",
    );
}

#[test]
fn e29_computed_field_key_arrow_captures_outer_this_not_instance() {
    assert_tiers_str(
        r##"
        const maker = {
            prefix: "k_",
            make(i) {
                class Dyn {
                    [(() => this.prefix + i)()] = () => this.val;
                    val = i * 2;
                }
                const inst = new Dyn();
                const fn = inst["k_" + i];
                return fn();
            },
        };
        let sum = 0;
        for (let i = 0; i < 400; i++) {
            sum += maker.make(i);
        }
        "comp:" + sum;
        "##,
        "comp:159600",
    );
}

#[test]
fn e30_class_field_arrow_nested_in_object_array_and_wrapper() {
    assert_tiers_str(
        r##"
        const wrap = (fn) => (x) => fn(x) + 1;
        class Service {
            offset = 10;
            handlers = {
                inc: wrap((x) => this.offset + x),
                list: [(x) => this.offset * 2 + x],
            };
        }
        let sum = 0;
        for (let i = 0; i < 400; i++) {
            const s = new Service();
            const inc = s.handlers.inc;
            const dbl = s.handlers.list[0];
            sum += inc(i) + dbl(i);
        }
        "nested:" + sum;
        "##,
        "nested:172000",
    );
}

//! Comprehensive test suite for `kodra-baseline` (Deegen-style Direct x86-64 Template Baseline JIT).

use kodra_baseline::BaselineJit;
use kodra_diag::JitTier;
use kodra_vm::heap::UpvalueState;
use kodra_vm::{
    JitBackend, JitCompileOutcome, JitFn, SandboxConfig, TerminationReason, Value, Vm,
    JIT_TIER_BASELINE, JIT_TIER_OPT,
};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

struct BaselineTestBackend {
    baseline: BaselineJit,
    baseline_compiles: Arc<AtomicUsize>,
    opt_promotions: Arc<AtomicUsize>,
    promote_to_stub: bool,
}

impl BaselineTestBackend {
    fn new(
        baseline_compiles: Arc<AtomicUsize>,
        opt_promotions: Arc<AtomicUsize>,
        promote_to_stub: bool,
    ) -> Self {
        Self {
            baseline: BaselineJit::new(),
            baseline_compiles,
            opt_promotions,
            promote_to_stub,
        }
    }
}

impl JitBackend for BaselineTestBackend {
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
            self.baseline_compiles.fetch_add(1, Ordering::Relaxed);
        }
        out
    }

    fn compile_chunk_opt(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
        self.opt_promotions.fetch_add(1, Ordering::Relaxed);
        if self.promote_to_stub {
            // Re-emit through baseline as a valid executable Tier-2 target to verify in-place swap.
            match self.baseline.compile_chunk(vm, chunk_idx) {
                JitCompileOutcome::Compiled { func, .. } => JitCompileOutcome::Compiled {
                    func,
                    tier: JitTier::BoxedOpt,
                },
                other => other,
            }
        } else {
            JitCompileOutcome::Ineligible("test_no_opt")
        }
    }
}

fn make_baseline_vm() -> (Vm, Arc<AtomicUsize>, Arc<AtomicUsize>) {
    let bc = Arc::new(AtomicUsize::new(0));
    let op = Arc::new(AtomicUsize::new(0));
    let mut vm = Vm::new();
    vm.jit_threshold = 0; // compile every eligible function to Baseline immediately!
    vm.set_jit_backend(Box::new(BaselineTestBackend::new(
        bc.clone(),
        op.clone(),
        false,
    )));
    (vm, bc, op)
}

fn eval_baseline(src: &str) -> (String, usize) {
    let (mut vm, bc, _) = make_baseline_vm();
    let val = vm.eval(src).unwrap_or_else(|e| panic!("eval failed: {e}"));
    assert_eq!(vm.jit_depth, 0, "jit_depth leaked after eval");
    (vm.val_to_rust_string(val), bc.load(Ordering::Relaxed))
}

#[test]
fn upvalue_state_abi_layout() {
    assert_eq!(std::mem::size_of::<UpvalueState>(), 16);
    let open = UpvalueState::Open(0x1234_5678);
    let open_ptr = &raw const open as *const u8;
    let open_tag = unsafe { open_ptr.read() };
    let open_payload = unsafe { (open_ptr.add(8) as *const u64).read() };
    assert_eq!(open_tag, 0);
    assert_eq!(open_payload, 0x1234_5678);

    let closed = UpvalueState::Closed(Value::from_int(42));
    let closed_ptr = &raw const closed as *const u8;
    let closed_tag = unsafe { closed_ptr.read() };
    let closed_payload = unsafe { (closed_ptr.add(8) as *const u64).read() };
    assert_eq!(closed_tag, 1);
    assert_eq!(closed_payload, Value::from_int(42).bits());
}

#[test]
fn arithmetic_bitwise_and_edge_cases() {
    let (out, compiled) = eval_baseline(
        r#"
        function arith(a, b) {
            const sum = a + b;
            const diff = a - b;
            const prod = a * b;
            const quot = a / b;
            const rem = a % b;
            const pow = 2 ** 10;
            const imm = a + 7;
            let x = a;
            x++;
            x--;
            const neg0 = Object.is(-0, 0 * -1) && Object.is(-0, -(0));
            const ovfAdd = (2147483647 + 1) === 2147483648;
            const ovfSub = (-2147483648 - 1) === -2147483649;
            const ovfMul = (100000 * 100000) === 10000000000;
            const negMin = (-(-2147483648)) === 2147483648;
            const bits = ((a & b) + (a | b) + (a ^ b) + (a << 2) + (a >> 1) + (~a));
            const ushrBig = ((-1) >>> 0) === 4294967295;
            const ushrSmall = (16 >>> 2) === 4;
            const modNeg = Object.is((-4) % 2, -0);
            const tonum = +"42" + (+true);
            const bi = (10n & 6n) + (10n | 6n) + (10n ^ 6n) + (~0n) + (1n << 4n) + (32n >> 2n);
            return [
                sum, diff, prod, quot, rem, pow, imm, x,
                neg0, ovfAdd, ovfSub, ovfMul, negMin,
                bits, ushrBig, ushrSmall, modNeg, tonum, bi.toString()
            ].join("|");
        }
        arith(12, 5);
        arith(12, 5);
    "#,
    );
    assert!(compiled >= 1);
    assert_eq!(
        out,
        "17|7|60|2.4|2|1024|19|12|true|true|true|true|true|67|true|true|true|43|51"
    );
}

#[test]
fn loops_comparisons_and_fused_jumps() {
    let (out, compiled) = eval_baseline(
        r#"
        function runLoops(n) {
            let s = 0;
            for (let i = 0; i < n; i++) s += i;
            let k = n;
            while (k > 0) { s += k; k -= 2; }
            let eq = (1 === 1) && !(1 === 2) && (NaN !== NaN) && ("abc" === "a" + "bc");
            let absEq = (1 == "1") && (null == undefined) && !(null == 0);
            let nullish = (null ?? 10) + (undefined ?? 20) + (0 ?? 99) + ("" ?? "x").length;
            let order = [];
            const a = { valueOf() { order.push("a"); return 2; } };
            const b = { valueOf() { order.push("b"); return 1; } };
            const gtOk = (a > b) && (a >= b) && !(a < b) && !(a <= b);
            const tUndef = typeof definitelyNotDeclaredGlobal999;
            const tNum = typeof s;
            const negTruth = (!0) && (!"") && (!null) && (!undefined) && (!NaN) && !(!{}) && !(!"hi");
            return [s, eq, absEq, nullish, gtOk, order.join(","), tUndef, tNum, negTruth].join("|");
        }
        runLoops(20);
        runLoops(20);
    "#,
    );
    assert!(compiled >= 1);
    assert_eq!(
        out,
        "300|true|true|30|true|a,b,a,b,a,b,a,b|undefined|number|true"
    );
}

#[test]
fn objects_arrays_ics_inline_overflow_and_proto() {
    let (out, compiled) = eval_baseline(
        r#"
        class Box {
            constructor(v) {
                this.a = v; this.b = v + 1; this.c = v + 2;
                this.d = v + 3; this.e = v + 4; this.f = v + 5;
                this.g = v + 6; this.h = v + 7; this.i = v + 8;
            }
            m0() { return this.a + this.i; }
            m1() { return this.b; }
            m2() { return this.c; }
            m3() { return this.d; }
            m4() { return this.e; }
            m5() { return this.f; }
            m6() { return this.g; }
            m7() { return this.h + this.i; }
        }
        function readProp(o) { return o.x + (o.i || 0); }
        function writeProp(o, v) { o.a = v; o.i = v * 2; }
        function testAll() {
            const b1 = new Box(10);
            const b2 = new Box(20);
            let sum = 0;
            for (let k = 0; k < 5; k++) {
                writeProp(b1, 10 + k);
                sum += b1.m0() + b1.m7() + b2.m0();
            }
            // Mutate prototype after IC warm-up — proto_epoch must invalidate cached proto IC!
            const beforeMut = b2.m0();
            Box.prototype.m0 = function() { return 999; };
            const afterMut = b2.m0();

            // 2-way + 3-way polymorphic GetProp
            const p1 = { x: 1, y: 2 };
            const p2 = { y: 2, x: 3 };
            const p3 = { z: 0, y: 2, x: 5 };
            const poly = readProp(p1) + readProp(p2) + readProp(p3) + readProp(p1) + readProp(p2);

            // Arrays: dense GetElem/SetElem/GetLength, holes, spread, delete, in, instanceof
            const arr = [10, 20, 30];
            arr[1] = 25;
            const spreadArr = [1, ...arr, 99];
            const obj = { k1: 1, k2: 2 };
            const obj2 = { ...obj, k3: 3 };
            const delOk = delete obj2.k2;
            const hasK1 = "k1" in obj2;
            const hasK2 = "k2" in obj2;
            const isBox = (b1 instanceof Box) && !(p1 instanceof Box);
            const sparse = [1, , 3];
            const holeUndef = sparse[1] === undefined && sparse.length === 3;
            return [
                sum, beforeMut, afterMut, poly,
                spreadArr.join(","), delOk, hasK1, hasK2, isBox, holeUndef
            ].join("|");
        }
        testAll();
    "#,
    );
    assert!(compiled >= 2);
    assert_eq!(
        out,
        "625|48|999|13|1,10,25,30,99|true|true|false|true|true"
    );
}

#[test]
fn closures_upvalues_captured_locals_and_nfe() {
    let (out, compiled) = eval_baseline(
        r#"
        function makeCounter(start) {
            let count = start;
            function inc(d) { count += d; return count; }
            function get() { return count; }
            return { inc, get };
        }
        function makeLoopClosures() {
            const fns = [];
            for (let i = 0; i < 5; i++) {
                fns.push(() => i * 10);
            }
            return fns.map(f => f()).join(",");
        }
        function nestedUpval(x) {
            let a = x + 1;
            function mid() {
                return () => { a += 5; return a; };
            }
            const f = mid();
            return f() + f();
        }
        function testNfe() {
            const fact = function f(n) {
                return n <= 1 ? 1 : n * f(n - 1);
            };
            return fact(6);
        }
        function testConstErr() {
            const c = 1;
            try { c = 2; return "no"; } catch (e) { return e instanceof TypeError ? "typerr" : "other"; }
        }
        const c = makeCounter(10);
        const r1 = c.inc(3) + c.inc(7) + c.get();
        const r2 = makeLoopClosures();
        const r3 = nestedUpval(10);
        const r4 = testNfe();
        const r5 = testConstErr();
        [r1, r2, r3, r4, r5].join("|");
    "#,
    );
    assert!(compiled >= 4);
    assert_eq!(out, "53|0,10,20,30,40|37|720|typerr");
}

#[test]
fn direct_native_calls_rest_spread_and_depth_limit() {
    let (out, compiled) = eval_baseline(
        r#"
        "use strict";
        function fib(n) {
            if (n <= 1) return n;
            return fib(n - 1) + fib(n - 2);
        }
        function sumRest(first, ...rest) {
            let s = first;
            for (let i = 0; i < rest.length; i++) s += rest[i];
            return s;
        }
        class Pair {
            constructor(a, b) { this.a = a; this.b = b; }
            sum(extra) { return this.a + this.b + extra; }
        }
        function runCalls() {
            const f = fib(12);
            const r = sumRest(10, 1, 2, 3, 4);
            const args = [5, 6, 7];
            const sp = sumRest(...args);
            const pair = new Pair(...[30, 40]);
            const m = pair.sum(5);
            const mSp = pair.sum(...[8]);
            // Class ctor invoked without new must still throw TypeError!
            let ctorErr = false;
            try { Pair(1, 2); } catch (e) { ctorErr = e instanceof TypeError; }
            return [f, r, sp, m, mSp, ctorErr].join("|");
        }
        runCalls();
        runCalls();
    "#,
    );
    assert!(compiled >= 3);
    assert_eq!(out, "144|20|18|75|78|true");

    // Verify sandbox max_call_depth triggers cleanly across direct native Baseline calls
    let (mut vm, _, _) = make_baseline_vm();
    vm.configure_sandbox(SandboxConfig {
        max_call_depth: Some(40),
        ..Default::default()
    });
    let err = vm
        .eval(
            r#"
            "use strict";
            function a(n) { return n <= 0 ? 0 : b(n - 1) + 1; }
            function b(n) { return n <= 0 ? 0 : a(n - 1) + 1; }
            a(100);
        "#,
        )
        .expect_err("expected stack overflow under max_call_depth=40");
    assert_eq!(vm.jit_depth, 0);
    assert!(
        err.message.contains("Maximum call stack"),
        "unexpected error: {}",
        err.message
    );
}

#[test]
fn try_catch_and_uncatchable_sandbox_interrupts() {
    let (out, compiled) = eval_baseline(
        r#"
        function mayThrow(x) {
            if (x < 0) throw "neg:" + x;
            return x * 2;
        }
        function testTryCatch() {
            let res = [];
            for (let i = -2; i <= 2; i++) {
                try {
                    try {
                        res.push(mayThrow(i));
                    } catch (inner) {
                        const cap = () => inner;
                        if (i === -2) throw "rethrow:" + cap();
                        res.push(cap());
                    }
                } catch (outer) {
                    res.push(outer);
                }
            }
            return res.join(",");
        }
        testTryCatch();
        testTryCatch();
    "#,
    );
    assert!(compiled >= 2);
    assert_eq!(out, "rethrow:neg:-2,neg:-1,0,2,4");

    // Fuel exhaustion inside a try/catch baseline loop MUST NOT be caught!
    let (mut vm, bc, _) = make_baseline_vm();
    vm.configure_sandbox(SandboxConfig {
        max_fuel: Some(500),
        ..Default::default()
    });
    let err = vm
        .eval(
            r#"
            function spin() {
                try {
                    let x = 0;
                    while (true) { x++; }
                } catch (e) {
                    return "SWALLOWED";
                }
            }
            spin();
        "#,
        )
        .expect_err("fuel limit must terminate baseline loop");
    assert!(bc.load(Ordering::Relaxed) >= 1);
    assert_eq!(vm.jit_depth, 0);
    assert!(
        matches!(
            err.termination,
            Some(TerminationReason::FuelExhausted { .. })
        ),
        "expected FuelExhausted, got {:?}",
        err.termination
    );
}

#[test]
fn iterators_for_in_classes_and_destructuring() {
    let (out, compiled) = eval_baseline(
        r#"
        function testIter() {
            let closed = 0;
            const iterable = {
                [Symbol.iterator]() {
                    let i = 0;
                    return {
                        next() { return i < 5 ? { value: i++, done: false } : { done: true }; },
                        return() { closed++; return { done: true }; }
                    };
                }
            };
            let acc = 0;
            for (const x of iterable) {
                acc += x;
                if (x === 2) break;
            }
            const keys = [];
            for (const k in { a: 1, b: 2, c: 3 }) keys.push(k);

            const keyName = "dyn";
            const dynObj = { [keyName]: 77 };
            let nullDestrErr = false;
            try { const { a } = null; } catch (e) { nullDestrErr = e instanceof TypeError; }
            return [acc, closed, keys.join(","), dynObj.dyn, nullDestrErr].join("|");
        }
        testIter();
        testIter();
    "#,
    );
    assert!(compiled >= 1);
    assert_eq!(out, "3|1|a,b,c|77|true");
}

#[test]
fn tier1_to_tier2_promotion_and_gc_safepoint() {
    // 1. Verify prologue tier counter promotes hot baseline function to Tier-2 exactly once.
    let bc = Arc::new(AtomicUsize::new(0));
    let op = Arc::new(AtomicUsize::new(0));
    let mut vm = Vm::new();
    vm.jit_threshold = 0;
    vm.set_jit_backend(Box::new(BaselineTestBackend::new(
        bc.clone(),
        op.clone(),
        true,
    )));
    let res = vm
        .eval(
            r#"
            function add1(x) { return x + 1; }
            let total = 0;
            for (let i = 0; i < 200; i++) total += add1(i);
            total
        "#,
        )
        .unwrap();
    assert_eq!(res.as_int(), Some((0..200).map(|i| i + 1).sum()));
    assert_eq!(bc.load(Ordering::Relaxed), 1, "expected 1 baseline compile");
    assert_eq!(
        op.load(Ordering::Relaxed),
        1,
        "expected exactly 1 Tier-1 -> Tier-2 promotion"
    );
    assert!(
        vm.jit_tiers.contains(&JIT_TIER_OPT),
        "promoted chunk must transition to JIT_TIER_OPT"
    );
    let _ = JIT_TIER_BASELINE;

    // 2. Verify GC safepoint runs inside an outermost (`jit_depth == 1`) allocating baseline loop.
    let (mut vm, bc2, _) = make_baseline_vm();
    vm.jit_threshold = 2; // chunk 0 stays interpreted; `allocLoop` compiles on call #2 at jit_depth=1
    vm.gc_threshold = 128;
    let res2 = vm
        .eval(
            r#"
            function allocLoop(n) {
                let last = 0;
                for (let i = 0; i < n; i++) {
                    const tmp = { x: i, y: i + 1 };
                    last = tmp.x + tmp.y;
                }
                return last;
            }
            allocLoop(10);
            allocLoop(2000);
        "#,
        )
        .unwrap();
    assert_eq!(res2.as_int(), Some(1999 + 2000));
    assert_eq!(vm.jit_depth, 0);
    assert!(bc2.load(Ordering::Relaxed) >= 1);
    assert!(
        vm.heap.total_gc_runs >= 1,
        "expected GC to run via baseline loop safepoint (gc_runs={}, alloc_since_gc={}, gc_req={}, baseline_chunks={})",
        vm.heap.total_gc_runs,
        vm.heap.alloc_since_gc,
        vm.gc_requested,
        vm.jit_stats.baseline_chunks
    );
}

#[test]
fn baseline_shape_transition_updates_slot_len_for_gc() {
    // Regression test for R3_acorn & R6_yaml: Baseline inline shape transition (`SetProp`
    // `do_trans`) MUST update `JsObject::slot_len` so GC marks all inline slots, including
    // live strings and nested objects with overflow properties, across repeated GC cycles.
    let (mut vm, bc, _) = make_baseline_vm();
    vm.jit_threshold = 2;
    vm.gc_threshold = 64;
    vm.eval(
        r#"
            function makeOverflow(i) {
                const ov = {};
                ov.a = "a_" + i;
                ov.b = "b_" + i;
                ov.c = "c_" + i;
                ov.d = "d_" + i;
                ov.e = "e_" + i;
                ov.f = "f_" + i;
                ov.g = "g_" + i; // overflow slot 0 (slot 6)
                ov.h = "h_" + i; // overflow slot 1 (slot 7)
                return ov;
            }
            function makeNode(i) {
                const o = {};
                o.name = "node_" + i;
                o.tag = "tag_" + (i % 7);
                o.child = makeOverflow(i);
                return o;
            }
            globalThis.__kept = [];
            for (let i = 0; i < 400; i++) {
                __kept.push(makeNode(i));
            }
        "#,
    )
    .unwrap();
    // Force multiple GC cycles and allocate fresh objects/strings to overwrite any freed slots.
    vm.collect_garbage();
    vm.collect_garbage();
    let res = vm
        .eval(
            r#"
            for (let j = 0; j < 200; j++) {
                let overwrite = { p: "clobber_" + j, q: "clobber2_" + j };
                void overwrite;
            }
            let ok = 0;
            const kG = "g";
            const kName = "name";
            for (let i = 0; i < __kept.length; i++) {
                const n = __kept[i];
                if (
                    n[kName] === "node_" + i &&
                    n.tag === "tag_" + (i % 7) &&
                    n.child.a === "a_" + i &&
                    n.child[kG] === "g_" + i &&
                    n.child.h === "h_" + i
                ) {
                    ok++;
                }
            }
            ok
        "#,
        )
        .unwrap();
    assert_eq!(res.as_int(), Some(400), "all 400 transitioned objects must survive GC");
    assert!(bc.load(Ordering::Relaxed) >= 2, "expected baseline compilation");
    assert!(
        vm.heap.total_gc_runs >= 2,
        "expected multiple GC cycles during transition stress (got {})",
        vm.heap.total_gc_runs
    );
}

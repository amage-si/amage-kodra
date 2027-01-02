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

    fn vm_ic_ptrs(&self) -> kodra_vm::JitBackendVmPtrs {
        kodra_vm::JitBackendVmPtrs {
            baseline_ic_bases_ptr: self.baseline.ic_bases_ptr(),
            ..Default::default()
        }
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

#[test]
fn get_prop_own_meta_unblocked_set_prop_safe_and_accessors() {
    let (out, compiled) = eval_baseline(
        r#"
        "use strict";
        function readZod(o) { return o._zod; }
        function readX(o) { return o.x; }
        function readLazy(o) { return o.lazy; }
        function tryWriteNonWritable(o) {
            try { o._zod = 999; return "wrote"; }
            catch (e) { return e instanceof TypeError ? "typerr" : "other"; }
        }
        function testMeta() {
            const objs = [];
            for (let i = 0; i < 6; i++) {
                const o = { a: i };
                Object.defineProperty(o, "_zod", {
                    value: 40 + i,
                    enumerable: false,
                    writable: false,
                    configurable: true,
                });
                objs.push(o);
            }
            let sum = 0;
            for (let r = 0; r < 20; r++) {
                for (let i = 0; i < objs.length; i++) sum += readZod(objs[i]);
            }
            const writeRes = tryWriteNonWritable(objs[0]);
            const stillVal = objs[0]._zod;

            // Sloppy write to non-writable property must silently not mutate!
            const sloppyWrite = new Function("o", "o._zod = 12345; return o._zod;");
            const afterSloppy = sloppyWrite(objs[1]);

            // Hot-cached own property converted into a getter MUST invoke the getter!
            const target = { x: 10 };
            let beforeGetter = 0;
            for (let i = 0; i < 10; i++) beforeGetter += readX(target);
            let getterCalls = 0;
            Object.defineProperty(target, "x", {
                get() { getterCalls++; return 700 + getterCalls; },
                configurable: true,
            });
            const g1 = readX(target);
            const g2 = readX(target);

            // Lazy getter overwritten by a data property (Zod-style pattern)
            let lazyHits = 0;
            const lazyObj = { tag: 1 };
            Object.defineProperty(lazyObj, "lazy", {
                get() {
                    lazyHits++;
                    Object.defineProperty(this, "lazy", {
                        value: 888,
                        enumerable: false,
                        writable: false,
                        configurable: false,
                    });
                    return 888;
                },
                configurable: true,
            });
            let lazySum = 0;
            for (let i = 0; i < 10; i++) lazySum += readLazy(lazyObj);

            // Non-Plain receivers (Array, Function, Map, Set, RegExp) + special length/name/size
            const arr = [10, 20, 30];
            Object.defineProperty(arr, "meta", { value: 5, enumerable: false });
            function namedFn(a, b) { return a + b; }
            namedFn.extra = 7;
            const mp = new Map([["k", 1], ["k2", 2]]);
            const st = new Set([1, 2, 3]);
            const u8 = new Uint8Array(4);
            function readSpecials(a, f, m, s, t) {
                return a.length + a.meta + f.length + f.name.length + f.extra + m.size + s.size + t.length;
            }
            const sp1 = readSpecials(arr, namedFn, mp, st, u8);
            arr.push(40);
            mp.set("k3", 3);
            const sp2 = readSpecials(arr, namedFn, mp, st, u8);

            return [
                sum, writeRes, stillVal, afterSloppy,
                beforeGetter, g1, g2, getterCalls,
                lazyHits, lazySum, sp1, sp2
            ].join("|");
        }
        testMeta();
    "#,
    );
    assert!(compiled >= 4);
    assert_eq!(
        out,
        "5100|typerr|40|41|100|701|702|2|1|8880|33|35"
    );
}

#[test]
fn megamorphic_get_prop_stub_cache_own_proto_overflow_and_invalidation() {
    let (mut vm, bc, _) = make_baseline_vm();
    vm.eval(
        r#"
        class ProtoBase {
            m0() { return 1; }
            m1() { return 2; }
            m2() { return 3; }
            m3() { return 4; }
            m4() { return 5; }
            m5() { return 6; }
            m6() { return 7; }
            m7() { return 8; } // overflow slot on prototype!
        }
        function readVal(o) { return o.val; }
        function readOv(o) { return o.p7; }
        function callProtoOv(o) { return o.m7(); }

        // 10 distinct shapes (> 4-way PIC!) to force global PropStubCache hits
        const shapes = [
            { val: 1 },
            { a: 0, val: 2 },
            { b: 0, val: 3 },
            { c: 0, val: 4 },
            { d: 0, val: 5 },
            { e: 0, val: 6 },
            { f: 0, val: 7 },
            { g: 0, val: 8 },
            { h: 0, val: 9 },
            { i: 0, val: 10 },
        ];
        // 8 distinct overflow shapes (> 6 inline slots)
        const ovShapes = [];
        for (let k = 0; k < 8; k++) {
            const o = {};
            o["u" + k] = k;
            o.p1 = 1; o.p2 = 2; o.p3 = 3; o.p4 = 4; o.p5 = 5; o.p6 = 6;
            o.p7 = 100 + k;
            ovShapes.push(o);
        }
        // 8 distinct prototype-inheriting shapes
        const protoShapes = [];
        for (let k = 0; k < 8; k++) {
            const o = new ProtoBase();
            o["tag" + k] = k;
            protoShapes.push(o);
        }

        function runMega() {
            let s1 = 0, s2 = 0, s3 = 0;
            for (let r = 0; r < 6; r++) {
                for (let k = 0; k < shapes.length; k++) s1 += readVal(shapes[k]);
                for (let k = 0; k < ovShapes.length; k++) s2 += readOv(ovShapes[k]);
                for (let k = 0; k < protoShapes.length; k++) s3 += callProtoOv(protoShapes[k]);
            }
            return s1 + "|" + s2 + "|" + s3;
        }
        globalThis.__before = runMega();
        // Mutate prototype overflow method — prop_stub_epoch must invalidate PropStubCache!
        ProtoBase.prototype.m7 = function() { return 50; };
        globalThis.__afterMut = runMega();
    "#,
    )
    .unwrap();
    // Force GC (clears prop_stub_cache completely) and re-run to confirm clean re-fill
    vm.collect_garbage();
    let res = vm
        .eval(r#"__before + "||" + __afterMut + "||" + runMega()"#)
        .unwrap();
    assert!(bc.load(Ordering::Relaxed) >= 4);
    assert_eq!(vm.jit_depth, 0);
    assert_eq!(
        vm.val_to_rust_string(res),
        "330|4968|384||330|4968|2400||330|4968|2400"
    );
}

#[test]
fn inline_typeof_all_js_types_and_proxies() {
    let (out, compiled) = eval_baseline(
        r#"
        function typeOfVal(v) { return typeof v; }
        function testTypeof() {
            const bound = (function(x) { return x; }).bind(null);
            const objProxy = new Proxy({}, {});
            const fnProxy = new Proxy(function() {}, {});
            const nestedFnProxy = new Proxy(fnProxy, {});
            class MyCls {}
            const vals = [
                undefined,
                null,
                false,
                true,
                0,
                -42,
                3.14,
                NaN,
                Infinity,
                -0,
                "",
                "hello",
                "x".repeat(40),
                Symbol("s"),
                0n,
                99999999999999999999n,
                {},
                [],
                new Map(),
                new Set(),
                /abc/,
                new Date(),
                new Uint8Array(2),
                function() {},
                Math.abs,
                bound,
                MyCls,
                objProxy,
                fnProxy,
                nestedFnProxy,
            ];
            return vals.map(v => typeOfVal(v)).join(",");
        }
        testTypeof();
        testTypeof();
    "#,
    );
    assert!(compiled >= 2);
    assert_eq!(
        out,
        [
            "undefined", "object", "boolean", "boolean",
            "number", "number", "number", "number", "number", "number",
            "string", "string", "string",
            "symbol", "bigint", "bigint",
            "object", "object", "object", "object", "object", "object", "object",
            "function", "function", "function", "function",
            "object", "function", "function",
        ]
        .join(",")
    );
}

#[test]
fn inline_get_length_arrays_sparse_and_ascii_utf16_strings() {
    let (out, compiled) = eval_baseline(
        r#"
        function lenOf(x) { return x.length; }
        function testLengths() {
            const emptyArr = [];
            const denseArr = [1, 2, 3, 4];
            const emptyStr = "";
            const shortAscii = "hello";
            const len23Ascii = "abcdefghijklmnopqrstuvw";
            const len24Ascii = "2026-01-15T10:30:00.000Z";
            // 24 UTF-8 bytes ending in ASCII 'a' (11 * 2B 'é' + 2B 'aa' = 24B, 13 UTF-16 code units!)
            const len24NonAscii = "éééééééééééaa";
            const emoji = "😀";
            const cjk = "日本語テスト";
            const heapAscii = "a".repeat(64);
            const heapNonAscii = "é".repeat(40);
            const heapEmoji = "😀".repeat(30);

            // Warm heapAscii twice so 1st call populates ascii_flag=1 and 2nd hits inline fast path!
            const h1 = lenOf(heapAscii);
            const h2 = lenOf(heapAscii);

            // Stress Vec<JsStr> reallocation via + and template literals followed immediately by .length
            let dynSum = 0;
            for (let i = 0; i < 4000; i++) {
                const s1 = "pfx_" + i;
                const s2 = `tpl_${i}_${s1}`;
                dynSum += lenOf(s1) + lenOf(s2);
            }

            // Before sparse arrays exist (vm.has_sparse_arrays == 0)
            const beforeSparse = [
                lenOf(emptyArr),
                lenOf(denseArr),
                lenOf(emptyStr),
                lenOf(shortAscii),
                lenOf(len23Ascii),
                lenOf(len24Ascii),
                lenOf(len24NonAscii),
                lenOf(emoji),
                lenOf(cjk),
                h1,
                h2,
                lenOf(heapNonAscii),
                lenOf(heapEmoji),
            ].join(",");

            // Create sparse arrays (empty dense + non-empty dense!) -> flips vm.has_sparse_arrays = 1
            const spEmpty = [];
            spEmpty[5000000] = 1;
            const spMixed = [1, 2];
            spMixed[5000000] = 3;
            const afterSparse = [
                lenOf(spEmpty),
                lenOf(spMixed),
                lenOf(emptyArr),
                lenOf(denseArr),
                lenOf(new Uint8Array(9)),
                lenOf({ length: 77 }),
            ].join(",");

            return beforeSparse + "|" + afterSparse + "|" + (dynSum > 0);
        }
        testLengths();
    "#,
    );
    assert!(compiled >= 2);
    assert_eq!(
        out,
        "0,4,0,5,23,24,13,2,6,64,64,40,60|5000001,5000001,0,4,9,77|true"
    );
}

#[test]
fn safe_sloppy_call_new_function_hot_loop() {
    let (mut vm, bc, _) = make_baseline_vm();
    let res = vm
        .eval(
            r#"
            const validator = new Function("x", "return x.a + 1;");
            function runHot(fn) {
                const obj = { a: 41 };
                let total = 0;
                for (let i = 0; i < 500; i++) {
                    total += fn(obj);
                }
                return total;
            }
            // Warm validator first so it's JIT-compiled, then call via hot loop
            validator({ a: 1 });
            runHot(validator);
        "#,
        )
        .unwrap();
    assert_eq!(res.as_int(), Some(500 * 42));
    assert_eq!(vm.jit_depth, 0);
    assert!(bc.load(Ordering::Relaxed) >= 2);
    assert!(
        vm.jit_entry_flags
            .iter()
            .any(|&f| (f & kodra_vm::JIT_ENTRY_FLAG_SAFE_SLOPPY_CALL) != 0),
        "expected new Function chunk to carry JIT_ENTRY_FLAG_SAFE_SLOPPY_CALL"
    );
}

#[test]
fn inline_instanceof_ic_primitives_shapes_custom_proto_mut_and_gc() {
    let (mut vm, bc, _) = make_baseline_vm();
    vm.eval(
        r#"
        class Base {}
        class Sub extends Base {}
        class Other {}
        class Even {
            static [Symbol.hasInstance](x) {
                return typeof x === "number" && x % 2 === 0;
            }
        }
        function isBase(v) { return v instanceof Base; }
        function isEven(v) { return v instanceof Even; }
        function isDynamic(v, C) { return v instanceof C; }

        const b = new Base();
        const s = new Sub();
        const o = new Other();

        // Warm IC + test primitives, matching/non-matching/subclass shapes
        const prims = [null, undefined, 42, "hi", true, 1n, Symbol()].every(p => !isBase(p));
        let hits = 0;
        for (let i = 0; i < 10; i++) {
            if (isBase(b)) hits++;
            if (isBase(s)) hits++;
            if (!isBase(o)) hits++;
            if (!isBase(123)) hits++;
        }

        // Custom [Symbol.hasInstance]
        const customOk = isEven(4) && !isEven(3) && isEven(100);

        // Proxy LHS must invoke getPrototypeOf trap!
        let trapCalls = 0;
        const pLhs = new Proxy({}, {
            getPrototypeOf() { trapCalls++; return Base.prototype; }
        });
        const proxyOk = isBase(pLhs) && trapCalls === 1;

        // Mutating writable function constructor `.prototype` must invalidate InstanceofIcCell!
        function MutCtor() {}
        function isMut(v) { return v instanceof MutCtor; }
        const mc = new MutCtor();
        const beforeMut = isMut(mc) && isMut(mc);
        MutCtor.prototype = {};
        const afterMut = isMut(mc);

        // Non-callable RHS throws TypeError
        let badRhsErr = false;
        try { isDynamic(b, 123); } catch (e) { badRhsErr = e instanceof TypeError; }

        globalThis.__ioRes = [prims, hits, customOk, proxyOk, beforeMut, afterMut, badRhsErr].join("|");
        globalThis.__b = b;
        globalThis.__isBase = isBase;
    "#,
    )
    .unwrap();
    vm.collect_garbage();
    let res = vm
        .eval(r#"__ioRes + "|" + __isBase(__b) + "|" + __isBase({})"#)
        .unwrap();
    assert!(bc.load(Ordering::Relaxed) >= 3);
    assert_eq!(vm.jit_depth, 0);
    assert_eq!(
        vm.val_to_rust_string(res),
        "true|40|true|true|true|false|true|true|false"
    );
}

#[test]
fn inline_construct_ic_slab_alloc_return_rules_derived_new_target_and_gc() {
    let (mut vm, bc, _) = make_baseline_vm();
    vm.eval(
        r#"
        class Point {
            constructor(x, y) {
                this.x = x;
                this.y = y;
            }
            sum() { return this.x + this.y; }
        }
        function RetPrim(a) {
            this.a = a;
            return 123;
        }
        function RetObj(a) {
            this.a = a;
            return { overridden: a * 10 };
        }
        function ThrowCtor(x) {
            if (x < 0) throw new Error("bad:" + x);
            this.x = x;
        }
        class BaseD {
            constructor(v) { this.v = v; }
        }
        class DerivedD extends BaseD {
            constructor(v) { super(v + 1); this.d = v * 2; }
        }
        function WithNewTarget(x) {
            // Invoke fast-path Point inside a new.target-observing ctor to verify SAVE_NT_OFF!
            const p = new Point(x, 1);
            this.ntOk = (new.target === WithNewTarget);
            this.pSum = p.sum();
        }

        function makeManyPoints(n) {
            let acc = 0;
            const kept = [];
            for (let i = 0; i < n; i++) {
                const p = new Point(i, i + 1);
                acc += p.sum();
                if (i < 5 || i === n - 1) kept.push(p);
            }
            return { acc, kept };
        }

        // Cross > 256 slab refills (320 > 256) so both inline bump-alloc & cold slab refill run!
        const res = makeManyPoints(320);
        const expectedAcc = (320 * 319) + 320; // sum_{i=0..319} (2i + 1) = 320^2 = 102400

        // Return primitive vs return object
        let primOk = true, objOk = true;
        for (let i = 0; i < 6; i++) {
            const rp = new RetPrim(i);
            if (!(rp instanceof RetPrim) || rp.a !== i) primOk = false;
            const ro = new RetObj(i);
            if ((ro instanceof RetObj) || ro.overridden !== i * 10) objOk = false;
        }

        // Constructor throwing must restore jit_depth & current_new_target cleanly
        let caughtMsg = "";
        for (let i = 0; i < 4; i++) new ThrowCtor(i);
        try { new ThrowCtor(-7); } catch (e) { caughtMsg = e.message; }

        // Derived class & new.target preservation
        const dd = new DerivedD(10);
        const derivedOk = (dd instanceof DerivedD) && (dd instanceof BaseD) && dd.v === 11 && dd.d === 20;
        let ntOk = true;
        for (let i = 0; i < 6; i++) {
            const w = new WithNewTarget(i);
            if (!w.ntOk || w.pSum !== i + 1) ntOk = false;
        }

        // Mutating writable function constructor `.prototype` invalidates ConstructIcCell
        function MutPoint(x, y) { this.x = x; this.y = y; }
        function makeOne() { return new MutPoint(3, 4); }
        const pBefore = makeOne();
        const pBefore2 = makeOne();
        MutPoint.prototype = { tag: "v2" };
        const pAfter = makeOne();
        const protoMutOk = (pBefore.tag === undefined) && (pBefore2.tag === undefined)
            && (pAfter.tag === "v2") && (pAfter.x === 3) && (pAfter.y === 4);

        globalThis.__cRes = [
            res.acc === expectedAcc,
            res.kept[0].x === 0 && res.kept[5].y === 320,
            primOk, objOk, caughtMsg, derivedOk, ntOk, protoMutOk
        ].join("|");
        globalThis.__keptPts = res.kept;
    "#,
    )
    .unwrap();
    vm.collect_garbage();
    vm.collect_garbage();
    let res = vm
        .eval(r#"__cRes + "|" + (__keptPts[5].x === 319 && __keptPts[5].y === 320)"#)
        .unwrap();
    assert!(bc.load(Ordering::Relaxed) >= 5);
    assert_eq!(vm.jit_depth, 0);
    assert_eq!(
        vm.val_to_rust_string(res),
        "true|true|true|true|bad:-7|true|true|true|true"
    );
}

#[test]
fn direct_native_push_is_array_regexp_test_spread_and_call_feedback() {
    let (mut vm, bc, _) = make_baseline_vm();
    let res = vm
        .eval(
            r#"
            "use strict";
            function testNativeBuiltins() {
                // 1. Direct Array.prototype.push (1-arg fast path + array-like & frozen fallback)
                const a = [];
                let lastLen = 0;
                for (let i = 0; i < 100; i++) lastLen = a.push(i);
                const arrayLike = { length: 1, 0: "x", push: Array.prototype.push };
                const alLen = arrayLike.push("y");
                const frozen = Object.freeze([1]);
                let frozenErr = false;
                try { frozen.push(2); } catch (e) { frozenErr = e instanceof TypeError; }

                // 2. Direct Array.isArray (CallThis + detached Call + Proxy + revoked Proxy!)
                const isArr = Array.isArray;
                const pArr = new Proxy([1, 2], {});
                const rev = Proxy.revocable([], {});
                rev.revoke();
                let revErr = false;
                try { isArr(rev.proxy); } catch (e) { revErr = e instanceof TypeError; }
                const iaOk = Array.isArray(a) && !Array.isArray({}) && !Array.isArray(42)
                    && isArr(a) && isArr(pArr) && !isArr("hi") && revErr;

                // 3. Direct RegExp.prototype.test (plain, global lastIndex, non-string fallback)
                const re = /^[a-z]+\d+$/;
                let reHits = 0;
                for (let i = 0; i < 20; i++) {
                    if (re.test("item" + i)) reHits++;
                    if (re.test("BAD")) reHits += 1000;
                }
                const gre = /a/g;
                const gSeq = [gre.test("aba"), gre.lastIndex, gre.test("aba"), gre.lastIndex, gre.test("aba"), gre.lastIndex].join(",");
                const nonStrTest = /\d+/.test(12345);

                // 4. NewArray & ObjectSpread fast paths
                const na = [10, 20, 30];
                const sp = { ...{ a: 1, b: 2 }, ...null, ...undefined, ...{ b: 9, c: 3 } };

                return [
                    lastLen, a[99], alLen, arrayLike[1], frozenErr,
                    iaOk, reHits, gSeq, nonStrTest,
                    na.length, sp.a + sp.b + sp.c
                ].join("|");
            }

            // 5. Direct JIT->JIT CallSiteFeedback sampling (both caller & callee pre-compiled!)
            function leaf(v) { return v * 3; }
            class Holder {
                constructor(k) { this.k = k; }
                mul(v) { return this.k * v; }
            }
            // Compile callees first so caller's very first invocation goes straight JIT->JIT!
            leaf(1);
            const h = new Holder(5);
            h.mul(2);
            function hotCaller(obj) {
                let s = 0;
                for (let i = 0; i < 20; i++) {
                    s += leaf(i) + obj.mul(i);
                }
                return s;
            }
            const callSum = hotCaller(h);
            testNativeBuiltins() + "|" + callSum;
        "#,
        )
        .unwrap();
    assert!(bc.load(Ordering::Relaxed) >= 4);
    assert_eq!(vm.jit_depth, 0);
    assert_eq!(
        vm.val_to_rust_string(res),
        "100|99|2|y|true|true|20|true,1,true,3,false,0|true|3|13|1520"
    );
    // Verify hotCaller populated CallSiteFeedback via direct JIT->JIT sampling (capped at 4 samples/site!)
    let hot_caller_idx = vm
        .program
        .chunks
        .iter()
        .position(|c| c.name.map(|a| vm.interner.resolve(a)) == Some("hotCaller"))
        .expect("hotCaller chunk must exist");
    let fb = vm
        .call_feedback
        .get(hot_caller_idx)
        .expect("hotCaller must have recorded CallSiteFeedback");
    assert!(
        fb.len() >= 2,
        "expected CallSiteFeedback for both direct Call (`leaf`) and CallThis (`obj.mul`), got {:?}",
        fb
    );
    assert!(
        fb.iter().all(|s| s.total_hits == 4),
        "expected each hot direct call site to sample exactly 4 times, got {:?}",
        fb
    );
}

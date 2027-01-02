//! Phase-2 test suite for `p2-baseline-gen`:
//! 1. Task 1: `PropStubCache` gated on `cell.shapes[3] != u32::MAX` so cold/mono/poly Baseline
//!    `GetProp` sites always warm BOTH `PropIcCell` Ways 0..3 AND `chunk.prop_ics[ic_idx]`!
//! 2. Task 2: `FLAG_HAS_OWN_META` split soundness (`GET_PROP_KIND_FLAGS_MASK` + per-atom
//!    `may_have_own_accessor` + `SHAPE_ATTR_WRITABLE` / `SHAPE_ATTR_DEFAULT` guards on `SetProp`
//!    and `SetStrElem` ICs even when `FLAG_HAS_OWN_META` is clear!).
//! 3. Task 3: Zero-malloc pooled chained `yield*` generators, aggressive GC rooting, nested
//!    `for..of` isolation, early `break`/`try/finally`/`throw`/monkey-patch soundness, and
//!    nested-JIT `gc_requested` lock-out fix.

use kodra_baseline::{BaselineJit, GEN_STATUS_BAILOUT, GEN_STATUS_RETURN, GEN_STATUS_YIELD};
use kodra_vm::{GenJitFn, JitBackend, JitCompileOutcome, JitFn, Value, Vm};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

struct P2BaselineBackend {
    baseline: BaselineJit,
    compiled_normal: Arc<AtomicUsize>,
    compiled_gens: Arc<AtomicUsize>,
}

impl P2BaselineBackend {
    fn new(compiled_normal: Arc<AtomicUsize>, compiled_gens: Arc<AtomicUsize>) -> Self {
        Self {
            baseline: BaselineJit::new(),
            compiled_normal,
            compiled_gens,
        }
    }
}

impl JitBackend for P2BaselineBackend {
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

fn make_jit_vm() -> (Vm, Arc<AtomicUsize>, Arc<AtomicUsize>) {
    let cn = Arc::new(AtomicUsize::new(0));
    let cg = Arc::new(AtomicUsize::new(0));
    let mut vm = Vm::new();
    vm.jit_threshold = 0;
    vm.missing_stub_enabled = true;
    vm.set_jit_backend(Box::new(P2BaselineBackend::new(cn.clone(), cg.clone())));
    (vm, cn, cg)
}

fn eval_parity(src: &str) -> String {
    let mut ivm = Vm::new();
    ivm.jit_enabled = false;
    let iv = ivm
        .eval(src)
        .unwrap_or_else(|e| panic!("interpreter eval failed: {e}"));
    let iref = ivm.val_to_rust_string(iv);

    let (mut jvm, _, _) = make_jit_vm();
    let jv = jvm
        .eval(src)
        .unwrap_or_else(|e| panic!("JIT eval failed: {e}"));
    assert_eq!(jvm.jit_depth, 0, "jit_depth leaked after eval");
    let jres = jvm.val_to_rust_string(jv);
    assert_eq!(jres, iref, "JIT vs Interpreter mismatch!");
    jres
}

// ============================================================================
// Task 1: PropStubCache must NEVER starve cold/mono/poly PropIcCell or chunk.prop_ics
// ============================================================================

#[test]
fn task1_prop_stub_cache_does_not_starve_baseline_or_chunk_prop_ics() {
    let (mut vm, cn, _) = make_jit_vm();
    let src = r#"
        function warmGlobalStub(arr) {
            let s = 0;
            for (let i = 0; i < arr.length; i++) {
                s += arr[i].val;
            }
            return s;
        }
        function coldMonoReader(o) {
            return o.val + 1;
        }
        function coldPolyReader(o) {
            return o.val * 2;
        }

        const shapes = [
            { val: 1 },
            { a: 1, val: 2 },
            { b: 1, val: 3 },
            { c: 1, val: 4 },
            { d: 1, val: 5 },
            { e: 1, val: 6 },
            { f: 1, val: 7 },
            { g: 1, val: 8 },
        ];
        // Pre-populate global PropStubCache with all 8 shapes for atom `val`!
        let pre = 0;
        for (let r = 0; r < 10; r++) pre += warmGlobalStub(shapes);

        // Now run `coldMonoReader` on 1 shape & `coldPolyReader` on 3 shapes (all ALREADY in PropStubCache!)
        let monoSum = 0;
        for (let r = 0; r < 20; r++) monoSum += coldMonoReader(shapes[0]);

        let polySum = 0;
        for (let r = 0; r < 20; r++) {
            polySum += coldPolyReader(shapes[1]);
            polySum += coldPolyReader(shapes[2]);
            polySum += coldPolyReader(shapes[3]);
        }

        // Now push `coldPolyReader` into megamorphic (5+ shapes -> PropStubCache activates after Way 3 fills)
        let megaSum = 0;
        for (let r = 0; r < 10; r++) {
            for (let i = 0; i < shapes.length; i++) {
                megaSum += coldPolyReader(shapes[i]);
            }
        }
        `${pre}:${monoSum}:${polySum}:${megaSum}`;
    "#;

    let res = vm.eval(src).expect("task1 eval failed");
    assert_eq!(vm.val_to_rust_string(res), "360:40:360:720");
    assert!(cn.load(Ordering::Relaxed) >= 3, "expected Baseline compilation");

    let val_atom = vm.interner.lookup("val").expect("val atom");
    let mono_name = vm.interner.lookup("coldMonoReader");
    let mono_chunk = vm
        .program
        .chunks
        .iter()
        .find(|c| c.name == mono_name)
        .expect("coldMonoReader chunk");
    let mono_ic = mono_chunk
        .prop_ics
        .iter()
        .find(|ic| ic.atom == val_atom)
        .expect("coldMonoReader .val prop_ic");
    assert_ne!(
        mono_ic.state, 0,
        "PropStubCache starved coldMonoReader's chunk.prop_ics (state remained 0)!"
    );
    assert_ne!(
        mono_ic.shape_id,
        u32::MAX,
        "coldMonoReader's chunk.prop_ics did not record shape_id!"
    );

    let poly_name = vm.interner.lookup("coldPolyReader");
    let poly_chunk = vm
        .program
        .chunks
        .iter()
        .find(|c| c.name == poly_name)
        .expect("coldPolyReader chunk");
    let poly_ic = poly_chunk
        .prop_ics
        .iter()
        .find(|ic| ic.atom == val_atom)
        .expect("coldPolyReader .val prop_ic");
    assert_ne!(
        poly_ic.state, 0,
        "PropStubCache starved coldPolyReader's chunk.prop_ics!"
    );
}

// ============================================================================
// Task 2: FLAG_HAS_OWN_META split parity & SHAPE_ATTR_WRITABLE soundness
// ============================================================================

#[test]
fn task2_get_prop_get_elem_own_meta_and_set_ic_non_writable_guard() {
    // Part A: Full JS parity (with FLAG_HAS_OWN_META set normally by Object.defineProperty)
    let out = eval_parity(
        r#"
        function makeObj(v) {
            const o = { rw: v };
            Object.defineProperty(o, "ro", {
                value: v * 10,
                writable: false,
                configurable: false,
                enumerable: true,
            });
            Object.defineProperty(o, "acc", {
                get() { return this.rw + 1; },
                enumerable: true,
                configurable: true,
            });
            return o;
        }
        function readProps(o, kRo, kRw, kAcc) {
            return o.ro + o.rw + o.acc + o[kRo] + o[kRw] + o[kAcc];
        }
        function writeSloppy(o, kRo, kRw, v) {
            o.ro = v;
            o[kRo] = v + 1;
            o.rw = v;
            o[kRw] = v + 2;
            return o.ro * 1000 + o.rw;
        }
        function writeStrictProp(o, v) {
            "use strict";
            o.ro = v;
        }
        function writeStrictElem(o, k, v) {
            "use strict";
            o[k] = v;
        }

        const objs = [makeObj(1), makeObj(2), makeObj(3)];
        let sum = 0;
        let strictErrs = 0;
        for (let i = 0; i < 60; i++) {
            const o = objs[i % 3];
            sum += readProps(o, "ro", "rw", "acc");
            sum += writeSloppy(o, "ro", "rw", 5 + (i % 7));
            try { writeStrictProp(o, 999); } catch (e) { if (e instanceof TypeError) strictErrs++; }
            try { writeStrictElem(o, "ro", 999); } catch (e) { if (e instanceof TypeError) strictErrs++; }
        }
        `${sum}:${strictErrs}:${objs.map(o => o.ro).join(",")}`;
        "#,
    );
    assert!(out.ends_with(":120:10,20,30"), "unexpected output: {out}");

    // Part B: Non-extensible objects must NEVER cache shape transitions on SetProp or SetElem,
    // while GetProp / GetElem still read own properties accurately across hot loops.
    let ne_out = eval_parity(
        r#"
        function addPropSloppy(o, v) { o.extra = v; return o.extra; }
        function addPropStrict(o, v) { "use strict"; o.extra = v; }
        function addElemStrict(o, k, v) { "use strict"; o[k] = v; }

        const open = { a: 1 };
        const closed = Object.preventExtensions({ a: 2 });
        let errs = 0;
        let reads = 0;
        for (let i = 0; i < 40; i++) {
            // Warm with extensible shape first, then hit non-extensible object with identical keys
            const o = { a: i };
            addPropSloppy(o, i);
            const c = Object.preventExtensions({ a: i });
            addPropSloppy(c, i);
            reads += c.a + c["a"] + (c.extra === undefined ? 1 : 1000);
            try { addPropStrict(closed, i); } catch (e) { if (e instanceof TypeError) errs++; }
            try { addElemStrict(closed, "extra", i); } catch (e) { if (e instanceof TypeError) errs++; }
        }
        `${open.a}:${closed.a}:${"extra" in closed}:${errs}:${reads}`;
        "#,
    );
    assert_eq!(ne_out, "1:2:false:80:1600");
}

// ============================================================================
// Task 3: Zero-malloc pooled chained `yield*` + GC rooting + soundness
// ============================================================================

#[test]
fn task3_pooled_yield_star_chains_reduce_allocs_and_survive_aggressive_gc() {
    let pipeline_src = r#"
        class Streamer {
            *leaf(base, n) {
                for (let i = 0; i < n; i++) {
                    yield base + ":" + i;
                }
                return n;
            }
            *mid(idx) {
                const c1 = yield* this.leaf("a" + idx, 3);
                const c2 = yield* this.leaf("b" + idx, 2);
                yield "m" + idx + "=" + (c1 + c2);
                return c1 + c2;
            }
            *top(count) {
                let total = 0;
                for (let i = 0; i < count; i++) {
                    total += yield* this.mid(i);
                }
                return total;
            }
        }
        function run(count) {
            const s = new Streamer();
            let hash = 2166136261 >>> 0;
            let seen = 0;
            for (const tok of s.top(count)) {
                seen++;
                for (let j = 0; j < tok.length; j++) {
                    hash ^= tok.charCodeAt(j);
                    hash = Math.imul(hash, 16777619) >>> 0;
                }
            }
            return `${seen}:${hash}`;
        }
        run(300);
    "#;

    // 1. Standard parity check
    let expected = eval_parity(pipeline_src);

    // 2. Verify pooled `yield*` keeps `generators.len()` tiny across 900+ yielding sub-generators!
    let (mut vm, _, cg) = make_jit_vm();
    // Run once to compile generators, then measure growth over 300 iterations (900 yielding sub-gens!)
    let v1 = vm.eval(pipeline_src).expect("run 1 failed");
    assert_eq!(vm.val_to_rust_string(v1), expected);
    assert!(cg.load(Ordering::Relaxed) >= 3, "expected 3 compiled generators");

    let gens_before = vm.heap.generators.len();
    let v2 = vm.eval("run(300)").expect("run 2 failed");
    assert_eq!(vm.val_to_rust_string(v2), expected);
    let gens_after = vm.heap.generators.len();
    assert!(
        gens_after.saturating_sub(gens_before) <= 16,
        "pooled yield* grew heap.generators by {} (before={gens_before}, after={gens_after}) across 900 yielding sub-generators!",
        gens_after.saturating_sub(gens_before)
    );

    // 3. Aggressive GC stress (`gc_threshold = 64` + explicit GC cycles mid-stream across
    //    both suspended `yield*` frames and recycled pool entries!):
    let (mut gc_vm, _, _) = make_jit_vm();
    gc_vm.gc_threshold = 64;
    let gc_v = gc_vm.eval(pipeline_src).expect("GC stress setup failed");
    assert_eq!(gc_vm.val_to_rust_string(gc_v), expected);
    // Run 8 top-level chunks of `run(30)` + explicit `collect_garbage()` while a 3-deep `yield*`
    // generator is suspended mid-chain so both Minor & Major GCs trace live + pooled frames!
    gc_vm
        .eval(
            r#"
            globalThis.__liveGen = new Streamer().top(25);
            globalThis.__liveSeen = 0;
            globalThis.__liveHash = 2166136261 >>> 0;
            function stepLive(n) {
                for (let k = 0; k < n; k++) {
                    const r = globalThis.__liveGen.next();
                    if (r.done) return true;
                    globalThis.__liveSeen++;
                    const tok = r.value;
                    for (let j = 0; j < tok.length; j++) {
                        globalThis.__liveHash ^= tok.charCodeAt(j);
                        globalThis.__liveHash = Math.imul(globalThis.__liveHash, 16777619) >>> 0;
                    }
                }
                return false;
            }
            "#,
        )
        .expect("liveGen init failed");
    let mut done = false;
    let mut rounds = 0usize;
    while !done && rounds < 200 {
        let d = gc_vm.eval("stepLive(5)").expect("stepLive failed");
        done = d.as_bool() == Some(true);
        // Also run a full pooled `for..of` pipeline between GC cycles!
        if rounds % 4 == 0 {
            let sub = gc_vm.eval("run(25)").expect("interleaved run(25) failed");
            assert!(gc_vm.val_to_rust_string(sub).starts_with("150:"));
        }
        gc_vm.collect_garbage();
        rounds += 1;
    }
    assert!(done, "liveGen did not complete");
    let live_res = gc_vm
        .eval("`${__liveSeen}:${__liveHash}`")
        .expect("live_res failed");
    let expected_25 = eval_parity(&pipeline_src.replace("run(300);", "run(25);"));
    assert_eq!(gc_vm.val_to_rust_string(live_res), expected_25);
    assert!(
        gc_vm.heap.total_gc_runs >= 10,
        "expected >=10 GC cycles during stress test, got {}",
        gc_vm.heap.total_gc_runs
    );
    assert_eq!(gc_vm.jit_depth, 0);
}

#[test]
fn task3_nested_for_of_early_break_throw_finally_and_monkey_patch_soundness() {
    let out = eval_parity(
        r#"
        const log = [];
        function* leaf(id, failAt) {
            try {
                for (let i = 0; i < 4; i++) {
                    if (i === failAt) throw new Error("boom:" + id);
                    yield id * 10 + i;
                }
            } finally {
                log.push("fin:" + id);
            }
        }
        function* outer(n, failId) {
            for (let id = 0; id < n; id++) {
                yield* leaf(id, id === failId ? 2 : -1);
            }
        }
        // Nested 2-stage pipeline (Composer consuming Parser consuming Lexer via nested for..of!)
        function* stage1(k) {
            for (let i = 0; i < k; i++) yield* leaf(i, -1);
        }
        function* stage2(k) {
            let acc = 0;
            for (const x of stage1(k)) {
                acc += x;
                if (acc % 3 === 0) yield acc;
            }
            yield acc;
        }

        // Case 1: nested 2-stage for..of
        const s2 = [];
        for (const v of stage2(5)) s2.push(v);

        // Case 2: early break triggers finally inside inner yield* child
        const early = [];
        for (const v of outer(5, -1)) {
            early.push(v);
            if (early.length === 6) break;
        }

        // Case 3: inner exception propagates out and runs inner finally
        let caught = "";
        const beforeErr = [];
        try {
            for (const v of outer(4, 1)) beforeErr.push(v);
        } catch (e) {
            caught = e.message;
        }

        // Case 4: mid-stream monkey-patch of Generator.prototype.next invalidates fast path & pool
        const GenProto = Object.getPrototypeOf(Object.getPrototypeOf(leaf(0, -1)));
        const origNext = GenProto.next;
        let patchedHits = 0;
        const patchedVals = [];
        for (const v of outer(3, -1)) {
            patchedVals.push(v);
            if (patchedVals.length === 3) {
                GenProto.next = function(arg) {
                    patchedHits++;
                    return origNext.call(this, arg);
                };
            }
        }
        GenProto.next = origNext;

        `${s2.join(",")}|${early.join(",")}|${beforeErr.join(",")}|${caught}|${patchedVals.join(",")}|${patchedHits > 0}|${log.join(";")}`;
        "#,
    );
    assert!(out.contains("|boom:1|"), "expected caught error: {out}");
    assert!(out.contains("|true|"), "expected monkey-patched next to fire: {out}");
}

#[test]
fn task3_gc_requested_nested_jit_stays_native_while_top_level_still_bails() {
    let (mut vm, _, _) = make_jit_vm();
    vm.eval(
        r#"
        function* spinYield(n) {
            let s = 0;
            for (let i = 0; i < n; i++) {
                s += i;
                if ((i & 15) === 15) yield s;
            }
            return s;
        }
        function driveFromOuterJit(n) {
            let sum = 0;
            for (const v of spinYield(n)) sum += v;
            return sum;
        }
        // Warm & compile both functions
        driveFromOuterJit(64);
        "#,
    )
    .expect("setup failed");

    let spin_name = vm.interner.lookup("spinYield");
    let spin_chunk = vm
        .program
        .chunks
        .iter()
        .position(|c| c.name == spin_name)
        .expect("spinYield chunk");
    let fn_addr = unsafe { *vm.jit_gen_entries_ptr.add(spin_chunk) };
    assert_ne!(fn_addr, 0, "spinYield should be compiled to BaselineGenFn");
    let gen_fn: kodra_baseline::BaselineGenFn = unsafe { std::mem::transmute(fn_addr) };

    // 1. At `jit_depth == 1` (top-level generator resume): `gc_requested = 1` MUST still bail out
    //    so `maybe_collect_garbage_safe()` can run once unwinding reaches `jit_depth == 0`.
    let mut regs = [Value::UNDEFINED.bits(); 32];
    regs[0] = Value::from_int(100).bits();
    let mut out_pc = 0u32;
    let mut out_dst = u16::MAX;
    let mut out_status = 0u32;
    vm.jit_depth = 1;
    vm.gc_requested = 1;
    let _ = unsafe {
        gen_fn(
            &mut vm as *mut Vm,
            regs.as_mut_ptr(),
            Value::UNDEFINED.bits(),
            2, // right after initial SuspendStart
            &mut out_pc,
            &mut out_dst,
            &mut out_status,
        )
    };
    vm.jit_depth = 0;
    assert_eq!(
        out_status, GEN_STATUS_BAILOUT,
        "top-level generator (jit_depth <= 1) must still bail out on gc_requested"
    );

    // 2. At `jit_depth == 2` (nested inside an outer JIT caller): `gc_requested = 1` MUST NOT
    //    bail out on loop backedges (since outer JIT frame blocks GC anyway)!
    regs.fill(Value::UNDEFINED.bits());
    regs[0] = Value::from_int(100).bits();
    out_pc = 0;
    out_dst = u16::MAX;
    out_status = 0;
    vm.jit_depth = 2;
    vm.gc_requested = 1;
    let y1 = unsafe {
        gen_fn(
            &mut vm as *mut Vm,
            regs.as_mut_ptr(),
            Value::UNDEFINED.bits(),
            2,
            &mut out_pc,
            &mut out_dst,
            &mut out_status,
        )
    };
    vm.jit_depth = 0;
    vm.gc_requested = 0;
    assert!(
        out_status == GEN_STATUS_YIELD || out_status == GEN_STATUS_RETURN,
        "nested generator (jit_depth == 2) should stay native instead of bailing on gc_requested; got status={out_status}"
    );
    assert_eq!(Value::from_bits(y1).as_int(), Some(120));
}

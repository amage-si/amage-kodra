//! Comprehensive v0.8 Wave-1C test suite for `kodra-baseline`:
//! 1. Inline 2-way `CallIcCell` (monomorphic, bimorphic, megamorphic, GC invalidation,
//!    live Tier-1 -> Tier-2 upgrade pickup, sloppy/strict `this` coercion, 13 direct native
//!    built-ins across `argc = 0, 1, 2` + monkey-patch soundness, `CallSiteFeedback` survival)
//! 2. `Op::NewArray` (`0..=6` fast slab paths + zero-copy reg slice), `Op::CreateClosure`
//!    (0-upvalue arrow/method fast path + zero-clone upvalue capture), `Op::GetLength` (`0xFE`
//!    zero-copy slices), fused `0xC000_0000` `GetProp`/`SetProp`, overflow `SetStrElemIcCell`
//! 3. Direct x86-64 Sync Generator Baseline JIT (`compile_generator_chunk` / `BaselineGenFn`):
//!    in-place `saved_regs` execution, loops, `next(sent_val)`, `this.prop` PICs, nested native
//!    calls, initial yield, `yield*` & `try/catch` bailout+resume, exceptions, backedge GC &
//!    interrupt bailout, `yaml.mjs`-style parser parity, and real `yaml@2.9.1` generator coverage!

use kodra_baseline::{
    BaselineGenCode, BaselineJit, GEN_STATUS_BAILOUT, GEN_STATUS_EXCEPTION, GEN_STATUS_RETURN,
    GEN_STATUS_YIELD,
};
use kodra_bytecode::Op;
use kodra_diag::JitTier;
use kodra_vm::{
    JitBackend, JitCompileOutcome, JitFn, ObjKind, Value, Vm, JIT_EXCEPTION_BITS,
};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

struct V08BaselineBackend {
    baseline: BaselineJit,
    compiled: Arc<AtomicUsize>,
    promote_to_override: Option<(usize, JitFn)>,
    promotions: Arc<AtomicUsize>,
    last_gen: Arc<Mutex<Option<BaselineGenCode>>>,
}

impl V08BaselineBackend {
    fn new(compiled: Arc<AtomicUsize>) -> Self {
        Self {
            baseline: BaselineJit::new(),
            compiled,
            promote_to_override: None,
            promotions: Arc::new(AtomicUsize::new(0)),
            last_gen: Arc::new(Mutex::new(None)),
        }
    }
}

impl JitBackend for V08BaselineBackend {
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
            self.compiled.fetch_add(1, Ordering::Relaxed);
        }
        out
    }

    fn compile_chunk_opt(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
        self.promotions.fetch_add(1, Ordering::Relaxed);
        if let Some((target, func)) = self.promote_to_override {
            if chunk_idx == target {
                return JitCompileOutcome::Compiled {
                    func,
                    tier: JitTier::BoxedOpt,
                };
            }
        }
        let _ = vm;
        JitCompileOutcome::Ineligible("v08_baseline_only_test")
    }

    fn compile_chunk_generator(
        &mut self,
        vm: &Vm,
        chunk_idx: usize,
    ) -> Option<(kodra_vm::GenJitFn, u16)> {
        let code = self.baseline.compile_generator_chunk(vm, chunk_idx).ok()?;
        *self.last_gen.lock().unwrap() = Some(code);
        Some((code.func, code.num_regs))
    }
}

fn make_vm_with_gen() -> (Vm, Arc<AtomicUsize>, Arc<Mutex<Option<BaselineGenCode>>>) {
    let compiled = Arc::new(AtomicUsize::new(0));
    let backend = V08BaselineBackend::new(compiled.clone());
    let last_gen = backend.last_gen.clone();
    let mut vm = Vm::new();
    vm.jit_threshold = 0;
    vm.missing_stub_enabled = true;
    vm.set_jit_backend(Box::new(backend));
    (vm, compiled, last_gen)
}

fn compile_gen_on_vm(
    vm: &mut Vm,
    last_gen: &Mutex<Option<BaselineGenCode>>,
    chunk_idx: usize,
) -> BaselineGenCode {
    let mut backend = vm.detach_jit_backend().expect("jit backend");
    let ok = backend.compile_chunk_generator(vm, chunk_idx).is_some();
    vm.set_jit_backend(backend);
    assert!(ok, "generator chunk {chunk_idx} must compile");
    last_gen.lock().unwrap().take().expect("last_gen populated")
}

fn make_vm() -> (Vm, Arc<AtomicUsize>) {
    let compiled = Arc::new(AtomicUsize::new(0));
    let mut vm = Vm::new();
    vm.jit_threshold = 0;
    vm.missing_stub_enabled = true;
    vm.set_jit_backend(Box::new(V08BaselineBackend::new(compiled.clone())));
    (vm, compiled)
}

fn eval_v08(src: &str) -> (String, usize, Vm) {
    let (mut vm, compiled) = make_vm();
    let val = vm.eval(src).unwrap_or_else(|e| panic!("eval failed: {e}"));
    assert_eq!(vm.jit_depth, 0, "jit_depth leaked");
    let out = vm.val_to_rust_string(val);
    (out, compiled.load(Ordering::Relaxed), vm)
}

// ============================================================================
// 1. Inline 2-Way CallIcCell + Live Tier-2 Pickup + GC + Direct Native Builtins
// ============================================================================

#[test]
fn call_ic_monomorphic_bimorphic_megamorphic_sloppy_and_gc_soundness() {
    let (mut vm, compiled) = make_vm();
    vm.jit_threshold = 2; // chunk 0 stays interpreted so hot functions run at jit_depth == 1
    vm.eval(
        r#"
        function add1(x) { return x + 1; }
        function add2(x) { return x + 2; }
        function add3(x) { return x + 3; }
        function add4(x) { return x + 4; }
        function add5(x) { return x + 5; }

        function callMono(x) { return add1(x); }
        function callBi(f, x) { return f(x); }
        function callMega(fns, x) {
            let s = 0;
            for (let i = 0; i < fns.length; i++) s += fns[i](x);
            return s;
        }

        // Sloppy method reading `this`: must coerce primitives on slow path, hit IC on objects!
        function sloppyThisType() { return typeof this; }
        const sloppyHolder = { m: sloppyThisType };
        function callSloppyMethod(recv) { return recv.m(); }

        // Strict method reading `this`: safe for both primitive and object receivers!
        function strictThisType() { "use strict"; return typeof this; }
        function callStrictDirect(recv, fn) { return fn.call ? recv.f() : 0; }

        // Captured-local argument passing (must NOT read stale stack reg when mutated!)
        function callWithCapturedArg(n) {
            let x = n;
            const bump = () => { x += 10; return x; };
            const r1 = add1(x);
            bump();
            const r2 = add1(x);
            return r1 + r2;
        }

        // Warm up & compile all functions
        for (let i = 0; i < 6; i++) {
            callMono(i);
            callBi(add1, i);
            callBi(add2, i);
            callMega([add1, add2, add3, add4, add5], i);
            callSloppyMethod(sloppyHolder);
            callWithCapturedArg(i);
        }
    "#,
    )
    .unwrap();
    assert!(compiled.load(Ordering::Relaxed) >= 8);

    // Run under aggressive GC to force OID recycling & verify CallIcCell.gc_gen invalidates!
    vm.gc_threshold = 64;
    let gc_before = vm.heap.total_gc_runs;
    let res = vm
        .eval(
            r#"
            function invokeDynamicClosures(rounds) {
                let acc = 0;
                for (let r = 0; r < rounds; r++) {
                    const k = r & 7;
                    // Allocate fresh closures capturing `k` every round so OIDs & uv_ptrs churn across GC!
                    const fnA = (v) => v + k;
                    const fnB = (v) => v + k * 2;
                    acc += callBi(fnA, 10) + callBi(fnB, 10);
                    acc += callMono(k);
                    acc += callMega([add1, add2, add3, add4, add5], k);
                }
                return acc;
            }
            // Warm up invokeDynamicClosures
            invokeDynamicClosures(4);
            const dynSum = invokeDynamicClosures(120);

            // Sloppy method on object vs primitive receiver (Number.prototype.m)
            Number.prototype.m = sloppyThisType;
            const sloppyObj = callSloppyMethod(sloppyHolder);
            const sloppyPrim = callSloppyMethod(42);
            delete Number.prototype.m;

            // Strict method on object vs primitive receiver
            Number.prototype.f = strictThisType;
            const strictObj = callStrictDirect({ f: strictThisType }, strictThisType);
            const strictPrim = callStrictDirect(42, strictThisType);
            delete Number.prototype.f;

            const capRes = callWithCapturedArg(5);
            [dynSum, sloppyObj, sloppyPrim, strictObj, strictPrim, capRes].join("|");
        "#,
        )
        .unwrap();
    assert!(
        vm.heap.total_gc_runs > gc_before,
        "expected GC cycles during CallIcCell stress"
    );
    // Per round r (0..119), k = r & 7 (15 full cycles of 0..7, sum(k) = 28):
    // fnA(10) = 10+k, fnB(10) = 10+2k, callMono(k) = k+1, callMega(k) = 5k+15
    // Total per r = 36 + 9k => sum over 120 rounds = 120*36 + 15*9*28 = 4320 + 3780 = 8100
    assert_eq!(
        vm.val_to_rust_string(res),
        "8100|object|object|object|number|22"
    );
    assert_eq!(vm.jit_depth, 0);

    // Verify CallSiteFeedback was recorded on polymorphic `callBi` for Tier-2 cross-function inlining!
    let call_bi_chunk = vm
        .program
        .chunks
        .iter()
        .position(|c| c.name.is_some_and(|a| vm.interner.resolve(a) == "callBi"))
        .expect("callBi chunk");
    let fb = vm
        .call_feedback
        .get(call_bi_chunk)
        .expect("callBi feedback table");
    assert!(
        fb.iter().any(|site| site.total_hits >= 2 && site.len >= 2),
        "CallIcCell must preserve polymorphic CallSiteFeedback for Tier-2 inlining: {fb:?}"
    );
}

extern "C" fn tier2_sentinel_callee(
    _vm: *mut Vm,
    _this: u64,
    args_ptr: *const u64,
    argc: u32,
) -> u64 {
    let x = if argc > 0 {
        Value::from_bits(unsafe { *args_ptr }).as_int_unchecked()
    } else {
        0
    };
    Value::from_int(x + 1000).bits()
}

#[test]
fn call_ic_picks_up_live_tier1_to_tier2_upgrade_immediately() {
    let compiled = Arc::new(AtomicUsize::new(0));
    let mut vm = Vm::new();
    vm.jit_threshold = 0;
    vm.set_jit_backend(Box::new(V08BaselineBackend::new(compiled.clone())));
    vm.eval(
        r#"
        "use strict";
        function callee(x) { return x + 1; }
        function caller(x) { return callee(x); }
        // Warm up CallIcCell Way 0 on `caller -> callee`!
        let pre = 0;
        for (let i = 0; i < 20; i++) pre += caller(i);
        globalThis.__pre = pre;
    "#,
    )
    .unwrap();
    let pre = vm
        .eval("globalThis.__pre")
        .map(|v| vm.val_to_rust_string(v))
        .unwrap();
    assert_eq!(pre, "210"); // sum_{0..19}(i+1) = 210

    // Simulate live Tier-1 -> Tier-2 upgrade by replacing ONLY `vm.jit_entries[callee_chunk]`
    // WITHOUT touching `total_gc_runs` or `CallIcCell`!
    let callee_chunk = vm
        .program
        .chunks
        .iter()
        .position(|c| c.name.is_some_and(|a| vm.interner.resolve(a) == "callee"))
        .expect("callee chunk");
    vm.jit_entries[callee_chunk] = Some(tier2_sentinel_callee);
    vm.sync_jit_ptrs();

    // The VERY NEXT call from `caller` must hit CallIcCell Way 0 and jump STRAIGHT to Tier-2!
    let post = vm.eval("caller(5)").unwrap();
    assert_eq!(
        vm.val_to_rust_string(post),
        "1005",
        "CallIcCell MUST reload vm.jit_entries_ptr[chunk] live to pick up Tier-2 upgrades!"
    );
}

#[test]
fn call_ic_direct_native_builtins_0_1_2_args_and_monkey_patch() {
    let (out, compiled, _vm) = eval_v08(
        r#"
        function runBuiltins(s, arr, mp, st, rec) {
            // argc == 0: pop, charCodeAt(), slice()
            const c0 = s.charCodeAt();
            const sl0 = s.slice();
            const popped = arr.pop();

            // argc == 1: push, charCodeAt(i), slice(a), indexOf(n), startsWith(p),
            // RegExp.test, RegExp.exec, Map.get, Set.has, Array.isArray, Object.keys, Reflect.ownKeys
            arr.push(popped);
            const c1 = s.charCodeAt(2);
            const sl1 = s.slice(3);
            const io1 = s.indexOf("def");
            const sw1 = s.startsWith("abc");
            const rt = /d.f/.test(s);
            const re = /(b.)(d.)/.exec(s);
            const mg = mp.get("k");
            const sh = st.has("v");
            const ia = Array.isArray(arr);
            const ok = Object.keys(rec).join(",");
            const rk = Reflect.ownKeys(rec).join(",");

            // argc == 2: slice(a,b), indexOf(n,from), startsWith(p,pos)
            const sl2 = s.slice(1, 5);
            const io2 = s.indexOf("c", 1);
            const sw2 = s.startsWith("def", 3);

            // Unbound static calls (!is_method && argc == 1)
            const fKeys = Object.keys;
            const fOwn = Reflect.ownKeys;
            const fIsArr = Array.isArray;
            const unb = fKeys(rec).length + fOwn(rec).length + (fIsArr(arr) ? 1 : 0);

            return [
                c0, sl0, popped, c1, sl1, io1, sw1, rt, re[1] + ":" + re[2],
                mg, sh, ia, ok, rk, sl2, io2, sw2, unb
            ].join("|");
        }
        function testWithMonkeyPatch() {
            const mp = new Map([["k", 77]]);
            const st = new Set(["v"]);
            const rec = { a: 1, b: 2 };
            // Warm up CallIcCell Way 0 on every native builtin site!
            let last = "";
            for (let i = 0; i < 10; i++) {
                last = runBuiltins("abcdef", [10, 20, 30], mp, st, rec);
            }

            // Monkey-patch AFTER CallIcCell is hot -> callee_bits changes -> MUST miss & invoke patch!
            const origCC = String.prototype.charCodeAt;
            const origSl = String.prototype.slice;
            String.prototype.charCodeAt = function(idx) { return 9000 + (idx || 0); };
            String.prototype.slice = function() { return "PATCHED"; };
            const afterPatch = runBuiltins("abcdef", [10, 20, 30], mp, st, rec);
            String.prototype.charCodeAt = origCC;
            String.prototype.slice = origSl;

            // Restore originals -> Way 1 / Way 0 hits fast path again!
            const restored = runBuiltins("abcdef", [10, 20, 30], mp, st, rec);
            return last + " ## " + afterPatch + " ## " + (last === restored);
        }
        testWithMonkeyPatch();
    "#,
    );
    assert!(compiled >= 2);
    let expected_normal =
        "97|abcdef|30|99|def|3|true|true|bc:de|77|true|true|a,b|a,b|bcde|2|true|5";
    let expected_patched =
        "9000|PATCHED|30|9002|PATCHED|3|true|true|bc:de|77|true|true|a,b|a,b|PATCHED|2|true|5";
    assert_eq!(out, format!("{expected_normal} ## {expected_patched} ## true"));
}

// ============================================================================
// 2. NewArray(0..=6) + Arrow CreateClosure + GetLength(0xFE) + Overflow SetElem + Fused PropIC
// ============================================================================

#[test]
fn new_array_small_0_to_6_arrow_closures_slice_len_and_overflow_set_elem() {
    let (mut vm, compiled) = make_vm();
    vm.jit_threshold = 2;
    vm.eval(
        r#"
        function allocStress(n) {
            let total = 0;
            const kept = [];
            for (let i = 0; i < n; i++) {
                const a0 = [];
                const a1 = [i];
                const a2 = [i, i + 1];
                const a3 = [i, i + 1, i + 2];
                const a6 = [i, i + 1, i + 2, i + 3, i + 4, i + 5];
                const a8 = [1, 2, 3, 4, 5, 6, 7, i];
                const fn0 = (x) => x + 1; // 0-upvalue arrow fast path!
                total += a0.length + a1[0] + a2[1] + a3[2] + a6[5] + a8[7] + fn0(i);
                if ((i & 31) === 0) kept.push([a1, a2, a6, fn0]);
            }
            let keepSum = 0;
            for (let j = 0; j < kept.length; j++) {
                const e = kept[j];
                keepSum += e[0][0] + e[1][1] + e[2][5] + e[3](0);
            }
            return total + "|" + keepSum;
        }
        function capturedNewArray(start) {
            let x = start;
            const inc = () => { x += 5; };
            const before = [x, x + 1, x + 2, x + 3];
            inc();
            const after = [x, x + 1, x + 2, x + 3];
            return before.join(",") + "/" + after.join(",");
        }
        function sliceLenAndOverflowSetElem() {
            // 0xFE zero-copy ASCII slice (>= 48B) & UTF-8 slice `.length`
            const bigAscii = "A".repeat(120);
            const sliceAscii = bigAscii.slice(10, 85); // 75B 0xFE slice!
            const bigUtf = "é".repeat(60);
            const sliceUtf = bigUtf.slice(5, 55); // 50 UTF-16 code units, 100B UTF-8!
            const inline24 = "012345678901234567890123";

            // Overflow (> 6 slots) own-property overwrites via BOTH SetProp AND SetElem (SetStrElemIcCell)!
            const o = { p0: 0, p1: 1, p2: 2, p3: 3, p4: 4, p5: 5, p6: 6, p7: 7, p8: 8 };
            const k6 = "p6", k7 = "p7", k8 = "p8";
            let sum = 0;
            for (let i = 0; i < 20; i++) {
                o.p7 = i * 2;
                o[k6] = i * 3;
                o[k8] = i * 4;
                sum += o.p6 + o.p7 + o.p8;
            }
            return [sliceAscii.length, sliceUtf.length, inline24.length, sum].join("|");
        }
        for (let w = 0; w < 6; w++) {
            allocStress(4);
            capturedNewArray(w);
            sliceLenAndOverflowSetElem();
        }
    "#,
    )
    .unwrap();
    assert!(compiled.load(Ordering::Relaxed) >= 3);

    vm.gc_threshold = 96;
    let gc_before = vm.heap.total_gc_runs;
    let out = vm
        .eval(
            r#"
            [allocStress(200), capturedNewArray(10), sliceLenAndOverflowSetElem()].join("::")
        "#,
        )
        .unwrap();
    assert!(
        vm.heap.total_gc_runs > gc_before,
        "expected GC cycles during small-array + arrow-closure stress"
    );
    // allocStress(200): per i: 0 + i + (i+1) + (i+2) + (i+5) + i + (i+1) = 6i + 9
    // sum_{i=0..199}(6i + 9) = 6*(199*200/2) + 9*200 = 119400 + 1800 = 121200
    // kept indices: 0, 32, 64, 96, 128, 160, 192 (7 items, sum_i = 672): per item 3i + 7 => 2016 + 49 = 2065
    // sliceLenAndOverflowSetElem: sum_{i=0..19}(9i) = 9*190 = 1710
    assert_eq!(
        vm.val_to_rust_string(out),
        "121200|2065::10,11,12,13/15,16,17,18::75|50|24|1710"
    );
}

// ============================================================================
// 3. Direct x86-64 Sync Generator Baseline JIT (`compile_generator_chunk`)
// ============================================================================

/// Helper that steps a real `GeneratorData` through a compiled `BaselineGenCode` step-by-step,
/// validating every `out_status` / `out_pc` / `out_dst_reg` contract and maintaining `jit_depth`
/// and `jit_closure_*` invariants exactly as Wave-2 `vm.rs::resume_generator` will!
fn step_gen_native(
    vm: &mut Vm,
    gen_code: BaselineGenCode,
    gen_oid: u32,
    sent_val: Value,
) -> (u32, Value, u32, u16) {
    let gid = vm.heap.objects[gen_oid as usize].extra as usize;
    let (closure_obj, this_bits, resume_pc, yield_dst) = {
        let g = &mut vm.heap.generators[gid];
        if g.saved_regs.len() < gen_code.num_regs as usize {
            g.saved_regs
                .resize(gen_code.num_regs as usize, Value::UNDEFINED);
        }
        (g.closure_obj, g.this_val.bits(), g.pc as u32, g.yield_dst)
    };
    if yield_dst != u16::MAX {
        vm.heap.generators[gid].saved_regs[yield_dst as usize] = sent_val;
    }

    let prev_cobj = vm.jit_closure_obj;
    let prev_uv = vm.jit_closure_uv_ptr;
    let cid = vm.heap.objects[closure_obj as usize].extra as usize;
    vm.jit_closure_obj = closure_obj;
    vm.jit_closure_uv_ptr = vm.heap.closure_headers[cid].uv_ptr;
    vm.pending_exception_bits = 0;
    vm.sync_jit_ptrs();
    vm.jit_depth += 1;

    let regs_ptr = vm.heap.generators[gid].saved_regs.as_mut_ptr() as *mut u64;
    let mut out_pc: u32 = u32::MAX;
    let mut out_dst_reg: u16 = u16::MAX;
    let mut out_status: u32 = u32::MAX;

    let ret_bits = unsafe {
        (gen_code.func)(
            vm as *mut Vm,
            regs_ptr,
            this_bits,
            resume_pc,
            &mut out_pc as *mut u32,
            &mut out_dst_reg as *mut u16,
            &mut out_status as *mut u32,
        )
    };

    vm.jit_depth -= 1;
    vm.jit_closure_obj = prev_cobj;
    vm.jit_closure_uv_ptr = prev_uv;
    vm.sync_jit_ptrs();

    if out_status == GEN_STATUS_YIELD {
        let g = &mut vm.heap.generators[gid];
        g.pc = out_pc as usize;
        g.yield_dst = out_dst_reg;
    } else if out_status == GEN_STATUS_BAILOUT {
        let g = &mut vm.heap.generators[gid];
        g.pc = out_pc as usize;
    }

    (out_status, Value::from_bits(ret_bits), out_pc, out_dst_reg)
}

fn find_chunk(vm: &Vm, name: &str) -> usize {
    vm.program
        .chunks
        .iter()
        .position(|c| c.name.is_some_and(|a| vm.interner.resolve(a) == name))
        .unwrap_or_else(|| panic!("chunk '{name}' not found"))
}

#[test]
fn gen_baseline_loops_sent_values_this_pics_and_interpreter_parity() {
    let src = r#"
        function* rangeSquares(n) {
            let acc = 0;
            for (let i = 0; i < n; i++) {
                const sq = i * i;
                acc += sq;
                const bonus = yield sq;
                if (bonus !== undefined) acc += bonus;
            }
            return acc;
        }
        class Tokenizer {
            constructor(src) {
                this.src = src;
                this.pos = 0;
                this.seen = 0;
            }
            peekCode() {
                return this.src.charCodeAt(this.pos);
            }
            *tokens() {
                while (this.pos < this.src.length) {
                    const ch = this.peekCode();
                    if (ch === 32) {
                        this.pos++;
                        continue;
                    }
                    const start = this.pos;
                    while (this.pos < this.src.length && this.src.charCodeAt(this.pos) !== 32) {
                        this.pos++;
                    }
                    this.seen++;
                    yield this.src.slice(start, this.pos);
                }
                return this.seen;
            }
        }
    "#;

    // 1. Reference interpreter results
    let mut interp_vm = Vm::new();
    interp_vm.jit_enabled = false;
    let ref_range = interp_vm
        .eval(&format!(
            r#"{src}
            const g = rangeSquares(6);
            const out = [];
            let step = g.next();
            let k = 1;
            while (!step.done) {{
                out.push(step.value);
                step = g.next(k * 10);
                k++;
            }}
            out.push("RET:" + step.value);
            out.join(",");
        "#
        ))
        .unwrap();
    let ref_range_str = interp_vm.val_to_rust_string(ref_range);

    let ref_tok = interp_vm
        .eval(
            r#"
            const tz = new Tokenizer("alpha  beta gamma   delta");
            const gt = tz.tokens();
            const toks = [];
            let s = gt.next();
            while (!s.done) { toks.push(s.value); s = gt.next(); }
            toks.push("SEEN:" + s.value);
            toks.join("|");
        "#,
        )
        .unwrap();
    let ref_tok_str = interp_vm.val_to_rust_string(ref_tok);

    // 2. Native BaselineGenFn execution (with Baseline JIT active for nested `peekCode()` too!)
    let (mut vm, _, last_gen) = make_vm_with_gen();
    vm.eval(src).unwrap();

    let rs_chunk = find_chunk(&vm, "rangeSquares");
    let rs_code = compile_gen_on_vm(&mut vm, &last_gen, rs_chunk);
    assert!(!rs_code.has_bailouts);

    let gen_val = vm.eval("rangeSquares(6)").unwrap();
    let gen_oid = gen_val.as_obj_id().unwrap();
    assert_eq!(vm.heap.objects[gen_oid as usize].kind, ObjKind::Generator);
    // Initial start has no prior yield dst
    let gid = vm.heap.objects[gen_oid as usize].extra as usize;
    vm.heap.generators[gid].yield_dst = u16::MAX;

    let mut native_range = Vec::new();
    let mut sent = Value::UNDEFINED;
    let mut k = 1i32;
    loop {
        let (status, val, _pc, _dst) = step_gen_native(&mut vm, rs_code, gen_oid, sent);
        match status {
            GEN_STATUS_YIELD => {
                native_range.push(vm.val_to_rust_string(val));
                sent = Value::from_int(k * 10);
                k += 1;
            }
            GEN_STATUS_RETURN => {
                native_range.push(format!("RET:{}", vm.val_to_rust_string(val)));
                break;
            }
            other => panic!("unexpected generator status: {other}"),
        }
    }
    assert_eq!(native_range.join(","), ref_range_str);
    assert_eq!(ref_range_str, "0,1,4,9,16,25,RET:265");

    // Compile & run Tokenizer.prototype.tokens natively (tests `this.prop` PICs, `this.peekCode()`,
    // `String.prototype.charCodeAt`, `String.prototype.slice`, `GetLength`!)
    let tok_chunk = find_chunk(&vm, "tokens");
    let tok_code = compile_gen_on_vm(&mut vm, &last_gen, tok_chunk);
    let tok_gen = vm
        .eval(r#"new Tokenizer("alpha  beta gamma   delta").tokens()"#)
        .unwrap();
    let tok_oid = tok_gen.as_obj_id().unwrap();
    let tgid = vm.heap.objects[tok_oid as usize].extra as usize;
    vm.heap.generators[tgid].yield_dst = u16::MAX;

    let mut native_toks = Vec::new();
    loop {
        let (status, val, _, _) = step_gen_native(&mut vm, tok_code, tok_oid, Value::UNDEFINED);
        match status {
            GEN_STATUS_YIELD => native_toks.push(vm.val_to_rust_string(val)),
            GEN_STATUS_RETURN => {
                native_toks.push(format!("SEEN:{}", vm.val_to_rust_string(val)));
                break;
            }
            other => panic!("unexpected tokenizer status: {other}"),
        }
    }
    assert_eq!(native_toks.join("|"), ref_tok_str);
    assert_eq!(ref_tok_str, "alpha|beta|gamma|delta|SEEN:4");

    // 3. Test initial yield at `resume_pc == 0` AND out-of-range `resume_pc` bailout!
    let mut regs = vec![Value::from_int(3); rs_code.num_regs as usize];
    let mut out_pc = 0u32;
    let mut out_dst = 0u16;
    let mut out_status = 99u32;
    vm.sync_jit_ptrs();
    vm.jit_depth += 1;
    let init_ret = unsafe {
        (rs_code.func)(
            &mut vm as *mut Vm,
            regs.as_mut_ptr() as *mut u64,
            Value::UNDEFINED.bits(),
            0, // resume_pc == 0 hits Op::Yield(flags=1)!
            &mut out_pc,
            &mut out_dst,
            &mut out_status,
        )
    };
    assert_eq!(out_status, GEN_STATUS_YIELD);
    assert_eq!(out_dst, u16::MAX);
    assert_eq!(init_ret, Value::UNDEFINED.bits());
    assert!(out_pc >= 1);

    // Out-of-range resume_pc >= code_len -> clean bailout!
    let oob_pc = rs_code.code_len + 5;
    let _ = unsafe {
        (rs_code.func)(
            &mut vm as *mut Vm,
            regs.as_mut_ptr() as *mut u64,
            Value::UNDEFINED.bits(),
            oob_pc,
            &mut out_pc,
            &mut out_dst,
            &mut out_status,
        )
    };
    vm.jit_depth -= 1;
    assert_eq!(out_status, GEN_STATUS_BAILOUT);
    assert_eq!(out_pc, oob_pc);
    assert_eq!(out_dst, u16::MAX);
    assert_eq!(vm.jit_depth, 0);
}

#[test]
fn gen_baseline_yield_star_and_try_catch_bailout_and_resume() {
    let (mut vm, _, last_gen) = make_vm_with_gen();
    vm.eval(
        r#"
        function* sub() {
            yield 10;
            yield 20;
            return 30;
        }
        function* outerWithYieldStar(seed) {
            let acc = seed;
            acc += 1;
            yield acc;
            const subRet = yield* sub();
            acc += subRet;
            yield acc;
            return acc * 2;
        }
        function* withTryCatch(x) {
            yield x;
            let v = 0;
            try { v = x + 5; } catch (e) { v = -1; }
            yield v;
            return v * 3;
        }
    "#,
    )
    .unwrap();

    let ys_chunk = find_chunk(&vm, "outerWithYieldStar");
    let ys_code = compile_gen_on_vm(&mut vm, &last_gen, ys_chunk);
    assert!(ys_code.has_bailouts);

    let gval = vm.eval("outerWithYieldStar(100)").unwrap();
    let goid = gval.as_obj_id().unwrap();
    let gid = vm.heap.objects[goid as usize].extra as usize;
    vm.heap.generators[gid].yield_dst = u16::MAX;

    // Step 1: runs `acc = 100 + 1; yield 101` natively!
    let (st1, v1, _, _) = step_gen_native(&mut vm, ys_code, goid, Value::UNDEFINED);
    assert_eq!(st1, GEN_STATUS_YIELD);
    assert_eq!(vm.val_to_rust_string(v1), "101");

    // Step 2: executes `sub()` natively, then hits `Op::YieldStar` and cleanly bails out!
    let (st2, _, bail_pc, bail_dst) = step_gen_native(&mut vm, ys_code, goid, Value::UNDEFINED);
    assert_eq!(st2, GEN_STATUS_BAILOUT);
    assert_eq!(bail_dst, u16::MAX);
    let bail_ins = vm.program.chunks[ys_chunk].code[bail_pc as usize];
    assert_eq!(
        bail_ins.op,
        Op::YieldStar,
        "must bail out at the exact Op::YieldStar PC"
    );

    // Simulate interpreter completing `yield* sub()` (writing return value `30` to `ins.dst`
    // and advancing `g.pc = bail_pc + 1`)!
    {
        let g = &mut vm.heap.generators[gid];
        g.saved_regs[bail_ins.dst as usize] = Value::from_int(30);
        g.pc = (bail_pc + 1) as usize;
        g.yield_dst = u16::MAX;
    }

    // Step 3: resumes NATIVELY right after `yield*`, computes `acc = 101 + 30 = 131`, yields `131`!
    let (st3, v3, _, _) = step_gen_native(&mut vm, ys_code, goid, Value::UNDEFINED);
    assert_eq!(st3, GEN_STATUS_YIELD);
    assert_eq!(vm.val_to_rust_string(v3), "131");

    // Step 4: returns `131 * 2 = 262` natively!
    let (st4, v4, _, _) = step_gen_native(&mut vm, ys_code, goid, Value::UNDEFINED);
    assert_eq!(st4, GEN_STATUS_RETURN);
    assert_eq!(vm.val_to_rust_string(v4), "262");

    // Verify `try/catch` generator compiles & bails out cleanly at `Op::PushHandler`!
    let tc_chunk = find_chunk(&vm, "withTryCatch");
    let tc_code = compile_gen_on_vm(&mut vm, &last_gen, tc_chunk);
    assert!(tc_code.has_bailouts);

    let tval = vm.eval("withTryCatch(7)").unwrap();
    let toid = tval.as_obj_id().unwrap();
    let tgid = vm.heap.objects[toid as usize].extra as usize;
    vm.heap.generators[tgid].yield_dst = u16::MAX;

    let (ts1, tv1, _, _) = step_gen_native(&mut vm, tc_code, toid, Value::UNDEFINED);
    assert_eq!(ts1, GEN_STATUS_YIELD);
    assert_eq!(vm.val_to_rust_string(tv1), "7");

    let (ts2, _, tbail_pc, _) = step_gen_native(&mut vm, tc_code, toid, Value::UNDEFINED);
    assert_eq!(ts2, GEN_STATUS_BAILOUT);
    assert_eq!(
        vm.program.chunks[tc_chunk].code[tbail_pc as usize].op,
        Op::PushHandler
    );
}

#[test]
fn gen_baseline_exceptions_and_backedge_gc_interrupt_bailout() {
    let (mut vm, _, last_gen) = make_vm_with_gen();
    vm.eval(
        r#"
        function throwHelper(x) {
            if (x < 0) throw "neg:" + x;
            return x * 2;
        }
        function* mayThrowGen(x) {
            yield x;
            if (x === 0) throw "zero_boom";
            const r = throwHelper(x);
            return r;
        }
        function* sumLoopGen(n) {
            let s = 0;
            for (let i = 1; i <= n; i++) s += i;
            yield s;
            return s * 2;
        }
        // Warm up throwHelper so BaselineGenFn calls it via direct CallIcCell!
        for (let i = 1; i <= 5; i++) throwHelper(i);
    "#,
    )
    .unwrap();

    let mt_chunk = find_chunk(&vm, "mayThrowGen");
    let mt_code = compile_gen_on_vm(&mut vm, &last_gen, mt_chunk);

    // 1. Direct `Op::Throw` inside generator
    let g0 = vm.eval("mayThrowGen(0)").unwrap().as_obj_id().unwrap();
    let gid0 = vm.heap.objects[g0 as usize].extra as usize;
    vm.heap.generators[gid0].yield_dst = u16::MAX;
    let (s1, v1, _, _) = step_gen_native(&mut vm, mt_code, g0, Value::UNDEFINED);
    assert_eq!(s1, GEN_STATUS_YIELD);
    assert_eq!(vm.val_to_rust_string(v1), "0");

    let (s2, v2, _, _) = step_gen_native(&mut vm, mt_code, g0, Value::UNDEFINED);
    assert_eq!(s2, GEN_STATUS_EXCEPTION);
    assert_eq!(v2.bits(), JIT_EXCEPTION_BITS);
    let exc0 = Value::from_bits(vm.pending_exception_bits);
    assert_eq!(vm.val_to_rust_string(exc0), "zero_boom");
    vm.pending_exception_bits = 0;
    assert_eq!(vm.jit_depth, 0);

    // 2. Exception thrown from nested direct-called Baseline function
    let gneg = vm.eval("mayThrowGen(-9)").unwrap().as_obj_id().unwrap();
    let gidn = vm.heap.objects[gneg as usize].extra as usize;
    vm.heap.generators[gidn].yield_dst = u16::MAX;
    let (sn1, _, _, _) = step_gen_native(&mut vm, mt_code, gneg, Value::UNDEFINED);
    assert_eq!(sn1, GEN_STATUS_YIELD);
    let (sn2, vn2, _, _) = step_gen_native(&mut vm, mt_code, gneg, Value::UNDEFINED);
    assert_eq!(sn2, GEN_STATUS_EXCEPTION);
    assert_eq!(vn2.bits(), JIT_EXCEPTION_BITS);
    let excn = Value::from_bits(vm.pending_exception_bits);
    assert_eq!(vm.val_to_rust_string(excn), "neg:-9");
    vm.pending_exception_bits = 0;
    assert_eq!(vm.jit_depth, 0);

    // 3. Backedge `gc_requested` bailout -> clear flag -> resume at exact `target_pc` -> exact sum!
    let sl_chunk = find_chunk(&vm, "sumLoopGen");
    let sl_code = compile_gen_on_vm(&mut vm, &last_gen, sl_chunk);
    let gl = vm.eval("sumLoopGen(100)").unwrap().as_obj_id().unwrap();
    let gidl = vm.heap.objects[gl as usize].extra as usize;
    vm.heap.generators[gidl].yield_dst = u16::MAX;

    vm.gc_requested = 1;
    let (sb, _, bail_pc, _) = step_gen_native(&mut vm, sl_code, gl, Value::UNDEFINED);
    assert_eq!(
        sb, GEN_STATUS_BAILOUT,
        "backedge must bail out cleanly when gc_requested == 1"
    );
    assert!(bail_pc < sl_code.code_len);

    // Clear `gc_requested`, resume at `bail_pc` (already stored in `g.pc`!), finish natively!
    vm.gc_requested = 0;
    let (sy, vy, _, _) = step_gen_native(&mut vm, sl_code, gl, Value::UNDEFINED);
    assert_eq!(sy, GEN_STATUS_YIELD);
    assert_eq!(vm.val_to_rust_string(vy), "5050");
    let (sr, vr, _, _) = step_gen_native(&mut vm, sl_code, gl, Value::UNDEFINED);
    assert_eq!(sr, GEN_STATUS_RETURN);
    assert_eq!(vm.val_to_rust_string(vr), "10100");

    // 4. Backedge sandbox interrupts:
    //    - `INTERRUPT_BUDGET_WATCH` (active budget with remaining quota) runs natively without bailing out
    //    - `INTERRUPT_CANCELLED` (hard sandbox stop) terminates immediately with `GEN_STATUS_EXCEPTION`
    let gl2 = vm.eval("sumLoopGen(100)").unwrap().as_obj_id().unwrap();
    let gidl2 = vm.heap.objects[gl2 as usize].extra as usize;
    vm.heap.generators[gidl2].yield_dst = u16::MAX;
    unsafe {
        (*vm.interrupt_word_ptr).store(kodra_vm::INTERRUPT_BUDGET_WATCH, Ordering::Relaxed);
    }
    let (sy2, vy2, _, _) = step_gen_native(&mut vm, sl_code, gl2, Value::UNDEFINED);
    unsafe {
        (*vm.interrupt_word_ptr).store(kodra_vm::INTERRUPT_NONE, Ordering::Relaxed);
    }
    assert_eq!(
        sy2, GEN_STATUS_YIELD,
        "INTERRUPT_BUDGET_WATCH within budget must stay in native generator JIT"
    );
    assert_eq!(vm.val_to_rust_string(vy2), "5050");

    let gl3 = vm.eval("sumLoopGen(100)").unwrap().as_obj_id().unwrap();
    let gidl3 = vm.heap.objects[gl3 as usize].extra as usize;
    vm.heap.generators[gidl3].yield_dst = u16::MAX;
    unsafe {
        (*vm.interrupt_word_ptr).store(kodra_vm::INTERRUPT_CANCELLED, Ordering::Relaxed);
    }
    let (sc, vc, _, _) = step_gen_native(&mut vm, sl_code, gl3, Value::UNDEFINED);
    unsafe {
        (*vm.interrupt_word_ptr).store(kodra_vm::INTERRUPT_NONE, Ordering::Relaxed);
    }
    assert_eq!(
        sc, GEN_STATUS_EXCEPTION,
        "backedge must abort with GEN_STATUS_EXCEPTION when INTERRUPT_CANCELLED is set"
    );
    assert_eq!(vc.bits(), JIT_EXCEPTION_BITS);
    assert_ne!(vm.pending_exception_bits, 0);
    vm.pending_exception_bits = 0;
}

#[test]
fn gen_baseline_yaml_style_state_machine_and_real_yaml_mjs_coverage() {
    // Part A: Realistic `yaml.mjs`-style parser generator (`*parse` + `for..of` + `this.type` switch + `NewObjectLiteral`)
    let parser_src = r##"
        class MiniYamlParser {
            constructor() {
                this.stack = [];
                this.type = "";
                this.source = "";
                this.offset = 0;
            }
            makeToken(kind, text) {
                return { type: kind, text, offset: this.offset };
            }
            *parseLines(lines) {
                for (const line of lines) {
                    this.offset += line.length;
                    if (line.startsWith("#")) continue;
                    const colon = line.indexOf(":");
                    if (colon !== -1) {
                        const k = line.slice(0, colon);
                        const v = line.slice(colon + 1);
                        const node = this.makeToken("pair", k + "=" + v);
                        this.stack.push(node);
                        yield node;
                    } else if (line.startsWith("-")) {
                        const node = this.makeToken("seq", line.slice(1));
                        this.stack.push(node);
                        yield node;
                    }
                }
                return this.stack.length;
            }
        }
    "##;
    let lines_js = r##"["# header", "apiVersion:v1", "kind:Deployment", "-engine", "-worker", "replicas:4"]"##;

    let mut interp_vm = Vm::new();
    interp_vm.jit_enabled = false;
    let ref_val = interp_vm
        .eval(&format!(
            r#"{parser_src}
            const p = new MiniYamlParser();
            const out = [];
            const g = p.parseLines({lines_js});
            let s = g.next();
            while (!s.done) {{
                out.push(s.value.type + ":" + s.value.text + "@" + s.value.offset);
                s = g.next();
            }}
            out.push("COUNT:" + s.value);
            out.join("|");
        "#
        ))
        .unwrap();
    let ref_str = interp_vm.val_to_rust_string(ref_val);

    let (mut vm, _, last_gen) = make_vm_with_gen();
    vm.eval(parser_src).unwrap();
    let pl_chunk = find_chunk(&vm, "parseLines");
    let pl_code = compile_gen_on_vm(&mut vm, &last_gen, pl_chunk);
    assert!(!pl_code.has_bailouts);

    let gval = vm
        .eval(&format!("new MiniYamlParser().parseLines({lines_js})"))
        .unwrap();
    let goid = gval.as_obj_id().unwrap();
    let gid = vm.heap.objects[goid as usize].extra as usize;
    vm.heap.generators[gid].yield_dst = u16::MAX;

    let mut native_out = Vec::new();
    loop {
        let (st, val, _, _) = step_gen_native(&mut vm, pl_code, goid, Value::UNDEFINED);
        match st {
            GEN_STATUS_YIELD => {
                let oid = val.as_obj_id().expect("yielded token object");
                let t = vm
                    .heap
                    .get_own_prop(oid, vm.interner.intern("type"))
                    .unwrap();
                let x = vm
                    .heap
                    .get_own_prop(oid, vm.interner.intern("text"))
                    .unwrap();
                let o = vm
                    .heap
                    .get_own_prop(oid, vm.interner.intern("offset"))
                    .unwrap();
                native_out.push(format!(
                    "{}:{}@{}",
                    vm.val_to_rust_string(t),
                    vm.val_to_rust_string(x),
                    vm.val_to_rust_string(o)
                ));
            }
            GEN_STATUS_RETURN => {
                native_out.push(format!("COUNT:{}", vm.val_to_rust_string(val)));
                break;
            }
            other => panic!("unexpected parser status: {other}"),
        }
    }
    assert_eq!(native_out.join("|"), ref_str);

    // Part B: Compile ALL real sync generator chunks in unmodified `yaml@2.9.1` (`benchmarks/realworld/vendor/yaml.mjs`)!
    let yaml_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/realworld/vendor/yaml.mjs");
    if yaml_path.exists() {
        let yaml_src = std::fs::read_to_string(&yaml_path).expect("read yaml.mjs");
        // Strip ESM `export{...};` tail so it parses as a script for chunk inspection
        let script_src = if let Some(idx) = yaml_src.rfind("export{") {
            &yaml_src[..idx]
        } else {
            &yaml_src
        };
        let mut yaml_vm = Vm::new();
        yaml_vm.jit_enabled = false;
        yaml_vm.eval(script_src).expect("load yaml.mjs");

        let mut yjit = BaselineJit::new();
        let mut total_sync_gens = 0usize;
        let mut compiled_sync_gens = 0usize;
        let mut with_bailouts = 0usize;
        let mut rejected: Vec<(String, &'static str)> = Vec::new();
        for (idx, ch) in yaml_vm.program.chunks.iter().enumerate() {
            if ch.is_generator && !ch.is_async {
                total_sync_gens += 1;
                match yjit.compile_generator_chunk(&yaml_vm, idx) {
                    Ok(code) => {
                        compiled_sync_gens += 1;
                        if code.has_bailouts {
                            with_bailouts += 1;
                        }
                    }
                    Err(reason) => {
                        let name = ch
                            .name
                            .map(|a| yaml_vm.interner.resolve(a).to_string())
                            .unwrap_or_else(|| format!("chunk_{idx}"));
                        rejected.push((name, reason));
                    }
                }
            }
        }
        println!(
            "yaml.mjs sync generators compiled: {compiled_sync_gens}/{total_sync_gens} (with_bailouts={with_bailouts}, rejected={rejected:?})"
        );
        assert!(
            total_sync_gens >= 25,
            "expected yaml.mjs to contain >= 25 sync generator chunks, found {total_sync_gens}"
        );
        assert!(
            compiled_sync_gens * 100 >= total_sync_gens * 90,
            "expected >= 90% of yaml.mjs sync generators to compile natively, got {compiled_sync_gens}/{total_sync_gens} (rejected: {rejected:?})"
        );
    }
}

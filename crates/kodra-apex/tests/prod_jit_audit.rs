//! Production JIT Soundness & Performance Audit Suite (`kodra-apex` LoopCompiler):
//! 1. `[P0-1]` `ta_hoist_slots` UAF prevention across getter `ab.transfer()` & `valueOf()` array shrink/GC
//! 2. `[P1-7]` Minor GC `str_id` recycle poisoning prevention in `LoopInIcCell`
//! 3. `[P2-5]` `SieveKernel` + hoisted/non-hoisted `SetElem` soundness with `Array.prototype` numeric setters
//! 4. `[4A]` Overflow-slot pointer caching in `CseSlot` on 36-field Acorn-like class objects across
//!    branches, shape transitions, `delete`, getters, and polymorphic fallbacks
//! 5. `[4B+4C]` Cold `Op::Throw` inside 60–88 op v1.0 micro-inlined callees + upvalue-capturing `Op::Construct`

#![cfg(all(target_arch = "x86_64", unix))]

use kodra_apex::bb_cse::{analyze_chunk_cse_slots, compute_jump_targets, CseSlotOp, KnownSlotKind};
use kodra_apex::loop_compiler::LoopCompilerState;
use kodra_apex::micro_inline::{
    is_callee_inlineable_with_closed_upvalues, plan_caller_inlines_with_config, InlinePlanConfig,
    MAX_INLINE_CALLEE_OPS_V10,
};
use kodra_apex::ApexBackend;
use kodra_baseline::exec_mem::ExecMem;
use kodra_vm::{
    JitBackend, JitCmp2Fn, JitCompileOutcome, JitFn, JitFn1, JitOsrFn, Value, Vm,
};

/// Self-contained `JitBackend` backed exclusively by `LoopCompilerState` so tests exercise
/// `loop_compiler` directly without falling back to Baseline or Interpreter.
///
/// Drop order invariant: `exec_mem` declared BEFORE `state`.
struct LoopOnlyBackend {
    exec_mem: ExecMem,
    state: LoopCompilerState,
}

impl LoopOnlyBackend {
    fn new() -> Self {
        Self {
            exec_mem: ExecMem::new(),
            state: LoopCompilerState::new(),
        }
    }
}

impl JitBackend for LoopOnlyBackend {
    fn supports_baseline(&self) -> bool {
        true
    }

    fn compile_chunk(&mut self, vm: &Vm, chunk_idx: usize) -> Option<JitFn> {
        match self.compile_chunk_detailed(vm, chunk_idx) {
            JitCompileOutcome::Compiled { func, .. } => Some(func),
            _ => None,
        }
    }

    fn compile_chunk_baseline(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
        self.state.compile_chunk(&mut self.exec_mem, vm, chunk_idx)
    }

    fn compile_chunk_detailed(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
        self.state.compile_chunk(&mut self.exec_mem, vm, chunk_idx)
    }

    fn compile_chunk_opt(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
        self.state.compile_chunk(&mut self.exec_mem, vm, chunk_idx)
    }

    fn take_last_fast_entries(&mut self) -> (Option<JitFn1>, Option<JitCmp2Fn>) {
        self.state.take_last_fast_entries()
    }

    fn compile_chunk_osr(
        &mut self,
        vm: &Vm,
        chunk_idx: usize,
        osr_pc: usize,
    ) -> Option<JitOsrFn> {
        self.state
            .compile_chunk_osr(&mut self.exec_mem, vm, chunk_idx, osr_pc)
    }

    fn take_last_osr_entry(&mut self) -> Option<(JitFn, Option<JitFn1>, Option<JitCmp2Fn>)> {
        self.state.take_last_osr_entry()
    }

    fn take_last_compiled_osr(&mut self) -> Option<JitOsrFn> {
        self.state.take_last_compiled_osr()
    }

    fn vm_ic_ptrs(&self) -> kodra_vm::JitBackendVmPtrs {
        let (p_set, p_str, p_set_str) = self.state.stub_ptrs();
        kodra_vm::JitBackendVmPtrs {
            loop_ic_bases_ptr: self.state.ic_bases_ptr(),
            set_prop_stub_ptr: p_set,
            str_elem_stub_ptr: p_str,
            set_str_elem_stub_ptr: p_set_str,
            ..kodra_vm::JitBackendVmPtrs::default()
        }
    }
}

fn find_chunk(vm: &Vm, name: &str) -> usize {
    vm.program
        .chunks
        .iter()
        .enumerate()
        .rev()
        .find(|(_, c)| c.name.is_some_and(|a| vm.interner.resolve(a) == name))
        .map(|(i, _)| i)
        .unwrap_or_else(|| panic!("chunk `{name}` not found"))
}

fn eval_interp(src: &str) -> String {
    let mut vm = Vm::new();
    vm.jit_enabled = false;
    let v = vm.eval(src).expect("interpreter eval failed");
    vm.val_to_rust_string(v)
}

fn eval_loop_only(src: &str) -> String {
    let mut vm = Vm::new();
    vm.set_jit_backend(Box::new(LoopOnlyBackend::new()));
    let v = vm.eval(src).expect("LoopOnlyBackend eval failed");
    vm.val_to_rust_string(v)
}

fn eval_apex(src: &str) -> String {
    let mut vm = Vm::new();
    vm.set_jit_backend(Box::new(ApexBackend::new()));
    let v = vm.eval(src).expect("ApexBackend eval failed");
    vm.val_to_rust_string(v)
}

fn assert_full_parity(src: &str, label: &str) {
    let expected = eval_interp(src);
    let loop_res = eval_loop_only(src);
    let apex_res = eval_apex(src);
    assert_eq!(
        loop_res, expected,
        "{label}: LoopOnlyBackend diverged from Interpreter"
    );
    assert_eq!(
        apex_res, expected,
        "{label}: ApexBackend diverged from Interpreter"
    );
}

// ============================================================================
// 1. [P0-1] `ta_hoist_slots` UAF Prevention (getter `ab.transfer()` + `valueOf()` shrink/GC)
// ============================================================================

#[test]
fn test_ta_hoist_uaf_getter_transfer_and_array_shrink() {
    let src = r#"
        // Case A: Call-free loop hoisting `Uint8Array` while `GetProp` slow path invokes a
        // getter that detaches the backing `ArrayBuffer` via `ab.transfer()`!
        function hoistGetterTransfer(u8, trigger, n) {
            let sum = 0;
            for (let i = 0; i < n; i++) {
                const v = u8[i];
                const t = trigger.x;
                sum += (v === undefined ? -1 : v) + t;
                u8[i] = ((v === undefined ? 0 : v) + 1) & 255;
            }
            return sum;
        }

        // Case B: Call-free loop hoisting BOTH `Uint8Array` AND dense `Array` while `Add` slow
        // path invokes `valueOf()` that calls `ab.transfer()` AND `arr.length = 0; arr.push(...)`!
        function hoistValueOfShrink(u8, arr, bump, n) {
            let sum = 0;
            for (let i = 0; i < n; i++) {
                const a = arr[i];
                const b = u8[i];
                const c = 1 + bump;
                sum += (a === undefined ? -10 : a) + (b === undefined ? -20 : b) + c;
                arr[i] = i * 2;
                u8[i] = i & 255;
            }
            return sum + "|" + arr.length + "|" + arr[0] + "|" + arr[5];
        }

        // Case C: Fused `(a + b) | 0` slow path inside a hoisted Array loop mutating `arr`!
        function hoistFusedAddBitOrShrink(arr, bump, n) {
            let acc = 0;
            for (let i = 0; i < n; i++) {
                const cur = arr[i];
                acc = (acc + bump) | 0;
                acc = (acc + (cur === undefined ? 7 : cur)) | 0;
                arr[i] = acc & 1023;
            }
            return acc + "|" + arr.length + "|" + arr[1];
        }

        // Warm all 3 functions into Tier-2 `loop_compiler` with clean hoisted fast paths!
        const warmU8 = new Uint8Array(64);
        const warmArr = new Array(64);
        for (let i = 0; i < 64; i++) { warmU8[i] = i; warmArr[i] = i + 1; }
        const plainTrigger = { x: 1 };
        let w = 0;
        for (let iter = 0; iter < 600; iter++) {
            w += hoistGetterTransfer(warmU8, plainTrigger, 32);
            hoistValueOfShrink(warmU8, warmArr, 2, 16);
            hoistFusedAddBitOrShrink(warmArr, 3, 16);
        }

        // Attack A: getter calls `ab.transfer()` mid-loop!
        const abA = new ArrayBuffer(32);
        const u8A = new Uint8Array(abA);
        for (let i = 0; i < 32; i++) u8A[i] = i + 10;
        let getterHits = 0;
        let transferredA = null;
        const evilTrigger = {};
        Object.defineProperty(evilTrigger, "x", {
            get() {
                getterHits++;
                if (getterHits === 5) {
                    transferredA = abA.transfer();
                }
                return 1;
            }
        });
        const resA = hoistGetterTransfer(u8A, evilTrigger, 20);
        const detachedViewA = new Uint8Array(transferredA);

        // Attack B: `valueOf()` calls `ab.transfer()` + `arr.length = 0` + realloc churn mid-loop!
        const abB = new ArrayBuffer(32);
        const u8B = new Uint8Array(abB);
        const arrB = [];
        for (let i = 0; i < 32; i++) { u8B[i] = i + 5; arrB.push(i + 100); }
        let voHits = 0;
        let transferredB = null;
        const evilBump = {
            valueOf() {
                voHits++;
                if (voHits === 4) {
                    transferredB = abB.transfer();
                    arrB.length = 0;
                    // Reallocate backing buffer and create GC pressure
                    for (let j = 0; j < 256; j++) arrB.push(j * 3);
                    const junk = [];
                    for (let k = 0; k < 200; k++) junk.push({ k, s: "churn_" + k });
                }
                return 2;
            }
        };
        const resB = hoistValueOfShrink(u8B, arrB, evilBump, 16);

        // Attack C: fused `(acc + bump) | 0` slow path shrinks & reallocates `arrC`!
        const arrC = [];
        for (let i = 0; i < 24; i++) arrC.push(i + 1);
        let cHits = 0;
        const evilBumpC = {
            valueOf() {
                cHits++;
                if (cHits === 3) {
                    arrC.length = 0;
                    for (let j = 0; j < 128; j++) arrC.push(j * 5 + 1);
                }
                return 4;
            }
        };
        const resC = hoistFusedAddBitOrShrink(arrC, evilBumpC, 12);

        [
            resA,
            u8A.length,
            detachedViewA[0],
            detachedViewA[4],
            detachedViewA[5],
            resB,
            u8B.length,
            new Uint8Array(transferredB)[2],
            resC,
        ].join("::");
    "#;

    assert_full_parity(src, "P0-1 ta_hoist UAF getter transfer & array shrink");
}

// ============================================================================
// 2. [P1-7] Minor GC `str_id` Recycle Poisoning in `LoopInIcCell`
// ============================================================================

#[test]
fn test_minor_gc_string_recycle_loop_in_ic() {
    let mut vm = Vm::new();
    vm.set_jit_backend(Box::new(LoopOnlyBackend::new()));

    // Compile a hot `Op::In` function into `loop_compiler` directly.
    vm.eval(
        r#"
        const target = { foo_non_interned_key_0123456789: 1 };
        function hasKey(k, obj) {
            let r = false;
            for (let i = 0; i < 4; i++) {
                r = (k in obj);
            }
            return r;
        }
        // Promote `hasKey` to `loop_compiler`
        for (let i = 0; i < 300; i++) {
            hasKey("warmup", target);
        }
        globalThis.__target = target;
        globalThis.__hasKey = hasKey;
        "#,
    )
    .expect("setup");

    // Promote existing objects/strings to old-gen, then enable card-only Minor GC!
    let _ = vm.collect_garbage();
    vm.heap.set_jit_write_barriers_active(true);

    // Construct a fresh >24-byte dynamic string (never interned -> freed by Minor GC!)
    // and warm `LoopInIcCell` so it caches `(TAG_STR | sid_foo, shape, true)`.
    let sid_foo = {
        let key_val = vm
            .eval(r#"("foo_non_interned_" + "key_0123456789")"#)
            .expect("alloc fooKey");
        let sid = key_val
            .as_str_id()
            .expect("fooKey must be a string Value");
        let check_true = vm
            .eval(
                r#"
                (function() {
                    let k = "foo_non_interned_" + "key_0123456789";
                    return __hasKey(k, __target);
                })()
                "#,
            )
            .expect("warm LoopInIcCell");
        assert_eq!(check_true, Value::TRUE, "foo key MUST be `in __target`");
        sid
    };

    let epoch_before = vm.ic_valid_epoch;
    let gc_before = vm.heap.total_gc_runs;

    // Run Minor GC freeing ONLY young temporary strings (notice `ic_valid_epoch` stays unchanged
    // while `total_gc_runs` increments!).
    let _ = vm.collect_garbage();
    assert!(
        vm.heap.total_gc_runs > gc_before,
        "Minor GC must increment total_gc_runs"
    );

    // Allocate fresh >24-byte non-matching `"bar_..."` keys so freed `str_id`s are recycled,
    // and assert EVERY ONE returns `false` from the hot `LoopInIcCell`!
    let mut recycled_same_sid = false;
    for n in 0..32u32 {
        let expr = format!(
            r#"
            (function() {{
                let k = "bar_recycled_key_" + "0123456789_{n:04}";
                return [k, __hasKey(k, __target)];
            }})()
            "#
        );
        let pair = vm.eval(&expr).expect("eval bar check");
        let res_str = vm.val_to_rust_string(pair);
        assert!(
            res_str.ends_with(",false"),
            "LoopInIcCell MUST NOT return stale `true` after Minor GC str_id recycle! \
             (epoch_before={epoch_before}, epoch_now={}, got {res_str})",
            vm.ic_valid_epoch
        );
        // Check if we actually hit the exact recycled `str_id` (proves real recycle path!)
        let k_only = vm
            .eval(&format!(r#""bar_recycled_key_" + "0123456789_{n:04}""#))
            .unwrap();
        if k_only.as_str_id() == Some(sid_foo) {
            recycled_same_sid = true;
        }
    }
    // Also verify directly with a second Minor GC cycle targeting the exact recycled slot.
    if !recycled_same_sid {
        let _ = vm.collect_garbage();
        let k_bar = vm
            .eval(r#"("bar_non_interned_" + "key_9876543210")"#)
            .unwrap();
        let k_bar_res = vm
            .eval(r#"__hasKey("bar_non_interned_" + "key_9876543210", __target)"#)
            .unwrap();
        assert_eq!(k_bar_res, Value::FALSE);
        let _ = k_bar;
    }
    // And verify the true key STILL returns `true` after invalidation & refill!
    let still_true = vm
        .eval(r#"__hasKey("foo_non_interned_" + "key_0123456789", __target)"#)
        .unwrap();
    assert_eq!(still_true, Value::TRUE);
}

// ============================================================================
// 3. [P2-5] `SieveKernel` & Hoisted/Non-Hoisted `SetElem` with `Array.prototype` Setter
// ============================================================================

#[test]
fn test_sieve_and_set_elem_array_proto_setter() {
    let src = r#"
        // Pattern 1: SieveKernel `StoreConst` (`flags[m] = 1`)
        function sieveFill(flags, limit) {
            for (let m = 0; m <= limit; m++) {
                flags[m] = 1;
            }
            return flags.length;
        }

        // Pattern 2: SieveKernel `SumInt` (`acc += flags[i]`)
        function sieveSum(flags, limit) {
            let acc = 0;
            for (let i = 0; i <= limit; i++) {
                acc += flags[i];
            }
            return acc;
        }

        // Pattern 3: Hoisted `SetElem` (`arr[i] = base + i`)
        function hoistedWrite(arr, base, n) {
            for (let i = 0; i < n; i++) {
                arr[i] = base + i;
            }
            return arr.length;
        }

        // Pattern 4: Non-hoisted `SetElem` (contains a call-like or single write)
        function directWrite(arr, idx, val) {
            arr[idx] = val;
            return arr[idx];
        }

        // Warm all 4 functions on clean dense arrays BEFORE installing the prototype setter!
        const warm = new Array(32);
        for (let i = 0; i < 32; i++) warm[i] = 1;
        for (let iter = 0; iter < 500; iter++) {
            sieveFill(warm, 15);
            sieveSum(warm, 15);
            hoistedWrite(warm, 10, 16);
            directWrite(warm, 2, 42);
        }

        // Install an inherited numeric index setter + getter on `Array.prototype[2]`!
        // Note: use a string accumulator (NOT an Array!) because `arr.push(...)` on the 3rd
        // element writes index `2` and would recursively invoke `Array.prototype[2]`'s setter!
        let log = "";
        Object.defineProperty(Array.prototype, 2, {
            set(v) { log += (log.length ? "," : "") + "set:" + v; },
            get() { return 777; },
            configurable: true,
        });

        // 1. Holey array (dense backing storage full of `Value::EMPTY` holes!)
        const h1 = new Array(8);
        sieveFill(h1, 5);
        const h1HasOwn2 = Object.prototype.hasOwnProperty.call(h1, 2);
        const h1Sum = sieveSum(h1, 5);

        const h2 = new Array(8);
        hoistedWrite(h2, 100, 6);
        const h2HasOwn2 = Object.prototype.hasOwnProperty.call(h2, 2);

        const h3 = new Array(8);
        const dRes = directWrite(h3, 2, 999);
        const h3HasOwn2 = Object.prototype.hasOwnProperty.call(h3, 2);

        // 2. Non-holey array (index 2 ALREADY has an own data property -> setter MUST NOT fire!)
        const dense = [10, 20, 30, 40, 50, 60];
        hoistedWrite(dense, 200, 6);
        const dense2 = dense[2];

        delete Array.prototype[2];

        [
            log,
            h1HasOwn2,
            h1Sum,
            h2HasOwn2,
            h3HasOwn2,
            dRes,
            dense2,
        ].join("|");
    "#;

    // Expected ECMA-262 output:
    // - `sieveFill(h1, 5)` hits `Array.prototype[2]` setter (`set:1`), leaves `h1` without own `2`
    // - `sieveSum(h1, 5)` sums `1 + 1 + 777 + 1 + 1 + 1 = 782`
    // - `hoistedWrite(h2, 100, 6)` hits setter (`set:102`), leaves `h2` without own `2`
    // - `directWrite(h3, 2, 999)` hits setter (`set:999`), reads getter (`777`), leaves `h3` without own `2`
    // - `hoistedWrite(dense, 200, 6)` overwrites own `dense[2] = 202` WITHOUT invoking setter!
    let expected = "set:1,set:102,set:999|false|782|false|false|777|202";
    let loop_res = eval_loop_only(src);
    let apex_res = eval_apex(src);
    assert_eq!(
        loop_res, expected,
        "P2-5 SieveKernel & hoisted SetElem MUST respect Array.prototype setter on holey arrays (LoopOnlyBackend)"
    );
    assert_eq!(
        apex_res, expected,
        "P2-5 SieveKernel & hoisted SetElem MUST respect Array.prototype setter on holey arrays (ApexBackend)"
    );
}

// ============================================================================
// 4. [4A] Overflow-Slot Pointer Caching in `CseSlot` on 36-Field Acorn-Like Object
// ============================================================================

#[test]
fn test_overflow_cse_large_class_object_soundness() {
    let src = r#"
        // 36-field class mirroring Acorn's `Parser` where ALL hot state (`pos`, `type`, `value`,
        // `input`, `start`, `end`) sits in `overflow_slots` (slots 6..35)!
        class LargeParser {
            constructor(n) {
                this.f0 = 0; this.f1 = 1; this.f2 = 2; this.f3 = 3; this.f4 = 4; this.f5 = 5;
                this.f6 = 6; this.f7 = 7; this.f8 = 8; this.f9 = 9; this.f10 = 10; this.f11 = 11;
                this.f12 = 12; this.f13 = 13; this.f14 = 14; this.f15 = 15; this.f16 = 16; this.f17 = 17;
                this.f18 = 18; this.f19 = 19; this.f20 = 20; this.f21 = 21; this.f22 = 22; this.f23 = 23;
                this.f24 = 24; this.f25 = 25; this.f26 = 26; this.f27 = 27; this.f28 = 28; this.f29 = 29;
                this.pos = 0;
                this.end = n;
                this.start = 0;
                this.type = 1;
                this.value = 10;
                this.extra = 3;
            }
        }

        function stepParser(p, mode) {
            // Multiple consecutive overflow reads + writes in a single basic block + forward branch
            const a = p.pos;
            const b = p.end;
            const c = p.start;
            const d = p.type;
            const e = p.value;
            const f = p.extra;
            let total = a + b + c + d + e + f + p.f15 + p.f28;

            p.pos = a + 1;
            p.start = a;
            p.value = e + 2;

            if (mode === 1) {
                // Re-read after in-place overflow writes (must observe updated values!)
                total += p.pos + p.start + p.value + p.f20;
            } else if (mode === 2) {
                // Shape transition adding brand-new overflow fields mid-function (may reallocate Vec!)
                p.added1 = 100;
                p.added2 = 200;
                p.added3 = 300;
                p.added4 = 400;
                p.added5 = 500;
                total += p.pos + p.value + p.added5;
            } else if (mode === 3) {
                // Delete an overflow field mid-function!
                delete p.f15;
                total += (p.f15 === undefined ? 999 : p.f15) + p.pos + p.value;
            } else {
                total += p.end - p.pos + p.f29;
            }
            return total;
        }

        function runSuite() {
            const p1 = new LargeParser(1000);
            let acc = 0;
            // Warm up monomorphic overflow shape into Tier-2 `loop_compiler`
            for (let i = 0; i < 600; i++) {
                acc += stepParser(p1, i & 1);
            }
            // Exercise shape transition (overflow Vec growth), `delete`, and polymorphic object
            const pTrans = new LargeParser(50);
            const rTrans = stepParser(pTrans, 2);
            const rTrans2 = stepParser(pTrans, 1);

            const pDel = new LargeParser(50);
            const rDel = stepParser(pDel, 3);
            const rDel2 = stepParser(pDel, 1);

            // Polymorphic shorter object (fewer overflow slots than `LargeParser`)
            const small = {
                pos: 7, end: 20, start: 1, type: 2, value: 3, extra: 4, f15: 5, f20: 6, f28: 8, f29: 9
            };
            const rSmall = stepParser(small, 1);

            // Object with getter on an overflow property that mutates shape mid-block
            const pGetter = new LargeParser(40);
            let gCalled = 0;
            Object.defineProperty(pGetter, "type", {
                get() {
                    gCalled++;
                    this.value = 777;
                    this.injectedProp = 1234;
                    return 42;
                },
                configurable: true,
            });
            const rGetter = stepParser(pGetter, 1);

            return [acc, rTrans, rTrans2, rDel, rDel2, rSmall, rGetter, gCalled, p1.pos, p1.value].join("|");
        }
        runSuite();
    "#;

    // 1. Verify `bb_cse` ACTUALLY activates overflow-slot pointer caching (`cache_ov_max_idx` +
    //    `ov_ptr_cached` on BOTH `UseGroup` AND `SetPropFastPreserve`) right after monomorphic warmup
    //    (the exact state when Tier-2 compiles `stepParser` before polymorphic calls arrive)!
    {
        let mut vm = Vm::new();
        vm.jit_enabled = false;
        let warmup_only = src.replace("runSuite();", "const _w = new LargeParser(100); for (let i = 0; i < 20; i++) stepParser(_w, i & 1);");
        vm.eval(&warmup_only)
            .expect("warmup for CSE plan inspection");
        let ci = find_chunk(&vm, "stepParser");
        let ch = &vm.program.chunks[ci];
        let jt = compute_jump_targets(ch);
        let plan = analyze_chunk_cse_slots(&vm, ch, &jt);

        let has_start_ov_cache = plan.ops.iter().any(|op| {
            matches!(
                op,
                CseSlotOp::StartGroup {
                    cache_ov_max_idx: Some(_),
                    ..
                }
            )
        });
        let cached_use_count = plan
            .ops
            .iter()
            .filter(|op| {
                matches!(
                    op,
                    CseSlotOp::UseGroup {
                        kind: KnownSlotKind::OwnOverflow { .. },
                        ov_ptr_cached: true,
                        ..
                    }
                )
            })
            .count();
        let cached_set_count = plan
            .ops
            .iter()
            .filter(|op| {
                matches!(
                    op,
                    CseSlotOp::SetPropFastPreserve {
                        kind: KnownSlotKind::OwnOverflow { .. },
                        cse_slot: Some(_),
                        ov_ptr_cached: true,
                        ..
                    }
                )
            })
            .count();
        assert!(
            has_start_ov_cache,
            "36-field LargeParser MUST enable `cache_ov_max_idx` on StartGroup!"
        );
        assert!(
            cached_use_count >= 5,
            "expected >= 5 overflow-pointer-cached UseGroups, got {cached_use_count}"
        );
        assert!(
            cached_set_count >= 2,
            "expected >= 2 overflow-pointer-cached SetPropFastPreserves, got {cached_set_count}"
        );
    }

    // 2. Full Interpreter vs LoopOnlyBackend vs ApexBackend parity!
    assert_full_parity(src, "4A overflow CSE large 36-field class object soundness");
}

// ============================================================================
// 5. [4B + 4C] Cold `Op::Throw` in v1.0 Micro-Inlining (60–88 ops) + Upvalue `Op::Construct`
// ============================================================================

#[test]
fn test_micro_inline_cold_throw_and_upvalue_construct() {
    let src = r#"
        // Mirrors Zod's `._zod.run` (60..88 ops + closed upvalue + cold `throw new CustomErr(...)`)
        // AND ESM upvalue-capturing constructor via `new`!
        function makeModule(multiplier, errTag) {
            class CustomErr {
                constructor(msg) {
                    this.tag = errTag;
                    this.msg = msg;
                    this.scale = multiplier;
                }
            }

            // ~65-85 bytecode ops with closed upvalues (`CustomErr`, `multiplier`) and a cold `throw`!
            function validateStep(input, flag) {
                if (flag === -999) {
                    throw new CustomErr("forbidden:" + input);
                }
                let a = input + 1;
                let b = a * multiplier;
                let c = b + 3;
                let d = c - 2;
                let e = d + (flag & 7);
                let f = e + a;
                let g = f + b;
                let h = g - c;
                if (h < -1000000) {
                    throw new CustomErr("underflow:" + h);
                }
                let k = h + d + e;
                let m = k + f - g;
                let n1 = (m ^ a) + (k & 15);
                let n2 = (n1 + b) - (c & 7);
                let n3 = (n2 + d) + (e & 3);
                let n4 = (n3 - f) + (g & 31);
                let n5 = (n4 + h) - (m & 15);
                let n6 = (n5 + n1) + (n2 & 7);
                return n6 + a + 1;
            }

            function runBatch(n, poisonAt) {
                let sum = 0;
                let caught = "";
                for (let i = 0; i < n; i++) {
                    try {
                        const fl = (i === poisonAt) ? -999 : (i & 15);
                        sum += validateStep(i, fl);
                    } catch (e) {
                        caught = e.tag + ":" + e.msg + ":" + e.scale;
                    }
                }
                // Exercise upvalue-capturing `Op::Construct` in a hot loop
                let cSum = 0;
                for (let i = 0; i < 400; i++) {
                    const obj = new CustomErr("m" + (i & 3));
                    cSum += obj.scale + obj.tag.length;
                }
                return sum + "|" + caught + "|" + cSum;
            }

            // Also test uncaught cold `Op::Throw` propagating cleanly out of an inlined callee!
            function runUncaught(x, fl) {
                return validateStep(x, fl);
            }

            return { validateStep, runBatch, runUncaught };
        }

        const mod = makeModule(3, "ZOD_ERR");
        globalThis.__validateStep = mod.validateStep;
        globalThis.__runBatch = mod.runBatch;
        // Warm up, then trigger cold throw inside inlined callee (caught & uncaught)!
        const r1 = mod.runBatch(500, -1);
        const r2 = mod.runBatch(500, 420);
        let uncaughtRes = "none";
        for (let i = 0; i < 60; i++) {
            try {
                mod.runUncaught(i, i === 55 ? -999 : 1);
            } catch (e) {
                uncaughtRes = e.tag + ":" + e.msg;
            }
        }
        r1 + "::" + r2 + "::" + uncaughtRes;
    "#;

    // Verify `validateStep` has 57..=96 ops AND is accepted & planned by v1.0 micro-inliner!
    {
        let mut vm = Vm::new();
        vm.jit_enabled = false;
        vm.eval(src).expect("warmup for micro_inline inspection");
        let vs_idx = find_chunk(&vm, "validateStep");
        let vs_ops = vm.program.chunks[vs_idx].code.len();
        assert!(
            vs_ops > 56 && vs_ops <= MAX_INLINE_CALLEE_OPS_V10,
            "validateStep op count {vs_ops} should be in 57..={MAX_INLINE_CALLEE_OPS_V10}"
        );
        assert!(
            is_callee_inlineable_with_closed_upvalues(&vm, vs_idx),
            "v1.0 micro_inline MUST accept 57..=96 op callee with cold `Op::Throw`!"
        );
        let rb_idx = find_chunk(&vm, "runBatch");
        let rb_oid = vm
            .eval("globalThis.__runBatch")
            .expect("fetch __runBatch")
            .as_obj_id();
        let base_regs = vm.program.chunks[rb_idx].max_regs as usize;
        let cfg = InlinePlanConfig {
            caller_closure_oid: rb_oid,
            ..InlinePlanConfig::v10()
        };
        let plan = plan_caller_inlines_with_config(&vm, rb_idx, base_regs, cfg);
        let inlined_vs = plan
            .sites
            .iter()
            .flat_map(|s| s.branches.iter())
            .any(|b| b.callee_chunk_idx == vs_idx);
        assert!(
            inlined_vs,
            "runBatch MUST inline `validateStep` (with cold `Op::Throw` & closed upvalues)!"
        );
    }

    assert_full_parity(src, "4B+4C micro_inline cold Throw & upvalue Construct");
}

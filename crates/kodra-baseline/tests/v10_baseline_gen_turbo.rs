//! v1.0 W1-E test suite for `kodra-baseline`:
//! 1. L1 8 KiB `dirty_cards_ptr` branchless write barriers on Baseline & GenCompiler
//!    (`SetProp` Way 0 / Way 1 / shape-transition / overflow, and `SetElem` dense-array /
//!    plain-obj string Way 0..2 / shape-transition / overflow)
//! 2. Unified `nursery_cur..nursery_end` 4-instruction bump-pointer allocator + seamless
//!    `jit_free_buf` fallback + dead `Value::UNDEFINED` store elimination (`NewObject`,
//!    `NewObjectLiteral(0..=6)`, `Construct`) across normal functions, generators, and GC cycles
//! 3. Direct `vm.jit_gen_entries_ptr[chunk_idx]` O(1) lookup (eliminating TLS/Mutex tax) +
//!    precomputed `FusedCalleeSlot` prologue bitmasks (`empty_reg_mask`, `this_reg_mask`,
//!    `undef_param_mask`) + lean `baseline_iter_next` on `19_generator` & `yaml`-style pipelines
//! 4. 2-way set-associative `PropStubCache` probe (`idx` + `idx ^ 1`) hitting both ways and
//!    honoring prototype epoch invalidation

use kodra_baseline::{BaselineGenFn, BaselineJit};
use kodra_vm::heap::{JsObject, NO_EXTRA, NO_OVERFLOW};
use kodra_vm::{
    prop_stub_index, GenJitFn, JitBackend, JitCompileOutcome, JitFn, ObjKind, PropStubEntry,
    Value, Vm, FLAG_GC_FREE, INLINE_SLOTS, PROP_STUB_MISSING,
};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

struct W1eBaselineBackend {
    baseline: BaselineJit,
    compiled_normal: Arc<AtomicUsize>,
    compiled_gens: Arc<AtomicUsize>,
    gen_entries_out: Arc<Mutex<Vec<(usize, usize)>>>,
}

impl W1eBaselineBackend {
    fn new(
        compiled_normal: Arc<AtomicUsize>,
        compiled_gens: Arc<AtomicUsize>,
        gen_entries_out: Arc<Mutex<Vec<(usize, usize)>>>,
    ) -> Self {
        Self {
            baseline: BaselineJit::new(),
            compiled_normal,
            compiled_gens,
            gen_entries_out,
        }
    }
}

impl JitBackend for W1eBaselineBackend {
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
            self.compiled_normal.fetch_add(1, Ordering::Relaxed);
        }
        out
    }

    fn compile_chunk_generator(&mut self, vm: &Vm, chunk_idx: usize) -> Option<(GenJitFn, u16)> {
        match self.baseline.compile_generator_chunk(vm, chunk_idx) {
            Ok(code) => {
                self.compiled_gens.fetch_add(1, Ordering::Relaxed);
                self.gen_entries_out
                    .lock()
                    .unwrap()
                    .push((chunk_idx, code.func as usize));
                Some((code.func, code.num_regs))
            }
            Err(_) => None,
        }
    }
}

fn make_vm() -> (
    Vm,
    Arc<AtomicUsize>,
    Arc<AtomicUsize>,
    Arc<Mutex<Vec<(usize, usize)>>>,
) {
    let cn = Arc::new(AtomicUsize::new(0));
    let cg = Arc::new(AtomicUsize::new(0));
    let ge = Arc::new(Mutex::new(Vec::new()));
    let mut vm = Vm::new();
    vm.jit_threshold = 0;
    vm.missing_stub_enabled = true;
    vm.set_jit_backend(Box::new(W1eBaselineBackend::new(
        cn.clone(),
        cg.clone(),
        ge.clone(),
    )));
    (vm, cn, cg, ge)
}

#[inline]
fn clear_dirty_cards(vm: &mut Vm) {
    assert!(!vm.dirty_cards_ptr.is_null(), "dirty_cards_ptr must be initialized");
    unsafe {
        std::ptr::write_bytes(vm.dirty_cards_ptr, 0, 8192);
    }
}

#[inline]
fn read_dirty_card(vm: &Vm, oid: u32) -> u8 {
    let card = ((oid >> 9) & 8191) as usize;
    unsafe { *vm.dirty_cards_ptr.add(card) }
}

fn global_oid(vm: &Vm, name: &str) -> u32 {
    let atom = vm
        .interner
        .lookup(name)
        .unwrap_or_else(|| panic!("missing global atom {name}"));
    vm.heap
        .get_own_prop(vm.global_obj, atom)
        .and_then(Value::as_obj_id)
        .unwrap_or_else(|| panic!("global {name} is not an object"))
}

// ============================================================================
// 1. L1 8 KiB `dirty_cards_ptr` Write Barriers (Baseline + GenCompiler)
// ============================================================================

#[test]
fn baseline_and_gen_write_barriers_mark_dirty_cards_for_set_prop_and_set_elem() {
    let (mut vm, cn, cg, _) = make_vm();
    vm.eval(
        r#"
        // Pad heap across multiple distinct 512-object cards so every target lives on its own card!
        // Use `Object.create(null)` so padding advances the same main heap arena as interpreter globals
        // (avoiding Baseline's separate 4096-object bump-pointer nursery span).
        globalThis.__pad = [];
        function padCard() {
            for (let i = 0; i < 600; i++) globalThis.__pad.push(Object.create(null));
        }

        padCard();
        globalThis.__spWay0 = { a: 1, b: 2 };
        padCard();
        globalThis.__spWay1 = { x: 1, a: 2 }; // distinct shape -> SetProp Way 1!
        padCard();
        globalThis.__spTrans = { k0: 1 };
        padCard();
        globalThis.__spOv = { p0: 0, p1: 1, p2: 2, p3: 3, p4: 4, p5: 5, p6: 6, p7: 7, p8: 8 };
        padCard();
        globalThis.__seArr = [10, 20, 30, 40];
        padCard();
        globalThis.__seStrInline = { alpha: 1, beta: 2 };
        padCard();
        globalThis.__seStrTrans = { base: 1 };
        padCard();
        globalThis.__seStrOv = { f0: 0, f1: 1, f2: 2, f3: 3, f4: 4, f5: 5, f6: 6, f7: 7, f8: 8 };
        padCard();
        globalThis.__genInline = { v: 1 };
        padCard();
        globalThis.__genOv = { g0: 0, g1: 1, g2: 2, g3: 3, g4: 4, g5: 5, g6: 6, g7: 7, g8: 8 };
        padCard();
        globalThis.__genArr = [1, 2, 3];
        padCard();
        globalThis.__untouched = { untouched: 99 };

        // Baseline normal functions exercising every inline store path:
        function setPropBimorphic(o, v) { o.a = v; }
        function setPropTrans(o, v) { o.fresh = v; }
        function setPropOverflow(o, v) { o.p8 = v; }
        function setElemArr(a, i, v) { a[i] = v; }
        function setElemStrInline(o, k, v) { o[k] = v; }
        function setElemStrTrans(o, k, v) { o[k] = v; }
        function setElemStrOv(o, k, v) { o[k] = v; }

        // Sync generator exercising SetProp (inline + overflow) & SetElem (array) natively:
        function* genMutator(oIn, oOv, arr, payload) {
            oIn.v = payload;
            yield 1;
            oOv.g8 = payload;
            yield 2;
            arr[1] = payload;
            yield 3;
        }

        // Warm up ALL ICs so every subsequent call hits the inline x86-64 fast paths!
        const w1 = { a: 0, b: 0 };
        const w2 = { x: 0, a: 0 };
        const wOv = { p0: 0, p1: 1, p2: 2, p3: 3, p4: 4, p5: 5, p6: 6, p7: 7, p8: 8 };
        const wArr = [0, 0, 0];
        const wStr = { alpha: 0, beta: 0 };
        const wStrOv = { f0: 0, f1: 1, f2: 2, f3: 3, f4: 4, f5: 5, f6: 6, f7: 7, f8: 8 };
        const wGenIn = { v: 0 };
        const wGenOv = { g0: 0, g1: 1, g2: 2, g3: 3, g4: 4, g5: 5, g6: 6, g7: 7, g8: 8 };
        const wGenArr = [0, 0, 0];
        for (let i = 0; i < 6; i++) {
            setPropBimorphic(w1, i);
            setPropBimorphic(w2, i);
            setPropTrans({ k0: 1 }, i);
            setPropOverflow(wOv, i);
            setElemArr(wArr, 1, i);
            setElemStrInline(wStr, "alpha", i);
            setElemStrTrans({ base: 1 }, "added", i);
            setElemStrOv(wStrOv, "f8", i);
            for (const _s of genMutator(wGenIn, wGenOv, wGenArr, i)) {}
        }
        globalThis.__payload = { tag: "young_ref" };
    "#,
    )
    .unwrap();

    assert!(cn.load(Ordering::Relaxed) >= 7, "expected Baseline compilation");
    assert!(cg.load(Ordering::Relaxed) >= 1, "expected GenCompiler compilation");

    let untouched_oid = global_oid(&vm, "__untouched");
    let untouched_card = (untouched_oid >> 9) & 8191;

    // Verify each individual inline store path marks ONLY its object's card (and NOT __untouched's card)!
    let cases: [(&str, &str); 8] = [
        ("__spWay0", "setPropBimorphic(__spWay0, __payload);"),
        ("__spWay1", "setPropBimorphic(__spWay1, __payload);"),
        ("__spTrans", "setPropTrans(__spTrans, __payload);"),
        ("__spOv", "setPropOverflow(__spOv, __payload);"),
        ("__seArr", "setElemArr(__seArr, 2, __payload);"),
        ("__seStrInline", r#"setElemStrInline(__seStrInline, "alpha", __payload);"#),
        ("__seStrTrans", r#"setElemStrTrans(__seStrTrans, "added", __payload);"#),
        ("__seStrOv", r#"setElemStrOv(__seStrOv, "f8", __payload);"#),
    ];

    for (obj_name, stmt) in cases {
        let oid = global_oid(&vm, obj_name);
        let card = (oid >> 9) & 8191;
        assert_ne!(
            card, untouched_card,
            "{obj_name} must live on a distinct 512-object card from __untouched"
        );
        clear_dirty_cards(&mut vm);
        assert_eq!(read_dirty_card(&vm, oid), 0);
        vm.eval(stmt).unwrap();
        assert_eq!(
            read_dirty_card(&vm, oid),
            1,
            "write barrier FAILED to mark dirty_cards_buf[{card}] for {obj_name} via `{stmt}`"
        );
        assert_eq!(
            read_dirty_card(&vm, untouched_oid),
            0,
            "write barrier unexpectedly dirtied untouched card {untouched_card} during `{stmt}`"
        );
    }

    // Verify GenCompiler (`genMutator`) marks dirty cards on inline SetProp, overflow SetProp, AND SetElem!
    let gen_in_oid = global_oid(&vm, "__genInline");
    let gen_ov_oid = global_oid(&vm, "__genOv");
    let gen_arr_oid = global_oid(&vm, "__genArr");
    clear_dirty_cards(&mut vm);
    vm.eval(
        r#"
        const g = genMutator(__genInline, __genOv, __genArr, __payload);
        const s1 = g.next();
        const s2 = g.next();
        const s3 = g.next();
        const s4 = g.next();
        if (s1.value !== 1 || s2.value !== 2 || s3.value !== 3 || !s4.done) {
            throw new Error("unexpected gen sequence");
        }
        if (__genInline.v !== __payload || __genOv.g8 !== __payload || __genArr[1] !== __payload) {
            throw new Error("gen mutations not persisted");
        }
    "#,
    )
    .unwrap();
    assert_eq!(
        read_dirty_card(&vm, gen_in_oid),
        1,
        "GenCompiler inline SetProp did not mark dirty card"
    );
    assert_eq!(
        read_dirty_card(&vm, gen_ov_oid),
        1,
        "GenCompiler overflow SetProp did not mark dirty card"
    );
    assert_eq!(
        read_dirty_card(&vm, gen_arr_oid),
        1,
        "GenCompiler SetElem array store did not mark dirty card"
    );
    assert_eq!(
        read_dirty_card(&vm, untouched_oid),
        0,
        "GenCompiler unexpectedly dirtied untouched card"
    );
}

// ============================================================================
// 2. Unified `nursery_cur..nursery_end` Bump-Pointer + `jit_free_buf` Fallback
//    + Dead `Value::UNDEFINED` Store Elimination + GC Soundness
// ============================================================================

#[test]
fn nursery_bump_pointer_and_jit_free_buf_fallback_with_gc_soundness() {
    let (mut vm, cn, cg, _) = make_vm();
    vm.eval(
        r#"
        function makeEmpty() { return {}; }
        function makeLit1(a) { return { a }; }
        function makeLit2(a, b) { return { a, b }; }
        function makeLit3(a, b, c) { return { a, b, c }; }
        function makeLit6(a, b, c, d, e, f) { return { a, b, c, d, e, f }; }
        function Point(x, y) { this.x = x; this.y = y; }
        function makePoint(x, y) { return new Point(x, y); }
        function* genAlloc(n) {
            for (let i = 0; i < n; i++) {
                yield { id: i, v: i * 10 };
            }
        }

        // Warm up all sites via `jit_free_buf` fallback (`nursery_cur == nursery_end == 0`).
        for (let i = 0; i < 6; i++) {
            makeEmpty();
            makeLit1(i);
            makeLit2(i, i + 1);
            makeLit3(i, i + 1, i + 2);
            makeLit6(i, i + 1, i + 2, i + 3, i + 4, i + 5);
            makePoint(i, i * 2);
            for (const _o of genAlloc(2)) {}
        }
    "#,
    )
    .unwrap();
    assert!(cn.load(Ordering::Relaxed) >= 7);
    assert!(cg.load(Ordering::Relaxed) >= 1);

    // Phase A: Activate a real contiguous nursery span [base, base + 12) at the tail of `heap.objects`
    // and empty `jit_free_buf_len = 0` so allocations MUST take the 4-instruction bump-pointer path!
    let span_len = 12u32;
    let base_oid = vm.heap.objects.len() as u32;
    let stub = JsObject {
        shape: 0,
        kind: ObjKind::Plain,
        flags: FLAG_GC_FREE,
        slot_len: 0,
        extra: NO_EXTRA,
        overflow: NO_OVERFLOW,
        // Deliberately pre-fill with bogus non-UNDEFINED sentinel bits to verify slot0 init
        // AND verify slots 1..6 are NOT overwritten unnecessarily on empty objects!
        inline_slots: [Value::from_int(0x1234_5678); INLINE_SLOTS],
    };
    for _ in 0..span_len {
        vm.heap.objects.push(stub);
    }
    vm.sync_jit_ptrs();
    vm.jit_free_buf_len = 0;
    vm.nursery_cur = base_oid;
    vm.nursery_end = base_oid + span_len;

    // Run inside a compiled Baseline function (`runNurseryBatch`) so all 6 allocations execute natively!
    vm.eval(
        r#"
        function runNurseryBatch() {
            const o0 = makeEmpty();
            const o1 = makeLit1(11);
            const o2 = makeLit2(21, 22);
            const o3 = makeLit3(31, 32, 33);
            const o4 = makeLit6(1, 2, 3, 4, 5, 6);
            const o5 = makePoint(7, 8);
            return [o0, o1, o2, o3, o4, o5];
        }
        // Compile `runNurseryBatch` first without touching nursery? No — threshold=0 compiles on call 1!
        globalThis.__batch = runNurseryBatch();
    "#,
    )
    .unwrap();

    // Verify `nursery_cur` advanced monotonically through the bump-pointer span!
    assert!(
        vm.nursery_cur >= base_oid + 6,
        "expected nursery_cur ({}) to advance by at least 6 from base ({base_oid})",
        vm.nursery_cur
    );
    let batch_oid = global_oid(&vm, "__batch");
    let batch_aid = vm.heap.objects[batch_oid as usize].extra as usize;
    let elems: Vec<u32> = vm.heap.arrays[batch_aid]
        .iter()
        .map(|v| v.as_obj_id().expect("expected object element"))
        .collect();
    assert_eq!(elems.len(), 6);
    for (i, &oid) in elems.iter().enumerate() {
        assert!(
            oid >= base_oid && oid < base_oid + span_len,
            "object #{i} (oid={oid}) should have been bump-allocated from nursery [{base_oid}..{})",
            base_oid + span_len
        );
        if i > 0 {
            assert_eq!(
                oid,
                elems[i - 1] + 1,
                "bump-pointer nursery allocations must be strictly consecutive!"
            );
        }
    }
    // Verify `o0` (`makeEmpty`) initialized `inline_slots[0] == UNDEFINED` (for empty-obj guards)
    // and left `inline_slots[1]` untouched (proving dead UNDEFINED stores were eliminated!).
    let o0 = vm.heap.objects[elems[0] as usize];
    assert_eq!(o0.slot_len, 0);
    assert_eq!(o0.inline_slots[0], Value::UNDEFINED);
    assert_eq!(
        o0.inline_slots[1],
        Value::from_int(0x1234_5678),
        "dead UNDEFINED store into inline_slots[1] should be eliminated on NewObject"
    );
    // Verify `o1` (`makeLit1(11)`) initialized slot 0 = 11, slot_len = 1, and skipped dead stores into 1..6!
    let o1 = vm.heap.objects[elems[1] as usize];
    assert_eq!(o1.slot_len, 1);
    assert_eq!(o1.inline_slots[0], Value::from_int(11));
    assert_eq!(
        o1.inline_slots[1],
        Value::from_int(0x1234_5678),
        "dead UNDEFINED store into inline_slots[1] should be eliminated on NewObjectLiteral(1)"
    );
    // Verify `o5` (`makePoint(7, 8)`) has x=7, y=8 and slot_len=2!
    let o5 = vm.heap.objects[elems[5] as usize];
    assert_eq!(o5.slot_len, 2);
    assert_eq!(o5.inline_slots[0], Value::from_int(7));
    assert_eq!(o5.inline_slots[1], Value::from_int(8));

    // Phase B: Exhaust the remaining nursery slots AND keep allocating 500 more objects across
    // `jit_free_buf` refills AND aggressive GC recycling (verifying zero dangling roots from
    // dead-store elimination on recycled 6-slot objects!).
    vm.gc_threshold = 96;
    let gc_before = vm.heap.total_gc_runs;
    let res = vm
        .eval(
            r#"
            let sum = 0;
            // Allocate & discard 6-slot objects holding heap refs, then recycle into 0/1/2-slot objects + GC!
            for (let round = 0; round < 20; round++) {
                const dead = [];
                for (let i = 0; i < 30; i++) {
                    dead.push(makeLit6({ k: i }, { k: i + 1 }, { k: i + 2 }, { k: i + 3 }, { k: i + 4 }, { k: i + 5 }));
                }
                const live = [];
                for (let i = 0; i < 30; i++) {
                    const e = makeEmpty();
                    e.z = i;
                    const l1 = makeLit1(i * 2);
                    const l2 = makeLit2(i, i + 3);
                    const p = makePoint(i, i + 1);
                    live.push(e, l1, l2, p);
                }
                for (const o of genAlloc(8)) {
                    sum += o.id + o.v;
                }
                for (let i = 0; i < 30; i++) {
                    sum += live[i * 4].z + live[i * 4 + 1].a + live[i * 4 + 2].b + live[i * 4 + 3].y;
                }
            }
            // Verify batch from Phase A survived all GCs intact!
            const ok =
                __batch[1].a === 11 &&
                __batch[2].a === 21 && __batch[2].b === 22 &&
                __batch[3].c === 33 &&
                __batch[4].f === 6 &&
                __batch[5].x === 7 && __batch[5].y === 8;
            ok ? sum : -1;
        "#,
        )
        .unwrap();
    assert!(
        vm.nursery_cur >= base_oid + span_len || vm.nursery_end != base_oid + span_len,
        "initial nursery span must have been consumed & refilled via refill_nursery_span"
    );
    assert!(
        vm.heap.total_gc_runs > gc_before,
        "expected GC cycles during recycle stress test"
    );
    let expected_sum: i32 = 20 * (8 * 7 / 2 * 11 + (0..30).map(|i| i + i * 2 + (i + 3) + (i + 1)).sum::<i32>());
    assert_eq!(res, Value::from_int(expected_sum));
}

// ============================================================================
// 3. Direct `vm.jit_gen_entries_ptr[chunk_idx]` + Precomputed `FusedCalleeSlot`
//    Prologue Bitmasks + `19_generator` & `yaml`-Style Pipelines
// ============================================================================

static DIRECT_GEN_TRAMPOLINE_HITS: AtomicUsize = AtomicUsize::new(0);
static DIRECT_GEN_REAL_FN: AtomicUsize = AtomicUsize::new(0);
static FUSED_YS_TRAMPOLINE_HITS: AtomicUsize = AtomicUsize::new(0);
static FUSED_YS_REAL_FN: AtomicUsize = AtomicUsize::new(0);

unsafe extern "C" fn direct_gen_trampoline(
    vm: *mut Vm,
    regs_ptr: *mut u64,
    this_bits: u64,
    resume_pc: u32,
    out_pc: *mut u32,
    out_dst_reg: *mut u16,
    out_status: *mut u32,
) -> u64 {
    DIRECT_GEN_TRAMPOLINE_HITS.fetch_add(1, Ordering::Relaxed);
    let real_addr = DIRECT_GEN_REAL_FN.load(Ordering::Acquire);
    let real_fn: BaselineGenFn = unsafe { std::mem::transmute::<usize, BaselineGenFn>(real_addr) };
    unsafe { real_fn(vm, regs_ptr, this_bits, resume_pc, out_pc, out_dst_reg, out_status) }
}

unsafe extern "C" fn fused_ys_trampoline(
    vm: *mut Vm,
    regs_ptr: *mut u64,
    this_bits: u64,
    resume_pc: u32,
    out_pc: *mut u32,
    out_dst_reg: *mut u16,
    out_status: *mut u32,
) -> u64 {
    FUSED_YS_TRAMPOLINE_HITS.fetch_add(1, Ordering::Relaxed);
    let real_addr = FUSED_YS_REAL_FN.load(Ordering::Acquire);
    let real_fn: BaselineGenFn = unsafe { std::mem::transmute::<usize, BaselineGenFn>(real_addr) };
    unsafe { real_fn(vm, regs_ptr, this_bits, resume_pc, out_pc, out_dst_reg, out_status) }
}

#[test]
fn direct_jit_gen_entries_ptr_bypasses_tls_and_preserves_pipeline_and_yield_star_parity() {
    let src = r#"
        // 19_generator-style 4-stage ETL pipeline (hits baseline_iter_next 1-deep fast path!)
        function* range(n) {
            for (let i = 0; i < n; i++) yield i;
        }
        function* mapGen(iter, fn) {
            for (const x of iter) yield fn(x);
        }
        function* filterGen(iter, pred) {
            for (const x of iter) {
                if (pred(x)) yield x;
            }
        }
        function* takeGen(iter, k) {
            let count = 0;
            for (const x of iter) {
                if (count >= k) return count;
                count++;
                yield x;
            }
            return count;
        }
        function drainGen(g) {
            let sum = 0;
            for (const v of g) sum += v;
            return sum;
        }
        function makePipeline(n, k) {
            return takeGen(
                filterGen(
                    mapGen(range(n), (x) => x * 3 + 1),
                    (x) => (x & 1) === 0
                ),
                k
            );
        }
        function runPipeline(n, k) {
            return drainGen(makePipeline(n, k));
        }

        // yaml.mjs-style nested `yield*` class lexer/parser with TDZ `let`/`const` locals & `this`!
        class MiniYaml {
            constructor(prefix) {
                this.prefix = prefix;
                this.calls = 0;
            }
            *leafNoYield(a, b) {
                const self = this;
                let tdz1 = a + (b === undefined ? 10 : b);
                let tdz2 = self.calls;
                self.calls = tdz2 + 1;
                return tdz1 * 2;
            }
            *leafYield(tag, n) {
                const self = this;
                let acc = 0;
                for (let i = 0; i < n; i++) {
                    acc += i;
                    yield self.prefix + ":" + tag + ":" + i;
                }
                return acc;
            }
            *mid(k) {
                const bonus = yield* this.leafNoYield(k); // argc < param_count (b omitted -> undefined!)
                const s = yield* this.leafYield("m" + bonus, 3);
                return bonus + s;
            }
            *root(count) {
                let total = 0;
                for (let i = 1; i <= count; i++) {
                    total += yield* this.mid(i);
                }
                yield "TOTAL:" + total + ":" + this.calls;
            }
        }
        function runYaml(rounds) {
            const out = [];
            for (let r = 0; r < rounds; r++) {
                const y = new MiniYaml("P" + r);
                const toks = [];
                for (const t of y.root(3)) toks.push(t);
                out.push(toks.join("|"));
            }
            return out[out.length - 1];
        }

        // Pure numeric fused `yield*` class (zero string/heap allocs during stepping) to verify
        // precomputed `FusedCalleeSlot` prologue masks (`this` + TDZ `let` + omitted param) AND
        // direct `vm.jit_gen_entries_ptr` lookup end-to-end!
        class NumDelegator {
            constructor(base) {
                this.base = base;
            }
            *leafNum(a, b) {
                const self = this;
                let x = a + (b === undefined ? 7 : b);
                let y = self.base;
                return x * 3 + y;
            }
            *runNum(n) {
                let total = 0;
                for (let i = 0; i < n; i++) {
                    total += yield* this.leafNum(i);
                }
                yield total;
            }
        }

        // Warm up so every generator and helper compiles!
        let pSum = 0;
        for (let r = 0; r < 5; r++) pSum = runPipeline(200, 40);
        const yOut = runYaml(5);
        let numOut = 0;
        for (let r = 0; r < 5; r++) {
            const nd = new NumDelegator(5);
            numOut = drainGen(nd.runNum(25));
        }
        pSum + "||" + yOut + "||" + numOut;
    "#;

    // 1. Reference interpreter
    let mut ivm = Vm::new();
    ivm.jit_enabled = false;
    let iv = ivm.eval(src).unwrap();
    let iref = ivm.val_to_rust_string(iv);

    // 2. Baseline + GenCompiler parity check
    let (mut jvm, _cn, cg, ge) = make_vm();
    let wv = jvm.eval(src).unwrap();
    let warm_out = jvm.val_to_rust_string(wv);
    assert_eq!(warm_out, iref, "warm-up JIT vs interpreter mismatch");
    assert!(
        cg.load(Ordering::Relaxed) >= 10,
        "expected all 10 sync generators compiled"
    );

    // 3. Construct fresh pre-allocated pipeline & NumDelegator generators, then invoke compiled
    //    `drainGen` directly with `vm.jit_gen_entries_ptr` populated (bypassing `eval -> sync_jit_ptrs()`
    //    which currently resets to empty `jit_gen_raw_ptrs` until W1-C merges).
    let pipe_val = jvm.eval("makePipeline(200, 40)").unwrap();
    let expected_pipe = jvm.eval("runPipeline(200, 40)").unwrap();
    let num_gen_val = jvm.eval("(new NumDelegator(5)).runNum(25)").unwrap();
    let expected_num = jvm.eval("drainGen((new NumDelegator(5)).runNum(25))").unwrap();

    let range_chunk = jvm
        .program
        .chunks
        .iter()
        .position(|c| c.name.is_some_and(|a| jvm.interner.resolve(a) == "range"))
        .expect("range chunk");
    let leaf_num_chunk = jvm
        .program
        .chunks
        .iter()
        .position(|c| c.name.is_some_and(|a| jvm.interner.resolve(a) == "leafNum"))
        .expect("leafNum chunk");
    let drain_chunk = jvm
        .program
        .chunks
        .iter()
        .position(|c| c.name.is_some_and(|a| jvm.interner.resolve(a) == "drainGen"))
        .expect("drainGen chunk");
    let drain_fn = jvm
        .jit_entries
        .get(drain_chunk)
        .copied()
        .flatten()
        .expect("drainGen must be compiled to Baseline JitFn");

    let mut raw_table = vec![0usize; jvm.program.chunks.len()];
    let mut range_real = 0usize;
    let mut leaf_num_real = 0usize;
    for &(cidx, addr) in ge.lock().unwrap().iter() {
        if cidx < raw_table.len() {
            raw_table[cidx] = addr;
            if cidx == range_chunk {
                range_real = addr;
            }
            if cidx == leaf_num_chunk {
                leaf_num_real = addr;
            }
        }
    }
    assert_ne!(range_real, 0, "range generator must be compiled");
    assert_ne!(leaf_num_real, 0, "leafNum generator must be compiled");

    DIRECT_GEN_REAL_FN.store(range_real, Ordering::Release);
    DIRECT_GEN_TRAMPOLINE_HITS.store(0, Ordering::Release);
    raw_table[range_chunk] = direct_gen_trampoline as *const () as usize;

    FUSED_YS_REAL_FN.store(leaf_num_real, Ordering::Release);
    FUSED_YS_TRAMPOLINE_HITS.store(0, Ordering::Release);
    raw_table[leaf_num_chunk] = fused_ys_trampoline as *const () as usize;

    // Bump `ic_valid_epoch` so `FusedCalleeSlot` for `NumDelegator.leafNum` resolves freshly
    // through `vm.jit_gen_entries_ptr[leaf_num_chunk]` (picking up our trampoline)!
    jvm.ic_valid_epoch = jvm.ic_valid_epoch.wrapping_add(1);
    jvm.jit_gen_entries_ptr = raw_table.as_ptr();
    jvm.jit_gen_entries_len = raw_table.len();
    jvm.jit_depth = 1;

    let pipe_arg = [pipe_val.bits()];
    let direct_pipe = Value::from_bits(drain_fn(
        &mut jvm as *mut Vm,
        Value::UNDEFINED.bits(),
        pipe_arg.as_ptr(),
        1,
    ));

    // Re-arm `jit_gen_entries_ptr` before `direct_num` (early return in `takeGen` invokes
    // `baseline_iter_close` -> `sync_jit_ptrs()`, which resets to empty `jit_gen_raw_ptrs` pre-W1-C).
    jvm.jit_gen_entries_ptr = raw_table.as_ptr();
    jvm.jit_gen_entries_len = raw_table.len();
    let num_arg = [num_gen_val.bits()];
    let direct_num = Value::from_bits(drain_fn(
        &mut jvm as *mut Vm,
        Value::UNDEFINED.bits(),
        num_arg.as_ptr(),
        1,
    ));

    jvm.jit_depth = 0;
    jvm.jit_gen_entries_ptr = std::ptr::null();
    jvm.jit_gen_entries_len = 0;

    assert_eq!(
        direct_pipe, expected_pipe,
        "direct vm.jit_gen_entries_ptr 4-stage pipeline mismatch"
    );
    assert_eq!(
        direct_num, expected_num,
        "direct vm.jit_gen_entries_ptr fused yield* with prologue masks mismatch"
    );
    let range_hits = DIRECT_GEN_TRAMPOLINE_HITS.load(Ordering::Relaxed);
    assert!(
        range_hits >= 80,
        "expected >= 80 direct dispatches via vm.jit_gen_entries_ptr[range], got {range_hits}"
    );
    let fused_hits = FUSED_YS_TRAMPOLINE_HITS.load(Ordering::Relaxed);
    assert_eq!(
        fused_hits, 25,
        "expected exactly 25 fused yield* dispatches via vm.jit_gen_entries_ptr[leafNum], got {fused_hits}"
    );
}

// ============================================================================
// 4. 2-Way Set-Associative `PropStubCache` Probe (`idx` + `idx ^ 1`)
// ============================================================================

#[test]
fn prop_stub_cache_two_way_probe_hits_way0_and_way1_and_guards_proto_epoch() {
    let (mut vm, cn, cg, _) = make_vm();
    vm.eval(
        r#"
        // 8 distinct shapes so 4-way `PropIcCell` overflows into megamorphic `PropStubCache`!
        globalThis.__objs = [
            { target: 100 },
            { a: 1, target: 101 },
            { b: 1, target: 102 },
            { c: 1, target: 103 },
            { d: 1, target: 104 },
            { e: 1, target: 105 },
            { f: 1, target: 106 },
            { g: 1, target: 107 },
        ];
        globalThis.__protoHolder = { pval: 777 };
        globalThis.__protoChild = Object.create(globalThis.__protoHolder);
        globalThis.__protoChild.tag = 1;

        function readTarget(o) { return o.target; }
        function readPval(o) { return o.pval; }
        function* genReadTarget(arr) {
            let s = 0;
            for (let i = 0; i < arr.length; i++) {
                s += arr[i].target;
                yield s;
            }
            return s;
        }

        // Warm up past 4-way PropIcCell so `readTarget` & `genReadTarget` populate PropStubCache!
        for (let r = 0; r < 6; r++) {
            for (let i = 0; i < __objs.length; i++) readTarget(__objs[i]);
            for (const _v of genReadTarget(__objs)) {}
            readPval(__protoChild);
            readPval({ a: 1, pval: 1 });
            readPval({ b: 1, pval: 2 });
            readPval({ c: 1, pval: 3 });
            readPval({ d: 1, pval: 4 });
            readPval({ e: 1, pval: 5 });
        }
    "#,
    )
    .unwrap();
    assert!(cn.load(Ordering::Relaxed) >= 2);
    assert!(cg.load(Ordering::Relaxed) >= 1);

    // Pick `__objs[0]` (which was evicted out of the 4-way MRU PropIcCell by `__objs[4..8]`!)
    let arr_oid = global_oid(&vm, "__objs");
    let arr_aid = vm.heap.objects[arr_oid as usize].extra as usize;
    let obj0_oid = vm.heap.arrays[arr_aid][0].as_obj_id().unwrap();
    let obj0_shape = vm.heap.objects[obj0_oid as usize].shape;
    let target_atom = vm.interner.lookup("target").unwrap();

    // Place a colliding dummy entry in Way 0 (`idx`) and place `obj0`'s real entry in Way 1 (`idx ^ 1`)!
    let idx = prop_stub_index(obj0_shape, target_atom.0);
    let partner = idx ^ 1;
    let dummy_sentinel = PropStubEntry {
        shape_id: 0xDEAD_BEEF,
        atom_id: target_atom.0,
        enc: 0,
        proto_oid: u32::MAX,
    };
    let obj0_entry = PropStubEntry {
        shape_id: obj0_shape,
        atom_id: target_atom.0,
        enc: 0, // slot 0 (`target` is the sole property of `__objs[0]`)
        proto_oid: u32::MAX,
    };
    unsafe {
        *vm.prop_stub_cache_ptr.add(idx) = dummy_sentinel;
        *vm.prop_stub_cache_ptr.add(partner) = obj0_entry;
    }

    // Read `__objs[0].target` via `readTarget` (misses 4-way PropIcCell -> probes Way 0 -> HITS Way 1!).
    let v = vm.eval("readTarget(__objs[0])").unwrap();
    assert_eq!(v, Value::from_int(100));
    // Prove Way 1 hit inline (did NOT fall back to `baseline_get_prop_fill_ic`, which would overwrite `cache[idx]`!):
    let way0_after = unsafe { *vm.prop_stub_cache_ptr.add(idx) };
    assert_eq!(
        way0_after.shape_id, 0xDEAD_BEEF,
        "Way 1 partner probe should have hit inline without falling back to slow path!"
    );

    // Also test a negative-lookup (`PROP_STUB_MISSING`) entry placed in Way 1!
    let missing_obj_oid = global_oid(&vm, "__protoChild");
    let missing_shape = vm.heap.objects[missing_obj_oid as usize].shape;
    let m_idx = prop_stub_index(missing_shape, target_atom.0);
    let m_partner = m_idx ^ 1;
    unsafe {
        *vm.prop_stub_cache_ptr.add(m_idx) = dummy_sentinel;
        *vm.prop_stub_cache_ptr.add(m_partner) = PropStubEntry {
            shape_id: missing_shape,
            atom_id: target_atom.0,
            enc: 0,
            proto_oid: PROP_STUB_MISSING,
        };
    }
    vm.prop_stub_epoch = vm.proto_epoch;
    let mv = vm.eval("readTarget(__protoChild)").unwrap();
    assert_eq!(mv, Value::UNDEFINED);
    assert_eq!(
        unsafe { (*vm.prop_stub_cache_ptr.add(m_idx)).shape_id },
        0xDEAD_BEEF,
        "Way 1 negative-lookup stub should have hit inline!"
    );

    // Mutate prototype (`__protoHolder.target = 999`) -> bumps `proto_epoch`, invalidating Way 1 stub!
    let mv2 = vm
        .eval("__protoHolder.target = 999; readTarget(__protoChild)")
        .unwrap();
    assert_eq!(
        mv2,
        Value::from_int(999),
        "proto_epoch bump must invalidate stale Way 1 negative stub!"
    );
}

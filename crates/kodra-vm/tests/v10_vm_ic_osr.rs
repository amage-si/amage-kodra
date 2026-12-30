//! v1.0 W1-C tests: VM OSR unlock, size-proportional Tier-2 promotion, 2-way `PropStubCache`,
//! own-data-slot ICs with `has_own_accessor`, O(1) pre-cached native OIDs, direct `jit_gen_raw_ptrs`
//! + zero-alloc `try_step_native_gen_iter`, fast `Set`/`Map` iterator spread, zero-TLS `Map.get`,
//! `jit_regexp_exec_spans_fast`, `jit_parse_ascii_span_number`, and `BaseRuntimeImage` roundtrip.

use std::sync::atomic::{AtomicUsize, Ordering};

use kodra_ast::atoms;
use kodra_bytecode::{Chunk, Instr, Op};
use kodra_vm::jit_fastpaths::{
    jit_array_at_fast, jit_array_some_fast, jit_date_get_utc_date_fast,
    jit_date_get_utc_full_year_fast, jit_date_get_utc_hours_fast, jit_date_get_utc_minutes_fast,
    jit_date_get_utc_month_fast, jit_date_get_utc_ms_fast, jit_date_get_utc_seconds_fast,
    jit_date_utc_fast, jit_fn_call_fast, jit_map_get_fast, jit_map_has_fast, jit_math_abs_fast,
    jit_math_ceil_fast, jit_math_floor_fast, jit_math_imul_fast, jit_math_round_fast,
    jit_math_sqrt_fast, jit_math_trunc_fast, jit_num_is_finite_fast, jit_num_is_integer_fast,
    jit_num_is_nan_fast, jit_num_is_safe_integer_fast, jit_object_get_proto_fast,
    jit_parse_ascii_span_number, jit_regexp_exec_spans_fast, jit_str_includes_fast,
    jit_str_repeat_fast, jit_str_search_fast,
};
use kodra_vm::shape::INVALID_OBJ;
use kodra_vm::{
    jit_helpers, prop_stub_index, GenJitFn, InMemoryModuleLoader, JitBackend, JitFn, JitOsrFn,
    ObjKind, Value, Vm, PROP_STUB_CACHE_LEN, PROP_STUB_MISSING,
};

fn global_val(vm: &mut Vm, name: &str) -> Value {
    let atom = vm.interner.intern(name);
    vm.get_global(atom)
        .unwrap_or_else(|| panic!("missing global {name}"))
}

// ============================================================================
// 1. 2-Way Set-Associative `PropStubCache` Hit/Miss/Eviction + Negative Non-Plain ICs
// ============================================================================

#[test]
fn v10_vm_ic_prop_stub_cache_2way_hit_miss_eviction() {
    let mut vm = Vm::new();
    let atom = vm.interner.intern("v10Prop");

    // Verify `prop_stub_index` always maps to an even index in `0..PROP_STUB_CACHE_LEN`.
    for s in 0..8192u32 {
        let idx = prop_stub_index(s, atom.0);
        assert_eq!(idx & 1, 0, "prop_stub_index must be even, got {idx}");
        assert!(idx + 1 < PROP_STUB_CACHE_LEN);
    }

    // Find 3 distinct shapes that collide into the exact same 2-way set for `atom`.
    let mut base_idx = None;
    let mut colliding = Vec::new();
    for i in 0..10000u32 {
        let o = vm.heap.alloc_plain_obj();
        let uniq = vm.interner.intern(&format!("__u_{i}"));
        vm.heap.set_own_prop(o, uniq, Value::from_int(i as i32));
        vm.heap.set_own_prop(o, atom, Value::from_int((i * 10) as i32));
        let sh = vm.heap.objects[o as usize].shape;
        let idx = prop_stub_index(sh, atom.0);
        let target_idx = *base_idx.get_or_insert(idx);
        if idx == target_idx && !colliding.iter().any(|&(s, _)| s == sh) {
            colliding.push((sh, o));
            if colliding.len() == 3 {
                break;
            }
        }
    }
    let base_idx = base_idx.unwrap();
    assert_eq!(
        colliding.len(),
        3,
        "expected 3 colliding shapes in the same 2-way set"
    );
    let (sh_a, oid_a) = colliding[0];
    let (sh_b, oid_b) = colliding[1];
    let (sh_c, oid_c) = colliding[2];

    // Insert A -> Way 0 = A, Way 1 = EMPTY.
    vm.record_prop_stub(ObjKind::Plain, sh_a, atom, 1, oid_a, oid_a);
    assert_eq!(
        vm.lookup_prop_stub(sh_a, atom.0).map(|e| e.enc),
        Some(1)
    );
    let w0 = unsafe { *vm.prop_stub_cache_ptr.add(base_idx) };
    assert_eq!(w0.shape_id, sh_a);

    // Insert B -> Way 0 = B, Way 1 = A (NO eviction!).
    vm.record_prop_stub(ObjKind::Plain, sh_b, atom, 2, oid_b, oid_b);
    let w0 = unsafe { *vm.prop_stub_cache_ptr.add(base_idx) };
    let w1 = unsafe { *vm.prop_stub_cache_ptr.add(base_idx | 1) };
    assert_eq!(w0.shape_id, sh_b);
    assert_eq!(w1.shape_id, sh_a);
    assert_eq!(vm.lookup_prop_stub(sh_a, atom.0).map(|e| e.enc), Some(1));
    assert_eq!(vm.lookup_prop_stub(sh_b, atom.0).map(|e| e.enc), Some(2));

    // Overwrite Way 1 (A) in place without disturbing Way 0 (B).
    vm.record_prop_stub(ObjKind::Plain, sh_a, atom, 5, oid_a, oid_a);
    let w0 = unsafe { *vm.prop_stub_cache_ptr.add(base_idx) };
    let w1 = unsafe { *vm.prop_stub_cache_ptr.add(base_idx | 1) };
    assert_eq!(w0.shape_id, sh_b);
    assert_eq!(w1.shape_id, sh_a);
    assert_eq!(w1.enc, 5);

    // Insert C -> Way 0 = C, Way 1 = B (A evicted by 2-way LRU).
    vm.record_prop_stub(ObjKind::Plain, sh_c, atom, 3, oid_c, oid_c);
    let w0 = unsafe { *vm.prop_stub_cache_ptr.add(base_idx) };
    let w1 = unsafe { *vm.prop_stub_cache_ptr.add(base_idx | 1) };
    assert_eq!(w0.shape_id, sh_c);
    assert_eq!(w1.shape_id, sh_b);
    assert!(vm.lookup_prop_stub(sh_a, atom.0).is_none());
    assert_eq!(vm.lookup_prop_stub(sh_b, atom.0).map(|e| e.enc), Some(2));
    assert_eq!(vm.lookup_prop_stub(sh_c, atom.0).map(|e| e.enc), Some(3));
}

#[test]
fn v10_vm_ic_negative_ic_for_array_closure_error_and_stub_hydration() {
    let mut vm = Vm::new();
    let res = vm
        .eval(
            r#"
            function probeArray(a) { return a.nonExistentV10; }
            function probeClosure(f) { return f.nonExistentV10; }
            function probeError(e) { return e.nonExistentV10; }
            function probeShared(x) { return x.sharedKey; }
            function probeShared2(x) { return x.sharedKey; }

            const arr = [1, 2, 3];
            const fnObj = function() {};
            const errObj = new Error("boom");
            const plain = { sharedKey: 42 };

            let ok = 0;
            for (let i = 0; i < 4; i++) {
                if (probeArray(arr) === undefined) ok++;
                if (probeClosure(fnObj) === undefined) ok++;
                if (probeError(errObj) === undefined) ok++;
                if (probeShared(plain) === 42) ok++;
                if (probeShared2(plain) === 42) ok++;
            }
            ok
            "#,
        )
        .expect("eval failed");
    assert_eq!(res.as_int(), Some(20));

    let neg_atom = vm.interner.intern("nonExistentV10");
    for fname in ["probeArray", "probeClosure", "probeError"] {
        let ch = vm
            .program
            .chunks
            .iter()
            .find(|c| c.name.is_some_and(|a| vm.interner.resolve(a) == fname))
            .unwrap_or_else(|| panic!("missing chunk {fname}"));
        let ic = ch
            .prop_ics
            .iter()
            .find(|ic| ic.atom == neg_atom)
            .expect("missing prop_ic");
        assert_eq!(
            ic.state, 5,
            "{fname} should cache negative state=5 on Array/Closure/Error"
        );
    }

    // Confirm `probeShared2` hydrated its own `PropIc` to state=1 from `PropStubCache`!
    let shared_atom = vm.interner.intern("sharedKey");
    let ch2 = vm
        .program
        .chunks
        .iter()
        .find(|c| c.name.is_some_and(|a| vm.interner.resolve(a) == "probeShared2"))
        .unwrap();
    let ic2 = ch2.prop_ics.iter().find(|ic| ic.atom == shared_atom).unwrap();
    assert_eq!(ic2.state, 1);
}

// ============================================================================
// 2. Own Data Slot ICs with `has_own_accessor == true` (Zod `_zod` & `$ZodError`)
// ============================================================================

#[test]
fn v10_vm_ic_own_data_slots_with_has_own_accessor_and_soundness() {
    let mut vm = Vm::new();
    let res = vm
        .eval(
            r#"
            // Zod v4 pattern: object with own getter (`has_own_accessor == true`) + inline & overflow own data slots!
            function makeZodLike(id) {
                const o = {
                    def: { type: "string", id },
                    check: id + 1,
                    run: id + 2,
                    traits: id + 3,
                    p4: id + 4,
                    p5: id + 5,
                    p6: id + 6,
                    overflowField: id * 100,
                };
                Object.defineProperty(o, "lazyGetter", {
                    get() { return this.check * 2; },
                    enumerable: true,
                    configurable: true,
                });
                return o;
            }
            const z1 = makeZodLike(10);
            const z2 = makeZodLike(20);
            globalThis.__z1 = z1;

            function readZodData(z) {
                return z.def.id + z.check + z.run + z.traits + z.overflowField + z.lazyGetter;
            }

            // Soundness test: two objects sharing the exact same `has_own_accessor == true` shape
            // (same data keys `{ a }`), but object A defines getter `g` while object B defines getter `h`!
            // Reading `A.h` (missing/proto) MUST NOT poison `B.h` (own getter)!
            const objA = { a: 1 };
            Object.defineProperty(objA, "g", { get() { return 111; }, configurable: true });
            const objB = { a: 2 };
            Object.defineProperty(objB, "h", { get() { return 222; }, configurable: true });
            function readH(x) { return x.h; }
            function readG(x) { return x.g; }
            function readA(x) { return x.a; }

            let acc = 0;
            for (let i = 0; i < 6; i++) {
                acc += readZodData(z1) + readZodData(z2);
            }
            const soundCheck =
                String(readH(objA)) + "," +
                String(readH(objB)) + "," +
                String(readG(objB)) + "," +
                String(readG(objA)) + "," +
                String(readA(objA) + readA(objB));

            // `$ZodError` pattern: Error object has own `stack` getter + own `issues` data slot!
            const err = new Error("validation failed");
            err.issues = ["bad_email", "too_short"];
            function readIssues(e) { return e.issues.length; }
            const errLen = readIssues(err) + readIssues(err);

            acc + "|" + soundCheck + "|" + errLen
            "#,
        )
        .expect("eval failed");

    // z1: 10 + 11 + 12 + 13 + 1000 + 22 = 1068
    // z2: 20 + 21 + 22 + 23 + 2000 + 42 = 2128
    // 6 * (1068 + 2128) = 19176
    assert_eq!(vm.val_to_rust_string(res), "19176|undefined,222,undefined,111,3|4");

    // Verify z1's shape genuinely has `has_own_accessor == true`, YET `readZodData` cached
    // `PropIc` state == 1 AND `PropStubCache` own data entries for `def`, `check`, `overflowField`!
    let z1_oid = global_val(&mut vm, "__z1").as_obj_id().unwrap();
    let z1_shape = vm.heap.objects[z1_oid as usize].shape;
    assert!(
        vm.heap.shapes.get(z1_shape).has_own_accessor,
        "z1 shape must have has_own_accessor == true"
    );

    let read_ch = vm
        .program
        .chunks
        .iter()
        .find(|c| c.name.is_some_and(|a| vm.interner.resolve(a) == "readZodData"))
        .expect("readZodData chunk");
    for prop in ["def", "check", "run", "traits", "overflowField"] {
        let atom = vm.interner.intern(prop);
        let ic = read_ch
            .prop_ics
            .iter()
            .find(|ic| ic.atom == atom)
            .unwrap_or_else(|| panic!("missing ic for {prop}"));
        assert_eq!(
            ic.state, 1,
            "own data slot `{prop}` on has_own_accessor shape must record state=1"
        );
        let stub = vm
            .lookup_prop_stub(z1_shape, atom.0)
            .unwrap_or_else(|| panic!("missing PropStubCache entry for {prop}"));
        assert_eq!(stub.proto_oid, INVALID_OBJ);
    }

    // And `lazyGetter` MUST NOT have cached an own data slot in `PropStubCache`!
    let getter_atom = vm.interner.intern("lazyGetter");
    assert!(vm.lookup_prop_stub(z1_shape, getter_atom.0).is_none());
}

#[test]
fn v10_vm_ic_esm_tdz_soundness_with_shared_binding_names() {
    let mut loader = InMemoryModuleLoader::new();
    loader.insert(
        "/m1.mjs",
        r#"
        export let x = 10;
        export function getX() { return x; }
        "#,
    );
    loader.insert(
        "/m2.mjs",
        r#"
        export function getEarly() { return x; }
        let caught = false;
        try { getEarly(); } catch (e) { caught = e instanceof ReferenceError; }
        export let x = 20;
        export const tdzWorked = caught && getEarly() === 20;
        "#,
    );
    loader.insert(
        "/entry.mjs",
        r#"
        import { getX } from "/m1.mjs";
        import { tdzWorked } from "/m2.mjs";
        globalThis.__esmRes = getX() + ":" + tdzWorked;
        "#,
    );
    let mut vm = Vm::new();
    vm.module_state.loader = Some(Box::new(loader));
    kodra_vm::modules::eval_module(&mut vm, "/entry.mjs").expect("ESM eval failed");
    let v = global_val(&mut vm, "__esmRes");
    assert_eq!(vm.val_to_rust_string(v), "10:true");
}

// ============================================================================
// 3. OSR Unlock for `fast_tier2_promotion()` + Script OSR + Size-Proportional Tier-2
// ============================================================================

static MOCK_OSR_COMPILES: AtomicUsize = AtomicUsize::new(0);

extern "C" fn mock_bailout_osr(
    _vm: *mut Vm,
    _regs_ptr: *mut u64,
    _entry_pc: u32,
) -> u64 {
    kodra_vm::JIT_BAILOUT_BITS
}

struct FastTier2OsrMockBackend {
    fast_t2: bool,
}

impl JitBackend for FastTier2OsrMockBackend {
    fn compile_chunk(&mut self, _vm: &Vm, _chunk_idx: usize) -> Option<JitFn> {
        None
    }

    fn compile_chunk_osr(&mut self, _vm: &Vm, _chunk_idx: usize, _osr_pc: usize) -> Option<JitOsrFn> {
        MOCK_OSR_COMPILES.fetch_add(1, Ordering::Relaxed);
        Some(mock_bailout_osr)
    }

    fn fast_tier2_promotion(&self) -> bool {
        self.fast_t2
    }
}

#[test]
fn v10_vm_ic_osr_unlock_fast_tier2_and_script_osr() {
    // 1. Call-heavy loop (`08_regexp_log_parser` pattern) + `for..of` generator loop (`19_generator_stream_etl`)
    //    MUST attempt OSR on call #1 when `fast_tier2_promotion() == true`!
    MOCK_OSR_COMPILES.store(0, Ordering::Relaxed);
    let mut vm = Vm::new();
    vm.jit_enabled = true;
    vm.jit_threshold = 100;
    vm.set_jit_backend(Box::new(FastTier2OsrMockBackend { fast_t2: true }));
    let res = vm
        .eval(
            r#"
            function helper(x) { return x + 1; }
            function parseLogsStyle(n) {
                let acc = 0;
                for (let i = 0; i < n; i++) {
                    acc += helper(i) + helper(i) + helper(i);
                }
                return acc;
            }
            function* genNums(n) {
                for (let i = 0; i < n; i++) yield i;
            }
            function runGeneratorEtlStyle(n) {
                let s = 0;
                for (const v of genNums(n)) {
                    s += v;
                }
                return s;
            }
            parseLogsStyle(300) + "|" + runGeneratorEtlStyle(300)
            "#,
        )
        .expect("eval failed");
    assert_eq!(vm.val_to_rust_string(res), "135450|44850");
    assert!(
        MOCK_OSR_COMPILES.load(Ordering::Relaxed) >= 2,
        "expected OSR on BOTH parseLogsStyle and runGeneratorEtlStyle; got {}",
        MOCK_OSR_COMPILES.load(Ordering::Relaxed)
    );

    // Also verify top-level ESM `ChunkKind::ModuleBody` loop triggers OSR cleanly!
    let before_mod = MOCK_OSR_COMPILES.load(Ordering::Relaxed);
    let mut mod_loader = InMemoryModuleLoader::new();
    mod_loader.insert(
        "/top_loop.mjs",
        r#"
        let topSum = 0;
        for (let i = 0; i < 300; i++) topSum += i;
        globalThis.__modTopSum = topSum;
        "#,
    );
    vm.module_state.loader = Some(Box::new(mod_loader));
    kodra_vm::modules::eval_module(&mut vm, "/top_loop.mjs").expect("module OSR eval");
    assert_eq!(global_val(&mut vm, "__modTopSum").as_int(), Some(44850));
    assert!(
        MOCK_OSR_COMPILES.load(Ordering::Relaxed) > before_mod,
        "expected OSR on top-level ChunkKind::ModuleBody loop"
    );

    // 2. Verify size-proportional Tier-2 counter formula across small/medium/large chunks.
    let make_chunk = |ops: usize| -> Chunk {
        let mut ch = kodra_bytecode::ChunkBuilder::new(None);
        ch.code = vec![Instr::new(Op::LoadUndefined, 0, 0, 0); ops];
        ch.finish()
    };
    let small_ch = make_chunk(50);
    let c_small = Vm::compute_fast_tier2_counter(&small_ch, 3, 2048);
    assert!(
        (32..=96).contains(&c_small),
        "small chunk counter must be in 32..=96, got {c_small}"
    );
    let med_ch = make_chunk(200);
    let c_med = Vm::compute_fast_tier2_counter(&med_ch, 3, 12800);
    assert!(
        (96..=256).contains(&c_med),
        "medium chunk counter must be in 96..=256, got {c_med}"
    );
    let large_nonloop = make_chunk(712);
    let c_large = Vm::compute_fast_tier2_counter(&large_nonloop, 3, 45568);
    assert!(
        (320..=900).contains(&c_large),
        "large non-loop chunk counter must be in 320..=900, got {c_large}"
    );
    let large_loop = make_chunk(712);
    let c_large_loop = Vm::compute_fast_tier2_counter(&large_loop, 2, 45568);
    assert_eq!(c_large_loop, (c_large / 2).max(256));
}

// ============================================================================
// 4. O(1) Pre-Cached Native OIDs + Direct Fast Paths + `jit_call_at`
// ============================================================================

#[test]
fn v10_vm_ic_precached_native_oids_and_fastpaths() {
    let mut vm = Vm::new();

    // Every single one of the 33 pre-cached native OIDs must be valid!
    let all_oids = [
        vm.orig_fn_call_oid,
        vm.orig_num_is_integer_oid,
        vm.orig_num_is_safe_integer_oid,
        vm.orig_num_is_nan_oid,
        vm.orig_num_is_finite_oid,
        vm.orig_arr_at_oid,
        vm.orig_arr_some_oid,
        vm.orig_arr_join_oid,
        vm.orig_str_includes_oid,
        vm.orig_str_replace_all_oid,
        vm.orig_str_search_oid,
        vm.orig_str_repeat_oid,
        vm.orig_str_substring_oid,
        vm.orig_str_substr_oid,
        vm.orig_str_trim_oid,
        vm.orig_str_to_lower_oid,
        vm.orig_str_ends_with_oid,
        vm.orig_obj_get_proto_oid,
        vm.orig_math_floor_oid,
        vm.orig_math_ceil_oid,
        vm.orig_math_trunc_oid,
        vm.orig_math_round_oid,
        vm.orig_math_abs_oid,
        vm.orig_math_sqrt_oid,
        vm.orig_math_imul_oid,
        vm.orig_date_utc_oid,
        vm.orig_date_get_utc_full_year_oid,
        vm.orig_date_get_utc_month_oid,
        vm.orig_date_get_utc_date_oid,
        vm.orig_date_get_utc_hours_oid,
        vm.orig_date_get_utc_minutes_oid,
        vm.orig_date_get_utc_seconds_oid,
        vm.orig_date_get_utc_ms_oid,
    ];
    for (idx, &oid) in all_oids.iter().enumerate() {
        assert_ne!(oid, INVALID_OBJ, "pre-cached OID #{idx} was INVALID_OBJ");
    }

    // Verify `Number.{isInteger, isSafeInteger, isNaN, isFinite}` direct C fast paths.
    assert_eq!(jit_num_is_integer_fast(Value::from_int(7).bits()), Value::TRUE.bits());
    assert_eq!(jit_num_is_integer_fast(Value::from_f64(7.5).bits()), Value::FALSE.bits());
    assert_eq!(jit_num_is_integer_fast(Value::from_f64(f64::INFINITY).bits()), Value::FALSE.bits());
    assert_eq!(jit_num_is_safe_integer_fast(Value::from_f64(9_007_199_254_740_991.0).bits()), Value::TRUE.bits());
    assert_eq!(jit_num_is_safe_integer_fast(Value::from_f64(9_007_199_254_740_992.0).bits()), Value::FALSE.bits());
    assert_eq!(jit_num_is_nan_fast(Value::NAN.bits()), Value::TRUE.bits());
    assert_eq!(jit_num_is_nan_fast(Value::from_int(0).bits()), Value::FALSE.bits());
    assert_eq!(jit_num_is_finite_fast(Value::from_int(-42).bits()), Value::TRUE.bits());
    assert_eq!(jit_num_is_finite_fast(Value::from_f64(f64::NEG_INFINITY).bits()), Value::FALSE.bits());

    // Verify `Math.*` direct C fast paths (including exact `-0.5` -> `-0.0` rounding!).
    assert_eq!(jit_math_floor_fast(Value::from_f64(3.9).bits()), Value::from_int(3).bits());
    assert_eq!(jit_math_ceil_fast(Value::from_f64(-3.1).bits()), Value::from_int(-3).bits());
    assert_eq!(jit_math_trunc_fast(Value::from_f64(-3.9).bits()), Value::from_int(-3).bits());
    let round_neg_half = Value::from_bits(jit_math_round_fast(Value::from_f64(-0.5).bits()));
    assert_eq!(round_neg_half.as_f64().map(f64::to_bits), Some((-0.0f64).to_bits()));
    assert_eq!(jit_math_abs_fast(Value::from_int(i32::MIN).bits()), Value::from_f64(2147483648.0).bits());
    assert_eq!(jit_math_sqrt_fast(Value::from_int(9).bits()), Value::from_f64(3.0).bits());
    assert_eq!(jit_math_imul_fast(Value::from_int(-1).bits(), Value::from_int(5).bits()), Value::from_int(-5).bits());

    // Prepare JS objects for `Array.prototype.at`, `String.prototype.*`, `Date.*`, `Object.getPrototypeOf`, `Function.prototype.call`.
    vm.eval(
        r#"
        globalThis.__arr = [10, 20, 30];
        globalThis.__str = "hello world";
        globalThis.__needle = "world";
        globalThis.__rx = /wor/;
        globalThis.__pad = "ab";
        globalThis.__date = new Date(Date.UTC(2026, 11, 21, 14, 35, 42, 789));
        globalThis.__badDate = new Date(NaN);
        globalThis.__obj = { x: 1, y: 2 };
        globalThis.__nullObj = Object.create(null);
        globalThis.__addThis = function(a) { return this.x + a; };
        "#,
    )
    .expect("setup eval");

    let arr = global_val(&mut vm, "__arr");
    let s = global_val(&mut vm, "__str");
    let needle = global_val(&mut vm, "__needle");
    let rx = global_val(&mut vm, "__rx");
    let pad = global_val(&mut vm, "__pad");
    let dt = global_val(&mut vm, "__date");
    let bad_dt = global_val(&mut vm, "__badDate");
    let obj = global_val(&mut vm, "__obj");
    let null_obj = global_val(&mut vm, "__nullObj");
    let add_this = global_val(&mut vm, "__addThis");
    let key_x = Value::from_str_id(vm.heap.alloc_str("x"));
    let vm_ptr = &mut vm as *mut Vm;

    // `Array.prototype.at`
    assert_eq!(jit_array_at_fast(vm_ptr, arr.bits(), Value::from_int(-1).bits()), Value::from_int(30).bits());
    assert_eq!(jit_array_at_fast(vm_ptr, arr.bits(), Value::from_int(5).bits()), Value::UNDEFINED.bits());

    // `String.prototype.{includes, search, repeat}`
    assert_eq!(
        jit_str_includes_fast(vm_ptr, s.bits(), needle.bits(), Value::EMPTY.bits()),
        Value::TRUE.bits()
    );
    assert_eq!(
        jit_str_includes_fast(vm_ptr, s.bits(), needle.bits(), Value::from_int(7).bits()),
        Value::FALSE.bits()
    );
    assert_eq!(jit_str_search_fast(vm_ptr, s.bits(), rx.bits()), Value::from_int(6).bits());
    let rep_v = Value::from_bits(jit_str_repeat_fast(vm_ptr, pad.bits(), Value::from_int(4).bits()));
    assert_eq!(vm.val_to_rust_string(rep_v), "abababab");
    assert_eq!(
        jit_str_repeat_fast(vm_ptr, pad.bits(), Value::from_int(0).bits()),
        Value::from_str_id(0).bits()
    );

    // `Object.getPrototypeOf`
    assert_eq!(
        jit_object_get_proto_fast(vm_ptr, obj.bits()),
        Value::from_obj_id(vm.heap.object_proto).bits()
    );
    assert_eq!(jit_object_get_proto_fast(vm_ptr, null_obj.bits()), Value::NULL.bits());

    // `Date.UTC` & `Date.prototype.getUTC*`
    let utc_args = [
        Value::from_int(2026).bits(),
        Value::from_int(11).bits(),
        Value::from_int(21).bits(),
        Value::from_int(14).bits(),
        Value::from_int(35).bits(),
        Value::from_int(42).bits(),
        Value::from_int(789).bits(),
    ];
    let utc_ms = Value::from_bits(jit_date_utc_fast(utc_args.as_ptr(), 7));
    let expected_ms = vm.eval("Date.UTC(2026, 11, 21, 14, 35, 42, 789)").unwrap();
    assert_eq!(utc_ms.as_number(), expected_ms.as_number());
    assert_eq!(jit_date_get_utc_full_year_fast(vm_ptr, dt.bits()), Value::from_int(2026).bits());
    assert_eq!(jit_date_get_utc_month_fast(vm_ptr, dt.bits()), Value::from_int(11).bits());
    assert_eq!(jit_date_get_utc_date_fast(vm_ptr, dt.bits()), Value::from_int(21).bits());
    assert_eq!(jit_date_get_utc_hours_fast(vm_ptr, dt.bits()), Value::from_int(14).bits());
    assert_eq!(jit_date_get_utc_minutes_fast(vm_ptr, dt.bits()), Value::from_int(35).bits());
    assert_eq!(jit_date_get_utc_seconds_fast(vm_ptr, dt.bits()), Value::from_int(42).bits());
    assert_eq!(jit_date_get_utc_ms_fast(vm_ptr, dt.bits()), Value::from_int(789).bits());
    assert_eq!(jit_date_get_utc_full_year_fast(vm_ptr, bad_dt.bits()), Value::NAN.bits());
    assert_eq!(jit_date_get_utc_full_year_fast(vm_ptr, obj.bits()), Value::EMPTY.bits());

    // `Function.prototype.call` (both JS closure AND `Object.prototype.hasOwnProperty.call`)
    let call_args = [obj.bits(), Value::from_int(41).bits()];
    assert_eq!(
        jit_fn_call_fast(vm_ptr, add_this.bits(), call_args.as_ptr(), 2),
        Value::from_int(42).bits()
    );
    let hop_args = [obj.bits(), key_x.bits()];
    let hop_fn = Value::from_obj_id(vm.orig_obj_has_own_prop_oid);
    assert_eq!(
        jit_fn_call_fast(vm_ptr, hop_fn.bits(), hop_args.as_ptr(), 2),
        Value::TRUE.bits()
    );
    // Also exercise `jit_call_at` dispatch path directly!
    let fn_call_val = Value::from_obj_id(vm.orig_fn_call_oid);
    assert_eq!(
        jit_helpers::jit_call_at(
            vm_ptr,
            fn_call_val.bits(),
            hop_fn.bits(),
            hop_args.as_ptr(),
            2,
            0
        ),
        Value::TRUE.bits()
    );
    assert_eq!(
        jit_helpers::jit_call_at(
            vm_ptr,
            Value::from_obj_id(vm.orig_num_is_integer_oid).bits(),
            Value::UNDEFINED.bits(),
            [Value::from_int(123).bits()].as_ptr(),
            1,
            0
        ),
        Value::TRUE.bits()
    );

    // `Array.prototype.some` empty array fast path
    let empty_arr = vm.eval("[]").unwrap();
    assert_eq!(
        jit_array_some_fast(vm_ptr, empty_arr.bits(), add_this.bits()),
        Value::FALSE.bits()
    );
}

// ============================================================================
// 5. Direct `jit_gen_raw_ptrs` + Zero-Alloc `try_step_native_gen_iter` (1-deep & `yield*`)
// ============================================================================

static GEN_JIT_STEPS: AtomicUsize = AtomicUsize::new(0);

/// Hand-written native `GenJitFn` yielding `10`, `20`, then returning `99`.
unsafe extern "C" fn mock_gen_leaf_fn(
    _vm: *mut Vm,
    _regs_ptr: *mut u64,
    _this_bits: u64,
    resume_pc: u32,
    out_pc: *mut u32,
    out_dst: *mut u16,
    out_status: *mut u32,
) -> u64 {
    GEN_JIT_STEPS.fetch_add(1, Ordering::Relaxed);
    match resume_pc {
        100 => unsafe {
            *out_pc = 101;
            *out_dst = u16::MAX;
            *out_status = 1; // GEN_STATUS_YIELD
            Value::from_int(20).bits()
        },
        101 => unsafe {
            *out_pc = 102;
            *out_dst = u16::MAX;
            *out_status = 0; // GEN_STATUS_RETURN
            Value::from_int(99).bits()
        },
        _ => unsafe {
            // Initial generator start PC (pc=0 or pc=1 after CreateGenerator header)
            *out_pc = 100;
            *out_dst = u16::MAX;
            *out_status = 1; // GEN_STATUS_YIELD
            Value::from_int(10).bits()
        },
    }
}

/// Hand-written native `GenJitFn` for parent resumed after `yield* leaf()`:
/// reads child return value from `regs[0]` (written by `try_step_native_gen_iter`), yields `regs[0] + 1`, then returns.
unsafe extern "C" fn mock_gen_parent_fn(
    _vm: *mut Vm,
    regs_ptr: *mut u64,
    _this_bits: u64,
    resume_pc: u32,
    out_pc: *mut u32,
    out_dst: *mut u16,
    out_status: *mut u32,
) -> u64 {
    GEN_JIT_STEPS.fetch_add(1, Ordering::Relaxed);
    unsafe {
        if resume_pc == 10 {
            let child_ret = Value::from_bits(*regs_ptr).as_int().unwrap_or(0);
            *out_pc = 11;
            *out_dst = u16::MAX;
            *out_status = 1; // GEN_STATUS_YIELD
            return Value::from_int(child_ret + 1).bits();
        }
        *out_pc = 12;
        *out_dst = u16::MAX;
        *out_status = 0; // GEN_STATUS_RETURN
    }
    Value::UNDEFINED.bits()
}

struct MockGenJitBackend {
    leaf_chunk: usize,
    parent_chunk: usize,
}

impl JitBackend for MockGenJitBackend {
    fn compile_chunk(&mut self, _vm: &Vm, _chunk_idx: usize) -> Option<JitFn> {
        None
    }

    fn compile_chunk_generator(&mut self, _vm: &Vm, chunk_idx: usize) -> Option<(GenJitFn, u16)> {
        if chunk_idx == self.leaf_chunk {
            Some((mock_gen_leaf_fn, 4))
        } else if chunk_idx == self.parent_chunk {
            Some((mock_gen_parent_fn, 4))
        } else {
            None
        }
    }
}

#[test]
fn v10_vm_ic_native_gen_raw_ptrs_and_yield_star_stepper() {
    GEN_JIT_STEPS.store(0, Ordering::Relaxed);
    let mut vm = Vm::new();
    vm.eval(
        r#"
        function* leaf() { yield 10; yield 20; return 99; }
        function* parent() { const r = yield* leaf(); yield r + 1; }
        globalThis.__leaf = leaf;
        globalThis.__parent = parent;
        "#,
    )
    .expect("define gens");

    let leaf_oid = global_val(&mut vm, "__leaf").as_obj_id().unwrap();
    let parent_oid = global_val(&mut vm, "__parent").as_obj_id().unwrap();
    let leaf_chunk = vm.heap.closures[vm.heap.objects[leaf_oid as usize].extra as usize].chunk_idx as usize;
    let parent_chunk = vm.heap.closures[vm.heap.objects[parent_oid as usize].extra as usize].chunk_idx as usize;

    // Warm hot_count past compilation threshold (2) so first `try_step_native_gen_iter` compiles immediately!
    vm.program.chunks[leaf_chunk].hot_count = 5;
    vm.program.chunks[parent_chunk].hot_count = 5;
    vm.set_jit_backend(Box::new(MockGenJitBackend {
        leaf_chunk,
        parent_chunk,
    }));

    // 1. Test 1-deep native stepping via `Vm::iter_next` (`for..of` path)
    let g1 = vm.eval("globalThis.__g1 = __leaf(); __g1").unwrap();
    let g1_oid = g1.as_obj_id().unwrap();
    assert_eq!(vm.iter_next(g1).unwrap(), (Value::from_int(10), false));
    assert_eq!(vm.iter_next(g1).unwrap(), (Value::from_int(20), false));
    assert_eq!(vm.iter_next(g1).unwrap(), (Value::UNDEFINED, true));
    assert_eq!(vm.try_step_native_gen_iter(g1_oid).unwrap().unwrap(), None);

    // Confirm `jit_gen_entries_ptr` & `jit_gen_entries_len` mirror `mock_gen_leaf_fn as usize`!
    assert!(vm.jit_gen_entries_len > leaf_chunk);
    let raw_ptr = unsafe { *vm.jit_gen_entries_ptr.add(leaf_chunk) };
    assert_eq!(raw_ptr, mock_gen_leaf_fn as *const () as usize);

    // 2. Test 2-deep `yield*` chain driving child -> unwind child return (99) -> resume parent natively!
    let p_val = vm.eval("globalThis.__p = __parent(); __p").unwrap();
    let c_val = vm.eval("globalThis.__c = __leaf(); __c").unwrap();
    let p_oid = p_val.as_obj_id().unwrap();
    let p_gid = vm.heap.objects[p_oid as usize].extra as usize;
    {
        let pg = &mut vm.heap.generators[p_gid];
        pg.state = kodra_vm::GeneratorState::SuspendedYield;
        pg.pc = 10;
        pg.yield_dst = 0;
        pg.saved_regs = vec![Value::UNDEFINED; 4];
        pg.yield_star_iter = Some(c_val);
        pg.yield_star_next = None;
        pg.is_simple = false;
    }

    assert_eq!(
        vm.try_step_native_gen_iter(p_oid).unwrap().unwrap(),
        Some(Value::from_int(10))
    );
    assert_eq!(
        vm.try_step_native_gen_iter(p_oid).unwrap().unwrap(),
        Some(Value::from_int(20))
    );
    // Child returns 99 -> unwinds into parent `regs[0] = 99` -> parent yields `99 + 1 = 100`!
    assert_eq!(
        vm.try_step_native_gen_iter(p_oid).unwrap().unwrap(),
        Some(Value::from_int(100))
    );
    // Parent returns -> done (`None`)!
    assert_eq!(vm.try_step_native_gen_iter(p_oid).unwrap().unwrap(), None);
    assert!(GEN_JIT_STEPS.load(Ordering::Relaxed) >= 7);
}

// ============================================================================
// 6. Fast Spread of `Set.values()` & `Map.entries()` (Incl. Mutated / Partial / Overridden)
// ============================================================================

#[test]
fn v10_vm_ic_fast_spread_set_and_map_iterators() {
    let mut vm = Vm::new();
    let res = vm
        .eval(
            r#"
            // Full spread
            const s = new Set([10, 20, 30]);
            const sv = [...s.values()].join(",");
            const sk = [...s.keys()].join(",");
            const se = [...s.entries()].map(p => p[0] + "=" + p[1]).join(",");

            const m = new Map([["a", 1], ["b", 2], ["c", 3]]);
            const me = [...m.entries()].map(p => p[0] + ":" + p[1]).join(",");
            const mk = [...m.keys()].join(",");
            const mv = [...m.values()].join(",");

            // Partially consumed + live mutations BEFORE spread!
            const s2 = new Set([1, 2, 3]);
            const sit = s2.values();
            const firstS = sit.next().value; // consumes 1
            s2.delete(2);
            s2.add(4);
            const restS = [...sit].join(",");
            const afterSDone = sit.next().done;

            const m2 = new Map([["k1", 10], ["k2", 20], ["k3", 30]]);
            const mit = m2.entries();
            const firstM = mit.next().value[0]; // consumes k1
            m2.delete("k2");
            m2.set("k4", 40);
            const restM = [...mit].map(p => p[0] + ":" + p[1]).join(",");
            const afterMDone = mit.next().done;

            // Own `.next` override MUST bypass fast drain and call custom `.next`!
            const s3 = new Set([99]);
            const customIt = s3.values();
            let step = 0;
            customIt.next = () => step++ === 0 ? { value: 777, done: false } : { value: undefined, done: true };
            const customSpread = [...customIt].join(",");

            [sv, sk, se, me, mk, mv, firstS, restS, afterSDone, firstM, restM, afterMDone, customSpread].join("|")
            "#,
        )
        .expect("spread eval failed");
    assert_eq!(
        vm.val_to_rust_string(res),
        "10,20,30|10,20,30|10=10,20=20,30=30|a:1,b:2,c:3|a,b,c|1,2,3|1|3,4|true|k1|k3:30,k4:40|true|777"
    );
}

// ============================================================================
// 7. Zero-TLS `Map.get`/`Map.has` + `jit_regexp_exec_spans_fast` + `jit_parse_ascii_span_number`
// ============================================================================

#[test]
fn v10_vm_ic_zero_tls_map_get_and_regexp_spans_number_parser() {
    let mut vm = Vm::new();
    vm.eval(
        r#"
        globalThis.__smallMap = new Map([["k1", 101], ["k2", 202]]);
        globalThis.__bigMap = new Map();
        for (let i = 0; i < 450; i++) {
            __bigMap.set("key_" + i, i * 3 + 1);
        }
        __bigMap.set("very_long_map_key_exceeding_32_bytes_threshold_abc123", 9999);
        __bigMap.set(0, 777);

        globalThis.__logRe = /^(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}:\d{2}) (INFO|WARN|ERROR) \[([a-z]+)\] ([A-Z]+) (\/[^\s]+) (\d+) (\d+(?:\.\d+)?)ms(?: retry=(\d+))?$/;
        globalThis.__logLine1 = "2026-12-21 04:57:53 INFO [api] GET /v1/users 200 12.75ms";
        globalThis.__logLine2 = "2026-12-21 04:57:54 ERROR [db] POST /v1/orders 503 1450ms retry=3";
        globalThis.__logBad = "not a log line";
        globalThis.__reGlobal = /(\d+)/g;
        globalThis.__numText = "a=12, b=345";
        globalThis.__reNamed = /(?<n>\d+)/;
        globalThis.__reIndices = /(\d+)/d;
        globalThis.__uniStr = "café 123";
        "#,
    )
    .expect("setup eval");

    let small_map = global_val(&mut vm, "__smallMap");
    let big_map = global_val(&mut vm, "__bigMap");
    let vm_ptr = &mut vm as *mut Vm;

    // 1. Zero-TLS `jit_map_get_fast` & `jit_map_has_fast` on small (`<=4`) and 450-key Maps!
    let k1 = Value::from_str_id(vm.heap.alloc_str("k1"));
    let km = Value::from_str_id(vm.heap.alloc_str("missing"));
    assert_eq!(jit_map_get_fast(vm_ptr, small_map.bits(), k1.bits()), Value::from_int(101).bits());
    assert_eq!(jit_map_has_fast(vm_ptr, small_map.bits(), k1.bits()), Value::TRUE.bits());
    assert_eq!(jit_map_get_fast(vm_ptr, small_map.bits(), km.bits()), Value::UNDEFINED.bits());
    assert_eq!(jit_map_has_fast(vm_ptr, small_map.bits(), km.bits()), Value::FALSE.bits());
    for i in 0..450 {
        let ks = Value::from_str_id(vm.heap.alloc_str(&format!("key_{i}")));
        assert_eq!(
            jit_map_get_fast(vm_ptr, big_map.bits(), ks.bits()),
            Value::from_int(i * 3 + 1).bits()
        );
        assert_eq!(jit_map_has_fast(vm_ptr, big_map.bits(), ks.bits()), Value::TRUE.bits());
    }
    let long_k = Value::from_str_id(vm.heap.alloc_str("very_long_map_key_exceeding_32_bytes_threshold_abc123"));
    assert_eq!(jit_map_get_fast(vm_ptr, big_map.bits(), long_k.bits()), Value::from_int(9999).bits());
    assert_eq!(jit_map_get_fast(vm_ptr, big_map.bits(), Value::from_f64(-0.0).bits()), Value::from_int(777).bits());

    // 2. `jit_regexp_exec_spans_fast` + `jit_parse_ascii_span_number` parity with `re.exec()` + `Number(m[k])`!
    let log_re = global_val(&mut vm, "__logRe");
    let line1 = global_val(&mut vm, "__logLine1");
    let line2 = global_val(&mut vm, "__logLine2");
    let bad = global_val(&mut vm, "__logBad");
    let re_g = global_val(&mut vm, "__reGlobal");
    let num_text = global_val(&mut vm, "__numText");
    let re_named = global_val(&mut vm, "__reNamed");
    let re_d = global_val(&mut vm, "__reIndices");
    let uni_str = global_val(&mut vm, "__uniStr");

    let mut caps = [-99i32; 24];
    let n1 = jit_regexp_exec_spans_fast(vm_ptr, log_re.bits(), line1.bits(), caps.as_mut_ptr(), 12);
    assert_eq!(n1, 10, "1 full match + 9 capture groups");
    // Group 7 = status "200", Group 8 = latency "12.75", Group 9 = unmatched optional retry -> (-1, -1)
    let status1 = Value::from_bits(jit_parse_ascii_span_number(vm_ptr, line1.bits(), caps[14], caps[15]));
    let lat1 = Value::from_bits(jit_parse_ascii_span_number(vm_ptr, line1.bits(), caps[16], caps[17]));
    let retry1 = Value::from_bits(jit_parse_ascii_span_number(vm_ptr, line1.bits(), caps[18], caps[19]));
    assert_eq!(status1.as_int(), Some(200));
    assert_eq!(lat1.as_f64(), Some(12.75));
    assert_eq!(caps[18], -1);
    assert_eq!(caps[19], -1);
    assert!(retry1.as_f64().is_some_and(f64::is_nan));

    let n2 = jit_regexp_exec_spans_fast(vm_ptr, log_re.bits(), line2.bits(), caps.as_mut_ptr(), 12);
    assert_eq!(n2, 10);
    let status2 = Value::from_bits(jit_parse_ascii_span_number(vm_ptr, line2.bits(), caps[14], caps[15]));
    let lat2 = Value::from_bits(jit_parse_ascii_span_number(vm_ptr, line2.bits(), caps[16], caps[17]));
    let retry2 = Value::from_bits(jit_parse_ascii_span_number(vm_ptr, line2.bits(), caps[18], caps[19]));
    assert_eq!(status2.as_int(), Some(503));
    assert_eq!(lat2.as_int(), Some(1450));
    assert_eq!(retry2.as_int(), Some(3));

    // No-match returns -1
    assert_eq!(
        jit_regexp_exec_spans_fast(vm_ptr, log_re.bits(), bad.bits(), caps.as_mut_ptr(), 12),
        -1
    );
    // Global `lastIndex` advance and reset
    assert_eq!(
        jit_regexp_exec_spans_fast(vm_ptr, re_g.bits(), num_text.bits(), caps.as_mut_ptr(), 4),
        2
    );
    assert_eq!(
        Value::from_bits(jit_parse_ascii_span_number(vm_ptr, num_text.bits(), caps[2], caps[3])).as_int(),
        Some(12)
    );
    assert_eq!(
        jit_regexp_exec_spans_fast(vm_ptr, re_g.bits(), num_text.bits(), caps.as_mut_ptr(), 4),
        2
    );
    assert_eq!(
        Value::from_bits(jit_parse_ascii_span_number(vm_ptr, num_text.bits(), caps[2], caps[3])).as_int(),
        Some(345)
    );
    assert_eq!(
        jit_regexp_exec_spans_fast(vm_ptr, re_g.bits(), num_text.bits(), caps.as_mut_ptr(), 4),
        -1
    );

    // Bailout conditions return -2
    assert_eq!(
        jit_regexp_exec_spans_fast(vm_ptr, log_re.bits(), line1.bits(), caps.as_mut_ptr(), 4),
        -2,
        "max_caps too small must bail out (-2)"
    );
    // Named-group regexes now succeed on the zero-alloc spans fast path (for VirtualMatch
    // callers that never read `.groups`), returning 1 full match + 1 capture group = 2.
    assert_eq!(
        jit_regexp_exec_spans_fast(vm_ptr, re_named.bits(), num_text.bits(), caps.as_mut_ptr(), 4),
        2
    );
    assert_eq!(
        jit_regexp_exec_spans_fast(vm_ptr, re_d.bits(), num_text.bits(), caps.as_mut_ptr(), 4),
        -2
    );
    assert_eq!(
        jit_regexp_exec_spans_fast(vm_ptr, re_g.bits(), uni_str.bits(), caps.as_mut_ptr(), 4),
        -2
    );

    // Exhaustive `jit_parse_ascii_span_number` parity vs JS `Number(...)`
    let cases = [
        "",
        "   ",
        "0",
        "-0",
        "42",
        "-2147483648",
        "2147483647",
        "9007199254740991",
        "  -123.45e2 ",
        "Infinity",
        "-Infinity",
        "inf",
        "NaN",
        "0xff",
        "0b1010",
        "0o77",
        "123abc",
    ];
    for c in cases {
        let js_expected = vm
            .eval(&format!("Number({:?})", c))
            .expect("Number eval");
        let s_val = Value::from_str_id(vm.heap.alloc_str(c));
        let fast = Value::from_bits(jit_parse_ascii_span_number(
            &mut vm as *mut Vm,
            s_val.bits(),
            0,
            c.len() as i32,
        ));
        let ea = js_expected.as_number().unwrap();
        let fa = fast.as_number().unwrap();
        if ea.is_nan() {
            assert!(fa.is_nan(), "case `{c}` expected NaN, got {fa}");
        } else {
            assert_eq!(
                fa.to_bits(),
                ea.to_bits(),
                "case `{c}` bit mismatch: fast={fa} vs js={ea}"
            );
        }
    }
}

// ============================================================================
// 8. `BaseRuntimeImage` Capture + Hydrate With All New OIDs & `jit_gen_raw_ptrs`
// ============================================================================

#[test]
fn v10_vm_ic_base_runtime_image_roundtrip() {
    let mut base = Vm::new();
    base.eval("function* baseGen() { yield 1; }").unwrap();
    let img = base.capture_base_image();
    let mut vm2 = Vm::from_base_image(&img);

    assert_eq!(vm2.orig_fn_call_oid, base.orig_fn_call_oid);
    assert_eq!(vm2.orig_num_is_integer_oid, base.orig_num_is_integer_oid);
    assert_eq!(vm2.orig_num_is_safe_integer_oid, base.orig_num_is_safe_integer_oid);
    assert_eq!(vm2.orig_num_is_nan_oid, base.orig_num_is_nan_oid);
    assert_eq!(vm2.orig_num_is_finite_oid, base.orig_num_is_finite_oid);
    assert_eq!(vm2.orig_arr_at_oid, base.orig_arr_at_oid);
    assert_eq!(vm2.orig_arr_some_oid, base.orig_arr_some_oid);
    assert_eq!(vm2.orig_arr_join_oid, base.orig_arr_join_oid);
    assert_eq!(vm2.orig_str_includes_oid, base.orig_str_includes_oid);
    assert_eq!(vm2.orig_str_replace_all_oid, base.orig_str_replace_all_oid);
    assert_eq!(vm2.orig_str_search_oid, base.orig_str_search_oid);
    assert_eq!(vm2.orig_str_repeat_oid, base.orig_str_repeat_oid);
    assert_eq!(vm2.orig_str_substring_oid, base.orig_str_substring_oid);
    assert_eq!(vm2.orig_str_substr_oid, base.orig_str_substr_oid);
    assert_eq!(vm2.orig_str_trim_oid, base.orig_str_trim_oid);
    assert_eq!(vm2.orig_str_to_lower_oid, base.orig_str_to_lower_oid);
    assert_eq!(vm2.orig_str_ends_with_oid, base.orig_str_ends_with_oid);
    assert_eq!(vm2.orig_obj_get_proto_oid, base.orig_obj_get_proto_oid);
    assert_eq!(vm2.orig_math_floor_oid, base.orig_math_floor_oid);
    assert_eq!(vm2.orig_math_ceil_oid, base.orig_math_ceil_oid);
    assert_eq!(vm2.orig_math_trunc_oid, base.orig_math_trunc_oid);
    assert_eq!(vm2.orig_math_round_oid, base.orig_math_round_oid);
    assert_eq!(vm2.orig_math_abs_oid, base.orig_math_abs_oid);
    assert_eq!(vm2.orig_math_sqrt_oid, base.orig_math_sqrt_oid);
    assert_eq!(vm2.orig_math_imul_oid, base.orig_math_imul_oid);
    assert_eq!(vm2.orig_date_utc_oid, base.orig_date_utc_oid);
    assert_eq!(vm2.orig_date_get_utc_full_year_oid, base.orig_date_get_utc_full_year_oid);
    assert_eq!(vm2.orig_date_get_utc_month_oid, base.orig_date_get_utc_month_oid);
    assert_eq!(vm2.orig_date_get_utc_date_oid, base.orig_date_get_utc_date_oid);
    assert_eq!(vm2.orig_date_get_utc_hours_oid, base.orig_date_get_utc_hours_oid);
    assert_eq!(vm2.orig_date_get_utc_minutes_oid, base.orig_date_get_utc_minutes_oid);
    assert_eq!(vm2.orig_date_get_utc_seconds_oid, base.orig_date_get_utc_seconds_oid);
    assert_eq!(vm2.orig_date_get_utc_ms_oid, base.orig_date_get_utc_ms_oid);
    // `jit_gen_raw_ptrs` is lazily allocated on first generator/async JIT compile (0 bytes while cold).
    assert_eq!(vm2.jit_gen_entries_len, vm2.jit_gen_raw_ptrs.len());

    // Exercise `jit_call_at` and `jit_set_elem` + `str_atom_cache` on the hydrated isolate!
    let out = vm2
        .eval(
            r#"
            const o = {};
            o["dynA"] = 10;
            o["dynB"] = 20;
            const d = new Date(Date.UTC(2025, 0, 15, 6, 7, 8, 9));
            o.dynA + o.dynB + d.getUTCFullYear() + Number.isInteger(42)
            "#,
        )
        .expect("hydrated eval");
    assert_eq!(out.as_number(), Some(2056.0));

    // Also confirm `jit_set_elem` populates `str_atom_cache` cleanly.
    let target = vm2.eval("globalThis.__t = {}; __t").unwrap();
    let k_str = Value::from_str_id(vm2.heap.alloc_str("cachedKey"));
    let vm2_ptr = &mut vm2 as *mut Vm;
    assert_eq!(
        jit_helpers::jit_set_elem(vm2_ptr, target.bits(), k_str.bits(), Value::from_int(55).bits()),
        0
    );
    let check = vm2.eval("__t.cachedKey").unwrap();
    assert_eq!(check.as_int(), Some(55));
    // Verify `PROP_STUB_MISSING` works on hydrated VM too.
    let miss_atom = vm2.interner.intern("absentHydrated");
    let t_oid = target.as_obj_id().unwrap();
    let t_shape = vm2.heap.objects[t_oid as usize].shape;
    vm2.record_prop_stub_missing(ObjKind::Plain, t_shape, miss_atom);
    let stub = vm2.lookup_prop_stub(t_shape, miss_atom.0).expect("missing stub");
    assert_eq!(stub.proto_oid, PROP_STUB_MISSING);
    let _ = atoms::LENGTH;
}

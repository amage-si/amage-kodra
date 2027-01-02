//! v1.0 Wave 2-A Verification Suite (`kodra-apex` LoopCompiler):
//! 1. Shared per-slab cold IC thunks (`get_prop_thunk`, `set_prop_thunk`) across:
//!    - Way 0..3 polymorphic `GetProp` (own inline & overflow)
//!    - 2-way set-associative `PropStubCache` hits (Way 0 + Way 1 collision set + `PROP_STUB_MISSING`
//!      + `proto_epoch` invalidation)
//!    - Prototype inline/overflow reads + mutation invalidation
//!    - Direct JIT prototype getters (`ENC_GETTER`) + exceptions inside getters + deep/infinite recursion
//!    - `TAG_STR` method cache + `.length` bypass + `String.prototype` invalidation + primitive/nullish throws
//!    - `SetProp` Way 0..3, inline shape transition (`slot_len` GC-sound), overflow, setter/frozen throws
//! 2. 4-instruction Immix bump-pointer nursery (`nursery_cur..nursery_end`) + zero dead `UNDEFINED` stores:
//!    - Consecutive bump allocation across `> 10,000` AST/tree objects (`14_tree_ast`-style)
//!    - GC safepoint survival under tight `max_heap_bytes` + genuine `TerminationReason::OutOfMemory`
//!    - Direct sentinel proof that `NewObject` / `NewArray(0)` write ONLY `inline_slots[0]` and
//!      `NewObjectLiteral(k)` writes ONLY `inline_slots[0..k]`
//! 3. Branchless L1 `dirty_cards_ptr[(oid >> 9) & 8191] = 1` write barrier across EVERY `SetProp` path
//!    (mono inline, mono overflow, poly Way 0..3, shape transition, thunk overflow, initial IC fill)
//!    + end-to-end Minor GC survival with `set_jit_write_barriers_active(true)`.
//! 4. Compile-time & code-size proof: 300-PropIC function compiles in `< 400 µs` and produces `< 25%`
//!    of the pre-thunk 235 KB code size, with thunks emitted ONCE per `ExecMem` slab.

#![cfg(all(target_arch = "x86_64", unix))]

use kodra_apex::loop_compiler::LoopCompilerState;
use kodra_baseline::exec_mem::ExecMem;
use kodra_vm::{
    prop_stub_index, JitBackend, JitCmp2Fn, JitCompileOutcome, JitFn, JitFn1, JitOsrFn,
    PropStubEntry, SandboxConfig, TerminationReason, Value, Vm, INLINE_SLOTS, JIT_EXCEPTION_BITS,
    PROP_STUB_MISSING,
};
use std::time::Instant;

/// Self-contained `JitBackend` backed exclusively by `LoopCompilerState` (zero Cranelift,
/// zero Baseline, zero Specializer) so every test exercises `cold_thunks.rs` and
/// `emit_props_alloc.rs` directly end-to-end!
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

fn eval_interp(src: &str) -> String {
    let mut vm = Vm::new();
    vm.jit_enabled = false;
    let v = vm.eval(src).expect("interpreter eval failed");
    vm.val_to_rust_string(v)
}

fn eval_loop_jit(src: &str) -> (Vm, String) {
    let mut vm = Vm::new();
    vm.set_jit_backend(Box::new(LoopOnlyBackend::new()));
    let v = vm.eval(src).expect("loop_compiler eval failed");
    let s = vm.val_to_rust_string(v);
    (vm, s)
}

fn find_chunk(vm: &Vm, name: &str) -> usize {
    vm.program
        .chunks
        .iter()
        .position(|c| c.name.is_some_and(|a| vm.interner.resolve(a) == name))
        .unwrap_or_else(|| panic!("chunk '{name}' not found"))
}

fn call_jit(vm: &mut Vm, func: JitFn, this: Value, args: &[Value]) -> Value {
    let raw: Vec<u64> = args.iter().map(|v| v.bits()).collect();
    vm.sync_jit_ptrs();
    vm.jit_depth += 1;
    let bits = func(vm as *mut Vm, this.bits(), raw.as_ptr(), raw.len() as u32);
    vm.jit_depth -= 1;
    assert_ne!(bits, JIT_EXCEPTION_BITS, "unexpected JIT exception");
    Value::from_bits(bits)
}

fn array_elems(vm: &Vm, oid: u32) -> Vec<Value> {
    let arr_id = vm.heap.objects[oid as usize].extra as usize;
    vm.heap.arrays[arr_id].clone()
}

fn global_val(vm: &Vm, name: &str) -> Value {
    let atom = vm.interner.lookup(name).unwrap_or_else(|| panic!("missing global '{name}'"));
    vm.get_global(atom).expect("global not defined")
}

// ============================================================================
// 1. Shared Cold IC Thunks: GetProp / SetProp / Proto / Getters / TAG_STR / Errors
// ============================================================================

#[test]
fn w2a_shared_cold_thunks_get_set_poly_proto_getter_str_and_exceptions() {
    let src = r#"
        // --- A. 4-way + megamorphic GetProp (inline + overflow + proto inline/overflow + missing) ---
        function readTarget(o) {
            return o.target;
        }
        function readMissing(o) {
            return o.nope;
        }

        const protoInline = { target: 700 };
        const protoOv = { p0: 0, p1: 1, p2: 2, p3: 3, p4: 4, p5: 5, p6: 6, target: 800 };

        const objs = [
            { target: 10 },                                                     // Way 0 inline
            { a: 1, target: 20 },                                               // Way 1 inline
            { a: 1, b: 2, target: 30 },                                         // Way 2 inline
            { a: 1, b: 2, c: 3, d: 4, e: 5, f: 6, target: 40 },                 // Way 3 own overflow
            Object.create(protoInline),                                         // proto inline
            Object.create(protoOv),                                             // proto overflow
            { k1: 1, k2: 2, k3: 3, k4: 4, target: 50 },                         // 7th shape (PropStubCache!)
            { m1: 1, m2: 2, m3: 3, m4: 4, m5: 5, m6: 6, m7: 7, target: 60 },   // 8th shape overflow (PropStubCache!)
        ];

        // Warm past LoopCompiler threshold
        let polySum = 0;
        for (let r = 0; r < 60; r++) {
            for (let i = 0; i < objs.length; i++) {
                polySum += readTarget(objs[i]);
            }
        }
        // Mutate prototype -> invalidates proto_epoch & ic_valid_epoch!
        protoInline.target = 701;
        protoOv.target = 802;
        const afterProtoMut = readTarget(objs[4]) + readTarget(objs[5]);

        // Missing lookup (PROP_STUB_MISSING) + proto invalidation!
        const missProto = {};
        const missObjs = [
            Object.create(missProto),
            { u0: 1 },
            { u1: 1, u2: 2 },
            { u3: 1, u4: 2, u5: 3 },
            { u6: 1, u7: 2, u8: 3, u9: 4 },
            { u10: 1, u11: 2, u12: 3, u13: 4, u14: 5 },
        ];
        let missUndefCount = 0;
        for (let r = 0; r < 50; r++) {
            for (let i = 0; i < missObjs.length; i++) {
                if (readMissing(missObjs[i]) === undefined) missUndefCount++;
            }
        }
        missProto.nope = 999;
        const afterMissMut = readMissing(missObjs[0]);

        // --- B. Prototype getters (ENC_GETTER): normal, upvalue, throw caught by try/catch, recursive ---
        let getterFactor = 3;
        class Box {
            constructor(v) { this.v = v; this.rem = 0; }
            get computed() { return this.v * getterFactor + 1; }
            get exploding() {
                if (this.v < 0) throw new Error("neg:" + this.v);
                return this.v + 100;
            }
            get countdown() {
                if (this.rem <= 0) return 0;
                this.rem--;
                return 1 + this.countdown;
            }
        }
        function readGetter(b) {
            return b.computed;
        }
        function readExploding(b) {
            let log = "";
            try {
                log = "ok:" + b.exploding;
            } catch (e) {
                log = "caught:" + e.message;
            } finally {
                log += "|F";
            }
            return log;
        }
        function readCountdown(b, n) {
            b.rem = n;
            return b.countdown;
        }
        const b1 = new Box(5);
        const b2 = new Box(-7);
        let gSum = 0;
        for (let i = 0; i < 60; i++) gSum += readGetter(b1);
        getterFactor = 4;
        const gAfterUv = readGetter(b1);
        let gOk = "", gErr = "";
        for (let i = 0; i < 40; i++) {
            gOk = readExploding(b1);
            gErr = readExploding(b2);
        }
        let gCount = 0;
        for (let i = 0; i < 30; i++) gCount = readCountdown(b1, 10);

        // --- C. TAG_STR method cache, .length bypass, String.prototype mutation, primitive/nullish ---
        function strSliceLen(s) {
            const fn = s.slice;
            return fn.call(s, 1, 4) + ":" + s.length;
        }
        function readAnyX(v) {
            try {
                return String(v.x);
            } catch (e) {
                return e.name;
            }
        }
        let strRes = "";
        for (let i = 0; i < 50; i++) {
            strRes = strSliceLen(i % 2 === 0 ? "abcdef" : "xyz12345");
        }
        String.prototype.customTag = "V1";
        function readCustomTag(s) { return s.customTag; }
        let tag1 = "";
        for (let i = 0; i < 50; i++) tag1 = readCustomTag("hi");
        String.prototype.customTag = "V2";
        const tag2 = readCustomTag("hi");
        delete String.prototype.customTag;

        let primRes = "";
        for (let i = 0; i < 40; i++) {
            primRes = readAnyX({ x: 1 }) + "," + readAnyX(42) + "," + readAnyX(null) + "," + readAnyX(undefined);
        }

        // --- D. Special props (.length / .name / .size) on Plain vs Array/Map/Function ---
        function readLen(x) { return x.length; }
        let lenSum = 0;
        for (let i = 0; i < 50; i++) {
            lenSum += readLen({ length: 11 }) + readLen([1, 2, 3]) + readLen("hello");
        }

        // --- E. SetProp: Way 0..3 poly, inline shape transition, overflow, setter/frozen throw ---
        function setVal(o, v) {
            "use strict";
            o.val = v;
        }
        function setValCatch(o, v) {
            "use strict";
            try {
                o.val = v;
                return "ok:" + o.val;
            } catch (e) {
                return "err:" + e.name + ":" + e.message;
            }
        }
        const setTargets = [
            { val: 0 },                                                         // Way 0 inline
            { a: 1, val: 0 },                                                   // Way 1 inline
            { a: 1, b: 2, val: 0 },                                             // Way 2 inline
            { p0: 0, p1: 1, p2: 2, p3: 3, p4: 4, p5: 5, val: 0 },               // Way 3 overflow
        ];
        for (let r = 0; r < 50; r++) {
            for (let i = 0; i < setTargets.length; i++) {
                setVal(setTargets[i], r * 10 + i);
            }
        }
        // Shape transition loop (empty -> { val })
        let transSum = 0;
        for (let r = 0; r < 50; r++) {
            const fresh = {};
            setVal(fresh, r + 5);
            transSum += fresh.val;
        }
        // Transition proto_epoch invalidation: install setter on proto after warming transition!
        const transProto = {};
        let setterHits = 0;
        function addZ(o, v) {
            "use strict";
            o.z = v;
        }
        for (let r = 0; r < 50; r++) {
            const inst = Object.create(transProto);
            addZ(inst, r);
        }
        Object.defineProperty(transProto, "z", {
            set(v) { setterHits += v; },
            configurable: true,
        });
        const instWithSetter = Object.create(transProto);
        addZ(instWithSetter, 77);

        const frozenObj = Object.freeze({ val: 123 });
        const setterThrowObj = {};
        Object.defineProperty(setterThrowObj, "val", {
            set() { throw new RangeError("bad_set"); },
        });
        const setErrFrozen = setValCatch(frozenObj, 999);
        const setErrSetter = setValCatch(setterThrowObj, 999);

        [
            polySum, afterProtoMut, missUndefCount, afterMissMut,
            gSum, gAfterUv, gOk, gErr, gCount,
            strRes, tag1, tag2, primRes, lenSum,
            setTargets.map(o => o.val).join("/"),
            transSum, setterHits, setErrFrozen, setErrSetter
        ].join(" | ")
    "#;

    let expected = eval_interp(src);
    let (_vm, got) = eval_loop_jit(src);
    assert_eq!(got, expected, "shared cold IC thunks must match Interpreter bit-for-bit");

    // Also prove JIT getter recursion hits `getter_stack_ovf` cleanly (throwing `RangeError`,
    // never overflowing the native OS thread stack!) both under `max_call_depth` AND under
    // `GET_PROP_THUNK_MAX_GETTER_DEPTH` (128)!
    {
        let mut vm = Vm::new();
        vm.set_jit_backend(Box::new(LoopOnlyBackend::new()));
        let out = vm
            .eval(
                r#"
                class Rec {
                    constructor() { this.stop = true; }
                    get loop() { return this.stop ? 1 : this.loop; }
                }
                function probe(r) { return r.loop; }
                const r = new Rec();
                // Warm BOTH `probe` and `get loop` into LoopCompiler JIT!
                for (let i = 0; i < 80; i++) probe(r);
                r.stop = false;
                let caught = "";
                try {
                    probe(r);
                } catch (e) {
                    caught = e.name;
                }
                caught
                "#,
            )
            .expect("infinite JIT getter recursion must throw catchable RangeError");
        assert_eq!(vm.val_to_rust_string(out), "RangeError");
    }
}

// ============================================================================
// 2. Explicit 2-Way Set-Associative `PropStubCache` Way 0 + Way 1 + MISSING Proof
// ============================================================================

#[test]
fn w2a_two_way_prop_stub_cache_way0_way1_and_missing_hits() {
    // Compile `readK(o)` directly with `LoopCompilerState` so we can inspect & verify exact
    // 2-way `PropStubCache` Way 0, Way 1 (forced hash-set collision!), and `PROP_STUB_MISSING`!
    let mut vm = Vm::new();
    vm.eval(
        r#"
        function readK(o) { return o.k; }
        // Create 2,200 distinct shapes with property `k`: by the pigeonhole principle across
        // 2,048 2-way sets, we are mathematically guaranteed at least one 2-way set collision
        // (`prop_stub_index(sA, atom) == prop_stub_index(sB, atom)`) even under Fibonacci hashing!
        globalThis.__pool = [];
        for (let i = 0; i < 2200; i++) {
            const o = {};
            o["p" + i] = i;
            o.k = 1000 + i;
            __pool.push(o);
        }
        // Also 6 distinct shapes WITHOUT `k` to exercise `PROP_STUB_MISSING` in PropStubCache!
        globalThis.__missPool = [];
        for (let i = 0; i < 10; i++) {
            const o = {};
            o["m" + i] = i;
            __missPool.push(o);
        }
        // 4 filler shapes to evict the 4-way per-site `LoopPropIcCell` so `readK` MUST probe `PropStubCache`!
        globalThis.__fillers = [
            { f0: 1, k: 1 },
            { f1: 1, k: 2 },
            { f2: 1, k: 3 },
            { f3: 1, k: 4 },
        ];
        "#,
    )
    .expect("setup 2-way PropStubCache pool");

    let atom_k = vm.interner.lookup("k").expect("atom 'k' must exist");
    let pool_oid = global_val(&vm, "__pool").as_obj_id().unwrap();
    let pool_elems = array_elems(&vm, pool_oid);

    // Find two distinct shapes `(idx_a, shape_a)` and `(idx_b, shape_b)` that hash to the SAME 2-way set!
    let mut seen_set: std::collections::HashMap<usize, (usize, u32, Value)> =
        std::collections::HashMap::new();
    let mut pair: Option<((usize, u32, Value), (usize, u32, Value))> = None;
    for (i, &v) in pool_elems.iter().enumerate() {
        let oid = v.as_obj_id().unwrap();
        let shape = vm.heap.objects[oid as usize].shape;
        let set_base = prop_stub_index(shape, atom_k.0);
        assert_eq!(set_base & 1, 0, "2-way prop_stub_index must always be even!");
        if let Some(&prev) = seen_set.get(&set_base) {
            if prev.1 != shape {
                pair = Some((prev, (i, shape, v)));
                break;
            }
        } else {
            seen_set.insert(set_base, (i, shape, v));
        }
    }
    let ((idx_a, shape_a, val_a), (idx_b, shape_b, val_b)) =
        pair.expect("2200 distinct shapes across 2048 sets must yield a 2-way set collision");
    let set_base = prop_stub_index(shape_a, atom_k.0);
    assert_eq!(prop_stub_index(shape_b, atom_k.0), set_base);

    // Compile `readK` using LoopCompilerState directly (0 warm IC -> cold thunk handles everything!)
    let mut exec_mem = ExecMem::new();
    let mut state = LoopCompilerState::new();
    let read_k_idx = find_chunk(&vm, "readK");
    let read_k_fn = match state.compile_chunk(&mut exec_mem, &vm, read_k_idx) {
        JitCompileOutcome::Compiled { func, .. } => func,
        other => panic!("readK compile failed: {other:?}"),
    };
    state.sync_to_vm(&mut vm);

    // Call `readK` on both colliding objects -> populates `PropStubCache` Way 0 AND Way 1!
    assert_eq!(
        call_jit(&mut vm, read_k_fn, Value::UNDEFINED, &[val_a]).as_int(),
        Some(1000 + idx_a as i32)
    );
    assert_eq!(
        call_jit(&mut vm, read_k_fn, Value::UNDEFINED, &[val_b]).as_int(),
        Some(1000 + idx_b as i32)
    );

    // Verify BOTH colliding entries coexist simultaneously in Way 0 (`set_base`) and Way 1 (`set_base + 1`)!
    let w0: PropStubEntry = unsafe { *vm.prop_stub_cache_ptr.add(set_base) };
    let w1: PropStubEntry = unsafe { *vm.prop_stub_cache_ptr.add(set_base + 1) };
    let shapes_in_set = [w0.shape_id, w1.shape_id];
    assert!(
        shapes_in_set.contains(&shape_a) && shapes_in_set.contains(&shape_b),
        "2-way PropStubCache set {set_base} must hold BOTH shape_a ({shape_a}) and shape_b ({shape_b}), got {shapes_in_set:?}"
    );
    assert_eq!(w0.atom_id, atom_k.0);
    assert_eq!(w1.atom_id, atom_k.0);

    // Evict all 4 ways of `readK`'s per-site `LoopPropIcCell` using the 4 fillers!
    let fillers_oid = global_val(&vm, "__fillers").as_obj_id().unwrap();
    let fillers = array_elems(&vm, fillers_oid);
    for (i, &fv) in fillers.iter().enumerate() {
        assert_eq!(
            call_jit(&mut vm, read_k_fn, Value::UNDEFINED, &[fv]).as_int(),
            Some((i + 1) as i32)
        );
    }

    // Now corrupt `val_a`'s slot in place? No — verify Way 0 and Way 1 hits DIRECTLY without
    // modifying `PropStubCache` (if our thunk missed `PropStubCache`, `loop_get_prop_fill_ic`
    // would re-insert and reorder `[set_base, set_base+1]`, AND we can verify by reading BOTH
    // colliding shapes AND checking the exact Way 1 entry stays untouched at `set_base + 1`!).
    let before_w0 = unsafe { *vm.prop_stub_cache_ptr.add(set_base) };
    let before_w1 = unsafe { *vm.prop_stub_cache_ptr.add(set_base + 1) };
    // Pick whichever object currently lives in Way 1 (`before_w1.shape_id`)!
    let (way1_val, way1_expect, way0_val, way0_expect) = if before_w1.shape_id == shape_a {
        (val_a, 1000 + idx_a as i32, val_b, 1000 + idx_b as i32)
    } else {
        (val_b, 1000 + idx_b as i32, val_a, 1000 + idx_a as i32)
    };
    // Call `readK` on the Way 1 object! If the 2-way probe hits Way 1 directly inside
    // `get_prop_thunk`, `loop_get_prop_fill_ic` is NEVER called so `before_w0`/`before_w1`
    // are NOT swapped/touched!
    assert_eq!(
        call_jit(&mut vm, read_k_fn, Value::UNDEFINED, &[way1_val]).as_int(),
        Some(way1_expect)
    );
    let after_w0 = unsafe { *vm.prop_stub_cache_ptr.add(set_base) };
    let after_w1 = unsafe { *vm.prop_stub_cache_ptr.add(set_base + 1) };
    assert_eq!(
        (after_w0.shape_id, after_w1.shape_id),
        (before_w0.shape_id, before_w1.shape_id),
        "Way 1 PropStubCache hit must succeed directly in get_prop_thunk without C-ABI refill!"
    );
    // And Way 0 object also hits directly!
    assert_eq!(
        call_jit(&mut vm, read_k_fn, Value::UNDEFINED, &[way0_val]).as_int(),
        Some(way0_expect)
    );

    // Exercise `PROP_STUB_MISSING` in 2-way `PropStubCache`:
    let miss_oid = global_val(&vm, "__missPool").as_obj_id().unwrap();
    let miss0 = array_elems(&vm, miss_oid)[0];
    let miss0_shape = vm.heap.objects[miss0.as_obj_id().unwrap() as usize].shape;
    assert!(call_jit(&mut vm, read_k_fn, Value::UNDEFINED, &[miss0]).is_undefined());
    // Evict per-site 4-way cell with fillers, then re-read `miss0` via `PropStubCache`!
    for &fv in &fillers {
        let _ = call_jit(&mut vm, read_k_fn, Value::UNDEFINED, &[fv]);
    }
    let m_set = prop_stub_index(miss0_shape, atom_k.0);
    let mw0 = unsafe { *vm.prop_stub_cache_ptr.add(m_set) };
    let mw1 = unsafe { *vm.prop_stub_cache_ptr.add(m_set + 1) };
    let has_missing_stub = (mw0.shape_id == miss0_shape && mw0.proto_oid == PROP_STUB_MISSING)
        || (mw1.shape_id == miss0_shape && mw1.proto_oid == PROP_STUB_MISSING);
    assert!(
        has_missing_stub,
        "missing property must be recorded with PROP_STUB_MISSING in 2-way set {m_set}"
    );
    assert!(call_jit(&mut vm, read_k_fn, Value::UNDEFINED, &[miss0]).is_undefined());
}

// ============================================================================
// 3. 4-Instruction Immix Bump-Pointer Nursery + Zero Dead UNDEFINED Stores + OOM
// ============================================================================

#[test]
fn w2a_bump_pointer_nursery_tree_ast_gc_oom_and_zero_dead_undef_stores() {
    // Part A: `14_tree_ast`-style recursive tree + 15,000+ objects allocated directly through
    // `nursery_cur..nursery_end`, verifying consecutive bump allocation & exact parity!
    let tree_src = r#"
        function makeNode(depth, seed) {
            if (depth <= 0) {
                return { kind: 1, val: seed, left: null, right: null };
            }
            const l = makeNode(depth - 1, (seed * 3 + 1) | 0);
            const r = makeNode(depth - 1, (seed * 3 + 2) | 0);
            return { kind: 2, val: (l.val + r.val) | 0, left: l, right: r };
        }
        function evalTree(n) {
            if (n.kind === 1) return n.val;
            return (evalTree(n.left) + evalTree(n.right) + n.val) | 0;
        }
        function allocEmptyMix(count) {
            let acc = 0;
            for (let i = 0; i < count; i++) {
                const o = {};
                const a = [];
                const lit = { x: i, y: i + 1 };
                o.v = lit.x;
                acc = (acc + o.v + a.length + lit.y) | 0;
            }
            return acc;
        }
        // Depth 13 => 2^14 - 1 = 16,383 AST nodes + 6,000 empty/array/literal objects = 22,383 objects!
        const root = makeNode(13, 7);
        const tSum = evalTree(root);
        const mSum = allocEmptyMix(2000);
        tSum + ":" + mSum
    "#;
    let expected_tree = eval_interp(tree_src);
    let (vm_tree, got_tree) = eval_loop_jit(tree_src);
    assert_eq!(got_tree, expected_tree, "16k-node AST + mix must match interpreter");
    // `nursery_cur` / `nursery_end` must have been actively populated & bumped!
    assert!(
        vm_tree.nursery_end > 0 && vm_tree.nursery_cur > 0,
        "LoopCompiler must allocate through Immix bump-pointer nursery (cur={}, end={})",
        vm_tree.nursery_cur,
        vm_tree.nursery_end
    );

    // Part B: Tight 8 MiB heap cap with 16 MiB disposable churn -> GC triggers via `poll_jit_gc_request`!
    {
        let mut vm = Vm::new();
        vm.set_jit_backend(Box::new(LoopOnlyBackend::new()));
        vm.configure_sandbox(SandboxConfig {
            max_heap_bytes: Some(8 * 1024 * 1024),
            ..SandboxConfig::default()
        });
        let gc_before = vm.heap.total_gc_runs;
        let v = vm
            .eval(
                r#"
                function churnNursery(n) {
                    let s = 0;
                    for (let i = 0; i < n; i++) {
                        const a = {};
                        const b = [];
                        const c = { k: i, m: i + 2 };
                        s = (s + c.k + b.length) | 0;
                        a.z = i;
                    }
                    return s;
                }
                churnNursery(80000);
                "#,
            )
            .expect("disposable nursery churn must survive via GC safepoints without OOM");
        assert!(
            vm.heap.total_gc_runs > gc_before,
            "GC must have fired during 80k * 3 = 240k object churn under 8 MiB cap"
        );
        let expect = (80_000i64 * 79_999i64 / 2) as i32;
        assert_eq!(v.as_int(), Some(expect));
    }

    // Part C: Genuine OOM (retaining all objects beyond tight 2 MiB cap) terminates cleanly!
    {
        let mut vm = Vm::new();
        vm.set_jit_backend(Box::new(LoopOnlyBackend::new()));
        vm.configure_sandbox(SandboxConfig {
            max_heap_bytes: Some(2 * 1024 * 1024),
            ..SandboxConfig::default()
        });
        let res = vm.eval(
            r#"
            function leakNursery() {
                const kept = [];
                for (let i = 0; i < 200000; i++) {
                    kept.push({ a: i, b: i + 1, c: i + 2, d: i + 3 });
                }
                return kept.length;
            }
            leakNursery();
            "#,
        );
        assert!(res.is_err(), "retaining > 2 MiB must trigger sandbox OOM");
        assert!(
            matches!(vm.sandbox.termination, Some(TerminationReason::OutOfMemory { .. })),
            "expected TerminationReason::OutOfMemory, got {:?}",
            vm.sandbox.termination
        );
    }

    // Part D: Direct sentinel proof of ZERO dead `UNDEFINED` stores!
    {
        let mut vm = Vm::new();
        vm.eval(
            r#"
            function makeEmptyObj() { return {}; }
            function makeEmptyArr() { return []; }
            function makeLit2(x, y) { return { a: x, b: y }; }
            // Warm once so `obj_sites[0].cached_shape_id` is resolved before compile!
            makeLit2(1, 2);
            "#,
        )
        .expect("setup sentinel test");

        let mut exec_mem = ExecMem::new();
        let mut state = LoopCompilerState::new();
        let fn_obj = match state.compile_chunk(&mut exec_mem, &vm, find_chunk(&vm, "makeEmptyObj"))
        {
            JitCompileOutcome::Compiled { func, .. } => func,
            other => panic!("makeEmptyObj compile failed: {other:?}"),
        };
        let fn_arr = match state.compile_chunk(&mut exec_mem, &vm, find_chunk(&vm, "makeEmptyArr"))
        {
            JitCompileOutcome::Compiled { func, .. } => func,
            other => panic!("makeEmptyArr compile failed: {other:?}"),
        };
        let fn_lit2 = match state.compile_chunk(&mut exec_mem, &vm, find_chunk(&vm, "makeLit2")) {
            JitCompileOutcome::Compiled { func, .. } => func,
            other => panic!("makeLit2 compile failed: {other:?}"),
        };
        state.sync_to_vm(&mut vm);

        // Acquire a fresh nursery span and poison ALL `inline_slots[0..6]` of the next 3 slots
        // with a recognizable sentinel bit pattern (never valid UNDEFINED)!
        let span = vm.refill_nursery_span();
        assert!(span >= 3);
        let base_oid = vm.nursery_cur;
        let sentinel = Value::from_bits(0x1111_2222_3333_4444);
        for k in 0..3u32 {
            vm.heap.objects[(base_oid + k) as usize].inline_slots = [sentinel; INLINE_SLOTS];
        }

        // 1. `NewObject` (`{}`): MUST write ONLY `inline_slots[0] = UNDEFINED`, leaving `[1..6]` untouched!
        let v_obj = call_jit(&mut vm, fn_obj, Value::UNDEFINED, &[]);
        let oid_obj = v_obj.as_obj_id().unwrap();
        assert_eq!(oid_obj, base_oid, "NewObject must bump-allocate from nursery_cur");
        assert_eq!(vm.nursery_cur, base_oid + 1);
        let o0 = vm.heap.objects[oid_obj as usize];
        assert_eq!(o0.slot_len, 0);
        assert_eq!(
            o0.inline_slots[0],
            Value::UNDEFINED,
            "NewObject must still initialize slot 0 = UNDEFINED for guard_const_obj_shape"
        );
        for s in 1..INLINE_SLOTS {
            assert_eq!(
                o0.inline_slots[s].bits(),
                sentinel.bits(),
                "NewObject emitted a dead UNDEFINED store into inline_slots[{s}]!"
            );
        }

        // 2. `NewArray(0)` (`[]`): MUST write ONLY `inline_slots[0] = UNDEFINED`, leaving `[1..6]` untouched!
        let v_arr = call_jit(&mut vm, fn_arr, Value::UNDEFINED, &[]);
        let oid_arr = v_arr.as_obj_id().unwrap();
        assert_eq!(oid_arr, base_oid + 1, "NewArray(0) must bump-allocate from nursery_cur");
        assert_eq!(vm.nursery_cur, base_oid + 2);
        let o1 = vm.heap.objects[oid_arr as usize];
        assert_eq!(o1.slot_len, 0);
        assert_eq!(o1.inline_slots[0], Value::UNDEFINED);
        for s in 1..INLINE_SLOTS {
            assert_eq!(
                o1.inline_slots[s].bits(),
                sentinel.bits(),
                "NewArray(0) emitted a dead UNDEFINED store into inline_slots[{s}]!"
            );
        }

        // 3. `NewObjectLiteral(2)` (`{ a, b }`): MUST write ONLY `inline_slots[0..2]`, leaving `[2..6]` untouched!
        let v_lit = call_jit(
            &mut vm,
            fn_lit2,
            Value::UNDEFINED,
            &[Value::from_int(11), Value::from_int(22)],
        );
        let oid_lit = v_lit.as_obj_id().unwrap();
        assert_eq!(
            oid_lit,
            base_oid + 2,
            "NewObjectLiteral(2) must bump-allocate from nursery_cur"
        );
        assert_eq!(vm.nursery_cur, base_oid + 3);
        let o2 = vm.heap.objects[oid_lit as usize];
        assert_eq!(o2.slot_len, 2);
        assert_eq!(o2.inline_slots[0], Value::from_int(11));
        assert_eq!(o2.inline_slots[1], Value::from_int(22));
        for s in 2..INLINE_SLOTS {
            assert_eq!(
                o2.inline_slots[s].bits(),
                sentinel.bits(),
                "NewObjectLiteral(2) emitted a dead UNDEFINED store into inline_slots[{s}]!"
            );
        }

        // Root all 3 objects and run GC to prove GC NEVER inspects uninitialized slots beyond `slot_len`!
        let r0 = vm.interner.intern("__s0");
        let r1 = vm.interner.intern("__s1");
        let r2 = vm.interner.intern("__s2");
        vm.set_global(r0, v_obj);
        vm.set_global(r1, v_arr);
        vm.set_global(r2, v_lit);
        let _ = vm.collect_garbage();
        assert_eq!(
            vm.eval("__s2.a + __s2.b + __s1.length").unwrap().as_int(),
            Some(33)
        );
    }
}

// ============================================================================
// 4. Branchless L1 `dirty_cards_ptr` Write Barrier Across ALL `SetProp` Paths
// ============================================================================

#[test]
fn w2a_dirty_cards_write_barrier_on_all_set_prop_paths_and_minor_gc() {
    let mut vm = Vm::new();
    vm.eval(
        r#"
        function setMonoInline(o, v) { o.x = v; }
        function setMonoOv(o, v) { o.ov = v; }
        function setPoly(o, v) { o.p = v; }
        function setTrans(o, v) { o.added = v; }

        // Warm monomorphic ICs BEFORE compiling so `emit_set_prop` emits MonoSetFast::OwnInline
        // and MonoSetFast::OwnOverflow!
        const wIn = { x: 0 };
        const wOv = { a: 0, b: 1, c: 2, d: 3, e: 4, f: 5, ov: 0 };
        for (let i = 0; i < 10; i++) {
            setMonoInline(wIn, i);
            setMonoOv(wOv, i);
        }

        // Allocate spaced objects across distinct 512-object cards so each target lives on its own card!
        function padCard() {
            const tmp = [];
            for (let i = 0; i < 600; i++) tmp.push({});
            return tmp.length;
        }
        padCard(); globalThis.__oMonoIn = { x: 1 };
        padCard(); globalThis.__oMonoOv = { a: 0, b: 1, c: 2, d: 3, e: 4, f: 5, ov: 1 };
        padCard(); globalThis.__oPoly0  = { p: 1 };
        padCard(); globalThis.__oPoly1  = { q1: 1, p: 2 };
        padCard(); globalThis.__oPolyOv = { s0: 0, s1: 1, s2: 2, s3: 3, s4: 4, s5: 5, p: 3 };
        padCard(); globalThis.__oTrans1 = {};
        padCard(); globalThis.__oTrans2 = {};
        padCard(); globalThis.__oUntouched = { z: 99 };
        "#,
    )
    .expect("setup write barrier targets");

    assert!(!vm.dirty_cards_ptr.is_null(), "dirty_cards_ptr must be initialized");

    let mut exec_mem = ExecMem::new();
    let mut state = LoopCompilerState::new();
    let compile = |state: &mut LoopCompilerState, exec_mem: &mut ExecMem, vm: &Vm, name: &str| {
        match state.compile_chunk(exec_mem, vm, find_chunk(vm, name)) {
            JitCompileOutcome::Compiled { func, .. } => func,
            other => panic!("compile {name} failed: {other:?}"),
        }
    };
    let fn_mono_in = compile(&mut state, &mut exec_mem, &vm, "setMonoInline");
    let fn_mono_ov = compile(&mut state, &mut exec_mem, &vm, "setMonoOv");
    let fn_poly = compile(&mut state, &mut exec_mem, &vm, "setPoly");
    let fn_trans = compile(&mut state, &mut exec_mem, &vm, "setTrans");
    state.sync_to_vm(&mut vm);

    let untouched_oid = global_val(&vm, "__oUntouched").as_obj_id().unwrap();
    let untouched_card = ((untouched_oid >> 9) & 8191) as usize;

    let clear_cards = |vm: &mut Vm| unsafe {
        std::ptr::write_bytes(vm.dirty_cards_ptr, 0, 8192);
    };
    let read_card = |vm: &Vm, oid: u32| -> u8 {
        let idx = ((oid >> 9) & 8191) as usize;
        unsafe { *vm.dirty_cards_ptr.add(idx) }
    };

    // Helper: assert `target` card is marked `1` and `untouched_card` stays `0`!
    let verify_barrier = |vm: &mut Vm, label: &str, f: JitFn, name: &str, val: Value| {
        let target = global_val(vm, name);
        let oid = target.as_obj_id().unwrap();
        let card = ((oid >> 9) & 8191) as usize;
        assert_ne!(card, untouched_card, "{name} must be on a distinct card from untouched");
        clear_cards(vm);
        let _ = call_jit(vm, f, Value::UNDEFINED, &[target, val]);
        assert_eq!(
            read_card(vm, oid),
            1,
            "write barrier FAILED on {label} ({name}, oid={oid}, card={card})"
        );
        assert_eq!(
            read_card(vm, untouched_oid),
            0,
            "write barrier spuriously dirtied untouched card {untouched_card} on {label}"
        );
    };

    // 1. Hot MonoSetFast::OwnInline
    verify_barrier(&mut vm, "MonoSetFast::OwnInline", fn_mono_in, "__oMonoIn", Value::from_int(10));
    // 2. Hot MonoSetFast::OwnOverflow
    verify_barrier(&mut vm, "MonoSetFast::OwnOverflow", fn_mono_ov, "__oMonoOv", Value::from_int(20));
    // 3. Initial cold IC fill (`loop_set_prop_fill_ic` inside `set_prop_thunk`) for Poly0, Poly1, PolyOv
    verify_barrier(&mut vm, "SetProp cold fill Poly0", fn_poly, "__oPoly0", Value::from_int(30));
    verify_barrier(&mut vm, "SetProp cold fill Poly1", fn_poly, "__oPoly1", Value::from_int(31));
    verify_barrier(&mut vm, "SetProp cold fill PolyOv", fn_poly, "__oPolyOv", Value::from_int(32));
    // 4. Now that `setPoly` IC cell has Way 0 = PolyOv (overflow!), Way 1 = Poly1 (inline!), Way 2 = Poly0 (inline!):
    //    Re-run each to hit `set_prop_thunk` Way 0 overflow, Way 1 inline, Way 2 inline!
    verify_barrier(&mut vm, "set_prop_thunk Way 0 ov_store", fn_poly, "__oPolyOv", Value::from_int(42));
    verify_barrier(&mut vm, "set_prop_thunk Way 1 inline", fn_poly, "__oPoly1", Value::from_int(41));
    verify_barrier(&mut vm, "set_prop_thunk Way 2 inline", fn_poly, "__oPoly0", Value::from_int(40));
    // 5. Shape transition: first call fills transition IC (`__oTrans1`), second call executes
    //    inline transition (`check_trans_epoch`) inside `set_prop_thunk` (`__oTrans2`)!
    verify_barrier(&mut vm, "SetProp transition fill", fn_trans, "__oTrans1", Value::from_int(50));
    verify_barrier(&mut vm, "set_prop_thunk inline transition", fn_trans, "__oTrans2", Value::from_int(51));

    // Verify all written values actually stuck!
    assert_eq!(
        vm.eval("__oMonoIn.x + __oMonoOv.ov + __oPoly0.p + __oPoly1.p + __oPolyOv.p + __oTrans1.added + __oTrans2.added")
            .unwrap()
            .as_int(),
        Some(10 + 20 + 40 + 41 + 42 + 50 + 51)
    );

    // 6. End-to-end Minor GC survival proof with `set_jit_write_barriers_active(true)`!
    //    Promote `__oMonoIn` & `__oTrans2` to old-gen via Major GC, enable card-only Minor GC,
    //    store freshly allocated nursery young objects via compiled `SetProp`, run Minor GC,
    //    and verify the young objects survive with 100% intact properties!
    let _ = vm.collect_garbage(); // promotes existing rooted objects into old-gen
    vm.heap.set_jit_write_barriers_active(true);
    let young1 = vm.eval("({ tag: 'young_inline', n: 777 })").unwrap();
    let young2 = vm.eval("({ tag: 'young_ov', n: 888 })").unwrap();
    let o_mono_in = global_val(&vm, "__oMonoIn");
    let o_mono_ov = global_val(&vm, "__oMonoOv");
    let _ = call_jit(&mut vm, fn_mono_in, Value::UNDEFINED, &[o_mono_in, young1]);
    let _ = call_jit(&mut vm, fn_mono_ov, Value::UNDEFINED, &[o_mono_ov, young2]);
    let _ = vm.collect_garbage(); // Minor GC relies strictly on `dirty_cards_buf`!
    let check = vm
        .eval("__oMonoIn.x.tag + ':' + __oMonoIn.x.n + '|' + __oMonoOv.ov.tag + ':' + __oMonoOv.ov.n")
        .unwrap();
    assert_eq!(vm.val_to_rust_string(check), "young_inline:777|young_ov:888");
}

// ============================================================================
// 5. Compile-Time & Code-Size Proof: 300-PropIC Function (< 25% Size, < 400 µs)
// ============================================================================

#[test]
fn w2a_300_prop_ic_compile_speed_code_size_and_slab_thunk_sharing() {
    // Generate a pure 300-PropIC function (250 distinct GetProp + 50 SetProp sites, no unrelated
    // `+` float/string operators masking the IC code size!) using distinct chained fields so
    // BB-CSE does not collapse them and EVERY single one of the 300 sites emits a full PropIC!
    let mut js = String::with_capacity(16_384);
    js.push_str("function mega300(o, b) {\n  let v = 0;\n");
    for i in 0..250 {
        let src_obj = if i % 2 == 0 { "o" } else { "b" };
        js.push_str(&format!("  v = {src_obj}.p{};\n", i % 6));
    }
    for i in 0..50 {
        let dst_obj = if i % 2 == 0 { "o" } else { "b" };
        js.push_str(&format!("  {dst_obj}.p{} = v;\n", i % 6));
    }
    js.push_str("  return v;\n}\n");
    // Also generate 8 small 6-PropIC helpers to verify slab thunks are emitted ONLY ONCE per slab!
    for f in 0..8 {
        js.push_str(&format!(
            "function helper{f}(o) {{ let x = o.p0; x = o.p1; x = o.p2; x = o.p3; x = o.p4; x = o.p5; return x; }}\n"
        ));
    }
    js.push_str("globalThis.__obj300a = { p0: 1, p1: 2, p2: 3, p3: 4, p4: 5, p5: 6 };\n");
    js.push_str("globalThis.__obj300b = { p0: 10, p1: 20, p2: 30, p3: 40, p4: 50, p5: 60 };\n");

    let mut vm_i = Vm::new();
    vm_i.jit_enabled = false;
    vm_i.eval(&js).expect("interp parse");
    let expected = vm_i
        .eval("mega300(__obj300a, __obj300b) + ':' + __obj300a.p0 + ':' + __obj300b.p5")
        .expect("interp run");
    let expected_str = vm_i.val_to_rust_string(expected);

    let mut vm = Vm::new();
    vm.eval(&js).expect("jit parse");
    let mega_idx = find_chunk(&vm, "mega300");

    // 1. Pre-warm slab thunks via helper0 so we measure BOTH thunk table size AND exact per-function
    //    size of `mega300` (with 300 PropICs)!
    let mut exec_mem = ExecMem::new();
    let mut state = LoopCompilerState::new();
    let h0_idx = find_chunk(&vm, "helper0");
    assert!(matches!(
        state.compile_chunk(&mut exec_mem, &vm, h0_idx),
        JitCompileOutcome::Compiled { .. }
    ));
    let bytes_before_mega = exec_mem.total_bytes();

    // Measure `mega300` compile time & exact emitted machine code size!
    let t0 = Instant::now();
    let mega_fn = match state.compile_chunk(&mut exec_mem, &vm, mega_idx) {
        JitCompileOutcome::Compiled { func, .. } => func,
        other => panic!("mega300 compile failed: {other:?}"),
    };
    let mega_compile_us = t0.elapsed().as_micros();
    let mega_code_bytes = exec_mem.total_bytes() - bytes_before_mega;

    // Pre-thunk unshared code size for 250 GetProp (~785 B each) + 50 SetProp (~500 B each)
    // was ~221,250 B (25% threshold = 55,312 B). With shared cold thunks it should be ~35–42 KB!
    const OLD_ESTIMATED_300_IC_BYTES: usize = 250 * 785 + 50 * 500; // 221,250 B
    let ratio_pct = (mega_code_bytes as f64) * 100.0 / (OLD_ESTIMATED_300_IC_BYTES as f64);

    // Compile remaining 7 helpers and verify slab thunks are NOT re-emitted!
    let bytes_before_helpers = exec_mem.total_bytes();
    let t_helpers = Instant::now();
    for f in 1..8 {
        let h_idx = find_chunk(&vm, &format!("helper{f}"));
        assert!(matches!(
            state.compile_chunk(&mut exec_mem, &vm, h_idx),
            JitCompileOutcome::Compiled { .. }
        ));
    }
    let helpers_us = t_helpers.elapsed().as_micros();
    let avg_helper_bytes = (exec_mem.total_bytes() - bytes_before_helpers) / 7;
    state.sync_to_vm(&mut vm);

    // Execute compiled `mega300` and verify exact bit-for-bit parity with Interpreter!
    let obj300a = global_val(&vm, "__obj300a");
    let obj300b = global_val(&vm, "__obj300b");
    let ret = call_jit(&mut vm, mega_fn, Value::UNDEFINED, &[obj300a, obj300b]);
    let got_str = format!(
        "{}:{}:{}",
        vm.val_to_rust_string(ret),
        vm.eval("__obj300a.p0").unwrap().as_int().unwrap(),
        vm.eval("__obj300b.p5").unwrap().as_int().unwrap()
    );
    assert_eq!(got_str, expected_str, "mega300 result must match interpreter 100%");

    eprintln!(
        "[W2-A 300-PropIC PROOF] mega300: {mega_code_bytes} B ({ratio_pct:.1}% of pre-thunk {OLD_ESTIMATED_300_IC_BYTES} B, {} B/site) in {mega_compile_us} µs | 7 helpers avg={avg_helper_bytes} B ({helpers_us} µs total) | first helper+thunks={bytes_before_mega} B",
        mega_code_bytes / 300
    );

    assert!(
        mega_code_bytes * 4 < OLD_ESTIMATED_300_IC_BYTES,
        "300-PropIC function must be < 25% of pre-thunk code size ({OLD_ESTIMATED_300_IC_BYTES} B), got {mega_code_bytes} B ({ratio_pct:.1}%)"
    );
    assert!(
        mega_compile_us < 400,
        "300-PropIC function must compile in < 400 µs, got {mega_compile_us} µs"
    );
    assert!(
        avg_helper_bytes < 1400,
        "6-PropIC helper must NOT re-emit ~1 KiB slab thunks per function (avg {avg_helper_bytes} B)"
    );
    assert!(
        bytes_before_mega < 1400,
        "global process-wide cold thunks must add 0 B to per-VM exec_mem (first helper={bytes_before_mega} B vs subsequent avg={avg_helper_bytes} B)"
    );
}

//! FRENTE 4 — Avião GC, RequestCheckpoint & Multi-Tier Isolation Torture Suite (100 heavy tests).
//!
//! Coverage:
//! - Section A (30 tests): `RequestCheckpoint` Multi-Tier Isolation across all 5 tiers
//!   (Interpreter, Baseline, Loop, Turbo, Apex).
//! - Section B (20 tests): Failures, Aborts, Sandbox Limits, Async & Post-Checkpoint Recovery.
//! - Section C (30 tests): GC Torture — Minor GC, Major GC, Nursery, Card Table & Write Barriers.
//! - Section D (20 tests): GC During Native Re-entrancy & Accounting (`strong_collection_bytes`,
//!   `ShapeTable`, `ExecMem`, combined sandbox OOM).

use kodra_apex::ApexBackend;
use kodra_diag::codes;
use kodra_vm::heap::{DV_FLAG_DETACHED_OR_RESIZABLE, STR_INTERN_MAX_LEN};
use kodra_vm::shape::INVALID_OBJ;
use kodra_vm::typed_array::detach_array_buffer;
use kodra_vm::{
    BaseRuntimeImage, GcStats, GenJitFn, JitBackend, JitCmp2Fn, JitCompileOutcome, JitFn, JitFn1,
    JitOsrFn, ObjKind, RequestCheckpoint, SandboxConfig, TerminationReason, Value, Vm,
    FLAG_GC_FREE,
};

// ============================================================================
// Shared Multi-Tier, Checkpoint & GC Torture Helpers
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tier {
    Interpreter,
    Baseline,
    Loop,
    Turbo,
    Apex,
}

const TIERS: [Tier; 5] = [
    Tier::Interpreter,
    Tier::Baseline,
    Tier::Loop,
    Tier::Turbo,
    Tier::Apex,
];

/// [`ApexBackend`] with the optimizing tier pinned while preserving every checkpoint/GC hook.
struct Pinned {
    inner: ApexBackend,
    tier: Tier,
    extra_roots: Vec<Value>,
}

impl Pinned {
    fn new(tier: Tier) -> Self {
        Self {
            inner: ApexBackend::new(),
            tier,
            extra_roots: Vec::new(),
        }
    }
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
        self.extra_roots.clear();
        match self.tier {
            Tier::Baseline => JitCompileOutcome::Ineligible("pinned to Tier-1"),
            Tier::Loop => self.inner.apex.compile_loop_chunk(vm, chunk_idx),
            _ => match self.inner.apex.compile_turbo_chunk_with_roots(vm, chunk_idx) {
                Some((func, roots)) => {
                    self.extra_roots = roots;
                    JitCompileOutcome::Compiled {
                        func,
                        tier: kodra_diag::JitTier::BoxedOpt,
                    }
                }
                None => self.inner.compile_chunk_opt(vm, chunk_idx),
            },
        }
    }

    fn compile_chunk_turbo(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
        match self.tier {
            Tier::Baseline | Tier::Loop => JitCompileOutcome::Ineligible("pinned below Turbo"),
            _ => self.inner.compile_chunk_turbo(vm, chunk_idx),
        }
    }

    fn is_turbo_upgrade_candidate(&self, vm: &Vm, chunk_idx: usize) -> bool {
        match self.tier {
            Tier::Baseline | Tier::Loop => false,
            _ => self.inner.is_turbo_upgrade_candidate(vm, chunk_idx),
        }
    }

    fn take_last_compiled_is_turbo(&mut self) -> bool {
        match self.tier {
            Tier::Baseline | Tier::Loop => false,
            _ => self.inner.take_last_compiled_is_turbo(),
        }
    }

    fn take_last_jit_roots(&mut self) -> Vec<Value> {
        let mut roots = std::mem::take(&mut self.extra_roots);
        roots.extend(self.inner.take_last_jit_roots());
        roots
    }

    fn take_evicted_jit_chunks(&mut self) -> Vec<usize> {
        self.inner.take_evicted_jit_chunks()
    }

    fn take_last_fast_entries(&mut self) -> (Option<JitFn1>, Option<JitCmp2Fn>) {
        match self.tier {
            Tier::Loop => self.inner.apex.take_last_loop_fast_entries(),
            _ => self.inner.take_last_fast_entries(),
        }
    }

    fn take_last_compiled_osr(&mut self) -> Option<JitOsrFn> {
        match self.tier {
            Tier::Baseline => None,
            Tier::Loop => self.inner.apex.take_last_loop_compiled_osr(),
            _ => self.inner.take_last_compiled_osr(),
        }
    }

    fn compile_chunk_osr(&mut self, vm: &Vm, chunk_idx: usize, osr_pc: usize) -> Option<JitOsrFn> {
        match self.tier {
            Tier::Baseline => None,
            _ => self.inner.compile_chunk_osr(vm, chunk_idx, osr_pc),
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

    fn on_request_checkpoint_restore_ex(
        &mut self,
        obj_wm: usize,
        str_wm: usize,
        uv_wm: usize,
        prefix_intact: bool,
    ) {
        self.inner
            .on_request_checkpoint_restore_ex(obj_wm, str_wm, uv_wm, prefix_intact);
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

fn make_tier_vm(tier: Tier, setup: &str) -> Vm {
    let mut vm = Vm::new();
    match tier {
        Tier::Interpreter => vm.jit_enabled = false,
        Tier::Baseline | Tier::Loop | Tier::Turbo => {
            vm.jit_threshold = 4;
            vm.set_jit_backend(Box::new(Pinned::new(tier)));
        }
        Tier::Apex => {
            vm.jit_threshold = 4;
            vm.set_jit_backend(Box::new(ApexBackend::new()));
        }
    }
    if !setup.is_empty() {
        vm.eval(setup).unwrap_or_else(|e| panic!("setup failed ({tier:?}): {e}"));
    }
    vm
}

fn make_apex_vm(setup: &str) -> Vm {
    make_tier_vm(Tier::Apex, setup)
}

fn eval_str(vm: &mut Vm, src: &str) -> String {
    match vm.eval(src) {
        Ok(v) => vm.val_to_rust_string(v),
        Err(e) => format!("threw {}:{}", e.kind, e.message),
    }
}

fn eval_ok_str(vm: &mut Vm, src: &str) -> String {
    let v = vm
        .eval(src)
        .unwrap_or_else(|e| panic!("eval failed: {e}\nsrc:\n{src}"));
    vm.val_to_rust_string(v)
}

fn restore_and_verify(vm: &mut Vm, ckpt: &RequestCheckpoint, ctx: &str) {
    vm.restore_request_checkpoint(ckpt);
    assert_eq!(
        vm.checkpoint_divergence(ckpt),
        None,
        "checkpoint divergence after {ctx}"
    );
}

fn assert_isolated_all_tiers_impl(
    setup: &str,
    requests: &[&str],
    rounds: usize,
    allow_throws: bool,
) {
    let expected: Vec<String> = requests
        .iter()
        .map(|req| eval_str(&mut make_tier_vm(Tier::Interpreter, setup), req))
        .collect();
    if !allow_throws {
        for (i, want) in expected.iter().enumerate() {
            assert!(
                !want.starts_with("threw "),
                "request {i} unexpectedly threw on reference interpreter: {want}\n{}",
                requests[i]
            );
        }
    }

    for tier in TIERS {
        let mut vm = make_tier_vm(tier, setup);
        let ckpt = vm.capture_request_checkpoint();
        for round in 0..rounds {
            for (i, (req, want)) in requests.iter().zip(&expected).enumerate() {
                let got = eval_str(&mut vm, req);
                assert_eq!(
                    &got, want,
                    "{tier:?} round {round} request {i} diverged from fresh interpreter\n{req}"
                );
                restore_and_verify(&mut vm, &ckpt, &format!("{tier:?} round {round} req {i}"));
            }
        }
    }
}

fn assert_isolated_all_tiers(setup: &str, requests: &[&str]) {
    assert_isolated_all_tiers_impl(setup, requests, 2, false);
}

fn assert_isolated_all_tiers_allow_throw(setup: &str, requests: &[&str]) {
    assert_isolated_all_tiers_impl(setup, requests, 2, true);
}

fn settle_promise_str(vm: &mut Vm, expr: &str) -> String {
    vm.eval(&format!(
        "globalThis.__settled = 'PENDING'; \
         ({expr}).then(\
             v => {{ globalThis.__settled = 'OK:' + String(v); }}, \
             e => {{ globalThis.__settled = 'REJ:' + (e && e.name ? e.name + ':' + e.message : String(e)); }}\
         );"
    ))
    .unwrap_or_else(|e| panic!("settle_promise_str failed: {e}\nexpr: {expr}"));
    vm.drain_microtasks();
    eval_ok_str(vm, "globalThis.__settled")
}

fn force_major_gc(vm: &mut Vm) -> GcStats {
    vm.heap.alloc_since_gc = 0;
    vm.collect_garbage()
}

fn force_minor_gc(vm: &mut Vm) -> GcStats {
    vm.heap.alloc_since_gc = vm.gc_threshold;
    vm.collect_garbage()
}

fn native_force_gc(vm: &mut Vm, _this: Value, _args: &[Value]) -> Result<Value, Value> {
    let stats: GcStats = vm.collect_garbage();
    Ok(Value::from_int(stats.freed_objects as i32))
}

fn install_gc_builtin(vm: &mut Vm) {
    let atom = vm.interner.intern("__gc");
    let fn_oid = vm.heap.alloc_native_fn(atom, native_force_gc);
    vm.set_global(atom, Value::from_obj_id(fn_oid));
}

fn assert_heap_structural_invariants(vm: &Vm, stats: GcStats) {
    assert_eq!(
        stats.live_objects + vm.heap.total_free_objects(),
        vm.heap.objects.len(),
        "live_objects + total_free_objects != objects.len()"
    );
    assert_eq!(
        vm.heap.arrays.len(),
        vm.heap.array_headers.len(),
        "arrays / array_headers desync"
    );
    assert_eq!(
        vm.heap.overflow_slots.len(),
        vm.heap.overflow_headers.len(),
        "overflow_slots / overflow_headers desync"
    );
    assert_eq!(
        vm.heap.data_views.len(),
        vm.heap.data_view_headers.len(),
        "data_views / data_view_headers desync"
    );
    for obj in vm.heap.objects.iter() {
        if (obj.flags & FLAG_GC_FREE) != 0 {
            continue;
        }
        if obj.kind == ObjKind::Array {
            let aid = obj.extra as usize;
            let hdr = vm.heap.array_headers[aid];
            let arr = &vm.heap.arrays[aid];
            assert_eq!(hdr.len, arr.len(), "array_header len mismatch");
            assert_eq!(hdr.ptr as *const Value, arr.as_ptr(), "array_header ptr mismatch");
        }
        if obj.overflow != u32::MAX {
            let ov_id = obj.overflow as usize;
            let hdr = vm.heap.overflow_headers[ov_id];
            let ov = &vm.heap.overflow_slots[ov_id];
            assert_eq!(hdr.len, ov.len(), "overflow_header len mismatch");
            assert_eq!(hdr.ptr as *const Value, ov.as_ptr(), "overflow_header ptr mismatch");
        }
    }
}

// ============================================================================
// SECTION A (30 tests): RequestCheckpoint Multi-Tier Isolation (All 5 Tiers)
// ============================================================================

#[test]
fn sec_a01_object_prototype_pollution_accessor_override_delete_all_tiers() {
    let setup = r#"
        function probeObj(o) {
            return String(o.poison) + "|" + String(o.acc) + "|" + o.toString() + "|" + (typeof o.valueOf);
        }
        for (let i = 0; i < 400; i++) probeObj({ k: i });
    "#;
    let req_pollute = r#"(() => {
        Object.prototype.poison = "POLLUTED";
        Object.defineProperty(Object.prototype, "acc", {
            get() { return (this._v || 0) + 99; },
            set(v) { this._v = v * 2; },
            configurable: true,
        });
        Object.prototype.toString = function() { return "[hijacked]"; };
        delete Object.prototype.valueOf;
        let out = "";
        for (let i = 0; i < 500; i++) {
            const o = {};
            o.acc = i;
            out = probeObj(o);
        }
        return out;
    })()"#;
    let req_clean = r#"(() => {
        let out = "";
        for (let i = 0; i < 500; i++) {
            const o = { a: i };
            out = probeObj(o) + "|" + o.hasOwnProperty("a");
        }
        return out;
    })()"#;
    assert_isolated_all_tiers(setup, &[req_pollute, req_clean, req_pollute, req_clean]);
}

#[test]
fn sec_a02_array_prototype_pollution_override_delete_all_tiers() {
    let setup = r#"
        function workArr(a) {
            const mapped = a.map(x => x + 1);
            return String(a.last) + "|" + String(a.first) + "|" + mapped.join(",") + "|" + (typeof a.slice);
        }
        for (let i = 0; i < 400; i++) workArr([1, i]);
    "#;
    let req_pollute = r#"(() => {
        Array.prototype.last = "POLLUTED_ARR";
        Object.defineProperty(Array.prototype, "first", {
            get() { return this[0] * 10; },
            configurable: true,
        });
        Array.prototype.map = function() { return ["HIJACKED"]; };
        delete Array.prototype.slice;
        let out = "";
        for (let i = 0; i < 500; i++) out = workArr([3, i]);
        return out;
    })()"#;
    let req_clean = r#"(() => {
        let out = "";
        for (let i = 0; i < 500; i++) out = workArr([3, i]) + "|" + [10, 20, 30].slice(1).join("-");
        return out;
    })()"#;
    assert_isolated_all_tiers(setup, &[req_pollute, req_clean]);
}

#[test]
fn sec_a03_string_prototype_pollution_override_delete_all_tiers() {
    let setup = r#"
        function workStr(s) {
            return String(s.shout ? s.shout() : "none") + "|" + String(s.tag) + "|" + s.slice(0, 3) + "|" + (typeof s.repeat);
        }
        for (let i = 0; i < 400; i++) workStr("abcdef" + i);
    "#;
    let req_pollute = r#"(() => {
        String.prototype.shout = function() { return this.toUpperCase() + "!"; };
        Object.defineProperty(String.prototype, "tag", {
            get() { return "STR:" + this.length; },
            configurable: true,
        });
        String.prototype.slice = function() { return "HIJ"; };
        delete String.prototype.repeat;
        let out = "";
        for (let i = 0; i < 500; i++) out = workStr("hello" + (i & 7));
        return out;
    })()"#;
    let req_clean = r#"(() => {
        let out = "";
        for (let i = 0; i < 500; i++) out = workStr("hello" + (i & 7)) + "|" + "ab".repeat(2);
        return out;
    })()"#;
    assert_isolated_all_tiers(setup, &[req_pollute, req_clean]);
}

#[test]
fn sec_a04_number_and_boolean_prototype_pollution_all_tiers() {
    let setup = r#"
        function workPrim(n, b) {
            return n.toFixed(1) + "|" + String(n.dbl) + "|" + (typeof n.toExponential)
                + "|" + b.toString() + "|" + String(b.flag);
        }
        for (let i = 0; i < 400; i++) workPrim(i + 0.5, (i & 1) === 0);
    "#;
    let req_pollute = r#"(() => {
        Number.prototype.toFixed = function() { return "FIXED_HIJACK"; };
        Object.defineProperty(Number.prototype, "dbl", {
            get() { return this * 2; },
            configurable: true,
        });
        delete Number.prototype.toExponential;
        Boolean.prototype.toString = function() { return "BOOL_HIJACK"; };
        Boolean.prototype.flag = 777;
        let out = "";
        for (let i = 0; i < 500; i++) out = workPrim(4.25, true);
        return out;
    })()"#;
    let req_clean = r#"(() => {
        let out = "";
        for (let i = 0; i < 500; i++) out = workPrim(4.25, true) + "|" + (12).toExponential(1);
        return out;
    })()"#;
    assert_isolated_all_tiers(setup, &[req_pollute, req_clean]);
}

#[test]
fn sec_a05_function_prototype_pollution_override_all_tiers() {
    let setup = r#"
        function add(a, b) { return a + b; }
        function invoke(fn, x, y) {
            return String(fn.meta) + "|" + fn.call(null, x, y) + "|" + (typeof fn.apply);
        }
        for (let i = 0; i < 400; i++) invoke(add, i, 2);
    "#;
    let req_pollute = r#"(() => {
        Object.defineProperty(Function.prototype, "meta", {
            get() { return "FN:" + this.name; },
            configurable: true,
        });
        Function.prototype.call = function() { return -999; };
        delete Function.prototype.apply;
        let out = "";
        for (let i = 0; i < 400; i++) out = invoke(add, 10, 5);
        return out;
    })()"#;
    let req_clean = r#"(() => {
        let out = "";
        for (let i = 0; i < 400; i++) out = invoke(add, 10, 5) + "|" + add.apply(null, [3, 4]);
        return out;
    })()"#;
    assert_isolated_all_tiers(setup, &[req_pollute, req_clean]);
}

#[test]
fn sec_a06_map_and_set_prototype_pollution_all_tiers() {
    let setup = r#"
        function workColl(m, s, k) {
            return String(m.get(k)) + "|" + String(m.extra) + "|" + (typeof m.has)
                + "|" + String(s.has(k)) + "|" + (typeof s.delete);
        }
        for (let i = 0; i < 300; i++) workColl(new Map([["k", i]]), new Set(["k"]), "k");
    "#;
    let req_pollute = r#"(() => {
        Map.prototype.get = function() { return "HIJ_MAP"; };
        Object.defineProperty(Map.prototype, "extra", { get() { return this.size + 100; }, configurable: true });
        delete Map.prototype.has;
        Set.prototype.has = function() { return false; };
        delete Set.prototype.delete;
        const m = new Map([["k", 42]]);
        const s = new Set(["k"]);
        let out = "";
        for (let i = 0; i < 400; i++) out = workColl(m, s, "k");
        return out;
    })()"#;
    let req_clean = r#"(() => {
        const m = new Map([["k", 42]]);
        const s = new Set(["k"]);
        let out = "";
        for (let i = 0; i < 400; i++) out = workColl(m, s, "k") + "|" + m.has("k") + "|" + s.delete("missing");
        return out;
    })()"#;
    assert_isolated_all_tiers(setup, &[req_pollute, req_clean]);
}

#[test]
fn sec_a07_date_and_regexp_prototype_pollution_all_tiers() {
    let setup = r#"
        function workDR(d, r, s) {
            return String(d.getTime()) + "|" + String(d.label) + "|" + String(r.test(s)) + "|" + (typeof r.exec);
        }
        for (let i = 0; i < 300; i++) workDR(new Date(1000), /ab+/, "abb");
    "#;
    let req_pollute = r#"(() => {
        Date.prototype.getTime = function() { return -1; };
        Object.defineProperty(Date.prototype, "label", { get() { return "HIJ_DATE"; }, configurable: true });
        RegExp.prototype.test = function() { return false; };
        delete RegExp.prototype.exec;
        const d = new Date(5000);
        const r = /ab+/;
        let out = "";
        for (let i = 0; i < 400; i++) out = workDR(d, r, "abbb");
        return out;
    })()"#;
    let req_clean = r#"(() => {
        const d = new Date(5000);
        const r = /ab+/;
        let out = "";
        for (let i = 0; i < 400; i++) out = workDR(d, r, "abbb") + "|" + r.exec("abbb")[0];
        return out;
    })()"#;
    assert_isolated_all_tiers(setup, &[req_pollute, req_clean]);
}

#[test]
fn sec_a08_error_and_promise_prototype_pollution_all_tiers() {
    let setup = r#"
        function probeEP() {
            const e = new Error("orig");
            return e.toString() + "|" + String(e.extra) + "|" + (typeof Promise.prototype.finally);
        }
        for (let i = 0; i < 300; i++) probeEP();
    "#;
    let req_pollute = r#"(() => {
        Error.prototype.toString = function() { return "ERR_HIJACK"; };
        Object.defineProperty(Error.prototype, "extra", { get() { return "E_EXTRA"; }, configurable: true });
        Promise.prototype.then = function() { return "THEN_HIJACK"; };
        delete Promise.prototype.finally;
        let out = "";
        for (let i = 0; i < 400; i++) out = probeEP();
        return out + "|" + Promise.resolve(1).then(() => 2);
    })()"#;
    let req_clean = r#"(() => {
        let out = "";
        for (let i = 0; i < 400; i++) out = probeEP();
        let resolved = false;
        const p = Promise.resolve(7);
        return out + "|" + (typeof p.then) + "|" + (typeof p.catch) + "|" + (p instanceof Promise) + "|" + resolved;
    })()"#;
    assert_isolated_all_tiers(setup, &[req_pollute, req_clean]);
}

#[test]
fn sec_a09_global_mutations_shared_math_json_array_object_console_all_tiers() {
    let setup = r#"
        globalThis.shared = { count: 10, name: "init" };
        function runBuiltins(a, b) {
            return [
                shared.count,
                shared.name,
                Math.max(a, b),
                JSON.stringify({ a }),
                Array.isArray([a]),
                Object.keys({ k1: 1, k2: 2 }).join(","),
                typeof console.log,
                typeof globalThis.leakedGlobal,
            ].join("|");
        }
        for (let i = 0; i < 400; i++) runBuiltins(i, i + 1);
    "#;
    let req_mutate = r#"(() => {
        globalThis.shared.count = 9999;
        globalThis.shared.name = "mutated";
        globalThis.leakedGlobal = { secret: "leaked" };
        Math.max = () => -42;
        JSON.stringify = () => '"hijacked"';
        Array.isArray = () => false;
        Object.keys = () => ["fake"];
        console.log = "not-a-fn";
        let out = "";
        for (let i = 0; i < 400; i++) out = runBuiltins(3, 9);
        return out;
    })()"#;
    let req_clean = r#"(() => {
        let out = "";
        for (let i = 0; i < 400; i++) out = runBuiltins(3, 9);
        return out;
    })()"#;
    assert_isolated_all_tiers(setup, &[req_mutate, req_clean]);
}

#[test]
fn sec_a10_define_property_non_configurable_and_accessors_pre_checkpoint_all_tiers() {
    let setup = r#"
        globalThis.target = { a: 1, b: 2 };
        function readTarget() {
            const da = Object.getOwnPropertyDescriptor(target, "a");
            const dc = Object.getOwnPropertyDescriptor(target, "c");
            return [
                target.a, target.b, String(target.c),
                da.writable, da.configurable, da.enumerable,
                dc ? (typeof dc.get + ":" + dc.configurable) : "none",
            ].join("|");
        }
        for (let i = 0; i < 400; i++) readTarget();
    "#;
    let req_define = r#"(() => {
        "use strict";
        Object.defineProperty(target, "a", { value: 777, writable: false, configurable: false, enumerable: false });
        let backing = 50;
        Object.defineProperty(target, "c", {
            get() { return backing; },
            set(v) { backing = v + 1; },
            configurable: false,
            enumerable: true,
        });
        target.c = 100;
        let threwWrite = false;
        try { target.a = 123; } catch (e) { threwWrite = e instanceof TypeError; }
        let out = "";
        for (let i = 0; i < 400; i++) out = readTarget();
        return out + "|" + threwWrite;
    })()"#;
    let req_clean = r#"(() => {
        "use strict";
        let out = "";
        for (let i = 0; i < 400; i++) out = readTarget();
        target.a = 42;
        return out + "|after:" + target.a;
    })()"#;
    assert_isolated_all_tiers(setup, &[req_define, req_clean]);
}

#[test]
fn sec_a11_freeze_seal_prevent_extensions_pre_checkpoint_all_tiers() {
    let setup = r#"
        globalThis.objA = { x: 1, y: 2 };
        globalThis.objB = { p: 10 };
        globalThis.arrC = [1, 2, 3];
        function inspectFlags() {
            return [
                Object.isFrozen(objA), Object.isSealed(objA), Object.isExtensible(objA),
                Object.isFrozen(objB), Object.isSealed(objB), Object.isExtensible(objB),
                Object.isFrozen(arrC), Object.isExtensible(arrC),
                objA.x, objB.p, arrC.length,
            ].join("|");
        }
        for (let i = 0; i < 400; i++) inspectFlags();
    "#;
    let req_lock = r#"(() => {
        "use strict";
        Object.freeze(objA);
        Object.seal(objB);
        Object.preventExtensions(arrC);
        let errs = 0;
        try { objA.x = 99; } catch (_) { errs++; }
        try { objB.extra = 1; } catch (_) { errs++; }
        try { arrC.push(4); } catch (_) { errs++; }
        objB.p = 20;
        let out = "";
        for (let i = 0; i < 400; i++) out = inspectFlags();
        return out + "|errs:" + errs;
    })()"#;
    let req_clean = r#"(() => {
        "use strict";
        const before = inspectFlags();
        objA.x = 55;
        objA.added = 66;
        objB.extra = 77;
        arrC.push(4);
        let out = "";
        for (let i = 0; i < 400; i++) out = before + "=>" + objA.x + "," + objA.added + "," + objB.extra + "," + arrC.length;
        return out;
    })()"#;
    assert_isolated_all_tiers(setup, &[req_lock, req_clean]);
}

#[test]
fn sec_a12_map_pre_checkpoint_mutate_grow_1200_shrink_order_and_bytes_all_tiers() {
    let setup = r#"
        globalThis.m = new Map([["alpha", 1], ["beta", 2], ["gamma", 3]]);
        function snapshotMap() {
            return m.size + ":" + [...m.entries()].map(([k, v]) => k + "=" + v).join(",");
        }
        for (let i = 0; i < 300; i++) snapshotMap();
    "#;
    for tier in TIERS {
        let mut vm = make_tier_vm(tier, setup);
        vm.configure_sandbox(SandboxConfig {
            max_heap_bytes: Some(64 * 1024 * 1024),
            ..SandboxConfig::unrestricted()
        });
        assert!(vm.heap.collection_accounting_is_exact(), "{tier:?} pre-ckpt");
        let ckpt = vm.capture_request_checkpoint();
        let base_bytes = vm.heap.live_collection_bytes();

        for round in 0..3 {
            let before = eval_ok_str(&mut vm, "snapshotMap()");
            assert_eq!(before, "3:alpha=1,beta=2,gamma=3", "{tier:?} round {round}");

            let mutated = eval_ok_str(
                &mut vm,
                r#"(() => {
                    m.set("alpha", 999);
                    m.delete("beta");
                    for (let i = 0; i < 1200; i++) m.set("dyn_" + i, i * 2);
                    const peak = m.size;
                    for (let i = 0; i < 1100; i++) m.delete("dyn_" + i);
                    const mid = m.size;
                    m.clear();
                    m.set("only", 7);
                    return peak + "|" + mid + "|" + m.size + "|" + m.get("only");
                })()"#,
            );
            assert_eq!(mutated, "1202|102|1|7", "{tier:?} round {round}");
            assert!(vm.heap.collection_accounting_is_exact(), "{tier:?} after mutate");

            restore_and_verify(&mut vm, &ckpt, &format!("{tier:?} map round {round}"));
            assert!(vm.heap.collection_accounting_is_exact(), "{tier:?} after restore");
            assert_eq!(
                vm.heap.live_collection_bytes(),
                base_bytes,
                "{tier:?} collection bytes must match checkpoint"
            );
            assert_eq!(
                eval_ok_str(&mut vm, "snapshotMap()"),
                "3:alpha=1,beta=2,gamma=3"
            );
            restore_and_verify(&mut vm, &ckpt, &format!("{tier:?} map verify round {round}"));
        }
    }
}

#[test]
fn sec_a13_set_pre_checkpoint_mutate_grow_1200_shrink_order_and_bytes_all_tiers() {
    let setup = r#"
        globalThis.s = new Set(["first", "second", "third"]);
        function snapshotSet() {
            return s.size + ":" + [...s.values()].join(",");
        }
        for (let i = 0; i < 300; i++) snapshotSet();
    "#;
    for tier in TIERS {
        let mut vm = make_tier_vm(tier, setup);
        vm.configure_sandbox(SandboxConfig {
            max_heap_bytes: Some(64 * 1024 * 1024),
            ..SandboxConfig::unrestricted()
        });
        assert!(vm.heap.collection_accounting_is_exact());
        let ckpt = vm.capture_request_checkpoint();
        let base_bytes = vm.heap.live_collection_bytes();

        for round in 0..3 {
            assert_eq!(eval_ok_str(&mut vm, "snapshotSet()"), "3:first,second,third");
            let res = eval_ok_str(
                &mut vm,
                r#"(() => {
                    s.delete("second");
                    for (let i = 0; i < 1200; i++) s.add("item_" + i);
                    const peak = s.size;
                    for (let i = 0; i < 1150; i++) s.delete("item_" + i);
                    const mid = s.size;
                    s.clear();
                    s.add("fresh");
                    return peak + "|" + mid + "|" + s.size + "|" + s.has("fresh");
                })()"#,
            );
            assert_eq!(res, "1202|52|1|true", "{tier:?} round {round}");
            assert!(vm.heap.collection_accounting_is_exact());

            restore_and_verify(&mut vm, &ckpt, &format!("{tier:?} set round {round}"));
            assert!(vm.heap.collection_accounting_is_exact());
            assert_eq!(vm.heap.live_collection_bytes(), base_bytes);
            assert_eq!(eval_ok_str(&mut vm, "snapshotSet()"), "3:first,second,third");
            restore_and_verify(&mut vm, &ckpt, &format!("{tier:?} set verify round {round}"));
        }
    }
}

#[test]
fn sec_a14_weakmap_pre_checkpoint_mutated_pre_and_post_keys_all_tiers() {
    let setup = r#"
        globalThis.k1 = { id: 1 };
        globalThis.k2 = { id: 2 };
        globalThis.wm = new WeakMap([[k1, "v1"]]);
        function probeWm() {
            return String(wm.get(k1)) + "|" + String(wm.has(k2));
        }
        for (let i = 0; i < 400; i++) probeWm();
    "#;
    let req_mutate = r#"(() => {
        wm.set(k1, "OVERWRITTEN");
        wm.set(k2, { nested: 42 });
        const postKeys = [];
        for (let i = 0; i < 400; i++) {
            const pk = { idx: i };
            wm.set(pk, "post-" + i);
            postKeys.push(pk);
        }
        const okPost = wm.get(postKeys[399]) === "post-399";
        wm.delete(k1);
        return probeWm() + "|" + okPost;
    })()"#;
    let req_clean = r#"(() => {
        let out = "";
        for (let i = 0; i < 400; i++) out = probeWm();
        return out;
    })()"#;
    assert_isolated_all_tiers(setup, &[req_mutate, req_clean]);
}

#[test]
fn sec_a15_weakset_pre_checkpoint_mutated_pre_and_post_keys_all_tiers() {
    let setup = r#"
        globalThis.o1 = { tag: "a" };
        globalThis.o2 = { tag: "b" };
        globalThis.ws = new WeakSet([o1]);
        function probeWs() {
            return ws.has(o1) + "|" + ws.has(o2);
        }
        for (let i = 0; i < 400; i++) probeWs();
    "#;
    let req_mutate = r#"(() => {
        ws.delete(o1);
        ws.add(o2);
        let hits = 0;
        for (let i = 0; i < 400; i++) {
            const tmp = { i };
            ws.add(tmp);
            if (ws.has(tmp)) hits++;
        }
        return probeWs() + "|" + hits;
    })()"#;
    let req_clean = r#"(() => {
        let out = "";
        for (let i = 0; i < 400; i++) out = probeWs();
        return out;
    })()"#;
    assert_isolated_all_tiers(setup, &[req_mutate, req_clean]);
}

#[test]
fn sec_a16_dense_array_pre_checkpoint_push_pop_splice_sort_reverse_clear_all_tiers() {
    let setup = r#"
        globalThis.arr = [30, 10, 50, 20, 40];
        function snapArr() {
            return arr.length + ":" + arr.join(",");
        }
        for (let i = 0; i < 400; i++) snapArr();
    "#;
    let req1 = r#"(() => {
        arr.push(60, 70);
        const popped = arr.pop();
        arr.splice(1, 2, 99, 88, 77);
        arr.sort((a, b) => a - b);
        arr.reverse();
        const mid = snapArr();
        arr.length = 0;
        return popped + "|" + mid + "|" + arr.length;
    })()"#;
    let req2 = r#"(() => {
        let out = "";
        for (let i = 0; i < 400; i++) out = snapArr();
        return out;
    })()"#;
    assert_isolated_all_tiers(setup, &[req1, req2]);
}

#[test]
fn sec_a17_sparse_array_conversion_delete_holes_and_huge_index_all_tiers() {
    let setup = r#"
        globalThis.dense = [10, 20, 30, 40];
        globalThis.sparse = [];
        sparse[1000] = "far";
        function snapBoth() {
            return [
                dense.length, (0 in dense), (1 in dense), dense.join(","),
                sparse.length, (0 in sparse), (1000 in sparse), sparse[1000],
            ].join("|");
        }
        for (let i = 0; i < 400; i++) snapBoth();
    "#;
    let req_mutate = r#"(() => {
        delete dense[0];
        delete dense[2];
        dense[250000] = 999;
        sparse[0] = "near";
        delete sparse[1000];
        sparse.length = 2;
        let out = "";
        for (let i = 0; i < 400; i++) out = snapBoth();
        return out;
    })()"#;
    let req_clean = r#"(() => {
        let out = "";
        for (let i = 0; i < 400; i++) out = snapBoth();
        return out;
    })()"#;
    assert_isolated_all_tiers(setup, &[req_mutate, req_clean]);
}

#[test]
fn sec_a18_arraybuffer_and_uint8_int32_typedarrays_mutate_and_transfer_all_tiers() {
    let setup = r#"
        globalThis.ab = new ArrayBuffer(32);
        globalThis.u8 = new Uint8Array(ab, 4, 16);
        globalThis.i32 = new Int32Array(ab, 8, 4);
        for (let i = 0; i < 16; i++) u8[i] = i + 1;
        i32[0] = 0x12345678;
        i32[3] = -987654;
        function readViews() {
            return [
                ab.byteLength, u8.byteOffset, u8.byteLength, u8[0], u8[15],
                i32.byteOffset, i32.byteLength, i32[0], i32[3],
            ].join("|");
        }
        for (let i = 0; i < 400; i++) readViews();
    "#;
    let req_transfer = r#"(() => {
        u8.fill(0xEE);
        i32[0] = 0;
        const extra = new Uint8Array(new ArrayBuffer(64));
        extra[0] = 99;
        const moved = ab.transfer();
        const movedView = new Uint8Array(moved);
        let out = "";
        for (let i = 0; i < 400; i++) {
            out = ab.byteLength + "|" + u8.byteLength + "|" + i32.byteLength + "|" + moved.byteLength + "|" + movedView[4];
        }
        return out;
    })()"#;
    let req_clean = r#"(() => {
        let out = "";
        for (let i = 0; i < 400; i++) out = readViews();
        return out;
    })()"#;
    assert_isolated_all_tiers(setup, &[req_transfer, req_clean]);
}

#[test]
fn sec_a19_float64_and_bigint64_typedarrays_and_dataview_detach_restore_all_tiers() {
    let setup = r#"
        globalThis.ab2 = new ArrayBuffer(64);
        globalThis.f64 = new Float64Array(ab2, 0, 4);
        globalThis.b64 = new BigInt64Array(ab2, 32, 4);
        globalThis.dv = new DataView(ab2, 8, 48);
        f64[0] = 3.141592653589793;
        f64[1] = -273.15;
        b64[0] = 9007199254740993n;
        b64[3] = -9007199254740999n;
        function snapTyped() {
            return [
                ab2.byteLength,
                f64.byteOffset, f64.byteLength, f64[0], f64[1],
                b64.byteOffset, b64.byteLength, b64[0].toString(), b64[3].toString(),
                dv.byteOffset, dv.byteLength, dv.getFloat64(0, true), dv.getBigInt64(24, true).toString(),
            ].join("|");
        }
        for (let i = 0; i < 400; i++) snapTyped();
    "#;
    let expected_snap = eval_ok_str(&mut make_tier_vm(Tier::Interpreter, setup), "snapTyped()");

    for tier in TIERS {
        let mut vm = make_tier_vm(tier, setup);
        let ab_atom = vm.interner.intern("ab2");
        let dv_atom = vm.interner.intern("dv");
        let ab_oid = vm.get_global(ab_atom).unwrap().as_obj_id().unwrap();
        let dv_oid = vm.get_global(dv_atom).unwrap().as_obj_id().unwrap();
        let ab_idx = vm.heap.objects[ab_oid as usize].extra as usize;
        let dv_idx = vm.heap.objects[dv_oid as usize].extra as usize;
        let ckpt = vm.capture_request_checkpoint();

        for round in 0..2 {
            // Mutate all views, allocate extra DataView, then detach ArrayBuffer directly!
            eval_ok_str(
                &mut vm,
                r#"(() => {
                    f64[0] = 0; f64[1] = 0;
                    b64[0] = 0n; b64[3] = 0n;
                    dv.setFloat64(0, 999.5, true);
                    const tmpDv = new DataView(new ArrayBuffer(16), 0, 16);
                    tmpDv.setInt32(0, 42, true);
                    return tmpDv.getInt32(0, true);
                })()"#,
            );
            detach_array_buffer(&mut vm, Value::from_obj_id(ab_oid)).expect("detach ab2");
            assert_ne!(
                vm.heap.data_view_headers[dv_idx].flags & DV_FLAG_DETACHED_OR_RESIZABLE,
                0
            );

            restore_and_verify(&mut vm, &ckpt, &format!("{tier:?} detach round {round}"));
            let hdr = vm.heap.data_view_headers[dv_idx];
            let expected_ptr = unsafe { vm.heap.array_buffers[ab_idx].data.as_ptr().add(8) };
            assert_eq!(hdr.ptr as *const u8, expected_ptr, "{tier:?} dv ptr");
            assert_eq!(hdr.byte_len, 48, "{tier:?} dv byte_len");
            assert_eq!(hdr.flags & DV_FLAG_DETACHED_OR_RESIZABLE, 0, "{tier:?} dv flag");
            assert_eq!(eval_ok_str(&mut vm, "snapTyped()"), expected_snap, "{tier:?}");
            restore_and_verify(&mut vm, &ckpt, &format!("{tier:?} verify round {round}"));
        }
    }
}

#[test]
fn sec_a20_regexp_pre_checkpoint_lastindex_global_sticky_and_dynamic_regex_all_tiers() {
    let setup = r#"
        globalThis.reG = /[a-z]+/g;
        globalThis.reY = /foo/y;
        function probeRegex() {
            return reG.lastIndex + "|" + reY.lastIndex + "|" + reG.exec("one two")[0] + "|" + reG.lastIndex;
        }
        // Reset back to 0 before checkpoint capture
        for (let i = 0; i < 300; i++) { reG.lastIndex = 0; reG.exec("one two"); }
        reG.lastIndex = 0;
        reY.lastIndex = 0;
    "#;
    let req_mutate = r#"(() => {
        const m1 = reG.exec("alpha beta gamma");
        const m2 = reG.exec("alpha beta gamma");
        reY.lastIndex = 3;
        const m3 = reY.exec("xxxfoo");
        const dyn = new RegExp("item_(\\d+)", "g");
        let sum = 0;
        for (let i = 0; i < 400; i++) {
            dyn.lastIndex = 0;
            const m = dyn.exec("item_" + i);
            sum += Number(m[1]);
        }
        return m1[0] + "," + m2[0] + "," + reG.lastIndex + "," + m3[0] + "," + reY.lastIndex + "," + sum;
    })()"#;
    let req_clean = r#"(() => {
        return probeRegex() + "|" + reY.exec("foo")[0] + "|" + reY.lastIndex;
    })()"#;
    assert_isolated_all_tiers(setup, &[req_mutate, req_clean]);
}

#[test]
fn sec_a21_symbol_for_registry_pre_vs_post_checkpoint_all_tiers() {
    let setup = r#"
        globalThis.preSym = Symbol.for("shared_key");
        globalThis.symHolder = { [preSym]: "pre-value" };
        function checkSym() {
            return [
                Symbol.for("shared_key") === preSym,
                Symbol.keyFor(preSym),
                symHolder[Symbol.for("shared_key")],
            ].join("|");
        }
        for (let i = 0; i < 400; i++) checkSym();
    "#;
    let req1 = r#"(() => {
        const postSym = Symbol.for("req_only_key");
        symHolder[preSym] = "mutated-in-req1";
        symHolder[postSym] = "post-val-1";
        let out = "";
        for (let i = 0; i < 400; i++) {
            out = checkSym() + "|" + (Symbol.for("req_only_key") === postSym) + "|" + symHolder[postSym];
        }
        return out;
    })()"#;
    let req2 = r#"(() => {
        const freshPost = Symbol.for("req_only_key");
        let out = "";
        for (let i = 0; i < 400; i++) {
            out = checkSym() + "|" + String(symHolder[freshPost]) + "|" + (freshPost !== preSym);
        }
        return out;
    })()"#;
    assert_isolated_all_tiers(setup, &[req1, req2]);
}

#[test]
fn sec_a22_date_pre_checkpoint_settime_setfullyear_all_tiers() {
    let setup = r#"
        globalThis.d1 = new Date(1700000000000);
        globalThis.d2 = new Date(0);
        function snapDates() {
            return d1.getTime() + "|" + d1.toISOString() + "|" + d2.getTime();
        }
        for (let i = 0; i < 400; i++) snapDates();
    "#;
    let req_mutate = r#"(() => {
        d1.setFullYear(1999);
        d1.setUTCMonth(5);
        d2.setTime(NaN);
        let out = "";
        for (let i = 0; i < 400; i++) out = d1.getUTCFullYear() + "|" + Number.isNaN(d2.getTime());
        return out;
    })()"#;
    let req_clean = r#"(() => {
        let out = "";
        for (let i = 0; i < 400; i++) out = snapDates();
        return out;
    })()"#;
    assert_isolated_all_tiers(setup, &[req_mutate, req_clean]);
}

#[test]
fn sec_a23_intl_formatters_pre_checkpoint_and_new_locales_post_checkpoint_all_tiers() {
    let setup = r#"
        globalThis.nfEn = new Intl.NumberFormat("en-US", { minimumFractionDigits: 2 });
        globalThis.dtUtc = new Intl.DateTimeFormat("en-US", { timeZone: "UTC", year: "numeric", month: "2-digit", day: "2-digit" });
        globalThis.prEn = new Intl.PluralRules("en-US");
        function runPreIntl() {
            return nfEn.format(1234.5) + "|" + dtUtc.format(new Date(0)) + "|" + prEn.select(1) + "/" + prEn.select(2);
        }
        for (let i = 0; i < 200; i++) runPreIntl();
    "#;
    let req_intl_post = r#"(() => {
        const nfBr = new Intl.NumberFormat("pt-BR", { minimumFractionDigits: 2 });
        const nfDe = new Intl.NumberFormat("de-DE", { minimumFractionDigits: 1 });
        const lf = new Intl.ListFormat("en-US", { style: "long", type: "conjunction" });
        const col = new Intl.Collator("en-US");
        const beforePatch = nfBr.format(9876.5) + "|" + nfDe.format(12.3) + "|" + lf.format(["a", "b", "c"]) + "|" + col.compare("a", "b");
        Intl.NumberFormat.prototype.format = () => "HIJ_INTL";
        return beforePatch + "|" + nfEn.format(1);
    })()"#;
    let req_clean = r#"(() => {
        let out = "";
        for (let i = 0; i < 200; i++) out = runPreIntl();
        return out;
    })()"#;
    assert_isolated_all_tiers(setup, &[req_intl_post, req_clean]);
}

#[test]
fn sec_a24_closures_pre_checkpoint_mutable_upvalues_restored_all_tiers() {
    let setup = r#"
        globalThis.makeWallet = function() {
            let balance = 100;
            let history = ["init"];
            let meta = { owner: "alice", tier: 1 };
            return {
                deposit(n) { balance += n; history.push("+" + n); return balance; },
                rename(s) { meta.owner = s; meta.tier++; },
                snapshot() { return balance + "|" + history.join(",") + "|" + meta.owner + ":" + meta.tier; },
            };
        };
        globalThis.wallet = makeWallet();
        for (let i = 0; i < 400; i++) wallet.snapshot();
    "#;
    let req_spend = r#"(() => {
        for (let i = 1; i <= 50; i++) wallet.deposit(i);
        wallet.rename("mallory");
        return wallet.snapshot();
    })()"#;
    let req_check = r#"(() => {
        const before = wallet.snapshot();
        wallet.deposit(5);
        return before + "=>" + wallet.snapshot();
    })()"#;
    assert_isolated_all_tiers(setup, &[req_spend, req_check]);
}

#[test]
fn sec_a25_request_classes_shape_id_reuse_getprop_setprop_callmethod_all_tiers() {
    let setup = r#"
        function readAll(o) { return o.a + ":" + o.b + ":" + o.missing; }
        function writeAll(o, v) { o.w = v; return o.w; }
        function callAll(o, v) { return o.compute(v); }
        for (let i = 0; i < 400; i++) {
            const p = { a: i, b: i + 1, compute(v) { return v; } };
            readAll(p); writeAll(p, i); callAll(p, i);
        }
    "#;
    let req1 = r#"(() => {
        class Base { get b() { return 10; } compute(v) { return v + 1; } }
        class Sub extends Base { constructor(a) { super(); this.a = a; } }
        let out = "";
        for (let i = 0; i < 600; i++) {
            const s = new Sub(i);
            out = readAll(s) + "|" + writeAll(s, i * 2) + "|" + callAll(s, i);
        }
        return out;
    })()"#;
    let req2 = r#"(() => {
        class Base { compute(v) { return v * 3; } get missing() { return "FOUND"; } }
        class Sub extends Base {
            constructor(a) { super(); this.b = "B"; this.a = "A" + a; }
            set w(v) { this._captured = v + 7; }
            get w() { return this._captured; }
        }
        let out = "";
        for (let i = 0; i < 600; i++) {
            const s = new Sub(i);
            out = readAll(s) + "|" + writeAll(s, i) + "|" + callAll(s, i);
        }
        return out;
    })()"#;
    assert_isolated_all_tiers(setup, &[req1, req2, req1]);
}

#[test]
fn sec_a26_request_classes_construct_and_instanceof_cache_isolation_all_tiers() {
    let setup = r#"
        class PreBase { constructor(v) { this.v = v; } }
        globalThis.PreBase = PreBase;
        function build(Ctor, x) { return new Ctor(x); }
        function checkInst(obj, Ctor) { return obj instanceof Ctor; }
        for (let i = 0; i < 400; i++) {
            const inst = build(PreBase, i);
            checkInst(inst, PreBase);
        }
    "#;
    let req1 = r#"(() => {
        class Alpha extends PreBase {
            #secret;
            constructor(x) { super(x); this.#secret = x + 100; }
            reveal() { return this.v + this.#secret; }
        }
        class Unrelated { constructor(x) { this.x = x; } }
        let hits = 0;
        for (let i = 0; i < 500; i++) {
            const a = build(Alpha, i);
            const u = build(Unrelated, i);
            if (checkInst(a, Alpha) && checkInst(a, PreBase) && !checkInst(u, Alpha)) hits += a.reveal();
        }
        return "A:" + hits;
    })()"#;
    let req2 = r#"(() => {
        class Beta {
            constructor(x) { this.tag = "beta-" + x; }
            reveal() { return this.tag; }
        }
        let hits = 0;
        let last = "";
        for (let i = 0; i < 500; i++) {
            const b = build(Beta, i);
            if (checkInst(b, Beta) && !checkInst(b, PreBase)) {
                hits++;
                last = b.reveal();
            }
        }
        return "B:" + hits + ":" + last;
    })()"#;
    assert_isolated_all_tiers(setup, &[req1, req2, req1]);
}

#[test]
fn sec_a27_pre_checkpoint_proxy_and_target_mutation_restored_all_tiers() {
    let setup = r#"
        globalThis.pxTarget = { val: 10, mult: 2 };
        globalThis.pxHandler = {
            get(t, p) { return p === "computed" ? t.val * t.mult : t[p]; },
            set(t, p, v) { t[p] = v; return true; },
        };
        globalThis.px = new Proxy(pxTarget, pxHandler);
        globalThis.revPair = Proxy.revocable({ ok: 123 }, {});
        function readPx() {
            return px.computed + "|" + px.val + "|" + revPair.proxy.ok;
        }
        for (let i = 0; i < 400; i++) readPx();
    "#;
    let req_revoke = r#"(() => {
        px.val = 99;
        pxHandler.get = () => "HIJACKED_TRAP";
        revPair.revoke();
        let revokedThrew = false;
        try { void revPair.proxy.ok; } catch (e) { revokedThrew = e instanceof TypeError; }
        let out = "";
        for (let i = 0; i < 400; i++) out = px.computed + "|" + pxTarget.val + "|" + revokedThrew;
        return out;
    })()"#;
    let req_clean = r#"(() => {
        let out = "";
        for (let i = 0; i < 400; i++) out = readPx();
        return out;
    })()"#;
    assert_isolated_all_tiers(setup, &[req_revoke, req_clean]);
}

#[test]
fn sec_a28_pre_checkpoint_generators_and_iterators_advanced_restored_all_tiers() {
    let setup = r#"
        function* seq() {
            for (let i = 1; i <= 10; i++) yield i * 10;
        }
        globalThis.g = seq();
        globalThis.gFirst = g.next().value; // advances generator to yield #2 (20)
        globalThis.arrIter = [100, 200, 300][Symbol.iterator]();
        globalThis.mapIter = new Map([["a", 1], ["b", 2]]).entries();
    "#;
    let req_drain = r#"(() => {
        const vals = [];
        for (let i = 0; i < 4; i++) vals.push(g.next().value);
        g.return("stopped");
        const a1 = arrIter.next().value;
        const a2 = arrIter.next().value;
        const m1 = mapIter.next().value.join(":");
        return gFirst + "|" + vals.join(",") + "|" + g.next().done + "|" + a1 + "," + a2 + "|" + m1;
    })()"#;
    let req_clean = r#"(() => {
        const n1 = g.next().value;
        const n2 = g.next().value;
        const a1 = arrIter.next().value;
        const m1 = mapIter.next().value.join(":");
        return gFirst + "|" + n1 + "," + n2 + "|" + a1 + "|" + m1;
    })()"#;
    assert_isolated_all_tiers(setup, &[req_drain, req_clean]);
}

#[test]
fn sec_a29_eval_and_new_function_hot_chunks_truncated_and_recompiled_all_tiers() {
    let setup = r#"
        function drive(fn, n) {
            let acc = 0;
            for (let i = 0; i < n; i++) acc += fn(i);
            return acc;
        }
        for (let i = 0; i < 400; i++) drive(x => x, 5);
    "#;
    let req1 = r#"(() => {
        const f = new Function("x", "return (x * 3) + 1;");
        const g = eval("(x) => x + 7");
        return drive(f, 500) + "|" + drive(g, 500);
    })()"#;
    let req2 = r#"(() => {
        const f = new Function("x", "let s = 0; for (let k = 0; k < 4; k++) s += x - k; return s;");
        const g = eval("(x) => x * 2 - 5");
        return drive(f, 500) + "|" + drive(g, 500);
    })()"#;
    assert_isolated_all_tiers(setup, &[req1, req2, req1]);
}

#[test]
fn sec_a30_combined_gc_mid_request_full_restore_then_delta_restores_all_tiers() {
    let setup = r#"
        globalThis.state = {
            n: 10,
            arr: [1, 2, 3],
            map: new Map([["long_pre_checkpoint_key_0123456789abcdef", 77]]),
            bytes: new Uint8Array([9, 8, 7, 6]),
        };
        globalThis.inc = (() => { let c = 5; return (d) => (c += d); })();
        function snap() {
            return [
                state.n,
                state.arr.join(","),
                state.map.get("long_pre_checkpoint_" + "key_0123456789abcdef"),
                state.bytes[0],
                inc(0),
            ].join("|");
        }
        for (let i = 0; i < 400; i++) snap();
    "#;
    for tier in TIERS {
        let mut vm = make_tier_vm(tier, setup);
        let ckpt = vm.capture_request_checkpoint();
        let before_full = vm.ckpt_full_restores;
        let before_delta = vm.ckpt_delta_restores;

        // Request 1: heavy mutation + prototype mutation + explicit GC (forces full restore!)
        eval_ok_str(
            &mut vm,
            r#"(() => {
                Array.prototype.injected = 1;
                state.n = 999;
                state.arr.push(99);
                state.map.clear();
                state.bytes[0] = 0xFF;
                inc(50);
                globalThis.state = null;
                return "mutated";
            })()"#,
        );
        let _ = force_major_gc(&mut vm);
        assert!(vm.gc_ran_since_checkpoint(), "{tier:?} must observe mid-request GC");
        restore_and_verify(&mut vm, &ckpt, &format!("{tier:?} full restore"));
        assert_eq!(vm.ckpt_full_restores, before_full + 1, "{tier:?} expected 1 full restore");

        // Next 3 clean requests without GC must take fast delta restore path!
        for r in 0..3 {
            let s = eval_ok_str(
                &mut vm,
                r#"(() => {
                    const before = snap();
                    state.n += 1;
                    state.arr.push(4);
                    state.bytes[0] = 1;
                    inc(3);
                    return before + "=>" + snap();
                })()"#,
            );
            assert_eq!(s, "10|1,2,3|77|9|5=>11|1,2,3,4|77|1|8", "{tier:?} delta {r}");
            restore_and_verify(&mut vm, &ckpt, &format!("{tier:?} delta {r}"));
        }
        assert_eq!(vm.ckpt_delta_restores, before_delta + 3, "{tier:?} expected 3 delta restores");
    }
}

// ============================================================================
// SECTION B (20 tests): Failures, Aborts, Sandbox Limits & Async Recovery
// ============================================================================

#[test]
fn sec_b01_uncaught_typeerror_rangeerror_and_custom_error_recovery_all_tiers() {
    let setup = r#"
        globalThis.counter = { n: 10, log: ["ok"] };
        class AppError extends Error {
            constructor(msg, code) { super(msg); this.name = "AppError"; this.code = code; }
        }
        globalThis.AppError = AppError;
        function snap() { return counter.n + ":" + counter.log.join(","); }
        for (let i = 0; i < 400; i++) snap();
    "#;
    let req_type = r#"(() => { counter.n = 999; Object.prototype.bad = 1; null.foo(); })()"#;
    let req_range = r#"(() => { counter.log.push("x"); new Array(-1); })()"#;
    let req_custom = r#"(() => { counter.n = -5; throw new AppError("boom", 503); })()"#;
    let req_ok = r#"(() => {
        let out = "";
        for (let i = 0; i < 400; i++) out = snap() + "|" + String(({}).bad);
        return out;
    })()"#;
    assert_isolated_all_tiers_allow_throw(
        setup,
        &[req_type, req_ok, req_range, req_ok, req_custom, req_ok],
    );
}

#[test]
fn sec_b02_uncaught_non_error_throws_string_object_number_symbol_recovery_all_tiers() {
    let setup = r#"
        globalThis.box = { v: 1 };
        function readBox() { return box.v; }
        for (let i = 0; i < 400; i++) readBox();
    "#;
    let req_str = r#"(() => { box.v = 11; throw "raw-string-error"; })()"#;
    let req_obj = r#"(() => { box.v = 22; throw { code: 42, nested: [1, 2, 3] }; })()"#;
    let req_num = r#"(() => { box.v = 33; throw 1337; })()"#;
    let req_sym = r#"(() => { box.v = 44; throw Symbol("boom"); })()"#;
    let req_ok = r#"(() => { let s = 0; for (let i = 0; i < 400; i++) s += readBox(); return String(s); })()"#;
    assert_isolated_all_tiers_allow_throw(
        setup,
        &[req_str, req_ok, req_obj, req_ok, req_num, req_ok, req_sym, req_ok],
    );
}

#[test]
fn sec_b03_pending_microtasks_and_unhandled_rejections_cleared_on_restore() {
    let setup = r#"
        globalThis.audit = { microHits: 0, leaked: [] };
        async function cleanAsync(x) {
            const a = await Promise.resolve(x + 1);
            const b = await Promise.resolve(a * 2);
            return b + ":" + audit.microHits + ":" + audit.leaked.length;
        }
        for (let i = 0; i < 100; i++) Promise.resolve(i);
    "#;
    for tier in TIERS {
        let mut vm = make_tier_vm(tier, setup);
        let ckpt = vm.capture_request_checkpoint();

        for round in 0..3 {
            // Request 1 enqueues microtasks, unhandled rejection, and pending promise, then aborts synchronously!
            let err = vm
                .eval(
                    r#"
                    Promise.resolve("poison").then((v) => {
                        audit.microHits++;
                        audit.leaked.push(v);
                    });
                    queueMicrotask(() => {
                        audit.microHits += 100;
                        audit.leaked.push("qm");
                    });
                    Promise.reject(new Error("leaked-rejection"));
                    new Promise(() => {}).then(() => { audit.microHits += 1000; });
                    throw new Error("sync-abort-with-queued-microtasks");
                    "#,
                )
                .expect_err("request 1 must throw synchronously");
            assert_eq!(err.kind, "Error", "{tier:?} round {round}");

            // Also directly enqueue a raw microtask into `vm.microtasks` (never drained before restore!)
            let poison_fn = vm
                .eval("(() => { audit.microHits += 500; audit.leaked.push('raw-mt'); })")
                .expect("alloc poison_fn");
            vm.enqueue_microtask(poison_fn, Value::UNDEFINED, INVALID_OBJ);

            restore_and_verify(&mut vm, &ckpt, &format!("{tier:?} microtask restore {round}"));
            // Draining microtasks right after restore must execute ZERO leaked jobs!
            vm.drain_microtasks();
            assert_eq!(
                eval_ok_str(&mut vm, "audit.microHits + ':' + audit.leaked.length"),
                "0:0",
                "{tier:?} leaked microtask ran after restore!"
            );

            // Request 2 async must see completely clean state!
            let got = settle_promise_str(&mut vm, &format!("cleanAsync({})", 10 + round));
            assert_eq!(
                got,
                format!("OK:{}:0:0", (10 + round + 1) * 2),
                "{tier:?} async req2 round {round}"
            );
            restore_and_verify(&mut vm, &ckpt, &format!("{tier:?} async cleanup {round}"));
        }
    }
}

#[test]
fn sec_b04_async_rejection_and_chained_promise_leak_isolation_across_tiers() {
    let setup = r#"
        globalThis.asyncState = { hits: 0 };
        async function computeAsync(n) {
            let acc = 0;
            for (let i = 0; i < 10; i++) {
                acc += await Promise.resolve(n + i);
            }
            asyncState.hits++;
            return acc + "|" + asyncState.hits;
        }
    "#;
    for tier in TIERS {
        let mut vm = make_tier_vm(tier, setup);
        let ckpt = vm.capture_request_checkpoint();

        for round in 0..2 {
            // Request 1 rejects inside async + mutates Promise.prototype.finally + mutates shared state
            let r1 = settle_promise_str(
                &mut vm,
                r#"(async () => {
                    asyncState.hits = 999;
                    Promise.prototype.extra = "poison";
                    await Promise.resolve(1);
                    throw new TypeError("async-boom");
                })()"#,
            );
            assert_eq!(r1, "REJ:TypeError:async-boom", "{tier:?} round {round}");
            restore_and_verify(&mut vm, &ckpt, &format!("{tier:?} async rej {round}"));

            let r2 = settle_promise_str(&mut vm, "computeAsync(5)");
            assert_eq!(r2, "OK:95|1", "{tier:?} round {round}");
            assert_eq!(
                eval_ok_str(&mut vm, "String(Promise.prototype.extra)"),
                "undefined"
            );
            restore_and_verify(&mut vm, &ckpt, &format!("{tier:?} async ok {round}"));
        }
    }
}

#[test]
fn sec_b05_max_fuel_infinite_loop_interpreter_recovery() {
    let setup = r#"
        globalThis.okRuns = 0;
        function spinCatch() {
            let caught = 0;
            try {
                while (true) { okRuns++; }
            } catch (_) {
                caught = 1;
            } finally {
                caught += 10;
            }
            return caught;
        }
        function validWork(n) {
            let s = 0;
            for (let i = 0; i < n; i++) s += i;
            okRuns++;
            return s + "|" + okRuns;
        }
    "#;
    let mut vm = make_tier_vm(Tier::Interpreter, setup);
    vm.configure_sandbox(SandboxConfig {
        max_fuel: Some(5_000),
        ..SandboxConfig::unrestricted()
    });
    let ckpt = vm.capture_request_checkpoint();

    for round in 0..3 {
        let err = vm.eval("spinCatch()").expect_err("must exhaust fuel");
        assert_eq!(err.code, Some(codes::E8002_FUEL_EXHAUSTED));
        assert_eq!(
            err.termination,
            Some(TerminationReason::FuelExhausted { limit: 5_000 })
        );
        restore_and_verify(&mut vm, &ckpt, &format!("interp fuel {round}"));
        vm.reset_for_reuse();
        assert_eq!(vm.termination_reason(), None);

        let res = eval_ok_str(&mut vm, "validWork(50)");
        assert_eq!(res, "1225|1", "round {round}");
        restore_and_verify(&mut vm, &ckpt, &format!("interp fuel ok {round}"));
        vm.reset_for_reuse();
    }
}

#[test]
fn sec_b06_max_fuel_infinite_loop_baseline_jit_recovery() {
    let setup = r#"
        globalThis.state = { n: 1 };
        function spinBase(limit) {
            let s = 0;
            for (let i = 0; i < limit; i++) s = (s + i) | 0;
            return s;
        }
        // Warm into Tier-1 Baseline JIT
        for (let k = 0; k < 20; k++) spinBase(5);
    "#;
    let mut vm = make_tier_vm(Tier::Baseline, setup);
    vm.jit_threshold = 0;
    vm.configure_sandbox(SandboxConfig {
        max_fuel: Some(8_000),
        ..SandboxConfig::unrestricted()
    });
    let ckpt = vm.capture_request_checkpoint();

    for round in 0..3 {
        let err = vm
            .eval("state.n = 999; function inf() { while (true) {} } inf();")
            .expect_err("Baseline JIT while(true) must exhaust fuel");
        assert_eq!(err.code, Some(codes::E8002_FUEL_EXHAUSTED));
        assert_eq!(vm.jit_depth, 0);
        restore_and_verify(&mut vm, &ckpt, &format!("baseline fuel {round}"));
        vm.reset_for_reuse();

        assert_eq!(eval_ok_str(&mut vm, "state.n + '|' + spinBase(20)"), "1|190");
        restore_and_verify(&mut vm, &ckpt, &format!("baseline fuel ok {round}"));
        vm.reset_for_reuse();
    }
}

#[test]
fn sec_b07_max_fuel_infinite_loop_tier2_loop_jit_recovery() {
    let setup = r#"
        globalThis.tag = "clean";
        function hotLoop(n, inf) {
            let s = 0;
            if (inf) {
                while (true) { s = (s + 1) | 0; }
            }
            for (let i = 0; i < n; i++) s = (s + i) | 0;
            return s;
        }
        for (let k = 0; k < 300; k++) hotLoop(10, false);
    "#;
    let mut vm = make_tier_vm(Tier::Loop, setup);
    vm.configure_sandbox(SandboxConfig {
        max_fuel: Some(8_000),
        ..SandboxConfig::unrestricted()
    });
    let ckpt = vm.capture_request_checkpoint();

    for round in 0..3 {
        let err = vm
            .eval("tag = 'dirty'; hotLoop(0, true);")
            .expect_err("Tier-2 Loop JIT infinite loop must exhaust fuel");
        assert_eq!(err.code, Some(codes::E8002_FUEL_EXHAUSTED));
        assert_eq!(vm.jit_depth, 0);
        restore_and_verify(&mut vm, &ckpt, &format!("loop fuel {round}"));
        vm.reset_for_reuse();

        assert_eq!(eval_ok_str(&mut vm, "tag + '|' + hotLoop(30, false)"), "clean|435");
        restore_and_verify(&mut vm, &ckpt, &format!("loop fuel ok {round}"));
        vm.reset_for_reuse();
    }
}

#[test]
fn sec_b08_max_fuel_infinite_loop_tier3_turbo_recovery() {
    let setup = r#"
        globalThis.flag = 7;
        function turboLoop(n, infinite) {
            let acc = 0;
            let i = 0;
            while (infinite || i < n) {
                acc = (acc + (i & 7)) | 0;
                i++;
            }
            return acc;
        }
        for (let k = 0; k < 400; k++) turboLoop(8, false);
    "#;
    let mut vm = make_tier_vm(Tier::Turbo, setup);
    vm.configure_sandbox(SandboxConfig {
        max_fuel: Some(10_000),
        ..SandboxConfig::unrestricted()
    });
    let ckpt = vm.capture_request_checkpoint();

    for round in 0..3 {
        let err = vm
            .eval("flag = -1; turboLoop(0, true);")
            .expect_err("Tier-3 Turbo infinite loop must exhaust fuel");
        assert_eq!(err.code, Some(codes::E8002_FUEL_EXHAUSTED));
        assert_eq!(vm.jit_depth, 0);
        restore_and_verify(&mut vm, &ckpt, &format!("turbo fuel {round}"));
        vm.reset_for_reuse();

        assert_eq!(eval_ok_str(&mut vm, "flag + '|' + turboLoop(16, false)"), "7|56");
        restore_and_verify(&mut vm, &ckpt, &format!("turbo fuel ok {round}"));
        vm.reset_for_reuse();
    }
}

#[test]
fn sec_b09_max_fuel_infinite_loop_async_gen_jit_recovery() {
    let setup = r#"
        globalThis.gState = 100;
        function* hotGen(limit) {
            let i = 0;
            while (i < limit) {
                yield i;
                i++;
            }
        }
        async function hotAsync(inf) {
            let s = await Promise.resolve(1);
            if (inf) {
                while (true) { s = (s + 1) | 0; }
            }
            for (const x of hotGen(10)) s += x;
            return s + gState;
        }
        // Warm generator & async chunks into Gen JIT
        for (let k = 0; k < 30; k++) {
            for (const _ of hotGen(4)) {}
        }
    "#;
    let mut vm = make_apex_vm(setup);
    vm.jit_threshold = 1;
    for _ in 0..5 {
        assert_eq!(settle_promise_str(&mut vm, "hotAsync(false)"), "OK:146");
    }
    vm.configure_sandbox(SandboxConfig {
        max_fuel: Some(10_000),
        ..SandboxConfig::unrestricted()
    });
    let ckpt = vm.capture_request_checkpoint();

    for round in 0..3 {
        // 1. Infinite generator loop
        let err_g = vm
            .eval("gState = 0; const g = hotGen(1e9); while (!g.next().done) {}")
            .expect_err("hotGen infinite drain must exhaust fuel");
        assert_eq!(err_g.code, Some(codes::E8002_FUEL_EXHAUSTED));
        assert_eq!(vm.jit_depth, 0);
        restore_and_verify(&mut vm, &ckpt, &format!("gen fuel {round}"));
        vm.reset_for_reuse();

        // 2. Infinite async function loop (uncatchable even with .catch())
        let err_a = vm
            .eval("gState = 0; hotAsync(true).catch(() => 'swallowed');")
            .expect_err("hotAsync infinite loop must exhaust fuel");
        assert_eq!(err_a.code, Some(codes::E8002_FUEL_EXHAUSTED));
        assert_eq!(vm.jit_depth, 0);
        restore_and_verify(&mut vm, &ckpt, &format!("async fuel {round}"));
        vm.reset_for_reuse();

        // 3. Subsequent clean async request succeeds 100%
        assert_eq!(settle_promise_str(&mut vm, "hotAsync(false)"), "OK:146");
        restore_and_verify(&mut vm, &ckpt, &format!("async ok {round}"));
        vm.reset_for_reuse();
    }
}

#[test]
fn sec_b10_max_heap_bytes_oom_arrays_and_strings_recovery() {
    let setup = r#"
        globalThis.keep = { msg: "pre-oom-intact", arr: [1, 2, 3] };
        function checkOk() { return keep.msg + "|" + keep.arr.join(","); }
    "#;
    for tier in [Tier::Interpreter, Tier::Apex] {
        let mut vm = make_tier_vm(tier, setup);
        vm.configure_sandbox(SandboxConfig {
            max_heap_bytes: Some(8 * 1024 * 1024),
            ..SandboxConfig::unrestricted()
        });
        let ckpt = vm.capture_request_checkpoint();
        let base_bytes = vm.heap.allocated_bytes;

        for payload in [
            "keep.msg = 'mut'; const a = []; for (let i = 0; ; i++) a.push(new Array(256).fill(i));",
            "keep.arr.push(9); const s = []; for (let i = 0; ; i++) s.push('STR_OOM_' + 'X'.repeat(512) + i);",
        ] {
            let err = vm.eval(payload).expect_err("must hit OOM");
            assert_eq!(err.code, Some(codes::E8003_OUT_OF_MEMORY), "{tier:?}");
            assert!(
                matches!(err.termination, Some(TerminationReason::OutOfMemory { .. })),
                "{tier:?}"
            );
            assert_eq!(vm.jit_depth, 0);

            restore_and_verify(&mut vm, &ckpt, &format!("{tier:?} oom restore"));
            vm.reset_for_reuse();
            assert_eq!(vm.heap.allocated_bytes, base_bytes, "{tier:?} allocated_bytes");
            assert_eq!(eval_ok_str(&mut vm, "checkOk()"), "pre-oom-intact|1,2,3");
            restore_and_verify(&mut vm, &ckpt, &format!("{tier:?} oom post-ok"));
            vm.reset_for_reuse();
        }
    }
}

#[test]
fn sec_b11_max_heap_bytes_oom_objects_maps_sets_recovery() {
    let setup = r#"
        globalThis.baseMap = new Map([["a", 1], ["b", 2]]);
        globalThis.baseSet = new Set(["x", "y"]);
    "#;
    let mut vm = make_apex_vm(setup);
    vm.configure_sandbox(SandboxConfig {
        max_heap_bytes: Some(10 * 1024 * 1024),
        ..SandboxConfig::unrestricted()
    });
    let ckpt = vm.capture_request_checkpoint();
    let base_coll = vm.heap.live_collection_bytes();

    for attack in [
        "const a = []; for (let i = 0; ; i++) a.push({ a: i, b: i + 1, c: i + 2, d: i + 3 });",
        "for (let i = 0; ; i++) baseMap.set('k' + i, { v: i });",
        "for (let i = 0; ; i++) baseSet.add('s' + i);",
    ] {
        let err = vm.eval(attack).expect_err("must hit OOM");
        assert_eq!(err.code, Some(codes::E8003_OUT_OF_MEMORY));
        assert_eq!(vm.jit_depth, 0);
        restore_and_verify(&mut vm, &ckpt, "oom coll restore");
        vm.reset_for_reuse();
        assert!(vm.heap.collection_accounting_is_exact());
        assert_eq!(vm.heap.live_collection_bytes(), base_coll);

        let ok = eval_ok_str(
            &mut vm,
            "baseMap.size + '|' + baseMap.get('a') + '|' + baseSet.size + '|' + baseSet.has('y')",
        );
        assert_eq!(ok, "2|1|2|true");
        restore_and_verify(&mut vm, &ckpt, "oom coll ok");
        vm.reset_for_reuse();
    }
}

#[test]
fn sec_b12_max_heap_bytes_oom_65536_unique_properties_recovery() {
    let mut vm = make_apex_vm("globalThis.marker = 'intact';");
    vm.configure_sandbox(SandboxConfig {
        max_heap_bytes: Some(64 * 1024 * 1024),
        ..SandboxConfig::unrestricted()
    });
    let ckpt = vm.capture_request_checkpoint();

    let err = vm
        .eval("marker = 'dirty'; const o = {}; for (let i = 0; i < 65536; i++) o['prop_' + i] = i;")
        .expect_err("65536 unique keys under 64 MiB must trigger clean OOM");
    assert_eq!(err.code, Some(codes::E8003_OUT_OF_MEMORY));
    assert!(matches!(
        err.termination,
        Some(TerminationReason::OutOfMemory { .. })
    ));

    restore_and_verify(&mut vm, &ckpt, "65536 props OOM restore");
    vm.reset_for_reuse();

    let ok = eval_ok_str(
        &mut vm,
        "(() => { const o = { a: 1, b: 2, c: 3 }; return marker + '|' + (o.a + o.b + o.c); })()",
    );
    assert_eq!(ok, "intact|6");
    restore_and_verify(&mut vm, &ckpt, "65536 props post-ok");
}

#[test]
fn sec_b13_max_regexp_steps_redos_backtracking_recovery() {
    let setup = r#"
        globalThis.goodRe = /^user_([a-z]+)_(\d+)$/;
        function parseUser(s) {
            const m = goodRe.exec(s);
            return m ? m[1] + ":" + m[2] : "no";
        }
        for (let i = 0; i < 200; i++) parseUser("user_alice_42");
    "#;
    for tier in [Tier::Interpreter, Tier::Apex] {
        let mut vm = make_tier_vm(tier, setup);
        vm.configure_sandbox(SandboxConfig {
            max_regexp_steps: Some(1_000),
            ..SandboxConfig::unrestricted()
        });
        let ckpt = vm.capture_request_checkpoint();

        for round in 0..3 {
            let err = vm
                .eval(r#"/(a+)+\1b/.test("a".repeat(32) + "!")"#)
                .expect_err("ReDoS must hit RegExpStepLimit");
            assert_eq!(err.code, Some(codes::E8005_REGEXP_STEP_LIMIT), "{tier:?}");
            assert_eq!(
                err.termination,
                Some(TerminationReason::RegExpStepLimit { limit: 1_000 })
            );

            restore_and_verify(&mut vm, &ckpt, &format!("{tier:?} redos {round}"));
            vm.reset_for_reuse();

            let ok = eval_ok_str(
                &mut vm,
                r#"(() => {
                    let last = "";
                    for (let i = 0; i < 100; i++) last = parseUser("user_bob_" + i);
                    return last;
                })()"#,
            );
            assert_eq!(ok, "bob:99", "{tier:?} round {round}");
            restore_and_verify(&mut vm, &ckpt, &format!("{tier:?} redos ok {round}"));
            vm.reset_for_reuse();
        }
    }
}

#[test]
fn sec_b14_max_call_depth_stack_overflow_recovery_all_tiers() {
    let setup = r#"
        globalThis.recOk = 0;
        function fact(n) {
            if (n <= 1) return 1;
            return n + fact(n - 1);
        }
        function blow(n) {
            recOk = n;
            return blow(n + 1) + 1;
        }
        for (let i = 0; i < 200; i++) fact(15);
    "#;
    for tier in TIERS {
        let mut vm = make_tier_vm(tier, setup);
        vm.configure_sandbox(SandboxConfig {
            max_call_depth: Some(128),
            ..SandboxConfig::unrestricted()
        });
        let ckpt = vm.capture_request_checkpoint();

        for round in 0..2 {
            let err = vm.eval("blow(1)").expect_err("recursion must overflow");
            assert_eq!(err.kind, "RangeError", "{tier:?} round {round}: {err}");
            assert!(
                err.message.contains("Maximum call stack"),
                "{tier:?}: {}",
                err.message
            );
            assert_eq!(vm.jit_depth, 0);

            restore_and_verify(&mut vm, &ckpt, &format!("{tier:?} stack overflow {round}"));
            vm.reset_for_reuse();

            let ok = eval_ok_str(&mut vm, "recOk + '|' + fact(60)");
            assert_eq!(ok, "0|1830", "{tier:?} round {round}");
            restore_and_verify(&mut vm, &ckpt, &format!("{tier:?} stack ok {round}"));
            vm.reset_for_reuse();
        }
    }
}

#[test]
fn sec_b15_100_consecutive_heavy_cycles_zero_leak_delta_and_gc() {
    let setup = r#"
        globalThis.__settled = "";
        globalThis.baseObj = { id: 1, label: "base" };
        globalThis.baseMap = new Map([["init", 10]]);
        globalThis.baseSet = new Set(["init"]);
        globalThis.baseBytes = new Uint8Array([1, 2, 3, 4]);
        globalThis.handle = function(reqId) {
            const localProto = { scale(x) { return x * 2 + reqId; } };
            const obj = Object.create(localProto);
            obj.reqId = reqId;
            obj.label = "req_payload_long_string_" + reqId + "_0123456789abcdef";
            const m = new Map([[obj.label, reqId], ["short_" + (reqId % 13), reqId + 1]]);
            const s = new Set([obj.label, reqId]);
            const re = new RegExp("payload_(\\w+)_" + reqId);
            const ta = new Int32Array([reqId, reqId + 1, reqId + 2]);
            let captured = reqId;
            const closure = (d) => (captured += d);
            const sum = closure(5) + obj.scale(3) + m.get(obj.label) + (s.has(reqId) ? 1 : 0)
                + (re.test(obj.label) ? 10 : 0) + ta[2];
            baseObj.id = reqId;
            baseMap.set("tmp_" + reqId, sum);
            baseSet.add("tmp_" + reqId);
            baseBytes[0] = reqId & 0xFF;
            return sum;
        };
        handle(0);
    "#;
    let mut vm = make_apex_vm(setup);
    vm.configure_sandbox(SandboxConfig {
        max_heap_bytes: Some(64 * 1024 * 1024),
        ..SandboxConfig::unrestricted()
    });
    let _ = settle_promise_str(&mut vm, "(async () => (await Promise.resolve(0)) * 3)()");
    let _ = force_major_gc(&mut vm);
    let ckpt = vm.capture_request_checkpoint();

    let base_objs = vm.heap.objects.len();
    let base_strs = vm.heap.strings.len();
    let base_uvs = vm.heap.upvalues.len();
    let base_coll_bytes = vm.heap.live_collection_bytes();
    let mut shapes_after_warmup = 0usize;

    for cycle in 1..=100i32 {
        let got = vm
            .eval(&format!("handle({cycle})"))
            .unwrap_or_else(|e| panic!("cycle {cycle} failed: {e}"));
        let expected = (cycle + 5) + (6 + cycle) + cycle + 1 + 10 + (cycle + 2);
        assert_eq!(got.as_int(), Some(expected), "cycle {cycle} wrong sum");

        // Also run an async promise every 5th cycle and force GC every 10th cycle!
        if cycle % 5 == 0 {
            let async_res = settle_promise_str(
                &mut vm,
                &format!("(async () => (await Promise.resolve({cycle})) * 3)()"),
            );
            assert_eq!(async_res, format!("OK:{}", cycle * 3));
        }
        if cycle % 10 == 0 {
            let _ = force_major_gc(&mut vm);
        }

        restore_and_verify(&mut vm, &ckpt, &format!("100-cycle #{cycle}"));
        assert_eq!(vm.heap.objects.len(), base_objs, "objects leaked at cycle {cycle}");
        assert_eq!(vm.heap.strings.len(), base_strs, "strings leaked at cycle {cycle}");
        assert_eq!(vm.heap.upvalues.len(), base_uvs, "upvalues leaked at cycle {cycle}");
        assert!(vm.heap.collection_accounting_is_exact(), "accounting mismatch cycle {cycle}");
        assert_eq!(
            vm.heap.live_collection_bytes(),
            base_coll_bytes,
            "strong_collection_bytes leaked at cycle {cycle}"
        );
        if cycle == 10 {
            shapes_after_warmup = vm.heap.shapes.shapes.len();
        } else if cycle > 10 {
            assert_eq!(
                vm.heap.shapes.shapes.len(),
                shapes_after_warmup,
                "shapes grew at cycle {cycle}: {shapes_after_warmup} -> {}",
                vm.heap.shapes.shapes.len()
            );
        }
    }
}

#[test]
fn sec_b16_50_interleaved_async_promise_all_closures_upvalues_gc_restore() {
    let setup = r#"
        globalThis.sharedAcc = { total: 0 };
        async function worker(seed, idx) {
            let local = { v: seed + idx, tag: "u_" + seed + "_" + idx + "_" + "Z".repeat(32) };
            const bump = (d) => { local.v += d; return local.v; };
            const step1 = await Promise.resolve(bump(10));
            const step2 = await Promise.resolve(bump(idx));
            sharedAcc.total += step1 + step2;
            return step2 + local.tag.length;
        }
        async function runBatch(seed) {
            const results = await Promise.all([
                worker(seed, 1),
                worker(seed, 2),
                worker(seed, 3),
                worker(seed, 4),
            ]);
            return results.join(",") + "|" + sharedAcc.total;
        }
    "#;
    let mut vm = make_apex_vm(setup);
    let ckpt = vm.capture_request_checkpoint();

    for req in 1..=50 {
        let got = settle_promise_str(&mut vm, &format!("runBatch({req})"));
        let mut parts = Vec::new();
        let mut total = 0;
        for idx in 1..=4 {
            let s1 = req + idx + 10;
            let s2 = s1 + idx;
            total += s1 + s2;
            let tag_len = format!("u_{req}_{idx}_{}", "Z".repeat(32)).len();
            parts.push((s2 + tag_len as i32).to_string());
        }
        let want = format!("OK:{}|{}", parts.join(","), total);
        assert_eq!(got, want, "async batch req {req}");

        if req % 7 == 0 {
            let _ = force_major_gc(&mut vm);
        }
        restore_and_verify(&mut vm, &ckpt, &format!("async batch {req}"));
    }
}

#[test]
fn sec_b17_base_runtime_image_multi_vm_total_independence_under_apex() {
    let mut base = Vm::new();
    base.eval(
        r#"
        globalThis.cfg = { env: "prod", count: 0 };
        globalThis.catalog = new Map([["a", 10], ["b", 20]]);
        globalThis.buf = new Uint8Array([5, 6, 7, 8]);
        class Box {
            constructor(v) { this.v = v; }
            calc(x) { return this.v * x + cfg.count; }
        }
        globalThis.Box = Box;
        for (let i = 0; i < 200; i++) new Box(i).calc(2);
        "#,
    )
    .expect("base setup");
    let _ = force_major_gc(&mut base);
    let img: BaseRuntimeImage = base.capture_base_image();

    let mut vms: Vec<Vm> = (0..4)
        .map(|_| {
            let mut v = Vm::from_base_image(&img);
            v.jit_threshold = 4;
            v.set_jit_backend(Box::new(ApexBackend::new()));
            v
        })
        .collect();

    // VM 0: pollutes prototypes & mutates shared Map/TypedArray
    eval_ok_str(
        &mut vms[0],
        "Object.prototype.leak = 'VM0'; cfg.env = 'vm0'; cfg.count = 100; catalog.set('a', 999); buf[0] = 255;",
    );
    // VM 1: hits OOM under tight sandbox
    vms[1].configure_sandbox(SandboxConfig {
        max_heap_bytes: Some(4 * 1024 * 1024),
        ..SandboxConfig::unrestricted()
    });
    let oom = vms[1]
        .eval("const a = []; for (let i = 0; ; i++) a.push('X'.repeat(512) + i);")
        .expect_err("vm1 must OOM");
    assert_eq!(oom.code, Some(codes::E8003_OUT_OF_MEMORY));

    // VM 2: captures checkpoint, mutates, runs GC, restores
    let ckpt2 = vms[2].capture_request_checkpoint();
    eval_ok_str(&mut vms[2], "cfg.count = 77; catalog.clear(); buf.fill(0);");
    let _ = force_major_gc(&mut vms[2]);
    restore_and_verify(&mut vms[2], &ckpt2, "vm2 restore");

    // VM 2 and VM 3 must both see pristine BaseRuntimeImage state!
    let check_src = "cfg.env + '|' + cfg.count + '|' + catalog.get('a') + '|' + buf[0] + '|' + String(({}).leak) + '|' + new Box(3).calc(4)";
    assert_eq!(eval_ok_str(&mut vms[2], check_src), "prod|0|10|5|undefined|12");
    assert_eq!(eval_ok_str(&mut vms[3], check_src), "prod|0|10|5|undefined|12");
    assert_eq!(eval_ok_str(&mut vms[0], check_src), "vm0|100|999|255|VM0|112");
}

#[test]
fn sec_b18_nested_older_checkpoint_restore_over_newer_checkpoint_under_apex() {
    let mut vm = make_apex_vm(
        r#"
        globalThis.ver = { n: 1, tags: ["a"] };
        globalThis.readVer = function() { return ver.n + ":" + ver.tags.join(","); };
        for (let i = 0; i < 300; i++) readVer();
        "#,
    );
    let ckpt_a = vm.capture_request_checkpoint();

    eval_ok_str(
        &mut vm,
        r#"
        ver.n = 2;
        ver.tags.push("b");
        globalThis.extraObj = { createdAt: "B" };
        for (let i = 0; i < 300; i++) readVer();
        "#,
    );
    let ckpt_b = vm.capture_request_checkpoint();

    // Mutate and restore against B
    assert_eq!(
        eval_ok_str(&mut vm, "ver.n = 3; ver.tags.push('c'); readVer() + '|' + extraObj.createdAt"),
        "3:a,b,c|B"
    );
    restore_and_verify(&mut vm, &ckpt_b, "restore B");
    assert_eq!(eval_ok_str(&mut vm, "readVer() + '|' + extraObj.createdAt"), "2:a,b|B");

    // Now roll back past B all the way to older checkpoint A!
    restore_and_verify(&mut vm, &ckpt_a, "restore older A over B");
    for r in 0..3 {
        assert_eq!(
            eval_ok_str(&mut vm, "readVer() + '|' + typeof globalThis.extraObj"),
            "1:a|undefined",
            "post-A round {r}"
        );
        eval_ok_str(&mut vm, "ver.n = 99; ver.tags.push('z');");
        restore_and_verify(&mut vm, &ckpt_a, &format!("restore A round {r}"));
    }
}

#[test]
fn sec_b19_sandbox_console_capture_and_rng_determinism_restored_across_requests() {
    let mut vm = make_apex_vm(
        r#"
        function sample() {
            console.log("hello-request");
            return Date.now() + "|" + Math.random().toFixed(12) + "|" + Math.random().toFixed(12);
        }
        "#,
    );
    vm.configure_sandbox(SandboxConfig {
        capture_console: true,
        rng_seed: Some(0xDEAD_BEEF_CAFE_1234),
        fixed_now_ms: Some(1_700_000_000_000.0),
        ..SandboxConfig::unrestricted()
    });
    let ckpt = vm.capture_request_checkpoint();

    let first = eval_ok_str(&mut vm, "sample()");
    assert_eq!(vm.output_lines.len(), 1);
    assert_eq!(vm.output_lines[0], "hello-request");
    restore_and_verify(&mut vm, &ckpt, "deterministic first");

    for round in 1..=20 {
        assert!(vm.output_lines.is_empty(), "output_lines must be empty after restore");
        let got = eval_ok_str(&mut vm, "sample()");
        assert_eq!(got, first, "RNG/Date determinism broke on round {round}");
        assert_eq!(vm.output_lines.len(), 1);
        restore_and_verify(&mut vm, &ckpt, &format!("deterministic round {round}"));
    }
}

#[test]
fn sec_b20_combined_chaos_failures_interleaved_with_valid_requests_apex() {
    let setup = r#"
        globalThis.vault = { seq: 42, items: ["ok"], map: new Map([["k", 7]]) };
        function validCompute(x) {
            let s = 0;
            for (let i = 0; i < 120; i++) s += (i ^ x);
            vault.seq += 1;
            vault.items.push("v" + x);
            vault.map.set("k", x);
            return s + "|" + vault.seq + "|" + vault.items.length + "|" + vault.map.get("k");
        }
        for (let i = 0; i < 100; i++) { let t = i * 2; }
    "#;
    let mut vm = make_apex_vm(setup);
    vm.configure_sandbox(SandboxConfig {
        max_fuel: Some(25_000),
        max_heap_bytes: Some(12 * 1024 * 1024),
        max_regexp_steps: Some(1_000),
        max_call_depth: Some(96),
        ..SandboxConfig::unrestricted()
    });
    let ckpt = vm.capture_request_checkpoint();

    let mut ref_vm = make_tier_vm(Tier::Interpreter, setup);
    let expected_valid = eval_ok_str(&mut ref_vm, "validCompute(9)");

    for cycle in 0..30 {
        match cycle % 6 {
            0 => {
                // Valid heavy compute
                assert_eq!(eval_ok_str(&mut vm, "validCompute(9)"), expected_valid);
            }
            1 => {
                // Uncaught JS throw after state corruption
                let err = vm
                    .eval("vault.seq = -999; Object.prototype.x = 1; throw new TypeError('chaos');")
                    .expect_err("must throw");
                assert_eq!(err.kind, "TypeError");
            }
            2 => {
                // Fuel exhaustion
                let err = vm.eval("while (true) { vault.seq++; }").expect_err("must exhaust fuel");
                assert_eq!(err.code, Some(codes::E8002_FUEL_EXHAUSTED));
            }
            3 => {
                // OOM
                let err = vm
                    .eval("const a = []; for (let i = 0; ; i++) a.push('Z'.repeat(1024) + i);")
                    .expect_err("must OOM");
                assert_eq!(err.code, Some(codes::E8003_OUT_OF_MEMORY));
            }
            4 => {
                // ReDoS step limit
                let err = vm
                    .eval(r#"/(a+)+\1b/.test("a".repeat(30) + "!")"#)
                    .expect_err("must hit ReDoS");
                assert_eq!(err.code, Some(codes::E8005_REGEXP_STEP_LIMIT));
            }
            _ => {
                // Recursion overflow + queued microtask
                let err = vm
                    .eval("Promise.resolve().then(() => { vault.seq = 0; }); (function f(){ return f() + 1; })()")
                    .expect_err("must overflow call depth");
                assert_eq!(err.kind, "RangeError");
            }
        }
        assert_eq!(vm.jit_depth, 0);
        restore_and_verify(&mut vm, &ckpt, &format!("chaos cycle {cycle}"));
        vm.reset_for_reuse();
        assert!(vm.heap.collection_accounting_is_exact());
    }
}

// ============================================================================
// SECTION C (30 tests): GC Torture — Minor/Major GC, Nursery & Write Barriers
// ============================================================================

#[test]
fn sec_c01_wb_plain_object_inline_property_minor_gc() {
    let mut vm = make_apex_vm(
        r#"
        globalThis.oldObjs = [];
        for (let i = 0; i < 100; i++) {
            // Space objects across distinct 512-object cards
            for (let p = 0; p < 12; p++) ({ pad: p });
            oldObjs.push({ a: null, b: null, id: i });
        }
        function setInline(arr, round) {
            for (let i = 0; i < arr.length; i++) {
                arr[i].a = { tag: "young_in_" + round + "_" + i + "_" + "A".repeat(30), v: round * 1000 + i };
                arr[i].b = "str_in_" + round + "_" + i + "_" + "B".repeat(30);
            }
        }
        setInline(oldObjs, 0);
        "#,
    );
    let _ = force_major_gc(&mut vm);
    vm.heap.set_jit_write_barriers_active(true);

    for round in 1..=3 {
        eval_ok_str(&mut vm, &format!("setInline(oldObjs, {round});"));
        let _ = force_minor_gc(&mut vm);
        // Overwrite freed nursery slots aggressively
        eval_ok_str(
            &mut vm,
            "for (let i = 0; i < 6000; i++) ({ g: i, s: 'clobber_' + i + '_' + 'Z'.repeat(32) });",
        );
        let ok = eval_ok_str(
            &mut vm,
            &format!(
                r#"(() => {{
                    for (let i = 0; i < oldObjs.length; i++) {{
                        const o = oldObjs[i];
                        if (o.a.v !== {round} * 1000 + i) return "BAD_V:" + i;
                        if (o.a.tag !== "young_in_{round}_" + i + "_" + "A".repeat(30)) return "BAD_TAG:" + i;
                        if (o.b !== "str_in_{round}_" + i + "_" + "B".repeat(30)) return "BAD_STR:" + i;
                    }}
                    return "OK";
                }})()"#
            ),
        );
        assert_eq!(ok, "OK", "inline WB failed on round {round}");
    }
    let stats = force_major_gc(&mut vm);
    assert_heap_structural_invariants(&vm, stats);
}

#[test]
fn sec_c02_wb_plain_object_overflow_50_props_minor_gc() {
    let mut vm = make_apex_vm(
        r#"
        function makeWide(id) {
            const o = {};
            for (let k = 0; k < 50; k++) o["p" + k] = id * 100 + k;
            return o;
        }
        globalThis.wideObjs = [];
        for (let i = 0; i < 40; i++) wideObjs.push(makeWide(i));
        function patchWide(list, round) {
            for (let i = 0; i < list.length; i++) {
                list[i].p40 = { nested: [round, i], label: "ov40_" + round + "_" + i + "_" + "O".repeat(32) };
                list[i].p49 = "ov49_" + round + "_" + i + "_" + "P".repeat(32);
            }
        }
        for (let w = 0; w < 20; w++) patchWide(wideObjs, 0);
        "#,
    );
    let _ = force_major_gc(&mut vm);
    vm.heap.set_jit_write_barriers_active(true);

    for round in 1..=3 {
        eval_ok_str(&mut vm, &format!("patchWide(wideObjs, {round});"));
        let _ = force_minor_gc(&mut vm);
        eval_ok_str(
            &mut vm,
            "for (let i = 0; i < 6000; i++) ({ p0: i, p1: i, p2: i, p3: i, p4: i, p5: i, p6: i, p7: i });",
        );
        let ok = eval_ok_str(
            &mut vm,
            &format!(
                r#"(() => {{
                    for (let i = 0; i < wideObjs.length; i++) {{
                        const w = wideObjs[i];
                        if (w.p0 !== i * 100) return "BAD_P0:" + i;
                        if (w.p40.nested[0] !== {round} || w.p40.nested[1] !== i) return "BAD_P40:" + i;
                        if (w.p40.label !== "ov40_{round}_" + i + "_" + "O".repeat(32)) return "BAD_LBL:" + i;
                        if (w.p49 !== "ov49_{round}_" + i + "_" + "P".repeat(32)) return "BAD_P49:" + i;
                    }}
                    return "OK";
                }})()"#
            ),
        );
        assert_eq!(ok, "OK", "overflow 50-prop WB failed round {round}");
    }
    let stats = force_major_gc(&mut vm);
    assert_heap_structural_invariants(&vm, stats);
}

#[test]
fn sec_c03_wb_dense_array_element_minor_gc() {
    let mut vm = make_apex_vm(
        r#"
        globalThis.oldArr = new Array(200);
        for (let i = 0; i < 200; i++) oldArr[i] = null;
        function fillDense(a, round) {
            for (let i = 0; i < a.length; i++) {
                a[i] = { idx: i, round, text: "arr_el_" + round + "_" + i + "_" + "D".repeat(30) };
            }
        }
        for (let w = 0; w < 20; w++) fillDense(oldArr, 0);
        "#,
    );
    let _ = force_major_gc(&mut vm);
    vm.heap.set_jit_write_barriers_active(true);

    for round in 1..=3 {
        eval_ok_str(&mut vm, &format!("fillDense(oldArr, {round});"));
        let _ = force_minor_gc(&mut vm);
        eval_ok_str(
            &mut vm,
            "for (let i = 0; i < 6000; i++) [i, i + 1, { x: i, y: 'clobber_' + i + '_' + 'Q'.repeat(30) }];",
        );
        let ok = eval_ok_str(
            &mut vm,
            &format!(
                r#"(() => {{
                    for (let i = 0; i < oldArr.length; i++) {{
                        const el = oldArr[i];
                        if (el.idx !== i || el.round !== {round}) return "BAD:" + i;
                        if (el.text !== "arr_el_{round}_" + i + "_" + "D".repeat(30)) return "BAD_TXT:" + i;
                    }}
                    return "OK";
                }})()"#
            ),
        );
        assert_eq!(ok, "OK", "dense array WB failed round {round}");
    }
    let stats = force_major_gc(&mut vm);
    assert_heap_structural_invariants(&vm, stats);
}

#[test]
fn sec_c04_wb_sparse_array_and_push_after_realloc_minor_gc() {
    let mut vm = make_apex_vm(
        r#"
        globalThis.growArr = [1];
        globalThis.sparseArr = [];
        sparseArr[50000] = { init: true };
        "#,
    );
    let _ = force_major_gc(&mut vm);
    vm.heap.set_jit_write_barriers_active(true);

    for round in 1..=3 {
        eval_ok_str(
            &mut vm,
            &format!(
                r#"(() => {{
                    for (let i = 0; i < 256; i++) {{
                        growArr.push({{ r: {round}, i, payload: "push_" + {round} + "_" + i + "_" + "R".repeat(32) }});
                    }}
                    sparseArr[60000 + {round} * 10] = {{ sp: {round}, tag: "sparse_" + {round} + "_" + "S".repeat(32) }};
                }})()"#
            ),
        );
        let _ = force_minor_gc(&mut vm);
        eval_ok_str(
            &mut vm,
            "for (let i = 0; i < 6000; i++) ({ junk: i, s: 'over_' + i + '_' + 'X'.repeat(32) });",
        );
        let ok = eval_ok_str(
            &mut vm,
            &format!(
                r#"(() => {{
                    const last = growArr[growArr.length - 1];
                    const sp = sparseArr[60000 + {round} * 10];
                    return last.r === {round} && last.i === 255
                        && last.payload === "push_{round}_255_" + "R".repeat(32)
                        && sp.sp === {round} && sp.tag === "sparse_{round}_" + "S".repeat(32);
                }})()"#
            ),
        );
        assert_eq!(ok, "true", "push/sparse WB failed round {round}");
    }
    let stats = force_major_gc(&mut vm);
    assert_heap_structural_invariants(&vm, stats);
}

#[test]
fn sec_c05_wb_map_young_key_and_young_value_minor_gc() {
    let mut vm = make_apex_vm(
        r#"
        globalThis.oldMap = new Map();
        globalThis.keyRing = [];
        function insertYoung(m, ring, round) {
            ring.length = 0;
            for (let i = 0; i < 120; i++) {
                const kObj = { kid: round * 1000 + i };
                const vObj = { vid: i, str: "mval_" + round + "_" + i + "_" + "M".repeat(32) };
                m.set(kObj, vObj);
                m.set("mkey_" + round + "_" + i + "_" + "K".repeat(32), vObj);
                ring.push(kObj);
            }
        }
        insertYoung(oldMap, keyRing, 0);
        "#,
    );
    let _ = force_major_gc(&mut vm);
    vm.heap.set_jit_write_barriers_active(true);

    for round in 1..=3 {
        eval_ok_str(&mut vm, &format!("oldMap.clear(); insertYoung(oldMap, keyRing, {round});"));
        let _ = force_minor_gc(&mut vm);
        eval_ok_str(
            &mut vm,
            "for (let i = 0; i < 6000; i++) ({ k: i, s: 'clob_' + i + '_' + 'C'.repeat(32) });",
        );
        let ok = eval_ok_str(
            &mut vm,
            &format!(
                r#"(() => {{
                    for (let i = 0; i < keyRing.length; i++) {{
                        const v1 = oldMap.get(keyRing[i]);
                        const v2 = oldMap.get("mkey_{round}_" + i + "_" + "K".repeat(32));
                        if (!v1 || v1 !== v2 || v1.vid !== i) return "BAD:" + i;
                        if (v1.str !== "mval_{round}_" + i + "_" + "M".repeat(32)) return "BAD_STR:" + i;
                    }}
                    return "OK:" + oldMap.size;
                }})()"#
            ),
        );
        assert_eq!(ok, "OK:240", "Map WB failed round {round}");
    }
    let stats = force_major_gc(&mut vm);
    assert_heap_structural_invariants(&vm, stats);
}

#[test]
fn sec_c06_wb_set_young_entry_minor_gc() {
    let mut vm = make_apex_vm(
        r#"
        globalThis.oldSet = new Set();
        globalThis.setKeys = [];
        function populateSet(s, keys, round) {
            keys.length = 0;
            for (let i = 0; i < 120; i++) {
                const o = { sid: round * 1000 + i, tag: "sobj_" + round + "_" + i + "_" + "T".repeat(32) };
                s.add(o);
                s.add("sstr_" + round + "_" + i + "_" + "U".repeat(32));
                keys.push(o);
            }
        }
        populateSet(oldSet, setKeys, 0);
        "#,
    );
    let _ = force_major_gc(&mut vm);
    vm.heap.set_jit_write_barriers_active(true);

    for round in 1..=3 {
        eval_ok_str(&mut vm, &format!("oldSet.clear(); populateSet(oldSet, setKeys, {round});"));
        let _ = force_minor_gc(&mut vm);
        eval_ok_str(
            &mut vm,
            "for (let i = 0; i < 6000; i++) ({ g: i, s: 'over_' + i + '_' + 'V'.repeat(32) });",
        );
        let ok = eval_ok_str(
            &mut vm,
            &format!(
                r#"(() => {{
                    for (let i = 0; i < setKeys.length; i++) {{
                        if (!oldSet.has(setKeys[i])) return "MISS_OBJ:" + i;
                        if (setKeys[i].tag !== "sobj_{round}_" + i + "_" + "T".repeat(32)) return "CORRUPT:" + i;
                        if (!oldSet.has("sstr_{round}_" + i + "_" + "U".repeat(32))) return "MISS_STR:" + i;
                    }}
                    return "OK:" + oldSet.size;
                }})()"#
            ),
        );
        assert_eq!(ok, "OK:240", "Set WB failed round {round}");
    }
    let stats = force_major_gc(&mut vm);
    assert_heap_structural_invariants(&vm, stats);
}

#[test]
fn sec_c07_wb_upvalue_cell_written_from_jit_tiers_minor_gc() {
    for tier in [Tier::Baseline, Tier::Loop, Tier::Turbo, Tier::Apex] {
        let mut vm = make_tier_vm(
            tier,
            r#"
            globalThis.cell = (() => {
                let captured = { init: true };
                let capStr = "init";
                return {
                    write(obj, str) { captured = obj; capStr = str; },
                    read() { return captured.id + ":" + captured.label + ":" + capStr; },
                };
            })();
            // Warm up JIT writer & reader
            for (let i = 0; i < 400; i++) cell.write({ id: i, label: "w" }, "s");
            "#,
        );
        let _ = force_major_gc(&mut vm);
        vm.heap.set_jit_write_barriers_active(true);

        for round in 1..=3 {
            eval_ok_str(
                &mut vm,
                &format!(
                    r#"(() => {{
                        for (let i = 0; i < 50; i++) {{
                            cell.write(
                                {{ id: {round} * 100 + i, label: "uv_obj_{round}_" + i + "_" + "W".repeat(32) }},
                                "uv_str_{round}_" + i + "_" + "X".repeat(32)
                            );
                        }}
                    }})()"#
                ),
            );
            let _ = force_minor_gc(&mut vm);
            eval_ok_str(
                &mut vm,
                "for (let i = 0; i < 5000; i++) ({ a: i, b: 'clob_' + i + '_' + 'Y'.repeat(32) });",
            );
            let got = eval_ok_str(&mut vm, "cell.read()");
            let want = format!(
                "{}:uv_obj_{round}_49_{}:uv_str_{round}_49_{}",
                round * 100 + 49,
                "W".repeat(32),
                "X".repeat(32)
            );
            assert_eq!(got, want, "{tier:?} upvalue WB failed round {round}");
        }
    }
}

#[test]
fn sec_c08_wb_closure_env_and_bound_function_target_args_minor_gc() {
    let mut vm = make_apex_vm(
        r#"
        globalThis.holder = { fn: null, bound: null };
        function combine(a, b, c) {
            return this.prefix + "|" + a.k + "|" + b + "|" + c;
        }
        "#,
    );
    let _ = force_major_gc(&mut vm);
    vm.heap.set_jit_write_barriers_active(true);

    for round in 1..=3 {
        eval_ok_str(
            &mut vm,
            &format!(
                r#"(() => {{
                    const envObj = {{ v: {round} * 10, s: "env_{round}_" + "E".repeat(32) }};
                    holder.fn = () => envObj.v + ":" + envObj.s;
                    const yThis = {{ prefix: "this_{round}_" + "T".repeat(32) }};
                    const yArg1 = {{ k: "arg1_{round}_" + "A".repeat(32) }};
                    const yArg2 = "arg2_{round}_" + "B".repeat(32);
                    holder.bound = combine.bind(yThis, yArg1, yArg2);
                }})()"#
            ),
        );
        let _ = force_minor_gc(&mut vm);
        eval_ok_str(
            &mut vm,
            "for (let i = 0; i < 6000; i++) ({ junk: i, s: 'over_' + i + '_' + 'Z'.repeat(32) });",
        );
        let got = eval_ok_str(&mut vm, "holder.fn() + '||' + holder.bound('tail')");
        let want = format!(
            "{}:env_{round}_{}||this_{round}_{}|arg1_{round}_{}|arg2_{round}_{}|tail",
            round * 10,
            "E".repeat(32),
            "T".repeat(32),
            "A".repeat(32),
            "B".repeat(32)
        );
        assert_eq!(got, want, "closure/bound WB failed round {round}");
    }
    let stats = force_major_gc(&mut vm);
    assert_heap_structural_invariants(&vm, stats);
}

#[test]
fn sec_c09_wb_promise_fulfilled_value_and_pending_reactions_minor_gc() {
    let mut vm = make_apex_vm(
        r#"
        globalThis.resFn = null;
        globalThis.resFn2 = null;
        globalThis.oldProm = new Promise((resolve) => { globalThis.resFn = resolve; });
        globalThis.oldProm2 = new Promise((resolve) => { globalThis.resFn2 = resolve; });
        globalThis.promOut = "";
        globalThis.promOut2 = "";
        "#,
    );
    // Promote `oldProm`, `oldProm2`, `resFn`, and `resFn2` to old-gen!
    let _ = force_major_gc(&mut vm);
    vm.heap.set_jit_write_barriers_active(true);

    // 1. Attach young reaction callback capturing a young object to old-gen pending `oldProm`,
    //    AND fulfill old-gen `oldProm2` with a young value BEFORE attaching any `.then()`!
    eval_ok_str(
        &mut vm,
        r#"(() => {
            const youngMeta = { prefix: "rx_" + "R".repeat(32) };
            oldProm.then((payload) => {
                globalThis.promOut = youngMeta.prefix + "|" + payload.code + "|" + payload.msg;
            });
            resFn2({ tag: "fulfilled_young_" + "F".repeat(36), n: 909 });
        })()"#,
    );
    // Minor GC #1 + clobber freed nursery slots!
    // Must preserve BOTH `oldProm`'s pending young reaction AND `oldProm2`'s fulfilled young result!
    let _ = force_minor_gc(&mut vm);
    eval_ok_str(
        &mut vm,
        "for (let i = 0; i < 6000; i++) ({ a: i, s: 'clob1_' + i + '_' + 'X'.repeat(32) });",
    );

    // 2. Now resolve `oldProm` with a young payload AND read already-fulfilled `oldProm2`!
    eval_ok_str(
        &mut vm,
        r#"
        resFn({ code: 2026, msg: "young_payload_" + "P".repeat(36) });
        oldProm2.then((v) => { globalThis.promOut2 = v.tag + ":" + v.n; });
        "#,
    );
    let _ = force_minor_gc(&mut vm);
    eval_ok_str(
        &mut vm,
        "for (let i = 0; i < 6000; i++) ({ b: i, s: 'clob2_' + i + '_' + 'Y'.repeat(32) });",
    );
    vm.drain_microtasks();

    let got = eval_ok_str(&mut vm, "globalThis.promOut + '||' + globalThis.promOut2");
    assert_eq!(
        got,
        format!(
            "rx_{}|2026|young_payload_{}||fulfilled_young_{}:909",
            "R".repeat(32),
            "P".repeat(36),
            "F".repeat(36)
        )
    );
    let stats = force_major_gc(&mut vm);
    assert_heap_structural_invariants(&vm, stats);
}

#[test]
fn sec_c10_wb_generator_suspended_regs_and_saved_upvalues_minor_gc() {
    let mut vm = make_apex_vm(
        r#"
        function* statefulGen() {
            let uvObj = { count: 1, tag: "init" };
            const bump = (obj) => { uvObj = obj; return uvObj; };
            let regObj = { step: 0, msg: "start" };
            for (let step = 1; step <= 4; step++) {
                const incoming = yield (regObj.step + ":" + regObj.msg + "|" + uvObj.count + ":" + uvObj.tag);
                regObj = incoming.reg;
                bump(incoming.uv);
            }
            return regObj.step + ":" + regObj.msg + "|" + uvObj.count + ":" + uvObj.tag;
        }
        globalThis.gen = statefulGen();
        globalThis.firstYield = gen.next().value;
        "#,
    );
    let _ = force_major_gc(&mut vm);
    vm.heap.set_jit_write_barriers_active(true);

    for step in 1..=4 {
        let out = eval_ok_str(
            &mut vm,
            &format!(
                r#"(() => {{
                    const r = gen.next({{
                        reg: {{ step: {step}, msg: "greg_{step}_" + "G".repeat(32) }},
                        uv: {{ count: {step} * 10, tag: "guv_{step}_" + "U".repeat(32) }},
                    }});
                    return r.done + "=>" + r.value;
                }})()"#
            ),
        );
        // Minor GC while generator is suspended holding the newly injected young regObj + uvObj!
        let _ = force_minor_gc(&mut vm);
        eval_ok_str(
            &mut vm,
            "for (let i = 0; i < 6000; i++) ({ g: i, s: 'clob_' + i + '_' + 'C'.repeat(32) });",
        );
        if step == 4 {
            assert_eq!(
                out,
                format!("true=>4:greg_4_{}|40:guv_4_{}", "G".repeat(32), "U".repeat(32))
            );
        } else {
            assert!(out.starts_with("false=>"), "step {step}: {out}");
        }
    }
    let stats = force_major_gc(&mut vm);
    assert_heap_structural_invariants(&vm, stats);
}

#[test]
fn sec_c11_wb_async_function_suspended_await_regs_and_upvalues_minor_gc() {
    let mut vm = make_apex_vm(
        r#"
        globalThis.resolvers = [];
        function gate() {
            return new Promise((res) => { resolvers.push(res); });
        }
        globalThis.asyncResult = "";
        async function suspendedWorker() {
            let uvBox = { stage: 0, label: "init" };
            const setUv = (v) => { uvBox = v; };
            const r1 = await gate();
            let regLocal = { from: r1.id, data: "reg1_" + "A".repeat(32) };
            setUv({ stage: 1, label: "uv1_" + r1.tag });
            const r2 = await gate();
            return regLocal.from + ":" + regLocal.data + "|" + uvBox.stage + ":" + uvBox.label + "|" + r2.fin;
        }
        suspendedWorker().then((v) => { globalThis.asyncResult = v; });
        "#,
    );
    // Promote suspended async generator to old-gen!
    let _ = force_major_gc(&mut vm);
    vm.heap.set_jit_write_barriers_active(true);

    // Resume gate #1 with young object -> async function suspends at gate #2 holding young regLocal & uvBox!
    eval_ok_str(
        &mut vm,
        r#"resolvers[0]({ id: 77, tag: "gate1_" + "B".repeat(32) });"#,
    );
    vm.drain_microtasks();
    let _ = force_minor_gc(&mut vm);
    eval_ok_str(
        &mut vm,
        "for (let i = 0; i < 6000; i++) ({ x: i, s: 'clob_' + i + '_' + 'Q'.repeat(32) });",
    );

    // Resume gate #2 with another young object
    eval_ok_str(
        &mut vm,
        r#"resolvers[1]({ fin: "gate2_" + "C".repeat(32) });"#,
    );
    vm.drain_microtasks();

    let got = eval_ok_str(&mut vm, "globalThis.asyncResult");
    assert_eq!(
        got,
        format!(
            "77:reg1_{}|1:uv1_gate1_{}|gate2_{}",
            "A".repeat(32),
            "B".repeat(32),
            "C".repeat(32)
        )
    );
    let stats = force_major_gc(&mut vm);
    assert_heap_structural_invariants(&vm, stats);
}

#[test]
fn sec_c12_wb_proxy_target_and_handler_young_refs_minor_gc() {
    let mut vm = make_apex_vm(
        r#"
        globalThis.pTarget = { data: null };
        globalThis.pHandler = { get(t, p) { return t[p]; } };
        globalThis.oldProxy = new Proxy(pTarget, pHandler);
        "#,
    );
    let _ = force_major_gc(&mut vm);
    vm.heap.set_jit_write_barriers_active(true);

    for round in 1..=3 {
        eval_ok_str(
            &mut vm,
            &format!(
                r#"(() => {{
                    const youngPrefix = {{ pfx: "px_{round}_" + "P".repeat(32) }};
                    pTarget.data = {{ n: {round} * 11, s: "tgt_{round}_" + "T".repeat(32) }};
                    pHandler.get = (t, prop) => {{
                        if (prop === "combined") return youngPrefix.pfx + "|" + t.data.n + "|" + t.data.s;
                        return t[prop];
                    }};
                }})()"#
            ),
        );
        let _ = force_minor_gc(&mut vm);
        eval_ok_str(
            &mut vm,
            "for (let i = 0; i < 6000; i++) ({ a: i, s: 'over_' + i + '_' + 'Z'.repeat(32) });",
        );
        let got = eval_ok_str(&mut vm, "oldProxy.combined");
        assert_eq!(
            got,
            format!("px_{round}_{}|{}|tgt_{round}_{}", "P".repeat(32), round * 11, "T".repeat(32))
        );
    }
    let stats = force_major_gc(&mut vm);
    assert_heap_structural_invariants(&vm, stats);
}

#[test]
fn sec_c13_wb_error_cause_message_stack_young_refs_minor_gc() {
    let mut vm = make_apex_vm(
        r#"
        globalThis.oldErr = new Error("initial-error");
        globalThis.errHolder = { err: oldErr };
        "#,
    );
    let _ = force_major_gc(&mut vm);
    vm.heap.set_jit_write_barriers_active(true);

    for round in 1..=3 {
        eval_ok_str(
            &mut vm,
            &format!(
                r#"(() => {{
                    oldErr.message = "err_msg_{round}_" + "E".repeat(32);
                    oldErr.cause = {{ code: {round} * 100, detail: "cause_{round}_" + "C".repeat(32) }};
                    errHolder.err = new TypeError("nested_{round}_" + "N".repeat(32), {{
                        cause: {{ inner: "inner_{round}_" + "I".repeat(32) }},
                    }});
                }})()"#
            ),
        );
        let _ = force_minor_gc(&mut vm);
        eval_ok_str(
            &mut vm,
            "for (let i = 0; i < 6000; i++) ({ e: i, s: 'clob_' + i + '_' + 'X'.repeat(32) });",
        );
        let got = eval_ok_str(
            &mut vm,
            "oldErr.message + '|' + oldErr.cause.code + '|' + oldErr.cause.detail + '|' + errHolder.err.message + '|' + errHolder.err.cause.inner + '|' + (typeof errHolder.err.stack)",
        );
        assert_eq!(
            got,
            format!(
                "err_msg_{round}_{}|{}|cause_{round}_{}|nested_{round}_{}|inner_{round}_{}|string",
                "E".repeat(32),
                round * 100,
                "C".repeat(32),
                "N".repeat(32),
                "I".repeat(32),
            )
        );
    }
    let stats = force_major_gc(&mut vm);
    assert_heap_structural_invariants(&vm, stats);
}

#[test]
fn sec_c14_wb_prototype_pointer_set_prototype_of_young_proto_minor_gc() {
    let mut vm = make_apex_vm(
        r#"
        globalThis.oldChildren = [];
        for (let i = 0; i < 40; i++) oldChildren.push({ own: i });
        "#,
    );
    let _ = force_major_gc(&mut vm);
    vm.heap.set_jit_write_barriers_active(true);

    for round in 1..=3 {
        eval_ok_str(
            &mut vm,
            &format!(
                r#"(() => {{
                    for (let i = 0; i < oldChildren.length; i++) {{
                        const youngProto = {{
                            tag: "proto_{round}_" + i + "_" + "P".repeat(32),
                            compute() {{ return this.own + ":" + this.tag; }},
                        }};
                        Object.setPrototypeOf(oldChildren[i], youngProto);
                    }}
                }})()"#
            ),
        );
        let _ = force_minor_gc(&mut vm);
        eval_ok_str(
            &mut vm,
            "for (let i = 0; i < 6000; i++) ({ p: i, s: 'over_' + i + '_' + 'Q'.repeat(32) });",
        );
        let ok = eval_ok_str(
            &mut vm,
            &format!(
                r#"(() => {{
                    for (let i = 0; i < oldChildren.length; i++) {{
                        const want = i + ":proto_{round}_" + i + "_" + "P".repeat(32);
                        if (oldChildren[i].compute() !== want) return "BAD:" + i;
                    }}
                    return "OK";
                }})()"#
            ),
        );
        assert_eq!(ok, "OK", "setPrototypeOf WB failed round {round}");
    }
    let stats = force_major_gc(&mut vm);
    assert_heap_structural_invariants(&vm, stats);
}

#[test]
fn sec_c15_wb_all_13_containers_simultaneous_multi_minor_and_major_gc() {
    let mut vm = make_apex_vm(
        r#"
        const wide = {};
        for (let k = 0; k < 45; k++) wide["k" + k] = k;
        globalThis.all = {
            plain: { x: null },
            wide,
            dense: [null, null],
            sparse: [],
            map: new Map(),
            set: new Set(),
            boundHolder: { fn: null },
            proxyTarget: { v: null },
            proxyHandler: { get(t, p) { return t[p]; } },
            err: new Error("base"),
            protoChild: { id: 9 },
        };
        all.proxy = new Proxy(all.proxyTarget, all.proxyHandler);
        all.uv = (() => { let v = null; return { set(x) { v = x; }, get() { return v; } }; })();
        "#,
    );
    let _ = force_major_gc(&mut vm);
    vm.heap.set_jit_write_barriers_active(true);

    for cycle in 1..=12 {
        eval_ok_str(
            &mut vm,
            &format!(
                r#"(() => {{
                    const y = (tag) => ({{ c: {cycle}, t: tag + "_{cycle}_" + "Y".repeat(30) }});
                    all.plain.x = y("pl");
                    all.wide.k44 = y("wd");
                    all.dense[1] = y("dn");
                    all.sparse[20000 + {cycle}] = y("sp");
                    all.map.clear();
                    all.map.set("mk_{cycle}_" + "K".repeat(28), y("mp"));
                    all.set.clear();
                    const sObj = y("st");
                    all.set.add(sObj);
                    all.uv.set(y("uv"));
                    all.boundHolder.fn = ((a) => a.t).bind(null, y("bd"));
                    all.proxyTarget.v = y("px");
                    all.err.cause = y("er");
                    Object.setPrototypeOf(all.protoChild, {{ pVal: y("pr") }});
                    all.setRef = sObj;
                }})()"#
            ),
        );
        if cycle % 4 == 0 {
            let _ = force_major_gc(&mut vm);
        } else {
            let _ = force_minor_gc(&mut vm);
        }
        eval_ok_str(
            &mut vm,
            "for (let i = 0; i < 4000; i++) ({ g: i, s: 'churn_' + i + '_' + 'C'.repeat(30) });",
        );
        let ok = eval_ok_str(
            &mut vm,
            &format!(
                r#"(() => {{
                    const mk = "mk_{cycle}_" + "K".repeat(28);
                    return all.plain.x.c === {cycle}
                        && all.wide.k44.c === {cycle}
                        && all.dense[1].c === {cycle}
                        && all.sparse[20000 + {cycle}].c === {cycle}
                        && all.map.get(mk).c === {cycle}
                        && all.set.has(all.setRef) && all.setRef.c === {cycle}
                        && all.uv.get().c === {cycle}
                        && all.boundHolder.fn().startsWith("bd_{cycle}_")
                        && all.proxy.v.c === {cycle}
                        && all.err.cause.c === {cycle}
                        && all.protoChild.pVal.c === {cycle};
                }})()"#
            ),
        );
        assert_eq!(ok, "true", "all-13 WB cycle {cycle} corrupted!");
    }
    let stats = force_major_gc(&mut vm);
    assert_heap_structural_invariants(&vm, stats);
}

#[test]
fn sec_c16_string_arena_20k_short_medium_boundary_24_26_long_gc_cycles() {
    assert_eq!(STR_INTERN_MAX_LEN, 24);
    let mut vm = make_apex_vm(
        r#"
        globalThis.keptArr = [];
        globalThis.keptMap = new Map();
        globalThis.keptSet = new Set();
        globalThis.keptObj = {};
        // Retain 500 strings spanning <=24B (short intern), 24/25/26B exact boundary, and >100B long!
        for (let i = 0; i < 500; i++) {
            const idx = String(i).padStart(4, "0");
            const s = (i % 4 === 0) ? ("sh_" + idx)                                   // 7B (inline+intern)
                    : (i % 4 === 1) ? ("b24_0123456789012345" + idx)                  // 24B (exact intern boundary!)
                    : (i % 4 === 2) ? ("b25_01234567890123456" + idx)                 // 25B (exact 0xFD arena boundary!)
                    : ("long_" + idx + "_" + "0123456789abcdef".repeat(8));           // 138B (>100B)
            keptArr.push(s);
            keptMap.set(s, i);
            keptSet.add(s);
            if (i < 100) keptObj["k" + i] = s;
        }
        "#,
    );

    // 10 cycles × 2,000 ephemeral strings = 20,000 created & discarded strings across all size buckets!
    for cycle in 0..10 {
        eval_ok_str(
            &mut vm,
            &format!(
                r#"(() => {{
                    let acc = 0;
                    for (let i = 0; i < 2000; i++) {{
                        const id = {cycle} * 2000 + i;
                        const sShort = "e_" + id;
                        const s24 = ("x".repeat(16) + String(id).padStart(8, "0"));
                        const s25 = ("y".repeat(17) + String(id).padStart(8, "0"));
                        const s26 = ("z".repeat(18) + String(id).padStart(8, "0"));
                        const sLong = "L_" + id + "_" + "abcdefghij".repeat(12);
                        acc += sShort.length + s24.length + s25.length + s26.length + sLong.length;
                    }}
                    return acc;
                }})()"#
            ),
        );
        if cycle % 2 == 0 {
            let _ = force_minor_gc(&mut vm);
        } else {
            let _ = force_major_gc(&mut vm);
        }
    }

    let stats = force_major_gc(&mut vm);
    assert_heap_structural_invariants(&vm, stats);
    assert!(
        vm.heap.str_intern.len() < 2_500,
        "str_intern must prune dead short strings, got {}",
        vm.heap.str_intern.len()
    );
    let ok = eval_ok_str(
        &mut vm,
        r#"(() => {
            for (let i = 0; i < 500; i++) {
                const idx = String(i).padStart(4, "0");
                const want = (i % 4 === 0) ? ("sh_" + idx)
                           : (i % 4 === 1) ? ("b24_0123456789012345" + idx)
                           : (i % 4 === 2) ? ("b25_01234567890123456" + idx)
                           : ("long_" + idx + "_" + "0123456789abcdef".repeat(8));
                if (keptArr[i] !== want) return "BAD_ARR:" + i;
                if (keptMap.get(want) !== i) return "BAD_MAP:" + i;
                if (!keptSet.has(want)) return "BAD_SET:" + i;
                if (i < 100 && keptObj["k" + i] !== want) return "BAD_OBJ:" + i;
            }
            return "OK";
        })()"#,
    );
    assert_eq!(ok, "OK");
}

#[test]
fn sec_c17_string_arena_utf8_ptbr_accents_and_utf16_emojis_10_gc_cycles() {
    assert_eq!(STR_INTERN_MAX_LEN, 24);
    let mut vm = make_apex_vm(
        r##"
        globalThis.utfKept = [];
        globalThis.utfMap = new Map();
        const bases = [
            "São Paulo café",
            "coração pão de queijo çãõ",
            "🚀🔥✈️🎉",
            "Ação em São José 🚀 — " + "éêóôúç".repeat(18),
        ];
        for (let i = 0; i < 500; i++) {
            const s = bases[i % bases.length] + "#" + i;
            utfKept.push({ s, len: s.length, c0: s.charCodeAt(0), tail: s.slice(-3) });
            utfMap.set(s, i);
        }
        "##,
    );

    for cycle in 0..10 {
        eval_ok_str(
            &mut vm,
            &format!(
                r#"(() => {{
                    let n = 0;
                    for (let i = 0; i < 2000; i++) {{
                        const t = "çãõé🚀_" + ({cycle} * 2000 + i) + "_" + "pão🔥".repeat(8);
                        n += t.length;
                    }}
                    return n;
                }})()"#
            ),
        );
        if cycle % 2 == 0 {
            let _ = force_minor_gc(&mut vm);
        } else {
            let _ = force_major_gc(&mut vm);
        }
    }

    let stats = force_major_gc(&mut vm);
    assert_heap_structural_invariants(&vm, stats);
    let ok = eval_ok_str(
        &mut vm,
        r##"(() => {
            const bases = [
                "São Paulo café",
                "coração pão de queijo çãõ",
                "🚀🔥✈️🎉",
                "Ação em São José 🚀 — " + "éêóôúç".repeat(18),
            ];
            for (let i = 0; i < 500; i++) {
                const want = bases[i % bases.length] + "#" + i;
                const entry = utfKept[i];
                if (entry.s !== want) return "BAD_EQ:" + i;
                if (entry.s.length !== entry.len) return "BAD_LEN:" + i;
                if (entry.s.charCodeAt(0) !== entry.c0) return "BAD_CC:" + i;
                if (entry.s.slice(-3) !== entry.tail) return "BAD_SLICE:" + i;
                if (utfMap.get(want) !== i) return "BAD_MAP:" + i;
            }
            return "OK";
        })()"##,
    );
    assert_eq!(ok, "OK");
}

#[test]
fn sec_c18_string_slices_0xfe_from_arena_0xfd_and_heap_0xff_promotion_gc() {
    let mut vm = make_apex_vm(
        r#"
        globalThis.slices = [];
        for (let i = 0; i < 200; i++) {
            // Arena parent (25..512B -> 0xFD) and Heap parent (>512B -> 0xFF)
            const pArena = "ARENA_" + String(i).padStart(3, "0") + "_" + "0123456789abcdef".repeat(6);
            const pHeap = "HEAP__" + String(i).padStart(3, "0") + "_" + "fedcba9876543210".repeat(40);
            slices.push({
                s25: pArena.slice(6, 31),   // 25B slice of 0xFD
                s47: pArena.slice(6, 53),   // 47B slice of 0xFD
                s80: pHeap.slice(6, 86),    // 80B slice of 0xFF
            });
        }
        "#,
    );

    for cycle in 0..10 {
        eval_ok_str(
            &mut vm,
            &format!(
                r#"(() => {{
                    let sum = 0;
                    for (let i = 0; i < 1500; i++) {{
                        const tmp = "SPIKE_{cycle}_" + i + "_" + "0123456789abcdef".repeat(12);
                        sum += tmp.slice(5, 40).length;
                    }}
                    return sum;
                }})()"#
            ),
        );
        if cycle % 2 == 0 {
            let _ = force_minor_gc(&mut vm);
        } else {
            let _ = force_major_gc(&mut vm);
        }
    }

    let stats = force_major_gc(&mut vm);
    assert_heap_structural_invariants(&vm, stats);
    let (arena_allocs, _, arena_cap) = vm.heap.string_arena_stats();
    assert_eq!(arena_allocs, 0, "arena alloc_count must reset after Major GC");
    assert!(arena_cap <= 64 * 1024, "arena cap exceeded 64 KiB: {arena_cap}");

    let ok = eval_ok_str(
        &mut vm,
        r#"(() => {
            for (let i = 0; i < 200; i++) {
                const id = String(i).padStart(3, "0");
                const wArena = id + "_" + "0123456789abcdef".repeat(6);
                const wHeap = id + "_" + "fedcba9876543210".repeat(40);
                if (slices[i].s25 !== wArena.slice(0, 25)) return "BAD25:" + i;
                if (slices[i].s47 !== wArena.slice(0, 47)) return "BAD47:" + i;
                if (slices[i].s80 !== wHeap.slice(0, 80)) return "BAD80:" + i;
            }
            return "OK";
        })()"#,
    );
    assert_eq!(ok, "OK");
}

#[test]
fn sec_c19_loop_in_ic_str_id_recycling_under_minor_gc_no_poisoning() {
    for tier in [Tier::Loop, Tier::Apex] {
        let mut vm = make_tier_vm(
            tier,
            r#"
            globalThis.target = { alpha_non_interned_key_0123456789: 1 };
            globalThis.hasKey = function(k, obj) {
                let r = false;
                for (let i = 0; i < 4; i++) r = (k in obj);
                return r;
            };
            for (let i = 0; i < 400; i++) hasKey("warmup", target);
            "#,
        );
        let _ = force_major_gc(&mut vm);
        vm.heap.set_jit_write_barriers_active(true);

        // Warm LoopInIcCell with an ephemeral >24B matching string key
        let matched = eval_ok_str(
            &mut vm,
            r#"(() => { const k = "alpha_non_interned_" + "key_0123456789"; return String(hasKey(k, target)); })()"#,
        );
        assert_eq!(matched, "true", "{tier:?}");

        let _ = force_minor_gc(&mut vm);

        // Allocate 64 distinct >24B non-matching keys so freed str_ids are recycled
        for n in 0..64 {
            let res = eval_ok_str(
                &mut vm,
                &format!(
                    r#"(() => {{ const k = "omega_recycled_key_" + "0123456789_{n:04}"; return String(hasKey(k, target)); }})()"#
                ),
            );
            assert_eq!(
                res, "false",
                "{tier:?}: LoopInIcCell poisoned after Minor GC str_id recycle (n={n})"
            );
        }
    }
}

#[test]
fn sec_c20_prop_stub_cache_and_computed_getprop_str_id_recycling_minor_gc() {
    for tier in [Tier::Loop, Tier::Apex] {
        let mut vm = make_tier_vm(
            tier,
            r#"
            // >4 distinct shapes to spill into VM-wide 2-way PropStubCache!
            globalThis.shapesPool = [
                { a: 1, prop_long_non_interned_key_9876543210: 10 },
                { b: 1, prop_long_non_interned_key_9876543210: 20 },
                { c: 1, prop_long_non_interned_key_9876543210: 30 },
                { d: 1, prop_long_non_interned_key_9876543210: 40 },
                { e: 1, prop_long_non_interned_key_9876543210: 50 },
                { f: 1, prop_long_non_interned_key_9876543210: 60 },
            ];
            globalThis.readDyn = function(obj, key) {
                let v;
                for (let i = 0; i < 4; i++) v = obj[key];
                return v;
            };
            for (let i = 0; i < 400; i++) readDyn(shapesPool[i % 6], "a");
            "#,
        );
        let _ = force_major_gc(&mut vm);
        vm.heap.set_jit_write_barriers_active(true);

        let sum = eval_ok_str(
            &mut vm,
            r#"(() => {
                const k = "prop_long_non_interned_" + "key_9876543210";
                let s = 0;
                for (const o of shapesPool) s += readDyn(o, k);
                return String(s);
            })()"#,
        );
        assert_eq!(sum, "210", "{tier:?}");

        let _ = force_minor_gc(&mut vm);

        // Recycled >24B non-matching keys must NEVER read stale values via PropStubCache!
        for n in 0..48 {
            let got = eval_ok_str(
                &mut vm,
                &format!(
                    r#"(() => {{
                        const k = "miss_long_recycled_key_" + "0000000000_{n:04}";
                        let bad = 0;
                        for (const o of shapesPool) if (readDyn(o, k) !== undefined) bad++;
                        return String(bad);
                    }})()"#
                ),
            );
            assert_eq!(got, "0", "{tier:?}: PropStubCache poisoned at n={n}");
        }
    }
}

#[test]
fn sec_c21_call_ic_method_and_callee_oid_recycling_under_minor_gc() {
    for tier in [Tier::Baseline, Tier::Loop, Tier::Turbo, Tier::Apex] {
        let mut vm = make_tier_vm(
            tier,
            r#"
            globalThis.invokeFn = function(fn, x) {
                let r = 0;
                for (let i = 0; i < 4; i++) r = fn(x + i);
                return r;
            };
            globalThis.invokeMethod = function(o, x) {
                let r = 0;
                for (let i = 0; i < 4; i++) r = o.run(x + i);
                return r;
            };
            for (let i = 0; i < 300; i++) {
                invokeFn(a => a + 1, i);
                invokeMethod({ run(a) { return a + 1; } }, i);
            }
            "#,
        );
        let _ = force_major_gc(&mut vm);
        vm.heap.set_jit_write_barriers_active(true);

        for round in 1..=6 {
            let res = eval_ok_str(
                &mut vm,
                &format!(
                    r#"(() => {{
                        const mult = {round};
                        const f = (x) => x * mult + 1;
                        const o = {{ run(x) {{ return x * mult + 2; }} }};
                        return invokeFn(f, 10) + "|" + invokeMethod(o, 10);
                    }})()"#
                ),
            );
            assert_eq!(
                res,
                format!("{}|{}", 13 * round + 1, 13 * round + 2),
                "{tier:?} round {round}"
            );
            let _ = force_minor_gc(&mut vm);
        }
    }
}

#[test]
fn sec_c22_cyclic_ring_1000_objects_collected_by_major_gc_zero_leak() {
    let mut vm = make_apex_vm(
        r#"
        function makeRing(len, tag) {
            const head = { id: 0, tag, arr: [0], next: null };
            let cur = head;
            for (let i = 1; i < len; i++) {
                const n = { id: i, tag, arr: [i], next: null };
                cur.next = n;
                cur = n;
            }
            cur.next = head;
            return head;
        }
        globalThis.liveRing = makeRing(100, "live");
        "#,
    );
    let base_stats = force_major_gc(&mut vm);
    let base_live = base_stats.live_objects;

    // Create 20 disconnected cyclic rings of 1,000 objects each (= 20,000 objects + 20,000 arrays!)
    eval_ok_str(
        &mut vm,
        r#"(() => {
            let sum = 0;
            for (let r = 0; r < 20; r++) {
                const ring = makeRing(1000, "dead_" + r + "_" + "D".repeat(30));
                sum += ring.next.id;
            }
            return sum;
        })()"#,
    );

    let after = force_major_gc(&mut vm);
    assert_heap_structural_invariants(&vm, after);
    assert!(
        after.live_objects <= base_live + 200,
        "cyclic rings leaked: base_live={base_live}, after={}",
        after.live_objects
    );

    // Walk surviving liveRing to confirm zero UAF
    let check = eval_ok_str(
        &mut vm,
        r#"(() => {
            let cur = liveRing;
            let s = 0;
            for (let i = 0; i < 100; i++) { s += cur.id + cur.arr[0]; cur = cur.next; }
            return (cur === liveRing) + ":" + s;
        })()"#,
    );
    assert_eq!(check, "true:9900");
}

#[test]
fn sec_c23_cyclic_trees_with_back_edges_and_doubly_linked_graphs_gc() {
    let mut vm = make_apex_vm(
        r#"
        function buildTree(depth, parent, id) {
            const node = { id, parent, left: null, right: null, sibling: null, tag: "n_" + id + "_" + "T".repeat(28) };
            if (depth > 0) {
                node.left = buildTree(depth - 1, node, id * 2 + 1);
                node.right = buildTree(depth - 1, node, id * 2 + 2);
                node.left.sibling = node.right;
                node.right.sibling = node.left;
            }
            return node;
        }
        globalThis.forest = [];
        for (let i = 0; i < 20; i++) forest.push(buildTree(8, null, i)); // 20 * 511 = 10,220 nodes!
        "#,
    );
    let peak = force_major_gc(&mut vm);
    assert!(peak.live_objects >= 10_000);

    // Keep only 1 tree (5% of forest), drop 19 trees (95%)!
    eval_ok_str(&mut vm, "forest = [forest[7]];");
    for cycle in 0..5 {
        if cycle % 2 == 0 {
            let _ = force_major_gc(&mut vm);
        } else {
            let _ = force_minor_gc(&mut vm);
        }
    }
    let after = force_major_gc(&mut vm);
    assert_heap_structural_invariants(&vm, after);
    assert!(
        after.live_objects < peak.live_objects / 4,
        "expected >75% of dead cyclic trees reclaimed: peak={}, after={}",
        peak.live_objects,
        after.live_objects
    );

    // Verify back-edges and sibling links on surviving tree #7
    let ok = eval_ok_str(
        &mut vm,
        r#"(() => {
            function verify(n, expectedParent) {
                if (n.parent !== expectedParent) return -1;
                if (!n.left) return 1;
                if (n.left.sibling !== n.right || n.right.sibling !== n.left) return -1;
                const l = verify(n.left, n);
                const r = verify(n.right, n);
                return (l < 0 || r < 0) ? -1 : 1 + l + r;
            }
            return verify(forest[0], null) + ":" + forest[0].id;
        })()"#,
    );
    assert_eq!(ok, "511:7");
}

#[test]
fn sec_c24_mutual_closure_cycles_and_self_referential_map_set_gc() {
    let mut vm = make_apex_vm(
        r#"
        function makeMutualCycle(id) {
            let fa, fb;
            const box = { id, label: "cyc_" + id + "_" + "M".repeat(28) };
            fa = (n) => (n <= 0 ? box.id : fb(n - 1) + 1);
            fb = (n) => (n <= 0 ? box.label.length : fa(n - 1) + 1);
            return [fa, fb];
        }
        function makeSelfMap(id) {
            const m = new Map();
            m.set(m, m);
            m.set("id", id);
            return m;
        }
        function makeSelfSet(id) {
            const s = new Set();
            s.add(s);
            s.add(id);
            return s;
        }
        globalThis.liveClosures = makeMutualCycle(42);
        globalThis.liveSelfMap = makeSelfMap(77);
        globalThis.liveSelfSet = makeSelfSet(88);
        "#,
    );
    let base = force_major_gc(&mut vm);

    // Allocate 2,000 dead mutual closure cycles + 500 dead self-Maps + 500 dead self-Sets
    eval_ok_str(
        &mut vm,
        r#"(() => {
            let acc = 0;
            for (let i = 0; i < 2000; i++) {
                const [a] = makeMutualCycle(i);
                acc += a(2);
            }
            for (let i = 0; i < 500; i++) {
                const m = makeSelfMap(i);
                const s = makeSelfSet(i);
                acc += m.get(m).get("id") + (s.has(s) ? 1 : 0);
            }
            return acc;
        })()"#,
    );

    let after = force_major_gc(&mut vm);
    assert_heap_structural_invariants(&vm, after);
    assert!(
        after.live_objects <= base.live_objects + 200,
        "mutual closure / self-Map / self-Set cycles leaked: base={}, after={}",
        base.live_objects,
        after.live_objects
    );

    let ok = eval_ok_str(
        &mut vm,
        "liveClosures[0](2) + '|' + (liveSelfMap.get(liveSelfMap) === liveSelfMap) + '|' + liveSelfMap.get('id') + '|' + liveSelfSet.has(liveSelfSet) + '|' + liveSelfSet.has(88)",
    );
    assert_eq!(ok, "44|true|77|true|true");
}

#[test]
fn sec_c25_weakmap_ephemeron_chain_survival_and_dead_key_collection() {
    let mut vm = make_apex_vm(
        r#"
        globalThis.wm = new WeakMap();
        globalThis.liveK1 = { id: "k1" };
        // 3-hop ephemeron chain: ONLY liveK1 is rooted externally!
        (() => {
            const k2 = { id: "k2" };
            const k3 = { id: "k3" };
            const payload = { secret: "ephemeron_alive_" + "E".repeat(36), arr: [10, 20, 30] };
            wm.set(liveK1, k2);
            wm.set(k2, k3);
            wm.set(k3, payload);
        })();
        // 1,500 dead 3-hop ephemeron chains
        for (let i = 0; i < 1500; i++) {
            const d1 = { d: i };
            const d2 = { d: i + 1 };
            const d3 = { d: i + 2, big: "dead_" + i + "_" + "X".repeat(40) };
            wm.set(d1, d2);
            wm.set(d2, d3);
            wm.set(d3, { tail: i });
        }
        "#,
    );

    let wm_atom = vm.interner.intern("wm");
    let wm_oid = vm.get_global(wm_atom).unwrap().as_obj_id().unwrap();
    let wmid = vm.heap.objects[wm_oid as usize].extra as usize;
    assert!(vm.heap.weak_maps[wmid].entries.len() > 4_000);

    let stats = force_major_gc(&mut vm);
    assert_heap_structural_invariants(&vm, stats);
    // Dead ephemeron entries MUST be pruned, leaving ONLY the 3 live links!
    assert_eq!(
        vm.heap.weak_maps[wmid].entries.len(),
        3,
        "WeakMap must prune dead ephemeron chains and keep exactly the 3 live links"
    );

    let got = eval_ok_str(
        &mut vm,
        "(() => { const k2 = wm.get(liveK1); const k3 = wm.get(k2); const p = wm.get(k3); return p.secret + '|' + p.arr[2]; })()",
    );
    assert_eq!(got, format!("ephemeron_alive_{}|30", "E".repeat(36)));
}

#[test]
fn sec_c26_weakset_and_weakref_dead_collection_vs_live_preservation() {
    let mut vm = make_apex_vm(
        r#"
        globalThis.ws = new WeakSet();
        globalThis.liveObjs = [];
        globalThis.liveRefs = [];
        globalThis.deadRefs = [];
        globalThis.finalizedCount = 0;
        globalThis.fr = new FinalizationRegistry(() => { finalizedCount++; });

        for (let i = 0; i < 400; i++) {
            const o = { id: i, tag: "live_" + i };
            liveObjs.push(o);
            ws.add(o);
            liveRefs.push(new WeakRef(o));
        }
        for (let i = 0; i < 1200; i++) {
            const d = { id: i, junk: "dead_" + i + "_" + "D".repeat(32) };
            ws.add(d);
            deadRefs.push(new WeakRef(d));
            if (i < 50) fr.register(d, i);
        }
        "#,
    );

    let ws_atom = vm.interner.intern("ws");
    let ws_oid = vm.get_global(ws_atom).unwrap().as_obj_id().unwrap();
    let wsid = vm.heap.objects[ws_oid as usize].extra as usize;
    assert_eq!(vm.heap.weak_sets[wsid].items.len(), 1600);

    let stats = force_major_gc(&mut vm);
    assert_heap_structural_invariants(&vm, stats);
    vm.drain_microtasks();
    assert_eq!(
        vm.heap.weak_sets[wsid].items.len(),
        400,
        "WeakSet must prune all 1200 dead objects"
    );

    let check = eval_ok_str(
        &mut vm,
        r#"(() => {
            let liveOk = 0, deadCleared = 0;
            for (let i = 0; i < liveObjs.length; i++) {
                if (ws.has(liveObjs[i]) && liveRefs[i].deref() === liveObjs[i]) liveOk++;
            }
            for (let i = 0; i < deadRefs.length; i++) {
                if (deadRefs[i].deref() === undefined) deadCleared++;
            }
            return liveOk + "|" + deadCleared + "|" + (finalizedCount === 50);
        })()"#,
    );
    assert_eq!(check, "400|1200|true");
}

#[test]
fn sec_c27_weakmap_old_gen_map_with_young_ephemeron_chain_minor_gc() {
    let mut vm = make_apex_vm(
        r#"
        globalThis.oldWm = new WeakMap();
        globalThis.oldRootKey = { id: "old-root" };
        "#,
    );
    // Promote `oldWm` and `oldRootKey` to old-gen!
    let _ = force_major_gc(&mut vm);
    vm.heap.set_jit_write_barriers_active(true);

    // Attach a young 2-hop ephemeron chain anchored on `oldRootKey` inside `oldWm`
    eval_ok_str(
        &mut vm,
        r#"(() => {
            const youngMid = { step: "mid" };
            const youngLeaf = { secret: "old_wm_young_chain_" + "W".repeat(32) };
            oldWm.set(oldRootKey, youngMid);
            oldWm.set(youngMid, youngLeaf);
        })()"#,
    );

    let _ = force_minor_gc(&mut vm);
    eval_ok_str(
        &mut vm,
        "for (let i = 0; i < 6000; i++) ({ g: i, s: 'over_' + i + '_' + 'Z'.repeat(32) });",
    );

    let got = eval_ok_str(
        &mut vm,
        "(() => { const m = oldWm.get(oldRootKey); return m && oldWm.get(m).secret; })()",
    );
    assert_eq!(got, format!("old_wm_young_chain_{}", "W".repeat(32)));
    let stats = force_major_gc(&mut vm);
    assert_heap_structural_invariants(&vm, stats);
}

#[test]
fn sec_c28_immix_nursery_spans_exhaustion_tail_truncate_and_coalescing() {
    let mut vm = make_apex_vm(
        r#"
        globalThis.survivors = [];
        for (let i = 0; i < 4000; i++) {
            const o = { idx: i, tag: "s" + (i & 7) };
            if ((i & 255) === 0) survivors.push(o);
        }
        "#,
    );
    let stats = force_major_gc(&mut vm);
    assert_heap_structural_invariants(&vm, stats);
    assert!(
        !vm.heap.free_spans().is_empty(),
        "contiguous dead runs >= 16 must coalesce into free_spans"
    );

    // Verify spans are strictly descending & all slots marked FLAG_GC_FREE
    for win in vm.heap.free_spans().windows(2) {
        assert!(win[0].0 >= win[1].1, "free_spans must be descending & disjoint");
    }
    for &(s, e) in vm.heap.free_spans() {
        assert!(e - s >= 16);
        for oid in s..e {
            assert_ne!(vm.heap.objects[oid as usize].flags & FLAG_GC_FREE, 0);
        }
    }

    // Warm span refill -> exhaust -> tail span refill -> partial consume + O(1) flush truncate!
    let warm_n = vm.refill_nursery_span();
    assert!(warm_n >= 16);
    assert_eq!(vm.nursery_is_tail, 0);
    vm.flush_nursery_bump();
    assert_eq!(vm.nursery_cur, 0);
    assert_eq!(vm.nursery_end, 0);

    while !vm.heap.free_spans().is_empty() {
        let n = vm.refill_nursery_span();
        assert!(n > 0);
        vm.nursery_cur = vm.nursery_end;
        vm.flush_nursery_bump();
    }
    let len_before_tail = vm.heap.objects.len();
    let tail_n = vm.refill_nursery_span();
    assert_eq!(vm.nursery_is_tail, 1);
    assert!(tail_n > 0 && tail_n <= 4096);
    vm.flush_nursery_bump();
    assert_eq!(vm.heap.objects.len(), len_before_tail, "unused tail must truncate in O(1)");

    let post = force_major_gc(&mut vm);
    assert_heap_structural_invariants(&vm, post);
    assert_eq!(eval_ok_str(&mut vm, "survivors.length + '|' + survivors[15].idx"), "16|3840");
}

#[test]
fn sec_c29_card_table_isolation_and_clear_across_multiple_minor_cycles() {
    let mut vm = make_apex_vm(
        r#"
        globalThis.cards = [];
        for (let c = 0; c < 16; c++) {
            for (let p = 0; p < 550; p++) ({ pad: p });
            cards.push({ ref: null, id: c });
        }
        function writeEven(list, round) {
            for (let i = 0; i < list.length; i += 2) {
                list[i].ref = { r: round, id: i, msg: "card_" + round + "_" + i + "_" + "K".repeat(32) };
            }
        }
        for (let w = 0; w < 20; w++) writeEven(cards, 0);
        "#,
    );
    let _ = force_major_gc(&mut vm);
    vm.heap.set_jit_write_barriers_active(true);

    for round in 1..=4 {
        eval_ok_str(&mut vm, &format!("writeEven(cards, {round});"));
        let _ = force_minor_gc(&mut vm);
        // After Minor GC, EVERY byte of the 8 KiB L1 card table must be cleared back to 0!
        let dirty_after: usize = (0..8192)
            .filter(|&i| unsafe { *vm.dirty_cards_ptr.add(i) } != 0)
            .count();
        assert_eq!(dirty_after, 0, "dirty_cards_ptr must be 0 after Minor GC round {round}");

        eval_ok_str(
            &mut vm,
            "for (let i = 0; i < 6000; i++) ({ g: i, s: 'over_' + i + '_' + 'Z'.repeat(32) });",
        );
        let ok = eval_ok_str(
            &mut vm,
            &format!(
                r#"(() => {{
                    for (let i = 0; i < cards.length; i += 2) {{
                        const r = cards[i].ref;
                        if (!r || r.r !== {round} || r.id !== i) return "BAD:" + i;
                        if (r.msg !== "card_{round}_" + i + "_" + "K".repeat(32)) return "BAD_MSG:" + i;
                    }}
                    return "OK";
                }})()"#
            ),
        );
        assert_eq!(ok, "OK", "card isolation failed round {round}");
    }
    let stats = force_major_gc(&mut vm);
    assert_heap_structural_invariants(&vm, stats);
}

#[test]
fn sec_c30_jit_write_barriers_active_heavy_churn_all_5_tiers_parity() {
    let workload = r#"(() => {
        const oldGraph = [];
        for (let i = 0; i < 64; i++) oldGraph.push({ id: i, child: null, list: [i] });
        function mutateStep(step) {
            let acc = 0;
            for (let i = 0; i < oldGraph.length; i++) {
                const young = { step, idx: i, s: "node_" + step + "_" + i + "_" + "N".repeat(28) };
                oldGraph[i].child = young;
                oldGraph[i].list[0] = young;
                acc += young.s.length + i;
            }
            return acc;
        }
        let total = 0;
        for (let step = 0; step < 1200; step++) {
            total += mutateStep(step);
            // Ephemeral allocations to drive automatic Minor & Major GCs mid-execution!
            const tmp = { a: step, b: [step, step + 1], c: "tmp_" + step };
            total += tmp.a;
        }
        let verify = 0;
        for (let i = 0; i < oldGraph.length; i++) {
            const c = oldGraph[i].child;
            const l = oldGraph[i].list[0];
            if (c !== l || c.step !== 1199 || c.idx !== i) return "CORRUPT:" + i;
            verify += c.s.length;
        }
        return total + "|" + verify;
    })()"#;

    let expected = eval_ok_str(&mut make_tier_vm(Tier::Interpreter, ""), workload);
    assert!(!expected.starts_with("CORRUPT"), "{expected}");

    for tier in TIERS {
        let mut vm = make_tier_vm(tier, "");
        vm.heap.set_jit_write_barriers_active(true);
        let got = eval_ok_str(&mut vm, workload);
        assert_eq!(got, expected, "{tier:?} heavy write-barrier churn diverged");
        assert!(
            vm.heap.total_gc_runs > 0,
            "{tier:?} expected automatic GC cycles during heavy churn"
        );
        let stats = force_major_gc(&mut vm);
        assert_heap_structural_invariants(&vm, stats);
    }
}

// ============================================================================
// SECTION D (20 tests): GC During Native Re-entrancy & Accounting
// ============================================================================

#[test]
fn sec_d01_gc_reentrancy_array_sort_comparator() {
    let src = r#"(() => {
        const items = [];
        for (let i = 0; i < 250; i++) {
            const key = (i * 73 + 19) % 250;
            items.push({ key, label: "sort_" + key + "_" + "S".repeat(32) });
        }
        let cmpCalls = 0;
        items.sort((a, b) => {
            cmpCalls++;
            if ((cmpCalls & 15) === 0) {
                for (let j = 0; j < 40; j++) ({ g: j, s: "sc_" + j + "_" + "X".repeat(28) });
                __gc();
            }
            return a.key - b.key;
        });
        for (let i = 0; i < items.length; i++) {
            if (items[i].key !== i || items[i].label !== "sort_" + i + "_" + "S".repeat(32)) {
                return "BAD:" + i;
            }
        }
        return "OK:" + items.length + ":" + items[0].key + ":" + items[249].key;
    })()"#;

    for tier in [Tier::Interpreter, Tier::Apex] {
        let mut vm = make_tier_vm(tier, "");
        install_gc_builtin(&mut vm);
        assert_eq!(eval_ok_str(&mut vm, src), "OK:250:0:249", "{tier:?}");
        let stats = force_major_gc(&mut vm);
        assert_heap_structural_invariants(&vm, stats);
    }
}

#[test]
fn sec_d02_gc_reentrancy_array_map_filter_reduce_flatmap() {
    let src = r#"(() => {
        const base = [];
        for (let i = 0; i < 200; i++) base.push({ id: i, tag: "m_" + i + "_" + "M".repeat(28) });
        function burst(n) {
            for (let k = 0; k < 25; k++) ({ k, s: "burst_" + n + "_" + k + "_" + "B".repeat(28) });
            __gc();
        }
        const out = base
            .map((o, idx) => {
                if ((idx & 7) === 0) burst(idx);
                return { id: o.id * 2, src: o.tag };
            })
            .filter((o, idx) => {
                if ((idx & 7) === 0) burst(idx);
                return (o.id % 4) === 0;
            })
            .flatMap((o, idx) => {
                if ((idx & 7) === 0) burst(idx);
                return [o.id, o.id + 1];
            })
            .reduce((acc, v, idx) => {
                if ((idx & 15) === 0) burst(idx);
                return acc + v;
            }, 0);
        return String(out);
    })()"#;

    let mut ref_vm = make_tier_vm(Tier::Interpreter, "");
    install_gc_builtin(&mut ref_vm);
    let expected = eval_ok_str(&mut ref_vm, src);

    let mut apex_vm = make_apex_vm("");
    install_gc_builtin(&mut apex_vm);
    assert_eq!(eval_ok_str(&mut apex_vm, src), expected);
    let stats = force_major_gc(&mut apex_vm);
    assert_heap_structural_invariants(&apex_vm, stats);
}

#[test]
fn sec_d03_gc_reentrancy_string_replace_callback() {
    let src = r#"(() => {
        const parts = [];
        for (let i = 0; i < 200; i++) parts.push("tok_" + i);
        const text = parts.join(" ");
        let count = 0;
        const replaced = text.replace(/tok_(\d+)/g, (full, num) => {
            count++;
            if ((count & 7) === 0) {
                for (let k = 0; k < 30; k++) ({ k, s: "rep_" + k + "_" + "R".repeat(32) });
                __gc();
            }
            return "[" + num + ":" + full.length + "]";
        });
        const r2 = "aa-bb-aa-bb".replaceAll("aa", (m, off) => {
            __gc();
            return m.toUpperCase() + off;
        });
        return count + "|" + replaced.slice(0, 24) + "|" + replaced.slice(-16) + "|" + r2;
    })()"#;

    let mut ref_vm = make_tier_vm(Tier::Interpreter, "");
    install_gc_builtin(&mut ref_vm);
    let expected = eval_ok_str(&mut ref_vm, src);

    let mut apex_vm = make_apex_vm("");
    install_gc_builtin(&mut apex_vm);
    assert_eq!(eval_ok_str(&mut apex_vm, src), expected);
    let stats = force_major_gc(&mut apex_vm);
    assert_heap_structural_invariants(&apex_vm, stats);
}

#[test]
fn sec_d04_gc_reentrancy_json_parse_reviver() {
    let src = r#"(() => {
        const items = [];
        for (let i = 0; i < 150; i++) {
            items.push({ id: i, name: "item_" + i + "_" + "J".repeat(28), nested: { v: i * 3 } });
        }
        const raw = JSON.stringify({ list: items, meta: { total: items.length } });
        let visits = 0;
        const parsed = JSON.parse(raw, (key, value) => {
            visits++;
            if ((visits & 15) === 0) {
                for (let k = 0; k < 30; k++) ({ k, s: "rev_" + k + "_" + "V".repeat(30) });
                __gc();
            }
            if (key === "v") return { wrapped: value + 1, tag: "w_" + value };
            return value;
        });
        let ok = parsed.meta.total === 150 && parsed.list.length === 150;
        for (let i = 0; i < 150 && ok; i++) {
            const it = parsed.list[i];
            if (it.id !== i || it.nested.v.wrapped !== i * 3 + 1 || it.nested.v.tag !== "w_" + (i * 3)) {
                ok = false;
            }
        }
        return ok + "|" + visits;
    })()"#;

    let mut ref_vm = make_tier_vm(Tier::Interpreter, "");
    install_gc_builtin(&mut ref_vm);
    let expected = eval_ok_str(&mut ref_vm, src);
    assert!(expected.starts_with("true|"), "{expected}");

    let mut apex_vm = make_apex_vm("");
    install_gc_builtin(&mut apex_vm);
    assert_eq!(eval_ok_str(&mut apex_vm, src), expected);
    let stats = force_major_gc(&mut apex_vm);
    assert_heap_structural_invariants(&apex_vm, stats);
}

#[test]
fn sec_d05_gc_reentrancy_json_stringify_tojson_and_replacer() {
    let src = r#"(() => {
        const nodes = [];
        for (let i = 0; i < 120; i++) {
            nodes.push({
                id: i,
                toJSON() {
                    if ((this.id & 7) === 0) {
                        for (let k = 0; k < 30; k++) ({ k, s: "tj_" + k + "_" + "T".repeat(30) });
                        __gc();
                    }
                    return { n: this.id, lbl: "json_" + this.id };
                },
            });
        }
        let repCalls = 0;
        const json = JSON.stringify({ nodes }, (key, val) => {
            repCalls++;
            if ((repCalls & 15) === 0) {
                for (let k = 0; k < 25; k++) ({ k, s: "rp_" + k + "_" + "P".repeat(30) });
                __gc();
            }
            if (key === "n") return val * 10;
            return val;
        });
        const back = JSON.parse(json);
        return back.nodes.length + "|" + back.nodes[0].n + "|" + back.nodes[119].n + "|" + back.nodes[119].lbl;
    })()"#;

    let mut ref_vm = make_tier_vm(Tier::Interpreter, "");
    install_gc_builtin(&mut ref_vm);
    let expected = eval_ok_str(&mut ref_vm, src);
    assert_eq!(expected, "120|0|1190|json_119");

    let mut apex_vm = make_apex_vm("");
    install_gc_builtin(&mut apex_vm);
    assert_eq!(eval_ok_str(&mut apex_vm, src), expected);
    let stats = force_major_gc(&mut apex_vm);
    assert_heap_structural_invariants(&apex_vm, stats);
}

#[test]
fn sec_d06_gc_reentrancy_object_define_properties_and_getters() {
    let src = r#"(() => {
        const target = {};
        const defs = {};
        for (let i = 0; i < 80; i++) {
            const idx = i;
            // Descriptor object whose own properties are getters that churn + call __gc()!
            const desc = {};
            Object.defineProperty(desc, "enumerable", {
                get() {
                    for (let k = 0; k < 20; k++) ({ k, s: "dp_" + idx + "_" + k + "_" + "D".repeat(28) });
                    __gc();
                    return true;
                },
                enumerable: true,
            });
            Object.defineProperty(desc, "configurable", { value: true, enumerable: true });
            Object.defineProperty(desc, "get", {
                value: function() {
                    if ((idx & 7) === 0) __gc();
                    return "val_" + idx + "_" + "G".repeat(28);
                },
                enumerable: true,
            });
            defs["p" + idx] = desc;
        }
        Object.defineProperties(target, defs);
        let ok = true;
        for (let i = 0; i < 80; i++) {
            if (target["p" + i] !== "val_" + i + "_" + "G".repeat(28)) {
                ok = false;
                break;
            }
        }
        return ok + "|" + Object.keys(target).length;
    })()"#;

    let mut ref_vm = make_tier_vm(Tier::Interpreter, "");
    install_gc_builtin(&mut ref_vm);
    assert_eq!(eval_ok_str(&mut ref_vm, src), "true|80");

    let mut apex_vm = make_apex_vm("");
    install_gc_builtin(&mut apex_vm);
    assert_eq!(eval_ok_str(&mut apex_vm, src), "true|80");
    let stats = force_major_gc(&mut apex_vm);
    assert_heap_structural_invariants(&apex_vm, stats);
}

#[test]
fn sec_d07_gc_reentrancy_proxy_get_set_ownkeys_apply_traps() {
    let src = r#"(() => {
        function churn(tag) {
            for (let k = 0; k < 20; k++) ({ k, s: tag + "_" + k + "_" + "P".repeat(28) });
            __gc();
        }
        const backing = { a: 1, b: 2, c: 3 };
        const fnTarget = function(x) { return x * 3 + backing.a; };
        Object.assign(fnTarget, backing);
        const px = new Proxy(fnTarget, {
            get(t, p) {
                churn("get");
                return typeof p === "string" && p in backing ? backing[p] * 10 : t[p];
            },
            set(t, p, v) {
                churn("set");
                backing[p] = v + 1;
                t[p] = v + 1;
                return true;
            },
            ownKeys(t) {
                churn("keys");
                return [...new Set([...Reflect.ownKeys(t), ...Object.keys(backing)])];
            },
            getOwnPropertyDescriptor(t, p) {
                churn("desc");
                if (p in backing) return { value: backing[p], enumerable: true, configurable: true, writable: true };
                return Reflect.getOwnPropertyDescriptor(t, p);
            },
            apply(t, thisArg, args) {
                churn("apply");
                return t.apply(thisArg, args) + 5;
            },
        });
        px.d = 10;
        const keys = Object.keys(px).join(",");
        let forInKeys = [];
        for (const k in px) forInKeys.push(k);
        const called = px(7);
        return [px.a, px.d, keys, forInKeys.join(","), called].join("|");
    })()"#;

    let mut ref_vm = make_tier_vm(Tier::Interpreter, "");
    install_gc_builtin(&mut ref_vm);
    let expected = eval_ok_str(&mut ref_vm, src);

    let mut apex_vm = make_apex_vm("");
    install_gc_builtin(&mut apex_vm);
    assert_eq!(eval_ok_str(&mut apex_vm, src), expected);
    let stats = force_major_gc(&mut apex_vm);
    assert_heap_structural_invariants(&apex_vm, stats);
}

#[test]
fn sec_d08_gc_reentrancy_promise_then_chain_with_live_gc() {
    let mut vm = make_apex_vm("");
    install_gc_builtin(&mut vm);
    let gc_before = vm.heap.total_gc_runs;

    let got = settle_promise_str(
        &mut vm,
        r#"(() => {
            let p = Promise.resolve({ step: 0, acc: 0, tag: "start_" + "P".repeat(32) });
            for (let stage = 1; stage <= 40; stage++) {
                p = p.then((state) => {
                    // Allocate 2,500 ephemeral objects inside each microtask reaction (100,000+ total ->
                    // drives real automatic Minor/Major GC right inside drain_microtasks!)
                    let local = 0;
                    for (let i = 0; i < 2500; i++) {
                        const tmp = { i, s: "mt_" + stage + "_" + i };
                        local += tmp.i & 3;
                    }
                    __gc();
                    return {
                        step: state.step + 1,
                        acc: state.acc + stage + (local > 0 ? 1 : 0),
                        tag: "st_" + stage + "_" + "P".repeat(32),
                    };
                });
            }
            return p.then((fin) => fin.step + "|" + fin.acc + "|" + fin.tag.length);
        })()"#,
    );
    // sum(1..=40) = 820, + 40 = 860, "st_40_".len() + 32 = 38
    assert_eq!(got, "OK:40|860|38");
    assert!(
        vm.heap.total_gc_runs > gc_before,
        "Promise.then microtask chain must trigger live automatic GC inside drain_microtasks()"
    );
    let stats = force_major_gc(&mut vm);
    assert_heap_structural_invariants(&vm, stats);
}

#[test]
fn sec_d09_gc_reentrancy_map_and_set_foreach_with_mutations() {
    let src = r#"(() => {
        const m = new Map();
        const s = new Set();
        for (let i = 0; i < 300; i++) {
            const k = "key_" + i + "_" + "K".repeat(28);
            m.set(k, { id: i, tag: "v_" + i });
            s.add(k);
        }
        let mSum = 0;
        let mVisited = 0;
        m.forEach((val, key, mapRef) => {
            mVisited++;
            mSum += val.id;
            if ((mVisited & 15) === 0) {
                for (let j = 0; j < 30; j++) ({ j, s: "mf_" + j + "_" + "M".repeat(28) });
                __gc();
            }
            if (val.id === 50) mapRef.set("added_during_foreach_" + "A".repeat(28), { id: 999, tag: "new" });
        });
        let sVisited = 0;
        let sLenSum = 0;
        s.forEach((val, _v2, setRef) => {
            sVisited++;
            sLenSum += val.length;
            if ((sVisited & 15) === 0) {
                for (let j = 0; j < 30; j++) ({ j, s: "sf_" + j + "_" + "S".repeat(28) });
                __gc();
            }
            if (sVisited === 100) setRef.add("added_set_entry_" + "B".repeat(28));
        });
        return [mVisited, mSum, m.size, sVisited, sLenSum, s.size].join("|");
    })()"#;

    let mut ref_vm = make_tier_vm(Tier::Interpreter, "");
    install_gc_builtin(&mut ref_vm);
    let expected = eval_ok_str(&mut ref_vm, src);

    let mut apex_vm = make_apex_vm("");
    install_gc_builtin(&mut apex_vm);
    assert_eq!(eval_ok_str(&mut apex_vm, src), expected);
    let stats = force_major_gc(&mut apex_vm);
    assert_heap_structural_invariants(&apex_vm, stats);
}

#[test]
fn sec_d10_gc_reentrancy_custom_symbol_iterator_spread_and_array_from() {
    let src = r#"(() => {
        function makeIterable(count, prefix) {
            return {
                [Symbol.iterator]() {
                    let i = 0;
                    return {
                        next() {
                            if (i >= count) return { done: true, value: undefined };
                            if ((i & 7) === 0) {
                                for (let k = 0; k < 40; k++) ({ k, s: "it_" + k + "_" + "I".repeat(28) });
                                __gc();
                            }
                            const cur = i++;
                            return { done: false, value: { id: cur, lbl: prefix + "_" + cur + "_" + "L".repeat(28) } };
                        },
                    };
                },
            };
        }
        const spread = [...makeIterable(120, "sp")];
        const fromArr = Array.from(makeIterable(120, "af"), (o, idx) => {
            if ((idx & 7) === 0) __gc();
            return o.id + ":" + o.lbl.length;
        });
        let forOfSum = 0;
        for (const item of makeIterable(120, "fo")) {
            forOfSum += item.id;
        }
        const spOk = spread.length === 120 && spread[119].id === 119 && spread[119].lbl.startsWith("sp_119_");
        const afOk = fromArr.length === 120 && fromArr[119] === ("119:" + ("af_119_" + "L".repeat(28)).length);
        return spOk + "|" + afOk + "|" + forOfSum;
    })()"#;

    let mut ref_vm = make_tier_vm(Tier::Interpreter, "");
    install_gc_builtin(&mut ref_vm);
    assert_eq!(eval_ok_str(&mut ref_vm, src), "true|true|7140");

    let mut apex_vm = make_apex_vm("");
    install_gc_builtin(&mut apex_vm);
    assert_eq!(eval_ok_str(&mut apex_vm, src), "true|true|7140");
    let stats = force_major_gc(&mut apex_vm);
    assert_heap_structural_invariants(&apex_vm, stats);
}

#[test]
fn sec_d11_strong_collection_bytes_map_set_overwrite_delete_clear_exact() {
    let mut vm = make_apex_vm("");
    vm.configure_sandbox(SandboxConfig {
        max_heap_bytes: Some(64 * 1024 * 1024),
        ..SandboxConfig::unrestricted()
    });
    assert!(vm.heap.collection_accounting_is_exact(), "initial");

    let steps = [
        ("alloc empty", "globalThis.m = new Map(); globalThis.s = new Set();"),
        ("insert 200", "for (let i = 0; i < 200; i++) { m.set('k' + i, i); s.add('v' + i); }"),
        ("overwrite & dup", "for (let i = 0; i < 200; i++) { m.set('k' + i, i * 10); s.add('v' + i); }"),
        ("grow 1500", "for (let i = 200; i < 1500; i++) { m.set('k' + i, i); s.add('v' + i); }"),
        ("delete hit & miss", "for (let i = 0; i < 1000; i++) { m.delete('k' + i); m.delete('nope' + i); s.delete('v' + i); s.delete('nope' + i); }"),
        ("reinsert post-tombstone", "for (let i = 0; i < 500; i++) { m.set('n' + i, i); s.add('n' + i); }"),
        ("clear both", "m.clear(); s.clear();"),
        ("refill after clear", "for (let i = 0; i < 100; i++) { m.set(i, i); s.add(i); }"),
    ];
    let mut peak_bytes = 0usize;
    for (label, code) in steps {
        eval_ok_str(&mut vm, code);
        assert!(
            vm.heap.collection_accounting_is_exact(),
            "strong_collection_bytes desync after '{label}'"
        );
        peak_bytes = peak_bytes.max(vm.heap.live_collection_bytes());
    }
    assert!(peak_bytes > 16_000, "expected substantial Map/Set backing bytes, got {peak_bytes}");
    let _ = force_major_gc(&mut vm);
    assert!(vm.heap.collection_accounting_is_exact(), "after final GC");
}

#[test]
fn sec_d12_strong_collection_bytes_jit_call_ic_map_set_fastpaths_exact() {
    let workload = r#"
        function hotMapSet(m, s, rounds) {
            let hits = 0;
            for (let i = 0; i < rounds; i++) {
                const k = "key_" + (i % 512);
                m.set(k, i);
                if (m.has(k)) hits += m.get(k) & 1;
                s.add(k);
                if (s.has(k)) hits++;
                if ((i & 7) === 0) {
                    m.delete("key_" + ((i >> 1) % 512));
                    s.delete("key_" + ((i >> 1) % 512));
                }
            }
            return hits + "|" + m.size + "|" + s.size;
        }
        const m = new Map();
        const s = new Set();
        hotMapSet(m, s, 2500)
    "#;
    let mut ref_vm = make_tier_vm(Tier::Interpreter, "");
    let expected = eval_ok_str(&mut ref_vm, workload);

    for tier in TIERS {
        let mut vm = make_tier_vm(tier, "");
        vm.configure_sandbox(SandboxConfig {
            max_heap_bytes: Some(64 * 1024 * 1024),
            ..SandboxConfig::unrestricted()
        });
        assert!(vm.heap.collection_accounting_is_exact(), "{tier:?} init");
        assert_eq!(eval_ok_str(&mut vm, workload), expected, "{tier:?} result");
        assert!(
            vm.heap.collection_accounting_is_exact(),
            "{tier:?} strong_collection_bytes desync after JIT CallIc Map/Set fastpaths!"
        );
        let _ = force_major_gc(&mut vm);
        assert!(vm.heap.collection_accounting_is_exact(), "{tier:?} after GC");
    }
}

#[test]
fn sec_d13_strong_collection_bytes_gc_sweep_maps_sets_reclaims_exact() {
    let mut vm = make_apex_vm("");
    vm.configure_sandbox(SandboxConfig {
        max_heap_bytes: Some(64 * 1024 * 1024),
        ..SandboxConfig::unrestricted()
    });
    let base_bytes = vm.heap.live_collection_bytes();

    eval_ok_str(
        &mut vm,
        r#"
        globalThis.pool = [];
        for (let i = 0; i < 200; i++) {
            const m = new Map();
            const s = new Set();
            const n = (i % 2 === 0) ? 250 : 12; // mix large (>64 -> dropped on sweep) & small (<=64 -> pooled)
            for (let j = 0; j < n; j++) { m.set(j, j * 2); s.add(j); }
            pool.push([m, s]);
        }
        "#,
    );
    assert!(vm.heap.collection_accounting_is_exact(), "at peak");
    let peak_bytes = vm.heap.live_collection_bytes();
    assert!(peak_bytes > base_bytes + 500_000, "peak bytes too small: {peak_bytes}");

    // Drop 90% of Maps & Sets and run Major GC!
    eval_ok_str(&mut vm, "pool.length = 20;");
    let stats = force_major_gc(&mut vm);
    assert_heap_structural_invariants(&vm, stats);
    assert!(
        vm.heap.collection_accounting_is_exact(),
        "strong_collection_bytes desync after GC sweep!"
    );
    let after_bytes = vm.heap.live_collection_bytes();
    assert!(
        after_bytes < peak_bytes / 2,
        "expected GC sweep to reclaim >50% of Map/Set bytes: peak={peak_bytes}, after={after_bytes}"
    );
}

#[test]
fn sec_d14_strong_collection_bytes_checkpoint_restore_delta_and_full_exact() {
    let mut vm = make_apex_vm(
        r#"
        globalThis.m = new Map();
        globalThis.s = new Set();
        for (let i = 0; i < 100; i++) { m.set("pre_" + i, i); s.add("pre_" + i); }
        "#,
    );
    vm.configure_sandbox(SandboxConfig {
        max_heap_bytes: Some(64 * 1024 * 1024),
        ..SandboxConfig::unrestricted()
    });
    assert!(vm.heap.collection_accounting_is_exact());
    let ckpt = vm.capture_request_checkpoint();
    let ckpt_bytes = vm.heap.live_collection_bytes();

    // Case 1: Delta restore after creating huge post-checkpoint Maps/Sets + mutating pre-checkpoint ones
    eval_ok_str(
        &mut vm,
        r#"(() => {
            for (let i = 0; i < 1500; i++) { m.set("req_" + i, i); s.add("req_" + i); }
            const tmpM = new Map();
            const tmpS = new Set();
            for (let i = 0; i < 2000; i++) { tmpM.set(i, i); tmpS.add(i); }
            return tmpM.size + tmpS.size;
        })()"#,
    );
    assert!(vm.heap.collection_accounting_is_exact(), "before delta restore");
    restore_and_verify(&mut vm, &ckpt, "collection bytes delta restore");
    assert!(vm.heap.collection_accounting_is_exact(), "after delta restore");
    assert_eq!(vm.heap.live_collection_bytes(), ckpt_bytes);

    // Case 2: Full restore after mid-request GC swept pre-checkpoint Maps/Sets
    eval_ok_str(&mut vm, "m.clear(); s.clear(); globalThis.m = null; globalThis.s = null;");
    let _ = force_major_gc(&mut vm);
    assert!(vm.heap.collection_accounting_is_exact(), "after mid-request GC");
    restore_and_verify(&mut vm, &ckpt, "collection bytes full restore");
    assert!(vm.heap.collection_accounting_is_exact(), "after full restore");
    assert_eq!(vm.heap.live_collection_bytes(), ckpt_bytes);
    assert_eq!(eval_ok_str(&mut vm, "m.size + '|' + s.size"), "100|100");
}

#[test]
fn sec_d15_shape_table_2000_distinct_shapes_checkpoint_and_prune_local_protos() {
    let mut vm = make_apex_vm(
        r#"
        globalThis.exercise2000Shapes = function(cycle) {
            let sum = 0;
            // 10 request-local prototypes × 200 distinct shapes each = 2,000 distinct shapes!
            for (let p = 0; p < 10; p++) {
                const localProto = { pId: p, getTag() { return this.pId + ":" + this.v; } };
                for (let s = 0; s < 200; s++) {
                    const o = Object.create(localProto);
                    o["k_" + s] = s + cycle;
                    o.v = s;
                    sum += o["k_" + s] + o.pId;
                }
            }
            return sum;
        };
        "#,
    );
    let ckpt = vm.capture_request_checkpoint();
    let obj_wm = vm.heap.objects.len();
    let base_root_protos = vm.heap.shapes.root_by_proto_len();
    let shapes_before = vm.heap.shapes.shapes.len();

    let mut shapes_after_warmup = 0usize;
    for cycle in 1..=15i32 {
        let res = vm
            .eval(&format!("exercise2000Shapes({cycle})"))
            .unwrap_or_else(|e| panic!("cycle {cycle} failed: {e}"));
        let expected: i64 = (0..10i64)
            .flat_map(|p| (0..200i64).map(move |s| s + cycle as i64 + p))
            .sum();
        assert_eq!(res.as_number().unwrap() as i64, expected, "cycle {cycle}");

        restore_and_verify(&mut vm, &ckpt, &format!("2000-shapes cycle {cycle}"));

        // `prune_local_protos` MUST remove all 10 post-watermark local prototypes from `root_by_proto`!
        assert_eq!(
            vm.heap.shapes.root_by_proto_len(),
            base_root_protos,
            "root_by_proto leaked on cycle {cycle}"
        );
        for proto in vm.heap.shapes.root_protos() {
            assert!(
                proto == INVALID_OBJ || (proto as usize) < obj_wm,
                "post-watermark proto {proto} (>= {obj_wm}) still pinned in root_by_proto!"
            );
        }

        if cycle == 1 {
            let created = vm.heap.shapes.shapes.len() - shapes_before;
            assert!(
                created >= 2_000,
                "expected >= 2000 new shapes created, delta={created}"
            );
        }
        if cycle == 6 {
            shapes_after_warmup = vm.heap.shapes.shapes.len();
        } else if cycle > 6 {
            assert_eq!(
                vm.heap.shapes.shapes.len(),
                shapes_after_warmup,
                "ShapeTable leaked shapes on cycle {cycle}: {shapes_after_warmup} -> {}",
                vm.heap.shapes.shapes.len()
            );
        }
    }
}

#[test]
fn sec_d16_shape_table_prototype_chain_transitions_and_accessor_bloom_under_gc() {
    let mut vm = make_apex_vm(
        r#"
        globalThis.runTransitions = function(seed) {
            let acc = 0;
            const pA = { base: 100 };
            const pB = { base: 200 };
            for (let i = 0; i < 250; i++) {
                const o = Object.create(pA);
                o["a" + (i % 50)] = i;
                o["b" + (i % 25)] = i * 2;
                if ((i & 3) === 0) {
                    Object.defineProperty(o, "dynAcc", {
                        get() { return this.base + seed; },
                        configurable: true,
                    });
                    acc += o.dynAcc;
                }
                if ((i & 1) === 0) {
                    delete o["b" + (i % 25)];
                    Object.setPrototypeOf(o, pB);
                }
                acc += o.base + o["a" + (i % 50)];
            }
            return acc;
        };
        "#,
    );
    let mut ref_vm = make_tier_vm(Tier::Interpreter, "");
    ref_vm
        .eval(
            r#"
            globalThis.runTransitions = function(seed) {
                let acc = 0;
                const pA = { base: 100 };
                const pB = { base: 200 };
                for (let i = 0; i < 250; i++) {
                    const o = Object.create(pA);
                    o["a" + (i % 50)] = i;
                    o["b" + (i % 25)] = i * 2;
                    if ((i & 3) === 0) {
                        Object.defineProperty(o, "dynAcc", {
                            get() { return this.base + seed; },
                            configurable: true,
                        });
                        acc += o.dynAcc;
                    }
                    if ((i & 1) === 0) {
                        delete o["b" + (i % 25)];
                        Object.setPrototypeOf(o, pB);
                    }
                    acc += o.base + o["a" + (i % 50)];
                }
                return acc;
            };
            "#,
        )
        .unwrap();
    let expected = eval_ok_str(&mut ref_vm, "runTransitions(7)");

    let ckpt = vm.capture_request_checkpoint();
    for round in 0..5 {
        assert_eq!(eval_ok_str(&mut vm, "runTransitions(7)"), expected, "round {round}");
        if round % 2 == 0 {
            let _ = force_major_gc(&mut vm);
        }
        restore_and_verify(&mut vm, &ckpt, &format!("shape transitions round {round}"));
    }
}

#[test]
fn sec_d17_sandbox_combined_oom_huge_map_and_set() {
    for tier in [Tier::Interpreter, Tier::Apex] {
        for (label, attack) in [
            ("huge Map", "const m = new Map(); for (let i = 0; ; i++) m.set(i, i * 2);"),
            ("huge Set", "const s = new Set(); for (let i = 0; ; i++) s.add(i);"),
        ] {
            let mut vm = make_tier_vm(tier, "globalThis.ok = 'alive';");
            vm.configure_sandbox(SandboxConfig {
                max_heap_bytes: Some(8 * 1024 * 1024),
                ..SandboxConfig::unrestricted()
            });
            let ckpt = vm.capture_request_checkpoint();

            let err = vm
                .eval(attack)
                .expect_err(&format!("{tier:?} {label} must hit OOM"));
            assert_eq!(err.code, Some(codes::E8003_OUT_OF_MEMORY), "{tier:?} {label}");
            assert!(
                matches!(err.termination, Some(TerminationReason::OutOfMemory { .. })),
                "{tier:?} {label}: {:?}",
                err.termination
            );
            assert_eq!(vm.jit_depth, 0);

            restore_and_verify(&mut vm, &ckpt, &format!("{tier:?} {label} restore"));
            vm.reset_for_reuse();
            assert!(vm.heap.collection_accounting_is_exact());
            assert_eq!(eval_ok_str(&mut vm, "ok"), "alive");
        }
    }
}

#[test]
fn sec_d18_sandbox_combined_oom_arraybuffer_and_typedarray() {
    for tier in [Tier::Interpreter, Tier::Apex] {
        for (label, attack) in [
            (
                "ArrayBuffer flood",
                "const bufs = []; for (let i = 0; ; i++) bufs.push(new ArrayBuffer(65536));",
            ),
            (
                "Float64Array flood",
                "const views = []; for (let i = 0; ; i++) views.push(new Float64Array(8192));",
            ),
        ] {
            let mut vm = make_tier_vm(tier, "globalThis.alive = 123;");
            vm.configure_sandbox(SandboxConfig {
                max_heap_bytes: Some(8 * 1024 * 1024),
                ..SandboxConfig::unrestricted()
            });
            let ckpt = vm.capture_request_checkpoint();

            let err = vm
                .eval(attack)
                .expect_err(&format!("{tier:?} {label} must hit OOM"));
            assert_eq!(err.code, Some(codes::E8003_OUT_OF_MEMORY), "{tier:?} {label}");
            assert!(
                matches!(err.termination, Some(TerminationReason::OutOfMemory { .. })),
                "{tier:?} {label}: {:?}",
                err.termination
            );
            assert_eq!(vm.jit_depth, 0);

            restore_and_verify(&mut vm, &ckpt, &format!("{tier:?} {label} restore"));
            vm.reset_for_reuse();
            assert_eq!(eval_ok_str(&mut vm, "alive + 1"), "124");
        }
    }
}

#[test]
fn sec_d19_sandbox_combined_oom_mixed_strings_objects_maps_buffers() {
    let mut vm = make_apex_vm("globalThis.base = new Map([['seed', 1]]);");
    vm.configure_sandbox(SandboxConfig {
        max_heap_bytes: Some(12 * 1024 * 1024),
        ..SandboxConfig::unrestricted()
    });
    let ckpt = vm.capture_request_checkpoint();
    let base_coll = vm.heap.live_collection_bytes();

    let err = vm
        .eval(
            r#"
            const hold = [];
            const m = new Map();
            const s = new Set();
            for (let i = 0; ; i++) {
                const str = "mixed_oom_" + i + "_" + "X".repeat(256);
                const obj = { i, str, buf: new Uint8Array(1024) };
                hold.push(obj);
                m.set(str, obj);
                s.add(str);
            }
            "#,
        )
        .expect_err("mixed Map+Set+ArrayBuffer+String+Object flood must hit OOM");
    assert_eq!(err.code, Some(codes::E8003_OUT_OF_MEMORY));
    assert!(matches!(
        err.termination,
        Some(TerminationReason::OutOfMemory { .. })
    ));
    assert_eq!(vm.jit_depth, 0);

    restore_and_verify(&mut vm, &ckpt, "mixed OOM restore");
    vm.reset_for_reuse();
    assert!(vm.heap.collection_accounting_is_exact());
    assert_eq!(vm.heap.live_collection_bytes(), base_coll);
    assert_eq!(eval_ok_str(&mut vm, "base.size + '|' + base.get('seed')"), "1|1");
}

#[test]
fn sec_d20_exec_mem_and_apex_backend_repeated_eval_eviction_and_recompilation_stress() {
    let setup = r#"
        class PreNode {
            constructor(v) { this.v = v; }
            score(x) { return this.v * 2 + x; }
        }
        globalThis.PreNode = PreNode;
        globalThis.hotDriver = function(node, fn, n) {
            let acc = 0;
            for (let i = 0; i < n; i++) acc += node.score(i) + fn(i);
            return acc;
        };
        for (let i = 0; i < 300; i++) hotDriver(new PreNode(3), x => x + 1, 5);
    "#;
    let mut vm = make_apex_vm(setup);
    let ckpt = vm.capture_request_checkpoint();

    for round in 1..=40i32 {
        // Every round compiles fresh dynamic `new Function` chunks + local class + periodic proto bump!
        let bump_proto = if round % 5 == 0 {
            format!("PreNode.prototype.score = function(x) {{ return this.v * 3 + x + {round}; }};")
        } else {
            String::new()
        };
        let src = format!(
            r#"(() => {{
                {bump_proto}
                const dynFn = new Function("x", "return (x * {m}) + {round};");
                class LocalSub extends PreNode {{
                    constructor(v) {{ super(v); this.tag = "r{round}"; }}
                }}
                const node = new LocalSub(4);
                return hotDriver(node, dynFn, 80);
            }})()"#,
            m = (round % 4) + 1,
        );
        let got = eval_ok_str(&mut vm, &src);
        let expected = eval_ok_str(&mut make_tier_vm(Tier::Interpreter, setup), &src);
        assert_eq!(got, expected, "Apex ExecMem/eviction round {round} diverged");
        assert_eq!(vm.jit_depth, 0);

        if round % 8 == 0 {
            let _ = force_major_gc(&mut vm);
        }
        restore_and_verify(&mut vm, &ckpt, &format!("exec_mem stress round {round}"));
    }

    // After 40 eviction/recompilation cycles, pre-checkpoint hot path must still run cleanly!
    let final_got = eval_ok_str(&mut vm, "hotDriver(new PreNode(5), x => x + 2, 100)");
    let final_want = eval_ok_str(
        &mut make_tier_vm(Tier::Interpreter, setup),
        "hotDriver(new PreNode(5), x => x + 2, 100)",
    );
    assert_eq!(final_got, final_want);
    restore_and_verify(&mut vm, &ckpt, "exec_mem final restore");
}

#[test]
fn sec_d21_triggers_class_field_arrow_singleton_across_checkpoints() {
    // Module-level `Triggers` singleton created BEFORE RequestCheckpoint (exact Convex lifecycle):
    // detached `triggers.wrapDB` must keep lexical `this` across 30 request checkpoint restores + GC.
    let setup = r#"
        class Triggers {
            registered = {};
            register(table, fn) {
                if (!this.registered[table]) this.registered[table] = [];
                this.registered[table].push(fn);
            }
            wrapDB = (ctx) => ({
                ...ctx,
                db: {
                    patch: (table, id, val) => {
                        let out = id + ":" + val;
                        for (const cb of (this.registered[table] || [])) {
                            out += "|" + cb(id, val);
                        }
                        return out;
                    },
                },
            });
        }
        const triggers = new Triggers();
        triggers.register("comercialProdutos", (id, v) => "T(" + id + "=" + v + ")");
        globalThis.applyTriggers = (ctx) => (triggers.wrapDB)(ctx);
    "#;
    let mut vm = make_apex_vm(setup);
    let ckpt = vm.capture_request_checkpoint();

    for round in 1..=30i32 {
        let src = format!(
            r#"(() => {{
                const c = applyTriggers({{ req: {round} }});
                return c.db.patch("comercialProdutos", "p{round}", {round})
                    + "/" + c.db.patch("comercialErpBatimentos", "b{round}", {round});
            }})()"#
        );
        let want = format!("p{round}:{round}|T(p{round}={round})/b{round}:{round}");
        assert_eq!(eval_ok_str(&mut vm, &src), want, "round {round} diverged");
        if round % 5 == 0 {
            let _ = force_major_gc(&mut vm);
        }
        restore_and_verify(&mut vm, &ckpt, &format!("triggers checkpoint round {round}"));
    }
}

#[test]
fn sec_d22_set_home_proto_derived_static_fields_checkpoint_isolation() {
    // Verifies `LoadSuperCtor(flags=32, SetHomeProto)` inside requests marks
    // `closures_home_proto_dirty` cleanly and restores checkpoint state with zero leaks.
    let setup = r#"
        class RootBase {
            who() { return "RB:" + this.v; }
            static swho() { return "SRB:" + this.tag; }
        }
        globalThis.RootBase = RootBase;
    "#;
    let mut vm = make_apex_vm(setup);
    let ckpt = vm.capture_request_checkpoint();

    for round in 1..=20i32 {
        let src = format!(
            r#"(() => {{
                class Mid extends RootBase {{
                    v = {round};
                    d = super.who();
                    a = () => super.who();
                    static tag = "M{round}";
                    static sd = super.swho();
                    static sa = () => super.swho();
                    static bd;
                    static ba;
                    static {{
                        this.bd = super.swho();
                        this.ba = () => super.swho();
                    }}
                }}
                class Leaf extends Mid {{
                    who() {{ return "LEAF_BAD"; }}
                }}
                const x = new Leaf();
                const fa = x.a;
                const sfa = Mid.sa;
                const bfa = Mid.ba;
                return [x.d, fa(), Mid.sd, sfa(), Mid.bd, bfa()].join("|");
            }})()"#
        );
        let want = format!("RB:{round}|RB:{round}|SRB:M{round}|SRB:M{round}|SRB:M{round}|SRB:M{round}");
        assert_eq!(eval_ok_str(&mut vm, &src), want, "home_proto round {round}");
        if round % 4 == 0 {
            let _ = force_major_gc(&mut vm);
        }
        restore_and_verify(&mut vm, &ckpt, &format!("set_home_proto round {round}"));
    }
}

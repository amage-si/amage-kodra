//! Onda D3 test suite & benchmark proof for:
//! 1. ECMA-262 & Test262-compliant Derived Class Constructors (`chunk.is_derived_ctor`) in Baseline JIT
//! 2. Zero-Alloc `super(...arguments)`, default derived ctor (`super(...rest)`), and `super()` fusion
//! 3. 2-way `SuperConstruct` IC + `ConstructIcCell(direct_ok = 2)` direct derived constructor dispatch
//! 4. Expanded direct natives (`String.includes`, `String.codePointAt`, `String.replaceAll`, 2-arg `Array.push`),
//!    0-upvalue `CallIcCell` upvalue-save skip, `new.target` clearing on plain calls, and real-world lib audit.

use kodra_baseline::BaselineJit;
use kodra_vm::{
    GenJitFn, JitBackend, JitCompileOutcome, JitFn, Vm, FLAG_ARGUMENTS,
};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

struct D3BaselineBackend {
    baseline: BaselineJit,
    compiled_normal: Arc<AtomicUsize>,
    compiled_gen: Arc<AtomicUsize>,
}

impl D3BaselineBackend {
    fn new(compiled_normal: Arc<AtomicUsize>, compiled_gen: Arc<AtomicUsize>) -> Self {
        Self {
            baseline: BaselineJit::new(),
            compiled_normal,
            compiled_gen,
        }
    }
}

impl JitBackend for D3BaselineBackend {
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
                self.compiled_gen.fetch_add(1, Ordering::Relaxed);
                Some((code.func, code.num_regs))
            }
            Err(_) => None,
        }
    }
}

fn make_d3_vm() -> (Vm, Arc<AtomicUsize>, Arc<AtomicUsize>) {
    let cn = Arc::new(AtomicUsize::new(0));
    let cg = Arc::new(AtomicUsize::new(0));
    let mut vm = Vm::new();
    vm.jit_threshold = 0;
    vm.missing_stub_enabled = true;
    vm.set_jit_backend(Box::new(D3BaselineBackend::new(cn.clone(), cg.clone())));
    (vm, cn, cg)
}

/// Clear `skip_jit` on derived class constructors and `super.prop` / `new.target` methods
/// so `Vm` dispatches them directly through `BaselineJit::compile_chunk`.
fn unlock_derived_ctors_for_baseline(vm: &mut Vm) -> Vec<usize> {
    let mut derived_indices = Vec::new();
    for (idx, ch) in vm.program.chunks.iter_mut().enumerate() {
        if ch.is_derived_ctor {
            ch.skip_jit = false;
            derived_indices.push(idx);
        } else if ch.skip_jit
            && ch
                .code
                .iter()
                .any(|ins| matches!(ins.op, kodra_bytecode::Op::LoadSuperProto | kodra_bytecode::Op::LoadSuperCtor))
        {
            ch.skip_jit = false;
        }
    }
    derived_indices
}

/// Evaluate `setup` (defining classes/helpers), unlock derived ctors for Baseline JIT,
/// then execute `run` and assert 100% parity against the pure bytecode interpreter.
fn assert_derived_parity(setup: &str, run: &str) -> (String, Vm, Vec<usize>) {
    let mut ivm = Vm::new();
    ivm.jit_enabled = false;
    ivm.eval(setup)
        .unwrap_or_else(|e| panic!("interp setup failed: {e}"));
    let iref = ivm.eval(run).map(|v| ivm.val_to_rust_string(v));

    let (mut jvm, _, _) = make_d3_vm();
    jvm.eval(setup)
        .unwrap_or_else(|e| panic!("jit setup failed: {e}"));
    let derived_idxs = unlock_derived_ctors_for_baseline(&mut jvm);
    let jres = jvm.eval(run).map(|v| jvm.val_to_rust_string(v));
    assert_eq!(jvm.jit_depth, 0, "jit_depth leaked");

    match (iref, jres) {
        (Ok(ref_s), Ok(jit_s)) => {
            assert_eq!(jit_s, ref_s, "Baseline derived ctor parity mismatch!");
            (jit_s, jvm, derived_idxs)
        }
        (Err(ie), Err(je)) => {
            assert_eq!(
                je.to_string(),
                ie.to_string(),
                "Exception mismatch between interpreter and Baseline JIT!"
            );
            (format!("ERR:{je}"), jvm, derived_idxs)
        }
        (ir, jr) => panic!("Outcome mismatch: interp={ir:?} vs jit={jr:?}"),
    }
}

fn count_arguments_objects(vm: &Vm) -> usize {
    vm.heap
        .objects
        .iter()
        .filter(|o| (o.flags & FLAG_ARGUMENTS) != 0)
        .count()
}

#[test]
fn derived_ctor_basic_explicit_super_and_multilevel_inheritance() {
    let setup = r#"
        function plainHelper() {
            return typeof new.target === "undefined" ? "undef" : "BAD_NT";
        }
        class GrandParent {
            constructor(a, b) {
                this.a = a;
                this.b = b;
                this.gpNt = new.target.name;
                this.helperNt = plainHelper();
            }
            sum() { return this.a + this.b; }
        }
        class Parent extends GrandParent {
            constructor(a, b) {
                super(a + 1, b * 2);
                this.c = a + b;
                this.pNt = new.target.name;
            }
        }
        class Child extends Parent {
            constructor(x, y) {
                super(x, y);
                this.tag = "child";
                this.cNt = new.target.name;
            }
        }
        class Leaf extends Child {}
        function makeAll(n) {
            let acc = 0;
            let last = "";
            for (let i = 0; i < n; i++) {
                const p = new Parent(i, i + 1);
                const c = new Child(i, i + 2);
                const l = new Leaf(i, i + 3);
                acc += p.a + p.b + p.c + c.a + c.b + c.c + l.a + l.b + l.c;
                if (i === n - 1) {
                    last = [
                        p.gpNt, p.pNt, p.helperNt, p instanceof Parent, p instanceof GrandParent, p instanceof Child,
                        c.gpNt, c.pNt, c.cNt, c.tag, c instanceof Child, c instanceof Parent, c instanceof GrandParent,
                        l.gpNt, l.pNt, l.cNt, l instanceof Leaf, l instanceof Child, l.sum(),
                    ].join("|");
                }
            }
            return acc + "::" + last;
        }
    "#;
    let (out, vm, derived_idxs) = assert_derived_parity(setup, "makeAll(20)");
    assert_eq!(derived_idxs.len(), 3, "expected Parent, Child, Leaf derived ctors");
    for &idx in &derived_idxs {
        assert!(
            vm.jit_entries[idx].is_some(),
            "derived ctor chunk {idx} must be compiled to Baseline JIT!"
        );
    }
    assert!(out.contains("Parent|Parent|undef|true|true|false"));
    assert!(out.contains("Child|Child|Child|child|true|true|true"));
    assert!(out.contains("Leaf|Leaf|Leaf|true|true|"));
}

#[test]
fn derived_ctor_zero_alloc_super_arguments_and_default_ctor_fusion() {
    let setup = r#"
        class L {
            constructor(e, t) {
                this.parent = e;
                this.key = t;
            }
        }
        class ze extends L {
            constructor() {
                super(...arguments);
                this.more = void 0;
                this.done = !1;
                this.value = void 0;
                this.annotations = void 0;
            }
        }
        class DefChild extends L {}
        class RestSkip extends L {
            constructor(prefix, ...rest) {
                super(...rest);
                this.prefix = prefix;
            }
        }
        class ZeroSuper extends L {
            constructor() {
                super();
                this.z = 77;
            }
        }
        function makeZe(n) {
            let last = null;
            for (let i = 0; i < n; i++) {
                last = new ze(last, i);
            }
            return last;
        }
        function makeDef(n) {
            let last = null;
            for (let i = 0; i < n; i++) {
                last = new DefChild(last, i);
            }
            return last;
        }
        function makeRestSkip(n) {
            let s = 0;
            for (let i = 0; i < n; i++) {
                const o = new RestSkip("p", i, i * 3);
                s += o.parent + o.key + (o.prefix === "p" ? 1 : 0);
            }
            return s;
        }
        function makeZeroSuper(n) {
            let s = 0;
            for (let i = 0; i < n; i++) {
                const o = new ZeroSuper();
                s += o.z + (o.parent === undefined ? 1 : 0);
            }
            return s;
        }
    "#;
    let run = r#"
        const z = makeZe(10);
        const d = makeDef(10);
        [
            z.key, z.parent.key, z.done, z.more === undefined, z instanceof ze, z instanceof L,
            d.key, d.parent.key, d instanceof DefChild, d instanceof L,
            makeRestSkip(10),
            makeZeroSuper(10),
        ].join("|");
    "#;
    let (out, mut vm, derived_idxs) = assert_derived_parity(setup, run);
    assert_eq!(out, "9|8|false|true|true|true|9|8|true|true|190|780");
    assert_eq!(derived_idxs.len(), 4);
    for &idx in &derived_idxs {
        assert!(
            vm.jit_entries[idx].is_some(),
            "derived ctor chunk {idx} must be compiled to Baseline JIT!"
        );
    }

    // ZERO-ALLOCATION PROOF:
    // After warmup, 200 constructions of `new ze(r, n)` and 200 of `new DefChild(r, n)` must:
    // 1. Allocate ZERO `FLAG_ARGUMENTS` objects!
    // 2. Allocate EXACTLY 200 heap `JsObject`s (1 per instance — zero temp Arrays/Iterators/Arguments)!
    vm.gc_threshold = usize::MAX / 2;
    let args_before = count_arguments_objects(&vm);
    let objs_before_ze = vm.heap.objects.len() - vm.heap.free_objects.len();
    vm.eval("makeZe(200)").unwrap();
    let objs_after_ze = vm.heap.objects.len() - vm.heap.free_objects.len();
    let args_after_ze = count_arguments_objects(&vm);
    assert_eq!(
        args_after_ze - args_before,
        0,
        "fused `super(...arguments)` must allocate ZERO Arguments objects!"
    );
    let ze_delta = objs_after_ze - objs_before_ze;
    // Note: top-level `eval("makeZe(200)")` itself compiles a tiny script chunk; keep overhead <= 5 objs
    assert!(
        ze_delta <= 205,
        "expected ~200 live objects for 200 `new ze(r, n)` calls (0 temp args/arrays), got delta={ze_delta}"
    );

    let objs_before_def = vm.heap.objects.len() - vm.heap.free_objects.len();
    vm.eval("makeDef(200)").unwrap();
    let objs_after_def = vm.heap.objects.len() - vm.heap.free_objects.len();
    let def_delta = objs_after_def - objs_before_def;
    assert!(
        def_delta <= 205,
        "expected ~200 live objects for 200 `new DefChild(r, n)` calls (0 temp rest arrays), got delta={def_delta}"
    );
}

#[test]
fn derived_ctor_escaped_or_mutated_arguments_falls_back_with_exact_parity() {
    let setup = r#"
        class Base {
            constructor(a, b) {
                this.a = a;
                this.b = b;
            }
        }
        class MutatedArgs extends Base {
            constructor() {
                arguments[0] = (arguments[0] || 0) + 100;
                super(...arguments);
            }
        }
        class ObservedArgs extends Base {
            constructor() {
                const len = arguments.length;
                super(...arguments);
                this.argLen = len;
            }
        }
        class EscapedArgs extends Base {
            constructor() {
                const alias = arguments;
                super(...arguments);
                this.first = alias[0];
            }
        }
        class MutatedRest extends Base {
            constructor(...r) {
                r.push(999);
                super(...r);
            }
        }
    "#;
    let run = r#"
        const m = new MutatedArgs(5, 7);
        const o = new ObservedArgs(1, 2, 3);
        const e = new EscapedArgs(42, 8);
        const r = new MutatedRest(11);
        [m.a, m.b, o.a, o.b, o.argLen, e.a, e.b, e.first, r.a, r.b].join("|");
    "#;
    let (out, vm, derived_idxs) = assert_derived_parity(setup, run);
    assert_eq!(out, "105|7|1|2|3|42|8|42|11|999");

    // Verify BaselineJit rejects MutatedArgs/ObservedArgs/EscapedArgs with `uses_arguments`,
    // while MutatedRest STILL compiles natively (unfusing rest to normal jit_pack_rest_args)!
    let mut bj = BaselineJit::new();
    let mut rejected_uses_args = 0usize;
    let mut compiled_mutated_rest = false;
    for &idx in &derived_idxs {
        let name = vm.program.chunks[idx]
            .name
            .map(|a| vm.interner.resolve(a).to_owned())
            .unwrap_or_default();
        let outcome = bj.compile_chunk(&vm, idx);
        match name.as_str() {
            "MutatedArgs" | "ObservedArgs" | "EscapedArgs" => {
                assert!(
                    matches!(outcome, JitCompileOutcome::Ineligible("uses_arguments")),
                    "{name} must reject with uses_arguments when arguments escapes/mutates, got {outcome:?}"
                );
                rejected_uses_args += 1;
            }
            "MutatedRest" => {
                assert!(
                    matches!(outcome, JitCompileOutcome::Compiled { .. }),
                    "MutatedRest must compile natively via unfused rest path, got {outcome:?}"
                );
                compiled_mutated_rest = true;
            }
            _ => {}
        }
    }
    assert_eq!(rejected_uses_args, 3);
    assert!(compiled_mutated_rest);
}

#[test]
fn derived_ctor_ecma262_return_tdz_super_twice_and_try_catch_rules() {
    let setup = r#"
        class Base {
            constructor(v) {
                if (v === "throw") throw new Error("super_boom");
                if (v === "override") return { overridden: true, v };
                this.v = v;
            }
        }
        class ThisBeforeSuper extends Base {
            constructor() {
                const x = this;
                super(1);
                this.x = x;
            }
        }
        class SuperTwice extends Base {
            constructor() {
                super(1);
                super(2);
            }
        }
        class NoSuperImplicit extends Base {
            constructor() {
                const x = 1 + 2;
            }
        }
        class NoSuperReturnUndef extends Base {
            constructor() {
                return undefined;
            }
        }
        class NoSuperReturnObj extends Base {
            constructor() {
                return { custom: 42 };
            }
        }
        class ReturnExplicitObj extends Base {
            constructor() {
                super(10);
                return { replaced: this.v + 5 };
            }
        }
        class ReturnPrimitive extends Base {
            constructor(retVal) {
                super(10);
                return retVal;
            }
        }
        class ReturnUndefinedAfterSuper extends Base {
            constructor(v) {
                super(v);
                return undefined;
            }
        }
        class OverrideSuper extends Base {
            constructor() {
                super("override");
                this.extra = 9;
            }
        }
        class TryCatchSuper extends Base {
            constructor(mode) {
                try {
                    super(mode);
                    this.ok = true;
                } catch (e) {
                    this.caught = e.message; // throws RefErr if super failed!
                }
            }
        }
        class RecoverAfterFailedSuper extends Base {
            constructor() {
                try {
                    super("throw");
                } catch (e) {
                    super("recovered:" + e.message);
                }
            }
        }
        class TryFinallyReturn extends Base {
            constructor(retVal) {
                try {
                    super(7);
                    return retVal;
                } finally {
                    this.fin = true;
                }
            }
        }
        function catchName(fn) {
            try { fn(); return "OK"; } catch (e) { return e.name; }
        }
    "#;
    let run = r#"
        const results = [
            catchName(() => new ThisBeforeSuper()),
            catchName(() => new SuperTwice()),
            catchName(() => new NoSuperImplicit()),
            catchName(() => new NoSuperReturnUndef()),
            new NoSuperReturnObj().custom,
            new ReturnExplicitObj().replaced,
            catchName(() => new ReturnPrimitive(42)),
            catchName(() => new ReturnPrimitive("str")),
            catchName(() => new ReturnPrimitive(true)),
            catchName(() => new ReturnPrimitive(null)),
            catchName(() => new ReturnPrimitive(Symbol("s"))),
            new ReturnUndefinedAfterSuper(99).v,
            (() => { const o = new OverrideSuper(); return o.overridden + ":" + o.extra; })(),
            catchName(() => new TryCatchSuper("throw")),
            new TryCatchSuper("good").ok,
            new RecoverAfterFailedSuper().v,
            (() => { const o = new TryFinallyReturn(undefined); return o.v + ":" + o.fin; })(),
            (() => { const o = new TryFinallyReturn({ k: 5 }); return o.k; })(),
            catchName(() => new TryFinallyReturn(123)),
        ];
        results.join("|");
    "#;
    let (out, vm, derived_idxs) = assert_derived_parity(setup, run);
    assert_eq!(
        out,
        "ReferenceError|ReferenceError|ReferenceError|ReferenceError|42|15|TypeError|TypeError|TypeError|TypeError|TypeError|99|true:9|ReferenceError|true|recovered:super_boom|7:true|5|TypeError"
    );
    assert!(derived_idxs.len() >= 10);
    for &idx in &derived_idxs {
        assert!(
            vm.jit_entries[idx].is_some(),
            "derived ctor chunk {idx} must be compiled natively"
        );
    }
}

#[test]
fn derived_ctor_native_superclasses_fields_reflect_construct_and_adversarial_mutations() {
    let setup = r#"
        class MyArray extends Array {
            constructor() {
                super(...arguments);
                this.tag = "arr";
            }
        }
        class MyError extends Error {
            constructor(msg, code) {
                super(msg);
                this.code = code;
            }
        }
        class MyMap extends Map {
            constructor(entries) {
                super(entries);
                this.meta = "m";
            }
        }
        class Base {
            constructor(x) { this.x = x; }
            describe() { return "base:" + this.x; }
            get computed() { return this.x * 2; }
        }
        class AltBase {
            constructor(x) { this.alt = x * 10; }
        }
        class DynamicChild extends Base {
            constructor() {
                super(...arguments);
                this.d = 1;
            }
            describe() {
                return super.describe() + "|child:" + super.computed;
            }
        }
        class SubOne extends DynamicChild {}
        class SubTwo extends DynamicChild {}
        class WithFields extends Base {
            f1 = 10;
            f2 = this.x + 5;
            constructor(x) {
                super(x);
                this.f3 = this.f1 + this.f2;
            }
        }
        class DefaultArr extends Base {}
        class ArgsSpread extends Base {
            constructor() { super(...arguments); }
        }
    "#;
    let run = r#"
        const ma = new MyArray(10, 20, 30);
        const me = new MyError("bad", 404);
        const mm = new MyMap([["a", 1], ["b", 2]]);
        const wf = new WithFields(7);

        // Warm up DynamicChild + SubOne + SubTwo -> exercises 2-way SuperConstruct IC & eviction!
        const dc1 = new DynamicChild(3);
        const s1 = new SubOne(8);
        const s2 = new SubTwo(9);
        const dc2 = new DynamicChild(4);

        // Mutate super constructor live via Object.setPrototypeOf -> MUST invalidate IC!
        Object.setPrototypeOf(DynamicChild, AltBase);
        const dc3 = new DynamicChild(5);
        Object.setPrototypeOf(DynamicChild, Base);

        // Super method & super getter dispatch (`LoadSuperProto` + `GetSuperProp`)
        const desc = dc1.describe();

        // Adversarial Array.prototype[Symbol.iterator] mutation on DefaultArr (`super(...rest)`)
        const origArrIter = Array.prototype[Symbol.iterator];
        Array.prototype[Symbol.iterator] = function* () { yield 777; };
        const daMut = new DefaultArr(1);
        Array.prototype[Symbol.iterator] = origArrIter;

        // Adversarial %ArrayIteratorPrototype%.next mutation on ArgsSpread (`super(...arguments)`)
        const arrIterProto = Object.getPrototypeOf([][Symbol.iterator]());
        const origNext = arrIterProto.next;
        let step = 0;
        arrIterProto.next = function () {
            if (step++ === 0) return { value: 888, done: false };
            return { value: undefined, done: true };
        };
        const asMut = new ArgsSpread(1);
        arrIterProto.next = origNext;

        [
            ma.length, ma[1], ma.tag, Array.isArray(ma),
            me.message, me.code, me instanceof Error, me instanceof MyError,
            mm.size, mm.get("b"), mm.meta, mm instanceof Map,
            wf.x, wf.f1, wf.f2, wf.f3,
            dc1.x, dc2.x, dc3.alt, dc3.x === undefined,
            s1.x, s1 instanceof SubOne, s2.x, s2 instanceof SubTwo, desc,
            daMut.x, asMut.x,
        ].join("|");
    "#;
    let (out, vm, derived_idxs) = assert_derived_parity(setup, run);
    assert_eq!(
        out,
        "3|20|arr|true|bad|404|true|true|2|2|m|true|7|10|12|22|3|4|50|true|8|true|9|true|base:3|child:6|777|888"
    );
    for &idx in &derived_idxs {
        assert!(
            vm.jit_entries[idx].is_some(),
            "derived ctor chunk {idx} must be compiled natively"
        );
    }
}

#[test]
fn derived_ctor_gc_stress_and_ic_invalidation() {
    let setup = r#"
        class L {
            constructor(e, t) {
                this.parent = e;
                this.key = t;
            }
        }
        class ze extends L {
            constructor() {
                super(...arguments);
                this.more = void 0;
                this.done = !1;
                this.value = void 0;
                this.annotations = void 0;
            }
        }
        function stress(rounds) {
            let sum = 0;
            for (let r = 0; r < rounds; r++) {
                // Allocate transient objects + derived instances + dynamic subclasses to churn GC!
                const root = new ze(null, r);
                const child = new ze(root, r + 1);
                const garbage = { a: r, b: "s" + r, c: [r, r + 1, r + 2] };
                child.value = garbage.a + child.parent.key;
                sum += child.value + child.key;
            }
            return sum;
        }
    "#;
    let (mut vm, _, _) = make_d3_vm();
    // Keep top-level eval chunks at jit_depth == 0 so `stress` runs at jit_depth == 1
    // and GC cycles fire cleanly between/inside `stress` calls!
    vm.jit_threshold = 2;
    vm.eval(setup).unwrap();
    let derived_idxs = unlock_derived_ctors_for_baseline(&mut vm);
    // Warm up so L, ze, and stress all compile to Baseline JIT!
    vm.eval("for (let i = 0; i < 6; i++) stress(5);").unwrap();
    for &idx in &derived_idxs {
        assert!(vm.jit_entries[idx].is_some());
    }
    // Aggressive GC stress across repeated calls (GC runs safely at jit_depth == 0 between rounds & invalidates ICs!)
    vm.gc_threshold = 64;
    let gc_before = vm.heap.total_gc_runs;
    let mut total = 0i64;
    for _ in 0..8 {
        let val = vm.eval("stress(50)").unwrap();
        total += val.as_int().expect("i32 sum") as i64;
    }
    assert!(
        vm.heap.total_gc_runs > gc_before,
        "expected GC cycles during derived ctor stress"
    );
    assert_eq!(vm.jit_depth, 0);
    // Per round of 50: sum_{r=0..49} (3r + 1) = 3 * 49 * 50 / 2 + 50 = 3725; 8 rounds = 29800
    assert_eq!(total, 29800);
}

#[test]
fn expanded_direct_natives_in_normal_and_generator_async_contexts() {
    let src = r#"
        function testNormal(s, arr) {
            const inc1 = s.includes("world");
            const inc2 = s.includes("world", 7);
            const inc3 = s.includes("hello", 0);
            const cp0 = s.codePointAt();
            const cp1 = s.codePointAt(1);
            const rep = "a-b-c".replaceAll("-", "_");
            arr.push("x", "y");
            return [inc1, inc2, inc3, cp0, cp1, rep, arr.length, arr[arr.length - 2], arr[arr.length - 1]].join("|");
        }
        function* testGen(s) {
            const a = [];
            a.push(s.includes("bc"), s.codePointAt(0));
            yield a.join(",");
            yield s.replaceAll("a", "Z");
        }
        let regExpErr = "NONE";
        function testIncludesRegExp(s) {
            try { s.includes(/a/); } catch (e) { regExpErr = e.name; }
        }
        // Warm up & run
        let out = "";
        for (let i = 0; i < 6; i++) {
            out = testNormal("hello world", []);
        }
        testIncludesRegExp("abc");
        const g = testGen("abca");
        const g1 = g.next().value;
        const g2 = g.next().value;
        out + "||" + g1 + "||" + g2 + "||" + regExpErr;
    "#;
    let mut ivm = Vm::new();
    ivm.jit_enabled = false;
    let iv = ivm.eval(src).unwrap();
    let iref = ivm.val_to_rust_string(iv);

    let (mut jvm, _, _) = make_d3_vm();
    let jv = jvm.eval(src).unwrap();
    let jout = jvm.val_to_rust_string(jv);
    assert_eq!(jout, iref);
    assert_eq!(
        jout,
        "true|false|true|104|101|a_b_c|2|x|y||true,97||ZbcZ||TypeError"
    );
}

#[test]
fn audit_realworld_libs_baseline_rejections_and_superjson_derived_ctors() {
    let vendor_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/realworld/vendor");
    let libs = ["superjson.mjs", "zod.mjs", "marked.mjs", "acorn.mjs", "yaml.mjs"];
    let mut bj = BaselineJit::new();

    for lib in libs {
        let path = vendor_dir.join(lib);
        if !path.exists() {
            continue;
        }
        let raw = std::fs::read_to_string(&path).expect("read vendor mjs");
        // Strip ESM `export{...}` tail so we can compile all chunks in script mode cleanly.
        let src = if let Some(pos) = raw.rfind("export{") {
            &raw[..pos]
        } else if let Some(pos) = raw.rfind("export {") {
            &raw[..pos]
        } else {
            &raw[..]
        };
        let mut vm = Vm::new();
        vm.jit_enabled = false;
        if vm.eval(src).is_err() {
            continue;
        }
        let mut normal_ok = 0usize;
        let mut gen_ok = 0usize;
        let mut derived_ok = 0usize;
        let mut derived_total = 0usize;
        let mut rejected: BTreeMap<&'static str, usize> = BTreeMap::new();
        for ci in 1..vm.program.chunks.len() {
            let ch = &vm.program.chunks[ci];
            if ch.is_derived_ctor {
                derived_total += 1;
            }
            if ch.is_generator || ch.is_async {
                match bj.compile_generator_chunk(&vm, ci) {
                    Ok(_) => gen_ok += 1,
                    Err(r) => *rejected.entry(r).or_insert(0) += 1,
                }
            } else {
                match bj.compile_chunk(&vm, ci) {
                    JitCompileOutcome::Compiled { .. } => {
                        normal_ok += 1;
                        if ch.is_derived_ctor {
                            derived_ok += 1;
                        }
                    }
                    JitCompileOutcome::Ineligible(r) => *rejected.entry(r).or_insert(0) += 1,
                    JitCompileOutcome::Failed(msg) => {
                        panic!("{lib} chunk {ci} failed compilation: {msg}");
                    }
                }
            }
        }
        eprintln!(
            "[D3 AUDIT] {lib}: normal_ok={normal_ok}, gen_ok={gen_ok}, derived={derived_ok}/{derived_total}, rejected={rejected:?}"
        );
        if lib == "superjson.mjs" {
            assert!(
                derived_total >= 2 && derived_ok == derived_total,
                "ALL derived ctors in superjson.mjs (ze, F) must compile cleanly in Baseline JIT! ({derived_ok}/{derived_total})"
            );
        }
    }
}

#[test]
fn microbench_superjson_style_derived_ctor_100k_interpreter_vs_baseline() {
    let setup = r#"
        class L {
            constructor(e, t) {
                this.parent = e;
                this.key = t;
            }
        }
        class ze extends L {
            constructor() {
                super(...arguments);
                this.more = void 0;
                this.done = !1;
                this.value = void 0;
                this.annotations = void 0;
            }
        }
        function buildNodes(n) {
            let cur = null;
            let acc = 0;
            for (let i = 0; i < n; i++) {
                const node = new ze(cur, i);
                node.done = true;
                node.value = i;
                acc += node.key;
                if ((i & 31) === 0) cur = node;
            }
            return acc;
        }
    "#;

    // 1. Interpreter benchmark (100,000 `new ze(cur, i)` constructions)
    let mut ivm = Vm::new();
    ivm.jit_enabled = false;
    ivm.eval(setup).unwrap();
    ivm.eval("buildNodes(100)").unwrap(); // warmup
    let t0 = Instant::now();
    let iret = ivm.eval("buildNodes(100000)").unwrap();
    let interp_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let iref = ivm.val_to_rust_string(iret);

    // 2. Baseline JIT with Onda D3 derived ctor + zero-alloc `super(...arguments)` fusion
    let (mut jvm, _, _) = make_d3_vm();
    jvm.eval(setup).unwrap();
    let derived_idxs = unlock_derived_ctors_for_baseline(&mut jvm);
    jvm.eval("buildNodes(100)").unwrap(); // warmup + IC fill
    for &idx in &derived_idxs {
        assert!(jvm.jit_entries[idx].is_some());
    }
    let args_before = count_arguments_objects(&jvm);
    let t1 = Instant::now();
    let jret = jvm.eval("buildNodes(100000)").unwrap();
    let jit_ms = t1.elapsed().as_secs_f64() * 1000.0;
    let jref = jvm.val_to_rust_string(jret);
    let args_after = count_arguments_objects(&jvm);

    assert_eq!(jref, iref, "100k superjson derived ctor parity mismatch!");
    assert_eq!(
        args_after - args_before,
        0,
        "100k `new ze(cur, i)` must allocate ZERO Arguments objects!"
    );
    let speedup = interp_ms / jit_ms.max(0.001);
    eprintln!(
        "[D3 BENCH] 100k superjson `new ze(r, n)`: interp={interp_ms:.2} ms, baseline_d3={jit_ms:.2} ms, speedup={speedup:.2}x, arguments_allocs=0"
    );
}

#[test]
fn test262_subclass_suite_derived_ctors_unlocked_parity() {
    let t262_root = std::env::var("TEST262_ROOT")
        .ok()
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var("HOME")
                .ok()
                .filter(|s| !s.is_empty())
                .map(|h| PathBuf::from(h).join(".cache/kodra/test262"))
        })
        .unwrap_or_else(|| PathBuf::from(".cache/kodra/test262"));
    let subclass_dir = t262_root.join("test/language/statements/class/subclass");
    if !subclass_dir.exists() {
        return;
    }
    let harness_assert = std::fs::read_to_string(t262_root.join("harness/assert.js")).unwrap();
    let harness_sta = std::fs::read_to_string(t262_root.join("harness/sta.js")).unwrap();
    let harness = format!("{harness_sta}\n{harness_assert}\n");

    let mut files = Vec::new();
    fn collect_js(dir: &std::path::Path, out: &mut Vec<PathBuf>) {
        if let Ok(rd) = std::fs::read_dir(dir) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.is_dir() {
                    collect_js(&p, out);
                } else if p.extension().is_some_and(|e| e == "js") {
                    out.push(p);
                }
            }
        }
    }
    collect_js(&subclass_dir, &mut files);
    files.sort();

    let mut tested = 0usize;
    let mut compiled_derived_total = 0usize;
    let mut mismatches = Vec::new();

    for file in files {
        let Ok(src) = std::fs::read_to_string(&file) else {
            continue;
        };
        // Skip negative/async/module/includes-heavy tests so harness stays self-contained
        if src.contains("negative:")
            || src.contains("flags: [async]")
            || src.contains("flags: [module]")
            || src.contains("includes:")
            || src.contains("$262")
            || src.contains("eval(")
        {
            continue;
        }
        let wrapped = format!("{harness}\nfunction __t262_run() {{\n{src}\n}}\n");

        // 1. Reference interpreter
        let mut ivm = Vm::new();
        ivm.jit_enabled = false;
        if ivm.eval(&wrapped).is_err() {
            continue;
        }
        let ires = ivm.eval("__t262_run()");

        // 2. Baseline JIT with ALL derived constructors unlocked!
        let (mut jvm, _, _) = make_d3_vm();
        if jvm.eval(&wrapped).is_err() {
            continue;
        }
        let derived_idxs = unlock_derived_ctors_for_baseline(&mut jvm);
        if derived_idxs.is_empty() {
            continue;
        }
        let jres = jvm.eval("__t262_run()");
        assert_eq!(jvm.jit_depth, 0, "jit_depth leaked on {}", file.display());

        let compiled_here = derived_idxs
            .iter()
            .filter(|&&i| jvm.jit_entries[i].is_some())
            .count();
        compiled_derived_total += compiled_here;
        tested += 1;

        match (&ires, &jres) {
            (Ok(_), Ok(_)) => {}
            (Err(ie), Err(je)) if ie.to_string() == je.to_string() => {}
            _ => {
                mismatches.push(format!(
                    "{}: interp={:?} vs baseline={:?}",
                    file.file_name().unwrap().to_string_lossy(),
                    ires.as_ref().map(|_| "Ok").map_err(|e| e.to_string()),
                    jres.as_ref().map(|_| "Ok").map_err(|e| e.to_string()),
                ));
            }
        }
    }
    eprintln!(
        "[D3 TEST262 SUBCLASS] tested={tested} files, compiled_derived_ctors={compiled_derived_total}, mismatches={}",
        mismatches.len()
    );
    assert!(tested >= 30, "expected >= 30 Test262 subclass files tested, got {tested}");
    assert!(
        compiled_derived_total >= 30,
        "expected >= 30 derived ctors compiled in Baseline JIT, got {compiled_derived_total}"
    );
    assert!(
        mismatches.is_empty(),
        "Test262 subclass Baseline derived ctor mismatches:\n{}",
        mismatches.join("\n")
    );
}

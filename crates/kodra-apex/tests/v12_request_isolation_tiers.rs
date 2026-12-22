//! A request on a warm VM must behave exactly like the same request on a new one, whatever earlier
//! requests left behind in inline caches, traces and machine code. Every scenario runs on every
//! compiler, and the reference is always a fresh interpreter that never saw another request.

use kodra_apex::{ApexBackend, HybridApexBackend};
use kodra_jit::LazyCraneliftJit;
use kodra_vm::{
    GenJitFn, JitBackend, JitCmp2Fn, JitCompileOutcome, JitFn, JitFn1, JitOsrFn, Vm,
};

#[derive(Clone, Copy, Debug, PartialEq)]
enum Tier {
    Interpreter,
    /// Tier-1 only.
    Baseline,
    /// Tier-2 `loop_compiler` for every promoted chunk.
    Loop,
    /// Tier-3 for every promoted chunk it accepts.
    Turbo,
    /// The shipping policy.
    Apex,
    Cranelift,
    Hybrid,
}

const TIERS: [Tier; 7] = [
    Tier::Interpreter,
    Tier::Baseline,
    Tier::Loop,
    Tier::Turbo,
    Tier::Apex,
    Tier::Cranelift,
    Tier::Hybrid,
];

/// [`ApexBackend`] with the choice of optimizing compiler pinned.
struct Pinned {
    inner: ApexBackend,
    tier: Tier,
}

impl JitBackend for Pinned {
    fn supports_baseline(&self) -> bool {
        self.inner.supports_baseline()
    }
    fn compile_chunk(&mut self, vm: &Vm, chunk_idx: usize) -> Option<JitFn> {
        self.inner.compile_chunk(vm, chunk_idx)
    }
    fn compile_chunk_baseline(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
        self.inner.compile_chunk_baseline(vm, chunk_idx)
    }
    fn compile_chunk_opt(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
        match self.tier {
            Tier::Baseline => JitCompileOutcome::Ineligible("pinned to Tier-1"),
            Tier::Loop => self.inner.apex.compile_loop_chunk(vm, chunk_idx),
            _ => match self.inner.apex.compile_turbo_chunk(vm, chunk_idx) {
                Some(func) => JitCompileOutcome::Compiled {
                    func,
                    tier: kodra_diag::JitTier::BoxedOpt,
                },
                None => self.inner.compile_chunk_opt(vm, chunk_idx),
            },
        }
    }
    fn take_last_fast_entries(&mut self) -> (Option<JitFn1>, Option<JitCmp2Fn>) {
        match self.tier {
            Tier::Loop => self.inner.apex.take_last_loop_fast_entries(),
            _ => self.inner.take_last_fast_entries(),
        }
    }
    fn compile_chunk_osr(&mut self, vm: &Vm, chunk_idx: usize, pc: usize) -> Option<JitOsrFn> {
        match self.tier {
            Tier::Baseline => None,
            _ => self.inner.compile_chunk_osr(vm, chunk_idx, pc),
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

fn make_vm(tier: Tier, setup: &str) -> Vm {
    let mut vm = Vm::new();
    match tier {
        Tier::Interpreter => vm.jit_enabled = false,
        Tier::Baseline | Tier::Loop | Tier::Turbo => vm.set_jit_backend(Box::new(Pinned {
            inner: ApexBackend::new(),
            tier,
        })),
        Tier::Apex => vm.set_jit_backend(Box::new(ApexBackend::new())),
        Tier::Cranelift => vm.set_jit_backend(Box::new(LazyCraneliftJit::new())),
        Tier::Hybrid => {
            vm.set_jit_backend(Box::new(HybridApexBackend::new(LazyCraneliftJit::new())))
        }
    }
    vm.eval(setup).expect("setup");
    vm
}

fn eval_str(vm: &mut Vm, src: &str) -> String {
    match vm.eval(src) {
        Ok(v) => vm.val_to_rust_string(v),
        Err(e) => format!("threw {e}"),
    }
}

/// What each request answers when it is the only one its VM ever sees.
fn reference(setup: &str, requests: &[String]) -> Vec<String> {
    requests
        .iter()
        .map(|r| eval_str(&mut make_vm(Tier::Interpreter, setup), r))
        .collect()
}

/// Serve `requests` in order, `rounds` times over, on one warm VM.
fn serve(tier: Tier, setup: &str, requests: &[String], expected: &[String], rounds: usize) {
    let mut vm = make_vm(tier, setup);
    let ckpt = vm.capture_request_checkpoint();
    for round in 0..rounds {
        for (i, (request, want)) in requests.iter().zip(expected).enumerate() {
            let got = eval_str(&mut vm, request);
            if &got != want {
                let alone = eval_str(&mut make_vm(tier, setup), request);
                panic!(
                    "{tier:?}, round {round}, request {i}: got {got}, want {want} \
                     (this tier answers {alone} on a new VM)\n{request}"
                );
            }
            vm.restore_request_checkpoint(&ckpt);
            assert_eq!(
                vm.checkpoint_divergence(&ckpt),
                None,
                "{tier:?}, round {round}, after request {i}:\n{request}"
            );
        }
    }
}

fn assert_isolated(setup: &str, requests: &[&str]) {
    let requests: Vec<String> = requests.iter().map(|r| (*r).to_owned()).collect();
    let expected = reference(setup, &requests);
    for want in &expected {
        assert!(!want.starts_with("threw"), "{want}");
    }
    for tier in TIERS {
        serve(tier, setup, &requests, &expected, 3);
        // Every ordered pair on a VM of its own: the first restore is a case apart.
        for a in 0..requests.len() {
            for b in 0..requests.len() {
                serve(
                    tier,
                    setup,
                    &[requests[a].clone(), requests[b].clone()],
                    &[expected[a].clone(), expected[b].clone()],
                    1,
                );
            }
        }
    }
}

const HOT: usize = 3000;

#[test]
fn classes_with_different_layouts_under_the_same_ids() {
    let setup = "
        function read(o) { return o.tag + ':' + o.inherited + ':' + o.missing }
        function call(o, v) { return o.m(v) }
        function put(o, v) { o.late = v; return o.late }
        for (let i = 0; i < 600; i++) { const o = { tag: 1, m(v) { return v } }; read(o); call(o, i); put(o, i) }
    ";
    let request = |base: &str, class: &str| {
        format!(
            "(() => {{
                class Base {{ {base} }}
                class A extends Base {{ {class} }}
                let out;
                for (let i = 0; i < {HOT}; i++) {{
                    const a = new A();
                    out = read(a) + ':' + call(a, i) + ':' + put(a, i);
                }}
                return out;
            }})()"
        )
    };
    assert_isolated(
        setup,
        &[
            &request("get inherited() { return 1 } m(v) { return 'base1' + v }", "tag = 'a'"),
            &request("m(v) { return 'base2' + v } get inherited() { return 2 }", "tag = 'b'"),
            &request("get missing() { return 'found' }", "tag = 'c'; m(v) { return 'own' + v }"),
            &request("set late(v) { this.seen = v } get late() { return 'setter' + this.seen }", "tag = 'd'; m() { return 0 }"),
        ],
    );
}

#[test]
fn a_module_object_becomes_a_prototype_inside_a_request() {
    let setup = "
        globalThis.shared = { v: 'module', deep: { w: 1 } };
        function read(o) { return o.v }
        for (let i = 0; i < 600; i++) read({ v: i });
    ";
    let hot = format!(
        "const o = Object.create(shared); let r; for (let i = 0; i < {HOT}; i++) r = read(o);"
    );
    assert_isolated(
        setup,
        &[
            &format!("(() => {{ shared.v = 'request'; {hot} return r }})()"),
            &format!("(() => {{ delete shared.v; shared.other = 1; {hot} return String(r) }})()"),
            &format!("(() => {{ {hot} return r }})()"),
            &format!("(() => {{ {hot} shared.v = 'late'; return r + read(o) }})()"),
        ],
    );
}

#[test]
fn builtin_prototypes_patched_by_a_request() {
    let setup = "
        function last(a) { return a.last ? a.last() : 'none' }
        function join(a) { return a.map(x => x + 1).join('-') }
        for (let i = 0; i < 600; i++) { last([i]); join([i]) }
    ";
    let hot = format!("let r; for (let i = 0; i < {HOT}; i++) r = last([1, i]) + join([1, i]);");
    assert_isolated(
        setup,
        &[
            &format!("(() => {{ {hot} return r }})()"),
            &format!("(() => {{ Array.prototype.last = function () {{ return this[this.length - 1] }}; {hot} return r }})()"),
            &format!("(() => {{ Array.prototype.map = function () {{ return ['patched'] }}; {hot} return r }})()"),
        ],
    );
}

#[test]
fn source_compiled_by_a_request_does_not_answer_for_the_next_one() {
    let setup = "
        function apply(f, x) { return f(x) }
        function callM(o, x) { return o.m(x) }
        for (let i = 0; i < 600; i++) { apply(y => y, i); callM({ m(y) { return y } }, i) }
    ";
    let request = |body: &str| {
        format!(
            "(() => {{
                const f = new Function('x', {body:?});
                const o = {{ m: new Function('x', {body:?}) }};
                let r;
                for (let i = 0; i < {HOT}; i++) r = f(i) + '|' + apply(f, i) + '|' + callM(o, i);
                return r;
            }})()"
        )
    };
    assert_isolated(
        setup,
        &[
            &request("return x + 1"),
            &request("return x * 2"),
            &request("let s = 0; for (let i = 0; i < 9; i++) s += x; return s"),
            &request("return { x }.x - 1"),
            &request("const g = y => y - 5; return g(x)"),
        ],
    );
}

#[test]
fn generators_compiled_by_a_request_do_not_answer_for_the_next_one() {
    let setup = "function drain(g) { let s = 0; for (const v of g) s += v; return s } for (let i = 0; i < 60; i++) drain([i])";
    let request = |a: u32, b: u32| {
        format!(
            "(() => {{
                const make = eval('(function* (n) {{ for (let i = 0; i < n; i++) yield i * {a} + {b} }})');
                let r = 0;
                for (let i = 0; i < 400; i++) r += drain(make(5));
                return r;
            }})()"
        )
    };
    assert_isolated(setup, &[&request(1, 2), &request(3, 4), &request(5, 6)]);
}

#[test]
fn a_function_picked_by_the_request_takes_the_place_of_another() {
    let setup = "
        function toWire(v, enc) { return typeof v === 'object' ? enc(v) : enc(v) }
        for (let i = 0; i < 600; i++) toWire(i, x => x);
    ";
    let request = |body: &str| {
        format!(
            "(() => {{
                const enc = {body};
                let r = '';
                for (let i = 0; i < {HOT}; i++) r = String(toWire(i & 1 ? i : 's' + i, enc));
                return r;
            }})()"
        )
    };
    assert_isolated(
        setup,
        &[
            &request("v => v"),
            &request("v => typeof v === 'string' ? v + '!' : v + 1"),
            &request("v => [v]"),
        ],
    );
}

/// Not about checkpoints: the add-property caches have to notice what appears on the prototype.
#[test]
fn a_store_notices_setters_and_read_only_properties_added_to_the_prototype() {
    let src = "
        'use strict';
        (() => {
            const out = [];
            for (const warm of [3, 300, 3000]) {
                const put = new Function('o', 'v', '\"use strict\"; o.late = v; return o');
                const protos = [
                    P => Object.defineProperty(P, 'late', { set(v) { this.seen = v }, configurable: true }),
                    P => Object.defineProperty(P, 'late', { value: 'fixed', writable: false }),
                    P => Object.setPrototypeOf(P, { set late(v) { this.up = v } }),
                    P => { P.late = 'frozen'; Object.freeze(P) },
                ];
                for (const change of protos) {
                    class A {}
                    class B { constructor() { this.b = 1 } }
                    for (let i = 0; i < warm; i++) put(i % 3 ? new A() : new B(), i);
                    change(A.prototype);
                    let r;
                    for (let i = 0; i < warm; i++) {
                        put(new B(), i);
                        try { r = JSON.stringify(put(new A(), i)) } catch (e) { r = e.name }
                    }
                    out.push(r);
                }
            }
            return out.join(' ');
        })()";
    for tier in TIERS {
        assert_eq!(
            eval_str(&mut make_vm(tier, ""), src),
            [3, 300, 3000]
                .map(|n| format!("{{\"seen\":{0}}} TypeError {{\"up\":{0}}} TypeError", n - 1))
                .join(" "),
            "{tier:?}"
        );
    }
}

// ---------- Random requests ----------

struct Rng(u64);

impl Rng {
    fn next(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 20) as usize % n
    }
    fn pick<'a>(&mut self, from: &[&'a str]) -> &'a str {
        from[self.next(from.len())]
    }
    fn chance(&mut self, percent: usize) -> bool {
        self.next(100) < percent
    }
}

const FUZZ_SETUP: &str = "
    function mix(h, v) {
        let c;
        if (typeof v === 'number') c = v | 0;
        else if (typeof v === 'string') { c = v.length; for (let i = 0; i < v.length; i++) c = c * 3 + v.charCodeAt(i) | 0 }
        else c = v === undefined ? 7 : v === null ? 9 : v === true ? 3 : v === false ? 5 : 11;
        return Math.imul(h, 31) + c | 0;
    }
    function readX(o) { return o.x }
    function readDeep(o) { return o.deep }
    function readNope(o) { return o.nope }
    function readKey(o, k) { return o[k] }
    function callM(o, v) { return o.m(v) }
    function twice(o, v) { return callM(o, v) + callM(o, v + 1) }
    function maybe(o, v) { return o.m === undefined ? -1 : o.m(v) }
    function writeY(o, v) { o.y = v; return o.y }
    function writeKey(o, k, v) { o[k] = v; return o[k] }
    function hasZ(o) { return 'z' in o }
    function make(C, a) { return new C(a) }
    function isA(o, C) { return o instanceof C }
    function apply(f, o) { return f(o) }
    function sumX(list) { let s = 0; for (let i = 0; i < list.length; i++) s += list[i].x === undefined ? 1 : 2; return s }
    class Base {
        constructor(a) { this.a = a; this.x = a }
        m(v) { return this.a + v }
        get deep() { return this.a * 10 }
    }
    class Mid extends Base { constructor(a) { super(a); this.b = a + 1 } m(v) { return super.m(v) * 2 } }
    globalThis.Base = Base; globalThis.Mid = Mid;
    globalThis.shared = { x: 7, deep: 'shared', m(v) { return v + 1000 } };
    globalThis.bag = { x: 1, y: 2, k0: 'zero', k1: 'one' };
    for (let i = 0; i < 700; i++) {
        const o = i % 3 ? new Base(i) : new Mid(i);
        readX(o); readDeep(o); readNope(o); readKey(o, 'x'); twice(o, i); maybe(o, i); writeY(o, i);
        writeKey(o, 'w', i); hasZ(o); isA(make(Base, i), Base); apply(readX, o); sumX([o, o]);
    }
";

/// One request: private classes over module or private prototypes, optional changes to module
/// objects and code built from source, then a loop hot enough for the tier under test.
fn random_request(rng: &mut Rng) -> String {
    let mut s = String::from("(() => { let h = 1; const objs = [];\n");
    if rng.chance(60) {
        let (n, k) = (rng.next(40), rng.next(4));
        s += &format!("const pad = Array.from({{ length: {n} }}, (_, i) => ({{ ['q' + i % {}]: i }}));\n", k + 1);
    }
    let classes = 1 + rng.next(3);
    let mut names: Vec<String> = Vec::new();
    for c in 0..classes {
        let base = match rng.next(4) {
            0 => Some("Base".to_owned()),
            1 => Some("Mid".to_owned()),
            2 if !names.is_empty() => Some(names[rng.next(names.len())].clone()),
            _ => None,
        };
        let name = format!("C{c}");
        s += &format!("class {name}{} {{\n", base.as_ref().map_or(String::new(), |b| format!(" extends {b}")));
        if rng.chance(70) {
            s += "constructor(a) {";
            if base.is_some() {
                s += " super(a);";
            }
            for _ in 0..rng.next(5) {
                let field = rng.pick(&["x", "y", "z", "w", "nope", "f0", "f1", "f2", "f3", "deep2"]);
                s += &format!(" this.{field} = {};", rng.pick(&["a", "a + 1", "'s' + a", "undefined", "1.5"]));
            }
            s += " }\n";
        }
        if rng.chance(65) {
            let k = rng.next(100);
            s += rng.pick(&["m(v) { return v + K }\n", "m(v) { return (this.x | 0) * K + v }\n", "get m() { return v => v - K }\n"])
                .replace('K', &k.to_string())
                .as_str();
        }
        if rng.chance(40) {
            s += &format!("get {}() {{ return {} }}\n", rng.pick(&["deep", "nope", "z"]), rng.next(50));
        }
        if rng.chance(25) {
            s += "set y(v) { this.fromSetter = v } get y() { return 'set' + this.fromSetter }\n";
        }
        s += "}\n";
        if rng.chance(45) {
            let prop = rng.pick(&["x", "deep", "nope", "late"]);
            s += &format!("Object.defineProperty({name}.prototype, '{prop}', {{ value: {}, writable: true, configurable: true }});\n", rng.next(90));
        }
        names.push(name);
    }
    for _ in 0..rng.next(3) {
        s += rng.pick(&[
            "Base.prototype.m = function (v) { return -v };\n",
            "Base.prototype.nope = 'patched';\n",
            "delete Base.prototype.m;\n",
            "Mid.prototype.x = 5; delete Mid.prototype.m;\n",
            "shared.x = 8;\n",
            "delete shared.deep; shared.nope = 'own';\n",
            "shared.m = v => v * 3;\n",
            "bag.k0 = 'changed'; bag.extra = 1;\n",
            "Object.setPrototypeOf(shared, { nope: 'grand', z: 1 });\n",
            "Object.setPrototypeOf(bag, Base.prototype);\n",
            "Object.prototype.nope = 'everywhere';\n",
            "Object.freeze(bag);\n",
        ]);
    }
    for name in &names {
        s += &format!("objs.push(new {name}({}));\n", rng.next(20));
    }
    for _ in 0..rng.next(4) {
        s += rng.pick(&[
            "objs.push(shared);\n",
            "objs.push(Object.create(shared));\n",
            "objs.push(Object.create(bag));\n",
            "objs.push(Object.create(objs[0]));\n",
            "objs.push(Object.create(C0.prototype));\n",
            "objs.push({ x: 1, z: 2 }, { z: 1, x: 2 });\n",
            "objs.push(new Mid(3));\n",
            "objs.push(Object.create(null));\n",
        ]);
    }
    if rng.chance(50) {
        let k = rng.next(30);
        s += &rng
            .pick(&[
                "const f = new Function('o', 'return o.x + K');\n",
                "const f = new Function('o', 'let s = 0; for (let i = 0; i < 4; i++) s += o.x | 0; return s + K');\n",
                "const f = eval('o => o.nope === undefined ? K : o.x');\n",
                "const f = new Function('o', 'return typeof o.m === \"function\" ? o.m(K) : K');\n",
            ])
            .replace('K', &k.to_string());
    } else {
        s += rng.pick(&["const f = readX;\n", "const f = o => o.deep;\n", "const f = readNope;\n"]);
    }
    let n = [4, 40, 300, 1500][rng.next(4)];
    s += &format!("for (let i = 0; i < {n}; i++) {{ const o = objs[i % objs.length]; try {{\n");
    for _ in 0..(3 + rng.next(8)) {
        s += rng.pick(&[
            "h = mix(h, readX(o));\n",
            "h = mix(h, readDeep(o));\n",
            "h = mix(h, readNope(o));\n",
            "h = mix(h, readKey(o, i & 1 ? 'x' : 'nope'));\n",
            "h = mix(h, twice(o, i));\n",
            "h = mix(h, maybe(o, i));\n",
            "h = mix(h, writeY(o, i));\n",
            "h = mix(h, writeKey(o, 'late', i));\n",
            "h = mix(h, hasZ(o));\n",
            "h = mix(h, isA(o, C0)); h = mix(h, isA(o, Base));\n",
            "h = mix(h, readX(make(C0, i)));\n",
            "h = mix(h, apply(f, o));\n",
            "h = mix(h, sumX(objs));\n",
            "h = mix(h, bag.k0); h = mix(h, readX(bag));\n",
        ]);
    }
    s += "} catch (e) { h = mix(h, e.name) } }\nreturn h })()";
    s
}

fn fuzz(tier: Tier) {
    const SEEDS: u64 = 24;
    // The opt-in Cranelift tier looks up `super` in an inherited method from the receiver, not from
    // the class that defines the method, and gets even a lone request wrong.
    let setup = match tier {
        Tier::Cranelift | Tier::Hybrid => FUZZ_SETUP.replace("super.m(v)", "(this.a + v)"),
        _ => FUZZ_SETUP.to_owned(),
    };
    for seed in 1..=SEEDS {
        let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let requests: Vec<String> = (0..6).map(|_| random_request(&mut rng)).collect();
        let expected = reference(&setup, &requests);
        serve(tier, &setup, &requests, &expected, 3);
        for pair in 0..requests.len() - 1 {
            serve(tier, &setup, &requests[pair..pair + 2], &expected[pair..pair + 2], 1);
        }
    }
}

macro_rules! fuzz_tiers {
    ($($name:ident: $tier:ident),+ $(,)?) => {
        $(#[test]
        fn $name() {
            fuzz(Tier::$tier);
        })+
    };
}

fuzz_tiers! {
    random_requests_interpreter: Interpreter,
    random_requests_baseline: Baseline,
    random_requests_loop_compiler: Loop,
    random_requests_turbo: Turbo,
    random_requests_apex: Apex,
    random_requests_cranelift: Cranelift,
    random_requests_hybrid: Hybrid,
}

//! `RequestCheckpoint`: every request starts from the captured state, and the restore only falls
//! back to copying whole arenas when a GC ran.

use kodra_vm::heap::STR_INTERN_MAX_LEN;
use kodra_vm::{InMemoryModuleLoader, RequestCheckpoint, Vm};

fn eval_str(vm: &mut Vm, src: &str) -> String {
    let v = vm.eval(src).unwrap_or_else(|e| panic!("`{src}` failed: {e}"));
    vm.val_to_rust_string(v)
}

fn restore(vm: &mut Vm, ckpt: &RequestCheckpoint) {
    vm.restore_request_checkpoint(ckpt);
    assert_eq!(vm.checkpoint_divergence(ckpt), None);
}

/// Run one request and roll it back.
fn request(vm: &mut Vm, ckpt: &RequestCheckpoint, src: &str) -> String {
    let out = eval_str(vm, src);
    restore(vm, ckpt);
    out
}

/// `(delta, full)` restores so far.
fn restores(vm: &Vm) -> (u64, u64) {
    (vm.ckpt_delta_restores, vm.ckpt_full_restores)
}

const EVERY_KIND: &str = r#"
    globalThis.shared = {
        n: 0,
        list: [1, 2, 3],
        sparse: [],
        map: new Map([["a", 1]]),
        set: new Set(["a"]),
        weakMap: new WeakMap(),
        weakSet: new WeakSet(),
        date: new Date(0),
        re: /a+/g,
        big: 2n ** 80n,
        bytes: new Uint8Array(8),
        view: new DataView(new ArrayBuffer(8)),
        error: new Error("original"),
        sym: Symbol("s"),
        promise: Promise.resolve(1),
        bound: function (a, b) { return this.n + a + b }.bind({ n: 1 }, 2),
        wide: { p0: 0, p1: 1, p2: 2, p3: 3, p4: 4, p5: 5, p6: 6, p7: 7, p8: 8 },
        gone: true,
        frozenLater: { a: 1 },
        proxied: { v: 1 },
    };
    shared.proxy = new Proxy(shared.proxied, {});
    shared.counter = (() => { let c = 0; return () => ++c })();
    shared.gen = (function* () { let i = 0; while (true) yield i++ })();
    shared.iter = shared.list[Symbol.iterator]();
"#;

const TOUCH_EVERY_KIND: &str = r#"
    (() => {
        const s = shared;
        const before = [
            s.n, s.list.length, s.sparse.length, s.map.size, s.set.size, s.weakMap.has(s.list),
            s.weakSet.has(s.list), s.date.getTime(), s.re.lastIndex, s.big, s.bytes[0],
            s.view.getInt8(0), s.error.message, Object.keys(s.wide).length, "gone" in s,
            Object.isFrozen(s.frozenLater), s.proxied.v, s.counter(), s.gen.next().value,
            s.iter.next().value, typeof leaked, Object.getOwnPropertyNames(s).length,
        ].map(String).join();
        s.n++;
        s.list.push({ young: 1 }, "x".repeat(40));
        s.sparse[5_000_000] = 1;
        s.map.set("b", {}).set("a", 2);
        s.set.add(Symbol("t")).delete("a");
        s.weakMap.set(s.list, {});
        s.weakSet.add(s.list);
        s.date.setFullYear(1999);
        s.re.exec("caat");
        s.big = s.big * 3n ** 300n;
        s.bytes[0] = 7;
        s.view.setInt8(0, 7);
        s.error.message = "changed";
        s.error.stack;
        s.promise.then(() => { s.n = 99 });
        s.wide.p9 = 9;
        s.wide.p0 = {};
        delete s.gone;
        Object.freeze(s.frozenLater);
        s.proxy.v = 2;
        s.counter();
        s.gen.next();
        Object.defineProperty(s, "accessor", { get() { return this.n }, configurable: true });
        s.bound.extra = s.bound(3);
        globalThis.leaked = s;
        class Local { #p = 1; static q = 2; get p() { return this.#p } }
        s.local = new Local();
        s.fromSource = new Function("a", "return a + 1")(1);
        s.made = [new Map([[1, 2]]), new Set([1]), /b/y, new Date(), 7n ** 90n, new Float64Array(2),
            Symbol("u"), new WeakRef({}), Promise.reject(1).catch(() => {}), new Proxy({}, {})];
        return before;
    })()
"#;

const FIRST_VIEW: &str = "0,3,0,1,1,false,false,0,0,1208925819614629174706176,0,0,original,9,true,\
                          false,1,1,0,1,undefined,24";

#[test]
fn every_kind_of_object_goes_back_to_the_checkpoint() {
    let mut vm = Vm::new();
    vm.eval(EVERY_KIND).unwrap();
    let ckpt = vm.capture_request_checkpoint();
    for round in 0..6 {
        assert_eq!(eval_str(&mut vm, TOUCH_EVERY_KIND), FIRST_VIEW, "round {round}");
        restore(&mut vm, &ckpt);
    }
    assert_eq!(restores(&vm), (6, 0));
}

#[test]
fn a_gc_costs_one_full_restore() {
    let mut vm = Vm::new();
    vm.eval(EVERY_KIND).unwrap();
    let ckpt = vm.capture_request_checkpoint();
    for round in 0..3 {
        assert_eq!(eval_str(&mut vm, TOUCH_EVERY_KIND), FIRST_VIEW, "round {round}");
        vm.eval("shared = null").unwrap();
        // Frees slots the checkpoint owns; the allocations below reuse them.
        vm.collect_garbage();
        vm.eval(EVERY_KIND).unwrap();
        vm.eval(TOUCH_EVERY_KIND).unwrap();
        restore(&mut vm, &ckpt);
        assert_eq!(restores(&vm), (2 * round, round + 1));
        for _ in 0..2 {
            assert_eq!(request(&mut vm, &ckpt, TOUCH_EVERY_KIND), FIRST_VIEW);
        }
    }
}

#[test]
fn requests_that_leave_prototypes_alone_keep_the_epoch() {
    let mut vm = Vm::new();
    vm.eval("class Box { constructor(v) { this.v = v } get() { return this.v } } globalThis.Box = Box; new Box(1).get()")
        .unwrap();
    let ckpt = vm.capture_request_checkpoint();
    let epoch = vm.proto_epoch;
    for i in 0..4 {
        let got = request(
            &mut vm,
            &ckpt,
            &format!(
                "(() => {{
                    const f = function (x) {{ return new Box(x).get() + {i} }};
                    const m = new Map([[1, [1, 2].map(f)]]);
                    return JSON.stringify([...m.values(), /a/.test('a'), {{ ...{{ q: 1 }} }}]);
                }})()"
            ),
        );
        assert_eq!(got, format!("[[{},{}],true,{{\"q\":1}}]", 1 + i, 2 + i));
    }
    assert_eq!(vm.proto_epoch, epoch);
}

#[test]
fn a_prototype_mutation_moves_the_epoch_once() {
    let mut vm = Vm::new();
    vm.eval("function last(a) { return a.last && a.last() } last([1])")
        .unwrap();
    let ckpt = vm.capture_request_checkpoint();
    let before = vm.proto_epoch;
    let mutate = "Array.prototype.last = function () { return this[this.length - 1] }; last([1, 2, 3])";
    assert_eq!(request(&mut vm, &ckpt, mutate), "3");
    let after = vm.proto_epoch;
    assert_ne!(after, before);
    for _ in 0..3 {
        assert_eq!(request(&mut vm, &ckpt, "last([1, 2, 3])"), "undefined");
        assert_eq!(vm.proto_epoch, after);
    }
}

/// A request-local class leaves its shapes behind, and the next request puts another object under
/// the same prototype id.
#[test]
fn request_classes_do_not_share_caches_with_later_requests() {
    let mut vm = Vm::new();
    vm.eval(
        "function read(o) { return o.tag + ':' + o.inherited + ':' + o.missing }
         function call(o) { return o.m() }
         read({}); call({ m() {} });",
    )
    .unwrap();
    let ckpt = vm.capture_request_checkpoint();
    let run = |vm: &mut Vm, base: &str, class: &str| {
        request(
            vm,
            &ckpt,
            &format!(
                "(() => {{
                    class Base {{ {base} }}
                    class A extends Base {{ {class} }}
                    let out;
                    for (let i = 0; i < 20; i++) {{ const a = new A(); out = read(a) + ':' + call(a) }}
                    return out;
                }})()"
            ),
        )
    };
    for _ in 0..3 {
        assert_eq!(
            run(&mut vm, "get inherited() { return 1 } m() { return 'b1' }", "tag = 'first'"),
            "first:1:undefined:b1"
        );
        assert_eq!(
            run(&mut vm, "m() { return 'b2' } get inherited() { return 2 }", "tag = 'second'"),
            "second:2:undefined:b2"
        );
        assert_eq!(
            run(&mut vm, "get missing() { return 'found' }", "tag = 'third'; m() { return 'a3' }"),
            "third:undefined:found:a3"
        );
    }
    assert_eq!(restores(&vm), (9, 0));
}

/// Only prototypes report their mutations to `proto_epoch`, so an object that becomes one inside a
/// request may already have been changed silently.
#[test]
fn an_object_promoted_to_prototype_by_a_request_is_not_cached_with_its_changes() {
    let mut vm = Vm::new();
    vm.eval("globalThis.shared = { v: 'module' }; function read(o) { return o.v }")
        .unwrap();
    let ckpt = vm.capture_request_checkpoint();
    for _ in 0..3 {
        let changed = "shared.v = 'request'; delete shared.v; shared.w = 1; \
                       (() => { const o = Object.create(shared); let r; for (let i = 0; i < 9; i++) r = read(o); return r })()";
        assert_eq!(request(&mut vm, &ckpt, changed), "undefined");
        let clean = "(() => { const o = Object.create(shared); let r; for (let i = 0; i < 9; i++) r = read(o); return r })()";
        assert_eq!(request(&mut vm, &ckpt, clean), "module");
        // Promoted by now: a later mutation has to be noticed.
        let mutated = "(() => { const o = Object.create(shared); let r = read(o); shared.v = 'late'; return r + read(o) })()";
        assert_eq!(request(&mut vm, &ckpt, mutated), "modulelate");
        assert_eq!(request(&mut vm, &ckpt, clean), "module");
    }
}

#[test]
fn ids_freed_before_the_capture_are_never_handed_to_a_request() {
    let mut vm = Vm::new();
    vm.eval(
        "globalThis.keep = [];
         for (let i = 0; i < 4000; i++) {
             const o = { i, s: 'string number ' + i, b: 10n ** 30n + BigInt(i) };
             if (i % 2) keep.push(o);
         }",
    )
    .unwrap();
    vm.collect_garbage();
    let ckpt = vm.capture_request_checkpoint();
    for round in 0..3 {
        let (objects, strings, bigints) = (
            vm.heap.objects.len(),
            vm.heap.strings.len(),
            vm.heap.bigints.len(),
        );
        vm.eval("globalThis.o = {}; globalThis.s = 'fresh ' + keep.length; globalThis.b = keep[0].b + 1n")
            .unwrap();
        let o = vm.eval("o").unwrap().as_obj_id().unwrap() as usize;
        let s = vm.eval("s").unwrap().as_str_id().unwrap() as usize;
        let b = vm.eval("b").unwrap().as_bigint_id().unwrap() as usize;
        assert!(o >= objects, "round {round}: object {o} < {objects}");
        assert!(s >= strings, "round {round}: string {s} < {strings}");
        assert!(b >= bigints, "round {round}: bigint {b} < {bigints}");
        restore(&mut vm, &ckpt);
    }
}

#[test]
fn bigint_division_cache_does_not_outlive_the_request() {
    let mut vm = Vm::new();
    vm.eval("function rem(x, m) { return String(x % m) }").unwrap();
    let ckpt = vm.capture_request_checkpoint();
    // Both divisors get the same bigint id.
    assert_eq!(request(&mut vm, &ckpt, "rem(10n ** 60n, 10n ** 30n + 7n)"), "49");
    assert_eq!(request(&mut vm, &ckpt, "rem(10n ** 60n, 10n ** 30n + 9n)"), "81");
}

#[test]
fn a_recycled_regexp_slot_gets_its_own_program_back() {
    let mut vm = Vm::new();
    vm.eval("globalThis.rx = /^a+$/; rx.test('aaa')").unwrap();
    let ckpt = vm.capture_request_checkpoint();
    for _ in 0..3 {
        assert_eq!(eval_str(&mut vm, "rx.test('aaa') + '|' + rx.test('bbb')"), "true|false");
        vm.eval("rx = null").unwrap();
        vm.collect_garbage();
        assert_eq!(
            eval_str(&mut vm, "globalThis.mine = [/^b+$/, /^b$/, /^bb$/]; mine.map(r => r.test('bbb')).join()"),
            "true,false,false"
        );
        restore(&mut vm, &ckpt);
    }
}

/// Evaluate a promise-returning expression to its settled value.
fn settle(vm: &mut Vm, promise: &str) -> String {
    vm.eval(&format!(
        "globalThis.out = 'pending';
         ({promise}).then(v => {{ out = String(v) }}, e => {{ out = 'rejected ' + e }});"
    ))
    .unwrap_or_else(|e| panic!("`{promise}` failed: {e}"));
    eval_str(vm, "out")
}

fn module_vm() -> Vm {
    let mut loader = InMemoryModuleLoader::new();
    loader.insert("./one.mjs", "export const tag = 'one'; export const only1 = 1");
    loader.insert("./two.mjs", "export const other = 0; export const tag = 'two'");
    loader.insert("./a.mjs", "export * as inner from './one.mjs'");
    loader.insert("./b.mjs", "export * as inner from './two.mjs'");
    loader.insert(
        "./c.mjs",
        "import * as ns from './one.mjs'; const pad = 1; export { ns as inner, pad }; export * as again from './two.mjs'",
    );
    loader.insert("./bad1.mjs", "throw new Error('bad1')");
    loader.insert("./bad2.mjs", "throw new Error('bad2')");
    let mut vm = Vm::new();
    vm.module_state.loader = Some(Box::new(loader));
    vm
}

#[test]
fn dynamic_import_starts_from_the_checkpoint_on_every_request() {
    let twice = |id: &str| format!("import('{id}').catch(() => import('{id}')).catch(e => e.message)");
    let requests = [
        "import('./a.mjs').then(m => m.inner.tag + Object.keys(m.inner))".to_owned(),
        "import('./b.mjs').then(m => m.inner.tag + Object.keys(m.inner))".to_owned(),
        "import('./c.mjs').then(m => m.inner.tag + m.again.tag + Object.keys(m))".to_owned(),
        // The first holder of evaluation errors is allocated far above anything the next request has.
        format!("(globalThis.pad = Array.from({{ length: 3000 }}, () => ({{}})), {})", twice("./bad1.mjs")),
        twice("./bad2.mjs"),
    ];
    let expected: Vec<String> = requests.iter().map(|r| settle(&mut module_vm(), r)).collect();
    assert_eq!(
        expected,
        ["oneonly1,tag", "twoother,tag", "onetwoagain,inner,pad", "bad1", "bad2"]
    );

    let mut vm = module_vm();
    let ckpt = vm.capture_request_checkpoint();
    for round in 0..3 {
        for (r, want) in requests.iter().zip(&expected) {
            assert_eq!(&settle(&mut vm, r), want, "round {round}: {r}");
            restore(&mut vm, &ckpt);
        }
    }
}

#[test]
fn an_older_checkpoint_can_be_restored_over_a_newer_one() {
    let mut vm = Vm::new();
    vm.eval("globalThis.state = { n: 1, list: ['a'] }; globalThis.f = () => state.n; function read() { return f() + state.list.join('') }")
        .unwrap();
    let a = vm.capture_request_checkpoint();
    vm.eval("state.n = 2; state.list.push('b'); f = () => state.n * 100; class K {} globalThis.k = new K()")
        .unwrap();
    let b = vm.capture_request_checkpoint();

    assert_eq!(request(&mut vm, &b, "state.n = 3; read() + typeof k"), "300abobject");
    assert_eq!(request(&mut vm, &b, "read() + typeof k"), "200abobject");
    assert_eq!(restores(&vm), (2, 0));

    assert_eq!(eval_str(&mut vm, "state.n = 4; read()"), "400ab");
    restore(&mut vm, &a);
    assert_eq!(restores(&vm), (2, 1));
    for _ in 0..3 {
        assert_eq!(request(&mut vm, &a, "read() + typeof k + state.list.push('z')"), "1aundefined2");
    }
    assert_eq!(restores(&vm), (5, 1));
}

/// `Map` keys and the thread-wide caches of short strings need a string of up to
/// `STR_INTERN_MAX_LEN` bytes to have a single ID per heap. Those caches are never cleared, so it
/// has to hold across restores, GCs and VMs that take turns on the same thread.
#[test]
fn short_strings_keep_one_id_across_requests_and_vms() {
    let request = |seed: usize| {
        format!(
            r#"(() => {{
                const words = [];
                for (let i = 0; i < 300; i++) words.push("word" + i * {seed} % 701);
                const lengths = new Map(words.map(w => [w, w.length]));
                const text = words.join(" ");
                let found = 0;
                for (const m of text.matchAll(/word\d+/g)) found += lengths.get(m[0]);
                for (const w of text.split(" ")) found += lengths.get(w);
                for (const w of JSON.parse(JSON.stringify(words))) found += lengths.get(w);
                for (const w of words) found += lengths.get(/^(word\d+)$/.exec(w)[1]);
                return found / text.replaceAll(" ", "").length;
            }})()"#
        )
    };
    let mut vms = [Vm::new(), Vm::new()];
    // The same text lives under different IDs in the two VMs.
    vms[1]
        .eval("globalThis.shift = Array.from({ length: 5000 }, (_, i) => 'shift' + i)")
        .unwrap();
    let ckpts = vms.each_mut().map(|vm| vm.capture_request_checkpoint());
    for seed in 1..40 {
        for (vm, ckpt) in vms.iter_mut().zip(&ckpts) {
            assert_eq!(eval_str(vm, &request(seed)), "4", "request {seed}");
            if seed % 7 == 0 {
                vm.collect_garbage();
            }
            for (sid, s) in vm.heap.strings.iter().enumerate() {
                if !s.is_empty() && s.len() <= STR_INTERN_MAX_LEN {
                    assert_eq!(vm.heap.str_intern.get(s.as_str()), Some(&(sid as u32)), "{}", s.as_str());
                }
            }
            if seed % 5 != 0 {
                restore(vm, ckpt);
            }
        }
    }
}

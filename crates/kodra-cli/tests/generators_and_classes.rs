use kodra_jit::CraneliftJit;
use kodra_vm::Vm;
use std::process::Command;

fn run_kodra(src: &str, use_jit: bool) -> Result<String, String> {
    let mut vm = Vm::new();
    vm.capture_output = true;
    vm.jit_enabled = use_jit;
    if use_jit {
        vm.set_jit_backend(Box::new(CraneliftJit::new().expect("CraneliftJit init")));
    }
    vm.eval(src).map_err(|e| format!("{e}"))?;
    Ok(vm.output_lines.join("\n"))
}

fn run_node(src: &str) -> String {
    let out = Command::new("node")
        .arg("-e")
        .arg(src)
        .output()
        .expect("node must be installed for V8 parity tests");
    assert!(
        out.status.success(),
        "node failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout)
        .trim_end_matches('\n')
        .to_owned()
}

fn assert_v8_parity(name: &str, src: &str) {
    let v8 = run_node(src);
    let interp = run_kodra(src, false);
    let jit = run_kodra(src, true);

    let mut failures = Vec::new();
    match &interp {
        Ok(out) if out == &v8 => {}
        Ok(out) => failures.push(format!(
            "interpreter diverged from V8:\n--- V8 ---\n{v8}\n--- Kodra Interp ---\n{out}"
        )),
        Err(err) => failures.push(format!("interpreter error: {err}")),
    }
    match &jit {
        Ok(out) if out == &v8 => {}
        Ok(out) => failures.push(format!(
            "JIT diverged from V8:\n--- V8 ---\n{v8}\n--- Kodra JIT ---\n{out}"
        )),
        Err(err) => failures.push(format!("JIT error: {err}")),
    }
    if !failures.is_empty() {
        panic!("[{name}] V8 parity failure:\n{}", failures.join("\n\n"));
    }
}

#[test]
fn parity_generators_basic_resume_and_protocols() {
    assert_v8_parity(
        "generators_basic_resume_and_protocols",
        r#"
        const out = [];

        function* counter(start, step = 1) {
          let x = start;
          const a = yield x;
          x += (a ?? step);
          const b = yield x;
          x += (b ?? step);
          yield;
          return x * 10;
        }

        const g = counter(5, 2);
        out.push(JSON.stringify(g.next(999))); // initial arg ignored
        out.push(JSON.stringify(g.next(10)));
        out.push(JSON.stringify(g.next()));
        out.push(JSON.stringify(g.next()));
        out.push(JSON.stringify(g.next())); // already completed

        // Iterable protocol: for..of, spread, Array.from
        function* range(n) {
          for (let i = 0; i < n; i++) yield i * i;
        }
        const collected = [];
        for (const v of range(5)) collected.push(v);
        out.push(collected.join(","));
        out.push([...range(4)].join(","));
        out.push(Array.from(range(3)).join(","));

        // Object & class generator methods
        const obj = {
          prefix: "o:",
          *gen(x) {
            yield this.prefix + x;
            yield this.prefix + (x + 1);
          }
        };
        out.push([...obj.gen(7)].join(","));

        class Seq {
          constructor(base) { this.base = base; }
          *items() {
            yield this.base;
            yield this.base + 1;
          }
          static *pair(a, b) {
            yield a;
            yield b;
          }
        }
        out.push([...new Seq(10).items()].join(","));
        out.push([...Seq.pair("x", "y")].join(","));

        // Prototype chain & Symbol.toStringTag & Symbol.iterator
        const g2 = range(1);
        out.push(g2[Symbol.iterator]() === g2);
        out.push(g2[Symbol.toStringTag]);
        out.push(Object.getPrototypeOf(g2) === range.prototype);
        out.push(g2 instanceof range);

        // Fallback to %GeneratorPrototype% when fn.prototype is not an object
        function* customProto() { yield 42; }
        const genProto = Object.getPrototypeOf(customProto.prototype);
        customProto.prototype = null;
        const g3 = customProto();
        out.push(Object.getPrototypeOf(g3) === genProto);
        out.push(g3.next().value);

        // Calling generator with `new` must throw TypeError
        try {
          new range(1);
          out.push("NO_THROW");
        } catch (e) {
          out.push(e.name);
        }

        // Re-entrancy must throw TypeError
        let selfGen;
        function* reenter() {
          try {
            selfGen.next();
            yield "NO_THROW";
          } catch (e) {
            yield "CAUGHT:" + e.name;
          }
        }
        selfGen = reenter();
        out.push(selfGen.next().value);

        console.log(out.join("\n"));
        "#,
    );
}

#[test]
fn parity_generators_return_throw_and_try_finally() {
    assert_v8_parity(
        "generators_return_throw_and_try_finally",
        r#"
        const out = [];

        // .return() before first .next() (SuspendedStart): body never runs
        let ran = false;
        function* neverStart() {
          ran = true;
          yield 1;
        }
        const g0 = neverStart();
        out.push(JSON.stringify(g0.return("early")));
        out.push(ran);
        out.push(JSON.stringify(g0.next()));

        // .throw() before first .next() (SuspendedStart)
        const g1 = neverStart();
        try {
          g1.throw(new Error("boom0"));
        } catch (e) {
          out.push("start_throw:" + e.message);
        }
        out.push(ran);
        out.push(JSON.stringify(g1.next()));

        // .return() with try/finally yielding inside finally
        const log = [];
        function* withFinally() {
          try {
            log.push("try1");
            yield 1;
            log.push("after_yield1");
          } finally {
            log.push("fin1");
            const r = yield 2;
            log.push("fin2:" + r);
          }
          log.push("after_try");
        }
        const g2 = withFinally();
        out.push(JSON.stringify(g2.next()));
        out.push(JSON.stringify(g2.return("done_val")));
        out.push(JSON.stringify(g2.next("from_fin")));
        out.push(JSON.stringify(g2.next()));
        out.push(log.join("|"));

        // .return() overridden by explicit return inside finally
        function* overrideFinally() {
          try {
            yield 1;
          } finally {
            return "override";
          }
        }
        const g3 = overrideFinally();
        out.push(JSON.stringify(g3.next()));
        out.push(JSON.stringify(g3.return("ignored")));

        // .throw() caught inside try/catch with finally
        const log2 = [];
        function* catchAndFinally() {
          try {
            try {
              yield "a";
            } catch (e) {
              log2.push("caught:" + e);
              yield "b";
            } finally {
              log2.push("inner_fin");
            }
            yield "c";
          } finally {
            log2.push("outer_fin");
          }
        }
        const g4 = catchAndFinally();
        out.push(JSON.stringify(g4.next()));
        out.push(JSON.stringify(g4.throw("err1")));
        out.push(JSON.stringify(g4.next()));
        out.push(JSON.stringify(g4.next()));
        out.push(log2.join("|"));

        // .return() and .throw() on completed generator
        out.push(JSON.stringify(g4.return("after_done")));
        try {
          g4.throw("err_after_done");
        } catch (e) {
          out.push("done_throw:" + e);
        }

        console.log(out.join("\n"));
        "#,
    );
}

#[test]
fn parity_generators_yield_star() {
    assert_v8_parity(
        "generators_yield_star",
        r#"
        const out = [];

        function* inner() {
          const x = yield "i1";
          const y = yield "i2:" + x;
          return "ret:" + y;
        }

        function* outer() {
          yield "o0";
          const r = yield* inner();
          yield "got:" + r;
          yield* [10, 20];
          return "outer_done";
        }

        const g = outer();
        out.push(JSON.stringify(g.next()));
        out.push(JSON.stringify(g.next()));
        out.push(JSON.stringify(g.next("A")));
        out.push(JSON.stringify(g.next("B")));
        out.push(JSON.stringify(g.next()));
        out.push(JSON.stringify(g.next()));
        out.push(JSON.stringify(g.next()));

        // Forwarding .throw() into inner generator
        function* innerCatch() {
          try {
            yield "wait";
          } catch (e) {
            yield "inner_caught:" + e;
          }
          return "recovered";
        }
        function* outerCatch() {
          const r = yield* innerCatch();
          yield "outer_after:" + r;
        }
        const gc = outerCatch();
        out.push(JSON.stringify(gc.next()));
        out.push(JSON.stringify(gc.throw("X")));
        out.push(JSON.stringify(gc.next()));
        out.push(JSON.stringify(gc.next()));

        // Forwarding .return() into inner generator
        const rlog = [];
        function* innerRet() {
          try {
            yield "r1";
          } finally {
            rlog.push("inner_fin");
            yield "r_fin";
          }
        }
        function* outerRet() {
          try {
            yield* innerRet();
          } finally {
            rlog.push("outer_fin");
          }
        }
        const gr = outerRet();
        out.push(JSON.stringify(gr.next()));
        out.push(JSON.stringify(gr.return("stop")));
        out.push(JSON.stringify(gr.next()));
        out.push(rlog.join("|"));

        // Custom iterator with throw missing -> calls return() then throws TypeError
        let retCalled = 0;
        const customIterable = {
          [Symbol.iterator]() {
            return {
              next() { return { value: "custom1", done: false }; },
              return() { retCalled++; return { value: undefined, done: true }; }
            };
          }
        };
        function* outerCustom() {
          try {
            yield* customIterable;
          } catch (e) {
            yield "custom_err:" + e.name;
          }
        }
        const gcu = outerCustom();
        out.push(JSON.stringify(gcu.next()));
        out.push(JSON.stringify(gcu.throw("fail")));
        out.push("retCalled=" + retCalled);

        console.log(out.join("\n"));
        "#,
    );
}

#[test]
fn parity_generators_upvalues_and_gc_stress() {
    assert_v8_parity(
        "generators_upvalues_and_gc_stress",
        r#"
        const out = [];

        // Live mutable upvalues shared between generator and inner closure across yields
        function* sharedState() {
          let count = 0;
          const inc = (d) => { count += d; return count; };
          yield inc;
          count += 10;
          yield count;
          yield inc(5);
          return count;
        }
        const gs = sharedState();
        const incFn = gs.next().value;
        out.push(incFn(1));
        out.push(incFn(2));
        out.push(gs.next().value); // 3 + 10 = 13
        out.push(incFn(4));        // 13 + 4 = 17
        out.push(gs.next().value); // 17 + 5 = 22
        out.push(gs.next().value); // 22

        // GC stress: keep many suspended generators holding objects, strings, closures & handlers
        function* worker(id) {
          const box = { id, label: "item_" + id };
          let acc = id;
          const bump = () => { acc += 1; return acc; };
          try {
            for (let step = 0; step < 3; step++) {
              yield box.label + ":" + step + ":" + bump();
            }
          } finally {
            box.done = true;
          }
          return box.label + ":" + acc + ":" + box.done;
        }

        const gens = [];
        for (let i = 0; i < 40; i++) {
          gens.push(worker(i));
        }

        const results = [];
        for (let round = 0; round < 4; round++) {
          // Allocate lots of garbage between resumptions to trigger GC sweeps
          let trash = [];
          for (let k = 0; k < 400; k++) {
            trash.push({ k, s: "garbage_" + round + "_" + k, arr: [k, k + 1] });
          }
          trash = null;

          for (let i = 0; i < gens.length; i++) {
            const r = gens[i].next();
            if (i === 0 || i === 19 || i === 39) {
              results.push(r.value + "|" + r.done);
            }
          }
        }
        out.push(results.join(";"));

        console.log(out.join("\n"));
        "#,
    );
}

#[test]
fn parity_async_generators_and_for_await() {
    assert_v8_parity(
        "async_generators_and_for_await",
        r#"
        async function* asyncRange(n) {
          for (let i = 1; i <= n; i++) {
            const v = await Promise.resolve(i * 10);
            yield v;
          }
          return "ag_done";
        }

        async function* asyncDelegator() {
          yield await Promise.resolve("start");
          const r = yield* asyncRange(3);
          yield "ret:" + r;
          yield* [100, 200];
        }

        class AsyncBox {
          async *stream() {
            yield "a";
            yield await Promise.resolve("b");
          }
        }

        async function main() {
          const out = [];

          const a1 = [];
          for await (const v of asyncDelegator()) {
            a1.push(v);
          }
          out.push(a1.join(","));

          const a2 = [];
          for await (const v of new AsyncBox().stream()) {
            a2.push(v);
          }
          out.push(a2.join(","));

          // .return() & .throw() on async generator
          const ag = asyncRange(5);
          const r1 = await ag.next();
          const r2 = await ag.return("stopped");
          const r3 = await ag.next();
          out.push(JSON.stringify([r1, r2, r3]));

          async function* agCatch() {
            try {
              yield "ok";
            } catch (e) {
              yield "caught:" + e;
            }
          }
          const ag2 = agCatch();
          const c1 = await ag2.next();
          const c2 = await ag2.throw("errX");
          const c3 = await ag2.next();
          out.push(JSON.stringify([c1, c2, c3]));

          // Regular async function throwing returns rejected promise
          async function failAsync() {
            throw new Error("async_fail");
          }
          try {
            await failAsync();
            out.push("NO_THROW");
          } catch (e) {
            out.push("rejected:" + e.message);
          }

          console.log(out.join("\n"));
        }

        main();
        "#,
    );
}

#[test]
fn parity_class_non_enumerable_methods_and_descriptors() {
    assert_v8_parity(
        "class_non_enumerable_methods_and_descriptors",
        r#"
        const out = [];
        const sym = Symbol("mySym");
        const keyObj = { toString() { return "dynKey"; } };

        class Base {
          static name() { return "baseStaticName"; }
          get prop() { return "baseGetter"; }
        }

        class Demo extends Base {
          constructor(v) {
            super();
            this.ownField = v;
          }
          method() { return this.ownField; }
          get val() { return this.ownField * 2; }
          set val(v) { this.ownField = v; }
          [sym]() { return "symMethod"; }
          [keyObj]() { return "dynMethod"; }
          static staticMethod() { return 7; }
          static get staticAcc() { return 8; }
        }

        const desc = (o, k) => {
          const d = Object.getOwnPropertyDescriptor(o, k);
          return d ? `${!!d.writable},${!!d.enumerable},${!!d.configurable},${typeof d.get},${typeof d.set}` : "none";
        };

        out.push("method:" + desc(Demo.prototype, "method"));
        out.push("val:" + desc(Demo.prototype, "val"));
        out.push("sym:" + desc(Demo.prototype, sym));
        out.push("dynKey:" + desc(Demo.prototype, "dynKey"));
        out.push("ctor:" + desc(Demo.prototype, "constructor"));
        out.push("proto:" + desc(Demo, "prototype"));
        out.push("staticMethod:" + desc(Demo, "staticMethod"));
        out.push("staticAcc:" + desc(Demo, "staticAcc"));

        // Enumerability: Object.keys, for..in, spread
        out.push("protoKeys:" + Object.keys(Demo.prototype).join(","));
        const d = new Demo(5);
        const forInKeys = [];
        for (const k in d) forInKeys.push(k);
        out.push("forIn:" + forInKeys.join(","));
        out.push("spread:" + Object.keys({ ...d }).join(","));

        // Object literal methods & accessors MUST remain enumerable
        const lit = {
          m() { return 1; },
          get g() { return 2; },
          [keyObj]() { return 3; }
        };
        out.push("litKeys:" + Object.keys(lit).sort().join(","));
        out.push("litM:" + desc(lit, "m"));
        out.push("litG:" + desc(lit, "g"));

        // static name() shadows Function.prototype.name getter; subclass gets own name
        out.push("Base.name:" + typeof Base.name + ":" + Base.name());
        out.push("Demo.name:" + Demo.name);
        const xCls2 = class { static name() { return "hi"; } };
        out.push("xCls2.name:" + typeof xCls2.name + ":" + xCls2.name());

        // Own data property shadows prototype getter!
        Object.defineProperty(d, "prop", { value: "ownShadow", writable: true, enumerable: true, configurable: true });
        out.push("shadowGet:" + d.prop);
        d.prop = "updatedShadow";
        out.push("shadowSet:" + d.prop);

        // Non-writable & non-configurable enforcement (sloppy mode)
        const ro = {};
        Object.defineProperty(ro, "x", { value: 10, writable: false, enumerable: true, configurable: false });
        ro.x = 99;
        const delRes = delete ro.x;
        out.push("ro:" + ro.x + ":" + delRes);

        // extends null & invalid extends throws TypeError
        class NullSub extends null {}
        out.push("nullProto:" + Object.getPrototypeOf(NullSub.prototype));
        try {
          class Bad extends 123 {}
          out.push("NO_THROW");
        } catch (e) {
          out.push("badExtends:" + e.name);
        }

        console.log(out.join("\n"));
        "#,
    );
}

#[test]
fn parity_destructuring_iterator_close_and_fn_names() {
    assert_v8_parity(
        "destructuring_iterator_close_and_fn_names",
        r#"
        const out = [];

        // Early finish calls iter.return()
        let closed1 = 0;
        function* g1() {
          try {
            yield 10;
            yield 20;
            yield 30;
          } finally {
            closed1++;
          }
        }
        const [a] = g1();
        out.push("early:" + a + ":" + closed1);

        // Abrupt error in default initializer calls iter.return() and preserves error
        let closed2 = 0;
        function* g2() {
          try {
            yield undefined;
            yield 2;
          } finally {
            closed2++;
          }
        }
        try {
          const [x = (() => { throw new Error("dflt_err"); })()] = g2();
          out.push("NO_THROW:" + x);
        } catch (e) {
          out.push("abrupt:" + e.message + ":" + closed2);
        }

        // Elisions stop stepping iterator once exhausted
        let nextCalls = 0;
        const finiteIter = {
          [Symbol.iterator]() {
            return {
              next() {
                nextCalls++;
                return nextCalls === 1 ? { value: 1, done: false } : { value: undefined, done: true };
              }
            };
          }
        };
        const [, , , elided] = finiteIter;
        out.push("elision:" + elided + ":calls=" + nextCalls);

        // Rest element exhausts iterator without calling return()
        let retCalled = 0;
        const restIter = {
          [Symbol.iterator]() {
            let i = 0;
            return {
              next() { return i < 2 ? { value: ++i, done: false } : { value: undefined, done: true }; },
              return() { retCalled++; return { value: undefined, done: true }; }
            };
          }
        };
        const [first, ...rest] = restIter;
        out.push("rest:" + first + ":" + rest.join(",") + ":ret=" + retCalled);

        // Object destructuring requires object coercible (null/undefined throws TypeError)
        for (const bad of [null, undefined]) {
          try {
            const {} = bad;
            out.push("NO_THROW");
          } catch (e) {
            out.push("objDstr:" + e.name);
          }
        }

        // Anonymous function / arrow / class name inference & fn.length
        const f1 = function() {};
        const f2 = () => {};
        const c1 = class {};
        const c2 = class Named {};
        const f3 = function(a, b = 1, c) {};
        const f4 = function(a, ...rest) {};
        let assigned;
        assigned = function() {};
        const dstrFn = ([cls = class {}, xCls = class X {}, xCls2 = class { static name() {} }, fn = function() {}]) => {
          return [cls.name, xCls.name, typeof xCls2.name, fn.name].join(",");
        };
        out.push([f1.name, f2.name, c1.name, c2.name, assigned.name].join(","));
        out.push([f3.length, f4.length].join(","));
        out.push(dstrFn([]));

        console.log(out.join("\n"));
        "#,
    );
}

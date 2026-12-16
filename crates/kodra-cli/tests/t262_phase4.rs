use kodra_jit::CraneliftJit;
use kodra_vm::Vm;

fn run_both(src: &str) -> String {
    let interp = eval_once(src, false).unwrap_or_else(|e| panic!("interp failed: {e}"));
    let jit = eval_once(src, true).unwrap_or_else(|e| panic!("jit failed: {e}"));
    assert_eq!(interp, jit, "interp vs JIT divergence");
    interp
}

fn eval_once(src: &str, use_jit: bool) -> Result<String, String> {
    let mut vm = Vm::new();
    vm.capture_output = true;
    vm.jit_enabled = use_jit;
    if use_jit {
        vm.set_jit_backend(Box::new(CraneliftJit::new().expect("CraneliftJit init")));
    }
    let val = vm.eval(src).map_err(|e| format!("{e}"))?;
    if vm.output_lines.is_empty() {
        Ok(vm.val_to_rust_string(val))
    } else {
        Ok(vm.output_lines.join("\n"))
    }
}

#[test]
fn phase4_date_complete_es2025() {
    let out = run_both(
        r#"
        const res = [];
        // Constructor metadata & Date.prototype identity
        let protoThrow = false;
        try { Date.prototype.getTime(); } catch (e) { protoThrow = e instanceof TypeError; }
        res.push(
          Date.length + ":" +
          Date.UTC.length + ":" +
          (Date.prototype.constructor === Date) + ":" +
          (Date.prototype.toGMTString === Date.prototype.toUTCString) + ":" +
          protoThrow
        );

        // Multi-arg constructor, 2-digit year mapping, Date.UTC, TimeClip
        const d1 = new Date(2025, 0, 15, 12, 30, 45, 500);
        const d2 = new Date(99, 0, 1);
        const dMax = new Date(8.64e15);
        const dOver = new Date(8.64e15 + 1);
        res.push(
          d1.toISOString() + "|" +
          d2.getUTCFullYear() + "|" +
          Date.UTC(50, 0, 1) + "|" +
          dMax.getTime() + "|" +
          Number.isNaN(dOver.getTime())
        );

        // Date.parse: ISO-8601 extended years, -000000 rejection, RFC-2822 / toUTCString round-trip
        const pExtPos = Date.parse("+010000-01-01T00:00:00.000Z");
        const pExtNeg = Date.parse("-000001-01-01T00:00:00.000Z");
        const pNegZero = Date.parse("-000000-01-01T00:00:00.000Z");
        const rtUtc = Date.parse(d1.toUTCString());
        const rtStr = Date.parse(d1.toString());
        res.push(
          new Date(pExtPos).toISOString() + "|" +
          new Date(pExtNeg).toISOString() + "|" +
          Number.isNaN(pNegZero) + "|" +
          (rtUtc === d1.getTime() - 500) + "|" +
          (rtStr === d1.getTime() - 500)
        );

        // Getters & Setters + invalid-date valueOf side-effect preservation
        const d3 = new Date(0);
        d3.setUTCFullYear(2024, 1, 29); // leap day
        d3.setUTCHours(23, 59, 58, 123);
        res.push(
          d3.getUTCFullYear() + "-" + d3.getUTCMonth() + "-" + d3.getUTCDate() + "-" +
          d3.getUTCDay() + "-" + d3.getUTCHours() + ":" + d3.getUTCMinutes() + ":" +
          d3.getUTCSeconds() + "." + d3.getUTCMilliseconds() + "|yr=" + d3.getYear()
        );

        const dInv = new Date(NaN);
        const rInv = dInv.setDate({
          valueOf() { dInv.setTime(0); return 1; }
        });
        res.push(Number.isNaN(rInv) + ":" + dInv.getTime());

        // toISOString RangeError on NaN, generic toJSON, [Symbol.toPrimitive]
        let isoRange = false;
        try { new Date(NaN).toISOString(); } catch (e) { isoRange = e instanceof RangeError; }
        const jNull = Date.prototype.toJSON.call({ valueOf() { return NaN; } });
        const jOk = Date.prototype.toJSON.call({ toISOString() { return "custom-iso"; } });
        let primBad = false;
        try { d1[Symbol.toPrimitive]("boolean"); } catch (e) { primBad = e instanceof TypeError; }
        res.push(
          isoRange + "|" +
          String(jNull) + "|" +
          jOk + "|" +
          (typeof d1[Symbol.toPrimitive]("default")) + ":" +
          (typeof d1[Symbol.toPrimitive]("number")) + ":" +
          primBad
        );

        res.join("\n");
        "#,
    );
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines[0], "7:7:true:true:true");
    assert_eq!(
        lines[1],
        "2025-01-15T12:30:45.500Z|1999|-631152000000|8640000000000000|true"
    );
    assert_eq!(
        lines[2],
        "+010000-01-01T00:00:00.000Z|-000001-01-01T00:00:00.000Z|true|true|true"
    );
    assert_eq!(lines[3], "2024-1-29-4-23:59:58.123|yr=124");
    assert_eq!(lines[4], "true:0");
    assert_eq!(lines[5], "true|null|custom-iso|string:number:true");
}

#[test]
fn phase4_object_descriptors_integrity_arguments_and_proto_cycle() {
    let out = run_both(
        r#"
        const res = [];
        // Omitted descriptor fields default to false on new property
        const o = {};
        Object.defineProperty(o, "x", { value: 7 });
        const dx = Object.getOwnPropertyDescriptor(o, "x");
        res.push(dx.value + ":" + dx.writable + ":" + dx.enumerable + ":" + dx.configurable);

        // Validation errors: mixed data+accessor, non-callable getter, non-configurable redef, non-extensible
        let errs = 0;
        try { Object.defineProperty({}, "a", { value: 1, get() {} }); } catch (e) { if (e instanceof TypeError) errs++; }
        try { Object.defineProperty({}, "a", { get: 123 }); } catch (e) { if (e instanceof TypeError) errs++; }
        try { Object.defineProperty(o, "x", { configurable: true }); } catch (e) { if (e instanceof TypeError) errs++; }
        try { Object.defineProperty(o, "x", { value: 8 }); } catch (e) { if (e instanceof TypeError) errs++; }
        const ne = Object.preventExtensions({ a: 1 });
        try { Object.defineProperty(ne, "b", { value: 2 }); } catch (e) { if (e instanceof TypeError) errs++; }
        try { Object.create(42); } catch (e) { if (e instanceof TypeError) errs++; }
        res.push("errs=" + errs);

        // Atomic 2-pass Object.defineProperties (if 2nd desc invalid, 1st not applied)
        const target = {};
        let dpThrew = false;
        try {
          Object.defineProperties(target, {
            first: { value: 1, enumerable: true },
            second: 99
          });
        } catch (e) {
          dpThrew = e instanceof TypeError;
        }
        res.push(dpThrew + ":" + ("first" in target));

        // Object.isSealed / Object.isFrozen per-property inspection
        const sObj = {};
        Object.defineProperty(sObj, "p", { value: 1, writable: true, configurable: false });
        Object.preventExtensions(sObj);
        const fObj = {};
        Object.defineProperty(fObj, "p", { value: 1, writable: false, configurable: false });
        Object.preventExtensions(fObj);
        res.push(
          Object.isSealed(sObj) + ":" + Object.isFrozen(sObj) + "|" +
          Object.isSealed(fObj) + ":" + Object.isFrozen(fObj)
        );

        // Object.prototype.toString.call(arguments) and non-enumerable arguments.length
        function checkArgs() {
          return Object.prototype.toString.call(arguments) + ":" +
            Object.getOwnPropertyDescriptor(arguments, "length").enumerable + ":" +
            Object.keys(arguments).join(",");
        }
        res.push(checkArgs("a", "b"));

        // Symbol insertion order preserved across data -> accessor conversion
        const symA = Symbol("a");
        const symB = Symbol("b");
        const so = {};
        so[symA] = 1;
        so[symB] = 2;
        Object.defineProperty(so, symA, { get() { return 10; } });
        const syms = Object.getOwnPropertySymbols(so);
        res.push((syms[0] === symA) + ":" + (syms[1] === symB) + ":" + so[symA]);

        // Prototype cycle detection via Object.setPrototypeOf & __proto__
        const root = {};
        const child = Object.create(root);
        let cyc1 = false, cyc2 = false;
        try { Object.setPrototypeOf(root, child); } catch (e) { cyc1 = e instanceof TypeError; }
        try { root.__proto__ = child; } catch (e) { cyc2 = e instanceof TypeError; }
        res.push(cyc1 + ":" + cyc2);

        // Array element defineProperty at dense boundary shadows Array.prototype[0] getter & preserves descriptor
        const arr = [];
        Object.defineProperty(arr, "0", { value: 20, writable: true, enumerable: true, configurable: false });
        let redefThrew = false;
        try { Object.defineProperty(arr, "0", { configurable: true }); } catch (e) { redefThrew = e instanceof TypeError; }
        const d0 = Object.getOwnPropertyDescriptor(arr, "0");
        res.push(redefThrew + ":" + arr.length + ":" + arr[0] + ":" + d0.configurable);

        res.join("\n");
        "#,
    );
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines[0], "7:false:false:false");
    assert_eq!(lines[1], "errs=6");
    assert_eq!(lines[2], "true:false");
    assert_eq!(lines[3], "true:false|true:true");
    assert_eq!(lines[4], "[object Arguments]:false:0,1");
    assert_eq!(lines[5], "true:true:10");
    assert_eq!(lines[6], "true:true");
    assert_eq!(lines[7], "true:1:20:false");
}

#[test]
fn phase4_array_from_async_and_string_iteration() {
    let out = run_both(
        r#"
        // String iteration via Array.from & Object.groupBy
        console.log("fromStr=" + Array.from("abcd").join("-"));
        const grp = Object.groupBy("abca", ch => (ch === "a" ? "a" : "other"));
        console.log("groupStr=" + grp.a.join("") + "|" + grp.other.join(""));

        // Array.fromAsync on async iterable
        const asyncIter = {
          [Symbol.asyncIterator]() {
            let i = 0;
            return {
              next() {
                if (i < 3) {
                  const v = ++i;
                  return Promise.resolve({ value: v * 10, done: false });
                }
                return Promise.resolve({ value: undefined, done: true });
              }
            };
          }
        };
        Array.fromAsync(asyncIter, (x, idx) => Promise.resolve(x + idx)).then(a => {
          console.log("fromAsyncIter=" + a.join(","));
        });

        // Array.fromAsync on sync iterable of Promises
        Array.fromAsync([Promise.resolve(1), 2, Promise.resolve(3)], v => v * 2).then(a => {
          console.log("fromAsyncSync=" + a.join(","));
        });

        // Array.fromAsync on array-like + rejection on invalid mapfn
        Array.fromAsync({ length: 2, 0: Promise.resolve("x"), 1: "y" }).then(a => {
          console.log("fromAsyncLike=" + a.join(":"));
        });
        Array.fromAsync([1], 123).then(
          () => console.log("badMap=UNEXPECTED"),
          e => console.log("badMap=" + (e instanceof TypeError))
        );
        "#,
    );
    let lines: Vec<&str> = out.lines().collect();
    assert!(lines.contains(&"fromStr=a-b-c-d"), "got: {out}");
    assert!(lines.contains(&"groupStr=aa|bc"), "got: {out}");
    assert!(lines.contains(&"fromAsyncIter=10,21,32"), "got: {out}");
    assert!(lines.contains(&"fromAsyncSync=2,4,6"), "got: {out}");
    assert!(lines.contains(&"fromAsyncLike=x:y"), "got: {out}");
    assert!(lines.contains(&"badMap=true"), "got: {out}");
}

#[test]
fn phase4_promise_combinators_keyed_finally_subclass_and_aggregate_error() {
    let out = run_both(
        r#"
        // Promise.withResolvers + async deferred Promise.all / race / allSettled / any
        const d1 = Promise.withResolvers();
        const d2 = Promise.withResolvers();
        Promise.all([d1.promise, d2.promise]).then(v => console.log("all=" + v.join(",")));
        Promise.race([d2.promise, d1.promise]).then(v => console.log("race=" + v));
        d2.resolve("B");
        d1.resolve("A");

        Promise.allSettled([Promise.resolve(1), Promise.reject("err")]).then(r => {
          console.log("settled=" + r[0].status + ":" + r[0].value + "|" + r[1].status + ":" + r[1].reason);
        });

        Promise.any([Promise.reject("e1"), Promise.reject("e2")]).then(
          () => console.log("any=UNEXPECTED"),
          e => console.log("any=" + (e instanceof AggregateError) + ":" + (e instanceof Error) + ":" + e.errors.join(","))
        );

        // Promise.try
        Promise.try((a, b) => a + b, 20, 22).then(v => console.log("tryOk=" + v));
        Promise.try(() => { throw new RangeError("boom"); }).then(
          () => console.log("tryErr=UNEXPECTED"),
          e => console.log("tryErr=" + (e instanceof RangeError) + ":" + e.message)
        );

        // Promise.allKeyed & Promise.allSettledKeyed (null-prototype results)
        Promise.allKeyed({ x: Promise.resolve(10), y: 20 }).then(o => {
          console.log("allKeyed=" + (Object.getPrototypeOf(o) === null) + ":" + o.x + ":" + o.y);
        });
        Promise.allSettledKeyed({ ok: Promise.resolve(1), bad: Promise.reject("no") }).then(o => {
          console.log("settledKeyed=" + (Object.getPrototypeOf(o) === null) + ":" + o.ok.status + ":" + o.bad.reason);
        });

        // Promise.prototype.finally preserves value/reason and invokes 1-arg then
        let finRan = 0;
        Promise.resolve(99).finally(() => { finRan++; }).then(v => console.log("finFul=" + v + ":" + finRan));
        Promise.reject("fail").finally(() => { finRan++; }).then(
          () => {},
          r => console.log("finRej=" + r + ":" + finRan)
        );

        // Subclass `class Custom extends Promise {}` with default constructor
        class Custom extends Promise {}
        const cw = Promise.withResolvers.call(Custom);
        console.log("sub=" + (cw.promise instanceof Custom) + ":" + (cw.promise.constructor === Custom));
        Promise.all.call(Custom, [1, 2]).then(v => console.log("subAll=" + v.join("+")));

        // Resolve element function length/name configurability (`delete fn.length`)
        let capFn;
        function NotPromise(exec) { exec(() => {}, () => {}); }
        NotPromise.resolve = v => v;
        Promise.all.call(NotPromise, [{ then(f) { capFn = f; } }]);
        const hadBefore = Object.prototype.hasOwnProperty.call(capFn, "length");
        delete capFn.length;
        const hadAfter = Object.prototype.hasOwnProperty.call(capFn, "length");
        console.log("cfgLen=" + hadBefore + ":" + hadAfter + ":" + (Object.getOwnPropertyDescriptor(capFn, "length") === undefined));
        "#,
    );
    let lines: Vec<&str> = out.lines().collect();
    assert!(lines.contains(&"all=A,B"), "got: {out}");
    assert!(lines.contains(&"race=B"), "got: {out}");
    assert!(lines.contains(&"settled=fulfilled:1|rejected:err"), "got: {out}");
    assert!(lines.contains(&"any=true:true:e1,e2"), "got: {out}");
    assert!(lines.contains(&"tryOk=42"), "got: {out}");
    assert!(lines.contains(&"tryErr=true:boom"), "got: {out}");
    assert!(lines.contains(&"allKeyed=true:10:20"), "got: {out}");
    assert!(lines.contains(&"settledKeyed=true:fulfilled:no"), "got: {out}");
    assert!(lines.contains(&"finFul=99:2"), "got: {out}");
    assert!(lines.contains(&"finRej=fail:2"), "got: {out}");
    assert!(lines.contains(&"sub=true:true"), "got: {out}");
    assert!(lines.contains(&"subAll=1+2"), "got: {out}");
    assert!(lines.contains(&"cfgLen=true:false:true"), "got: {out}");
}

#[test]
fn phase4_error_stack_math_sum_precise_json_and_string_match_all() {
    let out = run_both(
        r#"
        const res = [];
        // Error.prototype.stack accessor getter/setter without infinite recursion
        const stackDesc = Object.getOwnPropertyDescriptor(Error.prototype, "stack");
        const err = new Error("oops");
        const initialStack = typeof err.stack;
        err.stack = "custom-stack-1";
        err.stack = "custom-stack-2";
        let primErrThrow = false;
        try { stackDesc.get.call(42); } catch (e) { primErrThrow = e instanceof TypeError; }
        const plainStack = stackDesc.get.call({});
        res.push(
          (typeof stackDesc.get) + ":" + (typeof stackDesc.set) + ":" +
          initialStack + ":" + err.stack + ":" + primErrThrow + ":" + String(plainStack)
        );

        // Math.sumPrecise exact Kulisch summation
        const cancel = Math.sumPrecise([1e20, 1, -1e20]);
        const noOverflow = Math.sumPrecise([1e308, 1e308, -1e308, -1e308]);
        const negZero = Object.is(Math.sumPrecise([]), -0) && Object.is(Math.sumPrecise([-0, -0]), -0);
        const posZero = Object.is(Math.sumPrecise([-0, 0]), 0);
        const infNan = Number.isNaN(Math.sumPrecise([Infinity, -Infinity]));
        res.push(cancel + ":" + noOverflow + ":" + negZero + ":" + posZero + ":" + infNan);

        // JSON.parse reviver 3rd arg context.source & JSON.stringify own getter + Date.toJSON
        const sources = [];
        JSON.parse('{"a": 1.00, "b": [true]}', (k, v, ctx) => {
          if (k === "a" || k === "0" || k === "b") {
            sources.push(k + "=" + (ctx && "source" in ctx ? ctx.source : "NONE"));
          }
          return v;
        });
        const withGetter = {};
        Object.defineProperty(withGetter, "g", { get() { return 42; }, enumerable: true });
        withGetter.d = new Date(0);
        res.push(sources.join(",") + "|" + JSON.stringify(withGetter));

        // String.prototype.matchAll iterator + Symbol dispatch
        const it = "a1b2".matchAll(/([a-z])(\d)/g);
        const m1 = it.next();
        const m2 = it.next();
        const m3 = it.next();
        const customMatcher = { [Symbol.match](s) { return "matched:" + s; } };
        res.push(
          m1.value[0] + "/" + m1.value[1] + "/" + m1.value[2] + "|" +
          m2.value[0] + "|" + m3.done + "|" +
          "hi".match(customMatcher)
        );

        res.join("\n");
        "#,
    );
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines[0], "function:function:string:custom-stack-2:true:undefined");
    assert_eq!(lines[1], "1:0:true:true:true");
    assert_eq!(
        lines[2],
        "a=1.00,0=true,b=NONE|{\"g\":42,\"d\":\"1970-01-01T00:00:00.000Z\"}"
    );
    assert_eq!(lines[3], "a1/a/1|b2|true|matched:hi");
}

#[test]
fn es2025_finalization_registry_gc_cleanup_and_unregister() {
    let mut vm = Vm::new();
    vm.capture_output = true;
    vm.eval(
        r#"
        const log = [];
        globalThis.__log = log;
        const reg = new FinalizationRegistry((held) => {
          log.push("finalized:" + held);
        });
        globalThis.__reg = reg;

        // Error checks: requires new, callable callback, object/unregistered symbol target, target !== heldValue
        let errs = 0;
        try { FinalizationRegistry(() => {}); } catch (e) { if (e instanceof TypeError) errs++; }
        try { new FinalizationRegistry(123); } catch (e) { if (e instanceof TypeError) errs++; }
        try { reg.register(42, "h"); } catch (e) { if (e instanceof TypeError) errs++; }
        try { reg.register(Symbol.for("registered"), "h"); } catch (e) { if (e instanceof TypeError) errs++; }
        const same = {};
        try { reg.register(same, same); } catch (e) { if (e instanceof TypeError) errs++; }
        try { reg.register({}, "h", 99); } catch (e) { if (e instanceof TypeError) errs++; }
        try { reg.unregister(99); } catch (e) { if (e instanceof TypeError) errs++; }
        log.push("errs=" + errs);
        log.push("tag=" + Object.prototype.toString.call(reg));

        // Register 3 targets: 1 stays alive, 1 dies and fires callback, 1 unregistered before GC
        globalThis.__alive = { id: "alive" };
        const tok = {};
        reg.register(globalThis.__alive, "alive-held");
        (() => {
          const dead = { id: "dead" };
          const cancelled = { id: "cancelled" };
          reg.register(dead, "dead-held");
          reg.register(cancelled, "cancelled-held", tok);
        })();
        log.push("unreg1=" + reg.unregister(tok));
        log.push("unreg2=" + reg.unregister(tok));
        "#,
    )
    .unwrap();

    // Trigger exact mark-sweep GC and drain finalizers!
    let stats = vm.collect_garbage();
    assert!(stats.freed_objects > 0);
    vm.drain_microtasks();

    let out = vm.eval("globalThis.__log.join('|')").unwrap();
    assert_eq!(
        vm.val_to_rust_string(out),
        "errs=7|tag=[object FinalizationRegistry]|unreg1=true|unreg2=false|finalized:dead-held"
    );

    // Now drop __alive, collect again, verify its callback fires!
    vm.eval("globalThis.__alive = null;").unwrap();
    vm.collect_garbage();
    vm.drain_microtasks();
    let out2 = vm.eval("globalThis.__log.join('|')").unwrap();
    assert_eq!(
        vm.val_to_rust_string(out2),
        "errs=7|tag=[object FinalizationRegistry]|unreg1=true|unreg2=false|finalized:dead-held|finalized:alive-held"
    );
}

#[test]
fn es2026_using_await_using_disposable_stacks_and_suppressed_error() {
    let out = run_both(
        r#"
        const log = [];

        // 1. Sync `using`: LIFO order, null/undefined allowed, fn-name inference, SuppressedError on throw
        {
          using a = { [Symbol.dispose]() { log.push("a"); } };
          using b = null;
          using c = undefined;
          using d = { [Symbol.dispose]() { log.push("d"); } };
          log.push("body:" + (b === null) + ":" + (c === undefined));
        }

        // 2. Sync `using` SuppressedError chaining when body throws AND disposers throw
        try {
          using r1 = { [Symbol.dispose]() { throw "e1"; } };
          using r2 = { [Symbol.dispose]() { throw "e2"; } };
          throw "bodyErr";
        } catch (e) {
          log.push(
            "sup=" + (e instanceof SuppressedError) + ":" + (e instanceof Error) + ":" +
            e.error + ":" + (e.suppressed instanceof SuppressedError) + ":" +
            e.suppressed.error + ":" + e.suppressed.suppressed
          );
        }

        // 3. `for (using x of ...)` disposes per iteration including on break
        const iterLog = [];
        const makeRes = (n) => ({ n, [Symbol.dispose]() { iterLog.push("disp:" + n); } });
        for (using r of [makeRes(1), makeRes(2), makeRes(3)]) {
          iterLog.push("use:" + r.n);
          if (r.n === 2) break;
        }
        log.push("forOf=" + iterLog.join(","));

        // 4. DisposableStack (use, adopt, defer, move, disposed)
        const s1 = new DisposableStack();
        const dsLog = [];
        s1.defer(() => dsLog.push("defer1"));
        const adopted = s1.adopt("val", (v) => dsLog.push("adopt:" + v));
        s1.use({ [Symbol.dispose]() { dsLog.push("use1"); } });
        const s2 = s1.move();
        dsLog.push("s1Disposed=" + s1.disposed + ":s2Disposed=" + s2.disposed + ":adopted=" + adopted);
        s2.dispose();
        dsLog.push("after=" + s2.disposed + ":tag=" + Object.prototype.toString.call(s2));
        log.push("ds=" + dsLog.join(","));

        // 5. Async `await using` + AsyncDisposableStack
        async function runAsync() {
          const alog = [];
          {
            await using x = { [Symbol.asyncDispose]() { return Promise.resolve().then(() => alog.push("ax")); } };
            await using y = { [Symbol.dispose]() { alog.push("sy"); } };
            await using z = null;
            alog.push("abody");
          }
          const as1 = new AsyncDisposableStack();
          as1.defer(() => Promise.resolve().then(() => alog.push("adefer")));
          as1.use({ [Symbol.asyncDispose]() { return Promise.resolve().then(() => alog.push("ause")); } });
          await as1.disposeAsync();
          alog.push("adisposed=" + as1.disposed);
          console.log("async=" + alog.join(","));
        }
        console.log(log.join("\n"));
        runAsync();
        "#,
    );
    let lines: Vec<&str> = out.lines().collect();
    assert!(lines.contains(&"body:true:true"), "got: {out}");
    assert!(lines.contains(&"d"), "got: {out}");
    assert!(lines.contains(&"a"), "got: {out}");
    assert!(lines.contains(&"sup=true:true:e1:true:e2:bodyErr"), "got: {out}");
    assert!(lines.contains(&"forOf=use:1,disp:1,use:2,disp:2"), "got: {out}");
    assert!(
        lines.contains(&"ds=s1Disposed=true:s2Disposed=false:adopted=val,use1,adopt:val,defer1,after=true:tag=[object DisposableStack]"),
        "got: {out}"
    );
    assert!(
        lines.contains(&"async=abody,sy,ax,ause,adefer,adisposed=true"),
        "got: {out}"
    );
}

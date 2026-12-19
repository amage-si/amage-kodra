use kodra_ast::Atom;
use kodra_vm::modules::eval_module_source;
use kodra_vm::{
    BaseRuntimeImage, EvalSource, InMemoryModuleLoader, JitBackend, JitFn, SandboxConfig, Value, Vm,
};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

fn eval_named(vm: &mut Vm, filename: &str, src: &str) -> Result<Value, kodra_vm::RuntimeError> {
    vm.eval_with_source(EvalSource::js(filename, src))
}

fn eval_str(vm: &mut Vm, src: &str) -> String {
    let v = vm.eval(src).unwrap_or_else(|e| panic!("eval failed: {e}"));
    vm.val_to_rust_string(v)
}

// ============================================================================
// 1. Bug C3 — Intermediate `FLAG_IS_PROTO` Marking (3-level & 4-level chains)
// ============================================================================

#[test]
fn bug_c3_three_level_object_create_proto_shadowing() {
    let mut vm = Vm::new();
    let res = eval_str(
        &mut vm,
        r#"
        const base = { x: 1, y: 10 };
        const mid = Object.create(base);
        const leaf = Object.create(mid);

        function readX(o) { return o.x; }
        function readY(o) { return o.y; }

        let before = 0;
        for (let i = 0; i < 20; i++) {
            before += readX(leaf) + readY(leaf);
        }

        // Shadow on intermediate prototype `mid`!
        mid.x = 999;
        const afterMidShadow = readX(leaf);
        const yStillBase = readY(leaf);

        // 4-level chain: a -> b -> c -> d
        const a = { k: 5 };
        const b = Object.create(a);
        const c = Object.create(b);
        const d = Object.create(c);
        function readK(o) { return o.k; }
        const k1 = readK(d) + readK(d) + readK(d);
        b.k = 42;
        const k2 = readK(d);
        c.k = 777;
        const k3 = readK(d);

        JSON.stringify({ before, afterMidShadow, yStillBase, k1, k2, k3 });
        "#,
    );
    assert_eq!(
        res,
        r#"{"before":220,"afterMidShadow":999,"yStillBase":10,"k1":15,"k2":42,"k3":777}"#
    );

    // Verify intermediate `mid` is genuinely flagged with `FLAG_IS_PROTO`
    let mid_atom = vm.intern_atom("mid");
    let mid_oid = vm
        .get_global(mid_atom)
        .and_then(Value::as_obj_id)
        .expect("mid global");
    assert!(vm.heap.is_proto(mid_oid), "mid must have FLAG_IS_PROTO set");
}

#[test]
fn bug_c3_proxy_in_intermediate_proto_chain_aborts_caching() {
    let mut vm = Vm::new();
    let res = eval_str(
        &mut vm,
        r#"
        let flag = 1;
        const base = { v: 100 };
        const midProxy = new Proxy(base, {
            get(target, prop, recv) {
                return prop === "v" ? flag * 10 : Reflect.get(target, prop, recv);
            }
        });
        const leaf = Object.create(midProxy);
        function readV(o) { return o.v; }
        const r1 = readV(leaf);
        flag = 7;
        const r2 = readV(leaf);
        r1 + "," + r2;
        "#,
    );
    assert_eq!(res, "10,70");
}

// ============================================================================
// 2. Bug C4 — `accessor_atoms_bloom` False Negative & Tracked Accessors
// ============================================================================

#[test]
fn bug_c4_accessor_bloom_delete_and_reinsert_no_false_negative() {
    let mut vm = Vm::new();
    let res = eval_str(
        &mut vm,
        r#"
        const o1 = {};
        Object.defineProperty(o1, "alpha_c4", {
            get() { return 11; },
            configurable: true,
        });
        const k1 = "alpha" + "_c4";
        const v1 = o1[k1];
        const delOk = delete o1[k1];
        const v1After = o1[k1];

        // Define accessor on a fresh atom after dynamic delete
        const o2 = {};
        Object.defineProperty(o2, "beta_c4_unique_key", {
            get() { return 77; },
            configurable: true,
        });
        function readBeta(o) { return o.beta_c4_unique_key; }
        const v2 = readBeta(o2);

        // Touch lazy Web API prototypes (Headers/URL/ReadableStream) and verify accessors stay tracked
        const h = new Headers({ "x-test": "1" });
        const u = new URL("https://example.com/a");
        const rs = new ReadableStream();

        JSON.stringify({
            v1,
            delOk,
            v1After: v1After === undefined,
            v2,
            hVal: h.get("x-test"),
            uHost: u.hostname,
            rsLocked: rs.locked,
        });
        "#,
    );
    assert_eq!(
        res,
        r#"{"v1":11,"delOk":true,"v1After":true,"v2":77,"hVal":"1","uHost":"example.com","rsLocked":false}"#
    );
}

#[test]
fn bug_c4_untracked_accessor_mismatch_triggers_check_all() {
    let mut vm = Vm::new();
    vm.eval("globalThis.targetObj = { a: 1 };").unwrap();
    let target_atom = vm.intern_atom("targetObj");
    let target_oid = vm.get_global(target_atom).unwrap().as_obj_id().unwrap();
    let getter = vm.eval("(function() { return 4242; })").unwrap();

    // Simulate an external crate inserting directly into `heap.accessors` after a deletion
    // so `accessors.len()` differs from `accessors_tracked_len` without bloom update.
    let prop_atom = vm.intern_atom("sneaky_c4_prop");
    vm.heap.accessors.insert(
        (target_oid, prop_atom),
        kodra_vm::heap::Accessor {
            getter: Some(getter),
            setter: None,
        },
    );
    let got = eval_str(&mut vm, "targetObj.sneaky_c4_prop");
    assert_eq!(got, "4242");
}

// ============================================================================
// 3. Bug A2 — `for..of` `.return()` Check & Mid-Loop Index Getters
// ============================================================================

#[test]
fn bug_a2_for_of_array_iterator_return_and_object_proto_return() {
    let mut vm = Vm::new();
    assert_eq!(vm.array_iter_clean_epoch, vm.proto_epoch);

    let res = eval_str(
        &mut vm,
        r#"
        let calls = 0;
        const arrIterProto = Object.getPrototypeOf([][Symbol.iterator]());
        arrIterProto.return = function() {
            calls++;
            return { value: undefined, done: true };
        };
        let seen = [];
        for (const x of [10, 20, 30]) {
            seen.push(x);
            if (x === 20) break;
        }
        delete arrIterProto.return;
        JSON.stringify({ calls, seen });
        "#,
    );
    assert_eq!(res, r#"{"calls":1,"seen":[10,20]}"#);
    // Clean again after deleting `.return`!
    assert_eq!(vm.array_iter_clean_epoch, vm.proto_epoch);

    // Also test `Object.prototype.return` invalidation!
    let res2 = eval_str(
        &mut vm,
        r#"
        let objCalls = 0;
        Object.prototype.return = function() {
            objCalls++;
            return { value: undefined, done: true };
        };
        for (const x of [1, 2, 3]) {
            break;
        }
        delete Object.prototype.return;
        objCalls;
        "#,
    );
    assert_eq!(res2, "1");
    assert_eq!(vm.array_iter_clean_epoch, vm.proto_epoch);
}

#[test]
fn bug_a2_for_of_mid_loop_index_getter_and_materialized_iter() {
    let mut vm = Vm::new();
    let res = eval_str(
        &mut vm,
        r#"
        const arr = [1, 2, 3];
        const out = [];
        for (const x of arr) {
            out.push(x);
            if (x === 1) {
                Object.defineProperty(arr, 1, {
                    get() { return 99; },
                    configurable: true,
                });
            }
        }
        JSON.stringify(out);
        "#,
    );
    assert_eq!(res, "[1,99,3]");

    // Directly test `jit_materialize_array_iter` + `iter_next` on an array with index getter
    let arr_val = vm
        .eval(
            r#"
            const a = [10, 20, 30];
            Object.defineProperty(a, 1, { get() { return 777; }, configurable: true });
            a;
            "#,
        )
        .unwrap();
    let iter_bits = kodra_vm::jit_fastpaths::jit_materialize_array_iter(
        &mut vm as *mut Vm,
        arr_val.bits(),
        1,
    );
    let iter_val = Value::from_bits(iter_bits);
    let (v1, done1) = vm.iter_next(iter_val).expect("iter_next step 1");
    assert!(!done1);
    assert_eq!(v1.as_int(), Some(777));
    let (v2, done2) = vm.iter_next(iter_val).expect("iter_next step 2");
    assert!(!done2);
    assert_eq!(v2.as_int(), Some(30));
    let (_, done3) = vm.iter_next(iter_val).expect("iter_next step 3");
    assert!(done3);
}

// ============================================================================
// 4. Bug A3 — No False OOM `KODRA_E8003` Under `max_heap_bytes`
// ============================================================================

#[test]
fn bug_a3_no_false_oom_on_transient_alloc_under_max_heap_bytes() {
    let mut vm = Vm::new();
    vm.configure_sandbox(SandboxConfig {
        max_heap_bytes: Some(2 * 1024 * 1024),
        ..SandboxConfig::default()
    });
    let res = eval_str(
        &mut vm,
        r#"
        function makePair(i) {
            return { a: i, b: i + 1 };
        }
        function runLoop() {
            let acc = 0;
            for (let i = 0; i < 30000; i++) {
                const p = makePair(i);
                acc += p.a & 7;
            }
            return acc;
        }
        runLoop();
        "#,
    );
    assert_eq!(res, "105000");

    // Verify `refill_jit_obj_slab` sets `gc_requested = 1` without prematurely flagging OOM
    let mut vm2 = Vm::new();
    vm2.configure_sandbox(SandboxConfig {
        max_heap_bytes: Some(64 * 1024),
        ..SandboxConfig::default()
    });
    vm2.heap.allocated_bytes = 60 * 1024;
    vm2.heap.oom_triggered = false;
    vm2.gc_requested = 0;
    let count = vm2.refill_jit_obj_slab();
    assert_eq!(count, 256);
    assert_eq!(vm2.gc_requested, 1, "refill must request rescue GC");
    assert!(
        !vm2.heap.oom_triggered,
        "refill must NOT prematurely set oom_triggered before rescue GC"
    );

    // Genuine retained OOM must still fail with KODRA_E8003
    let mut vm3 = Vm::new();
    vm3.configure_sandbox(SandboxConfig {
        max_heap_bytes: Some(512 * 1024),
        ..SandboxConfig::default()
    });
    let err = vm3
        .eval("const hold = []; for (let i = 0; i < 100000; i++) hold.push({ a: i, b: i + 1 });")
        .expect_err("genuine retained OOM must fail");
    assert_eq!(err.code, Some("KODRA_E8003"));
}

// ============================================================================
// 5. Bug M2 (Mixed Pos+Neg PropIc), Bug M3, & Bug C1 (Nested try/finally)
// ============================================================================

#[test]
fn bug_m2_mixed_positive_and_negative_prop_ic() {
    let mut vm = Vm::new();
    let res = eval_str(
        &mut vm,
        r#"
        const proto = { tag: 20 };
        const aMissing = { a: 1 };
        const bOwn = { tag: 10 };
        const cMissing = { c: 2 };
        const dProto = Object.create(proto);

        // Missing-first (state 5 -> 4)
        function readNegFirst(o) { return o.tag; }
        const n1 = readNegFirst(aMissing);
        const n2 = readNegFirst(bOwn);
        const n3 = readNegFirst(cMissing);
        const n4 = readNegFirst(dProto);

        // Positive-first (state 1 -> 4)
        function readPosFirst(o) { return o.tag; }
        const p1 = readPosFirst(bOwn);
        const p2 = readPosFirst(aMissing);
        const p3 = readPosFirst(dProto);
        const p4 = readPosFirst(cMissing);

        // Mutate prototype & verify mixed PIC epoch guard invalidates stale proto/missing entries
        proto.tag = 99;
        const afterProto = readNegFirst(dProto) + "," + readPosFirst(dProto);
        const stillOwn = readNegFirst(bOwn) + "," + readPosFirst(bOwn);
        const stillMissing = (readNegFirst(aMissing) === undefined) + "," + (readPosFirst(cMissing) === undefined);

        JSON.stringify({
            neg: [n1 === undefined, n2, n3 === undefined, n4],
            pos: [p1, p2 === undefined, p3, p4 === undefined],
            afterProto,
            stillOwn,
            stillMissing,
        });
        "#,
    );
    assert_eq!(
        res,
        r#"{"neg":[true,10,true,20],"pos":[10,true,20,true],"afterProto":"99,99","stillOwn":"10,10","stillMissing":"true,true"}"#
    );

    // Assert the PropIc for `readNegFirst` & `readPosFirst` actually reached mixed `state == 4`
    let mut found_mixed_pic = 0usize;
    for ch in &vm.program.chunks {
        for ic in &ch.prop_ics {
            if ic.state == 4 && ic.pic_len >= 3 {
                let slice = &ic.entries[..ic.pic_len as usize];
                let has_pos = slice.iter().any(|e| e.kind == 1 || e.kind == 3);
                let has_neg = slice.iter().any(|e| e.kind == 2);
                if has_pos && has_neg {
                    found_mixed_pic += 1;
                }
            }
        }
    }
    assert!(
        found_mixed_pic >= 2,
        "expected >= 2 mixed positive+negative PICs (state == 4), found {found_mixed_pic}"
    );
}

#[test]
fn bug_m3_regexp_utf8_single_char_captures_no_oob() {
    let mut vm = Vm::new();
    let res = eval_str(
        &mut vm,
        r#"
        const m1 = /(é)(a)(b)(c)(d)/.exec("éabcd");
        const m2 = /(.)/.exec("é");
        const m3 = /(a)(é)(b)/.exec("aéb");
        JSON.stringify([m1[0], m1[1], m1[5], m2[1], m3[2]]);
        "#,
    );
    assert_eq!(res, r#"["éabcd","é","d","é","é"]"#);
}

#[test]
fn bug_c1_nested_try_finally_and_inner_catch_in_interpreter() {
    let mut vm = Vm::new();
    let res = eval_str(
        &mut vm,
        r#"
        // 1. Inner normal try/finally inside outer finally must NOT prematurely rethrow outer error
        const log1 = [];
        let caught1 = null;
        try {
            try {
                throw "outer1";
            } finally {
                try {
                    log1.push("in-try");
                } finally {
                    log1.push("in-fin");
                }
                log1.push("after-inner");
            }
        } catch (e) {
            caught1 = e;
        }

        // 2. Inner try { throw } catch {} inside outer finally preserves outer error
        const log2 = [];
        let caught2 = null;
        try {
            try {
                throw "outer2";
            } finally {
                try {
                    throw "inner2";
                } catch (e) {
                    log2.push("caught:" + e);
                }
                log2.push("after-catch");
            }
        } catch (e) {
            caught2 = e;
        }

        // 3. Nested try/finally inside catchable inner try inside outer finally
        const log3 = [];
        let caught3 = null;
        try {
            try {
                throw "outer3";
            } finally {
                try {
                    try {
                        throw "inner3";
                    } finally {
                        log3.push("f2");
                    }
                } catch (e) {
                    log3.push("c:" + e);
                }
                log3.push("f1");
            }
        } catch (e) {
            caught3 = e;
        }

        // 4. 3-level labeled break exiting F2 & F1 while staying inside F0
        const log4 = [];
        let caught4 = null;
        try {
            try {
                throw "E0";
            } finally {
                L: {
                    try {
                        throw "E1";
                    } finally {
                        try {
                            throw "E2";
                        } finally {
                            log4.push("break-L");
                            break L;
                        }
                    }
                }
                log4.push("still-E0");
            }
        } catch (e) {
            caught4 = e;
        }

        // 5. Generator .return() with inner try/catch and inner try/finally inside finally
        const log5 = [];
        function* gen() {
            try {
                yield 1;
            } finally {
                try {
                    throw "gen-inner";
                } catch (e) {
                    log5.push(e);
                }
                try {
                    log5.push("g-in");
                } finally {
                    log5.push("g-fin");
                }
            }
        }
        const g = gen();
        const g1 = g.next().value;
        const g2 = g.return(99);

        JSON.stringify({
            c1: caught1, log1,
            c2: caught2, log2,
            c3: caught3, log3,
            c4: caught4, log4,
            g1, g2v: g2.value, g2d: g2.done, log5,
        });
        "#,
    );
    assert_eq!(
        res,
        r#"{"c1":"outer1","log1":["in-try","in-fin","after-inner"],"c2":"outer2","log2":["caught:inner2","after-catch"],"c3":"outer3","log3":["f2","c:inner3","f1"],"c4":"E0","log4":["break-L","still-E0"],"g1":1,"g2v":99,"g2d":true,"log5":["gen-inner","g-in","g-fin"]}"#
    );
}

// ============================================================================
// 6. Carbon #1 & #2 — `reflect_slot_cache` (2048) & GC-Preserved Shape Caches
// ============================================================================

#[test]
fn carbon_perf_shape_keys_caches_survive_gc_intact() {
    let mut vm = Vm::new();
    let res1 = eval_str(
        &mut vm,
        r#"
        const objs = [];
        for (let i = 0; i < 40; i++) {
            const o = {};
            o["k" + i] = i;
            o["v" + i] = i * 2;
            objs.push(o);
        }
        let sum = 0;
        for (let i = 0; i < objs.length; i++) {
            const ks = Object.keys(objs[i]);
            for (const k of ks) sum += objs[i][k];
        }
        globalThis.__objs = objs;
        sum;
        "#,
    );
    assert_eq!(res1, "2340");
    assert!(
        !vm.heap.shape_keys_cache.is_empty() || !vm.heap.shape_own_keys_cache.is_empty(),
        "shape key caches should be populated"
    );
    let keys_before = vm.heap.shape_keys_cache.len();
    let own_keys_before = vm.heap.shape_own_keys_cache.len();

    // Run GC and verify shape caches survive hot!
    vm.collect_garbage();
    assert_eq!(
        vm.heap.shape_keys_cache.len(),
        keys_before,
        "shape_keys_cache must survive GC"
    );
    assert_eq!(
        vm.heap.shape_own_keys_cache.len(),
        own_keys_before,
        "shape_own_keys_cache must survive GC"
    );

    // Re-read keys after GC to verify cached string IDs were genuinely marked and stayed valid
    let res2 = eval_str(
        &mut vm,
        r#"
        let s = "";
        for (let i = 0; i < 5; i++) {
            s += Object.keys(globalThis.__objs[i]).join(":") + "|";
        }
        s;
        "#,
    );
    assert_eq!(res2, "k0:v0|k1:v1|k2:v2|k3:v3|k4:v4|");
}

// ============================================================================
// 7. V8 `Error.prepareStackTrace` + `CallSite` (14 Convex Methods) + `captureStackTrace`
// ============================================================================

#[test]
fn v8_error_prepare_stack_trace_exact_convex_pattern_and_capture_stack_trace() {
    let mut vm = Vm::new();
    let src = r#"
let prepareCalls = 0;
Error.prepareStackTrace = (error, stackFrames) => {
    prepareCalls++;
    // Verify re-entrancy guard: reading error.stack inside prepareStackTrace must not recurse!
    const reentrantStack = error.stack;
    const frameData = stackFrames.map((v8Frame) => ({
        typeName: v8Frame.getTypeName(),
        functionName: v8Frame.getFunctionName(),
        methodName: v8Frame.getMethodName(),
        fileName: v8Frame.getFileName(),
        lineNumber: v8Frame.getLineNumber(),
        columnNumber: v8Frame.getColumnNumber(),
        evalOrigin: v8Frame.getEvalOrigin() ?? null,
        isToplevel: v8Frame.isToplevel(),
        isEval: v8Frame.isEval(),
        isNative: v8Frame.isNative(),
        isConstructor: v8Frame.isConstructor(),
        isAsync: v8Frame.isAsync(),
        isPromiseAll: v8Frame.isPromiseAll(),
        promiseIndex: v8Frame.getPromiseIndex(),
        str: v8Frame.toString(),
    }));
    Object.defineProperties(error, {
        __frameData: { value: JSON.stringify(frameData), configurable: true },
        __reentrantOk: { value: typeof reentrantStack === "string", configurable: true },
    });
    return error.name + ": " + error.message + "\n" + frameData.map(f => "    at " + f.str).join("\n");
};

class ConvexError extends Error {
    constructor(data) {
        super(typeof data === "string" ? data : JSON.stringify(data));
        this.name = "ConvexError";
        this.data = data;
    }
}

function throwCustom() {
    throw new ConvexError("invalid input");
}

function invokeHandler() {
    return throwCustom();
}

let caught = null;
try {
    invokeHandler();
} catch (e) {
    caught = e;
}

const s1 = caught.stack;
const s2 = caught.stack; // must return cached value without re-invoking prepareStackTrace!
const parsed = JSON.parse(caught.__frameData);

// Test Error.stackTraceLimit
Error.stackTraceLimit = 2;
function d3() { return new Error("lim"); }
function d2() { return d3(); }
function d1() { return d2(); }
const limErr = d1();
const _limStack = limErr.stack;
const limFrames = JSON.parse(limErr.__frameData);
Error.stackTraceLimit = 10;

// Test Error.captureStackTrace on plain object AND with constructorOpt skipping
function CustomCaptured(msg) {
    this.name = "CustomCaptured";
    this.message = msg;
    Error.captureStackTrace(this, CustomCaptured);
}
function callerOfCaptured() {
    return new CustomCaptured("cap");
}
const capObj = callerOfCaptured();
const capStack = capObj.stack;
const capFrames = JSON.parse(capObj.__frameData);

// Reset prepareStackTrace to undefined -> restores standard V8 formatting
Error.prepareStackTrace = undefined;
const plainErr = new TypeError("plain");
const plainStack = plainErr.stack;

JSON.stringify({
    prepareCalls,
    cachedSame: s1 === s2,
    reentrantOk: caught.__reentrantOk,
    frameCount: parsed.length,
    hasThrowCustom: parsed.some(f => f.functionName === "throwCustom" && f.fileName === "convex/tasks.js" && typeof f.lineNumber === "number" && f.lineNumber > 0 && typeof f.columnNumber === "number" && f.columnNumber > 0),
    hasInvokeHandler: parsed.some(f => f.functionName === "invokeHandler"),
    typesOk: parsed.every(f =>
        (f.typeName === null || typeof f.typeName === "string") &&
        (f.functionName === null || typeof f.functionName === "string") &&
        (f.methodName === null || typeof f.methodName === "string") &&
        (f.fileName === null || typeof f.fileName === "string") &&
        (f.lineNumber === null || typeof f.lineNumber === "number") &&
        (f.columnNumber === null || typeof f.columnNumber === "number") &&
        (f.evalOrigin === null || typeof f.evalOrigin === "string") &&
        typeof f.isToplevel === "boolean" &&
        typeof f.isEval === "boolean" &&
        typeof f.isNative === "boolean" &&
        typeof f.isConstructor === "boolean" &&
        typeof f.isAsync === "boolean" &&
        typeof f.isPromiseAll === "boolean" &&
        (f.promiseIndex === null || typeof f.promiseIndex === "number") &&
        typeof f.str === "string"
    ),
    limFrameLen: limFrames.length,
    capTopFn: capFrames[0] ? capFrames[0].functionName : null,
    capSkippedCtor: !capFrames.some(f => f.functionName === "CustomCaptured"),
    capStackIsStr: typeof capStack === "string" && capStack.includes("callerOfCaptured"),
    plainRestored: typeof plainStack === "string" && plainStack.startsWith("TypeError: plain"),
});
"#;
    let val = eval_named(&mut vm, "convex/tasks.js", src).expect("prepareStackTrace test must run");
    let out = vm.heap.str_ref(val.as_str_id().unwrap());
    assert!(out.contains("\"prepareCalls\":3"), "expected 3 prepareStackTrace calls (caught, limErr, capObj), got: {out}");
    assert!(out.contains("\"cachedSame\":true"), "got: {out}");
    assert!(out.contains("\"reentrantOk\":true"), "got: {out}");
    assert!(out.contains("\"hasThrowCustom\":true"), "got: {out}");
    assert!(out.contains("\"hasInvokeHandler\":true"), "got: {out}");
    assert!(out.contains("\"typesOk\":true"), "got: {out}");
    assert!(out.contains("\"limFrameLen\":2"), "got: {out}");
    assert!(out.contains("\"capTopFn\":\"callerOfCaptured\""), "got: {out}");
    assert!(out.contains("\"capSkippedCtor\":true"), "got: {out}");
    assert!(out.contains("\"capStackIsStr\":true"), "got: {out}");
    assert!(out.contains("\"plainRestored\":true"), "got: {out}");
}

// ============================================================================
// 8. C15 Superpower #2 — `BaseRuntimeImage` & `RequestCheckpoint`
// ============================================================================

#[test]
fn c15_base_runtime_image_roundtrip_gc_and_isolation() {
    fn assert_send_sync_clone<T: Send + Sync + Clone>() {}
    assert_send_sync_clone::<BaseRuntimeImage>();

    let mut base_vm = Vm::new();
    let bootstrap = r#"
        class Boxed {
            constructor(v) { this.v = v; }
            double() { return this.v * 2; }
        }
        globalThis.Boxed = Boxed;
        globalThis.BOOT_MAP = new Map([["a", 10], ["b", 20]]);
        globalThis.BOOT_RE = /^user_(\d+)$/;
        globalThis.BOOT_URL = new URL("https://convex.dev/api?x=1");
        globalThis.BOOT_FMT = new Intl.NumberFormat("en-US");
        globalThis.makeGreeting = (name) => `hello:${name}:${globalThis.BOOT_MAP.get("a")}`;
        globalThis.asyncMul = async (n) => (await Promise.resolve(n)) * 3;
    "#;
    eval_named(&mut base_vm, "setup.js", bootstrap).expect("bootstrap must run");

    let img = base_vm.capture_base_image();

    // Clone into two independent VMs
    let mut vm1 = Vm::from_base_image(&img);
    let mut vm2 = Vm::from_base_image(&img);

    // Mutate state heavily in vm1 and force GC
    let r1 = eval_str(
        &mut vm1,
        r#"
        BOOT_MAP.set("a", 999);
        BOOT_MAP.set("extra", 123);
        const b = new Boxed(21);
        const m = BOOT_RE.exec("user_42");
        JSON.stringify([b.double(), m[1], BOOT_URL.hostname, BOOT_FMT.format(12345), makeGreeting("v1")]);
        "#,
    );
    assert_eq!(r1, r#"[42,"42","convex.dev","12,345","hello:v1:999"]"#);
    vm1.collect_garbage();
    let r1_post_gc = eval_str(&mut vm1, "makeGreeting('gc')");
    assert_eq!(r1_post_gc, "hello:gc:999");

    // vm2 must be 100% isolated from vm1's mutations!
    let r2 = eval_str(
        &mut vm2,
        r#"
        const b = new Boxed(5);
        const m = BOOT_RE.exec("user_7");
        JSON.stringify([b.double(), m[1], BOOT_MAP.size, BOOT_MAP.get("a"), BOOT_URL.searchParams.get("x"), makeGreeting("v2")]);
        "#,
    );
    assert_eq!(r2, r#"[10,"7",2,10,"1","hello:v2:10"]"#);

    // Async Promise resolution works in restored VM
    let p_val = vm2.eval("asyncMul(14)").expect("asyncMul");
    let settled = vm2.eval("globalThis.__p = asyncMul(14);").is_ok();
    assert!(settled && p_val.is_obj());
    vm2.collect_garbage();
    let async_res = eval_str(&mut vm2, "let out = 0; __p.then(v => { out = v; }); out;");
    let _ = async_res;
    let out_final = eval_str(&mut vm2, "out");
    assert_eq!(out_final, "42");
}

struct DummyWarmJit {
    compiles: Arc<AtomicUsize>,
}

extern "C" fn dummy_jit_add_one(_vm: *mut Vm, _this: u64, args_ptr: *const u64, argc: u32) -> u64 {
    if argc >= 1 {
        let v = Value::from_bits(unsafe { *args_ptr });
        if let Some(i) = v.as_int() {
            return Value::from_int(i + 1).bits();
        }
    }
    Value::from_int(0).bits()
}

impl JitBackend for DummyWarmJit {
    fn compile_chunk(&mut self, vm: &Vm, chunk_idx: usize) -> Option<JitFn> {
        if vm.program.chunks[chunk_idx]
            .name
            .is_some_and(|a| vm.interner.resolve(a) == "hotInc")
        {
            self.compiles.fetch_add(1, Ordering::Relaxed);
            Some(dummy_jit_add_one as JitFn)
        } else {
            None
        }
    }
}

#[test]
fn c15_request_checkpoint_isolation_and_warm_jit_retention() {
    let compiles = Arc::new(AtomicUsize::new(0));
    let mut vm = Vm::new();
    vm.set_jit_backend(Box::new(DummyWarmJit {
        compiles: Arc::clone(&compiles),
    }));

    let mod_src = r#"
        let counter = 0;
        const map = new Map();
        globalThis.leak = [];

        export function hotInc(x) {
            return x + 1;
        }

        export function handle(n) {
            counter += n;
            map.set("k" + n, counter);
            globalThis.leak.push(counter);
            let h = 0;
            for (let i = 0; i < 5; i++) {
                h = hotInc(h);
            }
            return JSON.stringify({
                counter,
                mapSize: map.size,
                leakLen: globalThis.leak.length,
                h,
            });
        }
        "#;
    let mut loader = InMemoryModuleLoader::new();
    loader.insert("handler.js", mod_src);
    vm.module_state.loader = Some(Box::new(loader));
    let ns_oid = eval_module_source(&mut vm, "handler.js", mod_src).expect("eval_module_source");
    let ns = Value::from_obj_id(ns_oid);
    let k_hot = vm.alloc_string_val("hotInc");
    let hot_fn = vm.get_elem(ns, k_hot).expect("hotInc export");

    // Warm up `hotInc` BEFORE capturing checkpoint so JIT code is compiled and hot!
    for i in 0..5 {
        let v = vm
            .call_value(hot_fn, Value::UNDEFINED, &[Value::from_int(i)])
            .expect("warm hotInc");
        assert_eq!(v.as_int(), Some(i + 1));
    }
    assert!(
        vm.jit_stats.compiled_chunks >= 1,
        "hotInc must be compiled before checkpoint"
    );
    let compiles_before = compiles.load(Ordering::Relaxed);
    assert_eq!(compiles_before, 1);

    let ckpt = vm.capture_request_checkpoint();

    let k_handle = vm.alloc_string_val("handle");
    let handle_fn = vm.get_elem(ns, k_handle).expect("handle export");

    // Request 1: mutates module `let counter`, `map`, `globalThis.leak`, adds dynamic global, AND triggers GC!
    let req1 = vm
        .call_value(handle_fn, Value::UNDEFINED, &[Value::from_int(10)])
        .expect("req1");
    assert_eq!(
        vm.val_to_rust_string(req1),
        r#"{"counter":10,"mapSize":1,"leakLen":1,"h":5}"#
    );
    vm.eval("globalThis.req1Temp = { leaked: true }; Object.prototype.req1Dirty = 123;")
        .unwrap();
    vm.collect_garbage();

    // Restore checkpoint!
    vm.restore_request_checkpoint(&ckpt);

    // Verify dynamic globals & prototype mutations from Request 1 are completely gone!
    assert_eq!(
        eval_str(
            &mut vm,
            "JSON.stringify([typeof globalThis.req1Temp, typeof ({}).req1Dirty, globalThis.leak.length])"
        ),
        r#"["undefined","undefined",0]"#
    );

    // Request 2: must see completely clean `counter === 0`, `map.size === 0`, `leak.length === 0`!
    let k_handle2 = vm.alloc_string_val("handle");
    let handle_fn2 = vm
        .get_elem(Value::from_obj_id(ns_oid), k_handle2)
        .expect("handle export 2");
    let req2 = vm
        .call_value(handle_fn2, Value::UNDEFINED, &[Value::from_int(7)])
        .expect("req2");
    assert_eq!(
        vm.val_to_rust_string(req2),
        r#"{"counter":7,"mapSize":1,"leakLen":1,"h":5}"#
    );

    // Verify 100% warm JIT retention (ZERO recompilation!)
    assert!(vm.jit_stats.compiled_chunks >= 1);
    assert_eq!(
        compiles.load(Ordering::Relaxed),
        compiles_before,
        "hot JIT chunk must stay compiled with ZERO recompilation across checkpoint restore"
    );
}

// ============================================================================
// 9. C15 Superpower #1 — Zero-JSON Direct Value / Shape Embedder APIs
// ============================================================================

#[test]
fn c15_zero_json_direct_value_and_shape_embedder_apis() {
    let mut vm = Vm::new();

    // 1. intern_atom / resolve_atom
    let a_id = vm.intern_atom("_id");
    let a_name = vm.intern_atom("name");
    let a_score = vm.intern_atom("score");
    assert_eq!(vm.resolve_atom(a_id), "_id");
    assert_eq!(vm.resolve_atom(a_name), "name");

    // 2. find_or_create_plain_shape + alloc_plain_obj_with_shape (inline <= 6 slots)
    let shape3 = vm.find_or_create_plain_shape(&[a_id, a_name, a_score]);
    let shape3_again = vm.find_or_create_plain_shape(&[a_id, a_name, a_score]);
    assert_eq!(shape3, shape3_again, "shape tree lookup must be cached");

    let s_id = Value::from_str_id(vm.heap.alloc_str("doc_1"));
    let s_name = Value::from_str_id(vm.heap.alloc_str("Alice"));
    let doc = vm.alloc_plain_obj_with_shape(shape3, &[s_id, s_name, Value::from_int(99)]);

    // 3. Overflow shape (> 6 slots: 8 properties)
    let keys8: Vec<Atom> = (0..8)
        .map(|i| vm.intern_atom(&format!("f{i}")))
        .collect();
    let shape8 = vm.find_or_create_plain_shape(&keys8);
    let vals8: Vec<Value> = (0..8).map(|i| Value::from_int(i * 10)).collect();
    let big_doc = vm.alloc_plain_obj_with_shape(shape8, &vals8);

    // 4. alloc_array_from_slice_val / is_array / array_slice
    let arr = vm.alloc_array_from_slice_val(&[doc, big_doc, Value::from_int(7)]);
    assert!(vm.is_array(arr));
    assert!(!vm.is_array(doc));
    assert_eq!(vm.array_slice(arr).map(|s| s.len()), Some(3));

    // 5. alloc_bigint_i64 / as_bigint_i64 (including boundary values & overflow -> None)
    for &n in &[0i64, 1, -1, 42, -987_654_321_012, i64::MAX, i64::MIN] {
        let bv = vm.alloc_bigint_i64(n);
        assert_eq!(vm.as_bigint_i64(bv), Some(n), "roundtrip failed for {n}");
    }
    let too_big = vm.eval("1n << 63n").unwrap();
    assert_eq!(vm.as_bigint_i64(too_big), None);
    let too_small = vm.eval("-((1n << 63n) + 1n)").unwrap();
    assert_eq!(vm.as_bigint_i64(too_small), None);

    // 6. alloc_array_buffer_from_bytes / is_array_buffer / as_array_buffer_bytes
    let raw_bytes = [0xDEu8, 0xAD, 0xBE, 0xEF, 0x42];
    let ab = vm.alloc_array_buffer_from_bytes(&raw_bytes);
    assert!(vm.is_array_buffer(ab));
    assert!(!vm.is_array_buffer(arr));
    assert_eq!(vm.as_array_buffer_bytes(ab), Some(raw_bytes.as_slice()));

    // 7. Host roots survive GC!
    let root_mark = vm.host_roots_len();
    vm.push_host_root(doc);
    vm.push_host_root(big_doc);
    vm.push_host_root(arr);
    vm.push_host_root(ab);
    assert_eq!(vm.host_roots_len(), root_mark + 4);
    vm.collect_garbage();

    // Verify JS sees every value cleanly after GC
    let g_doc = vm.intern_atom("__doc");
    let g_big = vm.intern_atom("__big");
    let g_ab = vm.intern_atom("__ab");
    vm.set_global(g_doc, doc);
    vm.set_global(g_big, big_doc);
    vm.set_global(g_ab, ab);
    let js_check = eval_str(
        &mut vm,
        r#"
        const u8 = new Uint8Array(__ab);
        JSON.stringify([
            __doc._id,
            __doc.name,
            __doc.score,
            __big.f0,
            __big.f7,
            Object.keys(__big).length,
            u8[0],
            u8[4],
        ]);
        "#,
    );
    assert_eq!(js_check, r#"["doc_1","Alice",99,0,70,8,222,66]"#);

    // 8. read_plain_own_props (clean inline, clean overflow, accessor fallback, Proxy fallback)
    let mut props = Vec::new();
    vm.read_plain_own_props(doc.as_obj_id().unwrap(), &mut props)
        .expect("read inline plain");
    assert_eq!(props.len(), 3);
    assert_eq!(vm.resolve_atom(props[0].0), "_id");
    assert_eq!(vm.val_to_rust_string(props[1].1), "Alice");
    assert_eq!(props[2].1.as_int(), Some(99));

    vm.read_plain_own_props(big_doc.as_obj_id().unwrap(), &mut props)
        .expect("read overflow plain");
    assert_eq!(props.len(), 8);
    assert_eq!(vm.resolve_atom(props[7].0), "f7");
    assert_eq!(props[7].1.as_int(), Some(70));

    let acc_obj = vm
        .eval(
            r#"
            const o = { a: 1 };
            Object.defineProperty(o, "b", { get() { return 22; }, enumerable: true });
            Object.defineProperty(o, "hidden", { value: 99, enumerable: false });
            o;
            "#,
        )
        .unwrap();
    vm.read_plain_own_props(acc_obj.as_obj_id().unwrap(), &mut props)
        .expect("read accessor object");
    assert_eq!(props.len(), 2);
    assert_eq!(vm.resolve_atom(props[0].0), "a");
    assert_eq!(props[0].1.as_int(), Some(1));
    assert_eq!(vm.resolve_atom(props[1].0), "b");
    assert_eq!(props[1].1.as_int(), Some(22));

    let proxy_obj = vm
        .eval("new Proxy({ x: 5, y: 6 }, { get(t, k) { return t[k] * 2; } })")
        .unwrap();
    vm.read_plain_own_props(proxy_obj.as_obj_id().unwrap(), &mut props)
        .expect("read proxy object");
    assert_eq!(props.len(), 2);
    assert_eq!(props[0].1.as_int(), Some(10));
    assert_eq!(props[1].1.as_int(), Some(12));

    vm.truncate_host_roots(root_mark);
    assert_eq!(vm.host_roots_len(), root_mark);
}

#[test]
fn test_error_subclass_skips_constructor_frames_like_v8() {
    let mut vm = Vm::new();
    let out = eval_str(
        &mut vm,
        r#"
        Error.prepareStackTrace = (_err, frames) =>
            frames.map(f => ({ fn: f.getFunctionName(), ctor: f.isConstructor(), isAsync: f.isAsync() }));

        class ConvexError extends Error {
            constructor(data) {
                super(typeof data === "string" ? data : JSON.stringify(data));
                this.name = "ConvexError";
                this.data = data;
            }
        }
        class DeepConvexError extends ConvexError {
            constructor(data) { super(data); }
        }
        class SubNoCtor extends Error {}
        class SubAgg extends AggregateError {
            constructor(errs, msg) { super(errs, msg); }
        }
        class NotOnStack extends Error {}
        const __name = (target, value) => Object.defineProperty(target, "name", { value, configurable: true });

        function h1() { return new ConvexError("boom").stack; }
        function h2() { return new DeepConvexError("deep").stack; }
        function h3() { return new SubNoCtor("noctor").stack; }
        function h4() { return new Error("plain").stack; }
        function h5() { return Error("call").stack; }
        function h6() { return new SubAgg([], "agg").stack; }
        function h7() { return Reflect.construct(Error, ["ref"], NotOnStack).stack; }
        const h8 = __name(async () => { throw new ConvexError("async-sync-part"); }, "handler");
        let s8 = null;
        h8().catch(e => { s8 = e.stack.slice(0, 1); });

        JSON.stringify({
            s1: h1().slice(0, 1),
            s2: h2().slice(0, 1),
            s3: h3().slice(0, 1),
            s4: h4().slice(0, 1),
            s5: h5().slice(0, 1),
            s6: h6().slice(0, 1),
            s7: h7(),
        });
        "#,
    );
    assert_eq!(
        out,
        r#"{"s1":[{"fn":"h1","ctor":false,"isAsync":false}],"s2":[{"fn":"h2","ctor":false,"isAsync":false}],"s3":[{"fn":"h3","ctor":false,"isAsync":false}],"s4":[{"fn":"h4","ctor":false,"isAsync":false}],"s5":[{"fn":"h5","ctor":false,"isAsync":false}],"s6":[{"fn":"h6","ctor":false,"isAsync":false}],"s7":[]}"#
    );
    let s8 = eval_str(&mut vm, "JSON.stringify(s8)");
    assert_eq!(s8, r#"[{"fn":"handler","ctor":false,"isAsync":false}]"#);
}

#[test]
fn test_request_checkpoint_restores_lazy_async_resume_helpers() {
    let mut vm = Vm::new();
    vm.eval("async function bump(x) { return (await Promise.resolve(x)) + 1; }")
        .unwrap();
    // Capture checkpoint BEFORE any async function has run (async_resume_fn_oid is still INVALID_OBJ).
    let ckpt = vm.capture_request_checkpoint();
    for i in 0..4 {
        let p = vm.eval(&format!("bump({i})")).unwrap();
        let pid = p.as_obj_id().expect("async fn returns Promise");
        let (state, val) = vm.promise_state(pid).expect("promise state");
        assert_eq!(state, kodra_vm::PromiseState::Fulfilled);
        assert_eq!(val.as_int(), Some(i + 1));
        vm.restore_request_checkpoint(&ckpt);
    }
}

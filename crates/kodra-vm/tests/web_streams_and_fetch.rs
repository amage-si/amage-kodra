use kodra_vm::sandbox::{FetchRequest, FetchResponse, HostClock, HostFetch, SandboxConfig};
use kodra_vm::{Value, Vm};
use std::sync::{
    atomic::{AtomicU64, AtomicUsize, Ordering},
    Arc, Mutex,
};
use std::time::Duration;

fn eval_async_str(vm: &mut Vm, code: &str) -> String {
    let val = vm.eval(code).expect("JS eval failed");
    vm.drain_microtasks();
    // If the top-level expression returned a Promise, inspect its settled value!
    if let Some(oid) = val.as_obj_id() {
        if vm.heap.objects[oid as usize].kind == kodra_vm::ObjKind::Promise {
            let pid = vm.heap.objects[oid as usize].extra as usize;
            let pd = &vm.heap.promises[pid];
            match pd.state {
                kodra_vm::heap::PromiseState::Fulfilled => {
                    return vm.val_to_rust_string(pd.result);
                }
                kodra_vm::heap::PromiseState::Rejected => {
                    panic!(
                        "Top-level Promise rejected: {}",
                        vm.val_to_rust_string(pd.result)
                    );
                }
                kodra_vm::heap::PromiseState::Pending => {
                    panic!("Top-level Promise remained pending after drain_microtasks!");
                }
            }
        }
    }
    vm.val_to_rust_string(val)
}

#[test]
fn test_lazy_startup_object_budget_and_prototype_materialization() {
    let mut vm = Vm::new();
    let startup_objs = vm.heap.objects.len();
    // Baseline before Wave 4 was ~1131 objects; combined lazy Web Core + Streams/Fetch stays ~1200 (< 1300, well under 1536 slab!).
    assert!(
        startup_objs < 1300,
        "Cold startup object budget exceeded: {startup_objs} objects (expected < 1300)"
    );
    // Prototypes MUST remain unallocated until first accessed!
    assert_eq!(vm.web_streams_state.headers_proto, 0);
    assert_eq!(vm.web_streams_state.response_proto, 0);
    assert_eq!(vm.web_streams_state.readable_stream_proto, 0);
    assert_eq!(vm.web_streams_state.blob_proto, 0);

    let res = eval_async_str(
        &mut vm,
        r#"
        const checks = [
            typeof queueMicrotask === "function",
            typeof fetch === "function",
            typeof AbortController === "function",
            typeof AbortSignal === "function",
            typeof Headers === "function",
            typeof Blob === "function",
            typeof File === "function",
            typeof Request === "function",
            typeof Response === "function",
            typeof ReadableStream === "function",
            typeof WritableStream === "function",
            typeof TransformStream === "function",
            typeof ByteLengthQueuingStrategy === "function",
            typeof CountQueuingStrategy === "function",
            typeof Headers.prototype.get === "function",
            typeof Response.prototype.json === "function",
            typeof ReadableStream.prototype.pipeThrough === "function",
            new Headers() instanceof Headers,
            new Blob(["a"]) instanceof Blob,
            new File(["a"], "x.txt") instanceof File,
            new File(["a"], "x.txt") instanceof Blob,
            new Request("https://example.com") instanceof Request,
            new Response("ok") instanceof Response,
            new AbortController() instanceof AbortController,
            new AbortController().signal instanceof AbortSignal,
            Object.prototype.toString.call(new ReadableStream()) === "[object ReadableStream]",
            Object.prototype.toString.call(new Headers()) === "[object Headers]",
        ];
        checks.every(Boolean) ? "OK" : JSON.stringify(checks);
        "#,
    );
    assert_eq!(res, "OK");
    assert_ne!(vm.web_streams_state.headers_proto, 0);
    assert_ne!(vm.web_streams_state.response_proto, 0);
    assert_ne!(vm.web_streams_state.readable_stream_proto, 0);
}

#[test]
fn test_queue_microtask_fifo_and_validation() {
    let mut vm = Vm::new();
    let res = eval_async_str(
        &mut vm,
        r#"
        (async () => {
            const log = [];
            let threwNonFn = false;
            try { queueMicrotask(123); } catch (e) { threwNonFn = e instanceof TypeError; }
            let threwMissing = false;
            try { queueMicrotask(); } catch (e) { threwMissing = e instanceof TypeError; }

            let argCount = -1;
            queueMicrotask(function () {
                argCount = arguments.length;
                log.push("m1");
                queueMicrotask(() => log.push("m3"));
            });
            Promise.resolve().then(() => log.push("p1"));
            queueMicrotask(() => log.push("m2"));
            Promise.resolve().then(() => log.push("p2"));

            await Promise.resolve();
            await Promise.resolve();
            return JSON.stringify({ threwNonFn, threwMissing, argCount, log });
        })()
        "#,
    );
    assert_eq!(
        res,
        r#"{"threwNonFn":true,"threwMissing":true,"argCount":0,"log":["m1","p1","m2","p2","m3"]}"#
    );
}

struct SteppableClock {
    now_ms: Arc<AtomicU64>,
}

impl HostClock for SteppableClock {
    fn now_ms(&self) -> f64 {
        self.now_ms.load(Ordering::SeqCst) as f64
    }

    fn performance_now_ms(&self) -> f64 {
        self.now_ms.load(Ordering::SeqCst) as f64
    }
}

#[test]
fn test_abort_controller_and_signal_full_semantics() {
    let clock_ms = Arc::new(AtomicU64::new(1_000));
    let mut vm = Vm::new();
    vm.set_host_clock(Box::new(SteppableClock {
        now_ms: Arc::clone(&clock_ms),
    }));

    let res = eval_async_str(
        &mut vm,
        r#"
        (async () => {
            let illegalCtor = false;
            try { new AbortSignal(); } catch (e) { illegalCtor = e instanceof TypeError; }

            const ac = new AbortController();
            const sig = ac.signal;
            const events = [];
            sig.throwIfAborted(); // should not throw yet

            const removedFn = () => events.push("SHOULD_NOT_RUN");
            const dupFn = () => events.push("dup");
            sig.onabort = (ev) => events.push("onabort:" + ev.type + ":" + (ev.target === sig));
            sig.addEventListener("abort", removedFn);
            sig.removeEventListener("abort", removedFn);
            sig.addEventListener("abort", dupFn);
            sig.addEventListener("abort", dupFn); // deduplicated
            sig.addEventListener("abort", () => events.push("once"), { once: true });

            const anyLive = AbortSignal.any([new AbortController().signal, sig]);
            let anyFired = false;
            anyLive.addEventListener("abort", () => { anyFired = true; });

            ac.abort();
            ac.abort("ignored-second"); // idempotent!

            let threwReason = "";
            try { sig.throwIfAborted(); } catch (e) { threwReason = e.name; }

            const customAc = new AbortController();
            customAc.abort("stop-now");

            const pre = AbortSignal.abort("pre-reason");
            const anyPre = AbortSignal.any([pre, new AbortController().signal]);

            const t0 = AbortSignal.timeout(0);
            await Promise.resolve();
            const t0Aborted = t0.aborted && t0.reason && t0.reason.name === "TimeoutError";

            globalThis.__t50 = AbortSignal.timeout(50);
            const t50Before = globalThis.__t50.aborted;

            return JSON.stringify({
                illegalCtor,
                aborted: sig.aborted,
                reasonName: sig.reason && sig.reason.name,
                threwReason,
                events,
                anyLiveAborted: anyLive.aborted,
                anyLiveSameReason: anyLive.reason === sig.reason,
                anyFired,
                customReason: customAc.signal.reason,
                preAborted: pre.aborted && pre.reason === "pre-reason",
                anyPreAborted: anyPre.aborted && anyPre.reason === "pre-reason",
                t0Aborted,
                t50Before,
            });
        })()
        "#,
    );
    assert_eq!(
        res,
        r#"{"illegalCtor":true,"aborted":true,"reasonName":"AbortError","threwReason":"AbortError","events":["onabort:abort:true","dup","once"],"anyLiveAborted":true,"anyLiveSameReason":true,"anyFired":true,"customReason":"stop-now","preAborted":true,"anyPreAborted":true,"t0Aborted":true,"t50Before":false}"#
    );

    // Advance deterministic host clock to 1049ms (still not timed out), then 1050ms (timed out!).
    clock_ms.store(1_049, Ordering::SeqCst);
    assert_eq!(eval_async_str(&mut vm, "String(__t50.aborted)"), "false");

    clock_ms.store(1_050, Ordering::SeqCst);
    assert_eq!(
        eval_async_str(&mut vm, "JSON.stringify([__t50.aborted, __t50.reason.name])"),
        r#"[true,"TimeoutError"]"#
    );
}

#[test]
fn test_headers_whatwg_semantics() {
    let mut vm = Vm::new();
    let res = eval_async_str(
        &mut vm,
        r#"
        const h1 = new Headers({
            "Content-Type": "application/json",
            "X-Zebra": "  z  ",
            "X-Alpha": "a1",
        });
        h1.append("x-alpha", "a2");
        h1.append("Set-Cookie", "sid=1; Path=/");
        h1.append("set-cookie", "theme=dark");

        const h2 = new Headers([["X-Pair", "p1"], ["x-pair", "p2"]]);
        const h3 = new Headers(h1);
        h3.set("x-alpha", "replaced");
        h3.delete("X-Zebra");

        let invalidNameThrew = false;
        try { h1.set("Bad Header", "1"); } catch (e) { invalidNameThrew = e instanceof TypeError; }

        const entries = [...h1];
        const keys = [...h1.keys()];
        const values = [...h1.values()];
        const forEachPairs = [];
        h3.forEach(function (v, k) {
            forEachPairs.push(this.prefix + k + "=" + v);
        }, { prefix: ">" });

        JSON.stringify({
            ct: h1.get("content-type"),
            alpha: h1.get("X-ALPHA"),
            zebra: h1.get("x-zebra"),
            missing: h1.get("x-missing"),
            hasCt: h1.has("CONTENT-TYPE"),
            cookies: h1.getSetCookie(),
            pair: h2.get("x-pair"),
            h3Alpha: h3.get("x-alpha"),
            h3HasZebra: h3.has("x-zebra"),
            invalidNameThrew,
            entries,
            keys,
            values,
            forEachPairs,
        });
        "#,
    );
    assert_eq!(
        res,
        r#"{"ct":"application/json","alpha":"a1, a2","zebra":"z","missing":null,"hasCt":true,"cookies":["sid=1; Path=/","theme=dark"],"pair":"p1, p2","h3Alpha":"replaced","h3HasZebra":false,"invalidNameThrew":true,"entries":[["content-type","application/json"],["set-cookie","sid=1; Path=/"],["set-cookie","theme=dark"],["x-alpha","a1, a2"],["x-zebra","z"]],"keys":["content-type","set-cookie","set-cookie","x-alpha","x-zebra"],"values":["application/json","sid=1; Path=/","theme=dark","a1, a2","z"],"forEachPairs":[">content-type=application/json",">set-cookie=sid=1; Path=/",">set-cookie=theme=dark",">x-alpha=replaced"]}"#
    );
}

#[test]
fn test_blob_and_file_w3c_semantics() {
    let mut vm = Vm::new();
    let mut cfg = SandboxConfig::unrestricted();
    cfg.fixed_now_ms = Some(1_700_000_000_000.0);
    vm.configure_sandbox(cfg);

    let res = eval_async_str(
        &mut vm,
        r#"
        (async () => {
            const rawBuf = new ArrayBuffer(4);
            const dv = new DataView(rawBuf, 1, 2);
            dv.setUint8(0, 66); // 'B'
            dv.setUint8(1, 67); // 'C'

            const b1 = new Blob(["A", dv, new Uint8Array([68, 69])], {
                type: "TEXT/Plain; charset=utf-8",
            });
            const b2 = new Blob([b1, "!"], { type: "application/octet-stream" });
            const sliced = b2.slice(1, -1, "TEXT/HTML");

            const txt = await b2.text();
            const sliceTxt = await sliced.text();
            const ab = await sliced.arrayBuffer();
            const bytes = await sliced.bytes();

            const reader = b2.stream().getReader();
            const streamChunks = [];
            while (true) {
                const { value, done } = await reader.read();
                if (done) break;
                streamChunks.push(Array.from(value));
            }

            const f1 = new File(["hello"], "notes.txt", { type: "TEXT/Plain" });
            const f2 = new File(["x"], "custom.bin", { lastModified: 12345 });

            return JSON.stringify({
                b1Size: b1.size,
                b1Type: b1.type,
                txt,
                sliceTxt,
                sliceType: sliced.type,
                abLen: ab.byteLength,
                bytesArr: Array.from(bytes),
                streamChunks,
                f1Name: f1.name,
                f1Size: f1.size,
                f1Type: f1.type,
                f1LastMod: f1.lastModified,
                f1Text: await f1.text(),
                f2LastMod: f2.lastModified,
            });
        })()
        "#,
    );
    assert_eq!(
        res,
        r#"{"b1Size":5,"b1Type":"text/plain; charset=utf-8","txt":"ABCDE!","sliceTxt":"BCDE","sliceType":"text/html","abLen":4,"bytesArr":[66,67,68,69],"streamChunks":[[65,66,67,68,69,33]],"f1Name":"notes.txt","f1Size":5,"f1Type":"text/plain","f1LastMod":1700000000000,"f1Text":"hello","f2LastMod":12345}"#
    );
}

#[test]
fn test_readable_stream_pull_backpressure_tee_cancel_and_for_await() {
    let mut vm = Vm::new();
    let res = eval_async_str(
        &mut vm,
        r#"
        (async () => {
            // 1. Async start + pull + ByteLengthQueuingStrategy backpressure
            const desiredLog = [];
            let pullCount = 0;
            const rs = new ReadableStream(
                {
                    async start(ctrl) {
                        desiredLog.push(ctrl.desiredSize);
                        ctrl.enqueue(new Uint8Array([1, 2, 3, 4]));
                        desiredLog.push(ctrl.desiredSize);
                    },
                    pull(ctrl) {
                        pullCount++;
                        if (pullCount === 1) {
                            ctrl.enqueue(new Uint8Array([5, 6, 7, 8]));
                        } else {
                            ctrl.close();
                        }
                    },
                },
                new ByteLengthQueuingStrategy({ highWaterMark: 8 })
            );

            const reader = rs.getReader();
            let secondLockThrew = false;
            try { rs.getReader(); } catch (e) { secondLockThrew = e instanceof TypeError; }
            const lockedWhileHeld = rs.locked;

            const r1 = await reader.read();
            const r2 = await reader.read();
            const r3 = await reader.read();
            await reader.closed;
            reader.releaseLock();
            const lockedAfterRelease = rs.locked;

            // 2. tee() with independent consumption & dual cancel propagation
            let teeCanceledReason = null;
            let idx = 0;
            const srcForTee = new ReadableStream({
                pull(ctrl) {
                    if (idx < 3) ctrl.enqueue("c" + idx++);
                    else ctrl.close();
                },
                cancel(r) {
                    teeCanceledReason = r;
                },
            });
            const [b1, b2] = srcForTee.tee();
            const b1Items = [];
            for await (const x of b1) b1Items.push(x);
            const b2Items = [];
            for await (const x of b2) b2Items.push(x);

            // Dual cancel test
            const cancelSrc = new ReadableStream({
                start(ctrl) { ctrl.enqueue(1); },
                cancel(r) { teeCanceledReason = r; },
            });
            const [c1, c2] = cancelSrc.tee();
            const p1 = c1.cancel("r1");
            const canceledAfterOne = teeCanceledReason !== null;
            const p2 = c2.cancel("r2");
            await Promise.all([p1, p2]);

            // 3. for-await early break triggers cancel()
            let earlyCanceled = false;
            const breakStream = new ReadableStream({
                start(ctrl) {
                    ctrl.enqueue(10);
                    ctrl.enqueue(20);
                    ctrl.enqueue(30);
                    ctrl.close();
                },
                cancel() {
                    earlyCanceled = true;
                },
            });
            const seen = [];
            for await (const v of breakStream) {
                seen.push(v);
                if (v === 20) break;
            }

            return JSON.stringify({
                desiredLog,
                secondLockThrew,
                lockedWhileHeld,
                lockedAfterRelease,
                r1: Array.from(r1.value),
                r2: Array.from(r2.value),
                r3Done: r3.done,
                b1Items,
                b2Items,
                canceledAfterOne,
                teeCanceledReason,
                seen,
                earlyCanceled,
            });
        })()
        "#,
    );
    assert_eq!(
        res,
        r#"{"desiredLog":[8,4],"secondLockThrew":true,"lockedWhileHeld":true,"lockedAfterRelease":false,"r1":[1,2,3,4],"r2":[5,6,7,8],"r3Done":true,"b1Items":["c0","c1","c2"],"b2Items":["c0","c1","c2"],"canceledAfterOne":false,"teeCanceledReason":["r1","r2"],"seen":[10,20],"earlyCanceled":true}"#
    );
}

#[test]
fn test_writable_and_transform_stream_pipe_through_and_pipe_to() {
    let mut vm = Vm::new();
    let res = eval_async_str(
        &mut vm,
        r#"
        (async () => {
            // 1. Multi-stage pipeThrough -> pipeTo with start, async transform & flush
            const source = new ReadableStream({
                start(ctrl) {
                    ctrl.enqueue("hello");
                    ctrl.enqueue("world");
                    ctrl.close();
                },
            });

            const upper = new TransformStream({
                start(ctrl) {
                    ctrl.enqueue("BEGIN");
                },
                async transform(chunk, ctrl) {
                    await Promise.resolve();
                    ctrl.enqueue(chunk.toUpperCase());
                },
                async flush(ctrl) {
                    await Promise.resolve();
                    ctrl.enqueue("END");
                },
            });

            const bracket = new TransformStream(
                {
                    transform(chunk, ctrl) {
                        ctrl.enqueue("[" + chunk + "]");
                    },
                },
                new CountQueuingStrategy({ highWaterMark: 4 }),
                new CountQueuingStrategy({ highWaterMark: 4 })
            );

            const collected = [];
            let closed = false;
            const sink = new WritableStream({
                write(chunk) {
                    collected.push(chunk);
                },
                close() {
                    closed = true;
                },
            });

            await source.pipeThrough(upper).pipeThrough(bracket).pipeTo(sink);

            // 2. pipeTo cancelled by AbortSignal
            const ac = new AbortController();
            let srcCancelReason = null;
            let sinkAbortReason = null;
            let count = 0;
            const abortableSrc = new ReadableStream({
                pull(ctrl) {
                    count++;
                    ctrl.enqueue(count);
                    if (count === 2) {
                        ac.abort("pipe-stop");
                    }
                },
                cancel(r) {
                    srcCancelReason = r;
                },
            });
            const abortableSink = new WritableStream({
                write() {},
                abort(r) {
                    sinkAbortReason = r;
                },
            });
            let pipeErr = null;
            try {
                await abortableSrc.pipeTo(abortableSink, { signal: ac.signal });
            } catch (e) {
                pipeErr = e;
            }

            // 3. Direct WritableStreamDefaultWriter lifecycle
            const written = [];
            const ws = new WritableStream({
                write(c) { written.push(c); },
            });
            const writer = ws.getWriter();
            const wsLocked = ws.locked;
            await writer.ready;
            await writer.write("a");
            await writer.write("b");
            await writer.close();
            await writer.closed;
            writer.releaseLock();

            return JSON.stringify({
                collected,
                closed,
                pipeErr,
                srcCancelReason,
                sinkAbortReason,
                wsLocked,
                wsUnlockedAfter: !ws.locked,
                written,
            });
        })()
        "#,
    );
    assert_eq!(
        res,
        r#"{"collected":["[BEGIN]","[HELLO]","[WORLD]","[END]"],"closed":true,"pipeErr":"pipe-stop","srcCancelReason":"pipe-stop","sinkAbortReason":"pipe-stop","wsLocked":true,"wsUnlockedAfter":true,"written":["a","b"]}"#
    );
}

struct MockFetchTransport {
    calls: Arc<AtomicUsize>,
    recorded: Arc<Mutex<Vec<FetchRequest>>>,
    sleep_ms: u64,
    fail_with: Option<String>,
}

impl HostFetch for MockFetchTransport {
    fn fetch(&mut self, req: FetchRequest) -> Result<FetchResponse, String> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.recorded.lock().unwrap().push(req.clone());
        if self.sleep_ms > 0 {
            std::thread::sleep(Duration::from_millis(self.sleep_ms));
        }
        if let Some(ref msg) = self.fail_with {
            return Err(msg.clone());
        }
        let body_str = req
            .body
            .as_deref()
            .map(|b| String::from_utf8_lossy(b).into_owned())
            .unwrap_or_default();
        let payload = format!(
            r#"{{"url":"{}","method":"{}","bodyLen":{},"echo":"{}"}}"#,
            req.url,
            req.method,
            req.body.as_ref().map_or(0, Vec::len),
            body_str.replace('"', "'")
        );
        Ok(FetchResponse {
            status: 201,
            status_text: "Created".to_owned(),
            headers: vec![
                ("Content-Type".to_owned(), "application/json".to_owned()),
                ("X-Powered-By".to_owned(), "Kodra-Sandbox".to_owned()),
            ],
            body: payload.into_bytes(),
            url: req.url,
        })
    }
}

#[test]
fn test_request_response_and_sandbox_fetch() {
    // Part A: ZERO ambient network access when no HostFetch is registered!
    let mut vm_no_net = Vm::new();
    let res_no_net = eval_async_str(
        &mut vm_no_net,
        r#"
        (async () => {
            let errMsg = "";
            let isTypeErr = false;
            try {
                await fetch("https://example.com/blocked");
            } catch (e) {
                isTypeErr = e instanceof TypeError;
                errMsg = e.message;
            }
            return JSON.stringify({ isTypeErr, hasSandboxHint: errMsg.includes("HostFetch") });
        })()
        "#,
    );
    assert_eq!(res_no_net, r#"{"isTypeErr":true,"hasSandboxHint":true}"#);

    // Part B: Full Request / Response semantics + Mock HostFetch + CPU timer pause + Streaming Body
    let calls = Arc::new(AtomicUsize::new(0));
    let recorded = Arc::new(Mutex::new(Vec::new()));

    let mut vm = Vm::new();
    let mut cfg = SandboxConfig::unrestricted();
    cfg.timeout_ms = Some(500);
    vm.configure_sandbox(cfg);
    vm.set_host_fetch(Box::new(MockFetchTransport {
        calls: Arc::clone(&calls),
        recorded: Arc::clone(&recorded),
        sleep_ms: 40, // Host I/O sleep must NOT count toward CPU elapsed time!
        fail_with: None,
    }));

    let wall_start = std::time::Instant::now();
    let res = eval_async_str(
        &mut vm,
        r#"
        (async () => {
            // 1. Request validation & methods
            let getWithBodyThrew = false;
            try { new Request("https://a.test", { method: "get", body: "x" }); }
            catch (e) { getWithBodyThrew = e instanceof TypeError; }

            let traceThrew = false;
            try { new Request("https://a.test", { method: "trace" }); }
            catch (e) { traceThrew = e instanceof TypeError; }

            const reqObj = new Request(
                { href: "https://api.convex.local/items" },
                {
                    method: "post",
                    headers: { "X-Tenant": "amage" },
                    body: JSON.stringify({ ok: true }),
                }
            );
            const reqClone = reqObj.clone();
            const reqText1 = await reqObj.text();
            const reqJson2 = await reqClone.json();
            let doubleReadThrew = false;
            try { await reqObj.text(); } catch (e) { doubleReadThrew = e instanceof TypeError; }

            // 2. Response statics & streaming clone (tee)
            const rJson = Response.json({ hello: "kodra" }, { status: 202, statusText: "Accepted" });
            const rRedir = Response.redirect("https://kodra.dev/new", 301);
            const rErr = Response.error();
            let badStatusThrew = false;
            try { new Response("x", { status: 99 }); } catch (e) { badStatusThrew = e instanceof RangeError; }
            let nullBodyStatusThrew = false;
            try { new Response("x", { status: 204 }); } catch (e) { nullBodyStatusThrew = e instanceof TypeError; }

            const streamBody = new ReadableStream({
                start(ctrl) {
                    ctrl.enqueue(new Uint8Array([104, 105])); // "hi"
                    ctrl.enqueue("!");
                    ctrl.close();
                },
            });
            const rStream = new Response(streamBody, { headers: { "Content-Type": "text/plain" } });
            const rStreamClone = rStream.clone();
            const [sTxt1, sTxt2] = await Promise.all([rStream.text(), rStreamClone.text()]);

            // 3. fetch() with pre-aborted AbortSignal -> MUST reject WITHOUT calling HostFetch!
            const ac = new AbortController();
            ac.abort("cancelled-early");
            let abortedFetchReason = null;
            try {
                await fetch("https://api.convex.local/never", { signal: ac.signal });
            } catch (e) {
                abortedFetchReason = e;
            }

            // 4. fetch() with streaming ReadableStream body -> routes cleanly to HostFetch!
            const uploadStream = new ReadableStream({
                start(ctrl) {
                    ctrl.enqueue("chunk1-");
                    ctrl.enqueue(new Uint8Array([99, 50])); // "c2"
                    ctrl.close();
                },
            });
            const fetchResp = await fetch("https://api.convex.local/upload", {
                method: "put",
                headers: { "X-Req": "stream" },
                body: uploadStream,
            });
            const fetchData = await fetchResp.json();

            return JSON.stringify({
                getWithBodyThrew,
                traceThrew,
                reqUrl: reqObj.url,
                reqMethod: reqObj.method,
                reqText1,
                reqJson2,
                reqBodyUsed: reqObj.bodyUsed,
                doubleReadThrew,
                rJsonStatus: rJson.status,
                rJsonOk: rJson.ok,
                rJsonCt: rJson.headers.get("content-type"),
                rJsonBody: await rJson.json(),
                rRedirStatus: rRedir.status,
                rRedirLoc: rRedir.headers.get("location"),
                rErrMeta: [rErr.type, rErr.status, rErr.ok],
                badStatusThrew,
                nullBodyStatusThrew,
                sTxt1,
                sTxt2,
                abortedFetchReason,
                fetchStatus: fetchResp.status,
                fetchOk: fetchResp.ok,
                fetchPoweredBy: fetchResp.headers.get("x-powered-by"),
                fetchData,
            });
        })()
        "#,
    );
    let wall_ms = wall_start.elapsed().as_millis();
    let cpu_ms = vm.sandbox.elapsed_cpu_ms();

    assert_eq!(
        res,
        r#"{"getWithBodyThrew":true,"traceThrew":true,"reqUrl":"https://api.convex.local/items","reqMethod":"POST","reqText1":"{\"ok\":true}","reqJson2":{"ok":true},"reqBodyUsed":true,"doubleReadThrew":true,"rJsonStatus":202,"rJsonOk":true,"rJsonCt":"application/json","rJsonBody":{"hello":"kodra"},"rRedirStatus":301,"rRedirLoc":"https://kodra.dev/new","rErrMeta":["error",0,false],"badStatusThrew":true,"nullBodyStatusThrew":true,"sTxt1":"hi!","sTxt2":"hi!","abortedFetchReason":"cancelled-early","fetchStatus":201,"fetchOk":true,"fetchPoweredBy":"Kodra-Sandbox","fetchData":{"url":"https://api.convex.local/upload","method":"PUT","bodyLen":9,"echo":"chunk1-c2"}}"#
    );

    // Pre-aborted fetch MUST NOT have reached HostFetch; only the PUT upload reached it (1 call).
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    let reqs = recorded.lock().unwrap();
    assert_eq!(reqs.len(), 1);
    assert_eq!(reqs[0].method, "PUT");
    assert_eq!(reqs[0].body.as_deref(), Some(b"chunk1-c2".as_slice()));
    assert!(reqs[0]
        .headers
        .iter()
        .any(|(k, v)| k == "x-req" && v == "stream"));

    // Verify CPU timer paused during the 40ms HostFetch sleep!
    assert!(wall_ms >= 35, "Expected >=35ms wall time, got {wall_ms}ms");
    assert!(
        cpu_ms < wall_ms as u64,
        "CPU timer should exclude HostFetch sleep: cpu_ms={cpu_ms}, wall_ms={wall_ms}"
    );

    // Part C: HostFetch error surfaces as rejected Promise<TypeError>
    let mut vm_err = Vm::new();
    vm_err.set_host_fetch(Box::new(MockFetchTransport {
        calls: Arc::new(AtomicUsize::new(0)),
        recorded: Arc::new(Mutex::new(Vec::new())),
        sleep_ms: 0,
        fail_with: Some("connection refused".to_owned()),
    }));
    let err_res = eval_async_str(
        &mut vm_err,
        r#"
        (async () => {
            try {
                await fetch("https://down.local");
                return "UNEXPECTED_OK";
            } catch (e) {
                return (e instanceof TypeError && e.message.includes("connection refused")) ? "OK" : e.message;
            }
        })()
        "#,
    );
    assert_eq!(err_res, "OK");
}

#[test]
fn test_web_streams_gc_stress() {
    let mut vm = Vm::new();
    vm.gc_threshold = 256; // Force frequent mark-sweep GC cycles mid-stream!
    let calls = Arc::new(AtomicUsize::new(0));
    vm.set_host_fetch(Box::new(MockFetchTransport {
        calls: Arc::clone(&calls),
        recorded: Arc::new(Mutex::new(Vec::new())),
        sleep_ms: 0,
        fail_with: None,
    }));

    let res = eval_async_str(
        &mut vm,
        r#"
        (async () => {
            let totalLen = 0;
            for (let i = 0; i < 60; i++) {
                const ac = new AbortController();
                let fired = 0;
                ac.signal.addEventListener("abort", () => { fired++; });

                const h = new Headers({ "X-Iter": String(i), "Accept": "application/json" });
                const blob = new Blob(["row-", String(i), "-", h.get("x-iter")], { type: "text/plain" });
                const bTxt = await blob.text();

                const rs = new ReadableStream({
                    start(ctrl) {
                        ctrl.enqueue(bTxt);
                        ctrl.enqueue(":tail");
                        ctrl.close();
                    },
                });
                const ts = new TransformStream({
                    transform(chunk, ctrl) {
                        ctrl.enqueue(chunk.toUpperCase());
                    },
                });
                const out = [];
                await rs.pipeThrough(ts).pipeTo(new WritableStream({
                    write(c) { out.push(c); },
                }));

                const resp = Response.json({ i, joined: out.join("") });
                const parsed = await resp.json();
                totalLen += parsed.joined.length;

                ac.abort();
                if (fired !== 1) throw new Error("abort listener lost across GC!");
            }

            const fResp = await fetch("https://gc.local/check", {
                method: "POST",
                body: "alive",
            });
            const fJson = await fResp.json();
            return JSON.stringify({ totalLen, echo: fJson.echo, status: fResp.status });
        })()
        "#,
    );
    // Expected: 10 single-digit rows ("ROW-X-X:TAIL" = 12 chars * 10 = 120)
    //         + 50 two-digit rows ("ROW-XX-XX:TAIL" = 14 chars * 50 = 700) => 820
    assert_eq!(res, r#"{"totalLen":820,"echo":"alive","status":201}"#);
    assert!(
        vm.heap.total_gc_runs >= 1,
        "Expected automatic GC cycle during stress test, got {}",
        vm.heap.total_gc_runs
    );

    // Stage 2: Mid-flight GC survival! Create pending streams, pipes, abort listeners,
    // headers, and responses, hammer `collect_garbage()` 10 times while everything is
    // suspended mid-flight, then resume and verify 100% integrity.
    vm.eval(
        r#"
        globalThis.__gcEvents = [];
        globalThis.__gcAc = new AbortController();
        globalThis.__gcAc.signal.addEventListener("abort", () => {
            globalThis.__gcEvents.push("aborted:" + globalThis.__gcAc.signal.reason);
        });
        globalThis.__gcCtrl = null;
        const midRs = new ReadableStream({
            start(ctrl) {
                globalThis.__gcCtrl = ctrl;
                ctrl.enqueue("alpha-");
            },
        });
        const midTs = new TransformStream({
            transform(chunk, ctrl) {
                ctrl.enqueue(chunk.toUpperCase());
            },
            flush(ctrl) {
                ctrl.enqueue("DONE");
            },
        });
        globalThis.__gcOut = [];
        globalThis.__gcPipe = midRs.pipeThrough(midTs).pipeTo(
            new WritableStream({
                write(c) { globalThis.__gcOut.push(c); },
            })
        );
        "#,
    )
    .expect("mid-flight setup failed");
    vm.drain_microtasks();

    for _ in 0..10 {
        vm.collect_garbage();
    }

    let mid_res = eval_async_str(
        &mut vm,
        r#"
        (async () => {
            globalThis.__gcCtrl.enqueue("beta-");
            globalThis.__gcCtrl.close();
            await globalThis.__gcPipe;
            globalThis.__gcAc.abort("survived-gc");
            return JSON.stringify({
                out: globalThis.__gcOut,
                events: globalThis.__gcEvents,
            });
        })()
        "#,
    );
    assert_eq!(
        mid_res,
        r#"{"out":["ALPHA-","BETA-","DONE"],"events":["aborted:survived-gc"]}"#
    );
    assert!(
        vm.heap.total_gc_runs >= 10,
        "Expected >=10 total GC runs, got {}",
        vm.heap.total_gc_runs
    );
    // Also verify dummy Value import sanity (keep Value used)
    assert_eq!(Value::from_int(1).as_int(), Some(1));
}

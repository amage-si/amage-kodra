use kodra_vm::{GcStats, HostRng, SandboxConfig, Vm};
use std::path::Path;
use std::process::Command;

/// Run a JS snippet (which may resolve asynchronously via `globalThis.__out = ...`),
/// draining microtasks and returning the serialized string result.
fn eval_js(src: &str) -> String {
    let mut vm = Vm::new();
    let val = vm.eval(src).unwrap_or_else(|e| panic!("eval failed: {e}"));
    vm.val_to_rust_string(val)
}

/// Run an async JS script that writes its final string result to `globalThis.__result`
/// (or throws into `globalThis.__err`), drain all microtasks, and return the result.
fn eval_async(src: &str) -> String {
    let wrapped = format!(
        r#"
        globalThis.__result = undefined;
        globalThis.__err = undefined;
        (async () => {{
            try {{
                globalThis.__result = await (async () => {{
                    {src}
                }})();
            }} catch (e) {{
                globalThis.__err = (e && e.name ? e.name + ": " + e.message : String(e));
            }}
        }})();
        "#
    );
    let mut vm = Vm::new();
    vm.eval(&wrapped)
        .unwrap_or_else(|e| panic!("async wrapper eval failed: {e}"));
    vm.drain_microtasks();
    let err = vm
        .eval("globalThis.__err")
        .unwrap_or_else(|e| panic!("reading __err failed: {e}"));
    if !err.is_undefined() {
        panic!("async JS threw: {}", vm.val_to_rust_string(err));
    }
    let res = vm
        .eval("globalThis.__result")
        .unwrap_or_else(|e| panic!("reading __result failed: {e}"));
    assert!(
        !res.is_undefined(),
        "async JS did not settle (unresolved promise)"
    );
    vm.val_to_rust_string(res)
}

fn resolve_node_v26_bin() -> Option<String> {
    let candidate = std::env::var("NODE_BIN")
        .ok()
        .filter(|s| !s.is_empty())
        .or_else(|| {
            std::env::var("HOME")
                .ok()
                .filter(|s| !s.is_empty())
                .map(|h| format!("{h}/.local/opt/bench-runtimes/node-v26.15.0-linux-x64/bin/node"))
        })?;
    if Path::new(&candidate).exists() {
        Some(candidate)
    } else {
        None
    }
}

#[test]
fn startup_object_budget_stays_lean_and_lazy() {
    let vm = Vm::new();
    // Heap::new() pre-allocates 1536 slots (< 128 KB glibc mmap threshold).
    // Startup must stay well below 1536 and keep heavy prototypes/subtle lazy!
    assert!(
        vm.heap.objects.len() < 1300,
        "startup object count grew too high: {} (must stay < 1300)",
        vm.heap.objects.len()
    );
    assert_eq!(vm.web_apis_state.url_proto, 0, "URL.prototype must be lazy");
    assert_eq!(
        vm.web_apis_state.url_search_params_proto, 0,
        "URLSearchParams.prototype must be lazy"
    );
    assert_eq!(
        vm.web_apis_state.dom_exception_proto, 0,
        "DOMException.prototype must be lazy"
    );
    assert_eq!(
        vm.web_apis_state.subtle_crypto_obj, 0,
        "crypto.subtle must be lazy"
    );
    assert_eq!(
        vm.web_apis_state.crypto_key_proto, 0,
        "CryptoKey.prototype must be lazy"
    );
}

#[test]
fn dom_exception_spec_inheritance_codes_and_constants() {
    let out = eval_js(
        r#"
        const d0 = new DOMException();
        const d1 = new DOMException("bad char", "InvalidCharacterError");
        const d2 = new DOMException("cannot clone", "DataCloneError");
        const d3 = new DOMException("aborted", "AbortError");
        const d4 = new DOMException("unsupported", "NotSupportedError");
        const d5 = new DOMException("denied", "InvalidAccessError");
        const d6 = new DOMException("bad syntax", "SyntaxError");
        const d7 = new DOMException("op failed", "OperationError");
        const d8 = new DOMException("timed out", "TimeoutError");
        const d9 = new DOMException("quota", "QuotaExceededError");
        const d10 = new DOMException("mismatch", "TypeMismatchError");
        const dCustom = new DOMException("hi", "MyCustomError");

        JSON.stringify({
            d0: [d0.name, d0.message, d0.code],
            d1: [
                d1.name, d1.message, d1.code,
                d1 instanceof DOMException,
                d1 instanceof Error,
                Object.getPrototypeOf(DOMException.prototype) === Error.prototype,
                Object.prototype.toString.call(d1),
                d1.toString(),
                typeof d1.stack === "string" && d1.stack.length > 0,
            ],
            codes: [d2.code, d3.code, d4.code, d5.code, d6.code, d7.code, d8.code, d9.code, d10.code, dCustom.code],
            consts: [
                DOMException.INDEX_SIZE_ERR,
                DOMException.INVALID_CHARACTER_ERR,
                DOMException.NOT_SUPPORTED_ERR,
                DOMException.SYNTAX_ERR,
                DOMException.INVALID_ACCESS_ERR,
                DOMException.TYPE_MISMATCH_ERR,
                DOMException.ABORT_ERR,
                DOMException.QUOTA_EXCEEDED_ERR,
                DOMException.TIMEOUT_ERR,
                DOMException.DATA_CLONE_ERR,
                DOMException.prototype.DATA_CLONE_ERR,
            ],
        })
        "#,
    );
    assert_eq!(
        out,
        r#"{"d0":["Error","",0],"d1":["InvalidCharacterError","bad char",5,true,true,true,"[object DOMException]","InvalidCharacterError: bad char",true],"codes":[25,20,9,15,12,0,23,22,17,0],"consts":[1,5,9,12,15,17,20,22,23,25,25]}"#
    );
}

#[test]
fn url_and_url_search_params_whatwg_comprehensive() {
    let out = eval_js(
        r#"
        const u1 = new URL("https://user:p%40ss@Example.COM:443/a/b/../c/./d?x=1&y=hello%20world#sec tion");
        const u2 = new URL("../e?k=v#h", "https://example.com/a/b/c?old=1#old");
        const u3 = new URL("http://[::1]:8080/api");
        const u4 = new URL("http://[2001:0db8:0000:0000:0000:ff00:0042:8329]/");
        const u5 = new URL("http://[::ffff:192.0.2.128]/");
        const u6 = new URL("http://127.1:80/test");
        const u7 = new URL("https://münchen.de/straße");
        const u8 = new URL("file://localhost/tmp/my file.txt");
        const u9 = new URL("mailto:user@example.com");
        const u10 = new URL("wss://live.convex.cloud:443/ws");
        const u11 = new URL("custom://host:9000/p/../q?a=1#b");

        // Live setters + bidirectional searchParams sync
        const live = new URL("https://api.example.com:8443/v1/items?tag=b&tag=a#top");
        const sp = live.searchParams;
        const sameRef = live.searchParams === sp;
        sp.append("tag", "c");
        const afterAppend = live.search;
        sp.sort();
        const afterSort = live.href;
        live.search = "?z=9&m=2&z=1";
        const afterSearchSet = [sp.size, sp.get("z"), sp.getAll("z"), sp.has("z", "1"), sp.has("z", "99")];
        sp.delete("z", "9");
        const afterDelVal = [sp.toString(), live.search];
        sp.set("m", "42");
        const afterSet = live.href;

        live.protocol = "http:";
        live.username = "alice smith";
        live.password = "s:3/c";
        live.hostname = "next.example.org";
        live.port = "80"; // default for http -> omitted!
        live.pathname = "/v2/docs/hello world";
        live.hash = "bottom";
        const afterAllSetters = [
            live.protocol, live.username, live.password, live.host, live.hostname,
            live.port, live.origin, live.pathname, live.hash, live.href,
            live.toString() === live.href, live.toJSON() === live.href,
        ];

        // URL.canParse & URL.parse
        const staticChecks = [
            URL.canParse("https://ok.test"),
            URL.canParse("/rel", "https://ok.test/a/b"),
            URL.canParse("not a url"),
            URL.parse("not a url") === null,
            URL.parse("/x", "https://ok.test/a/b").href,
        ];

        // Invalid URL throws TypeError
        let badErr = "";
        try { new URL("not a valid url"); } catch (e) { badErr = e.name; }

        // URLSearchParams constructors & iteration
        const pStr = new URLSearchParams("?a=hello+world&b=%2B1&a=2");
        const pArr = new URLSearchParams([["x", "1"], ["y", "2"]]);
        const pObj = new URLSearchParams({ k: "v!~()*", n: 7 });
        const pClone = new URLSearchParams(pStr);
        const iterEntries = [...pStr];
        const iterKeys = [...pStr.keys()];
        const iterVals = [...pStr.values()];
        const fe = [];
        pArr.forEach((v, k) => fe.push(k + "=" + v));

        JSON.stringify({
            u1: [u1.href, u1.origin, u1.protocol, u1.username, u1.password, u1.host, u1.hostname, u1.port, u1.pathname, u1.search, u1.hash],
            u2: u2.href,
            u3: [u3.hostname, u3.host, u3.port, u3.origin],
            u4: u4.hostname,
            u5: u5.hostname,
            u6: u6.href,
            u7: u7.href,
            u8: [u8.origin, u8.href],
            u9: [u9.origin, u9.pathname, u9.href],
            u10: [u10.origin, u10.href],
            u11: [u11.origin, u11.host, u11.href],
            sameRef,
            afterAppend,
            afterSort,
            afterSearchSet,
            afterDelVal,
            afterSet,
            afterAllSetters,
            staticChecks,
            badErr,
            pObjStr: pObj.toString(),
            pCloneStr: pClone.toString(),
            iterEntries,
            iterKeys,
            iterVals,
            fe,
            instanceChecks: [u1 instanceof URL, sp instanceof URLSearchParams],
        })
        "#,
    );

    let expected = concat!(
        r##"{"u1":["https://user:p%40ss@example.com/a/c/d?x=1&y=hello%20world#sec%20tion","https://example.com","https:","user","p%40ss","example.com","example.com","","/a/c/d","?x=1&y=hello%20world","#sec%20tion"],"##,
        r#""u2":"https://example.com/a/e?k=v#h","#,
        r#""u3":["[::1]","[::1]:8080","8080","http://[::1]:8080"],"#,
        r#""u4":"[2001:db8::ff00:42:8329]","#,
        r#""u5":"[::ffff:c000:280]","#,
        r#""u6":"http://127.0.0.1/test","#,
        r#""u7":"https://xn--mnchen-3ya.de/stra%C3%9Fe","#,
        r#""u8":["null","file:///tmp/my%20file.txt"],"#,
        r#""u9":["null","user@example.com","mailto:user@example.com"],"#,
        r#""u10":["wss://live.convex.cloud","wss://live.convex.cloud/ws"],"#,
        r#""u11":["null","host:9000","custom://host:9000/q?a=1#b"],"#,
        r#""sameRef":true,"#,
        r#""afterAppend":"?tag=b&tag=a&tag=c","#,
        r#""afterSort":"https://api.example.com:8443/v1/items?tag=b&tag=a&tag=c#top","#,
        r#""afterSearchSet":[3,"9",["9","1"],true,false],"#,
        r#""afterDelVal":["m=2&z=1","?m=2&z=1"],"#,
        r#""afterSet":"https://api.example.com:8443/v1/items?m=42&z=1#top","#,
        r##""afterAllSetters":["http:","alice%20smith","s%3A3%2Fc","next.example.org","next.example.org","","http://next.example.org","/v2/docs/hello%20world","#bottom","http://alice%20smith:s%3A3%2Fc@next.example.org/v2/docs/hello%20world?m=42&z=1#bottom",true,true],"##,
        r#""staticChecks":[true,true,false,true,"https://ok.test/x"],"#,
        r#""badErr":"TypeError","#,
        r#""pObjStr":"k=v%21%7E%28%29*&n=7","#,
        r#""pCloneStr":"a=hello+world&b=%2B1&a=2","#,
        r#""iterEntries":[["a","hello world"],["b","+1"],["a","2"]],"#,
        r#""iterKeys":["a","b","a"],"#,
        r#""iterVals":["hello world","+1","2"],"#,
        r#""fe":["x=1","y=2"],"#,
        r#""instanceChecks":[true,true]}"#,
    );
    assert_eq!(out, expected);
}

#[test]
fn atob_and_btoa_strict_whatwg_compliance() {
    let out = eval_js(
        r#"
        // Full 0..255 Latin-1 roundtrip
        let latin1 = "";
        for (let i = 0; i < 256; i++) latin1 += String.fromCharCode(i);
        const enc = btoa(latin1);
        const dec = atob(enc);
        let rtOk = dec.length === 256;
        for (let i = 0; i < 256; i++) {
            if (dec.charCodeAt(i) !== i) rtOk = false;
        }

        // Forgiving ASCII whitespace & optional padding
        const wsOk = atob(" \t\n\x0C\r SGVs bG8= ") === "Hello";
        const noPad2 = atob("YQ") === "a";
        const noPad3 = atob("YWI") === "ab";

        function catchDom(fn) {
            try { fn(); return "NO_ERR"; }
            catch (e) { return [e instanceof DOMException, e.name, e.code]; }
        }
        function catchName(fn) {
            try { fn(); return "NO_ERR"; }
            catch (e) { return e.name; }
        }

        JSON.stringify({
            rtOk,
            wsOk,
            noPad2,
            noPad3,
            btoaEmoji: catchDom(() => btoa("😀")),
            btoaU100: catchDom(() => btoa("\u0100")),
            atobLen1: catchDom(() => atob("abcde")),
            atobBadChar: catchDom(() => atob("ab$d")),
            atobVtab: catchDom(() => atob("SGVs\x0BbG8=")),
            atobNbsp: catchDom(() => atob("SGVs\u00A0bG8=")),
            atobBadPad: catchDom(() => atob("ab=")),
            atobZeroArgs: catchName(() => atob()),
            btoaZeroArgs: catchName(() => btoa()),
        })
        "#,
    );
    assert_eq!(
        out,
        r#"{"rtOk":true,"wsOk":true,"noPad2":true,"noPad3":true,"btoaEmoji":[true,"InvalidCharacterError",5],"btoaU100":[true,"InvalidCharacterError",5],"atobLen1":[true,"InvalidCharacterError",5],"atobBadChar":[true,"InvalidCharacterError",5],"atobVtab":[true,"InvalidCharacterError",5],"atobNbsp":[true,"InvalidCharacterError",5],"atobBadPad":[true,"InvalidCharacterError",5],"atobZeroArgs":"TypeError","btoaZeroArgs":"TypeError"}"#
    );
}

#[test]
fn structured_clone_cycles_typed_arrays_transfer_errors_and_rejections() {
    let out = eval_js(
        r#"
        // 1. Cycles, shared refs, BigInt, Date, RegExp, Map, Set, sparse Array
        const shared = { tag: "shared" };
        const obj = {
            bi: 123456789012345678901234567890n,
            dt: new Date(1700000000000),
            re: /abc+/gi,
            s1: shared,
            s2: shared,
            negZero: -0,
        };
        obj.re.lastIndex = 5;
        obj.self = obj;
        const m = new Map();
        m.set("self", m);
        m.set(shared, 99);
        obj.map = m;
        const s = new Set();
        s.add(s);
        s.add(42);
        obj.set = s;
        const arr = [1, , 3];
        arr.extra = "yes";
        obj.arr = arr;
        const sparse = [];
        sparse[5000000] = 77;
        obj.sparse = sparse;

        const c = structuredClone(obj);
        const cycleOk = c !== obj && c.self === c && c.s1 === c.s2 && c.s1 !== shared;
        const primOk = c.bi === 123456789012345678901234567890n && Object.is(c.negZero, -0);
        const dateReOk = c.dt instanceof Date && c.dt.getTime() === 1700000000000
            && c.re instanceof RegExp && c.re.source === "abc+" && c.re.flags === "gi" && c.re.lastIndex === 0;
        const mapSetOk = c.map.get("self") === c.map && c.map.get(c.s1) === 99 && c.set.has(c.set) && c.set.has(42);
        const arrOk = c.arr.length === 3 && c.arr[0] === 1 && c.arr[1] === undefined && c.arr[2] === 3 && c.arr.extra === "yes"
            && c.sparse.length === 5000001 && !Object.hasOwn(c.sparse, "1") && c.sparse[5000000] === 77;

        // 1b. All 12 TypedArray kinds preserved with exact prototypes & values
        const allTaSrc = [
            new Int8Array([-1, 127]),
            new Uint8Array([0, 255]),
            new Uint8ClampedArray([10, 255]),
            new Int16Array([-32000, 32000]),
            new Uint16Array([0, 65535]),
            new Int32Array([-100000, 100000]),
            new Uint32Array([0, 4000000000]),
            new Float16Array([1.5, -2.5]),
            new Float32Array([1.25, -3.5]),
            new Float64Array([Math.PI, -Math.E]),
            new BigInt64Array([-9007199254740993n, 9007199254740993n]),
            new BigUint64Array([0n, 18446744073709551615n]),
        ];
        const allTaCloned = structuredClone(allTaSrc);
        const all12TaOk = allTaCloned.length === 12 && allTaCloned.every((ta, idx) =>
            Object.getPrototypeOf(ta) === Object.getPrototypeOf(allTaSrc[idx])
            && ta.buffer !== allTaSrc[idx].buffer
            && ta.length === 2
            && ta[0] === allTaSrc[idx][0]
            && ta[1] === allTaSrc[idx][1]
        );

        // 2. Shared ArrayBuffer across multiple TypedArrays & DataView
        const ab = new ArrayBuffer(16);
        const u8 = new Uint8Array(ab);
        for (let i = 0; i < 16; i++) u8[i] = i + 1;
        const u16 = new Uint16Array(ab, 4, 4);
        const dv = new DataView(ab, 2, 6);
        const views = structuredClone({ u8, u16, dv });
        views.u8[0] = 255;
        const bufCopyOk = u8[0] === 1 && views.u8[0] === 255
            && views.u8.buffer === views.u16.buffer
            && views.u8.buffer === views.dv.buffer
            && views.u16.byteOffset === 4 && views.u16.length === 4
            && views.dv.byteOffset === 2 && views.dv.byteLength === 6
            && views.dv.getUint8(0) === 3;

        // 3. Transfer list detaches original ArrayBuffer atomically
        const tBuf = new ArrayBuffer(8);
        new Uint8Array(tBuf).set([10, 20, 30, 40, 50, 60, 70, 80]);
        const tClone = structuredClone(new Uint8Array(tBuf, 2, 4), { transfer: [tBuf] });
        const transferOk = tBuf.detached === true && tBuf.byteLength === 0
            && tClone.length === 4 && tClone[0] === 30 && tClone[3] === 60;

        // 4. Atomic transfer failure: original buffer stays attached if clone throws!
        const keepBuf = new ArrayBuffer(4);
        let atomicErr = "";
        try { structuredClone({ bad: () => {}, buf: keepBuf }, { transfer: [keepBuf] }); }
        catch (e) { atomicErr = e.name + ":" + e.code; }
        const atomicOk = keepBuf.detached === false && keepBuf.byteLength === 4;

        // 5. Error + cause + DOMException
        const err = new TypeError("bad input", { cause: { code: 400 } });
        const errC = structuredClone(err);
        const de = new DOMException("stopped", "AbortError");
        const deC = structuredClone(de);
        const errOk = errC instanceof TypeError && errC.message === "bad input" && errC.cause.code === 400
            && deC instanceof DOMException && deC.name === "AbortError" && deC.code === 20 && deC.message === "stopped";

        // 6. Rejections -> DOMException(DataCloneError, 25)
        function rejCode(fn) {
            try { fn(); return "NO_ERR"; }
            catch (e) { return (e instanceof DOMException) + ":" + e.name + ":" + e.code; }
        }
        const rejections = [
            rejCode(() => structuredClone(() => 1)),
            rejCode(() => structuredClone(Symbol("x"))),
            rejCode(() => structuredClone(new WeakMap())),
            rejCode(() => structuredClone(new WeakSet())),
            rejCode(() => structuredClone(Promise.resolve(1))),
            rejCode(() => structuredClone(tBuf)), // already detached!
            rejCode(() => structuredClone(keepBuf, { transfer: [keepBuf, keepBuf] })), // duplicate!
        ];

        JSON.stringify({ cycleOk, primOk, dateReOk, mapSetOk, arrOk, all12TaOk, bufCopyOk, transferOk, atomicErr, atomicOk, errOk, rejections })
        "#,
    );
    assert_eq!(
        out,
        r#"{"cycleOk":true,"primOk":true,"dateReOk":true,"mapSetOk":true,"arrOk":true,"all12TaOk":true,"bufCopyOk":true,"transferOk":true,"atomicErr":"DataCloneError:25","atomicOk":true,"errOk":true,"rejections":["true:DataCloneError:25","true:DataCloneError:25","true:DataCloneError:25","true:DataCloneError:25","true:DataCloneError:25","true:DataCloneError:25","true:DataCloneError:25"]}"#
    );
}

#[test]
fn subtle_crypto_official_nist_and_rfc_vectors() {
    let out = eval_async(
        r#"
        const enc = new TextEncoder();
        const hex = (buf) => Array.from(new Uint8Array(buf)).map(b => b.toString(16).padStart(2, "0")).join("");
        const fromHex = (h) => {
            const out = new Uint8Array(h.length / 2);
            for (let i = 0; i < out.length; i++) out[i] = parseInt(h.slice(2 * i, 2 * i + 2), 16);
            return out;
        };

        // 1. FIPS 180-4 Digests ("abc" and "")
        const sha1Empty = hex(await crypto.subtle.digest("SHA-1", new Uint8Array(0)));
        const sha1Abc = hex(await crypto.subtle.digest("sha-1", enc.encode("abc")));
        const sha256Empty = hex(await crypto.subtle.digest("SHA-256", new Uint8Array(0)));
        const sha256Abc = hex(await crypto.subtle.digest({ name: "SHA-256" }, enc.encode("abc")));
        const sha384Abc = hex(await crypto.subtle.digest("SHA-384", enc.encode("abc")));
        const sha512Abc = hex(await crypto.subtle.digest("SHA-512", enc.encode("abc")));

        // 2. RFC 4231 HMAC-SHA-256 Test Case 2 (key = "Jefe", data = "what do ya want for nothing?")
        //    and Test Case 6 (131-byte key > 64B block size!)
        const hmacKey2 = await crypto.subtle.importKey(
            "raw", enc.encode("Jefe"), { name: "HMAC", hash: "SHA-256" }, true, ["sign", "verify"]
        );
        const hmacSig2 = await crypto.subtle.sign("HMAC", hmacKey2, enc.encode("what do ya want for nothing?"));
        const hmacVerifyOk = await crypto.subtle.verify("HMAC", hmacKey2, hmacSig2, enc.encode("what do ya want for nothing?"));
        const badSig = new Uint8Array(hmacSig2.slice(0));
        badSig[0] ^= 1;
        const hmacVerifyBad = await crypto.subtle.verify("HMAC", hmacKey2, badSig, enc.encode("what do ya want for nothing?"));

        const longKeyBytes = new Uint8Array(131).fill(0xaa);
        const hmacKey6 = await crypto.subtle.importKey(
            "raw", longKeyBytes, { name: "HMAC", hash: "SHA-256" }, false, ["sign"]
        );
        const hmacSig6 = hex(await crypto.subtle.sign(
            "HMAC", hmacKey6, enc.encode("Test Using Larger Than Block-Size Key - Hash Key First")
        ));

        // 3. NIST SP 800-38D AES-GCM Test Case 4 (AES-128, 96-bit IV, 60B PT, 20B AAD)
        const gcmKey4 = await crypto.subtle.importKey(
            "raw", fromHex("feffe9928665731c6d6a8f9467308308"), "AES-GCM", true, ["encrypt", "decrypt"]
        );
        const gcmIv4 = fromHex("cafebabefacedbaddecaf888");
        const gcmPt4 = fromHex("d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a721c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b39");
        const gcmAad4 = fromHex("feedfacedeadbeeffeedfacedeadbeefabaddad2");
        const gcmCt4 = await crypto.subtle.encrypt({ name: "AES-GCM", iv: gcmIv4, additionalData: gcmAad4 }, gcmKey4, gcmPt4);
        const gcmDec4 = await crypto.subtle.decrypt({ name: "AES-GCM", iv: gcmIv4, additionalData: gcmAad4 }, gcmKey4, gcmCt4);

        // NIST SP 800-38D Test Case 5 (64-bit non-96-bit IV!)
        const gcmIv5 = fromHex("cafebabefacedbad");
        const gcmCt5 = await crypto.subtle.encrypt({ name: "AES-GCM", iv: gcmIv5, additionalData: gcmAad4 }, gcmKey4, gcmPt4);

        // AES-256-GCM Test Case 16 (60B PT + 20B AAD)
        const gcmKey16 = await crypto.subtle.importKey(
            "raw", fromHex("feffe9928665731c6d6a8f9467308308feffe9928665731c6d6a8f9467308308"),
            "AES-GCM", true, ["encrypt", "decrypt"]
        );
        const gcmCt16 = await crypto.subtle.encrypt({ name: "AES-GCM", iv: gcmIv4, additionalData: gcmAad4 }, gcmKey16, gcmPt4);

        // Tamper rejection on GCM (flip 1 bit in tag, ciphertext, and AAD)
        let tamperTagErr = "";
        try {
            const bad = new Uint8Array(gcmCt4.slice(0));
            bad[bad.length - 1] ^= 0x01;
            await crypto.subtle.decrypt({ name: "AES-GCM", iv: gcmIv4, additionalData: gcmAad4 }, gcmKey4, bad);
        } catch (e) { tamperTagErr = e.name; }
        let tamperAadErr = "";
        try {
            const badAad = new Uint8Array(gcmAad4);
            badAad[0] ^= 0x80;
            await crypto.subtle.decrypt({ name: "AES-GCM", iv: gcmIv4, additionalData: badAad }, gcmKey4, gcmCt4);
        } catch (e) { tamperAadErr = e.name; }

        // 4. NIST SP 800-38A AES-128-CBC (F.2.1) + PKCS#7 tamper rejection
        const cbcKey = await crypto.subtle.importKey(
            "raw", fromHex("2b7e151628aed2a6abf7158809cf4f3c"), "AES-CBC", true, ["encrypt", "decrypt"]
        );
        const cbcIv = fromHex("000102030405060708090a0b0c0d0e0f");
        const cbcPt = fromHex("6bc1bee22e409f96e93d7e117393172a");
        const cbcCt = await crypto.subtle.encrypt({ name: "AES-CBC", iv: cbcIv }, cbcKey, cbcPt);
        const cbcDec = await crypto.subtle.decrypt({ name: "AES-CBC", iv: cbcIv }, cbcKey, cbcCt);
        let cbcPadErr = "";
        try {
            const bad = new Uint8Array(cbcCt.slice(0));
            bad[bad.length - 1] ^= 0x01;
            await crypto.subtle.decrypt({ name: "AES-CBC", iv: cbcIv }, cbcKey, bad);
        } catch (e) { cbcPadErr = e.name; }

        // 5. NIST SP 800-38A AES-128-CTR (F.5.1)
        const ctrKey = await crypto.subtle.importKey(
            "raw", fromHex("2b7e151628aed2a6abf7158809cf4f3c"), "AES-CTR", true, ["encrypt", "decrypt"]
        );
        const ctrBlock = fromHex("f0f1f2f3f4f5f6f7f8f9fafbfcfdfeff");
        const ctrPt = fromHex("6bc1bee22e409f96e93d7e117393172aae2d8a571e03ac9c9eb76fac45af8e51");
        const ctrCt = await crypto.subtle.encrypt({ name: "AES-CTR", counter: ctrBlock, length: 64 }, ctrKey, ctrPt);
        const ctrDec = await crypto.subtle.decrypt({ name: "AES-CTR", counter: ctrBlock, length: 64 }, ctrKey, ctrCt);

        // 6. RFC 6070 PBKDF2-HMAC-SHA1 ("password", "salt", 4096, 160 bits)
        const pbkBase = await crypto.subtle.importKey("raw", enc.encode("password"), "PBKDF2", false, ["deriveBits", "deriveKey"]);
        const pbkBits = hex(await crypto.subtle.deriveBits(
            { name: "PBKDF2", salt: enc.encode("salt"), iterations: 4096, hash: "SHA-1" }, pbkBase, 160
        ));

        // 7. RFC 5869 HKDF-SHA-256 Test Case 1 (42 bytes = 336 bits)
        const hkdfBase = await crypto.subtle.importKey(
            "raw", fromHex("0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b"), "HKDF", false, ["deriveBits", "deriveKey"]
        );
        const hkdfBits = hex(await crypto.subtle.deriveBits(
            {
                name: "HKDF",
                hash: "SHA-256",
                salt: fromHex("000102030405060708090a0b0c"),
                info: fromHex("f0f1f2f3f4f5f6f7f8f9"),
            },
            hkdfBase,
            42 * 8
        ));

        // 8. RFC 8032 §7.1 Ed25519 Test Vector 1 (empty message) & Vector 2 (0x72)
        const edSeed1 = fromHex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60");
        const edPkcs8Prefix = fromHex("302e020100300506032b657004220420");
        const edPkcs8_1 = new Uint8Array(48);
        edPkcs8_1.set(edPkcs8Prefix, 0);
        edPkcs8_1.set(edSeed1, 16);
        const edPriv1 = await crypto.subtle.importKey("pkcs8", edPkcs8_1, "Ed25519", true, ["sign"]);
        const edJwk1 = await crypto.subtle.exportKey("jwk", edPriv1);
        const edPub1 = await crypto.subtle.importKey(
            "raw", fromHex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a"),
            "Ed25519", true, ["verify"]
        );
        const edSig1 = await crypto.subtle.sign("Ed25519", edPriv1, new Uint8Array(0));
        const edVer1Ok = await crypto.subtle.verify("Ed25519", edPub1, edSig1, new Uint8Array(0));
        const edVer1Bad = await crypto.subtle.verify("Ed25519", edPub1, edSig1, new Uint8Array([0x01]));

        // 9. Non-extractable key protection & JWK export/import roundtrip
        let nonExtErr = "";
        try { await crypto.subtle.exportKey("raw", hmacKey6); } catch (e) { nonExtErr = e.name; }
        const jwkExport = await crypto.subtle.exportKey("jwk", gcmKey4);
        const jwkReimport = await crypto.subtle.importKey("jwk", jwkExport, "AES-GCM", true, ["decrypt"]);
        const jwkDec = await crypto.subtle.decrypt({ name: "AES-GCM", iv: gcmIv4, additionalData: gcmAad4 }, jwkReimport, gcmCt4);

        return JSON.stringify({
            sha1Empty,
            sha1Abc,
            sha256Empty,
            sha256Abc,
            sha384Abc,
            sha512Abc,
            hmacSig2: hex(hmacSig2),
            hmacVerifyOk,
            hmacVerifyBad,
            hmacSig6,
            gcmCt4: hex(gcmCt4),
            gcmDec4Match: hex(gcmDec4) === hex(gcmPt4),
            gcmCt5: hex(gcmCt5),
            gcmCt16: hex(gcmCt16),
            tamperTagErr,
            tamperAadErr,
            cbcFirstBlock: hex(cbcCt).slice(0, 32),
            cbcDecMatch: hex(cbcDec) === hex(cbcPt),
            cbcPadErr,
            ctrCt: hex(ctrCt),
            ctrDecMatch: hex(ctrDec) === hex(ctrPt),
            pbkBits,
            hkdfBits,
            edSig1: hex(edSig1),
            edVer1Ok,
            edVer1Bad,
            edJwk1KtyCrv: edJwk1.kty + "/" + edJwk1.crv,
            nonExtErr,
            jwkAlg: jwkExport.alg,
            jwkRoundtrip: hex(jwkDec) === hex(gcmPt4),
        });
        "#,
    );

    let expected = concat!(
        r#"{"sha1Empty":"da39a3ee5e6b4b0d3255bfef95601890afd80709","#,
        r#""sha1Abc":"a9993e364706816aba3e25717850c26c9cd0d89d","#,
        r#""sha256Empty":"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855","#,
        r#""sha256Abc":"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad","#,
        r#""sha384Abc":"cb00753f45a35e8bb5a03d699ac65007272c32ab0eded1631a8b605a43ff5bed8086072ba1e7cc2358baeca134c825a7","#,
        r#""sha512Abc":"ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f","#,
        r#""hmacSig2":"5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843","#,
        r#""hmacVerifyOk":true,"#,
        r#""hmacVerifyBad":false,"#,
        r#""hmacSig6":"60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54","#,
        r#""gcmCt4":"42831ec2217774244b7221b784d0d49ce3aa212f2c02a4e035c17e2329aca12e21d514b25466931c7d8f6a5aac84aa051ba30b396a0aac973d58e0915bc94fbc3221a5db94fae95ae7121a47","#,
        r#""gcmDec4Match":true,"#,
        r#""gcmCt5":"61353b4c2806934a777ff51fa22a4755699b2a714fcdc6f83766e5f97b6c742373806900e49f24b22b097544d4896b424989b5e1ebac0f07c23f45983612d2e79e3b0785561be14aaca2fccb","#,
        r#""gcmCt16":"522dc1f099567d07f47f37a32a84427d643a8cdcbfe5c0c97598a2bd2555d1aa8cb08e48590dbb3da7b08b1056828838c5f61e6393ba7a0abcc9f66276fc6ece0f4e1768cddf8853bb2d551b","#,
        r#""tamperTagErr":"OperationError","#,
        r#""tamperAadErr":"OperationError","#,
        r#""cbcFirstBlock":"7649abac8119b246cee98e9b12e9197d","#,
        r#""cbcDecMatch":true,"#,
        r#""cbcPadErr":"OperationError","#,
        r#""ctrCt":"874d6191b620e3261bef6864990db6ce9806f66b7970fdff8617187bb9fffdff","#,
        r#""ctrDecMatch":true,"#,
        r#""pbkBits":"4b007901b765489abead49d926f721d065a429c1","#,
        r#""hkdfBits":"3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf34007208d5b887185865","#,
        r#""edSig1":"e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b","#,
        r#""edVer1Ok":true,"#,
        r#""edVer1Bad":false,"#,
        r#""edJwk1KtyCrv":"OKP/Ed25519","#,
        r#""nonExtErr":"InvalidAccessError","#,
        r#""jwkAlg":"A128GCM","#,
        r#""jwkRoundtrip":true}"#,
    );
    assert_eq!(out, expected);
}

#[test]
fn crypto_random_determinism_rng_seed_host_rng_and_validation() {
    // 1. Two VMs with identical `rng_seed` MUST produce identical `getRandomValues`, `randomUUID`, and generated keys!
    let script = r#"
        const a = new Uint8Array(16);
        crypto.getRandomValues(a);
        const b = new Uint32Array(4);
        crypto.getRandomValues(b);
        const u1 = crypto.randomUUID();
        const u2 = crypto.randomUUID();
        // Validate RFC 4122 v4 format
        const uuidRe = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/;
        JSON.stringify({
            a: Array.from(a),
            b: Array.from(b),
            u1,
            u2,
            valid: uuidRe.test(u1) && uuidRe.test(u2) && u1 !== u2,
        })
    "#;

    let run_seeded = |seed: u64| {
        let mut vm = Vm::new();
        let mut cfg = SandboxConfig::unrestricted();
        cfg.rng_seed = Some(seed);
        vm.configure_sandbox(cfg);
        let v = vm.eval(script).expect("seeded eval failed");
        vm.val_to_rust_string(v)
    };
    let r1 = run_seeded(0x1234_5678_9ABC_DEF0);
    let r2 = run_seeded(0x1234_5678_9ABC_DEF0);
    let r3 = run_seeded(0x9999_8888_7777_6666);
    assert_eq!(r1, r2, "identical rng_seed must yield bit-exact crypto output");
    assert_ne!(r1, r3, "different rng_seed must yield different crypto output");
    assert!(r1.contains(r#""valid":true"#));

    // 2. Pluggable HostRng is respected directly
    struct CountingRng(u8);
    impl HostRng for CountingRng {
        fn next_f64(&mut self) -> f64 {
            0.5
        }
        fn fill_bytes(&mut self, dst: &mut [u8]) {
            for b in dst {
                *b = self.0;
                self.0 = self.0.wrapping_add(1);
            }
        }
    }
    let mut vm_host = Vm::new();
    vm_host.set_host_rng(Box::new(CountingRng(10)));
    let host_out = vm_host
        .eval(
            r#"
            const arr = new Uint8Array(4);
            const ret = crypto.getRandomValues(arr);
            JSON.stringify([ret === arr, Array.from(arr), crypto.randomUUID()])
            "#,
        )
        .expect("host rng eval failed");
    // Next 16 bytes from CountingRng starting at 14 (0x0e..0x1d), with version 4 & variant 10xx:
    // byte 6 = (0x14 & 0x0f) | 0x40 = 0x44, byte 8 = (0x16 & 0x3f) | 0x80 = 0x96
    assert_eq!(
        vm_host.val_to_rust_string(host_out),
        r#"[true,[10,11,12,13],"0e0f1011-1213-4415-9617-18191a1b1c1d"]"#
    );

    // 3. Error validation for Float TypedArrays & > 65536 bytes
    let err_out = eval_js(
        r#"
        function cap(fn) {
            try { fn(); return "OK"; }
            catch (e) { return (e instanceof DOMException) + ":" + e.name + ":" + e.code; }
        }
        JSON.stringify([
            cap(() => crypto.getRandomValues(new Float32Array(4))),
            cap(() => crypto.getRandomValues(new Float64Array(2))),
            cap(() => crypto.getRandomValues(new Uint8Array(65537))),
            cap(() => crypto.getRandomValues({})),
            crypto.getRandomValues(new Uint8Array(65536)).length,
        ])
        "#,
    );
    assert_eq!(
        err_out,
        r#"["true:TypeMismatchError:17","true:TypeMismatchError:17","true:QuotaExceededError:22","true:TypeMismatchError:17",65536]"#
    );
}

#[test]
fn differential_parity_against_node_v26() {
    let Some(node_bin) = resolve_node_v26_bin() else {
        eprintln!("Skipping Node v26 differential test: NODE_BIN not found");
        return;
    };

    let body = r#"
        const enc = new TextEncoder();
        const hex = (buf) => Array.from(new Uint8Array(buf)).map(b => b.toString(16).padStart(2, "0")).join("");
        const fromHex = (h) => {
            const out = new Uint8Array(h.length / 2);
            for (let i = 0; i < out.length; i++) out[i] = parseInt(h.slice(2 * i, 2 * i + 2), 16);
            return out;
        };

        // URL & URLSearchParams parity
        const u = new URL("https://Alice:P@ss@ExAmPlE.cOm:443/x/../y/z?b=2&a=1+2#frag");
        u.searchParams.sort();
        u.searchParams.append("c", "hi!~()*");

        // atob/btoa + structuredClone parity
        const b64 = btoa("Convex + Kodra \x00\xff");
        const b64Rt = atob("  " + b64 + "\r\n");
        const ab = new ArrayBuffer(8);
        new Uint8Array(ab).set([1, 2, 3, 4, 5, 6, 7, 8]);
        const cloned = structuredClone({ view: new Uint16Array(ab, 2, 2), err: new RangeError("r", { cause: 7 }) }, { transfer: [ab] });

        // Web Crypto parity across SHA-1/256/384/512, HMAC, AES-GCM/CBC/CTR, PBKDF2, HKDF, Ed25519
        const msg = enc.encode("The quick brown fox jumps over the lazy dog — AMAGE Kodra!");
        const digests = [
            hex(await crypto.subtle.digest("SHA-1", msg)),
            hex(await crypto.subtle.digest("SHA-256", msg)),
            hex(await crypto.subtle.digest("SHA-384", msg)),
            hex(await crypto.subtle.digest("SHA-512", msg)),
        ];

        const hKey = await crypto.subtle.importKey("raw", enc.encode("super-secret-key"), { name: "HMAC", hash: "SHA-512" }, true, ["sign", "verify"]);
        const hSig = hex(await crypto.subtle.sign("HMAC", hKey, msg));

        const aes192Key = await crypto.subtle.importKey(
            "raw", fromHex("00112233445566778899aabbccddeeff0102030405060708"), "AES-GCM", true, ["encrypt", "decrypt"]
        );
        const gcmOut = hex(await crypto.subtle.encrypt(
            { name: "AES-GCM", iv: fromHex("0102030405060708090a0b0c"), additionalData: enc.encode("header-aad"), tagLength: 96 },
            aes192Key,
            msg
        ));

        const cbc256Key = await crypto.subtle.importKey(
            "raw", fromHex("603deb1015ca71be2b73aef0857d77811f352c073b6108d72d9810a30914dff4"), "AES-CBC", true, ["encrypt", "decrypt"]
        );
        const cbcOut = hex(await crypto.subtle.encrypt(
            { name: "AES-CBC", iv: fromHex("000102030405060708090a0b0c0d0e0f") },
            cbc256Key,
            msg
        ));

        const ctr256Key = await crypto.subtle.importKey(
            "raw", fromHex("603deb1015ca71be2b73aef0857d77811f352c073b6108d72d9810a30914dff4"), "AES-CTR", true, ["encrypt", "decrypt"]
        );
        const ctrOut = hex(await crypto.subtle.encrypt(
            { name: "AES-CTR", counter: fromHex("f0f1f2f3f4f5f6f7f8f9fafbfcfdfeff"), length: 32 },
            ctr256Key,
            msg
        ));

        const pbkKey = await crypto.subtle.importKey("raw", enc.encode("hunter2"), "PBKDF2", false, ["deriveKey"]);
        const derivedAes = await crypto.subtle.deriveKey(
            { name: "PBKDF2", salt: enc.encode("convex-salt"), iterations: 1000, hash: "SHA-256" },
            pbkKey,
            { name: "AES-GCM", length: 256 },
            true,
            ["encrypt"]
        );
        const derivedAesRaw = hex(await crypto.subtle.exportKey("raw", derivedAes));

        const hkdfKey = await crypto.subtle.importKey("raw", enc.encode("input-key-material"), "HKDF", false, ["deriveKey"]);
        const derivedHmac = await crypto.subtle.deriveKey(
            { name: "HKDF", salt: new Uint8Array(0), info: enc.encode("ctx"), hash: "SHA-384" },
            hkdfKey,
            { name: "HMAC", hash: "SHA-256", length: 256 },
            true,
            ["sign"]
        );
        const derivedHmacJwk = await crypto.subtle.exportKey("jwk", derivedHmac);

        const edPkcs8 = fromHex("302e020100300506032b6570042204204ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb");
        const edPriv = await crypto.subtle.importKey("pkcs8", edPkcs8, "Ed25519", true, ["sign"]);
        const edSig = hex(await crypto.subtle.sign("Ed25519", edPriv, msg));
        const edJwk = await crypto.subtle.exportKey("jwk", edPriv);
        const edPub = await crypto.subtle.importKey(
            "jwk", { kty: "OKP", crv: "Ed25519", x: edJwk.x }, "Ed25519", true, ["verify"]
        );
        const edSpki = hex(await crypto.subtle.exportKey("spki", edPub));
        const edOk = await crypto.subtle.verify("Ed25519", edPub, fromHex(edSig), msg);

        return JSON.stringify({
            href: u.href,
            origin: u.origin,
            b64,
            b64Match: b64Rt === "Convex + Kodra \x00\xff",
            detached: ab.detached,
            clonedView: Array.from(cloned.view),
            clonedErr: [cloned.err.name, cloned.err.message, cloned.err.cause],
            digests,
            hSig,
            gcmOut,
            cbcOut,
            ctrOut,
            derivedAesRaw,
            derivedHmacK: derivedHmacJwk.k,
            derivedHmacAlg: derivedHmacJwk.alg,
            edSig,
            edSpki,
            edOk,
        });
    "#;

    let kodra_out = eval_async(body);

    let node_script = format!("(async () => {{ const r = await (async () => {{ {body} }})(); process.stdout.write(r); }})().catch(e => {{ console.error(e); process.exit(1); }});");
    let output = Command::new(&node_bin)
        .arg("-e")
        .arg(&node_script)
        .output()
        .expect("failed to spawn node v26");
    assert!(
        output.status.success(),
        "Node v26 failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let node_out = String::from_utf8(output.stdout).expect("node stdout utf8");

    assert_eq!(
        kodra_out, node_out,
        "Kodra output diverged from Node v26.15.0!"
    );
}

#[test]
fn gc_stress_preserves_web_apis_prototypes_and_reclaims_garbage() {
    let mut vm = Vm::new();
    // Lower automatic GC threshold so mid-loop bytecode GC fires repeatedly too!
    vm.gc_threshold = 2048;

    // First phase: materialize every Web API prototype + crypto.subtle + CryptoKey
    vm.eval(
        r#"
        globalThis.__savedUrl = new URL("https://keep.amage.dev/path?k=1#frag");
        globalThis.__savedSp = globalThis.__savedUrl.searchParams;
        globalThis.__savedDe = new DOMException("alive", "AbortError");
        globalThis.__keyReady = false;
        globalThis.__savedKey = null;
        globalThis.__savedEdPair = null;
        (async () => {
            globalThis.__savedKey = await crypto.subtle.generateKey(
                { name: "AES-GCM", length: 256 }, true, ["encrypt", "decrypt"]
            );
            globalThis.__savedEdPair = await crypto.subtle.generateKey(
                "Ed25519", true, ["sign", "verify"]
            );
            globalThis.__keyReady = true;
        })();
        "#,
    )
    .expect("phase 1 failed");
    vm.drain_microtasks();

    // Second phase: allocate thousands of temporary URLs / URLSearchParams / DOMExceptions / clones
    // across BOTH automatic mid-loop GCs AND explicit cross-eval `vm.collect_garbage()` cycles!
    let mut explicit_freed: usize = 0;
    for round in 0..10 {
        vm.eval(&format!(
            r#"
            for (let i = 0; i < 400; i++) {{
                const u = new URL("https://temp" + ({round} * 400 + i) + ".example.com/a/b?x=" + i);
                u.searchParams.set("y", String(i * 2));
                const de = new DOMException("tmp " + i, "SyntaxError");
                const cl = structuredClone({{ href: u.href, code: de.code }});
                if (cl.code !== 12) throw new Error("unexpected code");
            }}
            "#
        ))
        .expect("phase 2 GC stress round failed");
        let stats: GcStats = vm.collect_garbage();
        explicit_freed += stats.freed_objects;
    }
    let total_freed = vm.heap.total_freed_objects;
    assert!(
        total_freed > 20_000 && explicit_freed > 0,
        "GC should reclaim temporary URL/URLSearchParams/DOMException objects (total_freed={total_freed}, explicit_freed={explicit_freed})"
    );
    assert!(
        vm.heap.objects.len() < 30_000,
        "arena objects should stay bounded under GC stress, got {}",
        vm.heap.objects.len()
    );

    // Third phase: verify ALL prototypes, subtle, saved objects, and CryptoKeys still work cleanly!
    vm.eval(
        r#"
        globalThis.__verifyOut = undefined;
        (async () => {
            __savedSp.set("k", "99");
            const clonedKey = structuredClone(__savedKey);
            const iv = new Uint8Array(12);
            crypto.getRandomValues(iv);
            const pt = new TextEncoder().encode("survived 10+ GCs!");
            const ct = await crypto.subtle.encrypt({ name: "AES-GCM", iv }, __savedKey, pt);
            const dec = new TextDecoder().decode(await crypto.subtle.decrypt({ name: "AES-GCM", iv }, clonedKey, ct));
            const edSig = await crypto.subtle.sign("Ed25519", __savedEdPair.privateKey, pt);
            const edOk = await crypto.subtle.verify("Ed25519", __savedEdPair.publicKey, edSig, pt);
            const fresh = new URL("https://after-gc.test/ok");
            globalThis.__verifyOut = JSON.stringify([
                __keyReady,
                __savedUrl instanceof URL,
                __savedSp instanceof URLSearchParams,
                __savedDe instanceof DOMException,
                __savedKey instanceof CryptoKey,
                clonedKey instanceof CryptoKey,
                __savedUrl.href,
                __savedDe.code,
                fresh.href,
                dec,
                edOk,
            ]);
        })();
        "#,
    )
    .expect("phase 3 failed");
    vm.drain_microtasks();
    let v = vm.eval("globalThis.__verifyOut").expect("read verifyOut");
    assert_eq!(
        vm.val_to_rust_string(v),
        r#"[true,true,true,true,true,true,"https://keep.amage.dev/path?k=99#frag",20,"https://after-gc.test/ok","survived 10+ GCs!",true]"#
    );
}

#[test]
fn subtle_crypto_edge_cases_generate_key_and_error_rejections() {
    let out = eval_async(
        r#"
        const enc = new TextEncoder();
        async function errName(p) {
            try { await p; return "NO_ERR"; }
            catch (e) { return e.name; }
        }

        // 1. Illegal direct CryptoKey construction
        let ckCtorErr = "";
        try { new CryptoKey(); } catch (e) { ckCtorErr = e.name; }

        // 2. generateKey for HMAC, AES-CBC (192), AES-CTR (128), AES-GCM (256), Ed25519
        const hKey = await crypto.subtle.generateKey({ name: "HMAC", hash: "SHA-256" }, true, ["sign", "verify"]);
        const hMeta = [hKey instanceof CryptoKey, hKey.type, hKey.extractable, hKey.algorithm.name, hKey.algorithm.hash.name, hKey.algorithm.length, hKey.usages.join(",")];

        const cbcKey = await crypto.subtle.generateKey({ name: "AES-CBC", length: 192 }, false, ["encrypt"]);
        const cbcMeta = [cbcKey.algorithm.name, cbcKey.algorithm.length, cbcKey.extractable, cbcKey.usages.join(",")];
        const cbcUsageErr = await errName(crypto.subtle.decrypt({ name: "AES-CBC", iv: new Uint8Array(16) }, cbcKey, new Uint8Array(16)));

        // 3. AES-CTR counter wrap overflow check (length=2 -> max 4 blocks = 64 bytes; 65 bytes must reject!)
        const ctrKey = await crypto.subtle.generateKey({ name: "AES-CTR", length: 128 }, true, ["encrypt", "decrypt"]);
        const ctrOk = await crypto.subtle.encrypt({ name: "AES-CTR", counter: new Uint8Array(16), length: 2 }, ctrKey, new Uint8Array(64));
        const ctrOverflowErr = await errName(crypto.subtle.encrypt({ name: "AES-CTR", counter: new Uint8Array(16), length: 2 }, ctrKey, new Uint8Array(65)));

        // 4. PBKDF2 & HKDF validation rejections
        const pbkExtErr = await errName(crypto.subtle.importKey("raw", enc.encode("p"), "PBKDF2", true, ["deriveBits"]));
        const pbkBase = await crypto.subtle.importKey("raw", enc.encode("p"), "PBKDF2", false, ["deriveBits"]);
        const pbkZeroIterErr = await errName(crypto.subtle.deriveBits({ name: "PBKDF2", salt: new Uint8Array(8), iterations: 0, hash: "SHA-256" }, pbkBase, 256));
        const pbkBadLenErr = await errName(crypto.subtle.deriveBits({ name: "PBKDF2", salt: new Uint8Array(8), iterations: 10, hash: "SHA-256" }, pbkBase, 13));

        const hkdfBase = await crypto.subtle.importKey("raw", enc.encode("ikm"), "HKDF", false, ["deriveBits"]);
        const hkdfZero = await crypto.subtle.deriveBits({ name: "HKDF", salt: new Uint8Array(0), info: new Uint8Array(0), hash: "SHA-256" }, hkdfBase, 0);
        const hkdfTooBigErr = await errName(crypto.subtle.deriveBits({ name: "HKDF", salt: new Uint8Array(0), info: new Uint8Array(0), hash: "SHA-1" }, hkdfBase, 256 * 20 * 8));

        // 5. Ed25519 generateKey + export/import across raw, spki, pkcs8, jwk + roundtrip sign/verify
        const pair = await crypto.subtle.generateKey("Ed25519", true, ["sign", "verify"]);
        const rawPub = await crypto.subtle.exportKey("raw", pair.publicKey);
        const spkiPub = await crypto.subtle.exportKey("spki", pair.publicKey);
        const pkcs8Priv = await crypto.subtle.exportKey("pkcs8", pair.privateKey);
        const rePriv = await crypto.subtle.importKey("pkcs8", pkcs8Priv, "Ed25519", false, ["sign"]);
        const rePub = await crypto.subtle.importKey("spki", spkiPub, "Ed25519", true, ["verify"]);
        const sig = await crypto.subtle.sign("Ed25519", rePriv, enc.encode("hello ed25519"));
        const verOk = await crypto.subtle.verify("Ed25519", rePub, sig, enc.encode("hello ed25519"));
        const verBad = await crypto.subtle.verify("Ed25519", rePub, sig, enc.encode("tampered"));

        // 6. Reject unsupported hash & bad AES key length
        const badDigestErr = await errName(crypto.subtle.digest("MD5", new Uint8Array(4)));
        const badAesLenErr = await errName(crypto.subtle.generateKey({ name: "AES-GCM", length: 512 }, true, ["encrypt"]));

        return JSON.stringify({
            ckCtorErr,
            hMeta,
            cbcMeta,
            cbcUsageErr,
            ctrOkLen: ctrOk.byteLength,
            ctrOverflowErr,
            pbkExtErr,
            pbkZeroIterErr,
            pbkBadLenErr,
            hkdfZeroLen: hkdfZero.byteLength,
            hkdfTooBigErr,
            edLens: [rawPub.byteLength, spkiPub.byteLength, pkcs8Priv.byteLength, sig.byteLength],
            edVer: [verOk, verBad],
            badDigestErr,
            badAesLenErr,
        });
        "#,
    );
    assert_eq!(
        out,
        r#"{"ckCtorErr":"TypeError","hMeta":[true,"secret",true,"HMAC","SHA-256",512,"sign,verify"],"cbcMeta":["AES-CBC",192,false,"encrypt"],"cbcUsageErr":"InvalidAccessError","ctrOkLen":64,"ctrOverflowErr":"OperationError","pbkExtErr":"SyntaxError","pbkZeroIterErr":"OperationError","pbkBadLenErr":"OperationError","hkdfZeroLen":0,"hkdfTooBigErr":"OperationError","edLens":[32,44,48,64],"edVer":[true,false],"badDigestErr":"NotSupportedError","badAesLenErr":"OperationError"}"#
    );
}

#[test]
fn subtle_crypto_aes_gcm_non96_iv_and_all_tag_lengths_node_v26_parity() {
    let body = r#"
        const enc = new TextEncoder();
        const hex = (buf) => Array.from(new Uint8Array(buf)).map(b => b.toString(16).padStart(2, "0")).join("");
        const fromHex = (h) => {
            const out = new Uint8Array(h.length / 2);
            for (let i = 0; i < out.length; i++) out[i] = parseInt(h.slice(2 * i, 2 * i + 2), 16);
            return out;
        };
        async function errName(p) {
            try { await p; return "NO_ERR"; }
            catch (e) { return e.name; }
        }

        const keys = [
            await crypto.subtle.importKey("raw", fromHex("000102030405060708090a0b0c0d0e0f"), "AES-GCM", false, ["encrypt", "decrypt"]),
            await crypto.subtle.importKey("raw", fromHex("000102030405060708090a0b0c0d0e0f1011121314151617"), "AES-GCM", false, ["encrypt", "decrypt"]),
            await crypto.subtle.importKey("raw", fromHex("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f"), "AES-GCM", false, ["encrypt", "decrypt"]),
        ];

        // Non-96-bit IVs (1B, 7B, 8B, 13B, 16B, 32B, 64B) + standard 12B IV
        const ivLens = [1, 7, 8, 12, 13, 16, 32, 64];
        const tagLens = [32, 64, 96, 104, 112, 120, 128];
        const pt = enc.encode("AES-GCM arbitrary IV & tagLength matrix — constant-time RustCrypto!");
        const aad = enc.encode("authenticated-header-v05");

        const ivResults = [];
        for (let ki = 0; ki < keys.length; ki++) {
            for (const ivLen of ivLens) {
                const iv = new Uint8Array(ivLen);
                for (let i = 0; i < ivLen; i++) iv[i] = (ki * 37 + ivLen * 13 + i * 7) & 0xff;
                const ct = await crypto.subtle.encrypt({ name: "AES-GCM", iv, additionalData: aad }, keys[ki], pt);
                const dec = await crypto.subtle.decrypt({ name: "AES-GCM", iv, additionalData: aad }, keys[ki], ct);
                const badCt = new Uint8Array(ct.slice(0));
                badCt[0] ^= 0x01;
                const badErr = await errName(crypto.subtle.decrypt({ name: "AES-GCM", iv, additionalData: aad }, keys[ki], badCt));
                ivResults.push([ki, ivLen, hex(ct), hex(dec) === hex(pt), badErr]);
            }
        }

        // All 7 Web Crypto tagLength values across both 12-byte IV and 16-byte non-96-bit IV,
        // plus empty plaintext (0 bytes)
        const tagResults = [];
        const iv12 = fromHex("0102030405060708090a0b0c");
        const iv16 = fromHex("0102030405060708090a0b0c0d0e0f10");
        for (const tagLength of tagLens) {
            for (const [ivTag, iv] of [["12B", iv12], ["16B", iv16]]) {
                const ct = await crypto.subtle.encrypt({ name: "AES-GCM", iv, additionalData: aad, tagLength }, keys[2], pt);
                const dec = await crypto.subtle.decrypt({ name: "AES-GCM", iv, additionalData: aad, tagLength }, keys[2], ct);
                const ctEmpty = await crypto.subtle.encrypt({ name: "AES-GCM", iv, tagLength }, keys[0], new Uint8Array(0));
                const decEmpty = await crypto.subtle.decrypt({ name: "AES-GCM", iv, tagLength }, keys[0], ctEmpty);
                const badTag = new Uint8Array(ct.slice(0));
                badTag[badTag.length - 1] ^= 0x80;
                const tamperErr = await errName(crypto.subtle.decrypt({ name: "AES-GCM", iv, additionalData: aad, tagLength }, keys[2], badTag));
                tagResults.push([tagLength, ivTag, hex(ct), hex(dec) === hex(pt), hex(ctEmpty), decEmpty.byteLength, tamperErr]);
            }
        }

        // Reject empty IV and invalid tagLengths
        const emptyIvErr = await errName(crypto.subtle.encrypt({ name: "AES-GCM", iv: new Uint8Array(0) }, keys[0], pt));
        const badTagLenErr = await errName(crypto.subtle.encrypt({ name: "AES-GCM", iv: iv12, tagLength: 40 }, keys[0], pt));

        return JSON.stringify({ ivResults, tagResults, emptyIvErr, badTagLenErr });
    "#;

    let kodra_out = eval_async(body);
    assert!(kodra_out.contains(r#""emptyIvErr":"OperationError""#));
    assert!(kodra_out.contains(r#""badTagLenErr":"OperationError""#));

    if let Some(node_bin) = resolve_node_v26_bin() {
        let node_script = format!("(async () => {{ const r = await (async () => {{ {body} }})(); process.stdout.write(r); }})().catch(e => {{ console.error(e); process.exit(1); }});");
        let output = Command::new(&node_bin)
            .arg("-e")
            .arg(&node_script)
            .output()
            .expect("failed to spawn node v26");
        assert!(
            output.status.success(),
            "Node v26 failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let node_out = String::from_utf8(output.stdout).expect("node stdout utf8");
        assert_eq!(
            kodra_out, node_out,
            "AES-GCM non-96-bit IV / tagLength matrix diverged from Node v26.15.0!"
        );
    }
}

#[test]
fn subtle_crypto_cbc_padding_ctr_wrap_and_ed25519_rfc8032_node_v26_parity() {
    let body = r#"
        const enc = new TextEncoder();
        const hex = (buf) => Array.from(new Uint8Array(buf)).map(b => b.toString(16).padStart(2, "0")).join("");
        const fromHex = (h) => {
            const out = new Uint8Array(h.length / 2);
            for (let i = 0; i < out.length; i++) out[i] = parseInt(h.slice(2 * i, 2 * i + 2), 16);
            return out;
        };
        async function errName(p) {
            try { await p; return "NO_ERR"; }
            catch (e) { return e.name; }
        }

        // 1. AES-CBC (128/192/256): exact padding across lengths 0, 1, 15, 16, 31, 32 + strict invalid-padding rejections
        const cbcIv = fromHex("000102030405060708090a0b0c0d0e0f");
        const cbcKey128 = await crypto.subtle.importKey("raw", fromHex("2b7e151628aed2a6abf7158809cf4f3c"), "AES-CBC", false, ["encrypt", "decrypt"]);
        const cbcKey192 = await crypto.subtle.importKey("raw", fromHex("8e73b0f7da0e6452c810f32b809079e562f8ead2522c6b7b"), "AES-CBC", false, ["encrypt", "decrypt"]);
        const cbcKey256 = await crypto.subtle.importKey("raw", fromHex("603deb1015ca71be2b73aef0857d77811f352c073b6108d72d9810a30914dff4"), "AES-CBC", false, ["encrypt", "decrypt"]);

        const cbcLens = [0, 1, 15, 16, 31, 32];
        const cbcChecks = [];
        for (const [label, key] of [["128", cbcKey128], ["192", cbcKey192], ["256", cbcKey256]]) {
            for (const len of cbcLens) {
                const pt = new Uint8Array(len);
                for (let i = 0; i < len; i++) pt[i] = (i * 19 + 3) & 0xff;
                const ct = await crypto.subtle.encrypt({ name: "AES-CBC", iv: cbcIv }, key, pt);
                const dec = await crypto.subtle.decrypt({ name: "AES-CBC", iv: cbcIv }, key, ct);
                cbcChecks.push([label, len, hex(ct), hex(dec) === hex(pt)]);
            }
        }
        // Corrupt CBC padding in multiple distinct failure modes (pad=0, pad=17, middle pad byte corrupted)
        // Use a 2-block ciphertext of 16-byte plaintext (second block decrypts to 16×0x10) so flipping C0[i] flips P1[i]!
        const cbc2Blk = new Uint8Array(await crypto.subtle.encrypt({ name: "AES-CBC", iv: cbcIv }, cbcKey256, new Uint8Array(16).fill(0x55)));
        const padZero = cbc2Blk.slice(0);
        padZero[15] ^= 0x10; // P1[15] becomes 0x00 (invalid pad=0)
        const padGt16 = cbc2Blk.slice(0);
        padGt16[15] ^= 0x01; // P1[15] becomes 0x11 = 17 (invalid pad>16)
        const padFirstBad = cbc2Blk.slice(0);
        padFirstBad[0] ^= 0x01; // P1[0] becomes 0x11 while P1[1..15] == 0x10
        const padMidBad = cbc2Blk.slice(0);
        padMidBad[8] ^= 0x04; // P1[8] becomes 0x14 while rest == 0x10
        const cbcPadErrors = [
            await errName(crypto.subtle.decrypt({ name: "AES-CBC", iv: cbcIv }, cbcKey256, padZero)),
            await errName(crypto.subtle.decrypt({ name: "AES-CBC", iv: cbcIv }, cbcKey256, padGt16)),
            await errName(crypto.subtle.decrypt({ name: "AES-CBC", iv: cbcIv }, cbcKey256, padFirstBad)),
            await errName(crypto.subtle.decrypt({ name: "AES-CBC", iv: cbcIv }, cbcKey256, padMidBad)),
            await errName(crypto.subtle.decrypt({ name: "AES-CBC", iv: cbcIv }, cbcKey256, new Uint8Array(15))),
        ];

        // 2. AES-CTR counter wraparound across 32/64/128-bit fast paths AND non-standard widths (7, 17, 96 bits, > 8 blocks)
        const ctrKey = await crypto.subtle.importKey(
            "raw", fromHex("603deb1015ca71be2b73aef0857d77811f352c073b6108d72d9810a30914dff4"), "AES-CTR", false, ["encrypt", "decrypt"]
        );
        const ctrWrapBase = fromHex("0102030405060708ffffffffffffffff");
        const ctrAllOnes = new Uint8Array(16).fill(0xff);
        const ctrMsg = new Uint8Array(165); // 11 blocks (> 8-block batch)
        for (let i = 0; i < ctrMsg.length; i++) ctrMsg[i] = (i * 29 + 5) & 0xff;
        const ctrResults = [];
        for (const [length, counter] of [[7, ctrAllOnes], [17, ctrAllOnes], [32, ctrWrapBase], [64, ctrWrapBase], [96, ctrAllOnes], [128, ctrAllOnes]]) {
            const ct = await crypto.subtle.encrypt({ name: "AES-CTR", counter, length }, ctrKey, ctrMsg);
            const dec = await crypto.subtle.decrypt({ name: "AES-CTR", counter, length }, ctrKey, ct);
            ctrResults.push([length, hex(ct), hex(dec) === hex(ctrMsg)]);
        }

        // 3. RFC 8032 §7.1 Ed25519 Test Vectors 1, 2, 3, and SHA(abc) + invalid/malleable signature checks
        const pkcs8Prefix = fromHex("302e020100300506032b657004220420");
        const edVectors = [
            {
                name: "v1_empty",
                sk: "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
                pk: "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
                msg: "",
                sig: "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
            },
            {
                name: "v2_1byte",
                sk: "4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
                pk: "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
                msg: "72",
                sig: "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00",
            },
            {
                name: "v3_2bytes",
                sk: "c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7",
                pk: "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025",
                msg: "af82",
                sig: "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a",
            },
            {
                name: "v_sha_abc",
                sk: "833fe62409237b9d62ec77587520911e9a759cec1d19755b7da901b96dca3d42",
                pk: "ec172b93ad5e563bf4932c70e1245034c35467ef2efd4d64ebf819683467e2bf",
                msg: "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f",
                sig: "dc2a4459e7369633a52b1bf277839a00201009a3efbf3ecb69bea2186c26b58909351fc9ac90b3ecfdfbc7c66431e0303dca179c138ac17ad9bef1177331a704",
            },
        ];

        const edResults = [];
        for (const v of edVectors) {
            const pkcs8 = new Uint8Array(48);
            pkcs8.set(pkcs8Prefix, 0);
            pkcs8.set(fromHex(v.sk), 16);
            const privKey = await crypto.subtle.importKey("pkcs8", pkcs8, "Ed25519", true, ["sign"]);
            const pubKey = await crypto.subtle.importKey("raw", fromHex(v.pk), "Ed25519", true, ["verify"]);
            const msgBytes = fromHex(v.msg);
            const sig = new Uint8Array(await crypto.subtle.sign("Ed25519", privKey, msgBytes));
            const verOk = await crypto.subtle.verify("Ed25519", pubKey, sig, msgBytes);
            const badR = sig.slice(0);
            badR[0] ^= 0x01;
            const verBadR = await crypto.subtle.verify("Ed25519", pubKey, badR, msgBytes);
            // Non-canonical S >= L (set top nibble of S[31] so S >= 2^255 > L)
            const nonCanonS = sig.slice(0);
            nonCanonS[63] |= 0xf0;
            const verNonCanonS = await crypto.subtle.verify("Ed25519", pubKey, nonCanonS, msgBytes);
            const verShortSig = await crypto.subtle.verify("Ed25519", pubKey, sig.slice(0, 63), msgBytes);
            edResults.push([v.name, hex(sig) === v.sig, verOk, verBadR, verNonCanonS, verShortSig]);
        }

        return JSON.stringify({ cbcChecks, cbcPadErrors, ctrResults, edResults });
    "#;

    let kodra_out = eval_async(body);
    assert!(
        kodra_out.contains(r#""cbcPadErrors":["OperationError","OperationError","OperationError","OperationError","OperationError"]"#),
        "All invalid CBC padding variants must reject with OperationError: {kodra_out}"
    );
    assert!(
        kodra_out.contains(r#"["v1_empty",true,true,false,false,false]"#)
            && kodra_out.contains(r#"["v2_1byte",true,true,false,false,false]"#)
            && kodra_out.contains(r#"["v3_2bytes",true,true,false,false,false]"#)
            && kodra_out.contains(r#"["v_sha_abc",true,true,false,false,false]"#),
        "All RFC 8032 Ed25519 vectors must pass exactly: {kodra_out}"
    );

    if let Some(node_bin) = resolve_node_v26_bin() {
        let node_script = format!("(async () => {{ const r = await (async () => {{ {body} }})(); process.stdout.write(r); }})().catch(e => {{ console.error(e); process.exit(1); }});");
        let output = Command::new(&node_bin)
            .arg("-e")
            .arg(&node_script)
            .output()
            .expect("failed to spawn node v26");
        assert!(
            output.status.success(),
            "Node v26 failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let node_out = String::from_utf8(output.stdout).expect("node stdout utf8");
        assert_eq!(
            kodra_out, node_out,
            "AES-CBC/CTR/Ed25519 parity matrix diverged from Node v26.15.0!"
        );
    }
}

#[test]
fn subtle_crypto_zeroize_and_non_extractable_key_lifecycle() {
    use zeroize::{Zeroize, Zeroizing};

    // 1. Direct memory-scrub verification for `Zeroize` / `Zeroizing` key buffers
    let mut secret_vec = vec![0x5Au8; 64];
    let ptr = secret_vec.as_ptr();
    assert!(secret_vec.capacity() >= 64);
    secret_vec.zeroize();
    assert!(secret_vec.is_empty());
    // SAFETY: `secret_vec` still owns its heap allocation of at least 64 bytes; `Vec::zeroize`
    // zeroes the full capacity before setting `len = 0`.
    let scrubbed = unsafe { std::slice::from_raw_parts(ptr, 64) };
    assert!(
        scrubbed.iter().all(|&b| b == 0),
        "zeroize must scrub all 64 bytes of secret key buffer"
    );

    let mut stack_key = Zeroizing::new([0xA5u8; 32]);
    assert!(stack_key.iter().all(|&b| b == 0xA5));
    stack_key.zeroize();
    assert!(stack_key.iter().all(|&b| b == 0));

    // 2. End-to-end VM lifecycle with non-extractable keys across all algorithms,
    //    structuredClone, operations, and clean VM drop (triggering `CryptoKeyData::drop` ZeroizeOnDrop).
    let out = eval_async(
        r#"
        const enc = new TextEncoder();
        async function errName(p) {
            try { await p; return "NO_ERR"; }
            catch (e) { return e.name; }
        }

        const aesGcm = await crypto.subtle.generateKey({ name: "AES-GCM", length: 256 }, false, ["encrypt", "decrypt"]);
        const aesCbc = await crypto.subtle.generateKey({ name: "AES-CBC", length: 192 }, false, ["encrypt", "decrypt"]);
        const aesCtr = await crypto.subtle.generateKey({ name: "AES-CTR", length: 128 }, false, ["encrypt", "decrypt"]);
        const hmacK = await crypto.subtle.generateKey({ name: "HMAC", hash: "SHA-256" }, false, ["sign", "verify"]);
        const edPair = await crypto.subtle.generateKey("Ed25519", false, ["sign", "verify"]);
        const pbkK = await crypto.subtle.importKey("raw", enc.encode("secret-pass"), "PBKDF2", false, ["deriveKey"]);
        const derived = await crypto.subtle.deriveKey(
            { name: "PBKDF2", salt: new Uint8Array(16), iterations: 100, hash: "SHA-256" },
            pbkK,
            { name: "AES-GCM", length: 256 },
            false,
            ["encrypt", "decrypt"]
        );

        // Cloned non-extractable keys must remain non-extractable and functional
        const clonedAes = structuredClone(aesGcm);
        const clonedEdPriv = structuredClone(edPair.privateKey);
        const iv = new Uint8Array(12);
        const pt = enc.encode("zeroize-lifecycle-test");
        const ct = await crypto.subtle.encrypt({ name: "AES-GCM", iv }, clonedAes, pt);
        const dec = new TextDecoder().decode(await crypto.subtle.decrypt({ name: "AES-GCM", iv }, aesGcm, ct));
        const sig = await crypto.subtle.sign("Ed25519", clonedEdPriv, pt);
        const ver = await crypto.subtle.verify("Ed25519", edPair.publicKey, sig, pt);

        return JSON.stringify({
            nonExtErrors: [
                await errName(crypto.subtle.exportKey("raw", aesGcm)),
                await errName(crypto.subtle.exportKey("jwk", aesCbc)),
                await errName(crypto.subtle.exportKey("raw", aesCtr)),
                await errName(crypto.subtle.exportKey("raw", hmacK)),
                await errName(crypto.subtle.exportKey("pkcs8", edPair.privateKey)),
                await errName(crypto.subtle.exportKey("jwk", edPair.privateKey)),
                await errName(crypto.subtle.exportKey("raw", derived)),
                await errName(crypto.subtle.exportKey("raw", clonedAes)),
                await errName(crypto.subtle.exportKey("pkcs8", clonedEdPriv)),
            ],
            pubExtractable: edPair.publicKey.extractable,
            decMatch: dec === "zeroize-lifecycle-test",
            ver,
        });
        "#,
    );
    assert_eq!(
        out,
        r#"{"nonExtErrors":["InvalidAccessError","InvalidAccessError","InvalidAccessError","InvalidAccessError","InvalidAccessError","InvalidAccessError","InvalidAccessError","InvalidAccessError","InvalidAccessError"],"pubExtractable":true,"decMatch":true,"ver":true}"#
    );
}

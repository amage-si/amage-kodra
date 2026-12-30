//! Permanent regression suite for the December 2026 AMAGE Kodra Hardening Waves
//! (Waves 1–3, Compiler Audit, 32-Core Grammar Fuzzer, and Agents 1/2/4/7 Security/Leak/JIT).

use kodra_vm::{SandboxConfig, Vm};

fn eval_ok(src: &str) -> String {
    let mut vm = Vm::new();
    let val = vm.eval(src).unwrap_or_else(|e| panic!("eval failed: {e}"));
    vm.val_to_rust_string(val)
}

fn eval_async_ok(src: &str) -> String {
    let wrapped = format!(
        r#"
        globalThis.__res = undefined;
        globalThis.__err = undefined;
        (async () => {{
            try {{
                globalThis.__res = await (async () => {{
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
        .unwrap_or_else(|e| panic!("wrapper eval failed: {e}"));
    vm.drain_microtasks();
    let err = vm.eval("globalThis.__err").unwrap();
    if !err.is_undefined() {
        panic!("async JS threw: {}", vm.val_to_rust_string(err));
    }
    let res = vm.eval("globalThis.__res").unwrap();
    assert!(!res.is_undefined(), "async JS did not settle");
    vm.val_to_rust_string(res)
}

#[test]
fn wave3b_unicode_normalize_and_canonical_lone_surrogates() {
    let out = eval_ok(
        r#"
        const assert = (c, m) => { if (!c) throw new Error("FAIL: " + m); };
        // Surrogate fusion (compile-time, runtime, template literal, slice, fromCharCode)
        assert("\uD83D" + "\uDE00" === "😀", "compile-time fusion");
        const hi = "\uD83D", lo = "\uDE00";
        assert(hi + lo === "😀", "runtime fusion");
        assert(`${hi}${lo}` === "😀", "template fusion");
        assert("😀".slice(0, 1) === "\uD83D" && "😀".slice(1, 2) === "\uDE00", "slice");
        assert("😀".slice(0, 1) + "😀".slice(1, 2) === "😀", "slice+fusion");
        assert(String.fromCharCode(0xD83D, 0xDE00) === "😀", "fromCharCode");
        assert(String.fromCharCode(0xD800).isWellFormed() === false, "isWellFormed lone");
        assert(String.fromCharCode(0xD800).toWellFormed() === "\uFFFD", "toWellFormed lone");
        assert("😀".isWellFormed() === true, "isWellFormed pair");
        // Iteration, spread, Object.values/entries/assign, padStart/padEnd
        assert(Array.from("a\uD800b😀").length === 4, "Array.from lone");
        assert([..."a\uD800b😀"][1] === "\uD800", "spread lone");
        assert(Object.values("😀").length === 2 && Object.values("😀")[0] === "\uD83D", "Object.values");
        assert(Object.entries("a\uD800")[1][1] === "\uD800", "Object.entries");
        assert("😀".padStart(3, "x") === "x😀" && "😀".padEnd(3, "y") === "😀y", "padStart/End");
        // JSON lone surrogate & literal U+FDD0 sentinel transparency
        assert(JSON.stringify("\uD834") === "\"\\ud834\"", "JSON.stringify lone");
        assert(JSON.parse("\"\\ud834\"") === "\uD834", "JSON.parse lone");
        assert("a\uFDD0b".length === 3 && "a\uFDD0b".charCodeAt(1) === 0xFDD0, "U+FDD0 len");
        assert(JSON.parse(JSON.stringify("a\uFDD0b")) === "a\uFDD0b", "JSON U+FDD0 roundtrip");
        // UTF-16 code unit ordering
        assert("\u{10000}" < "\uFFFF" && "\uD800" < "\uDC00", "UTF-16 cmp");
        // TextEncoder & encodeURI
        assert([...new TextEncoder().encode("a\uD800b")].join(",") === "97,239,191,189,98", "TextEncoder");
        let uriErr = false;
        try { encodeURI("\uD800"); } catch (e) { uriErr = e instanceof URIError; }
        assert(uriErr, "encodeURI URIError");
        // Full Unicode normalization (NFC, NFD, NFKC, NFKD, Hangul, lone preservation)
        assert("\u1E9B\u0323".normalize("NFD") === "\u017F\u0323\u0307", "NFD");
        assert("\u1E9B\u0323".normalize("NFC") === "\u1E9B\u0323", "NFC");
        assert("\u1E9B\u0323".normalize("NFKD") === "s\u0323\u0307", "NFKD");
        assert("\u1E9B\u0323".normalize("NFKC") === "\u1E69", "NFKC");
        assert("\uAC00".normalize("NFD") === "\u1100\u1161", "Hangul NFD");
        assert("\u1100\u1161".normalize("NFC") === "\uAC00", "Hangul NFC");
        assert("é\uD800é".normalize("NFD") === "e\u0301\uD800e\u0301", "normalize lone");
        "OK"
        "#,
    );
    assert_eq!(out, "OK");
}

#[test]
fn wave3c_asymmetric_webcrypto_rsa_ecdsa_ecdh_x25519_aeskw() {
    let out = eval_async_ok(
        r#"
        const assert = (c, m) => { if (!c) throw new Error("FAIL: " + m); };
        const enc = new TextEncoder();
        const msg = enc.encode("AMAGE Kodra WebCrypto Wave 3C");

        assert(crypto instanceof Crypto, "crypto instanceof Crypto");
        assert(crypto.subtle instanceof SubtleCrypto, "crypto.subtle instanceof SubtleCrypto");

        // 1. ECDSA P-256, P-384, P-521 (sign, verify, SPKI, PKCS#8, JWK)
        for (const [curve, hash] of [["P-256", "SHA-256"], ["P-384", "SHA-384"], ["P-521", "SHA-512"]]) {
            const kp = await crypto.subtle.generateKey({ name: "ECDSA", namedCurve: curve }, true, ["sign", "verify"]);
            const sig = await crypto.subtle.sign({ name: "ECDSA", hash }, kp.privateKey, msg);
            assert(await crypto.subtle.verify({ name: "ECDSA", hash }, kp.publicKey, sig, msg), "ECDSA verify " + curve);
            const spki = await crypto.subtle.exportKey("spki", kp.publicKey);
            const pkcs8 = await crypto.subtle.exportKey("pkcs8", kp.privateKey);
            const jwk = await crypto.subtle.exportKey("jwk", kp.privateKey);
            const pub2 = await crypto.subtle.importKey("spki", spki, { name: "ECDSA", namedCurve: curve }, true, ["verify"]);
            const priv2 = await crypto.subtle.importKey("pkcs8", pkcs8, { name: "ECDSA", namedCurve: curve }, true, ["sign"]);
            const priv3 = await crypto.subtle.importKey("jwk", jwk, { name: "ECDSA", namedCurve: curve }, true, ["sign"]);
            const sig2 = await crypto.subtle.sign({ name: "ECDSA", hash }, priv2, msg);
            const sig3 = await crypto.subtle.sign({ name: "ECDSA", hash }, priv3, msg);
            assert(await crypto.subtle.verify({ name: "ECDSA", hash }, pub2, sig2, msg), "ECDSA pkcs8/spki " + curve);
            assert(await crypto.subtle.verify({ name: "ECDSA", hash }, pub2, sig3, msg), "ECDSA jwk " + curve);
        }

        // 2. ECDH P-256 + X25519
        const ecA = await crypto.subtle.generateKey({ name: "ECDH", namedCurve: "P-256" }, true, ["deriveBits"]);
        const ecB = await crypto.subtle.generateKey({ name: "ECDH", namedCurve: "P-256" }, true, ["deriveBits"]);
        const s1 = new Uint8Array(await crypto.subtle.deriveBits({ name: "ECDH", public: ecB.publicKey }, ecA.privateKey, 256));
        const s2 = new Uint8Array(await crypto.subtle.deriveBits({ name: "ECDH", public: ecA.publicKey }, ecB.privateKey, 256));
        assert(s1.length === 32 && s1.every((v, i) => v === s2[i]), "ECDH P-256");

        const xA = await crypto.subtle.generateKey({ name: "X25519" }, true, ["deriveBits"]);
        const xB = await crypto.subtle.generateKey({ name: "X25519" }, true, ["deriveBits"]);
        const xs1 = new Uint8Array(await crypto.subtle.deriveBits({ name: "X25519", public: xB.publicKey }, xA.privateKey, 256));
        const xs2 = new Uint8Array(await crypto.subtle.deriveBits({ name: "X25519", public: xA.publicKey }, xB.privateKey, 256));
        assert(xs1.length === 32 && xs1.every((v, i) => v === xs2[i]), "X25519");

        // 3. RSA-PSS + RSASSA-PKCS1-v1_5 + RSA-OAEP (1024-bit for fast unit test)
        const rsaKp = await crypto.subtle.generateKey(
            { name: "RSASSA-PKCS1-v1_5", modulusLength: 1024, publicExponent: new Uint8Array([1, 0, 1]), hash: "SHA-256" },
            true,
            ["sign", "verify"],
        );
        const rsaSig = await crypto.subtle.sign("RSASSA-PKCS1-v1_5", rsaKp.privateKey, msg);
        assert(await crypto.subtle.verify("RSASSA-PKCS1-v1_5", rsaKp.publicKey, rsaSig, msg), "RSA PKCS1v15");
        const rsaJwk = await crypto.subtle.exportKey("jwk", rsaKp.privateKey);
        const pssPriv = await crypto.subtle.importKey("jwk", { ...rsaJwk, alg: "PS256", key_ops: ["sign"] }, { name: "RSA-PSS", hash: "SHA-256" }, true, ["sign"]);
        const pssPub = await crypto.subtle.importKey("jwk", { kty: "RSA", n: rsaJwk.n, e: rsaJwk.e }, { name: "RSA-PSS", hash: "SHA-256" }, true, ["verify"]);
        const pssSig = await crypto.subtle.sign({ name: "RSA-PSS", saltLength: 32 }, pssPriv, msg);
        assert(await crypto.subtle.verify({ name: "RSA-PSS", saltLength: 32 }, pssPub, pssSig, msg), "RSA-PSS");
        const oaepPriv = await crypto.subtle.importKey("jwk", { ...rsaJwk, alg: "RSA-OAEP-256", key_ops: ["decrypt"] }, { name: "RSA-OAEP", hash: "SHA-256" }, true, ["decrypt"]);
        const oaepPub = await crypto.subtle.importKey("jwk", { kty: "RSA", n: rsaJwk.n, e: rsaJwk.e }, { name: "RSA-OAEP", hash: "SHA-256" }, true, ["encrypt"]);
        const ct = await crypto.subtle.encrypt({ name: "RSA-OAEP" }, oaepPub, msg);
        const pt = await crypto.subtle.decrypt({ name: "RSA-OAEP" }, oaepPriv, ct);
        assert(new TextDecoder().decode(pt) === "AMAGE Kodra WebCrypto Wave 3C", "RSA-OAEP");

        // 4. AES-KW wrapKey / unwrapKey + structuredClone(CryptoKey)
        const kek = await crypto.subtle.generateKey({ name: "AES-KW", length: 256 }, true, ["wrapKey", "unwrapKey"]);
        const dek = await crypto.subtle.generateKey({ name: "AES-GCM", length: 256 }, true, ["encrypt", "decrypt"]);
        const wrapped = await crypto.subtle.wrapKey("raw", dek, kek, "AES-KW");
        const unwrapped = await crypto.subtle.unwrapKey("raw", wrapped, kek, "AES-KW", { name: "AES-GCM", length: 256 }, true, ["encrypt", "decrypt"]);
        const r1 = new Uint8Array(await crypto.subtle.exportKey("raw", dek));
        const r2 = new Uint8Array(await crypto.subtle.exportKey("raw", unwrapped));
        const r3 = new Uint8Array(await crypto.subtle.exportKey("raw", structuredClone(dek)));
        assert(r1.every((v, i) => v === r2[i] && v === r3[i]), "AES-KW + structuredClone");

        return "OK";
        "#,
    );
    assert_eq!(out, "OK");
}

#[test]
fn wave3d_wintercg_events_formdata_streams_compression_segmenter() {
    let out = eval_async_ok(
        r#"
        const assert = (c, m) => { if (!c) throw new Error("FAIL: " + m); };

        // 1. Event / CustomEvent / EventTarget subclassing + passive + signal + AbortSignal
        class SubEvent extends Event { constructor(t, x) { super(t, { cancelable: true }); this.x = x; } }
        class SubTarget extends EventTarget {}
        const et = new SubTarget();
        const ac = new AbortController();
        assert(ac.signal instanceof EventTarget, "AbortSignal instanceof EventTarget");
        let abortEvOk = false;
        ac.signal.addEventListener("abort", (e) => { abortEvOk = (e instanceof Event) && e.type === "abort"; });
        const seen = [];
        et.addEventListener("go", (e) => { seen.push("p:" + e.x); e.preventDefault(); }, { passive: true });
        const evPassive = new SubEvent("go", 1);
        assert(et.dispatchEvent(evPassive) === true && evPassive.defaultPrevented === false, "passive blocks preventDefault");
        et.addEventListener("go", (e) => { seen.push("c:" + e.x); e.preventDefault(); }, { once: true, signal: ac.signal });
        const ev2 = new SubEvent("go", 2);
        assert(et.dispatchEvent(ev2) === false && ev2.defaultPrevented === true, "cancelable");
        ac.abort("done");
        assert(abortEvOk, "abort event instanceof Event");
        const ce = new CustomEvent("ce", { detail: 77 });
        assert(ce instanceof Event && ce instanceof CustomEvent && ce.detail === 77, "CustomEvent");

        // 2. FormData + Request/Response multipart & urlencoded
        const fd = new FormData();
        fd.append("k", "v1");
        fd.append("k", "v2");
        fd.append("f", new Blob(["abc"], { type: "text/plain" }), "f.txt");
        assert(fd.getAll("k").join(",") === "v1,v2", "FormData getAll");
        fd.set("k", "v3");
        const req = new Request("https://example.test", { method: "POST", body: fd });
        const fd2 = await req.formData();
        assert(fd2.get("k") === "v3" && (await fd2.get("f").text()) === "abc" && fd2.get("f").name === "f.txt", "multipart roundtrip");
        const res = new Response("a=1+2&b=%C3%A9", { headers: { "content-type": "application/x-www-form-urlencoded" } });
        const fd3 = await res.formData();
        assert(fd3.get("a") === "1 2" && fd3.get("b") === "é", "urlencoded roundtrip");

        // 3. TextEncoderStream & TextDecoderStream
        const encIn = new ReadableStream({ start(c) { c.enqueue("Hi \uD83D"); c.enqueue("\uDE00"); c.close(); } });
        const bytes = [];
        for await (const ch of encIn.pipeThrough(new TextEncoderStream())) bytes.push(...ch);
        const decIn = new ReadableStream({ start(c) { for (const b of bytes) c.enqueue(new Uint8Array([b])); c.close(); } });
        let txt = "";
        for await (const s of decIn.pipeThrough(new TextDecoderStream())) txt += s;
        assert(txt === "Hi 😀", "TextEncoderStream/TextDecoderStream");

        // 4. CompressionStream & DecompressionStream (gzip, deflate, deflate-raw + bad format)
        let badFmt = false;
        try { new CompressionStream("brotli"); } catch (e) { badFmt = e instanceof TypeError; }
        assert(badFmt, "invalid compression format throws TypeError");
        for (const fmt of ["gzip", "deflate", "deflate-raw"]) {
            const payload = "Kodra compression payload 🚀 ".repeat(30);
            const s = new ReadableStream({ start(c) { c.enqueue(new TextEncoder().encode(payload)); c.close(); } });
            let out = "";
            for await (const ch of s.pipeThrough(new CompressionStream(fmt)).pipeThrough(new DecompressionStream(fmt)).pipeThrough(new TextDecoderStream())) {
                out += ch;
            }
            assert(out === payload, "CompressionStream " + fmt);
        }

        // 5. Intl.Segmenter
        const gs = new Intl.Segmenter("en", { granularity: "grapheme" });
        assert([...gs.segment("a🇧🇷👨‍👩‍👧‍👦\r\nb")].length === 5, "Segmenter grapheme");
        assert(gs.segment("a😀b").containing(2).segment === "😀", "Segmenter containing");
        const ws = new Intl.Segmenter("en", { granularity: "word" });
        const wl = [...ws.segment("don't stop 3.14!")].filter(x => x.isWordLike).map(x => x.segment);
        assert(wl.join("|") === "don't|stop|3.14", "Segmenter word");
        const ss = new Intl.Segmenter("en", { granularity: "sentence" });
        assert([...ss.segment("Pi is 3.14. Hi!")].length === 2, "Segmenter sentence");

        return "OK";
        "#,
    );
    assert_eq!(out, "OK");
}

#[test]
fn agents_2_4_7_security_dos_oom_and_leak_hardening() {
    // 1. Agent 2: JSON.parse >65534 keys must NOT panic OOB
    {
        let mut vm = Vm::new();
        let res = vm.eval(
            r#"
            let s = "{";
            for (let i = 0; i < 65536; i++) {
                if (i) s += ",";
                s += '"k' + i + '":0';
            }
            s += "}";
            let ok = false;
            try { JSON.parse(s); } catch (e) { ok = e instanceof Error; }
            ok
            "#,
        );
        assert!(res.is_ok(), "JSON.parse >65534 keys must not crash");
    }

    // 2. Agent 7: Deep parser nesting must return SyntaxError (not stack overflow)
    {
        let mut vm = Vm::new();
        let deep = format!("{}1{}", "(".repeat(2000), ")".repeat(2000));
        let res = vm.eval(&deep);
        assert!(res.is_err(), "2000 nested parens must cleanly return SyntaxError");
    }

    // 3. Agent 4: Missing read-only property lookups must NOT leak into `vm.interner`
    {
        let mut vm = Vm::new();
        vm.eval("const o = { a: 1 };").unwrap();
        let before = vm.interner.len();
        vm.eval(
            r#"
            let c = 0;
            for (let i = 0; i < 500; i++) {
                if (o["missing_key_probe_" + i] === undefined) c++;
            }
            c
            "#,
        )
        .unwrap();
        let after = vm.interner.len();
        assert!(
            after - before < 20,
            "Read-only missing property lookups leaked atoms into interner: {before} -> {after}"
        );
    }

    // 4. Agent 4: Checkpoint restore must clean up symbols & web_apis_state cleanly (0 leak across requests)
    {
        let mut vm = Vm::new();
        // Materialize lazy prototypes before taking warm checkpoint
        vm.eval("Event.prototype; FormData.prototype;").unwrap();
        let ckpt = vm.capture_request_checkpoint();
        let mut atoms_after_first = 0usize;
        for round in 0..3 {
            vm.eval(
                r#"
                for (let i = 0; i < 50; i++) {
                    const s = Symbol("req_" + i);
                    const o = {};
                    o[s] = i;
                }
                new Event("tmp");
                new FormData().append("a", "b");
                "#,
            )
            .unwrap();
            vm.restore_request_checkpoint(&ckpt);
            assert_eq!(vm.web_apis_state.event_count(), 0);
            assert_eq!(vm.web_apis_state.form_data_count(), 0);
            if round == 0 {
                atoms_after_first = vm.interner.len();
            } else {
                assert_eq!(
                    vm.interner.len(),
                    atoms_after_first,
                    "interner leaked atoms across checkpoint restore (round {round})"
                );
            }
        }
    }

    // 5. Agent 7: TextDecoder streaming multi-byte UTF-8 + structuredClone Blob/boxed primitives
    let out = eval_ok(
        r#"
        const assert = (c, m) => { if (!c) throw new Error("FAIL: " + m); };
        const td = new TextDecoder("utf-8");
        const p1 = td.decode(new Uint8Array([0xF0, 0x9F]), { stream: true });
        const p2 = td.decode(new Uint8Array([0x98, 0x80]), { stream: false });
        assert(p1 + p2 === "😀", "TextDecoder streaming split UTF-8");
        const b = structuredClone(new Blob(["xyz"], { type: "text/plain" }));
        assert(b instanceof Blob && b.size === 3 && b.type === "text/plain", "structuredClone Blob");
        const n = structuredClone(new Number(42));
        assert(n instanceof Number && n.valueOf() === 42, "structuredClone Number");
        // JSON.stringify deep non-circular object (>512 levels)
        let deep = { v: 1 };
        for (let i = 0; i < 600; i++) deep = { next: deep };
        assert(JSON.stringify(deep).length > 5000, "JSON.stringify depth > 512");
        "OK"
        "#,
    );
    assert_eq!(out, "OK");

    // 6. Agent 2: PBKDF2 excessive work rejected cleanly under sandbox
    {
        let mut vm = Vm::new();
        vm.configure_sandbox(SandboxConfig::convex_default());
        let wrapped = r#"
            globalThis.__pbkdf2_err = "";
            (async () => {
                try {
                    const k = await crypto.subtle.importKey("raw", new Uint8Array(16), "PBKDF2", false, ["deriveBits"]);
                    await crypto.subtle.deriveBits({ name: "PBKDF2", salt: new Uint8Array(16), iterations: 100000000, hash: "SHA-256" }, k, 256);
                } catch (e) {
                    globalThis.__pbkdf2_err = e.name || String(e);
                }
            })();
        "#;
        vm.eval(wrapped).unwrap();
        vm.drain_microtasks();
        let ev = vm.eval("globalThis.__pbkdf2_err").unwrap();
        let err = vm.val_to_rust_string(ev);
        assert!(!err.is_empty(), "PBKDF2 excessive iterations must reject");
    }
}

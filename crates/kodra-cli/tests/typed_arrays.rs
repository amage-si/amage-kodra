use kodra_jit::CraneliftJit;
use kodra_vm::Vm;
use std::process::Command;

fn run_kodra(src: &str, use_jit: bool) -> String {
    let mut vm = Vm::new();
    vm.capture_output = true;
    vm.jit_enabled = use_jit;
    if use_jit {
        vm.set_jit_backend(Box::new(CraneliftJit::new().expect("CraneliftJit init")));
    }
    vm.eval(src)
        .unwrap_or_else(|e| panic!("kodra(jit={use_jit}) failed: {e}\nsource:\n{src}"));
    vm.output_lines.join("\n")
}

fn run_node(src: &str) -> String {
    let out = Command::new("node")
        .arg("-e")
        .arg(src)
        .output()
        .expect("node v24 must be installed for V8 parity tests");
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
    assert_eq!(interp, v8, "[{name}] Kodra interpreter diverged from V8");
    assert_eq!(jit, v8, "[{name}] Kodra JIT diverged from V8");
}

#[test]
fn parity_array_buffer_and_shared_array_buffer() {
    assert_v8_parity(
        "array_buffer_and_sab",
        r#"
        const ab = new ArrayBuffer(16);
        console.log(
          ab.byteLength, ab.maxByteLength, ab.resizable, ab.detached,
          Object.prototype.toString.call(ab),
          ArrayBuffer.isView(ab), ArrayBuffer.isView(new Uint8Array(ab)),
          ArrayBuffer.isView(new DataView(ab)), ArrayBuffer.isView([]), ArrayBuffer.isView(null)
        );

        const u8 = new Uint8Array(ab);
        for (let i = 0; i < 16; i++) u8[i] = i * 3;
        const sliced = ab.slice(4, 10);
        console.log(sliced.byteLength, new Uint8Array(sliced).join(","));
        const negSlice = ab.slice(-4);
        console.log(negSlice.byteLength, new Uint8Array(negSlice).join(","));

        // Resizable ArrayBuffer (ES2024)
        const rab = new ArrayBuffer(4, { maxByteLength: 16 });
        console.log(rab.byteLength, rab.maxByteLength, rab.resizable, rab.detached);
        const rabView = new Uint8Array(rab);
        rabView[0] = 10; rabView[1] = 20; rabView[2] = 30; rabView[3] = 40;
        rab.resize(8);
        console.log(rab.byteLength, rabView.length, rabView.join(","));
        rab.resize(2);
        console.log(rab.byteLength, rabView.length, rabView.join(","));

        const errs = [];
        try { rab.resize(17); } catch (e) { errs.push(e.name); }
        try { ab.resize(8); } catch (e) { errs.push(e.name); }
        try { new ArrayBuffer(-1); } catch (e) { errs.push(e.name); }
        try { new ArrayBuffer(1e15); } catch (e) { errs.push(e.name); }
        try { new ArrayBuffer(8, { maxByteLength: 4 }); } catch (e) { errs.push(e.name); }
        console.log("errs:" + errs.join(","));

        // Transfer & transferToFixedLength (ES2024)
        const t1 = rab.transfer(6);
        console.log(
          "after_transfer:",
          rab.detached, rab.byteLength, rab.maxByteLength, rab.resizable,
          rabView.length, rabView.byteLength, rabView.byteOffset,
          t1.detached, t1.byteLength, t1.maxByteLength, t1.resizable,
          new Uint8Array(t1).join(",")
        );
        const t2 = t1.transferToFixedLength(3);
        console.log(
          "after_fixed:",
          t1.detached, t2.byteLength, t2.maxByteLength, t2.resizable,
          new Uint8Array(t2).join(",")
        );
        const dErrs = [];
        try { rab.transfer(); } catch (e) { dErrs.push(e.name); }
        try { rab.slice(0); } catch (e) { dErrs.push(e.name); }
        try { rab.resize(4); } catch (e) { dErrs.push(e.name); }
        console.log("detached_errs:" + dErrs.join(","));

        // SharedArrayBuffer
        const sab = new SharedArrayBuffer(4, { maxByteLength: 12 });
        console.log(
          sab.byteLength, sab.maxByteLength, sab.growable,
          Object.prototype.toString.call(sab)
        );
        const su8 = new Uint8Array(sab);
        su8[0] = 7; su8[3] = 9;
        sab.grow(8);
        console.log(sab.byteLength, su8.length, su8.join(","));
        const sabSlice = sab.slice(0, 4);
        console.log(sabSlice instanceof SharedArrayBuffer, new Uint8Array(sabSlice).join(","));
        const sErrs = [];
        try { sab.grow(4); } catch (e) { sErrs.push(e.name); }
        try { sab.grow(16); } catch (e) { sErrs.push(e.name); }
        console.log("sab_errs:" + sErrs.join(","));
        "#,
    );
}

#[test]
fn parity_all_12_typed_array_views() {
    assert_v8_parity(
        "all_12_views",
        r#"
        const TypedArray = Object.getPrototypeOf(Int8Array);
        const ctors = [
          Int8Array, Uint8Array, Uint8ClampedArray,
          Int16Array, Uint16Array,
          Int32Array, Uint32Array,
          Float16Array, Float32Array, Float64Array,
          BigInt64Array, BigUint64Array
        ];
        console.log(
          ctors.map(C => [
            C.name, C.length, C.BYTES_PER_ELEMENT, C.prototype.BYTES_PER_ELEMENT,
            Object.getPrototypeOf(C) === TypedArray,
            Object.getPrototypeOf(C.prototype) === TypedArray.prototype,
            Object.prototype.toString.call(new C(1))
          ].join(":")).join("|")
        );

        let abstractThrew = "";
        try { new TypedArray(); } catch (e) { abstractThrew = e.name; }
        console.log("abstract:", abstractThrew, TypedArray.length);

        // Integer wrap & clamping semantics
        console.log("i8:", new Int8Array([-129, -128, 0, 127, 128, 255, NaN, Infinity]).join(","));
        console.log("u8:", new Uint8Array([-1, 0, 255, 256, 257, 1.9, NaN]).join(","));
        console.log("u8c:", new Uint8ClampedArray([-5, 0, 0.5, 1.5, 2.5, 3.5, 4.5, 254.5, 255.5, 300, NaN, -Infinity, Infinity]).join(","));
        console.log("i16:", new Int16Array([-32769, -32768, 32767, 32768]).join(","));
        console.log("u16:", new Uint16Array([-1, 0, 65535, 65536]).join(","));
        console.log("i32:", new Int32Array([-2147483649, -2147483648, 2147483647, 2147483648]).join(","));
        console.log("u32:", new Uint32Array([-1, 0, 2147483648, 4294967295, 4294967296]).join(","));

        // Float16 exact IEEE-754 binary16 (normals, subnormals, ties-to-even, overflow, -0, NaN)
        const f16 = new Float16Array([
          0, -0, 1, -1, 1.5, 3.14159265,
          65504, 65519, 65520, -65520,
          2 ** -14, 2 ** -24, 2 ** -25, (2 ** -25) * 1.0001, 2 ** -26,
          1.00048828125, // 1 + 2^-11 (exact tie -> rounds to even 1.0)
          1.00146484375, // 1 + 3*2^-11 (exact tie -> rounds to even 1 + 2^-9)
          NaN, Infinity, -Infinity
        ]);
        console.log("f16:", f16.join(","), Object.is(f16[1], -0));

        // Float32 & Float64
        const f32 = new Float32Array([0, -0, 1.5, NaN, Infinity, -Infinity]);
        const f64 = new Float64Array([0, -0, Math.PI, Number.MAX_SAFE_INTEGER, NaN]);
        console.log("f32:", f32.join(","), Object.is(f32[1], -0));
        console.log("f64:", f64.join(","), Object.is(f64[1], -0));

        // BigInt64 & BigUint64
        const bi64 = new BigInt64Array([0n, 1n, -1n, 9223372036854775807n, -9223372036854775808n, 9223372036854775808n]);
        const bu64 = new BigUint64Array([0n, 1n, -1n, 18446744073709551615n, 18446744073709551616n]);
        console.log("bi64:", bi64.join(","), typeof bi64[0]);
        console.log("bu64:", bu64.join(","), typeof bu64[0]);

        const biErrs = [];
        try { bi64[0] = 42; } catch (e) { biErrs.push(e.name); }
        try { new BigInt64Array(new Int32Array(2)); } catch (e) { biErrs.push(e.name); }
        try { new Int32Array(bi64); } catch (e) { biErrs.push(e.name); }
        console.log("bi_errs:", biErrs.join(","));

        // Canonical numeric index & prototype isolation
        const t = new Uint8Array([10, 20, 30]);
        Uint8Array.prototype[-1] = 99;
        Uint8Array.prototype[5] = 88;
        Uint8Array.prototype["1.5"] = 77;
        Uint8Array.prototype["-0"] = 66;
        Uint8Array.prototype["01"] = 55;
        console.log(
          "canon:",
          t[-1], t[5], t[1.5], t["-0"], t[-0], t["01"],
          ("01" in t)
        );
        delete Uint8Array.prototype[-1];
        delete Uint8Array.prototype[5];
        delete Uint8Array.prototype["1.5"];
        delete Uint8Array.prototype["-0"];
        delete Uint8Array.prototype["01"];
        console.log("in_clean:", (-1 in t), (0 in t), (2 in t), (3 in t), ("1.5" in t));

        // Subclassing TypedArray
        class MyU8 extends Uint8Array {
          constructor(x) { super(x); }
          sum() {
            let s = 0;
            for (let i = 0; i < this.length; i++) s += this[i];
            return s;
          }
        }
        const sub = new MyU8([3, 4, 5]);
        console.log("sub:", sub instanceof MyU8, sub instanceof Uint8Array, sub.length, sub.sum());
        "#,
    );
}

#[test]
fn parity_typed_array_prototype_methods() {
    assert_v8_parity(
        "ta_prototype_methods",
        r#"
        const a = new Int32Array([10, 20, 30, 40, 50]);
        console.log("at:", a.at(0), a.at(-1), a.at(-0.5), a.at(5), a.at(-6));
        console.log("with:", a.with(2, 99).join(","), a.with(-1, -5).join(","), a.with(-0.5, 77).join(","), a.join(","));
        console.log("slice:", a.slice(1, 4).join(","), a.slice(-2).join(","));
        console.log("subarray:", a.subarray(1, 4).join(","), a.subarray(1, 4).byteOffset, a.subarray(1, 4).buffer === a.buffer);

        // copyWithin overlapping forward & backward
        const cw = new Uint8Array([1, 2, 3, 4, 5, 6]);
        cw.copyWithin(2, 0, 4);
        console.log("cw1:", cw.join(","));
        cw.copyWithin(0, 2, 5);
        console.log("cw2:", cw.join(","));

        // set overlapping same buffer & different types
        const shared = new ArrayBuffer(10);
        const s1 = new Uint8Array(shared, 0, 6);
        s1.set([1, 2, 3, 4, 5, 6]);
        const s2 = new Uint8Array(shared, 2, 6);
        s2.set(s1);
        console.log("set_overlap:", new Uint8Array(shared).join(","));

        const f32 = new Float32Array(4);
        f32.set(new Int16Array([10, -20, 30]), 1);
        console.log("set_cross:", f32.join(","));

        // fill, reverse, toReversed
        const fl = new Uint16Array(5).fill(7, 1, 4);
        console.log("fill:", fl.join(","));
        const rev = new Int16Array([1, 2, 3, 4, 5]);
        console.log("toReversed:", rev.toReversed().join(","), "orig:", rev.join(","));
        console.log("reverse:", rev.reverse().join(","));

        // sort & toSorted (including -0 < +0, NaN at end, custom comparator, BigInt)
        const sf = new Float64Array([NaN, 0, -0, -5, 10, 2, NaN, -Infinity, Infinity]);
        const sorted = sf.toSorted();
        console.log(
          "sort_f64:",
          sorted.join(","),
          Object.is(sorted[2], -0),
          Object.is(sorted[3], 0),
          Number.isNaN(sorted[7]),
          Number.isNaN(sorted[8])
        );
        const sDesc = new Int32Array([3, 1, 4, 1, 5, 9, 2, 6]).sort((x, y) => y - x);
        console.log("sort_desc:", sDesc.join(","));
        const sBi = new BigInt64Array([10n, -5n, 0n, 100n, -100n]).sort();
        console.log("sort_bi:", sBi.join(","));

        // Search & query methods
        const q = new Float32Array([1, 2, NaN, 2, 0, -0, 5]);
        console.log(
          "search:",
          q.indexOf(2), q.indexOf(2, 2), q.lastIndexOf(2), q.lastIndexOf(2, 2),
          q.indexOf(NaN), q.includes(NaN), q.includes(-0), q.includes(0)
        );
        console.log(
          "find:",
          q.find(x => x > 1), q.findIndex(x => x > 1),
          q.findLast(x => x > 1), q.findLastIndex(x => x > 1),
          q.some(x => x === 5), q.every(x => x >= 0 || Number.isNaN(x))
        );

        // Higher-order methods
        const h = new Int16Array([1, 2, 3, 4, 5]);
        console.log("map:", h.map(x => x * 10).join(","));
        console.log("filter:", h.filter(x => x % 2 === 1).join(","));
        console.log("reduce:", h.reduce((acc, x) => acc + x, 0), h.reduce((acc, x) => acc - x));
        console.log("reduceRight:", h.reduceRight((acc, x) => acc * 10 + x, 0));
        const seen = [];
        h.forEach((v, i) => seen.push(i + ":" + v));
        console.log("forEach:", seen.join("|"));

        // Iterators & reflection
        const it = new Uint8Array([11, 22, 33]);
        console.log(
          "iter_proto:",
          Uint8Array.prototype[Symbol.iterator] === Uint8Array.prototype.values,
          Uint8Array.prototype.toString === Array.prototype.toString,
          Object.getPrototypeOf(it.values()) === Object.getPrototypeOf([].values())
        );
        console.log("spread:", [...it].join(","));
        console.log("keys:", [...it.keys()].join(","));
        console.log("entries:", [...it.entries()].map(e => e.join("=")).join(","));
        console.log("obj_keys:", Object.keys(it).join(","), Object.values(it).join(","));

        // Static from & of
        console.log("from:", Uint16Array.from([1, 2, 3], x => x * x).join(","));
        console.log("from_set:", Int8Array.from(new Set([5, -3, 12])).join(","));
        console.log("of:", Float32Array.of(1.5, 2.5, 3.5).join(","));
        "#,
    );
}

#[test]
fn parity_data_view_all_22_methods() {
    assert_v8_parity(
        "data_view_all_22",
        r#"
        const buf = new ArrayBuffer(32);
        const dv = new DataView(buf);
        console.log(
          dv.buffer === buf, dv.byteOffset, dv.byteLength,
          Object.prototype.toString.call(dv)
        );

        dv.setInt8(0, -42);
        dv.setUint8(1, 200);
        dv.setInt16(2, -12345, false); // BE
        dv.setUint16(4, 0x1234, true); // LE
        dv.setInt32(6, -0x12345678, false);
        dv.setUint32(10, 0xDEADBEEF, true);
        dv.setFloat16(14, 3.5, true);
        dv.setFloat32(16, 1.25, false);
        dv.setFloat64(20, Math.PI, true);

        console.log(
          dv.getInt8(0), dv.getUint8(1),
          dv.getInt16(2, false), dv.getInt16(2, true),
          dv.getUint16(4, true), dv.getUint16(4, false),
          dv.getInt32(6, false), dv.getUint32(10, true),
          dv.getFloat16(14, true), dv.getFloat32(16, false),
          dv.getFloat64(20, true)
        );

        // BigInt64 / BigUint64 endianness
        const b2 = new ArrayBuffer(16);
        const dv2 = new DataView(b2);
        dv2.setBigInt64(0, -0x0102030405060708n, false);
        dv2.setBigUint64(8, 0xFEDCBA9876543210n, true);
        console.log(
          String(dv2.getBigInt64(0, false)),
          String(dv2.getBigUint64(8, true)),
          new Uint8Array(b2).join(",")
        );

        // Sub-view + resizable buffer + detached errors
        const rab = new ArrayBuffer(8, { maxByteLength: 16 });
        const dvAuto = new DataView(rab, 4);
        console.log("auto_init:", dvAuto.byteOffset, dvAuto.byteLength);
        rab.resize(12);
        console.log("auto_grow:", dvAuto.byteLength);
        rab.resize(2); // now out of bounds!
        const errs = [];
        // Note: ES2026 (ecma262#3651) changed DataView.prototype.{byteLength,byteOffset}
        // to return 0 instead of throwing TypeError when OOB/detached (verified in
        // `typed_array_exotic_internals_dataview_and_iterator_edges`), while Node v24
        // still uses the pre-2026 TypeError behavior. Keep V8 parity on get/set/oob/det:
        try { dvAuto.getUint8(0); } catch (e) { errs.push("get:" + e.name); }
        rab.resize(8);
        console.log("auto_recovered:", dvAuto.byteLength);
        try { dvAuto.getUint32(2); } catch (e) { errs.push("oob:" + e.name); }
        rab.transfer();
        try { dvAuto.getUint8(0); } catch (e) { errs.push("det:" + e.name); }
        console.log("dv_errs:", errs.join(","));
        "#,
    );
}

#[test]
fn parity_text_encoder_and_decoder() {
    assert_v8_parity(
        "text_encoder_decoder",
        r#"
        const enc = new TextEncoder();
        const dec = new TextDecoder();
        console.log(enc.encoding, dec.encoding, dec.fatal, dec.ignoreBOM);

        const samples = ["", "Hello, World!", "olá ação café", "日本語テスト", "🚀🎉✨"];
        for (const s of samples) {
          const bytes = enc.encode(s);
          const back = dec.decode(bytes);
          console.log(bytes.length, bytes.join(","), back === s);
        }

        // encodeInto UTF-16 read vs UTF-8 written & partial multi-byte boundary
        const dst = new Uint8Array(5);
        const r1 = enc.encodeInto("a🚀b", dst);
        console.log("ei1:", r1.read, r1.written, dst.join(","));
        const dstSmall = new Uint8Array(4);
        const r2 = enc.encodeInto("a🚀b", dstSmall);
        console.log("ei2:", r2.read, r2.written, dstSmall.join(","));

        // BOM handling
        const withBom = new Uint8Array([0xEF, 0xBB, 0xBF, 0x68, 0x69]);
        console.log("bom_strip:", dec.decode(withBom), dec.decode(withBom).length);
        const decKeep = new TextDecoder("utf-8", { ignoreBOM: true });
        console.log("bom_keep:", decKeep.ignoreBOM, decKeep.decode(withBom).length, decKeep.decode(withBom).charCodeAt(0));

        // Invalid UTF-8: replacement vs fatal
        const bad = new Uint8Array([0x61, 0xFF, 0xFE, 0x62]);
        const lossy = dec.decode(bad);
        console.log("lossy:", lossy.length, lossy.charCodeAt(0), lossy.charCodeAt(1), lossy.charCodeAt(2), lossy.charCodeAt(3));
        const decFatal = new TextDecoder("utf-8", { fatal: true });
        let fatalErr = "";
        try { decFatal.decode(bad); } catch (e) { fatalErr = e.name; }
        console.log("fatal:", fatalErr);

        // Decode ArrayBuffer, DataView, and subarray
        const sub = enc.encode("xxKodrayy").subarray(2, 7);
        console.log("sub:", dec.decode(sub), dec.decode(new DataView(sub.buffer, 2, 5)));

        // Unknown encoding throws RangeError
        let labelErr = "";
        try { new TextDecoder("not-a-real-encoding"); } catch (e) { labelErr = e.name; }
        console.log("labelErr:", labelErr);
        "#,
    );
}

#[test]
fn es2025_uint8array_hex_and_base64() {
    let out = run_kodra(
        r#"
        const bytes = new Uint8Array([0x00, 0x0f, 0x48, 0x69, 0xde, 0xad, 0xbe, 0xef]);
        const hex = bytes.toHex();
        const fromHex = Uint8Array.fromHex(hex.toUpperCase());
        console.log("hex:", hex, fromHex.join(","));

        const target = new Uint8Array(3);
        const hr = target.setFromHex("cafe0102");
        console.log("setHex:", hr.read, hr.written, target.toHex());

        const msg = new TextEncoder().encode("Hello, Kodra!");
        const b64 = msg.toBase64();
        const b64Url = msg.toBase64({ alphabet: "base64url", omitPadding: true });
        const back1 = Uint8Array.fromBase64(b64);
        const back2 = Uint8Array.fromBase64(b64Url, { alphabet: "base64url" });
        console.log(
          "b64:", b64, b64Url,
          new TextDecoder().decode(back1),
          new TextDecoder().decode(back2)
        );

        const dst = new Uint8Array(4);
        const br = dst.setFromBase64("SGVsbG8=");
        console.log("setB64:", br.read, br.written, new TextDecoder().decode(dst));

        const zero = new Uint8Array(0);
        const zr = zero.setFromBase64("!!!!");
        console.log("zeroB64:", zr.read, zr.written);

        const partialHex = new Uint8Array([255, 255, 255]);
        let hexPartialThrew = false;
        try { partialHex.setFromHex("aaag"); } catch (e) { hexPartialThrew = e.name === "SyntaxError"; }
        console.log("partialHex:", hexPartialThrew, partialHex.join(","));

        const partialB64 = new Uint8Array([255, 255, 255, 255]);
        let b64PartialThrew = false;
        try { partialB64.setFromBase64("MjYyZm.9v"); } catch (e) { b64PartialThrew = e.name === "SyntaxError"; }
        console.log("partialB64:", b64PartialThrew, partialB64.join(","));
        console.log("stopPartial:", Uint8Array.fromBase64("ZXhhZg=", { lastChunkHandling: "stop-before-partial" }).join(","));

        const errs = [];
        try { Uint8Array.fromHex("abc"); } catch (e) { errs.push("odd:" + e.name); }
        try { Uint8Array.fromHex("zzzz"); } catch (e) { errs.push("bad:" + e.name); }
        try { Uint8Array.fromHex(123); } catch (e) { errs.push("nonStr:" + e.name); }
        try { Uint8Array.fromBase64("SGVsbG8", { lastChunkHandling: "strict" }); } catch (e) { errs.push("strict:" + e.name); }
        try { Uint8Array.prototype.toHex.call(new Int8Array(2)); } catch (e) { errs.push("brand:" + e.name); }
        console.log("errs:", errs.join(","));
        "#,
        false,
    );
    assert_eq!(
        out,
        concat!(
            "hex: 000f4869deadbeef 0,15,72,105,222,173,190,239\n",
            "setHex: 6 3 cafe01\n",
            "b64: SGVsbG8sIEtvZHJhIQ== SGVsbG8sIEtvZHJhIQ Hello, Kodra! Hello, Kodra!\n",
            "setB64: 4 3 Hel\0\n",
            "zeroB64: 0 0\n",
            "partialHex: true 170,255,255\n",
            "partialB64: true 50,54,50,255\n",
            "stopPartial: 101,120,97\n",
            "errs: odd:SyntaxError,bad:SyntaxError,nonStr:TypeError,strict:SyntaxError,brand:TypeError"
        )
    );
}

#[test]
fn gc_preserves_live_buffers_views_and_iterators() {
    let mut vm = Vm::new();
    vm.capture_output = true;
    vm.eval(
        r#"
        // Keep ONLY views alive (no direct JS reference to their backing ArrayBuffers!)
        globalThis.liveU8 = (function() {
          const ab = new ArrayBuffer(64);
          const v = new Uint8Array(ab, 16, 16);
          for (let i = 0; i < 16; i++) v[i] = 100 + i;
          return v;
        })();
        globalThis.liveDV = (function() {
          const ab = new ArrayBuffer(32);
          const dv = new DataView(ab, 8, 8);
          dv.setFloat64(0, 123456.789, true);
          return dv;
        })();
        globalThis.liveIter = new Int32Array([7, 14, 21, 28]).values();
        globalThis.firstVal = liveIter.next().value;

        // Allocate lots of dead ArrayBuffers, TypedArrays, DataViews & iterators
        for (let i = 0; i < 1500; i++) {
          const tmp = new Uint8Array(128);
          tmp[0] = i & 255;
          const dv = new DataView(tmp.buffer);
          dv.getUint8(0);
          tmp.values().next();
        }
        "#,
    )
    .expect("setup eval failed");

    let stats1 = vm.collect_garbage();
    assert!(
        stats1.freed_objects > 1000,
        "expected dead typed arrays & buffers to be swept, freed={}",
        stats1.freed_objects
    );
    let _stats2 = vm.collect_garbage();

    vm.eval(
        r#"
        const rest = [];
        for (const x of liveIter) rest.push(x);
        console.log(
          liveU8.length,
          liveU8[0], liveU8[15],
          liveU8.buffer.byteLength,
          liveDV.getFloat64(0, true),
          firstVal,
          rest.join(",")
        );
        "#,
    )
    .expect("post-gc verification failed");

    assert_eq!(
        vm.output_lines.join("\n"),
        "16 100 115 64 123456.789 7 14,21,28"
    );
}

#[test]
fn immutable_array_buffer_and_jit_soundness() {
    let src = r#"
        function throwsTE(fn) {
          try { fn(); return false; } catch (e) { return e instanceof TypeError; }
        }

        const ab = new ArrayBuffer(8);
        const u8 = new Uint8Array(ab);
        for (let i = 0; i < 8; i++) u8[i] = (i + 1) * 10;

        // sliceToImmutable keeps source alive and produces immutable copy
        const sliceImm = ab.sliceToImmutable("\uFEFF 1 \u2028", "\uFEFF 5 \u2029");
        console.log(
          "slice:",
          ab.immutable, ab.detached, ab.byteLength,
          sliceImm.immutable, sliceImm.detached, sliceImm.byteLength,
          Array.from(new Uint8Array(sliceImm)).join(",")
        );

        // transferToImmutable detaches source and produces immutable copy
        const imm = ab.transferToImmutable("\uFEFF 4 \u2028");
        console.log(
          "transfer:",
          ab.detached, ab.byteLength,
          imm.immutable, imm.detached, imm.byteLength,
          Array.from(new Uint8Array(imm)).join(",")
        );

        // Further transfers on immutable buffer throw TypeError
        console.log(
          "retransfer:",
          throwsTE(() => imm.transfer()),
          throwsTE(() => imm.transferToFixedLength()),
          throwsTE(() => imm.transferToImmutable())
        );

        // ArrayBuffer.prototype.slice rejects immutable species result
        const srcAb = new ArrayBuffer(4);
        srcAb.constructor = {
          [Symbol.species]: function(len) {
            return new ArrayBuffer(len).transferToImmutable();
          }
        };
        console.log("sliceSpeciesImm:", throwsTE(() => srcAb.slice(0, 2)));

        // DataView reads succeed, writes throw TypeError
        const dv = new DataView(imm);
        console.log("dvRead:", dv.getUint8(0), dv.getUint8(3), throwsTE(() => dv.setUint8(0, 99)));

        // TypedArray mutators throw TypeError on immutable backing buffer
        const ta = new Uint8Array(imm);
        console.log(
          "taMutators:",
          throwsTE(() => ta.fill(1)),
          throwsTE(() => ta.copyWithin(0, 1)),
          throwsTE(() => ta.set([1, 2])),
          throwsTE(() => ta.reverse()),
          throwsTE(() => ta.sort()),
          throwsTE(() => ta.setFromHex("aabb")),
          throwsTE(() => ta.setFromBase64("AAAA"))
        );

        // Hot loop writes (triggers Cranelift JIT tier-up) must NEVER mutate immutable buffer
        function hotWrite(view) {
          for (let iter = 0; iter < 500; iter++) {
            for (let i = 0; i < view.length; i++) {
              view[i] = 255;
            }
          }
        }
        hotWrite(ta);
        console.log("afterHotWrite:", Array.from(ta).join(","));
    "#;

    let expected = concat!(
        "slice: false false 8 true false 4 20,30,40,50\n",
        "transfer: true 0 true false 4 10,20,30,40\n",
        "retransfer: true true true\n",
        "sliceSpeciesImm: true\n",
        "dvRead: 10 40 true\n",
        "taMutators: true true true true true true true\n",
        "afterHotWrite: 10,20,30,40"
    );

    assert_eq!(run_kodra(src, false), expected, "interpreter mismatch");
    assert_eq!(run_kodra(src, true), expected, "JIT mismatch");
}

#[test]
fn typed_array_exotic_internals_dataview_and_iterator_edges() {
    let src = r#"
        const ta = new Uint8Array([10, 20, 30]);
        Object.setPrototypeOf(ta, Object.assign(Object.create(Uint8Array.prototype), {
          "-0": "proto-neg0",
          "-1": "proto-neg1",
          "1.5": "proto-frac",
          "99": "proto-oob",
          "foo": "proto-foo",
        }));

        const d0 = Object.getOwnPropertyDescriptor(ta, "0");
        const r0 = Reflect.getOwnPropertyDescriptor(ta, "0");
        console.log(
          "mutDesc:",
          d0.value, d0.writable, d0.enumerable, d0.configurable,
          r0.value, r0.writable, r0.enumerable, r0.configurable
        );

        // Out-of-bounds canonical numeric keys return undefined/false and do NOT consult prototype
        console.log(
          "oobHas:",
          Object.hasOwn(ta, "0"),
          Object.hasOwn(ta, "99"),
          Object.prototype.hasOwnProperty.call(ta, "1"),
          Object.prototype.propertyIsEnumerable.call(ta, "1"),
          Reflect.has(ta, "0"),
          Reflect.has(ta, "-0"),
          Reflect.has(ta, "-1"),
          Reflect.has(ta, "1.5"),
          Reflect.has(ta, "99"),
          Reflect.has(ta, "foo")
        );

        // Reflect.deleteProperty: valid index -> false; invalid canonical numeric index -> true
        console.log(
          "delete:",
          Reflect.deleteProperty(ta, "0"),
          Reflect.deleteProperty(ta, "99"),
          Reflect.deleteProperty(ta, "-1")
        );

        // Reflect.defineProperty on mutable TypedArray
        console.log(
          "define:",
          Reflect.defineProperty(ta, "1", { value: 77, writable: true, enumerable: true, configurable: true }),
          ta[1],
          Reflect.defineProperty(ta, "1", { value: 88, writable: false }),
          Reflect.defineProperty(ta, "99", { value: 1, writable: true, enumerable: true, configurable: true })
        );

        // Reflect.set with altered receiver defines on receiver without mutating ta
        const recv = {};
        console.log(
          "setRecv:",
          Reflect.set(ta, "0", 123, recv),
          recv[0],
          ta[0]
        );

        // Immutable TypedArray descriptors have writable: false, configurable: false
        const immTa = new Uint8Array(new ArrayBuffer(2).transferToImmutable());
        const id0 = Object.getOwnPropertyDescriptor(immTa, "0");
        console.log("immDesc:", id0.value, id0.writable, id0.enumerable, id0.configurable);
        console.log("immDefine:", Reflect.defineProperty(immTa, "0", { value: 5, writable: true, enumerable: true, configurable: true }));

        // DataView byteLength/byteOffset return 0 when buffer is resized out-of-bounds
        const rab = new ArrayBuffer(16, { maxByteLength: 32 });
        const dv = new DataView(rab, 8, 4);
        console.log("dvBefore:", dv.byteOffset, dv.byteLength);
        rab.resize(4);
        console.log("dvOob:", dv.byteOffset, dv.byteLength);

        // Uint8Array.prototype.toBase64 evaluates options BEFORE checking detached buffer
        const rab2 = new ArrayBuffer(4);
        const u8Det = new Uint8Array(rab2);
        let optRead = false;
        let detThrew = false;
        try {
          u8Det.toBase64({
            get alphabet() {
              optRead = true;
              rab2.transfer();
              return "base64";
            }
          });
        } catch (e) {
          detThrew = e instanceof TypeError;
        }
        console.log("toBase64Order:", optRead, detThrew);

        // new Uint8Array(array) respects modified %ArrayIteratorPrototype%.next
        const arrIterProto = Object.getPrototypeOf([][Symbol.iterator]());
        const origNext = arrIterProto.next;
        let iterHits = 0;
        arrIterProto.next = function() {
          iterHits++;
          return origNext.call(this);
        };
        const fromArr = new Uint8Array([3, 4, 5]);
        arrIterProto.next = origNext;
        console.log("modIter:", fromArr.join(","), iterHits);
    "#;

    let expected = concat!(
        "mutDesc: 10 true true true 10 true true true\n",
        "oobHas: true false true true true false false false false true\n",
        "delete: false true true\n",
        "define: true 77 false false\n",
        "setRecv: true 123 10\n",
        "immDesc: 0 false true false\n",
        "immDefine: false\n",
        "dvBefore: 8 4\n",
        "dvOob: 0 0\n",
        "toBase64Order: true true\n",
        "modIter: 3,4,5 4"
    );

    assert_eq!(run_kodra(src, false), expected, "interpreter mismatch");
    assert_eq!(run_kodra(src, true), expected, "JIT mismatch");
}

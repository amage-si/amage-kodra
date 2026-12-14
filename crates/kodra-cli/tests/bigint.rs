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
    assert_eq!(interp, v8, "[{name}] Kodra interpreter diverged from V8");
    assert_eq!(jit, v8, "[{name}] Kodra JIT diverged from V8");
}

#[test]
fn bigint_512bit_arithmetic_and_knuth_div() {
    assert_v8_parity(
        "512bit_arithmetic",
        r#"
        const a = (1n << 512n) - 123456789012345678901234567890123456789n;
        const b = (1n << 257n) + 987654321098765432109876543210987654321n;
        console.log((a + b).toString());
        console.log((a - b).toString());
        console.log((b - a).toString());
        console.log((a * b).toString());
        console.log(((-a) * b).toString());
        console.log(((-a) * (-b)).toString());

        const q = a / b;
        const r = a % b;
        console.log(q.toString());
        console.log(r.toString());
        console.log(q * b + r === a);

        // Knuth Algorithm D multi-limb add-back stress patterns
        const cases = [
          [0xffffffffffffffff00000000n, 0x80000000ffffffffn],
          [0x7fffffff8000000100000000n, 0x80000000ffffffffn],
          [0x80000000000000000000000000000000n, 0x8000000000000001n],
          [0xffffffffffffffffffffffffffffffffn, 0x10000000000000001n],
          [1n << 512n, (1n << 256n) - 1n],
          [-(1n << 512n), (1n << 256n) + 1n],
        ];
        for (const [u, v] of cases) {
          const qq = u / v;
          const rr = u % v;
          console.log(qq.toString(16), rr.toString(16), qq * v + rr === u);
        }

        // Unary minus, inc, dec
        let x = (1n << 128n) - 1n;
        console.log((-0n).toString(), (-x).toString());
        console.log((++x).toString(), (x++).toString(), x.toString());
        console.log((--x).toString(), (x--).toString(), x.toString());
        "#,
    );
}

#[test]
fn bigint_negative_div_mod_bitwise_and_shifts() {
    assert_v8_parity(
        "neg_div_mod_bitwise_shift",
        r#"
        const s = (...xs) => console.log(xs.map(String).join(" "));

        // Truncating division and dividend-signed remainder
        s(-7n / 3n, 7n / -3n, -7n / -3n);
        s(-7n % 3n, 7n % -3n, -7n % -3n, -6n % 3n, 0n % -5n);

        // Infinite two's-complement bitwise ops
        s(-1n & 5n, -5n | 3n, -5n ^ 3n, ~0n, ~(-1n), ~5n, ~(-6n));
        console.log((-0xffffffffn & -2n).toString(16));
        console.log((-(1n << 200n) & -(1n << 100n)).toString(16));
        console.log((-(1n << 200n) | 0xdeadbeefn).toString(16));
        console.log((-(1n << 200n) ^ -(1n << 150n)).toString(16));
        console.log((~(-(1n << 256n))).toString(16));
        s(0n & -1n, 0n | -1n, 0n ^ -1n, -5n ^ -5n);

        // Arithmetic shifts (negative shift flips direction; negative >> is floor div)
        s(-1n >> 1n, -5n >> 1n, -4n >> 1n, -5n >> 2n, -4n >> 2n, 5n >> 1n);
        s(16n << -2n, -16n << -2n, -17n << -2n);
        s(5n >> -3n, -5n >> -3n);
        s(0n << (2n ** 100n), 0n >> (2n ** 100n));
        s(1n >> (2n ** 100n), -1n >> (2n ** 100n), -5n << -(2n ** 100n));
        console.log(((-(1n << 130n) - 1n) >> 65n).toString(16));
        console.log(((-(1n << 130n)) >> 65n).toString(16));
        console.log((1n << 256n).toString(16));

        // Division by zero & shift overflow throw RangeError
        for (const fn of [
          () => 1n / 0n,
          () => 0n / 0n,
          () => 1n % 0n,
          () => 1n << (2n ** 100n),
          () => 1n >> -(2n ** 100n),
        ]) {
          try { fn(); console.log("NO_ERR"); }
          catch (e) { console.log(e instanceof RangeError); }
        }
        "#,
    );
}

#[test]
fn bigint_pow_and_size_cap() {
    assert_v8_parity(
        "pow_and_cap",
        r#"
        const s = (...xs) => console.log(xs.map(String).join(" "));
        s(0n ** 0n, 0n ** 1n, 0n ** 100n);
        s(1n ** 0n, 1n ** (2n ** 200n));
        s((-1n) ** 0n, (-1n) ** 1n, (-1n) ** (2n ** 200n), (-1n) ** (2n ** 200n + 1n));
        console.log((2n ** 512n).toString(16));
        console.log(((-3n) ** 101n).toString());
        console.log((0x123n ** 0xffn).toString(16));

        for (const fn of [
          () => 2n ** -1n,
          () => 0n ** -1n,
          () => 1n ** -1n,
          () => 2n ** 2000000000n,
        ]) {
          try { fn(); console.log("NO_ERR"); }
          catch (e) { console.log(e instanceof RangeError); }
        }
        "#,
    );

    // Also verify Kodra's 1,048,576-bit OOM cap throws RangeError cleanly (never OOMs).
    let out = run_kodra(
        r#"
        for (const fn of [
          () => 2n ** 1000000000n,
          () => 1n << 1048576n,
        ]) {
          try { fn(); console.log("NO_ERR"); }
          catch (e) { console.log(e instanceof RangeError); }
        }
        "#,
        false,
    );
    assert_eq!(out, "true\ntrue");
}

#[test]
fn bigint_as_int_n_and_as_uint_n() {
    assert_v8_parity(
        "asIntN_asUintN",
        r#"
        const s = (...xs) => console.log(xs.map(String).join(" "));
        const vals = [-256n, -129n, -128n, -1n, 0n, 1n, 127n, 128n, 255n, 256n, (1n << 128n) - 1n, -(1n << 128n)];
        for (const bits of [0, 1, 2, 8, 32, 64, 65, 128]) {
          const iOut = vals.map(v => BigInt.asIntN(bits, v).toString()).join(",");
          const uOut = vals.map(v => BigInt.asUintN(bits, v).toString()).join(",");
          console.log(bits, "I:", iOut);
          console.log(bits, "U:", uOut);
        }

        // Huge bits (2^53 - 1)
        console.log(BigInt.asIntN(Number.MAX_SAFE_INTEGER, -1n).toString());
        console.log(BigInt.asIntN(Number.MAX_SAFE_INTEGER, 42n).toString());
        console.log(BigInt.asUintN(Number.MAX_SAFE_INTEGER, 42n).toString());

        // Coercions
        s(BigInt.asIntN(undefined, 1n), BigInt.asIntN(NaN, 1n), BigInt.asIntN("3", "10"));
        s(BigInt.asUintN(8, "0xff"), BigInt.asIntN(8, "0xab"), BigInt.asUintN(4, true), BigInt.asUintN(4, false));

        // Error cases
        const errChecks = [
          [() => BigInt.asIntN(-1, 1n), RangeError],
          [() => BigInt.asUintN(-1, 1n), RangeError],
          [() => BigInt.asIntN(Infinity, 1n), RangeError],
          [() => BigInt.asIntN(2 ** 53, 1n), RangeError],
          [() => BigInt.asUintN(Number.MAX_SAFE_INTEGER, -1n), RangeError],
          [() => BigInt.asIntN(1n, 1n), TypeError],
          [() => BigInt.asIntN(Symbol(), 1n), TypeError],
          [() => BigInt.asIntN(8, 1), TypeError],
          [() => BigInt.asIntN(8, null), TypeError],
          [() => BigInt.asIntN(8, undefined), TypeError],
          [() => BigInt.asIntN(8, "not-a-bigint"), SyntaxError],
        ];
        for (const [fn, ctor] of errChecks) {
          try { fn(); console.log("NO_ERR"); }
          catch (e) { console.log(e instanceof ctor); }
        }
        "#,
    );
}

#[test]
fn bigint_exact_f64_comparisons_and_equality() {
    assert_v8_parity(
        "f64_compare_and_eq",
        r#"
        const p53 = 2n ** 53n;
        const p53p1 = p53 + 1n;
        const p53f = 9007199254740992;

        // Exact precision above 2^53
        console.log(p53 == p53f, p53 === p53f, p53p1 == p53f);
        console.log(p53 < p53f, p53 <= p53f, p53 > p53f, p53 >= p53f);
        console.log(p53p1 > p53f, p53p1 >= p53f, p53p1 < p53f, p53p1 <= p53f);
        console.log(p53f < p53p1, p53f <= p53p1, p53f > p53p1, p53f >= p53p1);

        // Near Number.MAX_VALUE
        const maxBi = BigInt(Number.MAX_VALUE);
        console.log(maxBi == Number.MAX_VALUE, (maxBi + 1n) > Number.MAX_VALUE, (maxBi - 1n) < Number.MAX_VALUE);
        console.log((-(maxBi + 1n)) < -Number.MAX_VALUE);

        // Fractional, signed zero, Infinity, NaN
        console.log(1n < 1.5, 1.5 < 2n, 1n <= 1.0, 1n >= 1.0);
        console.log(-1n > -1.5, -1n < -1.5, -2n < -1.5, 0n > -0.5, 0n < 0.5, 1n > 0.5, -1n < -0.5);
        console.log(1n < Infinity, -Infinity < 1n, 1n > -Infinity, Infinity > 1n);
        console.log(1n < NaN, 1n <= NaN, 1n > NaN, 1n >= NaN, NaN < 1n, NaN <= 1n);
        console.log(0n == -0, 0n == 0, 1n == 1, 1n == 1.5, 1n == NaN, 1n == Infinity);

        // Strings, booleans, null, undefined
        console.log(1n == true, 0n == false, 2n == true, -1n == true);
        console.log(1n == "1", 1n == " 0x1 ", 0n == "", 0n == "   ", 0n == "-0", 1n == "1.5", 1n == "1n");
        console.log(1n == null, 1n == undefined, 0n == null, 0n == undefined);
        console.log(1n < "2", 1n < " 0x2 ", -1n < "", 1n < "1.5", 1n <= "1.5", 1n > "1.5", 1n >= "1.5");
        console.log(0n <= null, 0n < null, 0n < undefined, 0n <= undefined, 1n <= true);
        "#,
    );
}

#[test]
fn bigint_mixing_errors_and_toprimitive() {
    assert_v8_parity(
        "mixing_and_toprimitive",
        r#"
        const s = (...xs) => console.log(xs.map(String).join(" "));
        const mixed = [
          () => 1n + 1,
          () => 1 + 1n,
          () => 1n - 1,
          () => 1n * 1,
          () => 1n / 1,
          () => 1n % 1,
          () => 1n ** 1,
          () => 1n & 1,
          () => 1n | 1,
          () => 1n ^ 1,
          () => 1n << 1,
          () => 1n >> 1,
          () => 1n >>> 1n,
          () => 1n >>> 1,
          () => +1n,
          () => 1n + Symbol("s"),
        ];
        console.log(mixed.map(fn => {
          try { fn(); return "NO_ERR"; }
          catch (e) { return e instanceof TypeError; }
        }).join(","));

        // String concatenation & ToPrimitive
        console.log(1n + "px", "px" + 1n);
        s(({ valueOf() { return 2n; } }) + 1n);
        console.log(({ toString() { return "a"; } }) + 1n);
        console.log(1n + ({ toString() { return "b"; } }));
        const hintAdd = { [Symbol.toPrimitive](h) { return h === "default" ? 10n : 99n; } };
        const hintMul = { [Symbol.toPrimitive](h) { return h === "number" ? 10n : 99n; } };
        s(hintAdd + 1n, hintMul * 2n);
        console.log(1n < ({ valueOf() { return 2n; } }), 2n < ({ valueOf() { return 1n; } }));
        "#,
    );
}

#[test]
fn bigint_constructor_prototype_and_collections() {
    assert_v8_parity(
        "constructor_proto_collections",
        r#"
        const s = (...xs) => console.log(xs.map(String).join(" "));
        console.log(typeof 0n, typeof 1n, Boolean(0n), Boolean(1n), Boolean(-1n));
        s(BigInt(0), BigInt(-0), BigInt(42), BigInt(-42), BigInt(true), BigInt(false));
        s(BigInt(""), BigInt("   \t\n\uFEFF "), BigInt(" 0xdeadbeef "), BigInt("0B101010"), BigInt("0O777"));
        s(BigInt("+000123"), BigInt("-000123"), BigInt("-0"));
        s(BigInt(Number.MAX_SAFE_INTEGER), BigInt(-Number.MAX_SAFE_INTEGER));

        const ctorErrs = [
          [() => BigInt(1.5), RangeError],
          [() => BigInt(NaN), RangeError],
          [() => BigInt(Infinity), RangeError],
          [() => BigInt(-Infinity), RangeError],
          [() => BigInt(), TypeError],
          [() => BigInt(undefined), TypeError],
          [() => BigInt(null), TypeError],
          [() => BigInt(Symbol()), TypeError],
          [() => BigInt("1n"), SyntaxError],
          [() => BigInt("1.0"), SyntaxError],
          [() => BigInt("1e2"), SyntaxError],
          [() => BigInt("-0x1"), SyntaxError],
          [() => BigInt("+0b1"), SyntaxError],
          [() => BigInt("1_000"), SyntaxError],
          [() => BigInt("0x"), SyntaxError],
          [() => BigInt("abc"), SyntaxError],
        ];
        console.log(ctorErrs.map(([fn, ctor]) => {
          try { fn(); return "NO_ERR"; }
          catch (e) { return e instanceof ctor; }
        }).join(","));

        // BigInt.prototype.toString(2..36), valueOf, toLocaleString, toStringTag
        const big = (1n << 200n) - 123456789n;
        const radices = [2, 3, 8, 10, 16, 20, 32, 36];
        for (const r of radices) {
          console.log(r, (0n).toString(r), (-255n).toString(r), big.toString(r), (-big).toString(r));
        }
        s((42n).toString(), (42n).valueOf(), BigInt.prototype.valueOf.call(Object(99n)));
        console.log(BigInt.prototype[Symbol.toStringTag], Object.prototype.toString.call(1n));
        console.log(BigInt.length, BigInt.name, BigInt.asIntN.length, BigInt.asUintN.length, BigInt.prototype.toString.length);
        console.log(BigInt.prototype.constructor === BigInt, Object.getPrototypeOf(BigInt.prototype) === Object.prototype);

        for (const [fn, ctor] of [
          [() => (1n).toString(1), RangeError],
          [() => (1n).toString(37), RangeError],
          [() => (1n).toString(NaN), RangeError],
          [() => (1n).toString(null), RangeError],
          [() => (1n).toString(2n), TypeError],
          [() => BigInt.prototype.toString.call(1), TypeError],
          [() => BigInt.prototype.valueOf.call(1), TypeError],
          [() => BigInt.prototype.valueOf(), TypeError],
          [() => JSON.stringify(1n), TypeError],
          [() => JSON.stringify({ a: 1n }), TypeError],
        ]) {
          try { fn(); console.log("NO_ERR"); }
          catch (e) { console.log(e instanceof ctor); }
        }

        // Map & Set keys: 0n !== 0, 1n === 1n, huge keys
        const m = new Map();
        m.set(0n, "zero-bi");
        m.set(0, "zero-num");
        m.set(1n << 300n, "huge");
        m.set((1n << 300n) + 0n, "huge-updated");
        console.log(m.size, m.get(0n), m.get(-0n), m.get(0), m.get(1n << 300n));

        const st = new Set([0n, -0n, 0, 1n, 1, 2n ** 256n, (2n ** 256n) * 1n]);
        console.log(st.size, st.has(0n), st.has(0), st.has(2n ** 256n), st.has(2n ** 256n + 1n));
        "#,
    );
}

#[test]
fn bigint_gc_reclaims_dead_bigints() {
    let mut vm = Vm::new();
    vm.capture_output = true;
    vm.jit_enabled = false;
    vm.eval(
        r#"
        let survivor = (1n << 512n) + 9876543210123456789n;
        function churn() {
          let acc = 1n;
          for (let i = 0; i < 4000; i++) {
            acc = (acc * 3n + 1n) & ((1n << 512n) - 1n);
          }
          return acc;
        }
        churn();
        churn();
        globalThis.__survivor = survivor;
        "#,
    )
    .expect("GC BigInt churn eval failed");

    let before_free = vm.heap.free_bigints.len();
    let total_slots = vm.heap.bigints.len();
    let _stats = vm.collect_garbage();
    let after_free = vm.heap.free_bigints.len();

    assert!(
        after_free > before_free || after_free > 100,
        "expected GC to reclaim dead BigInt slots (total={total_slots}, before_free={before_free}, after_free={after_free})"
    );

    // Ensure survivor survived GC completely intact
    vm.eval(
        r#"
        const expected = (1n << 512n) + 9876543210123456789n;
        if (globalThis.__survivor !== expected) {
          throw new Error("GC corrupted live BigInt!");
        }
        console.log(globalThis.__survivor.toString(16));
        "#,
    )
    .expect("post-GC BigInt verification failed");
    assert_eq!(vm.output_lines.len(), 1);
    assert!(vm.output_lines[0].starts_with("1000000000000000000"));
}

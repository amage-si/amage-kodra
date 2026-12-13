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
fn parity_numeric_nan_signed_zero_and_object_is() {
    assert_v8_parity(
        "numeric_nan_signed_zero_object_is",
        r#"
        function checkZerosAndNaN(z) {
          const negZero = -z;
          const posZero = +z;
          return [
            NaN === NaN,
            NaN !== NaN,
            NaN == NaN,
            Object.is(NaN, NaN),
            Object.is(0 / 0, NaN),
            Object.is(negZero, posZero),
            Object.is(negZero, -0),
            Object.is(posZero, 0),
            negZero === posZero,
            1 / negZero,
            1 / posZero,
            String(negZero),
            Object.is(42, 42),
            Object.is("a", "a"),
            Object.is(null, undefined),
          ].join(",");
        }
        for (let i = 0; i < 4; i++) {
          console.log(checkZerosAndNaN(0));
        }
        "#,
    );
}

#[test]
fn parity_numeric_exponentiation_overflow_and_bitwise_shifts() {
    assert_v8_parity(
        "numeric_exp_overflow_bitwise",
        r#"
        function compute(a, b) {
          return [
            2 ** 10,
            2 ** 0,
            (-2) ** 3,
            2 ** 3 ** 2,
            2147483647 + 1,
            -2147483648 - 1,
            100000 * 100000,
            1 << 32,
            1 << 33,
            (1 << 32) === 1,
            (-1) >> 32,
            (-1) >>> 0,
            (-1) >>> 32,
            (-5) >>> 0,
            (a << b) | 0,
            ~a,
            0xffffffff | 0,
          ].join(",");
        }
        for (let i = 0; i < 4; i++) {
          console.log(compute(7 + i, 33 + i));
        }
        "#,
    );
}

#[test]
fn parity_math_imul_clz32_and_number_predicates() {
    assert_v8_parity(
        "math_imul_clz32_predicates",
        r#"
        function runMath(x, y) {
          return [
            Math.imul(x, y),
            Math.imul(0xffffffff, 5),
            Math.imul(0xfffffffe, 5),
            Math.imul(0x7fffffff, 2),
            Math.clz32(0),
            Math.clz32(1),
            Math.clz32(1000),
            Math.clz32(-1),
            Math.clz32(0x80000000),
            Math.clz32(x),
            Number.isNaN(NaN),
            Number.isNaN("NaN"),
            isNaN("abc"),
            Number.isFinite(123.4),
            Number.isFinite(Infinity),
            Number.isFinite("123"),
            Number.isInteger(4.0),
            Number.isInteger(4.5),
            Number.isSafeInteger(9007199254740991),
            Number.isSafeInteger(9007199254740992),
          ].join(",");
        }
        for (let i = 0; i < 4; i++) {
          console.log(runMath(123456 + i * 1000, 789012 + i));
        }
        "#,
    );
}

#[test]
fn parity_parse_int_radices_and_parse_float() {
    assert_v8_parity(
        "parse_int_parse_float",
        r#"
        function testParsing() {
          return [
            parseInt("42"),
            parseInt("  -42px", 10),
            parseInt("ff", 16),
            parseInt("0xff"),
            parseInt("0X10"),
            parseInt("0x10", 16),
            parseInt("101010", 2),
            parseInt("77", 8),
            parseInt("08"),
            parseInt("z", 36),
            parseInt("10", 36),
            Number.isNaN(parseInt("abc", 10)),
            Number.isNaN(parseInt("123", 1)),
            Number.isNaN(parseInt("123", 37)),
            Number.isNaN(parseInt("")),
            parseFloat("3.14159"),
            parseFloat("  -0.5e2xyz"),
            parseFloat(".25"),
            parseFloat("1e3"),
            parseFloat("Infinity"),
            parseFloat("-Infinity"),
            Number.isNaN(parseFloat("abc")),
            Number.isNaN(parseFloat("")),
          ].join(",");
        }
        for (let i = 0; i < 4; i++) {
          console.log(testParsing());
        }
        "#,
    );
}

#[test]
fn parity_string_coercion_escapes_unicode_and_nested_templates() {
    assert_v8_parity(
        "string_coercion_escapes_templates",
        r#"
        function formatCase(n, label) {
          const coerced = [
            "" + 1 + 2,
            1 + 2 + "",
            "10" - 3,
            "6" * "7",
            String(null),
            String(undefined),
            String(true),
            String(false),
            String(NaN),
          ].join("|");
          const esc = "a\tb\nc\\d\"e'f\x41\u0042\u00e9";
          const nested = `outer[${n}:${`inner(${label.toUpperCase()}=${n * 2})`}]`;
          return coerced + " :: " + esc.length + ":" + esc.charCodeAt(esc.length - 1) + " :: " + nested;
        }
        for (let i = 0; i < 4; i++) {
          console.log(formatCase(i + 1, "kodra"));
        }
        "#,
    );
}

#[test]
fn parity_string_pad_slice_split_replace() {
    assert_v8_parity(
        "string_methods_edge_cases",
        r#"
        function runStrings() {
          const s = "abcdefg";
          return [
            "7".padStart(4, "0"),
            "7".padStart(4),
            "7".padStart(5, "xy"),
            "hello".padStart(3, "0"),
            "7".padEnd(4, "0"),
            "7".padEnd(5, "ab"),
            "hello".padEnd(2, "z"),
            s.slice(2, 5),
            s.slice(-3),
            s.slice(-5, -1),
            s.slice(4, 2),
            "a,b,c,d".split(",", 2).join("|"),
            "a,b,c,d".split(",", 0).length,
            "a,b,c".split(",", 10).join("|"),
            "abc".split("", 2).join("|"),
            "foo bar foo baz foo".replace("foo", "X"),
            "foo bar foo baz foo".replaceAll("foo", "X"),
            "banana".indexOf("na"),
            "banana".lastIndexOf("na"),
            "kodra".startsWith("dr", 2),
            "kodra".endsWith("dr", 4),
          ].join(";");
        }
        for (let i = 0; i < 4; i++) {
          console.log(runStrings());
        }
        "#,
    );
}

#[test]
fn parity_var_hoisting_and_mutual_recursion() {
    assert_v8_parity(
        "hoisting_and_mutual_recursion",
        r#"
        console.log(hoistedAdd(3, 4));
        function hoistedAdd(a, b) {
          const before = x;
          if (false) {
            var x = 99;
          }
          var y = a + b;
          return String(before) + ":" + y;
        }

        function isEven(n) {
          if (n === 0) return true;
          return isOdd(n - 1);
        }
        function isOdd(n) {
          if (n === 0) return false;
          return isEven(n - 1);
        }

        const out = [];
        for (let i = 0; i < 8; i++) {
          out.push(isEven(i) + "/" + isOdd(i));
        }
        console.log(out.join(","));
        console.log(hoistedAdd(10, 20));
        "#,
    );
}

#[test]
fn parity_block_scoping_shadowing_and_for_loop_bindings() {
    assert_v8_parity(
        "block_scoping_and_for_loops",
        r#"
        function testScoping(x) {
          const log = [x];
          {
            let x = "inner1";
            log.push(x);
            {
              const x = "inner2";
              log.push(x);
            }
            log.push(x);
          }
          log.push(x);

          const letFns = [];
          for (let i = 0; i < 5; i++) {
            letFns.push(() => i * 10);
          }
          const varFns = [];
          for (var j = 0; j < 5; j++) {
            varFns.push(() => j * 10);
          }
          log.push(letFns.map(f => f()).join("-"));
          log.push(varFns.map(f => f()).join("-"));
          return log.join("|");
        }
        for (let k = 0; k < 4; k++) {
          console.log(testScoping("param" + k));
        }
        "#,
    );
}

#[test]
fn parity_three_level_closures_shared_upvalues() {
    assert_v8_parity(
        "three_level_closures",
        r#"
        function level1(seed) {
          let shared1 = seed;
          function level2(step) {
            let shared2 = step;
            function inc(delta) {
              shared1 += delta;
              shared2 += delta * 2;
              return shared1 + ":" + shared2;
            }
            function read() {
              return shared1 + "/" + shared2;
            }
            return { inc, read, bumpStep: (v) => { shared2 += v; } };
          }
          return {
            make: level2,
            peek1: () => shared1,
            add1: (v) => { shared1 += v; },
          };
        }

        const a = level1(10);
        const a1 = a.make(1);
        const a2 = a.make(100);
        const b = level1(500);
        const b1 = b.make(5);

        console.log(a1.inc(3), a2.inc(4), a.peek1());
        a.add1(10);
        a1.bumpStep(7);
        console.log(a1.read(), a2.read(), b1.inc(2), b.peek1());
        "#,
    );
}

#[test]
fn parity_function_call_apply_bind_partial() {
    assert_v8_parity(
        "function_call_apply_bind",
        r#"
        function compute(a, b, c) {
          return this.tag + ":" + (this.base + a * 100 + b * 10 + c);
        }
        const ctx1 = { tag: "C1", base: 1000 };
        const ctx2 = { tag: "C2", base: 2000 };

        console.log(compute.call(ctx1, 1, 2, 3));
        console.log(compute.apply(ctx2, [4, 5, 6]));

        const boundFull = compute.bind(ctx1);
        const boundPartial = compute.bind(ctx1, 7);
        const boundTwo = compute.bind(ctx2, 2, 3);
        const doubleBound = boundPartial.bind(ctx2, 8);

        console.log(boundFull(1, 1, 1));
        console.log(boundPartial(8, 9));
        console.log(boundTwo(4));
        console.log(doubleBound(5));

        const obj = {
          prefix: "item",
          format(x, y) { return this.prefix + "-" + x + "-" + y; }
        };
        const borrowed = obj.format;
        console.log(borrowed.call({ prefix: "other" }, "A", "B"));
        console.log(borrowed.apply({ prefix: "arr" }, ["C", "D"]));
        "#,
    );
}

#[test]
fn parity_object_property_order_delete_and_spread() {
    assert_v8_parity(
        "object_order_delete_spread",
        r#"
        const o = { b: 1, "2": "two", a: 2, "0": "zero", "10": "ten", c: 3 };
        console.log(Object.keys(o).join(","));

        delete o.a;
        o.a = 99;
        delete o["2"];
        o["1"] = "one";
        console.log(Object.keys(o).join(","));
        console.log(Object.values(o).join(","));

        const base = { x: 1, y: 2, z: 3 };
        const merged = { ...base, y: 20, w: 4, ...{ x: 10, q: 5 } };
        console.log(Object.keys(merged).join(","), Object.values(merged).join(","));
        "#,
    );
}

#[test]
fn parity_object_computed_keys_and_getters_setters() {
    assert_v8_parity(
        "object_computed_and_accessors",
        r#"
        const k1 = "alpha";
        const k2 = "be" + "ta";
        const obj = {
          [k1]: 10,
          [k2]: 20,
          [1 + 2]: "three",
        };
        console.log(obj.alpha, obj.beta, obj[3], Object.keys(obj).join(","));

        let writes = 0;
        const person = {
          first: "Ada",
          last: "Lovelace",
          get fullName() {
            return this.first + " " + this.last;
          },
          set fullName(v) {
            writes++;
            const parts = v.split(" ");
            this.first = parts[0];
            this.last = parts[1];
          },
        };
        console.log(person.fullName);
        person.fullName = "Grace Hopper";
        console.log(person.first, person.last, person.fullName, writes);
        "#,
    );
}

#[test]
fn parity_object_create_prototype_chain_in_and_for_in() {
    assert_v8_parity(
        "object_create_proto_in_for_in",
        r#"
        const grand = { g: 1, shared: "grand" };
        const parent = Object.create(grand);
        parent.p = 2;
        parent.shared = "parent";
        const child = Object.create(parent);
        child.c = 3;

        console.log(child.c, child.p, child.g, child.shared);
        child.shared = "child";
        console.log(child.shared);
        delete child.shared;
        console.log(child.shared);

        console.log("c" in child, "p" in child, "g" in child, "missing" in child);

        const keys = [];
        for (const k in child) {
          keys.push(k);
        }
        console.log(keys.join(","));
        console.log(Object.keys(child).join(","));
        "#,
    );
}

#[test]
fn parity_object_entries_from_entries_and_assign() {
    assert_v8_parity(
        "object_entries_from_entries_assign",
        r#"
        const src = { a: 1, b: 2, c: 3 };
        const entries = Object.entries(src);
        console.log(entries.map(([k, v]) => k + "=" + v).join(","));

        const doubled = Object.fromEntries(entries.map(([k, v]) => [k.toUpperCase(), v * 10]));
        console.log(JSON.stringify(doubled));

        const target = { a: 1, b: 2 };
        const returned = Object.assign(target, { b: 20, c: 30 }, { c: 300, d: 400 });
        console.log(returned === target, JSON.stringify(target));
        "#,
    );
}

#[test]
fn parity_class_multilevel_inheritance_and_instanceof() {
    assert_v8_parity(
        "class_multilevel_inheritance",
        r#"
        class A {
          constructor(x) {
            this.x = x;
          }
          describe() {
            return "A(" + this.x + ")";
          }
        }
        class B extends A {
          constructor(x, y) {
            super(x);
            this.y = y;
          }
          describe() {
            return super.describe() + "->B(" + this.y + ")";
          }
        }
        class C extends B {
          constructor(x, y, z) {
            super(x, y);
            this.z = z;
          }
          describe() {
            return super.describe() + "->C(" + this.z + ")";
          }
        }

        const a = new A(1);
        const b = new B(2, 3);
        const c = new C(4, 5, 6);

        console.log(a.describe());
        console.log(b.describe());
        console.log(c.describe());
        console.log(
          c instanceof C,
          c instanceof B,
          c instanceof A,
          b instanceof C,
          b instanceof B,
          b instanceof A,
          a instanceof B,
          ({}) instanceof A
        );
        "#,
    );
}

#[test]
fn parity_class_static_fields_instance_initializers_and_accessors() {
    assert_v8_parity(
        "class_static_fields_accessors",
        r##"
        class Counter {
          static prefix = "cnt";
          static created = 0;
          value = 10;
          tag = Counter.prefix + "#" + (++Counter.created);

          constructor(delta) {
            this.value += delta;
          }

          get doubled() {
            return this.value * 2;
          }

          set doubled(v) {
            this.value = v / 2;
          }

          static combine(a, b) {
            return a.value + b.value;
          }
        }

        class SubCounter extends Counter {
          extra = 5;
          constructor(delta) {
            super(delta);
            this.value += this.extra;
          }
        }

        const c1 = new Counter(3);
        const c2 = new SubCounter(7);
        console.log(c1.tag, c1.value, c1.doubled);
        c1.doubled = 100;
        console.log(c1.value, c1.doubled);
        console.log(c2.tag, c2.value, c2.doubled);
        console.log(Counter.combine(c1, c2), SubCounter.combine(c1, c2), Counter.created);
        "##,
    );
}

#[test]
fn parity_destructuring_nested_and_lazy_defaults() {
    assert_v8_parity(
        "destructuring_nested_lazy_defaults",
        r#"
        let evalCount = 0;
        function def(tag, val) {
          evalCount++;
          return tag + ":" + val;
        }

        const payload = {
          user: {
            name: "Ian",
            nick: null,
            scores: [10, undefined, null, 0, false, ""],
          },
          role: undefined,
        };

        const {
          user: {
            name = def("name", "anon"),
            nick = def("nick", "none"),
            scores: [
              s0 = def("s0", -1),
              s1 = def("s1", 99),
              s2 = def("s2", 88),
              s3 = def("s3", 77),
              s4 = def("s4", true),
              s5 = def("s5", "empty"),
            ],
          },
          role = def("role", "member"),
          missing: { nestedVal = def("mv", 42) } = {},
        } = payload;

        console.log(name, String(nick), s0, s1, String(s2), s3, s4, JSON.stringify(s5), role, nestedVal, evalCount);
        "#,
    );
}

#[test]
fn parity_destructuring_rest_params_and_for_of() {
    assert_v8_parity(
        "destructuring_rest_params_for_of",
        r#"
        const { a, b, ...objRest } = { a: 1, b: 2, c: 3, d: 4 };
        const [first, second, ...arrRest] = [10, 20, 30, 40, 50];
        console.log(a, b, JSON.stringify(objRest), first, second, arrRest.join(","));

        function formatUser({ id, name = "unknown", meta: { tier = 1 } = {} } = {}) {
          return id + ":" + name + ":T" + tier;
        }
        function sumPair([x = 1, y = 2]) {
          return x + y;
        }
        console.log(
          formatUser({ id: 7, name: "Ana", meta: { tier: 3 } }),
          formatUser({ id: 8 }),
          formatUser(),
          sumPair([10, 20]),
          sumPair([10]),
          sumPair([])
        );

        const rows = [
          ["k1", { v: 10, w: 2 }],
          ["k2", { v: 20 }],
          ["k3", { v: 30, w: 5 }],
        ];
        const parts = [];
        for (const [key, { v, w = 1 }] of rows) {
          parts.push(key + "=" + (v * w));
        }
        console.log(parts.join("|"));
        "#,
    );
}

#[test]
fn parity_optional_chaining_short_circuit_side_effects() {
    assert_v8_parity(
        "optional_chaining_short_circuit",
        r#"
        let hits = 0;
        function bump(val) {
          hits++;
          return val;
        }

        const n = null;
        const u = undefined;
        const ok = {
          arr: [10, 20, 30],
          fn(x) { return x * 3; },
          deep: { val: 42 },
        };

        const r1 = n?.a;
        const r2 = n?.[bump(0)];
        const r3 = n?.(bump(1));
        const r4 = u?.deep.val;
        const r5 = n?.arr[bump(2)];
        const r6 = ok.missing?.(bump(3));
        const hitsAfterShortCircuit = hits;

        const r7 = ok?.arr?.[bump(1)];
        const r8 = ok?.fn?.(bump(7));
        const r9 = ok?.deep?.val;
        const hitsAfterEval = hits;

        console.log(
          String(r1), String(r2), String(r3), String(r4), String(r5), String(r6),
          hitsAfterShortCircuit,
          r7, r8, r9,
          hitsAfterEval
        );
        "#,
    );
}

#[test]
fn parity_logical_assignment_short_circuit() {
    assert_v8_parity(
        "logical_assignment_short_circuit",
        r#"
        let calls = 0;
        function rhs(v) {
          calls++;
          return v;
        }

        let a = 0;
        a ||= rhs(10);
        let b = 5;
        b ||= rhs(20);

        let c = 0;
        c &&= rhs(30);
        let d = 5;
        d &&= rhs(40);

        let e = 0;
        e ??= rhs(50);
        let f = "";
        f ??= rhs(60);
        let g = false;
        g ??= rhs(70);
        let h = null;
        h ??= rhs(80);
        let i = undefined;
        i ??= rhs(90);

        const box = { x: null, y: 0, z: 3 };
        box.x ??= rhs(100);
        box.y ??= rhs(200);
        box.y ||= rhs(300);
        box.z &&= rhs(400);

        console.log(a, b, c, d, e, JSON.stringify(f), g, h, i, box.x, box.y, box.z, calls);
        "#,
    );
}

#[test]
fn parity_try_catch_finally_multiframe_and_no_catch() {
    assert_v8_parity(
        "try_catch_finally_multiframe",
        r#"
        const trace = [];

        function inner(shouldThrow) {
          trace.push("inner-enter");
          try {
            if (shouldThrow) throw new Error("deep-boom");
            return "ok";
          } finally {
            trace.push("inner-finally");
          }
        }

        function middle(shouldThrow) {
          trace.push("middle-enter");
          try {
            return inner(shouldThrow);
          } finally {
            trace.push("middle-finally");
          }
        }

        function outer(shouldThrow) {
          try {
            const v = middle(shouldThrow);
            trace.push("outer-val:" + v);
          } catch (e) {
            trace.push("outer-catch:" + e.message);
          } finally {
            trace.push("outer-finally");
          }
        }

        outer(false);
        outer(true);

        function returnInTry() {
          try {
            trace.push("ret-try");
            return 77;
          } finally {
            trace.push("ret-finally");
          }
        }
        trace.push("ret=" + returnInTry());
        console.log(trace.join("|"));
        "#,
    );
}

#[test]
fn parity_array_sort_stability_splice_and_reduce() {
    assert_v8_parity(
        "array_sort_splice_reduce",
        r#"
        // ES2019 sort stability check: equal keys preserve insertion order
        const items = [];
        for (let i = 0; i < 20; i++) {
          items.push({ k: i % 4, id: i });
        }
        items.sort((a, b) => a.k - b.k);
        console.log(items.map(x => x.k + ":" + x.id).join(","));

        // splice with negative index, deletion, and insertion
        const arr = [10, 20, 30, 40, 50];
        const rem1 = arr.splice(-2, 1, 35, 36);
        const rem2 = arr.splice(1, 0, 15);
        console.log(rem1.join(","), rem2.length, arr.join(","));

        // reduce without initial value vs with initial value, plus reduceRight
        const steps = [];
        const sumNoInit = [10, 20, 30, 40].reduce((acc, v, idx) => {
          steps.push(idx + ":" + acc + "+" + v);
          return acc + v;
        });
        const concatRight = ["a", "b", "c", "d"].reduceRight((acc, v) => acc + v);
        console.log(sumNoInit, steps.join("|"), concatRight);
        "#,
    );
}

#[test]
fn parity_array_flat_flatmap_find_some_every() {
    assert_v8_parity(
        "array_flat_find_some_every",
        r#"
        console.log([1, [2, [3, [4]]]].flat().length, [1, [2, 3], [4, [5]]].flat(2).join(","));
        console.log([1, 2, 3].flatMap(x => [x, x * 10]).join(","));

        const nums = [4, 7, 12, 15, 20];
        console.log(
          nums.find(x => x > 10),
          nums.findIndex(x => x > 10),
          String(nums.find(x => x > 99)),
          nums.findIndex(x => x > 99)
        );

        let someChecks = 0;
        const hasBig = nums.some(x => { someChecks++; return x > 10; });
        let everyChecks = 0;
        const allSmall = nums.every(x => { everyChecks++; return x < 10; });
        console.log(hasBig, someChecks, allSmall, everyChecks);
        "#,
    );
}

#[test]
fn parity_array_from_variants() {
    assert_v8_parity(
        "array_from_variants",
        r#"
        const fromLike = Array.from({ length: 4, 0: "a", 2: "c" }, (v, i) => i + ":" + String(v));
        const fromStr = Array.from("kodra");
        const fromSet = Array.from(new Set([3, 1, 2, 1]));
        const fromMap = Array.from(new Map([["x", 10], ["y", 20]]), ([k, v]) => k + "=" + v);
        console.log(fromLike.join("|"));
        console.log(fromStr.join("-"));
        console.log(fromSet.join(","));
        console.log(fromMap.join(","));
        "#,
    );
}

#[test]
fn parity_map_same_value_zero_order_and_iteration() {
    assert_v8_parity(
        "map_same_value_zero_and_order",
        r#"
        const m = new Map();
        const objA = { id: 1 };
        const objB = { id: 1 };

        m.set("first", 1);
        m.set(NaN, "nan1");
        m.set(NaN, "nan2");
        m.set(-0, "zero1");
        m.set(+0, "zero2");
        m.set(objA, "objA");
        m.set(objB, "objB");

        // Delete and re-insert "first" -> moves to end
        m.delete("first");
        m.set("first", 99);

        const keys = [];
        for (const k of m.keys()) {
          if (k === 0) keys.push(Object.is(k, +0) ? "+0" : "-0");
          else if (typeof k === "object") keys.push("obj" + (k === objA ? "A" : "B"));
          else keys.push(String(k));
        }

        const vals = [];
        for (const v of m.values()) vals.push(String(v));

        const entries = [];
        for (const [k, v] of m.entries()) {
          const ks = typeof k === "object" ? (k === objA ? "objA" : "objB") : String(k);
          entries.push(ks + "=" + v);
        }

        const fe = [];
        m.forEach((v, k) => {
          const ks = typeof k === "object" ? (k === objA ? "objA" : "objB") : String(k);
          fe.push(ks + ":" + v);
        });

        console.log(m.size, m.get(NaN), m.get(0), m.get(-0), m.has(objA), m.has({ id: 1 }));
        console.log(keys.join(","));
        console.log(vals.join(","));
        console.log(entries.join(","));
        console.log(fe.join(","));
        "#,
    );
}

#[test]
fn parity_set_same_value_zero_order_and_iteration() {
    assert_v8_parity(
        "set_same_value_zero_and_order",
        r#"
        const s = new Set(["a", NaN, -0, "b"]);
        s.add(NaN);
        s.add(+0);
        s.delete("a");
        s.add("a");

        const vals = [];
        for (const v of s) {
          if (v === 0) vals.push(Object.is(v, +0) ? "+0" : "-0");
          else vals.push(String(v));
        }

        const entries = [];
        for (const [k, v] of s.entries()) {
          entries.push(String(k) + "=" + String(v));
        }

        const fe = [];
        s.forEach(v => fe.push(String(v)));

        console.log(s.size, s.has(NaN), s.has(+0), s.has(-0));
        console.log(vals.join(","));
        console.log(entries.join(","));
        console.log(fe.join(","));
        s.clear();
        console.log(s.size);
        "#,
    );
}

#[test]
fn parity_date_timestamps_iso_and_utc_parts() {
    assert_v8_parity(
        "date_timestamps_and_iso",
        r#"
        const d1 = new Date(1700000000000);
        const d0 = new Date(0);
        const dIso = new Date("2024-06-15T12:34:56.789Z");

        console.log(d1.toISOString(), d1.getTime());
        console.log(d0.toISOString(), d0.getTime());
        console.log(
          dIso.toISOString(),
          dIso.getTime(),
          dIso.getUTCFullYear(),
          dIso.getUTCMonth(),
          dIso.getUTCDate(),
          dIso.getUTCHours(),
          dIso.getUTCMinutes(),
          dIso.getUTCSeconds(),
          dIso.getUTCMilliseconds()
        );
        console.log(Date.parse("2023-11-14T22:13:20.000Z"));
        "#,
    );
}

#[test]
fn parity_json_parse_and_stringify_edge_cases() {
    assert_v8_parity(
        "json_parse_stringify_edge_cases",
        r#"
        const parsed = JSON.parse('{"u":"\\u0041\\u00e9","esc":"line1\\n\\t\\"q\\"\\\\end","num":-1.25e-2,"arr":[1,true,false,null]}');
        console.log(parsed.u, parsed.esc.length, parsed.num, parsed.arr.join("|"));

        const payload = {
          keep: 1,
          undefProp: undefined,
          fnProp: () => 42,
          arr: [1, undefined, () => {}, NaN, Infinity, -Infinity, -0, null],
          nan: NaN,
          inf: Infinity,
          ninf: -Infinity,
          negZero: -0,
          when: new Date(1700000000000),
          custom: { x: 7, toJSON() { return { wrapped: this.x * 2 }; } },
        };
        const s = JSON.stringify(payload);
        console.log(s);
        console.log(JSON.stringify({ a: 1, b: [2, 3] }, null, 2));
        "#,
    );
}

#[test]
fn parity_promise_chaining_all_and_async_await_errors() {
    assert_v8_parity(
        "promise_chaining_all_async_await",
        r#"
        Promise.resolve(5)
          .then(x => x * 2)
          .then(x => { throw new Error("fail-" + x); })
          .catch(e => "recovered:" + e.message)
          .then(msg => console.log("chain=" + msg));

        Promise.all([
          Promise.resolve("p1"),
          Promise.resolve(42),
          Promise.resolve(true),
        ]).then(vals => console.log("all=" + vals.join(",")));

        async function mayFail(flag) {
          const base = await Promise.resolve(10);
          if (flag) {
            throw new TypeError("async-bad-" + base);
          }
          return base + 5;
        }

        async function runner() {
          const log = [];
          try {
            log.push("ok:" + (await mayFail(false)));
            await mayFail(true);
            log.push("unreachable");
          } catch (e) {
            log.push("caught:" + e.name + ":" + e.message);
          } finally {
            log.push("done");
          }
          console.log("async=" + log.join("|"));
        }

        runner();
        "#,
    );
}

#[test]
fn parity_convex_json_to_convex_recursive_validator() {
    assert_v8_parity(
        "convex_json_to_convex_validator",
        r#"
        function isSpecialInt(obj) {
          return obj !== null && typeof obj === "object" && !Array.isArray(obj) && typeof obj.$integer === "string";
        }

        function jsonToConvex(value, path) {
          if (value === null) return null;
          const t = typeof value;
          if (t === "boolean" || t === "string") return value;
          if (t === "number") {
            if (!Number.isFinite(value)) {
              throw new Error("Non-finite number at " + path);
            }
            return value;
          }
          if (Array.isArray(value)) {
            const out = [];
            for (let i = 0; i < value.length; i++) {
              out.push(jsonToConvex(value[i], path + "[" + i + "]"));
            }
            return out;
          }
          if (t === "object") {
            const keys = Object.keys(value);
            if (keys.length === 1 && keys[0] === "$float") {
              const tag = value.$float;
              if (tag === "NaN") return NaN;
              if (tag === "Infinity") return Infinity;
              if (tag === "-Infinity") return -Infinity;
              if (tag === "-0") return -0;
              throw new Error("Bad $float tag at " + path);
            }
            if (isSpecialInt(value)) {
              return parseInt(value.$integer, 10);
            }
            const out = {};
            const sorted = keys.slice().sort();
            for (let i = 0; i < sorted.length; i++) {
              const k = sorted[i];
              if (k.startsWith("$")) {
                throw new Error("Reserved field " + k + " at " + path);
              }
              const v = value[k];
              if (v !== undefined) {
                out[k] = jsonToConvex(v, path + "." + k);
              }
            }
            return out;
          }
          throw new Error("Unsupported type " + t + " at " + path);
        }

        const rawDocs = [
          {
            _id: "jd70001",
            _creationTime: 1700000000123.5,
            active: true,
            count: { $integer: "42" },
            tags: ["billing", "vip", null],
            meta: { z: 1, a: { nested: [10, 20, { k: "v" }] }, ignored: undefined },
          },
          {
            _id: "jd70002",
            metrics: { score: { $float: "Infinity" }, zero: { $float: "-0" } },
            items: [{ sku: "A1", qty: 3 }, { sku: "B2", qty: 1 }],
          },
        ];

        for (let round = 0; round < 4; round++) {
          const d0 = jsonToConvex(rawDocs[0], "$");
          const d1 = jsonToConvex(rawDocs[1], "$");
          if (round === 0 || round === 3) {
            console.log(JSON.stringify(d0));
            console.log(d1.metrics.score, Object.is(d1.metrics.zero, -0), d1.items.length);
          }
        }

        try {
          jsonToConvex({ ok: { $bad: 1 } }, "$");
          console.log("no-error");
        } catch (e) {
          console.log("err=" + e.message);
        }
        "#,
    );
}

#[test]
fn parity_polymorphic_shapes_and_class_dispatch() {
    assert_v8_parity(
        "polymorphic_shapes_class_dispatch",
        r#"
        class PaymentEvent {
          constructor(id, tenantId, amount, fee, meta) {
            this.id = id;
            this.kind = 1;
            this.tenantId = tenantId;
            this.amount = amount;
            this.fee = fee;
            this.meta = meta;
          }
          score(w) { return (this.amount - this.fee) * w + (this.tenantId % 7); }
        }
        class RefundEvent {
          constructor(id, tenantId, amount, fee, meta) {
            this.tenantId = tenantId;
            this.id = id;
            this.fee = fee;
            this.amount = amount;
            this.kind = 2;
            this.meta = meta;
          }
          score(w) { return -(this.amount + this.fee) * w; }
        }
        class UsageEvent {
          constructor(id, tenantId, units, price, meta) {
            this.units = units;
            this.price = price;
            this.amount = units * price;
            this.id = id;
            this.kind = 3;
            this.tenantId = tenantId;
            this.meta = meta;
          }
          score(w) { return this.amount * w + this.units * 0.5; }
        }

        const events = [];
        for (let i = 0; i < 60; i++) {
          if (i % 3 === 0) events.push(new PaymentEvent(i, i % 11, 100 + i, 2.5, { source: 1, priority: i % 4 }));
          else if (i % 3 === 1) events.push(new RefundEvent(i, i % 11, 30 + i, 1.5, { priority: i % 4, extra: true, source: 2 }));
          else events.push(new UsageEvent(i, i % 11, 5 + (i % 9), 1.25, { region: 3, source: 3, priority: i % 4 }));
        }

        function aggregate(list) {
          let sumAmt = 0, sumScore = 0, sumMeta = 0;
          for (let i = 0; i < list.length; i++) {
            const e = list[i];
            sumAmt += e.amount;
            sumScore += e.score(1.1);
            sumMeta += e.meta.priority + e.meta.source;
          }
          return [Math.round(sumAmt), Math.round(sumScore), sumMeta].join(",");
        }

        for (let pass = 0; pass < 5; pass++) {
          console.log(aggregate(events));
        }
        "#,
    );
}

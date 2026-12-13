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
    vm.eval(src).unwrap_or_else(|e| panic!("kodra(jit={use_jit}) failed: {e}\nsource:\n{src}"));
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
    String::from_utf8_lossy(&out.stdout).trim_end_matches('\n').to_owned()
}

fn assert_v8_parity(name: &str, src: &str) {
    let v8 = run_node(src);
    let interp = run_kodra(src, false);
    let jit = run_kodra(src, true);
    assert_eq!(interp, v8, "[{name}] Kodra interpreter diverged from V8");
    assert_eq!(jit, v8, "[{name}] Kodra JIT diverged from V8");
}

#[test]
fn parity_arithmetic_and_overflow() {
    assert_v8_parity(
        "arithmetic",
        r#"
        function calc(a, b) {
          return [
            a + b, a - b, a * b, a / b, a % b,
            a & b, a | b, a ^ b, a << 2, a >> 1, (-1) >>> 1, ~a,
            2147483647 + 1, -2147483648 - 1, 100000 * 100000
          ].join(",");
        }
        console.log(calc(17, 5));
        console.log(calc(17, 5));
        console.log(calc(-42, 7));
        console.log(typeof undeclaredThing, typeof null, typeof (() => {}), typeof 42, typeof "hi");
        "#,
    );
}

#[test]
fn parity_control_flow_and_loops() {
    assert_v8_parity(
        "control_flow",
        r#"
        function sumOdd(n) {
          let s = 0;
          for (let i = 0; i < n; i++) {
            if (i % 2 === 0) continue;
            if (i > 25) break;
            s += i;
          }
          return s;
        }
        function switchTest(x) {
          let r = "";
          switch (x) {
            case 1: r += "one"; break;
            case 2:
            case 3: r += "two_or_three"; break;
            default: r += "other";
          }
          return r;
        }
        function labelBreak() {
          let count = 0;
          outer: for (let i = 0; i < 5; i++) {
            for (let j = 0; j < 5; j++) {
              if (i === 2 && j === 3) break outer;
              count++;
            }
          }
          return count;
        }
        console.log(sumOdd(100), sumOdd(100));
        console.log(switchTest(1), switchTest(2), switchTest(3), switchTest(9));
        console.log(labelBreak());
        let w = 0, acc = 0;
        do { acc += w; w++; } while (w < 5);
        console.log(acc);
        "#,
    );
}

#[test]
fn parity_closures_and_recursion() {
    assert_v8_parity(
        "closures_recursion",
        r#"
        function makeCounter(start) {
          let n = start;
          return () => ++n;
        }
        const c1 = makeCounter(10);
        const c2 = makeCounter(100);
        console.log(c1(), c1(), c2(), c1());

        function fib(n) {
          if (n < 2) return n;
          return fib(n - 1) + fib(n - 2);
        }
        console.log(fib(10), fib(15), fib(20));

        function sumRest(first, ...rest) {
          return rest.reduce((a, b) => a + b, first);
        }
        console.log(sumRest(10, 1, 2, 3, 4));

        function withDef(a, b = 5, c = a * 2) {
          return a + b + c;
        }
        console.log(withDef(3), withDef(3, 10), withDef(3, undefined, 100));
        "#,
    );
}

#[test]
fn parity_objects_shapes_classes_and_destructuring() {
    assert_v8_parity(
        "objects_classes",
        r#"
        class Animal {
          constructor(name) { this.name = name; }
          speak() { return this.name + " makes a noise"; }
        }
        class Dog extends Animal {
          constructor(name, breed) {
            super(name);
            this.name = name;
            this.breed = breed;
          }
          speak() { return this.name + " (" + this.breed + ") barks"; }
        }
        const d = new Dog("Rex", "Lab");
        console.log(d.speak(), d instanceof Dog, d instanceof Animal);

        const base = { a: 1, b: 2, c: 3 };
        const copy = { ...base, b: 20, d: 4 };
        delete copy.c;
        console.log(Object.keys(copy).join(","), Object.values(copy).join(","));

        const { a, b: renamed, missing = 99 } = copy;
        const [x, , y = 50, ...tail] = [10, 20, undefined, 40, 50];
        let p = 1, q = 2;
        [p, q] = [q, p];
        console.log(a, renamed, missing, x, y, tail.join("-"), p, q);

        const nested = { user: { profile: { age: 27 } } };
        console.log(nested?.user?.profile?.age, nested?.missing?.nope ?? "fallback");
        "#,
    );
}

#[test]
fn parity_arrays_strings_and_json() {
    assert_v8_parity(
        "arrays_strings_json",
        r#"
        const nums = [5, 2, 9, 1, 7, 3];
        const evensSq = nums.filter(x => x % 2 === 1).map(x => x * x).sort((a, b) => a - b);
        console.log(evensSq.join(","));
        console.log(nums.reduce((a, b) => a + b, 0), nums.includes(9), nums.indexOf(7), nums.at(-1));
        console.log([[1, 2], [3, [4, 5]]].flat(2).join(","));

        const s = "  Hello, Kodra Engine!  ";
        console.log(s.trim().toLowerCase(), s.trim().toUpperCase());
        console.log("ab".repeat(3), "42".padStart(5, "0"), "a-b-c".split("-").join("/"));
        console.log((123456).toString(36), (3.14159).toFixed(2));

        const doc = {
          _id: "jd7" + (42).toString(36).padStart(10, "x"),
          ok: true,
          empty: null,
          tags: ["a", "b", "c"],
          nested: { n: 123.5, esc: "line1\n\"quoted\"" }
        };
        const raw = JSON.stringify(doc);
        const parsed = JSON.parse(raw);
        console.log(JSON.stringify(parsed));
        "#,
    );
}

#[test]
fn parity_map_set_exceptions_and_async() {
    assert_v8_parity(
        "map_set_try_async",
        r#"
        const m = new Map([["a", 1], ["b", 2]]);
        m.set("c", 3);
        m.delete("a");
        const mOut = [];
        for (const [k, v] of m) mOut.push(k + "=" + v);
        console.log(m.size, m.has("b"), m.get("c"), mOut.join(","));

        const st = new Set([1, 2, 2, 3, 1]);
        st.add(4);
        st.delete(2);
        const sOut = [];
        for (const v of st) sOut.push(v);
        console.log(st.size, st.has(3), sOut.join(","));

        const log = [];
        try {
          log.push("try");
          throw new TypeError("boom");
        } catch (e) {
          log.push("catch:" + e.name + ":" + e.message);
        } finally {
          log.push("finally");
        }
        console.log(log.join("|"));

        async function compute(x) {
          const a = await Promise.resolve(x * 2);
          const b = await Promise.resolve(a + 10);
          return b;
        }
        compute(21).then(v => console.log("async=" + v));
        "#,
    );
}

#[test]
fn parity_convex_resumo_cobranca_and_sieve() {
    assert_v8_parity(
        "convex_workloads",
        r#"
        function resumo(faturas) {
          let pago = 0, aberto = 0, vencido = 0, qP = 0, qV = 0;
          for (let i = 0; i < faturas.length; i++) {
            const f = faturas[i];
            if (f.pago === 1) { pago += f.valor; qP++; }
            else {
              aberto += f.valor;
              if (f.vencido === 1) { vencido += f.valor + f.multa; qV++; }
            }
          }
          return [Math.round(pago), Math.round(aberto), Math.round(vencido), qP, qV].join(",");
        }
        const faturas = Array.from({ length: 500 }, (_, i) => ({
          id: i,
          clienteId: i % 50,
          valor: 100 + (i % 90) * 1.5,
          pago: i % 3 === 0 ? 1 : 0,
          vencido: i % 5 === 0 ? 1 : 0,
          multa: i % 5 === 0 ? 12.5 : 0,
        }));
        console.log(resumo(faturas));
        console.log(resumo(faturas));
        console.log(resumo(faturas));
        "#,
    );
}

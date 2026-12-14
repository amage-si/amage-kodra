use kodra_bytecode::{Chunk, CompiledProgram, Instr, Op};
use kodra_jit::CraneliftJit;
use kodra_vm::{JitBackend, Vm};

fn run_kodra_result(
    src: &str,
    use_jit: bool,
    jit_threshold: Option<u32>,
) -> (Result<String, String>, usize) {
    let mut vm = Vm::new();
    vm.capture_output = true;
    vm.jit_enabled = use_jit;
    if let Some(th) = jit_threshold {
        vm.jit_threshold = th;
    }
    if use_jit {
        vm.set_jit_backend(Box::new(CraneliftJit::new().expect("CraneliftJit init")));
    }
    let res = vm.eval(src);
    let jit_depth_after = vm.jit_depth;
    let out = match res {
        Ok(_) => Ok(vm.output_lines.join("\n")),
        Err(e) => Err(e.message),
    };
    (out, jit_depth_after)
}

/// Runs the interpreter on an 8 MiB stack (matching Linux's default process stack where
/// `MAX_CALL_DEPTH = 4096` interpreter frames fit), while JIT runs directly on the default
/// 2 MiB Rust test thread stack to prove JIT never overflows even tight thread stacks!
fn run_interp_8m(src: &str) -> Result<String, String> {
    let owned = src.to_owned();
    std::thread::Builder::new()
        .stack_size(8 * 1024 * 1024)
        .spawn(move || run_kodra_result(&owned, false, None).0)
        .expect("spawn 8MiB thread")
        .join()
        .expect("join 8MiB thread")
}

fn assert_jit_interp_parity(name: &str, src: &str) {
    let interp = run_interp_8m(src);
    let (jit, jit_depth) = run_kodra_result(src, true, None);
    assert_eq!(jit_depth, 0, "[{name}] vm.jit_depth leaked (default threshold)");
    assert_eq!(jit, interp, "[{name}] JIT diverged from interpreter");

    let (jit_eager, eager_depth) = run_kodra_result(src, true, Some(0));
    assert_eq!(eager_depth, 0, "[{name}] vm.jit_depth leaked (jit_threshold=0)");
    assert_eq!(
        jit_eager, interp,
        "[{name}] eager JIT (jit_threshold=0) diverged from interpreter"
    );
}

#[test]
fn fast_self_stack_overflow_throws_range_error_and_recovers() {
    // Exact pattern from TC39 Test262 `language/expressions/call/tco-non-eval-global.js`
    let src = r#"
        var callCount = 0;
        function f(n) {
          if (n === 0) {
            callCount += 1;
            return;
          }
          return eval(n - 1);
        }
        eval = f;
        f(100000);
    "#;
    let interp = run_interp_8m(src);
    let (jit, depth) = run_kodra_result(src, true, None);
    assert_eq!(depth, 0, "vm.jit_depth must return to 0 after stack overflow");
    assert_eq!(
        interp.as_ref().unwrap_err(),
        "RangeError: Maximum call stack size exceeded"
    );
    assert_eq!(jit, interp);

    // Caught RangeError must leave VM completely healthy for subsequent calls
    let recover_src = r#"
        var callCount = 0;
        function f(n) {
          if (n === 0) {
            callCount += 1;
            return 42;
          }
          return eval(n - 1);
        }
        eval = f;
        let caught = "";
        try {
          f(100000);
        } catch (e) {
          caught = e.name + ":" + e.message;
        }
        console.log(caught, f(25), callCount);
    "#;
    assert_jit_interp_parity("fast_self_overflow_recover", recover_src);
}

#[test]
fn pure_i32_kernel_stack_overflow_and_i32_bailout() {
    // 1. Zero-arg pure_i32 infinite self-recursion (`staging/sm/extensions/recursion.js` pattern)
    let zero_arg = r#"
        function eval() { eval(); }
        let caught = "";
        try {
          eval();
        } catch (e) {
          caught = e.name + ":" + e.message;
        }
        console.log(caught);
    "#;
    assert_jit_interp_parity("pure_i32_zero_arg_overflow", zero_arg);

    // 2. Single-arg linear & branching pure_i32 recursion overflow + valid recursion + i32 overflow bailout
    let combined = r#"
        function down(n) {
          if (n <= 0) return 0;
          return down(n - 1) + 1;
        }
        function fib(n) {
          if (n < 2) return n;
          return fib(n - 1) + fib(n - 2);
        }
        function bigSum(n) {
          if (n <= 0) return 1000000000;
          return bigSum(n - 1) + 1000000000;
        }

        // Warm up into pure_i32 kernels
        console.log("ok", down(50), fib(15), bigSum(1));
        console.log("deep_ok", down(500), fib(20));
        // Arithmetic i32 overflow (-1 bailout) must cleanly fall back to boxed f64, NOT stack overflow
        console.log("ovf_f64", bigSum(5));

        let c1 = "";
        try { down(100000); } catch (e) { c1 = e.name + ":" + e.message; }
        let c2 = "";
        try { fib(100000); } catch (e) { c2 = e.name + ":" + e.message; }
        console.log("caught", c1, "|", c2);
        // Verify kernels still return exact results after catching stack overflow
        console.log("after", down(30), fib(12));
    "#;
    assert_jit_interp_parity("pure_i32_overflow_and_bailout", combined);
}

#[test]
fn jit_fn_direct_many_params_stack_overflow() {
    // `param_count == 5 > 4` exercises `BoxedEntryMode::JitFnDirect` direct self-call path
    let src = r#"
        function sum5(n, a, b, c, d) {
          if (n <= 0) return a + b + c + d;
          return sum5(n - 1, a, b, c, d);
        }
        console.log("ok", sum5(10, 1, 2, 3, 4), sum5(20, 1, 2, 3, 4));
        let caught = "";
        try {
          sum5(100000, 1, 2, 3, 4);
        } catch (e) {
          caught = e.name + ":" + e.message;
        }
        console.log("caught", caught, "after", sum5(15, 2, 3, 4, 5));
    "#;
    assert_jit_interp_parity("jit_fn_direct_5_params_overflow", src);
}

#[test]
fn direct_jit_method_self_and_mutual_recursion_stack_overflow() {
    // Mutating prototype methods compile via `BoxedMethodTarget::DirectJit` (`call_indirect`)
    let src = r#"
        class Node {
          constructor(v) { this.v = v; this.hits = 0; }
          walk(n) {
            this.hits = this.hits + 1;
            if (n <= 0) return this.v;
            return this.walk(n - 1);
          }
          ping(other, n) {
            this.hits = this.hits + 1;
            if (n <= 0) return this.v;
            return other.pong(this, n - 1);
          }
          pong(other, n) {
            this.hits = this.hits + 1;
            if (n <= 0) return this.v;
            return other.ping(this, n - 1);
          }
        }
        const a = new Node(10);
        const b = new Node(20);
        // Warm up JIT + DirectJit dispatch tables
        for (let i = 0; i < 6; i++) {
          a.walk(5);
          a.ping(b, 6);
        }
        console.log("warm", a.walk(10), a.ping(b, 8));

        let c1 = "";
        try { a.walk(100000); } catch (e) { c1 = e.name + ":" + e.message; }
        let c2 = "";
        try { a.ping(b, 100000); } catch (e) { c2 = e.name + ":" + e.message; }
        console.log("caught", c1, "|", c2, "| after", a.walk(4), a.ping(b, 4));
    "#;
    assert_jit_interp_parity("direct_jit_method_recursion_overflow", src);
}

#[test]
fn mixed_fast_self_and_indirect_call_recursion_overflow() {
    // Alternating `fast_self` recursion and indirect `h.call` must share the depth limit
    let src = r#"
        let hops = 0;
        function f(k) {
          hops += 1;
          if (k <= 0) return g();
          return f(k - 1);
        }
        function g() {
          return f(400);
        }
        let caught = "";
        try {
          f(400);
        } catch (e) {
          caught = e.name + ":" + e.message;
        }
        console.log(caught, hops > 400);
    "#;
    assert_jit_interp_parity("mixed_fast_self_indirect_overflow", src);
}

#[test]
fn load_arguments_and_uses_arguments_bypass_jit_safely() {
    // 1. Chunk flagged `uses_arguments = true` (even without Op::LoadArguments) MUST NOT JIT
    let mut c_flag = Chunk::new(None);
    c_flag.max_regs = 2;
    c_flag.uses_arguments = true;
    c_flag.code.push(Instr::imm_i32(Op::LoadInt, 0, 77));
    c_flag.code.push(Instr::new(Op::Return, 0, 0, 0));

    // 2. Chunk containing `Op::LoadArguments` (even with `uses_arguments = false`) MUST NOT JIT
    let mut c_op = Chunk::new(None);
    c_op.max_regs = 2;
    c_op.uses_arguments = false;
    c_op.code.push(Instr::new(Op::LoadArguments, 0, 0, 0));
    c_op.code.push(Instr::new(Op::GetLength, 1, 0, 0));
    c_op.code.push(Instr::new(Op::Return, 0, 1, 0));

    // 3. Normal jittable control chunk MUST still JIT cleanly
    let mut c_ok = Chunk::new(None);
    c_ok.max_regs = 2;
    c_ok.code.push(Instr::imm_i32(Op::LoadInt, 0, 123));
    c_ok.code.push(Instr::new(Op::Return, 0, 0, 0));

    let mut vm = Vm::new();
    vm.program.chunks = vec![c_flag.clone(), c_op.clone(), c_ok.clone()];
    vm.jit_entries.resize(3, None);

    let mut jit = CraneliftJit::new().expect("CraneliftJit init");
    assert!(
        jit.compile_chunk(&vm, 0).is_none(),
        "chunk with uses_arguments=true must return None from compile_chunk"
    );
    assert!(
        jit.compile_chunk(&vm, 1).is_none(),
        "chunk containing Op::LoadArguments must return None from compile_chunk"
    );
    assert!(
        jit.compile_chunk(&vm, 2).is_some(),
        "plain control chunk must remain jittable"
    );

    // 4. End-to-end execution of Op::LoadArguments via Vm::run_program with eager JIT (threshold=0)
    let mut vm_run = Vm::new();
    vm_run.jit_enabled = true;
    vm_run.jit_threshold = 0;
    vm_run.set_jit_backend(Box::new(CraneliftJit::new().expect("CraneliftJit init")));
    let val = vm_run
        .run_program(CompiledProgram { chunks: vec![c_op] })
        .expect("Op::LoadArguments chunk must run cleanly in interpreter when JIT is enabled");
    assert_eq!(val.as_int(), Some(0));
    assert!(vm_run.jit_entries[0].is_none());
    assert_eq!(vm_run.jit_depth, 0);
}

#[test]
fn define_prop_and_jit_edge_case_parity() {
    // Exercises Op::DefineProp (object literal with computed key), NaN/-0, bitwise, strict eq,
    // and eager JIT compilation (jit_threshold = 0).
    let src = r#"
        let setterCalled = 0;
        Object.defineProperty(Object.prototype, "guardedProp", {
          set(v) { setterCalled += 1; },
          get() { return 999; }
        });

        function makeObj(k, v) {
          return { guardedProp: v, [k]: v + 1 };
        }
        let sum = 0;
        for (let i = 0; i < 10; i++) {
          const o = makeObj("k" + i, i * 3);
          sum += o.guardedProp + o["k" + i];
        }
        console.log("defineProp", sum, "setterCalled", setterCalled);

        function edgeMath(a, b) {
          const negz = -0;
          const nan = 0 / 0;
          const m = (a * 0);
          return [
            negz === 0,
            nan === nan,
            nan !== nan,
            1 / m === -Infinity,
            (a | 0) ^ (b | 0),
            (a >>> 1),
            ~b,
            a % b
          ].join(",");
        }
        for (let i = 0; i < 6; i++) {
          edgeMath(-5 + i, 3);
        }
        console.log("math1", edgeMath(-5, 3));
        console.log("math2", edgeMath(2147483647, -2));
    "#;
    assert_jit_interp_parity("define_prop_and_edge_math", src);
}

#[test]
fn step4b_upvalue_closures_and_exception_restoration_parity() {
    // Exercises Step 4B inline GetUpvalue/SetUpvalue (open & closed), multi-level nested capture,
    // direct JIT-to-JIT closure calls, and exception unwinding restoring `jit_closure_uv_ptr`.
    let src = r#"
        function makePipeline(rate, tax, fee) {
          let calls = 0;
          function discount(x) {
            calls += 1;
            return x * (1 - rate);
          }
          function applyTax(x) {
            return x * (1 + tax);
          }
          function addFee(x) {
            return x + fee + (calls & 3);
          }
          return (base) => {
            if (base < 0) throw new Error("neg:" + calls);
            return addFee(applyTax(discount(base)));
          };
        }

        function makeSharedPair(init) {
          let v = init;
          const inc = (d) => { v += d; return v; };
          const read = () => v;
          return [inc, read];
        }

        const p1 = makePipeline(0.1, 0.2, 5);
        const p2 = makePipeline(0.25, 0.05, 11);
        const [incA, readA] = makeSharedPair(10);
        const [incB, readB] = makeSharedPair(100);

        let sum = 0;
        let errs = [];
        function driver(n) {
          let acc = 0;
          for (let i = 0; i < n; i++) {
            const fn = (i & 1) === 0 ? p1 : p2;
            acc += Math.floor(fn(100 + i));
            acc += incA(1) + incB(2);
          }
          try {
            p1(-1);
          } catch (e) {
            errs.push(e.message);
          }
          // Verify caller upvalue context & outer closures still intact after thrown closure call
          acc += Math.floor(p2(50)) + readA() + readB();
          return acc;
        }
        driver(5);
        sum = driver(40);
        console.log("step4b", sum, readA(), readB(), errs.join("|"));
    "#;
    assert_jit_interp_parity("step4b_upvalue_closures", src);
}

#[test]
fn strict_eq_const_string_neg_cache_and_str_prop_cache_parity() {
    // Exercises:
    // 1. Per-site constant-string negative cache against BOTH interned literals and non-interned
    //    RegExp capture strings (ensuring equal content matches even with distinct str_id!).
    // 2. Plain-object `obj[strKey]` 3-entry LRU cache with shape transitions & accessor fallback.
    // 3. Fused DataView (`const_le` true/false/dynamic) & Float64Array `bb_known_f64` edge cases.
    let src = r#"
        const re = /(credit|debit|refund|other):(\d+)/;
        function classify(inputs, buckets) {
          let score = 0;
          for (let i = 0; i < inputs.length; i++) {
            const m = re.exec(inputs[i]);
            const kind = m ? m[1] : inputs[i];
            const b = buckets[kind];
            if (b === undefined) continue;
            if (kind === "credit") {
              score += b.weight * 2;
            } else if (kind === "refund") {
              score -= b.weight;
            } else {
              score += b.weight;
            }
          }
          return score;
        }
        const inputs = [
          "credit:10", "debit:20", "refund:30", "other:40",
          "credit", "refund", "debit", "unknown"
        ];
        const buckets = {
          credit: { weight: 7 },
          debit: { weight: 3 },
          refund: { weight: 5 },
          other: { weight: 2 },
        };
        classify(inputs, buckets);
        const s1 = classify(inputs, buckets);

        // Mutate plain object property into an accessor getter -> cache MUST fall back cleanly!
        let getterHits = 0;
        Object.defineProperty(buckets, "credit", {
          get() { getterHits += 1; return { weight: 100 }; },
          configurable: true,
        });
        const s2 = classify(inputs, buckets);

        // DataView const_le true/false/dynamic + Float64Array NaN / -0.0 / overflow checks
        function dvAndFloat(flag) {
          const buf = new ArrayBuffer(32);
          const dv = new DataView(buf);
          const f64 = new Float64Array(4);
          dv.setUint32(0, 0x12345678, true);
          dv.setUint32(4, 0x12345678, false);
          dv.setUint16(8, 0xABCD, flag);
          f64[0] = 2.5;
          f64[1] = -0.0;
          f64[2] = NaN;
          const v0 = f64[0] * 0.5 + f64[1] * 0.25;
          const v2 = f64[2] * 0.5;
          f64[3] = v0;
          return [
            dv.getUint32(0, true),
            dv.getUint32(4, false),
            dv.getUint32(0, false),
            dv.getUint16(8, flag),
            f64[3],
            Number.isNaN(v2),
          ].join(",");
        }
        dvAndFloat(true);
        dvAndFloat(false);
        console.log("cache", s1, s2, getterHits, dvAndFloat(true), dvAndFloat(false));
    "#;
    assert_jit_interp_parity("strict_eq_and_str_prop_cache", src);
}

use kodra_bytecode::{Chunk, CompiledProgram, Instr, Op};
use kodra_jit::CraneliftJit;
use kodra_vm::{JitBackend, Value, Vm, JIT_BAILOUT_BITS, JIT_EXCEPTION_BITS};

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

#[test]
fn wave3_inline_slab_alloc_and_gc_refill_parity() {
    // Exercises inline object slab allocation (> 1500 objects across multiple 256-slot slab
    // refills), cold NewObjectLiteral sites, NewObject `{}`, and GC reuse safety (no stale slots).
    let src = r#"
        function mkLeaf(v) {
          return { kind: 0, value: v };
        }
        function mkBin(op, left, right) {
          return { kind: 1, op: op, left: left, right: right };
        }
        function mkCold(flag, x) {
          if (flag) {
            return { a: x, b: x + 1, c: x + 2 };
          }
          const empty = {};
          empty.x = x;
          return empty;
        }
        function buildTree(depth, seed) {
          if (depth <= 0) return mkLeaf((seed * 17 + 3) | 0);
          return mkBin(
            depth & 3,
            buildTree(depth - 1, (seed * 31 + 1) | 0),
            buildTree(depth - 1, (seed * 37 + 7) | 0)
          );
        }
        function evalTree(n) {
          if (n.kind === 0) return n.value;
          const l = evalTree(n.left);
          const r = evalTree(n.right);
          if (n.op === 0) return (l + r) | 0;
          if (n.op === 1) return (l - r) | 0;
          if (n.op === 2) return Math.imul(l, (r | 1));
          return (l ^ r) | 0;
        }

        let acc = 0;
        for (let round = 0; round < 12; round++) {
          const t = buildTree(7, round + 1); // 255 nodes/round -> >3000 allocs across GC/slab refills
          acc = (acc + evalTree(t)) | 0;
          const c1 = mkCold(round >= 6, round); // cold branch taken only after JIT compiled!
          const c2 = mkCold(false, round + 10);
          acc = (acc + (c1.a ?? c1.x) + (c1.c ?? 0) + c2.x + Object.keys(c1).length) | 0;
        }
        console.log("slab_gc", acc);
    "#;
    assert_jit_interp_parity("wave3_inline_slab_alloc_and_gc_refill", src);
}

#[test]
fn wave3_dominator_cse_self_healing_ic_and_math_fusion_parity() {
    // Exercises:
    // - Self-healing 2-way runtime GetProp IC (cold & secondary shape misses)
    // - Dominator shape/writable/prop-val CSE across repeated reads & writes
    // - Soundness when own getter (FLAG_HAS_OWN_META), frozen object, delete/transition,
    //   SetElem string aliasing, or monkey-patched Math.imul occurs after JIT compilation!
    let src = r#"
        function scorePair(a, b) {
          let s = a.x + a.y + a.x + b.x + b.y;
          a.x = a.x + 1;
          a.y = a.y + 2;
          return s + a.x + a.y + Math.imul(b.x, b.y);
        }
        function aliasSetElem(obj, key) {
          const v1 = obj.val;
          obj[key] = v1 + 10;
          const v2 = obj.val; // MUST NOT return stale cached v1!
          return v1 * 100 + v2;
        }

        const p1 = { x: 3, y: 4 };
        const p2 = { x: 5, y: 6 };
        let r = 0;
        for (let i = 0; i < 10; i++) {
          r += scorePair(p1, p2);
          r += aliasSetElem({ val: i }, "val");
        }

        // Polymorphic secondary shape hit
        const p3 = { tag: "extra", x: 10, y: 20 };
        r += scorePair({ x: 1, y: 2 }, p3);

        // Install own getter (FLAG_HAS_OWN_META) on a previously plain shape
        let getterCalls = 0;
        const withGetter = { x: 7, y: 8 };
        Object.defineProperty(withGetter, "x", {
          get() { getterCalls += 1; return 42; },
          set(v) { getterCalls += 10; },
          configurable: true,
        });
        r += scorePair(withGetter, p2);

        // Frozen object write must not silently corrupt frozen slot
        const frozen = Object.freeze({ x: 9, y: 11 });
        r += scorePair(frozen, p2);
        const frozenIntact = (frozen.x === 9 && frozen.y === 11);

        // Monkey-patch Math.imul -> fused OwnBuiltin guard MUST bail cleanly!
        const origImul = Math.imul;
        Math.imul = (u, v) => u + v + 1000;
        const patchedRes = scorePair({ x: 2, y: 3 }, { x: 4, y: 5 });
        Math.imul = origImul;

        console.log("cse_ic", r, getterCalls, frozenIntact, patchedRes);
    "#;
    assert_jit_interp_parity("wave3_dominator_cse_self_healing_ic_and_math_fusion", src);
}

#[test]
fn wave3_direct_reg_fn1_cmp2_pure_entry_guard_and_closure_inlining_parity() {
    // 1. End-to-end parity for 2-level guarded closure inlining, swapped closure upvalue bailout,
    //    and PureEntryGuard polymorphic/null/valueOf-mutating edge cases.
    let src = r#"
        function makePipelines() {
          const add1 = (x) => x + 1;
          const mul3 = (x) => (x * 3) | 0;
          let step = (x) => mul3(add1(x));
          const run = (arr) => {
            let s = 0;
            for (let i = 0; i < arr.length; i++) {
              s = (s + step(arr[i])) | 0;
            }
            return s;
          };
          const arr = [1, 2, 3, 4, 5, 6, 7, 8];
          let out = run(arr) + run(arr) + run(arr);
          // Swap `step` closure mid-run -> chunk_idx guard MUST bail to new closure!
          step = (x) => x * 10 - 2;
          out += run(arr);
          // Non-number fallback inside inlined closure
          const mix = [1, "2", 3];
          out += Number(step(mix[1]));
          return out;
        }

        function cmpRec(a, b) {
          if (a.pri !== b.pri) return a.pri - b.pri;
          if (a.score !== b.score) return b.score - a.score;
          return a.id - b.id;
        }
        const recs = [
          { pri: 2, score: 10, id: 1 },
          { pri: 1, score: 20, id: 2 },
          { pri: 2, score: 30, id: 3 },
          { pri: 1, score: 20, id: 0 },
        ];
        for (let i = 0; i < 6; i++) {
          cmpRec(recs[0], recs[1]);
          cmpRec(recs[2], recs[0]);
        }
        // Polymorphic object + mutating valueOf + null error deopt on PureEntryGuard
        const poly = { extra: true, pri: 2, score: 15, id: 4 };
        const cPoly = cmpRec(recs[0], poly);
        let side = 0;
        const mutObj = {
          pri: { valueOf() { side += 1; return 2; } },
          score: 5,
          id: 9,
        };
        const cMut = cmpRec(mutObj, recs[0]);
        let nullErr = false;
        try {
          cmpRec(null, recs[0]);
        } catch (e) {
          nullErr = true;
        }
        console.log("fn1_cmp2", makePipelines(), cPoly, cMut, side, nullErr);
    "#;
    assert_jit_interp_parity("wave3_closure_inlining_and_pure_entry_guard", src);

    // 2. Direct ABI verification of `take_last_fast_entries` (`JitFn1`, `JitCmp2Fn`),
    //    both with and without upvalues, `LoadThis` exclusion, and exception propagation.
    let abi_src = r#"
        function addTen(x) { return x + 10; }
        function cmpRec(a, b) {
          if (a.pri !== b.pri) return a.pri - b.pri;
          if (a.score !== b.score) return b.score - a.score;
          return a.id - b.id;
        }
        function makeAdder(k) { return (x) => x + k; }
        function usesThis(x) { return this.base + x; }
        const add5 = makeAdder(5);
        const rA = { pri: 2, score: 10, id: 1 };
        const rB = { pri: 2, score: 25, id: 2 };
        const rPoly = { extra: 1, pri: 2, score: 25, id: 2 };
        // Warm PropICs on cmpRec before direct compilation
        cmpRec(rA, rB);
        cmpRec(rB, rA);
        addTen(1);
        add5(1);
    "#;
    let mut vm = Vm::new();
    vm.eval(abi_src).expect("setup abi_src");

    let find_chunk = |vm: &Vm, name: &str| -> usize {
        vm.program
            .chunks
            .iter()
            .position(|c| c.name.map(|a| vm.interner.resolve(a)) == Some(name))
            .unwrap_or_else(|| panic!("missing chunk '{name}'"))
    };
    let add_ten_idx = find_chunk(&vm, "addTen");
    let cmp_rec_idx = find_chunk(&vm, "cmpRec");
    let uses_this_idx = find_chunk(&vm, "usesThis");
    let add5_atom = vm.interner.intern("add5");
    let add5_val = vm.get_global(add5_atom).expect("add5 global");
    let add5_oid = add5_val.as_obj_id().expect("add5 obj");
    let add5_cid = vm.heap.objects[add5_oid as usize].extra as usize;
    let add5_chunk_idx = vm.heap.closures[add5_cid].chunk_idx as usize;

    let mut jit = CraneliftJit::new().expect("CraneliftJit init");

    // 1-arg plain function -> JitFn1 emitted
    assert!(matches!(
        jit.compile_chunk_detailed(&vm, add_ten_idx),
        kodra_vm::JitCompileOutcome::Compiled { .. }
    ));
    let (fn1_opt, cmp2_opt) = jit.take_last_fast_entries();
    let fn1 = fn1_opt.expect("addTen must emit JitFn1");
    assert!(cmp2_opt.is_none());

    // 2-arg comparator with PureEntryGuard -> JitCmp2Fn emitted
    assert!(matches!(
        jit.compile_chunk_detailed(&vm, cmp_rec_idx),
        kodra_vm::JitCompileOutcome::Compiled { .. }
    ));
    let (fn1_b, cmp2_b) = jit.take_last_fast_entries();
    assert!(fn1_b.is_none());
    let cmp2 = cmp2_b.expect("cmpRec must emit JitCmp2Fn");

    // 1-arg closure with upvalue -> JitFn1 emitted
    assert!(matches!(
        jit.compile_chunk_detailed(&vm, add5_chunk_idx),
        kodra_vm::JitCompileOutcome::Compiled { .. }
    ));
    let (fn1_uv_opt, _) = jit.take_last_fast_entries();
    let fn1_uv = fn1_uv_opt.expect("upvalue arrow closure must emit JitFn1");

    // Function using `this` -> MUST NOT emit JitFn1 or JitCmp2Fn
    assert!(matches!(
        jit.compile_chunk_detailed(&vm, uses_this_idx),
        kodra_vm::JitCompileOutcome::Compiled { .. }
    ));
    let (fn1_t, cmp2_t) = jit.take_last_fast_entries();
    assert!(fn1_t.is_none() && cmp2_t.is_none(), "usesThis must not emit DirectReg entries");

    // Directly invoke JitFn1 & JitCmp2Fn
    let ra_atom = vm.interner.intern("rA");
    let rb_atom = vm.interner.intern("rB");
    let rp_atom = vm.interner.intern("rPoly");
    let ra = vm.get_global(ra_atom).unwrap();
    let rb = vm.get_global(rb_atom).unwrap();
    let rpoly = vm.get_global(rp_atom).unwrap();

    vm.jit_depth += 1;
    vm.sync_jit_ptrs();
    let r1 = Value::from_bits(fn1(&mut vm, Value::from_int(32).bits()));
    assert_eq!(r1.as_int(), Some(42));

    let r_cmp_fast = Value::from_bits(cmp2(&mut vm, ra.bits(), rb.bits()));
    assert_eq!(r_cmp_fast.as_int(), Some(15));

    // Polymorphic second arg triggers PureEntryGuard deopt safely inside JitCmp2Fn!
    let r_cmp_poly = Value::from_bits(cmp2(&mut vm, ra.bits(), rpoly.bits()));
    assert_eq!(r_cmp_poly.as_int(), Some(15));

    // Null arg throws TypeError via JIT_EXCEPTION_BITS
    let r_cmp_err = cmp2(&mut vm, Value::NULL.bits(), rb.bits());
    assert_eq!(r_cmp_err, JIT_EXCEPTION_BITS);
    assert_ne!(vm.pending_exception_bits, 0);
    vm.pending_exception_bits = 0;

    // Upvalue closure invoked via JitFn1 with jit_closure_obj/uv_ptr set
    let prev_obj = vm.jit_closure_obj;
    let prev_uv = vm.jit_closure_uv_ptr;
    vm.jit_closure_obj = add5_oid;
    vm.jit_closure_uv_ptr = vm.heap.closures[add5_cid].upvalues.as_ptr();
    let r_uv = Value::from_bits(fn1_uv(&mut vm, Value::from_int(37).bits()));
    vm.jit_closure_obj = prev_obj;
    vm.jit_closure_uv_ptr = prev_uv;
    vm.jit_depth -= 1;
    assert_eq!(r_uv.as_int(), Some(42));
}

#[test]
fn wave3_real_osr_dual_entry_and_cold_ic_synthesis_parity() {
    // Tests `CraneliftJit::compile_chunk_osr` contract directly:
    // - Dual entry: `entry_pc == osr_pc` (mid-loop transfer) AND `entry_pc == 0` (full entry)
    // - Unknown `entry_pc` returns `JIT_BAILOUT_BITS` with zero mutations
    // - `LoadThis` read from `regs_ptr[max_regs]`
    // - Exception propagation (`JIT_EXCEPTION_BITS`)
    // - Cold-IC constructor synthesis (`new DataView` with state=0 PropICs!)
    // - Rejecting captured locals, invalid non-leader pc, and PureI32/TaI32 Tier-2 kernels
    let src = r#"
        function osrWithThis(n) {
          let sum = 0;
          for (let i = 0; i < n; i++) {
            const box = { v: i };
            sum += this.step + box.v;
          }
          return sum;
        }
        function osrColdDv(rounds) {
          const buf = new ArrayBuffer(64);
          const dv = new DataView(buf);
          let s = 0;
          for (let i = 0; i < rounds; i++) {
            dv.setUint32(0, i * 7, true);
            s += dv.getUint32(0, true);
          }
          return s;
        }
        function hasCaptured(n) {
          let x = 0;
          const inc = () => { x += 1; };
          for (let i = 0; i < n; i++) inc();
          return x;
        }
        function pureI32Sum(n) {
          let s = 0;
          for (let i = 0; i < n; i++) s = (s + i) | 0;
          return s;
        }
        const host = { step: 3 };
        // Warm PropIC on osrWithThis (1 short call), leave osrColdDv 100% cold (0 calls!)
        osrWithThis.call(host, 2);
    "#;
    let mut vm = Vm::new();
    vm.eval(src).expect("setup osr src");

    let find_chunk_and_backedge = |vm: &Vm, name: &str| -> (usize, usize) {
        let idx = vm
            .program
            .chunks
            .iter()
            .position(|c| c.name.map(|a| vm.interner.resolve(a)) == Some(name))
            .unwrap_or_else(|| panic!("missing chunk '{name}'"));
        let hdr = vm.program.chunks[idx]
            .code
            .iter()
            .enumerate()
            .find_map(|(pc, ins)| {
                if ins.op == Op::Jump && (ins.get_u32() as usize) < pc {
                    Some(ins.get_u32() as usize)
                } else {
                    None
                }
            })
            .unwrap_or_else(|| panic!("no loop backedge in '{name}'"));
        (idx, hdr)
    };

    let (with_this_idx, with_this_hdr) = find_chunk_and_backedge(&vm, "osrWithThis");
    let (cold_dv_idx, cold_dv_hdr) = find_chunk_and_backedge(&vm, "osrColdDv");
    let (cap_idx, cap_hdr) = find_chunk_and_backedge(&vm, "hasCaptured");
    let (pure_idx, pure_hdr) = find_chunk_and_backedge(&vm, "pureI32Sum");

    let mut jit = CraneliftJit::new().expect("CraneliftJit init");

    // 1. Rejections: captured locals, Tier-2 PureI32, and non-leader pc
    assert!(
        jit.compile_chunk_osr(&vm, cap_idx, cap_hdr).is_none(),
        "OSR must reject chunks with captured locals"
    );
    assert!(
        jit.compile_chunk_osr(&vm, pure_idx, pure_hdr).is_none(),
        "OSR must defer PureI32 Tier-2 kernels"
    );
    // `with_this_hdr` is `LtJumpFalse`, so `with_this_hdr + 1` is its fallthrough leader;
    // `with_this_hdr + 2` (mid-body) is a true non-leader PC.
    assert!(
        jit.compile_chunk_osr(&vm, with_this_idx, with_this_hdr + 2)
            .is_none(),
        "OSR must reject non-leader osr_pc"
    );

    // 2. Compile `osrWithThis` and verify dual entry (`entry_pc = 0`, `entry_pc = osr_pc`),
    //    `this_val` at `regs_ptr[max_regs]`, unknown `entry_pc` bailout, and exception return!
    let osr_this_fn = jit
        .compile_chunk_osr(&vm, with_this_idx, with_this_hdr)
        .expect("osrWithThis must compile for OSR");
    let max_regs = vm.program.chunks[with_this_idx].max_regs as usize;
    let host_atom = vm.interner.intern("host");
    let host_val = vm.get_global(host_atom).expect("host global");

    let mut regs = vec![Value::UNDEFINED.bits(); max_regs + 1];
    regs[0] = Value::from_int(10).bits(); // n = 10
    regs[max_regs] = host_val.bits(); // this = host ({ step: 3 })

    vm.jit_depth += 1;
    vm.sync_jit_ptrs();

    // Unknown entry_pc -> JIT_BAILOUT_BITS with zero side effects
    let bail = osr_this_fn(&mut vm, regs.as_mut_ptr(), 9999);
    assert_eq!(bail, JIT_BAILOUT_BITS);

    // Entry at pc = 0: sum_{i=0..10} (3 + i) = 30 + 45 = 75
    let full_ret = Value::from_bits(osr_this_fn(&mut vm, regs.as_mut_ptr(), 0));
    assert_eq!(full_ret.as_int(), Some(75));

    // Mid-loop entry at `osr_pc`: pretend interpreter already completed i=0..5 (sum=25, i=5)
    regs.fill(Value::UNDEFINED.bits());
    regs[0] = Value::from_int(10).bits(); // n = 10
    regs[1] = Value::from_int(25).bits(); // sum = 25
    regs[2] = Value::from_int(5).bits(); // i = 5
    regs[max_regs] = host_val.bits();
    let mid_ret = Value::from_bits(osr_this_fn(&mut vm, regs.as_mut_ptr(), with_this_hdr as u32));
    assert_eq!(mid_ret.as_int(), Some(75));

    // Exception inside OSR (`this = null` -> `this.step` throws TypeError) -> JIT_EXCEPTION_BITS
    regs[0] = Value::from_int(3).bits();
    regs[max_regs] = Value::NULL.bits();
    let exc_ret = osr_this_fn(&mut vm, regs.as_mut_ptr(), 0);
    assert_eq!(exc_ret, JIT_EXCEPTION_BITS);
    assert_ne!(vm.pending_exception_bits, 0);
    vm.pending_exception_bits = 0;

    // 3. Cold-IC DataView constructor synthesis under OSR (chunk was NEVER executed before compile!)
    assert!(vm.program.chunks[cold_dv_idx]
        .prop_ics
        .iter()
        .all(|ic| ic.state == 0));
    let osr_dv_fn = jit
        .compile_chunk_osr(&vm, cold_dv_idx, cold_dv_hdr)
        .expect("osrColdDv must compile for OSR");
    let dv_max_regs = vm.program.chunks[cold_dv_idx].max_regs as usize;
    let mut dv_regs = vec![Value::UNDEFINED.bits(); dv_max_regs + 1];
    dv_regs[0] = Value::from_int(20).bits();
    let dv_ret = Value::from_bits(osr_dv_fn(&mut vm, dv_regs.as_mut_ptr(), 0));
    // sum_{i=0..20} (i * 7) = 7 * 190 = 1330
    assert_eq!(dv_ret.as_int(), Some(1330));

    vm.jit_depth -= 1;
}

#[test]
fn wave3_counted_f64_ta_loop_and_ta_i32_4x_unroll_parity() {
    // Exercises:
    // 1. Unboxed counted `Float64Array` loop (1D convolution, aliasing `a === b`, zero iterations,
    //    out-of-bounds fallback, NaN / -0.0 / Infinity, Form A/B/C headers).
    // 2. 4x unrolled `TaI32` byte loop (`crc32`) across every tail length `len % 4 in 0..4`.
    let src = r#"
        const CRC_TABLE = new Uint32Array(256);
        for (let i = 0; i < 256; i++) {
          let c = i;
          for (let k = 0; k < 8; k++) c = (c & 1) ? (0xEDB88320 ^ (c >>> 1)) : (c >>> 1);
          CRC_TABLE[i] = c >>> 0;
        }
        function crc32(bytes) {
          let crc = 0xFFFFFFFF;
          const len = bytes.length;
          for (let i = 0; i < len; i++) {
            crc = CRC_TABLE[(crc ^ bytes[i]) & 0xFF] ^ (crc >>> 8);
          }
          return (crc ^ 0xFFFFFFFF) >>> 0;
        }

        function convTest(len, alias, oobStart) {
          const a = new Float64Array(len);
          const b = alias ? a : new Float64Array(len);
          for (let i = 0; i < len; i++) {
            a[i] = (i % 7) * 0.25 - 0.5;
          }
          if (len >= 5) {
            a[2] = -0.0;
          }
          let fsum = 0;
          for (let i = oobStart; i < a.length - 1; i++) {
            const v = a[i - 1] * 0.25 + a[i] * 0.5 + a[i + 1] * 0.25;
            b[i] = v;
            fsum += v;
          }
          // Form B loop (`i < b.length`) with invariant multiplier
          const scale = 1.5;
          let dot = 0;
          for (let i = 0; i < b.length; i++) {
            dot += b[i] * scale;
          }
          return [
            Number.isNaN(fsum) ? "NaN" : Math.round(fsum * 1000),
            Number.isNaN(dot) ? "NaN" : Math.round(dot * 1000),
            len > 1 ? Math.round(b[1] * 1000) : 0,
            Object.is(fsum, -0),
          ].join(":");
        }

        const lens = [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 255, 256, 257, 1024];
        const crcOut = [];
        for (let li = 0; li < lens.length; li++) {
          const u = new Uint8Array(lens[li]);
          for (let i = 0; i < u.length; i++) u[i] = (i * 73 + 19) & 0xFF;
          crcOut.push(crc32(u));
        }

        const convOut = [
          convTest(0, false, 1),   // 0 iterations (empty)
          convTest(1, false, 1),   // 0 iterations (len - 1 == 0)
          convTest(2, false, 1),   // 0 iterations (1 < 1 false)
          convTest(3, false, 1),   // 1 iteration
          convTest(32, false, 1),  // normal 1D convolution
          convTest(32, true, 1),   // aliasing `a === b` in-place!
          convTest(16, false, 0),  // out-of-bounds `i - 1 == -1` -> boxed fallback -> NaN!
        ];
        console.log("ta_f64", crcOut.join(","), "|", convOut.join(";"));
    "#;
    assert_jit_interp_parity("wave3_counted_f64_and_ta_i32_4x", src);
}

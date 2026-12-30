use kodra_ast::Interner;
use kodra_bytecode::{CompiledProgram, Instr, Op};
use kodra_vm::Vm;
use kodra_wasm_aot::{
    box_bool, box_f64, box_i32, box_null, box_undefined, compile_chunk_to_wasm,
    compile_chunk_to_wasm_i32, compile_chunk_to_wasm_with_options, compile_js_to_wasm,
    compile_program_to_wasm, compile_program_to_wasm_detailed, unbox_bool, unbox_i32,
    unbox_number, CompileOptions, LowerStrategy, WasmAotError,
};
use std::time::Instant;
use wasmtime::{Engine, Instance, Module, Store};

fn parse_and_compile(src: &str) -> (CompiledProgram, Interner) {
    let mut interner = Interner::new();
    let ast = kodra_parser::parse(src, &mut interner).expect("JS parse failed");
    let prog = kodra_bytecode::compile(&ast, &mut interner).expect("bytecode compile failed");
    (prog, interner)
}

fn find_chunk(prog: &CompiledProgram, interner: &Interner, name: &str) -> usize {
    let atom = interner.lookup(name).expect("function name not interned");
    prog.chunks
        .iter()
        .enumerate()
        .skip(1)
        .find(|(_, c)| c.name == Some(atom))
        .map(|(i, _)| i)
        .expect("chunk not found")
}

fn eval_vm(src: &str) -> kodra_vm::Value {
    let mut vm = Vm::new();
    vm.eval(src).expect("kodra-vm eval failed")
}

fn load_wasm(wasm: &[u8]) -> (Store<()>, Instance) {
    let engine = Engine::default();
    let module = Module::new(&engine, wasm).expect("wasmtime 51 failed to validate/compile .wasm");
    let mut store = Store::new(&engine, ());
    let instance = Instance::new(&mut store, &module, &[]).expect("wasmtime instantiate failed");
    (store, instance)
}

#[test]
fn test_sum_loop_1m_and_overflow_promotion() {
    let src = r#"
        function sumLoop(n) {
            let sum = 0;
            for (let i = 0; i < n; i++) {
                sum += i;
            }
            return sum;
        }
    "#;
    let (prog, interner) = parse_and_compile(src);
    let idx = find_chunk(&prog, &interner, "sumLoop");

    let wasm = compile_chunk_to_wasm(&prog, idx).expect("AOT compile failed");
    println!("[sumLoop] .wasm size = {} bytes", wasm.len());

    let (mut store, instance) = load_wasm(&wasm);
    let func = instance
        .get_typed_func::<i64, i64>(&mut store, "main")
        .expect("missing main export");

    // 1) Small n stays exact inline i32 (pure-i32 fast path!)
    let small_bits = func.call(&mut store, box_i32(1000)).unwrap();
    let vm_small = eval_vm(&format!("{src}\nsumLoop(1000);"));
    assert_eq!(small_bits as u64, vm_small.bits());
    assert_eq!(unbox_i32(small_bits), Some(499_500));

    // 2) n = 1_000_000 overflows i32 (~65536) and MUST promote seamlessly to exact f64 (499_999_500_000.0)!
    let t0 = Instant::now();
    let big_bits = func.call(&mut store, box_i32(1_000_000)).unwrap();
    let elapsed = t0.elapsed();

    let vm_big = eval_vm(&format!("{src}\nsumLoop(1000000);"));
    assert_eq!(
        big_bits as u64,
        vm_big.bits(),
        "bit-for-bit mismatch vs kodra-vm: got 0x{:016x}, expected 0x{:016x}",
        big_bits as u64,
        vm_big.bits()
    );
    assert_eq!(unbox_number(big_bits), Some(499_999_500_000.0));
    println!(
        "[wasmtime 51] sumLoop(1_000_000) = {} in {:.3} ms",
        unbox_number(big_bits).unwrap(),
        elapsed.as_secs_f64() * 1000.0
    );
}

#[test]
fn test_fib_30_recursive_nanboxed_and_raw_i32() {
    let src = r#"
        function fib(n) {
            if (n <= 1) return n;
            return fib(n - 1) + fib(n - 2);
        }
    "#;
    let (prog, interner) = parse_and_compile(src);
    let idx = find_chunk(&prog, &interner, "fib");

    // 1) NaN-boxed module (uses automatic speculative unboxed i32 fast path!)
    let report =
        compile_chunk_to_wasm_with_options(&prog, idx, "fib", CompileOptions::default()).unwrap();
    assert!(report.exports[0].used_i32_fast_path);
    assert_eq!(report.exports[0].strategy, LowerStrategy::Structured);
    println!("[fib NaN-boxed] .wasm size = {} bytes", report.wasm_bytes.len());

    let (mut store, instance) = load_wasm(&report.wasm_bytes);
    let fib_nb = instance
        .get_typed_func::<i64, i64>(&mut store, "fib")
        .unwrap();

    let t0 = Instant::now();
    let res_bits = fib_nb.call(&mut store, box_i32(30)).unwrap();
    let elapsed_nb = t0.elapsed();

    let vm_res = eval_vm(&format!("{src}\nfib(30);"));
    assert_eq!(res_bits as u64, vm_res.bits());
    assert_eq!(unbox_i32(res_bits), Some(832_040));

    // Also verify float argument falls back cleanly to NaN-boxed path!
    let res_f = fib_nb.call(&mut store, box_f64(10.0)).unwrap();
    assert_eq!(unbox_number(res_f), Some(55.0));

    println!(
        "[wasmtime 51] fib(30) [NaN-boxed + auto-i32 fast path] = {} in {:.3} ms",
        unbox_i32(res_bits).unwrap(),
        elapsed_nb.as_secs_f64() * 1000.0
    );

    // 2) Raw unboxed pure-i32 ABI: `(param i32) -> (result i32)`
    let wasm_i32 = compile_chunk_to_wasm_i32(&prog, idx, "fib").unwrap();
    println!("[fib raw-i32] .wasm size = {} bytes", wasm_i32.len());
    let (mut store2, instance2) = load_wasm(&wasm_i32);
    let fib_raw = instance2
        .get_typed_func::<i32, i32>(&mut store2, "fib")
        .unwrap();

    let t1 = Instant::now();
    let raw_res = fib_raw.call(&mut store2, 30).unwrap();
    let elapsed_raw = t1.elapsed();
    assert_eq!(raw_res, 832_040);
    println!(
        "[wasmtime 51] fib(30) [raw i32 ABI] = {} in {:.3} ms",
        raw_res,
        elapsed_raw.as_secs_f64() * 1000.0
    );
}

#[test]
fn test_gcd_and_mod_edge_cases() {
    let src = r#"
        function gcd(a, b) {
            while (b !== 0) {
                let t = b;
                b = a % b;
                a = t;
            }
            return a;
        }
        function rem(a, b) {
            return a % b;
        }
    "#;
    let (prog, interner) = parse_and_compile(src);
    let wasm = compile_program_to_wasm(&prog, &interner).unwrap();
    let (mut store, instance) = load_wasm(&wasm);

    let gcd = instance
        .get_typed_func::<(i64, i64), i64>(&mut store, "gcd")
        .unwrap();
    let rem = instance
        .get_typed_func::<(i64, i64), i64>(&mut store, "rem")
        .unwrap();

    for (a, b, expected) in [
        (1071, 462, 21),
        (48, 18, 6),
        (1_000_000_007, 999_999_937, 1),
        (0, 42, 42),
        (42, 0, 42),
        (270, 192, 6),
    ] {
        let got = gcd.call(&mut store, (box_i32(a), box_i32(b))).unwrap();
        let vm_val = eval_vm(&format!("{src}\ngcd({a}, {b});"));
        assert_eq!(got as u64, vm_val.bits());
        assert_eq!(unbox_i32(got), Some(expected));
    }

    // Floating-point remainder bit-exactness (fdlibm fmod in Wasm!)
    for (a, b) in [
        (10.5_f64, 3.0_f64),
        (-7.5, 2.5),
        (123456.789, 13.5),
        (-10.5, -3.0),
        (0.5, 2.0),
        (5.0, 5.0),
        (-5.0, 5.0),
    ] {
        let got = rem.call(&mut store, (box_f64(a), box_f64(b))).unwrap();
        let expected = a % b;
        assert_eq!(
            got as u64,
            expected.to_bits(),
            "fmod({a}, {b}) bit mismatch: got 0x{:016x}, expected 0x{:016x}",
            got as u64,
            expected.to_bits()
        );
    }

    // Negative integer exact multiple -> -0.0, div by 0 -> NaN
    let neg_zero = rem.call(&mut store, (box_i32(-4), box_i32(2))).unwrap();
    assert_eq!(neg_zero as u64, (-0.0_f64).to_bits());

    let nan_res = rem.call(&mut store, (box_i32(7), box_i32(0))).unwrap();
    assert!(unbox_number(nan_res).unwrap().is_nan());
}

#[test]
fn test_float_math_pow_and_math_intrinsics() {
    let src = r#"
        function leibnizPi(iters) {
            let sum = 0.0;
            let sign = 1.0;
            for (let i = 0; i < iters; i++) {
                sum += sign / (2.0 * i + 1.0);
                sign = -sign;
            }
            return sum * 4.0;
        }

        function circleHypot(a, b) {
            return Math.sqrt(a * a + b * b) + Math.floor(Math.PI) + Math.ceil(1.2) + Math.abs(-3.5);
        }

        function powerOps(base, exp) {
            return base ** exp;
        }

        function specialNegZero(x) {
            return -x;
        }
    "#;
    let (prog, interner) = parse_and_compile(src);
    let wasm = compile_program_to_wasm(&prog, &interner).unwrap();
    let (mut store, instance) = load_wasm(&wasm);

    let leibniz = instance
        .get_typed_func::<i64, i64>(&mut store, "leibnizPi")
        .unwrap();
    let t0 = Instant::now();
    let pi_bits = leibniz.call(&mut store, box_i32(1_000_000)).unwrap();
    let elapsed = t0.elapsed();
    let pi = unbox_number(pi_bits).unwrap();
    assert!((pi - std::f64::consts::PI).abs() < 1e-5, "got pi={pi}");
    println!(
        "[wasmtime 51] leibnizPi(1_000_000) = {:.8} in {:.3} ms",
        pi,
        elapsed.as_secs_f64() * 1000.0
    );

    let hypot = instance
        .get_typed_func::<(i64, i64), i64>(&mut store, "circleHypot")
        .unwrap();
    let h_bits = hypot.call(&mut store, (box_i32(3), box_i32(4))).unwrap();
    // 5.0 + 3.0 + 2.0 + 3.5 = 13.5
    assert_eq!(unbox_number(h_bits), Some(13.5));

    let pow = instance
        .get_typed_func::<(i64, i64), i64>(&mut store, "powerOps")
        .unwrap();
    assert_eq!(unbox_number(pow.call(&mut store, (box_i32(2), box_i32(10))).unwrap()), Some(1024.0));
    assert_eq!(unbox_number(pow.call(&mut store, (box_i32(2), box_i32(-3))).unwrap()), Some(0.125));
    assert_eq!(unbox_number(pow.call(&mut store, (box_f64(9.0), box_f64(0.5))).unwrap()), Some(3.0));
    assert_eq!(unbox_number(pow.call(&mut store, (box_f64(f64::NAN), box_i32(0))).unwrap()), Some(1.0));

    let neg = instance
        .get_typed_func::<i64, i64>(&mut store, "specialNegZero")
        .unwrap();
    let nz = neg.call(&mut store, box_i32(0)).unwrap();
    assert_eq!(nz as u64, (-0.0_f64).to_bits());
    let min_neg = neg.call(&mut store, box_i32(i32::MIN)).unwrap();
    assert_eq!(unbox_number(min_neg), Some(2147483648.0));
}

#[test]
fn test_bitwise_ops_and_xorshift_benchmark() {
    let src = r#"
        function bitMix(a, b) {
            let x = (a & b) | (a ^ b);
            x = (x << 3) ^ (x >> 2);
            return (~x) & 0x7fffffff;
        }

        function unsignedShift(a, b) {
            return a >>> b;
        }

        function xorshiftBench(seed, rounds) {
            let x = seed | 0;
            for (let i = 0; i < rounds; i++) {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
            }
            return x;
        }

        function coerceFloatBitOr(f) {
            return f | 0;
        }
    "#;
    let (prog, interner) = parse_and_compile(src);
    let wasm = compile_program_to_wasm(&prog, &interner).unwrap();
    let (mut store, instance) = load_wasm(&wasm);

    let bit_mix = instance
        .get_typed_func::<(i64, i64), i64>(&mut store, "bitMix")
        .unwrap();
    let bm = bit_mix
        .call(&mut store, (box_i32(0x1234_5678), box_i32(0x0f0f_f0f0)))
        .unwrap();
    let vm_bm = eval_vm(&format!("{src}\nbitMix(0x12345678, 0x0f0ff0f0);"));
    assert_eq!(bm as u64, vm_bm.bits());

    let ushr = instance
        .get_typed_func::<(i64, i64), i64>(&mut store, "unsignedShift")
        .unwrap();
    let u0 = ushr.call(&mut store, (box_i32(-1), box_i32(0))).unwrap();
    let vm_u0 = eval_vm(&format!("{src}\nunsignedShift(-1, 0);"));
    assert_eq!(u0 as u64, vm_u0.bits());
    assert_eq!(unbox_number(u0), Some(4294967295.0));

    let u1 = ushr.call(&mut store, (box_i32(-1), box_i32(1))).unwrap();
    assert_eq!(unbox_i32(u1), Some(2147483647));

    let coerce = instance
        .get_typed_func::<i64, i64>(&mut store, "coerceFloatBitOr")
        .unwrap();
    let c0 = coerce.call(&mut store, box_f64(3_000_000_000.7)).unwrap();
    assert_eq!(unbox_i32(c0), Some(-1_294_967_296));
    let c_nan = coerce.call(&mut store, box_f64(f64::NAN)).unwrap();
    assert_eq!(unbox_i32(c_nan), Some(0));

    let xorshift = instance
        .get_typed_func::<(i64, i64), i64>(&mut store, "xorshiftBench")
        .unwrap();
    let t0 = Instant::now();
    let xr = xorshift
        .call(&mut store, (box_i32(246353424), box_i32(1_000_000)))
        .unwrap();
    let elapsed = t0.elapsed();
    let vm_xr = eval_vm(&format!("{src}\nxorshiftBench(246353424, 1000000);"));
    assert_eq!(xr as u64, vm_xr.bits());
    println!(
        "[wasmtime 51] xorshiftBench(1_000_000) = {} in {:.3} ms",
        unbox_i32(xr).unwrap(),
        elapsed.as_secs_f64() * 1000.0
    );
}

#[test]
fn test_conditionals_loops_switch_short_circuit_and_br_table_parity() {
    let src = r#"
        function complexControlFlow(n) {
            let acc = 0;
            for (let i = 0; i < n; i++) {
                if (i % 7 === 0) {
                    continue;
                }
                if (i > 200) {
                    break;
                }
                switch (i % 4) {
                    case 0:
                        acc += i * 2;
                        break;
                    case 1:
                        acc += i;
                        // intentional fallthrough!
                    case 2:
                        acc += 3;
                        break;
                    default:
                        acc -= i;
                }
            }
            let k = 0;
            do {
                acc += k;
                k++;
            } while (k < 5);
            return acc;
        }

        function logicOps(a, b, c) {
            let x = a ?? b;
            let y = (x > 0 && c > 0) ? (x + c) : (x || c);
            return y;
        }

        function eqChecks(a, b) {
            return (a == b) ? 1 : 0;
        }
    "#;
    let (prog, interner) = parse_and_compile(src);

    // Compare Structured lowering vs forced `br_table` lowering AND against `kodra-vm`!
    let rep_struct =
        compile_program_to_wasm_detailed(&prog, &interner, CompileOptions::default()).unwrap();
    let rep_brtable = compile_program_to_wasm_detailed(
        &prog,
        &interner,
        CompileOptions {
            enable_i32_fast_path: false,
            force_br_table: true,
        },
    )
    .unwrap();

    for info in &rep_struct.exports {
        assert_eq!(info.strategy, LowerStrategy::Structured);
    }
    for info in &rep_brtable.exports {
        assert_eq!(info.strategy, LowerStrategy::BrTable);
    }

    let (mut s1, i1) = load_wasm(&rep_struct.wasm_bytes);
    let (mut s2, i2) = load_wasm(&rep_brtable.wasm_bytes);

    let f1 = i1
        .get_typed_func::<i64, i64>(&mut s1, "complexControlFlow")
        .unwrap();
    let f2 = i2
        .get_typed_func::<i64, i64>(&mut s2, "complexControlFlow")
        .unwrap();

    for n in [0, 1, 10, 50, 300] {
        let r1 = f1.call(&mut s1, box_i32(n)).unwrap();
        let r2 = f2.call(&mut s2, box_i32(n)).unwrap();
        let vm_r = eval_vm(&format!("{src}\ncomplexControlFlow({n});"));
        assert_eq!(r1, r2, "structured vs br_table mismatch for n={n}");
        assert_eq!(r1 as u64, vm_r.bits(), "wasm vs kodra-vm mismatch for n={n}");
    }

    let logic = i1
        .get_typed_func::<(i64, i64, i64), i64>(&mut s1, "logicOps")
        .unwrap();
    assert_eq!(
        unbox_i32(logic.call(&mut s1, (box_null(), box_i32(10), box_i32(5))).unwrap()),
        Some(15)
    );
    assert_eq!(
        unbox_i32(logic.call(&mut s1, (box_undefined(), box_i32(0), box_i32(7))).unwrap()),
        Some(7)
    );
    assert_eq!(
        unbox_i32(logic.call(&mut s1, (box_i32(4), box_i32(99), box_i32(-2))).unwrap()),
        Some(4)
    );

    let eq = i1
        .get_typed_func::<(i64, i64), i64>(&mut s1, "eqChecks")
        .unwrap();
    assert_eq!(unbox_i32(eq.call(&mut s1, (box_null(), box_undefined())).unwrap()), Some(1));
    assert_eq!(unbox_i32(eq.call(&mut s1, (box_null(), box_i32(0))).unwrap()), Some(0));
    assert_eq!(unbox_i32(eq.call(&mut s1, (box_bool(true), box_i32(1))).unwrap()), Some(1));
    assert_eq!(unbox_i32(eq.call(&mut s1, (box_bool(false), box_i32(0))).unwrap()), Some(1));
}

#[test]
fn test_multi_function_module_mutual_recursion_and_ineligible_skip() {
    let src = r#"
        function isEven(n) {
            if (n === 0) return true;
            return isOdd(n - 1);
        }

        function isOdd(n) {
            if (n === 0) return false;
            return isEven(n - 1);
        }

        function square(x) {
            return x * x;
        }

        function sumOfSquares(n) {
            let s = 0;
            for (let i = 1; i <= n; i++) {
                s += square(i);
            }
            return s;
        }

        function addBig(a, b) {
            return a + b;
        }

        // Ineligible (allocates heap object) - should be skipped by compile_program_to_wasm
        function makeObj(x) {
            return { value: x };
        }
    "#;
    let (prog, interner) = parse_and_compile(src);
    let report =
        compile_program_to_wasm_detailed(&prog, &interner, CompileOptions::default()).unwrap();

    let exported_names: Vec<&str> = report.exports.iter().map(|e| e.name.as_str()).collect();
    assert!(exported_names.contains(&"isEven"));
    assert!(exported_names.contains(&"isOdd"));
    assert!(exported_names.contains(&"square"));
    assert!(exported_names.contains(&"sumOfSquares"));
    assert!(exported_names.contains(&"addBig"));
    assert!(!exported_names.contains(&"makeObj"));

    let (mut store, instance) = load_wasm(&report.wasm_bytes);

    let is_even = instance
        .get_typed_func::<i64, i64>(&mut store, "isEven")
        .unwrap();
    let is_odd = instance
        .get_typed_func::<i64, i64>(&mut store, "isOdd")
        .unwrap();
    assert_eq!(unbox_bool(is_even.call(&mut store, box_i32(42)).unwrap()), Some(true));
    assert_eq!(unbox_bool(is_even.call(&mut store, box_i32(43)).unwrap()), Some(false));
    assert_eq!(unbox_bool(is_odd.call(&mut store, box_i32(43)).unwrap()), Some(true));

    let sos = instance
        .get_typed_func::<i64, i64>(&mut store, "sumOfSquares")
        .unwrap();
    let res = sos.call(&mut store, box_i32(100)).unwrap();
    let vm_res = eval_vm(&format!("{src}\nsumOfSquares(100);"));
    assert_eq!(res as u64, vm_res.bits());
    assert_eq!(unbox_i32(res), Some(338_350));

    // Verify speculative i32 overflow bailout on addBig
    let add_big = instance
        .get_typed_func::<(i64, i64), i64>(&mut store, "addBig")
        .unwrap();
    let ovf = add_big
        .call(&mut store, (box_i32(2_000_000_000), box_i32(1_000_000_000)))
        .unwrap();
    assert_eq!(unbox_number(ovf), Some(3_000_000_000.0));
    let flt = add_big
        .call(&mut store, (box_f64(1.5), box_f64(2.25)))
        .unwrap();
    assert_eq!(unbox_number(flt), Some(3.75));

    // Verify compile_chunk_to_wasm explicitly rejects makeObj with UnsupportedOpcode
    let obj_idx = find_chunk(&prog, &interner, "makeObj");
    let err = compile_chunk_to_wasm(&prog, obj_idx).unwrap_err();
    assert!(matches!(err, WasmAotError::UnsupportedOpcode { .. }), "unexpected err: {err:?}");

    // Verify out-of-range chunk index error
    let oob = compile_chunk_to_wasm(&prog, 9999).unwrap_err();
    assert_eq!(oob, WasmAotError::InvalidChunkIndex(9999));
}

#[test]
fn test_default_params_nested_helpers_and_arrows() {
    let src = r#"
        function addDef(a, b = 10) {
            return a + b;
        }

        function outer(n) {
            function dbl(x) {
                return x * 2;
            }
            return dbl(n) + 1;
        }

        const triple = (x) => x * 3;
    "#;

    let report = compile_js_to_wasm(src).expect("compile_js_to_wasm failed");
    let (mut store, instance) = load_wasm(&report.wasm_bytes);

    let add_def = instance
        .get_typed_func::<(i64, i64), i64>(&mut store, "addDef")
        .unwrap();
    assert_eq!(
        unbox_i32(add_def.call(&mut store, (box_i32(5), box_undefined())).unwrap()),
        Some(15)
    );
    assert_eq!(
        unbox_i32(add_def.call(&mut store, (box_i32(5), box_i32(20))).unwrap()),
        Some(25)
    );

    let outer = instance
        .get_typed_func::<i64, i64>(&mut store, "outer")
        .unwrap();
    assert_eq!(unbox_i32(outer.call(&mut store, box_i32(21)).unwrap()), Some(43));

    let triple = instance
        .get_typed_func::<i64, i64>(&mut store, "triple")
        .unwrap();
    assert_eq!(unbox_i32(triple.call(&mut store, box_i32(14)).unwrap()), Some(42));
}

#[test]
fn test_irreducible_cfg_automatic_br_table_fallback() {
    // Hand-craft a textbook irreducible CFG (two-entry cycle: Entry -> Left, Entry -> Right, Left <-> Right):
    //   r0 = start_right (bool/int), r1 = acc, r2 = limit
    //   0: JumpIfTrue r0 -> 4
    //   1: AddIntImm r1, r1, 1      // Left: acc += 1
    //   2: LtJumpFalse r1, r2 -> 7  // if !(acc < limit) return acc
    //   3: Jump -> 4                // Left -> Right
    //   4: AddIntImm r1, r1, 2      // Right: acc += 2
    //   5: LtJumpFalse r1, r2 -> 7  // if !(acc < limit) return acc
    //   6: Jump -> 1                // Right -> Left
    //   7: Return r1
    let mut chunk = kodra_bytecode::ChunkBuilder::new(None);
    chunk.param_count = 3;
    chunk.max_regs = 3;
    chunk.code = vec![
        Instr::imm_u32(Op::JumpIfTrue, 0, 4),
        Instr::new(Op::AddIntImm, 1, 1, 1),
        Instr::new(Op::LtJumpFalse, 1, 2, 7),
        Instr::imm_u32(Op::Jump, 0, 4),
        Instr::new(Op::AddIntImm, 1, 1, 2),
        Instr::new(Op::LtJumpFalse, 1, 2, 7),
        Instr::imm_u32(Op::Jump, 0, 1),
        Instr::new(Op::Return, 0, 1, 0),
    ];
    let prog = CompiledProgram {
        chunks: vec![chunk.finish()],
    };

    let report =
        compile_chunk_to_wasm_with_options(&prog, 0, "irred", CompileOptions::default()).unwrap();
    assert_eq!(
        report.exports[0].strategy,
        LowerStrategy::BrTable,
        "irreducible CFG must automatically lower via BrTable"
    );

    let (mut store, instance) = load_wasm(&report.wasm_bytes);
    let irred = instance
        .get_typed_func::<(i64, i64, i64), i64>(&mut store, "irred")
        .unwrap();

    // Start Left (r0 = 0, acc = 0, limit = 10): 0 -> +1(1) -> +2(3) -> +1(4) -> +2(6) -> +1(7) -> +2(9) -> +1(10) -> return 10
    assert_eq!(
        unbox_i32(irred.call(&mut store, (box_i32(0), box_i32(0), box_i32(10))).unwrap()),
        Some(10)
    );
    // Start Right (r0 = 1, acc = 0, limit = 10): 0 -> +2(2) -> +1(3) -> +2(5) -> +1(6) -> +2(8) -> +1(9) -> +2(11) -> return 11
    assert_eq!(
        unbox_i32(irred.call(&mut store, (box_i32(1), box_i32(0), box_i32(10))).unwrap()),
        Some(11)
    );
}

#[test]
fn test_gcd_batch_benchmark() {
    let src = r#"
        function gcd(a, b) {
            while (b !== 0) {
                let t = b;
                b = a % b;
                a = t;
            }
            return a;
        }
        function gcdSum(n) {
            let total = 0;
            for (let i = 1; i <= n; i++) {
                total += gcd(i * 1071, 4620);
            }
            return total;
        }
    "#;
    let (prog, interner) = parse_and_compile(src);
    let wasm = compile_program_to_wasm(&prog, &interner).unwrap();
    let (mut store, instance) = load_wasm(&wasm);
    let gcd_sum = instance
        .get_typed_func::<i64, i64>(&mut store, "gcdSum")
        .unwrap();

    let t0 = Instant::now();
    let res = gcd_sum.call(&mut store, box_i32(100_000)).unwrap();
    let elapsed = t0.elapsed();

    let vm_res = eval_vm(&format!("{src}\ngcdSum(100000);"));
    assert_eq!(res as u64, vm_res.bits());
    println!(
        "[wasmtime 51] gcdSum(100_000) = {} in {:.3} ms",
        unbox_i32(res).unwrap(),
        elapsed.as_secs_f64() * 1000.0
    );
}

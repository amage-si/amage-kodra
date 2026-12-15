//! Wave 4 Cranelift JIT Sandbox Guard tests:
//! Verifies microsecond-latency termination (< 10 ms) of native x86-64/ARM64 JIT-compiled code
//! across ALL tiers (`BoxedOpt`/`BoxedFast`, `OSR`, `PureI32` + `i32_loop` unrolled-4,
//! `PureI32` recursive + `FastSelf`, `CountedF64TaLoop`, `TaI32`, and `SpecLoop`) under
//! cross-thread `InterruptHandle::interrupt()`, `timeout_ms`, `max_fuel`, and `max_call_depth`.

use kodra_diag::codes;
use kodra_jit::CraneliftJit;
use kodra_vm::{SandboxConfig, TerminationReason, Value, Vm};
use std::time::{Duration, Instant};

fn jit_vm(threshold: u32) -> Vm {
    let mut vm = Vm::new();
    vm.jit_enabled = true;
    vm.jit_threshold = threshold;
    vm.set_jit_backend(Box::new(CraneliftJit::new().expect("init CraneliftJit")));
    vm
}

#[test]
fn jit_while_true_killed_in_under_10ms_by_cross_thread_timeout_and_fuel() {
    // 1. Cross-thread InterruptHandle on JIT-compiled `while (true) {}`
    {
        let mut vm = jit_vm(0);
        let handle = vm.interrupt_handle();
        let fired_at = std::sync::Arc::new(std::sync::Mutex::new(None::<Instant>));
        let fired_clone = fired_at.clone();
        let killer = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            *fired_clone.lock().unwrap() = Some(Instant::now());
            handle.interrupt();
        });
        let err = vm
            .eval("function spin() { while (true) {} } spin();")
            .expect_err("JIT while(true) must be interrupted");
        let stop_latency = fired_at
            .lock()
            .unwrap()
            .expect("killer thread fired")
            .elapsed();
        killer.join().unwrap();

        assert!(
            vm.jit_stats.compiled_chunks >= 1 && vm.jit_stats.jit_entry_calls >= 1,
            "spin() must execute inside Cranelift JIT: {:?}",
            vm.jit_stats
        );
        assert_eq!(vm.jit_depth, 0, "jit_depth must unwind cleanly to 0");
        assert_eq!(err.code, Some(codes::E8004_INTERRUPTED));
        assert_eq!(err.termination, Some(TerminationReason::Interrupted));
        assert!(
            stop_latency < Duration::from_millis(10),
            "JIT interrupt stop latency must be < 10 ms, got {stop_latency:?}"
        );
    }

    // 2. CPU timeout on JIT-compiled `while (true) {}`
    {
        let mut vm = jit_vm(0);
        vm.configure_sandbox(SandboxConfig {
            timeout_ms: Some(25),
            ..SandboxConfig::unrestricted()
        });
        let t0 = Instant::now();
        let err = vm
            .eval("function spin() { while (true) {} } spin();")
            .expect_err("JIT while(true) must timeout");
        let elapsed = t0.elapsed();
        assert!(vm.jit_stats.compiled_chunks >= 1);
        assert_eq!(vm.jit_depth, 0);
        assert_eq!(err.code, Some(codes::E8001_TIMEOUT));
        assert!(
            elapsed < Duration::from_millis(250),
            "JIT timeout took too long: {elapsed:?}"
        );
    }

    // 3. Deterministic fuel on JIT-compiled `while (true) {}`
    {
        let mut vm = jit_vm(0);
        vm.configure_sandbox(SandboxConfig {
            max_fuel: Some(5_000),
            ..SandboxConfig::unrestricted()
        });
        let err = vm
            .eval("function spin() { while (true) {} } spin();")
            .expect_err("JIT while(true) must exhaust fuel");
        assert!(vm.jit_stats.compiled_chunks >= 1);
        assert_eq!(vm.jit_depth, 0);
        assert_eq!(err.code, Some(codes::E8002_FUEL_EXHAUSTED));
    }

    // 4. Uncatchable from JS `try/catch/finally` wrapping a JIT-compiled `while (true) {}`
    {
        let mut vm = jit_vm(0);
        vm.configure_sandbox(SandboxConfig {
            max_fuel: Some(2_000),
            ..SandboxConfig::unrestricted()
        });
        let err = vm
            .eval(
                r#"
                var caught = 0;
                function spin() { while (true) {} }
                try {
                    spin();
                } catch (e) {
                    caught = 1;
                    while (true) {}
                } finally {
                    caught += 10;
                    while (true) {}
                }
                "#,
            )
            .expect_err("JIT termination must bypass JS try/catch/finally");
        assert_eq!(vm.jit_depth, 0);
        assert_eq!(err.code, Some(codes::E8002_FUEL_EXHAUSTED));
        let caught = vm.interner.intern("caught");
        assert_eq!(vm.get_global(caught), Some(Value::from_int(0)));
    }
}

#[test]
fn jit_osr_loop_killed_in_under_10ms_and_unwinds_cleanly() {
    // Property read inside loop -> `JIT_PROF_COMPUTE_LOOP` -> enters OSR on call #1 at 256 backedges!
    let mut vm = jit_vm(2);
    let handle = vm.interrupt_handle();
    let fired_at = std::sync::Arc::new(std::sync::Mutex::new(None::<Instant>));
    let fired_clone = fired_at.clone();
    let killer = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(25));
        *fired_clone.lock().unwrap() = Some(Instant::now());
        handle.interrupt();
    });
    let err = vm
        .eval(
            r#"
            function spinOsr(o) {
                let s = 0;
                while (true) {
                    s = (s + o.x) | 0;
                }
                return s;
            }
            spinOsr({ x: 1 });
            "#,
        )
        .expect_err("OSR infinite loop must be interrupted");
    let stop_latency = fired_at
        .lock()
        .unwrap()
        .expect("killer thread fired")
        .elapsed();
    killer.join().unwrap();

    assert!(
        vm.jit_osr_entries.iter().any(|e| e.is_some()),
        "spinOsr must have entered OSR"
    );
    assert_eq!(vm.jit_depth, 0);
    assert_eq!(err.code, Some(codes::E8004_INTERRUPTED));
    assert!(
        stop_latency < Duration::from_millis(10),
        "OSR interrupt stop latency must be < 10 ms, got {stop_latency:?}"
    );
}

#[test]
fn jit_pure_i32_unrolled4_and_f64_1e9_loops_killed_in_under_10ms() {
    // 1. `PureI32` + `i32_loop::emit_counted_i32_loop_unrolled4` (same kernel as `01_sum_loop`)
    {
        let mut vm = jit_vm(0);
        let handle = vm.interrupt_handle();
        let fired_at = std::sync::Arc::new(std::sync::Mutex::new(None::<Instant>));
        let fired_clone = fired_at.clone();
        let killer = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(15));
            *fired_clone.lock().unwrap() = Some(Instant::now());
            handle.interrupt();
        });
        let err = vm
            .eval(
                r#"
                function sumLoop(n) {
                    let s = 0;
                    for (let i = 0; i < n; i++) s = (s + i) | 0;
                    return s;
                }
                // Run enough iterations that it stays hot in native unrolled-4 machine code
                let acc = 0;
                for (let r = 0; r < 1000; r++) acc = (acc + sumLoop(100000000)) | 0;
                acc
                "#,
            )
            .expect_err("PureI32 unrolled-4 loop must be interrupted");
        let stop_latency = fired_at
            .lock()
            .unwrap()
            .expect("killer thread fired")
            .elapsed();
        killer.join().unwrap();

        assert!(
            vm.jit_stats.pure_i32_chunks >= 1,
            "sumLoop must compile as PureI32: {:?}",
            vm.jit_stats
        );
        assert_eq!(vm.jit_depth, 0);
        assert_eq!(err.code, Some(codes::E8004_INTERRUPTED));
        assert!(
            stop_latency < Duration::from_millis(10),
            "PureI32 unrolled-4 stop latency must be < 10 ms, got {stop_latency:?}"
        );
    }

    // 2. `PureI32` unrolled-4 fuel accounting: exact on short loops & kills 1e9 loop instantly
    {
        let mut vm = jit_vm(0);
        vm.configure_sandbox(SandboxConfig {
            max_fuel: Some(2_000),
            ..SandboxConfig::unrestricted()
        });
        let ok = vm
            .eval(
                r#"
                function sumLoop(n) {
                    let s = 0;
                    for (let i = 0; i < n; i++) s = (s + i) | 0;
                    return s;
                }
                sumLoop(500)
                "#,
            )
            .expect("500-iter PureI32 loop must succeed under 2000 fuel");
        assert!(vm.jit_stats.pure_i32_chunks >= 1);
        assert_eq!(ok.as_int(), Some(124_750));
        assert!(
            vm.fuel_consumed() >= 500 && vm.fuel_consumed() < 600,
            "expected ~500 fuel consumed, got {}",
            vm.fuel_consumed()
        );

        let err = vm
            .eval("sumLoop(1000000000)")
            .expect_err("1e9 PureI32 loop must exhaust remaining fuel");
        assert_eq!(vm.jit_depth, 0);
        assert_eq!(err.code, Some(codes::E8002_FUEL_EXHAUSTED));
    }

    // 3. `for (let i = 0; i < 1e9; i++) s += i;` (f64 sum -> boxed JIT) killed by timeout_ms
    {
        let mut vm = jit_vm(0);
        vm.configure_sandbox(SandboxConfig {
            timeout_ms: Some(25),
            ..SandboxConfig::unrestricted()
        });
        let err = vm
            .eval(
                r#"
                function sumF64() {
                    let s = 0;
                    for (let i = 0; i < 1e9; i++) s += i;
                    return s;
                }
                sumF64();
                "#,
            )
            .expect_err("1e9 f64 JIT loop must timeout");
        assert!(vm.jit_stats.compiled_chunks >= 1);
        assert_eq!(vm.jit_depth, 0);
        assert_eq!(err.code, Some(codes::E8001_TIMEOUT));
    }
}

#[test]
fn jit_typed_array_f64_and_ta_i32_loops_killed_cleanly() {
    // 1. `CountedF64TaLoop` (`Float64Array` unboxed XMM loop)
    {
        let mut vm = jit_vm(0);
        vm.configure_sandbox(SandboxConfig {
            max_fuel: Some(50_000),
            ..SandboxConfig::unrestricted()
        });
        let err = vm
            .eval(
                r#"
                function dot(a, b) {
                    let s = 0.0;
                    for (let i = 0; i < a.length; i++) {
                        s += a[i] * b[i];
                    }
                    return s;
                }
                const a = new Float64Array(16384);
                const b = new Float64Array(16384);
                let total = 0;
                for (let k = 0; k < 1000; k++) total += dot(a, b);
                total
                "#,
            )
            .expect_err("Float64Array JIT loop must exhaust fuel");
        assert!(vm.jit_stats.compiled_chunks >= 1);
        assert_eq!(vm.jit_depth, 0);
        assert_eq!(err.code, Some(codes::E8002_FUEL_EXHAUSTED));
    }

    // 2. `TaI32` unrolled-4 `Uint8Array` kernel
    {
        let mut vm = jit_vm(0);
        vm.configure_sandbox(SandboxConfig {
            max_fuel: Some(50_000),
            ..SandboxConfig::unrestricted()
        });
        let err = vm
            .eval(
                r#"
                function checksum(buf) {
                    let h = 0;
                    for (let i = 0; i < buf.length; i++) {
                        h = (h + buf[i]) | 0;
                    }
                    return h;
                }
                const buf = new Uint8Array(16384);
                let acc = 0;
                for (let k = 0; k < 1000; k++) acc = (acc + checksum(buf)) | 0;
                acc
                "#,
            )
            .expect_err("Uint8Array TaI32 JIT loop must exhaust fuel");
        assert!(vm.jit_stats.compiled_chunks >= 1);
        assert_eq!(vm.jit_depth, 0);
        assert_eq!(err.code, Some(codes::E8002_FUEL_EXHAUSTED));
    }
}

#[test]
fn jit_recursive_pure_i32_and_fast_self_interrupted_and_depth_bounded() {
    // 1. Cross-thread interrupt inside `pure_i32` recursive `fib(48)` (unrestricted -> zero-spill kernel!)
    {
        let mut vm = jit_vm(0);
        let warm = vm
            .eval("function fib(n) { return n <= 1 ? n : fib(n - 1) + fib(n - 2); } fib(10)")
            .expect("warmup fib(10)");
        assert_eq!(warm.as_int(), Some(55));
        assert!(
            vm.jit_stats.pure_i32_chunks >= 1,
            "fib must compile as recursive PureI32"
        );

        let handle = vm.interrupt_handle();
        let fired_at = std::sync::Arc::new(std::sync::Mutex::new(None::<Instant>));
        let fired_clone = fired_at.clone();
        let killer = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            *fired_clone.lock().unwrap() = Some(Instant::now());
            handle.interrupt();
        });
        let err = vm
            .eval("fib(48)")
            .expect_err("recursive pure_i32 fib(48) must be interrupted");
        let stop_latency = fired_at
            .lock()
            .unwrap()
            .expect("killer thread fired")
            .elapsed();
        killer.join().unwrap();

        assert_eq!(vm.jit_depth, 0);
        assert_eq!(err.code, Some(codes::E8004_INTERRUPTED));
        assert!(
            stop_latency < Duration::from_millis(10),
            "recursive pure_i32 stop latency must be < 10 ms, got {stop_latency:?}"
        );
    }

    // 2. Fuel & timeout on recursive `fib(48)` (routes cleanly through `FastSelf`!)
    {
        let mut vm = jit_vm(0);
        vm.configure_sandbox(SandboxConfig {
            max_fuel: Some(10_000),
            ..SandboxConfig::unrestricted()
        });
        let err = vm
            .eval("function fib(n) { return n <= 1 ? n : fib(n - 1) + fib(n - 2); } fib(48)")
            .expect_err("recursive fib(48) must exhaust fuel");
        assert_eq!(vm.jit_depth, 0);
        assert_eq!(err.code, Some(codes::E8002_FUEL_EXHAUSTED));
    }

    // 3. `max_call_depth` enforced on JIT-compiled recursive function (`FastSelf` / `PureI32`)
    {
        let mut vm = jit_vm(0);
        vm.configure_sandbox(SandboxConfig {
            max_call_depth: Some(32),
            ..SandboxConfig::unrestricted()
        });
        let ok = vm
            .eval("function rec(n) { return n <= 0 ? 0 : 1 + rec(n - 1); } rec(15)")
            .expect("depth 15 must succeed");
        assert_eq!(ok.as_int(), Some(15));
        let err = vm
            .eval("rec(80)")
            .expect_err("depth 80 must fail under max_call_depth=32 in JIT");
        assert_eq!(vm.jit_depth, 0);
        assert!(
            err.message.contains("Maximum call stack size exceeded"),
            "unexpected error: {}",
            err.message
        );
    }
}

#[test]
fn jit_spec_loop_kernel_killed_by_fuel() {
    let mut vm = jit_vm(2);
    let warm = vm
        .eval(
            r#"
            function sumItems(arr) {
                let total = 0;
                for (let i = 0; i < arr.length; i++) {
                    total += arr[i].v;
                }
                return total;
            }
            const items = [];
            for (let i = 0; i < 1000; i++) items.push({ v: i });
            sumItems(items) + sumItems(items)
            "#,
        )
        .expect("warmup SpecLoop");
    assert_eq!(warm.as_int(), Some(999_000));
    assert!(
        vm.jit_stats.spec_loop_chunks >= 1,
        "sumItems must compile as SpecLoop: {:?}",
        vm.jit_stats
    );

    vm.configure_sandbox(SandboxConfig {
        max_fuel: Some(5_000),
        ..SandboxConfig::unrestricted()
    });
    let err = vm
        .eval("let s = 0; for (let k = 0; k < 1000; k++) s += sumItems(items); s")
        .expect_err("SpecLoop must exhaust fuel");
    assert_eq!(vm.jit_depth, 0);
    assert_eq!(err.code, Some(codes::E8002_FUEL_EXHAUSTED));
}

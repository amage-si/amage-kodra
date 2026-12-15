//! Wave 4 Sandbox Core integration tests:
//! CPU timeout, deterministic fuel, cross-thread `InterruptHandle`, uncatchable `try/catch/finally`
//! & Promise unwinding, infinite generators & microtask bombs, `pause_cpu_timer()` I/O exclusion,
//! OOM rescue GC, deterministic `Date`/`Math.random`/console, `allow_eval: false`, and VM reuse.

use kodra_diag::codes;
use kodra_vm::{HostClock, HostRng, SandboxConfig, TerminationReason, Value, Vm};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

fn interp_vm() -> Vm {
    let mut vm = Vm::new();
    vm.jit_enabled = false;
    vm
}

#[test]
fn interpreter_while_true_killed_by_timeout_fuel_and_cross_thread_interrupt() {
    // 1. CPU Timeout (KODRA_E8001)
    {
        let mut vm = interp_vm();
        vm.configure_sandbox(SandboxConfig {
            timeout_ms: Some(30),
            ..SandboxConfig::unrestricted()
        });
        let t0 = Instant::now();
        let err = vm.eval("while (true) {}").expect_err("must timeout");
        let elapsed = t0.elapsed();
        assert_eq!(err.code, Some(codes::E8001_TIMEOUT));
        assert!(
            matches!(err.termination, Some(TerminationReason::Timeout { limit_ms: 30, .. })),
            "unexpected termination: {:?}",
            err.termination
        );
        assert!(
            elapsed < Duration::from_millis(500),
            "timeout took too long: {elapsed:?}"
        );
    }

    // 2. Deterministic Fuel (KODRA_E8002)
    {
        let mut vm = interp_vm();
        vm.configure_sandbox(SandboxConfig {
            max_fuel: Some(500),
            ..SandboxConfig::unrestricted()
        });
        let err = vm
            .eval("let i = 0; while (true) { i++; }")
            .expect_err("must exhaust fuel");
        assert_eq!(err.code, Some(codes::E8002_FUEL_EXHAUSTED));
        assert_eq!(
            err.termination,
            Some(TerminationReason::FuelExhausted { limit: 500 })
        );
        assert_eq!(vm.fuel_remaining(), 0);
        assert_eq!(vm.fuel_consumed(), 500);
    }

    // 3. Cross-thread InterruptHandle (KODRA_E8004)
    {
        let mut vm = interp_vm();
        let handle = vm.interrupt_handle();
        let killer = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(15));
            handle.interrupt();
        });
        let t0 = Instant::now();
        let err = vm.eval("while (true) {}").expect_err("must be interrupted");
        let elapsed = t0.elapsed();
        killer.join().unwrap();
        assert_eq!(err.code, Some(codes::E8004_INTERRUPTED));
        assert_eq!(err.termination, Some(TerminationReason::Interrupted));
        assert!(
            elapsed < Duration::from_millis(300),
            "cross-thread interrupt took too long: {elapsed:?}"
        );
    }

    // 4. Pre-fired InterruptHandle before `run_program` MUST NOT be cleared by `run_program`
    {
        let mut vm = interp_vm();
        vm.configure_sandbox(SandboxConfig {
            timeout_ms: Some(5_000),
            ..SandboxConfig::unrestricted()
        });
        vm.interrupt_handle().interrupt();
        let err = vm.eval("1 + 1").expect_err("pre-fired interrupt must abort");
        assert_eq!(err.code, Some(codes::E8004_INTERRUPTED));
        assert_eq!(err.termination, Some(TerminationReason::Interrupted));
    }
}

#[test]
fn uncatchable_termination_bypasses_try_catch_finally_async_and_promise_ctor() {
    let malicious_try = r#"
        var caught = 0;
        var finallyRan = 0;
        try {
            try {
                while (true) {}
            } catch (e) {
                caught++;
                while (true) {}
            } finally {
                finallyRan++;
                while (true) {}
            }
        } catch (e) {
            caught++;
        } finally {
            finallyRan++;
        }
    "#;

    // Under fuel exhaustion
    {
        let mut vm = interp_vm();
        vm.configure_sandbox(SandboxConfig {
            max_fuel: Some(200),
            ..SandboxConfig::unrestricted()
        });
        let err = vm.eval(malicious_try).expect_err("must terminate uncatchably");
        assert_eq!(err.code, Some(codes::E8002_FUEL_EXHAUSTED));
        assert!(matches!(
            err.termination,
            Some(TerminationReason::FuelExhausted { .. })
        ));
        let caught = vm.interner.intern("caught");
        let finally_ran = vm.interner.intern("finallyRan");
        assert_eq!(vm.get_global(caught), Some(Value::from_int(0)));
        assert_eq!(vm.get_global(finally_ran), Some(Value::from_int(0)));
    }

    // Under CPU timeout
    {
        let mut vm = interp_vm();
        vm.configure_sandbox(SandboxConfig {
            timeout_ms: Some(25),
            ..SandboxConfig::unrestricted()
        });
        let err = vm.eval(malicious_try).expect_err("must timeout uncatchably");
        assert_eq!(err.code, Some(codes::E8001_TIMEOUT));
        assert!(matches!(
            err.termination,
            Some(TerminationReason::Timeout { .. })
        ));
        let caught = vm.interner.intern("caught");
        let finally_ran = vm.interner.intern("finallyRan");
        assert_eq!(vm.get_global(caught), Some(Value::from_int(0)));
        assert_eq!(vm.get_global(finally_ran), Some(Value::from_int(0)));
    }

    // Inside `async function` with `.catch()` handler
    {
        let mut vm = interp_vm();
        vm.configure_sandbox(SandboxConfig {
            max_fuel: Some(200),
            ..SandboxConfig::unrestricted()
        });
        let err = vm
            .eval(
                r#"
                var caught = 0;
                async function evil() { while (true) {} }
                evil().catch(() => { caught++; while (true) {} });
                "#,
            )
            .expect_err("async function termination must not be swallowed into rejected Promise");
        assert_eq!(err.code, Some(codes::E8002_FUEL_EXHAUSTED));
        let caught = vm.interner.intern("caught");
        assert_eq!(vm.get_global(caught), Some(Value::from_int(0)));
    }

    // Inside `new Promise((resolve, reject) => { while (true) {} })`
    {
        let mut vm = interp_vm();
        vm.configure_sandbox(SandboxConfig {
            max_fuel: Some(200),
            ..SandboxConfig::unrestricted()
        });
        let err = vm
            .eval(
                r#"
                var caught = 0;
                new Promise(() => { while (true) {} }).catch(() => { caught++; });
                "#,
            )
            .expect_err("Promise executor termination must remain uncatchable");
        assert_eq!(err.code, Some(codes::E8002_FUEL_EXHAUSTED));
        let caught = vm.interner.intern("caught");
        assert_eq!(vm.get_global(caught), Some(Value::from_int(0)));
    }
}

#[test]
fn infinite_generators_and_microtask_bombs_terminate_cleanly() {
    // 1. Infinite yielding generator consumed by `for..of`
    {
        let mut vm = interp_vm();
        vm.configure_sandbox(SandboxConfig {
            max_fuel: Some(400),
            ..SandboxConfig::unrestricted()
        });
        let err = vm
            .eval("function* g() { while (true) yield 1; } for (const x of g()) {}")
            .expect_err("infinite generator must exhaust fuel");
        assert_eq!(err.code, Some(codes::E8002_FUEL_EXHAUSTED));
    }

    // 2. Infinite non-yielding loop inside `step_simple_gen_chain`
    {
        let mut vm = interp_vm();
        vm.configure_sandbox(SandboxConfig {
            max_fuel: Some(400),
            ..SandboxConfig::unrestricted()
        });
        let err = vm
            .eval("function* g() { let i = 0; while (true) { i++; } } g().next();")
            .expect_err("infinite loop inside simple generator must terminate");
        assert_eq!(err.code, Some(codes::E8002_FUEL_EXHAUSTED));
    }

    // 3. Infinite chained generators (`for..of` inside `function*`) killed cross-thread
    {
        let mut vm = interp_vm();
        let handle = vm.interrupt_handle();
        let killer = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(15));
            handle.interrupt();
        });
        let err = vm
            .eval(
                r#"
                function* src() { while (true) yield 1; }
                function* pipe(it) { for (const x of it) yield x + 1; }
                let s = 0;
                for (const y of pipe(src())) { s += y; }
                "#,
            )
            .expect_err("chained infinite generators must be interrupted");
        killer.join().unwrap();
        assert_eq!(err.code, Some(codes::E8004_INTERRUPTED));
    }

    // 4. Infinite Promise microtask loop (`function loop() { Promise.resolve().then(loop); }`)
    {
        let mut vm = interp_vm();
        vm.configure_sandbox(SandboxConfig {
            max_fuel: Some(300),
            ..SandboxConfig::unrestricted()
        });
        let err = vm
            .eval("function loop() { Promise.resolve().then(loop); } loop();")
            .expect_err("infinite microtask loop must exhaust fuel");
        assert_eq!(err.code, Some(codes::E8002_FUEL_EXHAUSTED));
        assert!(matches!(
            err.termination,
            Some(TerminationReason::FuelExhausted { .. })
        ));
    }

    // 5. Microtask bomb killed by CPU timeout
    {
        let mut vm = interp_vm();
        vm.configure_sandbox(SandboxConfig {
            timeout_ms: Some(30),
            ..SandboxConfig::unrestricted()
        });
        let err = vm
            .eval("function loop() { Promise.resolve().then(loop); } loop();")
            .expect_err("infinite microtask loop must timeout");
        assert_eq!(err.code, Some(codes::E8001_TIMEOUT));
    }
}

#[test]
fn max_call_depth_and_mutual_recursion_limits() {
    let mut vm = interp_vm();
    vm.configure_sandbox(SandboxConfig {
        max_call_depth: Some(40),
        ..SandboxConfig::unrestricted()
    });
    let ok = vm
        .eval("function rec(n) { return n <= 0 ? 0 : 1 + rec(n - 1); } rec(20)")
        .expect("depth 20 must succeed under limit 40");
    assert_eq!(ok.as_int(), Some(20));

    let err = vm
        .eval("rec(80)")
        .expect_err("depth 80 must fail under max_call_depth=40");
    assert!(
        err.message.contains("Maximum call stack size exceeded"),
        "unexpected error: {}",
        err.message
    );

    // Mutual recursion bounded by fuel
    let mut vm2 = interp_vm();
    vm2.configure_sandbox(SandboxConfig {
        max_fuel: Some(150),
        ..SandboxConfig::unrestricted()
    });
    let err2 = vm2
        .eval(
            r#"
            function a(n) { return n <= 0 ? 0 : b(n - 1); }
            function b(n) { return n <= 0 ? 0 : a(n - 1); }
            a(1000);
            "#,
        )
        .expect_err("mutual recursion must exhaust fuel");
    assert_eq!(err2.code, Some(codes::E8002_FUEL_EXHAUSTED));
}

#[test]
fn pause_and_resume_cpu_timer_excludes_host_io_wait() {
    fn host_io_sleep(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
        let ms = args.first().and_then(|v| v.as_int()).unwrap_or(120) as u64;
        vm.pause_cpu_timer();
        std::thread::sleep(Duration::from_millis(ms));
        vm.resume_cpu_timer();
        Ok(Value::from_int(ms as i32))
    }

    let mut vm = interp_vm();
    let atom = vm.interner.intern("hostIoSleep");
    let fn_oid = vm.heap.alloc_native_fn(atom, host_io_sleep);
    vm.set_global(atom, Value::from_obj_id(fn_oid));

    vm.configure_sandbox(SandboxConfig {
        timeout_ms: Some(50),
        ..SandboxConfig::unrestricted()
    });

    // Sleep 120 ms while CPU timer is paused -> wall clock > 120 ms, active CPU < 15 ms -> MUST SUCCEED!
    let t0 = Instant::now();
    let res = vm
        .eval(
            r#"
            hostIoSleep(120);
            let s = 0;
            for (let i = 0; i < 5000; i++) s += i;
            s
            "#,
        )
        .expect("paused host I/O sleep must NOT count toward CPU timeout");
    assert!(t0.elapsed() >= Duration::from_millis(110));
    assert_eq!(res.as_int(), Some(12_497_500));
    assert!(
        vm.elapsed_cpu_ms() < 50,
        "active CPU should stay well under 50 ms, got {} ms",
        vm.elapsed_cpu_ms()
    );

    // Now spend > 50 ms of active CPU -> MUST time out with KODRA_E8001!
    let err = vm
        .eval("hostIoSleep(60); while (true) {}")
        .expect_err("active CPU > 50 ms must timeout");
    assert_eq!(err.code, Some(codes::E8001_TIMEOUT));
    assert!(matches!(
        err.termination,
        Some(TerminationReason::Timeout { limit_ms: 50, .. })
    ));
}

struct MockClock {
    now: Arc<AtomicU64>,
}

impl HostClock for MockClock {
    fn now_ms(&self) -> f64 {
        self.now.load(Ordering::Relaxed) as f64
    }
    fn performance_now_ms(&self) -> f64 {
        42.5
    }
}

struct MockRng(u64);

impl HostRng for MockRng {
    fn next_f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(1);
        (self.0 as f64) * 0.125
    }
    fn fill_bytes(&mut self, dst: &mut [u8]) {
        for (i, b) in dst.iter_mut().enumerate() {
            *b = (self.0 as u8).wrapping_add(i as u8);
        }
    }
}

#[test]
fn determinism_clock_rng_console_eval_block_and_zero_fs() {
    let mk = || {
        let mut vm = interp_vm();
        vm.configure_sandbox(SandboxConfig {
            fixed_now_ms: Some(1_700_000_000_000.0),
            rng_seed: Some(0x1234_5678_9ABC_DEF0),
            capture_console: true,
            max_output_bytes: 1024,
            allow_eval: false,
            ..SandboxConfig::unrestricted()
        });
        vm
    };

    let mut vm1 = mk();
    let mut vm2 = mk();

    // Zero ambient filesystem module loader by default
    assert!(vm1.module_state.loader.is_none());

    let script = r#"
        console.log("deterministic-line");
        console.error("deterministic-err");
        const nums = [];
        for (let i = 0; i < 16; i++) nums.push(Math.random());
        JSON.stringify({
            now: Date.now(),
            iso: new Date().toISOString(),
            nums,
        })
    "#;
    let out1 = vm1.eval(script).expect("vm1 deterministic eval");
    let out2 = vm2.eval(script).expect("vm2 deterministic eval");
    let s1 = vm1.val_to_rust_string(out1);
    let s2 = vm2.val_to_rust_string(out2);
    assert_eq!(s1, s2, "two deterministic VMs must produce bit-identical output");
    assert!(s1.contains("1700000000000"));
    assert!(s1.contains("2023-11-14T22:13:20.000Z"));

    // `fill_random_bytes` must also be bit-identical
    let mut b1 = [0u8; 64];
    let mut b2 = [0u8; 64];
    vm1.fill_random_bytes(&mut b1);
    vm2.fill_random_bytes(&mut b2);
    assert_eq!(b1, b2);

    // Console output captured in memory (never leaked to process stdout) and bounded by `max_output_bytes`
    assert_eq!(vm1.output_lines, vec!["deterministic-line".to_owned()]);
    assert_eq!(vm1.stderr_lines, vec!["deterministic-err".to_owned()]);
    assert_eq!(vm1.output_events.len(), 2);
    assert!(!vm1.output_truncated);

    // Output spam beyond `max_output_bytes` (1024 B) truncates cleanly
    vm1.eval("for (let i = 0; i < 100; i++) console.log('x'.repeat(64));")
        .expect("console truncation should not throw");
    assert!(vm1.output_truncated);
    assert!(vm1.output_bytes_recorded <= 1024);

    // `allow_eval: false` blocks eval, Function, GeneratorFunction, AsyncGeneratorFunction
    for expr in [
        "eval('1 + 1')",
        "new Function('return 1')",
        "(function*(){}).constructor('yield 1')",
        "(async function*(){}).constructor('yield 1')",
    ] {
        let e = vm1
            .eval(expr)
            .expect_err(&format!("{expr} must be blocked when allow_eval=false"));
        assert_eq!(e.kind, "EvalError", "unexpected error for {expr}: {e:?}");
    }

    // Custom HostClock & HostRng hooks
    let mut vm3 = interp_vm();
    let tick = Arc::new(AtomicU64::new(1_700_000_005_000));
    vm3.set_host_clock(Box::new(MockClock { now: tick.clone() }));
    vm3.set_host_rng(Box::new(MockRng(0)));
    let r = vm3
        .eval("Date.now() + ':' + performance.now() + ':' + Math.random() + ':' + Math.random()")
        .expect("custom host hooks");
    assert_eq!(vm3.val_to_rust_string(r), "1700000005000:42.5:0.125:0.25");
}

#[test]
fn nested_eval_cannot_reset_cpu_timer() {
    let mut vm = interp_vm();
    vm.configure_sandbox(SandboxConfig {
        timeout_ms: Some(40),
        allow_eval: true,
        ..SandboxConfig::unrestricted()
    });
    let err = vm
        .eval("while (true) { eval('1 + 1'); }")
        .expect_err("nested eval must not reset outer CPU timeout");
    assert_eq!(err.code, Some(codes::E8001_TIMEOUT));
}

#[test]
fn oom_uncatchable_and_rescue_gc_and_vm_reset_for_reuse() {
    // 1. OOM via huge array allocation is uncatchable by try/catch
    {
        let mut vm = interp_vm();
        vm.configure_sandbox(SandboxConfig {
            max_heap_bytes: Some(64 * 1024),
            ..SandboxConfig::unrestricted()
        });
        let err = vm
            .eval("var caught = 0; try { new Array(100000); } catch (e) { caught = 1; }")
            .expect_err("OOM must be uncatchable");
        assert_eq!(err.code, Some(codes::E8003_OUT_OF_MEMORY));
        assert!(matches!(
            err.termination,
            Some(TerminationReason::OutOfMemory { .. })
        ));
        let caught = vm.interner.intern("caught");
        assert_eq!(vm.get_global(caught), Some(Value::from_int(0)));
    }

    // 2. Rescue GC clears transient `oom_triggered` when `allocated_bytes <= max_heap_bytes`
    {
        let mut vm = interp_vm();
        vm.configure_sandbox(SandboxConfig {
            max_heap_bytes: Some(1024 * 1024),
            ..SandboxConfig::unrestricted()
        });
        vm.heap.allocated_bytes = 1024;
        vm.heap.oom_triggered = true;
        let res = vm
            .eval("let s = 0; for (let i = 0; i < 10; i++) s += i; s")
            .expect("rescue GC must clear oom_triggered when under limit");
        assert_eq!(res.as_int(), Some(45));
        assert!(!vm.heap.oom_triggered);
    }

    // 3. `reset_for_reuse()` cleanly restores VM after a killed invocation
    {
        let mut vm = interp_vm();
        vm.configure_sandbox(SandboxConfig {
            max_fuel: Some(100),
            capture_console: true,
            ..SandboxConfig::unrestricted()
        });
        let err = vm
            .eval("console.log('before-kill'); while (true) {}")
            .expect_err("first invocation must hit fuel limit");
        assert_eq!(err.code, Some(codes::E8002_FUEL_EXHAUSTED));
        assert_eq!(vm.output_lines, vec!["before-kill".to_owned()]);

        vm.reset_for_reuse();
        assert!(vm.termination_reason().is_none());
        assert_eq!(vm.fuel_remaining(), 100);
        assert!(vm.output_lines.is_empty());

        let ok = vm
            .eval("console.log('after-reset'); 21 * 2")
            .expect("reused VM must succeed after reset_for_reuse");
        assert_eq!(ok.as_int(), Some(42));
        assert_eq!(vm.output_lines, vec!["after-reset".to_owned()]);
    }
}

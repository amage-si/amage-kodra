use kodra_vm::sandbox::{SandboxConfig, TerminationReason};
use kodra_vm::{Value, Vm};
use kodra_wasm_aot::host::{WasmDynamicRuntime, WasmSandboxLimits, WasmSandboxedRuntime};
use std::time::{Duration, Instant};

#[test]
fn test_wasm_sandbox_fuel_cuts_infinite_loop_and_runs_normal_code() {
    let limits = WasmSandboxLimits {
        max_memory_bytes: 2 * 1024 * 1024,
        max_table_elements: 1_024,
        fuel: Some(50_000),
        epoch_deadline: None,
        vm_sandbox: None,
    };
    let runtime = WasmDynamicRuntime::new_sandboxed(limits).expect("new_sandboxed failed");
    let mut store = runtime.new_store(Vm::new()).expect("new_store failed");

    let js = r#"
        function add(a, b) {
            return a + b;
        }
        function spinForever() {
            let n = 0;
            while (true) {
                n = (n + 1) | 0;
            }
            return n;
        }
    "#;
    let (_report, inst) = runtime
        .compile_and_instantiate_js(&mut store, js, true)
        .expect("compile_and_instantiate_js failed");

    // 1. Bounded function succeeds and consumes measurable Wasm fuel.
    let res = runtime
        .call_fn(
            &mut store,
            &inst,
            "add",
            Value::UNDEFINED,
            &[Value::from_int(20), Value::from_int(22)],
        )
        .expect("add should succeed within fuel budget");
    assert_eq!(res.as_number(), Some(42.0));
    let rem_after_add = runtime
        .remaining_fuel(&store)
        .expect("fuel should be enabled");
    assert!(
        rem_after_add < 50_000 && rem_after_add > 0,
        "Expected fuel consumed by add(), remaining={rem_after_add}"
    );

    // 2. Infinite loop MUST be terminated cleanly by Wasmtime OutOfFuel trap!
    let err = runtime
        .call_fn(&mut store, &inst, "spinForever", Value::UNDEFINED, &[])
        .expect_err("infinite loop must be cut by Wasmtime fuel");
    assert!(
        err.message.contains("OutOfFuel") || err.message.contains("fuel"),
        "Expected OutOfFuel error message, got: {}",
        err.message
    );
    assert!(
        matches!(
            store.data().vm.sandbox.termination,
            Some(TerminationReason::FuelExhausted { .. })
        ),
        "Expected TerminationReason::FuelExhausted, got {:?}",
        store.data().vm.sandbox.termination
    );
    assert_eq!(runtime.remaining_fuel(&store), Some(0));
    assert_eq!(store.data().vm.jit_depth, 0);
}

#[test]
fn test_wasm_sandbox_epoch_interruption_cuts_infinite_loop() {
    let limits = WasmSandboxLimits {
        max_memory_bytes: 2 * 1024 * 1024,
        max_table_elements: 1_024,
        fuel: None,
        epoch_deadline: Some(1),
        vm_sandbox: None,
    };
    let runtime = WasmSandboxedRuntime::new(limits).expect("WasmSandboxedRuntime::new failed");
    let mut store = runtime.new_store(Vm::new()).expect("new_store failed");

    let js = r#"
        function spinForever() {
            let x = 0;
            while (true) {
                x = (x + 1) | 0;
            }
            return x;
        }
    "#;
    let (_report, inst) = runtime
        .compile_and_instantiate_js(&mut store, js, true)
        .expect("compile_and_instantiate_js failed");

    // Watchdog thread advances the Wasmtime epoch after 25ms to interrupt the guest loop.
    let engine_handle = runtime.engine().clone();
    let watchdog = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(25));
        engine_handle.increment_epoch();
    });

    let t0 = Instant::now();
    let err = runtime
        .call_fn(&mut store, &inst, "spinForever", Value::UNDEFINED, &[])
        .expect_err("infinite loop must be interrupted by epoch_interruption");
    let elapsed = t0.elapsed();
    watchdog.join().expect("watchdog thread panicked");

    assert!(
        elapsed < Duration::from_secs(3),
        "Epoch interruption took too long: {elapsed:?}"
    );
    assert!(
        err.message.contains("Interrupt") || err.message.contains("epoch"),
        "Expected epoch Interrupt error, got: {}",
        err.message
    );
    assert_eq!(
        store.data().vm.sandbox.termination,
        Some(TerminationReason::Interrupted)
    );
    assert_eq!(store.data().vm.jit_depth, 0);
}

/// Build a tiny valid WebAssembly binary declaring `(memory <initial_pages>)` and exporting
/// `(func (export "try_grow") (param i32) (result i32) (memory.grow (local.get 0)))`.
fn build_memory_grow_wasm(initial_pages: u8) -> Vec<u8> {
    vec![
        // Magic + version
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
        // Type section (id=1): 1 func type (i32) -> (i32)
        0x01, 0x06, 0x01, 0x60, 0x01, 0x7f, 0x01, 0x7f,
        // Function section (id=3): func 0 uses type 0
        0x03, 0x02, 0x01, 0x00,
        // Memory section (id=5): 1 memory with min = initial_pages, no max
        0x05, 0x03, 0x01, 0x00, initial_pages,
        // Export section (id=7): export "try_grow" -> func 0
        0x07, 0x0c, 0x01, 0x08, b't', b'r', b'y', b'_', b'g', b'r', b'o', b'w', 0x00, 0x00,
        // Code section (id=10): local.get 0; memory.grow 0; end
        0x0a, 0x08, 0x01, 0x06, 0x00, 0x20, 0x00, 0x40, 0x00, 0x0b,
    ]
}

#[test]
fn test_wasm_sandbox_store_limits_blocks_guest_linear_memory_growth() {
    // Cap guest Wasm linear memory at exactly 1 Wasm page (65,536 bytes).
    let limits = WasmSandboxLimits {
        max_memory_bytes: 65_536,
        max_table_elements: 16,
        fuel: Some(1_000_000),
        epoch_deadline: None,
        vm_sandbox: None,
    };
    let runtime = WasmSandboxedRuntime::new(limits).expect("WasmSandboxedRuntime::new failed");

    // 1. Declaring 2 pages (128 KiB > 64 KiB cap) MUST fail instantiation!
    let mut store_too_big = runtime.new_store(Vm::new()).expect("new_store failed");
    let two_page_wasm = build_memory_grow_wasm(2);
    let inst_res = runtime.instantiate(&mut store_too_big, &two_page_wasm);
    assert!(
        inst_res.is_err(),
        "Instantiating a 2-page Wasm module under a 64 KiB StoreLimits cap must fail"
    );

    // 2. Declaring 1 page succeeds, but `memory.grow(4)` MUST be denied (returns -1)!
    let mut store_ok = runtime.new_store(Vm::new()).expect("new_store failed");
    let one_page_wasm = build_memory_grow_wasm(1);
    let inst = runtime
        .instantiate(&mut store_ok, &one_page_wasm)
        .expect("1-page Wasm module should fit within 64 KiB limit");
    let try_grow = inst
        .instance
        .get_typed_func::<i32, i32>(&mut store_ok, "try_grow")
        .expect("missing try_grow export");
    let grow_result = try_grow
        .call(&mut store_ok, 4)
        .expect("try_grow call failed");
    assert_eq!(
        grow_result, -1,
        "memory.grow(4) must return -1 when blocked by StoreLimits"
    );
}

#[test]
fn test_wasm_sandbox_propagates_vm_sandbox_heap_limit() {
    let mut vm_cfg = SandboxConfig::unrestricted();
    vm_cfg.max_heap_bytes = Some(512 * 1024); // 512 KiB JS heap limit

    let limits = WasmSandboxLimits {
        max_memory_bytes: 4 * 1024 * 1024,
        max_table_elements: 1_024,
        fuel: Some(50_000_000),
        epoch_deadline: None,
        vm_sandbox: Some(vm_cfg),
    };
    let runtime = WasmSandboxedRuntime::new(limits).expect("WasmSandboxedRuntime::new failed");
    let mut store = runtime.new_store(Vm::new()).expect("new_store failed");

    assert_eq!(store.data().vm.heap.max_heap_bytes, 512 * 1024);

    let js = r#"
        function allocFlood() {
            const arr = [];
            for (let i = 0; i < 100000; i++) {
                arr.push({ a: i, b: i + 1, c: i + 2 });
            }
            return arr.length;
        }
    "#;
    let (_report, inst) = runtime
        .compile_and_instantiate_js(&mut store, js, true)
        .expect("compile_and_instantiate_js failed");

    let err = runtime
        .call_fn(&mut store, &inst, "allocFlood", Value::UNDEFINED, &[])
        .expect_err("heap allocation flood inside Wasm guest must be stopped by vm_sandbox");
    assert!(
        matches!(
            store.data().vm.sandbox.termination,
            Some(TerminationReason::OutOfMemory { .. })
        ),
        "Expected OutOfMemory termination, got {:?} (err: {})",
        store.data().vm.sandbox.termination,
        err.message
    );
    assert_eq!(store.data().vm.jit_depth, 0);
}

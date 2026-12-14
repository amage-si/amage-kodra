# amage-kodra v0.4.2 — Real-World 20-Benchmark Suite Results (2026-12-14 · Wave 2)

Measured across 20 workloads (01..06 Core + 07..20 Real-World JS/TS), 100% checksum parity across Node v24 (V8), Bun 1.4.4 (JSC), Kodra JIT, and Kodra Interpreter.

- **Workspace tests**: 227/227 PASS (0.53s, 0 compiler warnings)
- **TC39 Test262 (31 suites)**: 34,210 / 38,909 (87.92%, 0 crashes, 0 panics, 0 regressions)
- **Wave 2 highlights**: Step 4B JIT upvalues + direct JIT→JIT closures, 3-tier Cranelift (`opt`/`mid`/`fast` `single_pass`), fused builtin calls & hot-path caches, 24B inline `JsStr` (zero-malloc `<= 23B`), pooled `Vec<Value>` arrays/overflow, reusable `GcScratch`, inline `ShapeTable` transitions, zero-copy sync generator coroutine stepper (`step_simple_gen_chain`), de-bloated `Proxy`/`Reflect`/`WeakMap` caches, SSE2 `RegExp`/String primitives + `ConcatStr` exact allocation.

---

## Environment 1 — VPS Production Hardware (amage-ci, AMD EPYC 32 vCPU, Ubuntu 24.04 Native)

# Kodra vs V8 (Node v24.22.3) & JSC (Bun 1.4.4) — Real-World Benchmark Report

- **Host / Hardware**: `amage` — AMD EPYC Processor (32 vCPU), `Linux 6.8.0-149-generic`, loadavg before: `5.41 3.61 2.11`
- **Runtimes**: `kodra 0.4.0 (amage-kodra · Cranelift JIT · Native TS · Wasm AOT)` | Node `v24.22.3` | Bun `1.4.4`
- **Methodology**: median of 5 alternating runs (in-script `performance.now()`, excluding warmup & startup); cold startup = median of 15 alternating process spawns
- **Speedup (`Ref / Kodra JIT`)**: values `> 1.00x` mean Kodra JIT is faster than the reference runtime

## Execution Benchmarks (20 workloads)

| Benchmark | Node v24.22.3 (ms) | Bun 1.4.4 (ms) | Kodra JIT (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra | Parity |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `01_sum_loop` | 31.55 | 26.85 | 13.21 | 1672.41 | **2.39x** | **2.03x** | OK |
| `02_fib_recursive` | 215.05 | 148.04 | 127.81 | 4410.77 | **1.68x** | **1.16x** | OK |
| `03_sieve_primes` | 10.05 | 8.50 | 10.43 | 25.14 | **0.96x** | **0.81x** | OK |
| `04_resumo_cobranca` | 9.44 | 2.24 | 3.91 | 46.45 | **2.41x** | **0.57x** | OK |
| `05_convex_json_pipeline` | 18.77 | 12.24 | 12.70 | 12.27 | **1.48x** | **0.96x** | OK |
| `06_shapes_polymorphic` | 9.50 | 15.66 | 6.53 | 227.53 | **1.45x** | **2.40x** | OK |
| `07_json_large_payload` | 73.52 | 53.80 | 54.33 | 58.07 | **1.35x** | **0.99x** | OK |
| `08_regexp_log_parser` | 23.98 | 16.53 | 32.32 | 31.44 | **0.74x** | **0.51x** | OK |
| `09_typed_array_binary` | 7.32 | 7.05 | 19.71 | 242.51 | **0.37x** | **0.36x** | OK |
| `10_async_promise_pipeline` | 4.25 | 3.00 | 3.51 | 4.36 | **1.21x** | **0.85x** | OK |
| `11_closures_higher_order` | 17.54 | 10.67 | 19.52 | 93.63 | **0.90x** | **0.55x** | OK |
| `12_map_set_index_join` | 45.31 | 47.33 | 37.71 | 89.64 | **1.20x** | **1.26x** | OK |
| `13_string_template_builder` | 142.65 | 115.54 | 152.06 | 162.93 | **0.94x** | **0.76x** | OK |
| `14_tree_ast_eval` | 39.55 | 24.57 | 65.26 | 206.31 | **0.61x** | **0.38x** | OK |
| `15_array_sort_objects` | 52.27 | 45.60 | 69.07 | 221.02 | **0.76x** | **0.66x** | OK |
| `16_bigint_crypto_math` | 33.01 | 10.65 | 16.45 | 16.31 | **2.01x** | **0.65x** | OK |
| `17_proxy_reactive_state` | 34.28 | 12.70 | 14.92 | 34.30 | **2.30x** | **0.85x** | OK |
| `18_date_billing_schedule` | 36.11 | 16.09 | 36.22 | 32.80 | **1.00x** | **0.44x** | OK |
| `19_generator_stream_etl` | 16.35 | 13.91 | 21.28 | 18.78 | **0.77x** | **0.65x** | OK |
| `20_typescript_real_service.ts` | 12.49 | 10.69 | 18.48 | 81.31 | **0.68x** | **0.58x** | OK |

## Cold Process Startup (median of 15 runs)

| Workload | Node v24.22.3 (ms) | Bun 1.4.4 (ms) | Kodra JIT (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra |
|---|---:|---:|---:|---:|---:|---:|
| `eval "1+1"` (JS) | 48.11 | 15.97 | 8.32 | 8.53 | **5.78x** | **1.92x** |
| `run small.ts` (Native TS) | 110.58 | 15.06 | 7.05 | 7.00 | **15.69x** | **2.14x** |

## Summary & Bottleneck Map

- **Overall vs V8 (Node)**: **10 / 20 wins** (plus 1 tie `18_date` at `1.00x`), geomean = **1.12x**
  - Core (01..06): **5 / 6 wins**, geomean = **1.65x**
  - Real-World (07..20): **5 / 14 wins**, geomean = **0.95x** (up from `0.68x` in Wave 1!)
- **Overall vs JSC (Bun)**: **4 / 20 wins**, geomean = **0.77x** (up from `0.64x` in Wave 1!)
  - Core (01..06): **3 / 6 wins**, geomean = **1.17x**
  - Real-World (07..20): **1 / 14 wins**, geomean = **0.64x**

### Slowest Workloads vs V8 (Priority Optimization Targets)
1. `09_typed_array_binary`: Kodra **19.71 ms** vs V8 **7.32 ms** (**2.69x slower**, ratio 0.37x)
2. `14_tree_ast_eval`: Kodra **65.26 ms** vs V8 **39.55 ms** (**1.65x slower**, ratio 0.61x)
3. `20_typescript_real_service.ts`: Kodra **18.48 ms** vs V8 **12.49 ms** (**1.48x slower**, ratio 0.68x)
4. `08_regexp_log_parser`: Kodra **32.32 ms** vs V8 **23.98 ms** (**1.35x slower**, ratio 0.74x)
5. `15_array_sort_objects`: Kodra **69.07 ms** vs V8 **52.27 ms** (**1.32x slower**, ratio 0.76x)
6. `19_generator_stream_etl`: Kodra **21.28 ms** vs V8 **16.35 ms** (**1.30x slower**, ratio 0.77x)

- **Loadavg after**: `4.60 3.67 2.24`

---

## Environment 2 — Developer Machine (Intel Core Ultra 9 290HX Plus, Arch Linux WSL2)

# Kodra vs V8 (Node v24.22.1) & JSC (Bun 1.4.4) — Real-World Benchmark Report

- **Host / Hardware**: `WIN-OGCM63V8N1J` — Intel(R) Core(TM) Ultra 9 290HX Plus (24 vCPU), `Linux 6.18.33.2-microsoft-standard-WSL2`, loadavg before: `0.20 8.15 14.07`
- **Runtimes**: `kodra 0.4.0 (amage-kodra · Cranelift JIT · Native TS · Wasm AOT)` | Node `v24.22.1` | Bun `1.4.4`
- **Methodology**: median of 5 alternating runs (in-script `performance.now()`, excluding warmup & startup); cold startup = median of 15 alternating process spawns
- **Speedup (`Ref / Kodra JIT`)**: values `> 1.00x` mean Kodra JIT is faster than the reference runtime

## Execution Benchmarks (20 workloads)

| Benchmark | Node v24.22.1 (ms) | Bun 1.4.4 (ms) | Kodra JIT (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra | Parity |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `01_sum_loop` | 207.56 | 11.30 | 3.78 | 492.85 | **54.91x** | **2.99x** | OK |
| `02_fib_recursive` | 75.07 | 45.81 | 39.19 | 1156.16 | **1.92x** | **1.17x** | OK |
| `03_sieve_primes` | 4.53 | 4.16 | 2.83 | 7.42 | **1.60x** | **1.47x** | OK |
| `04_resumo_cobranca` | 2.94 | 0.82 | 1.37 | 15.08 | **2.15x** | **0.60x** | OK |
| `05_convex_json_pipeline` | 5.52 | 4.55 | 5.07 | 4.68 | **1.09x** | **0.90x** | OK |
| `06_shapes_polymorphic` | 2.56 | 5.10 | 2.42 | 56.60 | **1.06x** | **2.11x** | OK |
| `07_json_large_payload` | 24.09 | 18.89 | 19.44 | 15.85 | **1.24x** | **0.97x** | OK |
| `08_regexp_log_parser` | 6.11 | 5.10 | 9.52 | 7.44 | **0.64x** | **0.54x** | OK |
| `09_typed_array_binary` | 3.10 | 3.29 | 8.01 | 69.32 | **0.39x** | **0.41x** | OK |
| `10_async_promise_pipeline` | 1.88 | 1.17 | 1.10 | 1.07 | **1.71x** | **1.06x** | OK |
| `11_closures_higher_order` | 5.61 | 3.90 | 5.70 | 25.18 | **0.98x** | **0.68x** | OK |
| `12_map_set_index_join` | 14.86 | 17.72 | 13.03 | 24.37 | **1.14x** | **1.36x** | OK |
| `13_string_template_builder` | 46.80 | 35.38 | 40.94 | 36.41 | **1.14x** | **0.86x** | OK |
| `14_tree_ast_eval` | 12.25 | 7.27 | 18.76 | 55.12 | **0.65x** | **0.39x** | OK |
| `15_array_sort_objects` | 20.85 | 19.00 | 28.15 | 81.40 | **0.74x** | **0.67x** | OK |
| `16_bigint_crypto_math` | 8.37 | 3.46 | 5.97 | 6.07 | **1.40x** | **0.58x** | OK |
| `17_proxy_reactive_state` | 8.67 | 3.49 | 4.10 | 9.30 | **2.11x** | **0.85x** | OK |
| `18_date_billing_schedule` | 10.08 | 6.37 | 10.20 | 10.06 | **0.99x** | **0.62x** | OK |
| `19_generator_stream_etl` | 4.44 | 4.27 | 7.52 | 6.24 | **0.59x** | **0.57x** | OK |
| `20_typescript_real_service.ts` | 3.40 | 3.60 | 7.25 | 22.69 | **0.47x** | **0.50x** | OK |

## Cold Process Startup (median of 15 runs)

| Workload | Node v24.22.1 (ms) | Bun 1.4.4 (ms) | Kodra JIT (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra |
|---|---:|---:|---:|---:|---:|---:|
| `eval "1+1"` (JS) | 19.15 | 5.04 | 2.26 | 2.20 | **8.47x** | **2.23x** |
| `run small.ts` (Native TS) | 41.48 | 14.94 | 2.26 | 2.14 | **18.35x** | **6.61x** |

## Summary & Bottleneck Map

- **Overall vs V8 (Node)**: **12 / 20 wins**, geomean = **1.27x** (up from `1.05x` in Wave 1!)
  - Core (01..06): **6 / 6 wins**, geomean = **2.73x**
  - Real-World (07..20): **6 / 14 wins**, geomean = **0.91x** (up from `0.69x` in Wave 1!)
- **Overall vs JSC (Bun)**: **6 / 20 wins**, geomean = **0.83x** (up from `0.67x` in Wave 1!)
  - Core (01..06): **4 / 6 wins**, geomean = **1.34x**
  - Real-World (07..20): **2 / 14 wins**, geomean = **0.68x**

### Slowest Workloads vs V8 (Priority Optimization Targets)
1. `09_typed_array_binary`: Kodra **8.01 ms** vs V8 **3.10 ms** (**2.58x slower**, ratio 0.39x)
2. `20_typescript_real_service.ts`: Kodra **7.25 ms** vs V8 **3.40 ms** (**2.13x slower**, ratio 0.47x)
3. `19_generator_stream_etl`: Kodra **7.52 ms** vs V8 **4.44 ms** (**1.69x slower**, ratio 0.59x)
4. `08_regexp_log_parser`: Kodra **9.52 ms** vs V8 **6.11 ms** (**1.56x slower**, ratio 0.64x)
5. `14_tree_ast_eval`: Kodra **18.76 ms** vs V8 **12.25 ms** (**1.53x slower**, ratio 0.65x)
6. `15_array_sort_objects`: Kodra **28.15 ms** vs V8 **20.85 ms** (**1.35x slower**, ratio 0.74x)

- **Loadavg after**: `0.39 7.56 13.71`

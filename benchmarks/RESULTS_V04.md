# amage-kodra v0.4.1 — Real-World 20-Benchmark Suite Results (2026-12-14)

Measured across 20 workloads (01..06 Core + 07..20 Real-World JS/TS), 100% checksum parity across Node v24 (V8), Bun 1.4.4 (JSC), Kodra JIT, and Kodra Interpreter.

- **Workspace tests**: 219/219 PASS (0.57s, 0 warnings)
- **TC39 Test262 (31 suites)**: 34,210 / 38,909 (87.92%, 0 crashes, 0 panics, timeouts 3 -> 1)

---

## Environment 1 — VPS Production Hardware (amage-ci, AMD EPYC 32 vCPU, Ubuntu 24.04 Native)

# Kodra vs V8 (Node v24.22.3) & JSC (Bun 1.4.4) — Real-World Benchmark Report

- **Host / Hardware**: `amage` — AMD EPYC Processor (32 vCPU), `Linux 6.8.0-149-generic`, loadavg before: `19.55 14.76 11.88`
- **Runtimes**: `kodra 0.4.0 (amage-kodra · Cranelift JIT · Native TS · Wasm AOT)` | Node `v24.22.3` | Bun `1.4.4`
- **Methodology**: median of 5 alternating runs (in-script `performance.now()`, excluding warmup & startup); cold startup = median of 15 alternating process spawns
- **Speedup (`Ref / Kodra JIT`)**: values `> 1.00x` mean Kodra JIT is faster than the reference runtime

## Execution Benchmarks (20 workloads)

| Benchmark | Node v24.22.3 (ms) | Bun 1.4.4 (ms) | Kodra JIT (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra | Parity |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `01_sum_loop` | 310.66 | 34.51 | 17.42 | 2347.13 | **17.83x** | **1.98x** | OK |
| `02_fib_recursive` | 231.64 | 155.24 | 136.74 | 4694.99 | **1.69x** | **1.14x** | OK |
| `03_sieve_primes` | 11.99 | 9.41 | 10.09 | 26.68 | **1.19x** | **0.93x** | OK |
| `04_resumo_cobranca` | 12.31 | 2.75 | 3.68 | 45.21 | **3.35x** | **0.75x** | OK |
| `05_convex_json_pipeline` | 21.96 | 13.97 | 15.66 | 13.62 | **1.40x** | **0.89x** | OK |
| `06_shapes_polymorphic` | 10.68 | 19.77 | 7.46 | 244.67 | **1.43x** | **2.65x** | OK |
| `07_json_large_payload` | 78.27 | 78.79 | 73.71 | 78.38 | **1.06x** | **1.07x** | OK |
| `08_regexp_log_parser` | 23.85 | 21.58 | 47.02 | 39.20 | **0.51x** | **0.46x** | OK |
| `09_typed_array_binary` | 7.86 | 7.52 | 28.91 | 259.33 | **0.27x** | **0.26x** | OK |
| `10_async_promise_pipeline` | 4.48 | 3.10 | 3.64 | 3.95 | **1.23x** | **0.85x** | OK |
| `11_closures_higher_order` | 16.67 | 10.61 | 76.38 | 96.31 | **0.22x** | **0.14x** | OK |
| `12_map_set_index_join` | 46.50 | 44.87 | 44.31 | 86.68 | **1.05x** | **1.01x** | OK |
| `13_string_template_builder` | 140.47 | 113.22 | 159.68 | 191.49 | **0.88x** | **0.71x** | OK |
| `14_tree_ast_eval` | 30.39 | 18.81 | 55.77 | 182.48 | **0.54x** | **0.34x** | OK |
| `15_array_sort_objects` | 66.51 | 46.79 | 60.79 | 237.65 | **1.09x** | **0.77x** | OK |
| `16_bigint_crypto_math` | 32.81 | 13.89 | 19.26 | 19.05 | **1.70x** | **0.72x** | OK |
| `17_proxy_reactive_state` | 37.66 | 15.89 | 44.92 | 43.89 | **0.84x** | **0.35x** | OK |
| `18_date_billing_schedule` | 35.50 | 17.20 | 34.71 | 29.68 | **1.02x** | **0.50x** | OK |
| `19_generator_stream_etl` | 19.45 | 14.48 | 47.58 | 37.19 | **0.41x** | **0.30x** | OK |
| `20_typescript_real_service.ts` | 11.97 | 12.20 | 37.26 | 97.91 | **0.32x** | **0.33x** | OK |

## Cold Process Startup (median of 15 runs)

| Workload | Node v24.22.3 (ms) | Bun 1.4.4 (ms) | Kodra JIT (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra |
|---|---:|---:|---:|---:|---:|---:|
| `eval "1+1"` (JS) | 47.83 | 15.30 | 8.20 | 7.91 | **5.83x** | **1.87x** |
| `run small.ts` (Native TS) | 118.23 | 17.10 | 8.48 | 8.92 | **13.94x** | **2.02x** |

## Summary & Bottleneck Map

- **Overall vs V8 (Node)**: **12 / 20 wins**, geomean = **1.00x**
  - Core (01..06): **6 / 6 wins**, geomean = **2.49x**
  - Real-World (07..20): **6 / 14 wins**, geomean = **0.68x**
- **Overall vs JSC (Bun)**: **5 / 20 wins**, geomean = **0.64x**
  - Core (01..06): **3 / 6 wins**, geomean = **1.24x**
  - Real-World (07..20): **2 / 14 wins**, geomean = **0.48x**

### Slowest Workloads vs V8 (Priority Optimization Targets)
1. `11_closures_higher_order`: Kodra **76.38 ms** vs V8 **16.67 ms** (**4.58x slower**, ratio 0.22x)
2. `09_typed_array_binary`: Kodra **28.91 ms** vs V8 **7.86 ms** (**3.68x slower**, ratio 0.27x)
3. `20_typescript_real_service.ts`: Kodra **37.26 ms** vs V8 **11.97 ms** (**3.11x slower**, ratio 0.32x)
4. `19_generator_stream_etl`: Kodra **47.58 ms** vs V8 **19.45 ms** (**2.45x slower**, ratio 0.41x)
5. `08_regexp_log_parser`: Kodra **47.02 ms** vs V8 **23.85 ms** (**1.97x slower**, ratio 0.51x)
6. `14_tree_ast_eval`: Kodra **55.77 ms** vs V8 **30.39 ms** (**1.84x slower**, ratio 0.54x)

- **Loadavg after**: `10.49 13.49 11.72`

---

## Environment 2 — Developer Machine (Intel Core Ultra 9 290HX Plus, Arch Linux WSL2)

# Kodra vs V8 (Node v24.22.1) & JSC (Bun 1.4.4) — Real-World Benchmark Report

- **Host / Hardware**: `WIN-OGCM63V8N1J` — Intel(R) Core(TM) Ultra 9 290HX Plus (24 vCPU), `Linux 6.18.33.2-microsoft-standard-WSL2`, loadavg before: `10.23 19.36 17.74`
- **Runtimes**: `kodra 0.4.0 (amage-kodra · Cranelift JIT · Native TS · Wasm AOT)` | Node `v24.22.1` | Bun `1.4.4`
- **Methodology**: median of 5 alternating runs (in-script `performance.now()`, excluding warmup & startup); cold startup = median of 15 alternating process spawns
- **Speedup (`Ref / Kodra JIT`)**: values `> 1.00x` mean Kodra JIT is faster than the reference runtime

## Execution Benchmarks (20 workloads)

| Benchmark | Node v24.22.1 (ms) | Bun 1.4.4 (ms) | Kodra JIT (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra | Parity |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `01_sum_loop` | 207.06 | 11.67 | 3.76 | 533.71 | **55.07x** | **3.10x** | OK |
| `02_fib_recursive` | 76.18 | 46.55 | 39.86 | 1192.41 | **1.91x** | **1.17x** | OK |
| `03_sieve_primes` | 4.76 | 4.09 | 2.75 | 7.79 | **1.73x** | **1.49x** | OK |
| `04_resumo_cobranca` | 2.83 | 0.81 | 1.34 | 15.43 | **2.11x** | **0.60x** | OK |
| `05_convex_json_pipeline` | 5.51 | 4.79 | 5.05 | 4.64 | **1.09x** | **0.95x** | OK |
| `06_shapes_polymorphic` | 2.68 | 5.24 | 2.40 | 59.61 | **1.12x** | **2.18x** | OK |
| `07_json_large_payload` | 23.18 | 18.82 | 21.33 | 16.65 | **1.09x** | **0.88x** | OK |
| `08_regexp_log_parser` | 6.21 | 5.46 | 13.01 | 9.62 | **0.48x** | **0.42x** | OK |
| `09_typed_array_binary` | 3.15 | 3.34 | 10.31 | 70.16 | **0.31x** | **0.32x** | OK |
| `10_async_promise_pipeline` | 1.75 | 1.03 | 1.13 | 1.16 | **1.55x** | **0.91x** | OK |
| `11_closures_higher_order` | 6.12 | 3.89 | 22.69 | 25.92 | **0.27x** | **0.17x** | OK |
| `12_map_set_index_join` | 15.07 | 18.64 | 14.97 | 24.67 | **1.01x** | **1.25x** | OK |
| `13_string_template_builder` | 45.75 | 37.99 | 52.68 | 51.71 | **0.87x** | **0.72x** | OK |
| `14_tree_ast_eval` | 12.75 | 6.96 | 19.03 | 58.14 | **0.67x** | **0.37x** | OK |
| `15_array_sort_objects` | 21.25 | 19.49 | 28.04 | 87.71 | **0.76x** | **0.70x** | OK |
| `16_bigint_crypto_math` | 10.52 | 3.57 | 6.40 | 6.33 | **1.64x** | **0.56x** | OK |
| `17_proxy_reactive_state` | 9.86 | 3.86 | 11.99 | 10.60 | **0.82x** | **0.32x** | OK |
| `18_date_billing_schedule` | 10.28 | 6.34 | 11.93 | 9.73 | **0.86x** | **0.53x** | OK |
| `19_generator_stream_etl` | 6.21 | 4.26 | 11.96 | 10.60 | **0.52x** | **0.36x** | OK |
| `20_typescript_real_service.ts` | 3.43 | 3.71 | 11.78 | 28.87 | **0.29x** | **0.31x** | OK |

## Cold Process Startup (median of 15 runs)

| Workload | Node v24.22.1 (ms) | Bun 1.4.4 (ms) | Kodra JIT (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra |
|---|---:|---:|---:|---:|---:|---:|
| `eval "1+1"` (JS) | 20.12 | 5.65 | 2.26 | 2.17 | **8.90x** | **2.50x** |
| `run small.ts` (Native TS) | 42.93 | 15.61 | 2.38 | 2.24 | **18.04x** | **6.56x** |

## Summary & Bottleneck Map

- **Overall vs V8 (Node)**: **10 / 20 wins**, geomean = **1.05x**
  - Core (01..06): **6 / 6 wins**, geomean = **2.79x**
  - Real-World (07..20): **4 / 14 wins**, geomean = **0.69x**
- **Overall vs JSC (Bun)**: **5 / 20 wins**, geomean = **0.67x**
  - Core (01..06): **4 / 6 wins**, geomean = **1.37x**
  - Real-World (07..20): **1 / 14 wins**, geomean = **0.49x**

### Slowest Workloads vs V8 (Priority Optimization Targets)
1. `11_closures_higher_order`: Kodra **22.69 ms** vs V8 **6.12 ms** (**3.71x slower**, ratio 0.27x)
2. `20_typescript_real_service.ts`: Kodra **11.78 ms** vs V8 **3.43 ms** (**3.43x slower**, ratio 0.29x)
3. `09_typed_array_binary`: Kodra **10.31 ms** vs V8 **3.15 ms** (**3.27x slower**, ratio 0.31x)
4. `08_regexp_log_parser`: Kodra **13.01 ms** vs V8 **6.21 ms** (**2.10x slower**, ratio 0.48x)
5. `19_generator_stream_etl`: Kodra **11.96 ms** vs V8 **6.21 ms** (**1.93x slower**, ratio 0.52x)
6. `14_tree_ast_eval`: Kodra **19.03 ms** vs V8 **12.75 ms** (**1.49x slower**, ratio 0.67x)

- **Loadavg after**: `7.15 17.90 17.29`

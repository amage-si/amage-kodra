# amage-kodra v0.4 — Real-World 20-Benchmark Suite Results (2026-12-14)

Measured across 20 workloads (01..06 Core + 07..20 Real-World JS/TS), 100% checksum parity across Node v24 (V8), Bun 1.4.4 (JSC), Kodra JIT, and Kodra Interpreter.

---

## Environment 1 — VPS Production Hardware (`amage-ci`, AMD EPYC 32 vCPU, Ubuntu 24.04 Native)

# Kodra vs V8 (Node v24.22.3) & JSC (Bun 1.4.4) — Real-World Benchmark Report

- **Host / Hardware**: `amage` — AMD EPYC Processor (32 vCPU), `Linux 6.8.0-149-generic`, loadavg before: `2.00 2.04 1.63`
- **Runtimes**: `kodra 0.4.0 (amage-kodra · Cranelift JIT · Native TS · Wasm AOT)` | Node `v24.22.3` | Bun `1.4.4`
- **Methodology**: median of 5 alternating runs (in-script `performance.now()`, excluding warmup & startup); cold startup = median of 15 alternating process spawns
- **Speedup (`Ref / Kodra JIT`)**: values `> 1.00x` mean Kodra JIT is faster than the reference runtime

## Execution Benchmarks (20 workloads)

| Benchmark | Node v24.22.3 (ms) | Bun 1.4.4 (ms) | Kodra JIT (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra | Parity |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `01_sum_loop` | 29.78 | 24.71 | 72.14 | 2194.33 | **0.41x** | **0.34x** | OK |
| `02_fib_recursive` | 218.28 | 142.67 | 129.66 | 5028.87 | **1.68x** | **1.10x** | OK |
| `03_sieve_primes` | 10.51 | 8.41 | 8.50 | 34.19 | **1.24x** | **0.99x** | OK |
| `04_resumo_cobranca` | 13.36 | 2.40 | 3.70 | 60.30 | **3.61x** | **0.65x** | OK |
| `05_convex_json_pipeline` | 15.65 | 12.77 | 12.36 | 11.91 | **1.27x** | **1.03x** | OK |
| `06_shapes_polymorphic` | 8.50 | 15.99 | 6.25 | 241.00 | **1.36x** | **2.56x** | OK |
| `07_json_large_payload` | 75.64 | 61.12 | 79.49 | 79.70 | **0.95x** | **0.77x** | OK |
| `08_regexp_log_parser` | 21.81 | 18.70 | 569.54 | 566.31 | **0.04x** | **0.03x** | OK |
| `09_typed_array_binary` | 6.07 | 6.82 | 221.92 | 346.43 | **0.03x** | **0.03x** | OK |
| `10_async_promise_pipeline` | 4.65 | 2.71 | 27.03 | 26.11 | **0.17x** | **0.10x** | OK |
| `11_closures_higher_order` | 18.86 | 10.17 | 77.58 | 94.34 | **0.24x** | **0.13x** | OK |
| `12_map_set_index_join` | 48.14 | 44.81 | 113.57 | 108.55 | **0.42x** | **0.39x** | OK |
| `13_string_template_builder` | 138.24 | 119.05 | 221.45 | 277.87 | **0.62x** | **0.54x** | OK |
| `14_tree_ast_eval` | 46.66 | 21.64 | 75.28 | 201.29 | **0.62x** | **0.29x** | OK |
| `15_array_sort_objects` | 52.15 | 48.05 | 182.31 | 313.49 | **0.29x** | **0.26x** | OK |
| `16_bigint_crypto_math` | 30.09 | 11.42 | 73.64 | 71.65 | **0.41x** | **0.16x** | OK |
| `17_proxy_reactive_state` | 34.93 | 13.14 | 674.53 | 612.71 | **0.05x** | **0.02x** | OK |
| `18_date_billing_schedule` | 30.94 | 15.22 | 29.81 | 31.72 | **1.04x** | **0.51x** | OK |
| `19_generator_stream_etl` | 18.26 | 14.12 | 81.52 | 82.57 | **0.22x** | **0.17x** | OK |
| `20_typescript_real_service.ts` | 11.74 | 11.87 | 68.79 | 141.35 | **0.17x** | **0.17x** | OK |

## Cold Process Startup (median of 15 runs)

| Workload | Node v24.22.3 (ms) | Bun 1.4.4 (ms) | Kodra JIT (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra |
|---|---:|---:|---:|---:|---:|---:|
| `eval "1+1"` (JS) | 45.82 | 15.27 | 8.17 | 7.92 | **5.61x** | **1.87x** |
| `run small.ts` (Native TS) | 108.52 | 15.29 | 8.18 | 7.50 | **13.27x** | **1.87x** |

## Summary & Bottleneck Map

- **Overall vs V8 (Node)**: **6 / 20 wins**, geomean = **0.40x**
  - Core (01..06): **5 / 6 wins**, geomean = **1.32x**
  - Real-World (07..20): **1 / 14 wins**, geomean = **0.24x**
- **Overall vs JSC (Bun)**: **3 / 20 wins**, geomean = **0.27x**
  - Core (01..06): **3 / 6 wins**, geomean = **0.93x**
  - Real-World (07..20): **0 / 14 wins**, geomean = **0.16x**

### Slowest Workloads vs V8 (Priority Optimization Targets)
1. `09_typed_array_binary`: Kodra **221.92 ms** vs V8 **6.07 ms** (**36.56x slower**, ratio 0.03x)
2. `08_regexp_log_parser`: Kodra **569.54 ms** vs V8 **21.81 ms** (**26.11x slower**, ratio 0.04x)
3. `17_proxy_reactive_state`: Kodra **674.53 ms** vs V8 **34.93 ms** (**19.31x slower**, ratio 0.05x)
4. `20_typescript_real_service.ts`: Kodra **68.79 ms** vs V8 **11.74 ms** (**5.86x slower**, ratio 0.17x)
5. `10_async_promise_pipeline`: Kodra **27.03 ms** vs V8 **4.65 ms** (**5.81x slower**, ratio 0.17x)
6. `19_generator_stream_etl`: Kodra **81.52 ms** vs V8 **18.26 ms** (**4.46x slower**, ratio 0.22x)

- **Loadavg after**: `1.65 1.89 1.61`

---

## Environment 2 — Developer Machine (Intel Core Ultra 9 290HX Plus, Arch Linux WSL2)

# Kodra vs V8 (Node v24.22.1) & JSC (Bun 1.4.4) — Real-World Benchmark Report

- **Host / Hardware**: `WIN-OGCM63V8N1J` — Intel(R) Core(TM) Ultra 9 290HX Plus (24 vCPU), `Linux 6.18.33.2-microsoft-standard-WSL2`, loadavg before: `0.58 3.86 6.30`
- **Runtimes**: `kodra 0.4.0 (amage-kodra · Cranelift JIT · Native TS · Wasm AOT)` | Node `v24.22.1` | Bun `1.4.4`
- **Methodology**: median of 5 alternating runs (in-script `performance.now()`, excluding warmup & startup); cold startup = median of 15 alternating process spawns
- **Speedup (`Ref / Kodra JIT`)**: values `> 1.00x` mean Kodra JIT is faster than the reference runtime

## Execution Benchmarks (20 workloads)

| Benchmark | Node v24.22.1 (ms) | Bun 1.4.4 (ms) | Kodra JIT (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra | Parity |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `01_sum_loop` | 207.67 | 11.28 | 28.61 | 697.08 | **7.26x** | **0.39x** | OK |
| `02_fib_recursive` | 73.67 | 44.61 | 38.72 | 1444.65 | **1.90x** | **1.15x** | OK |
| `03_sieve_primes` | 4.72 | 3.83 | 2.55 | 12.12 | **1.85x** | **1.50x** | OK |
| `04_resumo_cobranca` | 2.67 | 0.80 | 1.32 | 19.98 | **2.02x** | **0.61x** | OK |
| `05_convex_json_pipeline` | 5.16 | 4.74 | 4.68 | 4.40 | **1.10x** | **1.01x** | OK |
| `06_shapes_polymorphic` | 2.63 | 5.11 | 2.32 | 73.77 | **1.13x** | **2.20x** | OK |
| `07_json_large_payload` | 23.17 | 18.96 | 23.63 | 23.57 | **0.98x** | **0.80x** | OK |
| `08_regexp_log_parser` | 6.08 | 5.27 | 172.20 | 176.83 | **0.04x** | **0.03x** | OK |
| `09_typed_array_binary` | 3.13 | 3.37 | 77.38 | 116.00 | **0.04x** | **0.04x** | OK |
| `10_async_promise_pipeline` | 1.65 | 0.90 | 7.90 | 8.13 | **0.21x** | **0.11x** | OK |
| `11_closures_higher_order` | 5.86 | 3.77 | 24.29 | 28.30 | **0.24x** | **0.16x** | OK |
| `12_map_set_index_join` | 15.91 | 18.88 | 40.63 | 40.50 | **0.39x** | **0.46x** | OK |
| `13_string_template_builder` | 44.37 | 33.48 | 65.90 | 70.94 | **0.67x** | **0.51x** | OK |
| `14_tree_ast_eval` | 13.70 | 7.05 | 26.11 | 67.11 | **0.52x** | **0.27x** | OK |
| `15_array_sort_objects` | 20.54 | 18.76 | 59.77 | 99.68 | **0.34x** | **0.31x** | OK |
| `16_bigint_crypto_math` | 8.21 | 3.32 | 19.99 | 19.86 | **0.41x** | **0.17x** | OK |
| `17_proxy_reactive_state` | 8.30 | 3.46 | 181.89 | 161.52 | **0.05x** | **0.02x** | OK |
| `18_date_billing_schedule` | 10.22 | 6.10 | 10.20 | 10.47 | **1.00x** | **0.60x** | OK |
| `19_generator_stream_etl` | 4.52 | 4.32 | 23.12 | 23.45 | **0.20x** | **0.19x** | OK |
| `20_typescript_real_service.ts` | 3.37 | 3.58 | 18.88 | 43.81 | **0.18x** | **0.19x** | OK |

## Cold Process Startup (median of 15 runs)

| Workload | Node v24.22.1 (ms) | Bun 1.4.4 (ms) | Kodra JIT (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra |
|---|---:|---:|---:|---:|---:|---:|
| `eval "1+1"` (JS) | 18.44 | 5.06 | 2.24 | 2.12 | **8.23x** | **2.26x** |
| `run small.ts` (Native TS) | 40.15 | 15.03 | 2.32 | 2.13 | **17.31x** | **6.48x** |

## Summary & Bottleneck Map

- **Overall vs V8 (Node)**: **7 / 20 wins**, geomean = **0.45x**
  - Core (01..06): **6 / 6 wins**, geomean = **2.00x**
  - Real-World (07..20): **1 / 14 wins**, geomean = **0.24x**
- **Overall vs JSC (Bun)**: **4 / 20 wins**, geomean = **0.29x**
  - Core (01..06): **4 / 6 wins**, geomean = **0.99x**
  - Real-World (07..20): **0 / 14 wins**, geomean = **0.18x**

### Slowest Workloads vs V8 (Priority Optimization Targets)
1. `08_regexp_log_parser`: Kodra **172.20 ms** vs V8 **6.08 ms** (**28.32x slower**, ratio 0.04x)
2. `09_typed_array_binary`: Kodra **77.38 ms** vs V8 **3.13 ms** (**24.72x slower**, ratio 0.04x)
3. `17_proxy_reactive_state`: Kodra **181.89 ms** vs V8 **8.30 ms** (**21.91x slower**, ratio 0.05x)
4. `20_typescript_real_service.ts`: Kodra **18.88 ms** vs V8 **3.37 ms** (**5.60x slower**, ratio 0.18x)
5. `19_generator_stream_etl`: Kodra **23.12 ms** vs V8 **4.52 ms** (**5.12x slower**, ratio 0.20x)
6. `10_async_promise_pipeline`: Kodra **7.90 ms** vs V8 **1.65 ms** (**4.79x slower**, ratio 0.21x)

- **Loadavg after**: `0.83 3.60 6.14`

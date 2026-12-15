# amage-kodra v0.4.3 — Real-World 20-Benchmark Suite Results (2026-12-15 · Wave 3)

Measured across 20 workloads (01..06 Core + 07..20 Real-World JS/TS), 100% checksum parity across Node v24 (V8), Bun 1.4.4 (JSC), Kodra JIT, and Kodra Interpreter.

- **Workspace tests**: 243/243 PASS (0.59s, 0 compiler warnings)
- **TC39 Test262 (31 suites)**: 34,211 / 38,909 (87.93%, +1 pass in `built-ins/JSON`, 0 crashes, 0 panics, 0 regressions)
- **Wave 3 highlights**: Dual-entry real OSR (`compile_chunk_osr`) + bytecode cost-model smart tier-up, inline 10-instruction object slab allocator (`jit_free_buf`), Dominator Shape/Writable/PropVal CSE + self-healing 2-way runtime `GetProp` ICs, direct register-passed `JitFn1`/`JitCmp2Fn` ABI + `PureEntryGuard` + 2-level small-closure inlining, unboxed `Float64Array` loops + `TaI32` 4× unroll + MRU `DataView` cache, Howard Hinnant O(1) `Date` engine + zero-alloc ISO-8601 + stack `toISOString()`, adaptive TimSort + Direct ABI HOFs, zero-copy `JSON.parse` + 1-pass `JSON.stringify` + SSE2 RegExp/Strings, 24-byte inline ASCII `JsStr` (zero-`malloc` ISO dates), L1-BitSet GC (290 µs sweep) + 96B `Shape` + 4× `grow_objects()` + reverse free-list sweep, Generators v3 (`step_simple_gen_chain`), Crandall/Barrett 256-bit `BigInt` reduction.

---

## Environment 1 — VPS Production Hardware (amage-ci, AMD EPYC 32 vCPU, Ubuntu 24.04 Native)

# Kodra vs V8 (Node v24.22.3) & JSC (Bun 1.4.4) — Real-World Benchmark Report

- **Host / Hardware**: `amage` — AMD EPYC Processor (32 vCPU), `Linux 6.8.0-149-generic`, loadavg before: `6.78 8.46 7.88`
- **Runtimes**: `kodra 0.4.0 (amage-kodra · Cranelift JIT · Native TS · Wasm AOT)` | Node `v24.22.3` | Bun `1.4.4`
- **Methodology**: median of 5 alternating runs (in-script `performance.now()`, excluding warmup & startup); cold startup = median of 15 alternating process spawns
- **Speedup (`Ref / Kodra JIT`)**: values `> 1.00x` mean Kodra JIT is faster than the reference runtime

## Execution Benchmarks (20 workloads)

| Benchmark | Node v24.22.3 (ms) | Bun 1.4.4 (ms) | Kodra JIT (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra | Parity |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `01_sum_loop` | 30.44 | 25.69 | 13.47 | 1902.75 | **2.26x** | **1.91x** | OK |
| `02_fib_recursive` | 230.73 | 158.80 | 133.71 | 4892.80 | **1.73x** | **1.19x** | OK |
| `03_sieve_primes` | 12.74 | 10.21 | 9.33 | 24.03 | **1.37x** | **1.09x** | OK |
| `04_resumo_cobranca` | 10.86 | 2.41 | 2.64 | 45.71 | **4.11x** | **0.91x** | OK |
| `05_convex_json_pipeline` | 17.09 | 12.63 | 8.88 | 10.05 | **1.92x** | **1.42x** | OK |
| `06_shapes_polymorphic` | 9.65 | 18.43 | 8.80 | 244.21 | **1.10x** | **2.09x** | OK |
| `07_json_large_payload` | 73.23 | 59.34 | 39.87 | 44.59 | **1.84x** | **1.49x** | OK |
| `08_regexp_log_parser` | 22.69 | 19.75 | 28.43 | 28.80 | **0.80x** | **0.69x** | OK |
| `09_typed_array_binary` | 8.63 | 8.61 | 6.11 | 246.33 | **1.41x** | **1.41x** | OK |
| `10_async_promise_pipeline` | 4.67 | 3.02 | 3.49 | 3.88 | **1.34x** | **0.87x** | OK |
| `11_closures_higher_order` | 21.33 | 11.91 | 14.08 | 96.24 | **1.51x** | **0.85x** | OK |
| `12_map_set_index_join` | 52.31 | 48.45 | 50.04 | 93.78 | **1.05x** | **0.97x** | OK |
| `13_string_template_builder` | 166.08 | 154.47 | 175.27 | 199.30 | **0.95x** | **0.88x** | OK |
| `14_tree_ast_eval` | 64.09 | 30.82 | 26.98 | 239.90 | **2.38x** | **1.14x** | OK |
| `15_array_sort_objects` | 87.99 | 54.33 | 61.84 | 307.47 | **1.42x** | **0.88x** | OK |
| `16_bigint_crypto_math` | 39.50 | 12.77 | 14.04 | 11.88 | **2.81x** | **0.91x** | OK |
| `17_proxy_reactive_state` | 42.10 | 16.24 | 21.16 | 42.49 | **1.99x** | **0.77x** | OK |
| `18_date_billing_schedule` | 38.81 | 18.01 | 12.72 | 11.40 | **3.05x** | **1.42x** | OK |
| `19_generator_stream_etl` | 19.16 | 15.22 | 20.02 | 20.05 | **0.96x** | **0.76x** | OK |
| `20_typescript_real_service.ts` | 12.40 | 12.51 | 11.70 | 92.80 | **1.06x** | **1.07x** | OK |

## Cold Process Startup (median of 15 runs)

| Workload | Node v24.22.3 (ms) | Bun 1.4.4 (ms) | Kodra JIT (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra |
|---|---:|---:|---:|---:|---:|---:|
| `eval "1+1"` (JS) | 50.06 | 17.38 | 8.39 | 8.39 | **5.97x** | **2.07x** |
| `run small.ts` (Native TS) | 125.56 | 19.29 | 8.09 | 8.44 | **15.52x** | **2.38x** |

## Summary & Bottleneck Map

- **Overall vs V8 (Node)**: **17 / 20 wins**, geomean = **1.59x** (up from `1.12x` in Wave 2!)
  - Core (01..06): **6 / 6 wins**, geomean = **1.89x**
  - Real-World (07..20): **11 / 14 wins**, geomean = **1.48x** (up from `0.95x` in Wave 2!)
- **Overall vs JSC (Bun)**: **10 / 20 wins**, geomean = **1.08x** (up from `0.77x` in Wave 2!)
  - Core (01..06): **5 / 6 wins**, geomean = **1.37x**
  - Real-World (07..20): **5 / 14 wins**, geomean = **0.98x** (up from `0.64x` in Wave 2!)

### Slowest Workloads vs V8 (Priority Optimization Targets)
1. `08_regexp_log_parser`: Kodra **28.43 ms** vs V8 **22.69 ms** (**1.25x slower**, ratio 0.80x)
2. `13_string_template_builder`: Kodra **175.27 ms** vs V8 **166.08 ms** (**1.06x slower**, ratio 0.95x)
3. `19_generator_stream_etl`: Kodra **20.02 ms** vs V8 **19.16 ms** (**1.04x slower**, ratio 0.96x)
4. `12_map_set_index_join`: Kodra **50.04 ms** vs V8 **52.31 ms** (**1.05x faster**)
5. `20_typescript_real_service.ts`: Kodra **11.70 ms** vs V8 **12.40 ms** (**1.06x faster**)
6. `06_shapes_polymorphic`: Kodra **8.80 ms** vs V8 **9.65 ms** (**1.10x faster**)

- **Loadavg after**: `5.04 7.41 7.56`

---

## Environment 2 — Developer Machine (Intel Core Ultra 9 290HX Plus, Arch Linux WSL2)

# Kodra vs V8 (Node v24.22.1) & JSC (Bun 1.4.4) — Real-World Benchmark Report

- **Host / Hardware**: `WIN-OGCM63V8N1J` — Intel(R) Core(TM) Ultra 9 290HX Plus (24 vCPU), `Linux 6.18.33.2-microsoft-standard-WSL2`, loadavg before: `0.27 10.01 16.67`
- **Runtimes**: `kodra 0.4.0 (amage-kodra · Cranelift JIT · Native TS · Wasm AOT)` | Node `v24.22.1` | Bun `1.4.4`
- **Methodology**: median of 5 alternating runs (in-script `performance.now()`, excluding warmup & startup); cold startup = median of 15 alternating process spawns
- **Speedup (`Ref / Kodra JIT`)**: values `> 1.00x` mean Kodra JIT is faster than the reference runtime

## Execution Benchmarks (20 workloads)

| Benchmark | Node v24.22.1 (ms) | Bun 1.4.4 (ms) | Kodra JIT (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra | Parity |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `01_sum_loop` | 207.84 | 11.88 | 3.71 | 512.38 | **56.02x** | **3.20x** | OK |
| `02_fib_recursive` | 74.96 | 46.56 | 40.05 | 1164.02 | **1.87x** | **1.16x** | OK |
| `03_sieve_primes` | 4.65 | 4.03 | 2.66 | 7.49 | **1.75x** | **1.52x** | OK |
| `04_resumo_cobranca` | 2.76 | 0.84 | 1.08 | 15.08 | **2.56x** | **0.78x** | OK |
| `05_convex_json_pipeline` | 5.22 | 4.45 | 3.07 | 3.40 | **1.70x** | **1.45x** | OK |
| `06_shapes_polymorphic` | 2.58 | 5.54 | 2.72 | 58.28 | **0.95x** | **2.04x** | OK |
| `07_json_large_payload` | 23.10 | 18.70 | 13.87 | 14.49 | **1.67x** | **1.35x** | OK |
| `08_regexp_log_parser` | 6.31 | 5.48 | 7.66 | 7.96 | **0.82x** | **0.72x** | OK |
| `09_typed_array_binary` | 3.03 | 3.32 | 2.62 | 69.96 | **1.16x** | **1.27x** | OK |
| `10_async_promise_pipeline` | 1.76 | 1.07 | 1.01 | 1.01 | **1.74x** | **1.06x** | OK |
| `11_closures_higher_order` | 5.22 | 3.73 | 4.93 | 24.98 | **1.06x** | **0.76x** | OK |
| `12_map_set_index_join` | 15.13 | 17.71 | 14.20 | 24.17 | **1.07x** | **1.25x** | OK |
| `13_string_template_builder` | 48.55 | 36.80 | 39.75 | 41.99 | **1.22x** | **0.93x** | OK |
| `14_tree_ast_eval` | 12.08 | 8.15 | 7.67 | 54.96 | **1.57x** | **1.06x** | OK |
| `15_array_sort_objects` | 20.82 | 19.17 | 26.89 | 85.46 | **0.77x** | **0.71x** | OK |
| `16_bigint_crypto_math` | 9.05 | 3.89 | 3.82 | 3.81 | **2.37x** | **1.02x** | OK |
| `17_proxy_reactive_state` | 8.34 | 3.59 | 3.26 | 9.22 | **2.56x** | **1.10x** | OK |
| `18_date_billing_schedule` | 10.40 | 6.13 | 3.75 | 3.82 | **2.77x** | **1.63x** | OK |
| `19_generator_stream_etl` | 4.92 | 4.45 | 6.60 | 5.81 | **0.75x** | **0.67x** | OK |
| `20_typescript_real_service.ts` | 3.37 | 3.58 | 3.75 | 23.14 | **0.90x** | **0.95x** | OK |

## Cold Process Startup (median of 15 runs)

| Workload | Node v24.22.1 (ms) | Bun 1.4.4 (ms) | Kodra JIT (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra |
|---|---:|---:|---:|---:|---:|---:|
| `eval "1+1"` (JS) | 19.04 | 5.28 | 2.05 | 1.92 | **9.29x** | **2.58x** |
| `run small.ts` (Native TS) | 41.36 | 15.69 | 2.10 | 2.00 | **19.70x** | **7.47x** |

## Summary & Bottleneck Map

- **Overall vs V8 (Node)**: **15 / 20 wins**, geomean = **1.70x** (up from `1.27x` in Wave 2!)
  - Core (01..06): **5 / 6 wins**, geomean = **3.02x**
  - Real-World (07..20): **10 / 14 wins**, geomean = **1.33x** (up from `0.91x` in Wave 2!)
- **Overall vs JSC (Bun)**: **13 / 20 wins**, geomean = **1.14x** (up from `0.83x` in Wave 2!)
  - Core (01..06): **5 / 6 wins**, geomean = **1.53x**
  - Real-World (07..20): **8 / 14 wins**, geomean = **1.00x** (up from `0.68x` in Wave 2!)

### Slowest Workloads vs V8 (Priority Optimization Targets)
1. `19_generator_stream_etl`: Kodra **6.60 ms** vs V8 **4.92 ms** (**1.34x slower**, ratio 0.75x)
2. `15_array_sort_objects`: Kodra **26.89 ms** vs V8 **20.82 ms** (**1.29x slower**, ratio 0.77x)
3. `08_regexp_log_parser`: Kodra **7.66 ms** vs V8 **6.31 ms** (**1.21x slower**, ratio 0.82x)
4. `20_typescript_real_service.ts`: Kodra **3.75 ms** vs V8 **3.37 ms** (**1.11x slower**, ratio 0.90x)
5. `06_shapes_polymorphic`: Kodra **2.72 ms** vs V8 **2.58 ms** (**1.05x slower**, ratio 0.95x)
6. `11_closures_higher_order`: Kodra **4.93 ms** vs V8 **5.22 ms** (**1.06x faster**)

- **Loadavg after**: `0.45 9.27 16.25`

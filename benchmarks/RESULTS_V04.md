# amage-kodra v0.4.3 — Real-World 20-Benchmark Suite Results (2026-12-15 · Wave 3)

Measured across 20 workloads (01..06 Core + 07..20 Real-World JS/TS) against **Node.js `v26.15.0` Active LTS (V8 `14.6.202.34`)** and **Bun `1.4.5` (JSC)**, with **100% checksum parity (20/20 OK)** across Node v26, Bun 1.4.5, Kodra JIT, and Kodra Interpreter.

- **Workspace tests**: 243/243 PASS (0.59s, 0 compiler warnings)
- **TC39 Test262 (31 suites)**: 34,211 / 38,909 (87.93%, +1 pass in `built-ins/JSON`, 0 crashes, 0 panics, 0 regressions)
- **Wave 3 highlights**: Dual-entry real OSR (`compile_chunk_osr`) + bytecode cost-model smart tier-up, inline 10-instruction object slab allocator (`jit_free_buf`), Dominator Shape/Writable/PropVal CSE + self-healing 2-way runtime `GetProp` ICs, direct register-passed `JitFn1`/`JitCmp2Fn` ABI + `PureEntryGuard` + 2-level small-closure inlining, unboxed `Float64Array` loops + `TaI32` 4× unroll + MRU `DataView` cache, Howard Hinnant O(1) `Date` engine + zero-alloc ISO-8601 + stack `toISOString()`, adaptive TimSort + Direct ABI HOFs, zero-copy `JSON.parse` + 1-pass `JSON.stringify` + SSE2 RegExp/Strings, 24-byte inline ASCII `JsStr` (zero-`malloc` ISO dates), L1-BitSet GC (290 µs sweep) + 96B `Shape` + 4× `grow_objects()` + reverse free-list sweep, Generators v3 (`step_simple_gen_chain`), Crandall/Barrett 256-bit `BigInt` reduction.

---

## Environment 1 — VPS Production Hardware (amage-ci, AMD EPYC 32 vCPU, Ubuntu 24.04 Native)

# Kodra vs V8 (Node v26.15.0) & JSC (Bun 1.4.5) — Real-World Benchmark Report

- **Host / Hardware**: `amage` — AMD EPYC Processor (32 vCPU), `Linux 6.8.0-149-generic`, loadavg before: `6.30 2.80 4.12`
- **Runtimes**: `kodra 0.4.0 (amage-kodra · Cranelift JIT · Native TS · Wasm AOT)` | Node `v26.15.0` (V8 `14.6.202.34`) | Bun `1.4.5`
- **Methodology**: median of 5 alternating runs (in-script `performance.now()`, excluding warmup & startup); cold startup = median of 15 alternating process spawns
- **Speedup (`Ref / Kodra JIT`)**: values `> 1.00x` mean Kodra JIT is faster than the reference runtime

## Execution Benchmarks (20 workloads)

| Benchmark | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra JIT (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra | Parity |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `01_sum_loop` | 30.19 | 25.66 | 12.41 | 1824.90 | **2.43x** | **2.07x** | OK |
| `02_fib_recursive` | 215.69 | 147.48 | 126.54 | 4759.97 | **1.70x** | **1.17x** | OK |
| `03_sieve_primes` | 10.45 | 8.38 | 9.58 | 24.24 | **1.09x** | **0.87x** | OK |
| `04_resumo_cobranca` | 8.60 | 2.81 | 3.03 | 44.33 | **2.84x** | **0.93x** | OK |
| `05_convex_json_pipeline` | 13.27 | 12.48 | 10.05 | 10.30 | **1.32x** | **1.24x** | OK |
| `06_shapes_polymorphic` | 9.07 | 15.45 | 7.66 | 217.48 | **1.18x** | **2.02x** | OK |
| `07_json_large_payload` | 74.17 | 63.58 | 44.78 | 43.37 | **1.66x** | **1.42x** | OK |
| `08_regexp_log_parser` | 22.67 | 17.42 | 28.07 | 25.29 | **0.81x** | **0.62x** | OK |
| `09_typed_array_binary` | 7.88 | 7.05 | 5.89 | 244.62 | **1.34x** | **1.20x** | OK |
| `10_async_promise_pipeline` | 7.94 | 2.94 | 3.62 | 3.53 | **2.19x** | **0.81x** | OK |
| `11_closures_higher_order` | 16.06 | 9.83 | 13.69 | 98.48 | **1.17x** | **0.72x** | OK |
| `12_map_set_index_join` | 37.44 | 46.66 | 46.78 | 82.85 | **0.80x** | **1.00x** | OK |
| `13_string_template_builder` | 126.63 | 125.41 | 141.20 | 170.38 | **0.90x** | **0.89x** | OK |
| `14_tree_ast_eval` | 36.62 | 23.48 | 24.41 | 206.92 | **1.50x** | **0.96x** | OK |
| `15_array_sort_objects` | 66.96 | 48.57 | 59.79 | 284.22 | **1.12x** | **0.81x** | OK |
| `16_bigint_crypto_math` | 28.00 | 10.74 | 10.42 | 11.56 | **2.69x** | **1.03x** | OK |
| `17_proxy_reactive_state` | 33.23 | 13.26 | 13.10 | 36.88 | **2.54x** | **1.01x** | OK |
| `18_date_billing_schedule` | 41.57 | 15.37 | 12.15 | 12.29 | **3.42x** | **1.27x** | OK |
| `19_generator_stream_etl` | 18.62 | 15.41 | 18.72 | 17.29 | **0.99x** | **0.82x** | OK |
| `20_typescript_real_service.ts` | 13.99 | 11.06 | 10.77 | 80.93 | **1.30x** | **1.03x** | OK |

## Cold Process Startup (median of 15 runs)

| Workload | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra JIT (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra |
|---|---:|---:|---:|---:|---:|---:|
| `eval "1+1"` (JS) | 52.01 | 19.00 | 7.13 | 7.48 | **7.29x** | **2.66x** |
| `run small.ts` (Native TS) | 100.84 | 20.34 | 7.54 | 7.24 | **13.37x** | **2.70x** |

## Summary & Bottleneck Map

- **Overall vs V8 (Node v26.15.0 LTS)**: **16 / 20 wins**, geomean = **1.50x**
  - Core (01..06): **6 / 6 wins**, geomean = **1.65x**
  - Real-World (07..20): **10 / 14 wins**, geomean = **1.44x**
- **Overall vs JSC (Bun 1.4.5)**: **10 / 20 wins**, geomean = **1.04x**
  - Core (01..06): **4 / 6 wins**, geomean = **1.30x**
  - Real-World (07..20): **6 / 14 wins**, geomean = **0.95x**

### Slowest Workloads vs V8 (Priority Optimization Targets)
1. `12_map_set_index_join`: Kodra **46.78 ms** vs V8 **37.44 ms** (**1.25x slower**, ratio 0.80x)
2. `08_regexp_log_parser`: Kodra **28.07 ms** vs V8 **22.67 ms** (**1.24x slower**, ratio 0.81x)
3. `13_string_template_builder`: Kodra **141.20 ms** vs V8 **126.63 ms** (**1.12x slower**, ratio 0.90x)
4. `19_generator_stream_etl`: Kodra **18.72 ms** vs V8 **18.62 ms** (**1.01x slower**, ratio 0.99x)
5. `03_sieve_primes`: Kodra **9.58 ms** vs V8 **10.45 ms** (**1.09x faster**)
6. `15_array_sort_objects`: Kodra **59.79 ms** vs V8 **66.96 ms** (**1.12x faster**)

- **Loadavg after**: `4.99 3.23 4.17`

---

## Environment 2 — Developer Machine (Intel Core Ultra 9 290HX Plus, Arch Linux WSL2)

# Kodra vs V8 (Node v26.15.0) & JSC (Bun 1.4.5) — Real-World Benchmark Report

- **Host / Hardware**: `WIN-OGCM63V8N1J` — Intel(R) Core(TM) Ultra 9 290HX Plus (24 vCPU), `Linux 6.18.33.2-microsoft-standard-WSL2`, loadavg before: `0.12 0.87 7.23`
- **Runtimes**: `kodra 0.4.0 (amage-kodra · Cranelift JIT · Native TS · Wasm AOT)` | Node `v26.15.0` (V8 `14.6.202.34`) | Bun `1.4.5`
- **Methodology**: median of 5 alternating runs (in-script `performance.now()`, excluding warmup & startup); cold startup = median of 15 alternating process spawns
- **Speedup (`Ref / Kodra JIT`)**: values `> 1.00x` mean Kodra JIT is faster than the reference runtime

## Execution Benchmarks (20 workloads)

| Benchmark | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra JIT (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra | Parity |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `01_sum_loop` | 11.24 | 11.02 | 3.70 | 495.04 | **3.04x** | **2.98x** | OK |
| `02_fib_recursive` | 71.75 | 44.09 | 38.67 | 1112.01 | **1.86x** | **1.14x** | OK |
| `03_sieve_primes` | 4.58 | 4.19 | 2.72 | 7.39 | **1.68x** | **1.54x** | OK |
| `04_resumo_cobranca` | 2.20 | 0.85 | 0.95 | 15.47 | **2.32x** | **0.89x** | OK |
| `05_convex_json_pipeline` | 3.54 | 4.68 | 3.11 | 3.19 | **1.14x** | **1.50x** | OK |
| `06_shapes_polymorphic` | 3.00 | 5.03 | 2.48 | 55.44 | **1.21x** | **2.03x** | OK |
| `07_json_large_payload` | 21.45 | 19.09 | 14.27 | 15.05 | **1.50x** | **1.34x** | OK |
| `08_regexp_log_parser` | 6.66 | 5.09 | 7.92 | 8.86 | **0.84x** | **0.64x** | OK |
| `09_typed_array_binary` | 3.06 | 3.24 | 2.63 | 68.86 | **1.16x** | **1.23x** | OK |
| `10_async_promise_pipeline` | 1.88 | 0.96 | 1.00 | 1.01 | **1.88x** | **0.96x** | OK |
| `11_closures_higher_order` | 6.14 | 3.80 | 4.89 | 24.75 | **1.26x** | **0.78x** | OK |
| `12_map_set_index_join` | 11.74 | 18.14 | 13.63 | 24.63 | **0.86x** | **1.33x** | OK |
| `13_string_template_builder` | 36.26 | 35.16 | 38.93 | 39.46 | **0.93x** | **0.90x** | OK |
| `14_tree_ast_eval` | 12.42 | 6.80 | 7.46 | 52.40 | **1.66x** | **0.91x** | OK |
| `15_array_sort_objects` | 20.97 | 18.40 | 26.29 | 79.37 | **0.80x** | **0.70x** | OK |
| `16_bigint_crypto_math` | 8.26 | 3.25 | 3.81 | 3.65 | **2.17x** | **0.85x** | OK |
| `17_proxy_reactive_state` | 8.18 | 3.27 | 3.16 | 9.16 | **2.59x** | **1.03x** | OK |
| `18_date_billing_schedule` | 9.53 | 5.26 | 3.78 | 3.78 | **2.52x** | **1.39x** | OK |
| `19_generator_stream_etl` | 4.34 | 4.62 | 6.39 | 6.70 | **0.68x** | **0.72x** | OK |
| `20_typescript_real_service.ts` | 3.23 | 3.39 | 3.87 | 22.38 | **0.83x** | **0.88x** | OK |

## Cold Process Startup (median of 15 runs)

| Workload | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra JIT (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra |
|---|---:|---:|---:|---:|---:|---:|
| `eval "1+1"` (JS) | 17.67 | 3.22 | 1.99 | 1.90 | **8.88x** | **1.62x** |
| `run small.ts` (Native TS) | 35.46 | 12.88 | 2.03 | 1.90 | **17.47x** | **6.34x** |

## Summary & Bottleneck Map

- **Overall vs V8 (Node v26.15.0 LTS)**: **14 / 20 wins**, geomean = **1.40x**
  - Core (01..06): **6 / 6 wins**, geomean = **1.77x**
  - Real-World (07..20): **8 / 14 wins**, geomean = **1.27x**
- **Overall vs JSC (Bun 1.4.5)**: **10 / 20 wins**, geomean = **1.10x**
  - Core (01..06): **5 / 6 wins**, geomean = **1.56x**
  - Real-World (07..20): **5 / 14 wins**, geomean = **0.95x**

### Slowest Workloads vs V8 (Priority Optimization Targets)
1. `19_generator_stream_etl`: Kodra **6.39 ms** vs V8 **4.34 ms** (**1.47x slower**, ratio 0.68x)
2. `15_array_sort_objects`: Kodra **26.29 ms** vs V8 **20.97 ms** (**1.25x slower**, ratio 0.80x)
3. `20_typescript_real_service.ts`: Kodra **3.87 ms** vs V8 **3.23 ms** (**1.20x slower**, ratio 0.83x)
4. `08_regexp_log_parser`: Kodra **7.92 ms** vs V8 **6.66 ms** (**1.19x slower**, ratio 0.84x)
5. `12_map_set_index_join`: Kodra **13.63 ms** vs V8 **11.74 ms** (**1.16x slower**, ratio 0.86x)
6. `13_string_template_builder`: Kodra **38.93 ms** vs V8 **36.26 ms** (**1.07x slower**, ratio 0.93x)

- **Loadavg after**: `0.29 0.86 7.09`

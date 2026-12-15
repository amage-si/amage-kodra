# amage-kodra v0.4.4 — Real-World 20-Benchmark Suite Results (2026-12-15 · Wave 4)

Measured across 20 workloads (01..06 Core + 07..20 Real-World JS/TS) against **Node.js `v26.15.0` Active LTS (V8 `14.6.202.34`)** and **Bun `1.4.5` (JSC)**, with **100% checksum parity (20/20 OK)** across Node v26, Bun 1.4.5, Kodra JIT, and Kodra Interpreter — with the full **Wave 4 Production Sandbox & Web Platform** active in the engine.

- **Workspace tests**: **291 / 291 PASS** (0.63s, **0 compiler warnings**, including 1,200-program anti-crash chaos fuzzer, cross-thread JIT interrupt suite, NIST/RFC/Node-v26 Web Crypto parity, Fetch/Streams/Abort & Wasmtime 51 sandbox suites)
- **TC39 Test262 (31 suites)**: **34,211 / 38,909 (87.93%)** — **0 crashes, 0 panics, 0 regressions**
- **Wave 4 highlights**: Uncatchable cross-thread `InterruptHandle` + CPU timeout (with `pause_cpu_timer()`/`resume_cpu_timer()` excluding host I/O) + deterministic fuel across interpreter, generators, microtasks & 3-tier Cranelift JIT (2-level 4,096-iter strip-mining = 0% inner-loop overhead), hard heap memory cap (`KODRA_E8003`) with rescue GC, anti-ReDoS RegExp step cap (`KODRA_E8005`), BigInt bit cap (`KODRA_E8006`), JSON/TypedArray OOM pre-checks, deterministic `HostClock`/`HostRng`/`HostFetch`, full pure-Rust Web Platform (`URL`/`URLSearchParams`, `DOMException`, `structuredClone` + `transfer`, `atob`/`btoa`, `crypto` + `SubtleCrypto` SHA-1..512 / HMAC / AES-GCM..CTR / PBKDF2 / HKDF / Ed25519, `AbortController`/`AbortSignal`, `Headers`, `Blob`/`File`, `Request`/`Response`/`fetch`, `ReadableStream`/`WritableStream`/`TransformStream`, `queueMicrotask`), CLI `--sandbox`/`--timeout-ms`/`--max-fuel`/`--max-heap-mb`, and `WasmSandboxedRuntime` (`StoreLimits` + `fuel` + `epoch_interruption`) in Wasmtime 51.

---

## Environment 1 — VPS Production Hardware (amage-ci, AMD EPYC 32 vCPU, Ubuntu 24.04 Native)

# Kodra vs V8 (Node v26.15.0) & JSC (Bun 1.4.5) — Real-World Benchmark Report

- **Host / Hardware**: `amage` — AMD EPYC Processor (32 vCPU), `Linux 6.8.0-149-generic`, loadavg before: `2.91 1.68 3.62`
- **Runtimes**: `kodra 0.4.0 (amage-kodra · Cranelift JIT · Native TS · Wasm AOT)` | Node `v26.15.0` (V8 `14.6.202.34`) | Bun `1.4.5`
- **Methodology**: median of 5 alternating runs (in-script `performance.now()`, excluding warmup & startup); cold startup = median of 15 alternating process spawns
- **Speedup (`Ref / Kodra JIT`)**: values `> 1.00x` mean Kodra JIT is faster than the reference runtime

## Execution Benchmarks (20 workloads)

| Benchmark | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra JIT (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra | Parity |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `01_sum_loop` | 30.54 | 25.31 | 12.66 | 1428.51 | **2.41x** | **2.00x** | OK |
| `02_fib_recursive` | 215.97 | 151.83 | 139.07 | 4372.64 | **1.55x** | **1.09x** | OK |
| `03_sieve_primes` | 12.49 | 8.46 | 9.54 | 23.03 | **1.31x** | **0.89x** | OK |
| `04_resumo_cobranca` | 8.19 | 2.29 | 2.98 | 42.27 | **2.75x** | **0.77x** | OK |
| `05_convex_json_pipeline` | 12.92 | 13.33 | 10.08 | 9.62 | **1.28x** | **1.32x** | OK |
| `06_shapes_polymorphic` | 7.75 | 15.80 | 7.48 | 197.73 | **1.04x** | **2.11x** | OK |
| `07_json_large_payload` | 71.55 | 60.17 | 42.63 | 44.57 | **1.68x** | **1.41x** | OK |
| `08_regexp_log_parser` | 26.34 | 19.76 | 26.02 | 23.36 | **1.01x** | **0.76x** | OK |
| `09_typed_array_binary` | 6.85 | 6.96 | 5.92 | 217.82 | **1.16x** | **1.18x** | OK |
| `10_async_promise_pipeline` | 7.38 | 2.91 | 3.55 | 3.45 | **2.08x** | **0.82x** | OK |
| `11_closures_higher_order` | 19.18 | 10.04 | 13.86 | 82.05 | **1.38x** | **0.72x** | OK |
| `12_map_set_index_join` | 37.06 | 45.93 | 43.06 | 74.60 | **0.86x** | **1.07x** | OK |
| `13_string_template_builder` | 133.04 | 124.01 | 152.60 | 155.73 | **0.87x** | **0.81x** | OK |
| `14_tree_ast_eval` | 36.30 | 23.26 | 19.34 | 152.26 | **1.88x** | **1.20x** | OK |
| `15_array_sort_objects` | 54.83 | 45.60 | 52.51 | 217.47 | **1.04x** | **0.87x** | OK |
| `16_bigint_crypto_math` | 34.82 | 12.21 | 11.98 | 11.75 | **2.91x** | **1.02x** | OK |
| `17_proxy_reactive_state` | 35.70 | 13.05 | 15.26 | 34.71 | **2.34x** | **0.86x** | OK |
| `18_date_billing_schedule` | 34.67 | 14.66 | 11.12 | 11.24 | **3.12x** | **1.32x** | OK |
| `19_generator_stream_etl` | 18.87 | 13.15 | 16.89 | 16.40 | **1.12x** | **0.78x** | OK |
| `20_typescript_real_service.ts` | 12.07 | 11.06 | 10.78 | 77.61 | **1.12x** | **1.03x** | OK |

## Cold Process Startup (median of 15 runs)

| Workload | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra JIT (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra |
|---|---:|---:|---:|---:|---:|---:|
| `eval "1+1"` (JS) | 55.66 | 19.13 | 7.86 | 7.21 | **7.08x** | **2.43x** |
| `run small.ts` (Native TS) | 101.54 | 18.44 | 7.40 | 7.64 | **13.72x** | **2.49x** |

## Summary & Bottleneck Map

- **Overall vs V8 (Node v26.15.0 LTS)**: **18 / 20 wins**, geomean = **1.51x**
  - Core (01..06): **6 / 6 wins**, geomean = **1.62x**
  - Real-World (07..20): **12 / 14 wins**, geomean = **1.47x**
- **Overall vs JSC (Bun 1.4.5)**: **11 / 20 wins**, geomean = **1.05x**
  - Core (01..06): **4 / 6 wins**, geomean = **1.27x**
  - Real-World (07..20): **7 / 14 wins**, geomean = **0.97x**

### Slowest Workloads vs V8 (Priority Optimization Targets)
1. `12_map_set_index_join`: Kodra **43.06 ms** vs V8 **37.06 ms** (**1.16x slower**, ratio 0.86x)
2. `13_string_template_builder`: Kodra **152.60 ms** vs V8 **133.04 ms** (**1.15x slower**, ratio 0.87x)
3. `08_regexp_log_parser`: Kodra **26.02 ms** vs V8 **26.34 ms** (**1.01x faster**)
4. `06_shapes_polymorphic`: Kodra **7.48 ms** vs V8 **7.75 ms** (**1.04x faster**)
5. `15_array_sort_objects`: Kodra **52.51 ms** vs V8 **54.83 ms** (**1.04x faster**)
6. `19_generator_stream_etl`: Kodra **16.89 ms** vs V8 **18.87 ms** (**1.12x faster**)

- **Loadavg after**: `2.16 1.77 3.50`

---

## Environment 2 — Developer Machine (Intel Core Ultra 9 290HX Plus, Arch Linux WSL2)

# Kodra vs V8 (Node v26.15.0) & JSC (Bun 1.4.5) — Real-World Benchmark Report

- **Host / Hardware**: `WIN-OGCM63V8N1J` — Intel(R) Core(TM) Ultra 9 290HX Plus (24 vCPU), `Linux 6.18.33.2-microsoft-standard-WSL2`, loadavg before: `0.88 10.66 14.81`
- **Runtimes**: `kodra 0.4.0 (amage-kodra · Cranelift JIT · Native TS · Wasm AOT)` | Node `v26.15.0` (V8 `14.6.202.34`) | Bun `1.4.5`
- **Methodology**: median of 5 alternating runs (in-script `performance.now()`, excluding warmup & startup); cold startup = median of 15 alternating process spawns
- **Speedup (`Ref / Kodra JIT`)**: values `> 1.00x` mean Kodra JIT is faster than the reference runtime

## Execution Benchmarks (20 workloads)

| Benchmark | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra JIT (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra | Parity |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `01_sum_loop` | 11.20 | 11.35 | 3.94 | 440.19 | **2.84x** | **2.88x** | OK |
| `02_fib_recursive` | 72.98 | 44.85 | 38.77 | 1118.83 | **1.88x** | **1.16x** | OK |
| `03_sieve_primes` | 3.78 | 3.77 | 2.77 | 7.34 | **1.36x** | **1.36x** | OK |
| `04_resumo_cobranca` | 2.16 | 0.86 | 1.32 | 12.67 | **1.64x** | **0.65x** | OK |
| `05_convex_json_pipeline` | 3.57 | 4.27 | 3.12 | 3.21 | **1.14x** | **1.37x** | OK |
| `06_shapes_polymorphic` | 3.03 | 5.29 | 2.44 | 53.37 | **1.24x** | **2.17x** | OK |
| `07_json_large_payload` | 19.23 | 17.89 | 13.44 | 13.67 | **1.43x** | **1.33x** | OK |
| `08_regexp_log_parser` | 6.01 | 5.01 | 7.48 | 7.34 | **0.80x** | **0.67x** | OK |
| `09_typed_array_binary` | 3.04 | 3.27 | 2.87 | 67.09 | **1.06x** | **1.14x** | OK |
| `10_async_promise_pipeline` | 1.57 | 1.00 | 0.98 | 0.98 | **1.60x** | **1.02x** | OK |
| `11_closures_higher_order` | 5.58 | 3.65 | 4.83 | 24.64 | **1.16x** | **0.76x** | OK |
| `12_map_set_index_join` | 11.42 | 16.82 | 13.26 | 23.68 | **0.86x** | **1.27x** | OK |
| `13_string_template_builder` | 33.98 | 30.98 | 36.24 | 37.50 | **0.94x** | **0.85x** | OK |
| `14_tree_ast_eval` | 11.88 | 6.54 | 8.18 | 48.65 | **1.45x** | **0.80x** | OK |
| `15_array_sort_objects` | 20.45 | 18.69 | 26.87 | 71.79 | **0.76x** | **0.70x** | OK |
| `16_bigint_crypto_math` | 8.46 | 3.21 | 3.67 | 3.67 | **2.31x** | **0.87x** | OK |
| `17_proxy_reactive_state` | 8.03 | 3.26 | 3.12 | 9.20 | **2.57x** | **1.04x** | OK |
| `18_date_billing_schedule` | 10.12 | 5.49 | 3.77 | 3.85 | **2.68x** | **1.46x** | OK |
| `19_generator_stream_etl` | 8.11 | 4.89 | 7.18 | 6.81 | **1.13x** | **0.68x** | OK |
| `20_typescript_real_service.ts` | 3.27 | 3.68 | 4.14 | 22.66 | **0.79x** | **0.89x** | OK |

## Cold Process Startup (median of 15 runs)

| Workload | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra JIT (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra |
|---|---:|---:|---:|---:|---:|---:|
| `eval "1+1"` (JS) | 18.36 | 4.03 | 2.17 | 2.12 | **8.46x** | **1.86x** |
| `run small.ts` (Native TS) | 35.88 | 13.97 | 2.32 | 2.19 | **15.47x** | **6.02x** |

## Summary & Bottleneck Map

- **Overall vs V8 (Node v26.15.0 LTS)**: **15 / 20 wins**, geomean = **1.36x**
  - Core (01..06): **6 / 6 wins**, geomean = **1.60x**
  - Real-World (07..20): **9 / 14 wins**, geomean = **1.27x**
- **Overall vs JSC (Bun 1.4.5)**: **11 / 20 wins**, geomean = **1.06x**
  - Core (01..06): **5 / 6 wins**, geomean = **1.44x**
  - Real-World (07..20): **6 / 14 wins**, geomean = **0.93x**

- **Loadavg after**: `0.99 9.90 14.44`

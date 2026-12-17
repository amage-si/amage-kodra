# amage-kodra v0.5.0 — Official 20-Benchmark Suite Results (2026-12-17)

Measured at commit `baf1b6b` (`kodra 0.5.0`) across **20 workloads** (`01..06` Core + `07..20` Real-World JS/TS) against **Node.js `v26.15.0` Active LTS (V8 `14.6.202.34`)** and **Bun `1.4.5` (JSC)** with **100% checksum parity (20/20 OK)** across Node v26, Bun 1.4.5, Kodra JIT, and Kodra Interpreter.

- **Workspace tests (`cargo nextest run --release --workspace`)**: **325 / 325 PASS** (`0.66 s`, **0 compiler warnings**)
- **Official TC39 Test262 (31 suites)**: **38,093 / 38,909 (`97.90%`)** — **0 skipped, 0 timeouts, 0 panics, 0 crashes** (`18` core: `33,592 / 34,362 = 97.76%`; `13` ES2025/2026 pillars: `4,501 / 4,547 = 98.99%`; `7` suites at `100.00%`)
- **Official TC39 Test262 `intl402` (8 suites, pure-Rust `Intl`, 0 external deps)**: **860 / 1,033 (`83.25%` overall; `89.4%` excluding `Temporal`)**
- **Real-World External npm Libraries & 1s–4s Steady-State (`benchmarks/RESULTS_REALWORLD.md`)**: **12 / 12 Parity OK** (`zod@4.6.7`, `marked@18.4.2`, `acorn@8.19.2`, `superjson@2.2.7`, `jose@6.3.1`, `yaml@2.9.1` + `L1..L6`)
- **v0.5.0 highlights**: Audited constant-time RustCrypto `crypto.subtle` (`aes-gcm`, `cbc`, `ctr`, `sha1/2`, `hmac`, `pbkdf2`, `hkdf`, `ed25519-dalek`, `subtle`, `zeroize` `ZeroizeOnDrop`), Unicode 17.0.0 RegExp + ES2024 `v` flag (`99.26%`), pure-Rust ECMA-402 `Intl`, `FinalizationRegistry`, `using`/`await using` + `DisposableStack`/`AsyncDisposableStack`, ES2026 Immutable `ArrayBuffer`, single-heap multi-realm `$262`, Map/Set/String/Array/charCodeAt JIT fast paths, transient JIT GC-safepoint OSR-exit, and ephemeron `heap.accessors` GC sweep.

---

## Environment 1 — VPS Production Hardware (`amage-ci`, AMD EPYC 32 vCPU, Ubuntu 24.04 Native)

- **Host / Hardware**: `amage` — AMD EPYC Processor (32 vCPU), `Linux 6.8.0-149-generic`, loadavg: `6.13 → 16.02` (active CI host)
- **Runtimes**: `kodra 0.5.0` | Node `v26.15.0` | Bun `1.4.5`
- **Methodology**: median of 5 alternating runs (in-script `performance.now()`, excluding warmup & startup); cold startup = median of 15 alternating process spawns

### Execution Benchmarks (20 workloads)

| Benchmark | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra JIT (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra | Parity |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `01_sum_loop` | 30.82 | 25.55 | **18.50** | 1105.90 | **1.67x** | **1.38x** | OK |
| `02_fib_recursive` | 222.15 | 152.30 | **132.46** | 4754.38 | **1.68x** | **1.15x** | OK |
| `03_sieve_primes` | 13.77 | 9.08 | **12.87** | 27.76 | **1.07x** | 0.71x | OK |
| `04_resumo_cobranca` | 7.02 | 2.52 | **3.50** | 41.09 | **2.01x** | 0.72x | OK |
| `05_convex_json_pipeline` | 14.72 | 12.73 | **8.02** | 8.58 | **1.84x** | **1.59x** | OK |
| `06_shapes_polymorphic` | 9.45 | 15.54 | **8.67** | 200.50 | **1.09x** | **1.79x** | OK |
| `07_json_large_payload` | 72.51 | 73.26 | **49.41** | 46.09 | **1.47x** | **1.48x** | OK |
| `08_regexp_log_parser` | 27.79 | 21.08 | 32.28 | 29.11 | 0.86x | 0.65x | OK |
| `09_typed_array_binary` | 7.82 | 6.91 | **6.18** | 242.16 | **1.27x** | **1.12x** | OK |
| `10_async_promise_pipeline` | 8.91 | 3.59 | **4.52** | 4.10 | **1.97x** | 0.79x | OK |
| `11_closures_higher_order` | 20.69 | 9.98 | **12.82** | 111.74 | **1.61x** | 0.78x | OK |
| `12_map_set_index_join` | 36.99 | 45.67 | **26.76** | 89.57 | **1.38x** | **1.71x** | OK |
| `13_string_template_builder` | 121.24 | 113.46 | **104.07** | 155.03 | **1.16x** | **1.09x** | OK |
| `14_tree_ast_eval` | 31.21 | 17.50 | **21.57** | 177.62 | **1.45x** | 0.81x | OK |
| `15_array_sort_objects` | 55.06 | 46.10 | **50.39** | 247.75 | **1.09x** | 0.91x | OK |
| `16_bigint_crypto_math` | 26.37 | 11.09 | **9.98** | 10.73 | **2.64x** | **1.11x** | OK |
| `17_proxy_reactive_state` | 34.56 | 12.99 | **14.66** | 39.83 | **2.36x** | 0.89x | OK |
| `18_date_billing_schedule` | 39.00 | 16.25 | **14.68** | 14.23 | **2.66x** | **1.11x** | OK |
| `19_generator_stream_etl` | 20.48 | 13.36 | 20.74 | 18.86 | 0.99x | 0.64x | OK |
| `20_typescript_real_service.ts` | 16.81 | 13.65 | **12.31** | 98.07 | **1.37x** | **1.11x** | OK |

### Cold Process Startup (median of 15 runs)

| Workload | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra JIT (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra |
|---|---:|---:|---:|---:|---:|---:|
| `eval "1+1"` (JS) | 56.30 | 22.11 | **8.49** | 8.66 | **6.63x** | **2.60x** |
| `run small.ts` (Native TS) | 107.07 | 20.68 | **8.55** | 8.89 | **12.52x** | **2.42x** |

### VPS Summary
- **vs Node v26.15.0 LTS (V8 14.6)**: **18 / 20 wins**, geomean = **1.50x** (Core `6/6` at `1.51x` · Real-World `12/14` at **`1.50x`**)
- **vs Bun 1.4.5 (JSC)**: **11 / 20 wins**, geomean = **1.03x** (Core `4/6` at `1.15x` · Real-World `7/14` at `0.98x`)

---

## Environment 2 — Developer Machine (Intel Core Ultra 9 290HX Plus, Arch Linux WSL2)

- **Host / Hardware**: `WIN-OGCM63V8N1J` — Intel(R) Core(TM) Ultra 9 290HX Plus (24 vCPU), `Linux 6.18.33.2-microsoft-standard-WSL2`
- **Runtimes**: `kodra 0.5.0` | Node `v26.15.0` | Bun `1.4.5`

### Execution Benchmarks (20 workloads)

| Benchmark | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra JIT (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra | Parity |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `01_sum_loop` | 11.99 | 11.65 | **4.08** | 375.85 | **2.94x** | **2.86x** | OK |
| `02_fib_recursive` | 78.98 | 48.96 | **42.33** | 1347.65 | **1.87x** | **1.16x** | OK |
| `03_sieve_primes` | 4.49 | 4.23 | **4.02** | 8.80 | **1.12x** | **1.05x** | OK |
| `04_resumo_cobranca` | 2.73 | 0.88 | **1.33** | 12.64 | **2.05x** | 0.66x | OK |
| `05_convex_json_pipeline` | 3.85 | 4.54 | **2.80** | 2.77 | **1.38x** | **1.62x** | OK |
| `06_shapes_polymorphic` | 2.66 | 5.42 | 2.88 | 56.72 | 0.92x | **1.88x** | OK |
| `07_json_large_payload` | 22.06 | 20.19 | **16.78** | 16.09 | **1.31x** | **1.20x** | OK |
| `08_regexp_log_parser` | 7.60 | 5.72 | 9.43 | 8.33 | 0.81x | 0.61x | OK |
| `09_typed_array_binary` | 3.27 | 3.64 | **3.11** | 70.90 | **1.05x** | **1.17x** | OK |
| `10_async_promise_pipeline` | 1.76 | 1.10 | **1.02** | 1.02 | **1.73x** | **1.08x** | OK |
| `11_closures_higher_order` | 7.08 | 4.03 | **4.88** | 28.66 | **1.45x** | 0.83x | OK |
| `12_map_set_index_join` | 13.05 | 20.39 | **8.02** | 28.51 | **1.63x** | **2.54x** | OK |
| `13_string_template_builder` | 43.80 | 39.98 | **33.43** | 48.55 | **1.31x** | **1.20x** | OK |
| `14_tree_ast_eval` | 14.24 | 8.28 | **8.86** | 58.90 | **1.61x** | 0.93x | OK |
| `15_array_sort_objects` | 22.82 | 20.61 | 27.27 | 85.08 | 0.84x | 0.76x | OK |
| `16_bigint_crypto_math` | 9.03 | 3.88 | **4.00** | 4.00 | **2.26x** | 0.97x | OK |
| `17_proxy_reactive_state` | 9.01 | 3.37 | **3.40** | 10.47 | **2.65x** | 0.99x | OK |
| `18_date_billing_schedule` | 10.79 | 5.60 | **4.37** | 4.40 | **2.47x** | **1.28x** | OK |
| `19_generator_stream_etl` | 7.92 | 4.57 | **6.23** | 6.32 | **1.27x** | 0.73x | OK |
| `20_typescript_real_service.ts` | 3.44 | 3.86 | 4.06 | 24.20 | 0.85x | 0.95x | OK |

### Cold Process Startup (median of 15 runs)

| Workload | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra JIT (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra |
|---|---:|---:|---:|---:|---:|---:|
| `eval "1+1"` (JS) | 18.43 | 4.08 | **2.09** | 1.95 | **8.82x** | **1.95x** |
| `run small.ts` (Native TS) | 36.69 | 14.42 | **2.15** | 2.07 | **17.07x** | **6.71x** |

### Desktop Summary
- **vs Node v26.15.0 LTS (V8 14.6)**: **16 / 20 wins**, geomean = **1.46x** (Core `5/6` at `1.59x` · Real-World `11/14` at `1.41x`)
- **vs Bun 1.4.5 (JSC)**: **11 / 20 wins**, geomean = **1.12x** (Core `5/6` at `1.38x` · Real-World `6/14` at **`1.02x`**)

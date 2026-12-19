# amage-kodra v0.8.0 — Official 20-Benchmark Suite Results (2026-12-19)

Measured at **`kodra 0.8.0` (`v0.8.0`, `37ff8c5`)** across **20 workloads** (`01..06` Core + `07..20` Real-World JS/TS) against **Node.js `v26.15.0` Active LTS (V8 `14.6.202.34`)** and **Bun `1.4.5` (JSC)** with **100% checksum parity (20/20 OK)** across Node v26.15.0, Bun 1.4.5, Kodra JIT, and Kodra Interpreter.

- **Workspace tests (`cargo nextest run --release --workspace`)**: **540 / 540 PASS** (`0.82 s`, **0 compiler warnings**, `+68` new v0.8 tests)
- **Official TC39 Test262 (31 ES2025/2026 suites)**: **38,116 / 38,909 (`97.96%`, `+2` over v0.7.0)** — **0 skipped, 0 timeouts, 0 panics, 0 crashes, 0 regressions** (`18` core: `33,613 / 34,362 = 97.82%`; `13` ES2025/2026 pillars: `4,503 / 4,547 = 99.03%`; `7` suites at `100.00%` + `GeneratorPrototype` `61/61 = 100.00%`; `Object`: `99.38%`; `RegExp`: `99.26%`)
- **Official TC39 Test262 `intl402` (8 suites, pure-Rust `Intl`, 0 external deps)**: **860 / 1,033 (`83.25%` overall; `89.4%` excluding `Temporal`)**
- **Real-World External npm Libraries & 1s–4s Steady-State ([`benchmarks/RESULTS_REALWORLD.md`](RESULTS_REALWORLD.md))**: **12 / 12 Parity OK** on BOTH VPS & Desktop (VPS `R6_yaml` **`2.04×`** vs v0.6.1, `R2_marked` **`1.75×`**, `R3_acorn` **`1.68×`**, `R4_superjson` **`1.51×`**, `R5_jose` **`2.64×` V8**, `L1_json` **`1.20×` V8**, `L6_crypto` **`7.47×` V8**; Desktop `L3_acorn` **`3.05×`** vs v0.7.0 to `0.69×` V8, `L4_marked` **`2.74×–2.77×`**, `L5_zod` **`1.96×`**, `L1..L6` **`0.78×` V8 TurboFan**).

---

## Environment 1 — VPS Production Hardware (`amage-ci`, AMD EPYC 32 vCPU, Ubuntu 24.04 Native)

- **Host / Hardware**: `amage` — AMD EPYC Processor (32 vCPU), `Linux 6.8.0-149-generic`, loadavg: `2.33 → 1.75`
- **Runtimes**: `kodra 0.8.0` | Node `v26.15.0` | Bun `1.4.5`
- **Methodology**: median of 5 alternating runs (in-script `performance.now()`, excluding warmup & startup); cold startup = median of 15 alternating process spawns

> **CLEAN SWEEP vs Node v26.15.0 Active LTS (V8 14.6):** **20 / 20 wins**, **`1.64×` overall geomean** (Core **`6/6`** at **`1.40×`** · Real-World **`14/14`** at **`1.75×`**)
> **vs Bun 1.4.5 (JSC):** **9 / 20 wins**, **`1.11×` overall geomean** (Core `4/6` at `1.11×` · Real-World `5/14` at `1.11×`)

### Execution Benchmarks (20 workloads)

| Benchmark | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra JIT (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra | Parity |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `01_sum_loop` | 28.32 | 25.38 | **14.95** | 1297.34 | **1.89x** | **1.70x** | OK |
| `02_fib_recursive` | 211.47 | 148.68 | **129.66** | 4362.06 | **1.63x** | **1.15x** | OK |
| `03_sieve_primes` | 13.35 | 8.35 | **12.23** | 24.25 | **1.09x** | 0.68x | OK |
| `04_resumo_cobranca` | 5.67 | 2.20 | **3.22** | 37.73 | **1.76x** | 0.68x | OK |
| `05_convex_json_pipeline` | 11.77 | 12.08 | **10.17** | 7.96 | **1.16x** | **1.19x** | OK |
| `06_shapes_polymorphic` | 8.92 | 14.15 | **8.02** | 218.85 | **1.11x** | **1.76x** | OK |
| `07_json_large_payload` | 71.29 | 61.91 | **42.17** | 46.39 | **1.69x** | **1.47x** | OK |
| `08_regexp_log_parser` | 24.02 | 17.36 | **19.37** | 21.27 | **1.24x** | 0.90x | OK |
| `09_typed_array_binary` | 7.49 | 6.98 | **6.31** | 201.61 | **1.19x** | **1.11x** | OK |
| `10_async_promise_pipeline` | 8.13 | 2.78 | **3.87** | 3.72 | **2.10x** | 0.72x | OK |
| `11_closures_higher_order` | 16.20 | 9.72 | **13.49** | 85.14 | **1.20x** | 0.72x | OK |
| `12_map_set_index_join` | 47.30 | 44.47 | **21.24** | 83.47 | **2.23x** | **2.09x** | OK |
| `13_string_template_builder` | 127.96 | 120.44 | **122.84** | 171.48 | **1.04x** | 0.98x | OK |
| `14_tree_ast_eval` | 37.70 | 19.53 | **27.67** | 192.00 | **1.36x** | 0.71x | OK |
| `15_array_sort_objects` | 61.16 | 46.31 | **6.66** | 7.04 | **9.18x** | **6.95x** | OK |
| `16_bigint_crypto_math` | 27.84 | 10.25 | **11.08** | 10.55 | **2.51x** | 0.93x | OK |
| `17_proxy_reactive_state` | 37.29 | 14.27 | **26.22** | 39.84 | **1.42x** | 0.54x | OK |
| `18_date_billing_schedule` | 36.64 | 14.98 | **12.68** | 12.99 | **2.89x** | **1.18x** | OK |
| `19_generator_stream_etl` | 17.73 | 14.05 | **14.78** | 18.11 | **1.20x** | 0.95x | OK |
| `20_typescript_real_service.ts` | 12.30 | 10.73 | **10.86** | 77.94 | **1.13x** | 0.99x | OK |

### Cold Process Startup (median of 15 runs, VPS)

| Workload | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra JIT (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra |
|---|---:|---:|---:|---:|---:|---:|
| `eval "1+1"` (JS) | 51.04 | 19.84 | **7.85** | 7.78 | **6.50x** | **2.53x** |
| `run small.ts` (Native TS) | 97.59 | 19.88 | **8.08** | 8.18 | **12.08x** | **2.46x** |

---

## Environment 2 — Desktop (Intel Core Ultra 9 290HX Plus, Arch Linux WSL2)

- **Host / Hardware**: `WIN-OGCM63V8N1J` — Intel Core Ultra 9 290HX Plus (24 vCPU), `Linux 6.18.33.2-microsoft-standard-WSL2`, loadavg: `0.00 → 0.44`
- **Runtimes**: `kodra 0.8.0` | Node `v26.15.0` | Bun `1.4.5`

> **vs Node v26.15.0 Active LTS (V8 14.6):** **16 / 20 wins**, **`1.43×` overall geomean** (Core `4/6` at `1.43×` · Real-World **`12/14`** at **`1.43×`**)
> **vs Bun 1.4.5 (JSC):** **11 / 20 wins**, **`1.14×` overall geomean** (Core `5/6` at `1.27×` · Real-World `6/14` at `1.08×`)

### Execution Benchmarks (20 workloads)

| Benchmark | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra JIT (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra | Parity |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `01_sum_loop` | 11.31 | 11.33 | **3.95** | 374.17 | **2.86x** | **2.87x** | OK |
| `02_fib_recursive` | 75.04 | 46.58 | **39.45** | 1219.53 | **1.90x** | **1.18x** | OK |
| `03_sieve_primes` | 3.88 | 4.01 | 4.01 | 8.43 | 0.97x | **1.00x** | OK |
| `04_resumo_cobranca` | 2.28 | 0.82 | **1.37** | 11.94 | **1.66x** | 0.60x | OK |
| `05_convex_json_pipeline` | 3.73 | 4.54 | **3.63** | 2.65 | **1.03x** | **1.25x** | OK |
| `06_shapes_polymorphic` | 3.03 | 5.13 | 3.16 | 53.59 | 0.96x | **1.62x** | OK |
| `07_json_large_payload` | 20.63 | 19.25 | **15.23** | 13.67 | **1.35x** | **1.26x** | OK |
| `08_regexp_log_parser` | 6.92 | 5.03 | **6.21** | 6.23 | **1.11x** | 0.81x | OK |
| `09_typed_array_binary` | 3.19 | 3.33 | **2.90** | 67.42 | **1.10x** | **1.15x** | OK |
| `10_async_promise_pipeline` | 1.53 | 1.08 | **1.08** | 1.07 | **1.42x** | **1.00x** | OK |
| `11_closures_higher_order` | 5.33 | 3.64 | **5.25** | 25.58 | **1.02x** | 0.69x | OK |
| `12_map_set_index_join` | 12.13 | 16.18 | **7.49** | 26.49 | **1.62x** | **2.16x** | OK |
| `13_string_template_builder` | 36.70 | 33.02 | **34.06** | 43.04 | **1.08x** | 0.97x | OK |
| `14_tree_ast_eval` | 12.89 | 7.77 | **11.58** | 56.02 | **1.11x** | 0.67x | OK |
| `15_array_sort_objects` | 20.95 | 19.55 | **3.78** | 3.73 | **5.54x** | **5.17x** | OK |
| `16_bigint_crypto_math` | 8.31 | 3.39 | **3.84** | 3.65 | **2.16x** | 0.88x | OK |
| `17_proxy_reactive_state` | 8.18 | 3.45 | **6.08** | 10.34 | **1.35x** | 0.57x | OK |
| `18_date_billing_schedule` | 9.76 | 5.33 | **4.04** | 4.04 | **2.42x** | **1.32x** | OK |
| `19_generator_stream_etl` | 4.48 | 4.16 | 4.99 | 6.25 | 0.90x | 0.83x | OK |
| `20_typescript_real_service.ts` | 3.30 | 3.53 | 3.74 | 24.68 | 0.88x | 0.94x | OK |

### Cold Process Startup (median of 15 runs, Desktop)

| Workload | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra JIT (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra |
|---|---:|---:|---:|---:|---:|---:|
| `eval "1+1"` (JS) | 18.57 | 3.81 | **2.22** | 2.13 | **8.36x** | **1.72x** |
| `run small.ts` (Native TS) | 34.48 | 14.01 | **2.35** | 2.18 | **14.67x** | **5.96x** |

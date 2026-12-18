# amage-kodra v0.6.1 — Official 20-Benchmark Suite Results (2026-12-18)

Measured at commit `2ef4d50` (`kodra 0.6.1`) across **20 workloads** (`01..06` Core + `07..20` Real-World JS/TS) against **Node.js `v26.15.0` Active LTS (V8 `14.6.202.34`)** and **Bun `1.4.5` (JSC)** with **100% checksum parity (20/20 OK)** across Node v26, Bun 1.4.5, Kodra JIT, and Kodra Interpreter.

- **Workspace tests (`cargo nextest run --release --workspace`)**: **408 / 408 PASS** (`1.23 s`, **0 compiler warnings**, `+28` new v0.6.1 tests)
- **Official TC39 Test262 (31 ES2025/2026 suites)**: **38,102 / 38,909 (`97.93%`, `+9` over v0.6.0)** — **0 skipped, 0 timeouts, 0 panics, 0 crashes, 0 regressions** (`18` core: `33,601 / 34,362 = 97.79%`; `13` ES2025/2026 pillars: `4,501 / 4,547 = 98.99%`; `7` suites at `100.00%`; `RegExp`: `99.26%`)
- **Official TC39 Test262 `intl402` (8 suites, pure-Rust `Intl`, 0 external deps)**: **860 / 1,033 (`83.25%` overall; `89.4%` excluding `Temporal`)**
- **Real-World External npm Libraries & 1s–4s Steady-State (`benchmarks/RESULTS_REALWORLD.md`)**: **12 / 12 Parity OK** (`L1_json` **`1.12×` V8**, `L2_join` **`1.15×` V8 / `1.41×` Bun**, `L5_zod` **`-16.1%`** raw / `-24%` normalized vs V8, `R1_zod` **`-12.4%`** VPS, `L6_crypto` **`7.35×` V8 / `7.32×` Bun**)
- **v0.6.1 surgical pass highlights** (built on top of v0.6.0 Deegen Baseline + Cranelift Tier-2 + RE# SIMD + Typed TS):
  - **`Shape::has_own_accessor` invariant**: unblocks `FLAG_HAS_OWN_META` (non-enumerable/non-writable data props used by `zod` `_zod` & `esbuild` bundles) from `GetProp` ICs in both Tier-1 and Tier-2 while keeping `SetProp` guarded and restoring clean shapes when lazy getters overwrite themselves.
  - **VM-wide 2,048-entry `PropStubCache` (`32 KiB` L1/L2-resident)**: inline megamorphic `GetProp` lookup (own inline, own overflow, epoch-guarded prototype) across both Tier-1 Baseline and Tier-2 Cranelift (`ic.state == 255`).
  - **Pure inline `Op::Typeof` (`vm.typeof_str_bits[8]`, zero `on_vm_mutating_call`)**, **inline `Op::GetLength`** (`len == 0` via `vm.has_sparse_arrays == 0` + inline ASCII string lengths in Baseline), **`JIT_ENTRY_FLAG_SAFE_SLOPPY_CALL`** (direct native dispatch for `$ZodObjectJIT`'s `new Function(...)` validators), **`InstanceofIcCell`** & **`ConstructIcCell`**, **`KnownBuiltin::{RegExpTest, ArrPush, ArrIsArray}`**, and **4-sample `CallSiteFeedback`** in Baseline.
  - **Zero-copy `JsStrSliceRepr` (`tag = 0xFE`, depth-1 GC-rooted owner pinning)** inside the exact 24-byte `JsStr`, **`Shape`-cached `Object.keys`**, pooled **`Heap::alloc_array_from_slice`**, and O(1) **`jit_object_spread_fast`**.

---

## Environment 1 — VPS Production Hardware (`amage-ci`, AMD EPYC 32 vCPU, Ubuntu 24.04 Native)

- **Host / Hardware**: `amage` — AMD EPYC Processor (32 vCPU), `Linux 6.8.0-149-generic`, loadavg: `2.27 → 1.73`
- **Runtimes**: `kodra 0.6.1` | Node `v26.15.0` | Bun `1.4.5`
- **Methodology**: median of 5 alternating runs (in-script `performance.now()`, excluding warmup & startup); cold startup = median of 15 alternating process spawns

### Execution Benchmarks (20 workloads)

| Benchmark | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra JIT (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra | Parity |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `01_sum_loop` | 28.79 | 25.57 | **12.60** | 1067.77 | **2.28x** | **2.03x** | OK |
| `02_fib_recursive` | 213.91 | 145.59 | **133.43** | 4398.27 | **1.60x** | **1.09x** | OK |
| `03_sieve_primes` | 12.26 | 8.73 | 12.94 | 24.87 | 0.95x | 0.67x | OK |
| `04_resumo_cobranca` | 8.67 | 2.47 | **3.34** | 40.74 | **2.60x** | 0.74x | OK |
| `05_convex_json_pipeline` | 11.65 | 12.16 | **9.87** | 9.19 | **1.18x** | **1.23x** | OK |
| `06_shapes_polymorphic` | 9.89 | 16.53 | **7.22** | 201.23 | **1.37x** | **2.29x** | OK |
| `07_json_large_payload` | 70.70 | 60.79 | **46.39** | 45.42 | **1.52x** | **1.31x** | OK |
| `08_regexp_log_parser` | 25.45 | 20.89 | **25.38** | 22.43 | **1.00x** | 0.82x | OK |
| `09_typed_array_binary` | 7.30 | 6.98 | **6.24** | 207.96 | **1.17x** | **1.12x** | OK |
| `10_async_promise_pipeline` | 7.77 | 2.84 | **3.95** | 3.75 | **1.97x** | 0.72x | OK |
| `11_closures_higher_order` | 17.88 | 10.60 | **14.61** | 94.80 | **1.22x** | 0.73x | OK |
| `12_map_set_index_join` | 37.51 | 49.89 | **23.26** | 89.07 | **1.61x** | **2.14x** | OK |
| `13_string_template_builder` | 130.29 | 125.11 | **113.73** | 171.88 | **1.15x** | **1.10x** | OK |
| `14_tree_ast_eval` | 32.56 | 19.89 | **23.88** | 196.00 | **1.36x** | 0.83x | OK |
| `15_array_sort_objects` | 55.02 | 48.00 | **7.37** | 7.38 | **7.47x** | **6.51x** | OK |
| `16_bigint_crypto_math` | 26.94 | 10.51 | **11.03** | 10.75 | **2.44x** | 0.95x | OK |
| `17_proxy_reactive_state` | 34.44 | 13.56 | **21.06** | 41.72 | **1.64x** | 0.64x | OK |
| `18_date_billing_schedule` | 37.85 | 15.87 | **12.94** | 15.16 | **2.93x** | **1.23x** | OK |
| `19_generator_stream_etl` | 18.74 | 13.21 | **18.45** | 20.76 | **1.02x** | 0.72x | OK |
| `20_typescript_real_service.ts` | 13.69 | 12.81 | **11.61** | 97.38 | **1.18x** | **1.10x** | OK |

### Cold Process Startup (median of 15 runs)

| Workload | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra JIT (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra |
|---|---:|---:|---:|---:|---:|---:|
| `eval "1+1"` (JS) | 55.86 | 20.93 | **8.13** | 8.47 | **6.87x** | **2.57x** |
| `run small.ts` (Native TS) | 103.56 | 20.15 | **8.36** | 8.43 | **12.39x** | **2.41x** |

### VPS Summary
- **vs Node v26.15.0 LTS (V8 14.6)**: **19 / 20 wins**, geomean = **1.63x** (Core `5/6` at `1.56x` · Real-World **`14/14`** at **`1.65x`**)
- **vs Bun 1.4.5 (JSC)**: **11 / 20 wins**, geomean = **1.14x** (Core `4/6` at `1.21x` · Real-World `7/14` at **`1.12x`**)

---

## Environment 2 — Developer Machine (Intel Core Ultra 9 290HX Plus, Arch Linux WSL2)

- **Host / Hardware**: `WIN-OGCM63V8N1J` — Intel(R) Core(TM) Ultra 9 290HX Plus (24 vCPU), `Linux 6.18.33.2-microsoft-standard-WSL2`
- **Runtimes**: `kodra 0.6.1` | Node `v26.15.0` | Bun `1.4.5`

### Execution Benchmarks (20 workloads)

| Benchmark | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra JIT (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra | Parity |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `01_sum_loop` | 11.26 | 11.25 | **3.96** | 357.95 | **2.84x** | **2.84x** | OK |
| `02_fib_recursive` | 74.79 | 46.14 | **39.81** | 1224.10 | **1.88x** | **1.16x** | OK |
| `03_sieve_primes` | 4.36 | 4.26 | **3.86** | 8.39 | **1.13x** | **1.10x** | OK |
| `04_resumo_cobranca` | 2.05 | 0.82 | **1.32** | 11.72 | **1.55x** | 0.62x | OK |
| `05_convex_json_pipeline` | 3.67 | 4.40 | **3.38** | 2.65 | **1.09x** | **1.30x** | OK |
| `06_shapes_polymorphic` | 2.92 | 5.01 | **2.79** | 54.24 | **1.05x** | **1.80x** | OK |
| `07_json_large_payload` | 19.73 | 18.40 | **15.01** | 15.17 | **1.31x** | **1.23x** | OK |
| `08_regexp_log_parser` | 6.43 | 5.13 | 6.92 | 6.70 | 0.93x | 0.74x | OK |
| `09_typed_array_binary` | 3.04 | 3.25 | **2.83** | 66.65 | **1.07x** | **1.15x** | OK |
| `10_async_promise_pipeline` | 1.58 | 1.05 | **1.20** | 1.08 | **1.32x** | 0.88x | OK |
| `11_closures_higher_order` | 5.67 | 3.79 | **4.97** | 26.85 | **1.14x** | 0.76x | OK |
| `12_map_set_index_join` | 11.83 | 16.58 | **7.63** | 25.60 | **1.55x** | **2.17x** | OK |
| `13_string_template_builder` | 35.46 | 34.42 | **28.39** | 39.25 | **1.25x** | **1.21x** | OK |
| `14_tree_ast_eval` | 13.50 | 7.62 | **8.10** | 53.76 | **1.67x** | 0.94x | OK |
| `15_array_sort_objects` | 21.27 | 18.95 | **3.72** | 3.65 | **5.72x** | **5.09x** | OK |
| `16_bigint_crypto_math` | 8.42 | 3.30 | **3.75** | 3.68 | **2.25x** | 0.88x | OK |
| `17_proxy_reactive_state` | 7.92 | 3.36 | **5.23** | 9.99 | **1.51x** | 0.64x | OK |
| `18_date_billing_schedule` | 9.76 | 5.32 | **4.18** | 4.19 | **2.33x** | **1.27x** | OK |
| `19_generator_stream_etl` | 4.36 | 4.48 | 6.02 | 5.96 | 0.72x | 0.74x | OK |
| `20_typescript_real_service.ts` | 3.23 | 3.42 | 3.71 | 23.32 | 0.87x | 0.92x | OK |

### Cold Process Startup (median of 15 runs)

| Workload | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra JIT (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra |
|---|---:|---:|---:|---:|---:|---:|
| `eval "1+1"` (JS) | 17.60 | 3.48 | **2.12** | 2.16 | **8.30x** | **1.64x** |
| `run small.ts` (Native TS) | 35.09 | 13.55 | **2.24** | 2.14 | **15.67x** | **6.05x** |

### Desktop Summary
- **vs Node v26.15.0 LTS (V8 14.6)**: **17 / 20 wins**, geomean = **1.46x** (Core `6/6` at `1.48x` · Real-World `11/14` at `1.45x`)
- **vs Bun 1.4.5 (JSC)**: **11 / 20 wins**, geomean = **1.17x** (Core `5/6` at `1.32x` · Real-World `6/14` at `1.11x`)

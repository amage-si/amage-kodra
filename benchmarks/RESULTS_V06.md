# amage-kodra v0.6.0 — Official 20-Benchmark Suite Results (2026-12-18)

Measured at commit `99dd9f4` (`kodra 0.6.0`) across **20 workloads** (`01..06` Core + `07..20` Real-World JS/TS) against **Node.js `v26.15.0` Active LTS (V8 `14.6.202.34`)** and **Bun `1.4.5` (JSC)** with **100% checksum parity (20/20 OK)** across Node v26, Bun 1.4.5, Kodra JIT, and Kodra Interpreter.

- **Workspace tests (`cargo nextest run --release --workspace`)**: **380 / 380 PASS** (`0.58 s`, **0 compiler warnings**, `+55` new tests vs v0.5.0)
- **Official TC39 Test262 (31 ES2025/2026 suites)**: **38,093 / 38,909 (`97.90%`)** — **0 skipped, 0 timeouts, 0 panics, 0 crashes, 0 regressions** (`18` core: `33,592 / 34,362 = 97.76%`; `13` ES2025/2026 pillars: `4,501 / 4,547 = 98.99%`; `7` suites at `100.00%`; `RegExp`: `99.26%`)
- **Official TC39 Test262 `intl402` (8 suites, pure-Rust `Intl`, 0 external deps)**: **860 / 1,033 (`83.25%` overall; `89.4%` excluding `Temporal`)**
- **Real-World External npm Libraries & 1s–4s Steady-State (`benchmarks/RESULTS_REALWORLD.md`)**: **12 / 12 Parity OK** (`zod@4.6.7`, `marked@18.4.2`, `acorn@8.19.2`, `superjson@2.2.7`, `jose@6.3.1`, `yaml@2.9.1` + `L1..L6`, up to **-45% faster on VPS** vs v0.5.0)
- **v0.6.0 ("Post-V8 Engine") highlights**:
  - **Deegen-style Tier-1 x86-64 Baseline JIT (`kodra-baseline`)**: zero-dependency single-pass native x86-64 codegen (`~7–22 µs/chunk`), complete bytecode opcode coverage (`try/catch`, `...rest`, spreads, classes, iterators, closures), cache-line-packed **4-way 56-byte `PropIcCell`**, inline shape-transition `SetPropIcCell`, direct native `Call`/`CallThis`, and calibrated Tier-1 → Tier-2 promotion (plus direct Tier-2 bypass for unboxed loop kernels).
  - **RE# Linear Symbolic-Derivative DFA + AVX2/SSE2 SIMD RegExp (`regexp_resharp.rs`)**: `O(n)` matching with lookahead / ASCII lookbehind support, `pshufb` SIMD literal/class prefilters, heap-direct `CompiledRegex` cache, and **stable pure-comparator LSD radix `Array.prototype.sort`** (**`7.98×` V8 / `6.65×` Bun on VPS**; **`5.77×` V8 / `5.13×` Bun on Desktop**).
  - **Tier-2 Cranelift Post-V8 Optimizer (`kodra-jit`)**: direct native `CallThis`/`Call`, polymorphic `CallSiteFeedback`-guided 2-level cross-function inlining, Escape Analysis + Scalar Replacement (SROA) eliminating non-escaping `NewObjectLiteral` allocations, GC-sound 3-way string-key `GetElem` IC (`StrElemIcCell`), and guarded unboxed TypeScript numeric specialization.
  - **Typed TypeScript End-to-End (`kodra-ts` → `kodra-cli` → `kodra-bytecode` → `kodra-vm` → `kodra-jit`)**: single-pass `TsTypeTable` extraction (`< 0.25 ms / 1k LOC`, exact 1:1 byte-offset mapping) feeding `Chunk::type_hints`.
  - **Daily-Driver Profiling (`kodra profile <file>`)**: phase breakdown, tier summary, hot function table, megamorphic IC warnings, GC pause diagnostics, and strict RFC 8259 `--json` output.

---

## Environment 1 — VPS Production Hardware (`amage-ci`, AMD EPYC 32 vCPU, Ubuntu 24.04 Native)

- **Host / Hardware**: `amage` — AMD EPYC Processor (32 vCPU), `Linux 6.8.0-149-generic`, loadavg: `1.07 → 1.35`
- **Runtimes**: `kodra 0.6.0` | Node `v26.15.0` | Bun `1.4.5`
- **Methodology**: median of 5 alternating runs (in-script `performance.now()`, excluding warmup & startup); cold startup = median of 15 alternating process spawns

### Execution Benchmarks (20 workloads)

| Benchmark | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra JIT (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra | Parity |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `01_sum_loop` | 28.22 | 25.66 | **12.79** | 1099.32 | **2.21x** | **2.01x** | OK |
| `02_fib_recursive` | 212.06 | 142.80 | **127.73** | 4301.58 | **1.66x** | **1.12x** | OK |
| `03_sieve_primes` | 12.97 | 8.24 | **12.11** | 23.89 | **1.07x** | 0.68x | OK |
| `04_resumo_cobranca` | 9.48 | 2.44 | **3.65** | 40.45 | **2.60x** | 0.67x | OK |
| `05_convex_json_pipeline` | 15.61 | 12.26 | **9.68** | 8.78 | **1.61x** | **1.27x** | OK |
| `06_shapes_polymorphic` | 8.21 | 16.29 | **7.23** | 204.42 | **1.14x** | **2.25x** | OK |
| `07_json_large_payload` | 72.53 | 62.33 | **47.48** | 45.77 | **1.53x** | **1.31x** | OK |
| `08_regexp_log_parser` | 22.98 | 21.09 | 24.62 | 25.22 | 0.93x | 0.86x | OK |
| `09_typed_array_binary` | 6.59 | 6.84 | **6.23** | 205.73 | **1.06x** | **1.10x** | OK |
| `10_async_promise_pipeline` | 7.79 | 2.51 | **3.65** | 3.34 | **2.13x** | 0.69x | OK |
| `11_closures_higher_order` | 18.77 | 9.53 | **13.02** | 90.93 | **1.44x** | 0.73x | OK |
| `12_map_set_index_join` | 35.41 | 44.96 | **22.50** | 83.54 | **1.57x** | **2.00x** | OK |
| `13_string_template_builder` | 120.92 | 112.73 | **109.28** | 155.33 | **1.11x** | **1.03x** | OK |
| `14_tree_ast_eval` | 35.82 | 18.56 | **20.78** | 180.19 | **1.72x** | 0.89x | OK |
| `15_array_sort_objects` | 55.33 | 46.08 | **6.93** | 7.16 | **7.98x** | **6.65x** | OK |
| `16_bigint_crypto_math` | 24.90 | 10.49 | **10.79** | 10.33 | **2.31x** | 0.97x | OK |
| `17_proxy_reactive_state` | 35.17 | 12.99 | **23.32** | 40.14 | **1.51x** | 0.56x | OK |
| `18_date_billing_schedule` | 36.40 | 15.15 | **13.99** | 13.97 | **2.60x** | **1.08x** | OK |
| `19_generator_stream_etl` | 19.21 | 13.68 | **17.35** | 18.39 | **1.11x** | 0.79x | OK |
| `20_typescript_real_service.ts` | 12.46 | 11.98 | **11.94** | 80.81 | **1.04x** | **1.00x** | OK |

### Cold Process Startup (median of 15 runs)

| Workload | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra JIT (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra |
|---|---:|---:|---:|---:|---:|---:|
| `eval "1+1"` (JS) | 51.14 | 18.32 | **7.47** | 7.84 | **6.85x** | **2.45x** |
| `run small.ts` (Native TS) | 98.98 | 19.92 | **8.33** | 8.44 | **11.88x** | **2.39x** |

### VPS Summary
- **vs Node v26.15.0 LTS (V8 14.6)**: **19 / 20 wins**, geomean = **1.65x** (Core `6/6` at `1.63x` · Real-World `13/14` at **`1.66x`**)
- **vs Bun 1.4.5 (JSC)**: **11 / 20 wins**, geomean = **1.12x** (Core `4/6` at `1.19x` · Real-World `7/14` at **`1.09x`**)

---

## Environment 2 — Developer Machine (Intel Core Ultra 9 290HX Plus, Arch Linux WSL2)

- **Host / Hardware**: `WIN-OGCM63V8N1J` — Intel(R) Core(TM) Ultra 9 290HX Plus (24 vCPU), `Linux 6.18.33.2-microsoft-standard-WSL2`
- **Runtimes**: `kodra 0.6.0` | Node `v26.15.0` | Bun `1.4.5`

### Execution Benchmarks (20 workloads)

| Benchmark | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra JIT (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra | Parity |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `01_sum_loop` | 11.33 | 11.38 | **3.95** | 352.26 | **2.87x** | **2.88x** | OK |
| `02_fib_recursive` | 72.70 | 45.50 | **38.63** | 1213.81 | **1.88x** | **1.18x** | OK |
| `03_sieve_primes` | 3.86 | 3.79 | **3.74** | 8.30 | **1.03x** | **1.01x** | OK |
| `04_resumo_cobranca` | 2.03 | 0.83 | **1.30** | 11.52 | **1.56x** | 0.64x | OK |
| `05_convex_json_pipeline` | 3.63 | 4.20 | **3.09** | 2.50 | **1.17x** | **1.36x** | OK |
| `06_shapes_polymorphic` | 2.83 | 5.02 | **2.79** | 51.60 | **1.01x** | **1.80x** | OK |
| `07_json_large_payload` | 19.02 | 18.23 | **13.44** | 13.72 | **1.42x** | **1.36x** | OK |
| `08_regexp_log_parser` | 6.18 | 4.82 | 6.56 | 6.75 | 0.94x | 0.73x | OK |
| `09_typed_array_binary` | 2.93 | 3.27 | **2.89** | 64.93 | **1.01x** | **1.13x** | OK |
| `10_async_promise_pipeline` | 1.57 | 0.97 | **0.97** | 0.98 | **1.62x** | **1.00x** | OK |
| `11_closures_higher_order` | 5.47 | 3.72 | **4.96** | 26.55 | **1.10x** | 0.75x | OK |
| `12_map_set_index_join` | 11.06 | 16.35 | **7.13** | 25.24 | **1.55x** | **2.29x** | OK |
| `13_string_template_builder` | 34.57 | 32.03 | **27.27** | 37.48 | **1.27x** | **1.17x** | OK |
| `14_tree_ast_eval` | 11.69 | 6.88 | **8.03** | 51.92 | **1.46x** | 0.86x | OK |
| `15_array_sort_objects` | 20.99 | 18.67 | **3.64** | 3.70 | **5.77x** | **5.13x** | OK |
| `16_bigint_crypto_math` | 8.04 | 3.34 | **3.67** | 3.62 | **2.19x** | 0.91x | OK |
| `17_proxy_reactive_state` | 8.07 | 3.31 | **5.15** | 9.79 | **1.57x** | 0.64x | OK |
| `18_date_billing_schedule` | 9.44 | 5.30 | **4.19** | 4.15 | **2.25x** | **1.26x** | OK |
| `19_generator_stream_etl` | 5.18 | 4.73 | 5.89 | 5.82 | 0.88x | 0.80x | OK |
| `20_typescript_real_service.ts` | 3.21 | 3.50 | 3.65 | 22.87 | 0.88x | 0.96x | OK |

### Cold Process Startup (median of 15 runs)

| Workload | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra JIT (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra |
|---|---:|---:|---:|---:|---:|---:|
| `eval "1+1"` (JS) | 16.72 | 3.56 | **2.01** | 1.92 | **8.32x** | **1.77x** |
| `run small.ts` (Native TS) | 33.90 | 13.01 | **2.13** | 2.08 | **15.92x** | **6.11x** |

### Desktop Summary
- **vs Node v26.15.0 LTS (V8 14.6)**: **17 / 20 wins**, geomean = **1.48x** (Core `6/6` at `1.48x` · Real-World `11/14` at `1.48x`)
- **vs Bun 1.4.5 (JSC)**: **12 / 20 wins**, geomean = **1.19x** (Core `5/6` at `1.32x` · Real-World `7/14` at **`1.13x`**)

<p align="center">
  <img src="assets/logo.svg" alt="amage-kodra logo" width="116" height="116" />
</p>

<h1 align="center">amage-kodra</h1>

<p align="center">
  <strong>A from-scratch, zero-Cranelift JavaScript &amp; TypeScript engine written in Rust.</strong><br/>
  Kodra Apex Shape-Supercompiler + Direct x86-64 SSE2/OSR/MicroInline JIT &middot; Native x64 RegExp JIT &middot; Immix Bump Nursery &middot; O(N) Bump Strings &middot; Audited RustCrypto &middot; Pure-Rust Intl &middot; WebAssembly AOT.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-v0.11.0-1F2937?style=flat-square" alt="v0.11.0" />
  <img src="https://img.shields.io/badge/VPS%20CLI%200%25%20Cranelift-19%2F20%20%C2%B7%202.13%C3%97%20Node%2026%20%C2%B7%201.45%C3%97%20Bun-FF2E4D?style=flat-square" alt="19/20 · 2.13x Node 26 · 1.45x Bun Zero-Cranelift" />
  <img src="https://img.shields.io/badge/Convex%20C15-33%2F33%20Sweep%20%C2%B7%201%2C479%20req%2Fs-FF7A18?style=flat-square" alt="Convex C15 33/33 Sweep · 1,479 req/s" />
  <img src="https://img.shields.io/badge/Test262-98.00%25%20(38%2C132%2F38%2C909)-2EA043?style=flat-square" alt="Test262 98.00%" />
  <img src="https://img.shields.io/badge/Real--World%20npm%20Libs-12%2F12%20Parity%20%C2%B7%200.67%C3%97%20V8-0EA5E9?style=flat-square" alt="12/12 Real-World Parity · 0.67x V8" />
  <img src="https://img.shields.io/badge/license-Apache--2.0-3B82F6?style=flat-square" alt="Apache-2.0" />
</p>

<p align="center">
  <a href="#standalone-benchmarks">VPS &amp; Desktop Benchmarks</a> &middot;
  <a href="#convex-c15-full-stack-6-way-matrix">Convex C15 Proof</a> &middot;
  <a href="#real-world-npm-libraries--steady-state-proof">Real-World npm Libs</a> &middot;
  <a href="#kodra-apex-first-principles-zero-cranelift-optimizer">Kodra Apex</a> &middot;
  <a href="#production-sandbox--web-platform">Sandbox &amp; Web APIs</a> &middot;
  <a href="#standards-conformance-tc39-test262">Test262</a> &middot;
  <a href="#architecture">Architecture</a> &middot;
  <a href="benchmarks/RESULTS_V011.md">Full v0.11 Report</a>
</p>

<br/>

<p align="center">
  <img src="assets/benchmarks.svg" alt="amage-kodra v0.11.0 Kodra Apex Zero-Cranelift benchmark snapshot vs Node 26 LTS, Bun 1.4.5 and Convex C15 V8 14.9" width="900" />
</p>

---

## Why amage-kodra?

Built from first principles by **AMAGE Systems Infrastructure (`amage-si`)** in Tapejara, RS (Brazil) for multi-tenant serverless isolates, embedded Convex backends, AI coding-agent workflows, and WebAssembly runtimes:

- **100% from scratch in Rust — Zero V8, Zero SpiderMonkey, Zero JSC, Zero QuickJS, and Zero Cranelift by default.** A clean **14-crate workspace** (~339k LOC, shared **`kodra-x64`** macro-assembler, 0 circular dependencies, 0 compiler warnings, **697 / 697 tests green in 0.96 s**).
- **2.13× Faster Than Node 26 LTS (V8 14.6) & 1.45× Faster Than Bun 1.4.5 on Production AMD EPYC VPS (0% Cranelift):** **`19 / 20` wins** on VPS (**`14 / 14` Real-World clean sweep at `1.98×`**, Core `5/6` at **`2.51×`**: `03_sieve` **`11.05×`**, `15_sort` **`9.68×`**, `02_fib` **`4.98×`**, `18_date` **`3.86×`**, `08_regexp` **`3.55×`**, `10_async` **`2.94×`**, `01_sum` **`2.92×`**, `05_convex` **`2.38×`**, cold TS startup **`5.18 ms = 12.12×` V8**) and **`17 / 20` (`1.67×` V8 · `13/20` at `1.34×` Bun)** on Desktop (`2.52 ms` cold TS startup = **`13.75×` V8**).
- **Real-World Unmodified npm Libraries & Sustained Steady-State (`12/12` Parity OK — All-Time Records):** combined geomean reached **`0.67×` V8 / `0.64×` Bun on VPS** (`R1..R6` **`0.55×` V8 / `0.55×` Bun**, `L1..L6` **`0.81×` V8 / `0.75×` Bun**) and **`0.65×` V8 / `0.65×` Bun on Desktop** (`L1..L6` **`0.86×` V8 / `0.81×` Bun**): `R1_zod` (`zod@4.6.7`) **`0.55×` V8 VPS (`2.48×` faster than legacy Cranelift!)**, `R2_marked` (`marked@18.4.2`) **`0.75×` Bun VPS**, `R5_jose` **`2.66×–2.94×` V8**, `L1_json` **`1.24×` V8**, `L6_crypto` **`8.84×` V8 / `7.70×` Bun**, and `L5_zod` slashed **`-26.5 s` on VPS** vs Cranelift.
- **Full-Stack Convex C15 Dominance Over V8 14.9:** Embedded inside a real full-scale Convex server (`12k` SKUs, `2.5k` profiles, `4k` demands) with **0% Cranelift** and **0 V8 fallbacks (`isolates = 0`)**: **`33 / 33` clean sweep** across all 11 everyday 1-user scenarios on all 3 databases (`SQLite`, `Turso`, `Postgres 17`), **`30 / 30` exact SHA-256 parity**, **`54.4 ms` cold 10-query tab boot**, **`20.81 ms` warm 10q tab**, **`1,478.9 req/s` at 20u / `1,453.5 req/s` at 50u on Turso** (**`2.12×` `Turso+V8` / `2.40×` `SQLite+V8`**), and **`1,357.8 req/s` at 50u on Postgres 17** (**`2.15×` `PG17+V8`**).
- **Kodra Apex (`crates/kodra-apex`) + Native x86-64 RegExp JIT + Immix Bump Nursery:** Shape-Supercompiler v3 (**`60.1×` Cranelift / `19.9×` V8** on `jsonToConvex`), O(N) Direct x86-64 Loop Compiler (`6–80 µs`), **Baseline → Tier-2 Mid-Loop OSR (`jit_promote_chunk_osr`)**, **Dynamic-`uv_ptr` multi-instance factory closure `MicroInline`**, hardware SSE2/SSE4.1 `f64` & `TypedArray`/`DataView`/Sieve kernels, **4-insn Immix Bump-Pointer Nursery**, **2 MiB `StringBumpArena` (`0xFD`)** + `O(N)` Prefix-Sharing Append Buffer, **Zero-Amnesia Minor GC** + `MonoGetFast::Missing`, and **Native x86-64 RegExp JIT** via `kodra-x64`.
- **98.00% Official TC39 Test262 Conformance on Zero-Cranelift Apex (All-Time Record):** **38,132 / 38,909** across 31 ES2025/2026 suites in **`4.56 s`** (**7 suites at `100.00%`**, 13 ES2025/2026 pillar suites at **`99.10%`**, `TypedArray` **`99.72%`**, `Object` **`99.50%`**, `RegExp` **`99.26%`**, `GeneratorPrototype` **`61/61 = 100.00%`**, **`0` skipped, `0` timeouts, `0` panics, `0` crashes**), plus **860 / 1,033** on pure-Rust ECMA-402 `intl402`.

---

## Standalone Benchmarks

Evaluated across **20 workloads** (`01..06` Core + `07..20` Real-World JS/TS) comparing **`kodra 0.11.0` Default Zero-Cranelift (`ApexBackend`)**, **Node.js `v26.15.0` Active LTS (V8 `14.6`)**, and **Bun `1.4.5` (JSC)** with **100% checksum parity (`20/20` OK)**. Full raw tables: [`benchmarks/RESULTS_V011.md`](benchmarks/RESULTS_V011.md).

### Production VPS — AMD EPYC 32 vCPU (Ubuntu 24.04 / Linux 7.0.14) — **0% Cranelift**

> **vs Node v26.15.0 Active LTS (V8 14.6):** **`19 / 20` wins**, **`2.13×` overall geomean** (Core **`5/6`** at **`2.51×`** · Real-World **`14/14` Clean Sweep** at **`1.98×`**)
> **vs Bun 1.4.5 (JSC):** **`13 / 20` wins**, **`1.45×` overall geomean** (Core **`4/6`** at **`1.85×`** · Real-World **`9/14`** at **`1.30×`**)

| Benchmark | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra v0.11.0 Apex Pure (ms) | vs V8 | vs Bun |
|---|---:|---:|---:|---:|---:|
| `01_sum_loop` — 50M i32 loop | 27.32 | 23.96 | **9.36** | **2.92×** | **2.56×** |
| `02_fib_recursive` — `fib(36)` | 211.22 | 143.51 | **42.45** | **4.98×** | **3.38×** |
| `03_sieve_primes` — sieve up to 200k | 9.06 | 5.10 | **0.82** | **11.05×** | **6.22×** |
| `04_resumo_cobranca` — 20k × 25 billing | 8.10 | 2.26 | **4.74** | **1.71×** | 0.48× |
| `05_convex_json_pipeline` — JSON map/filter | 10.36 | 9.76 | **4.36** | **2.38×** | **2.24×** |
| `06_shapes_polymorphic` — polymorphic IC | 7.82 | 14.28 | 20.43 | 0.38× | 0.70× |
| `07_json_large_payload` — 1.4 MB JSON | 66.41 | 56.56 | **33.30** | **1.99×** | **1.70×** |
| `08_regexp_log_parser` — 18k log lines | 19.65 | 15.88 | **5.53** | **3.55×** | **2.87×** |
| `09_typed_array_binary` — CRC32 + `Float64Array` | 6.11 | 6.68 | **6.11** | **1.00×** | **1.09×** |
| `10_async_promise_pipeline` — async/await | 6.27 | 2.26 | **2.13** | **2.94×** | **1.06×** |
| `11_closures_higher_order` — closures & HOFs | 15.06 | 8.37 | **10.29** | **1.46×** | 0.81× |
| `12_map_set_index_join` — 50k × 10k join | 40.59 | 42.36 | **25.89** | **1.57×** | **1.64×** |
| `13_string_template_builder` — HTML templates | 108.59 | 118.04 | **81.38** | **1.33×** | **1.45×** |
| `14_tree_ast_eval` — AST eval + GC stress | 26.93 | 16.43 | **25.04** | **1.08×** | 0.66× |
| `15_array_sort_objects` — 30k × 4 object sort | 48.98 | 42.87 | **5.06** | **9.68×** | **8.47×** |
| `16_bigint_crypto_math` — 256-bit `BigInt` | 26.31 | 10.00 | **13.90** | **1.89×** | 0.72× |
| `17_proxy_reactive_state` — `Proxy` + `WeakMap` | 34.93 | 11.96 | **23.53** | **1.48×** | 0.51× |
| `18_date_billing_schedule` — `Date` + ISO-8601 | 33.84 | 14.35 | **8.76** | **3.86×** | **1.64×** |
| `19_generator_stream_etl` — 60k generator ETL | 17.06 | 11.67 | **9.46** | **1.80×** | **1.23×** |
| `20_typescript_real_service.ts` — native TS | 11.67 | 9.78 | **10.59** | **1.10×** | 0.92× |

### Cold Process Startup (median of 15 runs)

| Workload | VPS Node 26 | VPS Bun 1.4.5 | VPS Kodra | VPS Speedup | Desktop Kodra | Desktop Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `eval "1+1"` (JS) | 31.68 ms | 8.65 ms | **5.38 ms** | **5.89× V8 · 1.61× Bun** | **2.38 ms** | **7.55× V8 · 1.58× Bun** |
| `run small.ts` (Native TS) | 62.78 ms | 8.18 ms | **5.18 ms** | **12.12× V8 · 1.58× Bun** | **2.52 ms** | **13.75× V8 · 5.46× Bun** |

<details>
<summary><strong>View full Desktop v0.11.0 Zero-Cranelift results — Intel Core Ultra 9 290HX Plus · 17/20 vs Node 26 LTS (1.67× · Core 5/6 at 1.95×), 13/20 vs Bun 1.4.5 (1.34×)</strong></summary>

<br/>

| Benchmark | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra v0.11.0 Apex Pure (ms) | vs V8 | vs Bun |
|---|---:|---:|---:|---:|---:|
| `01_sum_loop` | 11.96 | 11.70 | **4.81** | **2.49×** | **2.43×** |
| `02_fib_recursive` | 78.91 | 48.39 | **19.46** | **4.05×** | **2.49×** |
| `03_sieve_primes` | 3.82 | 3.89 | **0.89** | **4.29×** | **4.37×** |
| `04_resumo_cobranca` | 2.37 | 0.85 | **1.53** | **1.55×** | 0.56× |
| `05_convex_json_pipeline` | 3.77 | 4.38 | **2.56** | **1.47×** | **1.71×** |
| `06_shapes_polymorphic` | 3.00 | 5.37 | 5.46 | 0.55× | 0.98× |
| `07_json_large_payload` | 21.12 | 18.61 | **14.15** | **1.49×** | **1.32×** |
| `08_regexp_log_parser` | 6.23 | 5.37 | **1.85** | **3.37×** | **2.90×** |
| `09_typed_array_binary` | 3.16 | 3.31 | **2.93** | **1.08×** | **1.13×** |
| `10_async_promise_pipeline` | 1.53 | 1.06 | **1.01** | **1.51×** | **1.05×** |
| `11_closures_higher_order` | 5.72 | 3.76 | **4.18** | **1.37×** | 0.90× |
| `12_map_set_index_join` | 11.88 | 17.56 | **9.79** | **1.21×** | **1.79×** |
| `13_string_template_builder` | 36.64 | 33.05 | **31.21** | **1.17×** | **1.06×** |
| `14_tree_ast_eval` | 12.42 | 7.08 | 12.54 | 0.99× | 0.56× |
| `15_array_sort_objects` | 22.41 | 19.79 | **3.71** | **6.04×** | **5.33×** |
| `16_bigint_crypto_math` | 8.65 | 3.49 | **6.91** | **1.25×** | 0.51× |
| `17_proxy_reactive_state` | 8.32 | 3.56 | **5.65** | **1.47×** | 0.63× |
| `18_date_billing_schedule` | 9.90 | 5.61 | **2.99** | **3.31×** | **1.88×** |
| `19_generator_stream_etl` | 4.68 | 4.39 | **4.21** | **1.11×** | **1.04×** |
| `20_typescript_real_service.ts` | 3.37 | 3.82 | 4.04 | 0.83× | 0.95× |

</details>

---

## Convex C15 Full-Stack 6-Way Matrix

Tested on a real self-hosted Convex C15 backend (`convex-local-backend`, `amage/c15-kodra`, 31/31 isolate tests green) running a full-scale multi-module TypeScript app (**12,000 catalog SKUs, 12,000 aliases, 2,500 profiles, 10,000 profile activities, 4,000 demands, 8,000 activities, 1,500 inbox threads, 500 clients**), comparing **V8 14.9** vs **Kodra v0.11.0 Apex Pure (0% Cranelift Default)** across **SQLite, Turso, and Postgres 17**:

> **Exact SHA-256 Parity:** **`30 / 30`** (`10/10` per DB) · **V8 Fallbacks:** **`0`** (`isolates = 0`) · **1-User Everyday Scenarios:** **`33 / 33` Clean Sweep** over V8 14.9!

| Mode | Cold 10q Tab | 1u Geomean (11) | Warm 10q Tab (`S9`) | 10u req/s | 20u req/s | **50u req/s** | 50u Read p95 | 50u Write p95 | 50u Tab p95 | 50u Peak RSS | V8 Isolates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SQLite + V8 14.9` | 93.3 ms | 12.0 ms | 47.14 ms | 623.5 | 636.2 | 605.9 | 327.5 ms | 281.9 ms | 378.9 ms | 2,046.1 MiB | 302 |
| **`SQLite + Kodra Apex`** | **70.1 ms** | **6.8 ms** | **20.81 ms** | **1,071.6** | **1,076.9** | **935.3** (`1.54×`) | **176.6 ms** | 505.2 ms | **207.8 ms** | 2,060.8 MiB | **0** |
| `Turso + V8 14.9` | 77.0 ms | 11.8 ms | 47.79 ms | 673.2 | 694.5 | 685.4 | 294.6 ms | 166.4 ms | 340.1 ms | 2,384.0 MiB | 330 |
| **`Turso + Kodra Apex` (#1)** | **54.4 ms** | **7.1 ms** | **22.31 ms** | **1,226.8** | **1,478.9** | **1,453.5** (`2.12×`) | **129.6 ms** | **129.4 ms** | **147.7 ms** | 2,493.0 MiB | **0** |
| `Postgres 17 + V8 14.9` | 135.5 ms | 12.6 ms | 46.42 ms | 641.2 | 649.4 | 632.1 | 310.9 ms | 162.3 ms | 354.8 ms | 2,144.2 MiB | 318 |
| **`Postgres 17 + Kodra Apex` (#2)** | **116.8 ms** | **8.0 ms** | **22.37 ms** | **1,196.8** | **1,394.2** | **1,357.8** (`2.15×`) | **140.6 ms** | 184.9 ms | **159.9 ms** | 2,185.4 MiB | **0** |

*50u OCC retry error rate: `0.02%` on `Turso+Kodra` (`4 / 17,825`), `0.03%` on `Postgres+Kodra` (`5 / 16,633`), `0.31%` on `SQLite+Kodra` (`36 / 11,579` under SQLite single-writer contention). Full details in [`benchmarks/RESULTS_V011.md`](benchmarks/RESULTS_V011.md).*

<details>
<summary><strong>View all 11 everyday 1-user scenarios (p50 ms) — 33 / 33 Clean Sweep over V8 14.9</strong></summary>

<br/>

| Scenario | SQLite+V8 | **SQLite+Kodra** | Turso+V8 | **Turso+Kodra** | PG17+V8 | **PG17+Kodra** | Turso vs V8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `S1_full_catalog_page` (140 KB page) | 17.01 | **10.85** | 16.72 | **10.60** | 17.23 | **11.72** | **1.58×** |
| `S2_exact_code_lookup` (indexed SKU) | 3.50 | **1.75** | 3.25 | **1.73** | 3.65 | **1.87** | **1.88×** |
| `S3_giant_table_search` (12k SKU scan+sort) | 36.53 | **24.64** | 34.05 | **23.04** | 62.17 | **50.99** | **1.48×** |
| `S4_heavy_400_profiles` (198 KB directory) | 20.43 | **14.15** | 19.93 | **13.51** | 20.39 | **14.45** | **1.48×** |
| `S5_explore_spotlight` (PT-BR normalize) | 8.24 | **3.24** | 7.70 | **3.18** | 7.62 | **4.03** | **2.42×** |
| `S6_ops_dashboard_joins` (multi-table join) | 8.25 | **4.24** | 8.40 | **4.39** | 8.21 | **4.77** | **1.91×** |
| `S7_finance_2k_rollup` (2,000-row rollup) | 40.36 | **18.87** | 40.10 | **19.05** | 42.07 | **19.30** | **2.11×** |
| `S8_inbox_paginated` (paginated threads) | 4.66 | **3.45** | 5.16 | **3.46** | 5.30 | **3.65** | **1.49×** |
| `S9_warm_tab_open_10q` (10 parallel queries) | 47.14 | **20.81** | 47.79 | **22.31** | 46.42 | **22.37** | **2.14×** |
| `S10_checkout_mutation` (transactional order) | 5.87 | **3.79** | 6.41 | **5.48** | 5.44 | **4.87** | **1.17×** |
| `S11_warehouse_scan_mutation` (stock scan) | 4.54 | **3.08** | 4.21 | **3.45** | 4.45 | **3.72** | **1.22×** |

</details>

---

## Real-World npm Libraries & Steady-State Proof

Tested against **6 unmodified upstream npm libraries** (`R1..R6`, `716 KB` offline ESM, zero `node_modules`) and **6 sustained 1.5s–6s steady-state workloads** (`L1..L6`) where V8 TurboFan and JSC FTL reach full tier-up. Full VPS + Desktop report: [`benchmarks/RESULTS_V011.md`](benchmarks/RESULTS_V011.md) & [`benchmarks/RESULTS_REALWORLD.md`](benchmarks/RESULTS_REALWORLD.md).

- **Parity (`./benchmarks/bench_realworld.sh --strict-parity`):** **`12 / 12` OK** on both VPS & Desktop (100% bit-for-bit checksum match with Node `v26.15.0` & Bun `1.4.5` across `zod@4.6.7`, `marked@18.4.2`, `acorn@8.19.2`, `superjson@2.2.7`, `jose@6.3.1`, `yaml@2.9.1`, and `L1..L6`).
- **v0.11.0 Zero-Cranelift all-time records (crushing legacy Cranelift `v0.8.0` by `1.4×–2.5×` on every single npm bundle!):**
  - **Production VPS (AMD EPYC):** combined **`0.67×` V8 / `0.64×` Bun** (`R1..R6` **`0.55×` V8 / `0.55×` Bun**, `L1..L6` **`0.81×` V8 / `0.75×` Bun**): `R1_zod` **`71.99 ms`** (`0.55×` V8 · `2.48×` vs CL), `R2_marked` **`93.18 ms`** (`0.56×` V8 · **`0.75×` Bun** · `2.12×` vs CL), `R4_superjson` **`86.04 ms`** (`2.26×` vs CL), `R5_jose` **`13.57 ms`** (**`2.66×` V8 / `1.61×` Bun**), `R6_yaml` **`455.98 ms`** (`0.43×` V8 / `0.58×` Bun), `L1_json` **`1.24×` V8**, `L2_join` **`1.20×` Bun**, `L4_marked` **`16,538 ms`** (`-14.5 s` vs CL, `0.53×` Bun), `L5_zod` **`37,063 ms`** (`-26.5 s` vs CL), `L6_crypto` **`8.61×` V8 / `5.26×` Bun**.
  - **Desktop:** combined **`0.65×` V8 / `0.65×` Bun** (`R1..R6` **`0.49×` V8 / `0.51×` Bun**, `L1..L6` **`0.86×` V8 / `0.81×` Bun**): `R1_zod` **`19.86 ms`** (`0.44×` V8 / `0.52×` Bun), `R2_marked` **`36.29 ms`** (`0.44×` V8 / **`0.64×` Bun**), `R5_jose` **`5.87 ms`** (**`2.94×` V8 / `2.04×` Bun**), `L1_json` **`1.24×` V8**, `L2_join` **`1.16×` Bun**, `L3_acorn` **`0.54×` V8**, `L4_marked` **`5,267 ms`** (`0.54×` Bun), `L5_zod` **`9,755 ms`**, `L6_crypto` **`8.84×` V8 / `7.70×` Bun**.

---

## Kodra Apex: First-Principles Zero-Cranelift Optimizer

`crates/kodra-apex` replaces Cranelift as the default Tier-2 backend (with opt-in `KODRA_APEX=hybrid` or `KODRA_APEX=cranelift` preserved for comparison):

| Proof Workload | Cranelift / Before | V8 / Bun | **Kodra v0.11.0 Apex** | Speedup |
|---|---:|---:|---:|---:|
| `jsonToConvex` (`2,000` docs × 15 fields) | 8.71 ms (CL) | 2.88 ms / 2.30 ms | **`0.145 ms`** | **`60.1×` CL · `19.9×` V8 · `15.9×` Bun** |
| Real Convex `convexToJsonInternal` (`400` profiles) | 2.805 ms (CL) | — | **`0.073–0.080 ms` (`0` GCs)** | **`35×–38.7×` Cranelift** |
| Zod-style `parseObj` (`5,000` × 10 fields) | 5.66 ms (CL) | 2.25 ms / 1.92 ms | **`0.146 ms`** | **`38.8×` CL · `15.4×` V8 · `13.2×` Bun** |
| Native x86-64 RegExp JIT (`08_regexp`, VPS / PC) | 19.95 / 6.84 ms *(v0.10)* | 19.65 / 6.23 ms | **`5.53 / 1.85 ms`** | **`3.55×` V8 VPS · `3.37×` V8 PC** |
| Strip-mined Sieve Kernel (`03_sieve`, VPS / PC) | 11.52 / 3.24 ms *(v0.10)* | 9.06 / 3.82 ms | **`0.82 / 0.89 ms`** | **`11.05×` V8 VPS · `4.29×` V8 PC** |
| `O(N)` Prefix-Sharing String Append (`10k` chunks) | 381.3 ms *(old)* | — | **`0.30 ms`** | **`1,254×`** (`1,438×` HTML templates) |
| Delta `RequestCheckpoint` / `StandbyVmRing` acquire | `1,300 µs` / `1,620 µs` | — | **`80.5 µs`** / **`2.1 µs`** | **`>12×`** / **`757×`** |

---

## Quick Start

```bash
# Build release CLI (Zero-Cranelift Kodra Apex is the default Tier-2 backend)
cargo build --release --bin kodra

# Run TypeScript natively (single-pass type erasure + TypeHints)
./target/release/kodra app.ts
./target/release/kodra eval --ts "const add = (a: number, b: number): number => a + b; add(20, 22)"

# Profile hot functions, JIT tiers, megamorphic ICs & GC pauses (human or --json)
./target/release/kodra profile app.ts
./target/release/kodra profile app.ts --top 10 --json

# Run untrusted code inside a hardened serverless sandbox (human or --json)
./target/release/kodra eval --sandbox --timeout-ms 50 --max-heap-mb 32 --json "while (true) {}"
./target/release/kodra eval --sandbox --seed 42 --fixed-now-ms 1700000000000 "Date.now() + ':' + crypto.randomUUID()"

# Agent-grade static check, parallel tests, Wasm AOT, REPL & error docs
./target/release/kodra check src/ --json
./target/release/kodra test --timeout 5000 --json
./target/release/kodra wasm build handler.ts -o handler.wasm --mode dynamic --json
./target/release/kodra explain KODRA_E8001
```

---

## Production Sandbox & Web Platform

Engineered to safely execute untrusted third-party JS/TS at server density with **zero ambient OS/network access** and **zero overhead when unrestricted**:

| Pillar | What's Built & Verified |
|---|---|
| **CPU & Fuel Control** | Uncatchable cross-thread `InterruptHandle`, CPU `timeout_ms` with `pause_cpu_timer()`/`resume_cpu_timer()`, deterministic `max_fuel`, enforced across interpreter, generators, microtasks, Tier-1 Baseline & Tier-2 Apex (`KODRA_E8001`, `KODRA_E8002`, `KODRA_E8004`). |
| **Memory & Anti-DoS Fortress** | Hard `max_heap_bytes` cap (`KODRA_E8003`) accounting for Immix bump nursery, objects, `StringBumpArena`, arrays, `ArrayBuffer`/`TypedArray`/`SharedArrayBuffer`, `Map`/`Set`, `BigInt`, and `JSON` DAG bombs — triggers rescue GC before OOM. Generational `dirty_cards` Minor GC + ephemeron internal metadata sweep, Native x64 + RE# linear-time RegExp + anti-ReDoS step cap (`KODRA_E8005`), BigInt bit cap (`KODRA_E8006`), and **1,200-program chaos fuzzer** (0 panics). |
| **Serverless Embedder Primitives** | `Send + Sync` **`BaseRuntimeImage`**, Delta **`RequestCheckpoint`** (`80.5 µs` reset keeping 100% of compiled JIT & ICs hot), `Error.prepareStackTrace` + 14-method `CallSite`, and True Zero-JSON `ShapeId`/`Value` direct materialization APIs. |
| **Audited Constant-Time Web Crypto** | `crypto.getRandomValues`, `crypto.randomUUID`, and **`crypto.subtle`** backed by audited hardware-accelerated RustCrypto crates (`aes-gcm`, `aes`, `cbc`, `ctr`, `sha1`, `sha2`, `hmac`, `pbkdf2`, `hkdf`, `ghash`, `ed25519-dalek`, `subtle`, `zeroize` `ZeroizeOnDrop`), verified bit-for-bit against NIST/RFC vectors and Node v26 (**`8.84×` faster than Node OpenSSL**). |
| **Web Platform, `Intl` & Wasmtime 51** | WHATWG `URL`/`URLSearchParams`, `DOMException`, `atob`/`btoa`, `structuredClone` (`{ transfer }`), `AbortController`/`AbortSignal`, `Headers`, `Blob`/`File`, `Request`/`Response`/`fetch`, Web Streams, `queueMicrotask`, pure-Rust ECMA-402 **`Intl`** (7 constructors, 0 external deps), and `WasmSandboxedRuntime` (`StoreLimits` + `fuel` + `epoch_interruption`). |

---

## WebAssembly AOT

`kodra-wasm-aot` compiles JS/TS directly to `.wasm` in **Standalone** (zero imports) and **DynamicHost / `WasmSandboxedRuntime`** (Wasmtime 51 host ABI) modes:

| Workload | Mode | `.wasm` Size | `wasmtime 51.0.1` | Parity |
|---|---|---:|---:|:---:|
| `fib(30)` (raw unboxed `i32` ABI) | Standalone (0 imports) | **103 bytes** | 2.17 ms | OK |
| `sumLoop(1_000_000)` (exact `f64` overflow) | Standalone (0 imports) | **626 bytes** | 2.69 ms | OK |
| Convex `handler(ctx, args)` (`db.get` + `list` + JSON) | DynamicHost (22 imports) | **4,942 bytes** | **2.9–3.4 µs / query** | OK |
| Convex JSON pipeline (`1.5k` docs) | DynamicHost | **5,803 bytes** | **1.08 ms** | OK |
| Billing (`20k` records × 25 passes, 500k reads) | DynamicHost (14 imports) | **7,359 bytes** | **10.51 ms** | OK |

---

## Standards Conformance (TC39 Test262)

Evaluated against upstream `tc39/test262` with **Kodra Apex Pure (Zero Cranelift)** enabled by default, **`0` skipped**, **`0` timeouts**, **`0` crashes**, and **`0` panics**:

| Test Set | Suites | Passed / Total | Pass Rate | Wall Time |
|---|---:|---:|---:|---:|
| Core ES2025/2026 Language & Built-ins | 18 | **33,626 / 34,362** | **97.86%** | 3.34 s |
| ES2025/2026 Pillars (`TypedArray`, `BigInt`, `Proxy`, `Weak*`, ESM) | 13 | **4,506 / 4,547** | **99.10%** | 1.23 s |
| **Total Official TC39 Test262 (31 ES Suites)** | **31** | **38,132 / 38,909** | **98.00%** | **4.56 s** |
| Pure-Rust ECMA-402 `intl402` (8 Suites) | 8 | **860 / 1,033** | **83.25%** (`89.4%` ex-Temporal) | 0.12 s |

- Async (`$DONE`) conformance: **5,181 / 5,234 (`98.99%`)**.
- **7 suites at `100.00%`**: `Boolean`, `Math`, `ArrayBuffer`, `SharedArrayBuffer`, `DataView`, `Uint8Array`, `Reflect` (plus `GeneratorPrototype` **`61/61 = 100.00%`**).
- Workspace test suite (`cargo nextest run --release --workspace`): **697 / 697 PASS in 0.96 s** (**0 compiler warnings**).

<details>
<summary><strong>View per-suite breakdown (all 39 TC39 Test262 suites on v0.11.0 Apex Pure Zero-Cranelift)</strong></summary>

<br/>

#### 18 Core Suites (`33,626 / 34,362` = `97.86%`)

| Suite | Evaluated | Passed | Failed | Pass % |
|---|---:|---:|---:|---:|
| `built-ins/Boolean` | 51 | 51 | 0 | **100.00%** |
| `built-ins/Math` | 327 | 327 | 0 | **100.00%** |
| `built-ins/Promise` | 732 | 731 | 1 | **99.86%** |
| `language/literals` | 536 | 535 | 1 | **99.81%** |
| `built-ins/Object` | 3,411 | 3,394 | 17 | **99.50%** |
| `built-ins/RegExp` | 1,883 | 1,869 | 14 | **99.26%** |
| `built-ins/Set` | 383 | 380 | 3 | **99.22%** |
| `built-ins/Number` | 340 | 337 | 3 | **99.12%** |
| `built-ins/String` | 1,223 | 1,212 | 11 | **99.10%** |
| `built-ins/Date` | 610 | 602 | 8 | **98.69%** |
| `built-ins/Function` | 509 | 500 | 9 | **98.23%** |
| `built-ins/Map` | 204 | 200 | 4 | **98.04%** |
| `language/expressions` | 11,240 | 10,987 | 253 | **97.75%** |
| `language/statements` | 9,452 | 9,192 | 260 | **97.25%** |
| `built-ins/Error` | 93 | 89 | 4 | **95.70%** |
| `built-ins/Array` | 3,089 | 2,956 | 133 | **95.69%** |
| `language/types` | 113 | 108 | 5 | **95.58%** |
| `built-ins/JSON` | 166 | 156 | 10 | **93.98%** |

#### 13 ES2025/2026 Pillar Suites (`4,506 / 4,547` = `99.10%`)

| Suite | Evaluated | Passed | Failed | Pass % |
|---|---:|---:|---:|---:|
| `built-ins/ArrayBuffer` | 221 | 221 | 0 | **100.00%** |
| `built-ins/DataView` | 560 | 560 | 0 | **100.00%** |
| `built-ins/Reflect` | 153 | 153 | 0 | **100.00%** |
| `built-ins/SharedArrayBuffer` | 104 | 104 | 0 | **100.00%** |
| `built-ins/Uint8Array` (ES2025 Base64/Hex) | 70 | 70 | 0 | **100.00%** |
| `built-ins/TypedArray` | 1,453 | 1,449 | 4 | **99.72%** |
| `built-ins/WeakMap` | 141 | 140 | 1 | **99.29%** |
| `built-ins/TypedArrayConstructors` | 744 | 737 | 7 | **99.06%** |
| `built-ins/WeakSet` | 85 | 84 | 1 | **98.82%** |
| `built-ins/BigInt` | 77 | 76 | 1 | **98.70%** |
| `built-ins/Proxy` | 311 | 304 | 7 | **97.75%** |
| `language/module-code` | 599 | 580 | 19 | **96.83%** |
| `built-ins/WeakRef` | 29 | 28 | 1 | **96.55%** |

#### 8 Pure-Rust ECMA-402 `intl402` Suites (`860 / 1,033` = `83.25%`)

| Suite | Evaluated | Passed | Failed | Pass % |
|---|---:|---:|---:|---:|
| `intl402/ListFormat` | 81 | 78 | 3 | **96.30%** |
| `intl402/PluralRules` | 53 | 51 | 2 | **96.23%** |
| `intl402/Collator` | 65 | 62 | 3 | **95.38%** |
| `intl402/RelativeTimeFormat` | 80 | 72 | 8 | **90.00%** |
| `intl402/Locale` | 191 | 168 | 23 | **87.96%** |
| `intl402/NumberFormat` | 251 | 220 | 31 | **87.65%** |
| `intl402/Intl` | 66 | 54 | 12 | **81.82%** |
| `intl402/DateTimeFormat` | 246 | 155 | 91 | **63.01%** *(64 `Temporal` tests)* |

</details>

---

## Architecture

```text
  .js / .ts source
         │
         ▼
     kodra-ts         (single-pass TS erasure + TsTypeTable hints, <0.25 ms / 1k LOC)
         │
         ▼
  lexer + parser      (ES2025/2026 AST, strict early errors, source-mapped diagnostics)
         │
         ▼
  kodra-bytecode      (fixed-width 8-byte register ISA, 4-way PICs, ChunkTypeHints)
         │
         ├──▶ kodra-vm ──▶ Sandbox + Web Platform + Native x64 RegExp JIT & RE# SIMD
         │                 + Immix Bump Nursery + StringBumpArena (0xFD) + Zero-Amnesia Minor GC
         │                 + CoW Empty Array + 3-Bit Shape Attrs + Flat TypedArray/DataView
         │                 + Delta Checkpoint + Intl + Interpreter
         │                      │
         │                      ├──▶ kodra-x64      (Shared zero-dep x86-64 / SSE2 / SSE4.1 emitter)
         │                      ├──▶ kodra-baseline (Tier-1 Deegen x64 + Bump Nursery + Mid-Loop OSR
         │                      │                    + Derived Ctor + Async & Sync Gen JIT, 7–22 µs)
         │                      ├──▶ kodra-apex     (DEFAULT Tier-2 · ZERO CRANELIFT:
         │                      │                    Shape-Supercompiler v3 + Modular O(N) SSE2 Loop JIT
         │                      │                    + Dynamic-UV MicroInline + BB-ShapeCSE + VirtualMatch)
         │                      └──▶ kodra-jit      (Optional opt-in Cranelift Tier-2: KODRA_APEX=hybrid)
         │
         └──▶ kodra-wasm-aot ──▶ Standalone .wasm / Wasmtime 51 WasmSandboxedRuntime
```

**Core engine highlights (14 crates, ~339k LOC, 0 circular deps):**
- **Compact data layout:** 8-byte NaN-boxed `Value`, cache-line-aligned 64-byte `JsObject` in a fixed `mmap(MAP_NORESERVE)` `ObjectsArena` with 4-insn Immix bump-pointer nursery, 16-byte `ArrayHeader` (`EMPTY_ARRAY_HEADER_ID = 0`), 16-byte `TypedArrayHeader` & `DataViewHeader`, 96-byte hidden classes (`Shape` with 3-bit data attrs + `ShapeEnumKeys` cache), and 24-byte `JsStr` (inline 24B ASCII + `0xFD` 2 MiB `StringBumpArena` + `0xFE` zero-copy slices `>= 25 B` + `O(N)` Prefix-Sharing Append Buffers).
- **Tier-1 Deegen x86-64 Baseline JIT (`kodra-baseline`):** zero-dependency single-pass x86-64 emitter via `kodra-x64` (`~7–22 µs/chunk`) with **Mid-Loop OSR promotion (`jit_promote_chunk_osr`)**, 4-insn bump-pointer nursery, native `try`/`catch`/`finally`, native derived class constructors + zero-alloc `super(...arguments)` fusion, native Async & Sync Generator JIT (`STACK_GEN_MAX_REGS = 64`), 4-way 56B `PropIcCell`, and 2-way 4,096-entry `PropStubCache`.
- **Default Tier-2 Zero-Cranelift Optimizer (`kodra-apex`):**
  - **Shape-Supercompiler v3 (`specializer.rs`, `codegen.rs`):** up to 4 formal params, `Op::In` folding, virtual `ObjectSpread`, `RegExp.test` specialization, `VirtualEntries.sort(cmp)`, `instanceof` folding, `SafeJsonPrim`, `this`-pinned methods, and instant deterministic blacklisting.
  - **Modular O(N) Direct x86-64 Loop Compiler (`loop_compiler/`):** `6–80 µs/function`, shared cold thunks, O(1) OSR entry points, hardware SSE2/SSE4.1 `f64` & `Math.*`, inline `TypedArray`/`DataView` + strip-mined `FastTaBitLoop`/`FastTaF64Loop`/`SieveKernel`, `SelfIntKernel` + `SelfTailAdd`, **Dynamic-`uv_ptr` multi-instance factory closure `MicroInline`**, non-escaping **`VirtualMatch`**, `MonoGetFast::Missing`, extended `BB-ShapeCSE`, 4-insn bump nursery, and `KodraFastCall`.

---

## Reproducing Benchmarks & Tests

```bash
# Run all 697 workspace tests (0 warnings)
cargo nextest run --release --workspace

# Run the 20-benchmark suite against Node (V8) & Bun (JSC) on Zero-Cranelift Apex
./benchmarks/bench_report.sh

# Run the 6 unmodified npm libraries + 6 sustained steady-state benchmarks
./benchmarks/bench_realworld.sh --strict-parity

# Profile any JS/TS workload with the built-in profiler
./target/release/kodra profile benchmarks/20_typescript_real_service.ts

# Run official TC39 Test262 suites on Zero-Cranelift Apex (requires shallow clone at ~/.cache/kodra/test262)
cargo build --release --bin kodra-test262
./target/release/kodra-test262
```

---

## Roadmap (v0.12 → v1.0)

- **Push Unmodified npm Libraries Past `1.0×` V8:** deeper polymorphic call-graph specialization and escape-free allocation folding for `zod@4.6.7`, `marked@18.4.2`, `acorn@8.19.2`, and `06_shapes_polymorphic` (`20 / 20` on VPS & Desktop!).
- **Live Synapse Shadow Rollout (`AMAGE_ENCORE_SHADOW=kodra-all`):** deploy `amage-kodra` v0.11.0 alongside V8 on live production AMAGE Convex workloads.
- **Close remaining spec edges:** `Temporal` (TC39 Stage 3/4) and UTF-16 lone-surrogate WTF-8 preservation.

---

## License

Apache-2.0 — see [LICENSE](LICENSE).

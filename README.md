<p align="center">
  <img src="assets/logo.svg" alt="amage-kodra logo" width="116" height="116" />
</p>

<h1 align="center">amage-kodra</h1>

<p align="center">
  <strong>A from-scratch, 4-Tier zero-Cranelift JavaScript &amp; TypeScript engine written in Rust.</strong><br/>
  Whole-Function CFG-SSA Tier-3 (`kodra-turbo` + PEA v6 `DeoptMatPlan`) &middot; Kodra Apex Shape-Supercompiler &middot; Native x64 RegExp JIT &middot; `HBT-64` GC &middot; `L2-TDM` SSE2 Shapes &middot; Audited RustCrypto &middot; Pure-Rust Intl &middot; WebAssembly AOT.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-v0.12.0-1F2937?style=flat-square" alt="v0.12.0" />
  <img src="https://img.shields.io/badge/Double%2020%2F20%20Clean%20Sweep-2.31%C3%97%20VPS%20%C2%B7%201.91%C3%97%20PC%20vs%20V8-FF2E4D?style=flat-square" alt="Double 20/20 Clean Sweep: 2.31x VPS · 1.91x PC vs V8" />
  <img src="https://img.shields.io/badge/vs%20Bun%201.4.5-16%2F20%20%C2%B7%201.61%C3%97%20VPS%20%C2%B7%201.45%C3%97%20PC-FF7A18?style=flat-square" alt="16/20 · 1.61x VPS · 1.45x PC vs Bun" />
  <img src="https://img.shields.io/badge/Test262-98.00%25%20(38%2C132%2F38%2C909)-2EA043?style=flat-square" alt="Test262 98.00%" />
  <img src="https://img.shields.io/badge/Convex%20C15-2.12%C3%97%20V8%20%C2%B7%2030%2F30%20Parity%20%C2%B7%200%20V8-0EA5E9?style=flat-square" alt="Convex C15 2.12x V8 · 30/30 Parity · 0 V8" />
  <img src="https://img.shields.io/badge/license-Apache--2.0-3B82F6?style=flat-square" alt="Apache-2.0" />
</p>

<p align="center">
  <a href="#standalone-benchmarks">VPS &amp; Desktop Benchmarks</a> &middot;
  <a href="#convex-c15-full-stack-6-way-matrix">Convex C15 Proof</a> &middot;
  <a href="#real-world-npm-libraries--steady-state-proof">Real-World npm Libs</a> &middot;
  <a href="#kodra-apex-first-principles-zero-cranelift-optimizer">4-Tier Turbo &amp; Apex</a> &middot;
  <a href="#production-sandbox--web-platform">Sandbox &amp; Web APIs</a> &middot;
  <a href="#standards-conformance-tc39-test262">Test262</a> &middot;
  <a href="#architecture">Architecture</a> &middot;
  <a href="benchmarks/RESULTS_V012.md">Full v0.12 Report</a>
</p>

<br/>

<p align="center">
  <img src="assets/benchmarks.svg" alt="amage-kodra v0.12.0 4-Tier Turbo Zero-Cranelift benchmark snapshot vs Node 26 LTS, Bun 1.4.5 and Convex C15 V8 14.9" width="900" />
</p>

---

## Why amage-kodra?

Built from first principles by **AMAGE Systems Infrastructure (`amage-si`)** in Tapejara, RS (Brazil) for multi-tenant serverless isolates, embedded Convex backends, AI coding-agent workflows, and WebAssembly runtimes:

- **100% from scratch in Rust — True 4-Tier Zero-Cranelift Engine (`Interpreter → Tier-1 Baseline → Tier-2 Apex / loop_compiler → Tier-3 kodra-turbo`).** Zero V8, Zero SpiderMonkey, Zero JSC, Zero QuickJS, and Zero Cranelift by default. A clean **15-crate workspace** (~367k LOC, including **`kodra-turbo`** 27k LOC and shared **`kodra-x64`**, 0 circular dependencies, 0 compiler warnings, **782 / 782 tests green**, including **85 / 85 `kodra-turbo`** tests & **160** deterministic fuzz programs).
- **Double `20 / 20` Clean Sweep Over Node 26 LTS (V8 14.6) (`40 / 40` Wins, Zero Losses!) & `16 / 20` (`1.61×`) Over Bun 1.4.5:**
  - **Production VPS (`amage-ci`, AMD EPYC 32 vCPU, 0% Cranelift):** **`20 / 20` wins vs Node 26** at **`2.31×` overall geomean** (Core **`6/6` at `3.33×`**, Real-World **`14/14` at `1.98×`**, slowest win `1.16×`!) and **`16 / 20` wins vs Bun 1.4.5** at **`1.61×` overall geomean** (`03_sieve` **`11.89×`**, `15_sort` **`9.45×`**, `02_fib` **`4.78×`**, `18_date` **`3.81×`**, `01_sum` **`3.30×`**, `08_regexp` **`3.28×`**, `10_async` **`2.93×`**, `04_resumo` **`2.56×`**, `05_convex` **`2.36×`**, `06_shapes` **`1.21×` V8 / `1.90×` Bun**, `20_ts_svc` **`1.30×` V8 / `1.17×` Bun**, cold TS startup **`5.41 ms = 12.60×` V8**).
  - **Desktop (`Intel Core Ultra 9 290HX Plus`, 0% Cranelift):** **`20 / 20` wins vs Node 26** at **`1.91×` overall geomean** (Core **`6/6` at `2.44×`**, Real-World **`14/14` at `1.71×`**, slowest win `1.13×`!) and **`15 / 20` wins vs Bun 1.4.5** at **`1.45×`** (`06_shapes` **`2.38 ms = 1.28×` V8 / `2.18×` Bun**, `20_ts_svc` **`2.86 ms = 1.33×` V8 / `1.40×` Bun**, `11_closures` **`1.62×` V8 / `1.08×` Bun**, cold TS startup **`2.76 ms = 13.11×` V8**).
- **Whole-Function CFG-SSA Tier-3 (`kodra-turbo`) + `HBT-64` GC + `L2-TDM` SSE2 Shapes:** SSA `BlockParam` IR with dominator-tree GVN, global guard/shape elimination, polymorphic `ShapeSwitch`, closure-chain upvalue inlining (`LoadCalleeUpvalue`), read-only `GuardShape`, inline 24B `JsStr` `===`, **`PEA v6`** (Partial Escape Analysis + Escape Min-Cut Multi-Sink + **`DeoptMatPlan`** cold-stub materialization + Zod Diamond Jump-Threading — proven **0 objects / 0 strings** across 1,000 live x86-64 calls!), paired with **`HBT-64`** 2-level dirty-card bitmaps, single-pass zero-read sweep, pooled closures, and **`L2-TDM`** flat SSE2 hidden-class lookups (`shape.rs`).
- **Real-World Unmodified npm Libraries & Sustained Steady-State (`12/12` Parity OK — Desktop All-Time Record):** Desktop combined geomean hit **`0.70×` V8 / `0.74×` Bun** with **`L1..L6` at `0.91×` V8 / `0.88×` Bun** (`L3_acorn` `0.54× →` **`0.71×` V8 & `0.71×` Bun**, `L2_join` **`1.03×` V8 / `1.19×` Bun**, `L6_crypto` **`11.01×` V8 / `9.29×` Bun**, `R1_zod` **`0.60×` V8 / `0.80×` Bun**, `R5_jose` **`3.69×` V8 / `3.24×` Bun**); VPS **`0.65×` V8 / `0.65×` Bun** (`L3_acorn` cut **`-2.54 s`**, `R2_marked` **`0.61×` V8 / `0.78×` Bun**, `L1_json` **`1.24×` V8**, `L6_crypto` **`7.88×` V8 / `4.89×` Bun**).
- **Full-Stack Convex C15 Dominance Over V8 14.9:** Embedded inside a real full-scale Convex server (`12k` SKUs, `2.5k` profiles, `4k` demands) with **0% Cranelift** and **0 V8 isolates/fallbacks (`isolates = 0`, `v8Heap = 0 MiB`)**: **`30 / 30` exact SHA-256 parity**, **`Postgres 17 + Kodra` #1 at 50u (`1,170.4 req/s` = `1.94×` PG17+V8 / `2.12×` SQLite+V8, `-51.8%` read p95)**, **`Turso + Kodra` #1 at 20u (`1,267.1 req/s` = `2.07×` Turso+V8)**, **`SQLite + Kodra` `988.4 req/s` at 50u (`1.79×` SQLite+V8, up from `1.54×`)**, and **Warm 10q tab `2.30×–2.45×` faster than V8 (`21.6–22.5 ms`)** (`KODRA_TURBO=auto` beats `off` in back-to-back A/B at both 20u & 50u).
- **98.00% Official TC39 Test262 Conformance — ZERO Regressions in BOTH `auto` & `all`:** **38,132 / 38,909** across 31 ES2025/2026 suites (**7 suites at `100.00%`**, 13 ES2025/2026 pillar suites at **`99.10%`**, `TypedArray` **`99.72%`**, `Object` **`99.50%`**, `RegExp` **`99.26%`**, `GeneratorPrototype` **`61/61 = 100.00%`**, **`0` skipped, `0` timeouts, `0` panics, `0` crashes**) — identical `38,132 / 38,909` even with `KODRA_TURBO=all` forcing every eligible function through Tier-3 CFG-SSA + PEA v6 — plus **860 / 1,033** on pure-Rust ECMA-402 `intl402`.

---

## Standalone Benchmarks

Evaluated across **20 workloads** (`01..06` Core + `07..20` Real-World JS/TS) comparing **`kodra 0.12.0` Default 4-Tier Zero-Cranelift (`ApexBackend` + `kodra-turbo`)**, **Node.js `v26.15.0` Active LTS (V8 `14.6`)**, and **Bun `1.4.5` (JSC)** with **100% checksum parity (`20/20` OK)**. Full raw tables: [`benchmarks/RESULTS_V012.md`](benchmarks/RESULTS_V012.md).

### Production VPS — AMD EPYC 32 vCPU (Ubuntu 24.04 / Linux 7.0.14) — **0% Cranelift**

> **vs Node v26.15.0 Active LTS (V8 14.6):** **`20 / 20` CLEAN SWEEP**, **`2.31×` overall geomean** (Core **`6/6`** at **`3.33×`** · Real-World **`14/14`** at **`1.98×`**)
> **vs Bun 1.4.5 (JSC):** **`16 / 20` WINS (ALL-TIME RECORD)**, **`1.61×` overall geomean** (Core **`5/6`** at **`2.40×`** · Real-World **`11/14`** at **`1.36×`**)

| Benchmark | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra v0.12.0 4-Tier Turbo (ms) | vs V8 | vs Bun |
|---|---:|---:|---:|---:|---:|
| `01_sum_loop` — 50M i32 loop | 27.40 | 24.55 | **8.30** | **3.30×** | **2.96×** |
| `02_fib_recursive` — `fib(36)` | 204.70 | 140.80 | **42.82** | **4.78×** | **3.29×** |
| `03_sieve_primes` — sieve up to 200k | 9.63 | 6.09 | **0.81** | **11.89×** | **7.52×** |
| `04_resumo_cobranca` — 20k × 25 billing | 8.42 | 2.17 | **3.29** | **2.56×** | 0.66× |
| `05_convex_json_pipeline` — JSON map/filter | 10.47 | 9.13 | **4.43** | **2.36×** | **2.06×** |
| `06_shapes_polymorphic` — polymorphic IC | 9.18 | 14.42 | **7.58** | **1.21×** | **1.90×** |
| `07_json_large_payload` — 1.4 MB JSON | 63.10 | 53.82 | **31.89** | **1.98×** | **1.69×** |
| `08_regexp_log_parser` — 18k log lines | 18.03 | 14.85 | **5.50** | **3.28×** | **2.70×** |
| `09_typed_array_binary` — CRC32 + `Float64Array` | 7.02 | 6.51 | **6.03** | **1.16×** | **1.08×** |
| `10_async_promise_pipeline` — async/await | 6.51 | 2.29 | **2.22** | **2.93×** | **1.03×** |
| `11_closures_higher_order` — closures & HOFs | 14.06 | 8.89 | **8.12** | **1.73×** | **1.09×** |
| `12_map_set_index_join` — 50k × 10k join | 38.17 | 43.33 | **24.62** | **1.55×** | **1.76×** |
| `13_string_template_builder` — HTML templates | 95.29 | 107.51 | **81.72** | **1.17×** | **1.32×** |
| `14_tree_ast_eval` — AST eval + GC stress | 27.58 | 19.35 | **20.38** | **1.35×** | 0.95× |
| `15_array_sort_objects` — 30k × 4 object sort | 48.55 | 43.75 | **5.14** | **9.45×** | **8.51×** |
| `16_bigint_crypto_math` — 256-bit `BigInt` | 22.63 | 10.00 | **13.57** | **1.67×** | 0.74× |
| `17_proxy_reactive_state` — `Proxy` + `WeakMap` | 34.42 | 13.36 | **26.82** | **1.28×** | 0.50× |
| `18_date_billing_schedule` — `Date` + ISO-8601 | 35.77 | 14.84 | **9.38** | **3.81×** | **1.58×** |
| `19_generator_stream_etl` — 60k generator ETL | 16.86 | 12.09 | **11.48** | **1.47×** | **1.05×** |
| `20_typescript_real_service.ts` — native TS | 11.81 | 10.62 | **9.05** | **1.30×** | **1.17×** |

### Cold Process Startup (median of 15 runs)

| Workload | VPS Node 26 | VPS Bun 1.4.5 | VPS Kodra | VPS Speedup | Desktop Kodra | Desktop Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `eval "1+1"` (JS) | 35.41 ms | 10.16 ms | **5.32 ms** | **6.66× V8 · 1.91× Bun** | **2.62 ms** | **7.06× V8 · 1.56× Bun** |
| `run small.ts` (Native TS) | 68.18 ms | 9.62 ms | **5.41 ms** | **12.60× V8 · 1.78× Bun** | **2.76 ms** | **13.11× V8 · 5.32× Bun** |

<details>
<summary><strong>View full Desktop v0.12.0 Zero-Cranelift results — Intel Core Ultra 9 290HX Plus · 20/20 CLEAN SWEEP vs Node 26 LTS (1.91× · Core 6/6 at 2.44×), 15/20 vs Bun 1.4.5 (1.45×)</strong></summary>

<br/>

| Benchmark | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra v0.12.0 4-Tier Turbo (ms) | vs V8 | vs Bun |
|---|---:|---:|---:|---:|---:|
| `01_sum_loop` | 11.64 | 11.66 | **4.93** | **2.36×** | **2.37×** |
| `02_fib_recursive` | 80.32 | 47.98 | **19.31** | **4.16×** | **2.48×** |
| `03_sieve_primes` | 4.81 | 4.52 | **0.96** | **5.01×** | **4.71×** |
| `04_resumo_cobranca` | 2.39 | 0.88 | **1.00** | **2.39×** | 0.88× |
| `05_convex_json_pipeline` | 3.63 | 4.65 | **2.58** | **1.41×** | **1.80×** |
| `06_shapes_polymorphic` | 3.05 | 5.18 | **2.38** | **1.28×** | **2.18×** |
| `07_json_large_payload` | 20.89 | 18.48 | **14.04** | **1.49×** | **1.32×** |
| `08_regexp_log_parser` | 6.59 | 5.19 | **2.04** | **3.23×** | **2.54×** |
| `09_typed_array_binary` | 3.37 | 3.37 | **2.98** | **1.13×** | **1.13×** |
| `10_async_promise_pipeline` | 1.56 | 1.02 | **1.08** | **1.44×** | 0.94× |
| `11_closures_higher_order` | 5.72 | 3.83 | **3.53** | **1.62×** | **1.08×** |
| `12_map_set_index_join` | 12.31 | 16.86 | **10.55** | **1.17×** | **1.60×** |
| `13_string_template_builder` | 37.99 | 36.63 | **31.59** | **1.20×** | **1.16×** |
| `14_tree_ast_eval` | 13.28 | 7.53 | **11.51** | **1.15×** | 0.65× |
| `15_array_sort_objects` | 22.01 | 19.57 | **3.85** | **5.72×** | **5.08×** |
| `16_bigint_crypto_math` | 8.60 | 3.40 | **7.25** | **1.19×** | 0.47× |
| `17_proxy_reactive_state` | 8.02 | 3.37 | **5.45** | **1.47×** | 0.62× |
| `18_date_billing_schedule` | 11.48 | 5.47 | **3.00** | **3.83×** | **1.82×** |
| `19_generator_stream_etl` | 8.14 | 4.80 | **4.48** | **1.82×** | **1.07×** |
| `20_typescript_real_service.ts` | 3.81 | 3.99 | **2.86** | **1.33×** | **1.40×** |

</details>

---

## Convex C15 Full-Stack 6-Way Matrix

Tested on a real self-hosted Convex C15 backend (`convex-local-backend`, `amage/c15-kodra`, 28/28 Kodra isolate tests green) running a full-scale multi-module TypeScript app (**12,000 catalog SKUs, 12,000 aliases, 2,500 profiles, 10,000 profile activities, 4,000 demands, 8,000 activities, 1,500 inbox threads, 500 clients**), comparing **V8 14.9** vs **Kodra v0.12.0 4-Tier Turbo (0% Cranelift Default)** across **SQLite, Turso, and Postgres 17**:

> **Exact SHA-256 Parity:** **`30 / 30`** (`10/10` per DB) · **V8 Fallbacks:** **`0`** (`isolates = 0`, `v8Heap = 0 MiB`) · **1-User Everyday Scenarios:** **`31 / 33` wins** (`11/11` SQLite, `11/11` Postgres 17, `S1` catalog page `-16%` to `-18%` faster than v0.11.0)!

| Mode | Cold 10q Tab | 1u Geomean (11) | Warm 10q Tab (`S9`) | 10u req/s | 20u req/s | **50u req/s** | 50u Read p95 | 50u Write p95 | 50u Tab p95 | 50u Peak RSS | V8 Isolates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SQLite + V8 14.9` | 96.2 ms | 12.9 ms | 53.04 ms | 537.0 | 562.5 | 551.3 | 367.5 ms | 295.9 ms | 442.6 ms | 2,104.8 MiB | 275 |
| **`SQLite + Kodra v0.12`** | **95.0 ms** | **7.3 ms** | **21.62 ms** (`2.45×`) | **1,008.5** | **1,060.2** | **988.4** (`1.79×`) | **173.9 ms** | 422.2 ms | **195.9 ms** | **2,053.3 MiB** | **0** |
| `Turso + V8 14.9` | 72.1 ms | 11.9 ms | 44.67 ms | 634.5 | 611.3 | 583.6 | 336.1 ms | 180.1 ms | 391.9 ms | 2,281.4 MiB | 297 |
| **`Turso + Kodra v0.12`** | 78.4 ms | **8.3 ms** | **23.20 ms** (`1.93×`) | **1,132.1** | **1,267.1** (`2.07×`) | **1,122.2** (`1.92×`) | **182.7 ms** | 199.4 ms | **213.2 ms** | 2,422.2 MiB | **0** |
| `Postgres 17 + V8 14.9` | 178.3 ms | 15.0 ms | 51.75 ms | 541.4 | 563.2 | 602.8 | 330.0 ms | 162.3 ms | 387.5 ms | 2,003.3 MiB | 282 |
| **`Postgres 17 + Kodra v0.12` (#1)** | **124.1 ms** | **9.1 ms** | **22.48 ms** (`2.30×`) | **1,069.8** | **1,165.3** (`2.07×`) | **1,170.4** (`1.94×`) | **159.2 ms** | 220.4 ms | **182.2 ms** | 2,129.7 MiB | **0** |

*50u error rate: `0.04%` on `Turso+Kodra` (`5 / 13,716`), `0.08%` on `Postgres+Kodra` (`11 / 14,430`), `0.16%` on `SQLite+Kodra` (`19 / 12,124` under single-writer contention). Back-to-back Turso A/B confirmed `KODRA_TURBO=auto` beats `KODRA_TURBO=off` at both 20u (`1,231.6` vs `1,212.6 req/s`) and 50u (`1,211.4` vs `1,203.9 req/s`). Full details in [`benchmarks/RESULTS_V012.md`](benchmarks/RESULTS_V012.md).*

<details>
<summary><strong>View all 11 everyday 1-user scenarios (p50 ms) — 31 / 33 wins over V8 14.9 (11/11 SQLite, 11/11 Postgres 17)</strong></summary>

<br/>

| Scenario | SQLite+V8 | **SQLite+Kodra** | Turso+V8 | **Turso+Kodra** | PG17+V8 | **PG17+Kodra** | SQLite vs V8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `S1_full_catalog_page` (140 KB page) | 17.33 | **8.89** | 16.58 | **8.87** | 18.63 | **9.85** | **1.95×** |
| `S2_exact_code_lookup` (indexed SKU) | 3.83 | **1.75** | 3.61 | **1.87** | 4.09 | **2.17** | **2.19×** |
| `S3_giant_table_search` (12k SKU scan+sort) | 35.39 | **24.31** | 38.50 | **23.36** | 69.75 | **60.14** | **1.46×** |
| `S4_heavy_400_profiles` (198 KB directory) | 20.04 | **16.32** | 19.95 | **18.77** | 24.51 | **18.74** | **1.23×** |
| `S5_explore_spotlight` (PT-BR normalize) | 8.63 | **3.65** | 7.63 | **4.51** | 9.10 | **4.26** | **2.36×** |
| `S6_ops_dashboard_joins` (multi-table join) | 8.91 | **5.16** | 8.79 | **6.61** | 10.92 | **5.97** | **1.73×** |
| `S7_finance_2k_rollup` (2,000-row rollup) | 43.71 | **19.15** | 40.05 | **20.96** | 50.05 | **20.82** | **2.28×** |
| `S8_inbox_paginated` (paginated threads) | 5.17 | **4.56** | 5.07 | **4.67** | 6.14 | **4.92** | **1.13×** |
| `S9_warm_tab_open_10q` (10 parallel queries) | 53.04 | **21.62** | 44.67 | **23.20** | 51.75 | **22.48** | **2.45×** |
| `S10_checkout_mutation` (transactional order) | 6.59 | **4.09** | 5.70 | 5.91 | 7.35 | **5.88** | **1.61×** |
| `S11_warehouse_scan_mutation` (stock scan) | 5.51 | **3.38** | 4.29 | 4.37 | 5.72 | **4.12** | **1.63×** |

</details>

---

## Real-World npm Libraries & Steady-State Proof

Tested against **6 unmodified upstream npm libraries** (`R1..R6`, `716 KB` offline ESM, zero `node_modules`) and **6 sustained 1.5s–6s steady-state workloads** (`L1..L6`) where V8 TurboFan and JSC FTL reach full tier-up. Full VPS + Desktop report: [`benchmarks/RESULTS_V012.md`](benchmarks/RESULTS_V012.md) & [`benchmarks/RESULTS_REALWORLD.md`](benchmarks/RESULTS_REALWORLD.md).

- **Parity (`./benchmarks/bench_realworld.sh --strict-parity`):** **`12 / 12` OK** on both VPS & Desktop (100% bit-for-bit checksum match with Node `v26.15.0` & Bun `1.4.5` across `zod@4.6.7`, `marked@18.4.2`, `acorn@8.19.2`, `superjson@2.2.7`, `jose@6.3.1`, `yaml@2.9.1`, and `L1..L6`).
- **v0.12.0 Zero-Cranelift records:**
  - **Desktop (All-Time Record):** combined **`0.70×` V8 / `0.74×` Bun** (`R1..R6` `0.54×` V8 / `0.62×` Bun, **`L1..L6` `0.91×` V8 / `0.88×` Bun**): `R1_zod` **`0.60×` V8 / `0.80×` Bun**, `R2_marked` **`0.56×` V8 / `0.74×` Bun**, `R5_jose` **`7.49 ms` (`3.69×` V8 / `3.24×` Bun)**, `L2_join` **`1.03×` V8 / `1.19×` Bun**, `L3_acorn` **`2,537.68 ms` (`0.71×` V8 / `0.71×` Bun — jumped from `0.54×`!)**, `L6_crypto` **`11.01×` V8 / `9.29×` Bun**.
  - **Production VPS (AMD EPYC):** combined **`0.65×` V8 / `0.65×` Bun** (`R1..R6` `0.55×` V8 / `0.56×` Bun, `L1..L6` `0.77×` V8 / `0.74×` Bun): `R2_marked` **`0.61×` V8 / `0.78×` Bun**, `R5_jose` **`14.21 ms` (`2.81×` V8 / `1.82×` Bun)**, `L1_json` **`1.24×` V8**, `L2_join` **`1.12×` Bun**, `L3_acorn` **`6,477.28 ms` (`-2.54 s` vs v0.11.0!)**, `L6_crypto` **`7.88×` V8 / `4.89×` Bun**.

---

## Kodra Apex: First-Principles Zero-Cranelift Optimizer

`crates/kodra-turbo` (Tier-3 CFG-SSA + PEA v6) + `crates/kodra-apex` (Tier-2 Shape-Supercompiler + O(N) Loop Compiler) replace Cranelift as the default optimizing tiers (with opt-in `KODRA_APEX=hybrid` preserved for comparison):

| Proof Workload | Cranelift / v0.11.0 | V8 / Bun | **Kodra v0.12.0 4-Tier** | Speedup |
|---|---:|---:|---:|---:|
| `06_shapes_polymorphic` (VPS / PC) | 20.43 / 5.46 ms *(v0.11)* | 9.18 / 3.05 ms | **`7.58 / 2.38 ms`** | **`2.70×` v0.11 · `1.28×` V8 · `2.18×` Bun** |
| `20_typescript_real_service.ts` (VPS / PC) | 10.59 / 4.04 ms *(v0.11)* | 11.81 / 3.81 ms | **`9.05 / 2.86 ms`** | **`1.41×` v0.11 · `1.33×` V8 · `1.40×` Bun** |
| Zod-style `PEA v6` + `DeoptMatPlan` (1,000 live x64 calls) | heap alloc per call | — | **`0` objs / `0` strings** | **100% allocation-free hot path** |
| `jsonToConvex` (`2,000` docs × 15 fields) | 8.71 ms (CL) | 2.88 ms / 2.30 ms | **`0.145 ms`** | **`60.1×` CL · `19.9×` V8 · `15.9×` Bun** |
| Real Convex `convexToJsonInternal` (`400` profiles) | 2.805 ms (CL) | — | **`0.073–0.080 ms` (`0` GCs)** | **`35×–38.7×` Cranelift** |
| Native x86-64 RegExp JIT (`08_regexp`, VPS / PC) | 19.95 / 6.84 ms *(v0.10)* | 18.03 / 6.59 ms | **`5.50 / 2.04 ms`** | **`3.28×` V8 VPS · `3.23×` V8 PC** |
| Strip-mined Sieve Kernel (`03_sieve`, VPS / PC) | 11.52 / 3.24 ms *(v0.10)* | 9.63 / 4.81 ms | **`0.81 / 0.96 ms`** | **`11.89×` V8 VPS · `5.01×` V8 PC** |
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
- **Tier-3 Stress Parity (`KODRA_TURBO=all`):** **38,132 / 38,909 (`98.00%`)** — **ZERO regressions** even when forcing every eligible function through `kodra-turbo` CFG-SSA + PEA v6!
- Workspace test suite (`cargo nextest run --release --workspace`): **782 / 782 PASS** across all **15 crates** (**0 compiler warnings**, including **85 / 85 `kodra-turbo`** tests & **160** deterministic fuzz programs).

<details>
<summary><strong>View per-suite breakdown (all 39 TC39 Test262 suites on v0.12.0 4-Tier Turbo Zero-Cranelift)</strong></summary>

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
         │                 + Immix Bump Nursery + HBT-64 Card Table + Single-Pass Zero-Read Sweep
         │                 + L2-TDM Flat SSE2 Shapes + Pooled Closures + StringBumpArena (0xFD)
         │                 + CoW Empty Array + Flat TypedArray/DataView + Delta Checkpoint + Intl
         │                      │
         │                      ├──▶ kodra-x64      (Shared zero-dep x86-64 / SSE2 / SSE4.1 emitter)
         │                      ├──▶ kodra-baseline (Tier-1 Deegen x64 + Bump Nursery + Mid-Loop OSR
         │                      │                    + Derived Ctor + Async & Sync Gen JIT, 7–22 µs)
         │                      ├──▶ kodra-apex     (DEFAULT Tier-2 · ZERO CRANELIFT:
         │                      │                    Shape-Supercompiler v3 + Modular O(N) SSE2 Loop JIT
         │                      │                    + Dynamic-UV MicroInline + BB-ShapeCSE + VirtualMatch)
         │                      ├──▶ kodra-turbo    (DEFAULT Tier-3 · ZERO CRANELIFT:
         │                      │                    Whole-Function CFG-SSA + PEA v6 DeoptMatPlan & Min-Cut
         │                      │                    + ShapeSwitch + Effect Lattice + Fold v3 + Linear-Scan x64)
         │                      └──▶ kodra-jit      (Optional opt-in Cranelift Tier-2: KODRA_APEX=hybrid)
         │
         └──▶ kodra-wasm-aot ──▶ Standalone .wasm / Wasmtime 51 WasmSandboxedRuntime
```

**Core engine highlights (15 crates, ~367k LOC, 0 circular deps):**
- **Compact data layout & `HBT-64` / `L2-TDM` VM:** 8-byte NaN-boxed `Value`, cache-line-aligned 64-byte `JsObject` in a fixed `mmap(MAP_NORESERVE)` `ObjectsArena` with 4-insn Immix bump-pointer nursery, **`HBT-64`** 2-level dirty-card bitmaps + `u64` SWAR skip + single-pass zero-read sweep + pooled closure upvalues, 16-byte `ArrayHeader` (`EMPTY_ARRAY_HEADER_ID = 0`), 16-byte `TypedArrayHeader` & `DataViewHeader`, 96-byte hidden classes (`Shape` with **`L2-TDM`** lock-free flat `AtomicPtr<u64>` open table + SSE2 `_mm_cmpeq_epi32` linear lookup), and 24-byte `JsStr` (inline 24B ASCII + `0xFD` 2 MiB `StringBumpArena` + `0xFE` zero-copy slices `>= 25 B` + `O(N)` Prefix-Sharing Append Buffers).
- **Tier-1 Deegen x86-64 Baseline JIT (`kodra-baseline`):** zero-dependency single-pass x86-64 emitter via `kodra-x64` (`~7–22 µs/chunk`) with **Mid-Loop OSR promotion (`jit_promote_chunk_osr`)**, 4-insn bump-pointer nursery, native `try`/`catch`/`finally`, native derived class constructors + zero-alloc `super(...arguments)` fusion, native Async & Sync Generator JIT (`STACK_GEN_MAX_REGS = 64`), 4-way 56B `PropIcCell`, and 2-way 4,096-entry `PropStubCache`.
- **Default Tier-2 Zero-Cranelift Optimizer (`kodra-apex`):**
  - **Shape-Supercompiler v3 (`specializer.rs`, `codegen.rs`):** up to 4 formal params, `Op::In` folding, virtual `ObjectSpread`, `RegExp.test` specialization, `VirtualEntries.sort(cmp)`, `instanceof` folding, `SafeJsonPrim`, `this`-pinned methods, and instant deterministic blacklisting.
  - **Modular O(N) Direct x86-64 Loop Compiler (`loop_compiler/`):** `6–80 µs/function`, shared cold thunks, O(1) OSR entry points, hardware SSE2/SSE4.1 `f64` & `Math.*`, inline `TypedArray`/`DataView` + strip-mined `FastTaBitLoop`/`FastTaF64Loop`/`SieveKernel`, `SelfIntKernel` + `SelfTailAdd`, **Dynamic-`uv_ptr` multi-instance factory closure `MicroInline`**, non-escaping **`VirtualMatch`**, `MonoGetFast::Missing`, extended `BB-ShapeCSE`, 4-insn bump nursery, and `KodraFastCall`.
- **Default Tier-3 Whole-Function CFG-SSA Optimizer (`kodra-turbo`, 27k LOC):**
  - Explicit `BlockParam` SSA IR, dominator-tree GVN, global guard/shape elimination, polymorphic `ShapeSwitch`, closure-chain upvalue inlining (`LoadCalleeUpvalue`), read-only `GuardShape`, inline 24B `JsStr` `===`/`!==`, `GuardI32` exact-`f64` fallback, Region-Based Effect Lattice (`effects.rs`), Constant Folder v3 (`fold.rs`), **`PEA v6`** (object + dense-array partial escape analysis, **Escape Min-Cut Multi-Sink**, **`DeoptMatPlan`** cold-stub materialization, Zod Diamond Jump-Threading, cold-loop preheader sinking, init-field & push-to-literal folding), and Linear-Scan x86-64 codegen (`regalloc.rs`, `codegen.rs`).

---

## Reproducing Benchmarks & Tests

```bash
# Run all 782 workspace tests across all 15 crates (0 warnings)
cargo nextest run --release --workspace

# Run the 20-benchmark suite against Node (V8) & Bun (JSC) on 4-Tier Zero-Cranelift
./benchmarks/bench_report.sh

# Run the 6 unmodified npm libraries + 6 sustained steady-state benchmarks
./benchmarks/bench_realworld.sh --strict-parity

# Profile any JS/TS workload with the built-in profiler
./target/release/kodra profile benchmarks/20_typescript_real_service.ts

# Run official TC39 Test262 suites (auto or full-stress KODRA_TURBO=all)
cargo build --release --bin kodra-test262
./target/release/kodra-test262
KODRA_TURBO=all ./target/release/kodra-test262
```

---

## Roadmap (v0.13 → v1.0)

- **Push Unmodified npm Libraries Past `1.0×` V8 & Beat Bun `18–20/20`:** energy-based steady-state Tier-3 promotion (`J(f,t)`) for `this.*` parser/validator methods (`acorn`, `marked`, `zod`, `yaml`), `IterInit`/`IterNext` (`for..of`) & `try`/`catch` lowering in `kodra-turbo`, `FrontierCut` compile-time compression (`60–260 µs → 8–24 µs`), and direct `KodraCall` interprocedural dispatch.
- **Live Synapse Shadow Rollout (`AMAGE_ENCORE_SHADOW=kodra-all`):** deploy `amage-kodra` v0.12.0 alongside V8 on live production AMAGE Convex workloads.
- **Close remaining spec edges:** `Temporal` (TC39 Stage 3/4) and UTF-16 lone-surrogate WTF-8 preservation.

---

## License

Apache-2.0 — see [LICENSE](LICENSE).

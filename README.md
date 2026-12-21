<p align="center">
  <img src="assets/logo.svg" alt="amage-kodra logo" width="116" height="116" />
</p>

<h1 align="center">amage-kodra</h1>

<p align="center">
  <strong>A from-scratch, zero-Cranelift JavaScript &amp; TypeScript engine written in Rust.</strong><br/>
  Kodra Apex Shape-Supercompiler v3 + O(N) Direct x86-64 SSE2/MicroInline/BB-CSE JIT &middot; O(N) Strings &middot; Generational GC &middot; RE# SIMD RegExp &middot; Audited RustCrypto &middot; Pure-Rust Intl &middot; WebAssembly AOT.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-v0.10.0-1F2937?style=flat-square" alt="v0.10.0" />
  <img src="https://img.shields.io/badge/Convex%20C15-33%2F33%20Sweep%20%C2%B7%201%2C399%20req%2Fs%20(2.21%C3%97%20V8)-FF2E4D?style=flat-square" alt="Convex C15 33/33 Sweep · 1,399 req/s (2.21x V8)" />
  <img src="https://img.shields.io/badge/CLI%200%25%20Cranelift-1.45%C3%97%20VPS%20%C2%B7%201.43%C3%97%20PC%20vs%20Node%2026-FF7A18?style=flat-square" alt="1.45x VPS · 1.43x PC vs Node 26 Zero-Cranelift" />
  <img src="https://img.shields.io/badge/Test262-98.00%25%20(38%2C131%2F38%2C909)-2EA043?style=flat-square" alt="Test262 98.00%" />
  <img src="https://img.shields.io/badge/Real--World%20npm%20Libs-12%2F12%20Parity%20OK-0EA5E9?style=flat-square" alt="12/12 Real-World Parity OK" />
  <img src="https://img.shields.io/badge/license-Apache--2.0-3B82F6?style=flat-square" alt="Apache-2.0" />
</p>

<p align="center">
  <a href="#convex-c15-full-stack-6-way-matrix">Convex C15 Proof</a> &middot;
  <a href="#kodra-apex-first-principles-zero-cranelift-optimizer">Kodra Apex</a> &middot;
  <a href="#standalone-benchmarks">CLI Benchmarks</a> &middot;
  <a href="#real-world-npm-libraries--steady-state-proof">Real-World Proof</a> &middot;
  <a href="#production-sandbox--web-platform">Sandbox &amp; Web APIs</a> &middot;
  <a href="#standards-conformance-tc39-test262">Test262</a> &middot;
  <a href="#architecture">Architecture</a> &middot;
  <a href="benchmarks/RESULTS_V010.md">Full v0.10 Report</a>
</p>

<br/>

<p align="center">
  <img src="assets/benchmarks.svg" alt="amage-kodra v0.10.0 Kodra Apex Zero-Cranelift benchmark snapshot vs V8 14.9, Node 26 LTS and Bun 1.4.5" width="900" />
</p>

---

## Why amage-kodra?

Built from first principles by **AMAGE Systems Infrastructure (`amage-si`)** in Tapejara, RS (Brazil) for multi-tenant serverless isolates, embedded Convex backends, AI coding-agent workflows, and WebAssembly runtimes:

- **100% from scratch in Rust — Zero V8, Zero SpiderMonkey, Zero JSC, Zero QuickJS, and Zero Cranelift by default.** A clean **13-crate workspace** (~312k LOC, 0 circular dependencies, 0 compiler warnings, **627 / 627 tests green in 0.95 s**).
- **Kodra Apex (`crates/kodra-apex`) — First-Principles Zero-Cranelift Optimizing Compiler:** Instead of copying a 25-year-old sea-of-nodes compiler or paying multi-millisecond LLVM/Cranelift IR compilation overhead, `kodra-apex` combines:
  1. **Shape-Supercompiler v3:** specializes hot data-transformation kernels directly against live hidden-class `ShapeId` trees — unrolling `Object.entries`/`Object.keys`/`for..in`/`ObjectSpread`, compile-time `Op::In` & `instanceof` folding, `RegExp.test` guards, compile-time entry sorting, and flat direct x86-64 codegen (**`17.9×` faster than V8 / `60.1×` faster than Cranelift** on `jsonToConvex`; **`38.7×` faster than Cranelift with `0` GCs** on real unmodified Convex `convexToJsonInternal`).
  2. **O(N) Direct x86-64 Loop Compiler + SSE2/SSE4.1 + Depth-2 Polymorphic `MicroInline` + `BB-ShapeCSE` + `SelfIntKernel`:** compiles general JS/TS functions in **`6–80 µs`** with pinned virtual registers (`Rbp`/`R14`/`R15`), O(1) OSR auto-promotion, hardware SSE2/SSE4.1 `f64` & `Math.*`, flat 16B `TypedArrayHeader` + strip-mined `FastTaBitLoop`/`FastTaF64Loop` (`5.44×` faster convolution than V8), raw register-to-register `SelfIntKernel` (**`3.94×` V8 on `fib(36)`**), 1..3-way depth-2 polymorphic inlining with `known_this_shape` folding, Basic-Block/Poly/Value Shape CSE, 9-instruction CoW `NewArray(0)`, and zero-alloc derived class `super(...arguments)`.
- **Full-Stack Convex C15 Dominance Over V8 14.9:** Embedded inside a real full-scale Convex server (`12k` SKUs, `2.5k` profiles, `4k` demands) with **0% Cranelift** and **0 V8 fallbacks (`isolates = 0`)**: **`33 / 33` clean sweep** across all 11 everyday 1-user scenarios on all 3 databases (`SQLite`, `Turso`, `Postgres 17`), **`30 / 30` exact SHA-256 parity**, **`51.7 ms` cold 10-query tab boot** (**`1.81×` `Turso+V8`**), **`1,435 req/s` at 20u / `1,399 req/s` at 50u on Turso** (**`2.21×` `Turso+V8` / `2.86×` `SQLite+V8`**), and **`1,174 req/s` on Postgres 17** (**`1.95×` V8 with `-72.7 MiB` less peak RAM**).
- **Zero-Cranelift CLI Speed:** **`1.45×` overall geomean vs Node 26 LTS on AMD EPYC VPS** (`15_sort` **`10.41×`**, `01_sum` **`3.60×`**, `02_fib` **`3.56×`**, `05_convex` **`2.09×`**, cold TS startup **`5.35 ms = 11.73×` V8**) and **`1.43×` vs Node 26 LTS (`15/20`, Core `5/6` at `1.66×`) / `1.14×` vs Bun 1.4.5** on Desktop (`2.56 ms` cold TS startup = **`13.79×` V8**).
- **98.00% Official TC39 Test262 Conformance on Zero-Cranelift Apex (All-Time Record):** **38,131 / 38,909** across 31 ES2025/2026 suites in **`4.01 s`** (**7 suites at `100.00%`**, 13 ES2025/2026 pillar suites at **`99.10%`**, `TypedArray` **`99.72%`**, `Object` **`99.50%`**, `RegExp` **`99.26%`**, `GeneratorPrototype` **`61/61 = 100.00%`**, **`0` skipped, `0` timeouts, `0` panics, `0` crashes**), plus **860 / 1,033** on pure-Rust ECMA-402 `intl402`.
- **O(N) Strings, Generational Minor GC, Serverless Sandbox, RE# SIMD RegExp, Audited Crypto & Wasm AOT:** Prefix-Sharing Append Buffer inside the 24B `JsStr` (**`1,254×`** `out += chunk`), Generational `dirty_cards` Minor GC on fixed `mmap` `ObjectsArena`, 3-bit `Shape` attrs + `ShapeEnumKeys` cache (0 `STORE_PMETA` for Zod `_zod`), Delta `RequestCheckpoint` (`80.5 µs`), `StandbyVmRing` (`2.1 µs`), `Error.prepareStackTrace`/`CallSite`, linear-time RE# FrozenDFA + SIMD `pshufb` RegExp, constant-time RustCrypto `crypto.subtle` (**`8.02×` V8**), and direct JS/TS-to-`.wasm` AOT (`103 B` standalone / `~3 µs/query` Wasmtime 51 handlers).

---

## Convex C15 Full-Stack 6-Way Matrix

Tested on a real self-hosted Convex C15 backend (`convex-local-backend`, `amage/c15-kodra`) running a full-scale multi-module TypeScript app (**12,000 catalog SKUs, 12,000 aliases, 2,500 profiles, 10,000 profile activities, 4,000 demands, 8,000 activities, 1,500 inbox threads, 500 clients**), comparing **V8 14.9** vs **Kodra v0.10.0 Apex Pure (0% Cranelift Default)** across **SQLite, Turso, and Postgres 17**:

> **Exact SHA-256 Parity:** **`30 / 30`** (`10/10` per DB) · **V8 Fallbacks:** **`0`** (`isolates = 0`) · **1-User Everyday Scenarios:** **`33 / 33` Clean Sweep** over V8 14.9!

| Mode | Cold 10q Tab | 1u Geomean (11) | Warm 10q Tab (`S9`) | 10u req/s | 20u req/s | **50u req/s** | 50u Read p95 | 50u Write p95 | 50u Tab p95 | 50u Peak RSS | V8 Isolates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SQLite + V8 14.9` | 82.7 ms | 11.8 ms | 46.49 ms | 587.1 | 606.6 | 490.0 | 405.7 ms | 375.5 ms | 484.4 ms | 2,073.3 MiB | ~90 |
| **`SQLite + Kodra Apex`** | **78.9 ms** | **8.4 ms** | **25.02 ms** | **1,022.5** | **1,043.0** | **956.0** (`1.95×`) | **168.9 ms** | **372.0 ms** | **192.5 ms** | **2,045.2 MiB** | **0** |
| `Turso + V8 14.9` | 93.6 ms | 13.6 ms | 51.78 ms | 606.4 | 628.3 | 633.4 | 325.1 ms | 173.1 ms | 386.8 ms | 2,367.1 MiB | ~105 |
| **`Turso + Kodra Apex` (#1)** | **51.7 ms** | **7.6 ms** | **23.32 ms** | **1,233.0** | **1,435.0** | **1,399.2** (`2.21×`) | **138.3 ms** | **142.5 ms** | **156.7 ms** | 2,447.8 MiB | **0** |
| `Postgres 17 + V8 14.9` | 134.4 ms | 12.7 ms | 46.13 ms | 607.1 | 621.6 | 602.1 | 335.2 ms | 171.2 ms | 394.8 ms | 2,190.4 MiB | ~98 |
| **`Postgres 17 + Kodra Apex` (#2)** | **127.5 ms** | **8.1 ms** | **22.07 ms** | **1,137.1** | **1,248.6** | **1,174.3** (`1.95×`) | **167.6 ms** | 193.9 ms | **189.6 ms** | **2,117.7 MiB** | **0** |

*50u OCC retry error rate: `0.02%` on `Turso+Kodra` (`4` reqs), `0.03%` on `Postgres+Kodra` (`4`), `0.21%` on `SQLite+Kodra` (`25` under SQLite single-writer lock contention at `1.95×` traffic). Full details in [`benchmarks/RESULTS_V010.md`](benchmarks/RESULTS_V010.md).*

<details>
<summary><strong>View all 11 everyday 1-user scenarios (p50 ms) — 33 / 33 Clean Sweep over V8 14.9</strong></summary>

<br/>

| Scenario | SQLite+V8 | **SQLite+Kodra** | Turso+V8 | **Turso+Kodra** | PG17+V8 | **PG17+Kodra** | Turso vs V8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `S1_full_catalog_page` (140 KB page) | 16.62 | **11.94** | 17.81 | **10.70** | 17.30 | **11.63** | **1.66×** |
| `S2_exact_code_lookup` (indexed SKU) | 3.83 | **2.33** | 4.24 | **1.73** | 3.91 | **1.98** | **2.45×** |
| `S3_giant_table_search` (12k SKU scan+sort) | 32.38 | **30.62** | 43.92 | **22.54** | 58.46 | **52.41** | **1.95×** |
| `S4_heavy_400_profiles` (198 KB directory) | 19.46 | **15.44** | 23.45 | **14.24** | 20.41 | **14.99** | **1.65×** |
| `S5_explore_spotlight` (PT-BR normalize) | 7.30 | **4.22** | 9.10 | **3.48** | 7.51 | **3.55** | **2.61×** |
| `S6_ops_dashboard_joins` (multi-table join) | 8.22 | **5.46** | 8.33 | **4.75** | 8.36 | **4.71** | **1.75×** |
| `S7_finance_2k_rollup` (2,000-row rollup) | 42.38 | **21.98** | 45.26 | **19.89** | 43.15 | **19.22** | **2.28×** |
| `S8_inbox_paginated` (paginated threads) | 4.94 | **4.33** | 5.71 | **3.98** | 5.33 | **3.69** | **1.43×** |
| `S9_warm_tab_open_10q` (10 parallel queries) | 46.49 | **25.02** | 51.78 | **23.32** | 46.13 | **22.07** | **2.22×** |
| `S10_checkout_mutation` (transactional order) | 5.82 | **5.11** | 7.06 | **6.07** | 5.48 | **4.87** | **1.16×** |
| `S11_warehouse_scan_mutation` (stock scan) | 4.66 | **4.24** | 5.23 | **4.35** | 4.57 | **4.09** | **1.20×** |

</details>

---

## Kodra Apex: First-Principles Zero-Cranelift Optimizer

`crates/kodra-apex` replaces Cranelift as the default Tier-2 backend (with opt-in `KODRA_APEX=hybrid` or `KODRA_APEX=cranelift` preserved for comparison):

| Proof Workload | Cranelift / Before | V8 / Bun | **Kodra v0.10.0 Apex** | Speedup |
|---|---:|---:|---:|---:|
| `jsonToConvex` (`2,000` docs × 15 fields) | 8.71 ms (CL) | 2.88 ms / 2.30 ms | **`0.145 ms`** | **`60.1×` CL · `19.9×` V8 · `15.9×` Bun** |
| Real Convex `convexToJsonInternal` (`400` profiles) | 2.805 ms (CL) | — | **`0.073–0.080 ms` (`0` GCs)** | **`35×–38.7×` Cranelift** |
| Zod-style `parseObj` (`5,000` × 10 fields) | 5.66 ms (CL) | 2.25 ms / 1.92 ms | **`0.146 ms`** | **`38.8×` CL · `15.4×` V8 · `13.2×` Bun** |
| `O(N)` Prefix-Sharing String Append (`10k` chunks) | 381.3 ms *(old)* | — | **`0.30 ms`** | **`1,254×`** (`1,438×` HTML templates) |
| Zero-alloc derived `super(...arguments)` (`100k` ctors) | 35.9 ms *(interp)* | — | **`3.68 ms`** (`0` `Arguments`) | **`9.76×`** |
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

## Standalone Benchmarks

Evaluated across **20 workloads** (`01..06` Core + `07..20` Real-World JS/TS) comparing **`kodra 0.10.0` Default Zero-Cranelift (`ApexBackend`)**, **Node.js `v26.15.0` Active LTS (V8 `14.6.202.34`)**, and **Bun `1.4.5` (JSC)** with **100% checksum parity (`20/20` OK)**. Full raw tables: [`benchmarks/RESULTS_V010.md`](benchmarks/RESULTS_V010.md).

### Production VPS — AMD EPYC 32 vCPU (Ubuntu 24.04 / Linux 7.0.14) — **0% Cranelift**

> **vs Node v26.15.0 Active LTS (V8 14.6):** **`12 / 20` wins**, **`1.45×` overall geomean** (Core **`4/6`** at **`1.52×`** · Real-World `8/14` at **`1.42×`**)
> **vs Bun 1.4.5 (JSC):** **`8 / 20` wins**, **`1.04×` overall geomean** (Core `3/6` at **`1.14×`** · Real-World `5/14` at **`1.00×`**)

| Benchmark | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra v0.10.0 Apex Pure (ms) | vs V8 | vs Bun |
|---|---:|---:|---:|---:|---:|
| `01_sum_loop` — 50M i32 loop | 29.12 | 24.18 | **8.09** | **3.60×** | **2.99×** |
| `02_fib_recursive` — `fib(36)` | 220.90 | 140.87 | **61.98** | **3.56×** | **2.27×** |
| `03_sieve_primes` — sieve up to 200k | 9.46 | 5.67 | 11.52 | 0.82× | 0.49× |
| `04_resumo_cobranca` — 20k × 25 billing | 6.02 | 2.22 | **4.82** | **1.25×** | 0.46× |
| `05_convex_json_pipeline` — JSON map/filter | 10.16 | 9.26 | **4.86** | **2.09×** | **1.91×** |
| `06_shapes_polymorphic` — polymorphic IC | 8.54 | 13.95 | 19.04 | 0.45× | 0.73× |
| `07_json_large_payload` — 1.4 MB JSON | 62.20 | 56.49 | **38.96** | **1.60×** | **1.45×** |
| `08_regexp_log_parser` — 18k log lines | 19.14 | 15.19 | 19.95 | 0.96× | 0.76× |
| `09_typed_array_binary` — CRC32 + `Float64Array` | 6.38 | 7.05 | 7.74 | 0.82× | 0.91× |
| `10_async_promise_pipeline` — async/await | 6.25 | 2.26 | **2.75** | **2.27×** | 0.82× |
| `11_closures_higher_order` — closures & HOFs | 14.32 | 9.75 | 14.64 | 0.98× | 0.67× |
| `12_map_set_index_join` — 50k × 10k join | 33.41 | 42.29 | **25.75** | **1.30×** | **1.64×** |
| `13_string_template_builder` — HTML templates | 92.39 | 102.72 | **92.58** | **1.00×** | **1.11×** |
| `14_tree_ast_eval` — AST eval + GC stress | 19.47 | 17.97 | 44.76 | 0.43× | 0.40× |
| `15_array_sort_objects` — 30k × 4 object sort | 53.83 | 45.48 | **5.17** | **10.41×** | **8.80×** |
| `16_bigint_crypto_math` — 256-bit `BigInt` | 24.94 | 9.45 | **15.33** | **1.63×** | 0.62× |
| `17_proxy_reactive_state` — `Proxy` + `WeakMap` | 33.73 | 12.92 | **24.19** | **1.39×** | 0.53× |
| `18_date_billing_schedule` — `Date` + ISO-8601 | 35.97 | 13.77 | **12.18** | **2.95×** | **1.13×** |
| `19_generator_stream_etl` — 60k generator ETL | 15.65 | 11.52 | **12.54** | **1.25×** | 0.92× |
| `20_typescript_real_service.ts` — native TS | 12.12 | 9.95 | 12.27 | 0.99× | 0.81× |

### Cold Process Startup (median of 15 runs)

| Workload | VPS Node 26 | VPS Bun 1.4.5 | VPS Kodra | VPS Speedup | Desktop Kodra | Desktop Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `eval "1+1"` (JS) | 31.76 ms | 7.70 ms | **5.10 ms** | **6.23× V8 · 1.51× Bun** | **2.48 ms** | **7.65× V8 · 1.60× Bun** |
| `run small.ts` (Native TS) | 62.77 ms | 7.80 ms | **5.35 ms** | **11.73× V8 · 1.46× Bun** | **2.56 ms** | **13.79× V8 · 5.38× Bun** |

<details>
<summary><strong>View full Desktop v0.10.0 Zero-Cranelift results — Intel Core Ultra 9 290HX Plus · 15/20 vs Node 26 LTS (1.43× · Core 5/6 at 1.66×), 11/20 vs Bun 1.4.5 (1.14×)</strong></summary>

<br/>

| Benchmark | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra v0.10.0 Apex Pure (ms) | vs V8 | vs Bun |
|---|---:|---:|---:|---:|---:|
| `01_sum_loop` | 11.24 | 11.35 | **4.71** | **2.39×** | **2.41×** |
| `02_fib_recursive` | 74.69 | 46.00 | **18.95** | **3.94×** | **2.43×** |
| `03_sieve_primes` | 4.33 | 4.28 | **3.24** | **1.34×** | **1.32×** |
| `04_resumo_cobranca` | 2.33 | 0.80 | **1.33** | **1.75×** | 0.60× |
| `05_convex_json_pipeline` | 3.66 | 4.62 | **2.51** | **1.46×** | **1.84×** |
| `06_shapes_polymorphic` | 3.09 | 5.41 | **4.76** | 0.65× | **1.14×** |
| `07_json_large_payload` | 20.44 | 18.78 | **14.91** | **1.37×** | **1.26×** |
| `08_regexp_log_parser` | 6.34 | 5.17 | 6.84 | 0.93× | 0.76× |
| `09_typed_array_binary` | 3.16 | 3.34 | **3.16** | **1.00×** | **1.06×** |
| `10_async_promise_pipeline` | 1.77 | 1.03 | **1.09** | **1.62×** | 0.94× |
| `11_closures_higher_order` | 5.97 | 3.71 | **4.68** | **1.28×** | 0.79× |
| `12_map_set_index_join` | 12.24 | 17.24 | **8.48** | **1.44×** | **2.03×** |
| `13_string_template_builder` | 36.71 | 35.74 | **34.99** | **1.05×** | **1.02×** |
| `14_tree_ast_eval` | 11.98 | 7.20 | 14.50 | 0.83× | 0.50× |
| `15_array_sort_objects` | 21.60 | 19.67 | **3.80** | **5.68×** | **5.18×** |
| `16_bigint_crypto_math` | 8.43 | 3.29 | **6.92** | **1.22×** | 0.48× |
| `17_proxy_reactive_state` | 7.82 | 3.38 | **5.13** | **1.52×** | 0.66× |
| `18_date_billing_schedule` | 10.18 | 5.35 | **4.06** | **2.51×** | **1.32×** |
| `19_generator_stream_etl` | 4.29 | 4.48 | 5.11 | 0.84× | 0.88× |
| `20_typescript_real_service.ts` | 3.25 | 3.53 | 3.84 | 0.85× | 0.92× |

</details>

---

## Real-World npm Libraries & Steady-State Proof

Tested against **6 unmodified upstream npm libraries** (`R1..R6`, `716 KB` offline ESM, zero `node_modules`) and **6 sustained 1.5s–6s steady-state workloads** (`L1..L6`) where V8 TurboFan and JSC FTL reach full tier-up. Full VPS + Desktop report: [`benchmarks/RESULTS_V010.md`](benchmarks/RESULTS_V010.md) & [`benchmarks/RESULTS_REALWORLD.md`](benchmarks/RESULTS_REALWORLD.md).

- **Parity (`./benchmarks/bench_realworld.sh --strict-parity`):** **`12 / 12` OK** on both VPS & Desktop (100% bit-for-bit checksum match with Node `v26.15.0` & Bun `1.4.5` across `zod@4.6.7`, `marked@18.4.2`, `acorn@8.19.2`, `superjson@2.2.7`, `jose@6.3.1`, `yaml@2.9.1`, and `L1..L6`).
- **Onda D `v0.10.0` Zero-Cranelift leap (all-time records, beating legacy Cranelift `v0.8.0` on every single npm bundle!):**
  - **Production VPS (AMD EPYC, vs v0.8.0 Cranelift):** `R1_zod` `178.5 →` **`106.54 ms`** (**`1.68×`** faster, `0.27×` V8 / `0.34×` Bun), `R2_marked` `197.2 →` **`131.18 ms`** (**`1.50×`**, **`0.43×` V8 / `0.59×` Bun**), `R4_superjson` `194.2 →` **`120.33 ms`** (**`1.61×`**, `0.31×` V8), `R6_yaml` `756.7 →` **`487.37 ms`** (**`1.55×`**, **`0.33×` V8 / `0.50×` Bun**), `R3_acorn` `720.6 →` **`570.49 ms`** (`1.26×`), `R5_jose` **`14.26 ms`** (**`2.60×` V8 / `1.66×` Bun**), `L4_marked` **`-10.0 s`** (`21,023 ms`), `L5_zod` **`-9.1 s`** (`54,515 ms`), `L6_crypto` **`6.78×` V8 / `4.13×` Bun** — **VPS combined `0.52×` V8 / `0.52×` Bun**.
  - **Desktop (vs v0.8.0 Cranelift):** `R1_zod` `49.5 →` **`30.19 ms`** (`1.64×`), `R2_marked` `65.5 →` **`44.46 ms`** (`1.47×`, `0.37×` V8 / **`0.49×` Bun**), `R4_superjson` `59.3 →` **`36.06 ms`** (`1.64×`), `R6_yaml` `228.2 →` **`163.40 ms`** (`1.40×`, **`0.50×` Bun**), `R3_acorn` `220.2 →` **`176.47 ms`** (`1.25×`), `R5_jose` **`5.71 ms`** (**`3.06×` V8 / `2.25×` Bun**), `L1_json` **`1.06×` V8**, `L2_join` **`1.20×` Bun**, `L4_marked` **`6,940 ms`**, `L5_zod` **`12,182 ms`**, `L6_crypto` **`8.02×` V8 / `7.39×` Bun** — **Desktop combined `0.56×` V8 / `0.56×` Bun** (`L1..L6` steady-state **`0.75×` V8 / `0.72×` Bun**).

---

## Production Sandbox & Web Platform

Engineered to safely execute untrusted third-party JS/TS at server density with **zero ambient OS/network access** and **zero overhead when unrestricted**:

| Pillar | What's Built & Verified |
|---|---|
| **CPU & Fuel Control** | Uncatchable cross-thread `InterruptHandle`, CPU `timeout_ms` with `pause_cpu_timer()`/`resume_cpu_timer()`, deterministic `max_fuel`, enforced across interpreter, generators, microtasks, Tier-1 Baseline & Tier-2 Apex (`KODRA_E8001`, `KODRA_E8002`, `KODRA_E8004`). |
| **Memory & Anti-DoS Fortress** | Hard `max_heap_bytes` cap (`KODRA_E8003`) accounting for objects, strings, arrays, `ArrayBuffer`/`TypedArray`/`SharedArrayBuffer`, `Map`/`Set`, `BigInt`, and `JSON` DAG bombs — triggers rescue GC before OOM. Generational `dirty_cards` Minor GC + ephemeron internal metadata sweep, RE# linear-time RegExp + anti-ReDoS step cap (`KODRA_E8005`), BigInt bit cap (`KODRA_E8006`), and **1,200-program chaos fuzzer** (0 panics). |
| **Serverless Embedder Primitives** | `Send + Sync` **`BaseRuntimeImage`**, Delta **`RequestCheckpoint`** (`80.5 µs` reset keeping 100% of compiled JIT & ICs hot), `Error.prepareStackTrace` + 14-method `CallSite`, and True Zero-JSON `ShapeId`/`Value` direct materialization APIs. |
| **Audited Constant-Time Web Crypto** | `crypto.getRandomValues`, `crypto.randomUUID`, and **`crypto.subtle`** backed by audited hardware-accelerated RustCrypto crates (`aes-gcm`, `aes`, `cbc`, `ctr`, `sha1`, `sha2`, `hmac`, `pbkdf2`, `hkdf`, `ghash`, `ed25519-dalek`, `subtle`, `zeroize` `ZeroizeOnDrop`), verified bit-for-bit against NIST/RFC vectors and Node v26 (**`8.02×` faster than Node OpenSSL**). |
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
| Core ES2025/2026 Language & Built-ins | 18 | **33,625 / 34,362** | **97.86%** | 3.19 s |
| ES2025/2026 Pillars (`TypedArray`, `BigInt`, `Proxy`, `Weak*`, ESM) | 13 | **4,506 / 4,547** | **99.10%** | 0.82 s |
| **Total Official TC39 Test262 (31 ES Suites)** | **31** | **38,131 / 38,909** | **98.00%** | **4.01 s** |
| Pure-Rust ECMA-402 `intl402` (8 Suites) | 8 | **860 / 1,033** | **83.25%** (`89.4%` ex-Temporal) | 0.11 s |

- Async (`$DONE`) conformance: **5,181 / 5,234 (`98.99%`)**.
- **7 suites at `100.00%`**: `Boolean`, `Math`, `ArrayBuffer`, `SharedArrayBuffer`, `DataView`, `Uint8Array`, `Reflect` (plus `GeneratorPrototype` **`61/61 = 100.00%`**).
- Workspace test suite (`cargo nextest run --release --workspace`): **627 / 627 PASS in 0.95 s** (**0 compiler warnings**).

<details>
<summary><strong>View per-suite breakdown (all 39 TC39 Test262 suites on v0.10.0 Apex Pure Zero-Cranelift)</strong></summary>

<br/>

#### 18 Core Suites (`33,625 / 34,362` = `97.86%`)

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
| `built-ins/Array` | 3,089 | 2,955 | 134 | **95.66%** |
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
         ├──▶ kodra-vm ──▶ Sandbox + Web Platform + RE# SIMD RegExp + O(N) Strings
         │                 + Generational Sticky GC + CoW Empty Array + 3-Bit Shape Attrs
         │                 + Flat TypedArrayHeader + Delta Checkpoint + Intl + Interpreter
         │                      │
         │                      ├──▶ kodra-baseline (Tier-1 Deegen x64 + Derived Ctor
         │                      │                    + Async & Sync Gen JIT, 7–22 µs)
         │                      ├──▶ kodra-apex     (DEFAULT Tier-2 · ZERO CRANELIFT:
         │                      │                    Shape-Supercompiler v3 + O(N) SSE2 Loop Compiler
         │                      │                    + Depth-2 MicroInline + BB-ShapeCSE + SelfIntKernel)
         │                      └──▶ kodra-jit      (Optional opt-in Cranelift Tier-2: KODRA_APEX=hybrid)
         │
         └──▶ kodra-wasm-aot ──▶ Standalone .wasm / Wasmtime 51 WasmSandboxedRuntime
```

**Core engine highlights (13 crates, ~312k LOC, 0 circular deps):**
- **Compact data layout:** 8-byte NaN-boxed `Value`, cache-line-aligned 64-byte `JsObject` in a fixed `mmap(MAP_NORESERVE)` `ObjectsArena`, 16-byte `ArrayHeader` (with permanent CoW `EMPTY_ARRAY_HEADER_ID = 0`), 16-byte `TypedArrayHeader`, 96-byte hidden classes (`Shape` with 3-bit data attrs + `ShapeEnumKeys` cache), and 24-byte `JsStr` (inline 24B ASCII + `0xFE` zero-copy slices + `O(N)` Prefix-Sharing Append Buffers).
- **Tier-1 Deegen x86-64 Baseline JIT (`kodra-baseline`):** zero-dependency single-pass x86-64 emitter (`~7–22 µs/chunk`) with native `try`/`catch`/`finally`, **native derived class constructors + zero-alloc `super(...arguments)` fusion**, native **Async & Sync Generator JIT** (`STACK_GEN_MAX_REGS = 64`), 4-way 56B `PropIcCell`, 4,096-entry `PropStubCache`, and full SSE2/SSE4.1 instruction encoder (`x64.rs`).
- **Default Tier-2 Zero-Cranelift Optimizer (`kodra-apex`):**
  - **Shape-Supercompiler v3 (`specializer.rs`, `codegen.rs`):** up to 4 formal params, `Op::In` folding, virtual `ObjectSpread`, `RegExp.test` specialization, `VirtualEntries.sort(cmp)`, `instanceof` folding, `SafeJsonPrim`, `this`-pinned methods, and instant deterministic blacklisting.
  - **O(N) Direct x86-64 Loop Compiler (`loop_compiler.rs`, `micro_inline.rs`, `bb_cse.rs`):** `6–80 µs/function`, 3 pinned regs (`Rbp`/`R14`/`R15`), O(1) OSR auto-promotion, hardware SSE2/SSE4.1 `f64` & `Math.*`, inline 9-kind `TypedArray` + `DataView` + strip-mined `FastTaBitLoop`/`FastTaF64Loop`, `SelfIntKernel` + `SelfTailAdd`, 1..3-way depth-2 polymorphic `MicroInline` with `known_this_shape` folding, extended `BB-ShapeCSE` / `PolyTableCSE` / Value-CSE, 9-insn CoW `NewArray(0)`, and callee-based `CALL_IC_FLAG_NO_UPVALUES`.

---

## Reproducing Benchmarks & Tests

```bash
# Run all 627 workspace tests (0 warnings)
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

## Roadmap (v0.11 → v1.0)

- **Live Synapse Shadow Rollout (`AMAGE_ENCORE_SHADOW=kodra-all`):** deploy `amage-kodra` v0.10.0 alongside V8 on live production AMAGE Convex workloads.
- **Inline `Map.get`/`Set.has` & Larger-Body `MicroInline`:** crush `20_typescript_real_service.ts` (`Map.get` is ~80% of its remaining 3.84 ms), `14_tree_ast_eval` (fast inline recursive calls), and push `zod`/`marked`/`acorn`/`yaml` toward `0.7×–1.0×` of V8 TurboFan.
- **Close remaining spec edges:** `Temporal` (TC39 Stage 3/4) and UTF-16 lone-surrogate WTF-8 preservation.

---

## License

Apache-2.0 — see [LICENSE](LICENSE).

<p align="center">
  <img src="assets/logo.svg" alt="amage-kodra logo" width="116" height="116" />
</p>

<h1 align="center">amage-kodra</h1>

<p align="center">
  <strong>A from-scratch, zero-Cranelift JavaScript &amp; TypeScript engine written in Rust.</strong><br/>
  Kodra Apex Shape-Supercompiler + O(N) Direct x86-64 JIT &middot; O(N) Strings &middot; Generational GC &middot; RE# SIMD RegExp &middot; Typed TS &middot; Audited RustCrypto &middot; Pure-Rust Intl &middot; WebAssembly AOT.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-v0.9.0-1F2937?style=flat-square" alt="v0.9.0" />
  <img src="https://img.shields.io/badge/Convex%20C15-33%2F33%20Sweep%20%C2%B7%201%2C429%20req%2Fs%20(2.11%C3%97%20V8)-FF2E4D?style=flat-square" alt="Convex C15 33/33 Sweep · 1,429 req/s (2.11x V8)" />
  <img src="https://img.shields.io/badge/JIT%20Default-Kodra%20Apex%20(0%25%20Cranelift)-FF7A18?style=flat-square" alt="Kodra Apex Zero-Cranelift Default" />
  <img src="https://img.shields.io/badge/Test262-97.97%25%20(38%2C118%2F38%2C909)-2EA043?style=flat-square" alt="Test262 97.97%" />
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
  <a href="benchmarks/RESULTS_V09.md">Full v0.9 Report</a>
</p>

<br/>

<p align="center">
  <img src="assets/benchmarks.svg" alt="amage-kodra v0.9.0 Kodra Apex Zero-Cranelift benchmark snapshot vs V8 14.9, Node 26 LTS and Bun 1.4.5" width="900" />
</p>

---

## Why amage-kodra?

Built from first principles by **AMAGE Systems Infrastructure (`amage-si`)** in Tapejara, RS (Brazil) for multi-tenant serverless isolates, embedded Convex backends, AI coding-agent workflows, and WebAssembly runtimes:

- **100% from scratch in Rust — Zero V8, Zero SpiderMonkey, Zero JSC, Zero QuickJS, and now Zero Cranelift by default.** A clean **13-crate workspace** (~287k LOC, 0 circular dependencies, 0 compiler warnings, **579/579 tests green**).
- **Kodra Apex (`crates/kodra-apex`) — First-Principles Optimizing Compiler Built From Scratch:** Instead of copying a 25-year-old C++ sea-of-nodes compiler or paying multi-millisecond LLVM/Cranelift IR compilation overhead, `kodra-apex` combines:
  1. **Shape-Supercompiler v2:** specializes hot data-transformation kernels directly against live hidden-class `ShapeId` trees — eliminating intermediate objects, sorting virtual entries at compile time, folding `instanceof`, and emitting flat direct x86-64 machine code (**`17.9×` faster than V8 / `52.3×` faster than Cranelift** on `jsonToConvex`; **`38.7×` faster than Cranelift with `0` GCs** on real unmodified Convex `convexToJsonInternal`).
  2. **O(N) Direct x86-64 Loop Compiler + O(1) OSR:** compiles hot general JS/TS functions in **`6–80 µs`** (**`~100×` faster compile time than Cranelift**) with the 3 hottest virtual registers permanently pinned in `Rbp`/`R14`/`R15`, O(1) on-stack loop replacement, 4-way `Prop`/`SetProp`/`In` ICs, 8-way `instanceof` ICs, `ENC_GETTER` prototype-getter ICs, `TAG_SYM` ICs, native `try`/`catch`/`finally`, zero-alloc stack `for..of`, and direct native builtin dispatch.
- **Full-Stack Convex C15 Dominance Over V8 14.9:** Embedded inside a real full-scale Convex server (`12k` SKUs, `2.5k` profiles, `4k` demands) with **zero Cranelift** and **zero V8 fallbacks (`isolates = 0`)**: **`33 / 33` clean sweep** across all 11 everyday 1-user scenarios on all 3 databases (`SQLite`, `Turso`, `Postgres 17`), **`30 / 30` exact SHA-256 parity**, **`1,429.3 req/s` at 50 simultaneous users on Turso** (**`2.11×` `Turso+V8` / `2.38×` `SQLite+V8`**), **`1,309.6 req/s` on Postgres 17** (**`2.04×` V8 with less RAM**), and **`57.6 ms` cold 10-query tab boot** (**`1.75×` `SQLite+V8`**).
- **O(N) Strings, Generational Minor GC & Sub-100µs Serverless Isolation:**
  - **Prefix-Sharing Append Buffer** packed inside the exact 24-byte `JsStr` padding (never `realloc`s; immutable aliases safe) — **`1,254×` faster `out += chunk`** (`381.3 ms → 0.30 ms`) and **`1,438×`** on HTML templates.
  - **Generational Sticky-Mark Minor/Major GC** over a fixed `mmap(MAP_NORESERVE)` `ObjectsArena` with real `dirty_cards` scanning and zero Minor-GC IC amnesia.
  - **Delta `RequestCheckpoint`** (`1,000–1,300 µs → 80.5 µs` = **`>12×` faster**) + `Send + Sync` **`BaseRuntimeImage`** + `StandbyVmRing` (**`2.1 µs` acquire** = **`757×` faster**) + V8-compatible `Error.prepareStackTrace` & `CallSite` + True Zero-JSON direct `ShapeId`/`Value` embedder APIs.
- **97.97% Official TC39 Test262 Conformance on Zero-Cranelift Apex (All-Time Record):** **38,118 / 38,909** across 31 ES2025/2026 suites (**7 suites at `100.00%`**, 13 ES2025/2026 pillar suites at **`99.05%`**, `TypedArray` **`99.72%`**, `Object` **`99.38%`**, `RegExp` **`99.26%`**, `GeneratorPrototype` **`61/61 = 100.00%`**, **`0` skipped, `0` timeouts, `0` panics, `0` crashes**), plus **860 / 1,033** on pure-Rust ECMA-402 `intl402`.
- **Hardened Multi-Tenant Sandbox, RE# SIMD RegExp, Audited Web Crypto & Wasm AOT:** uncatchable cross-thread CPU interrupts (`< 10 ms` inside JIT loops), hard `max_heap_bytes` rescue-GC caps, linear-time `O(n)` RE# FrozenDFA + SIMD `pshufb` RegExp + Latin-1 NFD/ASCII fast paths (**`7.8×`** on PT-BR text normalization), stable LSD radix `Array.sort` (**`5.72×–9.18×` V8**), constant-time RustCrypto `crypto.subtle`, and direct JS/TS-to-`.wasm` AOT (`103 B` standalone / `~3 µs/query` sandboxed Wasmtime 51 handlers).

---

## Convex C15 Full-Stack 6-Way Matrix

Tested on a real self-hosted Convex C15 backend (`convex-local-backend`, `amage/c15-kodra`) running a full-scale multi-module TypeScript app (**12,000 catalog SKUs, 12,000 aliases, 2,500 profiles, 10,000 profile activities, 4,000 demands, 8,000 activities, 1,500 inbox threads, 500 clients**), comparing **V8 14.9** vs **Kodra v0.9.0 Apex Pure (Zero Cranelift)** across **SQLite, Turso, and Postgres 17**:

> **Exact SHA-256 Parity:** **`30 / 30`** (`10/10` per DB) · **V8 Fallbacks:** **`0`** (`v8_createIsolate = 0`) · **1-User Everyday Scenarios:** **`33 / 33` Clean Sweep** over V8 14.9!

| Mode | Cold 10q Tab | 1u Geomean (11) | Warm 10q Tab (`S9`) | 10u req/s | 20u req/s | **50u req/s** | 50u Read p95 | 50u Write p95 | 50u Tab p95 | 50u Peak RSS | V8 Isolates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SQLite + V8 14.9` | 100.9 ms | 11.66 ms | 46.43 ms | 621.0 | 623.8 | 601.7 | 328.0 ms | 262.6 ms | 379.7 ms | 2,076.5 MiB | 90–95 |
| **`SQLite + Kodra Apex Pure`** | **70.9 ms** | **7.03 ms** | **20.78 ms** | **1,045.3** | **1,098.5** | **935.2** (`1.55×`) | **166.3 ms** | 472.5 ms | **192.9 ms** | **2,007.4 MiB** | **0** |
| `Turso + V8 14.9` | 72.1 ms | 12.00 ms | 47.56 ms | 664.3 | 693.7 | 678.8 | 299.6 ms | 160.1 ms | 353.0 ms | 2,340.8 MiB | 102–106 |
| **`Turso + Kodra Apex Pure` (#1)** | **57.6 ms** | **6.88 ms** | **21.10 ms** | **1,220.0** | **1,459.9** | **1,429.3** (`2.11×`) | **133.4 ms** | **138.3 ms** | **152.1 ms** | 2,425.7 MiB | **0** |
| `Postgres 17 + V8 14.9` | 146.1 ms | 13.07 ms | 45.76 ms | 635.8 | 630.8 | 642.5 | 325.1 ms | 164.7 ms | 377.4 ms | 2,181.7 MiB | 97–98 |
| **`Postgres 17 + Kodra Apex Pure` (#2)** | **133.7 ms** | **7.94 ms** | **21.67 ms** | **1,168.3** | **1,365.0** | **1,309.6** (`2.04×`) | **153.0 ms** | 169.6 ms | **176.7 ms** | **2,180.9 MiB** | **0** |

*50u OCC retry error rate: `0.03%` on `Turso+Kodra` (`6` of `17.2k+` reqs) and `Postgres+Kodra` (`5`), `0.26%` on `SQLite+Kodra` (`31` under single-writer lock contention at `1.55×` traffic). Full details in [`benchmarks/RESULTS_V09.md`](benchmarks/RESULTS_V09.md).*

<details>
<summary><strong>View all 11 everyday 1-user scenarios (p50 ms) — 33 / 33 Clean Sweep over V8 14.9</strong></summary>

<br/>

| Scenario | SQLite+V8 | **SQLite+Kodra** | Turso+V8 | **Turso+Kodra** | PG17+V8 | **PG17+Kodra** | Turso vs V8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `S1_full_catalog_page` (140 KB page) | 15.76 | **10.62** | 16.26 | **11.39** | 16.75 | **12.17** | **1.43×** |
| `S2_exact_code_lookup` (indexed SKU) | 3.44 | **1.70** | 3.72 | **1.66** | 3.63 | **2.18** | **2.24×** |
| `S3_giant_table_search` (12k SKU scan+sort) | 35.31 | **25.57** | 33.91 | **21.52** | 62.24 | **46.88** | **1.58×** |
| `S4_heavy_400_profiles` (198 KB directory) | 19.15 | **13.29** | 19.37 | **13.92** | 21.13 | **14.88** | **1.39×** |
| `S5_explore_spotlight` (PT-BR normalize) | 7.47 | **3.57** | 7.62 | **3.12** | 8.23 | **3.46** | **2.44×** |
| `S6_ops_dashboard_joins` (multi-table join) | 8.34 | **4.33** | 8.71 | **4.06** | 9.64 | **5.26** | **2.15×** |
| `S7_finance_2k_rollup` (2,000-row rollup) | 39.17 | **18.51** | 41.93 | **19.11** | 44.30 | **18.90** | **2.19×** |
| `S8_inbox_paginated` (paginated threads) | 4.47 | **3.50** | 5.31 | **3.56** | 5.66 | **3.55** | **1.49×** |
| `S9_warm_tab_open_10q` (10 parallel queries) | 46.43 | **20.78** | 47.56 | **21.10** | 45.76 | **21.67** | **2.25×** |
| `S10_checkout_mutation` (transactional order) | 6.16 | **4.02** | 6.57 | **4.76** | 5.95 | **4.48** | **1.38×** |
| `S11_warehouse_scan_mutation` (stock scan) | 4.73 | **4.02** | 4.06 | **3.31** | 4.38 | **3.62** | **1.23×** |
| **11-Scenario Geometric Mean** | **11.66** | **7.03** | **12.00** | **6.88** | **13.07** | **7.94** | **1.74×** |

</details>

---

## Kodra Apex: First-Principles Zero-Cranelift Optimizer

`crates/kodra-apex` replaces Cranelift as the default Tier-2 backend in `v0.9.0` (with opt-in `KODRA_APEX=hybrid` or `KODRA_APEX=cranelift` preserved for comparison):

| Proof Workload | Cranelift Tier-2 | V8 / Bun | **Kodra v0.9.0 Apex** | Speedup |
|---|---:|---:|---:|---:|
| `jsonToConvex` (`2,000` docs × 15 fields) | 8.42 ms | 2.88 ms / 2.30 ms | **`0.161 ms`** | **`52.3×` CL · `17.9×` V8 · `14.3×` Bun** |
| Real Convex `convexToJsonInternal` (`400` profiles) | 2.805 ms | — | **`0.073 ms` (`0` GCs)** | **`38.7×` Cranelift** |
| Zod-style `parseObj` (`5,000` × 10 fields) | 5.21 ms | 2.25 ms / 1.92 ms | **`0.148 ms`** | **`35.2×` CL · `15.2×` V8 · `13.0×` Bun** |
| `O(N)` Prefix-Sharing String Append (`10k` chunks) | 381.3 ms *(old)* | — | **`0.30 ms`** | **`1,254×`** (`1,438×` HTML templates) |
| Delta `RequestCheckpoint` restore (`setup.js`) | 1,000–1,300 µs *(old)* | — | **`80.5 µs`** | **`>12×`** (zero IC invalidation) |
| `StandbyVmRing` pre-warmed isolate acquire | 1,620 µs *(old)* | — | **`2.1 µs`** | **`757×`** |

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

# Optional JIT backend selector (default: pure zero-Cranelift Apex)
KODRA_APEX=hybrid    ./target/release/kodra app.ts   # Apex + Cranelift fallback for f64/TypedArray kernels
KODRA_APEX=cranelift ./target/release/kodra app.ts   # Legacy Cranelift Tier-2
```

---

## Standalone Benchmarks

Evaluated across **20 workloads** (`01..06` Core + `07..20` Real-World JS/TS) against **Node.js `v26.15.0` Active LTS (V8 `14.6.202.34`)** and **Bun `1.4.5` (JSC)** with **100% checksum parity (`20/20` OK)**. Full raw tables: [`benchmarks/RESULTS_V09.md`](benchmarks/RESULTS_V09.md) and [`benchmarks/RESULTS_V08.md`](benchmarks/RESULTS_V08.md).

### `kodra 0.9.0` Default Zero-Cranelift (Desktop — Intel Core Ultra 9 290HX Plus)

> **vs Node v26.15.0 Active LTS (V8 14.6):** **14 / 20 wins**, **`1.09×` overall geomean** (Real-World **`11/14`** at **`1.21×`**) — **0% Cranelift!**
> **vs Bun 1.4.5 (JSC):** **12 / 20 wins**, **`1.03×` overall geomean** (Real-World **`9/14`** at **`1.10×`**)

| Benchmark | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra v0.9.0 Apex Pure (ms) | vs V8 | vs Bun |
|---|---:|---:|---:|---:|---:|
| `01_sum_loop` — 50M i32 loop | 14.96 | 16.90 | **5.68** | **2.63×** | **2.98×** |
| `02_fib_recursive` — `fib(36)` | 84.09 | 54.45 | 160.75 | 0.52× | 0.34× |
| `03_sieve_primes` — sieve up to 200k | 9.15 | 6.94 | **3.65** | **2.51×** | **1.90×** |
| `04_resumo_cobranca` — 20k × 25 billing | 1.18 | 1.02 | 3.40 | 0.35× | 0.30× |
| `05_convex_json_pipeline` — JSON map/filter | 4.78 | 6.25 | **3.08** | **1.55×** | **2.03×** |
| `06_shapes_polymorphic` — polymorphic `f64` IC | 4.08 | 7.52 | 19.14 | 0.21× | 0.39× |
| `07_json_large_payload` — 1.4 MB JSON | 27.83 | 33.67 | **20.71** | **1.34×** | **1.63×** |
| `08_regexp_log_parser` — 18k log lines | 10.52 | 10.43 | **10.21** | **1.03×** | **1.02×** |
| `09_typed_array_binary` — CRC32 + `Float64Array` | 5.95 | 4.96 | 60.58 | 0.10× | 0.08× |
| `10_async_promise_pipeline` — async/await | 3.30 | 2.36 | **1.78** | **1.85×** | **1.33×** |
| `11_closures_higher_order` — closures & HOFs | 10.85 | 7.70 | **9.53** | **1.14×** | 0.81× |
| `12_map_set_index_join` — 50k × 10k join | 15.37 | 24.53 | **10.48** | **1.47×** | **2.34×** |
| `13_string_template_builder` — HTML templates | 57.19 | 57.83 | **49.60** | **1.15×** | **1.17×** |
| `14_tree_ast_eval` — AST eval + GC stress | 19.77 | 15.14 | 20.67 | 0.96× | 0.73× |
| `15_array_sort_objects` — 30k × 4 object sort | 27.46 | 25.81 | **4.80** | **5.72×** | **5.38×** |
| `16_bigint_crypto_math` — 256-bit `BigInt` | 11.79 | 9.20 | **10.34** | **1.14×** | 0.89× |
| `17_proxy_reactive_state` — `Proxy` + `WeakMap` | 11.34 | 6.01 | **5.86** | **1.94×** | **1.03×** |
| `18_date_billing_schedule` — `Date` + ISO-8601 | 13.22 | 7.65 | **4.56** | **2.90×** | **1.68×** |
| `19_generator_stream_etl` — 60k generator ETL | 9.19 | 12.87 | **6.48** | **1.42×** | **1.99×** |
| `20_typescript_real_service.ts` — native TS | 4.42 | 6.02 | 7.77 | 0.57× | 0.77× |

- **Cold Process Startup (median of 15 runs):** JS **`5.12 ms`** (`5.77×` Node 26 · `1.26×` Bun) · Native TS **`4.71 ms`** (**`11.87×` Node 26 · `4.47×` Bun**).
- **Honest gap note:** `09_typed_array_binary` and `06_shapes_polymorphic` await SSE2 `f64` instructions and unboxed `TypedArray` loads in `kodra-apex/src/x64.rs` (Onda D). Meanwhile, `KODRA_APEX=cranelift` / `hybrid` retains the `v0.8.0` **20/20 VPS Clean Sweep (`1.64×` vs Node 26 LTS)**:

<details>
<summary><strong>View Production VPS 20/20 Clean Sweep (AMD EPYC 32 vCPU, Ubuntu 24.04 · 1.64× vs Node 26 LTS · 1.11× vs Bun 1.4.5)</strong></summary>

<br/>

Measured with `KODRA_APEX=cranelift` (`v0.8.0`) on AMD EPYC 32 vCPU (`amage-ci`), Node `v26.15.0` Active LTS, Bun `1.4.5`:
- **vs Node 26 LTS:** **20 / 20 clean sweep**, **`1.64×` overall geomean** (Core `6/6` at `1.40×` · Real-World `14/14` at `1.75×`)
- **vs Bun 1.4.5:** **9 / 20 wins**, **`1.11×` overall geomean** · Cold TS startup **`8.08 ms`** (`12.08×` Node 26 · `2.46×` Bun)
- Highlights: `15_array_sort_objects` **`9.18×` V8 / `6.95×` Bun**, `18_date` **`2.89×` V8**, `16_bigint` **`2.51×` V8**, `12_map_set` **`2.23×` V8 / `2.09×` Bun**, `10_async` **`2.10×` V8**, `01_sum_loop` **`1.89×` V8 / `1.70×` Bun**, `02_fib` **`1.63×` V8**, `09_typed_array` **`1.19×` V8**. Full table in [`benchmarks/RESULTS_V08.md`](benchmarks/RESULTS_V08.md).

</details>

---

## Real-World npm Libraries & Steady-State Proof

Tested against **6 unmodified upstream npm libraries** (`R1..R6`, `716 KB` offline ESM, zero `node_modules`) and **6 sustained 1.5s–6s steady-state workloads** (`L1..L6`) where V8 TurboFan and JSC FTL reach full tier-up. Full report: [`benchmarks/RESULTS_V09.md`](benchmarks/RESULTS_V09.md) & [`benchmarks/RESULTS_REALWORLD.md`](benchmarks/RESULTS_REALWORLD.md).

- **Parity (`./benchmarks/bench_realworld.sh --strict-parity`):** **`12 / 12` OK** (100% bit-for-bit checksum match with Node `v26.15.0` & Bun `1.4.5` across `zod@4.6.7`, `marked@18.4.2`, `acorn@8.19.2`, `superjson@2.2.7`, `jose@6.3.1`, `yaml@2.9.1`, and `L1..L6`).
- **`v0.9.0` Zero-Cranelift leap on unmodified npm bundles (Desktop, vs `v0.8.0` Cranelift):**
  - **`R1_zod` (`zod@4.6.7`):** jumped from `0.19× →` **`0.36×` V8 / `0.43×` Bun** (**nearly `2×` closer to V8** with `0%` Cranelift!)
  - **`R6_yaml` (`yaml@2.9.1`):** jumped from `0.26× →` **`0.44×` V8 / `0.55×` Bun** (`35/35 = 100%` native Sync Generator JIT + `STACK_GEN_MAX_REGS = 64`)
  - **`R2_marked` (`marked@18.4.2`):** jumped from `0.25× →` **`0.33×` V8 / `0.45×` Bun**
  - **`R3_acorn` (`acorn@8.19.2`):** jumped from `0.12× →` **`0.20×` V8** (`L3_acorn` steady-state **`0.59×` V8 / `0.93×` Bun**)
  - **`R4_superjson` (`superjson@2.2.7`):** jumped from `0.16× →` **`0.22×` V8 / `0.34×` Bun**
  - **`R5_jose` (`jose@6.3.1`) & `L6_crypto`:** **`7.87 ms`** / **`302.35 ms`** (consistent **`2.44×–2.64×` V8** on `R5` and **`7.47×–7.69×` V8** on `L6` on clean uncontended hosts)
  - **`L5_zod` steady-state:** jumped from `0.15× →` **`0.20×` V8** (`L2_join` **`1.01×` Bun**, `L1_json` `0.94×` V8).

---

## Production Sandbox & Web Platform

Engineered to safely execute untrusted third-party JS/TS at server density with **zero ambient OS/network access** and **zero overhead when unrestricted**:

| Pillar | What's Built & Verified |
|---|---|
| **CPU & Fuel Control** | Uncatchable cross-thread `InterruptHandle`, CPU `timeout_ms` with `pause_cpu_timer()`/`resume_cpu_timer()`, deterministic `max_fuel`, enforced across interpreter, generators, microtasks, Tier-1 Baseline & Tier-2 Apex/Cranelift (`KODRA_E8001`, `KODRA_E8002`, `KODRA_E8004`). |
| **Memory & Anti-DoS Fortress** | Hard `max_heap_bytes` cap (`KODRA_E8003`) accounting for objects, strings, arrays, `ArrayBuffer`/`TypedArray`/`SharedArrayBuffer`, `Map`/`Set`, `BigInt`, and `JSON` DAG bombs — triggers rescue GC before OOM. Generational `dirty_cards` Minor GC + ephemeron internal metadata sweep, RE# linear-time RegExp + anti-ReDoS step cap (`KODRA_E8005`), BigInt bit cap (`KODRA_E8006`), and **1,200-program chaos fuzzer** (0 panics). |
| **Serverless Embedder Primitives** | `Send + Sync` **`BaseRuntimeImage`**, Delta **`RequestCheckpoint`** (`80.5 µs` reset keeping 100% of compiled JIT & ICs hot), `Error.prepareStackTrace` + 14-method `CallSite`, and True Zero-JSON `ShapeId`/`Value` direct materialization APIs. |
| **Audited Constant-Time Web Crypto** | `crypto.getRandomValues`, `crypto.randomUUID`, and **`crypto.subtle`** backed by audited hardware-accelerated RustCrypto crates (`aes-gcm`, `aes`, `cbc`, `ctr`, `sha1`, `sha2`, `hmac`, `pbkdf2`, `hkdf`, `ghash`, `ed25519-dalek`, `subtle`, `zeroize` `ZeroizeOnDrop`), verified bit-for-bit against NIST/RFC vectors and Node v26. |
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
| Core ES2025/2026 Language & Built-ins | 18 | **33,614 / 34,362** | **97.82%** | 10.21 s |
| ES2025/2026 Pillars (`TypedArray`, `BigInt`, `Proxy`, `Weak*`, ESM) | 13 | **4,504 / 4,547** | **99.05%** | 1.82 s |
| **Total Official TC39 Test262 (31 ES Suites)** | **31** | **38,118 / 38,909** | **97.97%** | **12.03 s** |
| Pure-Rust ECMA-402 `intl402` (8 Suites) | 8 | **860 / 1,033** | **83.25%** (`89.4%` ex-Temporal) | 0.29 s |

- Async (`$DONE`) conformance: **5,181 / 5,234 (`98.99%`)**.
- **7 suites at `100.00%`**: `Boolean`, `Math`, `ArrayBuffer`, `SharedArrayBuffer`, `DataView`, `Uint8Array`, `Reflect` (plus `GeneratorPrototype` **`61/61 = 100.00%`**).
- Workspace test suite (`cargo nextest run --release --workspace`): **579 / 579 PASS** (**0 compiler warnings**).

<details>
<summary><strong>View per-suite breakdown (all 39 TC39 Test262 suites on v0.9.0 Apex Pure Zero-Cranelift)</strong></summary>

<br/>

#### 18 Core Suites (`33,614 / 34,362` = `97.82%`)

| Suite | Evaluated | Passed | Failed | Pass % |
|---|---:|---:|---:|---:|
| `built-ins/Boolean` | 51 | 51 | 0 | **100.00%** |
| `built-ins/Math` | 327 | 327 | 0 | **100.00%** |
| `built-ins/Promise` | 732 | 731 | 1 | **99.86%** |
| `language/literals` | 536 | 535 | 1 | **99.81%** |
| `built-ins/Object` | 3,411 | 3,390 | 21 | **99.38%** |
| `built-ins/RegExp` | 1,883 | 1,869 | 14 | **99.26%** |
| `built-ins/Set` | 383 | 380 | 3 | **99.22%** |
| `built-ins/Number` | 340 | 337 | 3 | **99.12%** |
| `built-ins/String` | 1,223 | 1,212 | 11 | **99.10%** |
| `built-ins/Date` | 610 | 602 | 8 | **98.69%** |
| `built-ins/Map` | 204 | 200 | 4 | **98.04%** |
| `language/expressions` | 11,240 | 10,984 | 256 | **97.72%** |
| `built-ins/Function` | 509 | 497 | 12 | **97.64%** |
| `language/statements` | 9,452 | 9,192 | 260 | **97.25%** |
| `built-ins/Error` | 93 | 89 | 4 | **95.70%** |
| `built-ins/Array` | 3,089 | 2,955 | 134 | **95.66%** |
| `language/types` | 113 | 108 | 5 | **95.58%** |
| `built-ins/JSON` | 166 | 155 | 11 | **93.37%** |

#### 13 ES2025/2026 Pillar Suites (`4,504 / 4,547` = `99.05%`)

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
| `built-ins/Proxy` | 311 | 302 | 9 | **97.11%** |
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
         │                 + Generational Sticky GC + Delta Checkpoint + Intl + Interpreter
         │                      │
         │                      ├──▶ kodra-baseline (Tier-1 Deegen x64 + Async & Sync Gen JIT, 7–22 µs)
         │                      ├──▶ kodra-apex     (DEFAULT Tier-2 · ZERO CRANELIFT:
         │                      │                    Shape-Supercompiler v2 + O(N) Loop Compiler + OSR)
         │                      └──▶ kodra-jit      (Optional opt-in Cranelift Tier-2: KODRA_APEX=hybrid)
         │
         └──▶ kodra-wasm-aot ──▶ Standalone .wasm / Wasmtime 51 WasmSandboxedRuntime
```

**Core engine highlights (13 crates, ~287k LOC, 0 circular deps):**
- **Compact data layout:** 8-byte NaN-boxed `Value`, cache-line-aligned 64-byte `JsObject` (6 inline slots + overflow) in a fixed `mmap(MAP_NORESERVE)` `ObjectsArena`, 16-byte `ArrayHeader`, 96-byte hidden classes (`Shape`), and 24-byte `JsStr` storing up to **24 ASCII bytes inline** plus **O(N) Prefix-Sharing Append Buffers** in existing padding with zero heap growth.
- **Tier-1 Deegen x86-64 Baseline JIT (`kodra-baseline`):** zero-dependency single-pass x86-64 emitter (`~7–22 µs/chunk`) with native `try`/`catch`/`finally`, native **Async & Sync Generator JIT** (`STACK_GEN_MAX_REGS = 64`, fused zero-alloc `Call + yield*`), 4-way 56B `PropIcCell`, inline `SetProp` transition ICs, 4,096-entry `PropStubCache`, and loop-backedge GC safepoints + sandbox interrupts.
- **Default Tier-2 Zero-Cranelift Optimizer (`kodra-apex`):**
  - **Shape-Supercompiler v2 (`specializer.rs`, `codegen.rs`):** up to 4 formal params, dead context-string elimination, compile-time `VirtualEntries.sort(cmp)`, compile-time `instanceof` folding, `SafeJsonPrim`, `this`-pinned class methods, and ESM `.map()` recursion lowering.
  - **O(N) Direct x86-64 Loop Compiler (`loop_compiler.rs`, `x64.rs`):** `6–80 µs/function` compile time, 3 pinned virtual registers (`Rbp`/`R14`/`R15`), O(1) OSR, 4× unrolled fused `i32` loops, 4-way `Prop`/`SetProp`/`In` ICs, 8-way `instanceof` ICs, `ENC_GETTER` prototype getters, `TAG_SYM` ICs, `try`/`catch`/`finally`, zero-alloc stack `for..of`, spreads, `JitFn1`/`JitCmp2Fn` fast entries, and direct native builtin calls.
- **RE# SIMD RegExp, Radix Sort, Audited Crypto & Pure-Rust `Intl`:** Symbolic-derivative `O(n)` RegExp DFA with SSE2/SSSE3 `pshufb` `LazyStopGuard`, ASCII/Latin-1 `normalize("NFD")` & `localeCompare` zero-alloc fast paths, stable pure-comparator LSD radix `Array.sort`, constant-time RustCrypto `crypto.subtle` (`ZeroizeOnDrop`), and zero-dep ECMA-402 `Intl`.

---

## Reproducing Benchmarks & Tests

```bash
# Run all 579 workspace tests (0 warnings)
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

## Roadmap (Onda D → v1.0)

- **SSE2 `f64` & Unboxed `TypedArray` in `kodra-apex/src/x64.rs`:** close `09_typed_array_binary`, `06_shapes_polymorphic`, `04_resumo_cobranca`, and `02_fib_recursive` in pure Zero-Cranelift mode so `kodra-apex` sweeps `20/20` on VPS too without any Cranelift fallback.
- **Small-Callee Inlining & Lazy Empty Array SROA in `loop_compiler.rs`:** crush the remaining gap on megamorphic class-heavy npm libraries (`zod`, `marked`, `acorn`, `superjson`, `yaml`) toward `0.6×–1.0×` of V8 TurboFan.
- **Live Synapse Shadow Rollout (`AMAGE_ENCORE_SHADOW=kodra-all`):** deploy `amage-kodra` v0.9.0 alongside V8 on live production AMAGE Convex workloads.
- **Close remaining spec edges:** `Temporal` (TC39 Stage 3/4) and UTF-16 lone-surrogate WTF-8 preservation.

---

## License

Apache-2.0 — see [LICENSE](LICENSE).

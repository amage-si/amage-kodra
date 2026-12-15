<p align="center">
  <img src="assets/logo.svg" alt="amage-kodra logo" width="116" height="116" />
</p>

<h1 align="center">amage-kodra</h1>

<p align="center">
  <strong>A from-scratch JavaScript &amp; TypeScript engine written in Rust.</strong><br/>
  Faster than V8 and Bun across real-world workloads &middot; ~2 ms cold startup &middot; Native TypeScript &middot; Direct JS/TS-to-WebAssembly AOT.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-v0.4.3-1F2937?style=flat-square" alt="v0.4.3" />
  <img src="https://img.shields.io/badge/vs%20V8%20(Node%2024)-1.59%C3%97%E2%80%931.70%C3%97-FF2E4D?style=flat-square" alt="1.59x-1.70x vs V8" />
  <img src="https://img.shields.io/badge/vs%20Bun%20(JSC%201.4)-1.08%C3%97%E2%80%931.14%C3%97-FF7A18?style=flat-square" alt="1.08x-1.14x vs Bun" />
  <img src="https://img.shields.io/badge/Test262-87.93%25%20(34%2C211%2F38%2C909)-2EA043?style=flat-square" alt="Test262 87.93%" />
  <img src="https://img.shields.io/badge/license-Apache--2.0-3B82F6?style=flat-square" alt="Apache-2.0" />
</p>

<p align="center">
  <a href="#benchmarks">Benchmarks</a> &middot;
  <a href="#quick-start">Quick Start</a> &middot;
  <a href="#why-amage-kodra">Why Kodra</a> &middot;
  <a href="#webassembly-aot">WebAssembly AOT</a> &middot;
  <a href="#standards-conformance-tc39-test262">Test262</a> &middot;
  <a href="#architecture">Architecture</a> &middot;
  <a href="benchmarks/RESULTS_V04.md">Full Report</a>
</p>

<br/>

<p align="center">
  <img src="assets/benchmarks.svg" alt="amage-kodra v0.4.3 benchmark summary vs V8 and Bun" width="900" />
</p>

---

## Why amage-kodra?

Built by **AMAGE Systems Infrastructure (`amage-si`)** for native execution, AI coding-agent workflows, and WebAssembly serverless runtimes:

- **100% from scratch in Rust** — no V8, no SpiderMonkey, no JavaScriptCore, no QuickJS. An 11-crate workspace (~140k LOC, 0 circular dependencies, 0 compiler warnings).
- **Fast from millisecond one** — smart bytecode tier-up runs short scripts in **~2 ms** with zero JIT compile tax, while hot loops and functions compile on the fly with real **On-Stack Replacement (OSR)** and a **3-tier Cranelift JIT**.
- **Zero-config native TypeScript** — built-in TypeScript stripper & lowerer (`< 1 ms` per 1,000 lines) preserving exact 1:1 line/column mappings. Run `.ts` and `.mts` files directly with zero build step.
- **Direct JS/TS-to-WebAssembly AOT** — compile JavaScript or TypeScript straight into `.wasm` modules as small as **103 bytes** (standalone) or **~3 µs/query** serverless handlers on Wasmtime 51.
- **Built for humans and AI agents** — structured `--json` diagnostics (`KODRA_E1xxx..E7xxx` codes, `explain`, `Did you mean?`), static module-graph checker (`kodra check`), and an isolated parallel test runner (`kodra test`).

---

## Quick Start

```bash
# Build release CLI
cargo build --release --bin kodra

# Run TypeScript natively (no tsconfig, no build step)
./target/release/kodra app.ts
./target/release/kodra eval --ts "const add = (a: number, b: number): number => a + b; add(20, 22)"

# Agent-grade JSON output, static check, parallel tests & Wasm AOT
./target/release/kodra check src/ --json
./target/release/kodra test --timeout 5000 --json
./target/release/kodra wasm build handler.ts -o handler.wasm --mode dynamic --json

# Interactive TypeScript REPL, source-annotated disassembler & error docs
./target/release/kodra repl --ts
./target/release/kodra disasm app.ts
./target/release/kodra explain KODRA_E3001
```

---

## Benchmarks

Evaluated across **20 workloads** (`01..06` Core + `07..20` Real-World JS/TS) comparing **Kodra JIT**, **Node v24 (V8)**, and **Bun 1.4.4 (JSC)**. Every run enforces **exact checksum parity (20/20 OK)** across all engines.

- **Execution time:** median of 5 alternating runs (in-script `performance.now()`, excluding warmup and startup).
- **Cold startup:** median of 15 alternating cold process spawns (wall clock).
- **Full raw numbers** (including Kodra Interpreter & load averages): [`benchmarks/RESULTS_V04.md`](benchmarks/RESULTS_V04.md).

### Production VPS — AMD EPYC 32 vCPU (Ubuntu 24.04 Native)

> **vs V8 (Node v24.22.3):** **17 / 20 wins**, **`1.59×` overall geomean** (Core `6/6` at `1.89×` · Real-World `11/14` at **`1.48×`**)
> **vs Bun (JSC 1.4.4):** **10 / 20 wins**, **`1.08×` overall geomean** (Core `5/6` at `1.37×` · Real-World `5/14` at `0.98×`)

| Benchmark | Node v24 (V8) | Bun 1.4.4 (JSC) | Kodra JIT | vs V8 | vs Bun |
|---|---:|---:|---:|---:|---:|
| `01_sum_loop` — 50M i32 loop | 30.44 ms | 25.69 ms | **13.47 ms** | **2.26×** | **1.91×** |
| `02_fib_recursive` — `fib(36)` | 230.73 ms | 158.80 ms | **133.71 ms** | **1.73×** | **1.19×** |
| `03_sieve_primes` — sieve up to 200k | 12.74 ms | 10.21 ms | **9.33 ms** | **1.37×** | **1.09×** |
| `04_resumo_cobranca` — 20k × 25 billing | 10.86 ms | 2.41 ms | **2.64 ms** | **4.11×** | 0.91× |
| `05_convex_json_pipeline` — JSON map/filter | 17.09 ms | 12.63 ms | **8.88 ms** | **1.92×** | **1.42×** |
| `06_shapes_polymorphic` — polymorphic IC | 9.65 ms | 18.43 ms | **8.80 ms** | **1.10×** | **2.09×** |
| `07_json_large_payload` — 1.4 MB JSON | 73.23 ms | 59.34 ms | **39.87 ms** | **1.84×** | **1.49×** |
| `08_regexp_log_parser` — 18k log lines | 22.69 ms | 19.75 ms | 28.43 ms | 0.80× | 0.69× |
| `09_typed_array_binary` — CRC32 + `Float64Array` | 8.63 ms | 8.61 ms | **6.11 ms** | **1.41×** | **1.41×** |
| `10_async_promise_pipeline` — async/await | 4.67 ms | 3.02 ms | **3.49 ms** | **1.34×** | 0.87× |
| `11_closures_higher_order` — closures & HOFs | 21.33 ms | 11.91 ms | **14.08 ms** | **1.51×** | 0.85× |
| `12_map_set_index_join` — 50k × 10k join | 52.31 ms | 48.45 ms | **50.04 ms** | **1.05×** | 0.97× |
| `13_string_template_builder` — HTML templates | 166.08 ms | 154.47 ms | 175.27 ms | 0.95× | 0.88× |
| `14_tree_ast_eval` — AST eval + GC stress | 64.09 ms | 30.82 ms | **26.98 ms** | **2.38×** | **1.14×** |
| `15_array_sort_objects` — 30k × 4 object sort | 87.99 ms | 54.33 ms | **61.84 ms** | **1.42×** | 0.88× |
| `16_bigint_crypto_math` — 256-bit `BigInt` | 39.50 ms | 12.77 ms | **14.04 ms** | **2.81×** | 0.91× |
| `17_proxy_reactive_state` — `Proxy` + `WeakMap` | 42.10 ms | 16.24 ms | **21.16 ms** | **1.99×** | 0.77× |
| `18_date_billing_schedule` — `Date` + ISO-8601 | 38.81 ms | 18.01 ms | **12.72 ms** | **3.05×** | **1.42×** |
| `19_generator_stream_etl` — 60k generator ETL | 19.16 ms | 15.22 ms | 20.02 ms | 0.96× | 0.76× |
| `20_typescript_real_service.ts` — native TS | 12.40 ms | 12.51 ms | **11.70 ms** | **1.06×** | **1.07×** |

### Cold Process Startup (median of 15 runs)

| Workload | VPS Node v24 | VPS Bun 1.4.4 | VPS Kodra | VPS Speedup | Desktop Kodra | Desktop Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `eval "1+1"` (JS) | 50.06 ms | 17.38 ms | **8.39 ms** | **5.97× V8 · 2.07× Bun** | **2.05 ms** | **9.29× V8 · 2.58× Bun** |
| `run small.ts` (Native TS) | 125.56 ms | 19.29 ms | **8.09 ms** | **15.52× V8 · 2.38× Bun** | **2.10 ms** | **19.70× V8 · 7.47× Bun** |

<details>
<summary><strong>View full Desktop results — Intel Core Ultra 9 290HX Plus · 15/20 vs V8 (1.70×), 13/20 vs Bun (1.14×)</strong></summary>

<br/>

Measured on Arch Linux (WSL2, idle `loadavg 0.27`), Node `v24.22.1`, Bun `1.4.4`:
- **vs V8:** **15 / 20 wins**, **`1.70×` overall geomean** (Core `3.02×` · Real-World `10/14` at `1.33×`)
- **vs Bun:** **13 / 20 wins**, **`1.14×` overall geomean** (Core `5/6` at `1.53×` · Real-World `8/14` at `1.00×`)

| Benchmark | Node v24.22.1 | Bun 1.4.4 | Kodra JIT | vs V8 | vs Bun |
|---|---:|---:|---:|---:|---:|
| `01_sum_loop` | 207.84 ms | 11.88 ms | **3.71 ms** | **56.02×** | **3.20×** |
| `02_fib_recursive` | 74.96 ms | 46.56 ms | **40.05 ms** | **1.87×** | **1.16×** |
| `03_sieve_primes` | 4.65 ms | 4.03 ms | **2.66 ms** | **1.75×** | **1.52×** |
| `04_resumo_cobranca` | 2.76 ms | 0.84 ms | **1.08 ms** | **2.56×** | 0.78× |
| `05_convex_json_pipeline` | 5.22 ms | 4.45 ms | **3.07 ms** | **1.70×** | **1.45×** |
| `06_shapes_polymorphic` | 2.58 ms | 5.54 ms | 2.72 ms | 0.95× | **2.04×** |
| `07_json_large_payload` | 23.10 ms | 18.70 ms | **13.87 ms** | **1.67×** | **1.35×** |
| `08_regexp_log_parser` | 6.31 ms | 5.48 ms | 7.66 ms | 0.82× | 0.72× |
| `09_typed_array_binary` | 3.03 ms | 3.32 ms | **2.62 ms** | **1.16×** | **1.27×** |
| `10_async_promise_pipeline` | 1.76 ms | 1.07 ms | **1.01 ms** | **1.74×** | **1.06×** |
| `11_closures_higher_order` | 5.22 ms | 3.73 ms | **4.93 ms** | **1.06×** | 0.76× |
| `12_map_set_index_join` | 15.13 ms | 17.71 ms | **14.20 ms** | **1.07×** | **1.25×** |
| `13_string_template_builder` | 48.55 ms | 36.80 ms | **39.75 ms** | **1.22×** | 0.93× |
| `14_tree_ast_eval` | 12.08 ms | 8.15 ms | **7.67 ms** | **1.57×** | **1.06×** |
| `15_array_sort_objects` | 20.82 ms | 19.17 ms | 26.89 ms | 0.77× | 0.71× |
| `16_bigint_crypto_math` | 9.05 ms | 3.89 ms | **3.82 ms** | **2.37×** | **1.02×** |
| `17_proxy_reactive_state` | 8.34 ms | 3.59 ms | **3.26 ms** | **2.56×** | **1.10×** |
| `18_date_billing_schedule` | 10.40 ms | 6.13 ms | **3.75 ms** | **2.77×** | **1.63×** |
| `19_generator_stream_etl` | 4.92 ms | 4.45 ms | 6.60 ms | 0.75× | 0.67× |
| `20_typescript_real_service.ts` | 3.37 ms | 3.58 ms | 3.75 ms | 0.90× | 0.95× |

</details>

---

## WebAssembly AOT

`kodra-wasm-aot` compiles JS/TS directly to `.wasm` in two modes: **Standalone** (zero imports) and **DynamicHost** (Wasmtime 51 host ABI for full objects, arrays, JSON, and database calls):

| Workload | Mode | `.wasm` Size | `wasmtime 51.0.1` | Parity |
|---|---|---:|---:|:---:|
| `fib(30)` (raw unboxed `i32` ABI) | Standalone (0 imports) | **103 bytes** | 2.17 ms | OK |
| `sumLoop(1_000_000)` (exact `f64` overflow) | Standalone (0 imports) | **626 bytes** | 2.69 ms | OK |
| Convex `handler(ctx, args)` (`db.get` + `list` + JSON) | DynamicHost (22 imports) | **4,942 bytes** | **2.9–3.4 µs / query** | OK |
| Convex JSON pipeline (`1.5k` docs) | DynamicHost | **5,803 bytes** | **1.08 ms** | OK |
| Billing (`20k` records × 25 passes, 500k reads) | DynamicHost (14 imports) | **7,359 bytes** | **10.51 ms** | OK |

---

## Standards Conformance (TC39 Test262)

Evaluated against upstream `tc39/test262` with **JIT enabled**, **`0` skipped**, **`0` crashes**, and **`0` panics**:

| Test Set | Suites | Passed / Total | Pass Rate | Wall Time |
|---|---:|---:|---:|---:|
| Core ES2025 Language & Built-ins | 18 | **30,405 / 34,362** | **88.48%** | 2.83 s (`12,160 tests/s`) |
| ES2025/2026 Pillars (`TypedArray`, `BigInt`, `Proxy`, `Weak*`, ESM) | 13 | **3,806 / 4,547** | **83.70%** | 0.74 s (`6,127 tests/s`) |
| **Total Official TC39 Test262** | **31** | **34,211 / 38,909** | **87.93%** | **3.57 s** |

- Async (`$DONE`) conformance: **4,927 / 5,234 (`94.13%`)**.
- Workspace test suite (`cargo nextest run --release --workspace`): **243 / 243 PASS** in **0.59 s** (V8 parity, GC stress, JIT PIC/OSR/inlining, TypedArray, BigInt, Proxy/Weak*, ES Modules, Wasmtime 51 AOT).

<details>
<summary><strong>View per-suite breakdown (all 31 TC39 Test262 suites)</strong></summary>

<br/>

#### 18 Core Suites (`30,405 / 34,362` = `88.48%`)

| Suite | Evaluated | Passed | Failed | Pass % |
|---|---:|---:|---:|---:|
| `language/literals` | 536 | 532 | 4 | **99.25%** |
| `built-ins/Date` | 610 | 591 | 19 | **96.89%** |
| `built-ins/Promise` | 732 | 708 | 24 | **96.72%** |
| `built-ins/Map` | 204 | 197 | 7 | **96.57%** |
| `built-ins/Set` | 383 | 361 | 22 | **94.26%** |
| `built-ins/Number` | 340 | 317 | 23 | **93.24%** |
| `built-ins/String` | 1,223 | 1,126 | 97 | **92.07%** |
| `built-ins/Object` | 3,411 | 3,097 | 314 | **90.79%** |
| `language/expressions` | 11,240 | 10,173 | 1,067 | **90.51%** |
| `language/statements` | 9,452 | 8,497 | 955 | **89.90%** |
| `built-ins/Math` | 327 | 290 | 37 | **88.69%** |
| `built-ins/Array` | 3,089 | 2,710 | 379 | **87.73%** |
| `built-ins/Boolean` | 51 | 44 | 7 | **86.27%** |
| `language/types` | 113 | 96 | 17 | **84.96%** |
| `built-ins/Error` | 93 | 78 | 15 | **83.87%** |
| `built-ins/JSON` | 166 | 128 | 38 | **77.11%** |
| `built-ins/Function` | 509 | 342 | 167 | **67.19%** |
| `built-ins/RegExp` | 1,883 | 1,118 | 764 | **59.37%** |

#### 13 ES2025/2026 Pillar Suites (`3,806 / 4,547` = `83.70%`)

| Suite | Evaluated | Passed | Failed | Pass % |
|---|---:|---:|---:|---:|
| `built-ins/WeakMap` | 141 | 139 | 2 | **98.58%** |
| `built-ins/WeakSet` | 85 | 83 | 2 | **97.65%** |
| `built-ins/SharedArrayBuffer` | 104 | 101 | 3 | **97.12%** |
| `built-ins/BigInt` | 77 | 72 | 5 | **93.51%** |
| `language/module-code` | 599 | 557 | 42 | **92.99%** |
| `built-ins/Reflect` | 153 | 139 | 14 | **90.85%** |
| `built-ins/WeakRef` | 29 | 26 | 3 | **89.66%** |
| `built-ins/Uint8Array` (ES2025 Base64/Hex) | 70 | 62 | 8 | **88.57%** |
| `built-ins/DataView` | 560 | 462 | 98 | **82.50%** |
| `built-ins/TypedArray` | 1,453 | 1,193 | 260 | **82.11%** |
| `built-ins/ArrayBuffer` | 221 | 178 | 43 | **80.54%** |
| `built-ins/Proxy` | 311 | 235 | 76 | **75.56%** |
| `built-ins/TypedArrayConstructors` | 744 | 559 | 185 | **75.13%** |

</details>

---

## Architecture

```text
  .js / .ts source
         │
         ▼
    kodra-ts          (zero-dependency TS type erasure & enum lowering, <1 ms / 1k LOC)
         │
         ▼
  lexer + parser      (ES2025/2026 AST, strict early errors, source-mapped diagnostics)
         │
         ▼
  kodra-bytecode      (fixed-width 8-byte register ISA, 4-way PICs, RLE spans)
         │
         ├──▶ kodra-vm ──▶ Interpreter + Smart Tier-Up / OSR ──▶ kodra-jit (3-tier Cranelift)
         │
         └──▶ kodra-wasm-aot ──▶ Standalone .wasm / Wasmtime 51 DynamicHost
```

**Core engine highlights:**
- **Compact data layout:** 8-byte NaN-boxed `Value`, cache-line-aligned 64-byte `JsObject` (6 inline slots + overflow), 96-byte hidden classes (`Shape`), and 24-byte `JsStr` storing up to **24 ASCII bytes inline with zero heap allocation** (ISO-8601 timestamps & 24-char IDs never call `malloc`).
- **Fast, bounded GC:** L1-BitSet arena mark-sweep GC with real `WeakMap` ephemeron fixpoint marking and strict JIT/Wasm safepoint guards. Reclaims **2,000,000 objects + nested arrays in 166 ms** while bounding peak arena size at **65,943 slots**.
- **3-Tier Cranelift JIT:** `fast` (`single_pass`), `mid`, and `opt` tiers with dual-entry OSR, ~10-instruction inline object slab allocation, dominator shape CSE, self-healing 2-way runtime ICs, direct register ABI (`JitFn1`/`JitCmp2Fn`) for `sort`/HOFs, 2-level closure/method inlining, and unboxed `i32`/`Float64Array` loops.
- **Native SIMD & math fast paths:** Howard Hinnant O(1) `Date` calendar, adaptive TimSort, SSE2 `JSON`/String/`RegExp` scanners, zero-copy generator chain stepper, and Crandall/Barrett 256-bit `BigInt` modular reduction.

<details>
<summary><strong>Explore the 11-crate workspace</strong></summary>

<br/>

| Crate | Responsibility |
|---|---|
| `kodra-ast` | Full ES2025/2026 AST, spans, and pre-interned `Atom(u32)` string table |
| `kodra-diag` | Zero-dependency diagnostics, UTF-16 source mapping, `KODRA_E1xxx..E7xxx` codes, `explain`, JSON v1 writer |
| `kodra-ts` | Native TypeScript stripper & `enum`/parameter-property lowerer with exact `OffsetMap` |
| `kodra-lexer` | Byte-scanning JS lexer (Unicode escapes, templates, `#private`, BigInt, parse-time RegExp validation) |
| `kodra-parser` | Recursive-descent + Pratt parser (ASI, strict early errors, ESM, classes, `async`/`await`, generators) |
| `kodra-bytecode` | Fixed-width 8-byte register bytecode ISA, fused compare-and-branch ops, 4-way PICs, disassembler |
| `kodra-vm` | NaN-boxed runtime, arena ephemeron GC, Hidden Classes, ES2025/2026 stdlib, ES Modules, sync/async generators |
| `kodra-jit` | 3-tier Cranelift JIT (`0.138.1`) with OSR, inline object slab, dominator CSE, PICs, inlining & unboxed loops |
| `kodra-wasm-aot` | JS/TS-to-WebAssembly AOT compiler (Standalone + Wasmtime 51 DynamicHost ABI) |
| `kodra-cli` | `kodra` CLI (`run`, `eval`, `check`, `test`, `wasm build`, `repl`, `disasm`, `explain`, `--json`, `--stats`) |
| `kodra-test262` | Multi-process TC39 Test262 runner (~12k tests/s, `$DONE` async, ESM, crash/timeout isolation) |

</details>

---

## Reproducing Benchmarks & Tests

```bash
# Run all 243 workspace tests (0 warnings)
cargo nextest run --release --workspace

# Run the full 20-benchmark suite against Node (V8) & Bun (JSC)
./benchmarks/bench_report.sh

# Run official TC39 Test262 suites (requires shallow clone at ~/.cache/kodra/test262)
cargo build --release --bin kodra-test262
./target/release/kodra-test262
```

---

## Roadmap

- **Convex W1 production runtime adapter:** wire `kodra-vm` + `kodra-wasm-aot` into Convex's isolate/syscall layer (`fetch`, `crypto.subtle`, `URL`, `Headers`, `ReadableStream`, deterministic `Date`/`Math.random`, Convex `db`/`storage`/`scheduler`) with full sandbox hardening.
- **Close the remaining 3 / 20 benchmarks vs V8:** push `08_regexp_log_parser`, `13_string_template_builder`, and `19_generator_stream_etl` past V8 for a clean **20 / 20** sweep.
- **ES2025/2026 completeness:** `FinalizationRegistry`, `Intl` (`DateTimeFormat`, `NumberFormat`, `Collator`), `RegExp` `v`-mode Unicode sets, and Stage 3 proposals (`using` / `await using`).

---

## License

Apache-2.0 — see [LICENSE](LICENSE).

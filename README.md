<p align="center">
  <img src="assets/logo.svg" alt="amage-kodra logo" width="116" height="116" />
</p>

<h1 align="center">amage-kodra</h1>

<p align="center">
  <strong>A from-scratch, sandbox-hardened JavaScript &amp; TypeScript engine written in Rust.</strong><br/>
  Faster than Node 26 LTS (V8 14.6) and Bun 1.4.5 &middot; ~2 ms cold startup &middot; Native TypeScript &middot; Full Web Platform &amp; Pure-Rust SubtleCrypto &middot; WebAssembly AOT.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-v0.4.4-1F2937?style=flat-square" alt="v0.4.4" />
  <img src="https://img.shields.io/badge/vs%20Node%2026%20LTS%20(V8%2014.6)-1.36%C3%97%E2%80%931.51%C3%97%20(18%2F20)-FF2E4D?style=flat-square" alt="1.36x-1.51x vs Node 26 LTS" />
  <img src="https://img.shields.io/badge/vs%20Bun%201.4.5%20(JSC)-1.05%C3%97%E2%80%931.06%C3%97%20(11%2F20)-FF7A18?style=flat-square" alt="1.05x-1.06x vs Bun 1.4.5" />
  <img src="https://img.shields.io/badge/Test262-87.93%25%20(34%2C211%2F38%2C909)-2EA043?style=flat-square" alt="Test262 87.93%" />
  <img src="https://img.shields.io/badge/license-Apache--2.0-3B82F6?style=flat-square" alt="Apache-2.0" />
</p>

<p align="center">
  <a href="#benchmarks">Benchmarks</a> &middot;
  <a href="#production-sandbox--web-platform">Sandbox &amp; Web APIs</a> &middot;
  <a href="#quick-start">Quick Start</a> &middot;
  <a href="#webassembly-aot">WebAssembly AOT</a> &middot;
  <a href="#standards-conformance-tc39-test262">Test262</a> &middot;
  <a href="#architecture">Architecture</a> &middot;
  <a href="benchmarks/RESULTS_V04.md">Full Report</a>
</p>

<br/>

<p align="center">
  <img src="assets/benchmarks.svg" alt="amage-kodra v0.4.4 benchmark summary vs Node 26 LTS and Bun 1.4.5" width="900" />
</p>

---

## Why amage-kodra?

Built by **AMAGE Systems Infrastructure (`amage-si`)** for multi-tenant serverless isolates, AI coding-agent workflows, and WebAssembly runtimes:

- **100% from scratch in Rust** — no V8, no SpiderMonkey, no JavaScriptCore, no QuickJS. An 11-crate workspace (~162k LOC, 0 circular dependencies, 0 compiler warnings, zero external crypto crates).
- **Fast from millisecond one** — smart bytecode tier-up runs short scripts in **~2 ms** with zero JIT compile tax, while hot loops and functions compile on the fly with real **On-Stack Replacement (OSR)** and a **3-tier Cranelift JIT** (`18 / 20` wins vs Node 26 LTS on VPS).
- **Hardened multi-tenant sandbox** — uncatchable cross-thread CPU interrupts (`< 10 ms` even inside JIT loops), CPU timeout excluding paused host I/O, deterministic fuel, hard heap memory caps with rescue GC, anti-ReDoS RegExp step caps, BigInt bit limits, and pluggable deterministic `HostClock` / `HostRng` / `HostFetch`.
- **Zero-config native TypeScript & full Web Platform** — run `.ts`/`.mts` directly (`< 1 ms` per 1k LOC), with WHATWG `URL`, `structuredClone`, `Headers`, `Request`, `Response`, `fetch`, `Blob`/`File`, `ReadableStream`/`WritableStream`/`TransformStream`, `AbortController`, and pure-Rust `crypto.subtle` (SHA-1..512, HMAC, AES-GCM/CBC/CTR, PBKDF2, HKDF, Ed25519).
- **Direct JS/TS-to-WebAssembly AOT** — compile JS/TS straight into `.wasm` modules as small as **103 bytes** (standalone) or **~3 µs/query** sandboxed Wasmtime 51 handlers (`StoreLimits` + `fuel` + `epoch_interruption`).

---

## Quick Start

```bash
# Build release CLI
cargo build --release --bin kodra

# Run TypeScript natively (no tsconfig, no build step)
./target/release/kodra app.ts
./target/release/kodra eval --ts "const add = (a: number, b: number): number => a + b; add(20, 22)"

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

Engineered to safely execute untrusted third-party JS/TS at server density (e.g. Convex-style queries, mutations, and HTTP actions) with **zero ambient OS/network access** and **zero overhead when unrestricted**:

| Pillar | What's Built & Verified |
|---|---|
| **CPU & Fuel Control** | Uncatchable cross-thread `InterruptHandle`, CPU `timeout_ms` with `pause_cpu_timer()`/`resume_cpu_timer()` (excluding paused DB/network I/O waits), deterministic `max_fuel`, enforced across interpreter, generators, microtasks & Cranelift JIT (2-level 4,096-iter strip-mining = 0 extra inner-loop instructions). Codes `KODRA_E8001`, `KODRA_E8002`, `KODRA_E8004`. |
| **Memory & Anti-DoS Fortress** | Hard `max_heap_bytes` cap (`KODRA_E8003`) accounting for objects, strings, arrays, `ArrayBuffer`/`TypedArray`/`SharedArrayBuffer`, `Map`/`Set`, `BigInt`, and `JSON.parse`/`JSON.stringify` DAG bombs — triggers rescue GC before OOM. Anti-ReDoS RegExp backtracking step cap (`KODRA_E8005`), BigInt bit-width cap (`KODRA_E8006`), and **1,200-program anti-crash chaos fuzzer** (0 panics in `96 ms`). |
| **Determinism & Isolation** | Pluggable `HostClock` (`fixed_now_ms`), `HostRng` (`rng_seed`), `HostFetch` (zero ambient network by default), in-memory `console.*` capture with byte cap, optional `allow_eval: false`, and `Vm::reset_for_reuse()`. |
| **Web Platform Core** | WHATWG `URL` & live-synced `URLSearchParams` (IPv6 + Punycode), `DOMException`, `atob`/`btoa`, full `structuredClone` (cycles, sparse arrays, 12 `TypedArray`s, atomic `{ transfer }` detach), `crypto.getRandomValues`/`randomUUID`, and **100% pure-Rust `crypto.subtle`** (SHA-1/256/384/512, HMAC, AES-128/192/256 GCM/CBC/CTR, PBKDF2, HKDF, Ed25519) verified **bit-for-bit against NIST/RFC vectors and Node v26.15.0**. |
| **Fetch, Streams & Wasmtime** | `AbortController`/`AbortSignal` (`any`, `abort`, `timeout`), `Headers`, `Blob`/`File`, `Request`/`Response`, `fetch()` (via `HostFetch` with CPU-timer pause), `ReadableStream`/`WritableStream`/`TransformStream` (`tee`, `pipeTo`, `pipeThrough`, `for await`), `queueMicrotask`, and `WasmSandboxedRuntime` (`StoreLimits` + `fuel` + `epoch_interruption` in Wasmtime 51). |

---

## Benchmarks

Evaluated across **20 workloads** (`01..06` Core + `07..20` Real-World JS/TS) comparing **Kodra JIT**, **Node.js `v26.15.0` Active LTS (V8 `14.6.202.34`)**, and **Bun `1.4.5` (JSC)**. Every run enforces **exact checksum parity (20/20 OK)** across all engines.

- **Execution time:** median of 5 alternating runs (in-script `performance.now()`, excluding warmup and startup).
- **Cold startup:** median of 15 alternating cold process spawns (wall clock).
- **Full raw numbers** (including Kodra Interpreter & load averages): [`benchmarks/RESULTS_V04.md`](benchmarks/RESULTS_V04.md).

### Production VPS — AMD EPYC 32 vCPU (Ubuntu 24.04 Native)

> **vs Node v26.15.0 LTS (V8 14.6):** **18 / 20 wins**, **`1.51×` overall geomean** (Core `6/6` at `1.62×` · Real-World `12/14` at **`1.47×`**)
> **vs Bun 1.4.5 (JSC):** **11 / 20 wins**, **`1.05×` overall geomean** (Core `4/6` at `1.27×` · Real-World `7/14` at `0.97×`)

| Benchmark | Node v26.15.0 (V8) | Bun 1.4.5 (JSC) | Kodra JIT | vs V8 | vs Bun |
|---|---:|---:|---:|---:|---:|
| `01_sum_loop` — 50M i32 loop | 30.54 ms | 25.31 ms | **12.66 ms** | **2.41×** | **2.00×** |
| `02_fib_recursive` — `fib(36)` | 215.97 ms | 151.83 ms | **139.07 ms** | **1.55×** | **1.09×** |
| `03_sieve_primes` — sieve up to 200k | 12.49 ms | 8.46 ms | **9.54 ms** | **1.31×** | 0.89× |
| `04_resumo_cobranca` — 20k × 25 billing | 8.19 ms | 2.29 ms | **2.98 ms** | **2.75×** | 0.77× |
| `05_convex_json_pipeline` — JSON map/filter | 12.92 ms | 13.33 ms | **10.08 ms** | **1.28×** | **1.32×** |
| `06_shapes_polymorphic` — polymorphic IC | 7.75 ms | 15.80 ms | **7.48 ms** | **1.04×** | **2.11×** |
| `07_json_large_payload` — 1.4 MB JSON | 71.55 ms | 60.17 ms | **42.63 ms** | **1.68×** | **1.41×** |
| `08_regexp_log_parser` — 18k log lines | 26.34 ms | 19.76 ms | **26.02 ms** | **1.01×** | 0.76× |
| `09_typed_array_binary` — CRC32 + `Float64Array` | 6.85 ms | 6.96 ms | **5.92 ms** | **1.16×** | **1.18×** |
| `10_async_promise_pipeline` — async/await | 7.38 ms | 2.91 ms | **3.55 ms** | **2.08×** | 0.82× |
| `11_closures_higher_order` — closures & HOFs | 19.18 ms | 10.04 ms | **13.86 ms** | **1.38×** | 0.72× |
| `12_map_set_index_join` — 50k × 10k join | 37.06 ms | 45.93 ms | 43.06 ms | 0.86× | **1.07×** |
| `13_string_template_builder` — HTML templates | 133.04 ms | 124.01 ms | 152.60 ms | 0.87× | 0.81× |
| `14_tree_ast_eval` — AST eval + GC stress | 36.30 ms | 23.26 ms | **19.34 ms** | **1.88×** | **1.20×** |
| `15_array_sort_objects` — 30k × 4 object sort | 54.83 ms | 45.60 ms | **52.51 ms** | **1.04×** | 0.87× |
| `16_bigint_crypto_math` — 256-bit `BigInt` | 34.82 ms | 12.21 ms | **11.98 ms** | **2.91×** | **1.02×** |
| `17_proxy_reactive_state` — `Proxy` + `WeakMap` | 35.70 ms | 13.05 ms | **15.26 ms** | **2.34×** | 0.86× |
| `18_date_billing_schedule` — `Date` + ISO-8601 | 34.67 ms | 14.66 ms | **11.12 ms** | **3.12×** | **1.32×** |
| `19_generator_stream_etl` — 60k generator ETL | 18.87 ms | 13.15 ms | **16.89 ms** | **1.12×** | 0.78× |
| `20_typescript_real_service.ts` — native TS | 12.07 ms | 11.06 ms | **10.78 ms** | **1.12×** | **1.03×** |

### Cold Process Startup (median of 15 runs)

| Workload | VPS Node v26 | VPS Bun 1.4.5 | VPS Kodra | VPS Speedup | Desktop Kodra | Desktop Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `eval "1+1"` (JS) | 55.66 ms | 19.13 ms | **7.86 ms** | **7.08× V8 · 2.43× Bun** | **2.17 ms** | **8.46× V8 · 1.86× Bun** |
| `run small.ts` (Native TS) | 101.54 ms | 18.44 ms | **7.40 ms** | **13.72× V8 · 2.49× Bun** | **2.32 ms** | **15.47× V8 · 6.02× Bun** |

<details>
<summary><strong>View full Desktop results — Intel Core Ultra 9 290HX Plus · 15/20 vs Node 26 LTS (1.36×), 11/20 vs Bun 1.4.5 (1.06×)</strong></summary>

<br/>

Measured on Arch Linux (WSL2), Node `v26.15.0` (V8 `14.6.202.34`), Bun `1.4.5`:
- **vs V8 (Node 26 LTS):** **15 / 20 wins**, **`1.36×` overall geomean** (Core `6/6` at `1.60×` · Real-World `9/14` at `1.27×`)
- **vs Bun 1.4.5:** **11 / 20 wins**, **`1.06×` overall geomean** (Core `5/6` at `1.44×` · Real-World `6/14` at `0.93×`)

| Benchmark | Node v26.15.0 | Bun 1.4.5 | Kodra JIT | vs V8 | vs Bun |
|---|---:|---:|---:|---:|---:|
| `01_sum_loop` | 11.20 ms | 11.35 ms | **3.94 ms** | **2.84×** | **2.88×** |
| `02_fib_recursive` | 72.98 ms | 44.85 ms | **38.77 ms** | **1.88×** | **1.16×** |
| `03_sieve_primes` | 3.78 ms | 3.77 ms | **2.77 ms** | **1.36×** | **1.36×** |
| `04_resumo_cobranca` | 2.16 ms | 0.86 ms | **1.32 ms** | **1.64×** | 0.65× |
| `05_convex_json_pipeline` | 3.57 ms | 4.27 ms | **3.12 ms** | **1.14×** | **1.37×** |
| `06_shapes_polymorphic` | 3.03 ms | 5.29 ms | **2.44 ms** | **1.24×** | **2.17×** |
| `07_json_large_payload` | 19.23 ms | 17.89 ms | **13.44 ms** | **1.43×** | **1.33×** |
| `08_regexp_log_parser` | 6.01 ms | 5.01 ms | 7.48 ms | 0.80× | 0.67× |
| `09_typed_array_binary` | 3.04 ms | 3.27 ms | **2.87 ms** | **1.06×** | **1.14×** |
| `10_async_promise_pipeline` | 1.57 ms | 1.00 ms | **0.98 ms** | **1.60×** | **1.02×** |
| `11_closures_higher_order` | 5.58 ms | 3.65 ms | **4.83 ms** | **1.16×** | 0.76× |
| `12_map_set_index_join` | 11.42 ms | 16.82 ms | 13.26 ms | 0.86× | **1.27×** |
| `13_string_template_builder` | 33.98 ms | 30.98 ms | 36.24 ms | 0.94× | 0.85× |
| `14_tree_ast_eval` | 11.88 ms | 6.54 ms | **8.18 ms** | **1.45×** | 0.80× |
| `15_array_sort_objects` | 20.45 ms | 18.69 ms | 26.87 ms | 0.76× | 0.70× |
| `16_bigint_crypto_math` | 8.46 ms | 3.21 ms | **3.67 ms** | **2.31×** | 0.87× |
| `17_proxy_reactive_state` | 8.03 ms | 3.26 ms | **3.12 ms** | **2.57×** | **1.04×** |
| `18_date_billing_schedule` | 10.12 ms | 5.49 ms | **3.77 ms** | **2.68×** | **1.46×** |
| `19_generator_stream_etl` | 8.11 ms | 4.89 ms | **7.18 ms** | **1.13×** | 0.68× |
| `20_typescript_real_service.ts` | 3.27 ms | 3.68 ms | 4.14 ms | 0.79× | 0.89× |

</details>

---

## WebAssembly AOT

`kodra-wasm-aot` compiles JS/TS directly to `.wasm` in two modes: **Standalone** (zero imports) and **DynamicHost** / **`WasmSandboxedRuntime`** (Wasmtime 51 host ABI with `StoreLimits`, `fuel`, `epoch_interruption`, and `SandboxConfig` propagation):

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
| Core ES2025 Language & Built-ins | 18 | **30,405 / 34,362** | **88.48%** | 2.95 s (`11,648 tests/s`) |
| ES2025/2026 Pillars (`TypedArray`, `BigInt`, `Proxy`, `Weak*`, ESM) | 13 | **3,806 / 4,547** | **83.70%** | 0.74 s (`6,127 tests/s`) |
| **Total Official TC39 Test262** | **31** | **34,211 / 38,909** | **87.93%** | **3.69 s** |

- Async (`$DONE`) conformance: **4,927 / 5,234 (`94.13%`)**.
- Workspace test suite (`cargo nextest run --release --workspace`): **291 / 291 PASS** in **0.63 s** (V8 parity, GC stress, JIT PIC/OSR/inlining, sandbox CPU/fuel/JIT interrupt, memory fortress & 1,200-program chaos fuzz, NIST/RFC/Node-v26 Web Crypto parity, Fetch/Streams/Abort, TypedArray, BigInt, Proxy/Weak*, ES Modules, Wasmtime 51 AOT & sandbox).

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
         ├──▶ kodra-vm ──▶ Sandbox + Web Platform + Interpreter/OSR ──▶ kodra-jit (3-tier Cranelift)
         │
         └──▶ kodra-wasm-aot ──▶ Standalone .wasm / Wasmtime 51 WasmSandboxedRuntime
```

**Core engine highlights:**
- **Compact data layout:** 8-byte NaN-boxed `Value`, cache-line-aligned 64-byte `JsObject` (6 inline slots + overflow), 96-byte hidden classes (`Shape`), and 24-byte `JsStr` storing up to **24 ASCII bytes inline with zero heap allocation** (ISO-8601 timestamps & 24-char IDs never call `malloc`).
- **Fast, bounded GC & sandbox:** L1-BitSet arena mark-sweep GC with real `WeakMap` ephemeron fixpoint marking, exact post-GC byte reconciliation under `max_heap_bytes`, and strict JIT/Wasm safepoint guards. Reclaims **2,000,000 objects + nested arrays in 166 ms** while bounding peak arena size at **65,943 slots**.
- **3-Tier Cranelift JIT:** `fast` (`single_pass`), `mid`, and `opt` tiers with dual-entry OSR, ~10-instruction inline object slab allocation, 2-level strip-mined interrupt guards, dominator shape CSE, self-healing 2-way runtime ICs, direct register ABI (`JitFn1`/`JitCmp2Fn`) for `sort`/HOFs, 2-level closure/method inlining, and unboxed `i32`/`Float64Array` loops.
- **Pure-Rust SIMD, math & Web Platform:** Howard Hinnant O(1) `Date` calendar, adaptive TimSort, SSE2 `JSON`/String/`RegExp` scanners, zero-copy generator chain stepper, Crandall/Barrett 256-bit `BigInt` modular reduction, lazy Web Platform (`URL`, `structuredClone`, `Fetch`, `Streams`, `AbortController`), and pure-Rust `SubtleCrypto` + `Ed25519`.

<details>
<summary><strong>Explore the 11-crate workspace (~162k LOC)</strong></summary>

<br/>

| Crate | Responsibility |
|---|---|
| `kodra-ast` | Full ES2025/2026 AST, spans, and pre-interned `Atom(u32)` string table |
| `kodra-diag` | Zero-dependency diagnostics, UTF-16 source mapping, `KODRA_E1xxx..E8xxx` codes, `explain`, JSON v1 writer |
| `kodra-ts` | Native TypeScript stripper & `enum`/parameter-property lowerer with exact `OffsetMap` |
| `kodra-lexer` | Byte-scanning JS lexer (Unicode escapes, templates, `#private`, BigInt, parse-time RegExp validation) |
| `kodra-parser` | Recursive-descent + Pratt parser (ASI, strict early errors, ESM, classes, `async`/`await`, generators) |
| `kodra-bytecode` | Fixed-width 8-byte register bytecode ISA, fused compare-and-branch ops, 4-way PICs, disassembler |
| `kodra-vm` | NaN-boxed runtime, arena ephemeron GC, Hidden Classes, multi-tenant Sandbox, ES2025/2026 stdlib, pure-Rust Web Platform (`URL`/`SubtleCrypto`/`Fetch`/`Streams`), ES Modules, sync/async generators |
| `kodra-jit` | 3-tier Cranelift JIT (`0.138.1`) with OSR, strip-mined interrupt guards, inline object slab, dominator CSE, PICs, inlining & unboxed loops |
| `kodra-wasm-aot` | JS/TS-to-WebAssembly AOT compiler (Standalone + Wasmtime 51 `WasmSandboxedRuntime`) |
| `kodra-cli` | `kodra` CLI (`run`, `eval`, `check`, `test`, `wasm build`, `repl`, `disasm`, `explain`, `--sandbox`, `--timeout-ms`, `--max-fuel`, `--max-heap-mb`, `--json`, `--stats`) |
| `kodra-test262` | Multi-process TC39 Test262 runner (~12k tests/s, `$DONE` async, ESM, crash/timeout isolation) |

</details>

---

## Reproducing Benchmarks & Tests

```bash
# Run all 291 workspace tests (0 warnings)
cargo nextest run --release --workspace

# Run the full 20-benchmark suite against Node (V8) & Bun (JSC)
./benchmarks/bench_report.sh

# Run official TC39 Test262 suites (requires shallow clone at ~/.cache/kodra/test262)
cargo build --release --bin kodra-test262
./target/release/kodra-test262
```

---

## Roadmap

- **Convex W1 / K1 production runtime integration:** plug `kodra-vm` + `kodra-wasm-aot` directly into Convex's isolate/syscall layer (`db`, `storage`, `scheduler`, `fetch`) and validate against the Convex runtime test suite.
- **Close the final 2 / 20 benchmarks vs Node 26 (V8 14.6):** push `12_map_set_index_join` and `13_string_template_builder` past V8 for a clean **20 / 20** sweep.
- **ES2025/2026 completeness:** `FinalizationRegistry`, `Intl` (`DateTimeFormat`, `NumberFormat`, `Collator`), `RegExp` `v`-mode Unicode sets, and Stage 3 proposals (`using` / `await using`).

---

## License

Apache-2.0 — see [LICENSE](LICENSE).

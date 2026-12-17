<p align="center">
  <img src="assets/logo.svg" alt="amage-kodra logo" width="116" height="116" />
</p>

<h1 align="center">amage-kodra</h1>

<p align="center">
  <strong>A from-scratch, sandbox-hardened JavaScript &amp; TypeScript engine written in Rust.</strong><br/>
  Faster than Node 26 LTS (V8 14.6) and Bun 1.4.5 &middot; ~2 ms cold startup &middot; Native TypeScript &middot; Audited RustCrypto Web Crypto &middot; Pure-Rust ECMA-402 Intl &middot; WebAssembly AOT.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-v0.5.0-1F2937?style=flat-square" alt="v0.5.0" />
  <img src="https://img.shields.io/badge/vs%20Node%2026%20LTS%20(V8%2014.6)-1.46%C3%97%E2%80%931.50%C3%97%20(18%2F20)-FF2E4D?style=flat-square" alt="1.46x-1.50x vs Node 26 LTS" />
  <img src="https://img.shields.io/badge/vs%20Bun%201.4.5%20(JSC)-1.03%C3%97%E2%80%931.12%C3%97%20(11%2F20)-FF7A18?style=flat-square" alt="1.03x-1.12x vs Bun 1.4.5" />
  <img src="https://img.shields.io/badge/Test262-97.90%25%20(38%2C093%2F38%2C909)-2EA043?style=flat-square" alt="Test262 97.90%" />
  <img src="https://img.shields.io/badge/Real--World%20npm%20Libs-6%2F6%20Parity%20OK-0EA5E9?style=flat-square" alt="6/6 Real-World npm Libs Parity OK" />
  <img src="https://img.shields.io/badge/license-Apache--2.0-3B82F6?style=flat-square" alt="Apache-2.0" />
</p>

<p align="center">
  <a href="#benchmarks">Benchmarks</a> &middot;
  <a href="#real-world-npm-libraries--steady-state-proof">Real-World Proof</a> &middot;
  <a href="#production-sandbox--web-platform">Sandbox &amp; Web APIs</a> &middot;
  <a href="#quick-start">Quick Start</a> &middot;
  <a href="#webassembly-aot">WebAssembly AOT</a> &middot;
  <a href="#standards-conformance-tc39-test262">Test262</a> &middot;
  <a href="#architecture">Architecture</a> &middot;
  <a href="benchmarks/RESULTS_V05.md">Full Report</a>
</p>

<br/>

<p align="center">
  <img src="assets/benchmarks.svg" alt="amage-kodra benchmark snapshot vs Node 26 LTS and Bun 1.4.5" width="900" />
</p>

---

## Why amage-kodra?

Built by **AMAGE Systems Infrastructure (`amage-si`)** for multi-tenant serverless isolates, AI coding-agent workflows, and WebAssembly runtimes:

- **100% from scratch in Rust** — no V8, no SpiderMonkey, no JavaScriptCore, no QuickJS. An 11-crate workspace (~190k LOC, 0 circular dependencies, 0 compiler warnings, 325/325 tests green).
- **97.90% Official TC39 Test262 conformance** — **38,093 / 38,909** across 31 ES2025/2026 suites (**7 suites at 100.00%**, `RegExp` **99.26%**, **0 skipped, 0 timeouts, 0 panics, 0 crashes**), plus **860 / 1,033** on `intl402` with pure-Rust `Intl` (`DateTimeFormat`, `NumberFormat`, `Collator`, `PluralRules`, `RelativeTimeFormat`, `ListFormat`, `Locale`), `FinalizationRegistry`, `using`/`await using`, and ES2026 Immutable `ArrayBuffer`.
- **Fast from millisecond one** — runs short scripts in **~2.1 ms** cold startup (**17×** faster than Node 26 on TypeScript), while hot loops tier up with real **On-Stack Replacement (OSR)**, **transient GC-safepoint OSR-exits**, and a **3-tier Cranelift JIT** (**1.46×–1.50×** geomean vs Node 26 LTS, **1.03×–1.12×** vs Bun 1.4.5).
- **Hardened multi-tenant sandbox & audited Web Crypto** — uncatchable cross-thread CPU interrupts (`< 10 ms` even inside JIT loops), CPU timeout excluding paused host I/O, deterministic fuel, hard heap caps with rescue GC, anti-ReDoS step caps, and audited constant-time hardware-accelerated RustCrypto `crypto.subtle` (`aes-gcm`, `cbc`, `ctr`, `sha1/2`, `hmac`, `pbkdf2`, `hkdf`, `ed25519-dalek`, `zeroize` `ZeroizeOnDrop` — **up to 9.16× faster than Node 26 OpenSSL**).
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
| **Memory & Anti-DoS Fortress** | Hard `max_heap_bytes` cap (`KODRA_E8003`) accounting for objects, strings, arrays, `ArrayBuffer`/`TypedArray`/`SharedArrayBuffer`, `Map`/`Set`, `BigInt`, and `JSON.parse`/`JSON.stringify` DAG bombs — triggers rescue GC before OOM. Transient JIT GC-safepoint OSR-exit keeps sustained loops bounded (`62k` objects instead of multi-GB growth), ephemeron `WeakMap`/`FinalizationRegistry`/`heap.accessors` GC sweep, anti-ReDoS step cap (`KODRA_E8005`), BigInt bit cap (`KODRA_E8006`), and **1,200-program chaos fuzzer** (0 panics). |
| **Audited Constant-Time Web Crypto** | `crypto.getRandomValues`, `crypto.randomUUID`, and **`crypto.subtle`** backed by audited constant-time hardware-accelerated RustCrypto crates (`aes-gcm`, `aes`, `cbc`, `ctr`, `sha1`, `sha2`, `hmac`, `pbkdf2`, `hkdf`, `ghash`, `ed25519-dalek`, `subtle`, `zeroize` `ZeroizeOnDrop`), custom branchless PKCS#7 padding, non-96-bit GCM IVs + all 7 `tagLength`s — verified **bit-for-bit against NIST/RFC vectors and Node v26.15.0** (**10/10 wins vs Node OpenSSL**). |
| **Web Platform & Pure-Rust `Intl`** | WHATWG `URL` & `URLSearchParams` (IPv6 + Punycode), `DOMException`, `atob`/`btoa`, `structuredClone` (`{ transfer }` detach), `AbortController`/`AbortSignal`, `Headers`, `Blob`/`File`, `Request`/`Response`/`fetch` via `HostFetch`, `ReadableStream`/`WritableStream`/`TransformStream`, `queueMicrotask`, and zero-dep ECMA-402 **`Intl`** (`DateTimeFormat`, `NumberFormat`, `Collator`, `PluralRules`, `RelativeTimeFormat`, `ListFormat`, `Locale` — 100% live parity vs Node v26 across 60+ outputs). |
| **Wasmtime 51 Sandbox** | `WasmSandboxedRuntime` (`StoreLimits` + `fuel` + `epoch_interruption`) propagating `SandboxConfig` into compiled `.wasm` handlers. |

---

## Benchmarks

Evaluated across **20 workloads** (`01..06` Core + `07..20` Real-World JS/TS) comparing **Kodra JIT v0.5.0**, **Node.js `v26.15.0` Active LTS (V8 `14.6.202.34`)**, and **Bun `1.4.5` (JSC)**. Every run enforces **exact checksum parity (20/20 OK)**.

- **Full raw numbers** (including Kodra Interpreter & load averages): [`benchmarks/RESULTS_V05.md`](benchmarks/RESULTS_V05.md).

### Production VPS — AMD EPYC 32 vCPU (Ubuntu 24.04 Native)

> **vs Node v26.15.0 LTS (V8 14.6):** **18 / 20 wins**, **`1.50×` overall geomean** (Core `6/6` at `1.51×` · Real-World `12/14` at **`1.50×`**)
> **vs Bun 1.4.5 (JSC):** **11 / 20 wins**, **`1.03×` overall geomean** (Core `4/6` at `1.15×` · Real-World `7/14` at `0.98×`)

| Benchmark | Node v26.15.0 (V8) | Bun 1.4.5 (JSC) | Kodra JIT | vs V8 | vs Bun |
|---|---:|---:|---:|---:|---:|
| `01_sum_loop` — 50M i32 loop | 30.82 ms | 25.55 ms | **18.50 ms** | **1.67×** | **1.38×** |
| `02_fib_recursive` — `fib(36)` | 222.15 ms | 152.30 ms | **132.46 ms** | **1.68×** | **1.15×** |
| `03_sieve_primes` — sieve up to 200k | 13.77 ms | 9.08 ms | **12.87 ms** | **1.07×** | 0.71× |
| `04_resumo_cobranca` — 20k × 25 billing | 7.02 ms | 2.52 ms | **3.50 ms** | **2.01×** | 0.72× |
| `05_convex_json_pipeline` — JSON map/filter | 14.72 ms | 12.73 ms | **8.02 ms** | **1.84×** | **1.59×** |
| `06_shapes_polymorphic` — polymorphic IC | 9.45 ms | 15.54 ms | **8.67 ms** | **1.09×** | **1.79×** |
| `07_json_large_payload` — 1.4 MB JSON | 72.51 ms | 73.26 ms | **49.41 ms** | **1.47×** | **1.48×** |
| `08_regexp_log_parser` — 18k log lines | 27.79 ms | 21.08 ms | 32.28 ms | 0.86× | 0.65× |
| `09_typed_array_binary` — CRC32 + `Float64Array` | 7.82 ms | 6.91 ms | **6.18 ms** | **1.27×** | **1.12×** |
| `10_async_promise_pipeline` — async/await | 8.91 ms | 3.59 ms | **4.52 ms** | **1.97×** | 0.79× |
| `11_closures_higher_order` — closures & HOFs | 20.69 ms | 9.98 ms | **12.82 ms** | **1.61×** | 0.78× |
| `12_map_set_index_join` — 50k × 10k join | 36.99 ms | 45.67 ms | **26.76 ms** | **1.38×** | **1.71×** |
| `13_string_template_builder` — HTML templates | 121.24 ms | 113.46 ms | **104.07 ms** | **1.16×** | **1.09×** |
| `14_tree_ast_eval` — AST eval + GC stress | 31.21 ms | 17.50 ms | **21.57 ms** | **1.45×** | 0.81× |
| `15_array_sort_objects` — 30k × 4 object sort | 55.06 ms | 46.10 ms | **50.39 ms** | **1.09×** | 0.91× |
| `16_bigint_crypto_math` — 256-bit `BigInt` | 26.37 ms | 11.09 ms | **9.98 ms** | **2.64×** | **1.11×** |
| `17_proxy_reactive_state` — `Proxy` + `WeakMap` | 34.56 ms | 12.99 ms | **14.66 ms** | **2.36×** | 0.89× |
| `18_date_billing_schedule` — `Date` + ISO-8601 | 39.00 ms | 16.25 ms | **14.68 ms** | **2.66×** | **1.11×** |
| `19_generator_stream_etl` — 60k generator ETL | 20.48 ms | 13.36 ms | 20.74 ms | 0.99× | 0.64× |
| `20_typescript_real_service.ts` — native TS | 16.81 ms | 13.65 ms | **12.31 ms** | **1.37×** | **1.11×** |

### Cold Process Startup (median of 15 runs)

| Workload | VPS Node v26 | VPS Bun 1.4.5 | VPS Kodra | VPS Speedup | Desktop Kodra | Desktop Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `eval "1+1"` (JS) | 56.30 ms | 22.11 ms | **8.49 ms** | **6.63× V8 · 2.60× Bun** | **2.09 ms** | **8.82× V8 · 1.95× Bun** |
| `run small.ts` (Native TS) | 107.07 ms | 20.68 ms | **8.55 ms** | **12.52× V8 · 2.42× Bun** | **2.15 ms** | **17.07× V8 · 6.71× Bun** |

<details>
<summary><strong>View full Desktop results — Intel Core Ultra 9 290HX Plus · 16/20 vs Node 26 LTS (1.46×), 11/20 vs Bun 1.4.5 (1.12×, Real-World 1.02×)</strong></summary>

<br/>

Measured on Arch Linux (WSL2), Node `v26.15.0` (V8 `14.6.202.34`), Bun `1.4.5`:
- **vs V8 (Node 26 LTS):** **16 / 20 wins**, **`1.46×` overall geomean** (Core `5/6` at `1.59×` · Real-World `11/14` at `1.41×`)
- **vs Bun 1.4.5:** **11 / 20 wins**, **`1.12×` overall geomean** (Core `5/6` at `1.38×` · Real-World `6/14` at **`1.02×`**)

| Benchmark | Node v26.15.0 | Bun 1.4.5 | Kodra JIT | vs V8 | vs Bun |
|---|---:|---:|---:|---:|---:|
| `01_sum_loop` | 11.99 ms | 11.65 ms | **4.08 ms** | **2.94×** | **2.86×** |
| `02_fib_recursive` | 78.98 ms | 48.96 ms | **42.33 ms** | **1.87×** | **1.16×** |
| `03_sieve_primes` | 4.49 ms | 4.23 ms | **4.02 ms** | **1.12×** | **1.05×** |
| `04_resumo_cobranca` | 2.73 ms | 0.88 ms | **1.33 ms** | **2.05×** | 0.66× |
| `05_convex_json_pipeline` | 3.85 ms | 4.54 ms | **2.80 ms** | **1.38×** | **1.62×** |
| `06_shapes_polymorphic` | 2.66 ms | 5.42 ms | 2.88 ms | 0.92× | **1.88×** |
| `07_json_large_payload` | 22.06 ms | 20.19 ms | **16.78 ms** | **1.31×** | **1.20×** |
| `08_regexp_log_parser` | 7.60 ms | 5.72 ms | 9.43 ms | 0.81× | 0.61× |
| `09_typed_array_binary` | 3.27 ms | 3.64 ms | **3.11 ms** | **1.05×** | **1.17×** |
| `10_async_promise_pipeline` | 1.76 ms | 1.10 ms | **1.02 ms** | **1.73×** | **1.08×** |
| `11_closures_higher_order` | 7.08 ms | 4.03 ms | **4.88 ms** | **1.45×** | 0.83× |
| `12_map_set_index_join` | 13.05 ms | 20.39 ms | **8.02 ms** | **1.63×** | **2.54×** |
| `13_string_template_builder` | 43.80 ms | 39.98 ms | **33.43 ms** | **1.31×** | **1.20×** |
| `14_tree_ast_eval` | 14.24 ms | 8.28 ms | **8.86 ms** | **1.61×** | 0.93× |
| `15_array_sort_objects` | 22.82 ms | 20.61 ms | 27.27 ms | 0.84× | 0.76× |
| `16_bigint_crypto_math` | 9.03 ms | 3.88 ms | **4.00 ms** | **2.26×** | 0.97× |
| `17_proxy_reactive_state` | 9.01 ms | 3.37 ms | **3.40 ms** | **2.65×** | 0.99× |
| `18_date_billing_schedule` | 10.79 ms | 5.60 ms | **4.37 ms** | **2.47×** | **1.28×** |
| `19_generator_stream_etl` | 7.92 ms | 4.57 ms | **6.23 ms** | **1.27×** | 0.73× |
| `20_typescript_real_service.ts` | 3.44 ms | 3.86 ms | 4.06 ms | 0.85× | 0.95× |

</details>

---

## Real-World npm Libraries & Steady-State Proof

Beyond internal benchmarks, `amage-kodra` is tested against **6 unmodified upstream npm libraries** (`R1..R6`) and **6 sustained 1s–4s workloads** (`L1..L6`) where V8 TurboFan and JSC FTL reach full tier-up. Full honest report: [`benchmarks/RESULTS_REALWORLD.md`](benchmarks/RESULTS_REALWORLD.md).

- **Parity (`./benchmarks/bench_realworld.sh --strict-parity`)**: **12 / 12 OK** (100% bit-for-bit checksum match with Node v26.15.0 & Bun 1.4.5 across `zod@4.6.7`, `marked@18.4.2`, `acorn@8.19.2`, `superjson@2.2.7`, `jose@6.3.1`, `yaml@2.9.1`, and `L1..L6`).
- **Steady-state & real-lib wins**: `L6_crypto_jwt_verify` (**`9.16×`** vs Node / **`7.70×`** vs Bun), `R5_jose_jwt_webcrypto` (**`2.96×`** vs Node / **`2.04×`** vs Bun), `L2_relational_join_stream` (**`1.01×`** vs Node / **`1.24×`** vs Bun), `L1_json_http_service` (**`0.98×`** tie vs V8 TurboFan over 2s).
- **Honest gap on large polymorphic OO bundles**: `zod`, `marked`, `acorn`, `superjson`, and `yaml` pass with 100% parity at `0.05×–0.19×` of V8/JSC — our main v0.6 JIT optimization target (cross-function speculative inlining & polymorphic call ICs).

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

Evaluated against upstream `tc39/test262` with **JIT enabled**, **`0` skipped**, **`0` timeouts**, **`0` crashes**, and **`0` panics**:

| Test Set | Suites | Passed / Total | Pass Rate | Wall Time |
|---|---:|---:|---:|---:|
| Core ES2025/2026 Language & Built-ins | 18 | **33,592 / 34,362** | **97.76%** | 7.90 s |
| ES2025/2026 Pillars (`TypedArray`, `BigInt`, `Proxy`, `Weak*`, ESM) | 13 | **4,501 / 4,547** | **98.99%** | 1.19 s |
| **Total Official TC39 Test262 (31 ES Suites)** | **31** | **38,093 / 38,909** | **97.90%** | **9.09 s** |
| Pure-Rust ECMA-402 `intl402` (8 Suites) | 8 | **860 / 1,033** | **83.25%** (`89.4%` ex-Temporal) | 0.20 s |

- Async (`$DONE`) conformance: **5,178 / 5,234 (`98.93%`)**.
- **7 suites at `100.00%`**: `Boolean`, `Math`, `ArrayBuffer`, `SharedArrayBuffer`, `DataView`, `Uint8Array`, `Reflect`.
- Workspace test suite (`cargo nextest run --release --workspace`): **325 / 325 PASS** in **0.66 s** (**0 compiler warnings**).

<details>
<summary><strong>View per-suite breakdown (all 39 TC39 Test262 suites)</strong></summary>

<br/>

#### 18 Core Suites (`33,592 / 34,362` = `97.76%`)

| Suite | Evaluated | Passed | Failed | Pass % |
|---|---:|---:|---:|---:|
| `built-ins/Boolean` | 51 | 51 | 0 | **100.00%** |
| `built-ins/Math` | 327 | 327 | 0 | **100.00%** |
| `built-ins/Promise` | 732 | 731 | 1 | **99.86%** |
| `language/literals` | 536 | 535 | 1 | **99.81%** |
| `built-ins/RegExp` | 1,883 | 1,869 | 14 | **99.26%** |
| `built-ins/Set` | 383 | 380 | 3 | **99.22%** |
| `built-ins/Object` | 3,411 | 3,383 | 28 | **99.18%** |
| `built-ins/Number` | 340 | 337 | 3 | **99.12%** |
| `built-ins/String` | 1,223 | 1,212 | 11 | **99.10%** |
| `built-ins/Date` | 610 | 602 | 8 | **98.69%** |
| `built-ins/Map` | 204 | 200 | 4 | **98.04%** |
| `language/expressions` | 11,240 | 10,984 | 256 | **97.72%** |
| `built-ins/Function` | 509 | 497 | 12 | **97.64%** |
| `language/statements` | 9,452 | 9,185 | 267 | **97.18%** |
| `built-ins/Error` | 93 | 89 | 4 | **95.70%** |
| `language/types` | 113 | 108 | 5 | **95.58%** |
| `built-ins/Array` | 3,089 | 2,947 | 142 | **95.40%** |
| `built-ins/JSON` | 166 | 155 | 11 | **93.37%** |

#### 13 ES2025/2026 Pillar Suites (`4,501 / 4,547` = `98.99%`)

| Suite | Evaluated | Passed | Failed | Pass % |
|---|---:|---:|---:|---:|
| `built-ins/ArrayBuffer` | 221 | 221 | 0 | **100.00%** |
| `built-ins/DataView` | 560 | 560 | 0 | **100.00%** |
| `built-ins/Reflect` | 153 | 153 | 0 | **100.00%** |
| `built-ins/SharedArrayBuffer` | 104 | 104 | 0 | **100.00%** |
| `built-ins/Uint8Array` (ES2025 Base64/Hex) | 70 | 70 | 0 | **100.00%** |
| `built-ins/TypedArray` | 1,453 | 1,448 | 5 | **99.66%** |
| `built-ins/WeakMap` | 141 | 140 | 1 | **99.29%** |
| `built-ins/TypedArrayConstructors` | 744 | 737 | 7 | **99.06%** |
| `built-ins/WeakSet` | 85 | 84 | 1 | **98.82%** |
| `built-ins/BigInt` | 77 | 76 | 1 | **98.70%** |
| `language/module-code` | 599 | 580 | 19 | **96.83%** |
| `built-ins/WeakRef` | 29 | 28 | 1 | **96.55%** |
| `built-ins/Proxy` | 311 | 300 | 11 | **96.46%** |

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
    kodra-ts          (zero-dependency TS type erasure & enum lowering, <1 ms / 1k LOC)
         │
         ▼
  lexer + parser      (ES2025/2026 AST, strict early errors, source-mapped diagnostics)
         │
         ▼
  kodra-bytecode      (fixed-width 8-byte register ISA, 4-way PICs, RLE spans)
         │
         ├──▶ kodra-vm ──▶ Sandbox + Web Platform + Intl + Interpreter/OSR ──▶ kodra-jit (3-tier Cranelift)
         │
         └──▶ kodra-wasm-aot ──▶ Standalone .wasm / Wasmtime 51 WasmSandboxedRuntime
```

**Core engine highlights:**
- **Compact data layout:** 8-byte NaN-boxed `Value`, cache-line-aligned 64-byte `JsObject` (6 inline slots + overflow), 96-byte hidden classes (`Shape`), and 24-byte `JsStr` storing up to **24 ASCII bytes inline with zero heap allocation**.
- **Fast, bounded GC & sandbox:** L1-BitSet arena mark-sweep GC with real `WeakMap` / `FinalizationRegistry` / `heap.accessors` ephemeron fixpoint marking, transient JIT GC-safepoint OSR-exit for sustained loops, exact post-GC byte reconciliation under `max_heap_bytes`, and strict JIT/Wasm safepoint guards.
- **3-Tier Cranelift JIT:** `fast` (`single_pass`), `mid`, and `opt` tiers with dual-entry OSR, ~10-instruction inline object slab allocation, 2-level strip-mined interrupt guards, dominator shape CSE, self-healing 2-way runtime ICs, direct register ABI (`JitFn1`/`JitCmp2Fn`), `Map`/`Set`/`String`/`Array`/`charCodeAt` JIT fast paths, and 4×-unrolled unboxed `i32`/`Float64Array`/`TypedArray` loops.
- **Audited Crypto, Unicode 17 RegExp & Pure-Rust `Intl`:** Constant-time hardware-accelerated RustCrypto `crypto.subtle` (`ZeroizeOnDrop`), zero-dep 47 KB Unicode 17.0.0 tables + ES2024 `v`-flag set algebra + backward lookbehind (`99.26%` Test262), and zero-dep ECMA-402 `Intl` (`17` boot objects).

---

## Reproducing Benchmarks & Tests

```bash
# Run all 325 workspace tests (0 warnings)
cargo nextest run --release --workspace

# Run the 20-benchmark suite against Node (V8) & Bun (JSC)
./benchmarks/bench_report.sh

# Run the 6 unmodified npm libraries + 6 sustained 1s-4s steady-state benchmarks
./benchmarks/bench_realworld.sh --strict-parity

# Run official TC39 Test262 suites (requires shallow clone at ~/.cache/kodra/test262)
cargo build --release --bin kodra-test262
./target/release/kodra-test262
```

---

## Roadmap

- **Convex W1 / K1 production runtime integration (`amage/c15-base-nova`):** plug `kodra-vm` + `kodra-wasm-aot` directly into Convex's isolate/syscall layer (`db`, `storage`, `scheduler`, `fetch`) and validate against the Convex runtime test suite.
- **v0.6 Polymorphic OO JIT tier:** cross-function speculative inlining and polymorphic method-call ICs to lift large unmodified npm bundles (`zod`, `marked`, `acorn`, `superjson`, `yaml`) toward V8/JSC parity.
- **Close remaining edge cases:** `Temporal` (TC39 Stage 3/4), UTF-16 lone-surrogate RegExp preservation, and `08_regexp_log_parser` JIT loop compilation for a clean **20/20** VPS sweep.

---

## License

Apache-2.0 — see [LICENSE](LICENSE).

<p align="center">
  <img src="assets/logo.svg" alt="amage-kodra logo" width="116" height="116" />
</p>

<h1 align="center">amage-kodra</h1>

<p align="center">
  <strong>A from-scratch, sandbox-hardened JavaScript &amp; TypeScript engine written in Rust.</strong><br/>
  Deegen-style x86-64 Baseline JIT + Cranelift Tier-2 &middot; RE# SIMD RegExp &middot; Typed TypeScript &middot; Audited RustCrypto &middot; Pure-Rust Intl &middot; WebAssembly AOT.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-v0.6.0-1F2937?style=flat-square" alt="v0.6.0" />
  <img src="https://img.shields.io/badge/vs%20Node%2026%20LTS%20(V8%2014.6)-1.48%C3%97%E2%80%931.65%C3%97%20(19%2F20)-FF2E4D?style=flat-square" alt="1.48x-1.65x vs Node 26 LTS" />
  <img src="https://img.shields.io/badge/vs%20Bun%201.4.5%20(JSC)-1.12%C3%97%E2%80%931.19%C3%97%20(12%2F20)-FF7A18?style=flat-square" alt="1.12x-1.19x vs Bun 1.4.5" />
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
  <a href="benchmarks/RESULTS_V06.md">Full Report</a>
</p>

<br/>

<p align="center">
  <img src="assets/benchmarks.svg" alt="amage-kodra v0.6.0 benchmark snapshot vs Node 26 LTS and Bun 1.4.5" width="900" />
</p>

---

## Why amage-kodra?

Built by **AMAGE Systems Infrastructure (`amage-si`)** for multi-tenant serverless isolates, AI coding-agent workflows, and WebAssembly runtimes:

- **100% from scratch in Rust** — no V8, no SpiderMonkey, no JavaScriptCore, no QuickJS. A 12-crate workspace (~216k LOC, 0 circular dependencies, 0 compiler warnings, **380/380 tests green**).
- **2-Tier Native JIT: Deegen-style x86-64 Baseline + Cranelift Tier-2 Optimizer** — compiles cold JS/TS functions in **7–22 µs** with full opcode coverage (`try/catch`, `...rest`, spreads, classes) and a **cache-line-packed 4-way 56-byte `PropIcCell`**, then promotes hot paths to Cranelift Tier-2 with **2-level `CallSiteFeedback` cross-function inlining**, **Escape Analysis + Scalar Replacement (SROA)**, **GC-sound 3-way string-key `GetElem` ICs**, and **guarded unboxed TypeScript numeric kernels**.
- **RE# Linear Symbolic-Derivative DFA + SIMD RegExp & Radix Sort** — `O(n)` derivative RegExp matching with lookaheads/ASCII lookbehinds + SSE2/AVX2 `pshufb` prefilters + heap-direct `CompiledRegex` cache, plus stable pure-comparator **LSD radix `Array.prototype.sort`** (**7.98× faster than Node 26 / 6.65× faster than Bun** on VPS).
- **97.90% Official TC39 Test262 conformance** — **38,093 / 38,909** across 31 ES2025/2026 suites (**7 suites at 100.00%**, `RegExp` **99.26%**, **0 skipped, 0 timeouts, 0 panics, 0 crashes**), plus **860 / 1,033** on `intl402` with pure-Rust `Intl`, `FinalizationRegistry`, `using`/`await using`, and ES2026 Immutable `ArrayBuffer`.
- **Fast from millisecond one & built-in profiler** — **~2.0 ms** cold startup (**15.9×** faster than Node 26 on TypeScript), **19/20 wins (`1.65×` geomean)** vs Node 26 LTS and **`1.12×–1.19×` geomean** vs Bun 1.4.5, plus **`kodra profile <file>`** for instant phase/tier/IC/GC diagnostics (human table + strict `--json`).
- **Hardened multi-tenant sandbox, audited Web Crypto & Wasm AOT** — uncatchable cross-thread CPU interrupts (`< 10 ms` even inside JIT loops), hard heap caps with rescue GC, audited constant-time RustCrypto `crypto.subtle` (**up to 7.44× faster than Node 26 OpenSSL**), and direct JS/TS-to-WebAssembly AOT (`103 B` standalone or `~3 µs/query` sandboxed Wasmtime 51 handlers).

---

## Quick Start

```bash
# Build release CLI
cargo build --release --bin kodra

# Run TypeScript natively (single-pass type erasure + TypeHints feeding Tier-2 JIT)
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

Engineered to safely execute untrusted third-party JS/TS at server density (e.g. Convex-style queries, mutations, and HTTP actions) with **zero ambient OS/network access** and **zero overhead when unrestricted**:

| Pillar | What's Built & Verified |
|---|---|
| **CPU & Fuel Control** | Uncatchable cross-thread `InterruptHandle`, CPU `timeout_ms` with `pause_cpu_timer()`/`resume_cpu_timer()` (excluding paused DB/network I/O waits), deterministic `max_fuel`, enforced across interpreter, generators, microtasks, Tier-1 Baseline & Tier-2 Cranelift JIT (2-level 4,096-iter strip-mining = 0 extra inner-loop instructions). Codes `KODRA_E8001`, `KODRA_E8002`, `KODRA_E8004`. |
| **Memory & Anti-DoS Fortress** | Hard `max_heap_bytes` cap (`KODRA_E8003`) accounting for objects, strings, arrays, `ArrayBuffer`/`TypedArray`/`SharedArrayBuffer`, `Map`/`Set`, `BigInt`, and `JSON.parse`/`JSON.stringify` DAG bombs — triggers rescue GC before OOM. Transient JIT GC-safepoint OSR-exit keeps sustained loops bounded, ephemeron `WeakMap`/`FinalizationRegistry`/`heap.accessors` GC sweep, RE# linear-time RegExp + anti-ReDoS step cap (`KODRA_E8005`), BigInt bit cap (`KODRA_E8006`), and **1,200-program chaos fuzzer** (0 panics). |
| **Audited Constant-Time Web Crypto** | `crypto.getRandomValues`, `crypto.randomUUID`, and **`crypto.subtle`** backed by audited constant-time hardware-accelerated RustCrypto crates (`aes-gcm`, `aes`, `cbc`, `ctr`, `sha1`, `sha2`, `hmac`, `pbkdf2`, `hkdf`, `ghash`, `ed25519-dalek`, `subtle`, `zeroize` `ZeroizeOnDrop`), custom branchless PKCS#7 padding, non-96-bit GCM IVs + all 7 `tagLength`s — verified **bit-for-bit against NIST/RFC vectors and Node v26.15.0** (**10/10 wins vs Node OpenSSL**). |
| **Web Platform & Pure-Rust `Intl`** | WHATWG `URL` & `URLSearchParams` (IPv6 + Punycode), `DOMException`, `atob`/`btoa`, `structuredClone` (`{ transfer }` detach), `AbortController`/`AbortSignal`, `Headers`, `Blob`/`File`, `Request`/`Response`/`fetch` via `HostFetch`, `ReadableStream`/`WritableStream`/`TransformStream`, `queueMicrotask`, and zero-dep ECMA-402 **`Intl`** (`DateTimeFormat`, `NumberFormat`, `Collator`, `PluralRules`, `RelativeTimeFormat`, `ListFormat`, `Locale` — 100% live parity vs Node v26 across 60+ outputs). |
| **Wasmtime 51 Sandbox** | `WasmSandboxedRuntime` (`StoreLimits` + `fuel` + `epoch_interruption`) propagating `SandboxConfig` into compiled `.wasm` handlers. |

---

## Benchmarks

Evaluated across **20 workloads** (`01..06` Core + `07..20` Real-World JS/TS) comparing **Kodra JIT v0.6.0**, **Node.js `v26.15.0` Active LTS (V8 `14.6.202.34`)**, and **Bun `1.4.5` (JSC)**. Every run enforces **exact checksum parity (20/20 OK)**.

- **Full raw numbers** (including Kodra Interpreter & load averages): [`benchmarks/RESULTS_V06.md`](benchmarks/RESULTS_V06.md).

### Production VPS — AMD EPYC 32 vCPU (Ubuntu 24.04 Native)

> **vs Node v26.15.0 LTS (V8 14.6):** **19 / 20 wins**, **`1.65×` overall geomean** (Core `6/6` at `1.63×` · Real-World `13/14` at **`1.66×`**)
> **vs Bun 1.4.5 (JSC):** **11 / 20 wins**, **`1.12×` overall geomean** (Core `4/6` at `1.19×` · Real-World `7/14` at **`1.09×`**)

| Benchmark | Node v26.15.0 (V8) | Bun 1.4.5 (JSC) | Kodra JIT | vs V8 | vs Bun |
|---|---:|---:|---:|---:|---:|
| `01_sum_loop` — 50M i32 loop | 28.22 ms | 25.66 ms | **12.79 ms** | **2.21×** | **2.01×** |
| `02_fib_recursive` — `fib(36)` | 212.06 ms | 142.80 ms | **127.73 ms** | **1.66×** | **1.12×** |
| `03_sieve_primes` — sieve up to 200k | 12.97 ms | 8.24 ms | **12.11 ms** | **1.07×** | 0.68× |
| `04_resumo_cobranca` — 20k × 25 billing | 9.48 ms | 2.44 ms | **3.65 ms** | **2.60×** | 0.67× |
| `05_convex_json_pipeline` — JSON map/filter | 15.61 ms | 12.26 ms | **9.68 ms** | **1.61×** | **1.27×** |
| `06_shapes_polymorphic` — polymorphic IC | 8.21 ms | 16.29 ms | **7.23 ms** | **1.14×** | **2.25×** |
| `07_json_large_payload` — 1.4 MB JSON | 72.53 ms | 62.33 ms | **47.48 ms** | **1.53×** | **1.31×** |
| `08_regexp_log_parser` — 18k log lines | 22.98 ms | 21.09 ms | 24.62 ms | 0.93× | 0.86× |
| `09_typed_array_binary` — CRC32 + `Float64Array` | 6.59 ms | 6.84 ms | **6.23 ms** | **1.06×** | **1.10×** |
| `10_async_promise_pipeline` — async/await | 7.79 ms | 2.51 ms | **3.65 ms** | **2.13×** | 0.69× |
| `11_closures_higher_order` — closures & HOFs | 18.77 ms | 9.53 ms | **13.02 ms** | **1.44×** | 0.73× |
| `12_map_set_index_join` — 50k × 10k join | 35.41 ms | 44.96 ms | **22.50 ms** | **1.57×** | **2.00×** |
| `13_string_template_builder` — HTML templates | 120.92 ms | 112.73 ms | **109.28 ms** | **1.11×** | **1.03×** |
| `14_tree_ast_eval` — AST eval + GC stress | 35.82 ms | 18.56 ms | **20.78 ms** | **1.72×** | 0.89× |
| `15_array_sort_objects` — 30k × 4 object sort | 55.33 ms | 46.08 ms | **6.93 ms** | **7.98×** | **6.65×** |
| `16_bigint_crypto_math` — 256-bit `BigInt` | 24.90 ms | 10.49 ms | **10.79 ms** | **2.31×** | 0.97× |
| `17_proxy_reactive_state` — `Proxy` + `WeakMap` | 35.17 ms | 12.99 ms | **23.32 ms** | **1.51×** | 0.56× |
| `18_date_billing_schedule` — `Date` + ISO-8601 | 36.40 ms | 15.15 ms | **13.99 ms** | **2.60×** | **1.08×** |
| `19_generator_stream_etl` — 60k generator ETL | 19.21 ms | 13.68 ms | **17.35 ms** | **1.11×** | 0.79× |
| `20_typescript_real_service.ts` — native TS | 12.46 ms | 11.98 ms | **11.94 ms** | **1.04×** | **1.00×** |

### Cold Process Startup (median of 15 runs)

| Workload | VPS Node v26 | VPS Bun 1.4.5 | VPS Kodra | VPS Speedup | Desktop Kodra | Desktop Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `eval "1+1"` (JS) | 51.14 ms | 18.32 ms | **7.47 ms** | **6.85× V8 · 2.45× Bun** | **2.01 ms** | **8.32× V8 · 1.77× Bun** |
| `run small.ts` (Native TS) | 98.98 ms | 19.92 ms | **8.33 ms** | **11.88× V8 · 2.39× Bun** | **2.13 ms** | **15.92× V8 · 6.11× Bun** |

<details>
<summary><strong>View full Desktop results — Intel Core Ultra 9 290HX Plus · 17/20 vs Node 26 LTS (1.48×), 12/20 vs Bun 1.4.5 (1.19×, Real-World 1.13×)</strong></summary>

<br/>

Measured on Arch Linux (WSL2), Node `v26.15.0` (V8 `14.6.202.34`), Bun `1.4.5`:
- **vs V8 (Node 26 LTS):** **17 / 20 wins**, **`1.48×` overall geomean** (Core `6/6` at `1.48×` · Real-World `11/14` at `1.48×`)
- **vs Bun 1.4.5:** **12 / 20 wins**, **`1.19×` overall geomean** (Core `5/6` at `1.32×` · Real-World `7/14` at **`1.13×`**)

| Benchmark | Node v26.15.0 | Bun 1.4.5 | Kodra JIT | vs V8 | vs Bun |
|---|---:|---:|---:|---:|---:|
| `01_sum_loop` | 11.33 ms | 11.38 ms | **3.95 ms** | **2.87×** | **2.88×** |
| `02_fib_recursive` | 72.70 ms | 45.50 ms | **38.63 ms** | **1.88×** | **1.18×** |
| `03_sieve_primes` | 3.86 ms | 3.79 ms | **3.74 ms** | **1.03×** | **1.01×** |
| `04_resumo_cobranca` | 2.03 ms | 0.83 ms | **1.30 ms** | **1.56×** | 0.64× |
| `05_convex_json_pipeline` | 3.63 ms | 4.20 ms | **3.09 ms** | **1.17×** | **1.36×** |
| `06_shapes_polymorphic` | 2.83 ms | 5.02 ms | **2.79 ms** | **1.01×** | **1.80×** |
| `07_json_large_payload` | 19.02 ms | 18.23 ms | **13.44 ms** | **1.42×** | **1.36×** |
| `08_regexp_log_parser` | 6.18 ms | 4.82 ms | 6.56 ms | 0.94× | 0.73× |
| `09_typed_array_binary` | 2.93 ms | 3.27 ms | **2.89 ms** | **1.01×** | **1.13×** |
| `10_async_promise_pipeline` | 1.57 ms | 0.97 ms | **0.97 ms** | **1.62×** | **1.00×** |
| `11_closures_higher_order` | 5.47 ms | 3.72 ms | **4.96 ms** | **1.10×** | 0.75× |
| `12_map_set_index_join` | 11.06 ms | 16.35 ms | **7.13 ms** | **1.55×** | **2.29×** |
| `13_string_template_builder` | 34.57 ms | 32.03 ms | **27.27 ms** | **1.27×** | **1.17×** |
| `14_tree_ast_eval` | 11.69 ms | 6.88 ms | **8.03 ms** | **1.46×** | 0.86× |
| `15_array_sort_objects` | 20.99 ms | 18.67 ms | **3.64 ms** | **5.77×** | **5.13×** |
| `16_bigint_crypto_math` | 8.04 ms | 3.34 ms | **3.67 ms** | **2.19×** | 0.91× |
| `17_proxy_reactive_state` | 8.07 ms | 3.31 ms | **5.15 ms** | **1.57×** | 0.64× |
| `18_date_billing_schedule` | 9.44 ms | 5.30 ms | **4.19 ms** | **2.25×** | **1.26×** |
| `19_generator_stream_etl` | 5.18 ms | 4.73 ms | 5.89 ms | 0.88× | 0.80× |
| `20_typescript_real_service.ts` | 3.21 ms | 3.50 ms | 3.65 ms | 0.88× | 0.96× |

</details>

---

## Real-World npm Libraries & Steady-State Proof

Beyond internal benchmarks, `amage-kodra` is tested against **6 unmodified upstream npm libraries** (`R1..R6`) and **6 sustained 1s–4s workloads** (`L1..L6`) where V8 TurboFan and JSC FTL reach full tier-up. Full honest report: [`benchmarks/RESULTS_REALWORLD.md`](benchmarks/RESULTS_REALWORLD.md).

- **Parity (`./benchmarks/bench_realworld.sh --strict-parity`)**: **12 / 12 OK** (100% bit-for-bit checksum match with Node v26.15.0 & Bun 1.4.5 across `zod@4.6.7`, `marked@18.4.2`, `acorn@8.19.2`, `superjson@2.2.7`, `jose@6.3.1`, `yaml@2.9.1`, and `L1..L6`).
- **v0.6.0 speedups over v0.5.0**: **`R5_jose` `-45.4%` VPS (`2.75×` V8 / `1.77×` Bun)**, **`R2_marked` `-44.1%` VPS (`-30.5%` PC)**, **`R3_acorn` `-40.5%` VPS (`-32.3%` PC)**, **`L4_markdown` `-35.5%`**, **`L3_compiler_ast` `-28.5%`**, **`R1_zod` `-19.2%` VPS**, **`R6_yaml` `-17.9%` VPS**, **`L5_zod` `-13.8%`**, **`L1_json` `-10.9%` (`0.99×` tie vs V8)**, **`L6_crypto` `7.44×` V8 / `7.14×` Bun**.
- **Honest gap on large polymorphic OO bundles**: `zod`, `marked`, `acorn`, `superjson`, and `yaml` pass with 100% parity at `0.05×–0.22×` of V8/JSC — driven by megamorphic call graphs and generator-heavy parsers (`yaml` has 33 generator chunks), which remain the top optimization frontier for v0.7.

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
| Core ES2025/2026 Language & Built-ins | 18 | **33,592 / 34,362** | **97.76%** | 6.37 s |
| ES2025/2026 Pillars (`TypedArray`, `BigInt`, `Proxy`, `Weak*`, ESM) | 13 | **4,501 / 4,547** | **98.99%** | 1.15 s |
| **Total Official TC39 Test262 (31 ES Suites)** | **31** | **38,093 / 38,909** | **97.90%** | **7.52 s** |
| Pure-Rust ECMA-402 `intl402` (8 Suites) | 8 | **860 / 1,033** | **83.25%** (`89.4%` ex-Temporal) | 0.19 s |

- Async (`$DONE`) conformance: **5,178 / 5,234 (`98.93%`)**.
- **7 suites at `100.00%`**: `Boolean`, `Math`, `ArrayBuffer`, `SharedArrayBuffer`, `DataView`, `Uint8Array`, `Reflect`.
- Workspace test suite (`cargo nextest run --release --workspace`): **380 / 380 PASS** in **0.58 s** (**0 compiler warnings**).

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
     kodra-ts         (single-pass TS erasure + TsTypeTable hints, <0.25 ms / 1k LOC)
         │
         ▼
  lexer + parser      (ES2025/2026 AST, strict early errors, source-mapped diagnostics)
         │
         ▼
  kodra-bytecode      (fixed-width 8-byte register ISA, 4-way PICs, ChunkTypeHints)
         │
         ├──▶ kodra-vm ──▶ Sandbox + Web Platform + RE# SIMD RegExp + Intl + Interpreter/OSR
         │                      │
         │                      ├──▶ kodra-baseline (Tier-1 Deegen x64 JIT, 7–22 µs, 4-way 56B PIC)
         │                      └──▶ kodra-jit      (Tier-2 Cranelift: 2-level inline, SROA, Typed TS)
         │
         └──▶ kodra-wasm-aot ──▶ Standalone .wasm / Wasmtime 51 WasmSandboxedRuntime
```

**Core engine highlights (12 crates, ~216k LOC, 0 circular deps):**
- **Compact data layout:** 8-byte NaN-boxed `Value`, cache-line-aligned 64-byte `JsObject` (6 inline slots + overflow), 96-byte hidden classes (`Shape`), and 24-byte `JsStr` storing up to **24 ASCII bytes inline with zero heap allocation**.
- **Tier-1 Deegen x86-64 Baseline JIT (`kodra-baseline`):** zero-dependency single-pass x86-64 emitter (`~7–22 µs/chunk`), complete bytecode opcode coverage, 56-byte cache-line-packed 4-way `PropIcCell`, inline shape-transition `SetPropIcCell` (with GC-sound `slot_len` updates), 3-way `StrElemIcCell`, direct native `Call`/`CallThis`, and loop-backedge GC safepoints + sandbox interrupts.
- **Tier-2 Cranelift Optimizer (`kodra-jit`):** `fast`/`mid`/`opt` tiers with dual-entry OSR, direct native `Call`/`CallThis`, polymorphic `CallSiteFeedback`-guided 2-level cross-function inlining, Escape Analysis + Scalar Replacement (SROA) eliminating non-escaping `NewObjectLiteral` allocations, GC-sound 3-way `StrElemIcCell`, guarded unboxed TypeScript numeric kernels, dominator shape CSE, and 4×-unrolled unboxed `i32`/`Float64Array`/`TypedArray` loops.
- **RE# SIMD RegExp, Radix Sort, Audited Crypto & Pure-Rust `Intl`:** Symbolic-derivative `O(n)` RegExp DFA with SSE2/AVX2 `pshufb` prefilters + heap-direct `CompiledRegex` cache + 47 KB Unicode 17.0.0 tables (`99.26%` Test262), stable pure-comparator LSD radix `Array.sort`, constant-time RustCrypto `crypto.subtle` (`ZeroizeOnDrop`), and zero-dep ECMA-402 `Intl`.

---

## Reproducing Benchmarks & Tests

```bash
# Run all 380 workspace tests (0 warnings)
cargo nextest run --release --workspace

# Run the 20-benchmark suite against Node (V8) & Bun (JSC)
./benchmarks/bench_report.sh

# Run the 6 unmodified npm libraries + 6 sustained 1s-4s steady-state benchmarks
./benchmarks/bench_realworld.sh --strict-parity

# Profile any JS/TS workload with the built-in profiler
./target/release/kodra profile benchmarks/20_typescript_real_service.ts

# Run official TC39 Test262 suites (requires shallow clone at ~/.cache/kodra/test262)
cargo build --release --bin kodra-test262
./target/release/kodra-test262
```

---

## Roadmap

- **Convex W1 / K1 production runtime integration (`amage/c15-base-nova`):** plug `kodra-vm` + `kodra-wasm-aot` directly into Convex's isolate/syscall layer (`db`, `storage`, `scheduler`, `fetch`) and validate against the Convex runtime test suite.
- **v0.7 Generator & Polymorphic JIT Frontier:** native JIT compilation for sync generators (accelerating generator-based parsers like `yaml`), megamorphic inline caches, and inline slab allocation in Tier-1 `kodra-baseline`.
- **Close remaining edge cases:** `Temporal` (TC39 Stage 3/4), UTF-16 lone-surrogate RegExp preservation, and `08_regexp_log_parser` for a clean **20/20** VPS sweep.

---

## License

Apache-2.0 — see [LICENSE](LICENSE).

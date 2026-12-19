<p align="center">
  <img src="assets/logo.svg" alt="amage-kodra logo" width="116" height="116" />
</p>

<h1 align="center">amage-kodra</h1>

<p align="center">
  <strong>A from-scratch, sandbox-hardened JavaScript &amp; TypeScript engine written in Rust.</strong><br/>
  Deegen-style x86-64 Baseline JIT + Cranelift Tier-2 &middot; RE# SIMD RegExp &middot; Typed TypeScript &middot; Audited RustCrypto &middot; Pure-Rust Intl &middot; WebAssembly AOT.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-v0.7.0-1F2937?style=flat-square" alt="v0.7.0" />
  <img src="https://img.shields.io/badge/vs%20Node%2026%20LTS%20(V8%2014.6)-1.46%C3%97%E2%80%931.63%C3%97%20(19%2F20)-FF2E4D?style=flat-square" alt="1.46x-1.63x vs Node 26 LTS" />
  <img src="https://img.shields.io/badge/vs%20Bun%201.4.5%20(JSC)-1.14%C3%97%E2%80%931.17%C3%97%20(11%2F20)-FF7A18?style=flat-square" alt="1.14x-1.17x vs Bun 1.4.5" />
  <img src="https://img.shields.io/badge/Test262-97.96%25%20(38%2C114%2F38%2C909)-2EA043?style=flat-square" alt="Test262 97.96%" />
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
  <img src="assets/benchmarks.svg" alt="amage-kodra v0.6.1 benchmark snapshot vs Node 26 LTS and Bun 1.4.5" width="900" />
</p>

---

## Why amage-kodra?

Built by **AMAGE Systems Infrastructure (`amage-si`)** for multi-tenant serverless isolates, AI coding-agent workflows, and WebAssembly runtimes:

- **100% from scratch in Rust** — no V8, no SpiderMonkey, no JavaScriptCore, no QuickJS. A 12-crate workspace (0 circular dependencies, 0 compiler warnings, **472/472 tests green**).
- **2-Tier Native JIT: Deegen-style x86-64 Baseline + Cranelift Tier-2 Optimizer** — compiles cold JS/TS functions in **7–22 µs** with full opcode coverage (including native **`try`/`catch`/`finally`**, zero-alloc stack array `for..of`, `...rest`, spreads, classes), **4-way 56-byte mixed positive+negative `PropIcCell` + VM-wide 2,048-entry `PropStubCache`**, inline `SetProp` transition ICs, `StrElemIcCell` (inline + overflow) + `SetStrElemIcCell`, pure inline `StrictEq`/`typeof`/`.length`/`instanceof`/`new`/slab-object ICs, 12 direct native builtins, zero-copy `0xFE` string slices, and Cranelift Tier-2 with **3-level `CallSiteFeedback` cross-function inlining**, **Escape Analysis + SROA**, and **guarded unboxed TypeScript numeric kernels**.
- **RE# Linear Symbolic-Derivative DFA + SIMD RegExp & Radix Sort** — `O(n)` derivative RegExp matching with `AsciiSet` bit-ranges, zero-alloc `RegexCache` (L1=512), anchored `StartGuard` + lookaheads/ASCII lookbehinds + SSE2/AVX2 `pshufb` prefilters + linear ReDoS-safe memoization, plus stable pure-comparator **LSD radix `Array.prototype.sort`** (**7.47× faster than Node 26 / 6.51× faster than Bun** on VPS).
- **97.96% Official TC39 Test262 conformance** — **38,114 / 38,909** across 31 ES2025/2026 suites (**7 suites at 100.00%**, 13 ES2025/2026 pillar suites at **99.03%**, `Object` **99.33%**, `RegExp` **99.26%**, **0 skipped, 0 timeouts, 0 panics, 0 crashes**), plus **860 / 1,033** on `intl402` with pure-Rust `Intl`, `FinalizationRegistry`, `using`/`await using`, real suspendable `async`/`await`/`for await`, and ES2026 Immutable `ArrayBuffer`.
- **Production Embedder & Serverless Primitives** — V8-compatible `Error.prepareStackTrace` + `CallSite` (14 methods + `Error.captureStackTrace` + subclass frame stripping), `Send + Sync` **`BaseRuntimeImage`** (`< 1 ms` cold clone of pre-evaluated runtime bundles), airtight **`RequestCheckpoint`** (zero cross-request state leak while keeping 100% of compiled JIT hot), and Zero-JSON direct `ShapeId`/`Value` embedder APIs.
- **Fast from millisecond one & built-in profiler** — **~2.1 ms** cold startup (**15.7×** faster than Node 26 on TypeScript), **19/20 wins (`1.63×` geomean, `14/14` Real-World)** vs Node 26 LTS and **`1.14×–1.17×` geomean** vs Bun 1.4.5, plus **`kodra profile <file>`** for instant phase/tier/IC/GC diagnostics (human table + strict `--json`).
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

Evaluated across **20 workloads** (`01..06` Core + `07..20` Real-World JS/TS) comparing **Kodra JIT v0.6.1**, **Node.js `v26.15.0` Active LTS (V8 `14.6.202.34`)**, and **Bun `1.4.5` (JSC)**. Every run enforces **exact checksum parity (20/20 OK)**.

- **Full raw numbers** (including Kodra Interpreter & load averages): [`benchmarks/RESULTS_V06.md`](benchmarks/RESULTS_V06.md).

### Production VPS — AMD EPYC 32 vCPU (Ubuntu 24.04 Native)

> **vs Node v26.15.0 LTS (V8 14.6):** **19 / 20 wins**, **`1.63×` overall geomean** (Core `5/6` at `1.56×` · Real-World **`14/14`** at **`1.65×`**)
> **vs Bun 1.4.5 (JSC):** **11 / 20 wins**, **`1.14×` overall geomean** (Core `4/6` at `1.21×` · Real-World `7/14` at **`1.12×`**)

| Benchmark | Node v26.15.0 (V8) | Bun 1.4.5 (JSC) | Kodra JIT | vs V8 | vs Bun |
|---|---:|---:|---:|---:|---:|
| `01_sum_loop` — 50M i32 loop | 28.79 ms | 25.57 ms | **12.60 ms** | **2.28×** | **2.03×** |
| `02_fib_recursive` — `fib(36)` | 213.91 ms | 145.59 ms | **133.43 ms** | **1.60×** | **1.09×** |
| `03_sieve_primes` — sieve up to 200k | 12.26 ms | 8.73 ms | 12.94 ms | 0.95× | 0.67× |
| `04_resumo_cobranca` — 20k × 25 billing | 8.67 ms | 2.47 ms | **3.34 ms** | **2.60×** | 0.74× |
| `05_convex_json_pipeline` — JSON map/filter | 11.65 ms | 12.16 ms | **9.87 ms** | **1.18×** | **1.23×** |
| `06_shapes_polymorphic` — polymorphic IC | 9.89 ms | 16.53 ms | **7.22 ms** | **1.37×** | **2.29×** |
| `07_json_large_payload` — 1.4 MB JSON | 70.70 ms | 60.79 ms | **46.39 ms** | **1.52×** | **1.31×** |
| `08_regexp_log_parser` — 18k log lines | 25.45 ms | 20.89 ms | **25.38 ms** | **1.00×** | 0.82× |
| `09_typed_array_binary` — CRC32 + `Float64Array` | 7.30 ms | 6.98 ms | **6.24 ms** | **1.17×** | **1.12×** |
| `10_async_promise_pipeline` — async/await | 7.77 ms | 2.84 ms | **3.95 ms** | **1.97×** | 0.72× |
| `11_closures_higher_order` — closures & HOFs | 17.88 ms | 10.60 ms | **14.61 ms** | **1.22×** | 0.73× |
| `12_map_set_index_join` — 50k × 10k join | 37.51 ms | 49.89 ms | **23.26 ms** | **1.61×** | **2.14×** |
| `13_string_template_builder` — HTML templates | 130.29 ms | 125.11 ms | **113.73 ms** | **1.15×** | **1.10×** |
| `14_tree_ast_eval` — AST eval + GC stress | 32.56 ms | 19.89 ms | **23.88 ms** | **1.36×** | 0.83× |
| `15_array_sort_objects` — 30k × 4 object sort | 55.02 ms | 48.00 ms | **7.37 ms** | **7.47×** | **6.51×** |
| `16_bigint_crypto_math` — 256-bit `BigInt` | 26.94 ms | 10.51 ms | **11.03 ms** | **2.44×** | 0.95× |
| `17_proxy_reactive_state` — `Proxy` + `WeakMap` | 34.44 ms | 13.56 ms | **21.06 ms** | **1.64×** | 0.64× |
| `18_date_billing_schedule` — `Date` + ISO-8601 | 37.85 ms | 15.87 ms | **12.94 ms** | **2.93×** | **1.23×** |
| `19_generator_stream_etl` — 60k generator ETL | 18.74 ms | 13.21 ms | **18.45 ms** | **1.02×** | 0.72× |
| `20_typescript_real_service.ts` — native TS | 13.69 ms | 12.81 ms | **11.61 ms** | **1.18×** | **1.10×** |

### Cold Process Startup (median of 15 runs)

| Workload | VPS Node v26 | VPS Bun 1.4.5 | VPS Kodra | VPS Speedup | Desktop Kodra | Desktop Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `eval "1+1"` (JS) | 55.86 ms | 20.93 ms | **8.13 ms** | **6.87× V8 · 2.57× Bun** | **2.12 ms** | **8.30× V8 · 1.64× Bun** |
| `run small.ts` (Native TS) | 103.56 ms | 20.15 ms | **8.36 ms** | **12.39× V8 · 2.41× Bun** | **2.24 ms** | **15.67× V8 · 6.05× Bun** |

<details>
<summary><strong>View full Desktop results — Intel Core Ultra 9 290HX Plus · 17/20 vs Node 26 LTS (1.46×), 11/20 vs Bun 1.4.5 (1.17×)</strong></summary>

<br/>

Measured on Arch Linux (WSL2), Node `v26.15.0` (V8 `14.6.202.34`), Bun `1.4.5`:
- **vs V8 (Node 26 LTS):** **17 / 20 wins**, **`1.46×` overall geomean** (Core `6/6` at `1.48×` · Real-World `11/14` at `1.45×`)
- **vs Bun 1.4.5:** **11 / 20 wins**, **`1.17×` overall geomean** (Core `5/6` at `1.32×` · Real-World `6/14` at `1.11×`)

| Benchmark | Node v26.15.0 | Bun 1.4.5 | Kodra JIT | vs V8 | vs Bun |
|---|---:|---:|---:|---:|---:|
| `01_sum_loop` | 11.26 ms | 11.25 ms | **3.96 ms** | **2.84×** | **2.84×** |
| `02_fib_recursive` | 74.79 ms | 46.14 ms | **39.81 ms** | **1.88×** | **1.16×** |
| `03_sieve_primes` | 4.36 ms | 4.26 ms | **3.86 ms** | **1.13×** | **1.10×** |
| `04_resumo_cobranca` | 2.05 ms | 0.82 ms | **1.32 ms** | **1.55×** | 0.62× |
| `05_convex_json_pipeline` | 3.67 ms | 4.40 ms | **3.38 ms** | **1.09×** | **1.30×** |
| `06_shapes_polymorphic` | 2.92 ms | 5.01 ms | **2.79 ms** | **1.05×** | **1.80×** |
| `07_json_large_payload` | 19.73 ms | 18.40 ms | **15.01 ms** | **1.31×** | **1.23×** |
| `08_regexp_log_parser` | 6.43 ms | 5.13 ms | 6.92 ms | 0.93× | 0.74× |
| `09_typed_array_binary` | 3.04 ms | 3.25 ms | **2.83 ms** | **1.07×** | **1.15×** |
| `10_async_promise_pipeline` | 1.58 ms | 1.05 ms | **1.20 ms** | **1.32×** | 0.88× |
| `11_closures_higher_order` | 5.67 ms | 3.79 ms | **4.97 ms** | **1.14×** | 0.76× |
| `12_map_set_index_join` | 11.83 ms | 16.58 ms | **7.63 ms** | **1.55×** | **2.17×** |
| `13_string_template_builder` | 35.46 ms | 34.42 ms | **28.39 ms** | **1.25×** | **1.21×** |
| `14_tree_ast_eval` | 13.50 ms | 7.62 ms | **8.10 ms** | **1.67×** | 0.94× |
| `15_array_sort_objects` | 21.27 ms | 18.95 ms | **3.72 ms** | **5.72×** | **5.09×** |
| `16_bigint_crypto_math` | 8.42 ms | 3.30 ms | **3.75 ms** | **2.25×** | 0.88× |
| `17_proxy_reactive_state` | 7.92 ms | 3.36 ms | **5.23 ms** | **1.51×** | 0.64× |
| `18_date_billing_schedule` | 9.76 ms | 5.32 ms | **4.18 ms** | **2.33×** | **1.27×** |
| `19_generator_stream_etl` | 4.36 ms | 4.48 ms | 6.02 ms | 0.72× | 0.74× |
| `20_typescript_real_service.ts` | 3.23 ms | 3.42 ms | 3.71 ms | 0.87× | 0.92× |

</details>

---

## Real-World npm Libraries & Steady-State Proof

Beyond internal benchmarks, `amage-kodra` is tested against **6 unmodified upstream npm libraries** (`R1..R6`) and **6 sustained 1s–4s workloads** (`L1..L6`) where V8 TurboFan and JSC FTL reach full tier-up. Full honest report: [`benchmarks/RESULTS_REALWORLD.md`](benchmarks/RESULTS_REALWORLD.md).

- **Parity (`./benchmarks/bench_realworld.sh --strict-parity`)**: **12 / 12 OK** (100% bit-for-bit checksum match with Node v26.15.0 & Bun 1.4.5 across `zod@4.6.7`, `marked@18.4.2`, `acorn@8.19.2`, `superjson@2.2.7`, `jose@6.3.1`, `yaml@2.9.1`, and `L1..L6`).
- **v0.7.0 real-world gains (Desktop vs v0.6.1, 100% exact checksums)**: `R1_zod` **`-23%` to `-32%`** (`68.26 → 46.24–52.35 ms`, `0` Baseline rejections) & `L5_zod` **`-23.5%`** (`32.1 s → 24.6 s`), `R2_marked` **`-19.6%`** (`121.88 → 97.93 ms`, RegExp `4.1×` faster, `0` Baseline rejections), `R6_yaml` **`-16.8%`**, `R4_superjson` **`-9.6%`**, `L3_acorn` **`-6.6%` to `-11.4%`**, and **`R5_jose` ~`3.0×` V8**.
- **Steady-state wins**: **3 / 6 steady-state workloads beat V8 TurboFan** (**`L1_json` `1.12×` V8**, **`L2_join` `1.15×` V8 / `1.41×` Bun**, **`L6_crypto` `7.35×` V8 / `7.32×` Bun**).
- **Honest gap on large polymorphic OO bundles**: `zod`, `marked`, `acorn`, `superjson`, and `yaml` pass with 100% parity but remain below V8 TurboFan/JSC FTL — next frontier for v0.8 (fixed `mmap` object arena, generator state-machine lowering for `yaml`, minor sticky-mark GC, and Maglev-style SSA MIR with post-inlining escape analysis).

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
| Core ES2025/2026 Language & Built-ins | 18 | **33,611 / 34,362** | **97.81%** | 7.84 s |
| ES2025/2026 Pillars (`TypedArray`, `BigInt`, `Proxy`, `Weak*`, ESM) | 13 | **4,503 / 4,547** | **99.03%** | 1.70 s |
| **Total Official TC39 Test262 (31 ES Suites)** | **31** | **38,114 / 38,909** | **97.96%** | **9.54 s** |
| Pure-Rust ECMA-402 `intl402` (8 Suites) | 8 | **860 / 1,033** | **83.25%** (`89.4%` ex-Temporal) | 0.29 s |

- Async (`$DONE`) conformance: **5,181 / 5,234 (`98.99%`)**.
- **7 suites at `100.00%`**: `Boolean`, `Math`, `ArrayBuffer`, `SharedArrayBuffer`, `DataView`, `Uint8Array`, `Reflect`.
- Workspace test suite (`cargo nextest run --release --workspace`): **472 / 472 PASS** in **0.62 s** (**0 compiler warnings**).

<details>
<summary><strong>View per-suite breakdown (all 39 TC39 Test262 suites)</strong></summary>

<br/>

#### 18 Core Suites (`33,611 / 34,362` = `97.81%`)

| Suite | Evaluated | Passed | Failed | Pass % |
|---|---:|---:|---:|---:|
| `built-ins/Boolean` | 51 | 51 | 0 | **100.00%** |
| `built-ins/Math` | 327 | 327 | 0 | **100.00%** |
| `built-ins/Promise` | 732 | 731 | 1 | **99.86%** |
| `language/literals` | 536 | 535 | 1 | **99.81%** |
| `built-ins/Object` | 3,411 | 3,388 | 23 | **99.33%** |
| `built-ins/RegExp` | 1,883 | 1,869 | 14 | **99.26%** |
| `built-ins/Set` | 383 | 380 | 3 | **99.22%** |
| `built-ins/Number` | 340 | 337 | 3 | **99.12%** |
| `built-ins/String` | 1,223 | 1,212 | 11 | **99.10%** |
| `built-ins/Date` | 610 | 602 | 8 | **98.69%** |
| `built-ins/Map` | 204 | 200 | 4 | **98.04%** |
| `language/expressions` | 11,240 | 10,984 | 256 | **97.72%** |
| `built-ins/Function` | 509 | 497 | 12 | **97.64%** |
| `language/statements` | 9,452 | 9,191 | 261 | **97.24%** |
| `built-ins/Error` | 93 | 89 | 4 | **95.70%** |
| `built-ins/Array` | 3,089 | 2,955 | 134 | **95.66%** |
| `language/types` | 113 | 108 | 5 | **95.58%** |
| `built-ins/JSON` | 166 | 155 | 11 | **93.37%** |

#### 13 ES2025/2026 Pillar Suites (`4,503 / 4,547` = `99.03%`)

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
# Run all 472 workspace tests (0 warnings)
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

- **Shadow production verification on Synapse (`AMAGE_ENCORE_SHADOW=kodra-all`):** run `amage-kodra` alongside V8 on live production Convex deployments (already verified **10/10 `Identical`** across all 9 Encore dimensions and **6/6** uncached endpoints faster than V8 at **-27% RSS**).
- **v0.8 Structural JIT & GC Leap:** fixed `mmap` object arena (eliminating base-pointer reloads), sync generator bytecode state-machine lowering (`yaml`), non-moving Minor GC via sticky mark-bits + card table + small-array inline storage, and Maglev-style SSA MIR with post-inlining escape analysis.
- **Close remaining edge cases:** `Temporal` (TC39 Stage 3/4) and UTF-16 lone-surrogate RegExp preservation.

---

## License

Apache-2.0 — see [LICENSE](LICENSE).

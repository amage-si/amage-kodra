<p align="center">
  <img src="assets/logo.svg" alt="amage-kodra logo" width="116" height="116" />
</p>

<h1 align="center">amage-kodra</h1>

<p align="center">
  <strong>A from-scratch, sandbox-hardened JavaScript &amp; TypeScript engine written in Rust.</strong><br/>
  Deegen-style x86-64 Baseline JIT + Cranelift Tier-2 &middot; RE# SIMD RegExp &middot; Typed TypeScript &middot; Audited RustCrypto &middot; Pure-Rust Intl &middot; WebAssembly AOT.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-v0.8.0-1F2937?style=flat-square" alt="v0.8.0" />
  <img src="https://img.shields.io/badge/vs%20Node%2026%20LTS%20(V8%2014.6)-1.64%C3%97%20VPS%20(20%2F20%20Sweep!)-FF2E4D?style=flat-square" alt="1.64x vs Node 26 LTS (20/20 Sweep on VPS)" />
  <img src="https://img.shields.io/badge/vs%20Bun%201.4.5%20(JSC)-1.11%C3%97%E2%80%931.14%C3%97-FF7A18?style=flat-square" alt="1.11x-1.14x vs Bun 1.4.5" />
  <img src="https://img.shields.io/badge/Test262-97.96%25%20(38%2C116%2F38%2C909)-2EA043?style=flat-square" alt="Test262 97.96%" />
  <img src="https://img.shields.io/badge/Real--World%20npm%20Libs-12%2F12%20Parity%20OK-0EA5E9?style=flat-square" alt="12/12 Real-World Parity OK" />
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
  <a href="benchmarks/RESULTS_V08.md">Full Report</a>
</p>

<br/>

<p align="center">
  <img src="assets/benchmarks.svg" alt="amage-kodra v0.8.0 benchmark snapshot vs Node 26 LTS and Bun 1.4.5" width="900" />
</p>

---

## Why amage-kodra?

Built by **AMAGE Systems Infrastructure (`amage-si`)** for multi-tenant serverless isolates, AI coding-agent workflows, and WebAssembly runtimes:

- **100% from scratch in Rust** — no V8, no SpiderMonkey, no JavaScriptCore, no QuickJS. A 12-crate workspace (0 circular dependencies, 0 compiler warnings, **540/540 tests green**).
- **2-Tier Native JIT + Sync Generator JIT: Deegen-style x86-64 Baseline + Cranelift Tier-2 Optimizer** — compiles cold JS/TS functions in **7–22 µs** with full opcode coverage (including native **`try`/`catch`/`finally`**, **direct x86-64 Sync Generator JIT with captured locals & fused zero-alloc stack `Call + yield*`** compiling **35/35 = 100%** of `yaml@2.9.1` generators, zero-alloc stack array `for..of`, `...rest`, spreads, classes), **64B L1-aligned `CallIcCell` + Hot/Cold x64 code splitting**, **4-way 56-byte mixed positive+negative `PropIcCell` + VM-wide 4,096-entry `PropStubCache`**, inline `SetProp` transition ICs, `StrElemIcCell` (inline + overflow) + `SetStrElemIcCell`, 13 uniform branchless direct native builtins, zero-copy `0xFE` string slices + bounded O(1) `Utf16StrCache`, **fixed `mmap(MAP_NORESERVE)` `ObjectsArena`** (256 MiB VA, 0 B physical RSS until touched), **non-moving Sticky-Mark Minor/Major GC + 512-obj `dirty_cards` write barrier + ephemeron internal metadata stores**, ESM top-level binding materialization, and Cranelift Tier-2 with **self-healing `GetProp` across all states & `proto_epoch` bumps**, **inline GC-safe `JitStrConstCell` & 4-way `JitInIcCell`**, **CFG reaching-defs zero-alloc stack `for..of`**, **`MidNoneIon` for giant call-heavy loops**, **3-level `CallSiteFeedback` cross-function inlining**, **Escape Analysis + SROA**, and **guarded unboxed TypeScript numeric kernels**.
- **RE# Power-of-2 FrozenDFA + SIMD `LazyStopGuard` RegExp & Radix Sort** — `O(n)` derivative RegExp matching with power-of-2 transition tables, `LinePrefix` & multiline `^` SSE2 prefilters, 6-clause SSSE3 `pshufb` `LazyStopGuard`, terminal lookahead folding, `AsciiSet` bit-ranges, zero-alloc `RegexCache` (L1=512), lookbehinds, and linear ReDoS-safe memoization (**2.48× faster RegExp engine on `marked`**), plus stable pure-comparator **LSD radix `Array.prototype.sort`** (**9.18× faster than Node 26 / 6.95× faster than Bun** on VPS).
- **97.96% Official TC39 Test262 conformance** — **38,116 / 38,909** across 31 ES2025/2026 suites (**7 suites at 100.00%**, 13 ES2025/2026 pillar suites at **99.03%**, `Object` **99.38%**, `RegExp` **99.26%**, `GeneratorPrototype` **100.00%**, **0 skipped, 0 timeouts, 0 panics, 0 crashes**), plus **860 / 1,033** on `intl402` with pure-Rust `Intl`, `FinalizationRegistry`, `using`/`await using`, real suspendable `async`/`await`/`for await`, and ES2026 Immutable `ArrayBuffer`.
- **Production Embedder & Serverless Primitives** — V8-compatible `Error.prepareStackTrace` + `CallSite` (14 methods + `Error.captureStackTrace` + subclass frame stripping), `Send + Sync` **`BaseRuntimeImage`** (`< 1 ms` cold clone of pre-evaluated runtime bundles), airtight **`RequestCheckpoint`** (zero cross-request state leak while keeping 100% of compiled JIT hot), and Zero-JSON direct `ShapeId`/`Value` embedder APIs.
- **Fast from millisecond one & built-in profiler** — **~2.2 ms** desktop / **7.85 ms** VPS cold startup (**12.1×–14.7×** faster than Node 26 LTS on TypeScript), **20/20 clean sweep (`1.64×` geomean, `14/14` Real-World at `1.75×`)** vs Node 26 LTS on AMD EPYC VPS and **`1.11×–1.14×` geomean** vs Bun 1.4.5, plus **`kodra profile <file>`** for instant phase/tier/IC/GC diagnostics (human table + strict `--json`).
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

Evaluated across **20 workloads** (`01..06` Core + `07..20` Real-World JS/TS) comparing **Kodra JIT v0.8.0**, **Node.js `v26.15.0` Active LTS (V8 `14.6.202.34`)**, and **Bun `1.4.5` (JSC)**. Every run enforces **exact checksum parity (20/20 OK)**.

- **Full raw numbers** (including Kodra Interpreter & load averages): [`benchmarks/RESULTS_V08.md`](benchmarks/RESULTS_V08.md).

### Production VPS — AMD EPYC 32 vCPU (Ubuntu 24.04 Native)

> **vs Node v26.15.0 LTS (V8 14.6):** **20 / 20 clean sweep**, **`1.64×` overall geomean** (Core **`6/6`** at `1.40×` · Real-World **`14/14`** at **`1.75×`**)
> **vs Bun 1.4.5 (JSC):** **9 / 20 wins**, **`1.11×` overall geomean** (Core `4/6` at `1.11×` · Real-World `5/14` at **`1.11×`**)

| Benchmark | Node v26.15.0 (V8) | Bun 1.4.5 (JSC) | Kodra v0.8.0 JIT | vs V8 | vs Bun |
|---|---:|---:|---:|---:|---:|
| `01_sum_loop` — 50M i32 loop | 28.32 ms | 25.38 ms | **14.95 ms** | **1.89×** | **1.70×** |
| `02_fib_recursive` — `fib(36)` | 211.47 ms | 148.68 ms | **129.66 ms** | **1.63×** | **1.15×** |
| `03_sieve_primes` — sieve up to 200k | 13.35 ms | 8.35 ms | **12.23 ms** | **1.09×** | 0.68× |
| `04_resumo_cobranca` — 20k × 25 billing | 5.67 ms | 2.20 ms | **3.22 ms** | **1.76×** | 0.68× |
| `05_convex_json_pipeline` — JSON map/filter | 11.77 ms | 12.08 ms | **10.17 ms** | **1.16×** | **1.19×** |
| `06_shapes_polymorphic` — polymorphic IC | 8.92 ms | 14.15 ms | **8.02 ms** | **1.11×** | **1.76×** |
| `07_json_large_payload` — 1.4 MB JSON | 71.29 ms | 61.91 ms | **42.17 ms** | **1.69×** | **1.47×** |
| `08_regexp_log_parser` — 18k log lines | 24.02 ms | 17.36 ms | **19.37 ms** | **1.24×** | 0.90× |
| `09_typed_array_binary` — CRC32 + `Float64Array` | 7.49 ms | 6.98 ms | **6.31 ms** | **1.19×** | **1.11×** |
| `10_async_promise_pipeline` — async/await | 8.13 ms | 2.78 ms | **3.87 ms** | **2.10×** | 0.72× |
| `11_closures_higher_order` — closures & HOFs | 16.20 ms | 9.72 ms | **13.49 ms** | **1.20×** | 0.72× |
| `12_map_set_index_join` — 50k × 10k join | 47.30 ms | 44.47 ms | **21.24 ms** | **2.23×** | **2.09×** |
| `13_string_template_builder` — HTML templates | 127.96 ms | 120.44 ms | **122.84 ms** | **1.04×** | 0.98× |
| `14_tree_ast_eval` — AST eval + GC stress | 37.70 ms | 19.53 ms | **27.67 ms** | **1.36×** | 0.71× |
| `15_array_sort_objects` — 30k × 4 object sort | 61.16 ms | 46.31 ms | **6.66 ms** | **9.18×** | **6.95×** |
| `16_bigint_crypto_math` — 256-bit `BigInt` | 27.84 ms | 10.25 ms | **11.08 ms** | **2.51×** | 0.93× |
| `17_proxy_reactive_state` — `Proxy` + `WeakMap` | 37.29 ms | 14.27 ms | **26.22 ms** | **1.42×** | 0.54× |
| `18_date_billing_schedule` — `Date` + ISO-8601 | 36.64 ms | 14.98 ms | **12.68 ms** | **2.89×** | **1.18×** |
| `19_generator_stream_etl` — 60k generator ETL | 17.73 ms | 14.05 ms | **14.78 ms** | **1.20×** | 0.95× |
| `20_typescript_real_service.ts` — native TS | 12.30 ms | 10.73 ms | **10.86 ms** | **1.13×** | 0.99× |

### Cold Process Startup (median of 15 runs)

| Workload | VPS Node v26 | VPS Bun 1.4.5 | VPS Kodra | VPS Speedup | Desktop Kodra | Desktop Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `eval "1+1"` (JS) | 51.04 ms | 19.84 ms | **7.85 ms** | **6.50× V8 · 2.53× Bun** | **2.22 ms** | **8.36× V8 · 1.72× Bun** |
| `run small.ts` (Native TS) | 97.59 ms | 19.88 ms | **8.08 ms** | **12.08× V8 · 2.46× Bun** | **2.35 ms** | **14.67× V8 · 5.96× Bun** |

<details>
<summary><strong>View full Desktop v0.8.0 results — Intel Core Ultra 9 290HX Plus · 16/20 vs Node 26 LTS (1.43×), 11/20 vs Bun 1.4.5 (1.14×)</strong></summary>

<br/>

Measured on Arch Linux (WSL2), `kodra 0.8.0`, Node `v26.15.0` (V8 `14.6.202.34`), Bun `1.4.5`:
- **vs V8 (Node 26 LTS):** **16 / 20 wins**, **`1.43×` overall geomean** (Core `4/6` at `1.43×` · Real-World **`12/14`** at `1.43×`)
- **vs Bun 1.4.5:** **11 / 20 wins**, **`1.14×` overall geomean** (Core `5/6` at `1.27×` · Real-World `6/14` at `1.08×`)

| Benchmark | Node v26.15.0 | Bun 1.4.5 | Kodra v0.8.0 JIT | vs V8 | vs Bun |
|---|---:|---:|---:|---:|---:|
| `01_sum_loop` | 11.31 ms | 11.33 ms | **3.95 ms** | **2.86×** | **2.87×** |
| `02_fib_recursive` | 75.04 ms | 46.58 ms | **39.45 ms** | **1.90×** | **1.18×** |
| `03_sieve_primes` | 3.88 ms | 4.01 ms | 4.01 ms | 0.97× | **1.00×** |
| `04_resumo_cobranca` | 2.28 ms | 0.82 ms | **1.37 ms** | **1.66×** | 0.60× |
| `05_convex_json_pipeline` | 3.73 ms | 4.54 ms | **3.63 ms** | **1.03×** | **1.25×** |
| `06_shapes_polymorphic` | 3.03 ms | 5.13 ms | 3.16 ms | 0.96× | **1.62×** |
| `07_json_large_payload` | 20.63 ms | 19.25 ms | **15.23 ms** | **1.35×** | **1.26×** |
| `08_regexp_log_parser` | 6.92 ms | 5.03 ms | **6.21 ms** | **1.11×** | 0.81× |
| `09_typed_array_binary` | 3.19 ms | 3.33 ms | **2.90 ms** | **1.10×** | **1.15×** |
| `10_async_promise_pipeline` | 1.53 ms | 1.08 ms | **1.08 ms** | **1.42×** | **1.00×** |
| `11_closures_higher_order` | 5.33 ms | 3.64 ms | **5.25 ms** | **1.02×** | 0.69× |
| `12_map_set_index_join` | 12.13 ms | 16.18 ms | **7.49 ms** | **1.62×** | **2.16×** |
| `13_string_template_builder` | 36.70 ms | 33.02 ms | **34.06 ms** | **1.08×** | 0.97× |
| `14_tree_ast_eval` | 12.89 ms | 7.77 ms | **11.58 ms** | **1.11×** | 0.67× |
| `15_array_sort_objects` | 20.95 ms | 19.55 ms | **3.78 ms** | **5.54×** | **5.17×** |
| `16_bigint_crypto_math` | 8.31 ms | 3.39 ms | **3.84 ms** | **2.16×** | 0.88× |
| `17_proxy_reactive_state` | 8.18 ms | 3.45 ms | **6.08 ms** | **1.35×** | 0.57× |
| `18_date_billing_schedule` | 9.76 ms | 5.33 ms | **4.04 ms** | **2.42×** | **1.32×** |
| `19_generator_stream_etl` | 4.48 ms | 4.16 ms | 4.99 ms | 0.90× | 0.83× |
| `20_typescript_real_service.ts` | 3.30 ms | 3.53 ms | 3.74 ms | 0.88× | 0.94× |

</details>

---

## Real-World npm Libraries & Steady-State Proof

Beyond internal benchmarks, `amage-kodra` is tested against **6 unmodified upstream npm libraries** (`R1..R6`) and **6 sustained 1s–6s workloads** (`L1..L6`) where V8 TurboFan and JSC FTL reach full tier-up. Full honest VPS + Desktop report: [`benchmarks/RESULTS_REALWORLD.md`](benchmarks/RESULTS_REALWORLD.md).

- **Parity (`./benchmarks/bench_realworld.sh --strict-parity`)**: **12 / 12 OK** on both VPS & Desktop (100% bit-for-bit checksum match with Node v26.15.0 & Bun 1.4.5 across `zod@4.6.7`, `marked@18.4.2`, `acorn@8.19.2`, `superjson@2.2.7`, `jose@6.3.1`, `yaml@2.9.1`, and `L1..L6`).
- **v0.8.0 VPS leap (AMD EPYC 32 vCPU, vs v0.6.1):** `R6_yaml` `1,542 → 757 ms` (**`2.04×`**, **`0.27×` V8 / `0.38×` Bun** · **35/35 = 100%** generators native + fused stack `yield*`), `R2_marked` `346 → 197 ms` (**`1.75×`**, **`0.37×` V8 / `0.42×` Bun**), `R3_acorn` `1,214 → 721 ms` (**`1.68×`**), `R4_superjson` `294 → 194 ms` (**`1.51×`**), `R1_zod` `229 → 178 ms` (**`1.28×`**, `0.26×` V8), `R5_jose` **`15.6 ms` (`2.64×` V8 / `1.67×` Bun)**, `L1_json` **`1.20×` V8**, `L2_join` **`1.19×` Bun**, `L6_crypto` **`7.47×` V8 / `4.73×` Bun** — **combined VPS `R1..R6 + L1..L6` geomean `0.50×` V8 / `0.47×` Bun**.
- **v0.8.0 Desktop steady-state leap (vs v0.7.0):**
  - **`L3_compiler_ast_walk` (`acorn`):** `7,414 ms → 2,427 ms` (**`3.05×` faster** — **`0.69×` V8 TurboFan / `0.63×` Bun JSC FTL**)
  - **`L4_markdown_template_render` (`marked`):** `20,909 ms → 7,536–7,639 ms` (**`2.74×–2.77×` faster**, cut **13.3 seconds**)
  - **`L5_zod_validation_burst` (`zod`):** `24,574 ms → 12,535 ms` (**`1.96×` faster vs v0.7.0 / `2.56×` vs v0.6.1**, fixed 1.68M-object metadata leak & eliminated `17.1M` iterator allocs)
  - **Steady-state `L1..L6` Desktop geomean:** **`0.78×` V8 TurboFan (`3 / 6` wins) / `0.74×` Bun JSC FTL (`2 / 6` wins)** — `L1_json` **`1.13×` V8**, `L2_join` **`1.07×` V8 / `1.30×` Bun**, `L6_crypto` **`7.69×` V8 / `7.30×` Bun**.
- **Honest next frontier (`v0.9`):** closing the remaining `3×–6×` steady-state gap on megamorphic class-heavy bundles (`marked`, `zod`, `yaml`) with a dedicated `KodraCallConv` + compact Maglev-style SSA MIR with interprocedural escape analysis and polymorphic method-body inlining.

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
| Core ES2025/2026 Language & Built-ins | 18 | **33,613 / 34,362** | **97.82%** | 7.51 s |
| ES2025/2026 Pillars (`TypedArray`, `BigInt`, `Proxy`, `Weak*`, ESM) | 13 | **4,503 / 4,547** | **99.03%** | 1.53 s |
| **Total Official TC39 Test262 (31 ES Suites)** | **31** | **38,116 / 38,909** | **97.96%** | **9.04 s** |
| Pure-Rust ECMA-402 `intl402` (8 Suites) | 8 | **860 / 1,033** | **83.25%** (`89.4%` ex-Temporal) | 0.31 s |

- Async (`$DONE`) conformance: **5,181 / 5,234 (`98.99%`)**.
- **7 suites at `100.00%`**: `Boolean`, `Math`, `ArrayBuffer`, `SharedArrayBuffer`, `DataView`, `Uint8Array`, `Reflect` (plus `GeneratorPrototype` **61/61 = `100.00%`**).
- Workspace test suite (`cargo nextest run --release --workspace`): **540 / 540 PASS** in **0.82 s** (**0 compiler warnings**).

<details>
<summary><strong>View per-suite breakdown (all 39 TC39 Test262 suites)</strong></summary>

<br/>

#### 18 Core Suites (`33,613 / 34,362` = `97.82%`)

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
# Run all 540 workspace tests (0 warnings)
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
- **v0.9 Next Frontier:** dedicated `KodraCallConv` + compact Maglev-style SSA MIR with interprocedural escape analysis and polymorphic method-body inlining to close the remaining gap on `marked`, `zod`, and `yaml`.
- **Close remaining edge cases:** `Temporal` (TC39 Stage 3/4) and UTF-16 lone-surrogate WTF-8 preservation.

---

## License

Apache-2.0 — see [LICENSE](LICENSE).

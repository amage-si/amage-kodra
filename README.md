<p align="center">
  <img src="assets/logo.svg" alt="amage-kodra logo" width="104" height="104" />
</p>

<h1 align="center">amage-kodra</h1>

<p align="center">
  <strong>A from-scratch, 4-tier zero-Cranelift JavaScript &amp; TypeScript engine in Rust.</strong><br/>
  Built by <strong>AMAGE Systems Infrastructure</strong> for multi-tenant serverless isolates, embedded Convex backends, and WebAssembly AOT.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/release-v0.13.1-FF2E4D?style=flat-square" alt="v0.13.1" />
  <img src="https://img.shields.io/badge/Test262-99.04%25%20(31%20ES%20suites)-2EA043?style=flat-square" alt="Test262 99.04%" />
  <img src="https://img.shields.io/badge/tests-1%2C520%20passed%20%C2%B7%200%20warnings-0EA5E9?style=flat-square" alt="1,520 tests" />
  <img src="https://img.shields.io/badge/license-Apache--2.0-3B82F6?style=flat-square" alt="Apache-2.0" />
</p>

<p align="center">
  <a href="#benchmarks-v0130-baseline">Benchmarks</a> &middot;
  <a href="#convex-c15--production-fleet-v0130-baseline">Convex C15 &amp; Production</a> &middot;
  <a href="#hardening--standards">Hardening &amp; Test262</a> &middot;
  <a href="#quick-start">Quick Start</a> &middot;
  <a href="#architecture">Architecture</a> &middot;
  <a href="benchmarks/RESULTS_V013.md">Full v0.13.0 Report</a>
</p>

<br/>

<p align="center">
  <img src="assets/benchmarks.svg" alt="amage-kodra v0.13.0 baseline benchmark and telemetry summary" width="940" />
</p>

---

## What's New in `v0.13.1`

- **ECMA-262 Correctness & Multi-Tier Parity Patch:**
  - Fixed `JSON.stringify` own-key ordering (integer indices ascending before string keys per `OrdinaryOwnPropertyKeys`) and **sparse array / inherited element lookup** (e.g., `Array.prototype[0]` when no replacer is provided).
  - Fixed live `Map`/`Set` iterators and `forEach` semantics after `.clear()` followed by re-insertion.
  - Fixed UTF-16 / WTF-16 string spread parity (surrogate pairs, lone surrogates, and noncharacter `U+FDD0`) across Interpreter, Baseline, Apex, and Turbo tiers.
  - Added the reproducible zero-dependency differential suite [`benchmarks/convex_invariants.mjs`](benchmarks/convex_invariants.mjs) against live Node V8.
  - Cleaned hardcoded local paths and anonymized private deployment/host identifiers in public repository files (license remains **Apache-2.0**).
- **Verified on `v0.13.1`:** **`1,520 / 1,520`** workspace tests (`0` warnings), **`38,534 / 38,909` (`99.04%`)** TC39 Test262 across 31 ES suites (`0` regressions, `0` crashes, `0` diffs across `--no-jit`, `--jit`, and `KODRA_TURBO=all`), **`0/0/0`** diffs on `benchmarks/convex_invariants.mjs` (`--edge` + 3 seeds × `9,216` rows), and **`0`** failures on `scripts/diff_fuzz.mjs` (`6,342` runs, `~3.44M` assertions).

### `v0.13.0` Baseline Highlights *(Historical — 2026-12-30)*

- **100% Pure 4-Tier Zero-Cranelift Engine:** 14 Rust crates (`0` Cranelift deps, `1,509/1,509` workspace tests at `v0.13.0`, `0` warnings) spanning Interpreter → Tier-1 Baseline (`kodra-baseline`) → Tier-2 Apex (`kodra-apex`) → Tier-3 Whole-Function CFG-SSA (`kodra-turbo` + PEA v6) over our zero-dep x86-64 emitter (`kodra-x64`).
- **Standalone Performance (`v0.13.0` on 32-vCPU AMD EPYC Linux):** **`1.90×` geomean vs Node 26 LTS** across `01..20` (`18/20` wins · Core `6/6` at **`2.61×`**), **`13.16×`** faster native TS cold startup (`5.00 ms`), and **`+24%`** gain on unmodified real-world npm + steady-state suites (`R1..R6 + L1..L6` at **`0.81×` V8 / `0.80×` Bun**, `12/12` parity).
- **Production Hardening (`v0.13.0`):** TC39 Test262 reached **`99.04%`** across 31 ES suites (**`98.98%`** Core 18, **14 suites at `100%`**, `0` crashes, `0` JIT divergences), `105/105` adversarial JIT torture, `0/27` compiler audit findings, `39/39` real-world bundles (`stripe`, `ai-sdk`, `better-auth`, `jose`, `@convex-dev/auth`, `node-forge`, `handlebars`, `zod`, `pdf-lib`), full constant-time WebCrypto (`RSA`/`ECDSA`/`ECDH`/`Ed25519`/`X25519`/`AES-KW`) and WinterCG (`EventTarget`/`FormData`/Streams/`Intl.Segmenter`).
- **`OBS-RSS-01` Memory Architecture (`v0.13.0`):** Immutable `Arc<ChunkCode>`/`Arc<SourceFile>` sharing, `FrozenInterner`, `PackedObjects`, `MADV_NOHUGEPAGE` on RWX slabs, `CompiledModuleCache`, and compact `RequestCheckpoint` cut 48-VM RSS by **`-58.5%`** (`2,040 → 846 MiB`), RWX memory by **`-98.1%`** (`98.0 → 1.88 MiB`), and warm startup by **`7.08×`** — with a single VM running below V8 (`586 vs 620 MiB`).
- **Convex C15 & Production Fleet (`v0.13.0` Baseline):** **`1,522 req/s`** at 100u (**`4.05×` V8**, `-216 MiB` RAM vs V8), **`1,411 req/s`** at 200u, **`7.8 ms`** 1u geomean (**`3.50×` V8**), `0` V8 fallbacks, and **`-56%` to `-89%`** RAM drops measured across **`14 / 14`** databases on the `v0.13.0` baseline (`0` errors).

---

## Benchmarks (`v0.13.0` Baseline)

Measured on an idle **32-vCPU AMD EPYC Linux host** (`Linux 7.0.14`, `v0.13.0` benchmark baseline) against **Node.js `v26.15.0` Active LTS (V8)** and **Bun `1.4.5` (JSC)** with **100% bit-for-bit checksum parity**. See full per-workload tables, blind suite details, and methodology in [**`benchmarks/RESULTS_V013.md`**](benchmarks/RESULTS_V013.md).

| Suite | Scope | Parity | Kodra v0.13.0 vs Node 26 (V8) | vs Bun 1.4.5 (JSC) | Standout Results |
|---|---|:---:|---:|---:|---|
| **Cold Startup** | JS & Native TS (`15` runs) | OK | **`7.70×` JS · `13.16×` TS** | **`3.28×` · `3.11×`** | `4.51 ms` JS · `5.00 ms` TS |
| **Core (`01..06`)** | Loops, recursion, shapes, JSON | `6/6` | **`2.61×` (`6/6` wins)** | **`1.98×` (`5/6`)** | `03_sieve 5.90×`, `02_fib 4.55×`, `01_sum 3.47×` |
| **Real-World (`07..20`)** | RegExp, sort, Date, Map, Gen, TS | `14/14` | **`1.66×` (`12/14` wins)** | **`1.13×` (`8/14`)** | `15_sort 9.58×`, `18_date 3.87×`, `20_ts 1.66×` |
| **Overall (`01..20`)** | Full 20-workload suite | **`20/20`** | **`1.90×` (`18/20` wins)** | **`1.33×` (`13/20`)** | Narrow misses: `09_typed_array`, `10_async` *(strict spec)* |
| **npm Libraries (`R1..R6`)** | `zod`, `marked`, `acorn`, `superjson`, `jose`, `yaml` | **`6/6`** | **`0.70×`** *(+27% vs v0.12)* | **`0.70×`** | `R5_jose 2.53×`, `R3_acorn -47%`, `R6_yaml 0.91×` Bun |
| **Steady-State (`L1..L6`)** | Sustained 1s–6s workloads | **`6/6`** | **`0.93×`** *(+21% vs v0.12)* | **`0.91×`** | `L6_crypto 7.45×`, `L1_json 1.76×` V8 / `1.07×` Bun |
| **Blind Suite (`B1..B6`)** | Untuned `valibot`, `dayjs`, `immer`, `lodash`, `papaparse`, `postcss` | **`6/6`** | **`0.31×`** | **`0.29×`** | `B5_papaparse 0.56×`, `B3_immer 0.40×` |

---

## Convex C15 & Production Fleet (`v0.13.0` Baseline)

Measured on the `v0.13.0` baseline embedded inside self-hosted Convex C15 (Turso + Fresh LLVM IR PGO, `0` V8 isolates loaded, `10/10` SHA-256 parity):

| Benchmark (12k-SKU Full-Stack Matrix) | Turso + V8 | **Turso + Kodra (`v0.13.0`)** | Gain vs V8 |
|---|---:|---:|---:|
| **Cold 10-Query Tab** | 148.9 ms | **94.3 ms** | **`1.58×` faster** |
| **1-User Geomean (`S1..S11`)** | 27.3 ms | **7.8 ms** | **`3.50×` faster** (`11/11` wins) |
| **Warm 10-Query Tab (`S9`)** | 122.9 ms | **20.9 ms** | **`5.88×` faster** |
| **50 Concurrent Users** (`req/s` · Read p95 · RSS) | 355/s · 677ms · 2,117 MiB | **1,242/s · 94ms · 2,040 MiB** | **`3.50×` throughput · `-77 MiB`** |
| **100 Concurrent Users** (`req/s` · Read p95 · RSS) | 376/s · 1,120ms · 2,334 MiB | **1,522/s · 228ms · 2,118 MiB** | **`4.05×` throughput · `-216 MiB`** |
| **200 Concurrent Users Stress** (`req/s` · RSS) | — | **1,411/s · 2,073 MiB** | `0` V8 fallbacks |
| **Realworld Gate (`--scale=full`, `5/5` SHA-256)** | 902.1 ms | **318.6 ms** | **`2.83×` faster** |

### `OBS-RSS-01` & Production Database Telemetry (`v0.13.0` Baseline · `14 / 14` DBs · `0` Errors)

| Workload / Production Deployment Profile | Before | **Kodra (`v0.13.0`)** | Delta |
|---|---:|---:|---:|
| **116-Module ERP `L100` (48 cached VMs benchmark)** | 2,040 MiB *(98 MiB RWX)* | **846 MiB** *(1.88 MiB RWX)* | **`-58.5%` RSS · `-98.1%` RWX · `7.08×` warm** |
| **E-Commerce PROD** (`35 GB` physical) | 3,075 MiB | **1,221 MiB** | **`-60.3%`** (`0` errors) |
| **116-Module ERP PROD** (V8 → Kodra) | 740 MiB *(V8)* | **231 MiB** | **`-68.8%`** (`0` V8 fallbacks) |
| **Commercial ERP PROD** (`30 GB`, `2.23M` docs + `Triggers`) | 1,109 MiB | **482 MiB** | **`-56.5%`** (`0` errors) |
| **Media & Blobs PROD** (`21 GB` blobs) | 579 MiB | **206 MiB** | **`-64.4%`** (`0` errors) |
| **Retail App PROD** | 317 MiB | **35 MiB** | **`-89.1%`** (`0` errors) |

*Full 14-database `v0.13.0` baseline breakdown and E2E crash/durability gates in [`benchmarks/RESULTS_V013.md`](benchmarks/RESULTS_V013.md).*

---

## Hardening & Standards

| Pillar | Verified Status (`v0.13.0`) |
|---|---|
| **TC39 Test262 (31 ES Suites)** | **`38,534 / 38,909` (`99.04%`)** — Core 18 **`98.98%`** (`34,010/34,362`) + 13 Pillars **`99.49%`** (`4,524/4,547`), **14 suites at `100%`**, `0` crashes, `0` timeouts, **`0` diffs** across `--jit`, `KODRA_TURBO=all`, and `--no-jit`. Pure-Rust `intl402` (9 suites incl. `Intl.Segmenter`): **`931 / 1,112` (`83.72%`)**. |
| **Fuzzing & Torture Suites** | **`1,509/1,509`** workspace tests (`0` warnings), **`105/105`** adversarial JIT torture (`420/420` across 4 modes), **`0/27`** open compiler-audit issues, **`6,342`** `diff_fuzz` runs (`~3.43M` assertions, `0` fails), **`4,000`** `grammar_fuzz` programs (`0` JIT bugs). |
| **Real-World Ecosystem Bundles** | **`39 / 39`** unmodified production bundles passing (`stripe`, `ai-sdk`, `better-auth`, `jose`, `@convex-dev/auth`, `node-forge`, `handlebars`, `zod`, `pdf-lib`). |
| **WebCrypto & WinterCG** | Audited constant-time RustCrypto (`RSA-OAEP`/`RSA-PSS`/`RSASSA-PKCS1-v1_5`, `ECDSA`/`ECDH`, `Ed25519`/`X25519`, `AES-GCM`/`CBC`/`CTR`/`KW`, `HMAC`, `PBKDF2`, `HKDF`), WHATWG `URL`, `EventTarget`, `FormData`, `Headers`/`Request`/`Response`/`Blob`/`File`, Web Streams, `TextDecoder` streaming, `structuredClone`, pure-Rust `Intl`. |
| **Multi-Tenant Serverless Sandbox** | Uncatchable cross-thread `InterruptHandle`, CPU `timeout_ms`, fuel & `max_heap_bytes` caps, anti-ReDoS Native x64 + RE# linear-time RegExp, `BaseRuntimeImage`, `CompiledModuleCache`, and compact delta `RequestCheckpoint` (`~80 µs` reset preserving JIT & ICs). |

---

## Quick Start

```bash
# Build the release CLI (100% zero-Cranelift 4-tier engine)
cargo build --release --bin kodra

# Run JavaScript or TypeScript natively (single-pass type erasure + type hints)
./target/release/kodra app.ts
./target/release/kodra eval --ts "const add = (a: number, b: number): number => a + b; add(20, 22)"

# Profile hot functions, JIT tiers, inline caches & GC pauses
./target/release/kodra profile app.ts --top 10

# Execute untrusted code in a hardened sandbox (human or --json)
./target/release/kodra eval --sandbox --timeout-ms 50 --max-heap-mb 32 --json "while (true) {}"

# Static check, parallel test runner, Wasm AOT compilation & error reference
./target/release/kodra check src/ --json
./target/release/kodra test --timeout 5000 --json
./target/release/kodra wasm build handler.ts -o handler.wasm --mode dynamic --json
./target/release/kodra explain KODRA_E8001
```

---

## Architecture

A 14-crate pure-Rust workspace (~340k src / 434k total LOC, `0` circular dependencies, `0` Cranelift):

| Layer | Crates | Role |
|---|---|---|
| **Frontend & IR** | `kodra-ts`, `kodra-lexer`, `kodra-parser`, `kodra-ast`, `kodra-diag`, `kodra-bytecode` | Single-pass TS erasure + type hints, ES2025/2026 parser (`MAX_PARSE_DEPTH` DoS-safe), fixed 8-byte register ISA, immutable `Arc<ChunkCode>` + lazy 4-way PICs. |
| **VM & Memory** | `kodra-vm` | 8B NaN-boxed `Value`, 64B `JsObject` + `PackedObjects`, Immix bump nursery + `HBT-64` card table + single-pass zero-read sweep, `L2-TDM` SSE2 shapes, `FrozenInterner` (`Arc<str>`), `StringBumpArena`, Native x64 + RE# RegExp, WebCrypto, WinterCG, pure-Rust `Intl`, delta `RequestCheckpoint`. |
| **Tier-1 Baseline** | `kodra-baseline`, `kodra-x64` | Single-pass Deegen x86-64 JIT (`7–22 µs/chunk`), mid-loop OSR, sync/async generator JIT, derived constructors, `MADV_NOHUGEPAGE` `ExecMem` (32 MiB cap). |
| **Tier-2 Apex** | `kodra-apex` | Shape-supercompiler + O(N) direct x86-64 loop compiler, SSE2/SSE4.1 numeric kernels, dynamic-upvalue `MicroInline`, `BB-ShapeCSE`, `VirtualMatch`. |
| **Tier-3 Turbo** | `kodra-turbo` | Whole-function CFG-SSA (`BlockParam` IR), dominator GVN, polymorphic `ShapeSwitch`, effect lattice, PEA v6 (`DeoptMatPlan` + Escape Min-Cut), linear-scan x86-64 codegen. |
| **Wasm AOT & Tooling** | `kodra-wasm-aot`, `kodra-cli`, `kodra-test262` | Standalone & Wasmtime 51 `DynamicHost` `.wasm` AOT compiler, agent-ready JSON CLI (`run`/`eval`/`profile`/`check`/`test`/`wasm`/`repl`), parallel TC39 Test262 runner. |

---

## Reproducing & Documentation

```bash
cargo nextest run --release --workspace                        # Full workspace test suite
node benchmarks/convex_invariants.mjs --edge                   # Differential edge invariants vs Node
node benchmarks/convex_invariants.mjs --seed=20261231 --rows=384 # Multi-tier differential matrix
./benchmarks/bench_report.sh --no-interp                       # 01..20 + cold JS/TS startup vs Node & Bun
./benchmarks/bench_realworld.sh --strict-parity                # R1..R6 npm libs + L1..L6 steady-state
./benchmarks/bench_blind.sh --strict-parity                    # B1..B6 blind npm libraries
./target/release/kodra-test262                                 # Official TC39 Test262 (Core 18)
```

- **Full Benchmark & Production Reports:** [**`v0.13.0`**](benchmarks/RESULTS_V013.md) · [`v0.12.0`](benchmarks/RESULTS_V012.md) · [`v0.11.0`](benchmarks/RESULTS_V011.md) · [`v0.10.0`](benchmarks/RESULTS_V010.md)
- **Next Milestone (`v0.14.0`):** `new Class()` fast paths, `for..in` `EnumCache`, closure/upvalue allocation elision, `10_async` microtask fast-path, `Intl.NumberFormat` caching, and pushing `R1..R6` / `B1..B6` past `1.0×` V8.

---

## License

Apache-2.0 — see [LICENSE](LICENSE).

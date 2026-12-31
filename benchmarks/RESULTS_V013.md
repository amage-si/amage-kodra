# amage-kodra v0.13.0 — Production-Hardened 4-Tier Engine Benchmark & Validation Report (2026-12-30)

> **`v0.13.1` Patch Note (2026-12-31):** `v0.13.1` is a correctness patch on top of `v0.13.0` that fixes `JSON.stringify` own-key ordering and sparse array / inherited element lookup, live `Map`/`Set` iterators and `forEach` after `.clear()` + re-insertion, and UTF-16/WTF-16 spread parity across all JIT tiers, adds the reproducible `benchmarks/convex_invariants.mjs` differential gate, and anonymizes deployment/host identifiers below without altering the historical `v0.13.0` benchmark tables.

**`amage-kodra v0.13.0`** marks the transition from a benchmark-proven engine to a **production-hardened, multi-tenant JavaScript & TypeScript runtime** running live across **14/14 production and development Convex databases** with **zero errors** and **zero V8 fallbacks**.

Between `v0.12.0` (`19daa12`) and `v0.13.0` (built on `234e5fe`), the engine received four major engineering waves:
1. **100% Pure Zero-Cranelift Workspace (`14` Rust crates, `339.9k` src / `433.7k` total LOC, `0` warnings):** the legacy `kodra-jit` Cranelift crate was removed completely; `kodra-baseline` (Tier-1) → `kodra-apex` (Tier-2) → `kodra-turbo` (Tier-3 CFG-SSA + PEA v6) over `kodra-x64` is the entire native compiler stack.
2. **Production Hardening:** **1,509 / 1,509** workspace tests green (`+679` vs `v0.12.0`), **34 real-world bugs** caught and fixed via differential fuzzing and live app torture, **105/105** adversarial JIT soundness tests across 4 tiers, **0/27** remaining compiler-audit issues, **39/39** real npm/auth/crypto bundles passing, TC39 Test262 Core jumping to **`98.98%`** (**`99.04%`** across all 31 ES suites, **`14` suites at `100.00%`**, `0` crashes, `0` JIT divergences), plus complete constant-time WebCrypto (`RSA`/`ECDSA`/`ECDH`/`Ed25519`/`X25519`/`AES-KW`) and WinterCG (`EventTarget`/`FormData`/Streams/`Intl.Segmenter`).
3. **`OBS-RSS-01` Memory & Warm-Start Architecture:** immutable `Arc<ChunkCode>`, `Arc<SourceFile>`, `FrozenInterner` (`Arc<str>`), `PackedObjects`, `Arc<[Atom]>`, `MADV_NOHUGEPAGE` on `ExecMem` RWX slabs and `ObjectsArena`, `CompiledModuleCache`, `WorkerVmScratch`, compact `RequestCheckpoint`, and optional byte-budget pool caps — cutting 48-VM RSS by **`-58.5%`** (`2,040 → 846 MiB`), RWX memory by **`-98.1%`** (`98.0 → 1.88 MiB`), and warm startup by **`7.08×`** (`10.69s → 1.51s`).
4. **Convex C15 Embedded Backend (Turso + Fresh LLVM IR PGO):** **`1,522.5 req/s`** at 100u (**`4.05×` V8**, `-216 MiB` RAM vs V8), **`1,411.1 req/s`** at 200u, **`7.8 ms`** 1u geomean (**`3.50×` V8**), **`0`** V8 fallbacks, and **`-38.7%` to `-89.1%`** live production RAM reduction across production databases.

---

## 1. Standalone Benchmarks `01..20` & Cold Startup (32-vCPU AMD EPYC Linux)

Freshly measured on an idle **32-vCPU AMD EPYC Linux host** (`AMD EPYC Processor`, 32 vCPU, `Linux 7.0.14`, idle `loadavg 1.17 → 1.12`) comparing **`kodra 0.13.0` (4-Tier Turbo Zero-Cranelift)**, **Node.js `v26.15.0` Active LTS (V8)**, and **Bun `1.4.5` (JSC)** with **100% checksum parity (`20/20` OK)**. Median of 5 alternating runs (`performance.now()`, excluding warmup); cold startup = median of 15 alternating spawns.

> **vs Node v26.15.0 LTS (V8):** **`18 / 20` wins**, **`1.90×` overall geomean** (Core `01..06`: **`6 / 6` at `2.61×`** · Real-World `07..20`: **`12 / 14` at `1.66×`**)
> **vs Bun 1.4.5 (JSC):** **`13 / 20` wins**, **`1.33×` overall geomean** (Core `01..06`: **`5 / 6` at `1.98×`** · Real-World `07..20`: **`8 / 14` at `1.13×`**)

| Benchmark | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra v0.13.0 (ms) | V8 / Kodra | Bun / Kodra | Parity |
|---|---:|---:|---:|---:|---:|:---:|
| `01_sum_loop` — 50M i32 loop | 27.75 | 24.57 | **8.00** | **3.47x** | **3.07x** | OK |
| `02_fib_recursive` — `fib(36)` | 221.02 | 143.70 | **48.55** | **4.55x** | **2.96x** | OK |
| `03_sieve_primes` — sieve up to 200k | 9.50 | 5.54 | **1.61** | **5.90x** | **3.44x** | OK |
| `04_resumo_cobranca` — 20k × 25 billing | 4.86 | 2.15 | **2.98** | **1.63x** | 0.72x | OK |
| `05_convex_json_pipeline` — JSON map/filter | 10.85 | 9.14 | **7.20** | **1.51x** | **1.27x** | OK |
| `06_shapes_polymorphic` — polymorphic IC | 9.74 | 14.83 | **7.12** | **1.37x** | **2.08x** | OK |
| `07_json_large_payload` — 1.4 MB JSON | 75.74 | 70.46 | **50.59** | **1.50x** | **1.39x** | OK |
| `08_regexp_log_parser` — 18k log lines | 19.31 | 14.84 | **7.71** | **2.50x** | **1.92x** | OK |
| `09_typed_array_binary` — CRC32 + `Float64Array` | 7.77 | 8.31 | 9.87 | 0.79x | 0.84x | OK |
| `10_async_promise_pipeline` — async/await | 6.66 | 2.27 | 7.00 | 0.95x | 0.32x | OK |
| `11_closures_higher_order` — closures & HOFs | 13.64 | 8.99 | **12.57** | **1.09x** | 0.72x | OK |
| `12_map_set_index_join` — 50k × 10k join | 43.94 | 47.37 | **30.04** | **1.46x** | **1.58x** | OK |
| `13_string_template_builder` — HTML templates | 92.41 | 107.36 | **82.05** | **1.13x** | **1.31x** | OK |
| `14_tree_ast_eval` — AST eval + GC stress | 27.21 | 18.74 | **21.25** | **1.28x** | 0.88x | OK |
| `15_array_sort_objects` — 30k × 4 object sort | 49.13 | 43.36 | **5.13** | **9.58x** | **8.45x** | OK |
| `16_bigint_crypto_math` — 256-bit `BigInt` | 26.60 | 9.76 | **15.90** | **1.67x** | 0.61x | OK |
| `17_proxy_reactive_state` — `Proxy` + `WeakMap` | 34.16 | 12.34 | **27.65** | **1.24x** | 0.45x | OK |
| `18_date_billing_schedule` — `Date` + ISO-8601 | 34.68 | 13.88 | **8.97** | **3.87x** | **1.55x** | OK |
| `19_generator_stream_etl` — 60k generator ETL | 16.60 | 12.32 | **11.07** | **1.50x** | **1.11x** | OK |
| `20_typescript_real_service.ts` — native TS | 11.94 | 10.05 | **7.18** | **1.66x** | **1.40x** | OK |

### Cold Process Startup (32-vCPU AMD EPYC Linux, median of 15 runs)

| Workload | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra v0.13.0 JIT (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra |
|---|---:|---:|---:|---:|---:|---:|
| `eval "1+1"` (JS) | 34.71 | 14.80 | **4.51** | 4.79 | **7.70x** | **3.28x** |
| `run small.ts` (Native TS) | 65.81 | 15.56 | **5.00** | 4.76 | **13.16x** | **3.11x** |

> **Honest note on `v0.12.0 → v0.13.0` standalone deltas:** `06_shapes_polymorphic` (`7.58 → 7.12 ms`, **`1.37×` V8**) and `20_typescript_real_service.ts` (`9.05 → 7.18 ms`, **`1.66×` V8**) got faster. Two benchmarks narrowed below `1.0×` due to deliberate spec-conformance fixes: **`10_async_promise_pipeline`** (`0.95×` V8) removed an illegal synchronous `await` bypass (`BUG-17`) so Promise microtask ordering strictly follows ECMA-262 / Promises/A+; **`09_typed_array_binary`** (`0.79×` V8) reflects added JIT soundness guards (`BUG-14` hole checks and `OBS-RSS-01` lazy feedback metadata). Both are prioritized for zero-cost recovery in `v0.14.0`.

---

## 2. Unmodified Real-World npm Libraries (`R1..R6`) & Steady-State (`L1..L6`)

Freshly measured on the **32-vCPU AMD EPYC Linux host** (`--strict-parity`, `loadavg 0.94–1.33`, median of 5 runs for `R1..R6` and 3 runs for `L1..L6`). Combined geomean jumped **`+24.6%` vs V8** and **`+23.1%` vs Bun** compared to `v0.12.0` (`0.65× → 0.81×` V8, `0.65× → 0.80×` Bun), with **`12 / 12` exact bit-for-bit parity**.

| Benchmark | Library / Workload | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra v0.13.0 (ms) | V8 / Kodra | Bun / Kodra | vs v0.12.0 | Parity |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| `R1_zod_schema_validation` | `zod@4.6.7` | 38.01 | 42.52 | 56.77 | 0.67x | 0.75x | **-29.6%** | OK |
| `R2_marked_markdown_render` | `marked@18.4.2` | 58.37 | 73.33 | 115.85 | 0.50x | 0.63x | +12.1% | OK |
| `R3_acorn_js_ast_parse` | `acorn@8.19.2` | 96.22 | 74.40 | 246.18 | 0.39x | 0.30x | **-47.0%** | OK |
| `R4_superjson_rich_serde` | `superjson@2.2.7` | 34.04 | 30.84 | 55.80 | 0.61x | 0.55x | **-42.2%** | OK |
| `R5_jose_jwt_webcrypto` | `jose@6.3.1` | 37.17 | 24.82 | **14.71** | **2.53x** | **1.69x** | +3.5% | OK |
| `R6_yaml_config_serde` | `yaml@2.9.1` | 160.53 | 251.54 | 275.78 | 0.58x | 0.91x | **-43.5%** | OK |
| `L1_json_http_service` | 500k JSON enrich | 6256.41 | 3789.33 | **3546.62** | **1.76x** | **1.07x** | **-28.8%** | OK |
| `L2_relational_join_stream` | 450×60k hash-join | 5129.51 | 7739.25 | **6219.27** | 0.82x | **1.24x** | **-5.6%** | OK |
| `L3_compiler_ast_walk` | `acorn` AST + GC | 2320.53 | 3348.89 | 4543.84 | 0.51x | 0.74x | **-29.8%** | OK |
| `L4_markdown_template_render` | `marked` GFM render | 7150.51 | 9149.33 | 19935.41 | 0.36x | 0.46x | +20.3% | OK |
| `L5_zod_validation_burst` | 4,800×256 `zod` | 7284.40 | 5608.62 | 22001.84 | 0.33x | 0.25x | **-48.4%** | OK |
| `L6_crypto_jwt_verify` | 54k `crypto.subtle` | 4506.02 | 3084.04 | **604.43** | **7.45x** | **5.10x** | +8.8% | OK |

> **Summary (`12/12` strict parity OK):**
> - **`R1..R6`:** **`0.70×` V8 / `0.70×` Bun** (up from `0.55× / 0.56×` in `v0.12.0`).
> - **`L1..L6`:** **`0.93×` V8 / `0.91×` Bun** (up from `0.77× / 0.74×` in `v0.12.0`; beats both V8 and Bun on `L1_json_http_service` and `L6_crypto_jwt_verify`, beats Bun on `L2_relational_join_stream`).
> - **Combined `R+L` (`12` workloads):** **`0.81×` V8 / `0.80×` Bun** (up from `0.65× / 0.65×`).

---

## 3. Blind Real-World npm Libraries (`B1..B6`)

Untouched upstream npm libraries added specifically as an out-of-distribution generalization suite (never micro-tuned against). Freshly measured on the **32-vCPU AMD EPYC Linux host** (`--strict-parity`, `loadavg 1.27 → 1.38`, median of 5 runs):

| Benchmark | Library | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra v0.13.0 (ms) | V8 / Kodra | Bun / Kodra | Parity |
|---|---|---:|---:|---:|---:|---:|:---:|
| `B1_valibot_schema_validation` | `valibot@1.6.0` | 139.58 | 110.08 | 390.92 | 0.36x | 0.28x | OK |
| `B2_dayjs_date_calendar` | `dayjs@1.11.23` | 183.16 | 162.60 | 871.50 | 0.21x | 0.19x | OK |
| `B3_immer_immutable_state` | `immer@11.2.26` | 132.22 | 153.74 | 334.09 | 0.40x | 0.46x | OK |
| `B4_lodash_data_transforms` | `lodash-es@4.18.1` | 125.74 | 102.26 | 575.07 | 0.22x | 0.18x | OK |
| `B5_papaparse_csv_etl` | `papaparse@5.7.2` | 98.15 | 73.27 | 173.98 | 0.56x | 0.42x | OK |
| `B6_postcss_css_ast` | `postcss@8.5.35` | 85.62 | 116.21 | 385.62 | 0.22x | 0.30x | OK |

> **Blind Suite Summary (`6/6` strict parity OK):** **`0.31×` V8 / `0.29×` Bun**. Primary gap drivers are isolated for `v0.14.0`: `new Class()` fast paths, `for..in` `EnumCache`, closure/upvalue allocation overhead, and `Intl.NumberFormat` caching.

---

## 4. "Avião" Hardening & Official TC39 Test262 Conformance

### 4.1 Hardening & Correctness Gates (`v0.13.0`)

| Verification Gate | Result | Scope & Evidence |
|---|---|---|
| **Workspace Test Suite (`cargo nextest --release`)** | **`1,509 / 1,509` PASS** | All 14 crates, **0 compiler warnings** (`+679` tests vs `v0.12.0`, incl. 5 `aviao_*` torture suites & `OBS-RSS-01` tests) |
| **TC39 Test262 (31 ES Suites)** | **`38,534 / 38,909` (`99.04%`)** | Core 18 **`98.98%`** + 13 ES2025/2026 Pillars **`99.49%`**, **14 suites at `100.00%`**, `0` crashes / `0` timeouts / `0` JIT diffs |
| **Adversarial JIT Torture (`aviao6_jit_soundness`)** | **`105 / 105` (`420/420` across 4 modes)** | Identical across `COLD` (`--no-jit`), `AUTO`, `TURBO_OFF`, and `TURBO_ALL` vs V8 |
| **Differential Fuzzer (`scripts/diff_fuzz.mjs`)** | **`0` failures** | `6,342` executions (`~3.43M` assertions across 12 families × 3 modes vs Node V8) |
| **Grammar Fuzzer (`scripts/grammar_fuzz.mjs`)** | **`0` JIT bugs** | `4,000` randomized JS programs across 4 execution modes |
| **Compiler Soundness Audit** | **`0 / 27` open** | All 27 compiler/scope/TDZ/class-field/`super` findings resolved and regression-tested |
| **Real-World npm/Auth/Crypto Bundles (Fleet 1B)** | **`39 / 39` PASS** | `stripe`, `ai-sdk`, `better-auth`, `jose`, `@convex-dev/auth`, `node-forge`, `handlebars`, `zod`, `pdf-lib`, etc. |
| **WebCrypto & WinterCG Coverage** | **Full Spec Coverage** | Constant-time RustCrypto `RSA-OAEP`/`RSA-PSS`/`RSASSA-PKCS1-v1_5`/`ECDSA`/`ECDH`/`Ed25519`/`X25519`/`AES-GCM`/`AES-CBC`/`AES-CTR`/`AES-KW`/`HMAC`/`PBKDF2`/`HKDF`, `EventTarget`, `FormData`, Web Streams, `TextDecoder` streaming, `Intl.Segmenter` |

### 4.2 Official TC39 Test262 Breakdown (`v0.13.0`, `--timeout-ms 5000`, `0` skipped / `0` timeouts / `0` crashes / `0` panics)

| Test Set | Suites | Passed / Total | Pass Rate | Parity (`--jit` = `KODRA_TURBO=all` = `--no-jit`) |
|---|---:|---:|---:|:---:|
| Core ES2025/2026 Language & Built-ins | 18 | **34,010 / 34,362** | **98.98%** | **Exact (`0` diffs)** |
| ES2025/2026 Pillars (`TypedArray`, `BigInt`, `Proxy`, `Weak*`, ESM) | 13 | **4,524 / 4,547** | **99.49%** | **Exact (`0` diffs)** |
| **Total Official TC39 Test262 (31 ES Suites)** | **31** | **38,534 / 38,909** | **99.04%** | **`+396` vs v0.12.0 (`14` suites @ `100%`)** |
| Pure-Rust ECMA-402 `intl402` (incl. `Intl.Segmenter`) | 9 | **931 / 1,112** | **83.72%** (`88.84%` ex-Temporal) | `0` crashes / `0` timeouts |

*(Note: When also including 6 extra built-in pillar directories used in the extended CI gate — 19 pillar suites totaling `4,411 / 4,644 = 94.98%` — combined Core + 19 Pillars stands at `38,421 / 39,006 = 98.50%` with `0` crashes and `0` JIT diffs.)*

<details>
<summary><strong>View all 40 per-suite TC39 Test262 results (18 Core + 13 Pillars + 9 intl402)</strong></summary>

<br/>

#### 18 Core Suites (`34,010 / 34,362` = `98.98%`, `6` suites at `100.00%`)

| Suite | Evaluated | Passed | Failed | Pass % |
|---|---:|---:|---:|---:|
| `built-ins/Boolean` | 51 | 51 | 0 | **100.00%** |
| `built-ins/JSON` | 166 | 166 | 0 | **100.00%** |
| `built-ins/Map` | 204 | 204 | 0 | **100.00%** |
| `built-ins/Math` | 327 | 327 | 0 | **100.00%** |
| `built-ins/Number` | 340 | 340 | 0 | **100.00%** |
| `built-ins/Set` | 383 | 383 | 0 | **100.00%** |
| `built-ins/Object` | 3,411 | 3,407 | 4 | **99.88%** |
| `built-ins/Promise` | 732 | 731 | 1 | **99.86%** |
| `built-ins/String` | 1,223 | 1,221 | 2 | **99.84%** |
| `language/literals` | 536 | 535 | 1 | **99.81%** |
| `built-ins/RegExp` | 1,883 | 1,872 | 11 | **99.42%** |
| `built-ins/Array` | 3,089 | 3,066 | 23 | **99.26%** |
| `built-ins/Function` | 509 | 503 | 6 | **98.82%** |
| `language/expressions` | 11,240 | 11,099 | 141 | **98.75%** |
| `built-ins/Date` | 610 | 602 | 8 | **98.69%** |
| `language/statements` | 9,452 | 9,304 | 148 | **98.43%** |
| `language/types` | 113 | 110 | 3 | **97.35%** |
| `built-ins/Error` | 93 | 89 | 4 | **95.70%** |

#### 13 ES2025/2026 Pillar Suites (`4,524 / 4,547` = `99.49%`, `8` suites at `100.00%`)

| Suite | Evaluated | Passed | Failed | Pass % |
|---|---:|---:|---:|---:|
| `built-ins/ArrayBuffer` | 221 | 221 | 0 | **100.00%** |
| `built-ins/BigInt` | 77 | 77 | 0 | **100.00%** |
| `built-ins/DataView` | 560 | 560 | 0 | **100.00%** |
| `built-ins/Reflect` | 153 | 153 | 0 | **100.00%** |
| `built-ins/SharedArrayBuffer` | 104 | 104 | 0 | **100.00%** |
| `built-ins/Uint8Array` (ES2025 Base64/Hex) | 70 | 70 | 0 | **100.00%** |
| `built-ins/WeakMap` | 141 | 141 | 0 | **100.00%** |
| `built-ins/WeakSet` | 85 | 85 | 0 | **100.00%** |
| `built-ins/TypedArray` | 1,453 | 1,450 | 3 | **99.79%** |
| `built-ins/Proxy` | 311 | 309 | 2 | **99.36%** |
| `built-ins/TypedArrayConstructors` | 744 | 737 | 7 | **99.06%** |
| `language/module-code` | 599 | 589 | 10 | **98.33%** |
| `built-ins/WeakRef` | 29 | 28 | 1 | **96.55%** |

#### 9 Pure-Rust ECMA-402 `intl402` Suites (`931 / 1,112` = `83.72%`, `88.84%` ex-Temporal)

| Suite | Evaluated | Passed | Failed | Pass % |
|---|---:|---:|---:|---:|
| `intl402/PluralRules` | 53 | 51 | 2 | **96.23%** |
| `intl402/Collator` | 65 | 62 | 3 | **95.38%** |
| `intl402/ListFormat` | 81 | 76 | 5 | **93.83%** |
| `intl402/Segmenter` *(new in v0.13.0)* | 79 | 74 | 5 | **93.67%** |
| `intl402/RelativeTimeFormat` | 80 | 72 | 8 | **90.00%** |
| `intl402/Locale` | 191 | 168 | 23 | **87.96%** |
| `intl402/NumberFormat` | 251 | 219 | 32 | **87.25%** |
| `intl402/Intl` | 66 | 54 | 12 | **81.82%** |
| `intl402/DateTimeFormat` *(64 `Temporal` tests)* | 246 | 155 | 91 | **63.01%** |

</details>

---

## 5. `OBS-RSS-01` Memory & Cold-Start Breakthrough (116-Module Production ERP App)

Measured via our A/B RSS benchmark harness on the **32-vCPU AMD EPYC Linux host** running a real 116-module ERP production app (`7.6 MiB` bundled source, including a 4,646-line order-draft module), comparing pre-`OBS-RSS-01` (PGO) vs post-`OBS-RSS-01` (`v0.13.0` PGO on `amage-kodra 234e5fe`) and V8:

| Scenario (116-Module ERP App) | Pre-`OBS-RSS-01` (PGO) | **`v0.13.0` (`OBS-RSS-01` + PGO)** | Improvement | vs V8 Reference |
|---|---:|---:|---:|---|
| **`L100_kodra_p1_jit`** (1 VM: RSS / `je_alloc` / warm) | 583.9 MiB / 89.9M / 0.29s | **586.1 MiB / 74.7M / 0.19s** | `-16.9%` alloc · **`1.53×` warm** | **Below V8 `620.4 MiB`** |
| **`L100_kodra_p16_jit`** (16 VMs: RSS / HWM / `je_alloc` / warm) | 1,051.5 / 1,223.7 / 495.1M / 3.78s | **696.5 / 737.1 / 155.6M / 0.72s** | **`-33.8%` RSS · `-39.8%` HWM · `5.25×` warm** | `0` handbacks |
| **`L100_kodra_p48_jit`** (48 VMs: RSS / HWM / RWX / `je_alloc` / warm) | 2,040.1 / 2,201.9 / 98.0M / 1,358.3M / 10.69s | **846.2 / 877.8 / 1.88M / 298.8M / 1.51s** | **`-58.5%` RSS (`-1,194 MiB`) · `-98.1%` RWX · `7.08×` warm** | `0` handbacks |
| **`L100_kodra_p48_conc8`** (8 workers: RSS / HWM / cached / warm) | 1,625.7 / 2,991.7 / 28 VMs / 4.69s | **1,061.1 / 1,261.5 / 48/48 VMs / 1.07s** | **`-34.7%` RSS · `-57.8%` HWM (`-1,730 MiB`) · `4.38×` warm** | `0` handbacks |

---

## 6. Convex C15 Full-Stack Benchmarks (Turso + Fresh LLVM IR PGO)

Measured on the **32-vCPU AMD EPYC Linux host** (`x86-64-v3 + aes/sha + ThinLTO + Fresh LLVM IR PGO`, `amage-kodra 234e5fe` embedded in self-hosted Convex C15), full-scale 12k-SKU multi-module TypeScript app (**`10/10` exact SHA-256 parity**, **`zeroV8Fallbacks = true`**, **`0` V8 isolates loaded**):

### 6.1 12k-SKU Full-Stack Matrix (`1u` to `200u`) & Realworld Gate

| Metric (`zeroV8Fallbacks = true`, `10/10` SHA-256) | Turso + V8 | Pre-`OBS-RSS-01` PGO | **Kodra `v0.13.0` (`OBS-RSS-01` + PGO)** | vs V8 | vs Pre-OBS |
|---|---:|---:|---:|---:|---:|
| **Cold 10q Tab (`ColdTab`)** | 148.9 ms | 173.1 ms | **94.3 ms** | **1.58× faster** | **-45.5%** |
| **1u Geomean (`S1..S11`)** | 27.3 ms | 9.0 ms | **7.8 ms** | **3.50× faster** | **-13.3%** |
| `S1` Full catalog page | 36.35 ms | 9.43 ms | **8.96 ms** | **4.06×** | -5.0% |
| `S2` Exact code lookup | 9.62 ms | 2.51 ms | **1.63 ms** | **5.92×** | -35.3% |
| `S3` Giant table search (12k SKUs) | 35.43 ms | 16.91 ms | **14.39 ms** | **2.46×** | -14.9% |
| `S4` Heavy 400-profile directory | 41.74 ms | 14.30 ms | **11.48 ms** | **3.64×** | -19.8% |
| `S5` Explore spotlight (PT-BR) | 18.45 ms | 7.52 ms | **6.23 ms** | **2.96×** | -17.2% |
| `S6` Ops dashboard joins | 23.24 ms | 7.18 ms | **7.18 ms** | **3.24×** | 0.0% |
| `S7` Finance 2k-row rollup | 121.83 ms | 18.99 ms | **18.33 ms** | **6.65×** | -3.5% |
| `S8` Inbox paginated threads | 12.99 ms | 4.42 ms | **3.43 ms** | **3.79×** | -22.5% |
| `S9` Warm 10q tab open | 122.93 ms | 23.37 ms | **20.92 ms** | **5.88×** | -10.5% |
| `S10` Checkout mutation | 13.28 ms | 8.24 ms | **6.92 ms** | **1.92×** | -16.1% |
| `S11` Warehouse scan mutation | 10.79 ms | 6.65 ms | **7.10 ms** | **1.52×** | +6.8% |
| **`10u` throughput / Peak RSS** | 348.5 req/s · 2,013M | 986.1 req/s · 2,073M | **1,043.0 req/s · 1,773M** | **2.99× · -241 MiB** | +5.8% · -300M |
| **`20u` throughput / Peak RSS** | 383.8 req/s · 2,115M | 931.0 req/s · 2,305M | **1,217.7 req/s · 2,048M** | **3.17× · -67 MiB** | +30.8% · -257M |
| **`50u` throughput / Read p95 / RSS** | 355.1 · 677ms · 2,117M | 1,235.0 · 131ms · 2,366M | **1,242.4 · 94.0ms · 2,040M** | **3.50× · -77 MiB** | +0.6% · -326M |
| **`100u` throughput / Read p95 / RSS** | 376.2 · 1,120ms · 2,334M | 1,394.6 · 216ms · 2,468M | **1,522.5 · 228ms · 2,118M** | **4.05× · -216 MiB** | **+9.2% · -349M** |
| **`200u` stress throughput / RSS** | — | 1,045.6 req/s | **1,411.1 req/s · 2,073M** | — | **+35.0%** |
| **SQLite + Kodra (`100u` / `1u` Geo)** | — | — | 365.9 req/s · 9.8 ms · 1,526M | *(Turso = `4.16×` SQLite @ 100u)* | — |
| **Realworld Gate (`--scale=full`, `5/5` SHA)** | 902.1 ms (732M) | 300.7 ms (689M) | **318.6 ms** (733M peak / 695M end) | **2.83× V8** (`0` hb, `0` V8) | ~even |

### 6.2 Full-Stack E2E & Crash-Durability Proof

| E2E Gate | Result | Verified Metrics |
|---|---|---|
| **E2E Suite 1 — Real-App Gauntlet** | **`4 / 4` PASS** | `304/304` SHA-256 (`1,194 ms` vs V8 `2,748 ms` = **`2.30×`**, Peak RSS `492.2 → 338 MiB` **`-31.3%`**), `1,368/1,368` OCC (`0` 5xx), `100/100` `SIGKILL` recovery (`37 MB` WAL intact), `0` handbacks |
| **E2E Suite 2 — Convex TS Fuzzer** | **`25 / 25` PASS** | `600` randomly generated TS UDFs (`1,566` det + `1,600` storm `c=16`), `100%` SHA-256 parity, `0` rollback leaks, `0` V8 fallbacks |
| **E2E Suite 3 — `Triggers` + `zod` + Physical Backup** | **`6 / 6` PASS** | `167/167` parity, `240/240` OCC (`163.4 mut/s`, `0` 5xx), `782/782` writes during 2 live `freeze/unfreeze/wal_ack` cycles (`0` lost), `PRAGMA integrity_check = ok` |
| **Turso Durability & Bulk Torture** | **`100%` PASS** | `427/427` Rust tests (`isolate` + `turso_persistence`), `6/6` `SIGKILL` ok, `bulk_150k_archive` `VmHWM = 253.0 MiB` (down from `889.2 MiB`), `0` ghosts |

---

## 7. Production Fleet Telemetry (`v0.13.0` Baseline · `14 / 14` Databases, Zero Errors)

All **14** active production and development Convex deployments measured on the `v0.13.0` baseline (`amage-kodra 234e5fe` + Turso + `OBS-RSS-01` + Fresh LLVM IR PGO) across 4 AMD EPYC hosts with **zero runtime errors** and **zero V8 fallbacks** (deployment names anonymized):

| Deployment Profile | Migration Path | Before RSS | `v0.13.0` RSS | Delta | Notes |
|---|---|---:|---:|---:|---|
| **E-Commerce Storefront PROD** (`35 GB` physical) | Prior Kodra → `v0.13.0` | 3,075 MiB | **1,221 MiB** | **-60.3%** | 426 calls in 25s, `0` errors; physical backup drill `11m50s` |
| **116-Module ERP PROD** | V8 → Kodra `v0.13.0` | 740 MiB | **231 MiB** | **-68.8%** | Measured after ~1h25 traffic, `0` V8 fallbacks |
| **Commercial ERP PROD** (`30 GB`, `2.23M` docs + `Triggers`) | Prior Kodra → `v0.13.0` | 1,109 MiB | **482 MiB** | **-56.5%** | Full `convex-helpers/server/triggers` parity, `0` errors |
| **Media & Blobs PROD** (`21 GB` blobs) | Prior Kodra → `v0.13.0` | 579 MiB | **206 MiB** | **-64.4%** | `0` errors |
| **Retail App PROD** | Prior Kodra → `v0.13.0` | 317 MiB | **35 MiB** | **-89.1%** | Remote physical upgrade in `44.3s`, `0` errors |
| **Web Portal PROD** | Prior Kodra → `v0.13.0` | 213 MiB | **96 MiB** | **-54.8%** | `0` errors |
| **E-Commerce Storefront DEV** | Prior Kodra → `v0.13.0` | 809 MiB | **496 MiB** | **-38.7%** | `0` errors |
| **QA Checklist PROD** | Prior Kodra → `v0.13.0` | 116 MiB | **42 MiB** | **-64.1%** | `0` errors |
| **Operations Platform DEV** | Prior Kodra → `v0.13.0` | 1,103 MiB | **907 MiB** | **-17.8%** | `0` errors |
| **Telemetry Map + 4 additional apps** | Pre-OBS → `v0.13.0` | — | **52 MiB** *(Telemetry Map)* | — | 5 additional DEV/PROD apps with `0` errors |

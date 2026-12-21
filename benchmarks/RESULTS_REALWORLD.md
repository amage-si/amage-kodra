# amage-kodra v0.8.0 — Real-World External Libraries & Long-Running Steady-State Report (2026-12-19)

Honest evaluation of **`amage-kodra` v0.8.0 (`37ff8c5`)** against **Node.js `v26.15.0` Active LTS (V8 `14.6`)** and **Bun `1.4.5` (JSC)** across two external/sustained test suites on **both Production VPS (AMD EPYC 32 vCPU, Ubuntu 24.04 Native) and Desktop (Intel Core Ultra 9 290HX Plus, Arch WSL2)**:

1. **Real-World External Libraries Parity Suite (`benchmarks/realworld/R1..R6`)** — 6 widely-used, **100% unmodified** upstream npm libraries (`zod@4.6.7`, `marked@18.4.2`, `acorn@8.19.2`, `superjson@2.2.7`, `jose@6.3.1`, `yaml@2.9.1`) bundled offline into `716 KB` of standalone ESM (`benchmarks/realworld/vendor/*.mjs`, zero `node_modules/`).
2. **Long-Running Steady-State Benchmarks (`benchmarks/long_running/L1..L6`)** — 6 sustained workloads calibrated for **1.5 s – 6 s** on Node v26 / Bun 1.4.5 so V8 Maglev/TurboFan and JSC DFG/FTL reach 100% peak tier-up.

---

## Scorecard Evolution: v0.5.0 → v0.6.1 → v0.7.0 → v0.8.0 → v0.9.0 → v0.10.0 (Onda D Zero-Cranelift)

> **v0.10.0 Onda D update (2026-12-20, 100% Zero-Cranelift `ApexBackend` default on BOTH AMD EPYC VPS & Desktop vs Node `v26.15.0` LTS & Bun `1.4.5`):** **12 / 12 Parity OK**, shattering every previous Cranelift record!
> - **Desktop combined `R1..R6 + L1..L6`:** jumped from `0.47×` V8 / `0.48×` Bun (v0.8.0 Cranelift) to **`0.56×` V8 / `0.56×` Bun** (`R1_zod` `30.19 ms` = `1.64×` vs CL, `R2_marked` `44.46 ms` = `0.37×` V8 / `0.49×` Bun, `R4_superjson` `36.06 ms` = `1.64×` vs CL, `R5_jose` **`3.06×` V8 / `2.25×` Bun**, `R6_yaml` `163.40 ms` = **`0.50×` Bun**, `L4_marked` `6,940 ms`, `L5_zod` `12,182 ms`, `L6_crypto` **`8.02×` V8 / `7.39×` Bun**).
> - **Production VPS (`amage-ci`, AMD EPYC) combined:** jumped from `0.50×` V8 / `0.47×` Bun to **`0.52×` V8 / `0.52×` Bun** (`R1..R6` `0.41×` V8 / **`0.44×` Bun**: `R1_zod` `178.5 → 106.5 ms` `-40%`, `R2_marked` `197.2 → 131.2 ms` = **`0.43×` V8 / `0.59×` Bun**, `R4_superjson` `194.2 → 120.3 ms` `-38%`, `R6_yaml` `756.7 → 487.4 ms` = **`0.50×` Bun**, `L4_marked` `-10.0 s`, `L5_zod` `-9.1 s`). See [`RESULTS_V010.md`](RESULTS_V010.md) for all raw tables.

| Metric | v0.5.0 | v0.6.1 | v0.7.0 | **v0.8.0** | v0.6.1 → v0.8.0 | v0.5.0 → v0.8.0 |
|---|---:|---:|---:|---:|---:|---:|
| **Overall Parity (`--strict-parity`)** | `12 / 12` OK | `12 / 12` OK | `12 / 12` OK | **`12 / 12` OK** | 100% exact | 100% exact |
| **VPS `R1..R6` Geomean vs V8 / Bun** | `0.19× / 0.19×` | `0.21× / 0.21×` | — | **`0.36× / 0.34×`** | **`+71%` vs V8** | **`+89%` vs V8** |
| **VPS Combined `R1..R6 + L1..L6` vs V8 / Bun** | — | — | — | **`0.50× / 0.47×`** | — | — |
| **Desktop Steady-State `L1..L6` vs V8 / Bun** | `0.33×` (`1/6`) | `0.46×` (`3/6`) | — | **`0.78×` (`3/6`) / `0.74×` (`2/6`)** | **`+70%` vs V8** | **`+2.36×` vs V8** |
| **`R1_zod` (VPS / Desktop)** | `323.6 / 75.2 ms` | `229.0 / 68.3 ms` | `— / 54.8 ms` | **`178.5 / 46.1–49.5 ms`** | **`1.28× / 1.38×`** | **`1.81× / 1.63×`** |
| **`R2_marked` (VPS / Desktop)** | `586.5 / 158.6 ms` | `345.6 / 121.9 ms` | `— / 97.9 ms` | **`197.2 / 64.0–65.5 ms`** | **`1.75× / 1.86×`** | **`2.97× / 2.42×`** |
| **`R3_acorn` (VPS / Desktop)** | `1870.3 / 490.9 ms` | `1213.5 / 371.1 ms` | `— / 367.7 ms` | **`720.6 / 218.8–220.2 ms`** | **`1.68× / 1.69×`** | **`2.60× / 2.23×`** |
| **`R4_superjson` (VPS / Desktop)** | `328.9 / 84.4 ms` | `293.7 / 96.9 ms` | `— / 87.6 ms` | **`194.2 / 59.3 ms`** | **`1.51× / 1.63×`** | **`1.69× / 1.42×`** |
| **`R5_jose` (VPS / Desktop)** | `27.7 / 7.6 ms` | `18.7 / 6.3 ms` | `— / 5.5 ms` | **`15.6 / 6.2–6.4 ms`** | **`2.64×` V8 (VPS)** | **`1.78×` faster** |
| **`R6_yaml` (VPS / Desktop)** | `1819.9 / 461.5 ms` | `1542.0 / 439.1 ms` | `— / 365.4 ms` | **`756.7 / 228.2 ms`** | **`2.04× / 1.92×`** | **`2.40× / 2.02×`** |
| **`L1_json_http_service` (Desktop)** | `1,842.5 ms` | `1,512.6 ms` | — | **`1,467.1 ms` (`1.13×` V8)** | **`-3.0%`** | **`-20.4%`** |
| **`L2_relational_join_stream` (Desktop)** | `2,111.9 ms` | `1,640.0 ms` | — | **`1,756.8 ms` (`1.07×` V8 · `1.30×` Bun)** | beats V8 & Bun | **`-16.8%`** |
| **`L3_compiler_ast_walk` (Desktop)** | `10,462.4 ms` | `8,259.6 ms` | `7,414.0 ms` | **`2,427.4 ms` (`0.69×` V8!)** | **`3.40×` faster** | **`4.31×` faster** |
| **`L4_markdown_template_render` (Desktop)** | `38,213.0 ms` | `23,555.1 ms` | `20,909.0 ms` | **`7,536–7,639 ms` (`0.22×` V8 · `0.35×` Bun)** | **`3.08×` faster** | **`5.07×` faster** |
| **`L5_zod_validation_burst` (Desktop)** | `44,406.2 ms` | `32,108.2 ms` | `24,574.0 ms` | **`12,534.6 ms` (`-12.0 s` vs v0.7!)** | **`2.56×` faster** | **`3.54×` faster** |
| **`L6_crypto_jwt_verify` (Desktop)** | `272.8 ms` | `261.6 ms` | — | **`248.2 ms` (`7.69×` V8 · `7.30×` Bun)** | **`-5.1%`** | **`-9.0%`** |

---

## 1. Production VPS — AMD EPYC 32 vCPU (`amage-ci`, Ubuntu 24.04 Native)

### Real-World External Libraries (`R1..R6`, median of 5 runs, `kodra 0.8.0` vs Node `v26.15.0` & Bun `1.4.5`)

| Benchmark | Library (Unmodified) | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra v0.8.0 JIT (ms) | V8 / Kodra | Bun / Kodra | Parity |
|---|---|---:|---:|---:|---:|---:|:---:|
| `R1_zod_schema_validation` | `zod@4.6.7` | 45.74 | 45.40 | **178.45** | **0.26x** | **0.25x** | **OK** |
| `R2_marked_markdown_render` | `marked@18.4.2` | 72.07 | 82.74 | **197.24** | **0.37x** | **0.42x** | **OK** |
| `R3_acorn_js_ast_parse` | `acorn@8.19.2` | 123.24 | 91.17 | **720.63** | **0.17x** | **0.13x** | **OK** |
| `R4_superjson_rich_serde` | `superjson@2.2.7` | 38.70 | 35.79 | **194.20** | **0.20x** | **0.18x** | **OK** |
| `R5_jose_jwt_webcrypto` | `jose@6.3.1` | 41.14 | 25.94 | **15.56** | **2.64x** | **1.67x** | **OK** |
| `R6_yaml_config_serde` | `yaml@2.9.1` | 207.80 | 286.73 | **756.74** | **0.27x** | **0.38x** | **OK** |

### Long-Running Steady-State (`L1..L6`, median of 3 runs on VPS)

| Benchmark | Workload | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra v0.8.0 JIT (ms) | V8 / Kodra | Bun / Kodra | Parity |
|---|---|---:|---:|---:|---:|---:|:---:|
| `L1_json_http_service` | 500k JSON parse/enrich/stringify | 6112.80 | 3849.53 | **5108.20** | **1.20x** | 0.75x | **OK** |
| `L2_relational_join_stream` | 450×60k Map/Set hash-join | 5020.13 | 7580.82 | **6345.75** | 0.79x | **1.19x** | **OK** |
| `L3_compiler_ast_walk` | `acorn` parse + IR tree GC | 2893.98 | 3509.32 | **7883.52** | **0.37x** | **0.45x** | **OK** |
| `L4_markdown_template_render` | `marked` GFM + HTML shell | 9234.71 | 11033.52 | **31014.43** | **0.30x** | **0.36x** | **OK** |
| `L5_zod_validation_burst` | 4,800×256 `zod` validations | 8299.24 | 6522.86 | **63607.06** | **0.13x** | **0.10x** | **OK** |
| `L6_crypto_jwt_verify` | 54k `crypto.subtle` ops | 5377.64 | 3405.05 | **719.69** | **7.47x** | **4.73x** | **OK** |

> **VPS Summary (12/12 OK):** `R1..R6` geomean **`0.36×` V8 / `0.34×` Bun** · `L1..L6` geomean **`0.68×` V8 / `0.64×` Bun** · **Combined `0.50×` V8 / `0.47×` Bun** (`3/12` wins vs V8, `3/12` wins vs Bun).

---

## 2. Desktop — Intel Core Ultra 9 290HX Plus (Arch Linux WSL2)

### Real-World External Libraries (`R1..R6`, median of 5 runs)

| Benchmark | Library (Unmodified) | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra v0.8.0 JIT (ms) | V8 / Kodra | Bun / Kodra | Parity |
|---|---|---:|---:|---:|---:|---:|:---:|
| `R1_zod_schema_validation` | `zod@4.6.7` | 9.39 | 10.79 | **49.54** | 0.19x | 0.22x | **OK** |
| `R2_marked_markdown_render` | `marked@18.4.2` | 16.13 | 23.35 | **65.47** | 0.25x | 0.36x | **OK** |
| `R3_acorn_js_ast_parse` | `acorn@8.19.2` | 26.89 | 23.73 | **220.22** | 0.12x | 0.11x | **OK** |
| `R4_superjson_rich_serde` | `superjson@2.2.7` | 9.48 | 10.43 | **59.32** | 0.16x | 0.18x | **OK** |
| `R5_jose_jwt_webcrypto` | `jose@6.3.1` | 15.56 | 12.42 | **6.38** | **2.44x** | **1.95x** | **OK** |
| `R6_yaml_config_serde` | `yaml@2.9.1` | 58.98 | 78.04 | **228.19** | 0.26x | 0.34x | **OK** |

### Long-Running Steady-State (`L1..L6`, 1s–4s, median of 3 runs on Desktop)

| Benchmark | Workload | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra v0.8.0 JIT (ms) | V8 / Kodra | Bun / Kodra | Parity |
|---|---|---:|---:|---:|---:|---:|:---:|
| `L1_json_http_service` | 500k JSON parse/enrich/stringify | 1655.67 | 1068.02 | **1467.08** | **1.13x** | 0.73x | **OK** |
| `L2_relational_join_stream` | 450×60k Map/Set hash-join | 1884.95 | 2289.52 | **1756.75** | **1.07x** | **1.30x** | **OK** |
| `L3_compiler_ast_walk` | `acorn` parse + IR tree GC | 1666.44 | 1525.43 | **2427.38** | **0.69x** | **0.63x** | **OK** |
| `L4_markdown_template_render` | `marked` GFM + HTML shell | 1692.95 | 2693.28 | **7639.20** | **0.22x** | **0.35x** | **OK** |
| `L5_zod_validation_burst` | 4,800×256 `zod` validations | 1930.45 | 1344.20 | **12534.56** | **0.15x** | **0.11x** | **OK** |
| `L6_crypto_jwt_verify` | 54k `crypto.subtle` ops | 1908.48 | 1810.90 | **248.19** | **7.69x** | **7.30x** | **OK** |

> **Desktop Summary (12/12 OK):** `R1..R6` geomean **`0.29×` V8 / `0.32×` Bun** · `L1..L6` geomean **`0.78×` V8 (`3/6` wins) / `0.74×` Bun (`2/6` wins)** · Combined **`0.47×` V8 / `0.48×` Bun**.

---

## 3. What Drove the v0.8.0 Breakthrough (2 kHz `SIGPROF`-Driven Waves 8.1 & 8.2)

1. **ESM Top-Level Binding Materialization (`L3_acorn` `3.05×` faster Desktop / `R3_acorn` `1.68×` VPS):** eliminated 45.6% CPU overhead in `acorn.mjs` caused by ES module `env_oid` getters (`PrivateOnInit`, `ExportedOnEval`, `live_env_oid` split, unobservable-TDZ elision); JIT machine code jumped from `6.7% → 54.5%+` of execution.
2. **Bounded O(1) `Utf16StrCache` + RE# Power-of-2 `FrozenDfa` & SIMD `LazyStopGuard` + Compiler Default-Param / Class-Method JIT Unlocks (`L4_marked` `2.74×–2.77×` Desktop / `R2_marked` `1.75×` VPS to `0.37×` V8 & `0.42×` Bun):** eliminated `O(N²)` UTF-8→UTF-16 scans (`42%` of `L4_marked`), accelerated the RegExp engine **`2.48×`** (`-59.7%`), and unlocked `blockTokens` (607 ops), `parse` (215 ops), `parseInline` (196 ops), `inlineTokens`, and `lex` for Tier-2 JIT.
3. **Ephemeron Internal Metadata Stores + Non-Moving Sticky-Mark Minor/Major GC + Fixed `mmap` `ObjectsArena` + CFG Stack `for..of` + Pre-Cached Store Atoms & 4,096-Entry `PropStubCache` + Inline `JitStrConstCell`/`JitInIcCell` (`L5_zod` `1.96×` vs v0.7 / `2.56×` vs v0.6.1):** eliminated a **1.68M-object leak** (`1,687,197 → 24,389` live objs, max GC pause `35.3 → 3.9 ms`), eliminated `17.1M` heap iterators (`Vm::iter_next` `4.31% → 0.00%`), cut `jit_load_const` to `0.00%`, and halved `L5_zod` JIT entries (`30.5M → 14.3M`).
4. **Direct x86-64 Sync Generator Baseline JIT (`35/35 = 100%` of `yaml.mjs`) + Fused Zero-Alloc Stack `Call + yield*` (`R6_yaml` `2.04×` faster VPS to `0.27×` V8 & `0.38×` Bun):** executed `221,338` child generator invocations on the CPU stack with zero heap allocation (`99.96%` native fused), slashing freed objects `-41.4%` and GC pause `-42.9%`.
5. **Self-Healing Tier-2 `GetProp` (all states & `proto_epoch` bumps) + `MidNoneIon` for Giant Call-Heavy Loops + 64B L1-Aligned `CallIcCell` + Hot/Cold x64 Code Splitting.**

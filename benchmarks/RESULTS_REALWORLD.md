# amage-kodra v0.5.0 — Real-World External Libraries & Long-Running Steady-State Report (2026-12-17)

Honest evaluation of **`amage-kodra` v0.5.0 (`main` commit `baf1b6b`)** against **Node.js `v26.15.0` Active LTS (V8 `14.6`)** and **Bun `1.4.5` (JSC)** across two external/sustained test suites:

1. **Real-World External Libraries Parity Suite (`benchmarks/realworld/R1..R6`)** — 6 widely-used, **100% unmodified** upstream npm libraries (`zod@4.6.7`, `marked@18.4.2`, `acorn@8.19.2`, `superjson@2.2.7`, `jose@6.3.1`, `yaml@2.9.1`) bundled offline into `716 KB` of standalone ESM (`benchmarks/realworld/vendor/*.mjs`, zero `node_modules/`).
2. **Long-Running Steady-State Benchmarks (`benchmarks/long_running/L1..L6`)** — 6 sustained workloads calibrated for **1.5 s – 2.5 s** on Node v26 / Bun 1.4.5 so V8 Maglev/TurboFan and JSC DFG/FTL reach 100% peak tier-up.

---

## Scorecard Evolution: v0.4.4 Baseline → v0.5.0 Final

| Metric | v0.4.4 Baseline (`aadd99f`) | v0.5.0 Final (`baf1b6b`) |
|---|---|---|
| **Overall Parity (`--strict-parity`)** | `6 / 12` OK (4 blocked, 2 timeouts) | **`12 / 12` OK (100% exact checksum parity)** |
| **Unmodified npm Libraries (`R1..R6`)** | `2 / 6` OK (`acorn`, `superjson`) | **`6 / 6` OK (`zod`, `marked`, `acorn`, `superjson`, `jose`, `yaml`)** |
| **Long-Running Steady-State (`L1..L6`)** | `4 / 6` OK | **`6 / 6` OK** |
| **`R3_acorn_js_ast_parse`** | `5,369.58 ms` | **`490.86 ms` (`10.9×` faster)** |
| **`R5_jose_jwt_webcrypto`** | ERR | **`7.63 ms` (`2.96×` faster than Node 26 / `2.04×` Bun)** |
| **`L1_json_http_service` (2s JSON)** | `3,401.70 ms` (`17.4M` objs, 0 GC) | **`1,842.53 ms` (`0.98×` tie vs V8 TurboFan; `62.7k` objs)** |
| **`L2_relational_join_stream` (2s Map/Set)** | `3,015.01 ms` (`0.69×` V8) | **`2,111.88 ms` (`1.01×` beats V8 / `1.24×` beats Bun)** |
| **`L6_crypto_jwt_verify` (54k crypto ops)** | `1,341.43 ms` (`1.74×` V8) | **`272.76 ms` (`9.16×` faster than Node 26 / `7.70×` Bun)** |

---

## 1. Real-World External Libraries Parity Suite (`R1..R6`, median of 5 runs)

### Desktop (Intel Core Ultra 9 290HX Plus, Arch Linux WSL2)

| Benchmark | Library (Unmodified) | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra JIT (ms) | V8 / Kodra | Bun / Kodra | Parity |
|---|---|---:|---:|---:|---:|---:|:---:|
| `R1_zod_schema_validation` | `zod@4.6.7` | 10.13 | 11.59 | 75.23 | 0.13x | 0.15x | **OK** |
| `R2_marked_markdown_render` | `marked@18.4.2` | 17.54 | 24.72 | 158.57 | 0.11x | 0.16x | **OK** |
| `R3_acorn_js_ast_parse` | `acorn@8.19.2` | 33.27 | 27.66 | 490.86 | 0.07x | 0.06x | **OK** |
| `R4_superjson_rich_serde` | `superjson@2.2.7` | 10.33 | 11.95 | 84.39 | 0.12x | 0.14x | **OK** |
| `R5_jose_jwt_webcrypto` | `jose@6.3.1` | 22.59 | 15.58 | **7.63** | **2.96x** | **2.04x** | **OK** |
| `R6_yaml_config_serde` | `yaml@2.9.1` | 66.43 | 90.67 | 461.47 | 0.14x | 0.20x | **OK** |

### VPS Production Hardware (`amage-ci`, AMD EPYC 32 vCPU, Ubuntu 24.04 Native)

| Benchmark | Library (Unmodified) | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra JIT (ms) | V8 / Kodra | Bun / Kodra | Parity |
|---|---|---:|---:|---:|---:|---:|:---:|
| `R1_zod_schema_validation` | `zod@4.6.7` | 47.33 | 52.52 | 323.59 | 0.15x | 0.16x | **OK** |
| `R2_marked_markdown_render` | `marked@18.4.2` | 76.93 | 90.50 | 586.53 | 0.13x | 0.15x | **OK** |
| `R3_acorn_js_ast_parse` | `acorn@8.19.2` | 138.10 | 94.80 | 1870.26 | 0.07x | 0.05x | **OK** |
| `R4_superjson_rich_serde` | `superjson@2.2.7` | 62.71 | 67.13 | 328.91 | 0.19x | 0.20x | **OK** |
| `R5_jose_jwt_webcrypto` | `jose@6.3.1` | 68.79 | 38.32 | **27.72** | **2.48x** | **1.38x** | **OK** |
| `R6_yaml_config_serde` | `yaml@2.9.1` | 232.97 | 337.37 | 1819.91 | 0.13x | 0.19x | **OK** |

---

## 2. Long-Running Steady-State Benchmarks (`L1..L6`, 1s–4s, median of 3 runs on Desktop)

| Benchmark | Workload | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra JIT (ms) | V8 / Kodra | Bun / Kodra | Parity |
|---|---|---:|---:|---:|---:|---:|:---:|
| `L1_json_http_service` | 500k JSON parse/enrich/stringify | 1805.92 | 1232.09 | 1842.53 | 0.98x | 0.67x | **OK** |
| `L2_relational_join_stream` | 450×60k Map/Set hash-join | 2128.05 | 2628.02 | **2111.88** | **1.01x** | **1.24x** | **OK** |
| `L3_compiler_ast_walk` | `acorn` parse + IR tree GC | 1787.16 | 1740.30 | 10462.37 | 0.17x | 0.17x | **OK** |
| `L4_markdown_template_render` | `marked` GFM + HTML shell | 1829.12 | 2931.91 | 38212.96 | 0.05x | 0.08x | **OK** |
| `L5_zod_validation_burst` | 4,800×256 `zod` validations | 2253.21 | 1570.33 | 44406.16 | 0.05x | 0.04x | **OK** |
| `L6_crypto_jwt_verify` | 54k `crypto.subtle` ops | 2498.10 | 2098.93 | **272.76** | **9.16x** | **7.70x** | **OK** |

---

## 3. Production Bugs Caught & Fixed by This Suite (v0.5.0)

1. **7 real-world JS/compiler bugs** that broke unmodified npm libraries: lexical `this` in arrow functions (`zod`), named class expression inner binding (`marked`), derived default constructor & `super(...args)` spread (`jose`), labeled `break`/`continue` on `for..of`/`for..in` (`yaml`), local register clobber in `t = lhs ??/||/&& t` (`marked`), local `class` closure capture (`zod`), and O(N²) `String.prototype.charCodeAt`/`slice` on ASCII strings (`acorn`: `1,542×` cliff fixed).
2. **Steady-state JIT GC suppression (`vm.jit_depth > 0`)**: solved with a sound transient GC-safepoint OSR-exit that spills registers, runs mark-sweep GC at `jit_depth == 0`, and re-enters OSR (`L1`: `17.4M → 62.7k` objects; `L3`: `92.8M → 35.5k` objects).
3. **`heap.accessors` permanent GC leak**: objects with `Object.defineProperty` getters/setters (such as `ZodError.message`) were permanently rooted by `heap.accessors` and caused quadratic spread scans (`O(N^2)` in `L5_zod_validation_burst`). Fixed with ephemeron fixpoint marking + sweeping in `gc.rs`.

## 4. Honest Performance Reading & Next JIT Frontier

- **Where Kodra matches or beats V8/JSC even in sustained 2-second workloads:** Web Crypto & JWT (`L6` **9.16×** vs Node / **7.70×** vs Bun; `R5_jose` **2.96×** / **2.04×**), Map/Set relational joins (`L2` **1.01×** vs Node / **1.24×** vs Bun), and JSON HTTP pipelines (`L1` **0.98×** tie with V8 TurboFan).
- **Where V8 TurboFan & JSC FTL still lead clearly (`0.05×–0.19×`):** large polymorphic OO/parser/validator npm libraries (`zod`, `marked`, `acorn`, `superjson`, `yaml`) that invoke hundreds of small class methods and closures millions of times per second. Closing that gap in v0.6 requires cross-function speculative inlining + direct polymorphic method-call ICs in `kodra-jit`.

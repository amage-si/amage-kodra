# amage-kodra v0.11.0 — Real-World External Libraries & Long-Running Steady-State Report (2026-12-21)

Honest evaluation of **`amage-kodra` v0.11.0 (100% Zero-Cranelift `ApexBackend` default)** against **Node.js `v26.15.0` Active LTS (V8 `14.6`)** and **Bun `1.4.5` (JSC)** across two external/sustained test suites on **both Production VPS (AMD EPYC 32 vCPU, Ubuntu 24.04 Native) and Desktop (Intel Core Ultra 9 290HX Plus, Arch WSL2)**:

1. **Real-World External Libraries Parity Suite (`benchmarks/realworld/R1..R6`)** — 6 widely-used, **100% unmodified** upstream npm libraries (`zod@4.6.7`, `marked@18.4.2`, `acorn@8.19.2`, `superjson@2.2.7`, `jose@6.3.1`, `yaml@2.9.1`) bundled offline into `716 KB` of standalone ESM (`benchmarks/realworld/vendor/*.mjs`, zero `node_modules/`).
2. **Long-Running Steady-State Benchmarks (`benchmarks/long_running/L1..L6`)** — 6 sustained workloads calibrated for **1.5 s – 6 s** on Node v26 / Bun 1.4.5 so V8 Maglev/TurboFan and JSC DFG/FTL reach 100% peak tier-up.

---

## Scorecard Evolution: v0.5.0 → v0.6.1 → v0.8.0 (Cranelift) → v0.10.0 → v0.11.0 (Zero-Cranelift Apex)

| Metric | v0.5.0 | v0.6.1 | v0.8.0 (CL) | v0.10.0 (Apex) | **v0.11.0 (Apex)** | v0.8.0 CL → v0.11.0 | v0.5.0 → v0.11.0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Overall Parity (`--strict-parity`)** | `12 / 12` OK | `12 / 12` OK | `12 / 12` OK | `12 / 12` OK | **`12 / 12` OK** | 100% exact | 100% exact |
| **VPS `R1..R6` Geomean vs V8 / Bun** | `0.19× / 0.19×` | `0.21× / 0.21×` | `0.36× / 0.34×` | `0.41× / 0.44×` | **`0.55× / 0.55×`** | **`+53% / +62%`** | **`2.89×` vs V8** |
| **VPS Combined `R1..R6 + L1..L6` vs V8 / Bun** | — | — | `0.50× / 0.47×` | `0.52× / 0.52×` | **`0.67× / 0.64×`** | **`+34% / +36%`** | — |
| **Desktop `R1..R6` Geomean vs V8 / Bun** | — | — | `0.29× / 0.32×` | `0.42× / 0.44×` | **`0.49× / 0.51×`** | **`+69% / +59%`** | — |
| **Desktop Steady-State `L1..L6` vs V8 / Bun** | `0.33×` (`1/6`) | `0.46×` (`3/6`) | `0.78× / 0.74×` | `0.75× / 0.72×` | **`0.86× / 0.81×`** | **`+10% / +9%`** | **`2.61×` vs V8** |
| **Desktop Combined vs V8 / Bun** | — | — | `0.47× / 0.48×` | `0.56× / 0.56×` | **`0.65× / 0.65×`** | **`+38% / +35%`** | — |
| **`R1_zod` (VPS / Desktop)** | `323.6 / 75.2 ms` | `229.0 / 68.3 ms` | `178.5 / 49.5 ms` | `106.5 / 30.2 ms` | **`72.0 / 19.9 ms`** | **`2.48× / 2.49×`** | **`4.50× / 3.79×`** |
| **`R2_marked` (VPS / Desktop)** | `586.5 / 158.6 ms` | `345.6 / 121.9 ms` | `197.2 / 65.5 ms` | `131.2 / 44.5 ms` | **`93.2 / 36.3 ms`** | **`2.12× / 1.80×`** | **`6.29× / 4.37×`** |
| **`R3_acorn` (VPS / Desktop)** | `1870.3 / 490.9 ms` | `1213.5 / 371.1 ms` | `720.6 / 220.2 ms` | `570.5 / 176.5 ms` | **`494.1 / 157.3 ms`** | **`1.46× / 1.40×`** | **`3.79× / 3.12×`** |
| **`R4_superjson` (VPS / Desktop)** | `328.9 / 84.4 ms` | `293.7 / 96.9 ms` | `194.2 / 59.3 ms` | `120.3 / 36.1 ms` | **`86.0 / 31.5 ms`** | **`2.26× / 1.88×`** | **`3.82× / 2.68×`** |
| **`R5_jose` (VPS / Desktop)** | `27.7 / 7.6 ms` | `18.7 / 6.3 ms` | `15.6 / 6.4 ms` | `14.3 / 5.7 ms` | **`13.6 / 5.9 ms`** | **`2.66×` V8 (VPS)** | **`2.04×` faster** |
| **`R6_yaml` (VPS / Desktop)** | `1819.9 / 461.5 ms` | `1542.0 / 439.1 ms` | `756.7 / 228.2 ms` | `487.4 / 163.4 ms` | **`456.0 / 153.2 ms`** | **`1.66× / 1.49×`** | **`3.99× / 3.01×`** |
| **`L1_json_http_service` (VPS / Desktop)** | `— / 1,842.5 ms` | `— / 1,512.6 ms` | `5,108 / 1,467 ms` | `5,289 / 1,641 ms` | **`4,812 / 1,418 ms`** | **`1.24×` V8 (both!)** | **`-23.0%` PC** |
| **`L4_markdown_template_render` (VPS / PC)** | `— / 38,213 ms` | `— / 23,555 ms` | `31,014 / 7,639 ms` | `21,023 / 6,940 ms` | **`16,538 / 5,267 ms`** | **`1.88× / 1.45×`** | **`7.25×` faster PC** |
| **`L5_zod_validation_burst` (VPS / PC)** | `— / 44,406 ms` | `— / 32,108 ms` | `63,607 / 12,535 ms` | `54,515 / 12,182 ms` | **`37,063 / 9,755 ms`** | **`1.72× / 1.28×`** | **`4.55×` faster PC** |
| **`L6_crypto_jwt_verify` (VPS / Desktop)** | `— / 272.8 ms` | `— / 261.6 ms` | `720 / 248 ms` | `688 / 257 ms` | **`519 / 226 ms`** | **`8.61× / 8.84×` V8** | **`-17.3%` PC** |

---

## 1. Production VPS — AMD EPYC 32 vCPU (`amage-ci`, Ubuntu 24.04 Native)

### Real-World External Libraries (`R1..R6`, median of 5 runs, `kodra 0.11.0` Zero-Cranelift vs Node `v26.15.0` & Bun `1.4.5`)

| Benchmark | Library (Unmodified) | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra v0.11.0 Apex (ms) | V8 / Kodra | Bun / Kodra | Parity |
|---|---|---:|---:|---:|---:|---:|:---:|
| `R1_zod_schema_validation` | `zod@4.6.7` | 39.73 | 35.22 | **71.99** | **0.55x** | **0.49x** | **OK** |
| `R2_marked_markdown_render` | `marked@18.4.2` | 52.60 | 69.49 | **93.18** | **0.56x** | **0.75x** | **OK** |
| `R3_acorn_js_ast_parse` | `acorn@8.19.2` | 106.66 | 87.65 | **494.05** | **0.22x** | **0.18x** | **OK** |
| `R4_superjson_rich_serde` | `superjson@2.2.7` | 32.51 | 39.36 | **86.04** | **0.38x** | **0.46x** | **OK** |
| `R5_jose_jwt_webcrypto` | `jose@6.3.1` | 36.13 | 21.81 | **13.57** | **2.66x** | **1.61x** | **OK** |
| `R6_yaml_config_serde` | `yaml@2.9.1` | 194.40 | 266.29 | **455.98** | **0.43x** | **0.58x** | **OK** |

### Long-Running Steady-State (`L1..L6`, median of 3 runs on VPS)

| Benchmark | Workload | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra v0.11.0 Apex (ms) | V8 / Kodra | Bun / Kodra | Parity |
|---|---|---:|---:|---:|---:|---:|:---:|
| `L1_json_http_service` | 500k JSON parse/enrich/stringify | 5985.71 | 3861.93 | **4812.07** | **1.24x** | 0.80x | **OK** |
| `L2_relational_join_stream` | 450×60k Map/Set hash-join | 5162.09 | 7308.77 | **6066.22** | 0.85x | **1.20x** | **OK** |
| `L3_compiler_ast_walk` | `acorn` parse + IR tree GC | 2568.56 | 3367.00 | **9016.30** | 0.28x | 0.37x | **OK** |
| `L4_markdown_template_render` | `marked` GFM + HTML shell | 7742.70 | 8774.62 | **16537.56** | **0.47x** | **0.53x** | **OK** |
| `L5_zod_validation_burst` | 4,800×256 `zod` validations | 8657.44 | 6393.04 | **37063.28** | **0.23x** | 0.17x | **OK** |
| `L6_crypto_jwt_verify` | 54k `crypto.subtle` ops | 4469.16 | 2729.16 | **518.99** | **8.61x** | **5.26x** | **OK** |

> **VPS Summary (12/12 OK):** `R1..R6` geomean **`0.55×` V8 / `0.55×` Bun** · `L1..L6` geomean **`0.81×` V8 / `0.75×` Bun** · **Combined `0.67×` V8 / `0.64×` Bun**.

---

## 2. Desktop — Intel Core Ultra 9 290HX Plus (Arch Linux WSL2)

### Real-World External Libraries (`R1..R6`, median of 5 runs)

| Benchmark | Library (Unmodified) | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra v0.11.0 Apex (ms) | V8 / Kodra | Bun / Kodra | Parity |
|---|---|---:|---:|---:|---:|---:|:---:|
| `R1_zod_schema_validation` | `zod@4.6.7` | 8.74 | 10.35 | **19.86** | **0.44x** | **0.52x** | **OK** |
| `R2_marked_markdown_render` | `marked@18.4.2` | 15.96 | 23.05 | **36.29** | **0.44x** | **0.64x** | **OK** |
| `R3_acorn_js_ast_parse` | `acorn@8.19.2` | 28.38 | 24.75 | **157.28** | **0.18x** | **0.16x** | **OK** |
| `R4_superjson_rich_serde` | `superjson@2.2.7` | 10.12 | 10.47 | **31.54** | **0.32x** | **0.33x** | **OK** |
| `R5_jose_jwt_webcrypto` | `jose@6.3.1` | 17.28 | 11.98 | **5.87** | **2.94x** | **2.04x** | **OK** |
| `R6_yaml_config_serde` | `yaml@2.9.1` | 61.60 | 80.42 | **153.15** | **0.40x** | **0.53x** | **OK** |

### Long-Running Steady-State (`L1..L6`, 1s–4s, median of 3 runs on Desktop)

| Benchmark | Workload | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra v0.11.0 Apex (ms) | V8 / Kodra | Bun / Kodra | Parity |
|---|---|---:|---:|---:|---:|---:|:---:|
| `L1_json_http_service` | 500k JSON parse/enrich/stringify | 1762.47 | 1094.46 | **1417.92** | **1.24x** | 0.77x | **OK** |
| `L2_relational_join_stream` | 450×60k Map/Set hash-join | 1973.68 | 2387.68 | **2056.57** | 0.96x | **1.16x** | **OK** |
| `L3_compiler_ast_walk` | `acorn` parse + IR tree GC | 1648.05 | 1575.22 | **3053.68** | **0.54x** | **0.52x** | **OK** |
| `L4_markdown_template_render` | `marked` GFM + HTML shell | 1736.03 | 2822.74 | **5267.34** | **0.33x** | **0.54x** | **OK** |
| `L5_zod_validation_burst` | 4,800×256 `zod` validations | 2068.28 | 1486.49 | **9755.06** | **0.21x** | 0.15x | **OK** |
| `L6_crypto_jwt_verify` | 54k `crypto.subtle` ops | 1993.79 | 1735.82 | **225.50** | **8.84x** | **7.70x** | **OK** |

> **Desktop Summary (12/12 OK):** `R1..R6` geomean **`0.49×` V8 / `0.51×` Bun** · `L1..L6` geomean **`0.86×` V8 / `0.81×` Bun** · **Combined `0.65×` V8 / `0.65×` Bun**.

---

## 3. What Drove the v0.11.0 Real-World Leap (100% Zero-Cranelift)

1. **Native x86-64 RegExp JIT + Zero-TLS RegExp Slices + `StringBumpArena` (`0xFD`) (`R2_marked` `0.75×` Bun VPS, `L4_marked` `-14.5 s` vs CL):** compiles hot ASCII RegExp patterns straight to x86-64 via `kodra-x64`, eliminates TLS `RefCell` overhead on `0/1/full/>24B` slices, and allocates transient strings in a 2 MiB O(1)-reset bump arena (`STR_INTERN_MAX_LEN = 24`, `0xFE` slices `>= 25 B`, `MatchArrayPool`).
2. **Immix Bump-Pointer Nursery + Zero-Amnesia Minor GC + `MonoGetFast::Missing` (`R1_zod` `0.55×` V8 VPS, `L5_zod` `-17.5 s` in one release):** 4-instruction bump allocation across Baseline and Apex, preserving Tier-2 ICs across ordinary Minor GCs (`ic_valid_epoch` decoupled from `total_gc_runs`), straight-line `prop_ic.state == 5` missing-property cache, and 2-way `PropStubCache`.
3. **Dynamic-`uv_ptr` Multi-Instance Factory Closure Inlining + Mid-Loop OSR (`jit_promote_chunk_osr`) + `BoundFn` Soundness Fix (`R4_superjson` `2.26×` vs CL, `08_regexp` `3.55×` V8 VPS):** inlines factory closures across distinct instances by loading `chdr.uv_ptr` dynamically, eliminates O(heap) closure scans, and promotes hot loops mid-iteration directly from Baseline into Tier-2 Apex.

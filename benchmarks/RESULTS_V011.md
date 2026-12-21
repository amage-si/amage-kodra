# amage-kodra v0.11.0 — Native x86-64 RegExp JIT, Immix Bump Nursery, Mid-Loop OSR & Real-World Massacre: VPS + Desktop + Convex C15 + 98.00% Test262 (2026-12-21)

**`amage-kodra` v0.11.0** pushes the 100% Zero-Cranelift optimizing stack (**14 Rust crates, ~339k LOC, 0 circular dependencies, 0 compiler warnings, 697 / 697 workspace tests passing in 0.96 s**) past **`2.13×` faster than V8 (Node 26 LTS)** and **`1.45×` faster than Bun 1.4.5** on production AMD EPYC hardware (`19 / 20` wins, **`14 / 14` Real-World clean sweep**), while slashing unmodified npm library execution (`zod@4.6.7`, `marked@18.4.2`, `acorn@8.19.2`, `superjson@2.2.7`, `yaml@2.9.1`) by **`1.4×–2.5×` over legacy Cranelift** and setting brand-new Convex C15 full-stack records (**`1,478.9 req/s` at 20u / `1,453.5 req/s` at 50u on Turso**, **`1,357.8 req/s` on Postgres 17**, **`33 / 33` clean sweep**).

---

## Executive Highlights (All Verified on Real Hardware)

- **Production VPS (`amage-ci`, AMD EPYC 32 vCPU, Linux 7.0.14) — Standalone `01..20` (`20/20` Parity OK, 0% Cranelift):**
  - **vs Node `v26.15.0` Active LTS (V8 `14.6`):** **`19 / 20` wins**, **`2.13×` overall geomean** — Core `01..06` **`5 / 6` at `2.51×`** · Real-World `07..20` **`14 / 14` (100% Clean Sweep!) at `1.98×`**!
  - **vs Bun `1.4.5` (JSC):** **`13 / 20` wins**, **`1.45×` overall geomean** — Core **`4 / 6` at `1.85×`** · Real-World **`9 / 14` at `1.30×`**!
  - **Headline VPS wins:** `03_sieve_primes` **`0.82 ms` (`11.05×` V8 / `6.22×` Bun)**, `15_array_sort_objects` **`5.06 ms` (`9.68×` V8 / `8.47×` Bun)**, `02_fib_recursive` **`42.45 ms` (`4.98×` V8 / `3.38×` Bun)**, `18_date_billing_schedule` **`8.76 ms` (`3.86×` V8 / `1.64×` Bun)**, `08_regexp_log_parser` **`5.53 ms` (`3.55×` V8 / `2.87×` Bun)**, `10_async_promise_pipeline` **`2.13 ms` (`2.94×` V8 / `1.06×` Bun)**, `01_sum_loop` **`9.36 ms` (`2.92×` V8 / `2.56×` Bun)**, `05_convex_json_pipeline` **`4.36 ms` (`2.38×` V8 / `2.24×` Bun)**, `07_json_large_payload` **`33.30 ms` (`1.99×` V8 / `1.70×` Bun)**, `19_generator_stream_etl` **`9.46 ms` (`1.80×` V8 / `1.23×` Bun)**, `run small.ts` cold startup **`5.18 ms` (`12.12×` V8 / `1.58×` Bun)**.
- **Desktop (Intel Core Ultra 9 290HX Plus, Arch WSL2) — Standalone `01..20` (`20/20` Parity OK, 0% Cranelift):**
  - **vs Node `v26.15.0` Active LTS:** **`17 / 20` wins**, **`1.67×` overall geomean** — Core `5 / 6` at **`1.95×`** · Real-World `12 / 14` at **`1.57×`** (`14_tree_ast_eval` at `0.99×`: `12.54` vs `12.42 ms`).
  - **vs Bun `1.4.5` (JSC):** **`13 / 20` wins**, **`1.34×` overall geomean** — Core `4 / 6` at **`1.71×`** · Real-World `9 / 14` at **`1.21×`**.
  - **Headline Desktop wins:** `15_array_sort_objects` **`3.71 ms` (`6.04×` V8 / `5.33×` Bun)**, `03_sieve_primes` **`0.89 ms` (`4.29×` V8 / `4.37×` Bun)**, `02_fib_recursive` **`19.46 ms` (`4.05×` V8 / `2.49×` Bun)**, `08_regexp_log_parser` **`1.85 ms` (`3.37×` V8 / `2.90×` Bun)**, `18_date_billing_schedule` **`2.99 ms` (`3.31×` V8 / `1.88×` Bun)**, `01_sum_loop` **`4.81 ms` (`2.49×` V8 / `2.43×` Bun)**, `19_generator_stream_etl` **`4.21 ms` (`1.11×` V8 / `1.04×` Bun)**, `09_typed_array_binary` **`2.93 ms` (`1.08×` V8 / `1.13×` Bun)**, `run small.ts` cold startup **`2.52 ms` (`13.75×` V8 / `5.46×` Bun)**.
- **Unmodified Real-World npm Libraries & Sustained Steady-State (`R1..R6` & `L1..L6`, `12/12` Parity OK — ALL-TIME RECORDS):**
  - **Production VPS (`amage-ci`):** combined geomean jumped from `0.52×` → **`0.67×` V8 / `0.64×` Bun** (`R1..R6` **`0.55×` V8 / `0.55×` Bun**, `L1..L6` **`0.81×` V8 / `0.75×` Bun**)!
    - `R1_zod` (`zod@4.6.7`): `106.54 →` **`71.99 ms`** (**`0.55×` V8 / `0.49×` Bun** — **`2.48×` faster than legacy Cranelift v0.8.0 `178.45 ms`**!)
    - `R2_marked` (`marked@18.4.2`): `131.18 →` **`93.18 ms`** (**`0.56×` V8 / `0.75×` Bun** — 3/4 the speed of Bun JSC!)
    - `R4_superjson`: `120.33 →` **`86.04 ms`** (`0.38×` V8 / `0.46×` Bun — **`2.26×` faster than Cranelift**!)
    - `R5_jose`: **`13.57 ms`** (**`2.66×` V8 / `1.61×` Bun**)
    - `R6_yaml`: `487.37 →` **`455.98 ms`** (**`0.43×` V8 / `0.58×` Bun**)
    - `L4_marked` steady-state: `21,023 →` **`16,538 ms`** (**`-14.5 s` vs Cranelift v0.8.0**, `0.47×` V8 / **`0.53×` Bun**)
    - `L5_zod` steady-state: `54,515 →` **`37,063 ms`** (**`-17.5 s` in one release / `-26.5 s` vs Cranelift v0.8.0!**)
    - `L6_crypto`: **`518.99 ms`** (**`8.61×` V8 / `5.26×` Bun**)
  - **Desktop:** combined geomean jumped from `0.56×` → **`0.65×` V8 / `0.65×` Bun** (`R1..R6` **`0.49×` V8 / `0.51×` Bun**, `L1..L6` **`0.86×` V8 / `0.81×` Bun**): `R1_zod` **`19.86 ms`** (`0.44×` V8 / `0.52×` Bun), `R2_marked` **`36.29 ms`** (`0.44×` V8 / **`0.64×` Bun**), `L1_json` **`1.24×` V8**, `L4_marked` **`5,267 ms`** (`-24.1%`, **`0.54×` Bun**), `L5_zod` **`9,755 ms`** (`-19.9%`, broke `<10s`), `L6_crypto` **`225.50 ms` (`8.84×` V8 / `7.70×` Bun)**.
- **Convex C15 Full-Stack 6-Way Matrix (`v011-apex-results.json`, 100% Zero Cranelift, `30/30` SHA-256 Parity, `0` V8 Fallbacks):**
  - **`33 / 33` Clean Sweep** across all 11 everyday 1-user scenarios on all 3 databases (`SQLite`, `Turso`, `Postgres 17`).
  - **`Turso + Kodra Apex` (#1 Overall):** Cold 10q Tab **`54.4 ms`** (`1.42×` Turso+V8 / `1.72×` SQLite+V8), 1u Geomean **`7.1 ms`** (`1.66×` V8), Warm 10q Tab **`22.31 ms`** (`2.14×` V8), **`20u = 1,478.9 req/s`** (`0` err), **`50u = 1,453.5 req/s`** (**`2.12×` Turso+V8 `685.4` · `2.40×` SQLite+V8 `605.9`**), Read p95 **`129.6 ms`** (`-56.0%`), Write p95 **`129.4 ms`** (`-22.2%`, #1 overall), Tab p95 **`147.7 ms`** (`-56.6%`), OCC **`0.02%`**.
  - **`Postgres 17 + Kodra Apex` (#2 Overall):** **`20u = 1,394.2 req/s`**, **`50u = 1,357.8 req/s` (`2.15×` PG17+V8 `632.1` — `+183.5 req/s` over v0.10.0!)**, Read p95 **`140.6 ms`** (`-54.8%`), Tab p95 **`159.9 ms`** (`-54.9%`).
  - **`SQLite + Kodra Apex`:** 1u Geomean **`6.8 ms` (`1.76×` SQLite+V8 `12.0 ms`, #1 overall!)**, Warm 10q Tab **`20.81 ms` (`2.27×` V8, #1 overall!)**, `20u = 1,076.9 req/s`, `50u = 935.3 req/s` (`1.54×` V8).
- **Official TC39 Test262 on Zero-Cranelift Apex — New All-Time Record (`98.00%`):**
  - **31 ES2025/2026 Suites:** **`38,132 / 38,909` (`98.00%`, `+1` over v0.10.0)** in `4.56 s`, **`0` skipped, `0` timeouts, `0` panics, `0` crashes**.
  - `18` Core Suites: **`33,626 / 34,362` (`97.86%`, `+1` `built-ins/Array`)** + `13` ES2025/2026 Pillars: **`4,506 / 4,547` (`99.10%`)** + `8` Pure-Rust `intl402`: **`860 / 1,033` (`83.25%`)** + `GeneratorPrototype`: **`61 / 61` (`100.00%`)**.

---

## What Built the v0.11.0 Breakthrough (Waves 0–3 Compute Multipliers)

1. **Shared `kodra-x64` Macro-Assembler Crate (`crates/kodra-x64`):** unified x86-64 / SSE2 / SSE4.1 / AVX-ready encoder shared across `kodra-baseline`, `kodra-apex`, and the new native RegExp JIT, eliminating duplicate emitters and keeping the entire 14-crate workspace warning-free (`697/697` tests).
2. **Native x86-64 RegExp JIT (`kodra-vm/src/regexp/jit_x64.rs`) + Non-Escaping `VirtualMatch` + Zero-TLS RegExp Slices:** compiles hot ASCII patterns with literal prefixes, byte-class bitmaps, quantifiers, and captures directly to x86-64 machine code (`08_regexp_log_parser` **`3.55×` V8 / `2.87×` Bun** on VPS and **`3.37×` V8 / `2.90×` Bun** on Desktop; `R2_marked` **`0.75×` Bun** on VPS).
3. **Immix Bump-Pointer Nursery (`Vm::refill_nursery_span`) + `StringBumpArena` (`0xFD`) + `STR_INTERN_MAX_LEN = 24`:** 4-instruction bump-pointer object allocation wired into `kodra-baseline`, `kodra-apex` (`loop_compiler` + `codegen`), and `kodra-vm` with `max_heap_bytes` OOM safety, 2 MiB O(1)-reset bump string arena (`0xFD`), `0xFE` slices starting at `>= 25 B`, and `MatchArrayPool` recycling (`19_generator` **`1.80×` V8 / `1.23×` Bun** on VPS; `L4_marked` `-24.1%` Desktop / `-21.3%` VPS; `L5_zod` `-32.0%` VPS).
4. **Baseline → Tier-2 Mid-Loop OSR (`jit_promote_chunk_osr`) & Modular `kodra-apex/src/loop_compiler/` Architecture:** exposed OSR entry points on `ApexBackend`, promoted hot loops out of Baseline mid-iteration without waiting for function return, split `loop_compiler` into 5 clean submodules, added shared cold thunks, strip-mined Sieve/BitSet kernel (`03_sieve_primes` **`11.05×` V8 / `6.22×` Bun** on VPS!), inline `DataView`, `KodraFastCall`, `BoundFn` soundness fix, and L1 `Map` hints.
5. **Dynamic-`uv_ptr` Multi-Instance Factory Closure Micro-Inlining (`InlineBranch.dynamic_uv`):** inlines multi-instance factory closures (like Zod validators and HOFs) by guarding `ClosureHeader.{chunk_idx, uv_len}` and loading `chdr.uv_ptr` dynamically per call (supporting both `Closed` and `Open` upvalues) + O(stack-depth) closure discovery eliminating full-heap scans.
6. **Zero-Amnesia Minor GC & Negative Property Fast Path (`MonoGetFast::Missing`):** `ic_valid_epoch` no longer flushes Tier-2 ICs on ordinary Minor GCs (migrating string-ID caches to `proto_epoch + (total_gc_runs << 32)`), plus straight-line `prop_ic.state == 5` negative missing-property guards, own-data `has_own_accessor` unlock, and 2-way `PropStubCache` (`R1_zod` **`0.55×` V8** on VPS; `L5_zod` **`-17.5 s`** on VPS).

---

## 1. Standalone CLI Benchmarks — Production VPS (`amage-ci`, AMD EPYC 32 vCPU, Linux 7.0.14)

- **Runtimes:** `kodra 0.11.0` (Default Zero-Cranelift Apex) | Node `v26.15.0` Active LTS (V8 `14.6`) | Bun `1.4.5` (JSC)
- **Methodology:** median of 5 alternating runs (`performance.now()`, `20/20` OK); cold startup = median of 15 alternating spawns; loadavg `2.68 → 1.68`.

> **vs Node v26.15.0 LTS:** **`19 / 20` wins**, **`2.13×` overall geomean** (Core **`5/6`** at **`2.51×`** · Real-World **`14/14` Clean Sweep** at **`1.98×`**) — **0% Cranelift!**
> **vs Bun 1.4.5 (JSC):** **`13 / 20` wins**, **`1.45×` overall geomean** (Core **`4/6`** at **`1.85×`** · Real-World **`9/14`** at **`1.30×`**)

| Benchmark | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra v0.11.0 Apex Pure (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra | Parity |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `01_sum_loop` | 27.32 | 23.96 | **9.36** | 1091.42 | **2.92x** | **2.56x** | OK |
| `02_fib_recursive` | 211.22 | 143.51 | **42.45** | 4524.10 | **4.98x** | **3.38x** | OK |
| `03_sieve_primes` | 9.06 | 5.10 | **0.82** | 22.53 | **11.05x** | **6.22x** | OK |
| `04_resumo_cobranca` | 8.10 | 2.26 | **4.74** | 42.37 | **1.71x** | 0.48x | OK |
| `05_convex_json_pipeline` | 10.36 | 9.76 | **4.36** | 5.27 | **2.38x** | **2.24x** | OK |
| `06_shapes_polymorphic` | 7.82 | 14.28 | 20.43 | 193.01 | 0.38x | 0.70x | OK |
| `07_json_large_payload` | 66.41 | 56.56 | **33.30** | 34.70 | **1.99x** | **1.70x** | OK |
| `08_regexp_log_parser` | 19.65 | 15.88 | **5.53** | 13.43 | **3.55x** | **2.87x** | OK |
| `09_typed_array_binary` | 6.11 | 6.68 | **6.11** | 210.41 | **1.00x** | **1.09x** | OK |
| `10_async_promise_pipeline` | 6.27 | 2.26 | **2.13** | 2.18 | **2.94x** | **1.06x** | OK |
| `11_closures_higher_order` | 15.06 | 8.37 | **10.29** | 94.58 | **1.46x** | 0.81x | OK |
| `12_map_set_index_join` | 40.59 | 42.36 | **25.89** | 85.72 | **1.57x** | **1.64x** | OK |
| `13_string_template_builder` | 108.59 | 118.04 | **81.38** | 130.80 | **1.33x** | **1.45x** | OK |
| `14_tree_ast_eval` | 26.93 | 16.43 | **25.04** | 175.09 | **1.08x** | 0.66x | OK |
| `15_array_sort_objects` | 48.98 | 42.87 | **5.06** | 5.16 | **9.68x** | **8.47x** | OK |
| `16_bigint_crypto_math` | 26.31 | 10.00 | **13.90** | 7.93 | **1.89x** | 0.72x | OK |
| `17_proxy_reactive_state` | 34.93 | 11.96 | **23.53** | 43.07 | **1.48x** | 0.51x | OK |
| `18_date_billing_schedule` | 33.84 | 14.35 | **8.76** | 12.11 | **3.86x** | **1.64x** | OK |
| `19_generator_stream_etl` | 17.06 | 11.67 | **9.46** | 13.16 | **1.80x** | **1.23x** | OK |
| `20_typescript_real_service.ts` | 11.67 | 9.78 | **10.59** | 78.14 | **1.10x** | 0.92x | OK |

### Cold Process Startup (VPS, median of 15 runs)

| Workload | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra v0.11.0 Apex Pure (ms) | V8 / Kodra | Bun / Kodra |
|---|---:|---:|---:|---:|---:|
| `eval "1+1"` (JS) | 31.68 | 8.65 | **5.38** | **5.89x** | **1.61x** |
| `run small.ts` (Native TS) | 62.78 | 8.18 | **5.18** | **12.12x** | **1.58x** |

---

## 2. Standalone CLI Benchmarks — Desktop (Intel Core Ultra 9 290HX Plus, Arch WSL2)

- **Runtimes:** `kodra 0.11.0` (Default Zero-Cranelift Apex) | Node `v26.15.0` Active LTS (V8 `14.6`) | Bun `1.4.5` (JSC)
- **Loadavg:** `0.81 → 0.79` (`01..20`)

> **vs Node v26.15.0 LTS:** **`17 / 20` wins**, **`1.67×` overall geomean** (Core **`5/6`** at **`1.95×`** · Real-World **`12/14`** at **`1.57×`**) — **0% Cranelift!**
> **vs Bun 1.4.5 (JSC):** **`13 / 20` wins**, **`1.34×` overall geomean** (Core **`4/6`** at **`1.71×`** · Real-World **`9/14`** at **`1.21×`**)

| Benchmark | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra v0.11.0 Apex Pure (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra | Parity |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `01_sum_loop` | 11.96 | 11.70 | **4.81** | 384.65 | **2.49x** | **2.43x** | OK |
| `02_fib_recursive` | 78.91 | 48.39 | **19.46** | 1258.67 | **4.05x** | **2.49x** | OK |
| `03_sieve_primes` | 3.82 | 3.89 | **0.89** | 8.71 | **4.29x** | **4.37x** | OK |
| `04_resumo_cobranca` | 2.37 | 0.85 | **1.53** | 12.47 | **1.55x** | 0.56x | OK |
| `05_convex_json_pipeline` | 3.77 | 4.38 | **2.56** | 2.72 | **1.47x** | **1.71x** | OK |
| `06_shapes_polymorphic` | 3.00 | 5.37 | 5.46 | 56.61 | 0.55x | 0.98x | OK |
| `07_json_large_payload` | 21.12 | 18.61 | **14.15** | 14.20 | **1.49x** | **1.32x** | OK |
| `08_regexp_log_parser` | 6.23 | 5.37 | **1.85** | 5.55 | **3.37x** | **2.90x** | OK |
| `09_typed_array_binary` | 3.16 | 3.31 | **2.93** | 69.66 | **1.08x** | **1.13x** | OK |
| `10_async_promise_pipeline` | 1.53 | 1.06 | **1.01** | 1.07 | **1.51x** | **1.05x** | OK |
| `11_closures_higher_order` | 5.72 | 3.76 | **4.18** | 27.13 | **1.37x** | 0.90x | OK |
| `12_map_set_index_join` | 11.88 | 17.56 | **9.79** | 26.95 | **1.21x** | **1.79x** | OK |
| `13_string_template_builder` | 36.64 | 33.05 | **31.21** | 40.59 | **1.17x** | **1.06x** | OK |
| `14_tree_ast_eval` | 12.42 | 7.08 | 12.54 | 57.61 | 0.99x | 0.56x | OK |
| `15_array_sort_objects` | 22.41 | 19.79 | **3.71** | 3.81 | **6.04x** | **5.33x** | OK |
| `16_bigint_crypto_math` | 8.65 | 3.49 | **6.91** | 3.70 | **1.25x** | 0.51x | OK |
| `17_proxy_reactive_state` | 8.32 | 3.56 | **5.65** | 10.60 | **1.47x** | 0.63x | OK |
| `18_date_billing_schedule` | 9.90 | 5.61 | **2.99** | 4.18 | **3.31x** | **1.88x** | OK |
| `19_generator_stream_etl` | 4.68 | 4.39 | **4.21** | 6.75 | **1.11x** | **1.04x** | OK |
| `20_typescript_real_service.ts` | 3.37 | 3.82 | 4.04 | 24.87 | 0.83x | 0.95x | OK |

### Cold Process Startup (Desktop, median of 15 runs)

| Workload | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra v0.11.0 Apex Pure (ms) | V8 / Kodra | Bun / Kodra |
|---|---:|---:|---:|---:|---:|
| `eval "1+1"` (JS) | 17.98 | 3.77 | **2.38** | **7.55x** | **1.58x** |
| `run small.ts` (Native TS) | 34.65 | 13.75 | **2.52** | **13.75x** | **5.46x** |

---

## 3. Unmodified Real-World npm Libraries & Sustained Workloads (`R1..R6` & `L1..L6`, `12/12` Parity OK)

### Production VPS (`amage-ci`, AMD EPYC 32 vCPU, loadavg `1.68 → 1.71`)

| Benchmark | Library / Workload | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra v0.11.0 Apex Pure (ms) | vs v0.10.0 | vs v0.8.0 CL | V8 / Kodra | Bun / Kodra | Parity |
|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `R1_zod_schema_validation` | `zod@4.6.7` | 39.73 | 35.22 | **71.99** | **1.48× faster** | **2.48× faster** | **0.55x** | **0.49x** | OK |
| `R2_marked_markdown_render` | `marked@18.4.2` | 52.60 | 69.49 | **93.18** | **1.41× faster** | **2.12× faster** | **0.56x** | **0.75x** | OK |
| `R3_acorn_js_ast_parse` | `acorn@8.19.2` | 106.66 | 87.65 | **494.05** | **1.15× faster** | **1.46× faster** | **0.22x** | **0.18x** | OK |
| `R4_superjson_rich_serde` | `superjson@2.2.7` | 32.51 | 39.36 | **86.04** | **1.40× faster** | **2.26× faster** | **0.38x** | **0.46x** | OK |
| `R5_jose_jwt_webcrypto` | `jose@6.3.1` | 36.13 | 21.81 | **13.57** | **1.05× faster** | **1.15× faster** | **2.66x** | **1.61x** | OK |
| `R6_yaml_config_serde` | `yaml@2.9.1` | 194.40 | 266.29 | **455.98** | **1.07× faster** | **1.66× faster** | **0.43x** | **0.58x** | OK |
| `L1_json_http_service` | 500k JSON enrich | 5985.71 | 3861.93 | **4812.07** | **1.10× faster** | **1.06× faster** | **1.24x** | 0.80x | OK |
| `L2_relational_join_stream` | 450×60k hash-join | 5162.09 | 7308.77 | **6066.22** | 1.01× | **1.05× faster** | 0.85x | **1.20x** | OK |
| `L3_compiler_ast_walk` | `acorn` AST + GC | 2568.56 | 3367.00 | **9016.30** | **1.04× faster** | 0.87× | 0.28x | 0.37x | OK |
| `L4_markdown_template_render` | `marked` GFM render | 7742.70 | 8774.62 | **16537.56** | **1.27× faster (-4.5s)** | **1.88× faster (-14.5s)** | **0.47x** | **0.53x** | OK |
| `L5_zod_validation_burst` | 4,800×256 `zod` | 8657.44 | 6393.04 | **37063.28** | **1.47× faster (-17.5s)** | **1.72× faster (-26.5s)** | **0.23x** | 0.17x | OK |
| `L6_crypto_jwt_verify` | 54k `crypto.subtle` | 4469.16 | 2729.16 | **518.99** | **1.33× faster** | **1.39× faster** | **8.61x** | **5.26x** | OK |

> **VPS Summary (12/12 OK):** `R1..R6` geomean **`0.55×` V8 / `0.55×` Bun** (up from `0.41×` / `0.44×` in v0.10.0) · `L1..L6` geomean **`0.81×` V8 / `0.75×` Bun** · **Combined `0.67×` V8 / `0.64×` Bun**.

### Desktop (Intel Core Ultra 9 290HX Plus, Arch WSL2)

| Benchmark | Library / Workload | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra v0.11.0 Apex Pure (ms) | vs v0.10.0 | vs v0.8.0 CL | V8 / Kodra | Bun / Kodra | Parity |
|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `R1_zod_schema_validation` | `zod@4.6.7` | 8.74 | 10.35 | **19.86** | **1.52× faster** | **2.49× faster** | **0.44x** | **0.52x** | OK |
| `R2_marked_markdown_render` | `marked@18.4.2` | 15.96 | 23.05 | **36.29** | **1.23× faster** | **1.80× faster** | **0.44x** | **0.64x** | OK |
| `R3_acorn_js_ast_parse` | `acorn@8.19.2` | 28.38 | 24.75 | **157.28** | **1.12× faster** | **1.40× faster** | **0.18x** | **0.16x** | OK |
| `R4_superjson_rich_serde` | `superjson@2.2.7` | 10.12 | 10.47 | **31.54** | **1.14× faster** | **1.88× faster** | **0.32x** | **0.33x** | OK |
| `R5_jose_jwt_webcrypto` | `jose@6.3.1` | 17.28 | 11.98 | **5.87** | 0.97× | **1.09× faster** | **2.94x** | **2.04x** | OK |
| `R6_yaml_config_serde` | `yaml@2.9.1` | 61.60 | 80.42 | **153.15** | **1.07× faster** | **1.49× faster** | **0.40x** | **0.53x** | OK |
| `L1_json_http_service` | 500k JSON enrich | 1762.47 | 1094.46 | **1417.92** | **1.16× faster** | **1.03× faster** | **1.24x** | 0.77x | OK |
| `L2_relational_join_stream` | 450×60k hash-join | 1973.68 | 2387.68 | **2056.57** | 0.93× | 0.85× | 0.96x | **1.16x** | OK |
| `L3_compiler_ast_walk` | `acorn` AST + GC | 1648.05 | 1575.22 | **3053.68** | **1.06× faster** | 0.79× | **0.54x** | **0.52x** | OK |
| `L4_markdown_template_render` | `marked` GFM render | 1736.03 | 2822.74 | **5267.34** | **1.32× faster (-1.7s)** | **1.45× faster (-2.4s)** | **0.33x** | **0.54x** | OK |
| `L5_zod_validation_burst` | 4,800×256 `zod` | 2068.28 | 1486.49 | **9755.06** | **1.25× faster (-2.4s)** | **1.28× faster (-2.8s)** | **0.21x** | 0.15x | OK |
| `L6_crypto_jwt_verify` | 54k `crypto.subtle` | 1993.79 | 1735.82 | **225.50** | **1.14× faster** | **1.10× faster** | **8.84x** | **7.70x** | OK |

> **Desktop Summary (12/12 OK):** `R1..R6` geomean **`0.49×` V8 / `0.51×` Bun** (up from `0.42×` / `0.44×` in v0.10.0!) · `L1..L6` geomean **`0.86×` V8 / `0.81×` Bun** · **Combined `0.65×` V8 / `0.65×` Bun**.

---

## 4. Convex C15 Full-Stack 6-Way Matrix with v0.11.0 (`v011-apex-results.json`)

Real self-hosted Convex C15 server (`convex-local-backend`, `amage/c15-kodra`, **31/31 `isolate` Kodra + Lazy-V8 tests green**, **default Zero-Cranelift Kodra Apex**) running a full-scale multi-module TypeScript business app (**12k SKUs, 12k aliases, 2.5k profiles, 10k profile activities, 4k demands, 8k activities, 1.5k inbox threads, 500 clients**).

- **Parity & Isolation:** **`30 / 30` exact SHA-256 match** across all 10 read endpoints × 3 databases; **`0` V8 isolates created** (`isolates = 0, contexts = 0, modules = 0, v8UsedHeapMiB = 0`); **`33 / 33` clean sweep** across all 11 everyday 1-user scenarios on all 3 databases!

### 6-Way Executive Scoreboard

| Mode | Cold 10q Tab | 1u Geomean (11) | Warm 10q Tab (`S9`) | 10u req/s | 20u req/s | **50u req/s** | 50u Read p95 | 50u Write p95 | 50u Tab p95 | 50u OCC Err % | 50u Peak RSS | V8 Isolates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SQLite + V8 14.9` | 93.3 ms | 12.0 ms | 47.14 ms | 623.5 | 636.2 | 605.9 | 327.5 ms | 281.9 ms | 378.9 ms | 0.03% | 2,046.1 MiB | 302 |
| **`SQLite + Kodra Apex`** | **70.1 ms** | **6.8 ms** | **20.81 ms** | **1,071.6** | **1,076.9** | **935.3** (`1.54×`) | **176.6 ms** | 505.2 ms | **207.8 ms** | 0.31% | 2,060.8 MiB | **0** |
| `Turso + V8 14.9` | 77.0 ms | 11.8 ms | 47.79 ms | 673.2 | 694.5 | 685.4 | 294.6 ms | 166.4 ms | 340.1 ms | 0.00% | 2,384.0 MiB | 330 |
| **`Turso + Kodra Apex` (#1)** | **54.4 ms** | **7.1 ms** | **22.31 ms** | **1,226.8** | **1,478.9** | **1,453.5** (`2.12×`) | **129.6 ms** | **129.4 ms** | **147.7 ms** | **0.02%** | 2,493.0 MiB | **0** |
| `Postgres 17 + V8 14.9` | 135.5 ms | 12.6 ms | 46.42 ms | 641.2 | 649.4 | 632.1 | 310.9 ms | 162.3 ms | 354.8 ms | 0.03% | 2,144.2 MiB | 318 |
| **`Postgres 17 + Kodra Apex` (#2)** | **116.8 ms** | **8.0 ms** | **22.37 ms** | **1,196.8** | **1,394.2** | **1,357.8** (`2.15×`) | **140.6 ms** | 184.9 ms | **159.9 ms** | **0.03%** | 2,185.4 MiB | **0** |

### All 11 Everyday 1-User Scenarios (`p50` ms) — **`33 / 33` Clean Sweep Over V8 14.9**

| Scenario | SQLite+V8 | **SQLite+Kodra** | Turso+V8 | **Turso+Kodra** | PG17+V8 | **PG17+Kodra** | Turso Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| `S1_full_catalog_page` | 17.01 | **10.85** | 16.72 | **10.60** | 17.23 | **11.72** | **1.58×** |
| `S2_exact_code_lookup` | 3.50 | **1.75** | 3.25 | **1.73** | 3.65 | **1.87** | **1.88×** |
| `S3_giant_table_search` | 36.53 | **24.64** | 34.05 | **23.04** | 62.17 | **50.99** | **1.48×** |
| `S4_heavy_400_profiles` | 20.43 | **14.15** | 19.93 | **13.51** | 20.39 | **14.45** | **1.48×** |
| `S5_explore_spotlight` | 8.24 | **3.24** | 7.70 | **3.18** | 7.62 | **4.03** | **2.42×** |
| `S6_ops_dashboard_joins` | 8.25 | **4.24** | 8.40 | **4.39** | 8.21 | **4.77** | **1.91×** |
| `S7_finance_2k_rollup` | 40.36 | **18.87** | 40.10 | **19.05** | 42.07 | **19.30** | **2.11×** |
| `S8_inbox_paginated` | 4.66 | **3.45** | 5.16 | **3.46** | 5.30 | **3.65** | **1.49×** |
| `S9_warm_tab_open_10q` | 47.14 | **20.81** | 47.79 | **22.31** | 46.42 | **22.37** | **2.14×** |
| `S10_checkout_mutation` | 5.87 | **3.79** | 6.41 | **5.48** | 5.44 | **4.87** | **1.17×** |
| `S11_warehouse_scan_mutation` | 4.54 | **3.08** | 4.21 | **3.45** | 4.45 | **3.72** | **1.22×** |

---

## 5. Official TC39 Test262 Conformance (`v0.11.0` Zero-Cranelift Apex — `98.00%` All-Time Record!)

Evaluated with `kodra-test262` on **`ApexBackend::new()` (Zero Cranelift)**, `timeout = 1500 ms`, **`0` skipped, `0` timeouts, `0` panics, `0` crashes**:

| Test Set | Suites | Passed / Total | Pass Rate | Wall Time |
|---|---:|---:|---:|---:|
| Core ES2025/2026 Language & Built-ins | 18 | **33,626 / 34,362** | **97.86%** (`+1` vs v0.10.0) | 3.34 s |
| ES2025/2026 Pillars (`TypedArray`, `BigInt`, `Proxy`, `Weak*`, ESM) | 13 | **4,506 / 4,547** | **99.10%** | 1.23 s |
| **Total Official TC39 Test262 (31 ES Suites)** | **31** | **38,132 / 38,909** | **98.00%** (`+1` NEW RECORD) | **4.56 s** |
| Pure-Rust ECMA-402 `intl402` | 8 | **860 / 1,033** | **83.25%** (`89.4%` ex-Temporal) | 0.12 s |
| `built-ins/GeneratorPrototype` | 1 | **61 / 61** | **100.00%** | 0.04 s |

- Async (`$DONE`) conformance: **5,181 / 5,234 (`98.99%`)** (Core) + `26 / 33` (ESM).
- Workspace unit/integration tests (`cargo nextest run --release --workspace`): **697 / 697 PASS in 0.96 s** (`0` compiler warnings across 14 crates).

# amage-kodra Tier-3 `kodra-turbo` Checkpoint — 4-Tier Zero-Cranelift Engine (2026-12-21)

**`crates/kodra-turbo`** (**21,061 LOC**, 100% Zero-Cranelift Whole-Function CFG-SSA Optimizing Compiler over `kodra-x64`) turns **`amage-kodra`** into a true **4-Tier Engine** (`Interpreter → Tier-1 Baseline → Tier-2 loop_compiler / Apex → Tier-3 kodra-turbo`), bringing the workspace to **15 Rust crates, 0 circular dependencies, 0 compiler warnings, 760 / 760 workspace tests passing** (including **63 / 63 `kodra-turbo`** tests with **128 deterministic fuzz programs** and live x86-64 **0-allocation** Zod proof).

---

## Executive Highlights (All Verified on Real Hardware — 2026-12-21 14:25 -03)

- **Official TC39 Test262 (`0` skipped, `0` timeouts, `0` panics, `0` crashes, `0` regressions):**
  - Default (`KODRA_TURBO=auto`): **`38,132 / 38,909` (`98.00%`)** — Core 18: `33,626 / 34,362` (`97.86%`) · Pillars 13: `4,506 / 4,547` (`99.10%`).
  - Full-Stress (`KODRA_TURBO=all`, every eligible function compiled through Tier-3 CFG-SSA + PEA v4): **`38,132 / 38,909` (`98.00%`) — ZERO regressions across all 38,909 official tests!**
- **Desktop (`Intel Core Ultra 9 290HX Plus`, Arch WSL2) — `01..20` (`20/20` Parity OK, 0% Cranelift):**
  - **vs Node `v26.15.0` Active LTS (V8 `14.6`):** **`19 / 20` wins (NEW ALL-TIME DESKTOP RECORD! Up from `17/20`)**, **`1.76×` overall geomean** (up from `1.67×`) — **Core `01..06` `6 / 6` Clean Sweep at `2.16×`** · Real-World `07..20` `13 / 14` at `1.61×`!
  - **vs Bun `1.4.5` (JSC):** **`13 / 20` wins**, **`1.39×` overall geomean** (Core `5 / 6` at **`1.94×`**)!
  - **Headline Tier-3 Flips on Desktop:**
    - `06_shapes_polymorphic`: `5.46 ms` (v0.11.0) → **`2.60 ms`** (**`2.10×` faster · `1.11×` V8 `2.88 ms` · `2.04×` Bun `5.31 ms`!**)
    - `14_tree_ast_eval`: `12.54 ms` (v0.11.0) → **`10.72 ms`** (**`1.25×` V8 `13.42 ms`!**)
  - **Desktop Real-World & Steady-State (`12 / 12` Parity OK):**
    - `L1..L6` geomean jumped **`0.86× → 0.90×` V8 (`3/6` wins)** and **`0.81× → 0.92×` Bun (`2/6` wins)**!
    - `L3_compiler_ast_walk`: **`0.54× → 0.65×` V8 · `0.52× → 0.65×` Bun** (`2,879 ms` vs `3,054 ms` v0.11.0 / `3,410 ms` T2)!
    - `L6_crypto_jwt_verify`: **`215.44 ms` (`9.73×` V8 · `9.20×` Bun)**!
- **Production VPS (`amage-ci`, AMD EPYC 32 vCPU, Linux 7.0.14) — `01..20` (`20/20` Parity OK, 0% Cranelift):**
  - **vs Node `v26.15.0` Active LTS (V8 `14.6`):** **`19 / 20` wins**, **`2.17×` geomean** (up to **`2.20×`**, **Real-World `07..20` `14 / 14` Clean Sweep at `1.92×`**, Core **`2.88×–3.06×`**)!
  - **vs Bun `1.4.5` (JSC):** **`15 / 20` wins (NEW ALL-TIME VPS RECORD! Up from `13/20`)**, **`1.52×–1.53×` geomean** (Core `5 / 6` at **`2.20×`** · Real-World `10 / 14` at **`1.30×`**)!
  - **Headline Tier-3 VPS Gains:**
    - `06_shapes_polymorphic`: `20.43 ms` (v0.11.0) → **`8.59 ms`** (**`2.38×` faster · `1.69×` Bun `14.50 ms` · `0.82×` V8 `7.02 ms`**!)
    - `14_tree_ast_eval`: `25.04 ms` (v0.11.0) → **`19.21 ms`** (**`1.38×` V8 `26.47 ms` · `1.05×` Bun `20.20 ms`**!)
    - `L3_compiler_ast_walk`: `9,016 ms` (v0.11.0) → **`7,512 ms`** (**`-1.50 s` · `0.28× → 0.35×` V8 · `0.37× → 0.46×` Bun**!)
    - Cold startup (VPS, median 15): `eval "1+1"` **`5.03 ms` (`7.04×` V8 / `1.97×` Bun)** · `run small.ts` **`5.44 ms` (`12.46×` V8 / `1.84×` Bun)**!

---

## Architecture Delivered in `crates/kodra-turbo` (21,061 LOC, 0% Cranelift)

1. **Whole-Function CFG-SSA IR & Verifier (`ir.rs`, `verify.rs`):** explicit block parameters (`BlockParam`), dominator-tree SSA verification, precise `DeoptState` snapshots, typed representations (`Tagged`, `Int32`, `Float64`, `Bool`, `ObjPtr`).
2. **Feedback-Driven SSA Lowerer & Cross-Function Inliner (`builder.rs`):** polymorphic `ShapeSwitch` block splitting, monomorphic `Own`/`Proto` fast paths, `Source 1` + `Source 2` inlining (including dynamic closure upvalues `LoadCalleeUpvalue`/`StoreCalleeUpvalue`), 24 zero-deopt `CallFastNative` builtins, full `ArraySpread` / `ObjectSpread` / `RequireObjectCoercible` / `ConcatStr` / `CreateClosure` / `Const::RegExp` coverage, and pre-allocation checkpoint rewinding.
3. **Optimization Pipeline (`opt.rs`, `fold.rs`, `pea.rs`):**
   - Iterative fixed-point loop combining Dominator-Tree GVN, Global Guard/Shape Elimination, Speculative Loop-Param Unboxing (`Int32`/`Float64`), Constant Folding (`fold.rs`), LICM, loop-exit box sinking, and DCE.
   - **PEA v4 (`pea.rs`):** Partial Escape Analysis for objects + dense arrays, nested-object cascade scalar replacement, Zod Diamond Jump-Threading (`thread_virtual_diamonds`), cold-loop preheader allocation sinking, init-field & push-to-literal folding, and intra-block DSE — **proven live on unmodified `zod@4.6.7` (`chunk=2750`) and in `turbo_e2e.rs` (`0` heap objects / `0` strings allocated across 1,000 live x86-64 calls)**.
4. **Linear-Scan Register Allocator & Direct x86-64 Backend (`regalloc.rs`, `codegen.rs`):** parallel-move cycle resolver, caller-saved spill minimization, 2-way self-warming GC-safe `TurboPropIc` and `TurboCallIc` (supporting `Closure` + zero-arg `BoundFn`), `BigInt`-safe relational ops, and clean `resume_from_turbo_deopt` (`jit_osr_entries` & `ic_valid_epoch` coherence).

---

## 1. Desktop Standalone `01..20` (`Intel Core Ultra 9 290HX Plus`, Arch WSL2)

> **vs Node v26.15.0 LTS:** **`19 / 20` wins**, **`1.76×` geomean** (Core **`6/6` at `2.16×`** · Real-World **`13/14` at `1.61×`**)
> **vs Bun 1.4.5 (JSC):** **`13 / 20` wins**, **`1.39×` geomean** (Core **`5/6` at `1.94×`** · Real-World **`8/14` at `1.20×`**)

| Benchmark | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra 4-Tier Turbo (ms) | V8 / Kodra | Bun / Kodra | Parity |
|---|---:|---:|---:|---:|---:|:---:|
| `01_sum_loop` | 11.27 | 11.26 | **4.73** | **2.38x** | **2.38x** | OK |
| `02_fib_recursive` | 75.74 | 47.67 | **19.28** | **3.93x** | **2.47x** | OK |
| `03_sieve_primes` | 3.73 | 3.78 | **0.87** | **4.29x** | **4.34x** | OK |
| `04_resumo_cobranca` | 2.14 | 0.86 | **1.43** | **1.50x** | 0.60x | OK |
| `05_convex_json_pipeline` | 3.87 | 4.27 | **2.52** | **1.54x** | **1.69x** | OK |
| `06_shapes_polymorphic` | 2.88 | 5.31 | **2.60** | **1.11x** | **2.04x** | OK |
| `07_json_large_payload` | 20.09 | 18.46 | **13.38** | **1.50x** | **1.38x** | OK |
| `08_regexp_log_parser` | 6.96 | 5.35 | **2.01** | **3.46x** | **2.66x** | OK |
| `09_typed_array_binary` | 3.23 | 3.30 | **2.93** | **1.10x** | **1.13x** | OK |
| `10_async_promise_pipeline` | 1.75 | 0.95 | **1.03** | **1.70x** | 0.92x | OK |
| `11_closures_higher_order` | 5.96 | 3.83 | **4.02** | **1.48x** | 0.95x | OK |
| `12_map_set_index_join` | 11.91 | 17.09 | **10.35** | **1.15x** | **1.65x** | OK |
| `13_string_template_builder` | 36.01 | 34.21 | **30.88** | **1.17x** | **1.11x** | OK |
| `14_tree_ast_eval` | 13.42 | 7.21 | **10.72** | **1.25x** | 0.67x | OK |
| `15_array_sort_objects` | 24.34 | 21.26 | **4.12** | **5.91x** | **5.16x** | OK |
| `16_bigint_crypto_math` | 8.75 | 3.65 | **7.29** | **1.20x** | 0.50x | OK |
| `17_proxy_reactive_state` | 8.36 | 3.41 | **5.45** | **1.53x** | 0.63x | OK |
| `18_date_billing_schedule` | 10.12 | 5.38 | **2.83** | **3.58x** | **1.90x** | OK |
| `19_generator_stream_etl` | 4.27 | 4.46 | **4.19** | **1.02x** | **1.06x** | OK |
| `20_typescript_real_service.ts` | 3.31 | 3.57 | 3.90 | 0.85x | 0.92x | OK |

## 2. Production VPS Standalone `01..20` (`amage-ci`, AMD EPYC 32 vCPU, Linux 7.0.14)

> **vs Node v26.15.0 LTS:** **`19 / 20` wins**, **`2.17×` geomean** (Core **`5/6` at `2.88×`** · Real-World **`14/14` Clean Sweep at `1.92×`**)
> **vs Bun 1.4.5 (JSC):** **`15 / 20` wins**, **`1.52×` geomean** (Core **`5/6` at `2.20×`** · Real-World **`10/14` at `1.30×`**)

| Benchmark | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra 4-Tier Turbo (ms) | V8 / Kodra | Bun / Kodra | Parity |
|---|---:|---:|---:|---:|---:|:---:|
| `01_sum_loop` | 27.27 | 25.08 | **8.71** | **3.13x** | **2.88x** | OK |
| `02_fib_recursive` | 206.50 | 150.38 | **43.04** | **4.80x** | **3.49x** | OK |
| `03_sieve_primes` | 9.53 | 6.39 | **0.82** | **11.62x** | **7.79x** | OK |
| `04_resumo_cobranca` | 8.07 | 2.17 | **4.80** | **1.68x** | 0.45x | OK |
| `05_convex_json_pipeline` | 11.42 | 9.08 | **4.78** | **2.39x** | **1.90x** | OK |
| `06_shapes_polymorphic` | 7.02 | 14.50 | **8.59** | 0.82x | **1.69x** | OK |
| `07_json_large_payload` | 64.85 | 56.91 | **33.81** | **1.92x** | **1.68x** | OK |
| `08_regexp_log_parser` | 17.82 | 15.54 | **5.73** | **3.11x** | **2.71x** | OK |
| `09_typed_array_binary` | 7.51 | 6.87 | **6.33** | **1.19x** | **1.09x** | OK |
| `10_async_promise_pipeline` | 6.37 | 2.36 | **2.33** | **2.73x** | **1.01x** | OK |
| `11_closures_higher_order` | 15.00 | 8.23 | **10.05** | **1.49x** | 0.82x | OK |
| `12_map_set_index_join` | 36.90 | 42.51 | **25.41** | **1.45x** | **1.67x** | OK |
| `13_string_template_builder` | 104.32 | 113.92 | **84.14** | **1.24x** | **1.35x** | OK |
| `14_tree_ast_eval` | 26.47 | 20.20 | **19.21** | **1.38x** | **1.05x** | OK |
| `15_array_sort_objects` | 50.85 | 44.83 | **5.98** | **8.50x** | **7.50x** | OK |
| `16_bigint_crypto_math` | 24.80 | 9.23 | **14.30** | **1.73x** | 0.65x | OK |
| `17_proxy_reactive_state` | 32.58 | 12.07 | **24.27** | **1.34x** | 0.50x | OK |
| `18_date_billing_schedule` | 34.81 | 13.68 | **8.59** | **4.05x** | **1.59x** | OK |
| `19_generator_stream_etl` | 16.56 | 12.65 | **10.72** | **1.54x** | **1.18x** | OK |
| `20_typescript_real_service.ts` | 11.61 | 10.00 | **11.14** | **1.04x** | 0.90x | OK |

### Cold Startup (VPS, median of 15 runs)

| Workload | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra 4-Tier Turbo (ms) | V8 / Kodra | Bun / Kodra |
|---|---:|---:|---:|---:|---:|
| `eval "1+1"` (JS) | 35.39 | 9.90 | **5.03** | **7.04x** | **1.97x** |
| `run small.ts` (Native TS) | 67.78 | 10.03 | **5.44** | **12.46x** | **1.84x** |

## 3. Desktop Real-World & Steady-State (`R1..R6` & `L1..L6`, `12/12` Parity OK)

| Benchmark | Library / Workload | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra 4-Tier Turbo (ms) | V8 / Kodra | Bun / Kodra | Parity |
|---|---|---:|---:|---:|---:|---:|:---:|
| `R1_zod_schema_validation` | `zod@4.6.7` | 9.70 | 10.29 | 24.01 | 0.40x | 0.43x | OK |
| `R2_marked_markdown_render` | `marked@18.4.2` | 17.22 | 23.47 | 40.67 | 0.42x | 0.58x | OK |
| `R3_acorn_js_ast_parse` | `acorn@8.19.2` | 30.41 | 23.78 | 159.48 | 0.19x | 0.15x | OK |
| `R4_superjson_rich_serde` | `superjson@2.2.7` | 10.54 | 10.67 | 31.52 | 0.33x | 0.34x | OK |
| `R5_jose_jwt_webcrypto` | `jose@6.3.1` | 16.66 | 11.90 | **6.56** | **2.54x** | **1.81x** | OK |
| `R6_yaml_config_serde` | `yaml@2.9.1` | 68.21 | 83.72 | 163.67 | 0.42x | 0.51x | OK |
| `L1_json_http_service` | 500k JSON enrich | 5259.74 | 2589.99 | **4178.99** | **1.26x** | 0.62x | OK |
| `L2_relational_join_stream` | 450×60k hash-join | 2898.99 | 5429.42 | **2837.31** | **1.02x** | **1.91x** | OK |
| `L3_compiler_ast_walk` | `acorn` AST + GC | 1880.33 | 1872.51 | **2879.08** | **0.65x** | **0.65x** | OK |
| `L4_markdown_template_render` | `marked` GFM render | 1828.38 | 2941.61 | **5238.43** | **0.35x** | **0.56x** | OK |
| `L5_zod_validation_burst` | 4,800×256 `zod` | 2038.06 | 1611.44 | 10741.13 | 0.19x | 0.15x | OK |
| `L6_crypto_jwt_verify` | 54k `crypto.subtle` | 2096.77 | 1981.28 | **215.44** | **9.73x** | **9.20x** | OK |

> **Desktop Summary (`12/12` OK):** `L1..L6` geomean **`0.90×` V8 (`3/6` wins) / `0.92×` Bun (`2/6` wins)** · Combined **`0.66×` V8 / `0.66×` Bun**.

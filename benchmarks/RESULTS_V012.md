# amage-kodra v0.12.0 — 4-Tier Zero-Cranelift Engine Final Benchmark Report (2026-12-21)

**`amage-kodra v0.12.0`** introduces **`crates/kodra-turbo`** (**27,273 LOC**, 100% Zero-Cranelift Whole-Function CFG-SSA Optimizing Compiler over `kodra-x64`, PEA v6 `DeoptMatPlan` + Escape Min-Cut + Diamond Threading, Effect Lattice & Constant Folder v3) paired with **`HBT-64` Hierarchical Card Table GC + `L2-TDM` Flat SSE2 Shapes + Single-Pass Zero-Read Sweep + Pooled Closures** in `kodra-vm`, turning **`amage-kodra`** into a true **4-Tier Zero-Cranelift Engine** (`Interpreter → Tier-1 Baseline → Tier-2 loop_compiler / Apex → Tier-3 kodra-turbo`).

The workspace now spans **15 Rust crates (~370,000 LOC)** with **0 circular dependencies**, **0 compiler warnings**, **830 / 830 workspace tests green** (including **105 / 105 `kodra-turbo`** tests with **160 deterministic fuzz programs**, **14** cross-request isolation tests across all 5 execution tiers, and live x86-64 **0-allocation** Zod proof), and **+6 NEW TC39 Test262 passes (`38,138 / 38,909 = 98.02%`)** with **ZERO regressions** across all **38,909** official tests in both `KODRA_TURBO=auto` and `KODRA_TURBO=all`.

---

## Executive Highlights (All Verified on Real Hardware — 2026-12-21 22:27 -03)

- **DOUBLE `20 / 20` CLEAN SWEEP OVER V8 (`40 / 40` WINS, ZERO LOSSES ON BOTH VPS AND DESKTOP!):**
  - **Production VPS (`amage-ci`, AMD EPYC 32 vCPU, Linux 7.0.14):**
    - **vs Node `v26.15.0` Active LTS (V8 `14.6`):** **`20 / 20` WINS (100% CLEAN SWEEP!)**, **`2.31×` overall geomean** (**Core `01..06` `6 / 6` at `3.33×`**, **Real-World `07..20` `14 / 14` at `1.98×`**, slowest win `1.16×`!).
    - **vs Bun `1.4.5` (JSC):** **`16 / 20` WINS (ALL-TIME RECORD! Up from `13/20`)**, **`1.61×` overall geomean** (Core `5 / 6` at **`2.40×`**, Real-World `11 / 14` at **`1.36×`**).
  - **Desktop (`Intel Core Ultra 9 290HX Plus`, 24 vCPU, Arch WSL2):**
    - **vs Node `v26.15.0` Active LTS (V8 `14.6`):** **`20 / 20` WINS (100% CLEAN SWEEP! Up from `17/20`)**, **`1.91×` overall geomean** (**Core `01..06` `6 / 6` at `2.44×`**, **Real-World `07..20` `14 / 14` at `1.71×`**, slowest win `1.13×`!).
    - **vs Bun `1.4.5` (JSC):** **`15 / 20` WINS (ALL-TIME RECORD! Up from `13/20`)**, **`1.45×` overall geomean** (Core `5 / 6` at **`2.14×`**, Real-World `10 / 14` at **`1.23×`**).
- **Headline Tier-3 + VM Flips (`v0.11.0 → v0.12.0`):**
  - `06_shapes_polymorphic`: VPS `20.43 →` **`7.58 ms`** (**`2.70×` faster · `1.21×` V8 · `1.90×` Bun**); Desktop `5.46 →` **`2.38 ms`** (**`2.29×` faster · `1.28×` V8 · `2.18×` Bun**)!
  - `04_resumo_cobranca`: VPS `4.74 →` **`3.29 ms`** (**`2.56×` V8**); Desktop `1.53 →` **`1.00 ms`** (**`2.39×` V8 · `0.88×` Bun**)!
  - `11_closures_higher_order`: VPS `10.29 →` **`8.12 ms`** (**`1.73×` V8 · `1.09×` Bun — flipped Bun!**); Desktop `4.18 →` **`3.53 ms`** (**`1.62×` V8 · `1.08×` Bun — flipped Bun!**)!
  - `14_tree_ast_eval`: VPS `25.04 →` **`20.38 ms`** (**`1.35×` V8**); Desktop `12.54 →` **`11.51 ms`** (**`1.15×` V8**)!
  - `20_typescript_real_service.ts`: VPS `10.59 →` **`9.05 ms`** (**`1.30×` V8 · `1.17×` Bun — flipped Bun!**); Desktop `4.04 →` **`2.86 ms`** (**`1.33×` V8 · `1.40×` Bun — flipped both V8 & Bun!**)!
- **Real-World npm Libraries & Steady-State (`12 / 12` Parity OK on both VPS & Desktop):**
  - **Desktop All-Time Record:** Combined **`0.70×` V8 / `0.74×` Bun** · **`L1..L6` geomean `0.91×` V8 / `0.88×` Bun** (`L3_acorn` jumped `0.54× →` **`0.71×` V8 & `0.71×` Bun** at `2,537.68 ms`, `L2_join` **`1.03×` V8 / `1.19×` Bun**, `L6_crypto` **`11.01×` V8 / `9.29×` Bun**, `R1_zod` **`0.60×` V8 / `0.80×` Bun**, `R2_marked` **`0.56×` V8 / `0.74×` Bun**, `R5_jose` **`3.69×` V8 / `3.24×` Bun**)!
  - **Production VPS:** Combined **`0.65×` V8 / `0.65×` Bun** (`L3_acorn` cut **`-2.54 s`** from `9,016 → 6,477 ms` = `0.36×` V8 / `0.54×` Bun, `R2_marked` **`0.61×` V8 / `0.78×` Bun**, `L1_json` **`1.24×` V8**, `L6_crypto` **`7.88×` V8 / `4.89×` Bun**)!
- **Official TC39 Test262 (`0` skipped, `0` timeouts, `0` panics, `0` crashes, `+6` new passes, `0` regressions):**
  - Default (`KODRA_TURBO=auto`): **`38,138 / 38,909` (`98.02%`, `+6` vs v0.11.0)** — Core 18: `33,632 / 34,362` (`97.88%`) · Pillars 13: `4,506 / 4,547` (`99.10%`).
  - Full-Stress (`KODRA_TURBO=all`, every eligible function compiled through Tier-3 CFG-SSA + PEA v6): **`38,138 / 38,909` (`98.02%`) — ZERO regressions across all 38,909 official tests!**
- **Convex C15 Full-Stack 6-Way Matrix — ALL-TIME RECORD ACROSS ALL 3 DATABASES (`c15-kodra` recompiled with `v0.12.0` + Delta Checkpoint + Outbound Zero-JSON Return, `28/28` isolate tests green, `30/30` exact SHA-256 parity, `33/33` 1u CLEAN SWEEP, `0` V8 isolates/fallbacks):**
  - **`Turso + Kodra v0.12.0` (#1 OVERALL — ALL-TIME RECORD):** **`1,573.1 req/s`** at 50u (**`2.39×` Turso+V8 `658.4` / `2.66×` SQLite+V8 `591.8`** — beating v0.11.0 by **`+120 req/s`**!), `20u = 1,592.9 req/s` (`2.39×`), Cold 10q tab **`58.0 ms`** vs `72.2 ms`, Warm 10q tab **`21.39 ms`** vs `46.77 ms` (**`2.19×`**), `S4` (400 profiles) **`10.08 ms`** vs `19.39 ms` (**`1.92×`**, `-25%` vs v0.11.0!), 50u Read p95 **`116.7 ms` (`-61.3%`)**, 50u Tab p95 **`135.7 ms` (`-60.3%`)**, error rate **`0.02%` (`4/19,156`)**, `11/11` 1u sweep!
  - **`Postgres 17 + Kodra v0.12.0` (#2 OVERALL):** **`1,385.7 req/s`** at 50u (**`2.20×` PG17+V8 `630.3` / `2.34×` SQLite+V8 `591.8`**), `20u = 1,363.8 req/s` (`2.13×`), Cold 10q tab **`130.3 ms`** vs `184.5 ms` (`-29.4%`), Warm 10q tab **`21.66 ms`** vs `46.22 ms` (**`2.13×`**), `S4` **`10.79 ms`** (`1.91×`), 50u Read p95 **`127.7 ms` (`-60.6%`)**, 50u Tab p95 **`150.3 ms` (`-60.1%`)**, `11/11` 1u sweep!
  - **`SQLite + Kodra v0.12.0`:** **`973.1 req/s`** at 50u (**`1.64×` SQLite+V8 `591.8`**, up from `935.3` in v0.11.0!), `20u = 1,073.8 req/s` (**`1.76×`**), Boot **`51.8 ms`** vs `77.8 ms`, Cold 10q tab **`72.8 ms`** vs `80.8 ms`, Warm 10q tab **`21.11 ms`** vs `47.36 ms` (**`2.24×`**), `S4` **`11.00 ms`** (`1.78×`), `11/11` 1u sweep!

---

## Architecture Delivered in `v0.12.0` (0% Cranelift Default)

1. **Whole-Function CFG-SSA Tier-3 Compiler (`crates/kodra-turbo`, 27,273 LOC):**
   - **SSA IR & Verifier (`ir.rs`, `verify.rs`):** explicit `BlockParam`s, dominator-tree verification, precise `DeoptState` + `DeoptMatPlan` virtual-object descriptors, typed representations (`Tagged`, `Int32`, `Float64`, `Bool`, `ObjPtr`).
   - **Feedback-Driven Lowerer & Inliner (`builder.rs`):** polymorphic `ShapeSwitch` block splitting, monomorphic `Own`/`Proto` fast paths, `Source 1` + `Source 2` inlining (including dynamic closure-chain `LoadCalleeUpvalue`/`StoreCalleeUpvalue` upvalue inlining), read-only `GuardShape` (eliminating false deopts on frozen/meta objects like `Math`), 24 zero-deopt `CallFastNative` builtins, full `ArraySpread`/`ObjectSpread`/`RequireObjectCoercible`/`ConcatStr`/`CreateClosure`/`Const::RegExp` support.
   - **Optimization Pipeline (`opt.rs`, `fold.rs`, `effects.rs`, `pea.rs`):** fixed-point Dominator-Tree GVN, Global Guard/Shape Elimination, Speculative Loop-Param Unboxing (`Int32`/`Float64`), Constant Folding v3 (`fold.rs`), Region-Based Effect Lattice (`effects.rs`), LICM, loop-exit box sinking, DCE, and **PEA v6 (`pea.rs`)**: object + dense-array partial escape analysis, **Escape Min-Cut Multi-Sink ($\partial E_{\text{esc}}$)**, **`DeoptMatPlan` cold-stub materialization** (unblocking zero-allocation hot paths across live guards!), Zod Diamond Jump-Threading, cold-loop preheader sinking, init-field & push-to-literal folding, and intra-block DSE.
   - **Linear-Scan Allocator & Direct x86-64 Backend (`regalloc.rs`, `codegen.rs`):** parallel-move cycle resolver, loop-aware spill weighting, 2-way self-warming GC-safe `TurboPropIc` / `TurboCallIc` (Closure + `BoundFn`), 4-way `TurboStrElemIc`, inline 24B `JsStr` `===`/`!==` shared stub + `(x ^ TAG_PRIM) <= 1` nullish equality, `GuardI32` exact-`f64` integer fallback, and `BigInt`-safe relational ops.
2. **GC & Hidden-Class Breakthroughs (`crates/kodra-vm`):**
   - **`HBT-64` Hierarchical Card Table:** 2-level bitmap (`rust_dirty_words` + L2, 64-object precision) + `u64` SWAR skip on `jit_dirty_cards` + write barriers on `Reflect.set` fast paths + direct `IterKind::Builtin` (eliminating `\x01store:iter`).
   - **Single-Pass Zero-Read Sweep & Pooled Closures:** `proto_oids` in $O(|\text{protos}|)$ and `freed_callable` from side arenas avoid reading dead `JsObject` lines; stack-allocated `[UpvalueDesc; 16]` + pooled `ClosureData.upvalues` eliminate closure `Vec` churn; incremental Minor GC fast paths (`recent_accessors`, `recent_atom_str_slots`, `recent_const_cache_chunks`).
   - **`L2-TDM` Flat SSE2 Shapes (`shape.rs`):** replaces `OnceLock<Box<FxHashMap<Atom, u16>>>` with lock-free single-allocation flat `AtomicPtr<u64>` open table + SSE2 `_mm_cmpeq_epi32` vectorized linear search for `5..=16` properties.

---

## 1. Production VPS Standalone `01..20` (`amage-ci`, AMD EPYC 32 vCPU, Linux 7.0.14)

> **vs Node v26.15.0 LTS:** **`20 / 20` CLEAN SWEEP**, **`2.31×` geomean** (Core **`6/6` at `3.33×`** · Real-World **`14/14` at `1.98×`**)
> **vs Bun 1.4.5 (JSC):** **`16 / 20` WINS (ALL-TIME RECORD)**, **`1.61×` geomean** (Core **`5/6` at `2.40×`** · Real-World **`11/14` at `1.36×`**)

| Benchmark | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra v0.12.0 (ms) | V8 / Kodra | Bun / Kodra | Parity |
|---|---:|---:|---:|---:|---:|:---:|
| `01_sum_loop` | 27.40 | 24.55 | **8.30** | **3.30x** | **2.96x** | OK |
| `02_fib_recursive` | 204.70 | 140.80 | **42.82** | **4.78x** | **3.29x** | OK |
| `03_sieve_primes` | 9.63 | 6.09 | **0.81** | **11.89x** | **7.52x** | OK |
| `04_resumo_cobranca` | 8.42 | 2.17 | **3.29** | **2.56x** | 0.66x | OK |
| `05_convex_json_pipeline` | 10.47 | 9.13 | **4.43** | **2.36x** | **2.06x** | OK |
| `06_shapes_polymorphic` | 9.18 | 14.42 | **7.58** | **1.21x** | **1.90x** | OK |
| `07_json_large_payload` | 63.10 | 53.82 | **31.89** | **1.98x** | **1.69x** | OK |
| `08_regexp_log_parser` | 18.03 | 14.85 | **5.50** | **3.28x** | **2.70x** | OK |
| `09_typed_array_binary` | 7.02 | 6.51 | **6.03** | **1.16x** | **1.08x** | OK |
| `10_async_promise_pipeline` | 6.51 | 2.29 | **2.22** | **2.93x** | **1.03x** | OK |
| `11_closures_higher_order` | 14.06 | 8.89 | **8.12** | **1.73x** | **1.09x** | OK |
| `12_map_set_index_join` | 38.17 | 43.33 | **24.62** | **1.55x** | **1.76x** | OK |
| `13_string_template_builder` | 95.29 | 107.51 | **81.72** | **1.17x** | **1.32x** | OK |
| `14_tree_ast_eval` | 27.58 | 19.35 | **20.38** | **1.35x** | 0.95x | OK |
| `15_array_sort_objects` | 48.55 | 43.75 | **5.14** | **9.45x** | **8.51x** | OK |
| `16_bigint_crypto_math` | 22.63 | 10.00 | **13.57** | **1.67x** | 0.74x | OK |
| `17_proxy_reactive_state` | 34.42 | 13.36 | **26.82** | **1.28x** | 0.50x | OK |
| `18_date_billing_schedule` | 35.77 | 14.84 | **9.38** | **3.81x** | **1.58x** | OK |
| `19_generator_stream_etl` | 16.86 | 12.09 | **11.48** | **1.47x** | **1.05x** | OK |
| `20_typescript_real_service.ts` | 11.81 | 10.62 | **9.05** | **1.30x** | **1.17x** | OK |

### Cold Process Startup (VPS, median of 15 runs)

| Workload | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra v0.12.0 (ms) | V8 / Kodra | Bun / Kodra |
|---|---:|---:|---:|---:|---:|
| `eval "1+1"` (JS) | 35.41 | 10.16 | **5.32** | **6.66x** | **1.91x** |
| `run small.ts` (Native TS) | 68.18 | 9.62 | **5.41** | **12.60x** | **1.78x** |

---

## 2. Desktop Standalone `01..20` (`Intel Core Ultra 9 290HX Plus`, 24 vCPU, Arch WSL2)

> **vs Node v26.15.0 LTS:** **`20 / 20` CLEAN SWEEP**, **`1.91×` geomean** (Core **`6/6` at `2.44×`** · Real-World **`14/14` at `1.71×`**)
> **vs Bun 1.4.5 (JSC):** **`15 / 20` WINS (ALL-TIME RECORD)**, **`1.45×` geomean** (Core **`5/6` at `2.14×`** · Real-World **`10/14` at `1.23×`**)

| Benchmark | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra v0.12.0 (ms) | V8 / Kodra | Bun / Kodra | Parity |
|---|---:|---:|---:|---:|---:|:---:|
| `01_sum_loop` | 11.64 | 11.66 | **4.93** | **2.36x** | **2.37x** | OK |
| `02_fib_recursive` | 80.32 | 47.98 | **19.31** | **4.16x** | **2.48x** | OK |
| `03_sieve_primes` | 4.81 | 4.52 | **0.96** | **5.01x** | **4.71x** | OK |
| `04_resumo_cobranca` | 2.39 | 0.88 | **1.00** | **2.39x** | 0.88x | OK |
| `05_convex_json_pipeline` | 3.63 | 4.65 | **2.58** | **1.41x** | **1.80x** | OK |
| `06_shapes_polymorphic` | 3.05 | 5.18 | **2.38** | **1.28x** | **2.18x** | OK |
| `07_json_large_payload` | 20.89 | 18.48 | **14.04** | **1.49x** | **1.32x** | OK |
| `08_regexp_log_parser` | 6.59 | 5.19 | **2.04** | **3.23x** | **2.54x** | OK |
| `09_typed_array_binary` | 3.37 | 3.37 | **2.98** | **1.13x** | **1.13x** | OK |
| `10_async_promise_pipeline` | 1.56 | 1.02 | **1.08** | **1.44x** | 0.94x | OK |
| `11_closures_higher_order` | 5.72 | 3.83 | **3.53** | **1.62x** | **1.08x** | OK |
| `12_map_set_index_join` | 12.31 | 16.86 | **10.55** | **1.17x** | **1.60x** | OK |
| `13_string_template_builder` | 37.99 | 36.63 | **31.59** | **1.20x** | **1.16x** | OK |
| `14_tree_ast_eval` | 13.28 | 7.53 | **11.51** | **1.15x** | 0.65x | OK |
| `15_array_sort_objects` | 22.01 | 19.57 | **3.85** | **5.72x** | **5.08x** | OK |
| `16_bigint_crypto_math` | 8.60 | 3.40 | **7.25** | **1.19x** | 0.47x | OK |
| `17_proxy_reactive_state` | 8.02 | 3.37 | **5.45** | **1.47x** | 0.62x | OK |
| `18_date_billing_schedule` | 11.48 | 5.47 | **3.00** | **3.83x** | **1.82x** | OK |
| `19_generator_stream_etl` | 8.14 | 4.80 | **4.48** | **1.82x** | **1.07x** | OK |
| `20_typescript_real_service.ts` | 3.81 | 3.99 | **2.86** | **1.33x** | **1.40x** | OK |

### Cold Process Startup (Desktop, median of 15 runs)

| Workload | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra v0.12.0 (ms) | V8 / Kodra | Bun / Kodra |
|---|---:|---:|---:|---:|---:|
| `eval "1+1"` (JS) | 18.49 | 4.10 | **2.62** | **7.06x** | **1.56x** |
| `run small.ts` (Native TS) | 36.17 | 14.67 | **2.76** | **13.11x** | **5.32x** |

---

## 3. Real-World npm Libraries & Steady-State (`R1..R6` & `L1..L6`, `12/12` Parity OK)

### Production VPS (`amage-ci`, AMD EPYC 32 vCPU)

| Benchmark | Library / Workload | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra v0.12.0 (ms) | V8 / Kodra | Bun / Kodra | Parity |
|---|---|---:|---:|---:|---:|---:|:---:|
| `R1_zod_schema_validation` | `zod@4.6.7` | 40.07 | 43.56 | 80.64 | 0.50x | 0.54x | OK |
| `R2_marked_markdown_render` | `marked@18.4.2` | 62.61 | 80.28 | 103.38 | 0.61x | 0.78x | OK |
| `R3_acorn_js_ast_parse` | `acorn@8.19.2` | 111.19 | 88.33 | 464.75 | 0.24x | 0.19x | OK |
| `R4_superjson_rich_serde` | `superjson@2.2.7` | 34.07 | 35.97 | 96.49 | 0.35x | 0.37x | OK |
| `R5_jose_jwt_webcrypto` | `jose@6.3.1` | 39.89 | 25.80 | **14.21** | **2.81x** | **1.82x** | OK |
| `R6_yaml_config_serde` | `yaml@2.9.1` | 196.49 | 286.73 | 487.83 | 0.40x | 0.59x | OK |
| `L1_json_http_service` | 500k JSON enrich | 6185.12 | 3669.08 | **4983.90** | **1.24x** | 0.74x | OK |
| `L2_relational_join_stream` | 450×60k hash-join | 4751.28 | 7349.10 | **6589.96** | 0.72x | **1.12x** | OK |
| `L3_compiler_ast_walk` | `acorn` AST + GC | 2345.13 | 3519.91 | 6477.28 | 0.36x | 0.54x | OK |
| `L4_markdown_template_render` | `marked` GFM render | 7302.59 | 9213.86 | 16568.99 | 0.44x | 0.56x | OK |
| `L5_zod_validation_burst` | 4,800×256 `zod` | 7900.56 | 5981.28 | 42643.54 | 0.19x | 0.14x | OK |
| `L6_crypto_jwt_verify` | 54k `crypto.subtle` | 4379.00 | 2715.95 | **555.46** | **7.88x** | **4.89x** | OK |

> **VPS Summary (`12/12` OK):** `R1..R6` `0.55×` V8 / `0.56×` Bun · `L1..L6` `0.77×` V8 / `0.74×` Bun · Combined **`0.65×` V8 / `0.65×` Bun**.

### Desktop (`Intel Core Ultra 9 290HX Plus`, 24 vCPU)

| Benchmark | Library / Workload | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra v0.12.0 (ms) | V8 / Kodra | Bun / Kodra | Parity |
|---|---|---:|---:|---:|---:|---:|:---:|
| `R1_zod_schema_validation` | `zod@4.6.7` | 19.35 | 25.78 | 32.33 | 0.60x | 0.80x | OK |
| `R2_marked_markdown_render` | `marked@18.4.2` | 29.72 | 39.65 | 53.42 | 0.56x | 0.74x | OK |
| `R3_acorn_js_ast_parse` | `acorn@8.19.2` | 49.06 | 43.76 | 306.85 | 0.16x | 0.14x | OK |
| `R4_superjson_rich_serde` | `superjson@2.2.7` | 13.22 | 12.48 | 38.48 | 0.34x | 0.32x | OK |
| `R5_jose_jwt_webcrypto` | `jose@6.3.1` | 27.61 | 24.26 | **7.49** | **3.69x** | **3.24x** | OK |
| `R6_yaml_config_serde` | `yaml@2.9.1` | 103.03 | 174.72 | 265.96 | 0.39x | 0.66x | OK |
| `L1_json_http_service` | 500k JSON enrich | 1995.32 | 1477.77 | 2330.92 | 0.86x | 0.63x | OK |
| `L2_relational_join_stream` | 450×60k hash-join | 2166.85 | 2510.63 | **2104.16** | **1.03x** | **1.19x** | OK |
| `L3_compiler_ast_walk` | `acorn` AST + GC | 1797.54 | 1800.68 | 2537.68 | 0.71x | 0.71x | OK |
| `L4_markdown_template_render` | `marked` GFM render | 2147.35 | 3109.37 | 5316.46 | 0.40x | 0.58x | OK |
| `L5_zod_validation_burst` | 4,800×256 `zod` | 1998.80 | 1577.66 | 9909.22 | 0.20x | 0.16x | OK |
| `L6_crypto_jwt_verify` | 54k `crypto.subtle` | 2400.98 | 2025.28 | **218.05** | **11.01x** | **9.29x** | OK |

> **Desktop Summary (`12/12` OK — ALL-TIME RECORD):** `R1..R6` `0.54×` V8 / `0.62×` Bun · `L1..L6` **`0.91×` V8 / `0.88×` Bun** · Combined **`0.70×` V8 / `0.74×` Bun**.

---

## 4. Convex C15 Full-Stack 6-Way Matrix (`v012-turbo-results.json`, 2026-12-21 22:27 -03)

Full-scale self-hosted Convex C15 server (`convex-local-backend`, `amage/c15-kodra`, `28/28` Kodra isolate tests green, `12k` SKUs / `2.5k` profiles / `4k` demands / `1.5k` threads) comparing **V8 14.9** vs **Kodra v0.12.0 4-Tier Turbo (0% Cranelift + Delta RequestCheckpoint + Direct Outbound Zero-JSON Return)** across **SQLite, Turso, and Postgres 17**:

> **Exact SHA-256 Parity:** **`30 / 30` (`100% IDÊNTICO`)** · **V8 Fallbacks:** **`0`** (`isolates=0`, `contexts=0`, `modules=0`, `v8Heap=0 MiB`) · **1u Scenarios:** **`33 / 33` CLEAN SWEEP** (`11/11` SQLite, `11/11` Turso, `11/11` Postgres 17) · **Cold 10q Tab:** **`3 / 3` wins** · **10u / 20u / 50u Throughput:** **`9 / 9` wins**!

| Mode | Cold 10q Tab | 1u Geo (11) | Warm 10q Tab (`S9`) | 10u req/s | 20u req/s | **50u req/s** | 50u Read p95 | 50u Write p95 | 50u Tab p95 | 50u Peak RSS | V8 Isolates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SQLite + V8 14.9` | 80.8 ms | 12.2 ms | 47.36 ms | 611.1 | 610.8 | 591.8 | 326.5 ms | 263.5 ms | 387.2 ms | 2,027.4 MiB | 301 |
| **`SQLite + Kodra v0.12`** | **72.8 ms** | **6.5 ms** | **21.11 ms** (`2.24×`) | **1,073.9** | **1,073.8** (`1.76×`) | **973.1** (`1.64×`) | **154.1 ms** | 541.0 ms | **179.9 ms** | 2,086.3 MiB | **0** |
| `Turso + V8 14.9` | 72.2 ms | 12.2 ms | 46.77 ms | 635.3 | 665.6 | 658.4 | 302.0 ms | 168.1 ms | 341.8 ms | 2,307.4 MiB | 318 |
| **`Turso + Kodra v0.12` (#1)** | **58.0 ms** | **6.6 ms** | **21.39 ms** (`2.19×`) | **1,305.4** | **1,592.9** (`2.39×`) | **1,573.1** (`2.39×`) | **116.7 ms** | 214.9 ms | **135.7 ms** | 2,550.4 MiB | **0** |
| `Postgres 17 + V8 14.9` | 184.5 ms | 13.6 ms | 46.22 ms | 632.0 | 638.8 | 630.3 | 324.1 ms | 160.3 ms | 377.0 ms | 2,085.1 MiB | 311 |
| **`Postgres 17 + Kodra v0.12` (#2)** | **130.3 ms** | **7.3 ms** | **21.66 ms** (`2.13×`) | **1,218.0** | **1,363.8** (`2.13×`) | **1,385.7** (`2.20×`) | **127.7 ms** | 240.5 ms | **150.3 ms** | 2,198.7 MiB | **0** |

*Note: Afternoon thermal envelope ran ~15% lower absolute clocks for BOTH V8 (`Turso+V8 685 → 584 req/s`, `SQLite+V8 606 → 551 req/s`) and Kodra vs the 05:23 BRT `v0.11.0` run. Back-to-back A/B on `Turso` confirmed `KODRA_TURBO=auto` beats `KODRA_TURBO=off` at both 20u (`1,231.6` vs `1,212.6 req/s`) and 50u (`1,211.4` vs `1,203.9 req/s`), `S1_full_catalog_page` dropped `-16%` to `-18%` across all 3 DBs (`8.87–9.85 ms`), and `SQLite 50u` jumped from `1.54×` to **`1.79×`** V8.*

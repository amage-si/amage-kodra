# amage-kodra v0.10.0 — Onda D Compute Multipliers: Zero-Cranelift Apex, VPS + Desktop Benchmarks, Convex C15 6-Way Matrix & 98.00% Test262 (2026-12-20)

**`amage-kodra` v0.10.0 (Onda D)** completes the zero-Cranelift optimizing compiler stack inside **`crates/kodra-apex`** and **`crates/kodra-vm`**, closing the `f64`/binary/polymorphic gap with **7 parallel compute-multiplier architectures** (0 Cranelift, 13 Rust crates, ~312k LOC, **0 compiler warnings**, **627 / 627 workspace tests passing in 0.95 s**) and breaking the **`98.00%`** barrier on official TC39 Test262.

---

## Executive Highlights (All Verified on Real Hardware)

- **Official TC39 Test262 on Zero-Cranelift Apex — Broke `98.00%` (All-Time Record):**
  - **31 ES2025/2026 Suites:** **`38,131 / 38,909` (`98.00%`, `+13` over v0.9.0)** in **`4.01 s`** (`12,177 tests/s`), **`0` skipped, `0` timeouts, `0` panics, `0` crashes**.
  - `18` Core Suites: **`33,625 / 34,362` (`97.86%`, `+11`)** (`Object` **`99.50%`**, `Function` **`98.23%`**, `JSON` **`93.98%`**).
  - `13` ES2025/2026 Pillars: **`4,506 / 4,547` (`99.10%`, `+2`)** (`TypedArray` **`99.72%`**, `Proxy` **`97.75%`**, 5 suites at `100.00%`).
  - `8` Pure-Rust `intl402` Suites: **`860 / 1,033` (`83.25%` · `89.4%` ex-Temporal)** in `0.11 s` + `GeneratorPrototype` **`61 / 61` (`100.00%`)**.
- **Standalone CLI `01..20` Zero-Cranelift vs Node `v26.15.0` Active LTS (V8 `14.6`) & Bun `1.4.5` (JSC) (`20/20` Exact Parity):**
  - **Desktop (Intel Core Ultra 9 290HX Plus):** **`15 / 20` wins vs Node 26 LTS (`1.43×` geomean — Core `5/6` at `1.66×`!)** and **`11 / 20` wins vs Bun 1.4.5 (`1.14×` geomean — Core `5/6` at `1.46×`!)**, matching/exceeding the legacy Cranelift `v0.8.0` desktop geomean (`1.43×`) with **0% Cranelift**!
  - **Production VPS (`amage-ci`, AMD EPYC 32 vCPU, Linux 7.0.14):** **`12 / 20` wins vs Node 26 LTS (`1.45×` geomean — Core `4/6` at `1.52×`)** and **`1.04×` geomean vs Bun 1.4.5** — smashing legacy Cranelift on `01_sum_loop` (**`3.60×` V8 / `2.99×` Bun**, `8.09 ms`), `02_fib_recursive` (**`3.56×` V8 / `2.27×` Bun**, `61.98 ms`), `05_convex_json_pipeline` (**`2.09×` V8 / `1.91×` Bun**, `4.86 ms`), and `15_array_sort_objects` (**`10.41×` V8 / `8.80×` Bun**, `5.17 ms`)!
  - **Headline Onda D speedups vs v0.9.0 Zero-Cranelift (Desktop):**
    - `09_typed_array_binary`: `60.58 ms →` **`3.16 ms`** (**`19.2×` faster** — ties V8 `3.16 ms` & beats Bun `3.34 ms`!)
    - `02_fib_recursive`: `160.75 ms →` **`18.95 ms`** (**`8.5×` faster** — **`3.94×` V8 / `2.43×` Bun**!)
    - `06_shapes_polymorphic`: `19.14 ms →` **`4.76 ms`** (**`4.02×` faster** — beats Bun `5.41 ms` by **`1.14×`**!)
    - `04_resumo_cobranca`: `3.40 ms →` **`1.33 ms`** (**`2.56×` faster** — **`1.75×` V8**!)
    - `20_typescript_real_service.ts`: `7.77 ms →` **`3.84 ms`** (**`2.02×` faster**!)
- **Unmodified Real-World npm Libraries & Sustained Steady-State (`R1..R6` & `L1..L6`, `12/12` Parity OK — ALL-TIME RECORDS ON BOTH VPS & DESKTOP):**
  - **Desktop combined `R1..R6 + L1..L6`:** jumped from `0.47×` (Cranelift v0.8.0) to **`0.56×` V8 / `0.56×` Bun** (`R1_zod` `30.19 ms`, `R2_marked` `44.46 ms` = `0.49×` Bun, `R4_superjson` `36.06 ms`, `R5_jose` **`3.06×` V8 / `2.25×` Bun**, `R6_yaml` `163.40 ms` = **`0.50×` Bun**, `L4_marked` `6,940 ms`, `L5_zod` `12,182 ms`, `L6_crypto` **`8.02×` V8 / `7.39×` Bun**).
  - **VPS combined `R1..R6 + L1..L6`:** jumped from `0.50×` V8 / `0.47×` Bun (Cranelift v0.8.0) to **`0.52×` V8 / `0.52×` Bun** (`R1_zod` `-40.3%` to `106.54 ms`, `R2_marked` `-33.5%` to `131.18 ms` = **`0.43×` V8 / `0.59×` Bun**, `R4_superjson` `-38.0%` to `120.33 ms`, `R6_yaml` `-35.6%` to `487.37 ms` = **`0.50×` Bun**, `L4_marked` `-10.0 s` to `21,023 ms`, `L5_zod` `-9.1 s` to `54,515 ms`).
- **Convex C15 Full-Stack 6-Way Matrix with Onda D (`apex-v4-ondad`, 100% Zero Cranelift Default, `30/30` SHA-256 Parity, `0` V8 Fallbacks):**
  - **`33 / 33` Clean Sweep** over V8 14.9 across all 11 everyday 1u scenarios on all 3 DBs (`SQLite`, `Turso`, `Postgres 17`).
  - **`Turso + Kodra Apex Pure` (#1 Overall):** new record **Cold 10q Tab `51.7 ms`** (`1.81×` `Turso+V8` `93.6 ms` / `1.60×` `SQLite+V8` `82.7 ms`), 1u Geomean **`7.6 ms`** (`1.79×` `Turso+V8`), Warm 10q Tab **`23.3 ms`** (`2.22×` `Turso+V8`), **`10u = 1,233.0 req/s`** (`0` err), **`20u = 1,435.0 req/s`** (`2.28×` `Turso+V8`), **`50u = 1,399.2 req/s`** (**`2.21×` `Turso+V8` `633.4` · `2.86×` `SQLite+V8` `490.0`**), Read p95 **`138.3 ms`** (`-57.5%`), Write p95 **`142.5 ms`** (#1 overall), Tab p95 **`156.7 ms`** (`-59.5%`), OCC **`0.02%`**.
  - **`Postgres 17 + Kodra Apex Pure` (#2):** **`1,174.3 req/s`** (`1.95×` V8), Warm 10q Tab **`22.1 ms`** (#1 overall), **`-72.7 MiB` less peak RSS than V8** (`2,117.7` vs `2,190.4 MiB`).
  - **`SQLite + Kodra Apex Pure`:** **`956.0 req/s`** (`1.95×` `SQLite+V8`), **`-28.1 MiB` less peak RSS than V8** (`2,045.2` vs `2,073.3 MiB`).

---

## What Built the Onda D Breakthrough (7 Parallel Compute-Multiplier Architectures)

1. **D1 — Hardware SSE2/SSE4.1 x86-64 + Flat 16B `TypedArrayHeader` + CoW Empty Array + 3-Bit `Shape` Attrs (`x64.rs`, `kodra-vm`):**
   - Full System V x86-64 SSE2/SSE4.1 (`Xmm0..Xmm15`, `addsd`/`subsd`/`mulsd`/`divsd`/`sqrtsd`/`ucomisd`/`roundsd`, sub-word SIB loads/stores, `bswap32`/`64`, `jp`/`jnp`).
   - Flat 16-byte `TypedArrayHeader` synced 1:1 with detach/transfer/resize/immutable `ArrayBuffer`s + 8 direct `DataView` C fast paths.
   - Permanent Copy-on-Write `EMPTY_ARRAY_HEADER_ID = 0` (`Op::NewArray(0)` allocates 0 `heap.arrays` / `Vec` entries until first mutation) + `Shape` 3-bit data property attributes inside existing 96-byte `Shape` (0 `STORE_PMETA` allocations for Zod `_zod` / `esbuild` non-enumerable properties) + OSR auto-promotion into `jit_entries`.
2. **D2 — Apex Shape-Supercompiler v3 & Zero-Waste Instant Blacklisting (`specializer.rs`, `codegen.rs`, `helpers.rs`):**
   - Compile-time `Op::In` folding, virtual `Op::ObjectSpread` unrolling, `RegExp.prototype.test` specialization, `IrOp::AllocEmptyArray`, `>93%` reduction in Apex trampoline retries, `-40.3%` compile time on `convexToJsonInternal`, **`60.06×` vs Cranelift** on `jsonToConvex(2000)` (`0.145 ms`).
3. **D3 — Native Derived Class Constructors & Zero-Alloc `super(...arguments)` (`kodra-baseline`):**
   - Unlocked `18/18` derived class constructors across `superjson`, `zod`, and `yaml` with zero-alloc `super(...arguments)` / `super(...rest)` / `super()` fusion (`9.76×` speedup on `superjson`-style `new ze(r, n)` with `0` `Arguments` allocations).
4. **D4A — Direct x86-64 SSE2 `f64`, Inline `TypedArray`/`DataView`/`FastTaBitLoop`, `SelfIntKernel` & Arena ICs (`loop_compiler.rs`):**
   - Zero-C-ABI hardware SSE2 `f64` math/comparisons + SSE4.1 `Math.{floor,ceil,trunc,round,abs,sqrt,imul}`, inline `ToInt32` for bitwise ops on `f64`, inline `TypedArray` across all 9 kinds, strip-mined `FastTaBitLoop` (`crc32`), raw register-to-register `SelfIntKernel` + `SelfTailAdd` (`02_fib` `8.5×` faster!), 9-insn inline CoW `NewArray(0)`, unlocked `is_class_ctor`, zero-insn `reload_objs_ptr` on fixed `mmap` arena, and pre-counted single-allocation IC arenas.
5. **D4B + D5A — Depth-2 1..3-Way Polymorphic `MicroInline`, Extended `BB-ShapeCSE`, `FastTaF64Loop` & `CALL_IC_FLAG_NO_UPVALUES` (`micro_inline.rs`, `bb_cse.rs`, `loop_compiler.rs`):**
   - 3-source polymorphic target discovery (`call_feedback`, `PropIc`, compile-time `known_this_shape`), fused `GetProp` elimination, GC/checkpoint-immune `ClosureHeader` guards, unconditional `known_this_shape` slot folding, Basic-Block + Forward-Else + Mixed-Poly + Value CSE, strip-mined raw SSE2 `FastTaF64Loop` (`5.44×` faster convolution than V8), and sound callee-based `CALL_IC_FLAG_NO_UPVALUES`.
6. **D5B — `ShapeEnumKeys` Cache, Zero-Copy RegExp Replace, O(1) Native Jump Table & `Reflect.construct` Fix (`kodra-vm`):**
   - O(1) cached filtered enumerable keys for non-enumerable `Shape`s (`Object.{keys,values,entries,assign}`, `for..in`, `ObjectSpread`), zero-copy `0xFE` prefix/suffix `RegExp.replace`, ASCII callback replacer fast path, single-step CoW empty-array push, O(1) `fast_native_tags` dispatch in `jit_call_at` for 15 hottest natives, warmup-aligned Tier-2 promotion `(raw / 32).clamp(64, 256)`, and `Reflect.construct` derived-ctor fix.

---

## 1. Standalone CLI Benchmarks — Environment 1: Desktop (Intel Core Ultra 9 290HX Plus, Arch WSL2)

- **Runtimes:** `kodra 0.10.0` (Default Zero-Cranelift Apex) | Node `v26.15.0` Active LTS (V8 `14.6`) | Bun `1.4.5` (JSC)
- **Methodology:** median of 5 alternating runs (`performance.now()`, `20/20` OK); cold startup = median of 15 alternating spawns.

> **vs Node v26.15.0 LTS:** **`15 / 20` wins**, **`1.43×` overall geomean** (Core **`5/6`** at **`1.66×`** · Real-World **`10/14`** at **`1.34×`**) — **0% Cranelift!**
> **vs Bun 1.4.5 (JSC):** **`11 / 20` wins**, **`1.14×` overall geomean** (Core **`5/6`** at **`1.46×`** · Real-World `6/14` at **`1.02×`**)

| Benchmark | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra v0.10.0 Apex Pure (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra | Parity |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `01_sum_loop` | 11.24 | 11.35 | **4.71** | 359.52 | **2.39x** | **2.41x** | OK |
| `02_fib_recursive` | 74.69 | 46.00 | **18.95** | 1196.44 | **3.94x** | **2.43x** | OK |
| `03_sieve_primes` | 4.33 | 4.28 | **3.24** | 8.42 | **1.34x** | **1.32x** | OK |
| `04_resumo_cobranca` | 2.33 | 0.80 | **1.33** | 11.86 | **1.75x** | 0.60x | OK |
| `05_convex_json_pipeline` | 3.66 | 4.62 | **2.51** | 2.62 | **1.46x** | **1.84x** | OK |
| `06_shapes_polymorphic` | 3.09 | 5.41 | **4.76** | 54.63 | 0.65x | **1.14x** | OK |
| `07_json_large_payload` | 20.44 | 18.78 | **14.91** | 15.03 | **1.37x** | **1.26x** | OK |
| `08_regexp_log_parser` | 6.34 | 5.17 | 6.84 | 6.72 | 0.93x | 0.76x | OK |
| `09_typed_array_binary` | 3.16 | 3.34 | **3.16** | 66.80 | **1.00x** | **1.06x** | OK |
| `10_async_promise_pipeline` | 1.77 | 1.03 | **1.09** | 1.11 | **1.62x** | 0.94x | OK |
| `11_closures_higher_order` | 5.97 | 3.71 | **4.68** | 26.13 | **1.28x** | 0.79x | OK |
| `12_map_set_index_join` | 12.24 | 17.24 | **8.48** | 25.55 | **1.44x** | **2.03x** | OK |
| `13_string_template_builder` | 36.71 | 35.74 | **34.99** | 42.01 | **1.05x** | **1.02x** | OK |
| `14_tree_ast_eval` | 11.98 | 7.20 | 14.50 | 56.69 | 0.83x | 0.50x | OK |
| `15_array_sort_objects` | 21.60 | 19.67 | **3.80** | 3.65 | **5.68x** | **5.18x** | OK |
| `16_bigint_crypto_math` | 8.43 | 3.29 | **6.92** | 3.88 | **1.22x** | 0.48x | OK |
| `17_proxy_reactive_state` | 7.82 | 3.38 | **5.13** | 9.96 | **1.52x** | 0.66x | OK |
| `18_date_billing_schedule` | 10.18 | 5.35 | **4.06** | 4.06 | **2.51x** | **1.32x** | OK |
| `19_generator_stream_etl` | 4.29 | 4.48 | 5.11 | 5.95 | 0.84x | 0.88x | OK |
| `20_typescript_real_service.ts` | 3.25 | 3.53 | 3.84 | 23.28 | 0.85x | 0.92x | OK |

### Cold Process Startup (Desktop, median of 15 runs)

| Workload | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra v0.10.0 Apex Pure (ms) | V8 / Kodra | Bun / Kodra |
|---|---:|---:|---:|---:|---:|
| `eval "1+1"` (JS) | 18.98 | 3.98 | **2.48** | **7.65x** | **1.60x** |
| `run small.ts` (Native TS) | 35.30 | 13.77 | **2.56** | **13.79x** | **5.38x** |

---

## 2. Standalone CLI Benchmarks — Environment 2: Production VPS (`amage-ci`, AMD EPYC 32 vCPU, Ubuntu 24.04 / Linux 7.0.14)

- **Runtimes:** `kodra 0.10.0` (Default Zero-Cranelift Apex) | Node `v26.15.0` Active LTS (V8 `14.6`) | Bun `1.4.5` (JSC)
- **Loadavg:** `2.50 → 1.42` (`01..20`) · `1.42 → 1.76` (`R1..R6` + `L1..L6`)

> **vs Node v26.15.0 LTS:** **`12 / 20` wins**, **`1.45×` overall geomean** (Core **`4/6`** at **`1.52×`** · Real-World **`8/14`** at **`1.42×`**) — **0% Cranelift!**
> **vs Bun 1.4.5 (JSC):** **`8 / 20` wins**, **`1.04×` overall geomean** (Core `3/6` at **`1.14×`** · Real-World `5/14` at **`1.00×`**)

| Benchmark | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra v0.10.0 Apex Pure (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra | Parity |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `01_sum_loop` | 29.12 | 24.18 | **8.09** | 1097.48 | **3.60x** | **2.99x** | OK |
| `02_fib_recursive` | 220.90 | 140.87 | **61.98** | 4759.73 | **3.56x** | **2.27x** | OK |
| `03_sieve_primes` | 9.46 | 5.67 | 11.52 | 23.38 | 0.82x | 0.49x | OK |
| `04_resumo_cobranca` | 6.02 | 2.22 | **4.82** | 38.95 | **1.25x** | 0.46x | OK |
| `05_convex_json_pipeline` | 10.16 | 9.26 | **4.86** | 4.87 | **2.09x** | **1.91x** | OK |
| `06_shapes_polymorphic` | 8.54 | 13.95 | 19.04 | 214.70 | 0.45x | 0.73x | OK |
| `07_json_large_payload` | 62.20 | 56.49 | **38.96** | 37.25 | **1.60x** | **1.45x** | OK |
| `08_regexp_log_parser` | 19.14 | 15.19 | 19.95 | 17.76 | 0.96x | 0.76x | OK |
| `09_typed_array_binary` | 6.38 | 7.05 | 7.74 | 206.39 | 0.82x | 0.91x | OK |
| `10_async_promise_pipeline` | 6.25 | 2.26 | **2.75** | 2.51 | **2.27x** | 0.82x | OK |
| `11_closures_higher_order` | 14.32 | 9.75 | 14.64 | 92.08 | 0.98x | 0.67x | OK |
| `12_map_set_index_join` | 33.41 | 42.29 | **25.75** | 82.17 | **1.30x** | **1.64x** | OK |
| `13_string_template_builder` | 92.39 | 102.72 | **92.58** | 125.58 | **1.00x** | **1.11x** | OK |
| `14_tree_ast_eval` | 19.47 | 17.97 | 44.76 | 183.33 | 0.43x | 0.40x | OK |
| `15_array_sort_objects` | 53.83 | 45.48 | **5.17** | 4.91 | **10.41x** | **8.80x** | OK |
| `16_bigint_crypto_math` | 24.94 | 9.45 | **15.33** | 6.53 | **1.63x** | 0.62x | OK |
| `17_proxy_reactive_state` | 33.73 | 12.92 | **24.19** | 35.33 | **1.39x** | 0.53x | OK |
| `18_date_billing_schedule` | 35.97 | 13.77 | **12.18** | 12.36 | **2.95x** | **1.13x** | OK |
| `19_generator_stream_etl` | 15.65 | 11.52 | **12.54** | 13.64 | **1.25x** | 0.92x | OK |
| `20_typescript_real_service.ts` | 12.12 | 9.95 | 12.27 | 83.92 | 0.99x | 0.81x | OK |

### Cold Process Startup (VPS, median of 15 runs)

| Workload | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra v0.10.0 Apex Pure (ms) | V8 / Kodra | Bun / Kodra |
|---|---:|---:|---:|---:|---:|
| `eval "1+1"` (JS) | 31.76 | 7.70 | **5.10** | **6.23x** | **1.51x** |
| `run small.ts` (Native TS) | 62.77 | 7.80 | **5.35** | **11.73x** | **1.46x** |

---

## 3. Unmodified Real-World npm Libraries & Sustained Workloads (`R1..R6` & `L1..L6`, `12/12` Parity OK)

### Production VPS (`amage-ci`, AMD EPYC 32 vCPU)

| Benchmark | Library / Workload | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra v0.10.0 Apex Pure (ms) | vs v0.8.0 CL | V8 / Kodra | Bun / Kodra | Parity |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| `R1_zod_schema_validation` | `zod@4.6.7` | 28.39 | 36.41 | **106.54** | **1.68× faster** | **0.27x** | **0.34x** | OK |
| `R2_marked_markdown_render` | `marked@18.4.2` | 56.38 | 77.27 | **131.18** | **1.50× faster** | **0.43x** | **0.59x** | OK |
| `R3_acorn_js_ast_parse` | `acorn@8.19.2` | 93.41 | 84.24 | **570.49** | **1.26× faster** | **0.16x** | **0.15x** | OK |
| `R4_superjson_rich_serde` | `superjson@2.2.7` | 36.83 | 35.88 | **120.33** | **1.61× faster** | **0.31x** | **0.30x** | OK |
| `R5_jose_jwt_webcrypto` | `jose@6.3.1` | 37.01 | 23.73 | **14.26** | **1.09× faster** | **2.60x** | **1.66x** | OK |
| `R6_yaml_config_serde` | `yaml@2.9.1` | 159.02 | 241.86 | **487.37** | **1.55× faster** | **0.33x** | **0.50x** | OK |
| `L1_json_http_service` | 500k JSON enrich | 6072.70 | 3584.00 | **5289.15** | 0.97× | **1.15x** | 0.68x | OK |
| `L2_relational_join_stream` | 450×60k hash-join | 4767.48 | 7235.38 | **6104.27** | **1.04× faster** | 0.78x | **1.19x** | OK |
| `L3_compiler_ast_walk` | `acorn` AST + GC | 2278.76 | 3175.50 | 9363.14 | 0.84× | 0.24x | 0.34x | OK |
| `L4_markdown_template_render` | `marked` GFM render | 6704.85 | 8459.67 | **21022.56** | **1.48× faster (-10.0s)** | **0.32x** | **0.40x** | OK |
| `L5_zod_validation_burst` | 4,800×256 `zod` | 9172.69 | 6334.80 | **54515.45** | **1.17× faster (-9.1s)** | **0.17x** | 0.12x | OK |
| `L6_crypto_jwt_verify` | 54k `crypto.subtle` | 4662.33 | 2840.96 | **688.07** | **1.05× faster** | **6.78x** | **4.13x** | OK |

> **VPS Summary (12/12 OK):** `R1..R6` geomean **`0.41×` V8 / `0.44×` Bun** (up from `0.36×` / `0.34×` in v0.8.0 Cranelift) · `L1..L6` geomean **`0.66×` V8 / `0.61×` Bun** · **Combined `0.52×` V8 / `0.52×` Bun**.

### Desktop (Intel Core Ultra 9 290HX Plus, Arch WSL2)

| Benchmark | Library / Workload | Node v26.15.0 (ms) | Bun 1.4.5 (ms) | Kodra v0.10.0 Apex Pure (ms) | vs v0.8.0 CL | V8 / Kodra | Bun / Kodra | Parity |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| `R1_zod_schema_validation` | `zod@4.6.7` | 9.23 | 10.13 | **30.19** | **1.64× faster** | **0.31x** | **0.34x** | OK |
| `R2_marked_markdown_render` | `marked@18.4.2` | 16.24 | 21.75 | **44.46** | **1.47× faster** | **0.37x** | **0.49x** | OK |
| `R3_acorn_js_ast_parse` | `acorn@8.19.2` | 28.50 | 24.95 | **176.47** | **1.25× faster** | **0.16x** | **0.14x** | OK |
| `R4_superjson_rich_serde` | `superjson@2.2.7` | 9.86 | 10.43 | **36.06** | **1.64× faster** | **0.27x** | **0.29x** | OK |
| `R5_jose_jwt_webcrypto` | `jose@6.3.1` | 17.50 | 12.87 | **5.71** | **1.12× faster** | **3.06x** | **2.25x** | OK |
| `R6_yaml_config_serde` | `yaml@2.9.1` | 59.46 | 81.54 | **163.40** | **1.40× faster** | **0.36x** | **0.50x** | OK |
| `L1_json_http_service` | 500k JSON enrich | 1743.24 | 1095.10 | **1640.95** | 0.89× | **1.06x** | 0.67x | OK |
| `L2_relational_join_stream` | 450×60k hash-join | 1904.65 | 2298.07 | **1918.23** | 0.92× | 0.99x | **1.20x** | OK |
| `L3_compiler_ast_walk` | `acorn` AST + GC | 1697.00 | 1583.74 | 3237.28 | 0.75× | **0.52x** | **0.49x** | OK |
| `L4_markdown_template_render` | `marked` GFM render | 1736.95 | 2713.98 | **6940.46** | **1.10× faster** | **0.25x** | **0.39x** | OK |
| `L5_zod_validation_burst` | 4,800×256 `zod` | 2028.50 | 1493.60 | **12181.54** | **1.03× faster** | **0.17x** | 0.12x | OK |
| `L6_crypto_jwt_verify` | 54k `crypto.subtle` | 2059.11 | 1897.95 | **256.71** | 0.97× | **8.02x** | **7.39x** | OK |

> **Desktop Summary (12/12 OK):** `R1..R6` geomean **`0.42×` V8 / `0.44×` Bun** (up from `0.29×` / `0.32×` in v0.8.0 Cranelift!) · `L1..L6` geomean **`0.75×` V8 / `0.72×` Bun** · **Combined `0.56×` V8 / `0.56×` Bun** (up from `0.47×` / `0.48×`!).

---

## 4. Convex C15 Full-Stack 6-Way Matrix with Onda D (`apex-v4-ondad`)

Real self-hosted Convex C15 server (`convex-local-backend`, `amage/c15-kodra`, **default Zero-Cranelift Kodra Apex**) running a full-scale multi-module TypeScript business app (**12k SKUs, 12k aliases, 2.5k profiles, 10k profile activities, 4k demands, 8k activities, 1.5k inbox threads, 500 clients**).

- **Parity & Isolation:** **`30 / 30` exact SHA-256 match** across all 10 read endpoints × 3 databases; **`0` V8 isolates created** (`isolates = 0, contexts = 0, modules = 0`); **`33 / 33` clean sweep** across all 11 everyday 1-user scenarios on all 3 databases!

### 6-Way Executive Scoreboard

| Mode | Cold 10q Tab | 1u Geomean (11) | Warm 10q Tab (`S9`) | 10u req/s | 20u req/s | **50u req/s** | 50u Read p95 | 50u Write p95 | 50u Tab p95 | 50u OCC Err % | 50u Peak RSS | V8 Isolates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SQLite + V8 14.9` | 82.7 ms | 11.8 ms | 46.49 ms | 587.1 | 606.6 | 490.0 | 405.7 ms | 375.5 ms | 484.4 ms | 0.02% | 2,073.3 MiB | ~90 |
| **`SQLite + Kodra Apex`** | **78.9 ms** | **8.4 ms** | **25.02 ms** | **1,022.5** | **1,043.0** | **956.0** (`1.95×`) | **168.9 ms** | **372.0 ms** | **192.5 ms** | 0.21% | **2,045.2 MiB** | **0** |
| `Turso + V8 14.9` | 93.6 ms | 13.6 ms | 51.78 ms | 606.4 | 628.3 | 633.4 | 325.1 ms | 173.1 ms | 386.8 ms | 0.00% | 2,367.1 MiB | ~105 |
| **`Turso + Kodra Apex` (#1)** | **51.7 ms** | **7.6 ms** | **23.32 ms** | **1,233.0** | **1,435.0** | **1,399.2** (`2.21×`) | **138.3 ms** | **142.5 ms** | **156.7 ms** | **0.02%** | 2,447.8 MiB | **0** |
| `Postgres 17 + V8 14.9` | 134.4 ms | 12.7 ms | 46.13 ms | 607.1 | 621.6 | 602.1 | 335.2 ms | 171.2 ms | 394.8 ms | 0.00% | 2,190.4 MiB | ~98 |
| **`Postgres 17 + Kodra Apex` (#2)** | **127.5 ms** | **8.1 ms** | **22.07 ms** | **1,137.1** | **1,248.6** | **1,174.3** (`1.95×`) | **167.6 ms** | 193.9 ms | **189.6 ms** | **0.03%** | **2,117.7 MiB** | **0** |

### All 11 Everyday 1-User Scenarios (`p50` ms) — **`33 / 33` Clean Sweep Over V8 14.9**

| Scenario | SQLite+V8 | **SQLite+Kodra** | Turso+V8 | **Turso+Kodra** | PG17+V8 | **PG17+Kodra** | Turso Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| `S1_full_catalog_page` | 16.62 | **11.94** | 17.81 | **10.70** | 17.30 | **11.63** | **1.66×** |
| `S2_exact_code_lookup` | 3.83 | **2.33** | 4.24 | **1.73** | 3.91 | **1.98** | **2.45×** |
| `S3_giant_table_search` | 32.38 | **30.62** | 43.92 | **22.54** | 58.46 | **52.41** | **1.95×** |
| `S4_heavy_400_profiles` | 19.46 | **15.44** | 23.45 | **14.24** | 20.41 | **14.99** | **1.65×** |
| `S5_explore_spotlight` | 7.30 | **4.22** | 9.10 | **3.48** | 7.51 | **3.55** | **2.61×** |
| `S6_ops_dashboard_joins` | 8.22 | **5.46** | 8.33 | **4.75** | 8.36 | **4.71** | **1.75×** |
| `S7_finance_2k_rollup` | 42.38 | **21.98** | 45.26 | **19.89** | 43.15 | **19.22** | **2.28×** |
| `S8_inbox_paginated` | 4.94 | **4.33** | 5.71 | **3.98** | 5.33 | **3.69** | **1.43×** |
| `S9_warm_tab_open_10q` | 46.49 | **25.02** | 51.78 | **23.32** | 46.13 | **22.07** | **2.22×** |
| `S10_checkout_mutation` | 5.82 | **5.11** | 7.06 | **6.07** | 5.48 | **4.87** | **1.16×** |
| `S11_warehouse_scan_mutation` | 4.66 | **4.24** | 5.23 | **4.35** | 4.57 | **4.09** | **1.20×** |

---

## 5. Official TC39 Test262 Conformance (`v0.10.0` Zero-Cranelift Apex — `98.00%` Record!)

Evaluated with `kodra-test262` on **`ApexBackend::new()` (Zero Cranelift)**, `timeout = 1500 ms`, **`0` skipped, `0` timeouts, `0` panics, `0` crashes**:

| Test Set | Suites | Passed / Total | Pass Rate | Wall Time |
|---|---:|---:|---:|---:|
| Core ES2025/2026 Language & Built-ins | 18 | **33,625 / 34,362** | **97.86%** (`+11` vs v0.9.0) | 3.19 s |
| ES2025/2026 Pillars (`TypedArray`, `BigInt`, `Proxy`, `Weak*`, ESM) | 13 | **4,506 / 4,547** | **99.10%** (`+2` vs v0.9.0) | 0.82 s |
| **Total Official TC39 Test262 (31 ES Suites)** | **31** | **38,131 / 38,909** | **98.00%** (`+13` NEW RECORD) | **4.01 s** |
| Pure-Rust ECMA-402 `intl402` | 8 | **860 / 1,033** | **83.25%** (`89.4%` ex-Temporal) | 0.11 s |
| `built-ins/GeneratorPrototype` | 1 | **61 / 61** | **100.00%** | — |

- Async (`$DONE`) conformance: **5,181 / 5,234 (`98.99%`)** (Core) + `26/33` (ESM).
- Key v0.10.0 Test262 gains: `built-ins/Object` `3,394/3,411` (**`99.50%`**, `+4`), `built-ins/Function` `500/509` (**`98.23%`**, `+3`), `language/expressions` `10,987/11,240` (`97.75%`, `+3`), `built-ins/Proxy` `304/311` (`97.75%`, `+2`), `built-ins/JSON` `156/166` (`93.98%`, `+1`).

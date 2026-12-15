<p align="center">
  <img src="assets/logo.svg" alt="amage-kodra logo" width="128" height="128" />
</p>

<h1 align="center">amage-kodra</h1>

**A from-scratch JavaScript & TypeScript engine written in Rust: 64-bit NaN-boxed arena runtime, ephemeron mark-sweep GC, hidden classes, 4-way polymorphic inline caches, lazy guarded method-inlining Cranelift JIT, zero-config native TypeScript stripper, agent-grade diagnostics & CLI (`run`, `eval`, `check`, `test`, `wasm build`, `repl`, `disasm`, `explain`, `--json`), ES2025/2026 standard library (`TypedArray`/`DataView`, arbitrary-precision `BigInt`, `Proxy`/`Reflect`/`Weak*`, ES Modules, resumable sync/async generators, backtracking `RegExp`), and direct JS/TS-to-WebAssembly AOT compilation with a dynamic Wasmtime 51 host ABI.**

`amage-kodra` is built by AMAGE Systems Infrastructure (`amage-si`) as a fast, embeddable JavaScript/TypeScript engine engineered for native execution, AI coding-agent workflows, and WebAssembly (`wasm32` / Wasmtime 51) serverless runtimes.

**Status:** **v0.4.3** — reaches **1.70× geomean faster than V8 (Node v24)** and **1.14× faster than Bun (JSC 1.4.4)** across **20 real-world JS/TS benchmarks** on desktop (**15/20 wins vs V8, 13/20 wins vs Bun**) and **1.59× geomean faster than V8 (17/20 wins, 1.48× Real-World) / 1.08× faster than Bun (10/20 wins)** on real AMD EPYC Ubuntu 24.04 VPS, **15.5×–19.7× faster native TypeScript cold startup than Node** (**2.4×–7.5× faster than Bun**), passes **243/243** workspace tests (`0.59s`, 0 compiler warnings), and passes **34,211 / 38,909 (`87.93%`)** official **TC39 Test262** tests across **31 ES2025/2026 suites** (`0` skipped, **`0` crashes, `0` panics**).

---

## Architecture

11-crate Rust workspace (~140k LOC) with zero circular dependencies:

| Crate | Role |
|---|---|
| `kodra-ast` | Span tracking, pre-interned `Atom(u32)` string table, full ES2025 AST (ES modules, `import()`, `import.meta`, BigInt literals, `#private` fields, static blocks, generators, destructuring, classes) |
| `kodra-diag` | Zero-dependency diagnostic engine: lazy `SourceTable` (UTF-16 columns, BOM/CRLF/U+2028/U+2029), `OffsetMap` (`Linear`/`Generated`) for 1:1 original-source mapping, stable `KODRA_E1xxx..E7xxx` registry + `explain()`, ANSI/plain snippet renderer with carets & `Did you mean?` hints, and shared RFC 8259 `JsonWriter` (schema v1) |
| `kodra-ts` | Zero-dependency native TypeScript stripper/lowerer (<1 ms / 1k lines): preserves 1:1 UTF-8 byte offsets/lines for type erasure (`interface`, `type`, generics, `as`/`satisfies`, `import/export type`, class modifiers) and lowers standard `enum` & constructor parameter properties with exact `OffsetMap` |
| `kodra-lexer` | Byte-scanning JS lexer (Unicode identifier escapes `\u{...}`, hashbang, template literals, `#private` identifiers, numeric separators, arbitrary-width BigInt literals, lone-surrogate tracking, parse-time RegExp validation) |
| `kodra-parser` | Recursive-descent + Pratt parser (`parse`, `parse_module`, `classify_input` for REPL) with ASI, strict-mode early errors, rich `ParseError` with unclosed-delimiter spans & TS-in-JS hints, full `import`/`export`/re-exports/import attributes, `import()`/`import.meta`, arrows, classes (`#private`, `static {}`), destructuring, optional chaining, `async`/`await`, sync & async generators |
| `kodra-bytecode` | Fixed-width 8-byte register bytecode ISA, compact RLE `pc -> Span` + sparse `CallSiteInfo` tables, closure upvalues, implicit `arguments`, fused compare-and-branch opcodes, 4-way `PropIc`, `Yield`/`YieldStar`/`IterClose`/`DynamicImport`/`LoadImportMeta`, static object-literal shape sites, source-annotated disassembler |
| `kodra-vm` | 8-byte NaN-boxed `Value` (`TAG_INT`..`TAG_BIGINT`), cache-line-aligned 64-byte `JsObject` (6 inline slots + `overflow_headers`), 24-byte `CallFrame` zero-hot-loop-overhead stack tracking, V8-style lazy `Error.prototype.stack`, read-only `Did you mean?` suggestions, `VmStats`/`TraceBuffer`, `check_module_graph`, `fail_on_pending_await`, iterative worklist Mark-Sweep Arena GC with `jit_depth == 0 && native_depth == 0` guard & real `WeakMap` ephemeron fixpoint marking, Hidden Classes (`ShapeTable`), 4-way PIC, SWAR JSON, backtracking NFA `RegExp`, arbitrary-precision `BigInt`, all 12 `TypedArray` views + `ArrayBuffer`/`SharedArrayBuffer`/`DataView` + `TextEncoder`/`TextDecoder`, all 13 `Proxy`/`Reflect` traps + `Weak*`, 4-phase live-binding ES Modules loader, resumable sync/async generators |
| `kodra-jit` | Native x86-64/ARM64 Cranelift JIT (`0.138.1`) with `LazyCraneliftJit` cold-startup deferral, SSA register allocation, unboxed `i32` fast kernels, speculative unboxed `i32`/`f64` loops with deduplicated interpreter deopt, honest `exact`/`partial` frame attribution, arithmetic exception parity, 4-way PIC + overflow slot loads/stores, `proto_epoch`-guarded 2-level small-method inlining, direct register-passing self-recursion with native stack-overflow guards, and `--trace-jit` telemetry |
| `kodra-wasm-aot` | Dual-mode JS/TS-to-WebAssembly (`.wasm`) AOT compiler (`wasm-encoder 0.264.0`) with Cooper-Harvey-Kennedy dominator tree + Ramsey structured relooper: **Standalone** zero-import `.wasm` AND **DynamicHost** 48-import `"kodra"` Wasmtime 51 host ABI (optional `runtime` feature — zero `wasmtime` linked into `kodra` CLI) |
| `kodra-cli` | Agent-grade `kodra` CLI (`run`, `eval`, `check`, `test` parallel process-per-file runner with hard timeout & `expect`/`assert`, `wasm build`, `repl`, `disasm`, `explain`, native `.ts`/`.mts`, `--json` schema v1, `--stats`, `--trace-jit`, `--no-jit`, `--time`) + differential V8 parity test suites |
| `kodra-test262` | Multi-process worker-pool TC39 Test262 runner (~12,500 tests/s, `$DONE` async + ES module + dynamic `import()` support, per-test timeout/panic/signal isolation, JSON diff reports) |

---

## Benchmarks vs V8 (Node v24.22.1)

Measured on Arch Linux (WSL2, Intel Core Ultra 9 290HX Plus, `rustc 1.99.1`, `node v24.22.1`) via `./benchmarks/bench_report.sh`.

- **Execution benchmarks:** median of 5 alternating runs (in-script `performance.now()`, excluding warmup and startup).
- **Cold startup:** median of 15 alternating cold process spawns (wall clock).
- **Parity:** every benchmark verifies exact numeric checksum equality between V8, Kodra JIT, and Kodra Interpreter.

### Real-World 20-Benchmark Suite vs V8 (Node v24) & JSC (Bun 1.4.4)

Full desktop + real VPS (`amage-ci`, 32 vCPU AMD EPYC, Ubuntu 24.04 Native) report in [`benchmarks/RESULTS_V04.md`](benchmarks/RESULTS_V04.md).

- **Real VPS (`amage-ci` · AMD EPYC · Ubuntu 24.04 Native, `loadavg 5.04`):** **17/20 wins vs V8 (`1.59×` overall geomean, Core `6/6` at `1.89×`, Real-World `11/14` at `1.48×`)** and **10/20 wins vs Bun (`1.08×` overall geomean, Core `5/6` at `1.37×`, Real-World `0.98×`)**, **20/20 Parity OK**.
- **Desktop (Intel Core Ultra 9 290HX Plus · Arch WSL2, idle `loadavg 0.27`):** **15/20 wins vs V8 (`1.70×` overall geomean, Core `3.02×`, Real-World `10/14` at `1.33×`)** and **13/20 wins vs Bun (`1.14×` overall geomean, Core `5/6` at `1.53×`, Real-World `8/14` at `1.00×`)**, **20/20 Parity OK**.

| Benchmark | VPS Node v24 | VPS Bun 1.4.4 | VPS Kodra JIT | VPS V8/Kodra | VPS Bun/Kodra | Desktop Kodra JIT | Desktop V8/Kodra | Parity |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `01_sum_loop` (50M i32 loop) | 30.44 ms | 25.69 ms | **13.47 ms** | **2.26×** | **1.91×** | **3.71 ms** | **56.02×** | OK |
| `02_fib_recursive` (`fib(36)`) | 230.73 ms | 158.80 ms | **133.71 ms** | **1.73×** | **1.19×** | **40.05 ms** | **1.87×** | OK |
| `03_sieve_primes` (primes 200k) | 12.74 ms | 10.21 ms | **9.33 ms** | **1.37×** | **1.09×** | **2.66 ms** | **1.75×** | OK |
| `04_resumo_cobranca` (20k × 25) | 10.86 ms | 2.41 ms | **2.64 ms** | **4.11×** | 0.91× | **1.08 ms** | **2.56×** | OK |
| `05_convex_json_pipeline` | 17.09 ms | 12.63 ms | **8.88 ms** | **1.92×** | **1.42×** | **3.07 ms** | **1.70×** | OK |
| `06_shapes_polymorphic` | 9.65 ms | 18.43 ms | **8.80 ms** | **1.10×** | **2.09×** | 2.72 ms | 0.95× | OK |
| `07_json_large_payload` (1.4 MB) | 73.23 ms | 59.34 ms | **39.87 ms** | **1.84×** | **1.49×** | **13.87 ms** | **1.67×** | OK |
| `08_regexp_log_parser` (18k logs) | 22.69 ms | 19.75 ms | 28.43 ms | 0.80× | 0.69× | 7.66 ms | 0.82× | OK |
| `09_typed_array_binary` (CRC32+f64) | 8.63 ms | 8.61 ms | **6.11 ms** | **1.41×** | **1.41×** | **2.62 ms** | **1.16×** | OK |
| `10_async_promise_pipeline` | 4.67 ms | 3.02 ms | **3.49 ms** | **1.34×** | 0.87× | **1.01 ms** | **1.74×** | OK |
| `11_closures_higher_order` | 21.33 ms | 11.91 ms | **14.08 ms** | **1.51×** | 0.85× | **4.93 ms** | **1.06×** | OK |
| `12_map_set_index_join` (50k×10k) | 52.31 ms | 48.45 ms | **50.04 ms** | **1.05×** | 0.97× | **14.20 ms** | **1.07×** | OK |
| `13_string_template_builder` | 166.08 ms | 154.47 ms | 175.27 ms | 0.95× | 0.88× | **39.75 ms** | **1.22×** | OK |
| `14_tree_ast_eval` (GC + AST) | 64.09 ms | 30.82 ms | **26.98 ms** | **2.38×** | **1.14×** | **7.67 ms** | **1.57×** | OK |
| `15_array_sort_objects` (30k × 4) | 87.99 ms | 54.33 ms | **61.84 ms** | **1.42×** | 0.88× | 26.89 ms | 0.77× | OK |
| `16_bigint_crypto_math` (256-bit) | 39.50 ms | 12.77 ms | **14.04 ms** | **2.81×** | 0.91× | **3.82 ms** | **2.37×** | OK |
| `17_proxy_reactive_state` | 42.10 ms | 16.24 ms | **21.16 ms** | **1.99×** | 0.77× | **3.26 ms** | **2.56×** | OK |
| `18_date_billing_schedule` | 38.81 ms | 18.01 ms | **12.72 ms** | **3.05×** | **1.42×** | **3.75 ms** | **2.77×** | OK |
| `19_generator_stream_etl` (60k) | 19.16 ms | 15.22 ms | 20.02 ms | 0.96× | 0.76× | 6.60 ms | 0.75× | OK |
| `20_typescript_real_service.ts` | 12.40 ms | 12.51 ms | **11.70 ms** | **1.06×** | **1.07×** | 3.75 ms | 0.90× | OK |

### Cold Process Startup (median of 15 runs)

| Workload | VPS Node v24 | VPS Bun 1.4.4 | VPS Kodra JIT | VPS V8/Kodra | VPS Bun/Kodra | Desktop Kodra JIT | Desktop V8/Kodra |
|---|---:|---:|---:|---:|---:|---:|---:|
| `eval "1+1"` (JS) | 50.06 ms | 17.38 ms | **8.39 ms** | **5.97×** | **2.07×** | **2.05 ms** | **9.29×** |
| `run small.ts` (Native TS) | 125.56 ms | 19.29 ms | **8.09 ms** | **15.52×** | **2.38×** | **2.10 ms** | **19.70×** |

### Arena Mark-Sweep GC Stress Benchmarks (`kodra-vm::gc_stress`)

- **2,000,000 objects + nested arrays** (1M 8-field overflow objects + 1M arrays, 100-item live sliding window): completed in **166 ms**, peak arena size bounded at **65,943** slots (30 automatic GC cycles, **1,965,878** objects reclaimed, 100% checksum verified).
- **200,000 long strings (278 B) + 80,000 unique interned strings**: completed in **200 ms**, peak string arena bounded at **65,591** slots (17 automatic GC cycles, **1,114,073** strings reclaimed, intern table pruned to `< 1,000`).
- **Ephemeron Weak GC (`proxy_weak.rs`)**: verifies `WeakMap` ephemeron chains survive while keys are reachable and reclaim dead keys/values/cycles cleanly, `WeakSet` prunes dead keys, `WeakRef.deref()` clears to `undefined`, and `Proxy.revocable` releases target/handler on `revoke()`.
- **JIT safepoint discipline**: `jit_depth` & `native_depth` guards guarantee zero GC sweeps while Cranelift CPU registers or Wasmtime locals hold live NaN-boxed `Value`s.

### WebAssembly AOT (`kodra-wasm-aot` inside `wasmtime 51.0.1`)

| Workload | Mode | Emitted `.wasm` size | `wasmtime 51.0.1` time | Parity |
|---|---|---:|---:|:---:|
| `fib(30)` (raw unboxed `i32` ABI) | Standalone (0 imports) | **103 bytes** | 2.17 ms | OK |
| `sumLoop(1_000_000)` (exact `f64` overflow) | Standalone (0 imports) | **626 bytes** | 2.69 ms | OK |
| Convex W1 `handler(ctx, args)` (`ctx.db.get` + `list` + `JSON.stringify`) | DynamicHost (22 imports) | **4,942 bytes** | **2.9–3.4 µs / query** (1k in 2.90 ms) | OK |
| Convex JSON pipeline (`JSON.parse` + `.map()` + `JSON.stringify`, 1.5k docs) | DynamicHost | **5,803 bytes** | **1.08 ms** | OK |
| Convex Billing (`makeFaturas(20k)` + `resumoCobranca` × 25 passes) | DynamicHost (14 imports) | **7,359 bytes** | **10.51 ms** (500k reads) | OK (vs V8) |

---

## Official TC39 Test262 Conformance (`kodra-test262`)

Evaluated against upstream `tc39/test262` across **31 ES2025/2026 suites** (`38,909` tests total, **`0` skipped**, JIT enabled, `timeout=1500ms`):

- **Overall (31 suites): `34,211 / 38,909` (`87.93%`)** — **`0` crashes, `0` panics**
  - **Original 18 Core Suites:** **`30,405 / 34,362` (`88.48%`)** in **2.83s** (`12,160 tests/s`) — up from `24.96%` (v0.1) → `86.44%` (v0.2) → `88.47%` (v0.3) → **`88.48%`** (v0.4.3); Async (`$DONE`): **`4,927 / 5,234` (`94.13%`)**
  - **13 New v0.3 Pillar Suites:** **`3,806 / 4,547` (`83.70%`)** in **0.74s** (`6,127 tests/s`), `0` timeouts, `0` panics, `0` crashes

### Original 18 Core Suites (`30,405 / 34,362` = `88.48%`)

| Suite | Evaluated | Passed | Failed | Pass % |
|---|---:|---:|---:|---:|
| `language/literals` | 536 | 532 | 4 | **99.25%** |
| `built-ins/Date` | 610 | 591 | 19 | **96.89%** |
| `built-ins/Promise` | 732 | 708 | 24 | **96.72%** |
| `built-ins/Map` | 204 | 197 | 7 | **96.57%** |
| `built-ins/Set` | 383 | 361 | 22 | **94.26%** |
| `built-ins/Number` | 340 | 317 | 23 | **93.24%** |
| `built-ins/String` | 1,223 | 1,126 | 97 | **92.07%** |
| `built-ins/Object` | 3,411 | 3,097 | 314 | **90.79%** |
| `language/expressions` | 11,240 | 10,173 | 1,067 | **90.51%** |
| `language/statements` | 9,452 | 8,497 | 955 | **89.90%** |
| `built-ins/Math` | 327 | 290 | 37 | **88.69%** |
| `built-ins/Array` | 3,089 | 2,710 | 379 | **87.73%** |
| `built-ins/Boolean` | 51 | 44 | 7 | **86.27%** |
| `language/types` | 113 | 96 | 17 | **84.96%** |
| `built-ins/Error` | 93 | 78 | 15 | **83.87%** |
| `built-ins/JSON` | 166 | 128 | 38 | **77.11%** |
| `built-ins/Function` | 509 | 342 | 167 | **67.19%** |
| `built-ins/RegExp` | 1,883 | 1,118 | 764 | **59.37%** |

### 13 New v0.3 Pillar Suites (`3,806 / 4,547` = `83.70%`)

| Suite | Evaluated | Passed | Failed | Pass % |
|---|---:|---:|---:|---:|
| `built-ins/WeakMap` | 141 | 139 | 2 | **98.58%** |
| `built-ins/WeakSet` | 85 | 83 | 2 | **97.65%** |
| `built-ins/SharedArrayBuffer` | 104 | 101 | 3 | **97.12%** |
| `built-ins/BigInt` | 77 | 72 | 5 | **93.51%** |
| `language/module-code` | 599 | 557 | 42 | **92.99%** |
| `built-ins/Reflect` | 153 | 139 | 14 | **90.85%** |
| `built-ins/WeakRef` | 29 | 26 | 3 | **89.66%** |
| `built-ins/Uint8Array` (ES2025 Base64/Hex) | 70 | 62 | 8 | **88.57%** |
| `built-ins/DataView` | 560 | 462 | 98 | **82.50%** |
| `built-ins/TypedArray` | 1,453 | 1,193 | 260 | **82.11%** |
| `built-ins/ArrayBuffer` | 221 | 178 | 43 | **80.54%** |
| `built-ins/Proxy` | 311 | 235 | 76 | **75.56%** |
| `built-ins/TypedArrayConstructors` | 744 | 559 | 185 | **75.13%** |

---

## Remaining Roadmap (for Production Convex W1 Integration)

- **Convex W1 runtime adapter**: wire `kodra-vm` + `kodra-wasm-aot` `WasmDynamicRuntime` into Convex's `isolate` / W1 syscall layer (`fetch`, `crypto.subtle`, `URL`, `Headers`, `ReadableStream`, deterministic `Date`/`Math.random`, Convex `db`/`storage`/`scheduler` host bindings) and validate against the Convex runtime test suite.
- **`FinalizationRegistry` & `Intl`**: locale-aware formatting (`Intl.DateTimeFormat`, `Intl.NumberFormat`, `Intl.Collator`).
- **Remaining Test262 edge cases**: `RegExp` `v`-mode Unicode properties of strings / set operations, `new.target` enforcement on non-constructor native builtins, `with` dynamic scope object lookup, and Stage 3 proposals (`using`/`await using`, `import.source`/`import.defer`, immutable `ArrayBuffer`).

---

## Quick start

```bash
# Build release binaries
cargo build --release --bin kodra --bin kodra-test262

# Run a JS/TS script, ES module (.mjs/.mts), or one-liner (human or --json)
./target/release/kodra eval --ts --json "const add = (a: number, b: number): number => a + b; add(20, 22)"
./target/release/kodra run benchmarks/06_shapes_polymorphic.js --stats
./target/release/kodra app.ts

# Check syntax & module export graph without executing user code
./target/release/kodra check src/ --json

# Run tests in parallel isolated workers with hard timeouts
./target/release/kodra test --timeout 5000 --json

# Compile JS/TS directly to WebAssembly (.wasm)
./target/release/kodra wasm build handler.ts -o handler.wasm --mode dynamic --json

# Interactive REPL, source-annotated disassembler, and error code docs
./target/release/kodra repl --ts
./target/release/kodra disasm app.ts
./target/release/kodra explain KODRA_E3001

# Run all 219 workspace tests (V8 parity, GC stress, JIT PIC/inlining/TypedArray, RegExp SWAR, diagnostics, TypeScript, CLI, TypedArray, BigInt, Proxy/Weak*, ES Modules, Wasmtime 51 AOT)
cargo nextest run --release --workspace

# Run full median benchmark comparison against Node (V8)
./benchmarks/bench_report.sh

# Run official TC39 Test262 suites (requires shallow clone at ~/.cache/kodra/test262)
./target/release/kodra-test262
```

## License

Apache-2.0 — see [LICENSE](LICENSE).

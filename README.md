# amage-kodra

**A from-scratch JavaScript engine written in Rust: 64-bit NaN-boxed arena runtime, mark-sweep arena GC, hidden classes, 4-way polymorphic inline caches, guarded method-inlining Cranelift JIT, resumable sync/async generators, zero-dependency backtracking RegExp engine, and direct JavaScript-to-WebAssembly AOT compilation.**

`amage-kodra` is built by AMAGE Systems Infrastructure (`amage-si`) as a fast, embeddable JavaScript engine engineered for both native execution and WebAssembly (`wasm32` / Wasmtime 51) serverless runtimes.

**Status:** **v0.2** — beats V8 (Node v24.22.1) on **6 of 6** execution benchmarks plus **9.7× faster cold startup**, passes **111/111** workspace tests (`0.52s`, 0 warnings), and passes **29,627 / 34,273 (`86.44%`)** official **TC39 Test262** core ES2025 conformance tests in **2.50s** (**0 crashes, 0 panics**).

---

## Architecture

9-crate Rust workspace with zero circular dependencies:

| Crate | Role |
|---|---|
| `kodra-ast` | Span tracking, pre-interned `Atom(u32)` string table, ES2025 AST (private fields, static blocks, generators, destructuring, classes) |
| `kodra-lexer` | Byte-scanning JS lexer (Unicode identifier escapes `\u{...}`, hashbang, template literals, `#private` identifiers, numeric separators, BigInt literals, parse-time RegExp validation) |
| `kodra-parser` | Recursive-descent + Pratt parser with ASI, strict-mode early errors, arrows, classes (`#private`, `static {}`), destructuring, optional chaining, `async`/`await`, sync & async generators |
| `kodra-bytecode` | Fixed-width 8-byte register bytecode ISA, closure upvalues, implicit `arguments`, fused compare-and-branch opcodes, 4-way `PropIc`, `Yield`/`YieldStar`/`IterClose`, static object-literal shape sites, disassembler |
| `kodra-vm` | 8-byte NaN-boxed `Value`, cache-line-aligned 64-byte `JsObject` (6 inline slots + `overflow_headers`), iterative worklist Mark-Sweep Arena GC with O(1) free-list slot reuse, Hidden Classes (`ShapeTable`), 4-way PIC, SWAR-accelerated `JSON.parse`/`JSON.stringify`, zero-dependency backtracking NFA `RegExp` engine (lookaround, named captures, `\p{...}`), resumable sync/async generators, ES2025/2026 standard library |
| `kodra-jit` | Native x86-64/ARM64 Cranelift JIT (`0.138.1`) with SSA register allocation, unboxed `i32` fast kernels, speculative unboxed `i32`/`f64` loops with interpreter deopt, 4-way PIC + overflow slot loads/stores, `proto_epoch`-guarded 2-level small-method inlining, direct register-passing self-recursion with native stack-overflow guards, and inline dense array indexing |
| `kodra-wasm-aot` | Direct JS bytecode to WebAssembly (`.wasm`) AOT compiler (`wasm-encoder 0.264.0`) with Cooper-Harvey-Kennedy dominator tree + Ramsey structured relooper (automatic `br_table` fallback for irreducible CFGs), verified in `wasmtime 51.0.1` |
| `kodra-cli` | `kodra` CLI (`run`, `eval`, `disasm`, `--no-jit`, `--time`) + differential V8 parity test suites |
| `kodra-test262` | Multi-process worker-pool TC39 Test262 runner (~13,700 tests/s, `$DONE` async support, per-test timeout/panic/signal isolation, JSON diff reports) |

---

## Benchmarks vs V8 (Node v24.22.1)

Measured on Arch Linux (WSL2, Intel Core Ultra 9 290HX Plus, `rustc 1.99.1`, `node v24.22.1`) via `./benchmarks/bench_report.sh`.

- **Execution benchmarks:** median of 5 alternating runs (in-script `performance.now()`, excluding warmup and startup).
- **Cold startup:** median of 15 alternating cold process spawns (wall clock).
- **Parity:** every benchmark verifies exact numeric checksum equality between V8, Kodra JIT, and Kodra Interpreter.

### Execution Benchmarks (6/6 Faster Than V8)

| Benchmark | Node v24.22.1 (V8) | Kodra JIT | Kodra Interp | V8 / Kodra JIT | Interp / JIT | Parity |
|---|---:|---:|---:|---:|---:|:---:|
| `01_sum_loop` (50M integer loop) | 207.96 ms | **28.67 ms** | 707.80 ms | **7.25×** | 24.69× | OK |
| `02_fib_recursive` (`fib(36)`) | 72.47 ms | **38.71 ms** | 1376.20 ms | **1.87×** | 35.55× | OK |
| `03_sieve_primes` (primes to 200k) | 4.34 ms | **2.54 ms** | 13.17 ms | **1.71×** | 5.19× | OK |
| `04_resumo_cobranca` (20k × 25 billing records) | 2.82 ms | **1.19 ms** | 17.56 ms | **2.37×** | 14.76× | OK |
| `05_convex_json_pipeline` (200 × 30 JSON docs) | 5.10 ms | **4.52 ms** | **4.14 ms** | **1.13×** | 0.92× | OK |
| `06_shapes_polymorphic` (3-shape + virtual calls) | 2.68 ms | **2.30 ms** | 66.41 ms | **1.17×** | 28.87× | OK |

### Cold Process Startup (median of 15 runs)

| Workload | Node v24.22.1 (V8) | Kodra JIT | Kodra Interp | V8 / Kodra JIT |
|---|---:|---:|---:|---:|
| `eval "1+1"` | 17.99 ms | **1.85 ms** | **1.75 ms** | **9.72×** |

### Arena Mark-Sweep GC Stress Benchmarks (`kodra-vm::gc_stress`)

- **2,000,000 objects + nested arrays** (1M 8-field overflow objects + 1M arrays, 100-item live sliding window): completed in **132 ms**, peak arena size bounded at **65,943** slots (30 automatic GC cycles, **1,965,878** objects reclaimed, 100% checksum verified).
- **200,000 long strings (278 B) + 80,000 unique interned strings**: completed in **176 ms**, peak string arena bounded at **65,591** slots (17 automatic GC cycles, **1,114,073** strings reclaimed, intern table pruned to `< 1,000`).
- **JIT safepoint discipline**: `jit_depth` & `native_depth` guards guarantee zero GC sweeps while Cranelift CPU registers hold live NaN-boxed `Value`s, and adaptive `max(65_536, live * 2)` thresholds incur **0 GC pauses** on short workloads.

### WebAssembly AOT (`kodra-wasm-aot` inside `wasmtime 51.0.1`)

| Workload | Emitted `.wasm` size | `wasmtime 51.0.1` time |
|---|---:|---:|
| `fib(30)` (raw unboxed `i32` ABI) | 95 bytes | 2.17 ms |
| `fib(30)` (NaN-boxed + auto-`i32` fast path) | 931 bytes | 2.78 ms |
| `sumLoop(1_000_000)` (exact `f64` overflow promotion) | 776 bytes | 2.88 ms |
| `gcdSum(100_000)` (100k intra-module calls) | — | 0.91 ms |
| `xorshiftBench(1_000_000)` | — | 1.30 ms |

---

## Official TC39 Test262 Conformance (`kodra-test262`)

Evaluated against upstream `tc39/test262` (`34,362` core ES2025 tests discovered; `89` ES-module tests skipped; **`34,273` evaluated**, JIT enabled, `timeout=1500ms`, elapsed **2.50s** at **13,717 tests/s**):

- **Passed:** **`29,627 / 34,273` (`86.44%`)** (up from `24.96%` initial v0.1 baseline)
- **Async (`$DONE`):** **`4,588 / 5,181` (`88.55%`)**
- **Stability:** **`0` crashes, `0` panics**, `3` timeouts

| Suite | Evaluated | Passed | Failed | Pass % |
|---|---:|---:|---:|---:|
| `language/literals` | 536 | 532 | 4 | **99.25%** |
| `built-ins/Date` | 610 | 589 | 21 | **96.56%** |
| `built-ins/Promise` | 732 | 694 | 38 | **94.81%** |
| `built-ins/Number` | 340 | 315 | 25 | **92.65%** |
| `built-ins/String` | 1,223 | 1,115 | 108 | **91.17%** |
| `built-ins/Set` | 383 | 344 | 39 | **89.82%** |
| `language/statements` | 9,432 | 8,451 | 981 | **89.60%** |
| `built-ins/Map` | 204 | 182 | 22 | **89.22%** |
| `built-ins/Object` | 3,411 | 3,023 | 388 | **88.63%** |
| `built-ins/Math` | 327 | 289 | 38 | **88.38%** |
| `built-ins/Array` | 3,089 | 2,696 | 393 | **87.28%** |
| `language/expressions` | 11,171 | 9,607 | 1,564 | **86.00%** |
| `language/types` | 113 | 96 | 17 | **84.96%** |
| `built-ins/Boolean` | 51 | 43 | 8 | **84.31%** |
| `built-ins/Error` | 93 | 74 | 19 | **79.57%** |
| `built-ins/JSON` | 166 | 124 | 42 | **74.70%** |
| `built-ins/Function` | 509 | 339 | 170 | **66.60%** |
| `built-ins/RegExp` | 1,883 | 1,114 | 766 | **59.16%** |
| **TOTAL** | **34,273** | **29,627** | **4,643** | **86.44%** |

---

## What is not implemented yet (roadmap to Convex W1 production swap)

`amage-kodra` is **not** yet ready to replace QuickJS/V8 in Convex W1 production without completing these remaining spec pillars:

- **`TypedArray`, `ArrayBuffer`, `SharedArrayBuffer`, `DataView`** (required by Convex binary values & Web Crypto/Streams)
- **Full `BigInt` runtime arithmetic** (literals parse; arbitrary-precision `BigInt` runtime values & operators pending)
- **`Proxy` and `Reflect`**
- **ES Modules (`import`/`export`, `import()`)** module graph loader
- **Full `WeakMap`, `WeakSet`, `WeakRef`, `FinalizationRegistry`, `Intl`**
- **Full ECMA-262 RegExp Unicode properties of strings / `v`-mode set operations** (remaining RegExp Test262 failures)
- **`kodra-wasm-aot` heap/object host ABI** to execute full dynamic JS objects inside `wasm32` serverless guests

---

## Quick start

```bash
# Build release binaries
cargo build --release --bin kodra --bin kodra-test262

# Run a JS file or one-liner
./target/release/kodra eval "console.log([1,2,3].map(x => x * 10).join(','))"
./target/release/kodra run benchmarks/06_shapes_polymorphic.js

# Disassemble register bytecode
./target/release/kodra disasm benchmarks/01_sum_loop.js

# Run all 111 workspace tests (V8 parity, GC stress, JIT PIC/inlining, Wasmtime AOT)
cargo nextest run --release --workspace

# Run full median benchmark comparison against Node (V8)
./benchmarks/bench_report.sh

# Run official TC39 Test262 core suite (requires shallow clone at ~/.cache/kodra/test262)
./target/release/kodra-test262
```

## License

Apache-2.0 — see [LICENSE](LICENSE).

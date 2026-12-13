# amage-kodra

**A from-scratch JavaScript engine written in Rust: 64-bit NaN-boxed arena runtime, hidden classes, inline caches, register bytecode, native Cranelift JIT, and direct JavaScript-to-WebAssembly AOT compilation.**

`amage-kodra` is built by AMAGE Systems Infrastructure (`amage-si`) as a fast, embeddable JavaScript engine engineered for both native execution and WebAssembly (`wasm32` / Wasmtime 51) serverless runtimes.

**Status:** initial v0.1 release. Passes **57/57** workspace checks (**38/38** differential V8 parity tests against Node v24.22.1 in both interpreter and Cranelift JIT modes, **10/10** WebAssembly AOT tests running natively inside `wasmtime 51.0.1`, and **9/9** core VM/JSON/Shape unit tests). Beats V8 (Node v24.22.1) on **5 of 6** execution benchmarks and cold startup (**11.7×** faster), while polymorphic 3-shape virtual dispatch (`06_shapes_polymorphic`) is our explicit next optimization target.

---

## Architecture

8-crate Rust workspace with zero circular dependencies:

| Crate | Role |
|---|---|
| `kodra-ast` | Span tracking, pre-interned `Atom(u32)` string table, ES2025 AST |
| `kodra-lexer` | Byte-scanning JS lexer (UTF-8/UTF-16 escapes, template literals, regex literals, numeric separators) |
| `kodra-parser` | Recursive-descent + Pratt parser with ASI, arrow functions, classes, destructuring, optional chaining, `async`/`await`, modules |
| `kodra-bytecode` | Fixed-width 8-byte register bytecode ISA, closure upvalues, fused compare-and-branch opcodes, static object-literal shape sites, IC slots, disassembler |
| `kodra-vm` | 8-byte NaN-boxed `Value`, cache-line-aligned 64-byte `JsObject` (6 inline property slots, zero per-object `malloc`), Hidden Classes (`ShapeTable`), monomorphic Inline Caches, dense `ArrayHeader` table, SWAR-accelerated native `JSON.parse`/`JSON.stringify`, ES2025 + Web builtins, Promise microtask queue |
| `kodra-jit` | Native x86-64/ARM64 Cranelift JIT (`0.138.1`) with SSA register allocation, unboxed `i32` fast kernels, speculative unboxed `i32`/`f64` aggregation loops with zero-side-effect interpreter deopt, direct register-passing self-recursion, 3-instruction inline IC property loads/stores, and inline dense array indexing |
| `kodra-wasm-aot` | Direct JS bytecode to WebAssembly (`.wasm`) AOT compiler (`wasm-encoder 0.264.0`) with Cooper-Harvey-Kennedy dominator tree + Ramsey structured relooper (automatic `br_table` fallback for irreducible CFGs), verified in `wasmtime 51.0.1` |
| `kodra-cli` | `kodra` CLI (`run`, `eval`, `disasm`, `--no-jit`, `--time`) |

---

## Benchmarks vs V8 (Node v24.22.1)

Measured on Arch Linux (WSL2, Intel Core Ultra 9 290HX Plus, `rustc 1.99.1`, `node v24.22.1`) via `./benchmarks/bench_report.sh`.

- **Execution benchmarks:** median of 5 alternating runs (in-script `performance.now()`, excluding warmup and startup).
- **Cold startup:** median of 15 alternating cold process spawns (wall clock).
- **Parity:** every benchmark verifies exact numeric checksum equality between V8, Kodra JIT, and Kodra Interpreter.

### Execution Benchmarks

| Benchmark | Node v24.22.1 (V8) | Kodra JIT | Kodra Interp | V8 / Kodra JIT | Interp / JIT | Parity |
|---|---:|---:|---:|---:|---:|:---:|
| `01_sum_loop` (50M integer loop) | 207.30 ms | **29.84 ms** | 619.09 ms | **6.95×** | 20.75× | OK |
| `02_fib_recursive` (`fib(36)`) | 74.29 ms | **38.91 ms** | 1133.49 ms | **1.91×** | 29.13× | OK |
| `03_sieve_primes` (primes to 200k) | 5.21 ms | **2.40 ms** | 9.64 ms | **2.17×** | 4.02× | OK |
| `04_resumo_cobranca` (20k × 25 billing records) | 3.36 ms | **1.66 ms** | 16.00 ms | **2.02×** | 9.64× | OK |
| `05_convex_json_pipeline` (200 × 30 JSON docs) | 5.54 ms | **4.42 ms** | **4.23 ms** | **1.25×** | 0.96× | OK |
| `06_shapes_polymorphic` (3-shape + virtual calls) | **2.60 ms** | 35.18 ms | 70.68 ms | 0.07× | 2.01× | OK |

### Cold Process Startup (median of 15 runs)

| Workload | Node v24.22.1 (V8) | Kodra JIT | Kodra Interp | V8 / Kodra JIT |
|---|---:|---:|---:|---:|
| `eval "1+1"` | 18.66 ms | **1.60 ms** | **1.43 ms** | **11.66×** |

### WebAssembly AOT (`kodra-wasm-aot` inside `wasmtime 51.0.1`)

| Workload | Emitted `.wasm` size | `wasmtime 51.0.1` time |
|---|---:|---:|
| `fib(30)` (raw unboxed `i32` ABI) | 95 bytes | 2.17 ms |
| `fib(30)` (NaN-boxed + auto-`i32` fast path) | 931 bytes | 2.78 ms |
| `sumLoop(1_000_000)` (exact `f64` overflow promotion) | 776 bytes | 2.88 ms |
| `gcdSum(100_000)` (100k intra-module calls) | — | 0.91 ms |
| `xorshiftBench(1_000_000)` | — | 1.30 ms |

---

## What works today

- Core ES2025 syntax and semantics: `var`/`let`/`const` hoisting & block scoping, per-iteration `for (let)` closure capture, multi-level closures/upvalues, arrows, default/rest parameters, classes with multi-level `extends`/`super()`/`super.method()`, getters/setters, object & array destructuring with lazy defaults, spread, optional chaining (`?.`, `?.[i]`, `?.()`) with full tail short-circuiting, logical assignment (`&&=`, `||=`, `??=`), `try`/`catch`/`finally` (including `return` inside `try`), labeled `break`/`continue`, `switch`, `for..in`/`for..of`, template literals, and `async`/`await` + `Promise` microtask queue.
- Core standard library & Web globals: `Object` (with ECMA-262 canonical integer-index key ordering, `groupBy`, `fromEntries`, `assign`, `create`, `is`), `Array` (direct JIT fast paths for `map`/`filter`/`reduce`/`forEach`/`find`/`findLast`/`some`/`every`, stable `sort`, `toSorted`/`toReversed`/`with`, `flat`/`flatMap`, `from`, `of`, `reduceRight`), `String` (ASCII fast paths, `padStart`/`padEnd`, `replace`/`replaceAll`, `startsWith`/`endsWith` with position, `codePointAt`/`fromCodePoint`), `Number`, full `Math`, fast SWAR `JSON.parse`/`JSON.stringify` (including `.toJSON()` and `space` indentation), insertion-ordered `Map`/`Set` (`SameValueZero` with `-0` canonicalization), `Date` (ISO-8601 parse + `toISOString` + `getUTC*`), `Error` hierarchy, `Symbol`, `RegExp` (basic), `atob`/`btoa`, `encodeURIComponent`/`decodeURIComponent`, `structuredClone`, `console`, and `performance.now()`.

## What is not implemented yet

- Polymorphic Inline Caches (PIC, 2–4 shapes) and monomorphic/polymorphic inline call dispatch (explains the `06_shapes_polymorphic` gap vs V8).
- Tracing/compacting Garbage Collector (current arena heap resets cleanly per VM instance; long-lived multi-GB sessions need mark-sweep reclamation).
- Full Test262 runner integration, full ECMA-262 `RegExp` engine (backtracking/captures), `BigInt`, `Proxy`/`Reflect`, `TypedArray`/`ArrayBuffer`/`DataView`, `Intl`, ES module graph loader, and `kodra-wasm-aot` heap/object imports for full Convex W1 guest replacement.

---

## Quick start

```bash
# Build release binary
cargo build --release --bin kodra

# Run a JS file or one-liner
./target/release/kodra eval "console.log([1,2,3].map(x => x * 10).join(','))"
./target/release/kodra run benchmarks/04_resumo_cobranca.js

# Disassemble register bytecode
./target/release/kodra disasm benchmarks/01_sum_loop.js

# Run all 57 tests (includes 38 differential V8 parity tests against Node & 10 Wasmtime AOT tests)
cargo nextest run --release --workspace

# Run full median benchmark comparison against Node (V8)
./benchmarks/bench_report.sh
```

## License

Apache-2.0 — see [LICENSE](LICENSE).

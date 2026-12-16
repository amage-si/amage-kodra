# Long-Running Steady-State Benchmarks (1s–4s)

Six realistic sustained workloads calibrated to execute for **1.5 s – 2.5 s** on **Node.js v26.15.0 LTS (V8 14.6)** and **Bun 1.4.5 (JSC)** after an explicit warmup phase — long enough for V8 Maglev/TurboFan and JSC DFG/FTL to reach 100% peak tier-up and exercise steady-state GC, hidden classes, and memory bandwidth.

## Workloads

| File | Workload | External Lib | Target Stress |
|---|---|---|---|
| `L1_json_http_service.js` | 500,000 HTTP API request/response cycles (`JSON.parse` → filter/sort/pricing → `JSON.stringify`) | None (built-in) | JSON SWAR, short-lived object allocation, steady-state GC |
| `L2_relational_join_stream.js` | 450 rounds × 60,000 orders joined against 12,000 customers & 800 products (`Map`/`Set` group-by) | None (built-in) | Hash-table lookup/insert, string keys, iteration |
| `L3_compiler_ast_walk.mjs` | 220 real ES2022 module parses (`acorn`) + AST analysis + 2,800 recursive IR tree build/clone/eval passes | `acorn@8.19.2` | Lexer/parser, deep recursion, polymorphic AST, GC pressure |
| `L4_markdown_template_render.mjs` | 1,800 batches × 16 GFM Markdown pages (`marked`) → TOC extraction + HTML page template assembly | `marked@18.4.2` | Heavy RegExp, string escaping/slicing, template concatenation |
| `L5_zod_validation_burst.mjs` | 4,800 batches × 256 SaaS event payloads (`zod` discriminated unions, regex/email, transforms, refinements) | `zod@4.6.7` | Runtime schema validation, dynamic `Function` fastpass, closures |
| `L6_crypto_jwt_verify.js` | 12,000 HMAC-SHA256 JWT + 12,000 AES-256-GCM encrypt/decrypt + 3,000 Ed25519 sign/verify cycles | None (`crypto.subtle`) | Web Crypto throughput, `Uint8Array`, `TextEncoder`, microtasks |

Run via `../bench_realworld.sh --suite long`.

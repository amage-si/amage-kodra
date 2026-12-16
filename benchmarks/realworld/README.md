# Real-World External Libraries Parity & Performance Suite

Six **100% unmodified** widely-used pure-JS/TS npm libraries bundled into self-contained standalone ES modules (zero edits to library internals, zero Node-only APIs, zero `node_modules/` committed).

## Vendored Upstream Libraries (716 KB total)

| File | npm Package | Version | License | Size | SHA-256 |
|---|---|---|---:|---:|---|
| `vendor/zod.mjs` | `zod` | `4.6.7` | MIT | 387 KB | `522da949f88cc2ba9da83244812fbdec93654baadf8e10d2e1655be8a07c10f6` |
| `vendor/acorn.mjs` | `acorn` | `8.19.2` | MIT | 119 KB | `8a070aee8e7e5e61ea0329ac277d40dda9db773827b50405d8f5ad71c07b1768` |
| `vendor/yaml.mjs` | `yaml` | `2.9.1` | ISC | 98 KB | `d67973d604d2688a47fc059c39c669714061ac9ecb42f19931ca47fd37af1bd` |
| `vendor/marked.mjs` | `marked` | `18.4.2` | MIT | 61 KB | `077d1ba0583fc969d42853177977d06dbbfd088c9686c1ad48de01db6df323b8` |
| `vendor/jose.mjs` | `jose` | `6.3.1` | MIT | 22 KB | `162bc3bd8e96ae27922f323a43f97c1d9a5559cd44e150bb499ed8992ebd135a` |
| `vendor/superjson.mjs` | `superjson` | `2.2.7` | MIT | 15 KB | `1b900078af44039255755e299f2e1702d5d82a352d7c665bd048180f6f5a0842` |

## Exact Reproducible Bundle Procedure

Each bundle in `vendor/` was generated from a clean scratch install with zero source modifications:

```bash
mkdir -p /tmp/kodra-npm-scratch && cd /tmp/kodra-npm-scratch
npm init -y
npm install zod@4.6.7 marked@18.4.2 acorn@8.19.2 superjson@2.2.7 jose@6.3.1 yaml@2.9.1
bun build entries/<lib>.js --target=browser --format=esm --minify --outfile=vendor/<lib>.mjs
```

## Workloads

- `R1_zod_schema_validation.mjs` — Nested API schemas, discriminated unions, regex/email checks, transforms, cross-field refinements, and error issue formatting.
- `R2_marked_markdown_render.mjs` — Full GFM Markdown parsing & HTML rendering (tables, task lists, nested blockquotes, fenced code, reference links, escaped punctuation).
- `R3_acorn_js_ast_parse.mjs` — Full ES2022+ JavaScript lexing & AST parsing over a multi-module synthetic codebase + recursive AST walk & token verification.
- `R4_superjson_rich_serde.mjs` — Rich JS object graph serialization & round-trip verification (`Date`, `Map`, `Set`, `BigInt`, `RegExp`, `undefined`, `NaN`, `±Infinity`, `-0`).
- `R5_jose_jwt_webcrypto.mjs` — End-to-end Web Crypto (`crypto.subtle`) JWT signing & verification (`HS256`, `EdDSA`/Ed25519 deterministic JWK + live `generateKeyPair`/`exportJWK` + tamper rejection).
- `R6_yaml_config_serde.mjs` — Multi-document YAML 1.2 parsing, anchors/aliases, block scalars, flow collections, and canonical `stringify` round-trip.

Run all parity & timing checks via `../bench_realworld.sh`.

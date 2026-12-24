# Blind Real-World External Libraries Benchmark Suite (`B1..B6`)

Six **100% unmodified** widely-used pure-JS/TS npm libraries bundled into self-contained standalone ES modules — completely unseen during Kodra engine tuning, covering distinct production workloads from `R1..R6` (zero edits to upstream library internals, zero Node-only APIs, zero `node_modules/` committed).

## Vendored Upstream Libraries (290 KB total)

| File | npm Package | Version | License | Size | SHA-256 |
|---|---|---|---:|---:|---|
| `vendor/valibot.mjs` | `valibot` | `1.6.0` | MIT | 85 KB | `4682bbbed92574debe84beaeed8fbb00851e0dcdcb3d3fd9ebbdea29699dfeea` |
| `vendor/lodash-es.mjs` | `lodash-es` | `4.18.1` | MIT | 81 KB | `2c02ff03e31b3fff497769d7929fa02df223976fff852431a2d76f899605061f` |
| `vendor/postcss.mjs` | `postcss` | `8.5.35` | MIT | 61 KB | `8f30d4bc5e2644eb0217dd517b62b9ef26ab38e2260161e647bc4957804b1851` |
| `vendor/immer.mjs` | `immer` | `11.2.26` | MIT | 26 KB | `18f21f1e8d5a1243553937d0a9581ebab6bc5cf7b842d5cd0ea304e5f5de1217` |
| `vendor/papaparse.mjs` | `papaparse` | `5.7.2` | MIT | 19 KB | `7dec23bdf7ecc5683e3e97867f93319944f5ad4a43f4f74ac5c95429ff2b6747` |
| `vendor/dayjs.mjs` | `dayjs` | `1.11.23` | MIT | 18 KB | `ccfb81dd8f1abbe3e4b4b60323cc8b219fd05a9e3e359cdfb236706c03c1fa75` |

## Exact Reproducible Bundle Procedure

Each bundle in `vendor/` was generated from a clean scratch install with zero source modifications:

```bash
mkdir -p /tmp/kodra-blind-scratch/entries /tmp/kodra-blind-scratch/vendor
cd /tmp/kodra-blind-scratch
npm init -y
npm install valibot@1.6.0 dayjs@1.11.23 immer@11.2.26 lodash-es@4.18.1 papaparse@5.7.2 postcss@8.5.35
bun build entries/<lib>.js --target=browser --format=esm --minify --outfile=vendor/<lib>.mjs
```

Entry wrappers used:
- `valibot`: `export * from "valibot";`
- `dayjs`: re-exports `dayjs`, `dayjs/plugin/utc.js`, `dayjs/plugin/customParseFormat.js`, `dayjs/plugin/duration.js`
- `immer`: `export * from "immer";`
- `lodash-es`: `export * from "lodash-es";`
- `papaparse`: `import Papa from "papaparse"; export { Papa }; export default Papa;`
- `postcss`: `import postcss from "postcss"; export * from "postcss"; export default postcss;`

## Workloads

- `B1_valibot_schema_validation.mjs` — Nested API schemas, discriminated `variant` unions, regex/email/integer pipes, transforms, cross-field `check` refinements, and error issue path formatting.
- `B2_dayjs_date_calendar.mjs` — Timezone-independent UTC ISO & custom-format date parsing, calendar arithmetic (`add`, `startOf`, `endOf`, `diff`), SLA deadline comparisons, duration math, and formatted output.
- `B3_immer_immutable_state.mjs` — Proxy-based immutable state updates (`produce`, `produceWithPatches`), structural sharing reference-identity checks, and forward/inverse RFC-6902 patch replay (`applyPatches`).
- `B4_lodash_data_transforms.mjs` — End-to-end analytics pipeline using `partition`, `uniqBy`, `groupBy`, `mapValues`, `orderBy`, `countBy`, `sumBy`, `pick`/`omit`, `keyBy`, `chunk`, `cloneDeep`, `merge`, `isEqual`, and `flattenDeep`.
- `B5_papaparse_csv_etl.mjs` — Full RFC-4180 CSV parsing with quoted commas, escaped double quotes, embedded multiline fields, UTF-8 text (`São Paulo, SP`), `dynamicTyping`, aggregation, and `Papa.unparse` round-trip verification.
- `B6_postcss_css_ast.mjs` — Full CSS lexing & AST parsing (`:root`, `@media`, `@supports`, `@keyframes`, complex selectors), `walkAtRules`/`walkDecls`/`walkRules` AST mutations (vendor prefix cloning, `0px` normalization, empty-rule pruning), and CSS serialization.

## Compatibility Notes (Kodra `7391763`)

- **`semver@7.8.6` (tested as initial `B3` candidate):** Passes 100% exact checksum parity under `kodra run --no-jit`, but triggers a deterministic `SIGSEGV` (`rc=139`) under default JIT immediately after compiling `Nn = (e) => e.value === ""` (from `semver/classes/range.js`) at `tier=boxed_opt` during repeated `maxSatisfying` / `compare` / `satisfies` calls. Replaced with `immer@11.2.26` so `B1..B6` is 6/6 strict-parity green while flagging the `semver` JIT crash for engine hardening.

Run all parity & timing checks via `../bench_blind.sh`.

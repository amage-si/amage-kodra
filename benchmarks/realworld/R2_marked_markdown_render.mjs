// Real-World Parity R2: Unmodified marked@18.4.2 Markdown -> HTML parsing & rendering (heavy RegExp + strings)
import { marked } from "./vendor/marked.mjs";

function fnv1a(str, seed = 2166136261) {
  let h = seed >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}

function makeMarkdownDoc(idx) {
  return `# Release Engineering Report #${idx}

> **Executive Summary:** Service \`kodra-edge-${idx}\` processed **${(idx + 1) * 14500}** requests with *zero* panics and ~~legacy~~ modern **Cranelift JIT** tier-up.

See the [architecture guide][arch] and live metrics at https://status.example.com/cluster/${idx}?region=sa-east-1&mode=prod.

## Key Highlights

- [x] Deterministic \`crypto.subtle\` verification (\`HS256\` & \`Ed25519\`)
- [x] Escaped punctuation \\*preserved\\* and inline \`const x = a * b + c;\`
- [ ] Rollout to *canary-${idx % 7}* with **strict** heap caps:
  1. Warm isolate pool (\`max_heap_mb = ${32 + (idx % 4) * 16}\`)
  2. Verify GFM tables & nested lists
  3. Capture p99 latency histograms

| Subsystem | Requests/s | P50 (ms) | P99 (ms) | Status |
|---|---:|---:|---:|:---:|
| Parser & AST | ${42000 + idx * 17} | 0.42 | 1.18 | **PASS** |
| RegExp Engine | ${31500 + idx * 13} | 0.71 | 2.04 | **PASS** |
| SubtleCrypto | ${18900 + idx * 11} | 0.95 | 2.61 | *OK* |

\`\`\`ts
export async function handleRequest(id: number): Promise<string> {
  const tag = \`req_\${id}_\${${idx}}\`;
  return tag.toUpperCase();
}
\`\`\`

---

> Nested note for run ${idx}:
> > Checksums must match **bit-for-bit** across Node, Bun, and Kodra.

[arch]: https://docs.example.com/kodra/v0.5/spec-${idx} "Architecture Spec ${idx}"
`;
}

const DOCS = [];
for (let i = 0; i < 24; i++) {
  DOCS.push(makeMarkdownDoc(i));
}

function runMarked(rounds) {
  let totalHtmlLen = 0;
  let totalTokens = 0;
  let hash = 2166136261;

  for (let r = 0; r < rounds; r++) {
    for (let i = 0; i < DOCS.length; i++) {
      const md = DOCS[i];
      const tokens = marked.lexer(md, { gfm: true, breaks: false });
      totalTokens += tokens.length;
      const html = marked.parser(tokens);
      totalHtmlLen += html.length;
      hash = fnv1a(html, hash);
    }
  }
  return `len=${totalHtmlLen},tok=${totalTokens},h=${hash.toString(16)}`;
}

// Warmup
runMarked(1);

const t0 = performance.now();
const checksum = runMarked(6);
const t1 = performance.now();
console.log("R2_marked_markdown_render", checksum, (t1 - t0).toFixed(2) + "ms");

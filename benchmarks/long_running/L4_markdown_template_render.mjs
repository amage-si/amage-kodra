// Long-Running Steady-State L4: Sustained Markdown -> HTML rendering & page template pipeline (unmodified marked@18.4.2)
// Calibrated for 1.5s - 3.0s steady-state execution on Node v26 (V8 TurboFan/Maglev) & Bun (JSC FTL).
import { marked } from "../realworld/vendor/marked.mjs";

function fnv1a(str, seed) {
  let h = seed >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}

function escapeHtml(s) {
  return s
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function makeDocPage(idx) {
  return {
    slug: `guide-${idx}`,
    title: `Kodra Runtime & Sandbox Architecture — Part ${idx} <v0.5>`,
    author: `eng-team-${idx % 5}`,
    tags: ["runtime", "jit", "sandbox", `shard-${idx % 4}`],
    markdown: `# Architecture Deep Dive #${idx}

> **Overview:** Isolate \`iso_${idx}\` executes untrusted TypeScript with **${32 + (idx % 4) * 16} MiB** heap cap and *sub-millisecond* cold start.

Reference links: [Engine Spec][spec] and https://docs.amage.dev/kodra/guides/${idx}?lang=en.

## Pipeline Stages

1. **Zero-copy TypeScript stripping** (< 1 ms per 1k LOC)
2. *Register bytecode* compilation with 4-way inline caches
3. ~~Legacy interpreter~~ **3-Tier Cranelift JIT** with strip-mined interrupts

- [x] Verify \`Array.prototype.sort\` deterministic parity
- [x] Audit constant-time \`crypto.subtle\` primitives
- [ ] Enable edge canary in region \`sa-east-${1 + (idx % 3)}\`

| Metric | Target | Observed #${idx} | Delta |
|---|---:|---:|---:|
| Cold Start (ms) | < 5.0 | ${(2.1 + (idx % 5) * 0.1).toFixed(1)} | **OK** |
| Throughput (req/s) | > 20k | ${24000 + idx * 113} | **+${idx % 12}%** |
| Heap Footprint (MB) | < 64 | ${18 + (idx % 15)} | *Good* |

\`\`\`js
export function route(req) {
  const id = req.headers.get("x-request-id") ?? "req_${idx}";
  return { ok: true, id, ts: 1700000000 + ${idx} };
}
\`\`\`

Escaped markers \\*stay literal\\* while **strong**, *emphasis*, and \`inline_code(${idx})\` render cleanly.

[spec]: https://docs.amage.dev/kodra/spec-${idx} "Spec ${idx}"
`,
  };
}

const PAGES = [];
for (let i = 0; i < 16; i++) {
  PAGES.push(makeDocPage(i));
}

function renderSiteBatch(rounds) {
  let totalHtmlBytes = 0;
  let totalHeadings = 0;
  let hash = 2166136261;

  for (let r = 0; r < rounds; r++) {
    for (let i = 0; i < PAGES.length; i++) {
      const page = PAGES[i];
      const tokens = marked.lexer(page.markdown, { gfm: true, breaks: false });
      const toc = [];
      for (let t = 0; t < tokens.length; t++) {
        if (tokens[t].type === "heading") {
          totalHeadings++;
          toc.push(`<li><a href="#h-${t}">${escapeHtml(tokens[t].text)}</a></li>`);
        }
      }
      const bodyHtml = marked.parser(tokens);
      const tagHtml = page.tags.map((tag) => `<span class="tag">${escapeHtml(tag)}</span>`).join("");
      const fullHtml =
        `<!doctype html><html lang="en"><head><title>${escapeHtml(page.title)}</title></head>` +
        `<body data-slug="${page.slug}" data-author="${page.author}">` +
        `<nav><ul>${toc.join("")}</ul></nav><div class="tags">${tagHtml}</div>` +
        `<main>${bodyHtml}</main></body></html>`;

      totalHtmlBytes += fullHtml.length;
      if (((r + i) & 7) === 0) {
        hash = fnv1a(fullHtml, hash);
      }
    }
  }
  return `bytes=${totalHtmlBytes},h=${totalHeadings},fnv=${hash.toString(16)}`;
}

// Warmup
renderSiteBatch(4);

const t0 = performance.now();
const checksum = renderSiteBatch(1800);
const t1 = performance.now();
console.log("L4_markdown_template_render", checksum, (t1 - t0).toFixed(2) + "ms");

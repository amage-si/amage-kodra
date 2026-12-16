// Real-World Parity R3: Unmodified acorn@8.19.2 JavaScript ES2022+ AST parser & tokenizer
import { parse, tokenizer } from "./vendor/acorn.mjs";

function fnv1a(str, seed = 2166136261) {
  let h = seed >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}

// Deterministically generate a realistic ~38 KB ES2022 module exercising classes, private fields,
// async/await, generators, destructuring, switch/case, regexes, templates, try/catch, and exports.
function buildRealisticJsSource(modulesCount) {
  const parts = [];
  parts.push(`export const ENGINE_VERSION = "0.5.0";\n`);
  for (let m = 0; m < modulesCount; m++) {
    parts.push(`
export class PipelineService_${m} {
  #cache = new Map();
  #limit = ${16 + (m % 8) * 4};
  static defaultRegion = "sa-east-${m % 3}";

  constructor(config = { retries: 3, strict: true }) {
    const { retries = 2, strict = false, ...rest } = config;
    this.retries = retries;
    this.strict = strict;
    this.extra = rest;
  }

  *streamBatches(items, size = 4) {
    for (let i = 0; i < items.length; i += size) {
      yield items.slice(i, i + size);
    }
  }

  async execute(payload, ctx) {
    const key = \`svc_${m}:\${payload?.id ?? "anon"}:\${ctx?.tenant ?? "root"}\`;
    if (this.#cache.has(key)) return this.#cache.get(key);
    let score = 0;
    try {
      for (const batch of this.streamBatches(payload.events || [], 3)) {
        for (const ev of batch) {
          switch (ev.kind) {
            case "charge":
              score += (ev.amount | 0) * ${1 + (m % 5)};
              break;
            case "refund":
              score -= Math.max(0, ev.amount ?? 0);
              break;
            case "audit":
              if (/^[a-z0-9_-]{3,24}$/i.test(ev.tag || "")) score += 7;
              break;
            default:
              score ^= (ev.code ?? 1) & 0xff;
          }
        }
      }
      const out = { ok: true, key, score, ts: ctx?.now ?? 0 };
      if (this.#cache.size < this.#limit) this.#cache.set(key, out);
      return out;
    } catch (err) {
      if (this.strict) throw err;
      return { ok: false, key, reason: String(err?.message ?? err) };
    }
  }
}
export function helper_${m}(a, b = ${m + 1}) {
  const arr = [a, b, a ^ b, (a + b) >>> 1];
  return arr.filter((x) => x > 0).reduce((acc, v) => acc + v * 3, ${m});
}
`);
  }
  return parts.join("\n");
}

const SOURCE = buildRealisticJsSource(28);

function walkAst(node, state) {
  if (!node || typeof node !== "object") return;
  if (typeof node.type === "string") {
    state.nodes++;
    state.spanSum += (node.end - node.start) | 0;
    if (node.type === "Identifier" && typeof node.name === "string") {
      state.identHash = fnv1a(node.name, state.identHash);
    }
  }
  const keys = Object.keys(node);
  for (let i = 0; i < keys.length; i++) {
    const k = keys[i];
    if (k === "type" || k === "start" || k === "end" || k === "loc") continue;
    const v = node[k];
    if (Array.isArray(v)) {
      for (let j = 0; j < v.length; j++) walkAst(v[j], state);
    } else if (v && typeof v === "object") {
      walkAst(v, state);
    }
  }
}

function runAcorn(rounds) {
  let totalNodes = 0;
  let totalSpan = 0;
  let totalTokens = 0;
  let identHash = 2166136261;

  for (let r = 0; r < rounds; r++) {
    const ast = parse(SOURCE, { ecmaVersion: 2022, sourceType: "module" });
    const state = { nodes: 0, spanSum: 0, identHash };
    walkAst(ast, state);
    totalNodes += state.nodes;
    totalSpan += state.spanSum;
    identHash = state.identHash;

    if (r === 0) {
      for (const _tok of tokenizer(SOURCE, { ecmaVersion: 2022, sourceType: "module" })) {
        totalTokens++;
      }
    }
  }
  return `src=${SOURCE.length},nodes=${totalNodes},tok=${totalTokens},span=${totalSpan},h=${identHash.toString(16)}`;
}

// Warmup
runAcorn(1);

const t0 = performance.now();
const checksum = runAcorn(6);
const t1 = performance.now();
console.log("R3_acorn_js_ast_parse", checksum, (t1 - t0).toFixed(2) + "ms");

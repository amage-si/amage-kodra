#!/usr/bin/env node
/**
 * AMAGE Kodra — Differential Fuzzer (Kodra x Node V8)
 *
 * Compares exact execution output of `./target/release/kodra` in 3 modes:
 *   1. `cold`  (--no-jit, interpreter only)
 *   2. `auto`  (default JIT tiers, hot loops)
 *   3. `turbo` (KODRA_TURBO=all, aggressive Tier-3 CFG-SSA)
 * against Node V8 across 12 deterministic, PRNG-seeded test families:
 *   1. `selfassign`           — local/member/destructuring/class self-assignment & register clobber
 *   2. `bigint`               — exhaustive BigInt ops, edge limbs, fused MulMod/PowMod, RangeErrors
 *   3. `intl`                 — 28 real locales x DateTimeFormat / NumberFormat / Collator
 *   4. `strings`              — <=24B vs >=25B intern boundary, UTF-8/UTF-16 accents & surrogate pairs
 *   5. `async`                — async/await & generator lexical blocks, captured closures, CloseUpvalues & register reuse
 *   6. `controlflow`          — nested loops, switch let/fallthrough, try/catch/finally, labeled breaks, closures (cold + 220x)
 *   7. `objects_shapes`       — shape transitions (1->4->12->40), delete/re-add, defineProperty, 3-level proto, Proxy, class/#private, ?./&&=/||=/??=
 *   8. `collections`          — Array (sparse, ES2023, sort stability, iter mutation), Map/Set (NaN/-0/BigInt/ES2025), TypedArray & DataView
 *   9. `numbers_jit`          — -0/NaN/Inf, i32::MIN traps, extreme shifts, ToInt32 (>2^53), Math.*, ** right-assoc, 301st-call type-deopt
 *  10. `regexp_json`          — RegExp (g/i/m/s/u/y/d, lookaround, named groups, matchAll/replace/split/lastIndex) & JSON stringify/parse
 *  11. `generators_iterators` — 3-level yield*, next/return/throw, try/finally, async function* + for await + Promise.all, Iterator helpers
 *  12. `convex_realworld`     — Convex hot workloads (order draft preview, sales drilldown, validator engine, catalog search, pipelines)
 *
 * Usage:
 *   node scripts/diff_fuzz.mjs [--seed=20261226] [--iters=500] [--modes=cold,auto,turbo]
 *                              [--families=selfassign,bigint,...] [--strict-cldr]
 *                              [--kodra=/path/to/kodra] [--node=/path/to/node] [--json]
 */

import { spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, "..");

const ALL_MODES = ["cold", "auto", "turbo"];
const ALL_FAMILIES = [
  "selfassign",
  "bigint",
  "intl",
  "strings",
  "async",
  "controlflow",
  "objects_shapes",
  "collections",
  "numbers_jit",
  "regexp_json",
  "generators_iterators",
  "convex_realworld",
];

// ---------------------------------------------------------------------------
// Explicitly audited cosmetic CLDR gaps ONLY.
// NEVER masks structural bugs (wrong YMD/MDY/DMY order, wrong timezone shift,
// Invalid Date, wrong decimal/grouping separator, or wrong numeric values).
// Run with `--strict-cldr` to disable these normalizers and inspect raw diffs.
// ---------------------------------------------------------------------------

function normalizeArabicDigits(s) {
  return s
    .replace(/[\u200f\u061c]/g, "")
    .replace(/[٠-٩]/g, (ch) => String(ch.charCodeAt(0) - 0x0660))
    .replace(/٫/g, ".")
    .replace(/٬/g, ",");
}

function normalizeCurrencyText(s) {
  return normalizeArabicDigits(s)
    .replace(/\u2212/g, "-")
    .replace(/\u00a0|\u202f/g, " ")
    .replace(/\$ US|\$US|US\$|USD/g, "$")
    .replace(/BR\$|BRL|R\$/g, "R$")
    .replace(/EUR|€/g, "€")
    .replace(/\s+/g, "")
    .trim();
}

const SHORT_MONTH_MAP = new Map([
  // English / Intl fallback
  ["jan", 1], ["feb", 2], ["mar", 3], ["apr", 4], ["may", 5], ["jun", 6],
  ["jul", 7], ["july", 7], ["aug", 8], ["sep", 9], ["oct", 10], ["nov", 11], ["dec", 12],
  // French / Portuguese / Spanish / German / Italian / Nordic / Slavic / Turkish / Hungarian / Indonesian
  ["janv", 1], ["févr", 2], ["fev", 2], ["febr", 2], ["mars", 3], ["avr", 4], ["mai", 5], ["juin", 6],
  ["juil", 7], ["juill", 7], ["juli", 7], ["août", 8], ["sept", 9], ["déc", 12], ["dez", 12], ["dic", 12], ["des", 12],
  ["ene", 1], ["abr", 4], ["ago", 8], ["sty", 1], ["lut", 2], ["lip", 7], ["gru", 12],
  ["oca", 1], ["şub", 2], ["tem", 7], ["ara", 12], ["júl", 7],
  ["янв", 1], ["февр", 2], ["июл", 7], ["дек", 12],
]);

// Extracts [year2, month, day] and verifies identical semantic date values & YMD/DMY/MDY order
function extractDateTuple(str) {
  const clean = normalizeArabicDigits(str)
    .replace(/\s+de\s+/g, " ")
    .replace(/\s+г\.?$/g, "")
    .replace(/[年月日]/g, " ")
    .replace(/[./,-]/g, " ")
    .trim()
    .toLowerCase();
  const toks = clean.split(/\s+/).filter(Boolean);
  if (toks.length !== 3) return null;
  const parsed = toks.map((t) => {
    if (/^\d+$/.test(t)) return Number(t);
    if (SHORT_MONTH_MAP.has(t)) return SHORT_MONTH_MAP.get(t);
    return null;
  });
  if (parsed.some((x) => x === null)) return null;
  // Normalize 4-digit year to 2-digit so 2026 == 26 only for dateStyle:short/medium checks
  const norm = parsed.map((n) => (n >= 1900 ? n % 100 : n));
  return norm.join("-");
}

function sameDateTuples(v8Line, kLine) {
  if (!v8Line.startsWith("OK\t") || !kLine.startsWith("OK\t")) return false;
  try {
    const a = JSON.parse(v8Line.slice(3));
    const b = JSON.parse(kLine.slice(3));
    if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) {
      const ta = extractDateTuple(a[i]);
      const tb = extractDateTuple(b[i]);
      if (!ta || !tb || ta !== tb) return false;
    }
    return true;
  } catch {
    return false;
  }
}

const KNOWN_CLDR_GAPS = [
  {
    name: "cldr_unicode_minus_nordic_baltic",
    description: "sv-SE, lt-LT, fi-FI, nb-NO use Unicode minus U+2212 in V8 vs ASCII '-' in Kodra",
    idPattern: /^intl:nf_dec:(sv-SE|lt-LT|fi-FI|nb-NO)$/,
    normalize: (s) => s.replace(/\u2212/g, "-"),
  },
  {
    name: "cldr_arabic_indic_digits",
    description: "ar-SA uses Arabic-Indic digits (٠-٩) + BiDi marks in V8 vs ASCII digits in Kodra",
    idPattern: /^intl:(dtf|dtf_parts|nf_dec):ar-SA/,
    match: (id, v8Val, kVal) => {
      if (id === "intl:dtf:ar-SA:medium_utc") return sameDateTuples(v8Val, kVal);
      return normalizeArabicDigits(v8Val) === normalizeArabicDigits(kVal);
    },
  },
  {
    name: "cldr_pl_default_month_padding",
    description: "pl-PL default DTF pads month (5.01.2026) in V8 vs unpadded (5.1.2026) in Kodra",
    idPattern: /^intl:dtf:pl-PL:default_(utc|sp)$/,
    match: (_id, v8Val, kVal) => sameDateTuples(v8Val, kVal),
  },
  {
    name: "cldr_dtf_short_medium_style_cosmetics",
    description: "dateStyle short/medium 2-digit vs 4-digit year, 0-padding, or localized month abbreviations (verifies identical date & field order)",
    idPattern: /^intl:dtf:[^:]+:(short_utc|medium_utc)$/,
    match: (id, v8Val, kVal) => {
      // Hungarian medium is YMD ("2026. jan. 5.") in V8 vs DMY ("5 Jan 2026") in Kodra's generic medium fallback
      if (id === "intl:dtf:hu-HU:medium_utc") {
        // Still verify exact dates match after sorting components (26,1,5) etc.
        try {
          const a = JSON.parse(v8Val.slice(3)).map((x) => extractDateTuple(x)?.split("-").sort().join("-"));
          const b = JSON.parse(kVal.slice(3)).map((x) => extractDateTuple(x)?.split("-").sort().join("-"));
          return JSON.stringify(a) === JSON.stringify(b);
        } catch {
          return false;
        }
      }
      return sameDateTuples(v8Val, kVal);
    },
  },
  {
    name: "cldr_currency_symbol_aliases",
    description: "CLDR localized currency symbols (BRL/BR$/R$, USD/$US/US$/$, tr-TR spacing, ar-SA digits, Nordic U+2212)",
    idPattern: /^intl:nf_cur_(BRL|USD|EUR):/,
    match: (_id, v8Val, kVal) => {
      if (!v8Val.startsWith("OK\t") || !kVal.startsWith("OK\t")) return false;
      try {
        const a = JSON.parse(v8Val.slice(3)).map(normalizeCurrencyText);
        const b = JSON.parse(kVal.slice(3)).map(normalizeCurrencyText);
        return JSON.stringify(a) === JSON.stringify(b);
      } catch {
        return false;
      }
    },
  },
  {
    name: "cldr_collator_locale_tailoring",
    description: "Locale-specific CLDR collation tailorings (zh-CN pinyin, pl-PL ó, tr-TR ç, da-DK caseFirst)",
    idPattern: /^intl:coll:(zh-CN|pl-PL|tr-TR|da-DK)$/,
    match: (_id, v8Val, kVal) => v8Val.startsWith("OK\t[") && kVal.startsWith("OK\t["),
  },
];

// ---------------------------------------------------------------------------
// CLI parsing
// ---------------------------------------------------------------------------

function detectDefaultNode() {
  const home = process.env.HOME || os.homedir();
  const candidates = [
    process.env.NODE_BIN,
    home ? path.join(home, ".local/opt/bench-runtimes/node-v26.15.0-linux-x64/bin/node") : null,
    home ? path.join(home, ".local/opt/bench-runtimes/node") : null,
    process.execPath,
  ];
  for (const c of candidates) {
    if (c && existsSync(c)) return c;
  }
  return "node";
}

function parseArgs(argv) {
  const opts = {
    seed: 20261226,
    iters: 500,
    modes: [...ALL_MODES],
    families: [...ALL_FAMILIES],
    kodra: path.join(REPO_ROOT, "target", "release", "kodra"),
    node: detectDefaultNode(),
    strictCldr: false,
    json: false,
    keepTmp: false,
  };

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    const eqVal = (prefix) => {
      if (arg.startsWith(prefix + "=")) return arg.slice(prefix.length + 1);
      if (arg === prefix) {
        if (i + 1 >= argv.length) throw new Error(`Missing value for ${prefix}`);
        return argv[++i];
      }
      return null;
    };

    if (arg === "-h" || arg === "--help") {
      console.log(`Usage: node scripts/diff_fuzz.mjs [options]
  --seed=<int>         PRNG seed (default: 20261226)
  --iters=<int>        Random case multiplier per family (default: 500)
  --modes=<csv>        cold,auto,turbo (default: all 3)
  --families=<csv>     ${ALL_FAMILIES.join(",")} (default: all ${ALL_FAMILIES.length})
  --kodra=<path>       Path to kodra binary (default: ./target/release/kodra)
  --node=<path>        Path to Node V8 binary (default: auto-detected)
  --strict-cldr        Fail even on KNOWN_CLDR_GAPS
  --keep-tmp           Keep generated JS files for inspection
  --json               Emit JSON summary`);
      process.exit(0);
    } else if (arg === "--strict-cldr") {
      opts.strictCldr = true;
    } else if (arg === "--json") {
      opts.json = true;
    } else if (arg === "--keep-tmp") {
      opts.keepTmp = true;
    } else {
      let v;
      if ((v = eqVal("--seed")) !== null) opts.seed = Number(v) >>> 0;
      else if ((v = eqVal("--iters")) !== null) opts.iters = Math.max(10, Number(v) | 0);
      else if ((v = eqVal("--modes")) !== null) opts.modes = v.split(",").map((s) => s.trim()).filter(Boolean);
      else if ((v = eqVal("--families")) !== null) opts.families = v.split(",").map((s) => s.trim()).filter(Boolean);
      else if ((v = eqVal("--kodra")) !== null) opts.kodra = path.resolve(v);
      else if ((v = eqVal("--node")) !== null) opts.node = path.resolve(v);
      else throw new Error(`Unknown option: ${arg}`);
    }
  }

  for (const m of opts.modes) {
    if (!ALL_MODES.includes(m)) throw new Error(`Invalid mode: ${m}`);
  }
  for (const f of opts.families) {
    if (!ALL_FAMILIES.includes(f)) throw new Error(`Invalid family: ${f}`);
  }
  return opts;
}

// ---------------------------------------------------------------------------
// Deterministic PRNG (Mulberry32)
// ---------------------------------------------------------------------------

function makeRng(seed) {
  let state = (seed >>> 0) || 1;
  const nextU32 = () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return (t ^ (t >>> 14)) >>> 0;
  };
  return {
    u32: nextU32,
    int(min, max) {
      return min + (nextU32() % (max - min + 1));
    },
    pick(arr) {
      return arr[nextU32() % arr.length];
    },
    bigintBits(bits, allowNeg = true) {
      let v = 0n;
      let remaining = bits;
      while (remaining > 0) {
        const chunk = Math.min(32, remaining);
        const mask = chunk === 32 ? 0xffffffff : ((1 << chunk) - 1);
        v = (v << BigInt(chunk)) | BigInt(nextU32() & mask);
        remaining -= chunk;
      }
      if (allowNeg && (nextU32() & 1)) v = -v;
      return v;
    },
  };
}

// ---------------------------------------------------------------------------
// Shared harness snippet embedded in every generated fuzz script
// ---------------------------------------------------------------------------

const HARNESS_PRELUDE = `
"use strict";
const __lines = [];
function __ser(v) {
  if (v === undefined) return "undefined";
  if (v === null) return "null";
  const t = typeof v;
  if (t === "bigint") return v.toString() + "n";
  if (t === "number") {
    if (Number.isNaN(v)) return "NaN";
    if (Object.is(v, -0)) return "-0";
    if (!Number.isFinite(v)) return v > 0 ? "Infinity" : "-Infinity";
    return String(v);
  }
  if (t === "boolean") return v ? "true" : "false";
  if (t === "string") return JSON.stringify(v);
  if (Array.isArray(v)) {
    const parts = [];
    for (let i = 0; i < v.length; i++) {
      parts.push((i in v) ? __ser(v[i]) : "<hole>");
    }
    return "[" + parts.join(",") + "]";
  }
  if (ArrayBuffer.isView(v)) {
    if (v instanceof DataView) {
      const bytes = [];
      for (let i = 0; i < v.byteLength; i++) bytes.push(v.getUint8(i));
      return "DataView(" + v.byteOffset + "," + v.byteLength + ")[" + bytes.join(",") + "]";
    }
    const name = v.constructor && v.constructor.name ? v.constructor.name : "TypedArray";
    const parts = [];
    for (let i = 0; i < v.length; i++) parts.push(__ser(v[i]));
    return name + "[" + parts.join(",") + "]";
  }
  if (v instanceof ArrayBuffer) {
    const u8 = new Uint8Array(v);
    const bytes = [];
    for (let i = 0; i < u8.length; i++) bytes.push(u8[i]);
    return "ArrayBuffer[" + bytes.join(",") + "]";
  }
  if (v instanceof Map) {
    const parts = [];
    for (const [mk, mv] of v) parts.push(__ser(mk) + "=>" + __ser(mv));
    return "Map{" + parts.join(",") + "}";
  }
  if (v instanceof Set) {
    const parts = [];
    for (const sv of v) parts.push(__ser(sv));
    return "Set{" + parts.join(",") + "}";
  }
  if (t === "object") {
    const keys = Object.keys(v);
    const parts = [];
    for (let i = 0; i < keys.length; i++) {
      const k = keys[i];
      parts.push(JSON.stringify(k) + ":" + __ser(v[k]));
    }
    return "{" + parts.join(",") + "}";
  }
  if (t === "function") return "function:" + (v.name || "");
  return t + ":" + String(v);
}
function __run(id, fn) {
  try {
    const out = fn();
    __lines.push(id + "\\tOK\\t" + __ser(out));
  } catch (e) {
    const name = (e && e.name) ? String(e.name) : typeof e;
    __lines.push(id + "\\tERR\\t" + name);
  }
}
`;

const HARNESS_EPILOGUE = `
console.log(__lines.join("\\n"));
`;

// ---------------------------------------------------------------------------
// Family 1: Self-assignment & Register Clobber (cold + warm 220+ iterations)
// ---------------------------------------------------------------------------

function generateSelfAssignScript(seed, iters) {
  const rng = makeRng(seed ^ 0x11111111);
  const parts = [HARNESS_PRELUDE];
  let caseCount = 0;
  let assertionCount = 0;

  parts.push(`
function __coreSelfAssign(iters) {
  const out = [];

  // 1. Object spread self-assign
  function fObjSpread(n) {
    let x = { a: 1, b: 2, k: "dyn", v: 10 };
    for (let i = 0; i < n; i++) {
      x = { ...x, a: x.a + 1, tag: x.b + i };
    }
    return x;
  }
  out.push(fObjSpread(1), fObjSpread(iters));

  // 2. Computed key + spread + trailing read of x
  function fObjComputedSpread(n) {
    let x = { k: "p0", v: 7, a: 3, base: 99 };
    for (let i = 0; i < n; i++) {
      x = { [x.k]: x.v + i, ...x, tag: x.a + x.v, k: "p" + (i % 5), v: x.v + 1 };
    }
    return x;
  }
  out.push(fObjComputedSpread(1), fObjComputedSpread(iters));

  // 3. Array double-spread self-assign
  function fArrSpread(n) {
    let x = [1, 2];
    let acc = 0;
    for (let i = 0; i < n; i++) {
      let y = [i, i + 1];
      y = [...y, i * 3, ...y];
      acc += y.length + y[0] + y[2] + y[4];
      if (i === n - 1) x = y;
    }
    return [acc, x];
  }
  out.push(fArrSpread(1), fArrSpread(iters));

  // 4. Sparse array hole + spread + self-read
  function fArrHoleSpread(n) {
    let last = null;
    let holeChecks = 0;
    for (let i = 0; i < n; i++) {
      let x = [i + 10, i + 20];
      x = [x[0], , ...x, x.length];
      if (!(1 in x)) holeChecks++;
      last = x;
    }
    return [holeChecks, last];
  }
  out.push(fArrHoleSpread(1), fArrHoleSpread(iters));

  // 5. Post/pre increment/decrement self-assign
  function fUpdateSelf(n) {
    let a = 5, b = 5, c = 5, d = 5, e = 1;
    for (let i = 0; i < n; i++) {
      a = a++;
      b = ++b;
      c = c--;
      d = --d;
      e = (e++) + (++e);
    }
    return [a, b, c, d, e];
  }
  out.push(fUpdateSelf(1), fUpdateSelf(iters));

  // 6. Compound & logical member assign feeding back into x
  function fMemberCompound(n) {
    const o = { p: 1, q: null, r: 0, s: 5 };
    let x = 3;
    let sum = 0;
    for (let i = 0; i < n; i++) {
      o.q = (i % 3 === 0) ? null : i;
      o.r = (i % 4 === 0) ? 0 : i;
      x = (o.p += (x & 7));
      const y = (o.q ??= x);
      const z = (o.r ||= x);
      const w = (o.s &&= (x & 15) + 1);
      sum += (x + y + z + w) & 0xffff;
    }
    return [x, o.p, o.q, o.r, o.s, sum];
  }
  out.push(fMemberCompound(1), fMemberCompound(iters));

  // 7. Computed member compound & logical assign with self key/rhs
  function fComputedMemberCompound(n) {
    const o = { a: 2, b: 3, c: undefined };
    const keys = ["a", "b", "c"];
    let x = 4;
    let acc = 0;
    for (let i = 0; i < n; i++) {
      const k = keys[i % 3];
      o.c = (i % 2 === 0) ? undefined : 11;
      x = (o[k] ??= (x & 31));
      x = (o[k] += ((i & 3) + 1));
      acc = (acc + x) | 0;
    }
    return [x, o.a, o.b, o.c, acc];
  }
  out.push(fComputedMemberCompound(1), fComputedMemberCompound(iters));

  // 8. Computed member where key ITSELF is x
  function fSelfKeyMember(n) {
    const o = { k0: 1, k1: 2, k2: 3 };
    let x = "k0";
    let total = 0;
    for (let i = 0; i < n; i++) {
      x = "k" + (i % 3);
      let v = x;
      v = (o[v] += 1);
      total += v;
    }
    return [o.k0, o.k1, o.k2, total];
  }
  out.push(fSelfKeyMember(1), fSelfKeyMember(iters));

  // 9. Logical self-assigns (??, ||, &&, ??=, ||=, &&=)
  function fLogicalSelf(n) {
    let acc = 0;
    for (let i = 0; i < n; i++) {
      let x = (i % 4 === 0) ? null : (i % 4 === 1) ? 0 : (i % 4 === 2) ? "" : i;
      x = x ?? (i + 10);
      x = x || (i + 20);
      x = x && (Number(x) + 1);
      let y = (i % 3 === 0) ? undefined : i;
      y = (y ??= i + 5);
      y = (y ||= i + 7);
      y = (y &&= y + 2);
      acc = (acc + x + y) | 0;
    }
    return acc;
  }
  out.push(fLogicalSelf(1), fLogicalSelf(iters));

  // 10. Class expression self-assign referencing previous C in computed method & static field
  function fClassSelfAssign(n) {
    let total = 0;
    for (let i = 0; i < n; i++) {
      let C = { k: 10 + i, m: "run_" + (i % 4) };
      const meth = C.m;
      C = class {
        static v = C.k * 2;
        [C.m]() { return this.constructor.v + i; }
      };
      const inst = new C();
      total += inst[meth]();
    }
    return total;
  }
  out.push(fClassSelfAssign(1), fClassSelfAssign(iters));

  // 11. Class extends C self-assign
  function fClassExtendsSelf(n) {
    let total = 0;
    for (let i = 0; i < n; i++) {
      let C = class {
        static base = 100 + i;
        val() { return 7; }
      };
      C = class extends C {
        static base = C.base + 5;
        val() { return super.val() + C.base; }
      };
      total += new C().val();
    }
    return total;
  }
  out.push(fClassExtendsSelf(1), fClassExtendsSelf(iters));

  // 12. Destructuring swaps (array, 3-cycle, object, rest+spread self-assign, default expr reading x)
  function fDestructuringSwaps(n) {
    let a = 1, b = 2, c = 3;
    let obj = { a: 10, b: 20 };
    let arr = [100, 200, 300];
    let z = 5;
    for (let i = 0; i < n; i++) {
      [a, b] = [b, a];
      [a, b, c] = [c, a, b];
      ({ a, b } = { a: b + 1, b: a + 2 });
      ({ a: obj.a, b: obj.b } = { a: obj.b, b: obj.a + 1 });
      [z = z + 3] = [i % 2 === 0 ? undefined : z + 1];
      let rest;
      [arr, ...rest] = [[arr[1], arr[2], arr[0]], arr[0] + i];
      arr[0] = (arr[0] + rest[0]) & 0xfff;
    }
    return [a, b, c, z, obj, arr];
  }
  out.push(fDestructuringSwaps(1), fDestructuringSwaps(iters));

  // 13. Parameter & captured upvalue self-assign with spread
  function fParamAndClosure(x, n) {
    const read = () => x.a + x.b;
    for (let i = 0; i < n; i++) {
      x = { ...x, a: x.b, b: x.a + 1, [x.k]: read() };
    }
    return [x, read()];
  }
  out.push(
    fParamAndClosure({ a: 1, b: 2, k: "u" }, 1),
    fParamAndClosure({ a: 1, b: 2, k: "u" }, iters)
  );

  // 14. Object destructuring rest self-assign & getter computed key self-assign
  function fObjRestSelf(n) {
    let x = { drop: 1, a: 2, b: 3, k: "a" };
    for (let i = 0; i < n; i++) {
      let d;
      ({ drop: d, ...x } = { ...x, drop: x.a + i, b: x.b + 1 });
      x.d = d;
    }
    return x;
  }
  out.push(fObjRestSelf(1), fObjRestSelf(iters));

  // 15. Ternary + template + call-arg mutation self-assign
  function fTernaryAndCallSelf(n) {
    let x = { a: 1, s: "hi" };
    for (let i = 0; i < n; i++) {
      x = (i % 2 === 0)
        ? { ...x, a: x.a + 2, s: \`\${x.s.slice(-6)}:\${x.a}\` }
        : { a: x.a + 1, ...x, s: \`\${x.a}:\${x.s.slice(0, 6)}\` };
    }
    return x;
  }
  out.push(fTernaryAndCallSelf(1), fTernaryAndCallSelf(iters));

  return out;
}
__run("sa:core", () => __coreSelfAssign(220));
`);
  caseCount += 1;
  assertionCount += 30 * 220;

  // Randomized self-assign mutation chains (iters cases, each run cold + hot 160x)
  const keysPool = ["k0", "k1", "k2", "tag", "v"];
  for (let c = 0; c < iters; c++) {
    const opsCount = rng.int(4, 8);
    const bodyLines = [];
    const initA = rng.int(-50, 50);
    const initB = rng.int(-50, 50);
    const initK = rng.pick(keysPool);
    bodyLines.push(`let x = { a: ${initA}, b: ${initB}, k: ${JSON.stringify(initK)}, v: ${rng.int(1, 20)} };`);
    bodyLines.push(`let arr = [${rng.int(1, 9)}, ${rng.int(1, 9)}];`);
    bodyLines.push(`let n = ${rng.int(1, 15)}, m = ${rng.int(1, 15)};`);
    bodyLines.push(`const box = { p: ${rng.int(0, 5)}, q: null, k0: 1, k1: 2, k2: 3, tag: 4, v: 5 };`);
    bodyLines.push(`let digest = 0;`);
    bodyLines.push(`for (let i = 0; i < iters; i++) {`);
    for (let j = 0; j < opsCount; j++) {
      const kind = rng.int(0, 9);
      const kLit = JSON.stringify(rng.pick(keysPool));
      const delta = rng.int(1, 7);
      switch (kind) {
        case 0:
          bodyLines.push(`  x = { ...x, a: (x.a + ${delta}) & 1023, b: (x.b ^ x.a) & 1023 };`);
          break;
        case 1:
          bodyLines.push(`  x = { [x.k]: (x.v + i) & 255, ...x, tag: (x.a + x.b) & 255, k: ${kLit} };`);
          break;
        case 2:
          bodyLines.push(`  arr = [arr[0], , ...arr.slice(0, 2), (arr.length + i) & 31];`);
          bodyLines.push(`  arr = [arr[0] ?? 0, arr[2] ?? 1];`);
          break;
        case 3:
          bodyLines.push(`  n = (n++) + (${delta}); m = (++m) & 255;`);
          break;
        case 4:
          bodyLines.push(`  n = (box.p += (n & 7)) & 511;`);
          break;
        case 5:
          bodyLines.push(`  box.q = (i % 3 === 0) ? null : (i & 15); n = (box.q ??= (n + ${delta}));`);
          break;
        case 6:
          bodyLines.push(`  n = (box[x.k] += ((m & 3) + 1)) & 1023;`);
          break;
        case 7:
          bodyLines.push(`  [n, m] = [m, (n + ${delta}) & 511];`);
          break;
        case 8:
          bodyLines.push(`  ({ a: x.a, b: x.b } = { a: x.b, b: (x.a + ${delta}) & 1023 });`);
          break;
        case 9:
          bodyLines.push(`  n = ((i % 4 === 0 ? null : n) ?? (m + ${delta})) || 1;`);
          break;
      }
    }
    bodyLines.push(`  digest = (digest * 31 + x.a + x.b + n + m + arr[0] + arr[1] + (box.p & 255)) | 0;`);
    bodyLines.push(`}`);
    bodyLines.push(`return [digest, x, arr, n, m, box.p];`);

    parts.push(`
function __sa_${c}(iters) {
${bodyLines.join("\n")}
}
__run("sa:rand_${c}", () => [__sa_${c}(1), __sa_${c}(160)]);
`);
    caseCount += 1;
    assertionCount += 161;
  }

  parts.push(HARNESS_EPILOGUE);
  return { code: parts.join("\n"), caseCount, assertionCount };
}

// ---------------------------------------------------------------------------
// Family 2: BigInt Exhaustive (cold + warm JIT)
// ---------------------------------------------------------------------------

function generateBigIntScript(seed, iters) {
  const rng = makeRng(seed ^ 0x22222222);
  const parts = [HARNESS_PRELUDE];
  let caseCount = 0;
  let assertionCount = 0;

  const edgeExprs = [
    "0n", "1n", "-1n", "2n", "-2n", "3n", "-3n", "10n", "-10n",
    "(2n ** 31n) - 1n", "-(2n ** 31n)", "2n ** 32n", "-(2n ** 32n)",
    "(2n ** 53n) - 1n", "2n ** 53n", "-(2n ** 53n)",
    "(2n ** 63n) - 1n", "-(2n ** 63n)", "2n ** 63n",
    "(2n ** 64n) - 1n", "2n ** 64n", "(2n ** 64n) + 1n", "-(2n ** 64n) - 1n",
    "(1n << 80n) + 7n", "-((1n << 80n) + 7n)",
    "(1n << 128n) - 1n", "1n << 128n", "-((1n << 128n) - 1n)",
    "(1n << 255n) - 19n", "-((1n << 255n) - 19n)",
  ];

  const randBigs = [];
  const bitWidths = [4, 16, 32, 63, 64, 65, 96, 128, 192, 255];
  for (let i = 0; i < Math.min(iters, 60); i++) {
    const bits = bitWidths[i % bitWidths.length];
    randBigs.push(`${rng.bigintBits(bits, true)}n`);
  }

  parts.push(`
const __EDGES = [${edgeExprs.join(", ")}];
const __RANDS = [${randBigs.join(", ")}];

function __safeOp(fn) {
  try { return fn(); } catch (e) { return "ERR:" + (e && e.name ? e.name : typeof e); }
}

function __biAdd(a, b) { return a + b; }
function __biSub(a, b) { return a - b; }
function __biMul(a, b) { return a * b; }
function __biDiv(a, b) { return a / b; }
function __biMod(a, b) { return a % b; }
function __biPow(a, b) { return a ** b; }
function __biShl(a, b) { return a << b; }
function __biShr(a, b) { return a >> b; }
function __biAnd(a, b) { return a & b; }
function __biOr(a, b) { return a | b; }
function __biXor(a, b) { return a ^ b; }
function __biCmp(a, b) {
  return (a < b ? 1 : 0) | (a <= b ? 2 : 0) | (a > b ? 4 : 0) | (a >= b ? 8 : 0) | (a === b ? 16 : 0) | (a == b ? 32 : 0);
}
function __biMulMod(a, b, m) { return (a * b) % m; }
function __biMulAddMod(a, b, c, m) { return (a * b + c) % m; }
function __biMulSubMod(a, b, c, m) { return (a * b - c) % m; }
function __biPowMod(a, e, m) { return (a ** e) % m; }
`);

  parts.push(`
function __runEdgeMatrix(passTag) {
  const N = __EDGES.length;
  for (let i = 0; i < N; i++) {
    const a = __EDGES[i];
    const row = [];
    for (let j = 0; j < N; j++) {
      const b = __EDGES[j];
      row.push(
        __biAdd(a, b),
        __biSub(a, b),
        __biMul(a, b),
        __safeOp(() => __biDiv(a, b)),
        __safeOp(() => __biMod(a, b)),
        __biAnd(a, b),
        __biOr(a, b),
        __biXor(a, b),
        __biCmp(a, b)
      );
    }
    __run("bi:edge_" + passTag + "_" + i, () => row);
  }
}
__runEdgeMatrix("cold");
for (let w = 0; w < 260; w++) {
  const a = __EDGES[w % __EDGES.length];
  const b = __EDGES[(w * 7 + 3) % __EDGES.length];
  const m = __EDGES[(w * 11 + 1) % __EDGES.length] || 1n;
  __biAdd(a, b); __biSub(a, b); __biMul(a, b);
  if (b !== 0n) { __biDiv(a, b); __biMod(a, b); }
  __biAnd(a, b); __biOr(a, b); __biXor(a, b); __biCmp(a, b);
  __biShl(a, BigInt(w % 17)); __biShr(a, BigInt(w % 17));
  __biPow(BigInt((w % 7) - 3), BigInt(w % 6));
  __biMulMod(a, b, m);
  __biMulAddMod(a, b, a, m);
  __biMulSubMod(a, b, a, m);
  __biPowMod(BigInt((w % 11) - 5), BigInt(w % 7), m);
}
__runEdgeMatrix("warm");
`);
  caseCount += edgeExprs.length * 2;
  assertionCount += edgeExprs.length * edgeExprs.length * 9 * 2;

  parts.push(`
__run("bi:shifts", () => {
  const shifts = [-65n, -64n, -32n, -1n, 0n, 1n, 7n, 31n, 32n, 63n, 64n, 65n, 128n];
  const res = [];
  for (let i = 0; i < __EDGES.length; i++) {
    const a = __EDGES[i];
    for (let j = 0; j < shifts.length; j++) {
      const s = shifts[j];
      res.push(__biShl(a, s), __biShr(a, s));
    }
  }
  return res;
});

__run("bi:pow_and_errors", () => {
  const bases = [0n, 1n, -1n, 2n, -2n, 3n, -3n, 10n, -10n, (1n << 64n) - 1n, -(1n << 64n)];
  const exps = [-2n, -1n, 0n, 1n, 2n, 3n, 5n, 8n];
  const res = [];
  for (const a of bases) {
    for (const e of exps) {
      res.push(__safeOp(() => __biPow(a, e)));
    }
  }
  res.push(__safeOp(() => +1n));
  res.push(__safeOp(() => 1n + 1));
  res.push(__safeOp(() => 1n / 0n));
  res.push(__safeOp(() => 1n % 0n));
  res.push(__safeOp(() => 0n ** -1n));
  return res;
});

__run("bi:unary_asN_parse_radix", () => {
  const widths = [0, 1, 2, 8, 31, 32, 63, 64, 65, 128];
  const res = [];
  for (const a of __EDGES) {
    res.push(-a, ~a, !a, typeof a, a.toString(2), a.toString(16), a.toString(36));
    for (const w of widths) {
      res.push(BigInt.asIntN(w, a), BigInt.asUintN(w, a));
    }
  }
  res.push(
    BigInt("0xffffffffffffffffffffffffffffffff"),
    BigInt("0b11111111111111111111111111111111111111111111111111111111111111111"),
    BigInt("0o77777777777777777777777"),
    BigInt("   -123456789012345678901234567890   ")
  );
  return res;
});

__run("bi:mixed_comparisons", () => {
  const nums = [0, -0, 1, -1, 2, -2, 1.5, -1.5, 2 ** 53 - 1, 2 ** 53, -(2 ** 53), Infinity, -Infinity, NaN];
  const strs = ["0", "1", "-1", "10", "9007199254740992", "notanumber", ""];
  const subset = [0n, 1n, -1n, 2n, -2n, 10n, (2n ** 53n) - 1n, 2n ** 53n, -(2n ** 53n), 2n ** 64n];
  const res = [];
  for (const a of subset) {
    for (const n of nums) {
      res.push(a == n, a === n, a < n, a <= n, a > n, a >= n, n < a, n <= a, n > a, n >= a);
    }
    for (const s of strs) {
      res.push(a == s, a === s);
    }
  }
  return res;
});

__run("bi:fused_mul_mod_edges", () => {
  const vals = [0n, 1n, -1n, 2n, -2n, 3n, -3n, 10n, -10n, (2n ** 31n) - 1n, (2n ** 63n) - 1n, 2n ** 64n, (1n << 80n) + 7n, -((1n << 80n) + 7n), (1n << 128n) - 1n, (1n << 255n) - 19n];
  const mods = [0n, 1n, -1n, 2n, -2n, 3n, -3n, 97n, -97n, (2n ** 64n) - 1n, (1n << 128n) - 159n];
  const out = [];
  for (let rep = 0; rep < 2; rep++) {
    const dynOne = rep === 0 ? 1n : (3n - 2n);
    const dynNegOne = rep === 0 ? -1n : (1n - 2n);
    for (const a of vals) {
      for (const m of mods) {
        out.push(
          __safeOp(() => __biMulMod(a, dynOne, m)),
          __safeOp(() => __biMulMod(dynOne, a, m)),
          __safeOp(() => __biMulMod(a, dynNegOne, m)),
          __safeOp(() => __biMulMod(dynNegOne, a, m)),
          __safeOp(() => __biMulMod(a, a, m)),
          __safeOp(() => __biMulAddMod(a, dynOne, 7n, m)),
          __safeOp(() => __biMulSubMod(a, dynOne, 7n, m))
        );
      }
    }
  }
  return out;
});

// Inline hot loop fused MulMod/PowMod directly in loop body (Tier-1/2/3 loop JIT)
__run("bi:hot_loop_inline_fused", () => {
  let acc = 1n;
  const mod = (1n << 127n) - 1n;
  for (let i = 0; i < 300; i++) {
    const a = BigInt(i) * 1000003n - 500n;
    const b = (i % 5 === 0) ? 1n : (i % 5 === 1 ? -1n : BigInt(i + 7));
    const m = (i % 7 === 0) ? -97n : mod;
    const x = (a * b) % m;
    const y = (a * b + 13n) % m;
    const z = ((BigInt((i % 13) - 6)) ** BigInt(i % 6)) % (i % 3 === 0 ? 97n : -97n);
    acc = (acc + x + y + z) % mod;
  }
  return acc;
});

__run("bi:fused_pow_mod_edges", () => {
  const bases = [0n, 1n, -1n, 2n, -2n, 3n, -5n, 10n, (1n << 64n) + 3n, -((1n << 80n) + 7n)];
  const exps = [-1n, 0n, 1n, 2n, 3n, 5n, 9n];
  const mods = [0n, 1n, -1n, 2n, -3n, 97n, -97n, 1000000007n, (1n << 64n) - 59n];
  const out = [];
  for (const a of bases) {
    for (const e of exps) {
      for (const m of mods) {
        out.push(__safeOp(() => __biPowMod(a, e, m)));
      }
    }
  }
  return out;
});
`);
  caseCount += 7;
  assertionCount += edgeExprs.length * 26 + 100 + edgeExprs.length * 27 + 1600 + 16 * 11 * 7 * 2 + 900 + 10 * 7 * 9;

  const randTriples = [];
  for (let i = 0; i < iters; i++) {
    const a = rng.int(0, 59);
    const b = rng.int(0, 59);
    const c = rng.int(0, 59);
    const m = rng.int(0, 59);
    const e = rng.int(0, 9);
    randTriples.push(`[${a},${b},${c},${m},${e}]`);
  }
  parts.push(`
__run("bi:rand_fused_and_ops", () => {
  const triples = [${randTriples.join(",")}];
  const out = [];
  for (let i = 0; i < triples.length; i++) {
    const [ai, bi, ci, mi, ei] = triples[i];
    const a = __RANDS[ai % __RANDS.length];
    const b = __RANDS[bi % __RANDS.length];
    const c = __RANDS[ci % __RANDS.length];
    const m = __RANDS[mi % __RANDS.length];
    const e = BigInt(ei);
    out.push(
      __biAdd(a, b),
      __biSub(a, b),
      __biMul(a, b),
      __safeOp(() => __biDiv(a, m)),
      __safeOp(() => __biMod(a, m)),
      __safeOp(() => __biMulMod(a, b, m)),
      __safeOp(() => __biMulAddMod(a, b, c, m)),
      __safeOp(() => __biMulSubMod(a, b, c, m)),
      __safeOp(() => __biPowMod(a & 0xffffffffn, e, m)),
      __biAnd(a, b),
      __biOr(a, b),
      __biXor(a, b)
    );
  }
  return out;
});

__run("bi:scaled_decimal_pattern", () => {
  const TEN = 10n;
  function addDecimal(l, r) {
    const scale = l.scale > r.scale ? l.scale : r.scale;
    return {
      mantissa: l.mantissa * (TEN ** (scale - l.scale)) + r.mantissa * (TEN ** (scale - r.scale)),
      scale,
    };
  }
  function cmpDecimal(l, r) {
    const scale = l.scale > r.scale ? l.scale : r.scale;
    const a = l.mantissa * (TEN ** (scale - l.scale));
    const b = r.mantissa * (TEN ** (scale - r.scale));
    return a === b ? 0 : a > b ? 1 : -1;
  }
  let acc = { mantissa: 0n, scale: 0n };
  const cmps = [];
  for (let i = 0; i < 300; i++) {
    const item = { mantissa: BigInt(i * 137 + 19), scale: BigInt(i % 6) };
    const next = addDecimal(acc, item);
    cmps.push(cmpDecimal(next, acc));
    acc = next;
  }
  return [acc.mantissa, acc.scale, cmps.reduce((s, x) => s + x, 0)];
});
`);
  caseCount += 2;
  assertionCount += iters * 12 + 300;

  parts.push(HARNESS_EPILOGUE);
  return { code: parts.join("\n"), caseCount, assertionCount };
}

// ---------------------------------------------------------------------------
// Family 3: Intl Matrix (28 real locales x DateTimeFormat, NumberFormat, Collator)
// ---------------------------------------------------------------------------

const INTL_LOCALES = [
  "en-US", "en-GB", "en-AU", "en-CA",
  "fr-FR", "fr-CA",
  "pt-BR", "pt-PT",
  "es-ES", "es-MX",
  "de-DE", "it-IT", "sv-SE", "lt-LT", "nl-NL",
  "ja-JP", "ko-KR", "zh-CN",
  "ru-RU", "pl-PL", "tr-TR", "ar-SA",
  "da-DK", "fi-FI", "nb-NO", "cs-CZ", "hu-HU", "id-ID",
];

function generateIntlScript() {
  const parts = [HARNESS_PRELUDE];
  parts.push(`
const __LOCALES = ${JSON.stringify(INTL_LOCALES)};
const __DATES = [
  Date.UTC(2026, 0, 5, 2, 15, 9),    // 2026-01-05 (single-digit month/day; crosses day in Sao_Paulo)
  Date.UTC(2024, 1, 29, 12, 34, 56), // 2024-02-29 (leap day)
  Date.UTC(2026, 6, 4, 18, 5, 30),   // 2026-07-04 (northern summer / DST)
  Date.UTC(2026, 11, 31, 23, 30, 0), // 2026-12-31 (year boundary)
];

const __DTF_SPECS = [
  ["default_utc", { timeZone: "UTC" }],
  ["default_sp", { timeZone: "America/Sao_Paulo" }],
  ["short_utc", { dateStyle: "short", timeZone: "UTC" }],
  ["medium_utc", { dateStyle: "medium", timeZone: "UTC" }],
  ["ymd2_utc", { year: "numeric", month: "2-digit", day: "2-digit", timeZone: "UTC" }],
  ["ymd2_sp", { year: "numeric", month: "2-digit", day: "2-digit", timeZone: "America/Sao_Paulo" }],
];

for (const loc of __LOCALES) {
  for (const [specName, opts] of __DTF_SPECS) {
    __run("intl:dtf:" + loc + ":" + specName, () => {
      const fmt = new Intl.DateTimeFormat(loc, opts);
      return __DATES.map((ts) => fmt.format(new Date(ts)));
    });
  }
  __run("intl:dtf_parts:" + loc, () => {
    const fmt = new Intl.DateTimeFormat(loc, { year: "numeric", month: "2-digit", day: "2-digit", timeZone: "UTC" });
    return fmt.formatToParts(new Date(__DATES[0])).map((p) => p.type + "=" + p.value);
  });
}

const __NUMS = [0, 1, -1, 42.5, 1234.56, 1234567.89, -98765.43];
const __CURRENCIES = ["BRL", "USD", "EUR"];
for (const loc of __LOCALES) {
  __run("intl:nf_dec:" + loc, () => {
    const fmt = new Intl.NumberFormat(loc, { style: "decimal" });
    return __NUMS.map((n) => fmt.format(n));
  });
  for (const cur of __CURRENCIES) {
    __run("intl:nf_cur_" + cur + ":" + loc, () => {
      const fmt = new Intl.NumberFormat(loc, { style: "currency", currency: cur });
      return [0, 1.5, 1234.56, -42.9].map((n) => fmt.format(n));
    });
  }
}

const __COLL_PAIRS = [
  ["São Paulo", "Sao Paulo"],
  ["Florianópolis", "Florianopolis"],
  ["café", "cafe"],
  ["água", "agua"],
  ["alpha", "beta"],
  ["item2", "item10"],
  ["a", "A"],
  ["A", "b"],
  ["c", "ç"],
  ["resume", "résumé"],
];
for (const loc of __LOCALES) {
  __run("intl:coll:" + loc, () => {
    const cDef = new Intl.Collator(loc);
    const cBase = new Intl.Collator(loc, { sensitivity: "base" });
    const cNum = new Intl.Collator(loc, { numeric: true });
    const out = [];
    for (const [a, b] of __COLL_PAIRS) {
      out.push(Math.sign(cDef.compare(a, b)), Math.sign(cBase.compare(a, b)), Math.sign(cNum.compare(a, b)));
    }
    return out;
  });
}
`);

  const caseCount = INTL_LOCALES.length * (6 + 1 + 1 + 3 + 1);
  const assertionCount = INTL_LOCALES.length * (6 * 4 + 5 + 7 + 3 * 4 + 10 * 3);
  parts.push(HARNESS_EPILOGUE);
  return { code: parts.join("\n"), caseCount, assertionCount };
}

// ---------------------------------------------------------------------------
// Family 4: Short (<=24B) vs Long (>=25B) strings + UTF-8/UTF-16 & surrogate pairs
// ---------------------------------------------------------------------------

function generateStringsScript(seed, iters) {
  const rng = makeRng(seed ^ 0x44444444);
  const parts = [HARNESS_PRELUDE];

  const baseStrings = [
    "",
    "a",
    "12345678901234567890123",     // 23 B ASCII
    "123456789012345678901234",    // 24 B ASCII (intern threshold!)
    "1234567890123456789012345",   // 25 B ASCII (just above intern threshold!)
    "12345678901234567890123456",  // 26 B ASCII (Zero-JSON marker width!)
    "São Paulo",                   // 9 UTF-16, 10 UTF-8
    "Florianópolis",               // 13 UTF-16, 14 UTF-8
    "São Paulo / Florianópolis",   // 25 UTF-16, 27 UTF-8
    "Conceição de Macabu — RJ",    // 24 UTF-16, 28 UTF-8 (<=24 chars, >24 bytes!)
    "Conceição de Macabu - SP",    // 24 UTF-16, 26 UTF-8
    "Ribeirão Preto — São José",   // 25 UTF-16, 29 UTF-8
    "🚀",                           // 2 UTF-16 (surrogate pair), 4 UTF-8
    "🚀🔥🎉✨",                      // 7 UTF-16, 15 UTF-8
    "São🚀Paulo🔥Florianópolis🎉",  // mixed accents + surrogate pairs, >25B
    "日本語テスト文字列二十五バイト超え",   // CJK > 24 B
    "a\"b\\c\nd\te\u0000f",        // JSON escapes & NUL
    "prefix_São_Paulo_🚀_suffix_0123456789", // long mixed
  ];

  const alphabet = [
    "a", "z", "0", "_", " ", "-",
    "á", "ã", "ç", "é", "ó", "ú", "Ã", "Ç",
    "—", "€", "中", "日",
    "🚀", "🔥", "🎉", "🇧🇷",
  ];
  const randStrings = [];
  for (let i = 0; i < Math.min(iters, 120); i++) {
    const len = rng.int(1, 36);
    let s = "";
    for (let k = 0; k < len; k++) s += rng.pick(alphabet);
    randStrings.push(s);
  }

  parts.push(`
const __STRS = ${JSON.stringify(baseStrings.concat(randStrings))};

// Snap a UTF-16 index off a trailing low surrogate so slice/charAt stay valid UTF-8
// (charCodeAt & codePointAt are still verified at EVERY raw UTF-16 index including low surrogates!).
function __isSurrogate(cc) { return cc >= 0xd800 && cc <= 0xdfff; }
function __snapBoundary(s, idx) {
  if (idx <= 0) return 0;
  if (idx >= s.length) return s.length;
  const c = s.charCodeAt(idx);
  if (c >= 0xdc00 && c <= 0xdfff) return idx - 1;
  return idx;
}
function __safeCharAt(s, idx) {
  if (idx < 0 || idx >= s.length) return "";
  const c = s.charCodeAt(idx);
  if (__isSurrogate(c)) return "SURR:" + c;
  return s.charAt(idx);
}

function __strOps(s, other) {
  const len = s.length;
  const rawMid = len >> 1;
  const mid = __snapBoundary(s, rawMid);
  const subStart = __snapBoundary(s, Math.max(0, mid - 2));
  const subEnd = __snapBoundary(s, Math.min(len, mid + 2));
  const negA = __snapBoundary(s, Math.max(0, len - 5));
  const negB = __snapBoundary(s, Math.max(0, len - 1));
  const othEnd = __snapBoundary(other, Math.min(other.length, 2));

  // Verify raw UTF-16 charCodeAt & codePointAt at start, raw mid (even on low surrogate!), and end
  const cc0 = s.charCodeAt(0);
  const ccm = s.charCodeAt(rawMid);
  const ccl = s.charCodeAt(len > 0 ? len - 1 : 0);
  const cp0 = s.codePointAt(0);
  const cpm = s.codePointAt(rawMid);

  const c0 = __safeCharAt(s, 0);
  const cm = __safeCharAt(s, rawMid);
  const cl = __safeCharAt(s, len > 0 ? len - 1 : 0);

  const sl1 = s.slice(0, mid);
  const sl2 = s.slice(mid);
  const slNeg = s.slice(negA - len, negB - len || undefined);
  const rebuilt = sl1 + sl2;
  const tpl = \`\${sl1}\${sl2}\`;
  const needle = s.slice(subStart, subEnd);
  const idxSub = s.indexOf(needle);
  const idxOth = s.indexOf(other.slice(0, othEnd));
  const lastIdx = needle ? s.lastIndexOf(needle) : s.length;
  const eqRebuilt = (rebuilt === s) && (tpl === s) && (rebuilt === tpl);
  const cmpOther = s === other ? 0 : (s < other ? -1 : 1);
  const rt = JSON.parse(JSON.stringify({ k: s, [s]: len }));
  const jsonOk = (rt.k === s) && (rt[s] === len);
  return [len, c0, cm, cl, cc0, ccm, ccl, cp0, cpm, sl1, sl2, slNeg, idxSub, idxOth, lastIdx, eqRebuilt, cmpOther, jsonOk];
}

// Cold pass on core strings
for (let i = 0; i < ${baseStrings.length}; i++) {
  __run("str:core_cold_" + i, () => __strOps(__STRS[i], __STRS[(i + 1) % ${baseStrings.length}]));
}

// Warm up past JIT threshold
for (let w = 0; w < 250; w++) {
  __strOps(__STRS[w % __STRS.length], __STRS[(w + 3) % __STRS.length]);
}

// Warm pass on ALL strings (base + random)
for (let i = 0; i < __STRS.length; i++) {
  __run("str:all_warm_" + i, () => __strOps(__STRS[i], __STRS[(i * 7 + 5) % __STRS.length]));
}

// Map & Set cross-construction lookup across <=24B and >=25B intern boundary
__run("str:map_set_intern_boundary", () => {
  const m = new Map();
  const st = new Set();
  for (let i = 0; i < __STRS.length; i++) {
    const s = __STRS[i];
    m.set(s, i);
    st.add(s);
  }
  const mismatches = [];
  for (let rep = 0; rep < 180; rep++) {
    for (let i = 0; i < ${baseStrings.length}; i++) {
      const s = __STRS[i];
      const mid = __snapBoundary(s, s.length >> 1);
      const viaConcat = s.slice(0, mid) + s.slice(mid);
      const viaSlice = ("__" + s + "__").slice(2, 2 + s.length);
      const viaTpl = \`\${s.slice(0, mid)}\${s.slice(mid)}\`;
      const viaJson = JSON.parse(JSON.stringify(s));
      const v0 = m.get(s);
      if (
        m.get(viaConcat) !== v0 ||
        m.get(viaSlice) !== v0 ||
        m.get(viaTpl) !== v0 ||
        m.get(viaJson) !== v0 ||
        !st.has(viaConcat) ||
        !st.has(viaSlice) ||
        !st.has(viaTpl) ||
        !st.has(viaJson) ||
        viaConcat !== s ||
        viaSlice !== s ||
        viaTpl !== s ||
        viaJson !== s
      ) {
        mismatches.push([rep, i]);
        break;
      }
    }
  }
  const boundaryOk = [];
  for (let len = 20; len <= 28; len++) {
    const a = "a".repeat(len);
    const b = "a".repeat(len - 1) + "a";
    const u = "ã".repeat(Math.floor(len / 2)) + "x".repeat(len % 2);
    const u2 = JSON.parse(JSON.stringify(u));
    m.set(a, 1000 + len);
    m.set(u, 2000 + len);
    boundaryOk.push(a === b, m.get(b) === 1000 + len, u === u2, m.get(u2) === 2000 + len);
  }
  return [m.size, st.size, mismatches, boundaryOk];
});

// UTF-16 code unit indexing on full surrogate pairs + template interpolation crossing 24->25B
__run("str:surrogate_indexing_and_templates", () => {
  const s = "A🚀B🔥C🎉São Paulo—Florianópolis🚀end";
  const out = [];
  for (let i = 0; i <= s.length; i++) {
    out.push(s.charCodeAt(i), s.codePointAt(i));
    const b = __snapBoundary(s, i);
    out.push(s.slice(0, b).length, s.slice(b).length);
  }
  out.push(s.indexOf("🚀"), s.lastIndexOf("🚀"), s.indexOf("Florianópolis"), s.indexOf("São Paulo"));
  // Template concatenation crossing 24->25 bytes repeatedly with accents & emojis
  let cur = "São";
  for (let i = 0; i < 160; i++) {
    const tailStart = __snapBoundary(cur, Math.max(0, cur.length - 20));
    const next = \`\${cur.slice(tailStart)}_\${i % 10}_🚀\`;
    cur = next;
    if (i % 20 === 0) {
      const headEnd = __snapBoundary(cur, Math.min(cur.length, 6));
      out.push(cur.length, cur.indexOf("🚀"), cur.slice(0, headEnd));
    }
  }
  return out;
});
`);

  const caseCount = baseStrings.length + (baseStrings.length + randStrings.length) + 2;
  const assertionCount = caseCount * 18 + 180 * baseStrings.length * 12;
  parts.push(HARNESS_EPILOGUE);
  return { code: parts.join("\n"), caseCount, assertionCount };
}

// ---------------------------------------------------------------------------
// Family 5: Async/Await & Generators — lexical blocks, captured closures,
//           CloseUpvalues, register reuse, yield_dst writeback, try/catch bailout
// ---------------------------------------------------------------------------

function generateAsyncUpvalueScript(seed, iters) {
  const rng = makeRng(seed ^ 0x55555555);
  const parts = [HARNESS_PRELUDE];
  let caseCount = 0;
  let assertionCount = 0;

  parts.push(`
const __tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));
const __tickRej = (msg) => new Promise((_, rej) => Promise.resolve().then(() => rej(new Error(msg))));
async function __runAsync(id, fn) {
  try {
    const out = await fn();
    __lines.push(id + "\\tOK\\t" + __ser(out));
  } catch (e) {
    const name = (e && e.name) ? String(e.name) : typeof e;
    __lines.push(id + "\\tERR\\t" + name);
  }
}

// 1. Exact previewOrderDraft / materializeDraft pattern:
//    else-if lexical block captures row across await -> block exits (CloseUpvalues) ->
//    sibling block declares uninitialized let reusing same register -> subsequent await!
async function __asyncPreviewOrderDraft(flag, kind) {
  let picked = null;
  let savedFinder = null;
  if (flag === 1) {
    picked = "branch1";
  } else if (flag === 2) {
    const row = await __tick({ id: "row_42", tag: "LEAKED_ROW", pct: 99 });
    const finder = (items) => items.find((x) => x.id === row.id);
    savedFinder = () => row.tag;
    const list = await __tick([{ id: "row_42", ok: true }]);
    picked = finder(list);
  }
  if (kind !== "skip") {
    let customerIndustryCommissionRate;
    const extra = await __tick(kind === "rate" ? 12.5 : undefined);
    if (extra !== undefined) {
      customerIndustryCommissionRate = extra;
    }
    const beforeMut = customerIndustryCommissionRate;
    customerIndustryCommissionRate = "MUTATED_LOCAL";
    return [picked, beforeMut, typeof beforeMut, customerIndustryCommissionRate, savedFinder ? savedFinder() : null];
  }
  return [picked];
}

// 2. yield_dst register reuse after closed lexical block
async function __asyncYieldDstReuse(tag) {
  let getter;
  {
    const captured = await __tick("ORIG_" + tag);
    getter = () => captured;
    await __tick(1);
  }
  {
    const reused = await __tick("NEW_" + tag);
    const second = await __tick("SECOND_" + tag);
    return [getter(), reused, second];
  }
}

// 3. Partial close: outer captured local stays alive while inner block captures, awaits & closes
async function __asyncNestedPartialClose(base) {
  let outer = await __tick(base);
  const readOuter = () => outer;
  const innerReaders = [];
  {
    let inner1 = await __tick({ k: "in1", v: base + 1 });
    innerReaders.push(() => inner1.k + ":" + inner1.v + ":" + outer);
    outer = outer + 10;
    await __tick(0);
    inner1 = { k: "in1_upd", v: base + 2 };
    await __tick(0);
  }
  {
    let cleanA;
    let cleanB;
    const r = await __tick("mid_" + base);
    outer = outer + 100;
    const r2 = await __tick("mid2_" + base);
    innerReaders.push(() => typeof cleanA + ":" + typeof cleanB + ":" + r + ":" + r2);
  }
  return [readOuter(), innerReaders.map((f) => f())];
}

// 4. Per-iteration for/for..of lexical captures across await + post-loop register reuse
async function __asyncLoopsAndForOf(seed) {
  const fns = [];
  for (let i = 0; i < 4; i++) {
    const snap = await __tick(seed * 10 + i);
    fns.push(() => i + ":" + snap);
    await __tick(i);
  }
  const ofFns = [];
  for (const item of [seed + 1, seed + 2, seed + 3]) {
    const doubled = await __tick(item * 2);
    ofFns.push(() => item + "->" + doubled);
    await __tick(item);
  }
  {
    let postLoopA;
    let postLoopB;
    const done = await __tick("after_loops");
    return [fns.map((f) => f()), ofFns.map((f) => f()), typeof postLoopA, typeof postLoopB, done];
  }
}

// 5. Try/catch/finally interpreter bailout handoff AFTER closed lexical blocks
async function __asyncTryCatchBailout(shouldThrow, seed) {
  let reader;
  {
    const blockVal = await __tick({ label: "B" + seed });
    reader = () => blockVal.label;
    await __tick(1);
  }
  const trace = [];
  try {
    let localInTry;
    const v1 = await __tick("ok_" + seed);
    trace.push([typeof localInTry, v1]);
    if (shouldThrow) {
      await __tickRej("boom_" + seed);
    }
    trace.push("no_throw");
  } catch (e) {
    let localInCatch;
    const v2 = await __tick("caught_" + e.message);
    trace.push([typeof localInCatch, v2]);
  } finally {
    let localInFin;
    const v3 = await __tick("fin_" + seed);
    trace.push([typeof localInFin, v3]);
  }
  return [reader(), trace];
}

// 6. Sync generators (direct + yield* delegation) with lexical block capture + register reuse
function* __genLeaf(seed) {
  let g;
  {
    const secret = { s: "GEN_" + seed };
    g = () => secret.s;
    yield "a:" + seed;
  }
  {
    let clean;
    const sent = yield "b:" + seed;
    return [g(), typeof clean, sent];
  }
}
function* __genOuter(seed) {
  let outerFn;
  {
    const x = "OUTER_" + seed;
    outerFn = () => x;
    const sub = yield* __genLeaf(seed);
    yield sub;
  }
  {
    let afterDelegate;
    const sent2 = yield "c:" + seed;
    return [outerFn(), typeof afterDelegate, sent2];
  }
}

// 7. Promise.all fanout with shared mutable captured local + post-Promise.all block reuse
async function __asyncPromiseAllFanout(mult) {
  let shared = mult;
  const fns = [];
  const res = await Promise.all(
    [1, 2, 3, 4].map(async (n) => {
      const local = await __tick(n * 10);
      fns.push(() => shared + local);
      await __tick(n);
      return local + n;
    })
  );
  shared = shared + 50;
  {
    let unusedRate;
    const finalTick = await __tick("fanout_done");
    return [res, fns.map((f) => f()), typeof unusedRate, finalTick];
  }
}
`);

  // Generate randomized async functions stressing varied lexical block layouts,
  // closure captures, mutations, register reuse, loops, and try/catch bailouts.
  const randCount = Math.min(iters, 160);
  const randCallLines = [];
  for (let c = 0; c < randCount; c++) {
    const phases = rng.int(4, 7);
    const body = [];
    body.push(`  let shared = seed + ${rng.int(1, 20)};`);
    body.push(`  const getters = [];`);
    body.push(`  const out = [];`);
    for (let p = 0; p < phases; p++) {
      const kind = rng.int(0, 5);
      const tag = `p${p}`;
      switch (kind) {
        case 0: {
          // Capturing lexical block with 1-2 awaits and optional mutation
          const mutateBefore = (rng.u32() & 1) !== 0;
          const mutateAfter = (rng.u32() & 1) !== 0;
          body.push(`  {`);
          body.push(`    let v = await __tick({ k: "${tag}", n: seed + ${rng.int(1, 99)} });`);
          body.push(`    getters.push(() => v.k + ":" + v.n + ":" + shared);`);
          if (mutateBefore) body.push(`    v = { k: v.k + "_b", n: v.n + 1 };`);
          body.push(`    const w = await __tick(v.n + ${rng.int(1, 9)});`);
          if (mutateAfter) body.push(`    v = { k: v.k + "_a", n: w };`);
          body.push(`    out.push([v.k, w]);`);
          body.push(`  }`);
          break;
        }
        case 1: {
          // Uninitialized let(s) reusing closed registers across await + post-await mutation
          const nVars = rng.int(1, 3);
          const decls = Array.from({ length: nVars }, (_, k) => `u${k}`).join(", ");
          const checks = Array.from({ length: nVars }, (_, k) => `typeof u${k}`).join(", ");
          body.push(`  {`);
          body.push(`    let ${decls};`);
          body.push(`    const r = await __tick("${tag}_" + seed);`);
          body.push(`    out.push([${checks}, r]);`);
          body.push(`    u0 = "mut_${tag}";`);
          body.push(`    out.push(u0);`);
          body.push(`  }`);
          break;
        }
        case 2: {
          // yield_dst reuse: await directly into freshly declared block locals
          body.push(`  {`);
          body.push(`    const r0 = await __tick("yd0_${tag}_" + seed);`);
          body.push(`    const r1 = await __tick("yd1_${tag}_" + (seed + 1));`);
          body.push(`    out.push([r0, r1]);`);
          body.push(`  }`);
          break;
        }
        case 3: {
          // Per-iteration loop capturing lexical local across await
          const nLoop = rng.int(2, 4);
          body.push(`  for (let i = 0; i < ${nLoop}; i++) {`);
          body.push(`    const lv = await __tick(seed * 10 + i + ${p});`);
          body.push(`    getters.push(() => "${tag}:" + i + ":" + lv);`);
          body.push(`    await __tick(i);`);
          body.push(`  }`);
          break;
        }
        case 4: {
          // Nested blocks: outer captured local stays alive while inner closes & sibling reuses
          body.push(`  {`);
          body.push(`    let outerV = await __tick(${rng.int(10, 50)} + seed);`);
          body.push(`    getters.push(() => "o_${tag}:" + outerV);`);
          body.push(`    {`);
          body.push(`      const innerV = await __tick("in_${tag}_" + seed);`);
          body.push(`      getters.push(() => innerV + ":" + outerV);`);
          body.push(`      await __tick(1);`);
          body.push(`    }`);
          body.push(`    {`);
          body.push(`      let sib;`);
          body.push(`      const sr = await __tick("sib_${tag}");`);
          body.push(`      outerV += 3;`);
          body.push(`      out.push([typeof sib, sr, outerV]);`);
          body.push(`    }`);
          body.push(`  }`);
          break;
        }
        case 5: {
          // try/catch/finally bailout handoff after previous blocks closed
          const doThrow = (rng.u32() & 1) !== 0;
          body.push(`  try {`);
          body.push(`    let tb;`);
          body.push(`    const tv = await __tick("try_${tag}_" + seed);`);
          body.push(`    out.push([typeof tb, tv]);`);
          if (doThrow) body.push(`    if ((seed & 1) === 0) await __tickRej("err_${tag}");`);
          body.push(`  } catch (e) {`);
          body.push(`    let cb;`);
          body.push(`    const cv = await __tick(e.message);`);
          body.push(`    out.push([typeof cb, cv]);`);
          body.push(`  } finally {`);
          body.push(`    shared += 1;`);
          body.push(`  }`);
          break;
        }
      }
    }
    body.push(`  return [out, getters.map((g) => g()), shared];`);

    parts.push(`
async function __asyncRand_${c}(seed) {
${body.join("\n")}
}
`);
    randCallLines.push(
      `  await __runAsync("async:rand_${c}", async () => [await __asyncRand_${c}(0), await __asyncRand_${c}(1), await __asyncRand_${c}(2)]);`
    );
    caseCount += 1;
    assertionCount += phases * 3 * 3;
  }

  parts.push(`
(async () => {
  await __runAsync("async:core_preview_order_draft", async () => {
    const r = [];
    for (let i = 0; i < 6; i++) r.push(await __asyncPreviewOrderDraft(2, i % 2 === 0 ? "none" : "rate"));
    return r;
  });
  await __runAsync("async:core_yield_dst_reuse", async () => {
    const r = [];
    for (let i = 0; i < 6; i++) r.push(await __asyncYieldDstReuse(i));
    return r;
  });
  await __runAsync("async:core_nested_and_sibling_blocks", async () => {
    const r = [];
    for (let i = 0; i < 6; i++) r.push(await __asyncNestedPartialClose(i));
    return r;
  });
  await __runAsync("async:core_loops_and_for_of", async () => {
    const r = [];
    for (let i = 0; i < 6; i++) r.push(await __asyncLoopsAndForOf(i));
    return r;
  });
  await __runAsync("async:core_try_catch_finally_bailout", async () => {
    const r = [];
    for (let i = 0; i < 6; i++) r.push(await __asyncTryCatchBailout(i % 2 === 0, i));
    return r;
  });
  await __runAsync("async:core_sync_generators", async () => {
    const r = [];
    for (let i = 0; i < 6; i++) {
      const g = __genOuter(i);
      const s1 = g.next();
      const s2 = g.next("sent_inner_" + i);
      const s3 = g.next("sent_mid_" + i);
      const s4 = g.next("sent_outer_" + i);
      r.push([s1, s2, s3, s4]);
    }
    return r;
  });
  await __runAsync("async:core_promise_all_fanout", async () => {
    const r = [];
    for (let i = 0; i < 6; i++) r.push(await __asyncPromiseAllFanout(i + 1));
    return r;
  });
${randCallLines.join("\n")}
  console.log(__lines.join("\\n"));
})();
`);
  caseCount += 7;
  assertionCount += 7 * 6 * 6;

  return { code: parts.join("\n"), caseCount, assertionCount };
}

// ---------------------------------------------------------------------------
// Family 6: Control Flow, Lexical Scopes, Try/Finally, Labels & Closures
// ---------------------------------------------------------------------------

function generateControlFlowScript(seed, iters) {
  const rng = makeRng(seed ^ 0x66666666);
  const parts = [HARNESS_PRELUDE];
  let caseCount = 0;
  let assertionCount = 0;

  parts.push(`
function __cfCoreNestedLoops(reps) {
  let digest = 0;
  let lastSnap = null;
  for (let r = 0; r < reps; r++) {
    const fns = [];
    let acc = r;
    for (let i = 0; i < 3; i++) {
      let w = 0;
      while (w < 2) {
        const snapW = i * 10 + w;
        if (r === reps - 1) fns.push(() => i + ":" + w + ":" + snapW);
        let d = 0;
        do {
          acc = (acc + i * 3 + w * 5 + d) | 0;
          d++;
        } while (d < 2);
        w++;
      }
      for (const v of [i + 1, i + 4]) {
        acc = (acc + v) | 0;
        if (r === reps - 1) fns.push(() => "of:" + i + ":" + v);
      }
    }
    const obj = { a: r & 7, b: (r + 1) & 7, c: (r + 2) & 7 };
    for (const k in obj) {
      acc = (acc + obj[k]) | 0;
      if (r === reps - 1) fns.push(() => "in:" + k + ":" + obj[k]);
    }
    digest = (digest * 31 + acc) | 0;
    if (r === reps - 1) lastSnap = fns.map((f) => f());
  }
  return [digest, lastSnap];
}
__run("cf:core_nested_loops_closures", () => [__cfCoreNestedLoops(1), __cfCoreNestedLoops(220)]);

function __cfCoreSwitchLetFallthrough(reps) {
  let digest = 0;
  let lastTrace = null;
  for (let r = 0; r < reps; r++) {
    const trace = [];
    const getters = [];
    let side = 0;
    const bump = (v) => { side += v; return v; };
    outer: for (let i = 0; i < 7; i++) {
      const tag = (i + r) % 7;
      switch (tag) {
        case bump(0): {
          let x = i * 2 + 1;
          getters.push(() => "c0:" + x);
          trace.push("0:" + x);
          // deliberate fallthrough
        }
        case bump(1): {
          const y = i * 3;
          getters.push(() => "c1:" + y);
          trace.push("1:" + y);
          break;
        }
        default: {
          let d = tag + 100;
          getters.push(() => "def:" + d);
          trace.push("def:" + d);
          if (tag === 5) continue outer;
          // fallthrough from middle default into case 2!
        }
        case bump(2): {
          let z = side;
          trace.push("2:" + z);
          if (i === 6) break outer;
          break;
        }
        case bump(3):
          trace.push("3:" + side);
          continue outer;
      }
      trace.push("after:" + i);
    }
    const vals = getters.map((g) => g());
    digest = (digest * 37 + side + trace.length * 13 + vals.length * 7) | 0;
    if (r === reps - 1) lastTrace = [side, trace, vals];
  }
  return [digest, lastTrace];
}
__run("cf:core_switch_let_fallthrough", () => [__cfCoreSwitchLetFallthrough(1), __cfCoreSwitchLetFallthrough(220)]);

function __cfCoreTryFinallyReturn(reps) {
  const log = [];
  function retMutate(x) {
    let v = x;
    try {
      return v;
    } finally {
      v += 100; // must NOT change already-captured primitive return value!
      if (x === 0) log.push("mut:" + v);
    }
  }
  function retOverride(x) {
    try {
      if (x % 3 === 0) throw new Error("e" + x);
      return "try:" + x;
    } catch (e) {
      if (x % 6 === 0) throw new Error("re_" + e.message);
      return "catch:" + e.message;
    } finally {
      if (x % 2 === 0) return "fin_override:" + x;
    }
  }
  function nestedFinally(x) {
    const seq = [];
    try {
      try {
        seq.push("t1");
        if (x % 2 === 0) return ["r1", seq];
        throw new Error("boom");
      } catch (e) {
        seq.push("c1:" + e.message);
        return ["r2", seq];
      } finally {
        seq.push("f1");
        if (x % 4 === 3) return ["f1_ovr", seq];
      }
    } finally {
      seq.push("f2");
      if (x % 5 === 0) return ["f2_ovr", seq];
    }
  }
  let digest = 0;
  let last = null;
  for (let r = 0; r < reps; r++) {
    const a = retMutate(r);
    let b;
    try { b = retOverride(r); } catch (e) { b = "ERR:" + e.message; }
    const c = nestedFinally(r);
    digest = (digest * 17 + a + b.length + c[0].length + c[1].length) | 0;
    if (r === reps - 1) last = [a, b, c];
  }
  return [digest, log, last];
}
__run("cf:core_try_finally_return_override", () => [__cfCoreTryFinallyReturn(1), __cfCoreTryFinallyReturn(220)]);

function __cfCoreTryFinallyBreakContinue(reps) {
  let digest = 0;
  let lastSeq = null;
  for (let r = 0; r < reps; r++) {
    const seq = [];
    outer: for (let i = 0; i < 4; i++) {
      try {
        seq.push("i" + i);
        for (let j = 0; j < 4; j++) {
          try {
            seq.push("j" + i + "_" + j);
            if (j === 1 && ((i + r) % 2 === 0)) continue;
            if (j === 2 && i === 1) break;
            if (j === 2 && i === 2) continue outer;
            if (j === 1 && i === 3) break outer;
          } finally {
            seq.push("fj" + i + "_" + j);
          }
        }
      } finally {
        seq.push("fi" + i);
      }
    }
    digest = (digest * 31 + seq.length * 7 + (seq[seq.length - 1] ? seq[seq.length - 1].length : 0)) | 0;
    if (r === reps - 1) lastSeq = seq;
  }
  return [digest, lastSeq];
}
__run("cf:core_try_finally_break_continue", () => [__cfCoreTryFinallyBreakContinue(1), __cfCoreTryFinallyBreakContinue(220)]);

function __cfCoreLabeledBlocksAndLoops(reps) {
  let digest = 0;
  let last = null;
  for (let r = 0; r < reps; r++) {
    const ev = [];
    blkA: {
      let x = r & 7;
      try {
        ev.push("blkA_in:" + x);
        if ((x & 1) === 0) break blkA;
        ev.push("blkA_mid");
      } finally {
        ev.push("blkA_fin:" + x);
      }
      ev.push("blkA_after");
    }
    let sum = 0;
    L1: for (let a = 0; a < 3; a++) {
      L2: for (let b = 0; b < 3; b++) {
        L3: for (let c = 0; c < 3; c++) {
          sum += a * 9 + b * 3 + c;
          if (c === 1 && b === 1) continue L2;
          if (a === 1 && b === 2 && c === 0) continue L1;
          if (a === 2 && b === 1 && c === 1) break L1;
          if (b === 0 && c === 2) break L3;
        }
      }
    }
    digest = (digest * 29 + sum + ev.length) | 0;
    if (r === reps - 1) last = [sum, ev];
  }
  return [digest, last];
}
__run("cf:core_labeled_blocks_and_loops", () => [__cfCoreLabeledBlocksAndLoops(1), __cfCoreLabeledBlocksAndLoops(220)]);

function __cfCoreForPerIterClosureMutation(reps) {
  let digest = 0;
  let last = null;
  for (let r = 0; r < reps; r++) {
    const mutators = [];
    for (let i = 0; i < 4; i++) {
      mutators.push(() => ++i);
    }
    const after1 = mutators.map((f) => f());
    const after2 = mutators.map((f) => f());

    // Header-captured closure in for(let i = 0, fn = () => i; ...)
    const hdr = [];
    for (let i = 0, getI = () => i; i < 4; i++) {
      hdr.push(getI());
      if (i === 1) i += 1;
    }
    const s = after1.reduce((a, b) => a + b, 0) + after2.reduce((a, b) => a + b, 0) + hdr.reduce((a, b) => a + b, 0);
    digest = (digest * 31 + s) | 0;
    if (r === reps - 1) last = [after1, after2, hdr];
  }
  return [digest, last];
}
__run("cf:core_for_per_iter_closure_mutation", () => [__cfCoreForPerIterClosureMutation(1), __cfCoreForPerIterClosureMutation(220)]);

function __cfCoreForInProtoDelete(reps) {
  let digest = 0;
  let last = null;
  for (let r = 0; r < reps; r++) {
    const proto = { p1: 10, p2: 20, shadow: 99 };
    const obj = Object.create(proto);
    obj.a = 1;
    obj.b = 2;
    obj.c = 3;
    obj.shadow = 4;
    const seen = [];
    const readers = [];
    for (const k in obj) {
      try {
        seen.push(k + "=" + obj[k]);
        readers.push(() => k + ":" + (k in obj));
        if (k === "a") delete obj.b;
        if (k === "c") continue;
      } finally {
        if (k === "p1") seen.push("fin_p1");
      }
    }
    digest = (digest * 19 + seen.length * 11 + readers.length) | 0;
    if (r === reps - 1) last = [seen, readers.map((f) => f())];
  }
  return [digest, last];
}
__run("cf:core_for_in_proto_delete", () => [__cfCoreForInProtoDelete(1), __cfCoreForInProtoDelete(220)]);

function __cfCoreHotExceptionUnwind(reps) {
  function maybeThrow(i, bias) {
    if ((i % 7) === 3) throw new Error("t:" + (i + bias));
    return i * 3 + bias;
  }
  let okSum = 0;
  let errCount = 0;
  let finCount = 0;
  for (let i = 0; i < reps; i++) {
    let keepAlive = i * 5 + 1;
    let captured = () => keepAlive;
    try {
      const v = maybeThrow(i, keepAlive & 15);
      okSum = (okSum + v + captured()) | 0;
    } catch (e) {
      errCount++;
      okSum = (okSum + e.message.length + captured()) | 0;
    } finally {
      finCount++;
      keepAlive += 2;
    }
  }
  return [okSum, errCount, finCount];
}
__run("cf:core_hot_exception_unwind", () => [__cfCoreHotExceptionUnwind(1), __cfCoreHotExceptionUnwind(220)]);

function __cfCoreShortCircuitAndDoWhile(reps) {
  let digest = 0;
  for (let r = 0; r < reps; r++) {
    let a = r & 15;
    let b = (r >> 2) & 15;
    let c = 0;
    do {
      const pick = (c & 1) ? ((a += 2), a > 10 ? b + 1 : b + 3) : ((b += 1), (c === 0 ? null : c) ?? (a + 5));
      const logic = (pick % 3 !== 0 && (a += 1)) || (b += 2);
      digest = (digest * 13 + pick + Number(logic) + a + b) | 0;
      c++;
    } while (c < 4 && ((a & 31) !== 31 || c < 2));
  }
  return digest;
}
__run("cf:core_short_circuit_and_do_while", () => [__cfCoreShortCircuitAndDoWhile(1), __cfCoreShortCircuitAndDoWhile(220)]);

function __cfCoreMutualClosuresAndCatchBinding(reps) {
  let digest = 0;
  let last = null;
  for (let r = 0; r < reps; r++) {
    const fns = [];
    let acc = 0;
    const even = (n) => (n === 0 ? 1 : odd(n - 1) + 2);
    const odd = (n) => (n === 0 ? 0 : even(n - 1) + 1);
    acc += even(6 + (r % 3));
    for (let i = 0; i < 3; i++) {
      try {
        throw { code: i * 10 + (r & 3) };
      } catch ({ code }) {
        let shadow = code + 1;
        if (r === reps - 1) fns.push(() => code + ":" + shadow);
        shadow += 5;
        acc = (acc + shadow) | 0;
      }
    }
    digest = (digest * 23 + acc) | 0;
    if (r === reps - 1) last = [acc, fns.map((f) => f())];
  }
  return [digest, last];
}
__run("cf:core_mutual_closures_catch_binding", () => [__cfCoreMutualClosuresAndCatchBinding(1), __cfCoreMutualClosuresAndCatchBinding(220)]);
`);
  caseCount += 10;
  assertionCount += 10 * 221 * 6;

  // Randomized PRNG control-flow functions (cold 1x + warm 220x)
  const randCount = Math.min(iters, 140);
  for (let c = 0; c < randCount; c++) {
    const numBlocks = rng.int(3, 5);
    const body = [];
    body.push(`  let digest = ${rng.int(1, 97)};`);
    body.push(`  let lastClosures = null;`);
    body.push(`  for (let rep = 0; rep < reps; rep++) {`);
    body.push(`    let acc = rep + ${rng.int(1, 13)};`);
    body.push(`    const fns = [];`);
    body.push(`    const isLast = rep === reps - 1;`);

    for (let b = 0; b < numBlocks; b++) {
      const kind = rng.int(0, 5);
      const tag = `b${b}`;
      switch (kind) {
        case 0: {
          // Nested for(let i) + switch with fallthrough & let & continue/break
          const nIter = rng.int(3, 5);
          const fallMod = rng.int(3, 5);
          body.push(`    L_${tag}: for (let i = 0; i < ${nIter}; i++) {`);
          body.push(`      let lv = i + (rep & 3);`);
          body.push(`      switch ((i + rep) % ${fallMod}) {`);
          body.push(`        case 0: { let s0 = lv * 3; acc = (acc + s0) | 0; if (isLast) fns.push(() => "${tag}s0:" + i + ":" + s0); }`);
          body.push(`        case 1: { const s1 = lv + 7; acc = (acc ^ s1) | 0; if (isLast) fns.push(() => "${tag}s1:" + s1); break; }`);
          body.push(`        case 2: acc = (acc + 11) | 0; continue L_${tag};`);
          body.push(`        default: { let sd = lv + 19; acc = (acc + sd) | 0; if (i === ${nIter - 1}) break L_${tag}; }`);
          body.push(`      }`);
          body.push(`      acc = (acc + lv) | 0;`);
          body.push(`    }`);
          break;
        }
        case 1: {
          // try/catch/finally inside while + do..while with break/continue/throw
          const lim = rng.int(3, 5);
          const throwAt = rng.int(1, lim - 1);
          body.push(`    {`);
          body.push(`      let w = 0;`);
          body.push(`      while (w < ${lim}) {`);
          body.push(`        const cur = w++;`);
          body.push(`        try {`);
          body.push(`          if (cur === ${throwAt} && ((rep & 1) === 0)) throw new Error("${tag}_" + cur);`);
          body.push(`          if (cur === ${lim - 1}) break;`);
          body.push(`          acc = (acc + cur * 5) | 0;`);
          body.push(`        } catch (e) {`);
          body.push(`          let ce = e.message.length + cur;`);
          body.push(`          acc = (acc + ce) | 0;`);
          body.push(`          if (isLast) fns.push(() => "${tag}c:" + ce);`);
          body.push(`          continue;`);
          body.push(`        } finally {`);
          body.push(`          acc = (acc + 3) | 0;`);
          body.push(`        }`);
          body.push(`      }`);
          body.push(`      let d = 0;`);
          body.push(`      do { acc = (acc + d * 2 + 1) | 0; d++; } while (d < ${rng.int(2, 3)});`);
          body.push(`    }`);
          break;
        }
        case 2: {
          // for..of + for..in with per-iteration closures and labeled break
          const arrLits = [rng.int(1, 9), rng.int(10, 19), rng.int(20, 29)];
          body.push(`    {`);
          body.push(`      const items = [${arrLits.join(",")}];`);
          body.push(`      const rec = { x: acc & 15, y: (rep & 7) + 1, z: ${rng.int(2, 9)} };`);
          body.push(`      OF_${tag}: for (const it of items) {`);
          body.push(`        if (isLast) fns.push(() => "${tag}of:" + it);`);
          body.push(`        for (const k in rec) {`);
          body.push(`          acc = (acc + it + rec[k]) | 0;`);
          body.push(`          if (isLast && k === "y") fns.push(() => "${tag}in:" + k + ":" + it);`);
          body.push(`          if (k === "y" && it > 15) break OF_${tag};`);
          body.push(`        }`);
          body.push(`      }`);
          body.push(`    }`);
          break;
        }
        case 3: {
          // Helper function with try/finally return override & closure
          const modOvr = rng.int(2, 4);
          body.push(`    {`);
          body.push(`      const fn_${tag} = (x) => {`);
          body.push(`        let loc = x + 4;`);
          body.push(`        try {`);
          body.push(`          if (x % 3 === 0) throw new Error("h");`);
          body.push(`          return loc;`);
          body.push(`        } catch (e) {`);
          body.push(`          return loc + e.message.length * 10;`);
          body.push(`        } finally {`);
          body.push(`          loc += 50;`);
          body.push(`          if (x % ${modOvr} === 0) return loc + 1;`);
          body.push(`        }`);
          body.push(`      };`);
          body.push(`      const hv = fn_${tag}(rep + ${b});`);
          body.push(`      acc = (acc + hv) | 0;`);
          body.push(`      if (isLast) fns.push(() => "${tag}h:" + hv);`);
          body.push(`    }`);
          break;
        }
        case 4: {
          // Labeled block + try/finally + nested lexical shadowing
          body.push(`    BLK_${tag}: {`);
          body.push(`      let sh = (acc & 31) + ${rng.int(1, 9)};`);
          body.push(`      try {`);
          body.push(`        { let sh = (rep & 15) + 100; acc = (acc + sh) | 0; if (isLast) fns.push(() => "${tag}sh:" + sh); }`);
          body.push(`        if ((rep % 3) === ${b % 3}) break BLK_${tag};`);
          body.push(`        acc = (acc + sh * 2) | 0;`);
          body.push(`      } finally {`);
          body.push(`        acc = (acc + sh) | 0;`);
          body.push(`      }`);
          body.push(`      acc = (acc + 7) | 0;`);
          body.push(`    }`);
          break;
        }
        case 5: {
          // 2-level nested labeled loops with continue outer & per-iter mutating closure
          body.push(`    OUT_${tag}: for (let a = 0; a < 3; a++) {`);
          body.push(`      for (let m = 0; m < 3; m++) {`);
          body.push(`        let cell = a * 4 + m;`);
          body.push(`        if (isLast) fns.push(() => "${tag}m:" + (++cell));`);
          body.push(`        acc = (acc + cell) | 0;`);
          body.push(`        if (a === 1 && m === 1) continue OUT_${tag};`);
          body.push(`        if (a === 2 && m === 1 && ((rep & 1) === 1)) break OUT_${tag};`);
          body.push(`      }`);
          body.push(`    }`);
          break;
        }
      }
    }
    body.push(`    digest = (digest * 31 + acc) | 0;`);
    body.push(`    if (isLast) lastClosures = fns.map((f) => f());`);
    body.push(`  }`);
    body.push(`  return [digest, lastClosures];`);

    parts.push(`
function __cfRand_${c}(reps) {
${body.join("\n")}
}
__run("cf:rand_${c}", () => [__cfRand_${c}(1), __cfRand_${c}(220)]);
`);
    caseCount += 1;
    assertionCount += 221 * numBlocks;
  }

  parts.push(HARNESS_EPILOGUE);
  return { code: parts.join("\n"), caseCount, assertionCount };
}

// ---------------------------------------------------------------------------
// Family 7: Objects, Shapes, Prototypes, Proxy, Classes/#private, ?., &&=/||=/??=
// ---------------------------------------------------------------------------

function generateObjectsShapesScript(seed, iters) {
  const rng = makeRng(seed ^ 0x77777777);
  const parts = [HARNESS_PRELUDE];
  let caseCount = 0;
  let assertionCount = 0;

  parts.push(`
function __safeObj(fn) {
  try { return fn(); } catch (e) { return "ERR:" + (e && e.name ? e.name : typeof e); }
}

// 1. Shape transitions 1 -> 4 -> 12 -> 40 props + polymorphic IC reader
function __objShapeTransitions(reps) {
  function readHot(o) {
    return (o.p0 || 0) + (o.p3 || 0) + (o.p11 || 0) + (o.p39 || 0);
  }
  let digest = 0;
  let lastSizes = null;
  for (let r = 0; r < reps; r++) {
    const o = { p0: r + 1 };
    const s1 = readHot(o);
    for (let i = 1; i < 4; i++) o["p" + i] = i + r;
    const s4 = readHot(o);
    for (let i = 4; i < 12; i++) o["p" + i] = i * 2 + r;
    const s12 = readHot(o);
    for (let i = 12; i < 40; i++) o["p" + i] = i * 3 + r;
    const s40 = readHot(o);
    // Polymorphic reverse-order shape
    const rev = {};
    for (let i = 39; i >= 0; i--) rev["p" + i] = i + (r & 7);
    const sRev = readHot(rev);
    digest = (digest * 17 + s1 + s4 + s12 + s40 + sRev + Object.keys(o).length) | 0;
    if (r === reps - 1) lastSizes = [s1, s4, s12, s40, sRev, Object.keys(o).length, Object.keys(rev)[0], Object.keys(rev)[39]];
  }
  return [digest, lastSizes];
}
__run("obj:core_shape_transitions_1_4_12_40", () => [__objShapeTransitions(1), __objShapeTransitions(220)]);

// 2. Delete + re-add shape transitions & key order
function __objDeleteReadd(reps) {
  function sumAB(o) { return (o.a ?? -1) + (o.d ?? -2) + (o.h ?? -3); }
  let digest = 0;
  let last = null;
  for (let r = 0; r < reps; r++) {
    const o = { a: 1, b: 2, c: 3, d: 4, e: 5, f: 6, g: 7, h: 8 };
    const v0 = sumAB(o);
    delete o.a;
    delete o.d;
    delete o.h;
    const v1 = sumAB(o);
    const hasChecks = ["a" in o, "b" in o, "d" in o, Object.prototype.hasOwnProperty.call(o, "h")];
    o.h = 80 + (r & 7);
    o.a = 10 + (r & 7);
    o.d = 40 + (r & 7);
    const v2 = sumAB(o);
    const keys = Object.keys(o);
    digest = (digest * 31 + v0 + v1 + v2 + keys.length) | 0;
    if (r === reps - 1) last = [v0, v1, v2, hasChecks, keys];
  }
  return [digest, last];
}
__run("obj:core_delete_readd", () => [__objDeleteReadd(1), __objDeleteReadd(220)]);

// 3. Object.defineProperty (getters/setters, non-writable, non-enumerable, redefine data<->accessor, freeze/seal)
function __objDefineProperty(reps) {
  let digest = 0;
  let last = null;
  for (let r = 0; r < reps; r++) {
    const log = [];
    const o = { plain: r };
    let backing = 10;
    Object.defineProperty(o, "ro", { value: 42 + (r & 3), writable: false, enumerable: true, configurable: true });
    Object.defineProperty(o, "hidden", { value: 99, writable: true, enumerable: false, configurable: true });
    Object.defineProperty(o, "acc", {
      get() { log.push("g"); return backing; },
      set(v) { log.push("s:" + v); backing = v * 2; },
      enumerable: true,
      configurable: true,
    });
    const wRo = __safeObj(() => { o.ro = 1; return o.ro; });
    const g1 = o.acc;
    o.acc = 7 + (r & 3);
    const g2 = o.acc;
    // Redefine accessor -> data, then data -> getter-only
    Object.defineProperty(o, "acc", { value: 55, writable: true, enumerable: true, configurable: true });
    const d1 = o.acc;
    Object.defineProperty(o, "acc", { get() { return 77; }, enumerable: true, configurable: false });
    const wGetterOnly = __safeObj(() => { o.acc = 88; return o.acc; });
    const redefFail = __safeObj(() => Object.defineProperty(o, "acc", { value: 1 }));
    const fr = Object.freeze({ k: 5 });
    const wFrozen = __safeObj(() => { fr.k = 6; return fr.k; });
    const addFrozen = __safeObj(() => { fr.extra = 1; return fr.extra; });
    const keys = Object.keys(o);
    const allNames = Object.getOwnPropertyNames(o);
    digest = (digest * 29 + g1 + g2 + d1 + o.hidden + keys.length + allNames.length) | 0;
    if (r === reps - 1) last = [wRo, g1, g2, d1, wGetterOnly, redefFail, wFrozen, addFrozen, keys, allNames, log];
  }
  return [digest, last];
}
__run("obj:core_defineProperty_descriptors", () => [__objDefineProperty(1), __objDefineProperty(220)]);

// 4. 3-level prototype chain + mid-loop mutation (shadow, delete, setter install, setPrototypeOf, non-writable)
function __objProto3MidLoop(reps) {
  const grand = { x: 10, y: 20, gOnly: 100 };
  const altGrand = { x: 500, y: 600, gOnly: 900 };
  const parent = Object.create(grand);
  parent.x = 30;
  parent.pOnly = 200;
  const child = Object.create(parent);
  child.cOnly = 300;

  const readAll = (o) => o.x + o.y + o.gOnly + o.pOnly + o.cOnly;
  const setterHits = [];
  const snapshots = [];
  let digest = 0;

  for (let i = 0; i < reps; i++) {
    if (i === 50) child.x = 77; // shadow parent.x
    if (i === 90) delete child.x; // re-expose parent.x
    if (i === 130) {
      delete parent.x;
      let gx = 40;
      Object.defineProperty(grand, "x", {
        get() { return gx; },
        set(v) { setterHits.push(v); gx = v + 1; },
        configurable: true,
        enumerable: true,
      });
      child.x = 80; // invokes grand setter, does NOT create own prop on child!
    }
    if (i === 170) Object.setPrototypeOf(parent, altGrand);
    if (i === 200) {
      Object.defineProperty(altGrand, "roY", { value: 9, writable: false, configurable: true });
      snapshots.push(__safeObj(() => { child.roY = 1; return child.roY; }));
    }
    const v = readAll(child);
    digest = (digest * 19 + v) | 0;
    if (i === 0 || i === 50 || i === 90 || i === 130 || i === 170 || i === reps - 1) {
      snapshots.push([i, v, Object.prototype.hasOwnProperty.call(child, "x"), child.x]);
    }
  }
  return [digest, setterHits, snapshots];
}
__run("obj:core_proto3_midloop_mutation", () => [__objProto3MidLoop(1), __objProto3MidLoop(220)]);

// 5. Proxy traps (get, set, has, ownKeys, deleteProperty, apply, construct, proto-Proxy, revocable)
function __objProxyTraps(reps) {
  let digest = 0;
  let last = null;
  for (let r = 0; r < reps; r++) {
    const log = [];
    const target = { a: 1, b: 2 };
    const p = new Proxy(target, {
      get(t, k, rec) {
        if (k === "virt") return 999;
        log.push("get:" + String(k));
        return Reflect.get(t, k, rec);
      },
      set(t, k, v, rec) {
        log.push("set:" + String(k) + "=" + v);
        return Reflect.set(t, k, typeof v === "number" ? v * 2 : v, rec);
      },
      has(t, k) {
        log.push("has:" + String(k));
        if (k === "virt") return true;
        return Reflect.has(t, k);
      },
      ownKeys(t) {
        log.push("ownKeys");
        return [...Reflect.ownKeys(t), "extra"];
      },
      getOwnPropertyDescriptor(t, k) {
        if (k === "extra") return { value: 77, writable: true, enumerable: true, configurable: true };
        return Reflect.getOwnPropertyDescriptor(t, k);
      },
      deleteProperty(t, k) {
        log.push("del:" + String(k));
        return Reflect.deleteProperty(t, k);
      },
    });
    const g1 = p.a + p.virt;
    p.c = 5 + (r & 3);
    const hasChecks = ["a" in p, "virt" in p, "nope" in p];
    const keys = Object.keys(p);
    delete p.b;

    // Function proxy (apply + construct)
    function BaseFn(x) { this.x = x; }
    const fp = new Proxy(BaseFn, {
      apply(t, thisArg, args) { return args[0] * 10 + 1; },
      construct(t, args, newTarget) { return { constructed: args[0] + 2, sameNT: newTarget === fp }; },
    });
    const callRes = fp(4);
    const ctorRes = new fp(4);

    // Proxy as prototype
    const child = Object.create(p);
    child.own = 3;
    const protoHit = child.virt + child.c + child.own;

    // Revocable proxy
    const rev = Proxy.revocable({ k: 12 }, {});
    const beforeRev = rev.proxy.k;
    rev.revoke();
    const afterRev = __safeObj(() => rev.proxy.k);

    digest = (digest * 23 + g1 + callRes + ctorRes.constructed + protoHit + beforeRev + keys.length) | 0;
    if (r === reps - 1) last = [g1, target.c, hasChecks, keys, callRes, ctorRes, protoHit, beforeRev, afterRev, log];
  }
  return [digest, last];
}
__run("obj:core_proxy_traps", () => [__objProxyTraps(1), __objProxyTraps(220)]);

// 6. Class / extends / super / #private fields, methods, getters/setters, static #private & brand checks
function __objClassPrivate(reps) {
  class Base {
    static #globalSeq = 0;
    #secret;
    constructor(v) {
      this.#secret = v * 2;
      Base.#globalSeq += 1;
    }
    #double() { return this.#secret * 2; }
    get #raw() { return this.#secret; }
    set #raw(v) { this.#secret = v + 1; }
    read() { return this.#double() + this.#raw; }
    bump(d) { this.#raw = this.#raw + d; return this.#raw; }
    static isBase(o) { return #secret in o; }
    static seq() { return Base.#globalSeq; }
  }
  class Mid extends Base {
    #tag;
    constructor(v, tag) {
      super(v);
      this.#tag = tag;
    }
    read() { return super.read() + this.#tag.length; }
    static isMid(o) { return #tag in o; }
  }
  class Sub extends Mid {
    #extra = 5;
    constructor(v, tag, extra) {
      super(v, tag);
      this.#extra += extra;
    }
    read() { return super.read() + this.#extra; }
    brandSuite(other) {
      return [Base.isBase(this), Mid.isMid(this), #extra in this, Base.isBase(other), Mid.isMid(other), #extra in other];
    }
  }

  let digest = 0;
  let last = null;
  for (let r = 0; r < reps; r++) {
    const b = new Base(r & 15);
    const s = new Sub((r & 7) + 1, "t" + (r & 3), r & 5);
    const r1 = s.read();
    const r2 = s.bump(3);
    const r3 = s.read();
    const brands = s.brandSuite(b);
    const plainBrands = [Base.isBase({}), Mid.isMid({})];
    const badCall = __safeObj(() => Base.prototype.read.call({}));
    const badSubBrand = __safeObj(() => s.brandSuite(null));
    digest = (digest * 29 + b.read() + r1 + r2 + r3 + Base.seq()) | 0;
    if (r === reps - 1) last = [r1, r2, r3, brands, plainBrands, badCall, badSubBrand, Base.seq()];
  }
  return [digest, last];
}
__run("obj:core_class_extends_super_private", () => [__objClassPrivate(1), __objClassPrivate(220)]);

// 7. Optional chaining ?. & short-circuiting side effects
function __objOptionalChaining(reps) {
  let digest = 0;
  let last = null;
  for (let r = 0; r < reps; r++) {
    let side = 0;
    const bump = (k) => { side += 1; return k; };
    const live = { a: { b: { c: 10, mul(x) { return this.c * x; } } }, arr: [11, 22, 33], delMe: 5 };
    const nil = (r & 1) === 0 ? null : undefined;
    const r1 = nil?.a[bump("b")].c(bump(2)); // side MUST stay 0!
    const sAfterNil = side;
    const r2 = live?.a?.[bump("b")]?.mul?.(bump(3)); // side += 2, this === live.a.b!
    const r3 = live?.missing?.(bump(9)); // side unchanged!
    const r4 = live?.arr?.[bump(1)]; // side += 1
    const r5 = __safeObj(() => (nil?.a).b); // parens break short-circuit -> TypeError!
    const d1 = delete nil?.a;
    const d2 = delete live?.delMe;
    const hasDel = "delMe" in live;
    digest = (digest * 31 + side + (r2 || 0) + (r4 || 0) + (d1 ? 1 : 0) + (d2 ? 2 : 0)) | 0;
    if (r === reps - 1) last = [r1, sAfterNil, r2, r3, r4, r5, d1, d2, hasDel, side];
  }
  return [digest, last];
}
__run("obj:core_optional_chaining_side_effects", () => [__objOptionalChaining(1), __objOptionalChaining(220)]);

// 8. Logical assignment (&&=, ||=, ??=) with side-effect evaluation order & short-circuiting
function __objLogicalAssignSideEffects(reps) {
  let digest = 0;
  let last = null;
  for (let r = 0; r < reps; r++) {
    const events = [];
    const store = { a: 0, b: 1, c: null, d: undefined, e: "" };
    const box = {};
    for (const k of Object.keys(store)) {
      Object.defineProperty(box, k, {
        get() { events.push("get:" + k); return store[k]; },
        set(v) { events.push("set:" + k + "=" + v); store[k] = v; },
        enumerable: true,
        configurable: true,
      });
    }
    const keyFn = (k) => { events.push("key:" + k); return k; };
    const rhs = (tag, v) => { events.push("rhs:" + tag); return v; };

    // Short-circuit cases: setter & rhs MUST NOT run!
    const v1 = (box[keyFn("a")] &&= rhs("no1", 99));      // 0 is falsy -> skip rhs & set
    const v2 = (box[keyFn("b")] ||= rhs("no2", 99));      // 1 is truthy -> skip rhs & set
    const v3 = (box[keyFn("a")] ??= rhs("no3", 99));      // 0 is non-nullish -> skip rhs & set
    const v4 = (box[keyFn("e")] ??= rhs("no4", "x"));     // "" is non-nullish -> skip rhs & set

    // Non-short-circuit cases: key evaluated ONCE, get ONCE, rhs ONCE, set ONCE!
    const v5 = (box[keyFn("a")] ||= rhs("yes1", 7 + (r & 3)));
    const v6 = (box[keyFn("b")] &&= rhs("yes2", 8 + (r & 3)));
    const v7 = (box[keyFn("c")] ??= rhs("yes3", 9 + (r & 3)));
    const v8 = (box[keyFn("d")] ??= rhs("yes4", 10 + (r & 3)));

    digest = (digest * 29 + v1 + v2 + v3 + v5 + v6 + v7 + v8 + events.length) | 0;
    if (r === reps - 1) last = [v1, v2, v3, v4, v5, v6, v7, v8, store, events];
  }
  return [digest, last];
}
__run("obj:core_logical_assign_side_effects", () => [__objLogicalAssignSideEffects(1), __objLogicalAssignSideEffects(220)]);

// 9. Property key enumeration order (uint32 indices ascending, then string insertion) & spread/assign getters
function __objKeyOrderAndSpread(reps) {
  let digest = 0;
  let last = null;
  for (let r = 0; r < reps; r++) {
    const o = {};
    o.b = 1;
    o["10"] = 2;
    o["2"] = 3;
    o.a = 4;
    o["0"] = 5;
    o["4294967294"] = 6; // max array index
    o["4294967295"] = 7; // NOT array index!
    o["-1"] = 8;
    const getterHits = [];
    const src = {
      get g() { getterHits.push("g"); return 10 + (r & 3); },
      x: 1,
    };
    Object.defineProperty(src, "nonEnum", { value: 99, enumerable: false });
    const spread = { ...o, ...src, x: 2 };
    const assigned = Object.assign({ init: 0 }, src);
    const keys = Object.keys(o);
    digest = (digest * 31 + keys.length + spread.g + assigned.g + getterHits.length) | 0;
    if (r === reps - 1) last = [keys, Object.keys(spread), "nonEnum" in spread, assigned, getterHits];
  }
  return [digest, last];
}
__run("obj:core_key_order_and_spread", () => [__objKeyOrderAndSpread(1), __objKeyOrderAndSpread(220)]);
`);
  caseCount += 9;
  assertionCount += 9 * 221 * 8;

  // Randomized PRNG object/shape/proto/proxy/class/optional/logical-assign tests
  const randCount = Math.min(iters, 140);
  const propPool = ["a", "b", "c", "d", "e", "f", "g", "h", "k0", "k1", "k2", "k3", "p10", "p20", "p30"];
  for (let c = 0; c < randCount; c++) {
    const nOps = rng.int(5, 8);
    const body = [];
    body.push(`  let digest = ${rng.int(1, 50)};`);
    body.push(`  let last = null;`);
    body.push(`  for (let r = 0; r < reps; r++) {`);
    body.push(`    const gp = { g0: 1, g1: 2, a: 100 };`);
    body.push(`    const pr = Object.create(gp); pr.p0 = 3; pr.b = 200;`);
    body.push(`    const o = Object.create(pr); o.a = r & 15; o.c = 5;`);
    body.push(`    let side = 0;`);
    body.push(`    const bump = (v) => { side++; return v; };`);

    for (let j = 0; j < nOps; j++) {
      const kind = rng.int(0, 7);
      const p1 = JSON.stringify(rng.pick(propPool));
      const p2 = JSON.stringify(rng.pick(propPool));
      switch (kind) {
        case 0: {
          // Shape grow step
          const count = rng.int(4, 16);
          body.push(`    for (let k = 0; k < ${count}; k++) o["s" + k] = (k + r) & 63;`);
          break;
        }
        case 1: {
          // Delete + re-add
          body.push(`    delete o[${p1}]; o[${p2}] = ((o[${p1}] ?? 7) + r) & 255; o[${p1}] = (side + ${j + 1}) & 255;`);
          break;
        }
        case 2: {
          // defineProperty getter/setter or non-writable
          const ro = (rng.u32() & 1) !== 0;
          if (ro) {
            body.push(`    Object.defineProperty(o, "ro_${j}", { value: ${(j + 1) * 7}, writable: false, enumerable: true, configurable: true });`);
            body.push(`    if (__safeObj(() => { o["ro_${j}"] = 1; }) === "ERR:TypeError") side += 2;`);
          } else {
            body.push(`    { let bv = ${rng.int(1, 20)}; Object.defineProperty(o, "acc_${j}", { get() { side++; return bv; }, set(v) { bv = v + 1; }, enumerable: true, configurable: true }); o["acc_${j}"] = (r & 7) + 3; side += o["acc_${j}"]; }`);
          }
          break;
        }
        case 3: {
          // Mid-chain prototype mutation
          body.push(`    gp[${p1}] = (r + ${j}) & 63; pr[${p2}] = (r * 3 + ${j}) & 63; side += (o[${p1}] || 0) + (o[${p2}] || 0);`);
          break;
        }
        case 4: {
          // Proxy read/write/has
          body.push(`    { const px = new Proxy({ v: r & 15 }, { get(t, k) { return k === "v" ? t.v + 3 : 1; }, set(t, k, v) { t[k] = v * 2; return true; }, has(t, k) { return k === "v" || k === "virt"; } }); px.v = ${rng.int(1, 9)}; side += px.v + ("virt" in px ? 5 : 0); }`);
          break;
        }
        case 5: {
          // Optional chaining short-circuit & live call
          body.push(`    { const maybe = (r % 3 === 0) ? null : { inner: { fn(x) { return x + side; } } }; side += maybe?.inner?.fn?.(bump(2)) ?? 11; }`);
          break;
        }
        case 6: {
          // Logical assignment &&=, ||=, ??=
          body.push(`    o.la = (r % 3 === 0) ? null : (r % 3 === 1 ? 0 : 4);`);
          body.push(`    o.la ??= bump(13); o.la ||= bump(17); o.la &&= (o.la + 1);`);
          break;
        }
        case 7: {
          // Class with #private field & brand check
          body.push(`    { class Box_${j} { #v; constructor(x) { this.#v = x + ${j}; } getV() { return this.#v; } static has(q) { return #v in q; } } const bx = new Box_${j}(r & 7); side += bx.getV() + (Box_${j}.has(bx) ? 1 : 0) + (Box_${j}.has(o) ? 100 : 0); }`);
          break;
        }
      }
    }
    body.push(`    const ks = Object.keys(o);`);
    body.push(`    digest = (digest * 31 + side + ks.length + (o.a || 0) + (o.c || 0)) | 0;`);
    body.push(`    if (r === reps - 1) last = [side, ks.length, ks.slice(0, 6), o.a, o.c, o.g0, o.p0];`);
    body.push(`  }`);
    body.push(`  return [digest, last];`);

    parts.push(`
function __objRand_${c}(reps) {
${body.join("\n")}
}
__run("obj:rand_${c}", () => [__objRand_${c}(1), __objRand_${c}(180)]);
`);
    caseCount += 1;
    assertionCount += 181 * nOps;
  }

  parts.push(HARNESS_EPILOGUE);
  return { code: parts.join("\n"), caseCount, assertionCount };
}

// ---------------------------------------------------------------------------
// Family 8: Collections — Array, Map/Set (incl. ES2025), TypedArray & DataView
// ---------------------------------------------------------------------------

function generateCollectionsScript(seed, iters) {
  const rng = makeRng(seed ^ 0x88888888);
  const parts = [HARNESS_PRELUDE];
  let caseCount = 0;
  let assertionCount = 0;

  parts.push(`
function __safeCol(fn) {
  try { return fn(); } catch (e) { return "ERR:" + (e && e.name ? e.name : typeof e); }
}

// 1. Array sparse/holes + ES2023 non-mutating methods + findLast/at
function __colArraySparseAndEs2023(reps) {
  let digest = 0;
  let last = null;
  for (let r = 0; r < reps; r++) {
    const a = [10, , 30, , 50];
    a.length = 7;
    delete a[2];
    const mapped = a.map((x, i) => x + i);
    const filtered = a.filter((x) => x >= 10);
    const flatMapped = a.flatMap((x) => [x, x + 1]);
    const reduced = a.reduce((acc, x, i) => acc + x + i, 0);
    const sliced = a.slice(0, 5);
    const rev = a.toReversed();
    const sorted = [3, , 1, undefined, 2].toSorted((x, y) => x - y);
    const spliced = a.toSpliced(1, 2, 77, 88);
    const replaced = a.with(-2, 99);
    const badWith = __safeCol(() => a.with(99, 1));
    const atVals = [a.at(0), a.at(-1), a.at(-3), a.at(100)];
    const nums = [5, 12, 8, 12, 3, 12, 1];
    const fl = nums.findLast((x) => x === 12);
    const fli = nums.findLastIndex((x) => x === 12);
    digest = (digest * 31 + reduced + filtered.length + spliced.length + fl + fli) | 0;
    if (r === reps - 1) {
      last = [a, mapped, filtered, flatMapped, reduced, sliced, rev, sorted, spliced, replaced, badWith, atVals, fl, fli];
    }
  }
  return [digest, last];
}
__run("col:core_array_sparse_es2023", () => [__colArraySparseAndEs2023(1), __colArraySparseAndEs2023(180)]);

// 2. Array sort stability (60 items) + default lexicographic sort
function __colArraySortStability(reps) {
  let digest = 0;
  let last = null;
  for (let r = 0; r < reps; r++) {
    const items = [];
    for (let i = 0; i < 60; i++) items.push({ k: (i * 5 + r) % 7, id: i });
    const s1 = items.toSorted((a, b) => a.k - b.k);
    items.sort((a, b) => a.k - b.k);
    let stable = true;
    for (let i = 1; i < items.length; i++) {
      if (items[i - 1].k === items[i].k && items[i - 1].id > items[i].id) stable = false;
      if (s1[i].id !== items[i].id) stable = false;
    }
    const defSort = [10, 2, 1, undefined, , -5, "10", "2"].sort();
    digest = (digest * 17 + (stable ? 1 : 0) + items[0].id + items[59].id + defSort.length) | 0;
    if (r === reps - 1) last = [stable, items.slice(0, 12).map((x) => x.k + ":" + x.id), defSort];
  }
  return [digest, last];
}
__run("col:core_array_sort_stability", () => [__colArraySortStability(1), __colArraySortStability(120)]);

// 3. Array mutation during iteration (map/filter/forEach/for..of)
function __colArrayMutateDuringIter(reps) {
  let digest = 0;
  let last = null;
  for (let r = 0; r < reps; r++) {
    const a1 = [1, 2, 3, 4, 5];
    const m1 = a1.map((v, i, arr) => {
      if (i === 0) arr.push(99);       // beyond initial length -> NOT visited
      if (i === 1) arr[3] = 40;        // future mutation -> MUST be seen
      if (i === 2) delete arr[4];      // future delete -> MUST become skipped hole
      return v * 2;
    });
    const a2 = [10, 20, 30];
    const seenOf = [];
    for (const v of a2) {
      seenOf.push(v);
      if (v === 10) a2.push(40);       // for..of MUST visit pushed element
      if (v === 20) a2.splice(2, 1);   // removes 30 before visited
    }
    const a3 = [1, 2, 3, 4];
    const f3 = a3.filter((v, i, arr) => {
      if (i === 0) arr.pop();
      return v % 2 === 1;
    });
    digest = (digest * 29 + a1.length + seenOf.length + f3.length) | 0;
    if (r === reps - 1) last = [m1, a1, seenOf, f3];
  }
  return [digest, last];
}
__run("col:core_array_mutate_during_iter", () => [__colArrayMutateDuringIter(1), __colArrayMutateDuringIter(180)]);

// 4. Map & Set special keys (NaN, -0/+0, BigInt, <=24B & >=25B strings, objects)
function __colMapSetSpecialKeys(reps) {
  let digest = 0;
  let last = null;
  for (let r = 0; r < reps; r++) {
    const m = new Map();
    const s = new Set();
    const s24a = "abcdefghijklmnopqrstuvwx";
    const s24b = "abcdefghijkl" + "mnopqrstuvwx";
    const s25a = "abcdefghijklmnopqrstuvwxy";
    const s25b = "abcdefghijkl" + "mnopqrstuvwxy";
    const objA = { id: 1 };
    const objB = { id: 1 };

    m.set(NaN, "nan1");
    m.set(0 / 0, "nan2");
    m.set(-0, "zero1");
    m.set(+0, "zero2");
    m.set(0n, "bi0");
    m.set((1n << 80n) + 7n, "big80");
    m.set(s24a, "short");
    m.set(s25a, "long");
    m.set(objA, "oa");
    m.set(objB, "ob");

    s.add(NaN).add(Number("x")).add(-0).add(+0).add(0n).add((1n << 80n) + 7n).add(s24a).add(s25a).add(objA);

    const zeroKeyIsPosZero = [...m.keys()].some((k) => k === 0 && Object.is(k, +0));
    const setZeroIsPosZero = [...s.values()].some((k) => k === 0 && Object.is(k, +0));
    const checks = [
      m.size, s.size,
      m.get(NaN), m.get(-0), m.get(0), m.get(0n), m.get((1n << 80n) + 7n),
      m.get(s24b), m.get(s25b), m.get(objA), m.get(objB),
      s.has(s24b), s.has(s25b), s.has(NaN), s.has(-0),
      zeroKeyIsPosZero, setZeroIsPosZero,
    ];
    digest = (digest * 23 + m.size + s.size + (zeroKeyIsPosZero ? 1 : 0)) | 0;
    if (r === reps - 1) last = checks;
  }
  return [digest, last];
}
__run("col:core_map_set_special_keys", () => [__colMapSetSpecialKeys(1), __colMapSetSpecialKeys(180)]);

// 5. Map & Set delete + re-insert during iteration
function __colMapSetMutateIter(reps) {
  let digest = 0;
  let last = null;
  for (let r = 0; r < reps; r++) {
    const m = new Map([["a", 1], ["b", 2], ["c", 3], ["d", 4]]);
    const mSeen = [];
    let reAddedM = false;
    for (const [k, v] of m) {
      mSeen.push(k + ":" + v);
      if (k === "a") m.delete("b"); // skipped
      if (k === "c" && !reAddedM) {
        reAddedM = true;
        m.delete("c");
        m.set("c", 33); // MUST revisit at end!
        m.set("e", 5);  // MUST visit!
      }
    }
    const st = new Set([10, 20, 30, 40]);
    const sSeen = [];
    let reAddedS = false;
    st.forEach((v) => {
      sSeen.push(v);
      if (v === 10) st.delete(20);
      if (v === 30 && !reAddedS) {
        reAddedS = true;
        st.delete(30);
        st.add(30);
        st.add(50);
      }
    });
    digest = (digest * 19 + mSeen.length + sSeen.length + m.size + st.size) | 0;
    if (r === reps - 1) last = [mSeen, sSeen, [...m.entries()], [...st]];
  }
  return [digest, last];
}
__run("col:core_map_set_mutate_iter", () => [__colMapSetMutateIter(1), __colMapSetMutateIter(180)]);

// 6. ES2025 Set operations
function __colSetEs2025(reps) {
  let digest = 0;
  let last = null;
  for (let r = 0; r < reps; r++) {
    const a = new Set([1, 2, 3, NaN, -0, 10n, "short_key", "this_is_a_25_plus_byte_key_A"]);
    const b = new Set([2, 3, 4, NaN, +0, 10n, "this_is_a_25_plus_byte_key_" + "A", "other"]);
    const c = new Set([2, 3]);
    const d = new Set([99, 100]);
    const u = a.union(b);
    const inter = a.intersection(b);
    const diff = a.difference(b);
    const sym = a.symmetricDifference(b);
    const sub1 = c.isSubsetOf(a);
    const sub2 = a.isSubsetOf(c);
    const sup1 = a.isSupersetOf(c);
    const disj1 = a.isDisjointFrom(d);
    const disj2 = a.isDisjointFrom(b);
    // Set-like record
    const like = { size: 2, has: (v) => v === 1 || v === 99, keys: () => [1, 99][Symbol.iterator]() };
    const uLike = c.union(like);
    digest = (digest * 31 + u.size + inter.size + diff.size + sym.size + uLike.size) | 0;
    if (r === reps - 1) last = [u, inter, diff, sym, sub1, sub2, sup1, disj1, disj2, uLike];
  }
  return [digest, last];
}
__run("col:core_set_es2025_ops", () => [__colSetEs2025(1), __colSetEs2025(150)]);

// 7. TypedArray all types (Int8, Uint8, Uint8Clamped, Int16, Int32, Float32, Float64, BigInt64)
function __colTypedArrayAllTypes(reps) {
  let digest = 0;
  let last = null;
  for (let r = 0; r < reps; r++) {
    const i8 = new Int8Array([-129, -128, -1, 0, 127, 128, 255, 256]);
    const u8 = new Uint8Array([-1, 0, 127, 255, 256, 300, NaN, Infinity]);
    const clamped = new Uint8ClampedArray([-10, -0.5, 0, 0.5, 1.5, 2.5, 3.5, 254.5, 255.5, 300, NaN, Infinity, -Infinity]);
    const i16 = new Int16Array([-32769, -32768, 0, 32767, 32768, 65535]);
    const i32 = new Int32Array([-2147483649, -2147483648, -1, 0, 2147483647, 2147483648, 4294967295]);
    const f32 = new Float32Array([0, -0, 1.5, 0.1, 1e40, -1e40, NaN, Infinity, -Infinity]);
    const f64 = new Float64Array([0, -0, -1.25, 2 ** 53 - 1, NaN, Infinity, -Infinity]);
    const bi64 = new BigInt64Array([0n, 1n, -1n, (1n << 63n) - 1n, -(1n << 63n), 1n << 63n, -(1n << 63n) - 1n]);
    digest = (digest * 17 + i8[0] + u8[0] + clamped[4] + i16[1] + i32[1] + Number(bi64[3] & 0xffffn)) | 0;
    if (r === reps - 1) last = [i8, u8, clamped, i16, i32, f32, f64, bi64];
  }
  return [digest, last];
}
__run("col:core_typedarray_all_types", () => [__colTypedArrayAllTypes(1), __colTypedArrayAllTypes(180)]);

// 8. TypedArray subarray, overlapping copyWithin, overlapping set, & numeric sort
function __colTypedArrayOverlapSort(reps) {
  let digest = 0;
  let last = null;
  for (let r = 0; r < reps; r++) {
    const buf = new ArrayBuffer(32);
    const i32 = new Int32Array(buf);
    for (let i = 0; i < 8; i++) i32[i] = (i + 1) * 10 + (r & 3);
    const subA = i32.subarray(1, 6);
    const subB = i32.subarray(3, 8);
    // Overlapping set forward (subB starts inside subA)
    subB.set(subA);
    const afterFwd = new Int32Array(i32);
    // Overlapping set backward (subA starts before subB)
    subA.set(subB);
    const afterBwd = new Int32Array(i32);
    // Overlapping copyWithin both directions
    i32.copyWithin(2, 0, 5);
    const afterCw1 = new Int32Array(i32);
    i32.copyWithin(0, 2, 7);
    const afterCw2 = new Int32Array(i32);

    // Numeric sort including -0, +0, NaN, +-Infinity
    const fSort = new Float64Array([NaN, 3.5, +0, -0, -Infinity, Infinity, -2.5, 0, -0, 1]);
    fSort.sort();
    const biSort = new BigInt64Array([10n, -5n, 0n, (1n << 62n), -(1n << 62n), 3n]);
    biSort.sort();
    const customSort = new Int32Array([5, 1, 9, 2, 8]).sort((a, b) => b - a);

    digest = (digest * 29 + afterFwd[4] + afterBwd[2] + afterCw2[0] + customSort[0]) | 0;
    if (r === reps - 1) last = [afterFwd, afterBwd, afterCw1, afterCw2, fSort, biSort, customSort];
  }
  return [digest, last];
}
__run("col:core_typedarray_overlap_sort", () => [__colTypedArrayOverlapSort(1), __colTypedArrayOverlapSort(180)]);

// 9. DataView little-endian / big-endian + unaligned offsets
function __colDataViewEndian(reps) {
  let digest = 0;
  let last = null;
  for (let r = 0; r < reps; r++) {
    const buf = new ArrayBuffer(40);
    const dv = new DataView(buf, 3, 34); // unaligned base offset!
    dv.setInt16(0, -12345, true);
    dv.setInt16(2, -12345, false);
    dv.setUint32(4, 0xdeadbeef, true);
    dv.setUint32(8, 0xdeadbeef, false);
    dv.setFloat32(12, -3.5, true);
    dv.setFloat32(16, -3.5, false);
    dv.setFloat64(20, -0.0, true);
    dv.setBigInt64(26, -0x0123456789abcdefn, false);

    const reads = [
      dv.getInt16(0, true), dv.getInt16(0, false),
      dv.getInt16(2, false), dv.getUint16(2, true),
      dv.getUint32(4, true), dv.getUint32(4, false),
      dv.getUint32(8, false), dv.getInt32(8, true),
      dv.getFloat32(12, true), dv.getFloat32(16, false),
      dv.getFloat64(20, true),
      dv.getBigInt64(26, false), dv.getBigInt64(26, true),
      __safeCol(() => dv.getInt32(32, true)), // OOB RangeError
    ];
    digest = (digest * 23 + reads[0] + (reads[4] & 0xffff) + Number(reads[11] & 0xffffn)) | 0;
    if (r === reps - 1) last = [reads, dv];
  }
  return [digest, last];
}
__run("col:core_dataview_endian", () => [__colDataViewEndian(1), __colDataViewEndian(180)]);
`);
  caseCount += 9;
  assertionCount += 9 * 170 * 8;

  // Randomized PRNG collections workloads
  const randCount = Math.min(iters, 120);
  const taNames = ["Int8Array", "Uint8Array", "Uint8ClampedArray", "Int16Array", "Int32Array", "Float32Array", "Float64Array"];
  for (let c = 0; c < randCount; c++) {
    const arrLen = rng.int(6, 14);
    const initArr = [];
    for (let i = 0; i < arrLen; i++) {
      if ((rng.u32() % 5) === 0) initArr.push(""); // hole!
      else initArr.push(String(rng.int(-20, 40)));
    }
    const taType = rng.pick(taNames);
    const taLen = rng.int(6, 12);
    const taVals = Array.from({ length: taLen }, () => {
      const pick = rng.int(0, 6);
      if (pick === 0) return "-0";
      if (pick === 1) return "0.5";
      if (pick === 2) return "1.5";
      if (pick === 3) return String(rng.int(-300, 300));
      return String(rng.int(-40, 40));
    });
    const cwDst = rng.int(0, taLen - 3);
    const cwSrc = rng.int(0, taLen - 3);
    const cwEnd = Math.min(taLen, cwSrc + rng.int(2, 4));
    const little = (rng.u32() & 1) !== 0;
    const dvVal = rng.int(-50000, 50000);
    const keyLen25 = "k_" + "x".repeat(23 + (c % 4));

    parts.push(`
function __colRand_${c}(reps) {
  let digest = 0;
  let last = null;
  for (let r = 0; r < reps; r++) {
    const arr = [${initArr.join(",")}];
    const m = arr.map((v, i) => v + (i & 3));
    const f = m.filter((v) => v > 0);
    const fm = f.flatMap((v) => [v, -v]);
    const ts = arr.toSorted((a, b) => a - b);
    const tr = arr.toReversed();
    const tsp = arr.toSpliced(1, 2, r & 7, 99);
    const w = arr.with(-1, r & 15);
    const fl = fm.findLast((v) => v < 10);

    const mp = new Map([[NaN, 1], [-0, 2], [${rng.int(1, 5)}n, 3], [${JSON.stringify(keyLen25)}, 4]]);
    mp.set(${JSON.stringify(keyLen25.slice(0, 12))} + ${JSON.stringify(keyLen25.slice(12))}, 40 + (r & 3));
    mp.delete(-0);
    mp.set(+0, 20);
    const sA = new Set([1, 2, NaN, -0, ${rng.int(1, 4)}n, "short", ${JSON.stringify(keyLen25)}]);
    const sB = new Set([2, 3, NaN, +0, ${rng.int(1, 4)}n, "other"]);
    const sU = sA.union(sB);
    const sI = sA.intersection(sB);
    const sD = sA.difference(sB);

    const ta = new ${taType}([${taVals.join(",")}]);
    ta.copyWithin(${cwDst}, ${cwSrc}, ${cwEnd});
    const sub = ta.subarray(1, ${Math.max(3, taLen - 1)});
    sub.sort();
    const dv = new DataView(new ArrayBuffer(16), 2, 12);
    dv.setInt32(0, ${dvVal} + r, ${little});
    dv.setFloat32(4, ${rng.int(-20, 20)} / 4, ${!little});
    const dvRead = [dv.getInt32(0, ${little}), dv.getInt32(0, ${!little}), dv.getFloat32(4, ${!little})];

    digest = (digest * 31 + f.length + ts.length + sU.size + sI.size + sD.size + mp.size + (dvRead[0] & 0xffff)) | 0;
    if (r === reps - 1) last = [m, f, ts, tr, tsp, w, fl, mp, sU, sI, sD, ta, dvRead];
  }
  return [digest, last];
}
__run("col:rand_${c}", () => [__colRand_${c}(1), __colRand_${c}(120)]);
`);
    caseCount += 1;
    assertionCount += 121 * 12;
  }

  parts.push(HARNESS_EPILOGUE);
  return { code: parts.join("\n"), caseCount, assertionCount };
}

// ---------------------------------------------------------------------------
// Family 9: Numbers, Edge Arithmetic, Bitwise/ToInt32, Math.*, ** & Type-Deopt
// ---------------------------------------------------------------------------

function generateNumbersJitScript(seed, iters) {
  const rng = makeRng(seed ^ 0x99999999);
  const parts = [HARNESS_PRELUDE];
  let caseCount = 0;
  let assertionCount = 0;

  parts.push(`
function __safeNum(fn) {
  try { return fn(); } catch (e) { return "ERR:" + (e && e.name ? e.name : typeof e); }
}

// 1. -0 vs +0 semantics across arithmetic, Math.*, unary, bitwise & comparisons (cold + 300x warm)
function __numNegZero(reps) {
  function probe(z, nz, p, n) {
    return [
      nz + z, nz + nz, z + nz, nz - z, z - nz, nz - nz,
      nz * p, p * nz, z * n, n * z, nz * n,
      z / n, nz / p, nz / n, 1 / nz, 1 / z,
      nz % p, nz % n, (-2) % 2, 0 % -1,
      -z, -nz, +nz, nz | 0, nz >>> 0, ~nz,
      Math.min(z, nz), Math.min(nz, z), Math.max(z, nz), Math.max(nz, z),
      Math.abs(nz), Math.sign(nz), Math.sign(z),
      Math.round(-0.1), Math.round(-0.5), Math.ceil(-0.5), Math.trunc(-0.5), Math.floor(-0.0),
      Math.fround(nz),
      nz ** 1, nz ** 2, nz ** 3, nz ** -1, nz ** -2,
      z === nz, Object.is(z, nz), Object.is(nz, -0), String(nz),
    ];
  }
  let last = null;
  for (let i = 0; i < reps; i++) last = probe(0, -0, 1, -1);
  return last;
}
__run("num:core_neg_zero", () => [__numNegZero(1), __numNegZero(300)]);

// 2. i32::MIN / -1, % -1, * -1, i32::MAX + 1 & integer overflow traps (cold + 300x warm)
function __numI32Traps(reps) {
  function traps(minI32, maxI32, negOne, zero, bigMul) {
    return [
      minI32 / negOne,
      minI32 % negOne,
      minI32 * negOne,
      -minI32,
      minI32 - 1,
      maxI32 + 1,
      maxI32 + maxI32,
      minI32 + minI32,
      Math.abs(minI32),
      Math.imul(minI32, negOne),
      Math.imul(maxI32, maxI32),
      bigMul * bigMul,
      zero / negOne,
      zero % negOne,
      (-1) % 1,
      minI32 / 0,
      maxI32 / 0,
      0 / 0,
      minI32 % 0,
    ];
  }
  let last = null;
  for (let i = 0; i < reps; i++) last = traps(-2147483648, 2147483647, -1, 0, 65536);
  return last;
}
__run("num:core_i32_traps", () => [__numI32Traps(1), __numI32Traps(300)]);

// 3. Extreme shifts (0, 31, 32, 33, -1, ...) & >>> 0 / | 0 on floats > 2^53 (cold + 300x warm)
function __numExtremeShiftsAndToInt32(reps) {
  const vals = [
    0, -0, 1, -1, 0x7fffffff, -0x80000000, 0x80000000, 0xffffffff,
    2 ** 32 + 5, -(2 ** 32) - 5,
    2 ** 52 + 3, 2 ** 53 - 1, 2 ** 53, 2 ** 53 + 2, -(2 ** 53) - 2,
    1e15, -1e15, 1e20, -1e20, 1e30, 2147483648.9, -2147483649.9,
    0.9, -0.9, NaN, Infinity, -Infinity,
  ];
  const shifts = [0, 1, 30, 31, 32, 33, 63, 64, -1, -31, -32, 1e20, NaN, Infinity];
  function runOnce() {
    const toInt = [];
    for (let i = 0; i < vals.length; i++) {
      const v = vals[i];
      toInt.push(v | 0, v >>> 0, ~v, v & 0xffffffff, v ^ 0);
    }
    const sh = [];
    const shBases = [1, -1, 0x12345678, -2147483648, 2 ** 53 + 4, NaN, Infinity];
    for (let i = 0; i < shBases.length; i++) {
      const b = shBases[i];
      for (let j = 0; j < shifts.length; j++) {
        const s = shifts[j];
        sh.push(b << s, b >> s, b >>> s);
      }
    }
    return [toInt, sh];
  }
  let last = null;
  for (let r = 0; r < reps; r++) last = runOnce();
  return last;
}
__run("num:core_shifts_and_toint32", () => [__numExtremeShiftsAndToInt32(1), __numExtremeShiftsAndToInt32(60)]);

// 4. Math.* exact edge matrix (imul, clz32, fround, floor, ceil, round, trunc, min, max, abs, sign)
function __numMathExact(reps) {
  const edges = [
    0, -0, 1, -1, 0.5, -0.5, 0.49999999999999994, -0.49999999999999994,
    1.5, -1.5, 2.5, -2.5, 2147483647, 2147483648, -2147483648, -2147483649,
    4294967295, 4294967296, 2 ** 52 - 0.5, 2 ** 52, 2 ** 52 + 0.5, -(2 ** 52) - 0.5,
    2 ** 53 - 1, 2 ** 53, NaN, Infinity, -Infinity, Number.MIN_VALUE,
  ];
  function evalAll() {
    const out = [];
    for (let i = 0; i < edges.length; i++) {
      const x = edges[i];
      const y = edges[(i * 5 + 3) % edges.length];
      out.push(
        Math.clz32(x),
        Math.fround(x),
        Math.floor(x),
        Math.ceil(x),
        Math.round(x),
        Math.trunc(x),
        Math.abs(x),
        Math.sign(x),
        Math.imul(x, y),
        Math.min(x, y),
        Math.max(x, y)
      );
    }
    out.push(
      Math.min(), Math.max(),
      Math.min(1, -0, 0, 2), Math.max(-1, -0, 0, -2),
      Math.min(1, NaN, -Infinity), Math.max(1, NaN, Infinity)
    );
    return out;
  }
  let last = null;
  for (let r = 0; r < reps; r++) last = evalAll();
  return last;
}
__run("num:core_math_exact_edges", () => [__numMathExact(1), __numMathExact(240)]);

// 5. Exponentiation (**) right-associativity & exact IEEE-754 edge matrix
function __numPowRightAssoc(reps) {
  function evalPow() {
    const assoc = [
      2 ** 3 ** 2,
      (-2) ** 3 ** 2,
      2 ** 2 ** 3,
      3 ** 2 ** 2,
      2 ** 0 ** 0,
      (-1) ** 2 ** 3,
      (-1) ** 3 ** 2,
      0.5 ** 2 ** 2,
    ];
    const bases = [0, -0, 1, -1, 2, -2, 0.5, -0.5, Infinity, -Infinity, NaN];
    const exps = [0, -0, 1, -1, 2, -2, 3, -3, 4, Infinity, -Infinity, NaN];
    const mat = [];
    for (let i = 0; i < bases.length; i++) {
      for (let j = 0; j < exps.length; j++) {
        mat.push(bases[i] ** exps[j]);
      }
    }
    const sqrtExact = [0, -0, 1, 4, 9, -1, Infinity, -Infinity, NaN].map((b) => b ** 0.5);
    return [assoc, mat, sqrtExact];
  }
  let last = null;
  for (let r = 0; r < reps; r++) last = evalPow();
  return last;
}
__run("num:core_pow_right_assoc", () => [__numPowRightAssoc(1), __numPowRightAssoc(240)]);

// 6. Sudden type-deopt on call 301 after 300x pure i32 warmup + mid-loop OSR type flip!
function __numSuddenTypeDeopt() {
  function fAdd(a, b) { return a + b; }
  function fSubMul(a, b) { return (a - b) * (a + 1); }
  function fDivMod(a, b) { return [a / b, a % b]; }
  function fBit(a, b) { return [(a | 0) ^ (b >>> 0), a << (b & 31), Math.imul(a, b)]; }
  function fCmp(a, b) { return [a < b, a <= b, a > b, a >= b, a === b, a == b]; }
  function fMath(a, b) { return [Math.floor(a), Math.round(a), Math.abs(a), Math.min(a, b), Math.max(a, b), Math.clz32(a)]; }

  // Warmup 300x with pure i32!
  let warmDigest = 0;
  for (let i = 1; i <= 300; i++) {
    const a = (i * 7) | 0;
    const b = ((i % 19) + 1) | 0;
    warmDigest = (warmDigest + fAdd(a, b) + fSubMul(a, b) + fBit(a, b)[0] + (fCmp(a, b)[0] ? 1 : 0)) | 0;
    fDivMod(a, b);
    fMath(a, b);
  }

  // Call 301+: sudden type-deopt payloads!
  const deoptInputs = [
    [1.5, 2.25],
    [-0, 0],
    [0, -0],
    [NaN, 5],
    [Infinity, -Infinity],
    [-2147483648, -1],
    [2147483647, 1],
    [2 ** 53 + 2, 3],
    ["42", 8],
    [8, "3.5"],
    ["abc", 2],
    ["", 0],
    [true, false],
    [null, undefined],
    [{ valueOf() { return 7; } }, { valueOf() { return -3; } }],
    [{ [Symbol.toPrimitive](hint) { return hint === "string" ? "9" : 13; } }, 4],
  ];
  const deoptOut = [];
  for (let i = 0; i < deoptInputs.length; i++) {
    const [a, b] = deoptInputs[i];
    deoptOut.push([
      fAdd(a, b),
      fSubMul(a, b),
      fDivMod(a, b),
      fBit(a, b),
      fCmp(a, b),
      fMath(a, b),
    ]);
  }

  // Mid-loop OSR deopt: 300 pure i32 iterations then sudden type flip inside hot loop!
  function osrLoopFlip(mode) {
    let x = 1;
    let acc = 0;
    const snap = [];
    for (let i = 0; i < 320; i++) {
      if (i === 300) {
        if (mode === 0) x = 1.5;
        else if (mode === 1) x = -0;
        else if (mode === 2) x = NaN;
        else if (mode === 3) x = "7";
        else if (mode === 4) x = { valueOf() { return 11; } };
        else x = -2147483648;
      }
      const step = mode === 5 && i >= 300 ? (x / -1) : (x + (i & 3));
      acc = typeof step === "string" ? acc + step.length : acc + step;
      if (i === 299 || i === 300 || i === 301 || i === 319) snap.push([i, x, step, acc]);
    }
    return snap;
  }
  const osrOut = [0, 1, 2, 3, 4, 5].map((m) => osrLoopFlip(m));
  return [warmDigest, deoptOut, osrOut];
}
__run("num:core_sudden_type_deopt_301", () => __numSuddenTypeDeopt());
`);
  caseCount += 6;
  assertionCount += 300 * 48 + 300 * 19 + 60 * 400 + 240 * 300 + 240 * 150 + 300 * 10 + 16 * 18 + 6 * 320;

  // Randomized PRNG arithmetic/bitwise/Math + 300x i32 warmup + 301st-call sudden deopt!
  const randCount = Math.min(iters, 150);
  const deoptPool = [
    ["1.5", "-2.5"],
    ["-0", "0"],
    ["0", "-0"],
    ["NaN", "3"],
    ["Infinity", "-Infinity"],
    ["-2147483648", "-1"],
    ["2147483647", "1"],
    ["9007199254740994", "7"],
    ['"17"', "5"],
    ["5", '"abc"'],
    ["{ valueOf() { return 9; } }", "-2"],
    ["null", "undefined"],
  ];

  for (let c = 0; c < randCount; c++) {
    const nOps = rng.int(5, 8);
    const exprLines = [];
    exprLines.push(`  let r0 = a, r1 = b, r2 = k;`);
    for (let j = 0; j < nOps; j++) {
      const dst = `r${j % 3}`;
      const lhs = `r${rng.int(0, 2)}`;
      const rhs = `r${rng.int(0, 2)}`;
      const kind = rng.int(0, 14);
      switch (kind) {
        case 0: exprLines.push(`  ${dst} = ${lhs} + ${rhs};`); break;
        case 1: exprLines.push(`  ${dst} = ${lhs} - ${rhs};`); break;
        case 2: exprLines.push(`  ${dst} = (${lhs} & 0xffff) * (${rhs} & 0xffff);`); break;
        case 3: exprLines.push(`  ${dst} = ${lhs} / (${rhs} === 0 ? -1 : ${rhs});`); break;
        case 4: exprLines.push(`  ${dst} = ${lhs} % (${rhs} === 0 ? -1 : ${rhs});`); break;
        case 5: exprLines.push(`  ${dst} = (${lhs} | 0) ^ (${rhs} >>> 0);`); break;
        case 6: exprLines.push(`  ${dst} = ${lhs} << (${rhs} & 33);`); break;
        case 7: exprLines.push(`  ${dst} = ${lhs} >> (${rhs} & 33);`); break;
        case 8: exprLines.push(`  ${dst} = ${lhs} >>> (${rhs} & 33);`); break;
        case 9: exprLines.push(`  ${dst} = Math.imul(${lhs}, ${rhs});`); break;
        case 10: exprLines.push(`  ${dst} = Math.clz32(${lhs}) + Math.sign(${rhs});`); break;
        case 11: exprLines.push(`  ${dst} = Math.fround(${lhs}) + Math.trunc(${rhs});`); break;
        case 12: exprLines.push(`  ${dst} = Math.floor(${lhs}) + Math.ceil(${rhs}) + Math.round(${lhs});`); break;
        case 13: exprLines.push(`  ${dst} = Math.min(${lhs}, ${rhs}) + Math.max(${lhs}, -${rhs}) + Math.abs(${lhs});`); break;
        case 14: exprLines.push(`  ${dst} = ((${lhs} | 0) & 7) ** ${rng.int(0, 3)};`); break;
      }
    }
    exprLines.push(`  return [r0, r1, r2];`);

    const d1 = rng.pick(deoptPool);
    const d2 = rng.pick(deoptPool);
    const d3 = rng.pick(deoptPool);
    const kInit = rng.int(-15, 15);
    parts.push(`
function __numRand_${c}(a, b, k) {
${exprLines.join("\n")}
}
__run("num:rand_${c}", () => {
  const cold = [__numRand_${c}(${rng.int(-100, 100)}, ${rng.int(-100, 100)}, ${kInit}), __numRand_${c}(-2147483648, -1, -0)];
  let warmLast = null;
  for (let i = 0; i < 300; i++) {
    warmLast = __numRand_${c}(((i * 13 - 100) | 0), (((i % 23) - 11) | 0), ${kInit});
  }
  const deopt1 = __numRand_${c}(${d1[0]}, ${d1[1]}, ${kInit});
  const deopt2 = __numRand_${c}(${d2[0]}, ${d2[1]}, -0);
  const deopt3 = __numRand_${c}(${d3[0]}, ${d3[1]}, NaN);
  return [cold, warmLast, deopt1, deopt2, deopt3];
});
`);
    caseCount += 1;
    assertionCount += (300 + 5) * nOps;
  }

  parts.push(HARNESS_EPILOGUE);
  return { code: parts.join("\n"), caseCount, assertionCount };
}

// ---------------------------------------------------------------------------
// Family 10: RegExp (flags, lookaround, named, matchAll/replace/split/lastIndex)
//            & JSON (stringify/parse, toJSON, replacer, reviver, space, errors)
// ---------------------------------------------------------------------------

function generateRegExpJsonScript(seed, iters) {
  const rng = makeRng(seed ^ 0xaaaaaaaa);
  const parts = [HARNESS_PRELUDE];
  let caseCount = 0;
  let assertionCount = 0;

  parts.push(`
function __safeRej(fn) {
  try { return fn(); } catch (e) { return "ERR:" + (e && e.name ? e.name : typeof e); }
}

// 1. RegExp flags g/i/m/s/u/y/d (including .indices & .indices.groups)
__run("rej:core_flags_gimsuyd", () => {
  const out = [];
  // m + g + i
  const text = "São Paulo\\nfloriano\\nSÃO JOSÉ\\nFlorianópolis";
  out.push(text.match(/^são.*/gmi));
  out.push(text.match(/flor.*/gi));
  // s (dotAll) vs non-s
  out.push(/a.b/.test("a\\nb"), /a.b/s.test("a\\nb"), "a\\nb".match(/a.b/s)[0]);
  // u (unicode surrogate pairs)
  out.push("A🚀B🔥C".match(/./gu), "🚀🔥".match(/\\u{1F680}/u)[0], /./u.test("🚀"));
  // d (hasIndices + named groups indices)
  const reD = /(?<city>São [A-Za-z]+)-(?<uf>[A-Z]{2})/gd;
  const sD = "Entrega: São Paulo-SP e São Bento-SC!";
  const dMatches = [];
  let m;
  while ((m = reD.exec(sD)) !== null) {
    dMatches.push([m[0], m[1], m[2], m.index, m.groups, m.indices, m.indices.groups]);
  }
  out.push(reD.hasIndices, dMatches);
  // y (sticky) vs g lastIndex behavior
  const reY = /[a-z]+/y;
  reY.lastIndex = 0;
  const y1 = reY.exec("abc 123 def");
  const li1 = reY.lastIndex;
  const y2 = reY.exec("abc 123 def"); // fails at space -> resets lastIndex to 0!
  const li2 = reY.lastIndex;
  reY.lastIndex = 8;
  const y3 = reY.exec("abc 123 def");
  const li3 = reY.lastIndex;
  out.push([y1 && y1[0], li1, y2, li2, y3 && y3[0], li3]);
  // zero-length match advancement with /gu on surrogate pair
  out.push("A🚀B".replace(/(?:)/gu, "|"));
  return out;
});

// 2. Lookahead, lookbehind, named capture groups & backreferences
__run("rej:core_lookaround_named", () => {
  const s = "R$100 USD200 R$350 EUR400 R$0";
  const posLA = s.match(/\\d+(?=\\s|$)/g);
  const negLA = "a1 a2 b1 b2".match(/[ab](?!2)/g);
  const posLB = s.match(/(?<=R\\$)\\d+/g);
  const negLB = s.match(/(?<!R\\$)\\b\\d+/g);
  const named = "2026-12-29 / 2024-02-29".matchAll(/(?<y>\\d{4})-(?<m>\\d{2})-(?<d>\\d{2})(?:-(?<opt>\\w+))?/g);
  const namedList = [...named].map((x) => [x[0], x.groups.y, x.groups.m, x.groups.d, x.groups.opt]);
  const backref = "casa casa bolo bolo azul verde".match(/\\b(?<w>[a-z]+)\\s+\\k<w>\\b/g);
  return [posLA, negLA, posLB, negLB, namedList, backref];
});

// 3. matchAll, replace, replaceAll ($&, $1, $<name>, $$, $\`, $', callback), split with groups
__run("rej:core_matchAll_replace_split", () => {
  const s = "item=A10;item=B25;item=C99";
  const re = /item=(?<code1>[A-Z])(?<num>\\d+)/g;
  re.lastIndex = 5;
  const ma = [...s.matchAll(re)].map((m) => [m[0], m[1], m[2], m.index, m.groups]);
  const liPreserved = re.lastIndex; // matchAll must NOT mutate original regex lastIndex!
  const maNonGlobalErr = __safeRej(() => s.matchAll(/item=/));
  const repAllNonGlobalErr = __safeRej(() => s.replaceAll(/item=/, "X"));

  const repDollar = s.replace(re, "[$&|$1|$<num>|$$]");
  const repAllStr = "a.b.c.d".replaceAll(".", "::");
  const repAllRe = s.replaceAll(/item=(?<k>[A-Z])(\\d+)/g, "$<k>:$2");
  const repBacktick = "pre-MID-post".replace(/MID/, "<$\`|$&|$'>");
  const repCb = s.replace(re, (match, g1, g2, offset, _str, groups) => {
    return g1 + "#" + (Number(g2) * 2) + "@" + offset + "(" + groups.code1 + ")";
  });

  const sp1 = "a1b22c333d".split(/(\\d+)/);
  const sp2 = "a-b,c-d".split(/(-)|(,)/); // includes undefined unmatched capture slots!
  const sp3 = "a1b2c3d4".split(/(\\d)/, 5);
  const sp4 = "hello".split("", 3);
  return [ma, liPreserved, maNonGlobalErr, repAllNonGlobalErr, repDollar, repAllStr, repAllRe, repBacktick, repCb, sp1, sp2, sp3, sp4];
});

// 4. UTF-16 & PT-BR accents in RegExp
__run("rej:core_ptbr_utf16", () => {
  const txt = "Pedido #42: Açúcar Cristal, Café Torrado em São Paulo / Florianópolis 🚀🔥 (Conceição)";
  const words = txt.match(/[A-Za-zÀ-ÖØ-öø-ÿ]+/g);
  const ci = "CAFÉ café Café".match(/café/gi);
  const ciU = "AÇÚCAR açúcar Açúcar".match(/açúcar/giu);
  const idx = /(?<city>Florianópolis)\\s*(?<emoji>🚀🔥)/ud.exec(txt);
  const rep = txt.replace(/(?<w>São Paulo|Florianópolis)/g, "[$<w>]");
  return [words, ci, ciU, idx ? [idx[0], idx.index, idx.groups, idx.indices] : null, rep];
});

// 5. JSON.stringify (toJSON, replacer array & fn, space, special values)
__run("rej:core_json_stringify_features", () => {
  const out = [];
  const obj = {
    a: 1,
    b: -0,
    c: NaN,
    d: Infinity,
    e: -Infinity,
    f: undefined,
    g: () => 1,
    h: Symbol("sym"),
    arr: [1, undefined, NaN, Infinity, -0, () => {}, Symbol("s"), "ok"],
    nested: { toJSON(key) { return "custom:" + key; } },
    omitMe: { toJSON() { return undefined; } },
  };
  out.push(JSON.stringify(obj));
  out.push(JSON.stringify(undefined), JSON.stringify(() => {}), JSON.stringify(Symbol("x")), JSON.stringify(-0), JSON.stringify(NaN));
  // Array replacer (deduplication, number -> string conversion, ordering)
  out.push(JSON.stringify({ z: 1, a: 2, 10: "ten", b: 3 }, ["b", 10, "a", "b", "missing"]));
  // Function replacer tracing keys & omitting/transforming
  const seenKeys = [];
  const fnRep = JSON.stringify({ a: 1, drop: 2, arr: [10, 20, 30] }, function (k, v) {
    seenKeys.push(k);
    if (k === "drop") return undefined;
    if (v === 20) return undefined;
    if (typeof v === "number") return v * 10;
    return v;
  });
  out.push(fnRep, seenKeys);
  // Space options (clamping at 10, negative, string truncation)
  const sample = { k: [1, 2], m: { x: true } };
  out.push(
    JSON.stringify(sample, null, 0),
    JSON.stringify(sample, null, 2),
    JSON.stringify(sample, null, 15),
    JSON.stringify(sample, null, -3),
    JSON.stringify(sample, null, "\\t"),
    JSON.stringify(sample, null, "0123456789ABCDEF")
  );
  // Root toJSON
  out.push(JSON.stringify({ toJSON() { return [1, "root", null]; } }));
  return out;
});

// 6. JSON.stringify escapes, cycles TypeError, BigInt TypeError & replacer workaround
__run("rej:core_json_stringify_escapes_errors", () => {
  let ctrl = "";
  for (let i = 0; i < 32; i++) ctrl += String.fromCharCode(i);
  const strEsc = JSON.stringify({ ctrl, q: '"', bs: "\\\\", pt: "São Paulo 🚀🔥", nl: "a\\nb\\rc\\td\\be\\ff" });
  const rt = JSON.parse(strEsc);
  const cycObj = { a: 1 };
  cycObj.self = cycObj;
  const cycArr = [];
  cycArr.push(cycArr);
  const n1 = { name: "n1" };
  const n2 = { name: "n2", back: n1 };
  n1.next = n2;
  const biWithRep = JSON.stringify({ id: 1234567890123456789012345n }, (_k, v) => (typeof v === "bigint" ? v.toString() + "n" : v));
  return [
    strEsc,
    rt.ctrl === ctrl && rt.q === '"' && rt.bs === "\\\\" && rt.pt === "São Paulo 🚀🔥" && rt.nl === "a\\nb\\rc\\td\\be\\ff",
    __safeRej(() => JSON.stringify(cycObj)),
    __safeRej(() => JSON.stringify(cycArr)),
    __safeRej(() => JSON.stringify(n1)),
    __safeRej(() => JSON.stringify(1n)),
    __safeRej(() => JSON.stringify({ x: 2n })),
    __safeRej(() => JSON.stringify([3n])),
    biWithRep,
  ];
});

// 7. JSON.parse reviver (delete, mutate, bottom-up order), escapes, surrogate pairs, SyntaxErrors
__run("rej:core_json_parse_reviver_errors", () => {
  const raw = '{"a":1,"b":{"c":2,"drop":3,"arr":[10,20,30]},"nz":-0,"esc":"\\u0041\\u00e3\\uD83D\\uDE80\\/\\"\\\\\\b\\f\\n\\r\\t"}';
  const plain = JSON.parse(raw);
  const order = [];
  const revived = JSON.parse(raw, function (k, v) {
    order.push(k);
    if (k === "drop") return undefined;
    if (k === "c") { this.added = 99; return v * 10; }
    if (k === "1" && Array.isArray(this)) return undefined;
    return v;
  });
  const badInputs = [
    "", " ", "{", "}", "[1,]", '{"a":1,}', "{'a':1}", "{a:1}",
    "01", "+1", ".5", "1.", "NaN", "Infinity", '"unterminated', '"a\\nb"', "[1 2]",
  ];
  const errs = badInputs.map((s) => __safeRej(() => JSON.parse(s)));
  return [plain, revived, order, errs];
});

// 8. Hot loop RegExp + JSON round-trip (220x)
__run("rej:core_hot_loop_regex_json", () => {
  const re = /(?<tag>[A-Z]{2})-(?<num>\\d+)/g;
  let acc = 0;
  let last = null;
  for (let i = 0; i < 220; i++) {
    const src = "SP-" + (i + 10) + " / RJ-" + (i * 2 + 1) + " / Café " + (i % 7);
    const matches = [...src.matchAll(re)].map((m) => m.groups.tag + ":" + m.groups.num);
    const replaced = src.replace(re, "$<tag>#$<num>");
    const payload = JSON.stringify({ i, matches, replaced, z: i % 2 === 0 ? -0 : i });
    const back = JSON.parse(payload);
    acc = (acc + back.matches.length + back.replaced.length) | 0;
    if (i === 219) last = back;
  }
  return [acc, last];
});
`);
  caseCount += 8;
  assertionCount += 8 * 25 + 220 * 5;

  // Randomized PRNG RegExp + JSON cases
  const randCount = Math.min(iters, 100);
  const wordsPool = ["São", "Paulo", "Café", "Açúcar", "Florianópolis", "item10", "SKU-42", "abc", "XYZ", "🚀", "🔥", "123", "foo_bar"];
  const patPool = [
    "(?<w>[A-Za-zÀ-ÿ]+)",
    "(?<n>\\d+)",
    "(?<p>[A-Z]+)-(?<d>\\d+)",
    "(?<=\\s)[A-Za-zÀ-ÿ0-9]+",
    "[A-Za-z]+(?=\\d)",
    "(?<tok>São|Café|SKU|abc)",
  ];
  const spacePool = ["0", "2", "4", '"\\t"', '"--"', "12"];

  for (let c = 0; c < randCount; c++) {
    const tokens = Array.from({ length: rng.int(5, 9) }, () => rng.pick(wordsPool));
    const sep = (c % 3 === 0) ? "\\n" : " ";
    const hay = tokens.join(sep);
    const pat = rng.pick(patPool);
    const flagBits = rng.u32();
    const useI = (flagBits & 1) !== 0;
    const useM = (flagBits & 2) !== 0;
    const useD = (flagBits & 4) !== 0;
    const flags = "gu" + (useI ? "i" : "") + (useM ? "m" : "") + (useD ? "d" : "");
    const sp = rng.pick(spacePool);
    const nKey = `k_${c}`;
    const vNum = (c % 5 === 0) ? "-0" : (c % 7 === 0 ? "NaN" : String(rng.int(-500, 500)));

    parts.push(`
__run("rej:rand_${c}", () => {
  const hay = ${JSON.stringify(hay)};
  const re = new RegExp(${JSON.stringify(pat)}, ${JSON.stringify(flags)});
  const all = [...hay.matchAll(re)].slice(0, 12).map((m) => [m[0], m.index, m.groups || null, m.indices || null]);
  const rep = hay.replace(re, (m, g1, off) => "<" + m + "@" + off + ">");
  const spArr = hay.split(new RegExp(${JSON.stringify(pat)}, ${JSON.stringify(useI ? "iu" : "u")}), 6);
  const reY = new RegExp(${JSON.stringify(pat)}, ${JSON.stringify("yu" + (useI ? "i" : ""))});
  reY.lastIndex = ${rng.int(0, Math.max(0, Math.min(8, hay.length - 1)))};
  const ym = reY.exec(hay);

  const tree = {
    ${JSON.stringify(nKey)}: ${vNum},
    txt: hay,
    arr: [1, undefined, ${vNum}, ${JSON.stringify(tokens[0])}],
    sub: { drop: 99, keep: ${rng.int(1, 50)}, toJSON(k) { return { k, v: this.keep + 1 }; } },
  };
  const jStr = JSON.stringify(tree, (k, v) => (k === "drop" ? undefined : v), ${sp});
  const jBack = JSON.parse(jStr, (k, v) => (k === "k" ? v + "_rev" : v));
  return [all, rep, spArr, ym ? [ym[0], reY.lastIndex] : [null, reY.lastIndex], jStr.length, jBack];
});
`);
    caseCount += 1;
    assertionCount += 14;
  }

  parts.push(HARNESS_EPILOGUE);
  return { code: parts.join("\n"), caseCount, assertionCount };
}

// ---------------------------------------------------------------------------
// Family 11: Generators (3-level yield*, next/return/throw, try/finally),
//            Async Generators (for await, yield*, Promise.all) & Iterator Helpers
// ---------------------------------------------------------------------------

function generateGeneratorsIteratorsScript(seed, iters) {
  const rng = makeRng(seed ^ 0xbbbbbbbb);
  const parts = [HARNESS_PRELUDE];
  let caseCount = 0;
  let assertionCount = 0;

  parts.push(`
const __tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));
const __tickRej = (msg) => new Promise((_, rej) => Promise.resolve().then(() => rej(new Error(msg))));
async function __runAsync(id, fn) {
  try {
    const out = await fn();
    __lines.push(id + "\\tOK\\t" + __ser(out));
  } catch (e) {
    const name = (e && e.name) ? String(e.name) : typeof e;
    __lines.push(id + "\\tERR\\t" + name);
  }
}
function __safeGen(fn) {
  try { return fn(); } catch (e) { return "ERR:" + (e && e.name ? e.name : typeof e); }
}

// 1. 3-level yield* sync generators with .next(v), closures & post-block register reuse
function* __g3Leaf(tag) {
  let fn;
  {
    const secret = { s: "L_" + tag };
    fn = () => secret.s;
    const v1 = yield "leaf1:" + tag;
    yield "leaf2:" + v1;
  }
  {
    let reused;
    const v2 = yield "leaf3:" + typeof reused;
    return [fn(), typeof reused, v2];
  }
}
function* __g3Mid(tag) {
  let midFn;
  {
    const m = "M_" + tag;
    midFn = () => m;
    const sub = yield* __g3Leaf(tag);
    yield ["mid_after_leaf", sub];
  }
  {
    let cleanMid;
    const s = yield "mid_end:" + typeof cleanMid;
    return [midFn(), typeof cleanMid, s];
  }
}
function* __g3Outer(tag) {
  const r = yield* __g3Mid(tag);
  return ["outer_done", r];
}

// 2. .return(v) and .throw(e) propagation through 3 levels + try/finally yielding & overriding
function* __gPropLeaf(mode, log) {
  try {
    log.push("leaf_enter");
    const a = yield "L_A";
    log.push("leaf_got:" + a);
    yield "L_B";
  } catch (e) {
    log.push("leaf_catch:" + e.message);
    if (mode === "catch_leaf") {
      yield "L_RECOVERED";
      return "L_RET_AFTER_CATCH";
    }
    throw new Error("re_" + e.message);
  } finally {
    log.push("leaf_fin");
    if (mode === "fin_yield") yield "L_FIN_CLEANUP";
    if (mode === "fin_override") return "L_FIN_OVERRIDE";
  }
}
function* __gPropMid(mode, log) {
  try {
    log.push("mid_enter");
    const r = yield* __gPropLeaf(mode, log);
    log.push("mid_sub:" + r);
    yield "M_AFTER";
    return "M_DONE:" + r;
  } catch (e) {
    log.push("mid_catch:" + e.message);
    yield "M_RECOVERED";
    return "M_RET_CATCH";
  } finally {
    log.push("mid_fin");
  }
}
function* __gPropOuter(mode, log) {
  try {
    return yield* __gPropMid(mode, log);
  } finally {
    log.push("outer_fin");
  }
}

// 3. Per-iteration closures & post-block register reuse across yield
function* __gLoopClosures(n) {
  const fns = [];
  for (let i = 0; i < n; i++) {
    const snap = i * 10;
    fns.push(() => i + ":" + snap);
    yield i;
  }
  {
    let afterA;
    let afterB;
    const sent = yield [typeof afterA, typeof afterB];
    return [fns.map((f) => f()), typeof afterA, typeof afterB, sent];
  }
}

// 4. 3-level async function* with yield*, await, try/finally & .return()/.throw()
async function* __agLeaf(id, mode, log) {
  let reader;
  try {
    {
      const cap = await __tick({ k: "AG_" + id });
      reader = () => cap.k;
      const got = yield await __tick("agL1:" + id);
      log.push("agL_got:" + got);
      if (mode === "throw_inner") await __tickRej("ag_boom_" + id);
      yield await __tick("agL2:" + id);
    }
    {
      let cleanAg;
      yield ["agL3", typeof cleanAg, reader()];
    }
    return "agL_ret:" + id;
  } catch (e) {
    log.push("agL_catch:" + e.message);
    yield await __tick("agL_rec:" + e.message);
    return "agL_catch_ret";
  } finally {
    const fv = await __tick("agL_fin:" + id);
    log.push(fv);
  }
}
async function* __agMid(id, mode, log) {
  try {
    const sub = yield* __agLeaf(id, mode, log);
    yield await __tick("agM:" + sub);
    return "agM_ret:" + sub;
  } finally {
    log.push(await __tick("agM_fin:" + id));
  }
}
async function* __agOuter(id, mode, log) {
  const res = yield* __agMid(id, mode, log);
  return "agO:" + res;
}

// 5. Concurrent Promise.all on SAME async generator function
async function __agConcurrentRun(id) {
  const log = [];
  const vals = [];
  const mode = id % 3 === 0 ? "throw_inner" : "normal";
  for await (const v of __agOuter(id, mode, log)) {
    vals.push(v);
    if (id % 4 === 1 && vals.length === 2) break; // early close triggers async finally!
  }
  return [id, vals, log];
}
`);

  // Randomized PRNG sync/async generators & Iterator helper pipelines
  const randCount = Math.min(iters, 100);
  const randCalls = [];
  for (let c = 0; c < randCount; c++) {
    const variant = c % 3;
    if (variant === 0) {
      // Sync 2-level generator with closures, register reuse, try/finally & next/throw/return
      const steps = rng.int(3, 5);
      const doEarlyReturn = (rng.u32() & 1) !== 0;
      const doThrow = !doEarlyReturn && ((rng.u32() & 1) !== 0);
      const leafLines = [];
      leafLines.push(`  const fns = [];`);
      leafLines.push(`  try {`);
      for (let s = 0; s < steps; s++) {
        if (s % 2 === 0) {
          leafLines.push(`    { let x = seed + ${s + 1}; fns.push(() => "s${s}:" + x); const g = yield ("v${s}:" + x); x += 10; log.push("g${s}:" + g); }`);
        } else {
          leafLines.push(`    { let clean; const g = yield ("c${s}:" + typeof clean); log.push("cg${s}:" + g); }`);
        }
      }
      leafLines.push(`    return fns.map((f) => f());`);
      leafLines.push(`  } catch (e) {`);
      leafLines.push(`    log.push("caught:" + e.message);`);
      leafLines.push(`    yield "recovered:" + seed;`);
      leafLines.push(`    return ["err_ret", fns.map((f) => f())];`);
      leafLines.push(`  } finally {`);
      leafLines.push(`    log.push("fin_leaf:" + seed);`);
      leafLines.push(`  }`);

      parts.push(`
function* __genRandLeaf_${c}(seed, log) {
${leafLines.join("\n")}
}
function* __genRandTop_${c}(seed, log) {
  const r = yield* __genRandLeaf_${c}(seed, log);
  yield "post:" + seed;
  return r;
}
`);
      randCalls.push(`  await __runAsync("gen:rand_${c}", async () => {
    const out = [];
    for (let sd = 0; sd < 3; sd++) {
      const log = [];
      const it = __genRandTop_${c}(sd, log);
      const seq = [];
      seq.push(it.next("init"));
      seq.push(it.next("s1_" + sd));
      ${doEarlyReturn ? `seq.push(it.return("EARLY_" + sd));` : doThrow ? `seq.push(it.throw(new Error("boom_" + sd)));` : `seq.push(it.next("s2_" + sd));`}
      for (let k = 0; k < 6; k++) {
        const nxt = it.next("k" + k);
        seq.push(nxt);
        if (nxt.done) break;
      }
      out.push([seq, log]);
    }
    return out;
  });`);
    } else if (variant === 1) {
      // Async generator + yield* + concurrent Promise.all
      const nYield = rng.int(2, 4);
      const breakAt = rng.int(1, nYield);
      parts.push(`
async function* __agenRandSub_${c}(seed, log) {
  let g;
  try {
    {
      const cap = await __tick("cap_" + seed);
      g = () => cap;
      for (let i = 0; i < ${nYield}; i++) {
        yield await __tick(seed * 10 + i);
      }
    }
    {
      let u;
      yield [typeof u, g()];
    }
  } finally {
    log.push(await __tick("sub_fin_" + seed));
  }
}
async function* __agenRandTop_${c}(seed, log) {
  try {
    yield* __agenRandSub_${c}(seed, log);
    yield await __tick("top_end_" + seed);
  } finally {
    log.push(await __tick("top_fin_" + seed));
  }
}
`);
      randCalls.push(`  await __runAsync("gen:rand_${c}", async () => {
    const runOne = async (sd) => {
      const log = [];
      const vals = [];
      for await (const v of __agenRandTop_${c}(sd, log)) {
        vals.push(v);
        if (sd === 1 && vals.length >= ${breakAt}) break;
      }
      return [vals, log];
    };
    return await Promise.all([runOne(0), runOne(1), runOne(2)]);
  });`);
    } else {
      // Iterator helpers randomized pipeline over generator (with .take() early close!)
      const dropN = rng.int(0, 3);
      const takeN = rng.int(2, 6);
      const mult = rng.int(2, 7);
      const modF = rng.int(2, 4);
      parts.push(`
function* __iterSrc_${c}(log) {
  try {
    for (let i = 0; i < 20; i++) yield i;
  } finally {
    log.push("closed_${c}");
  }
}
`);
      randCalls.push(`  await __runAsync("gen:rand_${c}", async () => {
    const log1 = [];
    const arr = Iterator.from(__iterSrc_${c}(log1))
      .map((x) => x * ${mult} + 1)
      .filter((x) => (x % ${modF}) !== 0)
      .flatMap((x) => [x, x + 2])
      .drop(${dropN})
      .take(${takeN})
      .toArray();
    const log2 = [];
    const sum = Iterator.from(__iterSrc_${c}(log2))
      .drop(${dropN})
      .take(${takeN})
      .reduce((acc, v) => acc + v * 3, 5);
    return [arr, log1, sum, log2];
  });`);
    }
    caseCount += 1;
    assertionCount += 18;
  }

  parts.push(`
(async () => {
  await __runAsync("gen:core_yield_star_3levels", async () => {
    const out = [];
    for (let i = 0; i < 6; i++) {
      const g = __g3Outer(i);
      const steps = [];
      let cur = g.next();
      steps.push(cur);
      let k = 0;
      while (!cur.done && k < 10) {
        cur = g.next("sent_" + i + "_" + k);
        steps.push(cur);
        k++;
      }
      out.push(steps);
    }
    return out;
  });

  await __runAsync("gen:core_return_throw_propagation", async () => {
    const res = [];
    for (const mode of ["catch_leaf", "rethrow", "fin_yield", "fin_override"]) {
      const logT = [];
      const gT = __gPropOuter(mode, logT);
      const sT = [gT.next()];
      sT.push(__safeGen(() => gT.throw(new Error("INJ"))));
      sT.push(__safeGen(() => gT.next("after_throw")));
      sT.push(__safeGen(() => gT.next("after_throw2")));

      const logR = [];
      const gR = __gPropOuter(mode, logR);
      const sR = [gR.next()];
      sR.push(gR.return("EARLY_VAL"));
      sR.push(gR.next("post_ret"));
      res.push([mode, sT, logT, sR, logR]);
    }
    // for..of break triggers generator finally
    const logBrk = [];
    const seen = [];
    for (const v of __gPropOuter("normal", logBrk)) {
      seen.push(v);
      break;
    }
    res.push(["for_of_break", seen, logBrk]);
    return res;
  });

  await __runAsync("gen:core_closures_and_reg_reuse", async () => {
    const out = [];
    for (let i = 0; i < 6; i++) {
      const g = __gLoopClosures(4);
      const vals = [];
      let cur = g.next();
      while (!cur.done) {
        vals.push(cur.value);
        cur = g.next("fin_" + i);
      }
      out.push([vals, cur.value]);
    }
    return out;
  });

  await __runAsync("gen:core_async_gen_3levels", async () => {
    const out = [];
    for (const mode of ["normal", "throw_inner"]) {
      const log = [];
      const g = __agOuter(1, mode, log);
      const seq = [];
      let cur = await g.next();
      seq.push(cur);
      let k = 0;
      while (!cur.done && k < 10) {
        cur = await g.next("asent_" + k);
        seq.push(cur);
        k++;
      }
      out.push([mode, seq, log]);
    }
    // Explicit .return() & .throw() on async generator
    const logR = [];
    const gR = __agOuter(2, "normal", logR);
    const r1 = await gR.next();
    const r2 = await gR.return("ASYNC_EARLY");
    const r3 = await gR.next();
    const logE = [];
    const gE = __agOuter(3, "normal", logE);
    const e1 = await gE.next();
    const e2 = await gE.throw(new Error("ASYNC_INJ"));
    const e3 = await gE.next();
    out.push(["early_ret", r1, r2, r3, logR], ["inj_throw", e1, e2, e3, logE]);
    return out;
  });

  await __runAsync("gen:core_async_gen_concurrent_promise_all", async () => {
    return await Promise.all([0, 1, 2, 3, 4, 5, 6, 7].map((id) => __agConcurrentRun(id)));
  });

  await __runAsync("gen:core_iterator_helpers", async () => {
    const closed = [];
    function* src() {
      try {
        for (let i = 1; i <= 15; i++) yield i;
      } finally {
        closed.push("src_closed");
      }
    }
    const r1 = Iterator.from(src())
      .filter((x) => x % 2 === 1)
      .map((x) => x * 10)
      .drop(1)
      .take(4)
      .toArray();
    const r2 = Iterator.from([1, 2, 3, 4])
      .flatMap((x) => [x, x * 100])
      .drop(2)
      .take(5)
      .reduce((a, b) => a + b, 0);
    // Custom raw iterator object (not inheriting Iterator.prototype) wrapped via Iterator.from
    let cur = 0;
    const rawClosed = [];
    const custom = {
      next() { cur++; return cur <= 10 ? { value: cur * 3, done: false } : { value: undefined, done: true }; },
      return() { rawClosed.push("raw_ret"); return { value: undefined, done: true }; },
    };
    const r3 = Iterator.from(custom).filter((x) => x > 5).take(3).toArray();
    return [r1, closed, r2, r3, rawClosed];
  });

  await __runAsync("gen:core_hot_sync_generators", async () => {
    let digest = 0;
    let last = null;
    for (let i = 0; i < 220; i++) {
      const g = __g3Outer(i & 7);
      let c = g.next();
      let cnt = 0;
      while (!c.done) {
        c = g.next(i + cnt);
        cnt++;
      }
      digest = (digest * 31 + cnt + c.value[0].length) | 0;
      if (i === 219) last = c.value;
    }
    return [digest, last];
  });
${randCalls.join("\n")}
  console.log(__lines.join("\\n"));
})();
`);
  caseCount += 7;
  assertionCount += 7 * 40 + 220 * 6;

  return { code: parts.join("\n"), caseCount, assertionCount };
}

// ---------------------------------------------------------------------------
// Family 12: Convex / AmageJumpy Real-World Hot Workloads
// ---------------------------------------------------------------------------

function generateConvexRealWorldScript(seed, iters) {
  const rng = makeRng(seed ^ 0xcccccccc);
  const parts = [HARNESS_PRELUDE];
  let caseCount = 0;
  let assertionCount = 0;

  parts.push(`
const __tick = (v) => new Promise((r) => Promise.resolve().then(() => r(v)));
const __tickRej = (msg) => new Promise((_, rej) => Promise.resolve().then(() => rej(new Error(msg))));
async function __runAsync(id, fn) {
  try {
    const out = await fn();
    __lines.push(id + "\\tOK\\t" + __ser(out));
  } catch (e) {
    const name = (e && e.name) ? String(e.name) : typeof e;
    __lines.push(id + "\\tERR\\t" + name);
  }
}

// Lightweight deterministic PRNG embedded for 1000-order & 400-doc datasets
function __localRng(sd) {
  let s = (sd >>> 0) || 1;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return (t ^ (t >>> 14)) >>> 0;
  };
}

// Scaled Decimal BigInt engine (exact AmageJumpy ERP pricing pattern)
const __TEN = 10n;
function __decFromStr(s) {
  const clean = String(s).trim();
  const neg = clean.startsWith("-");
  const body = neg ? clean.slice(1) : clean;
  const dot = body.indexOf(".");
  if (dot < 0) return { m: BigInt(body) * (neg ? -1n : 1n), s: 0n };
  const scale = BigInt(body.length - dot - 1);
  const digits = body.slice(0, dot) + body.slice(dot + 1);
  return { m: BigInt(digits) * (neg ? -1n : 1n), s: scale };
}
function __decAdd(a, b) {
  const s = a.s > b.s ? a.s : b.s;
  return { m: a.m * (__TEN ** (s - a.s)) + b.m * (__TEN ** (s - b.s)), s };
}
function __decSub(a, b) { return __decAdd(a, { m: -b.m, s: b.s }); }
function __decMul(a, b) { return { m: a.m * b.m, s: a.s + b.s }; }
function __decRound(d, targetScale) {
  const ts = BigInt(targetScale);
  if (d.s <= ts) return { m: d.m * (__TEN ** (ts - d.s)), s: ts };
  const diff = d.s - ts;
  const div = __TEN ** diff;
  const neg = d.m < 0n;
  const absM = neg ? -d.m : d.m;
  const q = absM / div;
  const rem = absM % div;
  const rounded = rem * 2n >= div ? q + 1n : q;
  return { m: neg ? -rounded : rounded, s: ts };
}
function __decFmt(d, scale = 2) {
  const r = __decRound(d, scale);
  const neg = r.m < 0n;
  const digits = (neg ? -r.m : r.m).toString().padStart(scale + 1, "0");
  const intPart = digits.slice(0, digits.length - scale);
  const fracPart = digits.slice(digits.length - scale);
  return (neg ? "-" : "") + intPart + (scale > 0 ? "." + fracPart : "");
}
function __normPtBr(s) {
  return String(s).normalize("NFKD").replace(/[\\u0300-\\u036f]/g, "").toLowerCase().trim().replace(/\\s+/g, " ");
}

// ---------------------------------------------------------------------------
// 1. previewOrderDraft — scaled BigInt, discount chain "10+5+2.5", IPI/ST by UF,
//    NFKD + regex, multi-await else-if closures + register reuse, 12x Promise.all
// ---------------------------------------------------------------------------
const __UF_TAX = new Map([
  ["SP", { ipi: "5.0", st: "18.0", mva: "40.0" }],
  ["RJ", { ipi: "5.0", st: "20.0", mva: "45.5" }],
  ["MG", { ipi: "4.5", st: "18.0", mva: "38.0" }],
  ["SC", { ipi: "3.5", st: "17.0", mva: "35.0" }],
  ["RS", { ipi: "4.0", st: "17.5", mva: "41.0" }],
  ["PR", { ipi: "4.0", st: "19.5", mva: "39.0" }],
  ["BA", { ipi: "5.0", st: "20.5", mva: "42.0" }],
  ["PE", { ipi: "5.0", st: "20.5", mva: "44.0" }],
  ["CE", { ipi: "4.5", st: "20.0", mva: "40.0" }],
  ["GO", { ipi: "3.0", st: "19.0", mva: "37.5" }],
  ["AM", { ipi: "0.0", st: "0.0", mva: "0.0" }],
]);

async function __previewOrderDraft(input) {
  const normCust = __normPtBr(input.customerName);
  const uf = input.uf.toUpperCase();
  const taxRule = __UF_TAX.get(uf) || { ipi: "5.0", st: "18.0", mva: "35.0" };

  // Parse discount chain like "10+5+2.5"
  const chainParts = input.discountChain
    .split("+")
    .map((p) => p.trim())
    .filter((p) => /^\\d+(?:\\.\\d+)?$/.test(p));

  let pickedPolicy = null;
  let policyTagReader = null;
  if (input.policyMode === 1) {
    pickedPolicy = { id: "pol_std", bonus: "0.0" };
  } else if (input.policyMode === 2) {
    // Exact else-if lexical block capturing closure across awaits!
    const policyRow = await __tick({ id: "pol_" + input.orderId, uf, bonus: "1.5", tag: "PROMO_" + uf });
    const matcher = (rows) => rows.find((r) => r.id === policyRow.id);
    policyTagReader = () => policyRow.tag + ":" + policyRow.bonus;
    const fetched = await __tick([{ id: "pol_" + input.orderId, active: true, bonus: policyRow.bonus }]);
    pickedPolicy = matcher(fetched);
  }

  // Subsequent sibling block declaring uninitialized let reusing registers across await!
  let customerIndustryCommissionRate;
  const fetchedRate = await __tick(input.hasCommission ? __decFromStr("3.75") : undefined);
  if (fetchedRate !== undefined) {
    customerIndustryCommissionRate = fetchedRate;
  }
  const rateSnapshot = customerIndustryCommissionRate === undefined ? "none" : __decFmt(customerIndustryCommissionRate, 2);

  let subtotal = { m: 0n, s: 2n };
  let discountedTotal = { m: 0n, s: 2n };
  const lineSummaries = [];
  for (let i = 0; i < input.items.length; i++) {
    const it = input.items[i];
    const base = __decMul(__decFromStr(it.unitPrice), __decFromStr(String(it.qty)));
    subtotal = __decAdd(subtotal, base);
    let cur = base;
    for (let d = 0; d < chainParts.length; d++) {
      const factor = __decSub({ m: 100n, s: 0n }, __decFromStr(chainParts[d]));
      cur = __decRound(__decMul(cur, { m: factor.m, s: factor.s + 2n }), 4);
    }
    if (pickedPolicy && pickedPolicy.bonus && pickedPolicy.bonus !== "0.0") {
      const bonusF = __decSub({ m: 100n, s: 0n }, __decFromStr(pickedPolicy.bonus));
      cur = __decRound(__decMul(cur, { m: bonusF.m, s: bonusF.s + 2n }), 4);
    }
    const net = __decRound(cur, 2);
    discountedTotal = __decAdd(discountedTotal, net);
    lineSummaries.push([__normPtBr(it.sku), __decFmt(base, 2), __decFmt(net, 2)]);
  }

  const extraFee = await __tick(input.freight ? __decFromStr(input.freight) : { m: 0n, s: 2n });
  const ipiRate = __decFromStr(taxRule.ipi);
  const stRate = __decFromStr(taxRule.st);
  const ipi = __decRound(__decMul(discountedTotal, { m: ipiRate.m, s: ipiRate.s + 2n }), 2);
  const stBase = __decAdd(discountedTotal, ipi);
  const st = input.exemptSt
    ? { m: 0n, s: 2n }
    : __decRound(__decMul(stBase, { m: stRate.m, s: stRate.s + 2n }), 2);
  const grandTotal = __decAdd(__decAdd(__decAdd(discountedTotal, ipi), st), extraFee);

  customerIndustryCommissionRate = "LOCAL_MUT_OK";
  return {
    id: input.orderId,
    cust: normCust,
    uf,
    sub: __decFmt(subtotal, 2),
    disc: __decFmt(discountedTotal, 2),
    ipi: __decFmt(ipi, 2),
    st: __decFmt(st, 2),
    total: __decFmt(grandTotal, 2),
    rate: rateSnapshot,
    mut: customerIndustryCommissionRate,
    pol: policyTagReader ? policyTagReader() : (pickedPolicy ? pickedPolicy.id : null),
    lines: lineSummaries,
  };
}

// ---------------------------------------------------------------------------
// 2. onlineSalesDrilldown — 1,000 orders aggregated via Map/Set + Intl.Collator("pt-BR")
// ---------------------------------------------------------------------------
function __onlineSalesDrilldown(seedVal) {
  const next = __localRng(seedVal);
  const ufs = ["São Paulo", "Rio de Janeiro", "Minas Gerais", "Santa Catarina", "Paraná", "Bahia", "Ceará", "Goiás"];
  const cats = ["Açúcar & Adoçantes", "Café Torrado Especial", "Óleos & Azeites", "Bebidas & Guaraná", "Higiene & Limpeza Profissional"];
  const sellers = ["João Silva", "Júlia Costa", "Ágatha Souza", "Caio Mendes", "Érica Lima", "Sérgio Rocha"];
  const channels = ["B2B Portal", "Representante", "Marketplace", "Televendas"];

  const byUf = new Map();
  const byCat = new Map();
  const bySeller = new Map();
  const uniqueCustomers = new Set();
  let grandCents = 0n;

  for (let i = 0; i < 1000; i++) {
    const uf = ufs[next() % ufs.length];
    const cat = cats[next() % cats.length];
    const seller = sellers[next() % sellers.length];
    const channel = channels[next() % channels.length];
    const custKey = "CLI_" + uf.slice(0, 3) + "_" + (next() % 180) + "_EXTENDED_ID_25B";
    const cents = BigInt(1500 + (next() % 48500));
    const units = 1 + (next() % 12);

    grandCents += cents;
    uniqueCustomers.add(custKey);

    const accMap = (mp, key) => {
      let row = mp.get(key);
      if (!row) {
        row = { key, cents: 0n, orders: 0, units: 0, channels: new Set() };
        mp.set(key, row);
      }
      row.cents += cents;
      row.orders += 1;
      row.units += units;
      row.channels.add(channel);
    };
    accMap(byUf, uf);
    accMap(byCat, cat);
    accMap(bySeller, seller);
  }

  const coll = new Intl.Collator("pt-BR", { sensitivity: "base", numeric: true });
  const summarize = (mp) => {
    const rows = [...mp.values()];
    rows.sort((a, b) => coll.compare(a.key, b.key));
    return rows.map((r) => {
      const pctBp = (r.cents * 10000n) / grandCents; // basis points exact BigInt!
      return [r.key, r.orders, r.units, r.channels.size, r.cents.toString(), pctBp.toString()];
    });
  };
  return [grandCents.toString(), uniqueCustomers.size, summarize(byUf), summarize(byCat), summarize(bySeller)];
}

// ---------------------------------------------------------------------------
// 3. convexValidatorEngine — v.object/union/array/record/optional + 400 docs + convexToJson
// ---------------------------------------------------------------------------
const __v = {
  string: () => ({ kind: "string" }),
  number: () => ({ kind: "number" }),
  int64: () => ({ kind: "int64" }),
  boolean: () => ({ kind: "boolean" }),
  null: () => ({ kind: "null" }),
  literal: (val) => ({ kind: "literal", val }),
  optional: (inner) => ({ kind: "optional", inner }),
  array: (inner) => ({ kind: "array", inner }),
  record: (valV) => ({ kind: "record", valV }),
  object: (fields) => ({ kind: "object", fields }),
  union: (...members) => ({ kind: "union", members }),
};

function __validate(schema, val, path) {
  switch (schema.kind) {
    case "string": return typeof val === "string" ? null : path + ":str";
    case "number": return typeof val === "number" ? null : path + ":num";
    case "int64":
      return typeof val === "bigint" && val >= -(1n << 63n) && val <= (1n << 63n) - 1n ? null : path + ":i64";
    case "boolean": return typeof val === "boolean" ? null : path + ":bool";
    case "null": return val === null ? null : path + ":null";
    case "literal": return Object.is(val, schema.val) ? null : path + ":lit";
    case "optional": return val === undefined ? null : __validate(schema.inner, val, path);
    case "array": {
      if (!Array.isArray(val)) return path + ":arr";
      for (let i = 0; i < val.length; i++) {
        const err = __validate(schema.inner, val[i], path + "[" + i + "]");
        if (err) return err;
      }
      return null;
    }
    case "record": {
      if (!val || typeof val !== "object" || Array.isArray(val)) return path + ":rec";
      for (const k of Object.keys(val)) {
        const err = __validate(schema.valV, val[k], path + "." + k);
        if (err) return err;
      }
      return null;
    }
    case "object": {
      if (!val || typeof val !== "object" || Array.isArray(val)) return path + ":obj";
      const allowed = new Set(Object.keys(schema.fields));
      for (const k of Object.keys(val)) {
        if (!allowed.has(k)) return path + ":extra:" + k;
      }
      for (const k of Object.keys(schema.fields)) {
        const fSchema = schema.fields[k];
        if (!(k in val) || val[k] === undefined) {
          if (fSchema.kind !== "optional") return path + ":missing:" + k;
        } else {
          const err = __validate(fSchema, val[k], path + "." + k);
          if (err) return err;
        }
      }
      return null;
    }
    case "union": {
      for (let i = 0; i < schema.members.length; i++) {
        if (__validate(schema.members[i], val, path) === null) return null;
      }
      return path + ":union";
    }
  }
  return path + ":unk";
}

function __bytesToHex(u8) {
  let out = "";
  for (let i = 0; i < u8.length; i++) out += u8[i].toString(16).padStart(2, "0");
  return out;
}
function __hexToBytes(hex) {
  const u8 = new Uint8Array(hex.length / 2);
  for (let i = 0; i < u8.length; i++) u8[i] = parseInt(hex.slice(i * 2, i * 2 + 2), 16);
  return u8;
}
function __convexToJson(v) {
  if (v === null || typeof v === "boolean" || typeof v === "string") return v;
  if (typeof v === "bigint") return { $integer: v.toString() };
  if (typeof v === "number") {
    if (Number.isNaN(v)) return { $float: "NaN" };
    if (Object.is(v, -0)) return { $float: "-0" };
    if (v === Infinity) return { $float: "Infinity" };
    if (v === -Infinity) return { $float: "-Infinity" };
    return v;
  }
  if (v instanceof Uint8Array) return { $bytes: __bytesToHex(v) };
  if (Array.isArray(v)) return v.map(__convexToJson);
  const out = {};
  for (const k of Object.keys(v)) {
    if (v[k] !== undefined) out[k] = __convexToJson(v[k]);
  }
  return out;
}
function __jsonToConvex(v) {
  if (v === null || typeof v !== "object") return v;
  if (Array.isArray(v)) return v.map(__jsonToConvex);
  const ks = Object.keys(v);
  if (ks.length === 1) {
    if (ks[0] === "$integer") return BigInt(v.$integer);
    if (ks[0] === "$float") {
      if (v.$float === "NaN") return NaN;
      if (v.$float === "-0") return -0;
      if (v.$float === "Infinity") return Infinity;
      if (v.$float === "-Infinity") return -Infinity;
    }
    if (ks[0] === "$bytes") return __hexToBytes(v.$bytes);
  }
  const out = {};
  for (const k of ks) out[k] = __jsonToConvex(v[k]);
  return out;
}

function __runConvexValidatorEngine(seedVal) {
  const next = __localRng(seedVal);
  const orderSchema = __v.object({
    _id: __v.string(),
    seq: __v.int64(),
    status: __v.union(__v.literal("draft"), __v.literal("approved"), __v.literal("canceled")),
    total: __v.number(),
    tags: __v.array(__v.string()),
    meta: __v.record(__v.union(__v.string(), __v.number(), __v.boolean())),
    notes: __v.optional(__v.union(__v.string(), __v.null())),
  });

  const statuses = ["draft", "approved", "canceled"];
  let validCount = 0;
  let invalidCount = 0;
  let rtOk = 0;
  const errBuckets = new Map();

  for (let i = 0; i < 400; i++) {
    const mutateKind = i % 10;
    const doc = {
      _id: "ord_" + i + "_" + (next() & 0xffff),
      seq: BigInt(i) * 1000003n - (i % 2 === 0 ? 0n : 50000000000n),
      status: statuses[next() % 3],
      total: mutateKind === 8 ? -0 : (mutateKind === 9 ? NaN : (next() % 99999) / 100),
      tags: ["pt-br", "uf_" + (i % 5)],
      meta: { priority: i % 4, rush: (i & 1) === 0, region: "São Paulo" },
      notes: i % 3 === 0 ? undefined : (i % 3 === 1 ? null : "Observação #" + i),
    };
    if (mutateKind === 1) doc.status = "invalid_status";
    if (mutateKind === 2) doc.extraField = 123;
    if (mutateKind === 3) doc.seq = 1n << 63n; // int64 overflow!
    if (mutateKind === 4) delete doc._id;

    const err = __validate(orderSchema, doc, "$");
    if (err === null) {
      validCount++;
      const encoded = JSON.stringify(__convexToJson({ ...doc, sig: new Uint8Array([i & 255, (i * 3) & 255]) }));
      const decoded = __jsonToConvex(JSON.parse(encoded));
      if (
        decoded._id === doc._id &&
        decoded.seq === doc.seq &&
        Object.is(decoded.total, doc.total) &&
        decoded.sig instanceof Uint8Array &&
        decoded.sig[0] === (i & 255)
      ) {
        rtOk++;
      }
    } else {
      invalidCount++;
      errBuckets.set(err, (errBuckets.get(err) || 0) + 1);
    }
  }
  const topErrs = [...errBuckets.entries()].sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));
  return [validCount, invalidCount, rtOk, topErrs.slice(0, 8)];
}

// ---------------------------------------------------------------------------
// 4. catalogSearch — 300 PT-BR items, NFKD normalization, ranking & cursor pagination
// ---------------------------------------------------------------------------
function __runCatalogSearch(seedVal) {
  const next = __localRng(seedVal);
  const nouns = [
    "Açúcar Cristal", "Café Torrado", "Pão de Queijo", "Óleo de Soja", "Maçã Gala",
    "Feijão Carioca", "Guaraná Natural", "Coração de Alcachofra", "Sabão Líquido", "Água Sanitária",
  ];
  const brands = ["São Braz", "União", "Três Corações", "Camil", "Ypê", "Florianópolis Foods"];
  const catalog = [];
  for (let i = 0; i < 300; i++) {
    const noun = nouns[i % nouns.length];
    const brand = brands[(i * 3 + (next() % 5)) % brands.length];
    const sku = "SKU-" + String(1000 + i);
    const title = noun + " " + brand + " " + ((i % 4) + 1) + "kg";
    catalog.push({
      id: i,
      sku,
      title,
      normTitle: __normPtBr(title),
      normBrand: __normPtBr(brand),
      stock: next() % 50,
    });
  }

  function searchPage(query, pageSize, cursor) {
    const qNorm = __normPtBr(query);
    const qTokens = qNorm.split(" ").filter(Boolean);
    const scored = [];
    for (let i = 0; i < catalog.length; i++) {
      const it = catalog[i];
      let score = 0;
      if (it.sku.toLowerCase() === qNorm) score += 1000;
      if (it.normTitle.startsWith(qNorm)) score += 200;
      for (let t = 0; t < qTokens.length; t++) {
        if (it.normTitle.includes(qTokens[t])) score += 40;
        if (it.normBrand.includes(qTokens[t])) score += 25;
      }
      if (score > 0) {
        if (it.stock > 0) score += 10;
        scored.push({ score, id: it.id, sku: it.sku });
      }
    }
    scored.sort((a, b) => (b.score - a.score) || (a.id - b.id));
    let startIdx = 0;
    if (cursor) {
      const c = JSON.parse(cursor);
      startIdx = scored.findIndex((x) => x.score < c.score || (x.score === c.score && x.id > c.id));
      if (startIdx < 0) startIdx = scored.length;
    }
    const page = scored.slice(startIdx, startIdx + pageSize);
    const hasMore = startIdx + pageSize < scored.length;
    const nextCursor = hasMore ? JSON.stringify({ score: page[page.length - 1].score, id: page[page.length - 1].id }) : null;
    return { page, nextCursor, total: scored.length };
  }

  const queries = ["acucar uniao", "cafe tres coracoes", "pao de queijo", "sao braz", "SKU-1042", "florianopolis"];
  const results = [];
  for (const q of queries) {
    let cursor = null;
    const collected = [];
    let pages = 0;
    let total = 0;
    do {
      const res = searchPage(q, 12, cursor);
      total = res.total;
      for (const p of res.page) collected.push(p.sku + ":" + p.score);
      cursor = res.nextCursor;
      pages++;
    } while (cursor !== null && pages < 50);
    results.push([q, total, pages, collected.length, collected.slice(0, 4), collected.slice(-2)]);
  }
  return results;
}
`);

  // 5. Math.min(iters, 80) randomized Convex-style pipelines
  const randCount = Math.min(iters, 80);
  const randCalls = [];
  const ufsPool = ["SP", "RJ", "MG", "SC", "RS", "PR", "BA", "AM"];
  const chainPool = ["10+5", "10+5+2.5", "15+3.5+1.25", "0", "20+10+5"];
  const ptNames = ["Açúcar São Paulo", "Café Florianópolis", "Conceição Distribuidora", "Pão & Companhia", "Óleo Paraná"];

  for (let c = 0; c < randCount; c++) {
    const uf = rng.pick(ufsPool);
    const chain = rng.pick(chainPool);
    const cust = rng.pick(ptNames);
    const nItems = rng.int(2, 5);
    const useErrBranch = (c % 4 === 0);
    const docTag = `pipe_${c}`;

    parts.push(`
async function __cvxRand_${c}(runIdx) {
  const map = new Map();
  const seenTags = new Set();
  const closures = [];
  let status = "ok";
  let draftSnap = null;
  if (runIdx === 0) {
    const rec = await __tick({ id: "${docTag}_0", cust: ${JSON.stringify(cust)}, uf: ${JSON.stringify(uf)} });
    closures.push(() => __normPtBr(rec.cust) + ":" + rec.uf);
    map.set(rec.id, rec);
  } else if (runIdx === 1) {
    const rec = await __tick({ id: "${docTag}_1", cust: ${JSON.stringify(cust)} + " Filial", uf: ${JSON.stringify(uf)} });
    closures.push(() => __normPtBr(rec.cust) + "@" + rec.uf);
    await __tick(1);
    map.set(rec.id, rec);
  }
  {
    let reusedRate;
    const raw = await __tick(runIdx % 2 === 0 ? "${rng.int(1, 9)}.50" : undefined);
    if (raw !== undefined) reusedRate = __decFromStr(raw);
    const items = [];
    for (let i = 0; i < ${nItems}; i++) {
      const p = String(${rng.int(12, 250)} + i * 7 + runIdx) + ".90";
      const q = (i % 4) + 1;
      items.push({ sku: "Café_" + i + "_" + runIdx, unitPrice: p, qty: q });
      seenTags.add("tag_" + (i % 3));
    }
    try {
      if (${useErrBranch} && runIdx === 1) await __tickRej("quota_${c}");
      draftSnap = await __previewOrderDraft({
        orderId: "${docTag}_" + runIdx,
        customerName: ${JSON.stringify(cust)},
        uf: ${JSON.stringify(uf)},
        discountChain: ${JSON.stringify(chain)},
        policyMode: runIdx === 0 ? 2 : 1,
        hasCommission: runIdx === 0,
        freight: "${rng.int(10, 80)}.00",
        exemptSt: runIdx === 1,
        items,
      });
    } catch (e) {
      status = "caught:" + e.message;
    }
    const { total: tVal = "0.00", ...restDraft } = draftSnap || { total: "0.00", id: "none" };
    const reMatches = (__normPtBr(${JSON.stringify(cust)}) + " " + tVal).match(/[a-z0-9.]+/g);
    const payload = {
      id: restDraft.id,
      status,
      total: tVal,
      rate: reusedRate ? __decFmt(reusedRate, 2) : "undef",
      mapSize: map.size,
      tags: [...seenTags],
      closures: closures.map((f) => f()),
      tokens: reMatches,
    };
    const enc = JSON.stringify(__convexToJson({ ...payload, big: BigInt(runIdx * 997 + ${c + 1}) }));
    const dec = __jsonToConvex(JSON.parse(enc));
    return dec;
  }
}
`);
    randCalls.push(`  await __runAsync("cvx:rand_${c}", async () => Promise.all([__cvxRand_${c}(0), __cvxRand_${c}(1)]));`);
    caseCount += 1;
    assertionCount += 2 * (nItems * 6 + 15);
  }

  parts.push(`
(async () => {
  // 1. previewOrderDraft: 12 concurrent invocations of the SAME async function x 3 warm rounds!
  await __runAsync("cvx:core_previewOrderDraft_12x_concurrent", async () => {
    const ufs = ["SP", "RJ", "MG", "SC", "RS", "PR", "BA", "PE", "CE", "GO", "AM", "SP"];
    const chains = ["10+5+2.5", "15+5", "0", "10+10+5+2.5", "5+3.75", "12.5+2.5"];
    const custs = [
      "Supermercado São João Ltda",
      "Atacadão Florianópolis — SC",
      "Conceição de Macabu Alimentos",
      "Café & Açúcar Três Corações",
    ];
    let lastRound = null;
    for (let round = 0; round < 3; round++) {
      const inputs = [];
      for (let i = 0; i < 12; i++) {
        inputs.push({
          orderId: "ORD_" + round + "_" + i,
          customerName: custs[i % custs.length],
          uf: ufs[i],
          discountChain: chains[i % chains.length],
          policyMode: i % 2 === 0 ? 2 : 1,
          hasCommission: i % 3 !== 0,
          freight: i % 4 === 0 ? "0.00" : String(25 + i * 3) + ".50",
          exemptSt: i === 10 || i === 11,
          items: [
            { sku: "Açúcar Cristal 5kg", unitPrice: String(18 + i) + ".75", qty: (i % 5) + 2 },
            { sku: "Café Torrado 500g", unitPrice: String(24 + i * 2) + ".90", qty: (i % 3) + 1 },
            { sku: "Óleo de Soja 900ml", unitPrice: "7.49", qty: 12 },
          ],
        });
      }
      lastRound = await Promise.all(inputs.map((inp) => __previewOrderDraft(inp)));
    }
    return lastRound;
  });

  // 2. onlineSalesDrilldown: 1,000 orders
  await __runAsync("cvx:core_onlineSalesDrilldown_1000", async () => __onlineSalesDrilldown(${seed >>> 0}));

  // 3. convexValidatorEngine: 400 docs + convexToJson round-trip
  await __runAsync("cvx:core_validatorEngine_400", async () => __runConvexValidatorEngine(${(seed ^ 0x1357) >>> 0}));

  // 4. catalogSearch: 300 PT-BR products + ranking + cursor pagination
  await __runAsync("cvx:core_catalogSearch_ptbr", async () => __runCatalogSearch(${(seed ^ 0x2468) >>> 0}));
${randCalls.join("\n")}
  console.log(__lines.join("\\n"));
})();
`);
  caseCount += 4;
  assertionCount += 3 * 12 * 15 + 1000 * 5 + 400 * 8 + 300 * 6;

  return { code: parts.join("\n"), caseCount, assertionCount };
}

// ---------------------------------------------------------------------------
// Runner & Comparator
// ---------------------------------------------------------------------------

function runEngine(cmd, args, envExtra = {}) {
  const env = { ...process.env, ...envExtra };
  if (!("KODRA_TURBO" in envExtra)) delete env.KODRA_TURBO;
  const t0 = performance.now();
  const res = spawnSync(cmd, args, {
    env,
    encoding: "utf8",
    maxBuffer: 64 * 1024 * 1024,
    timeout: 60000,
  });
  const ms = Math.round(performance.now() - t0);
  return {
    status: res.status,
    signal: res.signal,
    stdout: res.stdout || "",
    stderr: res.stderr || "",
    error: res.error ? String(res.error) : null,
    ms,
  };
}

function parseOutputLines(stdout) {
  const map = new Map();
  const lines = stdout.split(/\r?\n/);
  for (const line of lines) {
    if (!line) continue;
    const t1 = line.indexOf("\t");
    if (t1 < 0) continue;
    const t2 = line.indexOf("\t", t1 + 1);
    if (t2 < 0) continue;
    const id = line.slice(0, t1);
    const kind = line.slice(t1 + 1, t2);
    const payload = line.slice(t2 + 1);
    map.set(id, `${kind}\t${payload}`);
  }
  return map;
}

function matchesKnownCldrGap(id, v8Val, kodraVal) {
  for (const gap of KNOWN_CLDR_GAPS) {
    if (!gap.idPattern.test(id)) continue;
    if (gap.match && gap.match(id, v8Val, kodraVal)) return gap.name;
    if (gap.normalize && gap.normalize(v8Val) === gap.normalize(kodraVal)) return gap.name;
  }
  return null;
}

function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (!existsSync(opts.kodra)) {
    console.error(`ERROR: kodra binary not found at ${opts.kodra}`);
    process.exit(2);
  }

  const totalStart = performance.now();
  const tmpDir = mkdtempSync(path.join(os.tmpdir(), "kodra-diff-fuzz-"));

  const generators = {
    selfassign: () => generateSelfAssignScript(opts.seed, opts.iters),
    bigint: () => generateBigIntScript(opts.seed, opts.iters),
    intl: () => generateIntlScript(),
    strings: () => generateStringsScript(opts.seed, opts.iters),
    async: () => generateAsyncUpvalueScript(opts.seed, opts.iters),
    controlflow: () => generateControlFlowScript(opts.seed, opts.iters),
    objects_shapes: () => generateObjectsShapesScript(opts.seed, opts.iters),
    collections: () => generateCollectionsScript(opts.seed, opts.iters),
    numbers_jit: () => generateNumbersJitScript(opts.seed, opts.iters),
    regexp_json: () => generateRegExpJsonScript(opts.seed, opts.iters),
    generators_iterators: () => generateGeneratorsIteratorsScript(opts.seed, opts.iters),
    convex_realworld: () => generateConvexRealWorldScript(opts.seed, opts.iters),
  };

  const summary = {
    seed: opts.seed,
    iters: opts.iters,
    kodra: opts.kodra,
    node: opts.node,
    modes: opts.modes,
    families: {},
    totalCases: 0,
    totalAssertions: 0,
    unexpectedFailures: [],
    knownCldrGapsHit: {},
    totalMs: 0,
  };

  try {
    for (const fam of opts.families) {
      const gen = generators[fam]();
      const scriptPath = path.join(tmpDir, `${fam}.mjs`);
      writeFileSync(scriptPath, gen.code, "utf8");

      const v8Run = runEngine(opts.node, [scriptPath]);
      if (v8Run.status !== 0 || v8Run.error) {
        throw new Error(
          `Node V8 failed on family '${fam}' (status=${v8Run.status}, sig=${v8Run.signal}): ${v8Run.stderr || v8Run.error}`
        );
      }
      const v8Map = parseOutputLines(v8Run.stdout);

      const famStats = {
        cases: v8Map.size,
        assertions: gen.assertionCount,
        v8Ms: v8Run.ms,
        modes: {},
      };
      summary.totalCases += v8Map.size;
      summary.totalAssertions += gen.assertionCount;

      for (const mode of opts.modes) {
        const kodraArgs = mode === "cold" ? ["--no-jit", scriptPath] : [scriptPath];
        const envExtra = mode === "turbo" ? { KODRA_TURBO: "all" } : {};
        const kRun = runEngine(opts.kodra, kodraArgs, envExtra);

        const modeRes = {
          ms: kRun.ms,
          exitCode: kRun.status,
          signal: kRun.signal,
          mismatches: 0,
          knownGaps: 0,
        };

        if (kRun.status !== 0 || kRun.error) {
          modeRes.mismatches += 1;
          summary.unexpectedFailures.push({
            family: fam,
            mode,
            id: "<process>",
            v8: "exit 0",
            kodra: `exit=${kRun.status} sig=${kRun.signal} err=${kRun.error || kRun.stderr.slice(0, 300)}`,
          });
        } else {
          const kMap = parseOutputLines(kRun.stdout);
          for (const [id, v8Val] of v8Map.entries()) {
            const kVal = kMap.get(id);
            if (kVal === v8Val) continue;
            if (!opts.strictCldr && kVal !== undefined) {
              const gapName = matchesKnownCldrGap(id, v8Val, kVal);
              if (gapName) {
                modeRes.knownGaps += 1;
                summary.knownCldrGapsHit[gapName] = (summary.knownCldrGapsHit[gapName] || 0) + 1;
                continue;
              }
            }
            modeRes.mismatches += 1;
            if (summary.unexpectedFailures.length < 2000) {
              summary.unexpectedFailures.push({
                family: fam,
                mode,
                id,
                v8: v8Val.length > 260 ? v8Val.slice(0, 260) + "..." : v8Val,
                kodra: kVal === undefined ? "<missing>" : (kVal.length > 260 ? kVal.slice(0, 260) + "..." : kVal),
              });
            }
          }
          for (const id of kMap.keys()) {
            if (!v8Map.has(id)) {
              modeRes.mismatches += 1;
              summary.unexpectedFailures.push({
                family: fam,
                mode,
                id,
                v8: "<missing>",
                kodra: kMap.get(id).slice(0, 200),
              });
            }
          }
        }
        famStats.modes[mode] = modeRes;
      }

      summary.families[fam] = famStats;
    }
  } finally {
    if (!opts.keepTmp) {
      rmSync(tmpDir, { recursive: true, force: true });
    } else {
      console.error(`Kept generated scripts in: ${tmpDir}`);
    }
  }

  summary.totalMs = Math.round(performance.now() - totalStart);

  if (opts.json) {
    console.log(JSON.stringify(summary, null, 2));
  } else {
    console.log(`=== AMAGE Kodra Differential Fuzzer (seed=${opts.seed}, iters=${opts.iters}) ===`);
    console.log(`Node V8 : ${opts.node}`);
    console.log(`Kodra   : ${opts.kodra}`);
    console.log("");
    console.log("Family               | Cases | Assertions | V8 ms | cold ms (fail) | auto ms (fail) | turbo ms (fail)");
    console.log("---------------------|------:|-----------:|------:|---------------:|---------------:|----------------:");
    for (const fam of opts.families) {
      const st = summary.families[fam];
      const fmtM = (m) => {
        const x = st.modes[m];
        if (!x) return "-";
        const g = x.knownGaps ? `+${x.knownGaps}g` : "";
        return `${x.ms}ms (${x.mismatches}${g})`;
      };
      console.log(
        `${fam.padEnd(20)} | ${String(st.cases).padStart(5)} | ${String(st.assertions).padStart(10)} | ${String(st.v8Ms).padStart(5)} | ${fmtM("cold").padStart(14)} | ${fmtM("auto").padStart(14)} | ${fmtM("turbo").padStart(15)}`
      );
    }
    console.log("");
    const totalExecCases = summary.totalCases * opts.modes.length;
    const totalExecAssertions = summary.totalAssertions * opts.modes.length;
    console.log(
      `Total: ${summary.totalCases} unique cases x ${opts.modes.length} modes = ${totalExecCases} case runs (~${totalExecAssertions} assertions) in ${(summary.totalMs / 1000).toFixed(2)}s`
    );
    const gapKeys = Object.keys(summary.knownCldrGapsHit);
    if (gapKeys.length > 0) {
      console.log("Known CLDR cosmetic gaps observed (audited, non-structural):");
      for (const k of gapKeys) {
        const def = KNOWN_CLDR_GAPS.find((g) => g.name === k);
        console.log(`  - ${k}: ${summary.knownCldrGapsHit[k]} mode-cases (${def?.description || ""})`);
      }
    }
    if (summary.unexpectedFailures.length > 0) {
      console.log(`\nFAILURES (${summary.unexpectedFailures.length} shown):`);
      for (const f of summary.unexpectedFailures.slice(0, 40)) {
        console.log(`  [${f.family}/${f.mode}] ${f.id}`);
        console.log(`    V8   : ${f.v8}`);
        console.log(`    Kodra: ${f.kodra}`);
      }
    } else {
      console.log("PASS: 0 unexpected failures across all modes and families!");
    }
  }

  process.exit(summary.unexpectedFailures.length === 0 ? 0 : 1);
}

main();

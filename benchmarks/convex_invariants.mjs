/**
 * Differential checks for JS used in Convex queries and mutations. Node 24+, no npm.
 *   build-lock node benchmarks/convex_invariants.mjs --edge
 *   build-lock node benchmarks/convex_invariants.mjs --seed=20261231 --rows=384
 *   build-lock node benchmarks/convex_invariants.mjs --case=spreadText --rows=4 --seed=20261231
 * Add --emit to --case or --edge for the exact stdin program. Exit 1 on differences,
 * 2 on an invalid run. Uses stdin only. No downloads or timing assertions.
 *
 * Observed with Node v24.22.1 and release 0.13.0 at bff3a31 (interp/jit/turbo)
 *   --edge      4/6/6 of 8 fields differ from V8, including 2 JIT-only differences
 *   --seed=20261231 --rows=384    1344/1659/1659 of 9216 rows differ from V8
 *   --case=spreadText --rows=4    0/1/1 of 4 rows differ from V8
 * Counts are historical. Every run uses the live Node oracle and fails on any difference.
 *
 * Each case gets a fresh process per engine. Rows reuse the same functions and VM.
 * Request-local state here is JS only. The Rust v12_request_isolation{,_tiers}
 * tests exercise the host's capture/restore API, which the CLI does not expose.
 */
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";

const kodra = fileURLToPath(new URL("../target/release/kodra", import.meta.url));

// Each function runs verbatim in all four processes. Observe tuples of scalars
// and keep serialized documents as strings so field order remains observable.
const cases = [
  function float64(i, n) {
    const x = [-0, NaN, -Infinity, Infinity, Number.MIN_VALUE, 0, n / 100, -n][i % 8];
    const view = new DataView(new ArrayBuffer(8));
    view.setFloat64(0, x, true);
    // NaN payload bits are implementation-defined.
    return [x, view.getFloat64(0, true), Number.isNaN(x) ? null : [...new Uint8Array(view.buffer)]];
  },

  function int64(i, n) {
    const x = [-(1n << 63n), (1n << 63n) - 1n, 0n, -1n, 1n << 53n, -(1n << 53n)][i % 6];
    const id = i < 6 ? x : BigInt.asIntN(64, i % 2 ? x - BigInt(n) : x + BigInt(n));
    const view = new DataView(new ArrayBuffer(10), 1, 8);
    view.setBigInt64(0, id, true);
    return [x, id, view.getBigInt64(0, true), [...new Uint8Array(view.buffer)]];
  },

  function jsonNumbers(i, n) {
    const token = ["-0", "5e-324", "1e-7", "1e21", "9007199254740993", "1e400",
      "1700000000000." + n, "-" + n + ".25"][i % 8];
    const v = JSON.parse('{"price":' + token + '}');
    return [v.price, JSON.stringify(v), Object.is(v.price, -0), Number.isSafeInteger(v.price)];
  },

  function textUnits(i, n) {
    const s = "x".repeat(22 + i % 5) + ["é", "e\u0301", "🧾", "\ud800", "\u0000"][n % 5];
    const wire = JSON.stringify(s);
    const copy = JSON.parse(wire);
    return [wire, s === copy, copy.length, [...copy].length, copy.charCodeAt(copy.length - 1)];
  },

  function spreadText(i, n) {
    // Warm with ASCII. An otherwise valid input can be clipped halfway through an emoji.
    const emoji = String.fromCodePoint(0x1f300 + (n & 255));
    const s = ["a", emoji, "é", "\ud800", "\udc00", "\ufdd0", emoji.slice(0, 1), emoji.slice(1)][i % 8];
    const chars = [...s];
    return [s.charCodeAt(0), Array.from(s).length, [...s].length, chars.map(c => c.codePointAt(0))];
  },

  function documentKeys(i, n) {
    const key = ["0", "01", "4294967294", "4294967295", "-0", String(n)][i % 6];
    const doc = { z: n };
    doc[key] = 2;
    return [Object.keys(doc), JSON.stringify(doc), JSON.stringify(doc, (k, v) => v)];
  },

  function sortedFields(i, n) {
    // Like a Convex value conversion, sort fields lexically and omit undefined.
    const doc = { sku: "s" + n, alias: undefined, 10: 5 };
    doc[i % 2 ? "item" : "2"] = n;
    const pairs = Object.entries(doc).sort(([a], [b]) => a === b ? 0 : a < b ? -1 : 1);
    const out = {};
    for (const [key, value] of pairs) if (value !== undefined) out[key] = value;
    return [Object.keys(out), JSON.stringify(out)];
  },

  function duplicateFields(i, n) {
    const doc = JSON.parse('{"x":1,"__proto__":{"id":' + n + '},"y":2,"x":' + i + '}');
    const copy = { ...doc };
    return [Object.keys(copy), copy.x, Object.hasOwn(copy, "__proto__"), copy.__proto__.id,
      copy.id, Object.getPrototypeOf(copy) === Object.prototype];
  },

  function getterProjection(i, n) {
    const tag = Symbol("tenant");
    let calls = 0;
    const doc = {
      get id() {
        calls++;
        delete this.removed;
        Object.defineProperty(this, "hidden", { enumerable: false });
        return n;
      },
      removed: 1, hidden: 2, [tag]: i, keep: true,
    };
    const projected = { ...doc };
    return [calls, Object.entries(projected), projected[tag], Object.hasOwn(projected, "removed")];
  },

  function patchFields(i, n) {
    const doc = Object.create({ inherited: 5 });
    const width = [2, 4, 16, 17, 40][i % 5];
    for (let j = 0; j < width; j++) doc["k" + j] = n + j;
    delete doc.k0;
    doc.k0 = n;
    const saved = [];
    for (const k in doc) {
      if (k === "k1") delete doc.k2;
      if (Object.hasOwn(doc, k)) saved.push(() => [k, doc[k]]);
    }
    return saved.map(read => read());
  },

  function sparseArray(i, n) {
    const a = [n, , undefined, n + 1];
    const seen = [];
    const mapped = a.map((v, j) => {
      seen.push(j);
      if (j === 0 && i % 2) { a[1] = i; delete a[3]; a.push(8); }
      return v;
    });
    return [seen, mapped, [...mapped], Object.keys(mapped), JSON.stringify(mapped)];
  },

  function inheritedSlot(i, n) {
    const a = Array(1);
    const before = [Array.prototype.length, a[0]];
    try {
      if (i % 2 === 0) Array.prototype[0] = n;
      return [before, a[0], JSON.stringify(a), JSON.stringify(a, (k, v) => v)];
    } finally {
      delete Array.prototype[0];
      Array.prototype.length = before[0];
    }
  },

  function liveMap(i, n) {
    const m = new Map([[1, n]]);
    const it = m.values();
    const first = it.next().value;
    if (i % 2) m.delete(1); else m.clear();
    m.set(2, n + 1);
    const next = it.next();
    return [first, next.done, next.value, it.next().done, m.size];
  },

  function liveSet(i, n) {
    const s = new Set([n]);
    const it = s.values();
    const first = it.next().value;
    if (i % 2) s.delete(n); else s.clear();
    s.add(n + 1);
    const next = it.next();
    return [first, next.done, next.value, it.next().done, s.size];
  },

  function mapCallback(i, n) {
    const m = new Map([[1, n]]);
    const seen = [];
    m.forEach((v, k) => {
      seen.push(v);
      if (k === 1) {
        if (i % 2) m.delete(k); else m.clear();
        m.set(2, n + 1);
      }
    });
    return [seen, [...m]];
  },

  function setCallback(i, n) {
    const s = new Set([n]);
    const seen = [];
    s.forEach(v => {
      seen.push(v);
      if (v === n) {
        if (i % 2) s.delete(v); else s.clear();
        s.add(n + 1);
      }
    });
    return [seen, [...s]];
  },

  function keyedJoin(i, n) {
    const id = "order-" + n;
    const keys = [-0, NaN, id, n, BigInt(n), null];
    const m = new Map(keys.map((k, j) => [k, j]));
    for (let j = 0; j < i % 24; j++) m.set("item-" + j, j);
    m.set(0, n);
    m.set(0 / 0, i);
    return [m.size, m.get("order-" + n), m.get(BigInt(n)), m.get(n), m.get(NaN), m.keys().next().value];
  },

  function closeIterator(i, n) {
    const log = [];
    let done = false;
    const cursor = {
      [Symbol.iterator]() { return this; },
      next() { const old = done; done = true; return { done: old, value: n }; },
      return() { log.push("close"); throw new RangeError(); },
    };
    try {
      for (const row of cursor) {
        log.push(row);
        if (i % 2) throw new TypeError();
        break;
      }
    } catch (e) {
      log.push(e.name);
    } finally {
      log.push("finally");
    }
    return log;
  },

  function validationFailure(i, n) {
    const doc = { id: n };
    if (i % 2) doc.loop = doc; else doc.quantity = BigInt(n);
    let caught;
    try {
      JSON.stringify(doc);
    } catch (e) {
      caught = [e.name, e instanceof TypeError];
    } finally {
      delete doc.loop;
      delete doc.quantity;
    }
    return [caught, JSON.stringify(doc)];
  },

  function cloneViews(i, n) {
    const bytes = new Uint8Array([i, n, 42, 7]);
    const input = { bytes, alias: bytes, slice: bytes.subarray(1, 3) };
    const copy = structuredClone(input);
    copy.slice[0] ^= 255;
    return [copy.bytes === copy.alias, copy.bytes.buffer === copy.slice.buffer,
      copy.bytes.buffer === bytes.buffer, [...bytes], [...copy.bytes], copy.slice.byteOffset];
  },

  function requestClosures(i, n) {
    class Request {
      constructor(id) { this.id = id; }
      count = 0;
      read = () => [this.id, ++this.count];
    }
    const a = new Request(n).read;
    const b = new Request(i).read;
    try {
      if (i % 2) throw a;
      return [a(), b(), a()];
    } catch (read) {
      return [b(), read(), b()];
    }
  },

  function lateChange(i, n) {
    // Let the same property load and addition get hot before changing the input.
    function total(row) { return (row.price ?? 0) + 1; }
    const x = i < 256 ? n : [null, -0, String(n), undefined, n / 10][i % 5];
    const row = i < 256 ? { price: x } : { id: n, price: x };
    return [total(row), total({ price: n })];
  },

  async function asyncRequests(i, n) {
    const log = [];
    async function handle(id, fail) {
      let local = id;
      try {
        await Promise.resolve();
        if (fail) throw id;
        return () => ++local;
      } finally {
        log.push(id);
      }
    }
    const settled = await Promise.allSettled([handle(n, i % 2 === 0), handle(-n, i % 2 !== 0)]);
    return [log, settled.map(r => r.status === "fulfilled" ? [r.value(), r.value()] : r.reason)];
  },

  async function asyncCursor(i, n) {
    const log = [];
    async function* query() {
      try { yield n; yield n + 1; } finally { log.push("close"); }
    }
    try {
      for await (const row of query()) {
        log.push(row);
        if (i % 2) throw new TypeError();
        break;
      }
    } catch (e) {
      log.push(e.name);
    }
    return log;
  },
];

// Standalone form of the edge:observe query. Keep its warmup and observation order.
// Likely paths below refer to bff3a31 (same engine as 234e5fe1).
function spreadLength(text) {
  return [...text].length;
}

function observe() {
  // jsonOrder: crates/kodra-vm/src/json.rs:2458-2483 walks shape insertion order.
  // The replacer control in documentKeys uses ordered keys in builtins.rs:20858.
  const doc = { z: 1 };
  doc["0"] = 2;

  // mapAfterClear / setAfterClear: crates/kodra-vm/src/builtins.rs:21524,21809
  // truncate storage. The next calls at 2736-2746 and 2756-2766 keep index 1,
  // skipping the new item at index 0. Compare delete() in liveMap/liveSet.
  const map = new Map([[1, "a"]]);
  const mi = map.values();
  mi.next();
  map.clear();
  map.set(2, "b");
  const set = new Set(["a"]);
  const si = set.values();
  si.next();
  set.clear();
  set.add("b");

  // noncharacter / clipped: crates/kodra-ast/src/wtf16.rs:7-11 encodes each as
  // two Rust chars. Both crates/kodra-vm/src/jit_v06_helpers.rs:264 (spread)
  // and crates/kodra-apex/src/loop_compiler/helpers_ic.rs:4623 (fused length)
  // operate on chars. The interpreter decodes at crates/kodra-vm/src/vm.rs:19788-19798.
  const lengths = [];
  for (let i = 0; i < 128; i++) lengths.push(spreadLength("a"));
  const normal = spreadLength("💡");
  const noncharacter = spreadLength("\ufdd0");
  const clipped = spreadLength("💡".slice(0, 1));

  // inherited: crates/kodra-vm/src/json.rs:2412-2428 reads slots directly and
  // writes null at 2339 for the hole. The replacer path looks up the inherited
  // value at crates/kodra-vm/src/builtins.rs:20746.
  const sparse = Array(1);
  const length = Array.prototype.length;
  let inherited;
  try {
    Array.prototype[0] = 47;
    inherited = JSON.stringify(sparse);
  } finally {
    delete Array.prototype[0];
    Array.prototype.length = length;
  }
  return {
    jsonOrder: JSON.stringify(doc),
    mapAfterClear: String(mi.next().value),
    setAfterClear: String(si.next().value),
    inherited,
    ascii: lengths.join("").length, normal, noncharacter, clipped,
  };
}

let opts;
try {
  opts = parseArgs({ options: {
    edge: { type: "boolean" },
    seed: { type: "string" },
    rows: { type: "string" },
    case: { type: "string" },
    emit: { type: "boolean" },
  } }).values;
} catch (e) {
  console.error(e.message);
  process.exit(2);
}
if (opts.edge && (opts.case !== undefined || opts.seed !== undefined || opts.rows !== undefined)) {
  console.error("--edge has fixed inputs and only accepts --emit");
  process.exit(2);
}
const seed = Number(opts.seed ?? 20261231);
const rows = Number(opts.rows ?? 384);
const selected = cases.filter(fn => opts.case === undefined || fn.name === opts.case);
if (!selected.length || (opts.emit && !opts.case && !opts.edge) || !Number.isInteger(rows) || rows < 1 ||
    rows > 1024 || !Number.isInteger(seed) || seed < 0 || seed > 0xffffffff) {
  console.error("Expected uint32 --seed, --rows=1..1024, --emit with --case or --edge. Cases:", cases.map(f => f.name).join(", "));
  process.exit(2);
}

// Generate in the driver only. Filtering or truncating a case preserves its prefix.
let state = seed;
const inputs = Array.from({ length: rows }, () => {
  state = (Math.imul(1664525, state) + 1013904223) >>> 0;
  return state >>> 16;
});

// The reporter uses a replacer to retain values that JSON ordinarily loses.
// No probe returns object literals as observations, so these tags cannot collide.
function preserve(k, v) {
  if (v === undefined) return { tag: Object.hasOwn(this, k) ? "undefined" : "hole" };
  if (typeof v === "bigint") return { bigint: String(v) };
  if (typeof v === "number") {
    if (Object.is(v, -0)) return { number: "-0" };
    if (!Number.isFinite(v)) return { number: String(v) };
  }
  if (v !== null && typeof v === "object" && !Array.isArray(v)) throw new Error("Expected tuple");
  return v;
}

function program(fn) {
  const isAsync = fn.constructor.name === "AsyncFunction";
  return [
    '"use strict";', preserve.toString(), fn.toString(),
    "const inputs = " + JSON.stringify(inputs) + ";",
    (isAsync ? "async " : "") + "function run() {",
    "  for (let i = 0; i < inputs.length; i++) {",
    "    let result;",
    "    try { result = ['ok', " + (isAsync ? "await " : "") + fn.name + "(i, inputs[i])]; }",
    "    catch (e) { result = ['throw', e instanceof Error ? e.name : String(e)]; }",
    "    console.log(JSON.stringify([i, result], preserve));",
    "  }",
    "}",
    "run();",
  ].join("\n") + "\n";
}

const modes = ["interp", "jit", "turbo"];
function runEngine(fn, src, mode) {
  const oracle = mode === "v8";
  const flags = oracle ? ["--input-type=commonjs", "-"] :
    ["eval", "--stdin", "--no-eval", "--json", "--stats", "--trace-jit",
      mode === "interp" ? "--no-jit" : "--jit"];
  const env = { TZ: "UTC", LANG: "C.UTF-8" };
  if (mode === "turbo") env.KODRA_TURBO = "all";
  const proc = spawnSync(oracle ? process.execPath : kodra, flags, {
    input: src, env, encoding: "utf8", timeout: 10000, killSignal: "SIGKILL", maxBuffer: 8 << 20,
  });
  if (proc.error) throw proc.error;
  if (proc.status !== 0) {
    throw new Error("exit " + (proc.signal ?? proc.status) + " " + (proc.stderr || proc.stdout).slice(0, 600));
  }
  let output = proc.stdout;
  let tiers = [];
  if (!oracle) {
    const report = JSON.parse(output);
    if (!report.ok || report.output_truncated || report.jit_trace.dropped) throw new Error("Incomplete report");
    const entries = report.stats.jit.jit_entry_calls;
    if (mode === "interp" ? entries !== 0 : rows >= 32 && !(entries > 0)) {
      throw new Error("Unexpected JIT entry count " + entries);
    }
    tiers = report.jit_trace.events.filter(e => e.name === fn.name && e.event === "compiled").map(e => e.tier);
    output = report.stdout;
  }
  return { output, tiers };
}

function execute(fn, src, mode) {
  const { output, tiers } = runEngine(fn, src, mode);
  const lines = output.trimEnd().split("\n");
  if (lines.length !== rows) throw new Error("Expected " + rows + " rows, got " + lines.length);
  const results = lines.map((line, i) => {
    const [index, result] = JSON.parse(line);
    if (index !== i || !Array.isArray(result) || result.length !== 2 ||
        (result[0] !== "ok" && (mode === "v8" || result[0] !== "throw"))) {
      throw new Error("Unexpected row " + line);
    }
    return JSON.stringify(result);
  });
  return { results, compiled: tiers.length > 0 };
}

function compareEdge(src) {
  // Verify the oracle and both controls, then compare each field independently.
  const oracle = JSON.parse(runEngine(spreadLength, src, "v8").output);
  assert.deepEqual(oracle, {
    ascii: 128, normal: 1, clipped: 1, noncharacter: 1,
    jsonOrder: '{"0":2,"z":1}', inherited: "[47]", mapAfterClear: "b", setAfterClear: "b",
  });
  const fields = Object.keys(oracle).sort();
  const results = modes.map(mode => {
    const { output, tiers } = runEngine(spreadLength, src, mode);
    const values = JSON.parse(output);
    assert.deepEqual(Object.keys(values).sort(), fields);
    console.log(mode, "spreadLength=" + (tiers.join(",") || "uncompiled"));
    return values;
  });
  console.log("field V8 interp jit turbo");
  for (const key of fields) {
    console.log(key, ...[oracle, ...results].map(r => JSON.stringify(r[key])));
  }
  const counts = results.map(r => fields.filter(k => !Object.is(r[k], oracle[k])).length);
  console.log("edge:observe diffs vs V8 (interp/jit/turbo)=" + counts.join("/") + " fields=" + fields.length);
  return counts.some(Boolean) ? 1 : 0;
}

function compare() {
  console.log("diffs vs V8 in interp/jit/turbo order (turbo uses KODRA_TURBO=all)");
  console.log("Node " + process.version + " V8 " + process.versions.v8 +
    " seed=" + seed + " cases=" + selected.length + " rows=" + rows);
  const failures = modes.map(() => 0), compiled = modes.map(() => 0);
  let checked = 0, divergent = 0, tierDiffs = 0, jitVsTurbo = 0, invalid = 0;
  for (const fn of selected) {
    const src = program(fn);
    let mode = "v8";
    try {
      const expected = execute(fn, src, mode).results;
      const runs = [];
      for (mode of modes) runs.push(execute(fn, src, mode));
      const counts = modes.map(() => 0);
      let first, firstTier;
      for (let i = 0; i < rows; i++) {
        const got = runs.map(r => r.results[i]);
        if (got.every(v => v === expected[i])) continue;
        divergent++;
        got.forEach((v, j) => { if (v !== expected[i]) counts[j]++; });
        const sample = "row=" + i + " n=" + inputs[i] + " V8=" + expected[i];
        first ??= sample + " interp=" + got[0];
        if (got[0] !== got[1] || got[0] !== got[2]) {
          tierDiffs++;
          if (got[1] !== got[2]) jitVsTurbo++;
          firstTier ??= sample + " interp=" + got[0] + " jit=" + got[1] + " turbo=" + got[2];
        }
      }
      checked += rows;
      runs.forEach((r, j) => {
        failures[j] += counts[j];
        if (r.compiled) compiled[j]++;
      });
      console.log(fn.name, "diffs=" + counts.join("/"), firstTier ?? first ?? "OK");
    } catch (e) {
      invalid++;
      console.error(fn.name, mode, e.message);
    }
  }
  console.log("interp/jit/turbo compiled probes=" + compiled.join("/") +
    " diffs vs V8=" + failures.join("/") + " divergent=" + divergent + "/" + checked +
    " interp vs either JIT=" + tierDiffs + " jit vs turbo=" + jitVsTurbo + " invalid cases=" + invalid);
  return invalid ? 2 : divergent ? 1 : 0;
}

if (opts.edge) {
  const src = ['"use strict";', spreadLength.toString(), observe.toString(),
    "console.log(JSON.stringify(observe()));", ""].join("\n");
  if (opts.emit) process.stdout.write(src);
  else {
    try {
      process.exitCode = compareEdge(src);
    } catch (e) {
      console.error("edge:observe", e.message);
      process.exitCode = 2;
    }
  }
} else if (opts.emit) {
  process.stdout.write(program(selected[0]));
} else {
  process.exitCode = compare();
}

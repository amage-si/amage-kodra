// Real-World Parity R4: Unmodified superjson@2.2.7 rich JS serialization (Date, Map, Set, BigInt, RegExp, undefined, specials)
import superjson from "./vendor/superjson.mjs";

function fnv1a(str, seed = 2166136261) {
  let h = seed >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}

function makeRichGraph(idx) {
  const baseMs = 1700000000000 + idx * 86400000 + (idx % 997);
  const ledger = new Map([
    ["opening", BigInt(1000000000000000000n) + BigInt(idx * 9973)],
    ["delta", BigInt(-420000000000000n) - BigInt(idx)],
    ["fee", BigInt(idx % 500)],
  ]);
  const permissions = new Set(["read", "write", `scope_${idx % 7}`, `tenant_${idx % 13}`]);
  return {
    id: `tx_${idx}`,
    createdAt: new Date(baseMs),
    expiresAt: new Date(baseMs + 3600_000),
    optionalNote: idx % 2 === 0 ? undefined : `note-${idx}`,
    metrics: {
      ratio: idx % 5 === 0 ? Number.NaN : (idx + 1) / 7,
      boundHi: Number.POSITIVE_INFINITY,
      boundLo: Number.NEGATIVE_INFINITY,
      negZero: -0,
    },
    matcher: new RegExp(`^ord_${idx % 16}_[a-z]+$`, idx % 2 === 0 ? "gi" : "m"),
    ledger,
    permissions,
    nested: [
      { when: new Date(baseMs + 1000), big: 9007199254740993n + BigInt(idx), absent: undefined },
      { when: new Date(baseMs + 2000), tags: new Set([1, 2, idx % 10]), map: new Map([[idx, "v" + idx]]) },
    ],
  };
}

const GRAPHS = [];
for (let i = 0; i < 64; i++) {
  GRAPHS.push(makeRichGraph(i));
}

function runSuperjson(rounds) {
  let totalLen = 0;
  let verified = 0;
  let hash = 2166136261;

  for (let r = 0; r < rounds; r++) {
    for (let i = 0; i < GRAPHS.length; i++) {
      const encoded = superjson.stringify(GRAPHS[i]);
      totalLen += encoded.length;
      hash = fnv1a(encoded, hash);

      const decoded = superjson.parse(encoded);
      const ok =
        decoded.createdAt instanceof Date &&
        decoded.createdAt.getTime() === GRAPHS[i].createdAt.getTime() &&
        decoded.ledger instanceof Map &&
        decoded.ledger.get("opening") === GRAPHS[i].ledger.get("opening") &&
        decoded.permissions instanceof Set &&
        decoded.permissions.has(`scope_${i % 7}`) &&
        decoded.matcher instanceof RegExp &&
        decoded.matcher.flags === GRAPHS[i].matcher.flags &&
        Object.is(decoded.metrics.negZero, -0) &&
        decoded.metrics.boundHi === Infinity &&
        decoded.metrics.boundLo === -Infinity &&
        "optionalNote" in decoded &&
        decoded.nested[0].big === 9007199254740993n + BigInt(i);
      if (!ok) throw new Error(`superjson fidelity mismatch at i=${i}`);
      verified++;
    }
  }
  return `len=${totalLen},ok=${verified},h=${hash.toString(16)}`;
}

// Warmup
runSuperjson(1);

const t0 = performance.now();
const checksum = runSuperjson(6);
const t1 = performance.now();
console.log("R4_superjson_rich_serde", checksum, (t1 - t0).toFixed(2) + "ms");

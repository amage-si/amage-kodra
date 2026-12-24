// Blind Real-World Suite B4: Unmodified lodash-es@4.18.1 data transformation, grouping, deep merge & sorting pipeline
import {
  groupBy,
  orderBy,
  cloneDeep,
  merge,
  uniqBy,
  keyBy,
  chunk,
  flattenDeep,
  pick,
  omit,
  partition,
  countBy,
  sumBy,
  mapValues,
  isEqual,
} from "./vendor/lodash-es.mjs";

function fnv1a(str, seed = 2166136261) {
  let h = seed >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}

const DEFAULT_CFG = {
  retry: { max: 3, backoffMs: 250, jitter: true },
  limits: { qps: 100, burst: 250, payloadKb: 512 },
  flags: { audit: true, compress: false, strict: true },
};

function buildRecords(count) {
  const regions = ["sa-east-1", "us-east-1", "eu-west-1", "ap-south-1"];
  const services = ["billing", "auth", "search", "catalog", "notify", "export"];
  const statuses = ["ok", "ok", "ok", "degraded", "error"];
  const out = [];
  for (let i = 0; i < count; i++) {
    out.push({
      id: "ev_" + (10000 + i),
      dedupKey: `${services[i % services.length]}:${i % 140}`,
      region: regions[i % regions.length],
      service: services[(i * 5) % services.length],
      status: statuses[(i * 7) % statuses.length],
      latencyMs: 12 + ((i * 37) % 480),
      bytes: 256 + ((i * 131) % 8192),
      active: i % 4 !== 0,
      nested: [i % 7, [i % 11, [i % 13]]],
      cfgOverride: {
        retry: { max: 2 + (i % 4) },
        limits: { qps: 50 + (i % 5) * 25 },
        flags: { compress: i % 2 === 0 },
      },
    });
  }
  return out;
}

const RECORDS = buildRecords(420);

function runPipeline(rounds) {
  let activeTotal = 0;
  let uniqTotal = 0;
  let equalChecks = 0;
  let sumLatency = 0;
  let flatSum = 0;
  let hash = 2166136261;

  for (let r = 0; r < rounds; r++) {
    const [active, inactive] = partition(RECORDS, (x) => x.active);
    activeTotal += active.length;

    const deduped = uniqBy(active, "dedupKey");
    uniqTotal += deduped.length;

    const byRegion = groupBy(deduped, "region");
    const regionSummary = mapValues(byRegion, (rows) => {
      const sorted = orderBy(rows, ["latencyMs", "bytes"], ["desc", "asc"]);
      const counts = countBy(sorted, "status");
      const totalLat = sumBy(sorted, "latencyMs");
      const top = pick(sorted[0], ["id", "service", "latencyMs"]);
      const slimTail = omit(sorted[sorted.length - 1], ["cfgOverride", "nested"]);
      return {
        n: sorted.length,
        totalLat,
        ok: counts.ok || 0,
        err: counts.error || 0,
        topId: top.id,
        tailId: slimTail.id,
      };
    });

    const regionKeys = Object.keys(regionSummary).sort();
    for (let k = 0; k < regionKeys.length; k++) {
      const rk = regionKeys[k];
      const s = regionSummary[rk];
      sumLatency += s.totalLat;
      hash = fnv1a(`${rk}:${s.n}:${s.totalLat}:${s.ok}:${s.err}:${s.topId}:${s.tailId}`, hash);
    }

    const byId = keyBy(deduped, "id");
    const batches = chunk(deduped, 16);
    for (let b = 0; b < batches.length; b++) {
      const batch = batches[b];
      const head = batch[0];
      const merged = merge(cloneDeep(DEFAULT_CFG), head.cfgOverride);
      const cloned = cloneDeep(merged);
      if (isEqual(merged, cloned) && byId[head.id] === head) {
        equalChecks++;
      }
      const flat = flattenDeep(batch.map((x) => x.nested));
      for (let j = 0; j < flat.length; j++) flatSum += flat[j];
    }

    if (inactive.length > 0) {
      hash = fnv1a(inactive[0].id + ":" + inactive.length, hash);
    }
  }

  return `act=${activeTotal},uniq=${uniqTotal},eq=${equalChecks},lat=${sumLatency},flat=${flatSum},h=${hash.toString(16)}`;
}

// Warmup
runPipeline(2);

const t0 = performance.now();
const checksum = runPipeline(130);
const t1 = performance.now();
console.log("B4_lodash_data_transforms", checksum, (t1 - t0).toFixed(2) + "ms");

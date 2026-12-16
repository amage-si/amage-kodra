// Long-Running Steady-State L1: Sustained JSON HTTP API service pipeline (parse -> validate -> enrich -> stringify)
// Calibrated for 1.5s - 3.0s steady-state execution on Node v26 (V8 TurboFan/Maglev) & Bun (JSC FTL).

function fnv1a(str, seed) {
  let h = seed >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}

const REGIONS = ["us-east-1", "sa-east-1", "eu-west-1", "ap-northeast-1"];
const TIERS = ["free", "pro", "enterprise"];
const CURRENCIES = ["USD", "BRL", "EUR"];

function buildRawRequests(count) {
  const reqs = [];
  for (let i = 0; i < count; i++) {
    const items = [];
    const nItems = 6 + (i % 7);
    for (let j = 0; j < nItems; j++) {
      items.push({
        sku: "SKU-" + (1000 + ((i * 13 + j * 7) % 400)),
        name: "Cloud Compute Unit " + ((i + j) % 25),
        qty: 1 + ((i + j) % 5),
        unitCents: 199 + ((i * 31 + j * 17) % 2500),
        taxable: (i + j) % 3 !== 0,
        tags: ["compute", "tier-" + (j % 4), (j % 2 === 0 ? "billable" : "promo")],
      });
    }
    const payload = {
      requestId: "req_" + (1000000 + i).toString(36),
      tenantId: "tnt_" + (i % 64),
      timestampMs: 1700000000000 + i * 1000,
      region: REGIONS[i % REGIONS.length],
      customer: {
        id: "cust_" + (1000 + (i % 500)),
        email: "ops" + (i % 200) + "@acme-cloud.example",
        tier: TIERS[i % TIERS.length],
        vip: i % 5 === 0,
      },
      currency: CURRENCIES[i % CURRENCIES.length],
      coupon: i % 4 === 0 ? "SPRING15" : null,
      items,
      meta: { source: "api-gw", version: 2, retries: i % 3 },
    };
    reqs.push(JSON.stringify(payload));
  }
  return reqs;
}

const RAW_REQUESTS = buildRawRequests(64);

function handleRequest(rawJson, seq) {
  const req = JSON.parse(rawJson);
  const items = req.items;
  let subtotal = 0;
  let taxTotal = 0;
  const normalized = [];

  for (let i = 0; i < items.length; i++) {
    const it = items[i];
    const line = it.qty * it.unitCents;
    subtotal += line;
    const tax = it.taxable ? Math.floor(line * 0.085) : 0;
    taxTotal += tax;
    if (line >= 500) {
      normalized.push({
        sku: it.sku,
        line,
        tax,
        tagCount: it.tags.length,
      });
    }
  }

  normalized.sort((a, b) => b.line - a.line);

  let discount = 0;
  if (req.coupon === "SPRING15") {
    discount = Math.floor(subtotal * 0.15);
  } else if (req.customer.vip) {
    discount = Math.floor(subtotal * 0.05);
  }

  const grandTotal = subtotal - discount + taxTotal;
  const response = {
    ok: true,
    seq,
    requestId: req.requestId,
    tenantId: req.tenantId,
    region: req.region,
    tier: req.customer.tier,
    currency: req.currency,
    subtotal,
    discount,
    taxTotal,
    grandTotal,
    topItems: normalized.slice(0, 4),
  };
  return JSON.stringify(response);
}

function runService(totalRequests) {
  const n = RAW_REQUESTS.length;
  let totalBytes = 0;
  let hash = 2166136261;
  for (let i = 0; i < totalRequests; i++) {
    const resp = handleRequest(RAW_REQUESTS[i & (n - 1)], i);
    totalBytes += resp.length;
    if ((i & 31) === 0) {
      hash = fnv1a(resp, hash);
    }
  }
  return `reqs=${totalRequests},bytes=${totalBytes},h=${hash.toString(16)}`;
}

// Warmup (trigger full JIT tier-up before timing)
runService(2500);

const t0 = performance.now();
const checksum = runService(500000);
const t1 = performance.now();
console.log("L1_json_http_service", checksum, (t1 - t0).toFixed(2) + "ms");

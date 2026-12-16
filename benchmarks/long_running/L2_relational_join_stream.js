// Long-Running Steady-State L2: Sustained relational Map/Set hash-join, multi-key grouping & top-K aggregation
// Calibrated for 1.5s - 3.0s steady-state execution on Node v26 (V8 TurboFan/Maglev) & Bun (JSC FTL).

const NUM_CUSTOMERS = 12000;
const NUM_PRODUCTS = 800;
const NUM_ORDERS = 60000;

const CUSTOMERS = [];
for (let i = 0; i < NUM_CUSTOMERS; i++) {
  CUSTOMERS.push({
    id: "cust_" + i,
    region: "R" + (i % 16),
    segment: i % 5 === 0 ? "enterprise" : (i % 3 === 0 ? "mid" : "smb"),
    vip: (i & 7) === 0,
  });
}

const PRODUCTS = [];
for (let i = 0; i < NUM_PRODUCTS; i++) {
  PRODUCTS.push({
    sku: "sku_" + i,
    category: "cat_" + (i % 12),
    marginBps: 1500 + (i % 3500),
  });
}

const ORDERS = [];
for (let i = 0; i < NUM_ORDERS; i++) {
  ORDERS.push({
    id: i,
    customerId: "cust_" + ((i * 7919 + 13) % NUM_CUSTOMERS),
    sku: "sku_" + ((i * 3571 + 7) % NUM_PRODUCTS),
    amount: 25 + ((i * 29) % 450),
    refunded: (i % 37) === 0,
  });
}

function runJoinStream(rounds) {
  let grandSum = 0;
  let grandMargin = 0;
  let totalDistinct = 0;

  for (let r = 0; r < rounds; r++) {
    const custById = new Map();
    for (let i = 0; i < CUSTOMERS.length; i++) {
      custById.set(CUSTOMERS[i].id, CUSTOMERS[i]);
    }
    const prodBySku = new Map();
    for (let i = 0; i < PRODUCTS.length; i++) {
      prodBySku.set(PRODUCTS[i].sku, PRODUCTS[i]);
    }

    const regionRev = new Map();
    const catMargin = new Map();
    const vipSkus = new Set();
    const activeCustomers = new Set();

    const offset = (r * 97) % NUM_ORDERS;
    for (let i = 0; i < NUM_ORDERS; i++) {
      const o = ORDERS[(i + offset) % NUM_ORDERS];
      if (o.refunded) continue;
      const c = custById.get(o.customerId);
      const p = prodBySku.get(o.sku);
      if (c !== undefined && p !== undefined) {
        const rev = (regionRev.get(c.region) || 0) + o.amount;
        regionRev.set(c.region, rev);

        const m = Math.floor((o.amount * p.marginBps) / 10000);
        catMargin.set(p.category, (catMargin.get(p.category) || 0) + m);

        if (c.vip) {
          vipSkus.add(o.sku);
          activeCustomers.add(c.id);
        }
      }
    }

    let roundRev = 0;
    for (const v of regionRev.values()) roundRev += v;
    let roundMargin = 0;
    for (const v of catMargin.values()) roundMargin += v;

    grandSum += roundRev;
    grandMargin += roundMargin;
    totalDistinct += vipSkus.size + activeCustomers.size;
  }

  return `rev=${grandSum},margin=${grandMargin},distinct=${totalDistinct}`;
}

// Warmup
runJoinStream(4);

const t0 = performance.now();
const checksum = runJoinStream(450);
const t1 = performance.now();
console.log("L2_relational_join_stream", checksum, (t1 - t0).toFixed(2) + "ms");

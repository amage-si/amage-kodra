// Benchmark 12: In-memory relational hash-join & group-by using Map and Set (50k orders x 10k customers)
const CUSTOMERS = [];
for (let i = 0; i < 10000; i++) {
  CUSTOMERS.push({
    id: "cust_" + i,
    region: "R" + (i % 12),
    vip: i % 8 === 0,
  });
}

const ORDERS = [];
for (let i = 0; i < 50000; i++) {
  ORDERS.push({
    id: i,
    customerId: "cust_" + ((i * 7919) % 10000),
    amount: 25 + (i % 400),
    sku: "sku_" + (i % 600),
  });
}

function runHashJoin(rounds) {
  let checksum = 0;
  for (let r = 0; r < rounds; r++) {
    const custById = new Map();
    for (let i = 0; i < CUSTOMERS.length; i++) {
      custById.set(CUSTOMERS[i].id, CUSTOMERS[i]);
    }
    const regionTotals = new Map();
    const vipSkus = new Set();
    for (let i = 0; i < ORDERS.length; i++) {
      const o = ORDERS[i];
      const c = custById.get(o.customerId);
      if (c !== undefined) {
        const prev = regionTotals.get(c.region) || 0;
        regionTotals.set(c.region, prev + o.amount);
        if (c.vip) {
          vipSkus.add(o.sku);
        }
      }
    }
    let sum = 0;
    for (const v of regionTotals.values()) {
      sum += v;
    }
    checksum += sum + vipSkus.size;
  }
  return checksum;
}

// Warmup
runHashJoin(1);

const t0 = performance.now();
const res = runHashJoin(5);
const t1 = performance.now();
console.log("map_set_index_join", res, (t1 - t0).toFixed(2) + "ms");

// Benchmark 07: Large nested JSON payload (~1.4 MB) parse + filter + aggregate + stringify
function buildPayload(usersCount, ordersPerUser) {
  const users = [];
  for (let u = 0; u < usersCount; u++) {
    const orders = [];
    for (let o = 0; o < ordersPerUser; o++) {
      orders.push({
        orderId: "ord_" + u + "_" + o,
        sku: "SKU-" + ((u * 31 + o * 17) % 500),
        qty: (o % 5) + 1,
        priceCents: 1990 + ((u * 13 + o * 7) % 25000),
        paid: (u + o) % 4 !== 0,
        tags: ["br", (o % 2 === 0) ? "pix" : "card", "v" + (u % 3)],
        note: "Pedido cliente #" + u + " item " + o + " — entrega rápida \"expressa\"",
      });
    }
    users.push({
      id: "usr_" + u.toString(36).padStart(8, "0"),
      name: "Cliente " + u + " São Paulo",
      active: u % 5 !== 0,
      tier: u % 3 === 0 ? "enterprise" : (u % 2 === 0 ? "pro" : "free"),
      score: (u * 97) % 1000,
      orders,
    });
  }
  return JSON.stringify({ version: 4, generatedAt: 1734180000000, users });
}

const PAYLOAD = buildPayload(320, 15);

function processPayload(raw, rounds) {
  let checksum = 0;
  for (let r = 0; r < rounds; r++) {
    const data = JSON.parse(raw);
    const summary = [];
    const users = data.users;
    for (let i = 0; i < users.length; i++) {
      const u = users[i];
      if (!u.active) continue;
      let totalCents = 0;
      let paidOrders = 0;
      const orders = u.orders;
      for (let j = 0; j < orders.length; j++) {
        const o = orders[j];
        if (o.paid) {
          totalCents += o.priceCents * o.qty;
          paidOrders++;
        }
      }
      summary.push({ id: u.id, tier: u.tier, paidOrders, totalCents });
    }
    const out = JSON.stringify({ count: summary.length, summary });
    checksum += out.length + summary[summary.length - 1].totalCents;
  }
  return checksum;
}

// Warmup
processPayload(PAYLOAD, 2);

const t0 = performance.now();
const res = processPayload(PAYLOAD, 12);
const t1 = performance.now();
console.log("json_large_payload", res, (t1 - t0).toFixed(2) + "ms");

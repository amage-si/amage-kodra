// Benchmark 06: Polymorphic object shapes & class method dispatch
// 3 distinct shape variants of Convex-like event records aggregated over 20,000 events x 20 passes.

class PaymentEvent {
  constructor(id, tenantId, amount, fee, settled, meta) {
    this.id = id;
    this.kind = 1;
    this.tenantId = tenantId;
    this.amount = amount;
    this.fee = fee;
    this.settled = settled;
    this.meta = meta;
  }

  netAmount() {
    return this.settled === 1 ? this.amount - this.fee : this.amount * 0.5;
  }

  score(weight) {
    return this.netAmount() * weight + (this.tenantId % 17);
  }
}

class RefundEvent {
  constructor(id, tenantId, amount, fee, partial, meta) {
    // Intentionally different property layout & order -> distinct Hidden Class / Shape
    this.tenantId = tenantId;
    this.reasonCode = (id % 5) + 1;
    this.id = id;
    this.fee = fee;
    this.amount = amount;
    this.kind = 2;
    this.partial = partial;
    this.meta = meta;
  }

  netAmount() {
    return this.partial === 1 ? -(this.amount * 0.5 + this.fee) : -(this.amount + this.fee);
  }

  score(weight) {
    return this.netAmount() * weight - this.reasonCode * 2;
  }
}

class UsageEvent {
  constructor(id, tenantId, units, unitPrice, tier, meta) {
    // Third distinct Hidden Class / Shape
    this.units = units;
    this.unitPrice = unitPrice;
    this.amount = units * unitPrice;
    this.id = id;
    this.kind = 3;
    this.tenantId = tenantId;
    this.tier = tier;
    this.meta = meta;
  }

  netAmount() {
    return this.amount * (this.tier === 2 ? 0.9 : 1.0);
  }

  score(weight) {
    return this.netAmount() * weight + this.units * 0.25;
  }
}

function makeEvents(n) {
  const events = [];
  for (let i = 0; i < n; i++) {
    const tenant = i % 250;
    const mod = i % 3;
    if (mod === 0) {
      const meta = { source: 1, priority: i % 4 };
      events.push(
        new PaymentEvent(i, tenant, 50 + (i % 400) * 1.25, 2.5 + (i % 7) * 0.5, i % 2, meta)
      );
    } else if (mod === 1) {
      const meta = { priority: i % 4, retries: i % 3, source: 2 };
      events.push(
        new RefundEvent(i, tenant, 20 + (i % 150) * 0.75, 1.5, i % 4 === 0 ? 1 : 0, meta)
      );
    } else {
      const meta = { region: i % 5, source: 3, priority: i % 4, shard: i % 8 };
      events.push(
        new UsageEvent(i, tenant, 10 + (i % 60), 0.75 + (i % 5) * 0.1, i % 3, meta)
      );
    }
  }
  return events;
}

function aggregatePolymorphic(events) {
  let gross = 0;
  let weighted = 0;
  let prioritySum = 0;
  let tenantFold = 0;
  let payments = 0;
  let refunds = 0;
  let usages = 0;

  const len = events.length;
  for (let i = 0; i < len; i++) {
    const ev = events[i];
    // 3-way polymorphic property loads across distinct shapes
    gross += ev.amount;
    tenantFold += ev.tenantId;
    prioritySum += ev.meta.priority + ev.meta.source;

    // 3-way polymorphic method dispatch
    weighted += ev.score(1.05);

    const k = ev.kind;
    if (k === 1) {
      payments++;
    } else if (k === 2) {
      refunds++;
    } else {
      usages++;
    }
  }
  return { gross, weighted, prioritySum, tenantFold, payments, refunds, usages };
}

const events = makeEvents(20000);

// Warmup (primes polymorphic inline caches & JIT compilation)
aggregatePolymorphic(events);

const t0 = performance.now();
let acc = 0;
for (let pass = 0; pass < 20; pass++) {
  const res = aggregatePolymorphic(events);
  acc += res.gross + res.weighted + res.prioritySum + res.payments - res.refunds + res.usages;
}
const t1 = performance.now();
console.log("shapes_polymorphic", Math.round(acc), (t1 - t0).toFixed(2) + "ms");

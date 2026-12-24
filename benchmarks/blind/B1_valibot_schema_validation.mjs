// Blind Real-World Suite B1: Unmodified valibot@1.6.0 schema validation, transforms, refinements & issue formatting
import * as v from "./vendor/valibot.mjs";

function fnv1a(str, seed = 2166136261) {
  let h = seed >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}

const LineItemSchema = v.object({
  sku: v.pipe(v.string(), v.minLength(3), v.maxLength(24), v.regex(/^[A-Z0-9-]+$/)),
  qty: v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(100)),
  unitCents: v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(1_000_000)),
});

const PaymentSchema = v.variant("kind", [
  v.object({
    kind: v.literal("card"),
    last4: v.pipe(v.string(), v.regex(/^\d{4}$/)),
    brand: v.picklist(["visa", "mastercard", "amex"]),
    installments: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(12)), 1),
  }),
  v.object({
    kind: v.literal("pix"),
    txid: v.pipe(v.string(), v.minLength(10), v.maxLength(35)),
    instant: v.optional(v.boolean(), true),
  }),
  v.object({
    kind: v.literal("invoice"),
    poNumber: v.pipe(v.string(), v.minLength(4), v.maxLength(32)),
    netDays: v.pipe(
      v.picklist(["15", "30", "60"]),
      v.transform((s) => Number(s)),
    ),
  }),
]);

const OrderSchema = v.pipe(
  v.object({
    orderId: v.pipe(v.string(), v.regex(/^ord_[0-9a-z]{6,}$/)),
    customer: v.object({
      id: v.pipe(v.number(), v.integer(), v.minValue(1)),
      email: v.pipe(
        v.string(),
        v.email(),
        v.transform((s) => s.toLowerCase()),
      ),
      tier: v.picklist(["free", "pro", "enterprise"]),
      tags: v.optional(v.pipe(v.array(v.pipe(v.string(), v.minLength(2), v.maxLength(16))), v.maxLength(8)), []),
    }),
    currency: v.picklist(["USD", "BRL", "EUR"]),
    coupon: v.optional(v.pipe(v.string(), v.regex(/^[A-Z0-9_-]{4,12}$/))),
    items: v.pipe(v.array(LineItemSchema), v.minLength(1), v.maxLength(20)),
    payment: PaymentSchema,
    metadata: v.optional(v.record(v.string(), v.union([v.string(), v.number(), v.boolean()])), {}),
  }),
  v.transform((order) => {
    let subtotal = 0;
    for (let i = 0; i < order.items.length; i++) {
      subtotal += order.items[i].qty * order.items[i].unitCents;
    }
    const discount = order.coupon ? Math.floor(subtotal * 0.1) : 0;
    return { ...order, subtotal, discount, total: subtotal - discount };
  }),
  v.check((order) => order.total >= 100, "Order total must be at least 100 cents"),
  v.check((order) => order.customer.tier !== "free" || order.items.length <= 5, "Free tier limited to 5 items"),
);

function buildPayloads(count) {
  const tiers = ["free", "pro", "enterprise"];
  const currencies = ["USD", "BRL", "EUR"];
  const brands = ["visa", "mastercard", "amex"];
  const out = [];
  for (let i = 0; i < count; i++) {
    const mode = i % 8;
    const payKind = i % 3;
    const payment =
      payKind === 0
        ? { kind: "card", last4: String(1000 + (i % 9000)), brand: brands[i % 3], installments: 1 + (i % 6) }
        : payKind === 1
          ? { kind: "pix", txid: "PIXTXID" + String(100000 + i) }
          : { kind: "invoice", poNumber: "PO-" + (10000 + i), netDays: i % 2 === 0 ? "30" : "60" };

    const base = {
      orderId: "ord_" + (100000000 + i).toString(36),
      customer: {
        id: i + 1,
        email: `User.${i}@Example-Corp.COM`,
        tier: tiers[i % 3],
        tags: ["web", "v" + (i % 5)],
      },
      currency: currencies[i % 3],
      coupon: i % 4 === 0 ? "SAVE10" : undefined,
      items: [
        { sku: "SKU-" + (100 + (i % 50)), qty: 1 + (i % 4), unitCents: 250 + (i % 20) * 50 },
        { sku: "ADDON-" + (i % 15), qty: 1, unitCents: 150 + (i % 5) * 25 },
      ],
      payment,
      metadata: { region: "sa-east-" + (i % 3), retry: i % 2 === 0, attempt: (i % 4) + 1 },
    };

    if (mode === 5) {
      base.customer.email = "not-an-email";
      base.items[0].qty = 0;
      base.items[0].sku = "x!";
    } else if (mode === 7) {
      base.items = [{ sku: "TINY-1", qty: 1, unitCents: 50 }];
      base.coupon = undefined;
    }
    out.push(base);
  }
  return out;
}

const PAYLOADS = buildPayloads(400);

function runValidation(rounds) {
  let okCount = 0;
  let errCount = 0;
  let totalCents = 0;
  let issueCount = 0;
  let hash = 2166136261;

  for (let r = 0; r < rounds; r++) {
    for (let i = 0; i < PAYLOADS.length; i++) {
      const res = v.safeParse(OrderSchema, PAYLOADS[i]);
      if (res.success) {
        okCount++;
        totalCents += res.output.total;
        hash = fnv1a(res.output.orderId + ":" + res.output.customer.email + ":" + res.output.total, hash);
      } else {
        errCount++;
        const issues = res.issues;
        issueCount += issues.length;
        for (let k = 0; k < issues.length; k++) {
          const path = issues[k].path ? issues[k].path.map((p) => String(p.key)).join(".") : "";
          hash = fnv1a(issues[k].type + "@" + path, hash);
        }
      }
    }
  }
  return `ok=${okCount},err=${errCount},issues=${issueCount},cents=${totalCents},h=${hash.toString(16)}`;
}

// Warmup
runValidation(2);

const t0 = performance.now();
const checksum = runValidation(40);
const t1 = performance.now();
console.log("B1_valibot_schema_validation", checksum, (t1 - t0).toFixed(2) + "ms");

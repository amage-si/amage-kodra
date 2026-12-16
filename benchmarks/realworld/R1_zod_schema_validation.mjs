// Real-World Parity R1: Unmodified zod@4.6.7 schema validation, transforms, refinements & error formatting
import { z } from "./vendor/zod.mjs";

function fnv1a(str, seed = 2166136261) {
  let h = seed >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}

const LineItemSchema = z.object({
  sku: z.string().min(3).max(24).regex(/^[A-Z0-9-]+$/),
  qty: z.number().int().min(1).max(100),
  unitCents: z.number().int().positive().max(1_000_000),
});

const PaymentSchema = z.discriminatedUnion("kind", [
  z.object({
    kind: z.literal("card"),
    last4: z.string().regex(/^\d{4}$/),
    brand: z.enum(["visa", "mastercard", "amex"]),
    installments: z.number().int().min(1).max(12).default(1),
  }),
  z.object({
    kind: z.literal("pix"),
    txid: z.string().min(10).max(35),
    instant: z.boolean().default(true),
  }),
  z.object({
    kind: z.literal("invoice"),
    poNumber: z.string().min(4).max(32),
    netDays: z.enum(["15", "30", "60"]).transform((s) => Number(s)),
  }),
]);

const OrderSchema = z
  .object({
    orderId: z.string().regex(/^ord_[0-9a-z]{6,}$/),
    customer: z.object({
      id: z.number().int().positive(),
      email: z.string().email().transform((s) => s.toLowerCase()),
      tier: z.enum(["free", "pro", "enterprise"]),
      tags: z.array(z.string().min(2).max(16)).max(8).default([]),
    }),
    currency: z.enum(["USD", "BRL", "EUR"]),
    coupon: z.string().regex(/^[A-Z0-9_-]{4,12}$/).optional(),
    items: z.array(LineItemSchema).min(1).max(20),
    payment: PaymentSchema,
    metadata: z.record(z.string(), z.union([z.string(), z.number(), z.boolean()])).default({}),
  })
  .transform((order) => {
    let subtotal = 0;
    for (let i = 0; i < order.items.length; i++) {
      subtotal += order.items[i].qty * order.items[i].unitCents;
    }
    const discount = order.coupon ? Math.floor(subtotal * 0.1) : 0;
    return { ...order, subtotal, discount, total: subtotal - discount };
  })
  .refine((order) => order.total >= 100, {
    message: "Order total must be at least 100 cents",
    path: ["items"],
  })
  .refine((order) => order.customer.tier !== "free" || order.items.length <= 5, {
    message: "Free tier limited to 5 items",
    path: ["customer", "tier"],
  });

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
      // Invalid email + negative qty + bad SKU
      base.customer.email = "not-an-email";
      base.items[0].qty = 0;
      base.items[0].sku = "x!";
    } else if (mode === 7) {
      // Triggers cross-field refinement (total < 100) or free-tier item limit
      base.items = [{ sku: "TINY-1", qty: 1, unitCents: 50 }];
      base.coupon = undefined;
    }
    out.push(base);
  }
  return out;
}

const PAYLOADS = buildPayloads(320);

function runValidation(rounds) {
  let okCount = 0;
  let errCount = 0;
  let totalCents = 0;
  let issueCount = 0;
  let hash = 2166136261;

  for (let r = 0; r < rounds; r++) {
    for (let i = 0; i < PAYLOADS.length; i++) {
      const res = OrderSchema.safeParse(PAYLOADS[i]);
      if (res.success) {
        okCount++;
        totalCents += res.data.total;
        hash = fnv1a(res.data.orderId + ":" + res.data.customer.email + ":" + res.data.total, hash);
      } else {
        errCount++;
        const issues = res.error.issues;
        issueCount += issues.length;
        for (let k = 0; k < issues.length; k++) {
          hash = fnv1a(issues[k].code + "@" + issues[k].path.join("."), hash);
        }
      }
    }
  }
  return `ok=${okCount},err=${errCount},issues=${issueCount},cents=${totalCents},h=${hash.toString(16)}`;
}

// Warmup
runValidation(1);

const t0 = performance.now();
const checksum = runValidation(4);
const t1 = performance.now();
console.log("R1_zod_schema_validation", checksum, (t1 - t0).toFixed(2) + "ms");

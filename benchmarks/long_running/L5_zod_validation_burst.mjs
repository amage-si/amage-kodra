// Long-Running Steady-State L5: Sustained API payload validation burst (unmodified zod@4.6.7)
// Calibrated for 1.5s - 3.0s steady-state execution on Node v26 (V8 TurboFan/Maglev) & Bun (JSC FTL).
import { z } from "../realworld/vendor/zod.mjs";

function fnv1a(str, seed) {
  let h = seed >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}

const EventPayloadSchema = z
  .object({
    eventId: z.string().regex(/^evt_[0-9a-z]{6,}$/),
    tenant: z.string().min(3).max(32),
    email: z.string().email().transform((s) => s.toLowerCase()),
    plan: z.enum(["starter", "growth", "scale"]),
    amountCents: z.number().int().min(100).max(5_000_000),
    currency: z.enum(["USD", "BRL", "EUR"]),
    items: z
      .array(
        z.object({
          sku: z.string().min(3).max(20),
          qty: z.number().int().min(1).max(50),
          priceCents: z.number().int().positive(),
        })
      )
      .min(1)
      .max(10),
    source: z.discriminatedUnion("kind", [
      z.object({ kind: z.literal("api"), keyPrefix: z.string().min(4) }),
      z.object({ kind: z.literal("webhook"), deliveryId: z.string().min(6), retry: z.number().int().min(0) }),
    ]),
  })
  .transform((ev) => {
    let calc = 0;
    for (let i = 0; i < ev.items.length; i++) {
      calc += ev.items[i].qty * ev.items[i].priceCents;
    }
    return { ...ev, calcTotal: calc };
  })
  .refine((ev) => ev.calcTotal <= ev.amountCents * 2, {
    message: "Calculated total out of bounds",
    path: ["amountCents"],
  });

function buildBatch(size) {
  const plans = ["starter", "growth", "scale"];
  const currencies = ["USD", "BRL", "EUR"];
  const list = [];
  for (let i = 0; i < size; i++) {
    const bad = i % 7 === 0;
    const obj = {
      eventId: "evt_" + (100000000 + i).toString(36),
      tenant: "org_" + (i % 40),
      email: bad ? "bad-email" : `billing.${i}@corp-${i % 19}.example`,
      plan: plans[i % 3],
      amountCents: 1500 + (i % 50) * 100,
      currency: currencies[i % 3],
      items: [
        { sku: "ITEM-" + (100 + (i % 30)), qty: bad ? 0 : 1 + (i % 3), priceCents: 400 + (i % 10) * 50 },
        { sku: "ADD-" + (10 + (i % 20)), qty: 1, priceCents: 200 },
      ],
      source:
        i % 2 === 0
          ? { kind: "api", keyPrefix: "pk_live_" + (i % 100) }
          : { kind: "webhook", deliveryId: "deliv_" + (10000 + i), retry: i % 4 },
    };
    list.push(obj);
  }
  return list;
}

const BATCH = buildBatch(256);

function runValidationBurst(rounds) {
  let ok = 0;
  let err = 0;
  let issues = 0;
  let totalCents = 0;
  let hash = 2166136261;

  for (let r = 0; r < rounds; r++) {
    for (let i = 0; i < BATCH.length; i++) {
      const res = EventPayloadSchema.safeParse(BATCH[i]);
      if (res.success) {
        ok++;
        totalCents += res.data.calcTotal;
        if ((i & 15) === 0) {
          hash = fnv1a(res.data.eventId + ":" + res.data.calcTotal, hash);
        }
      } else {
        err++;
        issues += res.error.issues.length;
        if ((i & 7) === 0) {
          hash = fnv1a(res.error.issues[0].code, hash);
        }
      }
    }
  }
  return `ok=${ok},err=${err},issues=${issues},cents=${totalCents},h=${hash.toString(16)}`;
}

// Warmup
runValidationBurst(12);

const t0 = performance.now();
const checksum = runValidationBurst(4800);
const t1 = performance.now();
console.log("L5_zod_validation_burst", checksum, (t1 - t0).toFixed(2) + "ms");

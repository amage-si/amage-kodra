// Benchmark 20: Real-world native TypeScript service (erasable TS: interfaces, generics, unions, satisfies, classes)
// Runs natively with zero flags on Kodra, Node v24+, and Bun.

interface TenantConfig {
  readonly id: string;
  readonly plan: "free" | "pro" | "enterprise";
  readonly feeBps: number;
  readonly monthlyQuota: number;
}

interface LedgerEntry<TMeta extends Record<string, number>> {
  readonly seq: number;
  readonly tenantId: string;
  readonly kind: "credit" | "debit" | "refund";
  readonly amountCents: number;
  readonly meta: TMeta;
}

type PlanSummary = {
  plan: TenantConfig["plan"];
  grossCents: number;
  feeCents: number;
  netCents: number;
  txCount: number;
};

const DEFAULT_PLANS = {
  free: { feeBps: 350, monthlyQuota: 500 },
  pro: { feeBps: 190, monthlyQuota: 5000 },
  enterprise: { feeBps: 95, monthlyQuota: 50000 },
} satisfies Record<TenantConfig["plan"], { feeBps: number; monthlyQuota: number }>;

class LedgerEngine<TMeta extends { weight: number; shard: number }> {
  private readonly tenants: Map<string, TenantConfig>;

  constructor(configs: readonly TenantConfig[]) {
    this.tenants = new Map<string, TenantConfig>();
    for (let i = 0; i < configs.length; i++) {
      const cfg = configs[i]!;
      this.tenants.set(cfg.id, cfg);
    }
  }

  public computeFee(amountCents: number, bps: number): number {
    return Math.floor((amountCents * bps) / 10000);
  }

  public summarize(entries: readonly LedgerEntry<TMeta>[]): Record<TenantConfig["plan"], PlanSummary> {
    const out: Record<TenantConfig["plan"], PlanSummary> = {
      free: { plan: "free", grossCents: 0, feeCents: 0, netCents: 0, txCount: 0 },
      pro: { plan: "pro", grossCents: 0, feeCents: 0, netCents: 0, txCount: 0 },
      enterprise: { plan: "enterprise", grossCents: 0, feeCents: 0, netCents: 0, txCount: 0 },
    };

    for (let i = 0; i < entries.length; i++) {
      const e = entries[i]!;
      const cfg = this.tenants.get(e.tenantId);
      if (cfg === undefined) continue;
      const bucket = out[cfg.plan];
      bucket.txCount++;
      if (e.kind === "credit") {
        const fee = this.computeFee(e.amountCents, cfg.feeBps);
        bucket.grossCents += e.amountCents;
        bucket.feeCents += fee;
        bucket.netCents += e.amountCents - fee + e.meta.weight;
      } else if (e.kind === "refund") {
        bucket.grossCents -= e.amountCents;
        bucket.netCents -= e.amountCents;
      } else {
        bucket.netCents -= Math.floor(e.amountCents * 0.5);
      }
    }
    return out;
  }
}

function buildConfigs(count: number): TenantConfig[] {
  const plans: readonly TenantConfig["plan"][] = ["free", "pro", "enterprise"];
  const list: TenantConfig[] = [];
  for (let i = 0; i < count; i++) {
    const plan = plans[i % 3]!;
    const defaults = DEFAULT_PLANS[plan];
    list.push({
      id: "t_" + i,
      plan,
      feeBps: defaults.feeBps,
      monthlyQuota: defaults.monthlyQuota,
    });
  }
  return list;
}

function buildEntries(count: number, tenantCount: number): LedgerEntry<{ weight: number; shard: number }>[] {
  const kinds: readonly ("credit" | "debit" | "refund")[] = ["credit", "credit", "debit", "refund"];
  const list: LedgerEntry<{ weight: number; shard: number }>[] = [];
  for (let i = 0; i < count; i++) {
    list.push({
      seq: i,
      tenantId: "t_" + (i % tenantCount),
      kind: kinds[i & 3]!,
      amountCents: 500 + ((i * 131) % 45000),
      meta: { weight: i % 5, shard: i % 8 },
    });
  }
  return list;
}

const engine = new LedgerEngine<{ weight: number; shard: number }>(buildConfigs(400));
const entries = buildEntries(25000, 400);

// Warmup
engine.summarize(entries.slice(0, 500));

const t0 = performance.now();
let checksum = 0;
for (let pass = 0; pass < 8; pass++) {
  const summary = engine.summarize(entries);
  checksum += summary.free.netCents + summary.pro.netCents + summary.enterprise.netCents + summary.pro.feeCents;
}
const t1 = performance.now();
console.log("typescript_real_service", checksum, (t1 - t0).toFixed(2) + "ms");

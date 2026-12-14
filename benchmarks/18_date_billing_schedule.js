// Benchmark 18: Date parsing, UTC billing schedule calculation & ISO formatting (20k invoices)
const ISO_SEEDS = [];
for (let i = 0; i < 500; i++) {
  const month = String((i % 12) + 1).padStart(2, "0");
  const day = String((i % 28) + 1).padStart(2, "0");
  ISO_SEEDS.push("2026-" + month + "-" + day + "T10:30:00.000Z");
}

function runDateSchedule(rounds) {
  let checksum = 0;
  for (let r = 0; r < rounds; r++) {
    for (let i = 0; i < ISO_SEEDS.length; i++) {
      const d = new Date(ISO_SEEDS[i]);
      d.setUTCDate(d.getUTCDate() + 30);
      const dow = d.getUTCDay();
      if (dow === 6) d.setUTCDate(d.getUTCDate() + 2);
      else if (dow === 0) d.setUTCDate(d.getUTCDate() + 1);
      const iso = d.toISOString();
      checksum += d.getUTCFullYear() + d.getUTCMonth() + d.getUTCDate() + iso.length;
    }
  }
  return checksum;
}

// Warmup
runDateSchedule(2);

const t0 = performance.now();
const res = runDateSchedule(40);
const t1 = performance.now();
console.log("date_billing_schedule", res, (t1 - t0).toFixed(2) + "ms");

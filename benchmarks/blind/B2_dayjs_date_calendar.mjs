// Blind Real-World Suite B2: Unmodified dayjs@1.11.23 (utc + customParseFormat + duration) calendar & SLA engine
import { dayjs, utc, customParseFormat, duration } from "./vendor/dayjs.mjs";

dayjs.extend(utc);
dayjs.extend(customParseFormat);
dayjs.extend(duration);

function fnv1a(str, seed = 2166136261) {
  let h = seed >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}

function buildEvents(count) {
  const events = [];
  const baseMs = Date.UTC(2025, 0, 15, 8, 0, 0);
  for (let i = 0; i < count; i++) {
    const startMs = baseMs + i * 3_723_000; // +1h 2m 3s steps
    const d = new Date(startMs);
    const pad2 = (n) => (n < 10 ? "0" + n : String(n));
    const iso = d.toISOString();
    const custom =
      `${pad2(d.getUTCDate())}/${pad2(d.getUTCMonth() + 1)}/${d.getUTCFullYear()} ` +
      `${pad2(d.getUTCHours())}:${pad2(d.getUTCMinutes())}:${pad2(d.getUTCSeconds())}`;
    events.push({
      id: i,
      iso,
      custom,
      useCustom: i % 3 === 0,
      slaMinutes: 45 + (i % 12) * 30,
      delayMinutes: 20 + ((i * 17) % 420),
      billingCycles: 1 + (i % 6),
    });
  }
  return events;
}

const EVENTS = buildEvents(360);
const CUTOFF = dayjs.utc("2025-02-01T00:00:00Z");

function runCalendar(rounds) {
  let breached = 0;
  let afterCutoff = 0;
  let sameDayCount = 0;
  let totalMinutes = 0;
  let totalDurHours = 0;
  let hash = 2166136261;

  for (let r = 0; r < rounds; r++) {
    for (let i = 0; i < EVENTS.length; i++) {
      const ev = EVENTS[i];
      const opened = ev.useCustom
        ? dayjs.utc(ev.custom, "DD/MM/YYYY HH:mm:ss", true)
        : dayjs.utc(ev.iso);

      const deadline = opened.add(ev.slaMinutes, "minute");
      const resolved = opened.add(ev.delayMinutes, "minute");
      const renewAt = opened.add(ev.billingCycles, "month").startOf("day").add(9, "hour");
      const monthEnd = opened.endOf("month");

      if (resolved.isAfter(deadline)) breached++;
      if (opened.isAfter(CUTOFF)) afterCutoff++;
      if (opened.isSame(resolved, "day")) sameDayCount++;

      const diffMin = resolved.diff(opened, "minute");
      const toMonthEndMin = monthEnd.diff(opened, "minute");
      totalMinutes += diffMin + (toMonthEndMin % 1000);

      const dur = dayjs.duration(diffMin, "minutes");
      totalDurHours += Math.floor(dur.asHours());

      if ((i & 3) === 0) {
        const stamp = `${opened.format("YYYY-MM-DD HH:mm")}|${renewAt.format("YYYY/MM/DD")}|${dur.days()}d${dur.hours()}h${dur.minutes()}m`;
        hash = fnv1a(stamp, hash);
      }
    }
  }

  return `breached=${breached},after=${afterCutoff},sameDay=${sameDayCount},min=${totalMinutes},hrs=${totalDurHours},h=${hash.toString(16)}`;
}

// Warmup
runCalendar(1);

const t0 = performance.now();
const checksum = runCalendar(15);
const t1 = performance.now();
console.log("B2_dayjs_date_calendar", checksum, (t1 - t0).toFixed(2) + "ms");

// Benchmark 08: HTTP / Auth log parsing & redaction with RegExp (groups, exec, replace)
const ROUTES = [
  "/api/v1/orders/checkout",
  "/api/v1/users/profile",
  "/api/v2/webhooks/stripe",
  "/api/v1/farms/sync",
  "/healthz",
];
const METHODS = ["GET", "POST", "PUT", "DELETE"];
const STATUSES = [200, 200, 200, 201, 204, 400, 401, 404, 429, 500, 502];

const LOG_LINES = [];
for (let i = 0; i < 6000; i++) {
  const ip = "10." + (i % 250) + "." + ((i * 7) % 250) + "." + ((i * 13) % 250);
  const method = METHODS[i % METHODS.length];
  const route = ROUTES[i % ROUTES.length] + "?tenant=" + (i % 40) + "&token=tok_" + (100000 + i);
  const status = STATUSES[i % STATUSES.length];
  const ms = ((i * 37) % 850) + 1;
  LOG_LINES.push(
    "2026-12-14T12:" + String(i % 60).padStart(2, "0") + ":01Z " +
    ip + " \"" + method + " " + route + " HTTP/2\" " + status + " " + ms + "ms uid=u_" + (i % 900)
  );
}

const LINE_RE = /^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z)\s+(\d+\.\d+\.\d+\.\d+)\s+"(GET|POST|PUT|DELETE)\s+(\/[^\s?]+)(\?[^\s"]+)?\s+HTTP\/2"\s+(\d{3})\s+(\d+)ms\s+uid=(u_\d+)$/;
const TOKEN_RE = /token=tok_\d+/g;

function parseLogs(lines, passes) {
  let matched = 0;
  let errCount = 0;
  let totalLatency = 0;
  let redactedLen = 0;
  for (let p = 0; p < passes; p++) {
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      const m = LINE_RE.exec(line);
      if (m !== null) {
        matched++;
        const status = Number(m[6]);
        const latency = Number(m[7]);
        totalLatency += latency;
        if (status >= 400) {
          errCount++;
          const safe = line.replace(TOKEN_RE, "token=REDACTED");
          redactedLen += safe.length;
        }
      }
    }
  }
  return matched + errCount * 17 + totalLatency + redactedLen;
}

// Warmup
parseLogs(LOG_LINES.slice(0, 200), 1);

const t0 = performance.now();
const res = parseLogs(LOG_LINES, 3);
const t1 = performance.now();
console.log("regexp_log_parser", res, (t1 - t0).toFixed(2) + "ms");

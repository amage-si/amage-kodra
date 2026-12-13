// Benchmark 01: Tight integer summation loop (50M iterations)
function sumLoop(n) {
  let s = 0;
  for (let i = 0; i < n; i++) {
    s = (s + i) | 0;
  }
  return s;
}

// Warmup
sumLoop(1000);

const t0 = performance.now();
const res = sumLoop(50000000);
const t1 = performance.now();
console.log("sum_loop", res, (t1 - t0).toFixed(2) + "ms");

// Benchmark 02: Recursive Fibonacci (fib(36))
function fib(n) {
  if (n < 2) return n;
  return fib(n - 1) + fib(n - 2);
}

// Warmup
fib(10);

const t0 = performance.now();
const res = fib(36);
const t1 = performance.now();
console.log("fib_36", res, (t1 - t0).toFixed(2) + "ms");

// Benchmark 03: Sieve of Eratosthenes (primes up to 200,000)
function sieve(limit) {
  const flags = [];
  for (let i = 0; i <= limit; i++) {
    flags[i] = 1;
  }
  flags[0] = 0;
  flags[1] = 0;
  for (let p = 2; p * p <= limit; p++) {
    if (flags[p] === 1) {
      for (let m = p * p; m <= limit; m += p) {
        flags[m] = 0;
      }
    }
  }
  let count = 0;
  for (let i = 2; i <= limit; i++) {
    count += flags[i];
  }
  return count;
}

// Warmup
sieve(1000);

const t0 = performance.now();
const res = sieve(200000);
const t1 = performance.now();
console.log("sieve_200k", res, (t1 - t0).toFixed(2) + "ms");

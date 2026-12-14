// Benchmark 16: Arbitrary-precision BigInt modular exponentiation (256-bit Curve25519 prime) & hex formatting
function modPow(base, exp, modulus) {
  let result = 1n;
  let b = base % modulus;
  let e = exp;
  while (e > 0n) {
    if ((e & 1n) === 1n) {
      result = (result * b) % modulus;
    }
    e >>= 1n;
    b = (b * b) % modulus;
  }
  return result;
}

const MOD_256 = (1n << 255n) - 19n;
const EXP = 0x123456789abcdef0fedcba987654321013579bdf2468ace0n;

function runBigIntBench(rounds) {
  let acc = 0n;
  for (let i = 1; i <= rounds; i++) {
    const base = BigInt(i) * 0x9e3779b97f4a7c15n + 3n;
    const r = modPow(base, EXP, MOD_256);
    acc ^= r;
  }
  const hex = acc.toString(16);
  return hex.length + ":" + hex.slice(0, 12);
}

// Warmup
runBigIntBench(5);

const t0 = performance.now();
const res = runBigIntBench(180);
const t1 = performance.now();
console.log("bigint_crypto_math", res, (t1 - t0).toFixed(2) + "ms");

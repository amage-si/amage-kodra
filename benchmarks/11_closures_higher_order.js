// Benchmark 11: Closures with captured upvalues, middleware composition & higher-order array ops
function makeTaxPipeline(rate, discountThreshold, discountRate, fee) {
  const applyDiscount = (amt) => (amt >= discountThreshold ? amt * (1 - discountRate) : amt);
  const applyTax = (amt) => amt * (1 + rate);
  const addFee = (amt) => amt + fee;
  return (item) => {
    const base = item.qty * item.unit;
    return addFee(applyTax(applyDiscount(base)));
  };
}

function makeCounterAdder(seed) {
  let running = seed;
  let calls = 0;
  return (delta) => {
    calls++;
    running = (running + delta + (calls & 7)) | 0;
    return running;
  };
}

const ITEMS = [];
for (let i = 0; i < 15000; i++) {
  ITEMS.push({ id: i, qty: (i % 7) + 1, unit: 12.5 + (i % 80), active: i % 5 !== 0 });
}

function runClosures(rounds) {
  let acc = 0;
  for (let r = 0; r < rounds; r++) {
    const calc = makeTaxPipeline(0.08 + (r % 3) * 0.01, 150, 0.1, 2.5);
    const step = makeCounterAdder(r * 13);
    const total = ITEMS
      .filter((x) => x.active)
      .map((x) => calc(x))
      .reduce((s, v) => s + v, 0);
    let c = 0;
    for (let i = 0; i < 4000; i++) {
      c = step(i & 15);
    }
    acc += Math.round(total) + c;
  }
  return acc;
}

// Warmup
runClosures(1);

const t0 = performance.now();
const res = runClosures(12);
const t1 = performance.now();
console.log("closures_higher_order", res, (t1 - t0).toFixed(2) + "ms");

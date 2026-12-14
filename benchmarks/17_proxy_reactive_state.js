// Benchmark 17: Reactive Proxy + Reflect + WeakMap dependency tracker (Vue/MobX/Convex proxy pattern)
function createReactiveStore(initial) {
  const readCounts = new WeakMap();
  let writes = 0;
  let reads = 0;

  const handler = {
    get(target, prop, receiver) {
      reads++;
      const prev = readCounts.get(target) || 0;
      readCounts.set(target, prev + 1);
      return Reflect.get(target, prop, receiver);
    },
    set(target, prop, value, receiver) {
      writes++;
      return Reflect.set(target, prop, value, receiver);
    },
  };

  const proxy = new Proxy(initial, handler);
  return {
    proxy,
    stats() {
      return reads + writes * 3 + (readCounts.get(initial) || 0);
    },
  };
}

function runProxyBench(iterations) {
  const store = createReactiveStore({ count: 0, balance: 1000, rate: 1.05, flag: 1 });
  const s = store.proxy;
  let acc = 0;
  for (let i = 0; i < iterations; i++) {
    s.count = s.count + 1;
    if ((i & 3) === 0) {
      s.balance = s.balance + (s.count % 17) * s.rate;
    }
    acc += s.count + (s.balance | 0);
  }
  return Math.round(acc) + store.stats();
}

// Warmup
runProxyBench(500);

const t0 = performance.now();
const res = runProxyBench(30000);
const t1 = performance.now();
console.log("proxy_reactive_state", res, (t1 - t0).toFixed(2) + "ms");

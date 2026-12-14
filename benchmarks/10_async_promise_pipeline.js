// Benchmark 10: async/await + Promise.all microtask pipeline (RPC / Convex query fan-out pattern)
async function fetchItem(id) {
  const base = await Promise.resolve(id * 3 + 7);
  const enriched = await Promise.resolve({ id, value: base, bucket: id % 11 });
  return enriched;
}

async function processBatch(batchId, size) {
  const jobs = [];
  for (let i = 0; i < size; i++) {
    jobs.push(fetchItem(batchId * size + i));
  }
  const items = await Promise.all(jobs);
  let sum = 0;
  for (let i = 0; i < items.length; i++) {
    sum += items[i].value + items[i].bucket;
  }
  return sum;
}

async function runAsyncPipeline(batches, batchSize) {
  let total = 0;
  for (let b = 0; b < batches; b++) {
    total += await processBatch(b, batchSize);
  }
  return total;
}

// Warmup then measure via Promise chain (valid in classic scripts across Node, Bun, and Kodra)
runAsyncPipeline(5, 20).then(() => {
  const t0 = performance.now();
  return runAsyncPipeline(80, 40).then((res) => {
    const t1 = performance.now();
    console.log("async_promise_pipeline", res, (t1 - t0).toFixed(2) + "ms");
  });
});

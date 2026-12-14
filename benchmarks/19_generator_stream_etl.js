// Benchmark 19: Lazy streaming ETL pipeline using sync Generators (function* + for..of)
function* sourceEvents(count) {
  for (let i = 0; i < count; i++) {
    yield { id: i, tenant: i % 50, cents: 100 + ((i * 29) % 5000), valid: i % 7 !== 0 };
  }
}

function* filterValid(iter) {
  for (const ev of iter) {
    if (ev.valid) yield ev;
  }
}

function* enrichEvents(iter) {
  for (const ev of iter) {
    yield { id: ev.id, tenant: ev.tenant, net: ev.cents - (ev.cents >> 4) };
  }
}

function* batchEvents(iter, size) {
  let batch = [];
  for (const item of iter) {
    batch.push(item);
    if (batch.length === size) {
      yield batch;
      batch = [];
    }
  }
  if (batch.length > 0) yield batch;
}

function runGeneratorEtl(count) {
  let totalNet = 0;
  let batches = 0;
  const stream = batchEvents(enrichEvents(filterValid(sourceEvents(count))), 64);
  for (const b of stream) {
    batches++;
    for (let i = 0; i < b.length; i++) {
      totalNet += b[i].net;
    }
  }
  return totalNet + batches;
}

// Warmup
runGeneratorEtl(1000);

const t0 = performance.now();
const res = runGeneratorEtl(60000);
const t1 = performance.now();
console.log("generator_stream_etl", res, (t1 - t0).toFixed(2) + "ms");

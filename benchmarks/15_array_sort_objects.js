// Benchmark 15: Array.prototype.sort with multi-field JS comparator (30k records x 4 passes)
function makeRecords(n) {
  const arr = [];
  let s = 123456789;
  for (let i = 0; i < n; i++) {
    s = (Math.imul(s, 1664525) + 1013904223) | 0;
    const u = s >>> 0;
    arr.push({
      id: i,
      priority: u % 5,
      createdAt: 1700000000 + (u % 100000),
      score: (u >>> 8) % 10000,
    });
  }
  return arr;
}

const BASE_RECORDS = makeRecords(30000);

function cmpRecord(a, b) {
  if (a.priority !== b.priority) return a.priority - b.priority;
  if (a.createdAt !== b.createdAt) return b.createdAt - a.createdAt;
  return a.id - b.id;
}

function runSortBench(passes) {
  let checksum = 0;
  for (let p = 0; p < passes; p++) {
    const copy = BASE_RECORDS.slice();
    copy.sort(cmpRecord);
    checksum = (checksum + copy[0].id + copy[copy.length >> 1].score + copy[copy.length - 1].id) | 0;
  }
  return checksum;
}

// Warmup
BASE_RECORDS.slice(0, 1000).sort(cmpRecord);

const t0 = performance.now();
const res = runSortBench(4);
const t1 = performance.now();
console.log("array_sort_objects", res, (t1 - t0).toFixed(2) + "ms");

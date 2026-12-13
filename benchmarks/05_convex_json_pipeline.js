// Benchmark 05: Convex JSON parse + map + stringify pipeline (bench_instance.rs pattern)
const benchDoc = (i) => ({
  _id: "jd7" + i.toString(36).padStart(29, "x"),
  _creationTime: 1700000000000 + i * 1.5,
  conversationId: "k57" + (i % 7).toString(36).padStart(29, "y"),
  author: i % 2 ? "atendente" : "cliente",
  body: "lorem ipsum dolor sit amet ".repeat(20),
  createdAt: 1700000000000 + i,
});

const BENCH_TEXT = JSON.stringify(Array.from({ length: 30 }, (_, i) => benchDoc(i)));

function runPipeline(rounds) {
  let total = 0;
  for (let r = 0; r < rounds; r++) {
    const docs = JSON.parse(BENCH_TEXT);
    const projected = docs.map((x) => ({
      id: x._id,
      author: x.author,
      body: x.body,
      createdAt: x.createdAt,
    }));
    const text = JSON.stringify({ status: "aberta", messages: projected });
    total += text.length;
  }
  return total;
}

// Warmup
runPipeline(5);

const t0 = performance.now();
const res = runPipeline(200);
const t1 = performance.now();
console.log("convex_json_pipeline", res, (t1 - t0).toFixed(2) + "ms");

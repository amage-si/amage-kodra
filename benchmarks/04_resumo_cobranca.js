// Benchmark 04: Convex-style billing aggregation (resumoCobranca pattern)
// 20,000 6-field invoice objects aggregated across 25 passes (500,000 object reads).
function makeFaturas(n) {
  const out = [];
  for (let i = 0; i < n; i++) {
    out.push({
      id: i,
      clienteId: i % 500,
      valor: 100 + (i % 900) * 1.5,
      pago: i % 3 === 0 ? 1 : 0,
      vencido: i % 5 === 0 ? 1 : 0,
      multa: i % 5 === 0 ? 12.5 : 0,
    });
  }
  return out;
}

function resumoCobranca(faturas) {
  let totalPago = 0;
  let totalAberto = 0;
  let totalVencido = 0;
  let qtdPagas = 0;
  let qtdVencidas = 0;
  const len = faturas.length;
  for (let i = 0; i < len; i++) {
    const f = faturas[i];
    if (f.pago === 1) {
      totalPago += f.valor;
      qtdPagas++;
    } else {
      totalAberto += f.valor;
      if (f.vencido === 1) {
        totalVencido += f.valor + f.multa;
        qtdVencidas++;
      }
    }
  }
  return { totalPago, totalAberto, totalVencido, qtdPagas, qtdVencidas };
}

const faturas = makeFaturas(20000);
// Warmup (primes monomorphic Shapes & Inline Caches)
resumoCobranca(faturas);

const t0 = performance.now();
let acc = 0;
for (let r = 0; r < 25; r++) {
  const res = resumoCobranca(faturas);
  acc += res.totalPago + res.totalVencido + res.qtdPagas;
}
const t1 = performance.now();
console.log("resumo_cobranca", Math.round(acc), (t1 - t0).toFixed(2) + "ms");

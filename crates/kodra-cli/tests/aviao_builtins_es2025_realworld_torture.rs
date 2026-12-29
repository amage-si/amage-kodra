//! Frente 5 — Heavy Torture Suite: Builtins, ES2025, Real-World AmageJumpy/Convex Patterns & `kodra-ts`.
//!
//! 120 heavy, deterministic, zero-trivial tests covering:
//! - Section A (20): Real-world AmageJumpy / Convex production patterns (anonymized)
//! - Section B (15): Array torture (ES5 -> ES2025)
//! - Section C (15): Object, Map, Set & ES2025 Set methods torture
//! - Section D (15): String, Unicode, UTF-16 & RegExp torture
//! - Section E (15): JSON, Date, Number, Math, BigInt & Intl torture
//! - Section F (15): TypedArray, DataView, ArrayBuffer, Proxy, Reflect, Iterator Helpers & Promise
//! - Section G (25): `kodra-ts` TypeScript stripper & execution torture
//!
//! Every JS test validates exact parity between Interpreter (`jit_enabled = false`)
//! and `ApexBackend` JIT (`jit_enabled = true`) plus exact expected output assertions.

use kodra_apex::ApexBackend;
use kodra_ts::{
    is_dts_path, is_ts_path, is_tsx_path, strip_typescript, strip_typescript_with_options,
    StripOptions, StripOutput, TsSpan,
};
use kodra_vm::Vm;

fn eval_kodra(src: &str, use_jit: bool) -> String {
    let mut vm = Vm::new();
    vm.capture_output = true;
    vm.jit_enabled = use_jit;
    if use_jit {
        vm.set_jit_backend(Box::new(ApexBackend::new()));
    }
    vm.eval(src).unwrap_or_else(|e| {
        panic!("kodra(jit={use_jit}) failed: {e}\n--- source ---\n{src}")
    });
    vm.output_lines.join("\n")
}

fn assert_parity(name: &str, src: &str, expected: &str) {
    let interp = eval_kodra(src, false);
    let jit = eval_kodra(src, true);
    assert_eq!(
        interp, expected,
        "[{name}] Interpreter output diverged from expected"
    );
    assert_eq!(
        jit, expected,
        "[{name}] ApexBackend JIT output diverged from expected"
    );
    assert_eq!(
        interp, jit,
        "[{name}] Interpreter vs ApexBackend JIT divergence"
    );
}

fn assert_ts_parity(
    name: &str,
    ts_src: &str,
    expected: &str,
    expect_byte_identity: bool,
) -> StripOutput {
    let out = strip_typescript(ts_src).unwrap_or_else(|e| {
        panic!("[{name}] strip_typescript failed: {e}\n--- ts source ---\n{ts_src}")
    });
    assert_eq!(
        out.code.matches('\n').count(),
        ts_src.matches('\n').count(),
        "[{name}] newline count mismatch after strip_typescript"
    );
    if expect_byte_identity {
        assert!(
            out.is_byte_identity,
            "[{name}] expected 1:1 byte identity from strip_typescript"
        );
        assert_eq!(
            out.code.len(),
            ts_src.len(),
            "[{name}] byte length mismatch in byte-identity mode"
        );
    }
    assert_parity(name, &out.code, expected);
    out
}

// ============================================================================
// SECTION A (20 tests): Real-World AmageJumpy / Convex Production Patterns
// ============================================================================

#[test]
fn sec_a_01_scaled_decimal_bigint_arithmetic_hot() {
    assert_parity(
        "sec_a_01_scaled_decimal_bigint_arithmetic_hot",
        r#"
        function pow10(n) {
          let r = 1n;
          for (let i = 0; i < n; i++) r *= 10n;
          return r;
        }
        function parseScaled(str) {
          const neg = str.startsWith("-");
          const clean = neg ? str.slice(1) : str;
          const dot = clean.indexOf(".");
          let mantissa, scale;
          if (dot === -1) {
            mantissa = BigInt(clean);
            scale = 0;
          } else {
            scale = clean.length - dot - 1;
            mantissa = BigInt(clean.slice(0, dot) + clean.slice(dot + 1));
          }
          return { mantissa: neg ? -mantissa : mantissa, scale };
        }
        function rescale(d, targetScale) {
          if (d.scale === targetScale) return d;
          if (d.scale < targetScale) {
            return { mantissa: d.mantissa * pow10(targetScale - d.scale), scale: targetScale };
          }
          const diff = d.scale - targetScale;
          const factor = pow10(diff);
          const half = factor / 2n;
          const neg = d.mantissa < 0n;
          const abs = neg ? -d.mantissa : d.mantissa;
          const rounded = (abs + half) / factor;
          return { mantissa: neg ? -rounded : rounded, scale: targetScale };
        }
        function sumScaledDecimals(list) {
          let maxScale = 0;
          for (let i = 0; i < list.length; i++) {
            if (list[i].scale > maxScale) maxScale = list[i].scale;
          }
          let acc = 0n;
          for (let i = 0; i < list.length; i++) {
            acc += rescale(list[i], maxScale).mantissa;
          }
          return { mantissa: acc, scale: maxScale };
        }
        function multiplyScaledDecimals(a, b) {
          return { mantissa: a.mantissa * b.mantissa, scale: a.scale + b.scale };
        }
        function formatScaled(d) {
          const neg = d.mantissa < 0n;
          const abs = neg ? -d.mantissa : d.mantissa;
          const s = abs.toString();
          if (d.scale === 0) return (neg ? "-" : "") + s;
          const padded = s.padStart(d.scale + 1, "0");
          const split = padded.length - d.scale;
          return (neg ? "-" : "") + padded.slice(0, split) + "." + padded.slice(split);
        }

        const exact03 = formatScaled(sumScaledDecimals([parseScaled("0.1"), parseScaled("0.2")]));
        const prod = multiplyScaledDecimals(parseScaled("123.45"), parseScaled("0.125"));
        const prodExact = formatScaled(prod);
        const prodRounded = formatScaled(rescale(prod, 2));
        const rPos = formatScaled(rescale(parseScaled("10.005"), 2));
        const rNeg = formatScaled(rescale(parseScaled("-10.005"), 2));

        const items = [];
        for (let i = 0; i < 300; i++) {
          const reais = BigInt((i % 10) + 1);
          const cents = BigInt((i % 4) * 25);
          items.push({ mantissa: reais * 100n + cents, scale: 2 });
        }
        const total300 = formatScaled(sumScaledDecimals(items));

        // Hot loop (300 iters) to exercise JIT + BigInt
        let checksum = 0n;
        for (let k = 0; k < 300; k++) {
          const step = multiplyScaledDecimals(
            { mantissa: BigInt(k + 1), scale: 0 },
            { mantissa: 100n, scale: 2 }
          );
          checksum += step.mantissa;
        }
        console.log([exact03, prodExact, prodRounded, rPos, rNeg, total300, checksum.toString()].join("|"));
        "#,
        "0.3|15.43125|15.43|10.01|-10.01|1762.50|4515000",
    );
}

#[test]
fn sec_a_02_discount_chain_parser_and_compound_calc() {
    assert_parity(
        "sec_a_02_discount_chain_parser_and_compound_calc",
        r#"
        function parseDiscountTokens(chain) {
          const trimmed = chain.trim();
          if (trimmed === "") return [];
          const parts = trimmed.split("+");
          const out = [];
          for (let i = 0; i < parts.length; i++) {
            const p = parts[i].trim();
            if (!/^\d+(?:\.\d{1,4})?$/.test(p)) {
              throw new Error("INVALID_TOKEN:" + p);
            }
            const dot = p.indexOf(".");
            let bps;
            if (dot === -1) {
              bps = BigInt(p) * 10000n;
            } else {
              const frac = p.slice(dot + 1).padEnd(4, "0");
              bps = BigInt(p.slice(0, dot)) * 10000n + BigInt(frac);
            }
            if (bps < 0n || bps > 1000000n) {
              throw new Error("OUT_OF_RANGE:" + p);
            }
            out.push(bps);
          }
          return out;
        }
        function applyDiscountChain(baseCents, chain) {
          const tokens = parseDiscountTokens(chain);
          let mantissa = baseCents;
          let scale = 2;
          for (let i = 0; i < tokens.length; i++) {
            const keep = 1000000n - tokens[i];
            mantissa = mantissa * keep;
            scale += 6;
          }
          let factor = 1n;
          for (let s = 2; s < scale; s++) factor *= 10n;
          const half = factor / 2n;
          const roundedCents = factor === 1n ? mantissa : (mantissa + half) / factor;
          return { roundedCents, mantissa, scale };
        }
        function fmtCents(c) {
          const s = c.toString().padStart(3, "0");
          return s.slice(0, -2) + "." + s.slice(-2);
        }

        const c1 = applyDiscountChain(100000n, "10+5+2.5");
        const c2 = applyDiscountChain(20000n, "20+10+5");
        const c3 = applyDiscountChain(50000n, "0");
        const c4 = applyDiscountChain(50000n, "   ");

        const errs = [];
        for (const bad of ["10++5", "-5", "101", "abc"]) {
          try {
            applyDiscountChain(10000n, bad);
            errs.push("NOERR");
          } catch (e) {
            errs.push(e.message.split(":")[0]);
          }
        }

        let hotSum = 0n;
        for (let i = 0; i < 300; i++) {
          hotSum += applyDiscountChain(100000n, "10+5+2.5").roundedCents;
        }
        console.log([
          fmtCents(c1.roundedCents),
          fmtCents(c2.roundedCents),
          fmtCents(c3.roundedCents),
          fmtCents(c4.roundedCents),
          errs.join(","),
          fmtCents(hotSum),
        ].join("|"));
        "#,
        "833.63|136.80|500.00|500.00|INVALID_TOKEN,INVALID_TOKEN,OUT_OF_RANGE,INVALID_TOKEN|250089.00",
    );
}

#[test]
fn sec_a_03_ipi_st_tax_engine_by_uf_record() {
    assert_parity(
        "sec_a_03_ipi_st_tax_engine_by_uf_record",
        r#"
        const stByState = {
          SP: { ipiBps: 500n, mvaBps: 4000n, icmsInterBps: 1200n, icmsIntraBps: 1800n },
          RJ: { ipiBps: 500n, mvaBps: 5000n, icmsInterBps: 1200n, icmsIntraBps: 2000n },
          MG: { ipiBps: 1000n, mvaBps: 3500n, icmsInterBps: 1200n, icmsIntraBps: 1800n },
          BA: { ipiBps: 0n, mvaBps: 4000n, icmsInterBps: 700n, icmsIntraBps: 1900n },
        };
        function divRound(num, den) {
          return (num + den / 2n) / den;
        }
        function calcTaxes(netCents, uf) {
          const rule = stByState[uf];
          if (!rule) throw new Error("UNKNOWN_UF:" + uf);
          const ipi = divRound(netCents * rule.ipiBps, 10000n);
          const baseSt = divRound((netCents + ipi) * (10000n + rule.mvaBps), 10000n);
          const icmsOwn = divRound(netCents * rule.icmsInterBps, 10000n);
          const icmsStGross = divRound(baseSt * rule.icmsIntraBps, 10000n);
          const icmsSt = icmsStGross > icmsOwn ? icmsStGross - icmsOwn : 0n;
          return { ipi, icmsSt, total: netCents + ipi + icmsSt };
        }
        function fmt(c) {
          const s = c.toString().padStart(3, "0");
          return s.slice(0, -2) + "." + s.slice(-2);
        }

        const ufs = ["SP", "RJ", "MG", "BA"];
        const single = ufs.map(uf => uf + ":" + fmt(calcTaxes(10000n, uf).total));

        let sumIpi = 0n, sumSt = 0n, sumTotal = 0n;
        for (let i = 0; i < 240; i++) {
          const t = calcTaxes(10000n, ufs[i % 4]);
          sumIpi += t.ipi;
          sumSt += t.icmsSt;
          sumTotal += t.total;
        }
        // Extra hot pass (200 cycles)
        let hotCheck = 0n;
        for (let r = 0; r < 200; r++) {
          hotCheck += calcTaxes(10000n, ufs[r & 3]).total;
        }
        console.log([
          single.join(","),
          fmt(sumIpi),
          fmt(sumSt),
          fmt(sumTotal),
          hotCheck.toString(),
        ].join("|"));
        "#,
        "SP:119.46,RJ:124.50,MG:124.73,BA:119.60|1200.00|4097.40|29297.40|2441450",
    );
}

#[test]
fn sec_a_04_preview_order_draft_300_lines_async_else_if() {
    assert_parity(
        "sec_a_04_preview_order_draft_300_lines_async_else_if",
        r#"
        function normalizeLabel(s) {
          return s.normalize("NFKD").replace(/[\u0300-\u036f]/g, "").trim().toLowerCase();
        }
        function validatePayload(p) {
          if (!p || typeof p !== "object") throw new TypeError("payload must be object");
          if (typeof p.uf !== "string" || p.uf.length !== 2) throw new TypeError("bad uf");
          if (p.note !== undefined && typeof p.note !== "string") throw new TypeError("bad note");
          if (!Array.isArray(p.lines) || p.lines.length === 0) throw new TypeError("bad lines");
          if (!p.stByState || typeof p.stByState !== "object") throw new TypeError("bad stByState");
          for (const k of Object.keys(p.stByState)) {
            if (typeof p.stByState[k] !== "number") throw new TypeError("bad st rate");
          }
          for (let i = 0; i < p.lines.length; i++) {
            const ln = p.lines[i];
            if (ln.tier !== "gold" && ln.tier !== "silver" && ln.tier !== "standard") {
              throw new TypeError("bad union tier");
            }
          }
          return true;
        }
        function fmtCents(c) {
          const s = c.toString().padStart(3, "0");
          return s.slice(0, -2) + "." + s.slice(-2);
        }

        async function fetchTierRule(tier) {
          const base = await Promise.resolve(tier);
          if (base === "gold") {
            const d = await Promise.resolve("10+5");
            return { discount: d, ipiBps: 500n };
          } else if (base === "silver") {
            const d = await Promise.resolve("10");
            return { discount: d, ipiBps: 0n };
          } else {
            const d = await Promise.resolve("0");
            return { discount: d, ipiBps: 1000n };
          }
        }

        async function previewOrderDraft(payload) {
          validatePayload(payload);
          const normNote = payload.note ? normalizeLabel(payload.note) : "";
          const cache = new Map();
          const outLines = [];
          let totalGross = 0n;
          let totalNet = 0n;
          let totalIpi = 0n;

          for (let i = 0; i < payload.lines.length; i++) {
            const ln = payload.lines[i];
            let rule = cache.get(ln.tier);
            if (!rule) {
              rule = await fetchTierRule(ln.tier);
              cache.set(ln.tier, rule);
            }
            const gross = BigInt(ln.unitCents) * BigInt(ln.qty);
            let net = gross;
            const applyStep = (amt, pct) => (amt * (100n - pct)) / 100n;
            if (rule.discount === "10+5") {
              net = applyStep(applyStep(net, 10n), 5n);
            } else if (rule.discount === "10") {
              net = applyStep(net, 10n);
            } else {
              net = applyStep(net, 0n);
            }
            const ipi = (net * rule.ipiBps) / 10000n;
            const total = net + ipi;
            totalGross += gross;
            totalNet += net;
            totalIpi += ipi;
            outLines.push({
              sku: ln.sku,
              label: normalizeLabel(ln.label),
              gross: fmtCents(gross),
              net: fmtCents(net),
              ipi: fmtCents(ipi),
              total: fmtCents(total),
            });
          }

          const result = {
            uf: payload.uf,
            normNote,
            lineCount: outLines.length,
            totalGross: fmtCents(totalGross),
            totalNet: fmtCents(totalNet),
            totalIpi: fmtCents(totalIpi),
            grandTotal: fmtCents(totalNet + totalIpi),
            lines: outLines,
          };
          return JSON.stringify(result);
        }

        const rawLines = [];
        for (let i = 0; i < 300; i++) {
          const mod = i % 3;
          if (mod === 0) {
            rawLines.push({ sku: "G" + i, label: "Café São José", tier: "gold", unitCents: 10000, qty: 2 });
          } else if (mod === 1) {
            rawLines.push({ sku: "S" + i, label: "Pão de Açúcar", tier: "silver", unitCents: 5000, qty: 4 });
          } else {
            rawLines.push({ sku: "T" + i, label: "Cachaça Açaí", tier: "standard", unitCents: 4000, qty: 5 });
          }
        }

        previewOrderDraft({
          uf: "SP",
          note: "  Pedido Rápido — São Paulo  ",
          stByState: { SP: 18, RJ: 20 },
          lines: rawLines,
        }).then(json => {
          const parsed = JSON.parse(json);
          console.log([
            parsed.lineCount,
            parsed.normNote,
            parsed.totalGross,
            parsed.totalNet,
            parsed.totalIpi,
            parsed.grandTotal,
            parsed.lines[0].label,
            parsed.lines[1].label,
            parsed.lines[2].label,
          ].join("|"));
        });
        "#,
        "300|pedido rapido — sao paulo|60000.00|55100.00|2855.00|57955.00|cafe sao jose|pao de acucar|cachaca acai",
    );
}

#[test]
fn sec_a_05_preview_order_draft_hot_jit_warmup_300_iters() {
    assert_parity(
        "sec_a_05_preview_order_draft_hot_jit_warmup_300_iters",
        r#"
        function priceLine(ln) {
          const gross = BigInt(ln.unitCents) * BigInt(ln.qty);
          let net = gross;
          let ipiBps = 0n;
          if (ln.tier === "gold") {
            net = (net * 90n) / 100n;
            net = (net * 95n) / 100n;
            ipiBps = 500n;
          } else if (ln.tier === "silver") {
            net = (net * 90n) / 100n;
            ipiBps = 0n;
          } else {
            ipiBps = 1000n;
          }
          const ipi = (net * ipiBps) / 10000n;
          return net + ipi;
        }

        function priceBatch(lines) {
          let sum = 0n;
          for (let i = 0; i < lines.length; i++) {
            sum += priceLine(lines[i]);
          }
          return sum;
        }

        const batch = [];
        for (let i = 0; i < 30; i++) {
          const m = i % 3;
          if (m === 0) {
            batch.push({ tier: "gold", unitCents: 10000, qty: 2, promo: true });
          } else if (m === 1) {
            batch.push({ tier: "silver", unitCents: 5000, qty: 4, region: "SE" });
          } else {
            batch.push({ tier: "standard", unitCents: 4000, qty: 5 });
          }
        }

        let grand = 0n;
        for (let iter = 0; iter < 300; iter++) {
          grand += priceBatch(batch);
        }
        const s = grand.toString();
        console.log(s.slice(0, -2) + "." + s.slice(-2));
        "#,
        "1738650.00",
    );
}

#[test]
fn sec_a_06_online_sales_drilldown_1500_orders_map_set() {
    assert_parity(
        "sec_a_06_online_sales_drilldown_1500_orders_map_set",
        r#"
        const sellers = ["Ana", "Bruno", "Carla", "Diego", "Eva"];
        const industries = ["IndA", "IndB", "IndC", "IndD", "IndE", "IndF"];
        const months = ["2026-01","2026-02","2026-03","2026-04","2026-05","2026-06",
                        "2026-07","2026-08","2026-09","2026-10","2026-11","2026-12"];

        const orders = [];
        for (let i = 0; i < 1500; i++) {
          const base = (i % 10) + 1;
          orders.push({
            seller: sellers[i % 5],
            industry: industries[i % 6],
            customer: "C" + (i % 25),
            month: months[i % 12],
            revenue: base * 100,
            cost: base * 70,
          });
        }

        function aggregate(list, keyFn) {
          const m = new Map();
          for (let i = 0; i < list.length; i++) {
            const o = list[i];
            const k = keyFn(o);
            let bucket = m.get(k);
            if (!bucket) {
              bucket = { key: k, count: 0, revenue: 0, cost: 0, customers: new Set() };
              m.set(k, bucket);
            }
            bucket.count++;
            bucket.revenue += o.revenue;
            bucket.cost += o.cost;
            bucket.customers.add(o.customer);
          }
          return m;
        }

        const bySeller = aggregate(orders, o => o.seller);
        const byInd = aggregate(orders, o => o.industry);
        const byMonth = aggregate(orders, o => o.month);

        let totalRev = 0, totalCost = 0;
        for (const b of bySeller.values()) {
          totalRev += b.revenue;
          totalCost += b.cost;
        }
        let indRevCheck = 0;
        for (const b of byInd.values()) indRevCheck += b.revenue;
        let monthRevCheck = 0;
        for (const b of byMonth.values()) monthRevCheck += b.revenue;

        const rankedSellers = [...bySeller.values()].sort((a, b) => b.revenue - a.revenue);
        const top = rankedSellers[0];
        const sharePct = ((top.revenue / totalRev) * 100).toFixed(2) + "%";
        const marginPct = (((totalRev - totalCost) / totalRev) * 100).toFixed(2) + "%";

        console.log([
          totalRev,
          indRevCheck === totalRev && monthRevCheck === totalRev,
          marginPct,
          top.key + ":" + top.revenue + ":" + sharePct + ":cust=" + top.customers.size,
          "indCust=" + byInd.get("IndA").customers.size,
          "months=" + byMonth.size,
        ].join("|"));
        "#,
        "825000|true|30.00%|Eva:225000:27.27%:cust=5|indCust=25|months=12",
    );
}

#[test]
fn sec_a_07_online_sales_drilldown_collator_and_ptbr_intl() {
    assert_parity(
        "sec_a_07_online_sales_drilldown_collator_and_ptbr_intl",
        r#"
        const coll = new Intl.Collator("pt-BR", { sensitivity: "base", numeric: true });
        const rows = [
          { group: "Ótica 10", rev: 500 },
          { group: "Ágata", rev: 500 },
          { group: "Ótica 2", rev: 500 },
          { group: "André", rev: 900 },
          { group: "Álvaro", rev: 500 },
          { group: "Ção", rev: 500 },
          { group: "Érico", rev: 500 },
          { group: "Agatha", rev: 500 },
        ];
        rows.sort((a, b) => (b.rev - a.rev) || coll.compare(a.group, b.group));

        const brl = new Intl.NumberFormat("pt-BR", { style: "currency", currency: "BRL" });
        const dtf = new Intl.DateTimeFormat("pt-BR", {
          timeZone: "America/Sao_Paulo",
          year: "numeric",
          month: "2-digit",
          day: "2-digit",
          hour: "2-digit",
          minute: "2-digit",
          hour12: false,
        });

        const formattedBrl = brl.format(825000.5).replace(/\u00a0/g, " ");
        const formattedNeg = brl.format(-1234.56).replace(/\u00a0/g, " ");
        const formattedDate = dtf.format(new Date(Date.UTC(2026, 5, 15, 1, 30, 0)));

        console.log([
          rows.map(r => r.group).join(","),
          formattedBrl,
          formattedNeg,
          formattedDate,
        ].join("|"));
        "#,
        "André,Ágata,Agatha,Álvaro,Ção,Érico,Ótica 2,Ótica 10|R$ 825.000,50|-R$ 1.234,56|14/06/2026, 22:30",
    );
}

#[test]
fn sec_a_08_catalog_product_search_ptbr_accents_and_scoring() {
    assert_parity(
        "sec_a_08_catalog_product_search_ptbr_accents_and_scoring",
        r#"
        function norm(s) {
          return s.normalize("NFKD").replace(/[\u0300-\u036f]/g, "").toLowerCase().trim();
        }
        const seed = [
          { ind: "I1", sku: "001", name: "Café São José Tradicional 500g" },
          { ind: "I1", sku: "001", name: "Café São José Tradicional 500g (DUP)" },
          { ind: "I1", sku: "002", name: "Pão de Açúcar Brioche" },
          { ind: "I2", sku: "003", name: "Cachaça Artesanal Ouro 750ml" },
          { ind: "I2", sku: "004", name: "Açaí Orgânico Cremoso 1L" },
          { ind: "I3", sku: "005", name: "Café" },
          { ind: "I3", sku: "006", name: "Café Torrado Especial" },
          { ind: "I3", sku: "007", name: "Feijão Carioca Tipo 1" },
          { ind: "I4", sku: "008", name: "Maçã Gala Fresca" },
        ];
        const raw = seed.slice();
        for (let i = 0; i < 240; i++) {
          raw.push({ ind: "IX", sku: "X" + i, name: "Produto Genérico Lote " + i });
        }

        // Deduplicate by composite key ind::sku preserving first
        const dedup = new Map();
        for (let i = 0; i < raw.length; i++) {
          const item = raw[i];
          const key = item.ind + "::" + item.sku;
          if (!dedup.has(key)) {
            dedup.set(key, { ...item, key, normName: norm(item.name) });
          }
        }
        const catalog = [...dedup.values()];

        function searchCatalog(query) {
          const q = norm(query);
          const tokens = q.split(/\s+/).filter(Boolean);
          const hits = [];
          for (let i = 0; i < catalog.length; i++) {
            const p = catalog[i];
            let allMatch = true;
            for (let t = 0; t < tokens.length; t++) {
              if (!p.normName.includes(tokens[t])) {
                allMatch = false;
                break;
              }
            }
            if (!allMatch) continue;
            let score = 10;
            if (p.normName === q) score = 100;
            else if (p.normName.startsWith(q)) score = 70;
            else if (p.normName.includes(q)) score = 40;
            hits.push({ sku: p.sku, score });
          }
          hits.sort((a, b) => (b.score - a.score) || (a.sku < b.sku ? -1 : a.sku > b.sku ? 1 : 0));
          return hits;
        }

        // Hot loop 250 iters
        let hotTotalHits = 0;
        for (let iter = 0; iter < 250; iter++) {
          hotTotalHits += searchCatalog("cafe").length;
        }
        const hCafe = searchCatalog("café").map(h => h.sku + ":" + h.score).join(",");
        const hSao = searchCatalog("sao jose").map(h => h.sku).join(",");
        const hPao = searchCatalog("pao acucar").map(h => h.sku).join(",");
        const hCach = searchCatalog("cachaca").map(h => h.sku).join(",");
        const hAcai = searchCatalog("acai").map(h => h.sku).join(",");
        console.log([catalog.length, hCafe, hSao, hPao, hCach, hAcai, hotTotalHits].join("|"));
        "#,
        "248|005:100,001:70,006:70|001|002|003|004|750",
    );
}

#[test]
fn sec_a_09_catalog_search_cursor_pagination_and_dedup() {
    assert_parity(
        "sec_a_09_catalog_search_cursor_pagination_and_dedup",
        r#"
        const items = [];
        for (let i = 0; i < 240; i++) {
          items.push({
            id: "P" + String(i).padStart(4, "0"),
            score: (i % 12) * 10,
          });
        }
        items.sort((a, b) => (b.score - a.score) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));

        function fetchPage(cursor, limit) {
          let start = 0;
          if (cursor !== null) {
            const [cScoreStr, cId] = cursor.split(":");
            const cScore = Number(cScoreStr);
            while (start < items.length) {
              const it = items[start];
              if (it.score < cScore || (it.score === cScore && it.id > cId)) break;
              start++;
            }
          }
          const page = items.slice(start, start + limit);
          const hasMore = start + limit < items.length;
          const nextCursor = hasMore
            ? page[page.length - 1].score + ":" + page[page.length - 1].id
            : null;
          return { page, nextCursor };
        }

        const seen = new Set();
        const collected = [];
        let cursor = null;
        let pages = 0;
        let monotonic = true;
        do {
          const res = fetchPage(cursor, 25);
          pages++;
          for (const it of res.page) {
            if (seen.has(it.id)) monotonic = false;
            seen.add(it.id);
            if (collected.length > 0) {
              const prev = collected[collected.length - 1];
              if (it.score > prev.score || (it.score === prev.score && it.id <= prev.id)) {
                monotonic = false;
              }
            }
            collected.push(it);
          }
          cursor = res.nextCursor;
        } while (cursor !== null);

        const first = collected[0];
        const last = collected[collected.length - 1];
        console.log([
          pages,
          collected.length,
          seen.size,
          monotonic,
          first.score + ":" + first.id,
          last.score + ":" + last.id,
        ].join("|"));
        "#,
        "10|240|240|true|110:P0011|0:P0228",
    );
}

#[test]
fn sec_a_10_customer_price_table_reconciliation_500_items() {
    assert_parity(
        "sec_a_10_customer_price_table_reconciliation_500_items",
        r#"
        function buildKey(r) {
          return r.tableId + "|" + r.sku + "|" + r.pack;
        }
        function reconcile(oldList, newList) {
          const oldMap = new Map();
          for (let i = 0; i < oldList.length; i++) oldMap.set(buildKey(oldList[i]), oldList[i]);
          const newMap = new Map();
          for (let i = 0; i < newList.length; i++) newMap.set(buildKey(newList[i]), newList[i]);

          let inserted = 0, updated = 0, removed = 0, unchanged = 0, priceDelta = 0;
          for (const [k, n] of newMap) {
            const o = oldMap.get(k);
            if (!o) {
              inserted++;
            } else if (o.price !== n.price || o.disc !== n.disc || o.ipi !== n.ipi) {
              updated++;
              priceDelta += (n.price - o.price);
            } else {
              unchanged++;
            }
          }
          for (const k of oldMap.keys()) {
            if (!newMap.has(k)) removed++;
          }
          return { inserted, updated, removed, unchanged, priceDelta };
        }

        const oldTable = [];
        for (let i = 0; i < 500; i++) {
          oldTable.push({
            tableId: "T1",
            sku: "SKU" + String(i).padStart(3, "0"),
            pack: 12,
            price: 10000 + i * 10,
            disc: "5",
            ipi: 500,
          });
        }
        const newTable = [];
        for (let i = 50; i < 550; i++) {
          const bumped = i < 500 && i % 3 === 0;
          newTable.push({
            tableId: "T1",
            sku: "SKU" + String(i).padStart(3, "0"),
            pack: 12,
            price: 10000 + i * 10 + (bumped ? 500 : 0),
            disc: "5",
            ipi: 500,
          });
        }

        const diff = reconcile(oldTable, newTable);
        let hotUpdated = 0;
        const smallOld = oldTable.slice(45, 75);
        const smallNew = newTable.slice(0, 30);
        for (let r = 0; r < 200; r++) {
          hotUpdated += reconcile(smallOld, smallNew).updated;
        }
        console.log([
          diff.inserted,
          diff.updated,
          diff.removed,
          diff.unchanged,
          diff.priceDelta,
          hotUpdated,
        ].join("|"));
        "#,
        "50|150|50|300|75000|1600",
    );
}

#[test]
fn sec_a_11_customer_price_table_override_merge_hierarchy() {
    assert_parity(
        "sec_a_11_customer_price_table_override_merge_hierarchy",
        r#"
        function mergeLayer(base, patch) {
          if (!patch) return base;
          return {
            sku: base.sku,
            price: patch.price !== undefined ? patch.price : base.price,
            disc: patch.disc !== undefined ? patch.disc : base.disc,
            note: patch.note !== undefined ? patch.note : base.note,
          };
        }

        const baseMap = new Map();
        const regionMap = new Map();
        const groupMap = new Map();
        const custMap = new Map();
        for (let i = 0; i < 300; i++) {
          const sku = "S" + i;
          baseMap.set(sku, { sku, price: 1000, disc: "0", note: "base" });
          if (i % 2 === 0) regionMap.set(sku, { price: 950, note: undefined });
          if (i % 3 === 0) groupMap.set(sku, { disc: "5", note: "grupo" });
          if (i % 5 === 0) custMap.set(sku, { price: 800, note: null });
        }

        let sumPrice = 0, cNull = 0, cGrupo = 0, cBase = 0, cDisc5 = 0;
        for (let i = 0; i < 300; i++) {
          const sku = "S" + i;
          let cur = baseMap.get(sku);
          cur = mergeLayer(cur, regionMap.get(sku));
          cur = mergeLayer(cur, groupMap.get(sku));
          cur = mergeLayer(cur, custMap.get(sku));
          sumPrice += cur.price;
          if (cur.note === null) cNull++;
          else if (cur.note === "grupo") cGrupo++;
          else if (cur.note === "base") cBase++;
          if (cur.disc === "5") cDisc5++;
        }
        console.log([sumPrice, cNull, cGrupo, cBase, cDisc5].join("|"));
        "#,
        "282000|60|80|160|100",
    );
}

#[test]
fn sec_a_12_convex_validator_engine_500_valid_docs() {
    assert_parity(
        "sec_a_12_convex_validator_engine_500_valid_docs",
        r#"
        const INT64_MIN = -(1n << 63n);
        const INT64_MAX = (1n << 63n) - 1n;
        const v = {
          string: () => ({ kind: "string" }),
          float64: () => ({ kind: "float64" }),
          int64: () => ({ kind: "int64" }),
          boolean: () => ({ kind: "boolean" }),
          null: () => ({ kind: "null" }),
          bytes: () => ({ kind: "bytes" }),
          literal: (val) => ({ kind: "literal", val }),
          optional: (inner) => ({ kind: "optional", inner }),
          array: (inner) => ({ kind: "array", inner }),
          record: (k, val) => ({ kind: "record", k, val }),
          object: (fields) => ({ kind: "object", fields }),
          union: (...members) => ({ kind: "union", members }),
        };

        function check(schema, val, path) {
          switch (schema.kind) {
            case "string":
              if (typeof val !== "string") throw new Error("ERR:string@" + path);
              return;
            case "float64":
              if (typeof val !== "number") throw new Error("ERR:float64@" + path);
              return;
            case "int64":
              if (typeof val !== "bigint" || val < INT64_MIN || val > INT64_MAX) {
                throw new Error("ERR:int64@" + path);
              }
              return;
            case "boolean":
              if (typeof val !== "boolean") throw new Error("ERR:boolean@" + path);
              return;
            case "null":
              if (val !== null) throw new Error("ERR:null@" + path);
              return;
            case "bytes":
              if (!(val instanceof Uint8Array)) throw new Error("ERR:bytes@" + path);
              return;
            case "literal":
              if (val !== schema.val) throw new Error("ERR:literal@" + path);
              return;
            case "optional":
              if (val === undefined) return;
              return check(schema.inner, val, path);
            case "array":
              if (!Array.isArray(val)) throw new Error("ERR:array@" + path);
              for (let i = 0; i < val.length; i++) {
                check(schema.inner, val[i], path + "[" + i + "]");
              }
              return;
            case "record":
              if (!val || typeof val !== "object" || Array.isArray(val)) {
                throw new Error("ERR:record@" + path);
              }
              for (const k of Object.keys(val)) {
                check(schema.k, k, path + ".key(" + k + ")");
                check(schema.val, val[k], path + "." + k);
              }
              return;
            case "object": {
              if (!val || typeof val !== "object" || Array.isArray(val)) {
                throw new Error("ERR:object@" + path);
              }
              const allowed = new Set(Object.keys(schema.fields));
              for (const k of Object.keys(val)) {
                if (!allowed.has(k)) throw new Error("ERR:extra@" + path + "." + k);
              }
              for (const k of allowed) {
                const sub = schema.fields[k];
                if (!(k in val) || val[k] === undefined) {
                  if (sub.kind === "optional") continue;
                  throw new Error("ERR:missing@" + path + "." + k);
                }
                check(sub, val[k], path + "." + k);
              }
              return;
            }
            case "union":
              for (let i = 0; i < schema.members.length; i++) {
                try {
                  check(schema.members[i], val, path);
                  return;
                } catch (_) {}
              }
              throw new Error("ERR:union@" + path);
          }
        }

        const docSchema = v.object({
          id: v.string(),
          seq: v.int64(),
          active: v.boolean(),
          deletedAt: v.union(v.null(), v.float64()),
          note: v.optional(v.string()),
          digest: v.bytes(),
          taxes: v.record(v.string(), v.float64()),
          payment: v.union(
            v.object({ kind: v.literal("pix"), key: v.string() }),
            v.object({ kind: v.literal("boleto"), days: v.float64() }),
            v.object({ kind: v.literal("card"), last4: v.string(), installments: v.float64() })
          ),
          lines: v.array(v.object({ sku: v.string(), qty: v.float64() })),
        });

        let ok = 0;
        for (let i = 0; i < 500; i++) {
          const m = i % 3;
          const payment = m === 0
            ? { kind: "pix", key: "pix-" + i }
            : m === 1
              ? { kind: "boleto", days: 30 }
              : { kind: "card", last4: "4242", installments: 3 };
          const doc = {
            id: "doc_" + i,
            seq: BigInt(i) * 1000000000000n,
            active: i % 2 === 0,
            deletedAt: i % 10 === 0 ? 1700000000 + i : null,
            digest: new Uint8Array([i & 255, (i >> 8) & 255]),
            taxes: { SP: 18, RJ: 20 },
            payment,
            lines: [{ sku: "A" + i, qty: 2 }, { sku: "B" + i, qty: 5 }],
          };
          if (i % 4 === 0) doc.note = "ok";
          check(docSchema, doc, "$");
          ok++;
        }
        console.log("VALID:" + ok);
        "#,
        "VALID:500",
    );
}

#[test]
fn sec_a_13_convex_validator_engine_error_paths_and_rejections() {
    assert_parity(
        "sec_a_13_convex_validator_engine_error_paths_and_rejections",
        r#"
        const INT64_MIN = -(1n << 63n);
        const INT64_MAX = (1n << 63n) - 1n;
        const v = {
          string: () => ({ kind: "string" }),
          float64: () => ({ kind: "float64" }),
          int64: () => ({ kind: "int64" }),
          boolean: () => ({ kind: "boolean" }),
          null: () => ({ kind: "null" }),
          bytes: () => ({ kind: "bytes" }),
          literal: (val) => ({ kind: "literal", val }),
          optional: (inner) => ({ kind: "optional", inner }),
          array: (inner) => ({ kind: "array", inner }),
          record: (k, val) => ({ kind: "record", k, val }),
          object: (fields) => ({ kind: "object", fields }),
          union: (...members) => ({ kind: "union", members }),
        };
        function check(schema, val, path) {
          switch (schema.kind) {
            case "string": if (typeof val !== "string") throw new Error("string@" + path); return;
            case "float64": if (typeof val !== "number") throw new Error("float64@" + path); return;
            case "int64":
              if (typeof val !== "bigint" || val < INT64_MIN || val > INT64_MAX) throw new Error("int64@" + path);
              return;
            case "boolean": if (typeof val !== "boolean") throw new Error("boolean@" + path); return;
            case "null": if (val !== null) throw new Error("null@" + path); return;
            case "bytes": if (!(val instanceof Uint8Array)) throw new Error("bytes@" + path); return;
            case "literal": if (val !== schema.val) throw new Error("literal@" + path); return;
            case "optional": if (val === undefined) return; return check(schema.inner, val, path);
            case "array":
              if (!Array.isArray(val)) throw new Error("array@" + path);
              for (let i = 0; i < val.length; i++) check(schema.inner, val[i], path + "[" + i + "]");
              return;
            case "record":
              if (!val || typeof val !== "object" || Array.isArray(val)) throw new Error("record@" + path);
              for (const k of Object.keys(val)) {
                check(schema.k, k, path + ".key(" + k + ")");
                check(schema.val, val[k], path + "." + k);
              }
              return;
            case "object": {
              if (!val || typeof val !== "object" || Array.isArray(val)) throw new Error("object@" + path);
              const allowed = new Set(Object.keys(schema.fields));
              for (const k of Object.keys(val)) {
                if (!allowed.has(k)) throw new Error("extra@" + path + "." + k);
              }
              for (const k of allowed) {
                const sub = schema.fields[k];
                if (!(k in val) || val[k] === undefined) {
                  if (sub.kind === "optional") continue;
                  throw new Error("missing@" + path + "." + k);
                }
                check(sub, val[k], path + "." + k);
              }
              return;
            }
            case "union":
              for (const m of schema.members) {
                try { check(m, val, path); return; } catch (_) {}
              }
              throw new Error("union@" + path);
          }
        }

        const schema = v.object({
          name: v.string(),
          seq: v.int64(),
          raw: v.bytes(),
          tag: v.literal("v1"),
          empty: v.null(),
          meta: v.record(v.string(), v.float64()),
          mode: v.union(v.literal("a"), v.literal("b")),
          items: v.array(v.object({ qty: v.float64() })),
          opt: v.optional(v.boolean()),
        });
        const base = () => ({
          name: "ok", seq: 1n, raw: new Uint8Array([1]), tag: "v1", empty: null,
          meta: { SP: 1 }, mode: "a", items: [{ qty: 1 }, { qty: 2 }],
        });

        const cases = [
          () => { const d = base(); delete d.name; return d; },
          () => ({ ...base(), ghost: 1 }),
          () => ({ ...base(), seq: (1n << 63n) }),
          () => ({ ...base(), seq: -(1n << 63n) - 1n }),
          () => ({ ...base(), raw: [1, 2] }),
          () => ({ ...base(), tag: "v2" }),
          () => ({ ...base(), empty: false }),
          () => ({ ...base(), meta: { SP: "bad" } }),
          () => ({ ...base(), mode: "c" }),
          () => ({ ...base(), items: [{ qty: 1 }, { qty: "two" }] }),
          () => ({ ...base(), opt: "notbool" }),
          () => null,
        ];

        const msgs = cases.map(fn => {
          try { check(schema, fn(), "$"); return "PASSED"; }
          catch (e) { return e.message; }
        });
        console.log(msgs.join("|"));
        "#,
        "missing@$.name|extra@$.ghost|int64@$.seq|int64@$.seq|bytes@$.raw|literal@$.tag|null@$.empty|float64@$.meta.SP|union@$.mode|float64@$.items[1].qty|boolean@$.opt|object@$",
    );
}

#[test]
fn sec_a_14_convex_json_roundtrip_special_types() {
    assert_parity(
        "sec_a_14_convex_json_roundtrip_special_types",
        r#"
        const B64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        function toBase64(bytes) {
          let out = "";
          for (let i = 0; i < bytes.length; i += 3) {
            const b0 = bytes[i];
            const has1 = i + 1 < bytes.length;
            const has2 = i + 2 < bytes.length;
            const b1 = has1 ? bytes[i + 1] : 0;
            const b2 = has2 ? bytes[i + 2] : 0;
            out += B64[b0 >> 2];
            out += B64[((b0 & 3) << 4) | (b1 >> 4)];
            out += has1 ? B64[((b1 & 15) << 2) | (b2 >> 6)] : "=";
            out += has2 ? B64[b2 & 63] : "=";
          }
          return out;
        }
        function fromBase64(str) {
          const clean = str.replace(/=+$/, "");
          const out = new Uint8Array(Math.floor((clean.length * 3) / 4));
          let o = 0;
          for (let i = 0; i < clean.length; i += 4) {
            const c0 = B64.indexOf(clean[i]);
            const c1 = B64.indexOf(clean[i + 1]);
            const c2 = i + 2 < clean.length ? B64.indexOf(clean[i + 2]) : 0;
            const c3 = i + 3 < clean.length ? B64.indexOf(clean[i + 3]) : 0;
            out[o++] = (c0 << 2) | (c1 >> 4);
            if (i + 2 < clean.length) out[o++] = ((c1 & 15) << 4) | (c2 >> 2);
            if (i + 3 < clean.length) out[o++] = ((c2 & 3) << 6) | c3;
          }
          return out;
        }

        function convexToJson(v) {
          if (v === null || typeof v === "boolean" || typeof v === "string") return v;
          if (typeof v === "bigint") {
            const buf = new ArrayBuffer(8);
            new DataView(buf).setBigInt64(0, v, true);
            return { $integer: toBase64(new Uint8Array(buf)) };
          }
          if (typeof v === "number") {
            if (Number.isNaN(v) || !Number.isFinite(v) || Object.is(v, -0)) {
              const buf = new ArrayBuffer(8);
              new DataView(buf).setFloat64(0, v, true);
              return { $float: toBase64(new Uint8Array(buf)) };
            }
            return v;
          }
          if (v instanceof Uint8Array) {
            return { $bytes: toBase64(v) };
          }
          if (Array.isArray(v)) {
            return v.map(el => convexToJson(el));
          }
          if (typeof v === "object") {
            const out = {};
            for (const k of Object.keys(v)) {
              if (v[k] !== undefined) out[k] = convexToJson(v[k]);
            }
            return out;
          }
          throw new TypeError("unsupported");
        }

        function jsonToConvex(v) {
          if (v === null || typeof v !== "object") return v;
          if (Array.isArray(v)) return v.map(el => jsonToConvex(el));
          const keys = Object.keys(v);
          if (keys.length === 1) {
            if (keys[0] === "$integer") {
              const bytes = fromBase64(v.$integer);
              return new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getBigInt64(0, true);
            }
            if (keys[0] === "$float") {
              const bytes = fromBase64(v.$float);
              return new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getFloat64(0, true);
            }
            if (keys[0] === "$bytes") {
              return fromBase64(v.$bytes);
            }
          }
          const out = {};
          for (const k of keys) out[k] = jsonToConvex(v[k]);
          return out;
        }

        const sample = {
          minI64: -9223372036854775808n,
          maxI64: 9223372036854775807n,
          zeroI64: 0n,
          negZero: -0,
          nanVal: NaN,
          posInf: Infinity,
          negInf: -Infinity,
          normal: 42.5,
          omit: undefined,
          raw: new Uint8Array([0, 1, 127, 128, 255]),
          nested: [{ k: -42n, omit2: undefined }],
        };

        let okCount = 0;
        for (let iter = 0; iter < 300; iter++) {
          const wire = JSON.stringify(convexToJson(sample));
          const back = jsonToConvex(JSON.parse(wire));
          if (
            back.minI64 === sample.minI64 &&
            back.maxI64 === sample.maxI64 &&
            back.zeroI64 === 0n &&
            Object.is(back.negZero, -0) &&
            Number.isNaN(back.nanVal) &&
            back.posInf === Infinity &&
            back.negInf === -Infinity &&
            back.normal === 42.5 &&
            !("omit" in back) &&
            !("omit2" in back.nested[0]) &&
            back.nested[0].k === -42n &&
            back.raw instanceof Uint8Array &&
            back.raw.length === 5 &&
            back.raw[4] === 255
          ) {
            okCount++;
          }
        }
        console.log("RT_OK:" + okCount);
        "#,
        "RT_OK:300",
    );
}

#[test]
fn sec_a_15_convex_json_deep_nesting_and_canonical_keys() {
    assert_parity(
        "sec_a_15_convex_json_deep_nesting_and_canonical_keys",
        r#"
        const B64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        function toB64(bytes) {
          let out = "";
          for (let i = 0; i < bytes.length; i += 3) {
            const b0 = bytes[i], h1 = i + 1 < bytes.length, h2 = i + 2 < bytes.length;
            const b1 = h1 ? bytes[i + 1] : 0, b2 = h2 ? bytes[i + 2] : 0;
            out += B64[b0 >> 2] + B64[((b0 & 3) << 4) | (b1 >> 4)]
              + (h1 ? B64[((b1 & 15) << 2) | (b2 >> 6)] : "=")
              + (h2 ? B64[b2 & 63] : "=");
          }
          return out;
        }
        function fromB64(str) {
          const clean = str.replace(/=+$/, "");
          const out = new Uint8Array(Math.floor((clean.length * 3) / 4));
          let o = 0;
          for (let i = 0; i < clean.length; i += 4) {
            const c0 = B64.indexOf(clean[i]), c1 = B64.indexOf(clean[i + 1]);
            const c2 = i + 2 < clean.length ? B64.indexOf(clean[i + 2]) : 0;
            const c3 = i + 3 < clean.length ? B64.indexOf(clean[i + 3]) : 0;
            out[o++] = (c0 << 2) | (c1 >> 4);
            if (i + 2 < clean.length) out[o++] = ((c1 & 15) << 4) | (c2 >> 2);
            if (i + 3 < clean.length) out[o++] = ((c2 & 3) << 6) | c3;
          }
          return out;
        }
        function toWire(v) {
          if (v === null || typeof v !== "object") {
            if (typeof v === "bigint") {
              const b = new ArrayBuffer(8);
              new DataView(b).setBigInt64(0, v, true);
              return { $integer: toB64(new Uint8Array(b)) };
            }
            return v;
          }
          if (v instanceof Uint8Array) return { $bytes: toB64(v) };
          if (Array.isArray(v)) return v.map(toWire);
          const out = {};
          for (const k of Object.keys(v)) {
            if (v[k] !== undefined) out[k] = toWire(v[k]);
          }
          return out;
        }
        function fromWire(v) {
          if (v === null || typeof v !== "object") return v;
          if (Array.isArray(v)) return v.map(fromWire);
          const ks = Object.keys(v);
          if (ks.length === 1 && ks[0] === "$integer") {
            const b = fromB64(v.$integer);
            return new DataView(b.buffer).getBigInt64(0, true);
          }
          if (ks.length === 1 && ks[0] === "$bytes") return fromB64(v.$bytes);
          const out = {};
          for (const k of ks) out[k] = fromWire(v[k]);
          return out;
        }

        const payload256 = new Uint8Array(256);
        for (let i = 0; i < 256; i++) payload256[i] = (i * 37) & 0xff;
        let tree = {
          "ção": -9223372036854775808n,
          "açaí": 9223372036854775807n,
          "line\nbreak": "ok\t\"quoted\"",
          empty: new Uint8Array(0),
          blob: payload256,
        };
        for (let depth = 0; depth < 12; depth++) {
          tree = { level: depth, child: tree, tag: "n" + depth, ignored: undefined };
        }
        const rt = fromWire(JSON.parse(JSON.stringify(toWire(tree))));

        let cur = rt;
        let depthCount = 0;
        while (cur.child) {
          depthCount++;
          cur = cur.child;
        }
        let byteSum = 0;
        for (let i = 0; i < cur.blob.length; i++) byteSum += cur.blob[i];
        console.log([
          depthCount,
          cur["ção"].toString(),
          cur["açaí"].toString(),
          cur["line\nbreak"] === "ok\t\"quoted\"",
          cur.empty.length,
          cur.blob.length,
          byteSum,
        ].join("|"));
        "#,
        "12|-9223372036854775808|9223372036854775807|true|0|256|32640",
    );
}

#[test]
fn sec_a_16_business_days_3_years_leap_and_holidays() {
    assert_parity(
        "sec_a_16_business_days_3_years_leap_and_holidays",
        r#"
        const HOLIDAYS = new Set([
          // 2024 (leap)
          "2024-01-01", "2024-02-13", "2024-03-29", "2024-04-21",
          "2024-05-01", "2024-05-30", "2024-09-07", "2024-10-12",
          "2024-11-02", "2024-11-15", "2024-12-25",
          // 2025
          "2025-01-01", "2025-04-21", "2025-05-01", "2025-09-07",
          "2025-10-12", "2025-11-02", "2025-11-15", "2025-12-25",
          // 2026
          "2026-01-01", "2026-04-21", "2026-05-01", "2026-09-07",
          "2026-10-12", "2026-11-02", "2026-11-15", "2026-12-25",
        ]);
        const DAY_MS = 86400000;
        function isoUtc(ms) {
          const d = new Date(ms);
          const y = d.getUTCFullYear();
          const m = String(d.getUTCMonth() + 1).padStart(2, "0");
          const day = String(d.getUTCDate()).padStart(2, "0");
          return y + "-" + m + "-" + day;
        }
        function isBusinessDay(ms) {
          const dow = new Date(ms).getUTCDay();
          if (dow === 0 || dow === 6) return false;
          return !HOLIDAYS.has(isoUtc(ms));
        }
        function addBusinessDays(isoStart, count) {
          const [y, m, d] = isoStart.split("-").map(Number);
          let ms = Date.UTC(y, m - 1, d);
          let rem = count;
          while (rem > 0) {
            ms += DAY_MS;
            if (isBusinessDay(ms)) rem--;
          }
          return isoUtc(ms);
        }

        let totalDays = 0, weekends = 0, weekdayHolidays = 0, businessDays = 0;
        const startMs = Date.UTC(2024, 0, 1);
        const endMs = Date.UTC(2026, 11, 31);
        for (let ms = startMs; ms <= endMs; ms += DAY_MS) {
          totalDays++;
          const dow = new Date(ms).getUTCDay();
          if (dow === 0 || dow === 6) {
            weekends++;
          } else if (HOLIDAYS.has(isoUtc(ms))) {
            weekdayHolidays++;
          } else {
            businessDays++;
          }
        }
        const acrossLeap = addBusinessDays("2024-02-28", 2);
        const acrossYear = addBusinessDays("2025-12-30", 3);
        console.log([
          totalDays,
          weekends,
          weekdayHolidays,
          businessDays,
          acrossLeap,
          acrossYear,
        ].join("|"));
        "#,
        "1096|312|18|766|2024-03-01|2026-01-05",
    );
}

#[test]
fn sec_a_17_billing_schedule_installments_and_rollforward() {
    assert_parity(
        "sec_a_17_billing_schedule_installments_and_rollforward",
        r#"
        const HOLIDAYS = new Set(["2026-01-01", "2026-04-21", "2026-05-01", "2026-09-07", "2026-10-12", "2026-11-02", "2026-12-25"]);
        const DAY_MS = 86400000;
        function isoUtc(ms) {
          const d = new Date(ms);
          return d.getUTCFullYear() + "-" + String(d.getUTCMonth() + 1).padStart(2, "0") + "-" + String(d.getUTCDate()).padStart(2, "0");
        }
        function rollForward(ms) {
          let cur = ms;
          while (true) {
            const dow = new Date(cur).getUTCDay();
            if (dow !== 0 && dow !== 6 && !HOLIDAYS.has(isoUtc(cur))) return cur;
            cur += DAY_MS;
          }
        }
        function buildSchedule(totalCents, issueMs, terms) {
          const n = BigInt(terms.length);
          const base = totalCents / n;
          const rem = totalCents % n;
          const out = [];
          for (let i = 0; i < terms.length; i++) {
            const dueMs = rollForward(issueMs + terms[i] * DAY_MS);
            out.push({
              idx: i + 1,
              amount: i === 0 ? base + rem : base,
              due: isoUtc(dueMs),
              dueMs,
            });
          }
          return out;
        }

        let grandInvoice = 0n;
        let grandInstallments = 0n;
        let nonBusinessDue = 0;
        let totalBoletos = 0;
        const baseIssue = Date.UTC(2026, 0, 1);
        for (let i = 0; i < 200; i++) {
          const amt = BigInt(10000 + i * 37);
          grandInvoice += amt;
          const sched = buildSchedule(amt, baseIssue + i * DAY_MS, [30, 60, 90]);
          let localSum = 0n;
          for (const b of sched) {
            totalBoletos++;
            localSum += b.amount;
            const dow = new Date(b.dueMs).getUTCDay();
            if (dow === 0 || dow === 6 || HOLIDAYS.has(b.due)) nonBusinessDue++;
          }
          if (localSum !== amt) throw new Error("MISMATCH");
          grandInstallments += localSum;
        }
        console.log([
          totalBoletos,
          grandInvoice.toString(),
          grandInstallments === grandInvoice,
          nonBusinessDue,
        ].join("|"));
        "#,
        "600|2736300|true|0",
    );
}

#[test]
fn sec_a_18_crm_phone_normalization_dedup_and_batches() {
    assert_parity(
        "sec_a_18_crm_phone_normalization_dedup_and_batches",
        r#"
        function normalizeBrPhone(raw) {
          let digits = raw.replace(/\D/g, "");
          if (digits.startsWith("55") && (digits.length === 12 || digits.length === 13)) {
            digits = digits.slice(2);
          }
          if (digits.startsWith("0") && (digits.length === 11 || digits.length === 12)) {
            digits = digits.slice(1);
          }
          if (digits.length !== 10 && digits.length !== 11) return null;
          const ddd = Number(digits.slice(0, 2));
          if (ddd < 11 || ddd > 99) return null;
          if (digits.length === 11 && digits[2] !== "9") return null;
          return "+55" + digits;
        }

        const rawContacts = [];
        for (let i = 0; i < 120; i++) {
          const suffix = String(1000 + i);
          const id = "C" + String(i).padStart(3, "0");
          const ts = 1700000000 + (i % 12) * 1000;
          // 3 distinct noisy formats for the same canonical phone
          rawContacts.push({ id, phone: "+55 (11) 99876-" + suffix, updatedAt: ts });
          rawContacts.push({ id: id + "_dup1", phone: "011 99876." + suffix, updatedAt: ts - 10 });
          rawContacts.push({ id: id + "_dup2", phone: "1199876" + suffix, updatedAt: ts - 20 });
        }
        for (let j = 0; j < 60; j++) {
          rawContacts.push({ id: "BAD" + j, phone: j % 2 === 0 ? "12345" : "11899990000", updatedAt: 1 });
        }

        const byPhone = new Map();
        let invalid = 0;
        for (let i = 0; i < rawContacts.length; i++) {
          const c = rawContacts[i];
          const e164 = normalizeBrPhone(c.phone);
          if (!e164) { invalid++; continue; }
          const prev = byPhone.get(e164);
          if (!prev || c.updatedAt > prev.updatedAt || (c.updatedAt === prev.updatedAt && c.id < prev.id)) {
            byPhone.set(e164, { id: c.id, e164, updatedAt: c.updatedAt });
          }
        }

        const sorted = [...byPhone.values()].sort(
          (a, b) => (b.updatedAt - a.updatedAt) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0)
        );
        const batches = [];
        for (let i = 0; i < sorted.length; i += 50) {
          batches.push(sorted.slice(i, i + 50));
        }

        console.log([
          rawContacts.length,
          invalid,
          sorted.length,
          batches.map(b => b.length).join(","),
          sorted[0].id,
          sorted[sorted.length - 1].id,
        ].join("|"));
        "#,
        "420|60|120|50,50,20|C011|C108",
    );
}

#[test]
fn sec_a_19_crm_campaign_segmentation_and_async_pipeline() {
    assert_parity(
        "sec_a_19_crm_campaign_segmentation_and_async_pipeline",
        r#"
        function normTag(t) {
          return t.normalize("NFKD").replace(/[\u0300-\u036f]/g, "").trim().toLowerCase();
        }
        async function enrichBatch(batch) {
          const results = await Promise.all(batch.map(async (c) => {
            const noteCount = await Promise.resolve((c.idx % 3) + 1);
            const tagSet = new Set(c.tags.map(normTag));
            return { id: c.id, noteCount, uniqueTags: tagSet.size };
          }));
          return results;
        }
        async function runCampaign() {
          const contacts = [];
          for (let i = 0; i < 200; i++) {
            contacts.push({
              idx: i,
              id: "U" + i,
              optOut: i % 5 === 0,
              bounced: i % 8 === 0,
              tags: ["VIP", "vip", "São Paulo", "sao paulo", "Ativo"],
            });
          }
          const eligible = contacts.filter(c => !c.optOut && !c.bounced);
          const batchSizes = [];
          let totalNotes = 0;
          let allTagsThree = true;
          for (let i = 0; i < eligible.length; i += 50) {
            const slice = eligible.slice(i, i + 50);
            batchSizes.push(slice.length);
            const enriched = await enrichBatch(slice);
            for (const e of enriched) {
              totalNotes += e.noteCount;
              if (e.uniqueTags !== 3) allTagsThree = false;
            }
          }
          return [eligible.length, batchSizes.join(","), allTagsThree, totalNotes > 0].join("|");
        }
        runCampaign().then(res => console.log(res));
        "#,
        "140|50,50,40|true|true",
    );
}

#[test]
fn sec_a_20_amage_commission_split_and_ledger_reconciliation() {
    assert_parity(
        "sec_a_20_amage_commission_split_and_ledger_reconciliation",
        r#"
        function splitCommission(amountCents) {
          const repA = (amountCents * 60n) / 100n;
          const repB = amountCents - repA;
          return { repA, repB };
        }
        const entries = [];
        for (let i = 0; i < 400; i++) {
          const isRefund = i % 4 === 3;
          const base = BigInt(1000 + (i % 10) * 100);
          const { repA, repB } = splitCommission(base);
          if (!isRefund) {
            entries.push({ account: "AR", debit: base, credit: 0n });
            entries.push({ account: "REP_A", debit: 0n, credit: repA });
            entries.push({ account: "REP_B", debit: 0n, credit: repB });
          } else {
            entries.push({ account: "REP_A", debit: repA, credit: 0n });
            entries.push({ account: "REP_B", debit: repB, credit: 0n });
            entries.push({ account: "AR", debit: 0n, credit: base });
          }
        }
        let sumDebit = 0n, sumCredit = 0n;
        const balances = new Map();
        for (let i = 0; i < entries.length; i++) {
          const e = entries[i];
          sumDebit += e.debit;
          sumCredit += e.credit;
          balances.set(e.account, (balances.get(e.account) ?? 0n) + e.credit - e.debit);
        }
        let hotAcc = 0n;
        for (let r = 0; r < 300; r++) {
          const s = splitCommission(BigInt(1001 + r));
          hotAcc += s.repA + s.repB;
        }
        // sum_{r=0..299} (1001 + r) = 300 * 1001 + 300*299/2 = 300300 + 44850 = 345150
        console.log([
          entries.length,
          sumDebit === sumCredit,
          (balances.get("AR") + balances.get("REP_A") + balances.get("REP_B")).toString(),
          hotAcc.toString(),
        ].join("|"));
        "#,
        "1200|true|0|345150",
    );
}

// ============================================================================
// SECTION B (15 tests): Array Torture (ES5 -> ES2025)
// ============================================================================

#[test]
fn sec_b_01_sparse_arrays_holes_map_filter_foreach_every_some() {
    assert_parity(
        "sec_b_01_sparse_arrays_holes_map_filter_foreach_every_some",
        r#"
        const a = [1, , 3, undefined, 5]; // hole at 1, explicit undefined at 3
        let mapCalls = 0;
        const m = a.map((v, i) => { mapCalls++; return v === undefined ? -i : v * 10; });

        let filterCalls = 0;
        const f = a.filter(v => { filterCalls++; return v !== 3; });

        const feLog = [];
        a.forEach((v, i) => feLog.push(i + ":" + v));

        const evArr = [2, , 4, , 6];
        let ev1Calls = 0;
        const ev1 = evArr.every(v => { ev1Calls++; return v % 2 === 0; });
        const evArr2 = [2, , 3, 4];
        let ev2Calls = 0;
        const ev2 = evArr2.every(v => { ev2Calls++; return v % 2 === 0; });

        const smArr = [1, , 3, , 4, 6];
        let smCalls = 0;
        const sm = smArr.some(v => { smCalls++; return v % 2 === 0; });

        console.log([
          mapCalls, m.length, (0 in m), (1 in m), (3 in m), m[0], m[3], m[4],
          filterCalls, f.length, (0 in f && 1 in f && 2 in f), f[0], String(f[1]), f[2],
          feLog.join(","),
          ev1 + ":" + ev1Calls,
          ev2 + ":" + ev2Calls,
          sm + ":" + smCalls,
        ].join("|"));
        "#,
        "4|5|true|false|true|10|-3|50|4|3|true|1|undefined|5|0:1,2:3,3:undefined,4:5|true:3|false:2|true:3",
    );
}

#[test]
fn sec_b_02_sparse_arrays_reduce_reduceright_find_findlast() {
    assert_parity(
        "sec_b_02_sparse_arrays_reduce_reduceright_find_findlast",
        r#"
        const sparse = [, , 10, , 20, ,];
        let rCalls = 0;
        const r1 = sparse.reduce((acc, v, i) => { rCalls++; return acc + v + i; });
        let rrCalls = 0;
        const r2 = sparse.reduceRight((acc, v, i) => { rrCalls++; return acc - v - i; });
        let rInitCalls = 0;
        const r3 = sparse.reduce((acc, v) => { rInitCalls++; return acc + v; }, 100);

        // find / findIndex / findLast / findLastIndex MUST visit holes as undefined!
        const h = [1, , 3, , 5];
        const findLog = [];
        const fVal = h.find((v, i) => { findLog.push(i + ":" + v); return v === undefined; });
        const fIdx = h.findIndex(v => v === undefined);

        const findLastLog = [];
        const flVal = h.findLast((v, i) => { findLastLog.push(i + ":" + v); return v === undefined; });
        const flIdx = h.findLastIndex(v => v === undefined);

        // Empty sparse reduce without initialValue throws TypeError
        let emptyErr = "";
        try { (new Array(5)).reduce((a, b) => a + b); } catch (e) { emptyErr = e.name; }

        console.log([
          r1 + ":" + rCalls,
          r2 + ":" + rrCalls,
          r3 + ":" + rInitCalls,
          String(fVal) + ":" + fIdx + ":" + findLog.join(","),
          String(flVal) + ":" + flIdx + ":" + findLastLog.join(","),
          emptyErr,
        ].join("|"));
        "#,
        "34:1|8:1|130:2|undefined:1:0:1,1:undefined|undefined:3:4:5,3:undefined|TypeError",
    );
}

#[test]
fn sec_b_03_sparse_arrays_flat_flatmap_join_slice_splice_concat() {
    assert_parity(
        "sec_b_03_sparse_arrays_flat_flatmap_join_slice_splice_concat",
        r#"
        const fl = [1, , [2, , 3], , 4].flat();
        const flDense = fl.length === 4 && (0 in fl) && (1 in fl) && (2 in fl) && (3 in fl);
        const fm = [1, , 3].flatMap(x => [x, x * 10]);
        const jn = [1, , null, undefined, 5].join("-");

        const sl = [1, , 3, , 5].slice(1, 4);
        const slMask = sl.length + ":" + (0 in sl) + "," + (1 in sl) + "," + (2 in sl) + ":" + sl[1];

        const sp = [1, , 3, , 5];
        const rem = sp.splice(1, 3, "x");
        const remMask = rem.length + ":" + (0 in rem) + "," + (1 in rem) + "," + (2 in rem) + ":" + rem[1];

        const cc = [1, , 3].concat([, 5]);
        const ccMask = cc.length + ":" + (0 in cc) + "," + (1 in cc) + "," + (2 in cc) + "," + (3 in cc) + "," + (4 in cc);

        console.log([
          fl.join(",") + ":" + flDense,
          fm.join(","),
          jn,
          slMask,
          remMask,
          sp.join(","),
          ccMask,
        ].join("|"));
        "#,
        "1,2,3,4:true|1,10,3,30|1----5|3:false,true,false:3|3:false,true,false:3|1,x,5|5:true,false,true,false,true",
    );
}

#[test]
fn sec_b_04_sparse_arrays_reverse_sort_copywithin_fill_search() {
    assert_parity(
        "sec_b_04_sparse_arrays_reverse_sort_copywithin_fill_search",
        r#"
        const r = [1, , 3, 4];
        r.reverse();
        const rMask = [0 in r, 1 in r, 2 in r, 3 in r].join(",") + ":" + r[0] + "," + r[1] + "," + r[3];

        // ECMA-262 sort: defined sorted < explicit undefined < holes!
        const so = [3, , undefined, 1, , 2];
        so.sort((a, b) => a - b);
        const soMask = [0 in so, 1 in so, 2 in so, 3 in so, 4 in so, 5 in so].join(",")
          + ":" + so[0] + "," + so[1] + "," + so[2] + "," + String(so[3]);

        // copyWithin deletes target when copying a hole
        const cw = [1, , 3, 4, 5];
        cw.copyWithin(2, 0, 2);
        const cwMask = [0 in cw, 1 in cw, 2 in cw, 3 in cw, 4 in cw].join(",") + ":" + cw[2] + "," + cw[4];

        // fill populates holes
        const fi = new Array(4);
        fi.fill(9, 1, 3);
        const fiMask = [0 in fi, 1 in fi, 2 in fi, 3 in fi].join(",") + ":" + fi[1] + "," + fi[2];

        // includes sees holes as undefined; indexOf / lastIndexOf skip holes!
        const sr = [1, , 3];
        console.log([
          rMask,
          soMask,
          cwMask,
          fiMask,
          sr.includes(undefined),
          sr.indexOf(undefined),
          sr.lastIndexOf(undefined),
        ].join("|"));
        "#,
        "true,true,false,true:4,3,1|true,true,true,true,false,false:1,2,3,undefined|true,false,true,false,true:1,5|false,true,true,false:9,9|true|-1|-1",
    );
}

#[test]
fn sec_b_05_es2023_tosorted_toreversed_tospliced_with_basics() {
    assert_parity(
        "sec_b_05_es2023_tosorted_toreversed_tospliced_with_basics",
        r#"
        const orig = [10, 2, 30, 4, 1];
        const tsLex = orig.toSorted();
        const tsNum = orig.toSorted((a, b) => a - b);
        const tr = orig.toReversed();
        const tsp1 = orig.toSpliced(1, 2, 99, 100);
        const tsp2 = orig.toSpliced(-2, 1, 77);
        const w1 = orig.with(0, 55);
        const w2 = orig.with(-1, 88);

        // Hot loop 300 iters verifying zero mutation of source
        let sum = 0;
        for (let i = 0; i < 300; i++) {
          const step = orig.with(i % 5, i).toReversed().toSorted((a, b) => a - b);
          sum += step[0] + step[4];
        }
        console.log([
          orig.join(","),
          tsLex.join(","),
          tsNum.join(","),
          tr.join(","),
          tsp1.join(","),
          tsp2.join(","),
          w1.join(","),
          w2.join(","),
          sum > 0 && orig[0] === 10 && orig[4] === 1,
        ].join("|"));
        "#,
        "10,2,30,4,1|1,10,2,30,4|1,2,4,10,30|1,4,30,2,10|10,99,100,4,1|10,2,30,77,1|55,2,30,4,1|10,2,30,4,88|true",
    );
}

#[test]
fn sec_b_06_es2023_immutable_holes_to_undefined_and_range_errors() {
    assert_parity(
        "sec_b_06_es2023_immutable_holes_to_undefined_and_range_errors",
        r#"
        const sp = [3, , 1];
        const ts = sp.toSorted((a, b) => a - b);
        const tr = sp.toReversed();
        const tsp = sp.toSpliced(0, 0);
        const wi = sp.with(0, 9);
        const wNan = [10, 20, 30].with(NaN, 99);

        // All four ES2023 immutable methods materialize holes as own undefined properties!
        const denseAll =
          (0 in ts && 1 in ts && 2 in ts && ts[2] === undefined) &&
          (0 in tr && 1 in tr && 2 in tr && tr[1] === undefined) &&
          (0 in tsp && 1 in tsp && 2 in tsp && tsp[1] === undefined) &&
          (0 in wi && 1 in wi && 2 in wi && wi[1] === undefined);

        const errs = [];
        for (const badIdx of [3, -4, 100, -100]) {
          try {
            sp.with(badIdx, 0);
            errs.push("NOERR");
          } catch (e) {
            errs.push(e.name);
          }
        }
        console.log([
          denseAll,
          !(1 in sp), // original still has hole!
          ts.map(String).join(","),
          tr.map(String).join(","),
          wi.map(String).join(","),
          wNan.join(","),
          errs.join(","),
        ].join("|"));
        "#,
        "true|true|1,3,undefined|1,undefined,3|9,undefined,1|99,20,30|RangeError,RangeError,RangeError,RangeError",
    );
}

#[test]
fn sec_b_07_sort_stability_500_objects_equal_keys() {
    assert_parity(
        "sec_b_07_sort_stability_500_objects_equal_keys",
        r#"
        const arr = [];
        for (let i = 0; i < 500; i++) {
          arr.push({ key: i % 10, seq: i });
        }
        const immutableSorted = arr.toSorted((a, b) => a.key - b.key);
        const inPlace = arr.slice();
        inPlace.sort((a, b) => a.key - b.key);

        function checkStable(list) {
          if (list.length !== 500) return false;
          for (let i = 1; i < list.length; i++) {
            if (list[i].key < list[i - 1].key) return false;
            if (list[i].key === list[i - 1].key && list[i].seq <= list[i - 1].seq) return false;
          }
          return true;
        }
        console.log([
          checkStable(immutableSorted),
          checkStable(inPlace),
          immutableSorted[0].key + ":" + immutableSorted[0].seq,
          immutableSorted[49].key + ":" + immutableSorted[49].seq,
          immutableSorted[499].key + ":" + immutableSorted[499].seq,
          arr[0].seq === 0 && arr[1].seq === 1,
        ].join("|"));
        "#,
        "true|true|0:0|0:490|9:499|true",
    );
}

#[test]
fn sec_b_08_sort_comparator_floats_negzero_nan_and_side_effects() {
    assert_parity(
        "sec_b_08_sort_comparator_floats_negzero_nan_and_side_effects",
        r#"
        // Small fractional differences MUST NOT truncate to 0!
        const floats = [1.0004, 1.0001, 1.0003, 1.0002];
        floats.sort((a, b) => a - b);

        // NaN and -0 comparator returns treated as 0 (preserving relative order)
        const objs = [
          { id: "a", v: 1 },
          { id: "b", v: 1 },
          { id: "c", v: 1 },
        ];
        const nanSorted = objs.toSorted(() => NaN).map(x => x.id).join(",");
        const nzSorted = objs.toSorted(() => -0).map(x => x.id).join(",");

        // Infinity / -Infinity comparator
        const infArr = [3, 1, 2].toSorted((a, b) => (a < b ? -Infinity : a > b ? Infinity : 0));

        // Default lexicographical sort with numbers, negative, and undefined
        const defArr = [10, 2, 1, 20, -1, undefined, 0];
        defArr.sort();

        console.log([
          floats.join(","),
          nanSorted,
          nzSorted,
          infArr.join(","),
          defArr.map(x => (x === undefined ? "U" : String(x))).join(","),
        ].join("|"));
        "#,
        "1.0001,1.0002,1.0003,1.0004|a,b,c|a,b,c|1,2,3|-1,0,1,10,2,20,U",
    );
}

#[test]
fn sec_b_09_mutation_during_iteration_map_filter_foreach_splice() {
    assert_parity(
        "sec_b_09_mutation_during_iteration_map_filter_foreach_splice",
        r#"
        // push during forEach/map/filter: initial length is fixed!
        const a1 = [1, 2, 3];
        const seen1 = [];
        a1.forEach(v => { seen1.push(v); a1.push(v + 10); });

        const a2 = [1, 2, 3];
        const m2 = a2.map(v => { a2.push(v + 100); return v * 2; });

        // deleting future index during forEach skips it, while find visits it as undefined
        const a3 = [10, 20, 30, 40];
        const seen3 = [];
        a3.forEach((v, i) => {
          seen3.push(i + ":" + v);
          if (i === 0) delete a3[2];
        });

        const a4 = [10, 20, 30, 40];
        const seen4 = [];
        a4.find((v, i) => {
          seen4.push(i + ":" + v);
          if (i === 0) delete a4[2];
          return false;
        });

        // splice inside forEach shifts elements left
        const a5 = ["a", "b", "c", "d"];
        const seen5 = [];
        a5.forEach((v, i) => {
          seen5.push(i + ":" + v);
          if (v === "b") a5.splice(1, 1); // removes "b", shifts "c" to idx 1, "d" to idx 2
        });

        console.log([
          seen1.join(",") + "/" + a1.length,
          m2.join(",") + "/" + a2.length,
          seen3.join(","),
          seen4.join(","),
          seen5.join(",") + "/" + a5.join(","),
        ].join("|"));
        "#,
        "1,2,3/6|2,4,6/6|0:10,1:20,3:40|0:10,1:20,2:undefined,3:40|0:a,1:b,2:d/a,c,d",
    );
}

#[test]
fn sec_b_10_array_from_arraylike_set_map_utf16_generator_thisarg() {
    assert_parity(
        "sec_b_10_array_from_arraylike_set_map_utf16_generator_thisarg",
        r#"
        const like = Array.from({ length: 5, 0: "a", 2: "c", 4: "e" });
        const likeDense = (1 in like) && like[1] === undefined && (3 in like);

        const fromSet = Array.from(new Set([10, 20, 10, 30]));
        const fromMap = Array.from(new Map([["x", 1], ["y", 2]]), ([k, v]) => k + "=" + v);
        const fromEmoji = Array.from("a🚀b🔥c");

        function* gen() { yield 2; yield 4; yield 6; }
        const ctx = { mul: 3 };
        const fromGen = Array.from(gen(), function(v, i) { return v * this.mul + i; }, ctx);

        const empty = Array.from({ length: 0 });
        console.log([
          like.map(String).join(",") + ":" + likeDense,
          fromSet.join(","),
          fromMap.join(","),
          fromEmoji.length + ":" + fromEmoji.join("-"),
          fromGen.join(","),
          empty.length,
        ].join("|"));
        "#,
        "a,undefined,c,undefined,e:true|10,20,30|x=1,y=2|5:a-🚀-b-🔥-c|6,13,20|0",
    );
}

#[test]
fn sec_b_11_array_of_at_negative_and_out_of_bounds() {
    assert_parity(
        "sec_b_11_array_of_at_negative_and_out_of_bounds",
        r#"
        const ofSingle = Array.of(7);
        const ofEmpty = Array.of();
        const ofMany = Array.of(1, undefined, 3);
        const arr = ["p", "q", "r", "s"];

        const atRes = [
          arr.at(0),
          arr.at(-1),
          arr.at(-4),
          String(arr.at(4)),
          String(arr.at(-5)),
          arr.at(1.9),
          arr.at(-1.9),
          arr.at(NaN),
        ];

        let hotHits = 0;
        for (let i = 0; i < 300; i++) {
          const idx = (i % 9) - 4; // -4..4
          if (arr.at(idx) !== undefined) hotHits++;
        }
        // In each 9-step cycle (-4,-3,-2,-1,0,1,2,3,4), 8 indices hit and index 4 misses.
        // 300 = 33*9 + 3 -> 33*8 + 3 = 267 hits!
        console.log([
          ofSingle.length + ":" + ofSingle[0],
          ofEmpty.length,
          ofMany.map(String).join(","),
          atRes.join(","),
          hotHits,
        ].join("|"));
        "#,
        "1:7|0|1,undefined,3|p,s,p,undefined,undefined,q,s,p|267",
    );
}

#[test]
fn sec_b_12_length_truncation_expansion_and_descriptor_edges() {
    assert_parity(
        "sec_b_12_length_truncation_expansion_and_descriptor_edges",
        r#"
        "use strict";
        const a = [10, 20, 30, 40, 50];
        a.length = 2;
        const afterTrunc = a.length + ":" + (2 in a) + ":" + a.join(",");

        a.length = 6;
        const afterExpand = a.length + ":" + (1 in a) + ":" + (2 in a) + ":" + (5 in a);

        const locked = [1, 2, 3];
        Object.defineProperty(locked, "length", { writable: false });
        let pushErr = "";
        try { locked.push(4); } catch (e) { pushErr = e.name; }

        const rangeErrs = [];
        for (const bad of [-1, 1.5, 4294967296, NaN]) {
          try {
            const x = [];
            x.length = bad;
            rangeErrs.push("NOERR");
          } catch (e) {
            rangeErrs.push(e.name);
          }
        }
        console.log([
          afterTrunc,
          afterExpand,
          pushErr + ":" + locked.length,
          rangeErrs.join(","),
        ].join("|"));
        "#,
        "2:false:10,20|6:true:false:false|TypeError:3|RangeError,RangeError,RangeError,RangeError",
    );
}

#[test]
fn sec_b_13_symbol_is_concat_spreadable_torture() {
    assert_parity(
        "sec_b_13_symbol_is_concat_spreadable_torture",
        r#"
        const noSpread = [2, 3];
        noSpread[Symbol.isConcatSpreadable] = false;
        const c1 = [1].concat(noSpread, 4);

        const spreadObj = {
          length: 3,
          0: "a",
          2: "c", // hole at 1!
          [Symbol.isConcatSpreadable]: true,
        };
        const c2 = ["start"].concat(spreadObj, ["end"]);

        // Nested arrays inside spreadable are NOT recursively flattened
        const c3 = [1].concat([[2, 3]]);

        let hotLen = 0;
        for (let i = 0; i < 200; i++) {
          hotLen += [i].concat(spreadObj).length;
        }
        console.log([
          c1.length + ":" + Array.isArray(c1[1]) + ":" + c1[1].join("-") + ":" + c1[2],
          c2.length + ":" + c2[0] + ":" + c2[1] + ":" + (2 in c2) + ":" + c2[3] + ":" + c2[4],
          c3.length + ":" + Array.isArray(c3[1]),
          hotLen,
        ].join("|"));
        "#,
        "3:true:2-3:4|5:start:a:false:c:end|2:true|800",
    );
}

#[test]
fn sec_b_14_array_flat_deep_and_flatmap_edge_cases() {
    assert_parity(
        "sec_b_14_array_flat_deep_and_flatmap_edge_cases",
        r#"
        const nested = [1, [2, [3, [4, [5]]]]];
        const f0 = nested.flat(0);
        const fNeg = nested.flat(-1);
        const fDef = nested.flat(undefined);
        const f2 = nested.flat(2);
        const fInf = nested.flat(Infinity);

        const ctx = { tag: "T" };
        // flatMap flattens only 1 level
        const fm = [1, 2, 3].flatMap(function(x) {
          return x === 2 ? [[this.tag + x]] : [this.tag + x, x * 10];
        }, ctx);

        // Heavy 400-element flatMap
        const big = [];
        for (let i = 0; i < 200; i++) big.push(i);
        const expanded = big.flatMap(x => [x, x + 1]);
        let sum = 0;
        for (let i = 0; i < expanded.length; i++) sum += expanded[i];
        // sum_{i=0..199} (2*i + 1) = 200^2 = 40000
        console.log([
          f0.length + ":" + Array.isArray(f0[1]),
          fNeg.length + ":" + Array.isArray(fNeg[1]),
          fDef.length + ":" + fDef[1] + ":" + Array.isArray(fDef[2]),
          f2.length + ":" + f2[2] + ":" + Array.isArray(f2[3]),
          fInf.join(","),
          fm.length + ":" + fm[0] + ":" + fm[1] + ":" + Array.isArray(fm[2]) + ":" + fm[2][0] + ":" + fm[3],
          expanded.length + ":" + sum,
        ].join("|"));
        "#,
        "2:true|2:true|3:2:true|4:3:true|1,2,3,4,5|5:T1:10:true:T2:T3|400:40000",
    );
}

#[test]
fn sec_b_15_array_hot_jit_polymorphic_pipeline_500_iters() {
    assert_parity(
        "sec_b_15_array_hot_jit_polymorphic_pipeline_500_iters",
        r#"
        function processList(arr) {
          const filtered = arr.filter(x => x !== undefined && x > 0);
          const mapped = filtered.map(x => (typeof x === "object" ? x.v : x) * 2);
          const sorted = mapped.toSorted((a, b) => a - b);
          const last = sorted.findLast(x => x < 100);
          const total = sorted.reduce((a, b) => a + b, 0);
          return Math.round(total + (last ?? 0));
        }

        const smiArr = [5, -1, 10, 2, 8];            // filtered [5,10,2,8] -> *2 [4,10,16,20], sum=50, last=20 -> 70
        const fltArr = [1.5, -2.5, 2.5, 4.0];        // filtered [1.5,2.5,4.0] -> *2 [3,5,8], sum=16, last=8 -> 24
        const sparseArr = [3, , 7, , 1];             // filtered [3,7,1] -> *2 [2,6,14], sum=22, last=14 -> 36
        const objArr = [{ v: 4 }, { v: 6 }];         // note: obj > 0 is false, use numeric extraction helper below

        function processObjects(list) {
          return list
            .map(o => o.v * 2)
            .toSorted((a, b) => a - b)
            .reduce((a, b) => a + b, 0);
        }

        let acc = 0;
        for (let i = 0; i < 500; i++) {
          const m = i % 4;
          if (m === 0) acc += processList(smiArr);      // 125 * 70 = 8750
          else if (m === 1) acc += processList(fltArr); // 125 * 24 = 3000
          else if (m === 2) acc += processList(sparseArr); // 125 * 36 = 4500
          else acc += processObjects(objArr);           // 125 * 20 = 2500
        }
        // Total = 8750 + 3000 + 4500 + 2500 = 18750
        console.log(acc);
        "#,
        "18750",
    );
}

// ============================================================================
// SECTION C (15 tests): Object, Map, Set & ES2025 Set Methods Torture
// ============================================================================

#[test]
fn sec_c_01_property_enumeration_order_spec_torture() {
    assert_parity(
        "sec_c_01_property_enumeration_order_spec_torture",
        r#"
        const s2 = Symbol("s2");
        const s1 = Symbol("s1");
        const obj = {};
        obj["b"] = "vb";
        obj["10"] = "v10";
        obj["-1"] = "vneg";
        obj[s2] = "vs2";
        obj["2"] = "v2";
        obj["01"] = "v01";
        obj["4294967295"] = "vmax32"; // NOT an array index! (2^32 - 1)
        obj["4294967294"] = "vidx";   // IS an array index! (2^32 - 2)
        obj["0"] = "v0";
        obj["a"] = "va";
        obj[s1] = "vs1";

        const forInKeys = [];
        for (const k in obj) forInKeys.push(k);

        const own = Reflect.ownKeys(obj).map(k => (typeof k === "symbol" ? k.description : k));
        const expectedKeys = "0,2,10,4294967294,b,-1,01,4294967295,a";
        const jsonOrder = Object.keys(JSON.parse(JSON.stringify(obj))).join(",");

        console.log([
          Object.keys(obj).join(",") === expectedKeys,
          Object.values(obj).join(","),
          Object.entries(obj).map(([k, v]) => k + "=" + v).join(";"),
          forInKeys.join(",") === expectedKeys,
          jsonOrder === expectedKeys,
          own.join(","),
        ].join("|"));
        "#,
        "true|v0,v2,v10,vidx,vb,vneg,v01,vmax32,va|0=v0;2=v2;10=v10;4294967294=vidx;b=vb;-1=vneg;01=v01;4294967295=vmax32;a=va|true|true|0,2,10,4294967294,b,-1,01,4294967295,a,s2,s1",
    );
}

#[test]
fn sec_c_02_property_enum_delete_reinsert_and_prototype_chain() {
    assert_parity(
        "sec_c_02_property_enum_delete_reinsert_and_prototype_chain",
        r#"
        const o = { a: 1, b: 2, c: 3, 5: "five", 1: "one" };
        delete o.a;
        o.a = 99; // string key moves to the end!
        delete o[1];
        o[1] = "ONE"; // integer index still sorts numerically first!

        const proto = { shared: "fromProto", inherited: "yes" };
        Object.defineProperty(proto, "hiddenProto", { value: 1, enumerable: false });
        const child = Object.create(proto);
        child.own1 = "o1";
        child.shared = "fromChild";
        Object.defineProperty(child, "hiddenOwn", { value: 2, enumerable: false });

        const fi = [];
        for (const k in child) fi.push(k + "=" + child[k]);

        console.log([
          Object.keys(o).join(","),
          fi.join(","),
          Object.keys(child).join(","),
        ].join("|"));
        "#,
        "1,5,b,c,a|own1=o1,shared=fromChild,inherited=yes|own1,shared",
    );
}

#[test]
fn sec_c_03_object_groupby_and_map_groupby_es2024() {
    assert_parity(
        "sec_c_03_object_groupby_and_map_groupby_es2024",
        r#"
        const rows = [];
        for (let i = 0; i < 300; i++) {
          rows.push({ id: i, bucket: i % 3 === 0 ? "A" : i % 3 === 1 ? "B" : "C" });
        }
        const og = Object.groupBy(rows, (item, idx) => item.bucket + (idx >= 150 ? "2" : "1"));
        const isNullProto = Object.getPrototypeOf(og) === null;

        // Map.groupBy supports non-string keys: objects, NaN, -0->+0, BigInt, Symbol
        const kObj = { tag: "obj" };
        const kSym = Symbol("sym");
        const mixed = [
          { k: NaN, v: 1 },
          { k: 0 / 0, v: 2 },
          { k: -0, v: 3 },
          { k: +0, v: 4 },
          { k: 1n, v: 5 },
          { k: 1, v: 6 },
          { k: kObj, v: 7 },
          { k: kSym, v: 8 },
        ];
        const mg = Map.groupBy(mixed, x => x.k);
        const zeroKey = [...mg.keys()].find(k => k === 0);

        console.log([
          isNullProto,
          Object.keys(og).join(","),
          og.A1.length + ":" + og.B1.length + ":" + og.C2.length,
          mg.size,
          mg.get(NaN).map(x => x.v).join(","),
          mg.get(0).map(x => x.v).join(",") + ":" + Object.is(zeroKey, 0),
          mg.get(1n).length + ":" + mg.get(1).length,
          mg.get(kObj)[0].v + ":" + mg.get(kSym)[0].v,
        ].join("|"));
        "#,
        "true|A1,B1,C1,A2,B2,C2|50:50:50|6|1,2|3,4:true|1:1|7:8",
    );
}

#[test]
fn sec_c_04_object_from_entries_and_assign_getters_nonenum() {
    assert_parity(
        "sec_c_04_object_from_entries_and_assign_getters_nonenum",
        r#"
        function* pairGen() {
          yield ["a", 1];
          yield ["b", 2];
          yield ["a", 10]; // later overwrites earlier
        }
        const fe1 = Object.fromEntries(pairGen());
        const fe2 = Object.fromEntries(new Map([["x", 7], ["y", 8]]));

        const symEnum = Symbol("e");
        const symHidden = Symbol("h");
        let getterCalls = 0;
        const src1 = {};
        Object.defineProperties(src1, {
          vis: { value: "V", enumerable: true },
          hid: { value: "H", enumerable: false },
          dyn: { get() { getterCalls++; return 42; }, enumerable: true },
          [symEnum]: { value: "SE", enumerable: true },
          [symHidden]: { value: "SH", enumerable: false },
        });

        const target = { init: 0 };
        const res = Object.assign(target, null, undefined, src1, "ab", { vis: "V2" });

        console.log([
          fe1.a + ":" + fe1.b,
          fe2.x + ":" + fe2.y,
          res === target,
          getterCalls,
          res.vis,
          ("hid" in res),
          res.dyn,
          res[0] + res[1],
          res[symEnum],
          (symHidden in res),
        ].join("|"));
        "#,
        "10:2|7:8|true|1|V2|false|42|ab|SE|false",
    );
}

#[test]
fn sec_c_05_object_has_own_descriptors_define_properties_null_proto() {
    assert_parity(
        "sec_c_05_object_has_own_descriptors_define_properties_null_proto",
        r#"
        const nullObj = Object.create(null);
        nullObj.k = 123;
        const noProtoMethod = typeof nullObj.hasOwnProperty === "undefined" && typeof nullObj.toString === "undefined";

        const shadowed = { hasOwnProperty() { throw new Error("should not call"); }, a: 1 };
        const proto = { inherited: 9 };
        const child = Object.create(proto);
        Object.defineProperties(child, {
          x: { value: 10, writable: false, enumerable: true, configurable: true },
          hidden: { value: 20, writable: true, enumerable: false, configurable: false },
          doubled: { get() { return this.x * 2; }, enumerable: true, configurable: true },
        });
        const descs = Object.getOwnPropertyDescriptors(child);

        console.log([
          noProtoMethod,
          Object.hasOwn(nullObj, "k"),
          Object.hasOwn(nullObj, "missing"),
          Object.hasOwn(shadowed, "a"),
          Object.hasOwn(child, "x"),
          Object.hasOwn(child, "inherited"),
          Object.hasOwn(child, "hidden"),
          descs.x.writable === false && descs.x.value === 10,
          descs.hidden.enumerable === false && descs.hidden.configurable === false,
          typeof descs.doubled.get === "function" && child.doubled === 20,
        ].join("|"));
        "#,
        "true|true|false|true|true|false|true|true|true|true",
    );
}

#[test]
fn sec_c_06_object_freeze_seal_prevent_extensions_strict_and_sloppy() {
    assert_parity(
        "sec_c_06_object_freeze_seal_prevent_extensions_strict_and_sloppy",
        r#"
        const emptyExt = Object.preventExtensions({});
        const emptyState = [
          Object.isExtensible(emptyExt),
          Object.isSealed(emptyExt),
          Object.isFrozen(emptyExt),
        ].join(",");

        const sealed = Object.seal({ a: 1, b: 2 });
        sealed.a = 10; // allowed on sealed!
        const sealedStrictErrs = [];
        (function() {
          "use strict";
          try { sealed.c = 3; sealedStrictErrs.push("NOERR"); } catch (e) { sealedStrictErrs.push(e.name); }
          try { delete sealed.a; sealedStrictErrs.push("NOERR"); } catch (e) { sealedStrictErrs.push(e.name); }
        })();

        const frozen = Object.freeze({ x: 5, arr: Object.freeze([1, 2]) });
        // Sloppy silent failure
        frozen.x = 99;
        frozen.y = 100;
        delete frozen.x;

        const frozenStrictErrs = [];
        (function() {
          "use strict";
          try { frozen.x = 77; frozenStrictErrs.push("NOERR"); } catch (e) { frozenStrictErrs.push(e.name); }
          try { frozen.arr[0] = 9; frozenStrictErrs.push("NOERR"); } catch (e) { frozenStrictErrs.push(e.name); }
          try { frozen.arr.push(3); frozenStrictErrs.push("NOERR"); } catch (e) { frozenStrictErrs.push(e.name); }
        })();

        console.log([
          emptyState,
          Object.isSealed(sealed) + ":" + Object.isFrozen(sealed) + ":" + sealed.a,
          sealedStrictErrs.join(","),
          Object.isFrozen(frozen) + ":" + frozen.x + ":" + ("y" in frozen) + ":" + frozen.arr.join(","),
          frozenStrictErrs.join(","),
        ].join("|"));
        "#,
        "false,true,true|true:false:10|TypeError,TypeError|true:5:false:1,2|TypeError,TypeError,TypeError",
    );
}

#[test]
fn sec_c_07_map_special_keys_nan_negzero_bigint_symbol_long_strings() {
    assert_parity(
        "sec_c_07_map_special_keys_nan_negzero_bigint_symbol_long_strings",
        r#"
        const m = new Map();
        const s1 = Symbol("k");
        const s2 = Symbol("k");
        const o1 = { id: 1 };
        const o2 = { id: 1 };
        const shortStr = "short_key_<=24b";
        const longStrA = "long_string_key_exceeding_24_bytes_payload_A";
        const longStrB = "long_string_key_exceeding_24_bytes_payload_" + "A"; // distinct allocation, equal value

        m.set(NaN, "nan1");
        m.set(0 / 0, "nan2"); // SameValueZero overwrites NaN!
        m.set(-0, "zero");    // Normalized to +0!
        m.set(1n, "big1");
        m.set(1, "num1");
        m.set(s1, "sym1");
        m.set(s2, "sym2");
        m.set(o1, "obj1");
        m.set(o2, "obj2");
        m.set(shortStr, "shortV");
        m.set(longStrA, "longV1");
        m.set(longStrB, "longV2");

        const keys = [...m.keys()];
        const storedZero = keys.find(k => k === 0);

        // Hot lookup loop 300 iters
        let hotHits = 0;
        for (let i = 0; i < 300; i++) {
          if (m.get(NaN) === "nan2" && m.get(+0) === "zero" && m.get(longStrB) === "longV2") {
            hotHits++;
          }
        }

        console.log([
          m.size,
          m.get(NaN),
          m.get(-0) + ":" + m.get(+0) + ":" + Object.is(storedZero, +0),
          m.get(1n) + ":" + m.get(1),
          m.get(s1) + ":" + m.get(s2),
          m.get(o1) + ":" + m.get(o2),
          m.get(shortStr) + ":" + m.get(longStrA),
          hotHits,
        ].join("|"));
        "#,
        "10|nan2|zero:zero:true|big1:num1|sym1:sym2|obj1:obj2|shortV:longV2|300",
    );
}

#[test]
fn sec_c_08_set_special_values_samevaluezero_and_long_strings() {
    assert_parity(
        "sec_c_08_set_special_values_samevaluezero_and_long_strings",
        r#"
        const s = new Set();
        s.add(NaN);
        s.add(Number("abc"));
        s.add(-0);
        s.add(+0);
        s.add(0n);
        s.add(null);
        s.add(undefined);
        const sym = Symbol("u");
        s.add(sym);
        s.add(sym);

        for (let i = 0; i < 40; i++) {
          const longKey = "prefix_over_twenty_four_bytes_" + String(i % 10).padStart(4, "0");
          s.add(longKey);
        }
        const vals = [...s];
        const zeroVal = vals.find(v => v === 0);

        console.log([
          s.size,
          s.has(NaN),
          s.has(-0) && s.has(+0) && Object.is(zeroVal, +0),
          s.has(0n) && s.has(null) && s.has(undefined) && s.has(sym),
          s.has("prefix_over_twenty_four_bytes_0009"),
          s.has("prefix_over_twenty_four_bytes_0010"),
        ].join("|"));
        "#,
        "16|true|true|true|true|false",
    );
}

#[test]
fn sec_c_09_map_mutation_during_iteration_delete_reinsert_add() {
    assert_parity(
        "sec_c_09_map_mutation_during_iteration_delete_reinsert_add",
        r#"
        const m = new Map([["a", 1], ["b", 2], ["c", 3], ["d", 4]]);
        const visited = [];
        for (const [k, v] of m) {
          visited.push(k + ":" + v);
          if (k === "a") {
            m.delete("b"); // future key deleted -> MUST NOT be visited!
            m.set("e", 5); // new key added -> MUST be visited!
          }
          if (k === "c") {
            m.delete("c"); // delete current
            m.delete("a"); // delete already-visited
            m.set("a", 10); // re-insert already-visited -> MUST be visited again at end!
          }
        }

        // Same torture via forEach
        const m2 = new Map([[1, "x"], [2, "y"], [3, "z"]]);
        const fe = [];
        m2.forEach((v, k) => {
          fe.push(k + "=" + v);
          if (k === 1) {
            m2.delete(2);
            m2.set(4, "w");
          }
          if (k === 3) {
            m2.delete(1);
            m2.set(1, "x2");
          }
        });

        console.log([
          visited.join(","),
          [...m.keys()].join(","),
          fe.join(","),
          [...m2.keys()].join(","),
        ].join("|"));
        "#,
        "a:1,c:3,d:4,e:5,a:10|d,e,a|1=x,3=z,4=w,1=x2|3,4,1",
    );
}

#[test]
fn sec_c_10_set_mutation_during_iteration_delete_reinsert_add() {
    assert_parity(
        "sec_c_10_set_mutation_during_iteration_delete_reinsert_add",
        r#"
        const s = new Set(["a", "b", "c", "d"]);
        const visited = [];
        for (const v of s) {
          visited.push(v);
          if (v === "a") {
            s.delete("b"); // unvisited deleted -> skipped
            s.add("e");    // added -> visited
          }
          if (v === "c") {
            s.delete("c"); // delete current
            s.delete("a"); // delete visited
            s.add("a");    // re-insert -> visited again at end!
          }
        }

        const s2 = new Set([10, 20, 30]);
        const fe = [];
        s2.forEach(v => {
          fe.push(v);
          if (v === 10) { s2.delete(20); s2.add(40); }
          if (v === 30) { s2.delete(10); s2.add(10); }
        });

        console.log([
          visited.join(","),
          [...s].join(","),
          fe.join(","),
          [...s2].join(","),
        ].join("|"));
        "#,
        "a,c,d,e,a|d,e,a|10,30,40,10|30,40,10",
    );
}

#[test]
fn sec_c_11_es2025_set_union_and_intersection_torture() {
    assert_parity(
        "sec_c_11_es2025_set_union_and_intersection_torture",
        r#"
        const a = new Set([1, 2, 3, NaN, -0, 10n]);
        const b = new Set([3, 4, 2, NaN, +0, 10n, 20n]);

        const u = a.union(b);
        const interAB = a.intersection(b);

        // Large vs small intersection preserves receiver order (spec: iterates smaller, or checks receiver)
        const big = new Set([10, 20, 30, 40, 50, 60, 70]);
        const small = new Set([50, 20, 99]);
        const iBigSmall = big.intersection(small);
        const iSmallBig = small.intersection(big);

        // Set-like custom object with size / has / keys
        const setLike = {
          size: 3,
          has(v) { return v === 2 || v === 3 || v === 99; },
          keys() { return [99, 2, 3][Symbol.iterator](); },
        };
        const uLike = new Set([1, 2]).union(setLike);
        const iLike = new Set([1, 2, 3, 4]).intersection(setLike);

        console.log([
          u.size + ":" + [...u].map(String).join(","),
          interAB.size + ":" + [...interAB].map(String).join(","),
          [...iBigSmall].join(","),
          [...iSmallBig].join(","),
          [...uLike].join(","),
          [...iLike].join(","),
        ].join("|"));
        "#,
        "8:1,2,3,NaN,0,10,4,20|5:2,3,NaN,0,10|50,20|50,20|1,2,99,3|2,3",
    );
}

#[test]
fn sec_c_12_es2025_set_difference_and_symmetric_difference() {
    assert_parity(
        "sec_c_12_es2025_set_difference_and_symmetric_difference",
        r#"
        const a = new Set([1, 2, 3, 4, 5]);
        const b = new Set([3, 4, 5, 6, 7]);

        const dAB = a.difference(b);
        const dBA = b.difference(a);
        const dSelf = a.difference(a);
        const sdAB = a.symmetricDifference(b);
        const sdSelf = a.symmetricDifference(a);

        // Set-like object
        const like = {
          size: 2,
          has(v) { return v === 2 || v === 5; },
          keys() { return [2, 5, 9][Symbol.iterator](); },
        };
        const dLike = a.difference(like);
        const sdLike = new Set([1, 2]).symmetricDifference(like);

        // Invalid set-like size errors
        const errs = [];
        for (const bad of [{ size: -1, has() {}, keys() {} }, { size: NaN, has() {}, keys() {} }]) {
          try { a.difference(bad); errs.push("NOERR"); } catch (e) { errs.push(e.name); }
        }

        console.log([
          [...dAB].join(","),
          [...dBA].join(","),
          dSelf.size,
          [...sdAB].join(","),
          sdSelf.size,
          [...dLike].join(","),
          [...sdLike].join(","),
          errs.join(","),
        ].join("|"));
        "#,
        "1,2|6,7|0|1,2,6,7|0|1,3,4|1,5,9|RangeError,TypeError",
    );
}

#[test]
fn sec_c_13_es2025_set_subset_superset_disjoint_and_setlike() {
    assert_parity(
        "sec_c_13_es2025_set_subset_superset_disjoint_and_setlike",
        r#"
        const empty = new Set();
        const a = new Set([1, 2]);
        const b = new Set([1, 2, 3]);
        const c = new Set([4, 5]);

        let hasCalls = 0;
        const infLike = {
          size: Infinity,
          has(v) { hasCalls++; return v === 1 || v === 2 || v === 3; },
          keys() { throw new Error("keys should not be called for isSubsetOf"); },
        };
        const subInf = a.isSubsetOf(infLike);

        let badErr = "";
        try { a.isDisjointFrom({ size: 1, has: 123, keys() {} }); } catch (e) { badErr = e.name; }

        console.log([
          empty.isSubsetOf(a),
          a.isSupersetOf(empty),
          empty.isDisjointFrom(a),
          a.isSubsetOf(a),
          a.isSubsetOf(b),
          b.isSubsetOf(a),
          b.isSupersetOf(a),
          a.isSupersetOf(b),
          a.isDisjointFrom(c),
          a.isDisjointFrom(b),
          subInf + ":" + hasCalls,
          badErr,
        ].join("|"));
        "#,
        "true|true|true|true|true|false|true|false|true|false|true:2|TypeError",
    );
}

#[test]
fn sec_c_14_map_set_stress_rehash_and_tombstones_500_cycles() {
    assert_parity(
        "sec_c_14_map_set_stress_rehash_and_tombstones_500_cycles",
        r#"
        const m = new Map();
        const s = new Set();

        for (let cycle = 0; cycle < 4; cycle++) {
          const base = cycle * 1000;
          for (let i = 0; i < 400; i++) {
            const k = "k_" + (base + i);
            m.set(k, base + i);
            s.add(k);
          }
          for (let i = 0; i < 300; i++) {
            const k = "k_" + (base + i);
            m.delete(k);
            s.delete(k);
          }
          // Re-insert 50 of the deleted keys at the end
          for (let i = 0; i < 50; i++) {
            const k = "k_" + (base + i);
            m.set(k, (base + i) * 2);
            s.add(k);
          }
        }
        // Each cycle leaves 100 (300..399) + 50 (0..49) = 150 entries -> 4 cycles = 600 entries
        const mKeys = [...m.keys()];
        const sVals = [...s];
        let exactOrder = mKeys.length === sVals.length;
        for (let i = 0; i < mKeys.length; i++) {
          if (mKeys[i] !== sVals[i]) { exactOrder = false; break; }
        }
        console.log([
          m.size,
          s.size,
          exactOrder,
          mKeys[0],
          mKeys[100],
          mKeys[599],
          m.get("k_0"),
          m.get("k_3350"),
          m.has("k_200"),
        ].join("|"));
        "#,
        "600|600|true|k_300|k_0|k_3049|0|3350|false",
    );
}

#[test]
fn sec_c_15_object_shape_transitions_getters_setters_hot_jit() {
    assert_parity(
        "sec_c_15_object_shape_transitions_getters_setters_hot_jit",
        r#"
        const baseProto = { factor: 2, get bias() { return 5; } };
        function makeNode(i) {
          const o = Object.create(baseProto);
          o.a = i;
          o.b = i + 1;
          if (i % 2 === 0) {
            o.c = i + 2;
          } else {
            Object.defineProperty(o, "c", {
              get() { return this._c ?? 0; },
              set(v) { this._c = v * 2; },
              enumerable: true,
              configurable: true,
            });
            o.c = i + 2;
          }
          if (i % 4 === 0) {
            o.factor = 3; // shadow prototype property
          }
          return o;
        }

        function evalNode(n) {
          return (n.a + n.b + n.c) * n.factor + n.bias;
        }

        let total = 0;
        for (let i = 0; i < 400; i++) {
          const n = makeNode(i % 4);
          total += evalNode(n);
        }
        // 100 cycles of i = 0,1,2,3:
        // i=0: a=0, b=1, c=2, factor=3, bias=5 -> 3*3 + 5 = 14
        // i=1: a=1, b=2, c=6, factor=2, bias=5 -> 9*2 + 5 = 23
        // i=2: a=2, b=3, c=4, factor=2, bias=5 -> 9*2 + 5 = 23
        // i=3: a=3, b=4, c=10, factor=2, bias=5 -> 17*2 + 5 = 39
        // cycle sum = 14 + 23 + 23 + 39 = 99 -> 100 * 99 = 9900!
        console.log(total);
        "#,
        "9900",
    );
}

// ============================================================================
// SECTION D (15 tests): String, Unicode, UTF-16 & RegExp Torture
// ============================================================================

#[test]
fn sec_d_01_utf16_surrogate_pairs_codepoints_and_iteration() {
    assert_parity(
        "sec_d_01_utf16_surrogate_pairs_codepoints_and_iteration",
        r#"
        const rocket = "🚀";
        const fire = "🔥";
        const flag = "🇧🇷";
        const tetragram = "𝌆";
        const combo = "a" + rocket + flag + tetragram + "z";

        const iterated = [];
        for (const cp of combo) iterated.push(cp);

        const rebuilt = String.fromCodePoint(0x1F680, 0x1F525, 0x1D306);
        let badCpErr = "";
        try { String.fromCodePoint(0x110000); } catch (e) { badCpErr = e.name; }

        console.log([
          rocket.length + ":" + fire.length + ":" + flag.length + ":" + tetragram.length,
          rocket.charCodeAt(0).toString(16) + ":" + rocket.charCodeAt(1).toString(16),
          rocket.codePointAt(0).toString(16) + ":" + rocket.codePointAt(1).toString(16),
          tetragram.codePointAt(0).toString(16),
          combo.length + ":" + iterated.length + ":" + [...combo].length,
          iterated[0] + "," + iterated[1] + "," + iterated[4] + "," + iterated[5],
          rebuilt === rocket + fire + tetragram,
          badCpErr,
        ].join("|"));
        "#,
        "2:2:4:2|d83d:de80|1f680:de80|1d306|10:6:6|a,🚀,𝌆,z|true|RangeError",
    );
}

#[test]
fn sec_d_02_string_slicing_searching_padding_trimming_repeat() {
    assert_parity(
        "sec_d_02_string_slicing_searching_padding_trimming_repeat",
        r#"
        const s = "abcdefghi";
        const subSwap = s.substring(5, 2);   // swaps to (2, 5) -> "cde"
        const subNeg = s.substring(-3, 2);   // clamps -3 to 0 -> "ab"
        const slNeg = s.slice(-4, -1);       // "fgh"

        const idx = [
          "banana".indexOf("na"),
          "banana".indexOf("na", 3),
          "banana".lastIndexOf("na"),
          "banana".lastIndexOf("na", 3),
          "banana".indexOf("", 100),
          "banana".lastIndexOf("", -5),
        ].join(",");

        const swEwInc = [
          s.startsWith("cde", 2),
          s.endsWith("def", 6),
          s.includes("def", 3),
          s.includes("def", 4),
          s.at(0),
          s.at(-1),
          String(s.at(99)),
          String(s.at(-99)),
        ].join(",");

        const pad = [
          "42".padStart(5, "0"),
          "42".padEnd(6, "ab"),
          "42".padStart(5, "xyz"),
          "hello".padStart(3, "0"),
        ].join(",");

        const ws = "\u00A0\uFEFF\t  Kodra \r\n\u00A0";
        const tr = [ws.trim(), ws.trimStart().length, ws.trimEnd().length].join(",");

        let repErr = "";
        try { "x".repeat(-1); } catch (e) { repErr = e.name; }

        console.log([
          subSwap,
          subNeg,
          slNeg,
          idx,
          swEwInc,
          pad,
          tr,
          "ab".repeat(0) + ":" + "ab".repeat(3) + ":" + repErr,
        ].join("|"));
        "#,
        "cde|ab|fgh|2,4,4,2,6,0|true,true,true,false,a,i,undefined,undefined|00042,42abab,xyz42,hello|Kodra,9,10|:ababab:RangeError",
    );
}

#[test]
fn sec_d_03_string_normalize_ptbr_nfc_nfd_nfkc_nfkd() {
    assert_parity(
        "sec_d_03_string_normalize_ptbr_nfc_nfd_nfkc_nfkd",
        r#"
        const words = ["São José", "Pão de Açúcar", "Cachaça", "Açaí", "Café"];
        const stripped = words.map(w => w.normalize("NFD").replace(/[\u0300-\u036f]/g, ""));

        const pre = "São Café Açúcar";
        const comb = "Sa\u0303o Cafe\u0301 Ac\u0327u\u0301car";
        const nfcEq = pre.normalize("NFC") === comb.normalize("NFC");
        const nfdEq = pre.normalize("NFD") === comb.normalize("NFD");
        const nfdLonger = pre.normalize("NFD").length > pre.normalize("NFC").length;

        // Canonical combining order: cedilla (CCC 202) MUST precede acute (CCC 230)
        const reordered = "c\u0301\u0327".normalize("NFD") === "c\u0327\u0301";

        // Latin-1 compatibility decompositions under NFKD / NFKC
        const half = "\u00BD".normalize("NFKD"); // "1⁄2" (1 + U+2044 + 2)
        const sup = "m\u00B2 1\u00BA \u00A0".normalize("NFKC");

        let badForm = "";
        try { "abc".normalize("INVALID"); } catch (e) { badForm = e.name; }

        console.log([
          stripped.join(","),
          nfcEq,
          nfdEq,
          nfdLonger,
          reordered,
          half === "1\u20442",
          sup === "m2 1o  ",
          badForm,
        ].join("|"));
        "#,
        "Sao Jose,Pao de Acucar,Cachaca,Acai,Cafe|true|true|true|true|true|true|RangeError",
    );
}

#[test]
fn sec_d_04_string_normalize_compat_ligatures_fractions_and_hot_strip() {
    assert_parity(
        "sec_d_04_string_normalize_compat_ligatures_fractions_and_hot_strip",
        r#"
        // Compatibility forms: fractions, superscripts, NBSP, and ligature fi (U+FB01)
        const frac14 = "\u00BC".normalize("NFKC") === "1\u20444";
        const frac12 = "\u00BD".normalize("NFKC") === "1\u20442";
        const frac34 = "\u00BE".normalize("NFKC") === "3\u20444";
        const nbsp = "a\u00A0b".normalize("NFKD") === "a b";
        const ligFi = "\uFB01le".normalize("NFKC");

        // Hot strip loop (300 iters) over PT-BR text
        const sample = "Órgão Público — São José do Açaí, Cachaça & Pão de Açúcar (1ª ed. ½)";
        let totalLen = 0;
        let lastOut = "";
        for (let i = 0; i < 300; i++) {
          lastOut = sample.normalize("NFKD").replace(/[\u0300-\u036f]/g, "");
          totalLen += lastOut.length;
        }
        console.log([
          frac14,
          frac12,
          frac34,
          nbsp,
          ligFi,
          lastOut,
          totalLen === lastOut.length * 300,
        ].join("|"));
        "#,
        "true|true|true|true|file|Orgao Publico — Sao Jose do Acai, Cachaca & Pao de Acucar (1a ed. 1\u{2044}2)|true",
    );
}

#[test]
fn sec_d_05_string_replace_special_dollar_patterns_and_callbacks() {
    assert_parity(
        "sec_d_05_string_replace_special_dollar_patterns_and_callbacks",
        r#"
        const r1 = "abc".replace("b", "[$$|$&|$`|$']");
        const r2 = "2026-12-29".replace(/(?<y>\d{4})-(?<m>\d{2})-(?<d>\d{2})/, "$<d>/$<m>/$<y> ($1)");
        const r3 = "a".replace(/(a)|(b)/, "[$1][$2]");
        const r4 = "xyz".replace("", "PRE-");

        const cbArgs = [];
        const r5 = "k1=10 k2=20".replace(/(?<k>[a-z]\d)=(?<v>\d+)/g, (m, p1, p2, off, str, groups) => {
          cbArgs.push(m + "@" + off + ":" + groups.k + "=" + groups.v + "/" + str.length);
          return p1.toUpperCase() + ":" + (Number(p2) * 2);
        });

        // Unmatched capture group passes undefined to callback
        let undefSeen = false;
        "a".replace(/(a)|(b)/, (m, p1, p2) => {
          undefSeen = p1 === "a" && p2 === undefined;
          return m;
        });

        // Hot loop 200 iters
        let hotLen = 0;
        for (let i = 0; i < 200; i++) {
          hotLen += ("item-" + i).replace(/(\w+)-(\d+)/, "$2:$1").length;
        }

        console.log([r1, r2, r3, r4, r5, cbArgs.join(";"), undefSeen, hotLen > 1000].join("|"));
        "#,
        "a[$|b|a|c]c|29/12/2026 (2026)|[a][]|PRE-xyz|K1:20 K2:40|k1=10@0:k1=10/11;k2=20@6:k2=20/11|true|true",
    );
}

#[test]
fn sec_d_06_string_replaceall_empty_string_regex_and_errors() {
    assert_parity(
        "sec_d_06_string_replaceall_empty_string_regex_and_errors",
        r#"
        const s1 = "a-b-c-a".replaceAll("a", "X");
        const s2 = "abc".replaceAll("", "|");
        const s3 = "".replaceAll("", "Z");
        const s4 = "x=1, y=22".replaceAll(/(?<k>[a-z])=(?<v>\d+)/g, "$<v>:$<k>");
        const s5 = "foo bar foo".replaceAll(/foo/g, (m, off) => m.toUpperCase() + "@" + off);

        let nonGlobalErr = "";
        try { "abc".replaceAll(/a/, "x"); } catch (e) { nonGlobalErr = e.name; }

        console.log([s1, s2, s3, s4, s5, nonGlobalErr].join("|"));
        "#,
        "X-b-c-X||a|b|c||Z|1:x, 22:y|FOO@0 bar FOO@8|TypeError",
    );
}

#[test]
fn sec_d_07_string_split_regexp_captures_undefined_limits_and_empty() {
    assert_parity(
        "sec_d_07_string_split_regexp_captures_undefined_limits_and_empty",
        r#"
        const s1 = "a,b;c".split(/(,)|(;)/).map(x => (x === undefined ? "U" : x));
        const s2 = "a1b2c3d".split(/(\d)/, 0);
        const s3 = "a1b2c3d".split(/(\d)/, 3);
        const s4 = "a1b2c3d".split(/(\d)/, undefined);
        const s5 = "abc".split(/(?:)/);
        const s6 = "".split(/(?:)/);
        const s7 = "".split(/a/);
        const s8 = "camelCaseWordTest".split(/(?=[A-Z])/);

        console.log([
          s1.join("|"),
          s2.length,
          s3.join(","),
          s4.join(","),
          s5.join("-"),
          s6.length,
          s7.length + ":" + JSON.stringify(s7),
          s8.join("_"),
        ].join(" :: "));
        "#,
        "a|,|U|b|U|;|c :: 0 :: a,1,b :: a,1,b,2,c,3,d :: a-b-c :: 0 :: 1:[\"\"] :: camel_Case_Word_Test",
    );
}

#[test]
fn sec_d_08_regexp_lookahead_and_lookbehind_positive_negative() {
    assert_parity(
        "sec_d_08_regexp_lookahead_and_lookbehind_positive_negative",
        r#"
        const laPos = "foo1 bar2 foo3".match(/\w+(?=\d)/g).join(",");
        const laNeg = "foo1 barX baz2".match(/[a-zA-Z]+(?!\d)\b/g).join(",");
        const lbPos = "R$100 USD200 R$350".match(/(?<=R\$)\d+/g).join(",");
        const lbNeg = "R$100 200 R$350 400".match(/(?<!R\$)\b\d+/g).join(",");
        const lbVar = "id:   42, code: 99".match(/(?<=[a-z]+:\s+)\d+/g).join(",");

        // Capture inside lookahead
        const laCap = /(?=(a+))a*b/.exec("aaaab");
        // Thousand separator insertion with lookbehind + lookahead
        const fmt = "1234567890".replace(/(?<=\d)(?=(\d{3})+$)/g, ".");

        let hotSum = 0;
        const rx = /(?<=val=)\d+(?=,|$)/g;
        const line = "val=10,x=99,val=20,val=30";
        for (let i = 0; i < 250; i++) {
          const ms = line.match(rx);
          hotSum += Number(ms[0]) + Number(ms[1]) + Number(ms[2]);
        }
        // 250 * 60 = 15000
        console.log([laPos, laNeg, lbPos, lbNeg, lbVar, laCap[0] + ":" + laCap[1], fmt, hotSum].join("|"));
        "#,
        "foo,bar,foo|barX|100,350|200,400|42,99|aaaab:aaaa|1.234.567.890|15000",
    );
}

#[test]
fn sec_d_09_regexp_named_groups_and_backreferences() {
    assert_parity(
        "sec_d_09_regexp_named_groups_and_backreferences",
        r#"
        const dateRe = /(?<year>\d{4})-(?<month>\d{2})-(?<day>\d{2})/;
        const dm = dateRe.exec("2026-12-29");

        const br1 = /(\w+)\s+\1/i.exec("Kodra KODRA")[0];
        const brNamed = /<(?<tag>[a-z]+)>[^<]+<\/\k<tag>>/.exec("<div>hello</div>");
        const brOpt = /(x)?\1y/.exec("y")[0] + ":" + /(x)?\1y/.exec("xxy")[0];

        // ES2025 duplicate named capture groups in distinct alternatives
        const dup = /(?<val>\d+)|(?<val>[a-z]+)/;
        const d1 = dup.exec("12345");
        const d2 = dup.exec("hello");

        console.log([
          dm.groups.year + "/" + dm.groups.month + "/" + dm.groups.day,
          br1,
          brNamed[0] + ":" + brNamed.groups.tag,
          brOpt,
          d1.groups.val + ":" + d2.groups.val,
        ].join("|"));
        "#,
        "2026/12/29|Kodra KODRA|<div>hello</div>:div|y:xxy|12345:hello",
    );
}

#[test]
fn sec_d_10_regexp_matchall_cloning_and_lastindex_isolation() {
    assert_parity(
        "sec_d_10_regexp_matchall_cloning_and_lastindex_isolation",
        r#"
        const rx = /(?<k>[a-z])=(?<v>\d+)/g;
        rx.lastIndex = 4; // skips "a=1 "
        const pairs = [];
        for (const m of "a=1 b=20 c=300".matchAll(rx)) {
          pairs.push(m.groups.k + ":" + m.groups.v + "@" + m.index);
        }
        // Original rx.lastIndex MUST remain unchanged!
        const preservedLastIndex = rx.lastIndex;

        // Zero-width global matchAll advances cleanly without infinite loop
        const zw = [...("ab".matchAll(/a*/g))].map(m => m[0] + "@" + m.index);

        // Unicode /u matchAll over emoji string
        const uMatches = [...("🚀x🔥y".matchAll(/./gu))].map(m => m[0] + "@" + m.index);

        let errName = "";
        try { "abc".matchAll(/a/); } catch (e) { errName = e.name; }

        console.log([
          pairs.join(","),
          preservedLastIndex,
          zw.join(","),
          uMatches.join(","),
          errName,
        ].join("|"));
        "#,
        "b:20@4,c:300@9|4|a@0,@1,@2|🚀@0,x@2,🔥@3,y@5|TypeError",
    );
}

#[test]
fn sec_d_11_regexp_flags_g_i_m_s_u_y_canonical_order() {
    assert_parity(
        "sec_d_11_regexp_flags_g_i_m_s_u_y_canonical_order",
        r#"
        const r = new RegExp("a.b", "yusmigd");
        const canonical = r.flags;

        const mLines = "alpha\nbeta\ngamma".match(/^[a-z]+$/gm).join(",");
        const dotNoS = /a.b/.test("a\nb") + ":" + /a.b/.test("a\u2028b");
        const dotWithS = /a.b/s.test("a\nb") + ":" + /a.b/s.test("a\r\n".slice(0, 2) + "b") + ":" + /a.b/s.test("a\u2029b");

        const errs = [];
        for (const flags of ["gg", "z", "uv"]) {
          try { new RegExp("a", flags); errs.push("NOERR"); } catch (e) { errs.push(e.name); }
        }

        console.log([
          canonical,
          r.hasIndices && r.global && r.ignoreCase && r.multiline && r.dotAll && r.unicode && r.sticky,
          mLines,
          dotNoS,
          dotWithS,
          errs.join(","),
        ].join("|"));
        "#,
        "dgimsuy|true|alpha,beta,gamma|false:false|true:true:true|SyntaxError,SyntaxError,SyntaxError",
    );
}

#[test]
fn sec_d_12_regexp_has_indices_d_flag_and_named_indices() {
    assert_parity(
        "sec_d_12_regexp_has_indices_d_flag_and_named_indices",
        r#"
        const re = /(?<prefix>[a-z]+)-(?<num>\d+)(?:-(?<opt>[A-Z]+))?/d;
        const m1 = re.exec("xx foo-42-OK yy");
        const m2 = re.exec("xx bar-7 yy");

        // UTF-16 code-unit offsets with surrogate pair (🚀 is 2 code units: indices 1..3)
        const mEmoji = /(?<tail>bc)/du.exec("a🚀bc");

        console.log([
          re.hasIndices,
          m1.indices[0].join("-"),
          m1.indices.groups.prefix.join("-"),
          m1.indices.groups.num.join("-"),
          m1.indices.groups.opt.join("-"),
          m2.indices[0].join("-"),
          String(m2.indices[3]),
          String(m2.indices.groups.opt),
          mEmoji.indices[0].join("-") + ":" + mEmoji.indices.groups.tail.join("-"),
        ].join("|"));
        "#,
        "true|3-12|3-6|7-9|10-12|3-8|undefined|undefined|3-5:3-5",
    );
}

#[test]
fn sec_d_13_regexp_sticky_y_and_global_g_lastindex_semantics() {
    assert_parity(
        "sec_d_13_regexp_sticky_y_and_global_g_lastindex_semantics",
        r#"
        const ry = /\w+/y;
        ry.lastIndex = 4;
        const y1 = ry.exec("foo bar baz");
        const y1Idx = ry.lastIndex; // 7
        const y2 = ry.exec("foo bar baz"); // space at 7 fails sticky -> null and resets lastIndex to 0!
        const y2Idx = ry.lastIndex; // 0

        const rg = /\d+/g;
        const gRes = [];
        let m;
        while ((m = rg.exec("x10y200z3")) !== null) {
          gRes.push(m[0] + "@" + m.index + "->" + rg.lastIndex);
        }
        const gAfter = rg.lastIndex;

        // test() mutates lastIndex on /g and /y; search() MUST NOT mutate lastIndex!
        const rt = /ab/g;
        const tSeq = [rt.test("ab_ab"), rt.lastIndex, rt.test("ab_ab"), rt.lastIndex, rt.test("ab_ab"), rt.lastIndex];

        const rs = /world/g;
        rs.lastIndex = 77;
        const sPos = "hello world".search(rs);
        const sLastIdx = rs.lastIndex;

        console.log([
          y1[0] + "@" + y1.index + "->" + y1Idx,
          String(y2) + "->" + y2Idx,
          gRes.join(",") + ":" + gAfter,
          tSeq.join(","),
          sPos + ":" + sLastIdx,
        ].join("|"));
        "#,
        "bar@4->7|null->0|10@1->3,200@4->7,3@8->9:0|true,2,true,5,false,0|6:77",
    );
}

#[test]
fn sec_d_14_regexp_unicode_property_escapes_and_v_set_notation() {
    assert_parity(
        "sec_d_14_regexp_unicode_property_escapes_and_v_set_notation",
        r#"
        const words = "São Paulo 2026 — Café & Αλφα 42".match(/\p{L}+/gu).join(",");
        const nums = "São Paulo 2026 — Café 42".match(/\p{N}+/gu).join(",");
        const latinOnly = "Café Αλφα 東京".match(/\p{Script=Latin}+/gu).join(",");

        // ES2024 /v unicodeSets: subtraction (--), intersection (&&), string literals (\q{})
        const vSub = /^[\p{ASCII}--[0-9]]+$/v;
        const vInter = /^[\p{ASCII}&&\p{Decimal_Number}]+$/v;
        const vStr = /^[\q{foo|bar|baz}]+$/v;

        console.log([
          words,
          nums,
          latinOnly,
          vSub.test("abcXYZ") + ":" + vSub.test("abc1"),
          vInter.test("12345") + ":" + vInter.test("12a"),
          vStr.test("foobar") + ":" + vStr.test("foobaz") + ":" + vStr.test("qux"),
        ].join("|"));
        "#,
        "São,Paulo,Café,Αλφα|2026,42|Café|true:false|true:false|true:true:false",
    );
}

#[test]
fn sec_d_15_regexp_hot_jit_log_parser_300_iters() {
    assert_parity(
        "sec_d_15_regexp_hot_jit_log_parser_300_iters",
        r#"
        const lineRe = /^(?<ts>\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z)\s+\[(?<lvl>INFO|WARN|ERR)\]\s+(?<mod>[a-z_]+):\s+(?<ms>\d+)ms\s+(?<rest>.+)$/;
        const kvRe = /(?<k>[a-z]+)=(?<v>[A-Za-z0-9._-]+)/g;

        const samples = [
          "2026-12-29T10:00:01Z [INFO] order_draft: 12ms uf=SP lines=300",
          "2026-12-29T10:00:02Z [WARN] price_sync: 45ms uf=RJ delta=150",
          "2026-12-29T10:00:03Z [ERR] tax_calc: 8ms uf=MG code=E42",
        ];

        let totalMs = 0;
        let kvPairs = 0;
        let errCount = 0;
        for (let iter = 0; iter < 300; iter++) {
          const raw = samples[iter % 3];
          const m = lineRe.exec(raw);
          if (!m) throw new Error("NO_MATCH");
          totalMs += Number(m.groups.ms);
          if (m.groups.lvl === "ERR") errCount++;
          for (const kv of m.groups.rest.matchAll(kvRe)) {
            if (kv.groups.k.length > 0 && kv.groups.v.length > 0) kvPairs++;
          }
        }
        // 100 cycles * (12 + 45 + 8) = 100 * 65 = 6500; 300 * 2 = 600 kvPairs; 100 ERR
        console.log([totalMs, kvPairs, errCount].join("|"));
        "#,
        "6500|600|100",
    );
}

// ============================================================================
// SECTION E (15 tests): JSON, Date, Number, Math, BigInt & Intl Torture
// ============================================================================

#[test]
fn sec_e_01_json_stringify_tojson_and_replacer_function() {
    assert_parity(
        "sec_e_01_json_stringify_tojson_and_replacer_function",
        r#"
        const custom = {
          val: 10,
          toJSON(key) {
            return { fromKey: key, doubled: this.val * 2 };
          },
        };
        const dt = new Date(Date.UTC(2026, 0, 15, 12, 30, 0));
        const input = { c: custom, d: dt, dropMe: "secret", arr: [1, 2, 3] };

        const seenKeys = [];
        const out = JSON.stringify(input, function(key, value) {
          seenKeys.push(key === "" ? "<ROOT>" : key);
          if (key === "dropMe") return undefined;
          if (key === "1" && Array.isArray(this)) return undefined; // becomes null in array!
          if (typeof value === "number") return value + 100;
          return value;
        });

        // toJSON returning undefined omits property in object and turns into null in array
        const omitObj = { toJSON() { return undefined; } };
        const omitRes = JSON.stringify({ a: 1, b: omitObj, c: [omitObj] });

        console.log([out, seenKeys.join(","), omitRes].join("|"));
        "#,
        "{\"c\":{\"fromKey\":\"c\",\"doubled\":120},\"d\":\"2026-01-15T12:30:00.000Z\",\"arr\":[101,null,103]}|<ROOT>,c,fromKey,doubled,d,dropMe,arr,0,1,2|{\"a\":1,\"c\":[null]}",
    );
}

#[test]
fn sec_e_02_json_stringify_replacer_array_space_and_special_values() {
    assert_parity(
        "sec_e_02_json_stringify_replacer_array_space_and_special_values",
        r#"
        const obj = { c: 3, a: 1, b: 2, d: { b: 20, a: 10, extra: 99 } };
        // Replacer array filters keys, preserves array order, deduplicates
        const repArr = JSON.stringify(obj, ["b", "a", "b", "d"]);

        // Space clamping (number max 10, string max 10 chars)
        const spNum = JSON.stringify({ x: 1 }, null, 20);
        const spStr = JSON.stringify({ x: 1 }, null, "1234567890ABCDEF");

        // Special values in object vs array
        const sym = Symbol("s");
        const special = {
          u: undefined,
          f: () => {},
          [sym]: 1,
          symVal: sym,
          nan: NaN,
          inf: Infinity,
          ninf: -Infinity,
          nz: -0,
          arr: [undefined, () => {}, sym, NaN, Infinity, -Infinity, -0],
        };

        console.log([
          repArr,
          spNum.includes("\n          \"x\": 1"),
          spStr.includes("\n1234567890\"x\": 1"),
          JSON.stringify(special),
        ].join("|"));
        "#,
        "{\"b\":2,\"a\":1,\"d\":{\"b\":20,\"a\":10}}|true|true|{\"nan\":null,\"inf\":null,\"ninf\":null,\"nz\":0,\"arr\":[null,null,null,null,null,null,0]}",
    );
}

#[test]
fn sec_e_03_json_stringify_errors_cycles_bigint_and_escapes() {
    assert_parity(
        "sec_e_03_json_stringify_errors_cycles_bigint_and_escapes",
        r#"
        const cycObj = { a: 1 };
        cycObj.self = cycObj;
        const cycArr = [1];
        cycArr.push(cycArr);

        const errs = [];
        for (const fn of [
          () => JSON.stringify(cycObj),
          () => JSON.stringify(cycArr),
          () => JSON.stringify({ n: 42n }),
        ]) {
          try { fn(); errs.push("NOERR"); } catch (e) { errs.push(e.name); }
        }

        // Control char escapes \x00..\x1f and standard escapes
        const ctrl = "\x00\x01\b\t\n\f\r\x1f\"\\";
        const escJson = JSON.stringify(ctrl);
        const roundTripCtrl = JSON.parse(escJson) === ctrl;

        // U+2028 / U+2029 and UTF-16 emoji survive round-trip
        const uni = "a\u2028b\u2029🚀";
        const roundTripUni = JSON.parse(JSON.stringify(uni)) === uni;

        console.log([
          errs.join(","),
          escJson,
          roundTripCtrl,
          roundTripUni,
        ].join("|"));
        "#,
        "TypeError,TypeError,TypeError|\"\\u0000\\u0001\\b\\t\\n\\f\\r\\u001f\\\"\\\\\"|true|true",
    );
}

#[test]
fn sec_e_04_json_parse_reviver_unicode_escapes_and_rejections() {
    assert_parity(
        "sec_e_04_json_parse_reviver_unicode_escapes_and_rejections",
        r#"
        const order = [];
        const parsed = JSON.parse(
          '{"a":{"x":1,"drop":2},"arr":[10,20,30],"uni":"\\uD83D\\uDE80","sci":1.5e-2,"neg":-2.5E+3}',
          function(k, v) {
            order.push(k === "" ? "<ROOT>" : k);
            if (k === "drop") return undefined;
            if (k === "1" && Array.isArray(this)) return undefined;
            if (k === "x") return v * 100;
            return v;
          }
        );

        const badInputs = [
          '{"a":1,}',
          "{'a':1}",
          '01',
          '"raw\nnewline"',
          'undefined',
          'NaN',
          '+1',
          '[1,]',
        ];
        const badErrs = badInputs.map(s => {
          try { JSON.parse(s); return "NOERR"; } catch (e) { return e.name; }
        });

        console.log([
          parsed.a.x + ":" + ("drop" in parsed.a),
          parsed.arr.length + ":" + (1 in parsed.arr) + ":" + parsed.arr[0] + "," + parsed.arr[2],
          parsed.uni === "🚀",
          parsed.sci + ":" + parsed.neg,
          order[order.length - 1] === "<ROOT>" && order.indexOf("x") < order.indexOf("a"),
          badErrs.every(e => e === "SyntaxError") + ":" + badErrs.length,
        ].join("|"));
        "#,
        "100:false|3:false:10,30|true|0.015:-2500|true|true:8",
    );
}

#[test]
fn sec_e_05_date_leap_years_rollover_and_utc_arithmetic() {
    assert_parity(
        "sec_e_05_date_leap_years_rollover_and_utc_arithmetic",
        r#"
        function isoDay(ms) {
          return new Date(ms).toISOString().slice(0, 10);
        }
        // Leap years: 2000 & 2024 have Feb 29; 1900 & 2100 do NOT!
        const l1900 = isoDay(Date.UTC(1900, 1, 29));
        const l2000 = isoDay(Date.UTC(2000, 1, 29));
        const l2024 = isoDay(Date.UTC(2024, 1, 29));
        const l2100 = isoDay(Date.UTC(2100, 1, 29));

        // Rollovers
        const r1 = isoDay(Date.UTC(2026, 0, 32)); // Feb 1
        const r2 = isoDay(Date.UTC(2026, 1, 29)); // Mar 1
        const r3 = isoDay(Date.UTC(2026, 0, 0));  // 2025-12-31
        const r4 = isoDay(Date.UTC(2026, 13, 0)); // 2027-01-31

        // Chained setUTC* mutations
        const d = new Date(Date.UTC(2026, 0, 31, 23, 59, 59, 500));
        d.setUTCMilliseconds(1500); // rolls over to 2026-02-01T00:00:00.500Z!
        const rolled = d.toISOString();

        console.log([l1900, l2000, l2024, l2100, r1, r2, r3, r4, rolled].join("|"));
        "#,
        "1900-03-01|2000-02-29|2024-02-29|2100-03-01|2026-02-01|2026-03-01|2025-12-31|2027-01-31|2026-02-01T00:00:00.500Z",
    );
}

#[test]
fn sec_e_06_date_invalid_toisostring_tojson_and_parse() {
    assert_parity(
        "sec_e_06_date_invalid_toisostring_tojson_and_parse",
        r#"
        const inv1 = new Date(NaN);
        const inv2 = new Date("not-a-real-date");
        const inv3 = new Date(8.64e15 + 1); // exceeds TimeClip max!

        let isoErr = "";
        try { inv1.toISOString(); } catch (e) { isoErr = e.name; }

        const p1 = new Date(Date.parse("2026-12-29")).toISOString();
        const p2 = new Date(Date.parse("2026-06-15T10:00:00-03:00")).toISOString();
        const p3 = new Date(Date.parse("2026-06-15T10:00:00+05:30")).toISOString();

        console.log([
          Number.isNaN(inv1.getTime()) && Number.isNaN(inv2.getTime()) && Number.isNaN(inv3.getTime()),
          inv1.toString(),
          isoErr,
          String(inv1.toJSON()),
          JSON.stringify({ d: inv1 }),
          p1,
          p2,
          p3,
        ].join("|"));
        "#,
        "true|Invalid Date|RangeError|null|{\"d\":null}|2026-12-29T00:00:00.000Z|2026-06-15T13:00:00.000Z|2026-06-15T04:30:00.000Z",
    );
}

#[test]
fn sec_e_07_number_parseint_parsefloat_and_formatting_methods() {
    assert_parity(
        "sec_e_07_number_parseint_parsefloat_and_formatting_methods",
        r#"
        const pi = [
          parseInt("  -0x1f"),
          parseInt("010"),        // decimal 10 in ES5+!
          parseInt("1011", 2),
          parseInt("zz", 36),
          parseInt("42px", 10),
          Number.isNaN(parseInt("10", 1)),
          Number.isNaN(parseInt("10", 37)),
        ].join(",");

        const pf = [
          parseFloat("  3.14159xyz"),
          parseFloat(".5"),
          parseFloat("1.25e2"),
          parseFloat("-Infinity"),
          Number.isNaN(parseFloat("abc")),
        ].join(",");

        const fmt = [
          (3.14159).toFixed(2),
          (0).toFixed(0),
          (123.456).toPrecision(4),
          (0.001234).toPrecision(2),
          (1234.5).toExponential(2),
          (-255).toString(16),
          (123456).toString(36),
          (13).toString(2),
        ].join(",");

        let fixErr = "";
        try { (1).toFixed(101); } catch (e) { fixErr = e.name; }

        console.log([pi, pf, fmt, fixErr].join("|"));
        "#,
        "-31,10,11,1295,42,true,true|3.14159,0.5,125,-Infinity,true|3.14,0,123.5,0.0012,1.23e+3,-ff,2n9c,1101|RangeError",
    );
}

#[test]
fn sec_e_08_number_predicates_and_math_es6_functions_hot() {
    assert_parity(
        "sec_e_08_number_predicates_and_math_es6_functions_hot",
        r#"
        // Number.* does NOT coerce strings/booleans (unlike global isNaN/isFinite)
        const preds = [
          Number.isNaN(NaN),
          Number.isNaN("NaN"),
          isNaN("NaN"),
          Number.isFinite(42),
          Number.isFinite("42"),
          isFinite("42"),
          Number.isInteger(5.0),
          Number.isInteger(5.1),
          Number.isSafeInteger(9007199254740991),
          Number.isSafeInteger(9007199254740992),
        ].join(",");

        const mathChecks = [
          Math.hypot(3, 4),
          Math.hypot(3, 4, 12),
          Math.hypot(),
          Math.hypot(Infinity, NaN),
          Number.isFinite(Math.hypot(1e200, 1e200)), // overflow-safe!
          Math.cbrt(-27),
          Math.abs(Math.expm1(1e-10) - 1e-10) < 1e-18,
          Math.abs(Math.log1p(1e-10) - 1e-10) < 1e-18,
          Object.is(Math.sign(-0), -0),
          Object.is(Math.sign(+0), +0),
          Math.sign(-42) + ":" + Math.sign(42),
          Math.trunc(-3.9) + ":" + Math.trunc(3.9),
          Math.imul(0xffffffff, 5),
          Math.clz32(1) + ":" + Math.clz32(0) + ":" + Math.clz32(0x80000000),
          Math.fround(1.5) + ":" + (Math.fround(1.337) !== 1.337),
        ].join(",");

        // Hot JIT loop (300 iters)
        let acc = 0;
        for (let i = 1; i <= 300; i++) {
          acc += Math.clz32(i) + Math.trunc(Math.hypot(3, 4)) + (Math.imul(i, 3) & 15);
        }
        console.log([preds, mathChecks, acc > 0 && Number.isInteger(acc)].join("|"));
        "#,
        "true,false,true,true,false,true,true,false,true,false|5,13,0,Infinity,true,-3,true,true,true,true,-1:1,-3:3,-5,31:32:0,1.5:true|true",
    );
}

#[test]
fn sec_e_09_bigint_128_and_256_bit_arithmetic_and_division() {
    assert_parity(
        "sec_e_09_bigint_128_and_256_bit_arithmetic_and_division",
        r#"
        const u128Max = (1n << 128n) - 1n;
        const u256Max = (1n << 256n) - 1n;
        const sqCheck = (u128Max + 1n) * (u128Max + 1n) - 1n === u256Max;

        // Truncated-toward-zero division & remainder with negative operands
        const divSigns = [
          (-7n / 2n).toString(),
          (-7n % 2n).toString(),
          (7n / -2n).toString(),
          (7n % -2n).toString(),
          (-7n / -2n).toString(),
          (-7n % -2n).toString(),
        ].join(",");

        // 256-bit Euclidean identity a === (a / b) * b + (a % b) across all 4 sign combos
        const bigA = (1n << 250n) + 98765432109876543210987654321n;
        const bigB = (1n << 120n) + 1234567890123456789n;
        let idOk = true;
        for (const sa of [1n, -1n]) {
          for (const sb of [1n, -1n]) {
            const a = sa * bigA;
            const b = sb * bigB;
            const q = a / b;
            const r = a % b;
            if (q * b + r !== a) idOk = false;
            if (r !== 0n && (r < 0n) !== (a < 0n)) idOk = false;
          }
        }

        console.log([
          u128Max.toString(16).length,
          u256Max.toString(16).length,
          sqCheck,
          divSigns,
          idOk,
          (2n ** 128n - 1n === u128Max),
        ].join("|"));
        "#,
        "32|64|true|-3,-1,-3,1,3,-1|true|true",
    );
}

#[test]
fn sec_e_10_bigint_asintn_asuintn_shifts_bitwise_radix_and_errors() {
    assert_parity(
        "sec_e_10_bigint_asintn_asuintn_shifts_bitwise_radix_and_errors",
        r#"
        const wrap = [
          BigInt.asIntN(0, 123n),
          BigInt.asUintN(0, -123n),
          BigInt.asIntN(1, 1n),
          BigInt.asIntN(8, 255n),
          BigInt.asIntN(8, 128n),
          BigInt.asUintN(8, -1n),
          BigInt.asIntN(64, (1n << 64n) - 1n),
          BigInt.asUintN(128, -1n) === (1n << 128n) - 1n,
        ].join(",");

        const shiftsAndBits = [
          (1n << 100n) >> 100n,
          -1n >> 5n,
          -7n >> 1n,       // floor division -> -4n!
          100n << -2n,     // negative left shift -> right shift 2 -> 25n
          25n >> -2n,      // negative right shift -> left shift 2 -> 100n
          -1n & 0xffn,
          -5n ^ 3n,
          -5n | 3n,
          -5n & 3n,
          ~(-1n),
          ~0n,
        ].join(",");

        const radices = [
          (-255n).toString(16),
          (255n).toString(2),
          (36n ** 15n - 1n).toString(36),
          (-(36n ** 4n + 36n * 10n + 11n)).toString(36),
        ].join(",");

        const errs = [];
        for (const fn of [
          () => +1n,
          () => 1n + 1,
          () => 1n / 0n,
          () => 1n % 0n,
          () => 2n ** -1n,
          () => 1n >>> 1n,
        ]) {
          try { fn(); errs.push("NOERR"); } catch (e) { errs.push(e.name); }
        }

        console.log([wrap, shiftsAndBits, radices, errs.join(",")].join("|"));
        "#,
        "0,0,-1,-1,-128,255,-1,true|1,-1,-4,25,100,255,-8,-5,3,0,-1|-ff,11111111,zzzzzzzzzzzzzzz,-100ab|TypeError,TypeError,RangeError,RangeError,RangeError,TypeError",
    );
}

#[test]
fn sec_e_11_intl_datetimeformat_ptbr_enus_sao_paulo_utc_parts() {
    assert_parity(
        "sec_e_11_intl_datetimeformat_ptbr_enus_sao_paulo_utc_parts",
        r#"
        const instant = new Date(Date.UTC(2026, 5, 15, 1, 30, 45)); // 2026-06-15T01:30:45Z

        const ptSp = new Intl.DateTimeFormat("pt-BR", {
          timeZone: "America/Sao_Paulo",
          year: "numeric", month: "2-digit", day: "2-digit",
          hour: "2-digit", minute: "2-digit", second: "2-digit",
          hour12: false,
        });
        const ptUtc = new Intl.DateTimeFormat("pt-BR", {
          timeZone: "UTC",
          year: "numeric", month: "2-digit", day: "2-digit",
          hour: "2-digit", minute: "2-digit", second: "2-digit",
          hour12: false,
        });
        const enUtc = new Intl.DateTimeFormat("en-US", {
          timeZone: "UTC",
          year: "numeric", month: "2-digit", day: "2-digit",
          hour: "2-digit", minute: "2-digit",
          hour12: false,
        });

        const parts = ptSp.formatToParts(instant);
        const byType = new Map(parts.map(p => [p.type, p.value]));

        console.log([
          ptSp.format(instant),
          ptUtc.format(instant),
          enUtc.format(instant),
          byType.get("day") + "/" + byType.get("month") + "/" + byType.get("year")
            + " " + byType.get("hour") + ":" + byType.get("minute") + ":" + byType.get("second"),
        ].join("|"));
        "#,
        "14/06/2026, 22:30:45|15/06/2026, 01:30:45|06/15/2026, 01:30|14/06/2026 22:30:45",
    );
}

#[test]
fn sec_e_12_intl_numberformat_decimal_currency_percent_locales() {
    assert_parity(
        "sec_e_12_intl_numberformat_decimal_currency_percent_locales",
        r#"
        const clean = s => s.replace(/\u00a0/g, " ");

        const ptDec = new Intl.NumberFormat("pt-BR", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
        const enDec = new Intl.NumberFormat("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
        const deDec = new Intl.NumberFormat("de-DE", { minimumFractionDigits: 2, maximumFractionDigits: 2 });

        const ptBrl = new Intl.NumberFormat("pt-BR", { style: "currency", currency: "BRL" });
        const enUsd = new Intl.NumberFormat("en-US", { style: "currency", currency: "USD" });
        const deEur = new Intl.NumberFormat("de-DE", { style: "currency", currency: "EUR" });

        const ptPct = new Intl.NumberFormat("pt-BR", { style: "percent", minimumFractionDigits: 1 });
        const dePct = new Intl.NumberFormat("de-DE", { style: "percent", minimumFractionDigits: 1 });

        const parts = ptBrl.formatToParts(1234.5);
        const types = parts.map(p => p.type).join(",");

        console.log([
          ptDec.format(1234567.89),
          enDec.format(1234567.89),
          deDec.format(1234567.89),
          clean(ptBrl.format(1234.5)),
          clean(enUsd.format(-1234.5)),
          clean(deEur.format(1234.5)),
          clean(ptPct.format(0.275)),
          clean(dePct.format(0.275)),
          types,
        ].join("|"));
        "#,
        "1.234.567,89|1,234,567.89|1.234.567,89|R$ 1.234,50|-$1,234.50|1.234,50 €|27,5%|27,5 %|currency,literal,integer,group,integer,decimal,fraction",
    );
}

#[test]
fn sec_e_13_intl_collator_ptbr_sensitivity_and_numeric() {
    assert_parity(
        "sec_e_13_intl_collator_ptbr_sensitivity_and_numeric",
        r#"
        const cBase = new Intl.Collator("pt-BR", { sensitivity: "base" });
        const cAcc = new Intl.Collator("pt-BR", { sensitivity: "accent" });
        const cVar = new Intl.Collator("pt-BR", { sensitivity: "variant" });
        const cNum = new Intl.Collator("pt-BR", { sensitivity: "base", numeric: true });

        const items = ["Lote 100", "Lote 2", "Lote 10", "Lote 1", "Lote 20"];
        items.sort(cNum.compare);

        const cities = ["São Paulo", "Salvador", "Águas Claras", "Recife", "Belém", "Belo Horizonte"];
        cities.sort(cBase.compare);

        console.log([
          cBase.compare("cafe", "café") === 0,
          cBase.compare("cafe", "CAFÉ") === 0,
          cAcc.compare("cafe", "café") !== 0,
          cAcc.compare("cafe", "CAFE") === 0,
          cVar.compare("cafe", "CAFE") !== 0,
          items.join(","),
          cities.join(","),
        ].join("|"));
        "#,
        "true|true|true|true|true|Lote 1,Lote 2,Lote 10,Lote 20,Lote 100|Águas Claras,Belém,Belo Horizonte,Recife,Salvador,São Paulo",
    );
}

#[test]
fn sec_e_14_json_bigint_date_hot_serialization_pipeline_300_iters() {
    assert_parity(
        "sec_e_14_json_bigint_date_hot_serialization_pipeline_300_iters",
        r#"
        const nf = new Intl.NumberFormat("pt-BR", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
        function replacer(_k, v) {
          if (typeof v === "bigint") return { __bi: v.toString() };
          return v;
        }
        function reviver(_k, v) {
          if (v && typeof v === "object" && typeof v.__bi === "string" && Object.keys(v).length === 1) {
            return BigInt(v.__bi);
          }
          if (typeof v === "string" && /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$/.test(v)) {
            return new Date(v);
          }
          return v;
        }

        let sumBi = 0n;
        let dateOk = 0;
        const baseMs = Date.UTC(2026, 0, 1, 0, 0, 0);
        for (let i = 0; i < 300; i++) {
          const payload = {
            id: i,
            cents: BigInt(1000 + i),
            at: new Date(baseMs + i * 3600000),
          };
          const wire = JSON.stringify(payload, replacer);
          const back = JSON.parse(wire, reviver);
          sumBi += back.cents;
          if (back.at instanceof Date && back.at.getTime() === baseMs + i * 3600000) dateOk++;
        }
        // sum_{i=0..299} (1000 + i) = 300000 + 44850 = 344850
        console.log([sumBi.toString(), dateOk, nf.format(Number(sumBi) / 100)].join("|"));
        "#,
        "344850|300|3.448,50",
    );
}

#[test]
fn sec_e_15_bigint_modular_exponentiation_and_gcd_256bit_hot() {
    assert_parity(
        "sec_e_15_bigint_modular_exponentiation_and_gcd_256bit_hot",
        r#"
        function modPow(base, exp, mod) {
          let result = 1n;
          let b = ((base % mod) + mod) % mod;
          let e = exp;
          while (e > 0n) {
            if ((e & 1n) === 1n) result = (result * b) % mod;
            b = (b * b) % mod;
            e >>= 1n;
          }
          return result;
        }
        function gcd(a, b) {
          let x = a < 0n ? -a : a;
          let y = b < 0n ? -b : b;
          while (y !== 0n) {
            const t = x % y;
            x = y;
            y = t;
          }
          return x;
        }
        function modInv(a, m) {
          let t = 0n, newT = 1n;
          let r = m, newR = ((a % m) + m) % m;
          while (newR !== 0n) {
            const q = r / newR;
            [t, newT] = [newT, t - q * newT];
            [r, newR] = [newR, r - q * newR];
          }
          if (r > 1n) throw new Error("NOT_INVERTIBLE");
          return t < 0n ? t + m : t;
        }

        // Mersenne prime M127 = 2^127 - 1 (products reach ~254 bits!)
        const p = (1n << 127n) - 1n;
        let fermatOk = 0;
        let invOk = 0;
        for (let i = 1n; i <= 15n; i++) {
          const a = (i * 12345678901234567890123456789n) % p;
          if (gcd(a, p) === 1n && modPow(a, p - 1n, p) === 1n) fermatOk++;
          const inv = modInv(a, p);
          if ((a * inv) % p === 1n) invOk++;
        }
        console.log([fermatOk, invOk, gcd(48n, 18n).toString(), modPow(3n, 200n, 1000000007n) > 0n].join("|"));
        "#,
        "15|15|6|true",
    );
}

// ============================================================================
// SECTION F (15 tests): TypedArray, DataView, ArrayBuffer, Proxy, Reflect,
//                       Iterator Helpers & Promise
// ============================================================================

#[test]
fn sec_f_01_all_11_typed_arrays_wrapping_and_clamped_bankers_rounding() {
    assert_parity(
        "sec_f_01_all_11_typed_arrays_wrapping_and_clamped_bankers_rounding",
        r#"
        const ctors = [
          Int8Array, Uint8Array, Uint8ClampedArray,
          Int16Array, Uint16Array, Int32Array, Uint32Array,
          Float32Array, Float64Array, BigInt64Array, BigUint64Array,
        ];
        const bpe = ctors.map(C => C.BYTES_PER_ELEMENT).join(",");

        const i8 = new Int8Array([128, -129, 255]);
        const u8 = new Uint8Array([-1, 256, 257]);
        const i16 = new Int16Array([32768, -32769]);
        const u16 = new Uint16Array([-1, 65536]);
        const i32 = new Int32Array([2147483648]);
        const u32 = new Uint32Array([-1]);
        const f32 = new Float32Array([1.5]);
        const f64 = new Float64Array([3.25]);
        const bi64 = new BigInt64Array([1n << 63n]);
        const bu64 = new BigUint64Array([-1n]);

        // Uint8ClampedArray: clamping + IEEE 754 round-to-even (bankers rounding)
        const clamped = new Uint8ClampedArray([
          -5, 0, 0.5, 1.5, 2.5, 3.5, 4.5, 254.5, 255.5, 300, NaN, -Infinity, Infinity,
        ]);

        console.log([
          bpe,
          [...i8].join(","),
          [...u8].join(","),
          [...i16].join(","),
          [...u16].join(","),
          i32[0] + ":" + u32[0],
          f32[0] + ":" + f64[0],
          (bi64[0] === -(1n << 63n)) + ":" + (bu64[0] === (1n << 64n) - 1n),
          [...clamped].join(","),
        ].join("|"));
        "#,
        "1,1,1,2,2,4,4,4,8,8,8|-128,127,-1|255,0,1|-32768,32767|65535,0|-2147483648:4294967295|1.5:3.25|true:true|0,0,0,2,2,4,4,254,255,255,0,0,255",
    );
}

#[test]
fn sec_f_02_typed_array_subarray_set_overlap_and_copywithin() {
    assert_parity(
        "sec_f_02_typed_array_subarray_set_overlap_and_copywithin",
        r#"
        // Shared backing buffer via subarray + forward overlap set
        const a = new Uint8Array([0, 1, 2, 3, 4, 5, 6, 7]);
        const s1 = a.subarray(1, 5);
        const s2 = a.subarray(3, 7);
        const sharedBuf = s1.buffer === a.buffer && s2.buffer === a.buffer;
        s2.set(s1);

        // Backward overlap set
        const b = new Uint8Array([0, 1, 2, 3, 4, 5, 6, 7]);
        b.subarray(1, 5).set(b.subarray(3, 7));

        // copyWithin forward, backward, and negative indices
        const c = new Int32Array([10, 20, 30, 40, 50, 60]);
        c.copyWithin(2, 0, 4);
        const d = new Int32Array([10, 20, 30, 40, 50, 60]);
        d.copyWithin(0, 2, 6);
        const e = new Int32Array([1, 2, 3, 4, 5]);
        e.copyWithin(-2, -4, -1);

        console.log([
          sharedBuf,
          [...a].join(","),
          [...b].join(","),
          [...c].join(","),
          [...d].join(","),
          [...e].join(","),
        ].join("|"));
        "#,
        "true|0,1,2,1,2,3,4,7|0,3,4,5,6,5,6,7|10,20,10,20,30,40|30,40,50,60,50,60|1,2,3,2,3",
    );
}

#[test]
fn sec_f_03_typed_array_numeric_sort_negzero_nan_and_bigint64() {
    assert_parity(
        "sec_f_03_typed_array_numeric_sort_negzero_nan_and_bigint64",
        r#"
        const f = new Float64Array([NaN, 0, -0, -Infinity, Infinity, -1.5, 1.5, -0, NaN]);
        f.sort();
        const fOk =
          f[0] === -Infinity &&
          f[1] === -1.5 &&
          Object.is(f[2], -0) &&
          Object.is(f[3], -0) &&
          Object.is(f[4], +0) &&
          f[5] === 1.5 &&
          f[6] === Infinity &&
          Number.isNaN(f[7]) &&
          Number.isNaN(f[8]);

        const i32 = new Int32Array([10, 2, -100, 30, 1]);
        i32.sort();

        const bi64 = new BigInt64Array([10n, -5n, 2n, -(1n << 62n), 1n << 62n]);
        bi64.sort();

        const bu64 = new BigUint64Array([10n, 2n, 1n << 63n, 1n]);
        bu64.sort();

        // 200-element custom descending sort
        const big = new Int32Array(200);
        for (let i = 0; i < 200; i++) big[i] = (i * 73) % 200;
        big.sort((a, b) => b - a);
        let descOk = true;
        for (let i = 0; i < 200; i++) {
          if (big[i] !== 199 - i) { descOk = false; break; }
        }

        console.log([
          fOk,
          [...i32].join(","),
          bi64[0] === -(1n << 62n) && bi64[1] === -5n && bi64[2] === 2n && bi64[3] === 10n && bi64[4] === (1n << 62n),
          bu64[0] === 1n && bu64[1] === 2n && bu64[2] === 10n && bu64[3] === (1n << 63n),
          descOk,
        ].join("|"));
        "#,
        "true|-100,1,2,10,30|true|true|true",
    );
}

#[test]
fn sec_f_04_dataview_all_types_endianness_and_bounds_errors() {
    assert_parity(
        "sec_f_04_dataview_all_types_endianness_and_bounds_errors",
        r#"
        const buf = new ArrayBuffer(64);
        const dv = new DataView(buf, 4, 48); // byteOffset=4, byteLength=48
        const raw = new Uint8Array(buf);

        dv.setInt8(0, -42);
        dv.setUint8(1, 250);
        dv.setInt16(2, -12345, false);
        dv.setInt16(4, -12345, true);
        dv.setUint16(6, 0x1234, false);
        dv.setUint16(8, 0x1234, true);
        dv.setInt32(10, -0x12345678, false);
        dv.setInt32(14, -0x12345678, true);
        dv.setUint32(18, 0xDEADBEEF, false);
        dv.setUint32(22, 0xDEADBEEF, true);
        dv.setFloat32(26, 3.5, true);
        dv.setFloat64(30, -123.456789, false);
        dv.setBigInt64(38, -0x0102030405060708n, true);

        const dv2 = new DataView(new ArrayBuffer(16));
        dv2.setBigUint64(0, 0xFEDCBA9876543210n, false);
        dv2.setBigUint64(8, 0xFEDCBA9876543210n, true);

        // Verify exact byte layout for BE/LE Uint16 & Uint32 (shifted by byteOffset=4)
        const u16BeBytes = raw[10].toString(16) + "," + raw[11].toString(16);
        const u16LeBytes = raw[12].toString(16) + "," + raw[13].toString(16);
        const u32BeBytes = raw[22].toString(16) + "," + raw[23].toString(16) + "," + raw[24].toString(16) + "," + raw[25].toString(16);

        const errs = [];
        for (const fn of [
          () => dv.getUint8(-1),
          () => dv.getUint8(48),
          () => dv.getInt32(46),
          () => dv.setBigInt64(42, 1n),
        ]) {
          try { fn(); errs.push("NOERR"); } catch (e) { errs.push(e.name); }
        }

        console.log([
          dv.getInt8(0) + ":" + dv.getUint8(1),
          dv.getInt16(2, false) === -12345 && dv.getInt16(4, true) === -12345,
          dv.getUint16(6, false) === 0x1234 && dv.getUint16(8, true) === 0x1234,
          dv.getInt32(10, false) === -0x12345678 && dv.getInt32(14, true) === -0x12345678,
          dv.getUint32(18, false) === 0xDEADBEEF && dv.getUint32(22, true) === 0xDEADBEEF,
          dv.getFloat32(26, true) === 3.5 && dv.getFloat64(30, false) === -123.456789,
          dv.getBigInt64(38, true) === -0x0102030405060708n,
          dv2.getBigUint64(0, false) === 0xFEDCBA9876543210n && dv2.getBigUint64(8, true) === 0xFEDCBA9876543210n,
          u16BeBytes + "/" + u16LeBytes + "/" + u32BeBytes,
          errs.join(","),
        ].join("|"));
        "#,
        "-42:250|true|true|true|true|true|true|true|12,34/34,12/de,ad,be,ef|RangeError,RangeError,RangeError,RangeError",
    );
}

#[test]
fn sec_f_05_arraybuffer_slice_transfer_and_detached_behavior() {
    assert_parity(
        "sec_f_05_arraybuffer_slice_transfer_and_detached_behavior",
        r#"
        const ab = new ArrayBuffer(8);
        const u8 = new Uint8Array(ab);
        for (let i = 0; i < 8; i++) u8[i] = (i + 1) * 10;
        const dv = new DataView(ab);

        // slice creates independent copy (including negative indices)
        const sl = new Uint8Array(ab.slice(-6, -2));
        sl[0] = 99;
        const sliceIndependent = u8[2] === 30 && sl.join(",") === "99,40,50,60";

        // transfer(12) grows with zero fill and detaches original buffer!
        const ab2 = ab.transfer(12);
        const u8_2 = new Uint8Array(ab2);

        const detachedState = [
          ab.detached,
          ab.byteLength,
          u8.length,
          String(u8[0]),
          ab2.detached,
          ab2.byteLength,
          [...u8_2].join(","),
        ].join(":");

        // transfer(4) truncates and detaches ab2
        const ab3 = ab2.transfer(4);
        const truncBytes = [...new Uint8Array(ab3)].join(",");

        const errs = [];
        for (const fn of [
          () => dv.getUint8(0),
          () => ab.transfer(),
          () => new DataView(ab),
        ]) {
          try { fn(); errs.push("NOERR"); } catch (e) { errs.push(e.name); }
        }

        console.log([sliceIndependent, detachedState, ab2.detached + ":" + truncBytes, errs.join(",")].join("|"));
        "#,
        "true|true:0:0:undefined:false:12:10,20,30,40,50,60,70,80,0,0,0,0|true:10,20,30,40|TypeError,TypeError,TypeError",
    );
}

#[test]
fn sec_f_06_proxy_reflect_property_traps_get_set_has_delete() {
    assert_parity(
        "sec_f_06_proxy_reflect_property_traps_get_set_has_delete",
        r#"
        const log = [];
        const target = {
          a: 10,
          b: 20,
          get computed() { return this.a + 1; },
        };
        const p = new Proxy(target, {
          get(t, prop, recv) {
            log.push("get:" + String(prop));
            return Reflect.get(t, prop, recv);
          },
          set(t, prop, val, recv) {
            log.push("set:" + String(prop) + "=" + val);
            return Reflect.set(t, prop, val, recv);
          },
          has(t, prop) {
            log.push("has:" + String(prop));
            if (prop === "secret") return false;
            return Reflect.has(t, prop);
          },
          deleteProperty(t, prop) {
            log.push("del:" + String(prop));
            if (prop === "a") return false;
            return Reflect.deleteProperty(t, prop);
          },
        });

        const v1 = p.computed; // calls get("computed"), getter accesses this.a -> calls get("a")!
        p.c = 30;
        const h1 = "b" in p;
        const h2 = "secret" in p;
        const d1 = Reflect.deleteProperty(p, "a");
        const d2 = Reflect.deleteProperty(p, "b");

        console.log([
          v1,
          target.c,
          h1 + ":" + h2,
          d1 + ":" + d2 + ":" + ("a" in target) + ":" + ("b" in target),
          log.join(","),
        ].join("|"));
        "#,
        "11|30|true:false|false:true:true:false|get:computed,get:a,set:c=30,has:b,has:secret,del:a,del:b",
    );
}

#[test]
fn sec_f_07_proxy_reflect_ownkeys_descriptors_define_and_proto() {
    assert_parity(
        "sec_f_07_proxy_reflect_ownkeys_descriptors_define_and_proto",
        r#"
        const events = [];
        const baseProto = { tag: "BASE" };
        const altProto = { tag: "ALT" };
        const target = { _hidden: 1, visible: 2, extra: 3 };
        Object.setPrototypeOf(target, baseProto);

        const p = new Proxy(target, {
          ownKeys(t) {
            events.push("ownKeys");
            return Reflect.ownKeys(t).filter(k => typeof k !== "string" || !k.startsWith("_"));
          },
          getOwnPropertyDescriptor(t, prop) {
            events.push("gopd:" + String(prop));
            return Reflect.getOwnPropertyDescriptor(t, prop);
          },
          defineProperty(t, prop, desc) {
            events.push("def:" + String(prop));
            return Reflect.defineProperty(t, prop, desc);
          },
          getPrototypeOf(t) {
            events.push("getProto");
            return Reflect.getPrototypeOf(t);
          },
          setPrototypeOf(t, proto) {
            events.push("setProto");
            return Reflect.setPrototypeOf(t, proto);
          },
          isExtensible(t) {
            events.push("isExt");
            return Reflect.isExtensible(t);
          },
          preventExtensions(t) {
            events.push("prevExt");
            return Reflect.preventExtensions(t);
          },
        });

        const keys = Object.keys(p);
        Object.defineProperty(p, "added", { value: 9, enumerable: true, configurable: true, writable: true });
        const desc = Object.getOwnPropertyDescriptor(p, "added");
        const p1 = Object.getPrototypeOf(p).tag;
        Object.setPrototypeOf(p, altProto);
        const p2 = Object.getPrototypeOf(p).tag;
        const extBefore = Object.isExtensible(p);
        Object.preventExtensions(p);
        const extAfter = Object.isExtensible(p);

        console.log([
          keys.join(","),
          desc.value + ":" + desc.enumerable,
          p1 + "->" + p2,
          extBefore + "->" + extAfter,
          events.includes("ownKeys") && events.includes("def:added") && events.includes("setProto") && events.includes("prevExt"),
        ].join("|"));
        "#,
        "visible,extra|9:true|BASE->ALT|true->false|true",
    );
}

#[test]
fn sec_f_08_proxy_apply_construct_revocable_and_as_prototype() {
    assert_parity(
        "sec_f_08_proxy_apply_construct_revocable_and_as_prototype",
        r#"
        function Box(x) { this.x = x; }
        class SubBox extends Box {}

        const fnProxy = new Proxy(Box, {
          apply(target, thisArg, args) {
            return "applied:" + args.map(n => n * 2).join(",");
          },
          construct(target, args, newTarget) {
            const inst = Reflect.construct(target, [args[0] + 100], newTarget === fnProxy ? target : newTarget);
            inst.proxied = true;
            return inst;
          },
        });
        const applied = fnProxy(3, 5);
        const constructed = new fnProxy(7);
        const subConstructed = Reflect.construct(fnProxy, [8], SubBox);

        // Proxy.revocable
        const { proxy: rev, revoke } = Proxy.revocable({ k: 42 }, {});
        const beforeRev = rev.k;
        revoke();
        const revErrs = [];
        for (const fn of [
          () => rev.k,
          () => { rev.k = 1; },
          () => ("k" in rev),
          () => delete rev.k,
          () => Object.keys(rev),
        ]) {
          try { fn(); revErrs.push("NOERR"); } catch (e) { revErrs.push(e.name); }
        }

        // Proxy as prototype of a plain object: receiver MUST be the child!
        let seenReceiverIsChild = false;
        const protoProxy = new Proxy({ base: 50 }, {
          get(t, prop, recv) {
            if (prop === "base") seenReceiverIsChild = (recv === child);
            return Reflect.get(t, prop, recv);
          },
          has(t, prop) {
            return prop === "virtual" || Reflect.has(t, prop);
          },
        });
        const child = Object.create(protoProxy);
        child.own = 1;
        const readBase = child.base;
        const hasVirt = "virtual" in child;

        console.log([
          applied,
          constructed.x + ":" + constructed.proxied + ":" + (constructed instanceof Box),
          subConstructed.x + ":" + (subConstructed instanceof SubBox),
          beforeRev,
          revErrs.every(e => e === "TypeError") + ":" + revErrs.length,
          readBase + ":" + seenReceiverIsChild + ":" + hasVirt,
        ].join("|"));
        "#,
        "applied:6,10|107:true:true|108:true|42|true:5|50:true:true",
    );
}

#[test]
fn sec_f_09_iterator_helpers_es2025_chain_and_infinite_generator() {
    assert_parity(
        "sec_f_09_iterator_helpers_es2025_chain_and_infinite_generator",
        r#"
        let yielded = 0;
        function* naturals() {
          let n = 1;
          while (true) {
            yielded++;
            yield n++;
          }
        }

        // Infinite generator MUST terminate lazily without looping forever!
        const squares = Iterator.from(naturals())
          .drop(4)                    // skips 1, 2, 3, 4
          .filter(x => x % 2 === 0)   // 6, 8, 10, 12, 14
          .map(x => x * x)            // 36, 64, 100, 144, 196
          .take(5)
          .toArray();

        const flatSum = Iterator.from([1, 2, 3])
          .flatMap(x => [x, x * 10])
          .reduce((a, b) => a + b, 0);

        const feLog = [];
        Iterator.from(new Set([10, 20, 30])).forEach((v, i) => feLog.push(i + ":" + v));

        const hasGt3 = Iterator.from([1, 2, 3, 4]).some(x => x > 3);
        const allPos = Iterator.from([1, 2, 3, 4]).every(x => x > 0);
        const found = Iterator.from([5, 12, 19, 25]).find(x => x > 15);

        console.log([
          squares.join(","),
          yielded,
          flatSum,
          feLog.join(","),
          hasGt3,
          allPos,
          found,
        ].join("|"));
        "#,
        "36,64,100,144,196|14|66|0:10,1:20,2:30|true|true|19",
    );
}

#[test]
fn sec_f_10_iterator_helpers_short_circuit_and_iterator_close() {
    assert_parity(
        "sec_f_10_iterator_helpers_short_circuit_and_iterator_close",
        r#"
        let closedCount = 0;
        function* tracked() {
          try {
            yield 1;
            yield 2;
            yield 3;
            yield 4;
          } finally {
            closedCount++;
          }
        }

        const t2 = Iterator.from(tracked()).take(2).toArray();
        const f2 = Iterator.from(tracked()).find(x => x === 2);
        const s2 = Iterator.from(tracked()).some(x => x === 2);
        const e2 = Iterator.from(tracked()).every(x => x < 2);
        let mapErr = "";
        try {
          Iterator.from(tracked()).map(x => {
            if (x === 2) throw new Error("BOOM");
            return x;
          }).toArray();
        } catch (e) {
          mapErr = e.message;
        }

        const conc = Iterator.concat([1, 2], new Set([3, 4]), [5]).toArray();
        console.log([
          t2.join(","),
          f2,
          s2,
          e2,
          mapErr,
          closedCount,
          conc.join(","),
        ].join("|"));
        "#,
        "1,2|2|true|false|BOOM|5|1,2,3,4,5",
    );
}

#[test]
fn sec_f_11_promise_microtask_ordering_interleaved_chains() {
    assert_parity(
        "sec_f_11_promise_microtask_ordering_interleaved_chains",
        r#"
        const log = [];
        Promise.resolve("A")
          .then(v => { log.push(v + "1"); return v; })
          .then(v => { log.push(v + "2"); return v; })
          .then(v => { log.push(v + "3"); });

        Promise.resolve("B")
          .then(v => { log.push(v + "1"); return v; })
          .then(v => { log.push(v + "2"); });

        async function asyncFlow() {
          log.push("S1");
          await Promise.resolve();
          log.push("M1");
          await Promise.resolve();
          log.push("M2");
        }
        asyncFlow();
        log.push("S2");

        // Flush after 4 microtask turns to capture full deterministic sequence
        Promise.resolve()
          .then(() => {})
          .then(() => {})
          .then(() => {})
          .then(() => console.log(log.join(",")));
        "#,
        "S1,S2,A1,B1,M1,A2,B2,M2,A3",
    );
}

#[test]
fn sec_f_12_promise_combinators_all_allsettled_race_any_aggregate() {
    assert_parity(
        "sec_f_12_promise_combinators_all_allsettled_race_any_aggregate",
        r#"
        async function run() {
          const allOk = await Promise.all([
            Promise.resolve().then(() => "first"),
            Promise.resolve("second"),
            "third",
          ]);

          let allRej = "";
          try {
            await Promise.all([Promise.resolve(1), Promise.reject("E_ALL"), Promise.resolve(3)]);
          } catch (e) { allRej = String(e); }

          const settled = await Promise.allSettled([
            Promise.resolve(10),
            Promise.reject("bad"),
            Promise.resolve(30),
          ]);
          const settledStr = settled.map(s => s.status + ":" + (s.status === "fulfilled" ? s.value : s.reason)).join(",");

          const raceWin = await Promise.race([
            Promise.resolve().then(() => "slow"),
            Promise.resolve("fast"),
          ]);

          const anyWin = await Promise.any([
            Promise.reject("r1"),
            Promise.resolve("winner"),
            Promise.reject("r2"),
          ]);

          let anyAgg = "";
          try {
            await Promise.any([Promise.reject("e1"), Promise.reject("e2")]);
          } catch (e) {
            anyAgg = e.name + ":" + (e instanceof AggregateError) + ":" + e.errors.join(",");
          }

          let anyEmpty = "";
          try {
            await Promise.any([]);
          } catch (e) {
            anyEmpty = e.name + ":" + e.errors.length;
          }

          return [allOk.join(","), allRej, settledStr, raceWin, anyWin, anyAgg, anyEmpty].join("|");
        }
        run().then(r => console.log(r));
        "#,
        "first,second,third|E_ALL|fulfilled:10,rejected:bad,fulfilled:30|fast|winner|AggregateError:true:e1,e2|AggregateError:0",
    );
}

#[test]
fn sec_f_13_promise_with_resolvers_try_and_finally_preservation() {
    assert_parity(
        "sec_f_13_promise_with_resolvers_try_and_finally_preservation",
        r#"
        async function run() {
          // Promise.withResolvers
          const d1 = Promise.withResolvers();
          d1.resolve("resolved_ext");
          const v1 = await d1.promise;

          const d2 = Promise.withResolvers();
          d2.reject("rejected_ext");
          let v2 = "";
          try { await d2.promise; } catch (e) { v2 = String(e); }

          // Promise.try (sync return + sync throw converted to rejection)
          const t1 = await Promise.try((a, b) => a + b, 19, 23);
          let t2 = "";
          try {
            await Promise.try(() => { throw new RangeError("sync_boom"); });
          } catch (e) { t2 = e.name + ":" + e.message; }

          // .finally preserves original fulfillment/rejection unless callback throws
          let finRan = 0;
          const f1 = await Promise.resolve(100).finally(() => { finRan++; return "ignored"; });
          let f2 = "";
          try {
            await Promise.reject("orig_err").finally(() => { finRan++; return "ignored"; });
          } catch (e) { f2 = String(e); }
          let f3 = "";
          try {
            await Promise.resolve(100).finally(() => { throw new Error("fin_override"); });
          } catch (e) { f3 = e.message; }

          // Synchronous thenable
          const thenable = { then(resolve) { resolve("from_thenable"); } };
          const th = await Promise.resolve(thenable);

          return [v1, v2, t1, t2, f1, f2, f3, finRan, th].join("|");
        }
        run().then(r => console.log(r));
        "#,
        "resolved_ext|rejected_ext|42|RangeError:sync_boom|100|orig_err|fin_override|2|from_thenable",
    );
}

#[test]
fn sec_f_14_typed_array_binary_protocol_codec_hot_jit() {
    assert_parity(
        "sec_f_14_typed_array_binary_protocol_codec_hot_jit",
        r#"
        const MAGIC = 0x4B4F4452; // "KODR"
        function checksum32(bytes, len) {
          let h = 0x811c9dc5;
          for (let i = 0; i < len; i++) {
            h ^= bytes[i];
            h = Math.imul(h, 0x01000193) >>> 0;
          }
          return h >>> 0;
        }
        function encodePacket(seq, amount, rate) {
          const buf = new ArrayBuffer(28);
          const dv = new DataView(buf);
          dv.setUint32(0, MAGIC, false);
          dv.setUint32(4, seq, true);
          dv.setBigInt64(8, amount, true);
          dv.setFloat64(16, rate, true);
          const crc = checksum32(new Uint8Array(buf, 0, 24), 24);
          dv.setUint32(24, crc, true);
          return buf;
        }
        function decodePacket(buf) {
          const dv = new DataView(buf);
          if (dv.getUint32(0, false) !== MAGIC) throw new Error("BAD_MAGIC");
          const expect = checksum32(new Uint8Array(buf, 0, 24), 24);
          if (dv.getUint32(24, true) !== expect) throw new Error("BAD_CRC");
          return {
            seq: dv.getUint32(4, true),
            amount: dv.getBigInt64(8, true),
            rate: dv.getFloat64(16, true),
          };
        }

        let sumAmount = 0n;
        let ok = 0;
        for (let i = 0; i < 200; i++) {
          const amt = BigInt(i - 100) * 1000000000n;
          const rate = 1.25 + i * 0.5;
          const pkt = encodePacket(i, amt, rate);
          const dec = decodePacket(pkt);
          if (dec.seq === i && dec.amount === amt && dec.rate === rate) ok++;
          sumAmount += dec.amount;
        }
        // sum_{i=0..199} (i - 100) = -100 + 0 = -100 (pairs cancel: -99..+99, leaving -100)
        // -100 * 1e9 = -100000000000n
        console.log([ok, sumAmount.toString()].join("|"));
        "#,
        "200|-100000000000",
    );
}

#[test]
fn sec_f_15_proxy_reactive_store_with_iterators_and_promises() {
    assert_parity(
        "sec_f_15_proxy_reactive_store_with_iterators_and_promises",
        r#"
        const dirty = new Set();
        let scheduled = false;
        const flushes = [];
        const backing = { k0: 0, k1: 0, k2: 0, k3: 0, k4: 0 };

        function scheduleFlush() {
          if (scheduled) return;
          scheduled = true;
          Promise.resolve().then(() => {
            scheduled = false;
            const snap = Iterator.from(dirty)
              .map(k => k + "=" + backing[k])
              .toArray();
            dirty.clear();
            flushes.push(snap.join(","));
          });
        }

        const store = new Proxy(backing, {
          set(t, prop, val, recv) {
            const prev = t[prop];
            const ok = Reflect.set(t, prop, val, recv);
            if (ok && prev !== val) {
              dirty.add(String(prop));
              scheduleFlush();
            }
            return ok;
          },
        });

        // 150 synchronous mutations across 5 keys coalesce into a single microtask flush!
        for (let i = 1; i <= 150; i++) {
          const key = "k" + ((i - 1) % 5);
          store[key] = store[key] + i;
        }
        // Sum for k_r (r=0..4): 30 terms: (r+1) + (r+6) + ... + (r+146)
        // = 30*(r+1) + 5*(29*30/2) = 30*(r+1) + 2175
        // k0=2205, k1=2235, k2=2265, k3=2295, k4=2325
        Promise.resolve().then(() => {
          console.log(flushes.length + "|" + flushes[0]);
        });
        "#,
        "1|k0=2205,k1=2235,k2=2265,k3=2295,k4=2325",
    );
}

// ============================================================================
// SECTION G (25 tests): `kodra-ts` TypeScript Stripper & Execution Torture
// ============================================================================

#[test]
fn sec_g_01_interfaces_type_aliases_unions_intersections_mapped_conditional() {
    assert_ts_parity(
        "sec_g_01_interfaces_type_aliases_unions_intersections_mapped_conditional",
        r#"
        interface Identifiable {
          readonly id: string;
        }
        interface Auditable extends Identifiable {
          createdAt: number;
          [extra: string]: unknown;
        }
        interface Transformer {
          <T>(input: T): T;
          new (seed: number): { value: number };
        }
        type Nullable<T> = T | null | undefined;
        type EventName<K extends string> = `on${Capitalize<K>}`;
        type DeepMutable<T> = { -readonly [K in keyof T as Exclude<K, `_${string}`>]-?: T[K] };
        type UnwrapArray<T> = T extends readonly (infer U)[] ? U : T;
        type Combined = Auditable & { tags: readonly string[] };
        type Mode = | "fast" | "safe" | "turbo";

        const rec: Combined = { id: "ord_1", createdAt: 1700000, tags: ["sp", "vip"] };
        const mode: Mode = "turbo";
        const unwrapped: UnwrapArray<number[]> = 42;
        const ev: EventName<"click"> = "onClick";
        const maybe: Nullable<string> = "ok";
        console.log([rec.id, rec.createdAt, rec.tags.join(","), mode, unwrapped, ev, maybe].join("|"));
        "#,
        "ord_1|1700000|sp,vip|turbo|42|onClick|ok",
        true,
    );
}

#[test]
fn sec_g_02_generic_functions_and_arrow_functions_with_constraints() {
    assert_ts_parity(
        "sec_g_02_generic_functions_and_arrow_functions_with_constraints",
        r#"
        function identity<T>(x: T): T {
          return x;
        }
        function pluck<T extends Record<string, number>, K extends keyof T = keyof T>(
          obj: T,
          key: K,
        ): T[K] {
          return obj[key];
        }
        const wrap = <T,>(x: T): [T] => [x];
        const pair = <A extends string, B extends number>(a: A, b: B): [A, B] => [a, b];

        let acc: number = 0;
        for (let i: number = 0; i < 250; i++) {
          const w = wrap<number>(identity<number>(i));
          acc += w[0];
        }
        // sum_{i=0..249} i = 249 * 250 / 2 = 31125
        const p = pair("score", pluck({ score: 99, bonus: 1 }, "score"));
        console.log([acc, p[0], p[1]].join("|"));
        "#,
        "31125|score|99",
        true,
    );
}

#[test]
fn sec_g_03_generic_classes_and_nested_generic_calls() {
    assert_ts_parity(
        "sec_g_03_generic_classes_and_nested_generic_calls",
        r#"
        class Box<T extends { id: string }> {
          value: T;
          constructor(value: T) {
            this.value = value;
          }
          map<R extends { id: string }>(fn: (v: T) => R): Box<R> {
            return new Box<R>(fn(this.value));
          }
        }

        function countNested<M extends Map<string, number[]>>(m: M): number {
          let total: number = 0;
          for (const arr of m.values()) {
            for (const n of arr) total += n;
          }
          return total;
        }

        const b1 = new Box<{ id: string; n: number }>({ id: "A", n: 10 });
        const b2 = b1.map<{ id: string; n: number; doubled: number }>(v => ({
          id: v.id + "2",
          n: v.n,
          doubled: v.n * 2,
        }));

        const mp = new Map<string, number[]>([
          ["x", [1, 2, 3]],
          ["y", [4, 5, 6]],
        ]);
        const sum = countNested<Map<string, number[]>>(mp);
        console.log([b2.value.id, b2.value.doubled, sum].join("|"));
        "#,
        "A2|20|21",
        true,
    );
}

#[test]
fn sec_g_04_generics_vs_comparisons_disambiguation_torture() {
    assert_ts_parity(
        "sec_g_04_generics_vs_comparisons_disambiguation_torture",
        r#"
        function id<T>(x: T): T { return x; }
        function cmpTwo(x: boolean, y: boolean): string { return x + ":" + y; }

        const a: number = 5;
        const b: number = 10;
        const c: number = 20;
        const d: number = 15;
        const arr: number[] = [1, 2, 3, 4];

        const r1: boolean = a < b && c > d;
        const r2: string = cmpTwo(a < b, c > d + 1);
        const r3: number = a < b ? 100 : 200;
        const r4: boolean = arr[0] < arr[1] && arr[2] > arr[1];
        const r5: boolean = a < (b >> 1) || a === (b >> 1);
        const r6: boolean = id<number>(10) < id<number>(20) && id<number>(30) > id<number>(25);

        console.log([r1, r2, r3, r4, r5, r6].join("|"));
        "#,
        "true|true:true|100|true|true|true",
        true,
    );
}

#[test]
fn sec_g_05_as_type_as_const_and_satisfies_expressions() {
    assert_ts_parity(
        "sec_g_05_as_type_as_const_and_satisfies_expressions",
        r#"
        type Palette = Record<"primary" | "accent", number>;
        const palette = {
          primary: 0x112233,
          accent: 0x445566,
        } as const satisfies Palette;

        const tuple = [10, "ok", true] as const;
        const raw: unknown = 25;
        const num = (raw as number) + (17 satisfies number);
        const doubleCast = ("7" as unknown as string).padStart(3, "0");

        const cfg = ({ a: 1, b: 2 } as const satisfies Record<string, number>);
        console.log([
          palette.primary.toString(16),
          palette.accent.toString(16),
          tuple[0] + ":" + tuple[1] + ":" + tuple[2],
          num,
          doubleCast,
          cfg.a + cfg.b,
        ].join("|"));
        "#,
        "112233|445566|10:ok:true|42|007|3",
        true,
    );
}

#[test]
fn sec_g_06_non_null_assertions_chained_vs_not_equal_operators() {
    assert_ts_parity(
        "sec_g_06_non_null_assertions_chained_vs_not_equal_operators",
        r#"
        interface Service {
          inner?: {
            compute?: (x: number) => number;
          };
        }
        const svc: Service | null = {
          inner: {
            compute: (x: number): number => x * 3,
          },
        };
        const arr: (number | undefined)[] = [10, 20, 30];
        const x: number | null = 7;
        const y: number | undefined = 8;

        const chained: number = svc!.inner!.compute!(5);
        const sumAssert: number = x! + y! + arr[1]!;
        const ne1: boolean = x != y;
        const ne2: boolean = x! !== y!;
        const bang1: boolean = !false;
        const bang2: boolean = !!x;

        console.log([chained, sumAssert, ne1, ne2, bang1, bang2].join("|"));
        "#,
        "15|35|true|true|true|true",
        true,
    );
}

#[test]
fn sec_g_07_numeric_enum_autoincrement_reverse_mapping_bitflags() {
    assert_ts_parity(
        "sec_g_07_numeric_enum_autoincrement_reverse_mapping_bitflags",
        r#"
        enum Step {
          Init,
          Loading,
          Ready = 10,
          Done,
          Failed = -1,
          Retry,
        }
        enum Perm {
          None = 0,
          Read = 1 << 0,
          Write = 1 << 1,
          Exec = 1 << 2,
          ReadWrite = Read | Write,
          All = Read | Write | Exec,
        }

        console.log([
          Step.Init, Step.Loading, Step.Ready, Step.Done, Step.Failed, Step.Retry,
          Step[Step.Ready], Step[Step.Done], Step[0],
          Perm.Read, Perm.Write, Perm.Exec, Perm.ReadWrite, Perm.All, Perm[Perm.All],
        ].join("|"));
        "#,
        "0|1|10|11|-1|0|Ready|Done|Retry|1|2|4|3|7|All",
        false,
    );
}

#[test]
fn sec_g_08_string_enum_mixed_enum_and_computed_members() {
    assert_ts_parity(
        "sec_g_08_string_enum_mixed_enum_and_computed_members",
        r#"
        let evalCount = 0;
        function nextCode(): number {
          evalCount++;
          return evalCount * 10;
        }
        enum Status {
          Open = "OPEN",
          "in-progress" = "IN_PROGRESS",
          Closed = "CLOSED",
        }
        enum Mixed {
          No = 0,
          Yes = "YES",
          Code = nextCode(),
        }
        // String enum members MUST NOT get reverse mappings!
        const noReverse = (Status as Record<string, unknown>)["OPEN"] === undefined;
        const hasNumReverse = Mixed[0] === "No" && Mixed[10] === "Code";

        console.log([
          Status.Open,
          Status["in-progress"],
          Status.Closed,
          noReverse,
          Mixed.No,
          Mixed.Yes,
          Mixed.Code,
          evalCount,
          hasNumReverse,
        ].join("|"));
        "#,
        "OPEN|IN_PROGRESS|CLOSED|true|0|YES|10|1|true",
        false,
    );
}

#[test]
fn sec_g_09_const_enum_and_block_scoped_enum_shadowing() {
    assert_ts_parity(
        "sec_g_09_const_enum_and_block_scoped_enum_shadowing",
        r#"
        const enum FastFlag {
          Off = 0,
          On = 1,
          Auto = 2,
        }
        enum Local {
          A = 1,
          B = 2,
        }
        let innerSum = 0;
        {
          enum Local {
            A = 100,
            B = 200,
          }
          innerSum = Local.A + Local.B;
        }
        const outerSum = Local.A + Local.B;
        console.log([FastFlag.Off, FastFlag.On, FastFlag.Auto, innerSum, outerSum].join("|"));
        "#,
        "0|1|2|300|3",
        false,
    );
}

#[test]
fn sec_g_10_abstract_class_and_access_modifiers() {
    assert_ts_parity(
        "sec_g_10_abstract_class_and_access_modifiers",
        r#"
        abstract class Shape {
          public abstract readonly kind: string;
          protected scale: number = 1;
          public abstract area(): number;
          public describe(): string {
            return this.kind + ":" + (this.area() * this.scale);
          }
        }
        class Rect extends Shape {
          public override readonly kind: string = "rect";
          private width: number;
          private height: number;
          public constructor(w: number, h: number, scale: number) {
            super();
            this.width = w;
            this.height = h;
            this.scale = scale;
          }
          public override area(): number {
            return this.width * this.height;
          }
          public static unit(): Rect {
            return new Rect(1, 1, 1);
          }
        }
        const r = new Rect(4, 5, 2);
        const u = Rect.unit();
        console.log([r.describe(), u.describe(), r instanceof Shape, r instanceof Rect].join("|"));
        "#,
        "rect:40|rect:1|true|true",
        true,
    );
}

#[test]
fn sec_g_11_constructor_parameter_properties_and_defaults() {
    let ts_src = r#"
class BaseEntity {
  constructor(public readonly id: string) {}
}
class Account extends BaseEntity {
  constructor(
    id: string,
    private count: number = 0,
    protected readonly tag: string = "std",
  ) {
    super(id);
  }
  bump(n: number): number {
    this.count += n;
    return this.count;
  }
  summary(): string {
    return this.id + ":" + this.count + ":" + this.tag;
  }
}
const a1 = new Account("acc_1");
const a2 = new Account("acc_2", 10, "vip");
a1.bump(5);
a2.bump(7);
console.log(a1.summary() + "|" + a2.summary());
"#;
    let out = assert_ts_parity(
        "sec_g_11_constructor_parameter_properties_and_defaults",
        ts_src,
        "acc_1:5:std|acc_2:17:vip",
        false,
    );
    let orig_pos = ts_src.find("console.log").unwrap() as u32;
    let exec_pos = out.code.find("console.log").unwrap() as u32;
    assert_eq!(out.map_offset(exec_pos), orig_pos);
    assert_eq!(
        out.map_span(TsSpan::new(exec_pos, exec_pos + 11)),
        TsSpan::new(orig_pos, orig_pos + 11)
    );
}

#[test]
fn sec_g_12_definite_assignment_and_optional_class_fields() {
    assert_ts_parity(
        "sec_g_12_definite_assignment_and_optional_class_fields",
        r#"
        class Profile {
          name!: string;
          nick?: string;
          readonly code: number = 42;
          declare ambientMeta: Record<string, unknown>;
          #secret: number = 7;

          constructor(name: string, nick?: string) {
            this.init(name, nick);
          }
          private init(name: string, nick?: string): void {
            this.name = name;
            if (nick !== undefined) this.nick = nick;
          }
          public readout(): string {
            return [this.name, this.nick ?? "none", this.code, this.#secret, "ambientMeta" in this].join(":");
          }
        }
        const p1 = new Profile("Ana", "Aninha");
        const p2 = new Profile("Bruno");
        console.log(p1.readout() + "|" + p2.readout());
        "#,
        "Ana:Aninha:42:7:false|Bruno:none:42:7:false",
        true,
    );
}

#[test]
fn sec_g_13_function_overloads_top_level_and_class_methods() {
    assert_ts_parity(
        "sec_g_13_function_overloads_top_level_and_class_methods",
        r#"
        function convert(x: string): number;
        function convert(x: number): string;
        function convert(x: string | number): number | string {
          return typeof x === "string" ? Number(x) * 2 : "N=" + x;
        }

        class Formatter {
          format(v: number): string;
          format(v: string, upper: boolean): string;
          format(v: number | string, upper?: boolean): string {
            if (typeof v === "number") return v.toFixed(1);
            return upper ? v.toUpperCase() : v;
          }
          static async load(id: number): Promise<string>;
          static async load(id: string): Promise<string>;
          static async load(id: number | string): Promise<string> {
            return "loaded:" + String(id);
          }
        }

        const f = new Formatter();
        Formatter.load(99).then(res => {
          console.log([
            convert("21"),
            convert(7),
            f.format(3.5),
            f.format("kodra", true),
            res,
          ].join("|"));
        });
        "#,
        "42|N=7|3.5|KODRA|loaded:99",
        true,
    );
}

#[test]
fn sec_g_14_explicit_this_parameter_stripping() {
    assert_ts_parity(
        "sec_g_14_explicit_this_parameter_stripping",
        r#"
        interface Counter {
          val: number;
        }
        function reset(this: Counter): void {
          this.val = 0;
        }
        function add(this: Counter, delta: number): number {
          this.val += delta;
          return this.val;
        }
        function addMany(this: Counter, first: number, ...rest: number[]): number {
          this.val += first;
          for (const n of rest) this.val += n;
          return this.val;
        }

        const c: Counter = { val: 50 };
        reset.call(c);
        const a = add.call(c, 10);
        const b = addMany.apply(c, [5, 1, 2, 3]);
        console.log([a, b, c.val, reset.length, add.length].join("|"));
        "#,
        "10|21|21|0|1",
        true,
    );
}

#[test]
fn sec_g_15_type_predicates_and_assertion_functions() {
    assert_ts_parity(
        "sec_g_15_type_predicates_and_assertion_functions",
        r#"
        interface User {
          name: string;
          age: number;
        }
        function isNonNull<T>(v: T | null | undefined): v is T {
          return v !== null && v !== undefined;
        }
        function isUser(x: unknown): x is User {
          return typeof x === "object" && x !== null && typeof (x as User).name === "string" && typeof (x as User).age === "number";
        }
        function assertString(x: unknown): asserts x is string {
          if (typeof x !== "string") throw new TypeError("expected string");
        }
        function assert(cond: unknown, msg: string): asserts cond {
          if (!cond) throw new Error(msg);
        }

        const raw: unknown[] = [null, { name: "Ana", age: 30 }, undefined, "bad", { name: "Leo", age: 25 }];
        const users = raw.filter(isNonNull).filter(isUser);
        const s: unknown = "valid";
        assertString(s);
        assert(users.length === 2, "must have 2");

        let assertErr = "";
        try { assertString(123); } catch (e) { assertErr = (e as Error).name; }

        console.log([
          users.map(u => u.name + ":" + u.age).join(","),
          s.toUpperCase(),
          assertErr,
        ].join("|"));
        "#,
        "Ana:30,Leo:25|VALID|TypeError",
        true,
    );
}

#[test]
fn sec_g_16_import_type_and_export_type_erasure() {
    assert_ts_parity(
        "sec_g_16_import_type_and_export_type_erasure",
        r#"
        import type { Order, LineItem as Item } from "./models";
        import type DefaultSchema from "./schema";
        import type * as TypesNS from "./types";

        export type OrderId = string;
        export interface Summary {
          count: number;
          total: number;
        }
        export type { Order, Item };
        export type * from "./reexports";

        const id: OrderId = "ORD-77";
        const summary: Summary = { count: 3, total: 450 };
        console.log(id + "|" + summary.count + "|" + summary.total);
        "#,
        "ORD-77|3|450",
        true,
    );
}

#[test]
fn sec_g_17_declare_statements_const_function_class_type_interface() {
    assert_ts_parity(
        "sec_g_17_declare_statements_const_function_class_type_interface",
        r#"
        declare const HOST_VERSION: string;
        declare let hostTicks: number;
        declare function hostEmit(topic: string, payload: unknown): void;
        declare async function hostFetch(url: string): Promise<string>;
        declare class ExternalBridge {
          connect(timeoutMs: number): void;
        }
        declare abstract class AbstractRemote {
          abstract ping(): boolean;
        }
        declare type WireId = string;
        declare interface WireEnvelope {
          id: WireId;
          seq: number;
        }
        declare enum AmbientFlag {
          Off = 0,
          On = 1,
        }
        declare module "virtual-host" {
          export function version(): string;
        }

        // Runtime code must run cleanly with zero ambient leaks!
        const hasHostVer = typeof HOST_VERSION;
        const env: WireEnvelope = { id: "env_1", seq: 7 };
        console.log([hasHostVer, env.id, env.seq].join("|"));
        "#,
        "undefined|env_1|7",
        true,
    );
}

#[test]
fn sec_g_18_regex_literal_after_type_annotation_as_and_return() {
    assert_ts_parity(
        "sec_g_18_regex_literal_after_type_annotation_as_and_return",
        r#"
        const slashRe: RegExp = /foo\/bar/gi;
        const satRe: RegExp = /item-(\d+)/g satisfies RegExp;

        function stripAccents(input: unknown): string {
          return (input as string).normalize("NFKD").replace(/[\u0300-\u036f]/g, "");
        }
        function makeRe(): RegExp {
          return /^ok-\d+$/;
        }
        const pickRe = (flag: boolean): RegExp => (flag ? /yes\/1/ : /no\/0/);

        const m1 = slashRe.test("FOO/BAR");
        const m2 = [..."item-10 item-20".matchAll(satRe)].map(m => m[1]).join(",");
        const m3 = stripAccents("São Café Açaí");
        const m4 = makeRe().test("ok-42");
        const m5 = pickRe(true).test("yes/1") + ":" + pickRe(false).test("no/0");

        console.log([m1, m2, m3, m4, m5].join("|"));
        "#,
        "true|10,20|Sao Cafe Acai|true|true:true",
        true,
    );
}

#[test]
fn sec_g_19_division_after_non_null_assertion_and_as_type() {
    assert_ts_parity(
        "sec_g_19_division_after_non_null_assertion_and_as_type",
        r#"
        const a: number | null = 100;
        const b: number | undefined = 4;
        const arr: (number | null)[] = [80, 16];
        function getForty(): number | null { return 40; }

        const d1: number = a! / b!;
        const d2: number = arr[0]! / 2;
        const d3: number = getForty()! / 5;
        const d4: number = (a as number) / 2;
        const d5: number = (a as number) / (b as number) / 5;
        const d6: number = (arr[1]! as number) / (2 satisfies number);

        console.log([d1, d2, d3, d4, d5, d6].join("|"));
        "#,
        "25|40|8|50|5|8",
        true,
    );
}

#[test]
fn sec_g_20_diagnostics_dts_e2003_and_tsx_e2002_and_path_helpers() {
    assert!(is_ts_path("order.ts"));
    assert!(is_ts_path("order.mts"));
    assert!(is_ts_path("order.cts"));
    assert!(!is_ts_path("types.d.ts"));
    assert!(!is_ts_path("App.tsx"));
    assert!(is_dts_path("types.d.ts"));
    assert!(is_dts_path("api.d.mts"));
    assert!(is_dts_path("legacy.d.cts"));
    assert!(is_tsx_path("App.tsx"));
    assert!(is_tsx_path("Widget.jsx"));

    for dts in ["types.d.ts", "api.d.mts", "legacy.d.cts"] {
        let err = strip_typescript_with_options(
            "export interface User { id: string; }",
            &StripOptions {
                filename: Some(dts.to_owned()),
            },
        )
        .expect_err("expected .d.ts to be rejected");
        assert_eq!(err.code, "KODRA_E2003", "unexpected error code for {dts}: {err}");
    }

    for tsx in ["App.tsx", "Widget.jsx"] {
        let err = strip_typescript_with_options(
            "const view = <div>hi</div>;",
            &StripOptions {
                filename: Some(tsx.to_owned()),
            },
        )
        .expect_err("expected .tsx/.jsx to be rejected");
        assert_eq!(err.code, "KODRA_E2002", "unexpected error code for {tsx}: {err}");
    }

    let dec_err = strip_typescript("@sealed\nclass X {}")
        .expect_err("expected decorator to be rejected");
    assert_eq!(dec_err.code, "KODRA_E2002");

    let imp_eq_err = strip_typescript("import Foo = require(\"foo\");")
        .expect_err("expected `import =` to be rejected");
    assert_eq!(imp_eq_err.code, "KODRA_E2002");
}

#[test]
fn sec_g_21_offset_mapping_and_line_preservation_stress() {
    let ts_src = r#"// Header comment
interface Meta { tag: string; }
enum First { A = 1, B = 2 }
/* Multi-line
   comment block */
class Holder {
  constructor(public readonly a: number, private b: number = 5) {}
  total(): number { return this.a + this.b; }
}
const enum Second { X = 10, Y = 20 }
type Pair = [number, number];
const marker_one: number = First.A + First.B;
const holder = new Holder(marker_one, Second.X);
const marker_two: Pair = [holder.total(), Second.Y];
console.log(marker_two.join(":"));
"#;
    let out = assert_ts_parity(
        "sec_g_21_offset_mapping_and_line_preservation_stress",
        ts_src,
        "13:20",
        false,
    );
    assert!(out.has_ts_syntax);
    for needle in ["marker_one", "marker_two", "console.log"] {
        let orig = ts_src.find(needle).unwrap() as u32;
        let exec = out.code.find(needle).unwrap() as u32;
        assert_eq!(out.map_offset(exec), orig, "offset map mismatch for {needle}");
        assert_eq!(
            out.map_span(TsSpan::new(exec, exec + needle.len() as u32)),
            TsSpan::new(orig, orig + needle.len() as u32),
            "span map mismatch for {needle}"
        );
    }
}

#[test]
fn sec_g_22_ts_destructuring_typed_params_defaults_rest_and_tuples() {
    assert_ts_parity(
        "sec_g_22_ts_destructuring_typed_params_defaults_rest_and_tuples",
        r#"
        type LineInput = {
          price: number;
          qty?: number;
          tax: { rate: number };
          extras?: readonly number[];
        };
        type Tuple = [first: number, skipped: string, third?: number, ...rest: number[]];

        function calcLine({ price, qty = 2, tax: { rate }, extras = [] }: LineInput): number {
          let extraSum: number = 0;
          for (const e of extras) extraSum += e;
          return Math.round((price * qty + extraSum) * (1 + rate));
        }

        const tuple: Tuple = [10, "skip", undefined, 4, 5, 6];
        const [first, , third = 30, ...rest]: Tuple = tuple;

        let hotTotal: number = 0;
        for (let i: number = 0; i < 200; i++) {
          hotTotal += calcLine({ price: 50, tax: { rate: 0.1 }, extras: [10] }); // (100+10)*1.1 = 121
        }
        const opt: { a?: { b?: number } } = {};
        const fallback: number = opt?.a?.b ?? 77;
        console.log([first, third, rest.join(","), hotTotal, fallback].join("|"));
        "#,
        "10|30|4,5,6|24200|77",
        true,
    );
}

#[test]
fn sec_g_23_ts_async_await_typed_promises_and_generics_hot() {
    assert_ts_parity(
        "sec_g_23_ts_async_await_typed_promises_and_generics_hot",
        r#"
        type Result<T, E = string> =
          | { readonly ok: true; readonly value: T }
          | { readonly ok: false; readonly error: E };

        async function safeCompute<T>(fn: () => Promise<T>): Promise<Result<T>> {
          try {
            const value: T = await fn();
            return { ok: true, value };
          } catch (err: unknown) {
            const msg: string = err instanceof Error ? err.message : String(err);
            return { ok: false, error: msg };
          }
        }

        async function main(): Promise<string> {
          const jobs: Promise<Result<number>>[] = [];
          for (let i: number = 0; i < 60; i++) {
            const n = i;
            jobs.push(safeCompute<number>(async () => {
              const v = await Promise.resolve(n);
              if (v % 10 === 0) throw new Error("SKIP_" + v);
              return v * 2;
            }));
          }
          const results: Result<number>[] = await Promise.all(jobs);
          let okCount: number = 0;
          let errCount: number = 0;
          let sum: number = 0;
          for (const r of results) {
            if (r.ok) { okCount++; sum += r.value; }
            else { errCount++; }
          }
          // sum_{i=0..59} i = 1770; skipped multiples of 10: 0+10+20+30+40+50 = 150
          // remaining sum = 1620 -> *2 = 3240
          return [okCount, errCount, sum].join("|");
        }
        main().then((s: string) => console.log(s));
        "#,
        "54|6|3240",
        true,
    );
}

#[test]
fn sec_g_24_ts_full_convex_amagejumpy_order_engine_e2e() {
    assert_ts_parity(
        "sec_g_24_ts_full_convex_amagejumpy_order_engine_e2e",
        r#"
        import type { DocId } from "./convex_types";

        enum OrderStatus {
          Draft = "DRAFT",
          Confirmed = "CONFIRMED",
        }
        const enum TaxMode {
          Exempt = 0,
          Standard = 500,
          High = 1000,
        }
        interface DraftLine {
          readonly sku: string;
          readonly title: string;
          readonly unitCents: bigint;
          readonly qty: bigint;
          readonly discountPct: bigint;
          readonly taxMode: TaxMode;
        }
        interface PricedLine {
          readonly sku: string;
          readonly normTitle: string;
          readonly netCents: bigint;
          readonly ipiCents: bigint;
          readonly totalCents: bigint;
        }
        type OrderSummary = {
          readonly status: OrderStatus;
          readonly lineCount: number;
          readonly net: string;
          readonly ipi: string;
          readonly grandTotal: string;
        };

        const CONFIG = {
          currency: "BRL",
          maxLines: 500,
        } as const satisfies { readonly currency: string; readonly maxLines: number };

        class OrderPricer<T extends DraftLine> {
          constructor(public readonly uf: string, private readonly status: OrderStatus = OrderStatus.Draft) {}

          private normalizeText(s: string): string {
            return s.normalize("NFKD").replace(/[\u0300-\u036f]/g, "").toLowerCase();
          }

          public priceOne(line: T): PricedLine {
            const gross: bigint = line.unitCents * line.qty;
            const netCents: bigint = (gross * (100n - line.discountPct)) / 100n;
            const ipiCents: bigint = (netCents * BigInt(line.taxMode)) / 10000n;
            return {
              sku: line.sku,
              normTitle: this.normalizeText(line.title),
              netCents,
              ipiCents,
              totalCents: netCents + ipiCents,
            };
          }

          public async previewOrder(lines: readonly T[]): Promise<OrderSummary> {
            const priced: PricedLine[] = [];
            let sumNet: bigint = 0n;
            let sumIpi: bigint = 0n;
            const bySku = new Map<string, bigint>();
            for (let i: number = 0; i < lines.length; i++) {
              const p = await Promise.resolve(this.priceOne(lines[i]!));
              priced.push(p);
              sumNet += p.netCents;
              sumIpi += p.ipiCents;
              bySku.set(p.sku, (bySku.get(p.sku) ?? 0n) + p.totalCents);
            }
            const fmt = (c: bigint): string => {
              const s = c.toString().padStart(3, "0");
              return s.slice(0, -2) + "." + s.slice(-2);
            };
            return {
              status: this.status,
              lineCount: priced.length,
              net: fmt(sumNet),
              ipi: fmt(sumIpi),
              grandTotal: fmt(sumNet + sumIpi),
            };
          }
        }

        const draftLines: DraftLine[] = [];
        for (let i: number = 0; i < 60; i++) {
          const m = i % 3;
          if (m === 0) {
            draftLines.push({ sku: "A" + i, title: "Café São José", unitCents: 10000n, qty: 2n, discountPct: 10n, taxMode: TaxMode.Standard });
          } else if (m === 1) {
            draftLines.push({ sku: "B" + i, title: "Pão de Açúcar", unitCents: 5000n, qty: 3n, discountPct: 0n, taxMode: TaxMode.Exempt });
          } else {
            draftLines.push({ sku: "C" + i, title: "Cachaça Ouro", unitCents: 8000n, qty: 1n, discountPct: 5n, taxMode: TaxMode.High });
          }
        }

        const pricer = new OrderPricer<DraftLine>("SP", OrderStatus.Confirmed);
        // Hot loop 200 iters for JIT warmup
        let hotAcc: bigint = 0n;
        for (let iter: number = 0; iter < 200; iter++) {
          hotAcc += pricer.priceOne(draftLines[0]!).totalCents;
        }
        pricer.previewOrder(draftLines).then((summary: OrderSummary) => {
          console.log([
            CONFIG.currency,
            pricer.uf,
            summary.status,
            summary.lineCount,
            summary.net,
            summary.ipi,
            summary.grandTotal,
            hotAcc.toString(),
          ].join("|"));
        });
        "#,
        "BRL|SP|CONFIRMED|60|8120.00|332.00|8452.00|3780000",
        false,
    );
}

#[test]
fn sec_g_25_ts_full_convex_validator_and_drilldown_e2e() {
    assert_ts_parity(
        "sec_g_25_ts_full_convex_validator_and_drilldown_e2e",
        r#"
        enum ErrorCode {
          Ok = 0,
          InvalidAmount = 1,
          MissingSeller = 2,
        }
        interface SaleRecord {
          readonly id: string;
          readonly seller: string;
          readonly amount: number;
        }
        interface ValidationCtx {
          strict: boolean;
          rejected: number;
        }
        abstract class BaseValidator<T> {
          public abstract validate(this: ValidationCtx, rec: unknown): ErrorCode;
          public abstract isValid(rec: unknown): rec is T;
        }

        function formatMoney(v: number): string;
        function formatMoney(v: number, prefix: string): string;
        function formatMoney(v: number, prefix?: string): string {
          return (prefix ?? "") + v.toFixed(2);
        }

        class SaleValidator extends BaseValidator<SaleRecord> {
          public override isValid(rec: unknown): rec is SaleRecord {
            if (typeof rec !== "object" || rec === null) return false;
            const r = rec as SaleRecord;
            return typeof r.id === "string" && typeof r.seller === "string" && typeof r.amount === "number" && r.amount > 0;
          }
          public override validate(this: ValidationCtx, rec: unknown): ErrorCode {
            const r = rec as Partial<SaleRecord>;
            if (!r || typeof r.seller !== "string" || r.seller.length === 0) {
              this.rejected++;
              return ErrorCode.MissingSeller;
            }
            if (typeof r.amount !== "number" || r.amount <= 0) {
              this.rejected++;
              return ErrorCode.InvalidAmount;
            }
            return ErrorCode.Ok;
          }
        }

        const sellers = ["Érico", "Bruno", "Ágata"] as const satisfies readonly string[];
        const ctx: ValidationCtx = { strict: true, rejected: 0 };
        const validator = new SaleValidator();
        const totals = new Map<string, number>();
        const counts = new Map<string, number>();

        for (let i: number = 0; i < 300; i++) {
          const rec: SaleRecord = {
            id: "S" + i,
            seller: sellers[i % 3]!,
            amount: i % 10 === 0 ? -50 : 1000,
          };
          const code = validator.validate.call(ctx, rec);
          if (code === ErrorCode.Ok && validator.isValid(rec)) {
            totals.set(rec.seller, (totals.get(rec.seller) ?? 0) + rec.amount);
            counts.set(rec.seller, (counts.get(rec.seller) ?? 0) + 1);
          }
        }

        const coll = new Intl.Collator("pt-BR", { sensitivity: "base" });
        const orderedSellers = [...totals.keys()].sort(coll.compare);
        let grandTotal: number = 0;
        for (const v of totals.values()) grandTotal += v;

        console.log([
          ctx.rejected,
          orderedSellers.join(","),
          orderedSellers.map(s => counts.get(s)).join(","),
          formatMoney(grandTotal, "R$"),
          ErrorCode[ErrorCode.InvalidAmount],
        ].join("|"));
        "#,
        "30|Ágata,Bruno,Érico|90,90,90|R$270000.00|InvalidAmount",
        false,
    );
}

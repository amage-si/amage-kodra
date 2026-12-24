// Blind Real-World Suite B5: Unmodified papaparse@5.7.2 RFC-4180 CSV parsing, typed ETL & unparse round-trip
import Papa from "./vendor/papaparse.mjs";

function fnv1a(str, seed = 2166136261) {
  let h = seed >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}

function buildRealisticCsv(rows) {
  const cities = ["São Paulo, SP", "New York, NY", "Berlin, DE", "Tokyo, JP", "Lisbon, PT"];
  const categories = ["hardware", "software", "logistics", "consulting", "support"];
  const lines = ["order_id,customer,city,category,qty,unit_price,express,notes"];

  for (let i = 0; i < rows; i++) {
    const city = cities[i % cities.length];
    const cat = categories[(i * 3) % categories.length];
    const qty = 1 + (i % 15);
    const price = ((1990 + (i * 73) % 45000) / 100).toFixed(2);
    const express = i % 3 === 0 ? "true" : "false";
    const customer = i % 4 === 0 ? `"Acme ""Global"" #${i}"` : `Client_${i}`;
    let note;
    if (i % 11 === 0) {
      note = `"Line A for #${i}\nLine B: ""priority"", check dock ${i % 9}"`;
    } else if (i % 5 === 0) {
      note = `"Fragile, handle with care; ref=${1000 + i}"`;
    } else if (i % 7 === 0) {
      note = "";
    } else {
      note = `standard-shipment-${i % 50}`;
    }
    lines.push(`ORD-${100000 + i},${customer},"${city}",${cat},${qty},${price},${express},${note}`);
  }
  return lines.join("\n") + "\n";
}

const CSV_TEXT = buildRealisticCsv(480);

function runCsvEtl(rounds) {
  let parsedRows = 0;
  let errorRows = 0;
  let expressCount = 0;
  let totalCents = 0;
  let unparsedBytes = 0;
  let roundTripOk = 0;
  let hash = 2166136261;

  for (let r = 0; r < rounds; r++) {
    const res = Papa.parse(CSV_TEXT, {
      header: true,
      dynamicTyping: true,
      skipEmptyLines: true,
    });
    parsedRows += res.data.length;
    errorRows += res.errors.length;

    const exportBatch = [];
    for (let i = 0; i < res.data.length; i++) {
      const row = res.data[i];
      if (row.express === true) expressCount++;
      const cents = Math.round(row.qty * row.unit_price * 100);
      totalCents += cents;
      if ((i & 7) === 0) {
        exportBatch.push({
          order_id: row.order_id,
          customer: row.customer,
          city: row.city,
          total_cents: cents,
          notes: row.notes == null ? "" : String(row.notes),
        });
      }
    }

    const outCsv = Papa.unparse(exportBatch, { quotes: false, newline: "\n" });
    unparsedBytes += outCsv.length;
    hash = fnv1a(outCsv, hash);

    if (r === 0) {
      const check = Papa.parse(outCsv, { header: true, dynamicTyping: true, skipEmptyLines: true });
      if (check.errors.length === 0 && check.data.length === exportBatch.length) {
        roundTripOk = check.data.length;
      }
    }
  }

  return `rows=${parsedRows},err=${errorRows},exp=${expressCount},cents=${totalCents},out=${unparsedBytes},rt=${roundTripOk},h=${hash.toString(16)}`;
}

// Warmup
runCsvEtl(1);

const t0 = performance.now();
const checksum = runCsvEtl(36);
const t1 = performance.now();
console.log("B5_papaparse_csv_etl", checksum, (t1 - t0).toFixed(2) + "ms");

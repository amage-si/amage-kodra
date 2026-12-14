// Benchmark 13: Heavy string manipulation, slug normalization, split/join & HTML template rendering
const ROWS = [];
for (let i = 0; i < 4000; i++) {
  ROWS.push({
    id: i,
    title: "  Produto Especial #" + i + " — Promoção & Entrega <Rápida>  ",
    tags: "eletronicos, casa, oferta-dia, amage-" + (i % 25),
    price: (19.9 + (i % 300) * 1.25).toFixed(2),
  });
}

function escapeHtml(s) {
  return s
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function renderCatalog(rows, passes) {
  let checksum = 0;
  for (let p = 0; p < passes; p++) {
    const parts = [];
    for (let i = 0; i < rows.length; i++) {
      const r = rows[i];
      const clean = escapeHtml(r.title.trim());
      const slug = r.title
        .trim()
        .toLowerCase()
        .split(" ")
        .filter((w) => w.length > 0)
        .join("-");
      const tagList = r.tags
        .split(",")
        .map((t) => t.trim())
        .filter((t) => t.startsWith("amage-") || t === "oferta-dia")
        .join("|");
      parts.push(`<li data-id="${r.id}" data-slug="${slug}"><b>${clean}</b> <span>R$ ${r.price}</span> <em>${tagList}</em></li>`);
    }
    const html = "<ul>" + parts.join("") + "</ul>";
    checksum += html.length + html.indexOf("data-id=\"3999\"");
  }
  return checksum;
}

// Warmup
renderCatalog(ROWS.slice(0, 200), 1);

const t0 = performance.now();
const res = renderCatalog(ROWS, 5);
const t1 = performance.now();
console.log("string_template_builder", res, (t1 - t0).toFixed(2) + "ms");

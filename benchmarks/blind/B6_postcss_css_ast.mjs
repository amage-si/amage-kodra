// Blind Real-World Suite B6: Unmodified postcss@8.5.35 CSS lexing, AST parsing, transformation & serialization
import postcss from "./vendor/postcss.mjs";

function fnv1a(str, seed = 2166136261) {
  let h = seed >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}

function buildStylesheet(components) {
  const chunks = [];
  chunks.push(`
:root {
  --brand-primary: #2563eb;
  --brand-surface: #0f172a;
  --radius-md: 12px;
  --space-unit: 8px;
}
@keyframes fadeSlide {
  0% { opacity: 0; transform: translateY(8px); }
  100% { opacity: 1; transform: translateY(0px); }
}
`);
  for (let i = 0; i < components; i++) {
    chunks.push(`
/* Component block #${i} */
.ui-panel-${i},
.ui-panel-${i}[data-state="open"] > .ui-body {
  display: grid;
  grid-template-columns: repeat(${1 + (i % 4)}, minmax(0px, 1fr));
  gap: calc(var(--space-unit) * ${1 + (i % 3)});
  margin: 0px ${4 + (i % 12)}px;
  padding: ${8 + (i % 8)}px 0px;
  border-radius: var(--radius-md);
  background: linear-gradient(135deg, rgba(37, 99, 235, 0.${1 + (i % 8)}), var(--brand-surface));
  backdrop-filter: blur(${4 + (i % 6)}px);
  user-select: none;
  color: #f8fafc;
}
.ui-panel-${i} .ui-item:nth-child(2n + 1):hover {
  outline: 2px solid var(--brand-primary);
  transform: translate3d(0px, -2px, 0px);
}
.ui-empty-${i} {
  /* intentionally empty rule to test pruning */
}
@media (min-width: ${640 + (i % 4) * 160}px) {
  .ui-panel-${i} {
    padding: ${12 + (i % 10)}px 24px;
    font-size: ${14 + (i % 4)}px;
  }
}
@supports (backdrop-filter: blur(4px)) {
  .ui-panel-${i} > .ui-header {
    backdrop-filter: saturate(180%) blur(8px);
  }
}
`);
  }
  return chunks.join("\n");
}

const CSS_SOURCE = buildStylesheet(32);

function runPostcss(rounds) {
  let totalRules = 0;
  let totalAtRules = 0;
  let totalDecls = 0;
  let prefixedDecls = 0;
  let prunedRules = 0;
  let outputLen = 0;
  let hash = 2166136261;

  for (let r = 0; r < rounds; r++) {
    const root = postcss.parse(CSS_SOURCE);

    root.walkAtRules((atRule) => {
      totalAtRules++;
      if (atRule.name === "media") {
        atRule.params = atRule.params.replace(/\s+/g, " ").trim();
      }
    });

    root.walkDecls((decl) => {
      totalDecls++;
      if (decl.value.indexOf("0px") !== -1) {
        decl.value = decl.value.replace(/\b0px\b/g, "0");
      }
      if (decl.prop === "backdrop-filter" || decl.prop === "user-select") {
        decl.cloneBefore({ prop: "-webkit-" + decl.prop, value: decl.value });
        prefixedDecls++;
      }
    });

    root.walkRules((rule) => {
      totalRules++;
      let hasDecl = false;
      rule.each((child) => {
        if (child.type === "decl") hasDecl = true;
      });
      if (!hasDecl) {
        rule.remove();
        prunedRules++;
      }
    });

    const out = root.toString();
    outputLen += out.length;
    hash = fnv1a(out, hash);
  }

  return `src=${CSS_SOURCE.length},rules=${totalRules},at=${totalAtRules},decls=${totalDecls},pfx=${prefixedDecls},pruned=${prunedRules},out=${outputLen},h=${hash.toString(16)}`;
}

// Warmup
runPostcss(2);

const t0 = performance.now();
const checksum = runPostcss(24);
const t1 = performance.now();
console.log("B6_postcss_css_ast", checksum, (t1 - t0).toFixed(2) + "ms");

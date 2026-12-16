// Long-Running Steady-State L3: Sustained compiler frontend (unmodified acorn@8.19.2 parse + AST passes + GC stress)
// Combines real JS AST parsing via Acorn with multi-pass scope analysis, AST cloning, constant-folding, and tree evaluation.
// Calibrated for 1.5s - 3.0s steady-state execution on Node v26 (V8 TurboFan/Maglev) & Bun (JSC FTL).
import { parse } from "../realworld/vendor/acorn.mjs";

function fnv1a(str, seed) {
  let h = seed >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}

function buildModuleSource(units) {
  const chunks = [];
  for (let u = 0; u < units; u++) {
    chunks.push(`
export class Worker_${u} {
  constructor(seed = ${u + 1}) {
    this.seed = seed;
    this.bias = ${(u * 17) % 97};
  }
  compute(n) {
    let acc = this.seed + this.bias;
    for (let i = 0; i < n; i++) {
      const k = (i * ${3 + (u % 5)} + ${u}) ^ (acc & 255);
      acc = ((acc + k) | 0) - (i % 7);
    }
    return acc;
  }
}
export function fold_${u}(x, y) {
  const a = (x + ${u + 3}) * 2;
  const b = (y - ${u + 1}) | 0;
  return a > b ? (a ^ b) : (a + b);
}
`);
  }
  return chunks.join("\n");
}

const MODULES = [];
for (let i = 0; i < 6; i++) {
  MODULES.push(buildModuleSource(12 + (i % 3)));
}

// Pass 1: Recursive AST analyzer (symbol / expression / branch accounting)
function analyzeAst(node, stats) {
  if (!node || typeof node !== "object") return;
  const t = node.type;
  if (typeof t === "string") {
    stats.nodes++;
    if (t === "Identifier") {
      stats.idents++;
      stats.hash = fnv1a(node.name, stats.hash);
    } else if (t === "BinaryExpression" || t === "LogicalExpression") {
      stats.binOps++;
    } else if (t === "ForStatement" || t === "IfStatement" || t === "ConditionalExpression") {
      stats.branches++;
    } else if (t === "FunctionDeclaration" || t === "MethodDefinition") {
      stats.funcs++;
    }
  }
  const keys = Object.keys(node);
  for (let i = 0; i < keys.length; i++) {
    const k = keys[i];
    if (k === "type" || k === "start" || k === "end" || k === "loc") continue;
    const v = node[k];
    if (Array.isArray(v)) {
      for (let j = 0; j < v.length; j++) analyzeAst(v[j], stats);
    } else if (v && typeof v === "object") {
      analyzeAst(v, stats);
    }
  }
}

// Pass 2: Recursive IR tree builder, transformer & evaluator (heavy short-lived allocation + GC stress)
function buildExprTree(depth, seed) {
  if (depth === 0) {
    return { tag: 0, val: ((seed * 37 + 11) % 101) - 50 };
  }
  const op = (depth + seed) % 4; // 0=add, 1=sub, 2=mul, 3=xor
  return {
    tag: 1,
    op,
    left: buildExprTree(depth - 1, (seed * 2 + 1) & 0xffff),
    right: buildExprTree(depth - 1, (seed * 2 + 2) & 0xffff),
  };
}

function transformTree(node, flip) {
  if (node.tag === 0) {
    return { tag: 0, val: flip ? -node.val : node.val + 1 };
  }
  const nextOp = (node.op + (flip ? 1 : 0)) & 3;
  return {
    tag: 1,
    op: nextOp,
    left: transformTree(node.right, !flip),
    right: transformTree(node.left, flip),
  };
}

function evalTree(node) {
  if (node.tag === 0) return node.val;
  const l = evalTree(node.left);
  const r = evalTree(node.right);
  if (node.op === 0) return (l + r) | 0;
  if (node.op === 1) return (l - r) | 0;
  if (node.op === 2) return Math.imul(l, r);
  return (l ^ r) | 0;
}

function runCompilerWorkload(parseRounds, treeRounds) {
  const stats = { nodes: 0, idents: 0, binOps: 0, branches: 0, funcs: 0, hash: 2166136261 };

  // Real Acorn parsing + AST analysis passes
  for (let r = 0; r < parseRounds; r++) {
    const src = MODULES[r % MODULES.length];
    const ast = parse(src, { ecmaVersion: 2022, sourceType: "module" });
    analyzeAst(ast, stats);
  }

  // Sustained IR tree allocation, transformation, evaluation & GC pressure
  const retained = buildExprTree(14, 17);
  let evalAcc = 0;
  for (let r = 0; r < treeRounds; r++) {
    const t = buildExprTree(13, r + 5);
    const t2 = transformTree(t, (r & 1) === 0);
    evalAcc = (evalAcc + evalTree(t) + evalTree(t2)) | 0;
  }
  evalAcc = (evalAcc + evalTree(retained)) | 0;

  return `nodes=${stats.nodes},id=${stats.idents},ops=${stats.binOps},eval=${evalAcc},h=${stats.hash.toString(16)}`;
}

// Warmup
runCompilerWorkload(6, 20);

const t0 = performance.now();
const checksum = runCompilerWorkload(220, 2800);
const t1 = performance.now();
console.log("L3_compiler_ast_walk", checksum, (t1 - t0).toFixed(2) + "ms");

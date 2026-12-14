// Benchmark 14: Recursive AST / binary tree construction, cloning & evaluation (GC + allocation pressure)
function buildAst(depth, seed) {
  if (depth === 0) {
    return { kind: 0, value: ((seed * 31 + 7) % 97) - 48 };
  }
  const op = (depth + seed) % 3; // 0=add, 1=sub, 2=mul
  return {
    kind: 1,
    op,
    left: buildAst(depth - 1, seed * 2 + 1),
    right: buildAst(depth - 1, seed * 2 + 2),
  };
}

function evalAst(node) {
  if (node.kind === 0) return node.value;
  const l = evalAst(node.left);
  const r = evalAst(node.right);
  if (node.op === 0) return (l + r) | 0;
  if (node.op === 1) return (l - r) | 0;
  return Math.imul(l, r);
}

function cloneInvert(node) {
  if (node.kind === 0) {
    return { kind: 0, value: -node.value };
  }
  return {
    kind: 1,
    op: node.op === 0 ? 1 : (node.op === 1 ? 0 : 2),
    left: cloneInvert(node.right),
    right: cloneInvert(node.left),
  };
}

function runTreeBench(rounds) {
  const longLived = buildAst(13, 1);
  let acc = 0;
  for (let r = 0; r < rounds; r++) {
    const t = buildAst(12, r + 3);
    const inv = cloneInvert(t);
    acc = (acc + evalAst(t) + evalAst(inv)) | 0;
  }
  acc = (acc + evalAst(longLived)) | 0;
  return acc;
}

// Warmup
runTreeBench(2);

const t0 = performance.now();
const res = runTreeBench(30);
const t1 = performance.now();
console.log("tree_ast_eval", res, (t1 - t0).toFixed(2) + "ms");

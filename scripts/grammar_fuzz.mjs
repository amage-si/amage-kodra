#!/usr/bin/env node
/**
 * AMAGE Kodra — 32-Core Differential Compositional ES2025 AST Grammar Fuzzer (v2)
 *
 * Generates genuinely compositional, depth-bounded random ES2025 ASTs (no fixed templates),
 * executes batches in parallel across 32 worker_threads comparing:
 *   Node V8  vs  Kodra cold (--no-jit)  vs  Kodra auto  vs  Kodra turbo (KODRA_TURBO=all)
 * Independently tracks BOTH Spec Divergences (cold vs V8) AND JIT Divergences
 * (auto/turbo vs cold, crashes, timeouts, deopt miscompiles).
 * Parallel AST-level delta debugging shrinks every unique bug to a <=25-line repro.
 */

import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';

// ============================================================================
// 1. Deterministic PRNG (Mulberry32)
// ============================================================================
class Rng {
  constructor(seed) {
    this.s = (seed >>> 0) || 1;
  }
  next() {
    let t = (this.s += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  int(lo, hi) {
    return lo + Math.floor(this.next() * (hi - lo + 1));
  }
  bool(p = 0.5) {
    return this.next() < p;
  }
  pick(arr) {
    return arr[Math.floor(this.next() * arr.length)];
  }
  weighted(items) {
    let total = 0;
    for (const it of items) total += it[1];
    if (total <= 0) return items[0][0];
    let r = this.next() * total;
    for (const it of items) {
      r -= it[1];
      if (r <= 0) return it[0];
    }
    return items[items.length - 1][0];
  }
}

// ============================================================================
// 2. Compositional AST Generator Context & Feature Profiles
// ============================================================================
const ALL_THEMES = [
  'classes',
  'super_arrows',
  'detached_calls',
  'scopes_closures',
  'async_gen',
  'control_abrupt',
  'iterators',
  'proxies',
  'coercions',
  'compound_lhs',
  'builtins_arrays',
  'builtins_collections',
  'jit_poly',
  'jit_gen_sort',
  'regexp_json',
  'bigint_typed',
  'strict_args',
];

const PROP_NAMES = ['a', 'b', 'c', 'x', 'y', 'z', 'v', 'k', 'm', 'fn', 'val', 'p'];
const SPECIAL_KEYS = ['0', '1', '2', 'length', 'toString', 'valueOf', 'a', 'b', 'x'];
const BIN_OPS = [
  '+', '-', '*', '/', '%', '**',
  '|', '&', '^', '<<', '>>', '>>>',
  '==', '!=', '===', '!==', '<', '<=', '>', '>=',
];
const COMPOUND_OPS = ['+=', '-=', '*=', '**=', '|=', '&=', '^=', '<<=', '>>=', '&&=', '||=', '??='];

class GenContext {
  constructor(rng, themes) {
    this.rng = rng;
    this.themes = new Set(themes);
    this.idSeq = 0;
    this.nodeBudget = rng.int(85, 165);
    this.scopes = [[]];
    this.inLoop = false;
    this.inSwitch = false;
    this.inFunc = true;
    this.canReturn = true;
    this.inAsync = false;
    this.inGen = false;
    this.strict = false;
    this.inClass = false;
    this.inMethodWithSuper = false;
    this.inDerivedCtor = false;
    this.inStaticBlock = false;
    this.inFieldInit = false;
    this.argumentsAllowed = true;
    this.newTargetAllowed = true;
    this.loopLabels = [];
    this.blockLabels = [];
    this.privStack = [];
  }

  w(theme, base = 1) {
    return this.themes.has(theme) ? base * 4 : base;
  }
  fresh(prefix) {
    return `${prefix}${this.idSeq++}`;
  }
  pushScope() {
    this.scopes.push([]);
  }
  popScope() {
    this.scopes.pop();
  }
  declare(name, kind, hint = 'any') {
    const mutable = kind !== 'const' && kind !== 'classExprSelf';
    this.scopes[this.scopes.length - 1].push({ name, kind, mutable, hint });
    return name;
  }
  allVars() {
    const seen = new Set();
    const out = [];
    for (let i = this.scopes.length - 1; i >= 0; i--) {
      for (let j = this.scopes[i].length - 1; j >= 0; j--) {
        const v = this.scopes[i][j];
        if (!seen.has(v.name)) {
          seen.add(v.name);
          out.push(v);
        }
      }
    }
    return out;
  }
  pickVar(filter = null) {
    const all = this.allVars();
    const filtered = filter ? all.filter(filter) : all;
    if (filtered.length > 0) return this.rng.pick(filtered);
    if (all.length > 0) return this.rng.pick(all);
    return null;
  }
  curPriv() {
    return this.privStack.length ? this.privStack[this.privStack.length - 1] : null;
  }

  saveFlags() {
    return {
      inLoop: this.inLoop,
      inSwitch: this.inSwitch,
      inFunc: this.inFunc,
      canReturn: this.canReturn,
      inAsync: this.inAsync,
      inGen: this.inGen,
      strict: this.strict,
      inClass: this.inClass,
      inMethodWithSuper: this.inMethodWithSuper,
      inDerivedCtor: this.inDerivedCtor,
      inStaticBlock: this.inStaticBlock,
      inFieldInit: this.inFieldInit,
      argumentsAllowed: this.argumentsAllowed,
      newTargetAllowed: this.newTargetAllowed,
      loopLabels: this.loopLabels.slice(),
      blockLabels: this.blockLabels.slice(),
    };
  }
  restoreFlags(f) {
    Object.assign(this, f);
  }
}

// ============================================================================
// 3. Program & Statement Generators
// ============================================================================
function genProgram(seed) {
  const rng = new Rng(seed);
  const themes = [];
  if (rng.bool(0.88)) {
    const nThemes = rng.int(2, 4);
    for (let i = 0; i < nThemes; i++) themes.push(rng.pick(ALL_THEMES));
  }
  const ctx = new GenContext(rng, themes);
  const strict = rng.bool(0.45);
  const isAsync = themes.includes('async_gen') ? rng.bool(0.55) : rng.bool(0.12);

  let reps = 1;
  if (!isAsync) {
    if (themes.includes('jit_poly') || themes.includes('jit_gen_sort')) {
      reps = rng.pick([80, 260, 260]);
    } else {
      reps = rng.weighted([[1, 42], [40, 18], [260, 40]]);
    }
  } else {
    reps = rng.weighted([[1, 82], [12, 18]]);
  }

  ctx.strict = strict;
  ctx.inAsync = isAsync;
  ctx.inGen = false;
  ctx.inFunc = true;
  ctx.canReturn = true;
  ctx.argumentsAllowed = true;
  ctx.newTargetAllowed = true;

  ctx.pushScope();
  ctx.declare('__iter', 'param', 'num');

  const body = [];
  const initCount = rng.int(2, 4);
  for (let i = 0; i < initCount; i++) {
    body.push(genInitDecl(ctx));
  }

  const stmtCount = rng.int(3, 8);
  for (let i = 0; i < stmtCount && ctx.nodeBudget > 0; i++) {
    body.push(genStmt(ctx, 0));
  }

  const vars = ctx.allVars().filter((v) => v.name !== '__iter');
  const retElems = [];
  for (let i = 0; i < Math.min(vars.length, 4); i++) {
    retElems.push({ t: 'Id', name: vars[i].name });
  }
  if (retElems.length === 0 || rng.bool(0.5)) {
    retElems.push(genExpr(ctx, 2));
  }

  ctx.popScope();

  return {
    t: 'Prog',
    seed,
    themes,
    strict,
    isAsync,
    reps,
    body,
    ret: { t: 'Arr', elems: retElems },
  };
}

function genInitDecl(ctx) {
  const rng = ctx.rng;
  const kind = rng.pick(['let', 'const', 'var']);
  const name = ctx.fresh('v');
  const choice = rng.weighted([
    ['num', 14],
    ['obj', 16],
    ['arr', 14],
    ['coercible', ctx.w('coercions', 6)],
    ['proxy', ctx.w('proxies', 6)],
    ['class', ctx.w('classes', 9)],
    ['fn', ctx.w('scopes_closures', 8)],
    ['mapset', ctx.w('builtins_collections', 6)],
    ['typed', ctx.w('bigint_typed', 5)],
    ['poly', ctx.w('jit_poly', 10)],
  ]);

  let init;
  let hint = 'any';
  if (choice === 'num') {
    init = genNumLit(rng);
    hint = 'num';
  } else if (choice === 'obj') {
    init = genObjLit(ctx, 1);
    hint = 'obj';
  } else if (choice === 'arr') {
    init = genArrLit(ctx, 1);
    hint = 'arr';
  } else if (choice === 'coercible') {
    init = genCoercibleObj(ctx, 2);
    hint = 'obj';
  } else if (choice === 'proxy') {
    init = genProxyExpr(ctx, 2);
    hint = 'obj';
  } else if (choice === 'class') {
    const cls = genClassNode(ctx, 1, false);
    ctx.declare(cls.name, 'class', 'class');
    return cls;
  } else if (choice === 'fn') {
    init = genFnExpr(ctx, 1, rng.bool(0.5));
    hint = 'fn';
  } else if (choice === 'mapset') {
    init = genCollectionExpr(ctx, 2);
    hint = 'obj';
  } else if (choice === 'typed') {
    init = genTypedArrayExpr(ctx, 2);
    hint = 'arr';
  } else {
    init = {
      t: 'Cond',
      test: { t: 'Bin', op: '<', l: { t: 'Id', name: '__iter' }, r: { t: 'Lit', v: 200 } },
      cons: rng.bool(0.5)
        ? { t: 'Obj', props: [{ kind: 'init', k: 'a', v: { t: 'Id', name: '__iter' } }, { kind: 'init', k: 'b', v: { t: 'Lit', v: 1 } }] }
        : { t: 'Id', name: '__iter' },
      alt: rng.bool(0.5)
        ? { t: 'Obj', props: [{ kind: 'init', k: 'b', v: { t: 'Lit', v: 2 } }, { kind: 'init', k: 'a', v: { t: 'Lit', v: 'deopt' } }, { kind: 'init', k: 'c', v: { t: 'Lit', v: 3.5 } }] }
        : { t: 'Lit', v: 'str200' },
    };
    hint = 'obj';
  }

  ctx.declare(name, kind, hint);
  return { t: 'VarDecl', kind, pat: { t: 'IdPat', name }, init };
}

function genStmt(ctx, depth) {
  ctx.nodeBudget--;
  const rng = ctx.rng;
  if (depth >= 3 || ctx.nodeBudget <= 0) {
    return genSimpleStmt(ctx, depth);
  }

  const opts = [
    ['var', 14],
    ['expr', 16],
    ['if', 9],
    ['block', 7],
    ['for', ctx.w('scopes_closures', 8) + ctx.w('jit_poly', 5)],
    ['while', ctx.w('control_abrupt', 5)],
    ['forof', ctx.w('iterators', 8) + ctx.w('async_gen', 4)],
    ['forin', ctx.w('proxies', 5) + 3],
    ['switch', ctx.w('control_abrupt', 7)],
    ['try', ctx.w('control_abrupt', 12) + ctx.w('classes', 4)],
    ['func', ctx.w('scopes_closures', 8) + ctx.w('async_gen', 8) + ctx.w('strict_args', 8)],
    ['class', ctx.w('classes', 12) + ctx.w('super_arrows', 9)],
    ['classUse', ctx.allVars().some((v) => v.hint === 'class') ? ctx.w('classes', 15) + ctx.w('detached_calls', 12) : 0],
    ['detached', ctx.w('detached_calls', 10)],
    ['destruct', ctx.w('scopes_closures', 8) + 4],
    ['compound', ctx.w('compound_lhs', 10)],
    ['builtinStmt', ctx.w('builtins_arrays', 6) + ctx.w('builtins_collections', 6) + ctx.w('regexp_json', 6) + ctx.w('bigint_typed', 5)],
    ['jitPoly', depth === 0 ? ctx.w('jit_poly', 14) : 0],
    ['jitGenSort', depth === 0 ? ctx.w('jit_gen_sort', 14) : 0],
    ['strictArgs', ctx.w('strict_args', 10)],
  ];

  if (ctx.inLoop || ctx.inSwitch) opts.push(['break', ctx.w('control_abrupt', 5)]);
  if (ctx.inLoop) opts.push(['continue', ctx.w('control_abrupt', 4)]);
  if (ctx.canReturn && depth >= 1) opts.push(['return', ctx.w('control_abrupt', 4)]);
  if (depth >= 1) opts.push(['throw', ctx.w('control_abrupt', 3)]);
  if (ctx.inGen) opts.push(['yield', ctx.w('async_gen', 10)]);

  const kind = rng.weighted(opts);
  switch (kind) {
    case 'var': return genVarDeclStmt(ctx, depth + 1);
    case 'expr': return { t: 'ExprStmt', e: genExpr(ctx, depth + 1) };
    case 'if': return genIfStmt(ctx, depth + 1);
    case 'block': return genBlockStmt(ctx, depth + 1, rng.bool(0.35));
    case 'for': return genForStmt(ctx, depth + 1);
    case 'while': return genWhileStmt(ctx, depth + 1);
    case 'forof': return genForOfStmt(ctx, depth + 1);
    case 'forin': return genForInStmt(ctx, depth + 1);
    case 'switch': return genSwitchStmt(ctx, depth + 1);
    case 'try': return genTryStmt(ctx, depth + 1);
    case 'func': return genFuncDeclStmt(ctx, depth + 1);
    case 'class': {
      const c = genClassNode(ctx, depth + 1, false);
      ctx.declare(c.name, 'class', 'class');
      return c;
    }
    case 'classUse': return genClassUseStmt(ctx, depth + 1);
    case 'detached': return genDetachedCallStmt(ctx, depth + 1);
    case 'destruct': return genDestructStmt(ctx, depth + 1);
    case 'compound': return genCompoundMutStmt(ctx, depth + 1);
    case 'builtinStmt': return genBuiltinStmt(ctx, depth + 1);
    case 'jitPoly': return genJitPolyStmt(ctx, depth + 1);
    case 'jitGenSort': return genJitGenSortStmt(ctx, depth + 1);
    case 'strictArgs': return genStrictArgsStmt(ctx, depth + 1);
    case 'break': {
      const lbl = (ctx.blockLabels.length || ctx.loopLabels.length) && rng.bool(0.45)
        ? rng.pick([...ctx.loopLabels, ...ctx.blockLabels])
        : null;
      return { t: 'Break', label: lbl };
    }
    case 'continue': {
      const lbl = ctx.loopLabels.length && rng.bool(0.45) ? rng.pick(ctx.loopLabels) : null;
      return { t: 'Continue', label: lbl };
    }
    case 'return': return { t: 'Return', arg: rng.bool(0.8) ? genExpr(ctx, depth + 1) : null };
    case 'throw': return { t: 'Throw', arg: genExpr(ctx, depth + 1) };
    case 'yield': return { t: 'ExprStmt', e: { t: 'Yield', delegate: rng.bool(0.25), arg: rng.bool(0.25) ? genArrLit(ctx, depth + 2) : genExpr(ctx, depth + 1) } };
    default: return genSimpleStmt(ctx, depth);
  }
}

function genSimpleStmt(ctx, depth) {
  const rng = ctx.rng;
  if (rng.bool(0.35)) {
    const v = ctx.pickVar((x) => x.mutable);
    if (v) {
      return {
        t: 'ExprStmt',
        e: { t: 'Assign', op: rng.pick(['=', '+=', '|=', '??=']), l: { t: 'Id', name: v.name }, r: genExpr(ctx, depth + 1) },
      };
    }
  }
  return { t: 'ExprStmt', e: genExpr(ctx, depth + 1) };
}

function genVarDeclStmt(ctx, depth) {
  const rng = ctx.rng;
  const kind = rng.pick(['let', 'const', 'var']);
  const init = genExpr(ctx, depth + 1);
  const name = ctx.fresh('v');
  ctx.declare(name, kind, guessHint(init));
  return { t: 'VarDecl', kind, pat: { t: 'IdPat', name }, init };
}

function genDestructStmt(ctx, depth) {
  const rng = ctx.rng;
  const isDecl = rng.bool(0.75);
  const kind = rng.pick(['let', 'const', 'var']);
  const pat = genPattern(ctx, depth + 1, isDecl ? kind : null);
  let init;
  if (pat.t === 'ArrPat') {
    const src = rng.weighted([['arr', 50], ['customIter', ctx.w('iterators', 25)], ['expr', 25]]);
    init = src === 'arr' ? genArrLit(ctx, depth + 1) : src === 'customIter' ? genCustomIterable(ctx, depth + 1) : genExpr(ctx, depth + 1);
  } else {
    init = rng.bool(0.6) ? genObjLit(ctx, depth + 1) : genExpr(ctx, depth + 1);
  }
  if (isDecl) return { t: 'VarDecl', kind, pat, init };
  return { t: 'ExprStmt', e: { t: 'Assign', op: '=', l: pat, r: init } };
}

function genPattern(ctx, depth, declKind) {
  const rng = ctx.rng;
  const bind = () => {
    if (declKind) {
      const n = ctx.fresh('d');
      ctx.declare(n, declKind, 'any');
      return { t: 'IdPat', name: n };
    }
    const existing = ctx.pickVar((v) => v.mutable);
    if (existing) return { t: 'IdPat', name: existing.name };
    const n = ctx.fresh('d');
    ctx.declare(n, 'let', 'any');
    return { t: 'IdPat', name: n };
  };
  if (depth >= 3) return bind();

  if (rng.bool(0.5)) {
    const elems = [];
    const n = rng.int(1, 3);
    for (let i = 0; i < n; i++) {
      if (rng.bool(0.18)) {
        elems.push(null);
      } else {
        const sub = rng.bool(0.25) ? genPattern(ctx, depth + 1, declKind) : bind();
        elems.push(rng.bool(0.45) ? { t: 'AssignPat', l: sub, r: genExpr(ctx, depth + 2) } : sub);
      }
    }
    const rest = rng.bool(0.4) ? bind() : null;
    return { t: 'ArrPat', elems, rest };
  } else {
    const props = [];
    const n = rng.int(1, 3);
    const used = new Set();
    for (let i = 0; i < n; i++) {
      const computed = rng.bool(0.25);
      const key = computed ? genTraceExpr(ctx, { t: 'Lit', v: rng.pick(PROP_NAMES) }) : rng.pick(PROP_NAMES);
      if (!computed && used.has(key)) continue;
      if (!computed) used.add(key);
      const sub = rng.bool(0.2) ? genPattern(ctx, depth + 1, declKind) : bind();
      const val = rng.bool(0.45) ? { t: 'AssignPat', l: sub, r: genExpr(ctx, depth + 2) } : sub;
      props.push({ computed, key, val });
    }
    const rest = rng.bool(0.35) ? bind() : null;
    return { t: 'ObjPat', props, rest };
  }
}

function genIfStmt(ctx, depth) {
  const rng = ctx.rng;
  return {
    t: 'If',
    test: genExpr(ctx, depth + 1),
    cons: genBlockStmt(ctx, depth + 1, false),
    alt: rng.bool(0.55) ? genBlockStmt(ctx, depth + 1, false) : null,
  };
}

function genBlockStmt(ctx, depth, allowLabel = false) {
  const rng = ctx.rng;
  const saved = ctx.saveFlags();
  let label = null;
  if (allowLabel) {
    label = ctx.fresh('LB');
    ctx.blockLabels.push(label);
  }
  ctx.pushScope();
  const n = rng.int(1, 3);
  const stmts = [];
  for (let i = 0; i < n && ctx.nodeBudget > 0; i++) stmts.push(genStmt(ctx, depth + 1));
  ctx.popScope();
  ctx.restoreFlags(saved);
  const blk = { t: 'Block', stmts };
  return label ? { t: 'Labeled', label, body: blk } : blk;
}

function genForStmt(ctx, depth) {
  const rng = ctx.rng;
  const saved = ctx.saveFlags();
  const useLet = rng.bool(0.75);
  const iterName = ctx.fresh('i');
  const limit = rng.int(2, 6);
  const label = rng.bool(0.3) ? ctx.fresh('LF') : null;
  ctx.inLoop = true;
  if (label) ctx.loopLabels.push(label);
  ctx.pushScope();
  ctx.declare(iterName, useLet ? 'let' : 'var', 'num');

  const stmts = [];
  const captureArr = ctx.pickVar((v) => v.hint === 'arr');
  if (useLet && captureArr && rng.bool(0.45)) {
    stmts.push({
      t: 'ExprStmt',
      e: {
        t: 'Call',
        callee: { t: 'Member', obj: { t: 'Id', name: captureArr.name }, prop: 'push', computed: false },
        args: [{ t: 'Arrow', isAsync: false, params: [], body: { t: 'Id', name: iterName } }],
      },
    });
  }
  const n = rng.int(1, 2);
  for (let i = 0; i < n && ctx.nodeBudget > 0; i++) stmts.push(genStmt(ctx, depth + 1));
  ctx.popScope();
  ctx.restoreFlags(saved);

  const loop = { t: 'For', kind: useLet ? 'let' : 'var', iter: iterName, limit, body: { t: 'Block', stmts } };
  return label ? { t: 'Labeled', label, body: loop } : loop;
}

function genWhileStmt(ctx, depth) {
  const rng = ctx.rng;
  const saved = ctx.saveFlags();
  const isDo = rng.bool(0.45);
  const cnt = ctx.fresh('w');
  const limit = rng.int(2, 5);
  const label = rng.bool(0.3) ? ctx.fresh('LW') : null;
  ctx.inLoop = true;
  if (label) ctx.loopLabels.push(label);
  ctx.pushScope();
  const stmts = [];
  const n = rng.int(1, 2);
  for (let i = 0; i < n && ctx.nodeBudget > 0; i++) stmts.push(genStmt(ctx, depth + 1));
  ctx.popScope();
  ctx.restoreFlags(saved);
  const loop = { t: isDo ? 'DoWhile' : 'While', cnt, limit, body: { t: 'Block', stmts } };
  return label ? { t: 'Labeled', label, body: loop } : loop;
}

function genForOfStmt(ctx, depth) {
  const rng = ctx.rng;
  const saved = ctx.saveFlags();
  const isAwait = ctx.inAsync && rng.bool(0.4);
  const kind = rng.pick(['const', 'let', 'var']);
  const item = ctx.fresh('x');
  const label = rng.bool(0.3) ? ctx.fresh('LO') : null;

  const srcKind = rng.weighted([
    ['custom', ctx.w('iterators', 25)],
    ['arr', 25],
    ['str', 12],
    ['map', ctx.w('builtins_collections', 15)],
    ['set', ctx.w('builtins_collections', 15)],
    ['gen', ctx.w('async_gen', 18)],
  ]);

  let rhs;
  if (srcKind === 'custom') rhs = genCustomIterable(ctx, depth + 1, isAwait);
  else if (srcKind === 'arr') rhs = genArrLit(ctx, depth + 1);
  else if (srcKind === 'str') rhs = { t: 'Lit', v: rng.pick(['abc', 'a🚀b', '']) };
  else if (srcKind === 'map') rhs = genCollectionExpr(ctx, depth + 1, true);
  else if (srcKind === 'set') rhs = genCollectionExpr(ctx, depth + 1, false);
  else {
    const gf = genFnExpr(ctx, depth + 1, false, { forceGen: true, forceAsync: isAwait });
    rhs = { t: 'Call', callee: gf, args: [] };
  }

  ctx.inLoop = true;
  if (label) ctx.loopLabels.push(label);
  ctx.pushScope();
  ctx.declare(item, kind, 'any');
  const stmts = [
    { t: 'ExprStmt', e: genTraceExpr(ctx, { t: 'Id', name: item }) },
  ];
  if (rng.bool(0.45)) {
    stmts.push(rng.pick([
      { t: 'Break', label: null },
      { t: 'If', test: { t: 'Lit', v: true }, cons: { t: 'Block', stmts: [{ t: 'Break', label }] }, alt: null },
      ctx.canReturn ? { t: 'Return', arg: { t: 'Id', name: item } } : { t: 'Break', label: null },
    ]));
  } else {
    stmts.push(genStmt(ctx, depth + 1));
  }
  ctx.popScope();
  ctx.restoreFlags(saved);

  const node = { t: 'ForOf', isAwait, kind, item, rhs, body: { t: 'Block', stmts } };
  return label ? { t: 'Labeled', label, body: node } : node;
}

function genCustomIterable(ctx, depth, isAsync = false) {
  const rng = ctx.rng;
  return {
    t: 'CustomIter',
    tag: ctx.fresh('it'),
    isAsync,
    maxSteps: rng.int(2, 4),
    throwInReturn: rng.bool(0.3),
    throwInNext: rng.bool(0.2),
  };
}

function genForInStmt(ctx, depth) {
  const rng = ctx.rng;
  const saved = ctx.saveFlags();
  const kind = rng.pick(['let', 'const', 'var']);
  const keyVar = ctx.fresh('k');
  const obj = rng.bool(0.5) ? genObjLit(ctx, depth + 1) : genExpr(ctx, depth + 1);
  ctx.inLoop = true;
  ctx.pushScope();
  ctx.declare(keyVar, kind, 'str');
  const stmts = [{ t: 'ExprStmt', e: genTraceExpr(ctx, { t: 'Id', name: keyVar }) }];
  if (rng.bool(0.6)) stmts.push(genStmt(ctx, depth + 1));
  ctx.popScope();
  ctx.restoreFlags(saved);
  return { t: 'ForIn', kind, keyVar, obj, body: { t: 'Block', stmts } };
}

function genSwitchStmt(ctx, depth) {
  const rng = ctx.rng;
  const saved = ctx.saveFlags();
  const disc = genExpr(ctx, depth + 1);
  const label = rng.bool(0.25) ? ctx.fresh('LS') : null;
  ctx.inSwitch = true;
  if (label) ctx.blockLabels.push(label);
  const cases = [];
  const n = rng.int(2, 4);
  const defaultIdx = rng.bool(0.7) ? rng.int(0, n - 1) : -1;
  ctx.pushScope();
  for (let i = 0; i < n; i++) {
    const isDef = i === defaultIdx;
    const test = isDef ? null : genTraceExpr(ctx, genExpr(ctx, depth + 2));
    const bodyStmts = [rng.bool(0.5) ? genBlockStmt(ctx, depth + 1, false) : genSimpleStmt(ctx, depth + 1)];
    if (rng.bool(0.65)) bodyStmts.push({ t: 'Break', label: null });
    cases.push({ test, stmts: bodyStmts });
  }
  ctx.popScope();
  ctx.restoreFlags(saved);
  const sw = { t: 'Switch', disc, cases };
  return label ? { t: 'Labeled', label, body: sw } : sw;
}

function genTryStmt(ctx, depth) {
  const rng = ctx.rng;
  const tryBlk = genBlockStmt(ctx, depth + 1, false);
  const hasCatch = rng.bool(0.78);
  const hasFin = !hasCatch || rng.bool(0.75);
  let catchClause = null;
  if (hasCatch) {
    const optBinding = rng.bool(0.25);
    ctx.pushScope();
    let param = null;
    if (!optBinding) {
      const en = ctx.fresh('e');
      ctx.declare(en, 'let', 'any');
      param = { t: 'IdPat', name: en };
    }
    const stmts = [
      { t: 'ExprStmt', e: genTraceExpr(ctx, param ? { t: 'ErrName', e: { t: 'Id', name: param.name } } : { t: 'Lit', v: 'caught' }) },
    ];
    if (rng.bool(0.65)) stmts.push(genStmt(ctx, depth + 1));
    ctx.popScope();
    catchClause = { param, body: { t: 'Block', stmts } };
  }
  let finBlk = null;
  if (hasFin) {
    ctx.pushScope();
    const stmts = [{ t: 'ExprStmt', e: genTraceExpr(ctx, { t: 'Lit', v: ctx.fresh('fin') }) }];
    if (rng.bool(0.35)) {
      const ab = [];
      if (ctx.inLoop || ctx.inSwitch) ab.push({ t: 'Break', label: ctx.loopLabels.length && rng.bool(0.5) ? rng.pick(ctx.loopLabels) : null });
      if (ctx.inLoop) ab.push({ t: 'Continue', label: null });
      if (ctx.canReturn) ab.push({ t: 'Return', arg: genExpr(ctx, depth + 2) });
      ab.push({ t: 'Throw', arg: { t: 'Lit', v: 'finErr' } });
      stmts.push(rng.pick(ab));
    } else if (rng.bool(0.5)) {
      stmts.push(genStmt(ctx, depth + 1));
    }
    ctx.popScope();
    finBlk = { t: 'Block', stmts };
  }
  return { t: 'Try', tryBlk, catchClause, finBlk };
}

function genFuncDeclStmt(ctx, depth) {
  const rng = ctx.rng;
  const name = ctx.fresh('fn');
  const isAsync = rng.bool(ctx.themes.has('async_gen') ? 0.35 : 0.12);
  const isGen = rng.bool(ctx.themes.has('async_gen') ? 0.35 : 0.12);
  ctx.declare(name, 'fn', 'fn');
  const fn = buildFunctionParts(ctx, depth + 1, { isAsync, isGen, isArrow: false, name });
  return { t: 'FuncDecl', name, ...fn };
}

function genFnExpr(ctx, depth, isArrow, opts = {}) {
  const rng = ctx.rng;
  const isAsync = opts.forceAsync !== undefined ? opts.forceAsync : (rng.bool(ctx.themes.has('async_gen') ? 0.3 : 0.1));
  const isGen = isArrow ? false : (opts.forceGen !== undefined ? opts.forceGen : rng.bool(ctx.themes.has('async_gen') ? 0.3 : 0.1));
  const name = !isArrow && rng.bool(0.45) ? ctx.fresh('fe') : null;
  const parts = buildFunctionParts(ctx, depth + 1, { isAsync, isGen, isArrow, name });
  if (isArrow) return { t: 'Arrow', isAsync, params: parts.params, body: parts.body };
  return { t: 'FuncExpr', name, ...parts };
}

function buildFunctionParts(ctx, depth, { isAsync, isGen, isArrow, name }) {
  const rng = ctx.rng;
  const saved = ctx.saveFlags();

  ctx.inAsync = false;
  ctx.inGen = false;
  ctx.inLoop = false;
  ctx.inSwitch = false;
  ctx.loopLabels = [];
  ctx.blockLabels = [];
  if (!isArrow) {
    ctx.inMethodWithSuper = false;
    ctx.inDerivedCtor = false;
    ctx.inFieldInit = false;
    ctx.inStaticBlock = false;
    ctx.argumentsAllowed = true;
    ctx.newTargetAllowed = true;
  }

  ctx.pushScope();
  if (name && !isArrow) ctx.declare(name, 'classExprSelf', 'fn');

  const paramCount = rng.int(0, 3);
  const params = [];
  const simpleParamNames = [];
  let hasNonSimple = false;
  for (let i = 0; i < paramCount; i++) {
    const isRest = i === paramCount - 1 && rng.bool(0.22);
    if (isRest) {
      hasNonSimple = true;
      const rn = ctx.fresh('r');
      ctx.declare(rn, 'param', 'arr');
      params.push({ t: 'RestPat', arg: { t: 'IdPat', name: rn } });
    } else if (rng.bool(0.22)) {
      hasNonSimple = true;
      const pat = genPattern(ctx, depth + 2, 'param');
      params.push(rng.bool(0.4) ? { t: 'AssignPat', l: pat, r: genExpr(ctx, depth + 2) } : pat);
    } else {
      const pn = ctx.fresh('p');
      const hasDef = rng.bool(0.45);
      let defExpr = null;
      if (hasDef) {
        hasNonSimple = true;
        if (simpleParamNames.length && rng.bool(0.5)) {
          const prev = rng.pick(simpleParamNames);
          defExpr = rng.bool(0.5)
            ? { t: 'Arrow', isAsync: false, params: [], body: { t: 'Id', name: prev } }
            : { t: 'Bin', op: '+', l: { t: 'Id', name: prev }, r: { t: 'Lit', v: 1 } };
        } else {
          defExpr = genExpr(ctx, depth + 2);
        }
      }
      ctx.declare(pn, 'param', 'any');
      simpleParamNames.push(pn);
      params.push(hasDef ? { t: 'AssignPat', l: { t: 'IdPat', name: pn }, r: defExpr } : { t: 'IdPat', name: pn });
    }
  }

  ctx.inFunc = true;
  ctx.canReturn = true;
  ctx.inAsync = isAsync;
  ctx.inGen = isGen;

  const stmts = [];
  if (hasNonSimple && simpleParamNames.length && rng.bool(0.45)) {
    const pShadow = rng.pick(simpleParamNames);
    stmts.push({ t: 'VarDecl', kind: 'var', pat: { t: 'IdPat', name: pShadow }, init: genExpr(ctx, depth + 2) });
  }
  if (!isArrow && ctx.argumentsAllowed && rng.bool(0.32)) {
    stmts.push({ t: 'ExprStmt', e: genTraceExpr(ctx, { t: 'Member', obj: { t: 'Id', name: 'arguments' }, prop: 'length', computed: false }) });
    if (rng.bool(0.4)) {
      stmts.push({
        t: 'ExprStmt',
        e: { t: 'Assign', op: '=', l: { t: 'Member', obj: { t: 'Id', name: 'arguments' }, prop: { t: 'Lit', v: 0 }, computed: true }, r: { t: 'Lit', v: 77 } },
      });
    }
  }

  const nStmts = rng.int(1, 3);
  for (let i = 0; i < nStmts && ctx.nodeBudget > 0; i++) stmts.push(genStmt(ctx, depth + 1));
  stmts.push({ t: 'Return', arg: genExpr(ctx, depth + 1) });

  ctx.popScope();
  ctx.restoreFlags(saved);

  return { isAsync, isGen, params, body: { t: 'Block', stmts } };
}

// ============================================================================
// 4. Dedicated JIT-Stress & Strict/Args Compositional Generators
// ============================================================================
function genJitPolyStmt(ctx, depth) {
  const rng = ctx.rng;
  const hName = ctx.fresh('jh');
  const accName = ctx.fresh('ja');
  ctx.declare(accName, 'let', 'num');
  const variant = rng.int(0, 3);

  let helperBody;
  if (variant === 0) {
    // Polymorphic property + arithmetic + conditional deopt!
    helperBody = [
      { t: 'VarDecl', kind: 'let', pat: { t: 'IdPat', name: 's' }, init: { t: 'Bin', op: '+', l: { t: 'Member', obj: { t: 'Id', name: 'o' }, prop: 'a', computed: false }, r: { t: 'Member', obj: { t: 'Id', name: 'o' }, prop: 'b', computed: false } } },
      { t: 'If', test: { t: 'Bin', op: 'in', l: { t: 'Lit', v: 'c' }, r: { t: 'Id', name: 'o' } }, cons: { t: 'Block', stmts: [{ t: 'ExprStmt', e: { t: 'Assign', op: '+=', l: { t: 'Id', name: 's' }, r: { t: 'Member', obj: { t: 'Id', name: 'o' }, prop: 'c', computed: false } } }] }, alt: null },
      { t: 'Return', arg: { t: 'Bin', op: '+', l: { t: 'Id', name: 's' }, r: { t: 'Id', name: 'k' } } },
    ];
  } else if (variant === 1) {
    // Object.entries / Object.keys inside hot function -> hits Apex virtual loop unrolling!
    helperBody = [
      { t: 'VarDecl', kind: 'let', pat: { t: 'IdPat', name: 's' }, init: { t: 'Lit', v: 0 } },
      {
        t: 'ForOf',
        isAwait: false,
        kind: 'const',
        item: '[ek, ev]',
        rhs: { t: 'Call', callee: { t: 'Member', obj: { t: 'Id', name: 'Object' }, prop: 'entries', computed: false }, args: [{ t: 'Id', name: 'o' }] },
        body: {
          t: 'Block',
          stmts: [
            { t: 'If', test: { t: 'Bin', op: '===', l: { t: 'Id', name: 'k' }, r: { t: 'Lit', v: 180 } }, cons: { t: 'Block', stmts: [{ t: 'ExprStmt', e: { t: 'Unary', op: 'delete', arg: { t: 'Member', obj: { t: 'Id', name: 'o' }, prop: 'b', computed: false } } }] }, alt: null },
            { t: 'ExprStmt', e: { t: 'Assign', op: '+=', l: { t: 'Id', name: 's' }, r: { t: 'Cond', test: { t: 'Bin', op: '===', l: { t: 'Unary', op: 'typeof', arg: { t: 'Id', name: 'ev' } }, r: { t: 'Lit', v: 'number' } }, cons: { t: 'Id', name: 'ev' }, alt: { t: 'Lit', v: 1 } } } },
          ],
        },
      },
      { t: 'Return', arg: { t: 'Id', name: 's' } },
    ];
  } else if (variant === 2) {
    // Int32 overflow + float transition + bitwise / -0 in hot loop -> hits Turbo unboxing/i32 spec!
    helperBody = [
      { t: 'VarDecl', kind: 'let', pat: { t: 'IdPat', name: 'x' }, init: { t: 'Bin', op: '*', l: { t: 'Member', obj: { t: 'Id', name: 'o' }, prop: 'a', computed: false }, r: { t: 'Lit', v: 10000000 } } },
      { t: 'If', test: { t: 'Bin', op: '===', l: { t: 'Id', name: 'k' }, r: { t: 'Lit', v: 210 } }, cons: { t: 'Block', stmts: [{ t: 'Return', arg: { t: 'Bin', op: '/', l: { t: 'Lit', v: 0 }, r: { t: 'Lit', v: -1 } } }] }, alt: null },
      { t: 'Return', arg: { t: 'Bin', op: '+', l: { t: 'Id', name: 'x' }, r: { t: 'Bin', op: '|', l: { t: 'Id', name: 'k' }, r: { t: 'Lit', v: 0 } } } },
    ];
  } else {
    // Method dispatch + prototype mutation mid-loop!
    helperBody = [
      { t: 'Return', arg: { t: 'Bin', op: '+', l: { t: 'Call', callee: { t: 'Member', obj: { t: 'Id', name: 'o' }, prop: 'm', computed: false }, args: [{ t: 'Id', name: 'k' }] }, r: { t: 'Member', obj: { t: 'Id', name: 'o' }, prop: 'a', computed: false } } },
    ];
  }

  const shapesCode = variant === 3
    ? `const __sh = [{ a: 1, m(z) { return z + this.a; } }, { b: 2, a: 3, m(z) { return z * 2; } }, { a: 5, get m() { return (z) => z - 1; } }];`
    : `const __sh = [{ a: 1, b: 2 }, { b: 3, a: 4, c: 5 }, { a: 1.5, b: -0 }, { get a() { return 9; }, b: 2 }];`;

  return {
    t: 'RawStmt',
    code: `{
      function ${hName}(o, k) {\n${helperBody.map((s) => printStmt(s, '        ', false)).join('\n')}\n      }
      ${shapesCode}
      let ${accName} = 0;
      for (let __k = 0; __k < 240; __k++) {
        const __o = __k < 160 ? __sh[__k & 1] : __sh[__k % __sh.length];
        const __v = ${hName}(__o, __k);
        ${accName} = Object.is(__v, -0) ? (${accName} + 0.125) : (${accName} + (typeof __v === "number" ? __v : 1));
      }
      __t(${accName});
    }`,
  };
}

function genJitGenSortStmt(ctx, depth) {
  const rng = ctx.rng;
  const pick = rng.int(0, 3);
  if (pick === 0) {
    // Hot generator loop (hits Kodra GenJitFn!)
    const g = ctx.fresh('jg');
    return {
      t: 'RawStmt',
      code: `{
        function* ${g}(n) {
          let s = 0;
          try {
            for (let i = 0; i < n; i++) { s += (yield i + s) || 1; }
          } finally {
            s += 100;
          }
          return s;
        }
        let __tot = 0;
        for (let __k = 0; __k < 120; __k++) {
          const it = ${g}(4);
          let st = it.next();
          while (!st.done) {
            __tot += st.value;
            if (__k === 100 && st.value >= 2) { it.return(9); break; }
            st = it.next(2);
          }
        }
        __t(__tot);
      }`,
    };
  }
  if (pick === 1) {
    // Hot Array.prototype.sort comparator (hits Kodra JitCmp2Fn!) — compare exact sorted output (not comparison count)
    return {
      t: 'RawStmt',
      code: `{
        const cmp = (a, b) => (a - b) || (Object.is(a, -0) ? -1 : 0);
        let __out;
        for (let __k = 0; __k < 40; __k++) {
          const arr = [5, -0, 0, 3, -2, 8, 1, 4, __k & 7, , 2];
          __out = arr.sort(cmp);
        }
        __t([__out.length, __out[0], __out[1], __out[9], 10 in __out]);
      }`,
    };
  }
  if (pick === 2) {
    // Hot class hierarchy + super + arrow + #private loop (hits JIT on classes!)
    const cb = ctx.fresh('JB');
    const cd = ctx.fresh('JD');
    return {
      t: 'RawStmt',
      code: `{
        class ${cb} {
          bx = 10;
          get bg() { return this.bx + 1; }
          bm(x) { return this.bx + x; }
        }
        class ${cd} extends ${cb} {
          #p = 3;
          f = (x) => super.bm(x) + this.#p + super.bg;
          m(x) { return this.f(x); }
        }
        let __s = 0;
        for (let __k = 0; __k < 180; __k++) {
          const o = new ${cd}();
          const fn = o.f;
          __s += (__k === 150 ? fn(2) : o.m(__k & 3));
        }
        __t(__s);
      }`,
    };
  }
  // Hot RegExp VirtualMatch loop!
  return {
    t: 'RawStmt',
    code: `{
      const re = /([a-z]+)(\\d+)/g;
      let __sum = 0;
      for (let __k = 0; __k < 120; __k++) {
        re.lastIndex = (__k === 100) ? 3 : 0;
        let m;
        while ((m = re.exec("a10 b20 c30")) !== null) {
          __sum += Number(m[2]) + m.index;
          if (__k === 90) re.lastIndex += 1;
        }
      }
      __t(__sum);
    }`,
  };
}

function genStrictArgsStmt(ctx, depth) {
  const rng = ctx.rng;
  const f = ctx.fresh('sa');
  const mode = rng.int(0, 2);
  if (mode === 0) {
    // Mapped vs unmapped arguments with default param + var shadowing
    return {
      t: 'RawStmt',
      code: `{
        function ${f}(a = 1, b = () => a) {
          arguments[0] = 99;
          var a = 50;
          return [a, b(), arguments[0], arguments.length];
        }
        __t(${f}(10));
        __t(${f}());
      }`,
    };
  }
  if (mode === 1) {
    // Mapped arguments in sloppy vs strict!
    return {
      t: 'RawStmt',
      code: `{
        function ${f}(a, b) {
          arguments[0] = 42;
          b = 88;
          return [a, arguments[0], b, arguments[1]];
        }
        __t(${f}(1, 2));
      }`,
    };
  }
  // Class expression inner binding immutability + dynamic prototype swap on super!
  return {
    t: 'RawStmt',
    code: `{
      const P1 = { x: 10, get g() { return this.x + 1; } };
      const P2 = { x: 20, get g() { return this.x + 2; } };
      const o = { x: 5, m() { return (() => super.g)(); } };
      Object.setPrototypeOf(o, P1);
      const r1 = o.m();
      Object.setPrototypeOf(o, P2);
      const r2 = o.m();
      __t([r1, r2]);
    }`,
  };
}

// ============================================================================
// 5. Class AST Generator (BUG-34/35 family + full ES2025 classes)
// ============================================================================
function genClassNode(ctx, depth, isExpr) {
  const rng = ctx.rng;
  const saved = ctx.saveFlags();
  const name = isExpr ? (rng.bool(0.6) ? ctx.fresh('CE') : null) : ctx.fresh('C');

  const existingClasses = ctx.allVars().filter((v) => v.hint === 'class');
  let superClass = null;
  let isDerived = false;
  const extChoice = rng.weighted([
    ['none', 30],
    ['existing', existingClasses.length ? 35 : 0],
    ['null', 8],
    ['builtin', 10],
    ['computed', existingClasses.length ? 12 : 4],
    ['inlineBase', 18],
  ]);

  if (extChoice === 'existing') {
    superClass = { t: 'Id', name: rng.pick(existingClasses).name };
    isDerived = true;
  } else if (extChoice === 'null') {
    superClass = { t: 'Lit', v: null };
    isDerived = true;
  } else if (extChoice === 'builtin') {
    superClass = { t: 'Id', name: rng.pick(['Array', 'Map', 'Set', 'Error']) };
    isDerived = true;
  } else if (extChoice === 'computed') {
    const base = existingClasses.length
      ? { t: 'Id', name: rng.pick(existingClasses).name }
      : { t: 'ClassExpr', name: null, superClass: null, members: [{ kind: 'method', isStatic: false, isPriv: false, computed: false, key: 'm', isAsync: false, isGen: false, params: [], body: { t: 'Block', stmts: [{ t: 'Return', arg: { t: 'Lit', v: 10 } }] } }] };
    superClass = genTraceExpr(ctx, base);
    isDerived = true;
  } else if (extChoice === 'inlineBase') {
    superClass = {
      t: 'ClassExpr',
      name: null,
      superClass: null,
      members: [
        { kind: 'field', isStatic: false, isPriv: false, computed: false, key: 'bx', init: { t: 'Lit', v: 10 } },
        { kind: 'field', isStatic: true, isPriv: false, computed: false, key: 'sbx', init: { t: 'Lit', v: 100 } },
        { kind: 'method', isStatic: false, isPriv: false, computed: false, key: 'bm', isAsync: false, isGen: false, params: [{ t: 'IdPat', name: 'q' }], body: { t: 'Block', stmts: [{ t: 'Return', arg: { t: 'Bin', op: '+', l: { t: 'Member', obj: { t: 'This' }, prop: 'bx', computed: false }, r: { t: 'Bin', op: '||', l: { t: 'Id', name: 'q' }, r: { t: 'Lit', v: 1 } } } }] } },
        { kind: 'get', isStatic: false, isPriv: false, computed: false, key: 'bg', params: [], body: { t: 'Block', stmts: [{ t: 'Return', arg: { t: 'Member', obj: { t: 'This' }, prop: 'bx', computed: false } }] } },
        { kind: 'set', isStatic: false, isPriv: false, computed: false, key: 'bg', params: [{ t: 'IdPat', name: 'nv' }], body: { t: 'Block', stmts: [{ t: 'ExprStmt', e: { t: 'Assign', op: '=', l: { t: 'Member', obj: { t: 'This' }, prop: 'bx', computed: false }, r: { t: 'Id', name: 'nv' } } }] } },
        { kind: 'method', isStatic: true, isPriv: false, computed: false, key: 'sbm', isAsync: false, isGen: false, params: [], body: { t: 'Block', stmts: [{ t: 'Return', arg: { t: 'Member', obj: { t: 'This' }, prop: 'sbx', computed: false } }] } },
      ],
    };
    isDerived = true;
  }

  // Class body is ALWAYS strict, and field initializers / static blocks are NOT async or generator!
  ctx.strict = true;
  ctx.inClass = true;
  ctx.inAsync = false;
  ctx.inGen = false;
  ctx.inLoop = false;
  ctx.inSwitch = false;
  ctx.loopLabels = [];
  ctx.blockLabels = [];

  const privInfo = {
    instFields: [ctx.fresh('#p')],
    instMethods: rng.bool(0.55) ? [ctx.fresh('#pm')] : [],
    instGetters: rng.bool(0.35) ? [ctx.fresh('#pg')] : [],
    staticFields: rng.bool(0.45) ? [ctx.fresh('#sp')] : [],
    staticMethods: rng.bool(0.35) ? [ctx.fresh('#sm')] : [],
  };
  ctx.privStack.push(privInfo);
  ctx.pushScope();
  if (name) ctx.declare(name, 'classExprSelf', 'class');

  const members = [];

  for (const pf of privInfo.instFields) {
    ctx.inFieldInit = true;
    ctx.inMethodWithSuper = true;
    ctx.inAsync = false;
    ctx.inGen = false;
    ctx.argumentsAllowed = false;
    ctx.newTargetAllowed = true;
    ctx.canReturn = false;
    members.push({ kind: 'field', isStatic: false, isPriv: true, computed: false, key: pf, init: genClassFieldInit(ctx, depth + 1, false, isDerived) });
  }
  for (const spf of privInfo.staticFields) {
    ctx.inFieldInit = true;
    ctx.inMethodWithSuper = true;
    ctx.inAsync = false;
    ctx.inGen = false;
    ctx.argumentsAllowed = false;
    ctx.newTargetAllowed = true;
    ctx.canReturn = false;
    members.push({ kind: 'field', isStatic: true, isPriv: true, computed: false, key: spf, init: genClassFieldInit(ctx, depth + 1, true, isDerived) });
  }
  for (const pm of privInfo.instMethods) {
    members.push(genClassMethod(ctx, depth + 1, { isStatic: false, isPriv: true, key: pm, isDerived }));
  }
  for (const pg of privInfo.instGetters) {
    members.push(genClassAccessor(ctx, depth + 1, { kind: 'get', isStatic: false, isPriv: true, key: pg, isDerived }));
    if (rng.bool(0.5)) members.push(genClassAccessor(ctx, depth + 1, { kind: 'set', isStatic: false, isPriv: true, key: pg, isDerived }));
  }
  for (const sm of privInfo.staticMethods) {
    members.push(genClassMethod(ctx, depth + 1, { isStatic: true, isPriv: true, key: sm, isDerived }));
  }

  const hasCtor = rng.bool(0.58);
  if (hasCtor) members.push(genClassCtor(ctx, depth + 1, isDerived, superClass));

  const extraCount = rng.int(2, 5);
  const usedMethodKeys = new Set();
  for (let i = 0; i < extraCount && ctx.nodeBudget > 0; i++) {
    const mk = rng.weighted([
      ['pubField', 16],
      ['arrowField', ctx.w('super_arrows', 16) + ctx.w('detached_calls', 10)],
      ['staticField', 12],
      ['staticBlock', ctx.w('classes', 12) + ctx.w('super_arrows', 10)],
      ['method', 16],
      ['staticMethod', 10],
      ['getset', 12],
    ]);

    if (mk === 'pubField' || mk === 'arrowField' || mk === 'staticField') {
      const isStatic = mk === 'staticField';
      const computed = rng.bool(0.25);
      const key = computed ? genTraceExpr(ctx, { t: 'Lit', v: rng.pick(['cf0', 'cf1', 'bx', 'a']) }) : rng.pick(['f0', 'f1', 'bx', 'fn', 'cb', 'val']);
      ctx.inFieldInit = true;
      ctx.inMethodWithSuper = true;
      ctx.inAsync = false;
      ctx.inGen = false;
      ctx.argumentsAllowed = false;
      ctx.newTargetAllowed = true;
      ctx.canReturn = false;
      const init = mk === 'arrowField'
        ? genSuperCapturingArrow(ctx, depth + 1, isStatic, isDerived)
        : genClassFieldInit(ctx, depth + 1, isStatic, isDerived);
      members.push({ kind: 'field', isStatic, isPriv: false, computed, key, init });
    } else if (mk === 'staticBlock') {
      ctx.inStaticBlock = true;
      ctx.inMethodWithSuper = true;
      ctx.inFieldInit = false;
      ctx.inAsync = false;
      ctx.inGen = false;
      ctx.argumentsAllowed = false;
      ctx.newTargetAllowed = true;
      ctx.canReturn = false;
      ctx.pushScope();
      const sbStmts = [
        { t: 'ExprStmt', e: genTraceExpr(ctx, { t: 'Lit', v: ctx.fresh('sb') }) },
      ];
      if (isDerived && rng.bool(0.6)) {
        const arrow = genSuperCapturingArrow(ctx, depth + 2, true, isDerived);
        sbStmts.push({ t: 'ExprStmt', e: { t: 'Assign', op: '=', l: { t: 'Member', obj: { t: 'This' }, prop: 'sbArrow', computed: false }, r: arrow } });
        sbStmts.push({ t: 'ExprStmt', e: genTraceExpr(ctx, { t: 'Call', callee: { t: 'Member', obj: { t: 'This' }, prop: 'sbArrow', computed: false }, args: [] }) });
      }
      if (rng.bool(0.5)) sbStmts.push(genSimpleStmt(ctx, depth + 1));
      ctx.popScope();
      members.push({ kind: 'staticBlock', body: { t: 'Block', stmts: sbStmts } });
    } else if (mk === 'method' || mk === 'staticMethod') {
      const isStatic = mk === 'staticMethod';
      const computed = rng.bool(0.22);
      const rawKey = rng.pick(['m0', 'm1', 'bm', 'sbm', 'run', 'check']);
      const key = computed ? genTraceExpr(ctx, { t: 'Lit', v: rawKey }) : rawKey;
      members.push(genClassMethod(ctx, depth + 1, { isStatic, isPriv: false, computed, key, isDerived }));
    } else if (mk === 'getset') {
      const isStatic = rng.bool(0.3);
      const gk = rng.pick(['g0', 'bg', 'val']);
      if (usedMethodKeys.has((isStatic ? 'S:' : 'I:') + gk)) continue;
      usedMethodKeys.add((isStatic ? 'S:' : 'I:') + gk);
      members.push(genClassAccessor(ctx, depth + 1, { kind: 'get', isStatic, isPriv: false, key: gk, isDerived }));
      if (rng.bool(0.65)) {
        members.push(genClassAccessor(ctx, depth + 1, { kind: 'set', isStatic, isPriv: false, key: gk, isDerived }));
      }
    }
  }

  ctx.popScope();
  ctx.privStack.pop();
  ctx.restoreFlags(saved);

  return { t: isExpr ? 'ClassExpr' : 'ClassDecl', name, superClass, members };
}

function genClassFieldInit(ctx, depth, isStatic, isDerived) {
  const rng = ctx.rng;
  const pick = rng.weighted([
    ['arrow', ctx.w('super_arrows', 25)],
    ['superProp', isDerived ? 18 : 0],
    ['expr', 30],
    ['brand', 10],
    ['none', 8],
  ]);
  if (pick === 'none') return null;
  if (pick === 'arrow') return genSuperCapturingArrow(ctx, depth + 1, isStatic, isDerived);
  if (pick === 'superProp') {
    return isStatic
      ? { t: 'Member', obj: { t: 'Super' }, prop: 'sbx', computed: false }
      : { t: 'Member', obj: { t: 'Super' }, prop: 'bg', computed: false };
  }
  if (pick === 'brand') {
    const p = ctx.curPriv();
    const pn = isStatic && p.staticFields.length ? p.staticFields[0] : p.instFields[0];
    return { t: 'PrivIn', priv: pn, rhs: { t: 'This' } };
  }
  return genExpr(ctx, depth + 1);
}

function genSuperCapturingArrow(ctx, depth, isStatic, isDerived) {
  const rng = ctx.rng;
  const saved = ctx.saveFlags();
  ctx.inLoop = false;
  ctx.inSwitch = false;
  ctx.loopLabels = [];
  ctx.blockLabels = [];
  ctx.canReturn = true;
  ctx.inAsync = false;
  ctx.inGen = false;
  ctx.pushScope();
  const argName = ctx.fresh('a');
  ctx.declare(argName, 'param', 'any');

  const p = ctx.curPriv();
  const parts = [];
  parts.push({ t: 'Member', obj: { t: 'This' }, prop: isStatic ? 'sbx' : 'bx', computed: false });
  if (isDerived) {
    if (isStatic) {
      parts.push(rng.bool(0.5)
        ? { t: 'Member', obj: { t: 'Super' }, prop: 'sbx', computed: false }
        : { t: 'OptCall', callee: { t: 'Member', obj: { t: 'Super' }, prop: 'sbm', computed: false }, args: [] });
    } else {
      const sChoice = rng.int(0, 4);
      if (sChoice === 0) parts.push({ t: 'Member', obj: { t: 'Super' }, prop: 'bg', computed: false });
      else if (sChoice === 1) parts.push({ t: 'OptCall', callee: { t: 'Member', obj: { t: 'Super' }, prop: 'bm', computed: false }, args: [{ t: 'Id', name: argName }] });
      else if (sChoice === 2) parts.push({ t: 'Assign', op: '=', l: { t: 'Member', obj: { t: 'Super' }, prop: 'bg', computed: false }, r: { t: 'Lit', v: 42 } });
      else if (sChoice === 3) parts.push({ t: 'Update', op: '++', prefix: false, arg: { t: 'Member', obj: { t: 'Super' }, prop: 'bg', computed: false } });
      else parts.push({ t: 'Assign', op: '??=', l: { t: 'Member', obj: { t: 'Super' }, prop: 'bg', computed: false }, r: { t: 'Lit', v: 77 } });
    }
  }
  if (p) {
    const pn = isStatic ? p.staticFields[0] : p.instFields[0];
    if (pn && rng.bool(0.6)) parts.push({ t: 'PrivIn', priv: pn, rhs: { t: 'This' } });
    if (!isStatic && p.instGetters.length && rng.bool(0.4)) {
      parts.push({ t: 'Member', obj: { t: 'This' }, prop: p.instGetters[0], computed: false });
    }
  }
  if (ctx.newTargetAllowed && rng.bool(0.4)) {
    parts.push({ t: 'Unary', op: 'typeof', arg: { t: 'NewTarget' } });
  }
  ctx.popScope();
  ctx.restoreFlags(saved);

  return {
    t: 'Arrow',
    isAsync: false,
    params: [{ t: 'AssignPat', l: { t: 'IdPat', name: argName }, r: { t: 'Lit', v: 3 } }],
    body: { t: 'Arr', elems: parts },
  };
}

function genClassCtor(ctx, depth, isDerived, superClass) {
  const rng = ctx.rng;
  const saved = ctx.saveFlags();
  ctx.inMethodWithSuper = true;
  ctx.inDerivedCtor = isDerived;
  ctx.inFieldInit = false;
  ctx.inStaticBlock = false;
  ctx.argumentsAllowed = true;
  ctx.newTargetAllowed = true;
  ctx.canReturn = true;
  ctx.inAsync = false;
  ctx.inGen = false;
  ctx.pushScope();
  const p0 = ctx.fresh('cp');
  ctx.declare(p0, 'param', 'any');
  const stmts = [];

  if (isDerived) {
    if (superClass && superClass.t === 'Lit' && superClass.v === null) {
      if (rng.bool(0.6)) {
        stmts.push({ t: 'Return', arg: { t: 'Obj', props: [{ kind: 'init', k: 'fromNullExt', v: { t: 'Id', name: p0 } }] } });
      } else {
        stmts.push({ t: 'ExprStmt', e: { t: 'Call', callee: { t: 'Super' }, args: [] } });
      }
    } else {
      if (rng.bool(0.22)) {
        stmts.push({
          t: 'ExprStmt',
          e: { t: 'Call', callee: { t: 'Arrow', isAsync: false, params: [], body: { t: 'Call', callee: { t: 'Super' }, args: [] } }, args: [] },
        });
      } else {
        stmts.push({ t: 'ExprStmt', e: { t: 'Call', callee: { t: 'Super' }, args: [] } });
      }
      stmts.push({ t: 'ExprStmt', e: { t: 'Assign', op: '=', l: { t: 'Member', obj: { t: 'This' }, prop: 'cval', computed: false }, r: { t: 'Bin', op: '??', l: { t: 'Id', name: p0 }, r: { t: 'Lit', v: 7 } } } });
      if (rng.bool(0.18)) {
        stmts.push({ t: 'Return', arg: rng.bool(0.65) ? { t: 'Obj', props: [{ kind: 'init', k: 'override', v: { t: 'Lit', v: 1 } }] } : { t: 'Lit', v: 99 } });
      }
    }
  } else {
    stmts.push({ t: 'ExprStmt', e: { t: 'Assign', op: '=', l: { t: 'Member', obj: { t: 'This' }, prop: 'cval', computed: false }, r: { t: 'Bin', op: '??', l: { t: 'Id', name: p0 }, r: { t: 'Lit', v: 5 } } } });
    if (rng.bool(0.35)) {
      stmts.push({
        t: 'ExprStmt',
        e: {
          t: 'Assign',
          op: '=',
          l: { t: 'Member', obj: { t: 'This' }, prop: 'ctorArrow', computed: false },
          r: { t: 'Arrow', isAsync: false, params: [], body: { t: 'Arr', elems: [{ t: 'Member', obj: { t: 'This' }, prop: 'cval', computed: false }, { t: 'Unary', op: 'typeof', arg: { t: 'NewTarget' } }, { t: 'Member', obj: { t: 'Id', name: 'arguments' }, prop: 'length', computed: false }] } },
        },
      });
    }
  }

  ctx.popScope();
  ctx.restoreFlags(saved);
  return { kind: 'ctor', params: [{ t: 'IdPat', name: p0 }], body: { t: 'Block', stmts } };
}

function genClassMethod(ctx, depth, { isStatic, isPriv, computed = false, key, isDerived }) {
  const rng = ctx.rng;
  const saved = ctx.saveFlags();
  ctx.inMethodWithSuper = true;
  ctx.inDerivedCtor = false;
  ctx.inFieldInit = false;
  ctx.inStaticBlock = false;
  ctx.argumentsAllowed = true;
  ctx.newTargetAllowed = true;
  ctx.canReturn = true;
  const isAsync = rng.bool(0.12);
  const isGen = !isPriv && rng.bool(0.12);
  ctx.inAsync = isAsync;
  ctx.inGen = isGen;

  ctx.pushScope();
  const p0 = ctx.fresh('mp');
  ctx.declare(p0, 'param', 'any');
  const stmts = [];
  const p = ctx.curPriv();

  if (isDerived && rng.bool(0.55)) {
    const mode = rng.int(0, 4);
    if (mode === 0) {
      stmts.push({ t: 'ExprStmt', e: genTraceExpr(ctx, { t: 'Member', obj: { t: 'Super' }, prop: isStatic ? 'sbx' : 'bg', computed: false }) });
    } else if (mode === 1) {
      stmts.push({ t: 'ExprStmt', e: { t: 'Assign', op: '=', l: { t: 'Member', obj: { t: 'Super' }, prop: isStatic ? 'sbx' : 'bg', computed: false }, r: { t: 'Bin', op: '??', l: { t: 'Id', name: p0 }, r: { t: 'Lit', v: 12 } } } });
    } else if (mode === 2) {
      stmts.push({ t: 'ExprStmt', e: { t: 'Assign', op: '+=', l: { t: 'Member', obj: { t: 'Super' }, prop: { t: 'Lit', v: isStatic ? 'sbx' : 'bg' }, computed: true }, r: { t: 'Lit', v: 3 } } });
    } else if (mode === 3) {
      const arr = genSuperCapturingArrow(ctx, depth + 1, isStatic, isDerived);
      stmts.push({ t: 'Return', arg: rng.bool(0.5) ? { t: 'Call', callee: arr, args: [{ t: 'Id', name: p0 }] } : arr });
    } else {
      stmts.push({ t: 'Try', tryBlk: { t: 'Block', stmts: [{ t: 'ExprStmt', e: { t: 'Unary', op: 'delete', arg: { t: 'Member', obj: { t: 'Super' }, prop: 'bx', computed: false } } }] }, catchClause: { param: { t: 'IdPat', name: 'se' }, body: { t: 'Block', stmts: [{ t: 'ExprStmt', e: genTraceExpr(ctx, { t: 'ErrName', e: { t: 'Id', name: 'se' } }) }] } }, finBlk: null });
    }
  }

  if (p && rng.bool(0.55)) {
    const pn = isStatic && p.staticFields.length ? p.staticFields[0] : p.instFields[0];
    if (pn) {
      stmts.push({
        t: 'If',
        test: { t: 'PrivIn', priv: pn, rhs: { t: 'This' } },
        cons: { t: 'Block', stmts: [{ t: 'Return', arg: { t: 'Member', obj: { t: 'This' }, prop: pn, computed: false } }] },
        alt: { t: 'Block', stmts: [{ t: 'Return', arg: { t: 'Lit', v: 'noBrand' } }] },
      });
    }
  }

  if (stmts.length === 0 || stmts[stmts.length - 1].t !== 'Return') {
    stmts.push({ t: 'Return', arg: genExpr(ctx, depth + 1) });
  }

  ctx.popScope();
  ctx.restoreFlags(saved);
  return { kind: 'method', isStatic, isPriv, computed, key, isAsync, isGen, params: [{ t: 'IdPat', name: p0 }], body: { t: 'Block', stmts } };
}

function genClassAccessor(ctx, depth, { kind, isStatic, isPriv = false, key, isDerived }) {
  const saved = ctx.saveFlags();
  ctx.inMethodWithSuper = true;
  ctx.inDerivedCtor = false;
  ctx.inFieldInit = false;
  ctx.inStaticBlock = false;
  ctx.argumentsAllowed = true;
  ctx.newTargetAllowed = true;
  ctx.canReturn = true;
  ctx.inAsync = false;
  ctx.inGen = false;
  ctx.pushScope();
  const params = kind === 'set' ? [{ t: 'IdPat', name: 'sv' }] : [];
  if (kind === 'set') ctx.declare('sv', 'param', 'any');
  const stmts = [
    { t: 'ExprStmt', e: genTraceExpr(ctx, { t: 'Lit', v: `${kind}:${key}` }) },
  ];
  if (kind === 'get') {
    stmts.push({
      t: 'Return',
      arg: isDerived
        ? { t: 'Member', obj: { t: 'Super' }, prop: isStatic ? 'sbx' : 'bg', computed: false }
        : { t: 'Member', obj: { t: 'This' }, prop: 'cval', computed: false },
    });
  } else {
    stmts.push({
      t: 'ExprStmt',
      e: { t: 'Assign', op: '=', l: { t: 'Member', obj: { t: 'This' }, prop: '_sv', computed: false }, r: { t: 'Id', name: 'sv' } },
    });
  }
  ctx.popScope();
  ctx.restoreFlags(saved);
  return { kind, isStatic, isPriv, computed: false, key, params, body: { t: 'Block', stmts } };
}

function genClassUseStmt(ctx, depth) {
  const rng = ctx.rng;
  const cls = ctx.pickVar((v) => v.hint === 'class');
  if (!cls) return genSimpleStmt(ctx, depth);
  const inst = ctx.fresh('ins');
  ctx.declare(inst, 'let', 'obj');
  const stmts = [
    { t: 'VarDecl', kind: 'let', pat: { t: 'IdPat', name: inst }, init: { t: 'New', callee: { t: 'Id', name: cls.name }, args: [genExpr(ctx, depth + 2)] } },
  ];
  const prop = rng.pick(['m0', 'm1', 'bm', 'fn', 'cb', 'f0', 'ctorArrow', 'run', 'check', 'g0', 'bg']);
  const mode = rng.int(0, 4);
  if (mode === 0) {
    const fnv = ctx.fresh('df');
    stmts.push({ t: 'VarDecl', kind: 'const', pat: { t: 'IdPat', name: fnv }, init: { t: 'Member', obj: { t: 'Id', name: inst }, prop, computed: false } });
    stmts.push({
      t: 'ExprStmt',
      e: genTraceExpr(ctx, {
        t: 'Cond',
        test: { t: 'Bin', op: '===', l: { t: 'Unary', op: 'typeof', arg: { t: 'Id', name: fnv } }, r: { t: 'Lit', v: 'function' } },
        cons: rng.pick([
          { t: 'Call', callee: { t: 'Id', name: fnv }, args: [{ t: 'Lit', v: 5 }] },
          { t: 'Call', callee: { t: 'Member', obj: { t: 'Id', name: fnv }, prop: 'call', computed: false }, args: [{ t: 'Lit', v: null }, { t: 'Lit', v: 6 }] },
          { t: 'Call', callee: { t: 'Member', obj: { t: 'Arr', elems: [{ t: 'Id', name: fnv }] }, prop: { t: 'Lit', v: 0 }, computed: true }, args: [{ t: 'Lit', v: 7 }] },
        ]),
        alt: { t: 'Id', name: fnv },
      }),
    });
  } else if (mode === 1) {
    const sp = rng.pick(['sbm', 'm0', 'sbArrow', 'g0']);
    const fnv = ctx.fresh('sf');
    stmts.push({ t: 'VarDecl', kind: 'const', pat: { t: 'IdPat', name: fnv }, init: { t: 'Member', obj: { t: 'Id', name: cls.name }, prop: sp, computed: false } });
    stmts.push({
      t: 'ExprStmt',
      e: genTraceExpr(ctx, {
        t: 'Cond',
        test: { t: 'Bin', op: '===', l: { t: 'Unary', op: 'typeof', arg: { t: 'Id', name: fnv } }, r: { t: 'Lit', v: 'function' } },
        cons: { t: 'Call', callee: { t: 'Id', name: fnv }, args: [] },
        alt: { t: 'Id', name: fnv },
      }),
    });
  } else if (mode === 2) {
    stmts.push({ t: 'ExprStmt', e: genTraceExpr(ctx, { t: 'OptCall', callee: { t: 'OptMember', obj: { t: 'Id', name: inst }, prop, computed: false }, args: [{ t: 'Lit', v: 2 }] }) });
    stmts.push({ t: 'ExprStmt', e: { t: 'Unary', op: 'delete', arg: { t: 'Member', obj: { t: 'Id', name: inst }, prop: 'f0', computed: false } } });
  } else if (mode === 3) {
    stmts.push({
      t: 'ExprStmt',
      e: genTraceExpr(ctx, {
        t: 'OptCall',
        callee: { t: 'Member', obj: { t: 'Member', obj: { t: 'Id', name: inst }, prop, computed: false }, prop: 'call', computed: false },
        args: [rng.bool(0.5) ? { t: 'Obj', props: [] } : { t: 'New', callee: { t: 'Id', name: 'Proxy' }, args: [{ t: 'Id', name: inst }, { t: 'Obj', props: [] }] }],
      }),
    });
  } else {
    stmts.push({ t: 'ExprStmt', e: { t: 'Assign', op: '=', l: { t: 'Member', obj: { t: 'Id', name: inst }, prop: 'bg', computed: false }, r: { t: 'Lit', v: 33 } } });
    stmts.push({ t: 'ExprStmt', e: genTraceExpr(ctx, { t: 'Bin', op: 'instanceof', l: { t: 'Id', name: inst }, r: { t: 'Id', name: cls.name } }) });
  }

  return {
    t: 'Try',
    tryBlk: { t: 'Block', stmts },
    catchClause: { param: { t: 'IdPat', name: 'ce' }, body: { t: 'Block', stmts: [{ t: 'ExprStmt', e: genTraceExpr(ctx, { t: 'ErrName', e: { t: 'Id', name: 'ce' } }) }] } },
    finBlk: null,
  };
}

function genDetachedCallStmt(ctx, depth) {
  const rng = ctx.rng;
  const protoName = ctx.fresh('pr');
  const objName = ctx.fresh('ob');
  ctx.declare(protoName, 'const', 'obj');
  ctx.declare(objName, 'const', 'obj');
  const stmts = [
    {
      t: 'VarDecl',
      kind: 'const',
      pat: { t: 'IdPat', name: protoName },
      init: {
        t: 'Obj',
        props: [
          { kind: 'init', k: 'x', v: { t: 'Lit', v: 11 } },
          { kind: 'method', k: 'ping', params: [], body: { t: 'Block', stmts: [{ t: 'Return', arg: { t: 'Member', obj: { t: 'This' }, prop: 'x', computed: false } }] } },
        ],
      },
    },
    {
      t: 'VarDecl',
      kind: 'const',
      pat: { t: 'IdPat', name: objName },
      init: {
        t: 'Obj',
        props: [
          { kind: 'init', k: 'x', v: { t: 'Lit', v: 22 } },
          {
            kind: 'method',
            k: 'run',
            params: [],
            body: {
              t: 'Block',
              stmts: [
                { t: 'Return', arg: rng.bool(0.5)
                  ? { t: 'Arrow', isAsync: false, params: [], body: { t: 'Call', callee: { t: 'Member', obj: { t: 'Super' }, prop: 'ping', computed: false }, args: [] } }
                  : { t: 'Bin', op: '+', l: { t: 'Member', obj: { t: 'Super' }, prop: 'x', computed: false }, r: { t: 'Member', obj: { t: 'This' }, prop: 'x', computed: false } } },
              ],
            },
          },
        ],
      },
    },
    { t: 'ExprStmt', e: { t: 'Call', callee: { t: 'Member', obj: { t: 'Id', name: 'Object' }, prop: 'setPrototypeOf', computed: false }, args: [{ t: 'Id', name: objName }, { t: 'Id', name: protoName }] } },
    {
      t: 'ExprStmt',
      e: genTraceExpr(ctx, rng.pick([
        { t: 'Call', callee: { t: 'Seq', exprs: [{ t: 'Lit', v: 0 }, { t: 'Member', obj: { t: 'Id', name: objName }, prop: 'run', computed: false }] }, args: [] },
        { t: 'Call', callee: { t: 'Member', obj: { t: 'Id', name: objName }, prop: 'run', computed: false }, args: [] },
      ])),
    },
  ];
  return {
    t: 'Try',
    tryBlk: { t: 'Block', stmts },
    catchClause: { param: { t: 'IdPat', name: 'de' }, body: { t: 'Block', stmts: [{ t: 'ExprStmt', e: genTraceExpr(ctx, { t: 'ErrName', e: { t: 'Id', name: 'de' } }) }] } },
    finBlk: null,
  };
}

function genCompoundMutStmt(ctx, depth) {
  const rng = ctx.rng;
  const oVar = ctx.fresh('cm');
  ctx.declare(oVar, 'let', 'obj');
  const op = rng.pick(COMPOUND_OPS);
  const key = rng.pick(['a', 'b', 'x']);
  const initVal = rng.pick([{ t: 'Lit', v: 0 }, { t: 'Lit', v: 2 }, { t: 'Lit', v: null }, { t: 'Lit', v: undefined }, { t: 'Lit', v: '' }, { t: 'Lit', v: 'hi' }]);
  return {
    t: 'Block',
    stmts: [
      { t: 'VarDecl', kind: 'let', pat: { t: 'IdPat', name: oVar }, init: { t: 'Obj', props: [{ kind: 'init', k: key, v: initVal }] } },
      {
        t: 'ExprStmt',
        e: {
          t: 'Assign',
          op,
          l: { t: 'Member', obj: { t: 'Id', name: oVar }, prop: genTraceExpr(ctx, { t: 'Lit', v: key }), computed: true },
          r: {
            t: 'Seq',
            exprs: [
              { t: 'Assign', op: '=', l: { t: 'Id', name: oVar }, r: { t: 'Obj', props: [{ kind: 'init', k: key, v: { t: 'Lit', v: 99 } }] } },
              genTraceExpr(ctx, genExpr(ctx, depth + 2)),
            ],
          },
        },
      },
      { t: 'ExprStmt', e: genTraceExpr(ctx, { t: 'Member', obj: { t: 'Id', name: oVar }, prop: key, computed: false }) },
    ],
  };
}

function genBuiltinStmt(ctx, depth) {
  const rng = ctx.rng;
  const pick = rng.weighted([
    ['objEntriesMut', ctx.w('jit_poly', 14) + 7],
    ['arrMethods', ctx.w('builtins_arrays', 20)],
    ['mapSetMut', ctx.w('builtins_collections', 20)],
    ['regexpLoop', ctx.w('regexp_json', 20)],
    ['jsonRoundtrip', ctx.w('regexp_json', 15)],
    ['promiseAll', ctx.inAsync ? ctx.w('async_gen', 20) : 0],
    ['defineProp', ctx.w('proxies', 12) + 8],
    ['typedOps', ctx.w('bigint_typed', 16)],
    ['dataView', ctx.w('bigint_typed', 12)],
  ]);

  if (pick === 'objEntriesMut') {
    const o = ctx.fresh('oe');
    const k = ctx.fresh('ek');
    const v = ctx.fresh('ev');
    ctx.declare(o, 'const', 'obj');
    return {
      t: 'Block',
      stmts: [
        { t: 'VarDecl', kind: 'const', pat: { t: 'IdPat', name: o }, init: genObjLit(ctx, depth + 2) },
        {
          t: 'ForOf',
          isAwait: false,
          kind: 'const',
          item: `[${k}, ${v}]`,
          rhs: { t: 'Call', callee: { t: 'Member', obj: { t: 'Id', name: 'Object' }, prop: rng.pick(['entries', 'keys']), computed: false }, args: [{ t: 'Id', name: o }] },
          body: {
            t: 'Block',
            stmts: [
              { t: 'ExprStmt', e: { t: 'Unary', op: 'delete', arg: { t: 'Member', obj: { t: 'Id', name: o }, prop: 'b', computed: false } } },
              { t: 'ExprStmt', e: genTraceExpr(ctx, { t: 'Id', name: k }) },
            ],
          },
        },
      ],
    };
  }
  if (pick === 'arrMethods') {
    const a = ctx.fresh('ar');
    ctx.declare(a, 'const', 'arr');
    const m = rng.pick(['map', 'filter', 'reduce', 'flatMap', 'sort', 'toSorted', 'toReversed', 'with', 'flat', 'findLast']);
    let call;
    if (m === 'flat') {
      call = { t: 'Call', callee: { t: 'Member', obj: { t: 'Id', name: a }, prop: 'flat', computed: false }, args: [{ t: 'Lit', v: 2 }] };
    } else if (m === 'toReversed') {
      call = { t: 'Call', callee: { t: 'Member', obj: { t: 'Id', name: a }, prop: 'toReversed', computed: false }, args: [] };
    } else if (m === 'with') {
      call = { t: 'Call', callee: { t: 'Member', obj: { t: 'Id', name: a }, prop: 'with', computed: false }, args: [{ t: 'Lit', v: -1 }, { t: 'Lit', v: 99 }] };
    } else if (m === 'reduce') {
      call = { t: 'Call', callee: { t: 'Member', obj: { t: 'Id', name: a }, prop: 'reduce', computed: false }, args: [{ t: 'Arrow', isAsync: false, params: [{ t: 'IdPat', name: 'ac' }, { t: 'IdPat', name: 'el' }], body: { t: 'Bin', op: '+', l: { t: 'Id', name: 'ac' }, r: { t: 'Bin', op: '||', l: { t: 'Id', name: 'el' }, r: { t: 'Lit', v: 0 } } } }, { t: 'Lit', v: 0 }] };
    } else if (m === 'sort' || m === 'toSorted') {
      call = { t: 'Call', callee: { t: 'Member', obj: { t: 'Id', name: a }, prop: m, computed: false }, args: [{ t: 'Arrow', isAsync: false, params: [{ t: 'IdPat', name: 'sa' }, { t: 'IdPat', name: 'sb' }], body: { t: 'Bin', op: '-', l: { t: 'Id', name: 'sb' }, r: { t: 'Id', name: 'sa' } } }] };
    } else if (m === 'findLast') {
      call = { t: 'Call', callee: { t: 'Member', obj: { t: 'Id', name: a }, prop: 'findLast', computed: false }, args: [{ t: 'Arrow', isAsync: false, params: [{ t: 'IdPat', name: 'el' }], body: { t: 'Bin', op: '!=', l: { t: 'Id', name: 'el' }, r: { t: 'Lit', v: null } } }] };
    } else {
      call = { t: 'Call', callee: { t: 'Member', obj: { t: 'Id', name: a }, prop: m, computed: false }, args: [{ t: 'Arrow', isAsync: false, params: [{ t: 'IdPat', name: 'el' }, { t: 'IdPat', name: 'ix' }], body: m === 'flatMap' ? { t: 'Arr', elems: [{ t: 'Id', name: 'el' }, { t: 'Id', name: 'ix' }] } : { t: 'Bin', op: '+', l: { t: 'Id', name: 'el' }, r: { t: 'Id', name: 'ix' } } }] };
    }
    return {
      t: 'Try',
      tryBlk: {
        t: 'Block',
        stmts: [
          { t: 'VarDecl', kind: 'const', pat: { t: 'IdPat', name: a }, init: genArrLit(ctx, depth + 2) },
          { t: 'ExprStmt', e: genTraceExpr(ctx, call) },
        ],
      },
      catchClause: { param: { t: 'IdPat', name: 'ae' }, body: { t: 'Block', stmts: [{ t: 'ExprStmt', e: genTraceExpr(ctx, { t: 'ErrName', e: { t: 'Id', name: 'ae' } }) }] } },
      finBlk: null,
    };
  }
  if (pick === 'mapSetMut') {
    const ms = ctx.fresh('ms');
    const isMap = rng.bool(0.5);
    ctx.declare(ms, 'const', 'obj');
    const it = ctx.fresh('mi');
    return {
      t: 'Block',
      stmts: [
        { t: 'VarDecl', kind: 'const', pat: { t: 'IdPat', name: ms }, init: genCollectionExpr(ctx, depth + 2, isMap) },
        {
          t: 'ForOf',
          isAwait: false,
          kind: 'const',
          item: it,
          rhs: { t: 'Id', name: ms },
          body: {
            t: 'Block',
            stmts: [
              { t: 'ExprStmt', e: genTraceExpr(ctx, { t: 'Id', name: it }) },
              { t: 'ExprStmt', e: { t: 'Call', callee: { t: 'Member', obj: { t: 'Id', name: ms }, prop: 'delete', computed: false }, args: [{ t: 'Lit', v: 2 }] } },
            ],
          },
        },
      ],
    };
  }
  if (pick === 'regexpLoop') {
    const re = ctx.fresh('re');
    ctx.declare(re, 'const', 'obj');
    const pattern = rng.pick(['/(\\w+)=(\\d+)/g', '/a(b)?/gy', '/(?<k>[a-z]+)(\\d+)/g', '/\\d+/g']);
    const str = rng.pick(['a=1 b=2 c=3', 'ababaa', 'x1y22z333', '10-20-30']);
    const op = rng.pick(['exec', 'match', 'replace', 'split']);
    let expr;
    if (op === 'exec') expr = { t: 'Call', callee: { t: 'Member', obj: { t: 'Id', name: re }, prop: 'exec', computed: false }, args: [{ t: 'Lit', v: str }] };
    else if (op === 'replace') expr = { t: 'Call', callee: { t: 'Member', obj: { t: 'Lit', v: str }, prop: 'replace', computed: false }, args: [{ t: 'Id', name: re }, { t: 'Arrow', isAsync: false, params: [{ t: 'IdPat', name: 'm' }, { t: 'IdPat', name: 'g1' }], body: { t: 'Bin', op: '+', l: { t: 'Lit', v: '[' }, r: { t: 'Bin', op: '+', l: { t: 'Id', name: 'g1' }, r: { t: 'Lit', v: ']' } } } }] };
    else expr = { t: 'Call', callee: { t: 'Member', obj: { t: 'Lit', v: str }, prop: op, computed: false }, args: [{ t: 'Id', name: re }] };
    return {
      t: 'Block',
      stmts: [
        { t: 'VarDecl', kind: 'const', pat: { t: 'IdPat', name: re }, init: { t: 'Raw', code: pattern } },
        { t: 'ExprStmt', e: genTraceExpr(ctx, expr) },
        { t: 'ExprStmt', e: genTraceExpr(ctx, { t: 'Member', obj: { t: 'Id', name: re }, prop: 'lastIndex', computed: false }) },
      ],
    };
  }
  if (pick === 'jsonRoundtrip') {
    const o = genObjLit(ctx, depth + 2);
    return {
      t: 'Try',
      tryBlk: {
        t: 'Block',
        stmts: [
          {
            t: 'ExprStmt',
            e: genTraceExpr(ctx, {
              t: 'Call',
              callee: { t: 'Member', obj: { t: 'Id', name: 'JSON' }, prop: 'parse', computed: false },
              args: [
                {
                  t: 'Call',
                  callee: { t: 'Member', obj: { t: 'Id', name: 'JSON' }, prop: 'stringify', computed: false },
                  args: [o, { t: 'Arrow', isAsync: false, params: [{ t: 'IdPat', name: 'jk' }, { t: 'IdPat', name: 'jv' }], body: { t: 'Cond', test: { t: 'Bin', op: '===', l: { t: 'Unary', op: 'typeof', arg: { t: 'Id', name: 'jv' } }, r: { t: 'Lit', v: 'bigint' } }, cons: { t: 'Call', callee: { t: 'Id', name: 'String' }, args: [{ t: 'Id', name: 'jv' }] }, alt: { t: 'Id', name: 'jv' } } }],
                },
                { t: 'Arrow', isAsync: false, params: [{ t: 'IdPat', name: 'rk' }, { t: 'IdPat', name: 'rv' }], body: { t: 'Cond', test: { t: 'Bin', op: '===', l: { t: 'Id', name: 'rk' }, r: { t: 'Lit', v: 'b' } }, cons: { t: 'Id', name: 'undefined' }, alt: { t: 'Id', name: 'rv' } } },
              ],
            }),
          },
        ],
      },
      catchClause: { param: { t: 'IdPat', name: 'je' }, body: { t: 'Block', stmts: [{ t: 'ExprStmt', e: genTraceExpr(ctx, { t: 'ErrName', e: { t: 'Id', name: 'je' } }) }] } },
      finBlk: null,
    };
  }
  if (pick === 'promiseAll') {
    const meth = rng.pick(['all', 'race', 'allSettled']);
    return {
      t: 'Try',
      tryBlk: {
        t: 'Block',
        stmts: [
          {
            t: 'ExprStmt',
            e: genTraceExpr(ctx, {
              t: 'Await',
              arg: {
                t: 'Call',
                callee: { t: 'Member', obj: { t: 'Id', name: 'Promise' }, prop: meth, computed: false },
                args: [{
                  t: 'Arr',
                  elems: [
                    { t: 'Call', callee: { t: 'Member', obj: { t: 'Id', name: 'Promise' }, prop: 'resolve', computed: false }, args: [genExpr(ctx, depth + 2)] },
                    rng.bool(0.35)
                      ? { t: 'Call', callee: { t: 'Member', obj: { t: 'Id', name: 'Promise' }, prop: 'reject', computed: false }, args: [{ t: 'Lit', v: 'rej' }] }
                      : { t: 'Call', callee: { t: 'Member', obj: { t: 'Call', callee: { t: 'Member', obj: { t: 'Id', name: 'Promise' }, prop: 'resolve', computed: false }, args: [{ t: 'Lit', v: 2 }] }, prop: 'then', computed: false }, args: [{ t: 'Arrow', isAsync: false, params: [{ t: 'IdPat', name: 'pv' }], body: { t: 'Bin', op: '+', l: { t: 'Id', name: 'pv' }, r: { t: 'Lit', v: 10 } } }] },
                  ],
                }],
              },
            }),
          },
        ],
      },
      catchClause: { param: { t: 'IdPat', name: 'pe' }, body: { t: 'Block', stmts: [{ t: 'ExprStmt', e: genTraceExpr(ctx, { t: 'Id', name: 'pe' }) }] } },
      finBlk: null,
    };
  }
  if (pick === 'defineProp') {
    const o = ctx.fresh('dp');
    ctx.declare(o, 'const', 'obj');
    return {
      t: 'Try',
      tryBlk: {
        t: 'Block',
        stmts: [
          { t: 'VarDecl', kind: 'const', pat: { t: 'IdPat', name: o }, init: { t: 'Obj', props: [{ kind: 'init', k: 'a', v: { t: 'Lit', v: 1 } }] } },
          {
            t: 'ExprStmt',
            e: {
              t: 'Call',
              callee: { t: 'Member', obj: { t: 'Id', name: 'Object' }, prop: 'defineProperty', computed: false },
              args: [
                { t: 'Id', name: o },
                { t: 'Lit', v: 'a' },
                rng.bool(0.5)
                  ? { t: 'Obj', props: [{ kind: 'init', k: 'value', v: { t: 'Lit', v: 5 } }, { kind: 'init', k: 'writable', v: { t: 'Lit', v: false } }, { kind: 'init', k: 'configurable', v: { t: 'Lit', v: false } }] }
                  : { t: 'Obj', props: [{ kind: 'get', k: 'get', params: [], body: { t: 'Block', stmts: [{ t: 'Return', arg: { t: 'Arrow', isAsync: false, params: [], body: { t: 'Lit', v: 8 } } }] } }] },
              ],
            },
          },
          { t: 'ExprStmt', e: { t: 'Assign', op: '=', l: { t: 'Member', obj: { t: 'Id', name: o }, prop: 'a', computed: false }, r: { t: 'Lit', v: 99 } } },
          { t: 'ExprStmt', e: genTraceExpr(ctx, { t: 'Member', obj: { t: 'Id', name: o }, prop: 'a', computed: false }) },
        ],
      },
      catchClause: { param: { t: 'IdPat', name: 'pe' }, body: { t: 'Block', stmts: [{ t: 'ExprStmt', e: genTraceExpr(ctx, { t: 'ErrName', e: { t: 'Id', name: 'pe' } }) }] } },
      finBlk: null,
    };
  }
  if (pick === 'dataView') {
    return {
      t: 'RawStmt',
      code: `{
        const ab = new ArrayBuffer(16);
        const dv = new DataView(ab, 4, 8);
        dv.setInt32(0, -0x1234567, true);
        dv.setFloat32(4, -0.5, false);
        __t([dv.getInt32(0, true), dv.getInt32(0, false), dv.getFloat32(4, false), dv.getUint8(0)]);
      }`,
    };
  }
  const ta = ctx.fresh('ta');
  ctx.declare(ta, 'const', 'arr');
  return {
    t: 'Block',
    stmts: [
      { t: 'VarDecl', kind: 'const', pat: { t: 'IdPat', name: ta }, init: genTypedArrayExpr(ctx, depth + 2) },
      { t: 'ExprStmt', e: genTraceExpr(ctx, { t: 'Call', callee: { t: 'Member', obj: { t: 'Id', name: ta }, prop: 'subarray', computed: false }, args: [{ t: 'Lit', v: 1 }] }) },
    ],
  };
}

// ============================================================================
// 6. Expression Generators
// ============================================================================
function genExpr(ctx, depth) {
  ctx.nodeBudget--;
  const rng = ctx.rng;
  if (depth >= 4 || ctx.nodeBudget <= 0) return genLeafExpr(ctx);

  const opts = [
    ['leaf', 22],
    ['bin', 18],
    ['unary', 10],
    ['logical', 10],
    ['cond', 8],
    ['assign', 10],
    ['update', 7],
    ['member', 12],
    ['optchain', ctx.w('compound_lhs', 10) + 6],
    ['call', 12],
    ['obj', 10],
    ['arr', 10],
    ['arrow', ctx.w('scopes_closures', 10) + ctx.w('super_arrows', 6)],
    ['fnexpr', ctx.w('scopes_closures', 6)],
    ['classexpr', ctx.w('classes', 8)],
    ['template', 7],
    ['tagged', ctx.w('coercions', 7) + 3],
    ['proxy', ctx.w('proxies', 10)],
    ['coercible', ctx.w('coercions', 10)],
    ['bigint', ctx.w('bigint_typed', 10)],
  ];
  if (ctx.inAsync) opts.push(['await', ctx.w('async_gen', 10)]);
  if (ctx.inMethodWithSuper && !ctx.inDerivedCtor) opts.push(['superProp', ctx.w('super_arrows', 12)]);

  const k = rng.weighted(opts);
  switch (k) {
    case 'leaf': return genLeafExpr(ctx);
    case 'bin': {
      const op = rng.pick(BIN_OPS);
      return { t: 'Bin', op, l: genExpr(ctx, depth + 1), r: genExpr(ctx, depth + 1) };
    }
    case 'unary': {
      const op = rng.pick(['!', '~', '+', '-', 'typeof', 'void']);
      if (op === 'typeof' && rng.bool(0.2)) return { t: 'Unary', op: 'typeof', arg: { t: 'Id', name: '__undecl_xyz' } };
      return { t: 'Unary', op, arg: genExpr(ctx, depth + 1) };
    }
    case 'logical': return { t: 'Bin', op: rng.pick(['&&', '||', '??']), l: genExpr(ctx, depth + 1), r: genExpr(ctx, depth + 1) };
    case 'cond': return { t: 'Cond', test: genExpr(ctx, depth + 1), cons: genExpr(ctx, depth + 1), alt: genExpr(ctx, depth + 1) };
    case 'assign': {
      const v = ctx.pickVar((x) => x.mutable);
      const op = rng.pick(['=', '+=', '-=', '|=', '&&=', '||=', '??=']);
      if (v && rng.bool(0.65)) return { t: 'Assign', op, l: { t: 'Id', name: v.name }, r: genExpr(ctx, depth + 1) };
      const o = ctx.pickVar((x) => x.hint === 'obj' || x.hint === 'arr');
      if (o) {
        const computed = rng.bool(0.4);
        const prop = computed ? genExpr(ctx, depth + 2) : rng.pick(PROP_NAMES);
        return { t: 'Assign', op, l: { t: 'Member', obj: { t: 'Id', name: o.name }, prop, computed }, r: genExpr(ctx, depth + 1) };
      }
      return genLeafExpr(ctx);
    }
    case 'update': {
      const v = ctx.pickVar((x) => x.mutable && x.hint === 'num') || ctx.pickVar((x) => x.mutable);
      if (!v) return genLeafExpr(ctx);
      return { t: 'Update', op: rng.pick(['++', '--']), prefix: rng.bool(0.5), arg: { t: 'Id', name: v.name } };
    }
    case 'member': {
      const o = ctx.pickVar((x) => x.hint === 'obj' || x.hint === 'arr');
      const obj = o ? { t: 'Id', name: o.name } : genObjLit(ctx, depth + 2);
      const computed = rng.bool(0.45);
      const prop = computed ? rng.pick([genExpr(ctx, depth + 2), { t: 'Lit', v: rng.pick(SPECIAL_KEYS) }]) : rng.pick(PROP_NAMES);
      return { t: 'Member', obj, prop, computed };
    }
    case 'optchain': {
      const obj = rng.bool(0.4) ? rng.pick([{ t: 'Lit', v: null }, { t: 'Lit', v: undefined }, genExpr(ctx, depth + 2)]) : genExpr(ctx, depth + 2);
      const sub = rng.int(0, 3);
      if (sub === 0) return { t: 'OptMember', obj, prop: rng.pick(PROP_NAMES), computed: false };
      if (sub === 1) return { t: 'OptMember', obj, prop: genTraceExpr(ctx, { t: 'Lit', v: 'a' }), computed: true };
      if (sub === 2) return { t: 'OptCall', callee: { t: 'OptMember', obj, prop: 'fn', computed: false }, args: [genTraceExpr(ctx, { t: 'Lit', v: 1 })] };
      return { t: 'Member', obj: { t: 'OptMember', obj, prop: 'a', computed: false }, prop: 'b', computed: false, parenObj: rng.bool(0.5) };
    }
    case 'call': {
      const f = ctx.pickVar((x) => x.hint === 'fn');
      if (f) {
        const nargs = rng.int(0, 2);
        const args = [];
        for (let i = 0; i < nargs; i++) args.push(genExpr(ctx, depth + 2));
        return { t: 'Call', callee: { t: 'Id', name: f.name }, args };
      }
      return { t: 'Call', callee: genFnExpr(ctx, depth + 2, rng.bool(0.5)), args: [genExpr(ctx, depth + 2)] };
    }
    case 'obj': return genObjLit(ctx, depth + 1);
    case 'arr': return genArrLit(ctx, depth + 1);
    case 'arrow': return genFnExpr(ctx, depth + 1, true);
    case 'fnexpr': return genFnExpr(ctx, depth + 1, false);
    case 'classexpr': return genClassNode(ctx, depth + 1, true);
    case 'template': return { t: 'Template', parts: [rng.pick(['', 'a']), rng.pick(['-', ':']), ''], exprs: [genExpr(ctx, depth + 1), genExpr(ctx, depth + 2)] };
    case 'tagged': {
      const tag = {
        t: 'Arrow',
        isAsync: false,
        params: [{ t: 'IdPat', name: 'ss' }, { t: 'RestPat', arg: { t: 'IdPat', name: 'vs' } }],
        body: { t: 'Arr', elems: [{ t: 'Member', obj: { t: 'Id', name: 'ss' }, prop: 'raw', computed: false }, { t: 'Id', name: 'vs' }] },
      };
      return { t: 'TaggedTemplate', tag, parts: ['x\\n', 'y'], exprs: [genExpr(ctx, depth + 1)] };
    }
    case 'proxy': return genProxyExpr(ctx, depth + 1);
    case 'coercible': return genCoercibleObj(ctx, depth + 1);
    case 'bigint': return genBigIntExpr(ctx, depth + 1);
    case 'await': return { t: 'Await', arg: genExpr(ctx, depth + 1) };
    case 'superProp': return { t: 'Member', obj: { t: 'Super' }, prop: rng.pick(['bx', 'bg', 'sbx']), computed: false };
    default: return genLeafExpr(ctx);
  }
}

function genLeafExpr(ctx) {
  const rng = ctx.rng;
  // Slightly prefer non-function vars in arithmetic/template leaf positions to reduce [native code] noise
  const v = ctx.pickVar((x) => x.hint !== 'fn' && x.hint !== 'class') || ctx.pickVar();
  if (v && rng.bool(0.5)) return { t: 'Id', name: v.name };
  const c = rng.int(0, 6);
  if (c === 0) return genNumLit(rng);
  if (c === 1) return { t: 'Lit', v: rng.pick(['', 'a', '0', '1', '-0', 'x', 'true', '🚀']) };
  if (c === 2) return { t: 'Lit', v: rng.pick([true, false, null, undefined]) };
  if (c === 3) return { t: 'BigInt', v: rng.pick(['0', '1', '-1', '42', '9007199254740993']) };
  if (c === 4 && ctx.newTargetAllowed) return { t: 'Unary', op: 'typeof', arg: { t: 'NewTarget' } };
  if (c === 5) return { t: 'This' };
  return genNumLit(rng);
}

function genNumLit(rng) {
  return { t: 'Lit', v: rng.pick([0, -0, 1, -1, 2, 3, 7, 42, 1.5, -0.5, 2147483647, -2147483648, 9007199254740991, NaN, Infinity, -Infinity]) };
}

function genObjLit(ctx, depth) {
  const rng = ctx.rng;
  const n = rng.int(1, 3);
  const props = [];
  for (let i = 0; i < n; i++) {
    const pk = rng.weighted([
      ['init', 50],
      ['computed', 16],
      ['get', 12],
      ['set', 7],
      ['spread', 15],
    ]);
    if (pk === 'spread') {
      const src = ctx.pickVar((v) => v.hint === 'obj' || v.hint === 'arr');
      props.push({ kind: 'spread', arg: src ? { t: 'Id', name: src.name } : { t: 'Obj', props: [{ kind: 'init', k: 'sp', v: { t: 'Lit', v: 1 } }] } });
    } else if (pk === 'computed') {
      props.push({ kind: 'init', computed: true, k: genTraceExpr(ctx, { t: 'Lit', v: rng.pick(PROP_NAMES) }), v: genExpr(ctx, depth + 1) });
    } else if (pk === 'get') {
      // Avoid `return __t(this)` inside getter which causes trivial infinite recursion via __canon
      const leaf = genLeafExpr(ctx);
      const safeLeaf = leaf.t === 'This' ? { t: 'Lit', v: rng.int(1, 9) } : leaf;
      props.push({ kind: 'get', k: rng.pick(PROP_NAMES), params: [], body: { t: 'Block', stmts: [{ t: 'Return', arg: genTraceExpr(ctx, safeLeaf) }] } });
    } else if (pk === 'set') {
      props.push({ kind: 'set', k: rng.pick(PROP_NAMES), params: [{ t: 'IdPat', name: 'sv' }], body: { t: 'Block', stmts: [{ t: 'ExprStmt', e: genTraceExpr(ctx, { t: 'Id', name: 'sv' }) }] } });
    } else {
      props.push({ kind: 'init', k: rng.pick(PROP_NAMES), v: genExpr(ctx, depth + 1) });
    }
  }
  return { t: 'Obj', props };
}

function genArrLit(ctx, depth) {
  const rng = ctx.rng;
  const n = rng.int(1, 5);
  const elems = [];
  for (let i = 0; i < n; i++) {
    if (rng.bool(0.18)) elems.push(null);
    else if (rng.bool(0.12)) elems.push({ t: 'Spread', arg: { t: 'Arr', elems: [{ t: 'Lit', v: 1 }, { t: 'Lit', v: 2 }] } });
    else elems.push(genExpr(ctx, depth + 1));
  }
  return { t: 'Arr', elems };
}

function genCoercibleObj(ctx, depth) {
  const rng = ctx.rng;
  const kind = rng.int(0, 2);
  const props = [];
  if (kind === 0) {
    props.push({
      kind: 'method',
      computed: true,
      k: { t: 'Member', obj: { t: 'Id', name: 'Symbol' }, prop: 'toPrimitive', computed: false },
      params: [{ t: 'IdPat', name: 'h' }],
      body: {
        t: 'Block',
        stmts: [
          { t: 'ExprStmt', e: genTraceExpr(ctx, { t: 'Bin', op: '+', l: { t: 'Lit', v: 'toP:' }, r: { t: 'Id', name: 'h' } }) },
          { t: 'Return', arg: { t: 'Cond', test: { t: 'Bin', op: '===', l: { t: 'Id', name: 'h' }, r: { t: 'Lit', v: 'string' } }, cons: { t: 'Lit', v: '7' }, alt: { t: 'Lit', v: 7 } } },
        ],
      },
    });
  } else {
    props.push({
      kind: 'method',
      k: 'valueOf',
      params: [],
      body: { t: 'Block', stmts: [{ t: 'ExprStmt', e: genTraceExpr(ctx, { t: 'Lit', v: 'vOf' }) }, { t: 'Return', arg: kind === 1 ? { t: 'Lit', v: 5 } : { t: 'Obj', props: [] } }] },
    });
    props.push({
      kind: 'method',
      k: 'toString',
      params: [],
      body: { t: 'Block', stmts: [{ t: 'ExprStmt', e: genTraceExpr(ctx, { t: 'Lit', v: 'toS' }) }, { t: 'Return', arg: { t: 'Lit', v: '9' } }] },
    });
  }
  props.push({ kind: 'init', k: 'a', v: { t: 'Lit', v: 3 } });
  return { t: 'Obj', props };
}

function genProxyExpr(ctx, depth) {
  const rng = ctx.rng;
  const target = rng.pick([
    genObjLit(ctx, depth + 2),
    genArrLit(ctx, depth + 2),
    { t: 'FuncExpr', name: null, isAsync: false, isGen: false, params: [{ t: 'IdPat', name: 'pa' }], body: { t: 'Block', stmts: [{ t: 'Return', arg: { t: 'Bin', op: '+', l: { t: 'Id', name: 'pa' }, r: { t: 'Lit', v: 1 } } }] } },
  ]);
  const traps = [];
  if (rng.bool(0.75)) {
    traps.push({
      kind: 'method',
      k: 'get',
      params: [{ t: 'IdPat', name: 'tg' }, { t: 'IdPat', name: 'pk' }, { t: 'IdPat', name: 'rc' }],
      body: {
        t: 'Block',
        stmts: [
          { t: 'ExprStmt', e: genTraceExpr(ctx, { t: 'Bin', op: '+', l: { t: 'Lit', v: 'pg:' }, r: { t: 'Call', callee: { t: 'Id', name: 'String' }, args: [{ t: 'Id', name: 'pk' }] } }) },
          { t: 'Return', arg: { t: 'Call', callee: { t: 'Member', obj: { t: 'Id', name: 'Reflect' }, prop: 'get', computed: false }, args: [{ t: 'Id', name: 'tg' }, { t: 'Id', name: 'pk' }, { t: 'Id', name: 'rc' }] } },
        ],
      },
    });
  }
  if (rng.bool(0.6)) {
    traps.push({
      kind: 'method',
      k: 'set',
      params: [{ t: 'IdPat', name: 'tg' }, { t: 'IdPat', name: 'pk' }, { t: 'IdPat', name: 'pv' }, { t: 'IdPat', name: 'rc' }],
      body: {
        t: 'Block',
        stmts: [
          { t: 'ExprStmt', e: genTraceExpr(ctx, { t: 'Bin', op: '+', l: { t: 'Lit', v: 'ps:' }, r: { t: 'Call', callee: { t: 'Id', name: 'String' }, args: [{ t: 'Id', name: 'pk' }] } }) },
          { t: 'Return', arg: { t: 'Call', callee: { t: 'Member', obj: { t: 'Id', name: 'Reflect' }, prop: 'set', computed: false }, args: [{ t: 'Id', name: 'tg' }, { t: 'Id', name: 'pk' }, { t: 'Id', name: 'pv' }, { t: 'Id', name: 'rc' }] } },
        ],
      },
    });
  }
  if (rng.bool(0.45)) {
    traps.push({
      kind: 'method',
      k: 'has',
      params: [{ t: 'IdPat', name: 'tg' }, { t: 'IdPat', name: 'pk' }],
      body: {
        t: 'Block',
        stmts: [
          { t: 'ExprStmt', e: genTraceExpr(ctx, { t: 'Bin', op: '+', l: { t: 'Lit', v: 'ph:' }, r: { t: 'Call', callee: { t: 'Id', name: 'String' }, args: [{ t: 'Id', name: 'pk' }] } }) },
          { t: 'Return', arg: { t: 'Call', callee: { t: 'Member', obj: { t: 'Id', name: 'Reflect' }, prop: 'has', computed: false }, args: [{ t: 'Id', name: 'tg' }, { t: 'Id', name: 'pk' }] } },
        ],
      },
    });
  }
  if (rng.bool(0.4)) {
    traps.push({
      kind: 'method',
      k: 'ownKeys',
      params: [{ t: 'IdPat', name: 'tg' }],
      body: {
        t: 'Block',
        stmts: [
          { t: 'ExprStmt', e: genTraceExpr(ctx, { t: 'Lit', v: 'pok' }) },
          { t: 'Return', arg: { t: 'Call', callee: { t: 'Member', obj: { t: 'Id', name: 'Reflect' }, prop: 'ownKeys', computed: false }, args: [{ t: 'Id', name: 'tg' }] } },
        ],
      },
    });
  }
  if (rng.bool(0.35)) {
    traps.push({
      kind: 'method',
      k: 'deleteProperty',
      params: [{ t: 'IdPat', name: 'tg' }, { t: 'IdPat', name: 'pk' }],
      body: {
        t: 'Block',
        stmts: [
          { t: 'ExprStmt', e: genTraceExpr(ctx, { t: 'Lit', v: 'pdel' }) },
          { t: 'Return', arg: { t: 'Call', callee: { t: 'Member', obj: { t: 'Id', name: 'Reflect' }, prop: 'deleteProperty', computed: false }, args: [{ t: 'Id', name: 'tg' }, { t: 'Id', name: 'pk' }] } },
        ],
      },
    });
  }
  if (rng.bool(0.35)) {
    traps.push({
      kind: 'method',
      k: 'getOwnPropertyDescriptor',
      params: [{ t: 'IdPat', name: 'tg' }, { t: 'IdPat', name: 'pk' }],
      body: {
        t: 'Block',
        stmts: [
          { t: 'ExprStmt', e: genTraceExpr(ctx, { t: 'Lit', v: 'pgopd' }) },
          { t: 'Return', arg: { t: 'Call', callee: { t: 'Member', obj: { t: 'Id', name: 'Reflect' }, prop: 'getOwnPropertyDescriptor', computed: false }, args: [{ t: 'Id', name: 'tg' }, { t: 'Id', name: 'pk' }] } },
        ],
      },
    });
  }
  if (rng.bool(0.35)) {
    traps.push({
      kind: 'method',
      k: 'apply',
      params: [{ t: 'IdPat', name: 'tg' }, { t: 'IdPat', name: 'th' }, { t: 'IdPat', name: 'al' }],
      body: {
        t: 'Block',
        stmts: [
          { t: 'ExprStmt', e: genTraceExpr(ctx, { t: 'Lit', v: 'papp' }) },
          { t: 'Return', arg: { t: 'Call', callee: { t: 'Member', obj: { t: 'Id', name: 'Reflect' }, prop: 'apply', computed: false }, args: [{ t: 'Id', name: 'tg' }, { t: 'Id', name: 'th' }, { t: 'Id', name: 'al' }] } },
        ],
      },
    });
  }
  return { t: 'New', callee: { t: 'Id', name: 'Proxy' }, args: [target, { t: 'Obj', props: traps }] };
}

function genCollectionExpr(ctx, depth, forceMap = null) {
  const rng = ctx.rng;
  const isMap = forceMap !== null ? forceMap : rng.bool(0.5);
  if (isMap) {
    return {
      t: 'New',
      callee: { t: 'Id', name: 'Map' },
      args: [{
        t: 'Arr',
        elems: [
          { t: 'Arr', elems: [{ t: 'Lit', v: 1 }, { t: 'Lit', v: 'one' }] },
          { t: 'Arr', elems: [{ t: 'Lit', v: -0 }, { t: 'Lit', v: 'nz' }] },
          { t: 'Arr', elems: [{ t: 'Lit', v: 2 }, { t: 'BigInt', v: '2' }] },
          { t: 'Arr', elems: [{ t: 'Id', name: 'NaN' }, { t: 'Lit', v: 'nan' }] },
        ],
      }],
    };
  }
  return {
    t: 'New',
    callee: { t: 'Id', name: 'Set' },
    args: [{ t: 'Arr', elems: [{ t: 'Lit', v: 1 }, { t: 'Lit', v: -0 }, { t: 'Lit', v: 2 }, { t: 'Id', name: 'NaN' }, { t: 'BigInt', v: '1' }] }],
  };
}

function genTypedArrayExpr(ctx, depth) {
  const rng = ctx.rng;
  const kind = rng.pick(['Int32Array', 'Uint8Array', 'Float64Array', 'BigInt64Array']);
  const elems = kind === 'BigInt64Array'
    ? [{ t: 'BigInt', v: '1' }, { t: 'BigInt', v: '-2' }, { t: 'BigInt', v: '300' }]
    : [{ t: 'Lit', v: 1 }, { t: 'Lit', v: -2 }, { t: 'Lit', v: 257 }, { t: 'Lit', v: -0 }];
  return { t: 'New', callee: { t: 'Id', name: kind }, args: [{ t: 'Arr', elems }] };
}

function genBigIntExpr(ctx, depth) {
  const rng = ctx.rng;
  const op = rng.pick(['+', '-', '*', '/', '%', '**', '|', '&', '^', '<<', '>>']);
  const a = { t: 'BigInt', v: rng.pick(['1', '-1', '7', '9007199254740993']) };
  const b = { t: 'BigInt', v: op === '**' || op === '<<' || op === '>>' ? rng.pick(['0', '1', '3', '8']) : rng.pick(['2', '-3', '5']) };
  if (rng.bool(0.25)) {
    return { t: 'Call', callee: { t: 'Member', obj: { t: 'Id', name: 'BigInt' }, prop: rng.pick(['asIntN', 'asUintN']), computed: false }, args: [{ t: 'Lit', v: 8 }, { t: 'Bin', op, l: a, r: b }] };
  }
  return { t: 'Bin', op, l: a, r: b };
}

function genTraceExpr(ctx, expr) {
  return { t: 'Trace', arg: expr };
}

function guessHint(node) {
  if (!node) return 'any';
  if (node.t === 'Obj' || node.t === 'New') return 'obj';
  if (node.t === 'Arr') return 'arr';
  if (node.t === 'Arrow' || node.t === 'FuncExpr') return 'fn';
  if (node.t === 'ClassExpr') return 'class';
  if (node.t === 'Lit' && typeof node.v === 'number') return 'num';
  return 'any';
}

// ============================================================================
// 7. AST Pretty-Printer
// ============================================================================
function printProgramCase(prog, useFuelGuard = true) {
  const indent = '  ';
  const lines = [];
  if (prog.strict) lines.push(`${indent}"use strict";`);
  for (const s of prog.body) lines.push(printStmt(s, indent, useFuelGuard));
  lines.push(`${indent}return ${printExpr(prog.ret, useFuelGuard)};`);
  const fnKw = prog.isAsync ? 'async function' : 'function';
  return `${fnKw} __case_${prog.seed}(__iter, __t) {\n${lines.join('\n')}\n}`;
}

function printStmt(node, ind, guard) {
  if (!node) return `${ind};`;
  switch (node.t) {
    case 'RawStmt':
      return `${ind}${node.code}`;
    case 'VarDecl':
      return `${ind}${node.kind} ${printPat(node.pat, guard)} = ${printExpr(node.init, guard)};`;
    case 'ExprStmt': {
      const code = printExpr(node.e, guard);
      const needParen =
        node.e.t === 'Obj' ||
        node.e.t === 'FuncExpr' ||
        node.e.t === 'ClassExpr' ||
        (node.e.t === 'Assign' && (node.e.l.t === 'ObjPat' || node.e.l.t === 'ArrPat')) ||
        code.startsWith('{') ||
        code.startsWith('function') ||
        code.startsWith('class') ||
        code.startsWith('async function');
      return `${ind}${needParen ? `(${code})` : code};`;
    }
    case 'Block':
      return `${ind}{\n${node.stmts.map((s) => printStmt(s, ind + '  ', guard)).join('\n')}\n${ind}}`;
    case 'Labeled':
      return `${ind}${node.label}: ${printStmt(node.body, ind, guard).trimStart()}`;
    case 'If': {
      let out = `${ind}if (${printExpr(node.test, guard)}) ${printStmt(node.cons, ind, guard).trimStart()}`;
      if (node.alt) out += ` else ${printStmt(node.alt, ind, guard).trimStart()}`;
      return out;
    }
    case 'For': {
      const fg = guard ? `if (--__g <= 0) throw "__G";\n` : '';
      return `${ind}for (${node.kind} ${node.iter} = 0; ${node.iter} < ${node.limit}; ${node.iter}++) {\n${fg ? ind + '  ' + fg : ''}${node.body.stmts.map((s) => printStmt(s, ind + '  ', guard)).join('\n')}\n${ind}}`;
    }
    case 'While': {
      const fg = guard ? `if (--__g <= 0) throw "__G";\n` : '';
      return `${ind}for (let ${node.cnt} = 0; ${node.cnt} < ${node.limit}; ${node.cnt}++) {\n${fg ? ind + '  ' + fg : ''}${node.body.stmts.map((s) => printStmt(s, ind + '  ', guard)).join('\n')}\n${ind}}`;
    }
    case 'DoWhile': {
      const fg = guard ? `if (--__g <= 0) throw "__G"; ` : '';
      return `${ind}{ let ${node.cnt} = 0; do { ${fg}\n${node.body.stmts.map((s) => printStmt(s, ind + '  ', guard)).join('\n')}\n${ind}} while (++${node.cnt} < ${node.limit}); }`;
    }
    case 'ForOf': {
      const fg = guard ? `if (--__g <= 0) throw "__G";\n` : '';
      const kw = node.isAwait ? 'for await' : 'for';
      return `${ind}${kw} (${node.kind} ${node.item} of ${printExpr(node.rhs, guard)}) {\n${fg ? ind + '  ' + fg : ''}${node.body.stmts.map((s) => printStmt(s, ind + '  ', guard)).join('\n')}\n${ind}}`;
    }
    case 'ForIn': {
      const fg = guard ? `if (--__g <= 0) throw "__G";\n` : '';
      return `${ind}for (${node.kind} ${node.keyVar} in ${printExpr(node.obj, guard)}) {\n${fg ? ind + '  ' + fg : ''}${node.body.stmts.map((s) => printStmt(s, ind + '  ', guard)).join('\n')}\n${ind}}`;
    }
    case 'Switch': {
      const cs = node.cases.map((c) => {
        const hdr = c.test ? `${ind}  case ${printExpr(c.test, guard)}:` : `${ind}  default:`;
        const b = c.stmts.map((s) => printStmt(s, ind + '    ', guard)).join('\n');
        return `${hdr}\n${b}`;
      }).join('\n');
      return `${ind}switch (${printExpr(node.disc, guard)}) {\n${cs}\n${ind}}`;
    }
    case 'Try': {
      let out = `${ind}try ${printStmt(node.tryBlk, ind, guard).trimStart()}`;
      if (node.catchClause) {
        const p = node.catchClause.param ? ` (${printPat(node.catchClause.param, guard)})` : '';
        out += ` catch${p} ${printStmt(node.catchClause.body, ind, guard).trimStart()}`;
      }
      if (node.finBlk) out += ` finally ${printStmt(node.finBlk, ind, guard).trimStart()}`;
      return out;
    }
    case 'FuncDecl': {
      const fg = guard ? `if (--__g <= 0) throw "__G";\n${ind}  ` : '';
      const hdr = `${node.isAsync ? 'async ' : ''}function${node.isGen ? '*' : ''} ${node.name}(${node.params.map((p) => printPat(p, guard)).join(', ')})`;
      const b = node.body.stmts.map((s) => printStmt(s, ind + '  ', guard)).join('\n');
      return `${ind}${hdr} {\n${ind}  ${fg}${b.trimStart()}\n${ind}}`;
    }
    case 'ClassDecl': return `${ind}${printClass(node, ind, guard)}`;
    case 'Break': return `${ind}break${node.label ? ' ' + node.label : ''};`;
    case 'Continue': return `${ind}continue${node.label ? ' ' + node.label : ''};`;
    case 'Return': return `${ind}return${node.arg ? ' ' + printExpr(node.arg, guard) : ''};`;
    case 'Throw': return `${ind}throw ${printExpr(node.arg, guard)};`;
    default: return `${ind};`;
  }
}

function printClass(node, ind, guard) {
  const nm = node.name ? ` ${node.name}` : '';
  const ext = node.superClass ? ` extends (${printExpr(node.superClass, guard)})` : '';
  const lines = [];
  for (const m of node.members) {
    if (m.kind === 'staticBlock') {
      const b = m.body.stmts.map((s) => printStmt(s, ind + '    ', guard)).join('\n');
      lines.push(`${ind}  static {\n${b}\n${ind}  }`);
    } else if (m.kind === 'ctor') {
      const b = m.body.stmts.map((s) => printStmt(s, ind + '    ', guard)).join('\n');
      lines.push(`${ind}  constructor(${m.params.map((p) => printPat(p, guard)).join(', ')}) {\n${b}\n${ind}  }`);
    } else if (m.kind === 'field') {
      const st = m.isStatic ? 'static ' : '';
      const k = m.computed ? `[${printExpr(m.key, guard)}]` : m.key;
      const iv = m.init !== null && m.init !== undefined ? ` = ${printExpr(m.init, guard)}` : '';
      lines.push(`${ind}  ${st}${k}${iv};`);
    } else if (m.kind === 'get' || m.kind === 'set') {
      const st = m.isStatic ? 'static ' : '';
      const k = m.computed ? `[${printExpr(m.key, guard)}]` : m.key;
      const b = m.body.stmts.map((s) => printStmt(s, ind + '    ', guard)).join('\n');
      lines.push(`${ind}  ${st}${m.kind} ${k}(${m.params.map((p) => printPat(p, guard)).join(', ')}) {\n${b}\n${ind}  }`);
    } else if (m.kind === 'method') {
      const st = m.isStatic ? 'static ' : '';
      const as = m.isAsync ? 'async ' : '';
      const gn = m.isGen ? '*' : '';
      const k = m.computed ? `[${printExpr(m.key, guard)}]` : m.key;
      const fg = guard ? `${ind}    if (--__g <= 0) throw "__G";\n` : '';
      const b = m.body.stmts.map((s) => printStmt(s, ind + '    ', guard)).join('\n');
      lines.push(`${ind}  ${st}${as}${gn}${k}(${m.params.map((p) => printPat(p, guard)).join(', ')}) {\n${fg}${b}\n${ind}  }`);
    }
  }
  return `class${nm}${ext} {\n${lines.join('\n')}\n${ind}}`;
}

function printPat(pat, guard) {
  switch (pat.t) {
    case 'IdPat': return pat.name;
    case 'RestPat': return `...${printPat(pat.arg, guard)}`;
    case 'AssignPat': return `${printPat(pat.l, guard)} = (${printExpr(pat.r, guard)})`;
    case 'ArrPat': {
      const ps = pat.elems.map((e) => (e ? printPat(e, guard) : ''));
      if (pat.rest) ps.push(`...${printPat(pat.rest, guard)}`);
      else if (ps.length && ps[ps.length - 1] === '') ps.push('');
      return `[${ps.join(', ')}]`;
    }
    case 'ObjPat': {
      const ps = pat.props.map((p) => {
        const k = p.computed ? `[${printExpr(p.key, guard)}]` : p.key;
        return `${k}: ${printPat(p.val, guard)}`;
      });
      if (pat.rest) ps.push(`...${printPat(pat.rest, guard)}`);
      return `{ ${ps.join(', ')} }`;
    }
    default: return '_';
  }
}

function printExpr(node, guard) {
  if (!node) return 'undefined';
  switch (node.t) {
    case 'Lit': {
      const v = node.v;
      if (v === undefined) return 'undefined';
      if (v === null) return 'null';
      if (typeof v === 'number') {
        if (Object.is(v, -0)) return '(-0)';
        if (Number.isNaN(v)) return 'NaN';
        if (v === Infinity) return 'Infinity';
        if (v === -Infinity) return '(-Infinity)';
        return v < 0 ? `(${v})` : String(v);
      }
      if (typeof v === 'string') return JSON.stringify(v);
      return String(v);
    }
    case 'BigInt': return `(${node.v}n)`;
    case 'Raw': return node.code;
    case 'Id': return node.name;
    case 'This': return 'this';
    case 'Super': return 'super';
    case 'NewTarget': return 'new.target';
    case 'Trace': return `__t(${printExpr(node.arg, guard)})`;
    case 'ErrName': return `(((${printExpr(node.e, guard)}) && (${printExpr(node.e, guard)}).name) || String(${printExpr(node.e, guard)}))`;
    case 'PrivIn': return `(${node.priv} in (${printExpr(node.rhs, guard)}))`;
    case 'Unary': return `(${node.op} (${printExpr(node.arg, guard)}))`;
    case 'Bin': return `((${printExpr(node.l, guard)}) ${node.op} (${printExpr(node.r, guard)}))`;
    case 'Cond': return `((${printExpr(node.test, guard)}) ? (${printExpr(node.cons, guard)}) : (${printExpr(node.alt, guard)}))`;
    case 'Seq': return `(${node.exprs.map((e) => `(${printExpr(e, guard)})`).join(', ')})`;
    case 'Assign': {
      const lhs = node.l.t === 'Id' || node.l.t === 'Member' ? printExpr(node.l, guard) : printPat(node.l, guard);
      return `(${lhs} ${node.op} (${printExpr(node.r, guard)}))`;
    }
    case 'Update': {
      const target = printExpr(node.arg, guard);
      return node.prefix ? `(${node.op}${target})` : `(${target}${node.op})`;
    }
    case 'Member': {
      const obj = node.obj.t === 'Super' ? 'super' : (node.parenObj || node.obj.t !== 'Id' ? `(${printExpr(node.obj, guard)})` : printExpr(node.obj, guard));
      return node.computed ? `${obj}[${printExpr(node.prop, guard)}]` : `${obj}.${node.prop}`;
    }
    case 'OptMember': {
      const obj = `(${printExpr(node.obj, guard)})`;
      return node.computed ? `${obj}?.[${printExpr(node.prop, guard)}]` : `${obj}?.${node.prop}`;
    }
    case 'Call': {
      const callee = node.callee.t === 'Super' ? 'super' : (node.callee.t === 'Member' || node.callee.t === 'Id' ? printExpr(node.callee, guard) : `(${printExpr(node.callee, guard)})`);
      return `${callee}(${node.args.map((a) => printExpr(a, guard)).join(', ')})`;
    }
    case 'OptCall': {
      const callee = node.callee.t === 'Member' || node.callee.t === 'OptMember' || node.callee.t === 'Id'
        ? printExpr(node.callee, guard)
        : `(${printExpr(node.callee, guard)})`;
      return `${callee}?.(${node.args.map((a) => printExpr(a, guard)).join(', ')})`;
    }
    case 'New': {
      const callee = node.callee.t === 'Id' ? node.callee.name : `(${printExpr(node.callee, guard)})`;
      return `(new ${callee}(${node.args.map((a) => printExpr(a, guard)).join(', ')}))`;
    }
    case 'Arr': {
      const ps = node.elems.map((e) => (e === null ? '' : (e.t === 'Spread' ? `...(${printExpr(e.arg, guard)})` : printExpr(e, guard))));
      if (ps.length && ps[ps.length - 1] === '') ps.push('');
      return `[${ps.join(', ')}]`;
    }
    case 'Obj': {
      const ps = node.props.map((p) => {
        if (p.kind === 'spread') return `...(${printExpr(p.arg, guard)})`;
        const k = p.computed ? `[${printExpr(p.k, guard)}]` : p.k;
        if (p.kind === 'init') return `${k}: ${printExpr(p.v, guard)}`;
        if (p.kind === 'get' || p.kind === 'set') {
          const b = p.body.stmts.map((s) => printStmt(s, '    ', guard)).join(' ');
          return `${p.kind} ${k}(${p.params.map((x) => printPat(x, guard)).join(', ')}) { ${b} }`;
        }
        if (p.kind === 'method') {
          const b = p.body.stmts.map((s) => printStmt(s, '    ', guard)).join(' ');
          return `${k}(${p.params.map((x) => printPat(x, guard)).join(', ')}) { ${b} }`;
        }
        return '';
      });
      return `({ ${ps.join(', ')} })`;
    }
    case 'Arrow': {
      const as = node.isAsync ? 'async ' : '';
      const ps = node.params.map((p) => printPat(p, guard)).join(', ');
      if (node.body.t === 'Block') {
        const fg = guard ? 'if (--__g <= 0) throw "__G"; ' : '';
        const b = node.body.stmts.map((s) => printStmt(s, '    ', guard)).join('\n');
        return `(${as}(${ps}) => {\n    ${fg}${b.trimStart()}\n  })`;
      }
      return `(${as}(${ps}) => (${printExpr(node.body, guard)}))`;
    }
    case 'FuncExpr': {
      const nm = node.name ? ` ${node.name}` : '';
      const fg = guard ? 'if (--__g <= 0) throw "__G"; ' : '';
      const b = node.body.stmts.map((s) => printStmt(s, '    ', guard)).join('\n');
      return `(${node.isAsync ? 'async ' : ''}function${node.isGen ? '*' : ''}${nm}(${node.params.map((p) => printPat(p, guard)).join(', ')}) {\n    ${fg}${b.trimStart()}\n  })`;
    }
    case 'ClassExpr': return `(${printClass(node, '  ', guard)})`;
    case 'Template': {
      let s = '`';
      for (let i = 0; i < node.parts.length; i++) {
        s += node.parts[i];
        if (i < node.exprs.length) s += `\${${printExpr(node.exprs[i], guard)}}`;
      }
      return s + '`';
    }
    case 'TaggedTemplate': {
      let s = '`';
      for (let i = 0; i < node.parts.length; i++) {
        s += node.parts[i];
        if (i < node.exprs.length) s += `\${${printExpr(node.exprs[i], guard)}}`;
      }
      return `(${printExpr(node.tag, guard)})${s}\``;
    }
    case 'Await': return `(await (${printExpr(node.arg, guard)}))`;
    case 'Yield': return `(yield${node.delegate ? '*' : ''} (${printExpr(node.arg, guard)}))`;
    case 'CustomIter': {
      const sym = node.isAsync ? 'Symbol.asyncIterator' : 'Symbol.iterator';
      const nextRet = node.throwInNext
        ? `if (i === 1) throw new TypeError("nextErr"); return i < ${node.maxSteps} ? { value: __t("${node.tag}:" + i++), done: false } : { done: true };`
        : `return i < ${node.maxSteps} ? { value: __t("${node.tag}:" + i++), done: false } : { done: true };`;
      const retBody = node.throwInReturn
        ? `__t("${node.tag}:ret"); throw new RangeError("retErr");`
        : `__t("${node.tag}:ret"); return { done: true };`;
      return `({ [${sym}]() { let i = 0; return { next() { ${nextRet} }, return() { ${retBody} } }; } })`;
    }
    default: return 'undefined';
  }
}

// ============================================================================
// 8. Runtime Harness (Deterministic, GlobalThis-Safe, Unhandled-Rejection-Safe)
// ============================================================================
const HARNESS_PRELUDE = `
if (typeof process !== "undefined" && process.on) { process.on("unhandledRejection", () => {}); }
let __g = 10000;
function __canon(v, d, seen) {
  if (d > 4) return "<D>";
  if (v === undefined) return "U";
  if (v === null) return "N";
  const ty = typeof v;
  if (ty === "boolean") return v ? "T" : "F";
  if (ty === "number") return Object.is(v, -0) ? "-0" : Number.isNaN(v) ? "NaN" : String(v);
  if (ty === "bigint") return String(v) + "n";
  if (ty === "string") return "S:" + JSON.stringify(v);
  if (ty === "symbol") return "Y:" + String(v);
  if (ty === "function") {
    let nm = "", ln = -1;
    try { nm = String(v.name || ""); } catch { nm = "?"; }
    try { ln = Number(v.length); } catch { ln = -2; }
    return "Fn(" + nm + "," + ln + ")";
  }
  if (v === globalThis) return "<GLOBAL>";
  if (v instanceof Error) return "Err:" + String(v.name);
  if (v instanceof RegExp) return "Re:" + v.source + "/" + v.flags + "@" + v.lastIndex;
  if (!seen) seen = new Set();
  if (seen.has(v)) return "<C>";
  seen.add(v);
  let out;
  try {
    if (Array.isArray(v)) {
      const len = v.length;
      const lim = len > 24 ? 24 : len;
      const ps = [];
      for (let i = 0; i < lim; i++) {
        if (i in v) {
          try { ps.push(__canon(v[i], d + 1, seen)); } catch (e) { ps.push("<E:" + __errTag(e) + ">"); }
        } else {
          ps.push("<H>");
        }
      }
      out = "A" + len + "[" + ps.join(",") + "]";
    } else if (ArrayBuffer.isView(v)) {
      const cn = (v.constructor && v.constructor.name) || "View";
      const ps = [];
      const lim = v.length > 16 ? 16 : v.length;
      for (let i = 0; i < lim; i++) ps.push(String(v[i]));
      out = cn + "(" + v.length + ")[" + ps.join(",") + "]";
    } else if (v instanceof Map) {
      const ps = [];
      let c = 0;
      for (const [mk, mv] of v) {
        if (c++ >= 16) break;
        ps.push(__canon(mk, d + 1, seen) + "=>" + __canon(mv, d + 1, seen));
      }
      out = "M" + v.size + "{" + ps.join(",") + "}";
    } else if (v instanceof Set) {
      const ps = [];
      let c = 0;
      for (const sv of v) {
        if (c++ >= 16) break;
        ps.push(__canon(sv, d + 1, seen));
      }
      out = "St" + v.size + "{" + ps.join(",") + "}";
    } else {
      let keys = [];
      try { keys = Object.keys(v); } catch (e) { out = "O<keysErr:" + __errTag(e) + ">"; }
      if (out === undefined) {
        const lim = keys.length > 12 ? 12 : keys.length;
        const ps = [];
        for (let i = 0; i < lim; i++) {
          const k = keys[i];
          try { ps.push(k + ":" + __canon(v[k], d + 1, seen)); } catch (e) { ps.push(k + ":<E:" + __errTag(e) + ">"); }
        }
        out = "O{" + ps.join(",") + "}";
      }
    }
  } catch (e) {
    out = "<CE:" + __errTag(e) + ">";
  }
  seen.delete(v);
  return out;
}
function __errTag(e) {
  if (e === "__G") return "FUEL";
  if (e instanceof Error) return "ERR:" + e.name;
  return "TH:" + __canon(e, 2);
}
async function __runCase(seed, reps, fn) {
  const snaps = [];
  let hash = 0;
  for (let r = 0; r < reps; r++) {
    __g = reps > 20 ? 1500 : 4000;
    const log = [];
    const wantSnap = (r === 0 || r === 199 || r === 200 || r === reps - 1);
    const t = wantSnap
      ? (x) => { if (log.length < 32) log.push(__canon(x, 0)); return x; }
      : (x) => { if (log.length < 6) log.push(typeof x); return x; };
    let res;
    try {
      const v = await fn.call({ _r: 1 }, r, t);
      res = "OK:" + __canon(v, 0);
    } catch (e) {
      res = "EX:" + __errTag(e);
    }
    for (let i = 0; i < res.length; i++) hash = ((hash * 31) + res.charCodeAt(i)) | 0;
    for (let i = 0; i < log.length; i++) hash = ((hash * 31) + log[i].length) | 0;
    if (wantSnap) snaps.push(r + "=" + res + "|L[" + log.join(";") + "]");
  }
  console.log("CASE " + seed + " H=" + hash + " " + snaps.join(" ;; "));
}
`;

function buildBatchSource(progs, useFuelGuard = true) {
  const parts = [HARNESS_PRELUDE];
  for (const p of progs) parts.push(printProgramCase(p, useFuelGuard));
  parts.push('(async () => {');
  for (const p of progs) parts.push(`  await __runCase(${p.seed}, ${p.reps}, __case_${p.seed});`);
  parts.push('  console.log("BATCH_DONE");');
  parts.push('})();');
  return parts.join('\n');
}

function buildStandaloneSource(prog, useFuelGuard = true) {
  return buildBatchSource([prog], useFuelGuard);
}

// ============================================================================
// 9. Engine Runner & Dual Classifier (JIT_BUG + SPEC_BUG)
// ============================================================================
function runEngine(bin, args, envExtra, timeoutMs) {
  const env = envExtra ? { ...process.env, ...envExtra } : process.env;
  const r = spawnSync(bin, args, {
    encoding: 'utf8',
    timeout: timeoutMs,
    killSignal: 'SIGKILL',
    maxBuffer: 8 * 1024 * 1024,
    env,
  });
  return {
    status: r.status,
    signal: r.signal || null,
    timedOut: !!(r.error && r.error.code === 'ETIMEDOUT'),
    stdout: (r.stdout || '').replace(/\r\n/g, '\n'),
    stderr: (r.stderr || '').replace(/\r\n/g, '\n'),
  };
}

function runAllModes(filePath, cfg, timeoutMs = 5000) {
  const v8 = runEngine(cfg.nodeBin, [filePath], null, timeoutMs);
  const cold = runEngine(cfg.kodraBin, ['run', '--no-jit', '--timeout-ms', String(timeoutMs - 500), filePath], null, timeoutMs);
  const auto = runEngine(cfg.kodraBin, ['run', '--timeout-ms', String(timeoutMs - 500), filePath], null, timeoutMs);
  const turbo = runEngine(cfg.kodraBin, ['run', '--timeout-ms', String(timeoutMs - 500), filePath], { KODRA_TURBO: 'all' }, timeoutMs);
  return { v8, cold, auto, turbo };
}

function parseBatchOutput(res) {
  const map = new Map();
  let done = false;
  for (const line of res.stdout.split('\n')) {
    if (line === 'BATCH_DONE') done = true;
    else if (line.startsWith('CASE ')) {
      const sp = line.indexOf(' ', 5);
      if (sp > 5) map.set(Number(line.slice(5, sp)), line.slice(sp + 1));
    }
  }
  return { map, done };
}

function isCrash(r) {
  if (r.timedOut || r.signal) return true;
  if (r.status !== 0 && /panic|SIGSEGV|SIGABRT|SIGBUS|SIGILL|SIGFPE|unreachable|overflow|assertion/i.test(r.stderr)) return true;
  return false;
}

function firstErrLine(s) {
  const lines = (s || '').split('\n').map((l) => l.trim()).filter(Boolean);
  const hit = lines.find((l) => /panicked at|SyntaxError|TypeError|ReferenceError|RangeError|KODRA_E\d+|SIGSEGV|assertion/i.test(l));
  return (hit || lines[0] || '<empty>').slice(0, 180);
}

function normalizeErrSig(line) {
  return line
    .replace(/\/dev\/shm\/[^\s:]+/g, '<F>')
    .replace(/\/tmp\/[^\s:]+/g, '<F>')
    .replace(/line \d+/gi, 'line N')
    .replace(/:\d+:\d+/g, ':L:C')
    .replace(/\b(v|p|d|i|w|x|k|e|fn|fe|C|CE|ins|df|sf|pr|ob|cm|oe|ar|ms|re|dp|ta|it|sb|LB|LF|LW|LO|LS|cp|mp|jh|ja|jg|sa)\d+\b/g, '$1N')
    .replace(/#(?:p|pm|pg|sp|sm)\d+/g, '#pN')
    .replace(/\b__case_\d+\b/g, '__case_N')
    .replace(/\d+/g, 'N')
    .slice(0, 120);
}

function modeSummary(r) {
  if (r.timedOut) return 'TIMEOUT';
  if (r.signal) return `CRASH:SIG:${r.signal}`;
  if (isCrash(r)) return `CRASH:${firstErrLine(r.stderr)}`;
  if (r.status !== 0 || !r.stdout.includes('BATCH_DONE')) return `ERR(${r.status}):${firstErrLine(r.stderr || r.stdout)}`;
  return r.stdout.split('\n').find((l) => l.startsWith('CASE ')) || 'EMPTY';
}

function classifySingle(res) {
  const { v8, cold, auto, turbo } = res;
  const v8S = modeSummary(v8);
  const coldS = modeSummary(cold);
  const autoS = modeSummary(auto);
  const turboS = modeSummary(turbo);

  const v8Ok = v8.status === 0 && !v8.timedOut && !v8.signal && v8.stdout.includes('BATCH_DONE');
  const modes = { cold, auto, turbo };
  const sums = { cold: coldS, auto: autoS, turbo: turboS };

  // 1. Check JIT divergence FIRST (auto != cold OR turbo != cold OR auto != turbo)
  const jitDiffModes = [];
  if (autoS !== coldS) jitDiffModes.push('auto');
  if (turboS !== coldS) jitDiffModes.push('turbo');
  const anyCrash = isCrash(cold) || isCrash(auto) || isCrash(turbo);

  const affected = [];
  for (const m of ['cold', 'auto', 'turbo']) {
    const ok = modes[m].status === 0 && !modes[m].timedOut && !modes[m].signal && modes[m].stdout.includes('BATCH_DONE');
    if (isCrash(modes[m]) || v8Ok !== ok || (v8Ok && ok && v8S !== sums[m])) {
      affected.push(m);
    } else if (!v8Ok && !ok) {
      const v8Syn = /SyntaxError/.test(v8.stderr);
      const mSyn = /SyntaxError|KODRA_E1|parse/i.test(modes[m].stderr + modes[m].stdout);
      if (v8Syn !== mSyn) affected.push(m);
    }
  }

  if (affected.length === 0 && jitDiffModes.length === 0) return null;

  let kind;
  let sigDetail;

  if (anyCrash) {
    const cm = ['cold', 'auto', 'turbo'].find((m) => isCrash(modes[m]));
    kind = modes[cm].timedOut ? 'TIMEOUT' : 'CRASH';
    sigDetail = normalizeErrSig(sums[cm]);
  } else if (jitDiffModes.length > 0) {
    // CRITICAL: JIT tier disagreed with interpreter (cold)!
    kind = 'JIT_BUG';
    const jm = jitDiffModes[0];
    sigDetail = `${jitDiffModes.join(',')}|${extractOutcomePair(coldS, sums[jm])}`;
  } else if (!v8Ok) {
    kind = 'PARSER_ACCEPT_INVALID';
    sigDetail = normalizeErrSig(firstErrLine(v8.stderr));
  } else {
    const kS = coldS;
    if (cold.status !== 0 || !cold.stdout.includes('BATCH_DONE')) {
      kind = 'COMPILE_OR_RUNTIME_ERROR';
      sigDetail = normalizeErrSig(firstErrLine(cold.stderr || cold.stdout));
    } else {
      // Check known high-frequency semantic buckets so they deduplicate cleanly
      if (kS.includes('__kodra_priv_') && !v8S.includes('__kodra_priv_')) {
        kind = 'PRIV_KEY_LEAK';
        sigDetail = 'for_in_or_keys_leaks___kodra_priv';
      } else if (kS.includes('[native code]') && !v8S.includes('[native code]')) {
        kind = 'FN_TOSTRING';
        sigDetail = 'function_toString_native_code';
      } else if (isPureKeyReorder(v8S, kS)) {
        kind = 'KEY_ORDER_DIFF';
        sigDetail = 'accessor_or_key_enumeration_order';
      } else {
        kind = 'SEMANTIC_DIFF';
        sigDetail = extractOutcomePair(v8S, kS);
      }
    }
  }

  return {
    kind,
    affected: affected.length ? affected : jitDiffModes,
    jitDiffModes,
    anyCrash,
    sig: `${kind}|${(affected.length ? affected : jitDiffModes).join(',')}|${sigDetail}`,
    v8Line: v8S,
    details: { cold: coldS, auto: autoS, turbo: turboS },
  };
}

function isPureKeyReorder(a, b) {
  // Check if results match ("0=OK:...") and trace logs contain the exact same multiset of tokens in different order
  const m1 = a.match(/0=([^|]+)\|L\[([^\]]*)\]/);
  const m2 = b.match(/0=([^|]+)\|L\[([^\]]*)\]/);
  if (!m1 || !m2) return false;
  if (m1[1] !== m2[1]) return false;
  const t1 = m1[2].split(';').filter(Boolean);
  const t2 = m2[2].split(';').filter(Boolean);
  if (t1.length !== t2.length || t1.length < 2) return false;
  if (m1[2] === m2[2]) return false;
  return t1.slice().sort().join(';') === t2.slice().sort().join(';');
}

function extractOutcomePair(s1, s2) {
  const grab = (s) => {
    const m = s.match(/0=([A-Z]+:[^|]{1,35})\|L\[([^\]]*)\]/);
    if (!m) return { r: s.slice(0, 30), l: '' };
    return { r: m[1], l: m[2] };
  };
  const a = grab(s1);
  const b = grab(s2);
  const norm = (x) => x.replace(/S:"[^"]*"/g, 'S').replace(/\b\d+\b/g, 'N').slice(0, 32);
  if (a.r !== b.r) return `RET:${norm(a.r)}=>${norm(b.r)}`;
  if (a.l !== b.l) {
    const la = a.l.split(';').length;
    const lb = b.l.split(';').length;
    return `LOG(len:${la}=>${lb}):${norm(a.l.slice(0, 28))}=>${norm(b.l.slice(0, 28))}`;
  }
  // Check post-warmup snapshot (199/200/last)
  return `POST_WARMUP:${norm(s1.slice(-30))}=>${norm(s2.slice(-30))}`;
}

// ============================================================================
// 10. AST-Level Delta Debugger + Safe Standalone Minimizer
// ============================================================================
function cloneAst(obj) {
  return JSON.parse(JSON.stringify(obj));
}

function sameBugClass(orig, cur) {
  if (!cur) return false;
  if (orig.anyCrash) return cur.anyCrash;
  if (orig.kind === 'JIT_BUG') return cur.kind === 'JIT_BUG';
  if (cur.kind !== orig.kind) return false;
  if (orig.kind === 'SEMANTIC_DIFF') {
    // Prevent drifting from an exception-diff bug onto a value-diff bug or vice-versa!
    const getTag = (s) => {
      const m = s.match(/0=(OK|EX:(?:ERR:[A-Za-z]+|FUEL|TH))/);
      return m ? m[1] : 'OTHER';
    };
    const origPair = `${getTag(orig.v8Line)}=>${getTag(orig.details.cold)}`;
    const curPair = `${getTag(cur.v8Line)}=>${getTag(cur.details.cold)}`;
    return origPair === curPair;
  }
  return true;
}

function minimizeProgram(prog, origCls, cfg, tmpFile) {
  const probeTimeout = origCls.kind === 'TIMEOUT' ? 2200 : 3500;
  let probeBudget = origCls.kind === 'TIMEOUT' ? 25 : 220;
  const stillFails = (candidateProg, guard = true) => {
    if (--probeBudget < 0) return false;
    const src = buildStandaloneSource(candidateProg, guard);
    fs.writeFileSync(tmpFile, src);
    const res = runAllModes(tmpFile, cfg, probeTimeout);
    const cls = classifySingle(res);
    return sameBugClass(origCls, cls);
  };

  let cur = cloneAst(prog);

  // Step 1: Reduce reps first
  for (const r of [1, 5, 25, 60, 120, 210]) {
    if (r < cur.reps) {
      const next = cloneAst(cur);
      next.reps = r;
      if (stillFails(next)) { cur = next; break; }
    }
  }
  if (cur.strict) {
    const next = cloneAst(cur); next.strict = false;
    if (stillFails(next)) cur = next;
  }
  if (cur.isAsync) {
    const next = cloneAst(cur); next.isAsync = false;
    if (stillFails(next)) cur = next;
  }

  let changed = true;
  let rounds = 0;
  while (changed && rounds < 4) {
    changed = false;
    rounds++;
    cur = ddminList(cur, (p) => p.body, (p, nl) => { p.body = nl; }, stillFails);

    if (cur.ret.t === 'Arr' && cur.ret.elems.length > 0) {
      const next = cloneAst(cur);
      next.ret = { t: 'Lit', v: 0 };
      if (stillFails(next)) { cur = next; changed = true; }
      else cur = ddminList(cur, (p) => p.ret.elems, (p, nl) => { p.ret.elems = nl; }, stillFails);
    }

    const before = JSON.stringify(cur).length;
    cur = shrinkSubtrees(cur, stillFails);
    if (JSON.stringify(cur).length < before) changed = true;
  }

  let useGuard = true;
  if (stillFails(cur, false)) useGuard = false;

  const standalone = tryCleanStandalone(cur, useGuard, origCls, cfg, tmpFile);
  return { ast: cur, useGuard, standalone };
}

function ddminList(root, getter, setter, testFn) {
  let cur = root;
  let list = getter(cur);
  if (!list || list.length === 0) return cur;
  let chunkSize = Math.max(1, Math.floor(list.length / 2));
  let iter = 0;
  while (list.length > 0 && iter < 40) {
    let removed = false;
    for (let i = 0; i < list.length && iter < 40; i += chunkSize) {
      iter++;
      const cand = cloneAst(cur);
      const cl = getter(cand);
      setter(cand, cl.slice(0, i).concat(cl.slice(i + chunkSize)));
      if (testFn(cand)) { cur = cand; list = getter(cur); removed = true; break; }
    }
    if (!removed) {
      if (chunkSize === 1) break;
      chunkSize = Math.max(1, Math.floor(chunkSize / 2));
    }
  }
  return cur;
}

function shrinkSubtrees(root, testFn) {
  let cur = root;
  let budget = 90;

  function collectPaths(node, p = []) {
    const out = [];
    if (!node || typeof node !== 'object') return out;
    if (node.t === 'Block' || node.t === 'ClassDecl' || node.t === 'ClassExpr' || node.t === 'Try' || node.t === 'If' || node.t === 'Obj' || node.t === 'Arr') {
      out.push(p);
    }
    for (const [k, v] of Object.entries(node)) {
      if (Array.isArray(v)) {
        for (let i = 0; i < v.length; i++) out.push(...collectPaths(v[i], p.concat([k, i])));
      } else if (v && typeof v === 'object') {
        out.push(...collectPaths(v, p.concat([k])));
      }
    }
    return out;
  }
  function getAt(obj, p) { let x = obj; for (const k of p) { if (x == null) return undefined; x = x[k]; } return x; }
  function setAt(obj, p, val) { let x = obj; for (let i = 0; i < p.length - 1; i++) x = x[p[i]]; x[p[p.length - 1]] = val; }

  for (const p of collectPaths(cur)) {
    if (budget <= 0) break;
    const node = getAt(cur, p);
    if (!node || typeof node !== 'object') continue;

    if (node.t === 'Try') {
      for (const repl of [node.tryBlk, node.finBlk, node.catchClause && node.catchClause.body].filter(Boolean)) {
        budget--;
        const cand = cloneAst(cur); setAt(cand, p, repl);
        if (testFn(cand)) { cur = cand; break; }
      }
    } else if (node.t === 'If') {
      for (const repl of [node.cons, node.alt].filter(Boolean)) {
        budget--;
        const cand = cloneAst(cur); setAt(cand, p, repl);
        if (testFn(cand)) { cur = cand; break; }
      }
    } else if (node.t === 'Block' && node.stmts.length > 1) {
      for (let i = node.stmts.length - 1; i >= 0 && budget > 0; i--) {
        budget--;
        const cand = cloneAst(cur);
        const blk = getAt(cand, p);
        if (!blk || !blk.stmts || blk.stmts.length <= 1) break;
        blk.stmts.splice(i, 1);
        if (testFn(cand)) cur = cand;
      }
    } else if ((node.t === 'ClassDecl' || node.t === 'ClassExpr') && node.members.length > 1) {
      if (node.superClass && budget > 0) {
        budget--;
        const cand = cloneAst(cur);
        getAt(cand, p).superClass = null;
        if (testFn(cand)) cur = cand;
      }
      for (let i = node.members.length - 1; i >= 0 && budget > 0; i--) {
        budget--;
        const cand = cloneAst(cur);
        const cls = getAt(cand, p);
        if (!cls || !cls.members || cls.members.length <= 1) break;
        cls.members.splice(i, 1);
        if (testFn(cand)) cur = cand;
      }
    } else if (node.t === 'Obj' && node.props.length > 1) {
      for (let i = node.props.length - 1; i >= 0 && budget > 0; i--) {
        budget--;
        const cand = cloneAst(cur);
        const o = getAt(cand, p);
        if (!o || !o.props || o.props.length <= 1) break;
        o.props.splice(i, 1);
        if (testFn(cand)) cur = cand;
      }
    }
  }
  return cur;
}

function tryCleanStandalone(prog, useGuard, origCls, cfg, tmpFile) {
  const caseBodyLines = [];
  if (prog.strict) caseBodyLines.push('  "use strict";');
  for (const s of prog.body) caseBodyLines.push(printStmt(s, '  ', useGuard));
  caseBodyLines.push(`  return ${printExpr(prog.ret, useGuard)};`);
  const bodyJoined = caseBodyLines.join('\n');
  const usesGuard = useGuard && bodyJoined.includes('__g');
  const usesTrace = bodyJoined.includes('__t(');
  const fnKw = prog.isAsync ? 'async function' : 'function';

  // Safe compact formatter (no Function.toString / circular JSON crashes!)
  const fmtLine = `const __f = (v) => v === null ? "null" : v === undefined ? "undef" : typeof v === "function" ? "Fn(" + v.name + ")" : typeof v === "number" && Object.is(v, -0) ? "-0" : typeof v === "bigint" ? v + "n" : Array.isArray(v) ? "[" + v.map((x, i) => i in v ? __f(x) : "<H>").join(",") + "]" : typeof v === "object" ? "{" + Object.keys(v).map((k) => k + ":" + __f(v[k])).join(",") + "}" : String(v);`;

  let script;
  if (prog.reps === 1 && !prog.isAsync) {
    const hdr = [fmtLine];
    if (usesGuard) hdr.push('let __g = 4000;');
    if (usesTrace) hdr.push('const __L = []; const __t = (x) => { __L.push(__f(x)); return x; };');
    script = [
      ...hdr,
      `function run(__iter${usesTrace ? ', __t' : ''}) {`,
      ...caseBodyLines,
      `}`,
      `try { console.log("OK", __f(run.call({ _r: 1 }, 0${usesTrace ? ', __t' : ''}))${usesTrace ? ', "L:", __L.join(";")' : ''}); }`,
      `catch (e) { console.log("ERR", e && e.name ? e.name : __f(e)${usesTrace ? ', "L:", __L.join(";")' : ''}); }`,
    ].join('\n');
  } else {
    const hdr = [fmtLine];
    if (usesGuard) hdr.push('let __g = 2000;');
    script = [
      ...hdr,
      `${fnKw} run(__iter, __t) {`,
      ...caseBodyLines,
      `}`,
      `(async () => {`,
      `  const out = [];`,
      `  for (let r = 0; r < ${prog.reps}; r++) {`,
      ...(usesGuard ? ['    __g = 2000;'] : []),
      `    const L = []; const t = (x) => { if (L.length < 20) L.push(__f(x)); return x; };`,
      `    try { const v = await run.call({ _r: 1 }, r, t); if (r === 0 || r === 200 || r === ${prog.reps - 1}) out.push(r + ":OK:" + __f(v) + ":" + L.join(";")); }`,
      `    catch (e) { if (r === 0 || r === 200 || r === ${prog.reps - 1}) out.push(r + ":EX:" + (e && e.name || __f(e)) + ":" + L.join(";")); }`,
      `  }`,
      `  console.log(out.join(" | "));`,
      `})();`,
    ].join('\n');
  }

  fs.writeFileSync(tmpFile, script);
  const r = runAllModes(tmpFile, cfg, 3500);
  const norm = (x) => (x.timedOut ? 'TIMEOUT' : x.signal ? `SIG:${x.signal}` : x.status !== 0 ? `EXIT:${x.status}:${firstErrLine(x.stderr)}` : x.stdout.trim());
  const outs = { v8: norm(r.v8), cold: norm(r.cold), auto: norm(r.auto), turbo: norm(r.turbo) };
  const jitOk = origCls.kind !== 'JIT_BUG' || (outs.auto !== outs.cold || outs.turbo !== outs.cold);
  const differs = (outs.v8 !== outs.cold || outs.v8 !== outs.auto || outs.v8 !== outs.turbo) && jitOk;

  if (differs) {
    return { code: script, lines: script.split('\n').length, outputs: outs, usedHarness: false };
  }
  const fallback = buildStandaloneSource(prog, useGuard);
  return {
    code: fallback,
    lines: fallback.split('\n').length,
    outputs: { v8: origCls.v8Line, cold: origCls.details.cold, auto: origCls.details.auto, turbo: origCls.details.turbo },
    usedHarness: true,
  };
}

// ============================================================================
// 11. Worker Thread (Fuzz Worker OR Minimization Worker)
// ============================================================================
if (!isMainThread) {
  if (workerData.mode === 'minimize') {
    const { wid, items, cfg, shmDir, outDir } = workerData;
    const tmpMin = path.join(shmDir, `kf_min_${wid}.js`);
    const results = [];
    for (const item of items) {
      const prog = genProgram(item.seed);
      const t0 = Date.now();
      const minRes = minimizeProgram(prog, item.cls, cfg, tmpMin);
      const sec = Number(((Date.now() - t0) / 1000).toFixed(1));
      const reproFile = path.join(outDir, `bug_${String(item.idx).padStart(2, '0')}_seed${item.seed}.js`);
      fs.writeFileSync(reproFile, minRes.standalone.code + '\n');
      const entry = {
        id: item.idx,
        seed: item.seed,
        themes: item.themes,
        kind: item.cls.kind,
        affected: item.cls.affected,
        jitDiffModes: item.cls.jitDiffModes || [],
        anyCrash: item.cls.anyCrash,
        sig: item.cls.sig,
        reproFile,
        lines: minRes.standalone.lines,
        minSec: sec,
        code: minRes.standalone.code,
        outputs: minRes.standalone.outputs,
        usedHarness: !!minRes.standalone.usedHarness,
      };
      results.push(entry);
      parentPort.postMessage({ type: 'min_done', entry });
    }
    try { fs.unlinkSync(tmpMin); } catch {}
    parentPort.postMessage({ type: 'worker_done', results });
  } else {
    const { wid, cfg, startSeed, endSeed, deadlineMs, shmDir } = workerData;
    const batchFile = path.join(shmDir, `kf_w${wid}_b.js`);
    const singleFile = path.join(shmDir, `kf_w${wid}_s.js`);

    let tested = 0;
    let batches = 0;
    let crashes = 0;
    let jitBugs = 0;
    const seenSigs = new Set();

    let seed = startSeed;
    while (seed <= endSeed && Date.now() < deadlineMs) {
      const progs = [];
      const bEnd = Math.min(endSeed, seed + cfg.batchSize - 1);
      for (let s = seed; s <= bEnd; s++) progs.push(genProgram(s));
      seed = bEnd + 1;

      fs.writeFileSync(batchFile, buildBatchSource(progs, true));
      const res = runAllModes(batchFile, cfg, 8000);
      batches++;

      const v8p = parseBatchOutput(res.v8);
      const coldp = parseBatchOutput(res.cold);
      const autop = parseBatchOutput(res.auto);
      const turbop = parseBatchOutput(res.turbo);

      const allDone =
        res.v8.status === 0 && v8p.done &&
        res.cold.status === 0 && coldp.done &&
        res.auto.status === 0 && autop.done &&
        res.turbo.status === 0 && turbop.done;

      if (allDone &&
          res.v8.stdout === res.cold.stdout &&
          res.v8.stdout === res.auto.stdout &&
          res.v8.stdout === res.turbo.stdout) {
        tested += progs.length;
        if (batches % 8 === 0) parentPort.postMessage({ type: 'progress', wid, tested, crashes, jitBugs });
        continue;
      }

      const suspectSeeds = [];
      if (allDone) {
        for (const p of progs) {
          const lv = v8p.map.get(p.seed);
          const lc = coldp.map.get(p.seed);
          const la = autop.map.get(p.seed);
          const lt = turbop.map.get(p.seed);
          if (lc !== lv || la !== lv || lt !== lv || la !== lc || lt !== lc) suspectSeeds.push(p);
        }
      } else {
        for (const p of progs) suspectSeeds.push(p);
      }

      tested += progs.length;

      for (const p of suspectSeeds) {
        if (Date.now() >= deadlineMs + 15000) break;
        fs.writeFileSync(singleFile, buildStandaloneSource(p, true));
        const sres = runAllModes(singleFile, cfg, 4500);
        const cls = classifySingle(sres);
        if (!cls) continue;
        if (cls.anyCrash) crashes++;
        if (cls.kind === 'JIT_BUG') jitBugs++;

        if (!seenSigs.has(cls.sig)) {
          seenSigs.add(cls.sig);
          parentPort.postMessage({
            type: 'finding',
            wid,
            finding: { seed: p.seed, themes: p.themes, reps: p.reps, strict: p.strict, isAsync: p.isAsync, cls },
          });
        }
      }

      if (batches % 4 === 0) parentPort.postMessage({ type: 'progress', wid, tested, crashes, jitBugs });
    }

    try { fs.unlinkSync(batchFile); } catch {}
    try { fs.unlinkSync(singleFile); } catch {}
    parentPort.postMessage({ type: 'done', wid, tested, crashes, jitBugs });
  }
}

// ============================================================================
// 12. Main Orchestrator
// ============================================================================
function parseArgs(argv) {
  const cmd = argv[2] || 'fuzz';
  const opts = {
    kodraBin: '/srv/kodra-fuzz/amage-kodra/target/release/kodra',
    nodeBin: process.execPath,
    workers: Math.min(32, os.cpus().length),
    seeds: 25000,
    seedStart: 1,
    batchSize: 25,
    durationSec: 210,
    outDir: '/srv/kodra-fuzz/results',
    seed: 1,
    minimize: false,
    maxMinimize: 55,
  };
  for (let i = 3; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--kodra') opts.kodraBin = argv[++i];
    else if (a === '--node') opts.nodeBin = argv[++i];
    else if (a === '--workers') opts.workers = Number(argv[++i]);
    else if (a === '--seeds') opts.seeds = Number(argv[++i]);
    else if (a === '--seed-start') opts.seedStart = Number(argv[++i]);
    else if (a === '--batch') opts.batchSize = Number(argv[++i]);
    else if (a === '--duration-sec') opts.durationSec = Number(argv[++i]);
    else if (a === '--out') opts.outDir = argv[++i];
    else if (a === '--seed') opts.seed = Number(argv[++i]);
    else if (a === '--minimize') opts.minimize = true;
    else if (a === '--max-minimize') opts.maxMinimize = Number(argv[++i]);
  }
  return { cmd, opts };
}

async function runMain() {
  const { cmd, opts } = parseArgs(process.argv);

  if (cmd === 'dump') {
    console.log(buildStandaloneSource(genProgram(opts.seed), true));
    return;
  }

  if (cmd === 'repro') {
    const p = genProgram(opts.seed);
    const tmp = path.join(os.tmpdir(), `kf_repro_${opts.seed}.js`);
    fs.writeFileSync(tmp, buildStandaloneSource(p, true));
    const res = runAllModes(tmp, opts, 5000);
    const cls = classifySingle(res);
    console.log('SEED:', opts.seed, 'THEMES:', p.themes, 'REPS:', p.reps);
    console.log('CLASSIFICATION:', JSON.stringify(cls, null, 2));
    if (cls && opts.minimize) {
      const m = minimizeProgram(p, cls, opts, tmp);
      console.log(`\n=== MINIMIZED REPRO (${m.standalone.lines} lines) ===\n${m.standalone.code}`);
      console.log('\n=== OUTPUTS ===\n' + JSON.stringify(m.standalone.outputs, null, 2));
    }
    try { fs.unlinkSync(tmp); } catch {}
    return;
  }

  if (cmd === 'fuzz') {
    fs.mkdirSync(opts.outDir, { recursive: true });
    const shmDir = fs.existsSync('/dev/shm') ? '/dev/shm/kodra-fuzz' : path.join(os.tmpdir(), 'kodra-fuzz');
    fs.mkdirSync(shmDir, { recursive: true });

    const t0 = Date.now();
    const deadlineMs = t0 + opts.durationSec * 1000;
    const perWorker = Math.ceil(opts.seeds / opts.workers);

    console.log(`[grammar_fuzz v2] ${opts.workers} workers | target=${opts.seeds} seeds | batch=${opts.batchSize} | max=${opts.durationSec}s`);
    console.log(`[grammar_fuzz v2] kodra=${opts.kodraBin} | node=${opts.nodeBin}`);

    const globalUnique = new Map();
    const workerTested = new Array(opts.workers).fill(0);
    const workerCrashes = new Array(opts.workers).fill(0);
    const workerJitBugs = new Array(opts.workers).fill(0);
    let lastReport = t0;

    const fuzzPromises = [];
    for (let w = 0; w < opts.workers; w++) {
      const sStart = opts.seedStart + w * perWorker;
      const sEnd = Math.min(opts.seedStart + opts.seeds - 1, sStart + perWorker - 1);
      if (sStart > sEnd) continue;

      fuzzPromises.push(new Promise((resolve, reject) => {
        const worker = new Worker(new URL(import.meta.url), {
          workerData: { mode: 'fuzz', wid: w, cfg: opts, startSeed: sStart, endSeed: sEnd, deadlineMs, shmDir },
        });
        worker.on('message', (msg) => {
          if (msg.type === 'progress' || msg.type === 'done') {
            workerTested[msg.wid] = msg.tested;
            workerCrashes[msg.wid] = msg.crashes;
            workerJitBugs[msg.wid] = msg.jitBugs;
            const now = Date.now();
            if (msg.type === 'progress' && now - lastReport >= 15000) {
              lastReport = now;
              const tot = workerTested.reduce((a, b) => a + b, 0);
              const cr = workerCrashes.reduce((a, b) => a + b, 0);
              const jb = workerJitBugs.reduce((a, b) => a + b, 0);
              const dt = (now - t0) / 1000;
              console.log(`[progress ${dt.toFixed(1)}s] tested=${tot} (${(tot / dt).toFixed(0)} prog/s) crashes=${cr} jit_hits=${jb} unique_sigs=${globalUnique.size}`);
            }
          } else if (msg.type === 'finding') {
            const f = msg.finding;
            if (!globalUnique.has(f.cls.sig)) {
              globalUnique.set(f.cls.sig, f);
              console.log(`[NEW #${globalUnique.size}] seed=${f.seed} kind=${f.cls.kind} modes=${f.cls.affected.join(',')} sig=${f.cls.sig}`);
            }
          }
        });
        worker.on('error', reject);
        worker.on('exit', (code) => (code !== 0 ? reject(new Error(`Worker ${w} exited ${code}`)) : resolve()));
      }));
    }

    await Promise.all(fuzzPromises);
    const fuzzElapsedSec = (Date.now() - t0) / 1000;
    const totalTested = workerTested.reduce((a, b) => a + b, 0);
    const totalCrashes = workerCrashes.reduce((a, b) => a + b, 0);
    const totalJitHits = workerJitBugs.reduce((a, b) => a + b, 0);

    console.log(`\n[grammar_fuzz v2] Fuzz done: ${totalTested} programs in ${fuzzElapsedSec.toFixed(1)}s (${(totalTested / Math.max(0.1, fuzzElapsedSec)).toFixed(1)} prog/s) | crashes=${totalCrashes} | jit_hits=${totalJitHits} | unique_sigs=${globalUnique.size}`);

    // Sort by severity: CRASH / TIMEOUT -> JIT_BUG -> COMPILE_OR_RUNTIME_ERROR -> PARSER_ACCEPT_INVALID -> PRIV_KEY_LEAK -> SEMANTIC_DIFF -> KEY_ORDER_DIFF -> FN_TOSTRING
    const prio = {
      CRASH: 0, TIMEOUT: 1, JIT_BUG: 2, COMPILE_OR_RUNTIME_ERROR: 3,
      PARSER_ACCEPT_INVALID: 4, PRIV_KEY_LEAK: 5, SEMANTIC_DIFF: 6,
      KEY_ORDER_DIFF: 7, FN_TOSTRING: 8,
    };
    const uniqueList = Array.from(globalUnique.values()).sort((a, b) => (prio[a.cls.kind] ?? 9) - (prio[b.cls.kind] ?? 9));
    const toMin = uniqueList.slice(0, opts.maxMinimize).map((item, i) => ({ ...item, idx: i + 1 }));

    const minWorkers = Math.min(16, Math.max(1, toMin.length));
    console.log(`[grammar_fuzz v2] Parallel-minimizing ${toMin.length} unique signatures across ${minWorkers} workers...`);

    const buckets = Array.from({ length: minWorkers }, () => []);
    toMin.forEach((it, i) => buckets[i % minWorkers].push(it));

    const minimizedBugs = [];
    const minPromises = buckets.map((items, w) => new Promise((resolve, reject) => {
      if (items.length === 0) return resolve();
      const worker = new Worker(new URL(import.meta.url), {
        workerData: { mode: 'minimize', wid: w, items, cfg: opts, shmDir, outDir: opts.outDir },
      });
      worker.on('message', (msg) => {
        if (msg.type === 'min_done') {
          const e = msg.entry;
          minimizedBugs.push(e);
          console.log(`  [min #${e.id}] seed=${e.seed} ${e.kind} (${e.affected.join(',')}) -> ${e.lines} lines in ${e.minSec}s`);
        }
      });
      worker.on('error', reject);
      worker.on('exit', (code) => (code !== 0 ? reject(new Error(`MinWorker ${w} exited ${code}`)) : resolve()));
    }));

    await Promise.all(minPromises);
    minimizedBugs.sort((a, b) => a.id - b.id);

    const summary = {
      timestamp: new Date().toISOString(),
      totalTested,
      fuzzElapsedSec: Number(fuzzElapsedSec.toFixed(2)),
      throughputProgPerSec: Number((totalTested / Math.max(0.1, fuzzElapsedSec)).toFixed(1)),
      totalCrashes,
      totalJitHits,
      totalUniqueRawSigs: globalUnique.size,
      minimizedCount: minimizedBugs.length,
      allRawSigs: uniqueList.map((u) => ({ seed: u.seed, kind: u.cls.kind, affected: u.cls.affected, sig: u.cls.sig })),
      bugs: minimizedBugs,
    };
    const reportPath = path.join(opts.outDir, 'report.json');
    fs.writeFileSync(reportPath, JSON.stringify(summary, null, 2));
    console.log(`\n[grammar_fuzz v2] Saved full report to ${reportPath}`);
  }
}

if (isMainThread) {
  runMain().catch((e) => {
    console.error(e);
    process.exit(1);
  });
}

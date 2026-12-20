//! Onda D5A Verification Suite:
//! End-to-end execution parity, speedup, and adversarial soundness tests for:
//! 1. 1..3-way polymorphic depth-2 `MicroInline` + fused `GetProp` elimination + `known_this_shape`
//!    folding + GC-immune `CalleeExact` / `CalleeChunkAndRecvShape` + direct JIT-to-JIT miss fallback
//! 2. `BB-ShapeCSE`, single-pred forward `else` propagation, `PolyTableCSE`, and `UseCachedProp`
//! 3. Hoisted `TypedArray` hot-path + `FastTaF64Loop` raw SSE2 stencil/reduction super-loop
//! 4. `CALL_IC_FLAG_NO_UPVALUES` (sound callee-based upvalue pointer preservation across nested calls)

use kodra_apex::ApexBackend;
use kodra_vm::Vm;
use std::time::Instant;

fn make_vm_interp() -> Vm {
    let mut vm = Vm::new();
    vm.jit_enabled = false;
    vm
}

fn make_vm_apex() -> Vm {
    let mut vm = Vm::new();
    vm.set_jit_backend(Box::new(ApexBackend::new()));
    vm
}

fn eval_str(vm: &mut Vm, code: &str) -> String {
    let v = vm.eval(code).expect("JS eval must succeed");
    vm.val_to_rust_string(v)
}

fn assert_apex_matches_interp(code: &str) -> String {
    let mut vm_i = make_vm_interp();
    let mut vm_a = make_vm_apex();
    let out_i = eval_str(&mut vm_i, code);
    let out_a = eval_str(&mut vm_a, code);
    assert_eq!(out_a, out_i, "Kodra Apex must match Interpreter bit-for-bit");
    out_a
}

// ============================================================================
// 1. End-to-End Benchmark Parity & Speedup
// ============================================================================

#[test]
fn d5a_benchmark_06_shapes_polymorphic_parity_and_speedup() {
    let full_src = include_str!("../../../benchmarks/06_shapes_polymorphic.js");
    let cutoff = full_src
        .find("const events = makeEvents(")
        .expect("benchmark 06 harness marker");
    let core = &full_src[..cutoff];

    let parity_src = format!(
        r#"{core}
const events = makeEvents(600);
aggregatePolymorphic(events);
let acc = 0;
for (let pass = 0; pass < 4; pass++) {{
  const res = aggregatePolymorphic(events);
  acc += res.gross + res.weighted + res.prioritySum + res.tenantFold + res.payments - res.refunds + res.usages;
}}
Math.round(acc) + "|" + aggregatePolymorphic(events).payments
"#
    );
    assert_apex_matches_interp(&parity_src);

    // Speedup proof (steady-state after dataset setup & warmup): Apex with 3-way depth-2
    // MicroInline + mixed PolyTableCSE + CallRecvCse + UseCachedProp crushes interpreter!
    let setup_src = format!(
        r#"{core}
const events = makeEvents(8000);
aggregatePolymorphic(events);
aggregatePolymorphic(events);
"#
    );
    let hot_loop = r#"
let acc = 0;
for (let pass = 0; pass < 8; pass++) {
  const res = aggregatePolymorphic(events);
  acc += res.gross + res.weighted + res.prioritySum + res.payments - res.refunds + res.usages;
}
Math.round(acc)
"#;
    let mut vm_i = make_vm_interp();
    eval_str(&mut vm_i, &setup_src);
    let t_i = Instant::now();
    let res_i = eval_str(&mut vm_i, hot_loop);
    let dt_i = t_i.elapsed();

    let mut vm_a = make_vm_apex();
    eval_str(&mut vm_a, &setup_src);
    let t_a = Instant::now();
    let res_a = eval_str(&mut vm_a, hot_loop);
    let dt_a = t_a.elapsed();

    assert_eq!(res_a, res_i);
    let speedup = dt_i.as_secs_f64() / dt_a.as_secs_f64().max(1e-9);
    eprintln!(
        "[D5A 06_shapes] interp={:.2}ms apex={:.2}ms speedup={:.2}x",
        dt_i.as_secs_f64() * 1e3,
        dt_a.as_secs_f64() * 1e3,
        speedup
    );
    assert!(
        speedup > 4.0,
        "expected >= 4x steady-state speedup over interpreter on 06_shapes, got {speedup:.2}x"
    );
}

#[test]
fn d5a_benchmark_04_resumo_cobranca_parity_and_speedup() {
    let full_src = include_str!("../../../benchmarks/04_resumo_cobranca.js");
    let cutoff = full_src
        .find("const faturas = makeFaturas(")
        .expect("benchmark 04 harness marker");
    let core = &full_src[..cutoff];

    let parity_src = format!(
        r#"{core}
const faturas = makeFaturas(1200);
resumoCobranca(faturas);
let acc = 0;
for (let r = 0; r < 5; r++) {{
  const res = resumoCobranca(faturas);
  acc += res.totalPago + res.totalAberto + res.totalVencido + res.qtdPagas + res.qtdVencidas;
}}
Math.round(acc)
"#
    );
    assert_apex_matches_interp(&parity_src);

    let setup_src = format!(
        r#"{core}
const faturas = makeFaturas(10000);
resumoCobranca(faturas);
resumoCobranca(faturas);
"#
    );
    let hot_loop = r#"
let acc = 0;
for (let r = 0; r < 10; r++) {
  const res = resumoCobranca(faturas);
  acc += res.totalPago + res.totalVencido + res.qtdPagas;
}
Math.round(acc)
"#;
    let mut vm_i = make_vm_interp();
    eval_str(&mut vm_i, &setup_src);
    let t_i = Instant::now();
    let res_i = eval_str(&mut vm_i, hot_loop);
    let dt_i = t_i.elapsed();

    let mut vm_a = make_vm_apex();
    eval_str(&mut vm_a, &setup_src);
    let t_a = Instant::now();
    let res_a = eval_str(&mut vm_a, hot_loop);
    let dt_a = t_a.elapsed();

    assert_eq!(res_a, res_i);
    let speedup = dt_i.as_secs_f64() / dt_a.as_secs_f64().max(1e-9);
    eprintln!(
        "[D5A 04_resumo] interp={:.2}ms apex={:.2}ms speedup={:.2}x",
        dt_i.as_secs_f64() * 1e3,
        dt_a.as_secs_f64() * 1e3,
        speedup
    );
    assert!(
        speedup > 4.0,
        "expected >= 4x steady-state speedup over interpreter on 04_resumo, got {speedup:.2}x"
    );
}

#[test]
fn d5a_benchmark_20_typescript_service_parity_and_speedup() {
    let src = r#"
const DEFAULT_PLANS = {
  free: { feeBps: 350, monthlyQuota: 500 },
  pro: { feeBps: 190, monthlyQuota: 5000 },
  enterprise: { feeBps: 95, monthlyQuota: 50000 },
};

class LedgerEngine {
  constructor(configs) {
    this.tenants = new Map();
    for (let i = 0; i < configs.length; i++) {
      const cfg = configs[i];
      this.tenants.set(cfg.id, cfg);
    }
  }
  computeFee(amountCents, bps) {
    return Math.floor((amountCents * bps) / 10000);
  }
  summarize(entries) {
    const out = {
      free: { plan: "free", grossCents: 0, feeCents: 0, netCents: 0, txCount: 0 },
      pro: { plan: "pro", grossCents: 0, feeCents: 0, netCents: 0, txCount: 0 },
      enterprise: { plan: "enterprise", grossCents: 0, feeCents: 0, netCents: 0, txCount: 0 },
    };
    for (let i = 0; i < entries.length; i++) {
      const e = entries[i];
      const cfg = this.tenants.get(e.tenantId);
      if (cfg === undefined) continue;
      const bucket = out[cfg.plan];
      bucket.txCount++;
      if (e.kind === "credit") {
        const fee = this.computeFee(e.amountCents, cfg.feeBps);
        bucket.grossCents += e.amountCents;
        bucket.feeCents += fee;
        bucket.netCents += e.amountCents - fee + e.meta.weight;
      } else if (e.kind === "refund") {
        bucket.grossCents -= e.amountCents;
        bucket.netCents -= e.amountCents;
      } else {
        bucket.netCents -= Math.floor(e.amountCents * 0.5);
      }
    }
    return out;
  }
}

function buildConfigs(count) {
  const plans = ["free", "pro", "enterprise"];
  const list = [];
  for (let i = 0; i < count; i++) {
    const plan = plans[i % 3];
    const defaults = DEFAULT_PLANS[plan];
    list.push({ id: "t_" + i, plan, feeBps: defaults.feeBps, monthlyQuota: defaults.monthlyQuota });
  }
  return list;
}

function buildEntries(count, tenantCount) {
  const kinds = ["credit", "credit", "debit", "refund"];
  const list = [];
  for (let i = 0; i < count; i++) {
    list.push({
      seq: i,
      tenantId: "t_" + (i % tenantCount),
      kind: kinds[i & 3],
      amountCents: 500 + ((i * 131) % 45000),
      meta: { weight: i % 5, shard: i % 8 },
    });
  }
  return list;
}

const engine = new LedgerEngine(buildConfigs(200));
const entries = buildEntries(6000, 200);
engine.summarize(entries.slice(0, 400));
engine.summarize(entries.slice(0, 400));
"#;
    let hot_loop = r#"
let checksum = 0;
for (let pass = 0; pass < 6; pass++) {
  const s = engine.summarize(entries);
  checksum += s.free.netCents + s.pro.netCents + s.enterprise.netCents + s.pro.feeCents;
}
checksum
"#;

    let mut vm_i = make_vm_interp();
    eval_str(&mut vm_i, src);
    let t_i = Instant::now();
    let res_i = eval_str(&mut vm_i, hot_loop);
    let dt_i = t_i.elapsed();

    let mut vm_a = make_vm_apex();
    eval_str(&mut vm_a, src);
    let t_a = Instant::now();
    let res_a = eval_str(&mut vm_a, hot_loop);
    let dt_a = t_a.elapsed();

    assert_eq!(res_a, res_i);
    let speedup = dt_i.as_secs_f64() / dt_a.as_secs_f64().max(1e-9);
    eprintln!(
        "[D5A 20_ts] interp={:.2}ms apex={:.2}ms speedup={:.2}x",
        dt_i.as_secs_f64() * 1e3,
        dt_a.as_secs_f64() * 1e3,
        speedup
    );
    assert!(
        speedup > 2.0,
        "expected >= 2x steady-state speedup over interpreter on 20_typescript, got {speedup:.2}x"
    );
}

#[test]
fn d5a_benchmark_09_typed_array_binary_and_fast_f64_loop_aliasing_nan_oob_parity() {
    let full_src = include_str!("../../../benchmarks/09_typed_array_binary.js");
    let cutoff = full_src
        .find("// Warmup")
        .expect("benchmark 09 harness marker");
    let core = &full_src[..cutoff];

    let parity_src = format!(
        r#"{core}
runBinaryWorkload(2);
runBinaryWorkload(5)
"#
    );
    assert_apex_matches_interp(&parity_src);

    // Adversarial FastTaF64Loop soundness:
    // 1. Aliased in-place stencil (`f64Out === f64In`) must execute in exact sequential order!
    // 2. NaN propagation & negative-NaN canonicalization into boxed JS Value!
    // 3. OOB / mismatched view lengths / non-Float64Array (Float32Array, plain Array) fallback!
    // 4. Negative / 0 iterations!
    let adv_f64 = r#"
function stencil(src, dst) {
  let fsum = 0;
  for (let i = 1; i < src.length - 1; i++) {
    const v = src[i - 1] * 0.25 + src[i] * 0.5 + src[i + 1] * 0.25;
    dst[i] = v;
    fsum += v;
  }
  return fsum;
}

const a = new Float64Array(64);
const b = new Float64Array(64);
for (let i = 0; i < 64; i++) a[i] = (i % 13) * 0.5 + 1.0;

// Warmup -> compiles FastTaF64Loop
for (let w = 0; w < 40; w++) stencil(a, b);
const rNormal = Math.round(stencil(a, b) * 1000);

// 1. Aliased in-place (`dst === src`) must match sequential interpreter bit-for-bit!
const aliased = new Float64Array(64);
for (let i = 0; i < 64; i++) aliased[i] = (i + 1) * 0.25;
const rAlias = Math.round(stencil(aliased, aliased) * 1000) + ":" + Math.round(aliased[62] * 1000);

// 2. Short destination triggers bounds guard -> falls back cleanly to normal loop!
const shortDst = new Float64Array(10);
const rShort = Math.round(stencil(a, shortDst) * 1000) + ":" + Math.round(shortDst[9] * 1000);

// 3. Float32Array & plain Array trigger kind guard -> fall back cleanly!
const f32In = new Float32Array(16);
const f32Out = new Float32Array(16);
for (let i = 0; i < 16; i++) f32In[i] = i * 0.5;
const rF32 = Math.round(stencil(f32In, f32Out) * 1000);

const arrIn = [1, 2, 3, 4, 5, 6];
const arrOut = [0, 0, 0, 0, 0, 0];
const rArr = Math.round(stencil(arrIn, arrOut) * 1000);

// 4. NaN canonicalization (raw negative NaN bytes in buffer must NEVER corrupt NaN-box tags!)
const nanBuf = new ArrayBuffer(8 * 8);
const nanDv = new DataView(nanBuf);
for (let i = 0; i < 8; i++) nanDv.setFloat64(i * 8, i, true);
nanDv.setUint32(3 * 8, 0x12345678, true);
nanDv.setUint32(3 * 8 + 4, 0xFFFF1234, true); // negative payload NaN (looks like TAG_U48/OBJ if uncanon!)
const nanIn = new Float64Array(nanBuf);
const nanOut = new Float64Array(8);
const rNan = stencil(nanIn, nanOut);
const rNanOk = Number.isNaN(rNan) && typeof rNan === "number";

// 5. Zero iterations (`length <= 2`)
const tiny = new Float64Array(2);
const rTiny = stencil(tiny, tiny);

[rNormal, rAlias, rShort, rF32, rArr, rNanOk, rTiny].join("|")
"#;
    assert_apex_matches_interp(adv_f64);
}

// ============================================================================
// 2. Adversarial Soundness: MicroInline (1..3-way, Depth-2, Fused GetProp, GC)
// ============================================================================

#[test]
fn d5a_microinline_adversarial_monkeypatch_4th_shape_getter_exception_and_gc() {
    let script = r#"
class PaymentEvent {
  constructor(id, amount, fee, settled) {
    this.id = id;
    this.amount = amount;
    this.fee = fee;
    this.settled = settled;
  }
  netAmount() {
    if (this.amount < 0) throw new Error("neg_amount:" + this.id);
    return this.settled === 1 ? this.amount - this.fee : this.amount * 0.5;
  }
  score(w) {
    return this.netAmount() * w + (this.id % 17);
  }
}

class RefundEvent {
  constructor(id, amount, fee, partial) {
    this.partial = partial;
    this.id = id;
    this.fee = fee;
    this.amount = amount;
  }
  netAmount() {
    return this.partial === 1 ? -(this.amount * 0.5 + this.fee) : -(this.amount + this.fee);
  }
  score(w) {
    return this.netAmount() * w - this.id;
  }
}

class UsageEvent {
  constructor(id, units, price, tier) {
    this.units = units;
    this.price = price;
    this.amount = units * price;
    this.id = id;
    this.tier = tier;
  }
  netAmount() {
    return this.amount * (this.tier === 2 ? 0.9 : 1.0);
  }
  score(w) {
    return this.netAmount() * w + this.units * 0.25;
  }
}

class BonusEvent {
  constructor(id, bonus) {
    this.extra = 99;
    this.id = id;
    this.bonus = bonus;
  }
  score(w) {
    return this.bonus * w * 2 + 7;
  }
}

function runAll(events, w) {
  let sum = 0;
  for (let i = 0; i < events.length; i++) {
    sum += events[i].score(w);
  }
  return sum;
}

// Build warm 3-way polymorphic array -> compiles 3-way depth-2 MicroInline!
const warm = [];
for (let i = 0; i < 600; i++) {
  const m = i % 3;
  if (m === 0) warm.push(new PaymentEvent(i, 100 + i, 2.5, i % 2));
  else if (m === 1) warm.push(new RefundEvent(i, 50 + i, 1.5, i % 2));
  else warm.push(new UsageEvent(i, 10 + (i % 20), 1.25, i % 3));
}
const rWarm = Math.round(runAll(warm, 1.05));

// Attack 1: Introduce a 4th unseen subclass shape (`BonusEvent`) mid-loop!
const with4th = warm.slice(0, 60);
with4th[30] = new BonusEvent(77, 10);
with4th[45] = new BonusEvent(88, 20);
const r4th = Math.round(runAll(with4th, 1.05));

// Attack 2: Instance getter shadowing `.score` AND instance getter shadowing `.amount`!
const withGetter = warm.slice(0, 40);
const shadowedMethod = new PaymentEvent(5, 100, 2, 1);
Object.defineProperty(shadowedMethod, "score", {
  get() { return function(w) { return 9999 * w; }; }
});
withGetter[10] = shadowedMethod;

const shadowedProp = new PaymentEvent(6, 100, 2, 1);
let sideEffect = 0;
Object.defineProperty(shadowedProp, "amount", {
  get() { sideEffect += 1; return 200; }
});
withGetter[20] = shadowedProp;
const rGetter = Math.round(runAll(withGetter, 1.0)) + ":" + sideEffect;

// Attack 3: Exception thrown INSIDE depth-2 inlined `PaymentEvent.prototype.netAmount()`!
const withThrow = warm.slice(0, 20);
withThrow[12] = new PaymentEvent(42, -5, 1, 1);
let caughtMsg = "none";
try {
  runAll(withThrow, 1.05);
} catch (e) {
  caughtMsg = e.message;
}

// Attack 4: Monkey-patch depth-2 `PaymentEvent.prototype.netAmount` mid-flight!
const origNet = PaymentEvent.prototype.netAmount;
PaymentEvent.prototype.netAmount = function() { return 500; };
const rPatchD2 = Math.round(runAll(warm.slice(0, 30), 1.0));
PaymentEvent.prototype.netAmount = origNet;

// Attack 5: Monkey-patch depth-1 `PaymentEvent.prototype.score` mid-flight!
const origScore = PaymentEvent.prototype.score;
PaymentEvent.prototype.score = function(w) { return 1234 * w; };
const rPatchD1 = Math.round(runAll(warm.slice(0, 30), 1.0));
PaymentEvent.prototype.score = origScore;

// Attack 6: Heavy allocation burst triggering GC around BOTH ReceiverShapeMethod & CalleeExact!
function helperAdd(x, y) { return x * 1.5 + y; }
function callerExact(n) {
  let s = 0;
  for (let i = 0; i < n; i++) {
    s += helperAdd(i % 100, 3.25);
  }
  return s;
}
callerExact(1000);
// Force heap allocations (GC pressure)
let trash = [];
for (let g = 0; g < 30000; g++) {
  trash.push({ a: g, b: g + 1, c: "s" + (g & 63) });
  if (trash.length > 500) trash = [];
}
const rAfterGc = Math.round(runAll(warm.slice(0, 60), 1.05)) + ":" + Math.round(callerExact(500));

// Attack 7: Sloppy `uses_this` called via CalleeExact on null/primitive receiver!
function sloppyThis(x) { return (typeof this) + ":" + (this === globalThis) + ":" + x; }
function callSloppy(arr) {
  let out = "";
  for (let i = 0; i < arr.length; i++) {
    const o = arr[i];
    if (i < arr.length - 1) out = o.f(i);
    else out += "|" + sloppyThis(i);
  }
  return out;
}
const sloppyArr = [];
for (let i = 0; i < 400; i++) sloppyArr.push({ f: sloppyThis });
const rSloppy = callSloppy(sloppyArr);

[rWarm, r4th, rGetter, caughtMsg, rPatchD2, rPatchD1, rAfterGc, rSloppy].join(" // ")
"#;
    assert_apex_matches_interp(script);
}

// ============================================================================
// 3. Adversarial Soundness: BB-ShapeCSE, PolyTableCSE & UseCachedProp
// ============================================================================

#[test]
fn d5a_bb_cse_adversarial_cold_fallback_getter_mutation_setprop_and_else_propagation() {
    let script = r#"
// 1. First GetProp (StartGroup) taking cold slow path (different shape / string / primitive)
//    -> UseGroup MUST fall back cleanly and NEVER dereference stale pointer!
function readInvoice(list) {
  let s = 0;
  for (let i = 0; i < list.length; i++) {
    const f = list[i];
    if (f.pago === 1) {
      s += f.valor + f.multa;
    } else {
      s += f.valor * 2 + (f.vencido === 1 ? f.multa : 0);
    }
  }
  return s;
}

const inv = [];
for (let i = 0; i < 500; i++) {
  inv.push({ id: i, valor: 10.5 + (i % 7), pago: i % 2, vencido: i % 3 === 0 ? 1 : 0, multa: 2.5 });
}
const rInvWarm = Math.round(readInvoice(inv) * 100);

// Mix in a completely different shape + an object with deleted property + an object with getter!
const invWeird = inv.slice(0, 20);
invWeird[5] = { multa: 99, vencido: 1, pago: 0, valor: 50, extra: 123 }; // different property order/shape!
const mutObj = { id: 9, valor: 100, pago: 0, vencido: 1, multa: 7 };
Object.defineProperty(mutObj, "pago", {
  get() {
    // Mutates `mutObj` shape mid-block right during StartGroup!
    mutObj.extraAdded = 42;
    mutObj.valor = 777;
    return 0;
  }
});
invWeird[10] = mutObj;
const rInvWeird = Math.round(readInvoice(invWeird) * 100);

// 2. Mid-block `valueOf` mutating object shape between `StartGroup` and `UseGroup` (`slow_clear_mask`!)
function midBlockValueOf(arr, trigger) {
  let sum = 0;
  for (let i = 0; i < arr.length; i++) {
    const o = arr[i];
    const a = o.a;             // StartGroup(slot 0)
    const bump = trigger[i] + 1; // valueOf on trigger[i] mutates `o`'s shape!
    const b = o.b;             // UseGroup(slot 0) -> MUST see cleared slot and read new `o.b`!
    const c = o.c;             // UseGroup(slot 0)
    sum += a + bump + (b || 0) + (c || 0);
  }
  return sum;
}
const objs = [];
const trigs = [];
for (let i = 0; i < 400; i++) {
  objs.push({ a: 1, b: 2, c: 3 });
  trigs.push(i);
}
midBlockValueOf(objs, trigs); // warm & compile with BB-ShapeCSE!
const targetObj = { a: 10, b: 20, c: 30 };
const evilObjs = [{ a: 1, b: 2, c: 3 }, targetObj, { a: 1, b: 2, c: 3 }];
const evilTrigs = [
  1,
  {
    valueOf() {
      delete targetObj.b;      // transitions shape!
      targetObj.c = 900;
      targetObj.b = 500;       // re-adds `b` at a DIFFERENT slot!
      return 5;
    }
  },
  1,
];
const rValOf = midBlockValueOf(evilObjs, evilTrigs);

// 3. `SetProp` value overwrite invalidating `UseCachedProp` + shape transition mid-block!
function setPropInvalidate(arr) {
  let out = 0;
  for (let i = 0; i < arr.length; i++) {
    const o = arr[i];
    const x1 = o.x;
    const x2 = o.x;            // UseCachedProp!
    o.x = x1 + 10;             // SetPropFastPreserve MUST invalidate `UseCachedProp`!
    const x3 = o.x;            // MUST read updated `x1 + 10`, NOT stale `x1`!
    o.y = x3 + 1;              // May transition shape on weird object!
    out += x1 + x2 + x3 + o.y;
  }
  return out;
}
const spArr = [];
for (let i = 0; i < 400; i++) spArr.push({ x: i, y: 0 });
const rSpWarm = setPropInvalidate(spArr);
const spTrans = [{ x: 5 }, { x: 7, z: 1 }]; // missing `y` -> triggers shape transition!
const rSpTrans = setPropInvalidate(spTrans);

// 4. PolyTableCSE + UseCachedProp cold fallback when a 4th shape appears mid-loop!
function polyRead(list) {
  let s = 0;
  for (let i = 0; i < list.length; i++) {
    const e = list[i];
    s += e.a + e.b + e.m.p + e.m.q + e.a;
  }
  return s;
}
const plist = [];
for (let i = 0; i < 600; i++) {
  const m = i % 3;
  if (m === 0) plist.push({ a: 1, b: 2, m: { p: 3, q: 4 } });
  else if (m === 1) plist.push({ b: 2, k: 0, a: 1, m: { q: 4, r: 0, p: 3 } });
  else plist.push({ z: 0, a: 1, b: 2, y: 0, m: { u: 0, p: 3, q: 4 } });
}
const rPolyWarm = polyRead(plist);
const plist4 = plist.slice(0, 10);
plist4[5] = { w: 1, v: 2, u: 3, t: 4, s: 5, a: 100, b: 200, m: { k: 1, j: 2, p: 30, q: 40 } }; // 4th shape, overflow!
const rPoly4 = polyRead(plist4);

[rInvWarm, rInvWeird, rValOf, rSpWarm, rSpTrans, rPolyWarm, rPoly4].join("|")
"#;
    assert_apex_matches_interp(script);
}

// ============================================================================
// 4. Soundness: `CALL_IC_FLAG_NO_UPVALUES` Nested Upvalue Preservation
// ============================================================================

#[test]
fn d5a_call_ic_no_upvalues_nested_a_uv_b_nouv_c_uv_and_exception_soundness() {
    let script = r#"
function makeChain() {
  let sharedA = 100;
  let sharedC = 1000;

  // C: HAS upvalues (`sharedC`)
  function fnC(delta, shouldThrow) {
    sharedC += delta;
    if (shouldThrow) throw new Error("boom:" + sharedC);
    return sharedC;
  }

  // B: ZERO upvalues! Calls C (passed as parameter so B itself captures nothing!)
  function fnB(cb, delta, shouldThrow) {
    return cb(delta, shouldThrow) + 1;
  }

  // A: HAS upvalues (`sharedA`), calls B (NO upvalues) which calls C (HAS upvalues),
  //    then reads & mutates `sharedA`! Tests BOTH normal return and caught exception!
  function fnA(n) {
    let sum = 0;
    for (let i = 0; i < n; i++) {
      sharedA += 2;
      const v = fnB(fnC, i % 7, false);
      sharedA += 3;
      sum += sharedA + v;
    }
    let caught = "ok";
    try {
      fnB(fnC, 50, true);
    } catch (e) {
      sharedA += 10000;
      caught = e.message + ":" + sharedA;
    }
    return sum + "|" + sharedA + "|" + sharedC + "|" + caught;
  }

  return fnA;
}

const run = makeChain();
// Run enough iterations to compile A, B, C to Tier-2 and exercise `CALL_IC_FLAG_NO_UPVALUES`
// across normal calls, nested upvalue calls, and exception unwinding!
const r1 = run(300);
const r2 = run(300);
r1 + " // " + r2
"#;
    assert_apex_matches_interp(script);
}

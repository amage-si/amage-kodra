//! Wave 6B Cranelift Tier-2 & Baseline Optimization Tests:
//!
//! 1. Escape Analysis + SROA parity & proof of 0 heap allocations (`live_objects` delta == 0
//!    over 10,000 loop iterations creating `{ a: i, b: i + 1 }`), plus escaping edge cases and
//!    Bonus Return-Literal SROA (with monkey-patch fallback parity).
//! 2. Multi-level cross-function inlining (`Math.floor`, `if`/`else`, `SetProp`, `GetUpvalue`,
//!    2-level nested `A -> B`, and `vm.call_feedback`-driven polymorphic inlining).
//! 3. GC-sound 3-way runtime string-key `GetElem` IC (`out[cfg.plan]`) across >3 keys, shape
//!    transitions, forced GC string-slot reuse, getters/accessors, `delete`, and prototypes.
//! 4. TypeScript `ChunkTypeHints` guarded numeric specialization: verifying fast path with valid
//!    `number` args (`i32`/`f64`/`-0.0`/`NaN`/`Infinity`) AND exact JS fallback when a dynamic JS
//!    caller passes `"string"`, `{ valueOf() { ... } }`, `null`, `undefined`, or patches `Math`.
//! 5. Tier-1 -> Tier-2 selective promotion (`stay_baseline`): verifying non-looping `boxed_fast`
//!    chunks remain in native Tier-1 `kodra-baseline` with 0 Cranelift compile waste while hot
//!    loops, typed TS functions, SROA candidates, and `BoxedOpt` helpers promote to Tier-2.

use kodra_bytecode::{ChunkTypeHints, TsTypeHint};
use kodra_jit::{CraneliftJit, LazyCraneliftJit};
use kodra_vm::{EvalSource, Value, Vm, JIT_TIER_BASELINE, JIT_TIER_OPT};

fn format_val(vm: &Vm, v: Value) -> String {
    if let Some(i) = v.as_int() {
        i.to_string()
    } else if let Some(f) = v.as_number() {
        if f == 0.0 && f.is_sign_negative() {
            "-0".to_owned()
        } else {
            f.to_string()
        }
    } else if let Some(b) = v.as_bool() {
        b.to_string()
    } else if v.is_undefined() {
        "undefined".to_owned()
    } else if v.is_null() {
        "null".to_owned()
    } else if let Some(sid) = v.as_str_id() {
        vm.heap.str_ref(sid).to_owned()
    } else {
        format!("{v:?}")
    }
}

fn live_objects(vm: &Vm) -> usize {
    vm.heap.objects.len() - vm.heap.free_objects.len()
}

fn eval_interp(name: &str, src: &str) -> String {
    let mut vm_i = Vm::new();
    vm_i.jit_enabled = false;
    let res = vm_i
        .eval_with_source(EvalSource::js(name, src))
        .unwrap_or_else(|e| panic!("interpreter failed on {name}: {}", e.message));
    format_val(&vm_i, res)
}

fn run_parity_both_backends(name: &str, src: &str) -> (kodra_diag::JitStats, kodra_diag::JitStats) {
    let expected = eval_interp(name, src);

    // 1. Direct CraneliftJit
    let mut vm_c = Vm::new();
    vm_c.jit_enabled = true;
    vm_c.jit_threshold = 2;
    vm_c.set_jit_backend(Box::new(CraneliftJit::new().expect("init CraneliftJit")));
    let res_c = vm_c
        .eval_with_source(EvalSource::js(name, src))
        .unwrap_or_else(|e| panic!("CraneliftJit failed on {name}: {}", e.message));
    assert_eq!(vm_c.jit_depth, 0);
    let out_c = format_val(&vm_c, res_c);
    assert_eq!(
        expected, out_c,
        "interpreter vs CraneliftJit mismatch on {name}:\n  interp: {expected}\n  jit:    {out_c}"
    );

    // 2. Tiered LazyCraneliftJit (Baseline Tier-1 -> Cranelift Tier-2)
    let mut vm_l = Vm::new();
    vm_l.jit_enabled = true;
    vm_l.jit_threshold = 2;
    vm_l.set_jit_backend(Box::new(LazyCraneliftJit::new()));
    let res_l = vm_l
        .eval_with_source(EvalSource::js(name, src))
        .unwrap_or_else(|e| panic!("LazyCraneliftJit failed on {name}: {}", e.message));
    assert_eq!(vm_l.jit_depth, 0);
    let out_l = format_val(&vm_l, res_l);
    assert_eq!(
        expected, out_l,
        "interpreter vs LazyCraneliftJit mismatch on {name}:\n  interp: {expected}\n  tiered: {out_l}"
    );

    (vm_c.jit_stats.clone(), vm_l.jit_stats.clone())
}

// ============================================================================
// 1. Escape Analysis + SROA (0 heap allocations + escaping & return-literal parity)
// ============================================================================

#[test]
fn sroa_zero_heap_allocations_over_10k_iterations_and_escape_soundness() {
    // 1A: Prove ZERO heap allocations (`live_objects` delta == 0) over 10,000 loop iterations
    //     creating `{ a: i, b: i + 1 }`, mutating fields, aliasing via local copy, and testing
    //     truthiness / nullish folding.
    let src_loop = r#"
function sroaSum(n) {
    let acc = 0;
    for (let i = 0; i < n; i++) {
        const pair = { a: i, b: i + 1 };
        const alias = pair;
        if (pair) {
            pair.a = pair.a + 2;
        }
        const ok = !alias ? 0 : (alias ?? 99).b;
        acc += alias.a + ok;
    }
    return acc;
}
"#;
    let mut vm_i = Vm::new();
    vm_i.jit_enabled = false;
    vm_i.eval_with_source(EvalSource::js("sroa_loop.js", src_loop))
        .expect("interp define");
    let fn_atom_i = vm_i.interner.intern("sroaSum");
    let fn_val_i = vm_i.get_global(fn_atom_i).unwrap();
    let expected = vm_i
        .call_value(fn_val_i, Value::UNDEFINED, &[Value::from_int(10_000)])
        .expect("interp call");

    let mut vm_j = Vm::new();
    vm_j.jit_enabled = true;
    vm_j.jit_threshold = 2;
    vm_j.set_jit_backend(Box::new(CraneliftJit::new().expect("init CraneliftJit")));
    vm_j.eval_with_source(EvalSource::js("sroa_loop.js", src_loop))
        .expect("jit define");
    let fn_atom_j = vm_j.interner.intern("sroaSum");
    let fn_val_j = vm_j.get_global(fn_atom_j).unwrap();
    // Warm up so `sroaSum` compiles with Cranelift SROA.
    for _ in 0..4 {
        vm_j.call_value(fn_val_j, Value::UNDEFINED, &[Value::from_int(8)])
            .expect("warmup");
    }
    assert!(
        vm_j.jit_stats.compiled_chunks >= 1,
        "expected sroaSum to compile"
    );

    let live_before = live_objects(&vm_j);
    let gc_before = vm_j.heap.total_gc_runs;
    let actual = vm_j
        .call_value(fn_val_j, Value::UNDEFINED, &[Value::from_int(10_000)])
        .expect("jit 10k call");
    let live_after = live_objects(&vm_j);
    let gc_after = vm_j.heap.total_gc_runs;

    assert_eq!(format_val(&vm_i, expected), format_val(&vm_j, actual));
    assert_eq!(
        gc_before, gc_after,
        "SROA loop must not trigger GC (before={gc_before}, after={gc_after})"
    );
    assert_eq!(
        live_after - live_before,
        0,
        "SROA must allocate 0 heap objects over 10,000 iterations (delta={})",
        live_after - live_before
    );

    // 1B: Soundness across escaping cases (returned literal, loop-carried `prev = cur`,
    //     branch join of two literals, stored into array/property, passed to call, `__proto__`,
    //     duplicate keys, try/catch with mutation).
    let src_escape = r#"
function sink(o) { return o.a * 10 + o.b; }
function testEscapeCases(n) {
    // Escapes via loop-carried register (`prev` and `cur` are two dynamic instances of same site!)
    let prev = { a: 0, b: 0 };
    let sumCarry = 0;
    for (let i = 1; i <= n; i++) {
        const cur = { a: i, b: i * 2 };
        sumCarry += prev.a + cur.b;
        prev = cur;
    }

    // Escapes via branch merge (2 different literal sites flowing into `picked`)
    let sumJoin = 0;
    for (let i = 0; i < n; i++) {
        const picked = (i & 1) === 0 ? { a: i, b: 1 } : { a: i, b: 2 };
        sumJoin += picked.a + picked.b;
    }

    // Escapes via call + array storage
    const arr = [];
    let sumCall = 0;
    for (let i = 0; i < 12; i++) {
        const o = { a: i, b: i + 3 };
        sumCall += sink(o);
        arr.push(o);
    }

    // Duplicate key + __proto__ key must never be mis-scalarized
    const protoBase = { tag: 77 };
    let sumProto = 0;
    for (let i = 0; i < 10; i++) {
        const d = { a: i, a: i + 5 };
        const p = { __proto__: protoBase, x: i };
        sumProto += d.a + p.tag + p.x;
    }

    // Try/catch mutation of non-escaping literal
    let sumTry = 0;
    for (let i = 0; i < 10; i++) {
        const box = { v: i };
        try {
            box.v = i * 3;
            if ((i & 1) === 1) throw 1;
            sumTry += box.v;
        } catch (e) {
            sumTry += box.v + e;
        }
    }

    return [sumCarry, sumJoin, sumCall, arr[11].a, arr[11].b, sumProto, sumTry].join(",");
}
let out = "";
for (let k = 0; k < 5; k++) out = testEscapeCases(40);
out;
"#;
    run_parity_both_backends("sroa_escape_cases.js", src_escape);
}

#[test]
fn sroa_bonus_inlined_return_literal_zero_alloc_and_monkey_patch_fallback() {
    let src = r#"
class Checker {
    constructor(limit) { this.limit = limit; }
    check(x) {
        if (x < this.limit) {
            return { ok: true, value: x * 2 };
        }
        return { ok: false, value: this.limit };
    }
}
function makeRes(x) {
    return { value: x + 1, issues: x & 3 };
}
function runReturnSroa(checker, n) {
    let acc = 0;
    for (let i = 0; i < n; i++) {
        const r1 = checker.check(i & 15);
        if (r1.ok) {
            acc += r1.value;
        } else {
            acc -= r1.value;
        }
        const r2 = makeRes(i);
        acc += r2.value + r2.issues;
    }
    return acc;
}
const chk = new Checker(10);
"#;

    let mut vm_i = Vm::new();
    vm_i.jit_enabled = false;
    vm_i.eval_with_source(EvalSource::js("ret_sroa.js", src))
        .expect("interp define");
    let chk_a_i = vm_i.interner.intern("chk");
    let chk_i = vm_i.get_global(chk_a_i).unwrap();
    let run_a_i = vm_i.interner.intern("runReturnSroa");
    let run_i = vm_i.get_global(run_a_i).unwrap();
    let expected = vm_i
        .call_value(run_i, Value::UNDEFINED, &[chk_i, Value::from_int(10_000)])
        .expect("interp 10k");

    let mut vm_j = Vm::new();
    vm_j.jit_enabled = true;
    vm_j.jit_threshold = 2;
    vm_j.set_jit_backend(Box::new(CraneliftJit::new().expect("init CraneliftJit")));
    vm_j.eval_with_source(EvalSource::js("ret_sroa.js", src))
        .expect("jit define");
    let chk_a_j = vm_j.interner.intern("chk");
    let chk_j = vm_j.get_global(chk_a_j).unwrap();
    let run_a_j = vm_j.interner.intern("runReturnSroa");
    let run_j = vm_j.get_global(run_a_j).unwrap();

    for _ in 0..4 {
        vm_j.call_value(run_j, Value::UNDEFINED, &[chk_j, Value::from_int(20)])
            .expect("warmup");
    }

    let live_before = live_objects(&vm_j);
    let gc_before = vm_j.heap.total_gc_runs;
    let actual = vm_j
        .call_value(run_j, Value::UNDEFINED, &[chk_j, Value::from_int(10_000)])
        .expect("jit 10k");
    let live_after = live_objects(&vm_j);
    let gc_after = vm_j.heap.total_gc_runs;

    assert_eq!(format_val(&vm_i, expected), format_val(&vm_j, actual));
    assert_eq!(gc_before, gc_after, "return-literal SROA triggered GC");
    assert_eq!(
        live_after - live_before,
        0,
        "return-literal SROA must allocate 0 objects over 10,000 iterations (delta={})",
        live_after - live_before
    );

    // Now monkey-patch BOTH `Checker.prototype.check` AND global `makeRes` to return real objects
    // with getters / different shapes, proving `sroa_fallback_vars` restores exact JS semantics!
    let patch_src = r#"
Checker.prototype.check = function(x) {
    return { get ok() { return (x & 1) === 0; }, value: x + 100 };
};
makeRes = function(x) {
    return { extra: 1, value: x * 3, issues: 7 };
};
runReturnSroa(chk, 50);
"#;
    let exp_patch = vm_i
        .eval_with_source(EvalSource::js("ret_sroa_patch.js", patch_src))
        .expect("interp patch");
    let act_patch = vm_j
        .eval_with_source(EvalSource::js("ret_sroa_patch.js", patch_src))
        .expect("jit patch");
    assert_eq!(format_val(&vm_i, exp_patch), format_val(&vm_j, act_patch));
}

// ============================================================================
// 2. Multi-Level Cross-Function Inlining (Math.floor, Upvalues, SetProp, call_feedback)
// ============================================================================

#[test]
fn multi_level_inlining_math_upvalues_setprop_and_call_feedback() {
    // 2A: 2-level nested inlining (`outer -> mid -> leaf`) with `Math.floor`, `if`/`else`,
    //     `SetProp` on `this`, and module/closure `GetUpvalue` helpers!
    let src_nested = r#"
"use strict";
function makeEngine(taxBps) {
    function roundFee(cents, bps) {
        if (cents <= 0) return 0;
        return Math.floor((cents * bps) / 10000);
    }
    class Billing {
        constructor(base) {
            this.base = base;
            this.total = 0;
        }
        fee(amount) {
            const f = roundFee(amount, taxBps);
            return f + (amount > 1000 ? 1 : 0);
        }
        apply(amount) {
            const f = this.fee(amount);
            this.total = this.total + (amount - f + this.base);
            return this.total;
        }
        run(n) {
            let last = 0;
            for (let i = 1; i <= n; i++) {
                last = this.apply(i * 13);
            }
            return last;
        }
    }
    return new Billing(5);
}
const eng = makeEngine(250);
eng.run(10);
eng.run(10);
eng.run(10);
const res = eng.run(2000);
res;
"#;
    let (stats_c, stats_l) = run_parity_both_backends("multi_level_inline.js", src_nested);
    assert!(
        stats_c.jit_entry_calls < 80,
        "expected 2-level inlining to avoid Rust entries in CraneliftJit, got entries={}",
        stats_c.jit_entry_calls
    );
    assert!(
        stats_l.compiled_chunks >= 2,
        "expected tiered compilation to run: {stats_l:?}"
    );

    // 2B: `vm.call_feedback`-driven polymorphic (2-way) `Op::Call` and `Op::CallThis` inlining,
    //     plus runtime monkey-patch of `Math.floor` and prototype methods!
    let src_poly_fb = r#"
"use strict";
function addScaled(x, y) { return Math.floor((x * 3 + y) / 2); }
function subScaled(x, y) { return x > y ? x - y : y - x; }

function dispatchCall(fns, n) {
    let acc = 0;
    for (let i = 0; i < n; i++) {
        const fn = fns[i & 1];
        acc += fn(i + 7, (i & 15) + 1);
    }
    return acc;
}

class A { constructor(v) { this.v = v; } calc(x) { return Math.floor((this.v * x) / 3); } }
class B { constructor(v) { this.v = v; } calc(x) { return this.v + x * 2; } }

function dispatchMethod(objs, n) {
    let acc = 0;
    for (let i = 0; i < n; i++) {
        const o = objs[i & 1];
        acc += o.calc(i & 31);
    }
    return acc;
}

const fns = [addScaled, subScaled];
const objs = [new A(11), new B(7)];
let total = 0;
for (let r = 0; r < 160; r++) {
    total += dispatchCall(fns, 20) + dispatchMethod(objs, 20);
}
// Monkey-patch Math.floor & add a 3rd dynamic function/class to verify slow-path soundness!
const origFloor = Math.floor;
Math.floor = function(v) { return origFloor(v) + 1; };
total += dispatchCall(fns, 10) + dispatchMethod(objs, 10);
total += dispatchCall([function(a, b) { return a * b; }, addScaled], 10);
Math.floor = origFloor;
total;
"#;
    run_parity_both_backends("call_feedback_poly_inline.js", src_poly_fb);
}

// ============================================================================
// 3. GC-Sound 3-Way Runtime String-Key `GetElem` IC (`out[cfg.plan]`)
// ============================================================================

#[test]
fn string_key_get_elem_3way_ic_gc_reuse_shape_change_accessor_and_proto() {
    let src = r#"
function lookupPlans(out, keys, rounds) {
    let acc = 0;
    for (let r = 0; r < rounds; r++) {
        for (let i = 0; i < keys.length; i++) {
            const k = keys[i];
            const v = out[k];
            if (v !== undefined) acc += v;
        }
    }
    return acc;
}
function churnStrings(n) {
    let len = 0;
    for (let i = 0; i < n; i++) {
        const s = "tmp_key_" + i + "_" + (i * 7);
        len += s.length;
    }
    return len;
}
const out = { free: 10, pro: 25, enterprise: 100 };
const keys3 = ["free", "pro", "enterprise"];
"#;

    let mut vm_i = Vm::new();
    vm_i.jit_enabled = false;
    vm_i.eval_with_source(EvalSource::js("str_ic.js", src))
        .expect("interp init");

    let mut vm_j = Vm::new();
    vm_j.jit_enabled = true;
    vm_j.jit_threshold = 2;
    vm_j.set_jit_backend(Box::new(LazyCraneliftJit::new()));
    vm_j.eval_with_source(EvalSource::js("str_ic.js", src))
        .expect("jit init");

    let run_step = |vm_i: &mut Vm, vm_j: &mut Vm, label: &str, step_src: &str, force_gc: bool| {
        if force_gc {
            vm_i.collect_garbage();
            vm_j.collect_garbage();
        }
        let ri = vm_i
            .eval_with_source(EvalSource::js(label, step_src))
            .unwrap_or_else(|e| panic!("interp failed at {label}: {}", e.message));
        let rj = vm_j
            .eval_with_source(EvalSource::js(label, step_src))
            .unwrap_or_else(|e| panic!("jit failed at {label}: {}", e.message));
        assert_eq!(
            format_val(vm_i, ri),
            format_val(vm_j, rj),
            "mismatch at {label}"
        );
    };

    // Step 1: Warm up in Baseline & promote to Tier-2 with 3 hot keys (`free`, `pro`, `enterprise`).
    run_step(
        &mut vm_i,
        &mut vm_j,
        "step1_warm",
        "let s = 0; for (let i = 0; i < 160; i++) s += lookupPlans(out, keys3, 5); s;",
        false,
    );

    // Step 2: >3 keys (LRU eviction inside 3-way IC) + shape transition (adding `custom` & `vip`).
    run_step(
        &mut vm_i,
        &mut vm_j,
        "step2_shape_lru",
        r#"
out.custom = 55;
out.vip = 200;
const keys5 = ["free", "pro", "enterprise", "custom", "vip"];
lookupPlans(out, keys5, 20);
"#,
        false,
    );

    // Step 3: Allocate ephemeral dynamic keys, collect garbage so old string IDs are freed &
    //         reallocated to DIFFERENT strings, then re-query `lookupPlans`!
    //         Validates `vm.heap.total_gc_runs == cell.gc_gen` catches string-slot reuse!
    run_step(
        &mut vm_i,
        &mut vm_j,
        "step3_pre_gc_dyn_keys",
        r#"
let dynKeys = [("fr" + "ee"), ("p" + "ro"), ("enter" + "prise")];
let a = lookupPlans(out, dynKeys, 10);
dynKeys = null;
churnStrings(500);
a;
"#,
        false,
    );
    run_step(
        &mut vm_i,
        &mut vm_j,
        "step3_post_gc_reuse",
        r#"
// Allocate fresh strings that reuse freed `str_id` slots from `dynKeys`!
const freshReuse = [];
for (let i = 0; i < 120; i++) {
    freshReuse.push(i % 2 === 0 ? ("enter" + "prise") : ("fr" + "ee"));
}
const bogus = ["not_a_key_" + 1, "not_a_key_" + 2, "pro"];
lookupPlans(out, freshReuse, 3) + lookupPlans(out, bogus, 10);
"#,
        true,
    );

    // Step 4: Turn an existing data property into an accessor getter via `Object.defineProperty`!
    run_step(
        &mut vm_i,
        &mut vm_j,
        "step4_getter",
        r#"
let getterHits = 0;
Object.defineProperty(out, "pro", {
    get() { getterHits++; return 777; },
    configurable: true,
    enumerable: true,
});
lookupPlans(out, keys3, 5) + getterHits;
"#,
        false,
    );

    // Step 5: `delete` property + prototype chain fallback (`Object.create(proto)`).
    run_step(
        &mut vm_i,
        &mut vm_j,
        "step5_delete_and_proto",
        r#"
const proto = { free: 3, pro: 6, enterprise: 9 };
const child = Object.create(proto);
child.pro = 60;
const r1 = lookupPlans(child, keys3, 10);
delete child.pro;
const r2 = lookupPlans(child, keys3, 10);
r1 * 1000 + r2;
"#,
        false,
    );
}

// ============================================================================
// 4. TypeScript `ChunkTypeHints` Guarded Specialization + Dynamic JS Fallback
// ============================================================================

#[test]
fn ts_type_hints_guarded_numeric_kernel_and_dynamic_js_fallback() {
    let src = r#"
function computeFee(amountCents, bps) {
    return Math.floor((amountCents * bps) / 10000);
}
function numericLoop(n, scale) {
    let acc = 0;
    for (let i = 0; i < n; i++) {
        const x = (i * scale) - 3.5;
        const a = Math.abs(x);
        const t = Math.trunc(a);
        const r = Math.round(x * 0.5);
        const hi = Math.max(r, -5);
        const m = Math.min(t, hi);
        acc += m + (i % 7);
    }
    return acc;
}
function negZeroMod(x, y) {
    return x % y;
}
"#;

    let mut vm_i = Vm::new();
    vm_i.jit_enabled = false;
    vm_i.eval_with_source(EvalSource::js("ts_hints.js", src))
        .expect("interp define");

    let mut vm_j = Vm::new();
    vm_j.jit_enabled = true;
    vm_j.jit_threshold = 2;
    vm_j.set_jit_backend(Box::new(CraneliftJit::new().expect("init CraneliftJit")));
    vm_j.eval_with_source(EvalSource::js("ts_hints.js", src))
        .expect("jit define");

    // Attach `ChunkTypeHints` (`Number` / `Int32`) to all 3 functions BEFORE they compile!
    let mut attached = 0usize;
    for ch in &mut vm_j.program.chunks {
        let Some(name_atom) = ch.name else {
            continue;
        };
        let name = vm_j.interner.resolve(name_atom);
        match name {
            "computeFee" => {
                ch.type_hints = Some(Box::new(ChunkTypeHints {
                    param_types: vec![TsTypeHint::Number, TsTypeHint::Number],
                    return_type: TsTypeHint::Number,
                    this_fields: Vec::new(),
                }));
                attached += 1;
            }
            "numericLoop" => {
                ch.type_hints = Some(Box::new(ChunkTypeHints {
                    param_types: vec![TsTypeHint::Int32, TsTypeHint::Number],
                    return_type: TsTypeHint::Number,
                    this_fields: Vec::new(),
                }));
                attached += 1;
            }
            "negZeroMod" => {
                ch.type_hints = Some(Box::new(ChunkTypeHints {
                    param_types: vec![TsTypeHint::Number, TsTypeHint::Number],
                    return_type: TsTypeHint::Number,
                    this_fields: Vec::new(),
                }));
                attached += 1;
            }
            _ => {}
        }
    }
    assert_eq!(attached, 3, "expected to attach ChunkTypeHints to 3 chunks");

    // 1. Valid numeric fast path (i32, f64, overflow, NaN, Infinity, -0.0)
    let call_numeric = r#"
let acc = 0;
for (let i = 0; i < 100; i++) {
    acc += computeFee(12500 + i * 37, 290);
}
let loopRes = 0;
for (let k = 0; k < 12; k++) {
    loopRes += numericLoop(200, 1.25);
}
const edge1 = computeFee(1e12, 250);
const edge2 = computeFee(NaN, 100);
const edge3 = computeFee(Infinity, 100);
let nz = true;
for (let k = 0; k < 4; k++) {
    nz = nz && Object.is(negZeroMod(-0, 5), -0) && Object.is(negZeroMod(-10, 5), -0);
}
[acc, loopRes, edge1, String(edge2), String(edge3), nz].join("|");
"#;
    let exp_num = vm_i
        .eval_with_source(EvalSource::js("ts_num_fast.js", call_numeric))
        .expect("interp numeric");
    let act_num = vm_j
        .eval_with_source(EvalSource::js("ts_num_fast.js", call_numeric))
        .expect("jit numeric");
    assert_eq!(format_val(&vm_i, exp_num), format_val(&vm_j, act_num));
    assert!(
        vm_j.jit_stats.boxed_opt_chunks >= 3,
        "expected all 3 ChunkTypeHints functions to compile as BoxedOpt, got {:?}",
        vm_j.jit_stats
    );

    // 2. Dynamic JS caller passing non-number values ("string", { valueOf }, null, undefined, true)
    //    AND monkey-patching `Math.floor` -> MUST fall back to exact JS semantics!
    let call_dynamic = r#"
let sideEffect = 0;
const objNum = { valueOf() { sideEffect++; return 40000; } };
const d1 = computeFee("50000", "250");
const d2 = computeFee(objNum, 300);
const d3 = computeFee(null, 250);
const d4 = computeFee(undefined, 250);
const d5 = computeFee(true, 10000);
const d6 = computeFee("not_a_num", 250);
const d7 = numericLoop("10", "2.5");
const d8 = Object.is(negZeroMod("-0", 3), -0);

const savedFloor = Math.floor;
Math.floor = function(v) { return savedFloor(v) + 42; };
const patched = computeFee(10000, 500);
Math.floor = savedFloor;

[d1, d2, sideEffect, d3, String(d4), d5, String(d6), d7, d8, patched].join("|");
"#;
    let exp_dyn = vm_i
        .eval_with_source(EvalSource::js("ts_num_dyn.js", call_dynamic))
        .expect("interp dynamic fallback");
    let act_dyn = vm_j
        .eval_with_source(EvalSource::js("ts_num_dyn.js", call_dynamic))
        .expect("jit dynamic fallback");
    assert_eq!(format_val(&vm_i, exp_dyn), format_val(&vm_j, act_dyn));
}

// ============================================================================
// 5. Tier-1 -> Tier-2 Selective Promotion (`stay_baseline`)
// ============================================================================

#[test]
fn selective_tier2_promotion_keeps_boxed_fast_in_baseline_and_promotes_real_upgrades() {
    let src = r#"
// Non-looping, heavy-runtime (`try/catch` + `ConcatStr` + >28 ops + >2 calls, no SROA, no TS hints):
// Would only compile as `boxed_fast` -> MUST stay in native Tier-1 `kodra-baseline`!
function stayInBaseline(a, b, c) {
    let s = "";
    try {
        const s1 = String(a);
        const s2 = String(b);
        const s3 = String(c);
        const s4 = String(a + b);
        const s5 = String(b + c);
        s = `${s1}-${s2}-${s3}-${s4}-${s5}`;
    } catch (e) {
        s = "err";
    }
    return s.length;
}

// Hot looping function -> MUST promote to Tier-2!
function promoteLoop(n) {
    let acc = 0;
    for (let i = 0; i < n; i++) {
        acc += (i * 3) ^ (i >> 1);
    }
    return acc;
}

// Small `BoxedOpt` helper (`<= 28` ops, no calls) -> MUST promote to Tier-2!
function promoteSmall(x, y) {
    return (x + y) * 3 - (x - y);
}

let out = 0;
for (let i = 0; i < 200; i++) {
    out += stayInBaseline(i, i + 1, i + 2);
    out += promoteLoop(10);
    out += promoteSmall(i, i + 5);
}
out;
"#;

    let expected = eval_interp("stay_baseline.js", src);

    let mut vm = Vm::new();
    vm.jit_enabled = true;
    vm.jit_threshold = 2;
    vm.set_jit_backend(Box::new(LazyCraneliftJit::new()));
    let res = vm
        .eval_with_source(EvalSource::js("stay_baseline.js", src))
        .expect("tiered eval");
    assert_eq!(vm.jit_depth, 0);
    assert_eq!(expected, format_val(&vm, res));

    let find_chunk = |name: &str| -> usize {
        vm.program
            .chunks
            .iter()
            .position(|c| c.name.is_some_and(|a| vm.interner.resolve(a) == name))
            .unwrap_or_else(|| panic!("chunk {name} not found"))
    };

    let stay_idx = find_chunk("stayInBaseline");
    let loop_idx = find_chunk("promoteLoop");
    let small_idx = find_chunk("promoteSmall");

    assert_eq!(
        vm.jit_tiers.get(stay_idx).copied(),
        Some(JIT_TIER_BASELINE),
        "stayInBaseline must remain in Tier-1 baseline (`stay_baseline`), stats={:?}",
        vm.jit_stats
    );
    assert_eq!(
        vm.jit_tiers.get(loop_idx).copied(),
        Some(JIT_TIER_OPT),
        "promoteLoop must promote to Tier-2, stats={:?}",
        vm.jit_stats
    );
    assert_eq!(
        vm.jit_tiers.get(small_idx).copied(),
        Some(JIT_TIER_OPT),
        "promoteSmall must promote to Tier-2, stats={:?}",
        vm.jit_stats
    );
    assert_eq!(
        vm.jit_stats.boxed_fast_chunks, 0,
        "no useless boxed_fast promotions should occur: {:?}",
        vm.jit_stats
    );
}

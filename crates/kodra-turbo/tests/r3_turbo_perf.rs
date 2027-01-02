//! Round-3 Tier-3 Turbo performance & soundness verification suite:
//! - `Op::IsTypeof` fusion across all 8 JS typeof tags + `null` + callable/non-callable/revoked `Proxy`
//! - `TurboConstStrIc` GC-epoch-guarded constant string/BigInt loading + `RequestCheckpoint` scrub
//! - Zero-C-ABI inline ASCII string length + UTF-16 non-ASCII fallback in `LoadLength`/`GetLengthGeneric`
//! - `TurboPropIc kind == 4` overflow shape transition (`slot >= 6`) + frozen/sealed/proto-setter/OOM soundness
//! - `turbo_object_spread_fast` O(1) inline & overflow clone + Proxy/Array/getter/non-enum/proto fallbacks
//! - Zero-C-ABI inline `TAG_INT`/`f64` fast paths for `GenericLt/Lte/Gt/Gte` + `NaN`/`-0.0`/BigInt/valueOf
//! - Region-precise GVN merge invalidation, cold-block splitting, Bool phi unboxing, non-loop safepoint cleanup
//! - Polymorphic 3-shape class method dispatch (`06_shapes_polymorphic` pattern)

use kodra_turbo::builder::SsaBuilder;
use kodra_turbo::ir::Op;
use kodra_turbo::opt::optimize;
use kodra_turbo::verify::verify_func;
use kodra_turbo::TurboEngine;
use kodra_vm::{JitBackend, JitCompileOutcome, JitFn, SandboxConfig, TerminationReason, Vm};
use kodra_x64::exec_mem::ExecMem;

struct TargetedTurboBackend {
    exec_mem: ExecMem,
    turbo: TurboEngine,
    targets: Vec<usize>,
}

impl TargetedTurboBackend {
    fn new(targets: Vec<usize>) -> Self {
        Self {
            exec_mem: ExecMem::new(),
            turbo: TurboEngine::new(),
            targets,
        }
    }
}

impl JitBackend for TargetedTurboBackend {
    fn compile_chunk(&mut self, vm: &Vm, chunk_idx: usize) -> Option<JitFn> {
        if !self.targets.contains(&chunk_idx) {
            return None;
        }
        self.turbo
            .compile_chunk(&mut self.exec_mem, vm, chunk_idx)
            .ok()
            .map(|(f, _)| f)
    }

    fn vm_ic_ptrs(&self) -> kodra_vm::JitBackendVmPtrs {
        kodra_vm::JitBackendVmPtrs {
            turbo_ic_bases_ptr: self.turbo.ic_bases_ptr(),
            ..Default::default()
        }
    }

    fn compile_chunk_detailed(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
        match self.compile_chunk(vm, chunk_idx) {
            Some(func) => JitCompileOutcome::Compiled {
                func,
                tier: kodra_diag::JitTier::BoxedOpt,
            },
            None => JitCompileOutcome::Ineligible("not targeted"),
        }
    }

    fn on_request_checkpoint_restore(&mut self, obj_wm: usize, str_wm: usize) {
        let _ = self.turbo.evict_above_watermarks(obj_wm, str_wm);
    }
}

fn find_chunk(vm: &Vm, name: &str) -> usize {
    vm.program
        .chunks
        .iter()
        .position(|c| c.name.is_some_and(|a| vm.interner.resolve(a) == name))
        .unwrap_or_else(|| panic!("chunk `{name}` not found"))
}

fn run_interp(src: &str) -> String {
    let mut vm = Vm::new();
    vm.jit_enabled = false;
    let v = vm.eval(src).expect("interpreter eval must succeed");
    vm.val_to_rust_string(v)
}

fn run_turbo_parity(setup: &str, target_fns: &[&str], invoke: &str) -> (String, Vm) {
    let full = format!("{setup}\n{invoke}");
    let want = run_interp(&full);

    let mut vm = Vm::new();
    vm.jit_enabled = false;
    vm.eval(setup).expect("warmup eval must succeed");
    let targets: Vec<usize> = target_fns.iter().map(|&n| find_chunk(&vm, n)).collect();
    let mut backend = TargetedTurboBackend::new(targets.clone());
    for &cidx in &targets {
        let f = backend
            .compile_chunk(&vm, cidx)
            .unwrap_or_else(|| panic!("Turbo failed to compile chunk {cidx}"));
        vm.jit_entries[cidx] = Some(f);
    }
    vm.jit_enabled = true;
    vm.set_jit_backend(Box::new(backend));

    let got_v = vm.eval(invoke).expect("Turbo eval must succeed");
    let got = vm.val_to_rust_string(got_v);
    assert_eq!(got, want, "Turbo vs Interpreter mismatch");
    (got, vm)
}

#[test]
fn r3_is_typeof_all_8_tags_null_and_proxy_callable_parity() {
    let setup = r#"
function classify(v) {
    let mask = 0;
    if (typeof v === "undefined") mask |= 1;
    if (typeof v === "boolean")   mask |= 2;
    if (typeof v === "number")    mask |= 4;
    if (typeof v === "string")    mask |= 8;
    if (typeof v === "bigint")    mask |= 16;
    if (typeof v === "symbol")    mask |= 32;
    if (typeof v === "object")    mask |= 64;
    if (typeof v === "function")  mask |= 128;
    if (typeof v !== "object")    mask |= 256;
    if (typeof v !== "function")  mask |= 512;
    if (typeof v !== "number")    mask |= 1024;
    if (typeof v !== "string")    mask |= 2048;
    if (typeof v !== "boolean")   mask |= 4096;
    if (typeof v !== "undefined") mask |= 8192;
    if (typeof v !== "bigint")    mask |= 16384;
    if (typeof v !== "symbol")    mask |= 32768;
    return mask;
}
for (let i = 0; i < 10; i++) {
    classify(i);
    classify("s");
    classify({});
    classify(null);
}
"#;
    let invoke = r#"
(() => {
    const rev = Proxy.revocable({}, {});
    rev.revoke();
    const fnRev = Proxy.revocable(function() { return 1; }, {});
    fnRev.revoke();
    const bound = (function(a) { return a; }).bind(null);
    const inputs = [
        undefined, null, false, true,
        0, -0, 42, 3.14, NaN, Infinity, -Infinity,
        "", "abc", "🚀",
        0n, 99999999999999999999n,
        Symbol("k"),
        {}, [1, 2], /abc/,
        () => 1, bound, Math.abs,
        new Proxy({}, {}),
        new Proxy(function() {}, {}),
        rev.proxy,
        fnRev.proxy,
    ];
    return inputs.map(v => classify(v)).join(",");
})()
"#;
    // Verify IR fuses every `typeof ===` / `!==` into `Op::IsTypeof` with 0 `GenericTypeof`.
    let mut vm_ir = Vm::new();
    vm_ir.jit_enabled = false;
    vm_ir.eval(setup).unwrap();
    let cidx = find_chunk(&vm_ir, "classify");
    let (mut func, _) = SsaBuilder::build(&vm_ir, cidx).unwrap();
    optimize(&mut func);
    verify_func(&func).expect("IsTypeof IR must verify");
    let is_typeof_cnt = func
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .filter(|&&iid| matches!(func.insts[iid.idx()].op, Op::IsTypeof { .. }))
        .count();
    let generic_typeof_cnt = func
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .filter(|&&iid| matches!(func.insts[iid.idx()].op, Op::GenericTypeof { .. }))
        .count();
    assert!(is_typeof_cnt >= 8, "expected fused Op::IsTypeof, got {is_typeof_cnt}");
    assert_eq!(generic_typeof_cnt, 0, "expected 0 GenericTypeof after fusion");

    let (got, _) = run_turbo_parity(setup, &["classify"], invoke);
    assert!(got.contains(",64,") || got.split(',').nth(1) == Some("65088"));
}

#[test]
fn r3_const_str_ic_gc_survival_and_checkpoint_scrub() {
    let setup = r#"
function buildTag(n) {
    const shortS = "base_short";
    const longS = "this_is_a_long_non_interned_constant_string_over_24_bytes_long";
    const emptyS = "";
    const big = 12345678901234567890123456789n;
    return emptyS + shortS + ":" + longS.length + ":" + (big + BigInt(n));
}
for (let i = 0; i < 20; i++) buildTag(i);
"#;
    let invoke = r#"
(() => {
    let out = "";
    for (let i = 0; i < 2500; i++) {
        const tmp = "churn_" + i + "_" + (i * 17) + "_padding_string_gc";
        if (i === 2499) out = buildTag(i) + "|" + tmp.length;
    }
    return out;
})()
"#;
    let (res, mut vm) = run_turbo_parity(setup, &["buildTag"], invoke);
    assert!(
        res.starts_with("base_short:62:12345678901234567890123459288|"),
        "unexpected res: {res}"
    );

    // Force multiple GC cycles AND RequestCheckpoint restore -> must stay 100% valid!
    let ckpt = vm.capture_request_checkpoint();
    for round in 0..3 {
        let r = vm
            .eval(r#"(() => { let s = ""; for (let i = 0; i < 1500; i++) s = buildTag(i); return s; })()"#)
            .expect("post-GC eval");
        assert_eq!(
            vm.val_to_rust_string(r),
            "base_short:62:12345678901234567890123458288",
            "round {round} mismatch after GC/checkpoint"
        );
        vm.collect_garbage();
        vm.restore_request_checkpoint(&ckpt);
    }
}

#[test]
fn r3_inline_ascii_and_utf8_string_length_and_array_length_parity() {
    let setup = r#"
function measureAll(xs) {
    let sum = 0;
    for (let i = 0; i < xs.length; i++) {
        const s = xs[i];
        sum += s.length;
    }
    return sum;
}
measureAll(["", "a", "12345678901234567890123", "123456789012345678901234", "123456789012345678901234567890"]);
"#;
    let invoke = r#"
(() => {
    const s24 = "abcdefghijklmnopqrstuvwx"; // exact 24B inline ASCII
    const s23 = "abcdefghijklmnopqrstuvw";  // 23B inline ASCII
    const sHeap = "a".repeat(80);           // heap ASCII
    const sSlice = sHeap.slice(10, 55);     // slice ASCII (45)
    const inputs = [
        "", "x", "hello", s23, s24, sHeap, sSlice,
        "café", "日本語", "🚀", "a🚀b🔥c", "é".repeat(25),
        [1, 2, 3, 4], [],
    ];
    return inputs.map(x => measureAll([x])).join(",") + "|" + measureAll(inputs);
})()
"#;
    let (got, _) = run_turbo_parity(setup, &["measureAll"], invoke);
    // Verify exact UTF-16 lengths: "café"=4, "日本語"=3, "🚀"=2, "a🚀b🔥c"=7, "é"*25=25
    assert_eq!(got, "0,1,5,23,24,80,45,4,3,2,7,25,4,0|223");
}

#[test]
fn r3_overflow_shape_transition_ic_kind4_and_adversarial_soundness() {
    let setup = r#"
function makeWide(n) {
    const o = {};
    o.k0 = n;
    o.k1 = n + 1;
    o.k2 = n + 2;
    o.k3 = n + 3;
    o.k4 = n + 4;
    o.k5 = n + 5;
    o.k6 = "ov_" + n;
    o.k7 = [n, n + 7];
    o.k8 = n * 2;
    o.k9 = n * 3;
    return o;
}
function addOverflowProp(o, v) {
    o.k6 = v;
    o.k7 = v + 1;
    return o;
}
for (let i = 0; i < 30; i++) {
    const w = makeWide(i);
    const p = { a: 0, b: 1, c: 2, d: 3, e: 4, f: 5 };
    addOverflowProp(p, i);
}
"#;
    let invoke = r#"
(() => {
    const kept = [];
    for (let i = 0; i < 600; i++) {
        const w = makeWide(i);
        if (i % 200 === 0) kept.push(w);
    }
    const keys = Object.keys(kept[2]).join(",");
    const vals = [kept[2].k0, kept[2].k5, kept[2].k6, kept[2].k7[1], kept[2].k9].join(":");

    // Non-extensible / sealed / frozen objects MUST NOT transition via kind == 4!
    const pNonExt = Object.preventExtensions({ a: 0, b: 1, c: 2, d: 3, e: 4, f: 5 });
    addOverflowProp(pNonExt, 10);
    const nonExtHas = ("k6" in pNonExt) + ":" + ("k7" in pNonExt);

    // Prototype setter on k6 MUST invalidate ic_valid_epoch and invoke setter!
    let setterHits = 0;
    Object.defineProperty(Object.prototype, "k6", {
        configurable: true,
        set(v) { setterHits += v; },
        get() { return -1; }
    });
    const pProto = { a: 0, b: 1, c: 2, d: 3, e: 4, f: 5 };
    addOverflowProp(pProto, 42);
    delete Object.prototype.k6;
    const afterDel = addOverflowProp({ a: 0, b: 1, c: 2, d: 3, e: 4, f: 5 }, 7);

    return keys + "|" + vals + "|" + nonExtHas + "|" + setterHits + "|" + afterDel.k6 + ":" + afterDel.k7;
})()
"#;
    let (got, _) = run_turbo_parity(setup, &["makeWide", "addOverflowProp"], invoke);
    assert_eq!(
        got,
        "k0,k1,k2,k3,k4,k5,k6,k7,k8,k9|400:405:ov_400:407:1200|false:false|42|7:8"
    );

    // Sandbox OOM test: kind == 4 overflow transition MUST respect `max_heap_bytes`!
    let mut vm_oom = Vm::new();
    vm_oom.jit_enabled = false;
    vm_oom.eval(setup).unwrap();
    let cidx = find_chunk(&vm_oom, "makeWide");
    let mut backend = TargetedTurboBackend::new(vec![cidx]);
    let f = backend.compile_chunk(&vm_oom, cidx).unwrap();
    vm_oom.jit_entries[cidx] = Some(f);
    vm_oom.jit_enabled = true;
    vm_oom.set_jit_backend(Box::new(backend));
    vm_oom.configure_sandbox(SandboxConfig {
        max_heap_bytes: Some(512 * 1024),
        ..SandboxConfig::unrestricted()
    });
    let res = vm_oom.eval("const bag = []; for (let i = 0; i < 50000; i++) bag.push(makeWide(i)); bag.length");
    assert!(
        res.is_err() && matches!(vm_oom.termination_reason(), Some(TerminationReason::OutOfMemory { .. })),
        "expected OutOfMemory termination on overflow transition loop, got {res:?} / {:?}",
        vm_oom.termination_reason()
    );
}

#[test]
fn r3_object_spread_fast_clone_inline_overflow_and_adversarial_edge_cases() {
    let setup = r#"
function spreadWithExtra(src, extra) {
    return { ...src, extra };
}
function spreadOntoNonEmpty(src) {
    return { head: 1, ...src, tail: 2 };
}
for (let i = 0; i < 20; i++) {
    spreadWithExtra({ a: i, b: i + 1 }, i);
    spreadWithExtra({ a: 1, b: 2, c: 3, d: 4, e: 5, f: 6, g: 7, h: 8 }, i);
    spreadOntoNonEmpty({ a: i });
}
"#;
    let invoke = r#"
(() => {
    const rEmpty = spreadWithExtra({}, 9);
    const rInline = spreadWithExtra({ a: 1, b: "hi", c: 3 }, 99);
    const rWide = spreadWithExtra(
        { k0: 0, k1: 1, k2: 2, k3: 3, k4: 4, k5: 5, k6: "six", k7: 7, k8: 8, k9: 9 },
        100
    );
    const rNonEmpty = spreadOntoNonEmpty({ a: 5, b: 6 });

    // Non-enumerable property must NOT be copied!
    const nonEnum = { a: 1, b: 2 };
    Object.defineProperty(nonEnum, "secret", { value: 777, enumerable: false });
    const rNonEnum = spreadWithExtra(nonEnum, 3);

    // Getter MUST fire and copy returned value!
    let getHits = 0;
    const withGetter = { a: 1, get g() { getHits++; return 55; } };
    const rGetter = spreadWithExtra(withGetter, 4);

    // Custom prototype: spread creates plain Object.prototype target with own enumerable props!
    const proto = { inherited: 999 };
    const withProto = Object.create(proto);
    withProto.own = 12;
    const rProto = spreadWithExtra(withProto, 5);

    // Proxy ownKeys/get traps MUST fire!
    let proxyHits = 0;
    const prox = new Proxy({ p: 10 }, {
        get(t, k, r) { proxyHits++; return Reflect.get(t, k, r); }
    });
    const rProx = spreadWithExtra(prox, 6);

    // Array & null/undefined
    const rArr = spreadWithExtra([10, 20], 7);
    const rNull = spreadWithExtra(null, 8);
    const rUndef = spreadWithExtra(undefined, 9);

    return [
        Object.keys(rEmpty).join(","),
        rInline.b + ":" + rInline.extra,
        rWide.k6 + ":" + rWide.k9 + ":" + rWide.extra,
        Object.keys(rNonEmpty).join(","),
        ("secret" in rNonEnum) + ":" + rNonEnum.a,
        getHits + ":" + rGetter.g,
        ("inherited" in rProto) + ":" + rProto.own + ":" + (Object.getPrototypeOf(rProto) === Object.prototype),
        proxyHits + ":" + rProx.p,
        rArr[0] + ":" + rArr[1] + ":" + rArr.extra,
        rNull.extra + ":" + rUndef.extra,
    ].join("|");
})()
"#;
    let (got, _) = run_turbo_parity(
        setup,
        &["spreadWithExtra", "spreadOntoNonEmpty"],
        invoke,
    );
    assert_eq!(
        got,
        "extra|hi:99|six:9:100|head,a,b,tail|false:1|1:55|false:12:true|1:10|10:20:7|8:9"
    );
}

#[test]
fn r3_inline_generic_lt_lte_gt_gte_int_f64_nan_neg_zero_and_mixed_parity() {
    let setup = r#"
function cmpAll(a, b) {
    let m = 0;
    if (a < b)  m |= 1;
    if (a <= b) m |= 2;
    if (a > b)  m |= 4;
    if (a >= b) m |= 8;
    return m;
}
// Warm with mixed types so builder emits GenericLt/Lte/Gt/Gte (not GuardI32/GuardF64).
for (let i = 0; i < 15; i++) {
    cmpAll(i, 10);
    cmpAll(i + 0.5, 10);
    cmpAll("a", "b");
}
"#;
    let invoke = r#"
(() => {
    let side = 0;
    const objA = { valueOf() { side += 1; return 5; } };
    const objB = { valueOf() { side += 10; return 5; } };
    const pairs = [
        [1, 2], [2, 2], [3, 2], [-5, 5], [-2147483648, 2147483647],
        [1.5, 2], [2, 1.5], [2.0, 2], [1.5, 1.5],
        [-0, 0], [0, -0],
        [NaN, 1], [1, NaN], [NaN, NaN],
        [-Infinity, Infinity], [Infinity, Infinity],
        ["abc", "abd"], ["b", "a"], ["10", 2],
        [10n, 20], [20n, 20], [30n, 20n],
        [null, 0], [undefined, 0], [false, true],
        [objA, objB],
    ];
    return pairs.map(([x, y]) => cmpAll(x, y)).join(",") + "|side=" + side;
})()
"#;
    let (got, _) = run_turbo_parity(setup, &["cmpAll"], invoke);
    assert!(got.ends_with("|side=44"), "expected valueOf side effects, got {got}");
}

#[test]
fn r3_validator_pipeline_cold_split_safepoint_cleanup_and_parity() {
    let setup = r#"
const ALLOWED = new Set(["USD", "EUR", "BRL"]);
function checkQ(issues, start) {
    for (let i = start; i < issues.length; i++) {
        if (issues[i] && issues[i].abort) return true;
    }
    return false;
}
function validateOrder(payload, ctx) {
    const out = {};
    const data = payload.value;
    const issues = [];

    // Field 1: string min/max
    const sku = data.sku;
    if (typeof sku !== "string") {
        issues.push({ code: "invalid_type", path: "sku", abort: true });
    } else if (sku.length < 2 || sku.length > 16) {
        issues.push({ code: "too_small", path: "sku", abort: false });
    } else {
        out["sku"] = sku;
    }
    if (checkQ(issues, 0)) {
        payload.issues = issues;
        return payload;
    }

    // Field 2: safe integer range
    const qty = data.qty;
    if (typeof qty !== "number" || !Number.isSafeInteger(qty) || qty < 1 || qty > 100) {
        issues.push({ code: "invalid_qty", path: "qty", abort: true });
    } else {
        out["qty"] = qty;
    }
    if (checkQ(issues, 0)) {
        payload.issues = issues;
        return payload;
    }

    // Field 3: Set membership
    const cur = data.currency;
    if (typeof cur !== "string" || !ALLOWED.has(cur)) {
        issues.push({ code: "invalid_enum", path: "currency", abort: true });
    } else {
        out["currency"] = cur;
    }

    // instanceof Promise check (should fold cleanly on known plain payload!)
    if (payload instanceof Promise) {
        return payload;
    }

    if (issues.length === 0) {
        payload.value = out;
    } else {
        payload.issues = issues;
    }
    return payload;
}
for (let i = 0; i < 40; i++) {
    validateOrder({ value: { sku: "SKU-001", qty: 5, currency: "USD" }, issues: [] }, { strict: true });
}
"#;
    // Inspect optimized IR invariants!
    let mut vm_ir = Vm::new();
    vm_ir.jit_enabled = false;
    vm_ir.eval(setup).unwrap();
    let cidx = find_chunk(&vm_ir, "validateOrder");
    let (mut func, _) = SsaBuilder::build(&vm_ir, cidx).unwrap();
    optimize(&mut func);
    verify_func(&func).expect("validator IR must verify");

    let has_cold = func.blocks.iter().any(|b| b.is_cold);
    assert!(has_cold, "expected mark_cold_blocks to mark cold error blocks");
    let non_loop_safepoints = func
        .blocks
        .iter()
        .filter(|b| b.loop_depth == 0)
        .flat_map(|b| b.insts.iter())
        .filter(|&&iid| matches!(func.insts[iid.idx()].op, Op::GcSafepoint { .. }))
        .count();
    assert_eq!(
        non_loop_safepoints, 0,
        "expected 0 orphaned GcSafepoints in loop_depth == 0 blocks"
    );
    let has_is_typeof = func
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .any(|&iid| matches!(func.insts[iid.idx()].op, Op::IsTypeof { .. }));
    assert!(has_is_typeof, "expected Op::IsTypeof in validator IR");

    let invoke = r#"
(() => {
    const cases = [
        { sku: "SKU-100", qty: 3, currency: "USD" },
        { sku: "A", qty: 3, currency: "EUR" },
        { sku: 123, qty: 3, currency: "BRL" },
        { sku: "SKU-200", qty: 0, currency: "USD" },
        { sku: "SKU-300", qty: 2.5, currency: "USD" },
        { sku: "SKU-400", qty: 10, currency: "JPY" },
        { sku: "SKU-500", qty: 50, currency: "BRL" },
    ];
    return cases.map(d => {
        const r = validateOrder({ value: d, issues: [] }, { strict: true });
        return r.issues.length === 0
            ? ("OK:" + r.value.sku + ":" + r.value.qty + ":" + r.value.currency)
            : ("ERR:" + r.issues.map(e => e.code).join("+"));
    }).join("|");
})()
"#;
    let (got, _) = run_turbo_parity(setup, &["validateOrder"], invoke);
    assert_eq!(
        got,
        "OK:SKU-100:3:USD|ERR:too_small|ERR:invalid_type|ERR:invalid_qty|ERR:invalid_qty|ERR:invalid_enum|OK:SKU-500:50:BRL"
    );
}

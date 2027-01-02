//! FRENTE 3 — Heavy Tier-2 / Tier-3 JIT Torture Suite (`kodra-apex` + `kodra-turbo`).
//!
//! 110 adversarial, deterministic torture tests verifying exact bit-for-bit parity across all
//! 5 execution tiers (`Interpreter`, `Baseline`, `Loop`, `Turbo`, `Apex`) — including `-0.0` vs
//! `+0.0`, canonical `NaN`, strings, `BigInt`, arrays, objects, and exceptions:
//!   - Section A (20 tests): CSE & Shape / Prototype Invalidation Traps
//!   - Section B (20 tests): Re-entrancy & Side-Effect Traps in Hot Loops
//!   - Section C (20 tests): PEA (Partial Escape Analysis) & Deopt Materialization Torture
//!   - Section D (20 tests): Polymorphic / Megamorphic Call & Property ICs + `micro_inline`
//!   - Section E (15 tests): Numeric, Bitwise, Overflow, `-0`, `NaN` & Type Deopt Torture
//!   - Section F (15 tests): OSR (On-Stack Replacement) & `FrontierCut` (`try/catch`) Torture

use kodra_apex::ApexBackend;
use kodra_diag::JitTier;
use kodra_vm::{
    GenJitFn, JitBackend, JitCmp2Fn, JitCompileOutcome, JitFn, JitFn1, JitOsrFn, Value, Vm,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tier {
    Interpreter,
    /// Tier-1 Baseline only.
    Baseline,
    /// Tier-2 `loop_compiler` for every promoted chunk.
    Loop,
    /// Tier-3 `kodra-turbo` CFG-SSA for every promoted chunk it accepts (falling back to Apex).
    Turbo,
    /// The shipping `ApexBackend` tiering policy.
    Apex,
}

const TIERS: [Tier; 5] = [
    Tier::Interpreter,
    Tier::Baseline,
    Tier::Loop,
    Tier::Turbo,
    Tier::Apex,
];

/// [`ApexBackend`] with the optimizing compiler tier pinned for deterministic 5-tier differential
/// testing while preserving GC roots, OSR entries, and prototype-epoch invalidation hooks.
struct Pinned {
    inner: ApexBackend,
    tier: Tier,
    last_was_turbo: bool,
    last_jit_roots: Vec<Value>,
    last_compiled_osr: Option<JitOsrFn>,
}

impl Pinned {
    fn new(tier: Tier) -> Self {
        Self {
            inner: ApexBackend::new(),
            tier,
            last_was_turbo: false,
            last_jit_roots: Vec::new(),
            last_compiled_osr: None,
        }
    }
}

impl JitBackend for Pinned {
    fn supports_baseline(&self) -> bool {
        self.inner.supports_baseline()
    }
    fn vm_ic_ptrs(&self) -> kodra_vm::JitBackendVmPtrs {
        self.inner.vm_ic_ptrs()
    }

    fn compile_chunk(&mut self, vm: &Vm, chunk_idx: usize) -> Option<JitFn> {
        self.inner.compile_chunk(vm, chunk_idx)
    }

    fn compile_chunk_detailed(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
        self.last_was_turbo = false;
        self.last_jit_roots.clear();
        self.last_compiled_osr = None;
        self.inner.compile_chunk_detailed(vm, chunk_idx)
    }

    fn compile_chunk_baseline(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
        self.last_was_turbo = false;
        self.last_jit_roots.clear();
        self.last_compiled_osr = None;
        self.inner.compile_chunk_baseline(vm, chunk_idx)
    }

    fn compile_chunk_opt(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
        self.last_was_turbo = false;
        self.last_jit_roots.clear();
        self.last_compiled_osr = None;
        match self.tier {
            Tier::Baseline => JitCompileOutcome::Ineligible("pinned to Tier-1"),
            Tier::Loop => {
                let out = self.inner.apex.compile_loop_chunk(vm, chunk_idx);
                self.last_compiled_osr = self.inner.apex.take_last_loop_compiled_osr();
                out
            }
            Tier::Turbo => match self.inner.apex.compile_turbo_chunk_with_roots(vm, chunk_idx) {
                Some((func, roots)) => {
                    self.last_was_turbo = true;
                    self.last_jit_roots = roots;
                    JitCompileOutcome::Compiled {
                        func,
                        tier: JitTier::BoxedOpt,
                    }
                }
                None => {
                    let out = self.inner.compile_chunk_opt(vm, chunk_idx);
                    self.last_was_turbo = self.inner.take_last_compiled_is_turbo();
                    self.last_jit_roots = self.inner.take_last_jit_roots();
                    self.last_compiled_osr = self.inner.take_last_compiled_osr();
                    out
                }
            },
            Tier::Apex | Tier::Interpreter => {
                let out = self.inner.compile_chunk_opt(vm, chunk_idx);
                self.last_was_turbo = self.inner.take_last_compiled_is_turbo();
                self.last_jit_roots = self.inner.take_last_jit_roots();
                self.last_compiled_osr = self.inner.take_last_compiled_osr();
                out
            }
        }
    }

    fn compile_chunk_turbo(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
        self.last_was_turbo = false;
        self.last_jit_roots.clear();
        self.last_compiled_osr = None;
        match self.tier {
            Tier::Turbo => match self.inner.apex.compile_turbo_chunk_with_roots(vm, chunk_idx) {
                Some((func, roots)) => {
                    self.last_was_turbo = true;
                    self.last_jit_roots = roots;
                    JitCompileOutcome::Compiled {
                        func,
                        tier: JitTier::BoxedOpt,
                    }
                }
                None => JitCompileOutcome::Ineligible("turbo_rejected"),
            },
            Tier::Apex => {
                let out = self.inner.compile_chunk_turbo(vm, chunk_idx);
                self.last_was_turbo = self.inner.take_last_compiled_is_turbo();
                self.last_jit_roots = self.inner.take_last_jit_roots();
                out
            }
            _ => JitCompileOutcome::Ineligible("pinned"),
        }
    }

    fn is_turbo_upgrade_candidate(&self, vm: &Vm, chunk_idx: usize) -> bool {
        match self.tier {
            Tier::Turbo => true,
            Tier::Apex => self.inner.is_turbo_upgrade_candidate(vm, chunk_idx),
            _ => false,
        }
    }

    fn take_last_compiled_is_turbo(&mut self) -> bool {
        std::mem::replace(&mut self.last_was_turbo, false)
    }

    fn take_last_jit_roots(&mut self) -> Vec<Value> {
        std::mem::take(&mut self.last_jit_roots)
    }

    fn take_evicted_jit_chunks(&mut self) -> Vec<usize> {
        self.inner.take_evicted_jit_chunks()
    }

    fn take_last_fast_entries(&mut self) -> (Option<JitFn1>, Option<JitCmp2Fn>) {
        match self.tier {
            Tier::Loop => self.inner.apex.take_last_loop_fast_entries(),
            Tier::Turbo => {
                if self.last_was_turbo {
                    (None, None)
                } else {
                    self.inner.take_last_fast_entries()
                }
            }
            _ => self.inner.take_last_fast_entries(),
        }
    }

    fn take_last_compiled_osr(&mut self) -> Option<JitOsrFn> {
        self.last_compiled_osr.take()
    }

    fn compile_chunk_osr(&mut self, vm: &Vm, chunk_idx: usize, pc: usize) -> Option<JitOsrFn> {
        self.last_was_turbo = false;
        self.last_jit_roots.clear();
        match self.tier {
            Tier::Baseline => None,
            Tier::Loop => self.inner.apex.compile_loop_osr(vm, chunk_idx, pc),
            _ => {
                let osr = self.inner.compile_chunk_osr(vm, chunk_idx, pc);
                self.last_was_turbo = self.inner.take_last_compiled_is_turbo();
                self.last_jit_roots = self.inner.take_last_jit_roots();
                osr
            }
        }
    }

    fn take_last_osr_entry(&mut self) -> Option<(JitFn, Option<JitFn1>, Option<JitCmp2Fn>)> {
        match self.tier {
            Tier::Loop => self.inner.apex.take_last_osr_entry(),
            _ => self.inner.take_last_osr_entry(),
        }
    }

    fn compile_chunk_generator(&mut self, vm: &Vm, chunk_idx: usize) -> Option<(GenJitFn, u16)> {
        self.inner.compile_chunk_generator(vm, chunk_idx)
    }

    fn on_request_checkpoint_restore(&mut self, obj_wm: usize, str_wm: usize) {
        self.inner.on_request_checkpoint_restore(obj_wm, str_wm);
    }

    fn on_request_checkpoint_restore_ex(
        &mut self,
        obj_wm: usize,
        str_wm: usize,
        uv_wm: usize,
        prefix_intact: bool,
    ) {
        self.inner
            .on_request_checkpoint_restore_ex(obj_wm, str_wm, uv_wm, prefix_intact);
    }

    fn on_chunks_truncated(&mut self, chunks_len: usize) {
        self.inner.on_chunks_truncated(chunks_len);
    }

    fn on_proto_epoch_bumped(&mut self, epoch: u64) {
        self.inner.on_proto_epoch_bumped(epoch);
    }

    fn fast_tier2_promotion(&self) -> bool {
        true
    }
}

/// Bit-exact owned snapshot of a JS evaluation result (distinguishing `-0.0` from `+0.0`,
/// canonical `NaN`, strings, `BigInt`, primitives, objects, and uncaught exceptions).
#[derive(Debug, PartialEq, Eq)]
enum OwnedVal {
    Undefined,
    Null,
    Bool(bool),
    NumBits(u64),
    Str(String),
    BigInt(String),
    Other(String),
    Threw(String),
}

fn snapshot(vm: &Vm, v: Value) -> OwnedVal {
    if v.is_undefined() {
        OwnedVal::Undefined
    } else if v.is_null() {
        OwnedVal::Null
    } else if let Some(b) = v.as_bool() {
        OwnedVal::Bool(b)
    } else if let Some(n) = v.as_number() {
        OwnedVal::NumBits(if n.is_nan() {
            f64::NAN.to_bits()
        } else {
            n.to_bits()
        })
    } else if let Some(sid) = v.as_str_id() {
        OwnedVal::Str(vm.heap.strings[sid as usize].as_str().to_string())
    } else if v.is_bigint() {
        OwnedVal::BigInt(vm.val_to_rust_string(v))
    } else {
        OwnedVal::Other(vm.val_to_rust_string(v))
    }
}

fn make_vm(tier: Tier) -> Vm {
    let mut vm = Vm::new();
    match tier {
        Tier::Interpreter => vm.jit_enabled = false,
        Tier::Baseline | Tier::Loop | Tier::Turbo => {
            vm.set_jit_backend(Box::new(Pinned::new(tier)));
        }
        Tier::Apex => vm.set_jit_backend(Box::new(ApexBackend::new())),
    }
    vm
}

fn eval_tier(tier: Tier, src: &str) -> OwnedVal {
    let mut vm = make_vm(tier);
    match vm.eval(src) {
        Ok(v) => snapshot(&vm, v),
        Err(e) => OwnedVal::Threw(format!("{e}")),
    }
}

/// Run `src` on all 5 tiers, verifying concrete expectations on the `Interpreter` oracle and
/// asserting exact bit-for-bit parity for `Baseline`, `Loop`, `Turbo`, and `Apex`.
fn assert_five_tiers(label: &str, src: &str, check: impl FnOnce(&OwnedVal)) {
    let expected = eval_tier(Tier::Interpreter, src);
    check(&expected);
    for &tier in &TIERS[1..] {
        let got = eval_tier(tier, src);
        assert_eq!(
            got, expected,
            "[{label}] tier {tier:?} diverged from Interpreter!\n  got:  {got:?}\n  want: {expected:?}"
        );
    }
}

fn assert_five_tiers_str(label: &str, src: &str, check: impl FnOnce(&str)) {
    assert_five_tiers(label, src, |v| match v {
        OwnedVal::Str(s) => check(s),
        other => panic!("[{label}] expected OwnedVal::Str from Interpreter, got {other:?}"),
    });
}

fn assert_five_tiers_exact_num(label: &str, src: &str, expected_num: f64) {
    let want_bits = if expected_num.is_nan() {
        f64::NAN.to_bits()
    } else {
        expected_num.to_bits()
    };
    assert_five_tiers(label, src, |v| {
        assert_eq!(
            v,
            &OwnedVal::NumBits(want_bits),
            "[{label}] expected exact f64 {expected_num:?} (bits=0x{want_bits:016x}), got {v:?}"
        );
    });
}

fn assert_five_tiers_throws(label: &str, src: &str, expected_substr: &str) {
    assert_five_tiers(label, src, |v| match v {
        OwnedVal::Threw(msg) => {
            assert!(
                msg.contains(expected_substr),
                "[{label}] expected thrown message containing `{expected_substr}`, got `{msg}`"
            );
        }
        other => panic!("[{label}] expected uncaught exception, got {other:?}"),
    });
}

// ============================================================================
// SECTION A (20 tests): CSE & Shape / Prototype Invalidation Traps
// ============================================================================

#[test]
fn sec_a_01_cse_4_inline_props_shape_transition_at_800() {
    let src = r#"
        function read4(o) {
            const a = o.p0 + o.p1;
            const b = o.p2 + o.p3;
            const c = o.p0 + o.p2;
            const d = o.p1 + o.p3;
            return a + b + c + d;
        }
        const obj = { p0: 1, p1: 2, p2: 3, p3: 4 };
        let sum = 0;
        let before = 0;
        let after = 0;
        for (let i = 0; i < 1200; i++) {
            if (i === 799) before = read4(obj);
            if (i === 800) {
                obj.extra = 77;
                obj.p2 = 30;
                obj.p3 = 40;
            }
            const r = read4(obj);
            if (i === 800) after = r;
            sum += r;
        }
        before + "|" + after + "|" + obj.extra + "|" + sum;
    "#;
    assert_five_tiers_str("sec_a_01", src, |s| {
        assert_eq!(s, "20|146|77|74400");
    });
}

#[test]
fn sec_a_02_cse_8_inline_props_delete_mid_at_800() {
    let src = r#"
        function read8(o) {
            const s1 = o.p0 + o.p1 + o.p2 + o.p3;
            const m1 = o.p4 === undefined ? -100 : o.p4;
            const s2 = o.p5 + o.p6 + o.p7;
            const m2 = o.p4 === undefined ? -200 : o.p4;
            return s1 + s2 + m1 + m2;
        }
        const obj = { p0: 1, p1: 2, p2: 3, p3: 4, p4: 5, p5: 6, p6: 7, p7: 8 };
        let sum = 0;
        let at799 = 0;
        let at800 = 0;
        for (let i = 0; i < 1200; i++) {
            if (i === 800) {
                delete obj.p4;
            }
            const r = read8(obj);
            if (i === 799) at799 = r;
            if (i === 800) at800 = r;
            sum += r;
        }
        at799 + "|" + at800 + "|" + ("p4" in obj) + "|" + sum;
    "#;
    assert_five_tiers_str("sec_a_02", src, |s| {
        // Pre-800: s1=10, s2=21, m1=5, m2=5 => 41; Post-800: 10+21-100-200 = -269
        assert_eq!(s, "41|-269|false|-74800");
    });
}

#[test]
fn sec_a_03_cse_12_props_delete_and_readd_different_order() {
    let src = r#"
        function read12(o) {
            const first = o.p0 + o.p3 + o.p7 + o.p10 + o.p11;
            const mid = o.p1 + o.p2 + o.p4 + o.p5 + o.p6 + o.p8 + o.p9;
            const second = o.p3 * 2 + o.p7 * 3 + o.p10 * 5;
            return first + mid + second;
        }
        const obj = {
            p0: 1, p1: 2, p2: 3, p3: 4, p4: 5, p5: 6,
            p6: 7, p7: 8, p8: 9, p9: 10, p10: 11, p11: 12,
        };
        let sum = 0;
        let snapBefore = 0;
        let snapAfter = 0;
        for (let i = 0; i < 1200; i++) {
            if (i === 800) {
                delete obj.p3;
                delete obj.p7;
                delete obj.p10;
                obj.p10 = 110;
                obj.p3 = 40;
                obj.p7 = 80;
            }
            const r = read12(obj);
            if (i === 799) snapBefore = r;
            if (i === 800) snapAfter = r;
            sum += r;
        }
        snapBefore + "|" + snapAfter + "|" + Object.keys(obj).slice(-3).join(",") + "|" + sum;
    "#;
    assert_five_tiers_str("sec_a_03", src, |s| {
        assert!(s.contains("|p10,p3,p7|"));
        assert!(s.starts_with("165|1155|"));
    });
}

#[test]
fn sec_a_04_cse_36_overflow_props_shape_transition_and_delete() {
    let src = r#"
        function make36() {
            const o = {};
            for (let k = 0; k < 36; k++) o["f" + k] = k + 1;
            return o;
        }
        function read36(o, flag) {
            let acc = o.f0 + o.f7 + o.f15 + o.f24 + o.f35;
            if (flag) {
                acc += o.f18 === undefined ? -500 : o.f18;
                acc += o.f35 + o.f24;
            } else {
                acc += o.f1 + o.f12 + o.f30;
            }
            acc += o.f0 + o.f35;
            return acc;
        }
        const obj = make36();
        let sum = 0;
        let b799 = 0;
        let a800 = 0;
        for (let i = 0; i < 1200; i++) {
            if (i === 800) {
                obj.f36 = 999;
                delete obj.f18;
                obj.f35 = 100;
                obj.f0 = 50;
            }
            const r = read36(obj, (i & 1) === 0);
            if (i === 799) b799 = r;
            if (i === 800) a800 = r;
            sum += r;
        }
        b799 + "|" + a800 + "|" + ("f18" in obj) + "|" + obj.f36 + "|" + sum;
    "#;
    assert_five_tiers_str("sec_a_04", src, |s| {
        assert!(s.contains("|false|999|"));
        assert_ne!(s.split('|').next().unwrap(), s.split('|').nth(1).unwrap());
    });
}

#[test]
fn sec_a_05_cse_70_overflow_props_bulk_readd_order_flip() {
    let src = r#"
        function make70() {
            const o = {};
            for (let k = 0; k < 70; k++) o["k" + k] = k * 2 + 1;
            return o;
        }
        function read70(o) {
            const a = o.k0 + o.k3 + o.k25 + o.k48 + o.k60 + o.k69;
            const b = o.k25 * 2 + o.k48 * 3 + o.k60 * 4 + o.k69;
            const c = o.k10 + o.k33 + o.k55 + o.k68;
            return a + b + c;
        }
        const obj = make70();
        let sum = 0;
        let before = 0;
        let after = 0;
        for (let i = 0; i < 1200; i++) {
            if (i === 800) {
                delete obj.k25;
                delete obj.k48;
                delete obj.k60;
                obj.k60 = 1000;
                obj.k25 = 2000;
                obj.k48 = 3000;
                obj.k70 = 7000;
            }
            const r = read70(obj);
            if (i === 799) before = r;
            if (i === 800) after = r;
            sum += r;
        }
        before + "|" + after + "|" + obj.k70 + "|" + sum;
    "#;
    assert_five_tiers_str("sec_a_05", src, |s| {
        let parts: Vec<&str> = s.split('|').collect();
        assert_eq!(parts.len(), 4);
        assert_eq!(parts[2], "7000");
        assert_ne!(parts[0], parts[1]);
    });
}

#[test]
fn sec_a_06_define_property_data_to_getter_mid_loop_iter_700() {
    let src = r#"
        function readTwice(o) {
            const a = o.val;
            const b = o.val;
            return a + b * 2;
        }
        const obj = { val: 5 };
        let getterCalls = 0;
        let sum = 0;
        let at699 = 0;
        let at700 = 0;
        for (let i = 0; i < 1200; i++) {
            if (i === 700) {
                Object.defineProperty(obj, "val", {
                    get() {
                        getterCalls++;
                        return 10 + getterCalls;
                    },
                    configurable: true,
                    enumerable: true,
                });
            }
            const r = readTwice(obj);
            if (i === 699) at699 = r;
            if (i === 700) at700 = r;
            sum += r;
        }
        // At iter 700: first read returns 11, second returns 12 => 11 + 24 = 35.
        // 500 post-700 iters * 2 reads = 1000 getter calls!
        at699 + "|" + at700 + "|" + getterCalls + "|" + sum;
    "#;
    assert_five_tiers_str("sec_a_06", src, |s| {
        assert!(s.starts_with("15|35|1000|"), "unexpected: {s}");
    });
}

#[test]
fn sec_a_07_define_property_data_to_setter_mid_loop_iter_700() {
    let src = r#"
        function writeAndRead(o, v) {
            o.x = v;
            const first = o.x;
            o.x = v + 1;
            const second = o.x;
            return first + second;
        }
        const obj = { x: 0 };
        let backing = 0;
        let setterHits = 0;
        let sum = 0;
        let at699 = 0;
        let at700 = 0;
        for (let i = 0; i < 1200; i++) {
            if (i === 700) {
                Object.defineProperty(obj, "x", {
                    get() { return backing; },
                    set(v) { setterHits++; backing = v * 3; },
                    configurable: true,
                    enumerable: true,
                });
            }
            const r = writeAndRead(obj, i);
            if (i === 699) at699 = r;
            if (i === 700) at700 = r;
            sum += r;
        }
        at699 + "|" + at700 + "|" + setterHits + "|" + sum;
    "#;
    assert_five_tiers_str("sec_a_07", src, |s| {
        // iter 699: 699 + 700 = 1399; iter 700: 2100 + 2103 = 4203; 500 * 2 = 1000 setter hits
        assert!(s.starts_with("1399|4203|1000|"), "unexpected: {s}");
    });
}

#[test]
fn sec_a_08_proto_chain_3_levels_mutate_proto_x_mid_loop() {
    let src = r#"
        const grand = { x: 10, y: 20 };
        const mid = Object.create(grand);
        mid.z = 30;
        const leaf = Object.create(mid);
        leaf.w = 1;
        function readChain(o) {
            return o.x + o.y + o.z + o.w + o.x;
        }
        let sum = 0;
        let at699 = 0;
        let at700 = 0;
        let at950 = 0;
        for (let i = 0; i < 1200; i++) {
            if (i === 700) {
                mid.x = 99;
            }
            if (i === 950) {
                grand.y = 500;
            }
            const r = readChain(leaf);
            if (i === 699) at699 = r;
            if (i === 700) at700 = r;
            if (i === 950) at950 = r;
            sum += r;
        }
        at699 + "|" + at700 + "|" + at950 + "|" + sum;
    "#;
    assert_five_tiers_str("sec_a_08", src, |s| {
        // 699: 10+20+30+1+10=71; 700: 99+20+30+1+99=249; 950: 99+500+30+1+99=729
        assert!(s.starts_with("71|249|729|"), "unexpected: {s}");
    });
}

#[test]
fn sec_a_09_proto_chain_3_levels_delete_proto_x_mid_loop() {
    let src = r#"
        const grand = { x: 11 };
        const mid = Object.create(grand);
        mid.x = 22;
        const leaf = Object.create(mid);
        leaf.k = 3;
        function readDeletedChain(o) {
            const a = o.x;
            const b = o.x;
            return (a === undefined ? -7 : a) + (b === undefined ? -9 : b) + o.k;
        }
        let sum = 0;
        let p699 = 0;
        let p700 = 0;
        let p950 = 0;
        for (let i = 0; i < 1200; i++) {
            if (i === 700) delete mid.x;
            if (i === 950) delete grand.x;
            const r = readDeletedChain(leaf);
            if (i === 699) p699 = r;
            if (i === 700) p700 = r;
            if (i === 950) p950 = r;
            sum += r;
        }
        p699 + "|" + p700 + "|" + p950 + "|" + sum;
    "#;
    assert_five_tiers_str("sec_a_09", src, |s| {
        // 699: 22+22+3=47; 700: 11+11+3=25; 950: -7-9+3=-13
        assert!(s.starts_with("47|25|-13|"), "unexpected: {s}");
    });
}

#[test]
fn sec_a_10_proto_chain_3_levels_define_getter_on_proto_mid_loop() {
    let src = r#"
        const grand = { k: 4 };
        const mid = Object.create(grand);
        const leaf = Object.create(mid);
        leaf.tag = 2;
        function readInherited(o) {
            return o.k + o.k + o.tag;
        }
        let hits = 0;
        let sum = 0;
        let before = 0;
        let after = 0;
        for (let i = 0; i < 1200; i++) {
            if (i === 700) {
                Object.defineProperty(grand, "k", {
                    get() {
                        hits++;
                        return hits * 7;
                    },
                    configurable: true,
                });
            }
            const r = readInherited(leaf);
            if (i === 699) before = r;
            if (i === 700) after = r;
            sum += r;
        }
        before + "|" + after + "|" + hits + "|" + sum;
    "#;
    assert_five_tiers_str("sec_a_10", src, |s| {
        // 699: 4+4+2=10; 700: 7+14+2=23; 500*2=1000 hits
        assert!(s.starts_with("10|23|1000|"), "unexpected: {s}");
    });
}

#[test]
fn sec_a_11_set_prototype_of_mid_loop_hot_chain() {
    let src = r#"
        const protoA = { b: 10, c: 20 };
        let bGetterCalls = 0;
        const protoB = {
            get b() { bGetterCalls++; return 100 + bGetterCalls; },
            c: 200,
        };
        const obj = Object.create(protoA);
        obj.a = 5;
        function readAll(o) {
            const vb = o.b === undefined ? -1 : o.b;
            const vc = o.c === undefined ? -2 : o.c;
            return o.a + vb + vc;
        }
        let sum = 0;
        let s699 = 0;
        let s700 = 0;
        let s950 = 0;
        for (let i = 0; i < 1200; i++) {
            if (i === 700) Object.setPrototypeOf(obj, protoB);
            if (i === 950) Object.setPrototypeOf(obj, null);
            const r = readAll(obj);
            if (i === 699) s699 = r;
            if (i === 700) s700 = r;
            if (i === 950) s950 = r;
            sum += r;
        }
        s699 + "|" + s700 + "|" + s950 + "|" + bGetterCalls + "|" + sum;
    "#;
    assert_five_tiers_str("sec_a_11", src, |s| {
        // 699: 5+10+20=35; 700: ternary evaluates `o.b` twice (101 then 102) => 5+102+200=307; 250*2=500 calls
        assert!(s.starts_with("35|307|2|500|"), "unexpected: {s}");
    });
}

#[test]
fn sec_a_12_array_prototype_numeric_setter_getter_with_holes_getelem_setelem() {
    let src = r#"
        function rwLoop(arr, n) {
            let sum = 0;
            for (let i = 0; i < n; i++) {
                const cur = arr[i];
                sum += (cur === undefined ? -5 : cur);
                arr[i] = i * 3 + 1;
            }
            return sum;
        }
        // Warm up on dense arrays without Array.prototype numeric accessors.
        let warm = 0;
        for (let it = 0; it < 700; it++) {
            const d = [0, 1, 2, 3, 4, 5, 6, 7];
            warm += rwLoop(d, 8);
        }
        let getHits = 0;
        let setHits = 0;
        let setVals = [];
        try {
            Object.defineProperty(Array.prototype, "3", {
                get() { getHits++; return 777; },
                set(v) { setHits++; setVals.push(v); },
                configurable: true,
            });
            const holey = new Array(8);
            for (let i = 0; i < 8; i++) {
                if (i !== 3) holey[i] = i + 10;
            }
            const res1 = rwLoop(holey, 8);
            const hasOwn3After = Object.prototype.hasOwnProperty.call(holey, "3");
            const res2 = rwLoop(holey, 8);
            warm + "|" + res1 + "|" + res2 + "|" + getHits + "|" + setHits + "|" + setVals.join(",") + "|" + hasOwn3After;
        } finally {
            delete Array.prototype["3"];
        }
    "#;
    assert_five_tiers_str("sec_a_12", src, |s| {
        assert!(s.contains("|2|2|10,10|false"), "unexpected: {s}");
    });
}

#[test]
fn sec_a_13_array_prototype_numeric_setter_sieve_kernel_trap() {
    let src = r#"
        function markMultiples(flags, p, limit) {
            for (let j = p * p; j < limit; j += p) {
                flags[j] = 1;
            }
        }
        // Warm up SieveKernel pattern on 700 clean dense arrays.
        for (let it = 0; it < 700; it++) {
            const f = new Array(32);
            for (let i = 0; i < 32; i++) f[i] = 0;
            markMultiples(f, 2, 32);
            markMultiples(f, 3, 32);
        }
        let trapped = [];
        try {
            Object.defineProperty(Array.prototype, "9", {
                get() { return 42; },
                set(v) { trapped.push(v); },
                configurable: true,
            });
            const holey = new Array(32);
            for (let i = 0; i < 32; i++) {
                if (i !== 9) holey[i] = 0;
            }
            markMultiples(holey, 3, 32);
            const own9 = Object.prototype.hasOwnProperty.call(holey, "9");
            trapped.join(",") + "|" + own9 + "|" + holey[9] + "|" + holey[12] + "|" + holey[15];
        } finally {
            delete Array.prototype["9"];
        }
    "#;
    assert_five_tiers_str("sec_a_13", src, |s| {
        assert_eq!(s, "1|false|42|1|1");
    });
}

#[test]
fn sec_a_14_object_freeze_mid_loop_sloppy_mode() {
    let src = r#"
        function bumpSloppy(o, i) {
            o.a = o.a + 1;
            o.b = i;
            return o.a + o.b;
        }
        const obj = { a: 0, b: 0 };
        let sum = 0;
        let at699 = 0;
        let at700 = 0;
        let at1199 = 0;
        for (let i = 0; i < 1200; i++) {
            if (i === 700) {
                Object.freeze(obj);
            }
            const r = bumpSloppy(obj, i);
            if (i === 699) at699 = r;
            if (i === 700) at700 = r;
            if (i === 1199) at1199 = r;
            sum += r;
        }
        // After iter 699: obj.a = 700, obj.b = 699 -> sum 1399.
        // Frozen before iter 700: writes silently ignored -> remains 700 + 699 = 1399 forever!
        at699 + "|" + at700 + "|" + at1199 + "|" + obj.a + "|" + obj.b + "|" + sum;
    "#;
    assert_five_tiers_str("sec_a_14", src, |s| {
        assert!(s.starts_with("1399|1399|1399|700|699|"), "unexpected: {s}");
    });
}

#[test]
fn sec_a_15_object_freeze_seal_prevent_extensions_strict_mode() {
    let src = r#"
        function writeExistingStrict(o, v) {
            "use strict";
            o.a = v;
            return o.a;
        }
        function addNewStrict(o, v) {
            "use strict";
            o.z = v;
            return o.z;
        }
        // Warm both strict functions for 700 iterations.
        for (let i = 0; i < 700; i++) {
            const tmp = { a: i };
            writeExistingStrict(tmp, i + 1);
            addNewStrict(tmp, i + 2);
        }
        const fObj = { a: 10 };
        Object.freeze(fObj);
        let freezeErr = "none";
        try { writeExistingStrict(fObj, 99); } catch (e) { freezeErr = e.name; }

        const sObj = { a: 20 };
        Object.seal(sObj);
        const sealUpdated = writeExistingStrict(sObj, 25);
        let sealAddErr = "none";
        try { addNewStrict(sObj, 99); } catch (e) { sealAddErr = e.name; }

        const pObj = { a: 30 };
        Object.preventExtensions(pObj);
        const prevUpdated = writeExistingStrict(pObj, 35);
        let prevAddErr = "none";
        try { addNewStrict(pObj, 99); } catch (e) { prevAddErr = e.name; }

        [
            freezeErr, fObj.a,
            sealUpdated, sObj.a, sealAddErr, ("z" in sObj),
            prevUpdated, pObj.a, prevAddErr, ("z" in pObj),
        ].join("|");
    "#;
    assert_five_tiers_str("sec_a_15", src, |s| {
        assert_eq!(s, "TypeError|10|25|25|TypeError|false|35|35|TypeError|false");
    });
}

#[test]
fn sec_a_16_inherited_readonly_prop_sloppy_and_strict() {
    let src = r#"
        function setRoSloppy(o, v) {
            o.ro = v;
            return o.ro;
        }
        function setRoStrict(o, v) {
            "use strict";
            o.ro = v;
            return o.ro;
        }
        const writableProto = { ro: 1 };
        for (let i = 0; i < 700; i++) {
            const c = Object.create(writableProto);
            setRoSloppy(c, i);
            const c2 = Object.create(writableProto);
            setRoStrict(c2, i);
        }
        const roProto = {};
        Object.defineProperty(roProto, "ro", {
            value: 42,
            writable: false,
            enumerable: true,
            configurable: true,
        });
        const childSloppy = Object.create(roProto);
        let sloppyRes = 0;
        for (let i = 0; i < 400; i++) {
            sloppyRes = setRoSloppy(childSloppy, 999 + i);
        }
        const hasOwnSloppy = Object.prototype.hasOwnProperty.call(childSloppy, "ro");

        const childStrict = Object.create(roProto);
        let strictErr = "none";
        try {
            setRoStrict(childStrict, 123);
        } catch (e) {
            strictErr = e.name;
        }
        const hasOwnStrict = Object.prototype.hasOwnProperty.call(childStrict, "ro");
        [sloppyRes, childSloppy.ro, hasOwnSloppy, strictErr, childStrict.ro, hasOwnStrict].join("|");
    "#;
    assert_five_tiers_str("sec_a_16", src, |s| {
        assert_eq!(s, "42|42|false|TypeError|42|false");
    });
}

#[test]
fn sec_a_17_cse_slot_aliasing_two_refs_same_object() {
    let src = r#"
        function makeBig(base) {
            const o = {};
            for (let k = 0; k < 22; k++) o["p" + k] = base + k;
            return o;
        }
        function aliasInlineAndOverflow(a, b, delta) {
            const x1 = a.p0;
            const y1 = a.p19;
            b.p0 = x1 + delta;
            b.p19 = y1 + delta * 2;
            const x2 = a.p0;
            const y2 = a.p19;
            return (x2 - x1) + (y2 - y1) * 10;
        }
        const o1 = makeBig(10);
        const o2 = makeBig(50);
        let distinctSum = 0;
        for (let i = 0; i < 700; i++) {
            distinctSum += aliasInlineAndOverflow(o1, o2, 3);
        }
        // Now alias `a === b`! CSE MUST NOT reuse `x1` / `y1` across `b.p0 = ...` / `b.p19 = ...`!
        const shared = makeBig(100);
        let aliasSum = 0;
        for (let i = 0; i < 500; i++) {
            aliasSum += aliasInlineAndOverflow(shared, shared, 3);
        }
        distinctSum + "|" + aliasSum + "|" + shared.p0 + "|" + shared.p19;
    "#;
    assert_five_tiers_str("sec_a_17", src, |s| {
        // distinct: x2-x1=0, y2-y1=0 => 0; aliased: 3 + 6*10 = 63 * 500 = 31500
        assert_eq!(s, "0|31500|1600|3119");
    });
}

#[test]
fn sec_a_18_cse_slot_invalidated_by_indirect_closure_and_param_mutation() {
    let src = r#"
        function makeObj() {
            const o = {};
            for (let k = 0; k < 24; k++) o["f" + k] = k + 1;
            return o;
        }
        const shared = makeObj();
        let active = false;
        function mutateViaClosure() {
            if (active) {
                shared.f0 += 10;
                shared.f20 += 100;
            }
        }
        function mutateViaParam(target) {
            if (active) {
                target.f0 += 1;
                target.f20 += 2;
            }
        }
        function hotReadAcrossCalls(o) {
            const a0 = o.f0;
            const a20 = o.f20;
            mutateViaClosure();
            const b0 = o.f0;
            const b20 = o.f20;
            mutateViaParam(o);
            const c0 = o.f0;
            const c20 = o.f20;
            return (b0 - a0) + (b20 - a20) + (c0 - b0) + (c20 - b20);
        }
        let sum = 0;
        let at699 = 0;
        let at700 = 0;
        for (let i = 0; i < 1200; i++) {
            if (i === 700) active = true;
            const r = hotReadAcrossCalls(shared);
            if (i === 699) at699 = r;
            if (i === 700) at700 = r;
            sum += r;
        }
        at699 + "|" + at700 + "|" + sum + "|" + shared.f0 + "|" + shared.f20;
    "#;
    assert_five_tiers_str("sec_a_18", src, |s| {
        // active delta per iter: 10 + 100 + 1 + 2 = 113; 500 * 113 = 56500
        assert_eq!(s, "0|113|56500|5501|51021");
    });
}

#[test]
fn sec_a_19_cse_computed_key_invalidates_named_prop_cache() {
    let src = r#"
        function computedWriteTrap(o, key, v) {
            const before = o.x;
            o[key] = v;
            const after = o.x;
            return before * 3 + after;
        }
        const obj = { x: 10, y: 20 };
        let sum = 0;
        let at699 = 0;
        let at700 = 0;
        let at900 = 0;
        for (let i = 0; i < 1200; i++) {
            const k = i < 700 ? "y" : (i < 900 ? "x" : ("x" + ""));
            const r = computedWriteTrap(obj, k, i);
            if (i === 699) at699 = r;
            if (i === 700) at700 = r;
            if (i === 900) at900 = r;
            sum += r;
        }
        at699 + "|" + at700 + "|" + at900 + "|" + obj.x + "|" + sum;
    "#;
    assert_five_tiers_str("sec_a_19", src, |s| {
        // 699: 10*3+10=40; 700: 10*3+700=730; 900: 899*3+900=3597; final x=1199
        assert!(s.starts_with("40|730|3597|1199|"), "unexpected: {s}");
    });
}

#[test]
fn sec_a_20_proxy_replaces_plain_object_in_monomorphic_hot_fn_iter_700() {
    let src = r#"
        function hotMono(o, i) {
            const present = ("a" in o) ? 1 : 0;
            const v = o.a + o.b * 2 + present;
            o.c = i;
            return v + o.c;
        }
        const plain = { a: 3, b: 4, c: 0 };
        let getCount = 0;
        let setCount = 0;
        let hasCount = 0;
        const target = { a: 3, b: 4, c: 0 };
        const proxy = new Proxy(target, {
            get(t, prop, recv) {
                getCount++;
                if (prop === "a") return t.a + 100;
                return Reflect.get(t, prop, recv);
            },
            set(t, prop, val, recv) {
                setCount++;
                return Reflect.set(t, prop, val * 2, recv);
            },
            has(t, prop) {
                hasCount++;
                return prop === "a";
            },
        });
        let cur = plain;
        let sum = 0;
        let at699 = 0;
        let at700 = 0;
        for (let i = 0; i < 1200; i++) {
            if (i === 700) cur = proxy;
            const r = hotMono(cur, i);
            if (i === 699) at699 = r;
            if (i === 700) at700 = r;
            sum += r;
        }
        // 699: (3 + 8 + 1) + 699 = 711
        // 700: (103 + 8 + 1) + 1400 = 1512
        // 500 proxy iters -> getCount=1500 (a,b,c), setCount=500, hasCount=500
        [at699, at700, getCount, setCount, hasCount, target.c, sum].join("|");
    "#;
    assert_five_tiers_str("sec_a_20", src, |s| {
        assert!(s.starts_with("711|1512|1500|500|500|2398|"), "unexpected: {s}");
    });
}

// ============================================================================
// SECTION B (20 tests): Re-entrancy & Side-Effect Traps in Hot Loops
// ============================================================================

#[test]
fn sec_b_01_uint8array_hot_loop_getter_ab_transfer_iter_500() {
    let src = r#"
        function scanU8(u8, trigger, n) {
            let sum = 0;
            for (let i = 0; i < n; i++) {
                const v = u8[i];
                const t = trigger.k;
                sum += (v === undefined ? -1 : v) + t;
                u8[i] = ((v === undefined ? 0 : v) + 3) & 255;
            }
            return sum;
        }
        const warmU8 = new Uint8Array(64);
        for (let i = 0; i < 64; i++) warmU8[i] = i;
        const plain = { k: 1 };
        let warmSum = 0;
        for (let it = 0; it < 600; it++) {
            warmSum += scanU8(warmU8, plain, 32);
        }

        const ab = new ArrayBuffer(600);
        const u8 = new Uint8Array(ab);
        for (let i = 0; i < 600; i++) u8[i] = (i * 7 + 5) & 255;
        let hits = 0;
        let transferred = null;
        const evil = {};
        Object.defineProperty(evil, "k", {
            get() {
                hits++;
                if (hits === 500) {
                    transferred = ab.transfer();
                }
                return 2;
            },
        });
        const res = scanU8(u8, evil, 600);
        const moved = new Uint8Array(transferred);
        [res, u8.length, ab.detached, hits, moved[0], moved[498], moved[499], moved[500], warmSum & 1023].join("|");
    "#;
    assert_five_tiers_str("sec_b_01", src, |s| {
        assert!(s.contains("|0|true|600|"), "unexpected: {s}");
    });
}

#[test]
fn sec_b_02_int32array_hot_loop_valueof_ab_transfer_iter_500() {
    let src = r#"
        function scanI32(i32, bump, n) {
            let acc = 0;
            for (let i = 0; i < n; i++) {
                const v = i32[i];
                const delta = 1 + bump;
                acc = (acc + (v === undefined ? -11 : v) + delta) | 0;
                i32[i] = ((v === undefined ? 0 : v) + 5) | 0;
            }
            return acc;
        }
        const warmI32 = new Int32Array(64);
        for (let i = 0; i < 64; i++) warmI32[i] = i * 10;
        for (let it = 0; it < 600; it++) {
            scanI32(warmI32, 3, 32);
        }

        const ab = new ArrayBuffer(600 * 4);
        const i32 = new Int32Array(ab);
        for (let i = 0; i < 600; i++) i32[i] = i * 10 - 1000;
        let hits = 0;
        let transferred = null;
        const evilBump = {
            valueOf() {
                hits++;
                if (hits === 500) {
                    transferred = ab.transfer();
                }
                return 6;
            },
        };
        const res = scanI32(i32, evilBump, 600);
        const moved = new Int32Array(transferred);
        [res, i32.length, ab.detached, hits, moved[0], moved[498], moved[499], moved[500]].join("|");
    "#;
    assert_five_tiers_str("sec_b_02", src, |s| {
        assert!(s.contains("|0|true|600|-995|"), "unexpected: {s}");
    });
}

#[test]
fn sec_b_03_float64array_hot_loop_getter_ab_transfer_and_gc() {
    let src = r#"
        function scanF64(f64, scale, n) {
            let sum = 0.0;
            let undefCount = 0;
            for (let i = 0; i < n; i++) {
                const v = f64[i];
                const k = scale.k;
                if (v === undefined) {
                    undefCount++;
                } else {
                    sum += v * k;
                }
                f64[i] = (v === undefined ? 0.0 : v) + 0.5;
            }
            return sum + "|" + undefCount;
        }
        const warmF64 = new Float64Array(64);
        for (let i = 0; i < 64; i++) warmF64[i] = i * 0.25;
        const plain = { k: 2.0 };
        for (let it = 0; it < 600; it++) {
            scanF64(warmF64, plain, 32);
        }

        const ab = new ArrayBuffer(600 * 8);
        const f64 = new Float64Array(ab);
        for (let i = 0; i < 600; i++) f64[i] = i * 0.5;
        let hits = 0;
        let transferred = null;
        const evil = {};
        Object.defineProperty(evil, "k", {
            get() {
                hits++;
                if (hits === 500) {
                    transferred = ab.transfer();
                    const trash = [];
                    for (let j = 0; j < 1200; j++) trash.push({ j, s: "f64_gc_" + j });
                }
                return 2.0;
            },
        });
        const out = scanF64(f64, evil, 600);
        const moved = new Float64Array(transferred);
        out + "|" + f64.length + "|" + ab.detached + "|" + moved[0] + "|" + moved[498] + "|" + moved[499];
    "#;
    assert_five_tiers_str("sec_b_03", src, |s| {
        // Detach happens on iter 499 AFTER reading f64[499], so iters 500..599 (100 iters) see undefined.
        assert!(s.contains("|100|0|true|0.5|"), "unexpected: {s}");
    });
}

#[test]
fn sec_b_04_bigint64array_hot_loop_getter_ab_transfer_iter_500() {
    let src = r#"
        function scanBi64(bi64, trigger, n) {
            let sum = 0n;
            let undefs = 0;
            for (let i = 0; i < n; i++) {
                const v = bi64[i];
                const step = trigger.step;
                if (v === undefined) {
                    undefs++;
                } else {
                    sum += v + step;
                }
                bi64[i] = (v === undefined ? 0n : v + 1n);
            }
            return sum.toString() + "|" + undefs;
        }
        const warmBi = new BigInt64Array(32);
        for (let i = 0; i < 32; i++) warmBi[i] = BigInt(i);
        const plain = { step: 2n };
        for (let it = 0; it < 600; it++) {
            scanBi64(warmBi, plain, 16);
        }

        const ab = new ArrayBuffer(600 * 8);
        const bi64 = new BigInt64Array(ab);
        for (let i = 0; i < 600; i++) bi64[i] = BigInt(i) * 1000000000n;
        let hits = 0;
        let transferred = null;
        const evil = {};
        Object.defineProperty(evil, "step", {
            get() {
                hits++;
                if (hits === 500) {
                    transferred = ab.transfer();
                }
                return 3n;
            },
        });
        const out = scanBi64(bi64, evil, 600);
        const moved = new BigInt64Array(transferred);
        out + "|" + bi64.length + "|" + ab.detached + "|" + moved[0].toString() + "|" + moved[499].toString();
    "#;
    assert_five_tiers_str("sec_b_04", src, |s| {
        assert!(s.contains("|100|0|true|1|499000000000"), "unexpected: {s}");
    });
}

#[test]
fn sec_b_05_dense_array_valueof_length_zero_mid_loop() {
    let src = r#"
        function scanArrShrink(arr, bump, n) {
            let sum = 0;
            let undefs = 0;
            for (let i = 0; i < n; i++) {
                const a = arr[i];
                const d = 1 + bump;
                if (a === undefined) {
                    undefs++;
                    sum += d;
                } else {
                    sum += a + d;
                }
                arr[i] = i + 100;
            }
            return sum + "|" + undefs + "|" + arr.length + "|" + arr[0] + "|" + arr[500];
        }
        const warm = [];
        for (let i = 0; i < 64; i++) warm.push(i);
        for (let it = 0; it < 600; it++) {
            scanArrShrink(warm, 2, 32);
        }

        const arr = [];
        for (let i = 0; i < 600; i++) arr.push(i + 1);
        let hits = 0;
        const evil = {
            valueOf() {
                hits++;
                if (hits === 500) {
                    arr.length = 0;
                }
                return 3;
            },
        };
        const out = scanArrShrink(arr, evil, 600);
        out + "|" + (0 in arr) + "|" + (499 in arr) + "|" + hits;
    "#;
    assert_five_tiers_str("sec_b_05", src, |s| {
        // At iter 499: arr[499] read BEFORE valueOf() clears arr.length = 0; then arr[499] = 599 sets length=500.
        // Indices 0..498 are holes (0 in arr === false), indices 500..599 read undefined (100 undefs)!
        assert!(s.contains("|100|600|undefined|600|false|true|600"), "unexpected: {s}");
    });
}

#[test]
fn sec_b_06_dense_array_getter_splice_mid_loop() {
    let src = r#"
        function scanArrSplice(arr, ctx, n) {
            let sum = 0;
            let undefs = 0;
            for (let i = 0; i < n; i++) {
                const v = arr[i];
                const s = ctx.step;
                if (v === undefined) {
                    undefs++;
                } else {
                    sum += v + s;
                }
            }
            return sum + "|" + undefs + "|" + arr.length + "|" + arr[10] + "|" + arr[11];
        }
        const warm = [];
        for (let i = 0; i < 64; i++) warm.push(i);
        const plain = { step: 1 };
        for (let it = 0; it < 600; it++) {
            scanArrSplice(warm, plain, 32);
        }

        const arr = [];
        for (let i = 0; i < 600; i++) arr.push(i * 2);
        let hits = 0;
        const evil = {};
        Object.defineProperty(evil, "step", {
            get() {
                hits++;
                if (hits === 500) {
                    arr.splice(10, 400, 999, 888);
                }
                return 1;
            },
        });
        scanArrSplice(arr, evil, 600);
    "#;
    assert_five_tiers_str("sec_b_06", src, |s| {
        // After splice: length = 600 - 400 + 2 = 202; iters 500..599 all out-of-bounds => 100 undefs!
        assert!(s.ends_with("|100|202|999|888"), "unexpected: {s}");
    });
}

#[test]
fn sec_b_07_dense_array_valueof_pop_and_push_realloc_mid_loop() {
    let src = r#"
        function scanRealloc(arr, bump, n) {
            let sum = 0;
            for (let i = 0; i < n; i++) {
                const v = arr[i];
                const b = 0 + bump;
                sum += (v === undefined ? -3 : v) + b;
                arr[i] = (v === undefined ? 0 : v) + 1;
            }
            return sum + "|" + arr.length + "|" + arr[500] + "|" + arr[1999];
        }
        const warm = [];
        for (let i = 0; i < 64; i++) warm.push(i);
        for (let it = 0; it < 600; it++) {
            scanRealloc(warm, 1, 32);
        }

        const arr = [];
        for (let i = 0; i < 600; i++) arr.push(i);
        let hits = 0;
        const evil = {
            valueOf() {
                hits++;
                if (hits === 500) {
                    for (let k = 0; k < 100; k++) arr.pop();
                    for (let k = 0; k < 2000; k++) arr.push(5000 + k);
                }
                return 2;
            },
        };
        scanRealloc(arr, evil, 600);
    "#;
    assert_five_tiers_str("sec_b_07", src, |s| {
        // At iter 499: pop 100 -> len 500, push 2000 -> len 2500. arr[500] was 5000, incremented to 5001!
        assert!(s.contains("|2500|5001|"), "unexpected: {s}");
    });
}

#[test]
fn sec_b_08_dense_array_becomes_sparse_delete_mid_loop() {
    let src = r#"
        function scanToSparse(arr, trigger, n) {
            let sum = 0;
            let holes = 0;
            for (let i = 0; i < n; i++) {
                const v = arr[i];
                const t = trigger.x;
                if (v === undefined) {
                    holes++;
                } else {
                    sum += v + t;
                }
            }
            return sum + "|" + holes;
        }
        const warm = [];
        for (let i = 0; i < 64; i++) warm.push(i + 1);
        const plain = { x: 1 };
        for (let it = 0; it < 600; it++) {
            scanToSparse(warm, plain, 32);
        }

        const arr = [];
        for (let i = 0; i < 600; i++) arr.push(i + 1);
        let hits = 0;
        const evil = {};
        Object.defineProperty(evil, "x", {
            get() {
                hits++;
                if (hits === 500) {
                    for (let k = 500; k < 600; k += 2) {
                        delete arr[k];
                    }
                }
                return 1;
            },
        });
        const out = scanToSparse(arr, evil, 600);
        out + "|" + (500 in arr) + "|" + (501 in arr) + "|" + (598 in arr) + "|" + arr.length;
    "#;
    assert_five_tiers_str("sec_b_08", src, |s| {
        assert!(s.ends_with("|50|false|true|false|600"), "unexpected: {s}");
    });
}

#[test]
fn sec_b_09_symbol_to_primitive_add_sub_lt_eq_mutates_locals() {
    let src = r#"
        function makeKernel() {
            let captured = 10;
            const state = { v: 1 };
            function run(x, n) {
                let sum = 0;
                for (let i = 0; i < n; i++) {
                    const a = x + 1;
                    const b = x - 2;
                    const c = (x < 100) ? 3 : 7;
                    const d = (x == 42) ? 1000 : 0;
                    sum += a + b + c + d + captured + state.v;
                }
                return sum;
            }
            return {
                run,
                mutate(delta) {
                    captured += delta;
                    state.v += 1;
                },
                read() {
                    return captured + "|" + state.v;
                },
            };
        }
        const k = makeKernel();
        let warm = 0;
        for (let it = 0; it < 600; it++) {
            warm += k.run(5, 4);
        }
        const hints = [];
        let calls = 0;
        const prim = {
            [Symbol.toPrimitive](hint) {
                calls++;
                if (hints.length < 8) hints.push(hint);
                k.mutate(1);
                if (hint === "number") return 42;
                if (hint === "default") return 42;
                return "42";
            },
        };
        const res = k.run(prim, 5);
        [warm, res, calls, hints.join(","), k.read()].join("|");
    "#;
    assert_five_tiers_str("sec_b_09", src, |s| {
        // 5 iterations * 4 ops (+, -, <, ==) = 20 toPrimitive calls; hints: default,number,number,default
        assert!(s.contains("|20|default,number,number,default,default,number,number,default|"), "unexpected: {s}");
    });
}

#[test]
fn sec_b_10_symbol_to_primitive_template_literal_and_computed_prop() {
    let src = r#"
        function formatAndRead(obj, key, n) {
            let last = "";
            let sum = 0;
            for (let i = 0; i < n; i++) {
                const val = obj[key];
                last = `${key}:${val}`;
                sum += val;
            }
            return last + "|" + sum;
        }
        const warmObj = { a: 10, b: 20 };
        for (let it = 0; it < 600; it++) {
            formatAndRead(warmObj, (it & 1) === 0 ? "a" : "b", 4);
        }
        const target = { a: 10, b: 100 };
        let step = 0;
        let hints = [];
        const evilKey = {
            [Symbol.toPrimitive](hint) {
                step++;
                if (hints.length < 6) hints.push(hint);
                target.a += 1;
                target.b += 2;
                return (step & 1) === 1 ? "a" : "b";
            },
        };
        const out = formatAndRead(target, evilKey, 10);
        out + "|" + step + "|" + hints.join(",") + "|" + target.a + "|" + target.b;
    "#;
    assert_five_tiers_str("sec_b_10", src, |s| {
        assert!(s.contains("|20|string,string,string,string,string,string|30|140"), "unexpected: {s}");
    });
}

#[test]
fn sec_b_11_getter_4000_object_alloc_gc_churn_mid_loop() {
    let src = r#"
        function gcStressLoop(hook, seedObj, seedArr, n) {
            let sum = 0;
            let liveStr = "keep_" + seedObj.id;
            for (let i = 0; i < n; i++) {
                const tmp = { k: i, tag: "s" + (i & 7) };
                const tick = hook.tick;
                sum += tick + seedObj.val + seedArr[i & 15] + tmp.k;
                if (i === n - 1) {
                    liveStr = liveStr + ":" + tmp.tag;
                }
            }
            return sum + "|" + liveStr + "|" + seedObj.val + "|" + seedArr[7];
        }
        const sObj = { id: 42, val: 9 };
        const sArr = [];
        for (let i = 0; i < 16; i++) sArr.push(i * 3);
        const plain = { tick: 1 };
        for (let it = 0; it < 700; it++) {
            gcStressLoop(plain, sObj, sArr, 16);
        }
        let hits = 0;
        const gcHook = {};
        Object.defineProperty(gcHook, "tick", {
            get() {
                hits++;
                if (hits === 100 || hits === 300) {
                    // Allocate 4,000 objects to force Minor/Major GC mid-loop!
                    const junk = [];
                    for (let j = 0; j < 4000; j++) {
                        junk.push({ id: j, s: "gc_obj_" + j, pair: [j, j + 1] });
                    }
                    return junk.length;
                }
                return 1;
            },
        });
        gcStressLoop(gcHook, sObj, sArr, 400) + "|" + hits;
    "#;
    assert_five_tiers_str("sec_b_11", src, |s| {
        assert!(s.contains("|keep_42:s7|9|21|400"), "unexpected: {s}");
    });
}

#[test]
fn sec_b_12_setter_4000_string_and_array_gc_churn_mid_loop() {
    let src = r#"
        function writeWithLiveStrings(sink, n) {
            const prefix = "prefix_alive_" + n;
            const liveArr = [11, 22, 33, 44];
            let acc = 0;
            for (let i = 0; i < n; i++) {
                const cur = (i * 5 + liveArr[i & 3]) | 0;
                sink.v = cur;
                acc = (acc + cur + liveArr[(i + 1) & 3]) | 0;
            }
            return acc + "|" + prefix + "|" + liveArr.join(",") + "|" + sink.v;
        }
        const plainSink = { v: 0 };
        for (let it = 0; it < 700; it++) {
            writeWithLiveStrings(plainSink, 16);
        }
        let backing = 0;
        let writes = 0;
        const gcSink = {};
        Object.defineProperty(gcSink, "v", {
            get() { return backing; },
            set(val) {
                writes++;
                backing = val;
                if (writes === 150) {
                    const trash = [];
                    for (let j = 0; j < 4000; j++) {
                        trash.push("churn_str_" + j + "_" + (j * 7));
                    }
                    backing += trash.length;
                }
            },
        });
        writeWithLiveStrings(gcSink, 300) + "|" + writes;
    "#;
    assert_five_tiers_str("sec_b_12", src, |s| {
        assert!(s.contains("|prefix_alive_300|11,22,33,44|"), "unexpected: {s}");
        assert!(s.ends_with("|300"), "unexpected: {s}");
    });
}

#[test]
fn sec_b_13_reentrancy_getter_recursive_same_jit_fn_depth_4() {
    let src = r#"
        function reenter(obj, n) {
            let sum = 0;
            for (let i = 0; i < n; i++) {
                const v = obj.probe;
                sum += v + i;
            }
            return sum;
        }
        const plain = { probe: 3 };
        for (let it = 0; it < 700; it++) {
            reenter(plain, 8);
        }
        let maxDepthSeen = 0;
        let curDepth = 0;
        function makeNode(depthLeft) {
            let fired = false;
            const o = {};
            Object.defineProperty(o, "probe", {
                get() {
                    curDepth++;
                    if (curDepth > maxDepthSeen) maxDepthSeen = curDepth;
                    let r = depthLeft * 10;
                    if (!fired && depthLeft > 0) {
                        fired = true;
                        r += reenter(makeNode(depthLeft - 1), 6);
                    }
                    curDepth--;
                    return r;
                },
            });
            return o;
        }
        const total = reenter(makeNode(3), 10);
        total + "|" + maxDepthSeen + "|" + curDepth;
    "#;
    assert_five_tiers_str("sec_b_13", src, |s| {
        assert!(s.ends_with("|4|0"), "unexpected: {s}");
    });
}

#[test]
fn sec_b_14_reentrancy_valueof_recursive_same_jit_fn_with_shared_upvalue() {
    let src = r#"
        function makeReenter() {
            let shared = 0;
            function addLoop(x, n) {
                let sum = 0;
                for (let i = 0; i < n; i++) {
                    shared += 1;
                    sum += (x + i);
                }
                return sum;
            }
            return { addLoop, getShared() { return shared; } };
        }
        const env = makeReenter();
        for (let it = 0; it < 700; it++) {
            env.addLoop(2, 4);
        }
        const sharedBefore = env.getShared();
        function makeObj(depth) {
            let done = false;
            return {
                valueOf() {
                    if (!done && depth > 0) {
                        done = true;
                        return env.addLoop(makeObj(depth - 1), 4);
                    }
                    return depth + 5;
                },
            };
        }
        const res = env.addLoop(makeObj(3), 5);
        const deltaShared = env.getShared() - sharedBefore;
        res + "|" + deltaShared;
    "#;
    assert_five_tiers_str("sec_b_14", src, |s| {
        // Outer 5 iters + depth 2 (4) + depth 1 (4) + depth 0 (4) = 17 shared increments!
        assert!(s.ends_with("|17"), "unexpected: {s}");
    });
}

#[test]
fn sec_b_15_dataview_hot_loop_detach_via_getter_mid_loop() {
    let src = r#"
        function scanDataView(dv, trigger, count) {
            let sum = 0;
            let failIter = -1;
            let failName = "none";
            try {
                for (let i = 0; i < count; i++) {
                    const off = i * 4;
                    const v = dv.getInt32(off, true);
                    const k = trigger.k;
                    sum = (sum + v + k) | 0;
                    dv.setInt32(off, (v + 1) | 0, true);
                }
            } catch (e) {
                failName = e.name;
                failIter = trigger.hits;
            }
            return sum + "|" + failName + "|" + failIter;
        }
        const warmBuf = new ArrayBuffer(64);
        const warmDv = new DataView(warmBuf);
        for (let i = 0; i < 16; i++) warmDv.setInt32(i * 4, i * 3, true);
        const plain = { k: 1, hits: 0 };
        for (let it = 0; it < 600; it++) {
            scanDataView(warmDv, plain, 16);
        }

        const ab = new ArrayBuffer(600 * 4);
        const dv = new DataView(ab);
        for (let i = 0; i < 600; i++) dv.setInt32(i * 4, i * 2 + 1, true);
        let transferred = null;
        const evil = { hits: 0 };
        Object.defineProperty(evil, "k", {
            get() {
                evil.hits++;
                if (evil.hits === 500) {
                    transferred = ab.transfer();
                }
                return 2;
            },
        });
        const out = scanDataView(dv, evil, 600);
        const movedDv = new DataView(transferred);
        out + "|" + ab.detached + "|" + movedDv.getInt32(0, true) + "|" + movedDv.getInt32(499 * 4, true);
    "#;
    assert_five_tiers_str("sec_b_15", src, |s| {
        // On iter 499 (hits=500), getInt32 succeeded, getter detached ab, then setInt32 throws TypeError!
        assert!(s.contains("|TypeError|500|true|2|999"), "unexpected: {s}");
    });
}

#[test]
fn sec_b_16_dataview_float64_detach_via_valueof_index_coercion() {
    let src = r#"
        function readDvAt(dv, offObj, n) {
            let sum = 0.0;
            let caught = "none";
            let caughtAt = -1;
            for (let i = 0; i < n; i++) {
                try {
                    sum += dv.getFloat64(offObj, true);
                } catch (e) {
                    caught = e.name;
                    caughtAt = i;
                    break;
                }
            }
            return sum + "|" + caught + "|" + caughtAt;
        }
        const wBuf = new ArrayBuffer(32);
        const wDv = new DataView(wBuf);
        wDv.setFloat64(0, 1.5, true);
        wDv.setFloat64(8, 2.5, true);
        for (let it = 0; it < 600; it++) {
            readDvAt(wDv, 8, 4);
        }

        const ab = new ArrayBuffer(32);
        const dv = new DataView(ab);
        dv.setFloat64(8, 3.25, true);
        let hits = 0;
        let transferred = null;
        const evilOff = {
            valueOf() {
                hits++;
                if (hits === 500) {
                    transferred = ab.transfer();
                }
                return 8;
            },
        };
        const out = readDvAt(dv, evilOff, 600);
        out + "|" + ab.detached + "|" + new DataView(transferred).getFloat64(8, true);
    "#;
    assert_five_tiers_str("sec_b_16", src, |s| {
        // 499 successful reads of 3.25 = 1621.75; 500th (i=499) detaches inside ToIndex and throws TypeError!
        assert_eq!(s, "1621.75|TypeError|499|true|3.25");
    });
}

#[test]
fn sec_b_17_setelem_out_of_bounds_growth_and_holes_after_500_inbounds() {
    let src = r#"
        function writeElem(arr, idx, val) {
            arr[idx] = val;
            return arr.length;
        }
        const arr = [];
        for (let i = 0; i < 16; i++) arr.push(i);
        let lastLen = 0;
        for (let i = 0; i < 600; i++) {
            lastLen = writeElem(arr, i & 15, i * 2);
        }
        // Now write far beyond arr.length (creating 50 holes)!
        const grownLen = writeElem(arr, 66, 9999);
        const grownLen2 = writeElem(arr, 120, 7777);
        [
            lastLen,
            grownLen,
            grownLen2,
            arr.length,
            arr[15],
            String(arr[16]),
            (16 in arr),
            (65 in arr),
            (66 in arr),
            arr[66],
            (119 in arr),
            arr[120],
        ].join("|");
    "#;
    assert_five_tiers_str("sec_b_17", src, |s| {
        // Last iter with (i & 15) === 15 below 600 is i = 591 => 591 * 2 = 1182.
        assert_eq!(s, "16|67|121|121|1182|undefined|false|false|true|9999|false|7777");
    });
}

#[test]
fn sec_b_18_getelem_negative_float_string_nan_inf_maxint_after_500_i32() {
    let src = r#"
        function readElem(arr, k) {
            return arr[k];
        }
        const arr = [];
        for (let i = 0; i < 16; i++) arr.push(i * 10 + 1);
        arr[-1] = "neg";
        arr["1.5"] = "flt";
        arr["NaN"] = "nan_prop";
        arr["Infinity"] = "inf_prop";
        arr["-Infinity"] = "ninf_prop";
        let warm = 0;
        for (let i = 0; i < 600; i++) {
            warm += readElem(arr, i & 15);
        }
        const probes = [
            -1,
            1.5,
            "0",
            "15",
            "length",
            NaN,
            Infinity,
            -Infinity,
            2147483647,
            -0,
        ];
        const results = [];
        for (let i = 0; i < probes.length; i++) {
            results.push(String(readElem(arr, probes[i])));
        }
        warm + "|" + results.join(",");
    "#;
    assert_five_tiers_str("sec_b_18", src, |s| {
        assert!(
            s.ends_with("|neg,flt,1,151,16,nan_prop,inf_prop,ninf_prop,undefined,1"),
            "unexpected: {s}"
        );
    });
}

#[test]
fn sec_b_19_setelem_negative_float_string_proto_interaction_after_warmup() {
    let src = r#"
        function setElem(arr, k, v) {
            arr[k] = v;
            return arr.length;
        }
        const arr = [10, 20, 30, 40];
        for (let i = 0; i < 600; i++) {
            setElem(arr, i & 3, i);
        }
        const l1 = setElem(arr, -1, "negV");
        const l2 = setElem(arr, 1.5, "fltV");
        const l3 = setElem(arr, "2", 222);
        const l4 = setElem(arr, NaN, "nanV");
        const l5 = setElem(arr, Infinity, "infV");
        const l6 = setElem(arr, "4294967295", "notIdx");
        const l7 = setElem(arr, "6", 666);
        [
            l1, l2, l3, l4, l5, l6, l7,
            arr[-1], arr["1.5"], arr[2], arr["NaN"], arr["Infinity"], arr["4294967295"], arr[6],
            (5 in arr),
        ].join("|");
    "#;
    assert_five_tiers_str("sec_b_19", src, |s| {
        assert_eq!(s, "4|4|4|4|4|4|7|negV|fltV|222|nanV|infV|notIdx|666|false");
    });
}

#[test]
fn sec_b_20_tostring_and_valueof_chained_side_effects_on_typedarray_and_array() {
    let src = r#"
        function combinedKernel(u16, arr, tagObj, n) {
            let sum = 0;
            let last = "";
            for (let i = 0; i < n; i++) {
                const a = u16[i];
                const b = arr[i];
                last = "k:" + tagObj;
                sum += (a === undefined ? -1 : a) + (b === undefined ? -2 : b);
            }
            return sum + "|" + last + "|" + u16.length + "|" + arr.length;
        }
        const wU16 = new Uint16Array(32);
        const wArr = [];
        for (let i = 0; i < 32; i++) { wU16[i] = i; wArr.push(i + 1); }
        for (let it = 0; it < 600; it++) {
            combinedKernel(wU16, wArr, "ok", 16);
        }

        const ab = new ArrayBuffer(600 * 2);
        const u16 = new Uint16Array(ab);
        const arr = [];
        for (let i = 0; i < 600; i++) { u16[i] = i + 5; arr.push(i * 3); }
        let hits = 0;
        let transferred = null;
        let elemGetterHits = 0;
        const evilTag = {
            toString() {
                hits++;
                if (hits === 500) {
                    transferred = ab.transfer();
                    arr.length = 505;
                    Object.defineProperty(arr, "502", {
                        get() { elemGetterHits++; return 7777; },
                        configurable: true,
                    });
                }
                return "t" + hits;
            },
        };
        const out = combinedKernel(u16, arr, evilTag, 600);
        out + "|" + elemGetterHits + "|" + ab.detached + "|" + new Uint16Array(transferred)[499];
    "#;
    assert_five_tiers_str("sec_b_20", src, |s| {
        assert!(s.ends_with("|k:t600|0|505|1|true|504"), "unexpected: {s}");
    });
}

// ============================================================================
// SECTION C (20 tests): PEA (Partial Escape Analysis) & Deopt Materialization
// ============================================================================

#[test]
fn sec_c_01_pea_virtual_object_escapes_to_global_only_at_iter_777() {
    let src = r#"
        const globalEscaped = [];
        function work(i) {
            const o = { x: i, y: i * 2 + 1, z: i ^ 7 };
            o.x += 3;
            if (i === 777) {
                globalEscaped.push(o);
            }
            return o.x + o.y - o.z;
        }
        let sum = 0;
        for (let i = 0; i < 1500; i++) {
            sum += work(i);
        }
        const e = globalEscaped[0];
        [globalEscaped.length, e.x, e.y, e.z, sum].join("|");
    "#;
    assert_five_tiers_str("sec_c_01", src, |s| {
        // At 777: x = 780, y = 1555, z = 777 ^ 7 = 782
        assert!(s.starts_with("1|780|1555|782|"), "unexpected: {s}");
    });
}

#[test]
fn sec_c_02_pea_virtual_object_escapes_via_throw_try_catch_at_iter_777() {
    let src = r#"
        function maybeThrowVirtual(i) {
            const o = { tag: "boom", idx: i, a: i * 3, b: i + 100 };
            o.a += 5;
            if (i === 777) {
                throw o;
            }
            return o.a + o.b;
        }
        let sum = 0;
        let caught = null;
        for (let i = 0; i < 1500; i++) {
            try {
                sum += maybeThrowVirtual(i);
            } catch (e) {
                caught = e;
            }
        }
        [caught.tag, caught.idx, caught.a, caught.b, sum].join("|");
    "#;
    assert_five_tiers_str("sec_c_02", src, |s| {
        // 777 * 3 + 5 = 2336, 777 + 100 = 877
        assert!(s.starts_with("boom|777|2336|877|"), "unexpected: {s}");
    });
}

#[test]
fn sec_c_03_pea_two_virtual_objects_live_across_type_deopt_at_iter_777() {
    let src = r#"
        const sink = [];
        function twoVirtualsDeopt(a, b, x, y, save) {
            const p = { x: a, y: b };
            const q = { u: a + 1, v: b + 2 };
            p.x += 10;
            q.v += 20;
            // Type deopt right here when x/y switch from i32 -> string or float!
            const z = x + y;
            if (save) {
                sink.push(p, q, z);
            }
            return (p.x + p.y + q.u + q.v) + ":" + z;
        }
        let lastWarm = "";
        for (let i = 0; i < 777; i++) {
            lastWarm = twoVirtualsDeopt(i, i + 1, i, 2, false);
        }
        const rStr = twoVirtualsDeopt(777, 778, "deopt_", 777, true);
        const rFlt = twoVirtualsDeopt(778, 779, 1.25, 2.5, true);
        [
            lastWarm,
            rStr,
            rFlt,
            sink.length,
            sink[0].x, sink[0].y,
            sink[1].u, sink[1].v,
            sink[2],
            sink[3].x, sink[4].v, sink[5],
        ].join("|");
    "#;
    assert_five_tiers_str("sec_c_03", src, |s| {
        assert!(
            s.contains("|6|787|778|778|800|deopt_777|788|801|3.75"),
            "unexpected: {s}"
        );
    });
}

#[test]
fn sec_c_04_pea_nested_3_level_virtual_object_and_array_rare_escape() {
    let src = r#"
        const escaped = [];
        function nestedWork(i) {
            const obj = {
                a: { b: { c: i, d: i + 1 } },
                arr: [i, i * 2],
            };
            obj.a.b.c += 10;
            obj.arr[1] += 3;
            if (i === 777 || i === 1200) {
                escaped.push(obj);
            }
            return obj.a.b.c + obj.a.b.d + obj.arr[0] + obj.arr[1];
        }
        let sum = 0;
        for (let i = 0; i < 1500; i++) {
            sum += nestedWork(i);
        }
        const e0 = escaped[0];
        const e1 = escaped[1];
        [
            escaped.length,
            e0.a.b.c, e0.a.b.d, e0.arr[0], e0.arr[1],
            e1.a.b.c, e1.a.b.d, e1.arr[0], e1.arr[1],
            sum,
        ].join("|");
    "#;
    assert_five_tiers_str("sec_c_04", src, |s| {
        // e0 (777): c=787, d=778, arr=[777, 1557]; e1 (1200): c=1210, d=1201, arr=[1200, 2403]
        assert!(s.starts_with("2|787|778|777|1557|1210|1201|1200|2403|"), "unexpected: {s}");
    });
}

#[test]
fn sec_c_05_pea_phi_merge_conditional_virtual_object_mutate_and_escape() {
    let src = r#"
        const escaped = [];
        function phiVirtual(i, cond) {
            const p = cond ? { x: 1, y: i } : { x: 2, y: i + 1 };
            p.x += 10;
            p.y = p.y * 2;
            if (i === 776 || i === 777) {
                escaped.push(p);
            }
            return p.x + p.y;
        }
        let sum = 0;
        for (let i = 0; i < 1500; i++) {
            sum += phiVirtual(i, (i & 1) === 0);
        }
        [
            escaped.length,
            escaped[0].x, escaped[0].y,
            escaped[1].x, escaped[1].y,
            sum,
        ].join("|");
    "#;
    assert_five_tiers_str("sec_c_05", src, |s| {
        // 776 (even -> cond true): x=11, y=1552; 777 (odd -> cond false): x=12, y=1556
        assert!(s.starts_with("2|11|1552|12|1556|"), "unexpected: {s}");
    });
}

#[test]
fn sec_c_06_pea_virtual_object_captured_by_closure_in_rare_branch() {
    let src = r#"
        let captured = null;
        function captureRare(i) {
            const box = { v: i, w: i * 5 };
            box.v += 7;
            if (i === 777) {
                captured = () => box.v + box.w;
                box.v = 9999;
            }
            return box.v + box.w;
        }
        let sum = 0;
        for (let i = 0; i < 1500; i++) {
            sum += captureRare(i);
        }
        // `captured()` MUST observe post-capture mutation `box.v = 9999` => 9999 + 3885 = 13884!
        captured() + "|" + sum;
    "#;
    assert_five_tiers_str("sec_c_06", src, |s| {
        assert!(s.starts_with("13884|"), "unexpected: {s}");
    });
}

#[test]
fn sec_c_07_pea_virtual_array_mutate_length_escape_and_spread() {
    let src = r#"
        let escapedArr = null;
        let spreadArr = null;
        function arrVirtual(i) {
            const a = [i, i + 1, i + 2];
            a[1] = a[0] + a[2];
            const r = a[0] + a[1] + a[2] + a.length;
            if (i === 777) {
                escapedArr = a;
                spreadArr = [...a, 99];
            }
            return r;
        }
        let sum = 0;
        for (let i = 0; i < 1500; i++) {
            sum += arrVirtual(i);
        }
        [
            escapedArr.length,
            escapedArr.join(","),
            spreadArr.length,
            spreadArr.join(","),
            sum,
        ].join("|");
    "#;
    assert_five_tiers_str("sec_c_07", src, |s| {
        assert!(s.starts_with("3|777,1556,779|4|777,1556,779,99|"), "unexpected: {s}");
    });
}

#[test]
fn sec_c_08_pea_object_identity_strict_eq_two_virtuals_vs_self() {
    let src = r#"
        function identityCheck(i) {
            const a = { k: i };
            const b = { k: i };
            const c = (i === 777) ? a : b;
            let bits = 0;
            if (a === b) bits |= 1;
            if (a !== b) bits |= 2;
            if (a === a) bits |= 4;
            if (Object.is(a, b)) bits |= 8;
            if (Object.is(a, a)) bits |= 16;
            if (c === a) bits |= 32;
            if (c === b) bits |= 64;
            return bits;
        }
        let normalMask = 0;
        let specialMask = 0;
        let errCount = 0;
        for (let i = 0; i < 1500; i++) {
            const m = identityCheck(i);
            if (i === 777) {
                specialMask = m;
            } else {
                normalMask = m;
                if (m !== (2 | 4 | 16 | 64)) errCount++;
            }
        }
        [normalMask, specialMask, errCount].join("|");
    "#;
    assert_five_tiers_str("sec_c_08", src, |s| {
        // normal: 2+4+16+64 = 86; at 777: 2+4+16+32 = 54; errCount = 0
        assert_eq!(s, "86|54|0");
    });
}

#[test]
fn sec_c_09_pea_object_keys_in_operator_json_stringify_after_mutations() {
    let src = r#"
        function inspectVirtual(i) {
            const o = { a: i, b: i + 1, c: i + 2 };
            o.b = o.a * 3;
            if ((i & 1) === 1) {
                o.d = 42;
            }
            const hasB = "b" in o;
            const hasZ = "z" in o;
            if (i === 777 || i === 1000) {
                return Object.keys(o).join(",") + '#' + JSON.stringify(o) + '#' + hasB + '#' + hasZ;
            }
            return o.a + o.b + o.c + (hasB ? 1 : 0) + (hasZ ? 10 : 0);
        }
        let sum = 0;
        let s777 = "";
        let s1000 = "";
        for (let i = 0; i < 1500; i++) {
            const r = inspectVirtual(i);
            if (i === 777) s777 = r;
            else if (i === 1000) s1000 = r;
            else sum += r;
        }
        s777 + "|" + s1000 + "|" + sum;
    "#;
    assert_five_tiers_str("sec_c_09", src, |s| {
        assert!(
            s.starts_with(
                r#"a,b,c,d#{"a":777,"b":2331,"c":779,"d":42}#true#false|a,b,c#{"a":1000,"b":3000,"c":1002}#true#false|"#
            ),
            "unexpected: {s}"
        );
    });
}

#[test]
fn sec_c_10_pea_high_pressure_6_live_virtual_objects_with_mid_deopt() {
    let src = r#"
        const dump = [];
        function sixVirtuals(i, trig, save) {
            const o1 = { a: i, b: i + 1 };
            const o2 = { a: i + 2, b: i + 3 };
            const o3 = { a: i + 4, b: i + 5 };
            const o4 = { a: i + 6, b: i + 7 };
            const o5 = { a: i + 8, b: i + 9 };
            const o6 = { a: i + 10, b: i + 11 };
            o1.a += o6.b;
            o2.b += o5.a;
            o3.a += o4.b;
            // Mid-function deopt when `trig` changes from i32 -> string!
            const mid = trig + 1;
            o4.a += o3.b;
            o5.b += o2.a;
            o6.a += o1.b;
            if (save) {
                dump.push(o1, o2, o3, o4, o5, o6, mid);
            }
            return o1.a + o2.b + o3.a + o4.a + o5.b + o6.a;
        }
        let sum = 0;
        for (let i = 0; i < 1200; i++) {
            const trig = i === 777 ? "BOOM_" : i;
            sum += sixVirtuals(i, trig, i === 777);
        }
        [
            dump.length,
            dump[0].a, dump[1].b, dump[2].a, dump[3].a, dump[4].b, dump[5].a,
            dump[6],
            sum,
        ].join("|");
    "#;
    assert_five_tiers_str("sec_c_10", src, |s| {
        assert!(s.contains("|BOOM_1|"), "unexpected: {s}");
        assert!(s.starts_with("7|1565|1565|1565|1565|1565|1565|BOOM_1|"), "unexpected: {s}");
    });
}

#[test]
fn sec_c_11_pea_virtual_object_sunk_across_diamond_cfg_branches() {
    let src = r#"
        const sunk = [];
        function diamondSink(i) {
            const o = { tag: 0, val: i };
            const rem = i & 3;
            if (rem === 0) {
                o.tag = 10;
                o.val += 1;
            } else if (rem === 1) {
                o.tag = 20;
                o.val += 2;
                if (i === 777) {
                    sunk.push(o);
                }
            } else if (rem === 2) {
                o.tag = 30;
                o.val += 3;
            } else {
                o.tag = 40;
                o.val += 4;
            }
            return o.tag * 100 + o.val;
        }
        let sum = 0;
        for (let i = 0; i < 1500; i++) {
            sum += diamondSink(i);
        }
        [sunk.length, sunk[0].tag, sunk[0].val, sum].join("|");
    "#;
    assert_five_tiers_str("sec_c_11", src, |s| {
        // 777 & 3 === 1 => tag=20, val=779
        assert!(s.starts_with("1|20|779|"), "unexpected: {s}");
    });
}

#[test]
fn sec_c_12_pea_virtual_object_mutated_inside_inner_loop_then_escapes() {
    let src = r#"
        function accumulate(base, escapeFlag) {
            const acc = { sum: base, count: 0, last: -1 };
            for (let j = 0; j < 20; j++) {
                acc.sum += j * 2;
                acc.count += 1;
                acc.last = base + j;
            }
            if (escapeFlag) {
                return acc;
            }
            return acc.sum + acc.count + acc.last;
        }
        let total = 0;
        let escaped = null;
        for (let i = 0; i < 1200; i++) {
            const r = accumulate(i, i === 777);
            if (i === 777) escaped = r;
            else total += r;
        }
        // sum = 777 + 2*(0+1+...+19) = 777 + 380 = 1157; count=20; last=796
        [escaped.sum, escaped.count, escaped.last, total].join("|");
    "#;
    assert_five_tiers_str("sec_c_12", src, |s| {
        assert!(s.starts_with("1157|20|796|"), "unexpected: {s}");
    });
}

#[test]
fn sec_c_13_pea_virtual_object_with_negative_zero_and_nan_fields() {
    let src = r#"
        let escaped = null;
        function specialFields(i, z) {
            const o = { a: z * -1, b: z / 0, c: -0.0, d: 1 / -0.0 };
            if (i === 777) {
                escaped = o;
            }
            return (Object.is(o.a, -0) ? 1 : 0) + (Number.isNaN(o.b) ? 2 : 0) + (o.d === -Infinity ? 4 : 0);
        }
        let maskSum = 0;
        for (let i = 0; i < 1200; i++) {
            maskSum += specialFields(i, 0);
        }
        [
            maskSum,
            Object.is(escaped.a, -0),
            Number.isNaN(escaped.b),
            Object.is(escaped.c, -0),
            escaped.d === -Infinity,
        ].join("|");
    "#;
    assert_five_tiers_str("sec_c_13", src, |s| {
        // 1200 * (1+2+4) = 8400
        assert_eq!(s, "8400|true|true|true|true");
    });
}

#[test]
fn sec_c_14_pea_virtual_object_passed_to_inlined_callee_that_conditionally_escapes() {
    let src = r#"
        const sink = [];
        function consume(pt, esc) {
            pt.x = pt.x * 2 + 1;
            pt.y = pt.y - 3;
            if (esc) {
                sink.push(pt);
            }
            return pt.x + pt.y;
        }
        function caller(i) {
            const pt = { x: i, y: i + 10 };
            return consume(pt, i === 777);
        }
        let sum = 0;
        for (let i = 0; i < 1500; i++) {
            sum += caller(i);
        }
        [sink.length, sink[0].x, sink[0].y, sum].join("|");
    "#;
    assert_five_tiers_str("sec_c_14", src, |s| {
        // 777*2+1 = 1555, 787-3 = 784
        assert!(s.starts_with("1|1555|784|"), "unexpected: {s}");
    });
}

#[test]
fn sec_c_15_pea_virtual_object_with_dynamic_property_overwrite_and_delete() {
    let src = r#"
        let escaped = null;
        function mutateAndDelete(i) {
            const o = { a: i, b: i + 1, c: i + 2 };
            o.a = o.a + 5;
            if (i === 777) {
                delete o.b;
                escaped = o;
            }
            const bv = o.b === undefined ? -10 : o.b;
            return o.a + bv + o.c;
        }
        let sum = 0;
        for (let i = 0; i < 1500; i++) {
            sum += mutateAndDelete(i);
        }
        [escaped.a, ("b" in escaped), String(escaped.b), escaped.c, sum].join("|");
    "#;
    assert_five_tiers_str("sec_c_15", src, |s| {
        assert!(s.starts_with("782|false|undefined|779|"), "unexpected: {s}");
    });
}

#[test]
fn sec_c_16_pea_virtual_array_nested_inside_virtual_object_deopt_recovery() {
    let src = r#"
        let saved = null;
        function nestedDeopt(i, probe) {
            const wrap = {
                pair: [i, -i],
                meta: { ok: true, n: i * 2 },
            };
            wrap.pair[0] += 1;
            const bonus = probe + 10;
            if (i === 777) {
                saved = wrap;
            }
            return wrap.pair[0] + wrap.pair[1] + wrap.meta.n + (typeof bonus === "number" ? bonus : bonus.length);
        }
        let sum = 0;
        for (let i = 0; i < 1300; i++) {
            sum += nestedDeopt(i, i === 777 ? "deopt!" : i);
        }
        [saved.pair[0], saved.pair[1], saved.pair.length, saved.meta.ok, saved.meta.n, sum].join("|");
    "#;
    assert_five_tiers_str("sec_c_16", src, |s| {
        assert!(s.starts_with("778|-777|2|true|1554|"), "unexpected: {s}");
    });
}

#[test]
fn sec_c_17_pea_virtual_object_conditional_return_vs_scalar_return() {
    let src = r#"
        function maybeReturnObj(i) {
            const o = { x: i, y: i * 3 };
            o.x += 2;
            if (i === 777 || i === 888 || i === 999) {
                return o;
            }
            return o.x + o.y;
        }
        let sum = 0;
        const objs = [];
        for (let i = 0; i < 1400; i++) {
            const r = maybeReturnObj(i);
            if (typeof r === "object") objs.push(r);
            else sum += r;
        }
        [
            objs.length,
            objs[0].x, objs[0].y,
            objs[1].x, objs[1].y,
            objs[2].x, objs[2].y,
            sum,
        ].join("|");
    "#;
    assert_five_tiers_str("sec_c_17", src, |s| {
        assert!(s.starts_with("3|779|2331|890|2664|1001|2997|"), "unexpected: {s}");
    });
}

#[test]
fn sec_c_18_pea_virtual_object_loop_carried_swap_and_escape() {
    let src = r#"
        function swapVirtuals(n, escAt) {
            let a = { v: 1, tag: "A" };
            let b = { v: 2, tag: "B" };
            let snap = null;
            for (let i = 0; i < n; i++) {
                a.v += i;
                b.v += 1;
                const tmp = a;
                a = b;
                b = tmp;
                if (i === escAt) {
                    snap = [a.tag + ":" + a.v, b.tag + ":" + b.v];
                }
            }
            return a.tag + ":" + a.v + "|" + b.tag + ":" + b.v + "|" + (snap ? snap.join(",") : "none");
        }
        let warm = "";
        for (let it = 0; it < 600; it++) {
            warm = swapVirtuals(10, -1);
        }
        const finalRes = swapVirtuals(1000, 777);
        warm + "||" + finalRes;
    "#;
    assert_five_tiers_str("sec_c_18", src, |s| {
        assert!(s.starts_with("A:26|B:32|none||"), "unexpected: {s}");
        assert!(s.contains("A:") && s.contains("B:"), "unexpected: {s}");
    });
}

#[test]
fn sec_c_19_pea_virtual_object_with_gc_trigger_inside_rare_escape_branch() {
    let src = r#"
        const vault = [];
        function sinkWithGc(obj) {
            vault.push(obj);
            const junk = [];
            for (let j = 0; j < 3000; j++) {
                junk.push({ k: j, s: "gc_" + j });
            }
            return junk.length;
        }
        function makeAndMaybeGc(i) {
            const o = { id: i, label: "item_" + i, arr: [i, i + 1] };
            o.arr[0] += 5;
            if (i === 777) {
                return sinkWithGc(o) + o.id;
            }
            return o.id + o.arr[0] + o.arr[1];
        }
        let sum = 0;
        for (let i = 0; i < 1400; i++) {
            sum += makeAndMaybeGc(i);
        }
        const e = vault[0];
        [vault.length, e.id, e.label, e.arr[0], e.arr[1], sum].join("|");
    "#;
    assert_five_tiers_str("sec_c_19", src, |s| {
        assert!(s.starts_with("1|777|item_777|782|778|"), "unexpected: {s}");
    });
}

#[test]
fn sec_c_20_pea_virtual_object_throw_from_callee_while_caller_holds_virtuals() {
    let src = r#"
        function maybeBoom(i) {
            if (i === 777) throw new Error("late_777");
            return i * 2;
        }
        function callerWithVirtuals(i) {
            const v1 = { a: i + 1 };
            const v2 = { b: i + 2 };
            const v3 = { c: i + 3 };
            try {
                const r = maybeBoom(i);
                return r + v1.a + v2.b + v3.c;
            } catch (e) {
                return e.message + ":" + v1.a + ":" + v2.b + ":" + v3.c;
            }
        }
        let sum = 0;
        let errOut = "";
        for (let i = 0; i < 1400; i++) {
            const res = callerWithVirtuals(i);
            if (typeof res === "string") errOut = res;
            else sum += res;
        }
        errOut + "|" + sum;
    "#;
    assert_five_tiers_str("sec_c_20", src, |s| {
        assert!(s.starts_with("late_777:778:779:780|"), "unexpected: {s}");
    });
}

// ============================================================================
// SECTION D (20 tests): Polymorphic / Megamorphic Call & Property ICs + micro_inline
// ============================================================================

#[test]
fn sec_d_01_prop_ic_mono_bi_tri_tetra_mega_getprop_progression() {
    let src = r#"
        function readX(o) {
            return o.x * 2 + o.x;
        }
        // Build 20 distinct shapes with `x` at different inline & overflow offsets!
        const shapes = [];
        for (let s = 0; s < 20; s++) {
            const o = {};
            for (let k = 0; k < s; k++) {
                o["pad_" + s + "_" + k] = k;
            }
            o.x = (s + 1) * 10;
            o["tail_" + s] = s;
            shapes.push(o);
        }
        const phaseLimits = [1, 2, 3, 4, 5, 10, 20];
        const phaseSums = [];
        for (let p = 0; p < phaseLimits.length; p++) {
            const lim = phaseLimits[p];
            let acc = 0;
            for (let i = 0; i < 300; i++) {
                acc += readX(shapes[i % lim]);
            }
            phaseSums.push(acc);
        }
        phaseSums.join("|");
    "#;
    assert_five_tiers_str("sec_d_01", src, |s| {
        // Phase 0 (lim=1, x=10 -> 30): 300 * 30 = 9000
        // Phase 1 (lim=2, avg x=15 -> 45): 300 * 45 = 13500
        // Phase 2 (lim=3, avg x=20 -> 60): 300 * 60 = 18000
        // Phase 3 (lim=4, avg x=25 -> 75): 300 * 75 = 22500
        // Phase 4 (lim=5, avg x=30 -> 90): 300 * 90 = 27000
        // Phase 5 (lim=10, avg x=55 -> 165): 300 * 165 = 49500
        // Phase 6 (lim=20, avg x=105 -> 315): 300 * 315 = 94500
        assert_eq!(s, "9000|13500|18000|22500|27000|49500|94500");
    });
}

#[test]
fn sec_d_02_prop_ic_mono_to_megamorphic_20_shapes_setprop() {
    let src = r#"
        function writeX(o, v) {
            o.x = v;
            return o.x + o.tag;
        }
        const shapes = [];
        for (let s = 0; s < 20; s++) {
            const o = {};
            for (let k = 0; k < s; k++) {
                o["f_" + s + "_" + k] = k + 1;
            }
            o.x = 0;
            o.tag = s + 1;
            shapes.push(o);
        }
        const phases = [1, 2, 3, 4, 5, 10, 20];
        let total = 0;
        for (let p = 0; p < phases.length; p++) {
            const lim = phases[p];
            for (let i = 0; i < 200; i++) {
                total += writeX(shapes[i % lim], p * 100 + i);
            }
        }
        // Verify zero cross-shape slot corruption across all 20 objects!
        let intact = 0;
        for (let s = 0; s < 20; s++) {
            const o = shapes[s];
            let ok = o.tag === s + 1;
            for (let k = 0; k < s; k++) {
                if (o["f_" + s + "_" + k] !== k + 1) ok = false;
            }
            if (ok) intact++;
        }
        intact + "|" + shapes[0].x + "|" + shapes[19].x + "|" + total;
    "#;
    assert_five_tiers_str("sec_d_02", src, |s| {
        // Last phase p=6, lim=20, i=0..199: s=0 last written at i=180 => 780; s=19 last written at i=199 => 799
        assert!(s.starts_with("20|780|799|"), "unexpected: {s}");
    });
}

#[test]
fn sec_d_03_call_method_ic_mono_to_megamorphic_12_classes() {
    let src = r#"
        function runMethod(obj, a, b) {
            return obj.compute(a, b);
        }
        const objs = [];
        for (let c = 0; c < 12; c++) {
            const proto = {
                compute(a, b) {
                    return this.base + a * (c + 1) + b * (this.bias);
                },
            };
            const inst = Object.create(proto);
            for (let p = 0; p < c; p++) inst["pad" + p] = p;
            inst.base = c * 10;
            inst.bias = c + 2;
            objs.push(inst);
        }
        const stages = [1, 2, 3, 4, 5, 12];
        const out = [];
        for (let st = 0; st < stages.length; st++) {
            const lim = stages[st];
            let sum = 0;
            for (let i = 0; i < 240; i++) {
                sum += runMethod(objs[i % lim], i & 7, 3);
            }
            out.push(sum);
        }
        out.join("|");
    "#;
    assert_five_tiers_str("sec_d_03", src, |s| {
        // Stage 0 (lim=1, c=0: base=0, bias=2): avg(i&7)=3.5 => 240*(0 + 3.5*1 + 6) = 240*9.5 = 2280
        assert!(s.starts_with("2280|"), "unexpected: {s}");
        assert_eq!(s.split('|').count(), 6);
    });
}

#[test]
fn sec_d_04_turbo_call_ic_4way_to_10way_mixed_callees() {
    let src = r#"
        function invoke(fn, x) {
            return fn(x);
        }
        function f1(x) { return x + 1; }
        const f2 = (x) => x * 2;
        function makeClos(k) { return (x) => x + k; }
        const f3 = makeClos(10);
        const f4 = makeClos(20);
        function baseBind(a, b) { return this.off + a + b; }
        const f5 = baseBind.bind({ off: 100 }, 5);
        const f6 = Math.abs;
        const f7 = Number;
        const f8 = (x) => String(x).length;
        const f9 = makeClos(50);
        let proxyCalls = 0;
        const f10 = new Proxy(function(x) { return x * 3; }, {
            apply(target, thisArg, args) {
                proxyCalls++;
                return Reflect.apply(target, thisArg, [args[0] + 1]);
            },
        });

        const first4 = [f1, f2, f3, f4];
        const all10 = [f1, f2, f3, f4, f5, f6, f7, f8, f9, f10];

        // Phase 1: warm 4-way TurboCallIc for 600 calls!
        let sum4 = 0;
        for (let i = 0; i < 600; i++) {
            sum4 += invoke(first4[i & 3], (i & 15) - 7);
        }
        // Phase 2: expand to 5th, 6th, ..., 10th heterogeneous callee!
        let sum10 = 0;
        for (let i = 0; i < 1000; i++) {
            sum10 += invoke(all10[i % 10], (i & 15) - 7);
        }
        sum4 + "|" + sum10 + "|" + proxyCalls;
    "#;
    assert_five_tiers_str("sec_d_04", src, |s| {
        assert!(s.ends_with("|100"), "unexpected: {s}");
    });
}

#[test]
fn sec_d_05_turbo_call_ic_closures_same_chunk_different_upvalues() {
    let src = r#"
        function makeAdder(init, step) {
            let state = init;
            return function(x) {
                state += step;
                return state + x;
            };
        }
        function dispatch(fn, x) {
            return fn(x);
        }
        const closures = [];
        for (let k = 0; k < 8; k++) {
            closures.push(makeAdder(k * 100, k + 1));
        }
        let sum = 0;
        for (let i = 0; i < 1600; i++) {
            sum += dispatch(closures[i & 7], i & 3);
        }
        // Each closure ran 200 times: closure[0] state = 0 + 200*1 = 200, closure[7] state = 700 + 200*8 = 2300.
        const probe0 = dispatch(closures[0], 0);
        const probe7 = dispatch(closures[7], 0);
        probe0 + "|" + probe7 + "|" + sum;
    "#;
    assert_five_tiers_str("sec_d_05", src, |s| {
        assert!(s.starts_with("201|2308|"), "unexpected: {s}");
    });
}

#[test]
fn sec_d_06_turbo_call_ic_bound_functions_and_native_builtins_transition() {
    let src = r#"
        function call1(fn, x) {
            return fn(x);
        }
        function plain(x) { return x * 2 + 1; }
        function withThis(a, b, c) {
            return this.base + a * 10 + b * 2 + c;
        }
        const b1 = withThis.bind({ base: 100 }, 3, 4);
        const b2 = withThis.bind({ base: 200 }, 5).bind({ base: 999 }, 6);

        // Monomorphic warmup on `plain`
        let w = 0;
        for (let i = 0; i < 700; i++) {
            w += call1(plain, i & 15);
        }
        const mixed = [plain, b1, b2, Math.trunc, Math.sign, Number];
        let mSum = 0;
        for (let i = 0; i < 600; i++) {
            const x = ((i % 9) - 4) * 1.5;
            mSum += call1(mixed[i % mixed.length], x);
        }
        // Double-bound `b2` MUST keep first bound `this` ({ base: 200 }), NOT { base: 999 }!
        const checkB2 = call1(b2, 7);
        const checkBool = call1(Boolean, 0) + ":" + call1(Boolean, 1);
        [w, mSum, checkB2, checkBool].join("|");
    "#;
    assert_five_tiers_str("sec_d_06", src, |s| {
        // checkB2: 200 + 5*10 + 6*2 + 7 = 269
        assert!(s.ends_with("|269|false:true"), "unexpected: {s}");
    });
}

#[test]
fn sec_d_07_turbo_call_ic_callable_proxy_apply_trap_at_iter_777() {
    let src = r#"
        function runCall(fn, a, b) {
            return fn(a, b);
        }
        function add(a, b) { return a + b; }
        function sub(a, b) { return a - b; }
        let trapHits = 0;
        let lastArgs = "";
        const proxied = new Proxy(add, {
            apply(target, thisArg, argList) {
                trapHits++;
                lastArgs = argList[0] + "," + argList[1];
                return Reflect.apply(target, thisArg, [argList[0] * 10, argList[1] * 10]) + 1;
            },
        });
        let sum = 0;
        let at777 = 0;
        for (let i = 0; i < 1100; i++) {
            const fn = i < 777 ? ((i & 1) === 0 ? add : sub) : proxied;
            const r = runCall(fn, i, 3);
            if (i === 777) at777 = r;
            sum += r;
        }
        // At 777: 7770 + 30 + 1 = 7801; proxy runs for 1100 - 777 = 323 iters.
        [at777, trapHits, lastArgs, sum].join("|");
    "#;
    assert_five_tiers_str("sec_d_07", src, |s| {
        assert!(s.starts_with("7801|323|1099,3|"), "unexpected: {s}");
    });
}

#[test]
fn sec_d_08_micro_inline_hot_callee_45_80_ops_cold_throw_at_iter_900() {
    let src = r#"
        // ~55-op hot callee targeting `micro_inline` with a cold `throw` branch!
        function heavyCallee(a, b, flag) {
            let r = (a * 3 + b * 5) | 0;
            const t1 = (r ^ (a << 1)) | 0;
            const t2 = (t1 + b + 17) | 0;
            if ((a & 3) === 0) {
                r = (r + t1) | 0;
            } else if ((a & 3) === 1) {
                r = (r - t2) | 0;
            } else {
                r = (r ^ t2) | 0;
            }
            const t3 = (r + (b & 7) * 11) | 0;
            if (flag) {
                throw new RangeError("cold-900:" + t3);
            }
            return (t3 + (t1 & 15) + (t2 & 31)) | 0;
        }
        function caller(n) {
            let acc = 0;
            let errInfo = "none";
            for (let i = 0; i < n; i++) {
                try {
                    acc = (acc + heavyCallee(i, i + 7, i === 900)) | 0;
                } catch (e) {
                    errInfo = e.name + "|" + e.message + "|at:" + i + "|acc:" + acc;
                }
            }
            return acc + "||" + errInfo;
        }
        caller(1200);
    "#;
    assert_five_tiers_str("sec_d_08", src, |s| {
        assert!(s.contains("||RangeError|cold-900:"), "unexpected: {s}");
        assert!(s.contains("|at:900|acc:"), "unexpected: {s}");
    });
}

#[test]
fn sec_d_09_micro_inline_nested_2level_cold_throw_stack_integrity() {
    let src = r#"
        function leaf(x, boom) {
            let v = (x * 7 + 13) | 0;
            const m = (v ^ 0x55) | 0;
            if ((x & 1) === 0) v = (v + m) | 0;
            else v = (v - m) | 0;
            if (boom) throw new Error("leaf-boom-" + x);
            return (v + (x & 3)) | 0;
        }
        function mid(x, y, boom) {
            const p = (x + y * 2) | 0;
            const q = leaf(x, boom);
            const r = (p ^ q) | 0;
            return (r + y) | 0;
        }
        function outer(n) {
            let acc = 0;
            let guardA = 111;
            let guardB = 222;
            let caught = "";
            for (let i = 0; i < n; i++) {
                try {
                    const v = mid(i, i + 3, i === 900);
                    acc = (acc + v) | 0;
                } catch (e) {
                    caught = e.message + ":" + guardA + ":" + guardB;
                    guardA += 1;
                    guardB += 2;
                }
            }
            return acc + "|" + caught + "|" + guardA + "|" + guardB;
        }
        outer(1200);
    "#;
    assert_five_tiers_str("sec_d_09", src, |s| {
        assert!(s.ends_with("|leaf-boom-900:111:222|112|224"), "unexpected: {s}");
    });
}

#[test]
fn sec_d_10_micro_inline_callee_closed_and_mutable_shared_upvalues() {
    let src = r#"
        function runSharedUpvalues() {
            const BASE = 17;
            let sharedAcc = 100;
            function stepCallee(x, mul) {
                let d = (x * mul + BASE) | 0;
                if ((x & 1) === 0) d = (d + 3) | 0;
                else d = (d - 2) | 0;
                sharedAcc = (sharedAcc + d) | 0;
                return (sharedAcc ^ BASE) | 0;
            }
            function hotCaller(n) {
                let out = 0;
                for (let i = 0; i < n; i++) {
                    sharedAcc = (sharedAcc + 1) | 0;
                    const r = stepCallee(i, 3);
                    out = (out + r + (sharedAcc & 255)) | 0;
                }
                return out + "|" + sharedAcc;
            }
            return hotCaller(1200);
        }
        runSharedUpvalues();
    "#;
    assert_five_tiers_str("sec_d_10", src, |s| {
        let parts: Vec<&str> = s.split('|').collect();
        assert_eq!(parts.len(), 2);
        assert_ne!(parts[1], "100");
    });
}

#[test]
fn sec_d_11_micro_inline_fewer_args_undefined_and_default_params() {
    let src = r#"
        function calcDefault(a = 5, b = a * 2 + 1, c = 7) {
            let r = (a === null ? -100 : a * 3);
            r += (b === null ? -200 : b * 2);
            r += (c === null ? -300 : c);
            return r;
        }
        function driver() {
            let s3 = 0, s2 = 0, s1 = 0, s0 = 0, sUndef = 0, sNull = 0;
            for (let i = 0; i < 800; i++) {
                s3 += calcDefault(i & 7, 4, 9);
            }
            for (let i = 0; i < 400; i++) {
                s2 += calcDefault(i & 7, 4);
                s1 += calcDefault(i & 7);
                s0 += calcDefault();
                sUndef += calcDefault(undefined, undefined, 10);
                sNull += calcDefault(null, null, null);
            }
            return [s3, s2, s1, s0, sUndef, sNull].join("|");
        }
        driver();
    "#;
    assert_five_tiers_str("sec_d_11", src, |s| {
        // s0: a=5, b=11, c=7 => 15+22+7=44 * 400 = 17600
        // sUndef: a=5, b=11, c=10 => 15+22+10=47 * 400 = 18800
        // sNull: -100 - 200 - 300 = -600 * 400 = -240000
        assert!(s.ends_with("|17600|18800|-240000"), "unexpected: {s}");
    });
}

#[test]
fn sec_d_12_micro_inline_extra_args_evaluated_with_side_effects() {
    let src = r#"
        let order = 0;
        let evalCount = 0;
        function bump(tag, v) {
            evalCount++;
            order = (order * 31 + tag * 100 + v) | 0;
            return v + tag;
        }
        function add2(a, b) {
            let s = (a + b) | 0;
            if ((a & 1) === 0) s = (s + 5) | 0;
            return (s * 2) | 0;
        }
        function caller(n) {
            let sum = 0;
            for (let i = 0; i < n; i++) {
                sum = (sum + add2(i, i + 1, bump(1, i & 7), bump(2, (i + 3) & 7))) | 0;
            }
            return sum;
        }
        const res = caller(900);
        res + "|" + evalCount + "|" + order;
    "#;
    assert_five_tiers_str("sec_d_12", src, |s| {
        assert!(s.contains("|1800|"), "unexpected: {s}");
    });
}

#[test]
fn sec_d_13_micro_inline_construct_returns_custom_object_at_1_percent() {
    let src = r#"
        function Point(x, y) {
            this.x = x;
            this.y = y;
            if (x === 777) {
                return { x: -1, y: -2, override: true };
            }
            if (x === 888) {
                return 42;
            }
        }
        function makeAll(n) {
            let sum = 0;
            let p777 = null;
            let p888 = null;
            for (let i = 0; i < n; i++) {
                const p = new Point(i, i + 1);
                if (i === 777) p777 = p;
                if (i === 888) p888 = p;
                sum += p.x + p.y;
            }
            return [
                p777.x, p777.y, Boolean(p777.override), (p777 instanceof Point),
                p888.x, p888.y, Boolean(p888.override), (p888 instanceof Point),
                sum,
            ].join("|");
        }
        makeAll(1200);
    "#;
    assert_five_tiers_str("sec_d_13", src, |s| {
        // 777 returns custom plain obj (override=true, instanceof Point=false).
        // 888 returns primitive 42 -> JS ignores primitive and returns `this` (x=888, y=889, instanceof Point=true)!
        assert!(s.starts_with("-1|-2|true|false|888|889|false|true|"), "unexpected: {s}");
    });
}

#[test]
fn sec_d_14_micro_inline_construct_throws_at_iter_777() {
    let src = r#"
        function Widget(id, tag) {
            this.id = id;
            this.tag = tag;
            this.weight = (id * 3 + 1) | 0;
            if (id === 777) {
                throw new Error("bad-widget-" + id);
            }
        }
        function buildWidgets(n) {
            let okCount = 0;
            let sum = 0;
            let errMsg = "none";
            for (let i = 0; i < n; i++) {
                try {
                    const w = new Widget(i, "w");
                    okCount++;
                    sum = (sum + w.weight) | 0;
                } catch (e) {
                    errMsg = e.message;
                }
            }
            return okCount + "|" + errMsg + "|" + sum;
        }
        buildWidgets(1200);
    "#;
    assert_five_tiers_str("sec_d_14", src, |s| {
        assert!(s.starts_with("1199|bad-widget-777|"), "unexpected: {s}");
    });
}

#[test]
fn sec_d_15_callee_return_type_polymorphic_storm_at_iter_777() {
    let src = r#"
        function storm(i) {
            if (i < 777) return (i * 2 + 1) | 0;
            if (i === 777) return 1.5;
            if (i === 778) return -0.0;
            if (i === 779) return NaN;
            if (i === 780) return "hello";
            if (i === 781) return { v: 9 };
            if (i === 782) return 12345678901234567890n;
            if (i === 783) return undefined;
            if (i === 784) return null;
            return true;
        }
        function fmt(v) {
            if (Object.is(v, -0)) return "-0";
            if (typeof v === "number" && Number.isNaN(v)) return "NaN";
            if (typeof v === "bigint") return v.toString() + "n";
            if (v === null) return "null";
            if (typeof v === "object") return "obj:" + v.v;
            return typeof v + ":" + String(v);
        }
        let warmSum = 0;
        const log = [];
        for (let i = 0; i < 786; i++) {
            const r = storm(i);
            if (i < 777) warmSum += r;
            else log.push(fmt(r));
        }
        warmSum + "|" + log.join(",");
    "#;
    assert_five_tiers_str("sec_d_15", src, |s| {
        assert!(
            s.ends_with("|number:1.5,-0,NaN,string:hello,obj:9,12345678901234567890n,undefined:undefined,null,boolean:true"),
            "unexpected: {s}"
        );
    });
}

#[test]
fn sec_d_16_reassigned_global_and_upvalue_fn_at_iter_777() {
    let src = r#"
        var globalFn = function(x) { return x + 1; };
        function runReassign() {
            let upvalFn = function(x) { return x * 2; };
            function loopCall(n) {
                let sum = 0;
                let at776 = 0;
                let at777 = 0;
                for (let i = 0; i < n; i++) {
                    if (i === 777) {
                        globalFn = function(x) { return x * 10; };
                        upvalFn = function(x) { return x + 1000; };
                    }
                    const r = globalFn(i) + upvalFn(i);
                    if (i === 776) at776 = r;
                    if (i === 777) at777 = r;
                    sum += r;
                }
                return at776 + "|" + at777 + "|" + sum;
            }
            return loopCall(1200);
        }
        runReassign();
    "#;
    assert_five_tiers_str("sec_d_16", src, |s| {
        // 776: (776+1) + (776*2) = 777 + 1552 = 2329
        // 777: (777*10) + (777+1000) = 7770 + 1777 = 9547
        assert!(s.starts_with("2329|9547|"), "unexpected: {s}");
    });
}

#[test]
fn sec_d_17_mutual_recursion_hot_even_odd_with_mixed_return() {
    let src = r#"
        function stepA(n, acc) {
            if (n <= 0) return acc;
            if (n === 19 && acc === 0) return "hit19";
            return stepB(n - 1, acc + n);
        }
        function stepB(n, acc) {
            if (n <= 0) return acc + 0.5;
            return stepA(n - 1, acc + n * 2);
        }
        let numSum = 0;
        for (let i = 0; i < 800; i++) {
            numSum += stepA(10 + (i & 3), 1);
        }
        const r19 = stepA(19, 0);
        const rOdd = stepA(7, 1);
        const rEven = stepA(8, 1);
        [numSum, r19, rOdd, rEven].join("|");
    "#;
    assert_five_tiers_str("sec_d_17", src, |s| {
        // stepA(7, 1): 7->stepB(6,8)->stepA(5,20)->stepB(4,25)->stepA(3,33)->stepB(2,36)->stepA(1,40)->stepB(0,41) => 41.5
        // stepA(8, 1): 8->B(7,9)->A(6,23)->B(5,29)->A(4,39)->B(3,43)->A(2,49)->B(1,51)->A(0,53) => 53
        assert!(s.ends_with("|hit19|41.5|53"), "unexpected: {s}");
    });
}

#[test]
fn sec_d_18_direct_recursion_accumulator_and_mixed_return_types() {
    let src = r#"
        function walk(n, acc, mode) {
            if (n === 0) {
                if (mode === 0) return acc;
                if (mode === 1) return acc + 0.25;
                if (mode === 2) return 0 * -1;
                return "done:" + acc;
            }
            return walk(n - 1, acc + n, mode);
        }
        let warm = 0;
        for (let i = 0; i < 800; i++) {
            warm += walk(12, 0, 0);
        }
        const m0 = walk(12, 0, 0);
        const m1 = walk(12, 0, 1);
        const m2 = walk(12, 0, 2);
        const m3 = walk(12, 0, 3);
        [warm, m0, m1, Object.is(m2, -0), m3].join("|");
    "#;
    assert_five_tiers_str("sec_d_18", src, |s| {
        // sum(1..12) = 78; 800 * 78 = 62400
        assert_eq!(s, "62400|78|78.25|true|done:78");
    });
}

#[test]
fn sec_d_19_megamorphic_method_call_with_getter_returning_function() {
    let src = r#"
        function callMethod(o, x) {
            return o.fn(x);
        }
        const objs = [
            { a: 1, tag: 10, fn(x) { return this.tag + x; } },
            { b: 2, tag: 20, fn(x) { return this.tag + x * 2; } },
            { c: 3, tag: 30, fn(x) { return this.tag + x * 3; } },
            { d: 4, tag: 40, fn(x) { return this.tag + x * 4; } },
            { e: 5, tag: 50, fn(x) { return this.tag + x * 5; } },
        ];
        let getterHits = 0;
        const getterObj = { f: 6, tag: 60 };
        Object.defineProperty(getterObj, "fn", {
            get() {
                getterHits++;
                const bonus = getterHits;
                return function(x) {
                    return this.tag + x * 6 + bonus;
                };
            },
        });
        objs.push(getterObj);

        let sum = 0;
        for (let i = 0; i < 1200; i++) {
            sum += callMethod(objs[i % objs.length], i & 3);
        }
        // getterObj runs 1200 / 6 = 200 times!
        getterHits + "|" + sum;
    "#;
    assert_five_tiers_str("sec_d_19", src, |s| {
        assert!(s.starts_with("200|"), "unexpected: {s}");
    });
}

#[test]
fn sec_d_20_arguments_and_variadic_caller_dispatching_hot_ic() {
    let src = r#"
        function invoke3(fn, a, b, c) {
            return fn(a, b, c);
        }
        function fixed(a, b, c) {
            return a + b * 2 + c * 3;
        }
        function usesArguments() {
            let s = arguments.length * 100;
            for (let i = 0; i < arguments.length; i++) s += arguments[i];
            return s;
        }
        function usesRest(...xs) {
            let s = xs.length * 1000;
            for (let i = 0; i < xs.length; i++) s += xs[i] * (i + 1);
            return s;
        }
        let sum = 0;
        let at699 = 0;
        let at700 = 0;
        let at900 = 0;
        for (let i = 0; i < 1100; i++) {
            const fn = i < 700 ? fixed : (i < 900 ? usesArguments : usesRest);
            const r = invoke3(fn, i & 7, (i + 1) & 7, (i + 2) & 7);
            if (i === 699) at699 = r;
            if (i === 700) at700 = r;
            if (i === 900) at900 = r;
            sum += r;
        }
        [at699, at700, at900, sum].join("|");
    "#;
    assert_five_tiers_str("sec_d_20", src, |s| {
        // 699: 699&7=3, 700&7=4, 701&7=5 => fixed: 3+8+15=26
        // 700: 4, 5, 6 => usesArguments: 300 + 15 = 315
        // 900: 900&7=4, 5, 6 => usesRest: 3000 + 4*1 + 5*2 + 6*3 = 3032
        assert!(s.starts_with("26|315|3032|"), "unexpected: {s}");
    });
}

// ============================================================================
// SECTION E (15 tests): Numeric, Bitwise, Overflow, -0, NaN & Type Deopt
// ============================================================================

#[test]
fn sec_e_01_neg_zero_preservation_all_arithmetic_ops() {
    let src = r#"
        function checkNegZeros(z, negOne, five) {
            const r1 = z * negOne;
            const r2 = negOne * z;
            const r3 = (-0) + (-0);
            const r4 = (-0) - z;
            const r5 = z / negOne;
            const r6 = (-0) % five;
            const r7 = -z;
            const r8 = Math.min(z, -0);
            const r9 = Math.max(-0, z);
            const r10 = Math.max(-0, -0);
            let mask = 0;
            if (Object.is(r1, -0) && (1 / r1) === -Infinity) mask |= 1;
            if (Object.is(r2, -0) && (1 / r2) === -Infinity) mask |= 2;
            if (Object.is(r3, -0) && (1 / r3) === -Infinity) mask |= 4;
            if (Object.is(r4, -0) && (1 / r4) === -Infinity) mask |= 8;
            if (Object.is(r5, -0) && (1 / r5) === -Infinity) mask |= 16;
            if (Object.is(r6, -0) && (1 / r6) === -Infinity) mask |= 32;
            if (Object.is(r7, -0) && (1 / r7) === -Infinity) mask |= 64;
            if (Object.is(r8, -0) && (1 / r8) === -Infinity) mask |= 128;
            // Math.max(-0, +0) MUST be +0 (NOT -0!), while Math.max(-0, -0) MUST be -0!
            if (Object.is(r9, 0) && (1 / r9) === Infinity) mask |= 256;
            if (Object.is(r10, -0) && (1 / r10) === -Infinity) mask |= 512;
            return mask;
        }
        // Warm up with non-zero inputs first, then hammer with zero / -0!
        let warmOk = 0;
        for (let i = 1; i <= 600; i++) {
            warmOk += checkNegZeros(i, -1, 5);
        }
        let allPass = 0;
        let lastMask = 0;
        for (let i = 0; i < 800; i++) {
            lastMask = checkNegZeros(0, -1, 5);
            if (lastMask === 1023) allPass++;
        }
        warmOk + "|" + lastMask + "|" + allPass;
    "#;
    assert_five_tiers_str("sec_e_01", src, |s| {
        assert!(s.ends_with("|1023|800"), "unexpected: {s}");
    });
}

#[test]
fn sec_e_02_neg_zero_raw_return_bits_and_sign_inversion_loop() {
    let src = r#"
        function produceNegZero(n, mul) {
            let acc = 0;
            for (let i = 0; i < n; i++) {
                const v = (i === n - 1) ? 0 : (i & 7);
                acc = v * mul;
            }
            return acc;
        }
        let r = 0;
        for (let it = 0; it < 700; it++) {
            r = produceNegZero(16, -1);
        }
        r;
    "#;
    // Exact IEEE-754 bit check for `-0.0` (`0x8000_0000_0000_0000`) across ALL 5 tiers!
    assert_five_tiers_exact_num("sec_e_02", src, -0.0);
}

#[test]
fn sec_e_03_i32_min_div_mod_mul_neg_sub_overflow() {
    let src = r#"
        function i32MinOps(x, y) {
            const d = x / y;
            const m = x % y;
            const p = x * y;
            const neg = -x;
            const sub1 = x - 1;
            const dbl = x + x;
            return [
                d,
                Object.is(m, -0) ? "-0" : String(m),
                p,
                neg,
                sub1,
                dbl,
            ].join(",");
        }
        // Warm 700 calls on small i32 inputs to trigger integer speculation!
        let warmLast = "";
        for (let i = 1; i <= 700; i++) {
            warmLast = i32MinOps(i * 4, -2);
        }
        const MIN = -2147483648;
        let res = "";
        for (let i = 0; i < 400; i++) {
            res = i32MinOps(MIN, -1);
        }
        warmLast + "|" + res;
    "#;
    assert_five_tiers_str("sec_e_03", src, |s| {
        assert!(
            s.ends_with("|2147483648,-0,2147483648,2147483648,-2147483649,-4294967296"),
            "unexpected: {s}"
        );
    });
}

#[test]
fn sec_e_04_i32_max_add_mul_square_and_loop_counter_crossing_i32_max() {
    let src = r#"
        function i32MaxOps(x) {
            const plus1 = x + 1;
            const times2 = x * 2;
            const sq = x * x;
            return plus1 + "|" + times2 + "|" + sq;
        }
        for (let i = 0; i < 700; i++) {
            i32MaxOps(i);
        }
        const MAX = 2147483647;
        let maxOut = "";
        for (let i = 0; i < 300; i++) {
            maxOut = i32MaxOps(MAX);
        }
        // Induction variable crossing i32::MAX into f64!
        function crossBoundary(start, end) {
            let count = 0;
            let last = 0;
            for (let i = start; i <= end; i++) {
                count++;
                last = i;
            }
            return count + "|" + last;
        }
        for (let it = 0; it < 200; it++) {
            crossBoundary(0, 10);
        }
        const crossed = crossBoundary(2147483000, 2147484200);
        maxOut + "||" + crossed;
    "#;
    assert_five_tiers_str("sec_e_04", src, |s| {
        // 2147484200 - 2147483000 + 1 = 1201
        // IEEE-754 f64 shortest decimal (ECMA-262 Number::toString) for (2^31 - 1)^2 is 4611686014132420600.
        assert_eq!(s, "2147483648|4294967294|4611686014132420600||1201|2147484200");
    });
}

#[test]
fn sec_e_05_shifts_shl_shr_ushr_edge_counts_and_unsigned_f64_promotion() {
    let src = r#"
        function shiftSuite(x, s0, s31, s32, s33, sNeg1) {
            const a = x << s0;
            const b = x << s31;
            const c = x << s32;
            const d = x << s33;
            const e = x << sNeg1;
            const f = x >> s31;
            const g = x >>> 0;
            const h = x >>> 1;
            // Constant shift forms alongside dynamic shift forms:
            const c1 = (x << 32) === (x << 0);
            const c2 = (x << -1) === (x << 31);
            const c3 = ((-1) >>> 0) === 4294967295;
            const c4 = ((-1) >>> 1) === 2147483647;
            return [a, b, c, d, e, f, g, h, c1, c2, c3, c4].join(",");
        }
        for (let i = 0; i < 700; i++) {
            shiftSuite(i + 1, 0, 31, 32, 33, -1);
        }
        const rNeg1 = shiftSuite(-1, 0, 31, 32, 33, -1);
        const rMin = shiftSuite(-2147483648, 0, 31, 32, 33, -1);
        const rPos = shiftSuite(5, 0, 31, 32, 33, -1);
        rNeg1 + "|" + rMin + "|" + rPos;
    "#;
    assert_five_tiers_str("sec_e_05", src, |s| {
        assert_eq!(
            s,
            "-1,-2147483648,-1,-2,-2147483648,-1,4294967295,2147483647,true,true,true,true|\
-2147483648,0,-2147483648,0,0,-1,2147483648,1073741824,true,true,true,true|\
5,-2147483648,5,10,-2147483648,0,5,2,true,true,true,true"
        );
    });
}

#[test]
fn sec_e_06_bitor_zero_and_ushr_zero_on_giant_floats_nan_inf() {
    let src = r#"
        function toI32(x) { return x | 0; }
        function toU32(x) { return x >>> 0; }
        for (let i = -350; i < 350; i++) {
            toI32(i);
            toU32(i);
        }
        const inputs = [
            Math.pow(2, 53),
            1e20,
            -1e20,
            NaN,
            Infinity,
            -Infinity,
            -0.9,
            0.9,
            -0.0,
            2147483648.9,
            -2147483649.1,
            4294967296.5,
            4294967297.9,
        ];
        const i32Out = [];
        const u32Out = [];
        for (let i = 0; i < inputs.length; i++) {
            const v = inputs[i];
            const ri = toI32(v);
            const ru = toU32(v);
            i32Out.push(Object.is(ri, -0) ? "-0" : String(ri));
            u32Out.push(Object.is(ru, -0) ? "-0" : String(ru));
        }
        i32Out.join(",") + "|" + u32Out.join(",");
    "#;
    assert_five_tiers_str("sec_e_06", src, |s| {
        // 1e20 = 5^20 * 2^20 is exact in f64; (5^20 mod 4096) << 20 = 1585 << 20 = 1661992960!
        assert_eq!(
            s,
            "0,1661992960,-1661992960,0,0,0,0,0,0,-2147483648,2147483647,0,1|0,1661992960,2632974336,0,0,0,0,0,0,2147483648,2147483647,0,1"
        );
    });
}

#[test]
fn sec_e_07_nan_all_eight_comparisons_in_hot_speculative_branches() {
    let src = r#"
        function cmpAll(a, b) {
            let bits = 0;
            if (a < b) bits |= 1;
            if (a <= b) bits |= 2;
            if (a > b) bits |= 4;
            if (a >= b) bits |= 8;
            if (a == b) bits |= 16;
            if (a === b) bits |= 32;
            if (a != b) bits |= 64;
            if (a !== b) bits |= 128;
            // `!(a < b)` MUST be true for NaN, while `a >= b` MUST be false!
            if (!(a < b)) bits |= 256;
            if (!(a <= b)) bits |= 512;
            return bits;
        }
        let warmSum = 0;
        for (let i = 0; i < 700; i++) {
            warmSum += cmpAll(i & 7, (i + 2) & 7);
        }
        // Now inject NaN on lhs, rhs, and both!
        const m1 = cmpAll(NaN, 5);
        const m2 = cmpAll(5, NaN);
        const m3 = cmpAll(NaN, NaN);
        const m4 = cmpAll(-0.0, 0.0);
        [warmSum, m1, m2, m3, m4].join("|");
    "#;
    assert_five_tiers_str("sec_e_07", src, |s| {
        // For NaN: != (64), !== (128), !(a<b) (256), !(a<=b) (512) => 64+128+256+512 = 960!
        // For (-0, +0): <= (2), >= (8), == (16), === (32), !(a<b) (256) => 2+8+16+32+256 = 314!
        assert!(s.ends_with("|960|960|960|314"), "unexpected: {s}");
    });
}

#[test]
fn sec_e_08_unboxed_accumulator_type_cascade_i32_f64_nan_string() {
    let src = r#"
        function cascadeLoop(n) {
            let acc = 0;
            let s500 = "";
            let s501 = "";
            let s600 = "";
            let s700 = "";
            for (let i = 0; i < n; i++) {
                if (i < 500) {
                    acc = acc + 3;
                } else if (i === 500) {
                    s500 = typeof acc + ":" + acc;
                    acc = acc + 0.5;
                    s501 = typeof acc + ":" + acc;
                } else if (i < 600) {
                    acc = acc + 0.25;
                } else if (i === 600) {
                    acc = acc * (0 / 0);
                    s600 = typeof acc + ":" + Number.isNaN(acc);
                } else if (i < 700) {
                    acc = acc + 1;
                } else if (i === 700) {
                    acc = acc + "!";
                    s700 = typeof acc + ":" + acc;
                } else if (i < 705) {
                    acc = acc + "x";
                }
            }
            return [s500, s501, s600, s700, typeof acc, acc].join("|");
        }
        cascadeLoop(1200);
    "#;
    assert_five_tiers_str("sec_e_08", src, |s| {
        // 500 iters * 3 = 1500; +0.5 => 1500.5; *NaN => NaN; +"!" => "NaN!"; +4*"x" => "NaN!xxxx"
        assert_eq!(s, "number:1500|number:1500.5|number:true|string:NaN!|string|NaN!xxxx");
    });
}

#[test]
fn sec_e_09_math_imul_clz32_fround_hot_loop_edge_cases() {
    let src = r#"
        function mathBitKernel(a, b) {
            const im = Math.imul(a, b);
            const cz = Math.clz32(a);
            const fr = Math.fround(a);
            return [
                Object.is(im, -0) ? "-0" : String(im),
                cz,
                Object.is(fr, -0) ? "-0" : String(fr),
            ].join(",");
        }
        for (let i = 1; i <= 700; i++) {
            mathBitKernel(i, i + 3);
        }
        const pairs = [
            [-0, 5],
            [NaN, 3],
            [Infinity, 2],
            [-Infinity, -2],
            [-2147483648, -1],
            [2147483647, 2147483647],
            [4294967295, 5],
            [0, 0],
            [1.337, 2],
            [1e39, 1],
        ];
        const out = [];
        for (let i = 0; i < pairs.length; i++) {
            out.push(mathBitKernel(pairs[i][0], pairs[i][1]));
        }
        out.join("|");
    "#;
    assert_five_tiers_str("sec_e_09", src, |s| {
        // -0: imul=0, clz32=32, fround=-0
        // -2147483648 * -1 mod 2^32 = -2147483648, clz32=0, fround=-2147483648
        // 1e39 overflows f32 -> Infinity!
        assert!(s.starts_with("0,32,-0|0,32,NaN|0,32,Infinity|0,32,-Infinity|-2147483648,0,-2147483648|1,1,2147483648|-5,0,4294967296|0,32,0|"), "unexpected: {s}");
        assert!(s.ends_with(",Infinity"), "unexpected: {s}");
    });
}

#[test]
fn sec_e_10_math_floor_ceil_round_trunc_abs_sqrt_pow_edge_cases() {
    let src = r#"
        function fmt(v) {
            if (Object.is(v, -0)) return "-0";
            if (Number.isNaN(v)) return "NaN";
            return String(v);
        }
        function mathAll(x) {
            return [
                fmt(Math.floor(x)),
                fmt(Math.ceil(x)),
                fmt(Math.round(x)),
                fmt(Math.trunc(x)),
                fmt(Math.abs(x)),
                fmt(Math.sqrt(x)),
            ].join(",");
        }
        for (let i = 1; i <= 700; i++) {
            mathAll(i * 0.25);
        }
        const probes = [-0.0, -0.5, -0.1, 0.5, NaN, Infinity, -Infinity, -2147483648];
        const rows = [];
        for (let i = 0; i < probes.length; i++) {
            rows.push(mathAll(probes[i]));
        }
        function powEdge(a, b) {
            return fmt(Math.pow(a, b));
        }
        for (let i = 1; i <= 700; i++) powEdge(2, i & 7);
        const pows = [
            powEdge(-1, Infinity),
            powEdge(1, NaN),
            powEdge(-0, -1),
            powEdge(-0, -2),
            powEdge(-0, 3),
            powEdge(-0, 2),
        ];
        rows.join("|") + "||" + pows.join(",");
    "#;
    assert_five_tiers_str("sec_e_10", src, |s| {
        // -0: floor=-0, ceil=-0, round=-0, trunc=-0, abs=0, sqrt=-0
        // -0.5: floor=-1, ceil=-0, round=-0, trunc=-0, abs=0.5, sqrt=NaN
        assert!(s.starts_with("-0,-0,-0,-0,0,-0|-1,-0,-0,-0,0.5,NaN|-1,-0,-0,-0,0.1,NaN|"), "unexpected: {s}");
        assert!(s.ends_with("||NaN,NaN,-Infinity,Infinity,-0,0"), "unexpected: {s}");
    });
}

#[test]
fn sec_e_11_high_register_pressure_16_i32_and_10_f64_cyclic_perm() {
    let src = r#"
        function highPressure(n) {
            let i0 = 1, i1 = 2, i2 = 3, i3 = 4, i4 = 5, i5 = 6, i6 = 7, i7 = 8;
            let i8 = 9, i9 = 10, i10 = 11, i11 = 12, i12 = 13, i13 = 14, i14 = 15, i15 = 16;
            let f0 = 0.25, f1 = 0.5, f2 = 0.75, f3 = 1.25, f4 = 1.5;
            let f5 = 1.75, f6 = 2.25, f7 = 2.5, f8 = 2.75, f9 = 3.25;

            for (let k = 0; k < n; k++) {
                // 16-way cyclic integer permutation + XOR/add mixing
                const ti = i0;
                i0 = (i1 + (k & 7)) | 0;
                i1 = (i2 ^ 3) | 0;
                i2 = (i3 + 1) | 0;
                i3 = (i4 - 1) | 0;
                i4 = (i5 + i6) | 0;
                i5 = (i6 ^ i7) | 0;
                i6 = (i7 + 2) | 0;
                i7 = (i8 - 2) | 0;
                i8 = (i9 + (k & 3)) | 0;
                i9 = (i10 ^ 5) | 0;
                i10 = (i11 + 3) | 0;
                i11 = (i12 - 3) | 0;
                i12 = (i13 + i14) | 0;
                i13 = (i14 ^ i15) | 0;
                i14 = (i15 + 1) | 0;
                i15 = (ti ^ (k & 15)) | 0;

                // 10-way cyclic f64 permutation with branch
                const tf = f0;
                if ((k & 1) === 0) {
                    f0 = f1 + 0.125;
                    f1 = f2 - 0.125;
                    f2 = f3 + 0.25;
                    f3 = f4 - 0.25;
                    f4 = f5;
                    f5 = f6 + 0.5;
                    f6 = f7 - 0.5;
                    f7 = f8;
                    f8 = f9;
                    f9 = tf;
                } else {
                    f0 = f2;
                    f2 = f4;
                    f4 = f6;
                    f6 = f8;
                    f8 = tf;
                    const tf1 = f1;
                    f1 = f3;
                    f3 = f5;
                    f5 = f7;
                    f7 = f9;
                    f9 = tf1;
                }
            }
            const iSum = (i0 + i1 + i2 + i3 + i4 + i5 + i6 + i7 + i8 + i9 + i10 + i11 + i12 + i13 + i14 + i15) | 0;
            const fSum = f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8 + f9;
            return iSum + "|" + fSum + "|" + i0 + "|" + i15 + "|" + f0 + "|" + f9;
        }
        highPressure(1500);
    "#;
    assert_five_tiers_str("sec_e_11", src, |s| {
        // Notice fSum is invariant! Sum(0.25..3.25) = 16.75; every +0.125/-0.125, +0.25/-0.25, +0.5/-0.5 cancels exactly!
        let parts: Vec<&str> = s.split('|').collect();
        assert_eq!(parts.len(), 6);
        assert_eq!(parts[1], "16.75", "floating-point spill/perm corrupted invariant sum: {s}");
    });
}

#[test]
fn sec_e_12_modulo_negative_dividends_and_divisors_and_float_mod() {
    let src = r#"
        function modPair(a, b) {
            const r = a % b;
            return Object.is(r, -0) ? "-0" : (Number.isNaN(r) ? "NaN" : String(r));
        }
        for (let i = 1; i <= 700; i++) {
            modPair(i * 3 + 1, (i & 7) + 1);
        }
        const cases = [
            [7, 3],
            [-7, 3],
            [7, -3],
            [-7, -3],
            [-4, 2],
            [-4, -2],
            [4, -2],
            [5, 0],
            [Infinity, 3],
            [5, Infinity],
            [-5, Infinity],
            [5.5, 2.25],
            [-5.5, 2.25],
        ];
        const out = [];
        for (let i = 0; i < cases.length; i++) {
            out.push(modPair(cases[i][0], cases[i][1]));
        }
        out.join("|");
    "#;
    assert_five_tiers_str("sec_e_12", src, |s| {
        assert_eq!(s, "1|-1|1|-1|-0|-0|0|NaN|NaN|5|-5|1|-1");
    });
}

#[test]
fn sec_e_13_bitwise_not_and_or_xor_deopt_from_i32_to_float_and_string() {
    let src = r#"
        function bitMix(a, b) {
            return [(~a), (a & b), (a | b), (a ^ b)].join(",");
        }
        for (let i = 0; i < 700; i++) {
            bitMix(i, i ^ 0x55);
        }
        const obj = { valueOf() { return 0x12345678; } };
        const probes = [
            [2147483648, 0xff],
            [-2147483649, 0xff],
            ["42", "15"],
            [null, undefined],
            [true, false],
            [NaN, Infinity],
            [obj, 0x0f0f0f0f],
        ];
        const out = [];
        for (let i = 0; i < probes.length; i++) {
            out.push(bitMix(probes[i][0], probes[i][1]));
        }
        out.join("|");
    "#;
    assert_five_tiers_str("sec_e_13", src, |s| {
        assert!(
            s.starts_with("2147483647,0,-2147483393,-2147483393|-2147483648,255,2147483647,2147483392|-43,10,47,37|-1,0,0,0|-2,0,1,1|-1,0,0,0|"),
            "unexpected: {s}"
        );
    });
}

#[test]
fn sec_e_14_exponentiation_and_division_by_zero_sign_bits() {
    let src = r#"
        function fmt(v) {
            if (Object.is(v, -0)) return "-0";
            if (Number.isNaN(v)) return "NaN";
            return String(v);
        }
        function divOp(a, b) { return a / b; }
        function powOp(a, b) { return a ** b; }
        for (let i = 1; i <= 700; i++) {
            divOp(i * 6, 3);
            powOp(2, i & 7);
        }
        const divs = [
            fmt(divOp(1, 0)),
            fmt(divOp(-1, 0)),
            fmt(divOp(1, -0)),
            fmt(divOp(-1, -0)),
            fmt(divOp(0, 0)),
            fmt(divOp(-0, 5)),
        ];
        const pows = [
            fmt(powOp(-0, 3)),
            fmt(powOp(-0, 2)),
            fmt(powOp(-0, -3)),
            fmt(powOp(-0, -2)),
            fmt(powOp(-2, 3)),
            fmt(powOp(0, 0)),
        ];
        divs.join(",") + "|" + pows.join(",");
    "#;
    assert_five_tiers_str("sec_e_14", src, |s| {
        assert_eq!(s, "Infinity,-Infinity,-Infinity,Infinity,NaN,-0|-0,0,-Infinity,Infinity,-8,1");
    });
}

#[test]
fn sec_e_15_mixed_type_comparison_coercion_after_numeric_warmup() {
    let src = r#"
        function mixedCmp(a, b) {
            return [a == b, a != b, a < b, a <= b, a > b, a >= b].map((x) => x ? "1" : "0").join("");
        }
        for (let i = 0; i < 700; i++) {
            mixedCmp(i & 7, (i + 1) & 7);
        }
        const pairs = [
            ["10", 10],
            ["9", "10"],
            [null, undefined],
            [null, 0],
            [false, -0],
            ["", 0],
            [NaN, NaN],
            ["0x10", 16],
        ];
        const out = [];
        for (let i = 0; i < pairs.length; i++) {
            out.push(mixedCmp(pairs[i][0], pairs[i][1]));
        }
        out.join("|");
    "#;
    assert_five_tiers_str("sec_e_15", src, |s| {
        // ["10", 10]: ==1, !=0, <0, <=1, >0, >=1 => 100101
        // ["9", "10"]: lex "9" > "10" => ==0, !=1, <0, <=0, >1, >=1 => 010011
        // [null, undefined]: ==1, !=0, <0 (0<NaN=false), <=0, >0, >=0 => 100000
        // [null, 0]: ==0, !=1, <0, <=1, >0, >=1 => 010101
        // [false, -0]: ==1, !=0, <0, <=1, >0, >=1 => 100101
        // ["", 0]: ==1, !=0, <0, <=1, >0, >=1 => 100101
        // [NaN, NaN]: ==0, !=1, <0, <=0, >0, >=0 => 010000
        // ["0x10", 16]: ==1, !=0, <0, <=1, >0, >=1 => 100101
        assert_eq!(s, "100101|010011|100000|010101|100101|100101|010000|100101");
    });
}

// ============================================================================
// SECTION F (15 tests): OSR (On-Stack Replacement) & FrontierCut (try/catch)
// ============================================================================

#[test]
fn sec_f_01_osr_first_call_15000_iters_i32_f64_str_obj() {
    let src = r#"
        function osrFirstCall() {
            let iAcc = 0;
            let fAcc = 0.0;
            let sAcc = "start";
            const box = { sum: 0, last: -1 };
            for (let i = 0; i < 15000; i++) {
                iAcc = (iAcc + (i & 31)) | 0;
                fAcc += (i & 7) * 0.25;
                if ((i & 255) === 0) {
                    sAcc = "k" + i;
                }
                box.sum = (box.sum + (i & 15)) | 0;
                box.last = i;
            }
            return [iAcc, fAcc, sAcc, box.sum, box.last].join("|");
        }
        // Single invocation only -> forces OSR mid-first-call!
        osrFirstCall();
    "#;
    assert_five_tiers_str("sec_f_01", src, |s| {
        // 15000 / 8 = 1875 full cycles of (0..7)*0.25 = 28*0.25 = 7.0 => fAcc = 1875 * 7 = 13125
        // Last i divisible by 256 below 15000: floor(14999/256)*256 = 58 * 256 = 14848
        assert!(s.contains("|13125|k14848|"), "unexpected: {s}");
        assert!(s.ends_with("|14999"), "unexpected: {s}");
    });
}

#[test]
fn sec_f_02_osr_open_upvalues_captured_before_mutated_inside_and_after() {
    let src = r#"
        function osrOpenUpvalues() {
            let u1 = 10;
            let u2 = 20;
            const readUv = () => u1 + ":" + u2;
            const bumpUv = (k) => {
                u1 = (u1 + k) | 0;
                u2 = (u2 + k * 2) | 0;
            };
            const snapBefore = readUv();
            let acc = 0;
            for (let i = 0; i < 15000; i++) {
                u1 = (u1 + 1) | 0;
                if ((i & 3) === 0) u2 = (u2 + 3) | 0;
                if (i === 14990) bumpUv(100);
                acc = (acc + (u1 & 7) + (u2 & 7)) | 0;
            }
            const snapMid = readUv();
            u1 += 5;
            u2 += 7;
            const snapAfter = readUv();
            return [snapBefore, snapMid, snapAfter, acc].join("|");
        }
        osrOpenUpvalues();
    "#;
    assert_five_tiers_str("sec_f_02", src, |s| {
        // u1: 10 + 15000 + 100 = 15110; after +5 => 15115
        // u2: 20 + 3750*3 + 200 = 11470; after +7 => 11477
        assert!(s.starts_with("10:20|15110:11470|15115:11477|"), "unexpected: {s}");
    });
}

#[test]
fn sec_f_03_osr_try_catch_finally_throw_at_iter_14999() {
    let caught_src = r#"
        function osrTryCatch() {
            let acc = 0;
            let caught = "none";
            let cleaned = 0;
            try {
                for (let i = 0; i < 15000; i++) {
                    acc = (acc + (i & 15)) | 0;
                    if (i === 14999) {
                        throw new Error("osr-boom");
                    }
                }
            } catch (e) {
                caught = e.name + ":" + e.message + ":" + acc;
            } finally {
                cleaned = acc * 2 + 1;
            }
            return caught + "|" + cleaned + "|" + acc;
        }
        osrTryCatch();
    "#;
    assert_five_tiers_str("sec_f_03_caught", caught_src, |s| {
        assert!(s.starts_with("Error:osr-boom:"), "unexpected: {s}");
    });

    // Also verify uncaught exception thrown directly out of an OSR-compiled 15,000-iter loop!
    let uncaught_src = r#"
        function osrUncaught() {
            let acc = 0;
            for (let i = 0; i < 15000; i++) {
                acc = (acc + (i & 7)) | 0;
                if (i === 14999) {
                    throw new Error("osr-uncaught-boom-" + acc);
                }
            }
            return acc;
        }
        osrUncaught();
    "#;
    assert_five_tiers_throws("sec_f_03_uncaught", uncaught_src, "osr-uncaught-boom-");
}

#[test]
fn sec_f_04_osr_early_break_and_early_return_from_hot_loop() {
    let src = r#"
        function osrBreak() {
            let a = 1, b = 2, c = 3, d = 0.5;
            let stoppedAt = -1;
            for (let i = 0; i < 15000; i++) {
                a = (a + 1) | 0;
                b = (b + (i & 3)) | 0;
                c = (c ^ (i & 15)) | 0;
                d += 0.25;
                if (i === 12345) {
                    stoppedAt = i;
                    break;
                }
            }
            return [stoppedAt, a, b, c, d].join(",");
        }
        function osrReturn() {
            let x = 0;
            let y = 1.0;
            const o = { hit: 0 };
            for (let i = 0; i < 15000; i++) {
                x = (x + 2) | 0;
                y += 0.5;
                o.hit = i;
                if (i === 11111) {
                    return [i, x, y, o.hit].join(",");
                }
            }
            return "unreachable";
        }
        osrBreak() + "|" + osrReturn();
    "#;
    assert_five_tiers_str("sec_f_04", src, |s| {
        // osrBreak: 12346 iters (0..=12345) -> a=12347, d=0.5 + 12346*0.25 = 3087
        // osrReturn: 11112 iters (0..=11111) -> x=22224, y=1.0 + 11112*0.5 = 5557, o.hit=11111
        assert!(s.contains("|11111,22224,5557,11111"), "unexpected: {s}");
        assert!(s.starts_with("12345,12347,"), "unexpected: {s}");
    });
}

#[test]
fn sec_f_05_osr_nested_loops_labeled_break_outer_and_return() {
    let src = r#"
        function nestedBreakOuter() {
            let outerCnt = 0;
            let innerCnt = 0;
            let hitA = -1;
            let hitB = -1;
            outer: for (let a = 0; a < 100; a++) {
                outerCnt++;
                for (let b = 0; b < 500; b++) {
                    innerCnt++;
                    if (a === 42 && b === 333) {
                        hitA = a;
                        hitB = b;
                        break outer;
                    }
                }
            }
            return [outerCnt, innerCnt, hitA, hitB].join(",");
        }
        function nestedReturnInner() {
            let sum = 0;
            for (let a = 0; a < 80; a++) {
                for (let b = 0; b < 400; b++) {
                    sum = (sum + ((a + b) & 7)) | 0;
                    if (a === 37 && b === 299) {
                        return a + ":" + b + ":" + sum;
                    }
                }
            }
            return "never";
        }
        nestedBreakOuter() + "|" + nestedReturnInner();
    "#;
    assert_five_tiers_str("sec_f_05", src, |s| {
        // outerCnt: a=0..=42 => 43; innerCnt: 42*500 + 334 = 21334
        assert!(s.starts_with("43,21334,42,333|37:299:"), "unexpected: {s}");
    });
}

#[test]
fn sec_f_06_osr_second_call_uses_promoted_entry_with_deopt_trigger() {
    let src = r#"
        function osrThenDeopt(n, triggerIdx, injectVal) {
            let acc = 0;
            let seenNegZero = false;
            for (let i = 0; i < n; i++) {
                if (i === triggerIdx) {
                    const tmp = injectVal;
                    if (typeof tmp === "number" && Object.is(tmp, -0)) {
                        seenNegZero = true;
                        acc += 100;
                    } else if (typeof tmp === "string") {
                        acc = acc + tmp.length;
                    } else {
                        acc = acc + tmp;
                    }
                } else {
                    acc = (acc + (i & 15)) | 0;
                }
            }
            return acc + "|" + seenNegZero;
        }
        // Call #1: 15,000 clean integer iterations -> triggers OSR and installs full promoted entry!
        const r1 = osrThenDeopt(15000, -1, 0);
        // Calls #2..#4: hit promoted entry and trigger f64, -0.0, and string deopts mid-loop!
        const r2 = osrThenDeopt(2000, 1500, 0.5);
        const r3 = osrThenDeopt(2000, 1500, -0.0);
        const r4 = osrThenDeopt(2000, 1500, "deopt_payload");
        [r1, r2, r3, r4].join("||");
    "#;
    assert_five_tiers_str("sec_f_06", src, |s| {
        assert!(s.contains("|false||") && s.contains("|true||"), "unexpected: {s}");
    });
}

#[test]
fn sec_f_07_frontier_cut_hot_try_catch_finally_normal_999_throw_1000() {
    let src = r#"
        let cleanupCount = 0;
        let coldRecoveryHits = 0;
        function hotWork(x) {
            let s = 0;
            for (let i = 0; i < 8; i++) s = (s + x + i) | 0;
            return s;
        }
        function coldRecovery(msg, v) {
            coldRecoveryHits++;
            return msg + '#' + v;
        }
        // Non-entry `try/catch/finally` behind an early check -> Tier-3 FrontierCut target!
        function frontierRunner(x, rareThrow) {
            if (x < 0) return -1;
            let out = 0;
            try {
                out = hotWork(x);
                if (rareThrow) {
                    throw new Error("fc-1000");
                }
            } catch (e) {
                out = coldRecovery(e.message, out);
            } finally {
                cleanupCount++;
            }
            return out;
        }
        let normalSum = 0;
        let errAt1000 = "";
        for (let i = 0; i < 1200; i++) {
            const r = frontierRunner(i, i === 999 || i === 1100);
            if (typeof r === "string") errAt1000 = r;
            else normalSum += r;
        }
        [cleanupCount, coldRecoveryHits, errAt1000, normalSum].join("|");
    "#;
    assert_five_tiers_str("sec_f_07", src, |s| {
        // hotWork(1100): 8*1100 + 28 = 8828 => errAt1000 = "fc-1000#8828"
        assert!(s.starts_with("1200|2|fc-1000#8828|"), "unexpected: {s}");
    });
}

#[test]
fn sec_f_08_frontier_cut_try_catch_preserves_all_live_locals_and_objects() {
    let src = r#"
        function liveLocalsAcrossThrow(i, boom) {
            if (i < 0) return "neg";
            const a = i + 1;
            const b = i * 0.5;
            const c = 0 * -1;
            const s = "tag_" + (i & 7);
            const obj = { k: i, m: i + 10 };
            let m1 = 10;
            let m2 = 20;
            let finalTag = "";
            try {
                for (let j = 0; j < 6; j++) {
                    m1 += j;
                    m2 += 2;
                    obj.k += 1;
                    if (boom && j === 4) {
                        throw new RangeError("cut_j4");
                    }
                }
                finalTag = "ok:" + (a + m1 + m2 + obj.k);
            } catch (e) {
                finalTag = [
                    e.name,
                    e.message,
                    a,
                    b,
                    Object.is(c, -0),
                    s,
                    obj.k,
                    obj.m,
                    m1,
                    m2,
                ].join(",");
            } finally {
                obj.m += 100;
            }
            return finalTag + "|" + obj.m;
        }
        let okCount = 0;
        let boomSnap = "";
        for (let i = 0; i < 1200; i++) {
            const r = liveLocalsAcrossThrow(i, i === 1000);
            if (i === 1000) boomSnap = r;
            else if (r.startsWith("ok:")) okCount++;
        }
        okCount + "||" + boomSnap;
    "#;
    assert_five_tiers_str("sec_f_08", src, |s| {
        // At i=1000, throws at j=4 AFTER m1 += 0+1+2+3+4 = +10 (20), m2 += 5*2 = +10 (30), obj.k += 5 (1005)
        // obj.m starts 1010, finally adds 100 -> 1110!
        assert_eq!(s, "1199||RangeError,cut_j4,1001,500,true,tag_0,1005,1010,20,30|1110");
    });
}

#[test]
fn sec_f_09_frontier_cut_nested_try_catch_rethrow_and_finally_override() {
    let src = r#"
        let f1Count = 0;
        let f2Count = 0;
        function nestedFrontier(x, mode) {
            if (x < 0) return "";
            let res = "init";
            try {
                try {
                    if (mode === 1 || mode === 2) {
                        throw new Error("inner_" + x);
                    }
                    res = "norm:" + (x * 2);
                } catch (e) {
                    if (mode === 2) {
                        throw new Error("re:" + e.message);
                    }
                    res = "caught1:" + e.message;
                } finally {
                    f1Count++;
                }
            } catch (e2) {
                res = "caught2:" + e2.message;
            } finally {
                f2Count++;
            }
            return res;
        }
        let normCount = 0;
        let sInner = "";
        let sRethrow = "";
        for (let i = 0; i < 1100; i++) {
            const mode = i === 999 ? 1 : (i === 1000 ? 2 : 0);
            const r = nestedFrontier(i, mode);
            if (mode === 0) normCount++;
            else if (mode === 1) sInner = r;
            else sRethrow = r;
        }
        [normCount, f1Count, f2Count, sInner, sRethrow].join("|");
    "#;
    assert_five_tiers_str("sec_f_09", src, |s| {
        assert_eq!(s, "1098|1100|1100|caught1:inner_999|caught2:re:inner_1000");
    });
}

#[test]
fn sec_f_10_frontier_cut_cold_local_closure_capture_at_iter_1000() {
    let src = r#"
        // Warm path never creates a local-capturing closure; cold branch at iter 1000 hits
        // Tier-3 `FrontierCut` for local-capturing `CreateClosure`!
        function maybeCapture(x, capture) {
            let a = x + 3;
            let b = x * 2;
            let acc = 0;
            for (let j = 0; j < 10; j++) {
                acc = (acc + a + j) | 0;
            }
            if (capture) {
                const fn = () => a + b + acc;
                a += 50;
                return fn;
            }
            return acc + b;
        }
        let sum = 0;
        let capturedFn = null;
        for (let i = 0; i < 1200; i++) {
            const r = maybeCapture(i, i === 1000);
            if (typeof r === "function") capturedFn = r;
            else sum += r;
        }
        // At i=1000: a=1003, b=2000, acc=10*1003 + 45 = 10075; then a += 50 -> 1053.
        // capturedFn() MUST see post-mutation a=1053 => 1053 + 2000 + 10075 = 13128!
        capturedFn() + "|" + sum;
    "#;
    assert_five_tiers_str("sec_f_10", src, |s| {
        assert!(s.starts_with("13128|"), "unexpected: {s}");
    });
}

#[test]
fn sec_f_11_hot_loop_25_case_switch_break_continue_default() {
    let src = r#"
        function switch25(n) {
            let acc = 0;
            let skipped = 0;
            let defHits = 0;
            for (let i = 0; i < n; i++) {
                const k = i % 28;
                switch (k) {
                    case 0: acc += 1; break;
                    case 1: acc += 2; break;
                    case 2: acc += 3; break;
                    case 3: acc += 4; // fallthrough!
                    case 4: acc += 5; break;
                    case 5: skipped++; continue;
                    case 6: acc -= 1; break;
                    case 7: acc += 7; break;
                    case 8: acc += 8; break;
                    case 9: acc += 9; break;
                    case 10: acc += 10; break;
                    case 11: acc += 11; break;
                    case 12: acc += 12; // fallthrough!
                    case 13: acc += 13; break;
                    case 14: skipped++; continue;
                    case 15: acc += 15; break;
                    case 16: acc -= 2; break;
                    case 17: acc += 17; break;
                    case 18: acc += 18; break;
                    case 19: acc += 19; break;
                    case 20: acc += 20; break;
                    case 21: acc += 21; break;
                    case 22: acc += 22; break;
                    case 23: acc += 23; break;
                    case 24: acc += 24; break;
                    default: defHits++; acc += 100; break;
                }
                acc = (acc + 1) | 0;
            }
            return [acc, skipped, defHits].join("|");
        }
        let warm = "";
        for (let it = 0; it < 200; it++) {
            warm = switch25(28);
        }
        const big = switch25(2800);
        warm + "||" + big;
    "#;
    assert_five_tiers_str("sec_f_11", src, |s| {
        // Per 28-iter cycle: cases 5 & 14 skip (2 skipped), cases 25,26,27 hit default (3 defHits).
        // 2800 = 100 cycles => skipped=200, defHits=300!
        assert!(s.ends_with("|200|300"), "unexpected: {s}");
        assert!(s.contains("|2|3||"), "unexpected: {s}");
    });
}

#[test]
fn sec_f_12_hot_loop_string_switch_25_cases_and_default() {
    let src = r#"
        const tags = [];
        for (let i = 0; i < 25; i++) tags.push("k" + i);
        tags.push("unknown", 42, null, undefined);

        function strSwitch25(list, iters) {
            let acc = 0;
            let contHits = 0;
            let defHits = 0;
            for (let i = 0; i < iters; i++) {
                const t = list[i % list.length];
                switch (t) {
                    case "k0": acc += 1; break;
                    case "k1": acc += 2; break;
                    case "k2": acc += 3; break;
                    case "k3": acc += 4; break;
                    case "k4": acc += 5; break;
                    case "k5": contHits++; continue;
                    case "k6": acc += 7; break;
                    case "k7": acc += 8; break;
                    case "k8": acc += 9; break;
                    case "k9": acc += 10; break;
                    case "k10": acc += 11; // fallthrough
                    case "k11": acc += 12; break;
                    case "k12": acc += 13; break;
                    case "k13": acc += 14; break;
                    case "k14": acc += 15; break;
                    case "k15": acc += 16; break;
                    case "k16": acc += 17; break;
                    case "k17": acc += 18; break;
                    case "k18": acc += 19; break;
                    case "k19": acc += 20; break;
                    case "k20": contHits++; continue;
                    case "k21": acc += 22; break;
                    case "k22": acc += 23; break;
                    case "k23": acc += 24; break;
                    case "k24": acc += 25; break;
                    default: defHits++; acc += 50; break;
                }
                acc += 1;
            }
            return [acc, contHits, defHits].join("|");
        }
        for (let it = 0; it < 200; it++) {
            strSwitch25(tags, 29);
        }
        strSwitch25(tags, 1450);
    "#;
    assert_five_tiers_str("sec_f_12", src, |s| {
        // 1450 / 29 = 50 full cycles: contHits = 50*2 = 100; defHits = 50*4 = 200!
        assert!(s.ends_with("|100|200"), "unexpected: {s}");
    });
}

#[test]
fn sec_f_13_40_plus_locals_calls_closures_and_try_catch_tier3() {
    let src = r#"
        function mixHelper(a, b) {
            return ((a * 3 + b * 5) ^ 0x2a) | 0;
        }
        function makeFortyLocalsKernel() {
            let closedBias = 11;
            const biasFn = (x) => (x + closedBias) | 0;
            function heavy44(seed, boom) {
                if (seed < 0) return "skip";
                let v0 = seed + 0, v1 = seed + 1, v2 = seed + 2, v3 = seed + 3;
                let v4 = seed + 4, v5 = seed + 5, v6 = seed + 6, v7 = seed + 7;
                let v8 = seed + 8, v9 = seed + 9, v10 = seed + 10, v11 = seed + 11;
                let v12 = seed + 12, v13 = seed + 13, v14 = seed + 14, v15 = seed + 15;
                let v16 = seed + 16, v17 = seed + 17, v18 = seed + 18, v19 = seed + 19;
                let v20 = seed * 0.25, v21 = seed * 0.5, v22 = seed * 0.75, v23 = seed * 1.25;
                let v24 = seed * 1.5, v25 = seed + 25, v26 = seed + 26, v27 = seed + 27;
                let v28 = seed + 28, v29 = seed + 29, v30 = seed + 30, v31 = seed + 31;
                let v32 = seed + 32, v33 = seed + 33, v34 = seed + 34, v35 = seed + 35;
                let v36 = "s" + (seed & 7), v37 = { a: seed, b: seed + 1 };
                let v38 = mixHelper(v0, v1), v39 = biasFn(v2);
                let v40 = (v3 ^ v4) | 0, v41 = (v5 + v6) | 0;
                let v42 = (v7 + v8) | 0, v43 = (v9 + v10) | 0;

                let err = "ok";
                try {
                    v11 = (v11 + v12 + v13 + v14 + v15) | 0;
                    v16 = (v16 + v17 + v18 + v19) | 0;
                    v25 = (v25 + v26 + v27 + v28 + v29) | 0;
                    v30 = (v30 + v31 + v32 + v33 + v34 + v35) | 0;
                    if (boom) {
                        throw new Error("heavy44_" + v36);
                    }
                    v37.a += v38;
                } catch (e) {
                    err = e.message;
                } finally {
                    v37.b += 10;
                }
                const intPart = (v11 + v16 + v25 + v30 + v38 + v39 + v40 + v41 + v42 + v43 + v37.a + v37.b) | 0;
                const fltPart = v20 + v21 + v22 + v23 + v24;
                return intPart + ":" + fltPart + ":" + err;
            }
            return heavy44;
        }
        const kernel = makeFortyLocalsKernel();
        let lastOk = "";
        let boomRes = "";
        for (let i = 0; i < 1000; i++) {
            const r = kernel(i, i === 900);
            if (i === 900) boomRes = r;
            else lastOk = r;
        }
        boomRes + "|" + lastOk;
    "#;
    assert_five_tiers_str("sec_f_13", src, |s| {
        // At i=900: 900&7 = 4 -> err = "heavy44_s4"; fltPart = 900*(0.25+0.5+0.75+1.25+1.5) = 900*4.25 = 3825!
        assert!(s.contains(":3825:heavy44_s4|"), "unexpected: {s}");
        assert!(s.ends_with(":ok"), "unexpected: {s}");
    });
}

#[test]
fn sec_f_14_osr_15000_iters_with_gc_pressure_and_string_concat() {
    let src = r#"
        function osrGcPressure() {
            const liveObj = { tag: "alive", count: 0 };
            const liveArr = [10, 20, 30, 40];
            let anchorStr = "anchor_root_payload";
            let acc = 0;
            for (let i = 0; i < 15000; i++) {
                if ((i % 5) === 0) {
                    const tmp = { id: i, s: "tmp_" + i, sub: [i, i + 1] };
                    acc = (acc + tmp.sub[0] - i + 1) | 0;
                } else {
                    acc = (acc + liveArr[i & 3]) | 0;
                }
                liveObj.count++;
            }
            return [acc, liveObj.tag, liveObj.count, liveArr.join(","), anchorStr].join("|");
        }
        osrGcPressure();
    "#;
    assert_five_tiers_str("sec_f_14", src, |s| {
        assert!(s.ends_with("|alive|15000|10,20,30,40|anchor_root_payload"), "unexpected: {s}");
    });
}

#[test]
fn sec_f_15_osr_and_frontier_cut_combined_adversarial_mega_kernel() {
    let src = r#"
        function tinyStep(a, b) {
            return (a + b * 2) | 0;
        }
        function megaKernel(n, throwAt, obj, probe) {
            if (n < 0) return "neg";
            let iAcc = 0;
            let fAcc = 0.0;
            let negZ = 0 * -1;
            let caught = "none";
            let finRan = 0;
            try {
                for (let i = 0; i < n; i++) {
                    const virt = { x: i & 15, y: (i + 1) & 15 };
                    const k = i % 25;
                    switch (k) {
                        case 0: iAcc = (iAcc + virt.x) | 0; break;
                        case 1: iAcc = (iAcc + virt.y) | 0; break;
                        case 2: fAcc += 0.25; break;
                        case 3: iAcc = (iAcc + tinyStep(virt.x, virt.y)) | 0; break;
                        case 4: iAcc = (iAcc + obj.v) | 0; break;
                        case 5: continue;
                        case 6: iAcc = (iAcc ^ virt.x) | 0; break;
                        case 7: fAcc += 0.5; break;
                        case 8: iAcc = (iAcc + 8) | 0; break;
                        case 9: iAcc = (iAcc + 9) | 0; break;
                        case 10: iAcc = (iAcc + 10) | 0; break;
                        case 11: iAcc = (iAcc + 11) | 0; break;
                        case 12: iAcc = (iAcc + 12) | 0; break;
                        case 13: iAcc = (iAcc + 13) | 0; break;
                        case 14: iAcc = (iAcc + 14) | 0; break;
                        case 15: iAcc = (iAcc + 15) | 0; break;
                        case 16: iAcc = (iAcc + 16) | 0; break;
                        case 17: iAcc = (iAcc + 17) | 0; break;
                        case 18: iAcc = (iAcc + 18) | 0; break;
                        case 19: iAcc = (iAcc + 19) | 0; break;
                        case 20: iAcc = (iAcc + 20) | 0; break;
                        case 21: iAcc = (iAcc + 21) | 0; break;
                        case 22: iAcc = (iAcc + 22) | 0; break;
                        case 23: iAcc = (iAcc + 23) | 0; break;
                        case 24: iAcc = (iAcc + 24) | 0; break;
                        default: break;
                    }
                    if (probe < 0) {
                        iAcc = (iAcc + 100) | 0;
                    }
                    if (i === throwAt) {
                        throw new Error("mega_boom_" + i);
                    }
                }
            } catch (e) {
                caught = e.message;
            } finally {
                finRan++;
            }
            return [iAcc, fAcc, Object.is(negZ, -0), caught, finRan].join("|");
        }
        const shared = { v: 3 };
        // Call #1: 15,000 iters -> OSR + throw at 14,999!
        const c1 = megaKernel(15000, 14999, shared, 5);
        // Calls #2..#1200: warm promoted Tier-2/Tier-3, mutate shape & inject NaN + late throw!
        let cLast = "";
        let cBoom = "";
        for (let call = 0; call < 1200; call++) {
            if (call === 700) shared.extra = 99;
            const probe = call >= 900 ? NaN : 5;
            const res = megaKernel(30, call === 1100 ? 25 : -1, shared, probe);
            if (call === 1100) cBoom = res;
            else cLast = res;
        }
        c1 + "||" + cBoom + "||" + cLast;
    "#;
    assert_five_tiers_str("sec_f_15", src, |s| {
        assert!(s.contains("|true|mega_boom_14999|1||"), "unexpected: {s}");
        assert!(s.contains("|true|mega_boom_25|1||"), "unexpected: {s}");
        assert!(s.ends_with("|true|none|1"), "unexpected: {s}");
    });
}

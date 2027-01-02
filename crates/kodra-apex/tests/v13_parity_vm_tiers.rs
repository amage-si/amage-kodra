//! Cross-tier parity regressions for JSON.stringify key order / array hole inheritance
//! and Map/Set live iterators + `forEach` + Apex stack `for (const v of set)` after `clear()`.
//! Runs every scenario across all 5 execution tiers (`Interpreter`, `Baseline`, `Loop`, `Turbo`, `Apex`).

use kodra_apex::ApexBackend;
use kodra_vm::{
    GenJitFn, JitBackend, JitCmp2Fn, JitCompileOutcome, JitFn, JitFn1, JitOsrFn, Vm,
};

#[derive(Clone, Copy, Debug, PartialEq)]
enum Tier {
    Interpreter,
    Baseline,
    Loop,
    Turbo,
    Apex,
}

const TIERS: [Tier; 5] = [
    Tier::Interpreter,
    Tier::Baseline,
    Tier::Loop,
    Tier::Turbo,
    Tier::Apex,
];

struct Pinned {
    inner: ApexBackend,
    tier: Tier,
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
    fn compile_chunk_baseline(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
        self.inner.compile_chunk_baseline(vm, chunk_idx)
    }
    fn compile_chunk_opt(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
        match self.tier {
            Tier::Baseline => JitCompileOutcome::Ineligible("pinned to Tier-1"),
            Tier::Loop => self.inner.apex.compile_loop_chunk(vm, chunk_idx),
            Tier::Turbo => match self.inner.apex.compile_turbo_chunk(vm, chunk_idx) {
                Some(func) => JitCompileOutcome::Compiled {
                    func,
                    tier: kodra_diag::JitTier::BoxedOpt,
                },
                None => self.inner.compile_chunk_opt(vm, chunk_idx),
            },
            Tier::Apex | Tier::Interpreter => self.inner.compile_chunk_opt(vm, chunk_idx),
        }
    }
    fn take_last_fast_entries(&mut self) -> (Option<JitFn1>, Option<JitCmp2Fn>) {
        match self.tier {
            Tier::Loop => self.inner.apex.take_last_loop_fast_entries(),
            _ => self.inner.take_last_fast_entries(),
        }
    }
    fn compile_chunk_osr(&mut self, vm: &Vm, chunk_idx: usize, pc: usize) -> Option<JitOsrFn> {
        match self.tier {
            Tier::Baseline => None,
            _ => self.inner.compile_chunk_osr(vm, chunk_idx, pc),
        }
    }
    fn take_last_osr_entry(&mut self) -> Option<(JitFn, Option<JitFn1>, Option<JitCmp2Fn>)> {
        self.inner.take_last_osr_entry()
    }
    fn compile_chunk_generator(&mut self, vm: &Vm, chunk_idx: usize) -> Option<(GenJitFn, u16)> {
        self.inner.compile_chunk_generator(vm, chunk_idx)
    }
    fn on_request_checkpoint_restore(&mut self, obj_wm: usize, str_wm: usize) {
        self.inner.on_request_checkpoint_restore(obj_wm, str_wm);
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

fn eval_on_tier(tier: Tier, src: &str) -> String {
    let mut vm = Vm::new();
    match tier {
        Tier::Interpreter => vm.jit_enabled = false,
        _ => {
            vm.jit_enabled = true;
            vm.set_jit_backend(Box::new(Pinned {
                inner: ApexBackend::new(),
                tier,
            }));
        }
    }
    let val = vm
        .eval(src)
        .unwrap_or_else(|e| panic!("tier {tier:?} failed: {e}"));
    vm.val_to_rust_string(val)
}

#[test]
fn all_five_tiers_match_for_map_set_clear_foreach_and_stack_set_for_of() {
    // Hot loops (>80 calls) force promotion into Baseline, Loop (including `loop_set_iter_next_fast`
    // and JIT HOF `Fn1`/`Cmp2`/`Generic` callbacks), Turbo, and Apex.
    let src = r#"
    function runForOfSet(seed) {
        const s = new Set([seed, seed + 1]);
        const out = [];
        let stage = 0;
        for (const v of s) {
            out.push(v);
            if (stage === 0) {
                stage = 1;
                s.clear();
                s.add(seed + 10);
                s.add(seed + 11);
            } else if (stage === 1) {
                stage = 2;
                s.clear();
                s.add(seed + 20);
            }
        }
        return out.join(",");
    }

    function runSetForEachFn1(seed) {
        const s = new Set([seed, seed + 1]);
        const out = [];
        let flipped = false;
        const cb = (v) => {
            out.push(v);
            if (!flipped) {
                flipped = true;
                s.clear();
                s.add(seed + 100);
            }
        };
        s.forEach(cb);
        return out.join(",");
    }

    function runMapForEachCmp2(seed) {
        const m = new Map([["a", seed], ["b", seed + 1]]);
        const out = [];
        let flipped = false;
        const cb = (v, k) => {
            out.push(k + ":" + v);
            if (!flipped) {
                flipped = true;
                m.clear();
                m.set("c", seed + 100);
                m.set("d", seed + 101);
            }
        };
        m.forEach(cb);
        return out.join(",");
    }

    function runJsonAndHoles(i) {
        const o = {};
        o.z = i;
        o["4294967295"] = 1;
        o["01"] = 2;
        o["4294967294"] = 3;
        o["2"] = 4;
        o["0"] = 5;
        const s1 = JSON.stringify(o);

        Array.prototype[0] = "P" + i;
        let s2, s3;
        try {
            const holeArr = Array(2);
            holeArr[1] = i;
            s2 = JSON.stringify(holeArr);
            const ownArr = [undefined, i];
            s3 = JSON.stringify(ownArr);
        } finally {
            delete Array.prototype[0];
        }
        return s1 + "|" + s2 + "|" + s3;
    }

    let last = "";
    for (let i = 0; i < 120; i++) {
        const r1 = runForOfSet(i);
        const r2 = runSetForEachFn1(i);
        const r3 = runMapForEachCmp2(i);
        const r4 = runJsonAndHoles(i);
        if (i === 0 || i === 59 || i === 119) {
            last += r1 + ";" + r2 + ";" + r3 + ";" + r4 + "\n";
        }
    }
    last
    "#;

    let expected = eval_on_tier(Tier::Interpreter, src);
    for &tier in &TIERS[1..] {
        let got = eval_on_tier(tier, src);
        assert_eq!(got, expected, "tier {tier:?} diverged from Interpreter");
    }
}

//! Permanent WTF-16 / Unicode surrogate & noncharacter (`U+FDD0`) regression tests across
//! all 5 execution tiers (`Interpreter`, `Baseline`, `Loop`, `Turbo`, `Apex`).
//!
//! Guards against canonical WTF-16 sentinel leaks (`0xEF 0xB7 0x90` + follower) in:
//! - `jit_array_spread` (`[...s]`)
//! - `loop_spread_str_length` (fused `[...s].length`)
//! - `jit_str_char_at_fast` (`s.charAt(i)`)
//! - `jit_str_repeat_fast` (`(low + high).repeat(n)` boundary surrogate fusion)
//! - `specializer::append_const_to_string` (const-folded `high + low` fusion)
//! - `for (const ch of s)` and custom `String.prototype[Symbol.iterator]` overrides.

use kodra_apex::ApexBackend;
use kodra_vm::{
    GenJitFn, JitBackend, JitCmp2Fn, JitCompileOutcome, JitFn, JitFn1, JitOsrFn, Vm,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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

fn assert_all_tiers_match(src: &str, expected: &str) {
    let interp = eval_on_tier(Tier::Interpreter, src);
    assert_eq!(interp, expected, "Interpreter mismatch against expected");
    for &tier in &TIERS[1..] {
        let got = eval_on_tier(tier, src);
        assert_eq!(
            got, interp,
            "Tier {tier:?} diverged from Interpreter!\ngot:    {got}\ninterp: {interp}"
        );
    }
}

#[test]
fn wtf16_code_point_count_unit_cases() {
    use kodra_ast::wtf16::{code_point_count, encode_single_u16, escape_raw_str, from_utf16_units};

    assert_eq!(code_point_count(""), 0);
    assert_eq!(code_point_count("hello"), 5);
    assert_eq!(code_point_count("é🌠🇧🇷"), 4);

    // Escaped U+FDD0 and U+FDD0 + U+FDD1
    let fdd0 = escape_raw_str("\u{FDD0}");
    assert_eq!(code_point_count(&fdd0), 1);
    let fdd0_fdd1 = escape_raw_str("\u{FDD0}\u{FDD1}");
    assert_eq!(code_point_count(&fdd0_fdd1), 2);

    // Lone high & lone low surrogates, reversed pair, and mixed sequences
    let hi = encode_single_u16(0xD800);
    let lo = encode_single_u16(0xDC00);
    assert_eq!(code_point_count(&hi), 1);
    assert_eq!(code_point_count(&lo), 1);

    let hi_a_lo = from_utf16_units(&[0xD800, b'a' as u16, 0xDC00]);
    assert_eq!(code_point_count(&hi_a_lo), 3);

    let lo_hi = from_utf16_units(&[0xDC00, 0xD800]);
    assert_eq!(code_point_count(&lo_hi), 2);

    // Properly fused pair + lone high surrogate: 'a' + hi + (hi+lo) => 3 code points
    let a_hi_pair = from_utf16_units(&[b'a' as u16, 0xD800, 0xD800, 0xDC00]);
    assert_eq!(code_point_count(&a_hi_pair), 3);
}

#[test]
fn wtf16_spread_points_and_fused_lengths_all_12_sequences_all_tiers() {
    let src = r#"
        function pointsOf(text) {
            const result = [...text];
            return result.map(c => c.codePointAt(0));
        }
        function lengthOf(text) {
            return [...text].length;
        }
        function forOfPoints(text) {
            const out = [];
            for (const c of text) out.push(c.codePointAt(0));
            return out;
        }
        // Warm all 3 functions with ASCII so Baseline / Loop / Apex / Turbo compile hot paths.
        let warm = 0;
        for (let i = 0; i < 160; i++) {
            warm += pointsOf("abc").length + lengthOf("def") + forOfPoints("ghi").length;
        }
        const high = String.fromCharCode(0xd800);
        const low = String.fromCharCode(0xdc00);
        const seq = [
            "\ufdd0",
            "🌠",
            "🌠".slice(1),
            "🌠".slice(0, 1),
            high + "a" + low,
            "\ufdd0\ufdd1",
            "é" + high + low + "\ufdd0",
            low + high,
            "A".repeat(28) + high,
            "\u0000" + String.fromCodePoint(0x100001),
            "🇧🇷",
            "a" + high + high + low,
        ];
        JSON.stringify({
            warm,
            points: seq.map(pointsOf),
            lengths: seq.map(lengthOf),
            forOf: seq.map(forOfPoints),
        })
    "#;

    let expected = concat!(
        r#"{"warm":1440,"points":["#,
        r#"[64976],[127776],[57120],[55356],[55296,97,56320],[64976,64977],"#,
        r#"[233,65536,64976],[56320,55296],"#,
        r#"[65,65,65,65,65,65,65,65,65,65,65,65,65,65,65,65,65,65,65,65,65,65,65,65,65,65,65,65,55296],"#,
        r#"[0,1048577],[127463,127479],[97,55296,65536]],"#,
        r#""lengths":[1,1,1,1,3,2,3,2,29,2,2,3],"#,
        r#""forOf":["#,
        r#"[64976],[127776],[57120],[55356],[55296,97,56320],[64976,64977],"#,
        r#"[233,65536,64976],[56320,55296],"#,
        r#"[65,65,65,65,65,65,65,65,65,65,65,65,65,65,65,65,65,65,65,65,65,65,65,65,65,65,65,65,55296],"#,
        r#"[0,1048577],[127463,127479],[97,55296,65536]]}"#
    );

    assert_all_tiers_match(src, expected);
}

#[test]
fn wtf16_jit_char_at_and_const_concat_all_tiers() {
    let src = r#"
        function caCp(s, i) { return s.charAt(i).codePointAt(0); }
        function caEq(s, i, exp) { return s.charAt(i) === exp; }
        function constPair() {
            return "\ud800" + "\udc00";
        }
        let warm = 0;
        for (let i = 0; i < 160; i++) {
            warm += caCp("ab", 0) + (caEq("ab", 1, "b") ? 1 : 0) + constPair().length;
        }
        const hi = String.fromCharCode(0xd800);
        const lo = String.fromCharCode(0xdc00);
        const fdd0 = "\ufdd0";
        const fdd01 = "\ufdd0\ufdd1";
        JSON.stringify({
            warm,
            ca_fdd0: [caCp(fdd0, 0), caEq(fdd0, 0, fdd0)],
            ca_hi: [caCp(hi, 0), caEq(hi, 0, hi)],
            ca_lo: [caCp(lo, 0), caEq(lo, 0, lo)],
            ca_mixed: [caCp("a" + hi + "b", 1), caEq("a" + hi + "b", 1, hi)],
            ca_fdd01: [caCp(fdd01, 0), caCp(fdd01, 1), caEq(fdd01, 0, fdd0)],
            const_pair: [constPair().length, constPair().codePointAt(0), [...constPair()].length],
        })
    "#;

    let expected = concat!(
        r#"{"warm":16000,"#,
        r#""ca_fdd0":[64976,true],"#,
        r#""ca_hi":[55296,true],"#,
        r#""ca_lo":[56320,true],"#,
        r#""ca_mixed":[55296,true],"#,
        r#""ca_fdd01":[64976,64977,true],"#,
        r#""const_pair":[2,65536,1]}"#
    );

    assert_all_tiers_match(src, expected);

    // Ensure `(low + high).repeat(n)` bails out of JIT raw-byte copy and matches Interpreter across all 5 tiers.
    let rep_src = r#"
        function repCp(s, n) {
            const r = s.repeat(n);
            return [r.length, [...r].map(c => c.codePointAt(0))];
        }
        let w = 0;
        for (let i = 0; i < 160; i++) w += repCp("x", 2)[0];
        const hi = String.fromCharCode(0xd800);
        const lo = String.fromCharCode(0xdc00);
        JSON.stringify([w, repCp(lo + hi, 2)])
    "#;
    let interp = eval_on_tier(Tier::Interpreter, rep_src);
    for &tier in &TIERS[1..] {
        assert_eq!(
            eval_on_tier(tier, rep_src),
            interp,
            "Tier {tier:?} diverged from Interpreter on repeat!"
        );
    }
}

#[test]
fn wtf16_spread_respects_custom_string_iterator_override_all_tiers() {
    let src = r#"
        function spreadLen(s) { return [...s].length; }
        function spreadArr(s) { return [...s]; }
        let warm = 0;
        for (let i = 0; i < 160; i++) {
            warm += spreadLen("abc") + spreadArr("xy").length;
        }
        const before = [spreadLen("\ufdd0"), spreadArr("\ud800").map(c => c.codePointAt(0))];
        const orig = String.prototype[Symbol.iterator];
        let after;
        try {
            String.prototype[Symbol.iterator] = function* () {
                yield "custom1";
                yield "custom2";
                yield "custom3";
            };
            after = [spreadLen("\ufdd0"), spreadArr("\ud800")];
        } finally {
            String.prototype[Symbol.iterator] = orig;
        }
        const restored = [spreadLen("\ufdd0"), spreadArr("\ud800").map(c => c.codePointAt(0))];
        JSON.stringify({ warm, before, after, restored })
    "#;

    let expected = r#"{"warm":800,"before":[1,[55296]],"after":[3,["custom1","custom2","custom3"]],"restored":[1,[55296]]}"#;
    assert_all_tiers_match(src, expected);
}

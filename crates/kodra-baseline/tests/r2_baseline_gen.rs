//! Phase-2 Round-2 comprehensive test suite for `r2-baseline-gen`:
//! 1. `FusedYsIcCell` inline x86-64 direct `yield*` call/yield/4-wide fill/init_pc direct dispatch,
//!    49..64-reg children, prologue TDZ/this/undef masks, `fn.prototype = custom` & `Generator.prototype.next`
//!    monkey-patch invalidation, `FAST_YS_SLOT`/`ACTIVE_YS_TAGS` ping-pong recycling & GC soundness.
//! 2. `PropIcCell` 64B direct JIT-to-JIT prototype getter (`0xC000_0000`), cached prototype callable
//!    `TAG_OBJ` (`0x6000_0000`), own overflow `ov_idx` (`0x8000_0000`), shadowing, monkey-patch, & GC.
//! 3. `PropIcCell` `TAG_STR` primitive method caching (`STRING_PROTO_SENTINEL_SHAPE`), polymorphic
//!    string/object sites, `String.prototype` monkey-patch, `Math.max`/`Math.min` 2-arg fast paths,
//!    and ASCII + UTF-8 `IterKind::String` destructuring.
//! 4. O(1) `StrSwitchCell`, dense `IntSwitch`, 1-insn interned `StrictEq`, and peephole-fused
//!    `LoadConst(Str)+StrictEq*` & `LoadInt+CmpJump`/`StrictEqJump` (both operand orders, `-0.0`,
//!    `NaN`, `valueOf()` side effects, GC re-interning, backward branches) in `Normal` & `Generator`.
//! 5. `RequestCheckpoint` capture/restore + multi-VM `vm_instance_id`/`ckpt_epoch` ABA isolation.
//! 6. `SetProp`/`SetElem` overflow `ov_idx` & primitive-skip generational write-barrier GC soundness.

use kodra_baseline::BaselineJit;
use kodra_vm::{GenJitFn, JitBackend, JitCompileOutcome, JitFn, Vm};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

struct R2BaselineBackend {
    baseline: BaselineJit,
    compiled_normal: Arc<AtomicUsize>,
    compiled_gens: Arc<AtomicUsize>,
}

impl R2BaselineBackend {
    fn new(compiled_normal: Arc<AtomicUsize>, compiled_gens: Arc<AtomicUsize>) -> Self {
        Self {
            baseline: BaselineJit::new(),
            compiled_normal,
            compiled_gens,
        }
    }
}

impl JitBackend for R2BaselineBackend {
    fn compile_chunk(&mut self, vm: &Vm, chunk_idx: usize) -> Option<JitFn> {
        match self.compile_chunk_baseline(vm, chunk_idx) {
            JitCompileOutcome::Compiled { func, .. } => Some(func),
            _ => None,
        }
    }

    fn supports_baseline(&self) -> bool {
        self.baseline.is_supported()
    }

    fn vm_ic_ptrs(&self) -> kodra_vm::JitBackendVmPtrs {
        kodra_vm::JitBackendVmPtrs {
            baseline_ic_bases_ptr: self.baseline.ic_bases_ptr(),
            ..Default::default()
        }
    }

    fn compile_chunk_baseline(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
        let out = self.baseline.compile_chunk(vm, chunk_idx);
        if matches!(out, JitCompileOutcome::Compiled { .. }) {
            self.compiled_normal.fetch_add(1, Ordering::Relaxed);
        }
        out
    }

    fn compile_chunk_generator(&mut self, vm: &Vm, chunk_idx: usize) -> Option<(GenJitFn, u16)> {
        match self.baseline.compile_generator_chunk(vm, chunk_idx) {
            Ok(code) => {
                self.compiled_gens.fetch_add(1, Ordering::Relaxed);
                Some((code.func, code.num_regs))
            }
            Err(_) => None,
        }
    }
}

fn make_jit_vm() -> (Vm, Arc<AtomicUsize>, Arc<AtomicUsize>) {
    let cn = Arc::new(AtomicUsize::new(0));
    let cg = Arc::new(AtomicUsize::new(0));
    let mut vm = Vm::new();
    vm.jit_threshold = 0;
    vm.missing_stub_enabled = true;
    vm.set_jit_backend(Box::new(R2BaselineBackend::new(cn.clone(), cg.clone())));
    (vm, cn, cg)
}

fn eval_parity(src: &str) -> String {
    let mut ivm = Vm::new();
    ivm.jit_enabled = false;
    let iv = ivm
        .eval(src)
        .unwrap_or_else(|e| panic!("interpreter eval failed: {e}"));
    let iref = ivm.val_to_rust_string(iv);

    let (mut jvm, _, _) = make_jit_vm();
    let jv = jvm
        .eval(src)
        .unwrap_or_else(|e| panic!("JIT eval failed: {e}"));
    assert_eq!(jvm.jit_depth, 0, "jit_depth leaked after eval");
    let jres = jvm.val_to_rust_string(jv);
    assert_eq!(jres, iref, "JIT vs Interpreter mismatch!");
    jres
}

// ============================================================================
// Test 1: FusedYsIcCell inline direct call + 4-deep yield* + masks + monkey-patch + GC
// ============================================================================

#[test]
fn r2_fused_ys_ic_inline_direct_nested_masks_proto_mutation_and_gc() {
    let out = eval_parity(
        r#"
        class Pipeline {
            constructor(limit) {
                this.f0 = 0; this.f1 = 1; this.f2 = 2; this.f3 = 3;
                this.f4 = 4; this.f5 = 5; this.f6 = 6; this.f7 = 7;
                this.pos = 0;
                this.limit = limit;
                this.acc = 0;
            }
            *zeroYieldLeaf(a, b = 10) {
                let x = a + b;
                let y = x * 2;
                this.acc += y;
                return y;
            }
            *zeroYieldMid(n) {
                let r = yield* this.zeroYieldLeaf(n);
                return r + 1;
            }
            *pushOne(tag) {
                let before = this.pos;
                yield tag + ":" + before;
                this.pos = before + 1;
                return 1;
            }
            *bigRegLeaf(k) {
                let r00 = k + 0, r01 = k + 1, r02 = k + 2, r03 = k + 3, r04 = k + 4, r05 = k + 5;
                let r06 = k + 6, r07 = k + 7, r08 = k + 8, r09 = k + 9, r10 = k + 10, r11 = k + 11;
                let r12 = k + 12, r13 = k + 13, r14 = k + 14, r15 = k + 15, r16 = k + 16, r17 = k + 17;
                let r18 = k + 18, r19 = k + 19, r20 = k + 20, r21 = k + 21, r22 = k + 22, r23 = k + 23;
                let r24 = k + 24, r25 = k + 25, r26 = k + 26, r27 = k + 27, r28 = k + 28, r29 = k + 29;
                let r30 = k + 30, r31 = k + 31, r32 = k + 32, r33 = k + 33, r34 = k + 34, r35 = k + 35;
                let sum = r00+r01+r02+r03+r04+r05+r06+r07+r08+r09+r10+r11
                        + r12+r13+r14+r15+r16+r17+r18+r19+r20+r21+r22+r23
                        + r24+r25+r26+r27+r28+r29+r30+r31+r32+r33+r34+r35;
                yield "B:" + sum;
                return sum;
            }
            *level2(i) {
                let z = yield* this.zeroYieldMid(i);
                if (i % 5 === 0) {
                    yield* this.bigRegLeaf(i);
                }
                let c = yield* this.pushOne("P");
                return z + c;
            }
            *level1() {
                let total = 0;
                for (let i = 0; i < this.limit; i++) {
                    total += yield* this.level2(i);
                }
                yield "DONE:" + total + ":" + this.acc + ":" + this.pos;
            }
            *root() {
                yield* this.level1();
            }
        }

        // 1. Hot 4-deep yield* chains + GC pressure
        let count = 0;
        let last = "";
        for (let r = 0; r < 15; r++) {
            const p = new Pipeline(40);
            const junk = [];
            for (const tok of p.root()) {
                count++;
                last = tok;
                if ((count & 31) === 0) junk.push({ t: tok, arr: [count, r] });
            }
        }

        // 2. Adversarial: mutate childGen.prototype mid-loop (FusedYsIcCell proto_byte_off guard!)
        function* mutableChild(x) {
            yield x * 10;
        }
        function* outerMut(n) {
            for (let i = 0; i < n; i++) {
                if (i === 5) {
                    mutableChild.prototype = {
                        [Symbol.iterator]() { return this; },
                        next() { return { value: 777, done: true }; }
                    };
                }
                const rv = yield* mutableChild(i);
                if (rv !== undefined) yield rv;
            }
        }
        const mutOut = [];
        for (const v of outerMut(8)) mutOut.push(v);

        // 3. Exception propagation + early break + try/finally across fused yield*
        let finallyHits = 0;
        function* throwingLeaf(k) {
            if (k === 3) throw new Error("boom-" + k);
            yield k;
        }
        function* throwingMid(k) {
            yield* throwingLeaf(k);
        }
        function* throwingRoot() {
            for (let i = 0; i < 6; i++) yield* throwingMid(i);
        }
        const caught = [];
        try {
            for (const v of throwingRoot()) caught.push(v);
        } catch (e) {
            caught.push(e.message);
        }

        function* breakableLeaf() {
            try {
                yield 1;
                yield 2;
                yield 3;
            } finally {
                finallyHits++;
            }
        }
        function* breakableRoot() {
            yield* breakableLeaf();
        }
        const broken = [];
        for (const v of breakableRoot()) {
            broken.push(v);
            if (v === 2) break;
        }

        // 4. Monkey-patch Generator.prototype.next mid-loop (must invalidate FusedYsIcCell!)
        const GenProto = Object.getPrototypeOf(function* () {}).prototype;
        const origNext = GenProto.next;
        function* gpChild(k) { yield k + 100; }
        function* gpParent(n) {
            for (let i = 0; i < n; i++) yield* gpChild(i);
        }
        const gpLog = [];
        let patchedCount = 0;
        for (let r = 0; r < 6; r++) {
            if (r === 3) {
                GenProto.next = function (...a) {
                    patchedCount++;
                    return origNext.apply(this, a);
                };
            }
            for (const v of gpParent(3)) gpLog.push(v);
        }
        GenProto.next = origNext;

        `${count}|${last}|${mutOut.join(",")}|${caught.join(",")}|${broken.join(",")}:${finallyHits}|${gpLog.length}:${patchedCount > 0}`;
        "#,
    );
    assert!(out.ends_with("|1,2:1|18:true"), "unexpected output: {out}");
}

// ============================================================================
// Test 2: PropIcCell direct prototype getter (0xC000_0000), cached proto callable (0x6000_0000),
//         own overflow ov_idx (0x8000_0000), shadowing, monkey-patch & GC
// ============================================================================

#[test]
fn r2_prop_ic_direct_proto_getter_and_cached_proto_callable_soundness() {
    let out = eval_parity(
        r#"
        class TokenParser {
            constructor(type, src) {
                // Fill all 6 inline slots first so hot fields live in overflow!
                this.a0 = 1; this.a1 = 2; this.a2 = 3; this.a3 = 4; this.a4 = 5; this.a5 = 6;
                this.type = type;
                this.offset = 0;
                this.indent = 2;
                this.source = src;
            }
            get sourceToken() {
                if (this.type === "throw") throw new Error("getter-boom");
                return { type: this.type, offset: this.offset, indent: this.indent, source: this.source };
            }
            helper(x) {
                return x + this.offset + this.indent;
            }
            *runGen(n) {
                let s = 0;
                for (let i = 0; i < n; i++) {
                    this.offset = i;
                    const tok = this.sourceToken;
                    s += tok.offset + tok.indent + tok.source.length + this.helper(1);
                    if ((i & 7) === 0) yield tok.type + ":" + tok.offset;
                }
                return s;
            }
        }

        function runNormal(p, n) {
            let s = 0;
            for (let i = 0; i < n; i++) {
                p.offset = i;
                const tok = p.sourceToken;
                s += tok.offset + tok.indent + p.helper(2);
            }
            return s;
        }

        const p = new TokenParser("scalar", "hello");
        const n1 = runNormal(p, 80);
        const yielded = [];
        for (const y of p.runGen(40)) yielded.push(y);

        // Getter throwing exception through direct JIT-to-JIT getter fast path
        const pErr = new TokenParser("throw", "x");
        let errMsg = "none";
        try {
            runNormal(pErr, 1);
        } catch (e) {
            errMsg = e.message;
        }

        // Own property shadowing prototype getter on a different shape
        const pShadow = new TokenParser("scalar", "ab");
        Object.defineProperty(pShadow, "sourceToken", {
            value: { type: "own", offset: 99, indent: 1, source: "z" },
            writable: true,
            configurable: true,
            enumerable: true,
        });
        const nShadow = runNormal(pShadow, 5);

        // Monkey-patch prototype callable (0x6000_0000) AND prototype getter (0xC000_0000)!
        TokenParser.prototype.helper = function (x) {
            return x * 100 + this.offset;
        };
        Object.defineProperty(TokenParser.prototype, "sourceToken", {
            get() {
                return { type: "patched", offset: this.offset + 1000, indent: 7, source: "!" };
            },
            configurable: true,
        });
        const nPatched = runNormal(p, 10);
        const yPatched = [];
        for (const y of p.runGen(16)) yPatched.push(y);

        // Polymorphic GetProp mixing inline own + overflow own + proto data + proto callable + proto getter + missing
        function readPoly(o) {
            return o.k;
        }
        class WithGetter { get k() { return 55; } }
        class WithMethod { k() { return 66; } }
        const protoData = { k: 44 };
        const childData = Object.create(protoData);
        const ovObj = { p0:0, p1:1, p2:2, p3:3, p4:4, p5:5, k: 33 };
        const objs = [
            { k: 11 },
            ovObj,
            childData,
            new WithGetter(),
            new WithMethod(),
            { other: 1 },
        ];
        let polyAcc = 0;
        for (let r = 0; r < 20; r++) {
            for (let i = 0; i < objs.length; i++) {
                const v = readPoly(objs[i]);
                polyAcc += typeof v === "function" ? v() : (v ?? 1);
            }
        }
        // Mutate protoData & delete WithMethod.prototype.k to verify invalidation!
        protoData.k = 104;
        delete WithMethod.prototype.k;
        const postMut = `${readPoly(childData)},${readPoly(new WithMethod())}`;

        `${n1}|${yielded.length}:${yielded[yielded.length - 1]}|${errMsg}|${nShadow}|${nPatched}|${yPatched[0]}|${polyAcc}|${postMut}`;
        "#,
    );
    assert!(
        out.contains("|getter-boom|") && out.ends_with("|104,undefined"),
        "unexpected output: {out}"
    );
}

// ============================================================================
// Test 3: TAG_STR PropIcCell caching, String.prototype monkey-patch, Math.max/min,
//         and ASCII + UTF-8 IterKind::String destructuring
// ============================================================================

#[test]
fn r2_prop_ic_string_primitive_methods_math_and_string_iter_soundness() {
    let out = eval_parity(
        r#"
        function* lexLike(buf) {
            let pos = 0;
            while (pos < buf.length) {
                const [c0, c1] = buf.slice(pos, pos + 2);
                const nl = buf.indexOf("\n", pos);
                const end = nl === -1 ? buf.length : nl;
                const chunk = buf.substr(pos, Math.max(1, end - pos));
                yield c0 + ":" + (c1 ?? "") + ":" + chunk.length + ":" + chunk.charCodeAt(0);
                pos = Math.min(buf.length, end + 1);
            }
        }
        function polySlice(x) {
            return x.slice(1, 3);
        }

        const sample = "alpha: 1\nbeta: 2\ngamma: 3\n";
        const tokens = [];
        for (let r = 0; r < 10; r++) {
            tokens.length = 0;
            for (const t of lexLike(sample)) tokens.push(t);
        }

        // Polymorphic string + array `.slice` on same GetProp IC site
        let polyRes = "";
        for (let i = 0; i < 15; i++) {
            polyRes = polySlice("abcdef") + "|" + polySlice([10, 20, 30, 40]).join(",");
        }

        // Math.max / Math.min edge cases: -0.0 vs +0.0, NaN, floats, valueOf()
        function testMath(a, b) {
            const mx = Math.max(a, b);
            const mn = Math.min(a, b);
            return `${Object.is(mx, -0) ? "-0" : mx}/${Object.is(mn, -0) ? "-0" : mn}`;
        }
        const mCases = [
            testMath(3, 7),
            testMath(7, 3),
            testMath(-0.0, 0.0),
            testMath(0.0, -0.0),
            testMath(-0.0, -0.0),
            testMath(1.5, NaN),
            testMath(NaN, 1.5),
            testMath({ valueOf() { return 9; } }, 4),
        ];

        // Non-ASCII UTF-8 / astral surrogate destructuring parity
        function* destrUtf8(s) {
            const [a, b, c] = s;
            yield `${a}|${b}|${c}`;
        }
        let uOut = "";
        for (const v of destrUtf8("😀éA")) uOut = v;

        // Monkey-patch String.prototype.slice mid-loop -> MUST invalidate STRING_PROTO_SENTINEL_SHAPE + 0x6000_0000!
        const origSlice = String.prototype.slice;
        function callSlice(s) { return s.slice(1, 3); }
        let beforePatch = "";
        for (let i = 0; i < 10; i++) beforePatch = callSlice("hello");
        String.prototype.slice = function () { return "PATCHED"; };
        const afterPatch = callSlice("hello");
        String.prototype.slice = origSlice;
        const restored = callSlice("hello");

        `${tokens.join(";")}|${polyRes}|${mCases.join(",")}|${uOut}|${beforePatch}:${afterPatch}:${restored}`;
        "#,
    );
    assert!(
        out.ends_with("|el:PATCHED:el"),
        "String.prototype.slice patch/restore failed: {out}"
    );
}

// ============================================================================
// Test 4: O(1) StrSwitchCell, Dense IntSwitch, 1-insn StrictEq, Fused LoadConst/LoadInt + Cmp
// ============================================================================

#[test]
fn r2_switches_interned_strict_eq_and_fused_const_cmp_parity_and_gc() {
    let out = eval_parity(
        r#"
        function strSwitchNormal(k) {
            switch (k) {
                case "newline": return 1;
                case "space": return 2;
                case "comment": return 3;
                case "scalar": return 4;
                case "block-map": return 5;
                case "block-seq": return 6;
                case "flow-collection": return 7;
                case "doc-start": return 8;
                case "doc-end": return 9;
                case "scalar": return 999; // duplicate: first wins!
                default: return -1;
            }
        }
        function* strSwitchGen(keys) {
            for (let i = 0; i < keys.length; i++) {
                const k = keys[i];
                switch (k) {
                    case "a": yield 10; break;
                    case "b": yield 20; break;
                    case "c": yield 30; break;
                    case "d": yield 40; break;
                    case "e": yield 50; break;
                    case "f": yield 60; break;
                    default: yield 0; break;
                }
            }
        }
        function intSwitchNormal(v) {
            switch (v) {
                case -2: return "m2";
                case -1: return "m1";
                case 0: return "z";
                case 1: return "o1";
                case 2: return "o2";
                case 3: return "o3";
                case 5: return "o5";
                case 7: return "o7";
                case 3: return "dup"; // duplicate: first wins!
                default: return "def";
            }
        }
        function* intSwitchGen(vals) {
            for (let i = 0; i < vals.length; i++) {
                switch (vals[i]) {
                    case 10: yield 1; break;
                    case 11: yield 2; break;
                    case 12: yield 3; break;
                    case 13: yield 4; break;
                    case 14: yield 5; break;
                    case 15: yield 6; break;
                    case 16: yield 7; break;
                    default: yield -1; break;
                }
            }
        }

        // Fused LoadInt + Lt/Lte/Gt/Gte/StrictEq/StrictNeq (both sides + valueOf order + -0.0 + NaN)
        function fusedIntEdges(x) {
            let r = 0;
            if (x < 5) r += 1;
            if (x <= 5) r += 2;
            if (x > 5) r += 4;
            if (x >= 5) r += 8;
            if (5 < x) r += 16;
            if (5 <= x) r += 32;
            if (5 > x) r += 64;
            if (5 >= x) r += 128;
            if (x === 0) r += 256;
            if (x !== 0) r += 512;
            if (x === 3) r += 1024;
            if (3 !== x) r += 2048;
            return r;
        }
        function fusedStrEdges(s) {
            let r = 0;
            if (s === ":") r += 1;
            if (s !== ":") r += 2;
            if ("scalar" === s) r += 4;
            const eq = (s === "flow");
            const neq = (s !== "flow");
            if (eq) r += 8;
            if (neq) r += 16;
            if (s === "this_is_a_string_longer_than_24_bytes_for_heap_compare") r += 32;
            return r;
        }

        const sKeys = [
            "newline", "space", "comment", "scalar", "block-map", "block-seq",
            "flow-collection", "doc-start", "doc-end", "missing",
            "sca" + "lar", "new" + "line",
            "long_string_exceeding_twenty_four_bytes_key",
            null, undefined, 0, 123, {},
        ];
        // Run with heavy allocation to trigger GC mid-loop and verify StrSwitchCell re-interning!
        let sSum = 0;
        for (let r = 0; r < 30; r++) {
            const garbage = [];
            for (let g = 0; g < 150; g++) garbage.push({ s: "tmp_gc_str_" + r + "_" + g });
            for (let i = 0; i < sKeys.length; i++) sSum += strSwitchNormal(sKeys[i]);
        }

        const sgOut = [];
        for (const v of strSwitchGen(["a", "b", "c", "d", "e", "f", "z", null, 1, "c" + ""])) {
            sgOut.push(v);
        }

        const iVals = [-2, -1, -0.0, 0, 1, 2, 3.0, 3.5, 4, 5, 7, NaN, Infinity, -Infinity, -2147483648, "3", null, undefined];
        const iOut = [];
        for (let r = 0; r < 10; r++) {
            iOut.length = 0;
            for (let i = 0; i < iVals.length; i++) iOut.push(intSwitchNormal(iVals[i]));
        }

        const igOut = [];
        for (const v of intSwitchGen([10, 11.0, 12, 13.5, 14, 15, 16, NaN, "12", 99])) igOut.push(v);

        const fiLog = [];
        let sideEffects = 0;
        const objNum = { valueOf() { sideEffects++; return 5; } };
        for (const v of [-0.0, 0, 3, 3.0, 5, 5.0, 6, NaN, "5", objNum]) {
            fiLog.push(fusedIntEdges(v));
        }

        const fsLog = [];
        for (const v of [
            ":", "scalar", "flow", "flo" + "w",
            "this_is_a_string_longer_than_24_bytes_for_heap_compare",
            "this_is_a_string_longer_than_24_" + "bytes_for_heap_compare",
            null, 0,
        ]) {
            fsLog.push(fusedStrEdges(v));
        }

        `${sSum}|${sgOut.join(",")}|${iOut.join(",")}|${igOut.join(",")}|${fiLog.join(",")}:${sideEffects}|${fsLog.join(",")}`;
        "#,
    );
    assert!(out.contains("|10,20,30,40,50,60,0,0,0,30|"), "bad strSwitchGen: {out}");
    assert!(out.contains("|1,2,3,-1,5,6,7,-1,-1,-1|"), "bad intSwitchGen: {out}");
}

// ============================================================================
// Test 5: RequestCheckpoint capture/restore & multi-VM vm_instance_id ABA isolation
// ============================================================================

#[test]
fn r2_request_checkpoint_and_multi_vm_aba_isolation() {
    let setup = r##"
        class Worker {
            constructor(tag) {
                this.p0 = 0; this.p1 = 1; this.p2 = 2; this.p3 = 3; this.p4 = 4; this.p5 = 5;
                this.tag = tag;
                this.pos = 0;
            }
            get meta() { return this.tag + ":" + this.pos; }
            *leaf(k) {
                yield this.meta + "/" + k;
                this.pos += 1;
                return k;
            }
            *mid(n) {
                let s = 0;
                for (let i = 0; i < n; i++) s += yield* this.leaf(i);
                return s;
            }
            *run(n) {
                yield* this.mid(n);
            }
        }
        function classify(s) {
            switch (s) {
                case "alpha": return 1;
                case "beta": return 2;
                case "gamma": return 3;
                case "delta": return 4;
                default: return 0;
            }
        }
        function runReq(tag, n) {
            const w = new Worker(tag);
            const out = [];
            for (const item of w.run(n)) {
                out.push(item + "#" + classify(tag));
            }
            return out.join(";");
        }
        globalThis.__Worker = Worker;
        globalThis.__runReq = runReq;
    "##;

    // Part A: RequestCheckpoint capture -> spike + prototype mutation inside req1 -> restore -> clean req2!
    let (mut vm, _, cg) = make_jit_vm();
    vm.eval(setup).expect("setup failed");
    let r_warm = vm.eval("globalThis.__runReq('alpha', 5)").unwrap();
    let warm_s = vm.val_to_rust_string(r_warm);
    assert!(cg.load(Ordering::Relaxed) >= 3, "expected compiled generators");

    let ckpt = vm.capture_request_checkpoint();

    // Request 1: mutate prototype getter + allocate lots of garbage + run pooled generators
    let r1 = vm
        .eval(
            r#"
            Object.defineProperty(globalThis.__Worker.prototype, "meta", {
                get() { return "MUTATED:" + this.pos; },
                configurable: true,
            });
            const junk = [];
            for (let i = 0; i < 4000; i++) junk.push({ k: "spike_" + i });
            globalThis.__runReq("beta", 6);
            "#,
        )
        .unwrap();
    assert!(
        vm.val_to_rust_string(r1).starts_with("MUTATED:0/0#2;"),
        "req1 mutation not observed"
    );

    // Restore checkpoint -> MUST revert getter, bump epochs, isolate TLS caches & StrSwitchCell!
    vm.restore_request_checkpoint(&ckpt);

    let r2 = vm.eval("globalThis.__runReq('alpha', 5)").unwrap();
    assert_eq!(
        vm.val_to_rust_string(r2),
        warm_s,
        "post-restore request diverged from pre-checkpoint baseline!"
    );

    let r3 = vm.eval("globalThis.__runReq('gamma', 4)").unwrap();
    assert_eq!(
        vm.val_to_rust_string(r3),
        "gamma:0/0#3;gamma:1/1#3;gamma:2/2#3;gamma:3/3#3"
    );

    // Part B: 3 sequential fresh Vms sharing the same thread TLS (verifies vm_instance_id ABA isolation!)
    for round in 0..3 {
        let (mut fresh_vm, _, _) = make_jit_vm();
        fresh_vm.eval(setup).unwrap();
        let tag = match round {
            0 => "alpha",
            1 => "beta",
            _ => "delta",
        };
        let code = format!("globalThis.__runReq('{tag}', 4)");
        let out = fresh_vm.eval(&code).unwrap();
        let expected_id = match round {
            0 => 1,
            1 => 2,
            _ => 4,
        };
        assert_eq!(
            fresh_vm.val_to_rust_string(out),
            format!(
                "{tag}:0/0#{expected_id};{tag}:1/1#{expected_id};{tag}:2/2#{expected_id};{tag}:3/3#{expected_id}"
            )
        );
    }
}

// ============================================================================
// Test 6: SetProp/SetElem overflow ov_idx & primitive-skip write barrier GC soundness
// ============================================================================

#[test]
fn r2_set_prop_overflow_and_primitive_write_barrier_gc_soundness() {
    let out = eval_parity(
        r#"
        class BigState {
            constructor() {
                this.s0 = 0; this.s1 = 0; this.s2 = 0; this.s3 = 0; this.s4 = 0; this.s5 = 0;
                this.pos = 0;
                this.line = 0;
                this.flag = false;
                this.buf = "";
                this.node = null;
                this.aux = null;
            }
        }

        function updateState(st, i) {
            // Interleave primitive overflow/inline writes (skip dirty card) with heap-ref writes (MUST mark dirty card!)
            st.s0 = i;
            st.pos = i * 3;
            st.line = i + 1;
            st.flag = (i & 1) === 0;
            st.buf = "long_heap_string_survived_gc_iteration_" + i + "_payload";
            st.node = { id: i, nested: [i, i + 1] };
            st.s5 = { tag: "inline_ref_" + i };
        }

        const survivors = [];
        for (let i = 0; i < 64; i++) survivors.push(new BigState());

        // Promote survivors to old-gen via heavy nursery churn
        for (let r = 0; r < 12; r++) {
            const churn = [];
            for (let j = 0; j < 2000; j++) churn.push({ a: j, b: "churn_" + r + "_" + j });
        }

        // Now write BOTH primitives and young-gen heap refs into old-gen survivors, then trigger more minor GCs!
        for (let r = 0; r < 20; r++) {
            for (let i = 0; i < survivors.length; i++) {
                updateState(survivors[i], r * 100 + i);
            }
            const churn = [];
            for (let j = 0; j < 1500; j++) churn.push({ x: j, y: "post_write_churn_" + r + "_" + j });
        }

        let checksum = 0;
        for (let i = 0; i < survivors.length; i++) {
            const st = survivors[i];
            const expectedI = 19 * 100 + i;
            if (st.pos !== expectedI * 3) throw new Error("pos mismatch");
            if (st.line !== expectedI + 1) throw new Error("line mismatch");
            if (st.buf !== "long_heap_string_survived_gc_iteration_" + expectedI + "_payload") {
                throw new Error("buf corrupted across GC!");
            }
            if (st.node.id !== expectedI || st.node.nested[1] !== expectedI + 1) {
                throw new Error("node corrupted across GC!");
            }
            if (st.s5.tag !== "inline_ref_" + expectedI) {
                throw new Error("inline ref corrupted across GC!");
            }
            checksum += st.pos + st.node.nested[0];
        }
        String(checksum);
        "#,
    );
    assert!(!out.is_empty());
}

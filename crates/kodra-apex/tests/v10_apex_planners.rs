//! v1.0 Apex Planners & Supercompiler Verification Suite (`W1-D`):
//! 1. `analyze_stack_iters_cfg` (Array + Set `for..of`, Zod reused-temp pattern, soundness, speed).
//! 2. Pure-Native CSE preservation (`detect_pure_native_calls` + `plan_bb_cse_with_purity` on `20_typescript`
//!    and all verified built-ins + monkey-patch soundness).
//! 3. `plan_receiver_shape_splits` (3-way `ev` diamond in `06_shapes_polymorphic`, SESE AST loop,
//!    soundness rejections).
//! 4. Closed-upvalue ESM `MicroInline` (`plan_caller_inlines_v10`, `closed_uv_ids`, open-upvalue
//!    rejection, `$ZodObjectJIT` 800-op caller cap + 320-op expanded budget) & `plan_local_sroa`
//!    (Zod `{ value, issues }` local + inlined + loop-local + escape soundness).
//! 5. `Specializer` `JitTier::SpecLoop` (`spec_loop_chunks >= 1`) telemetry + transactional
//!    `IrOp::StoreSlot` (inline + overflow + `dirty_cards_ptr` write barrier + deopt-before-mutation
//!    + `Object.freeze` + Minor GC stress parity).

use kodra_apex::bb_cse::{
    analyze_chunk_cse_slots, analyze_stack_iters_cfg, analyze_stack_iters_cfg_for_chunk,
    analyze_stack_iters_cfg_with_captured, compute_jump_targets, detect_pure_native_calls,
    plan_bb_cse_with_call_purity, plan_bb_cse_with_purity, plan_receiver_shape_splits, CallPurity,
    MAX_SHAPE_SPLIT_OPS,
};
use kodra_apex::codegen::compile_trace;
use kodra_apex::helpers::{CompileMissOutcome, ShapeDispatchTable};
use kodra_apex::ir::{EntryKey, IrOp, APEX_DEOPT_BITS};
use kodra_apex::micro_inline::{
    extract_closed_upvalue_ids, is_callee_inlineable_with_closed_upvalues, plan_caller_inlines,
    plan_caller_inlines_v10, plan_caller_inlines_with_config, plan_local_sroa,
    plan_local_sroa_for_chunk, InlineGuard, InlinePlanConfig, SroaAllocKind,
    MAX_CALLER_INLINE_EXPANDED_OPS, MAX_CALLER_OPS_V10,
};
use kodra_apex::specializer::{is_chunk_apex_candidate, specialize_chunk};
use kodra_apex::ApexBackend;
use kodra_baseline::exec_mem::ExecMem;
use kodra_bytecode::{Instr, Op};
use kodra_vm::heap::{ObjKind, UpvalueState};
use kodra_vm::{Value, Vm};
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

fn find_chunk_by_name(vm: &Vm, name: &str) -> usize {
    vm.program
        .chunks
        .iter()
        .enumerate()
        .find(|(_, ch)| ch.name.is_some_and(|a| vm.interner.resolve(a) == name))
        .map(|(i, _)| i)
        .unwrap_or_else(|| panic!("chunk named `{name}` not found"))
}

fn global_closure_chunk(vm: &mut Vm, name: &str) -> usize {
    let atom = vm.interner.intern(name);
    let val = vm
        .get_global(atom)
        .unwrap_or_else(|| panic!("missing global fn `{name}`"));
    let oid = val.as_obj_id().expect("global fn must be closure object");
    let obj = vm.heap.objects[oid as usize];
    assert_eq!(obj.kind, ObjKind::Closure);
    vm.heap.closures[obj.extra as usize].chunk_idx as usize
}

fn global_obj_shape(vm: &mut Vm, name: &str) -> u32 {
    let atom = vm.interner.intern(name);
    let val = vm
        .get_global(atom)
        .unwrap_or_else(|| panic!("missing global `{name}`"));
    let oid = val.as_obj_id().expect("global must be object");
    vm.heap.objects[oid as usize].shape
}

fn dummy_compile_miss(
    _: *mut std::ffi::c_void,
    _: &mut Vm,
    _: u32,
    _: EntryKey,
    _: u64,
    _: &[u64],
) -> CompileMissOutcome {
    CompileMissOutcome::PermanentReject
}

// ============================================================================
// 1. CFG Reaching-Definitions `analyze_stack_iters_cfg` (Array + Set `for..of`)
// ============================================================================

#[test]
fn v10_stack_iters_cfg_accepts_zod_reused_temps_array_and_set_and_rejects_escapes() {
    let mut vm = make_vm_interp();
    let src = r#"
        // Mirrors Zod's `n` / `ie` functions: prior scoped temps reuse the exact virtual register
        // slot before `for (let p of s)` executes (both Array and Set iterables + sequential & nested!).
        function zodCheckArrayAndSet(arr, setObj, flag) {
            if (flag) {
                let t1 = 10;
                let t2 = 20;
                let t3 = t1 + t2;
                let t4 = t3 * 2;
                if (t4 < 0) return -1;
            }
            let total = 0;
            for (const x of arr) {
                if (x < 0) break;
                total += x;
            }
            for (const s of setObj) {
                if (s < 0) break;
                total += s;
            }
            return total;
        }

        function nestedForOf(a, b) {
            let sum = 0;
            for (const x of a) {
                for (const y of b) {
                    sum += x * y;
                }
            }
            return sum;
        }

        const s = new Set([10, 20, 30]);
        zodCheckArrayAndSet([1, 2, 3], s, true);
        nestedForOf([1, 2], s);
    "#;
    vm.eval(src).expect("eval for..of test");

    // 1. Zod-style reused-temp sequential Array + Set `for..of` loops MUST BOTH be accepted!
    let zod_idx = global_closure_chunk(&mut vm, "zodCheckArrayAndSet");
    let zod_ch = &vm.program.chunks[zod_idx];
    let zod_plan = analyze_stack_iters_cfg_for_chunk(&vm, zod_ch);

    let init_pcs: Vec<usize> = zod_ch
        .code
        .iter()
        .enumerate()
        .filter(|(_, ins)| ins.op == Op::IterInit && ins.flags == 0)
        .map(|(pc, _)| pc)
        .collect();
    assert_eq!(init_pcs.len(), 2, "expected 2 sync IterInit ops (Array + Set)");
    assert_eq!(
        zod_plan.sites.len(),
        2,
        "CFG planner MUST accept both reused-temp for..of loops, got: {:?}",
        zod_plan.sites
    );
    for &ipc in &init_pcs {
        assert!(zod_plan.has_eligible_init(ipc));
        assert!(zod_plan.slot_at_pc(ipc).is_some());
    }
    // Every IterNext and IterClose in `zodCheckArrayAndSet` must have a matching stack slot!
    let mut next_count = 0usize;
    let mut close_count = 0usize;
    for (pc, ins) in zod_ch.code.iter().enumerate() {
        if ins.op == Op::IterNext {
            assert!(
                zod_plan.slot_at_pc(pc).is_some(),
                "IterNext at pc={pc} must receive stack slot"
            );
            next_count += 1;
        } else if ins.op == Op::IterClose {
            assert!(
                zod_plan.slot_at_pc(pc).is_some(),
                "IterClose (break) at pc={pc} must receive stack slot"
            );
            close_count += 1;
        }
    }
    assert_eq!(next_count, 2);
    assert!(close_count >= 1);

    // 2. Nested `for..of` MUST assign 2 distinct compact slots `0` and `1`!
    let nested_idx = global_closure_chunk(&mut vm, "nestedForOf");
    let nested_ch = &vm.program.chunks[nested_idx];
    let nested_plan = analyze_stack_iters_cfg(
        &nested_ch.code,
        (nested_ch.max_regs as usize).max(nested_ch.param_count as usize),
    );
    assert_eq!(nested_plan.sites.len(), 2);
    assert_eq!(nested_plan.slot_count, 2, "nested loops need 2 distinct slots");
    assert_ne!(nested_plan.sites[0].slot, nested_plan.sites[1].slot);

    // 3. Hand-crafted bytecode soundness proofs:
    // (a) Reused temp BEFORE and AFTER `for..of` on the SAME `r2` -> ACCEPTED!
    let reused_ok = vec![
        Instr::imm_i32(Op::LoadInt, 2, 42),        // pc 0: r2 used as int temp
        Instr::new(Op::Add, 3, 2, 0),              // pc 1: read r2 as int (NOT live from IterInit!)
        Instr::new(Op::IterInit, 2, 0, 0),         // pc 2: IterInit r2, r0
        Instr::new(Op::IterNext, 4, 2, 5),         // pc 3: IterNext val=r4, iter=r2, done=r5
        Instr::imm_u32(Op::JumpIfTrue, 5, 7),      // pc 4: exit loop
        Instr::new(Op::Add, 3, 3, 4),              // pc 5: body
        Instr::imm_u32(Op::Jump, 0, 3),            // pc 6: backedge
        Instr::imm_i32(Op::LoadInt, 2, 99),        // pc 7: r2 reused again after loop!
        Instr::new(Op::Add, 3, 3, 2),              // pc 8: read r2 as int after kill!
        Instr::new(Op::Return, 0, 3, 0),           // pc 9
    ];
    let plan_ok = analyze_stack_iters_cfg(&reused_ok, 8);
    assert_eq!(plan_ok.slot_count, 1);
    assert_eq!(plan_ok.slot_at_pc(2), Some(0));
    assert_eq!(plan_ok.slot_at_pc(3), Some(0));
    assert_eq!(plan_ok.slot_at_pc(1), None);
    assert_eq!(plan_ok.slot_at_pc(8), None);

    // (b) Escaping `iter_reg` read by `Move`/`Return` while live from `IterInit` -> REJECTED!
    let escaped_code = vec![
        Instr::new(Op::IterInit, 2, 0, 0),    // pc 0
        Instr::new(Op::Move, 4, 2, 0),        // pc 1: non-iter read of r2 -> escapes!
        Instr::new(Op::IterNext, 3, 2, 5),    // pc 2
        Instr::new(Op::Return, 0, 4, 0),      // pc 3
    ];
    assert!(
        analyze_stack_iters_cfg(&escaped_code, 8).is_empty(),
        "escaping iter_reg read by Op::Move MUST be rejected"
    );

    // (c) Merged branch: `IterNext` sees BOTH `IterInit` and `Other` -> REJECTED!
    let merged_other = vec![
        Instr::imm_u32(Op::JumpIfFalse, 0, 3), // pc 0
        Instr::new(Op::IterInit, 2, 1, 0),     // pc 1
        Instr::imm_u32(Op::Jump, 0, 4),        // pc 2
        Instr::new(Op::Move, 2, 1, 0),         // pc 3: Other def of r2
        Instr::new(Op::IterNext, 3, 2, 4),     // pc 4: sees BOTH Init(1) and Other(3)!
        Instr::new(Op::Return, 0, 3, 0),       // pc 5
    ];
    assert!(
        analyze_stack_iters_cfg(&merged_other, 8).is_empty(),
        "IterNext reachable from both IterInit and non-IterInit write MUST be rejected"
    );

    // (d) Two distinct `IterInit`s merging into one `IterNext` -> BOTH REJECTED!
    let merged_two_inits = vec![
        Instr::imm_u32(Op::JumpIfFalse, 0, 3), // pc 0
        Instr::new(Op::IterInit, 2, 1, 0),     // pc 1: Init #0
        Instr::imm_u32(Op::Jump, 0, 4),        // pc 2
        Instr::new(Op::IterInit, 2, 0, 0),     // pc 3: Init #1
        Instr::new(Op::IterNext, 3, 2, 4),     // pc 4: sees BOTH Init #0 and Init #1!
        Instr::new(Op::Return, 0, 3, 0),       // pc 5
    ];
    assert!(
        analyze_stack_iters_cfg(&merged_two_inits, 8).is_empty(),
        "IterNext reachable from 2 distinct IterInits MUST reject both"
    );

    // (e) Captured upvalue register -> REJECTED!
    let mut captured = vec![false; 8];
    captured[2] = true;
    assert!(
        analyze_stack_iters_cfg_with_captured(&reused_ok, 8, &captured).is_empty(),
        "captured iter_reg MUST be rejected"
    );

    // (f) Mixed register: `init_0` is clean while `init_1` escapes -> ONLY `init_0` accepted!
    let mixed_inits = vec![
        Instr::new(Op::IterInit, 2, 0, 0),     // pc 0: clean init_0
        Instr::new(Op::IterNext, 3, 2, 4),     // pc 1: unique consumer of init_0
        Instr::new(Op::IterInit, 2, 1, 0),     // pc 2: kills init_0, starts init_1
        Instr::new(Op::Return, 0, 2, 0),       // pc 3: init_1 escapes via Return!
    ];
    let mixed_plan = analyze_stack_iters_cfg(&mixed_inits, 8);
    assert_eq!(mixed_plan.sites.len(), 1);
    assert_eq!(mixed_plan.sites[0].init_pc, 0);
    assert_eq!(mixed_plan.slot_at_pc(0), Some(0));
    assert_eq!(mixed_plan.slot_at_pc(1), Some(0));
    assert_eq!(mixed_plan.slot_at_pc(2), None);

    // 4. Performance proof on 1,200-op synthetic chunk (< 15 µs target in release!).
    let mut big_code = Vec::with_capacity(1220);
    for _ in 0..40 {
        let base = big_code.len();
        big_code.push(Instr::imm_i32(Op::LoadInt, 2, 1));
        for _ in 0..20 {
            big_code.push(Instr::new(Op::Add, 3, 3, 2));
        }
        big_code.push(Instr::new(Op::IterInit, 2, 0, 0));
        let loop_hdr = big_code.len();
        big_code.push(Instr::new(Op::IterNext, 4, 2, 5));
        let exit_j = big_code.len();
        big_code.push(Instr::imm_u32(Op::JumpIfTrue, 5, 0));
        big_code.push(Instr::new(Op::Add, 3, 3, 4));
        big_code.push(Instr::imm_u32(Op::Jump, 0, loop_hdr as u32));
        let exit_pc = big_code.len();
        big_code[exit_j].set_u32(exit_pc as u32);
        big_code.push(Instr::imm_i32(Op::LoadInt, 2, base as i32));
    }
    big_code.push(Instr::new(Op::Return, 0, 3, 0));
    assert!(big_code.len() >= 1000);

    let t0 = Instant::now();
    let big_plan = analyze_stack_iters_cfg(&big_code, 8);
    let elapsed_us = t0.elapsed().as_micros();
    eprintln!(
        "[v10_stack_iters_cfg] {} ops, {} sites analyzed in {}us",
        big_code.len(),
        big_plan.sites.len(),
        elapsed_us
    );
    assert_eq!(big_plan.sites.len(), 40);
    assert_eq!(big_plan.slot_count, 1, "all 40 sequential loops reuse slot 0");
    assert!(
        elapsed_us < 250,
        "CFG analysis on >1000 ops must stay fast, took {elapsed_us}us"
    );
}

// ============================================================================
// 2. Pure-Native CSE Preservation (`Map.get`, `Set.has`, `RegExp.test`, etc.)
// ============================================================================

#[test]
fn v10_pure_native_cse_preservation_and_monkeypatch_soundness() {
    let mut vm = make_vm_interp();
    let src = r#"
        const RE = /^[a-z]+$/;
        const ALLOWED = new Set(["ok", "vip"]);
        const RATES = new Map([["a", 10], ["b", 20]]);

        function serviceCheck(obj) {
            const k = obj.key;
            const rate = RATES.get(k);
            const allowed = ALLOWED.has(obj.tag);
            const matched = RE.test(obj.code);
            const ch = obj.code.charCodeAt(0);
            const fl = Math.floor(obj.amount * 0.5);
            const fin = Number.isFinite(obj.amount);
            const isArr = Array.isArray(obj.items);
            return (rate || 0) + (allowed ? 1 : 0) + (matched ? 1 : 0) + ch + fl + (fin ? 1 : 0) + (isArr ? 1 : 0) + obj.bonus;
        }

        const customObj = { get(x) { return x + 1; } };
        function callsCustomGet(o) {
            const a = o.a;
            const g = customObj.get(a);
            return a + g + o.b;
        }

        const sample = { key: "a", tag: "ok", code: "abc", amount: 42.7, items: [1], bonus: 5 };
        serviceCheck(sample);
        callsCustomGet({ a: 1, b: 2 });
    "#;
    vm.eval(src).expect("eval pure native cse test");

    let svc_idx = global_closure_chunk(&mut vm, "serviceCheck");
    let svc_ch = &vm.program.chunks[svc_idx];
    let jt = compute_jump_targets(svc_ch);

    let pure_natives = detect_pure_native_calls(&vm, svc_ch, &jt);
    let pure_count = pure_natives.iter().filter(|&&b| b).count();
    assert_eq!(
        pure_count, 7,
        "MUST detect all 7 pure native calls (Map.get, Set.has, RegExp.test, String.charCodeAt, Math.floor, Number.isFinite, Array.isArray), got {pure_count}"
    );

    // Without pure-native preservation, EVERY call wipes `obj`'s CSE slot (0 reuses!).
    let base_cse = analyze_chunk_cse_slots(&vm, svc_ch, &jt);
    // With pure-native preservation, `obj` survives across ALL 7 pure native calls!
    let pure_cse = plan_bb_cse_with_purity(
        &vm,
        svc_ch,
        &jt,
        None,
        Some(&pure_natives),
        None,
        true,
    );
    assert!(
        pure_cse.total_reuses >= base_cse.total_reuses + 5,
        "pure-native preservation must massively expand CSE reuses ({} vs baseline {})",
        pure_cse.total_reuses,
        base_cse.total_reuses
    );
    // Soundness: every pure native call spanned by a live CSE slot MUST set `slow_clear_mask[pc] != 0`!
    let native_clear_count = pure_natives
        .iter()
        .enumerate()
        .filter(|&(pc, &is_pure)| is_pure && pure_cse.slow_clear_mask[pc] != 0)
        .count();
    assert!(
        native_clear_count >= 5,
        "pure native calls spanned by live CSE slots MUST record slow_clear_mask, got {native_clear_count}"
    );

    // Also verify `plan_bb_cse_with_call_purity` produces identical reuses!
    let purity_vec: Vec<CallPurity> = pure_natives
        .iter()
        .map(|&b| if b { CallPurity::PureNative } else { CallPurity::Impure })
        .collect();
    let via_enum = plan_bb_cse_with_call_purity(&vm, svc_ch, &jt, &purity_vec, None, true);
    assert_eq!(via_enum.total_reuses, pure_cse.total_reuses);

    // Custom `.get()` on plain user object MUST NOT be misclassified as `Map.prototype.get`!
    let cust_idx = global_closure_chunk(&mut vm, "callsCustomGet");
    let cust_ch = &vm.program.chunks[cust_idx];
    let cust_jt = compute_jump_targets(cust_ch);
    let cust_pure = detect_pure_native_calls(&vm, cust_ch, &cust_jt);
    assert!(
        cust_pure.iter().all(|&b| !b),
        "user-defined customObj.get() MUST NOT be classified as pure native"
    );

    // Monkey-patching `Map.prototype.get` and `Array.isArray` MUST immediately disable detection!
    vm.eval(
        "Map.prototype.get = function() { return 0; }; Array.isArray = function() { return false; };",
    )
    .expect("monkey patch builtins");
    let after_patch = detect_pure_native_calls(&vm, &vm.program.chunks[svc_idx], &jt);
    let after_count = after_patch.iter().filter(|&&b| b).count();
    assert_eq!(
        after_count, 5,
        "monkey-patched Map.prototype.get & Array.isArray MUST drop from 7 -> 5 pure natives, got {after_count}"
    );

    // Real `20_typescript_real_service.ts` (`LedgerEngine.summarize`):
    // `this.tenants.get(e.tenantId)` MUST be detected as PureNative so `e` stays live right across
    // `Map.prototype.get` into `e.kind` / `e.amountCents`!
    let mut vm_ts = make_vm_interp();
    vm_ts
        .eval(
            r#"
            class LedgerEngine {
                constructor(configs) {
                    this.tenants = new Map();
                    for (let i = 0; i < configs.length; i++) {
                        this.tenants.set(configs[i].id, configs[i]);
                    }
                }
                summarize(entries) {
                    let net = 0;
                    for (let i = 0; i < entries.length; i++) {
                        const e = entries[i];
                        const cfg = this.tenants.get(e.tenantId);
                        if (cfg === undefined) continue;
                        if (e.kind === "credit") {
                            net += e.amountCents - Math.floor((e.amountCents * cfg.feeBps) / 10000);
                        }
                    }
                    return net;
                }
            }
            const eng = new LedgerEngine([{ id: "t0", feeBps: 190 }]);
            eng.summarize([{ tenantId: "t0", kind: "credit", amountCents: 1000 }]);
        "#,
        )
        .expect("eval LedgerEngine");
    let sum_idx = find_chunk_by_name(&vm_ts, "summarize");
    let sum_ch = &vm_ts.program.chunks[sum_idx];
    let sum_jt = compute_jump_targets(sum_ch);
    let sum_pure_native = detect_pure_native_calls(&vm_ts, sum_ch, &sum_jt);
    assert!(
        sum_pure_native.iter().filter(|&&b| b).count() >= 2,
        "summarize must detect Map.get and Math.floor as pure native calls"
    );
    let sum_cse_base = analyze_chunk_cse_slots(&vm_ts, sum_ch, &sum_jt);
    let sum_cse_pure = plan_bb_cse_with_purity(
        &vm_ts,
        sum_ch,
        &sum_jt,
        None,
        Some(&sum_pure_native),
        None,
        true,
    );
    assert!(
        sum_cse_pure.total_reuses > sum_cse_base.total_reuses,
        "pure-native preservation across `this.tenants.get(e.tenantId)` MUST strictly increase CSE reuses ({} vs {})",
        sum_cse_pure.total_reuses,
        sum_cse_base.total_reuses
    );
}

// ============================================================================
// 3. Receiver Shape-Splitting Planner (`plan_receiver_shape_splits`)
// ============================================================================

#[test]
fn v10_receiver_shape_splits_identifies_benchmark_06_3way_ev_diamond_and_soundness() {
    let full_src = include_str!("../../../benchmarks/06_shapes_polymorphic.js");
    let cutoff = full_src
        .find("const events = makeEvents(")
        .expect("benchmark 06 harness marker");
    let src = format!(
        "{}\nconst __events = makeEvents(180);\naggregatePolymorphic(__events);\nconst __p = __events[0];\nconst __r = __events[1];\nconst __u = __events[2];\n",
        &full_src[..cutoff]
    );

    let mut vm = make_vm_interp();
    vm.eval(&src).expect("eval benchmark 06 warmup");

    let agg_idx = global_closure_chunk(&mut vm, "aggregatePolymorphic");
    let p_shape = global_obj_shape(&mut vm, "__p");
    let r_shape = global_obj_shape(&mut vm, "__r");
    let u_shape = global_obj_shape(&mut vm, "__u");

    let ch = &vm.program.chunks[agg_idx];
    let fb = vm
        .call_feedback
        .get(agg_idx)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let regions = plan_receiver_shape_splits(&ch.code, &ch.prop_ics, fb);

    assert_eq!(
        regions.len(),
        1,
        "aggregatePolymorphic MUST produce 1 shape-split region on `ev`, got: {regions:?}"
    );
    let reg = regions[0];
    assert_eq!(reg.shape_count, 3, "expected 3-way polymorphic split");
    assert!(reg.end_pc > reg.start_pc);
    assert!(
        reg.end_pc - reg.start_pc <= MAX_SHAPE_SPLIT_OPS,
        "split region span {} exceeded MAX_SHAPE_SPLIT_OPS",
        reg.end_pc - reg.start_pc
    );
    assert!(
        reg.poly_use_count >= 4,
        "expected >= 4 polymorphic uses of `ev` (amount, tenantId, meta, score, kind), got {}",
        reg.poly_use_count
    );

    let mut got_shapes = reg.shapes[..3].to_vec();
    got_shapes.sort_unstable();
    let mut exp_shapes = vec![p_shape, r_shape, u_shape];
    exp_shapes.sort_unstable();
    assert_eq!(
        got_shapes, exp_shapes,
        "shape-split region MUST capture exact [Payment, Refund, Usage] ShapeIds"
    );

    // Soundness: monomorphic loop & straight-line non-loop function MUST return 0 split regions!
    let mut vm2 = make_vm_interp();
    vm2.eval(
        r#"
        function monoLoop(arr) {
            let s = 0;
            for (let i = 0; i < arr.length; i++) {
                const o = arr[i];
                s += o.a + o.b + o.c + o.d;
            }
            return s;
        }
        function nonLoopPoly(o) {
            return o.a + o.b + o.c + o.d;
        }
        const m = [{ a: 1, b: 2, c: 3, d: 4 }];
        monoLoop(m);
        nonLoopPoly({ a: 1, b: 2, c: 3, d: 4 });
        nonLoopPoly({ d: 4, c: 3, b: 2, a: 1 });
    "#,
    )
    .expect("eval soundness loops");

    let mono_idx = global_closure_chunk(&mut vm2, "monoLoop");
    assert!(
        plan_receiver_shape_splits(
            &vm2.program.chunks[mono_idx].code,
            &vm2.program.chunks[mono_idx].prop_ics,
            &[],
        )
        .is_empty(),
        "monomorphic loop MUST NOT trigger shape splitting"
    );
    let nonloop_idx = global_closure_chunk(&mut vm2, "nonLoopPoly");
    assert!(
        plan_receiver_shape_splits(
            &vm2.program.chunks[nonloop_idx].code,
            &vm2.program.chunks[nonloop_idx].prop_ics,
            &[],
        )
        .is_empty(),
        "non-looping function MUST NOT trigger shape splitting"
    );
}

// ============================================================================
// 4. Closed-Upvalue ESM `MicroInline`, `$ZodObjectJIT` Cap 800, & `plan_local_sroa`
// ============================================================================

#[test]
fn v10_closed_upvalue_esm_micro_inline_and_open_upvalue_rejection() {
    let mut vm = make_vm_interp();
    let src = r#"
        // Mirrors ESM module-level closures (`superjson`'s `ae`/`H`, `zod` helpers, `applyDiscount`,
        // AND mutable closed upvalues like `makeCounterAdder` in `11_closures_higher_order.js`).
        const exportsObj = (function esmModule() {
            const TAX_RATE = 0.15;
            const MIN_PRICE = 10;
            let counter = 0;

            // ESM helper reading 2 closed module upvalues
            function applyDiscount(price) {
                return price > MIN_PRICE ? price * (1 - TAX_RATE) : price;
            }

            // Mutable closed upvalue helper (`GetUpvalue` + `SetUpvalue`)
            function bumpCounter(delta) {
                counter = counter + delta;
                return counter;
            }

            // ESM caller calling closed-upvalue helpers via `Op::GetUpvalue` + `Op::Call`!
            function runCheckout(items) {
                let sum = 0;
                for (let i = 0; i < items.length; i++) {
                    sum += applyDiscount(items[i]) + bumpCounter(1);
                }
                return sum;
            }

            return { applyDiscount, bumpCounter, runCheckout };
        })();

        // Also test global reference to closed-upvalue helper (`Op::GetGlobal` + `Op::Call`)
        const globalApplyDiscount = exportsObj.applyDiscount;
        function callViaGlobal(x) {
            return globalApplyDiscount(x) + 1;
        }

        exportsObj.runCheckout([5, 20, 100]);
        callViaGlobal(50);
    "#;
    vm.eval(src).expect("eval closed-upvalue ESM test");

    let apply_idx = find_chunk_by_name(&vm, "applyDiscount");
    let bump_idx = find_chunk_by_name(&vm, "bumpCounter");
    let checkout_idx = find_chunk_by_name(&vm, "runCheckout");
    let global_caller_idx = global_closure_chunk(&mut vm, "callViaGlobal");

    assert!(is_callee_inlineable_with_closed_upvalues(&vm, apply_idx));
    assert!(is_callee_inlineable_with_closed_upvalues(&vm, bump_idx));

    // Legacy `plan_caller_inlines` stays 100% backward-compatible (does NOT emit closed_uv_ids yet).
    assert!(plan_caller_inlines(&vm, checkout_idx, 16).is_empty());

    // v1.0 `plan_caller_inlines_v10` MUST inline BOTH `applyDiscount` (2 closed upvalues) AND
    // `bumpCounter` (1 mutable closed upvalue) inside `runCheckout`!
    let base_regs = (vm.program.chunks[checkout_idx].max_regs as usize)
        .max(vm.program.chunks[checkout_idx].param_count as usize);
    let v10_plan = plan_caller_inlines_v10(&vm, checkout_idx, base_regs);
    assert_eq!(
        v10_plan.sites.len(),
        2,
        "ESM caller MUST inline both applyDiscount and bumpCounter, got: {:?}",
        v10_plan.sites
    );

    let apply_site = v10_plan
        .sites
        .iter()
        .find(|s| s.branches.iter().any(|b| b.callee_chunk_idx == apply_idx))
        .expect("applyDiscount site must be inlined");
    let apply_br = &apply_site.branches[0];
    assert_eq!(
        apply_br.closed_uv_ids.len(),
        vm.program.chunks[apply_idx].upvalues.len(),
        "closed_uv_ids must match callee upvalue count"
    );
    assert!(apply_br.closed_uv_ids.len() >= 2);
    assert!(matches!(apply_br.guard, InlineGuard::CalleeExact { .. }));
    for &uv_id in &apply_br.closed_uv_ids {
        assert!(
            matches!(vm.heap.upvalues.get(uv_id as usize), Some(UpvalueState::Closed(_))),
            "every closed_uv_id MUST point to a live UpvalueState::Closed cell"
        );
    }

    let bump_site = v10_plan
        .sites
        .iter()
        .find(|s| s.branches.iter().any(|b| b.callee_chunk_idx == bump_idx))
        .expect("mutable closed-cell bumpCounter must be inlined");
    let bump_br = &bump_site.branches[0];
    assert_eq!(bump_br.closed_uv_ids.len(), 1);
    assert!(matches!(bump_br.guard, InlineGuard::CalleeExact { .. }));

    // Global call to closed-upvalue helper also works!
    let glob_plan = plan_caller_inlines_v10(&vm, global_caller_idx, 16);
    assert_eq!(glob_plan.sites.len(), 1);
    assert_eq!(glob_plan.sites[0].branches[0].callee_chunk_idx, apply_idx);
    assert_eq!(
        glob_plan.sites[0].branches[0].closed_uv_ids,
        apply_br.closed_uv_ids
    );

    // Soundness: OPEN stack upvalue MUST be strictly rejected!
    let apply_atom = vm.interner.intern("globalApplyDiscount");
    let apply_val = vm.get_global(apply_atom).unwrap();
    let closed_ids = extract_closed_upvalue_ids(&vm, apply_val).expect("initially closed");
    let uv0 = closed_ids[0] as usize;
    let saved_uv = vm.heap.upvalues[uv0];
    vm.heap.upvalues[uv0] = UpvalueState::Open(0);
    assert!(
        extract_closed_upvalue_ids(&vm, apply_val).is_none(),
        "closure with an Open stack upvalue MUST be rejected!"
    );
    assert!(
        plan_caller_inlines_v10(&vm, global_caller_idx, 16).is_empty(),
        "plan_caller_inlines_v10 MUST reject open-upvalue closure!"
    );
    vm.heap.upvalues[uv0] = saved_uv;
}

#[test]
fn v10_zod_object_jit_caller_cap_800_and_expanded_budget_320() {
    // Generate a ~650-op validator caller (modeling `$ZodObjectJIT`'s 712-op generated function)
    // calling 20 small leaf helpers (~10 ops each), plus an oversized > 800-op caller.
    let mut body_700 = String::new();
    body_700.push_str("function leafCheck(x) { return typeof x === 'number' ? x + 1 : 0; }\n");
    body_700.push_str("function zodObjJitLike(o) {\n  let s = 0;\n");
    for i in 0..105 {
        if i < 28 {
            body_700.push_str(&format!("  s += leafCheck(o.f{i});\n"));
        } else {
            body_700.push_str(&format!(
                "  if (o.f{i} !== undefined) {{ s += o.f{i} + {i}; }}\n"
            ));
        }
    }
    body_700.push_str("  return s;\n}\n");

    body_700.push_str("function oversizedCaller(o) {\n  let s = 0;\n");
    for i in 0..160 {
        body_700.push_str(&format!(
            "  if (o.f{i} !== undefined) {{ s += leafCheck(o.f{i}) + {i}; }}\n"
        ));
    }
    body_700.push_str("  return s;\n}\n");
    body_700.push_str("zodObjJitLike({ f0: 1 });\noversizedCaller({ f0: 1 });\n");

    let mut vm = make_vm_interp();
    vm.eval(&body_700).expect("eval zod-sized callers");

    let zod_idx = global_closure_chunk(&mut vm, "zodObjJitLike");
    let over_idx = global_closure_chunk(&mut vm, "oversizedCaller");
    let zod_ops = vm.program.chunks[zod_idx].code.len();
    let over_ops = vm.program.chunks[over_idx].code.len();
    assert!(
        zod_ops > 250 && zod_ops <= MAX_CALLER_OPS_V10,
        "zodObjJitLike should be in (250..=800], got {zod_ops}"
    );
    assert!(
        over_ops > MAX_CALLER_OPS_V10,
        "oversizedCaller should exceed MAX_CALLER_OPS_V10 (800), got {over_ops}"
    );

    let zod_base = (vm.program.chunks[zod_idx].max_regs as usize)
        .max(vm.program.chunks[zod_idx].param_count as usize);
    let zod_plan = plan_caller_inlines_v10(&vm, zod_idx, zod_base);
    assert!(
        !zod_plan.is_empty(),
        "v1.0 caller cap (800) MUST inline hot leaf helpers inside {zod_ops}-op validator!"
    );
    assert!(
        zod_plan.total_inlined_ops <= MAX_CALLER_INLINE_EXPANDED_OPS,
        "expanded ops {} must stay <= MAX_CALLER_INLINE_EXPANDED_OPS ({})",
        zod_plan.total_inlined_ops,
        MAX_CALLER_INLINE_EXPANDED_OPS
    );

    // Oversized > 800-op caller MUST be skipped cleanly!
    let over_plan = plan_caller_inlines_with_config(
        &vm,
        over_idx,
        32,
        InlinePlanConfig::v10(),
    );
    assert!(
        over_plan.is_empty(),
        "caller with {over_ops} ops > MAX_CALLER_OPS_V10 (800) MUST NOT inline"
    );
}

#[test]
fn v10_local_sroa_detects_zod_value_issues_pattern_and_rejects_hot_escapes() {
    let mut vm = make_vm_interp();
    let src = r#"
        // 1. Local `{ value, issues }` with cold error return!
        function zodLocalPayload(input) {
            const payload = { value: input.name, issues: [] };
            if (typeof payload.value !== "string") {
                payload.issues.push("not_str");
            }
            if (payload.issues.length) return payload;
            return payload.value;
        }

        // 2. Monomorphic inlined helper returning `{ value, issues }`!
        function makeResult(v) {
            return { value: v, issues: [] };
        }
        function zodInlinedResult(input) {
            const r = makeResult(input.name);
            if (r.issues.length) return r;
            return r.value;
        }

        // 3. Loop-local `{ value, issues }` (dead at backedge)!
        function zodLoopBatch(rows) {
            let sum = 0;
            for (let i = 0; i < rows.length; i++) {
                const p = { value: rows[i], issues: [] };
                if (p.issues.length) return p;
                sum += p.value;
            }
            return sum;
        }

        // 4. Rejections: unconditional return escape, > 4 fields, and escape-then-merge!
        function alwaysEscapes(x) {
            const p = { value: x, issues: [] };
            p.value = x + 1;
            return p;
        }
        function fiveFields(x) {
            const p = { a: x, b: 1, c: 2, d: 3, e: 4 };
            return p.a + p.b;
        }
        function sink(o) { o.value = 999; }
        function escapeThenMerge(x, cond) {
            const p = { value: x, issues: [] };
            if (cond) sink(p);
            return p.value;
        }

        zodLocalPayload({ name: "ian" });
        zodInlinedResult({ name: "ian" });
        zodLoopBatch([1, 2, 3]);
        alwaysEscapes(1);
        fiveFields(1);
        escapeThenMerge(1, false);
    "#;
    vm.eval(src).expect("eval SROA patterns");

    // 1. Local Zod `{ value, issues }`: detected by BOTH `plan_local_sroa` AND `plan_local_sroa_for_chunk`!
    {
        let idx = global_closure_chunk(&mut vm, "zodLocalPayload");
        let ch = &vm.program.chunks[idx];
        let inline_plan = plan_caller_inlines_v10(&vm, idx, ch.max_regs as usize);

        let raw_sroa = plan_local_sroa(&ch.code, &inline_plan);
        assert_eq!(raw_sroa.candidates.len(), 1);
        assert_eq!(raw_sroa.candidates[0].cold_escapes.len(), 1);

        let rich_sroa = plan_local_sroa_for_chunk(&vm, ch, &inline_plan);
        assert_eq!(rich_sroa.candidates.len(), 1);
        let cand = &rich_sroa.candidates[0];
        assert!(matches!(
            cand.kind,
            SroaAllocKind::LocalLiteral { field_count: 2, .. }
        ));
        assert!(
            cand.prop_ops.len() >= 3,
            "expected >= 3 GetProp/SetProp ops on payload, got {:?}",
            cand.prop_ops
        );
        assert!(
            cand.prop_ops.iter().all(|p| matches!(p.field_slot, Some(0 | 1))),
            "every prop op must resolve to field_slot 0 (`value`) or 1 (`issues`)"
        );
        assert_eq!(
            cand.cold_escapes.len(),
            1,
            "cold `if (payload.issues.length) return payload;` must register as 1 cold escape"
        );
    }

    // 2. Inlined helper returning `{ value, issues }`!
    {
        let idx = global_closure_chunk(&mut vm, "zodInlinedResult");
        let ch = &vm.program.chunks[idx];
        let inline_plan = plan_caller_inlines_v10(&vm, idx, ch.max_regs as usize);
        let sroa = plan_local_sroa_for_chunk(&vm, ch, &inline_plan);
        assert_eq!(
            sroa.candidates.len(),
            1,
            "MUST detect InlinedReturnLiteral from `makeResult`"
        );
        assert!(matches!(
            sroa.candidates[0].kind,
            SroaAllocKind::InlinedReturnLiteral { field_count: 2, .. }
        ));
        assert_eq!(sroa.candidates[0].cold_escapes.len(), 1);
    }

    // 3. Loop-local `{ value, issues }` (dead at backedge)!
    {
        let idx = global_closure_chunk(&mut vm, "zodLoopBatch");
        let ch = &vm.program.chunks[idx];
        let inline_plan = plan_caller_inlines_v10(&vm, idx, ch.max_regs as usize);
        let sroa = plan_local_sroa_for_chunk(&vm, ch, &inline_plan);
        assert_eq!(
            sroa.candidates.len(),
            1,
            "loop-local `{{ value, issues }}` dead at backedge MUST qualify for SROA"
        );
    }

    // 4. All 3 rejection cases MUST return empty `SroaPlan`!
    for name in ["alwaysEscapes", "fiveFields", "escapeThenMerge"] {
        let idx = global_closure_chunk(&mut vm, name);
        let ch = &vm.program.chunks[idx];
        let inline_plan = plan_caller_inlines_v10(&vm, idx, ch.max_regs as usize);
        assert!(
            plan_local_sroa_for_chunk(&vm, ch, &inline_plan).is_empty(),
            "`{name}` MUST be rejected by plan_local_sroa_for_chunk"
        );
    }
}

// ============================================================================
// 5. Specializer Telemetry (`JitTier::SpecLoop`) + Transactional `IrOp::StoreSlot`
// ============================================================================

#[test]
fn v10_specializer_reports_spec_loop_tier_and_executes_transactional_store_slot() {
    // Part A: Structural IR + direct x86-64 `StoreSlot` + L1 `dirty_cards_ptr` write barrier proof!
    let mut vm = make_vm_interp();
    let leaf_src = r#"
        function validateLeafPayload(payload) {
            const v = payload.value;
            if (typeof v !== "number" || !Number.isFinite(v) || v < 0) {
                payload.issues.push("invalid_num");
                return payload;
            }
            payload.value = v * 2 + 1;
            return payload;
        }

        function validateOverflowPayload(payload) {
            const v = payload.value;
            if (typeof v !== "string" || v.length < 2) {
                payload.issues.push("invalid_str");
                return payload;
            }
            payload.value = { ok: true, raw: v };
            return payload;
        }

        const sampleInline = { value: 21, issues: [] };
        const sampleOverflow = { a: 1, b: 2, c: 3, d: 4, e: 5, f: 6, value: "hi", issues: [] };
    "#;
    vm.eval(leaf_src).expect("eval leaf validators");

    let inline_cidx = global_closure_chunk(&mut vm, "validateLeafPayload") as u32;
    let ov_cidx = global_closure_chunk(&mut vm, "validateOverflowPayload") as u32;
    assert!(
        is_chunk_apex_candidate(&vm, inline_cidx),
        "post-guard non-looping `payload.value = ...` leaf validator MUST qualify as Apex candidate"
    );
    assert!(
        is_chunk_apex_candidate(&vm, ov_cidx),
        "overflow post-guard leaf validator MUST qualify as Apex candidate"
    );

    // Specialize inline `StoreSlot` trace & inspect IR!
    let inline_atom = vm.interner.intern("sampleInline");
    let inline_val = vm.get_global(inline_atom).unwrap();
    let inline_oid = inline_val.as_obj_id().unwrap();
    let inline_shape = vm.heap.objects[inline_oid as usize].shape;

    let tr_inline = specialize_chunk(
        &mut vm,
        inline_cidx,
        EntryKey::Arg0PlainShape(inline_shape),
        Value::UNDEFINED.bits(),
        &[inline_val.bits()],
    )
    .expect("specialize validateLeafPayload");

    let store_pos = tr_inline
        .ops
        .iter()
        .position(|op| matches!(op, IrOp::StoreSlot { is_overflow: false, .. }))
        .expect("trace MUST emit inline IrOp::StoreSlot");
    let ret_pos = tr_inline
        .ops
        .iter()
        .position(|op| matches!(op, IrOp::Return(_)))
        .expect("trace MUST end with Return");
    assert_eq!(
        store_pos + 1,
        ret_pos,
        "transactional StoreSlot MUST be emitted strictly right before Return (after all guards!)"
    );
    assert!(
        tr_inline.ops[..store_pos].iter().any(|op| matches!(
            op,
            IrOp::GuardType { .. } | IrOp::GuardFiniteNumber { .. } | IrOp::GuardNumCmp { .. }
        )),
        "all guards MUST precede StoreSlot"
    );

    // Compile & execute `tr_inline` directly, verifying:
    // 1) valid input mutates slot AND marks L1 `dirty_cards_ptr[(oid >> 9) & 8191] == 1`!
    // 2) invalid input (-5) returns `APEX_DEOPT_BITS` with ZERO mutation!
    // 3) frozen object returns `APEX_DEOPT_BITS` with ZERO mutation!
    let mut exec_mem = ExecMem::new();
    let mut tbl = Box::new(ShapeDispatchTable::new(
        inline_cidx,
        std::ptr::null_mut(),
        dummy_compile_miss,
    ));
    let tbl_ptr = (&mut *tbl) as *mut ShapeDispatchTable;
    let mut resolve = |_: u32| tbl_ptr;
    let (func_inline, _) = compile_trace(&mut exec_mem, &vm, &tr_inline, &mut resolve)
        .expect("compile StoreSlot trace");

    let card_idx = ((inline_oid >> 9) & 8191) as usize;
    unsafe {
        *vm.dirty_cards_ptr.add(card_idx) = 0;
    }
    let args_ok = [inline_val.bits()];
    let r_ok = unsafe {
        func_inline(
            &mut vm as *mut Vm,
            tbl_ptr,
            Value::UNDEFINED.bits(),
            args_ok.as_ptr(),
            1,
        )
    };
    assert_eq!(r_ok, inline_val.bits());
    let val_slot = vm.heap.shapes.get(inline_shape).lookup(vm.interner.intern("value")).unwrap();
    assert_eq!(
        vm.heap.get_slot(inline_oid, val_slot),
        Value::from_int(43),
        "21 * 2 + 1 = 43 must be written in-place"
    );
    let dirty_byte = unsafe { *vm.dirty_cards_ptr.add(card_idx) };
    assert_eq!(
        dirty_byte, 1,
        "StoreSlot MUST mark L1 dirty_cards_ptr[(oid >> 9) & 8191] = 1!"
    );

    // Deopt-before-mutation on invalid negative input (`value = -5`)!
    vm.heap.set_slot(inline_oid, val_slot, Value::from_int(-5));
    let r_bad = unsafe {
        func_inline(
            &mut vm as *mut Vm,
            tbl_ptr,
            Value::UNDEFINED.bits(),
            args_ok.as_ptr(),
            1,
        )
    };
    assert_eq!(r_bad, APEX_DEOPT_BITS);
    assert_eq!(
        vm.heap.get_slot(inline_oid, val_slot),
        Value::from_int(-5),
        "deopt on guard failure MUST leave payload.value 100% untouched!"
    );

    // Deopt-before-mutation on `Object.freeze` (same shape, `FLAG_FROZEN` set)!
    vm.eval("const frozenSample = Object.freeze({ value: 10, issues: [] });")
        .expect("freeze sample");
    let frozen_atom = vm.interner.intern("frozenSample");
    let frozen_val = vm.get_global(frozen_atom).unwrap();
    let frozen_oid = frozen_val.as_obj_id().unwrap();
    assert_eq!(vm.heap.objects[frozen_oid as usize].shape, inline_shape);
    let args_frozen = [frozen_val.bits()];
    let r_frozen = unsafe {
        func_inline(
            &mut vm as *mut Vm,
            tbl_ptr,
            Value::UNDEFINED.bits(),
            args_frozen.as_ptr(),
            1,
        )
    };
    assert_eq!(r_frozen, APEX_DEOPT_BITS, "frozen object MUST deopt before StoreSlot");
    assert_eq!(
        vm.heap.get_slot(frozen_oid, val_slot),
        Value::from_int(10),
        "frozen object slot MUST NOT be mutated!"
    );

    // Overflow `StoreSlot` (`is_overflow: true`) structural proof!
    let ov_atom = vm.interner.intern("sampleOverflow");
    let ov_val = vm.get_global(ov_atom).unwrap();
    let ov_oid = ov_val.as_obj_id().unwrap();
    let ov_shape = vm.heap.objects[ov_oid as usize].shape;
    let tr_ov = specialize_chunk(
        &mut vm,
        ov_cidx,
        EntryKey::Arg0PlainShape(ov_shape),
        Value::UNDEFINED.bits(),
        &[ov_val.bits()],
    )
    .expect("specialize overflow StoreSlot validator");
    assert!(
        tr_ov
            .ops
            .iter()
            .any(|op| matches!(op, IrOp::StoreSlot { is_overflow: true, .. })),
        "overflow slot >= 6 MUST emit IrOp::StoreSlot {{ is_overflow: true }}"
    );

    // Part B: Full End-to-End Parity + `JitTier::SpecLoop` (`spec_loop_chunks >= 1`) + Minor GC Stress!
    let full_e2e = r#"
        function validateLeafPayload(payload) {
            const v = payload.value;
            if (typeof v !== "number" || !Number.isFinite(v) || v < 0) {
                payload.issues.push("invalid_num");
                return payload;
            }
            payload.value = v * 2 + 1;
            return payload;
        }

        function validateOverflowAlloc(payload) {
            const v = payload.value;
            if (typeof v !== "string" || v.length < 2) {
                payload.issues.push("invalid_str");
                return payload;
            }
            payload.value = { ok: true, raw: v };
            return payload;
        }

        const longLived = [];
        for (let i = 0; i < 600; i++) {
            longLived.push({ value: i, issues: [] });
        }
        const ovPayloads = [];
        for (let i = 0; i < 400; i++) {
            ovPayloads.push({ a: 1, b: 2, c: 3, d: 4, e: 5, f: 6, value: "s_" + i, issues: [] });
        }

        // Warm up past Tier-1 -> Apex Specializer (`JitTier::SpecLoop`)!
        let sum = 0;
        for (let pass = 0; pass < 4; pass++) {
            for (let i = 0; i < longLived.length; i++) {
                longLived[i].value = i;
                const r = validateLeafPayload(longLived[i]);
                sum += r.value;
            }
        }
        // Trigger overflow StoreSlot allocating young `{ ok, raw }` stored into old `ovPayloads`
        // across multiple passes + churn to exercise Minor/Major GC + dirty_cards write barrier!
        let ovCount = 0;
        for (let pass = 0; pass < 30; pass++) {
            for (let i = 0; i < ovPayloads.length; i++) {
                ovPayloads[i].value = "s_" + i;
                const r = validateOverflowAlloc(ovPayloads[i]);
                if (r.value && r.value.ok === true && r.value.raw === "s_" + i) ovCount++;
            }
        }
        // Extra disposable allocation burst to force GC while verifying `ovPayloads` young refs survive!
        let gcChurn = 0;
        for (let g = 0; g < 16000; g++) {
            const tmp = { x: g, y: g + 1 };
            gcChurn += tmp.x;
        }
        let postGcAlive = 0;
        for (let i = 0; i < ovPayloads.length; i++) {
            const v = ovPayloads[i].value;
            if (v && v.ok === true && v.raw === "s_" + i) postGcAlive++;
        }

        // Cold guard-miss deopts (must NOT mutate `.value` and MUST push issue!)
        const badNeg = { value: -7, issues: [] };
        validateLeafPayload(badNeg);
        const badNan = { value: NaN, issues: [] };
        validateLeafPayload(badNan);
        const badShort = { a: 1, b: 2, c: 3, d: 4, e: 5, f: 6, value: "x", issues: [] };
        validateOverflowAlloc(badShort);

        // Frozen payload in sloppy mode (must NOT mutate!) + strict mode (must throw TypeError!)
        const frozenSloppy = Object.freeze({ value: 55, issues: [] });
        validateLeafPayload(frozenSloppy);

        function strictValidator(payload) {
            "use strict";
            const v = payload.value;
            if (typeof v !== "number" || v < 0) return payload;
            payload.value = v + 10;
            return payload;
        }
        for (let i = 0; i < 300; i++) {
            strictValidator({ value: i, issues: [] });
        }
        const frozenStrict = Object.freeze({ value: 77, issues: [] });
        let strictErr = "none";
        try {
            strictValidator(frozenStrict);
        } catch (e) {
            strictErr = e.name;
        }

        JSON.stringify({
            sum,
            ovCount,
            postGcAlive,
            gcChurn,
            ovLast: ovPayloads[ovPayloads.length - 1].value,
            badNeg,
            badNanValueIsNaN: Number.isNaN(badNan.value),
            badNanIssues: badNan.issues,
            badShortValue: badShort.value,
            badShortIssues: badShort.issues,
            frozenSloppyVal: frozenSloppy.value,
            frozenStrictVal: frozenStrict.value,
            strictErr,
        });
    "#;

    let mut vm_i = make_vm_interp();
    let mut vm_a = make_vm_apex();
    vm_a.gc_threshold = 256;
    vm_a.heap.max_heap_bytes = 4 * 1024 * 1024;

    let out_i = eval_str(&mut vm_i, full_e2e);
    let out_a = eval_str(&mut vm_a, full_e2e);

    assert_eq!(
        out_a, out_i,
        "Transactional StoreSlot (inline + overflow + deopt + freeze + GC) MUST match Interpreter bit-for-bit"
    );
    assert!(
        vm_a.jit_stats.spec_loop_chunks >= 2,
        "Apex Specializer MUST report JitTier::SpecLoop (`spec_loop_chunks >= 2`), got {:?}",
        vm_a.jit_stats
    );
    assert!(
        vm_a.heap.total_gc_runs >= 2,
        "GC stress test must exercise >= 2 GC cycles with dirty_cards barrier, got {}",
        vm_a.heap.total_gc_runs
    );
}

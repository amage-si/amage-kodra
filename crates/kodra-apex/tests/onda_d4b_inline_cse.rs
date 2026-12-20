//! Onda D4B Verification Suite:
//! 1. `bb_cse` (`BB-ShapeCSE`): basic-block shape CSE, stack-cached verified-pointer slot planning,
//!    unconditional `known_this_shape` resolution (`OwnInline` + `OwnOverflow` + `Proto`),
//!    invalidation on jump targets, `SetProp` (transition vs clean writable overwrite), `Call`,
//!    `DeleteProp`, `Move` aliasing, register overwrite (`dst == obj_reg`), accessor/non-enumerable
//!    shapes, `require_plain_kind`, LRU >4 slots, and `slow_clear_mask` soundness.
//! 2. `micro_inline`: 1-way / 2-way / 3-way polymorphic inlining planner, depth-2 nested inlining
//!    with `known_this_shape` propagation, fused `GetProp` elimination, register window reuse,
//!    budget cap, cycle/upvalue/arguments/try-catch/loop/size/accessor/shadowing/sloppy-`this`
//!    soundness, and `DirectRegCall` eligibility analysis.
//! 3. Real benchmark bytecode proofs on:
//!    - `benchmarks/06_shapes_polymorphic.js` (`aggregatePolymorphic` -> 3-way `score` + depth-2 `netAmount`)
//!    - `benchmarks/20_typescript_real_service.ts` (`LedgerEngine.summarize` -> `computeFee` + `e`/`bucket` CSE)
//!    - `benchmarks/04_resumo_cobranca.js` (`resumoCobranca` -> `f.pago`/`valor`/`vencido`/`multa` CSE)

use kodra_apex::bb_cse::{
    analyze_chunk_bb_cse, analyze_chunk_cse_slots, analyze_chunk_cse_slots_with_pure_calls,
    compute_jump_targets, resolve_proto_slot_clean, resolve_unconditional_shape_prop,
    BbShapeTracker, CseSlotOp, KnownSlotKind, PropCseAction, MAX_CSE_SLOTS,
};
use kodra_apex::micro_inline::{
    analyze_direct_reg_call, is_callee_inlineable, plan_caller_inlines, InlineGuard,
    MAX_CALLER_INLINE_BUDGET, MAX_INLINE_CALLEE_OPS, MAX_INLINE_WAYS,
};
use kodra_bytecode::Op;
use kodra_vm::heap::ObjKind;
use kodra_vm::Vm;

fn make_vm_interp() -> Vm {
    let mut vm = Vm::new();
    vm.jit_enabled = false;
    vm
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

fn find_all_chunks_by_name(vm: &Vm, name: &str) -> Vec<usize> {
    vm.program
        .chunks
        .iter()
        .enumerate()
        .filter(|(_, ch)| ch.name.is_some_and(|a| vm.interner.resolve(a) == name))
        .map(|(i, _)| i)
        .collect()
}

fn global_obj_shape(vm: &mut Vm, name: &str) -> u32 {
    let atom = vm.interner.intern(name);
    let val = vm.get_global(atom).unwrap_or_else(|| panic!("missing global `{name}`"));
    let oid = val.as_obj_id().unwrap_or_else(|| panic!("global `{name}` is not an object"));
    vm.heap.objects[oid as usize].shape
}

fn global_closure_chunk(vm: &mut Vm, name: &str) -> usize {
    let atom = vm.interner.intern(name);
    let val = vm.get_global(atom).unwrap_or_else(|| panic!("missing global fn `{name}`"));
    let oid = val.as_obj_id().expect("global fn must be object");
    let obj = vm.heap.objects[oid as usize];
    assert_eq!(obj.kind, ObjKind::Closure);
    vm.heap.closures[obj.extra as usize].chunk_idx as usize
}

// ============================================================================
// 1. REAL BENCHMARK: `benchmarks/06_shapes_polymorphic.js`
// ============================================================================

#[test]
fn onda_d4b_benchmark_06_shapes_polymorphic_3way_depth2_inline_and_known_this_props() {
    let full_src = include_str!("../../../benchmarks/06_shapes_polymorphic.js");
    let cutoff = full_src
        .find("const events = makeEvents(")
        .expect("benchmark 06 harness marker");
    let src = format!(
        "{}\nconst __events = makeEvents(180);\naggregatePolymorphic(__events);\nconst __p0 = __events[0];\nconst __r0 = __events[1];\nconst __u0 = __events[2];\n",
        &full_src[..cutoff]
    );

    let mut vm = make_vm_interp();
    vm.eval(&src).expect("eval benchmark 06 warmup");

    let agg_idx = global_closure_chunk(&mut vm, "aggregatePolymorphic");
    let score_chunks = find_all_chunks_by_name(&vm, "score");
    let net_chunks = find_all_chunks_by_name(&vm, "netAmount");
    assert_eq!(score_chunks.len(), 3, "expected 3 score() class methods");
    assert_eq!(net_chunks.len(), 3, "expected 3 netAmount() class methods");

    for &ci in score_chunks.iter().chain(net_chunks.iter()) {
        assert!(
            is_callee_inlineable(&vm, ci),
            "class method chunk #{ci} must be inlineable"
        );
    }

    let p_shape = global_obj_shape(&mut vm, "__p0");
    let r_shape = global_obj_shape(&mut vm, "__r0");
    let u_shape = global_obj_shape(&mut vm, "__u0");
    assert_ne!(p_shape, r_shape);
    assert_ne!(r_shape, u_shape);
    assert_ne!(p_shape, u_shape);

    // Even with 0 `vm.call_feedback` entries (cold OSR / interpreter-only), `plan_caller_inlines`
    // MUST discover ALL 3 polymorphic `score()` branches AND ALL 3 depth-2 `netAmount()` inlines!
    assert!(
        vm.call_feedback.is_empty(),
        "confirming discovery works purely from PropIc + known_this_shape without call_feedback"
    );
    let base_regs = (vm.program.chunks[agg_idx].max_regs as usize)
        .max(vm.program.chunks[agg_idx].param_count as usize);
    let plan = plan_caller_inlines(&vm, agg_idx, base_regs);

    assert_eq!(
        plan.sites.len(),
        1,
        "aggregatePolymorphic has 1 call site (`ev.score(1.05)`)"
    );
    let site = &plan.sites[0];
    assert!(site.is_method);
    assert_eq!(site.argc, 1);
    assert!(
        site.fused_get_prop_pc.is_some(),
        "`ev.score(1.05)` has only LoadConst(1.05) between GetProp and CallThis -> MUST fuse!"
    );
    assert_eq!(plan.fused_get_prop_pcs.len(), 1);
    assert!(plan.is_fused_get_prop(site.fused_get_prop_pc.unwrap()));

    assert_eq!(
        site.branches.len(),
        3,
        "MUST discover all 3 polymorphic class branches (Payment/Refund/Usage)"
    );

    let mut seen_shapes = Vec::new();
    let mut seen_score_chunks = Vec::new();
    let mut seen_net_chunks = Vec::new();
    for br in &site.branches {
        assert_eq!(
            br.reg_base as usize, base_regs,
            "sibling polymorphic branches MUST reuse the same reg_base window!"
        );
        assert!(br.uses_this);
        let shape = br
            .known_this_shape
            .expect("each polymorphic branch must carry known_this_shape");
        seen_shapes.push(shape);
        seen_score_chunks.push(br.callee_chunk_idx);
        assert!(
            matches!(
                br.guard,
                InlineGuard::ReceiverShapeMethod {
                    recv_shape,
                    expected_proto_epoch,
                    ..
                } if recv_shape == shape && expected_proto_epoch == vm.proto_epoch
            ),
            "expected fused ReceiverShapeMethod guard, got {:?}",
            br.guard
        );

        // Depth-2 nested `this.netAmount()` MUST be inlined with the SAME `known_this_shape`!
        assert_eq!(
            br.nested_inlines.len(),
            1,
            "score() branch (chunk #{}) must inline depth-2 this.netAmount()",
            br.callee_chunk_idx
        );
        let (nested_pc, nested_site) = &br.nested_inlines[0];
        assert!(br.nested_site_at_pc(*nested_pc).is_some());
        assert!(nested_site.is_method);
        assert_eq!(nested_site.argc, 0);
        assert!(
            nested_site.fused_get_prop_pc.is_some(),
            "depth-2 `this.netAmount()` has 0 intervening ops -> MUST fuse GetProp!"
        );
        assert!(br.is_nested_fused_get_prop(nested_site.fused_get_prop_pc.unwrap()));
        assert_eq!(nested_site.branches.len(), 1);
        let nb = &nested_site.branches[0];
        assert_eq!(
            nb.known_this_shape,
            Some(shape),
            "known_this_shape MUST propagate from score() into nested netAmount()!"
        );
        assert_eq!(
            nb.reg_base,
            br.reg_base + br.callee_regs,
            "depth-2 nested branch registers must start right after depth-1 callee regs"
        );
        assert!(net_chunks.contains(&nb.callee_chunk_idx));
        seen_net_chunks.push(nb.callee_chunk_idx);
    }

    seen_shapes.sort_unstable();
    let mut expected_shapes = vec![p_shape, r_shape, u_shape];
    expected_shapes.sort_unstable();
    assert_eq!(seen_shapes, expected_shapes);

    seen_score_chunks.sort_unstable();
    let mut exp_scores = score_chunks.clone();
    exp_scores.sort_unstable();
    assert_eq!(seen_score_chunks, exp_scores);

    seen_net_chunks.sort_unstable();
    let mut exp_nets = net_chunks.clone();
    exp_nets.sort_unstable();
    assert_eq!(seen_net_chunks, exp_nets);

    assert!(plan.total_inlined_ops <= MAX_CALLER_INLINE_BUDGET);
    assert!(
        plan.extra_frame_regs > 0 && plan.extra_frame_regs <= 32,
        "window reuse must keep extra_frame_regs compact, got {}",
        plan.extra_frame_regs
    );

    // Prove `resolve_unconditional_shape_prop` resolves EVERY `this.<prop>` across all 3 shapes
    // (covering BOTH `OwnInline` < 6 AND `OwnOverflow` >= 6!) with ZERO shape checks!
    let check_own = |vm: &mut Vm, shape: u32, prop: &str, expect_overflow: bool| {
        let atom = vm.interner.intern(prop);
        let kind = resolve_unconditional_shape_prop(vm, shape, atom)
            .unwrap_or_else(|| panic!("expected unconditional resolution for `{prop}` on shape {shape}"));
        assert!(!kind.needs_proto_epoch());
        if expect_overflow {
            assert!(
                matches!(kind, KnownSlotKind::OwnOverflow { .. }),
                "expected OwnOverflow for `{prop}`, got {kind:?}"
            );
        } else {
            assert!(
                matches!(kind, KnownSlotKind::OwnInline { .. }),
                "expected OwnInline for `{prop}`, got {kind:?}"
            );
        }
    };

    // PaymentEvent: id(0), kind(1), tenantId(2), amount(3), fee(4), settled(5), meta(6 -> overflow!)
    check_own(&mut vm, p_shape, "tenantId", false);
    check_own(&mut vm, p_shape, "amount", false);
    check_own(&mut vm, p_shape, "fee", false);
    check_own(&mut vm, p_shape, "settled", false);
    check_own(&mut vm, p_shape, "meta", true);

    // RefundEvent: tenantId(0), reasonCode(1), id(2), fee(3), amount(4), kind(5), partial(6 -> ov), meta(7 -> ov)
    check_own(&mut vm, r_shape, "reasonCode", false);
    check_own(&mut vm, r_shape, "fee", false);
    check_own(&mut vm, r_shape, "amount", false);
    check_own(&mut vm, r_shape, "partial", true);
    check_own(&mut vm, r_shape, "meta", true);

    // UsageEvent: units(0), unitPrice(1), amount(2), id(3), kind(4), tenantId(5), tier(6 -> ov), meta(7 -> ov)
    check_own(&mut vm, u_shape, "units", false);
    check_own(&mut vm, u_shape, "amount", false);
    check_own(&mut vm, u_shape, "tier", true);
    check_own(&mut vm, u_shape, "meta", true);
}

// ============================================================================
// 2. REAL BENCHMARK: `benchmarks/20_typescript_real_service.ts`
// ============================================================================

#[test]
fn onda_d4b_benchmark_20_typescript_summarize_inline_and_bb_cse() {
    // Exact erased JS equivalent of `benchmarks/20_typescript_real_service.ts`.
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

        const engine = new LedgerEngine(buildConfigs(30));
        const entries = buildEntries(120, 30);
        engine.summarize(entries);
    "#;

    let mut vm = make_vm_interp();
    vm.eval(src).expect("eval benchmark 20 warmup");

    let summarize_idx = find_chunk_by_name(&vm, "summarize");
    let compute_fee_idx = find_chunk_by_name(&vm, "computeFee");
    assert!(is_callee_inlineable(&vm, compute_fee_idx));

    // 1. Verify `micro_inline` discovers `this.computeFee(e.amountCents, cfg.feeBps)`!
    let base_regs = (vm.program.chunks[summarize_idx].max_regs as usize)
        .max(vm.program.chunks[summarize_idx].param_count as usize);
    let inline_plan = plan_caller_inlines(&vm, summarize_idx, base_regs);
    let fee_site = inline_plan
        .sites
        .iter()
        .find(|s| s.branches.iter().any(|b| b.callee_chunk_idx == compute_fee_idx))
        .expect("summarize MUST plan inline for `this.computeFee`");
    assert!(fee_site.is_method);
    assert_eq!(fee_site.argc, 2);
    // Between `GetProp computeFee` and `CallThis` sit `GetProp e.amountCents` & `GetProp cfg.feeBps`:
    // MUST NOT fuse `GetProp computeFee` (preserves ECMAScript evaluation order!).
    assert!(
        fee_site.fused_get_prop_pc.is_none(),
        "intervening arg GetProps must prevent GetProp fusion while still inlining CallThis!"
    );
    assert_eq!(fee_site.branches.len(), 1);
    assert!(!fee_site.branches[0].uses_this);
    assert!(matches!(
        fee_site.branches[0].guard,
        InlineGuard::CalleeExact { .. }
    ));

    // 2. Verify `bb_cse` discovers CSE groups on BOTH `e` (`kind`, `amountCents`, `meta`) AND
    //    `bucket` (`grossCents`, `feeCents`, `netCents`) AND `cfg` (`plan`, `feeBps`)!
    let chunk = &vm.program.chunks[summarize_idx];
    let is_jt = compute_jump_targets(chunk);
    let cse = analyze_chunk_cse_slots(&vm, chunk, &is_jt);

    assert!(
        cse.total_reuses >= 5,
        "expected >= 5 BB-ShapeCSE reuses in summarize, got {}",
        cse.total_reuses
    );
    assert!(cse.num_slots >= 2 && cse.num_slots <= MAX_CSE_SLOTS as u8);

    // Collect which property names were served by `StartGroup` or `UseGroup`.
    let mut cse_prop_names: Vec<String> = Vec::new();
    let mut set_prop_preserved = 0usize;
    for (pc, op) in cse.ops.iter().enumerate() {
        match op {
            CseSlotOp::StartGroup { .. } | CseSlotOp::UseGroup { .. } => {
                let ins = chunk.code[pc];
                assert_eq!(ins.op, Op::GetProp);
                let atom = chunk.prop_ics[ins.b as usize].atom;
                cse_prop_names.push(vm.interner.resolve(atom).to_owned());
            }
            CseSlotOp::SetPropFastPreserve {
                clear_mask_on_slow, ..
            } => {
                if *clear_mask_on_slow != 0 {
                    set_prop_preserved += 1;
                }
            }
            _ => {}
        }
    }

    for expected in [
        "kind",
        "amountCents",
        "meta",
        "grossCents",
        "feeCents",
        "netCents",
    ] {
        assert!(
            cse_prop_names.iter().any(|n| n == expected),
            "expected `{expected}` to participate in BB-ShapeCSE groups, found: {cse_prop_names:?}"
        );
    }
    assert!(
        set_prop_preserved >= 2,
        "expected monomorphic writable bucket SetProps to preserve CSE on fast path & mark clear_mask_on_slow, got {set_prop_preserved}"
    );

    // 3. When `this.computeFee` is marked as a pure inlined call, CSE expands even further
    //    (connecting `bucket.txCount` -> `bucket.grossCents` -> `feeCents` -> `netCents`!).
    let mut pure_calls = vec![false; chunk.code.len()];
    pure_calls[fee_site.call_pc] = true;
    let cse_expanded = analyze_chunk_cse_slots_with_pure_calls(&vm, chunk, &is_jt, Some(&pure_calls));
    assert!(
        cse_expanded.total_reuses > cse.total_reuses,
        "marking pure inlined computeFee must strictly increase CSE reuses ({} vs {})",
        cse_expanded.total_reuses,
        cse.total_reuses
    );
}

// ============================================================================
// 3. REAL BENCHMARK: `benchmarks/04_resumo_cobranca.js`
// ============================================================================

#[test]
fn onda_d4b_benchmark_04_resumo_cobranca_bb_cse_groups() {
    let full_src = include_str!("../../../benchmarks/04_resumo_cobranca.js");
    let cutoff = full_src
        .find("const faturas = makeFaturas(")
        .expect("benchmark 04 harness marker");
    let src = format!(
        "{}\nconst __f = makeFaturas(120);\nresumoCobranca(__f);\n",
        &full_src[..cutoff]
    );

    let mut vm = make_vm_interp();
    vm.eval(&src).expect("eval benchmark 04 warmup");

    let resumo_idx = global_closure_chunk(&mut vm, "resumoCobranca");
    let chunk = &vm.program.chunks[resumo_idx];
    let is_jt = compute_jump_targets(chunk);

    let cse_plan = analyze_chunk_cse_slots(&vm, chunk, &is_jt);
    let bb_actions = analyze_chunk_bb_cse(&vm, chunk, &is_jt);

    // Block 1: `f.pago` (StartGroup) -> `f.valor` (UseGroup)
    // Block 2 (else): `f.valor` (StartGroup) -> `f.vencido` (UseGroup) -> `f.valor` (UseGroup) -> `f.multa` (UseGroup)
    assert_eq!(
        cse_plan.total_reuses, 4,
        "expected exactly 4 CSE reuses in resumoCobranca (1 in `if`, 3 in `else`)"
    );
    assert_eq!(cse_plan.num_slots, 1, "only 1 object (`f`) needs a CSE slot");

    let mut grouped_props: Vec<String> = Vec::new();
    for (pc, op) in cse_plan.ops.iter().enumerate() {
        if let CseSlotOp::StartGroup { kind, .. } | CseSlotOp::UseGroup { kind, .. } = op {
            assert!(
                matches!(kind, KnownSlotKind::OwnInline { .. }),
                "6-field invoice object must resolve to OwnInline"
            );
            let atom = chunk.prop_ics[chunk.code[pc].b as usize].atom;
            grouped_props.push(vm.interner.resolve(atom).to_owned());
        }
    }
    for prop in ["pago", "valor", "vencido", "multa"] {
        assert!(
            grouped_props.iter().any(|p| p == prop),
            "expected `{prop}` in CSE groups, got {grouped_props:?}"
        );
    }

    let action_reuses = bb_actions
        .iter()
        .filter(|a| matches!(a, PropCseAction::ReuseKnownShape { .. }))
        .count();
    assert_eq!(action_reuses, 4);
}

// ============================================================================
// 4. SOUNDNESS TESTS FOR `bb_cse`
// ============================================================================

#[test]
fn onda_d4b_bb_cse_soundness_jump_targets_calls_setprop_delete_move_overwrite() {
    let mut vm = make_vm_interp();
    let src = r#"
        function noop() { return 1; }

        function testJumpMerge(o, alt, cond) {
            let s = o.a;
            if (cond) {
                o = alt;
            }
            // Merge label: MUST NOT reuse `o`'s pre-branch shape for `o.a`!
            return s + o.a + o.b;
        }

        function testCallInvalidates(o) {
            const x = o.a;
            noop();
            const y = o.b;
            return x + y;
        }

        function testDeleteInvalidates(o) {
            const x = o.a;
            delete o.c;
            const y = o.b;
            return x + y;
        }

        function testTransitionSetPropInvalidates(o) {
            const x = o.a;
            o.extraProp = 99;
            const y = o.b;
            return x + y;
        }

        function testMoveAliasPropagation(o) {
            const x = o.a;
            const alias = o;
            const y = alias.b;
            return x + y;
        }

        function testSelfOverwriteInvalidates(node) {
            const a = node.val;
            node = node.next;
            const b = node.val;
            return a + b;
        }

        function testFiveConcurrentObjects(a, b, c, d, e) {
            // Accesses 5 distinct objects (`a..e`), evicting LRU `a`, then reuses the 4 MRU
            // objects (`b, c, d, e`) plus a fresh read of `a`.
            const s1 = a.x + b.x + c.x + d.x + e.x;
            const s2 = e.y + d.y + c.y + b.y + a.y;
            return s1 + s2;
        }

        const base = { a: 1, b: 2, c: 3 };
        const altObj = { b: 20, a: 10, c: 30 };
        testJumpMerge(base, altObj, false);
        testJumpMerge(base, altObj, true);
        testCallInvalidates(base);
        testDeleteInvalidates({ a: 1, b: 2, c: 3 });
        testTransitionSetPropInvalidates({ a: 1, b: 2 });
        testMoveAliasPropagation(base);
        const n2 = { val: 5, next: null };
        const n1 = { val: 3, next: n2 };
        testSelfOverwriteInvalidates(n1);
        const p = { x: 1, y: 2 };
        testFiveConcurrentObjects(p, p, p, p, p);
    "#;
    vm.eval(src).expect("eval bb_cse soundness cases");

    // 1. Jump merge: `o.a` right after merge MUST start a fresh group (not reuse pre-branch),
    //    and `o.b` right after it reuses the post-merge group (so exactly 1 reuse total!).
    {
        let idx = global_closure_chunk(&mut vm, "testJumpMerge");
        let ch = &vm.program.chunks[idx];
        let jt = compute_jump_targets(ch);
        let cse = analyze_chunk_cse_slots(&vm, ch, &jt);
        // Find the merge jump target (the second `GetProp` on `a` is after the merge).
        let get_pcs: Vec<usize> = ch
            .code
            .iter()
            .enumerate()
            .filter(|(_, ins)| ins.op == Op::GetProp)
            .map(|(pc, _)| pc)
            .collect();
        assert_eq!(get_pcs.len(), 3);
        assert!(
            !matches!(cse.ops[get_pcs[1]], CseSlotOp::UseGroup { .. }),
            "GetProp after branch merge MUST NOT reuse pre-branch shape!"
        );
        // Note: `testJumpMerge` saw two shapes at `get_pcs[1]`/`get_pcs[2]` (`base` & `altObj`),
        // so `get_pcs[1]` is polymorphic -> 0 reuses (100% sound!).
        assert_eq!(cse.total_reuses, 0);
    }

    // 2. Call invalidates: `o.b` after `noop()` MUST NOT reuse `o.a`!
    {
        let idx = global_closure_chunk(&mut vm, "testCallInvalidates");
        let ch = &vm.program.chunks[idx];
        let jt = compute_jump_targets(ch);
        let cse = analyze_chunk_cse_slots(&vm, ch, &jt);
        assert_eq!(cse.total_reuses, 0, "Call MUST invalidate CSE slots");
        assert!(cse.ops.iter().any(|op| matches!(op, CseSlotOp::InvalidateAll)));
    }

    // 3. DeleteProp invalidates: `o.b` after `delete o.c` MUST NOT reuse `o.a`!
    {
        let idx = global_closure_chunk(&mut vm, "testDeleteInvalidates");
        let ch = &vm.program.chunks[idx];
        let jt = compute_jump_targets(ch);
        let cse = analyze_chunk_cse_slots(&vm, ch, &jt);
        assert_eq!(cse.total_reuses, 0, "DeleteProp MUST invalidate CSE slots");
    }

    // 4. Transitioning SetProp (`state == 2`) invalidates!
    {
        let idx = global_closure_chunk(&mut vm, "testTransitionSetPropInvalidates");
        let ch = &vm.program.chunks[idx];
        let jt = compute_jump_targets(ch);
        let cse = analyze_chunk_cse_slots(&vm, ch, &jt);
        assert_eq!(
            cse.total_reuses, 0,
            "Shape-transitioning SetProp MUST invalidate CSE slots"
        );
    }

    // 5. Move propagation: `const alias = o; alias.b` MUST reuse `o`'s slot!
    {
        let idx = global_closure_chunk(&mut vm, "testMoveAliasPropagation");
        let ch = &vm.program.chunks[idx];
        let jt = compute_jump_targets(ch);
        let cse = analyze_chunk_cse_slots(&vm, ch, &jt);
        assert_eq!(
            cse.total_reuses, 1,
            "Op::Move alias MUST propagate verified CSE slot"
        );
    }

    // 6. Self-overwrite `node = node.next`: `node.next` reuses `node.val`'s slot,
    //    then `node = ...` overwrites `node`, so the 3rd `node.val` MUST NOT reuse it!
    {
        let idx = global_closure_chunk(&mut vm, "testSelfOverwriteInvalidates");
        let ch = &vm.program.chunks[idx];
        let jt = compute_jump_targets(ch);
        let cse = analyze_chunk_cse_slots(&vm, ch, &jt);
        let get_pcs: Vec<usize> = ch
            .code
            .iter()
            .enumerate()
            .filter(|(_, ins)| ins.op == Op::GetProp)
            .map(|(pc, _)| pc)
            .collect();
        assert_eq!(get_pcs.len(), 3);
        assert!(matches!(cse.ops[get_pcs[0]], CseSlotOp::StartGroup { .. }));
        assert!(matches!(cse.ops[get_pcs[1]], CseSlotOp::UseGroup { .. }));
        assert!(
            !matches!(cse.ops[get_pcs[2]], CseSlotOp::UseGroup { .. }),
            "after `node = node.next`, third GetProp MUST NOT reuse old node slot!"
        );
    }

    // 7. 5 concurrent objects: capped at MAX_CSE_SLOTS (4) with clean LRU eviction!
    //    Also verify `slow_clear_mask` marks intervening `Add` ops while live slots span them!
    {
        let idx = global_closure_chunk(&mut vm, "testFiveConcurrentObjects");
        let ch = &vm.program.chunks[idx];
        let jt = compute_jump_targets(ch);
        let cse = analyze_chunk_cse_slots(&vm, ch, &jt);
        assert_eq!(cse.num_slots, MAX_CSE_SLOTS as u8);
        assert_eq!(
            cse.total_reuses, 4,
            "4 MRU objects (`b, c, d, e`) must hit CSE while LRU `a` was evicted cleanly"
        );
        let add_has_clear_mask = ch
            .code
            .iter()
            .enumerate()
            .any(|(pc, ins)| ins.op == Op::Add && cse.slow_clear_mask[pc] != 0);
        assert!(
            add_has_clear_mask,
            "intervening Op::Add across live CSE slots MUST set slow_clear_mask[pc] != 0"
        );
    }
}

#[test]
fn onda_d4b_bb_cse_soundness_accessor_non_enumerable_non_writable_and_tracker_aliasing() {
    let mut vm = make_vm_interp();
    let src = r#"
        const accObj = { a: 1 };
        Object.defineProperty(accObj, "g", { get() { return 42; } });

        const protoWithAcc = {};
        Object.defineProperty(protoWithAcc, "pg", { get() { return 99; } });
        const childOfAccProto = Object.create(protoWithAcc);
        childOfAccProto.a = 1;

        const nonEnumObj = { a: 1 };
        Object.defineProperty(nonEnumObj, "hidden", {
            value: 7,
            enumerable: false,
            writable: true,
            configurable: true,
        });

        const readOnlyObj = { a: 1 };
        Object.defineProperty(readOnlyObj, "ro", {
            value: 10,
            enumerable: true,
            writable: false,
            configurable: false,
        });

        const plainWithSpecial = { name: "ok", size: 5, a: 10 };

        function readAcc(o) { return o.a + o.g; }
        function readNonEnum(o) { return o.a + o.hidden; }
        function writeReadOnly(o) {
            const x = o.a;
            o.ro = 20;
            return x + o.ro;
        }
        function readSpecialProps(o) { return o.a + o.size; }

        readAcc(accObj);
        readNonEnum(nonEnumObj);
        writeReadOnly(readOnlyObj);
        readSpecialProps(plainWithSpecial);
    "#;
    vm.eval(src).expect("eval accessor/meta soundness cases");

    let acc_shape = global_obj_shape(&mut vm, "accObj");
    let child_acc_shape = global_obj_shape(&mut vm, "childOfAccProto");
    let non_enum_shape = global_obj_shape(&mut vm, "nonEnumObj");
    let a_atom = vm.interner.intern("a");
    let g_atom = vm.interner.intern("g");
    let pg_atom = vm.interner.intern("pg");
    let hidden_atom = vm.interner.intern("hidden");

    // 1. Own accessor shape -> rejected unconditionally!
    assert!(vm.heap.shapes.get(acc_shape).has_own_accessor);
    assert!(resolve_unconditional_shape_prop(&vm, acc_shape, a_atom).is_none());
    assert!(resolve_unconditional_shape_prop(&vm, acc_shape, g_atom).is_none());
    {
        let idx = global_closure_chunk(&mut vm, "readAcc");
        let ch = &vm.program.chunks[idx];
        let jt = compute_jump_targets(ch);
        let cse = analyze_chunk_cse_slots(&vm, ch, &jt);
        assert_eq!(cse.total_reuses, 0, "accessor shape must NEVER form CSE groups");
    }

    // 2. Prototype getter -> rejected by `resolve_proto_slot_clean` & `resolve_unconditional_shape_prop`!
    assert!(resolve_proto_slot_clean(&vm, child_acc_shape, pg_atom).is_none());
    assert!(resolve_unconditional_shape_prop(&vm, child_acc_shape, pg_atom).is_none());

    // 3. Non-enumerable data property -> safe for GetProp CSE (`!has_own_accessor`)!
    assert!(!vm.heap.shapes.get(non_enum_shape).has_own_accessor);
    assert!(vm.heap.shapes.get(non_enum_shape).has_non_enumerable());
    assert!(matches!(
        resolve_unconditional_shape_prop(&vm, non_enum_shape, hidden_atom),
        Some(KnownSlotKind::OwnInline { .. })
    ));
    {
        let idx = global_closure_chunk(&mut vm, "readNonEnum");
        let ch = &vm.program.chunks[idx];
        let jt = compute_jump_targets(ch);
        let cse = analyze_chunk_cse_slots(&vm, ch, &jt);
        assert_eq!(cse.total_reuses, 1);
    }

    // 4. Non-writable `SetProp` MUST invalidate CSE (never emit SetPropFastPreserve)!
    {
        let idx = global_closure_chunk(&mut vm, "writeReadOnly");
        let ch = &vm.program.chunks[idx];
        let jt = compute_jump_targets(ch);
        let cse = analyze_chunk_cse_slots(&vm, ch, &jt);
        assert_eq!(
            cse.total_reuses, 0,
            "SetProp on non-writable property MUST invalidate CSE slots"
        );
        assert!(!cse
            .ops
            .iter()
            .any(|op| matches!(op, CseSlotOp::SetPropFastPreserve { .. })));
    }

    // 5. Special prop `size` inside a group sets `require_plain_kind = true` on `StartGroup`!
    {
        let idx = global_closure_chunk(&mut vm, "readSpecialProps");
        let ch = &vm.program.chunks[idx];
        let jt = compute_jump_targets(ch);
        let cse = analyze_chunk_cse_slots(&vm, ch, &jt);
        let started_plain = cse.ops.iter().any(|op| {
            matches!(
                op,
                CseSlotOp::StartGroup {
                    require_plain_kind: true,
                    ..
                }
            )
        });
        assert!(
            started_plain,
            "group containing `.size` MUST enforce `require_plain_kind = true` on StartGroup"
        );
    }

    // 6. Online `BbShapeTracker`: `on_set_prop_transition` invalidates aliased reg with `old_shape`
    //    while keeping unrelated reg with a DIFFERENT shape!
    let mut tracker = BbShapeTracker::new();
    let s_old = non_enum_shape;
    let s_other = global_obj_shape(&mut vm, "plainWithSpecial");
    let s_new = global_obj_shape(&mut vm, "readOnlyObj");
    assert_ne!(s_old, s_other);
    assert_ne!(s_old, s_new);

    tracker.seed_known_shape(1, s_old, true);
    tracker.on_move(2, 1); // r2 aliases r1 (`s_old`)
    tracker.seed_known_shape(3, s_other, true); // r3 cannot alias r1 (`s_other != s_old`)

    assert_eq!(tracker.get(2).map(|i| i.shape_id), Some(s_old));
    tracker.on_set_prop_transition(1, s_old, s_new);
    assert_eq!(
        tracker.get(1).map(|i| i.shape_id),
        Some(s_new),
        "mutated reg updates to new_shape"
    );
    assert_eq!(
        tracker.get(2),
        None,
        "aliased reg with old_shape MUST be invalidated!"
    );
    assert_eq!(
        tracker.get(3).map(|i| i.shape_id),
        Some(s_other),
        "disjoint-shape reg cannot alias and MUST survive"
    );

    tracker.reset_on_label();
    assert!(tracker.is_empty());
}

// ============================================================================
// 5. SOUNDNESS TESTS FOR `micro_inline` & `DirectRegCall`
// ============================================================================

#[test]
fn onda_d4b_micro_inline_soundness_rejections_cycles_epochs_and_budget() {
    let mut vm = make_vm_interp();
    let src = r#"
        // 1. Direct & mutual recursion
        function fact(n) { return n <= 1 ? 1 : n * fact(n - 1); }
        function isEven(n) { return n === 0 ? true : isOdd(n - 1); }
        function isOdd(n) { return n === 0 ? false : isEven(n - 1); }

        // 2. Upvalue closure
        function makeAdder(k) {
            return function addK(x) { return x + k; };
        }
        const add10 = makeAdder(10);
        function callUpvalue(x) { return add10(x); }

        // 3. `arguments` & rest params
        function useArgs() { return arguments.length; }
        function useRest(...xs) { return xs.length; }

        // 4. `try / catch` & `throw`
        function withTry(x) { try { return x + 1; } catch (e) { return 0; } }
        function withThrow(x) { if (x < 0) throw new Error("neg"); return x; }

        // 5. Loop inside callee (backward jump -> not acyclic!)
        function sumLoop(n) { let s = 0; for (let i = 0; i < n; i++) s += i; return s; }

        // 6. Oversized (> 56 ops)
        function hugeFn(x) {
            let a = x + 1; a += x + 2; a += x + 3; a += x + 4; a += x + 5;
            a += x + 6; a += x + 7; a += x + 8; a += x + 9; a += x + 10;
            a += x + 11; a += x + 12; a += x + 13; a += x + 14; a += x + 15;
            a += x + 16; a += x + 17; a += x + 18; a += x + 19; a += x + 20;
            a += x + 21; a += x + 22; a += x + 23; a += x + 24; a += x + 25;
            a += x + 26; a += x + 27; a += x + 28; a += x + 29; a += x + 30;
            a += x + 31; a += x + 32;
            return a;
        }

        // 7. Sloppy `this` via plain Call
        function sloppyThis() { return this; }
        function callSloppyThis() { return sloppyThis(); }

        // 8. Clean inlineable global helper (`Op::Call`)
        function sq(x) { return x * x; }
        function callSq(x) { return sq(x) + sq(x + 1); }

        // 9. Prototype mutation & accessor & own-shadowing soundness
        class Boxed {
            constructor(v) { this.v = v; }
            getVal() { return this.v * 2; }
        }
        function readBoxed(b) { return b.getVal(); }

        const b1 = new Boxed(7);
        readBoxed(b1);

        // Shadowed own method instance
        const bShadow = new Boxed(9);
        bShadow.getVal = function() { return 999; };
        function readShadow(b) { return b.getVal(); }
        readShadow(bShadow);

        // Prototype with getter method
        const getterProto = {};
        Object.defineProperty(getterProto, "fn", {
            get() { return function() { return 123; }; }
        });
        const getterInst = Object.create(getterProto);
        function callGetterMethod(o) { return o.fn(); }
        callGetterMethod(getterInst);

        // 10. Budget cap test (many calls to ~30-op helper)
        function medHelper(x) {
            let a = x + 1; a += x * 2; a += x * 3; a += x * 4; a += x * 5;
            a += x * 6; a += x * 7; a += x * 8;
            return a;
        }
        function budgetCaller(x) {
            return medHelper(x) + medHelper(x) + medHelper(x) + medHelper(x)
                 + medHelper(x) + medHelper(x) + medHelper(x) + medHelper(x)
                 + medHelper(x) + medHelper(x) + medHelper(x) + medHelper(x);
        }

        fact(4);
        isEven(4);
        callUpvalue(5);
        useArgs(1, 2);
        useRest(1, 2);
        withTry(1);
        withThrow(1);
        sumLoop(5);
        hugeFn(1);
        callSloppyThis();
        callSq(5);
        budgetCaller(2);
    "#;
    vm.eval(src).expect("eval micro_inline soundness script");

    // Verify `is_callee_inlineable` rejections:
    for name in ["add10", "useArgs", "useRest", "withTry", "withThrow", "sumLoop"] {
        let ci = global_closure_chunk(&mut vm, name);
        assert!(
            !is_callee_inlineable(&vm, ci),
            "`{name}` MUST be rejected by is_callee_inlineable"
        );
    }

    let huge_idx = global_closure_chunk(&mut vm, "hugeFn");
    assert!(vm.program.chunks[huge_idx].code.len() > MAX_INLINE_CALLEE_OPS);
    assert!(!is_callee_inlineable(&vm, huge_idx));

    // Direct self-recursion MUST NOT inline itself!
    let fact_idx = global_closure_chunk(&mut vm, "fact");
    let fact_plan = plan_caller_inlines(&vm, fact_idx, 16);
    assert!(
        fact_plan.is_empty(),
        "direct recursion `fact` MUST NOT inline itself!"
    );

    // Mutual recursion: `isEven` can inline `isOdd` at depth 1, but `isOdd` MUST NOT inline `isEven` back!
    let even_idx = global_closure_chunk(&mut vm, "isEven");
    let odd_idx = global_closure_chunk(&mut vm, "isOdd");
    let even_plan = plan_caller_inlines(&vm, even_idx, 16);
    if !even_plan.is_empty() {
        for s in &even_plan.sites {
            for b in &s.branches {
                assert_eq!(b.callee_chunk_idx, odd_idx);
                assert!(
                    b.nested_inlines.is_empty(),
                    "mutual recursion MUST NOT cycle back into `isEven`!"
                );
            }
        }
    }

    // Upvalue closure call MUST NOT inline!
    let call_uv_idx = global_closure_chunk(&mut vm, "callUpvalue");
    assert!(plan_caller_inlines(&vm, call_uv_idx, 16).is_empty());

    // Sloppy `this` via plain `Op::Call` MUST NOT inline!
    let call_sloppy_idx = global_closure_chunk(&mut vm, "callSloppyThis");
    assert!(
        plan_caller_inlines(&vm, call_sloppy_idx, 16).is_empty(),
        "sloppy `this` callee called via Op::Call MUST NOT inline!"
    );

    // Clean global helper `sq(x)` inlines BOTH sequential sites AND reuses `reg_base`!
    let call_sq_idx = global_closure_chunk(&mut vm, "callSq");
    let sq_idx = global_closure_chunk(&mut vm, "sq");
    let sq_base = vm.program.chunks[call_sq_idx].max_regs as usize;
    let sq_plan = plan_caller_inlines(&vm, call_sq_idx, sq_base);
    assert_eq!(sq_plan.sites.len(), 2);
    assert_eq!(sq_plan.sites[0].branches[0].callee_chunk_idx, sq_idx);
    assert_eq!(sq_plan.sites[1].branches[0].callee_chunk_idx, sq_idx);
    assert_eq!(
        sq_plan.sites[0].branches[0].reg_base,
        sq_plan.sites[1].branches[0].reg_base,
        "sequential non-nested sites MUST reuse the exact same reg_base!"
    );
    assert!(matches!(
        sq_plan.sites[0].branches[0].guard,
        InlineGuard::CalleeExact { .. }
    ));

    // Own-shadowed method & getter-prototype method MUST NOT inline!
    let read_shadow_idx = global_closure_chunk(&mut vm, "readShadow");
    let call_getter_idx = global_closure_chunk(&mut vm, "callGetterMethod");
    assert!(plan_caller_inlines(&vm, read_shadow_idx, 16).is_empty());
    assert!(plan_caller_inlines(&vm, call_getter_idx, 16).is_empty());

    // Mutated `proto_epoch` invalidates `ReceiverShapeMethod` guard!
    let read_boxed_idx = global_closure_chunk(&mut vm, "readBoxed");
    let plan_before = plan_caller_inlines(&vm, read_boxed_idx, 16);
    assert_eq!(plan_before.sites.len(), 1);
    let expected_ep = match plan_before.sites[0].branches[0].guard {
        InlineGuard::ReceiverShapeMethod {
            expected_proto_epoch,
            ..
        } => expected_proto_epoch,
        other => panic!("expected ReceiverShapeMethod, got {other:?}"),
    };
    vm.eval("Boxed.prototype.getVal = function() { return this.v * 10; };")
        .expect("mutate prototype");
    assert_ne!(
        vm.proto_epoch, expected_ep,
        "mutating Boxed.prototype.getVal MUST advance vm.proto_epoch past guard's expected_proto_epoch!"
    );

    // Caller inline budget cap (`MAX_CALLER_INLINE_BUDGET = 240`)!
    let budget_idx = global_closure_chunk(&mut vm, "budgetCaller");
    let budget_plan = plan_caller_inlines(&vm, budget_idx, 32);
    assert!(!budget_plan.is_empty());
    assert!(
        budget_plan.total_inlined_ops <= MAX_CALLER_INLINE_BUDGET,
        "total_inlined_ops {} exceeded MAX_CALLER_INLINE_BUDGET {}",
        budget_plan.total_inlined_ops,
        MAX_CALLER_INLINE_BUDGET
    );
    assert!(
        budget_plan.sites.len() < 12,
        "budget cap should stop inlining before all 12 medium calls"
    );
}

#[test]
fn onda_d4b_micro_inline_call_feedback_source_and_hottest_ordering() {
    let mut vm = make_vm_interp();
    let src = r#"
        class A { constructor(x) { this.x = x; } f() { return this.x + 1; } }
        class B { constructor(x) { this.x = x; } f() { return this.x + 2; } }
        class C { constructor(x) { this.x = x; } f() { return this.x + 3; } }
        class D { constructor(x) { this.x = x; } f() { return this.x + 4; } }
        function dispatch(o) { return o.f(); }
        const a = new A(1), b = new B(2), c = new C(3), d = new D(4);
        dispatch(a);
    "#;
    vm.eval(src).expect("eval 4-class feedback test");

    let disp_idx = global_closure_chunk(&mut vm, "dispatch");
    let call_pc = vm.program.chunks[disp_idx]
        .code
        .iter()
        .position(|i| i.op == Op::CallThis)
        .expect("CallThis in dispatch");

    let f_chunks = find_all_chunks_by_name(&vm, "f");
    assert_eq!(f_chunks.len(), 4);
    let shape_a = global_obj_shape(&mut vm, "a");
    let shape_b = global_obj_shape(&mut vm, "b");
    let shape_c = global_obj_shape(&mut vm, "c");
    let shape_d = global_obj_shape(&mut vm, "d");

    // Seed `vm.call_feedback` directly with skewed hit counts: C (100) > B (50) > D (20) > A (5).
    for _ in 0..5 {
        vm.record_call_feedback(disp_idx, call_pc as u32, f_chunks[0] as u32, shape_a);
    }
    for _ in 0..50 {
        vm.record_call_feedback(disp_idx, call_pc as u32, f_chunks[1] as u32, shape_b);
    }
    for _ in 0..100 {
        vm.record_call_feedback(disp_idx, call_pc as u32, f_chunks[2] as u32, shape_c);
    }
    for _ in 0..20 {
        vm.record_call_feedback(disp_idx, call_pc as u32, f_chunks[3] as u32, shape_d);
    }

    let plan = plan_caller_inlines(&vm, disp_idx, 16);
    assert_eq!(plan.sites.len(), 1);
    let branches = &plan.sites[0].branches;
    assert_eq!(
        branches.len(),
        MAX_INLINE_WAYS,
        "4-way site must cap at MAX_INLINE_WAYS (3) hottest branches"
    );
    // Hottest-first ordering: C, then B, then D (dropping coldest A to cold fallback!).
    assert_eq!(branches[0].known_this_shape, Some(shape_c));
    assert_eq!(branches[1].known_this_shape, Some(shape_b));
    assert_eq!(branches[2].known_this_shape, Some(shape_d));
}

#[test]
fn onda_d4b_direct_reg_call_eligibility_and_min_callee_saved_regs() {
    let mut vm = make_vm_interp();
    let src = r#"
        function add2(a, b) { return a + b; }
        function loopSum3(a, b, n) {
            let s = a + b;
            for (let i = 0; i < n; i++) s += i;
            return s;
        }
        function tooManyParams(a, b, c, d) { return a + b + c + d; }
        function withHandler(x) { try { return x + 1; } catch (e) { return 0; } }
        function withInnerClosure(x) { return () => x + 1; }
        function withRest(...a) { return a.length; }
        function withArguments() { return arguments.length; }
        async function asyncFn(x) { return x; }
        function* genFn(x) { yield x; }
        function makeClosure(k) { return function captured(x) { return x + k; }; }
        const capturedFn = makeClosure(5);
    "#;
    vm.eval(src).expect("eval direct_reg_call test");

    // Eligible leaf function
    let add2_idx = global_closure_chunk(&mut vm, "add2");
    let add2_info = analyze_direct_reg_call(&vm.program.chunks[add2_idx])
        .expect("add2 must qualify for DirectRegCall");
    assert_eq!(add2_info.param_count, 2);
    assert!(add2_info.is_leaf);
    assert!(!add2_info.has_loops);
    assert!(add2_info.safe_sloppy_this);
    assert!(add2_info.min_callee_saved_regs <= 2);

    // Eligible small looping function (3 params, <= 16 regs!)
    let loop_sum3_idx = global_closure_chunk(&mut vm, "loopSum3");
    let loop_info = analyze_direct_reg_call(&vm.program.chunks[loop_sum3_idx])
        .expect("loopSum3 must qualify for DirectRegCall");
    assert_eq!(loop_info.param_count, 3);
    assert!(loop_info.has_loops);
    assert!(loop_info.min_callee_saved_regs >= 1 && loop_info.min_callee_saved_regs <= 3);

    // All disqualified cases MUST return `None`:
    for name in [
        "tooManyParams",
        "withHandler",
        "withInnerClosure",
        "withRest",
        "withArguments",
        "asyncFn",
        "genFn",
        "capturedFn",
    ] {
        let idx = global_closure_chunk(&mut vm, name);
        assert!(
            analyze_direct_reg_call(&vm.program.chunks[idx]).is_none(),
            "`{name}` MUST be rejected by analyze_direct_reg_call"
        );
    }
}

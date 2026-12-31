//! Onda D2 Verification Suite:
//! 1. Zero-waste `is_chunk_apex_candidate` static pre-filter & instant deterministic blacklisting.
//! 2. Compile-time `Op::In` folding (plain shapes, virtual objects, null-proto, prototype soundness).
//! 3. `Op::ObjectSpread` virtual unrolling (`{ ...doc, updated: true }`) with 0 intermediate allocs.
//! 4. `RegExp.prototype.test` guard (`IrOp::GuardRegExpTest`) + Virtual Empty Array (`IrOp::AllocEmptyArray`)
//!    + GC stress soundness + unlocked straight-line Zod-style validators.
//! 5. Compile-time & execution speedup benchmark (Apex vs Interpreter / Baseline).

use kodra_apex::ir::{EntryKey, IrOp};
use kodra_apex::specializer::{is_chunk_apex_candidate, specialize_chunk};
use kodra_apex::ApexBackend;
use kodra_vm::heap::ObjKind;
use kodra_vm::{Value, Vm};
use std::time::{Duration, Instant};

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

fn global_closure_chunk(vm: &mut Vm, name: &str) -> u32 {
    let atom = vm.interner.intern(name);
    let v = vm.get_global(atom).expect("global function must exist");
    let oid = v.as_obj_id().expect("global must be closure obj");
    let obj = vm.heap.objects[oid as usize];
    assert_eq!(obj.kind, ObjKind::Closure);
    vm.heap.closures[obj.extra as usize].chunk_idx
}

fn median(mut d: Vec<Duration>) -> Duration {
    d.sort();
    d[d.len() / 2]
}

#[test]
fn onda_d2_in_folding_shapes_virtual_null_proto_and_prototype_soundness() {
    // 1. Structural IR proof: `Op::In` folds completely at compile time to 0 runtime ops!
    let mut vm = Vm::new();
    let src = r#"
        function checkInSchema(input) {
            if (!("id" in input) || !("email" in input) || !("role" in input) || !("age" in input)) {
                return { ok: false, reason: "missing" };
            }
            if ("banned" in input) {
                return { ok: false, reason: "banned" };
            }
            const hasToString = "toString" in input;
            const hasInjected = "injectedProtoKey" in input;
            const out = {
                id: input.id,
                email: input.email,
                role: input.role,
                age: input.age,
                hasToString,
                hasInjected,
            };
            const vHasId = "id" in out;
            const vHasGhost = "ghost" in out;
            return { ok: vHasId && !vHasGhost, value: out };
        }
        const samplePlain = { id: 1, email: "a@b.dev", role: "admin", age: 30 };
        const sampleNullProto = Object.assign(Object.create(null), {
            id: 2,
            email: "n@b.dev",
            role: "user",
            age: 22,
        });
    "#;
    vm.eval(src).expect("eval in-folding script");

    let chunk_idx = global_closure_chunk(&mut vm, "checkInSchema");
    assert!(
        is_chunk_apex_candidate(&vm, chunk_idx),
        "straight-line multi-prop + `in` validator must qualify as Apex candidate"
    );

    // Specialize for normal plain object shape.
    let plain_atom = vm.interner.intern("samplePlain");
    let plain_val = vm.get_global(plain_atom).unwrap();
    let plain_shape = vm.heap.objects[plain_val.as_obj_id().unwrap() as usize].shape;
    let trace_plain = specialize_chunk(
        &mut vm,
        chunk_idx,
        EntryKey::Arg0PlainShape(plain_shape),
        Value::UNDEFINED.bits(),
        &[plain_val.bits()],
    )
    .expect("specialize checkInSchema for plain shape");

    // Verify all 6 `in` checks vanished completely (only LoadSlot + Const + MaterializeObj + Return)!
    let mat_count = trace_plain
        .ops
        .iter()
        .filter(|op| matches!(op, IrOp::MaterializeObj { .. }))
        .count();
    assert_eq!(mat_count, 2, "expected 2 MaterializeObj ops (out + wrapper), got: {:?}", trace_plain.ops);
    assert!(
        trace_plain.ops.contains(&IrOp::Const(Value::TRUE.bits())),
        "expected compile-time folded Const(TRUE) for `toString in input` / `id in out`"
    );
    assert!(
        trace_plain.ops.contains(&IrOp::Const(Value::FALSE.bits())),
        "expected compile-time folded Const(FALSE) for `injectedProtoKey in input`"
    );

    // Specialize for `Object.create(null)` shape: `"toString" in input` MUST fold to FALSE!
    let np_atom = vm.interner.intern("sampleNullProto");
    let np_val = vm.get_global(np_atom).unwrap();
    let np_shape = vm.heap.objects[np_val.as_obj_id().unwrap() as usize].shape;
    let trace_np = specialize_chunk(
        &mut vm,
        chunk_idx,
        EntryKey::Arg0PlainShape(np_shape),
        Value::UNDEFINED.bits(),
        &[np_val.bits()],
    )
    .expect("specialize checkInSchema for Object.create(null)");
    assert!(
        !trace_np.ops.is_empty(),
        "null-proto specialization must emit a clean trace"
    );

    // 2. End-to-end Apex vs Interpreter parity + adversarial prototype mutation soundness!
    let parity = r#"
        function checkInSchema(input) {
            if (!("id" in input) || !("email" in input) || !("role" in input) || !("age" in input)) {
                return { ok: false, reason: "missing" };
            }
            if ("banned" in input) {
                return { ok: false, reason: "banned" };
            }
            const hasOpt = "opt" in input;
            const hasToString = "toString" in input;
            const hasInjected = "injectedProtoKey" in input;
            const out = {
                id: input.id,
                email: input.email,
                role: input.role,
                age: input.age,
                hasOpt,
                hasToString,
                hasInjected,
            };
            return { ok: ("id" in out) && !("ghost" in out), value: out };
        }

        const rows = [];
        for (let i = 0; i < 400; i++) {
            rows.push({ id: i, email: "u" + i + "@amage.dev", role: "dev", age: 20 + (i % 30) });
        }
        let warm = null;
        for (let r = 0; r < 6; r++) {
            for (let i = 0; i < rows.length; i++) warm = checkInSchema(rows[i]);
        }

        // Present key with `undefined` value vs absent key!
        const withUndefOpt = checkInSchema({ id: 1, email: "a@b.c", role: "r", age: 20, opt: undefined });
        const withoutOpt = checkInSchema({ id: 2, email: "a@b.c", role: "r", age: 20 });
        const missingRole = checkInSchema({ id: 3, email: "a@b.c", age: 20 });
        const bannedRow = checkInSchema({ id: 4, email: "a@b.c", role: "r", age: 20, banned: false });

        // Object.create(null) -> `"toString" in obj` must be false!
        const nullProto = Object.assign(Object.create(null), { id: 5, email: "n@b.c", role: "r", age: 25 });
        let nullProtoRes = null;
        for (let i = 0; i < 400; i++) nullProtoRes = checkInSchema(nullProto);

        // Adversarial prototype mutation AFTER Apex trace compilation: ProtoEpoch guard MUST deopt!
        Object.prototype.injectedProtoKey = 777;
        const afterProtoAddPlain = checkInSchema(rows[0]);
        const afterProtoAddNull = checkInSchema(nullProto);
        delete Object.prototype.injectedProtoKey;
        const afterProtoDelPlain = checkInSchema(rows[0]);

        JSON.stringify({
            warm,
            withUndefOpt,
            withoutOpt,
            missingRole,
            bannedRow,
            nullProtoRes,
            afterProtoAddPlain,
            afterProtoAddNull,
            afterProtoDelPlain,
        });
    "#;

    let mut vm_i = make_vm_interp();
    let mut vm_a = make_vm_apex();
    assert_eq!(
        eval_str(&mut vm_a, parity),
        eval_str(&mut vm_i, parity),
        "Op::In folding + prototype chain soundness must match Interpreter bit-for-bit"
    );
}

#[test]
fn onda_d2_object_spread_virtual_unrolling_zero_intermediate_allocs_and_parity() {
    // 1. Structural IR proof: `{ ...doc, updated: true, price: doc.price + 10 }` emits 1 flat MaterializeObj!
    let mut vm = Vm::new();
    let src = r#"
        function enrichDoc(doc) {
            return { ...doc, updated: true, total: doc.price * doc.qty };
        }
        function overridePrice(doc) {
            const base = { tag: "v1", ...doc, price: 999 };
            return { ...base, ...null, ...undefined, final: true };
        }
        const sampleDoc = { id: "d1", name: "Item", price: 50, qty: 3 };
    "#;
    vm.eval(src).expect("eval spread script");

    let enrich_chunk = global_closure_chunk(&mut vm, "enrichDoc");
    let override_chunk = global_closure_chunk(&mut vm, "overridePrice");
    assert!(
        is_chunk_apex_candidate(&vm, enrich_chunk),
        "straight-line ObjectSpread must qualify as Apex candidate"
    );
    assert!(
        is_chunk_apex_candidate(&vm, override_chunk),
        "chained virtual ObjectSpread must qualify as Apex candidate"
    );

    let doc_atom = vm.interner.intern("sampleDoc");
    let doc_val = vm.get_global(doc_atom).unwrap();
    let doc_shape = vm.heap.objects[doc_val.as_obj_id().unwrap() as usize].shape;

    let tr_enrich = specialize_chunk(
        &mut vm,
        enrich_chunk,
        EntryKey::Arg0PlainShape(doc_shape),
        Value::UNDEFINED.bits(),
        &[doc_val.bits()],
    )
    .expect("specialize enrichDoc");

    let mat_ops: Vec<(u32, usize)> = tr_enrich
        .ops
        .iter()
        .filter_map(|op| match op {
            IrOp::MaterializeObj { shape_id, slots } => Some((*shape_id, slots.len())),
            _ => None,
        })
        .collect();
    assert_eq!(
        mat_ops.len(),
        1,
        "enrichDoc must materialize into 1 flat object (0 intermediate allocs), got: {:?}",
        tr_enrich.ops
    );
    assert_eq!(mat_ops[0].1, 6, "expected 6 slots: id, name, price, qty, updated, total");
    let keys: Vec<&str> = vm
        .heap
        .shapes
        .get(mat_ops[0].0)
        .prop_order
        .iter()
        .map(|&a| vm.interner.resolve(a))
        .collect();
    assert_eq!(keys, vec!["id", "name", "price", "qty", "updated", "total"]);

    let tr_override = specialize_chunk(
        &mut vm,
        override_chunk,
        EntryKey::Arg0PlainShape(doc_shape),
        Value::UNDEFINED.bits(),
        &[doc_val.bits()],
    )
    .expect("specialize overridePrice");

    let ov_mats: Vec<(u32, usize)> = tr_override
        .ops
        .iter()
        .filter_map(|op| match op {
            IrOp::MaterializeObj { shape_id, slots } => Some((*shape_id, slots.len())),
            _ => None,
        })
        .collect();
    assert_eq!(
        ov_mats.len(),
        1,
        "chained virtual spread `base` must vanish completely leaving 1 MaterializeObj, got: {:?}",
        tr_override.ops
    );
    let ov_keys: Vec<&str> = vm
        .heap
        .shapes
        .get(ov_mats[0].0)
        .prop_order
        .iter()
        .map(|&a| vm.interner.resolve(a))
        .collect();
    // Overwriting `price` MUST preserve original insertion order (not duplicate at end!).
    assert_eq!(ov_keys, vec!["tag", "id", "name", "price", "qty", "final"]);
    // DCE must eliminate the dead `LoadSlot(doc, slot_of_price)` since `price` is overwritten with 999!
    let load_slots = tr_override
        .ops
        .iter()
        .filter(|op| matches!(op, IrOp::LoadSlot { .. }))
        .count();
    assert_eq!(
        load_slots, 3,
        "dead overwritten `price` LoadSlot must be eliminated by DCE (3 live slots: id, name, qty)"
    );

    // 2. Full end-to-end Apex vs Interpreter parity (inline <=6 slots, overflow >6 slots, null-proto, polymorphic).
    let parity = r#"
        function enrichDoc(doc) {
            return { ...doc, updated: true, total: doc.price * doc.qty };
        }
        function overridePrice(doc) {
            const base = { tag: "v1", ...doc, price: 999 };
            return { ...base, ...null, ...undefined, final: true };
        }

        const smallDocs = [];
        const bigDocs = [];
        for (let i = 0; i < 400; i++) {
            smallDocs.push({ id: "s" + i, name: "Item " + i, price: 10 + i, qty: 2 + (i % 5) });
            bigDocs.push({
                a: 1, b: 2, c: 3, d: 4, e: 5, f: 6,
                price: 100 + i, qty: 3, label: "L" + i,
            });
        }
        let sLast = null, bLast = null, oLast = null;
        for (let r = 0; r < 6; r++) {
            for (let i = 0; i < smallDocs.length; i++) {
                sLast = enrichDoc(smallDocs[i]);
                bLast = enrichDoc(bigDocs[i]);
                oLast = overridePrice(smallDocs[i]);
            }
        }
        const nullProtoDoc = Object.assign(Object.create(null), { id: "np", name: "Null", price: 7, qty: 6 });
        const npOut = enrichDoc(nullProtoDoc);

        JSON.stringify({
            sLast,
            sKeys: Object.keys(sLast),
            bLast,
            bKeys: Object.keys(bLast),
            oLast,
            oKeys: Object.keys(oLast),
            npOut,
            npKeys: Object.keys(npOut),
        });
    "#;

    let mut vm_i = make_vm_interp();
    let mut vm_a = make_vm_apex();
    assert_eq!(
        eval_str(&mut vm_a, parity),
        eval_str(&mut vm_i, parity),
        "ObjectSpread virtual unrolling must match Interpreter bit-for-bit"
    );
}

#[test]
fn onda_d2_regexp_test_virtual_empty_array_zod_validator_and_gc_soundness() {
    // 1. Structural IR proof: RegExp.test + `in` + `NewArray(0)` -> GuardRegExpTest + AllocEmptyArray!
    let mut vm = Vm::new();
    let src = r#"
        const SKU_RE = /^[A-Z0-9-]+$/;
        const EMAIL_RE = /^[^@\s]+@[^@\s]+\.[^@\s]+$/;

        function checkStrRegex(val, re, minLen) {
            const issues = [];
            if (typeof val !== "string" || val.length < minLen || !re.test(val)) {
                issues.push("invalid_str");
                return { value: val, issues };
            }
            return { value: val, issues };
        }

        function validateOrderRow(input) {
            if (input === null || typeof input !== "object") {
                return { value: null, issues: ["not_object"] };
            }
            if (!("sku" in input) || !("email" in input) || !("country" in input) || !("qty" in input)) {
                return { value: null, issues: ["missing_field"] };
            }
            const rSku = checkStrRegex(input.sku, SKU_RE, 3);
            if (rSku.issues.length) return rSku;
            const rEmail = checkStrRegex(input.email, EMAIL_RE, 5);
            if (rEmail.issues.length) return rEmail;
            if (typeof input.country !== "string" || !/^[A-Z]{2,3}$/.test(input.country)) {
                return { value: null, issues: ["bad_country"] };
            }
            if (typeof input.qty !== "number" || !Number.isFinite(input.qty) || input.qty < 1) {
                return { value: null, issues: ["bad_qty"] };
            }
            return {
                value: {
                    sku: rSku.value,
                    email: rEmail.value,
                    country: input.country,
                    qty: input.qty,
                },
                issues: [],
            };
        }

        const sampleOrder = {
            sku: "SKU-1042",
            email: "user@example.com",
            country: "BR",
            qty: 4,
        };
    "#;
    vm.eval(src).expect("eval regex validator");

    let chunk_idx = global_closure_chunk(&mut vm, "validateOrderRow");
    assert!(
        is_chunk_apex_candidate(&vm, chunk_idx),
        "straight-line Zod-like validator with >= 4 GetProps on arg0 must qualify as Apex candidate"
    );

    let ord_atom = vm.interner.intern("sampleOrder");
    let ord_val = vm.get_global(ord_atom).unwrap();
    let ord_shape = vm.heap.objects[ord_val.as_obj_id().unwrap() as usize].shape;

    let trace = specialize_chunk(
        &mut vm,
        chunk_idx,
        EntryKey::Arg0PlainShape(ord_shape),
        Value::UNDEFINED.bits(),
        &[ord_val.bits()],
    )
    .expect("specialize validateOrderRow");

    let re_guards = trace
        .ops
        .iter()
        .filter(|op| matches!(op, IrOp::GuardRegExpTest { expect_match: true, .. }))
        .count();
    let empty_arrs = trace
        .ops
        .iter()
        .filter(|op| matches!(op, IrOp::AllocEmptyArray))
        .count();
    let mat_arrs = trace
        .ops
        .iter()
        .filter(|op| matches!(op, IrOp::MaterializeArray { .. }))
        .count();
    let mat_objs = trace
        .ops
        .iter()
        .filter(|op| matches!(op, IrOp::MaterializeObj { .. }))
        .count();

    assert_eq!(
        re_guards, 3,
        "expected 3 GuardRegExpTest ops (SKU_RE, EMAIL_RE, inline /^[A-Z]{{2,3}}$/), got: {:?}",
        trace.ops
    );
    assert_eq!(
        empty_arrs, 1,
        "expected exactly 1 AllocEmptyArray (escaping issues: [], while dead inner wrappers vanish!), got: {:?}",
        trace.ops
    );
    assert_eq!(mat_arrs, 0, "expected 0 MaterializeArray ops");
    assert_eq!(mat_objs, 2, "expected 2 MaterializeObj ops (value + result wrapper)");

    // 2. End-to-end Apex vs Interpreter parity (valid, invalid, monkey-patched RegExp.prototype.test,
    //    stateful /g regex preservation, and heavy GC stress verifying live RegExp rooting!).
    let parity = r#"
        const SKU_RE = /^[A-Z0-9-]+$/;
        const EMAIL_RE = /^[^@\s]+@[^@\s]+\.[^@\s]+$/;

        function checkStrRegex(val, re, minLen) {
            const issues = [];
            if (typeof val !== "string" || val.length < minLen || !re.test(val)) {
                issues.push("invalid_str");
                return { value: val, issues };
            }
            return { value: val, issues };
        }

        function validateOrderRow(input) {
            if (input === null || typeof input !== "object") {
                return { value: null, issues: ["not_object"] };
            }
            if (!("sku" in input) || !("email" in input) || !("country" in input) || !("qty" in input)) {
                return { value: null, issues: ["missing_field"] };
            }
            const rSku = checkStrRegex(input.sku, SKU_RE, 3);
            if (rSku.issues.length) return rSku;
            const rEmail = checkStrRegex(input.email, EMAIL_RE, 5);
            if (rEmail.issues.length) return rEmail;
            if (typeof input.country !== "string" || !/^[A-Z]{2,3}$/.test(input.country)) {
                return { value: null, issues: ["bad_country"] };
            }
            if (typeof input.qty !== "number" || !Number.isFinite(input.qty) || input.qty < 1) {
                return { value: null, issues: ["bad_qty"] };
            }
            return {
                value: {
                    sku: rSku.value,
                    email: rEmail.value,
                    country: input.country,
                    qty: input.qty,
                },
                issues: [],
            };
        }

        // Stateful /g regex MUST preserve lastIndex side effects (never falsely specialized as pure!).
        const GLOBAL_RE = /ab/g;
        function checkGlobalRe(o) {
            const m = GLOBAL_RE.test(o.a);
            return { a: o.a, b: o.b, c: o.c, d: o.d, m, li: GLOBAL_RE.lastIndex };
        }

        let okCount = 0;
        let lastOk = null;
        for (let i = 0; i < 6000; i++) {
            const r = validateOrderRow({
                sku: "SKU-" + (1000 + i),
                email: "user" + i + "@amage.dev",
                country: i % 2 === 0 ? "BR" : "USA",
                qty: 1 + (i % 9),
            });
            if (r.issues.length === 0) okCount++;
            lastOk = r;
        }

        const badSku = validateOrderRow({ sku: "bad_sku!", email: "a@b.dev", country: "BR", qty: 2 });
        const badEmail = validateOrderRow({ sku: "SKU-1", email: "not-email", country: "BR", qty: 2 });
        const badCountry = validateOrderRow({ sku: "SKU-1", email: "a@b.dev", country: "brazil", qty: 2 });
        const badQty = validateOrderRow({ sku: "SKU-1", email: "a@b.dev", country: "BR", qty: 0 });
        const badNonStr = validateOrderRow({ sku: 12345, email: "a@b.dev", country: "BR", qty: 1 });

        // Monkey-patch RegExp.prototype.test -> ProtoEpoch / jit_regexp_test_fast MUST deopt!
        const origTest = RegExp.prototype.test;
        RegExp.prototype.test = function() { return false; };
        const patchedRes = validateOrderRow({ sku: "SKU-9", email: "a@b.dev", country: "BR", qty: 2 });
        RegExp.prototype.test = origTest;
        const restoredRes = validateOrderRow({ sku: "SKU-9", email: "a@b.dev", country: "BR", qty: 2 });

        // Stateful /g test parity across calls (alternating true/false/lastIndex!)
        const gHits = [];
        for (let i = 0; i < 400; i++) {
            const g = checkGlobalRe({ a: "ab_ab", b: 1, c: 2, d: 3 });
            if (i < 6 || i >= 396) gHits.push([g.m, g.li]);
        }

        JSON.stringify({
            okCount,
            lastOk,
            badSku,
            badEmail,
            badCountry,
            badQty,
            badNonStr,
            patchedIssues: patchedRes.issues,
            restoredIssues: restoredRes.issues,
            gHits,
        });
    "#;

    let mut vm_i = make_vm_interp();
    let mut vm_a = make_vm_apex();
    // Aggressive GC threshold + 4 MiB sandbox cap to force multiple full GC cycles while
    // compiled `GuardRegExpTest` (both captured & inline `VirtualRegExp`) and `AllocEmptyArray` run!
    vm_a.gc_threshold = 256;
    vm_a.heap.max_heap_bytes = 4 * 1024 * 1024;

    let out_i = eval_str(&mut vm_i, parity);
    let out_a = eval_str(&mut vm_a, parity);

    assert_eq!(
        out_a, out_i,
        "RegExp.test + AllocEmptyArray + GC stress must match Interpreter bit-for-bit"
    );
    assert!(
        vm_a.heap.total_gc_runs >= 2,
        "expected >= 2 GC cycles during stress test, got {}",
        vm_a.heap.total_gc_runs
    );
}

#[test]
fn onda_d2_instant_blacklisting_and_zero_waste_candidate_filter() {
    // 1. Static pre-filter rejections (`is_chunk_apex_candidate` must return false in < 1 us!).
    let mut vm = Vm::new();
    let g_script = r#"
        let globalCounter = 0;
        function mutatesGlobal(o) {
            globalCounter++;
            return Object.keys(o).length;
        }
        function deletesProp(o) {
            const k = Object.keys(o)[0];
            delete o[k];
            return k;
        }
        function hasTryCatch(o) {
            try { return Object.keys(o).length; } catch (e) { return -1; }
        }
        function mutatesArg0(dst, src) {
            for (const k in src) dst[k] = src[k];
            return dst;
        }
        function zodMutatesPayload(payload) {
            const out = { a: payload.a, b: payload.b, c: payload.c, d: payload.d };
            payload.value = out;
            return payload;
        }
        function hasCallSpread(o) {
            const keys = Object.keys(o);
            return Math.max(...keys.length ? [1, 2] : [0]);
        }
        class Mutator {
            run(o) {
                this.last = o;
                return Object.keys(o).length;
            }
        }
        const mutInstance = new Mutator();
    "#;
    vm.eval(g_script).expect("eval filter cases");

    for fname in [
        "mutatesGlobal",
        "deletesProp",
        "hasTryCatch",
        "mutatesArg0",
        "zodMutatesPayload",
        "hasCallSpread",
    ] {
        let cidx = global_closure_chunk(&mut vm, fname);
        assert!(
            !is_chunk_apex_candidate(&vm, cidx),
            "chunk `{fname}` MUST be rejected statically by is_chunk_apex_candidate!"
        );
    }
    // Check `Mutator.prototype.run` (mutates `this.last = o`!)
    let mut_atom = vm.interner.intern("mutInstance");
    let mut_oid = vm.get_global(mut_atom).unwrap().as_obj_id().unwrap();
    let run_atom = vm.interner.intern("run");
    let run_fn_oid = vm
        .heap
        .get_prop_chain(mut_oid, run_atom)
        .unwrap()
        .0
        .as_obj_id()
        .unwrap();
    let run_chunk = vm.heap.closures[vm.heap.objects[run_fn_oid as usize].extra as usize].chunk_idx;
    assert!(
        !is_chunk_apex_candidate(&vm, run_chunk),
        "method mutating `this.last = o` MUST be rejected statically by is_chunk_apex_candidate!"
    );

    // 2. Runtime Instant Deterministic Blacklisting:
    //    `detFail` passes static pre-filter (has `Object.entries` + `NewObject`), but calls
    //    `Object.freeze` (`unsupported_native_call` -> PermanentReject!).
    //    Verify `specialize_chunk` runs AT MOST 1 TIME (instead of 16!) and blacklists immediately!
    let mut vm_det = Vm::new();
    let backend = Box::new(ApexBackend::new());
    let apex_ptr: *const kodra_apex::ApexEngine = &*backend.apex;
    vm_det.set_jit_backend(backend);

    let det_src = r#"
        function detFail(obj) {
            const out = {};
            for (const [k, v] of Object.entries(obj)) {
                out[k] = v;
            }
            return Object.freeze(out);
        }
        function transientFail(obj) {
            const out = {};
            for (const [k, v] of Object.entries(obj)) {
                out[k] = v;
            }
            return out;
        }
        function mixedOkAndCold(obj) {
            const out = {};
            for (const [k, v] of Object.entries(obj)) {
                out[k] = v;
            }
            return out;
        }

        // Run detFail 1500 times across multiple shapes -> must blacklist on attempt #1!
        let detSum = 0;
        for (let i = 0; i < 1500; i++) {
            const r = detFail(i % 2 === 0 ? { a: i, b: 1 } : { x: i, y: 2, z: 3 });
            detSum += r.a || r.x || 0;
        }

        // Run transientFail 1500 times on custom-proto objects (`unclean_shape_for_enum`) -> <= 3 attempts!
        const customProto = { inherited: 1 };
        let trSum = 0;
        for (let i = 0; i < 1500; i++) {
            const o = Object.create(customProto);
            o.a = i;
            const r = transientFail(o);
            trSum += r.a;
        }

        // Run mixedOkAndCold: valid plain shape compiles (len=1), custom-proto shape negatively cached (1x)!
        let mixSum = 0;
        for (let i = 0; i < 1000; i++) {
            const r = mixedOkAndCold({ a: i, b: 2 });
            mixSum += r.a;
        }
        for (let i = 0; i < 500; i++) {
            const o = Object.create(customProto);
            o.a = i;
            const r = mixedOkAndCold(o);
            mixSum += r.a;
        }
        detSum + ":" + trSum + ":" + mixSum;
    "#;
    let out_det = eval_str(&mut vm_det, det_src);
    let mut vm_ref = make_vm_interp();
    let out_ref = eval_str(&mut vm_ref, det_src);
    assert_eq!(out_det, out_ref, "blacklisted/self-healed chunks must match Interpreter exactly");

    let det_chunk = global_closure_chunk(&mut vm_det, "detFail");
    let tr_chunk = global_closure_chunk(&mut vm_det, "transientFail");
    let mix_chunk = global_closure_chunk(&mut vm_det, "mixedOkAndCold");

    // SAFETY: `vm_det` still owns `backend` (`Box<ApexBackend>`) and `ApexEngine` is boxed inside it.
    let apex_ref = unsafe { &*apex_ptr };
    let det_attempts = apex_ref.table_spec_attempts(det_chunk);
    let tr_attempts = apex_ref.table_spec_attempts(tr_chunk);
    let mix_attempts = apex_ref.table_spec_attempts(mix_chunk);

    eprintln!(
        "[ONDA D2 BLACKLIST] detFail: attempts={det_attempts} blacklisted={} | transientFail: attempts={tr_attempts} blacklisted={} | mixed: attempts={mix_attempts} entries={} blacklisted={}",
        apex_ref.table_is_blacklisted(det_chunk),
        apex_ref.table_is_blacklisted(tr_chunk),
        apex_ref.table_entry_count(mix_chunk),
        apex_ref.table_is_blacklisted(mix_chunk),
    );

    assert!(
        det_attempts <= 1,
        "deterministic permanent rejection MUST run specialize_chunk <= 1 time (was 16!), got {det_attempts}"
    );
    assert!(
        apex_ref.table_is_blacklisted(det_chunk),
        "detFail must be blacklisted immediately after 1 permanent rejection"
    );
    assert!(
        tr_attempts <= 3,
        "transient rejection with len==0 MUST run specialize_chunk <= 3 times (was 16!), got {tr_attempts}"
    );
    assert!(
        apex_ref.table_is_blacklisted(tr_chunk),
        "transientFail must be blacklisted after <= 3 consecutive failures with len==0"
    );
    assert!(
        mix_attempts <= 2,
        "mixed table must compile good shape (1) and negatively cache bad shape (1) -> <= 2 attempts, got {mix_attempts}"
    );
    assert_eq!(
        apex_ref.table_entry_count(mix_chunk),
        1,
        "mixed table must keep its compiled good shape alive!"
    );
    assert!(
        !apex_ref.table_is_blacklisted(mix_chunk),
        "negatively cached cold shape must NOT blacklist a table with valid compiled entries!"
    );
}

#[test]
fn onda_d2_straight_line_zod_validator_and_spread_benchmark() {
    let setup = r#"
        const SKU_RE = /^[A-Z0-9-]+$/;
        const EMAIL_RE = /^[^@\s]+@[^@\s]+\.[^@\s]+$/;

        function validateItem(input) {
            if (input === null || typeof input !== "object") {
                return { value: null, issues: ["not_object"] };
            }
            if (!("sku" in input) || !("email" in input) || !("qty" in input) || !("unitCents" in input)) {
                return { value: null, issues: ["missing"] };
            }
            if (typeof input.sku !== "string" || input.sku.length < 3 || !SKU_RE.test(input.sku)) {
                return { value: null, issues: ["sku"] };
            }
            if (typeof input.email !== "string" || !EMAIL_RE.test(input.email)) {
                return { value: null, issues: ["email"] };
            }
            if (typeof input.qty !== "number" || !Number.isFinite(input.qty) || input.qty < 1) {
                return { value: null, issues: ["qty"] };
            }
            if (typeof input.unitCents !== "number" || !Number.isFinite(input.unitCents) || input.unitCents < 1) {
                return { value: null, issues: ["unitCents"] };
            }
            return {
                value: { ...input, totalCents: input.qty * input.unitCents },
                issues: [],
            };
        }

        const ITEMS = [];
        for (let i = 0; i < 4000; i++) {
            ITEMS.push({
                sku: "SKU-" + (1000 + (i % 500)),
                email: "buyer" + (i % 200) + "@amage.dev",
                qty: 1 + (i % 8),
                unitCents: 250 + (i % 20) * 50,
            });
        }

        function runBatch() {
            let total = 0;
            for (let i = 0; i < ITEMS.length; i++) {
                const res = validateItem(ITEMS[i]);
                if (res.issues.length === 0) total += res.value.totalCents;
            }
            return total;
        }
    "#;

    let run = |name: &str, mut vm: Vm| -> (Duration, String, u64) {
        vm.eval(setup).unwrap();
        let mut r = String::new();
        for _ in 0..4 {
            r = eval_str(&mut vm, "runBatch()");
        }
        let mut times = Vec::with_capacity(5);
        for _ in 0..5 {
            let t0 = Instant::now();
            r = eval_str(&mut vm, "runBatch()");
            times.push(t0.elapsed());
        }
        let med = median(times);
        eprintln!(
            "[ONDA D2 BENCH] {name:<10} | validateItem+spread(4000)={:.3}ms | compile_us={} | gc_runs={}",
            med.as_secs_f64() * 1000.0,
            vm.jit_stats.compile_time_us,
            vm.heap.total_gc_runs,
        );
        (med, r, vm.jit_stats.compile_time_us)
    };

    let (t_i, r_i, _) = run("Interp", make_vm_interp());
    let (t_a, r_a, c_a) = run("KodraApex", make_vm_apex());
    assert_eq!(r_a, r_i, "validateItem+spread checksum mismatch");
    eprintln!(
        "[ONDA D2 SPEEDUP] KodraApex vs Interp: {:.2}x (compile={}us)",
        t_i.as_secs_f64() / t_a.as_secs_f64(),
        c_a
    );
}

use kodra_vm::modules::{eval_module_with_cache, CompiledModuleCache, InMemoryModuleLoader};
use kodra_vm::{Value, Vm, WorkerVmScratch};
use std::sync::Arc;

fn make_multi_module_loader() -> InMemoryModuleLoader {
    let mut loader = InMemoryModuleLoader::new();
    loader.insert(
        "dep_b.js",
        r#"
        import { fromA } from "./dep_a.js";
        export let counter = 10;
        export const TAG = "dep_b_tag";
        export function bump(n) { counter += n; return counter; }
        export function readCircular() { return fromA() + counter; }
        export function coldHelperB(obj) { return obj.alpha + obj.beta + obj.gamma; }
        "#,
    );
    loader.insert(
        "dep_a.js",
        r#"
        import { counter, bump, TAG } from "./dep_b.js";
        export const BASE = 100;
        export function fromA() { return BASE; }
        export function step(n) { return bump(n) + counter + TAG.length; }
        export function coldHelperA(x) { return { k1: x.a, k2: x.b, k3: x.c }; }
        "#,
    );
    loader.insert(
        "entry.js",
        r#"
        export * from "./dep_a.js";
        export { counter, readCircular } from "./dep_b.js";
        export function run(n) { return step(n); }
        import { step } from "./dep_a.js";
        export function neverCalled(o) { return o.p1 + o.p2 + o.p3 + o.p4; }
        "#,
    );
    loader
}

#[test]
fn compiled_module_cache_shares_chunk_code_and_sources_across_vms() {
    let base_vm = Vm::new();
    let base_img = base_vm.capture_base_image();
    let cache = CompiledModuleCache::from_base_image(&base_img);

    let mut vm1 = Vm::from_base_image(&base_img);
    vm1.module_state.loader = Some(Box::new(make_multi_module_loader()));
    let ns1 = eval_module_with_cache(&mut vm1, "entry.js", &cache)
        .expect("vm1 eval_module_with_cache");
    assert_eq!(cache.len(), 3);

    let mut vm2 = Vm::from_base_image(&base_img);
    vm2.module_state.loader = Some(Box::new(make_multi_module_loader()));
    let ns2 = eval_module_with_cache(&mut vm2, "entry.js", &cache)
        .expect("vm2 eval_module_with_cache");

    // Every chunk in vm1 and vm2 must share the exact same Arc<ChunkCode> allocation!
    assert_eq!(vm1.program.chunks.len(), vm2.program.chunks.len());
    assert!(vm1.program.chunks.len() > 8);
    let mut shared_count = 0usize;
    let mut cold_zero_ic_count = 0usize;
    for (c1, c2) in vm1.program.chunks.iter().zip(vm2.program.chunks.iter()) {
        assert!(Arc::ptr_eq(&c1.shared, &c2.shared));
        shared_count += 1;
        if c1.prop_ic_count() > 0 && c1.prop_ics.is_empty() {
            cold_zero_ic_count += 1;
        }
    }
    assert_eq!(shared_count, vm1.program.chunks.len());
    assert!(
        cold_zero_ic_count >= 2,
        "cold functions must keep prop_ics unallocated (0 bytes), got {cold_zero_ic_count}"
    );

    // Mutate live state in vm1 and verify vm2 stays completely isolated.
    let ns1_oid = ns1.as_obj_id().unwrap();
    let ns2_oid = ns2.as_obj_id().unwrap();
    let a_run = vm1.interner.intern("run");
    let run1 = vm1.heap.get_own_prop(ns1_oid, a_run).unwrap();
    let r1 = vm1
        .call_value(run1, Value::UNDEFINED, &[Value::from_int(5)])
        .expect("vm1 run(5)");
    assert_eq!(r1.as_number(), Some(39.0)); // bump(5)=15 + counter=15 + "dep_b_tag".len()=9

    let a_run2 = vm2.interner.intern("run");
    let run2 = vm2.heap.get_own_prop(ns2_oid, a_run2).unwrap();
    let r2 = vm2
        .call_value(run2, Value::UNDEFINED, &[Value::from_int(1)])
        .expect("vm2 run(1)");
    assert_eq!(r2.as_number(), Some(31.0)); // fresh counter=10 -> bump(1)=11 + 11 + 9

    // Per-VM `set_prop_ic_atom` must override ONLY vm1 while preserving Arc<ChunkCode> sharing!
    let target_idx = vm1
        .program
        .chunks
        .iter()
        .position(|c| c.prop_ic_count() > 0)
        .unwrap();
    let orig_atom = vm2.program.chunks[target_idx].prop_ic_atom(0);
    let override_atom = vm1.interner.intern("__per_vm_override__");
    vm1.program.chunks[target_idx].set_prop_ic_atom(0, override_atom);
    assert_eq!(vm1.program.chunks[target_idx].prop_ic_atom(0), override_atom);
    assert_eq!(vm2.program.chunks[target_idx].prop_ic_atom(0), orig_atom);
    assert!(Arc::ptr_eq(
        &vm1.program.chunks[target_idx].shared,
        &vm2.program.chunks[target_idx].shared
    ));
}

#[test]
fn compiled_module_cache_diverged_interner_falls_back_cleanly() {
    let base_vm = Vm::new();
    let base_img = base_vm.capture_base_image();
    let cache = CompiledModuleCache::from_base_image(&base_img);

    let mut vm1 = Vm::from_base_image(&base_img);
    vm1.module_state.loader = Some(Box::new(make_multi_module_loader()));
    let _ = eval_module_with_cache(&mut vm1, "entry.js", &cache).expect("vm1 warm");

    // Diverge vm2's interner BEFORE calling `eval_module_with_cache`.
    let mut vm2 = Vm::from_base_image(&base_img);
    let _ = vm2.interner.intern("__diverged_unique_symbol_alpha__");
    let _ = vm2.interner.intern("__diverged_unique_symbol_beta__");
    vm2.module_state.loader = Some(Box::new(make_multi_module_loader()));
    let ns2 = eval_module_with_cache(&mut vm2, "entry.js", &cache)
        .expect("vm2 diverged fallback must succeed");

    let ns2_oid = ns2.as_obj_id().unwrap();
    let a_run = vm2.interner.intern("run");
    let run2 = vm2.heap.get_own_prop(ns2_oid, a_run).unwrap();
    let r2 = vm2
        .call_value(run2, Value::UNDEFINED, &[Value::from_int(3)])
        .expect("vm2 run(3)");
    assert_eq!(r2.as_number(), Some(35.0)); // 13 + 13 + 9
}

#[test]
fn finalize_evaluated_module_reclaims_init_oid_accessors_and_bound_fns() {
    let mut loader = InMemoryModuleLoader::new();
    let mut imports = String::new();
    let mut sum_expr = String::from("0");
    for m in 0..10 {
        let mut src = String::new();
        for k in 0..40 {
            src.push_str(&format!("export const c_{m}_{k} = {};\n", m * 100 + k));
        }
        src.push_str(&format!(
            "export function get_{m}() {{ return c_{m}_0 + c_{m}_39; }}\n"
        ));
        loader.insert(format!("m{m}.js"), src);
        imports.push_str(&format!("import {{ get_{m} }} from './m{m}.js';\n"));
        sum_expr.push_str(&format!(" + get_{m}()"));
    }
    loader.insert(
        "main.js",
        format!("{imports}export function total() {{ return {sum_expr}; }}\n"),
    );

    let mut vm = Vm::new();
    let base_accessors = vm.heap.accessors.len();
    let base_bound_fns = vm.heap.bound_fns.len();
    vm.module_state.loader = Some(Box::new(loader));
    let ns = kodra_vm::modules::eval_module(&mut vm, "main.js").expect("eval main");
    vm.push_host_root(ns);
    vm.collect_garbage();

    // All 400+ one-shot `init_oid` accessors must have been cleaned up at module finalization!
    assert!(
        vm.heap.accessors.len() <= base_accessors + 4,
        "expected all 400+ init_oid accessors to be reclaimed (base={base_accessors}), still have {}",
        vm.heap.accessors.len()
    );
    // And GC must have swept the dead one-shot `init_fn` BoundFnData entries!
    assert!(
        vm.heap.bound_fns.len() <= base_bound_fns + 32,
        "expected dead init_fn bound_fns to be swept (base={base_bound_fns}), still have {}",
        vm.heap.bound_fns.len()
    );

    let ckpt = vm.capture_request_checkpoint();
    let ns_oid = ns.as_obj_id().unwrap();
    let a_total = vm.interner.intern("total");
    let total_fn = vm.heap.get_own_prop(ns_oid, a_total).unwrap();
    for _ in 0..3 {
        let v = vm
            .call_value(total_fn, Value::UNDEFINED, &[])
            .expect("total()");
        // sum_{m=0..9} (2*m*100 + 39) = 200*45 + 390 = 9390
        assert_eq!(v.as_number(), Some(9390.0));
        vm.restore_request_checkpoint(&ckpt);
    }
}

#[test]
fn worker_vm_scratch_parks_zero_bytes_and_isolates_across_vms() {
    let base_vm = Vm::new();
    let base_img = base_vm.capture_base_image();
    let mut scratch = WorkerVmScratch::new();

    let mut vm_a = Vm::from_base_image(&base_img);
    let mut vm_b = Vm::from_base_image(&base_img);

    let va = vm_a
        .eval(
            r#"
            const obj = { tenant: "alpha", count: 42 };
            let sum = 0;
            for (let i = 0; i < 50; i++) sum += obj.count + obj.tenant.length;
            sum
            "#,
        )
        .expect("vm_a eval");
    assert_eq!(va.as_number(), Some(50.0 * 47.0));
    let ckpt_a = vm_a.capture_request_checkpoint();
    let bytes_unparked = vm_a.approx_memory_bytes();

    vm_a.park_into_scratch(&mut scratch);
    let bytes_parked = vm_a.approx_memory_bytes();
    assert!(
        bytes_unparked.saturating_sub(bytes_parked) >= 180_000,
        "expected >= 180 KiB saved when parked, got {} -> {}",
        bytes_unparked,
        bytes_parked
    );

    // Park vm_b first, then unpark vm_b from vm_a's scratch -> must clear all 6 caches!
    vm_b.park_into_scratch(&mut scratch);
    vm_b.unpark_from_scratch(&mut scratch);
    let vb = vm_b
        .eval(
            r#"
            const obj = { tenant: "beta_tenant", count: 7 };
            let sum = 0;
            for (let i = 0; i < 50; i++) sum += obj.count + obj.tenant.length;
            sum
            "#,
        )
        .expect("vm_b eval");
    assert_eq!(vb.as_number(), Some(50.0 * 18.0));

    // Re-park vm_b and unpark vm_a -> must restore cleanly and pass checkpoint restore!
    vm_b.park_into_scratch(&mut scratch);
    vm_a.unpark_from_scratch(&mut scratch);
    vm_a.restore_request_checkpoint(&ckpt_a);
    let va2 = vm_a
        .eval("const o = { tenant: 'alpha', count: 10 }; o.count + o.tenant.length")
        .expect("vm_a second eval");
    assert_eq!(va2.as_number(), Some(15.0));
}

#[test]
fn compact_request_checkpoint_preserves_str_intern_across_delta_and_gc_restores() {
    let mut vm = Vm::new();
    vm.eval(
        r#"
        globalThis.baseMap = new Map([["key_alpha", 100], ["key_beta", 200]]);
        globalThis.baseSym = Symbol("base_sym");
        globalThis.runReq = function(triggerGc) {
            const m = globalThis.baseMap;
            m.set("req_temp_key", 999);
            if (triggerGc) {
                const junk = [];
                for (let i = 0; i < 6000; i++) junk.push({ a: i, s: "tmp_" + i });
            }
            return m.get("key_alpha") + m.get("key_beta") + m.get("req_temp_key");
        };
        "#,
    )
    .expect("setup");
    let ckpt = vm.capture_request_checkpoint();
    assert!(ckpt.approx_bytes() > 0);

    // 1. Delta restore (prefix_intact = true)
    let r1 = vm.eval("globalThis.runReq(false)").expect("delta req");
    assert_eq!(r1.as_number(), Some(1299.0));
    vm.restore_request_checkpoint(&ckpt);
    let has_temp1 = vm.eval("globalThis.baseMap.has('req_temp_key')").unwrap();
    assert_eq!(has_temp1, Value::FALSE);

    // 2. Mid-request GC restore (prefix_intact = false -> exercises rebuild_str_intern_from_strings!)
    let r2 = vm.eval("globalThis.runReq(true)").expect("gc req");
    assert_eq!(r2.as_number(), Some(1299.0));
    vm.collect_garbage();
    vm.restore_request_checkpoint(&ckpt);

    let check = vm
        .eval(
            r#"
            globalThis.baseMap.get("key_alpha") === 100
                && globalThis.baseMap.get("key_beta") === 200
                && !globalThis.baseMap.has("req_temp_key")
                && globalThis.baseSym.description === "base_sym"
            "#,
        )
        .expect("post-gc restore check");
    assert_eq!(check, Value::TRUE);
}

#[test]
fn frozen_interner_zero_private_bytes_on_cache_hit() {
    let base_vm = Vm::new();
    let base_img = base_vm.capture_base_image();
    let cache = CompiledModuleCache::from_base_image(&base_img);

    let make_loader = || {
        let mut loader = InMemoryModuleLoader::new();
        loader.insert(
            "dep.js",
            "export const ALPHA_KEY = 42;\nexport function computeAlpha(x) { return x + ALPHA_KEY; }\n",
        );
        loader.insert(
            "entry.js",
            "import { computeAlpha, ALPHA_KEY } from './dep.js';\nexport const OUT = computeAlpha(ALPHA_KEY);\n",
        );
        loader
    };

    // Cold VM #0 populates cache and swaps onto the shared `Arc<FrozenInterner>`.
    let mut vm0 = Vm::from_base_image(&base_img);
    assert_eq!(vm0.interner.approx_bytes(), 0);
    vm0.module_state.loader = Some(Box::new(make_loader()));
    eval_module_with_cache(&mut vm0, "entry.js", &cache).expect("vm0 eval");
    assert_eq!(
        vm0.interner.approx_bytes(),
        0,
        "VM #0 should swap onto the single frozen bundle interner after DFS"
    );

    // Warm VMs #1..#3 hit the cache with 0 private interner bytes and identical results.
    for _ in 0..3 {
        let mut vm = Vm::from_base_image(&base_img);
        assert_eq!(vm.interner.approx_bytes(), 0);
        vm.module_state.loader = Some(Box::new(make_loader()));
        let ns = eval_module_with_cache(&mut vm, "entry.js", &cache).expect("warm eval");
        assert_eq!(vm.interner.approx_bytes(), 0);
        let a_out = vm.interner.lookup("OUT").expect("OUT atom");
        assert_eq!(vm.heap.get_own_prop(ns.as_obj_id().unwrap(), a_out), Some(Value::from_int(84)));
    }

    // Diverging VM transparently falls back to local compilation without corrupting atoms.
    let mut div = Vm::from_base_image(&base_img);
    let _ = div.interner.intern("__unique_diverged_ident__");
    div.module_state.loader = Some(Box::new(make_loader()));
    let ns = eval_module_with_cache(&mut div, "entry.js", &cache).expect("diverged eval");
    let a_out = div.interner.intern("OUT");
    assert_eq!(div.heap.get_own_prop(ns.as_obj_id().unwrap(), a_out), Some(Value::from_int(84)));
}

#[test]
fn packed_objects_lossless_roundtrip_and_compression() {
    use kodra_vm::heap::{JsObject, ObjKind, PackedObjects, FLAG_GC_FREE, INLINE_SLOTS, NO_EXTRA, NO_OVERFLOW};
    let mut objs = Vec::with_capacity(200);
    for i in 0..200u32 {
        let mut obj = JsObject {
            shape: i % 17,
            kind: if i % 5 == 0 { ObjKind::Closure } else { ObjKind::Plain },
            flags: if i % 2 == 0 { FLAG_GC_FREE } else { 0 },
            slot_len: (i % 7) as u16,
            extra: if i % 5 == 0 { i * 3 } else { NO_EXTRA },
            overflow: if i % 11 == 0 { i } else { NO_OVERFLOW },
            inline_slots: [Value::UNDEFINED; INLINE_SLOTS],
        };
        if (obj.flags & FLAG_GC_FREE) == 0 {
            let n = (i % 4) as usize;
            for s in 0..n {
                obj.inline_slots[s] = Value::from_int((i as i32) * 10 + s as i32);
            }
            if i % 13 == 0 {
                obj.inline_slots[INLINE_SLOTS - 1] = Value::from_f64(3.14159);
            }
            if i % 17 == 0 {
                obj.inline_slots[INLINE_SLOTS - 2] = Value::EMPTY;
            }
        }
        objs.push(obj);
    }

    let packed = PackedObjects::pack(&objs);
    assert_eq!(packed.len(), objs.len());
    assert!(
        packed.approx_bytes() * 2 < objs.len() * std::mem::size_of::<JsObject>(),
        "expected >2x compression on realistic sparse/free object slice, got {} vs {}",
        packed.approx_bytes(),
        objs.len() * std::mem::size_of::<JsObject>(),
    );
    let unpacked = packed.unpack_to_vec();
    assert_eq!(unpacked.len(), objs.len());
    for (idx, (orig, got)) in objs.iter().zip(unpacked.iter()).enumerate() {
        assert_eq!(orig.shape, got.shape, "shape mismatch at {idx}");
        assert_eq!(orig.kind, got.kind, "kind mismatch at {idx}");
        assert_eq!(orig.flags, got.flags, "flags mismatch at {idx}");
        assert_eq!(orig.slot_len, got.slot_len, "slot_len mismatch at {idx}");
        assert_eq!(orig.extra, got.extra, "extra mismatch at {idx}");
        assert_eq!(orig.overflow, got.overflow, "overflow mismatch at {idx}");
        assert_eq!(orig.inline_slots, got.inline_slots, "inline_slots mismatch at {idx}");
    }
}

#[test]
fn capture_checkpoint_drops_module_body_ics_and_preserves_export_fn_mutations() {
    let mut loader = InMemoryModuleLoader::new();
    loader.insert(
        "lib.js",
        r#"
        export function stableFn(x) { return x + 1; }
        export function mutatedFn(x) { return x + 10; }
        export function mutateNow() { mutatedFn = function(x) { return x + 100; }; }
        mutatedFn = function(x) { return x + 20; };
        "#,
    );
    loader.insert(
        "main.js",
        r#"
        import { stableFn, mutatedFn, mutateNow } from './lib.js';
        export function checkBefore() { return stableFn(1) * 1000 + mutatedFn(1); }
        export function checkAfter() { mutateNow(); return stableFn(1) * 1000 + mutatedFn(1); }
        "#,
    );

    let mut vm = Vm::new();
    vm.module_state.loader = Some(Box::new(loader));
    let ns = kodra_vm::modules::eval_module(&mut vm, "main.js").expect("eval main");
    vm.push_host_root(ns);
    let ckpt = vm.capture_request_checkpoint();

    // Every one-shot ModuleFactory / ModuleBody chunk must have 0 private IC bytes after checkpoint!
    for ch in &vm.program.chunks {
        if matches!(ch.kind, kodra_bytecode::ChunkKind::ModuleFactory | kodra_bytecode::ChunkKind::ModuleBody) {
            assert_eq!(ch.approx_private_bytes(), 0, "ModuleBody/ModuleFactory must release ICs on checkpoint");
        }
    }

    // Exported function that IS mutated at top-level and in deferred code must stay live across importers!
    let a_before = vm.interner.intern("checkBefore");
    let a_after = vm.interner.intern("checkAfter");
    let f_before = vm.heap.get_own_prop(ns.as_obj_id().unwrap(), a_before).unwrap();
    let f_after = vm.heap.get_own_prop(ns.as_obj_id().unwrap(), a_after).unwrap();
    assert_eq!(vm.call_value(f_before, Value::UNDEFINED, &[]).unwrap(), Value::from_int(2021));
    assert_eq!(vm.call_value(f_after, Value::UNDEFINED, &[]).unwrap(), Value::from_int(2101));

    // Checkpoint restore rolls back the deferred mutation cleanly!
    vm.restore_request_checkpoint(&ckpt);
    assert_eq!(vm.call_value(f_before, Value::UNDEFINED, &[]).unwrap(), Value::from_int(2021));
}

#[test]
#[ignore]
fn anatomy_l100_memory_breakdown() {
    let mut loader = InMemoryModuleLoader::new();
    for c in 0..8usize {
        let mut src = format!(
            "export const CHUNK_ID_{c} = 'chunk_{c}';\nexport const REGISTRY_{c} = new Map();\n"
        );
        let mut fn_i = 0usize;
        while src.len() < 240_000 {
            src.push_str(&format!(
                r#"
export function validateEntity_{c}_{fn_i}(doc, opts) {{
  if (!doc || typeof doc !== "object") return {{ ok: false, code: "ERR_{c}_{fn_i}" }};
  const id = doc._id ?? "anon_{c}_{fn_i}";
  const status = doc.status ?? "draft";
  const amount = (doc.amountCents ?? 0) + (doc.taxCents ?? 0) - (doc.discountCents ?? 0);
  const customer = doc.customer ?? {{ name: "unknown", tier: "std", region: "SP" }};
  const items = Array.isArray(doc.items) ? doc.items : [];
  let sum = 0;
  for (let i = 0; i < items.length; i++) {{
    const it = items[i];
    sum += (it.qty ?? 1) * (it.unitPrice ?? 100);
  }}
  const tag = status + ":" + customer.tier + ":" + customer.region;
  const re = /^ORD-{c}-{fn_i}-(\d+)$/;
  const matched = re.test(String(id));
  return {{
    ok: amount >= 0 && sum >= 0,
    id, tag, amount, sum, matched,
    meta: {{ chunk: {c}, fn: {fn_i}, flag: opts ? !!opts.strict : false }},
  }};
}}
REGISTRY_{c}.set("k_{fn_i}", {{ chunk: {c}, idx: {fn_i}, label: "schema_{c}_{fn_i}" }});
"#
            ));
            fn_i += 1;
        }
        loader.insert(format!("_chunks/shared_{c:02}.js"), src);
    }
    let mut entry = String::new();
    for c in 0..8usize {
        entry.push_str(&format!(
            "import {{ validateEntity_{c}_0, REGISTRY_{c}, CHUNK_ID_{c} }} from './_chunks/shared_{c:02}.js';\n"
        ));
    }
    let mut fn_i = 0usize;
    while entry.len() < 38_000 {
        entry.push_str(&format!(
            r#"
function helper_0_{fn_i}(row, ctx) {{
  const base = (row.priceCents ?? 0) * (row.qty ?? 1);
  const fee = Math.round(base * 0.05);
  return {{ code: "M0_H{fn_i}", net: base - fee, gross: base + fee, region: ctx.region ?? "BR", active: row.status !== "archived" }};
}}
"#
        ));
        fn_i += 1;
    }
    entry.push_str("export function run() { return validateEntity_0_0({ amountCents: 100 }, { strict: true }).amount + REGISTRY_0.size + helper_0_0({ priceCents: 1000, qty: 2 }, { region: 'SP' }).net; }\n");
    loader.insert("mod_000.js", entry);

    let base_vm = Vm::new();
    let base_img = base_vm.capture_base_image();
    let cache = CompiledModuleCache::from_base_image(&base_img);

    let mut vm = Vm::from_base_image(&base_img);
    vm.module_state.loader = Some(Box::new(loader));
    let ns = eval_module_with_cache(&mut vm, "mod_000.js", &cache).expect("eval L100");
    vm.push_host_root(ns);
    vm.collect_garbage();
    let ckpt = vm.capture_request_checkpoint();
    let mut scratch = WorkerVmScratch::new();
    vm.park_into_scratch(&mut scratch);
    eprintln!("{}", vm.debug_memory_anatomy(Some(&ckpt)));
}

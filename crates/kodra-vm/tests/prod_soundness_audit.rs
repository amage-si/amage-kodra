//! Production soundness, multi-tenant isolation, and memory-safety regression suite
//! covering P0-2, P0-3, P0-4, P0-6, P1-8, P1-9, and P2-3.

use kodra_ast::Atom;
use kodra_diag::codes;
use kodra_vm::heap::{DataViewData, JsStr, DV_FLAG_DETACHED_OR_RESIZABLE};
use kodra_vm::regexp::{set_active_regexp_step_limit, CompiledRegex};
use kodra_vm::regexp_jit::global_regexp_jit_exec_bytes;
use kodra_vm::shape::{ShapeTable, MAX_SHAPE_SLOTS};
use kodra_vm::typed_array::detach_array_buffer;
use kodra_vm::{
    JitBackend, JitCompileOutcome, JitFn, ObjKind, SandboxConfig, TerminationReason, Value, Vm,
    JIT_TIER_NONE, JIT_TIER_OPT,
};
use std::sync::{Arc, Mutex};
use std::time::Instant;

// ============================================================================
// P0-2: `restore_request_checkpoint` DataViewHeader Desync / Cross-Request OOB
// ============================================================================

#[test]
fn test_checkpoint_restore_dataview_header_desync() {
    let mut vm = Vm::new();
    vm.eval(
        r#"
        globalThis.__ab = new ArrayBuffer(64);
        globalThis.__dv = new DataView(__ab, 8, 32);
        __dv.setUint32(0, 0x11223344, true);
        __dv.setUint32(28, 0xAABBCCDD, true);
        "#,
    )
    .expect("setup DataView failed");

    let dv_atom = vm.interner.intern("__dv");
    let ab_atom = vm.interner.intern("__ab");
    let dv_oid = vm.get_global(dv_atom).unwrap().as_obj_id().unwrap();
    let ab_oid = vm.get_global(ab_atom).unwrap().as_obj_id().unwrap();
    let dv_idx = vm.heap.objects[dv_oid as usize].extra as usize;
    let ab_idx = vm.heap.objects[ab_oid as usize].extra as usize;

    let ckpt = vm.capture_request_checkpoint();

    // Case 1: Request mutates buffer contents, detaches the ArrayBuffer, AND creates an extra
    // DataView. Restoring the checkpoint MUST rebuild `data_view_headers` AFTER restoring
    // `data_views` and `array_buffers`, pointing directly to the restored buffer bytes!
    vm.eval(
        r#"
        __dv.setUint32(0, 0xDEADBEEF, true);
        const tmpAb = new ArrayBuffer(16);
        const tmpDv = new DataView(tmpAb, 0, 16);
        tmpDv.setUint32(0, 0x55667788, true);
        "#,
    )
    .expect("request 1 failed");
    detach_array_buffer(&mut vm, Value::from_obj_id(ab_oid)).expect("detach ArrayBuffer");
    assert_ne!(
        vm.heap.data_view_headers[dv_idx].flags & DV_FLAG_DETACHED_OR_RESIZABLE,
        0,
        "detached DataViewHeader must carry detached flag before restore"
    );

    vm.restore_request_checkpoint(&ckpt);

    assert_eq!(vm.heap.data_view_headers.len(), vm.heap.data_views.len());
    let expected_ptr = unsafe { vm.heap.array_buffers[ab_idx].data.as_ptr().add(8) };
    let hdr = vm.heap.data_view_headers[dv_idx];
    assert_eq!(
        hdr.ptr as *const u8, expected_ptr,
        "DataViewHeader.ptr must point to restored ArrayBuffer + byte_offset"
    );
    assert_eq!(hdr.byte_len, 32, "DataViewHeader.byte_len must be restored");
    assert_eq!(
        hdr.flags & DV_FLAG_DETACHED_OR_RESIZABLE,
        0,
        "DataViewHeader must NOT remain flagged detached after restore"
    );
    let check = vm
        .eval("__dv.getUint32(0, true) === 0x11223344 && __dv.getUint32(28, true) === 0xAABBCCDD")
        .expect("DataView read after restore failed");
    assert_eq!(check.as_bool(), Some(true));

    // Case 2: Mutate `data_views[dv_idx]` IN PLACE (same `data_views.len()`, `array_buffers`
    // untouched) so `data_view_headers.len() == data_views.len()` and `ta_headers_dirty` would
    // be false unless `dv_headers_dirty` is tracked independently!
    vm.heap.data_views[dv_idx] = DataViewData {
        buffer_oid: ab_oid,
        byte_offset: 32,
        byte_length: Some(8),
    };
    vm.heap.sync_all_data_view_headers();
    assert_eq!(vm.heap.data_view_headers[dv_idx].byte_len, 8);

    vm.restore_request_checkpoint(&ckpt);

    let hdr2 = vm.heap.data_view_headers[dv_idx];
    let expected_ptr2 = unsafe { vm.heap.array_buffers[ab_idx].data.as_ptr().add(8) };
    assert_eq!(hdr2.ptr as *const u8, expected_ptr2);
    assert_eq!(hdr2.byte_len, 32);
    let check2 = vm
        .eval("__dv.getUint32(0, true) === 0x11223344 && __dv.byteOffset === 8 && __dv.byteLength === 32")
        .expect("DataView read after same-len restore failed");
    assert_eq!(check2.as_bool(), Some(true));
}

// ============================================================================
// P0-3 (VM side): `JitBackend` Roots & Eviction Hooks Wiring
// ============================================================================

extern "C" fn dummy_jit_fn(
    _vm: *mut Vm,
    _this_bits: u64,
    _args_ptr: *const u64,
    _argc: u32,
) -> u64 {
    Value::from_int(42).bits()
}

#[derive(Default)]
struct MockJitLog {
    restore_ex_calls: Vec<(usize, usize, usize, bool)>,
    proto_bumps: Vec<u64>,
}

struct MockJitBackend {
    log: Arc<Mutex<MockJitLog>>,
    root_to_emit: Value,
    evict_on_restore: Vec<usize>,
    evict_on_proto_bump: Vec<usize>,
    pending_roots: Vec<Value>,
    pending_evictions: Vec<usize>,
}

impl JitBackend for MockJitBackend {
    fn compile_chunk(&mut self, _vm: &Vm, _chunk_idx: usize) -> Option<JitFn> {
        Some(dummy_jit_fn)
    }

    fn compile_chunk_opt(&mut self, _vm: &Vm, _chunk_idx: usize) -> JitCompileOutcome {
        self.pending_roots.push(self.root_to_emit);
        JitCompileOutcome::Compiled {
            func: dummy_jit_fn,
            tier: kodra_diag::JitTier::BoxedOpt,
        }
    }

    fn compile_chunk_turbo(&mut self, _vm: &Vm, _chunk_idx: usize) -> JitCompileOutcome {
        self.pending_roots.push(self.root_to_emit);
        JitCompileOutcome::Compiled {
            func: dummy_jit_fn,
            tier: kodra_diag::JitTier::BoxedOpt,
        }
    }

    fn on_request_checkpoint_restore_ex(
        &mut self,
        obj_wm: usize,
        str_wm: usize,
        uv_wm: usize,
        prefix_intact: bool,
    ) {
        self.log
            .lock()
            .unwrap()
            .restore_ex_calls
            .push((obj_wm, str_wm, uv_wm, prefix_intact));
        self.pending_evictions.extend_from_slice(&self.evict_on_restore);
    }

    fn on_proto_epoch_bumped(&mut self, epoch: u64) {
        self.log.lock().unwrap().proto_bumps.push(epoch);
        self.pending_evictions
            .extend_from_slice(&self.evict_on_proto_bump);
    }

    fn take_last_jit_roots(&mut self) -> Vec<Value> {
        std::mem::take(&mut self.pending_roots)
    }

    fn take_evicted_jit_chunks(&mut self) -> Vec<usize> {
        std::mem::take(&mut self.pending_evictions)
    }
}

#[test]
fn test_jit_backend_roots_and_eviction_hooks_on_checkpoint_and_proto_bump() {
    let mut vm = Vm::new();
    vm.eval("function f1() { return 1; } function f2() { return 2; }")
        .expect("define functions");

    let f1_atom = vm.interner.intern("f1");
    let f1_oid = vm.get_global(f1_atom).unwrap().as_obj_id().unwrap();
    let f2_atom = vm.interner.intern("f2");
    let f2_oid = vm.get_global(f2_atom).unwrap().as_obj_id().unwrap();
    let c1 = vm.heap.closures[vm.heap.objects[f1_oid as usize].extra as usize].chunk_idx as usize;
    let c2 = vm.heap.closures[vm.heap.objects[f2_oid as usize].extra as usize].chunk_idx as usize;

    // Allocate an unrooted object whose ONLY root will be `take_last_jit_roots()`!
    let pinned_oid = vm.heap.alloc_plain_obj();
    let tag_atom = vm.interner.intern("tag");
    vm.heap
        .set_own_prop(pinned_oid, tag_atom, Value::from_int(9876));
    let pinned_val = Value::from_obj_id(pinned_oid);

    let log = Arc::new(Mutex::new(MockJitLog::default()));
    vm.set_jit_backend(Box::new(MockJitBackend {
        log: Arc::clone(&log),
        root_to_emit: pinned_val,
        evict_on_restore: vec![c1],
        evict_on_proto_bump: vec![c2],
        pending_roots: Vec::new(),
        pending_evictions: Vec::new(),
    }));

    // Promote c1 to Tier-2 Opt (`compile_chunk_opt`) and c2 to Tier-3 Turbo (`compile_chunk_turbo`)
    assert!(vm.promote_chunk_to_opt(c1).is_some());
    assert_eq!(vm.jit_tiers[c1], JIT_TIER_OPT);
    vm.jit_tiers[c2] = JIT_TIER_OPT;
    assert!(vm.promote_chunk_to_opt(c2).is_some());

    // GC must keep `pinned_oid` alive strictly via `jit_trace_roots`!
    let _ = vm.collect_garbage();
    assert_eq!(
        vm.heap.get_own_prop(pinned_oid, tag_atom),
        Some(Value::from_int(9876)),
        "root returned by take_last_jit_roots() must survive GC"
    );

    let ckpt = vm.capture_request_checkpoint();
    let expected_obj_wm = vm.heap.objects.len();
    let expected_str_wm = vm.heap.strings.len();
    let expected_uv_wm = vm.heap.upvalues.len();

    // Mutate a prototype and run GC inside the request so `proto_changed == true` & `prefix_intact == false`
    vm.eval("Object.prototype.__tmp_p03 = 1;").unwrap();
    let _ = vm.collect_garbage();

    vm.restore_request_checkpoint(&ckpt);

    // 1. `on_request_checkpoint_restore_ex` received exact watermarks + `prefix_intact == false`
    let calls = log.lock().unwrap().restore_ex_calls.clone();
    assert_eq!(
        calls,
        vec![(expected_obj_wm, expected_str_wm, expected_uv_wm, false)]
    );
    // 2. Both `evict_on_restore` (c1) AND `evict_on_proto_bump` (c2) were cleanly evicted!
    for &cidx in &[c1, c2] {
        assert!(
            vm.jit_entries[cidx].is_none(),
            "chunk {cidx} jit_entries must be cleared on eviction"
        );
        assert_eq!(
            vm.jit_tiers[cidx], JIT_TIER_NONE,
            "chunk {cidx} jit_tiers must reset to JIT_TIER_NONE"
        );
    }
    // Calling f1/f2 enough times after restore must re-trigger compilation (proves `jit_attempted` reset!)
    vm.eval("for (let i = 0; i < 6; i++) { f1(); f2(); }")
        .expect("re-invoke evicted functions");
    for &cidx in &[c1, c2] {
        assert!(
            vm.jit_entries[cidx].is_some(),
            "chunk {cidx} must recompile cleanly after eviction reset jit_attempted"
        );
    }
}

// ============================================================================
// P0-4: `u16` Property Slot Overflow (`> 65,534`) & Uncharged O(N^2) ShapeTable OOM
// ============================================================================

#[test]
fn test_object_65536_properties_no_wrap_or_oom() {
    // Part A: 2-line script adding 65,536 unique keys inside a 64 MiB sandbox MUST hit clean
    // `TerminationReason::OutOfMemory` (`KODRA_E8003`) quickly instead of allocating ~8.5 GiB!
    {
        let mut vm = Vm::new();
        let mut cfg = SandboxConfig::convex_default();
        cfg.timeout_ms = None;
        cfg.max_heap_bytes = Some(64 * 1024 * 1024);
        vm.configure_sandbox(cfg);

        let t0 = Instant::now();
        let err = vm
            .eval("const o = {}; for (let i = 0; i < 65536; i++) o['k' + i] = i;")
            .expect_err("65536 unique keys under 64 MiB must terminate with OOM");
        let elapsed = t0.elapsed();
        assert_eq!(
            err.code,
            Some(codes::E8003_OUT_OF_MEMORY),
            "expected KODRA_E8003 OOM, got: {err:?}"
        );
        assert!(
            matches!(err.termination, Some(TerminationReason::OutOfMemory { .. })),
            "expected TerminationReason::OutOfMemory, got: {:?}",
            err.termination
        );
        assert!(
            elapsed.as_secs() < 5,
            "OOM must trigger promptly without multi-GiB blowup (took {elapsed:?})"
        );
    }

    // Part B: Reaching `MAX_SHAPE_SLOTS` (65,534) MUST cleanly reject further property additions
    // with `RangeError` and NEVER wrap `slot: u16` to 0 or corrupt property 0!
    {
        let mut shapes = ShapeTable::new();
        let keys: Vec<Atom> = (0..MAX_SHAPE_SLOTS as u32).map(|i| Atom(10_000 + i)).collect();
        let full_shape = shapes.shape_for_keys(0, &keys);
        assert_eq!(shapes.get(full_shape).prop_count(), MAX_SHAPE_SLOTS);
        assert_eq!(shapes.get(full_shape).lookup(Atom(10_000)), Some(0));
        assert_eq!(
            shapes
                .get(full_shape)
                .lookup(Atom(10_000 + (MAX_SHAPE_SLOTS as u32) - 1)),
            Some((MAX_SHAPE_SLOTS - 1) as u16)
        );
        // Adding a new key at MAX_SHAPE_SLOTS returns None (no wrap!)
        assert_eq!(shapes.try_transition_add(full_shape, Atom(999_999)), None);
        assert_eq!(
            shapes.try_transition_add_with_attrs(full_shape, Atom(999_999), 0),
            None
        );
        // Overwriting an existing key still succeeds cleanly!
        assert_eq!(
            shapes.try_transition_add(full_shape, Atom(10_000)),
            Some((full_shape, 0))
        );

        // End-to-end JS verification on a `MAX_SHAPE_SLOTS`-property object
        let mut vm = Vm::new();
        let mut prop_atoms = Vec::with_capacity(MAX_SHAPE_SLOTS);
        for i in 0..MAX_SHAPE_SLOTS {
            prop_atoms.push(vm.interner.intern(&format!("p{i}")));
        }
        let full_sh = vm
            .heap
            .shapes
            .shape_for_keys(vm.heap.object_proto, &prop_atoms);
        let big_oid = vm.heap.alloc_obj(full_sh, ObjKind::Plain, kodra_vm::heap::NO_EXTRA);
        vm.heap.set_slot(big_oid, 0, Value::from_int(123_456));
        vm.heap
            .set_slot(big_oid, (MAX_SHAPE_SLOTS - 1) as u16, Value::from_int(654_321));
        let big_atom = vm.interner.intern("__bigObj");
        vm.set_global(big_atom, Value::from_obj_id(big_oid));

        // Guard `set_slot(u16::MAX)` does not panic or wrap `slot_len`!
        let prev_slot_len = vm.heap.objects[big_oid as usize].slot_len;
        vm.heap.set_slot(big_oid, u16::MAX, Value::from_int(77));
        assert!(vm.heap.shape_slot_overflow);
        vm.heap.shape_slot_overflow = false;
        assert_eq!(vm.heap.objects[big_oid as usize].slot_len, prev_slot_len);

        // JS property addition past 65,534 throws RangeError and leaves `p0` intact!
        let err = vm
            .eval("__bigObj.overflowKey = 999;")
            .expect_err("exceeding 65534 properties must throw RangeError");
        assert_eq!(err.kind, "RangeError", "expected RangeError, got: {err:?}");
        let err2 = vm
            .eval("__bigObj['computedOverflow'] = 888;")
            .expect_err("computed set exceeding 65534 properties must throw RangeError");
        assert_eq!(err2.kind, "RangeError");

        let intact = vm
            .eval("__bigObj.p0 === 123456 && __bigObj.p65533 === 654321 && !('overflowKey' in __bigObj)")
            .expect("verify intact properties");
        assert_eq!(
            intact.as_bool(),
            Some(true),
            "slot 0 and last slot must NEVER be corrupted on overflow"
        );
    }
}

// ============================================================================
// P0-6: Cross-Request `root_by_proto` / Shape Leak, Arena Cap & REGEXP_JIT_MEM Budget
// ============================================================================

#[test]
fn test_warm_vm_1000_requests_proto_root_and_shape_leak() {
    let mut vm = Vm::new();
    vm.eval(
        r#"
        globalThis.handleReq = function(id) {
            const proto = { tag: id, mul(x) { return x * 2 + this.tag; } };
            const obj = Object.create(proto);
            obj.a = id;
            obj.b = id + 1;
            return obj.mul(3) + obj.a + obj.b;
        };
        "#,
    )
    .expect("setup handler");

    let ckpt = vm.capture_request_checkpoint();
    let obj_wm = vm.heap.objects.len();
    let base_root_protos = vm.heap.shapes.root_by_proto_len();

    let mut shapes_after_req1 = 0usize;
    for req_id in 1..=1000i32 {
        let v = vm
            .eval(&format!("handleReq({req_id})"))
            .expect("request execution failed");
        let expected = (6 + req_id) + req_id + (req_id + 1);
        assert_eq!(v.as_int(), Some(expected), "wrong result on req {req_id}");
        vm.restore_request_checkpoint(&ckpt);
        if req_id == 1 {
            shapes_after_req1 = vm.heap.shapes.shapes.len();
        }
    }

    // 1. `root_by_proto` MUST NOT leak any request-local prototype entries!
    assert_eq!(
        vm.heap.shapes.root_by_proto_len(),
        base_root_protos,
        "root_by_proto leaked entries across 1000 requests"
    );
    for proto in vm.heap.shapes.root_protos() {
        assert!(
            proto == kodra_vm::shape::INVALID_OBJ || (proto as usize) < obj_wm,
            "post-watermark proto OID {proto} (>= {obj_wm}) still pinned in root_by_proto!"
        );
    }

    // 2. `shapes.len()` MUST stay constant after Request 1 (dormant local root reuse, zero leak!)
    assert_eq!(
        vm.heap.shapes.shapes.len(),
        shapes_after_req1,
        "ShapeTable leaked shapes across 1000 warm requests ({} -> {})",
        shapes_after_req1,
        vm.heap.shapes.shapes.len()
    );

    // 3. StringBumpArena warm chunk retention after a spike GC is capped at <= 64 KiB!
    vm.eval(
        r#"
        let s = "";
        for (let i = 0; i < 4000; i++) {
            const tmp = "spike_arena_payload_" + i + "_0123456789abcdef0123456789";
            if (i === 3999) s = tmp;
        }
        s.length
        "#,
    )
    .expect("string spike failed");
    let _ = vm.collect_garbage();
    let (_, _, arena_cap) = vm.heap.string_arena_stats();
    assert!(
        arena_cap <= 64 * 1024,
        "StringBumpArena retained {arena_cap} bytes (> 64 KiB cap) after GC"
    );

    // 4. Single sandboxed tenant generating many unique hot regexes is capped by its 256 KiB
    //    per-VM RegExp JIT budget and CANNOT exhaust the 32 MiB global REGEXP_JIT_MEM pool!
    let mut attacker = Vm::new();
    let mut cfg = SandboxConfig::convex_default();
    cfg.timeout_ms = None;
    cfg.max_regexp_steps = None; // allow regex JIT path under sandbox budget!
    attacker.configure_sandbox(cfg);

    let before_global = global_regexp_jit_exec_bytes();
    attacker
        .eval(
            r#"
            let hits = 0;
            for (let i = 0; i < 600; i++) {
                const re = new RegExp("tenant_flood_" + i + "_([a-z0-9]+)_tail_" + (i * 7));
                const s = "tenant_flood_" + i + "_abc123_tail_" + (i * 7);
                for (let k = 0; k < 6; k++) {
                    if (re.test(s)) hits++;
                }
            }
            hits
            "#,
        )
        .expect("attacker regex loop must cleanly fall back to interpreter when budget hits 0");
    let after_global = global_regexp_jit_exec_bytes();
    let delta_bytes = after_global.saturating_sub(before_global);
    // Allow small page/alignment rounding over the 256 KiB per-VM cap (never multi-MiB!)
    assert!(
        delta_bytes <= 512 * 1024,
        "single sandboxed tenant consumed {delta_bytes} bytes of global REGEXP_JIT_MEM!"
    );
}

// ============================================================================
// P1-8: `restore_request_checkpoint` Map/Set Hash Corruption When `!prefix_intact`
// ============================================================================

#[test]
fn test_checkpoint_restore_map_set_hash_after_gc_string_reuse() {
    let mut vm = Vm::new();
    vm.eval(
        r#"
        globalThis.__m = new Map();
        globalThis.__s = new Set();
        globalThis.__k1 = "long_pre_checkpoint_map_key_alpha_0123456789";
        globalThis.__s1 = "long_pre_checkpoint_set_key_alpha_0123456789";
        __m.set(__k1, 777);
        __s.add(__s1);
        "#,
    )
    .expect("setup Map/Set");

    let k1_atom = vm.interner.intern("__k1");
    let s1_atom = vm.interner.intern("__s1");
    let orig_k1_sid = vm.get_global(k1_atom).unwrap().as_str_id().unwrap();
    let orig_s1_sid = vm.get_global(s1_atom).unwrap().as_str_id().unwrap();
    assert!(
        vm.heap.strings[orig_k1_sid as usize].len() > 24,
        "key must be content-hashed (> 24B)"
    );

    let ckpt = vm.capture_request_checkpoint();

    // During request: clear Map/Set & drop references to __k1/__s1, then GC so `orig_k1_sid` and
    // `orig_s1_sid` land on `free_strings` (`prefix_intact == false`!).
    vm.eval("__m.clear(); __s.clear(); __k1 = null; __s1 = null;")
        .expect("clear in request");
    let _ = vm.collect_garbage();
    assert!(
        vm.heap.strings[orig_k1_sid as usize].is_empty(),
        "orig_k1_sid must be swept by mid-request GC"
    );
    assert!(
        vm.heap.strings[orig_s1_sid as usize].is_empty(),
        "orig_s1_sid must be swept by mid-request GC"
    );

    // Reuse the EXACT same string IDs with DIFFERENT content (`>= 32B`), and insert them back
    // into `__m` (with value 777) and `__s` so `cur.entries == saved.entries` and
    // `cur.items == saved.items` BIT-FOR-BIT while `cur.index` holds the WRONG content hash!
    vm.heap.strings[orig_k1_sid as usize] =
        JsStr::from("DIFFERENT_reused_slot_map_key_9876543210_xyz");
    vm.heap.strings[orig_s1_sid as usize] =
        JsStr::from("DIFFERENT_reused_slot_set_key_9876543210_xyz");
    vm.set_global(k1_atom, Value::from_str_id(orig_k1_sid));
    vm.set_global(s1_atom, Value::from_str_id(orig_s1_sid));
    vm.eval("__m.set(__k1, 777); __s.add(__s1);")
        .expect("reinsert reused string IDs");

    // Verify the exact collision condition that previously broke restore!
    let m_atom = vm.interner.intern("__m");
    let m_oid = vm.get_global(m_atom).unwrap().as_obj_id().unwrap();
    let mid = vm.heap.objects[m_oid as usize].extra as usize;
    assert_eq!(vm.heap.maps[mid].live_count, 1);

    // Restore checkpoint -> MUST restore `cur.index` too because `!prefix_intact`!
    vm.restore_request_checkpoint(&ckpt);

    let ok = vm
        .eval(
            r#"
            const freshK1 = "long_pre_checkpoint_" + "map_key_alpha_0123456789";
            const freshS1 = "long_pre_checkpoint_" + "set_key_alpha_0123456789";
            __m.get(freshK1) === 777 && __m.get(__k1) === 777 && __s.has(freshS1) && __s.has(__s1)
            "#,
        )
        .expect("verify Map/Set lookup after restore");
    assert_eq!(
        ok.as_bool(),
        Some(true),
        "Map/Set index hash must NOT be corrupted after !prefix_intact checkpoint restore"
    );
}

// ============================================================================
// P1-9: `RegexpLimitGuard` in `call_value`/`call_closure`/`drain_microtasks`
//       + `SandboxConfig::convex_default().allow_eval == false`
// ============================================================================

#[test]
fn test_call_value_enforces_regexp_step_limit_across_vms() {
    // 1. Verify `SandboxConfig::convex_default().allow_eval == false`
    let convex_cfg = SandboxConfig::convex_default();
    assert!(
        !convex_cfg.allow_eval,
        "SandboxConfig::convex_default() MUST disable eval/new Function"
    );
    {
        let mut cvm = Vm::new();
        cvm.configure_sandbox(convex_cfg);
        assert!(
            cvm.eval("eval('1 + 1')").is_err(),
            "eval() must be blocked under convex_default()"
        );
        assert!(
            cvm.eval("new Function('return 1')()").is_err(),
            "new Function() must be blocked under convex_default()"
        );
    }

    // 2. Set up `vm_a` (strict `max_regexp_steps = 500`) and `vm_b` (unrestricted) on same thread
    let mut vm_a = Vm::new();
    vm_a.eval(
        r#"
        globalThis.runReDoS = function() {
            return /(a+)+\1b/.test("a".repeat(30) + "!");
        };
        globalThis.queueReDoS = function() {
            Promise.resolve().then(runReDoS);
        };
        "#,
    )
    .expect("setup vm_a");
    vm_a.configure_sandbox(SandboxConfig {
        max_regexp_steps: Some(500),
        ..SandboxConfig::unrestricted()
    });

    let mut vm_b = Vm::new();
    vm_b.configure_sandbox(SandboxConfig::unrestricted());

    let run_atom = vm_a.interner.intern("runReDoS");
    let run_fn = vm_a.get_global(run_atom).unwrap();
    let run_oid = run_fn.as_obj_id().unwrap();
    let queue_atom = vm_a.interner.intern("queueReDoS");
    let queue_fn = vm_a.get_global(queue_atom).unwrap();

    // Clobber thread-local step limit to 0 via unrestricted `vm_b` before EVERY entry point!
    vm_b.eval("/a/.test('a')").unwrap();
    set_active_regexp_step_limit(0);

    // Entry point A: `Vm::call_value`
    let err_cv = vm_a
        .call_value(run_fn, Value::UNDEFINED, &[])
        .expect_err("call_value must enforce vm_a max_regexp_steps after vm_b ran");
    assert_ne!(err_cv, Value::EMPTY);
    assert_eq!(
        vm_a.termination_reason(),
        Some(&TerminationReason::RegExpStepLimit { limit: 500 })
    );

    // Entry point B: `Vm::call_closure`
    vm_a.reset_for_reuse();
    vm_b.eval("/b/.test('b')").unwrap();
    set_active_regexp_step_limit(0);
    let err_cc = vm_a
        .call_closure(run_oid, Value::UNDEFINED, &[])
        .expect_err("call_closure must enforce vm_a max_regexp_steps after vm_b ran");
    assert_ne!(err_cc, Value::EMPTY);
    assert_eq!(
        vm_a.termination_reason(),
        Some(&TerminationReason::RegExpStepLimit { limit: 500 })
    );

    // Entry point C: `Vm::drain_microtasks`
    vm_a.reset_for_reuse();
    vm_a.call_value(queue_fn, Value::UNDEFINED, &[])
        .expect("enqueue microtask");
    vm_b.eval("/c/.test('c')").unwrap();
    set_active_regexp_step_limit(0);
    vm_a.drain_microtasks();
    assert_eq!(
        vm_a.termination_reason(),
        Some(&TerminationReason::RegExpStepLimit { limit: 500 }),
        "drain_microtasks must enforce vm_a max_regexp_steps after vm_b ran"
    );
}

// ============================================================================
// P2-3: RegExp JIT Self-Referencing Backref `/(a\1)/` & Timeout Without `max_regexp_steps`
// ============================================================================

#[test]
fn test_regexp_jit_self_backref_and_timeout_without_step_cap() {
    // Part A: ECMA-262 unfinished self-referencing capture `/(a\1)/` MUST match `"a"` in BOTH
    // bytecode NFA interpreter AND native x86-64 RegExp JIT!
    {
        set_active_regexp_step_limit(0);
        let re = CompiledRegex::compile(r"(a\1)", "").expect("compile /(a\\1)/");
        let mut caps = [-1i32; 4];
        if let Some(rc) = re.debug_exec_jit_raw(b"a", 0, &mut caps, 10_000) {
            assert_eq!(rc, 1, "RegExp JIT must match /(a\\1)/ against 'a'");
            assert_eq!(&caps[0..4], &[0, 1, 0, 1]);
        }

        let mut vm = Vm::new();
        let res = vm
            .eval(
                r#"
                const re = /(a\1)/;
                let ok = true;
                // Run >= 8 times to trigger JIT_COMPILE_THRESHOLD and exercise native RegExp JIT!
                for (let i = 0; i < 12; i++) {
                    const m = re.exec("a");
                    if (!m || m[0] !== "a" || m[1] !== "a") ok = false;
                }
                const m2 = /(a\1)+/.exec("aa");
                ok && m2 !== null && m2[0] === "aa" && m2[1] === "a"
                "#,
            )
            .expect("eval self-referencing backref");
        assert_eq!(
            res.as_bool(),
            Some(true),
            "/(a\\1)/ and /(a\\1)+/ must match per ECMA-262 across interpreter and RegExp JIT"
        );
    }

    // Part B: `timeout_ms: Some(50)` with `max_regexp_steps: None` MUST NOT hang past timeout
    // on catastrophic backtracking RegExps!
    {
        let mut vm = Vm::new();
        vm.configure_sandbox(SandboxConfig {
            timeout_ms: Some(50),
            max_regexp_steps: None,
            ..SandboxConfig::unrestricted()
        });

        let started = Instant::now();
        let err = vm
            .eval(r#"/(a+)+\1b/.test("a".repeat(35) + "!")"#)
            .expect_err("catastrophic RegExp under timeout_ms without max_regexp_steps must abort");
        let elapsed = started.elapsed();

        assert!(
            elapsed.as_millis() < 500,
            "RegExp hung past timeout_ms (took {elapsed:?})"
        );
        assert!(
            matches!(
                err.termination,
                Some(TerminationReason::Timeout { .. })
                    | Some(TerminationReason::RegExpStepLimit { .. })
            ),
            "expected Timeout or RegExpStepLimit termination, got: {:?}",
            err.termination
        );
    }
}

// ============================================================================
// P0-10: Local Variable Self-Assignment Clobber (`args = { ...args, k: v }`,
//        `arr = [...arr, x]`, `x = (o.p += x)`, `x = x++`, `C = class { static x = C.k }`)
// ============================================================================

#[test]
fn test_local_self_assign_spread_array_object_class_update_no_clobber() {
    let mut vm = Vm::new();
    let res = vm
        .eval(
            r#"
            function patchArgs(args, liveWorkspaces) {
                args = { ...args, workspaces: liveWorkspaces };
                return args;
            }
            function patchObjComputed(obj) {
                obj = { a: obj.a + 1, [obj.k]: obj.v, ...obj, tag: obj.a };
                return obj;
            }
            function patchArr(arr, extra) {
                arr = [...arr, extra, ...arr];
                return arr;
            }
            function patchArrHole(arr) {
                arr = [arr[0], , ...arr];
                return arr;
            }
            function compoundSelf() {
                let x = 10;
                const o = { p: 1, q: null };
                x = (o.p += x);
                let y = 7;
                y = (o.q ??= y);
                let z = 3;
                z = z++;
                let s = "5";
                s = s++;
                return [x, o.p, y, o.q, z, s];
            }
            function classSelf() {
                let C = { k: "ok", m: "greet" };
                C = class {
                    static val = C.k;
                    [C.m]() { return 42; }
                };
                return [C.val, new C().greet()];
            }

            // Exercise both cold interpreter and hot JIT tiers
            let ok = true;
            for (let i = 0; i < 150; i++) {
                const r = patchArgs({ revision: i, full: true, origin: "core", workspaces: [] }, ["ws1"]);
                if (r.revision !== i || r.full !== true || r.origin !== "core" || r.workspaces.length !== 1 || r.workspaces[0] !== "ws1") {
                    ok = false;
                    break;
                }
                const o = patchObjComputed({ a: i, k: "dyn", v: "val" });
                if (o.a !== i || o.dyn !== "val" || o.tag !== i) {
                    ok = false;
                    break;
                }
                const a = patchArr([1, 2], i);
                if (a.length !== 5 || a[0] !== 1 || a[1] !== 2 || a[2] !== i || a[3] !== 1 || a[4] !== 2) {
                    ok = false;
                    break;
                }
                const h = patchArrHole([9, 8]);
                if (h.length !== 4 || h[0] !== 9 || (1 in h) || h[2] !== 9 || h[3] !== 8) {
                    ok = false;
                    break;
                }
                const cs = compoundSelf();
                if (JSON.stringify(cs) !== "[11,11,7,7,3,5]") {
                    ok = false;
                    break;
                }
                const cl = classSelf();
                if (cl[0] !== "ok" || cl[1] !== 42) {
                    ok = false;
                    break;
                }
            }
            ok
            "#,
        )
        .expect("self-assign eval failed");
    assert_eq!(
        res.as_bool(),
        Some(true),
        "local self-assignment must never clobber dst before reading RHS subexpressions"
    );
}

// ============================================================================
// P0-11: BigInt fused MulMod `(a * b) % m` must still reduce `% m` when a or b is 1n
// ============================================================================

#[test]
fn test_bigint_mul_mod_by_one_still_reduces_modulo() {
    let mut vm = Vm::new();
    let res = vm
        .eval(
            r#"
            function mulmod(a, b, m) {
                return (a * b) % m;
            }
            const big = (1n << 80n) + 7n;
            const bigMod = 97n;
            const expectedBig = big % bigMod;
            let ok = true;
            for (let i = 0; i < 200; i++) {
                const one = i % 2 === 0 ? 1n : (2n - 1n);
                if (mulmod(10n, one, 3n) !== 1n) { ok = false; break; }
                if (mulmod(one, 10n, 3n) !== 1n) { ok = false; break; }
                if (mulmod(-10n, one, 3n) !== -1n) { ok = false; break; }
                if (mulmod(one, -10n, 3n) !== -1n) { ok = false; break; }
                if (mulmod(10n, one, -3n) !== 1n) { ok = false; break; }
                if (mulmod(one, 10n, -3n) !== 1n) { ok = false; break; }
                if (mulmod(3n, one, 3n) !== 0n) { ok = false; break; }
                if (mulmod(one, 3n, 3n) !== 0n) { ok = false; break; }
                if (mulmod(big, one, bigMod) !== expectedBig) { ok = false; break; }
                if (mulmod(one, big, bigMod) !== expectedBig) { ok = false; break; }
                // Division by zero must still throw RangeError even when one operand is 1n
                let threw = false;
                try { mulmod(10n, one, 0n); } catch (e) { threw = e instanceof RangeError; }
                if (!threw) { ok = false; break; }
            }
            ok
            "#,
        )
        .expect("bigint mulmod eval failed");
    assert_eq!(
        res.as_bool(),
        Some(true),
        "fused BigInt (a * b) % m must reduce modulo m even when a === 1n or b === 1n"
    );
}

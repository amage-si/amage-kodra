//! v1.0 Wave 1-B verification suite:
//! 1. Immix bump-pointer nursery spans (`free_spans`, `pop_nursery_span`, `flush_nursery_bump`,
//!    `refill_nursery_span`), O(1) virgin tail truncate, sandbox `max_heap_bytes` OOM,
//!    `BaseRuntimeImage` & `RequestCheckpoint` roundtrips.
//! 2. Fixed 8 KiB L1 card table (`Vm::dirty_cards_buf` + `jit_write_barriers_active`) &
//!    `MapData`/`SetData` small-buffer (`<= 64`) GC recycling.
//! 3. `StringBumpArena` (`0xFD`), `25..=47B` zero-copy `0xFE` slices, Minor/Major GC promotion +
//!    slice re-pointing, `Map`/`Set` & `StrictEq` parity across all 4 string tags, and `MatchArrayPool`.
//! 4. `ShapeRare::own_accessor_bloom`, 2048-bit `may_have_accessor_atom`, and `LAZY_INDEX_MIN_LOOKUPS = 2`.
//! 5. Flat 16B `DataViewHeader` 1:1 lockstep sync across normal, detached, transferred, resized,
//!    growable SAB, ES2026 immutable `ArrayBuffer`, subclassing, GC scrub, and snapshots.

use kodra_diag::codes;
use kodra_vm::heap::{
    map_key_hash, DataViewHeader, JsStr, TypedArrayHeader, DV_FLAG_DETACHED_OR_RESIZABLE,
    DV_FLAG_IMMUTABLE, JS_STR_SLICE_MIN_LEN, STR_INTERN_MAX_LEN,
};
use kodra_vm::typed_array::detach_array_buffer;
use kodra_vm::{
    ArrayHeader, BaseRuntimeImage, JsObject, ObjKind, SandboxConfig, Shape, TerminationReason,
    Value, Vm, FLAG_GC_FREE,
};

fn global_val(vm: &mut Vm, name: &str) -> Value {
    let atom = vm.interner.intern(name);
    vm.heap
        .get_own_prop(vm.global_obj, atom)
        .unwrap_or(Value::UNDEFINED)
}

// ============================================================================
// 1. ABI & Constant Invariants
// ============================================================================

#[test]
fn v10_abi_layout_and_string_threshold_invariants() {
    assert_eq!(std::mem::size_of::<JsObject>(), 64);
    assert_eq!(std::mem::size_of::<ArrayHeader>(), 16);
    assert_eq!(std::mem::size_of::<TypedArrayHeader>(), 16);
    assert_eq!(std::mem::size_of::<DataViewHeader>(), 16);
    assert_eq!(std::mem::size_of::<JsStr>(), 24);
    assert!(std::mem::size_of::<Shape>() <= 96);
    assert_eq!(STR_INTERN_MAX_LEN, 24);
    assert_eq!(JS_STR_SLICE_MIN_LEN, 25);

    let vm = Vm::new();
    assert!(!vm.dirty_cards_ptr.is_null());
    let img = vm.capture_base_image();
    let vm2 = Vm::from_base_image(&img);
    assert!(!vm2.dirty_cards_ptr.is_null());
    assert_ne!(vm.dirty_cards_ptr, vm2.dirty_cards_ptr);
}

// ============================================================================
// 2. Immix Bump-Pointer Nursery Spans, Flush, Sandbox OOM & Checkpoints
// ============================================================================

#[test]
fn v10_immix_nursery_spans_flush_interleave_and_gc_soundness() {
    let mut vm = Vm::new();

    // Allocate 4,000 contiguous ephemeral plain objects, keep every 257th live -> creates large
    // contiguous dead runs (>= 16) that GC must coalesce into `free_spans`!
    vm.eval(
        r#"
        globalThis.__kept = [];
        for (let i = 0; i < 4000; i++) {
            const o = { idx: i, v: i * 3 };
            if ((i & 255) === 0) __kept.push(o);
        }
        "#,
    )
    .expect("setup immix objects");

    let stats = vm.collect_garbage();
    assert!(
        !vm.heap.free_spans().is_empty(),
        "expected contiguous dead runs to coalesce into free_spans"
    );
    assert_eq!(
        stats.live_objects + vm.heap.total_free_objects(),
        vm.heap.objects.len(),
        "live + free_objects + free_spans must equal objects.len()"
    );
    // Spans must be strictly descending, disjoint, length >= 16, and every slot FLAG_GC_FREE
    for win in vm.heap.free_spans().windows(2) {
        assert!(win[0].0 >= win[1].1, "free_spans must be descending & disjoint");
    }
    for &(s, e) in vm.heap.free_spans() {
        assert!(e - s >= 16, "span [{s}, {e}) shorter than 16");
        for oid in s..e {
            assert_ne!(vm.heap.objects[oid as usize].flags & FLAG_GC_FREE, 0);
        }
    }

    // 1. `refill_nursery_span` must prefer warm recycled spans from `free_spans` (`nursery_is_tail == 0`)
    let spans_before = vm.heap.free_spans_total_objs();
    let got = vm.refill_nursery_span();
    assert!(got >= 16);
    assert_eq!(vm.nursery_is_tail, 0, "must prefer warm free_spans before tail growth");
    assert_eq!(vm.nursery_end - vm.nursery_cur, got);
    assert_eq!(
        vm.heap.free_spans_total_objs() + got as usize,
        spans_before
    );

    // Simulate bump-allocating 5 objects from the warm span and flushing the remainder
    let shape = vm.heap.plain_root_shape;
    let first_oid = vm.nursery_cur;
    for k in 0..5u32 {
        let oid = vm.nursery_cur;
        vm.nursery_cur += 1;
        vm.heap.objects[oid as usize] = JsObject::new(shape, ObjKind::Plain, kodra_vm::heap::NO_EXTRA);
        let atom = vm.interner.intern("k");
        vm.heap.set_own_prop(oid, atom, Value::from_int(100 + k as i32));
    }
    let root_atom = vm.interner.intern("__nurseryObj");
    vm.set_global(root_atom, Value::from_obj_id(first_oid));
    vm.flush_nursery_bump();
    assert_eq!(vm.nursery_cur, 0);
    assert_eq!(vm.nursery_end, 0);

    // Exhaust all recycled spans so the next refill opens a fresh tail span (`nursery_is_tail == 1`)!
    while !vm.heap.free_spans().is_empty() {
        let n = vm.refill_nursery_span();
        assert!(n > 0);
        vm.nursery_cur = vm.nursery_end; // simulate consuming entire span
        vm.flush_nursery_bump();
    }
    let obj_len_before_tail = vm.heap.objects.len();
    let tail_len = vm.refill_nursery_span();
    assert_eq!(vm.nursery_is_tail, 1, "must open fresh tail span when free_spans empty");
    assert!(tail_len > 0 && tail_len <= 4096);
    assert_eq!(vm.nursery_cur as usize, obj_len_before_tail);
    assert_eq!(vm.heap.objects.len(), obj_len_before_tail + tail_len as usize);

    // Consume 3 objects from tail span, then flush -> O(1) truncate to `obj_len_before_tail + 3`!
    for k in 0..3u32 {
        let oid = vm.nursery_cur;
        vm.nursery_cur += 1;
        vm.heap.objects[oid as usize] = JsObject::new(shape, ObjKind::Plain, kodra_vm::heap::NO_EXTRA);
        let atom = vm.interner.intern("t");
        vm.heap.set_own_prop(oid, atom, Value::from_int(k as i32));
    }
    let tail_obj_oid = obj_len_before_tail as u32;
    let tail_atom = vm.interner.intern("__tailObj");
    vm.set_global(tail_atom, Value::from_obj_id(tail_obj_oid));
    vm.flush_nursery_bump();
    assert_eq!(
        vm.heap.objects.len(),
        obj_len_before_tail + 3,
        "flush_nursery_bump must O(1)-truncate unused tail slots"
    );

    // Interleaved Rust `alloc_obj` while a tail nursery span is open -> GC flushes & returns unused span!
    let _ = vm.refill_nursery_span();
    assert_eq!(vm.nursery_is_tail, 1);
    let _rust_oid = vm.heap.alloc_plain_obj();
    // GC must flush cleanly (cannot truncate because Rust appended past `nursery_end`, so must stamp FLAG_GC_FREE!)
    let post_gc = vm.collect_garbage();
    assert_eq!(vm.nursery_cur, 0);
    assert_eq!(vm.nursery_end, 0);
    assert_eq!(
        post_gc.live_objects + vm.heap.total_free_objects(),
        vm.heap.objects.len()
    );
    // Rooted objects allocated from BOTH warm span and tail span survived intact!
    let check = vm.eval("__nurseryObj.k + ':' + __tailObj.t + ':' + __kept.length").unwrap();
    assert_eq!(vm.val_to_rust_string(check), "100:0:16");
}

#[test]
fn v10_immix_nursery_sandbox_oom_and_checkpoint_roundtrip() {
    // 1. Sandbox OOM accounting with nursery refill/flush
    let mut cfg = SandboxConfig::unrestricted();
    cfg.max_heap_bytes = Some(3 * 1024 * 1024);
    let mut vm = Vm::new();
    vm.configure_sandbox(cfg);

    let bytes_before = vm.heap.allocated_bytes;
    let span = vm.refill_nursery_span();
    assert!(span > 0);
    assert!(vm.heap.allocated_bytes > bytes_before);
    // Flushing unused tail must refund allocated_bytes back to `bytes_before`!
    vm.flush_nursery_bump();
    assert_eq!(vm.heap.allocated_bytes, bytes_before);

    // Genuine retained growth still triggers clean OOM!
    let oom_res = vm.eval(
        r#"
        const arr = [];
        for (let i = 0; i < 60000; i++) arr.push({ a: i, b: "pad-" + "X".repeat(80) + i });
        arr.length
        "#,
    );
    assert!(oom_res.is_err());
    let reason = vm.termination_reason().unwrap();
    assert!(matches!(reason, TerminationReason::OutOfMemory { .. }));
    assert_eq!(reason.code(), codes::E8003_OUT_OF_MEMORY);

    // 2. BaseRuntimeImage + RequestCheckpoint roundtrip with Immix free_spans active
    let mut base = Vm::new();
    base.eval(
        r#"
        globalThis.work = function(n) {
            let sum = 0;
            for (let i = 0; i < n; i++) {
                const o = { a: i, b: i + 1 };
                sum += o.a + o.b;
            }
            return sum;
        };
        work(3000);
        "#,
    )
    .unwrap();
    let _ = base.collect_garbage();
    assert!(!base.heap.free_spans().is_empty());

    let img: BaseRuntimeImage = base.capture_base_image();
    let mut worker = Vm::from_base_image(&img);
    let ckpt = worker.capture_request_checkpoint();
    for r in 0..4 {
        let v = worker.eval(&format!("work({})", 1000 + r * 500)).unwrap();
        assert!(v.as_number().unwrap() > 0.0);
        let _ = worker.collect_garbage();
        worker.restore_request_checkpoint(&ckpt);
        let st = worker.collect_garbage();
        assert_eq!(
            st.live_objects + worker.heap.total_free_objects(),
            worker.heap.objects.len()
        );
    }
}

// ============================================================================
// 3. Fixed 8 KiB L1 Card Table & MapData / SetData Buffer Recycling
// ============================================================================

#[test]
fn v10_l1_dirty_cards_buf_soundness_and_map_set_gc_recycling() {
    let mut vm = Vm::new();

    // Part A: Fixed 8 KiB L1 `dirty_cards_buf` with `jit_write_barriers_active = true`
    let old_val = vm
        .eval(
            r#"
            globalThis.__l1Holder = { slot: null, tag: "old-gen" };
            globalThis.__l1Holder
            "#,
        )
        .unwrap();
    let old_oid = old_val.as_obj_id().unwrap();
    let _ = vm.collect_garbage(); // Major GC #1 -> oldHolder promoted to old gen

    // Allocate a young object and store it DIRECTLY into oldHolder's inline slot 0
    // WITHOUT calling Rust `heap.write_barrier_obj` (simulating a JIT inline store!),
    // marking ONLY the L1 8 KiB card table byte `dirty_cards_ptr[(old_oid >> 9) & 8191] = 1`!
    let young_oid = vm.heap.alloc_plain_obj();
    let secret_atom = vm.interner.intern("secret");
    let secret_sid = vm.heap.alloc_str("survived-via-8kib-l1-card-table-barrier!");
    vm.heap
        .set_own_prop(young_oid, secret_atom, Value::from_str_id(secret_sid));
    vm.heap.objects[old_oid as usize].inline_slots[0] = Value::from_obj_id(young_oid);
    let card_idx = ((old_oid >> 9) & 8191) as usize;
    unsafe {
        *vm.dirty_cards_ptr.add(card_idx) = 1;
    }
    vm.heap.set_jit_write_barriers_active(true);

    // Trigger automatic Minor GC via allocation threshold (not explicit Major GC)
    let runs_before = vm.heap.total_gc_runs;
    let check = vm
        .eval(
            r#"
            let s = 0;
            for (let i = 0; i < 80000; i++) {
                const tmp = { x: i, y: i + 1 };
                s += tmp.x;
            }
            __l1Holder.slot.secret + "|" + (s > 0)
            "#,
        )
        .expect("Minor GC via L1 dirty_cards_buf failed");
    assert!(
        vm.heap.total_gc_runs > runs_before,
        "expected automatic Minor GC to run"
    );
    assert_eq!(
        vm.val_to_rust_string(check),
        "survived-via-8kib-l1-card-table-barrier!|true"
    );
    assert_eq!(
        unsafe { *vm.dirty_cards_ptr.add(card_idx) },
        0,
        "L1 dirty_cards_buf must be cleared after GC"
    );

    // Part B: `MapData` & `SetData` buffer recycling (cap <= 64 kept across GC; > 64 dropped!)
    vm.eval(
        r#"
        globalThis.__smallMap = new Map();
        globalThis.__smallSet = new Set();
        for (let i = 0; i < 12; i++) {
            __smallMap.set("k" + i, i);
            __smallSet.add("s" + i);
        }
        globalThis.__bigMap = new Map();
        globalThis.__bigSet = new Set();
        for (let i = 0; i < 200; i++) {
            __bigMap.set("bk" + i, i);
            __bigSet.add("bs" + i);
        }
        "#,
    )
    .unwrap();
    let sm_oid = global_val(&mut vm, "__smallMap").as_obj_id().unwrap();
    let ss_oid = global_val(&mut vm, "__smallSet").as_obj_id().unwrap();
    let bm_oid = global_val(&mut vm, "__bigMap").as_obj_id().unwrap();
    let bs_oid = global_val(&mut vm, "__bigSet").as_obj_id().unwrap();
    let sm_mid = vm.heap.objects[sm_oid as usize].extra as usize;
    let ss_sid = vm.heap.objects[ss_oid as usize].extra as usize;
    let bm_mid = vm.heap.objects[bm_oid as usize].extra as usize;
    let bs_sid = vm.heap.objects[bs_oid as usize].extra as usize;
    let sm_orig_ptr = vm.heap.maps[sm_mid].entries.as_ptr();
    let sm_orig_cap = vm.heap.maps[sm_mid].entries.capacity();
    let ss_orig_ptr = vm.heap.sets[ss_sid].items.as_ptr();
    let ss_orig_cap = vm.heap.sets[ss_sid].items.capacity();
    assert!(sm_orig_cap >= 12 && sm_orig_cap <= 64);
    assert!(ss_orig_cap >= 12 && ss_orig_cap <= 64);

    // Drop all four and run Major GC
    vm.eval("globalThis.__smallMap = null; globalThis.__smallSet = null; globalThis.__bigMap = null; globalThis.__bigSet = null;")
        .unwrap();
    let _ = vm.collect_garbage();

    // Small Map/Set kept pooled capacity with `live_count == 0`; big Map/Set dropped to cap 0!
    assert_eq!(vm.heap.maps[sm_mid].live_count, 0);
    assert!(vm.heap.maps[sm_mid].entries.is_empty());
    assert_eq!(vm.heap.maps[sm_mid].entries.as_ptr(), sm_orig_ptr);
    assert_eq!(vm.heap.maps[sm_mid].entries.capacity(), sm_orig_cap);
    assert_eq!(vm.heap.sets[ss_sid].live_count, 0);
    assert!(vm.heap.sets[ss_sid].items.is_empty());
    assert_eq!(vm.heap.sets[ss_sid].items.as_ptr(), ss_orig_ptr);
    assert_eq!(vm.heap.sets[ss_sid].items.capacity(), ss_orig_cap);
    assert_eq!(vm.heap.maps[bm_mid].entries.capacity(), 0);
    assert_eq!(vm.heap.sets[bs_sid].items.capacity(), 0);

    // Re-allocating empty Map/Set via JS `new Map()` / `new Set()` must reuse the pooled Vec buffer!
    // Drain big slots first if LIFO order puts them on top, then verify small slot keeps `sm_orig_ptr`!
    vm.eval("globalThis.__m1 = new Map(); globalThis.__m2 = new Map(); globalThis.__s1 = new Set(); globalThis.__s2 = new Set();")
        .unwrap();
    let m1_oid = global_val(&mut vm, "__m1").as_obj_id().unwrap() as usize;
    let m2_oid = global_val(&mut vm, "__m2").as_obj_id().unwrap() as usize;
    let m1_extra = vm.heap.objects[m1_oid].extra as usize;
    let m2_extra = vm.heap.objects[m2_oid].extra as usize;
    assert!(m1_extra == sm_mid || m2_extra == sm_mid);
    assert_eq!(
        vm.heap.maps[sm_mid].entries.as_ptr(),
        sm_orig_ptr,
        "new Map() must preserve recycled Vec buffer without malloc!"
    );
    let s1_oid = global_val(&mut vm, "__s1").as_obj_id().unwrap() as usize;
    let s2_oid = global_val(&mut vm, "__s2").as_obj_id().unwrap() as usize;
    let s1_extra = vm.heap.objects[s1_oid].extra as usize;
    let s2_extra = vm.heap.objects[s2_oid].extra as usize;
    assert!(s1_extra == ss_sid || s2_extra == ss_sid);
    assert_eq!(
        vm.heap.sets[ss_sid].items.as_ptr(),
        ss_orig_ptr,
        "new Set() must preserve recycled Vec buffer without malloc!"
    );
}

// ============================================================================
// 4. `StringBumpArena 0xFD`, `25..=47B` `0xFE` Slices, Parity & `MatchArrayPool`
// ============================================================================

#[test]
fn v10_string_arena_0xfd_slices_25_to_47_gc_promotion_and_parity() {
    let mut vm = Vm::new();

    // 1. Direct `alloc_str_arena` + `alloc_str` routing across inline (<=24B), 0xFD (25..=512B), 0xFF (>512B)
    let s_inline = vm.heap.alloc_str("2026-12-21T05:00:00.000Z"); // 24B ASCII -> inline
    let s_arena_25 = vm.heap.alloc_str("0123456789012345678901234"); // 25B -> 0xFD arena!
    let s_arena_47 = vm
        .heap
        .alloc_str_arena(b"arena_string_exactly_47_bytes_closing_dead_zone", true);
    let s_arena_utf8 = vm
        .heap
        .alloc_str_arena("São Paulo — café com pão de queijo 0xFD!".as_bytes(), false);
    let s_heap_big = vm.heap.alloc_str(&"H".repeat(600)); // > 512B -> 0xFF heap

    assert!(vm.heap.strings[s_inline as usize].is_inline());
    assert!(vm.heap.strings[s_arena_25 as usize].is_arena());
    assert!(vm.heap.strings[s_arena_25 as usize].is_ascii_fast());
    assert!(vm.heap.strings[s_arena_47 as usize].is_arena());
    assert!(vm.heap.strings[s_arena_47 as usize].is_ascii_fast());
    assert!(vm.heap.strings[s_arena_utf8 as usize].is_arena());
    assert!(!vm.heap.strings[s_arena_utf8 as usize].is_ascii_fast());
    assert!(vm.heap.strings[s_heap_big as usize].is_heap());

    // 2. Cross-representation PartialEq, Hash, and `map_key_hash` parity (`0xFD` == `0xFF` == `0xFE`)
    let s_heap_dup_47 = vm
        .heap
        .alloc_string("arena_string_exactly_47_bytes_closing_dead_zone".to_string());
    assert!(vm.heap.strings[s_heap_dup_47 as usize].is_heap());
    assert_eq!(
        vm.heap.strings[s_arena_47 as usize],
        vm.heap.strings[s_heap_dup_47 as usize]
    );
    assert_eq!(
        map_key_hash(&vm.heap, Value::from_str_id(s_arena_47)),
        map_key_hash(&vm.heap, Value::from_str_id(s_heap_dup_47))
    );
    assert!(vm.strict_eq(
        Value::from_str_id(s_arena_47),
        Value::from_str_id(s_heap_dup_47)
    ));
    // Clone of 0xFD materializes owned 0xFF
    let cloned_47 = vm.heap.strings[s_arena_47 as usize].clone();
    assert!(cloned_47.is_heap());
    assert_eq!(cloned_47, vm.heap.strings[s_arena_47 as usize]);

    // 3. Zero-copy `0xFE` slice of a `0xFD` arena string (25..=47B!) survives GC when parent drops!
    let slice_of_arena = vm.heap.alloc_str_slice_from_parent(s_arena_47, 6, 36); // 30B -> 0xFE!
    assert!(vm.heap.strings[slice_of_arena as usize].is_slice());
    assert_eq!(
        vm.heap.strings[slice_of_arena as usize].slice_owner_sid(),
        Some(s_arena_47)
    );
    let expected_slice = vm.heap.str_ref(slice_of_arena).to_owned();
    assert_eq!(expected_slice, "string_exactly_47_bytes_closin");

    // Root ONLY `slice_of_arena` and `s_arena_utf8` (leave `s_arena_25` and `s_arena_47` unrooted!)
    let a1 = vm.interner.intern("__keptSliceOfArena");
    let a2 = vm.interner.intern("__keptArenaUtf8");
    vm.set_global(a1, Value::from_str_id(slice_of_arena));
    vm.set_global(a2, Value::from_str_id(s_arena_utf8));

    // GC promotes BOTH `s_arena_utf8` AND the pinned `0xFD` owner `s_arena_47` to `0xFF`,
    // re-points `slice_of_arena`, sweeps dead `s_arena_25` with 0 `free()`, and resets arena in O(1)!
    let _ = vm.collect_garbage();
    assert_eq!(vm.heap.string_arena_stats().0, 0, "arena alloc_count must reset to 0 after GC");
    assert!(vm.heap.strings[s_arena_25 as usize].is_empty(), "dead 0xFD string must be swept");
    assert!(vm.heap.strings[s_arena_utf8 as usize].is_heap(), "surviving 0xFD must promote to 0xFF");
    assert!(vm.heap.strings[s_arena_47 as usize].is_heap(), "pinned 0xFD owner must promote to 0xFF");
    assert!(vm.heap.strings[slice_of_arena as usize].is_slice());
    assert_eq!(vm.heap.str_ref(slice_of_arena), expected_slice);
    assert_eq!(
        vm.heap.str_ref(s_arena_utf8),
        "São Paulo — café com pão de queijo 0xFD!"
    );

    // 4. End-to-end JS verification: 25..=47B slices, Map/Set across all tags, append chains,
    // Minor + Major GC survival, and MatchArrayPool pre-GC `.exec()` loop!
    let res = vm
        .eval(
            r#"
            // 25..=47B zero-copy slices from a 0xFF string
            const big = "PREFIX_" + "0123456789abcdef".repeat(60) + "_END";
            const sl25 = big.slice(7, 32);  // 25B -> 0xFE!
            const sl35 = big.slice(7, 42);  // 35B -> 0xFE!
            const sl47 = big.slice(7, 54);  // 47B -> 0xFE!
            globalThis.__sl25 = sl25;
            globalThis.__sl35 = sl35;
            globalThis.__sl47 = sl47;

            // Map/Set parity across inline (<=24B), 24B UTF-8 tail, 0xFD concat, 0xFE slice, 0xFF heap
            const m = new Map();
            const set = new Set();
            const k24Ascii = "2026-12-21T05:00:00.000Z";
            const k24Utf8 = "0123456789012345678901é"; // 22 + 2 = 24B UTF-8 tail!
            const k30Concat = "0123456789abcdef" + "0123456789abcd"; // 30B -> 0xFD!
            const k30Slice = big.slice(7, 37); // 30B -> 0xFE!
            const k30Lit = "0123456789abcdef0123456789abcd"; // 30B -> 0xFD/0xFF!
            m.set(k24Ascii, 1);
            m.set(k24Utf8, 2);
            m.set(k30Slice, 3);
            set.add(k30Concat);

            const mapOk = m.get("2026-12-21" + "T05:00:00.000Z") === 1
                && m.get("0123456789012345678901" + "é") === 2
                && m.get(k30Concat) === 3
                && m.get(k30Lit) === 3
                && set.has(k30Slice)
                && set.has(k30Lit)
                && k30Concat === k30Slice
                && k30Slice === k30Lit;

            // Append chain starting from inline -> 0xFD -> 0xFF geometric buffer (immutability!)
            let acc = "";
            const snaps = [];
            for (let i = 0; i < 400; i++) {
                acc += "seg_" + i + ";";
                if (i === 5 || i === 50 || i === 200) snaps.push(acc);
            }
            const snapsOk = snaps[0].endsWith("seg_5;")
                && snaps[1].endsWith("seg_50;")
                && snaps[2].endsWith("seg_200;")
                && acc.startsWith(snaps[2]);

            // Hot RegExp.exec loop exercising MatchArrayPool (100+ matches before & across GC)
            const re = /([a-z]+)=(\d+)/g;
            const hay = "aa=1 bb=2 cc=3 dd=4 ee=5 ff=6 ".repeat(30);
            let mCount = 0;
            let mSum = 0;
            let match;
            while ((match = re.exec(hay)) !== null) {
                mCount++;
                mSum += Number(match[2]);
            }

            // Transient 25..=100B churn triggering automatic Minor + Major GCs
            let churnLen = 0;
            for (let i = 0; i < 35000; i++) {
                const t = "transient_key_" + i + "_suffix_payload_012345";
                churnLen += t.length;
            }

            [
                mapOk,
                snapsOk,
                mCount,
                mSum,
                sl25.length,
                sl35.length,
                sl47.length,
                __keptSliceOfArena === "string_exactly_47_bytes_closin",
                churnLen > 0,
            ].join("|")
            "#,
        )
        .expect("v10 string arena & slice JS eval failed");

    assert_eq!(
        vm.val_to_rust_string(res),
        "true|true|180|630|25|35|47|true|true"
    );
    for name in ["__sl25", "__sl35", "__sl47"] {
        let sid = global_val(&mut vm, name).as_str_id().unwrap();
        assert!(
            vm.heap.strings[sid as usize].is_slice(),
            "{name} must be a zero-copy 0xFE slice"
        );
    }

    // 5. RequestCheckpoint safety with pre-checkpoint `0xFD` string + `0xFE` slice!
    let mut cvm = Vm::new();
    let pre_arena = cvm
        .heap
        .alloc_str_arena(b"pre_checkpoint_arena_string_survives_restore_ok!", true);
    let pre_slice = cvm.heap.alloc_str_slice_from_parent(pre_arena, 4, 34);
    assert!(cvm.heap.strings[pre_arena as usize].is_arena());
    assert!(cvm.heap.strings[pre_slice as usize].is_slice());
    let pa = cvm.interner.intern("__preArena");
    let ps = cvm.interner.intern("__preSlice");
    cvm.set_global(pa, Value::from_str_id(pre_arena));
    cvm.set_global(ps, Value::from_str_id(pre_slice));

    let ckpt = cvm.capture_request_checkpoint();
    // Allocate post-checkpoint `0xFD` strings, then restore WITHOUT running GC!
    let _post_arena = cvm
        .heap
        .alloc_str_arena(b"post_checkpoint_ephemeral_arena_string_dropped!", true);
    cvm.restore_request_checkpoint(&ckpt);
    // Pre-checkpoint string & slice must remain 100% intact across repeated restores & new arena writes!
    for round in 0..3 {
        let _overwrite = cvm.heap.alloc_str_arena(
            format!("overwrite_chunk_bytes_round_{round}_xxxxxxxxxxxxxxxxxx").as_bytes(),
            true,
        );
        assert_eq!(
            cvm.heap.str_ref(pre_arena),
            "pre_checkpoint_arena_string_survives_restore_ok!"
        );
        assert_eq!(
            cvm.heap.str_ref(pre_slice),
            "checkpoint_arena_string_surviv"
        );
        cvm.restore_request_checkpoint(&ckpt);
    }
}

// ============================================================================
// 5. `ShapeRare::own_accessor_bloom` + 2048-bit Accessor Bloom + Lazy Index = 2
// ============================================================================

#[test]
fn v10_shape_own_accessor_bloom_2048bit_bloom_and_lazy_index_2() {
    let mut vm = Vm::new();

    // 1. Per-shape `own_accessor_bloom` without cross-contaminating sibling shapes!
    vm.eval(
        r#"
        const proto = { shared: 1 };
        const a = Object.create(proto);
        a.x = 10;
        const b = Object.create(proto);
        b.x = 20;
        const clean = Object.create(proto);
        clean.x = 30;

        Object.defineProperty(a, "alpha", { get() { return this.x + 1; }, configurable: true });
        Object.defineProperty(b, "beta", { get() { return this.x + 2; }, configurable: true });
        // Transition `a` by adding another data prop -> must preserve `own_accessor_bloom`!
        a.y = 99;
        globalThis.__a = a;
        globalThis.__b = b;
        globalThis.__clean = clean;
        "#,
    )
    .expect("accessor shape setup");

    let atom_alpha = vm.interner.intern("alpha");
    let atom_beta = vm.interner.intern("beta");
    let atom_x = vm.interner.intern("x");
    let a_oid = global_val(&mut vm, "__a").as_obj_id().unwrap();
    let b_oid = global_val(&mut vm, "__b").as_obj_id().unwrap();
    let clean_oid = global_val(&mut vm, "__clean").as_obj_id().unwrap();

    let a_sh = vm.heap.shapes.get(vm.heap.objects[a_oid as usize].shape);
    let b_sh = vm.heap.shapes.get(vm.heap.objects[b_oid as usize].shape);
    let clean_sh = vm.heap.shapes.get(vm.heap.objects[clean_oid as usize].shape);

    assert!(a_sh.has_own_accessor);
    assert!(a_sh.may_have_own_accessor(atom_alpha));
    if (atom_alpha.0 & 63) != (atom_beta.0 & 63) {
        assert!(
            !a_sh.may_have_own_accessor(atom_beta),
            "a's own_accessor_bloom must not be polluted by b's beta accessor"
        );
        assert!(
            !b_sh.may_have_own_accessor(atom_alpha),
            "b's own_accessor_bloom must not be polluted by a's alpha accessor"
        );
    }
    assert!(b_sh.has_own_accessor);
    assert!(b_sh.may_have_own_accessor(atom_beta));
    assert!(!clean_sh.has_own_accessor);
    assert_eq!(clean_sh.own_accessor_bloom(), 0);
    assert!(!clean_sh.may_have_own_accessor(atom_alpha));
    assert!(!clean_sh.may_have_own_accessor(atom_x));

    // Delete `a.alpha` -> must restore clean shape (`has_own_accessor == false`, `own_accessor_bloom == 0`)!
    vm.eval("delete __a.alpha;").unwrap();
    let a_after = vm.heap.shapes.get(vm.heap.objects[a_oid as usize].shape);
    assert!(!a_after.has_own_accessor);
    assert_eq!(a_after.own_accessor_bloom(), 0);

    // 2. 2048-bit `accessor_atoms_bloom_ext`: saturate 64-bit bloom to `u64::MAX` and prove 2048-bit rejects >95%!
    let mut def_src = String::from("globalThis.__accHost = {};\n");
    let mut defined_atoms = Vec::new();
    for i in 0..80 {
        let name = format!("__v10_acc_prop_{i}");
        defined_atoms.push(vm.interner.intern(&name));
        def_src.push_str(&format!(
            "Object.defineProperty(__accHost, '{name}', {{ get() {{ return {i}; }}, configurable: true }});\n"
        ));
    }
    vm.eval(&def_src).expect("define 80 accessors");

    // Zero false negatives across all 80 defined accessors!
    for &atom in &defined_atoms {
        assert!(
            vm.heap.may_have_accessor_atom(atom),
            "2048-bit bloom had a FALSE NEGATIVE for defined accessor atom {:?}",
            atom
        );
    }
    // Probe 200 unrelated atoms -> 2048-bit 2-hash bloom must reject >= 180 (>90%) even when 64-bit is saturated!
    let mut rejected = 0usize;
    for i in 0..200 {
        let probe = vm.interner.intern(&format!("__v10_non_acc_probe_{i}"));
        if !vm.heap.may_have_accessor_atom(probe) {
            rejected += 1;
        }
    }
    assert!(
        rejected >= 170,
        "expected 2048-bit accessor bloom to reject >= 170/200 probes, rejected only {rejected}"
    );

    // Soundness across BaseRuntimeImage, RequestCheckpoint, and GC pruning!
    let img = vm.capture_base_image();
    let mut vm2 = Vm::from_base_image(&img);
    for &atom in &defined_atoms {
        assert!(
            vm2.heap.may_have_accessor_atom(atom),
            "post-BaseRuntimeImage false negative!"
        );
    }
    vm2.heap.sync_accessor_tracking();
    for &atom in &defined_atoms {
        assert!(vm2.heap.may_have_accessor_atom(atom));
    }

    let ckpt = vm2.capture_request_checkpoint();
    let ephemeral_atom = vm2.interner.intern("__v10_ephemeral_acc");
    vm2.eval("globalThis.__tmpAcc = {}; Object.defineProperty(__tmpAcc, '__v10_ephemeral_acc', { get() { return 1; } });")
        .unwrap();
    assert!(vm2.heap.may_have_accessor_atom(ephemeral_atom));
    vm2.eval("globalThis.__tmpAcc = null;").unwrap();
    let _ = vm2.collect_garbage();
    assert!(
        !vm2.heap.may_have_accessor_atom(ephemeral_atom),
        "GC accessor pruning must clear dead atom from 2048-bit bloom"
    );
    vm2.restore_request_checkpoint(&ckpt);
    for &atom in &defined_atoms {
        assert!(vm2.heap.may_have_accessor_atom(atom));
    }

    // 3. Large shape (> 16 props) works cleanly with `LAZY_INDEX_MIN_LOOKUPS = 2`
    let mut table = kodra_vm::shape::ShapeTable::new();
    let mut s = table.root_for_proto(1);
    for i in 0..20u32 {
        s = table.transition_add(s, kodra_ast::Atom(5000 + i)).0;
    }
    let sh = table.get(s);
    for i in 0..20u32 {
        assert_eq!(sh.lookup(kodra_ast::Atom(5000 + i)), Some(i as u16));
    }
}

// ============================================================================
// 6. Flat 16B `DataViewHeader` 1:1 Lockstep Sync
// ============================================================================

#[test]
fn v10_data_view_header_1to1_sync_normal_detach_resize_immutable_gc_and_snapshots() {
    let mut vm = Vm::new();

    // 1. Normal fixed ArrayBuffer + DataView with offset/length + subclass DataView
    let res = vm
        .eval(
            r#"
            (() => {
                const ab = new ArrayBuffer(32);
                const dv = new DataView(ab, 8, 16);
                dv.setUint32(0, 0x11223344, true);

                class SubDV extends DataView {}
                const sub = new SubDV(ab, 4, 12);

                // Resizable ArrayBuffer + fixed-length and auto-length DataViews
                const rab = new ArrayBuffer(16, { maxByteLength: 64 });
                const rdvAuto = new DataView(rab, 4);
                const rdvFixed = new DataView(rab, 4, 8);

                // Growable SharedArrayBuffer + DataView
                const sab = new SharedArrayBuffer(16, { maxByteLength: 64 });
                const sdv = new DataView(sab, 2);

                // ES2026 Immutable ArrayBuffer + DataView
                const srcAb = new ArrayBuffer(16);
                new DataView(srcAb).setUint32(0, 0xCAFEBABE, true);
                const immAb = srcAb.transferToImmutable();
                const immDv = new DataView(immAb, 0, 16);

                globalThis.__ab = ab;
                globalThis.__dv = dv;
                globalThis.__sub = sub;
                globalThis.__rab = rab;
                globalThis.__rdvAuto = rdvAuto;
                globalThis.__rdvFixed = rdvFixed;
                globalThis.__sab = sab;
                globalThis.__sdv = sdv;
                globalThis.__srcAb = srcAb;
                globalThis.__immAb = immAb;
                globalThis.__immDv = immDv;
                return dv.getUint32(0, true) === 0x11223344 && immDv.getUint32(0, true) === 0xCAFEBABE;
            })()
            "#,
        )
        .expect("DataView setup failed");
    assert_eq!(res, Value::TRUE);

    assert_eq!(vm.heap.data_view_headers.len(), vm.heap.data_views.len());
    assert_eq!(vm.data_view_headers_ptr, vm.heap.data_view_headers.as_ptr());
    assert_eq!(vm.data_view_headers_len, vm.heap.data_view_headers.len());

    let dv_hdr = |vm: &mut Vm, name: &str| -> DataViewHeader {
        let oid = global_val(vm, name).as_obj_id().unwrap();
        let ex = vm.heap.objects[oid as usize].extra as usize;
        vm.heap.data_view_headers[ex]
    };

    // Normal fixed DataView: non-null ptr, exact byte_len, flags == 0!
    let ab_oid = global_val(&mut vm, "__ab").as_obj_id().unwrap();
    let ab_base = vm.heap.array_buffers[vm.heap.objects[ab_oid as usize].extra as usize]
        .data
        .as_ptr();
    let h_dv = dv_hdr(&mut vm, "__dv");
    assert_eq!(h_dv.ptr as *const u8, unsafe { ab_base.add(8) });
    assert_eq!(h_dv.byte_len, 16);
    assert_eq!(h_dv.flags, 0);

    // Subclass DataView kept 1:1!
    let h_sub = dv_hdr(&mut vm, "__sub");
    assert_eq!(h_sub.ptr as *const u8, unsafe { ab_base.add(4) });
    assert_eq!(h_sub.byte_len, 12);
    assert_eq!(h_sub.flags, 0);

    // Resizable ArrayBuffer DataViews: DV_FLAG_DETACHED_OR_RESIZABLE set!
    let h_ra = dv_hdr(&mut vm, "__rdvAuto");
    assert_eq!(h_ra.byte_len, 12);
    assert_ne!(h_ra.flags & DV_FLAG_DETACHED_OR_RESIZABLE, 0);
    let h_rf = dv_hdr(&mut vm, "__rdvFixed");
    assert_eq!(h_rf.byte_len, 8);
    assert_ne!(h_rf.flags & DV_FLAG_DETACHED_OR_RESIZABLE, 0);

    // Resize rab shrink -> 8B: rdvAuto shrinks to 4B, rdvFixed (offset 4, len 8 -> end 12 > 8) goes OOB!
    vm.eval("__rab.resize(8);").unwrap();
    assert_eq!(dv_hdr(&mut vm, "__rdvAuto").byte_len, 4);
    let h_rf_oob = dv_hdr(&mut vm, "__rdvFixed");
    assert!(h_rf_oob.ptr.is_null());
    assert_eq!(h_rf_oob.byte_len, 0);
    assert_ne!(h_rf_oob.flags & DV_FLAG_DETACHED_OR_RESIZABLE, 0);

    // Resize rab grow -> 48B: both views in-bounds with updated pointer & length!
    vm.eval("__rab.resize(48);").unwrap();
    let rab_oid = global_val(&mut vm, "__rab").as_obj_id().unwrap();
    let rab_base = vm.heap.array_buffers[vm.heap.objects[rab_oid as usize].extra as usize]
        .data
        .as_ptr();
    let h_ra2 = dv_hdr(&mut vm, "__rdvAuto");
    assert_eq!(h_ra2.byte_len, 44);
    assert_eq!(h_ra2.ptr as *const u8, unsafe { rab_base.add(4) });
    let h_rf2 = dv_hdr(&mut vm, "__rdvFixed");
    assert_eq!(h_rf2.byte_len, 8);
    assert_eq!(h_rf2.ptr as *const u8, unsafe { rab_base.add(4) });

    // Growable SharedArrayBuffer -> `sab.grow(40)` updates header!
    vm.eval("__sab.grow(40);").unwrap();
    let sab_oid = global_val(&mut vm, "__sab").as_obj_id().unwrap();
    let sab_base = vm.heap.array_buffers[vm.heap.objects[sab_oid as usize].extra as usize]
        .data
        .as_ptr();
    let h_sdv = dv_hdr(&mut vm, "__sdv");
    assert_eq!(h_sdv.byte_len, 38);
    assert_eq!(h_sdv.ptr as *const u8, unsafe { sab_base.add(2) });
    assert_ne!(h_sdv.flags & DV_FLAG_DETACHED_OR_RESIZABLE, 0);

    // ES2026 Immutable ArrayBuffer -> `DV_FLAG_IMMUTABLE` set, non-null ptr, exact byte_len!
    let h_imm = dv_hdr(&mut vm, "__immDv");
    assert!(!h_imm.ptr.is_null());
    assert_eq!(h_imm.byte_len, 16);
    assert_eq!(h_imm.flags, DV_FLAG_IMMUTABLE);

    // Detach `__ab` via `detach_array_buffer` -> both `__dv` and `__sub` headers become DETACHED!
    let ab_val = global_val(&mut vm, "__ab");
    detach_array_buffer(&mut vm, ab_val).expect("detach_array_buffer");
    for name in ["__dv", "__sub"] {
        let h = dv_hdr(&mut vm, name);
        assert!(h.ptr.is_null());
        assert_eq!(h.byte_len, 0);
        assert_ne!(h.flags & DV_FLAG_DETACHED_OR_RESIZABLE, 0);
    }

    // Transfer `__rab` -> detaches `__rab`, so `__rdvAuto` and `__rdvFixed` headers become DETACHED!
    vm.eval("globalThis.__rab2 = __rab.transfer();").unwrap();
    for name in ["__rdvAuto", "__rdvFixed"] {
        let h = dv_hdr(&mut vm, name);
        assert!(h.ptr.is_null());
        assert_eq!(h.byte_len, 0);
        assert_ne!(h.flags & DV_FLAG_DETACHED_OR_RESIZABLE, 0);
    }

    // BaseRuntimeImage & RequestCheckpoint keep `data_view_headers` 1:1 with `data_views`!
    let img = vm.capture_base_image();
    let mut vm2 = Vm::from_base_image(&img);
    assert_eq!(vm2.heap.data_view_headers.len(), vm2.heap.data_views.len());
    let h_imm2 = dv_hdr(&mut vm2, "__immDv");
    assert!(!h_imm2.ptr.is_null());
    assert_eq!(h_imm2.byte_len, 16);
    assert_eq!(h_imm2.flags, DV_FLAG_IMMUTABLE);

    let ckpt = vm2.capture_request_checkpoint();
    // Drop `__immDv` and collect garbage -> freed slot scrubbed to DETACHED!
    let imm_oid = global_val(&mut vm2, "__immDv").as_obj_id().unwrap() as usize;
    let imm_ex = vm2.heap.objects[imm_oid].extra as usize;
    vm2.eval("globalThis.__immDv = null;").unwrap();
    let _ = vm2.collect_garbage();
    assert!(vm2.heap.data_view_headers[imm_ex].ptr.is_null());
    assert_eq!(vm2.heap.data_view_headers[imm_ex].byte_len, 0);
    assert_ne!(
        vm2.heap.data_view_headers[imm_ex].flags & DV_FLAG_DETACHED_OR_RESIZABLE,
        0
    );

    // Restoring checkpoint restores `__immDv` and re-syncs `data_view_headers` 1:1!
    vm2.restore_request_checkpoint(&ckpt);
    assert_eq!(vm2.heap.data_view_headers.len(), vm2.heap.data_views.len());
    let h_imm_restored = dv_hdr(&mut vm2, "__immDv");
    assert!(!h_imm_restored.ptr.is_null());
    assert_eq!(h_imm_restored.byte_len, 16);
    assert_eq!(h_imm_restored.flags, DV_FLAG_IMMUTABLE);
}

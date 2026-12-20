//! Onda D1 Verification Suite:
//! 1. Flat 16-byte `TypedArrayHeader` table (creation, offset/subarray, detach, transfer,
//!    structuredClone transfer, resizable AB, immutable AB, subclassing, GC, checkpoint, BaseRuntimeImage).
//! 2. Copy-on-Write shared empty array (`EMPTY_ARRAY_HEADER_ID == 0`): 100k `[]` = 0 `heap.arrays` growth,
//!    lazy materialization on every mutating path, iterator consistency, GC & checkpoint safety.
//! 3. `Shape` 3-bit data property attributes: 0 `STORE_PMETA` allocations for `Object.defineProperty`,
//!    0 `FLAG_HAS_OWN_META` for `{ writable: true, enumerable: false, configurable: true }` (Zod `_zod`),
//!    100% ECMA-262 fidelity across `Object.keys/values/entries`, `for..in`, `JSON.stringify`,
//!    `Object.assign`, `{...o}`, `structuredClone`, `Reflect.*`, strict/sloppy `SetProp`, and `delete`.
//! 4. Direct `DataView` C-ABI fast paths (`get/set` `Uint32`/`Uint16`/`Int32`/`Float64`, LE + BE + OOB + detached + immutable).
//! 5. OSR -> `jit_entries` auto-install hook (`JitBackend::take_last_osr_entry`) + struct layout invariants.

use kodra_vm::jit_fastpaths::{
    jit_dv_get_float64_fast, jit_dv_get_int32_fast, jit_dv_get_uint16_fast, jit_dv_get_uint32_fast,
    jit_dv_set_float64_fast, jit_dv_set_int32_fast, jit_dv_set_uint16_fast, jit_dv_set_uint32_fast,
    jit_new_array_fast,
};
use kodra_vm::{
    ArrayHeader, EvalSource, JitBackend, JitCmp2Fn, JitFn, JitFn1, JitOsrFn, JsObject, ObjKind,
    Shape, TypedArrayHeader, TypedArrayKind, Value, Vm, EMPTY_ARRAY_HEADER_ID, FLAG_HAS_OWN_META,
    JIT_TIER_OPT, TA_FLAG_DETACHED_OR_RESIZABLE, TA_FLAG_IMMUTABLE, VM_ARRAY_SHAPE_ID_OFF,
    VM_TYPED_ARRAY_HEADERS_LEN_OFF, VM_TYPED_ARRAY_HEADERS_PTR_OFF,
};
use std::sync::atomic::{AtomicUsize, Ordering};

fn eval_str(vm: &mut Vm, src: &str) -> String {
    let val = vm
        .eval_with_source(EvalSource::js("onda_d1.js", src))
        .unwrap_or_else(|e| panic!("eval failed: {}", e.message));
    if let Some(sid) = val.as_str_id() {
        vm.heap.str_ref(sid).to_owned()
    } else if let Some(i) = val.as_int() {
        i.to_string()
    } else if let Some(b) = val.as_bool() {
        b.to_string()
    } else if let Some(f) = val.as_number() {
        f.to_string()
    } else if val.is_undefined() {
        "undefined".to_owned()
    } else if val.is_null() {
        "null".to_owned()
    } else {
        format!("{val:?}")
    }
}

fn pmeta_live_count(vm: &Vm) -> usize {
    let Some(atom) = vm.interner.lookup("\x01store:pmeta") else {
        return 0;
    };
    let Some(oid) = vm.get_global(atom).and_then(Value::as_obj_id) else {
        return 0;
    };
    let obj = vm.heap.objects[oid as usize];
    if obj.kind == ObjKind::Map {
        vm.heap.maps[obj.extra as usize].live_count
    } else {
        0
    }
}

// ============================================================================
// 0. Layout & Offset Invariants
// ============================================================================

#[test]
fn onda_d1_layout_invariants() {
    assert_eq!(std::mem::size_of::<JsObject>(), 64);
    assert_eq!(std::mem::size_of::<ArrayHeader>(), 16);
    assert_eq!(std::mem::size_of::<TypedArrayHeader>(), 16);
    assert_eq!(std::mem::size_of::<kodra_vm::heap::JsStr>(), 24);
    assert!(std::mem::size_of::<Shape>() <= 96);

    // Pinned fast header offsets 0..=72 must stay 100% unchanged!
    assert_eq!(std::mem::offset_of!(Vm, objects_ptr), 0);
    assert_eq!(std::mem::offset_of!(Vm, objects_len), 8);
    assert_eq!(std::mem::offset_of!(Vm, pending_exception_bits), 16);
    assert_eq!(std::mem::offset_of!(Vm, global_slots_ptr), 24);
    assert_eq!(std::mem::offset_of!(Vm, array_headers_ptr), 32);
    assert_eq!(std::mem::offset_of!(Vm, global_slots_len), 40);
    assert_eq!(std::mem::offset_of!(Vm, overflow_headers_ptr), 48);
    assert_eq!(std::mem::offset_of!(Vm, proto_epoch), 56);
    assert_eq!(std::mem::offset_of!(Vm, jit_entries_ptr), 64);
    assert_eq!(std::mem::offset_of!(Vm, jit_entries_len), 72);

    // New Onda D fields MUST live strictly after offset 72
    assert!(VM_TYPED_ARRAY_HEADERS_PTR_OFF > 72);
    assert!(VM_TYPED_ARRAY_HEADERS_LEN_OFF > 72);
    assert!(VM_ARRAY_SHAPE_ID_OFF > 72);
}

// ============================================================================
// 1. Flat 16-byte TypedArrayHeader Table
// ============================================================================

#[test]
fn onda_d1_typed_array_header_sync_lifecycle() {
    let mut vm = Vm::new();
    vm.jit_enabled = false;

    // 1. Fixed buffer + offset view + subclassing
    vm.eval_with_source(EvalSource::js(
        "ta_setup.js",
        r#"
        const ab = new ArrayBuffer(32);
        const u32 = new Uint32Array(ab, 8, 4);
        u32[0] = 0x11223344;
        u32[3] = 0xAABBCCDD;
        const f64 = new Float64Array(ab);
        class SubI16 extends Int16Array {}
        const sub = new SubI16(ab, 4, 6);
        globalThis.__u32 = u32;
        globalThis.__f64 = f64;
        globalThis.__sub = sub;
        globalThis.__ab = ab;
        "#,
    ))
    .unwrap();
    vm.sync_jit_ptrs();

    assert_eq!(vm.heap.typed_arrays.len(), vm.heap.typed_array_headers.len());
    assert_eq!(vm.typed_array_headers_ptr, vm.heap.typed_array_headers.as_ptr());
    assert_eq!(vm.typed_array_headers_len, vm.heap.typed_array_headers.len());

    let get_hdr = |vm: &Vm, name: &str| -> TypedArrayHeader {
        let a = vm.interner.lookup(name).unwrap();
        let oid = vm.get_global(a).unwrap().as_obj_id().unwrap();
        let obj = vm.heap.objects[oid as usize];
        assert_eq!(obj.kind, ObjKind::TypedArray);
        vm.heap.typed_array_headers[obj.extra as usize]
    };

    let h_u32 = get_hdr(&vm, "__u32");
    assert_eq!(h_u32.len, 4);
    assert_eq!(h_u32.kind_flags, TypedArrayKind::Uint32 as u32);
    assert!(!h_u32.ptr.is_null());
    let first_u32 = unsafe { (h_u32.ptr as *const u32).read_unaligned() };
    assert_eq!(first_u32, 0x1122_3344);
    let last_u32 = unsafe { (h_u32.ptr as *const u32).add(3).read_unaligned() };
    assert_eq!(last_u32, 0xAABB_CCDD);

    let h_f64 = get_hdr(&vm, "__f64");
    assert_eq!(h_f64.len, 4);
    assert_eq!(h_f64.kind_flags, TypedArrayKind::Float64 as u32);

    let h_sub = get_hdr(&vm, "__sub");
    assert_eq!(h_sub.len, 6);
    assert_eq!(h_sub.kind_flags, TypedArrayKind::Int16 as u32);

    // 2. Transfer detaches original buffer -> ALL views on `__ab` immediately flip to DETACHED!
    vm.eval_with_source(EvalSource::js(
        "ta_transfer.js",
        r#"
        const ab2 = __ab.transfer();
        globalThis.__ab2 = ab2;
        globalThis.__u32_after = new Uint32Array(ab2, 8, 4);
        "#,
    ))
    .unwrap();
    let h_u32_det = get_hdr(&vm, "__u32");
    assert!(h_u32_det.ptr.is_null());
    assert_eq!(h_u32_det.len, 0);
    assert_ne!(h_u32_det.kind_flags & TA_FLAG_DETACHED_OR_RESIZABLE, 0);
    let h_sub_det = get_hdr(&vm, "__sub");
    assert!(h_sub_det.ptr.is_null());
    assert_eq!(h_sub_det.len, 0);
    assert_ne!(h_sub_det.kind_flags & TA_FLAG_DETACHED_OR_RESIZABLE, 0);

    let h_u32_new = get_hdr(&vm, "__u32_after");
    assert_eq!(h_u32_new.len, 4);
    assert_eq!(h_u32_new.kind_flags, TypedArrayKind::Uint32 as u32);
    assert_eq!(unsafe { (h_u32_new.ptr as *const u32).read_unaligned() }, 0x1122_3344);

    // 3. Immutable ArrayBuffer (`transferToImmutable`): sets TA_FLAG_IMMUTABLE, keeps ptr/len valid for reads!
    vm.eval_with_source(EvalSource::js(
        "ta_immutable.js",
        r#"
        const immAb = __ab2.transferToImmutable();
        globalThis.__immView = new Uint32Array(immAb, 8, 4);
        "#,
    ))
    .unwrap();
    let h_prev_det = get_hdr(&vm, "__u32_after");
    assert!(h_prev_det.ptr.is_null());
    assert_ne!(h_prev_det.kind_flags & TA_FLAG_DETACHED_OR_RESIZABLE, 0);

    let h_imm = get_hdr(&vm, "__immView");
    assert_eq!(h_imm.len, 4);
    assert_eq!(h_imm.kind_flags, (TypedArrayKind::Uint32 as u32) | TA_FLAG_IMMUTABLE);
    assert_eq!(h_imm.kind_flags & TA_FLAG_DETACHED_OR_RESIZABLE, 0);
    assert!(!h_imm.ptr.is_null());
    assert_eq!(unsafe { (h_imm.ptr as *const u32).read_unaligned() }, 0x1122_3344);

    // 4. Resizable ArrayBuffer + OOB + grow back in bounds
    vm.eval_with_source(EvalSource::js(
        "ta_resize.js",
        r#"
        const rab = new ArrayBuffer(16, { maxByteLength: 64 });
        globalThis.__rab = rab;
        globalThis.__rAuto = new Int32Array(rab, 4); // auto-length: 3 elems
        globalThis.__rFixed = new Int32Array(rab, 8, 2); // fixed 2 elems
        "#,
    ))
    .unwrap();
    let h_auto = get_hdr(&vm, "__rAuto");
    assert_eq!(h_auto.len, 3);
    assert_ne!(h_auto.kind_flags & TA_FLAG_DETACHED_OR_RESIZABLE, 0);
    let h_fixed = get_hdr(&vm, "__rFixed");
    assert_eq!(h_fixed.len, 2);
    assert_ne!(h_fixed.kind_flags & TA_FLAG_DETACHED_OR_RESIZABLE, 0);

    // Shrink rab to 8 bytes -> __rAuto has 1 elem, __rFixed (offset 8, len 8) goes OOB!
    vm.eval_with_source(EvalSource::js("ta_shrink.js", "__rab.resize(8);"))
        .unwrap();
    assert_eq!(get_hdr(&vm, "__rAuto").len, 1);
    let h_fixed_oob = get_hdr(&vm, "__rFixed");
    assert!(h_fixed_oob.ptr.is_null());
    assert_eq!(h_fixed_oob.len, 0);

    // Grow rab to 32 bytes -> __rAuto has 7 elems, __rFixed back in bounds with 2 elems!
    vm.eval_with_source(EvalSource::js("ta_grow.js", "__rab.resize(32); __rFixed[1] = 777;"))
        .unwrap();
    assert_eq!(get_hdr(&vm, "__rAuto").len, 7);
    let h_fixed_ok = get_hdr(&vm, "__rFixed");
    assert_eq!(h_fixed_ok.len, 2);
    assert!(!h_fixed_ok.ptr.is_null());
    assert_eq!(unsafe { (h_fixed_ok.ptr as *const i32).add(1).read_unaligned() }, 777);

    // 5. structuredClone with transfer detaches original buffer's TypedArrayHeader
    vm.eval_with_source(EvalSource::js(
        "ta_sc.js",
        r#"
        const scAb = new ArrayBuffer(16);
        globalThis.__scTa = new Uint8Array(scAb);
        __scTa[0] = 99;
        structuredClone(scAb, { transfer: [scAb] });
        "#,
    ))
    .unwrap();
    let h_sc = get_hdr(&vm, "__scTa");
    assert!(h_sc.ptr.is_null());
    assert_eq!(h_sc.len, 0);
    assert_ne!(h_sc.kind_flags & TA_FLAG_DETACHED_OR_RESIZABLE, 0);

    // 6. RequestCheckpoint + BaseRuntimeImage keep pointers valid on new backing buffers
    let ckpt = vm.capture_request_checkpoint();
    let orig_ptr = get_hdr(&vm, "__immView").ptr;
    vm.eval_with_source(EvalSource::js(
        "ta_post_ckpt.js",
        "const tmp = new Uint8Array(128); tmp[0] = 5;",
    ))
    .unwrap();
    vm.restore_request_checkpoint(&ckpt);
    let restored_hdr = get_hdr(&vm, "__immView");
    assert_eq!(restored_hdr.len, 4);
    assert_eq!(unsafe { (restored_hdr.ptr as *const u32).read_unaligned() }, 0x1122_3344);
    let _ = orig_ptr;

    let img = vm.capture_base_image();
    let vm2 = Vm::from_base_image(&img);
    let img_hdr = get_hdr(&vm2, "__immView");
    assert_eq!(img_hdr.len, 4);
    assert_ne!(img_hdr.ptr, restored_hdr.ptr, "cloned VM must point into its own ArrayBuffer");
    assert_eq!(unsafe { (img_hdr.ptr as *const u32).read_unaligned() }, 0x1122_3344);
}

// ============================================================================
// 2. Copy-on-Write Shared Empty Array (`EMPTY_ARRAY_HEADER_ID == 0`)
// ============================================================================

#[test]
fn onda_d1_cow_empty_array_zero_vec_alloc_and_mutation_safety() {
    let mut vm = Vm::new();
    vm.jit_enabled = false;

    // Invariant right after Vm::new()
    assert!(vm.heap.arrays[EMPTY_ARRAY_HEADER_ID as usize].is_empty());
    assert_eq!(vm.heap.array_headers[EMPTY_ARRAY_HEADER_ID as usize].len, 0);
    assert_eq!(vm.array_shape_id, vm.heap.array_root_shape);

    // Creating 100,000 `[]` allocates ZERO `heap.arrays` slots!
    let arrays_before = vm.heap.arrays.len();
    let free_before = vm.heap.free_arrays.len();
    let out = eval_str(
        &mut vm,
        r#"
        let total = 0;
        let last = null;
        for (let i = 0; i < 100000; i++) {
            const a = [];
            total += a.length;
            last = a;
        }
        globalThis.__empty = last;
        String(total);
        "#,
    );
    assert_eq!(out, "0");
    assert_eq!(
        vm.heap.arrays.len(),
        arrays_before,
        "100k `[]` must allocate 0 new heap.arrays entries!"
    );
    assert_eq!(vm.heap.free_arrays.len(), free_before);
    assert!(vm.heap.arrays[0].is_empty());
    assert_eq!(vm.heap.array_headers[0].len, 0);

    let empty_atom = vm.interner.lookup("__empty").unwrap();
    let empty_oid = vm.get_global(empty_atom).unwrap().as_obj_id().unwrap();
    assert_eq!(vm.heap.objects[empty_oid as usize].extra, EMPTY_ARRAY_HEADER_ID);

    // Also verify `jit_new_array_fast(vm, null, 0)` returns EMPTY_ARRAY_HEADER_ID!
    let fast_bits = jit_new_array_fast(&mut vm as *mut Vm, std::ptr::null(), 0);
    let fast_oid = Value::from_bits(fast_bits).as_obj_id().unwrap();
    assert_eq!(vm.heap.objects[fast_oid as usize].extra, EMPTY_ARRAY_HEADER_ID);
    assert_eq!(vm.heap.arrays.len(), arrays_before);

    // Every mutating operation on CoW `[]` materializes cleanly while `arrays[0]` stays permanently empty!
    let mut_out = eval_str(
        &mut vm,
        r#"
        const a1 = []; a1.push(10, 20);
        const a2 = []; a2[0] = 7; a2[3] = 9;
        const a3 = []; a3.unshift("x", "y");
        const a4 = []; a4.splice(0, 0, 1, 2, 3);
        const a5 = []; a5.length = 4;
        const a6 = []; a6.length = 5000000; // sparse length on CoW empty!
        const a7 = []; Object.defineProperty(a7, "0", { value: 42, writable: true, enumerable: true, configurable: true });
        const a8 = []; const it = a8[Symbol.iterator](); a8.push(99); const firstIt = it.next().value;
        const a9 = [...[], 5, ...[6]];
        // Non-mutating operations on CoW `[]`
        const e1 = [];
        const nonMut = [e1.pop(), e1.shift(), e1.reverse().length, e1.sort().length, e1.fill(1).length, e1.copyWithin(0, 0).length, e1.splice(0, 0).length];
        const freshEmpty = [];
        JSON.stringify([
            a1, a2.length, a2[0], a2[3], a3, a4, a5.length, a6.length, a7[0], firstIt, a9,
            nonMut, freshEmpty.length, __empty.length
        ]);
        "#,
    );
    assert_eq!(
        mut_out,
        r#"[[10,20],4,7,9,["x","y"],[1,2,3],4,5000000,42,99,[5,6],[null,null,0,0,0,0,0],0,0]"#
    );
    assert!(
        vm.heap.arrays[EMPTY_ARRAY_HEADER_ID as usize].is_empty(),
        "arrays[0] must remain permanently empty after all mutations!"
    );
    assert_eq!(vm.heap.array_headers[EMPTY_ARRAY_HEADER_ID as usize].len, 0);
    assert!(
        !vm.heap.array_sparse_lengths.contains_key(&EMPTY_ARRAY_HEADER_ID),
        "EMPTY_ARRAY_HEADER_ID=0 must never appear in array_sparse_lengths!"
    );

    // Forced GC + RequestCheckpoint safety with CoW empty arrays
    let ckpt = vm.capture_request_checkpoint();
    vm.collect_garbage();
    assert!(!vm.heap.free_arrays.contains(&EMPTY_ARRAY_HEADER_ID));
    assert!(vm.heap.arrays[0].is_empty());
    // Mutating an old-generation empty array (`__empty`, survived GC with `extra == 0`)!
    let old_mut = eval_str(&mut vm, "__empty.push(123); __empty[0]");
    assert_eq!(old_mut, "123");
    assert!(vm.heap.arrays[0].is_empty());
    vm.collect_garbage();
    assert_eq!(eval_str(&mut vm, "__empty[0]"), "123");

    vm.restore_request_checkpoint(&ckpt);
    assert!(vm.heap.arrays[0].is_empty());
    assert_eq!(eval_str(&mut vm, "__empty.length"), "0");
}

// ============================================================================
// 3. Shape 3-Bit Data Property Attributes (Zero STORE_PMETA for Zod `_zod`)
// ============================================================================

#[test]
fn onda_d1_shape_3bit_data_attrs_zero_pmeta_and_ecma262_parity() {
    let mut vm = Vm::new();
    vm.jit_enabled = false;

    let pmeta_before = pmeta_live_count(&vm);

    // Define 1,000 Zod-like objects with `{ value, enumerable: false, writable: true, configurable: true }`
    let res = eval_str(
        &mut vm,
        r#"
        const objs = [];
        for (let i = 0; i < 1000; i++) {
            const o = { a: i, b: i + 1 };
            Object.defineProperty(o, "_zod", {
                value: i * 10,
                enumerable: false,
                writable: true,
                configurable: true,
            });
            objs.push(o);
        }
        globalThis.__zodObj = objs[42];

        // Mutate writable non-enumerable property -> must succeed AND stay non-enumerable
        objs[0]._zod = 777;
        const forInKeys = [];
        for (const k in objs[0]) forInKeys.push(k);

        const spread = { ...objs[0] };
        const assigned = Object.assign({}, objs[0]);
        const cloned = structuredClone(objs[0]);
        const desc = Object.getOwnPropertyDescriptor(objs[0], "_zod");
        const rdesc = Reflect.getOwnPropertyDescriptor(objs[0], "_zod");

        JSON.stringify({
            val0: objs[0]._zod,
            val42: objs[42]._zod,
            keys: Object.keys(objs[0]),
            values: Object.values(objs[0]),
            entries: Object.entries(objs[0]),
            forIn: forInKeys,
            json: JSON.stringify(objs[0]),
            spreadHasZod: "_zod" in spread,
            spreadKeys: Object.keys(spread),
            assignHasZod: "_zod" in assigned,
            clonedHasZod: "_zod" in cloned,
            ownNames: Object.getOwnPropertyNames(objs[0]),
            reflectKeys: Reflect.ownKeys(objs[0]),
            propEnumA: objs[0].propertyIsEnumerable("a"),
            propEnumZod: objs[0].propertyIsEnumerable("_zod"),
            desc,
            rdesc,
        });
        "#,
    );

    assert_eq!(
        res,
        r#"{"val0":777,"val42":420,"keys":["a","b"],"values":[0,1],"entries":[["a",0],["b",1]],"forIn":["a","b"],"json":"{\"a\":0,\"b\":1}","spreadHasZod":false,"spreadKeys":["a","b"],"assignHasZod":false,"clonedHasZod":false,"ownNames":["a","b","_zod"],"reflectKeys":["a","b","_zod"],"propEnumA":true,"propEnumZod":false,"desc":{"value":777,"writable":true,"enumerable":false,"configurable":true},"rdesc":{"value":777,"writable":true,"enumerable":false,"configurable":true}}"#
    );

    // ZERO STORE_PMETA entries added across all 1,000 objects!
    assert_eq!(
        pmeta_live_count(&vm),
        pmeta_before,
        "Object.defineProperty for plain data props must allocate 0 STORE_PMETA entries!"
    );

    // FLAG_HAS_OWN_META must be CLEARED on `{ writable: true, enumerable: false, configurable: true }`!
    let zod_atom = vm.interner.lookup("__zodObj").unwrap();
    let zod_oid = vm.get_global(zod_atom).unwrap().as_obj_id().unwrap();
    let zod_obj = vm.heap.objects[zod_oid as usize];
    assert_eq!(
        zod_obj.flags & FLAG_HAS_OWN_META,
        0,
        "FLAG_HAS_OWN_META must stay 0 for writable+configurable non-enumerable prop!"
    );
    let zod_shape = vm.heap.shapes.get(zod_obj.shape);
    assert!(zod_shape.has_non_default_attrs());
    assert!(zod_shape.has_non_enumerable());
    assert!(!zod_shape.has_non_writable());
    assert!(!zod_shape.has_non_configurable());

    // Non-writable & non-configurable properties: ALSO 0 STORE_PMETA, strict/sloppy enforcement!
    let pmeta_before_nw = pmeta_live_count(&vm);
    vm.eval_with_source(EvalSource::js(
        "nw_define.js",
        r#"
        const o = { a: 1 };
        Object.defineProperty(o, "ro", { value: 10, writable: false, enumerable: true, configurable: true });
        Object.defineProperty(o, "locked", { value: 5, writable: true, enumerable: false, configurable: false });
        globalThis.__nwObj = o;
        "#,
    ))
    .unwrap();
    assert_eq!(
        pmeta_live_count(&vm),
        pmeta_before_nw,
        "non-writable / non-configurable plain data props must also allocate 0 STORE_PMETA entries!"
    );

    let nw_res = eval_str(
        &mut vm,
        r#"
        const o = globalThis.__nwObj;

        // Sloppy write to non-writable ignores silently
        o.ro = 999;
        const afterSloppy = o.ro;

        // Strict write to non-writable throws TypeError
        let strictErr = "none";
        (function() {
            "use strict";
            try { o.ro = 888; } catch (e) { strictErr = e.name; }
        })();

        // Delete non-configurable returns false in sloppy, throws TypeError in strict
        const delSloppy = delete o.locked;
        let delStrictErr = "none";
        (function() {
            "use strict";
            try { delete o.locked; } catch (e) { delStrictErr = e.name; }
        })();

        // Redefining enumerable on non-configurable throws TypeError
        let redefErr = "none";
        try {
            Object.defineProperty(o, "locked", { enumerable: true });
        } catch (e) {
            redefErr = e.name;
        }

        // Deleting configurable `ro` and re-adding via assignment restores default `{w:true,e:true,c:true}`
        const delRo = delete o.ro;
        o.ro = 55;
        const roDescAfter = Object.getOwnPropertyDescriptor(o, "ro");

        // setPrototypeOf preserves non-enumerable `locked`
        Object.setPrototypeOf(o, null);
        const keysAfterProto = Object.keys(o);

        JSON.stringify({
            afterSloppy,
            strictErr,
            delSloppy,
            delStrictErr,
            redefErr,
            delRo,
            roDescAfter,
            keysAfterProto,
            lockedVal: o.locked,
        });
        "#,
    );
    assert_eq!(
        nw_res,
        r#"{"afterSloppy":10,"strictErr":"TypeError","delSloppy":false,"delStrictErr":"TypeError","redefErr":"TypeError","delRo":true,"roDescAfter":{"value":55,"writable":true,"enumerable":true,"configurable":true},"keysAfterProto":["a","ro"],"lockedVal":5}"#
    );
}

// ============================================================================
// 4. Direct DataView C-ABI Fast Paths
// ============================================================================

#[test]
fn onda_d1_dataview_direct_fastpaths() {
    let mut vm = Vm::new();
    vm.jit_enabled = false;

    vm.eval_with_source(EvalSource::js(
        "dv_setup.js",
        r#"
        const ab = new ArrayBuffer(32);
        globalThis.__ab = ab;
        globalThis.__dv = new DataView(ab, 4, 24);
        const immAb = new ArrayBuffer(16).transferToImmutable();
        globalThis.__immDv = new DataView(immAb);
        "#,
    ))
    .unwrap();

    let dv_bits = vm.get_global(vm.interner.lookup("__dv").unwrap()).unwrap().bits();
    let imm_dv_bits = vm
        .get_global(vm.interner.lookup("__immDv").unwrap())
        .unwrap()
        .bits();
    let vm_ptr = &mut vm as *mut Vm;
    let undef = Value::UNDEFINED.bits();
    let t = Value::TRUE.bits();
    let f = Value::FALSE.bits();

    // Uint32 LE & BE (including > i32::MAX -> f64 box)
    assert_eq!(
        jit_dv_set_uint32_fast(vm_ptr, dv_bits, Value::from_int(0).bits(), Value::from_f64(0xDEAD_BEEFu32 as f64).bits(), t),
        undef
    );
    assert_eq!(
        Value::from_bits(jit_dv_get_uint32_fast(vm_ptr, dv_bits, Value::from_int(0).bits(), t, undef)).as_number(),
        Some(0xDEAD_BEEFu32 as f64)
    );
    assert_eq!(
        Value::from_bits(jit_dv_get_uint32_fast(vm_ptr, dv_bits, Value::from_int(0).bits(), f, undef)).as_number(),
        Some(0xEFBE_ADDEu32 as f64)
    );

    // Uint16 LE & BE
    assert_eq!(
        jit_dv_set_uint16_fast(vm_ptr, dv_bits, Value::from_int(4).bits(), Value::from_int(0x1234).bits(), f),
        undef
    );
    assert_eq!(
        Value::from_bits(jit_dv_get_uint16_fast(vm_ptr, dv_bits, Value::from_int(4).bits(), f, undef)).as_int(),
        Some(0x1234)
    );
    assert_eq!(
        Value::from_bits(jit_dv_get_uint16_fast(vm_ptr, dv_bits, Value::from_int(4).bits(), t, undef)).as_int(),
        Some(0x3412)
    );

    // Int32 LE & BE (negative values)
    assert_eq!(
        jit_dv_set_int32_fast(vm_ptr, dv_bits, Value::from_int(8).bits(), Value::from_int(-123_456_789).bits(), t),
        undef
    );
    assert_eq!(
        Value::from_bits(jit_dv_get_int32_fast(vm_ptr, dv_bits, Value::from_int(8).bits(), t, undef)).as_int(),
        Some(-123_456_789)
    );

    // Float64 LE & BE
    assert_eq!(
        jit_dv_set_float64_fast(vm_ptr, dv_bits, Value::from_int(12).bits(), Value::from_f64(std::f64::consts::PI).bits(), t),
        undef
    );
    assert_eq!(
        Value::from_bits(jit_dv_get_float64_fast(vm_ptr, dv_bits, Value::from_int(12).bits(), t, undef)).as_number(),
        Some(std::f64::consts::PI)
    );
    assert_eq!(
        jit_dv_set_float64_fast(vm_ptr, dv_bits, Value::from_int(12).bits(), Value::from_f64(-2.75).bits(), f),
        undef
    );
    assert_eq!(
        Value::from_bits(jit_dv_get_float64_fast(vm_ptr, dv_bits, Value::from_int(12).bits(), f, undef)).as_number(),
        Some(-2.75)
    );

    // OOB, negative offset, non-DataView receiver -> MUST return Value::EMPTY.bits() fallback!
    let empty = Value::EMPTY.bits();
    assert_eq!(jit_dv_get_uint32_fast(vm_ptr, dv_bits, Value::from_int(21).bits(), t, undef), empty);
    assert_eq!(jit_dv_set_uint32_fast(vm_ptr, dv_bits, Value::from_int(-1).bits(), Value::from_int(1).bits(), t), empty);
    assert_eq!(jit_dv_get_float64_fast(vm_ptr, dv_bits, Value::from_int(17).bits(), t, undef), empty);
    assert_eq!(jit_dv_get_uint16_fast(vm_ptr, Value::from_int(0).bits(), Value::from_int(0).bits(), t, undef), empty);

    // Immutable DataView: getter succeeds, setter falls back to slow path (throws TypeError)
    assert_eq!(
        Value::from_bits(jit_dv_get_uint32_fast(vm_ptr, imm_dv_bits, Value::from_int(0).bits(), t, undef)).as_int(),
        Some(0)
    );
    assert_eq!(
        jit_dv_set_uint32_fast(vm_ptr, imm_dv_bits, Value::from_int(0).bits(), Value::from_int(1).bits(), t),
        empty
    );

    // Detached DataView -> both getter & setter fall back!
    vm.eval_with_source(EvalSource::js("dv_det.js", "__ab.transfer();"))
        .unwrap();
    let vm_ptr = &mut vm as *mut Vm;
    assert_eq!(jit_dv_get_uint32_fast(vm_ptr, dv_bits, Value::from_int(0).bits(), t, undef), empty);
    assert_eq!(jit_dv_set_uint32_fast(vm_ptr, dv_bits, Value::from_int(0).bits(), Value::from_int(1).bits(), t), empty);
}

// ============================================================================
// 5. OSR -> `jit_entries` Auto-Install Hook (`take_last_osr_entry`)
// ============================================================================

static OSR_CALLS: AtomicUsize = AtomicUsize::new(0);
static DIRECT_ENTRY_CALLS: AtomicUsize = AtomicUsize::new(0);

extern "C" fn mock_osr_fn(_vm: *mut Vm, _regs: *mut u64, _pc: u32) -> u64 {
    OSR_CALLS.fetch_add(1, Ordering::Relaxed);
    Value::from_int(111).bits()
}

extern "C" fn mock_direct_fn(
    _vm: *mut Vm,
    _this_bits: u64,
    _args_ptr: *const u64,
    _argc: u32,
) -> u64 {
    DIRECT_ENTRY_CALLS.fetch_add(1, Ordering::Relaxed);
    Value::from_int(222).bits()
}

extern "C" fn mock_fn1(_vm: *mut Vm, _arg0: u64) -> u64 {
    Value::from_int(333).bits()
}

extern "C" fn mock_cmp2(_vm: *mut Vm, _a: u64, _b: u64) -> u64 {
    Value::from_int(444).bits()
}

struct MockOsrDualEntryBackend {
    pending: Option<(JitFn, Option<JitFn1>, Option<JitCmp2Fn>)>,
}

impl JitBackend for MockOsrDualEntryBackend {
    fn compile_chunk(&mut self, _vm: &Vm, _chunk_idx: usize) -> Option<JitFn> {
        None
    }

    fn compile_chunk_osr(&mut self, _vm: &Vm, _chunk_idx: usize, _osr_pc: usize) -> Option<JitOsrFn> {
        self.pending = Some((mock_direct_fn, Some(mock_fn1), Some(mock_cmp2)));
        Some(mock_osr_fn)
    }

    fn take_last_osr_entry(&mut self) -> Option<(JitFn, Option<JitFn1>, Option<JitCmp2Fn>)> {
        self.pending.take()
    }
}

#[test]
fn onda_d1_osr_auto_installs_jit_entries_for_call2() {
    OSR_CALLS.store(0, Ordering::Relaxed);
    DIRECT_ENTRY_CALLS.store(0, Ordering::Relaxed);

    let mut vm = Vm::new();
    vm.jit_enabled = true;
    vm.jit_threshold = 50; // high enough so Call #1 starts in interpreter and hits OSR at 256 backedges!
    vm.set_jit_backend(Box::new(MockOsrDualEntryBackend { pending: None }));

    let out = eval_str(
        &mut vm,
        r#"
        function hotLoop(n) {
            let s = 0;
            for (let i = 0; i < n; i++) s += i;
            return s;
        }
        const r1 = hotLoop(400);
        const r2 = hotLoop(5);
        const r3 = hotLoop(5, 0);
        const r4 = hotLoop(5, 0, 0);
        `${r1},${r2},${r3},${r4}`;
        "#,
    );

    assert_eq!(out, "111,333,444,222");
    assert_eq!(OSR_CALLS.load(Ordering::Relaxed), 1, "Call #1 must enter via OSR");
    assert_eq!(
        DIRECT_ENTRY_CALLS.load(Ordering::Relaxed),
        1,
        "Call #2 (1-arg -> fn1=333), Call #3 (2-arg -> cmp2=444), Call #4 (3-arg -> jit_entries=222) must bypass OSR!"
    );
    assert!(vm.jit_stats.boxed_opt_chunks >= 1);

    let name_atom = vm.interner.lookup("hotLoop").unwrap();
    let chunk_idx = vm
        .program
        .chunks
        .iter()
        .position(|c| c.name == Some(name_atom))
        .unwrap();
    assert!(vm.jit_entries[chunk_idx].is_some());
    assert!(vm.jit_fn1_entries[chunk_idx].is_some());
    assert!(vm.jit_cmp2_entries[chunk_idx].is_some());
    assert_eq!(vm.jit_tiers[chunk_idx], JIT_TIER_OPT);
}

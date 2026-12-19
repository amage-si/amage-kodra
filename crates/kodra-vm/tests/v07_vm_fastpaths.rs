use kodra_ast::atoms;
use kodra_vm::heap::{JsStr, JS_STR_SLICE_MIN_LEN};
use kodra_vm::jit_fastpaths::{
    jit_array_pop_fast, jit_map_get_fast, jit_materialize_array_iter, jit_object_keys_fast,
    jit_reflect_own_keys_fast, jit_regexp_exec_fast, jit_set_has_fast, jit_str_char_at_fast,
    jit_str_char_code_at_method_fast, jit_str_index_of_from_fast, jit_str_length_fast,
    jit_str_slice2_fast, jit_str_starts_with_pos_fast,
};
use kodra_vm::shape::INVALID_OBJ;
use kodra_vm::{
    prop_stub_index, InMemoryModuleLoader, ObjKind, Value, Vm, PROP_STUB_MISSING,
    VM_ARRAY_ITER_CLEAN_EPOCH_OFF, VM_ASCII_CHAR_SIDS_PTR_OFF, VM_ORIG_ARRAY_POP_OID_OFF,
    VM_ORIG_MAP_GET_OID_OFF, VM_ORIG_OBJECT_KEYS_OID_OFF, VM_ORIG_REFLECT_OWN_KEYS_OID_OFF,
    VM_ORIG_REGEXP_EXEC_OID_OFF, VM_ORIG_SET_HAS_OID_OFF, VM_ORIG_STR_CHAR_CODE_AT_OID_OFF,
    VM_ORIG_STR_INDEX_OF_OID_OFF, VM_ORIG_STR_SLICE_OID_OFF, VM_ORIG_STR_STARTS_WITH_OID_OFF,
};

fn global_val(vm: &mut Vm, name: &str) -> Value {
    let atom = vm.interner.intern(name);
    vm.heap
        .get_own_prop(vm.global_obj, atom)
        .expect("missing global property")
}

// ============================================================================
// 1. 1-Cycle `find_accessor` Bloom + `has_own_accessor` + Negative-Lookup IC
// ============================================================================

#[test]
fn v07_find_accessor_bloom_dynamic_delete_shadow_and_gc() {
    let mut vm = Vm::new();
    let res = vm
        .eval(
            r#"
            const proto = {};
            let counter = 0;
            Object.defineProperty(proto, "inheritedGet", {
                get() { return ++counter * 10; },
                configurable: true,
            });
            const child = Object.create(proto);
            child.plain = 7;

            // 1. Inherited getter fires
            const a1 = child.inheritedGet; // 10
            const a2 = child.inheritedGet; // 20

            // 2. Shadowed by own data property
            Object.defineProperty(child, "inheritedGet", {
                value: 999,
                writable: true,
                enumerable: true,
                configurable: true,
            });
            const a3 = child.inheritedGet; // 999

            // 3. Delete own shadow -> inherited getter resumes
            delete child.inheritedGet;
            const a4 = child.inheritedGet; // 30

            // 4. Own getter added dynamically, then deleted
            const dyn = { x: 1 };
            Object.defineProperty(dyn, "z", {
                get() { return 77; },
                configurable: true,
            });
            const b1 = dyn.z; // 77
            delete dyn.z;
            const b2 = dyn.z; // undefined

            globalThis.__dyn = dyn;
            globalThis.__proto = proto;
            [a1, a2, a3, a4, b1, String(b2), child.plain].join(",")
            "#,
        )
        .expect("accessor eval");

    assert_eq!(vm.val_to_rust_string(res), "10,20,999,30,77,undefined,7");

    // Verify `dyn` cleared `has_own_accessor` after deleting its only accessor!
    let dyn_oid = global_val(&mut vm, "__dyn").as_obj_id().unwrap();
    let dyn_shape = vm.heap.objects[dyn_oid as usize].shape;
    assert!(
        !vm.heap.shapes.get(dyn_shape).has_own_accessor,
        "deleting last accessor on object must clear has_own_accessor"
    );

    // Verify `inheritedGet` atom bit is set in `accessor_atoms_bloom`
    let inh_atom = vm.interner.intern("inheritedGet");
    assert_ne!(
        vm.heap.accessor_atoms_bloom & (1u64 << (inh_atom.0 & 63)),
        0,
        "bloom must mark inheritedGet atom"
    );

    // Drop proto and run GC -> bloom must be cleanly rebuilt without crashing
    vm.eval("globalThis.__proto = null;").unwrap();
    vm.collect_garbage();
    let res2 = vm
        .eval(
            r#"
            const o = { plainProp: 42 };
            o.plainProp + (o.neverExists === undefined ? 1 : 0)
            "#,
        )
        .unwrap();
    assert_eq!(res2.as_int(), Some(43));
}

#[test]
fn v07_negative_lookup_ic_and_prop_stub_missing_invalidation() {
    let mut vm = Vm::new();
    vm.jit_enabled = false; // exercise interpreter PropIc state == 5 directly

    let res = vm
        .eval(
            r#"
            function readMissing(o) {
                return o.nonExistentV07;
            }
            const a = { x: 1, y: 2 };
            const b = { x: 3, y: 4 };
            const c = { p: 10 };
            let r1 = [];
            for (let i = 0; i < 6; i++) {
                r1.push(readMissing(a) === undefined);
                r1.push(readMissing(b) === undefined);
            }
            // Polymorphic missing across two distinct shapes
            function readPolyMissing(o) {
                return o.polyAbsentV07;
            }
            const p1 = readPolyMissing(a) === undefined;
            const p2 = readPolyMissing(c) === undefined;
            const p3 = readPolyMissing(a) === undefined;
            const p4 = readPolyMissing(c) === undefined;

            // Now mutate Object.prototype -> MUST invalidate negative lookup caches!
            Object.prototype.nonExistentV07 = 1234;
            Object.prototype.polyAbsentV07 = "found";
            const afterMono = readMissing(a);
            const afterPolyA = readPolyMissing(a);
            const afterPolyC = readPolyMissing(c);
            delete Object.prototype.nonExistentV07;
            delete Object.prototype.polyAbsentV07;
            const afterDel = readMissing(a) === undefined;

            // Prototype getter added later must also invalidate negative lookup cache
            const base = {};
            const sub = Object.create(base);
            function readSub(o) { return o.lateGetterV07; }
            const beforeG = readSub(sub) === undefined && readSub(sub) === undefined;
            Object.defineProperty(base, "lateGetterV07", { get() { return 555; } });
            const afterG = readSub(sub);

            [
                r1.every(Boolean),
                p1 && p2 && p3 && p4,
                afterMono,
                afterPolyA,
                afterPolyC,
                afterDel,
                beforeG,
                afterG,
            ].join(",")
            "#,
        )
        .expect("negative lookup eval");

    assert_eq!(
        vm.val_to_rust_string(res),
        "true,true,1234,found,found,true,true,555"
    );

    // Direct test of `proto_chain_is_clean_missing` + `record_prop_stub_missing`
    let mut vm2 = Vm::new();
    assert!(
        vm2.missing_stub_enabled,
        "v0.7 Wave 2 enables missing_stub_enabled by default now that Baseline and Tier-2 handle PROP_STUB_MISSING"
    );
    vm2.eval(
        r#"
        globalThis.__clean = { a: 1, b: 2 };
        globalThis.__proxied = Object.create(new Proxy({}, {}));
        "#,
    )
    .unwrap();
    let clean_oid = global_val(&mut vm2, "__clean").as_obj_id().unwrap();
    let proxied_oid = global_val(&mut vm2, "__proxied").as_obj_id().unwrap();
    let missing_atom = vm2.interner.intern("definitelyMissingV07");
    let present_atom = vm2.interner.intern("a");

    assert!(vm2.proto_chain_is_clean_missing(clean_oid, missing_atom));
    assert!(!vm2.proto_chain_is_clean_missing(clean_oid, present_atom));
    assert!(!vm2.proto_chain_is_clean_missing(clean_oid, atoms::LENGTH));
    assert!(!vm2.proto_chain_is_clean_missing(proxied_oid, missing_atom));

    let clean_shape = vm2.heap.objects[clean_oid as usize].shape;
    vm2.record_prop_stub_missing(ObjKind::Plain, clean_shape, missing_atom);
    let idx = prop_stub_index(clean_shape, missing_atom.0);
    let entry = unsafe { *vm2.prop_stub_cache_ptr.add(idx) };
    assert_eq!(entry.shape_id, clean_shape);
    assert_eq!(entry.atom_id, missing_atom.0);
    assert_eq!(entry.proto_oid, PROP_STUB_MISSING);
}

// ============================================================================
// 2. Shape-Cached `Reflect.ownKeys`, `own_property_keys_ordered`, `Object.values/entries`, `for..in`
// ============================================================================

#[test]
fn v07_shape_own_keys_cache_values_entries_for_in_and_edge_cases() {
    let mut vm = Vm::new();
    let res = vm
        .eval(
            r#"
            // Clean inline object (<= 6 props)
            const small = { a: 1, b: 2, c: 3 };
            // Clean overflow object (> 6 props)
            const big = { k0: 0, k1: 1, k2: 2, k3: 3, k4: 4, k5: 5, k6: 6, k7: 7, k8: 8 };
            // Delete + re-add order check
            const mutated = { x: 10, y: 20, z: 30 };
            delete mutated.y;
            mutated.y = 200;

            const smallOwn = Reflect.ownKeys(small).join(",");
            const smallKeys = Object.keys(small).join(",");
            const smallVals = Object.values(small).join(",");
            const smallEnts = Object.entries(small).map(([k, v]) => k + ":" + v).join(",");

            const bigOwn = Reflect.ownKeys(big).join(",");
            const bigVals = Object.values(big).join(",");
            const bigEnts = Object.entries(big).map(([k, v]) => k + "=" + v).join(",");

            const mutOwn = Reflect.ownKeys(mutated).join(",");
            const mutVals = Object.values(mutated).join(",");
            const mutEnts = Object.entries(mutated).map(([k, v]) => k + ":" + v).join(",");

            // Array indices + symbols + non-enumerable must bypass clean cache cleanly
            const sym = Symbol("s");
            const mixed = { b: 1, "10": 2, "2": 3, a: 4, [sym]: 5 };
            Object.defineProperty(mixed, "hidden", { value: 99, enumerable: false });
            const mixedOwn = Reflect.ownKeys(mixed).map(k => typeof k === "symbol" ? "SYM" : k).join(",");
            const mixedKeys = Object.keys(mixed).join(",");
            const mixedVals = Object.values(mixed).join(",");
            const mixedEnts = Object.entries(mixed).map(([k, v]) => k + ":" + v).join(",");

            // for..in fast path on clean object + inherited enumerable prop on custom prototype
            const fi1 = [];
            for (const k in small) fi1.push(k);
            const fiBig = [];
            for (const k in big) fiBig.push(k);

            const customProto = { __v07EnumProto: 1 };
            const childObj = Object.create(customProto);
            childObj.a = 1;
            childObj.b = 2;
            childObj.c = 3;
            const fiProto = [];
            for (const k in childObj) fiProto.push(k);

            // arguments object non-enumerable length must not leak
            function argsCheck() {
                return Object.keys(arguments).join(",") + "|" + Object.values(arguments).join(",");
            }
            const argsOut = argsCheck("p", "q");

            // Object.create(null)
            const nul = Object.create(null);
            nul.u = 11;
            nul.v = 22;
            const nulOut = Object.values(nul).join(",") + "|" + Reflect.ownKeys(nul).join(",");

            globalThis.__small = small;
            globalThis.__big = big;
            [
                smallOwn,
                smallKeys,
                smallVals,
                smallEnts,
                bigOwn,
                bigVals,
                bigEnts,
                mutOwn,
                mutVals,
                mutEnts,
                mixedOwn,
                mixedKeys,
                mixedVals,
                mixedEnts,
                fi1.join(","),
                fiBig.join(","),
                fiProto.join(","),
                argsOut,
                nulOut,
            ].join(" || ")
            "#,
        )
        .expect("shape own keys eval");

    assert_eq!(
        vm.val_to_rust_string(res),
        [
            "a,b,c",
            "a,b,c",
            "1,2,3",
            "a:1,b:2,c:3",
            "k0,k1,k2,k3,k4,k5,k6,k7,k8",
            "0,1,2,3,4,5,6,7,8",
            "k0=0,k1=1,k2=2,k3=3,k4=4,k5=5,k6=6,k7=7,k8=8",
            "x,z,y",
            "10,30,200",
            "x:10,z:30,y:200",
            "2,10,b,a,hidden,SYM",
            "2,10,b,a",
            "3,2,1,4",
            "2:3,10:2,b:1,a:4",
            "a,b,c",
            "k0,k1,k2,k3,k4,k5,k6,k7,k8",
            "a,b,c,__v07EnumProto",
            "0,1|p,q",
            "11,22|u,v",
        ]
        .join(" || ")
    );

    // Verify `shape_own_keys_cache` was populated for `small` and `big`, and cleared on GC
    let small_oid = global_val(&mut vm, "__small").as_obj_id().unwrap();
    let big_oid = global_val(&mut vm, "__big").as_obj_id().unwrap();
    let small_shape = vm.heap.objects[small_oid as usize].shape;
    let big_shape = vm.heap.objects[big_oid as usize].shape;
    assert!(vm.heap.shape_own_keys_cache.contains_key(&small_shape));
    assert!(vm.heap.shape_own_keys_cache.contains_key(&big_shape));

    vm.collect_garbage();
    assert!(
        vm.heap.shape_own_keys_cache.contains_key(&small_shape)
            && vm.heap.shape_own_keys_cache.contains_key(&big_shape),
        "GC must preserve shape_own_keys_cache when under 4096-entry cap"
    );

    // Re-running after GC repopulates accurately with valid string IDs
    let post_gc = vm
        .eval(r#"Reflect.ownKeys(__small).join(",") + "|" + Object.entries(__big).length"#)
        .unwrap();
    assert_eq!(vm.val_to_rust_string(post_gc), "a,b,c|9");
    assert!(vm.heap.shape_own_keys_cache.contains_key(&small_shape));
}

// ============================================================================
// 3. ESM `is_const` Live-Binding Materialization + TDZ + Mutable Live Bindings
// ============================================================================

#[test]
fn v07_esm_const_materialization_live_let_and_tdz() {
    let mut loader = InMemoryModuleLoader::new();
    loader.insert(
        "/lib.mjs",
        r#"
        export const CONST_VAL = 42;
        export default 99;
        export let counter = 1;
        export function inc() { counter += 1; return counter; }
        export function readConst() { return CONST_VAL; }
        "#,
    );
    loader.insert(
        "/main.mjs",
        r#"
        import defVal, { CONST_VAL, counter, inc, readConst } from "/lib.mjs";
        import * as ns from "/lib.mjs";

        let constWriteThrew = false;
        try { CONST_VAL = 100; } catch (e) { constWriteThrew = e instanceof TypeError; }
        let letWriteThrew = false;
        try { counter = 500; } catch (e) { letWriteThrew = e instanceof TypeError; }

        const before = counter;
        const afterInc = inc();
        const after = counter;
        const nsBefore = ns.counter;
        inc();
        const nsAfter = ns.counter;

        const dConst = Object.getOwnPropertyDescriptor(ns, "CONST_VAL");
        const dLet = Object.getOwnPropertyDescriptor(ns, "counter");

        globalThis.__esmResult = [
            defVal,
            CONST_VAL,
            readConst(),
            constWriteThrew,
            letWriteThrew,
            before,
            afterInc,
            after,
            nsBefore,
            nsAfter,
            ns.CONST_VAL,
            ns.default,
            dConst.value === 42 && dConst.enumerable && !dConst.configurable,
            dLet.value === 3 && dLet.enumerable && !dLet.configurable,
        ].join(",");
        "#,
    );

    let mut vm = Vm::new();
    vm.module_state.loader = Some(Box::new(loader));
    kodra_vm::modules::eval_module(&mut vm, "/main.mjs").expect("esm module eval");
    let out = global_val(&mut vm, "__esmResult");
    assert_eq!(
        vm.val_to_rust_string(out),
        "99,42,42,true,true,1,2,2,2,3,42,99,true,true"
    );

    // Verify initialized `const` bindings were materialized (no remaining Plain getter accessor on env/importer!)
    // Note: `env_roots` also holds `init_oid` (write-once setter with `getter == None`) and `ns_oid` (`ObjKind::ModuleNamespace`).
    let const_atom = vm.interner.intern("CONST_VAL");
    let def_atom = vm.interner.intern("defVal");
    let ns_atom = vm.interner.intern("ns");
    let counter_atom = vm.interner.intern("counter");
    assert!(
        !vm.module_state.env_roots.is_empty(),
        "module env_roots should be populated"
    );
    let mut counter_getter_count = 0usize;
    for &oid in &vm.module_state.env_roots {
        if vm.heap.objects[oid as usize].kind != ObjKind::Plain {
            continue;
        }
        assert!(
            vm.heap
                .accessors
                .get(&(oid, const_atom))
                .and_then(|a| a.getter)
                .is_none(),
            "initialized const binding CONST_VAL must be materialized on env/importer {oid}"
        );
        assert!(
            vm.heap
                .accessors
                .get(&(oid, def_atom))
                .and_then(|a| a.getter)
                .is_none(),
            "initialized default const import defVal must be materialized on importer {oid}"
        );
        assert!(
            vm.heap
                .accessors
                .get(&(oid, ns_atom))
                .and_then(|a| a.getter)
                .is_none(),
            "namespace import ns must be materialized on importer {oid}"
        );
        if vm
            .heap
            .accessors
            .get(&(oid, counter_atom))
            .and_then(|a| a.getter)
            .is_some()
        {
            counter_getter_count += 1;
        }
    }
    assert!(
        counter_getter_count >= 2,
        "mutable `export let counter` must retain live getter bindings (found {counter_getter_count})"
    );

    // Verify circular TDZ still throws ReferenceError before `const` init, then materializes after!
    let mut tdz_loader = InMemoryModuleLoader::new();
    tdz_loader.insert(
        "/a.mjs",
        r#"
        import { readB } from "/b.mjs";
        export const beforeInit = readB();
        export const A = 777;
        export const afterInit = readB();
        globalThis.__tdzRes = beforeInit + "," + afterInit;
        "#,
    );
    tdz_loader.insert(
        "/b.mjs",
        r#"
        import { A } from "/a.mjs";
        export function readB() {
            try { return "val:" + A; } catch (e) { return e.name; }
        }
        "#,
    );
    let mut vm2 = Vm::new();
    vm2.module_state.loader = Some(Box::new(tdz_loader));
    kodra_vm::modules::eval_module(&mut vm2, "/a.mjs").expect("tdz eval");
    let tdz_res = global_val(&mut vm2, "__tdzRes");
    assert_eq!(vm2.val_to_rust_string(tdz_res), "ReferenceError,val:777");
    let a_atom = vm2.interner.intern("A");
    for &oid in &vm2.module_state.env_roots {
        if vm2.heap.objects[oid as usize].kind != ObjKind::Plain {
            continue;
        }
        assert!(
            vm2.heap
                .accessors
                .get(&(oid, a_atom))
                .and_then(|a| a.getter)
                .is_none(),
            "deferred circular `export const A` must materialize on both env and importer once initialized"
        );
    }
}

// ============================================================================
// 4. O(1) ASCII `str[i]`, `charAt`, Static 128-Char Table & Zero-TLS `is_ascii_fast`
// ============================================================================

#[test]
fn v07_ascii_char_table_str_indexing_utf8_and_gc_survival() {
    // Move `Vm` into a Box to verify `ascii_char_sids_ptr` move stability!
    let mut vm = Box::new(Vm::new());

    // Verify pointer stability & exact 128-char contents
    unsafe {
        for b in 0u8..128 {
            let sid_table = vm.heap.ascii_char_sids[b as usize];
            let sid_ptr = *vm.ascii_char_sids_ptr.add(b as usize);
            assert_eq!(sid_table, sid_ptr);
            assert_eq!(vm.heap.str_ref(sid_table).as_bytes(), &[b]);
            assert!(vm.heap.strings[sid_table as usize].is_ascii_fast());
        }
    }

    let res = vm
        .eval(
            r#"
            const ascii = "Hello, Kodra v0.7! 0123456789_ABCDEFGHIJKLMNOPQRSTUVWXYZ_abcdefghijklmnopqrstuvwxyz";
            const utf8 = "café★z";
            const emoji = "café🚀z";
            globalThis.__c0 = ascii[0];
            globalThis.__c7 = ascii["7"];
            globalThis.__ca = ascii.charAt(13);
            globalThis.__oob = ascii[999];
            globalThis.__u3 = utf8[3];
            globalThis.__u4 = utf8.charAt(4);
            globalThis.__u5 = utf8[5];
            globalThis.__longAscii = ascii;
            globalThis.__longUtf8 = "é".repeat(40);
            globalThis.__sliceAscii = ascii.slice(0, 60);
            globalThis.__sliceUtf8 = ("é".repeat(40)).slice(2, 35);
            [
                ascii[0],
                ascii["7"],
                ascii.charAt(13),
                String(ascii[999]),
                utf8[3],
                emoji.charCodeAt(4),
                utf8[5],
                emoji.length,
            ].join(",")
            "#,
        )
        .expect("str index eval");

    assert_eq!(
        vm.val_to_rust_string(res),
        "H,K,v,undefined,é,55357,z,7"
    );

    // Every single ASCII char indexed via `str[i]`, `str["i"]`, `charAt`, and `jit_str_char_at_fast`
    // MUST return the exact pinned `ascii_char_sids[b]` ID!
    let c0_sid = global_val(&mut vm, "__c0").as_str_id().unwrap();
    let c7_sid = global_val(&mut vm, "__c7").as_str_id().unwrap();
    let ca_sid = global_val(&mut vm, "__ca").as_str_id().unwrap();
    assert_eq!(c0_sid, vm.heap.ascii_char_sids[b'H' as usize]);
    assert_eq!(c7_sid, vm.heap.ascii_char_sids[b'K' as usize]);
    assert_eq!(ca_sid, vm.heap.ascii_char_sids[b'v' as usize]);

    let long_ascii_val = global_val(&mut vm, "__longAscii");
    let jit_ch = jit_str_char_at_fast(
        &mut *vm as *mut Vm,
        long_ascii_val.bits(),
        Value::from_int(7).bits(),
    );
    assert_eq!(
        Value::from_bits(jit_ch).as_str_id(),
        Some(vm.heap.ascii_char_sids[b'K' as usize])
    );

    // Zero-TLS `JsStr::is_ascii_fast()` across inline, heap, slice, ASCII & UTF-8
    let long_ascii_sid = long_ascii_val.as_str_id().unwrap();
    let long_utf8_sid = global_val(&mut vm, "__longUtf8").as_str_id().unwrap();
    let slice_ascii_sid = global_val(&mut vm, "__sliceAscii").as_str_id().unwrap();
    let slice_utf8_sid = global_val(&mut vm, "__sliceUtf8").as_str_id().unwrap();
    assert!(vm.heap.strings[long_ascii_sid as usize].is_ascii_fast());
    assert!(!vm.heap.strings[long_utf8_sid as usize].is_ascii_fast());
    assert!(vm.heap.strings[slice_ascii_sid as usize].is_slice());
    assert!(vm.heap.strings[slice_ascii_sid as usize].is_ascii_fast());
    assert!(!vm.heap.strings[slice_utf8_sid as usize].is_ascii_fast());

    // Inline boundary lengths (0, 1, 16, 23, 24 bytes ASCII and non-ASCII)
    assert!(JsStr::from_str_val("").is_ascii_fast());
    assert!(JsStr::from_str_val("a").is_ascii_fast());
    assert!(JsStr::from_str_val("0123456789abcdef").is_ascii_fast());
    assert!(JsStr::from_str_val("0123456789abcdef0123456").is_ascii_fast());
    assert!(JsStr::from_str_val("0123456789abcdef01234567").is_ascii_fast());
    assert!(!JsStr::from_str_val("0123456789abcdef012345é").is_ascii_fast());

    // Forced GC cycles must NEVER collect any of the 128 pinned ASCII char strings!
    vm.eval("globalThis.__c0 = null; globalThis.__c7 = null; globalThis.__ca = null;")
        .unwrap();
    for _ in 0..3 {
        vm.collect_garbage();
    }
    for b in 0u8..128 {
        let sid = vm.heap.ascii_char_sids[b as usize];
        assert_eq!(
            vm.heap.str_ref(sid).as_bytes(),
            &[b],
            "GC collected pinned ascii_char_sids[{b}]!"
        );
    }
}

// ============================================================================
// 5. Fast `regexp_exec` Match Array Shape + Zero-Copy Capture Slices
// ============================================================================

#[test]
fn v07_regexp_exec_fast_shape_and_zero_copy_captures() {
    let mut vm = Vm::new();
    let res = vm
        .eval(
            r#"
            // 0-capture global loop
            const re0 = /[a-z]+/g;
            const s0 = "foo 123 bar 456 baz";
            const out0 = [];
            let m;
            while ((m = re0.exec(s0)) !== null) {
                out0.push(m[0] + "@" + m.index + ":" + (m.input === s0) + ":" + (m.groups === undefined));
            }

            // Captures: 1-byte ASCII + >= 48B zero-copy slice capture
            const payload = "PAYLOAD_0123456789_ABCDEFGHIJKLMNOPQRSTUVWXYZ_0123456789_END";
            const bigInput = "PREFIX:[X]:" + payload + ":SUFFIX";
            const reCap = /\[([A-Z])\]:([A-Z0-9_]+):SUFFIX/;
            const mc = reCap.exec(bigInput);
            globalThis.__bigInput = bigInput;
            globalThis.__cap1 = mc[1];
            globalThis.__cap2 = mc[2];
            globalThis.__matchObj = mc;

            // `d` flag (indices) + named group
            const reD = /(?<tag>[a-z]+)=(\d+)/d;
            const md = reD.exec("  key=42  ");
            const dOk = md[0] === "key=42"
                && md.groups.tag === "key"
                && md.index === 2
                && md.indices[0][0] === 2 && md.indices[0][1] === 8
                && md.indices.groups.tag[0] === 2 && md.indices.groups.tag[1] === 5;

            // Sticky `y` flag + mismatch resets lastIndex
            const reY = /\d+/y;
            reY.lastIndex = 4;
            const my1 = reY.exec("abc 987 xyz");
            const liAfterHit = reY.lastIndex;
            const my2 = reY.exec("abc 987 xyz");
            const liAfterMiss = reY.lastIndex;

            // Non-ASCII capture with long slice
            const utfPayload = "café_" + "0123456789abcdef".repeat(4);
            const utfInput = ">>" + utfPayload + "<<";
            const mu = />>([^<]+)<</.exec(utfInput);
            globalThis.__utfInput = utfInput;
            globalThis.__utfCap = mu[1];

            [
                out0.join("|"),
                mc[1],
                mc[2] === payload,
                mc.index,
                dOk,
                my1[0],
                liAfterHit,
                my2 === null,
                liAfterMiss,
                mu[1] === utfPayload,
                mu.index,
            ].join(" ; ")
            "#,
        )
        .expect("regexp_exec eval");

    assert_eq!(
        vm.val_to_rust_string(res),
        "foo@0:true:true|bar@8:true:true|baz@16:true:true ; X ; true ; 7 ; true ; 987 ; 7 ; true ; 0 ; true ; 0"
    );

    // Verify 1-byte capture used pinned `ascii_char_sids` and >=48B captures used zero-copy 0xFE slices!
    let big_sid = global_val(&mut vm, "__bigInput").as_str_id().unwrap();
    let cap1_sid = global_val(&mut vm, "__cap1").as_str_id().unwrap();
    let cap2_sid = global_val(&mut vm, "__cap2").as_str_id().unwrap();
    assert_eq!(cap1_sid, vm.heap.ascii_char_sids[b'X' as usize]);
    assert!(vm.heap.strings[cap2_sid as usize].len() >= JS_STR_SLICE_MIN_LEN);
    assert!(
        vm.heap.strings[cap2_sid as usize].is_slice(),
        "expected >= 48B ASCII capture to be zero-copy 0xFE slice"
    );
    assert_eq!(
        vm.heap.strings[cap2_sid as usize].slice_owner_sid(),
        Some(big_sid)
    );

    let utf_sid = global_val(&mut vm, "__utfInput").as_str_id().unwrap();
    let utf_cap_sid = global_val(&mut vm, "__utfCap").as_str_id().unwrap();
    assert!(
        vm.heap.strings[utf_cap_sid as usize].is_slice(),
        "expected >= 48B non-ASCII capture to be zero-copy 0xFE slice"
    );
    assert_eq!(
        vm.heap.strings[utf_cap_sid as usize].slice_owner_sid(),
        Some(utf_sid)
    );

    // Match array uses fast 3-inline-slot shape (index, input, groups)
    let match_oid = global_val(&mut vm, "__matchObj").as_obj_id().unwrap();
    let match_obj = vm.heap.objects[match_oid as usize];
    assert_eq!(match_obj.kind, ObjKind::Array);
    assert_eq!(match_obj.slot_len, 3);
}

// ============================================================================
// 6. Wave-2 JIT Primitives: Offsets, Roots, `array_iter_clean_epoch`, `jit_*_fast`
// ============================================================================

#[test]
fn v07_wave2_offsets_roots_array_iter_epoch_and_materialize() {
    // All Wave-2 VM_*_OFF constants must lie strictly after the `0..=72` fast header!
    for off in [
        VM_ASCII_CHAR_SIDS_PTR_OFF,
        VM_ARRAY_ITER_CLEAN_EPOCH_OFF,
        VM_ORIG_REGEXP_EXEC_OID_OFF,
        VM_ORIG_STR_SLICE_OID_OFF,
        VM_ORIG_STR_CHAR_CODE_AT_OID_OFF,
        VM_ORIG_STR_INDEX_OF_OID_OFF,
        VM_ORIG_STR_STARTS_WITH_OID_OFF,
        VM_ORIG_ARRAY_POP_OID_OFF,
        VM_ORIG_OBJECT_KEYS_OID_OFF,
        VM_ORIG_REFLECT_OWN_KEYS_OID_OFF,
        VM_ORIG_MAP_GET_OID_OFF,
        VM_ORIG_SET_HAS_OID_OFF,
    ] {
        assert!(off > 72, "Wave-2 offset {off} must be strictly > 72");
    }

    let mut vm = Vm::new();
    // All 10 original builtin OIDs must be valid and survive forced GC
    let orig_oids = [
        vm.orig_regexp_exec_oid,
        vm.orig_str_slice_oid,
        vm.orig_str_char_code_at_oid,
        vm.orig_str_index_of_oid,
        vm.orig_str_starts_with_oid,
        vm.orig_array_pop_oid,
        vm.orig_object_keys_oid,
        vm.orig_reflect_own_keys_oid,
        vm.orig_map_get_oid,
        vm.orig_set_has_oid,
    ];
    for oid in orig_oids {
        assert_ne!(oid, INVALID_OBJ);
        assert!(matches!(
            vm.heap.objects[oid as usize].kind,
            ObjKind::NativeFn | ObjKind::Closure
        ));
    }
    vm.collect_garbage();
    for oid in orig_oids {
        assert!(matches!(
            vm.heap.objects[oid as usize].kind,
            ObjKind::NativeFn | ObjKind::Closure
        ));
    }

    // `array_iter_clean_epoch` starts synced with `proto_epoch`
    assert_eq!(vm.array_iter_clean_epoch, vm.proto_epoch);
    assert_ne!(vm.array_iter_clean_epoch, 0);

    // Unrelated prototype mutation bumps `proto_epoch` AND refreshes `array_iter_clean_epoch`!
    let prev_epoch = vm.proto_epoch;
    vm.eval("Object.prototype.__unrelatedV07 = 1; delete Object.prototype.__unrelatedV07;")
        .unwrap();
    assert!(vm.proto_epoch > prev_epoch);
    assert_eq!(
        vm.array_iter_clean_epoch, vm.proto_epoch,
        "unrelated proto mutation must NOT permanently disable array_iter_clean_epoch"
    );

    // Overriding `Array.prototype[Symbol.iterator]` invalidates `array_iter_clean_epoch` to 0
    vm.eval(
        r#"
        globalThis.__savedArrIter = Array.prototype[Symbol.iterator];
        Array.prototype[Symbol.iterator] = function() { return { next() { return { done: true }; } }; };
        "#,
    )
    .unwrap();
    assert_eq!(vm.array_iter_clean_epoch, 0);

    // Restoring `Array.prototype[Symbol.iterator]` re-enables it
    vm.eval("Array.prototype[Symbol.iterator] = globalThis.__savedArrIter;")
        .unwrap();
    assert_eq!(vm.array_iter_clean_epoch, vm.proto_epoch);

    // Overriding `%ArrayIteratorPrototype%.next` invalidates `array_iter_clean_epoch` to 0
    vm.eval(
        r#"
        const arrIterProto = Object.getPrototypeOf([][Symbol.iterator]());
        globalThis.__arrIterProto = arrIterProto;
        globalThis.__savedNext = arrIterProto.next;
        arrIterProto.next = function() { return { done: true }; };
        "#,
    )
    .unwrap();
    assert_eq!(vm.array_iter_clean_epoch, 0);

    vm.eval("globalThis.__arrIterProto.next = globalThis.__savedNext;")
        .unwrap();
    assert_eq!(vm.array_iter_clean_epoch, vm.proto_epoch);

    // `jit_materialize_array_iter`: resumes from index 2, survives GC, bails on non-Array
    vm.eval("globalThis.__arr = [10, 20, 30, 40]; globalThis.__obj = { a: 1 };")
        .unwrap();
    let arr_val = global_val(&mut vm, "__arr");
    let obj_val = global_val(&mut vm, "__obj");

    assert_eq!(
        jit_materialize_array_iter(&mut vm as *mut Vm, obj_val.bits(), 0),
        Value::EMPTY.bits()
    );
    assert_eq!(
        jit_materialize_array_iter(&mut vm as *mut Vm, Value::from_int(5).bits(), 0),
        Value::EMPTY.bits()
    );

    let iter_bits = jit_materialize_array_iter(&mut vm as *mut Vm, arr_val.bits(), 2);
    let iter_val = Value::from_bits(iter_bits);
    assert_eq!(
        vm.heap.objects[iter_val.as_obj_id().unwrap() as usize].kind,
        ObjKind::Iterator
    );

    // Root only the materialized iterator, drop `__arr`, run GC -> array backing must survive!
    let it_atom = vm.interner.intern("__matIter");
    let g_oid = vm.global_obj;
    vm.heap.set_own_prop(g_oid, it_atom, iter_val);
    vm.eval("globalThis.__arr = null;").unwrap();
    vm.collect_garbage();

    let (v2, d2) = vm.iter_next(iter_val).unwrap();
    assert!(!d2 && v2.as_int() == Some(30));
    let (v3, d3) = vm.iter_next(iter_val).unwrap();
    assert!(!d3 && v3.as_int() == Some(40));
    let (_, d4) = vm.iter_next(iter_val).unwrap();
    assert!(d4);
}

#[test]
fn v07_wave2_direct_native_fast_helpers_and_bailouts() {
    let mut vm = Vm::new();
    vm.eval(
        r#"
        globalThis.__s = "hello world hello";
        globalThis.__u = "café world";
        globalThis.__re = /(\w+)/g;
        globalThis.__reD = /(\w+)/d;
        globalThis.__reNamed = /(?<w>\w+)/;
        globalThis.__arr = [10, 20, 30];
        globalThis.__holeArr = [1, , ];
        globalThis.__frozenArr = Object.freeze([1, 2]);
        globalThis.__plain = { a: 1, b: 2, c: 3 };
        globalThis.__metaObj = Object.defineProperty({ a: 1 }, "h", { value: 2, enumerable: false });
        globalThis.__proxy = new Proxy({ a: 1 }, {});
        globalThis.__map = new Map([["k1", 111], ["k2", 222]]);
        globalThis.__set = new Set(["s1", "s2"]);
        "#,
    )
    .unwrap();

    let s = global_val(&mut vm, "__s");
    let u = global_val(&mut vm, "__u");
    let re = global_val(&mut vm, "__re");
    let re_d = global_val(&mut vm, "__reD");
    let re_named = global_val(&mut vm, "__reNamed");
    let arr = global_val(&mut vm, "__arr");
    let hole_arr = global_val(&mut vm, "__holeArr");
    let frozen_arr = global_val(&mut vm, "__frozenArr");
    let plain = global_val(&mut vm, "__plain");
    let meta_obj = global_val(&mut vm, "__metaObj");
    let proxy = global_val(&mut vm, "__proxy");
    let map = global_val(&mut vm, "__map");
    let set = global_val(&mut vm, "__set");

    let needle_hello = Value::from_str_id(vm.heap.alloc_str("hello"));
    let needle_world = Value::from_str_id(vm.heap.alloc_str("world"));
    let needle_empty = Value::from_str_id(0);
    let needle_utf = Value::from_str_id(vm.heap.alloc_str("é"));
    let k1 = Value::from_str_id(vm.heap.alloc_str("k1"));
    let s1 = Value::from_str_id(vm.heap.alloc_str("s1"));
    let vm_ptr = &mut vm as *mut Vm;

    // 1. `jit_str_length_fast` (zero-TLS)
    assert_eq!(
        Value::from_bits(jit_str_length_fast(vm_ptr, s.bits())).as_int(),
        Some(17)
    );
    assert_eq!(
        Value::from_bits(jit_str_length_fast(vm_ptr, u.bits())).as_int(),
        Some(10)
    );
    assert_eq!(
        jit_str_length_fast(vm_ptr, Value::from_int(1).bits()),
        Value::EMPTY.bits()
    );

    // 2. `jit_str_slice2_fast` (0-, 1-, 2-arg, negative, 1-byte ASCII pin, bailouts)
    let sl1 = Value::from_bits(jit_str_slice2_fast(
        vm_ptr,
        s.bits(),
        Value::from_int(6).bits(),
        Value::EMPTY.bits(),
    ));
    assert_eq!(vm.val_to_rust_string(sl1), "world hello");
    let sl2 = Value::from_bits(jit_str_slice2_fast(
        vm_ptr,
        s.bits(),
        Value::from_int(-5).bits(),
        Value::from_int(-4).bits(),
    ));
    assert_eq!(sl2.as_str_id(), Some(vm.heap.ascii_char_sids[b'h' as usize]));
    // v0.8 `Utf16StrCache`: non-ASCII whole-string slice succeeds natively; mid-surrogate cut bails cleanly.
    assert_eq!(
        jit_str_slice2_fast(vm_ptr, u.bits(), Value::from_int(0).bits(), Value::EMPTY.bits()),
        u.bits()
    );
    let emoji = Value::from_str_id(vm.heap.alloc_str("😀a"));
    assert_eq!(
        jit_str_slice2_fast(vm_ptr, emoji.bits(), Value::from_int(0).bits(), Value::from_int(1).bits()),
        Value::EMPTY.bits()
    );
    assert_eq!(
        jit_str_slice2_fast(vm_ptr, s.bits(), plain.bits(), Value::EMPTY.bits()),
        Value::EMPTY.bits()
    );

    // 3. `jit_str_char_code_at_method_fast`
    assert_eq!(
        Value::from_bits(jit_str_char_code_at_method_fast(
            vm_ptr,
            s.bits(),
            Value::EMPTY.bits()
        ))
        .as_int(),
        Some(b'h' as i32)
    );
    assert_eq!(
        Value::from_bits(jit_str_char_code_at_method_fast(
            vm_ptr,
            s.bits(),
            Value::from_int(6).bits()
        ))
        .as_int(),
        Some(b'w' as i32)
    );
    assert_eq!(
        jit_str_char_code_at_method_fast(vm_ptr, s.bits(), Value::from_int(99).bits()),
        Value::NAN.bits()
    );
    // v0.8 `Utf16StrCache`: non-ASCII `charCodeAt` succeeds natively; non-int index still bails.
    assert_eq!(
        Value::from_bits(jit_str_char_code_at_method_fast(
            vm_ptr,
            u.bits(),
            Value::from_int(0).bits()
        ))
        .as_int(),
        Some(b'c' as i32)
    );
    assert_eq!(
        Value::from_bits(jit_str_char_code_at_method_fast(
            vm_ptr,
            u.bits(),
            Value::from_int(3).bits()
        ))
        .as_int(),
        Some(0xE9)
    );
    assert_eq!(
        jit_str_char_code_at_method_fast(vm_ptr, u.bits(), plain.bits()),
        Value::EMPTY.bits()
    );

    // 4. `jit_str_index_of_from_fast`
    assert_eq!(
        Value::from_bits(jit_str_index_of_from_fast(
            vm_ptr,
            s.bits(),
            needle_hello.bits(),
            Value::EMPTY.bits()
        ))
        .as_int(),
        Some(0)
    );
    assert_eq!(
        Value::from_bits(jit_str_index_of_from_fast(
            vm_ptr,
            s.bits(),
            needle_hello.bits(),
            Value::from_int(1).bits()
        ))
        .as_int(),
        Some(12)
    );
    assert_eq!(
        Value::from_bits(jit_str_index_of_from_fast(
            vm_ptr,
            s.bits(),
            needle_empty.bits(),
            Value::from_int(99).bits()
        ))
        .as_int(),
        Some(17)
    );
    assert_eq!(
        Value::from_bits(jit_str_index_of_from_fast(
            vm_ptr,
            s.bits(),
            needle_utf.bits(),
            Value::from_int(0).bits()
        ))
        .as_int(),
        Some(-1)
    );
    // v0.8 `Utf16StrCache`: non-ASCII `indexOf` succeeds natively with exact UTF-16 index (`5`); non-str needle bails.
    assert_eq!(
        Value::from_bits(jit_str_index_of_from_fast(
            vm_ptr,
            u.bits(),
            needle_world.bits(),
            Value::from_int(0).bits()
        ))
        .as_int(),
        Some(5)
    );
    assert_eq!(
        jit_str_index_of_from_fast(vm_ptr, u.bits(), plain.bits(), Value::from_int(0).bits()),
        Value::EMPTY.bits()
    );

    // 5. `jit_str_starts_with_pos_fast`
    assert_eq!(
        jit_str_starts_with_pos_fast(vm_ptr, s.bits(), needle_hello.bits(), Value::EMPTY.bits()),
        Value::TRUE.bits()
    );
    assert_eq!(
        jit_str_starts_with_pos_fast(vm_ptr, s.bits(), needle_world.bits(), Value::from_int(6).bits()),
        Value::TRUE.bits()
    );
    assert_eq!(
        jit_str_starts_with_pos_fast(vm_ptr, s.bits(), needle_empty.bits(), Value::from_int(99).bits()),
        Value::TRUE.bits()
    );
    assert_eq!(
        jit_str_starts_with_pos_fast(vm_ptr, s.bits(), re.bits(), Value::from_int(0).bits()),
        Value::EMPTY.bits()
    );
    // v0.8 `Utf16StrCache`: non-ASCII `startsWith` succeeds natively at UTF-16 offset `5`.
    assert_eq!(
        jit_str_starts_with_pos_fast(vm_ptr, u.bits(), needle_world.bits(), Value::from_int(5).bits()),
        Value::TRUE.bits()
    );

    // 6. `jit_regexp_exec_fast`
    let m1 = Value::from_bits(jit_regexp_exec_fast(vm_ptr, re.bits(), s.bits()));
    assert!(m1.is_obj());
    let m1_oid = m1.as_obj_id().unwrap();
    let m1_aid = vm.heap.objects[m1_oid as usize].extra as usize;
    assert_eq!(vm.val_to_rust_string(vm.heap.arrays[m1_aid][0]), "hello");
    let m2 = Value::from_bits(jit_regexp_exec_fast(vm_ptr, re.bits(), s.bits()));
    let m2_aid = vm.heap.objects[m2.as_obj_id().unwrap() as usize].extra as usize;
    assert_eq!(vm.val_to_rust_string(vm.heap.arrays[m2_aid][0]), "world");
    // Bailouts: `d` flag, named group, non-ASCII string, non-RegExp
    assert_eq!(
        jit_regexp_exec_fast(vm_ptr, re_d.bits(), s.bits()),
        Value::EMPTY.bits()
    );
    assert_eq!(
        jit_regexp_exec_fast(vm_ptr, re_named.bits(), s.bits()),
        Value::EMPTY.bits()
    );
    assert_eq!(
        jit_regexp_exec_fast(vm_ptr, re.bits(), u.bits()),
        Value::EMPTY.bits()
    );
    assert_eq!(
        jit_regexp_exec_fast(vm_ptr, plain.bits(), s.bits()),
        Value::EMPTY.bits()
    );

    // 7. `jit_array_pop_fast`
    assert_eq!(
        Value::from_bits(jit_array_pop_fast(vm_ptr, arr.bits())).as_int(),
        Some(30)
    );
    assert_eq!(
        Value::from_bits(jit_array_pop_fast(vm_ptr, arr.bits())).as_int(),
        Some(20)
    );
    assert_eq!(
        Value::from_bits(jit_array_pop_fast(vm_ptr, arr.bits())).as_int(),
        Some(10)
    );
    assert_eq!(jit_array_pop_fast(vm_ptr, arr.bits()), Value::UNDEFINED.bits());
    // Bailouts: hole at end, frozen array, non-array
    assert_eq!(jit_array_pop_fast(vm_ptr, hole_arr.bits()), Value::EMPTY.bits());
    assert_eq!(jit_array_pop_fast(vm_ptr, frozen_arr.bits()), Value::EMPTY.bits());
    assert_eq!(jit_array_pop_fast(vm_ptr, plain.bits()), Value::EMPTY.bits());

    // 8. `jit_object_keys_fast` & `jit_reflect_own_keys_fast`
    let ok = Value::from_bits(jit_object_keys_fast(vm_ptr, plain.bits()));
    let rok = Value::from_bits(jit_reflect_own_keys_fast(vm_ptr, plain.bits()));
    assert!(ok.is_obj() && rok.is_obj());
    let ok_aid = vm.heap.objects[ok.as_obj_id().unwrap() as usize].extra as usize;
    let rok_aid = vm.heap.objects[rok.as_obj_id().unwrap() as usize].extra as usize;
    assert_eq!(vm.heap.arrays[ok_aid].len(), 3);
    assert_eq!(vm.heap.arrays[rok_aid].len(), 3);
    assert_eq!(vm.val_to_rust_string(vm.heap.arrays[ok_aid][0]), "a");
    assert_eq!(vm.val_to_rust_string(vm.heap.arrays[rok_aid][2]), "c");
    // Bailouts: meta obj, proxy, primitive
    assert_eq!(jit_object_keys_fast(vm_ptr, meta_obj.bits()), Value::EMPTY.bits());
    assert_eq!(jit_reflect_own_keys_fast(vm_ptr, proxy.bits()), Value::EMPTY.bits());
    assert_eq!(jit_object_keys_fast(vm_ptr, s.bits()), Value::EMPTY.bits());

    // 9. `jit_map_get_fast` & `jit_set_has_fast`
    assert_eq!(
        Value::from_bits(jit_map_get_fast(vm_ptr, map.bits(), k1.bits())).as_int(),
        Some(111)
    );
    assert_eq!(
        jit_set_has_fast(vm_ptr, set.bits(), s1.bits()),
        Value::TRUE.bits()
    );
    assert_eq!(
        jit_map_get_fast(vm_ptr, plain.bits(), k1.bits()),
        Value::EMPTY.bits()
    );
    assert_eq!(
        jit_set_has_fast(vm_ptr, plain.bits(), s1.bits()),
        Value::EMPTY.bits()
    );
}

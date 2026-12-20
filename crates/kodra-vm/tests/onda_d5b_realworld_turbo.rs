use kodra_vm::heap::{
    ArrayHeader, JsObject, JsStr, TypedArrayHeader, FLAG_HAS_OWN_META,
};
use kodra_vm::jit_fastpaths::{
    jit_array_includes1_fast, jit_array_index_of1_fast, jit_array_push1_fast,
    jit_array_slice_fast, jit_object_assign2_fast, jit_object_create1_fast,
    jit_object_entries_fast, jit_object_has_own_fast, jit_object_keys_fast,
    jit_object_spread_fast, jit_object_values_fast, jit_reflect_own_keys_fast,
    jit_str_match_fast, jit_str_replace_fast, jit_str_split1_fast, jit_str_substring_fast,
};
use kodra_vm::shape::Shape;
use kodra_vm::{Value, Vm};

fn global_val(vm: &mut Vm, name: &str) -> Value {
    let atom = vm.interner.intern(name);
    vm.get_global(atom).expect("global must exist")
}

#[test]
fn onda_d5b_struct_sizes_and_vm_fast_header_invariants() {
    assert_eq!(std::mem::size_of::<JsObject>(), 64);
    assert_eq!(std::mem::size_of::<ArrayHeader>(), 16);
    assert_eq!(std::mem::size_of::<TypedArrayHeader>(), 16);
    assert_eq!(std::mem::size_of::<JsStr>(), 24);
    assert!(std::mem::size_of::<Shape>() <= 96);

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
}

#[test]
fn onda_d5b_regexp_match_shape_direct_alloc_gc_and_checkpoint() {
    let mut vm = Vm::new();
    assert_ne!(vm.regexp_match_shape_id, 0);
    assert_eq!(vm.regexp_match_shape_id, vm.heap.regexp_match_shape);

    let out = vm
        .eval(
            r#"
            globalThis.__m1 = /a(b)?/.exec("zzabzz");
            globalThis.__m2 = /(?<word>[a-z]+)-(?<num>\d+)/.exec("pre foo-42 post");
            globalThis.__m3 = /(a)(?<k>b)/d.exec("xaby");

            const dIdx = Object.getOwnPropertyDescriptor(__m1, "index");
            const dInp = Object.getOwnPropertyDescriptor(__m1, "input");
            const dGrp = Object.getOwnPropertyDescriptor(__m1, "groups");

            [
                Array.isArray(__m1),
                __m1.length,
                __m1[0],
                __m1[1],
                __m1.index,
                __m1.input,
                __m1.groups === undefined,
                Object.keys(__m1).join(","),
                dIdx.writable && dIdx.enumerable && dIdx.configurable && dIdx.value === 2,
                dInp.writable && dInp.enumerable && dInp.configurable && dInp.value === "zzabzz",
                dGrp.writable && dGrp.enumerable && dGrp.configurable && dGrp.value === undefined,
                __m2[0],
                __m2.index,
                __m2.groups.word,
                __m2.groups.num,
                Object.getPrototypeOf(__m2.groups) === null,
                __m3.indices[0].join(":"),
                __m3.indices[1].join(":"),
                __m3.indices[2].join(":"),
                __m3.indices.groups.k.join(":"),
            ].join("|")
            "#,
        )
        .expect("regexp match eval");

    assert_eq!(
        vm.val_to_rust_string(out),
        "true|2|ab|b|2|zzabzz|true|0,1,index,input,groups|true|true|true|foo-42|4|foo|42|true|1:3|1:2|2:3|2:3"
    );

    // Confirm zero-transition direct match shape on non-hasIndices matches
    let m1_oid = global_val(&mut vm, "__m1").as_obj_id().unwrap();
    let m2_oid = global_val(&mut vm, "__m2").as_obj_id().unwrap();
    assert_eq!(vm.heap.objects[m1_oid as usize].shape, vm.regexp_match_shape_id);
    assert_eq!(vm.heap.objects[m2_oid as usize].shape, vm.regexp_match_shape_id);
    assert_eq!(vm.heap.objects[m1_oid as usize].slot_len, 3);

    // BaseRuntimeImage preserves `regexp_match_shape_id`
    let img = vm.capture_base_image();
    let mut vm2 = Vm::from_base_image(&img);
    assert_eq!(vm2.regexp_match_shape_id, vm.regexp_match_shape_id);

    // RequestCheckpoint + GC safety
    let ckpt = vm2.capture_request_checkpoint();
    let r1 = vm2
        .eval(
            r#"
            let sum = 0;
            const re = /\b([a-z]+)\b/g;
            const text = "alpha beta gamma delta epsilon";
            for (let k = 0; k < 200; k++) {
                re.lastIndex = 0;
                let m;
                while ((m = re.exec(text)) !== null) {
                    sum += m.index + m[1].length;
                }
            }
            sum
            "#,
        )
        .expect("post-ckpt exec");
    vm2.collect_garbage();
    vm2.restore_request_checkpoint(&ckpt);
    assert_eq!(vm2.regexp_match_shape_id, vm2.heap.regexp_match_shape);
    let r2 = vm2
        .eval(
            r#"
            const m = /beta/.exec("alpha beta gamma");
            m[0] + ":" + m.index + ":" + m.input + ":" + (m.groups === undefined)
            "#,
        )
        .expect("post-restore exec");
    assert_eq!(r1.as_int(), Some(200 * (0 + 5 + 6 + 4 + 11 + 5 + 17 + 5 + 23 + 7)));
    assert_eq!(vm2.val_to_rust_string(r2), "beta:6:alpha beta gamma:true");
}

#[test]
fn onda_d5b_shape_non_enumerable_keys_values_entries_for_in_spread_assign_and_gc() {
    let mut vm = Vm::new();
    let res = vm
        .eval(
            r#"
            function makeZodInline(a, b, c) {
                const o = { a, b, c };
                Object.defineProperty(o, "_zod", {
                    value: { tag: "inline" },
                    enumerable: false,
                    writable: true,
                    configurable: true,
                });
                return o;
            }
            function makeZodOverflow() {
                const o = { k0: 0, k1: 1, k2: 2, k3: 3, k4: 4, k5: 5, k6: 6, k7: 7 };
                Object.defineProperty(o, "_zod", {
                    value: { tag: "overflow" },
                    enumerable: false,
                    writable: true,
                    configurable: true,
                });
                o.k8 = 8;
                return o;
            }
            globalThis.__zi = makeZodInline(10, 20, 30);
            globalThis.__zo = makeZodOverflow();

            const fi1 = [];
            for (const k in __zi) fi1.push(k);
            const fi2 = [];
            for (const k in __zo) fi2.push(k);

            const sp1 = { ...__zi };
            const sp2 = { ...__zo };
            const as1 = Object.assign({}, __zi);
            const as2 = Object.assign({ pre: 99 }, __zo);

            [
                Object.keys(__zi).join(","),
                Object.values(__zi).join(","),
                Object.entries(__zi).map(([k, v]) => k + ":" + v).join(","),
                Reflect.ownKeys(__zi).join(","),
                fi1.join(","),
                Object.keys(sp1).join(",") + "|" + ("_zod" in sp1),
                Object.keys(as1).join(",") + "|" + ("_zod" in as1),
                Object.keys(__zo).join(","),
                Object.values(__zo).join(","),
                Object.entries(__zo).map(([k, v]) => k + "=" + v).join(","),
                Reflect.ownKeys(__zo).join(","),
                fi2.join(","),
                Object.keys(sp2).join(",") + "|" + sp2.k8 + "|" + ("_zod" in sp2),
                Object.keys(as2).join(",") + "|" + as2.pre + "|" + as2.k8 + "|" + ("_zod" in as2),
            ].join(" || ")
            "#,
        )
        .expect("zod non-enum eval");

    assert_eq!(
        vm.val_to_rust_string(res),
        [
            "a,b,c",
            "10,20,30",
            "a:10,b:20,c:30",
            "a,b,c,_zod",
            "a,b,c",
            "a,b,c|false",
            "a,b,c|false",
            "k0,k1,k2,k3,k4,k5,k6,k7,k8",
            "0,1,2,3,4,5,6,7,8",
            "k0=0,k1=1,k2=2,k3=3,k4=4,k5=5,k6=6,k7=7,k8=8",
            "k0,k1,k2,k3,k4,k5,k6,k7,_zod,k8",
            "k0,k1,k2,k3,k4,k5,k6,k7,k8",
            "k0,k1,k2,k3,k4,k5,k6,k7,k8|8|false",
            "pre,k0,k1,k2,k3,k4,k5,k6,k7,k8|99|8|false",
        ]
        .join(" || ")
    );

    // Verify `_zod` lives purely in `Shape` (ZERO `FLAG_HAS_OWN_META`) and hit ALL 3 caches!
    let zi_val = global_val(&mut vm, "__zi");
    let zo_val = global_val(&mut vm, "__zo");
    let zi_oid = zi_val.as_obj_id().unwrap();
    let zo_oid = zo_val.as_obj_id().unwrap();
    assert_eq!(vm.heap.objects[zi_oid as usize].flags & FLAG_HAS_OWN_META, 0);
    assert_eq!(vm.heap.objects[zo_oid as usize].flags & FLAG_HAS_OWN_META, 0);
    let zi_sh = vm.heap.objects[zi_oid as usize].shape;
    let zo_sh = vm.heap.objects[zo_oid as usize].shape;
    assert!(vm.heap.shapes.get(zi_sh).has_non_enumerable());
    assert!(vm.heap.shapes.get(zo_sh).has_non_enumerable());
    assert!(vm.heap.shape_enum_keys_cache.contains_key(&zi_sh));
    assert!(vm.heap.shape_enum_keys_cache.contains_key(&zo_sh));
    assert!(vm.heap.shape_keys_cache.contains_key(&zi_sh));
    assert!(vm.heap.shape_keys_cache.contains_key(&zo_sh));
    assert!(vm.heap.shape_own_keys_cache.contains_key(&zi_sh));
    assert!(vm.heap.shape_own_keys_cache.contains_key(&zo_sh));

    // Direct C-ABI JIT fast paths MUST hit (not return Value::EMPTY!) on `_zod` shapes!
    let jk = Value::from_bits(jit_object_keys_fast(&mut vm, zo_val.bits()));
    assert_ne!(jk, Value::EMPTY);
    let jv = Value::from_bits(jit_object_values_fast(&mut vm, zo_val.bits()));
    assert_ne!(jv, Value::EMPTY);
    let je = Value::from_bits(jit_object_entries_fast(&mut vm, zo_val.bits()));
    assert_ne!(je, Value::EMPTY);
    let jr = Value::from_bits(jit_reflect_own_keys_fast(&mut vm, zo_val.bits()));
    assert_ne!(jr, Value::EMPTY);
    assert_eq!(vm.array_slice(jk).unwrap().len(), 9);
    assert_eq!(vm.array_slice(jv).unwrap().len(), 9);
    assert_eq!(vm.array_slice(je).unwrap().len(), 9);
    assert_eq!(vm.array_slice(jr).unwrap().len(), 10);

    // Direct C-ABI spread & assign2 on `_zod` overflow shape
    let dst_sp = Value::from_obj_id(vm.heap.alloc_plain_obj());
    assert_eq!(
        jit_object_spread_fast(&mut vm, dst_sp.bits(), zo_val.bits()),
        Value::UNDEFINED.bits()
    );
    let dst_as = Value::from_obj_id(vm.heap.alloc_plain_obj());
    assert_eq!(
        jit_object_assign2_fast(&mut vm, dst_as.bits(), zo_val.bits()),
        dst_as.bits()
    );
    let zod_atom = vm.interner.intern("_zod");
    let k8_atom = vm.interner.intern("k8");
    assert!(vm.heap.get_own_prop(dst_sp.as_obj_id().unwrap(), zod_atom).is_none());
    assert_eq!(
        vm.heap.get_own_prop(dst_sp.as_obj_id().unwrap(), k8_atom),
        Some(Value::from_int(8))
    );
    assert!(vm.heap.get_own_prop(dst_as.as_obj_id().unwrap(), zod_atom).is_none());
    assert_eq!(
        vm.heap.get_own_prop(dst_as.as_obj_id().unwrap(), k8_atom),
        Some(Value::from_int(8))
    );

    // GC preserves `shape_enum_keys_cache` cleanly
    vm.collect_garbage();
    assert!(vm.heap.shape_enum_keys_cache.contains_key(&zi_sh));
    assert!(vm.heap.shape_enum_keys_cache.contains_key(&zo_sh));
    let post = vm
        .eval(r#"Object.keys(__zo).length + "|" + Object.entries(__zi)[2][1]"#)
        .unwrap();
    assert_eq!(vm.val_to_rust_string(post), "9|30");
}

#[test]
fn onda_d5b_reflect_construct_base_and_derived_class_constructors() {
    let mut vm = Vm::new();
    let out = vm
        .eval(
            r#"
            class Base {
                constructor(x) {
                    this.x = x;
                    this.nt = new.target;
                }
            }
            class Sub extends Base {
                constructor(x, y) {
                    super(x);
                    this.y = y;
                    this.subNt = new.target;
                }
            }
            class GrandSub extends Sub {
                constructor(x, y, z) {
                    super(x, y);
                    this.z = z;
                }
            }
            class CustomTarget {}
            function NonObjProto() {}
            NonObjProto.prototype = 42;

            class MyArr extends Array {
                constructor(...items) {
                    super(...items);
                    this.tag = "arr";
                }
            }

            const b1 = Reflect.construct(Base, [7]);
            const b2 = Reflect.construct(Base, [8], CustomTarget);
            const b3 = Reflect.construct(Base, [9], NonObjProto);
            const s1 = Reflect.construct(Sub, [10, 20]);
            const s2 = Reflect.construct(Sub, [11, 22], CustomTarget);
            const g1 = Reflect.construct(GrandSub, [1, 2, 3], CustomTarget);
            const a1 = Reflect.construct(MyArr, [4, 5, 6]);

            let baseThrew = false;
            try { Base(1); } catch (e) { baseThrew = e instanceof TypeError; }
            let subThrew = false;
            try { Sub(1, 2); } catch (e) { subThrew = e instanceof TypeError; }

            [
                b1 instanceof Base && b1.x === 7 && b1.nt === Base,
                b2 instanceof CustomTarget && !(b2 instanceof Base) && b2.x === 8 && b2.nt === CustomTarget,
                Object.getPrototypeOf(b3) === Object.prototype && b3.x === 9 && b3.nt === NonObjProto,
                s1 instanceof Sub && s1 instanceof Base && s1.x === 10 && s1.y === 20 && s1.nt === Sub && s1.subNt === Sub,
                s2 instanceof CustomTarget && Object.getPrototypeOf(s2) === CustomTarget.prototype && s2.x === 11 && s2.y === 22 && s2.nt === CustomTarget && s2.subNt === CustomTarget,
                g1 instanceof CustomTarget && g1.x === 1 && g1.y === 2 && g1.z === 3 && g1.nt === CustomTarget,
                Array.isArray(a1) && a1 instanceof MyArr && a1.length === 3 && a1[2] === 6 && a1.tag === "arr",
                baseThrew,
                subThrew,
            ].join("|")
            "#,
        )
        .expect("Reflect.construct derived classes eval");

    assert_eq!(
        vm.val_to_rust_string(out),
        "true|true|true|true|true|true|true|true|true"
    );
}

#[test]
fn onda_d5b_cow_push_unicode_substring_replace_match_split_and_new_jit_fastpaths() {
    let mut vm = Vm::new();

    // 1. CoW empty array single-step push + growth
    let empty_oid = vm.heap.alloc_empty_array();
    assert_eq!(
        vm.heap.objects[empty_oid as usize].extra,
        kodra_vm::heap::EMPTY_ARRAY_HEADER_ID
    );
    let arr_v = Value::from_obj_id(empty_oid);
    for i in 1..=10i32 {
        let len_bits = jit_array_push1_fast(&mut vm, arr_v.bits(), Value::from_int(i * 10).bits());
        assert_eq!(Value::from_bits(len_bits), Value::from_int(i));
    }
    assert_ne!(
        vm.heap.objects[empty_oid as usize].extra,
        kodra_vm::heap::EMPTY_ARRAY_HEADER_ID
    );
    assert_eq!(vm.array_slice(arr_v).unwrap().len(), 10);
    assert_eq!(vm.array_slice(arr_v).unwrap()[0], Value::from_int(10));
    assert_eq!(vm.array_slice(arr_v).unwrap()[9], Value::from_int(100));

    // 2. Direct array includes / indexOf / slice fast paths
    assert_eq!(
        jit_array_includes1_fast(&vm, arr_v.bits(), Value::from_int(50).bits()),
        Value::TRUE.bits()
    );
    assert_eq!(
        jit_array_includes1_fast(&vm, arr_v.bits(), Value::from_int(999).bits()),
        Value::FALSE.bits()
    );
    assert_eq!(
        jit_array_index_of1_fast(&vm, arr_v.bits(), Value::from_int(50).bits()),
        Value::from_int(4).bits()
    );
    let sliced = Value::from_bits(jit_array_slice_fast(
        &mut vm,
        arr_v.bits(),
        Value::from_int(2).bits(),
        Value::from_int(5).bits(),
    ));
    assert_eq!(
        vm.array_slice(sliced).unwrap(),
        &[Value::from_int(30), Value::from_int(40), Value::from_int(50)]
    );

    // 3. Unicode + ASCII `jit_str_substring_fast`, `jit_str_replace_fast`, `jit_str_match_fast`, `jit_str_split1_fast`
    let uni_s = Value::from_str_id(vm.heap.alloc_str("Kodra — Part 1 🚀 ok"));
    let sub1 = Value::from_bits(jit_str_substring_fast(
        &mut vm,
        uni_s.bits(),
        Value::from_int(6).bits(),
        Value::from_int(14).bits(),
    ));
    assert_eq!(vm.val_to_rust_string(sub1), "— Part 1");

    let padded = Value::from_str_id(vm.heap.alloc_str(
        "    leading spaces followed by a long markdown paragraph that exceeds 48 bytes cleanly\n\n\n",
    ));
    let rx_lead = vm.eval("/^ +/").unwrap();
    let rx_trail = vm.eval("/\\n+$/").unwrap();
    let empty_s = Value::from_str_id(0);
    let trimmed_l = Value::from_bits(jit_str_replace_fast(
        &mut vm,
        padded.bits(),
        rx_lead.bits(),
        empty_s.bits(),
    ));
    let trimmed_b = Value::from_bits(jit_str_replace_fast(
        &mut vm,
        trimmed_l.bits(),
        rx_trail.bits(),
        empty_s.bits(),
    ));
    assert_eq!(
        vm.val_to_rust_string(trimmed_b),
        "leading spaces followed by a long markdown paragraph that exceeds 48 bytes cleanly"
    );

    let rx_words = vm.eval("/[a-z]+/g").unwrap();
    let m_arr = Value::from_bits(jit_str_match_fast(
        &mut vm,
        Value::from_str_id(vm.heap.alloc_str("one 2 two 3 three")).bits(),
        rx_words.bits(),
    ));
    assert_eq!(vm.array_slice(m_arr).unwrap().len(), 3);

    let sp_arr = Value::from_bits(jit_str_split1_fast(
        &mut vm,
        Value::from_str_id(vm.heap.alloc_str("a\nb\nc\nd")).bits(),
        Value::from_str_id(vm.heap.alloc_str("\n")).bits(),
    ));
    assert_eq!(vm.array_slice(sp_arr).unwrap().len(), 4);

    // 4. ASCII callback replacer with captures & `Object.create` / `Object.hasOwn`
    let cb_out = vm
        .eval(
            r#"
            const r1 = "foo=12, bar=34".replace(/([a-z]+)=(\d+)/g, (m, k, v, off) => `${k}:${Number(v) * 2}@${off}`);
            const r2 = "no-digits".replace(/\d+/g, () => { throw new Error("must not run"); });
            const n = Object.create(null);
            n.alpha = 1;
            [r1, r2, Object.getPrototypeOf(n) === null, Object.hasOwn(n, "alpha"), Object.hasOwn(n, "beta")].join("|")
            "#,
        )
        .expect("callback replace + create/hasOwn eval");
    assert_eq!(
        vm.val_to_rust_string(cb_out),
        "foo:24@0, bar:68@8|no-digits|true|true|false"
    );

    // Direct C-ABI Object.create(null) + Object.hasOwn
    let c_null = Value::from_bits(jit_object_create1_fast(&mut vm, Value::NULL.bits()));
    assert_ne!(c_null, Value::EMPTY);
    let k_foo = Value::from_str_id(vm.heap.alloc_str("foo"));
    assert_eq!(
        jit_object_has_own_fast(&vm, c_null.bits(), k_foo.bits()),
        Value::FALSE.bits()
    );
    let a_foo = vm.interner.intern("foo");
    vm.heap.set_own_prop(c_null.as_obj_id().unwrap(), a_foo, Value::from_int(1));
    assert_eq!(
        jit_object_has_own_fast(&vm, c_null.bits(), k_foo.bits()),
        Value::TRUE.bits()
    );
}

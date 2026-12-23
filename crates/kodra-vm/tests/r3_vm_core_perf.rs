use kodra_vm::{SandboxConfig, Vm};

#[test]
fn r3_json_persistent_4way_parse_templates_and_stringify_cache_aba_safety() {
    // 1. Multi-shape objects at the same depth across repeated JSON.parse & JSON.stringify calls
    //    (exercises 4-way persistent template hits, partial prefix misses, escaped keys, and
    //    cross-call StringifyKeyCache + clean_shapes + EMA capacity sizing!)
    let mut vm1 = Vm::new();
    let r1 = vm1
        .eval(
            r#"
            const inputs = [
                '{"id":1,"kind":"api","user":{"name":"alice","role":"admin"},"items":[{"sku":"A1","qty":2,"price":500},{"sku":"B2","qty":1,"price":200}]}',
                '{"id":2,"kind":"webhook","meta":{"retry":3,"url":"https://x.test"},"items":[{"sku":"C3","qty":4,"price":150}]}',
                '{"id":3,"kind":"api","user":{"name":"bob","role":"ops"},"extra":true,"items":[{"sku":"D4","qty":1,"price":900,"note":"ok"}]}',
                '{"escaped\\nkey":42,"plain":7}',
                '{  "id" : 4 , "kind" : "pretty" , "user" : { "name" : "carol" , "role" : "dev" } }',
            ];
            let ok = true;
            for (let round = 0; round < 50; round++) {
                for (let i = 0; i < inputs.length; i++) {
                    const parsed = JSON.parse(inputs[i]);
                    const s1 = JSON.stringify(parsed);
                    const reparsed = JSON.parse(s1);
                    const s2 = JSON.stringify(reparsed);
                    if (s1 !== s2) ok = false;
                }
            }
            // Custom toJSON & non-enumerable properties must still bail out cleanly even after warm cache!
            const withToJson = { id: 1, kind: "api", toJSON() { return { custom: true }; } };
            const withHidden = { id: 1, kind: "api" };
            Object.defineProperty(withHidden, "secret", { value: 99, enumerable: false });
            [ok, JSON.stringify(withToJson), JSON.stringify(withHidden)].join("|")
            "#,
        )
        .expect("json persistent templates + stringify cache");
    assert_eq!(
        vm1.val_to_rust_string(r1),
        r#"true|{"custom":true}|{"id":1,"kind":"api"}"#
    );

    // 2. ABA safety across fresh sequential VMs + BaseRuntimeImage + RequestCheckpoint restores!
    let img = vm1.capture_base_image();
    let mut vm2 = Vm::from_base_image(&img);
    let ckpt = vm2.capture_request_checkpoint();
    let r2 = vm2
        .eval(
            r#"
            const a = JSON.parse('{"x":10,"y":20,"z":30}');
            const b = JSON.parse('{"alpha":1,"beta":2}');
            JSON.stringify(a) + "|" + JSON.stringify(b)
            "#,
        )
        .expect("vm2 before ckpt restore");
    assert_eq!(
        vm2.val_to_rust_string(r2),
        r#"{"x":10,"y":20,"z":30}|{"alpha":1,"beta":2}"#
    );
    vm2.restore_request_checkpoint(&ckpt);
    // Parse completely different keys in the restored checkpoint (shape IDs recycled/truncated!)
    let r3 = vm2
        .eval(
            r#"
            const c = JSON.parse('{"p":1,"q":2,"r":3}');
            const d = JSON.parse('{"x":99,"y":88,"z":77}');
            JSON.stringify(c) + "|" + JSON.stringify(d) + "|" + Object.keys(c).join(",")
            "#,
        )
        .expect("vm2 after ckpt restore");
    assert_eq!(
        vm2.val_to_rust_string(r3),
        r#"{"p":1,"q":2,"r":3}|{"x":99,"y":88,"z":77}|p,q,r"#
    );

    // 3. Brand-new independent VM must never observe stale shape IDs from vm1/vm2
    let mut vm3 = Vm::new();
    let r4 = vm3
        .eval(
            r#"
            const o = JSON.parse('{"id":7,"kind":"api","user":{"name":"zoe","role":"qa"}}');
            [o.id, o.kind, o.user.name, JSON.stringify(o)].join("|")
            "#,
        )
        .expect("fresh vm3 json parse");
    assert_eq!(
        vm3.val_to_rust_string(r4),
        r#"7|api|zoe|{"id":7,"kind":"api","user":{"name":"zoe","role":"qa"}}"#
    );
}

#[test]
fn r3_exec_object_spread_one_shot_clone_overflow_non_enum_and_edge_cases() {
    let mut vm = Vm::new();
    let res = vm
        .eval(
            r#"
            // 1. Clean inline (<=6) and overflow (>6, e.g. 9 fields like Zod payload) object spreads
            function spreadOverflow(ev, extra) {
                return { ...ev, calcTotal: extra };
            }
            const base = {
                eventId: "evt_1",
                tenant: "org_1",
                email: "a@b.c",
                plan: "growth",
                amountCents: 2500,
                currency: "USD",
                items: [1, 2],
                source: { kind: "api" },
                tag: "v1",
            };
            let sum = 0;
            let last;
            for (let i = 0; i < 600; i++) {
                last = spreadOverflow(base, i);
                sum += last.amountCents + last.calcTotal;
            }
            // Mutating spread copy must NOT mutate source's inline or overflow slots!
            last.tenant = "mutated";
            last.tag = "mutated_ov";
            const isolated = base.tenant === "org_1" && base.tag === "v1" && last.tag === "mutated_ov";

            // 2. Plain object with non-enumerable property (Fast path 2 via ShapeEnumKeys)
            const withHidden = { a: 1, b: 2, c: 3, d: 4, e: 5, f: 6, g: 7 };
            Object.defineProperty(withHidden, "secret", { value: 999, enumerable: false });
            let spreadHidden;
            for (let i = 0; i < 100; i++) {
                spreadHidden = { ...withHidden };
            }
            const hiddenOk = spreadHidden.a === 1
                && spreadHidden.g === 7
                && !("secret" in spreadHidden)
                && Object.keys(spreadHidden).join(",") === "a,b,c,d,e,f,g";

            // 3. Non-empty target `{ pre: 0, ...src, post: 9 }` (Fast path 3 stack atoms)
            const merged = { pre: 0, ...base, post: 9 };
            const mergedOk = merged.pre === 0 && merged.tag === "v1" && merged.post === 9;

            // 4. Non-writable / getter / symbol / custom-proto sources must keep exact ECMA-262 semantics!
            const sym = Symbol("k");
            const withSym = { a: 1, [sym]: 77 };
            const sSym = { ...withSym };
            const symOk = sSym.a === 1 && sSym[sym] === 77;

            let getterCalls = 0;
            const withGetter = { x: 1, get y() { getterCalls++; return 42; } };
            const sGet = { ...withGetter };
            const getOk = sGet.x === 1 && sGet.y === 42 && getterCalls === 1;

            const nonWritable = {};
            Object.defineProperty(nonWritable, "ro", { value: 5, writable: false, enumerable: true, configurable: false });
            const sRo = { ...nonWritable };
            sRo.ro = 88; // spread creates a normal writable data property!
            const roOk = sRo.ro === 88;

            const customProto = Object.create({ inherited: 123 });
            customProto.own = 456;
            const sProto = { ...customProto };
            const protoOk = sProto.own === 456 && !("inherited" in sProto) && Object.getPrototypeOf(sProto) === Object.prototype;

            [sum, isolated, hiddenOk, mergedOk, symOk, getOk, roOk, protoOk].join("|")
            "#,
        )
        .expect("object spread fast paths");
    // sum = 600*2500 + (599*600/2) = 1500000 + 179700 = 1679700
    assert_eq!(
        vm.val_to_rust_string(res),
        "1679700|true|true|true|true|true|true|true"
    );
}

#[test]
fn r3_remove_accessor_bloom_guard_and_medium_map_set_pool_and_mixed_churn_gc() {
    // 1. Accessor removal must still remove real own accessors AND leave non-accessor props untouched
    let mut vm = Vm::new();
    let acc_res = vm
        .eval(
            r#"
            const o = { a: 1 };
            let hits = 0;
            Object.defineProperty(o, "g", { get() { hits++; return 10; }, configurable: true });
            const before = o.g;
            delete o.g;
            const afterDel = o.g;
            Object.defineProperty(o, "g", { value: 55, writable: true, configurable: true });
            const afterRedef = o.g;
            [before, hits, afterDel === undefined, afterRedef].join(",")
            "#,
        )
        .expect("accessor remove");
    assert_eq!(vm.val_to_rust_string(acc_res), "10,1,true,55");

    // 2. Medium Map/Set churn (150..250 entries across multiple GC cycles, exercising 512-cap pooling)
    let map_res = vm
        .eval(
            r#"
            let total = 0;
            for (let r = 0; r < 60; r++) {
                const m = new Map();
                const s = new Set();
                for (let i = 0; i < 180; i++) {
                    const k = "key_" + i;
                    m.set(k, i + r);
                    s.add(k);
                }
                total += m.get("key_179") + s.size;
            }
            total
            "#,
        )
        .expect("medium map/set churn");
    // sum_{r=0..59} (179 + r + 180) = 60*359 + 59*60/2 = 21540 + 1770 = 23310
    assert_eq!(vm.val_to_rust_string(map_res), "23310");

    // 3. Mixed object+string churn scales nursery cleanly while sandboxed VM stays strictly bounded!
    let mut vm_sb = Vm::new();
    vm_sb.configure_sandbox(SandboxConfig {
        max_heap_bytes: Some(16 * 1024 * 1024),
        ..SandboxConfig::default()
    });
    let sb_res = vm_sb
        .eval(
            r#"
            let acc = 0;
            for (let i = 0; i < 30000; i++) {
                const o = { k: i, s: "mixed-churn-payload-" + i + "-abcdef" };
                acc += o.s.length & 7;
            }
            acc
            "#,
        )
        .expect("sandboxed mixed churn");
    assert!(vm_sb.gc_threshold <= 524_288);
    assert!(vm_sb.val_to_rust_string(sb_res).parse::<i64>().unwrap() > 0);
}

#[test]
fn r3_bytecode_compiler_o1_local_map_shadowing_closures_and_max_local_end() {
    let mut vm = Vm::new();
    // Exercise > 24 locals in outer scope (triggers lazy `local_map` materialization!),
    // triple-nested shadowing of `x` across block scopes + closure captures + var redeclaration!
    let res = vm
        .eval(
            r#"
            function largeScopeTest() {
                var v0=0,v1=1,v2=2,v3=3,v4=4,v5=5,v6=6,v7=7,v8=8,v9=9;
                let l0=10,l1=11,l2=12,l3=13,l4=14,l5=15,l6=16,l7=17,l8=18,l9=19;
                const x = 100;
                const readOuter = () => x + l9 + v9;
                let inner1, inner2, innerFn;
                {
                    let x = 200;
                    const readMid = () => x + l5;
                    {
                        let x = 300;
                        inner2 = x;
                        innerFn = () => x + readMid() + readOuter();
                    }
                    inner1 = x + readMid();
                }
                var v0 = 50; // var re-declaration at scope_depth 0 reuses same slot
                const afterBlocks = x + v0 + l0 + v1 + v2 + v3 + v4 + v5 + v6 + v7 + v8 + l1 + l2 + l3 + l4 + l6 + l7 + l8;
                return [readOuter(), inner1, inner2, innerFn(), afterBlocks].join(",");
            }
            largeScopeTest()
            "#,
        )
        .expect("large scope shadowing");
    // readOuter = 100 + 19 + 9 = 128
    // readMid = 200 + 15 = 215 -> inner1 = 200 + 215 = 415
    // inner2 = 300
    // innerFn = 300 + 215 + 128 = 643
    // afterBlocks = 100 + 50 + 10 + (1+2+3+4+5+6+7+8=36) + (11+12+13+14+16+17+18=101) = 297
    assert_eq!(vm.val_to_rust_string(res), "128,415,300,643,297");
}

use kodra_vm::heap::{
    JsStr, FLAG_ARGUMENTS, FLAG_HAS_OWN_META, INLINE_SLOTS, JS_STR_SLICE_MIN_LEN, NO_OVERFLOW,
};
use kodra_vm::jit_fastpaths::{
    jit_array_is_array_fast, jit_array_push1_fast, jit_construct_fill_ic, jit_instanceof_fill_ic,
    jit_new_array_fast, jit_object_spread_fast, jit_regexp_test_fast, ConstructIcCell,
    InstanceofIcCell,
};
use kodra_vm::{ObjKind, SandboxConfig, Value, Vm, JIT_EXCEPTION_BITS};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

// ============================================================================
// 1. Zero-Copy `JsStrSliceRepr` (`0xFE`) Tests
// ============================================================================

#[test]
fn v061_js_str_slice_basic_nested_depth1_clone_eq_and_map_parity() {
    let mut vm = Vm::new();
    let res = vm
        .eval(
            r#"
            const root = "HEADER:" + "0123456789abcdef".repeat(64) + ":FOOTER";
            const s1 = root.slice(7, 800);
            const s2 = s1.slice(16, 400);
            const s3 = s2.substring(10, 200);
            const padded = "   \t\n  " + root + "  \r\n ";
            const t_both = padded.trim();
            const t_start = padded.trimStart();
            const t_end = padded.trimEnd();
            const short20 = root.slice(7, 27);
            const short30 = root.slice(7, 37);
            const mid40 = root.slice(7, 47);

            // Map & Set lookup parity between zero-copy slice and materialized string
            const mat = ("X" + s3).slice(1); // different backing buffer, identical content
            const m = new Map();
            m.set(s3, 777);
            const set = new Set([s3]);
            const mapHit = m.get(mat) === 777 && m.has(mat) && set.has(mat);

            // >= 25B zero-copy 0xFE slices match materialized literals in Map/Set via content hash!
            const mShort = new Map([[short30, 99]]);
            const shortHit = mShort.get("0123456789abcdef0123456789abcd") === 99;

            globalThis.__root = root;
            globalThis.__s1 = s1;
            globalThis.__s2 = s2;
            globalThis.__s3 = s3;
            globalThis.__padded = padded;
            globalThis.__t_both = t_both;
            globalThis.__t_start = t_start;
            globalThis.__t_end = t_end;
            globalThis.__short20 = short20;
            globalThis.__short30 = short30;
            globalThis.__mid40 = mid40;
            [
                s1.length,
                s2.length,
                s3.length,
                t_both === root,
                t_start === root + "  \r\n ",
                t_end === "   \t\n  " + root,
                mapHit,
                shortHit,
            ].join(",")
            "#,
        )
        .expect("js_str_slice eval");

    assert_eq!(vm.val_to_rust_string(res), "793,384,190,true,true,true,true,true");

    let get_sid = |vm: &mut Vm, name: &str| -> u32 {
        let atom = vm.interner.intern(name);
        vm.heap
            .get_own_prop(vm.global_obj, atom)
            .unwrap()
            .as_str_id()
            .unwrap()
    };

    let root_sid = get_sid(&mut vm, "__root");
    let s1_sid = get_sid(&mut vm, "__s1");
    let s2_sid = get_sid(&mut vm, "__s2");
    let s3_sid = get_sid(&mut vm, "__s3");
    let padded_sid = get_sid(&mut vm, "__padded");
    let t_both_sid = get_sid(&mut vm, "__t_both");
    let t_start_sid = get_sid(&mut vm, "__t_start");
    let t_end_sid = get_sid(&mut vm, "__t_end");
    let short20_sid = get_sid(&mut vm, "__short20");
    let short30_sid = get_sid(&mut vm, "__short30");
    let mid40_sid = get_sid(&mut vm, "__mid40");

    assert!(vm.heap.strings[root_sid as usize].is_heap());
    assert!(vm.heap.strings[root_sid as usize].heap_bytes() >= 1000);

    // Every >= 48B slice is 0xFE with depth-1 owner pinning to `root_sid` and 0 own heap_bytes!
    for sid in [s1_sid, s2_sid, s3_sid] {
        let js = &vm.heap.strings[sid as usize];
        assert!(js.is_slice(), "expected 0xFE slice for len={}", js.len());
        assert!(!js.is_heap());
        assert!(!js.is_inline());
        assert_eq!(js.heap_bytes(), 0);
        assert_eq!(
            js.slice_owner_sid(),
            Some(root_sid),
            "nested slice must pin depth-1 root, never intermediate slice"
        );
    }

    // trim / trimStart / trimEnd on > 48B heap string produce 0xFE slices pointing to `padded_sid`
    for sid in [t_both_sid, t_start_sid, t_end_sid] {
        let js = &vm.heap.strings[sid as usize];
        assert!(js.is_slice(), "expected trim result to be 0xFE slice");
        assert_eq!(js.slice_owner_sid(), Some(padded_sid));
        assert_eq!(js.heap_bytes(), 0);
    }

    // < 25B slices stay inline (NOT 0xFE); 25..=47B slices (30B, 40B) are now zero-copy 0xFE slices!
    assert!(!vm.heap.strings[short20_sid as usize].is_slice());
    assert!(vm.heap.strings[short20_sid as usize].is_inline());
    assert!(vm.heap.strings[short20_sid as usize].len() < JS_STR_SLICE_MIN_LEN);
    assert!(vm.heap.strings[short30_sid as usize].is_slice());
    assert_eq!(
        vm.heap.strings[short30_sid as usize].slice_owner_sid(),
        Some(root_sid)
    );
    assert!(vm.heap.strings[mid40_sid as usize].is_slice());
    assert_eq!(
        vm.heap.strings[mid40_sid as usize].slice_owner_sid(),
        Some(root_sid)
    );

    // Clone on 0xFE materializes an owned 0xFF JsStr; PartialEq + Hash match across 0xFE and 0xFF!
    let slice_ref = &vm.heap.strings[s3_sid as usize];
    let owned_clone: JsStr = slice_ref.clone();
    assert!(owned_clone.is_heap(), "Clone of 0xFE must materialize owned 0xFF");
    assert!(!owned_clone.is_slice());
    assert_eq!(owned_clone, *slice_ref);
    assert_eq!(*slice_ref, owned_clone);
    assert_eq!(owned_clone.as_str(), slice_ref.as_str());

    let mut h1 = DefaultHasher::new();
    let mut h2 = DefaultHasher::new();
    slice_ref.hash(&mut h1);
    owned_clone.hash(&mut h2);
    assert_eq!(h1.finish(), h2.finish());

    // Slice-to-slice equality
    let s3_dup_sid = vm.heap.alloc_str_slice_from_parent(s2_sid, 10, 200);
    assert!(vm.heap.strings[s3_dup_sid as usize].is_slice());
    assert_eq!(
        vm.heap.strings[s3_sid as usize],
        vm.heap.strings[s3_dup_sid as usize]
    );
}

#[test]
fn v061_js_str_slice_giant_root_anti_pinning() {
    let mut vm = Vm::new();
    vm.eval(
        r#"
        (() => {
            const huge = "A".repeat(100000);
            globalThis.__huge = huge;
            globalThis.__tiny = huge.slice(100, 200);       // 100B < 100000/4 -> MUST copy (0xFF)
            globalThis.__quarter = huge.slice(0, 30000);    // 30000B >= 100000/4 -> 0xFE slice!
            globalThis.__nested_tiny = globalThis.__quarter.slice(50, 150); // root is STILL 100KB -> MUST copy!
        })();
        "#,
    )
    .expect("giant root eval");

    let get_sid = |vm: &mut Vm, name: &str| -> u32 {
        let atom = vm.interner.intern(name);
        vm.heap
            .get_own_prop(vm.global_obj, atom)
            .unwrap()
            .as_str_id()
            .unwrap()
    };

    let huge_sid = get_sid(&mut vm, "__huge");
    let tiny_sid = get_sid(&mut vm, "__tiny");
    let quarter_sid = get_sid(&mut vm, "__quarter");
    let nested_tiny_sid = get_sid(&mut vm, "__nested_tiny");

    assert!(vm.heap.strings[huge_sid as usize].is_heap());
    assert!(
        !vm.heap.strings[tiny_sid as usize].is_slice()
            && vm.heap.strings[tiny_sid as usize].is_heap(),
        "tiny slice of >64KB root must copy instead of pinning"
    );
    assert!(
        vm.heap.strings[quarter_sid as usize].is_slice(),
        ">=25% slice of >64KB root may zero-copy slice"
    );
    assert_eq!(
        vm.heap.strings[quarter_sid as usize].slice_owner_sid(),
        Some(huge_sid)
    );
    assert!(
        !vm.heap.strings[nested_tiny_sid as usize].is_slice()
            && vm.heap.strings[nested_tiny_sid as usize].is_heap(),
        "tiny subslice of large slice must check root_len and copy instead of pinning giant root"
    );

    // Drop huge & quarter, keep tiny & nested_tiny -> GC must collect `huge_sid`!
    vm.eval("globalThis.__huge = null; globalThis.__quarter = null;")
        .unwrap();
    let stats = vm.collect_garbage();
    assert!(stats.freed_strings >= 2);
    assert!(
        vm.heap.strings[huge_sid as usize].is_empty(),
        "giant root must be freed once no 0xFE slice pins it"
    );
    assert_eq!(vm.heap.str_ref(tiny_sid), "A".repeat(100));
    assert_eq!(vm.heap.str_ref(nested_tiny_sid), "A".repeat(100));
}

#[test]
fn v061_js_str_slice_utf8_non_ascii_slice_substring_trim() {
    let mut vm = Vm::new();
    let res = vm
        .eval(
            r#"
            const u = "  \u00A0" + "São Paulo — café com açúcar e pão de queijo ★☕ ".repeat(4) + "ASCII_ONLY_SEGMENT_0123456789_ABCDEFGHIJKLMNOPQRSTUVWXYZ_0123456789" + "\u2003  ";
            const trimmed = u.trim();
            const sliced = trimmed.slice(4, 120);
            const sub = trimmed.substring(120, 4);
            const asciiPart = trimmed.slice(trimmed.indexOf("ASCII_ONLY_SEGMENT"));
            globalThis.__trimmed = trimmed;
            globalThis.__sliced = sliced;
            globalThis.__sub = sub;
            globalThis.__asciiPart = asciiPart;
            [
                sliced === sub,
                trimmed.startsWith("São Paulo"),
                trimmed.endsWith("0123456789"),
                sliced.startsWith("Paulo — café"),
                asciiPart === "ASCII_ONLY_SEGMENT_0123456789_ABCDEFGHIJKLMNOPQRSTUVWXYZ_0123456789",
            ].join(",")
            "#,
        )
        .expect("utf8 slice eval");

    assert_eq!(vm.val_to_rust_string(res), "true,true,true,true,true");

    let get_sid = |vm: &mut Vm, name: &str| -> u32 {
        let atom = vm.interner.intern(name);
        vm.heap
            .get_own_prop(vm.global_obj, atom)
            .unwrap()
            .as_str_id()
            .unwrap()
    };

    let trimmed_sid = get_sid(&mut vm, "__trimmed");
    let sliced_sid = get_sid(&mut vm, "__sliced");
    let sub_sid = get_sid(&mut vm, "__sub");
    let ascii_sid = get_sid(&mut vm, "__asciiPart");

    assert!(vm.heap.strings[trimmed_sid as usize].is_slice());
    assert!(vm.heap.strings[sliced_sid as usize].is_slice());
    assert!(vm.heap.strings[sub_sid as usize].is_slice());
    assert!(vm.heap.strings[ascii_sid as usize].is_slice());
    assert!(!vm.heap.strings[sliced_sid as usize].is_ascii_cached());
    assert!(vm.heap.strings[ascii_sid as usize].is_ascii_cached());
}

#[test]
fn v061_js_str_slice_gc_stress_pins_owner_then_reclaims() {
    let mut vm = Vm::new();
    vm.eval(
        r#"
        (() => {
            const chunks = [];
            for (let i = 0; i < 64; i++) {
                chunks.push(("seg_" + i + "_").padEnd(32, "x"));
            }
            const big = chunks.join(""); // 2048B
            const mid = big.slice(64, 1800);
            const leaf = mid.slice(128, 900);
            globalThis.__expected = leaf.split("").join(""); // independent materialized copy
            globalThis.__root_ref = big;
            globalThis.__mid_ref = mid;
            globalThis.__leaf = leaf;
        })();
        "#,
    )
    .expect("setup gc stress");

    let get_sid = |vm: &mut Vm, name: &str| -> u32 {
        let atom = vm.interner.intern(name);
        vm.heap
            .get_own_prop(vm.global_obj, atom)
            .unwrap()
            .as_str_id()
            .unwrap()
    };

    let root_sid = get_sid(&mut vm, "__root_ref");
    let mid_sid = get_sid(&mut vm, "__mid_ref");
    let leaf_sid = get_sid(&mut vm, "__leaf");
    let expected_sid = get_sid(&mut vm, "__expected");
    let expected = vm.heap.str_ref(expected_sid).to_owned();

    assert!(vm.heap.strings[root_sid as usize].is_heap());
    assert!(vm.heap.strings[mid_sid as usize].is_slice());
    assert!(vm.heap.strings[leaf_sid as usize].is_slice());
    assert_eq!(vm.heap.strings[leaf_sid as usize].slice_owner_sid(), Some(root_sid));

    // Drop both root AND intermediate slice; ONLY `leaf` stays rooted!
    vm.eval("globalThis.__root_ref = null; globalThis.__mid_ref = null;")
        .unwrap();

    // Run 6 GC cycles interleaved with heavy string/object churn
    for round in 0..6 {
        vm.eval(&format!(
            r#"
            let tmp = "";
            for (let i = 0; i < 400; i++) {{
                const s = ("churn_" + {round} + "_" + i + "_").repeat(10);
                const sl = s.slice(5, 80);
                if (sl.length !== 75) throw new Error("bad slice len");
                tmp = sl;
            }}
            tmp.length;
            "#
        ))
        .unwrap();
        let stats = vm.collect_garbage();
        assert!(stats.freed_strings > 0);
        // Owner MUST still be pinned and intact; leaf MUST still read exact bytes!
        assert!(
            vm.heap.strings[root_sid as usize].is_heap(),
            "round {round}: owner must remain alive while leaf slice is live"
        );
        assert_eq!(vm.heap.str_ref(leaf_sid), expected.as_str());
        assert!(
            vm.eval("globalThis.__leaf === globalThis.__expected")
                .unwrap()
                .as_bool()
                .unwrap()
        );
    }

    // Test direct_prune (<= 32 dead strings) with dead slice at lower index than dead owner:
    // Drop `leaf` now and force GC -> BOTH `leaf` and `root_sid` MUST be freed cleanly!
    vm.eval("globalThis.__leaf = null;").unwrap();
    let stats = vm.collect_garbage();
    assert!(stats.freed_strings >= 2);
    assert!(
        vm.heap.strings[root_sid as usize].is_empty(),
        "owner must be reclaimed after final slice drops"
    );
    assert!(
        vm.heap.strings[leaf_sid as usize].is_empty(),
        "leaf slice slot must be cleared on sweep"
    );
}

#[test]
fn v061_js_str_slice_sandbox_max_heap_bytes_no_double_counting() {
    let mut vm = Vm::new();
    // 2 MiB budget: 500 slices of 20 KiB each would require 10 MiB if copied,
    // but with 0xFE slices they need only ~50 KiB backing + 500 × 24B headers!
    vm.configure_sandbox(SandboxConfig {
        max_heap_bytes: Some(2 * 1024 * 1024),
        ..SandboxConfig::default()
    });

    let res = vm
        .eval(
            r#"
            const doc = "0123456789abcdef".repeat(3200); // 51,200 bytes (<= 65,536)
            const slices = [];
            for (let i = 0; i < 500; i++) {
                slices.push(doc.slice(i * 16, i * 16 + 20000));
            }
            globalThis.__slices = slices;
            slices.length === 500 && slices[0].length === 20000 && slices[499].length === 20000
            "#,
        )
        .expect("500 zero-copy 20KB slices must stay well under 2MB sandbox limit");
    assert_eq!(res, Value::TRUE);

    let before_gc_bytes = vm.heap.allocated_bytes;
    assert!(
        before_gc_bytes < 1_500_000,
        "allocated_bytes should not double-count slice backing memory: {before_gc_bytes}"
    );
    let _ = vm.collect_garbage();
    let after_gc_bytes = vm.heap.allocated_bytes;
    assert!(
        after_gc_bytes < 1_000_000,
        "reconciled live bytes after GC should reflect 1 backing buffer, got {after_gc_bytes}"
    );
    assert!(!vm.heap.oom_triggered);
    // Verify slice contents are still 100% intact after GC reconciliation
    assert_eq!(
        vm.eval("globalThis.__slices[499].startsWith('0123456789abcdef')")
            .unwrap(),
        Value::TRUE
    );
}

// ============================================================================
// 2. `Shape`-Cached `Object.keys` Tests
// ============================================================================

#[test]
fn v061_object_keys_shape_cache_parity_ordering_meta_and_gc() {
    let mut vm = Vm::new();
    let res = vm
        .eval(
            r#"
            function makePoint(x, y, z) {
                return { alpha: x, beta: y, gamma: z };
            }
            const p1 = makePoint(1, 2, 3);
            const p2 = makePoint(4, 5, 6);
            const k1 = Object.keys(p1).join(",");
            const k2 = Object.keys(p2).join(",");

            // > 64 keys plain object (overflows 64-entry stack fast buffer cleanly)
            const wide = {};
            for (let i = 0; i < 75; i++) wide["k_" + i] = i;
            const wk1 = Object.keys(wide);
            const wk2 = Object.keys(wide);

            // Non-enumerable defineProperty (`FLAG_HAS_OWN_META`) must bypass cache & exclude secret
            const withHidden = { a: 1, b: 2 };
            Object.defineProperty(withHidden, "secret", { value: 99, enumerable: false });
            const hiddenKeys = Object.keys(withHidden).join(",");

            // Enumerable getter (`FLAG_HAS_OWN_META` + `has_own_accessor`)
            const withGetter = { a: 1 };
            Object.defineProperty(withGetter, "g", { get() { return 42; }, enumerable: true });
            const getterKeys = Object.keys(withGetter).join(",");

            // Canonical array-index ordering MUST sort ascending uint32 indices before strings
            const numeric = { "2": 1, "10": 2, a: 3, "1": 4, "0": 5, "01": 6, b: 7 };
            const numKeys = Object.keys(numeric).join(",");

            // `arguments` object (`FLAG_ARGUMENTS`) must exclude non-enumerable `length`/`callee`
            function checkArgs() { return Object.keys(arguments).join(","); }
            const argKeys = checkArgs("x", "y", "z");

            globalThis.__p1 = p1;
            globalThis.__p2 = p2;
            [
                k1,
                k2,
                wk1.length === 75 && wk2.length === 75 && wk2[0] === "k_0" && wk2[74] === "k_74",
                hiddenKeys,
                getterKeys,
                numKeys,
                argKeys,
            ].join("|")
            "#,
        )
        .expect("object_keys eval");

    assert_eq!(
        vm.val_to_rust_string(res),
        "alpha,beta,gamma|alpha,beta,gamma|true|a,b|a,g|0,1,2,10,a,01,b|0,1,2"
    );
    assert!(
        !vm.heap.shape_keys_cache.is_empty(),
        "plain shapes must populate shape_keys_cache"
    );

    // Force GC -> shape_keys_cache is preserved hot across GC (cached str_ids are marked in Phase 1!)
    let _ = vm.collect_garbage();
    assert!(
        !vm.heap.shape_keys_cache.is_empty(),
        "GC must preserve shape_keys_cache when under 4096-entry cap"
    );

    // Subsequent Object.keys after GC + string churn must still return exact keys!
    let post_gc = vm
        .eval(
            r#"
            for (let i = 0; i < 200; i++) ("pad_" + i).repeat(2);
            Object.keys(globalThis.__p1).join(",") + "|" + Object.keys(globalThis.__p2).join(",")
            "#,
        )
        .unwrap();
    assert_eq!(
        vm.val_to_rust_string(post_gc),
        "alpha,beta,gamma|alpha,beta,gamma"
    );
}

// ============================================================================
// 3. `jit_regexp_test_fast` Tests
// ============================================================================

#[test]
fn v061_jit_regexp_test_fast_compiled_cache_global_sticky_proto_and_gc() {
    let mut vm = Vm::new();
    vm.eval(
        r#"
        globalThis.__re_plain = /foo\d+/;
        globalThis.__re_global = /\d+/g;
        globalThis.__re_sticky = /ab/y;
        globalThis.__re_utf8 = /café/u;
        globalThis.__s_hit = "hello foo42 world";
        globalThis.__s_miss = "hello bar world";
        globalThis.__s_nums = "a12b345c";
        globalThis.__s_sticky = "abxab";
        globalThis.__s_utf8 = "olá café!";
        "#,
    )
    .unwrap();

    let get_val = |vm: &mut Vm, name: &str| -> Value {
        let atom = vm.interner.intern(name);
        vm.heap.get_own_prop(vm.global_obj, atom).unwrap()
    };

    let re_plain = get_val(&mut vm, "__re_plain");
    let re_global = get_val(&mut vm, "__re_global");
    let re_sticky = get_val(&mut vm, "__re_sticky");
    let re_utf8 = get_val(&mut vm, "__re_utf8");
    let s_hit = get_val(&mut vm, "__s_hit");
    let s_miss = get_val(&mut vm, "__s_miss");
    let s_nums = get_val(&mut vm, "__s_nums");
    let s_sticky = get_val(&mut vm, "__s_sticky");
    let s_utf8 = get_val(&mut vm, "__s_utf8");

    // 1. Plain RegExp populates `heap.regexp_compiled[ex]` and hits directly on repeat calls
    let ex_plain = vm.heap.objects[re_plain.as_obj_id().unwrap() as usize].extra as usize;
    assert_eq!(
        jit_regexp_test_fast(&mut vm as *mut Vm, re_plain.bits(), s_hit.bits()),
        Value::TRUE.bits()
    );
    assert!(
        vm.heap.has_regexp_compiled(ex_plain),
        "jit_regexp_test_fast must populate heap.regexp_compiled[ex]"
    );
    assert_eq!(
        jit_regexp_test_fast(&mut vm as *mut Vm, re_plain.bits(), s_miss.bits()),
        Value::FALSE.bits()
    );

    // 2. Global RegExp advances `lastIndex` and resets to 0 on miss
    let ex_g = vm.heap.objects[re_global.as_obj_id().unwrap() as usize].extra as usize;
    assert_eq!(
        jit_regexp_test_fast(&mut vm as *mut Vm, re_global.bits(), s_nums.bits()),
        Value::TRUE.bits()
    );
    assert_eq!(vm.heap.regexps[ex_g].last_index, 3); // "a12"
    assert_eq!(
        jit_regexp_test_fast(&mut vm as *mut Vm, re_global.bits(), s_nums.bits()),
        Value::TRUE.bits()
    );
    assert_eq!(vm.heap.regexps[ex_g].last_index, 7); // "a12b345"
    assert_eq!(
        jit_regexp_test_fast(&mut vm as *mut Vm, re_global.bits(), s_nums.bits()),
        Value::FALSE.bits()
    );
    assert_eq!(vm.heap.regexps[ex_g].last_index, 0);

    // 3. Sticky RegExp requires match at exact `lastIndex`
    let ex_y = vm.heap.objects[re_sticky.as_obj_id().unwrap() as usize].extra as usize;
    assert_eq!(
        jit_regexp_test_fast(&mut vm as *mut Vm, re_sticky.bits(), s_sticky.bits()),
        Value::TRUE.bits()
    );
    assert_eq!(vm.heap.regexps[ex_y].last_index, 2);
    assert_eq!(
        jit_regexp_test_fast(&mut vm as *mut Vm, re_sticky.bits(), s_sticky.bits()),
        Value::FALSE.bits()
    );
    assert_eq!(vm.heap.regexps[ex_y].last_index, 0);
    vm.heap.regexps[ex_y].last_index = 3;
    assert_eq!(
        jit_regexp_test_fast(&mut vm as *mut Vm, re_sticky.bits(), s_sticky.bits()),
        Value::TRUE.bits()
    );
    assert_eq!(vm.heap.regexps[ex_y].last_index, 5);

    // 4. Non-ASCII UTF-8 match
    assert_eq!(
        jit_regexp_test_fast(&mut vm as *mut Vm, re_utf8.bits(), s_utf8.bits()),
        Value::TRUE.bits()
    );

    // 5. GC stress: dead regexps clear `regexp_compiled[i] = None`, live ones keep working
    vm.eval(
        r#"
        for (let i = 0; i < 100; i++) {
            const tmp = new RegExp("dead_" + i + "_\\d+");
            tmp.test("dead_" + i + "_123");
        }
        "#,
    )
    .unwrap();
    let _ = vm.collect_garbage();
    for &free_rx in &vm.heap.free_regexps {
        let idx = free_rx as usize;
        if idx < vm.heap.regexp_compiled.len() {
            assert!(
                vm.heap.regexp_compiled[idx].is_none(),
                "dead RegExp slot {idx} must drop compiled regex on GC"
            );
        }
    }
    assert_eq!(
        jit_regexp_test_fast(&mut vm as *mut Vm, re_plain.bits(), s_hit.bits()),
        Value::TRUE.bits()
    );

    // 6. Modifying `RegExp.prototype.test` invalidates clean proto check -> returns Value::EMPTY
    vm.eval("RegExp.prototype.test = function() { return false; };")
        .unwrap();
    assert_eq!(
        jit_regexp_test_fast(&mut vm as *mut Vm, re_plain.bits(), s_hit.bits()),
        Value::EMPTY.bits()
    );
}

// ============================================================================
// 4. `jit_new_array_fast` & `jit_object_spread_fast` Tests
// ============================================================================

#[test]
fn v061_jit_new_array_fast_pooled_reuse_and_ptrs_sync() {
    let mut vm = Vm::new();
    let vals = [
        Value::from_int(10).bits(),
        Value::from_int(20).bits(),
        Value::from_int(30).bits(),
    ];
    let arr1_bits = jit_new_array_fast(&mut vm as *mut Vm, vals.as_ptr(), 3);
    assert_eq!(vm.objects_ptr, vm.heap.objects.as_ptr());
    assert_eq!(vm.objects_len, vm.heap.objects.len());
    assert_eq!(vm.array_headers_ptr, vm.heap.array_headers.as_ptr());

    let oid1 = Value::from_bits(arr1_bits).as_obj_id().unwrap();
    let aid1 = vm.heap.objects[oid1 as usize].extra as usize;
    assert_eq!(vm.heap.arrays[aid1].len(), 3);
    assert_eq!(vm.heap.arrays[aid1][2], Value::from_int(30));
    let buf_ptr1 = vm.heap.arrays[aid1].as_ptr();

    // Unrooted arr1 is collected by GC -> backing Vec stays pooled in `free_arrays`
    let stats = vm.collect_garbage();
    assert!(stats.freed_arrays >= 1);

    let vals2 = [Value::from_int(99).bits(), Value::from_int(100).bits()];
    let arr2_bits = jit_new_array_fast(&mut vm as *mut Vm, vals2.as_ptr(), 2);
    let oid2 = Value::from_bits(arr2_bits).as_obj_id().unwrap();
    let aid2 = vm.heap.objects[oid2 as usize].extra as usize;
    assert_eq!(aid2, aid1, "must reuse recycled array slot");
    assert_eq!(
        vm.heap.arrays[aid2].as_ptr(),
        buf_ptr1,
        "must reuse pooled Vec buffer with zero malloc"
    );
    assert_eq!(vm.heap.array_headers[aid2].len, 2);
    assert_eq!(vm.heap.arrays[aid2][0], Value::from_int(99));

    // Empty array literal
    let empty_bits = jit_new_array_fast(&mut vm as *mut Vm, std::ptr::null(), 0);
    let eoid = Value::from_bits(empty_bits).as_obj_id().unwrap();
    let eaid = vm.heap.objects[eoid as usize].extra as usize;
    assert_eq!(vm.heap.arrays[eaid].len(), 0);
}

#[test]
fn v061_jit_object_spread_fast_inline_overflow_meta_getter_and_custom_proto() {
    let mut vm = Vm::new();
    vm.eval(
        r#"
        globalThis.__src_inline = { a: 1, b: 2, c: 3 };
        globalThis.__src_overflow = { p0: 0, p1: 1, p2: 2, p3: 3, p4: 4, p5: 5, p6: 6, p7: 7, p8: 8, p9: 9 };
        globalThis.__src_hidden = { vis: 10 };
        Object.defineProperty(globalThis.__src_hidden, "hid", { value: 20, enumerable: false });
        globalThis.__getter_calls = 0;
        globalThis.__src_getter = {
            x: 1,
            get y() { globalThis.__getter_calls++; return 42; }
        };
        globalThis.__custom_proto = { inherited: 999 };
        globalThis.__src_custom_proto = Object.create(globalThis.__custom_proto);
        globalThis.__src_custom_proto.own = 77;
        globalThis.__src_args = (function() { return arguments; })("first", "second");
        "#,
    )
    .unwrap();

    let get_val = |vm: &mut Vm, name: &str| -> Value {
        let atom = vm.interner.intern(name);
        vm.heap.get_own_prop(vm.global_obj, atom).unwrap()
    };
    let set_global = |vm: &mut Vm, name: &str, v: Value| {
        let atom = vm.interner.intern(name);
        vm.heap.set_own_prop(vm.global_obj, atom, v);
    };

    // 1. Null / undefined / primitive src -> immediate no-op returning Value::UNDEFINED
    let dst_null = Value::from_obj_id(vm.heap.alloc_plain_obj());
    assert_eq!(
        jit_object_spread_fast(&mut vm as *mut Vm, dst_null.bits(), Value::NULL.bits()),
        Value::UNDEFINED.bits()
    );
    assert_eq!(
        jit_object_spread_fast(&mut vm as *mut Vm, dst_null.bits(), Value::UNDEFINED.bits()),
        Value::UNDEFINED.bits()
    );
    assert_eq!(
        jit_object_spread_fast(&mut vm as *mut Vm, dst_null.bits(), Value::from_int(42).bits()),
        Value::UNDEFINED.bits()
    );
    assert_eq!(
        vm.heap.objects[dst_null.as_obj_id().unwrap() as usize].slot_len,
        0
    );

    // 2. Empty dst + clean plain inline src -> fast shape+slots copy!
    let src_in = get_val(&mut vm, "__src_inline");
    let dst_in = Value::from_obj_id(vm.heap.alloc_plain_obj());
    assert_eq!(
        jit_object_spread_fast(&mut vm as *mut Vm, dst_in.bits(), src_in.bits()),
        Value::UNDEFINED.bits()
    );
    let src_in_shape = vm.heap.objects[src_in.as_obj_id().unwrap() as usize].shape;
    let dst_in_obj = vm.heap.objects[dst_in.as_obj_id().unwrap() as usize];
    assert_eq!(dst_in_obj.shape, src_in_shape);
    assert_eq!(dst_in_obj.slot_len, 3);
    assert_eq!(dst_in_obj.overflow, NO_OVERFLOW);
    assert!(vm.heap.clean_spread_shapes.contains(&src_in_shape));
    set_global(&mut vm, "__dst_in", dst_in);
    assert_eq!(
        vm.eval("__dst_in.a === 1 && __dst_in.b === 2 && __dst_in.c === 3 && Object.getPrototypeOf(__dst_in) === Object.prototype").unwrap(),
        Value::TRUE
    );

    // 3. Empty dst + clean plain overflow src (> 6 props) -> independent overflow copy!
    let src_ov = get_val(&mut vm, "__src_overflow");
    let dst_ov = Value::from_obj_id(vm.heap.alloc_plain_obj());
    assert_eq!(
        jit_object_spread_fast(&mut vm as *mut Vm, dst_ov.bits(), src_ov.bits()),
        Value::UNDEFINED.bits()
    );
    let s_ov_id = vm.heap.objects[src_ov.as_obj_id().unwrap() as usize].overflow;
    let d_ov_id = vm.heap.objects[dst_ov.as_obj_id().unwrap() as usize].overflow;
    assert_ne!(s_ov_id, NO_OVERFLOW);
    assert_ne!(d_ov_id, NO_OVERFLOW);
    assert_ne!(s_ov_id, d_ov_id, "overflow buffer must be cloned, not aliased");
    assert_eq!(
        vm.heap.objects[dst_ov.as_obj_id().unwrap() as usize].slot_len as usize,
        10
    );
    assert!(10 > INLINE_SLOTS);
    set_global(&mut vm, "__dst_ov", dst_ov);
    assert_eq!(
        vm.eval("__dst_ov.p9 = 999; __dst_ov.p0 === 0 && __dst_ov.p6 === 6 && __dst_ov.p9 === 999 && __src_overflow.p9 === 9").unwrap(),
        Value::TRUE
    );

    // 4. Non-enumerable property on src MUST be skipped!
    let src_hid = get_val(&mut vm, "__src_hidden");
    assert_ne!(
        vm.heap.objects[src_hid.as_obj_id().unwrap() as usize].flags & FLAG_HAS_OWN_META,
        0
    );
    let dst_hid = Value::from_obj_id(vm.heap.alloc_plain_obj());
    assert_eq!(
        jit_object_spread_fast(&mut vm as *mut Vm, dst_hid.bits(), src_hid.bits()),
        Value::UNDEFINED.bits()
    );
    set_global(&mut vm, "__dst_hid", dst_hid);
    assert_eq!(
        vm.eval("__dst_hid.vis === 10 && !('hid' in __dst_hid)").unwrap(),
        Value::TRUE
    );

    // 5. Getter on src MUST be invoked!
    let src_get = get_val(&mut vm, "__src_getter");
    let dst_get = Value::from_obj_id(vm.heap.alloc_plain_obj());
    assert_eq!(
        jit_object_spread_fast(&mut vm as *mut Vm, dst_get.bits(), src_get.bits()),
        Value::UNDEFINED.bits()
    );
    set_global(&mut vm, "__dst_get", dst_get);
    assert_eq!(
        vm.eval("__dst_get.x === 1 && __dst_get.y === 42 && __getter_calls === 1").unwrap(),
        Value::TRUE
    );

    // 6. Custom prototype on src MUST STILL produce Object.prototype on dst!
    let src_cp = get_val(&mut vm, "__src_custom_proto");
    let dst_cp = Value::from_obj_id(vm.heap.alloc_plain_obj());
    assert_eq!(
        jit_object_spread_fast(&mut vm as *mut Vm, dst_cp.bits(), src_cp.bits()),
        Value::UNDEFINED.bits()
    );
    set_global(&mut vm, "__dst_cp", dst_cp);
    assert_eq!(
        vm.eval(
            "__dst_cp.own === 77 && !('inherited' in __dst_cp) && Object.getPrototypeOf(__dst_cp) === Object.prototype"
        )
        .unwrap(),
        Value::TRUE
    );

    // 7. `arguments` object (`FLAG_ARGUMENTS`) must NOT copy non-enumerable `length`/`callee`!
    let src_args = get_val(&mut vm, "__src_args");
    assert_ne!(
        vm.heap.objects[src_args.as_obj_id().unwrap() as usize].flags & FLAG_ARGUMENTS,
        0
    );
    let dst_args = Value::from_obj_id(vm.heap.alloc_plain_obj());
    assert_eq!(
        jit_object_spread_fast(&mut vm as *mut Vm, dst_args.bits(), src_args.bits()),
        Value::UNDEFINED.bits()
    );
    set_global(&mut vm, "__dst_args", dst_args);
    assert_eq!(
        vm.eval("Object.keys(__dst_args).join(',') === '0,1' && __dst_args[0] === 'first' && !('length' in __dst_args)")
            .unwrap(),
        Value::TRUE
    );
}

// ============================================================================
// 5. `jit_array_push1_fast`, `jit_array_is_array_fast`,
//    `jit_instanceof_fill_ic`, `jit_construct_fill_ic` Edge-Case Tests
// ============================================================================

#[test]
fn v061_jit_array_push1_fast_and_edge_cases() {
    let mut vm = Vm::new();
    vm.eval(
        r#"
        globalThis.__arr = [1, 2];
        globalThis.__frozen = Object.freeze([1]);
        globalThis.__nonext = Object.preventExtensions([1]);
        globalThis.__ro_len = [1];
        Object.defineProperty(globalThis.__ro_len, "length", { writable: false });
        globalThis.__iter = [1, 2][Symbol.iterator]();
        globalThis.__custom_proto_arr = [];
        Object.setPrototypeOf(globalThis.__custom_proto_arr, Object.create(Array.prototype));
        "#,
    )
    .unwrap();

    let get_val = |vm: &mut Vm, name: &str| -> Value {
        let atom = vm.interner.intern(name);
        vm.heap.get_own_prop(vm.global_obj, atom).unwrap()
    };

    let arr = get_val(&mut vm, "__arr");
    let frozen = get_val(&mut vm, "__frozen");
    let nonext = get_val(&mut vm, "__nonext");
    let ro_len = get_val(&mut vm, "__ro_len");
    let iter = get_val(&mut vm, "__iter");
    let custom_proto_arr = get_val(&mut vm, "__custom_proto_arr");

    // Fast path succeeds on normal mutable dense Array
    let new_len = jit_array_push1_fast(&mut vm as *mut Vm, arr.bits(), Value::from_int(3).bits());
    assert_eq!(new_len, Value::from_int(3).bits());
    assert_eq!(
        vm.eval("__arr.length === 3 && __arr[2] === 3").unwrap(),
        Value::TRUE
    );

    // Slow-path bailouts return Value::EMPTY.bits()
    for bad in [
        frozen,
        nonext,
        ro_len,
        iter,
        custom_proto_arr,
        Value::from_int(7),
        Value::from_obj_id(vm.heap.array_proto),
    ] {
        assert_eq!(
            jit_array_push1_fast(&mut vm as *mut Vm, bad.bits(), Value::from_int(9).bits()),
            Value::EMPTY.bits()
        );
    }

    // Object.prototype numeric setter MUST bail out of BOTH jit_array_push1_fast and JS arr.push!
    vm.eval(
        r#"
        globalThis.__setter_val = 0;
        globalThis.__setter_count = 0;
        Object.defineProperty(Object.prototype, "0", {
            set(v) { globalThis.__setter_val = v; globalThis.__setter_count++; },
            configurable: true,
        });
        globalThis.__fresh = [];
        "#,
    )
    .unwrap();
    let fresh = get_val(&mut vm, "__fresh");
    assert_eq!(
        jit_array_push1_fast(&mut vm as *mut Vm, fresh.bits(), Value::from_int(55).bits()),
        Value::EMPTY.bits(),
        "Object.prototype numeric setter must force slow path"
    );
    assert_eq!(
        vm.eval("__fresh.push(55); __setter_count === 1 && __setter_val === 55")
            .unwrap(),
        Value::TRUE
    );
}

#[test]
fn v061_jit_array_is_array_fast_array_iterator_proxy_and_revoked_proxy() {
    let mut vm = Vm::new();
    vm.eval(
        r#"
        globalThis.__a = [1, 2];
        globalThis.__o = { length: 2 };
        globalThis.__it = [1, 2][Symbol.iterator]();
        globalThis.__p_arr = new Proxy([1], {});
        globalThis.__p_obj = new Proxy({}, {});
        globalThis.__p_nested = new Proxy(new Proxy([], {}), {});
        const rev = Proxy.revocable([], {});
        rev.revoke();
        globalThis.__p_revoked = rev.proxy;
        "#,
    )
    .unwrap();

    let get_val = |vm: &mut Vm, name: &str| -> Value {
        let atom = vm.interner.intern(name);
        vm.heap.get_own_prop(vm.global_obj, atom).unwrap()
    };

    let a = get_val(&mut vm, "__a");
    let o = get_val(&mut vm, "__o");
    let it = get_val(&mut vm, "__it");
    let p_arr = get_val(&mut vm, "__p_arr");
    let p_obj = get_val(&mut vm, "__p_obj");
    let p_nested = get_val(&mut vm, "__p_nested");
    let p_revoked = get_val(&mut vm, "__p_revoked");

    assert_eq!(jit_array_is_array_fast(&mut vm, a.bits()), Value::TRUE.bits());
    assert_eq!(jit_array_is_array_fast(&mut vm, o.bits()), Value::FALSE.bits());
    assert_eq!(jit_array_is_array_fast(&mut vm, it.bits()), Value::FALSE.bits());
    assert_eq!(jit_array_is_array_fast(&mut vm, Value::NULL.bits()), Value::FALSE.bits());
    assert_eq!(jit_array_is_array_fast(&mut vm, Value::from_int(1).bits()), Value::FALSE.bits());
    assert_eq!(jit_array_is_array_fast(&mut vm, p_arr.bits()), Value::TRUE.bits());
    assert_eq!(jit_array_is_array_fast(&mut vm, p_obj.bits()), Value::FALSE.bits());
    assert_eq!(jit_array_is_array_fast(&mut vm, p_nested.bits()), Value::TRUE.bits());

    // Revoked Proxy throws TypeError via JIT_EXCEPTION_BITS + synced pending_exception_bits
    let r = jit_array_is_array_fast(&mut vm, p_revoked.bits());
    assert_eq!(r, JIT_EXCEPTION_BITS);
    assert_ne!(vm.pending_exception_bits, 0);
    let err_str = vm.format_exception(Value::from_bits(vm.pending_exception_bits));
    assert!(err_str.contains("TypeError"), "expected TypeError, got {err_str}");
    vm.pending_exception_bits = 0;
}

#[test]
fn v061_jit_instanceof_fill_ic_default_custom_proto_mutation_proxy_and_gc() {
    let mut vm = Vm::new();
    vm.eval(
        r#"
        function Foo(x) { this.x = x; }
        class Custom {
            static [Symbol.hasInstance](x) {
                return x && x.magic === true;
            }
        }
        globalThis.__Foo = Foo;
        globalThis.__Custom = Custom;
        globalThis.__f = new Foo(1);
        globalThis.__plain = { x: 1 };
        globalThis.__magic = { magic: true };
        globalThis.__proxy_hits = 0;
        const pProto = new Proxy(Foo.prototype, {
            getPrototypeOf(t) {
                globalThis.__proxy_hits++;
                return Reflect.getPrototypeOf(t);
            }
        });
        globalThis.__via_proxy = Object.create(pProto);
        const rev = Proxy.revocable({}, {});
        rev.revoke();
        globalThis.__revoked = rev.proxy;
        "#,
    )
    .unwrap();

    let get_val = |vm: &mut Vm, name: &str| -> Value {
        let atom = vm.interner.intern(name);
        vm.heap.get_own_prop(vm.global_obj, atom).unwrap()
    };

    let foo = get_val(&mut vm, "__Foo");
    let custom = get_val(&mut vm, "__Custom");
    let f = get_val(&mut vm, "__f");
    let plain = get_val(&mut vm, "__plain");
    let magic = get_val(&mut vm, "__magic");
    let via_proxy = get_val(&mut vm, "__via_proxy");
    let revoked = get_val(&mut vm, "__revoked");

    let mut cell = InstanceofIcCell::EMPTY;

    // 1. Default constructor fills IC cell
    assert_eq!(
        jit_instanceof_fill_ic(&mut vm, &mut cell, f.bits(), foo.bits()),
        Value::TRUE.bits()
    );
    assert_eq!(cell.rhs_oid, foo.as_obj_id().unwrap());
    assert_eq!(cell.epoch, vm.ic_valid_epoch);
    assert_eq!(cell.result, 1);

    // 2. Fast C-ABI hit on polymorphic lhs (`plain` -> false, primitive -> false)
    assert_eq!(
        jit_instanceof_fill_ic(&mut vm, &mut cell, plain.bits(), foo.bits()),
        Value::FALSE.bits()
    );
    assert_eq!(cell.result, 0);
    assert_eq!(
        jit_instanceof_fill_ic(&mut vm, &mut cell, Value::from_int(5).bits(), foo.bits()),
        Value::FALSE.bits()
    );

    // 3. Proxy in lhs prototype chain must NOT be falsely cached in `lhs_shape`
    assert_eq!(
        jit_instanceof_fill_ic(&mut vm, &mut cell, via_proxy.bits(), foo.bits()),
        Value::FALSE.bits()
    );
    assert_eq!(
        jit_instanceof_fill_ic(&mut vm, &mut cell, via_proxy.bits(), foo.bits()),
        Value::FALSE.bits()
    );
    assert_eq!(
        vm.eval("__proxy_hits >= 2").unwrap(),
        Value::TRUE,
        "Proxy in lhs prototype chain must invoke trap every time"
    );

    // 4. Custom `[Symbol.hasInstance]`
    let mut custom_cell = InstanceofIcCell::EMPTY;
    assert_eq!(
        jit_instanceof_fill_ic(&mut vm, &mut custom_cell, magic.bits(), custom.bits()),
        Value::TRUE.bits()
    );
    assert_eq!(
        custom_cell.rhs_oid,
        u32::MAX,
        "custom Symbol.hasInstance must not be cached as default"
    );
    assert_eq!(
        jit_instanceof_fill_ic(&mut vm, &mut custom_cell, plain.bits(), custom.bits()),
        Value::FALSE.bits()
    );

    // 5. Mutating `Foo.prototype` bumps `ic_valid_epoch` and invalidates cached `target_proto`!
    let prev_epoch = cell.epoch;
    vm.eval("globalThis.__other_proto = {}; __Foo.prototype = __other_proto; globalThis.__f2 = Object.create(__other_proto);")
        .unwrap();
    assert_ne!(vm.ic_valid_epoch, prev_epoch);
    let f2 = get_val(&mut vm, "__f2");
    assert_eq!(
        jit_instanceof_fill_ic(&mut vm, &mut cell, f.bits(), foo.bits()),
        Value::FALSE.bits()
    );
    assert_eq!(
        jit_instanceof_fill_ic(&mut vm, &mut cell, f2.bits(), foo.bits()),
        Value::TRUE.bits()
    );

    // 6. Revoked Proxy throws TypeError via JIT_EXCEPTION_BITS
    assert_eq!(
        jit_instanceof_fill_ic(&mut vm, &mut cell, revoked.bits(), foo.bits()),
        JIT_EXCEPTION_BITS
    );
    assert_ne!(vm.pending_exception_bits, 0);
    vm.pending_exception_bits = 0;

    // 7. GC invalidates `ic_valid_epoch` and cell re-fills cleanly afterwards
    let epoch_before_gc = vm.ic_valid_epoch;
    let _ = vm.collect_garbage();
    assert_ne!(vm.ic_valid_epoch, epoch_before_gc);
    assert_eq!(
        jit_instanceof_fill_ic(&mut vm, &mut cell, f2.bits(), foo.bits()),
        Value::TRUE.bits()
    );
    assert_eq!(cell.epoch, vm.ic_valid_epoch);
}

#[test]
fn v061_jit_construct_fill_ic_fast_hit_override_return_mutation_and_gc() {
    let mut vm = Vm::new();
    vm.eval(
        r#"
        function Point(x, y) {
            this.x = x;
            this.y = y;
        }
        Point.prototype.sum = function() { return this.x + this.y; };
        function OverrideCtor(v) {
            return { custom: v };
        }
        globalThis.__Point = Point;
        globalThis.__OverrideCtor = OverrideCtor;
        "#,
    )
    .unwrap();

    let get_val = |vm: &mut Vm, name: &str| -> Value {
        let atom = vm.interner.intern(name);
        vm.heap.get_own_prop(vm.global_obj, atom).unwrap()
    };
    let set_global = |vm: &mut Vm, name: &str, v: Value| {
        let atom = vm.interner.intern(name);
        vm.heap.set_own_prop(vm.global_obj, atom, v);
    };

    let point = get_val(&mut vm, "__Point");
    let override_ctor = get_val(&mut vm, "__OverrideCtor");

    // 1. Cold call populates ConstructIcCell
    let mut cell = ConstructIcCell::EMPTY;
    let args = [Value::from_int(3).bits(), Value::from_int(4).bits()];
    let p1_bits = jit_construct_fill_ic(&mut vm, &mut cell, point.bits(), args.as_ptr(), 2, 0);
    assert_ne!(p1_bits, JIT_EXCEPTION_BITS);
    assert_eq!(cell.ctor_oid, point.as_obj_id().unwrap());
    assert_eq!(cell.epoch, vm.ic_valid_epoch);
    set_global(&mut vm, "__p1", Value::from_bits(p1_bits));
    assert_eq!(
        vm.eval("__p1 instanceof __Point && __p1.sum() === 7").unwrap(),
        Value::TRUE
    );

    // 2. Fast C-ABI hit path when a compiled `JitFn` is installed in `vm.jit_entries[cidx]`
    //    Verifies: instance allocated with `cell.instance_shape`, `current_new_target` set & restored,
    //    non-object return yields `this` (`inst_val`), object return overrides `inst_val`, and
    //    exceptions propagate cleanly via `JIT_EXCEPTION_BITS`!
    extern "C" fn mock_point_ctor_jit(
        vm: *mut Vm,
        this_bits: u64,
        args_ptr: *const u64,
        argc: u32,
    ) -> u64 {
        let vm = unsafe { &mut *vm };
        // Verify `new.target` was set to the constructor!
        assert!(vm.current_new_target.is_obj());
        let this_oid = Value::from_bits(this_bits).as_obj_id().unwrap();
        assert_eq!(vm.heap.objects[this_oid as usize].kind, ObjKind::Plain);
        let args = unsafe { std::slice::from_raw_parts(args_ptr, argc as usize) };
        let a0 = Value::from_bits(args[0]);
        if a0 == Value::from_int(-1) {
            // Simulate constructor throwing an exception
            let err = vm.throw_type_error("mock ctor boom");
            vm.pending_exception_bits = err.bits();
            return JIT_EXCEPTION_BITS;
        }
        if a0 == Value::from_int(-2) {
            // Simulate constructor returning a custom object
            let custom = vm.heap.alloc_plain_obj();
            let k = vm.interner.intern("overridden");
            vm.heap.set_own_prop(custom, k, Value::TRUE);
            return Value::from_obj_id(custom).bits();
        }
        let kx = vm.interner.intern("x");
        let ky = vm.interner.intern("y");
        vm.heap.set_own_prop(this_oid, kx, a0);
        vm.heap.set_own_prop(this_oid, ky, Value::from_bits(args[1]));
        Value::UNDEFINED.bits()
    }

    let cidx = cell.ctor_chunk_idx as usize;
    let prev_entry = vm.jit_entries[cidx];
    vm.jit_entries[cidx] = Some(mock_point_ctor_jit);
    vm.jit_depth = 1; // simulate being invoked from compiled JIT caller

    let fast_args = [Value::from_int(10).bits(), Value::from_int(25).bits()];
    let p2_bits = jit_construct_fill_ic(&mut vm, &mut cell, point.bits(), fast_args.as_ptr(), 2, 0);
    assert_ne!(p2_bits, JIT_EXCEPTION_BITS);
    assert_eq!(vm.current_new_target, Value::UNDEFINED, "new.target must be restored");

    // Object return override on fast hit
    let ov_args = [Value::from_int(-2).bits(), Value::from_int(0).bits()];
    let ov_bits = jit_construct_fill_ic(&mut vm, &mut cell, point.bits(), ov_args.as_ptr(), 2, 0);
    assert_ne!(ov_bits, JIT_EXCEPTION_BITS);

    // Exception propagation on fast hit
    let err_args = [Value::from_int(-1).bits(), Value::from_int(0).bits()];
    let err_bits = jit_construct_fill_ic(&mut vm, &mut cell, point.bits(), err_args.as_ptr(), 2, 0);
    assert_eq!(err_bits, JIT_EXCEPTION_BITS);
    assert_ne!(vm.pending_exception_bits, 0);
    vm.pending_exception_bits = 0;

    vm.jit_depth = 0;
    vm.jit_entries[cidx] = prev_entry;

    set_global(&mut vm, "__p2", Value::from_bits(p2_bits));
    set_global(&mut vm, "__ov_fast", Value::from_bits(ov_bits));
    assert_eq!(
        vm.eval("__p2 instanceof __Point && __p2.sum() === 35 && __ov_fast.overridden === true")
            .unwrap(),
        Value::TRUE
    );

    // 3. Constructor returning custom object via slow path
    let mut ov_cell = ConstructIcCell::EMPTY;
    let one_arg = [Value::from_int(88).bits()];
    let ov_res = jit_construct_fill_ic(
        &mut vm,
        &mut ov_cell,
        override_ctor.bits(),
        one_arg.as_ptr(),
        1,
        0,
    );
    set_global(&mut vm, "__ov_slow", Value::from_bits(ov_res));
    assert_eq!(
        vm.eval("__ov_slow.custom === 88 && !(__ov_slow instanceof __OverrideCtor)")
            .unwrap(),
        Value::TRUE
    );

    // 4. Mutating `Point.prototype` invalidates cell epoch -> new instances use new prototype!
    let prev_epoch = cell.epoch;
    vm.eval("globalThis.__new_pt_proto = { tag: 'v2' }; __Point.prototype = __new_pt_proto;")
        .unwrap();
    assert_ne!(vm.ic_valid_epoch, prev_epoch);
    let p3_bits = jit_construct_fill_ic(&mut vm, &mut cell, point.bits(), args.as_ptr(), 2, 0);
    set_global(&mut vm, "__p3", Value::from_bits(p3_bits));
    assert_eq!(
        vm.eval("__p3 instanceof __Point && __p3.tag === 'v2' && __p3.x === 3").unwrap(),
        Value::TRUE
    );
    assert_eq!(cell.epoch, vm.ic_valid_epoch);

    // 5. GC invalidates epoch & re-fills cleanly
    let ep_gc = vm.ic_valid_epoch;
    let _ = vm.collect_garbage();
    assert_ne!(vm.ic_valid_epoch, ep_gc);
    let p4_bits = jit_construct_fill_ic(&mut vm, &mut cell, point.bits(), args.as_ptr(), 2, 0);
    set_global(&mut vm, "__p4", Value::from_bits(p4_bits));
    assert_eq!(
        vm.eval("__p4 instanceof __Point && __p4.tag === 'v2' && __p4.y === 4").unwrap(),
        Value::TRUE
    );
    assert_eq!(cell.epoch, vm.ic_valid_epoch);
}

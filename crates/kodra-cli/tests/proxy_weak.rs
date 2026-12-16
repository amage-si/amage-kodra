use kodra_jit::CraneliftJit;
use kodra_vm::{ObjKind, Vm};
use std::process::Command;

fn run_kodra(src: &str, use_jit: bool) -> String {
    let mut vm = Vm::new();
    vm.capture_output = true;
    vm.jit_enabled = use_jit;
    if use_jit {
        vm.set_jit_backend(Box::new(CraneliftJit::new().expect("CraneliftJit init")));
    }
    vm.eval(src)
        .unwrap_or_else(|e| panic!("kodra(jit={use_jit}) failed: {e}\nsource:\n{src}"));
    vm.output_lines.join("\n")
}

fn run_node(src: &str) -> String {
    let out = Command::new("node")
        .arg("-e")
        .arg(src)
        .output()
        .expect("node v24 must be installed for V8 parity tests");
    assert!(
        out.status.success(),
        "node failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout)
        .trim_end_matches('\n')
        .to_owned()
}

fn assert_v8_parity(name: &str, src: &str) {
    let v8 = run_node(src);
    let interp = run_kodra(src, false);
    let jit = run_kodra(src, true);
    assert_eq!(interp, v8, "[{name}] Kodra interpreter diverged from V8");
    assert_eq!(jit, v8, "[{name}] Kodra JIT diverged from V8");
}

#[test]
fn parity_proxy_all_13_traps_and_passthrough() {
    assert_v8_parity(
        "proxy_all_13_traps",
        r#"
        const log = [];
        const sym = Symbol("k");

        function TargetFn(x, y) {
          this.sum = x + y;
        }
        TargetFn.prototype.tag = "T";
        TargetFn.a = 10;
        TargetFn[sym] = 99;

        const handler = {
          get(t, p, r) {
            log.push("get:" + (typeof p === "symbol" ? "sym" : p) + ":" + (r === proxy));
            if (p === "virtual") return 777;
            return Reflect.get(t, p, r);
          },
          set(t, p, v, r) {
            log.push("set:" + (typeof p === "symbol" ? "sym" : p) + "=" + v + ":" + (r === proxy));
            return Reflect.set(t, p, v, t);
          },
          has(t, p) {
            log.push("has:" + String(p));
            if (p === "ghost") return true;
            return Reflect.has(t, p);
          },
          deleteProperty(t, p) {
            log.push("del:" + String(p));
            return Reflect.deleteProperty(t, p);
          },
          apply(t, thisArg, args) {
            log.push("apply:" + args.join(","));
            return args[0] * 10 + args[1];
          },
          construct(t, args, newTarget) {
            log.push("construct:" + args.join(",") + ":" + (newTarget === proxy));
            return { constructed: true, v: args[0] + args[1] };
          },
          ownKeys(t) {
            log.push("ownKeys");
            return Reflect.ownKeys(t);
          },
          getOwnPropertyDescriptor(t, p) {
            log.push("gopd:" + (typeof p === "symbol" ? "sym" : p));
            return Reflect.getOwnPropertyDescriptor(t, p);
          },
          defineProperty(t, p, desc) {
            log.push("def:" + String(p) + ":" + desc.value);
            return Reflect.defineProperty(t, p, desc);
          },
          getPrototypeOf(t) {
            log.push("getProto");
            return Reflect.getPrototypeOf(t);
          },
          setPrototypeOf(t, proto) {
            log.push("setProto:" + (proto === null));
            return Reflect.setPrototypeOf(t, proto);
          },
          isExtensible(t) {
            log.push("isExt");
            return Reflect.isExtensible(t);
          },
          preventExtensions(t) {
            log.push("prevExt");
            return Reflect.preventExtensions(t);
          },
        };

        const proxy = new Proxy(TargetFn, handler);

        console.log("typeof:", typeof proxy, "len:", Proxy.length, "hasProto:", "prototype" in Proxy);
        console.log("get:", proxy.a, proxy.virtual, proxy[sym], proxy[0]);
        proxy.b = 20;
        proxy[1] = "one";
        console.log("has:", "a" in proxy, "ghost" in proxy, "nope" in proxy);
        console.log("del:", delete proxy.b, "b" in TargetFn);
        console.log("apply:", proxy(3, 4));
        const inst = new proxy(5, 6);
        console.log("construct:", inst.constructed, inst.v);
        console.log("define:", Reflect.defineProperty(proxy, "c", { value: 30, enumerable: true, configurable: true, writable: true }));
        console.log("gopd:", Object.getOwnPropertyDescriptor(proxy, "c").value);
        console.log("ownKeys_has_c:", Reflect.ownKeys(proxy).includes("c"), Reflect.ownKeys(proxy).includes(sym));
        console.log("getProto:", Object.getPrototypeOf(proxy) === Function.prototype);
        console.log("setProto:", Reflect.setPrototypeOf(proxy, null), Object.getPrototypeOf(TargetFn));
        console.log("isExt:", Object.isExtensible(proxy));
        Object.preventExtensions(proxy);
        console.log("afterPrevExt:", Object.isExtensible(proxy), Object.isExtensible(TargetFn));

        // Key coercion (ToPropertyKey) ensures integer index arrives as string
        let keyType = "";
        const keyProxy = new Proxy({}, {
          get(t, p) { keyType = typeof p + ":" + p; return 1; }
        });
        void keyProxy[42];
        console.log("keyType_int:", keyType);
        void keyProxy[{ toString() { return "coerced"; } }];
        console.log("keyType_obj:", keyType);

        // Passthrough (undefined/null traps) + nested Proxy-of-Proxy + Proxy-as-handler
        const base = { x: 1, y: 2 };
        const p1 = new Proxy(base, {
          get: undefined,
          set: null,
          has(t, k) { return k === "extra" || Reflect.has(t, k); }
        });
        const metaHandler = new Proxy({}, {
          get(t, trapName) {
            if (trapName === "get") return (target, key, recv) => Reflect.get(target, key, recv) * 2;
            return undefined;
          }
        });
        const p2 = new Proxy(p1, metaHandler);
        p2.x = 21;
        console.log("nested:", p2.x, base.x, "extra" in p2, "y" in p2);

        // Array.isArray + Object.prototype.toString on Proxy & nested Proxy
        const arrP1 = new Proxy([1, 2, 3], {});
        const arrP2 = new Proxy(arrP1, {});
        console.log(
          "isArray:",
          Array.isArray(arrP1),
          Array.isArray(arrP2),
          Array.isArray(new Proxy({}, {})),
          Object.prototype.toString.call(arrP2),
          Object.prototype.toString.call(new Proxy(() => {}, {})),
          Object.prototype.toString.call(new Proxy({}, {}))
        );

        // Non-callable trap throws TypeError
        let badTrapErr = false;
        try {
          const bp = new Proxy({}, { get: 123 });
          void bp.x;
        } catch (e) {
          badTrapErr = e instanceof TypeError;
        }
        console.log("badTrap:", badTrapErr);
        console.log("logCount:", log.length > 10);
        "#,
    );
}

#[test]
fn parity_proxy_revocable_and_invariants() {
    assert_v8_parity(
        "proxy_revocable_and_invariants",
        r#"
        function throwsTypeError(fn) {
          try { fn(); return false; } catch (e) { return e instanceof TypeError; }
        }

        // Constructor validation
        console.log(
          "ctor_invalid:",
          throwsTypeError(() => new Proxy(null, {})),
          throwsTypeError(() => new Proxy({}, null)),
          throwsTypeError(() => new Proxy(1, {})),
          throwsTypeError(() => new Proxy({}, "h")),
          throwsTypeError(() => Proxy.revocable(undefined, {})),
          throwsTypeError(() => Proxy.revocable({}, 42))
        );

        // Proxy.revocable lifecycle & metadata
        const rev = Proxy.revocable(function f(a) { return a + 1; }, {});
        console.log(
          "rev_meta:",
          Proxy.revocable.length,
          rev.revoke.length,
          rev.revoke.name === "",
          typeof rev.proxy,
          rev.proxy(41)
        );
        console.log("revoke_ret:", rev.revoke(), rev.revoke());
        // Revoked callable proxy still has typeof === "function"
        console.log("revoked_typeof:", typeof rev.proxy);
        console.log(
          "revoked_traps:",
          throwsTypeError(() => rev.proxy.a),
          throwsTypeError(() => { rev.proxy.a = 1; }),
          throwsTypeError(() => ("a" in rev.proxy)),
          throwsTypeError(() => delete rev.proxy.a),
          throwsTypeError(() => rev.proxy(1)),
          throwsTypeError(() => new rev.proxy()),
          throwsTypeError(() => Reflect.ownKeys(rev.proxy)),
          throwsTypeError(() => Object.getOwnPropertyDescriptor(rev.proxy, "a")),
          throwsTypeError(() => Object.defineProperty(rev.proxy, "a", { value: 1 })),
          throwsTypeError(() => Object.getPrototypeOf(rev.proxy)),
          throwsTypeError(() => Object.setPrototypeOf(rev.proxy, null)),
          throwsTypeError(() => Object.isExtensible(rev.proxy)),
          throwsTypeError(() => Object.preventExtensions(rev.proxy)),
          throwsTypeError(() => Array.isArray(rev.proxy))
        );

        // 1. get invariants
        const tGet = {};
        Object.defineProperty(tGet, "ro", { value: 42, writable: false, configurable: false });
        Object.defineProperty(tGet, "nanProp", { value: NaN, writable: false, configurable: false });
        Object.defineProperty(tGet, "negZero", { value: -0, writable: false, configurable: false });
        Object.defineProperty(tGet, "noGet", { set() {}, configurable: false });
        const pGetBad = new Proxy(tGet, {
          get(t, k) {
            if (k === "ro") return 99;
            if (k === "nanProp") return NaN;
            if (k === "negZero") return +0;
            if (k === "noGet") return 1;
          }
        });
        console.log(
          "inv_get:",
          throwsTypeError(() => pGetBad.ro),
          Number.isNaN(pGetBad.nanProp),
          throwsTypeError(() => pGetBad.negZero),
          throwsTypeError(() => pGetBad.noGet)
        );

        // 2. set invariants
        const tSet = {};
        Object.defineProperty(tSet, "ro", { value: 10, writable: false, configurable: false });
        Object.defineProperty(tSet, "noSet", { get() { return 1; }, configurable: false });
        const pSet = new Proxy(tSet, { set() { return true; } });
        console.log(
          "inv_set:",
          throwsTypeError(() => Reflect.set(pSet, "ro", 11)),
          Reflect.set(pSet, "ro", 10),
          throwsTypeError(() => Reflect.set(pSet, "noSet", 1))
        );

        // 3. has invariants
        const tHas = { a: 1 };
        Object.defineProperty(tHas, "nc", { value: 2, configurable: false });
        const pHas1 = new Proxy(tHas, { has() { return false; } });
        console.log("inv_has_nc:", throwsTypeError(() => ("nc" in pHas1)), "a" in pHas1);
        Object.preventExtensions(tHas);
        console.log("inv_has_ne:", throwsTypeError(() => ("a" in pHas1)));

        // 4. deleteProperty invariants
        const tDel = { a: 1 };
        Object.defineProperty(tDel, "nc", { value: 2, configurable: false });
        const pDel = new Proxy(tDel, { deleteProperty() { return true; } });
        console.log("inv_del_nc:", throwsTypeError(() => Reflect.deleteProperty(pDel, "nc")));
        Object.preventExtensions(tDel);
        console.log("inv_del_ne:", throwsTypeError(() => Reflect.deleteProperty(pDel, "a")));

        // 5. construct invariants
        const pCtorPrim = new Proxy(function () {}, { construct() { return 42; } });
        const pNonCtor = new Proxy(() => {}, { construct() { return {}; } });
        console.log(
          "inv_construct:",
          throwsTypeError(() => new pCtorPrim()),
          throwsTypeError(() => new pNonCtor())
        );

        // 6. ownKeys invariants
        const tKeys = { a: 1 };
        Object.defineProperty(tKeys, "nc", { value: 2, configurable: false });
        console.log(
          "inv_ownKeys:",
          throwsTypeError(() => Reflect.ownKeys(new Proxy(tKeys, { ownKeys() { return 42; } }))),
          throwsTypeError(() => Reflect.ownKeys(new Proxy(tKeys, { ownKeys() { return [123]; } }))),
          throwsTypeError(() => Reflect.ownKeys(new Proxy({}, { ownKeys() { return ["a", "a"]; } }))),
          throwsTypeError(() => Reflect.ownKeys(new Proxy(tKeys, { ownKeys() { return ["a"]; } })))
        );
        Object.preventExtensions(tKeys);
        console.log(
          "inv_ownKeys_ne:",
          throwsTypeError(() => Reflect.ownKeys(new Proxy(tKeys, { ownKeys() { return ["nc"]; } }))),
          throwsTypeError(() => Reflect.ownKeys(new Proxy(tKeys, { ownKeys() { return ["a", "nc", "extra"]; } }))),
          Reflect.ownKeys(new Proxy(tKeys, { ownKeys() { return ["a", "nc"]; } })).join(",")
        );

        // 7. getOwnPropertyDescriptor invariants
        const tGopd = { a: 1 };
        Object.defineProperty(tGopd, "nc", { value: 2, writable: true, configurable: false });
        console.log(
          "inv_gopd:",
          throwsTypeError(() => Reflect.getOwnPropertyDescriptor(new Proxy(tGopd, { getOwnPropertyDescriptor() { return 42; } }), "a")),
          throwsTypeError(() => Reflect.getOwnPropertyDescriptor(new Proxy(tGopd, { getOwnPropertyDescriptor() { return undefined; } }), "nc")),
          throwsTypeError(() => Reflect.getOwnPropertyDescriptor(new Proxy(tGopd, { getOwnPropertyDescriptor() { return { value: 1, configurable: false }; } }), "a")),
          throwsTypeError(() => Reflect.getOwnPropertyDescriptor(new Proxy(tGopd, { getOwnPropertyDescriptor() { return { value: 2, writable: false, configurable: false }; } }), "nc"))
        );

        // 8. defineProperty invariants
        const tDef = { a: 1 };
        Object.defineProperty(tDef, "ncw", { value: 2, writable: true, configurable: false });
        console.log(
          "inv_def:",
          throwsTypeError(() => Reflect.defineProperty(new Proxy(tDef, { defineProperty() { return true; } }), "z", { value: 1, configurable: false })),
          throwsTypeError(() => Reflect.defineProperty(new Proxy(tDef, { defineProperty() { return true; } }), "a", { configurable: false })),
          throwsTypeError(() => Reflect.defineProperty(new Proxy(tDef, { defineProperty() { return true; } }), "ncw", { writable: false }))
        );
        Object.preventExtensions(tDef);
        console.log(
          "inv_def_ne:",
          throwsTypeError(() => Reflect.defineProperty(new Proxy(tDef, { defineProperty() { return true; } }), "newProp", { value: 1 }))
        );

        // 9-12. getPrototypeOf, setPrototypeOf, isExtensible, preventExtensions invariants
        const tProto = {};
        Object.preventExtensions(tProto);
        console.log(
          "inv_proto_ext:",
          throwsTypeError(() => Object.getPrototypeOf(new Proxy({}, { getPrototypeOf() { return 123; } }))),
          throwsTypeError(() => Object.getPrototypeOf(new Proxy(tProto, { getPrototypeOf() { return null; } }))),
          Object.getPrototypeOf(new Proxy(tProto, { getPrototypeOf() { return Object.prototype; } })) === Object.prototype,
          throwsTypeError(() => Reflect.setPrototypeOf(new Proxy(tProto, { setPrototypeOf() { return true; } }), null)),
          Reflect.setPrototypeOf(new Proxy(tProto, { setPrototypeOf() { return true; } }), Object.prototype),
          throwsTypeError(() => Reflect.isExtensible(new Proxy({}, { isExtensible() { return false; } }))),
          throwsTypeError(() => Reflect.isExtensible(new Proxy(tProto, { isExtensible() { return true; } }))),
          throwsTypeError(() => Reflect.preventExtensions(new Proxy({}, { preventExtensions() { return true; } }))),
          Reflect.preventExtensions(new Proxy(tProto, { preventExtensions() { return true; } }))
        );
        "#,
    );
}

#[test]
fn parity_reflect_all_13_methods() {
    assert_v8_parity(
        "reflect_all_13",
        r#"
        function throwsTE(fn) {
          try { fn(); return false; } catch (e) { return e instanceof TypeError; }
        }

        // Reflect object shape & metadata
        console.log(
          "meta:",
          typeof Reflect,
          Reflect[Symbol.toStringTag],
          Object.prototype.toString.call(Reflect),
          Object.getPrototypeOf(Reflect) === Object.prototype,
          throwsTE(() => Reflect()),
          throwsTE(() => new Reflect())
        );

        // Method lengths
        console.log(
          "lens:",
          Reflect.apply.length,
          Reflect.construct.length,
          Reflect.defineProperty.length,
          Reflect.deleteProperty.length,
          Reflect.get.length,
          Reflect.getOwnPropertyDescriptor.length,
          Reflect.getPrototypeOf.length,
          Reflect.has.length,
          Reflect.isExtensible.length,
          Reflect.ownKeys.length,
          Reflect.preventExtensions.length,
          Reflect.set.length,
          Reflect.setPrototypeOf.length
        );

        // Reflect.apply
        function add(a, b) { return this.base + a + b; }
        console.log(
          "apply:",
          Reflect.apply(add, { base: 100 }, [20, 3]),
          Reflect.apply(Math.max, null, { length: 3, 0: 5, 1: 19, 2: 8 }),
          throwsTE(() => Reflect.apply(42, null, [])),
          throwsTE(() => Reflect.apply(add, null, 42))
        );

        // Reflect.construct with newTarget & BoundFn
        function Base(v) { this.v = v; }
        Base.prototype.kind = "base";
        function Sub() {}
        Sub.prototype.kind = "sub";
        const i1 = Reflect.construct(Base, [7]);
        const i2 = Reflect.construct(Base, [9], Sub);
        const BoundBase = Base.bind(null, 55);
        const i3 = Reflect.construct(BoundBase, [], Sub);
        console.log(
          "construct:",
          i1.v, i1.kind, i1 instanceof Base,
          i2.v, i2.kind, i2 instanceof Sub, i2 instanceof Base,
          i3.v, i3.kind,
          throwsTE(() => Reflect.construct(Base, [], undefined)),
          throwsTE(() => Reflect.construct(() => {}, [])),
          throwsTE(() => Reflect.construct(Base, [], () => {})),
          throwsTE(() => Reflect.construct(Base, 123))
        );

        // Reflect.get & Reflect.set with custom receiver + prototype chain
        const proto = {
          _x: 10,
          get x() { return this._x + 1; },
          set x(v) { this._x = v * 2; },
          plain: 5
        };
        const obj = Object.create(proto);
        const recv = { _x: 100 };
        console.log("get_recv:", Reflect.get(obj, "x", recv), Reflect.get(obj, "x"));
        console.log("set_recv_acc:", Reflect.set(obj, "x", 7, recv), recv._x, obj._x);
        console.log("set_recv_data:", Reflect.set(obj, "plain", 99, recv), recv.plain, obj.plain);
        console.log("set_recv_prim:", Reflect.set(obj, "plain", 88, 42));

        // Reflect.defineProperty returns boolean instead of throwing
        const sealedObj = { a: 1 };
        Object.defineProperty(sealedObj, "fixed", { value: 5, writable: false, configurable: false });
        Object.preventExtensions(sealedObj);
        console.log(
          "define:",
          Reflect.defineProperty(sealedObj, "a", { value: 2 }),
          sealedObj.a,
          Reflect.defineProperty(sealedObj, "fixed", { value: 6 }),
          Reflect.defineProperty(sealedObj, "fixed", { value: 5 }),
          Reflect.defineProperty(sealedObj, "newProp", { value: 1 }),
          throwsTE(() => Reflect.defineProperty(1, "a", {}))
        );

        // Reflect.deleteProperty
        const delObj = { a: 1 };
        Object.defineProperty(delObj, "b", { value: 2, configurable: false });
        console.log(
          "delete:",
          Reflect.deleteProperty(delObj, "a"),
          "a" in delObj,
          Reflect.deleteProperty(delObj, "b"),
          "b" in delObj,
          Reflect.deleteProperty(delObj, "missing")
        );

        // Reflect.has & Reflect.getOwnPropertyDescriptor
        console.log(
          "has_gopd:",
          Reflect.has(obj, "x"),
          Reflect.has(obj, "toString"),
          Reflect.has(obj, "missing"),
          Reflect.getOwnPropertyDescriptor(delObj, "b").configurable,
          Reflect.getOwnPropertyDescriptor(delObj, "missing")
        );

        // Reflect.ownKeys canonical order (indices -> strings -> symbols)
        const s1 = Symbol("s1");
        const s2 = Symbol("s2");
        const okObj = { b: 1, 2: "two", a: 2, 0: "zero", 10: "ten" };
        okObj[s1] = 1;
        okObj[s2] = 2;
        Object.defineProperty(okObj, "hidden", { value: 3, enumerable: false });
        const keys = Reflect.ownKeys(okObj);
        console.log(
          "ownKeys:",
          keys.slice(0, 6).join(","),
          keys[6] === s1,
          keys[7] === s2,
          keys.length
        );

        // Reflect.getPrototypeOf, setPrototypeOf, isExtensible, preventExtensions
        const a = {};
        const b = Object.create(a);
        console.log(
          "proto_ext:",
          Reflect.getPrototypeOf(b) === a,
          Reflect.setPrototypeOf(a, b), // cycle -> false
          Reflect.setPrototypeOf(b, null),
          Reflect.getPrototypeOf(b) === null,
          Reflect.isExtensible(b),
          Reflect.preventExtensions(b),
          Reflect.isExtensible(b),
          Reflect.setPrototypeOf(b, a), // non-extensible -> false
          Reflect.setPrototypeOf(b, null), // same proto -> true
          throwsTE(() => Reflect.setPrototypeOf(a, 123))
        );
        "#,
    );
}

#[test]
fn parity_weak_map_set_ref_and_symbols() {
    assert_v8_parity(
        "weak_map_set_ref",
        r#"
        function throwsTE(fn) {
          try { fn(); return false; } catch (e) { return e instanceof TypeError; }
        }

        // Metadata
        console.log(
          "meta:",
          WeakMap.length, WeakSet.length, WeakRef.length,
          WeakMap.prototype.constructor === WeakMap,
          WeakSet.prototype.constructor === WeakSet,
          WeakRef.prototype.constructor === WeakRef,
          Object.prototype.toString.call(new WeakMap()),
          Object.prototype.toString.call(new WeakSet()),
          Object.prototype.toString.call(new WeakRef({})),
          WeakMap.prototype[Symbol.toStringTag],
          WeakSet.prototype[Symbol.toStringTag],
          WeakRef.prototype[Symbol.toStringTag]
        );

        // WeakMap with iterable, Objects, and ES2023 non-registered Symbols
        const k1 = { id: 1 };
        const k2 = { id: 2 };
        const kSym = Symbol("local");
        const kReg = Symbol.for("global-reg");
        const wm = new WeakMap([[k1, "v1"], [kSym, "vsym"]]);
        console.log(
          "wm_ops:",
          wm.has(k1), wm.get(k1),
          wm.has(kSym), wm.get(kSym),
          wm.has(k2), wm.get(k2),
          wm.set(k2, "v2") === wm,
          wm.get(k2),
          wm.delete(k1), wm.has(k1), wm.delete(k1)
        );
        // Invalid keys: get/has/delete return undefined/false; set throws TypeError
        console.log(
          "wm_invalid:",
          wm.get(1), wm.get("a"), wm.get(null), wm.get(kReg),
          wm.has(1), wm.has(null), wm.has(kReg),
          wm.delete(1), wm.delete(undefined), wm.delete(kReg),
          throwsTE(() => wm.set(1, "x")),
          throwsTE(() => wm.set("a", "x")),
          throwsTE(() => wm.set(null, "x")),
          throwsTE(() => wm.set(undefined, "x")),
          throwsTE(() => wm.set(true, "x")),
          throwsTE(() => wm.set(kReg, "x"))
        );

        // WeakMap IteratorClose on invalid entry
        let wmClosed = false;
        const badIter = {
          [Symbol.iterator]() {
            let i = 0;
            return {
              next() {
                if (i++ === 0) return { value: [k1, 1], done: false };
                return { value: "not-an-object", done: false };
              },
              return() { wmClosed = true; return { done: true }; }
            };
          }
        };
        console.log("wm_iter_close:", throwsTE(() => new WeakMap(badIter)), wmClosed);

        // WeakSet with iterable, Objects, and ES2023 Symbols
        const ws = new WeakSet([k1, kSym]);
        console.log(
          "ws_ops:",
          ws.has(k1), ws.has(kSym), ws.has(k2),
          ws.add(k2) === ws, ws.has(k2),
          ws.delete(k1), ws.has(k1), ws.delete(k1),
          ws.has(1), ws.has(kReg), ws.delete(kReg),
          throwsTE(() => ws.add(1)),
          throwsTE(() => ws.add("str")),
          throwsTE(() => ws.add(null)),
          throwsTE(() => ws.add(kReg))
        );

        // WeakRef with Objects and Symbols
        const wrObj = new WeakRef(k1);
        const wrSym = new WeakRef(kSym);
        console.log(
          "wr_ops:",
          wrObj.deref() === k1,
          wrSym.deref() === kSym,
          throwsTE(() => new WeakRef()),
          throwsTE(() => new WeakRef(null)),
          throwsTE(() => new WeakRef(42)),
          throwsTE(() => new WeakRef("hi")),
          throwsTE(() => new WeakRef(kReg))
        );

        // Brand checks (incompatible receiver, including Proxy wrapping WeakMap/WeakSet/WeakRef)
        console.log(
          "brand:",
          throwsTE(() => WeakMap.prototype.get.call({}, k1)),
          throwsTE(() => WeakMap.prototype.set.call(new Proxy(wm, {}), k1, 1)),
          throwsTE(() => WeakSet.prototype.has.call({}, k1)),
          throwsTE(() => WeakSet.prototype.add.call(new Proxy(ws, {}), k1)),
          throwsTE(() => WeakRef.prototype.deref.call({})),
          throwsTE(() => WeakRef.prototype.deref.call(new Proxy(wrObj, {})))
        );
        "#,
    );
}

#[test]
fn weak_map_get_or_insert_es2026() {
    let out = run_kodra(
        r#"
        const wm = new WeakMap();
        const k1 = { name: "k1" };
        const k2 = { name: "k2" };
        const ks = Symbol("ks");
        let calls = 0;

        console.log(wm.getOrInsert(k1, 100));
        console.log(wm.getOrInsert(k1, 999));
        console.log(wm.get(k1));
        console.log(wm.getOrInsert(ks, "symVal"));
        console.log(wm.get(ks));

        const r1 = wm.getOrInsertComputed(k2, (k) => { calls++; return k.name + ":computed"; });
        const r2 = wm.getOrInsertComputed(k2, (k) => { calls++; return "never"; });
        console.log(r1, r2, calls);

        let badKey = false;
        let badCb = false;
        try { wm.getOrInsert(123, 1); } catch (e) { badKey = e instanceof TypeError; }
        try { wm.getOrInsertComputed(k2, 42); } catch (e) { badCb = e instanceof TypeError; }
        console.log(badKey, badCb);
        "#,
        false,
    );
    assert_eq!(
        out,
        "100\n100\n100\nsymVal\nsymVal\nk2:computed k2:computed 1\ntrue true"
    );
}

#[test]
fn parity_proxy_object_builtins_integration() {
    assert_v8_parity(
        "proxy_object_builtins",
        r#"
        const proto = { inherited: 1 };
        const target = Object.create(proto);
        target.a = 10;
        Object.defineProperty(target, "hidden", { value: 20, enumerable: false, configurable: true, writable: true });

        const traps = [];
        const p = new Proxy(target, {
          getOwnPropertyDescriptor(t, k) { traps.push("gopd:" + String(k)); return Reflect.getOwnPropertyDescriptor(t, k); },
          ownKeys(t) { traps.push("ownKeys"); return Reflect.ownKeys(t); },
          getPrototypeOf(t) { traps.push("getProto"); return Reflect.getPrototypeOf(t); },
          defineProperty(t, k, d) { traps.push("def:" + String(k)); return Reflect.defineProperty(t, k, d); },
          preventExtensions(t) { traps.push("prevExt"); return Reflect.preventExtensions(t); },
          isExtensible(t) { traps.push("isExt"); return Reflect.isExtensible(t); },
        });

        console.log(
          "own:",
          Object.hasOwn(p, "a"),
          Object.hasOwn(p, "inherited"),
          Object.prototype.hasOwnProperty.call(p, "hidden"),
          Object.prototype.propertyIsEnumerable.call(p, "a"),
          Object.prototype.propertyIsEnumerable.call(p, "hidden"),
          proto.isPrototypeOf(p)
        );

        const assigned = Object.assign({}, p);
        console.log("assign:", assigned.a, "hidden" in assigned);

        const descs = Object.getOwnPropertyDescriptors(p);
        console.log("descs:", descs.a.value, descs.hidden.value, descs.hidden.enumerable);

        Object.defineProperties(p, {
          b: { value: 30, enumerable: true, configurable: true, writable: true }
        });
        console.log("defProps:", target.b, Object.keys(p).join(","), Object.values(p).join(","));

        console.log("before_freeze:", Object.isSealed(p), Object.isFrozen(p));
        Object.freeze(p);
        console.log("after_freeze:", Object.isSealed(p), Object.isFrozen(p), Object.isFrozen(target));
        console.log("traps_fired:", traps.includes("gopd:a"), traps.includes("getProto"), traps.includes("prevExt"));
        "#,
    );
}

#[test]
fn gc_weak_map_ephemeron_weak_set_weak_ref_and_revoked_proxy() {
    let mut vm = Vm::new();
    vm.capture_output = true;
    vm.jit_enabled = false;

    vm.eval(
        r#"
        var liveKey = { id: "live" };
        var wm = new WeakMap();
        var ws = new WeakSet();

        // Reachable ephemeron chain: liveKey -> chainKey -> { tag: "chain-alive" }
        var chainVal = { tag: "chain-alive" };
        var chainKeyRef;
        (function setup() {
          var chainKey = { id: "chain" };
          chainKeyRef = new WeakRef(chainKey);
          wm.set(liveKey, { payload: "kept", link: chainKey });
          wm.set(chainKey, chainVal);

          // Unreachable key + ephemeron value (must be reclaimed!)
          var deadKey = { id: "dead" };
          var deadVal = { payload: "should-die" };
          globalThis.deadValRef = new WeakRef(deadVal);
          wm.set(deadKey, deadVal);

          // Unreachable cyclic ephemeron: cycA <-> cycB
          var cycA = {};
          var cycB = { back: cycA };
          cycA.next = cycB;
          wm.set(cycA, cycB);
          globalThis.cycRef = new WeakRef(cycA);

          // WeakSet: 1 live + 2 unreachable
          ws.add(liveKey);
          ws.add({ tmp: 1 });
          ws.add({ tmp: 2 });

          // WeakRef: 1 live + 1 dead
          globalThis.refLive = new WeakRef(liveKey);
          globalThis.refDead = new WeakRef({ ephemeral: 777 });

          // Proxy.revocable: target & handler live while active, freed once revoked!
          var pTarget = { secret: 123 };
          var pHandler = { get(t, k) { return t[k]; } };
          globalThis.pTargetRef = new WeakRef(pTarget);
          globalThis.pHandlerRef = new WeakRef(pHandler);
          globalThis.rev = Proxy.revocable(pTarget, pHandler);
        })();
        "#,
    )
    .expect("setup eval failed");

    // First GC: liveKey, chainKey (via ephemeron), and active revocable proxy target/handler stay alive;
    // deadKey, deadVal, cycA/cycB, WeakSet temporaries, and refDead target are collected!
    let stats1 = vm.collect_garbage();
    assert!(stats1.freed_objects > 0, "expected GC to free unreachable objects");

    // Verify internal table sizes directly on the Heap!
    let wm_atom = vm.interner.lookup("wm").unwrap();
    let wm_oid = vm.get_global(wm_atom).unwrap().as_obj_id().unwrap();
    assert_eq!(vm.heap.objects[wm_oid as usize].kind, ObjKind::WeakMap);
    let wmid = vm.heap.objects[wm_oid as usize].extra as usize;
    assert_eq!(
        vm.heap.weak_maps[wmid].entries.len(),
        2,
        "WeakMap should retain exactly liveKey + chainKey after GC"
    );

    let ws_atom = vm.interner.lookup("ws").unwrap();
    let ws_oid = vm.get_global(ws_atom).unwrap().as_obj_id().unwrap();
    assert_eq!(vm.heap.objects[ws_oid as usize].kind, ObjKind::WeakSet);
    let wsid = vm.heap.objects[ws_oid as usize].extra as usize;
    assert_eq!(
        vm.heap.weak_sets[wsid].items.len(),
        1,
        "WeakSet should retain exactly liveKey after GC"
    );

    vm.eval(
        r#"
        console.log("liveKey_kept:", wm.has(liveKey), wm.get(liveKey).payload);
        console.log("ephemeron_chain_kept:", chainKeyRef.deref() !== undefined, wm.get(chainKeyRef.deref()).tag);
        console.log("dead_ephemeron_freed:", deadValRef.deref() === undefined, cycRef.deref() === undefined);
        console.log("ws_live_kept:", ws.has(liveKey));
        console.log("weakref_gc:", refLive.deref() === liveKey, refDead.deref() === undefined);
        console.log("proxy_active_kept:", pTargetRef.deref() !== undefined, pHandlerRef.deref() !== undefined, rev.proxy.secret);

        // Now revoke proxy -> target & handler become eligible for GC!
        rev.revoke();
        "#,
    )
    .expect("post-gc1 eval failed");

    let _stats2 = vm.collect_garbage();

    vm.eval(
        r#"
        console.log("proxy_revoked_freed:", pTargetRef.deref() === undefined, pHandlerRef.deref() === undefined);
        "#,
    )
    .expect("post-gc2 eval failed");

    assert_eq!(
        vm.output_lines.join("\n"),
        [
            "liveKey_kept: true kept",
            "ephemeron_chain_kept: true chain-alive",
            "dead_ephemeron_freed: true true",
            "ws_live_kept: true",
            "weakref_gc: true true",
            "proxy_active_kept: true true 123",
            "proxy_revoked_freed: true true",
        ]
        .join("\n")
    );
}

#[test]
fn test262_host_and_multi_realm_conformance() {
    let src = r#"
        function throwsCtor(Ctor, fn) {
          try { fn(); return false; } catch (e) { return e instanceof Ctor; }
        }

        // 1. $262 basic host properties
        const ab = new ArrayBuffer(8);
        $262.detachArrayBuffer(ab);
        const imm = new ArrayBuffer(4).transferToImmutable();
        const sab = new SharedArrayBuffer(4);
        $262.gc();
        console.log(
          "host:",
          $262.global === globalThis,
          $262.evalScript("20 + 22"),
          ab.detached,
          ab.byteLength,
          throwsCtor(TypeError, () => $262.detachArrayBuffer(imm)),
          throwsCtor(TypeError, () => $262.detachArrayBuffer(sab))
        );

        // 2. $262.createRealm distinct intrinsics & evalScript
        const otherRealm = $262.createRealm();
        const other = otherRealm.global;
        otherRealm.evalScript("var secret = 123; this.exported = secret;");
        console.log(
          "realms:",
          other !== globalThis,
          other.Object !== Object,
          other.Array !== Array,
          other.TypeError !== TypeError,
          other.ArrayBuffer !== ArrayBuffer,
          other.Uint8Array !== Uint8Array,
          other.exported,
          otherRealm.evalScript("secret"),
          otherRealm.evalScript("Symbol.iterator") === Symbol.iterator
        );

        // 3. Cross-realm proto-from-ctor-realm (including recursive Proxy GetFunctionRealm)
        const OtherCtor = new other.Function();
        OtherCtor.prototype = null;
        const p1 = new Proxy(OtherCtor, {});
        const p2 = new Proxy(p1, {});
        const oObj = Reflect.construct(Object, [], OtherCtor);
        const oBool = Reflect.construct(Boolean, [true], OtherCtor);
        const oNum = Reflect.construct(Number, [7], OtherCtor);
        const oStr = Reflect.construct(String, ["hi"], OtherCtor);
        const oAb = Reflect.construct(ArrayBuffer, [4], OtherCtor);
        const oDv = Reflect.construct(DataView, [new ArrayBuffer(4)], OtherCtor);
        const oTa = Reflect.construct(Uint8Array, [2], OtherCtor);
        const oWm = Reflect.construct(WeakMap, [], OtherCtor);
        const oRec = Reflect.construct(Object, [], p2);
        console.log(
          "protoRealm:",
          Object.getPrototypeOf(oObj) === other.Object.prototype,
          Object.getPrototypeOf(oBool) === other.Boolean.prototype,
          Object.getPrototypeOf(oNum) === other.Number.prototype,
          Object.getPrototypeOf(oStr) === other.String.prototype,
          Object.getPrototypeOf(oAb) === other.ArrayBuffer.prototype,
          Object.getPrototypeOf(oDv) === other.DataView.prototype,
          Object.getPrototypeOf(oTa) === other.Uint8Array.prototype,
          Object.getPrototypeOf(oWm) === other.WeakMap.prototype,
          Object.getPrototypeOf(oRec) === other.Object.prototype
        );

        // 4. Cross-realm BigInt.prototype.valueOf via shared boxed-primitive store
        console.log("bigintCross:", BigInt.prototype.valueOf.call(other.Object(42n)) === 42n);

        // 5. Cross-realm Error.prototype.stack setter in BOTH directions (no recursion/crash)
        const setA = Object.getOwnPropertyDescriptor(Error.prototype, "stack").set;
        const setB = Object.getOwnPropertyDescriptor(other.Error.prototype, "stack").set;
        const errB = new other.Error("boom");
        setA.call(errB, "custom-stack");
        console.log(
          "errStack:",
          setA !== setB,
          errB.stack,
          throwsCtor(other.TypeError, () => setA.call(other.Error.prototype, "x")),
          throwsCtor(TypeError, () => setB.call(Error.prototype, "x"))
        );

        // 6. Cross-realm RegExp.prototype getters, Function.prototype.apply, String.prototype.toString
        const dotAllA = Object.getOwnPropertyDescriptor(RegExp.prototype, "dotAll").get;
        const dotAllB = Object.getOwnPropertyDescriptor(other.RegExp.prototype, "dotAll").get;
        console.log(
          "crossGetters:",
          throwsCtor(TypeError, () => dotAllA.call(other.RegExp.prototype)),
          throwsCtor(other.TypeError, () => dotAllB.call(RegExp.prototype)),
          throwsCtor(other.TypeError, () => new other.Function().apply(null, false)),
          throwsCtor(other.TypeError, () => other.String.prototype.toString.call(123))
        );

        // 7. Cross-realm revoked Proxy call uses active function's realm TypeError
        const foreignCall = otherRealm.evalScript(`
          (function() {
            var r = Proxy.revocable(function() {}, {});
            r.revoke();
            return r.proxy();
          })
        `);
        console.log("revokedRealm:", throwsCtor(other.TypeError, () => foreignCall()));
    "#;

    let expected = concat!(
        "host: true 42 true 0 true true\n",
        "realms: true true true true true true 123 123 true\n",
        "protoRealm: true true true true true true true true true\n",
        "bigintCross: true\n",
        "errStack: true custom-stack true true\n",
        "crossGetters: true true true true\n",
        "revokedRealm: true"
    );

    for use_jit in [false, true] {
        kodra_vm::proxy_reflect::clear_realm_registry();
        let mut vm = Vm::new();
        vm.capture_output = true;
        vm.jit_enabled = use_jit;
        if use_jit {
            vm.set_jit_backend(Box::new(CraneliftJit::new().expect("CraneliftJit init")));
        }
        kodra_vm::proxy_reflect::install_test262_host_object(&mut vm);
        vm.eval(src)
            .unwrap_or_else(|e| panic!("multi-realm(jit={use_jit}) failed: {e}"));
        assert_eq!(
            vm.output_lines.join("\n"),
            expected,
            "multi-realm(jit={use_jit}) mismatch"
        );
        kodra_vm::proxy_reflect::clear_realm_registry();
    }
}

#[test]
fn proxy_reflect_conformance_regressions() {
    let src = r#"
        // 1. BigInt is a constructor per Reflect.construct newTarget check
        const biInst = Reflect.construct(function() {}, [], BigInt);
        console.log("bigintNewTarget:", Object.getPrototypeOf(biInst) === BigInt.prototype);

        // 2. RegExp lastIndex writable:false descriptor preserved through Proxy defineProperty
        const re = /abc/;
        Object.defineProperty(re, "lastIndex", { writable: false });
        const reDesc = Object.getOwnPropertyDescriptor(re, "lastIndex");
        const pRe = new Proxy(new Proxy(re, {}), { defineProperty: null });
        let reDefFailed = false;
        try {
          Object.defineProperty(pRe, "lastIndex", { value: 5 });
        } catch (e) {
          reDefFailed = e instanceof TypeError;
        }
        console.log("reLastIndex:", reDesc.writable, reDesc.configurable, reDefFailed);

        // 3. Array.prototype has own length: 0 visible through Proxy has trap
        const pArrProto = new Proxy(Array.prototype, { has: undefined });
        const apLenDesc = Object.getOwnPropertyDescriptor(Array.prototype, "length");
        console.log(
          "arrProtoLen:",
          "length" in pArrProto,
          apLenDesc.value,
          apLenDesc.writable,
          apLenDesc.enumerable,
          apLenDesc.configurable
        );

        // 4. Reflect.construct validates ArrayBuffer/DataView/TypedArray args BEFORE newTarget.prototype
        let protoLookups = 0;
        const badNewTarget = new Proxy(function() {}, {
          get(t, k) {
            if (k === "prototype") protoLookups++;
            return Reflect.get(t, k);
          }
        });
        let abBad = false, dvBad = false, taBad = false;
        try { Reflect.construct(ArrayBuffer, [-1], badNewTarget); } catch (e) { abBad = e instanceof RangeError; }
        try { Reflect.construct(DataView, [{}], badNewTarget); } catch (e) { dvBad = e instanceof TypeError; }
        try { Reflect.construct(Uint8Array, [-1], badNewTarget); } catch (e) { taBad = e instanceof RangeError; }
        console.log("argOrder:", abBad, dvBad, taBad, protoLookups);
    "#;

    let expected = concat!(
        "bigintNewTarget: true\n",
        "reLastIndex: false false true\n",
        "arrProtoLen: true 0 true false false\n",
        "argOrder: true true true 0"
    );

    assert_eq!(run_kodra(src, false), expected, "interpreter mismatch");
    assert_eq!(run_kodra(src, true), expected, "JIT mismatch");
}

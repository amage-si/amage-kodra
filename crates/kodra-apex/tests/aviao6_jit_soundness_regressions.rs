//! Permanent JIT soundness regression tests (Waves 1–3 + Agent 1 JIT Audit BUG-1..10):
//! asserts exact parity between interpreter (`jit_enabled = false`) and `ApexBackend` (Tier 2 + Tier 3).

use kodra_apex::ApexBackend;
use kodra_vm::Vm;

fn run_both(src: &str) -> String {
    let mut interp = Vm::new();
    interp.jit_enabled = false;
    let interp_val = interp
        .eval(src)
        .unwrap_or_else(|e| panic!("interpreter failed: {e}"));
    let interp_out = interp.val_to_rust_string(interp_val);

    let mut jit = Vm::new();
    jit.jit_enabled = true;
    jit.set_jit_backend(Box::new(ApexBackend::new()));
    let jit_val = jit
        .eval(src)
        .unwrap_or_else(|e| panic!("JIT failed: {e}"));
    let jit_out = jit.val_to_rust_string(jit_val);

    assert_eq!(
        jit_out, interp_out,
        "JIT vs Interpreter divergence!\nJIT:    {jit_out}\nINTERP: {interp_out}"
    );
    jit_out
}

#[test]
fn jit_soundness_agent1_sroa_cfg_merge_and_aliases() {
    let out = run_both(
        r#"
        // BUG-1 (CFG merge SROA), BUG-2 (uninit extra regs), BUG-3 (alias overwrite & undefined sentinel)
        function ea05(flag) {
            let x = { v: 42 };
            let y = x;
            if (flag) x = 999;
            return y.v;
        }
        function ea14(flag) {
            let x = { v: 10 };
            if (flag) x = undefined;
            return x === undefined ? -1 : x.v;
        }
        function cfgMerge(n) {
            let acc = 0;
            for (let i = 0; i < n; i++) {
                let obj = { a: i, b: i + 1 };
                if (i % 2 === 0) obj = { a: i * 2, b: i * 3 };
                acc += obj.a + obj.b;
            }
            return acc;
        }
        let s = 0;
        for (let i = 0; i < 600; i++) {
            s += ea05((i & 1) === 0);
            s += ea14((i & 1) === 0);
        }
        s + ":" + cfgMerge(200)
        "#,
    );
    assert!(out.contains(':'));
}

#[test]
fn jit_soundness_agent1_proto_epoch_sparse_len_and_getters() {
    let out = run_both(
        r#"
        // BUG-6: StoreSlot on prototype must bump proto_epoch
        const proto = { x: 1 };
        const child = Object.create(proto);
        function readChild(o) { return o.x; }
        function writeProto(p, v) { p.x = v; }
        let r1 = 0;
        for (let i = 0; i < 500; i++) r1 = readChild(child);
        for (let i = 0; i < 500; i++) writeProto(proto, 2);
        const r2 = readChild(child);

        // BUG-7: LoadLazyArrayLen > i32::MAX
        function lazyBigLen() {
            const a = [];
            a.length = 0x80000001;
            return a.length;
        }
        let big = 0;
        for (let i = 0; i < 500; i++) big = lazyBigLen();

        // BUG-9: const for-of with getter mutating array (push / pop)
        function forOfMut() {
            let sum = 0;
            for (let k = 0; k < 50; k++) {
                const a = [1, 2];
                const obj = { get v() { if (a.length < 3) a.push(10); return 1; } };
                for (const x of a) sum += x + obj.v;
            }
            return sum;
        }
        let fm = 0;
        for (let i = 0; i < 60; i++) fm = forOfMut();

        // BUG-10: globalThis non-writable property must not be overwritten in loop
        Object.defineProperty(globalThis, "__nw_test_prop", { value: 10, writable: false, configurable: true });
        function tryOverwrite() {
            for (let i = 0; i < 400; i++) {
                __nw_test_prop = 248;
            }
            return __nw_test_prop;
        }
        const nw = tryOverwrite();

        [r1, r2, big, fm, nw].join(",")
        "#,
    );
    assert_eq!(out, "1,2,2147483649,800,10");
}

#[test]
fn jit_soundness_wave1_ushr_and_custom_iter_close() {
    let out = run_both(
        r#"
        // BUG-4: UshrI32ToVal + negative numbers (node-forge SHA/AES bit ops)
        function ushrMix(x) {
            let a = x;
            for (let i = 0; i < 16; i++) {
                a = ((a >>> 7) ^ (a << 25) ^ (a >>> 18) ^ (a << 14) ^ (a >>> 3)) >>> 0;
            }
            return a;
        }
        let u = 0;
        for (let i = 0; i < 600; i++) u = (u + ushrMix(0xdeadbeef ^ i)) >>> 0;

        // BUG-5 + loop_iter_close: early break in for-of must invoke custom iterator `.return()`
        let closed = 0;
        function testIterClose() {
            const iterable = {
                [Symbol.iterator]() {
                    let i = 0;
                    return {
                        next() { return { value: ++i, done: i > 5 }; },
                        return() { closed++; return { value: undefined, done: true }; }
                    };
                }
            };
            let s = 0;
            for (let k = 0; k < 200; k++) {
                for (const v of iterable) {
                    s += v;
                    if (v === 2) break;
                }
            }
            return s;
        }
        const iterSum = testIterClose();
        u + ":" + iterSum + ":" + closed
        "#,
    );
    assert!(out.ends_with(":600:200"), "unexpected output: {out}");
}

#[test]
fn jit_soundness_async_thenable_wrap_proxy_splice_and_new_target_param() {
    let run_async = |jit_enabled: bool| -> String {
        let mut vm = Vm::new();
        vm.jit_enabled = jit_enabled;
        if jit_enabled {
            vm.set_jit_backend(Box::new(ApexBackend::new()));
        }
        vm.eval(
            r#"
            globalThis.__res = "pending";
            (async () => {
                // 1. Baseline async JIT `Op::WrapPromise` MUST adopt custom thenables on every call
                let thenCalls = 0;
                const mapper = async (v) => ({
                    then(resolve) {
                        thenCalls++;
                        resolve(v * 2);
                    }
                });
                let sum = 0;
                for (let i = 0; i < 40; i++) {
                    sum += await mapper(i);
                }

                // 2. `Array.prototype.splice` with huge length + Proxy Symbol.species target must invoke defineProperty trap
                const arr = ["a", , "stop"];
                let stopCaught = false;
                const targetProxy = new Proxy([], {
                    defineProperty(t, k, d) {
                        if (k === "0" || k === "1") return Reflect.defineProperty(t, k, d);
                        throw new Error("STOP_SPLICE");
                    }
                });
                arr.constructor = { [Symbol.species]: function() { return targetProxy; } };
                const srcProxy = new Proxy(arr, {
                    get(t, k, r) { return k === "length" ? 2 ** 53 + 2 : Reflect.get(t, k, r); }
                });
                try {
                    Array.prototype.splice.call(srcProxy, 0, 2 ** 53 + 4);
                } catch (e) {
                    stopCaught = e.message === "STOP_SPLICE";
                }

                // 3. `new.target` in default parameter of function inside class static block
                let ntOut = "";
                class C {
                    static {
                        const f = function(x = typeof new.target) {
                            if (new.target) { this.t = x; return; }
                            return x;
                        };
                        ntOut = f() + "|" + (new f()).t;
                    }
                }

                globalThis.__res = thenCalls + ":" + sum + ":" + stopCaught + ":" + ntOut;
            })();
            "#,
        )
        .unwrap_or_else(|e| panic!("eval failed (jit={jit_enabled}): {e}"));
        vm.drain_microtasks();
        let v = vm.eval("globalThis.__res").unwrap();
        vm.val_to_rust_string(v)
    };

    let interp_out = run_async(false);
    let jit_out = run_async(true);
    assert_eq!(jit_out, interp_out);
    assert_eq!(jit_out, "40:1560:true:undefined|function");
}

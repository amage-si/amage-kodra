use kodra_vm::{
    InMemoryModuleLoader, PromiseState, Value, Vm,
};
use std::collections::VecDeque;

#[derive(Default)]
struct MockHost {
    pending: VecDeque<(String, u32)>, // (key, promise_oid)
    calls: Vec<String>,
}

fn host_fetch_async(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let key = args
        .first()
        .copied()
        .map(|v| vm.val_to_rust_string(v))
        .unwrap_or_default();
    let (prom_oid, _pid) = vm.alloc_pending_promise();
    let prom_val = Value::from_obj_id(prom_oid);
    vm.push_host_root(prom_val);
    if let Some(host) = vm.host_data_mut::<MockHost>() {
        host.calls.push(key.clone());
        host.pending.push_back((key, prom_oid));
    }
    Ok(prom_val)
}

fn setup_host_vm() -> Vm {
    let mut vm = Vm::new();
    vm.set_host_data(Box::new(MockHost::default()));
    let global = vm.global_obj;
    vm.define_native_method(global, "__hostAsync", 1, host_fetch_async);
    vm
}

#[test]
fn suspended_async_await_sequential_and_batch_promise_all() {
    let mut vm = setup_host_vm();
    let res_val = vm
        .eval(
            r#"
            async function helper(k) {
                const v = await __hostAsync(k);
                return v + "!";
            }
            async function run() {
                const a = await __hostAsync("first");
                const [b, c] = await Promise.all([helper("second"), helper("third")]);
                return a + "|" + b + "|" + c;
            }
            run();
            "#,
        )
        .expect("eval should succeed");
    let main_oid = res_val.as_obj_id().expect("run() must return a Promise");
    vm.push_host_root(res_val);
    assert_eq!(vm.promise_state(main_oid).map(|(s, _)| s), Some(PromiseState::Pending));

    // Turn 1: only "first" should be queued so far.
    let (k1, p1) = vm.host_data_mut::<MockHost>().unwrap().pending.pop_front().unwrap();
    assert_eq!(k1, "first");
    assert!(vm.host_data_mut::<MockHost>().unwrap().pending.is_empty());

    // Trigger GC while suspended to prove GC roots the suspended async frame + promise!
    let _ = vm.collect_garbage();

    let v1 = vm.alloc_string_val("ONE");
    assert!(vm.settle_promise_obj(p1, PromiseState::Fulfilled, v1));
    vm.drain_microtasks();
    assert_eq!(vm.promise_state(main_oid).map(|(s, _)| s), Some(PromiseState::Pending));

    // Turn 2: BOTH "second" and "third" must be queued together in a single batch!
    let batch: Vec<(String, u32)> = vm
        .host_data_mut::<MockHost>()
        .unwrap()
        .pending
        .drain(..)
        .collect();
    assert_eq!(batch.len(), 2, "Promise.all must queue both async calls in one turn");
    assert_eq!(batch[0].0, "second");
    assert_eq!(batch[1].0, "third");

    let _ = vm.collect_garbage();

    let v2 = vm.alloc_string_val("TWO");
    let v3 = vm.alloc_string_val("THREE");
    vm.settle_promise_obj(batch[0].1, PromiseState::Fulfilled, v2);
    vm.settle_promise_obj(batch[1].1, PromiseState::Fulfilled, v3);
    vm.drain_microtasks();

    let (state, out) = vm.promise_state(main_oid).expect("main promise");
    assert_eq!(state, PromiseState::Fulfilled);
    assert_eq!(vm.val_to_rust_string(out), "ONE|TWO!|THREE!");
    assert!(vm.unhandled_rejection_reasons().is_empty());
}

#[test]
fn suspended_async_await_try_catch_finally_and_rejection() {
    let mut vm = setup_host_vm();
    let res_val = vm
        .eval(
            r#"
            let log = [];
            async function run() {
                let caught = "";
                try {
                    await __hostAsync("boom");
                    log.push("unreachable");
                } catch (e) {
                    caught = "caught:" + e.message;
                } finally {
                    log.push("finally");
                }
                const ok = await __hostAsync("after");
                return caught + ":" + ok + ":" + log.join(",");
            }
            run();
            "#,
        )
        .expect("eval should succeed");
    let main_oid = res_val.as_obj_id().unwrap();
    vm.push_host_root(res_val);

    let (k1, p1) = vm.host_data_mut::<MockHost>().unwrap().pending.pop_front().unwrap();
    assert_eq!(k1, "boom");
    let err = vm.alloc_error_with_name("Error", "db read failed");
    vm.settle_promise_obj(p1, PromiseState::Rejected, err);
    vm.drain_microtasks();

    let (k2, p2) = vm.host_data_mut::<MockHost>().unwrap().pending.pop_front().unwrap();
    assert_eq!(k2, "after");
    let ok = vm.alloc_string_val("OK");
    vm.settle_promise_obj(p2, PromiseState::Fulfilled, ok);
    vm.drain_microtasks();

    let (state, out) = vm.promise_state(main_oid).unwrap();
    assert_eq!(state, PromiseState::Fulfilled);
    assert_eq!(vm.val_to_rust_string(out), "caught:db read failed:OK:finally");
    assert!(
        vm.unhandled_rejection_reasons().is_empty(),
        "caught rejection must not be reported as unhandled"
    );
}

#[test]
fn suspended_async_unhandled_rejection_and_module_namespace_and_proto_epoch() {
    let mut vm = setup_host_vm();
    let mut loader = InMemoryModuleLoader::new();
    loader.insert(
        "convex:/tasks.js",
        r#"
        export const getTask = {
            isQuery: true,
            async invokeQuery(argsJson) {
                const args = JSON.parse(argsJson);
                const doc = await __hostAsync("doc:" + args[0].id);
                return JSON.stringify({ ok: true, doc });
            }
        };
        "#,
    );
    vm.module_state.loader = Some(Box::new(loader));
    let ns = kodra_vm::modules::eval_module(&mut vm, "convex:/tasks.js").expect("module eval");
    vm.push_host_root(ns);

    let epoch_before = vm.proto_epoch();
    let export = vm.get_prop_str(ns, "getTask").expect("export getTask");
    assert_eq!(vm.get_prop_str(export, "isQuery").unwrap(), Value::TRUE);
    let invoke = vm.get_prop_str(export, "invokeQuery").expect("invokeQuery");
    let arg = vm.alloc_string_val(r#"[{"id":"42"}]"#);
    let global = Value::from_obj_id(vm.global_obj);
    let prom = vm.call_value(invoke, global, &[arg]).expect("invokeQuery call");
    vm.push_host_root(prom);
    vm.drain_microtasks();

    let (k, p_oid) = vm.host_data_mut::<MockHost>().unwrap().pending.pop_front().unwrap();
    assert_eq!(k, "doc:42");
    let val = vm.alloc_string_val("hello");
    vm.settle_promise_obj(p_oid, PromiseState::Fulfilled, val);
    vm.drain_microtasks();

    let (st, res) = vm.promise_state(prom.as_obj_id().unwrap()).unwrap();
    assert_eq!(st, PromiseState::Fulfilled);
    assert_eq!(vm.val_to_rust_string(res), r#"{"ok":true,"doc":"hello"}"#);
    assert_eq!(vm.proto_epoch(), epoch_before, "clean request must not bump proto_epoch");

    // Mutating Object.prototype must bump proto_epoch so warm pools know to evict!
    vm.eval("Object.prototype.__dirty = 1;").unwrap();
    assert_ne!(vm.proto_epoch(), epoch_before);
}

#[test]
fn suspended_for_await_of_custom_async_iterator_like_convex_query_collect() {
    let mut vm = setup_host_vm();
    let res_val = vm
        .eval(
            r#"
            const stream = {
                i: 0,
                [Symbol.asyncIterator]() { return this; },
                async next() {
                    const idx = this.i++;
                    const raw = await __hostAsync("row:" + idx);
                    if (raw === "DONE") return { value: undefined, done: true };
                    return { value: raw, done: false };
                },
                return() {
                    return Promise.resolve({ value: undefined, done: true });
                }
            };
            async function collect() {
                const out = [];
                for await (const item of stream) {
                    out.push(item);
                }
                return out.join(",");
            }
            collect();
            "#,
        )
        .expect("eval should succeed");
    let main_oid = res_val.as_obj_id().unwrap();
    vm.push_host_root(res_val);

    for (expected_key, reply) in [("row:0", "A"), ("row:1", "B"), ("row:2", "C"), ("row:3", "DONE")] {
        let (k, p) = vm.host_data_mut::<MockHost>().unwrap().pending.pop_front().unwrap();
        assert_eq!(k, expected_key);
        let v = vm.alloc_string_val(reply);
        vm.settle_promise_obj(p, PromiseState::Fulfilled, v);
        vm.drain_microtasks();
    }

    let (state, out) = vm.promise_state(main_oid).unwrap();
    assert_eq!(state, PromiseState::Fulfilled);
    assert_eq!(vm.val_to_rust_string(out), "A,B,C");
}

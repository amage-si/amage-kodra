use kodra_ast::Interner;
use kodra_vm::{Value, Vm};
use kodra_wasm_aot::dynamic_emit::{INITIAL_SP, KODRA_SP_EXPORT};
use kodra_wasm_aot::{
    compile_chunk_dynamic, compile_program_dynamic, set_native_method, CompileMode,
    DynamicCompileOptions, LowerStrategy, WasmDynamicRuntime, WasmHostRuntime,
};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::process::Command;
use std::time::Instant;
use wasmtime::Val;

fn validate_wasm32(bytes: &[u8]) {
    let engine = wasmtime::Engine::default();
    wasmtime::Module::validate(&engine, bytes)
        .expect("wasmtime/wasmparser failed to validate emitted wasm32 module");
}

fn read_sp(store: &mut wasmtime::Store<Vm>, inst: &kodra_wasm_aot::WasmModuleInstance) -> i32 {
    let g = inst
        .instance
        .get_global(&mut *store, KODRA_SP_EXPORT)
        .expect("missing __kodra_sp export");
    match g.get(&mut *store) {
        Val::I32(v) => v,
        other => panic!("unexpected __kodra_sp type: {other:?}"),
    }
}

fn val_to_string(vm: &Vm, v: Value) -> String {
    vm.val_to_rust_string(v)
}

#[test]
fn test_w1_objects_strings_arrays_templates_for_of_json() {
    let src = r#"
        function summarizeOrders(jsonInput, bonusTag) {
            const items = JSON.parse(jsonInput);
            const enriched = [];
            let sum = 0;
            for (const item of items) {
                if (item.skip) continue;
                const merged = { ...item, tag: bonusTag };
                enriched.push(merged);
                sum += item.price * item.qty;
                if (sum > 100000) break;
            }

            // for..in, delete, `in`, typeof, instanceof, spread arrays
            const meta = { currency: "BRL", temp: 123, count: enriched.length };
            delete meta.temp;
            const keys = [];
            for (const k in meta) {
                keys.push(k);
            }
            const allKeys = [...keys, "checked"];
            const hasCurrency = "currency" in meta;
            const isArr = allKeys instanceof Array;
            const kind = typeof bonusTag;

            // Array.prototype.map / filter / reduce with nested arrow closures
            const labels = enriched
                .filter((x) => x.price >= 10)
                .map((x) => `${x.name}:${x.price * x.qty}[${x.tag}]`);
            const totalQty = enriched.reduce((acc, x) => acc + x.qty, 0);
            const bigId = 1000000000000n;
            const bigChecks = (typeof bigId === "bigint") && (bigId === 1000000000000n) && !0n && !!bigId;

            return JSON.stringify({
                sum: Math.round(sum * 100) / 100,
                count: enriched.length,
                totalQty,
                labels,
                allKeys,
                hasCurrency,
                isArr,
                kind,
                bigId: `${bigId}`,
                bigChecks,
                summary: `total=${sum} (${enriched.length} items)`,
            });
        }

        function readThisPrefix(suffix) {
            return `${this.prefix}-${suffix}`;
        }
    "#;

    let input_json = r#"[
        {"name":"widget","price":25.5,"qty":2,"skip":false},
        {"name":"ignore","price":999,"qty":1,"skip":true},
        {"name":"bolt","price":5,"qty":4,"skip":false},
        {"name":"sensor","price":40,"qty":3,"skip":false}
    ]"#;

    // 1) Reference execution in kodra-vm interpreter
    let mut ref_vm = Vm::new();
    ref_vm.eval(src).expect("ref_vm eval failed");
    let expected_json = {
        let f_atom = ref_vm.interner.intern("summarizeOrders");
        let f = ref_vm.get_global(f_atom).unwrap();
        let a0 = Value::from_str_id(ref_vm.heap.alloc_str(input_json));
        let a1 = Value::from_str_id(ref_vm.heap.alloc_str("VIP"));
        let res = ref_vm.call_value(f, Value::UNDEFINED, &[a0, a1]).unwrap();
        val_to_string(&ref_vm, res)
    };

    // 2) DynamicHost AOT compilation & execution in Wasmtime 51 (Structured CFG)
    let runtime = WasmDynamicRuntime::new().expect("WasmDynamicRuntime::new failed");
    let mut store = runtime.new_store(Vm::new());
    let (report, inst) = runtime
        .compile_and_instantiate_js(&mut store, src, true)
        .expect("compile_and_instantiate_js failed");

    validate_wasm32(&report.wasm_bytes);
    assert_eq!(report.mode, CompileMode::DynamicHost);
    assert!(report.exports.iter().any(|e| e.name == "summarizeOrders"));
    assert_eq!(
        inst.export_info("summarizeOrders").unwrap().strategy,
        LowerStrategy::Structured
    );

    let arg0 = Value::from_str_id(store.data_mut().heap.alloc_str(input_json));
    let arg1 = Value::from_str_id(store.data_mut().heap.alloc_str("VIP"));
    let wasm_res = runtime
        .call_fn(&mut store, &inst, "summarizeOrders", Value::UNDEFINED, &[arg0, arg1])
        .expect("wasm summarizeOrders call failed");
    let wasm_json = val_to_string(store.data(), wasm_res);
    assert_eq!(wasm_json, expected_json);
    assert_eq!(read_sp(&mut store, &inst), INITIAL_SP);

    // Verify `this` binding inside DynamicHost Wasm (`Op::LoadThis`)
    let this_obj = {
        let vm = store.data_mut();
        let oid = vm.heap.alloc_plain_obj();
        let p_atom = vm.interner.intern("prefix");
        let p_val = Value::from_str_id(vm.heap.alloc_str("W1"));
        vm.heap.set_own_prop(oid, p_atom, p_val);
        Value::from_obj_id(oid)
    };
    let sfx = Value::from_str_id(store.data_mut().heap.alloc_str("ok"));
    let this_res = runtime
        .call_fn(&mut store, &inst, "readThisPrefix", this_obj, &[sfx])
        .expect("readThisPrefix failed");
    assert_eq!(val_to_string(store.data(), this_res), "W1-ok");

    // 3) Verify BrTable lowering + compile_chunk_dynamic parity!
    let mut store_bt = runtime.new_store(Vm::new());
    let (rep_bt, inst_bt) = runtime
        .compile_and_instantiate_js_with_options(
            &mut store_bt,
            src,
            true,
            DynamicCompileOptions {
                force_br_table: true,
                ..DynamicCompileOptions::default()
            },
        )
        .expect("br_table compile failed");
    validate_wasm32(&rep_bt.wasm_bytes);
    assert_eq!(
        inst_bt.export_info("summarizeOrders").unwrap().strategy,
        LowerStrategy::BrTable
    );
    let a0 = Value::from_str_id(store_bt.data_mut().heap.alloc_str(input_json));
    let a1 = Value::from_str_id(store_bt.data_mut().heap.alloc_str("VIP"));
    let bt_res = runtime
        .call_fn(&mut store_bt, &inst_bt, "summarizeOrders", Value::UNDEFINED, &[a0, a1])
        .unwrap();
    assert_eq!(val_to_string(store_bt.data(), bt_res), expected_json);

    // Also test standalone `compile_chunk_dynamic` API directly
    let mut interner = Interner::new();
    let ast = kodra_parser::parse(src, &mut interner).unwrap();
    let prog = kodra_bytecode::compile(&ast, &mut interner).unwrap();
    let cidx = prog
        .chunks
        .iter()
        .enumerate()
        .skip(1)
        .find(|(_, c)| c.name == interner.lookup("summarizeOrders"))
        .map(|(i, _)| i)
        .unwrap();
    let single_rep = compile_chunk_dynamic(&prog, cidx, "entry", DynamicCompileOptions::default())
        .expect("compile_chunk_dynamic failed");
    validate_wasm32(&single_rep.wasm_bytes);
    assert_eq!(single_rep.exports.len(), 1);
    assert_eq!(single_rep.exports[0].name, "entry");
}

#[test]
fn test_w1_convex_billing_resumo_cobranca_parity_and_bench() {
    // Exact Convex-style billing workload from `benchmarks/04_resumo_cobranca.js`
    let billing_src = r#"
        function makeFaturas(n) {
            const out = [];
            for (let i = 0; i < n; i++) {
                out.push({
                    id: i,
                    clienteId: i % 500,
                    valor: 100 + (i % 900) * 1.5,
                    pago: i % 3 === 0 ? 1 : 0,
                    vencido: i % 5 === 0 ? 1 : 0,
                    multa: i % 5 === 0 ? 12.5 : 0,
                });
            }
            return out;
        }

        function resumoCobranca(faturas) {
            let totalPago = 0;
            let totalAberto = 0;
            let totalVencido = 0;
            let qtdPagas = 0;
            let qtdVencidas = 0;
            const len = faturas.length;
            for (let i = 0; i < len; i++) {
                const f = faturas[i];
                if (f.pago === 1) {
                    totalPago += f.valor;
                    qtdPagas++;
                } else {
                    totalAberto += f.valor;
                    if (f.vencido === 1) {
                        totalVencido += f.valor + f.multa;
                        qtdVencidas++;
                    }
                }
            }
            return { totalPago, totalAberto, totalVencido, qtdPagas, qtdVencidas };
        }

        function runBillingPasses(faturas, passes) {
            let acc = 0;
            for (let r = 0; r < passes; r++) {
                const res = resumoCobranca(faturas);
                acc += res.totalPago + res.totalVencido + res.qtdPagas;
            }
            return Math.round(acc);
        }
    "#;

    // 1) Compile to DynamicHost .wasm & instantiate in Wasmtime 51
    let runtime = WasmHostRuntime::new().expect("WasmHostRuntime::new failed");
    let mut store = runtime.new_store(Vm::new());
    let (report, inst) = runtime
        .compile_and_instantiate_js(&mut store, billing_src, true)
        .expect("billing compile_and_instantiate_js failed");

    validate_wasm32(&report.wasm_bytes);
    assert_eq!(report.mode, CompileMode::DynamicHost);

    // Build 20,000 invoices inside Wasm!
    let t_make = Instant::now();
    let faturas = runtime
        .call_fn(
            &mut store,
            &inst,
            "makeFaturas",
            Value::UNDEFINED,
            &[Value::from_int(20_000)],
        )
        .expect("wasm makeFaturas failed");
    let make_ms = t_make.elapsed().as_secs_f64() * 1000.0;

    // Warmup + single detailed result check
    let one_res = runtime
        .call_fn(&mut store, &inst, "resumoCobranca", Value::UNDEFINED, &[faturas])
        .expect("wasm resumoCobranca warmup failed");

    // 25 passes = 500,000 object reads inside Wasmtime 51!
    let t_bench = Instant::now();
    let wasm_acc = runtime
        .call_fn(
            &mut store,
            &inst,
            "runBillingPasses",
            Value::UNDEFINED,
            &[faturas, Value::from_int(25)],
        )
        .expect("wasm runBillingPasses failed");
    let bench_ms = t_bench.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(read_sp(&mut store, &inst), INITIAL_SP);

    let wasm_json = {
        let vm = store.data();
        kodra_vm::json::json_stringify(one_res, &vm.heap, &vm.interner)
            .unwrap()
            .unwrap()
    };

    // 2) Exact bit-for-bit parity vs `kodra-vm` interpreter
    let mut ref_vm = Vm::new();
    ref_vm.eval(billing_src).unwrap();
    let ref_faturas = ref_vm.eval("makeFaturas(20000);").unwrap();
    let ref_one = {
        let a = ref_vm.interner.intern("resumoCobranca");
        let f = ref_vm.get_global(a).unwrap();
        ref_vm.call_value(f, Value::UNDEFINED, &[ref_faturas]).unwrap()
    };
    let ref_acc = {
        let a = ref_vm.interner.intern("runBillingPasses");
        let f = ref_vm.get_global(a).unwrap();
        ref_vm
            .call_value(f, Value::UNDEFINED, &[ref_faturas, Value::from_int(25)])
            .unwrap()
    };
    let ref_json = kodra_vm::json::json_stringify(ref_one, &ref_vm.heap, &ref_vm.interner)
        .unwrap()
        .unwrap();

    assert_eq!(
        wasm_acc.bits(),
        ref_acc.bits(),
        "bit-for-bit mismatch vs kodra-vm: wasm=0x{:016x} ({:?}), vm=0x{:016x} ({:?})",
        wasm_acc.bits(),
        wasm_acc,
        ref_acc.bits(),
        ref_acc
    );
    assert_eq!(wasm_json, ref_json);

    // 3) Exact parity vs Node.js (v24.22.1) when available in PATH
    if let Ok(output) = Command::new("node")
        .arg("-e")
        .arg(format!(
            "{billing_src}\nconst f = makeFaturas(20000);\nconsole.log(JSON.stringify(resumoCobranca(f)));\nconsole.log(runBillingPasses(f, 25));"
        ))
        .output()
    {
        if output.status.success() {
            let stdout = String::from_utf8_lossy(&output.stdout);
            let mut lines = stdout.lines();
            let node_json = lines.next().unwrap_or("");
            let node_acc = lines.next().unwrap_or("");
            assert_eq!(wasm_json, node_json, "mismatch vs Node.js resumoCobranca JSON");
            assert_eq!(
                val_to_string(store.data(), wasm_acc),
                node_acc,
                "mismatch vs Node.js 25-pass checksum"
            );
        }
    }

    println!(
        "[W1 resumoCobranca] .wasm size = {} bytes | imports = {} ({:?}) | makeFaturas(20k) = {:.2} ms | 25 passes (500k reads) = {:.2} ms | checksum = {}",
        report.wasm_bytes.len(),
        report.imported_host_fns.len(),
        report.imported_host_fns,
        make_ms,
        bench_ms,
        val_to_string(store.data(), wasm_acc)
    );
}

#[derive(Clone)]
struct MockInvoiceRow {
    id: String,
    tenant_id: String,
    customer: String,
    category: String,
    amount_cents: i32,
    status: String,
}

#[derive(Clone)]
struct MockAccountRow {
    id: String,
    name: String,
    plan: String,
    credit_limit_cents: i32,
}

struct MockConvexDb {
    accounts: BTreeMap<String, MockAccountRow>,
    invoices: Vec<MockInvoiceRow>,
}

thread_local! {
    static MOCK_DB: RefCell<Option<MockConvexDb>> = const { RefCell::new(None) };
}

fn host_db_get(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let id_val = args.first().copied().unwrap_or(Value::UNDEFINED);
    if !id_val.is_str() {
        return Err(vm.throw_type_error("ctx.db.get(id) requires a string id"));
    }
    let id = vm.val_to_rust_string(id_val);
    let found = MOCK_DB.with(|cell| {
        cell.borrow()
            .as_ref()
            .and_then(|db| db.accounts.get(&id).cloned())
    });
    let Some(acct) = found else {
        return Ok(Value::NULL);
    };
    let oid = vm.heap.alloc_plain_obj();
    let k_id = vm.interner.intern("_id");
    let k_name = vm.interner.intern("name");
    let k_plan = vm.interner.intern("plan");
    let k_limit = vm.interner.intern("creditLimitCents");

    let v_id = Value::from_str_id(vm.heap.alloc_str(&acct.id));
    let v_name = Value::from_str_id(vm.heap.alloc_str(&acct.name));
    let v_plan = Value::from_str_id(vm.heap.alloc_str(&acct.plan));
    vm.heap.set_own_prop(oid, k_id, v_id);
    vm.heap.set_own_prop(oid, k_name, v_name);
    vm.heap.set_own_prop(oid, k_plan, v_plan);
    vm.heap
        .set_own_prop(oid, k_limit, Value::from_int(acct.credit_limit_cents));
    Ok(Value::from_obj_id(oid))
}

fn host_db_list(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let tenant_val = args.first().copied().unwrap_or(Value::UNDEFINED);
    if !tenant_val.is_str() {
        return Err(vm.throw_type_error("ctx.db.list(tenantId) requires a string tenantId"));
    }
    let tenant_id = vm.val_to_rust_string(tenant_val);
    let rows: Vec<MockInvoiceRow> = MOCK_DB.with(|cell| {
        cell.borrow()
            .as_ref()
            .map(|db| {
                db.invoices
                    .iter()
                    .filter(|r| r.tenant_id == tenant_id)
                    .cloned()
                    .collect()
            })
            .unwrap_or_default()
    });

    let k_id = vm.interner.intern("_id");
    let k_customer = vm.interner.intern("customer");
    let k_cat = vm.interner.intern("category");
    let k_amount = vm.interner.intern("amountCents");
    let k_status = vm.interner.intern("status");

    let mut elems = Vec::with_capacity(rows.len());
    for row in rows {
        let oid = vm.heap.alloc_plain_obj();
        let v_id = Value::from_str_id(vm.heap.alloc_str(&row.id));
        let v_cust = Value::from_str_id(vm.heap.alloc_str(&row.customer));
        let v_cat = Value::from_str_id(vm.heap.alloc_str(&row.category));
        let v_status = Value::from_str_id(vm.heap.alloc_str(&row.status));
        vm.heap.set_own_prop(oid, k_id, v_id);
        vm.heap.set_own_prop(oid, k_customer, v_cust);
        vm.heap.set_own_prop(oid, k_cat, v_cat);
        vm.heap
            .set_own_prop(oid, k_amount, Value::from_int(row.amount_cents));
        vm.heap.set_own_prop(oid, k_status, v_status);
        elems.push(Value::from_obj_id(oid));
    }
    let arr_oid = vm.heap.alloc_array(elems);
    Ok(Value::from_obj_id(arr_oid))
}

fn seed_mock_db() {
    let mut accounts = BTreeMap::new();
    accounts.insert(
        "acct_amage".to_owned(),
        MockAccountRow {
            id: "acct_amage".to_owned(),
            name: "AMAGE Sistemas".to_owned(),
            plan: "enterprise".to_owned(),
            credit_limit_cents: 500_000,
        },
    );
    let invoices = vec![
        MockInvoiceRow {
            id: "inv_01".to_owned(),
            tenant_id: "tenant_sp".to_owned(),
            customer: "Alice".to_owned(),
            category: "hosting".to_owned(),
            amount_cents: 120_000,
            status: "open".to_owned(),
        },
        MockInvoiceRow {
            id: "inv_02".to_owned(),
            tenant_id: "tenant_sp".to_owned(),
            customer: "Bob".to_owned(),
            category: "storage".to_owned(),
            amount_cents: 4_500,
            status: "open".to_owned(),
        },
        MockInvoiceRow {
            id: "inv_03".to_owned(),
            tenant_id: "tenant_sp".to_owned(),
            customer: "Carol".to_owned(),
            category: "hosting".to_owned(),
            amount_cents: 85_000,
            status: "paid".to_owned(),
        },
        MockInvoiceRow {
            id: "inv_04".to_owned(),
            tenant_id: "tenant_sp".to_owned(),
            customer: "Dave".to_owned(),
            category: "compute".to_owned(),
            amount_cents: 210_000,
            status: "open".to_owned(),
        },
        MockInvoiceRow {
            id: "inv_05".to_owned(),
            tenant_id: "tenant_other".to_owned(),
            customer: "Eve".to_owned(),
            category: "hosting".to_owned(),
            amount_cents: 999_999,
            status: "open".to_owned(),
        },
    ];
    MOCK_DB.with(|cell| {
        *cell.borrow_mut() = Some(MockConvexDb { accounts, invoices });
    });
}

fn build_ctx_and_args(vm: &mut Vm, account_id: &str, tenant_id: &str, min_cents: i32) -> (Value, Value) {
    let db_oid = vm.heap.alloc_plain_obj();
    set_native_method(vm, db_oid, "get", host_db_get);
    set_native_method(vm, db_oid, "list", host_db_list);

    let ctx_oid = vm.heap.alloc_plain_obj();
    let k_db = vm.interner.intern("db");
    vm.heap.set_own_prop(ctx_oid, k_db, Value::from_obj_id(db_oid));

    let args_oid = vm.heap.alloc_plain_obj();
    let k_acct = vm.interner.intern("accountId");
    let k_tenant = vm.interner.intern("tenantId");
    let k_min = vm.interner.intern("minCents");
    let v_acct = Value::from_str_id(vm.heap.alloc_str(account_id));
    let v_tenant = Value::from_str_id(vm.heap.alloc_str(tenant_id));
    vm.heap.set_own_prop(args_oid, k_acct, v_acct);
    vm.heap.set_own_prop(args_oid, k_tenant, v_tenant);
    vm.heap
        .set_own_prop(args_oid, k_min, Value::from_int(min_cents));

    (Value::from_obj_id(ctx_oid), Value::from_obj_id(args_oid))
}

#[test]
fn test_w1_convex_query_handler_ctx_db_sandbox() {
    seed_mock_db();

    let handler_src = r#"
        export function handler(ctx, args) {
            const { accountId, tenantId, minCents } = args;
            const account = ctx.db.get(accountId);
            if (!account) {
                throw new TypeError(`Account not found: ${accountId}`);
            }

            const rows = ctx.db.list(tenantId);
            let openTotalCents = 0;
            let matchedCount = 0;
            const byCategory = {};
            const matchedIds = [];

            for (const row of rows) {
                if (row.status !== "open" || row.amountCents < minCents) {
                    continue;
                }
                openTotalCents += row.amountCents;
                matchedCount++;
                matchedIds.push(row._id);
                const prev = byCategory[row.category] || 0;
                byCategory[row.category] = prev + row.amountCents;
            }

            const remainingCreditCents = account.creditLimitCents - openTotalCents;
            const response = {
                accountName: account.name,
                plan: account.plan,
                tenantId,
                matchedCount,
                matchedIds,
                openTotalCents,
                remainingCreditCents,
                overLimit: remainingCreditCents < 0,
                byCategory,
                headline: `${account.name} [${account.plan}]: ${matchedCount} open >= ${minCents}`,
            };
            return JSON.stringify(response);
        }
    "#;

    let runtime = WasmDynamicRuntime::new().expect("WasmDynamicRuntime::new failed");
    let mut store = runtime.new_store(Vm::new());
    let (report, inst) = runtime
        .compile_and_instantiate_js(&mut store, handler_src, true)
        .expect("handler compile_and_instantiate_js failed");

    validate_wasm32(&report.wasm_bytes);
    assert!(inst.has_export("handler"));
    assert_eq!(
        inst.export_info("handler").unwrap().strategy,
        LowerStrategy::Structured
    );

    let (ctx, args) = build_ctx_and_args(store.data_mut(), "acct_amage", "tenant_sp", 10_000);

    let t0 = Instant::now();
    let wasm_out = runtime
        .call_fn(&mut store, &inst, "handler", Value::UNDEFINED, &[ctx, args])
        .expect("wasm handler execution failed");
    let single_us = t0.elapsed().as_secs_f64() * 1_000_000.0;
    let wasm_json = val_to_string(store.data(), wasm_out);
    assert_eq!(read_sp(&mut store, &inst), INITIAL_SP);

    // Measure 1,000 query invocations inside Wasmtime 51!
    let t_batch = Instant::now();
    for _ in 0..1000 {
        let r = runtime
            .call_fn(&mut store, &inst, "handler", Value::UNDEFINED, &[ctx, args])
            .unwrap();
        assert!(r.is_str());
    }
    let batch_ms = t_batch.elapsed().as_secs_f64() * 1000.0;

    // Reference execution in kodra-vm
    let mut ref_vm = Vm::new();
    let ref_src = handler_src.replacen("export function ", "function ", 1);
    ref_vm.eval(&ref_src).unwrap();
    let (ref_ctx, ref_args) = build_ctx_and_args(&mut ref_vm, "acct_amage", "tenant_sp", 10_000);
    let h_atom = ref_vm.interner.intern("handler");
    let h_fn = ref_vm.get_global(h_atom).unwrap();
    let ref_out = ref_vm
        .call_value(h_fn, Value::UNDEFINED, &[ref_ctx, ref_args])
        .unwrap();
    let ref_json = val_to_string(&ref_vm, ref_out);

    let expected_json = r#"{"accountName":"AMAGE Sistemas","plan":"enterprise","tenantId":"tenant_sp","matchedCount":2,"matchedIds":["inv_01","inv_04"],"openTotalCents":330000,"remainingCreditCents":170000,"overLimit":false,"byCategory":{"hosting":120000,"compute":210000},"headline":"AMAGE Sistemas [enterprise]: 2 open >= 10000"}"#;
    assert_eq!(wasm_json, expected_json);
    assert_eq!(wasm_json, ref_json);

    // Also verify missing account throws TypeError out of the .wasm sandbox cleanly!
    let (bad_ctx, bad_args) = build_ctx_and_args(store.data_mut(), "acct_missing", "tenant_sp", 0);
    let err = runtime
        .call_fn(&mut store, &inst, "handler", Value::UNDEFINED, &[bad_ctx, bad_args])
        .expect_err("missing account must throw TypeError");
    assert_eq!(err.message, "TypeError: Account not found: acct_missing");
    assert_eq!(read_sp(&mut store, &inst), INITIAL_SP);

    println!(
        "[W1 Convex ctx.db handler] .wasm size = {} bytes | imports = {} | 1 call = {:.1} us | 1000 calls = {:.2} ms ({:.1} us/query)",
        report.wasm_bytes.len(),
        report.imported_host_fns.len(),
        single_us,
        batch_ms,
        batch_ms
    );
}

#[test]
fn test_w1_recursive_dynamic_calls_stack_safety_and_exceptions() {
    let src = r#"
        // Direct intra-module recursion allocating objects, arrays & template strings at EVERY level
        function buildTree(depth, tag) {
            if (depth <= 0) {
                return { kind: "leaf", depth: 0, label: `${tag}:0`, arr: [0, tag] };
            }
            const left = buildTree(depth - 1, `${tag}L`);
            const right = buildTree(depth - 1, `${tag}R`);
            return {
                kind: "node",
                depth,
                label: `${tag}:${depth}`,
                children: [left, right],
                sum: left.depth + right.depth + depth,
            };
        }

        // Dynamic recursion through object method dispatch (`kodra.call` with `this`)
        function makeRecursiveObj(multiplier) {
            return {
                mult: multiplier,
                compute(n, prefix) {
                    if (n <= 0) return `${prefix}:done`;
                    const sub = this.compute(n - 1, `${prefix}/${n}`);
                    return `${sub}*${this.mult}`;
                },
            };
        }

        function runMethodRecursion(n) {
            const obj = makeRecursiveObj(3);
            return obj.compute(n, "root");
        }

        // Nested exception throw (`throw new TypeError(...)`)
        function level3(id) {
            throw new TypeError(`invalid tenant id: ${id}`);
        }
        function level2(id) {
            const tmp = { id, step: 2 };
            return level3(tmp.id);
        }
        function level1(id) {
            const arr = [id, "trace"];
            return level2(arr[0]);
        }

        // Host-originated exceptions (null deref get/set, non-callable)
        function nullGetProp(x) {
            return x.foo;
        }
        function nullSetProp(x) {
            x.foo = 42;
            return 1;
        }
        function callNonFn(x) {
            return x(1, 2, 3);
        }

        // Unbounded recursion that exercises linear-memory $sp stack guard!
        function blowArgStack(n) {
            const obj = { a: n, b: n + 1, c: n + 2, d: n + 3 };
            return blowArgStack(obj.a + 1);
        }
    "#;

    let runtime = WasmDynamicRuntime::new().expect("WasmDynamicRuntime::new failed");
    let mut store = runtime.new_store(Vm::new());
    let (report, inst) = runtime
        .compile_and_instantiate_js(&mut store, src, true)
        .expect("compile_and_instantiate_js failed");

    validate_wasm32(&report.wasm_bytes);

    // 1) Direct recursive tree construction (2^5 - 1 = 31 recursive frames with nested objects/arrays/strings)
    let tag_val = Value::from_str_id(store.data_mut().heap.alloc_str("T"));
    let tree = runtime
        .call_fn(
            &mut store,
            &inst,
            "buildTree",
            Value::UNDEFINED,
            &[Value::from_int(4), tag_val],
        )
        .expect("buildTree failed");
    let tree_json = kodra_vm::json::json_stringify(tree, &store.data().heap, &store.data().interner)
        .unwrap()
        .unwrap();
    assert_eq!(read_sp(&mut store, &inst), INITIAL_SP);

    // Verify exact parity vs kodra-vm
    let mut ref_vm = Vm::new();
    ref_vm.eval(src).unwrap();
    let ref_tree = ref_vm.eval(r#"JSON.stringify(buildTree(4, "T"));"#).unwrap();
    assert_eq!(tree_json, val_to_string(&ref_vm, ref_tree));

    // 2) Method recursion via dynamic `kodra.call` + `this`
    let mres = runtime
        .call_fn(
            &mut store,
            &inst,
            "runMethodRecursion",
            Value::UNDEFINED,
            &[Value::from_int(5)],
        )
        .expect("runMethodRecursion failed");
    let ref_m = ref_vm.eval("runMethodRecursion(5);").unwrap();
    let expected_m = val_to_string(&ref_vm, ref_m);
    assert_eq!(val_to_string(store.data(), mres), expected_m);
    assert_eq!(read_sp(&mut store, &inst), INITIAL_SP);

    // 3) Nested `throw new TypeError(...)` propagation back to Rust host!
    let bad_id = Value::from_str_id(store.data_mut().heap.alloc_str("bad-99"));
    let err = runtime
        .call_fn(&mut store, &inst, "level1", Value::UNDEFINED, &[bad_id])
        .expect_err("level1 must throw TypeError");
    assert_eq!(err.message, "TypeError: invalid tenant id: bad-99");
    assert_eq!(
        read_sp(&mut store, &inst),
        INITIAL_SP,
        "$sp must be restored to INITIAL_SP after JS throw"
    );

    // 4) Host-originated exceptions (get_prop on null, set_prop on null, non-callable)
    let err_get = runtime
        .call_fn(&mut store, &inst, "nullGetProp", Value::UNDEFINED, &[Value::NULL])
        .expect_err("null.foo must throw TypeError");
    assert!(
        err_get.message.starts_with("TypeError"),
        "expected TypeError, got: {}",
        err_get.message
    );
    assert_eq!(read_sp(&mut store, &inst), INITIAL_SP);

    let err_set = runtime
        .call_fn(&mut store, &inst, "nullSetProp", Value::UNDEFINED, &[Value::NULL])
        .expect_err("null.foo = 42 must throw TypeError");
    assert!(
        err_set.message.starts_with("TypeError"),
        "expected TypeError, got: {}",
        err_set.message
    );
    assert_eq!(read_sp(&mut store, &inst), INITIAL_SP);

    let err_call = runtime
        .call_fn(&mut store, &inst, "callNonFn", Value::UNDEFINED, &[Value::from_int(7)])
        .expect_err("7(1,2,3) must throw TypeError");
    assert!(
        err_call.message.starts_with("TypeError"),
        "expected TypeError, got: {}",
        err_call.message
    );
    assert_eq!(read_sp(&mut store, &inst), INITIAL_SP);

    // 5) Linear-memory $sp stack guard catches unbounded recursion cleanly as RangeError
    let err_ovf = runtime
        .call_fn(&mut store, &inst, "blowArgStack", Value::UNDEFINED, &[Value::from_int(0)])
        .expect_err("unbounded recursion must fail cleanly");
    assert!(
        err_ovf.message.starts_with("RangeError"),
        "expected RangeError, got: {}",
        err_ovf.message
    );
    assert_eq!(read_sp(&mut store, &inst), INITIAL_SP);

    // 6) Verify instance remains completely healthy after all exceptions!
    let after_ok = runtime
        .call_fn(
            &mut store,
            &inst,
            "runMethodRecursion",
            Value::UNDEFINED,
            &[Value::from_int(2)],
        )
        .expect("instance must stay healthy after exceptions");
    assert_eq!(val_to_string(store.data(), after_ok), "root/2/1:done*3*3");
    assert_eq!(read_sp(&mut store, &inst), INITIAL_SP);
}

#[test]
fn test_w1_convex_json_pipeline_closures_and_gc_safety() {
    // Adapted from `benchmarks/05_convex_json_pipeline.js`
    let src = r#"
        function benchDoc(i) {
            return {
                _id: "jd7" + i.toString(36).padStart(29, "x"),
                _creationTime: 1700000000000 + i * 1.5,
                conversationId: "k57" + (i % 7).toString(36).padStart(29, "y"),
                author: i % 2 ? "atendente" : "cliente",
                body: "lorem ipsum dolor sit amet ".repeat(20),
                createdAt: 1700000000000 + i,
            };
        }

        function makeBenchText(n) {
            const arr = [];
            for (let i = 0; i < n; i++) {
                arr.push(benchDoc(i));
            }
            return JSON.stringify(arr);
        }

        function runPipeline(benchText, rounds) {
            let total = 0;
            for (let r = 0; r < rounds; r++) {
                const docs = JSON.parse(benchText);
                const projected = docs.map((x) => ({
                    id: x._id,
                    author: x.author,
                    body: x.body,
                    createdAt: x.createdAt,
                }));
                const text = JSON.stringify({ status: "aberta", messages: projected });
                total += text.length;
            }
            return total;
        }
    "#;

    let runtime = WasmDynamicRuntime::new().unwrap();
    let mut store = runtime.new_store(Vm::new());
    let (report, inst) = runtime
        .compile_and_instantiate_js(&mut store, src, true)
        .expect("pipeline compile failed");

    validate_wasm32(&report.wasm_bytes);

    let bench_text = runtime
        .call_fn(&mut store, &inst, "makeBenchText", Value::UNDEFINED, &[Value::from_int(30)])
        .expect("makeBenchText failed");

    let t0 = Instant::now();
    let wasm_total = runtime
        .call_fn(
            &mut store,
            &inst,
            "runPipeline",
            Value::UNDEFINED,
            &[bench_text, Value::from_int(50)],
        )
        .expect("runPipeline failed");
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(read_sp(&mut store, &inst), INITIAL_SP);

    let mut ref_vm = Vm::new();
    ref_vm.eval(src).unwrap();
    let ref_total = ref_vm.eval("runPipeline(makeBenchText(30), 50);").unwrap();
    assert_eq!(wasm_total.bits(), ref_total.bits());

    println!(
        "[W1 Convex JSON pipeline] .wasm size = {} bytes | 50 rounds (1500 docs) = {:.2} ms | total len = {}",
        report.wasm_bytes.len(),
        elapsed_ms,
        val_to_string(store.data(), wasm_total)
    );
}

#[test]
fn test_compile_program_dynamic_skips_ineligible_and_preserves_interop() {
    let src = r#"
        async function asyncOnly(x) {
            return x + 1;
        }

        function usesTryCatch(x) {
            try {
                if (x < 0) throw new TypeError("neg");
                return x * 10;
            } catch (e) {
                return -1;
            }
        }

        // DynamicHost Wasm function calling an interpreter-only sibling function (`usesTryCatch`)!
        function callerInWasm(a, b) {
            return usesTryCatch(a) + usesTryCatch(b);
        }
    "#;

    let runtime = WasmDynamicRuntime::new().unwrap();
    let mut store = runtime.new_store(Vm::new());
    let (report, inst) = runtime
        .compile_and_instantiate_js(&mut store, src, true)
        .expect("mixed program compile failed");

    validate_wasm32(&report.wasm_bytes);
    assert!(inst.has_export("callerInWasm"));
    assert!(!inst.has_export("asyncOnly"));
    assert!(!inst.has_export("usesTryCatch"));

    // Verify Wasm -> kodra.call -> interpreter try/catch interop works seamlessly!
    let res = runtime
        .call_fn(
            &mut store,
            &inst,
            "callerInWasm",
            Value::UNDEFINED,
            &[Value::from_int(4), Value::from_int(-5)],
        )
        .expect("callerInWasm failed");
    assert_eq!(res.as_int(), Some(39)); // 40 + (-1)
    assert_eq!(read_sp(&mut store, &inst), INITIAL_SP);

    // Also verify `compile_program_dynamic` works with a standalone Interner
    let mut interner = Interner::new();
    let ast = kodra_parser::parse(src, &mut interner).unwrap();
    let prog = kodra_bytecode::compile(&ast, &mut interner).unwrap();
    let rep2 = compile_program_dynamic(&prog, &interner, DynamicCompileOptions::default()).unwrap();
    validate_wasm32(&rep2.wasm_bytes);
    assert_eq!(rep2.exports.len(), 1);
    assert_eq!(rep2.exports[0].name, "callerInWasm");
}

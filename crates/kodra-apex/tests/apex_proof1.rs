//! Prova #1 — End-to-End Correctness, Adversarial Soundness & Head-to-Head Benchmark:
//! **Kodra Apex (Zero Cranelift!) vs Kodra Cranelift vs Kodra Interpreter**.

use kodra_apex::ApexBackend;
use kodra_jit::LazyCraneliftJit;
use kodra_vm::Vm;
use std::time::{Duration, Instant};

const J2C_AND_ZOD_SRC: &str = r#"
function validateField(k) {
  if (k.length > 1024) throw new Error("Field name too long: " + k);
  if (k.startsWith("$")) throw new Error("Field name starts with $: " + k);
  for (let i = 0; i < k.length; i++) {
    const c = k.charCodeAt(i);
    if (c < 32 || c >= 127) throw new Error("Non-ASCII field: " + k);
  }
}

function jsonToConvex(value) {
  if (value === null) return value;
  if (typeof value === "boolean") return value;
  if (typeof value === "number") return value;
  if (typeof value === "string") return value;
  if (Array.isArray(value)) return value.map((v) => jsonToConvex(v));
  if (typeof value !== "object") throw new Error("Unexpected type");
  const entries = Object.entries(value);
  if (entries.length === 1) {
    const key = entries[0][0];
    if (key === "$bytes") return "BYTES:" + value.$bytes;
    if (key === "$integer") return "INT:" + value.$integer;
    if (key === "$float") return "FLT:" + value.$float;
  }
  const out = {};
  for (const [k, v] of Object.entries(value)) {
    validateField(k);
    out[k] = jsonToConvex(v);
  }
  return out;
}

function parseStr(v) {
  if (typeof v !== "string") return { status: "aborted", error: "str" };
  return { status: "valid", value: v };
}

function parseNum(v) {
  if (typeof v !== "number") return { status: "aborted", error: "num" };
  return { status: "valid", value: v };
}

function parseBool(v) {
  if (typeof v !== "boolean") return { status: "aborted", error: "bool" };
  return { status: "valid", value: v };
}

function parseObj(schema, input) {
  if (input === null || typeof input !== "object") {
    return { status: "aborted", error: "obj" };
  }
  const out = {};
  for (const [k, validator] of Object.entries(schema)) {
    const res = validator(input[k]);
    if (res.status !== "valid") return res;
    out[k] = res.value;
  }
  return { status: "valid", value: out };
}
"#;

fn make_vm_interp() -> Vm {
    let mut vm = Vm::new();
    vm.jit_enabled = false;
    vm
}

fn make_vm_cranelift() -> Vm {
    let mut vm = Vm::new();
    vm.set_jit_backend(Box::new(LazyCraneliftJit::new()));
    vm
}

fn make_vm_apex() -> Vm {
    let mut vm = Vm::new();
    vm.set_jit_backend(Box::new(ApexBackend::new()));
    vm
}

fn eval_str(vm: &mut Vm, code: &str) -> String {
    let v = vm.eval(code).expect("JS eval must succeed");
    vm.val_to_rust_string(v)
}

#[test]
fn apex_soundness_and_adversarial_edge_cases_parity() {
    let script = format!(
        r#"{J2C_AND_ZOD_SRC}
        function buildRows(n) {{
          const rows = [];
          for (let i = 0; i < n; i++) {{
            rows.push({{
              _id: "j975k2m8n4p6q8r0s2t4u6v8w0x2" + String(i).padStart(4, "0"),
              _creationTime: 1700000000000 + i,
              workspaceId: "ws-amage-core",
              clientId: "k115k2m8n4p6q8r0s2t4u6v8w0x2" + String(i % 50).padStart(4, "0"),
              assigneeId: "p225k2m8n4p6q8r0s2t4u6v8w0x2" + String(i % 10).padStart(4, "0"),
              title: "Demanda #" + i,
              stage: "em_andamento",
              status: "pago",
              channel: "b2b",
              priority: i % 4,
              revenueCents: 125000 + i * 10,
              costCents: 45000 + i * 5,
              tags: ["urgente", "vip", "b2b"],
              meta: {{ source: "api", region: "SP", attempts: 1 }},
              updatedAt: 1700000100000 + i,
            }});
          }}
          return rows;
        }}

        const rows = buildRows(400);
        // Warm up well past Tier-1 -> Apex promotion
        let last = null;
        for (let r = 0; r < 6; r++) {{
          for (let i = 0; i < rows.length; i++) last = jsonToConvex(rows[i]);
        }}
        const mapped = jsonToConvex(rows.slice(0, 12));

        // 1. Sentinel $bytes / $integer / $float must side-exit cleanly
        const sBytes = jsonToConvex({{ $bytes: "AQID" }});
        const sInt = jsonToConvex({{ $integer: "AAAA" }});
        const sFlt = jsonToConvex({{ $float: "BBBB" }});
        const nestedSentinel = jsonToConvex({{ id: "1", payload: {{ $bytes: "XYZ" }} }});

        // 2. Bad field names ($prefix / non-ASCII) must still throw exact Error
        let badDollar = "no";
        try {{ jsonToConvex({{ $secret: 1, ok: 2 }}); }} catch (e) {{ badDollar = e.message; }}
        let badAscii = "no";
        try {{ jsonToConvex({{ "preço": 1, ok: 2 }}); }} catch (e) {{ badAscii = e.message; }}

        // 3. Zod-style parseObj: valid + invalid + schema mutation mid-run!
        const schema = {{
          id: parseStr,
          name: parseStr,
          email: parseStr,
          role: parseStr,
          level: parseNum,
          score: parseNum,
          revenue: parseNum,
          active: parseBool,
        }};
        const validInputs = [];
        for (let i = 0; i < 400; i++) {{
          validInputs.push({{
            id: "u" + i,
            name: "User " + i,
            email: "u" + i + "@amage.dev",
            role: "admin",
            level: 10 + (i % 50),
            score: 95.5 + i,
            revenue: i * 100,
            active: (i & 1) === 0,
          }});
        }}
        let zLast = null;
        for (let r = 0; r < 6; r++) {{
          for (let i = 0; i < validInputs.length; i++) zLast = parseObj(schema, validInputs[i]);
        }}
        const zBad = parseObj(schema, {{ ...validInputs[0], level: "NOT_A_NUM" }});
        const zNull = parseObj(schema, null);

        // Mutate schema.level from parseNum -> parseStr: ObjSlotEq guard MUST catch it!
        schema.level = parseStr;
        const zMutReject = parseObj(schema, validInputs[0]);
        schema.level = parseNum;
        const zMutRestore = parseObj(schema, validInputs[0]);

        // 4. Monkey-patch Object.entries mid-run: ProtoEpoch / GlobalEq guard MUST catch it!
        const origEntries = Object.entries;
        Object.entries = function(o) {{ return [["patched", 777]]; }};
        const patchedOut = jsonToConvex(rows[0]);
        Object.entries = origEntries;
        const restoredOut = jsonToConvex(rows[0]);

        // 5. Cyclic object must throw RangeError (never stack overflow!)
        let cycErr = "no";
        try {{
          const cyc = {{ a: 1 }};
          cyc.self = cyc;
          jsonToConvex(cyc);
        }} catch (e) {{
          cycErr = e.name || "Error";
        }}

        JSON.stringify({{
          lastId: last._id,
          lastMeta: last.meta,
          lastTags: last.tags,
          mappedLen: mapped.length,
          mapped3: mapped[3].title,
          sBytes,
          sInt,
          sFlt,
          nestedSentinel,
          badDollar,
          badAscii,
          zLast,
          zBad,
          zNull,
          zMutReject,
          zMutRestoreOk: zMutRestore.status,
          patchedOut,
          restoredId: restoredOut._id,
          cycErr,
        }});
        "#
    );

    let mut vm_i = make_vm_interp();
    let mut vm_c = make_vm_cranelift();
    let mut vm_a = make_vm_apex();
    vm_i.effective_max_call_depth = 256;
    vm_c.effective_max_call_depth = 256;
    vm_a.effective_max_call_depth = 256;

    let out_i = eval_str(&mut vm_i, &script);
    let out_c = eval_str(&mut vm_c, &script);
    let out_a = eval_str(&mut vm_a, &script);

    assert_eq!(out_a, out_i, "Apex must match Interpreter bit-for-bit");
    assert_eq!(out_a, out_c, "Apex must match Cranelift bit-for-bit");
}

#[test]
fn apex_gc_stress_and_8mib_sandbox_safety() {
    let mut vm = make_vm_apex();
    vm.gc_threshold = 256;
    vm.heap.max_heap_bytes = 8 * 1024 * 1024;
    let code = format!(
        r#"{J2C_AND_ZOD_SRC}
        const row = {{
          _id: "j975k2m8n4p6q8r0s2t4u6v8w0x20001",
          title: "Stress",
          stage: "pago",
          priority: 2,
          revenueCents: 99900,
          tags: ["a", "b"],
          meta: {{ source: "api", region: "SP" }},
        }};
        let acc = 0;
        for (let i = 0; i < 4000; i++) {{
          const c = jsonToConvex(row);
          acc += c.revenueCents + c.tags.length;
        }}
        acc;
        "#
    );
    let res = vm.eval(&code).expect("8 MiB sandbox disposable churn must succeed");
    assert_eq!(vm.val_to_rust_string(res), (4000u64 * 99902).to_string());
}

fn median(mut d: Vec<Duration>) -> Duration {
    d.sort();
    d[d.len() / 2]
}

#[test]
fn apex_proof1_head_to_head_benchmark() {
    let setup = format!(
        r#"{J2C_AND_ZOD_SRC}
        const DEMANDS = [];
        for (let i = 0; i < 2000; i++) {{
          DEMANDS.push({{
            _id: "j975k2m8n4p6q8r0s2t4u6v8w0x2" + String(i).padStart(4, "0"),
            _creationTime: 1700000000000 + i,
            workspaceId: "ws-amage-core",
            clientId: "k115k2m8n4p6q8r0s2t4u6v8w0x2" + String(i % 500).padStart(4, "0"),
            assigneeId: "p225k2m8n4p6q8r0s2t4u6v8w0x2" + String(i % 80).padStart(4, "0"),
            title: "Demanda de entrega urgente #" + i,
            stage: "em_andamento",
            status: "pago",
            channel: "b2b",
            priority: 2,
            revenueCents: 125000 + i * 10,
            costCents: 45000 + i * 5,
            tags: ["urgente", "vip", "b2b"],
            meta: {{ source: "api", region: "SP", attempts: 1 }},
            updatedAt: 1700000100000 + i,
          }});
        }}
        const SCHEMA = {{
          id: parseStr,
          name: parseStr,
          email: parseStr,
          role: parseStr,
          city: parseStr,
          level: parseNum,
          score: parseNum,
          revenue: parseNum,
          cost: parseNum,
          active: parseBool,
        }};
        const ZOD_ROWS = [];
        for (let i = 0; i < 5000; i++) {{
          ZOD_ROWS.push({{
            id: "u-" + i,
            name: "Pessoa " + i,
            email: "p" + i + "@amage.dev",
            role: "operador",
            city: "Curitiba",
            level: 10 + (i % 90),
            score: 88.5 + (i % 10),
            revenue: 10000 + i,
            cost: 4000 + i,
            active: (i & 1) === 0,
          }});
        }}
        function runJ2C() {{
          let sum = 0;
          for (let i = 0; i < DEMANDS.length; i++) {{
            const c = jsonToConvex(DEMANDS[i]);
            sum += c.revenueCents;
          }}
          return sum;
        }}
        function runZod() {{
          let sum = 0;
          for (let i = 0; i < ZOD_ROWS.length; i++) {{
            const r = parseObj(SCHEMA, ZOD_ROWS[i]);
            if (r.status === "valid") sum += r.value.revenue;
          }}
          return sum;
        }}
        "#
    );

    let run_engine = |name: &str, mut vm: Vm| -> (Duration, Duration, String, String) {
        vm.eval(&setup).unwrap();
        // Warmup (ensures Tier-1 -> Tier-2 / Apex promotion settles cleanly)
        let mut r1 = String::new();
        let mut r2 = String::new();
        for _ in 0..4 {
            r1 = eval_str(&mut vm, "runJ2C()");
            r2 = eval_str(&mut vm, "runZod()");
        }
        let mut j2c_times = Vec::with_capacity(5);
        let mut zod_times = Vec::with_capacity(5);
        for _ in 0..5 {
            let t0 = Instant::now();
            r1 = eval_str(&mut vm, "runJ2C()");
            j2c_times.push(t0.elapsed());

            let t1 = Instant::now();
            r2 = eval_str(&mut vm, "runZod()");
            zod_times.push(t1.elapsed());
        }
        let m_j2c = median(j2c_times);
        let m_zod = median(zod_times);
        eprintln!(
            "[APEX PROOF #1] {name:<12} | jsonToConvex(2000)={:.3}ms | parseObj_zod(5000)={:.3}ms | gc_runs={} | jit_compile_us={} | opt={} base={} rej={}",
            m_j2c.as_secs_f64() * 1000.0,
            m_zod.as_secs_f64() * 1000.0,
            vm.heap.total_gc_runs,
            vm.jit_stats.compile_time_us,
            vm.jit_stats.boxed_opt_chunks,
            vm.jit_stats.baseline_chunks,
            vm.jit_stats.rejected_chunks,
        );
        for c in vm.profile_hot_chunks(6) {
            eprintln!("   hot: {} tier={} hot={} ops={}", c.name, c.tier, c.hot_count, c.bytecode_len);
        }
        (m_j2c, m_zod, r1, r2)
    };

    let (cl_j2c, cl_zod, cl_r1, cl_r2) = run_engine("Cranelift", make_vm_cranelift());
    let (ap_j2c, ap_zod, ap_r1, ap_r2) = run_engine("KodraApex", make_vm_apex());

    assert_eq!(ap_r1, cl_r1, "jsonToConvex(2000) exact sum mismatch");
    assert_eq!(ap_r2, cl_r2, "parseObj_zod(5000) exact sum mismatch");
    eprintln!(
        "[APEX PROOF #1 SPEEDUP] vs Cranelift: jsonToConvex={:.2}x | parseObj_zod={:.2}x",
        cl_j2c.as_secs_f64() / ap_j2c.as_secs_f64(),
        cl_zod.as_secs_f64() / ap_zod.as_secs_f64(),
    );
}

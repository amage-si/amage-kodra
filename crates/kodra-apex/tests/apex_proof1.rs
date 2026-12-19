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

/// Real unmodified Convex `value.ts` + `common/index.ts` serialization logic
/// (`isSpecial`, `isSimpleObject`, `validateObjectField`, `stringifyValueForError`,
/// `errorMessageForUnsupportedType`, `convexOrUndefinedToJsonInternal`, `convexToJsonInternal`,
/// `convexToJson`, `patchValueToJson`).
const REAL_CONVEX_TO_JSON_SRC: &str = r#"
const LITTLE_ENDIAN = true;
const MIN_INT64 = BigInt("-9223372036854775808");
const MAX_INT64 = BigInt("9223372036854775807");
const MAX_IDENTIFIER_LEN = 1024;
const MAX_VALUE_FOR_ERROR_LEN = 16384;

const B64_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
const Base64 = {
  fromByteArray(bytes) {
    let out = "";
    const len = bytes.length;
    for (let i = 0; i < len; i += 3) {
      const a = bytes[i];
      const b = i + 1 < len ? bytes[i + 1] : 0;
      const c = i + 2 < len ? bytes[i + 2] : 0;
      const n = (a << 16) | (b << 8) | c;
      out += B64_CHARS[(n >> 18) & 63];
      out += B64_CHARS[(n >> 12) & 63];
      out += i + 1 < len ? B64_CHARS[(n >> 6) & 63] : "=";
      out += i + 2 < len ? B64_CHARS[n & 63] : "=";
    }
    return out;
  },
};

class CommitTsPlaceholder {
  toString() {
    return "[unresolved commit timestamp]";
  }
}
const commitTsPlaceholder = new CommitTsPlaceholder();

function isSpecial(n) {
  return Number.isNaN(n) || !Number.isFinite(n) || Object.is(n, -0);
}

function bigIntToBase64(value) {
  if (value < MIN_INT64 || MAX_INT64 < value) {
    throw new Error(`BigInt ${value} does not fit into a 64-bit signed integer.`);
  }
  const buffer = new ArrayBuffer(8);
  new DataView(buffer).setBigInt64(0, value, true);
  return Base64.fromByteArray(new Uint8Array(buffer));
}

function isSimpleObject(value) {
  const isObject = typeof value === "object";
  const prototype = Object.getPrototypeOf(value);
  const isSimple =
    prototype === null ||
    prototype === Object.prototype ||
    prototype?.constructor?.name === "Object";
  return isObject && isSimple;
}

function validateObjectField(k) {
  if (k.length > MAX_IDENTIFIER_LEN) {
    throw new Error(
      `Field name ${k} exceeds maximum field name length ${MAX_IDENTIFIER_LEN}.`,
    );
  }
  if (k.startsWith("$")) {
    throw new Error(`Field name ${k} starts with a '$', which is reserved.`);
  }
  for (let i = 0; i < k.length; i += 1) {
    const charCode = k.charCodeAt(i);
    if (charCode < 32 || charCode >= 127) {
      throw new Error(
        `Field name ${k} has invalid character '${k[i]}': Field names can only contain non-control ASCII characters`,
      );
    }
  }
}

function stringifyValueForError(value) {
  const str = JSON.stringify(value, (_key, value) => {
    if (value === undefined) return "undefined";
    if (typeof value === "function") return "[Function]";
    if (typeof value === "symbol") return String(value);
    if (typeof value === "bigint") return `${value.toString()}n`;
    return value;
  });
  if (str.length > MAX_VALUE_FOR_ERROR_LEN) {
    const rest = "[...truncated]";
    let truncateAt = MAX_VALUE_FOR_ERROR_LEN - rest.length;
    const codePoint = str.codePointAt(truncateAt - 1);
    if (codePoint !== undefined && codePoint > 0xffff) {
      truncateAt -= 1;
    }
    return str.substring(0, truncateAt) + rest;
  }
  return str;
}

function errorMessageForUnsupportedType(context, typeName, value, originalValue) {
  if (context) {
    return `${typeName}${stringifyValueForError(
      value,
    )} is not a supported Convex type (present at path ${context} in original object ${stringifyValueForError(
      originalValue,
    )}). To learn about Convex's supported types, see https://docs.convex.dev/using/types.`;
  } else {
    return `${typeName}${stringifyValueForError(
      value,
    )} is not a supported Convex type.`;
  }
}

function convexOrUndefinedToJsonInternal(value, originalValue, context) {
  if (value === undefined) {
    return { $undefined: null };
  } else {
    if (originalValue === undefined) {
      throw new Error(
        `Programming error. Current value is ${stringifyValueForError(
          value,
        )} but original value is undefined`,
      );
    }
    return convexToJsonInternal(value, originalValue, context, false);
  }
}

function convexToJsonInternal(
  value,
  originalValue,
  context,
  includeTopLevelUndefined,
) {
  if (value === undefined) {
    const contextText =
      context &&
      ` (present at path ${context} in original object ${stringifyValueForError(
        originalValue,
      )})`;
    throw new Error(
      `undefined is not a valid Convex value${contextText}. To learn about Convex's supported types, see https://docs.convex.dev/using/types.`,
    );
  }
  if (value === null) {
    return value;
  }
  if (typeof value === "bigint") {
    if (value < MIN_INT64 || MAX_INT64 < value) {
      throw new Error(
        `BigInt ${value} does not fit into a 64-bit signed integer.`,
      );
    }
    return { $integer: bigIntToBase64(value) };
  }
  if (typeof value === "number") {
    if (isSpecial(value)) {
      const buffer = new ArrayBuffer(8);
      new DataView(buffer).setFloat64(0, value, LITTLE_ENDIAN);
      return { $float: Base64.fromByteArray(new Uint8Array(buffer)) };
    } else {
      return value;
    }
  }
  if (typeof value === "boolean") {
    return value;
  }
  if (typeof value === "string") {
    return value;
  }
  if (value instanceof ArrayBuffer) {
    return { $bytes: Base64.fromByteArray(new Uint8Array(value)) };
  }
  if (value instanceof CommitTsPlaceholder) {
    return { $commitTs: null };
  }
  if (Array.isArray(value)) {
    return value.map((value, i) =>
      convexToJsonInternal(value, originalValue, context + `[${i}]`, false),
    );
  }
  if (value instanceof Set) {
    throw new Error(
      errorMessageForUnsupportedType(context, "Set", [...value], originalValue),
    );
  }
  if (value instanceof Map) {
    throw new Error(
      errorMessageForUnsupportedType(context, "Map", [...value], originalValue),
    );
  }

  if (!isSimpleObject(value)) {
    const theType = value?.constructor?.name;
    const typeName = theType ? `${theType} ` : "";
    throw new Error(
      errorMessageForUnsupportedType(context, typeName, value, originalValue),
    );
  }

  const out = {};
  const entries = Object.entries(value);
  entries.sort(([k1, _v1], [k2, _v2]) => (k1 === k2 ? 0 : k1 < k2 ? -1 : 1));
  for (const [k, v] of entries) {
    if (v !== undefined) {
      validateObjectField(k);
      out[k] = convexToJsonInternal(v, originalValue, context + `.${k}`, false);
    } else if (includeTopLevelUndefined) {
      validateObjectField(k);
      out[k] = convexOrUndefinedToJsonInternal(
        v,
        originalValue,
        context + `.${k}`,
      );
    }
  }
  return out;
}

function convexToJson(value) {
  return convexToJsonInternal(value, value, "", false);
}

function patchValueToJson(value) {
  return convexToJsonInternal(value, value, "", true);
}
"#;

#[test]
fn convex_to_json_internal_full_real_convex_parity_and_speedup() {
    let parity_script = format!(
        r#"{REAL_CONVEX_TO_JSON_SRC}
        function buildProfiles(n) {{
          const list = [];
          for (let i = 0; i < n; i++) {{
            // Intentionally UNSORTED keys at both root & nested levels to verify compile-time sort!
            list.push({{
              z_notes: i % 5 === 0 ? null : "note-" + i,
              updatedAt: 1700000100000 + i,
              _id: "p975k2m8n4p6q8r0s2t4u6v8w0x2" + String(i).padStart(4, "0"),
              workspaceId: "ws-amage-core",
              active: (i & 1) === 0,
              score: 98.25 + (i % 10),
              level: 1 + (i % 80),
              tags: ["vip", "b2b", "prio-" + (i % 4)],
              meta: {{
                zone: "br-sp",
                source: "api",
                attempts: 1 + (i % 3),
                flags: [true, false, i],
              }},
              email: "user" + i + "@amage.dev",
              displayName: "Perfil #" + i,
              _creationTime: 1700000000000 + i,
            }});
          }}
          return list;
        }}

        const profiles = buildProfiles(400);
        // Warm up well past Tier-1 -> Apex promotion
        let serialized = null;
        for (let r = 0; r < 6; r++) {{
          serialized = convexToJson(profiles);
        }}

        // 1. Verify sorted key order on root & nested object
        const rootKeys = Object.keys(serialized[0]);
        const metaKeys = Object.keys(serialized[0].meta);

        // 2. Special floats: NaN, Infinity, -Infinity, -0, +0 (top-level & nested!)
        const spNan = convexToJson(NaN);
        const spInf = convexToJson(Infinity);
        const spNegInf = convexToJson(-Infinity);
        const spNegZero = convexToJson(-0);
        const spPosZero = convexToJson(0);
        const spNested = convexToJson({{ z: -0, a: NaN, m: Infinity, b: -Infinity, ok: 42 }});

        // 3. undefined field omission vs patchValueToJson top-level undefined
        const omitted = convexToJson({{ b: 2, a: undefined, c: "hi" }});
        const patched = patchValueToJson({{ b: 2, a: undefined, c: "hi" }});
        // Same shape as profiles[0], except one field is undefined!
        const profileWithUndef = {{ ...profiles[0], z_notes: undefined }};
        const omittedProfile = convexToJson(profileWithUndef);

        // 4. Nested undefined inside array -> MUST throw exact error with path ".a.b[1]"!
        let undefPathErr = "no";
        try {{
          convexToJson({{ a: {{ b: [10, undefined, 30] }} }});
        }} catch (e) {{
          undefPathErr = e.message;
        }}
        let topUndefErr = "no";
        try {{
          convexToJson(undefined);
        }} catch (e) {{
          topUndefErr = e.message;
        }}

        // 5. ArrayBuffer ($bytes) & CommitTsPlaceholder ($commitTs)
        const ab = new Uint8Array([1, 2, 3, 255]).buffer;
        const abOut = convexToJson({{ z: ab, a: commitTsPlaceholder }});

        // 6. Set throw & Map throw with full nested path
        let setErr = "no";
        try {{
          convexToJson({{ user: {{ roles: new Set([1, 2]) }} }});
        }} catch (e) {{
          setErr = e.message;
        }}
        let mapErr = "no";
        try {{
          convexToJson({{ cfg: new Map([["k", 1]]) }});
        }} catch (e) {{
          mapErr = e.message;
        }}

        // 7. Bad "$key" throw & non-ASCII key throw
        let dollarErr = "no";
        try {{
          convexToJson({{ ok: 1, "$secret": 2 }});
        }} catch (e) {{
          dollarErr = e.message;
        }}
        let nonAsciiErr = "no";
        try {{
          convexToJson({{ ok: 1, "preço": 2 }});
        }} catch (e) {{
          nonAsciiErr = e.message;
        }}

        // 8. Monkey-patch Number.isNaN, Object.is, Array.prototype.sort mid-run: guards MUST deopt cleanly!
        const origIsNaN = Number.isNaN;
        Number.isNaN = function() {{ return true; }};
        const patchedNanNum = convexToJson(42);
        const patchedNanObj = convexToJson({{ x: 42 }});
        Number.isNaN = origIsNaN;
        const restoredNum = convexToJson(42);

        const origObjIs = Object.is;
        Object.is = function() {{ return true; }};
        const patchedObjIsNum = convexToJson(7);
        const patchedObjIsObj = convexToJson({{ x: 7 }});
        Object.is = origObjIs;

        const origSort = Array.prototype.sort;
        Array.prototype.sort = function() {{ return this.reverse(); }};
        const patchedSortKeys = Object.keys(convexToJson({{ a: 1, b: 2, c: 3 }}));
        Array.prototype.sort = origSort;

        // 9. Adversarial function that ACTUALLY observes its string-concat context arg must NOT erase it!
        function pathTagger(val, prefix) {{
          if (val === null || typeof val !== "object") return prefix + "=" + String(val);
          const out = {{}};
          for (const [k, v] of Object.entries(val)) {{
            out[k] = pathTagger(v, prefix + "." + k);
          }}
          return out;
        }}
        let tagged = null;
        for (let i = 0; i < 600; i++) {{
          tagged = pathTagger({{ a: 1, nested: {{ b: "ok" }} }}, "root");
        }}

        JSON.stringify({{
          len: serialized.length,
          p0: serialized[0],
          p399: serialized[399],
          rootKeys,
          metaKeys,
          spNan,
          spInf,
          spNegInf,
          spNegZero,
          spPosZero,
          spNested,
          omitted,
          patched,
          omittedProfileHasZ: Object.hasOwn(omittedProfile, "z_notes"),
          undefPathErr,
          topUndefErr,
          abOut,
          setErr,
          mapErr,
          dollarErr,
          nonAsciiErr,
          patchedNanNum,
          patchedNanObj,
          restoredNum,
          patchedObjIsNum,
          patchedObjIsObj,
          patchedSortKeys,
          tagged,
        }});
        "#
    );

    let mut vm_i = make_vm_interp();
    let mut vm_c = make_vm_cranelift();
    let mut vm_a = make_vm_apex();

    let out_i = eval_str(&mut vm_i, &parity_script);
    let out_c = eval_str(&mut vm_c, &parity_script);
    let out_a = eval_str(&mut vm_a, &parity_script);

    assert_eq!(out_a, out_i, "Apex convexToJson must match Interpreter bit-for-bit");
    assert_eq!(out_a, out_c, "Apex convexToJson must match Cranelift bit-for-bit");
    assert!(
        out_a.contains("present at path .a.b[1]"),
        "must preserve exact nested error path .a.b[1], got: {out_a}"
    );
    assert!(
        out_a.contains(r#""rootKeys":["_creationTime","_id","active","displayName","email","level","meta","score","tags","updatedAt","workspaceId","z_notes"]"#),
        "root keys must be lexicographically sorted at compile time!"
    );

    // ---- Head-to-Head Benchmark: convexToJson(400 profiles) Kodra Apex vs Kodra Cranelift ----
    let bench_setup = format!(
        r#"{REAL_CONVEX_TO_JSON_SRC}
        const PROFILES = [];
        for (let i = 0; i < 400; i++) {{
          PROFILES.push({{
            z_notes: i % 5 === 0 ? null : "note-" + i,
            updatedAt: 1700000100000 + i,
            _id: "p975k2m8n4p6q8r0s2t4u6v8w0x2" + String(i).padStart(4, "0"),
            workspaceId: "ws-amage-core",
            active: (i & 1) === 0,
            score: 98.25 + (i % 10),
            level: 1 + (i % 80),
            tags: ["vip", "b2b", "prio-" + (i % 4)],
            meta: {{
              zone: "br-sp",
              source: "api",
              attempts: 1 + (i % 3),
              flags: [true, false, i],
            }},
            email: "user" + i + "@amage.dev",
            displayName: "Perfil #" + i,
            _creationTime: 1700000000000 + i,
          }});
        }}
        function runConvexToJson() {{
          const out = convexToJson(PROFILES);
          let acc = 0;
          for (let i = 0; i < out.length; i++) {{
            acc += out[i].level + out[i].meta.attempts;
          }}
          return acc;
        }}
        "#
    );

    let run_bench = |name: &str, mut vm: Vm| -> (Duration, String) {
        vm.eval(&bench_setup).unwrap();
        let mut r = String::new();
        for _ in 0..6 {
            r = eval_str(&mut vm, "runConvexToJson()");
        }
        let mut times = Vec::with_capacity(5);
        for _ in 0..5 {
            let t0 = Instant::now();
            r = eval_str(&mut vm, "runConvexToJson()");
            times.push(t0.elapsed());
        }
        let med = median(times);
        eprintln!(
            "[APEX v2 convexToJson] {name:<10} | 400 profiles={:.3}ms | gc_runs={} | jit_us={} | opt={}",
            med.as_secs_f64() * 1000.0,
            vm.heap.total_gc_runs,
            vm.jit_stats.compile_time_us,
            vm.jit_stats.boxed_opt_chunks,
        );
        (med, r)
    };

    let (cl_t, cl_r) = run_bench("Cranelift", make_vm_cranelift());
    let (ap_t, ap_r) = run_bench("KodraApex", make_vm_apex());
    assert_eq!(ap_r, cl_r, "convexToJson(400 profiles) checksum mismatch");
    eprintln!(
        "[APEX v2 SPEEDUP] convexToJson(400 profiles) vs Cranelift: {:.2}x",
        cl_t.as_secs_f64() / ap_t.as_secs_f64()
    );
}

#[test]
fn apex_v2_pinned_this_zod_class_methods_and_soundness() {
    let script = r#"
    class ZodString {
      constructor(minLen) { this.minLen = minLen; }
      parse(v) {
        if (typeof v !== "string") return { status: "aborted", error: "str" };
        if (v.length < this.minLen) return { status: "aborted", error: "min" };
        return { status: "valid", value: v };
      }
    }
    class ZodNumber {
      constructor(min) { this.min = min; }
      parse(v) {
        if (typeof v !== "number" || !Number.isFinite(v)) return { status: "aborted", error: "num" };
        if (v < this.min) return { status: "aborted", error: "min" };
        return { status: "valid", value: v };
      }
    }
    class ZodBoolean {
      parse(v) {
        if (typeof v !== "boolean") return { status: "aborted", error: "bool" };
        return { status: "valid", value: v };
      }
    }
    class ZodObject {
      constructor(shape) { this.shape = shape; }
      parse(input) {
        if (input === null || typeof input !== "object" || Array.isArray(input)) {
          return { status: "aborted", error: "obj" };
        }
        const out = {};
        for (const [k, validator] of Object.entries(this.shape)) {
          const res = validator.parse(input[k]);
          if (res.status !== "valid") return res;
          out[k] = res.value;
        }
        return { status: "valid", value: out };
      }
    }

    const userSchema = new ZodObject({
      name: new ZodString(2),
      email: new ZodString(5),
      age: new ZodNumber(18),
      active: new ZodBoolean(),
      meta: new ZodObject({
        region: new ZodString(2),
        tier: new ZodNumber(1),
      }),
    });
    const otherSchema = new ZodObject({
      code: new ZodString(3),
      qty: new ZodNumber(0),
    });

    const rows = [];
    for (let i = 0; i < 400; i++) {
      rows.push({
        name: "User" + i,
        email: "u" + i + "@amage.dev",
        age: 20 + (i % 40),
        active: (i & 1) === 0,
        meta: { region: "SP", tier: 1 + (i % 3) },
      });
    }
    let lastUser = null;
    for (let r = 0; r < 6; r++) {
      for (let i = 0; i < rows.length; i++) lastUser = userSchema.parse(rows[i]);
    }
    let lastOther = null;
    for (let i = 0; i < 200; i++) {
      lastOther = otherSchema.parse({ code: "ABC", qty: i });
    }

    // Invalid inputs
    const badAge = userSchema.parse({ ...rows[0], age: 12 });
    const badMeta = userSchema.parse({ ...rows[0], meta: { region: "X", tier: 1 } });

    // Mutate pinned `this` sub-validator minLen mid-run -> ObjSlotEq MUST catch it!
    userSchema.shape.name.minLen = 99;
    const afterMinMut = userSchema.parse(rows[0]);
    userSchema.shape.name.minLen = 2;
    const afterRestore = userSchema.parse(rows[0]);

    JSON.stringify({
      lastUser,
      lastOther,
      badAge,
      badMeta,
      afterMinMut,
      restoredOk: afterRestore.status,
    });
    "#;

    let mut vm_i = make_vm_interp();
    let mut vm_c = make_vm_cranelift();
    let mut vm_a = make_vm_apex();

    let out_i = eval_str(&mut vm_i, script);
    let out_c = eval_str(&mut vm_c, script);
    let out_a = eval_str(&mut vm_a, script);

    assert_eq!(out_a, out_i, "Pinned-this Zod class must match Interpreter");
    assert_eq!(out_a, out_c, "Pinned-this Zod class must match Cranelift");
}

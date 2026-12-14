//! Bridge for diagnostics, safe value summaries, stats, and error code explanations.
//! Designed to match Pilar 1's `kodra-diag` / `Vm` JSON v1 schema identically so merging
//! `feat/p1-diagnostics` plugs straight into real stack traces, `SourceTable`, and `VmStats`.

use crate::json::JsonWriter;
use kodra_ts::TsError;
use kodra_vm::{ObjKind, Value, Vm};

#[derive(Debug, Clone)]
pub struct CliDiag {
    pub code: &'static str,
    pub kind: String,
    pub phase: &'static str,
    pub severity: &'static str,
    pub message: String,
    pub file: Option<String>,
    pub start_byte: Option<u32>,
    pub end_byte: Option<u32>,
    pub line: Option<u32>,
    pub column: Option<u32>,
    pub source_line: Option<String>,
    pub hint: Option<String>,
    pub frames: Vec<String>,
}

impl CliDiag {
    pub fn simple(
        code: &'static str,
        kind: impl Into<String>,
        phase: &'static str,
        message: impl Into<String>,
    ) -> Self {
        Self {
            code,
            kind: kind.into(),
            phase,
            severity: "error",
            message: message.into(),
            file: None,
            start_byte: None,
            end_byte: None,
            line: None,
            column: None,
            source_line: None,
            hint: None,
            frames: Vec::new(),
        }
    }

    pub fn from_ts_error(err: &TsError, file: &str, src: &str) -> Self {
        let (line, col, line_text) = byte_to_line_col(src, err.span.start as usize);
        Self {
            code: err.code,
            kind: "TypeScriptError".to_owned(),
            phase: "typescript",
            severity: "error",
            message: err.message.clone(),
            file: Some(file.to_owned()),
            start_byte: Some(err.span.start),
            end_byte: Some(err.span.end),
            line: Some(line),
            column: Some(col),
            source_line: Some(line_text),
            hint: err.hint.clone(),
            frames: Vec::new(),
        }
    }

    pub fn from_span_error(
        code: &'static str,
        kind: &str,
        phase: &'static str,
        message: String,
        file: &str,
        src: &str,
        start: u32,
        end: u32,
    ) -> Self {
        let (line, col, line_text) = byte_to_line_col(src, start as usize);
        Self {
            code,
            kind: kind.to_owned(),
            phase,
            severity: "error",
            message,
            file: Some(file.to_owned()),
            start_byte: Some(start),
            end_byte: Some(end),
            line: Some(line),
            column: Some(col),
            source_line: Some(line_text),
            hint: None,
            frames: Vec::new(),
        }
    }

    pub fn with_hint(mut self, hint: Option<String>) -> Self {
        self.hint = hint;
        self
    }

    pub fn render_human(&self, color: bool) -> String {
        let (red, bold, cyan, yellow, dim, reset) = if color {
            ("\x1b[31m", "\x1b[1m", "\x1b[36m", "\x1b[33m", "\x1b[2m", "\x1b[0m")
        } else {
            ("", "", "", "", "", "")
        };
        let mut out = String::new();
        out.push_str(&format!(
            "{red}{bold}{} [{}]{reset}: {}\n",
            self.kind, self.code, self.message
        ));
        if let Some(ref f) = self.file {
            match (self.line, self.column) {
                (Some(l), Some(c)) => out.push_str(&format!("  {cyan}-->{reset} {f}:{l}:{c}\n")),
                _ => out.push_str(&format!("  {cyan}-->{reset} {f}\n")),
            }
        }
        if let (Some(line_no), Some(col), Some(text)) =
            (self.line, self.column, &self.source_line)
        {
            let gutter = format!("{line_no}");
            let pad = " ".repeat(gutter.len());
            out.push_str(&format!("{dim}{pad} |{reset}\n"));
            out.push_str(&format!("{cyan}{gutter}{reset} {dim}|{reset} {text}\n"));
            let caret_pad = " ".repeat(col.saturating_sub(1) as usize);
            let width = match (self.start_byte, self.end_byte) {
                (Some(s), Some(e)) if e > s => ((e - s) as usize).clamp(1, 60),
                _ => 1,
            };
            let carets = "^".repeat(width);
            out.push_str(&format!(
                "{dim}{pad} |{reset} {caret_pad}{red}{bold}{carets}{reset}\n"
            ));
        }
        if let Some(ref hint) = self.hint {
            out.push_str(&format!("  {yellow}help{reset}: {hint}\n"));
        }
        for frame in &self.frames {
            out.push_str(&format!("    {dim}at {frame}{reset}\n"));
        }
        out
    }

    pub fn write_json(&self, w: &mut JsonWriter) {
        w.begin_object();
        w.kv_str("code", self.code);
        w.kv_str("kind", &self.kind);
        w.kv_str("phase", self.phase);
        w.kv_str("severity", self.severity);
        w.kv_str("message", &self.message);
        w.key("primary");
        if let Some(ref file) = self.file {
            w.begin_object();
            w.kv_str("file", file);
            if let Some(s) = self.start_byte {
                w.kv_u64("start_byte", s as u64);
            }
            if let Some(e) = self.end_byte {
                w.kv_u64("end_byte", e as u64);
            }
            if let Some(l) = self.line {
                w.kv_u64("line", l as u64);
            }
            if let Some(c) = self.column {
                w.kv_u64("column", c as u64);
            }
            w.end_object();
        } else {
            w.null();
        }
        w.kv_opt_str("hint", self.hint.as_deref());
        w.key("frames");
        w.begin_array();
        for f in &self.frames {
            w.str_val(f);
        }
        w.end_array();
        w.end_object();
    }
}

/// Compute 1-indexed `(line, column, line_text)` for a byte offset in `src`.
pub fn byte_to_line_col(src: &str, byte_offset: usize) -> (u32, u32, String) {
    let clamped = byte_offset.min(src.len());
    let mut line = 1u32;
    let mut line_start = 0usize;
    let bytes = src.as_bytes();
    let mut i = 0usize;
    while i < clamped {
        if bytes[i] == b'\n' {
            line += 1;
            line_start = i + 1;
            i += 1;
        } else if bytes[i] == b'\r' {
            line += 1;
            if i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                i += 2;
            } else {
                i += 1;
            }
            line_start = i;
        } else {
            i += 1;
        }
    }
    let col = src[line_start..clamped].chars().count() as u32 + 1;
    let mut line_end = clamped;
    while line_end < bytes.len() && bytes[line_end] != b'\n' && bytes[line_end] != b'\r' {
        line_end += 1;
    }
    let line_text = src[line_start..line_end].to_owned();
    (line, col, line_text)
}

/// Safe, getter-free discriminated summary of a JS `Value` (never invokes user JS or loops on cycles).
pub struct SafeValueSummary {
    pub type_tag: &'static str,
    pub display: String,
    pub detail: String,
    pub json_primitive: Option<String>,
}

pub fn summarize_value(vm: &Vm, val: Value) -> SafeValueSummary {
    if val.is_undefined() {
        return SafeValueSummary {
            type_tag: "undefined",
            display: "undefined".to_owned(),
            detail: "undefined (primitive)".to_owned(),
            json_primitive: None,
        };
    }
    if val.is_null() {
        return SafeValueSummary {
            type_tag: "null",
            display: "null".to_owned(),
            detail: "null (primitive)".to_owned(),
            json_primitive: Some("null".to_owned()),
        };
    }
    if val == Value::TRUE {
        return SafeValueSummary {
            type_tag: "boolean",
            display: "true".to_owned(),
            detail: "boolean (true)".to_owned(),
            json_primitive: Some("true".to_owned()),
        };
    }
    if val == Value::FALSE {
        return SafeValueSummary {
            type_tag: "boolean",
            display: "false".to_owned(),
            detail: "boolean (false)".to_owned(),
            json_primitive: Some("false".to_owned()),
        };
    }
    if let Some(i) = val.as_int() {
        let s = i.to_string();
        return SafeValueSummary {
            type_tag: "number",
            display: s.clone(),
            detail: format!("number (i32 fast-tag: {s})"),
            json_primitive: Some(s),
        };
    }
    if let Some(f) = val.as_f64() {
        let disp = if f.is_nan() {
            "NaN".to_owned()
        } else if f.is_infinite() {
            if f.is_sign_positive() {
                "Infinity".to_owned()
            } else {
                "-Infinity".to_owned()
            }
        } else if f == 0.0 && f.is_sign_negative() {
            "-0".to_owned()
        } else {
            kodra_vm::format_js_number(f)
        };
        let prim = if f.is_finite() && !(f == 0.0 && f.is_sign_negative()) {
            Some(disp.clone())
        } else {
            None
        };
        return SafeValueSummary {
            type_tag: "number",
            display: disp.clone(),
            detail: format!("number (f64: {disp})"),
            json_primitive: prim,
        };
    }
    if let Some(sid) = val.as_str_id() {
        let s = vm.heap.str_ref(sid);
        let mut quoted = String::new();
        crate::json::write_escaped_str(&mut quoted, s);
        return SafeValueSummary {
            type_tag: "string",
            display: s.to_owned(),
            detail: format!("string (len: {} bytes)", s.len()),
            json_primitive: Some(quoted),
        };
    }
    if val.as_bigint_id().is_some() {
        let s = format!("{}n", vm.val_to_rust_string(val));
        return SafeValueSummary {
            type_tag: "bigint",
            display: s.clone(),
            detail: format!("bigint ({s})"),
            json_primitive: None,
        };
    }
    if let Some(sy) = val.as_sym_id() {
        let desc = vm.heap.symbols[sy as usize].as_deref().unwrap_or("");
        let disp = format!("Symbol({desc})");
        return SafeValueSummary {
            type_tag: "symbol",
            display: disp.clone(),
            detail: format!("symbol ({disp})"),
            json_primitive: None,
        };
    }
    if let Some(oid) = val.as_obj_id() {
        let obj = &vm.heap.objects[oid as usize];
        let shape = vm.heap.shapes.get(obj.shape);
        let keys: Vec<&str> = shape
            .prop_order
            .iter()
            .filter_map(|&a| {
                let s = vm.interner.resolve(a);
                if s.starts_with('\x01') {
                    None
                } else {
                    Some(s)
                }
            })
            .take(8)
            .collect();
        match obj.kind {
            ObjKind::Array => {
                let len = vm.heap.arrays[obj.extra as usize].len();
                return SafeValueSummary {
                    type_tag: "array",
                    display: format!("Array({len})"),
                    detail: format!("object Array (len: {len}, shape #{})", obj.shape),
                    json_primitive: None,
                };
            }
            ObjKind::Closure => {
                let cidx = vm.heap.closures[obj.extra as usize].chunk_idx as usize;
                let fname = vm
                    .program
                    .chunks
                    .get(cidx)
                    .and_then(|c| c.name)
                    .map(|a| vm.interner.resolve(a))
                    .unwrap_or("<anonymous>");
                let is_jit = vm.jit_entries.get(cidx).is_some_and(|e| e.is_some());
                return SafeValueSummary {
                    type_tag: "function",
                    display: format!("[Function: {fname}]"),
                    detail: format!(
                        "function {fname} (chunk #{cidx}, jit: {})",
                        if is_jit { "compiled" } else { "interp" }
                    ),
                    json_primitive: None,
                };
            }
            ObjKind::NativeFn => {
                let nf = &vm.heap.native_fns[obj.extra as usize];
                let fname = vm.interner.resolve(nf.name);
                return SafeValueSummary {
                    type_tag: "function",
                    display: format!("[Function: {fname} (native)]"),
                    detail: format!("function {fname} (native builtin)"),
                    json_primitive: None,
                };
            }
            ObjKind::BoundFn => {
                return SafeValueSummary {
                    type_tag: "function",
                    display: "[Function: bound]".to_owned(),
                    detail: "function (bound)".to_owned(),
                    json_primitive: None,
                };
            }
            ObjKind::Error => {
                let e = &vm.heap.errors[obj.extra as usize];
                return SafeValueSummary {
                    type_tag: "error",
                    display: format!("{}: {}", e.name, e.message),
                    detail: format!("object {} (Error)", e.name),
                    json_primitive: None,
                };
            }
            ObjKind::RegExp => {
                let r = &vm.heap.regexps[obj.extra as usize];
                let disp = format!("/{}/{}", r.pattern, r.flags);
                return SafeValueSummary {
                    type_tag: "regexp",
                    display: disp.clone(),
                    detail: format!("object RegExp ({disp})"),
                    json_primitive: None,
                };
            }
            ObjKind::Map => {
                let sz = vm.heap.maps[obj.extra as usize].live_count;
                return SafeValueSummary {
                    type_tag: "map",
                    display: format!("Map({sz})"),
                    detail: format!("object Map (size: {sz})"),
                    json_primitive: None,
                };
            }
            ObjKind::Set => {
                let sz = vm.heap.sets[obj.extra as usize].live_count;
                return SafeValueSummary {
                    type_tag: "set",
                    display: format!("Set({sz})"),
                    detail: format!("object Set (size: {sz})"),
                    json_primitive: None,
                };
            }
            ObjKind::Promise => {
                return SafeValueSummary {
                    type_tag: "promise",
                    display: "Promise { ... }".to_owned(),
                    detail: "object Promise".to_owned(),
                    json_primitive: None,
                };
            }
            ObjKind::TypedArray => {
                let ta = &vm.heap.typed_arrays[obj.extra as usize];
                let elem_sz = ta.kind.element_size();
                let len = ta.byte_length.map(|b| b / elem_sz).unwrap_or(0);
                return SafeValueSummary {
                    type_tag: "typedarray",
                    display: format!("{}({len})", ta.kind.name()),
                    detail: format!("object {} (len: {len})", ta.kind.name()),
                    json_primitive: None,
                };
            }
            _ => {
                let preview = if keys.is_empty() {
                    "{}".to_owned()
                } else {
                    format!("{{ {} }}", keys.join(", "))
                };
                return SafeValueSummary {
                    type_tag: "object",
                    display: preview.clone(),
                    detail: format!("object (shape #{}, keys: {preview})", obj.shape),
                    json_primitive: None,
                };
            }
        }
    }
    SafeValueSummary {
        type_tag: "undefined",
        display: "undefined".to_owned(),
        detail: "undefined".to_owned(),
        json_primitive: None,
    }
}

pub fn write_value_summary_json(w: &mut JsonWriter, s: &SafeValueSummary) {
    w.begin_object();
    w.kv_str("type", s.type_tag);
    w.kv_str("display", &s.display);
    if let Some(ref raw) = s.json_primitive {
        w.kv_raw("value", raw);
    }
    w.end_object();
}

pub fn write_vm_stats_json(w: &mut JsonWriter, vm: &Vm) {
    let compiled = vm.jit_entries.iter().filter(|e| e.is_some()).count() as u64;
    w.begin_object();
    w.key("jit");
    w.begin_object();
    w.kv_bool("enabled", vm.jit_enabled);
    w.kv_u64("compiled_chunks", compiled);
    w.end_object();
    w.key("gc");
    w.begin_object();
    w.kv_u64("collections", vm.heap.total_gc_runs as u64);
    w.kv_u64("objects_reclaimed", vm.heap.total_freed_objects as u64);
    w.kv_u64("strings_reclaimed", vm.heap.total_freed_strings as u64);
    w.kv_u64("live_objects", vm.heap.objects.len() as u64);
    w.kv_u64("live_strings", vm.heap.strings.len() as u64);
    w.end_object();
    w.key("vm");
    w.begin_object();
    w.kv_u64("chunks_total", vm.program.chunks.len() as u64);
    w.kv_u64("modules_loaded", vm.module_state.cache.len() as u64);
    w.end_object();
    w.end_object();
}

pub fn format_vm_stats_human(vm: &Vm, elapsed_ms: f64) -> String {
    let compiled = vm.jit_entries.iter().filter(|e| e.is_some()).count();
    format!(
        "[kodra stats] elapsed={elapsed_ms:.3}ms chunks={} jit_compiled={compiled} \
         objects={} strings={} gc_runs={} reclaimed_obj={} modules={}",
        vm.program.chunks.len(),
        vm.heap.objects.len(),
        vm.heap.strings.len(),
        vm.heap.total_gc_runs,
        vm.heap.total_freed_objects,
        vm.module_state.cache.len(),
    )
}

pub struct CodeExplanation {
    pub code: &'static str,
    pub title: &'static str,
    pub category: &'static str,
    pub summary: &'static str,
    pub example: &'static str,
    pub fix: &'static str,
}

pub fn explain_code(code: &str) -> Option<CodeExplanation> {
    match code.to_ascii_uppercase().as_str() {
        "KODRA_E1001" => Some(CodeExplanation {
            code: "KODRA_E1001",
            title: "Syntax Error",
            category: "Lexer / Parser",
            summary: "The input contains invalid JavaScript syntax or an unexpected token.",
            example: "const x = (1 + 2;",
            fix: "Check matching delimiters, semicolons, and statement syntax at the highlighted span.",
        }),
        "KODRA_E2001" => Some(CodeExplanation {
            code: "KODRA_E2001",
            title: "Invalid TypeScript Syntax",
            category: "TypeScript Transform",
            summary: "Malformed TypeScript type annotation, generic list, or declaration.",
            example: "function f<T extends>(x: T) {}",
            fix: "Fix the TypeScript syntax at the indicated span.",
        }),
        "KODRA_E2002" => Some(CodeExplanation {
            code: "KODRA_E2002",
            title: "Unsupported TypeScript Construct",
            category: "TypeScript Transform",
            summary: "This TypeScript feature is intentionally rejected rather than silently miscompiled (e.g., runtime `namespace`, decorators `@dec`, JSX/TSX, `<Type>expr`, `import =`/`export =`, executing `.d.ts`, or conditional `super()` with parameter properties).",
            example: "const x = <number>y; // or: namespace Foo { export const a = 1; }",
            fix: "Use erasable TS / standard ES module equivalents (`y as number`, `export const a = 1`, explicit `this.x = x;` after `super()`).",
        }),
        "KODRA_E2003" => Some(CodeExplanation {
            code: "KODRA_E2003",
            title: "TypeScript Complexity Limit Exceeded",
            category: "TypeScript Transform",
            summary: "Deeply nested type expression or excessive backtracking exceeded safe parsing limits.",
            example: "type Deep = Array<Array<...>>;",
            fix: "Simplify nested type aliases or split complex type definitions.",
        }),
        "KODRA_E3001" => Some(CodeExplanation {
            code: "KODRA_E3001",
            title: "ReferenceError",
            category: "Runtime",
            summary: "Accessed an undeclared variable or a `let`/`const` binding before initialization (TDZ).",
            example: "console.log(undeclaredVar);",
            fix: "Declare the variable before use or fix the typo in the identifier name.",
        }),
        "KODRA_E3002" => Some(CodeExplanation {
            code: "KODRA_E3002",
            title: "TypeError",
            category: "Runtime",
            summary: "Performed an invalid operation for a value's runtime type (e.g., calling a non-function or reading properties of null/undefined).",
            example: "const x = null; x.foo;",
            fix: "Guard null/undefined values (`x?.foo`) or check the method name and receiver type.",
        }),
        "KODRA_E3003" => Some(CodeExplanation {
            code: "KODRA_E3003",
            title: "RangeError",
            category: "Runtime",
            summary: "A numeric value or recursion depth fell outside its allowed range.",
            example: "function loop() { return loop(); } loop();",
            fix: "Check recursion base cases and numeric bounds (array length, radix, precision).",
        }),
        "KODRA_E4001" => Some(CodeExplanation {
            code: "KODRA_E4001",
            title: "Module Resolution Error",
            category: "Modules",
            summary: "Could not resolve an ES module specifier to an existing `.ts`, `.mts`, `.js`, or `.mjs` file.",
            example: "import { foo } from './missing.ts';",
            fix: "Verify the relative path and file extension.",
        }),
        "KODRA_E5001" => Some(CodeExplanation {
            code: "KODRA_E5001",
            title: "Bytecode / Wasm AOT Compilation Error",
            category: "Compilation",
            summary: "Compilation to Kodra bytecode or WebAssembly AOT failed (or a required Wasm export was ineligible).",
            example: "kodra wasm build app.ts --require-export handler",
            fix: "Inspect the `excluded` reasons or switch `--mode dynamic` for functions using heap objects/JSON.",
        }),
        "KODRA_E6001" => Some(CodeExplanation {
            code: "KODRA_E6001",
            title: "Test Runner Failure / Timeout",
            category: "Test Runner",
            summary: "A test failed an assertion, threw an uncaught error, crashed its worker, or exceeded `--timeout`.",
            example: "expect(1 + 1).toBe(3);",
            fix: "Check the diff/stack trace or increase `--timeout <ms>` for legitimately slow tests.",
        }),
        "KODRA_E7001" => Some(CodeExplanation {
            code: "KODRA_E7001",
            title: "CLI Usage or I/O Error",
            category: "CLI",
            summary: "Invalid CLI arguments or unable to read/write a requested file.",
            example: "kodra run nonexistent.ts",
            fix: "Check the path and run `kodra --help` for valid command syntax.",
        }),
        _ => None,
    }
}

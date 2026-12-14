//! Zero-JS-execution diagnostics, stack trace capture/formatting, smart suggestions,
//! discriminated value summaries, console output routing, and VM observability snapshots.

use crate::heap::{
    ObjKind, RawStackFrame, FLAG_GC_FREE, RAW_FRAME_ASYNC, RAW_FRAME_CONSTRUCT, RAW_FRAME_JIT,
    RAW_FRAME_MODULE, RAW_FRAME_NATIVE,
};
use crate::shape::INVALID_OBJ;
use crate::value::{format_js_number, Value};
use crate::vm::{
    RuntimeError, Vm, FRAME_CONSTRUCT, FRAME_JIT, FRAME_NATIVE, PC_UNKNOWN,
};
use kodra_ast::Atom;
use kodra_bytecode::{ChunkKind, Instr};
use kodra_diag::codes;
use kodra_diag::json::write_escaped_json_str;
use kodra_diag::suggest::find_best_match;
use kodra_diag::{
    Applicability, Diagnostic, FramePrecision, FrameTier, GcSummary, JitTraceEvent, OutputEvent,
    OutputStream, Phase, RuntimeSummary, SourceSpan, StackFrame, Suggestion, ValueSummary, VmStats,
};
use rustc_hash::FxHashSet;
use std::fmt::Write;

const MAX_CAUSE_DEPTH: usize = 8;

impl Vm {
    /// Capture an immutable, bounded, scalar-only snapshot of active JS/JIT call frames.
    ///
    /// Skips internal module factory/helper frames (`ChunkKind::ModuleFactory` / `InternalHelper`)
    /// and caps at `self.max_stack_frames` so stack overflow or retained errors stay O(1).
    pub fn capture_raw_stack(&self) -> (Vec<RawStackFrame>, bool, u32) {
        let cap = self.max_stack_frames.max(1);
        let mut out = Vec::with_capacity(self.active_frames.len().min(cap));
        let mut omitted = 0u32;

        for frame in self.active_frames.iter().rev() {
            let is_native = (frame.flags & FRAME_NATIVE) != 0 || frame.chunk_idx == u32::MAX;
            if !is_native {
                if let Some(chunk) = self.program.chunks.get(frame.chunk_idx as usize) {
                    if matches!(
                        chunk.kind,
                        ChunkKind::ModuleFactory | ChunkKind::InternalHelper
                    ) {
                        continue;
                    }
                    if chunk
                        .name
                        .is_some_and(|a| self.interner.resolve(a).starts_with('\x01'))
                    {
                        continue;
                    }
                }
            }
            if out.len() >= cap {
                omitted = omitted.saturating_add(1);
                continue;
            }
            let mut flags = 0u8;
            if (frame.flags & FRAME_JIT) != 0 {
                flags |= RAW_FRAME_JIT;
            }
            if (frame.flags & FRAME_CONSTRUCT) != 0 {
                flags |= RAW_FRAME_CONSTRUCT;
            }
            if is_native {
                flags |= RAW_FRAME_NATIVE;
            } else if let Some(chunk) = self.program.chunks.get(frame.chunk_idx as usize) {
                if chunk.kind == ChunkKind::ModuleBody {
                    flags |= RAW_FRAME_MODULE;
                }
                if chunk.is_async {
                    flags |= RAW_FRAME_ASYNC;
                }
            }
            out.push(RawStackFrame {
                chunk_idx: frame.chunk_idx,
                pc: frame.pc,
                native_name: Atom(0),
                flags,
            });
        }

        let truncated = omitted > 0;
        (out, truncated, omitted)
    }

    /// Resolve scalar `RawStackFrame`s into displayable/serializable `StackFrame`s.
    /// Strictly read-only — NEVER executes JavaScript.
    pub fn resolve_raw_frames(&self, raw: &[RawStackFrame]) -> Vec<StackFrame> {
        let mut frames = Vec::with_capacity(raw.len());
        for &rf in raw {
            let is_jit = (rf.flags & RAW_FRAME_JIT) != 0;
            let is_native = (rf.flags & RAW_FRAME_NATIVE) != 0 || rf.chunk_idx == u32::MAX;
            let is_constructor = (rf.flags & RAW_FRAME_CONSTRUCT) != 0;
            let is_module = (rf.flags & RAW_FRAME_MODULE) != 0;
            let is_async = (rf.flags & RAW_FRAME_ASYNC) != 0;

            if is_native {
                let fn_name = if rf.native_name.0 != 0 {
                    self.interner.resolve(rf.native_name).to_owned()
                } else {
                    "<native>".to_owned()
                };
                frames.push(StackFrame {
                    function_name: fn_name,
                    file: None,
                    line: None,
                    col: None,
                    source_span: None,
                    tier: FrameTier::Native,
                    precision: FramePrecision::Exact,
                    is_constructor,
                    is_async,
                    is_module: false,
                });
                continue;
            }

            let Some(chunk) = self.program.chunks.get(rf.chunk_idx as usize) else {
                continue;
            };
            let function_name = match chunk.name {
                Some(a) => {
                    let s = self.interner.resolve(a);
                    if s.is_empty() || s.starts_with('\x01') {
                        String::new()
                    } else {
                        s.to_owned()
                    }
                }
                None => match chunk.kind {
                    ChunkKind::Script => String::new(),
                    ChunkKind::ModuleBody => String::new(),
                    _ => "<anonymous>".to_owned(),
                },
            };

            let (span, precision) = if rf.pc != PC_UNKNOWN {
                let sp = chunk.span_at_pc(rf.pc as usize);
                (
                    sp,
                    if is_jit {
                        FramePrecision::Partial
                    } else {
                        FramePrecision::Exact
                    },
                )
            } else {
                (
                    chunk.span,
                    if is_jit {
                        FramePrecision::Partial
                    } else {
                        FramePrecision::Exact
                    },
                )
            };

            let (file, line, col, source_span) = if chunk.source_id.is_valid() {
                if span.is_valid() {
                    let ss = SourceSpan::new(chunk.source_id, span);
                    if let Some(loc) = self.sources.resolve_location(ss) {
                        (Some(loc.file), Some(loc.start.line), Some(loc.start.col), Some(ss))
                    } else {
                        (
                            self.sources.get(chunk.source_id).map(|s| s.name.clone()),
                            None,
                            None,
                            None,
                        )
                    }
                } else {
                    (
                        self.sources.get(chunk.source_id).map(|s| s.name.clone()),
                        None,
                        None,
                        None,
                    )
                }
            } else {
                (None, None, None, None)
            };

            frames.push(StackFrame {
                function_name,
                file,
                line,
                col,
                source_span,
                tier: if is_jit {
                    FrameTier::Jit
                } else {
                    FrameTier::Interpreter
                },
                precision,
                is_constructor,
                is_async,
                is_module: is_module || chunk.kind == ChunkKind::ModuleBody,
            });
        }
        frames
    }

    /// Format a V8-style `Error.prototype.stack` string lazily from captured raw frames.
    pub fn format_v8_stack(
        &self,
        name: &str,
        message: &str,
        raw_frames: &[RawStackFrame],
        truncated: bool,
        omitted: u32,
    ) -> String {
        let mut out = String::new();
        if name.is_empty() {
            out.push_str(message);
        } else if message.is_empty() {
            out.push_str(name);
        } else {
            let _ = write!(out, "{name}: {message}");
        }

        let resolved = self.resolve_raw_frames(raw_frames);
        if resolved.is_empty() {
            out.push_str("\n    at <anonymous>");
            return out;
        }
        for frame in &resolved {
            out.push_str("\n    at ");
            if frame.is_async {
                out.push_str("async ");
            }
            if frame.is_constructor {
                out.push_str("new ");
            }
            let has_name = !frame.function_name.is_empty() && !frame.is_module;
            if has_name {
                out.push_str(&frame.function_name);
            }
            match (&frame.file, frame.line, frame.col) {
                (Some(f), Some(l), Some(c)) => {
                    if has_name {
                        let _ = write!(out, " ({f}:{l}:{c})");
                    } else {
                        let _ = write!(out, "{f}:{l}:{c}");
                    }
                }
                (Some(f), None, _) => {
                    if has_name {
                        let _ = write!(out, " ({f})");
                    } else {
                        out.push_str(f);
                    }
                }
                _ => {
                    if !has_name {
                        out.push_str("<anonymous>");
                    }
                }
            }
        }
        if truncated && omitted > 0 {
            let _ = write!(out, "\n    ... {omitted} more frame(s) omitted");
        }
        out
    }

    /// Build a complete, structured `Diagnostic` from a `RuntimeError` (NEVER executes JS!).
    /// Includes primary source span, secondary labels, structured suggestions, stack trace,
    /// and recursively walks `err.cause` (own data properties only, cycle-safe, max depth 8).
    pub fn runtime_error_to_diagnostic(&self, err: &RuntimeError) -> Diagnostic {
        let mut frames = self.resolve_raw_frames(&err.frames);
        let mut primary = err.primary;
        let mut code = err.code;
        let mut hint = err.hint.clone();
        let mut replacement = err.suggestion_replacement.clone();
        let mut kind = err.kind.clone();
        let mut message = err.message.clone();
        let mut frames_truncated = err.frames_truncated;
        let mut omitted_frames = err.omitted_frames;
        let mut causes = Vec::new();

        // Extract rich ErrorData from `err.thrown` when it is an Error object (zero JS execution!)
        if let Some(oid) = err.thrown.as_obj_id() {
            let obj = self.heap.objects[oid as usize];
            if obj.kind == ObjKind::Error {
                let ed = &self.heap.errors[obj.extra as usize];
                if kind.is_empty() && !ed.name.is_empty() {
                    kind = ed.name.to_string();
                }
                if !ed.message.is_empty() {
                    // Strip duplicated `TypeError: ` prefix if `err.message` came from `format_exception`
                    if let Some(stripped) = message
                        .strip_prefix(&*ed.name)
                        .and_then(|s| s.strip_prefix(": "))
                    {
                        message = stripped.to_owned();
                    }
                }
                if code.is_none() {
                    code = ed.code.or_else(|| Some(default_runtime_code(&kind, &message)));
                }
                if hint.is_none() {
                    hint = ed.hint.as_deref().map(str::to_owned);
                }
                if replacement.is_none() {
                    replacement = ed.suggestion_replacement.as_deref().map(str::to_owned);
                }
                if primary.is_none() {
                    primary = ed.explicit_span;
                }
                if frames.is_empty() && !ed.frames.is_empty() {
                    frames = self.resolve_raw_frames(&ed.frames);
                    frames_truncated = ed.frames_truncated;
                    omitted_frames = ed.omitted_frames;
                }
            }
            // Safely inspect `err.cause` chain (NO getters, NO Proxy traps!)
            let mut visited = FxHashSet::default();
            visited.insert(oid);
            self.collect_error_causes(oid, &mut visited, 0, &mut causes);
        }

        if kind.is_empty() {
            kind = "Error".to_owned();
        }
        if code.is_none() {
            code = Some(default_runtime_code(&kind, &message));
        }
        if primary.is_none() {
            primary = frames.first().and_then(|f| f.source_span);
        }

        let mut diag = Diagnostic::error(kind, err.phase, code, message);
        if let Some(ps) = primary {
            diag = diag.with_primary(ps, "");
        }
        for (sp, lbl) in &err.secondary_labels {
            diag = diag.with_secondary(*sp, lbl.clone());
        }
        if let Some(ref h) = hint {
            diag.hint = Some(h.clone());
        }
        if let Some(rep) = replacement {
            let msg = hint
                .clone()
                .unwrap_or_else(|| format!("Did you mean '{rep}'?"));
            diag.suggestions.push(Suggestion {
                message: msg,
                replacement: Some(rep),
                span: primary,
                applicability: Applicability::MaybeIncorrect,
            });
        }
        diag.frames = frames;
        diag.frames_truncated = frames_truncated;
        diag.omitted_frames = omitted_frames;
        diag.causes = causes;
        diag
    }

    fn collect_error_causes(
        &self,
        oid: u32,
        visited: &mut FxHashSet<u32>,
        depth: usize,
        out: &mut Vec<Diagnostic>,
    ) {
        if depth >= MAX_CAUSE_DEPTH {
            return;
        }
        let Some(cause_atom) = self.interner.lookup("cause") else {
            return;
        };
        // Own data property ONLY — never invoke getters or Proxy traps!
        if self.heap.objects[oid as usize].kind == ObjKind::Proxy
            || self.heap.accessors.contains_key(&(oid, cause_atom))
        {
            return;
        }
        let Some(cause_val) = self.heap.get_own_prop(oid, cause_atom) else {
            return;
        };
        if cause_val.is_undefined() {
            return;
        }
        if let Some(coid) = cause_val.as_obj_id() {
            if !visited.insert(coid) {
                return;
            }
            let cobj = self.heap.objects[coid as usize];
            if cobj.kind == ObjKind::Error {
                let ed = &self.heap.errors[cobj.extra as usize];
                let kind = if ed.name.is_empty() {
                    "Error".to_owned()
                } else {
                    ed.name.to_string()
                };
                let msg = ed.message.to_string();
                let code = ed.code.or_else(|| Some(default_runtime_code(&kind, &msg)));
                let frames = self.resolve_raw_frames(&ed.frames);
                let primary = ed
                    .explicit_span
                    .or_else(|| frames.first().and_then(|f| f.source_span));
                let mut cd = Diagnostic::error(kind, Phase::Runtime, code, msg);
                cd.primary = primary;
                cd.frames = frames;
                cd.frames_truncated = ed.frames_truncated;
                cd.omitted_frames = ed.omitted_frames;
                cd.hint = ed.hint.as_deref().map(str::to_owned);
                self.collect_error_causes(coid, visited, depth + 1, &mut cd.causes);
                out.push(cd);
                return;
            }
        }
        let summary = self.format_value_summary(cause_val);
        out.push(Diagnostic::error(
            "Cause",
            Phase::Runtime,
            None,
            summary.display,
        ));
    }

    /// Cold-path safe "Did you mean...?" lookup for `ReferenceError` (ZERO JS execution!).
    /// Scans top frame's `chunk.local_names` + live global slots + `globalThis` shape keys.
    #[cold]
    pub(crate) fn suggest_reference_error(&self, missing_name: &str) -> Option<(String, String)> {
        let mut candidates: Vec<&str> = Vec::with_capacity(64);

        // 1. Current function's local variable names
        if let Some(top) = self.active_frames.last() {
            if let Some(chunk) = self.program.chunks.get(top.chunk_idx as usize) {
                for &atom in &chunk.local_names {
                    let s = self.interner.resolve(atom);
                    if !s.is_empty() && !s.starts_with('\x01') {
                        candidates.push(s);
                    }
                }
            }
        }

        // 2. Live global_slots
        for (idx, &val) in self.global_slots.iter().enumerate() {
            if val != Value::EMPTY && idx < self.interner.len() {
                let s = self.interner.resolve(Atom(idx as u32));
                if !s.is_empty() && !s.starts_with('\x01') {
                    candidates.push(s);
                }
            }
        }

        // 3. `globalThis` own shape keys
        if self.global_obj != INVALID_OBJ {
            let shape = self.heap.objects[self.global_obj as usize].shape;
            for &atom in &self.heap.shapes.get(shape).prop_order {
                let s = self.interner.resolve(atom);
                if !s.is_empty() && !s.starts_with('\x01') {
                    candidates.push(s);
                }
            }
        }

        let best = find_best_match(missing_name, candidates)?;
        Some((format!("Did you mean '{best}'?"), best.to_owned()))
    }

    /// Cold-path safe diagnostic for `Op::CallThis` TypeError using compile-time `CallSiteInfo`
    /// (ZERO JS execution — never triggers Proxies or getters!).
    /// Returns `(message, hint, replacement, optional_prop_span)`.
    #[cold]
    pub(crate) fn diagnose_call_this_error(
        &self,
        chunk_idx: usize,
        op_pc: usize,
        this_val: Value,
        callee: Value,
    ) -> Option<(String, Option<String>, Option<String>, Option<SourceSpan>)> {
        let chunk = self.program.chunks.get(chunk_idx)?;
        let site = chunk.call_site_at_pc(op_pc)?;
        let prop_name = self.interner.resolve(site.prop);
        let prop_span = if chunk.source_id.is_valid() && site.prop_span.is_valid() {
            Some(SourceSpan::new(chunk.source_id, site.prop_span))
        } else {
            None
        };

        // Check whether property exists on receiver or its prototype chain (strictly read-only!)
        let mut prop_exists = false;
        let mut candidates: Vec<&str> = Vec::with_capacity(64);
        let start_oid = if let Some(oid) = this_val.as_obj_id() {
            if self.heap.objects[oid as usize].kind == ObjKind::Proxy {
                // Never inspect Proxy via traps during diagnostics!
                return Some((
                    format!("'{prop_name}' is not a function"),
                    None,
                    None,
                    prop_span,
                ));
            }
            Some(oid)
        } else if this_val.is_str() {
            Some(self.heap.string_proto)
        } else if this_val.is_number() {
            Some(self.heap.number_proto)
        } else if this_val.is_bool() {
            Some(self.heap.boolean_proto)
        } else if this_val.is_bigint() {
            Some(self.heap.bigint_proto)
        } else {
            None
        };

        if let Some(mut cur) = start_oid {
            let mut depth = 0usize;
            while cur != INVALID_OBJ && depth < 16 {
                if self.heap.objects[cur as usize].kind == ObjKind::Proxy {
                    break;
                }
                if self.heap.get_own_prop(cur, site.prop).is_some()
                    || self.heap.accessors.contains_key(&(cur, site.prop))
                {
                    prop_exists = true;
                }
                let shape = self.heap.objects[cur as usize].shape;
                for &atom in &self.heap.shapes.get(shape).prop_order {
                    let s = self.interner.resolve(atom);
                    if !s.is_empty() && !s.starts_with('\x01') {
                        candidates.push(s);
                    }
                }
                cur = self.heap.get_proto(cur);
                depth += 1;
            }
        }

        if prop_exists || !callee.is_undefined() {
            let got = self.format_value_summary(callee);
            Some((
                format!("'{prop_name}' is not a function (got {})", got.kind),
                None,
                None,
                prop_span,
            ))
        } else {
            let best = find_best_match(prop_name, candidates);
            let (hint, rep) = match best {
                Some(b) => (Some(format!("Did you mean '{b}'?")), Some(b.to_owned())),
                None => (None, None),
            };
            Some((
                format!("'{prop_name}' is not a function (property is undefined)"),
                hint,
                rep,
                prop_span,
            ))
        }
    }

    /// Safe discriminated value summary for `kodra eval --json` and `kodra repl .type`.
    /// NEVER executes JS getters, `toString()`, `valueOf()`, or Proxy traps!
    pub fn format_value_summary(&self, val: Value) -> ValueSummary {
        if val.is_undefined() || val == Value::EMPTY {
            return ValueSummary {
                kind: "undefined".to_owned(),
                display: "undefined".to_owned(),
                json_primitive: None,
            };
        }
        if val.is_null() {
            return ValueSummary {
                kind: "null".to_owned(),
                display: "null".to_owned(),
                json_primitive: Some("null".to_owned()),
            };
        }
        if let Some(b) = val.as_bool() {
            let s = if b { "true" } else { "false" };
            return ValueSummary {
                kind: "boolean".to_owned(),
                display: s.to_owned(),
                json_primitive: Some(s.to_owned()),
            };
        }
        if let Some(i) = val.as_int() {
            let s = i.to_string();
            return ValueSummary {
                kind: "number".to_owned(),
                display: s.clone(),
                json_primitive: Some(s),
            };
        }
        if let Some(f) = val.as_f64() {
            if f.is_nan() {
                return ValueSummary {
                    kind: "number".to_owned(),
                    display: "NaN".to_owned(),
                    json_primitive: None,
                };
            }
            if f.is_infinite() {
                return ValueSummary {
                    kind: "number".to_owned(),
                    display: if f.is_sign_negative() {
                        "-Infinity".to_owned()
                    } else {
                        "Infinity".to_owned()
                    },
                    json_primitive: None,
                };
            }
            if f == 0.0 && f.is_sign_negative() {
                return ValueSummary {
                    kind: "number".to_owned(),
                    display: "-0".to_owned(),
                    json_primitive: None,
                };
            }
            let s = format_js_number(f);
            return ValueSummary {
                kind: "number".to_owned(),
                display: s.clone(),
                json_primitive: Some(s),
            };
        }
        if let Some(sid) = val.as_str_id() {
            let s = self.heap.str_ref(sid);
            let mut escaped = String::with_capacity(s.len() + 2);
            write_escaped_json_str(&mut escaped, s);
            return ValueSummary {
                kind: "string".to_owned(),
                display: s.to_owned(),
                json_primitive: Some(escaped),
            };
        }
        if let Some(bid) = val.as_bigint_id() {
            let s = format!("{}n", self.heap.bigints[bid as usize].to_decimal_string());
            return ValueSummary {
                kind: "bigint".to_owned(),
                display: s,
                json_primitive: None,
            };
        }
        if let Some(sym_id) = val.as_sym_id() {
            let desc = self
                .heap
                .symbols
                .get(sym_id as usize)
                .and_then(|d| d.as_deref())
                .unwrap_or("");
            return ValueSummary {
                kind: "symbol".to_owned(),
                display: format!("Symbol({desc})"),
                json_primitive: None,
            };
        }
        if let Some(oid) = val.as_obj_id() {
            let obj = self.heap.objects[oid as usize];
            return match obj.kind {
                ObjKind::Closure => {
                    let cidx = self.heap.closures[obj.extra as usize].chunk_idx as usize;
                    let name = self
                        .program
                        .chunks
                        .get(cidx)
                        .and_then(|c| c.name)
                        .map(|a| self.interner.resolve(a))
                        .unwrap_or("anonymous");
                    ValueSummary {
                        kind: "function".to_owned(),
                        display: format!("[Function: {name}]"),
                        json_primitive: None,
                    }
                }
                ObjKind::NativeFn => {
                    let name = self
                        .interner
                        .resolve(self.heap.native_fns[obj.extra as usize].name);
                    ValueSummary {
                        kind: "function".to_owned(),
                        display: format!("[Function: {name}]"),
                        json_primitive: None,
                    }
                }
                ObjKind::BoundFn => ValueSummary {
                    kind: "function".to_owned(),
                    display: "[Function: bound]".to_owned(),
                    json_primitive: None,
                },
                ObjKind::Array => {
                    let len = self.heap.array_len_u32(obj.extra as usize);
                    ValueSummary {
                        kind: "array".to_owned(),
                        display: format!("Array({len})"),
                        json_primitive: None,
                    }
                }
                ObjKind::Map => {
                    let n = self.heap.maps[obj.extra as usize].live_count;
                    ValueSummary {
                        kind: "map".to_owned(),
                        display: format!("Map({n})"),
                        json_primitive: None,
                    }
                }
                ObjKind::Set => {
                    let n = self.heap.sets[obj.extra as usize].live_count;
                    ValueSummary {
                        kind: "set".to_owned(),
                        display: format!("Set({n})"),
                        json_primitive: None,
                    }
                }
                ObjKind::Date => ValueSummary {
                    kind: "date".to_owned(),
                    display: format!("Date({})", self.heap.dates[obj.extra as usize]),
                    json_primitive: None,
                },
                ObjKind::RegExp => {
                    let r = &self.heap.regexps[obj.extra as usize];
                    ValueSummary {
                        kind: "regexp".to_owned(),
                        display: format!("/{}/{}", r.pattern, r.flags),
                        json_primitive: None,
                    }
                }
                ObjKind::Error => {
                    let e = &self.heap.errors[obj.extra as usize];
                    let disp = if e.message.is_empty() {
                        e.name.to_string()
                    } else {
                        format!("{}: {}", e.name, e.message)
                    };
                    ValueSummary {
                        kind: "error".to_owned(),
                        display: disp,
                        json_primitive: None,
                    }
                }
                ObjKind::Promise => {
                    let state = self.heap.promises[obj.extra as usize].state;
                    ValueSummary {
                        kind: "promise".to_owned(),
                        display: format!("Promise<{state:?}>"),
                        json_primitive: None,
                    }
                }
                ObjKind::TypedArray => {
                    let ta = &self.heap.typed_arrays[obj.extra as usize];
                    ValueSummary {
                        kind: "typed_array".to_owned(),
                        display: format!("{:?}", ta.kind),
                        json_primitive: None,
                    }
                }
                ObjKind::ArrayBuffer => ValueSummary {
                    kind: "array_buffer".to_owned(),
                    display: format!(
                        "ArrayBuffer({})",
                        self.heap.array_buffers[obj.extra as usize].data.len()
                    ),
                    json_primitive: None,
                },
                ObjKind::DataView => ValueSummary {
                    kind: "data_view".to_owned(),
                    display: "DataView".to_owned(),
                    json_primitive: None,
                },
                ObjKind::Proxy => ValueSummary {
                    kind: "proxy".to_owned(),
                    display: "[Proxy]".to_owned(),
                    json_primitive: None,
                },
                ObjKind::ModuleNamespace => ValueSummary {
                    kind: "module_namespace".to_owned(),
                    display: "[Module]".to_owned(),
                    json_primitive: None,
                },
                ObjKind::Generator => ValueSummary {
                    kind: "generator".to_owned(),
                    display: "[Generator]".to_owned(),
                    json_primitive: None,
                },
                _ => {
                    let shape = self.heap.shapes.get(obj.shape);
                    let keys: Vec<&str> = shape
                        .prop_order
                        .iter()
                        .take(5)
                        .map(|&a| self.interner.resolve(a))
                        .filter(|k| !k.starts_with('\x01'))
                        .collect();
                    let disp = if keys.is_empty() {
                        "{}".to_owned()
                    } else if shape.prop_order.len() > 5 {
                        format!("{{ {}, ... }}", keys.join(", "))
                    } else {
                        format!("{{ {} }}", keys.join(", "))
                    };
                    ValueSummary {
                        kind: "object".to_owned(),
                        display: disp,
                        json_primitive: None,
                    }
                }
            };
        }

        ValueSummary {
            kind: "unknown".to_owned(),
            display: String::new(),
            json_primitive: None,
        }
    }

    /// Snapshot runtime, JIT, heap, and GC observability metrics (cold path — zero hot overhead).
    pub fn stats_snapshot(&self) -> VmStats {
        let live_objects = self
            .heap
            .objects
            .iter()
            .filter(|o| (o.flags & FLAG_GC_FREE) == 0)
            .count();
        let live_strings = self
            .heap
            .strings
            .len()
            .saturating_sub(self.heap.free_strings.len());
        let bytecode_bytes: usize = self
            .program
            .chunks
            .iter()
            .map(|c| c.code.len() * std::mem::size_of::<Instr>())
            .sum();
        let span_table_bytes: usize = self
            .program
            .chunks
            .iter()
            .map(|c| c.span_table_bytes())
            .sum();

        VmStats {
            jit: self.jit_stats,
            gc: GcSummary {
                collections: self.heap.total_gc_runs as u64,
                total_pause_us: self.gc_total_pause_us,
                max_pause_us: self.gc_max_pause_us,
                reclaimed_objects: self.heap.total_freed_objects as u64,
                reclaimed_strings: self.heap.total_freed_strings as u64,
                live_objects,
                live_strings,
                allocated_object_slots: self.heap.objects.len(),
            },
            runtime: RuntimeSummary {
                chunks_total: self.program.chunks.len(),
                bytecode_bytes,
                span_table_bytes,
                shapes_count: self.heap.shapes.shapes.len(),
                sources_count: self.sources.len(),
                source_bytes_retained: self.sources.total_source_bytes(),
                modules_loaded: self.module_state.records.len(),
                microtasks_drained: self.microtasks_drained,
            },
        }
    }

    /// Record a JIT trace event into the bounded `jit_trace` ring buffer (and optionally stderr).
    #[cold]
    pub fn record_jit_trace(&mut self, event: JitTraceEvent) {
        if self.trace_jit_stderr {
            eprintln!("{}", event.format_line());
        }
        if self.trace_jit {
            self.jit_trace.push(event);
        }
    }

    /// Helper to build a `JitTraceEvent` for `chunk_idx` with resolved file/line metadata.
    #[cold]
    pub fn make_jit_trace_event(
        &self,
        chunk_idx: usize,
        compile_us: u64,
        outcome: kodra_diag::JitTraceOutcome,
    ) -> JitTraceEvent {
        let (name, file, line, hot_count) = if let Some(ch) = self.program.chunks.get(chunk_idx) {
            let name = ch
                .name
                .map(|a| self.interner.resolve(a).to_owned())
                .unwrap_or_else(|| format!("<chunk#{chunk_idx}>"));
            let (file, line) = if ch.source_id.is_valid() {
                if let Some(sf) = self.sources.get(ch.source_id) {
                    let line = if ch.span.is_valid() {
                        Some(sf.line_col_exec(ch.span.start).line)
                    } else {
                        None
                    };
                    (Some(sf.name.clone()), line)
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            };
            (name, file, line, ch.hot_count)
        } else {
            (format!("<chunk#{chunk_idx}>"), None, None, 0)
        };

        JitTraceEvent {
            chunk_idx: chunk_idx as u32,
            name,
            file,
            line,
            hot_count,
            compile_us,
            outcome,
        }
    }

    /// Route console output cleanly across `output_lines` (legacy/back-compat), `stderr_lines`
    /// (`separate_stderr = true`), and chronological bounded `output_events` (`record_output_events`).
    pub fn record_console_output(&mut self, stream: OutputStream, line: String) {
        let mut within_budget = true;
        if self.record_output_events {
            let added = line.len() + 1;
            if !self.output_truncated
                && self.output_bytes_recorded.saturating_add(added) <= self.max_output_bytes
            {
                self.output_bytes_recorded += added;
                self.output_events.push(OutputEvent {
                    stream,
                    text: line.clone(),
                });
            } else {
                self.output_truncated = true;
                within_budget = false;
            }
        }
        if self.capture_output {
            if within_budget {
                if self.separate_stderr && stream == OutputStream::Stderr {
                    self.stderr_lines.push(line);
                } else {
                    self.output_lines.push(line);
                }
            }
        } else if self.separate_stderr && stream == OutputStream::Stderr {
            eprintln!("{line}");
        } else {
            println!("{line}");
        }
    }
}

pub(crate) fn default_runtime_code(kind: &str, message: &str) -> &'static str {
    match kind {
        "ReferenceError" => codes::E3001_REFERENCE_ERROR,
        "TypeError" => codes::E3002_TYPE_ERROR,
        "RangeError" => {
            if message.contains("Maximum call stack") {
                codes::E3008_STACK_OVERFLOW
            } else {
                codes::E3003_RANGE_ERROR
            }
        }
        "SyntaxError" => codes::E3004_SYNTAX_ERROR,
        "URIError" => codes::E3005_URI_ERROR,
        "EvalError" => codes::E3006_EVAL_ERROR,
        _ => codes::E3007_UNCAUGHT_ERROR,
    }
}

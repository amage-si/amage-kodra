//! Zero-dependency RFC 8259 JSON writer and stable v1 schema serializers.

use crate::{
    Diagnostic, JitStats, JitTraceEvent, JitTraceOutcome, OutputEvent, OutputStream, SourceTable,
    StackFrame, TraceBuffer, ValueSummary, VmStats,
};
use std::fmt::Write;

/// Stable machine-readable JSON envelope schema version for agents.
pub const SCHEMA_VERSION: u32 = 1;

/// Lightweight, allocation-minimal, guaranteed RFC 8259 compliant JSON writer.
///
/// Exported publicly so `kodra-cli` and `kodra-diag` share the exact same escaping and
/// framing logic with zero external crate dependencies.
#[derive(Debug, Default)]
pub struct JsonWriter {
    buf: String,
    needs_comma: Vec<bool>,
}

impl JsonWriter {
    pub fn new() -> Self {
        Self {
            buf: String::with_capacity(256),
            needs_comma: Vec::with_capacity(16),
        }
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self {
            buf: String::with_capacity(cap),
            needs_comma: Vec::with_capacity(16),
        }
    }

    pub fn finish(self) -> String {
        self.buf
    }

    pub fn as_str(&self) -> &str {
        &self.buf
    }

    #[inline]
    fn before_elem(&mut self) {
        if let Some(last) = self.needs_comma.last_mut() {
            if *last {
                self.buf.push(',');
            } else {
                *last = true;
            }
        }
    }

    pub fn begin_obj(&mut self) {
        self.before_elem();
        self.buf.push('{');
        self.needs_comma.push(false);
    }

    pub fn end_obj(&mut self) {
        self.needs_comma.pop();
        self.buf.push('}');
    }

    pub fn begin_arr(&mut self) {
        self.before_elem();
        self.buf.push('[');
        self.needs_comma.push(false);
    }

    pub fn end_arr(&mut self) {
        self.needs_comma.pop();
        self.buf.push(']');
    }

    /// Write an object key followed by `:`. The next `*_val`/`begin_*` call writes its value.
    pub fn key(&mut self, k: &str) {
        self.before_elem();
        write_escaped_json_str(&mut self.buf, k);
        self.buf.push(':');
        // Value right after key must NOT prepend another comma
        if let Some(last) = self.needs_comma.last_mut() {
            *last = false;
        }
    }

    /// Helper: finish writing a value in an object (marks parent object as needing comma next).
    #[inline]
    fn after_key_val(&mut self) {
        if let Some(last) = self.needs_comma.last_mut() {
            *last = true;
        }
    }

    pub fn key_str(&mut self, k: &str, v: &str) {
        self.key(k);
        write_escaped_json_str(&mut self.buf, v);
        self.after_key_val();
    }

    pub fn key_opt_str(&mut self, k: &str, v: Option<&str>) {
        self.key(k);
        match v {
            Some(s) => write_escaped_json_str(&mut self.buf, s),
            None => self.buf.push_str("null"),
        }
        self.after_key_val();
    }

    pub fn key_bool(&mut self, k: &str, v: bool) {
        self.key(k);
        self.buf.push_str(if v { "true" } else { "false" });
        self.after_key_val();
    }

    pub fn key_u64(&mut self, k: &str, v: u64) {
        self.key(k);
        let _ = write!(self.buf, "{v}");
        self.after_key_val();
    }

    pub fn key_u32(&mut self, k: &str, v: u32) {
        self.key_u64(k, v as u64);
    }

    pub fn key_usize(&mut self, k: &str, v: usize) {
        self.key_u64(k, v as u64);
    }

    pub fn key_i64(&mut self, k: &str, v: i64) {
        self.key(k);
        let _ = write!(self.buf, "{v}");
        self.after_key_val();
    }

    pub fn key_f64(&mut self, k: &str, v: f64) {
        self.key(k);
        if v.is_finite() {
            let _ = write!(self.buf, "{v}");
        } else {
            self.buf.push_str("null");
        }
        self.after_key_val();
    }

    pub fn key_null(&mut self, k: &str) {
        self.key(k);
        self.buf.push_str("null");
        self.after_key_val();
    }

    pub fn key_opt_u32(&mut self, k: &str, v: Option<u32>) {
        match v {
            Some(n) => self.key_u32(k, n),
            None => self.key_null(k),
        }
    }

    pub fn key_obj<F: FnOnce(&mut Self)>(&mut self, k: &str, f: F) {
        self.key(k);
        self.buf.push('{');
        self.needs_comma.push(false);
        f(self);
        self.needs_comma.pop();
        self.buf.push('}');
        self.after_key_val();
    }

    pub fn key_arr<F: FnOnce(&mut Self)>(&mut self, k: &str, f: F) {
        self.key(k);
        self.buf.push('[');
        self.needs_comma.push(false);
        f(self);
        self.needs_comma.pop();
        self.buf.push(']');
        self.after_key_val();
    }

    pub fn str_val(&mut self, v: &str) {
        self.before_elem();
        write_escaped_json_str(&mut self.buf, v);
    }

    pub fn u64_val(&mut self, v: u64) {
        self.before_elem();
        let _ = write!(self.buf, "{v}");
    }

    pub fn i64_val(&mut self, v: i64) {
        self.before_elem();
        let _ = write!(self.buf, "{v}");
    }

    pub fn bool_val(&mut self, v: bool) {
        self.before_elem();
        self.buf.push_str(if v { "true" } else { "false" });
    }

    pub fn null_val(&mut self) {
        self.before_elem();
        self.buf.push_str("null");
    }

    /// Write an already-validated raw JSON fragment as an array element or value.
    pub fn raw_val(&mut self, raw_json: &str) {
        self.before_elem();
        self.buf.push_str(raw_json);
    }

    pub fn key_raw(&mut self, k: &str, raw_json: &str) {
        self.key(k);
        self.buf.push_str(raw_json);
        self.after_key_val();
    }
}

/// Write an RFC 8259 escaped JSON string (including surrounding quotes).
pub fn write_escaped_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Serialize a `Diagnostic` into a `JsonWriter` (schema v1).
pub fn write_diagnostic_json(w: &mut JsonWriter, diag: &Diagnostic, sources: &SourceTable) {
    w.begin_obj();
    w.key_opt_str("code", diag.code);
    w.key_str("kind", &diag.kind);
    w.key_str("phase", diag.phase.as_str());
    w.key_str("severity", diag.severity.as_str());
    w.key_str("message", &diag.message);

    // Primary location
    let primary_loc = diag
        .primary
        .or_else(|| diag.frames.first().and_then(|f| f.source_span))
        .and_then(|sp| sources.resolve_location(sp));
    if let Some(loc) = primary_loc {
        w.key_obj("primary", |w| {
            w.key_str("file", &loc.file);
            w.key_u32("start_byte", loc.orig_span.start);
            w.key_u32("end_byte", loc.orig_span.end);
            w.key_u32("line", loc.start.line);
            w.key_u32("column", loc.start.col);
            w.key_u32("end_line", loc.end.line);
            w.key_u32("end_column", loc.end.col);
            if let Some(sf) = sources.get(loc.source_id) {
                if let Some(snippet) = sf.line_text(loc.start.line) {
                    w.key_str("snippet", snippet);
                }
            }
        });
    } else {
        w.key_null("primary");
    }

    // Secondary labels
    w.key_arr("labels", |w| {
        for lbl in &diag.labels {
            if let Some(loc) = sources.resolve_location(lbl.span) {
                w.begin_obj();
                w.key_bool("primary", lbl.is_primary);
                w.key_str("message", &lbl.message);
                w.key_str("file", &loc.file);
                w.key_u32("start_byte", loc.orig_span.start);
                w.key_u32("end_byte", loc.orig_span.end);
                w.key_u32("line", loc.start.line);
                w.key_u32("column", loc.start.col);
                w.end_obj();
            }
        }
    });

    w.key_opt_str("hint", diag.hint.as_deref());

    // Machine-applicable / maybe suggestions for coding agents
    w.key_arr("suggestions", |w| {
        for s in &diag.suggestions {
            w.begin_obj();
            w.key_str("message", &s.message);
            w.key_opt_str("replacement", s.replacement.as_deref());
            w.key_str("applicability", s.applicability.as_str());
            if let Some(loc) = s.span.and_then(|sp| sources.resolve_location(sp)) {
                w.key_obj("span", |w| {
                    w.key_str("file", &loc.file);
                    w.key_u32("start_byte", loc.orig_span.start);
                    w.key_u32("end_byte", loc.orig_span.end);
                    w.key_u32("line", loc.start.line);
                    w.key_u32("column", loc.start.col);
                });
            } else {
                w.key_null("span");
            }
            w.end_obj();
        }
    });

    // Stack frames
    w.key_arr("frames", |w| {
        for frame in &diag.frames {
            write_stack_frame_json(w, frame);
        }
    });
    w.key_bool("frames_truncated", diag.frames_truncated);
    w.key_u32("omitted_frames", diag.omitted_frames);

    // Cause chain
    w.key_arr("causes", |w| {
        for c in &diag.causes {
            write_diagnostic_json(w, c, sources);
        }
    });
    w.end_obj();
}

pub fn write_stack_frame_json(w: &mut JsonWriter, frame: &StackFrame) {
    w.begin_obj();
    w.key_str("function", &frame.function_name);
    w.key_opt_str("file", frame.file.as_deref());
    w.key_opt_u32("line", frame.line);
    w.key_opt_u32("column", frame.col);
    w.key_str("tier", frame.tier.as_str());
    w.key_str("precision", frame.precision.as_str());
    w.key_bool("is_constructor", frame.is_constructor);
    w.key_bool("is_async", frame.is_async);
    w.key_bool("is_module", frame.is_module);
    w.end_obj();
}

pub fn diagnostic_to_json(diag: &Diagnostic, sources: &SourceTable) -> String {
    let mut w = JsonWriter::new();
    write_diagnostic_json(&mut w, diag, sources);
    w.finish()
}

pub fn write_value_summary_json(w: &mut JsonWriter, val: &ValueSummary) {
    w.begin_obj();
    w.key_str("type", &val.kind);
    w.key_str("display", &val.display);
    if let Some(ref preview) = val.json_primitive {
        w.key_raw("value", preview);
    }
    w.end_obj();
}

pub fn write_output_events_json(w: &mut JsonWriter, events: &[OutputEvent]) {
    w.begin_arr();
    for ev in events {
        w.begin_obj();
        w.key_str(
            "stream",
            match ev.stream {
                OutputStream::Stdout => "stdout",
                OutputStream::Stderr => "stderr",
            },
        );
        w.key_str("text", &ev.text);
        w.end_obj();
    }
    w.end_arr();
}

pub fn write_jit_stats_json(w: &mut JsonWriter, jit: &JitStats) {
    w.begin_obj();
    w.key_u64("compile_attempts", jit.compile_attempts);
    w.key_u64("compiled_chunks", jit.compiled_chunks);
    w.key_u64("rejected_chunks", jit.rejected_chunks);
    w.key_u64("compilation_failures", jit.compilation_failures);
    w.key_u64("pure_i32_chunks", jit.pure_i32_chunks);
    w.key_u64("spec_loop_chunks", jit.spec_loop_chunks);
    w.key_u64("boxed_opt_chunks", jit.boxed_opt_chunks);
    w.key_u64("boxed_fast_chunks", jit.boxed_fast_chunks);
    w.key_u64("baseline_chunks", jit.baseline_chunks);
    w.key_u64("recompiled_chunks", jit.recompiled_chunks);
    w.key_u64("jit_entry_calls", jit.jit_entry_calls);
    w.key_u64("jit_deopts", jit.jit_deopts);
    w.key_u64("compile_time_us", jit.compile_time_us);
    w.end_obj();
}

pub fn write_vm_stats_json(w: &mut JsonWriter, stats: &VmStats) {
    w.begin_obj();
    w.key("jit");
    write_jit_stats_json(w, &stats.jit);
    w.key_obj("gc", |w| {
        w.key_u64("collections", stats.gc.collections);
        w.key_u64("total_pause_us", stats.gc.total_pause_us);
        w.key_u64("max_pause_us", stats.gc.max_pause_us);
        w.key_u64("reclaimed_objects", stats.gc.reclaimed_objects);
        w.key_u64("reclaimed_strings", stats.gc.reclaimed_strings);
        w.key_usize("live_objects", stats.gc.live_objects);
        w.key_usize("live_strings", stats.gc.live_strings);
        w.key_usize("allocated_object_slots", stats.gc.allocated_object_slots);
    });
    w.key_obj("runtime", |w| {
        w.key_usize("chunks_total", stats.runtime.chunks_total);
        w.key_usize("bytecode_bytes", stats.runtime.bytecode_bytes);
        w.key_usize("span_table_bytes", stats.runtime.span_table_bytes);
        w.key_usize("shapes_count", stats.runtime.shapes_count);
        w.key_usize("sources_count", stats.runtime.sources_count);
        w.key_usize("source_bytes_retained", stats.runtime.source_bytes_retained);
        w.key_usize("modules_loaded", stats.runtime.modules_loaded);
        w.key_u64("microtasks_drained", stats.runtime.microtasks_drained);
    });
    w.end_obj();
}

pub fn write_jit_trace_json(w: &mut JsonWriter, trace: &TraceBuffer) {
    w.begin_obj();
    w.key_u64("dropped", trace.dropped);
    w.key_arr("events", |w| {
        for ev in &trace.events {
            write_jit_trace_event_json(w, ev);
        }
    });
    w.end_obj();
}

pub fn write_jit_trace_event_json(w: &mut JsonWriter, ev: &JitTraceEvent) {
    w.begin_obj();
    w.key_u32("chunk_idx", ev.chunk_idx);
    w.key_str("name", &ev.name);
    w.key_opt_str("file", ev.file.as_deref());
    w.key_opt_u32("line", ev.line);
    w.key_u32("hot_count", ev.hot_count);
    w.key_u64("compile_us", ev.compile_us);
    match &ev.outcome {
        JitTraceOutcome::Compiled(tier) => {
            w.key_str("event", "compiled");
            w.key_str("tier", tier.as_str());
        }
        JitTraceOutcome::Ineligible(reason) => {
            w.key_str("event", "ineligible");
            w.key_str("reason", reason);
        }
        JitTraceOutcome::Failed(reason) => {
            w.key_str("event", "failed");
            w.key_str("reason", reason);
        }
        JitTraceOutcome::Deopt(reason) => {
            w.key_str("event", "deopt");
            w.key_str("reason", reason);
        }
    }
    w.end_obj();
}

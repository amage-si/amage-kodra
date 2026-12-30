//! Zero-dependency diagnostics, source registry, offset remapping, human rendering,
//! structured JSON serialization, and observability types for `amage-kodra`.

pub mod codes;
pub mod json;
pub mod render;
pub mod suggest;

pub use kodra_ast::{SourceId, Span};
pub use render::{render_diagnostic, RenderOptions};

use std::collections::VecDeque;
use std::sync::{Arc, OnceLock};

/// A byte span anchored to a specific `SourceId` (enables cross-file diagnostic labels).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct SourceSpan {
    pub source_id: SourceId,
    pub span: Span,
}

impl SourceSpan {
    pub const NONE: Self = Self {
        source_id: SourceId::NONE,
        span: Span::NONE,
    };

    #[inline]
    pub const fn new(source_id: SourceId, span: Span) -> Self {
        Self { source_id, span }
    }

    #[inline]
    pub const fn is_valid(self) -> bool {
        self.source_id.is_valid() && self.span.is_valid()
    }
}

/// 1-indexed line and 1-indexed column (UTF-16 code units, matching V8/LSP/editors).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LineCol {
    pub line: u32,
    pub col: u32,
}

/// Mapping rule for a segment inside an `OffsetMap`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OffsetMapping {
    /// Copied 1:1 from original source starting at `orig_start`:
    /// `orig_offset = orig_start + (exec_offset - exec_start)`.
    Linear { orig_start: u32 },
    /// Synthetically generated code (e.g., lowered `enum` wrapper or `this.x = x;`),
    /// pinned to `anchor` in the original source.
    Generated { anchor: Span },
}

/// A half-open segment `[exec_start, next.exec_start)` in transformed executable JS mapped
/// back into the original source (e.g. `.ts`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OffsetSegment {
    pub exec_start: u32,
    pub mapping: OffsetMapping,
}

/// Compact sorted offset table mapping byte offsets in transformed JS back to original source.
///
/// Invariants:
/// - `entries` are sorted strictly ascending by `exec_start`.
/// - When `None` on a `SourceFile`, executable bytes map 1:1 identically to original bytes
///   (zero overhead for `.js`/`.mjs` and erasable-only `.ts`!).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OffsetMap {
    pub entries: Vec<OffsetSegment>,
}

impl OffsetMap {
    pub fn new(entries: Vec<OffsetSegment>) -> Self {
        Self { entries }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Map a single byte offset from executable JS back to the original source.
    /// When `is_end` is true, generated segments map to `anchor.end` instead of `anchor.start`.
    pub fn map_offset(&self, exec_offset: u32, is_end: bool) -> u32 {
        if self.entries.is_empty() {
            return exec_offset;
        }
        let idx = self.entries.partition_point(|seg| seg.exec_start <= exec_offset);
        if idx == 0 {
            return exec_offset;
        }
        let seg = self.entries[idx - 1];
        match seg.mapping {
            OffsetMapping::Linear { orig_start } => {
                let delta = exec_offset.saturating_sub(seg.exec_start);
                orig_start.saturating_add(delta)
            }
            OffsetMapping::Generated { anchor } => {
                if anchor.is_none() {
                    exec_offset
                } else if is_end {
                    anchor.end
                } else {
                    anchor.start
                }
            }
        }
    }

    /// Map a half-open span `[start, end)` from executable JS back to the original source.
    pub fn map_span(&self, span: Span) -> Span {
        if self.entries.is_empty() || span.is_none() {
            return span;
        }
        let start = self.map_offset(span.start, false);
        let end = if span.end <= span.start {
            // Point span inside a generated segment anchors to the whole generated anchor span
            let idx = self.entries.partition_point(|seg| seg.exec_start <= span.start);
            if idx > 0 {
                if let OffsetMapping::Generated { anchor } = self.entries[idx - 1].mapping {
                    if anchor.is_valid() {
                        return anchor;
                    }
                }
            }
            start
        } else {
            // Map end using `span.end - 1` segment lookup so trailing boundary stays in same segment
            let end_probe = span.end.saturating_sub(1);
            let idx = self.entries.partition_point(|seg| seg.exec_start <= end_probe);
            if idx == 0 {
                span.end
            } else {
                let seg = self.entries[idx - 1];
                match seg.mapping {
                    OffsetMapping::Linear { orig_start } => {
                        let delta = span.end.saturating_sub(seg.exec_start);
                        orig_start.saturating_add(delta)
                    }
                    OffsetMapping::Generated { anchor } => {
                        if anchor.is_valid() {
                            anchor.end
                        } else {
                            start
                        }
                    }
                }
            }
        };
        if end < start {
            Span::new(start, start)
        } else {
            Span::new(start, end)
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SourceKind {
    #[default]
    Js,
    Mjs,
    Ts,
    Mts,
    Eval,
    Repl,
    Synthetic,
}

/// Registered original source file with lazy (`OnceLock`) line-start indexing.
///
/// Registering a source does NOT scan newlines — line indexing runs on-demand only if an error,
/// stack trace, or annotated disassembly actually queries line/column coordinates.
#[derive(Debug)]
pub struct SourceFile {
    pub id: SourceId,
    pub name: String,
    pub source: Arc<str>,
    pub kind: SourceKind,
    pub offset_map: Option<OffsetMap>,
    line_starts: OnceLock<Vec<u32>>,
}

impl SourceFile {
    pub fn new(
        id: SourceId,
        name: String,
        source: impl Into<Arc<str>>,
        kind: SourceKind,
        offset_map: Option<OffsetMap>,
    ) -> Self {
        Self {
            id,
            name,
            source: source.into(),
            kind,
            offset_map,
            line_starts: OnceLock::new(),
        }
    }

    /// Compute or return cached byte offsets of each line start, matching ECMAScript
    /// line terminators (`\n`, `\r\n`, `\r`, U+2028, U+2029) and skipping an initial UTF-8 BOM.
    pub fn line_starts(&self) -> &[u32] {
        self.line_starts.get_or_init(|| compute_line_starts(&self.source))
    }

    pub fn line_count(&self) -> usize {
        self.line_starts().len()
    }

    pub fn line_start_byte(&self, line_1_indexed: u32) -> Option<u32> {
        let idx = line_1_indexed.checked_sub(1)? as usize;
        self.line_starts().get(idx).copied()
    }

    /// Map a span from executable JS into this original source file.
    pub fn map_exec_span(&self, exec_span: Span) -> Span {
        let mapped = match &self.offset_map {
            Some(map) => map.map_span(exec_span),
            None => exec_span,
        };
        if mapped.is_none() {
            return mapped;
        }
        let max = self.source.len() as u32;
        let s = mapped.start.min(max);
        let e = mapped.end.clamp(s, max);
        Span::new(s, e)
    }

    /// Convert a byte offset in the **original** source into 1-indexed `LineCol` (UTF-16 column).
    pub fn line_col_orig(&self, byte_offset: u32) -> LineCol {
        let starts = self.line_starts();
        let max_len = self.source.len();
        let mut clamped = (byte_offset as usize).min(max_len);
        while clamped > 0 && !self.source.is_char_boundary(clamped) {
            clamped -= 1;
        }
        let line_idx = starts
            .partition_point(|&s| (s as usize) <= clamped)
            .saturating_sub(1);
        let line_start = starts[line_idx] as usize;
        let slice = &self.source[line_start..clamped];
        let col_offset = if slice.is_ascii() {
            slice.len()
        } else {
            slice.encode_utf16().count()
        };
        LineCol {
            line: (line_idx + 1) as u32,
            col: (col_offset + 1) as u32,
        }
    }

    /// Convert a byte offset from executable JS (applying `offset_map` if present) to 1-indexed `LineCol`.
    pub fn line_col_exec(&self, exec_offset: u32) -> LineCol {
        let orig = match &self.offset_map {
            Some(map) => map.map_offset(exec_offset, false),
            None => exec_offset,
        };
        self.line_col_orig(orig)
    }

    /// Return the text of 1-indexed line `line_no` without trailing line terminator.
    pub fn line_text(&self, line_no: u32) -> Option<&str> {
        let starts = self.line_starts();
        let idx = line_no.checked_sub(1)? as usize;
        let start = *starts.get(idx)? as usize;
        let raw_end = starts
            .get(idx + 1)
            .map(|&s| s as usize)
            .unwrap_or(self.source.len());
        let mut slice = &self.source[start..raw_end];
        if let Some(stripped) = slice.strip_suffix("\r\n") {
            slice = stripped;
        } else if let Some(stripped) = slice
            .strip_suffix('\n')
            .or_else(|| slice.strip_suffix('\r'))
            .or_else(|| slice.strip_suffix('\u{2028}'))
            .or_else(|| slice.strip_suffix('\u{2029}'))
        {
            slice = stripped;
        }
        Some(slice)
    }
}

fn compute_line_starts(src: &str) -> Vec<u32> {
    let bytes = src.as_bytes();
    let first = if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
        3u32
    } else {
        0u32
    };
    let mut starts = vec![first];
    let mut i = first as usize;
    let len = bytes.len();
    while i < len {
        match bytes[i] {
            b'\n' => {
                i += 1;
                starts.push(i as u32);
            }
            b'\r' => {
                if i + 1 < len && bytes[i + 1] == b'\n' {
                    i += 2;
                } else {
                    i += 1;
                }
                starts.push(i as u32);
            }
            // UTF-8 encoding of U+2028 (E2 80 A8) and U+2029 (E2 80 A9)
            0xE2 if i + 2 < len && bytes[i + 1] == 0x80 && (bytes[i + 2] == 0xA8 || bytes[i + 2] == 0xA9) => {
                i += 3;
                starts.push(i as u32);
            }
            _ => {
                i += 1;
            }
        }
    }
    starts
}

/// Resolved file + line/col location derived from a `SourceSpan`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedLocation {
    pub source_id: SourceId,
    pub file: String,
    pub orig_span: Span,
    pub start: LineCol,
    pub end: LineCol,
}

/// Per-VM or per-command source registry mapping `SourceId -> SourceFile`.
#[derive(Debug, Default)]
pub struct SourceTable {
    files: Vec<Arc<SourceFile>>,
    total_bytes: usize,
}

impl SourceTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(
        &mut self,
        name: impl Into<String>,
        source: impl AsRef<str>,
        kind: SourceKind,
        offset_map: Option<OffsetMap>,
    ) -> SourceId {
        let src: Arc<str> = Arc::from(source.as_ref());
        self.register_arc(name, src, kind, offset_map)
    }

    /// Zero-copy source registration backed by an already-shared `Arc<str>`.
    pub fn register_arc(
        &mut self,
        name: impl Into<String>,
        source: Arc<str>,
        kind: SourceKind,
        offset_map: Option<OffsetMap>,
    ) -> SourceId {
        let id = SourceId(self.files.len() as u32);
        self.total_bytes += source.len();
        self.files
            .push(Arc::new(SourceFile::new(id, name.into(), source, kind, offset_map)));
        id
    }

    /// Register a pre-built `Arc<SourceFile>` (shares `name`, `source`, `offset_map`, and lazy
    /// `line_starts` across VMs with zero string copy).
    pub fn register_shared(&mut self, file: Arc<SourceFile>) -> SourceId {
        let id = SourceId(self.files.len() as u32);
        self.total_bytes += file.source.len();
        if file.id == id {
            self.files.push(file);
        } else {
            self.files.push(Arc::new(SourceFile::new(
                id,
                file.name.clone(),
                Arc::clone(&file.source),
                file.kind,
                file.offset_map.clone(),
            )));
        }
        id
    }

    #[inline]
    pub fn get(&self, id: SourceId) -> Option<&SourceFile> {
        if id.is_none() {
            return None;
        }
        self.files.get(id.0 as usize).map(Arc::as_ref)
    }

    #[inline]
    pub fn get_arc(&self, id: SourceId) -> Option<Arc<SourceFile>> {
        if id.is_none() {
            return None;
        }
        self.files.get(id.0 as usize).map(Arc::clone)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.files.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.files.is_empty()
    }

    #[inline]
    pub fn total_source_bytes(&self) -> usize {
        self.total_bytes
    }

    /// Resolve an executable-space `SourceSpan` into its original file, span, and 1-indexed line/col.
    pub fn resolve_location(&self, source_span: SourceSpan) -> Option<ResolvedLocation> {
        if !source_span.is_valid() {
            return None;
        }
        let sf = self.get(source_span.source_id)?;
        let orig_span = sf.map_exec_span(source_span.span);
        let start = sf.line_col_orig(orig_span.start);
        let end = sf.line_col_orig(orig_span.end);
        Some(ResolvedLocation {
            source_id: source_span.source_id,
            file: sf.name.clone(),
            orig_span,
            start,
            end,
        })
    }

    /// Resolve a span that is ALREADY in original-source coordinates (e.g., from `kodra-ts` errors).
    pub fn resolve_original_location(&self, source_span: SourceSpan) -> Option<ResolvedLocation> {
        if !source_span.is_valid() {
            return None;
        }
        let sf = self.get(source_span.source_id)?;
        let max = sf.source.len() as u32;
        let s = source_span.span.start.min(max);
        let e = source_span.span.end.clamp(s, max);
        let orig_span = Span::new(s, e);
        let start = sf.line_col_orig(s);
        let end = sf.line_col_orig(e);
        Some(ResolvedLocation {
            source_id: source_span.source_id,
            file: sf.name.clone(),
            orig_span,
            start,
            end,
        })
    }
}

// ---------- Diagnostic Model ----------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Severity {
    Error,
    Warning,
    Note,
}

impl Severity {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Error => "error",
            Self::Warning => "warning",
            Self::Note => "note",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Lexer,
    Parser,
    TypeScript,
    Compile,
    Module,
    Runtime,
    Cli,
    TestRunner,
    Wasm,
}

impl Phase {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Lexer => "lexer",
            Self::Parser => "parser",
            Self::TypeScript => "typescript",
            Self::Compile => "compile",
            Self::Module => "module",
            Self::Runtime => "runtime",
            Self::Cli => "cli",
            Self::TestRunner => "test_runner",
            Self::Wasm => "wasm",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Applicability {
    MachineApplicable,
    MaybeIncorrect,
    Unspecified,
}

impl Applicability {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MachineApplicable => "machine_applicable",
            Self::MaybeIncorrect => "maybe",
            Self::Unspecified => "unspecified",
        }
    }
}

/// Structured fix/suggestion consumable by both humans and coding agents without regex parsing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Suggestion {
    pub message: String,
    pub replacement: Option<String>,
    pub span: Option<SourceSpan>,
    pub applicability: Applicability,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Label {
    pub span: SourceSpan,
    pub message: String,
    pub is_primary: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameTier {
    Interpreter,
    Jit,
    Native,
}

impl FrameTier {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Interpreter => "interpreter",
            Self::Jit => "jit",
            Self::Native => "native",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FramePrecision {
    Exact,
    Partial,
}

impl FramePrecision {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Partial => "partial",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StackFrame {
    pub function_name: String,
    pub file: Option<String>,
    pub line: Option<u32>,
    pub col: Option<u32>,
    pub source_span: Option<SourceSpan>,
    pub tier: FrameTier,
    pub precision: FramePrecision,
    pub is_constructor: bool,
    pub is_async: bool,
    pub is_module: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diagnostic {
    pub severity: Severity,
    pub kind: String,
    pub phase: Phase,
    pub code: Option<&'static str>,
    pub message: String,
    pub primary: Option<SourceSpan>,
    pub labels: Vec<Label>,
    pub hint: Option<String>,
    pub suggestions: Vec<Suggestion>,
    pub frames: Vec<StackFrame>,
    pub frames_truncated: bool,
    pub omitted_frames: u32,
    pub causes: Vec<Diagnostic>,
}

impl Diagnostic {
    pub fn error(
        kind: impl Into<String>,
        phase: Phase,
        code: Option<&'static str>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            severity: Severity::Error,
            kind: kind.into(),
            phase,
            code,
            message: message.into(),
            primary: None,
            labels: Vec::new(),
            hint: None,
            suggestions: Vec::new(),
            frames: Vec::new(),
            frames_truncated: false,
            omitted_frames: 0,
            causes: Vec::new(),
        }
    }

    pub fn warning(
        kind: impl Into<String>,
        phase: Phase,
        code: Option<&'static str>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            severity: Severity::Warning,
            kind: kind.into(),
            phase,
            code,
            message: message.into(),
            primary: None,
            labels: Vec::new(),
            hint: None,
            suggestions: Vec::new(),
            frames: Vec::new(),
            frames_truncated: false,
            omitted_frames: 0,
            causes: Vec::new(),
        }
    }

    pub fn with_primary(mut self, span: SourceSpan, label_msg: impl Into<String>) -> Self {
        if span.is_valid() {
            self.primary = Some(span);
            let msg = label_msg.into();
            if !msg.is_empty() {
                self.labels.push(Label {
                    span,
                    message: msg,
                    is_primary: true,
                });
            }
        }
        self
    }

    pub fn with_secondary(mut self, span: SourceSpan, label_msg: impl Into<String>) -> Self {
        if span.is_valid() {
            self.labels.push(Label {
                span,
                message: label_msg.into(),
                is_primary: false,
            });
        }
        self
    }

    pub fn with_hint(mut self, hint: impl Into<String>) -> Self {
        self.hint = Some(hint.into());
        self
    }

    pub fn with_suggestion(mut self, suggestion: Suggestion) -> Self {
        self.suggestions.push(suggestion);
        self
    }
}

// ---------- Shared Observability & Output Contract Types ----------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputStream {
    Stdout,
    Stderr,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutputEvent {
    pub stream: OutputStream,
    pub text: String,
}

/// Safe discriminated runtime value summary (for `kodra eval --json` and `kodra repl .type`).
/// Produced strictly without invoking JS getters, Proxies, or user `toString()`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValueSummary {
    /// E.g. `"undefined"`, `"null"`, `"boolean"`, `"number"`, `"bigint"`, `"string"`,
    /// `"symbol"`, `"function"`, `"array"`, `"object"`, `"date"`, `"regexp"`, `"error"`,
    /// `"map"`, `"set"`, `"promise"`, `"typed_array"`, `"proxy"`, `"module_namespace"`.
    pub kind: String,
    /// Human-readable representation (e.g. `"9007199254740993n"`, `"-0"`, `"NaN"`, `"[Function: fib]"`).
    pub display: String,
    /// Valid RFC 8259 raw JSON fragment when losslessly representable (finite number, bool, string, null).
    pub json_primitive: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JitTier {
    PureI32,
    SpecLoop,
    BoxedOpt,
    BoxedFast,
    Baseline,
}

impl JitTier {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PureI32 => "pure_i32",
            Self::SpecLoop => "spec_loop",
            Self::BoxedOpt => "boxed_opt",
            Self::BoxedFast => "boxed_fast",
            Self::Baseline => "baseline",
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct JitStats {
    pub compile_attempts: u64,
    pub compiled_chunks: u64,
    pub rejected_chunks: u64,
    pub compilation_failures: u64,
    pub pure_i32_chunks: u64,
    pub spec_loop_chunks: u64,
    pub boxed_opt_chunks: u64,
    pub boxed_fast_chunks: u64,
    pub baseline_chunks: u64,
    pub recompiled_chunks: u64,
    pub jit_entry_calls: u64,
    pub jit_deopts: u64,
    pub compile_time_us: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GcSummary {
    pub collections: u64,
    pub total_pause_us: u64,
    pub max_pause_us: u64,
    pub reclaimed_objects: u64,
    pub reclaimed_strings: u64,
    pub live_objects: usize,
    pub live_strings: usize,
    pub allocated_object_slots: usize,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RuntimeSummary {
    pub chunks_total: usize,
    pub bytecode_bytes: usize,
    pub span_table_bytes: usize,
    pub shapes_count: usize,
    pub sources_count: usize,
    pub source_bytes_retained: usize,
    pub modules_loaded: usize,
    pub microtasks_drained: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VmStats {
    pub jit: JitStats,
    pub gc: GcSummary,
    pub runtime: RuntimeSummary,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JitTraceOutcome {
    Compiled(JitTier),
    Ineligible(&'static str),
    Failed(String),
    Deopt(&'static str),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JitTraceEvent {
    pub chunk_idx: u32,
    pub name: String,
    pub file: Option<String>,
    pub line: Option<u32>,
    pub hot_count: u32,
    pub compile_us: u64,
    pub outcome: JitTraceOutcome,
}

impl JitTraceEvent {
    pub fn format_line(&self) -> String {
        let loc = match (&self.file, self.line) {
            (Some(f), Some(l)) => format!(" ({f}:{l})"),
            (Some(f), None) => format!(" ({f})"),
            _ => String::new(),
        };
        match &self.outcome {
            JitTraceOutcome::Compiled(tier) => format!(
                "[jit] compiled chunk#{} '{}'{} tier={} hot={} time={}us",
                self.chunk_idx,
                self.name,
                loc,
                tier.as_str(),
                self.hot_count,
                self.compile_us
            ),
            JitTraceOutcome::Ineligible(reason) => format!(
                "[jit] skipped chunk#{} '{}'{} reason={reason} hot={}",
                self.chunk_idx, self.name, loc, self.hot_count
            ),
            JitTraceOutcome::Failed(msg) => format!(
                "[jit] failed chunk#{} '{}'{} error={msg}",
                self.chunk_idx, self.name, loc
            ),
            JitTraceOutcome::Deopt(reason) => format!(
                "[jit] deopt chunk#{} '{}'{} reason={reason}",
                self.chunk_idx, self.name, loc
            ),
        }
    }
}

/// Bounded ring buffer for JIT trace events (prevents unbounded memory growth).
#[derive(Debug, Clone)]
pub struct TraceBuffer {
    pub events: VecDeque<JitTraceEvent>,
    pub max_events: usize,
    pub dropped: u64,
}

impl Default for TraceBuffer {
    fn default() -> Self {
        Self::with_limit(4096)
    }
}

impl TraceBuffer {
    pub fn with_limit(max_events: usize) -> Self {
        Self {
            events: VecDeque::new(),
            max_events,
            dropped: 0,
        }
    }

    pub fn push(&mut self, event: JitTraceEvent) {
        if self.max_events == 0 {
            self.dropped += 1;
            return;
        }
        if self.events.len() >= self.max_events {
            self.events.pop_front();
            self.dropped += 1;
        }
        self.events.push_back(event);
    }

    pub fn clear(&mut self) {
        self.events.clear();
        self.dropped = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_table_unicode_line_terminators_and_bom() {
        let src = "\u{FEFF}let a = 1;\r\nlet b = \"😀\";\u{2028}let c = 3;\rlet d = 4;";
        let mut table = SourceTable::new();
        let id = table.register("test.js", src, SourceKind::Js, None);
        let sf = table.get(id).unwrap();
        assert_eq!(sf.line_count(), 4);
        assert_eq!(sf.line_text(1), Some("let a = 1;"));
        assert_eq!(sf.line_text(2), Some("let b = \"😀\";"));
        assert_eq!(sf.line_text(3), Some("let c = 3;"));
        assert_eq!(sf.line_text(4), Some("let d = 4;"));

        // Offset of ';' after emoji: `let b = "` (9) + emoji (4 bytes, 2 UTF-16) + `"` (1) -> col 13 (1-indexed)
        let semi_pos = src.find("\";\u{2028}").unwrap() + 1;
        let lc = sf.line_col_orig(semi_pos as u32);
        assert_eq!(lc, LineCol { line: 2, col: 13 });
    }

    #[test]
    fn offset_map_linear_and_generated_segments() {
        // Original: `enum E { A = boom() }`
        // Generated: `var E; (function(E) { E[E["A"] = boom()] = "A"; })(E || (E = {}));`
        let orig = "enum E { A = boom() }";
        let boom_orig = orig.find("boom()").unwrap() as u32;
        let exec = "var E; (function(E) { E[E[\"A\"] = boom()] = \"A\"; })(E || (E = {}));";
        let boom_exec = exec.find("boom()").unwrap() as u32;

        let map = OffsetMap::new(vec![
            OffsetSegment {
                exec_start: 0,
                mapping: OffsetMapping::Generated {
                    anchor: Span::new(0, 6),
                },
            },
            OffsetSegment {
                exec_start: boom_exec,
                mapping: OffsetMapping::Linear {
                    orig_start: boom_orig,
                },
            },
            OffsetSegment {
                exec_start: boom_exec + 6,
                mapping: OffsetMapping::Generated {
                    anchor: Span::new(9, 10),
                },
            },
        ]);

        let mapped_boom = map.map_span(Span::new(boom_exec, boom_exec + 6));
        assert_eq!(mapped_boom, Span::new(boom_orig, boom_orig + 6));
        let mapped_gen = map.map_span(Span::new(4, 5));
        assert_eq!(mapped_gen, Span::new(0, 6));
    }

    #[test]
    fn suggest_damerau_levenshtein_and_case() {
        let cands = ["Math", "totalAmount", "console", "push", "pop", "\x01hidden"];
        assert_eq!(suggest::find_best_match("math", cands), Some("Math"));
        assert_eq!(
            suggest::find_best_match("totalAmunt", cands),
            Some("totalAmount")
        );
        assert_eq!(suggest::find_best_match("puhs", cands), Some("push"));
        assert_eq!(suggest::find_best_match("xyz123", cands), None);
        assert_eq!(suggest::find_best_match("\x01hidde", cands), None);
    }

    #[test]
    fn render_and_json_diagnostic() {
        let mut table = SourceTable::new();
        let src_id = table.register(
            "app.ts",
            "const totalAmount = 42;\nconsole.log(totalAmunt);\n",
            SourceKind::Ts,
            None,
        );
        let start = "const totalAmount = 42;\nconsole.log(".len() as u32;
        let span = SourceSpan::new(src_id, Span::new(start, start + 10));
        let diag = Diagnostic::error(
            "ReferenceError",
            Phase::Runtime,
            Some(codes::E3001_REFERENCE_ERROR),
            "totalAmunt is not defined",
        )
        .with_primary(span, "not found in scope")
        .with_hint("Did you mean 'totalAmount'?")
        .with_suggestion(Suggestion {
            message: "Did you mean 'totalAmount'?".into(),
            replacement: Some("totalAmount".into()),
            span: Some(span),
            applicability: Applicability::MaybeIncorrect,
        });

        let plain = render_diagnostic(&diag, &table, &RenderOptions::default());
        assert!(plain.contains("ReferenceError[KODRA_E3001]: totalAmunt is not defined"));
        assert!(plain.contains("app.ts:2:13"));
        assert!(plain.contains("^^^^^^^^^^ not found in scope"));
        assert!(plain.contains("help: Did you mean 'totalAmount'?"));

        let js = json::diagnostic_to_json(&diag, &table);
        assert!(js.contains("\"code\":\"KODRA_E3001\""));
        assert!(js.contains("\"replacement\":\"totalAmount\""));
        assert!(js.contains("\"line\":2"));
        assert!(js.contains("\"column\":13"));
    }

    #[test]
    fn trace_buffer_bounded() {
        let mut tb = TraceBuffer::with_limit(2);
        for i in 0..5 {
            tb.push(JitTraceEvent {
                chunk_idx: i,
                name: format!("f{i}"),
                file: None,
                line: None,
                hot_count: 2,
                compile_us: 10,
                outcome: JitTraceOutcome::Compiled(JitTier::PureI32),
            });
        }
        assert_eq!(tb.events.len(), 2);
        assert_eq!(tb.dropped, 3);
        assert_eq!(tb.events[0].chunk_idx, 3);
    }

    #[test]
    fn codes_explain_lookup() {
        assert!(codes::explain("KODRA_E3001").is_some());
        assert!(codes::explain("e3001").is_some());
        assert!(codes::explain("KODRA_E9999").is_none());
    }
}

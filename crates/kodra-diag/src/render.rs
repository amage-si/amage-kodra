//! Gorgeous human diagnostic renderer (ANSI colored optional + plain-text pipe-safe mode).

use crate::{
    Diagnostic, FramePrecision, FrameTier, Label, Severity, SourceSpan, SourceTable,
};
use std::fmt::Write;

#[derive(Debug, Clone)]
pub struct RenderOptions {
    pub color: bool,
    pub max_context_lines: usize,
    pub max_frames: usize,
    pub show_snippet: bool,
    pub show_stack_snippets: bool,
    pub tab_width: usize,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            color: false,
            max_context_lines: 1,
            max_frames: 24,
            show_snippet: true,
            show_stack_snippets: false,
            tab_width: 4,
        }
    }
}

struct Palette {
    color: bool,
}

impl Palette {
    fn reset(&self) -> &'static str {
        if self.color { "\x1b[0m" } else { "" }
    }
    fn bold(&self) -> &'static str {
        if self.color { "\x1b[1m" } else { "" }
    }
    fn dim(&self) -> &'static str {
        if self.color { "\x1b[2m" } else { "" }
    }
    fn red_bold(&self) -> &'static str {
        if self.color { "\x1b[1;31m" } else { "" }
    }
    fn yellow_bold(&self) -> &'static str {
        if self.color { "\x1b[1;33m" } else { "" }
    }
    fn cyan_bold(&self) -> &'static str {
        if self.color { "\x1b[1;36m" } else { "" }
    }
    fn blue(&self) -> &'static str {
        if self.color { "\x1b[34m" } else { "" }
    }
    fn green_bold(&self) -> &'static str {
        if self.color { "\x1b[1;32m" } else { "" }
    }
    fn severity_style(&self, sev: Severity) -> &'static str {
        match sev {
            Severity::Error => self.red_bold(),
            Severity::Warning => self.yellow_bold(),
            Severity::Note => self.cyan_bold(),
        }
    }
}

/// Render a `Diagnostic` into a polished human-readable string (with optional ANSI color).
pub fn render_diagnostic(
    diag: &Diagnostic,
    sources: &SourceTable,
    opts: &RenderOptions,
) -> String {
    let mut out = String::new();
    let pal = Palette { color: opts.color };
    render_diagnostic_inner(&mut out, diag, sources, opts, &pal, 0);
    out
}

fn render_diagnostic_inner(
    out: &mut String,
    diag: &Diagnostic,
    sources: &SourceTable,
    opts: &RenderOptions,
    pal: &Palette,
    cause_depth: usize,
) {
    let sev_style = pal.severity_style(diag.severity);
    let header_kind = if diag.kind.is_empty() {
        diag.severity.as_str()
    } else {
        diag.kind.as_str()
    };

    if cause_depth > 0 {
        let _ = writeln!(out, "{}Caused by:{}", pal.dim(), pal.reset());
    }

    // Header: `TypeError[KODRA_E3002]: Cannot read properties of undefined (reading 'foo')`
    if let Some(code) = diag.code {
        let _ = write!(
            out,
            "{sev_style}{header_kind}{}[{code}]{}: ",
            pal.dim(),
            pal.reset()
        );
    } else {
        let _ = write!(out, "{sev_style}{header_kind}{}: ", pal.reset());
    }
    let _ = writeln!(out, "{}{}{}", pal.bold(), diag.message, pal.reset());

    // Primary snippet (or primary frame's span if primary is None)
    let primary_span = diag.primary.or_else(|| {
        diag.frames
            .first()
            .and_then(|f| f.source_span)
    });

    if opts.show_snippet {
        if let Some(ps) = primary_span {
            let primary_label = diag
                .labels
                .iter()
                .find(|l| l.is_primary)
                .map(|l| l.message.as_str())
                .unwrap_or("");
            render_snippet(
                out,
                ps,
                primary_label,
                true,
                diag.severity,
                sources,
                opts,
                pal,
            );
        }

        // Secondary labels (can point into the same file or another file!)
        for lbl in diag.labels.iter().filter(|l| !l.is_primary) {
            render_label_snippet(out, lbl, sources, opts, pal);
        }
    }

    // Hint / structured suggestions
    if let Some(hint) = &diag.hint {
        let _ = writeln!(
            out,
            "  {}help:{} {hint}",
            pal.green_bold(),
            pal.reset()
        );
    } else if let Some(s) = diag.suggestions.first() {
        let _ = writeln!(
            out,
            "  {}help:{} {}",
            pal.green_bold(),
            pal.reset(),
            s.message
        );
    }

    // Stack trace (V8 style with honest JIT/partial markers & truncation note)
    if !diag.frames.is_empty() {
        let shown = diag.frames.len().min(opts.max_frames);
        for frame in &diag.frames[..shown] {
            let _ = write!(out, "    {}at{} ", pal.dim(), pal.reset());
            let mut prefix_printed = false;
            if frame.is_async {
                let _ = write!(out, "async ");
            }
            if frame.is_constructor {
                let _ = write!(out, "new ");
            }
            if !frame.function_name.is_empty() && !frame.is_module {
                let _ = write!(out, "{}{}{}", pal.bold(), frame.function_name, pal.reset());
                prefix_printed = true;
            }
            match (&frame.file, frame.line, frame.col) {
                (Some(file), Some(line), Some(col)) => {
                    if prefix_printed {
                        let _ = write!(out, " {}({file}:{line}:{col}){}", pal.dim(), pal.reset());
                    } else {
                        let _ = write!(out, "{file}:{line}:{col}");
                    }
                }
                (Some(file), None, _) => {
                    if prefix_printed {
                        let _ = write!(out, " {}({file}){}", pal.dim(), pal.reset());
                    } else {
                        let _ = write!(out, "{file}");
                    }
                }
                (None, _, _) if frame.tier == FrameTier::Native => {
                    if prefix_printed {
                        let _ = write!(out, " {}(native){}", pal.dim(), pal.reset());
                    } else {
                        let _ = write!(out, "<native>");
                    }
                }
                _ => {
                    if !prefix_printed {
                        let _ = write!(out, "<anonymous>");
                    }
                }
            }
            if frame.tier == FrameTier::Jit && frame.precision == FramePrecision::Partial {
                let _ = write!(out, " {}[jit/partial]{}", pal.dim(), pal.reset());
            }
            let _ = writeln!(out);
        }
        let extra_omitted = diag.omitted_frames as usize + diag.frames.len().saturating_sub(shown);
        if diag.frames_truncated || extra_omitted > 0 {
            let _ = writeln!(
                out,
                "    {}... {} more frame(s) omitted{}",
                pal.dim(),
                extra_omitted,
                pal.reset()
            );
        }
    }

    // Recursive causes
    for cause in &diag.causes {
        let _ = writeln!(out);
        render_diagnostic_inner(out, cause, sources, opts, pal, cause_depth + 1);
    }
}

fn render_label_snippet(
    out: &mut String,
    lbl: &Label,
    sources: &SourceTable,
    opts: &RenderOptions,
    pal: &Palette,
) {
    render_snippet(
        out,
        lbl.span,
        &lbl.message,
        false,
        Severity::Note,
        sources,
        opts,
        pal,
    );
}

#[allow(clippy::too_many_arguments)]
fn render_snippet(
    out: &mut String,
    source_span: SourceSpan,
    label_msg: &str,
    is_primary: bool,
    severity: Severity,
    sources: &SourceTable,
    opts: &RenderOptions,
    pal: &Palette,
) {
    let Some(loc) = sources.resolve_location(source_span) else {
        return;
    };
    let Some(sf) = sources.get(source_span.source_id) else {
        return;
    };

    let line_count = sf.line_count();
    if line_count == 0 {
        return;
    }

    let start_line = (loc.start.line as usize).clamp(1, line_count);
    let end_line = (loc.end.line as usize).clamp(start_line, line_count);
    let first_ctx = start_line.saturating_sub(opts.max_context_lines).max(1);
    let last_ctx = (start_line + opts.max_context_lines).min(line_count);
    let gutter_w = last_ctx.to_string().len().max(2);

    let arrow = if is_primary { "-->" } else { ":::" };
    let _ = writeln!(
        out,
        "{:>width$}{} {arrow}{} {}:{}:{}",
        "",
        pal.blue(),
        pal.reset(),
        loc.file,
        loc.start.line,
        loc.start.col,
        width = gutter_w
    );
    let _ = writeln!(
        out,
        "{:>width$} {}│{}",
        "",
        pal.blue(),
        pal.reset(),
        width = gutter_w
    );

    let caret_style = if is_primary {
        pal.severity_style(severity)
    } else {
        pal.cyan_bold()
    };
    let caret_ch = if is_primary { '^' } else { '-' };

    for line_no in first_ctx..=last_ctx {
        let raw_line = sf.line_text(line_no as u32).unwrap_or("");
        let display_line = expand_tabs(raw_line, opts.tab_width);
        let _ = writeln!(
            out,
            "{}{:>width$}{} {}│{} {}",
            pal.blue(),
            line_no,
            pal.reset(),
            pal.blue(),
            pal.reset(),
            display_line,
            width = gutter_w
        );

        if line_no == start_line {
            let start_byte_in_line = loc
                .orig_span
                .start
                .saturating_sub(sf.line_start_byte(line_no as u32).unwrap_or(0))
                as usize;
            let end_byte_in_line = if end_line == start_line {
                loc.orig_span
                    .end
                    .saturating_sub(sf.line_start_byte(line_no as u32).unwrap_or(0))
                    as usize
            } else {
                raw_line.len()
            };

            let clamped_start = clamp_char_boundary(raw_line, start_byte_in_line);
            let clamped_end = clamp_char_boundary(raw_line, end_byte_in_line.max(clamped_start));

            let visual_col = visual_width(&raw_line[..clamped_start], opts.tab_width);
            let span_width = visual_width(&raw_line[..clamped_end], opts.tab_width)
                .saturating_sub(visual_col)
                .max(1);

            let _ = write!(
                out,
                "{:>width$} {}│{} {:>pad$}{caret_style}",
                "",
                pal.blue(),
                pal.reset(),
                "",
                width = gutter_w,
                pad = visual_col
            );
            for _ in 0..span_width {
                out.push(caret_ch);
            }
            if !label_msg.is_empty() {
                let _ = write!(out, " {label_msg}");
            }
            let _ = writeln!(out, "{}", pal.reset());
        }
    }
}

fn clamp_char_boundary(s: &str, mut idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn expand_tabs(s: &str, tab_width: usize) -> String {
    if !s.contains('\t') {
        return s.to_owned();
    }
    let mut out = String::with_capacity(s.len() + 8);
    let mut col = 0usize;
    for ch in s.chars() {
        if ch == '\t' {
            let spaces = tab_width - (col % tab_width);
            for _ in 0..spaces {
                out.push(' ');
            }
            col += spaces;
        } else {
            out.push(ch);
            col += 1;
        }
    }
    out
}

fn visual_width(s: &str, tab_width: usize) -> usize {
    let mut col = 0usize;
    for ch in s.chars() {
        if ch == '\t' {
            col += tab_width - (col % tab_width);
        } else {
            col += 1;
        }
    }
    col
}

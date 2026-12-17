//! Thin helpers bridging `kodra-ts`, `kodra-parser`, `kodra-bytecode`, and `kodra-cli`
//! directly onto Pilar 1's `kodra-diag` (`Diagnostic`, `OffsetMap`, `SourceTable`, `RenderOptions`,
//! `VmStats`, and `kodra_diag::json`).

use kodra_ast::Span;
use kodra_bytecode::CompileError;
use kodra_diag::{
    codes, render_diagnostic, Diagnostic, OffsetMap, OffsetMapping, OffsetSegment, Phase,
    RenderOptions, SourceId, SourceKind, SourceSpan, SourceTable, VmStats,
};
use kodra_parser::ParseError;
use kodra_ts::{TsError, TsOffsetMapping, TsOffsetSegment};

/// Convert `kodra-ts` offset segments to Pilar 1's `OffsetMap` (`None` when 1:1 byte identity).
pub fn ts_offset_map(segs: &[TsOffsetSegment]) -> Option<OffsetMap> {
    if segs.is_empty() {
        return None;
    }
    let entries = segs
        .iter()
        .map(|s| OffsetSegment {
            exec_start: s.exec_start,
            mapping: match s.mapping {
                TsOffsetMapping::Linear { orig_start } => OffsetMapping::Linear { orig_start },
                TsOffsetMapping::Generated { anchor } => OffsetMapping::Generated {
                    anchor: Span::new(anchor.start, anchor.end),
                },
            },
        })
        .collect();
    Some(OffsetMap::new(entries))
}

pub fn source_kind_for_path(path: &str, force_ts: bool, is_mod: bool) -> SourceKind {
    let lower = path.to_ascii_lowercase();
    if lower.ends_with(".mts") {
        SourceKind::Mts
    } else if lower.ends_with(".ts") || lower.ends_with(".cts") || force_ts {
        if is_mod {
            SourceKind::Mts
        } else {
            SourceKind::Ts
        }
    } else if lower.ends_with(".mjs") || is_mod {
        SourceKind::Mjs
    } else if path == "<eval>" {
        SourceKind::Eval
    } else if path == "<repl>" {
        SourceKind::Repl
    } else {
        SourceKind::Js
    }
}

pub fn diag_from_ts_error(err: &TsError, source_id: SourceId) -> Diagnostic {
    let sp = SourceSpan::new(source_id, Span::new(err.span.start, err.span.end));
    let mut d = Diagnostic::error(
        "TypeScriptError",
        Phase::TypeScript,
        Some(err.code),
        err.message.clone(),
    )
    .with_primary(sp, "");
    if let Some(ref h) = err.hint {
        d = d.with_hint(h.clone());
    }
    d
}

pub fn diag_from_parse_error(err: &ParseError, source_id: SourceId) -> Diagnostic {
    let sp = SourceSpan::new(source_id, err.span);
    let mut d = Diagnostic::error(
        "SyntaxError",
        Phase::Parser,
        Some(err.code),
        err.message.clone(),
    )
    .with_primary(sp, "");
    if let Some((sec_sp, ref sec_msg)) = err.secondary_span {
        d = d.with_secondary(SourceSpan::new(source_id, sec_sp), sec_msg.clone());
    }
    if let Some(ref h) = err.hint {
        d = d.with_hint(h.clone());
    }
    d
}

pub fn diag_from_compile_error(err: &CompileError, source_id: SourceId) -> Diagnostic {
    let sp = SourceSpan::new(source_id, err.span);
    let mut d = Diagnostic::error(
        "CompileError",
        Phase::Compile,
        Some(err.code),
        err.message.clone(),
    )
    .with_primary(sp, "");
    if let Some(ref h) = err.hint {
        d = d.with_hint(h.clone());
    }
    d
}

pub fn diag_cli_error(message: impl Into<String>, hint: Option<String>) -> Diagnostic {
    let mut d = Diagnostic::error("CliError", Phase::Cli, Some(codes::E7001_CLI_USAGE), message);
    if let Some(h) = hint {
        d = d.with_hint(h);
    }
    d
}

pub fn diag_io_error(message: impl Into<String>) -> Diagnostic {
    Diagnostic::error("IoError", Phase::Cli, Some(codes::E7002_IO_ERROR), message)
}

/// Convert a VM [`kodra_vm::RuntimeError`] into a structured [`Diagnostic`], mapping any
/// sandbox [`kodra_vm::TerminationReason`] onto `KODRA_E8001..E8006` with rich kind & fix hint.
pub fn diag_from_runtime_error(vm: &kodra_vm::Vm, err: &kodra_vm::RuntimeError) -> Diagnostic {
    let mut diag = vm.runtime_error_to_diagnostic(err);
    if let Some(ref reason) = err.termination {
        let code = reason.code();
        diag.code = Some(code);
        diag.kind = match reason {
            kodra_vm::TerminationReason::Timeout { .. } => "SandboxTimeoutError",
            kodra_vm::TerminationReason::FuelExhausted { .. } => "SandboxFuelError",
            kodra_vm::TerminationReason::OutOfMemory { .. } => "SandboxMemoryError",
            kodra_vm::TerminationReason::Interrupted => "SandboxInterruptError",
            kodra_vm::TerminationReason::RegExpStepLimit { .. } => "SandboxRegExpError",
            kodra_vm::TerminationReason::BigIntBitLimit { .. } => "SandboxBigIntError",
        }
        .to_owned();
        diag.message = reason.message();
        if diag.hint.is_none() {
            if let Some(info) = codes::explain(code) {
                diag.hint = Some(info.fix.to_owned());
            }
        }
    }
    diag
}

pub fn render_human(diag: &Diagnostic, sources: &SourceTable, color: bool) -> String {
    render_diagnostic(
        diag,
        sources,
        &RenderOptions {
            color,
            ..RenderOptions::default()
        },
    )
}

pub fn format_vm_stats_human(stats: &VmStats, elapsed_ms: f64) -> String {
    format!(
        "[kodra stats] elapsed={elapsed_ms:.3}ms chunks={} (bytecode={}B spans={}B) \
         jit_compiled={} (i32={} spec={} opt={} fast={} base={} promo={} rejected={} deopts={} entries={} compile={}us) \
         objects={} strings={} shapes={} gc_runs={} gc_pause={}us freed_obj={} modules={}",
        stats.runtime.chunks_total,
        stats.runtime.bytecode_bytes,
        stats.runtime.span_table_bytes,
        stats.jit.compiled_chunks,
        stats.jit.pure_i32_chunks,
        stats.jit.spec_loop_chunks,
        stats.jit.boxed_opt_chunks,
        stats.jit.boxed_fast_chunks,
        stats.jit.baseline_chunks,
        stats.jit.recompiled_chunks,
        stats.jit.rejected_chunks,
        stats.jit.jit_deopts,
        stats.jit.jit_entry_calls,
        stats.jit.compile_time_us,
        stats.gc.live_objects,
        stats.gc.live_strings,
        stats.runtime.shapes_count,
        stats.gc.collections,
        stats.gc.total_pause_us,
        stats.gc.reclaimed_objects,
        stats.runtime.modules_loaded,
    )
}

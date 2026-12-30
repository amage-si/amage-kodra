//! `kodra profile` — Execution phase, JIT tier, inline-cache, GC, and hot-function profiler
//! with crisp aligned human tables and strict RFC 8259 `--json` output.

use crate::args::{
    ProfileOpts, EXIT_CLI_ERROR, EXIT_CODE_ERROR, EXIT_OK, KODRA_VERSION,
};
use crate::cmd_run::{
    configure_cli_loader, exit_code_for_runtime_error, make_vm, unhandled_rejected_promise_diag,
};
use crate::diag_bridge::{
    diag_from_runtime_error, diag_from_ts_error, diag_io_error, render_human, source_kind_for_path,
    ts_offset_map,
};
use crate::loader::{is_module_path, source_looks_like_esm};
use crate::ts_hints::convert_ts_type_table_with_code;
use kodra_bytecode::ChunkKind;
use kodra_diag::json::{write_diagnostic_json, write_vm_stats_json, JsonWriter, SCHEMA_VERSION};
use kodra_diag::{Diagnostic, SourceTable, VmStats};
use kodra_ts::{is_dts_path, is_ts_path, is_tsx_path, strip_typescript_with_options, StripOptions};
use kodra_vm::{
    ChunkProfileEntry, EvalSource, LoadedModule, Vm, JIT_TIER_BASELINE, JIT_TIER_NONE,
    JIT_TIER_OPT, JIT_TIER_REJECTED, JIT_TIER_TURBO,
};
use std::fs;
use std::path::Path;
use std::time::Instant;

#[derive(Debug, Clone, Copy, Default)]
struct ProfilePhases {
    read_ms: f64,
    ts_strip_ms: f64,
    exec_ms: f64,
    jit_compile_ms: f64,
    gc_pause_ms: f64,
    total_ms: f64,
}

#[derive(Debug, Clone)]
struct ProfileInsight {
    kind: &'static str,
    severity: &'static str,
    message: String,
    function: Option<String>,
    file: Option<String>,
    line: Option<u32>,
}

pub fn cmd_profile(opts: ProfileOpts) -> i32 {
    let total_started = Instant::now();
    let is_ts = opts.force_ts
        || is_ts_path(&opts.file)
        || is_dts_path(&opts.file)
        || is_tsx_path(&opts.file);

    let read_started = Instant::now();
    let raw_src = match fs::read_to_string(&opts.file) {
        Ok(s) => s,
        Err(e) => {
            let read_ms = read_started.elapsed().as_secs_f64() * 1000.0;
            let phases = ProfilePhases {
                read_ms,
                total_ms: total_started.elapsed().as_secs_f64() * 1000.0,
                ..ProfilePhases::default()
            };
            let diag = diag_io_error(format!("Cannot read '{}': {e}", opts.file));
            return emit_profile_error(
                &opts,
                phases,
                0,
                None,
                &diag,
                &SourceTable::new(),
                EXIT_CLI_ERROR,
            );
        }
    };
    let read_ms = read_started.elapsed().as_secs_f64() * 1000.0;

    let mut vm = make_vm(opts.use_jit, opts.json);
    configure_cli_loader(&mut vm, Some(&opts.file), opts.force_ts);

    let (exec_src, offset_map, type_hints, ts_strip_ms, ts_hints_extracted, transformed) = if is_ts
    {
        let strip_started = Instant::now();
        match strip_typescript_with_options(
            &raw_src,
            &StripOptions {
                filename: Some(opts.file.clone()),
            },
        ) {
            Ok(out) => {
                let hints_count = out.type_table.functions.len();
                let hints = convert_ts_type_table_with_code(
                    &out.type_table,
                    &out.code,
                    Some(&mut vm.interner),
                );
                let hints = if hints.is_empty() { None } else { Some(hints) };
                let strip_ms = strip_started.elapsed().as_secs_f64() * 1000.0;
                (
                    out.code,
                    ts_offset_map(&out.offset_segments),
                    hints,
                    strip_ms,
                    hints_count,
                    true,
                )
            }
            Err(e) => {
                let ts_strip_ms = strip_started.elapsed().as_secs_f64() * 1000.0;
                let kind = source_kind_for_path(&opts.file, true, opts.force_module);
                let sid = vm.sources.register(&opts.file, &raw_src, kind, None);
                let diag = diag_from_ts_error(&e, sid);
                let stats = vm.stats_snapshot();
                let phases = ProfilePhases {
                    read_ms,
                    ts_strip_ms,
                    total_ms: total_started.elapsed().as_secs_f64() * 1000.0,
                    ..ProfilePhases::default()
                };
                return emit_profile_error(
                    &opts,
                    phases,
                    0,
                    Some(&stats),
                    &diag,
                    &vm.sources,
                    EXIT_CODE_ERROR,
                );
            }
        }
    } else {
        (raw_src.clone(), None, None, 0.0, 0, false)
    };

    let is_mod = opts.force_module
        || is_module_path(&opts.file)
        || (is_ts && source_looks_like_esm(&exec_src));

    let exec_started = Instant::now();
    let res = if is_mod {
        let canonical = fs::canonicalize(&opts.file)
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|_| opts.file.clone());
        let mut loaded = if transformed {
            match offset_map {
                Some(map) => LoadedModule::lowered(raw_src, exec_src, map),
                None => LoadedModule::erased(raw_src, exec_src),
            }
        } else {
            LoadedModule::js(raw_src)
        };
        if let Some(hints) = type_hints {
            loaded = loaded.with_type_hints(hints);
        }
        kodra_vm::modules::eval_module_loaded(&mut vm, &canonical, loaded)
            .map(kodra_vm::Value::from_obj_id)
    } else {
        let kind = source_kind_for_path(&opts.file, is_ts, false);
        let original = if transformed {
            Some(raw_src.as_str())
        } else {
            None
        };
        if let Some(hints) = type_hints {
            vm.set_pending_type_hints(Some(hints));
        }
        vm.eval_with_source(EvalSource {
            filename: &opts.file,
            executable: &exec_src,
            original,
            kind,
            offset_map,
        })
    };
    let exec_ms = exec_started.elapsed().as_secs_f64() * 1000.0;
    let total_ms = total_started.elapsed().as_secs_f64() * 1000.0;

    let stats = vm.stats_snapshot();
    let phases = ProfilePhases {
        read_ms,
        ts_strip_ms,
        exec_ms,
        jit_compile_ms: stats.jit.compile_time_us as f64 / 1000.0,
        gc_pause_ms: stats.gc.total_pause_us as f64 / 1000.0,
        total_ms,
    };

    match res {
        Ok(val) => {
            if !is_mod {
                if let Some(diag) = unhandled_rejected_promise_diag(&vm, val) {
                    return emit_profile_error(
                        &opts,
                        phases,
                        ts_hints_extracted,
                        Some(&stats),
                        &diag,
                        &vm.sources,
                        EXIT_CODE_ERROR,
                    );
                }
            }
            let mut hot_chunks = vm.profile_hot_chunks(opts.top);
            if hot_chunks.is_empty() && !opts.use_jit {
                hot_chunks = fallback_interp_chunks(&vm, opts.top);
            }
            let insights = build_insights(&hot_chunks, &stats, phases, ts_hints_extracted);

            if opts.json {
                emit_profile_json(&opts, phases, ts_hints_extracted, &stats, &hot_chunks, &insights);
            } else {
                print!(
                    "{}",
                    render_profile_human(
                        &opts,
                        phases,
                        ts_hints_extracted,
                        &stats,
                        &hot_chunks,
                        &insights,
                    )
                );
            }
            EXIT_OK
        }
        Err(e) => {
            let diag = diag_from_runtime_error(&vm, &e);
            let exit_code = exit_code_for_runtime_error(&e);
            emit_profile_error(
                &opts,
                phases,
                ts_hints_extracted,
                Some(&stats),
                &diag,
                &vm.sources,
                exit_code,
            )
        }
    }
}

/// In `--no-jit` mode the VM skips incrementing `Chunk::hot_count`, so `profile_hot_chunks`
/// can return empty even after running user functions. Fall back to reporting compiled user
/// chunks ordered by active IC usage and bytecode size so `--no-jit` still shows functions,
/// locations, op counts, megamorphic ICs, and TS hint status.
fn fallback_interp_chunks(vm: &Vm, top_n: usize) -> Vec<ChunkProfileEntry> {
    let mut rows: Vec<(usize, ChunkProfileEntry)> = vm
        .program
        .chunks
        .iter()
        .enumerate()
        .filter_map(|(idx, ch)| {
            if ch.code.is_empty()
                || matches!(ch.kind, ChunkKind::ModuleFactory | ChunkKind::InternalHelper)
            {
                return None;
            }
            let name = ch
                .name
                .map(|a| vm.interner.resolve(a).to_owned())
                .unwrap_or_else(|| match ch.kind {
                    ChunkKind::Script => "<script>".to_owned(),
                    ChunkKind::ModuleBody => "<module>".to_owned(),
                    _ => format!("<chunk#{idx}>"),
                });
            let (file, line) = if ch.source_id.is_valid() && ch.span.is_valid() {
                if let Some(sf) = vm.sources.get(ch.source_id) {
                    let lc = sf.line_col_exec(ch.span.start);
                    (Some(sf.name.clone()), Some(lc.line))
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            };
            let active_ics = ch.prop_ics.iter().filter(|ic| ic.state != 0).count();
            let megamorphic_ics = ch.prop_ics.iter().filter(|ic| ic.state == 255).count();
            Some((
                active_ics,
                ChunkProfileEntry {
                    chunk_idx: idx,
                    name,
                    file,
                    line,
                    hot_count: ch.hot_count,
                    tier: JIT_TIER_NONE,
                    bytecode_len: ch.code.len(),
                    prop_ic_count: ch.prop_ic_count(),
                    megamorphic_ics,
                    has_type_hints: ch.type_hints.is_some(),
                },
            ))
        })
        .collect();
    rows.sort_by(|(a_ics, a), (b_ics, b)| {
        b_ics
            .cmp(a_ics)
            .then_with(|| b.bytecode_len.cmp(&a.bytecode_len))
            .then_with(|| a.chunk_idx.cmp(&b.chunk_idx))
    });
    rows.truncate(top_n);
    rows.into_iter().map(|(_, entry)| entry).collect()
}

fn tier_slug(tier: u8) -> &'static str {
    match tier {
        JIT_TIER_TURBO => "tier3_turbo",
        JIT_TIER_OPT => "tier2_opt",
        JIT_TIER_BASELINE => "baseline",
        JIT_TIER_REJECTED => "rejected",
        JIT_TIER_NONE => "interp",
        _ => "interp",
    }
}

fn tier_label(tier: u8) -> &'static str {
    match tier {
        JIT_TIER_TURBO => "Tier-3 Turbo",
        JIT_TIER_OPT => "Tier-2 Opt",
        JIT_TIER_BASELINE => "Baseline",
        JIT_TIER_REJECTED => "Rejected",
        JIT_TIER_NONE => "Interp",
        _ => "Interp",
    }
}

fn short_location(file: Option<&str>, line: Option<u32>) -> String {
    match (file, line) {
        (Some(f), Some(l)) => format!("{}:{l}", basename(f)),
        (Some(f), None) => basename(f).to_owned(),
        _ => "-".to_owned(),
    }
}

fn basename(path: &str) -> &str {
    Path::new(path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(path)
}

fn truncate_display(s: &str, max_chars: usize) -> String {
    if max_chars <= 1 {
        return s.chars().take(max_chars).collect();
    }
    let count = s.chars().count();
    if count <= max_chars {
        return s.to_owned();
    }
    let mut out: String = s.chars().take(max_chars - 1).collect();
    out.push('…');
    out
}

fn build_insights(
    hot_chunks: &[ChunkProfileEntry],
    stats: &VmStats,
    phases: ProfilePhases,
    ts_hints_extracted: usize,
) -> Vec<ProfileInsight> {
    let mut insights = Vec::new();

    // 1. Flag functions with megamorphic property inline caches
    for ch in hot_chunks {
        if ch.megamorphic_ics > 0 {
            let loc = short_location(ch.file.as_deref(), ch.line);
            insights.push(ProfileInsight {
                kind: "megamorphic_ic",
                severity: "warning",
                message: format!(
                    "Function '{}' ({loc}) has {} megamorphic property IC(s) out of {} — normalize object shapes to stay on monomorphic/PIC fast paths.",
                    ch.name, ch.megamorphic_ics, ch.prop_ic_count
                ),
                function: Some(ch.name.clone()),
                file: ch.file.clone(),
                line: ch.line,
            });
        }
    }

    // 2. Flag high GC pause overhead (> 10% of execution time)
    if phases.exec_ms > 0.0
        && phases.gc_pause_ms > phases.exec_ms * 0.10
        && stats.gc.collections > 0
    {
        let pct = (phases.gc_pause_ms / phases.exec_ms) * 100.0;
        insights.push(ProfileInsight {
            kind: "high_gc_overhead",
            severity: "warning",
            message: format!(
                "GC pause time is {pct:.1}% of execution ({:.2} ms across {} run(s), {} objects freed) — reduce temporary allocations in hot loops.",
                phases.gc_pause_ms, stats.gc.collections, stats.gc.reclaimed_objects
            ),
            function: None,
            file: None,
            line: None,
        });
    }

    // 3. Flag JIT-rejected chunks
    if stats.jit.rejected_chunks > 0 {
        insights.push(ProfileInsight {
            kind: "jit_rejected",
            severity: "warning",
            message: format!(
                "{} chunk(s) were rejected by the JIT and ran in the interpreter — inspect with `kodra run --trace-jit`.",
                stats.jit.rejected_chunks
            ),
            function: None,
            file: None,
            line: None,
        });
    }

    // 4. Report TypeScript TypeHints extracted
    if ts_hints_extracted > 0 {
        let attached = hot_chunks.iter().filter(|c| c.has_type_hints).count();
        let message = if attached > 0 {
            format!(
                "Extracted TypeScript TypeHints for {ts_hints_extracted} function(s) ({attached} attached to hot profiled chunks)."
            )
        } else {
            format!(
                "Extracted TypeScript TypeHints for {ts_hints_extracted} function(s) for guarded JIT specialization."
            )
        };
        insights.push(ProfileInsight {
            kind: "ts_type_hints",
            severity: "info",
            message,
            function: None,
            file: None,
            line: None,
        });
    }

    insights
}

fn render_profile_human(
    opts: &ProfileOpts,
    phases: ProfilePhases,
    ts_hints_extracted: usize,
    stats: &VmStats,
    hot_chunks: &[ChunkProfileEntry],
    insights: &[ProfileInsight],
) -> String {
    use std::fmt::Write;
    let c = opts.color;
    let bold = if c { "\x1b[1m" } else { "" };
    let dim = if c { "\x1b[2m" } else { "" };
    let cyan = if c { "\x1b[36m" } else { "" };
    let green = if c { "\x1b[32m" } else { "" };
    let yellow = if c { "\x1b[33m" } else { "" };
    let red = if c { "\x1b[31m" } else { "" };
    let reset = if c { "\x1b[0m" } else { "" };

    let mut out = String::with_capacity(1024);

    // Header
    let _ = writeln!(
        out,
        "{bold}{cyan}kodra {KODRA_VERSION}{reset} {dim}·{reset} {bold}profile{reset} {dim}·{reset} {}",
        opts.file
    );

    // Phase & Runtime Summary bar
    let _ = writeln!(
        out,
        "{bold}Phases{reset}   total {bold}{:.2} ms{reset} {dim}│{reset} read {:.2} ms {dim}│{reset} ts-strip {:.2} ms {dim}│{reset} exec {:.2} ms {dim}│{reset} jit-compile {:.2} ms {dim}│{reset} gc-pause {:.2} ms",
        phases.total_ms,
        phases.read_ms,
        phases.ts_strip_ms,
        phases.exec_ms,
        phases.jit_compile_ms,
        phases.gc_pause_ms,
    );

    if opts.use_jit {
        let rej_color = if stats.jit.rejected_chunks > 0 { yellow } else { "" };
        let rej_reset = if stats.jit.rejected_chunks > 0 { reset } else { "" };
        let deopt_color = if stats.jit.jit_deopts > 0 { yellow } else { "" };
        let deopt_reset = if stats.jit.jit_deopts > 0 { reset } else { "" };
        let _ = writeln!(
            out,
            "{bold}JIT{reset}      compiled={} (base={} opt={} promo={} i32={} spec={} {rej_color}rejected={}{rej_reset} {deopt_color}deopts={}{deopt_reset}) {dim}│{reset} entries={}",
            stats.jit.compiled_chunks,
            stats.jit.baseline_chunks,
            stats.jit.boxed_opt_chunks,
            stats.jit.recompiled_chunks,
            stats.jit.pure_i32_chunks,
            stats.jit.spec_loop_chunks,
            stats.jit.rejected_chunks,
            stats.jit.jit_deopts,
            stats.jit.jit_entry_calls,
        );
    } else {
        let _ = writeln!(
            out,
            "{bold}JIT{reset}      {dim}disabled (--no-jit){reset} (base=0 opt=0 promo=0 i32=0 spec=0 rejected=0 deopts=0)"
        );
    }

    let gc_max_ms = stats.gc.max_pause_us as f64 / 1000.0;
    let ts_suffix = if ts_hints_extracted > 0 {
        format!(" {dim}│{reset} ts hints={ts_hints_extracted}")
    } else {
        String::new()
    };
    let _ = writeln!(
        out,
        "{bold}GC/Mem{reset}   runs={} {dim}│{reset} pause={:.2} ms (max {:.2} ms) {dim}│{reset} live objs={} {dim}│{reset} freed objs={} {dim}│{reset} shapes={} {dim}│{reset} chunks={}{ts_suffix}",
        stats.gc.collections,
        phases.gc_pause_ms,
        gc_max_ms,
        stats.gc.live_objects,
        stats.gc.reclaimed_objects,
        stats.runtime.shapes_count,
        stats.runtime.chunks_total,
    );

    // Hot Functions Table
    let _ = writeln!(out);
    if hot_chunks.is_empty() {
        let _ = writeln!(out, "{dim}  (no hot functions recorded){reset}");
    } else {
        struct Row {
            rank: String,
            func: String,
            loc: String,
            calls: String,
            tier: &'static str,
            tier_code: u8,
            ops: String,
            prop_ics: String,
            megamorphic: usize,
            typed_ts: &'static str,
            has_hints: bool,
        }

        let rows: Vec<Row> = hot_chunks
            .iter()
            .enumerate()
            .map(|(i, ch)| {
                let prop_ics = if ch.megamorphic_ics > 0 {
                    format!("{} ({} mega)", ch.prop_ic_count, ch.megamorphic_ics)
                } else {
                    ch.prop_ic_count.to_string()
                };
                Row {
                    rank: (i + 1).to_string(),
                    func: truncate_display(&ch.name, 34),
                    loc: truncate_display(&short_location(ch.file.as_deref(), ch.line), 38),
                    calls: ch.hot_count.to_string(),
                    tier: tier_label(ch.tier),
                    tier_code: ch.tier,
                    ops: ch.bytecode_len.to_string(),
                    prop_ics,
                    megamorphic: ch.megamorphic_ics,
                    typed_ts: if ch.has_type_hints { "yes" } else { "-" },
                    has_hints: ch.has_type_hints,
                }
            })
            .collect();

        let headers = ["#", "Function", "Location", "Calls", "Tier", "Ops", "PropICs", "TypedTS"];
        let mut widths = [
            headers[0].len(),
            headers[1].len(),
            headers[2].len(),
            headers[3].len(),
            headers[4].len(),
            headers[5].len(),
            headers[6].len(),
            headers[7].len(),
        ];
        for r in &rows {
            widths[0] = widths[0].max(r.rank.chars().count());
            widths[1] = widths[1].max(r.func.chars().count());
            widths[2] = widths[2].max(r.loc.chars().count());
            widths[3] = widths[3].max(r.calls.chars().count());
            widths[4] = widths[4].max(r.tier.chars().count());
            widths[5] = widths[5].max(r.ops.chars().count());
            widths[6] = widths[6].max(r.prop_ics.chars().count());
            widths[7] = widths[7].max(r.typed_ts.chars().count());
        }

        let _ = writeln!(
            out,
            "{bold}{:>w0$} │ {:<w1$} │ {:<w2$} │ {:>w3$} │ {:<w4$} │ {:>w5$} │ {:<w6$} │ {:<w7$}{reset}",
            headers[0],
            headers[1],
            headers[2],
            headers[3],
            headers[4],
            headers[5],
            headers[6],
            headers[7],
            w0 = widths[0],
            w1 = widths[1],
            w2 = widths[2],
            w3 = widths[3],
            w4 = widths[4],
            w5 = widths[5],
            w6 = widths[6],
            w7 = widths[7],
        );

        let sep: Vec<String> = widths.iter().map(|&w| "─".repeat(w)).collect();
        let _ = writeln!(
            out,
            "{dim}{}─┼─{}─┼─{}─┼─{}─┼─{}─┼─{}─┼─{}─┼─{}{reset}",
            sep[0], sep[1], sep[2], sep[3], sep[4], sep[5], sep[6], sep[7]
        );

        for r in &rows {
            let tier_padded = format!("{:<w$}", r.tier, w = widths[4]);
            let tier_styled = match r.tier_code {
                JIT_TIER_TURBO => format!("{bold}{green}{tier_padded}{reset}"),
                JIT_TIER_OPT => format!("{bold}{green}{tier_padded}{reset}"),
                JIT_TIER_BASELINE => format!("{cyan}{tier_padded}{reset}"),
                JIT_TIER_REJECTED => format!("{bold}{red}{tier_padded}{reset}"),
                _ => format!("{dim}{tier_padded}{reset}"),
            };

            let ic_padded = format!("{:<w$}", r.prop_ics, w = widths[6]);
            let ic_styled = if r.megamorphic >= 2 {
                format!("{bold}{red}{ic_padded}{reset}")
            } else if r.megamorphic == 1 {
                format!("{yellow}{ic_padded}{reset}")
            } else {
                ic_padded
            };

            let ts_padded = format!("{:<w$}", r.typed_ts, w = widths[7]);
            let ts_styled = if r.has_hints {
                format!("{green}{ts_padded}{reset}")
            } else {
                format!("{dim}{ts_padded}{reset}")
            };

            let _ = writeln!(
                out,
                "{dim}{:>w0$}{reset} │ {:<w1$} │ {dim}{:<w2$}{reset} │ {:>w3$} │ {} │ {:>w5$} │ {} │ {}",
                r.rank,
                r.func,
                r.loc,
                r.calls,
                tier_styled,
                r.ops,
                ic_styled,
                ts_styled,
                w0 = widths[0],
                w1 = widths[1],
                w2 = widths[2],
                w3 = widths[3],
                w5 = widths[5],
            );
        }
    }

    // Actionable Insights (only printed when relevant)
    if !insights.is_empty() {
        let _ = writeln!(out);
        let _ = writeln!(out, "{bold}Insights{reset}");
        for ins in insights {
            let (badge_col, badge) = match ins.severity {
                "warning" => (yellow, "!"),
                _ => (cyan, "•"),
            };
            let _ = writeln!(out, "  {bold}{badge_col}{badge}{reset} {}", ins.message);
        }
    }

    out
}

fn round_ms(ms: f64) -> f64 {
    (ms * 1000.0).round() / 1000.0
}

fn write_phases_json(w: &mut JsonWriter, phases: ProfilePhases) {
    w.key_obj("phases", |w| {
        w.key_f64("read_ms", round_ms(phases.read_ms));
        w.key_f64("ts_strip_ms", round_ms(phases.ts_strip_ms));
        w.key_f64("exec_ms", round_ms(phases.exec_ms));
        w.key_f64("jit_compile_ms", round_ms(phases.jit_compile_ms));
        w.key_f64("gc_pause_ms", round_ms(phases.gc_pause_ms));
        w.key_f64("total_ms", round_ms(phases.total_ms));
    });
}

fn emit_profile_json(
    opts: &ProfileOpts,
    phases: ProfilePhases,
    ts_hints_extracted: usize,
    stats: &VmStats,
    hot_chunks: &[ChunkProfileEntry],
    insights: &[ProfileInsight],
) {
    let mut w = JsonWriter::with_capacity(1024);
    w.begin_obj();
    w.key_u32("schema_version", SCHEMA_VERSION);
    w.key_str("command", "profile");
    w.key_bool("ok", true);
    w.key_i64("exit_code", EXIT_OK as i64);
    w.key_str("file", &opts.file);
    w.key_bool("jit_enabled", opts.use_jit);
    w.key_usize("top", opts.top);
    write_phases_json(&mut w, phases);
    w.key_usize("ts_hints_extracted", ts_hints_extracted);
    w.key("stats");
    write_vm_stats_json(&mut w, stats);
    w.key_arr("hot_chunks", |w| {
        for (i, ch) in hot_chunks.iter().enumerate() {
            w.begin_obj();
            w.key_usize("rank", i + 1);
            w.key_usize("chunk_idx", ch.chunk_idx);
            w.key_str("name", &ch.name);
            w.key_opt_str("file", ch.file.as_deref());
            w.key_opt_u32("line", ch.line);
            w.key_u32("hot_count", ch.hot_count);
            w.key_str("tier", tier_slug(ch.tier));
            w.key_str("tier_label", tier_label(ch.tier));
            w.key_usize("bytecode_len", ch.bytecode_len);
            w.key_usize("prop_ic_count", ch.prop_ic_count);
            w.key_usize("megamorphic_ics", ch.megamorphic_ics);
            w.key_bool("has_type_hints", ch.has_type_hints);
            w.end_obj();
        }
    });
    w.key_arr("insights", |w| {
        for ins in insights {
            w.begin_obj();
            w.key_str("kind", ins.kind);
            w.key_str("severity", ins.severity);
            w.key_str("message", &ins.message);
            w.key_opt_str("function", ins.function.as_deref());
            w.key_opt_str("file", ins.file.as_deref());
            w.key_opt_u32("line", ins.line);
            w.end_obj();
        }
    });
    w.key_arr("diagnostics", |_| {});
    w.end_obj();
    println!("{}", w.finish());
}

fn emit_profile_error(
    opts: &ProfileOpts,
    phases: ProfilePhases,
    ts_hints_extracted: usize,
    stats: Option<&VmStats>,
    diag: &Diagnostic,
    sources: &SourceTable,
    exit_code: i32,
) -> i32 {
    if opts.json {
        let mut w = JsonWriter::with_capacity(512);
        w.begin_obj();
        w.key_u32("schema_version", SCHEMA_VERSION);
        w.key_str("command", "profile");
        w.key_bool("ok", false);
        w.key_i64("exit_code", exit_code as i64);
        w.key_str("file", &opts.file);
        w.key_bool("jit_enabled", opts.use_jit);
        w.key_usize("top", opts.top);
        write_phases_json(&mut w, phases);
        w.key_usize("ts_hints_extracted", ts_hints_extracted);
        if let Some(st) = stats {
            w.key("stats");
            write_vm_stats_json(&mut w, st);
        } else {
            w.key_null("stats");
        }
        w.key_arr("hot_chunks", |_| {});
        w.key_arr("insights", |_| {});
        w.key_arr("diagnostics", |w| {
            write_diagnostic_json(w, diag, sources);
        });
        w.end_obj();
        println!("{}", w.finish());
    } else {
        eprint!("{}", render_human(diag, sources, opts.color));
    }
    exit_code
}

//! `kodra repl` — Interactive multi-line JavaScript / TypeScript REPL
//! powered by Pilar 1's `kodra_parser::classify_input`, `LazyCraneliftJit`,
//! `format_value_summary`, `stats_snapshot`, `disassemble_program_with_sources`,
//! and colored `kodra-diag` diagnostics.

use crate::args::{ReplOpts, EXIT_OK, KODRA_VERSION};
use crate::cmd_run::{configure_cli_loader, make_vm};
use crate::diag_bridge::{
    diag_from_compile_error, diag_from_parse_error, diag_from_ts_error, format_vm_stats_human,
    render_human, ts_offset_map,
};
use crate::ts_hints::convert_ts_type_table;
use kodra_ast::Interner;
use kodra_diag::{SourceKind, SourceTable};
use kodra_parser::{classify_input, InputCompleteness};
use kodra_ts::lexer::{Lexer, TokKind};
use kodra_ts::strip_typescript;
use kodra_vm::{EvalSource, Vm};
use std::io::{self, BufRead, IsTerminal, Write};
use std::time::Instant;

pub fn cmd_repl(opts: ReplOpts) -> i32 {
    let interactive = io::stdin().is_terminal();
    let mut ts_mode = opts.force_ts;
    let use_jit = opts.use_jit;
    let color = opts.color;

    let mut vm = make_repl_vm(use_jit, ts_mode);
    let started = Instant::now();
    let mut turn = 0u64;

    if interactive {
        let (cyan, dim, bold, reset) = if color {
            ("\x1b[36m", "\x1b[2m", "\x1b[1m", "\x1b[0m")
        } else {
            ("", "", "", "")
        };
        println!(
            "{bold}{cyan}kodra {KODRA_VERSION}{reset} REPL {dim}({mode}, {jit}) — type .help for commands, .exit to quit{reset}",
            mode = if ts_mode { "TypeScript" } else { "JavaScript" },
            jit = if use_jit { "JIT" } else { "interp" },
        );
    }

    let stdin = io::stdin();
    let mut lines = stdin.lock().lines();
    let mut buf = String::new();

    loop {
        if interactive {
            let prompt = if buf.is_empty() {
                if ts_mode {
                    "kodra(ts)> "
                } else {
                    "kodra> "
                }
            } else {
                "......> "
            };
            print!("{prompt}");
            let _ = io::stdout().flush();
        }

        let Some(line_res) = lines.next() else {
            if !buf.trim().is_empty() {
                turn += 1;
                eval_repl_input(&mut vm, &buf, ts_mode, color, turn);
            }
            if interactive {
                println!();
            }
            break;
        };
        let Ok(line) = line_res else {
            break;
        };

        if buf.is_empty() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if trimmed.starts_with('.') {
                match handle_dot_command(trimmed, &mut vm, &mut ts_mode, use_jit, color, started) {
                    DotOutcome::Continue => continue,
                    DotOutcome::Exit => break,
                }
            }
        }

        if !buf.is_empty() {
            buf.push('\n');
        }
        buf.push_str(&line);

        if is_input_incomplete(&buf, ts_mode) {
            continue;
        }

        turn += 1;
        eval_repl_input(&mut vm, &buf, ts_mode, color, turn);
        buf.clear();
    }

    EXIT_OK
}

enum DotOutcome {
    Continue,
    Exit,
}

fn make_repl_vm(use_jit: bool, ts_mode: bool) -> Vm {
    let mut vm = make_vm(use_jit, false);
    configure_cli_loader(&mut vm, None, ts_mode);
    vm
}

fn handle_dot_command(
    line: &str,
    vm: &mut Vm,
    ts_mode: &mut bool,
    use_jit: bool,
    color: bool,
    started: Instant,
) -> DotOutcome {
    let (cmd, rest) = match line.split_once(char::is_whitespace) {
        Some((c, r)) => (c, r.trim()),
        None => (line, ""),
    };

    match cmd {
        ".exit" | ".quit" => return DotOutcome::Exit,
        ".help" => {
            println!(
                "REPL Commands:\n  \
                 .help           Show this help message\n  \
                 .stats          Display live VM, GC, and JIT statistics\n  \
                 .disasm <expr>  Disassemble expression/statement bytecode with spans\n  \
                 .type <expr>    Inspect runtime value type, class, and object shape\n  \
                 .ts             Toggle TypeScript stripping mode (currently: {})\n  \
                 .reset          Reset VM and JIT state\n  \
                 .exit           Exit the REPL\n\n  \
                 Tip: `_` holds the last evaluated expression result.",
                if *ts_mode { "on" } else { "off" }
            );
        }
        ".stats" => {
            let stats = vm.stats_snapshot();
            println!(
                "{}",
                format_vm_stats_human(&stats, started.elapsed().as_secs_f64() * 1000.0)
            );
        }
        ".ts" => {
            *ts_mode = !*ts_mode;
            configure_cli_loader(vm, None, *ts_mode);
            println!(
                "TypeScript mode: {}",
                if *ts_mode { "ON" } else { "OFF" }
            );
        }
        ".reset" => {
            *vm = make_repl_vm(use_jit, *ts_mode);
            println!("VM and JIT state reset.");
        }
        ".disasm" => {
            if rest.is_empty() {
                eprintln!("Usage: .disasm <expression or statement>");
                return DotOutcome::Continue;
            }
            let mut sources = SourceTable::new();
            let (exec_src, offset_map) = if *ts_mode {
                match strip_typescript(rest) {
                    Ok(o) => (o.code, ts_offset_map(&o.offset_segments)),
                    Err(e) => {
                        let sid = sources.register("<repl>", rest, SourceKind::Repl, None);
                        let d = diag_from_ts_error(&e, sid);
                        eprint!("{}", render_human(&d, &sources, color));
                        return DotOutcome::Continue;
                    }
                }
            } else {
                (rest.to_owned(), None)
            };
            let sid = sources.register("<repl>", rest, SourceKind::Repl, offset_map);
            let mut interner = Interner::new();
            match kodra_parser::parse(&exec_src, &mut interner) {
                Ok(ast) => match kodra_bytecode::compile(&ast, &mut interner) {
                    Ok(mut prog) => {
                        prog.set_source_id(sid);
                        print!(
                            "{}",
                            kodra_bytecode::disassemble_program_with_sources(
                                &prog, &interner, &sources
                            )
                        );
                    }
                    Err(e) => {
                        let d = diag_from_compile_error(&e, sid);
                        eprint!("{}", render_human(&d, &sources, color));
                    }
                },
                Err(e) => {
                    let d = diag_from_parse_error(&e, sid);
                    eprint!("{}", render_human(&d, &sources, color));
                }
            }
        }
        ".type" => {
            if rest.is_empty() {
                eprintln!("Usage: .type <expression>");
                return DotOutcome::Continue;
            }
            let (exec_src, offset_map, original) = if *ts_mode {
                match strip_typescript(rest) {
                    Ok(o) => (o.code, ts_offset_map(&o.offset_segments), Some(rest)),
                    Err(e) => {
                        let sid = vm.sources.register("<repl>", rest, SourceKind::Repl, None);
                        let d = diag_from_ts_error(&e, sid);
                        eprint!("{}", render_human(&d, &vm.sources, color));
                        return DotOutcome::Continue;
                    }
                }
            } else {
                (rest.to_owned(), None, None)
            };
            match vm.eval_with_source(EvalSource {
                filename: "<repl:.type>",
                executable: &exec_src,
                original,
                kind: SourceKind::Repl,
                offset_map,
            }) {
                Ok(val) => {
                    let summary = vm.format_value_summary(val);
                    println!("{} ({})", summary.kind, summary.display);
                }
                Err(e) => {
                    let diag = vm.runtime_error_to_diagnostic(&e);
                    eprint!("{}", render_human(&diag, &vm.sources, color));
                }
            }
        }
        other => {
            eprintln!("Unknown REPL command '{other}'. Type .help for available commands.");
        }
    }
    DotOutcome::Continue
}

fn eval_repl_input(vm: &mut Vm, raw: &str, ts_mode: bool, color: bool, turn: u64) {
    let vname = format!("<repl:{turn}>");
    let (stripped, offset_map, type_hints, transformed) = if ts_mode {
        match strip_typescript(raw) {
            Ok(out) => {
                let hints = convert_ts_type_table(&out.type_table, &mut vm.interner);
                let hints = if hints.is_empty() { None } else { Some(hints) };
                (out.code, ts_offset_map(&out.offset_segments), hints, true)
            }
            Err(e) => {
                let sid = vm.sources.register(&vname, raw, SourceKind::Repl, None);
                let d = diag_from_ts_error(&e, sid);
                eprint!("{}", render_human(&d, &vm.sources, color));
                return;
            }
        }
    } else {
        (raw.to_owned(), None, None, false)
    };

    // Rewrite top-level `let`/`const` declarations to `var` (exact same byte length: `const` -> `var  `)
    // so bindings persist across REPL turns while preserving 1:1 byte offsets for original `.ts` snippets!
    let prepared = rewrite_repl_top_level_decls(&stripped);
    let trimmed = prepared.trim();

    // If the input looks like an object literal `{ a: 1 }`, try evaluating as `({ a: 1 })` first
    let (final_exec, use_original) = if trimmed.starts_with('{') && trimmed.ends_with('}') {
        let wrapped = format!("({trimmed})");
        let mut probe_interner = Interner::new();
        if kodra_parser::parse(&wrapped, &mut probe_interner).is_ok() {
            (wrapped, false)
        } else {
            (prepared, true)
        }
    } else {
        (prepared, true)
    };

    if use_original {
        if let Some(hints) = type_hints {
            vm.set_pending_type_hints(Some(hints));
        }
    }
    let res = vm.eval_with_source(EvalSource {
        filename: &vname,
        executable: &final_exec,
        original: if use_original { Some(raw) } else { None },
        kind: SourceKind::Repl,
        offset_map: if use_original && transformed {
            offset_map
        } else {
            None
        },
    });

    match res {
        Ok(val) => {
            let underscore = vm.interner.intern("_");
            vm.set_global(underscore, val);
            let s = vm.format_value_summary(val);
            let (dim, green, cyan, reset) = if color {
                ("\x1b[2m", "\x1b[32m", "\x1b[36m", "\x1b[0m")
            } else {
                ("", "", "", "")
            };
            match s.kind.as_str() {
                "string" => println!(
                    "{green}{}{reset}",
                    s.json_primitive.as_deref().unwrap_or(&s.display)
                ),
                "number" | "bigint" | "boolean" => println!("{cyan}{}{reset}", s.display),
                "undefined" | "null" => println!("{dim}{}{reset}", s.display),
                _ => println!("{}", s.display),
            }
        }
        Err(e) => {
            let diag = vm.runtime_error_to_diagnostic(&e);
            eprint!("{}", render_human(&diag, &vm.sources, color));
        }
    }
}

/// Parser-accurate multi-line completeness check using Pilar 1's `kodra_parser::classify_input`!
fn is_input_incomplete(src: &str, ts_mode: bool) -> bool {
    let check_src = if ts_mode {
        match strip_typescript(src) {
            Ok(out) => out.code,
            Err(e) => {
                // If TS stripper stopped at EOF on an unterminated block/template/type, keep reading!
                if e.span.end as usize >= src.trim_end().len()
                    || e.message.contains("Unterminated")
                {
                    return true;
                }
                return false;
            }
        }
    } else {
        src.to_owned()
    };

    // Object literal `{ a: 1 }` is complete even though `{` at stmt start parses as block
    let trimmed = check_src.trim();
    if trimmed.starts_with('{') && trimmed.ends_with('}') {
        let wrapped = format!("({trimmed})");
        if matches!(classify_input(&wrapped), InputCompleteness::Complete) {
            return false;
        }
    }

    matches!(classify_input(&check_src), InputCompleteness::Incomplete)
}

/// Rewrite top-level `let` / `const` keywords (at brace/paren/bracket depth 0) to `var` / `var  `
/// (preserving exact byte length 1:1!) so REPL bindings persist across evaluations without shifting spans.
fn rewrite_repl_top_level_decls(src: &str) -> String {
    let mut lex = Lexer::new(src);
    let mut edits: Vec<(usize, usize, &'static str)> = Vec::new();
    let mut depth = 0u32;
    let mut prev_boundary = true;

    loop {
        let Ok(tok) = lex.next_token() else {
            return src.to_owned();
        };
        match tok.kind {
            TokKind::Eof => break,
            TokKind::LBrace | TokKind::LParen | TokKind::LBracket => {
                depth += 1;
                prev_boundary = false;
            }
            TokKind::RBrace | TokKind::RParen | TokKind::RBracket => {
                depth = depth.saturating_sub(1);
                prev_boundary = tok.kind == TokKind::RBrace;
            }
            TokKind::Semi => {
                prev_boundary = true;
            }
            TokKind::Let if depth == 0 && (prev_boundary || tok.line_before) => {
                edits.push((tok.span.start as usize, tok.span.end as usize, "var"));
                prev_boundary = false;
            }
            TokKind::Const if depth == 0 && (prev_boundary || tok.line_before) => {
                edits.push((tok.span.start as usize, tok.span.end as usize, "var  "));
                prev_boundary = false;
            }
            _ => {
                prev_boundary = false;
            }
        }
    }

    if edits.is_empty() {
        return src.to_owned();
    }
    let mut out = String::with_capacity(src.len());
    let mut cursor = 0usize;
    for (s, e, rep) in edits {
        out.push_str(&src[cursor..s]);
        out.push_str(rep);
        cursor = e;
    }
    out.push_str(&src[cursor..]);
    out
}

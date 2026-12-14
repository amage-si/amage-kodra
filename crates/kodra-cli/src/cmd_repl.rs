//! `kodra repl` — Interactive multi-line JavaScript / TypeScript REPL.

use crate::args::{ReplOpts, EXIT_OK, KODRA_VERSION};
use crate::cmd_run::{configure_cli_loader, make_vm};
use crate::diag_bridge::{format_vm_stats_human, summarize_value, CliDiag};
use kodra_ast::Interner;
use kodra_ts::lexer::{Lexer, TokKind};
use kodra_ts::strip_typescript;
use kodra_vm::Vm;
use std::io::{self, BufRead, IsTerminal, Write};
use std::time::Instant;

pub fn cmd_repl(opts: ReplOpts) -> i32 {
    let interactive = io::stdin().is_terminal();
    let mut ts_mode = opts.force_ts;
    let use_jit = opts.use_jit;
    let color = opts.color;

    let mut vm = make_repl_vm(use_jit, ts_mode);
    let started = Instant::now();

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
            // EOF (Ctrl+D)
            if !buf.trim().is_empty() {
                eval_repl_input(&mut vm, &buf, ts_mode, color);
            }
            if interactive {
                println!();
            }
            break;
        };
        let Ok(line) = line_res else {
            break;
        };

        // Handle dot-commands when buffer is empty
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

        eval_repl_input(&mut vm, &buf, ts_mode, color);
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
                 .disasm <expr>  Disassemble expression/statement bytecode\n  \
                 .type <expr>    Inspect runtime value type, tag, and object shape\n  \
                 .ts             Toggle TypeScript stripping mode (currently: {})\n  \
                 .reset          Reset VM and JIT state\n  \
                 .exit           Exit the REPL\n\n  \
                 Tip: `_` holds the last evaluated expression result.",
                if *ts_mode { "on" } else { "off" }
            );
        }
        ".stats" => {
            println!(
                "{}",
                format_vm_stats_human(vm, started.elapsed().as_secs_f64() * 1000.0)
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
            let src = if *ts_mode {
                match strip_typescript(rest) {
                    Ok(o) => o.code,
                    Err(e) => {
                        let d = CliDiag::from_ts_error(&e, "<repl>", rest);
                        eprint!("{}", d.render_human(color));
                        return DotOutcome::Continue;
                    }
                }
            } else {
                rest.to_owned()
            };
            let mut interner = Interner::new();
            match kodra_parser::parse(&src, &mut interner) {
                Ok(ast) => match kodra_bytecode::compile(&ast, &mut interner) {
                    Ok(prog) => print!("{}", kodra_bytecode::disassemble_program(&prog, &interner)),
                    Err(e) => eprintln!("{e}"),
                },
                Err(e) => eprintln!("{e}"),
            }
        }
        ".type" => {
            if rest.is_empty() {
                eprintln!("Usage: .type <expression>");
                return DotOutcome::Continue;
            }
            let src = if *ts_mode {
                match strip_typescript(rest) {
                    Ok(o) => o.code,
                    Err(e) => {
                        let d = CliDiag::from_ts_error(&e, "<repl>", rest);
                        eprint!("{}", d.render_human(color));
                        return DotOutcome::Continue;
                    }
                }
            } else {
                rest.to_owned()
            };
            match vm.eval(&src) {
                Ok(val) => {
                    let s = summarize_value(vm, val);
                    println!("{}", s.detail);
                }
                Err(e) => eprintln!("{e}"),
            }
        }
        other => {
            eprintln!("Unknown REPL command '{other}'. Type .help for available commands.");
        }
    }
    DotOutcome::Continue
}

fn eval_repl_input(vm: &mut Vm, raw: &str, ts_mode: bool, color: bool) {
    let stripped = if ts_mode {
        match strip_typescript(raw) {
            Ok(out) => out.code,
            Err(e) => {
                let d = CliDiag::from_ts_error(&e, "<repl>", raw);
                eprint!("{}", d.render_human(color));
                return;
            }
        }
    } else {
        raw.to_owned()
    };

    // Rewrite top-level `let`/`const` declarations to `var` so bindings persist cleanly across REPL turns
    let prepared = rewrite_repl_top_level_decls(&stripped);

    // If the input looks like an object literal `{ a: 1 }`, try evaluating as `({ a: 1 })` first
    let trimmed = prepared.trim();
    let res = if trimmed.starts_with('{') && trimmed.ends_with('}') {
        let wrapped = format!("({trimmed})");
        let mut probe_interner = Interner::new();
        if kodra_parser::parse(&wrapped, &mut probe_interner).is_ok() {
            vm.eval(&wrapped)
        } else {
            vm.eval(&prepared)
        }
    } else {
        vm.eval(&prepared)
    };

    match res {
        Ok(val) => {
            let underscore = vm.interner.intern("_");
            vm.set_global(underscore, val);
            let s = summarize_value(vm, val);
            let (dim, green, cyan, reset) = if color {
                ("\x1b[2m", "\x1b[32m", "\x1b[36m", "\x1b[0m")
            } else {
                ("", "", "", "")
            };
            match s.type_tag {
                "string" => println!("{green}{}{reset}", s.json_primitive.as_deref().unwrap_or(&s.display)),
                "number" | "bigint" | "boolean" => println!("{cyan}{}{reset}", s.display),
                "undefined" | "null" => println!("{dim}{}{reset}", s.display),
                _ => println!("{}", s.display),
            }
        }
        Err(e) => {
            let (red, reset) = if color { ("\x1b[31m", "\x1b[0m") } else { ("", "") };
            eprintln!("{red}{e}{reset}");
        }
    }
}

/// Detect whether REPL input is structurally incomplete (unclosed delimiters, trailing
/// operator, or incomplete parse at EOF). After merging Pilar 1, this delegates directly
/// to `kodra_parser::classify_input(src)`.
fn is_input_incomplete(src: &str, ts_mode: bool) -> bool {
    // First check lexical delimiter balance (respecting strings, templates, comments)
    let mut lex = Lexer::new(src);
    let mut parens = 0i32;
    let mut braces = 0i32;
    let mut brackets = 0i32;
    let mut last_kind = TokKind::Eof;

    loop {
        match lex.next_token() {
            Ok(tok) => {
                if tok.kind == TokKind::Eof {
                    break;
                }
                match tok.kind {
                    TokKind::LParen => parens += 1,
                    TokKind::RParen => parens -= 1,
                    TokKind::LBrace => braces += 1,
                    TokKind::RBrace => braces -= 1,
                    TokKind::LBracket => brackets += 1,
                    TokKind::RBracket => brackets -= 1,
                    TokKind::TemplateHead => {
                        // Incomplete template literal until closed
                        braces += 1;
                    }
                    _ => {}
                }
                last_kind = tok.kind;
            }
            Err(e) => {
                // Unterminated template or block comment -> keep reading lines
                if e.message.contains("Unterminated template")
                    || e.message.contains("Unterminated block comment")
                {
                    return true;
                }
                return false;
            }
        }
    }

    if parens > 0 || braces > 0 || brackets > 0 {
        return true;
    }

    // Trailing continuation operator (e.g. `1 +`, `const x =`, `x =>`)
    if matches!(
        last_kind,
        TokKind::Assign
            | TokKind::Arrow
            | TokKind::Plus
            | TokKind::Minus
            | TokKind::Star
            | TokKind::Slash
            | TokKind::And
            | TokKind::Or
            | TokKind::Nullish
            | TokKind::Comma
            | TokKind::Dot
            | TokKind::Question
    ) {
        return true;
    }

    let _ = ts_mode;
    false
}

/// Rewrite top-level `let` / `const` keywords (at brace/paren/bracket depth 0) to `var`
/// so REPL bindings persist across evaluations and can be interactively redefined.
fn rewrite_repl_top_level_decls(src: &str) -> String {
    let mut lex = Lexer::new(src);
    let mut edits: Vec<(usize, usize)> = Vec::new();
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
            TokKind::Let | TokKind::Const if depth == 0 && (prev_boundary || tok.line_before) => {
                edits.push((tok.span.start as usize, tok.span.end as usize));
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
    for (s, e) in edits {
        out.push_str(&src[cursor..s]);
        out.push_str("var");
        cursor = e;
    }
    out.push_str(&src[cursor..]);
    out
}

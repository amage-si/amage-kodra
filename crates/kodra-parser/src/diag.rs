//! Cold-path parser diagnostics enrichment: human token names, unclosed delimiter tracking,
//! TypeScript-in-JS hints, and parser-accurate REPL input completeness classification.

use crate::{parse, ParseError};
use kodra_ast::{Interner, Span};
use kodra_diag::codes;
use kodra_lexer::{Lexer, TokenKind};

/// Format a `TokenKind` in clear, human-readable prose (never Rust `Debug` like `RParen` or `Ident(Atom(42))`).
pub fn describe_token(kind: &TokenKind, interner: &Interner) -> String {
    match kind {
        TokenKind::Eof => "end of input".to_owned(),
        TokenKind::Int(n) => format!("number '{n}'"),
        TokenKind::Float(f) => format!("number '{f}'"),
        TokenKind::BigInt(s) => format!("BigInt '{s}n'"),
        TokenKind::Str(_) => "string literal".to_owned(),
        TokenKind::TemplateNoSub(_)
        | TokenKind::TemplateHead(_)
        | TokenKind::TemplateMid(_)
        | TokenKind::TemplateTail(_) => "template literal".to_owned(),
        TokenKind::RegExp(_, _) => "regular expression literal".to_owned(),
        TokenKind::Ident(atom) => format!("identifier '{}'", interner.resolve(*atom)),
        TokenKind::PrivateIdent(atom) => format!("private identifier '{}'", interner.resolve(*atom)),

        TokenKind::Await => "'await'".to_owned(),
        TokenKind::Break => "'break'".to_owned(),
        TokenKind::Case => "'case'".to_owned(),
        TokenKind::Catch => "'catch'".to_owned(),
        TokenKind::Class => "'class'".to_owned(),
        TokenKind::Const => "'const'".to_owned(),
        TokenKind::Continue => "'continue'".to_owned(),
        TokenKind::Debugger => "'debugger'".to_owned(),
        TokenKind::Default => "'default'".to_owned(),
        TokenKind::Delete => "'delete'".to_owned(),
        TokenKind::Do => "'do'".to_owned(),
        TokenKind::Else => "'else'".to_owned(),
        TokenKind::Export => "'export'".to_owned(),
        TokenKind::Extends => "'extends'".to_owned(),
        TokenKind::False => "'false'".to_owned(),
        TokenKind::Finally => "'finally'".to_owned(),
        TokenKind::For => "'for'".to_owned(),
        TokenKind::Function => "'function'".to_owned(),
        TokenKind::If => "'if'".to_owned(),
        TokenKind::Import => "'import'".to_owned(),
        TokenKind::In => "'in'".to_owned(),
        TokenKind::Instanceof => "'instanceof'".to_owned(),
        TokenKind::Let => "'let'".to_owned(),
        TokenKind::New => "'new'".to_owned(),
        TokenKind::Null => "'null'".to_owned(),
        TokenKind::Return => "'return'".to_owned(),
        TokenKind::Super => "'super'".to_owned(),
        TokenKind::Switch => "'switch'".to_owned(),
        TokenKind::This => "'this'".to_owned(),
        TokenKind::Throw => "'throw'".to_owned(),
        TokenKind::True => "'true'".to_owned(),
        TokenKind::Try => "'try'".to_owned(),
        TokenKind::Typeof => "'typeof'".to_owned(),
        TokenKind::Var => "'var'".to_owned(),
        TokenKind::Void => "'void'".to_owned(),
        TokenKind::While => "'while'".to_owned(),
        TokenKind::With => "'with'".to_owned(),
        TokenKind::Yield => "'yield'".to_owned(),

        TokenKind::LParen => "'('".to_owned(),
        TokenKind::RParen => "')'".to_owned(),
        TokenKind::LBrace => "'{'".to_owned(),
        TokenKind::RBrace => "'}'".to_owned(),
        TokenKind::LBracket => "'['".to_owned(),
        TokenKind::RBracket => "']'".to_owned(),
        TokenKind::Dot => "'.'".to_owned(),
        TokenKind::DotDotDot => "'...'".to_owned(),
        TokenKind::Semi => "';'".to_owned(),
        TokenKind::Comma => "','".to_owned(),
        TokenKind::Colon => "':'".to_owned(),
        TokenKind::Question => "'?'".to_owned(),
        TokenKind::QuestionDot => "'?.'".to_owned(),
        TokenKind::Nullish => "'??'".to_owned(),
        TokenKind::NullishAssign => "'??='".to_owned(),
        TokenKind::Arrow => "'=>'".to_owned(),

        TokenKind::Plus => "'+'".to_owned(),
        TokenKind::Minus => "'-'".to_owned(),
        TokenKind::Star => "'*'".to_owned(),
        TokenKind::Slash => "'/'".to_owned(),
        TokenKind::Percent => "'%'".to_owned(),
        TokenKind::StarStar => "'**'".to_owned(),
        TokenKind::PlusPlus => "'++'".to_owned(),
        TokenKind::MinusMinus => "'--'".to_owned(),

        TokenKind::Lt => "'<'".to_owned(),
        TokenKind::Lte => "'<='".to_owned(),
        TokenKind::Gt => "'>'".to_owned(),
        TokenKind::Gte => "'>='".to_owned(),
        TokenKind::EqEq => "'=='".to_owned(),
        TokenKind::NotEq => "'!='".to_owned(),
        TokenKind::StrictEq => "'==='".to_owned(),
        TokenKind::StrictNotEq => "'!=='".to_owned(),

        TokenKind::Shl => "'<<'".to_owned(),
        TokenKind::Shr => "'>>'".to_owned(),
        TokenKind::Ushr => "'>>>'".to_owned(),
        TokenKind::Amp => "'&'".to_owned(),
        TokenKind::Pipe => "'|'".to_owned(),
        TokenKind::Caret => "'^'".to_owned(),
        TokenKind::Tilde => "'~'".to_owned(),
        TokenKind::Bang => "'!'".to_owned(),
        TokenKind::And => "'&&'".to_owned(),
        TokenKind::Or => "'||'".to_owned(),

        TokenKind::Assign => "'='".to_owned(),
        TokenKind::PlusAssign => "'+='".to_owned(),
        TokenKind::MinusAssign => "'-='".to_owned(),
        TokenKind::StarAssign => "'*='".to_owned(),
        TokenKind::SlashAssign => "'/='".to_owned(),
        TokenKind::PercentAssign => "'%='".to_owned(),
        TokenKind::StarStarAssign => "'**='".to_owned(),
        TokenKind::ShlAssign => "'<<='".to_owned(),
        TokenKind::ShrAssign => "'>>='".to_owned(),
        TokenKind::UshrAssign => "'>>>='".to_owned(),
        TokenKind::AmpAssign => "'&='".to_owned(),
        TokenKind::PipeAssign => "'|='".to_owned(),
        TokenKind::CaretAssign => "'^='".to_owned(),
        TokenKind::AndAssign => "'&&='".to_owned(),
        TokenKind::OrAssign => "'||='".to_owned(),
    }
}

/// Cold-path error enrichment executed ONLY when parsing fails (zero cost on valid code).
#[cold]
pub fn enrich_parse_error(src: &str, mut err: ParseError) -> ParseError {
    // 1. Preserve already-classified lex errors (`KODRA_E1000`)
    if err.code == codes::E1000_LEX_ERROR {
        if err.hint.is_none() && err.message.to_ascii_lowercase().contains("unterminated") {
            err.hint = Some("Close the unterminated literal or comment.".to_owned());
        }
        return err;
    }

    // 2. Scan tokens up to the failure point to inspect open delimiters & TypeScript hints
    let mut interner = Interner::new();
    let mut lexer = Lexer::new(src);
    let mut open_delims: Vec<(char, Span)> = Vec::new();
    let mut recent: Vec<(TokenKind, Span)> = Vec::new();
    let limit = err.span.start;

    loop {
        let Ok(tok) = lexer.next_token(&mut interner) else {
            break;
        };
        if tok.kind == TokenKind::Eof {
            break;
        }
        if tok.span.start >= limit {
            recent.push((tok.kind, tok.span));
            // Grab up to 2 more lookahead tokens for TS pattern detection
            for _ in 0..2 {
                if let Ok(next) = lexer.next_token(&mut interner) {
                    if next.kind == TokenKind::Eof {
                        break;
                    }
                    recent.push((next.kind, next.span));
                } else {
                    break;
                }
            }
            break;
        }
        match tok.kind {
            TokenKind::LParen => open_delims.push(('(', tok.span)),
            TokenKind::LBrace => open_delims.push(('{', tok.span)),
            TokenKind::LBracket => open_delims.push(('[', tok.span)),
            TokenKind::RParen => {
                if open_delims.last().is_some_and(|(c, _)| *c == '(') {
                    open_delims.pop();
                }
            }
            TokenKind::RBrace => {
                if open_delims.last().is_some_and(|(c, _)| *c == '{') {
                    open_delims.pop();
                }
            }
            TokenKind::RBracket => {
                if open_delims.last().is_some_and(|(c, _)| *c == '[') {
                    open_delims.pop();
                }
            }
            _ => {}
        }
        if recent.len() >= 6 {
            recent.remove(0);
        }
        recent.push((tok.kind, tok.span));
    }

    // 3. Detect obvious TypeScript syntax in plain JavaScript mode
    if err.hint.is_none() && looks_like_typescript(&recent, &interner, &err.message) {
        err.code = codes::E1004_TS_SYNTAX_IN_JS;
        err.hint = Some(
            "This looks like TypeScript syntax. Rename the file to `.ts`/`.mts` or pass `--ts`."
                .to_owned(),
        );
        return err;
    }

    // 4. Unclosed delimiter attribution (secondary span pointing to the opening `{`, `(`, or `[`)
    let wants_close = err.message.contains("Expected ')'")
        || err.message.contains("Expected '}'")
        || err.message.contains("Expected ']'")
        || err.message.contains("end of input");
    if wants_close && err.secondary_span.is_none() {
        let wanted_open = if err.message.contains("Expected ')'") {
            Some('(')
        } else if err.message.contains("Expected '}'") {
            Some('{')
        } else if err.message.contains("Expected ']'") {
            Some('[')
        } else {
            open_delims.last().map(|(c, _)| *c)
        };
        if let Some(open_ch) = wanted_open {
            if let Some(&(_, open_span)) = open_delims.iter().rev().find(|(c, _)| *c == open_ch) {
                err.code = codes::E1002_UNCLOSED_DELIMITER;
                err.secondary_span =
                    Some((open_span, format!("unclosed '{open_ch}' opened here")));
                if err.hint.is_none() {
                    let close_ch = match open_ch {
                        '(' => ')',
                        '{' => '}',
                        _ => ']',
                    };
                    err.hint = Some(format!(
                        "Add a matching '{close_ch}' to close '{open_ch}'."
                    ));
                }
                return err;
            }
        }
    }

    // 5. Early semantic error classification (`KODRA_E1003`)
    if err.code == codes::E1001_UNEXPECTED_TOKEN && is_early_error_message(&err.message) {
        err.code = codes::E1003_EARLY_ERROR;
    }

    err
}

fn looks_like_typescript(
    recent: &[(TokenKind, Span)],
    interner: &Interner,
    msg: &str,
) -> bool {
    let is_kw = |idx: usize, name: &str| -> bool {
        matches!(
            recent.get(idx).map(|(k, _)| k),
            Some(TokenKind::Ident(a)) if interner.resolve(*a) == name
        )
    };
    let is_ident = |idx: usize| -> bool {
        matches!(recent.get(idx).map(|(k, _)| k), Some(TokenKind::Ident(_)))
    };

    for i in 0..recent.len() {
        // `interface Foo {` or `interface Foo extends`
        if is_kw(i, "interface") && is_ident(i + 1) {
            if matches!(
                recent.get(i + 2).map(|(k, _)| k),
                Some(TokenKind::LBrace | TokenKind::Lt | TokenKind::Extends)
            ) {
                return true;
            }
        }
        // `type Foo =` or `type Foo<T> =`
        if is_kw(i, "type") && is_ident(i + 1) {
            if matches!(
                recent.get(i + 2).map(|(k, _)| k),
                Some(TokenKind::Assign | TokenKind::Lt)
            ) {
                return true;
            }
        }
        // `enum Foo {`
        if is_kw(i, "enum") && is_ident(i + 1) {
            if matches!(recent.get(i + 2).map(|(k, _)| k), Some(TokenKind::LBrace)) {
                return true;
            }
        }
        // `declare const|let|var|function|class|type|interface`
        if is_kw(i, "declare")
            && matches!(
                recent.get(i + 1).map(|(k, _)| k),
                Some(
                    TokenKind::Const
                        | TokenKind::Let
                        | TokenKind::Var
                        | TokenKind::Function
                        | TokenKind::Class
                )
            )
        {
            return true;
        }
        // `const x: Type` / `let x: Type` / `(x: Type)`
        if matches!(
            recent.get(i).map(|(k, _)| k),
            Some(TokenKind::Const | TokenKind::Let | TokenKind::Var | TokenKind::LParen | TokenKind::Comma)
        ) && is_ident(i + 1)
            && matches!(recent.get(i + 2).map(|(k, _)| k), Some(TokenKind::Colon))
        {
            return true;
        }
        // `x as Type` / `x satisfies Type`
        if (is_kw(i, "as") || is_kw(i, "satisfies"))
            && i > 0
            && matches!(
                recent.get(i + 1).map(|(k, _)| k),
                Some(TokenKind::Ident(_) | TokenKind::Const | TokenKind::LBrace | TokenKind::LParen)
            )
        {
            return true;
        }
    }

    msg.contains("Expected '='") && recent.iter().any(|(k, _)| *k == TokenKind::Colon)
}

fn is_early_error_message(msg: &str) -> bool {
    msg.contains("strict mode")
        || msg.contains("Duplicate")
        || msg.contains("already been declared")
        || msg.contains("Illegal")
        || msg.contains("Private field")
        || msg.contains("reserved word")
        || msg.contains("Cannot use 'super'")
        || msg.contains("Cannot use 'import.meta'")
        || msg.contains("Const declaration")
        || msg.contains("Octal")
        || msg.contains("More than one default")
}

/// Parser-accurate REPL input completeness classification (no fragile `{`/`}` counting).
#[derive(Debug, Clone)]
pub enum InputCompleteness {
    /// Valid, complete JS script ready for evaluation.
    Complete,
    /// Input ended mid-construct (unclosed delimiter, template, block comment, or trailing operator).
    Incomplete,
    /// Definite syntax error that cannot be fixed by appending more lines.
    Invalid(ParseError),
}

/// Classify whether REPL input is complete, incomplete (needs continuation lines), or invalid.
pub fn classify_input(src: &str) -> InputCompleteness {
    let trimmed = src.trim();
    if trimmed.is_empty() {
        return InputCompleteness::Complete;
    }

    let mut interner = Interner::new();
    match parse(src, &mut interner) {
        Ok(_) => InputCompleteness::Complete,
        Err(err) => {
            if is_incomplete_error(src, &err) {
                InputCompleteness::Incomplete
            } else {
                InputCompleteness::Invalid(err)
            }
        }
    }
}

fn is_incomplete_error(src: &str, err: &ParseError) -> bool {
    // 1. Unterminated multiline literal/comment from lexer
    if err.code == codes::E1000_LEX_ERROR {
        let lower = err.message.to_ascii_lowercase();
        if lower.contains("unterminated template")
            || lower.contains("unterminated block comment")
            || lower.contains("unterminated comment")
        {
            return true;
        }
        return false;
    }

    // 2. Unclosed delimiter at EOF
    if err.code == codes::E1002_UNCLOSED_DELIMITER && err.span.start as usize >= src.trim_end().len()
    {
        return true;
    }

    // 3. Error right at EOF (e.g., `const x =`, `function f()`, `a +`, `if (x)`, `obj.`)
    if err.span.start as usize >= src.trim_end().len() {
        return err.message.contains("end of input")
            || err.message.contains("Expected")
            || err.message.contains("Unexpected");
    }

    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn human_token_names_and_unclosed_delimiter() {
        let mut interner = Interner::new();
        let err = parse("function f(a, b {\n  return a + b;\n}", &mut interner).unwrap_err();
        assert!(!err.message.contains("RParen"), "got: {}", err.message);
        assert!(err.message.contains("')'"), "got: {}", err.message);
        assert_eq!(err.code, codes::E1002_UNCLOSED_DELIMITER);
        let (open_sp, label) = err.secondary_span.expect("expected opening paren secondary span");
        assert_eq!(open_sp.start, 10);
        assert!(label.contains("'('"));
    }

    #[test]
    fn typescript_syntax_in_js_hint() {
        for sample in [
            "const count: number = 42;",
            "interface User { id: number }",
            "type ID = string;",
        ] {
            let mut interner = Interner::new();
            let err = parse(sample, &mut interner).unwrap_err();
            assert_eq!(err.code, codes::E1004_TS_SYNTAX_IN_JS, "sample: {sample}, err: {err:?}");
            assert!(err.hint.as_deref().unwrap_or("").contains("--ts"));
        }
    }

    #[test]
    fn classify_input_for_repl() {
        assert!(matches!(classify_input("1 + 2"), InputCompleteness::Complete));
        assert!(matches!(classify_input("   "), InputCompleteness::Complete));
        assert!(matches!(classify_input("function f() {"), InputCompleteness::Incomplete));
        assert!(matches!(classify_input("const x = (1 +"), InputCompleteness::Incomplete));
        assert!(matches!(classify_input("const s = `hello"), InputCompleteness::Incomplete));
        assert!(matches!(classify_input("const = ;"), InputCompleteness::Invalid(_)));
    }
}

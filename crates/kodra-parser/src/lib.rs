pub mod diag;
pub use diag::{classify_input, describe_token, InputCompleteness};

use kodra_ast::*;
use kodra_diag::codes;
use kodra_lexer::{LexError, Lexer, Token, TokenKind};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone)]
pub struct ParseError {
    pub message: String,
    pub span: Span,
    pub code: &'static str,
    pub hint: Option<String>,
    pub secondary_span: Option<(Span, String)>,
}

impl Default for ParseError {
    fn default() -> Self {
        Self {
            message: String::new(),
            span: Span::NONE,
            code: codes::E1001_UNEXPECTED_TOKEN,
            hint: None,
            secondary_span: None,
        }
    }
}

impl ParseError {
    pub fn new(message: impl Into<String>, span: Span) -> Self {
        Self {
            message: message.into(),
            span,
            code: codes::E1001_UNEXPECTED_TOKEN,
            hint: None,
            secondary_span: None,
        }
    }
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SyntaxError at {}..{}: {}", self.span.start, self.span.end, self.message)
    }
}

impl std::error::Error for ParseError {}

impl From<LexError> for ParseError {
    fn from(e: LexError) -> Self {
        Self {
            message: e.message,
            span: e.span,
            code: codes::E1000_LEX_ERROR,
            hint: None,
            secondary_span: None,
        }
    }
}

pub fn parse(src: &str, interner: &mut Interner) -> Result<Program, ParseError> {
    let mut parser = Parser::new(src, interner).map_err(|e| diag::enrich_parse_error(src, e))?;
    parser
        .parse_program()
        .map_err(|e| diag::enrich_parse_error(src, e))
}

pub fn parse_module(src: &str, interner: &mut Interner) -> Result<Program, ParseError> {
    let mut parser =
        Parser::new_module(src, interner).map_err(|e| diag::enrich_parse_error(src, e))?;
    parser
        .parse_module_program()
        .map_err(|e| diag::enrich_parse_error(src, e))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PrivDeclKind {
    Field,
    Method,
    Getter,
    Setter,
    GetterSetter,
}

#[derive(Clone, Default)]
struct ClassPrivScope {
    declared: HashMap<Atom, (bool, PrivDeclKind)>,
    referenced: Vec<(Atom, Span)>,
}

const MAX_PARSE_DEPTH: u32 = 512;

pub struct Parser<'a> {
    lexer: Lexer<'a>,
    interner: &'a mut Interner,
    cur: Token,
    prev_end: u32,
    depth: u32,
    is_module: bool,
    strict: bool,
    in_async: bool,
    in_generator: bool,
    in_function: bool,
    in_loop: u32,
    in_switch: u32,
    disallow_await_expr: bool,
    disallow_yield_expr: bool,
    disallow_await_ident: bool,
    allow_super_call: bool,
    allow_super_prop: bool,
    in_class_field_init: bool,
    labels: Vec<(Atom, bool)>,
    priv_scopes: Vec<ClassPrivScope>,
}

#[derive(Clone)]
struct Checkpoint {
    lexer_pos: usize,
    cur: Token,
    prev_end: u32,
    strict: bool,
    in_async: bool,
    in_generator: bool,
    in_function: bool,
    in_loop: u32,
    in_switch: u32,
    disallow_await_expr: bool,
    disallow_yield_expr: bool,
    disallow_await_ident: bool,
    allow_super_call: bool,
    allow_super_prop: bool,
    in_class_field_init: bool,
    priv_ref_lens: Vec<usize>,
}

impl<'a> Parser<'a> {
    pub fn new(src: &'a str, interner: &'a mut Interner) -> Result<Self, ParseError> {
        let mut lexer = Lexer::new(src);
        let cur = lexer.next_token(interner)?;
        Ok(Self {
            lexer,
            interner,
            cur,
            prev_end: 0,
            depth: 0,
            is_module: false,
            strict: false,
            in_async: false,
            in_generator: false,
            in_function: false,
            in_loop: 0,
            in_switch: 0,
            disallow_await_expr: false,
            disallow_yield_expr: false,
            disallow_await_ident: false,
            allow_super_call: false,
            allow_super_prop: false,
            in_class_field_init: false,
            labels: Vec::new(),
            priv_scopes: Vec::new(),
        })
    }

    pub fn new_module(src: &'a str, interner: &'a mut Interner) -> Result<Self, ParseError> {
        let mut lexer = Lexer::new_module(src);
        let cur = lexer.next_token(interner)?;
        Ok(Self {
            lexer,
            interner,
            cur,
            prev_end: 0,
            depth: 0,
            is_module: true,
            strict: true,
            in_async: true, // Enables top-level `await` & disallows `await` as module-level identifier
            in_generator: false,
            in_function: false,
            in_loop: 0,
            in_switch: 0,
            disallow_await_expr: false,
            disallow_yield_expr: false,
            disallow_await_ident: false,
            allow_super_call: false,
            allow_super_prop: false,
            in_class_field_init: false,
            labels: Vec::new(),
            priv_scopes: Vec::new(),
        })
    }

    #[inline]
    fn with_depth<T>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<T, ParseError>,
    ) -> Result<T, ParseError> {
        if self.depth >= MAX_PARSE_DEPTH {
            return Err(ParseError::new(
                "Maximum parser recursion depth exceeded",
                self.cur.span,
            ));
        }
        self.depth += 1;
        let res = f(self);
        self.depth -= 1;
        res
    }

    #[inline]
    fn checkpoint(&self) -> Checkpoint {
        Checkpoint {
            lexer_pos: self.lexer.pos(),
            cur: self.cur.clone(),
            prev_end: self.prev_end,
            strict: self.strict,
            in_async: self.in_async,
            in_generator: self.in_generator,
            in_function: self.in_function,
            in_loop: self.in_loop,
            in_switch: self.in_switch,
            disallow_await_expr: self.disallow_await_expr,
            disallow_yield_expr: self.disallow_yield_expr,
            disallow_await_ident: self.disallow_await_ident,
            allow_super_call: self.allow_super_call,
            allow_super_prop: self.allow_super_prop,
            in_class_field_init: self.in_class_field_init,
            priv_ref_lens: self.priv_scopes.iter().map(|s| s.referenced.len()).collect(),
        }
    }

    #[inline]
    fn restore(&mut self, cp: Checkpoint) {
        self.lexer.set_pos(cp.lexer_pos);
        self.cur = cp.cur;
        self.prev_end = cp.prev_end;
        self.strict = cp.strict;
        self.in_async = cp.in_async;
        self.in_generator = cp.in_generator;
        self.in_function = cp.in_function;
        self.in_loop = cp.in_loop;
        self.in_switch = cp.in_switch;
        self.disallow_await_expr = cp.disallow_await_expr;
        self.disallow_yield_expr = cp.disallow_yield_expr;
        self.disallow_await_ident = cp.disallow_await_ident;
        self.allow_super_call = cp.allow_super_call;
        self.allow_super_prop = cp.allow_super_prop;
        self.in_class_field_init = cp.in_class_field_init;
        for (scope, len) in self.priv_scopes.iter_mut().zip(cp.priv_ref_lens) {
            scope.referenced.truncate(len);
        }
    }

    fn bump(&mut self) -> Result<Token, ParseError> {
        let next = self.lexer.next_token(self.interner)?;
        let old = std::mem::replace(&mut self.cur, next);
        self.prev_end = old.span.end;
        Ok(old)
    }

    fn eat(&mut self, kind: &TokenKind) -> Result<bool, ParseError> {
        if &self.cur.kind == kind {
            self.bump()?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn expect(&mut self, kind: &TokenKind) -> Result<Token, ParseError> {
        if &self.cur.kind == kind {
            self.bump()
        } else {
            Err(ParseError::new(
                format!(
                    "Expected {}, got {}",
                    describe_token(kind, self.interner),
                    describe_token(&self.cur.kind, self.interner)
                ),
                self.cur.span,
            ))
        }
    }

    fn eat_semi(&mut self) -> Result<(), ParseError> {
        if self.cur.kind == TokenKind::Semi {
            self.bump()?;
            return Ok(());
        }
        if self.cur.line_before
            || matches!(self.cur.kind, TokenKind::RBrace | TokenKind::Eof)
        {
            return Ok(());
        }
        Err(ParseError::new(
            format!(
                "Expected ';' before {}",
                describe_token(&self.cur.kind, self.interner)
            ),
            self.cur.span,
        ))
    }

    fn is_contextual(&self, name: &str) -> bool {
        if self.cur.escaped {
            return false;
        }
        if let TokenKind::Ident(atom) = self.cur.kind {
            self.interner.resolve(atom) == name
        } else {
            false
        }
    }

    fn record_private_ref(&mut self, atom: Atom, span: Span) -> Result<(), ParseError> {
        if let Some(scope) = self.priv_scopes.last_mut() {
            scope.referenced.push((atom, span));
            Ok(())
        } else {
            Err(ParseError {
                message: format!(
                    "Private field '{}' must be declared in an enclosing class",
                    self.interner.resolve(atom)
                ),
                span,
                ..ParseError::default()
            })
        }
    }

    fn check_ident_name(
        &self,
        atom: Atom,
        span: Span,
        is_binding: bool,
    ) -> Result<(), ParseError> {
        let s = self.interner.resolve(atom);
        if is_always_reserved_word(s) {
            return Err(ParseError {
                message: format!("Unexpected reserved word '{s}'"),
                span,
                ..ParseError::default()
            });
        }
        if s == "await" && (self.in_async || self.disallow_await_ident) {
            return Err(ParseError {
                message: "Cannot use 'await' as identifier here".into(),
                span,
                ..ParseError::default()
            });
        }
        if s == "yield" && (self.in_generator || self.strict) {
            return Err(ParseError {
                message: "Cannot use 'yield' as identifier in generator or strict mode".into(),
                span,
                ..ParseError::default()
            });
        }
        if self.strict {
            if is_strict_reserved_word(s) {
                return Err(ParseError {
                    message: format!("Unexpected strict mode reserved word '{s}'"),
                    span,
                    ..ParseError::default()
                });
            }
            if is_binding && (s == "eval" || s == "arguments") {
                return Err(ParseError {
                    message: format!("Unexpected '{s}' in strict mode"),
                    span,
                    ..ParseError::default()
                });
            }
        }
        Ok(())
    }

    /// Consume an identifier or keyword as a property/method name.
    fn expect_prop_atom(&mut self) -> Result<(Atom, Span), ParseError> {
        let tok = self.bump()?;
        let atom = match tok.kind {
            TokenKind::Ident(a) => a,
            TokenKind::Await => self.interner.intern("await"),
            TokenKind::Break => self.interner.intern("break"),
            TokenKind::Case => self.interner.intern("case"),
            TokenKind::Catch => atoms::CATCH,
            TokenKind::Class => self.interner.intern("class"),
            TokenKind::Const => self.interner.intern("const"),
            TokenKind::Continue => self.interner.intern("continue"),
            TokenKind::Debugger => self.interner.intern("debugger"),
            TokenKind::Default => atoms::DEFAULT,
            TokenKind::Delete => atoms::DELETE,
            TokenKind::Do => self.interner.intern("do"),
            TokenKind::Else => self.interner.intern("else"),
            TokenKind::Export => self.interner.intern("export"),
            TokenKind::Extends => self.interner.intern("extends"),
            TokenKind::False => self.interner.intern("false"),
            TokenKind::Finally => atoms::FINALLY,
            TokenKind::For => self.interner.intern("for"),
            TokenKind::Function => self.interner.intern("function"),
            TokenKind::If => self.interner.intern("if"),
            TokenKind::Import => self.interner.intern("import"),
            TokenKind::In => self.interner.intern("in"),
            TokenKind::Instanceof => self.interner.intern("instanceof"),
            TokenKind::Let => self.interner.intern("let"),
            TokenKind::New => self.interner.intern("new"),
            TokenKind::Null => self.interner.intern("null"),
            TokenKind::Return => self.interner.intern("return"),
            TokenKind::Super => self.interner.intern("super"),
            TokenKind::Switch => self.interner.intern("switch"),
            TokenKind::This => self.interner.intern("this"),
            TokenKind::Throw => self.interner.intern("throw"),
            TokenKind::True => self.interner.intern("true"),
            TokenKind::Try => self.interner.intern("try"),
            TokenKind::Typeof => self.interner.intern("typeof"),
            TokenKind::Var => self.interner.intern("var"),
            TokenKind::Void => self.interner.intern("void"),
            TokenKind::While => self.interner.intern("while"),
            TokenKind::With => self.interner.intern("with"),
            TokenKind::Yield => self.interner.intern("yield"),
            other => {
                return Err(ParseError::new(
                    format!(
                        "Expected property name, got {}",
                        describe_token(&other, self.interner)
                    ),
                    tok.span,
                ));
            }
        };
        Ok((atom, tok.span))
    }

    fn is_ident_like(&self) -> bool {
        match self.cur.kind {
            TokenKind::Ident(_) => true,
            TokenKind::Let => !self.strict,
            TokenKind::Await => !self.in_async && !self.disallow_await_ident,
            TokenKind::Yield => !self.in_generator && !self.strict,
            _ => false,
        }
    }

    fn expect_ident(&mut self) -> Result<(Atom, Span), ParseError> {
        self.expect_ident_inner(false)
    }

    fn expect_binding_ident(&mut self) -> Result<(Atom, Span), ParseError> {
        self.expect_ident_inner(true)
    }

    fn expect_ident_inner(&mut self, is_binding: bool) -> Result<(Atom, Span), ParseError> {
        let tok = self.bump()?;
        match tok.kind {
            TokenKind::Ident(a) => {
                self.check_ident_name(a, tok.span, is_binding)?;
                Ok((a, tok.span))
            }
            TokenKind::Let => {
                if self.strict {
                    return Err(ParseError {
                        message: "Unexpected strict mode reserved word 'let'".into(),
                        span: tok.span,
                        ..ParseError::default()
                    });
                }
                Ok((self.interner.intern("let"), tok.span))
            }
            TokenKind::Await if !self.in_async && !self.disallow_await_ident => {
                Ok((self.interner.intern("await"), tok.span))
            }
            TokenKind::Yield if !self.in_generator && !self.strict => {
                Ok((self.interner.intern("yield"), tok.span))
            }
            other => Err(ParseError::new(
                format!(
                    "Expected identifier, got {}",
                    describe_token(&other, self.interner)
                ),
                tok.span,
            )),
        }
    }

    fn parse_directive_prologue(
        &mut self,
        stmts: &mut Vec<Stmt>,
    ) -> Result<(bool, Option<Span>), ParseError> {
        let mut found_strict = false;
        let mut octal_span = None;
        while let TokenKind::Str(s) = self.cur.kind.clone() {
            let tok_span = self.cur.span;
            let tok_escaped = self.cur.escaped;
            let tok_octal = self.cur.legacy_octal;
            let cp = self.checkpoint();
            self.bump()?;
            let continues_expr = matches!(
                self.cur.kind,
                TokenKind::In
                    | TokenKind::Instanceof
                    | TokenKind::Dot
                    | TokenKind::QuestionDot
                    | TokenKind::LBracket
                    | TokenKind::LParen
                    | TokenKind::Question
                    | TokenKind::Comma
                    | TokenKind::Plus
                    | TokenKind::Minus
                    | TokenKind::Star
                    | TokenKind::Slash
                    | TokenKind::Percent
                    | TokenKind::StarStar
                    | TokenKind::EqEq
                    | TokenKind::NotEq
                    | TokenKind::StrictEq
                    | TokenKind::StrictNotEq
                    | TokenKind::Lt
                    | TokenKind::Lte
                    | TokenKind::Gt
                    | TokenKind::Gte
                    | TokenKind::Shl
                    | TokenKind::Shr
                    | TokenKind::Ushr
                    | TokenKind::Amp
                    | TokenKind::Pipe
                    | TokenKind::Caret
                    | TokenKind::And
                    | TokenKind::Or
                    | TokenKind::Nullish
                    | TokenKind::TemplateNoSub(_)
                    | TokenKind::TemplateHead(_)
            );
            let is_directive = self.cur.kind == TokenKind::Semi
                || (self.cur.line_before && !continues_expr)
                || matches!(self.cur.kind, TokenKind::RBrace | TokenKind::Eof);
            if !is_directive {
                self.restore(cp);
                break;
            }
            let _ = self.eat(&TokenKind::Semi)?;
            if !tok_escaped && &*s == "use strict" {
                found_strict = true;
            }
            if tok_octal && octal_span.is_none() {
                octal_span = Some(tok_span);
            }
            stmts.push(Stmt {
                kind: StmtKind::Expr(Expr {
                    kind: ExprKind::Str(s),
                    span: tok_span,
                }),
                span: tok_span,
            });
        }
        Ok((found_strict, octal_span))
    }

    pub fn parse_program(&mut self) -> Result<Program, ParseError> {
        let mut body = Vec::new();
        let (found_strict, octal_span) = self.parse_directive_prologue(&mut body)?;
        if found_strict {
            if let Some(sp) = octal_span {
                return Err(ParseError {
                    message: "Octal escape sequences are not allowed in strict mode".into(),
                    span: sp,
                    ..ParseError::default()
                });
            }
            self.strict = true;
        }
        while self.cur.kind != TokenKind::Eof {
            let stmt = self.parse_stmt()?;
            if matches!(
                stmt.kind,
                StmtKind::VarDecl { kind: VarKind::Using | VarKind::AwaitUsing, .. }
            ) {
                return Err(ParseError {
                    message: "'using' declarations are not allowed at the top level of a script".into(),
                    span: stmt.span,
                    ..ParseError::default()
                });
            }
            body.push(stmt);
        }
        check_block_redeclarations(&body, true, self.strict, self.interner)?;
        Ok(Program { body, is_module: false, is_strict: self.strict })
    }

    pub fn parse_module_program(&mut self) -> Result<Program, ParseError> {
        let mut body = Vec::new();
        while self.cur.kind != TokenKind::Eof {
            let stmt = self.parse_module_item()?;
            body.push(stmt);
        }
        check_module_early_errors(&body, self.interner)?;
        Ok(Program { body, is_module: true, is_strict: true })
    }

    fn is_import_expr_start(&mut self) -> Result<bool, ParseError> {
        let cp = self.checkpoint();
        self.bump()?; // skip `import`
        let is_expr = matches!(self.cur.kind, TokenKind::LParen | TokenKind::Dot);
        self.restore(cp);
        Ok(is_expr)
    }

    fn parse_module_item(&mut self) -> Result<Stmt, ParseError> {
        match &self.cur.kind {
            TokenKind::Export => self.parse_export_decl(),
            TokenKind::Import => {
                if self.is_import_expr_start()? {
                    self.parse_expr_stmt()
                } else {
                    self.parse_import_decl()
                }
            }
            _ => self.parse_stmt(),
        }
    }

    fn is_let_decl_start(&mut self) -> Result<bool, ParseError> {
        let cp = self.checkpoint();
        self.bump()?;
        let is_decl = matches!(
            self.cur.kind,
            TokenKind::Ident(_) | TokenKind::LBracket | TokenKind::LBrace | TokenKind::Let
        ) || (self.cur.kind == TokenKind::Await && !self.in_async && !self.disallow_await_ident)
            || (self.cur.kind == TokenKind::Yield && !self.in_generator && !self.strict);
        self.restore(cp);
        Ok(is_decl)
    }

    fn is_using_binding_ident_tok(&self) -> bool {
        match self.cur.kind {
            TokenKind::Ident(_) | TokenKind::Let => true,
            TokenKind::Await => !self.in_async && !self.disallow_await_ident,
            TokenKind::Yield => !self.in_generator && !self.strict,
            _ => false,
        }
    }

    fn is_using_decl_start(&mut self, in_for_head: bool) -> Result<bool, ParseError> {
        if self.cur.escaped || !self.is_contextual("using") {
            return Ok(false);
        }
        let cp = self.checkpoint();
        self.bump()?; // skip `using`
        if self.cur.line_before {
            self.restore(cp);
            return Ok(false);
        }
        let is_decl = if in_for_head && !self.cur.escaped && self.is_contextual("of") {
            false
        } else {
            self.is_using_binding_ident_tok()
        };
        self.restore(cp);
        Ok(is_decl)
    }

    fn is_await_using_decl_start(&mut self) -> Result<bool, ParseError> {
        if !(self.in_async || self.is_module) {
            return Ok(false);
        }
        if self.cur.escaped || self.cur.kind != TokenKind::Await {
            return Ok(false);
        }
        let cp = self.checkpoint();
        self.bump()?; // skip `await`
        if self.cur.line_before || self.cur.escaped || !self.is_contextual("using") {
            self.restore(cp);
            return Ok(false);
        }
        self.bump()?; // skip `using`
        let is_decl = !self.cur.line_before && self.is_using_binding_ident_tok();
        self.restore(cp);
        Ok(is_decl)
    }

    fn is_next_stmt_iteration(&mut self) -> Result<bool, ParseError> {
        let cp = self.checkpoint();
        loop {
            if matches!(self.cur.kind, TokenKind::While | TokenKind::Do | TokenKind::For) {
                self.restore(cp);
                return Ok(true);
            }
            if self.is_ident_like() {
                if self.bump().is_err() {
                    break;
                }
                if self.cur.kind == TokenKind::Colon {
                    if self.bump().is_err() {
                        break;
                    }
                    continue;
                }
            }
            break;
        }
        self.restore(cp);
        Ok(false)
    }

    fn parse_single_stmt(&mut self, allow_sloppy_fn: bool) -> Result<Stmt, ParseError> {
        match &self.cur.kind {
            TokenKind::Const => {
                return Err(ParseError {
                    message: "Lexical declaration cannot appear in a single-statement context".into(),
                    span: self.cur.span,
                    ..ParseError::default()
                });
            }
            TokenKind::Let => {
                // ES2025 ExpressionStatement lookahead restriction: ONLY `let [` is forbidden,
                // while `let\n{}` and `let\nx = 1` are valid ASI expression statements in sloppy mode!
                let cp = self.checkpoint();
                self.bump()?;
                let next_is_bracket = self.cur.kind == TokenKind::LBracket;
                let next_same_line_decl = !self.cur.line_before
                    && (matches!(
                        self.cur.kind,
                        TokenKind::Ident(_) | TokenKind::LBrace | TokenKind::Let
                    ) || (self.cur.kind == TokenKind::Await
                        && !self.in_async
                        && !self.disallow_await_ident)
                        || (self.cur.kind == TokenKind::Yield && !self.in_generator && !self.strict));
                self.restore(cp);
                if next_is_bracket || next_same_line_decl {
                    return Err(ParseError {
                        message: "Lexical declaration cannot appear in a single-statement context".into(),
                        span: self.cur.span,
                        ..ParseError::default()
                    });
                }
                return self.parse_labeled_or_expr_stmt(false);
            }
            TokenKind::Class => {
                return Err(ParseError {
                    message: "Class declaration cannot appear in a single-statement context".into(),
                    span: self.cur.span,
                    ..ParseError::default()
                });
            }
            TokenKind::Function => {
                if !allow_sloppy_fn {
                    return Err(ParseError {
                        message: "Function declaration cannot appear in a single-statement context".into(),
                        span: self.cur.span,
                        ..ParseError::default()
                    });
                }
                let cp = self.checkpoint();
                self.bump()?;
                let is_gen = self.cur.kind == TokenKind::Star;
                self.restore(cp);
                if is_gen {
                    return Err(ParseError {
                        message: "Generator declaration cannot appear in a single-statement context".into(),
                        span: self.cur.span,
                        ..ParseError::default()
                    });
                }
            }
            TokenKind::Ident(_) if self.is_contextual("async") => {
                let cp = self.checkpoint();
                self.bump()?;
                let is_async_fn = self.cur.kind == TokenKind::Function && !self.cur.line_before;
                self.restore(cp);
                if is_async_fn {
                    return Err(ParseError {
                        message: "Async function declaration cannot appear in a single-statement context".into(),
                        span: self.cur.span,
                        ..ParseError::default()
                    });
                }
                return self.parse_labeled_or_expr_stmt(false);
            }
            TokenKind::Ident(_) => {
                if self.is_using_decl_start(false)? {
                    return Err(ParseError {
                        message: "'using' declaration cannot appear in a single-statement context".into(),
                        span: self.cur.span,
                        ..ParseError::default()
                    });
                }
                return self.parse_labeled_or_expr_stmt(false);
            }
            TokenKind::Await => {
                if self.is_await_using_decl_start()? {
                    return Err(ParseError {
                        message: "'await using' declaration cannot appear in a single-statement context".into(),
                        span: self.cur.span,
                        ..ParseError::default()
                    });
                }
                if !self.in_async && !self.disallow_await_ident {
                    return self.parse_labeled_or_expr_stmt(false);
                }
            }
            TokenKind::Yield if !self.in_generator && !self.strict => {
                return self.parse_labeled_or_expr_stmt(false);
            }
            _ => {}
        }
        self.parse_stmt()
    }

    fn parse_stmt(&mut self) -> Result<Stmt, ParseError> {
        self.with_depth(|p| p.parse_stmt_inner())
    }

    fn parse_stmt_inner(&mut self) -> Result<Stmt, ParseError> {
        let start = self.cur.span.start;
        match &self.cur.kind {
            TokenKind::Semi => {
                let tok = self.bump()?;
                Ok(Stmt { kind: StmtKind::Empty, span: tok.span })
            }
            TokenKind::LBrace => self.parse_block_stmt(),
            TokenKind::Var => self.parse_var_stmt(VarKind::Var),
            TokenKind::Const => self.parse_var_stmt(VarKind::Const),
            TokenKind::Let => {
                if self.is_let_decl_start()? {
                    self.parse_var_stmt(VarKind::Let)
                } else {
                    self.parse_labeled_or_expr_stmt(!self.strict)
                }
            }
            TokenKind::If => self.parse_if_stmt(),
            TokenKind::While => self.parse_while_stmt(),
            TokenKind::Do => self.parse_do_while_stmt(),
            TokenKind::For => self.parse_for_stmt(),
            TokenKind::Switch => self.parse_switch_stmt(),
            TokenKind::With => self.parse_with_stmt(),
            TokenKind::Return => self.parse_return_stmt(),
            TokenKind::Break => self.parse_break_stmt(),
            TokenKind::Continue => self.parse_continue_stmt(),
            TokenKind::Throw => self.parse_throw_stmt(),
            TokenKind::Try => self.parse_try_stmt(),
            TokenKind::Function => {
                let func = self.parse_function(false, false)?;
                let span = func.span;
                Ok(Stmt { kind: StmtKind::FnDecl(func), span })
            }
            TokenKind::Class => {
                let cls = self.parse_class()?;
                let span = cls.span;
                Ok(Stmt { kind: StmtKind::ClassDecl(cls), span })
            }
            TokenKind::Export => Err(ParseError {
                message: "export declaration may only appear at top level of a module".into(),
                span: self.cur.span,
                ..ParseError::default()
            }),
            TokenKind::Import => {
                if self.is_import_expr_start()? {
                    self.parse_expr_stmt()
                } else {
                    Err(ParseError {
                        message: "import declaration may only appear at top level of a module".into(),
                        span: self.cur.span,
                        ..ParseError::default()
                    })
                }
            }
            TokenKind::Debugger => {
                self.bump()?;
                self.eat_semi()?;
                Ok(Stmt { kind: StmtKind::Empty, span: Span::new(start, self.prev_end) })
            }
            TokenKind::Ident(_) if self.is_contextual("async") => {
                let cp = self.checkpoint();
                self.bump()?;
                if self.cur.kind == TokenKind::Function && !self.cur.line_before {
                    let func = self.parse_function(true, false)?;
                    let span = Span::new(start, func.span.end);
                    return Ok(Stmt { kind: StmtKind::FnDecl(func), span });
                }
                self.restore(cp);
                self.parse_labeled_or_expr_stmt(!self.strict)
            }
            TokenKind::Ident(_) => {
                if self.is_using_decl_start(false)? {
                    self.parse_var_stmt(VarKind::Using)
                } else {
                    self.parse_labeled_or_expr_stmt(!self.strict)
                }
            }
            TokenKind::Await => {
                if self.is_await_using_decl_start()? {
                    self.parse_var_stmt(VarKind::AwaitUsing)
                } else if !self.in_async && !self.disallow_await_ident {
                    self.parse_labeled_or_expr_stmt(!self.strict)
                } else {
                    self.parse_expr_stmt()
                }
            }
            TokenKind::Yield if !self.in_generator && !self.strict => {
                self.parse_labeled_or_expr_stmt(!self.strict)
            }
            _ => self.parse_expr_stmt(),
        }
    }

    fn parse_with_stmt(&mut self) -> Result<Stmt, ParseError> {
        let start = self.expect(&TokenKind::With)?.span.start;
        if self.strict {
            return Err(ParseError {
                message: "Strict mode code may not include a with statement".into(),
                span: Span::new(start, self.prev_end),
                ..ParseError::default()
            });
        }
        self.expect(&TokenKind::LParen)?;
        let obj = self.parse_expr(true)?;
        self.expect(&TokenKind::RParen)?;
        let body = Box::new(self.parse_single_stmt(false)?);
        Ok(Stmt {
            kind: StmtKind::With { obj, body },
            span: Span::new(start, self.prev_end),
        })
    }

    fn parse_labeled_or_expr_stmt(&mut self, allow_labelled_fn: bool) -> Result<Stmt, ParseError> {
        let cp = self.checkpoint();
        let start = self.cur.span.start;
        if self.is_ident_like() {
            if let Ok((label, label_span)) = self.expect_ident() {
                if self.eat(&TokenKind::Colon)? {
                    if self.labels.iter().any(|(l, _)| *l == label) {
                        return Err(ParseError {
                            message: format!(
                                "Label '{}' has already been declared",
                                self.interner.resolve(label)
                            ),
                            span: label_span,
                            ..ParseError::default()
                        });
                    }
                    let is_iter = self.is_next_stmt_iteration()?;
                    self.labels.push((label, is_iter));
                    let body_res = self.parse_single_stmt(allow_labelled_fn);
                    self.labels.pop();
                    let body = body_res?;
                    let span = Span::new(start, body.span.end);
                    return Ok(Stmt {
                        kind: StmtKind::Labeled { label, body: Box::new(body) },
                        span,
                    });
                }
            }
        }
        self.restore(cp);
        self.parse_expr_stmt()
    }

    fn parse_block_stmt(&mut self) -> Result<Stmt, ParseError> {
        let start = self.expect(&TokenKind::LBrace)?.span.start;
        let mut stmts = Vec::new();
        while self.cur.kind != TokenKind::RBrace && self.cur.kind != TokenKind::Eof {
            stmts.push(self.parse_stmt()?);
        }
        let end = self.expect(&TokenKind::RBrace)?.span.end;
        check_block_redeclarations(&stmts, false, self.strict, self.interner)?;
        Ok(Stmt {
            kind: StmtKind::Block(stmts),
            span: Span::new(start, end),
        })
    }

    fn parse_block_vec(&mut self) -> Result<Vec<Stmt>, ParseError> {
        self.expect(&TokenKind::LBrace)?;
        let mut stmts = Vec::new();
        while self.cur.kind != TokenKind::RBrace && self.cur.kind != TokenKind::Eof {
            stmts.push(self.parse_stmt()?);
        }
        self.expect(&TokenKind::RBrace)?;
        check_block_redeclarations(&stmts, false, self.strict, self.interner)?;
        Ok(stmts)
    }

    fn parse_var_stmt(&mut self, kind: VarKind) -> Result<Stmt, ParseError> {
        let start = self.bump()?.span.start;
        if kind == VarKind::AwaitUsing {
            // Consumed `await`; now consume `using`
            self.bump()?;
        }
        let decls = self.parse_var_declarators(true)?;
        for d in &decls {
            if matches!(kind, VarKind::Using | VarKind::AwaitUsing) {
                if !matches!(d.pattern, BindingPattern::Ident(_, _)) {
                    return Err(ParseError {
                        message: "Destructuring pattern is not allowed in using declaration".into(),
                        span: d.span,
                        ..ParseError::default()
                    });
                }
                if d.init.is_none() {
                    return Err(ParseError {
                        message: "Missing initializer in using declaration".into(),
                        span: d.span,
                        ..ParseError::default()
                    });
                }
            }
            if kind == VarKind::Const && d.init.is_none() {
                return Err(ParseError {
                    message: "Missing initializer in const declaration".into(),
                    span: d.span,
                    ..ParseError::default()
                });
            }
            if !matches!(d.pattern, BindingPattern::Ident(_, _)) && d.init.is_none() {
                return Err(ParseError {
                    message: "Missing initializer in destructuring declaration".into(),
                    span: d.span,
                    ..ParseError::default()
                });
            }
            if kind != VarKind::Var {
                check_no_let_in_pattern(&d.pattern, self.interner)?;
            }
        }
        if kind != VarKind::Var {
            let mut seen = HashSet::new();
            for d in &decls {
                check_dup_names_in_pattern(&d.pattern, &mut seen, self.interner)?;
            }
        }
        self.eat_semi()?;
        Ok(Stmt {
            kind: StmtKind::VarDecl { kind, decls },
            span: Span::new(start, self.prev_end),
        })
    }

    fn parse_var_declarators(&mut self, allow_in: bool) -> Result<Vec<VarDeclarator>, ParseError> {
        let mut decls = Vec::new();
        loop {
            let start = self.cur.span.start;
            let pattern = self.parse_binding_pattern()?;
            let init = if self.eat(&TokenKind::Assign)? {
                Some(self.parse_assign_expr(allow_in)?)
            } else {
                None
            };
            let end = self.prev_end;
            decls.push(VarDeclarator {
                pattern,
                init,
                span: Span::new(start, end),
            });
            if !self.eat(&TokenKind::Comma)? {
                break;
            }
        }
        Ok(decls)
    }

    fn parse_binding_pattern(&mut self) -> Result<BindingPattern, ParseError> {
        self.with_depth(|p| p.parse_binding_pattern_inner())
    }

    fn parse_binding_pattern_inner(&mut self) -> Result<BindingPattern, ParseError> {
        let start = self.cur.span.start;
        match self.cur.kind {
            TokenKind::LBracket => {
                self.bump()?;
                let mut elems = Vec::new();
                let mut rest = None;
                while self.cur.kind != TokenKind::RBracket && self.cur.kind != TokenKind::Eof {
                    if self.eat(&TokenKind::Comma)? {
                        elems.push(None);
                        continue;
                    }
                    if self.eat(&TokenKind::DotDotDot)? {
                        rest = Some(Box::new(self.parse_binding_pattern()?));
                        if self.cur.kind == TokenKind::Comma {
                            return Err(ParseError {
                                message: "Rest element may not have a trailing comma".into(),
                                span: self.cur.span,
                                ..ParseError::default()
                            });
                        }
                        break;
                    }
                    let pat = self.parse_binding_pattern()?;
                    let default = if self.eat(&TokenKind::Assign)? {
                        Some(self.parse_assign_expr(true)?)
                    } else {
                        None
                    };
                    elems.push(Some(BindingElem { pattern: pat, default }));
                    if !self.eat(&TokenKind::Comma)? {
                        break;
                    }
                }
                let end = self.expect(&TokenKind::RBracket)?.span.end;
                Ok(BindingPattern::Array {
                    elems,
                    rest,
                    span: Span::new(start, end),
                })
            }
            TokenKind::LBrace => {
                self.bump()?;
                let mut props = Vec::new();
                let mut rest = None;
                while self.cur.kind != TokenKind::RBrace && self.cur.kind != TokenKind::Eof {
                    if self.eat(&TokenKind::DotDotDot)? {
                        let (atom, _) = self.expect_binding_ident()?;
                        rest = Some(atom);
                        if self.cur.kind == TokenKind::Comma {
                            return Err(ParseError {
                                message: "Rest element may not have a trailing comma".into(),
                                span: self.cur.span,
                                ..ParseError::default()
                            });
                        }
                        break;
                    }
                    let prop_start = self.cur.span.start;
                    let key_tok_span = self.cur.span;
                    let key = self.parse_prop_key()?;
                    let (pattern, default) = if self.eat(&TokenKind::Colon)? {
                        let pat = self.parse_binding_pattern()?;
                        let def = if self.eat(&TokenKind::Assign)? {
                            Some(self.parse_assign_expr(true)?)
                        } else {
                            None
                        };
                        (pat, def)
                    } else {
                        let atom = match &key {
                            PropKey::Ident(a) => {
                                self.check_ident_name(*a, key_tok_span, true)?;
                                *a
                            }
                            _ => {
                                return Err(ParseError {
                                    message: "Expected ':' after non-identifier destructuring key".into(),
                                    span: Span::new(prop_start, self.prev_end),
                                    ..ParseError::default()
                                });
                            }
                        };
                        let def = if self.eat(&TokenKind::Assign)? {
                            Some(self.parse_assign_expr(true)?)
                        } else {
                            None
                        };
                        (BindingPattern::Ident(atom, Span::new(prop_start, self.prev_end)), def)
                    };
                    props.push(BindingProp { key, pattern, default });
                    if !self.eat(&TokenKind::Comma)? {
                        break;
                    }
                }
                let end = self.expect(&TokenKind::RBrace)?.span.end;
                Ok(BindingPattern::Object {
                    props,
                    rest,
                    span: Span::new(start, end),
                })
            }
            _ => {
                let (atom, span) = self.expect_binding_ident()?;
                Ok(BindingPattern::Ident(atom, span))
            }
        }
    }

    fn parse_prop_key(&mut self) -> Result<PropKey, ParseError> {
        match self.cur.kind.clone() {
            TokenKind::LBracket => {
                self.bump()?;
                let expr = self.parse_assign_expr(true)?;
                self.expect(&TokenKind::RBracket)?;
                Ok(PropKey::Computed(Box::new(expr)))
            }
            TokenKind::Str(s) => {
                let tok = self.bump()?;
                if self.strict && tok.legacy_octal {
                    return Err(ParseError {
                        message: "Octal escape sequences are not allowed in strict mode".into(),
                        span: tok.span,
                        ..ParseError::default()
                    });
                }
                Ok(PropKey::Str(s))
            }
            TokenKind::Int(i) => {
                let tok = self.bump()?;
                if self.strict && tok.legacy_octal {
                    return Err(ParseError {
                        message: "Octal literals are not allowed in strict mode".into(),
                        span: tok.span,
                        ..ParseError::default()
                    });
                }
                Ok(PropKey::Int(i))
            }
            TokenKind::Float(f) => {
                let tok = self.bump()?;
                if self.strict && tok.legacy_octal {
                    return Err(ParseError {
                        message: "Octal literals are not allowed in strict mode".into(),
                        span: tok.span,
                        ..ParseError::default()
                    });
                }
                Ok(PropKey::Float(f))
            }
            TokenKind::BigInt(dec) => {
                self.bump()?;
                Ok(PropKey::Str(dec))
            }
            _ => {
                let (atom, _) = self.expect_prop_atom()?;
                Ok(PropKey::Ident(atom))
            }
        }
    }

    fn parse_class_prop_key(&mut self) -> Result<(PropKey, Span), ParseError> {
        if let TokenKind::PrivateIdent(atom) = self.cur.kind {
            let tok = self.bump()?;
            return Ok((PropKey::Private(atom), tok.span));
        }
        let start = self.cur.span.start;
        let key = self.parse_prop_key()?;
        Ok((key, Span::new(start, self.prev_end)))
    }

    fn parse_if_stmt(&mut self) -> Result<Stmt, ParseError> {
        let start = self.expect(&TokenKind::If)?.span.start;
        self.expect(&TokenKind::LParen)?;
        let test = self.parse_expr(true)?;
        self.expect(&TokenKind::RParen)?;
        let consequent = Box::new(self.parse_single_stmt(!self.strict)?);
        let alternate = if self.eat(&TokenKind::Else)? {
            Some(Box::new(self.parse_single_stmt(!self.strict)?))
        } else {
            None
        };
        Ok(Stmt {
            kind: StmtKind::If { test, consequent, alternate },
            span: Span::new(start, self.prev_end),
        })
    }

    fn parse_while_stmt(&mut self) -> Result<Stmt, ParseError> {
        let start = self.expect(&TokenKind::While)?.span.start;
        self.expect(&TokenKind::LParen)?;
        let test = self.parse_expr(true)?;
        self.expect(&TokenKind::RParen)?;
        self.in_loop += 1;
        let body_res = self.parse_single_stmt(false);
        self.in_loop -= 1;
        let body = Box::new(body_res?);
        Ok(Stmt {
            kind: StmtKind::While { test, body },
            span: Span::new(start, self.prev_end),
        })
    }

    fn parse_do_while_stmt(&mut self) -> Result<Stmt, ParseError> {
        let start = self.expect(&TokenKind::Do)?.span.start;
        self.in_loop += 1;
        let body_res = self.parse_single_stmt(false);
        self.in_loop -= 1;
        let body = Box::new(body_res?);
        self.expect(&TokenKind::While)?;
        self.expect(&TokenKind::LParen)?;
        let test = self.parse_expr(true)?;
        self.expect(&TokenKind::RParen)?;
        let _ = self.eat(&TokenKind::Semi)?;
        Ok(Stmt {
            kind: StmtKind::DoWhile { body, test },
            span: Span::new(start, self.prev_end),
        })
    }

    fn parse_for_stmt(&mut self) -> Result<Stmt, ParseError> {
        let start = self.expect(&TokenKind::For)?.span.start;
        let is_await = self.eat(&TokenKind::Await)?;
        if is_await && !self.in_async {
            return Err(ParseError {
                message: "for-await-of is only valid in async functions".into(),
                span: Span::new(start, self.prev_end),
                ..ParseError::default()
            });
        }
        self.expect(&TokenKind::LParen)?;

        if self.eat(&TokenKind::Semi)? {
            if is_await {
                return Err(ParseError {
                    message: "Expected 'of' in for-await loop".into(),
                    span: Span::new(start, self.prev_end),
                    ..ParseError::default()
                });
            }
            return self.parse_for_tail(start, None);
        }

        // Var/Let/Const/Using/AwaitUsing init
        let var_init_kind = match self.cur.kind {
            TokenKind::Var => Some(VarKind::Var),
            TokenKind::Const => Some(VarKind::Const),
            TokenKind::Let => {
                if self.is_let_decl_start()? {
                    Some(VarKind::Let)
                } else {
                    None
                }
            }
            TokenKind::Ident(_) => {
                if self.is_using_decl_start(true)? {
                    Some(VarKind::Using)
                } else {
                    None
                }
            }
            TokenKind::Await => {
                if self.is_await_using_decl_start()? {
                    Some(VarKind::AwaitUsing)
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some(kind) = var_init_kind {
            self.bump()?;
            if kind == VarKind::AwaitUsing {
                self.bump()?;
            }
            let decls = self.parse_var_declarators(false)?;
            if matches!(kind, VarKind::Using | VarKind::AwaitUsing) {
                for d in &decls {
                    if !matches!(d.pattern, BindingPattern::Ident(_, _)) {
                        return Err(ParseError {
                            message: "Destructuring pattern is not allowed in using declaration".into(),
                            span: d.span,
                            ..ParseError::default()
                        });
                    }
                }
            }
            if kind != VarKind::Var {
                let mut seen = HashSet::new();
                for d in &decls {
                    check_no_let_in_pattern(&d.pattern, self.interner)?;
                    check_dup_names_in_pattern(&d.pattern, &mut seen, self.interner)?;
                }
            }
            if decls.len() == 1 && decls[0].init.is_none() {
                if self.eat(&TokenKind::In)? {
                    if matches!(kind, VarKind::Using | VarKind::AwaitUsing) {
                        return Err(ParseError {
                            message: "'using' declaration cannot be used in a for-in loop".into(),
                            span: Span::new(start, self.prev_end),
                            ..ParseError::default()
                        });
                    }
                    if is_await {
                        return Err(ParseError {
                            message: "for-await cannot be used with 'in'".into(),
                            span: Span::new(start, self.prev_end),
                            ..ParseError::default()
                        });
                    }
                    let rhs = self.parse_expr(true)?;
                    self.expect(&TokenKind::RParen)?;
                    self.in_loop += 1;
                    let body_res = self.parse_single_stmt(false);
                    self.in_loop -= 1;
                    let body = Box::new(body_res?);
                    let pat = decls.into_iter().next().unwrap().pattern;
                    if kind != VarKind::Var {
                        check_for_header_var_collision(std::slice::from_ref(&pat), &body, self.interner)?;
                    }
                    return Ok(Stmt {
                        kind: StmtKind::ForIn {
                            lhs: ForLhs::VarDecl(kind, pat),
                            rhs,
                            body,
                        },
                        span: Span::new(start, self.prev_end),
                    });
                }
                if self.is_contextual("of") {
                    self.bump()?;
                    let rhs = self.parse_assign_expr(true)?;
                    self.expect(&TokenKind::RParen)?;
                    self.in_loop += 1;
                    let body_res = self.parse_single_stmt(false);
                    self.in_loop -= 1;
                    let body = Box::new(body_res?);
                    let pat = decls.into_iter().next().unwrap().pattern;
                    if kind != VarKind::Var {
                        check_for_header_var_collision(std::slice::from_ref(&pat), &body, self.interner)?;
                    }
                    return Ok(Stmt {
                        kind: StmtKind::ForOf {
                            lhs: ForLhs::VarDecl(kind, pat),
                            rhs,
                            body,
                            is_await,
                        },
                        span: Span::new(start, self.prev_end),
                    });
                }
            }
            if is_await {
                return Err(ParseError {
                    message: "Expected 'of' in for-await loop".into(),
                    span: Span::new(start, self.prev_end),
                    ..ParseError::default()
                });
            }
            for d in &decls {
                if matches!(kind, VarKind::Const | VarKind::Using | VarKind::AwaitUsing) && d.init.is_none() {
                    return Err(ParseError {
                        message: "Missing initializer in lexical declaration".into(),
                        span: d.span,
                        ..ParseError::default()
                    });
                }
                if !matches!(d.pattern, BindingPattern::Ident(_, _)) && d.init.is_none() {
                    return Err(ParseError {
                        message: "Missing initializer in destructuring declaration".into(),
                        span: d.span,
                        ..ParseError::default()
                    });
                }
            }
            self.expect(&TokenKind::Semi)?;
            return self.parse_for_tail(start, Some(ForInit::VarDecl(kind, decls)));
        }

        // Expression init (or `for (x in/of ...)`).
        let expr = self.parse_expr(false)?;
        if self.eat(&TokenKind::In)? {
            if is_await {
                return Err(ParseError {
                    message: "for-await cannot be used with 'in'".into(),
                    span: Span::new(start, self.prev_end),
                    ..ParseError::default()
                });
            }
            self.validate_assign_target(&expr, false)?;
            let rhs = self.parse_expr(true)?;
            self.expect(&TokenKind::RParen)?;
            self.in_loop += 1;
            let body_res = self.parse_single_stmt(false);
            self.in_loop -= 1;
            let body = Box::new(body_res?);
            return Ok(Stmt {
                kind: StmtKind::ForIn {
                    lhs: ForLhs::Target(expr),
                    rhs,
                    body,
                },
                span: Span::new(start, self.prev_end),
            });
        }
        if self.is_contextual("of") {
            if !is_await && expr.span.end - expr.span.start == 5 {
                if let ExprKind::Ident(a) = expr.kind {
                    if self.interner.resolve(a) == "async" {
                        return Err(ParseError {
                            message: "The left-hand side of a for-of loop may not be 'async'".into(),
                            span: expr.span,
                            ..ParseError::default()
                        });
                    }
                }
            }
            self.bump()?;
            self.validate_assign_target(&expr, false)?;
            let rhs = self.parse_assign_expr(true)?;
            self.expect(&TokenKind::RParen)?;
            self.in_loop += 1;
            let body_res = self.parse_single_stmt(false);
            self.in_loop -= 1;
            let body = Box::new(body_res?);
            return Ok(Stmt {
                kind: StmtKind::ForOf {
                    lhs: ForLhs::Target(expr),
                    rhs,
                    body,
                    is_await,
                },
                span: Span::new(start, self.prev_end),
            });
        }
        if is_await {
            return Err(ParseError {
                message: "Expected 'of' in for-await loop".into(),
                span: Span::new(start, self.prev_end),
                ..ParseError::default()
            });
        }
        self.expect(&TokenKind::Semi)?;
        self.parse_for_tail(start, Some(ForInit::Expr(expr)))
    }

    fn parse_for_tail(&mut self, start: u32, init: Option<ForInit>) -> Result<Stmt, ParseError> {
        let test = if self.cur.kind == TokenKind::Semi {
            None
        } else {
            Some(self.parse_expr(true)?)
        };
        self.expect(&TokenKind::Semi)?;
        let update = if self.cur.kind == TokenKind::RParen {
            None
        } else {
            Some(self.parse_expr(true)?)
        };
        self.expect(&TokenKind::RParen)?;
        self.in_loop += 1;
        let body_res = self.parse_single_stmt(false);
        self.in_loop -= 1;
        let body = Box::new(body_res?);
        if let Some(ForInit::VarDecl(kind, ref decls)) = init {
            if kind != VarKind::Var {
                let pats: Vec<&BindingPattern> = decls.iter().map(|d| &d.pattern).collect();
                check_for_header_var_collision_refs(&pats, &body, self.interner)?;
            }
        }
        Ok(Stmt {
            kind: StmtKind::For { init, test, update, body },
            span: Span::new(start, self.prev_end),
        })
    }

    fn parse_switch_stmt(&mut self) -> Result<Stmt, ParseError> {
        let start = self.expect(&TokenKind::Switch)?.span.start;
        self.expect(&TokenKind::LParen)?;
        let discriminant = self.parse_expr(true)?;
        self.expect(&TokenKind::RParen)?;
        self.expect(&TokenKind::LBrace)?;
        let mut cases = Vec::new();
        let mut has_default = false;
        self.in_switch += 1;
        let parse_res = (|| -> Result<(), ParseError> {
            while self.cur.kind != TokenKind::RBrace && self.cur.kind != TokenKind::Eof {
                let test = if self.eat(&TokenKind::Case)? {
                    let expr = self.parse_expr(true)?;
                    self.expect(&TokenKind::Colon)?;
                    Some(expr)
                } else if self.eat(&TokenKind::Default)? {
                    if has_default {
                        return Err(ParseError {
                            message: "More than one default clause in switch statement".into(),
                            span: Span::new(start, self.prev_end),
                            ..ParseError::default()
                        });
                    }
                    has_default = true;
                    self.expect(&TokenKind::Colon)?;
                    None
                } else {
                    return Err(ParseError::new(
                        format!(
                            "Expected 'case' or 'default', got {}",
                            describe_token(&self.cur.kind, self.interner)
                        ),
                        self.cur.span,
                    ));
                };
                let mut consequent = Vec::new();
                while !matches!(
                    self.cur.kind,
                    TokenKind::Case | TokenKind::Default | TokenKind::RBrace | TokenKind::Eof
                ) {
                    let s = self.parse_stmt()?;
                    if matches!(
                        s.kind,
                        StmtKind::VarDecl { kind: VarKind::Using | VarKind::AwaitUsing, .. }
                    ) {
                        return Err(ParseError {
                            message: "'using' declaration cannot appear directly inside a switch case clause".into(),
                            span: s.span,
                            ..ParseError::default()
                        });
                    }
                    consequent.push(s);
                }
                cases.push(SwitchCase { test, consequent });
            }
            Ok(())
        })();
        self.in_switch -= 1;
        parse_res?;
        let end = self.expect(&TokenKind::RBrace)?.span.end;
        // All case clauses share a single lexical block scope
        let all_stmts: Vec<&Stmt> = cases.iter().flat_map(|c| c.consequent.iter()).collect();
        check_block_redeclarations_refs(&all_stmts, false, self.strict, self.interner)?;
        Ok(Stmt {
            kind: StmtKind::Switch { discriminant, cases },
            span: Span::new(start, end),
        })
    }

    fn parse_return_stmt(&mut self) -> Result<Stmt, ParseError> {
        let tok = self.expect(&TokenKind::Return)?;
        if !self.in_function {
            return Err(ParseError {
                message: "Illegal return statement".into(),
                span: tok.span,
                ..ParseError::default()
            });
        }
        let start = tok.span.start;
        let arg = if self.cur.line_before
            || matches!(self.cur.kind, TokenKind::Semi | TokenKind::RBrace | TokenKind::Eof)
        {
            None
        } else {
            Some(self.parse_expr(true)?)
        };
        self.eat_semi()?;
        Ok(Stmt {
            kind: StmtKind::Return(arg),
            span: Span::new(start, self.prev_end),
        })
    }

    fn parse_break_stmt(&mut self) -> Result<Stmt, ParseError> {
        let tok = self.expect(&TokenKind::Break)?;
        let start = tok.span.start;
        let label = if !self.cur.line_before && self.is_ident_like() {
            let (lbl, sp) = self.expect_ident()?;
            if !self.labels.iter().any(|(l, _)| *l == lbl) {
                return Err(ParseError {
                    message: format!("Undefined label '{}'", self.interner.resolve(lbl)),
                    span: sp,
                    ..ParseError::default()
                });
            }
            Some(lbl)
        } else {
            if self.in_loop == 0 && self.in_switch == 0 {
                return Err(ParseError {
                    message: "Illegal break statement".into(),
                    span: tok.span,
                    ..ParseError::default()
                });
            }
            None
        };
        self.eat_semi()?;
        Ok(Stmt {
            kind: StmtKind::Break(label),
            span: Span::new(start, self.prev_end),
        })
    }

    fn parse_continue_stmt(&mut self) -> Result<Stmt, ParseError> {
        let tok = self.expect(&TokenKind::Continue)?;
        let start = tok.span.start;
        let label = if !self.cur.line_before && self.is_ident_like() {
            let (lbl, sp) = self.expect_ident()?;
            if !self.labels.iter().any(|(l, is_iter)| *l == lbl && *is_iter) {
                return Err(ParseError {
                    message: format!(
                        "Illegal continue statement: '{}' does not denote an iteration statement",
                        self.interner.resolve(lbl)
                    ),
                    span: sp,
                    ..ParseError::default()
                });
            }
            Some(lbl)
        } else {
            if self.in_loop == 0 {
                return Err(ParseError {
                    message: "Illegal continue statement".into(),
                    span: tok.span,
                    ..ParseError::default()
                });
            }
            None
        };
        self.eat_semi()?;
        Ok(Stmt {
            kind: StmtKind::Continue(label),
            span: Span::new(start, self.prev_end),
        })
    }

    fn parse_throw_stmt(&mut self) -> Result<Stmt, ParseError> {
        let start = self.expect(&TokenKind::Throw)?.span.start;
        if self.cur.line_before {
            return Err(ParseError {
                message: "Illegal newline after throw".into(),
                span: self.cur.span,
                ..ParseError::default()
            });
        }
        let arg = self.parse_expr(true)?;
        self.eat_semi()?;
        Ok(Stmt {
            kind: StmtKind::Throw(arg),
            span: Span::new(start, self.prev_end),
        })
    }

    fn parse_try_stmt(&mut self) -> Result<Stmt, ParseError> {
        let start = self.expect(&TokenKind::Try)?.span.start;
        let block = self.parse_block_vec()?;
        let catch = if self.eat(&TokenKind::Catch)? {
            let param = if self.eat(&TokenKind::LParen)? {
                let p = self.parse_binding_pattern()?;
                let mut seen = HashSet::new();
                check_dup_names_in_pattern(&p, &mut seen, self.interner)?;
                self.expect(&TokenKind::RParen)?;
                Some(p)
            } else {
                None
            };
            let body = self.parse_block_vec()?;
            if let Some(ref p) = param {
                check_catch_param_redeclaration(p, &body, self.interner)?;
            }
            Some(CatchClause { param, body })
        } else {
            None
        };
        let finally = if self.eat(&TokenKind::Finally)? {
            Some(self.parse_block_vec()?)
        } else {
            None
        };
        if catch.is_none() && finally.is_none() {
            return Err(ParseError {
                message: "Missing catch or finally after try".into(),
                span: Span::new(start, self.prev_end),
                ..ParseError::default()
            });
        }
        Ok(Stmt {
            kind: StmtKind::Try { block, catch, finally },
            span: Span::new(start, self.prev_end),
        })
    }

    fn parse_module_export_name(&mut self) -> Result<(Atom, Span, bool), ParseError> {
        if let TokenKind::Str(s) = self.cur.kind.clone() {
            let tok = self.bump()?;
            if self.strict && tok.legacy_octal {
                return Err(ParseError {
                    message: "Octal escape sequences are not allowed in strict mode".into(),
                    span: tok.span,
                    ..ParseError::default()
                });
            }
            if tok.has_lone_surrogate {
                return Err(ParseError {
                    message: "Module export name must be well-formed Unicode".into(),
                    span: tok.span,
                    ..ParseError::default()
                });
            }
            let atom = self.interner.intern(&s);
            return Ok((atom, tok.span, true));
        }
        let (atom, span) = self.expect_prop_atom()?;
        Ok((atom, span, false))
    }

    fn parse_module_specifier(&mut self) -> Result<(Box<str>, Span), ParseError> {
        if let TokenKind::Str(s) = self.cur.kind.clone() {
            let tok = self.bump()?;
            if self.strict && tok.legacy_octal {
                return Err(ParseError {
                    message: "Octal escape sequences are not allowed in strict mode".into(),
                    span: tok.span,
                    ..ParseError::default()
                });
            }
            return Ok((s, tok.span));
        }
        Err(ParseError::new(
            format!(
                "Expected module specifier string, got {}",
                describe_token(&self.cur.kind, self.interner)
            ),
            self.cur.span,
        ))
    }

    fn parse_import_attributes(&mut self) -> Result<Vec<ImportAttribute>, ParseError> {
        if self.cur.line_before || self.cur.kind != TokenKind::With {
            return Ok(Vec::new());
        }
        self.bump()?; // consume `with`
        self.expect(&TokenKind::LBrace)?;
        let mut attrs = Vec::new();
        let mut seen: HashSet<Box<str>> = HashSet::new();
        while self.cur.kind != TokenKind::RBrace && self.cur.kind != TokenKind::Eof {
            let (key, key_span) = if let TokenKind::Str(s) = self.cur.kind.clone() {
                let tok = self.bump()?;
                if self.strict && tok.legacy_octal {
                    return Err(ParseError {
                        message: "Octal escape sequences are not allowed in strict mode".into(),
                        span: tok.span,
                        ..ParseError::default()
                    });
                }
                (s, tok.span)
            } else {
                let (atom, sp) = self.expect_prop_atom()?;
                (Box::<str>::from(self.interner.resolve(atom)), sp)
            };
            if !seen.insert(key.clone()) {
                return Err(ParseError {
                    message: format!("Duplicate import attribute key '{key}'"),
                    span: key_span,
                    ..ParseError::default()
                });
            }
            self.expect(&TokenKind::Colon)?;
            let (value, _) = self.parse_module_specifier()?;
            attrs.push(ImportAttribute { key, value });
            if !self.eat(&TokenKind::Comma)? {
                break;
            }
        }
        self.expect(&TokenKind::RBrace)?;
        Ok(attrs)
    }

    fn parse_export_decl(&mut self) -> Result<Stmt, ParseError> {
        let start = self.expect(&TokenKind::Export)?.span.start;
        // 1. `export * [as ModuleExportName] from "spec" [with {...}];`
        if self.eat(&TokenKind::Star)? {
            let exported = if self.is_contextual("as") {
                self.bump()?;
                Some(self.parse_module_export_name()?.0)
            } else {
                None
            };
            if !self.is_contextual("from") {
                return Err(ParseError::new(
                    format!(
                        "Expected 'from' in export *, got {}",
                        describe_token(&self.cur.kind, self.interner)
                    ),
                    self.cur.span,
                ));
            }
            self.bump()?;
            let (source, _) = self.parse_module_specifier()?;
            let attributes = self.parse_import_attributes()?;
            self.eat_semi()?;
            let span = Span::new(start, self.prev_end);
            return Ok(Stmt {
                kind: StmtKind::ExportAll(ExportAllDecl {
                    exported,
                    source,
                    attributes,
                    span,
                }),
                span,
            });
        }
        // 2. `export default ...`
        if self.eat(&TokenKind::Default)? {
            if self.cur.kind == TokenKind::Function {
                let func = self.parse_function(false, false)?;
                let span = Span::new(start, func.span.end);
                return Ok(Stmt {
                    kind: StmtKind::ExportDefault(ExportDefaultKind::FnDecl(func)),
                    span,
                });
            }
            if self.is_contextual("async") {
                let cp = self.checkpoint();
                self.bump()?;
                if self.cur.kind == TokenKind::Function && !self.cur.line_before {
                    let func = self.parse_function(true, false)?;
                    let span = Span::new(start, func.span.end);
                    return Ok(Stmt {
                        kind: StmtKind::ExportDefault(ExportDefaultKind::FnDecl(func)),
                        span,
                    });
                }
                self.restore(cp);
            }
            if self.cur.kind == TokenKind::Class {
                let cls = self.parse_class()?;
                let span = Span::new(start, cls.span.end);
                return Ok(Stmt {
                    kind: StmtKind::ExportDefault(ExportDefaultKind::ClassDecl(cls)),
                    span,
                });
            }
            let expr = self.parse_assign_expr(true)?;
            self.eat_semi()?;
            return Ok(Stmt {
                kind: StmtKind::ExportDefault(ExportDefaultKind::Expr(Box::new(expr))),
                span: Span::new(start, self.prev_end),
            });
        }
        // 3. `export { ... } [from "spec" [with {...}]];`
        if self.eat(&TokenKind::LBrace)? {
            let mut entries: Vec<(ExportSpecifier, bool, Span)> = Vec::new();
            while self.cur.kind != TokenKind::RBrace && self.cur.kind != TokenKind::Eof {
                let item_start = self.cur.span.start;
                let (local, local_span, local_is_str) = self.parse_module_export_name()?;
                let (exported, end) = if self.is_contextual("as") {
                    self.bump()?;
                    let (e, sp, _) = self.parse_module_export_name()?;
                    (e, sp.end)
                } else {
                    (local, local_span.end)
                };
                entries.push((
                    ExportSpecifier {
                        local,
                        exported,
                        span: Span::new(item_start, end),
                    },
                    local_is_str,
                    local_span,
                ));
                if !self.eat(&TokenKind::Comma)? {
                    break;
                }
            }
            self.expect(&TokenKind::RBrace)?;
            let (source, attributes) = if self.is_contextual("from") {
                self.bump()?;
                let (src, _) = self.parse_module_specifier()?;
                let attrs = self.parse_import_attributes()?;
                (Some(src), attrs)
            } else {
                for (spec, local_is_str, local_span) in &entries {
                    if *local_is_str {
                        return Err(ParseError {
                            message: "String literal export name requires a 'from' clause".into(),
                            span: *local_span,
                            ..ParseError::default()
                        });
                    }
                    self.check_ident_name(spec.local, *local_span, false)?;
                }
                (None, Vec::new())
            };
            self.eat_semi()?;
            let specifiers = entries.into_iter().map(|(s, _, _)| s).collect();
            let span = Span::new(start, self.prev_end);
            return Ok(Stmt {
                kind: StmtKind::ExportNamed(ExportNamedDecl {
                    specifiers,
                    source,
                    attributes,
                    span,
                }),
                span,
            });
        }
        // 4. `export <Declaration>` (`var`, `let`, `const`, `function`, `async function`, `class`)
        let decl = match &self.cur.kind {
            TokenKind::Var => self.parse_var_stmt(VarKind::Var)?,
            TokenKind::Let => self.parse_var_stmt(VarKind::Let)?,
            TokenKind::Const => self.parse_var_stmt(VarKind::Const)?,
            TokenKind::Function => {
                let func = self.parse_function(false, false)?;
                if func.name.is_none() {
                    return Err(ParseError {
                        message: "Exported function declaration requires a name".into(),
                        span: func.span,
                        ..ParseError::default()
                    });
                }
                let span = func.span;
                Stmt { kind: StmtKind::FnDecl(func), span }
            }
            TokenKind::Ident(_) if self.is_contextual("async") => {
                let fn_start = self.cur.span.start;
                self.bump()?;
                if self.cur.kind != TokenKind::Function || self.cur.line_before {
                    return Err(ParseError {
                        message: "Expected 'function' after 'export async'".into(),
                        span: self.cur.span,
                        ..ParseError::default()
                    });
                }
                let func = self.parse_function(true, false)?;
                if func.name.is_none() {
                    return Err(ParseError {
                        message: "Exported async function declaration requires a name".into(),
                        span: func.span,
                        ..ParseError::default()
                    });
                }
                let span = Span::new(fn_start, func.span.end);
                Stmt { kind: StmtKind::FnDecl(func), span }
            }
            TokenKind::Class => {
                let cls = self.parse_class()?;
                if cls.name.is_none() {
                    return Err(ParseError {
                        message: "Exported class declaration requires a name".into(),
                        span: cls.span,
                        ..ParseError::default()
                    });
                }
                let span = cls.span;
                Stmt { kind: StmtKind::ClassDecl(cls), span }
            }
            other => {
                return Err(ParseError::new(
                    format!(
                        "Unexpected {} after 'export'",
                        describe_token(&other, self.interner)
                    ),
                    self.cur.span,
                ));
            }
        };
        let end = decl.span.end;
        Ok(Stmt {
            kind: StmtKind::ExportDecl(Box::new(decl)),
            span: Span::new(start, end),
        })
    }

    fn parse_import_decl(&mut self) -> Result<Stmt, ParseError> {
        let start = self.expect(&TokenKind::Import)?.span.start;
        // Side-effect import: `import "spec" [with {...}];`
        if matches!(self.cur.kind, TokenKind::Str(_)) {
            let (source, _) = self.parse_module_specifier()?;
            let attributes = self.parse_import_attributes()?;
            self.eat_semi()?;
            let span = Span::new(start, self.prev_end);
            return Ok(Stmt {
                kind: StmtKind::Import(ImportDecl {
                    specifiers: Vec::new(),
                    source,
                    attributes,
                    span,
                }),
                span,
            });
        }

        let mut specifiers = Vec::new();
        if self.cur.kind == TokenKind::Star {
            self.parse_namespace_import(&mut specifiers)?;
        } else if self.cur.kind == TokenKind::LBrace {
            self.parse_named_imports(&mut specifiers)?;
        } else {
            let (local, lspan) = self.expect_binding_ident()?;
            specifiers.push(ImportSpecifier::Default { local, span: lspan });
            if self.eat(&TokenKind::Comma)? {
                if self.cur.kind == TokenKind::Star {
                    self.parse_namespace_import(&mut specifiers)?;
                } else if self.cur.kind == TokenKind::LBrace {
                    self.parse_named_imports(&mut specifiers)?;
                } else {
                    return Err(ParseError::new(
                        format!(
                            "Expected '*' or '{{' after ',' in import declaration, got {}",
                            describe_token(&self.cur.kind, self.interner)
                        ),
                        self.cur.span,
                    ));
                }
            }
        }

        if !self.is_contextual("from") {
            return Err(ParseError::new(
                format!(
                    "Expected 'from' in import declaration, got {}",
                    describe_token(&self.cur.kind, self.interner)
                ),
                self.cur.span,
            ));
        }
        self.bump()?;
        let (source, _) = self.parse_module_specifier()?;
        let attributes = self.parse_import_attributes()?;
        self.eat_semi()?;
        let span = Span::new(start, self.prev_end);
        Ok(Stmt {
            kind: StmtKind::Import(ImportDecl {
                specifiers,
                source,
                attributes,
                span,
            }),
            span,
        })
    }

    fn parse_namespace_import(&mut self, out: &mut Vec<ImportSpecifier>) -> Result<(), ParseError> {
        let start = self.expect(&TokenKind::Star)?.span.start;
        if !self.is_contextual("as") {
            return Err(ParseError::new(
                format!(
                    "Expected 'as' after '*' in import, got {}",
                    describe_token(&self.cur.kind, self.interner)
                ),
                self.cur.span,
            ));
        }
        self.bump()?;
        let (local, lspan) = self.expect_binding_ident()?;
        out.push(ImportSpecifier::Namespace {
            local,
            span: Span::new(start, lspan.end),
        });
        Ok(())
    }

    fn parse_named_imports(&mut self, out: &mut Vec<ImportSpecifier>) -> Result<(), ParseError> {
        self.expect(&TokenKind::LBrace)?;
        while self.cur.kind != TokenKind::RBrace && self.cur.kind != TokenKind::Eof {
            let item_start = self.cur.span.start;
            let (imported, imp_span, is_str) = self.parse_module_export_name()?;
            if self.is_contextual("as") {
                self.bump()?;
                let (local, loc_span) = self.expect_binding_ident()?;
                out.push(ImportSpecifier::Named {
                    imported,
                    local,
                    span: Span::new(item_start, loc_span.end),
                });
            } else {
                if is_str {
                    return Err(ParseError {
                        message: "String literal import specifier requires 'as <identifier>'".into(),
                        span: imp_span,
                        ..ParseError::default()
                    });
                }
                self.check_ident_name(imported, imp_span, true)?;
                out.push(ImportSpecifier::Named {
                    imported,
                    local: imported,
                    span: imp_span,
                });
            }
            if !self.eat(&TokenKind::Comma)? {
                break;
            }
        }
        self.expect(&TokenKind::RBrace)?;
        Ok(())
    }

    fn parse_function(&mut self, is_async: bool, is_expr: bool) -> Result<Function, ParseError> {
        let start = self.expect(&TokenKind::Function)?.span.start;
        let is_generator = self.eat(&TokenKind::Star)?;
        let prev_in_fn = self.in_function;
        let prev_async = self.in_async;
        let prev_gen = self.in_generator;
        let prev_dis_await = self.disallow_await_expr;
        let prev_dis_yield = self.disallow_yield_expr;
        let prev_dis_await_id = self.disallow_await_ident;
        let prev_super_call = self.allow_super_call;
        let prev_super_prop = self.allow_super_prop;
        let prev_field_init = self.in_class_field_init;
        let res = (|| {
            if is_expr {
                self.in_async = is_async;
                self.in_generator = is_generator;
                self.disallow_await_ident = false;
            }
            let name_with_span = if self.is_ident_like() {
                Some(self.expect_binding_ident()?)
            } else {
                None
            };
            let name = name_with_span.map(|(a, _)| a);
            self.in_function = true;
            self.in_async = is_async;
            self.in_generator = is_generator;
            self.disallow_await_ident = false;
            self.allow_super_call = false;
            self.allow_super_prop = false;
            self.in_class_field_init = false;
            self.disallow_await_expr = is_async;
            self.disallow_yield_expr = is_generator;
            let params = self.parse_param_list()?;
            self.disallow_await_expr = false;
            self.disallow_yield_expr = false;
            let (body, body_strict) = self.parse_fn_body_with_params(name_with_span, &params, false, false)?;
            Ok(Function {
                name,
                params,
                body,
                is_async,
                is_generator,
                is_arrow: false,
                is_strict: body_strict,
                span: Span::new(start, self.prev_end),
            })
        })();
        self.in_function = prev_in_fn;
        self.in_async = prev_async;
        self.in_generator = prev_gen;
        self.disallow_await_expr = prev_dis_await;
        self.disallow_yield_expr = prev_dis_yield;
        self.disallow_await_ident = prev_dis_await_id;
        self.allow_super_call = prev_super_call;
        self.allow_super_prop = prev_super_prop;
        self.in_class_field_init = prev_field_init;
        res
    }

    fn validate_fn_params_strict_and_dups(
        &self,
        fn_name: Option<(Atom, Span)>,
        params: &[Param],
        is_arrow: bool,
        is_method: bool,
    ) -> Result<(), ParseError> {
        let is_simple = params.iter().all(|p| {
            !p.is_rest && p.default.is_none() && matches!(p.pattern, BindingPattern::Ident(_, _))
        });
        if self.strict {
            if let Some((name, sp)) = fn_name {
                self.check_ident_name(name, sp, true)?;
            }
            for p in params {
                check_pattern_strict_bindings(&p.pattern, self.interner)?;
            }
        }
        if self.strict || is_arrow || is_method || !is_simple {
            let mut seen = HashSet::new();
            for p in params {
                check_dup_names_in_pattern(&p.pattern, &mut seen, self.interner)?;
            }
        }
        Ok(())
    }

    fn parse_fn_body_with_params(
        &mut self,
        fn_name: Option<(Atom, Span)>,
        params: &[Param],
        is_arrow: bool,
        is_method: bool,
    ) -> Result<(Vec<Stmt>, bool), ParseError> {
        let is_simple = params.iter().all(|p| {
            !p.is_rest && p.default.is_none() && matches!(p.pattern, BindingPattern::Ident(_, _))
        });
        self.expect(&TokenKind::LBrace)?;
        let mut stmts = Vec::new();
        let (found_strict, octal_span) = self.parse_directive_prologue(&mut stmts)?;
        if found_strict {
            if !is_simple {
                return Err(ParseError {
                    message: "Illegal 'use strict' directive in function with non-simple parameter list".into(),
                    span: Span::new(self.prev_end, self.prev_end),
                    ..ParseError::default()
                });
            }
            if let Some(sp) = octal_span {
                return Err(ParseError {
                    message: "Octal escape sequences are not allowed in strict mode".into(),
                    span: sp,
                    ..ParseError::default()
                });
            }
        }
        let prev_strict = self.strict;
        let prev_in_fn = self.in_function;
        let prev_in_loop = self.in_loop;
        let prev_in_switch = self.in_switch;
        let prev_labels = std::mem::take(&mut self.labels);
        if found_strict {
            self.strict = true;
        }
        let body_strict = self.strict;
        self.in_function = true;
        self.in_loop = 0;
        self.in_switch = 0;

        let res = (|| -> Result<(Vec<Stmt>, bool), ParseError> {
            self.validate_fn_params_strict_and_dups(fn_name, params, is_arrow, is_method)?;
            while self.cur.kind != TokenKind::RBrace && self.cur.kind != TokenKind::Eof {
                stmts.push(self.parse_stmt()?);
            }
            self.expect(&TokenKind::RBrace)?;
            check_block_redeclarations(&stmts, true, self.strict, self.interner)?;
            check_param_body_lex_collisions(params, &stmts, self.interner)?;
            Ok((stmts, body_strict))
        })();

        self.strict = prev_strict;
        self.in_function = prev_in_fn;
        self.in_loop = prev_in_loop;
        self.in_switch = prev_in_switch;
        self.labels = prev_labels;
        res
    }

    fn parse_param_list(&mut self) -> Result<Vec<Param>, ParseError> {
        self.expect(&TokenKind::LParen)?;
        let mut params = Vec::new();
        while self.cur.kind != TokenKind::RParen && self.cur.kind != TokenKind::Eof {
            let is_rest = self.eat(&TokenKind::DotDotDot)?;
            let pattern = self.parse_binding_pattern()?;
            if is_rest {
                if self.cur.kind == TokenKind::Assign {
                    return Err(ParseError {
                        message: "Rest parameter may not have a default initializer".into(),
                        span: self.cur.span,
                        ..ParseError::default()
                    });
                }
                params.push(Param { pattern, default: None, is_rest: true });
                if self.cur.kind == TokenKind::Comma {
                    return Err(ParseError {
                        message: "Rest parameter must be last formal parameter".into(),
                        span: self.cur.span,
                        ..ParseError::default()
                    });
                }
                break;
            }
            let default = if self.eat(&TokenKind::Assign)? {
                Some(self.parse_assign_expr(true)?)
            } else {
                None
            };
            params.push(Param { pattern, default, is_rest: false });
            if !self.eat(&TokenKind::Comma)? {
                break;
            }
        }
        self.expect(&TokenKind::RParen)?;
        Ok(params)
    }

    fn parse_class(&mut self) -> Result<Class, ParseError> {
        let start = self.expect(&TokenKind::Class)?.span.start;
        let prev_strict = self.strict;
        self.strict = true;
        let header_res = (|| -> Result<(Option<Atom>, Option<Box<Expr>>), ParseError> {
            let name = if self.is_ident_like() {
                Some(self.expect_binding_ident()?.0)
            } else {
                None
            };
            // ClassHeritage (`extends`) is evaluated OUTSIDE this class's private scope!
            let super_class = if self.eat(&TokenKind::Extends)? {
                Some(Box::new(self.parse_lhs_expr()?))
            } else {
                None
            };
            Ok((name, super_class))
        })();
        let (name, super_class) = match header_res {
            Ok(pair) => pair,
            Err(e) => {
                self.strict = prev_strict;
                return Err(e);
            }
        };
        self.priv_scopes.push(ClassPrivScope::default());
        let res = self.parse_class_body(start, name, super_class);
        self.strict = prev_strict;
        let scope = self.priv_scopes.pop().unwrap();
        let cls = res?;
        for (atom, sp) in scope.referenced {
            if !scope.declared.contains_key(&atom) {
                if let Some(parent) = self.priv_scopes.last_mut() {
                    parent.referenced.push((atom, sp));
                } else {
                    return Err(ParseError {
                        message: format!(
                            "Private field '{}' must be declared in an enclosing class",
                            self.interner.resolve(atom)
                        ),
                        span: sp,
                        ..ParseError::default()
                    });
                }
            }
        }
        Ok(cls)
    }

    fn parse_class_body(
        &mut self,
        start: u32,
        name: Option<Atom>,
        super_class: Option<Box<Expr>>,
    ) -> Result<Class, ParseError> {
        let has_super_class = super_class.is_some();
        self.expect(&TokenKind::LBrace)?;
        let mut constructor = None;
        let mut methods = Vec::new();
        let mut fields = Vec::new();
        let mut static_blocks = Vec::new();
        let mut elements_order = Vec::new();
        while self.cur.kind != TokenKind::RBrace && self.cur.kind != TokenKind::Eof {
            if self.eat(&TokenKind::Semi)? {
                continue;
            }
            let elem_start = self.cur.span.start;
            let mut is_static = false;
            if self.is_contextual("static") {
                let cp = self.checkpoint();
                self.bump()?;
                if self.cur.kind == TokenKind::LBrace {
                    // ES2022 Class Static Initialization Block: `static { ... }`
                    let prev_in_fn = self.in_function;
                    let prev_in_loop = self.in_loop;
                    let prev_in_switch = self.in_switch;
                    let prev_async = self.in_async;
                    let prev_gen = self.in_generator;
                    let prev_dis_await_id = self.disallow_await_ident;
                    let prev_super_call = self.allow_super_call;
                    let prev_super_prop = self.allow_super_prop;
                    let prev_field_init = self.in_class_field_init;
                    let prev_labels = std::mem::take(&mut self.labels);
                    self.in_function = false;
                    self.in_loop = 0;
                    self.in_switch = 0;
                    self.in_async = false;
                    self.in_generator = false;
                    self.disallow_await_ident = true;
                    self.allow_super_call = false;
                    self.allow_super_prop = true;
                    self.in_class_field_init = true;
                    let blk_res = self.parse_block_vec();
                    self.in_function = prev_in_fn;
                    self.in_loop = prev_in_loop;
                    self.in_switch = prev_in_switch;
                    self.in_async = prev_async;
                    self.in_generator = prev_gen;
                    self.disallow_await_ident = prev_dis_await_id;
                    self.allow_super_call = prev_super_call;
                    self.allow_super_prop = prev_super_prop;
                    self.in_class_field_init = prev_field_init;
                    self.labels = prev_labels;
                    let sb_idx = static_blocks.len();
                    static_blocks.push(blk_res?);
                    elements_order.push(ClassElemRef::StaticBlock(sb_idx));
                    continue;
                }
                if !matches!(
                    self.cur.kind,
                    TokenKind::LParen | TokenKind::Assign | TokenKind::Semi | TokenKind::RBrace
                ) {
                    is_static = true;
                } else {
                    self.restore(cp);
                }
            }
            let mut is_async = false;
            if self.is_contextual("async") {
                let cp = self.checkpoint();
                self.bump()?;
                if !self.cur.line_before
                    && !matches!(
                        self.cur.kind,
                        TokenKind::LParen | TokenKind::Assign | TokenKind::Semi | TokenKind::RBrace
                    )
                {
                    is_async = true;
                } else {
                    self.restore(cp);
                }
            }
            let is_generator = self.eat(&TokenKind::Star)?;
            let mut kind = MethodKind::Method;
            if !is_async && !is_generator && (self.is_contextual("get") || self.is_contextual("set")) {
                let is_get = self.is_contextual("get");
                let cp = self.checkpoint();
                self.bump()?;
                if !(self.cur.line_before && self.cur.kind == TokenKind::Star)
                    && !matches!(
                        self.cur.kind,
                        TokenKind::LParen | TokenKind::Assign | TokenKind::Semi | TokenKind::RBrace
                    )
                {
                    kind = if is_get { MethodKind::Getter } else { MethodKind::Setter };
                } else {
                    self.restore(cp);
                }
            }
            let (key, key_span) = self.parse_class_prop_key()?;
            let is_method_elem = self.cur.kind == TokenKind::LParen;

            if let PropKey::Private(atom) = key {
                if self.interner.resolve(atom) == "#constructor" {
                    return Err(ParseError {
                        message: "Classes may not have a private element named '#constructor'".into(),
                        span: key_span,
                        ..ParseError::default()
                    });
                }
                let decl_kind = if !is_method_elem {
                    PrivDeclKind::Field
                } else {
                    match kind {
                        MethodKind::Method => PrivDeclKind::Method,
                        MethodKind::Getter => PrivDeclKind::Getter,
                        MethodKind::Setter => PrivDeclKind::Setter,
                    }
                };
                let scope = self.priv_scopes.last_mut().unwrap();
                if let Some(&(prev_static, prev_kind)) = scope.declared.get(&atom) {
                    let ok_pair = prev_static == is_static
                        && matches!(
                            (prev_kind, decl_kind),
                            (PrivDeclKind::Getter, PrivDeclKind::Setter)
                                | (PrivDeclKind::Setter, PrivDeclKind::Getter)
                        );
                    if !ok_pair {
                        return Err(ParseError {
                            message: format!(
                                "Identifier '{}' has already been declared",
                                self.interner.resolve(atom)
                            ),
                            span: key_span,
                            ..ParseError::default()
                        });
                    }
                    scope.declared.insert(atom, (is_static, PrivDeclKind::GetterSetter));
                } else {
                    scope.declared.insert(atom, (is_static, decl_kind));
                }
            }

            if is_method_elem {
                if is_static && is_prop_key_named(&key, "prototype", self.interner) {
                    return Err(ParseError {
                        message: "Classes may not have a static property named 'prototype'".into(),
                        span: key_span,
                        ..ParseError::default()
                    });
                }
                let is_ctor_key = !is_static && is_prop_key_named(&key, "constructor", self.interner);
                if is_ctor_key {
                    if kind != MethodKind::Method || is_async || is_generator {
                        return Err(ParseError {
                            message: "Class constructor may not be an accessor, async, or generator".into(),
                            span: key_span,
                            ..ParseError::default()
                        });
                    }
                    if constructor.is_some() {
                        return Err(ParseError {
                            message: "A class may only have one constructor".into(),
                            span: key_span,
                            ..ParseError::default()
                        });
                    }
                }
                let prev_async = self.in_async;
                let prev_gen = self.in_generator;
                let prev_dis_await = self.disallow_await_expr;
                let prev_dis_yield = self.disallow_yield_expr;
                let prev_dis_await_id = self.disallow_await_ident;
                let prev_super_call = self.allow_super_call;
                let prev_super_prop = self.allow_super_prop;
                let prev_field_init = self.in_class_field_init;
                self.in_async = is_async;
                self.in_generator = is_generator;
                self.disallow_await_ident = false;
                self.allow_super_call = is_ctor_key && has_super_class;
                self.allow_super_prop = true;
                self.in_class_field_init = false;
                let parsed = (|| -> Result<_, ParseError> {
                    self.disallow_await_expr = is_async;
                    self.disallow_yield_expr = is_generator;
                    let params = self.parse_param_list()?;
                    self.disallow_await_expr = false;
                    self.disallow_yield_expr = false;
                    validate_accessor_params(kind, &params, key_span)?;
                    let body = self.parse_fn_body_with_params(None, &params, false, true)?;
                    Ok((params, body))
                })();
                self.in_async = prev_async;
                self.in_generator = prev_gen;
                self.disallow_await_expr = prev_dis_await;
                self.disallow_yield_expr = prev_dis_yield;
                self.disallow_await_ident = prev_dis_await_id;
                self.allow_super_call = prev_super_call;
                self.allow_super_prop = prev_super_prop;
                self.in_class_field_init = prev_field_init;
                let (params, (body, body_strict)) = parsed?;
                let fn_name = match &key {
                    PropKey::Ident(a) | PropKey::Private(a) => Some(*a),
                    _ => None,
                };
                let func = Function {
                    name: fn_name,
                    params,
                    body,
                    is_async,
                    is_generator,
                    is_arrow: false,
                    is_strict: body_strict,
                    span: Span::new(elem_start, self.prev_end),
                };
                if is_ctor_key {
                    constructor = Some(func);
                } else {
                    let m_idx = methods.len();
                    methods.push(ClassMethod { key, func, is_static, kind });
                    elements_order.push(ClassElemRef::Method(m_idx));
                }
            } else {
                if is_async || is_generator || kind != MethodKind::Method {
                    return Err(ParseError {
                        message: "Unexpected modifier on class field".into(),
                        span: key_span,
                        ..ParseError::default()
                    });
                }
                if is_prop_key_named(&key, "constructor", self.interner) {
                    return Err(ParseError {
                        message: "Classes may not have a field named 'constructor'".into(),
                        span: key_span,
                        ..ParseError::default()
                    });
                }
                if is_static && is_prop_key_named(&key, "prototype", self.interner) {
                    return Err(ParseError {
                        message: "Classes may not have a static property named 'prototype'".into(),
                        span: key_span,
                        ..ParseError::default()
                    });
                }
                let init = if self.eat(&TokenKind::Assign)? {
                    let prev_async = self.in_async;
                    let prev_gen = self.in_generator;
                    let prev_dis_await_id = self.disallow_await_ident;
                    let prev_super_call = self.allow_super_call;
                    let prev_super_prop = self.allow_super_prop;
                    let prev_field_init = self.in_class_field_init;
                    self.in_async = false;
                    self.in_generator = false;
                    self.disallow_await_ident = is_static;
                    self.allow_super_call = false;
                    self.allow_super_prop = true;
                    self.in_class_field_init = true;
                    let expr_res = self.parse_assign_expr(true);
                    self.in_async = prev_async;
                    self.in_generator = prev_gen;
                    self.disallow_await_ident = prev_dis_await_id;
                    self.allow_super_call = prev_super_call;
                    self.allow_super_prop = prev_super_prop;
                    self.in_class_field_init = prev_field_init;
                    Some(expr_res?)
                } else {
                    None
                };
                self.eat_semi()?;
                let f_idx = fields.len();
                fields.push(ClassField { key, init, is_static });
                elements_order.push(ClassElemRef::Field(f_idx));
            }
        }
        let end = self.expect(&TokenKind::RBrace)?.span.end;
        Ok(Class {
            name,
            super_class,
            constructor,
            methods,
            fields,
            static_blocks,
            elements_order,
            span: Span::new(start, end),
        })
    }

    fn parse_expr_stmt(&mut self) -> Result<Stmt, ParseError> {
        let expr = self.parse_expr(true)?;
        let span = expr.span;
        self.eat_semi()?;
        Ok(Stmt { kind: StmtKind::Expr(expr), span })
    }

    fn parse_expr(&mut self, allow_in: bool) -> Result<Expr, ParseError> {
        let first = self.parse_assign_expr(allow_in)?;
        if self.cur.kind != TokenKind::Comma {
            return Ok(first);
        }
        let start = first.span.start;
        let mut exprs = vec![first];
        while self.eat(&TokenKind::Comma)? {
            exprs.push(self.parse_assign_expr(allow_in)?);
        }
        Ok(Expr {
            kind: ExprKind::Sequence(exprs),
            span: Span::new(start, self.prev_end),
        })
    }

    fn try_parse_arrow(&mut self, allow_in: bool) -> Result<Option<Expr>, ParseError> {
        let cp = self.checkpoint();
        let start = self.cur.span.start;
        let mut is_async = false;
        let mut single_async_param: Option<Param> = None;
        if self.is_contextual("async") {
            let tok = self.bump()?;
            if self.cur.line_before {
                self.restore(cp);
                return Ok(None);
            }
            if self.cur.kind == TokenKind::Arrow {
                // `async => ...` is a non-async arrow with single parameter named `async`!
                let atom = self.interner.intern("async");
                single_async_param = Some(Param {
                    pattern: BindingPattern::Ident(atom, tok.span),
                    default: None,
                    is_rest: false,
                });
            } else {
                is_async = true;
            }
        }

        let prev_async_p = self.in_async;
        let prev_dis_await = self.disallow_await_expr;
        if is_async {
            self.in_async = true;
            self.disallow_await_expr = true;
        }
        let params_opt = if let Some(p) = single_async_param {
            Some(vec![p])
        } else if self.cur.kind == TokenKind::LParen {
            match self.parse_param_list() {
                Ok(p) => Some(p),
                Err(_) => None,
            }
        } else if self.is_ident_like() {
            match self.expect_binding_ident() {
                Ok((atom, span)) => Some(vec![Param {
                    pattern: BindingPattern::Ident(atom, span),
                    default: None,
                    is_rest: false,
                }]),
                Err(_) => None,
            }
        } else {
            None
        };
        self.in_async = prev_async_p;
        self.disallow_await_expr = prev_dis_await;

        let Some(params) = params_opt else {
            self.restore(cp);
            return Ok(None);
        };

        if self.cur.line_before || self.cur.kind != TokenKind::Arrow {
            self.restore(cp);
            return Ok(None);
        }
        self.bump()?; // consume `=>`

        let prev_async = self.in_async;
        let prev_gen = self.in_generator;
        let prev_dis_await_id = self.disallow_await_ident;
        self.in_async = is_async;
        self.in_generator = false;
        self.disallow_await_ident = false;
        let body_res = if self.cur.kind == TokenKind::LBrace {
            self.parse_fn_body_with_params(None, &params, true, false)
        } else {
            let cur_strict = self.strict;
            self.validate_fn_params_strict_and_dups(None, &params, true, false)
                .and_then(|()| {
                    let prev_in_fn = self.in_function;
                    let prev_in_loop = self.in_loop;
                    let prev_in_switch = self.in_switch;
                    let prev_labels = std::mem::take(&mut self.labels);
                    self.in_function = true;
                    self.in_loop = 0;
                    self.in_switch = 0;
                    let e_res = self.parse_assign_expr(allow_in);
                    self.in_function = prev_in_fn;
                    self.in_loop = prev_in_loop;
                    self.in_switch = prev_in_switch;
                    self.labels = prev_labels;
                    e_res.map(|expr| {
                        let span = expr.span;
                        (vec![Stmt { kind: StmtKind::Return(Some(expr)), span }], cur_strict)
                    })
                })
        };
        self.in_async = prev_async;
        self.in_generator = prev_gen;
        self.disallow_await_ident = prev_dis_await_id;
        let (body, body_strict) = body_res?;

        let span = Span::new(start, self.prev_end);
        Ok(Some(Expr {
            kind: ExprKind::Arrow(Box::new(Function {
                name: None,
                params,
                body,
                is_async,
                is_generator: false,
                is_arrow: true,
                is_strict: body_strict,
                span,
            })),
            span,
        }))
    }

    fn parse_assign_expr(&mut self, allow_in: bool) -> Result<Expr, ParseError> {
        self.with_depth(|p| p.parse_assign_expr_inner(allow_in))
    }

    fn parse_assign_expr_inner(&mut self, allow_in: bool) -> Result<Expr, ParseError> {
        if self.cur.kind == TokenKind::LParen || self.is_ident_like() {
            if let Some(arrow) = self.try_parse_arrow(allow_in)? {
                return Ok(arrow);
            }
        }
        if self.cur.kind == TokenKind::Yield && self.in_generator {
            if self.disallow_yield_expr {
                return Err(ParseError {
                    message: "Yield expression is not allowed in formal parameter".into(),
                    span: self.cur.span,
                    ..ParseError::default()
                });
            }
            let start = self.bump()?.span.start;
            let delegate = !self.cur.line_before && self.eat(&TokenKind::Star)?;
            let arg = if delegate {
                Some(Box::new(self.parse_assign_expr(allow_in)?))
            } else if self.cur.line_before
                || matches!(
                    self.cur.kind,
                    TokenKind::Semi
                        | TokenKind::RBrace
                        | TokenKind::RParen
                        | TokenKind::RBracket
                        | TokenKind::Comma
                        | TokenKind::Colon
                        | TokenKind::Eof
                )
            {
                None
            } else {
                Some(Box::new(self.parse_assign_expr(allow_in)?))
            };
            return Ok(Expr {
                kind: ExprKind::Yield { arg, delegate },
                span: Span::new(start, self.prev_end),
            });
        }

        let lhs = self.parse_conditional_expr(allow_in)?;
        let op = match self.cur.kind {
            TokenKind::Assign => AssignOp::Assign,
            TokenKind::PlusAssign => AssignOp::AddAssign,
            TokenKind::MinusAssign => AssignOp::SubAssign,
            TokenKind::StarAssign => AssignOp::MulAssign,
            TokenKind::SlashAssign => AssignOp::DivAssign,
            TokenKind::PercentAssign => AssignOp::ModAssign,
            TokenKind::StarStarAssign => AssignOp::PowAssign,
            TokenKind::AmpAssign => AssignOp::BitAndAssign,
            TokenKind::PipeAssign => AssignOp::BitOrAssign,
            TokenKind::CaretAssign => AssignOp::BitXorAssign,
            TokenKind::ShlAssign => AssignOp::ShlAssign,
            TokenKind::ShrAssign => AssignOp::ShrAssign,
            TokenKind::UshrAssign => AssignOp::UshrAssign,
            TokenKind::AndAssign => AssignOp::AndAssign,
            TokenKind::OrAssign => AssignOp::OrAssign,
            TokenKind::NullishAssign => AssignOp::NullishAssign,
            _ => return Ok(lhs),
        };
        self.validate_assign_target(&lhs, op != AssignOp::Assign)?;
        self.bump()?;
        let rhs = self.parse_assign_expr(allow_in)?;
        let span = lhs.span.merge(rhs.span);
        Ok(Expr {
            kind: ExprKind::Assign {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            },
            span,
        })
    }

    fn parse_conditional_expr(&mut self, allow_in: bool) -> Result<Expr, ParseError> {
        let test = self.parse_binary_expr(allow_in, 1)?;
        if !self.eat(&TokenKind::Question)? {
            return Ok(test);
        }
        let consequent = self.parse_assign_expr(true)?;
        self.expect(&TokenKind::Colon)?;
        let alternate = self.parse_assign_expr(allow_in)?;
        let span = test.span.merge(alternate.span);
        Ok(Expr {
            kind: ExprKind::Conditional {
                test: Box::new(test),
                consequent: Box::new(consequent),
                alternate: Box::new(alternate),
            },
            span,
        })
    }

    fn binary_prec(&self, allow_in: bool) -> Option<(u8, bool)> {
        // (precedence, right_assoc)
        match self.cur.kind {
            TokenKind::Nullish => Some((1, false)),
            TokenKind::Or => Some((2, false)),
            TokenKind::And => Some((3, false)),
            TokenKind::Pipe => Some((4, false)),
            TokenKind::Caret => Some((5, false)),
            TokenKind::Amp => Some((6, false)),
            TokenKind::EqEq | TokenKind::NotEq | TokenKind::StrictEq | TokenKind::StrictNotEq => Some((7, false)),
            TokenKind::Lt | TokenKind::Lte | TokenKind::Gt | TokenKind::Gte | TokenKind::Instanceof => Some((8, false)),
            TokenKind::In if allow_in => Some((8, false)),
            TokenKind::Shl | TokenKind::Shr | TokenKind::Ushr => Some((9, false)),
            TokenKind::Plus | TokenKind::Minus => Some((10, false)),
            TokenKind::Star | TokenKind::Slash | TokenKind::Percent => Some((11, false)),
            TokenKind::StarStar => Some((12, true)),
            _ => None,
        }
    }

    fn parse_binary_expr(&mut self, allow_in: bool, min_prec: u8) -> Result<Expr, ParseError> {
        let mut lhs = if allow_in && min_prec <= 8 {
            if let TokenKind::PrivateIdent(prop) = self.cur.kind {
                let tok = self.bump()?;
                self.record_private_ref(prop, tok.span)?;
                if !self.eat(&TokenKind::In)? {
                    return Err(ParseError {
                        message: format!(
                            "Unexpected private identifier '{}' (expected 'in')",
                            self.interner.resolve(prop)
                        ),
                        span: tok.span,
                        ..ParseError::default()
                    });
                }
                let rhs = self.parse_binary_expr(allow_in, 9)?;
                let span = tok.span.merge(rhs.span);
                Expr {
                    kind: ExprKind::PrivateIn { prop, rhs: Box::new(rhs) },
                    span,
                }
            } else {
                self.parse_unary_expr()?
            }
        } else {
            self.parse_unary_expr()?
        };
        while let Some((prec, right_assoc)) = self.binary_prec(allow_in) {
            if prec < min_prec {
                break;
            }
            let op_tok = self.bump()?;
            if op_tok.kind == TokenKind::StarStar
                && matches!(lhs.kind, ExprKind::Unary { .. } | ExprKind::Await(_))
            {
                return Err(ParseError {
                    message: "Unary operator used immediately before exponentiation expression".into(),
                    span: op_tok.span,
                    ..ParseError::default()
                });
            }
            let next_min = if right_assoc { prec } else { prec + 1 };
            let rhs = if right_assoc {
                self.with_depth(|p| p.parse_binary_expr(allow_in, next_min))?
            } else {
                self.parse_binary_expr(allow_in, next_min)?
            };
            let span = lhs.span.merge(rhs.span);
            lhs = match op_tok.kind {
                TokenKind::Nullish => {
                    if matches!(
                        lhs.kind,
                        ExprKind::Logical { op: LogicalOp::And | LogicalOp::Or, .. }
                    ) || matches!(
                        rhs.kind,
                        ExprKind::Logical { op: LogicalOp::And | LogicalOp::Or, .. }
                    ) {
                        return Err(ParseError {
                            message: "Cannot mix '??' with '&&' or '||' without parentheses".into(),
                            span: op_tok.span,
                            ..ParseError::default()
                        });
                    }
                    Expr {
                        kind: ExprKind::Logical { op: LogicalOp::Nullish, lhs: Box::new(lhs), rhs: Box::new(rhs) },
                        span,
                    }
                }
                TokenKind::Or => {
                    if matches!(lhs.kind, ExprKind::Logical { op: LogicalOp::Nullish, .. })
                        || matches!(rhs.kind, ExprKind::Logical { op: LogicalOp::Nullish, .. })
                    {
                        return Err(ParseError {
                            message: "Cannot mix '??' with '&&' or '||' without parentheses".into(),
                            span: op_tok.span,
                            ..ParseError::default()
                        });
                    }
                    Expr {
                        kind: ExprKind::Logical { op: LogicalOp::Or, lhs: Box::new(lhs), rhs: Box::new(rhs) },
                        span,
                    }
                }
                TokenKind::And => {
                    if matches!(lhs.kind, ExprKind::Logical { op: LogicalOp::Nullish, .. })
                        || matches!(rhs.kind, ExprKind::Logical { op: LogicalOp::Nullish, .. })
                    {
                        return Err(ParseError {
                            message: "Cannot mix '??' with '&&' or '||' without parentheses".into(),
                            span: op_tok.span,
                            ..ParseError::default()
                        });
                    }
                    Expr {
                        kind: ExprKind::Logical { op: LogicalOp::And, lhs: Box::new(lhs), rhs: Box::new(rhs) },
                        span,
                    }
                }
                other => {
                    let bin = match other {
                        TokenKind::Pipe => BinaryOp::BitOr,
                        TokenKind::Caret => BinaryOp::BitXor,
                        TokenKind::Amp => BinaryOp::BitAnd,
                        TokenKind::EqEq => BinaryOp::Eq,
                        TokenKind::NotEq => BinaryOp::Neq,
                        TokenKind::StrictEq => BinaryOp::StrictEq,
                        TokenKind::StrictNotEq => BinaryOp::StrictNeq,
                        TokenKind::Lt => BinaryOp::Lt,
                        TokenKind::Lte => BinaryOp::Lte,
                        TokenKind::Gt => BinaryOp::Gt,
                        TokenKind::Gte => BinaryOp::Gte,
                        TokenKind::In => BinaryOp::In,
                        TokenKind::Instanceof => BinaryOp::Instanceof,
                        TokenKind::Shl => BinaryOp::Shl,
                        TokenKind::Shr => BinaryOp::Shr,
                        TokenKind::Ushr => BinaryOp::Ushr,
                        TokenKind::Plus => BinaryOp::Add,
                        TokenKind::Minus => BinaryOp::Sub,
                        TokenKind::Star => BinaryOp::Mul,
                        TokenKind::Slash => BinaryOp::Div,
                        TokenKind::Percent => BinaryOp::Mod,
                        TokenKind::StarStar => BinaryOp::Pow,
                        _ => unreachable!(),
                    };
                    Expr {
                        kind: ExprKind::Binary { op: bin, lhs: Box::new(lhs), rhs: Box::new(rhs) },
                        span,
                    }
                }
            };
        }
        Ok(lhs)
    }

    fn parse_unary_expr(&mut self) -> Result<Expr, ParseError> {
        self.with_depth(|p| p.parse_unary_expr_inner())
    }

    fn parse_unary_expr_inner(&mut self) -> Result<Expr, ParseError> {
        let start = self.cur.span.start;
        match self.cur.kind {
            TokenKind::Minus => {
                self.bump()?;
                let arg = self.parse_unary_expr()?;
                let span = Span::new(start, arg.span.end);
                Ok(Expr { kind: ExprKind::Unary { op: UnaryOp::Neg, arg: Box::new(arg) }, span })
            }
            TokenKind::Plus => {
                self.bump()?;
                let arg = self.parse_unary_expr()?;
                let span = Span::new(start, arg.span.end);
                Ok(Expr { kind: ExprKind::Unary { op: UnaryOp::Plus, arg: Box::new(arg) }, span })
            }
            TokenKind::Bang => {
                self.bump()?;
                let arg = self.parse_unary_expr()?;
                let span = Span::new(start, arg.span.end);
                Ok(Expr { kind: ExprKind::Unary { op: UnaryOp::Not, arg: Box::new(arg) }, span })
            }
            TokenKind::Tilde => {
                self.bump()?;
                let arg = self.parse_unary_expr()?;
                let span = Span::new(start, arg.span.end);
                Ok(Expr { kind: ExprKind::Unary { op: UnaryOp::BitNot, arg: Box::new(arg) }, span })
            }
            TokenKind::Typeof => {
                self.bump()?;
                let arg = self.parse_unary_expr()?;
                let span = Span::new(start, arg.span.end);
                Ok(Expr { kind: ExprKind::Unary { op: UnaryOp::Typeof, arg: Box::new(arg) }, span })
            }
            TokenKind::Void => {
                self.bump()?;
                let arg = self.parse_unary_expr()?;
                let span = Span::new(start, arg.span.end);
                Ok(Expr { kind: ExprKind::Unary { op: UnaryOp::Void, arg: Box::new(arg) }, span })
            }
            TokenKind::Delete => {
                self.bump()?;
                let arg = self.parse_unary_expr()?;
                if matches!(arg.kind, ExprKind::PrivateMember { .. }) {
                    return Err(ParseError {
                        message: "Private fields can not be deleted".into(),
                        span: Span::new(start, arg.span.end),
                        ..ParseError::default()
                    });
                }
                if self.strict && matches!(arg.kind, ExprKind::Ident(_)) {
                    return Err(ParseError {
                        message: "Delete of an unqualified identifier in strict mode".into(),
                        span: Span::new(start, arg.span.end),
                        ..ParseError::default()
                    });
                }
                let span = Span::new(start, arg.span.end);
                Ok(Expr { kind: ExprKind::Unary { op: UnaryOp::Delete, arg: Box::new(arg) }, span })
            }
            TokenKind::Await if self.in_async => {
                if self.disallow_await_expr {
                    return Err(ParseError {
                        message: "Await expression is not allowed in formal parameter".into(),
                        span: self.cur.span,
                        ..ParseError::default()
                    });
                }
                self.bump()?;
                let arg = self.parse_unary_expr()?;
                let span = Span::new(start, arg.span.end);
                Ok(Expr { kind: ExprKind::Await(Box::new(arg)), span })
            }
            TokenKind::PlusPlus => {
                self.bump()?;
                let arg = self.parse_unary_expr()?;
                self.validate_assign_target(&arg, true)?;
                let span = Span::new(start, arg.span.end);
                Ok(Expr {
                    kind: ExprKind::Update { op: UpdateOp::Inc, prefix: true, arg: Box::new(arg) },
                    span,
                })
            }
            TokenKind::MinusMinus => {
                self.bump()?;
                let arg = self.parse_unary_expr()?;
                self.validate_assign_target(&arg, true)?;
                let span = Span::new(start, arg.span.end);
                Ok(Expr {
                    kind: ExprKind::Update { op: UpdateOp::Dec, prefix: true, arg: Box::new(arg) },
                    span,
                })
            }
            _ => self.parse_postfix_expr(),
        }
    }

    fn parse_postfix_expr(&mut self) -> Result<Expr, ParseError> {
        let expr = self.parse_lhs_expr()?;
        if !self.cur.line_before {
            if self.cur.kind == TokenKind::PlusPlus {
                self.validate_assign_target(&expr, true)?;
                let tok = self.bump()?;
                let span = expr.span.merge(tok.span);
                return Ok(Expr {
                    kind: ExprKind::Update { op: UpdateOp::Inc, prefix: false, arg: Box::new(expr) },
                    span,
                });
            }
            if self.cur.kind == TokenKind::MinusMinus {
                self.validate_assign_target(&expr, true)?;
                let tok = self.bump()?;
                let span = expr.span.merge(tok.span);
                return Ok(Expr {
                    kind: ExprKind::Update { op: UpdateOp::Dec, prefix: false, arg: Box::new(expr) },
                    span,
                });
            }
        }
        Ok(expr)
    }

    fn parse_lhs_expr(&mut self) -> Result<Expr, ParseError> {
        let mut expr = if self.cur.kind == TokenKind::New {
            self.parse_new_expr()?
        } else {
            self.parse_primary_expr()?
        };
        loop {
            match self.cur.kind {
                TokenKind::Dot => {
                    self.bump()?;
                    if let TokenKind::PrivateIdent(prop) = self.cur.kind {
                        if matches!(expr.kind, ExprKind::Super) {
                            return Err(ParseError {
                                message: "Private fields cannot be accessed on super".into(),
                                span: self.cur.span,
                                ..ParseError::default()
                            });
                        }
                        let tok = self.bump()?;
                        self.record_private_ref(prop, tok.span)?;
                        let span = expr.span.merge(tok.span);
                        expr = Expr {
                            kind: ExprKind::PrivateMember {
                                object: Box::new(expr),
                                prop,
                                optional: false,
                            },
                            span,
                        };
                    } else {
                        if matches!(expr.kind, ExprKind::Super) && !self.allow_super_prop {
                            return Err(ParseError {
                                message: "'super' property access is not allowed here".into(),
                                span: expr.span,
                                ..ParseError::default()
                            });
                        }
                        let (prop, prop_span) = self.expect_prop_atom()?;
                        let span = expr.span.merge(prop_span);
                        expr = Expr {
                            kind: ExprKind::Member { object: Box::new(expr), prop, optional: false },
                            span,
                        };
                    }
                }
                TokenKind::QuestionDot => {
                    if matches!(expr.kind, ExprKind::Super) {
                        return Err(ParseError {
                            message: "Optional chaining cannot be used with super".into(),
                            span: self.cur.span,
                            ..ParseError::default()
                        });
                    }
                    self.bump()?;
                    if self.cur.kind == TokenKind::LBracket {
                        self.bump()?;
                        let index = self.parse_expr(true)?;
                        let end = self.expect(&TokenKind::RBracket)?.span.end;
                        let span = Span::new(expr.span.start, end);
                        expr = Expr {
                            kind: ExprKind::Index {
                                object: Box::new(expr),
                                index: Box::new(index),
                                optional: true,
                            },
                            span,
                        };
                    } else if self.cur.kind == TokenKind::LParen {
                        let args = self.parse_call_args()?;
                        let span = Span::new(expr.span.start, self.prev_end);
                        expr = Expr {
                            kind: ExprKind::Call { callee: Box::new(expr), args, optional: true },
                            span,
                        };
                    } else if let TokenKind::PrivateIdent(prop) = self.cur.kind {
                        let tok = self.bump()?;
                        self.record_private_ref(prop, tok.span)?;
                        let span = expr.span.merge(tok.span);
                        expr = Expr {
                            kind: ExprKind::PrivateMember {
                                object: Box::new(expr),
                                prop,
                                optional: true,
                            },
                            span,
                        };
                    } else {
                        let (prop, prop_span) = self.expect_prop_atom()?;
                        let span = expr.span.merge(prop_span);
                        expr = Expr {
                            kind: ExprKind::Member { object: Box::new(expr), prop, optional: true },
                            span,
                        };
                    }
                }
                TokenKind::LBracket => {
                    if matches!(expr.kind, ExprKind::Super) && !self.allow_super_prop {
                        return Err(ParseError {
                            message: "'super' property access is not allowed here".into(),
                            span: expr.span,
                            ..ParseError::default()
                        });
                    }
                    self.bump()?;
                    let index = self.parse_expr(true)?;
                    let end = self.expect(&TokenKind::RBracket)?.span.end;
                    let span = Span::new(expr.span.start, end);
                    expr = Expr {
                        kind: ExprKind::Index {
                            object: Box::new(expr),
                            index: Box::new(index),
                            optional: false,
                        },
                        span,
                    };
                }
                TokenKind::LParen => {
                    if matches!(expr.kind, ExprKind::Super) && !self.allow_super_call {
                        return Err(ParseError {
                            message: "'super()' call is only allowed in derived class constructors".into(),
                            span: expr.span,
                            ..ParseError::default()
                        });
                    }
                    let args = self.parse_call_args()?;
                    let span = Span::new(expr.span.start, self.prev_end);
                    expr = Expr {
                        kind: ExprKind::Call { callee: Box::new(expr), args, optional: false },
                        span,
                    };
                }
                TokenKind::TemplateNoSub(_) | TokenKind::TemplateHead(_) => {
                    if matches!(expr.kind, ExprKind::Super) {
                        return Err(ParseError {
                            message: "Unexpected 'super' before tagged template".into(),
                            span: expr.span,
                            ..ParseError::default()
                        });
                    }
                    if is_optional_chain_expr(&expr) {
                        return Err(ParseError {
                            message: "Invalid tagged template on optional chain".into(),
                            span: self.cur.span,
                            ..ParseError::default()
                        });
                    }
                    expr = self.parse_tagged_template(expr)?;
                }
                _ => break,
            }
        }
        if matches!(expr.kind, ExprKind::Super) {
            return Err(ParseError {
                message: "'super' keyword unexpected here".into(),
                span: expr.span,
                ..ParseError::default()
            });
        }
        Ok(expr)
    }

    fn parse_tagged_template(&mut self, tag: Expr) -> Result<Expr, ParseError> {
        let start = tag.span.start;
        let mut cooked: Vec<Option<Box<str>>> = Vec::new();
        let mut raw: Vec<Box<str>> = Vec::new();
        let mut exprs: Vec<Expr> = Vec::new();

        match self.cur.kind.clone() {
            TokenKind::TemplateNoSub(s) => {
                let raw_s: Box<str> = self.lexer.last_template_raw().into();
                let inv = self.lexer.last_template_invalid_escape() || self.cur.legacy_octal;
                self.bump()?;
                cooked.push(if inv { None } else { Some(s) });
                raw.push(raw_s);
            }
            TokenKind::TemplateHead(head) => {
                let head_raw: Box<str> = self.lexer.last_template_raw().into();
                let head_inv = self.lexer.last_template_invalid_escape() || self.cur.legacy_octal;
                self.bump()?;
                cooked.push(if head_inv { None } else { Some(head) });
                raw.push(head_raw);
                loop {
                    let expr = self.parse_expr(true)?;
                    exprs.push(expr);
                    if self.cur.kind != TokenKind::RBrace {
                        return Err(ParseError::new(
                            format!(
                                "Expected '}}' in template literal, got {}",
                                describe_token(&self.cur.kind, self.interner)
                            ),
                            self.cur.span,
                        ));
                    }
                    let tail_tok = self.lexer.next_template_tail()?;
                    let seg_raw: Box<str> = self.lexer.last_template_raw().into();
                    let seg_inv =
                        self.lexer.last_template_invalid_escape() || tail_tok.legacy_octal;
                    self.prev_end = tail_tok.span.end;
                    match tail_tok.kind {
                        TokenKind::TemplateTail(s) => {
                            cooked.push(if seg_inv { None } else { Some(s) });
                            raw.push(seg_raw);
                            self.cur = self.lexer.next_token(self.interner)?;
                            break;
                        }
                        TokenKind::TemplateMid(s) => {
                            cooked.push(if seg_inv { None } else { Some(s) });
                            raw.push(seg_raw);
                            self.cur = self.lexer.next_token(self.interner)?;
                        }
                        _ => unreachable!(),
                    }
                }
            }
            _ => unreachable!(),
        }

        let span = Span::new(start, self.prev_end);
        let template_obj = Expr {
            kind: ExprKind::TemplateObject { cooked, raw },
            span,
        };
        let mut call_args = Vec::with_capacity(1 + exprs.len());
        call_args.push(CallArg::Expr(template_obj));
        for e in exprs {
            call_args.push(CallArg::Expr(e));
        }
        Ok(Expr {
            kind: ExprKind::Call {
                callee: Box::new(tag),
                args: call_args,
                optional: false,
            },
            span,
        })
    }

    fn parse_new_expr(&mut self) -> Result<Expr, ParseError> {
        self.with_depth(|p| p.parse_new_expr_inner())
    }

    fn parse_new_expr_inner(&mut self) -> Result<Expr, ParseError> {
        let start = self.expect(&TokenKind::New)?.span.start;
        if self.eat(&TokenKind::Dot)? {
            let escaped = self.cur.escaped;
            let (prop, prop_span) = self.expect_ident()?;
            if !escaped && self.interner.resolve(prop) == "target" {
                if !self.in_function && !self.in_class_field_init {
                    return Err(ParseError {
                        message: "new.target expression is not allowed here".into(),
                        span: Span::new(start, prop_span.end),
                        ..ParseError::default()
                    });
                }
                return Ok(Expr {
                    kind: ExprKind::NewTarget,
                    span: Span::new(start, prop_span.end),
                });
            }
            return Err(ParseError {
                message: format!(
                    "Expected 'target' after 'new.', got '{}'",
                    self.interner.resolve(prop)
                ),
                span: prop_span,
                ..ParseError::default()
            });
        }
        let mut callee = if self.cur.kind == TokenKind::New {
            self.parse_new_expr()?
        } else if self.cur.kind == TokenKind::Import {
            let imp_start = self.bump()?.span.start;
            if self.eat(&TokenKind::Dot)? {
                let ex = self.parse_import_meta_tail(imp_start)?;
                if matches!(ex.kind, ExprKind::DynamicImport { .. }) {
                    return Err(ParseError {
                        message: "Cannot use 'new' with dynamic import()".into(),
                        span: ex.span,
                        ..ParseError::default()
                    });
                }
                ex
            } else {
                return Err(ParseError {
                    message: "Cannot use 'new' with dynamic import()".into(),
                    span: Span::new(imp_start, self.cur.span.end),
                    ..ParseError::default()
                });
            }
        } else {
            self.parse_primary_expr()?
        };
        loop {
            match self.cur.kind {
                TokenKind::Dot => {
                    self.bump()?;
                    if let TokenKind::PrivateIdent(prop) = self.cur.kind {
                        if matches!(callee.kind, ExprKind::Super) {
                            return Err(ParseError {
                                message: "Private fields cannot be accessed on super".into(),
                                span: self.cur.span,
                                ..ParseError::default()
                            });
                        }
                        let tok = self.bump()?;
                        self.record_private_ref(prop, tok.span)?;
                        let span = callee.span.merge(tok.span);
                        callee = Expr {
                            kind: ExprKind::PrivateMember {
                                object: Box::new(callee),
                                prop,
                                optional: false,
                            },
                            span,
                        };
                    } else {
                        if matches!(callee.kind, ExprKind::Super) && !self.allow_super_prop {
                            return Err(ParseError {
                                message: "'super' property access is not allowed here".into(),
                                span: callee.span,
                                ..ParseError::default()
                            });
                        }
                        let (prop, prop_span) = self.expect_prop_atom()?;
                        let span = callee.span.merge(prop_span);
                        callee = Expr {
                            kind: ExprKind::Member { object: Box::new(callee), prop, optional: false },
                            span,
                        };
                    }
                }
                TokenKind::LBracket => {
                    if matches!(callee.kind, ExprKind::Super) && !self.allow_super_prop {
                        return Err(ParseError {
                            message: "'super' property access is not allowed here".into(),
                            span: callee.span,
                            ..ParseError::default()
                        });
                    }
                    self.bump()?;
                    let index = self.parse_expr(true)?;
                    let end = self.expect(&TokenKind::RBracket)?.span.end;
                    let span = Span::new(callee.span.start, end);
                    callee = Expr {
                        kind: ExprKind::Index {
                            object: Box::new(callee),
                            index: Box::new(index),
                            optional: false,
                        },
                        span,
                    };
                }
                TokenKind::TemplateNoSub(_) | TokenKind::TemplateHead(_) => {
                    callee = self.parse_tagged_template(callee)?;
                }
                _ => break,
            }
        }
        if matches!(callee.kind, ExprKind::Super) {
            return Err(ParseError {
                message: "'super' cannot be used with 'new'".into(),
                span: callee.span,
                ..ParseError::default()
            });
        }
        let args = if self.cur.kind == TokenKind::LParen {
            self.parse_call_args()?
        } else {
            Vec::new()
        };
        Ok(Expr {
            kind: ExprKind::New { callee: Box::new(callee), args },
            span: Span::new(start, self.prev_end),
        })
    }

    fn parse_call_args(&mut self) -> Result<Vec<CallArg>, ParseError> {
        self.expect(&TokenKind::LParen)?;
        let mut args = Vec::new();
        while self.cur.kind != TokenKind::RParen && self.cur.kind != TokenKind::Eof {
            if self.eat(&TokenKind::DotDotDot)? {
                args.push(CallArg::Spread(self.parse_assign_expr(true)?));
            } else {
                args.push(CallArg::Expr(self.parse_assign_expr(true)?));
            }
            if !self.eat(&TokenKind::Comma)? {
                break;
            }
        }
        self.expect(&TokenKind::RParen)?;
        Ok(args)
    }

    fn parse_primary_expr(&mut self) -> Result<Expr, ParseError> {
        let start = self.cur.span.start;
        // Handle regex literals starting with `/` or `/=`
        if matches!(self.cur.kind, TokenKind::Slash | TokenKind::SlashAssign) {
            let tok = self.lexer.lex_regexp(start as usize)?;
            let next = self.lexer.next_token(self.interner)?;
            self.prev_end = tok.span.end;
            self.cur = next;
            if let TokenKind::RegExp(pattern, flags) = tok.kind {
                return Ok(Expr {
                    kind: ExprKind::RegExp { pattern, flags },
                    span: tok.span,
                });
            }
        }

        match self.cur.kind.clone() {
            TokenKind::Null => {
                let tok = self.bump()?;
                Ok(Expr { kind: ExprKind::Null, span: tok.span })
            }
            TokenKind::True => {
                let tok = self.bump()?;
                Ok(Expr { kind: ExprKind::Bool(true), span: tok.span })
            }
            TokenKind::False => {
                let tok = self.bump()?;
                Ok(Expr { kind: ExprKind::Bool(false), span: tok.span })
            }
            TokenKind::Int(i) => {
                let tok = self.bump()?;
                if self.strict && tok.legacy_octal {
                    return Err(ParseError {
                        message: "Octal literals are not allowed in strict mode".into(),
                        span: tok.span,
                        ..ParseError::default()
                    });
                }
                Ok(Expr { kind: ExprKind::Int(i), span: tok.span })
            }
            TokenKind::Float(f) => {
                let tok = self.bump()?;
                if self.strict && tok.legacy_octal {
                    return Err(ParseError {
                        message: "Octal literals are not allowed in strict mode".into(),
                        span: tok.span,
                        ..ParseError::default()
                    });
                }
                Ok(Expr { kind: ExprKind::Float(f), span: tok.span })
            }
            TokenKind::BigInt(dec) => {
                let tok = self.bump()?;
                Ok(Expr { kind: ExprKind::BigInt(dec), span: tok.span })
            }
            TokenKind::Str(s) => {
                let tok = self.bump()?;
                if self.strict && tok.legacy_octal {
                    return Err(ParseError {
                        message: "Octal escape sequences are not allowed in strict mode".into(),
                        span: tok.span,
                        ..ParseError::default()
                    });
                }
                Ok(Expr { kind: ExprKind::Str(s), span: tok.span })
            }
            TokenKind::TemplateNoSub(s) => {
                let inv = self.lexer.last_template_invalid_escape();
                let tok = self.bump()?;
                if tok.legacy_octal || inv {
                    return Err(ParseError {
                        message: "Invalid escape sequence in template literal".into(),
                        span: tok.span,
                        ..ParseError::default()
                    });
                }
                Ok(Expr { kind: ExprKind::Str(s), span: tok.span })
            }
            TokenKind::TemplateHead(head) => self.parse_template_expr(start, head),
            TokenKind::This => {
                let tok = self.bump()?;
                Ok(Expr { kind: ExprKind::This, span: tok.span })
            }
            TokenKind::Super => {
                let tok = self.bump()?;
                Ok(Expr { kind: ExprKind::Super, span: tok.span })
            }
            TokenKind::Ident(atom) => {
                if !self.cur.escaped && self.interner.resolve(atom) == "async" {
                    let cp = self.checkpoint();
                    self.bump()?;
                    if self.cur.kind == TokenKind::Function && !self.cur.line_before {
                        let func = self.parse_function(true, true)?;
                        let span = Span::new(start, func.span.end);
                        return Ok(Expr { kind: ExprKind::FnExpr(Box::new(func)), span });
                    }
                    self.restore(cp);
                }
                let tok = self.bump()?;
                self.check_ident_name(atom, tok.span, false)?;
                if self.in_class_field_init && atom == atoms::ARGUMENTS {
                    return Err(ParseError {
                        message: "'arguments' is not allowed in class field initializer".into(),
                        span: tok.span,
                        ..ParseError::default()
                    });
                }
                Ok(Expr { kind: ExprKind::Ident(atom), span: tok.span })
            }
            TokenKind::Let if !self.strict => {
                let tok = self.bump()?;
                let atom = self.interner.intern("let");
                Ok(Expr { kind: ExprKind::Ident(atom), span: tok.span })
            }
            TokenKind::Await if !self.in_async && !self.disallow_await_ident => {
                let tok = self.bump()?;
                let atom = self.interner.intern("await");
                Ok(Expr { kind: ExprKind::Ident(atom), span: tok.span })
            }
            TokenKind::Yield if !self.in_generator && !self.strict => {
                let tok = self.bump()?;
                let atom = self.interner.intern("yield");
                Ok(Expr { kind: ExprKind::Ident(atom), span: tok.span })
            }
            TokenKind::LParen => {
                self.bump()?;
                let expr = self.parse_expr(true)?;
                let end = self.expect(&TokenKind::RParen)?.span.end;
                let span = Span::new(start, end);
                if matches!(
                    expr.kind,
                    ExprKind::Ident(_)
                        | ExprKind::Array(_)
                        | ExprKind::Object(_)
                        | ExprKind::Unary { .. }
                        | ExprKind::Await(_)
                        | ExprKind::Logical { .. }
                ) || Self::expr_is_optional_chain(&expr)
                {
                    Ok(Expr { kind: ExprKind::Paren(Box::new(expr)), span })
                } else {
                    Ok(Expr { kind: expr.kind, span })
                }
            }
            TokenKind::LBracket => self.parse_array_literal(),
            TokenKind::LBrace => self.parse_object_literal(),
            TokenKind::Function => {
                let func = self.parse_function(false, true)?;
                let span = func.span;
                Ok(Expr { kind: ExprKind::FnExpr(Box::new(func)), span })
            }
            TokenKind::Class => {
                let cls = self.parse_class()?;
                let span = cls.span;
                Ok(Expr { kind: ExprKind::ClassExpr(Box::new(cls)), span })
            }
            TokenKind::Import => {
                let imp_start = self.bump()?.span.start;
                if self.eat(&TokenKind::Dot)? {
                    self.parse_import_meta_tail(imp_start)
                } else if self.eat(&TokenKind::LParen)? {
                    self.parse_dynamic_import_args(imp_start, ImportPhase::Eval)
                } else {
                    Err(ParseError::new(
                        format!(
                            "Unexpected {} after 'import' in expression",
                            describe_token(&self.cur.kind, self.interner)
                        ),
                        self.cur.span,
                    ))
                }
            }
            other => Err(ParseError::new(
                format!(
                    "Unexpected {} in expression",
                    describe_token(&other, self.interner)
                ),
                self.cur.span,
            )),
        }
    }

    fn expr_is_optional_chain(expr: &Expr) -> bool {
        match &expr.kind {
            ExprKind::Member { object, optional, .. }
            | ExprKind::PrivateMember { object, optional, .. }
            | ExprKind::Index { object, optional, .. } => {
                *optional || Self::expr_is_optional_chain(object)
            }
            ExprKind::Call { callee, optional, .. } => {
                *optional || Self::expr_is_optional_chain(callee)
            }
            _ => false,
        }
    }

    fn parse_dynamic_import_args(
        &mut self,
        imp_start: u32,
        phase: ImportPhase,
    ) -> Result<Expr, ParseError> {
        if self.cur.kind == TokenKind::RParen {
            return Err(ParseError {
                message: "Dynamic import() requires a module specifier argument".into(),
                span: Span::new(imp_start, self.cur.span.end),
                ..ParseError::default()
            });
        }
        if self.cur.kind == TokenKind::DotDotDot {
            return Err(ParseError {
                message: "Spread syntax is not allowed in dynamic import()".into(),
                span: self.cur.span,
                ..ParseError::default()
            });
        }
        let specifier = self.parse_assign_expr(true)?;
        let mut options = None;
        if self.eat(&TokenKind::Comma)? {
            if self.cur.kind != TokenKind::RParen {
                if self.cur.kind == TokenKind::DotDotDot {
                    return Err(ParseError {
                        message: "Spread syntax is not allowed in dynamic import()".into(),
                        span: self.cur.span,
                        ..ParseError::default()
                    });
                }
                options = Some(Box::new(self.parse_assign_expr(true)?));
                let _ = self.eat(&TokenKind::Comma)?;
            }
        }
        let end = self.expect(&TokenKind::RParen)?.span.end;
        Ok(Expr {
            kind: ExprKind::DynamicImport {
                specifier: Box::new(specifier),
                options,
                phase,
            },
            span: Span::new(imp_start, end),
        })
    }

    fn parse_import_meta_tail(&mut self, imp_start: u32) -> Result<Expr, ParseError> {
        let escaped = self.cur.escaped;
        let (prop, prop_span) = self.expect_ident()?;
        if !escaped {
            let is_source = self.interner.resolve(prop) == "source";
            let is_defer = self.interner.resolve(prop) == "defer";
            if is_source && self.eat(&TokenKind::LParen)? {
                return self.parse_dynamic_import_args(imp_start, ImportPhase::Source);
            }
            if is_defer && self.eat(&TokenKind::LParen)? {
                return self.parse_dynamic_import_args(imp_start, ImportPhase::Defer);
            }
        }
        if escaped || self.interner.resolve(prop) != "meta" {
            return Err(ParseError {
                message: format!(
                    "Expected 'meta' after 'import.', got '{}'",
                    self.interner.resolve(prop)
                ),
                span: prop_span,
                ..ParseError::default()
            });
        }
        if !self.is_module {
            return Err(ParseError {
                message: "Cannot use 'import.meta' outside a module".into(),
                span: Span::new(imp_start, prop_span.end),
                ..ParseError::default()
            });
        }
        Ok(Expr {
            kind: ExprKind::ImportMeta,
            span: Span::new(imp_start, prop_span.end),
        })
    }

    fn parse_template_expr(&mut self, start: u32, head: Box<str>) -> Result<Expr, ParseError> {
        let head_inv = self.lexer.last_template_invalid_escape();
        let head_tok = self.bump()?; // consume TemplateHead
        if head_tok.legacy_octal || head_inv {
            return Err(ParseError {
                message: "Invalid escape sequence in template literal".into(),
                span: head_tok.span,
                ..ParseError::default()
            });
        }
        let mut quasis = vec![head];
        let mut exprs = Vec::new();
        loop {
            let expr = self.parse_expr(true)?;
            exprs.push(expr);
            if self.cur.kind != TokenKind::RBrace {
                return Err(ParseError::new(
                    format!(
                        "Expected '}}' in template literal, got {}",
                        describe_token(&self.cur.kind, self.interner)
                    ),
                    self.cur.span,
                ));
            }
            // Directly ask lexer for next template segment starting after `}`
            let tail_tok = self.lexer.next_template_tail()?;
            if tail_tok.legacy_octal || self.lexer.last_template_invalid_escape() {
                return Err(ParseError {
                    message: "Invalid escape sequence in template literal".into(),
                    span: tail_tok.span,
                    ..ParseError::default()
                });
            }
            self.prev_end = tail_tok.span.end;
            match tail_tok.kind {
                TokenKind::TemplateTail(s) => {
                    quasis.push(s);
                    self.cur = self.lexer.next_token(self.interner)?;
                    break;
                }
                TokenKind::TemplateMid(s) => {
                    quasis.push(s);
                    self.cur = self.lexer.next_token(self.interner)?;
                }
                _ => unreachable!(),
            }
        }
        Ok(Expr {
            kind: ExprKind::Template { quasis, exprs },
            span: Span::new(start, self.prev_end),
        })
    }

    fn parse_array_literal(&mut self) -> Result<Expr, ParseError> {
        let start = self.expect(&TokenKind::LBracket)?.span.start;
        let mut elems = Vec::new();
        while self.cur.kind != TokenKind::RBracket && self.cur.kind != TokenKind::Eof {
            if self.eat(&TokenKind::Comma)? {
                elems.push(ArrayElem::Hole);
                continue;
            }
            if self.eat(&TokenKind::DotDotDot)? {
                let spread_expr = self.parse_assign_expr(true)?;
                let had_comma = self.eat(&TokenKind::Comma)?;
                elems.push(ArrayElem::Spread(spread_expr, had_comma));
                if !had_comma {
                    break;
                }
                continue;
            } else {
                elems.push(ArrayElem::Expr(self.parse_assign_expr(true)?));
            }
            if !self.eat(&TokenKind::Comma)? {
                break;
            }
        }
        let end = self.expect(&TokenKind::RBracket)?.span.end;
        Ok(Expr {
            kind: ExprKind::Array(elems),
            span: Span::new(start, end),
        })
    }

    fn parse_object_literal(&mut self) -> Result<Expr, ParseError> {
        let start = self.expect(&TokenKind::LBrace)?.span.start;
        let mut props = Vec::new();
        while self.cur.kind != TokenKind::RBrace && self.cur.kind != TokenKind::Eof {
            if self.eat(&TokenKind::DotDotDot)? {
                let spread_expr = self.parse_assign_expr(true)?;
                let had_comma = self.eat(&TokenKind::Comma)?;
                props.push(ObjProp::Spread(spread_expr, had_comma));
                if !had_comma {
                    break;
                }
                continue;
            }
            let prop_start = self.cur.span.start;
            let mut is_async = false;
            if self.is_contextual("async") {
                let cp = self.checkpoint();
                self.bump()?;
                if !self.cur.line_before
                    && !matches!(
                        self.cur.kind,
                        TokenKind::Colon
                            | TokenKind::Comma
                            | TokenKind::RBrace
                            | TokenKind::LParen
                            | TokenKind::Assign
                    )
                {
                    is_async = true;
                } else {
                    self.restore(cp);
                }
            }
            let is_generator = self.eat(&TokenKind::Star)?;
            let mut kind = MethodKind::Method;
            if !is_async && !is_generator && (self.is_contextual("get") || self.is_contextual("set")) {
                let is_get = self.is_contextual("get");
                let cp = self.checkpoint();
                self.bump()?;
                if !matches!(
                    self.cur.kind,
                    TokenKind::Colon
                        | TokenKind::Comma
                        | TokenKind::RBrace
                        | TokenKind::LParen
                        | TokenKind::Assign
                ) {
                    kind = if is_get { MethodKind::Getter } else { MethodKind::Setter };
                } else {
                    self.restore(cp);
                }
            }

            let key_span = self.cur.span;
            let key = self.parse_prop_key()?;
            if self.cur.kind == TokenKind::LParen {
                let prev_async = self.in_async;
                let prev_gen = self.in_generator;
                let prev_dis_await = self.disallow_await_expr;
                let prev_dis_yield = self.disallow_yield_expr;
                let prev_dis_await_id = self.disallow_await_ident;
                let prev_super_call = self.allow_super_call;
                let prev_super_prop = self.allow_super_prop;
                let prev_field_init = self.in_class_field_init;
                self.in_async = is_async;
                self.in_generator = is_generator;
                self.disallow_await_ident = false;
                self.allow_super_call = false;
                self.allow_super_prop = true;
                self.in_class_field_init = false;
                let parsed = (|| -> Result<_, ParseError> {
                    self.disallow_await_expr = is_async;
                    self.disallow_yield_expr = is_generator;
                    let params = self.parse_param_list()?;
                    self.disallow_await_expr = false;
                    self.disallow_yield_expr = false;
                    validate_accessor_params(kind, &params, key_span)?;
                    let body = self.parse_fn_body_with_params(None, &params, false, true)?;
                    Ok((params, body))
                })();
                self.in_async = prev_async;
                self.in_generator = prev_gen;
                self.disallow_await_expr = prev_dis_await;
                self.disallow_yield_expr = prev_dis_yield;
                self.disallow_await_ident = prev_dis_await_id;
                self.allow_super_call = prev_super_call;
                self.allow_super_prop = prev_super_prop;
                self.in_class_field_init = prev_field_init;
                let (params, (body, body_strict)) = parsed?;
                let fn_name = match &key {
                    PropKey::Ident(a) => Some(*a),
                    _ => None,
                };
                props.push(ObjProp::Method {
                    key,
                    func: Function {
                        name: fn_name,
                        params,
                        body,
                        is_async,
                        is_generator,
                        is_arrow: false,
                        is_strict: body_strict,
                        span: Span::new(prop_start, self.prev_end),
                    },
                    kind,
                });
            } else if self.eat(&TokenKind::Colon)? {
                if is_async || is_generator || kind != MethodKind::Method {
                    return Err(ParseError {
                        message: "Unexpected modifier on object property".into(),
                        span: key_span,
                        ..ParseError::default()
                    });
                }
                let value = self.parse_assign_expr(true)?;
                props.push(ObjProp::KeyValue { key, value, shorthand: false });
            } else if let PropKey::Ident(atom) = key {
                if is_async || is_generator || kind != MethodKind::Method {
                    return Err(ParseError {
                        message: "Unexpected modifier on shorthand property".into(),
                        span: key_span,
                        ..ParseError::default()
                    });
                }
                self.check_ident_name(atom, key_span, false)?;
                if self.eat(&TokenKind::Assign)? {
                    let default = self.parse_assign_expr(true)?;
                    props.push(ObjProp::CoverInit {
                        key: atom,
                        default,
                        span: Span::new(prop_start, self.prev_end),
                    });
                } else {
                    if self.in_class_field_init && atom == atoms::ARGUMENTS {
                        return Err(ParseError {
                            message: "'arguments' is not allowed in class field initializer".into(),
                            span: key_span,
                            ..ParseError::default()
                        });
                    }
                    props.push(ObjProp::KeyValue {
                        key: PropKey::Ident(atom),
                        value: Expr {
                            kind: ExprKind::Ident(atom),
                            span: Span::new(prop_start, self.prev_end),
                        },
                        shorthand: true,
                    });
                }
            } else {
                return Err(ParseError {
                    message: "Expected ':' after property key".into(),
                    span: self.cur.span,
                    ..ParseError::default()
                });
            }

            if !self.eat(&TokenKind::Comma)? {
                break;
            }
        }
        let end = self.expect(&TokenKind::RBrace)?.span.end;
        Ok(Expr {
            kind: ExprKind::Object(props),
            span: Span::new(start, end),
        })
    }

    fn validate_assign_target(&self, expr: &Expr, is_compound: bool) -> Result<(), ParseError> {
        match &expr.kind {
            ExprKind::Ident(atom) => {
                if self.strict {
                    let s = self.interner.resolve(*atom);
                    if s == "eval" || s == "arguments" {
                        return Err(ParseError {
                            message: format!("Assigning to '{s}' in strict mode"),
                            span: expr.span,
                            ..ParseError::default()
                        });
                    }
                }
                Ok(())
            }
            ExprKind::Paren(inner)
                if matches!(
                    inner.kind,
                    ExprKind::Ident(_)
                        | ExprKind::Member { .. }
                        | ExprKind::Index { .. }
                        | ExprKind::PrivateMember { .. }
                        | ExprKind::Paren(_)
                ) =>
            {
                self.validate_assign_target(inner, is_compound)
            }
            ExprKind::Member { optional, .. }
            | ExprKind::Index { optional, .. }
            | ExprKind::PrivateMember { optional, .. } => {
                if *optional || is_optional_chain_expr(expr) {
                    return Err(ParseError {
                        message: "Invalid left-hand side in assignment".into(),
                        span: expr.span,
                        ..ParseError::default()
                    });
                }
                Ok(())
            }
            ExprKind::Array(elems) if !is_compound => {
                for (i, elem) in elems.iter().enumerate() {
                    match elem {
                        ArrayElem::Hole => {}
                        ArrayElem::Expr(e) => {
                            if let ExprKind::Assign { op: AssignOp::Assign, lhs, .. } = &e.kind {
                                self.validate_assign_target(lhs, false)?;
                            } else {
                                self.validate_assign_target(e, false)?;
                            }
                        }
                        ArrayElem::Spread(e, had_comma) => {
                            if i + 1 != elems.len() {
                                return Err(ParseError {
                                    message: "Rest element must be last element".into(),
                                    span: e.span,
                                    ..ParseError::default()
                                });
                            }
                            if *had_comma {
                                return Err(ParseError {
                                    message: "Rest element may not have a trailing comma".into(),
                                    span: e.span,
                                    ..ParseError::default()
                                });
                            }
                            if matches!(e.kind, ExprKind::Assign { .. }) {
                                return Err(ParseError {
                                    message: "Rest element may not have a default initializer".into(),
                                    span: e.span,
                                    ..ParseError::default()
                                });
                            }
                            self.validate_assign_target(e, false)?;
                        }
                    }
                }
                Ok(())
            }
            ExprKind::Object(props) if !is_compound => {
                for (i, prop) in props.iter().enumerate() {
                    match prop {
                        ObjProp::KeyValue { value, .. } => {
                            if let ExprKind::Assign { op: AssignOp::Assign, lhs, .. } = &value.kind {
                                self.validate_assign_target(lhs, false)?;
                            } else {
                                self.validate_assign_target(value, false)?;
                            }
                        }
                        ObjProp::CoverInit { key, span, .. } => {
                            if self.strict {
                                let s = self.interner.resolve(*key);
                                if s == "eval" || s == "arguments" {
                                    return Err(ParseError {
                                        message: format!("Assigning to '{s}' in strict mode"),
                                        span: *span,
                                        ..ParseError::default()
                                    });
                                }
                            }
                        }
                        ObjProp::Spread(e, had_comma) => {
                            if i + 1 != props.len() {
                                return Err(ParseError {
                                    message: "Rest element must be last element".into(),
                                    span: e.span,
                                    ..ParseError::default()
                                });
                            }
                            if *had_comma {
                                return Err(ParseError {
                                    message: "Rest element may not have a trailing comma".into(),
                                    span: e.span,
                                    ..ParseError::default()
                                });
                            }
                            // Object rest target must be a simple assignment target (not nested pattern)
                            self.validate_assign_target(e, true)?;
                        }
                        ObjProp::Method { .. } => {
                            return Err(ParseError {
                                message: "Invalid assignment target".into(),
                                span: expr.span,
                                ..ParseError::default()
                            });
                        }
                    }
                }
                Ok(())
            }
            _ => Err(ParseError {
                message: "Invalid left-hand side in assignment".into(),
                span: expr.span,
                ..ParseError::default()
            }),
        }
    }
}

fn is_always_reserved_word(s: &str) -> bool {
    matches!(
        s,
        "break"
            | "case"
            | "catch"
            | "class"
            | "const"
            | "continue"
            | "debugger"
            | "default"
            | "delete"
            | "do"
            | "else"
            | "enum"
            | "export"
            | "extends"
            | "false"
            | "finally"
            | "for"
            | "function"
            | "if"
            | "import"
            | "in"
            | "instanceof"
            | "new"
            | "null"
            | "return"
            | "super"
            | "switch"
            | "this"
            | "throw"
            | "true"
            | "try"
            | "typeof"
            | "var"
            | "void"
            | "while"
            | "with"
    )
}

fn is_strict_reserved_word(s: &str) -> bool {
    matches!(
        s,
        "implements"
            | "interface"
            | "let"
            | "package"
            | "private"
            | "protected"
            | "public"
            | "static"
            | "yield"
    )
}

fn is_optional_chain_expr(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Member { object, optional, .. }
        | ExprKind::PrivateMember { object, optional, .. }
        | ExprKind::Index { object, optional, .. } => *optional || is_optional_chain_expr(object),
        ExprKind::Call { callee, optional, .. } => *optional || is_optional_chain_expr(callee),
        _ => false,
    }
}

fn is_prop_key_named(key: &PropKey, name: &str, interner: &Interner) -> bool {
    match key {
        PropKey::Ident(a) => interner.resolve(*a) == name,
        PropKey::Str(s) => &**s == name,
        _ => false,
    }
}

fn validate_accessor_params(kind: MethodKind, params: &[Param], span: Span) -> Result<(), ParseError> {
    match kind {
        MethodKind::Getter => {
            if !params.is_empty() {
                return Err(ParseError {
                    message: "Getter must not have any formal parameters".into(),
                    span,
                    ..ParseError::default()
                });
            }
        }
        MethodKind::Setter => {
            if params.len() != 1 || params[0].is_rest {
                return Err(ParseError {
                    message: "Setter must have exactly one formal parameter".into(),
                    span,
                    ..ParseError::default()
                });
            }
        }
        MethodKind::Method => {}
    }
    Ok(())
}

fn collect_pattern_names(pat: &BindingPattern, out: &mut Vec<(Atom, Span)>) {
    match pat {
        BindingPattern::Ident(a, sp) => out.push((*a, *sp)),
        BindingPattern::Array { elems, rest, .. } => {
            for e in elems.iter().flatten() {
                collect_pattern_names(&e.pattern, out);
            }
            if let Some(r) = rest {
                collect_pattern_names(r, out);
            }
        }
        BindingPattern::Object { props, rest, span } => {
            for p in props {
                collect_pattern_names(&p.pattern, out);
            }
            if let Some(r) = rest {
                out.push((*r, *span));
            }
        }
    }
}

fn check_no_let_in_pattern(pat: &BindingPattern, interner: &Interner) -> Result<(), ParseError> {
    let mut names = Vec::new();
    collect_pattern_names(pat, &mut names);
    for (atom, span) in names {
        if interner.resolve(atom) == "let" {
            return Err(ParseError {
                message: "'let' is disallowed as a lexically bound name".into(),
                span,
                ..ParseError::default()
            });
        }
    }
    Ok(())
}

fn check_pattern_strict_bindings(
    pat: &BindingPattern,
    interner: &Interner,
) -> Result<(), ParseError> {
    let mut names = Vec::new();
    collect_pattern_names(pat, &mut names);
    for (atom, span) in names {
        let s = interner.resolve(atom);
        if is_always_reserved_word(s)
            || is_strict_reserved_word(s)
            || s == "eval"
            || s == "arguments"
        {
            return Err(ParseError {
                message: format!("Unexpected '{s}' in strict mode"),
                span,
                ..ParseError::default()
            });
        }
    }
    Ok(())
}

fn check_dup_names_in_pattern(
    pat: &BindingPattern,
    seen: &mut HashSet<Atom>,
    interner: &Interner,
) -> Result<(), ParseError> {
    let mut names = Vec::new();
    collect_pattern_names(pat, &mut names);
    for (atom, span) in names {
        if !seen.insert(atom) {
            return Err(ParseError {
                message: format!(
                    "Duplicate identifier '{}' in binding",
                    interner.resolve(atom)
                ),
                span,
                ..ParseError::default()
            });
        }
    }
    Ok(())
}

fn collect_hoisted_var_names_stmt(stmt: &Stmt, out: &mut Vec<(Atom, Span)>) {
    match &stmt.kind {
        StmtKind::VarDecl { kind: VarKind::Var, decls } => {
            for d in decls {
                collect_pattern_names(&d.pattern, out);
            }
        }
        StmtKind::Block(ss) => {
            for s in ss {
                collect_hoisted_var_names_stmt(s, out);
            }
        }
        StmtKind::If { consequent, alternate, .. } => {
            collect_hoisted_var_names_stmt(consequent, out);
            if let Some(alt) = alternate {
                collect_hoisted_var_names_stmt(alt, out);
            }
        }
        StmtKind::While { body, .. }
        | StmtKind::DoWhile { body, .. }
        | StmtKind::With { body, .. }
        | StmtKind::Labeled { body, .. } => {
            collect_hoisted_var_names_stmt(body, out);
        }
        StmtKind::For { init, body, .. } => {
            if let Some(ForInit::VarDecl(VarKind::Var, decls)) = init {
                for d in decls {
                    collect_pattern_names(&d.pattern, out);
                }
            }
            collect_hoisted_var_names_stmt(body, out);
        }
        StmtKind::ForIn { lhs, body, .. } | StmtKind::ForOf { lhs, body, .. } => {
            if let ForLhs::VarDecl(VarKind::Var, pat) = lhs {
                collect_pattern_names(pat, out);
            }
            collect_hoisted_var_names_stmt(body, out);
        }
        StmtKind::Switch { cases, .. } => {
            for c in cases {
                for s in &c.consequent {
                    collect_hoisted_var_names_stmt(s, out);
                }
            }
        }
        StmtKind::Try { block, catch, finally } => {
            for s in block {
                collect_hoisted_var_names_stmt(s, out);
            }
            if let Some(c) = catch {
                // If catch param is simple ident `e`, Annex B allows `var e` inside catch
                let simple_param = match &c.param {
                    Some(BindingPattern::Ident(a, _)) => Some(*a),
                    _ => None,
                };
                let mut inner_vars = Vec::new();
                for s in &c.body {
                    collect_hoisted_var_names_stmt(s, &mut inner_vars);
                }
                for (a, sp) in inner_vars {
                    if simple_param != Some(a) {
                        out.push((a, sp));
                    }
                }
            }
            if let Some(f) = finally {
                for s in f {
                    collect_hoisted_var_names_stmt(s, out);
                }
            }
        }
        StmtKind::ExportDecl(inner) => {
            collect_hoisted_var_names_stmt(inner, out);
        }
        _ => {}
    }
}

fn check_module_early_errors(stmts: &[Stmt], interner: &Interner) -> Result<(), ParseError> {
    let mut lex_names: HashSet<Atom> = HashSet::new();
    let mut var_names: Vec<(Atom, Span)> = Vec::new();
    let mut exported_names: HashSet<Atom> = HashSet::new();
    let mut local_export_refs: Vec<(Atom, Span)> = Vec::new();

    let mut add_lex = |atom: Atom, span: Span| -> Result<(), ParseError> {
        if !lex_names.insert(atom) {
            return Err(ParseError {
                message: format!(
                    "Identifier '{}' has already been declared",
                    interner.resolve(atom)
                ),
                span,
                ..ParseError::default()
            });
        }
        Ok(())
    };

    let mut add_export = |atom: Atom, span: Span| -> Result<(), ParseError> {
        if !exported_names.insert(atom) {
            return Err(ParseError {
                message: format!("Duplicate export of '{}'", interner.resolve(atom)),
                span,
                ..ParseError::default()
            });
        }
        Ok(())
    };

    for stmt in stmts {
        match &stmt.kind {
            StmtKind::Import(decl) => {
                for spec in &decl.specifiers {
                    let (local, span) = match spec {
                        ImportSpecifier::Default { local, span }
                        | ImportSpecifier::Namespace { local, span }
                        | ImportSpecifier::Named { local, span, .. } => (*local, *span),
                    };
                    add_lex(local, span)?;
                }
            }
            StmtKind::ExportAll(decl) => {
                if let Some(exp) = decl.exported {
                    add_export(exp, decl.span)?;
                }
            }
            StmtKind::ExportNamed(decl) => {
                for spec in &decl.specifiers {
                    add_export(spec.exported, spec.span)?;
                    if decl.source.is_none() {
                        local_export_refs.push((spec.local, spec.span));
                    }
                }
            }
            StmtKind::ExportDefault(kind) => {
                add_export(atoms::DEFAULT, stmt.span)?;
                match kind {
                    ExportDefaultKind::FnDecl(func) => {
                        if let Some(name) = func.name {
                            add_lex(name, func.span)?;
                        }
                    }
                    ExportDefaultKind::ClassDecl(cls) => {
                        if let Some(name) = cls.name {
                            add_lex(name, cls.span)?;
                        }
                    }
                    ExportDefaultKind::Expr(_) => {}
                }
            }
            StmtKind::ExportDecl(inner) => match &inner.kind {
                StmtKind::VarDecl { kind: VarKind::Let | VarKind::Const | VarKind::Using | VarKind::AwaitUsing, decls } => {
                    for d in decls {
                        let mut names = Vec::new();
                        collect_pattern_names(&d.pattern, &mut names);
                        for (a, sp) in names {
                            add_lex(a, sp)?;
                            add_export(a, sp)?;
                        }
                    }
                }
                StmtKind::VarDecl { kind: VarKind::Var, decls } => {
                    for d in decls {
                        let mut names = Vec::new();
                        collect_pattern_names(&d.pattern, &mut names);
                        for (a, sp) in names {
                            var_names.push((a, sp));
                            add_export(a, sp)?;
                        }
                    }
                }
                StmtKind::FnDecl(func) => {
                    if let Some(name) = func.name {
                        add_lex(name, func.span)?;
                        add_export(name, func.span)?;
                    }
                }
                StmtKind::ClassDecl(cls) => {
                    if let Some(name) = cls.name {
                        add_lex(name, cls.span)?;
                        add_export(name, cls.span)?;
                    }
                }
                _ => {}
            },
            StmtKind::VarDecl { kind: VarKind::Let | VarKind::Const | VarKind::Using | VarKind::AwaitUsing, decls } => {
                for d in decls {
                    let mut names = Vec::new();
                    collect_pattern_names(&d.pattern, &mut names);
                    for (a, sp) in names {
                        add_lex(a, sp)?;
                    }
                }
            }
            StmtKind::ClassDecl(cls) => {
                if let Some(name) = cls.name {
                    add_lex(name, cls.span)?;
                }
            }
            StmtKind::FnDecl(func) => {
                if let Some(name) = func.name {
                    add_lex(name, func.span)?;
                }
            }
            _ => {
                collect_hoisted_var_names_stmt(stmt, &mut var_names);
            }
        }
    }

    let mut var_set: HashSet<Atom> = HashSet::new();
    for (atom, span) in var_names {
        if lex_names.contains(&atom) {
            return Err(ParseError {
                message: format!(
                    "Identifier '{}' has already been declared",
                    interner.resolve(atom)
                ),
                span,
                ..ParseError::default()
            });
        }
        var_set.insert(atom);
    }

    for (local, span) in local_export_refs {
        if !lex_names.contains(&local) && !var_set.contains(&local) {
            return Err(ParseError {
                message: format!("Export '{}' is not defined", interner.resolve(local)),
                span,
                ..ParseError::default()
            });
        }
    }

    Ok(())
}

fn check_block_redeclarations(
    stmts: &[Stmt],
    is_fn_or_script: bool,
    strict: bool,
    interner: &Interner,
) -> Result<(), ParseError> {
    let refs: Vec<&Stmt> = stmts.iter().collect();
    check_block_redeclarations_refs(&refs, is_fn_or_script, strict, interner)
}

fn check_block_redeclarations_refs(
    stmts: &[&Stmt],
    is_fn_or_script: bool,
    strict: bool,
    interner: &Interner,
) -> Result<(), ParseError> {
    let mut lex_names: HashSet<Atom> = HashSet::new();
    let mut fn_names_in_block: HashSet<Atom> = HashSet::new();
    let mut var_names: Vec<(Atom, Span)> = Vec::new();

    for stmt in stmts {
        let s = match &stmt.kind {
            StmtKind::ExportDecl(inner) => inner.as_ref(),
            _ => *stmt,
        };
        match &s.kind {
            StmtKind::VarDecl { kind: VarKind::Let | VarKind::Const | VarKind::Using | VarKind::AwaitUsing, decls } => {
                for d in decls {
                    let mut names = Vec::new();
                    collect_pattern_names(&d.pattern, &mut names);
                    for (atom, span) in names {
                        if !lex_names.insert(atom) || fn_names_in_block.contains(&atom) {
                            return Err(ParseError {
                                message: format!(
                                    "Identifier '{}' has already been declared",
                                    interner.resolve(atom)
                                ),
                                span,
                                ..ParseError::default()
                            });
                        }
                    }
                }
            }
            StmtKind::ClassDecl(cls) => {
                if let Some(atom) = cls.name {
                    if !lex_names.insert(atom) || fn_names_in_block.contains(&atom) {
                        return Err(ParseError {
                            message: format!(
                                "Identifier '{}' has already been declared",
                                interner.resolve(atom)
                            ),
                            span: cls.span,
                            ..ParseError::default()
                        });
                    }
                }
            }
            StmtKind::FnDecl(func) => {
                if let Some(atom) = func.name {
                    if is_fn_or_script {
                        // Top-level function decl conflicts with top-level let/const/class
                        if lex_names.contains(&atom) {
                            return Err(ParseError {
                                message: format!(
                                    "Identifier '{}' has already been declared",
                                    interner.resolve(atom)
                                ),
                                span: func.span,
                                ..ParseError::default()
                            });
                        }
                        var_names.push((atom, func.span));
                    } else {
                        // Block-level function decl is lexical (except sloppy duplicate plain fn in Annex B)
                        if lex_names.contains(&atom) {
                            return Err(ParseError {
                                message: format!(
                                    "Identifier '{}' has already been declared",
                                    interner.resolve(atom)
                                ),
                                span: func.span,
                                ..ParseError::default()
                            });
                        }
                        let is_strict_lex_fn = strict || func.is_async || func.is_generator;
                        if is_strict_lex_fn {
                            if !lex_names.insert(atom) || fn_names_in_block.contains(&atom) {
                                return Err(ParseError {
                                    message: format!(
                                        "Identifier '{}' has already been declared",
                                        interner.resolve(atom)
                                    ),
                                    span: func.span,
                                    ..ParseError::default()
                                });
                            }
                        } else {
                            fn_names_in_block.insert(atom);
                        }
                    }
                }
            }
            _ => {
                collect_hoisted_var_names_stmt(s, &mut var_names);
            }
        }
    }

    for (atom, span) in var_names {
        if lex_names.contains(&atom) || (!is_fn_or_script && fn_names_in_block.contains(&atom)) {
            return Err(ParseError {
                message: format!(
                    "Identifier '{}' has already been declared",
                    interner.resolve(atom)
                ),
                span,
                ..ParseError::default()
            });
        }
    }
    Ok(())
}

fn check_param_body_lex_collisions(
    params: &[Param],
    body: &[Stmt],
    interner: &Interner,
) -> Result<(), ParseError> {
    let mut param_names: HashSet<Atom> = HashSet::new();
    for p in params {
        let mut names = Vec::new();
        collect_pattern_names(&p.pattern, &mut names);
        for (a, _) in names {
            param_names.insert(a);
        }
    }
    if param_names.is_empty() {
        return Ok(());
    }
    for stmt in body {
        match &stmt.kind {
            StmtKind::VarDecl { kind: VarKind::Let | VarKind::Const | VarKind::Using | VarKind::AwaitUsing, decls } => {
                for d in decls {
                    let mut names = Vec::new();
                    collect_pattern_names(&d.pattern, &mut names);
                    for (a, sp) in names {
                        if param_names.contains(&a) {
                            return Err(ParseError {
                                message: format!(
                                    "Identifier '{}' has already been declared",
                                    interner.resolve(a)
                                ),
                                span: sp,
                                ..ParseError::default()
                            });
                        }
                    }
                }
            }
            StmtKind::ClassDecl(cls) => {
                if let Some(a) = cls.name {
                    if param_names.contains(&a) {
                        return Err(ParseError {
                            message: format!(
                                "Identifier '{}' has already been declared",
                                interner.resolve(a)
                            ),
                            span: cls.span,
                            ..ParseError::default()
                        });
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn check_for_header_var_collision(
    pats: &[BindingPattern],
    body: &Stmt,
    interner: &Interner,
) -> Result<(), ParseError> {
    let refs: Vec<&BindingPattern> = pats.iter().collect();
    check_for_header_var_collision_refs(&refs, body, interner)
}

fn check_for_header_var_collision_refs(
    pats: &[&BindingPattern],
    body: &Stmt,
    interner: &Interner,
) -> Result<(), ParseError> {
    let mut header_names = HashSet::new();
    for pat in pats {
        let mut names = Vec::new();
        collect_pattern_names(pat, &mut names);
        for (a, _) in names {
            header_names.insert(a);
        }
    }
    let mut body_vars = Vec::new();
    collect_hoisted_var_names_stmt(body, &mut body_vars);
    for (a, sp) in body_vars {
        if header_names.contains(&a) {
            return Err(ParseError {
                message: format!(
                    "Identifier '{}' has already been declared",
                    interner.resolve(a)
                ),
                span: sp,
                ..ParseError::default()
            });
        }
    }
    Ok(())
}

fn check_catch_param_redeclaration(
    param: &BindingPattern,
    body: &[Stmt],
    interner: &Interner,
) -> Result<(), ParseError> {
    let mut param_names = HashSet::new();
    let mut tmp = Vec::new();
    collect_pattern_names(param, &mut tmp);
    for (a, _) in tmp {
        param_names.insert(a);
    }
    let is_simple_ident = matches!(param, BindingPattern::Ident(_, _));
    for stmt in body {
        match &stmt.kind {
            StmtKind::VarDecl { kind: VarKind::Let | VarKind::Const | VarKind::Using | VarKind::AwaitUsing, decls } => {
                for d in decls {
                    let mut names = Vec::new();
                    collect_pattern_names(&d.pattern, &mut names);
                    for (a, sp) in names {
                        if param_names.contains(&a) {
                            return Err(ParseError {
                                message: format!(
                                    "Identifier '{}' has already been declared",
                                    interner.resolve(a)
                                ),
                                span: sp,
                                ..ParseError::default()
                            });
                        }
                    }
                }
            }
            StmtKind::ClassDecl(cls) => {
                if let Some(a) = cls.name {
                    if param_names.contains(&a) {
                        return Err(ParseError {
                            message: format!(
                                "Identifier '{}' has already been declared",
                                interner.resolve(a)
                            ),
                            span: cls.span,
                            ..ParseError::default()
                        });
                    }
                }
            }
            StmtKind::FnDecl(func) => {
                if let Some(a) = func.name {
                    if param_names.contains(&a) {
                        return Err(ParseError {
                            message: format!(
                                "Identifier '{}' has already been declared",
                                interner.resolve(a)
                            ),
                            span: func.span,
                            ..ParseError::default()
                        });
                    }
                }
            }
            _ => {}
        }
        if !is_simple_ident {
            let mut body_vars = Vec::new();
            collect_hoisted_var_names_stmt(stmt, &mut body_vars);
            for (a, sp) in body_vars {
                if param_names.contains(&a) {
                    return Err(ParseError {
                        message: format!(
                            "Identifier '{}' has already been declared",
                            interner.resolve(a)
                        ),
                        span: sp,
                        ..ParseError::default()
                    });
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parses(src: &str) -> bool {
        let mut interner = Interner::new();
        parse(src, &mut interner).is_ok()
    }

    #[test]
    fn private_identifiers_and_hashbang() {
        assert!(parses("#!/usr/bin/env node\nconst x = 1;"));
        assert!(!parses(" #!/usr/bin/env node\nconst x = 1;"));
        assert!(!parses("#123"));
        assert!(!parses("# foo"));
        assert!(parses(
            r#"
            class A {
                #x;
                #y = 1;
                static #s = 2;
                #m(a) { return this.#x + a; }
                static #sm() { return A.#s; }
                async #am() { return await this.#m(1); }
                get #g() { return this.#y; }
                set #g(v) { this.#y = v; }
                static get #sg() { return A.#s; }
                static set #sg(v) { A.#s = v; }
                check(o) { return #x in o && o?.#y === 1; }
            }
            "#
        ));
        assert!(!parses("class A { #constructor = 1; }"));
        assert!(!parses("class A { #constructor() {} }"));
        assert!(!parses("const o = {}; o.#x;"));
        assert!(!parses("class A { m() { return this.#missing; } }"));
        assert!(!parses("class A { #x = 1; m() { delete this.#x; } }"));
        assert!(!parses("class A { #x = 1; #x = 2; }"));
    }

    #[test]
    fn destructuring_member_targets_and_with() {
        assert!(parses("[obj.a, arr[0]] = [1, 2];"));
        assert!(parses("({ x: obj.y, z: arr[1] = 5 } = src);"));
        assert!(parses("[...obj.rest] = iter;"));
        assert!(parses("({ ...obj.rest } = src);"));
        assert!(parses("[{ a: o.b, c = 1 }] = list;"));
        assert!(parses("with (obj) { x = 1; }"));
        assert!(!parses("\"use strict\"; with (obj) { x = 1; }"));
        assert!(!parses("class C { m() { with (obj) {} } }"));
    }

    #[test]
    fn bigint_regexp_and_early_syntax_errors() {
        assert!(parses("0n; 123n; 1_000n; 0xffn; 0b101n; 0o77n;"));
        assert!(!parses("1.5n;"));
        assert!(!parses("1e5n;"));
        assert!(!parses("010n;"));
        assert!(!parses("01n;"));

        assert!(parses(r"/\p{ASCII}/u; /\p{General_Category=Letter}/u; /\p{Script=Latin}/u;"));
        assert!(!parses(r"/\p{ASCII=F}/u;"));
        assert!(!parses(r"/\p{}/u;"));
        assert!(!parses(r"/\p{Basic_Emoji}/u;"));
        assert!(parses(r"/\p{Basic_Emoji}/v;"));
        assert!(!parses(r"/\P{Basic_Emoji}/v;"));
        assert!(!parses(r"/(?i-i:a)/;"));
        assert!(!parses(r"/a/uv;"));

        assert!(!parses("const x;"));
        assert!(!parses("return 1;"));
        assert!(!parses("break;"));
        assert!(!parses("continue;"));
        assert!(!parses("{ let a = 1; let a = 2; }"));
        assert!(!parses("1 = 2;"));
        assert!(!parses("a + b = 3;"));
        assert!(!parses("++1;"));
        assert!(!parses("f() = 1;"));
        assert!(!parses("\"use strict\"; function f(a, a) {}"));
        assert!(!parses("\"use strict\"; var x = 010;"));
        assert!(!parses("\"use strict\"; eval = 1;"));
        assert!(!parses("\"use strict\"; arguments = 1;"));
        assert!(!parses("function f(a = 1) { \"use strict\"; }"));
    }
}

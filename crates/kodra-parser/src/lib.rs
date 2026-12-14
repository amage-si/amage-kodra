use kodra_ast::*;
use kodra_lexer::{LexError, Lexer, Token, TokenKind};

#[derive(Debug, Clone)]
pub struct ParseError {
    pub message: String,
    pub span: Span,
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
        }
    }
}

pub fn parse(src: &str, interner: &mut Interner) -> Result<Program, ParseError> {
    let mut parser = Parser::new(src, interner)?;
    parser.parse_program()
}

pub struct Parser<'a> {
    lexer: Lexer<'a>,
    interner: &'a mut Interner,
    cur: Token,
    prev_end: u32,
    in_async: bool,
    in_generator: bool,
}

#[derive(Clone)]
struct Checkpoint {
    lexer_pos: usize,
    cur: Token,
    prev_end: u32,
    in_async: bool,
    in_generator: bool,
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
            in_async: false,
            in_generator: false,
        })
    }

    #[inline]
    fn checkpoint(&self) -> Checkpoint {
        Checkpoint {
            lexer_pos: self.lexer.pos(),
            cur: self.cur.clone(),
            prev_end: self.prev_end,
            in_async: self.in_async,
            in_generator: self.in_generator,
        }
    }

    #[inline]
    fn restore(&mut self, cp: Checkpoint) {
        self.lexer.set_pos(cp.lexer_pos);
        self.cur = cp.cur;
        self.prev_end = cp.prev_end;
        self.in_async = cp.in_async;
        self.in_generator = cp.in_generator;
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
            Err(ParseError {
                message: format!("Expected {:?}, got {:?}", kind, self.cur.kind),
                span: self.cur.span,
            })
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
        Err(ParseError {
            message: format!("Expected ';' before {:?}", self.cur.kind),
            span: self.cur.span,
        })
    }

    fn is_contextual(&self, name: &str) -> bool {
        if let TokenKind::Ident(atom) = self.cur.kind {
            self.interner.resolve(atom) == name
        } else {
            false
        }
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
                return Err(ParseError {
                    message: format!("Expected property name, got {:?}", other),
                    span: tok.span,
                });
            }
        };
        Ok((atom, tok.span))
    }

    fn is_ident_like(&self) -> bool {
        match self.cur.kind {
            TokenKind::Ident(_) | TokenKind::Let => true,
            TokenKind::Await => !self.in_async,
            TokenKind::Yield => !self.in_generator,
            _ => false,
        }
    }

    fn expect_ident(&mut self) -> Result<(Atom, Span), ParseError> {
        let tok = self.bump()?;
        match tok.kind {
            TokenKind::Ident(a) => Ok((a, tok.span)),
            // Allow `let` / `yield` / `await` in non-strict identifier positions if needed.
            TokenKind::Let => Ok((self.interner.intern("let"), tok.span)),
            TokenKind::Await if !self.in_async => Ok((self.interner.intern("await"), tok.span)),
            TokenKind::Yield if !self.in_generator => Ok((self.interner.intern("yield"), tok.span)),
            other => Err(ParseError {
                message: format!("Expected identifier, got {:?}", other),
                span: tok.span,
            }),
        }
    }

    pub fn parse_program(&mut self) -> Result<Program, ParseError> {
        let mut body = Vec::new();
        let mut is_module = false;
        while self.cur.kind != TokenKind::Eof {
            let stmt = self.parse_stmt()?;
            if matches!(
                stmt.kind,
                StmtKind::ExportDefault(_)
                    | StmtKind::ExportDecl(_)
                    | StmtKind::ExportList(_)
                    | StmtKind::Import
            ) {
                is_module = true;
            }
            body.push(stmt);
        }
        Ok(Program { body, is_module })
    }

    fn parse_stmt(&mut self) -> Result<Stmt, ParseError> {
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
                // Disambiguate `let x = ...`, `let [a] = ...`, `let {a} = ...` vs identifier `let = 1`
                let cp = self.checkpoint();
                self.bump()?;
                let is_decl = matches!(
                    self.cur.kind,
                    TokenKind::Ident(_) | TokenKind::LBracket | TokenKind::LBrace
                ) || (self.cur.kind == TokenKind::Await && !self.in_async)
                    || (self.cur.kind == TokenKind::Yield && !self.in_generator);
                self.restore(cp);
                if is_decl {
                    self.parse_var_stmt(VarKind::Let)
                } else {
                    self.parse_labeled_or_expr_stmt()
                }
            }
            TokenKind::If => self.parse_if_stmt(),
            TokenKind::While => self.parse_while_stmt(),
            TokenKind::Do => self.parse_do_while_stmt(),
            TokenKind::For => self.parse_for_stmt(),
            TokenKind::Switch => self.parse_switch_stmt(),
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
            TokenKind::Export => self.parse_export_stmt(),
            TokenKind::Import => self.parse_import_stmt(),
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
                self.parse_labeled_or_expr_stmt()
            }
            TokenKind::Ident(_) => self.parse_labeled_or_expr_stmt(),
            TokenKind::Await if !self.in_async => self.parse_labeled_or_expr_stmt(),
            TokenKind::Yield if !self.in_generator => self.parse_labeled_or_expr_stmt(),
            _ => self.parse_expr_stmt(),
        }
    }

    fn parse_labeled_or_expr_stmt(&mut self) -> Result<Stmt, ParseError> {
        let cp = self.checkpoint();
        let start = self.cur.span.start;
        if self.is_ident_like() {
            let (label, _) = self.expect_ident()?;
            if self.eat(&TokenKind::Colon)? {
                let body = self.parse_stmt()?;
                let span = Span::new(start, body.span.end);
                return Ok(Stmt {
                    kind: StmtKind::Labeled { label, body: Box::new(body) },
                    span,
                });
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
        Ok(stmts)
    }

    fn parse_var_stmt(&mut self, kind: VarKind) -> Result<Stmt, ParseError> {
        let start = self.bump()?.span.start;
        let decls = self.parse_var_declarators(true)?;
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
                        let _ = self.eat(&TokenKind::Comma)?;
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
                        let (atom, _) = self.expect_ident()?;
                        rest = Some(atom);
                        let _ = self.eat(&TokenKind::Comma)?;
                        break;
                    }
                    let prop_start = self.cur.span.start;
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
                            PropKey::Ident(a) => *a,
                            _ => {
                                return Err(ParseError {
                                    message: "Expected ':' after non-identifier destructuring key".into(),
                                    span: Span::new(prop_start, self.prev_end),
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
                let (atom, span) = self.expect_ident()?;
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
                self.bump()?;
                Ok(PropKey::Str(s))
            }
            TokenKind::Int(i) => {
                self.bump()?;
                Ok(PropKey::Int(i))
            }
            TokenKind::Float(f) => {
                self.bump()?;
                Ok(PropKey::Float(f))
            }
            _ => {
                let (atom, _) = self.expect_prop_atom()?;
                Ok(PropKey::Ident(atom))
            }
        }
    }

    fn parse_if_stmt(&mut self) -> Result<Stmt, ParseError> {
        let start = self.expect(&TokenKind::If)?.span.start;
        self.expect(&TokenKind::LParen)?;
        let test = self.parse_expr(true)?;
        self.expect(&TokenKind::RParen)?;
        let consequent = Box::new(self.parse_stmt()?);
        let alternate = if self.eat(&TokenKind::Else)? {
            Some(Box::new(self.parse_stmt()?))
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
        let body = Box::new(self.parse_stmt()?);
        Ok(Stmt {
            kind: StmtKind::While { test, body },
            span: Span::new(start, self.prev_end),
        })
    }

    fn parse_do_while_stmt(&mut self) -> Result<Stmt, ParseError> {
        let start = self.expect(&TokenKind::Do)?.span.start;
        let body = Box::new(self.parse_stmt()?);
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
        self.expect(&TokenKind::LParen)?;

        if self.eat(&TokenKind::Semi)? {
            return self.parse_for_tail(start, None);
        }

        // Var/Let/Const init (disambiguate `for (let x ...)` vs `for (let = 0; ...)`)
        let is_var_init = match self.cur.kind {
            TokenKind::Var | TokenKind::Const => true,
            TokenKind::Let => {
                let cp = self.checkpoint();
                self.bump()?;
                let ok = matches!(
                    self.cur.kind,
                    TokenKind::Ident(_) | TokenKind::LBracket | TokenKind::LBrace
                ) || (self.cur.kind == TokenKind::Await && !self.in_async)
                    || (self.cur.kind == TokenKind::Yield && !self.in_generator);
                self.restore(cp);
                ok
            }
            _ => false,
        };
        if is_var_init {
            let kind = match self.bump()?.kind {
                TokenKind::Var => VarKind::Var,
                TokenKind::Let => VarKind::Let,
                TokenKind::Const => VarKind::Const,
                _ => unreachable!(),
            };
            let decls = self.parse_var_declarators(false)?;
            if decls.len() == 1 && decls[0].init.is_none() {
                if self.eat(&TokenKind::In)? {
                    let rhs = self.parse_expr(true)?;
                    self.expect(&TokenKind::RParen)?;
                    let body = Box::new(self.parse_stmt()?);
                    return Ok(Stmt {
                        kind: StmtKind::ForIn {
                            lhs: ForLhs::VarDecl(kind, decls.into_iter().next().unwrap().pattern),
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
                    let body = Box::new(self.parse_stmt()?);
                    return Ok(Stmt {
                        kind: StmtKind::ForOf {
                            lhs: ForLhs::VarDecl(kind, decls.into_iter().next().unwrap().pattern),
                            rhs,
                            body,
                            is_await,
                        },
                        span: Span::new(start, self.prev_end),
                    });
                }
            }
            self.expect(&TokenKind::Semi)?;
            return self.parse_for_tail(start, Some(ForInit::VarDecl(kind, decls)));
        }

        // Expression init (or `for (x in/of ...)`).
        let expr = self.parse_expr(false)?;
        if self.eat(&TokenKind::In)? {
            let rhs = self.parse_expr(true)?;
            self.expect(&TokenKind::RParen)?;
            let body = Box::new(self.parse_stmt()?);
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
            self.bump()?;
            let rhs = self.parse_assign_expr(true)?;
            self.expect(&TokenKind::RParen)?;
            let body = Box::new(self.parse_stmt()?);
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
        let body = Box::new(self.parse_stmt()?);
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
        while self.cur.kind != TokenKind::RBrace && self.cur.kind != TokenKind::Eof {
            let test = if self.eat(&TokenKind::Case)? {
                let expr = self.parse_expr(true)?;
                self.expect(&TokenKind::Colon)?;
                Some(expr)
            } else if self.eat(&TokenKind::Default)? {
                self.expect(&TokenKind::Colon)?;
                None
            } else {
                return Err(ParseError {
                    message: format!("Expected 'case' or 'default', got {:?}", self.cur.kind),
                    span: self.cur.span,
                });
            };
            let mut consequent = Vec::new();
            while !matches!(
                self.cur.kind,
                TokenKind::Case | TokenKind::Default | TokenKind::RBrace | TokenKind::Eof
            ) {
                consequent.push(self.parse_stmt()?);
            }
            cases.push(SwitchCase { test, consequent });
        }
        let end = self.expect(&TokenKind::RBrace)?.span.end;
        Ok(Stmt {
            kind: StmtKind::Switch { discriminant, cases },
            span: Span::new(start, end),
        })
    }

    fn parse_return_stmt(&mut self) -> Result<Stmt, ParseError> {
        let start = self.expect(&TokenKind::Return)?.span.start;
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
        let start = self.expect(&TokenKind::Break)?.span.start;
        let label = if !self.cur.line_before && self.is_ident_like() {
            Some(self.expect_ident()?.0)
        } else {
            None
        };
        self.eat_semi()?;
        Ok(Stmt {
            kind: StmtKind::Break(label),
            span: Span::new(start, self.prev_end),
        })
    }

    fn parse_continue_stmt(&mut self) -> Result<Stmt, ParseError> {
        let start = self.expect(&TokenKind::Continue)?.span.start;
        let label = if !self.cur.line_before && self.is_ident_like() {
            Some(self.expect_ident()?.0)
        } else {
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
                self.expect(&TokenKind::RParen)?;
                Some(p)
            } else {
                None
            };
            let body = self.parse_block_vec()?;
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
            });
        }
        Ok(Stmt {
            kind: StmtKind::Try { block, catch, finally },
            span: Span::new(start, self.prev_end),
        })
    }

    fn parse_export_stmt(&mut self) -> Result<Stmt, ParseError> {
        let start = self.expect(&TokenKind::Export)?.span.start;
        if self.eat(&TokenKind::Default)? {
            let expr = self.parse_assign_expr(true)?;
            self.eat_semi()?;
            return Ok(Stmt {
                kind: StmtKind::ExportDefault(Box::new(expr)),
                span: Span::new(start, self.prev_end),
            });
        }
        if self.eat(&TokenKind::LBrace)? {
            let mut items = Vec::new();
            while self.cur.kind != TokenKind::RBrace && self.cur.kind != TokenKind::Eof {
                let (local, _) = self.expect_prop_atom()?;
                let exported = if self.is_contextual("as") {
                    self.bump()?;
                    self.expect_prop_atom()?.0
                } else {
                    local
                };
                items.push((local, exported));
                if !self.eat(&TokenKind::Comma)? {
                    break;
                }
            }
            self.expect(&TokenKind::RBrace)?;
            self.eat_semi()?;
            return Ok(Stmt {
                kind: StmtKind::ExportList(items),
                span: Span::new(start, self.prev_end),
            });
        }
        let decl = self.parse_stmt()?;
        Ok(Stmt {
            kind: StmtKind::ExportDecl(Box::new(decl)),
            span: Span::new(start, self.prev_end),
        })
    }

    fn parse_import_stmt(&mut self) -> Result<Stmt, ParseError> {
        let start = self.expect(&TokenKind::Import)?.span.start;
        while !matches!(self.cur.kind, TokenKind::Semi | TokenKind::Eof) && !self.cur.line_before {
            self.bump()?;
        }
        let _ = self.eat(&TokenKind::Semi)?;
        Ok(Stmt {
            kind: StmtKind::Import,
            span: Span::new(start, self.prev_end),
        })
    }

    fn parse_function(&mut self, is_async: bool, is_expr: bool) -> Result<Function, ParseError> {
        let start = self.expect(&TokenKind::Function)?.span.start;
        let is_generator = self.eat(&TokenKind::Star)?;
        let name = if self.is_ident_like() {
            Some(self.expect_ident()?.0)
        } else if is_expr {
            None
        } else {
            None
        };
        let prev_async = self.in_async;
        let prev_gen = self.in_generator;
        self.in_async = is_async;
        self.in_generator = is_generator;
        let res = (|| {
            let params = self.parse_param_list()?;
            let body = self.parse_block_vec()?;
            Ok(Function {
                name,
                params,
                body,
                is_async,
                is_generator,
                is_arrow: false,
                span: Span::new(start, self.prev_end),
            })
        })();
        self.in_async = prev_async;
        self.in_generator = prev_gen;
        res
    }

    fn parse_param_list(&mut self) -> Result<Vec<Param>, ParseError> {
        self.expect(&TokenKind::LParen)?;
        let mut params = Vec::new();
        while self.cur.kind != TokenKind::RParen && self.cur.kind != TokenKind::Eof {
            let is_rest = self.eat(&TokenKind::DotDotDot)?;
            let pattern = self.parse_binding_pattern()?;
            let default = if !is_rest && self.eat(&TokenKind::Assign)? {
                Some(self.parse_assign_expr(true)?)
            } else {
                None
            };
            params.push(Param { pattern, default, is_rest });
            if !self.eat(&TokenKind::Comma)? {
                break;
            }
        }
        self.expect(&TokenKind::RParen)?;
        Ok(params)
    }

    fn parse_class(&mut self) -> Result<Class, ParseError> {
        let start = self.expect(&TokenKind::Class)?.span.start;
        let name = if matches!(self.cur.kind, TokenKind::Ident(_)) {
            Some(self.expect_ident()?.0)
        } else {
            None
        };
        let super_class = if self.eat(&TokenKind::Extends)? {
            Some(Box::new(self.parse_lhs_expr()?))
        } else {
            None
        };
        self.expect(&TokenKind::LBrace)?;
        let mut constructor = None;
        let mut methods = Vec::new();
        let mut fields = Vec::new();
        while self.cur.kind != TokenKind::RBrace && self.cur.kind != TokenKind::Eof {
            if self.eat(&TokenKind::Semi)? {
                continue;
            }
            let elem_start = self.cur.span.start;
            let mut is_static = false;
            if self.is_contextual("static") {
                let cp = self.checkpoint();
                self.bump()?;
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
                if !matches!(
                    self.cur.kind,
                    TokenKind::LParen | TokenKind::Assign | TokenKind::Semi | TokenKind::RBrace
                ) {
                    kind = if is_get { MethodKind::Getter } else { MethodKind::Setter };
                } else {
                    self.restore(cp);
                }
            }
            let key = self.parse_prop_key()?;
            if self.cur.kind == TokenKind::LParen {
                let prev_async = self.in_async;
                let prev_gen = self.in_generator;
                self.in_async = is_async;
                self.in_generator = is_generator;
                let parsed = (|| -> Result<_, ParseError> {
                    let params = self.parse_param_list()?;
                    let body = self.parse_block_vec()?;
                    Ok((params, body))
                })();
                self.in_async = prev_async;
                self.in_generator = prev_gen;
                let (params, body) = parsed?;
                let fn_name = match &key {
                    PropKey::Ident(a) => Some(*a),
                    _ => None,
                };
                let func = Function {
                    name: fn_name,
                    params,
                    body,
                    is_async,
                    is_generator,
                    is_arrow: false,
                    span: Span::new(elem_start, self.prev_end),
                };
                if !is_static && kind == MethodKind::Method && fn_name == Some(atoms::CONSTRUCTOR) {
                    constructor = Some(func);
                } else {
                    methods.push(ClassMethod { key, func, is_static, kind });
                }
            } else {
                let init = if self.eat(&TokenKind::Assign)? {
                    Some(self.parse_assign_expr(true)?)
                } else {
                    None
                };
                self.eat_semi()?;
                fields.push(ClassField { key, init, is_static });
            }
        }
        let end = self.expect(&TokenKind::RBrace)?.span.end;
        Ok(Class {
            name,
            super_class,
            constructor,
            methods,
            fields,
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

    fn try_parse_arrow(&mut self) -> Result<Option<Expr>, ParseError> {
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

        let params = if let Some(p) = single_async_param {
            vec![p]
        } else if self.cur.kind == TokenKind::LParen {
            match self.parse_param_list() {
                Ok(p) => p,
                Err(_) => {
                    self.restore(cp);
                    return Ok(None);
                }
            }
        } else if self.is_ident_like() {
            let (atom, span) = self.expect_ident()?;
            vec![Param {
                pattern: BindingPattern::Ident(atom, span),
                default: None,
                is_rest: false,
            }]
        } else {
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
        self.in_async = is_async;
        self.in_generator = false;
        let body_res = if self.cur.kind == TokenKind::LBrace {
            self.parse_block_vec()
        } else {
            self.parse_assign_expr(true).map(|expr| {
                let span = expr.span;
                vec![Stmt { kind: StmtKind::Return(Some(expr)), span }]
            })
        };
        self.in_async = prev_async;
        self.in_generator = prev_gen;
        let body = body_res?;

        let span = Span::new(start, self.prev_end);
        Ok(Some(Expr {
            kind: ExprKind::Arrow(Box::new(Function {
                name: None,
                params,
                body,
                is_async,
                is_generator: false,
                is_arrow: true,
                span,
            })),
            span,
        }))
    }

    fn parse_assign_expr(&mut self, allow_in: bool) -> Result<Expr, ParseError> {
        if self.cur.kind == TokenKind::LParen || self.is_ident_like() {
            if let Some(arrow) = self.try_parse_arrow()? {
                return Ok(arrow);
            }
        }
        if self.cur.kind == TokenKind::Yield && self.in_generator {
            let start = self.bump()?.span.start;
            let delegate = !self.cur.line_before && self.eat(&TokenKind::Star)?;
            let arg = if self.cur.line_before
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
        let mut lhs = self.parse_unary_expr()?;
        while let Some((prec, right_assoc)) = self.binary_prec(allow_in) {
            if prec < min_prec {
                break;
            }
            let op_tok = self.bump()?;
            let next_min = if right_assoc { prec } else { prec + 1 };
            let rhs = self.parse_binary_expr(allow_in, next_min)?;
            let span = lhs.span.merge(rhs.span);
            lhs = match op_tok.kind {
                TokenKind::Nullish => Expr {
                    kind: ExprKind::Logical { op: LogicalOp::Nullish, lhs: Box::new(lhs), rhs: Box::new(rhs) },
                    span,
                },
                TokenKind::Or => Expr {
                    kind: ExprKind::Logical { op: LogicalOp::Or, lhs: Box::new(lhs), rhs: Box::new(rhs) },
                    span,
                },
                TokenKind::And => Expr {
                    kind: ExprKind::Logical { op: LogicalOp::And, lhs: Box::new(lhs), rhs: Box::new(rhs) },
                    span,
                },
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
                let span = Span::new(start, arg.span.end);
                Ok(Expr { kind: ExprKind::Unary { op: UnaryOp::Delete, arg: Box::new(arg) }, span })
            }
            TokenKind::Await if self.in_async => {
                self.bump()?;
                let arg = self.parse_unary_expr()?;
                let span = Span::new(start, arg.span.end);
                Ok(Expr { kind: ExprKind::Await(Box::new(arg)), span })
            }
            TokenKind::PlusPlus => {
                self.bump()?;
                let arg = self.parse_unary_expr()?;
                let span = Span::new(start, arg.span.end);
                Ok(Expr {
                    kind: ExprKind::Update { op: UpdateOp::Inc, prefix: true, arg: Box::new(arg) },
                    span,
                })
            }
            TokenKind::MinusMinus => {
                self.bump()?;
                let arg = self.parse_unary_expr()?;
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
                let tok = self.bump()?;
                let span = expr.span.merge(tok.span);
                return Ok(Expr {
                    kind: ExprKind::Update { op: UpdateOp::Inc, prefix: false, arg: Box::new(expr) },
                    span,
                });
            }
            if self.cur.kind == TokenKind::MinusMinus {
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
                    let (prop, prop_span) = self.expect_prop_atom()?;
                    let span = expr.span.merge(prop_span);
                    expr = Expr {
                        kind: ExprKind::Member { object: Box::new(expr), prop, optional: false },
                        span,
                    };
                }
                TokenKind::QuestionDot => {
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
                    let args = self.parse_call_args()?;
                    let span = Span::new(expr.span.start, self.prev_end);
                    expr = Expr {
                        kind: ExprKind::Call { callee: Box::new(expr), args, optional: false },
                        span,
                    };
                }
                TokenKind::TemplateNoSub(_) | TokenKind::TemplateHead(_) => {
                    expr = self.parse_tagged_template(expr)?;
                }
                _ => break,
            }
        }
        Ok(expr)
    }

    fn parse_tagged_template(&mut self, tag: Expr) -> Result<Expr, ParseError> {
        let start = tag.span.start;
        let mut cooked: Vec<Box<str>> = Vec::new();
        let mut raw: Vec<Box<str>> = Vec::new();
        let mut exprs: Vec<Expr> = Vec::new();

        match self.cur.kind.clone() {
            TokenKind::TemplateNoSub(s) => {
                let raw_s: Box<str> = self.lexer.last_template_raw().into();
                self.bump()?;
                cooked.push(s);
                raw.push(raw_s);
            }
            TokenKind::TemplateHead(head) => {
                let head_raw: Box<str> = self.lexer.last_template_raw().into();
                self.bump()?;
                cooked.push(head);
                raw.push(head_raw);
                loop {
                    let expr = self.parse_expr(true)?;
                    exprs.push(expr);
                    if self.cur.kind != TokenKind::RBrace {
                        return Err(ParseError {
                            message: format!(
                                "Expected '}}' in template literal, got {:?}",
                                self.cur.kind
                            ),
                            span: self.cur.span,
                        });
                    }
                    let tail_tok = self.lexer.next_template_tail()?;
                    let seg_raw: Box<str> = self.lexer.last_template_raw().into();
                    self.prev_end = tail_tok.span.end;
                    match tail_tok.kind {
                        TokenKind::TemplateTail(s) => {
                            cooked.push(s);
                            raw.push(seg_raw);
                            self.cur = self.lexer.next_token(self.interner)?;
                            break;
                        }
                        TokenKind::TemplateMid(s) => {
                            cooked.push(s);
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
        let cooked_arr = Expr {
            kind: ExprKind::Array(
                cooked
                    .into_iter()
                    .map(|s| ArrayElem::Expr(Expr { kind: ExprKind::Str(s), span }))
                    .collect(),
            ),
            span,
        };
        let raw_arr = Expr {
            kind: ExprKind::Array(
                raw.into_iter()
                    .map(|s| ArrayElem::Expr(Expr { kind: ExprKind::Str(s), span }))
                    .collect(),
            ),
            span,
        };
        let raw_atom = self.interner.intern("raw");
        let raw_holder = Expr {
            kind: ExprKind::Object(vec![ObjProp::KeyValue {
                key: PropKey::Ident(raw_atom),
                value: raw_arr,
            }]),
            span,
        };
        let template_obj = Expr {
            kind: ExprKind::Call {
                callee: Box::new(Expr {
                    kind: ExprKind::Member {
                        object: Box::new(Expr { kind: ExprKind::Ident(atoms::OBJECT), span }),
                        prop: atoms::ASSIGN,
                        optional: false,
                    },
                    span,
                }),
                args: vec![CallArg::Expr(cooked_arr), CallArg::Expr(raw_holder)],
                optional: false,
            },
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
        let start = self.expect(&TokenKind::New)?.span.start;
        if self.eat(&TokenKind::Dot)? {
            let (prop, prop_span) = self.expect_ident()?;
            if self.interner.resolve(prop) == "target" {
                return Ok(Expr {
                    kind: ExprKind::Ident(atoms::UNDEFINED),
                    span: Span::new(start, prop_span.end),
                });
            }
            return Err(ParseError {
                message: format!(
                    "Expected 'target' after 'new.', got '{}'",
                    self.interner.resolve(prop)
                ),
                span: prop_span,
            });
        }
        let mut callee = if self.cur.kind == TokenKind::New {
            self.parse_new_expr()?
        } else {
            self.parse_primary_expr()?
        };
        loop {
            match self.cur.kind {
                TokenKind::Dot => {
                    self.bump()?;
                    let (prop, prop_span) = self.expect_prop_atom()?;
                    let span = callee.span.merge(prop_span);
                    callee = Expr {
                        kind: ExprKind::Member { object: Box::new(callee), prop, optional: false },
                        span,
                    };
                }
                TokenKind::LBracket => {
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
                _ => break,
            }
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
                Ok(Expr { kind: ExprKind::Int(i), span: tok.span })
            }
            TokenKind::Float(f) => {
                let tok = self.bump()?;
                Ok(Expr { kind: ExprKind::Float(f), span: tok.span })
            }
            TokenKind::Str(s) => {
                let tok = self.bump()?;
                Ok(Expr { kind: ExprKind::Str(s), span: tok.span })
            }
            TokenKind::TemplateNoSub(s) => {
                let tok = self.bump()?;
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
                if self.interner.resolve(atom) == "async" {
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
                Ok(Expr { kind: ExprKind::Ident(atom), span: tok.span })
            }
            TokenKind::Let => {
                let tok = self.bump()?;
                let atom = self.interner.intern("let");
                Ok(Expr { kind: ExprKind::Ident(atom), span: tok.span })
            }
            TokenKind::Await if !self.in_async => {
                let tok = self.bump()?;
                let atom = self.interner.intern("await");
                Ok(Expr { kind: ExprKind::Ident(atom), span: tok.span })
            }
            TokenKind::Yield if !self.in_generator => {
                let tok = self.bump()?;
                let atom = self.interner.intern("yield");
                Ok(Expr { kind: ExprKind::Ident(atom), span: tok.span })
            }
            TokenKind::LParen => {
                self.bump()?;
                let expr = self.parse_expr(true)?;
                let end = self.expect(&TokenKind::RParen)?.span.end;
                Ok(Expr { kind: expr.kind, span: Span::new(start, end) })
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
            other => Err(ParseError {
                message: format!("Unexpected token {:?} in expression", other),
                span: self.cur.span,
            }),
        }
    }

    fn parse_template_expr(&mut self, start: u32, head: Box<str>) -> Result<Expr, ParseError> {
        self.bump()?; // consume TemplateHead
        let mut quasis = vec![head];
        let mut exprs = Vec::new();
        loop {
            let expr = self.parse_expr(true)?;
            exprs.push(expr);
            if self.cur.kind != TokenKind::RBrace {
                return Err(ParseError {
                    message: format!("Expected '}}' in template literal, got {:?}", self.cur.kind),
                    span: self.cur.span,
                });
            }
            // Directly ask lexer for next template segment starting after `}`
            let tail_tok = self.lexer.next_template_tail()?;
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
                elems.push(ArrayElem::Spread(self.parse_assign_expr(true)?));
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
                props.push(ObjProp::Spread(self.parse_assign_expr(true)?));
                if !self.eat(&TokenKind::Comma)? {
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
                        TokenKind::Colon | TokenKind::Comma | TokenKind::RBrace | TokenKind::LParen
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
                    TokenKind::Colon | TokenKind::Comma | TokenKind::RBrace | TokenKind::LParen
                ) {
                    kind = if is_get { MethodKind::Getter } else { MethodKind::Setter };
                } else {
                    self.restore(cp);
                }
            }

            let key = self.parse_prop_key()?;
            if self.cur.kind == TokenKind::LParen {
                let prev_async = self.in_async;
                let prev_gen = self.in_generator;
                self.in_async = is_async;
                self.in_generator = is_generator;
                let parsed = (|| -> Result<_, ParseError> {
                    let params = self.parse_param_list()?;
                    let body = self.parse_block_vec()?;
                    Ok((params, body))
                })();
                self.in_async = prev_async;
                self.in_generator = prev_gen;
                let (params, body) = parsed?;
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
                        span: Span::new(prop_start, self.prev_end),
                    },
                    kind,
                });
            } else if self.eat(&TokenKind::Colon)? {
                let value = self.parse_assign_expr(true)?;
                props.push(ObjProp::KeyValue { key, value });
            } else if let PropKey::Ident(atom) = key {
                props.push(ObjProp::KeyValue {
                    key: PropKey::Ident(atom),
                    value: Expr {
                        kind: ExprKind::Ident(atom),
                        span: Span::new(prop_start, self.prev_end),
                    },
                });
            } else {
                return Err(ParseError {
                    message: "Expected ':' after property key".into(),
                    span: self.cur.span,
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
}

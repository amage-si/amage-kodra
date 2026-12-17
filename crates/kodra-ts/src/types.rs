//! Complete recursive-descent TypeScript 5.x type grammar parser.
//!
//! Runs in `Lexer::next_type_token()` mode (where `>` is always a single `TokKind::Gt`)
//! so nested generic closers like `Map<string, Array<T>>` parse cleanly without hacks.
//! Callers re-sync their JS expression lexer at `prev_end` after consuming a type.

use crate::hints::{parse_type_ref, TsFieldDef, TsInterfaceDef, TsTypeRef};
use crate::lexer::{Lexer, TokKind, Token, TsError};

pub const MAX_TYPE_DEPTH: u16 = 128;

pub struct TypeParser<'a> {
    lexer: Lexer<'a>,
    cur: Token,
    prev_end: u32,
    depth: u16,
    step_budget: u32,
}

impl<'a> TypeParser<'a> {
    /// Start parsing a type starting at `start_pos` in `src`.
    pub fn at(src: &'a str, start_pos: usize) -> Result<Self, TsError> {
        let mut lexer = Lexer::new(src);
        lexer.set_pos(start_pos);
        let cur = lexer.next_type_token()?;
        Ok(Self {
            lexer,
            cur,
            prev_end: start_pos as u32,
            depth: 0,
            step_budget: 200_000,
        })
    }

    /// Start parsing with a tighter step budget (used for speculative generic lookahead
    /// to prevent quadratic backtracking on adversarial `a < b < c < ...` inputs).
    pub fn at_speculative(src: &'a str, start_pos: usize, budget: u32) -> Result<Self, TsError> {
        let mut p = Self::at(src, start_pos)?;
        p.step_budget = budget;
        Ok(p)
    }

    #[inline]
    pub fn prev_end(&self) -> usize {
        self.prev_end as usize
    }

    #[inline]
    pub fn cur(&self) -> Token {
        self.cur
    }

    #[inline]
    fn src(&self) -> &'a str {
        self.lexer.src()
    }

    #[inline]
    fn cur_text(&self) -> &'a str {
        self.cur.text(self.src())
    }

    #[inline]
    fn is_ident_text(&self, s: &str) -> bool {
        self.cur.kind == TokKind::Ident && !self.cur.escaped && self.cur_text() == s
    }

    #[inline]
    fn checkpoint(&self) -> (usize, Token, u32, u16) {
        (self.lexer.pos(), self.cur, self.prev_end, self.depth)
    }

    #[inline]
    fn restore(&mut self, cp: (usize, Token, u32, u16)) {
        self.lexer.set_pos(cp.0);
        self.cur = cp.1;
        self.prev_end = cp.2;
        self.depth = cp.3;
    }

    #[inline]
    fn bump(&mut self) -> Result<Token, TsError> {
        if self.step_budget == 0 {
            return Err(TsError::new(
                "KODRA_E2001",
                "Type expression exceeded complexity budget",
                self.cur.span,
            ));
        }
        self.step_budget -= 1;
        let prev = self.cur;
        self.prev_end = prev.span.end;
        self.cur = self.lexer.next_type_token()?;
        Ok(prev)
    }

    #[inline]
    fn eat(&mut self, kind: TokKind) -> Result<bool, TsError> {
        if self.cur.kind == kind {
            self.bump()?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    #[inline]
    fn expect(&mut self, kind: TokKind) -> Result<Token, TsError> {
        if self.cur.kind == kind {
            self.bump()
        } else {
            Err(TsError::new(
                "KODRA_E2001",
                format!(
                    "Expected {:?} in TypeScript type, found '{}'",
                    kind,
                    self.cur_text()
                ),
                self.cur.span,
            ))
        }
    }

    fn enter_depth(&mut self) -> Result<(), TsError> {
        self.depth += 1;
        if self.depth > MAX_TYPE_DEPTH {
            return Err(TsError::new(
                "KODRA_E2001",
                "TypeScript type nesting limit exceeded",
                self.cur.span,
            ));
        }
        Ok(())
    }

    #[inline]
    fn leave_depth(&mut self) {
        self.depth -= 1;
    }

    /// Parse a return type annotation (supporting type predicates `x is T`, `asserts x`, `asserts x is T`).
    pub fn parse_return_type(&mut self) -> Result<usize, TsError> {
        self.enter_depth()?;
        let res = self.parse_return_type_inner();
        self.leave_depth();
        res
    }

    fn parse_return_type_inner(&mut self) -> Result<usize, TsError> {
        // `asserts x` | `asserts x is T` | `asserts this` | `asserts this is T`
        if self.is_ident_text("asserts") {
            let cp = self.checkpoint();
            self.bump()?;
            if !self.cur.line_before
                && (self.cur.kind == TokKind::This || is_type_ident_or_keyword(self.cur.kind))
            {
                self.bump()?;
                if self.is_ident_text("is") && !self.cur.line_before {
                    self.bump()?;
                    self.parse_type_inner(true)?;
                }
                return Ok(self.prev_end());
            }
            self.restore(cp);
        }

        // `this is T` or `paramName is T`
        if self.cur.kind == TokKind::This || self.cur.kind == TokKind::Ident {
            let cp = self.checkpoint();
            self.bump()?;
            if self.is_ident_text("is") && !self.cur.line_before {
                self.bump()?;
                self.parse_type_inner(true)?;
                return Ok(self.prev_end());
            }
            self.restore(cp);
        }

        self.parse_type_inner(true)
    }

    /// Parse any TypeScript type expression, returning the ending byte offset.
    pub fn parse_type(&mut self) -> Result<usize, TsError> {
        self.parse_type_inner(true)
    }

    /// Parse the right-hand side of a `type Alias = ...` declaration.
    /// Returns `(end_offset, Some(fields))` iff the entire RHS is a plain object type literal
    /// `{ ... }` (not a mapped type, union, intersection, array, or conditional type).
    pub fn parse_type_alias_rhs(&mut self) -> Result<(usize, Option<Vec<TsFieldDef>>), TsError> {
        if self.cur.kind != TokKind::LBrace {
            let end = self.parse_type_inner(true)?;
            return Ok((end, None));
        }
        self.enter_depth()?;
        let res = self.parse_type_alias_obj_rhs();
        self.leave_depth();
        res
    }

    fn parse_type_alias_obj_rhs(&mut self) -> Result<(usize, Option<Vec<TsFieldDef>>), TsError> {
        let (obj_end, maybe_fields) = self.parse_object_or_mapped_type_collecting(true)?;
        let mut is_plain_obj = true;
        if self.cur.kind == TokKind::LBracket && !self.cur.line_before {
            self.parse_postfix_type_ops()?;
            is_plain_obj = false;
        }
        while self.eat(TokKind::Amp)? {
            self.parse_prefix_type()?;
            is_plain_obj = false;
        }
        while self.eat(TokKind::Pipe)? {
            self.parse_intersection_type()?;
            is_plain_obj = false;
        }
        if self.cur.kind == TokKind::Extends {
            let cp = self.checkpoint();
            self.bump()?;
            if self.parse_type_inner(false).is_ok() && self.eat(TokKind::Question)? {
                self.parse_type_inner(true)?;
                self.expect(TokKind::Colon)?;
                self.parse_type_inner(true)?;
                is_plain_obj = false;
            } else {
                self.restore(cp);
            }
        }
        if is_plain_obj {
            Ok((obj_end, maybe_fields))
        } else {
            Ok((self.prev_end(), None))
        }
    }

    fn parse_type_inner(&mut self, allow_conditional: bool) -> Result<usize, TsError> {
        self.enter_depth()?;
        let res = self.parse_type_body(allow_conditional);
        self.leave_depth();
        res
    }

    fn parse_type_body(&mut self, allow_conditional: bool) -> Result<usize, TsError> {
        // Function / constructor types:
        // - `abstract new <T>(...) => R`
        // - `new <T>(...) => R`
        // - `<T>(...) => R`
        // - `(params) => R`
        if self.is_ident_text("abstract") {
            let cp = self.checkpoint();
            self.bump()?;
            if self.cur.kind == TokKind::New && !self.cur.line_before {
                self.bump()?;
                return self.parse_fn_or_ctor_type_tail();
            }
            self.restore(cp);
        }
        if self.cur.kind == TokKind::New {
            self.bump()?;
            return self.parse_fn_or_ctor_type_tail();
        }
        if self.cur.kind == TokKind::Lt {
            return self.parse_fn_or_ctor_type_tail();
        }

        // Union (with optional leading `|`) / Intersection
        self.parse_union_type()?;

        // Conditional type: `CheckType extends ExtendsType ? TrueType : FalseType`
        if allow_conditional && self.cur.kind == TokKind::Extends {
            let cp = self.checkpoint();
            self.bump()?;
            if self.parse_type_inner(false).is_ok() && self.eat(TokKind::Question)? {
                self.parse_type_inner(true)?;
                self.expect(TokKind::Colon)?;
                self.parse_type_inner(true)?;
            } else {
                self.restore(cp);
            }
        }

        Ok(self.prev_end())
    }

    fn parse_fn_or_ctor_type_tail(&mut self) -> Result<usize, TsError> {
        if self.cur.kind == TokKind::Lt {
            self.parse_type_params()?;
        }
        self.expect(TokKind::LParen)?;
        self.parse_type_param_list_items()?;
        self.expect(TokKind::RParen)?;
        self.expect(TokKind::Arrow)?;
        self.parse_return_type()
    }

    fn parse_union_type(&mut self) -> Result<(), TsError> {
        let _ = self.eat(TokKind::Pipe)?;
        self.parse_intersection_type()?;
        while self.eat(TokKind::Pipe)? {
            self.parse_intersection_type()?;
        }
        Ok(())
    }

    fn parse_intersection_type(&mut self) -> Result<(), TsError> {
        let _ = self.eat(TokKind::Amp)?;
        self.parse_prefix_type()?;
        while self.eat(TokKind::Amp)? {
            self.parse_prefix_type()?;
        }
        Ok(())
    }

    fn parse_prefix_type(&mut self) -> Result<(), TsError> {
        // `keyof T`, `readonly T`, `unique symbol`, `infer U [extends C]`
        if self.is_ident_text("keyof") || self.is_ident_text("readonly") {
            let cp = self.checkpoint();
            self.bump()?;
            // Only prefix operator if not followed by `.` or `<` or `?` or `:` or `=` or delimiter
            if !matches!(
                self.cur.kind,
                TokKind::Dot
                    | TokKind::Lt
                    | TokKind::Gt
                    | TokKind::Comma
                    | TokKind::Semi
                    | TokKind::RParen
                    | TokKind::RBracket
                    | TokKind::RBrace
                    | TokKind::Pipe
                    | TokKind::Amp
                    | TokKind::Colon
                    | TokKind::Question
                    | TokKind::Assign
                    | TokKind::Eof
            ) {
                return self.parse_prefix_type();
            }
            self.restore(cp);
        }

        if self.is_ident_text("unique") {
            let cp = self.checkpoint();
            self.bump()?;
            if !self.cur.line_before && self.is_ident_text("symbol") {
                self.bump()?;
                return self.parse_postfix_type_ops();
            }
            self.restore(cp);
        }

        if self.is_ident_text("infer") {
            let cp = self.checkpoint();
            self.bump()?;
            if !self.cur.line_before && is_type_ident_or_keyword(self.cur.kind) {
                self.bump()?;
                if self.cur.kind == TokKind::Extends {
                    let cp2 = self.checkpoint();
                    self.bump()?;
                    // Note: in `T extends infer U extends number ? ... : ...`, the `extends`
                    // after `infer U` is a constraint unless immediately followed by `?` later
                    // at the outer conditional level. Using `allow_conditional = false` handles both!
                    if self.parse_type_inner(false).is_err() {
                        self.restore(cp2);
                    }
                }
                return Ok(());
            }
            self.restore(cp);
        }

        if self.cur.kind == TokKind::Typeof {
            self.bump()?;
            if self.cur.kind == TokKind::Import {
                self.parse_import_type()?;
            } else {
                self.parse_entity_name()?;
                if self.cur.kind == TokKind::Lt {
                    self.parse_type_args()?;
                }
            }
            return self.parse_postfix_type_ops();
        }

        // Function type starting with `(`: try `(params) => ReturnType` before parenthesized `(T)`
        if self.cur.kind == TokKind::LParen {
            let cp = self.checkpoint();
            if self.try_parse_paren_fn_type()? {
                return Ok(());
            }
            self.restore(cp);
        }

        self.parse_primary_type()?;
        self.parse_postfix_type_ops()
    }

    fn try_parse_paren_fn_type(&mut self) -> Result<bool, TsError> {
        self.expect(TokKind::LParen)?;
        if self.parse_type_param_list_items().is_err() {
            return Ok(false);
        }
        if self.cur.kind != TokKind::RParen {
            return Ok(false);
        }
        self.bump()?;
        if self.cur.kind != TokKind::Arrow {
            return Ok(false);
        }
        self.bump()?;
        self.parse_return_type()?;
        Ok(true)
    }

    fn parse_postfix_type_ops(&mut self) -> Result<(), TsError> {
        while self.cur.kind == TokKind::LBracket && !self.cur.line_before {
            self.bump()?;
            if self.cur.kind == TokKind::RBracket {
                // `T[]`
                self.bump()?;
            } else {
                // `T[K]`
                self.parse_type_inner(true)?;
                self.expect(TokKind::RBracket)?;
            }
        }
        Ok(())
    }

    fn parse_primary_type(&mut self) -> Result<(), TsError> {
        match self.cur.kind {
            TokKind::LParen => {
                self.bump()?;
                self.parse_type_inner(true)?;
                self.expect(TokKind::RParen)?;
                Ok(())
            }
            TokKind::LBracket => self.parse_tuple_type(),
            TokKind::LBrace => {
                self.parse_object_or_mapped_type()?;
                Ok(())
            }
            TokKind::Import => self.parse_import_type(),
            TokKind::Str
            | TokKind::Number
            | TokKind::True
            | TokKind::False
            | TokKind::Null
            | TokKind::Void
            | TokKind::This
            | TokKind::TemplateNoSub => {
                self.bump()?;
                Ok(())
            }
            TokKind::TemplateHead => self.parse_template_literal_type(),
            TokKind::Minus | TokKind::Plus => {
                self.bump()?;
                self.expect(TokKind::Number)?;
                Ok(())
            }
            TokKind::Ident => {
                self.parse_entity_name()?;
                if self.cur.kind == TokKind::Lt {
                    self.parse_type_args()?;
                }
                Ok(())
            }
            k if is_type_ident_or_keyword(k) => {
                // Fallback for contextual/keyword type names (e.g. `export.default`, `typeof`)
                self.parse_entity_name()?;
                if self.cur.kind == TokKind::Lt {
                    self.parse_type_args()?;
                }
                Ok(())
            }
            _ => Err(TsError::new(
                "KODRA_E2001",
                format!(
                    "Unexpected token '{}' in TypeScript type",
                    self.cur_text()
                ),
                self.cur.span,
            )),
        }
    }

    fn parse_entity_name(&mut self) -> Result<(), TsError> {
        if !is_type_ident_or_keyword(self.cur.kind) {
            return Err(TsError::new(
                "KODRA_E2001",
                format!("Expected type name, found '{}'", self.cur_text()),
                self.cur.span,
            ));
        }
        self.bump()?;
        while self.eat(TokKind::Dot)? {
            if !is_type_ident_or_keyword(self.cur.kind) {
                return Err(TsError::new(
                    "KODRA_E2001",
                    format!(
                        "Expected identifier after '.' in type name, found '{}'",
                        self.cur_text()
                    ),
                    self.cur.span,
                ));
            }
            self.bump()?;
        }
        Ok(())
    }

    fn parse_import_type(&mut self) -> Result<(), TsError> {
        self.expect(TokKind::Import)?;
        self.expect(TokKind::LParen)?;
        self.expect(TokKind::Str)?;
        // Optional import attributes `{ with: { ... } }` or `{ assert: { ... } }`
        if self.eat(TokKind::Comma)? && self.cur.kind != TokKind::RParen {
            self.parse_type_inner(true)?;
            let _ = self.eat(TokKind::Comma)?;
        }
        self.expect(TokKind::RParen)?;
        while self.eat(TokKind::Dot)? {
            if !is_type_ident_or_keyword(self.cur.kind) {
                return Err(TsError::new(
                    "KODRA_E2001",
                    "Expected identifier after '.' in import() type",
                    self.cur.span,
                ));
            }
            self.bump()?;
        }
        if self.cur.kind == TokKind::Lt {
            self.parse_type_args()?;
        }
        Ok(())
    }

    fn parse_template_literal_type(&mut self) -> Result<(), TsError> {
        // Consume TemplateHead
        self.bump()?;
        loop {
            self.parse_type_inner(true)?;
            if self.cur.kind != TokKind::RBrace {
                return Err(TsError::new(
                    "KODRA_E2001",
                    "Expected '}' in template literal type",
                    self.cur.span,
                ));
            }
            // Resume template tail directly from right after `}`
            let brace_end = self.cur.span.end;
            self.prev_end = brace_end;
            self.lexer.set_pos(brace_end as usize);
            let tail = self.lexer.next_template_tail()?;
            self.cur = tail;
            match tail.kind {
                TokKind::TemplateTail => {
                    self.bump()?;
                    return Ok(());
                }
                TokKind::TemplateMid => {
                    self.bump()?;
                }
                _ => {
                    return Err(TsError::new(
                        "KODRA_E2001",
                        "Malformed template literal type",
                        tail.span,
                    ));
                }
            }
        }
    }

    fn parse_tuple_type(&mut self) -> Result<(), TsError> {
        self.expect(TokKind::LBracket)?;
        while self.cur.kind != TokKind::RBracket && self.cur.kind != TokKind::Eof {
            let _ = self.eat(TokKind::DotDotDot)?;
            // Labeled tuple element: `name?: T` or `name: T`
            let cp = self.checkpoint();
            if is_type_ident_or_keyword(self.cur.kind) {
                self.bump()?;
                let _ = self.eat(TokKind::Question)?;
                if self.eat(TokKind::Colon)? {
                    self.parse_type_inner(true)?;
                } else {
                    self.restore(cp);
                    self.parse_type_inner(true)?;
                    let _ = self.eat(TokKind::Question)?;
                }
            } else {
                self.parse_type_inner(true)?;
                let _ = self.eat(TokKind::Question)?;
            }
            if !self.eat(TokKind::Comma)? {
                break;
            }
        }
        self.expect(TokKind::RBracket)?;
        Ok(())
    }

    /// Parse `{ ... }` (object type literal, interface body, or mapped type).
    pub fn parse_object_or_mapped_type(&mut self) -> Result<usize, TsError> {
        let (end, _) = self.parse_object_or_mapped_type_collecting(false)?;
        Ok(end)
    }

    fn parse_object_or_mapped_type_collecting(
        &mut self,
        collect_fields: bool,
    ) -> Result<(usize, Option<Vec<TsFieldDef>>), TsError> {
        self.enter_depth()?;
        let res = self.parse_object_or_mapped_type_inner(collect_fields);
        self.leave_depth();
        res
    }

    fn parse_object_or_mapped_type_inner(
        &mut self,
        collect_fields: bool,
    ) -> Result<(usize, Option<Vec<TsFieldDef>>), TsError> {
        self.expect(TokKind::LBrace)?;

        // Check for mapped type: `{ [+|-] readonly [K in KeyType [as Name]] [+|-]? : ValueType }`
        if self.try_parse_mapped_type()? {
            let _ = self.eat(TokKind::Semi)? || self.eat(TokKind::Comma)?;
            self.expect(TokKind::RBrace)?;
            return Ok((self.prev_end(), None));
        }

        let mut fields = if collect_fields {
            Some(Vec::new())
        } else {
            None
        };

        while self.cur.kind != TokKind::RBrace && self.cur.kind != TokKind::Eof {
            if self.eat(TokKind::Semi)? || self.eat(TokKind::Comma)? {
                continue;
            }
            self.parse_type_member_collecting(fields.as_mut())?;
            let _ = self.eat(TokKind::Semi)? || self.eat(TokKind::Comma)?;
        }
        self.expect(TokKind::RBrace)?;
        Ok((self.prev_end(), fields))
    }

    fn try_parse_mapped_type(&mut self) -> Result<bool, TsError> {
        let cp = self.checkpoint();
        // Optional `+readonly`, `-readonly`, `readonly`
        if matches!(self.cur.kind, TokKind::Plus | TokKind::Minus) {
            self.bump()?;
            if !self.is_ident_text("readonly") {
                self.restore(cp);
                return Ok(false);
            }
            self.bump()?;
        } else if self.is_ident_text("readonly") {
            self.bump()?;
        }
        if self.cur.kind != TokKind::LBracket {
            self.restore(cp);
            return Ok(false);
        }
        self.bump()?;
        if !is_type_ident_or_keyword(self.cur.kind) {
            self.restore(cp);
            return Ok(false);
        }
        self.bump()?;
        if self.cur.kind != TokKind::In {
            self.restore(cp);
            return Ok(false);
        }
        self.bump()?;
        self.parse_type_inner(true)?;
        if self.is_ident_text("as") {
            self.bump()?;
            self.parse_type_inner(true)?;
        }
        self.expect(TokKind::RBracket)?;
        // Optional `+?`, `-?`, `?`
        if matches!(self.cur.kind, TokKind::Plus | TokKind::Minus) {
            self.bump()?;
            self.expect(TokKind::Question)?;
        } else {
            let _ = self.eat(TokKind::Question)?;
        }
        if self.eat(TokKind::Colon)? {
            self.parse_type_inner(true)?;
        }
        Ok(true)
    }

    fn parse_type_member_collecting(
        &mut self,
        fields: Option<&mut Vec<TsFieldDef>>,
    ) -> Result<(), TsError> {
        // Call signature: `<T>(params): Ret` or `(params): Ret`
        if self.cur.kind == TokKind::Lt || self.cur.kind == TokKind::LParen {
            if self.cur.kind == TokKind::Lt {
                self.parse_type_params()?;
            }
            self.expect(TokKind::LParen)?;
            self.parse_type_param_list_items()?;
            self.expect(TokKind::RParen)?;
            if self.eat(TokKind::Colon)? {
                self.parse_return_type()?;
            }
            return Ok(());
        }

        // Construct signature: `[abstract] new <T>(params): Ret`
        if self.is_ident_text("abstract") {
            let cp = self.checkpoint();
            self.bump()?;
            if self.cur.kind == TokKind::New && !self.cur.line_before {
                self.bump()?;
                if self.cur.kind == TokKind::Lt {
                    self.parse_type_params()?;
                }
                self.expect(TokKind::LParen)?;
                self.parse_type_param_list_items()?;
                self.expect(TokKind::RParen)?;
                if self.eat(TokKind::Colon)? {
                    self.parse_return_type()?;
                }
                return Ok(());
            }
            self.restore(cp);
        }
        if self.cur.kind == TokKind::New {
            let cp = self.checkpoint();
            self.bump()?;
            if matches!(self.cur.kind, TokKind::Lt | TokKind::LParen) {
                if self.cur.kind == TokKind::Lt {
                    self.parse_type_params()?;
                }
                self.expect(TokKind::LParen)?;
                self.parse_type_param_list_items()?;
                self.expect(TokKind::RParen)?;
                if self.eat(TokKind::Colon)? {
                    self.parse_return_type()?;
                }
                return Ok(());
            }
            self.restore(cp);
        }

        // Optional `readonly` modifier (only if not property named `readonly`)
        if self.is_ident_text("readonly") {
            let cp = self.checkpoint();
            self.bump()?;
            if !matches!(
                self.cur.kind,
                TokKind::Colon
                    | TokKind::Question
                    | TokKind::LParen
                    | TokKind::Lt
                    | TokKind::Semi
                    | TokKind::Comma
                    | TokKind::RBrace
            ) {
                // Confirmed modifier
            } else {
                self.restore(cp);
            }
        }

        // Optional `get` / `set` accessor in interface/object type
        let mut is_accessor = false;
        if self.is_ident_text("get") || self.is_ident_text("set") {
            let cp = self.checkpoint();
            self.bump()?;
            if !matches!(
                self.cur.kind,
                TokKind::Colon
                    | TokKind::Question
                    | TokKind::LParen
                    | TokKind::Lt
                    | TokKind::Semi
                    | TokKind::Comma
                    | TokKind::RBrace
            ) {
                // Confirmed getter/setter modifier
                is_accessor = true;
            } else {
                self.restore(cp);
            }
        }

        // Index signature `[k: string]: V` OR computed property `[expr]: V`
        let mut field_name: Option<&'a str> = None;
        if self.cur.kind == TokKind::LBracket {
            self.bump()?;
            let mut depth = 1u32;
            while depth > 0 && self.cur.kind != TokKind::Eof {
                match self.cur.kind {
                    TokKind::LBracket => {
                        depth += 1;
                        self.bump()?;
                    }
                    TokKind::RBracket => {
                        depth -= 1;
                        self.bump()?;
                    }
                    _ => {
                        self.bump()?;
                    }
                }
            }
        } else if self.cur.kind == TokKind::Str {
            let tok = self.bump()?;
            let raw = tok.text(self.src());
            if raw.len() >= 2 {
                field_name = Some(&raw[1..raw.len() - 1]);
            }
        } else if self.cur.kind == TokKind::Number || is_type_ident_or_keyword(self.cur.kind) {
            let tok = self.bump()?;
            field_name = Some(tok.text(self.src()));
        } else {
            return Err(TsError::new(
                "KODRA_E2001",
                format!("Unexpected token '{}' in object type", self.cur_text()),
                self.cur.span,
            ));
        }

        let optional = self.eat(TokKind::Question)?;
        if self.cur.kind == TokKind::Lt {
            self.parse_type_params()?;
        }
        if self.cur.kind == TokKind::LParen {
            self.bump()?;
            self.parse_type_param_list_items()?;
            self.expect(TokKind::RParen)?;
            if self.eat(TokKind::Colon)? {
                self.parse_return_type()?;
            }
        } else if self.eat(TokKind::Colon)? {
            let ty_start = self.cur.span.start as usize;
            self.parse_type_inner(true)?;
            let ty_end = self.prev_end();
            if let (Some(out), Some(name)) = (fields, field_name) {
                if !is_accessor {
                    let ty = parse_type_ref(&self.src()[ty_start..ty_end]);
                    out.push(TsFieldDef {
                        name: name.to_owned(),
                        ty,
                        optional,
                    });
                }
            }
        } else if let (Some(out), Some(name)) = (fields, field_name) {
            if !is_accessor {
                out.push(TsFieldDef {
                    name: name.to_owned(),
                    ty: TsTypeRef::Unknown,
                    optional,
                });
            }
        }
        Ok(())
    }

    /// Parse function-type parameter list items inside `(...)`.
    fn parse_type_param_list_items(&mut self) -> Result<(), TsError> {
        while self.cur.kind != TokKind::RParen && self.cur.kind != TokKind::Eof {
            let _ = self.eat(TokKind::DotDotDot)?;
            // Parameter name or destructuring pattern (`{ a, b }: T`, `[x, y]: T`)
            match self.cur.kind {
                TokKind::LBrace => {
                    self.skip_balanced(TokKind::LBrace, TokKind::RBrace)?;
                }
                TokKind::LBracket => {
                    self.skip_balanced(TokKind::LBracket, TokKind::RBracket)?;
                }
                k if k == TokKind::This || is_type_ident_or_keyword(k) => {
                    self.bump()?;
                }
                _ => {
                    return Err(TsError::new(
                        "KODRA_E2001",
                        format!(
                            "Unexpected token '{}' in function type parameter list",
                            self.cur_text()
                        ),
                        self.cur.span,
                    ));
                }
            }
            let _ = self.eat(TokKind::Question)?;
            if self.eat(TokKind::Colon)? {
                self.parse_type_inner(true)?;
            }
            if !self.eat(TokKind::Comma)? {
                break;
            }
        }
        Ok(())
    }

    fn skip_balanced(&mut self, open: TokKind, close: TokKind) -> Result<(), TsError> {
        self.expect(open)?;
        let mut depth = 1u32;
        while depth > 0 && self.cur.kind != TokKind::Eof {
            if self.cur.kind == open {
                depth += 1;
            } else if self.cur.kind == close {
                depth -= 1;
            }
            self.bump()?;
        }
        if depth != 0 {
            return Err(TsError::new(
                "KODRA_E2001",
                "Unterminated delimiter in type",
                self.cur.span,
            ));
        }
        Ok(())
    }

    /// Parse generic type parameter declaration `<const in out T extends U = V, ...>`.
    /// Returns the ending byte offset (immediately after `>`).
    pub fn parse_type_params(&mut self) -> Result<usize, TsError> {
        self.enter_depth()?;
        let res = self.parse_type_params_inner();
        self.leave_depth();
        res
    }

    fn parse_type_params_inner(&mut self) -> Result<usize, TsError> {
        self.expect(TokKind::Lt)?;
        let mut count = 0usize;
        while self.cur.kind != TokKind::Gt && self.cur.kind != TokKind::Eof {
            // Optional TS 5.0 `const` and TS 4.7 `in` / `out` variance modifiers
            loop {
                if self.cur.kind == TokKind::Const {
                    let cp = self.checkpoint();
                    self.bump()?;
                    if self.cur.kind == TokKind::Ident
                        || self.cur.kind == TokKind::In
                        || self.is_ident_text("out")
                    {
                        continue;
                    }
                    self.restore(cp);
                    break;
                }
                if self.cur.kind == TokKind::In || self.is_ident_text("out") {
                    let cp = self.checkpoint();
                    self.bump()?;
                    if self.cur.kind == TokKind::Ident
                        || self.cur.kind == TokKind::Const
                        || self.cur.kind == TokKind::In
                        || self.is_ident_text("out")
                    {
                        continue;
                    }
                    self.restore(cp);
                    break;
                }
                break;
            }
            if !is_type_ident_or_keyword(self.cur.kind) {
                return Err(TsError::new(
                    "KODRA_E2001",
                    format!(
                        "Expected type parameter name, found '{}'",
                        self.cur_text()
                    ),
                    self.cur.span,
                ));
            }
            self.bump()?;
            count += 1;
            if self.eat(TokKind::Extends)? {
                self.parse_type_inner(true)?;
            }
            if self.eat(TokKind::Assign)? {
                self.parse_type_inner(true)?;
            }
            if !self.eat(TokKind::Comma)? {
                break;
            }
        }
        if count == 0 {
            return Err(TsError::new(
                "KODRA_E2001",
                "Type parameter list cannot be empty",
                self.cur.span,
            ));
        }
        self.expect(TokKind::Gt)?;
        Ok(self.prev_end())
    }

    /// Parse generic type argument list `<T, U, ...>` (at least 1 argument).
    /// Returns the ending byte offset (immediately after `>`).
    pub fn parse_type_args(&mut self) -> Result<usize, TsError> {
        self.enter_depth()?;
        let res = self.parse_type_args_inner();
        self.leave_depth();
        res
    }

    fn parse_type_args_inner(&mut self) -> Result<usize, TsError> {
        self.expect(TokKind::Lt)?;
        let mut count = 0usize;
        while self.cur.kind != TokKind::Gt && self.cur.kind != TokKind::Eof {
            self.parse_type_inner(true)?;
            count += 1;
            if !self.eat(TokKind::Comma)? {
                break;
            }
        }
        if count == 0 {
            return Err(TsError::new(
                "KODRA_E2001",
                "Type argument list cannot be empty",
                self.cur.span,
            ));
        }
        self.expect(TokKind::Gt)?;
        Ok(self.prev_end())
    }

    /// Parse an `interface` heritage & body starting right after the interface name.
    pub fn parse_interface_after_name(&mut self) -> Result<usize, TsError> {
        if self.cur.kind == TokKind::Lt {
            self.parse_type_params()?;
        }
        if self.eat(TokKind::Extends)? {
            loop {
                self.parse_entity_name()?;
                if self.cur.kind == TokKind::Lt {
                    self.parse_type_args()?;
                }
                if !self.eat(TokKind::Comma)? {
                    break;
                }
            }
        }
        self.parse_object_or_mapped_type()
    }

    /// Parse an `interface` heritage & body starting right after the interface name,
    /// returning `(end_offset, TsInterfaceDef)` in a single pass.
    pub fn parse_interface_after_name_with_def(
        &mut self,
        name: String,
    ) -> Result<(usize, TsInterfaceDef), TsError> {
        if self.cur.kind == TokKind::Lt {
            self.parse_type_params()?;
        }
        let mut extends = Vec::new();
        if self.eat(TokKind::Extends)? {
            loop {
                let ext_start = self.cur.span.start as usize;
                self.parse_entity_name()?;
                let ext_end = self.prev_end();
                let base = self.src()[ext_start..ext_end].trim();
                if !base.is_empty() {
                    extends.push(base.to_owned());
                }
                if self.cur.kind == TokKind::Lt {
                    self.parse_type_args()?;
                }
                if !self.eat(TokKind::Comma)? {
                    break;
                }
            }
        }
        let (end, maybe_fields) = self.parse_object_or_mapped_type_collecting(true)?;
        Ok((
            end,
            TsInterfaceDef {
                name,
                extends,
                fields: maybe_fields.unwrap_or_default(),
            },
        ))
    }
}

#[inline]
pub fn is_type_ident_or_keyword(k: TokKind) -> bool {
    matches!(
        k,
        TokKind::Ident
            | TokKind::Await
            | TokKind::Break
            | TokKind::Case
            | TokKind::Catch
            | TokKind::Class
            | TokKind::Const
            | TokKind::Continue
            | TokKind::Debugger
            | TokKind::Default
            | TokKind::Delete
            | TokKind::Do
            | TokKind::Else
            | TokKind::Enum
            | TokKind::Export
            | TokKind::Extends
            | TokKind::False
            | TokKind::Finally
            | TokKind::For
            | TokKind::Function
            | TokKind::If
            | TokKind::Import
            | TokKind::In
            | TokKind::Instanceof
            | TokKind::Let
            | TokKind::New
            | TokKind::Null
            | TokKind::Return
            | TokKind::Super
            | TokKind::Switch
            | TokKind::This
            | TokKind::Throw
            | TokKind::True
            | TokKind::Try
            | TokKind::Typeof
            | TokKind::Var
            | TokKind::Void
            | TokKind::While
            | TokKind::With
            | TokKind::Yield
    )
}

//! Recursive-descent JS/TS statement, declaration, class, module, and expression
//! walker that erases TypeScript types (preserving 1:1 byte offsets & ASI boundaries)
//! and cleanly lowers standard `enum`s and safe constructor parameter properties.

use crate::hints::{
    parse_type_ref, TsFieldDef, TsFnHint, TsInterfaceDef, TsParamDef, TsTypeRef, TsTypeTable,
};
use crate::lexer::{Lexer, TokKind, Token, TsError, TsSpan};
use crate::patch::{
    contains_line_terminator, extract_newlines, PatchBuilder, PatchMark, ReplacePiece,
    TsOffsetSegment,
};
use crate::types::{is_type_ident_or_keyword, TypeParser};
use std::collections::{HashMap, HashSet};

const MAX_NESTING_DEPTH: u16 = 256;
const SPECULATIVE_TYPE_BUDGET: u32 = 2_048;

pub struct StripResult {
    pub code: String,
    pub offset_segments: Vec<TsOffsetSegment>,
    pub has_ts_syntax: bool,
    pub type_table: TsTypeTable,
}

#[derive(Clone, Copy)]
struct Checkpoint {
    lexer_pos: usize,
    cur: Token,
    prev_end: u32,
    patch_mark: PatchMark,
    depth: u16,
    block_depth: u16,
    table_lens: (usize, usize, usize, usize),
}

#[derive(Debug, Clone)]
struct ParamProp {
    name: String,
    span: TsSpan,
}

#[derive(Clone, Copy, Default)]
struct RawParam {
    name_start: u32,
    name_end: u32,
    type_start: u32,
    type_end: u32,
    optional: bool,
    is_rest: bool,
    is_param_prop: bool,
    prop_span: TsSpan,
}

/// Zero-heap-allocation parameter accumulator for up to 16 parameters.
struct RawParamList {
    inline: [RawParam; 16],
    inline_len: u8,
    overflow: Vec<RawParam>,
    has_ts_annotation: bool,
    has_param_props: bool,
}

impl RawParamList {
    #[inline]
    fn new() -> Self {
        Self {
            inline: [RawParam::default(); 16],
            inline_len: 0,
            overflow: Vec::new(),
            has_ts_annotation: false,
            has_param_props: false,
        }
    }

    #[inline]
    fn push(&mut self, p: RawParam) {
        if (self.inline_len as usize) < self.inline.len() {
            self.inline[self.inline_len as usize] = p;
            self.inline_len += 1;
        } else {
            self.overflow.push(p);
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.inline_len as usize + self.overflow.len()
    }

    fn iter(&self) -> impl Iterator<Item = &RawParam> {
        self.inline[..self.inline_len as usize]
            .iter()
            .chain(self.overflow.iter())
    }

    fn to_ts_params(&self, src: &str) -> Vec<TsParamDef> {
        let mut out = Vec::with_capacity(self.len());
        for p in self.iter() {
            let name = if p.name_start < p.name_end {
                src[p.name_start as usize..p.name_end as usize].to_owned()
            } else {
                String::new()
            };
            let ty = if p.type_start < p.type_end {
                parse_type_ref(&src[p.type_start as usize..p.type_end as usize])
            } else {
                TsTypeRef::Unknown
            };
            out.push(TsParamDef {
                name,
                ty,
                optional: p.optional,
                is_rest: p.is_rest,
            });
        }
        out
    }

    fn to_param_props(&self, src: &str) -> Vec<ParamProp> {
        let mut props = Vec::new();
        for p in self.iter() {
            if p.is_param_prop {
                props.push(ParamProp {
                    name: src[p.name_start as usize..p.name_end as usize].to_owned(),
                    span: p.prop_span,
                });
            }
        }
        props
    }

    fn collect_param_prop_fields(&self, out: &mut RawClassFields) {
        for p in self.iter() {
            if p.is_param_prop {
                out.push(RawField {
                    name_start: p.name_start,
                    name_end: p.name_end,
                    type_start: p.type_start,
                    type_end: p.type_end,
                    optional: p.optional,
                    unquote: false,
                });
            }
        }
    }
}

#[derive(Clone, Copy, Default)]
struct RawField {
    name_start: u32,
    name_end: u32,
    type_start: u32,
    type_end: u32,
    optional: bool,
    unquote: bool,
}

/// Zero-heap-allocation class field accumulator for up to 24 fields.
struct RawClassFields {
    inline: [RawField; 24],
    inline_len: u8,
    overflow: Vec<RawField>,
    has_ts: bool,
}

impl RawClassFields {
    #[inline]
    fn new() -> Self {
        Self {
            inline: [RawField::default(); 24],
            inline_len: 0,
            overflow: Vec::new(),
            has_ts: false,
        }
    }

    #[inline]
    fn push(&mut self, f: RawField) {
        if (self.inline_len as usize) < self.inline.len() {
            self.inline[self.inline_len as usize] = f;
            self.inline_len += 1;
        } else {
            self.overflow.push(f);
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.inline_len as usize + self.overflow.len()
    }

    fn to_ts_fields(&self, src: &str) -> Vec<TsFieldDef> {
        let mut out = Vec::with_capacity(self.len());
        for f in self.inline[..self.inline_len as usize]
            .iter()
            .chain(self.overflow.iter())
        {
            let name = extract_key_name(src, f.name_start, f.name_end, f.unquote);
            let ty = if f.type_start < f.type_end {
                parse_type_ref(&src[f.type_start as usize..f.type_end as usize])
            } else {
                TsTypeRef::Unknown
            };
            out.push(TsFieldDef {
                name,
                ty,
                optional: f.optional,
            });
        }
        out
    }
}

pub struct Stripper<'a> {
    src: &'a str,
    lexer: Lexer<'a>,
    cur: Token,
    prev_end: u32,
    patches: PatchBuilder,
    depth: u16,
    block_depth: u16,
    enum_scopes: Vec<HashSet<String>>,
    type_table: TsTypeTable,
}

impl<'a> Stripper<'a> {
    pub fn run(src: &'a str) -> Result<StripResult, TsError> {
        let mut lexer = Lexer::new(src);
        let cur = lexer.next_token()?;
        let mut s = Self {
            src,
            lexer,
            cur,
            prev_end: 0,
            patches: PatchBuilder::new(),
            depth: 0,
            block_depth: 0,
            enum_scopes: Vec::new(),
            type_table: TsTypeTable::default(),
        };
        s.walk_program()?;
        let has_ts_syntax = s.patches.has_ts_syntax();
        let (code, offset_segments) = s.patches.apply(src);
        let mut type_table = s.type_table;
        type_table.finalize(&offset_segments, code.len() as u32);
        Ok(StripResult {
            code,
            offset_segments,
            has_ts_syntax,
            type_table,
        })
    }

    #[inline]
    fn cur_text(&self) -> &'a str {
        self.cur.text(self.src)
    }

    #[inline]
    fn is_ident(&self, text: &str) -> bool {
        self.cur.kind == TokKind::Ident && !self.cur.escaped && self.cur_text() == text
    }

    #[inline]
    fn checkpoint(&self) -> Checkpoint {
        Checkpoint {
            lexer_pos: self.lexer.pos(),
            cur: self.cur,
            prev_end: self.prev_end,
            patch_mark: self.patches.mark(),
            depth: self.depth,
            block_depth: self.block_depth,
            table_lens: self.type_table.checkpoint_lens(),
        }
    }

    #[inline]
    fn restore(&mut self, cp: Checkpoint) {
        self.lexer.set_pos(cp.lexer_pos);
        self.cur = cp.cur;
        self.prev_end = cp.prev_end;
        self.patches.rollback(cp.patch_mark);
        self.depth = cp.depth;
        self.block_depth = cp.block_depth;
        self.enum_scopes.truncate(cp.block_depth as usize);
        self.type_table.rollback_lens(cp.table_lens);
    }

    #[inline]
    fn resync_at(&mut self, byte_pos: usize) -> Result<(), TsError> {
        self.prev_end = byte_pos as u32;
        self.lexer.set_pos(byte_pos);
        self.cur = self.lexer.next_token()?;
        Ok(())
    }

    #[inline]
    fn bump(&mut self) -> Result<Token, TsError> {
        let prev = self.cur;
        self.prev_end = prev.span.end;
        self.cur = self.lexer.next_token()?;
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
                format!("Expected {:?}, found '{}'", kind, self.cur_text()),
                self.cur.span,
            ))
        }
    }

    fn enter_depth(&mut self) -> Result<(), TsError> {
        self.depth += 1;
        if self.depth > MAX_NESTING_DEPTH {
            return Err(TsError::new(
                "KODRA_E2001",
                "Maximum TypeScript nesting depth exceeded",
                self.cur.span,
            ));
        }
        Ok(())
    }

    #[inline]
    fn leave_depth(&mut self) {
        self.depth -= 1;
    }

    /// Consume a TypeScript type starting at current token and resync normal JS lexer.
    fn consume_type(&mut self) -> Result<usize, TsError> {
        let start = self.cur.span.start as usize;
        let mut tp = TypeParser::at(self.src, start)?;
        let end = tp.parse_type()?;
        self.resync_at(end)?;
        Ok(end)
    }

    /// Consume a TypeScript return type (supports type predicates `x is T`, `asserts x is T`).
    fn consume_return_type(&mut self) -> Result<usize, TsError> {
        let start = self.cur.span.start as usize;
        let mut tp = TypeParser::at(self.src, start)?;
        let end = tp.parse_return_type()?;
        self.resync_at(end)?;
        Ok(end)
    }

    /// Consume a TypeScript `<TypeParams>` list starting at current `<` token.
    fn consume_type_params(&mut self) -> Result<usize, TsError> {
        let start = self.cur.span.start as usize;
        let mut tp = TypeParser::at(self.src, start)?;
        let end = tp.parse_type_params()?;
        self.resync_at(end)?;
        Ok(end)
    }

    /// Consume a `type Alias = ...` right-hand side, extracting object-literal shapes into
    /// `interfaces` or simple non-generic aliases into `type_aliases` in the same single pass.
    fn consume_type_alias_rhs(
        &mut self,
        alias_name: &'a str,
        has_type_params: bool,
    ) -> Result<usize, TsError> {
        let rhs_start = self.cur.span.start as usize;
        let mut tp = TypeParser::at(self.src, rhs_start)?;
        let (end, maybe_fields) = tp.parse_type_alias_rhs()?;
        self.resync_at(end)?;
        if let Some(fields) = maybe_fields {
            self.type_table.interfaces.push(TsInterfaceDef {
                name: alias_name.to_owned(),
                extends: Vec::new(),
                fields,
            });
        } else if !has_type_params {
            let ty = parse_type_ref(&self.src[rhs_start..end]);
            self.type_table.type_aliases.push((alias_name.to_owned(), ty));
        }
        Ok(end)
    }

    /// Consume a TypeScript `<TypeArgs>` list starting at current `<` token.
    fn consume_type_args(&mut self) -> Result<usize, TsError> {
        let start = self.cur.span.start as usize;
        let mut tp = TypeParser::at(self.src, start)?;
        let end = tp.parse_type_args()?;
        self.resync_at(end)?;
        Ok(end)
    }

    fn eat_optional_semi(&mut self) -> Result<(), TsError> {
        let _ = self.eat(TokKind::Semi)?;
        Ok(())
    }

    // ==================== Program & Statements ====================

    fn walk_program(&mut self) -> Result<(), TsError> {
        while self.cur.kind != TokKind::Eof {
            self.walk_stmt()?;
        }
        Ok(())
    }

    fn walk_block(&mut self) -> Result<(), TsError> {
        self.enter_depth()?;
        self.block_depth += 1;
        self.enum_scopes.push(HashSet::new());
        self.expect(TokKind::LBrace)?;
        while self.cur.kind != TokKind::RBrace && self.cur.kind != TokKind::Eof {
            self.walk_stmt()?;
        }
        let _ = self.eat(TokKind::RBrace)?;
        self.enum_scopes.pop();
        self.block_depth -= 1;
        self.leave_depth();
        Ok(())
    }

    fn walk_stmt(&mut self) -> Result<(), TsError> {
        self.enter_depth()?;
        let res = self.walk_stmt_inner();
        self.leave_depth();
        res
    }

    fn walk_stmt_inner(&mut self) -> Result<(), TsError> {
        match self.cur.kind {
            TokKind::Semi => {
                self.bump()?;
                Ok(())
            }
            TokKind::At => Err(TsError::new(
                "KODRA_E2002",
                "Decorators (@...) are not yet supported in kodra-ts",
                self.cur.span,
            )
            .with_hint("Apply class/method wrappers explicitly as higher-order functions.")),
            TokKind::LBrace => self.walk_block(),
            TokKind::Import => self.walk_import(),
            TokKind::Export => self.walk_export(),
            TokKind::Enum => self.walk_enum(false, self.cur.span.start as usize),
            TokKind::Const => {
                // Check `const enum Foo { ... }`
                let const_start = self.cur.span.start as usize;
                let cp = self.checkpoint();
                self.bump()?;
                if self.cur.kind == TokKind::Enum && !self.cur.line_before {
                    return self.walk_enum(false, const_start);
                }
                self.restore(cp);
                self.walk_var_decl(true)
            }
            TokKind::Let | TokKind::Var => self.walk_var_decl(true),
            TokKind::Function => self.walk_function_decl(None, self.cur.span.start as usize),
            TokKind::Class => self.walk_class(false, false),
            TokKind::If => {
                self.bump()?;
                self.walk_paren_expr()?;
                self.walk_stmt()?;
                if self.eat(TokKind::Else)? {
                    self.walk_stmt()?;
                }
                Ok(())
            }
            TokKind::While => {
                self.bump()?;
                self.walk_paren_expr()?;
                self.walk_stmt()
            }
            TokKind::Do => {
                self.bump()?;
                self.walk_stmt()?;
                if self.eat(TokKind::While)? {
                    self.walk_paren_expr()?;
                }
                self.eat_optional_semi()
            }
            TokKind::For => self.walk_for_stmt(),
            TokKind::Switch => {
                self.bump()?;
                self.walk_paren_expr()?;
                self.expect(TokKind::LBrace)?;
                while self.cur.kind != TokKind::RBrace && self.cur.kind != TokKind::Eof {
                    if self.eat(TokKind::Case)? {
                        self.walk_expr(true)?;
                        let _ = self.eat(TokKind::Colon)?;
                    } else if self.eat(TokKind::Default)? {
                        let _ = self.eat(TokKind::Colon)?;
                    } else {
                        self.walk_stmt()?;
                    }
                }
                let _ = self.eat(TokKind::RBrace)?;
                Ok(())
            }
            TokKind::Try => {
                self.bump()?;
                self.walk_block()?;
                if self.eat(TokKind::Catch)? {
                    if self.eat(TokKind::LParen)? {
                        self.walk_binding_pattern()?;
                        // TS 4.0+ `catch (e: unknown)` / `catch (e: any)`
                        if self.cur.kind == TokKind::Colon {
                            let colon_start = self.cur.span.start as usize;
                            self.bump()?;
                            let end = self.consume_type()?;
                            self.patches.blank(colon_start, end);
                        }
                        let _ = self.eat(TokKind::RParen)?;
                    }
                    self.walk_block()?;
                }
                if self.eat(TokKind::Finally)? {
                    self.walk_block()?;
                }
                Ok(())
            }
            TokKind::Return | TokKind::Throw => {
                self.bump()?;
                if !self.cur.line_before
                    && !matches!(self.cur.kind, TokKind::Semi | TokKind::RBrace | TokKind::Eof)
                {
                    self.walk_expr(true)?;
                }
                self.eat_optional_semi()
            }
            TokKind::Break | TokKind::Continue => {
                self.bump()?;
                if !self.cur.line_before && self.cur.kind == TokKind::Ident {
                    self.bump()?;
                }
                self.eat_optional_semi()
            }
            TokKind::Debugger => {
                self.bump()?;
                self.eat_optional_semi()
            }
            TokKind::With => {
                self.bump()?;
                self.walk_paren_expr()?;
                self.walk_stmt()
            }
            TokKind::Ident => self.walk_ident_led_stmt(),
            _ => {
                self.walk_expr(true)?;
                self.eat_optional_semi()
            }
        }
    }

    fn walk_ident_led_stmt(&mut self) -> Result<(), TsError> {
        let start = self.cur.span.start as usize;

        // `interface Foo ... { ... }`
        if self.is_ident("interface") {
            let cp = self.checkpoint();
            self.bump()?;
            if !self.cur.line_before && is_type_ident_or_keyword(self.cur.kind) {
                let name_tok = self.bump()?;
                if matches!(self.cur.kind, TokKind::Lt | TokKind::Extends | TokKind::LBrace) {
                    let tp_start = self.cur.span.start as usize;
                    let mut tp = TypeParser::at(self.src, tp_start)?;
                    let (end, def) =
                        tp.parse_interface_after_name_with_def(name_tok.text(self.src).to_owned())?;
                    self.resync_at(end)?;
                    self.type_table.interfaces.push(def);
                    self.patches.blank_stmt(start, end);
                    return Ok(());
                }
            }
            self.restore(cp);
        }

        // `type Foo<T> = ...;`
        if self.is_ident("type") {
            let cp = self.checkpoint();
            self.bump()?;
            if !self.cur.line_before && is_type_ident_or_keyword(self.cur.kind) {
                let name_tok = self.bump()?;
                if matches!(self.cur.kind, TokKind::Lt | TokKind::Assign) {
                    let has_type_params = if self.cur.kind == TokKind::Lt {
                        self.consume_type_params()?;
                        true
                    } else {
                        false
                    };
                    if self.eat(TokKind::Assign)? {
                        let _ = self
                            .consume_type_alias_rhs(name_tok.text(self.src), has_type_params)?;
                        self.eat_optional_semi()?;
                        self.patches.blank_stmt(start, self.prev_end as usize);
                        return Ok(());
                    }
                }
            }
            self.restore(cp);
        }

        // `declare ...` (ambient declaration -> erase completely with ASI `;` barrier)
        if self.is_ident("declare") {
            let cp = self.checkpoint();
            self.bump()?;
            if !self.cur.line_before && self.is_declare_target() {
                let end = self.skip_ambient_declaration()?;
                self.patches.blank_stmt(start, end);
                return Ok(());
            }
            self.restore(cp);
        }

        // `abstract class ...`
        if self.is_ident("abstract") {
            let cp = self.checkpoint();
            let abs_span = self.cur.span;
            self.bump()?;
            if !self.cur.line_before && self.cur.kind == TokKind::Class {
                self.patches
                    .blank(abs_span.start as usize, abs_span.end as usize);
                return self.walk_class(false, true);
            }
            self.restore(cp);
        }

        // `async function ...`
        if self.is_ident("async") {
            let cp = self.checkpoint();
            let async_start = self.cur.span.start;
            self.bump()?;
            if !self.cur.line_before && self.cur.kind == TokKind::Function {
                return self.walk_function_decl(Some(async_start), start);
            }
            self.restore(cp);
        }

        // Non-ambient `namespace Foo { ... }` / `module Foo { ... }` -> explicit unsupported diagnostic
        if self.is_ident("namespace") || self.is_ident("module") {
            let kw_span = self.cur.span;
            let cp = self.checkpoint();
            self.bump()?;
            if !self.cur.line_before
                && (self.cur.kind == TokKind::Ident || self.cur.kind == TokKind::Str)
            {
                let name_tok = self.bump()?;
                if self.cur.kind == TokKind::LBrace || self.cur.kind == TokKind::Dot {
                    return Err(TsError::new(
                        "KODRA_E2002",
                        "Runtime TypeScript `namespace` / `module` declarations are not supported",
                        kw_span.merge(name_tok.span),
                    )
                    .with_hint("Use standard ES module `export` statements or plain objects instead."));
                }
            }
            self.restore(cp);
        }

        // Labeled statement `label: stmt`
        {
            let cp = self.checkpoint();
            self.bump()?;
            if self.eat(TokKind::Colon)? {
                return self.walk_stmt();
            }
            self.restore(cp);
        }

        // Fallback: expression statement
        self.walk_expr(true)?;
        self.eat_optional_semi()
    }

    fn is_declare_target(&self) -> bool {
        matches!(
            self.cur.kind,
            TokKind::Const
                | TokKind::Let
                | TokKind::Var
                | TokKind::Function
                | TokKind::Class
                | TokKind::Enum
        ) || self.is_ident("abstract")
            || self.is_ident("namespace")
            || self.is_ident("module")
            || self.is_ident("global")
            || self.is_ident("type")
            || self.is_ident("interface")
            || self.is_ident("async")
    }

    /// Skip the body of an ambient `declare ...` statement, returning the ending byte offset.
    fn skip_ambient_declaration(&mut self) -> Result<usize, TsError> {
        if self.is_ident("global") {
            self.bump()?;
            self.skip_balanced_braces()?;
            return Ok(self.prev_end as usize);
        }
        if self.is_ident("namespace") || self.is_ident("module") {
            self.bump()?;
            // Name or string module specifier `declare module "foo" { ... }` or `declare module "foo";`
            while matches!(self.cur.kind, TokKind::Ident | TokKind::Str | TokKind::Dot) {
                self.bump()?;
            }
            if self.cur.kind == TokKind::LBrace {
                self.skip_balanced_braces()?;
            } else {
                self.eat_optional_semi()?;
            }
            return Ok(self.prev_end as usize);
        }
        if self.is_ident("interface") {
            self.bump()?;
            let iface_name = if is_type_ident_or_keyword(self.cur.kind) {
                Some(self.bump()?.text(self.src).to_owned())
            } else {
                None
            };
            let tp_start = self.cur.span.start as usize;
            let mut tp = TypeParser::at(self.src, tp_start)?;
            let end = if let Some(name) = iface_name {
                let (end, def) = tp.parse_interface_after_name_with_def(name)?;
                self.type_table.interfaces.push(def);
                end
            } else {
                tp.parse_interface_after_name()?
            };
            self.resync_at(end)?;
            return Ok(end);
        }
        if self.is_ident("type") {
            self.bump()?;
            let alias_name = if is_type_ident_or_keyword(self.cur.kind) {
                Some(self.bump()?.text(self.src))
            } else {
                None
            };
            let has_type_params = if self.cur.kind == TokKind::Lt {
                self.consume_type_params()?;
                true
            } else {
                false
            };
            if self.eat(TokKind::Assign)? {
                if let Some(name) = alias_name {
                    let _ = self.consume_type_alias_rhs(name, has_type_params)?;
                } else {
                    let _ = self.consume_type()?;
                }
            }
            self.eat_optional_semi()?;
            return Ok(self.prev_end as usize);
        }
        if self.is_ident("abstract") {
            self.bump()?;
        }
        if self.is_ident("async") {
            self.bump()?;
        }
        match self.cur.kind {
            TokKind::Class => {
                self.bump()?;
                while self.cur.kind != TokKind::LBrace && self.cur.kind != TokKind::Eof {
                    self.bump()?;
                }
                if self.cur.kind == TokKind::LBrace {
                    self.skip_balanced_braces()?;
                }
                Ok(self.prev_end as usize)
            }
            TokKind::Enum => {
                self.bump()?;
                if is_type_ident_or_keyword(self.cur.kind) {
                    self.bump()?;
                }
                if self.cur.kind == TokKind::LBrace {
                    self.skip_balanced_braces()?;
                }
                Ok(self.prev_end as usize)
            }
            TokKind::Const => {
                self.bump()?;
                if self.cur.kind == TokKind::Enum && !self.cur.line_before {
                    self.bump()?;
                    if is_type_ident_or_keyword(self.cur.kind) {
                        self.bump()?;
                    }
                    if self.cur.kind == TokKind::LBrace {
                        self.skip_balanced_braces()?;
                    }
                    return Ok(self.prev_end as usize);
                }
                self.skip_ambient_var_list()?;
                Ok(self.prev_end as usize)
            }
            TokKind::Let | TokKind::Var => {
                self.bump()?;
                self.skip_ambient_var_list()?;
                Ok(self.prev_end as usize)
            }
            TokKind::Function => {
                self.bump()?;
                let _ = self.eat(TokKind::Star)?;
                if is_type_ident_or_keyword(self.cur.kind) {
                    self.bump()?;
                }
                if self.cur.kind == TokKind::Lt {
                    self.consume_type_params()?;
                }
                if self.cur.kind == TokKind::LParen {
                    self.skip_balanced_parens()?;
                }
                if self.eat(TokKind::Colon)? {
                    let _ = self.consume_return_type()?;
                }
                self.eat_optional_semi()?;
                Ok(self.prev_end as usize)
            }
            _ => {
                self.eat_optional_semi()?;
                Ok(self.prev_end as usize)
            }
        }
    }

    fn skip_ambient_var_list(&mut self) -> Result<(), TsError> {
        loop {
            self.walk_binding_pattern()?;
            if self.eat(TokKind::Colon)? {
                let _ = self.consume_type()?;
            }
            if self.eat(TokKind::Assign)? {
                self.walk_assign_expr(true)?;
            }
            if !self.eat(TokKind::Comma)? {
                break;
            }
        }
        self.eat_optional_semi()
    }

    fn skip_balanced_braces(&mut self) -> Result<(), TsError> {
        self.expect(TokKind::LBrace)?;
        let mut depth = 1u32;
        while depth > 0 && self.cur.kind != TokKind::Eof {
            match self.cur.kind {
                TokKind::LBrace => {
                    depth += 1;
                    self.bump()?;
                }
                TokKind::RBrace => {
                    depth -= 1;
                    self.bump()?;
                }
                TokKind::TemplateHead => {
                    self.skip_template_balanced()?;
                }
                _ => {
                    self.bump()?;
                }
            }
        }
        Ok(())
    }

    fn skip_balanced_parens(&mut self) -> Result<(), TsError> {
        self.expect(TokKind::LParen)?;
        let mut depth = 1u32;
        while depth > 0 && self.cur.kind != TokKind::Eof {
            match self.cur.kind {
                TokKind::LParen => {
                    depth += 1;
                    self.bump()?;
                }
                TokKind::RParen => {
                    depth -= 1;
                    self.bump()?;
                }
                TokKind::TemplateHead => {
                    self.skip_template_balanced()?;
                }
                _ => {
                    self.bump()?;
                }
            }
        }
        Ok(())
    }

    fn skip_template_balanced(&mut self) -> Result<(), TsError> {
        self.bump()?; // TemplateHead
        loop {
            let mut brace_depth = 0u32;
            while self.cur.kind != TokKind::Eof {
                match self.cur.kind {
                    TokKind::LBrace => {
                        brace_depth += 1;
                        self.bump()?;
                    }
                    TokKind::RBrace => {
                        if brace_depth == 0 {
                            break;
                        }
                        brace_depth -= 1;
                        self.bump()?;
                    }
                    TokKind::TemplateHead => {
                        self.skip_template_balanced()?;
                    }
                    _ => {
                        self.bump()?;
                    }
                }
            }
            if self.cur.kind != TokKind::RBrace {
                return Ok(());
            }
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
                _ => return Ok(()),
            }
        }
    }

    // ==================== Imports & Exports ====================

    fn walk_import(&mut self) -> Result<(), TsError> {
        let imp_start = self.cur.span.start as usize;
        let cp_start = self.checkpoint();
        self.bump()?; // `import`

        // Dynamic `import(...)` or `import.meta` -> expression statement!
        if matches!(self.cur.kind, TokKind::LParen | TokKind::Dot) {
            self.restore(cp_start);
            self.walk_expr(true)?;
            return self.eat_optional_semi();
        }

        // Side-effect import: `import "mod" [with {...}];`
        if self.cur.kind == TokKind::Str {
            self.bump()?;
            self.skip_import_attributes()?;
            return self.eat_optional_semi();
        }

        // `import type ...` — careful: `import type from "mod"` / `import type, { A } from "mod"`
        // imports a default binding literally named `type`!
        if self.is_ident("type") {
            let cp = self.checkpoint();
            self.bump()?;
            let is_type_only = match self.cur.kind {
                TokKind::LBrace | TokKind::Star => true,
                TokKind::Ident if !self.is_ident("from") => true,
                _ => false,
            };
            if is_type_only {
                // Check for `import type X = ...`
                if self.cur.kind == TokKind::Ident {
                    self.bump()?;
                    if self.cur.kind == TokKind::Assign {
                        while !matches!(self.cur.kind, TokKind::Semi | TokKind::Eof)
                            && !self.cur.line_before
                        {
                            self.bump()?;
                        }
                        self.eat_optional_semi()?;
                        self.patches.blank_stmt(imp_start, self.prev_end as usize);
                        return Ok(());
                    }
                }
                // Consume remainder of `import type ... from "mod" [with {...}];`
                while self.cur.kind != TokKind::Eof {
                    if self.is_ident("from") {
                        self.bump()?;
                        let _ = self.eat(TokKind::Str)?;
                        self.skip_import_attributes()?;
                        break;
                    }
                    if self.cur.kind == TokKind::Semi {
                        break;
                    }
                    self.bump()?;
                }
                self.eat_optional_semi()?;
                self.patches.blank_stmt(imp_start, self.prev_end as usize);
                return Ok(());
            }
            self.restore(cp);
        }

        // `import Foo = require("...")` / `import Foo = A.B` -> explicit error
        if self.cur.kind == TokKind::Ident {
            let cp = self.checkpoint();
            let id_tok = self.bump()?;
            if self.cur.kind == TokKind::Assign {
                return Err(TsError::new(
                    "KODRA_E2002",
                    "TypeScript `import =` syntax is not supported",
                    TsSpan::new(imp_start as u32, id_tok.span.end),
                )
                .with_hint("Use standard ES module `import ... from \"...\"` syntax instead."));
            }
            self.restore(cp);
        }

        // Standard import clause: default, `* as ns`, `{ ... }`
        if self.cur.kind == TokKind::LBrace {
            self.walk_named_specifier_list(true)?;
        } else if self.cur.kind == TokKind::Star {
            self.bump()?;
            if self.is_ident("as") {
                self.bump()?;
                let _ = self.bump()?;
            }
        } else {
            // Default import
            let _ = self.bump()?;
            if self.eat(TokKind::Comma)? {
                if self.cur.kind == TokKind::LBrace {
                    self.walk_named_specifier_list(true)?;
                } else if self.cur.kind == TokKind::Star {
                    self.bump()?;
                    if self.is_ident("as") {
                        self.bump()?;
                        let _ = self.bump()?;
                    }
                }
            }
        }

        if self.is_ident("from") {
            self.bump()?;
            let _ = self.eat(TokKind::Str)?;
            self.skip_import_attributes()?;
        }
        self.eat_optional_semi()
    }

    /// Walk `{ spec1, type spec2, type as renamed, ... }` in `import` or `export`.
    /// Properly blanks type-only specifiers AND adjacent commas so remaining JS is valid
    /// (including leaving `{ }` when all specifiers are type-only, per `verbatimModuleSyntax`).
    fn walk_named_specifier_list(&mut self, _is_import: bool) -> Result<(), TsError> {
        self.expect(TokKind::LBrace)?;
        #[derive(Clone, Copy)]
        struct SpecSpan {
            start: usize,
            end: usize,
            comma_after: Option<(usize, usize)>,
            is_type: bool,
        }
        let mut specs: Vec<SpecSpan> = Vec::new();
        while self.cur.kind != TokKind::RBrace && self.cur.kind != TokKind::Eof {
            let item_start = self.cur.span.start as usize;
            let mut is_type = false;

            // Detect `type Foo`, `type Foo as Bar`, `type "str" as Bar`, `type type as Bar`
            // vs `type` (alone) or `type as Bar` (value named `type`!)
            if self.is_ident("type") {
                let cp = self.checkpoint();
                self.bump()?;
                let next_is_spec_name = matches!(self.cur.kind, TokKind::Str)
                    || (is_type_ident_or_keyword(self.cur.kind) && !self.is_ident("as"));
                let next_is_as_followed_by_as = if self.is_ident("as") {
                    let cp2 = self.checkpoint();
                    self.bump()?;
                    let is_as2 = self.is_ident("as");
                    self.restore(cp2);
                    is_as2
                } else {
                    false
                };
                if next_is_spec_name || next_is_as_followed_by_as {
                    is_type = true;
                } else {
                    self.restore(cp);
                }
            }

            // Consume exported/imported name
            if matches!(self.cur.kind, TokKind::Str) || is_type_ident_or_keyword(self.cur.kind) {
                self.bump()?;
            } else {
                break;
            }
            // Optional `as localName`
            if self.is_ident("as") {
                self.bump()?;
                if matches!(self.cur.kind, TokKind::Str)
                    || is_type_ident_or_keyword(self.cur.kind)
                {
                    self.bump()?;
                }
            }
            let item_end = self.prev_end as usize;
            let comma_after = if self.cur.kind == TokKind::Comma {
                let c = self.bump()?;
                Some((c.span.start as usize, c.span.end as usize))
            } else {
                None
            };
            specs.push(SpecSpan {
                start: item_start,
                end: item_end,
                comma_after,
                is_type,
            });
            if comma_after.is_none() {
                break;
            }
        }
        let _ = self.eat(TokKind::RBrace)?;

        // Blank type-only specifiers and carefully blank commas:
        // - Every type-only specifier is blanked (including its trailing comma if present).
        // - If the LAST kept value specifier had a comma followed ONLY by type-only specifiers
        //   (which got blanked), leaving a trailing comma in ES2015 `{ a, }` is legal JS!
        //   Wait: if a type-only specifier has NO comma after it, blank the comma of the preceding
        //   kept specifier? No, `{ a, }` IS valid ES2015+ JS and `kodra-parser` accepts trailing commas!
        //   The only illegal thing is a LEADING comma `{ , b }` or DOUBLE comma `{ a, , b }`,
        //   both of which are prevented because every type-only specifier blanks its own `comma_after`!
        for sp in specs {
            if sp.is_type {
                let end = sp.comma_after.map(|(_, ce)| ce).unwrap_or(sp.end);
                self.patches.blank(sp.start, end);
            }
        }
        Ok(())
    }

    fn skip_import_attributes(&mut self) -> Result<(), TsError> {
        if self.cur.kind == TokKind::With || self.is_ident("assert") {
            self.bump()?;
            if self.cur.kind == TokKind::LBrace {
                self.skip_balanced_braces()?;
            }
        }
        Ok(())
    }

    fn walk_export(&mut self) -> Result<(), TsError> {
        let exp_start = self.cur.span.start as usize;
        self.bump()?; // `export`

        // `export = expr;` -> explicit unsupported diagnostic
        if self.cur.kind == TokKind::Assign {
            return Err(TsError::new(
                "KODRA_E2002",
                "TypeScript `export =` syntax is not supported",
                TsSpan::new(exp_start as u32, self.cur.span.end),
            )
            .with_hint("Use standard ES module `export default ...` or named `export` instead."));
        }

        // `export as namespace Foo;` -> type-only declaration, erase completely
        if self.is_ident("as") {
            let cp = self.checkpoint();
            self.bump()?;
            if self.is_ident("namespace") {
                self.bump()?;
                if is_type_ident_or_keyword(self.cur.kind) {
                    self.bump()?;
                }
                self.eat_optional_semi()?;
                self.patches.blank_stmt(exp_start, self.prev_end as usize);
                return Ok(());
            }
            self.restore(cp);
        }

        // `export type ...`
        if self.is_ident("type") {
            let cp = self.checkpoint();
            self.bump()?;
            // `export type { ... } [from "..."]`
            if self.cur.kind == TokKind::LBrace {
                self.skip_balanced_braces()?;
                if self.is_ident("from") {
                    self.bump()?;
                    let _ = self.eat(TokKind::Str)?;
                    self.skip_import_attributes()?;
                }
                self.eat_optional_semi()?;
                self.patches.blank_stmt(exp_start, self.prev_end as usize);
                return Ok(());
            }
            // `export type * [as Ns] from "..."`
            if self.cur.kind == TokKind::Star {
                self.bump()?;
                if self.is_ident("as") {
                    self.bump()?;
                    let _ = self.bump()?;
                }
                if self.is_ident("from") {
                    self.bump()?;
                    let _ = self.eat(TokKind::Str)?;
                    self.skip_import_attributes()?;
                }
                self.eat_optional_semi()?;
                self.patches.blank_stmt(exp_start, self.prev_end as usize);
                return Ok(());
            }
            // `export type Foo<T> = ...;`
            if !self.cur.line_before && is_type_ident_or_keyword(self.cur.kind) {
                let name_tok = self.bump()?;
                let has_type_params = if self.cur.kind == TokKind::Lt {
                    self.consume_type_params()?;
                    true
                } else {
                    false
                };
                if self.eat(TokKind::Assign)? {
                    let _ =
                        self.consume_type_alias_rhs(name_tok.text(self.src), has_type_params)?;
                    self.eat_optional_semi()?;
                    self.patches.blank_stmt(exp_start, self.prev_end as usize);
                    return Ok(());
                }
            }
            self.restore(cp);
        }

        // `export interface Foo ...`
        if self.is_ident("interface") {
            let cp = self.checkpoint();
            self.bump()?;
            if !self.cur.line_before && is_type_ident_or_keyword(self.cur.kind) {
                let name_tok = self.bump()?;
                if matches!(self.cur.kind, TokKind::Lt | TokKind::Extends | TokKind::LBrace) {
                    let tp_start = self.cur.span.start as usize;
                    let mut tp = TypeParser::at(self.src, tp_start)?;
                    let (end, def) =
                        tp.parse_interface_after_name_with_def(name_tok.text(self.src).to_owned())?;
                    self.resync_at(end)?;
                    self.type_table.interfaces.push(def);
                    self.patches.blank_stmt(exp_start, end);
                    return Ok(());
                }
            }
            self.restore(cp);
        }

        // `export declare ...`
        if self.is_ident("declare") {
            let cp = self.checkpoint();
            self.bump()?;
            if !self.cur.line_before && self.is_declare_target() {
                let end = self.skip_ambient_declaration()?;
                self.patches.blank_stmt(exp_start, end);
                return Ok(());
            }
            self.restore(cp);
        }

        // `export abstract class ...`
        if self.is_ident("abstract") {
            let cp = self.checkpoint();
            let abs_span = self.cur.span;
            self.bump()?;
            if !self.cur.line_before && self.cur.kind == TokKind::Class {
                self.patches
                    .blank(abs_span.start as usize, abs_span.end as usize);
                return self.walk_class(false, true);
            }
            self.restore(cp);
        }

        // `export default ...`
        if self.eat(TokKind::Default)? {
            // `export default interface Foo { ... }` -> erase entire statement
            if self.is_ident("interface") {
                let cp = self.checkpoint();
                self.bump()?;
                if !self.cur.line_before && is_type_ident_or_keyword(self.cur.kind) {
                    let name_tok = self.bump()?;
                    if matches!(self.cur.kind, TokKind::Lt | TokKind::Extends | TokKind::LBrace) {
                        let tp_start = self.cur.span.start as usize;
                        let mut tp = TypeParser::at(self.src, tp_start)?;
                        let (end, def) = tp.parse_interface_after_name_with_def(
                            name_tok.text(self.src).to_owned(),
                        )?;
                        self.resync_at(end)?;
                        self.type_table.interfaces.push(def);
                        self.patches.blank_stmt(exp_start, end);
                        return Ok(());
                    }
                }
                self.restore(cp);
            }
            // `export default abstract class ...`
            if self.is_ident("abstract") {
                let cp = self.checkpoint();
                let abs_span = self.cur.span;
                self.bump()?;
                if !self.cur.line_before && self.cur.kind == TokKind::Class {
                    self.patches
                        .blank(abs_span.start as usize, abs_span.end as usize);
                    return self.walk_class(false, true);
                }
                self.restore(cp);
            }
            if self.cur.kind == TokKind::Function {
                return self.walk_function_decl(None, exp_start);
            }
            if self.is_ident("async") {
                let cp = self.checkpoint();
                let async_start = self.cur.span.start;
                self.bump()?;
                if !self.cur.line_before && self.cur.kind == TokKind::Function {
                    return self.walk_function_decl(Some(async_start), exp_start);
                }
                self.restore(cp);
            }
            if self.cur.kind == TokKind::Class {
                return self.walk_class(false, false);
            }
            self.walk_assign_expr(true)?;
            return self.eat_optional_semi();
        }

        // `export * [as ns] from "..."`
        if self.eat(TokKind::Star)? {
            if self.is_ident("as") {
                self.bump()?;
                let _ = self.bump()?;
            }
            if self.is_ident("from") {
                self.bump()?;
                let _ = self.eat(TokKind::Str)?;
                self.skip_import_attributes()?;
            }
            return self.eat_optional_semi();
        }

        // `export { type A, B } [from "..."]`
        if self.cur.kind == TokKind::LBrace {
            self.walk_named_specifier_list(false)?;
            if self.is_ident("from") {
                self.bump()?;
                let _ = self.eat(TokKind::Str)?;
                self.skip_import_attributes()?;
            }
            return self.eat_optional_semi();
        }

        // `export enum ...` / `export const enum ...`
        if self.cur.kind == TokKind::Enum {
            return self.walk_enum(true, exp_start);
        }
        if self.cur.kind == TokKind::Const {
            let cp = self.checkpoint();
            self.bump()?;
            if self.cur.kind == TokKind::Enum && !self.cur.line_before {
                return self.walk_enum(true, exp_start);
            }
            self.restore(cp);
        }

        // `export function ...` / `export async function ...` (handles overload erasure!)
        if self.cur.kind == TokKind::Function {
            return self.walk_function_decl(None, exp_start);
        }
        if self.is_ident("async") {
            let cp = self.checkpoint();
            let async_start = self.cur.span.start;
            self.bump()?;
            if !self.cur.line_before && self.cur.kind == TokKind::Function {
                return self.walk_function_decl(Some(async_start), exp_start);
            }
            self.restore(cp);
        }

        // `export const/let/var/class ...`
        self.walk_stmt()
    }

    // ==================== Enum Lowering ====================

    fn walk_enum(&mut self, is_export: bool, decl_start: usize) -> Result<(), TsError> {
        let enum_kw = self.expect(TokKind::Enum)?;
        let name_tok = self.bump()?;
        if name_tok.kind != TokKind::Ident {
            return Err(TsError::new(
                "KODRA_E2001",
                format!("Expected enum name, found '{}'", name_tok.text(self.src)),
                name_tok.span,
            ));
        }
        let enum_name = name_tok.text(self.src).to_owned();
        let lbrace = self.expect(TokKind::LBrace)?;

        struct EnumMember {
            key_raw: String,
            span: TsSpan,
            gap_before: String, // Exact newlines from previous anchor to this member
            init: Option<EnumInit>,
        }
        enum EnumInit {
            ConstNum(f64),
            Expr {
                pieces: Vec<ReplacePiece>,
                is_string_lit: bool,
            },
        }

        let mut members: Vec<EnumMember> = Vec::new();
        let mut const_env: HashMap<String, EnumConstVal> = HashMap::new();
        let mut prev_ident_members: HashSet<String> = HashSet::new();
        let mut next_auto: Option<f64> = Some(0.0);
        let mut last_cursor = lbrace.span.end as usize;

        while self.cur.kind != TokKind::RBrace && self.cur.kind != TokKind::Eof {
            let member_tok = self.cur;
            let member_start = member_tok.span.start as usize;
            let gap_before = extract_newlines(&self.src[last_cursor..member_start]);

            let (key_raw, ident_name) = match member_tok.kind {
                TokKind::Str => {
                    let raw = member_tok.text(self.src);
                    let unquoted = &raw[1..raw.len().saturating_sub(1)];
                    self.bump()?;
                    (unquoted.to_owned(), None)
                }
                k if is_type_ident_or_keyword(k) => {
                    let name = member_tok.text(self.src).to_owned();
                    self.bump()?;
                    (name.clone(), Some(name))
                }
                _ => {
                    return Err(TsError::new(
                        "KODRA_E2001",
                        format!(
                            "Expected enum member name, found '{}'",
                            member_tok.text(self.src)
                        ),
                        member_tok.span,
                    ));
                }
            };

            let init = if self.eat(TokKind::Assign)? {
                let expr_start = self.cur.span.start as usize;
                let expr_mark = self.patches.mark();
                self.walk_assign_expr(true)?;
                let expr_end = self.prev_end as usize;
                let pieces = self
                    .patches
                    .take_slice_pieces(self.src, expr_mark, expr_start, expr_end);

                // Check if pure string literal / no-sub template literal
                let trimmed = self.src[expr_start..expr_end].trim();
                let is_str_lit = is_simple_string_literal(trimmed);

                if is_str_lit {
                    next_auto = None;
                    const_env.insert(
                        key_raw.clone(),
                        EnumConstVal::Str(trimmed.to_owned()),
                    );
                    Some(EnumInit::Expr {
                        pieces,
                        is_string_lit: true,
                    })
                } else if let Some(val) = eval_const_enum_expr(trimmed, &enum_name, &const_env) {
                    next_auto = Some(val + 1.0);
                    const_env.insert(key_raw.clone(), EnumConstVal::Num(val));
                    // Only emit constant directly if the expression had no side effects
                    // (eval_const_enum_expr ONLY succeeds on pure literals/operators/member refs!)
                    // Wait: we STILL want to preserve newlines inside multi-line constant expressions!
                    let expr_nls = extract_newlines(&self.src[expr_start..expr_end]);
                    if expr_nls.is_empty() && !trimmed.contains(&enum_name) {
                        Some(EnumInit::ConstNum(val))
                    } else {
                        Some(EnumInit::Expr {
                            pieces: rewrite_enum_member_refs(
                                &self.src[expr_start..expr_end],
                                expr_start,
                                pieces,
                                &enum_name,
                                &prev_ident_members,
                            ),
                            is_string_lit: false,
                        })
                    }
                } else {
                    next_auto = None;
                    let rewritten = rewrite_enum_member_refs(
                        &self.src[expr_start..expr_end],
                        expr_start,
                        pieces,
                        &enum_name,
                        &prev_ident_members,
                    );
                    Some(EnumInit::Expr {
                        pieces: rewritten,
                        is_string_lit: false,
                    })
                }
            } else {
                let val = next_auto.ok_or_else(|| {
                    TsError::new(
                        "KODRA_E2001",
                        format!("Enum member '{key_raw}' must have an initializer"),
                        member_tok.span,
                    )
                })?;
                next_auto = Some(val + 1.0);
                const_env.insert(key_raw.clone(), EnumConstVal::Num(val));
                Some(EnumInit::ConstNum(val))
            };

            let member_end = self.prev_end as usize;
            if let Some(ref id) = ident_name {
                prev_ident_members.insert(id.clone());
            }
            members.push(EnumMember {
                key_raw,
                span: TsSpan::new(member_start as u32, member_end as u32),
                gap_before,
                init,
            });
            last_cursor = member_end;

            if !self.eat(TokKind::Comma)? {
                break;
            }
        }

        let rbrace = self.expect(TokKind::RBrace)?;
        let trailing_gap = extract_newlines(&self.src[last_cursor..rbrace.span.end as usize]);
        let decl_end = rbrace.span.end as usize;
        let header_anchor = TsSpan::new(decl_start as u32, enum_kw.span.end);
        let header_gap = extract_newlines(&self.src[decl_start..lbrace.span.end as usize]);

        let mut pieces: Vec<ReplacePiece> = Vec::new();
        let prefix = if is_export {
            format!("export var {enum_name};(function({enum_name}){{{header_gap}")
        } else if self.block_depth > 0 {
            let already_declared = self
                .enum_scopes
                .last_mut()
                .is_some_and(|scope| !scope.insert(enum_name.clone()));
            if already_declared {
                format!("(function({enum_name}){{{header_gap}")
            } else {
                format!("let {enum_name};(function({enum_name}){{{header_gap}")
            }
        } else {
            format!("var {enum_name};(function({enum_name}){{{header_gap}")
        };
        pieces.push(ReplacePiece::Synthetic {
            text: prefix,
            anchor: header_anchor,
        });

        for m in members {
            let escaped_key = escape_js_string(&m.key_raw);
            if !m.gap_before.is_empty() {
                pieces.push(ReplacePiece::Synthetic {
                    text: m.gap_before,
                    anchor: m.span,
                });
            }
            match m.init {
                Some(EnumInit::ConstNum(v)) => {
                    let num_s = format_enum_num(v);
                    pieces.push(ReplacePiece::Synthetic {
                        text: format!(
                            "{enum_name}[{enum_name}[\"{escaped_key}\"]={num_s}]=\"{escaped_key}\";"
                        ),
                        anchor: m.span,
                    });
                }
                Some(EnumInit::Expr {
                    pieces: expr_pieces,
                    is_string_lit,
                }) => {
                    if is_string_lit {
                        pieces.push(ReplacePiece::Synthetic {
                            text: format!("{enum_name}[\"{escaped_key}\"]="),
                            anchor: m.span,
                        });
                        pieces.extend(expr_pieces);
                        pieces.push(ReplacePiece::Synthetic {
                            text: ";".to_owned(),
                            anchor: m.span,
                        });
                    } else {
                        pieces.push(ReplacePiece::Synthetic {
                            text: format!("{enum_name}[{enum_name}[\"{escaped_key}\"]="),
                            anchor: m.span,
                        });
                        pieces.extend(expr_pieces);
                        pieces.push(ReplacePiece::Synthetic {
                            text: format!("]=\"{escaped_key}\";"),
                            anchor: m.span,
                        });
                    }
                }
                None => {}
            }
        }

        pieces.push(ReplacePiece::Synthetic {
            text: format!("{trailing_gap}}})({enum_name}||({enum_name}={{}}));"),
            anchor: rbrace.span,
        });

        self.patches.replace(decl_start, decl_end, pieces);
        Ok(())
    }

    // ==================== Variables & For Statements ====================

    fn walk_var_decl(&mut self, eat_semi: bool) -> Result<(), TsError> {
        self.bump()?; // var / let / const
        loop {
            self.walk_binding_pattern()?;
            // Definite assignment assertion `let x!: number;`
            if self.cur.kind == TokKind::Bang {
                let b = self.bump()?;
                self.patches.blank(b.span.start as usize, b.span.end as usize);
            }
            // Optional type annotation `: Type`
            if self.cur.kind == TokKind::Colon {
                let colon_start = self.cur.span.start as usize;
                self.bump()?;
                let end = self.consume_type()?;
                self.patches.blank(colon_start, end);
            }
            if self.eat(TokKind::Assign)? {
                self.walk_assign_expr(true)?;
            }
            if !self.eat(TokKind::Comma)? {
                break;
            }
        }
        if eat_semi {
            self.eat_optional_semi()?;
        }
        Ok(())
    }

    fn walk_binding_pattern(&mut self) -> Result<(), TsError> {
        match self.cur.kind {
            TokKind::LBrace => {
                self.bump()?;
                while self.cur.kind != TokKind::RBrace && self.cur.kind != TokKind::Eof {
                    if self.eat(TokKind::DotDotDot)? {
                        self.walk_binding_pattern()?;
                        let _ = self.eat(TokKind::Comma)?;
                        break;
                    }
                    // Property key
                    if self.cur.kind == TokKind::LBracket {
                        self.bump()?;
                        self.walk_expr(true)?;
                        let _ = self.eat(TokKind::RBracket)?;
                    } else {
                        let _ = self.bump()?;
                    }
                    if self.eat(TokKind::Colon)? {
                        self.walk_binding_pattern()?;
                    }
                    if self.eat(TokKind::Assign)? {
                        self.walk_assign_expr(true)?;
                    }
                    if !self.eat(TokKind::Comma)? {
                        break;
                    }
                }
                let _ = self.eat(TokKind::RBrace)?;
                Ok(())
            }
            TokKind::LBracket => {
                self.bump()?;
                while self.cur.kind != TokKind::RBracket && self.cur.kind != TokKind::Eof {
                    if self.eat(TokKind::Comma)? {
                        continue;
                    }
                    let _ = self.eat(TokKind::DotDotDot)?;
                    self.walk_binding_pattern()?;
                    if self.eat(TokKind::Assign)? {
                        self.walk_assign_expr(true)?;
                    }
                    if !self.eat(TokKind::Comma)? {
                        break;
                    }
                }
                let _ = self.eat(TokKind::RBracket)?;
                Ok(())
            }
            _ if is_binding_ident(self.cur.kind) => {
                self.bump()?;
                Ok(())
            }
            _ => Err(TsError::new(
                "KODRA_E2001",
                format!(
                    "Expected binding pattern, found '{}'",
                    self.cur_text()
                ),
                self.cur.span,
            )),
        }
    }

    fn walk_for_stmt(&mut self) -> Result<(), TsError> {
        self.bump()?; // `for`
        let _ = self.eat(TokKind::Await)?;
        self.expect(TokKind::LParen)?;

        if self.cur.kind != TokKind::Semi {
            if matches!(self.cur.kind, TokKind::Var | TokKind::Let | TokKind::Const) {
                self.walk_var_decl(false)?;
            } else {
                self.walk_expr(false)?;
            }
            // `for (x in y)` or `for (x of y)`
            if self.eat(TokKind::In)? || self.is_ident("of") {
                if self.is_ident("of") {
                    self.bump()?;
                }
                self.walk_expr(true)?;
                let _ = self.eat(TokKind::RParen)?;
                return self.walk_stmt();
            }
        }

        let _ = self.eat(TokKind::Semi)?;
        if self.cur.kind != TokKind::Semi && self.cur.kind != TokKind::RParen {
            self.walk_expr(true)?;
        }
        let _ = self.eat(TokKind::Semi)?;
        if self.cur.kind != TokKind::RParen {
            self.walk_expr(true)?;
        }
        let _ = self.eat(TokKind::RParen)?;
        self.walk_stmt()
    }

    fn walk_paren_expr(&mut self) -> Result<(), TsError> {
        self.expect(TokKind::LParen)?;
        self.walk_expr(true)?;
        let _ = self.eat(TokKind::RParen)?;
        Ok(())
    }

    // ==================== Functions & Parameters ====================

    fn walk_function_decl(
        &mut self,
        async_start: Option<u32>,
        decl_start: usize,
    ) -> Result<(), TsError> {
        let fn_kw = self.expect(TokKind::Function)?;
        let _ = self.eat(TokKind::Star)?;
        let fn_name = if self.cur.kind != TokKind::LParen && self.cur.kind != TokKind::Lt {
            let name_tok = self.bump()?;
            Some(name_tok.text(self.src))
        } else {
            None
        };
        if self.cur.kind == TokKind::Lt {
            let start = self.cur.span.start as usize;
            let end = self.consume_type_params()?;
            self.patches.blank(start, end);
        }
        let raw_params = self.walk_param_list(false)?;
        let ret_ty_span = if self.cur.kind == TokKind::Colon {
            let colon_start = self.cur.span.start as usize;
            self.bump()?;
            let ty_start = self.cur.span.start as usize;
            let end = self.consume_return_type()?;
            self.patches.blank(colon_start, end);
            Some((ty_start, end))
        } else {
            None
        };
        if self.cur.kind == TokKind::LBrace {
            if raw_params.has_ts_annotation || ret_ty_span.is_some() {
                let exec_offset = fn_kw.span.start;
                let return_ty = ret_ty_span
                    .map(|(s, e)| parse_type_ref(&self.src[s..e]))
                    .unwrap_or(TsTypeRef::Unknown);
                self.type_table.functions.push(TsFnHint {
                    name: fn_name.map(str::to_owned),
                    owner_class: None,
                    exec_offset,
                    params: raw_params.to_ts_params(self.src),
                    return_ty,
                });
                self.type_table.push_alt_offset(decl_start as u32, exec_offset);
                if let Some(a) = async_start {
                    self.type_table.push_alt_offset(a, exec_offset);
                }
            }
            self.walk_block()?;
        } else {
            // Function overload signature (no body): erase entire declaration with ASI `;` barrier!
            self.eat_optional_semi()?;
            self.patches.blank_stmt(decl_start, self.prev_end as usize);
        }
        Ok(())
    }

    fn walk_function_expr(&mut self, async_start: Option<u32>) -> Result<(), TsError> {
        let fn_kw = self.expect(TokKind::Function)?;
        let _ = self.eat(TokKind::Star)?;
        let fn_name = if self.cur.kind != TokKind::LParen && self.cur.kind != TokKind::Lt {
            let name_tok = self.bump()?;
            Some(name_tok.text(self.src))
        } else {
            None
        };
        if self.cur.kind == TokKind::Lt {
            let start = self.cur.span.start as usize;
            let end = self.consume_type_params()?;
            self.patches.blank(start, end);
        }
        let raw_params = self.walk_param_list(false)?;
        let ret_ty_span = if self.cur.kind == TokKind::Colon {
            let colon_start = self.cur.span.start as usize;
            self.bump()?;
            let ty_start = self.cur.span.start as usize;
            let end = self.consume_return_type()?;
            self.patches.blank(colon_start, end);
            Some((ty_start, end))
        } else {
            None
        };
        if self.cur.kind == TokKind::LBrace {
            if raw_params.has_ts_annotation || ret_ty_span.is_some() {
                let exec_offset = fn_kw.span.start;
                let return_ty = ret_ty_span
                    .map(|(s, e)| parse_type_ref(&self.src[s..e]))
                    .unwrap_or(TsTypeRef::Unknown);
                self.type_table.functions.push(TsFnHint {
                    name: fn_name.map(str::to_owned),
                    owner_class: None,
                    exec_offset,
                    params: raw_params.to_ts_params(self.src),
                    return_ty,
                });
                if let Some(a) = async_start {
                    self.type_table.push_alt_offset(a, exec_offset);
                }
            }
            self.walk_block()?;
        }
        Ok(())
    }

    /// Walk `(...)` parameter list into a zero-allocation stack accumulator.
    /// If `allow_param_props` is true (class constructor), records any
    /// `public`/`private`/`protected`/`readonly`/`override` parameter properties.
    fn walk_param_list(&mut self, allow_param_props: bool) -> Result<RawParamList, TsError> {
        self.expect(TokKind::LParen)?;
        let mut raw_params = RawParamList::new();
        let mut is_first = true;

        while self.cur.kind != TokKind::RParen && self.cur.kind != TokKind::Eof {
            let param_start = self.cur.span.start as usize;

            // `this: Ctx` fake parameter (only first parameter) -> erase including trailing comma!
            if is_first && self.cur.kind == TokKind::This {
                self.bump()?;
                if self.eat(TokKind::Colon)? {
                    let _ = self.consume_type()?;
                }
                let _ = self.eat(TokKind::Comma)?;
                self.patches.blank(param_start, self.prev_end as usize);
                is_first = false;
                continue;
            }
            is_first = false;

            if self.cur.kind == TokKind::At {
                return Err(TsError::new(
                    "KODRA_E2002",
                    "Parameter decorators (@...) are not yet supported in kodra-ts",
                    self.cur.span,
                ));
            }

            // Parameter property modifiers (`public`, `private`, `protected`, `readonly`, `override`)
            let mut is_param_prop = false;
            if allow_param_props {
                let mut mod_start: Option<usize> = None;
                let mut mod_end: usize = 0;
                while self.is_ident("public")
                    || self.is_ident("private")
                    || self.is_ident("protected")
                    || self.is_ident("readonly")
                    || self.is_ident("override")
                {
                    let cp = self.checkpoint();
                    let m = self.bump()?;
                    if matches!(
                        self.cur.kind,
                        TokKind::Colon
                            | TokKind::Question
                            | TokKind::Assign
                            | TokKind::Comma
                            | TokKind::RParen
                    ) {
                        // Parameter literally named `public`/`readonly`/etc.
                        self.restore(cp);
                        break;
                    }
                    if mod_start.is_none() {
                        mod_start = Some(m.span.start as usize);
                    }
                    mod_end = m.span.end as usize;
                    is_param_prop = true;
                }
                if let Some(ms) = mod_start {
                    self.patches.blank(ms, mod_end);
                }
            }

            let is_rest = self.eat(TokKind::DotDotDot)?;

            let name_tok = self.cur;
            if is_param_prop && name_tok.kind != TokKind::Ident {
                return Err(TsError::new(
                    "KODRA_E2002",
                    "Parameter property must be a simple identifier",
                    name_tok.span,
                ));
            }
            let (name_start, name_end) = if is_binding_ident(name_tok.kind) {
                (name_tok.span.start, name_tok.span.end)
            } else {
                (0, 0)
            };
            let prop_span = TsSpan::new(param_start as u32, name_tok.span.end);

            self.walk_binding_pattern()?;

            // Optional parameter `?`
            let optional = if self.cur.kind == TokKind::Question {
                let q = self.bump()?;
                self.patches.blank(q.span.start as usize, q.span.end as usize);
                raw_params.has_ts_annotation = true;
                true
            } else {
                false
            };

            // Type annotation `: Type`
            let (type_start, type_end) = if self.cur.kind == TokKind::Colon {
                let colon_start = self.cur.span.start as usize;
                self.bump()?;
                let ty_start = self.cur.span.start as usize;
                let end = self.consume_type()?;
                self.patches.blank(colon_start, end);
                raw_params.has_ts_annotation = true;
                (ty_start as u32, end as u32)
            } else {
                (0, 0)
            };

            if is_param_prop {
                raw_params.has_param_props = true;
            }
            raw_params.push(RawParam {
                name_start,
                name_end,
                type_start,
                type_end,
                optional,
                is_rest,
                is_param_prop,
                prop_span,
            });

            // Default value `= Expr`
            if self.eat(TokKind::Assign)? {
                self.walk_assign_expr(true)?;
            }

            if !self.eat(TokKind::Comma)? {
                break;
            }
        }

        let _ = self.eat(TokKind::RParen)?;
        Ok(raw_params)
    }

    // ==================== Classes ====================

    fn walk_class(&mut self, _is_expr: bool, is_abstract_class: bool) -> Result<(), TsError> {
        self.expect(TokKind::Class)?;

        // Optional class name (not `extends`, `implements`, `<`, `{`)
        let class_name: Option<&'a str> =
            if self.cur.kind == TokKind::Ident && !self.is_ident("implements") {
                let tok = self.bump()?;
                Some(tok.text(self.src))
            } else {
                None
            };

        let mut class_fields = RawClassFields::new();
        if is_abstract_class {
            class_fields.has_ts = true;
        }

        // Optional generic type parameters `<T extends U>`
        if self.cur.kind == TokKind::Lt {
            let start = self.cur.span.start as usize;
            let end = self.consume_type_params()?;
            self.patches.blank(start, end);
            class_fields.has_ts = true;
        }

        // Optional `extends BaseExpr<T>`
        let mut base_class: Option<&'a str> = None;
        let has_extends = if self.eat(TokKind::Extends)? {
            let ext_start = self.cur.span.start as usize;
            self.walk_class_heritage_expr()?;
            let ext_end = self.prev_end as usize;
            base_class = extract_simple_base_ident(&self.src[ext_start..ext_end]);
            true
        } else {
            false
        };

        // Optional `implements I<T>, J`
        if self.is_ident("implements") {
            let imp_start = self.cur.span.start as usize;
            self.bump()?;
            loop {
                let tp_start = self.cur.span.start as usize;
                let mut tp = TypeParser::at(self.src, tp_start)?;
                let end = tp.parse_type()?;
                self.resync_at(end)?;
                if !self.eat(TokKind::Comma)? {
                    break;
                }
            }
            self.patches.blank(imp_start, self.prev_end as usize);
            class_fields.has_ts = true;
        }

        self.walk_class_body(has_extends, class_name, &mut class_fields)?;

        if class_fields.has_ts {
            if let Some(cname) = class_name {
                let extends = base_class.map(|b| vec![b.to_owned()]).unwrap_or_default();
                let fields = class_fields.to_ts_fields(self.src);
                self.type_table.interfaces.push(TsInterfaceDef {
                    name: cname.to_owned(),
                    extends,
                    fields,
                });
            }
        }
        Ok(())
    }

    /// Parse the expression in `extends Expr<TypeArgs>` without confusing `<TypeArgs>` for `<`.
    fn walk_class_heritage_expr(&mut self) -> Result<(), TsError> {
        self.walk_lhs_expr(true)?;
        // Also strip trailing `<TypeArgs>` directly before `{` or `implements`
        if self.cur.kind == TokKind::Lt {
            let start = self.cur.span.start as usize;
            let end = self.consume_type_args()?;
            self.patches.blank(start, end);
        }
        Ok(())
    }

    fn walk_class_body(
        &mut self,
        has_extends: bool,
        owner_class: Option<&'a str>,
        class_fields: &mut RawClassFields,
    ) -> Result<(), TsError> {
        self.enter_depth()?;
        self.expect(TokKind::LBrace)?;
        while self.cur.kind != TokKind::RBrace && self.cur.kind != TokKind::Eof {
            if self.eat(TokKind::Semi)? {
                continue;
            }
            if self.cur.kind == TokKind::At {
                return Err(TsError::new(
                    "KODRA_E2002",
                    "Class member decorators (@...) are not yet supported in kodra-ts",
                    self.cur.span,
                )
                .with_hint("Apply decorators manually or use helper functions."));
            }
            self.walk_class_member(has_extends, owner_class, class_fields)?;
        }
        let _ = self.eat(TokKind::RBrace)?;
        self.leave_depth();
        Ok(())
    }

    fn walk_class_member(
        &mut self,
        has_extends: bool,
        owner_class: Option<&'a str>,
        class_fields: &mut RawClassFields,
    ) -> Result<(), TsError> {
        let member_start = self.cur.span.start as usize;

        // `static { ... }` static initialization block
        if self.is_ident("static") {
            let cp = self.checkpoint();
            self.bump()?;
            if self.cur.kind == TokKind::LBrace {
                return self.walk_block();
            }
            self.restore(cp);
        }

        // Collect modifiers: TS-only (`declare`, `abstract`, `public`, `private`, `protected`,
        // `readonly`, `override`) and JS (`static`, `async`, `accessor`).
        let mut is_static = false;
        let mut is_declare = false;
        let mut is_abstract = false;
        let mut first_js_start: Option<u32> = None;
        let mut async_start: Option<u32> = None;
        let mut ts_mod_spans: Vec<(usize, usize)> = Vec::new();

        loop {
            let is_ts_mod = self.is_ident("declare")
                || self.is_ident("abstract")
                || self.is_ident("public")
                || self.is_ident("private")
                || self.is_ident("protected")
                || self.is_ident("readonly")
                || self.is_ident("override");
            let is_js_mod = self.is_ident("static") || self.is_ident("async");
            if !is_ts_mod && !is_js_mod {
                break;
            }
            let cp = self.checkpoint();
            let tok = self.bump()?;
            // If followed by `(`, `=`, `:`, `?`, `!`, `;`, `}`, `<`, or newline (for async/declare),
            // then this keyword is actually the member's NAME (e.g., `private() {}`, `readonly = 1;`)!
            let txt = tok.text(self.src);
            let is_async_kw = txt == "async";
            let is_member_name = matches!(
                self.cur.kind,
                TokKind::LParen
                    | TokKind::Assign
                    | TokKind::Colon
                    | TokKind::Question
                    | TokKind::Bang
                    | TokKind::Semi
                    | TokKind::RBrace
                    | TokKind::Lt
                    | TokKind::Eof
            ) || (is_async_kw && self.cur.line_before);
            if is_member_name {
                self.restore(cp);
                break;
            }
            if is_ts_mod {
                if txt == "declare" {
                    is_declare = true;
                } else if txt == "abstract" {
                    is_abstract = true;
                }
                ts_mod_spans.push((tok.span.start as usize, tok.span.end as usize));
            } else {
                first_js_start.get_or_insert(tok.span.start);
                if txt == "static" {
                    is_static = true;
                } else if is_async_kw {
                    async_start = Some(tok.span.start);
                }
            }
        }

        // Index signature `[key: string]: any;`
        if self.cur.kind == TokKind::LBracket {
            let cp = self.checkpoint();
            self.bump()?;
            if is_type_ident_or_keyword(self.cur.kind) {
                self.bump()?;
                if self.cur.kind == TokKind::Colon {
                    // Confirmed index signature!
                    self.bump()?;
                    let _ = self.consume_type()?;
                    let _ = self.eat(TokKind::RBracket)?;
                    if self.eat(TokKind::Colon)? {
                        let _ = self.consume_type()?;
                    }
                    self.eat_optional_semi()?;
                    self.patches.blank_stmt(member_start, self.prev_end as usize);
                    class_fields.has_ts = true;
                    return Ok(());
                }
            }
            self.restore(cp);
        }

        // Generator `*` or `get` / `set` accessor
        if self.cur.kind == TokKind::Star {
            let star = self.bump()?;
            first_js_start.get_or_insert(star.span.start);
        }
        if self.is_ident("get") || self.is_ident("set") {
            let cp = self.checkpoint();
            let gs = self.bump()?;
            if matches!(
                self.cur.kind,
                TokKind::LParen
                    | TokKind::Assign
                    | TokKind::Colon
                    | TokKind::Question
                    | TokKind::Bang
                    | TokKind::Semi
                    | TokKind::RBrace
                    | TokKind::Lt
            ) {
                self.restore(cp);
            } else {
                first_js_start.get_or_insert(gs.span.start);
            }
        }

        // Property / method key
        let mut is_constructor = false;
        let key_start = self.cur.span.start;
        let key_name: Option<(u32, u32, bool)>;
        if self.cur.kind == TokKind::LBracket {
            key_name = None;
            self.bump()?;
            self.walk_expr(true)?;
            let _ = self.eat(TokKind::RBracket)?;
        } else if matches!(
            self.cur.kind,
            TokKind::Ident | TokKind::PrivateIdent | TokKind::Str | TokKind::Number
        ) || is_type_ident_or_keyword(self.cur.kind)
        {
            if self.is_ident("constructor") && !is_declare && !is_abstract {
                is_constructor = true;
            }
            let unquote = self.cur.kind == TokKind::Str;
            let ktok = self.bump()?;
            key_name = Some((ktok.span.start, ktok.span.end, unquote));
        } else {
            // Unexpected token; bump to avoid infinite loop and let kodra-parser diagnose cleanly
            self.bump()?;
            return Ok(());
        }

        // Optional `?` or definite `!` on field/method
        let is_question = self.cur.kind == TokKind::Question;
        let opt_or_bang = if matches!(self.cur.kind, TokKind::Question | TokKind::Bang) {
            let t = self.bump()?;
            Some((t.span.start as usize, t.span.end as usize))
        } else {
            None
        };

        // Method or constructor? (`<T>(...)` or `(...)`)
        if self.cur.kind == TokKind::Lt || self.cur.kind == TokKind::LParen {
            if self.cur.kind == TokKind::Lt {
                let start = self.cur.span.start as usize;
                let end = self.consume_type_params()?;
                self.patches.blank(start, end);
                class_fields.has_ts = true;
            }
            let raw_params = self.walk_param_list(is_constructor)?;
            let ret_ty_span = if self.cur.kind == TokKind::Colon {
                let colon_start = self.cur.span.start as usize;
                self.bump()?;
                let ty_start = self.cur.span.start as usize;
                let end = self.consume_return_type()?;
                self.patches.blank(colon_start, end);
                Some((ty_start, end))
            } else {
                None
            };

            if self.cur.kind == TokKind::LBrace && !is_declare && !is_abstract {
                // Real method / constructor body!
                if !ts_mod_spans.is_empty() || opt_or_bang.is_some() {
                    class_fields.has_ts = true;
                }
                for (s, e) in ts_mod_spans {
                    self.patches.blank(s, e);
                }
                if let Some((s, e)) = opt_or_bang {
                    self.patches.blank(s, e);
                }
                if is_constructor && raw_params.has_param_props {
                    raw_params.collect_param_prop_fields(class_fields);
                    class_fields.has_ts = true;
                }
                if raw_params.has_ts_annotation || ret_ty_span.is_some() {
                    class_fields.has_ts = true;
                    let exec_offset = first_js_start.unwrap_or(key_start);
                    let name = key_name.map(|(s, e, u)| extract_key_name(self.src, s, e, u));
                    let return_ty = ret_ty_span
                        .map(|(s, e)| parse_type_ref(&self.src[s..e]))
                        .unwrap_or(TsTypeRef::Unknown);
                    self.type_table.functions.push(TsFnHint {
                        name,
                        owner_class: owner_class.map(str::to_owned),
                        exec_offset,
                        params: raw_params.to_ts_params(self.src),
                        return_ty,
                    });
                    self.type_table
                        .push_alt_offset(member_start as u32, exec_offset);
                    self.type_table.push_alt_offset(key_start, exec_offset);
                    if let Some(a) = async_start {
                        self.type_table.push_alt_offset(a, exec_offset);
                    }
                }
                if is_constructor && raw_params.has_param_props {
                    let param_props = raw_params.to_param_props(self.src);
                    self.walk_constructor_body_with_param_props(has_extends, &param_props)?;
                } else {
                    self.walk_block()?;
                }
            } else {
                // Method overload / abstract method / ambient method -> erase whole member!
                class_fields.has_ts = true;
                self.eat_optional_semi()?;
                self.patches.blank_stmt(member_start, self.prev_end as usize);
            }
            return Ok(());
        }

        // Class field: `foo?: number = 1;` / `declare foo: number;` / `abstract foo: number;`
        let type_span = if self.cur.kind == TokKind::Colon {
            let colon_start = self.cur.span.start as usize;
            self.bump()?;
            let ty_start = self.cur.span.start as usize;
            let end = self.consume_type()?;
            Some((colon_start, ty_start, end))
        } else {
            None
        };

        if self.eat(TokKind::Assign)? {
            self.walk_assign_expr(true)?;
        }
        self.eat_optional_semi()?;

        if !ts_mod_spans.is_empty() || opt_or_bang.is_some() || type_span.is_some() {
            class_fields.has_ts = true;
        }
        if !is_static {
            if let Some((ks, ke, unquote)) = key_name {
                let (ts, te) = type_span
                    .map(|(_, s, e)| (s as u32, e as u32))
                    .unwrap_or((0, 0));
                class_fields.push(RawField {
                    name_start: ks,
                    name_end: ke,
                    type_start: ts,
                    type_end: te,
                    optional: is_question,
                    unquote,
                });
            }
        }

        if is_declare || is_abstract {
            // Erase entire `declare` / `abstract` field so it does NOT create `this.x = undefined`!
            self.patches.blank_stmt(member_start, self.prev_end as usize);
        } else {
            for (s, e) in ts_mod_spans {
                self.patches.blank(s, e);
            }
            if let Some((s, e)) = opt_or_bang {
                self.patches.blank(s, e);
            }
            if let Some((s, _, e)) = type_span {
                self.patches.blank(s, e);
            }
        }
        Ok(())
    }

    fn walk_constructor_body_with_param_props(
        &mut self,
        has_extends: bool,
        param_props: &[ParamProp],
    ) -> Result<(), TsError> {
        let lbrace = self.expect(TokKind::LBrace)?;
        let body_start = lbrace.span.end as usize;

        if !has_extends {
            // Base class: insert `this.x=x;` immediately after `{` (same line, exact anchors!).
            let pieces = build_param_prop_pieces(param_props, false);
            self.patches.replace(body_start, body_start, pieces);
            while self.cur.kind != TokKind::RBrace && self.cur.kind != TokKind::Eof {
                self.walk_stmt()?;
            }
            let _ = self.eat(TokKind::RBrace)?;
            return Ok(());
        }

        // Derived class: allow simple top-level `super(...);` statement, and explicitly reject
        // conditional / branching / nested `super()` calls with KODRA_E2002!
        let mut super_insert_at: Option<(usize, bool)> = None; // (pos, needs_leading_semi)
        let mut super_count = 0usize;
        let mut complex_super = false;

        while self.cur.kind != TokKind::RBrace && self.cur.kind != TokKind::Eof {
            let stmt_start = self.cur.span.start as usize;
            let starts_with_super = self.cur.kind == TokKind::Super;
            let mut is_simple_top_super = false;
            if starts_with_super {
                let cp = self.checkpoint();
                self.bump()?;
                if self.cur.kind == TokKind::LParen {
                    self.skip_balanced_parens()?;
                    if matches!(self.cur.kind, TokKind::Semi | TokKind::RBrace)
                        || self.cur.line_before
                    {
                        is_simple_top_super = true;
                    }
                }
                self.restore(cp);
            }

            self.walk_stmt()?;
            let stmt_end = self.prev_end as usize;

            if is_simple_top_super {
                super_count += 1;
                let ended_with_semi = self.src[stmt_start..stmt_end].trim_end().ends_with(';');
                super_insert_at = Some((stmt_end, !ended_with_semi));
            } else if slice_has_direct_super_call(&self.src[stmt_start..stmt_end]) {
                complex_super = true;
            }
        }
        let _ = self.eat(TokKind::RBrace)?;

        if complex_super || super_count != 1 {
            let first = &param_props[0];
            return Err(TsError::new(
                "KODRA_E2002",
                format!(
                    "Parameter property '{}' in derived constructor requires a single top-level `super(...)` call",
                    first.name
                ),
                first.span,
            )
            .with_hint(format!(
                "Remove the parameter modifier and assign `this.{0} = {0};` explicitly after each `super(...)` call.",
                first.name
            )));
        }

        let (insert_pos, needs_semi) = super_insert_at.unwrap();
        let pieces = build_param_prop_pieces(param_props, needs_semi);
        self.patches.replace(insert_pos, insert_pos, pieces);
        Ok(())
    }

    // ==================== Expressions ====================

    fn walk_expr(&mut self, allow_in: bool) -> Result<(), TsError> {
        self.walk_assign_expr(allow_in)?;
        while self.eat(TokKind::Comma)? {
            self.walk_assign_expr(allow_in)?;
        }
        Ok(())
    }

    fn walk_assign_expr(&mut self, allow_in: bool) -> Result<(), TsError> {
        self.enter_depth()?;
        let res = self.walk_assign_expr_inner(allow_in);
        self.leave_depth();
        res
    }

    fn walk_assign_expr_inner(&mut self, allow_in: bool) -> Result<(), TsError> {
        // `yield [* ] [expr]`
        if self.cur.kind == TokKind::Yield {
            self.bump()?;
            if !self.cur.line_before
                && !matches!(
                    self.cur.kind,
                    TokKind::Semi
                        | TokKind::RBrace
                        | TokKind::RParen
                        | TokKind::RBracket
                        | TokKind::Comma
                        | TokKind::Colon
                        | TokKind::Eof
                )
            {
                let _ = self.eat(TokKind::Star)?;
                self.walk_assign_expr(allow_in)?;
            }
            return Ok(());
        }

        // Try arrow function forms:
        // 1. `<T,>(x: T): R => ...`
        // 2. `async <T>(x: T): R => ...`
        // 3. `async (x: T): R => ...`
        // 4. `(x: T): R => ...`
        // 5. `async x => ...` or `x => ...`
        if self.try_walk_arrow_function(allow_in)? {
            return Ok(());
        }

        // Parse conditional / binary expression
        self.walk_binary_expr(allow_in, 1)?;

        // Ternary `cond ? then : else`
        if self.eat(TokKind::Question)? {
            self.walk_assign_expr(true)?;
            let _ = self.eat(TokKind::Colon)?;
            self.walk_assign_expr(allow_in)?;
            return Ok(());
        }

        // Assignment `=`, `+=`, etc.
        if is_assign_op(self.cur.kind) {
            self.bump()?;
            self.walk_assign_expr(allow_in)?;
        }

        Ok(())
    }

    fn try_walk_arrow_function(&mut self, allow_in: bool) -> Result<bool, TsError> {
        let cp = self.checkpoint();

        // Optional `async`
        let async_start = if self.is_ident("async") {
            let a_start = self.cur.span.start;
            self.bump()?;
            if self.cur.line_before {
                self.restore(cp);
                return Ok(false);
            }
            Some(a_start)
        } else {
            None
        };

        // Case A: single unparenthesized identifier `x => ...` or `async x => ...`
        if self.cur.kind == TokKind::Ident {
            self.bump()?;
            if !self.cur.line_before && self.eat(TokKind::Arrow)? {
                self.walk_arrow_body(allow_in)?;
                return Ok(true);
            }
            self.restore(cp);
            return Ok(false);
        }

        // Case B: optional `<TypeParams>` followed by `(` params `)` [`: ReturnType`] `=>`
        let mut lt_start: Option<u32> = None;
        if self.cur.kind == TokKind::Lt {
            lt_start = Some(self.cur.span.start);
            let start = self.cur.span.start as usize;
            let Ok(mut tp) = TypeParser::at_speculative(self.src, start, SPECULATIVE_TYPE_BUDGET)
            else {
                self.restore(cp);
                return Ok(false);
            };
            let Ok(end) = tp.parse_type_params() else {
                self.restore(cp);
                return Ok(false);
            };
            self.resync_at(end)?;
            if self.cur.kind != TokKind::LParen {
                self.restore(cp);
                return Ok(false);
            }
            self.patches.blank(start, end);
        }

        if self.cur.kind != TokKind::LParen {
            self.restore(cp);
            return Ok(false);
        }
        let lparen_start = self.cur.span.start;

        // Parse parameter list speculatively
        let Ok(raw_params) = self.walk_param_list(false) else {
            self.restore(cp);
            return Ok(false);
        };

        // Optional `: ReturnType` before `=>`
        let mut ret_info: Option<(usize, usize, usize)> = None;
        if self.cur.kind == TokKind::Colon {
            let colon_start = self.cur.span.start as usize;
            self.bump()?;
            let tp_start = self.cur.span.start as usize;
            let Ok(mut tp) =
                TypeParser::at_speculative(self.src, tp_start, SPECULATIVE_TYPE_BUDGET)
            else {
                self.restore(cp);
                return Ok(false);
            };
            let Ok(end) = tp.parse_return_type() else {
                self.restore(cp);
                return Ok(false);
            };
            self.resync_at(end)?;
            ret_info = Some((colon_start, tp_start, end));
        }

        if self.cur.kind != TokKind::Arrow {
            // If we had `async <T>(...)` or `<T>(...)` without `=>`, roll back cleanly
            self.restore(cp);
            return Ok(false);
        }

        let arrow_tok = self.bump()?;
        if let Some((colon_start, _, ret_end)) = ret_info {
            // Handle multi-line return type `(x: number):\n number => x + 1`!
            // JS forbids a LineTerminator between `)` and `=>`.
            let span_before_arrow = &self.src[colon_start..arrow_tok.span.start as usize];
            if contains_line_terminator(span_before_arrow) {
                let nls = extract_newlines(span_before_arrow);
                let anchor = TsSpan::new(colon_start as u32, ret_end as u32);
                self.patches.replace(
                    colon_start,
                    arrow_tok.span.end as usize,
                    vec![
                        ReplacePiece::Synthetic {
                            text: " ".to_owned(),
                            anchor,
                        },
                        ReplacePiece::Aligned {
                            text: "=>".to_owned(),
                            orig_start: arrow_tok.span.start,
                        },
                        ReplacePiece::Synthetic { text: nls, anchor },
                    ],
                );
            } else {
                self.patches.blank(colon_start, ret_end);
            }
        }

        if raw_params.has_ts_annotation || ret_info.is_some() {
            let exec_offset = async_start.unwrap_or(lparen_start);
            let return_ty = ret_info
                .map(|(_, s, e)| parse_type_ref(&self.src[s..e]))
                .unwrap_or(TsTypeRef::Unknown);
            self.type_table.functions.push(TsFnHint {
                name: None,
                owner_class: None,
                exec_offset,
                params: raw_params.to_ts_params(self.src),
                return_ty,
            });
            if let Some(lt) = lt_start {
                self.type_table.push_alt_offset(lt, exec_offset);
            }
            if async_start.is_some() {
                self.type_table.push_alt_offset(lparen_start, exec_offset);
            }
        }

        self.walk_arrow_body(allow_in)?;
        Ok(true)
    }

    fn walk_arrow_body(&mut self, allow_in: bool) -> Result<(), TsError> {
        if self.cur.kind == TokKind::LBrace {
            self.walk_block()
        } else {
            self.walk_assign_expr(allow_in)
        }
    }

    fn walk_binary_expr(&mut self, allow_in: bool, min_prec: u8) -> Result<(), TsError> {
        self.walk_unary_expr()?;
        loop {
            // TypeScript `as Type` / `as const` / `satisfies Type` at relational precedence (7)
            if !self.cur.line_before
                && min_prec <= 7
                && (self.is_ident("as") || self.is_ident("satisfies"))
            {
                let kw_start = self.cur.span.start as usize;
                self.bump()?;
                let end = if self.cur.kind == TokKind::Const {
                    let c = self.bump()?;
                    c.span.end as usize
                } else {
                    self.consume_type()?
                };
                self.patches.blank(kw_start, end);
                continue;
            }

            let Some(prec) = binary_prec(self.cur.kind, allow_in) else {
                break;
            };
            if prec < min_prec {
                break;
            }
            let is_right_assoc = self.cur.kind == TokKind::StarStar;
            self.bump()?;
            let next_min = if is_right_assoc { prec } else { prec + 1 };
            self.walk_binary_expr(allow_in, next_min)?;
        }
        Ok(())
    }

    fn walk_unary_expr(&mut self) -> Result<(), TsError> {
        match self.cur.kind {
            TokKind::Plus
            | TokKind::Minus
            | TokKind::Bang
            | TokKind::Tilde
            | TokKind::Typeof
            | TokKind::Void
            | TokKind::Delete
            | TokKind::Await
            | TokKind::PlusPlus
            | TokKind::MinusMinus => {
                self.bump()?;
                self.walk_unary_expr()
            }
            _ => {
                self.walk_lhs_expr(true)?;
                // Postfix `++` / `--` (no LineTerminator before)
                if !self.cur.line_before
                    && matches!(self.cur.kind, TokKind::PlusPlus | TokKind::MinusMinus)
                {
                    self.bump()?;
                }
                Ok(())
            }
        }
    }

    fn walk_lhs_expr(&mut self, allow_call: bool) -> Result<(), TsError> {
        self.walk_primary_expr()?;
        loop {
            match self.cur.kind {
                TokKind::Dot => {
                    self.bump()?;
                    if self.cur.kind != TokKind::Eof {
                        self.bump()?;
                    }
                }
                TokKind::QuestionDot => {
                    self.bump()?;
                    if self.cur.kind == TokKind::LBracket {
                        self.bump()?;
                        self.walk_expr(true)?;
                        let _ = self.eat(TokKind::RBracket)?;
                    } else if self.cur.kind == TokKind::Lt {
                        // Optional generic call `fn?.<T>(args)`
                        if let Some(end) = self.try_speculative_type_args(true)? {
                            self.patches.blank(self.cur.span.start as usize, end);
                            self.resync_at(end)?;
                        }
                    } else if self.cur.kind == TokKind::LParen && allow_call {
                        self.walk_call_args()?;
                    } else if self.cur.kind != TokKind::Eof {
                        self.bump()?;
                    }
                }
                TokKind::LBracket => {
                    self.bump()?;
                    self.walk_expr(true)?;
                    let _ = self.eat(TokKind::RBracket)?;
                }
                TokKind::LParen if allow_call => {
                    self.walk_call_args()?;
                }
                TokKind::TemplateNoSub => {
                    self.bump()?;
                }
                TokKind::TemplateHead => {
                    self.walk_template_expr()?;
                }
                TokKind::Bang if !self.cur.line_before => {
                    // Postfix TypeScript non-null assertion `expr!`
                    // (lexer already separated `!=` and `!==` into `NotEq`/`StrictNotEq`!)
                    let bang = self.bump()?;
                    self.patches
                        .blank(bang.span.start as usize, bang.span.end as usize);
                }
                TokKind::Lt if allow_call => {
                    // Speculative generic call `fn<T>(x)`, tagged template `` tag<T>`...` ``,
                    // or TS 4.7 instantiation expression `makeBox<string>`!
                    let lt_start = self.cur.span.start as usize;
                    if let Some(end) = self.try_speculative_type_args(false)? {
                        self.patches.blank(lt_start, end);
                        self.resync_at(end)?;
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }
        Ok(())
    }

    /// Speculatively parse `<TypeArgs>` at current `TokKind::Lt` and verify that the
    /// following JS token confirms a generic call, tagged template, or instantiation expression
    /// (never stealing a binary `<` comparison like `a < b && c > d` or `a < b > c`!).
    fn try_speculative_type_args(&self, after_optional_chain: bool) -> Result<Option<usize>, TsError> {
        let lt_start = self.cur.span.start as usize;
        let Ok(mut tp) = TypeParser::at_speculative(self.src, lt_start, SPECULATIVE_TYPE_BUDGET)
        else {
            return Ok(None);
        };
        let Ok(end) = tp.parse_type_args() else {
            return Ok(None);
        };

        // Peek next token in NORMAL JS mode right after `>`!
        let mut probe = Lexer::new(self.src);
        probe.set_pos(end);
        let Ok(next) = probe.next_token() else {
            return Ok(None);
        };

        if after_optional_chain {
            return Ok(if next.kind == TokKind::LParen {
                Some(end)
            } else {
                None
            });
        }

        let accepted = match next.kind {
            // Generic call `fn<T>(x)` or tagged template `` tag<T>`...` ``
            TokKind::LParen | TokKind::TemplateNoSub | TokKind::TemplateHead => true,
            // Instantiation expressions (TS 4.7+): `const f = makeBox<string>;`
            // `foo(makeBox<string>)`, `[makeBox<string>]`, `makeBox<string>.name`,
            // `makeBox<string>?.()`, `makeBox<string> as any`, `makeBox<string>!`
            TokKind::Semi
            | TokKind::Comma
            | TokKind::RParen
            | TokKind::RBracket
            | TokKind::RBrace
            | TokKind::Eof
            | TokKind::Dot
            | TokKind::QuestionDot => true,
            TokKind::Bang if !next.line_before => true,
            TokKind::Ident
                if !next.line_before
                    && !next.escaped
                    && matches!(next.text(self.src), "as" | "satisfies") =>
            {
                true
            }
            // ASI line break after instantiation expression (e.g. `const f = makeBox<string>\nrun()`)
            // as long as the next line does NOT start with a binary operator continuing `a < b > ...`.
            other if next.line_before => !matches!(
                other,
                TokKind::Plus
                    | TokKind::Minus
                    | TokKind::Star
                    | TokKind::Slash
                    | TokKind::Percent
                    | TokKind::StarStar
                    | TokKind::Lt
                    | TokKind::Lte
                    | TokKind::Gt
                    | TokKind::Gte
                    | TokKind::EqEq
                    | TokKind::NotEq
                    | TokKind::StrictEq
                    | TokKind::StrictNotEq
                    | TokKind::And
                    | TokKind::Or
                    | TokKind::Nullish
                    | TokKind::Amp
                    | TokKind::Pipe
                    | TokKind::Caret
                    | TokKind::Question
                    | TokKind::Colon
                    | TokKind::Assign
                    | TokKind::In
                    | TokKind::Instanceof
            ),
            _ => false,
        };

        Ok(if accepted { Some(end) } else { None })
    }

    fn walk_call_args(&mut self) -> Result<(), TsError> {
        self.expect(TokKind::LParen)?;
        while self.cur.kind != TokKind::RParen && self.cur.kind != TokKind::Eof {
            let _ = self.eat(TokKind::DotDotDot)?;
            self.walk_assign_expr(true)?;
            if !self.eat(TokKind::Comma)? {
                break;
            }
        }
        let _ = self.eat(TokKind::RParen)?;
        Ok(())
    }

    fn walk_primary_expr(&mut self) -> Result<(), TsError> {
        match self.cur.kind {
            TokKind::Slash | TokKind::SlashAssign => {
                // Primary expression position: `/` MUST be a RegExp literal!
                let slash_start = self.cur.span.start as usize;
                let re_tok = self.lexer.lex_regexp(slash_start)?;
                self.prev_end = re_tok.span.end;
                self.cur = self.lexer.next_token()?;
                Ok(())
            }
            TokKind::TemplateHead => self.walk_template_expr(),
            TokKind::LParen => {
                self.bump()?;
                self.walk_expr(true)?;
                let _ = self.eat(TokKind::RParen)?;
                Ok(())
            }
            TokKind::LBracket => {
                self.bump()?;
                while self.cur.kind != TokKind::RBracket && self.cur.kind != TokKind::Eof {
                    if self.eat(TokKind::Comma)? {
                        continue;
                    }
                    let _ = self.eat(TokKind::DotDotDot)?;
                    self.walk_assign_expr(true)?;
                    if !self.eat(TokKind::Comma)? {
                        break;
                    }
                }
                let _ = self.eat(TokKind::RBracket)?;
                Ok(())
            }
            TokKind::LBrace => self.walk_object_literal(),
            TokKind::Function => self.walk_function_expr(None),
            TokKind::Class => self.walk_class(true, false),
            TokKind::New => {
                self.bump()?;
                // `new.target`
                if self.eat(TokKind::Dot)? {
                    if self.cur.kind != TokKind::Eof {
                        self.bump()?;
                    }
                    return Ok(());
                }
                self.walk_lhs_expr(false)?;
                // `new Map<string, number>()`
                if self.cur.kind == TokKind::Lt {
                    let lt_start = self.cur.span.start as usize;
                    if let Some(end) = self.try_speculative_type_args(false)? {
                        self.patches.blank(lt_start, end);
                        self.resync_at(end)?;
                    }
                }
                if self.cur.kind == TokKind::LParen {
                    self.walk_call_args()?;
                }
                Ok(())
            }
            TokKind::Ident if self.is_ident("async") => {
                let cp = self.checkpoint();
                let async_start = self.cur.span.start;
                self.bump()?;
                if !self.cur.line_before && self.cur.kind == TokKind::Function {
                    return self.walk_function_expr(Some(async_start));
                }
                self.restore(cp);
                self.bump()?;
                Ok(())
            }
            TokKind::Lt => {
                // Expression-start `<` is NEVER a binary `<` comparison, and generic arrows
                // `<T>(...) => ...` were already handled in `try_walk_arrow_function`.
                // This is either a legacy angle-bracket assertion `<Type>expr` or JSX `<Tag>`.
                Err(TsError::new(
                    "KODRA_E2002",
                    "Angle-bracket type assertions (`<Type>expr`) and JSX/TSX are not supported",
                    self.cur.span,
                )
                .with_hint("Use `expr as Type` instead of `<Type>expr`."))
            }
            TokKind::Import => {
                self.bump()?;
                if self.eat(TokKind::Dot)? {
                    let _ = self.bump()?;
                } else if self.cur.kind == TokKind::LParen {
                    self.walk_call_args()?;
                }
                Ok(())
            }
            TokKind::Eof => Ok(()),
            _ => {
                self.bump()?;
                Ok(())
            }
        }
    }

    fn walk_template_expr(&mut self) -> Result<(), TsError> {
        self.enter_depth()?;
        self.bump()?; // TemplateHead
        loop {
            self.walk_expr(true)?;
            if self.cur.kind != TokKind::RBrace {
                self.leave_depth();
                return Ok(());
            }
            let brace_end = self.cur.span.end;
            self.prev_end = brace_end;
            self.lexer.set_pos(brace_end as usize);
            let tail = self.lexer.next_template_tail()?;
            self.cur = tail;
            match tail.kind {
                TokKind::TemplateTail => {
                    self.bump()?;
                    self.leave_depth();
                    return Ok(());
                }
                TokKind::TemplateMid => {
                    self.bump()?;
                }
                _ => {
                    self.leave_depth();
                    return Ok(());
                }
            }
        }
    }

    fn walk_object_literal(&mut self) -> Result<(), TsError> {
        self.enter_depth()?;
        self.expect(TokKind::LBrace)?;
        while self.cur.kind != TokKind::RBrace && self.cur.kind != TokKind::Eof {
            if self.eat(TokKind::Comma)? {
                continue;
            }
            if self.eat(TokKind::DotDotDot)? {
                self.walk_assign_expr(true)?;
                let _ = self.eat(TokKind::Comma)?;
                continue;
            }

            // Optional `async`, `*`, `get`, `set` method modifiers
            let prop_start = self.cur.span.start;
            if self.is_ident("async") {
                let cp = self.checkpoint();
                self.bump()?;
                if self.cur.line_before
                    || matches!(
                        self.cur.kind,
                        TokKind::Colon | TokKind::Comma | TokKind::RBrace | TokKind::LParen | TokKind::Lt | TokKind::Assign
                    )
                {
                    self.restore(cp);
                }
            }
            let _ = self.eat(TokKind::Star)?;
            if self.is_ident("get") || self.is_ident("set") {
                let cp = self.checkpoint();
                self.bump()?;
                if matches!(
                    self.cur.kind,
                    TokKind::Colon | TokKind::Comma | TokKind::RBrace | TokKind::LParen | TokKind::Lt | TokKind::Assign
                ) {
                    self.restore(cp);
                }
            }

            // Property key
            let key_start = self.cur.span.start;
            let key_name: Option<(u32, u32, bool)>;
            if self.cur.kind == TokKind::LBracket {
                key_name = None;
                self.bump()?;
                self.walk_expr(true)?;
                let _ = self.eat(TokKind::RBracket)?;
            } else if self.cur.kind != TokKind::Eof {
                let unquote = self.cur.kind == TokKind::Str;
                let ktok = self.bump()?;
                key_name = Some((ktok.span.start, ktok.span.end, unquote));
            } else {
                key_name = None;
            }

            // Method `{ foo<T>(x: T): R { ... } }`
            if self.cur.kind == TokKind::Lt || self.cur.kind == TokKind::LParen {
                if self.cur.kind == TokKind::Lt {
                    let start = self.cur.span.start as usize;
                    let end = self.consume_type_params()?;
                    self.patches.blank(start, end);
                }
                let raw_params = self.walk_param_list(false)?;
                let ret_ty_span = if self.cur.kind == TokKind::Colon {
                    let colon_start = self.cur.span.start as usize;
                    self.bump()?;
                    let ty_start = self.cur.span.start as usize;
                    let end = self.consume_return_type()?;
                    self.patches.blank(colon_start, end);
                    Some((ty_start, end))
                } else {
                    None
                };
                if self.cur.kind == TokKind::LBrace {
                    if raw_params.has_ts_annotation || ret_ty_span.is_some() {
                        let name = key_name.map(|(s, e, u)| extract_key_name(self.src, s, e, u));
                        let return_ty = ret_ty_span
                            .map(|(s, e)| parse_type_ref(&self.src[s..e]))
                            .unwrap_or(TsTypeRef::Unknown);
                        self.type_table.functions.push(TsFnHint {
                            name,
                            owner_class: None,
                            exec_offset: prop_start,
                            params: raw_params.to_ts_params(self.src),
                            return_ty,
                        });
                        self.type_table.push_alt_offset(key_start, prop_start);
                    }
                    self.walk_block()?;
                }
            } else if self.eat(TokKind::Colon)? {
                self.walk_assign_expr(true)?;
            } else if self.eat(TokKind::Assign)? {
                // Shorthand cover initialized name `{ a = 1 }` (destructuring pattern)
                self.walk_assign_expr(true)?;
            }

            if !self.eat(TokKind::Comma)? {
                break;
            }
        }
        let _ = self.eat(TokKind::RBrace)?;
        self.leave_depth();
        Ok(())
    }
}

// ==================== Helpers ====================

fn extract_key_name(src: &str, start: u32, end: u32, unquote: bool) -> String {
    let raw = &src[start as usize..end as usize];
    if unquote && raw.len() >= 2 {
        raw[1..raw.len() - 1].to_owned()
    } else {
        raw.to_owned()
    }
}

fn extract_simple_base_ident(slice: &str) -> Option<&str> {
    let mut lex = Lexer::new(slice);
    let first = lex.next_type_token().ok()?;
    if first.kind != TokKind::Ident || first.escaped {
        return None;
    }
    let next = lex.next_type_token().ok()?;
    if matches!(next.kind, TokKind::Eof | TokKind::Lt) {
        Some(first.text(slice))
    } else {
        None
    }
}

fn build_param_prop_pieces(param_props: &[ParamProp], needs_leading_semi: bool) -> Vec<ReplacePiece> {
    let mut pieces = Vec::with_capacity(param_props.len() + 1);
    if needs_leading_semi {
        pieces.push(ReplacePiece::Synthetic {
            text: ";".to_owned(),
            anchor: param_props[0].span,
        });
    }
    for p in param_props {
        pieces.push(ReplacePiece::Synthetic {
            text: format!("this.{0}={0};", p.name),
            anchor: p.span,
        });
    }
    pieces
}

/// Returns true if a statement slice contains a `super(...)` call belonging to the current
/// constructor (ignoring nested `class` declarations/expressions).
fn slice_has_direct_super_call(slice: &str) -> bool {
    let mut lex = Lexer::new(slice);
    let mut class_brace_depths: Vec<u32> = Vec::new();
    let mut brace_depth = 0u32;
    let mut expect_class_body = false;

    loop {
        let Ok(tok) = lex.next_token() else {
            return false;
        };
        match tok.kind {
            TokKind::Eof => return false,
            TokKind::Class => {
                expect_class_body = true;
            }
            TokKind::LBrace => {
                brace_depth += 1;
                if expect_class_body {
                    class_brace_depths.push(brace_depth);
                    expect_class_body = false;
                }
            }
            TokKind::RBrace => {
                if class_brace_depths.last() == Some(&brace_depth) {
                    class_brace_depths.pop();
                }
                brace_depth = brace_depth.saturating_sub(1);
            }
            TokKind::Super if class_brace_depths.is_empty() => {
                let Ok(next) = lex.next_token() else {
                    return false;
                };
                if next.kind == TokKind::LParen {
                    return true;
                }
            }
            _ => {}
        }
    }
}

#[inline]
fn is_binding_ident(k: TokKind) -> bool {
    matches!(
        k,
        TokKind::Ident | TokKind::Let | TokKind::Yield | TokKind::Await
    )
}

#[inline]
fn is_assign_op(k: TokKind) -> bool {
    matches!(
        k,
        TokKind::Assign
            | TokKind::PlusAssign
            | TokKind::MinusAssign
            | TokKind::StarAssign
            | TokKind::SlashAssign
            | TokKind::PercentAssign
            | TokKind::StarStarAssign
            | TokKind::ShlAssign
            | TokKind::ShrAssign
            | TokKind::UshrAssign
            | TokKind::AmpAssign
            | TokKind::PipeAssign
            | TokKind::CaretAssign
            | TokKind::AndAssign
            | TokKind::OrAssign
            | TokKind::NullishAssign
    )
}

#[inline]
fn binary_prec(k: TokKind, allow_in: bool) -> Option<u8> {
    match k {
        TokKind::Nullish | TokKind::Or => Some(1),
        TokKind::And => Some(2),
        TokKind::Pipe => Some(3),
        TokKind::Caret => Some(4),
        TokKind::Amp => Some(5),
        TokKind::EqEq | TokKind::NotEq | TokKind::StrictEq | TokKind::StrictNotEq => Some(6),
        TokKind::Lt | TokKind::Lte | TokKind::Gt | TokKind::Gte | TokKind::Instanceof => Some(7),
        TokKind::In if allow_in => Some(7),
        TokKind::Shl | TokKind::Shr | TokKind::Ushr => Some(8),
        TokKind::Plus | TokKind::Minus => Some(9),
        TokKind::Star | TokKind::Slash | TokKind::Percent => Some(10),
        TokKind::StarStar => Some(11),
        _ => None,
    }
}

fn escape_js_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            _ => out.push(ch),
        }
    }
    out
}

fn format_enum_num(v: f64) -> String {
    if v.fract() == 0.0 && v.abs() < 9_007_199_254_740_992.0 {
        format!("{}", v as i64)
    } else {
        format!("{v}")
    }
}

fn is_simple_string_literal(s: &str) -> bool {
    let mut lex = Lexer::new(s);
    let Ok(t1) = lex.next_token() else {
        return false;
    };
    if !matches!(t1.kind, TokKind::Str | TokKind::TemplateNoSub) {
        return false;
    }
    matches!(lex.next_token().map(|t| t.kind), Ok(TokKind::Eof))
}

#[derive(Clone)]
enum EnumConstVal {
    Num(f64),
    #[allow(dead_code)]
    Str(String),
}

/// Evaluate pure constant numeric enum expressions (literals, unary `+`/`-`/`~`,
/// binary `+`/`-`/`*`/`/`/`%`/`<<`/`>>`/`>>>`/`&`/`|`/`^`, parens, and previous
/// numeric enum member references) so auto-increment and bitflags match `tsc` exactly.
fn eval_const_enum_expr(
    src: &str,
    enum_name: &str,
    env: &HashMap<String, EnumConstVal>,
) -> Option<f64> {
    let mut lex = Lexer::new(src);
    let mut toks = Vec::new();
    loop {
        let t = lex.next_token().ok()?;
        if t.kind == TokKind::Eof {
            break;
        }
        toks.push(t);
    }
    if toks.is_empty() {
        return None;
    }
    let mut pos = 0usize;
    let val = eval_ce_bitor(src, enum_name, &toks, &mut pos, env)?;
    if pos == toks.len() && val.is_finite() {
        Some(val)
    } else {
        None
    }
}

fn eval_ce_bitor(src: &str, enum_name: &str, toks: &[Token], pos: &mut usize, env: &HashMap<String, EnumConstVal>) -> Option<f64> {
    let mut lhs = eval_ce_bitxor(src, enum_name, toks, pos, env)?;
    while toks.get(*pos).map(|t| t.kind) == Some(TokKind::Pipe) {
        *pos += 1;
        let rhs = eval_ce_bitxor(src, enum_name, toks, pos, env)?;
        lhs = ((lhs as i64 as i32) | (rhs as i64 as i32)) as f64;
    }
    Some(lhs)
}

fn eval_ce_bitxor(src: &str, enum_name: &str, toks: &[Token], pos: &mut usize, env: &HashMap<String, EnumConstVal>) -> Option<f64> {
    let mut lhs = eval_ce_bitand(src, enum_name, toks, pos, env)?;
    while toks.get(*pos).map(|t| t.kind) == Some(TokKind::Caret) {
        *pos += 1;
        let rhs = eval_ce_bitand(src, enum_name, toks, pos, env)?;
        lhs = ((lhs as i64 as i32) ^ (rhs as i64 as i32)) as f64;
    }
    Some(lhs)
}

fn eval_ce_bitand(src: &str, enum_name: &str, toks: &[Token], pos: &mut usize, env: &HashMap<String, EnumConstVal>) -> Option<f64> {
    let mut lhs = eval_ce_shift(src, enum_name, toks, pos, env)?;
    while toks.get(*pos).map(|t| t.kind) == Some(TokKind::Amp) {
        *pos += 1;
        let rhs = eval_ce_shift(src, enum_name, toks, pos, env)?;
        lhs = ((lhs as i64 as i32) & (rhs as i64 as i32)) as f64;
    }
    Some(lhs)
}

fn eval_ce_shift(src: &str, enum_name: &str, toks: &[Token], pos: &mut usize, env: &HashMap<String, EnumConstVal>) -> Option<f64> {
    let mut lhs = eval_ce_add(src, enum_name, toks, pos, env)?;
    while let Some(k) = toks.get(*pos).map(|t| t.kind) {
        match k {
            TokKind::Shl => {
                *pos += 1;
                let rhs = eval_ce_add(src, enum_name, toks, pos, env)?;
                lhs = ((lhs as i64 as i32).wrapping_shl((rhs as i64 as u32) & 31)) as f64;
            }
            TokKind::Shr => {
                *pos += 1;
                let rhs = eval_ce_add(src, enum_name, toks, pos, env)?;
                lhs = ((lhs as i64 as i32).wrapping_shr((rhs as i64 as u32) & 31)) as f64;
            }
            TokKind::Ushr => {
                *pos += 1;
                let rhs = eval_ce_add(src, enum_name, toks, pos, env)?;
                lhs = ((lhs as i64 as u32).wrapping_shr((rhs as i64 as u32) & 31)) as f64;
            }
            _ => break,
        }
    }
    Some(lhs)
}

fn eval_ce_add(src: &str, enum_name: &str, toks: &[Token], pos: &mut usize, env: &HashMap<String, EnumConstVal>) -> Option<f64> {
    let mut lhs = eval_ce_mul(src, enum_name, toks, pos, env)?;
    while let Some(k) = toks.get(*pos).map(|t| t.kind) {
        match k {
            TokKind::Plus => {
                *pos += 1;
                lhs += eval_ce_mul(src, enum_name, toks, pos, env)?;
            }
            TokKind::Minus => {
                *pos += 1;
                lhs -= eval_ce_mul(src, enum_name, toks, pos, env)?;
            }
            _ => break,
        }
    }
    Some(lhs)
}

fn eval_ce_mul(src: &str, enum_name: &str, toks: &[Token], pos: &mut usize, env: &HashMap<String, EnumConstVal>) -> Option<f64> {
    let mut lhs = eval_ce_unary(src, enum_name, toks, pos, env)?;
    while let Some(k) = toks.get(*pos).map(|t| t.kind) {
        match k {
            TokKind::Star => {
                *pos += 1;
                lhs *= eval_ce_unary(src, enum_name, toks, pos, env)?;
            }
            TokKind::Slash => {
                *pos += 1;
                lhs /= eval_ce_unary(src, enum_name, toks, pos, env)?;
            }
            TokKind::Percent => {
                *pos += 1;
                lhs %= eval_ce_unary(src, enum_name, toks, pos, env)?;
            }
            _ => break,
        }
    }
    Some(lhs)
}

fn eval_ce_unary(src: &str, enum_name: &str, toks: &[Token], pos: &mut usize, env: &HashMap<String, EnumConstVal>) -> Option<f64> {
    match toks.get(*pos)?.kind {
        TokKind::Plus => {
            *pos += 1;
            eval_ce_unary(src, enum_name, toks, pos, env)
        }
        TokKind::Minus => {
            *pos += 1;
            Some(-eval_ce_unary(src, enum_name, toks, pos, env)?)
        }
        TokKind::Tilde => {
            *pos += 1;
            let v = eval_ce_unary(src, enum_name, toks, pos, env)?;
            Some((!(v as i64 as i32)) as f64)
        }
        TokKind::LParen => {
            *pos += 1;
            let v = eval_ce_bitor(src, enum_name, toks, pos, env)?;
            if toks.get(*pos)?.kind != TokKind::RParen {
                return None;
            }
            *pos += 1;
            Some(v)
        }
        TokKind::Number => {
            let txt = toks[*pos].text(src).replace('_', "");
            *pos += 1;
            if txt.ends_with('n') {
                return None;
            }
            if let Some(hex) = txt.strip_prefix("0x").or_else(|| txt.strip_prefix("0X")) {
                u64::from_str_radix(hex, 16).ok().map(|u| u as f64)
            } else if let Some(bin) = txt.strip_prefix("0b").or_else(|| txt.strip_prefix("0B")) {
                u64::from_str_radix(bin, 2).ok().map(|u| u as f64)
            } else if let Some(oct) = txt.strip_prefix("0o").or_else(|| txt.strip_prefix("0O")) {
                u64::from_str_radix(oct, 8).ok().map(|u| u as f64)
            } else {
                txt.parse::<f64>().ok()
            }
        }
        TokKind::Ident => {
            let name = toks[*pos].text(src);
            *pos += 1;
            if name == enum_name && toks.get(*pos).map(|t| t.kind) == Some(TokKind::Dot) {
                if let Some(member_tok) = toks.get(*pos + 1) {
                    if is_type_ident_or_keyword(member_tok.kind) {
                        *pos += 2;
                        let mname = member_tok.text(src);
                        return match env.get(mname) {
                            Some(EnumConstVal::Num(n)) => Some(*n),
                            _ => None,
                        };
                    }
                }
            }
            match env.get(name) {
                Some(EnumConstVal::Num(n)) => Some(*n),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Scope-aware rewrite of unshadowed previous enum member references inside non-constant
/// enum initializers (e.g. `enum E { A = 1, B = fn(A) }` -> `fn(E["A"])`, while respecting
/// `enum E { A = 1, B = (() => { const A = 40; return A + 2; })() }` without breaking shadowing!).
fn rewrite_enum_member_refs(
    _orig_slice: &str,
    _expr_orig_start: usize,
    pieces: Vec<ReplacePiece>,
    enum_name: &str,
    prev_members: &HashSet<String>,
) -> Vec<ReplacePiece> {
    if prev_members.is_empty() {
        return pieces;
    }
    // Only rewrite simple single-piece aligned expressions (covers 99.9% of enum initializers)
    if pieces.len() != 1 {
        return pieces;
    }
    let ReplacePiece::Aligned { text, orig_start } = &pieces[0] else {
        return pieces;
    };

    let mut lex = Lexer::new(text);
    let mut toks = Vec::new();
    loop {
        let Ok(t) = lex.next_token() else {
            return pieces;
        };
        if t.kind == TokKind::Eof {
            break;
        }
        toks.push(t);
    }

    // Track shadowed identifiers per nested `{ ... }` / function parameter scope!
    let mut scopes: Vec<HashSet<String>> = vec![HashSet::new()];
    let mut replacements: Vec<(usize, usize, String, TsSpan)> = Vec::new();

    let mut i = 0usize;
    while i < toks.len() {
        let tok = toks[i];
        match tok.kind {
            TokKind::LBrace => {
                scopes.push(HashSet::new());
            }
            TokKind::RBrace => {
                if scopes.len() > 1 {
                    scopes.pop();
                }
            }
            TokKind::Var | TokKind::Let | TokKind::Const => {
                if let Some(next) = toks.get(i + 1) {
                    if next.kind == TokKind::Ident {
                        if let Some(s) = scopes.last_mut() {
                            s.insert(next.text(text).to_owned());
                        }
                    }
                }
            }
            TokKind::Function => {
                if let Some(next) = toks.get(i + 1) {
                    if next.kind == TokKind::Ident {
                        if let Some(s) = scopes.last_mut() {
                            s.insert(next.text(text).to_owned());
                        }
                    }
                }
                // Record simple parameter names into a scope pushed right before `{`
                if let Some(lp) = (i + 1..toks.len()).find(|&k| toks[k].kind == TokKind::LParen) {
                    if let Some(rp) = (lp + 1..toks.len()).find(|&k| toks[k].kind == TokKind::RParen)
                    {
                        for t in &toks[lp + 1..rp] {
                            if t.kind == TokKind::Ident {
                                if let Some(s) = scopes.last_mut() {
                                    s.insert(t.text(text).to_owned());
                                }
                            }
                        }
                    }
                }
            }
            TokKind::Ident => {
                let name = tok.text(text);
                // Check arrow param shadowing: `A => ...` or `(A, B) => ...`
                if toks.get(i + 1).map(|t| t.kind) == Some(TokKind::Arrow) {
                    if let Some(s) = scopes.last_mut() {
                        s.insert(name.to_owned());
                    }
                    i += 1;
                    continue;
                }
                if prev_members.contains(name) {
                    let prev_kind = i.checked_sub(1).map(|p| toks[p].kind);
                    let next_kind = toks.get(i + 1).map(|t| t.kind);
                    let is_prop_access =
                        matches!(prev_kind, Some(TokKind::Dot | TokKind::QuestionDot));
                    let is_decl = matches!(
                        prev_kind,
                        Some(TokKind::Var | TokKind::Let | TokKind::Const | TokKind::Function)
                    );
                    let is_obj_key = next_kind == Some(TokKind::Colon);
                    let is_shadowed = scopes.iter().any(|s| s.contains(name));
                    if !is_prop_access && !is_decl && !is_obj_key && !is_shadowed {
                        let s = tok.span.start as usize;
                        let e = tok.span.end as usize;
                        let anchor = TsSpan::new(orig_start + tok.span.start, orig_start + tok.span.end);
                        replacements.push((
                            s,
                            e,
                            format!("{enum_name}[\"{}\"]", escape_js_string(name)),
                            anchor,
                        ));
                    }
                }
            }
            _ => {}
        }
        i += 1;
    }

    if replacements.is_empty() {
        return pieces;
    }

    let mut out = Vec::with_capacity(replacements.len() * 2 + 1);
    let mut cur = 0usize;
    for (s, e, rep, anchor) in replacements {
        if s > cur {
            out.push(ReplacePiece::Aligned {
                text: text[cur..s].to_owned(),
                orig_start: orig_start + cur as u32,
            });
        }
        out.push(ReplacePiece::Synthetic { text: rep, anchor });
        cur = e;
    }
    if cur < text.len() {
        out.push(ReplacePiece::Aligned {
            text: text[cur..].to_owned(),
            orig_start: orig_start + cur as u32,
        });
    }
    out
}

//! Structured TypeScript type-hint extraction data model (`TsTypeTable`).
//!
//! Populated in a single pass during [`crate::stripper::Stripper::run`] with zero heap
//! allocations on plain JavaScript inputs and zero regression to 1:1 byte-offset identity.
//! Downstream stages (`kodra-bytecode`, `kodra-jit`) consume these hints via O(log N)
//! offset lookup (`TsTypeTable::find_fn_at_offset`) for guarded unboxed execution.

use crate::lexer::{Lexer, TokKind, Token};
use crate::patch::{TsOffsetMapping, TsOffsetSegment};

const MAX_HINT_TYPE_DEPTH: u8 = 32;
const MAX_RESOLVE_DEPTH: u8 = 16;

/// Compact, sound static type hint extracted from a TypeScript type annotation.
///
/// Complex types (unions like `number | null`, intersections, non-array generics,
/// conditional/mapped/function/tuple types) conservatively collapse to [`TsTypeRef::Unknown`]
/// so runtime guards are never unsoundly specialized.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TsTypeRef {
    Unknown,
    Number,
    String,
    Boolean,
    Null,
    Undefined,
    Void,
    BigInt,
    Array(Box<TsTypeRef>),
    Named(String),
}

/// Property / field definition inside an `interface`, object `type` alias, or `class`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TsFieldDef {
    pub name: String,
    pub ty: TsTypeRef,
    pub optional: bool,
}

/// Named structural shape extracted from `interface Foo`, `type Foo = { ... }`,
/// or `class Foo { ... }` (including constructor parameter properties).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TsInterfaceDef {
    pub name: String,
    pub extends: Vec<String>,
    pub fields: Vec<TsFieldDef>,
}

/// Formal parameter hint aligned 1:1 with runtime JavaScript parameters
/// (TypeScript fake `this: Ctx` parameters are excluded).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TsParamDef {
    pub name: String,
    pub ty: TsTypeRef,
    pub optional: bool,
    pub is_rest: bool,
}

/// Function, method, constructor, or arrow function type hint keyed by its byte offset
/// in the stripped executable JavaScript (`StripOutput::code`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TsFnHint {
    pub name: Option<String>,
    pub owner_class: Option<String>,
    /// Byte offset of the function / method / arrow start token in `StripOutput::code`,
    /// matching `kodra-parser` `Function::span.start` 1:1.
    pub exec_offset: u32,
    pub params: Vec<TsParamDef>,
    pub return_ty: TsTypeRef,
}

/// Compact table of TypeScript structural shapes, simple type aliases, and function
/// signature hints collected during a single `Stripper::run` pass.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TsTypeTable {
    /// Named shapes from `interface`, object-literal `type`, and `class` declarations.
    pub interfaces: Vec<TsInterfaceDef>,
    /// Simple non-object type aliases (`type Cents = number`, `type IDs = number[]`, etc.).
    pub type_aliases: Vec<(String, TsTypeRef)>,
    /// Typed functions, class methods, constructors, object methods, and typed arrows,
    /// sorted ascending by `exec_offset`.
    pub functions: Vec<TsFnHint>,
    /// Secondary start offsets (e.g. `export`, `async`, TS modifiers, method key after
    /// `static`/`get`/`set`, or `<T>` on generic arrows) mapped to canonical `exec_offset`.
    /// Sorted by `alt_offset` for exact O(log N) lookup without false matches on adjacent
    /// untyped functions.
    fn_alt_offsets: Vec<(u32, u32)>,
}

impl TsTypeTable {
    /// Returns `true` if no TypeScript interfaces, aliases, or function hints were extracted.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.interfaces.is_empty() && self.type_aliases.is_empty() && self.functions.is_empty()
    }

    /// Look up a named `interface`, object `type`, or `class` shape (following simple type
    /// aliases like `type MyCfg = TenantConfig` with a cycle guard).
    pub fn resolve_interface(&self, name: &str) -> Option<&TsInterfaceDef> {
        if let Some(iface) = self.interfaces.iter().find(|i| i.name == name) {
            return Some(iface);
        }
        let mut cur = name;
        for _ in 0..MAX_RESOLVE_DEPTH {
            let Some((_, target)) = self.type_aliases.iter().rev().find(|(k, _)| k == cur) else {
                break;
            };
            match target {
                TsTypeRef::Named(next) if next != cur => {
                    if let Some(iface) = self.interfaces.iter().find(|i| i.name == *next) {
                        return Some(iface);
                    }
                    cur = next.as_str();
                }
                _ => break,
            }
        }
        None
    }

    /// Resolve all fields of `name` including inherited fields along its `extends` chain.
    ///
    /// Parent fields appear before child fields; child fields with the same name override
    /// inherited definitions. Cycles and diamond inheritance are handled safely.
    pub fn resolve_flattened_fields(&self, name: &str) -> Vec<TsFieldDef> {
        let mut out = Vec::new();
        let mut visited: Vec<&str> = Vec::new();
        self.flatten_fields_inner(name, &mut visited, &mut out);
        out
    }

    fn flatten_fields_inner<'a>(
        &'a self,
        name: &'a str,
        visited: &mut Vec<&'a str>,
        out: &mut Vec<TsFieldDef>,
    ) {
        let Some(iface) = self.resolve_interface(name) else {
            return;
        };
        let canonical = iface.name.as_str();
        if visited.iter().any(|&v| v == canonical) || visited.len() >= MAX_RESOLVE_DEPTH as usize {
            return;
        }
        visited.push(canonical);
        for base in &iface.extends {
            self.flatten_fields_inner(base.as_str(), visited, out);
        }
        for field in &iface.fields {
            if let Some(existing) = out.iter_mut().find(|f| f.name == field.name) {
                *existing = field.clone();
            } else {
                out.push(field.clone());
            }
        }
    }

    /// Find the function/method/arrow hint matching `exec_offset` in `StripOutput::code`
    /// in O(log N) time.
    ///
    /// Matches exact `Function::span.start` offsets as well as prefix keyword offsets
    /// (`export`, `export default`, `async`, TS modifiers, or generic arrow `<T>`) recorded
    /// for that same function.
    pub fn find_fn_at_offset(&self, exec_offset: u32) -> Option<&TsFnHint> {
        if let Ok(idx) = self
            .functions
            .binary_search_by_key(&exec_offset, |f| f.exec_offset)
        {
            return Some(&self.functions[idx]);
        }
        if let Ok(alt_idx) = self
            .fn_alt_offsets
            .binary_search_by_key(&exec_offset, |&(alt, _)| alt)
        {
            let canonical = self.fn_alt_offsets[alt_idx].1;
            if let Ok(idx) = self
                .functions
                .binary_search_by_key(&canonical, |f| f.exec_offset)
            {
                return Some(&self.functions[idx]);
            }
        }
        None
    }

    /// Resolve simple type aliases (e.g. `type Cents = number`, `type Prices = Cents[]`)
    /// recursively with a cycle guard. Cyclic aliases safely collapse to [`TsTypeRef::Unknown`].
    pub fn resolve_type(&self, ty: &TsTypeRef) -> TsTypeRef {
        if self.type_aliases.is_empty() {
            return ty.clone();
        }
        let mut visited: Vec<&str> = Vec::new();
        self.resolve_type_inner(ty, &mut visited, 0)
    }

    fn resolve_type_inner<'a>(
        &'a self,
        ty: &'a TsTypeRef,
        visited: &mut Vec<&'a str>,
        depth: u8,
    ) -> TsTypeRef {
        if depth >= MAX_RESOLVE_DEPTH {
            return TsTypeRef::Unknown;
        }
        match ty {
            TsTypeRef::Named(name) => {
                if let Some((_, target)) = self.type_aliases.iter().rev().find(|(k, _)| k == name) {
                    if visited.iter().any(|&v| v == name.as_str()) {
                        return TsTypeRef::Unknown;
                    }
                    visited.push(name.as_str());
                    let resolved = self.resolve_type_inner(target, visited, depth + 1);
                    visited.pop();
                    resolved
                } else {
                    TsTypeRef::Named(name.clone())
                }
            }
            TsTypeRef::Array(inner) => {
                let resolved_inner = self.resolve_type_inner(inner, visited, depth + 1);
                TsTypeRef::Array(Box::new(resolved_inner))
            }
            other => other.clone(),
        }
    }

    // ==================== Internal Stripper Helpers ====================

    #[inline]
    pub(crate) fn checkpoint_lens(&self) -> (usize, usize, usize, usize) {
        (
            self.interfaces.len(),
            self.type_aliases.len(),
            self.functions.len(),
            self.fn_alt_offsets.len(),
        )
    }

    #[inline]
    pub(crate) fn rollback_lens(&mut self, lens: (usize, usize, usize, usize)) {
        self.interfaces.truncate(lens.0);
        self.type_aliases.truncate(lens.1);
        self.functions.truncate(lens.2);
        self.fn_alt_offsets.truncate(lens.3);
    }

    #[inline]
    pub(crate) fn push_alt_offset(&mut self, alt_offset: u32, canonical_offset: u32) {
        if alt_offset != canonical_offset {
            self.fn_alt_offsets.push((alt_offset, canonical_offset));
        }
    }

    /// Finalize table after `PatchBuilder::apply`: remap original offsets to executable JS
    /// offsets (when lowering shifted byte positions), sort function/alt tables for binary
    /// search, and merge duplicate TypeScript `interface` declarations.
    pub(crate) fn finalize(&mut self, segments: &[TsOffsetSegment], exec_len: u32) {
        if self.is_empty() {
            return;
        }

        if !segments.is_empty() {
            // Sort by original offset first so linear-segment cursor advances in O(N + S).
            self.functions.sort_by_key(|f| f.exec_offset);
            let mut seg_cursor = 0usize;
            for f in &mut self.functions {
                f.exec_offset = orig_to_exec_offset(segments, exec_len, f.exec_offset, &mut seg_cursor);
            }

            if !self.fn_alt_offsets.is_empty() {
                self.fn_alt_offsets.sort_by_key(|&(alt, _)| alt);
                let mut alt_cursor = 0usize;
                let mut canon_cursor = 0usize;
                for pair in &mut self.fn_alt_offsets {
                    pair.0 = orig_to_exec_offset(segments, exec_len, pair.0, &mut alt_cursor);
                    pair.1 = orig_to_exec_offset(segments, exec_len, pair.1, &mut canon_cursor);
                }
            }
        }

        self.functions.sort_by_key(|f| f.exec_offset);
        if !self.fn_alt_offsets.is_empty() {
            self.fn_alt_offsets.sort_by_key(|&(alt, _)| alt);
            self.fn_alt_offsets.dedup_by_key(|pair| pair.0);
        }

        merge_duplicate_interfaces(&mut self.interfaces);
    }
}

/// Map an original `.ts` byte offset to its corresponding byte offset in `StripOutput::code`
/// using the `Linear` segments produced by `PatchBuilder::apply`.
fn orig_to_exec_offset(
    segments: &[TsOffsetSegment],
    exec_len: u32,
    orig_offset: u32,
    cursor: &mut usize,
) -> u32 {
    let n = segments.len();
    // Advance monotonic cursor past Linear segments that end before `orig_offset`.
    while *cursor < n {
        let seg = segments[*cursor];
        if let TsOffsetMapping::Linear { orig_start } = seg.mapping {
            let next_exec = segments
                .get(*cursor + 1)
                .map(|s| s.exec_start)
                .unwrap_or(exec_len);
            let seg_len = next_exec.saturating_sub(seg.exec_start);
            let orig_end = orig_start.saturating_add(seg_len);
            if orig_offset >= orig_start && orig_offset < orig_end {
                return seg.exec_start + (orig_offset - orig_start);
            }
            if orig_end <= orig_offset {
                *cursor += 1;
                continue;
            }
            break;
        }
        *cursor += 1;
    }

    // Fallback scan if queried out of order (e.g. canonical offset for an alt offset).
    for i in 0..n {
        let seg = segments[i];
        if let TsOffsetMapping::Linear { orig_start } = seg.mapping {
            let next_exec = segments.get(i + 1).map(|s| s.exec_start).unwrap_or(exec_len);
            let seg_len = next_exec.saturating_sub(seg.exec_start);
            if orig_offset >= orig_start && orig_offset < orig_start.saturating_add(seg_len) {
                return seg.exec_start + (orig_offset - orig_start);
            }
        }
    }
    orig_offset
}

fn merge_duplicate_interfaces(interfaces: &mut Vec<TsInterfaceDef>) {
    let len = interfaces.len();
    if len <= 1 {
        return;
    }

    let has_dup = if len <= 32 {
        let mut dup = false;
        'outer: for i in 1..len {
            for j in 0..i {
                if interfaces[i].name == interfaces[j].name {
                    dup = true;
                    break 'outer;
                }
            }
        }
        dup
    } else {
        let mut seen = std::collections::HashSet::with_capacity(len);
        interfaces.iter().any(|d| !seen.insert(d.name.as_str()))
    };

    if !has_dup {
        return;
    }

    let old = std::mem::take(interfaces);
    for def in old {
        if let Some(existing) = interfaces.iter_mut().find(|d| d.name == def.name) {
            for ext in def.extends {
                if !existing.extends.contains(&ext) {
                    existing.extends.push(ext);
                }
            }
            for f in def.fields {
                if let Some(ef) = existing.fields.iter_mut().find(|x| x.name == f.name) {
                    *ef = f;
                } else {
                    existing.fields.push(f);
                }
            }
        } else {
            interfaces.push(def);
        }
    }
}

/// Parse a lightweight static [`TsTypeRef`] from an already-validated TypeScript type slice.
///
/// Recognizes primitives (`number`, `string`, `boolean`, `bigint`, `null`, `undefined`,
/// `void`), arrays (`T[]`, `readonly T[]`, `Array<T>`, `ReadonlyArray<T>`), parenthesized
/// simple types, and simple named identifiers (`Named(ident)`).
///
/// Unions (`number | null`, `number | string[]`), intersections, non-array generics
/// (`Map<K, V>`, `Promise<T>`, `Record<K, V>`), tuples, object/function/conditional types,
/// and `any`/`unknown`/`never`/`object`/`symbol` always return [`TsTypeRef::Unknown`].
pub fn parse_type_ref(slice: &str) -> TsTypeRef {
    let trimmed = slice.trim();
    if trimmed.is_empty() {
        return TsTypeRef::Unknown;
    }

    // Ultra-fast ASCII fast path (zero allocations, zero lexer setup).
    match trimmed {
        "number" => return TsTypeRef::Number,
        "string" => return TsTypeRef::String,
        "boolean" => return TsTypeRef::Boolean,
        "bigint" => return TsTypeRef::BigInt,
        "null" => return TsTypeRef::Null,
        "undefined" => return TsTypeRef::Undefined,
        "void" => return TsTypeRef::Void,
        "any" | "unknown" | "never" | "object" | "symbol" | "this" => return TsTypeRef::Unknown,
        _ => {}
    }

    parse_type_ref_depth(trimmed, 0)
}

fn parse_type_ref_depth(src: &str, depth: u8) -> TsTypeRef {
    if depth >= MAX_HINT_TYPE_DEPTH {
        return TsTypeRef::Unknown;
    }

    let mut lex = Lexer::new(src);
    let Ok(first) = lex.next_type_token() else {
        return TsTypeRef::Unknown;
    };
    if first.kind == TokKind::Eof {
        return TsTypeRef::Unknown;
    }

    let mut had_readonly = false;
    let tok = if first.kind == TokKind::Ident && !first.escaped && first.text(src) == "readonly" {
        let Ok(next) = lex.next_type_token() else {
            return TsTypeRef::Unknown;
        };
        if next.kind == TokKind::Eof {
            return TsTypeRef::Unknown;
        }
        had_readonly = true;
        next
    } else {
        first
    };

    let (mut base, mut next) = match tok.kind {
        TokKind::Null => {
            let Ok(n) = lex.next_type_token() else {
                return TsTypeRef::Unknown;
            };
            (TsTypeRef::Null, n)
        }
        TokKind::Void => {
            let Ok(n) = lex.next_type_token() else {
                return TsTypeRef::Unknown;
            };
            (TsTypeRef::Void, n)
        }
        TokKind::LParen => {
            let inner_start = tok.span.end as usize;
            let Some((inner_end, after_rparen)) =
                scan_balanced_delim(&mut lex, TokKind::LParen, TokKind::RParen)
            else {
                return TsTypeRef::Unknown;
            };
            if after_rparen.kind == TokKind::Arrow {
                return TsTypeRef::Unknown;
            }
            let inner = parse_type_ref_depth(&src[inner_start..inner_end], depth + 1);
            (inner, after_rparen)
        }
        TokKind::Ident => {
            let name = tok.text(src);
            let Ok(mut n) = lex.next_type_token() else {
                return TsTypeRef::Unknown;
            };
            if n.kind == TokKind::Dot {
                // Qualified name `A.B` -> Unknown base (still allow postfix `[]` for `A.B[]`).
                while n.kind == TokKind::Dot {
                    let Ok(seg) = lex.next_type_token() else {
                        return TsTypeRef::Unknown;
                    };
                    if seg.kind == TokKind::Eof {
                        return TsTypeRef::Unknown;
                    }
                    let Ok(after_seg) = lex.next_type_token() else {
                        return TsTypeRef::Unknown;
                    };
                    n = after_seg;
                }
                if n.kind == TokKind::Lt {
                    let Some((_, _, after_gt)) = scan_balanced_angles_checked(&mut lex) else {
                        return TsTypeRef::Unknown;
                    };
                    n = after_gt;
                }
                (TsTypeRef::Unknown, n)
            } else if n.kind == TokKind::Lt {
                // Generic instantiation `Name<...>`.
                let inner_start = n.span.end as usize;
                let Some((inner_end, has_top_comma, after_gt)) =
                    scan_balanced_angles_checked(&mut lex)
                else {
                    return TsTypeRef::Unknown;
                };
                if !tok.escaped && (name == "Array" || name == "ReadonlyArray") && !has_top_comma {
                    let inner_slice = src[inner_start..inner_end].trim();
                    if inner_slice.is_empty() {
                        return TsTypeRef::Unknown;
                    }
                    let elem = parse_type_ref_depth(inner_slice, depth + 1);
                    (TsTypeRef::Array(Box::new(elem)), after_gt)
                } else {
                    (TsTypeRef::Unknown, after_gt)
                }
            } else {
                let ty = if tok.escaped {
                    TsTypeRef::Unknown
                } else {
                    match name {
                        "number" => TsTypeRef::Number,
                        "string" => TsTypeRef::String,
                        "boolean" => TsTypeRef::Boolean,
                        "bigint" => TsTypeRef::BigInt,
                        "undefined" => TsTypeRef::Undefined,
                        "any" | "unknown" | "never" | "object" | "symbol" => TsTypeRef::Unknown,
                        _ => TsTypeRef::Named(name.to_owned()),
                    }
                };
                (ty, n)
            }
        }
        TokKind::LBracket => {
            let Some((_, after)) =
                scan_balanced_delim(&mut lex, TokKind::LBracket, TokKind::RBracket)
            else {
                return TsTypeRef::Unknown;
            };
            (TsTypeRef::Unknown, after)
        }
        TokKind::LBrace => {
            let Some((_, after)) = scan_balanced_delim(&mut lex, TokKind::LBrace, TokKind::RBrace)
            else {
                return TsTypeRef::Unknown;
            };
            (TsTypeRef::Unknown, after)
        }
        _ => return TsTypeRef::Unknown,
    };

    // Postfix `T[]` (array) or `T[K]` (indexed access -> Unknown base).
    while next.kind == TokKind::LBracket {
        let Ok(inside) = lex.next_type_token() else {
            return TsTypeRef::Unknown;
        };
        if inside.kind == TokKind::RBracket {
            base = TsTypeRef::Array(Box::new(base));
            let Ok(after) = lex.next_type_token() else {
                return TsTypeRef::Unknown;
            };
            next = after;
        } else {
            let Some(after) = scan_to_matching_rbracket(&mut lex, inside) else {
                return TsTypeRef::Unknown;
            };
            base = TsTypeRef::Unknown;
            next = after;
        }
    }

    // Must consume the entire slice: any trailing `|`, `&`, `=>`, `extends`, `?`, `is`, etc. -> Unknown!
    if next.kind != TokKind::Eof {
        return TsTypeRef::Unknown;
    }

    // `readonly` prefix is only valid on Array types (tuples already resolved to Unknown).
    if had_readonly && !matches!(base, TsTypeRef::Array(_)) {
        return TsTypeRef::Unknown;
    }

    base
}

fn scan_balanced_delim(
    lex: &mut Lexer<'_>,
    open: TokKind,
    close: TokKind,
) -> Option<(usize, Token)> {
    let mut depth = 1u32;
    loop {
        let tok = lex.next_type_token().ok()?;
        match tok.kind {
            TokKind::Eof => return None,
            TokKind::TemplateHead => skip_template_in_type(lex, 0)?,
            k if k == open => depth += 1,
            k if k == close => {
                depth -= 1;
                if depth == 0 {
                    let inner_end = tok.span.start as usize;
                    let after = lex.next_type_token().ok()?;
                    return Some((inner_end, after));
                }
            }
            _ => {}
        }
    }
}

fn scan_to_matching_rbracket(lex: &mut Lexer<'_>, first_inside: Token) -> Option<Token> {
    let mut depth = 1u32;
    let mut tok = first_inside;
    loop {
        match tok.kind {
            TokKind::Eof => return None,
            TokKind::TemplateHead => skip_template_in_type(lex, 0)?,
            TokKind::LBracket => depth += 1,
            TokKind::RBracket => {
                depth -= 1;
                if depth == 0 {
                    return lex.next_type_token().ok();
                }
            }
            _ => {}
        }
        tok = lex.next_type_token().ok()?;
    }
}

fn scan_balanced_angles_checked(lex: &mut Lexer<'_>) -> Option<(usize, bool, Token)> {
    let mut angle_depth = 1u32;
    let mut paren_depth = 0u32;
    let mut bracket_depth = 0u32;
    let mut brace_depth = 0u32;
    let mut has_top_comma = false;

    loop {
        let tok = lex.next_type_token().ok()?;
        match tok.kind {
            TokKind::Eof => return None,
            TokKind::TemplateHead => skip_template_in_type(lex, 0)?,
            TokKind::LParen => paren_depth += 1,
            TokKind::RParen => paren_depth = paren_depth.saturating_sub(1),
            TokKind::LBracket => bracket_depth += 1,
            TokKind::RBracket => bracket_depth = bracket_depth.saturating_sub(1),
            TokKind::LBrace => brace_depth += 1,
            TokKind::RBrace => brace_depth = brace_depth.saturating_sub(1),
            TokKind::Lt if paren_depth == 0 && bracket_depth == 0 && brace_depth == 0 => {
                angle_depth += 1;
            }
            TokKind::Gt if paren_depth == 0 && bracket_depth == 0 && brace_depth == 0 => {
                angle_depth -= 1;
                if angle_depth == 0 {
                    let inner_end = tok.span.start as usize;
                    let after = lex.next_type_token().ok()?;
                    return Some((inner_end, has_top_comma, after));
                }
            }
            TokKind::Comma
                if angle_depth == 1
                    && paren_depth == 0
                    && bracket_depth == 0
                    && brace_depth == 0 =>
            {
                has_top_comma = true;
            }
            _ => {}
        }
    }
}

fn skip_template_in_type(lex: &mut Lexer<'_>, depth: u8) -> Option<()> {
    if depth >= MAX_HINT_TYPE_DEPTH {
        return None;
    }
    loop {
        let mut brace_depth = 0u32;
        loop {
            let tok = lex.next_type_token().ok()?;
            match tok.kind {
                TokKind::Eof => return None,
                TokKind::LBrace => brace_depth += 1,
                TokKind::RBrace => {
                    if brace_depth == 0 {
                        lex.set_pos(tok.span.end as usize);
                        break;
                    }
                    brace_depth -= 1;
                }
                TokKind::TemplateHead => skip_template_in_type(lex, depth + 1)?,
                _ => {}
            }
        }
        let tail = lex.next_template_tail().ok()?;
        match tail.kind {
            TokKind::TemplateTail => return Some(()),
            TokKind::TemplateMid => continue,
            _ => return None,
        }
    }
}

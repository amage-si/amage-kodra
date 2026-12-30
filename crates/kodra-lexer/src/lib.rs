use kodra_ast::{Atom, Interner, Span};
use std::collections::HashSet;

#[derive(Debug, Clone, PartialEq)]
pub enum TokenKind {
    Eof,
    // Literals
    Int(i32),
    Float(f64),
    BigInt(Box<str>),
    Str(Box<str>),
    TemplateNoSub(Box<str>),
    TemplateHead(Box<str>),
    TemplateMid(Box<str>),
    TemplateTail(Box<str>),
    RegExp(Box<str>, Box<str>),
    Ident(Atom),
    PrivateIdent(Atom),

    // Keywords
    Await,
    Break,
    Case,
    Catch,
    Class,
    Const,
    Continue,
    Debugger,
    Default,
    Delete,
    Do,
    Else,
    Export,
    Extends,
    False,
    Finally,
    For,
    Function,
    If,
    Import,
    In,
    Instanceof,
    Let,
    New,
    Null,
    Return,
    Super,
    Switch,
    This,
    Throw,
    True,
    Try,
    Typeof,
    Var,
    Void,
    While,
    With,
    Yield,

    // Contextual keywords are lexed as Ident; parser checks atom/str.

    // Punctuation & Operators
    LParen,        // (
    RParen,        // )
    LBrace,        // {
    RBrace,        // }
    LBracket,      // [
    RBracket,      // ]
    Dot,           // .
    DotDotDot,     // ...
    Semi,          // ;
    Comma,         // ,
    Colon,         // :
    Question,      // ?
    QuestionDot,   // ?.
    Nullish,       // ??
    NullishAssign, // ??=
    Arrow,         // =>

    Plus,          // +
    Minus,         // -
    Star,          // *
    Slash,         // /
    Percent,       // %
    StarStar,      // **
    PlusPlus,      // ++
    MinusMinus,    // --

    Lt,            // <
    Lte,           // <=
    Gt,            // >
    Gte,           // >=
    EqEq,          // ==
    NotEq,         // !=
    StrictEq,      // ===
    StrictNotEq,   // !==

    Shl,           // <<
    Shr,           // >>
    Ushr,          // >>>
    Amp,           // &
    Pipe,          // |
    Caret,         // ^
    Tilde,         // ~
    Bang,          // !
    And,           // &&
    Or,            // ||

    Assign,        // =
    PlusAssign,    // +=
    MinusAssign,   // -=
    StarAssign,    // *=
    SlashAssign,   // /=
    PercentAssign, // %=
    StarStarAssign,// **=
    ShlAssign,     // <<=
    ShrAssign,     // >>=
    UshrAssign,    // >>>=
    AmpAssign,     // &=
    PipeAssign,    // |=
    CaretAssign,   // ^=
    AndAssign,     // &&=
    OrAssign,      // ||=
}

#[derive(Debug, Clone)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
    pub line_before: bool,
    pub escaped: bool,
    pub legacy_octal: bool,
    pub has_lone_surrogate: bool,
}

#[derive(Debug, Clone)]
pub struct LexError {
    pub message: String,
    pub span: Span,
}

impl std::fmt::Display for LexError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SyntaxError at {}..{}: {}", self.span.start, self.span.end, self.message)
    }
}

impl std::error::Error for LexError {}

pub struct Lexer<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    initial_pos: usize,
    is_module: bool,
    pub line_before: bool,
    last_template_raw: Box<str>,
    last_template_invalid_escape: bool,
}

impl<'a> Lexer<'a> {
    pub fn new(src: &'a str) -> Self {
        Self::new_with_mode(src, false)
    }

    pub fn new_module(src: &'a str) -> Self {
        Self::new_with_mode(src, true)
    }

    fn new_with_mode(src: &'a str, is_module: bool) -> Self {
        let mut pos = 0;
        let bytes = src.as_bytes();
        // Skip optional UTF-8 BOM or Unix hashbang (`#!...`) at start of source (ES2023).
        if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
            pos = 3;
        }
        if bytes[pos..].starts_with(b"#!") {
            while pos < bytes.len() && bytes[pos] != b'\n' && bytes[pos] != b'\r' {
                if bytes[pos] == 0xE2
                    && pos + 2 < bytes.len()
                    && bytes[pos + 1] == 0x80
                    && (bytes[pos + 2] == 0xA8 || bytes[pos + 2] == 0xA9)
                {
                    break;
                }
                pos += 1;
            }
        }
        Self {
            src,
            bytes,
            pos,
            initial_pos: pos,
            is_module,
            line_before: false,
            last_template_raw: Box::from(""),
            last_template_invalid_escape: false,
        }
    }

    #[inline]
    pub fn last_template_raw(&self) -> &str {
        &self.last_template_raw
    }

    #[inline]
    pub fn last_template_invalid_escape(&self) -> bool {
        self.last_template_invalid_escape
    }

    #[inline]
    pub fn pos(&self) -> usize {
        self.pos
    }

    #[inline]
    pub fn set_pos(&mut self, pos: usize) {
        self.pos = pos;
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    #[inline]
    fn peek2(&self) -> Option<u8> {
        self.bytes.get(self.pos + 1).copied()
    }

    #[inline]
    fn peek3(&self) -> Option<u8> {
        self.bytes.get(self.pos + 2).copied()
    }

    fn skip_single_line_comment(&mut self) {
        let len = self.bytes.len();
        while self.pos < len && self.bytes[self.pos] != b'\n' && self.bytes[self.pos] != b'\r' {
            if self.bytes[self.pos] == 0xE2
                && self.pos + 2 < len
                && self.bytes[self.pos + 1] == 0x80
                && (self.bytes[self.pos + 2] == 0xA8 || self.bytes[self.pos + 2] == 0xA9)
            {
                break;
            }
            self.pos += 1;
        }
    }

    fn skip_ws_and_comments(&mut self) -> Result<(), LexError> {
        self.line_before = false;
        let at_bof = self.pos == self.initial_pos;
        let len = self.bytes.len();
        while self.pos < len {
            let b = self.bytes[self.pos];
            match b {
                b' ' | b'\t' | 0x0B | 0x0C => {
                    self.pos += 1;
                }
                b'\n' | b'\r' => {
                    self.line_before = true;
                    self.pos += 1;
                }
                b'/' => {
                    if self.pos + 1 < len && self.bytes[self.pos + 1] == b'/' {
                        self.pos += 2;
                        self.skip_single_line_comment();
                    } else if self.pos + 1 < len && self.bytes[self.pos + 1] == b'*' {
                        let start = self.pos as u32;
                        self.pos += 2;
                        let mut closed = false;
                        while self.pos + 1 < len {
                            let c = self.bytes[self.pos];
                            if c == b'\n' || c == b'\r' {
                                self.line_before = true;
                            } else if c == 0xE2
                                && self.pos + 2 < len
                                && self.bytes[self.pos + 1] == 0x80
                                && (self.bytes[self.pos + 2] == 0xA8
                                    || self.bytes[self.pos + 2] == 0xA9)
                            {
                                self.line_before = true;
                            }
                            if c == b'*' && self.bytes[self.pos + 1] == b'/' {
                                self.pos += 2;
                                closed = true;
                                break;
                            }
                            self.pos += 1;
                        }
                        if !closed {
                            return Err(LexError {
                                message: "Unterminated block comment".into(),
                                span: Span::new(start, self.pos as u32),
                            });
                        }
                    } else {
                        break;
                    }
                }
                // Annex B §B.1.1 SingleLineHTMLOpenComment (`<!--` anywhere in script mode)
                b'<' if !self.is_module
                    && self.pos + 3 < len
                    && self.bytes[self.pos + 1] == b'!'
                    && self.bytes[self.pos + 2] == b'-'
                    && self.bytes[self.pos + 3] == b'-' =>
                {
                    self.pos += 4;
                    self.skip_single_line_comment();
                }
                // Annex B §B.1.1 SingleLineHTMLCloseComment (`-->` at start of line in script mode)
                b'-' if !self.is_module
                    && (self.line_before || at_bof)
                    && self.pos + 2 < len
                    && self.bytes[self.pos + 1] == b'-'
                    && self.bytes[self.pos + 2] == b'>' =>
                {
                    self.pos += 3;
                    self.skip_single_line_comment();
                }
                // UTF-8 whitespace (NBSP U+00A0, BOM U+FEFF, U+2028, U+2029, and Zs spaces)
                0xC2 if self.pos + 1 < len && self.bytes[self.pos + 1] == 0xA0 => {
                    self.pos += 2;
                }
                0xEF if self.pos + 2 < len
                    && self.bytes[self.pos + 1] == 0xBB
                    && self.bytes[self.pos + 2] == 0xBF =>
                {
                    self.pos += 3;
                }
                0xE2 if self.pos + 2 < len
                    && self.bytes[self.pos + 1] == 0x80
                    && (self.bytes[self.pos + 2] == 0xA8 || self.bytes[self.pos + 2] == 0xA9) =>
                {
                    self.line_before = true;
                    self.pos += 3;
                }
                b if !b.is_ascii() => {
                    if let Some(ch) = self.src[self.pos..].chars().next() {
                        if is_unicode_whitespace(ch) {
                            self.pos += ch.len_utf8();
                            continue;
                        }
                    }
                    break;
                }
                _ => break,
            }
        }
        Ok(())
    }

    pub fn next_token(&mut self, interner: &mut Interner) -> Result<Token, LexError> {
        self.skip_ws_and_comments()?;
        let line_before = self.line_before;
        let start = self.pos as u32;
        let Some(b) = self.peek() else {
            return Ok(Token {
                kind: TokenKind::Eof,
                span: Span::new(start, start),
                line_before,
                escaped: false,
                legacy_octal: false,
                has_lone_surrogate: false,
            });
        };

        let mut escaped = false;
        let mut legacy_octal = false;
        let mut has_lone_surrogate = false;

        let kind = match b {
            b'(' => { self.pos += 1; TokenKind::LParen }
            b')' => { self.pos += 1; TokenKind::RParen }
            b'{' => { self.pos += 1; TokenKind::LBrace }
            b'}' => { self.pos += 1; TokenKind::RBrace }
            b'[' => { self.pos += 1; TokenKind::LBracket }
            b']' => { self.pos += 1; TokenKind::RBracket }
            b';' => { self.pos += 1; TokenKind::Semi }
            b',' => { self.pos += 1; TokenKind::Comma }
            b':' => { self.pos += 1; TokenKind::Colon }
            b'~' => { self.pos += 1; TokenKind::Tilde }
            b'.' => {
                if self.peek2() == Some(b'.') && self.peek3() == Some(b'.') {
                    self.pos += 3;
                    TokenKind::DotDotDot
                } else if self.peek2().is_some_and(|c| c.is_ascii_digit()) {
                    let (k, oct) = self.lex_number()?;
                    legacy_octal = oct;
                    k
                } else {
                    self.pos += 1;
                    TokenKind::Dot
                }
            }
            b'?' => match self.peek2() {
                Some(b'?') => {
                    if self.peek3() == Some(b'=') {
                        self.pos += 3;
                        TokenKind::NullishAssign
                    } else {
                        self.pos += 2;
                        TokenKind::Nullish
                    }
                }
                Some(b'.') if !self.peek3().is_some_and(|c| c.is_ascii_digit()) => {
                    self.pos += 2;
                    TokenKind::QuestionDot
                }
                _ => {
                    self.pos += 1;
                    TokenKind::Question
                }
            },
            b'+' => match self.peek2() {
                Some(b'+') => { self.pos += 2; TokenKind::PlusPlus }
                Some(b'=') => { self.pos += 2; TokenKind::PlusAssign }
                _ => { self.pos += 1; TokenKind::Plus }
            },
            b'-' => match self.peek2() {
                Some(b'-') => { self.pos += 2; TokenKind::MinusMinus }
                Some(b'=') => { self.pos += 2; TokenKind::MinusAssign }
                _ => { self.pos += 1; TokenKind::Minus }
            },
            b'*' => match self.peek2() {
                Some(b'*') => {
                    if self.peek3() == Some(b'=') {
                        self.pos += 3;
                        TokenKind::StarStarAssign
                    } else {
                        self.pos += 2;
                        TokenKind::StarStar
                    }
                }
                Some(b'=') => { self.pos += 2; TokenKind::StarAssign }
                _ => { self.pos += 1; TokenKind::Star }
            },
            b'/' => {
                if self.peek2() == Some(b'=') {
                    self.pos += 2;
                    TokenKind::SlashAssign
                } else {
                    self.pos += 1;
                    TokenKind::Slash
                }
            }
            b'%' => {
                if self.peek2() == Some(b'=') {
                    self.pos += 2;
                    TokenKind::PercentAssign
                } else {
                    self.pos += 1;
                    TokenKind::Percent
                }
            }
            b'=' => match self.peek2() {
                Some(b'=') => {
                    if self.peek3() == Some(b'=') {
                        self.pos += 3;
                        TokenKind::StrictEq
                    } else {
                        self.pos += 2;
                        TokenKind::EqEq
                    }
                }
                Some(b'>') => { self.pos += 2; TokenKind::Arrow }
                _ => { self.pos += 1; TokenKind::Assign }
            },
            b'!' => match self.peek2() {
                Some(b'=') => {
                    if self.peek3() == Some(b'=') {
                        self.pos += 3;
                        TokenKind::StrictNotEq
                    } else {
                        self.pos += 2;
                        TokenKind::NotEq
                    }
                }
                _ => { self.pos += 1; TokenKind::Bang }
            },
            b'<' => match self.peek2() {
                Some(b'=') => { self.pos += 2; TokenKind::Lte }
                Some(b'<') => {
                    if self.peek3() == Some(b'=') {
                        self.pos += 3;
                        TokenKind::ShlAssign
                    } else {
                        self.pos += 2;
                        TokenKind::Shl
                    }
                }
                _ => { self.pos += 1; TokenKind::Lt }
            },
            b'>' => match self.peek2() {
                Some(b'=') => { self.pos += 2; TokenKind::Gte }
                Some(b'>') => match self.peek3() {
                    Some(b'>') => {
                        if self.bytes.get(self.pos + 3) == Some(&b'=') {
                            self.pos += 4;
                            TokenKind::UshrAssign
                        } else {
                            self.pos += 3;
                            TokenKind::Ushr
                        }
                    }
                    Some(b'=') => { self.pos += 3; TokenKind::ShrAssign }
                    _ => { self.pos += 2; TokenKind::Shr }
                },
                _ => { self.pos += 1; TokenKind::Gt }
            },
            b'&' => match self.peek2() {
                Some(b'&') => {
                    if self.peek3() == Some(b'=') {
                        self.pos += 3;
                        TokenKind::AndAssign
                    } else {
                        self.pos += 2;
                        TokenKind::And
                    }
                }
                Some(b'=') => { self.pos += 2; TokenKind::AmpAssign }
                _ => { self.pos += 1; TokenKind::Amp }
            },
            b'|' => match self.peek2() {
                Some(b'|') => {
                    if self.peek3() == Some(b'=') {
                        self.pos += 3;
                        TokenKind::OrAssign
                    } else {
                        self.pos += 2;
                        TokenKind::Or
                    }
                }
                Some(b'=') => { self.pos += 2; TokenKind::PipeAssign }
                _ => { self.pos += 1; TokenKind::Pipe }
            },
            b'^' => {
                if self.peek2() == Some(b'=') {
                    self.pos += 2;
                    TokenKind::CaretAssign
                } else {
                    self.pos += 1;
                    TokenKind::Caret
                }
            }
            b'"' | b'\'' => {
                let (k, esc, oct, lone) = self.lex_string(b)?;
                escaped = esc;
                legacy_octal = oct;
                has_lone_surrogate = lone;
                k
            }
            b'`' => {
                let (k, oct) = self.lex_template(true)?;
                legacy_octal = oct;
                k
            }
            b'0'..=b'9' => {
                let (k, oct) = self.lex_number()?;
                legacy_octal = oct;
                k
            }
            b'#' => {
                let (k, esc) = self.lex_private_ident(interner, start)?;
                escaped = esc;
                k
            }
            b'\\' => {
                escaped = true;
                self.lex_ident_escaped(interner, start)?
            }
            c if is_ident_start_byte(c) => {
                let (k, esc) = self.lex_ident(interner)?;
                escaped = esc;
                k
            }
            _ if !b.is_ascii() => {
                let ch = self.src[self.pos..].chars().next().unwrap();
                if is_ident_start_char(ch) {
                    let (k, esc) = self.lex_ident(interner)?;
                    escaped = esc;
                    k
                } else {
                    return Err(LexError {
                        message: format!("Unexpected character '{ch}'"),
                        span: Span::new(start, start + ch.len_utf8() as u32),
                    });
                }
            }
            _ => {
                return Err(LexError {
                    message: format!("Unexpected character '{}'", b as char),
                    span: Span::new(start, start + 1),
                });
            }
        };

        Ok(Token {
            kind,
            span: Span::new(start, self.pos as u32),
            line_before,
            escaped,
            legacy_octal,
            has_lone_surrogate,
        })
    }

    /// Continue lexing a template literal after a `}` that closes `${expr}`.
    pub fn next_template_tail(&mut self) -> Result<Token, LexError> {
        let start = self.pos as u32;
        let (kind, legacy_octal) = self.lex_template(false)?;
        Ok(Token {
            kind,
            span: Span::new(start, self.pos as u32),
            line_before: false,
            escaped: false,
            legacy_octal,
            has_lone_surrogate: false,
        })
    }

    /// Re-lex a `/` (or `/=`) token as a regex literal `/pattern/flags`.
    pub fn lex_regexp(&mut self, slash_start: usize) -> Result<Token, LexError> {
        self.pos = slash_start + 1;
        let pat_start = self.pos;
        let mut in_class = false;
        let mut closed = false;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            match b {
                b'\\' => {
                    self.pos += 1;
                    if self.pos >= self.bytes.len() {
                        break;
                    }
                    let nb = self.bytes[self.pos];
                    if nb == b'\n' || nb == b'\r' {
                        break;
                    }
                    if nb == 0xE2
                        && self.pos + 2 < self.bytes.len()
                        && self.bytes[self.pos + 1] == 0x80
                        && (self.bytes[self.pos + 2] == 0xA8 || self.bytes[self.pos + 2] == 0xA9)
                    {
                        break;
                    }
                    if nb.is_ascii() {
                        self.pos += 1;
                    } else {
                        let ch = self.src[self.pos..].chars().next().unwrap();
                        self.pos += ch.len_utf8();
                    }
                }
                b'[' => {
                    in_class = true;
                    self.pos += 1;
                }
                b']' => {
                    in_class = false;
                    self.pos += 1;
                }
                b'/' if !in_class => {
                    closed = true;
                    break;
                }
                b'\n' | b'\r' => break,
                0xE2 if self.pos + 2 < self.bytes.len()
                    && self.bytes[self.pos + 1] == 0x80
                    && (self.bytes[self.pos + 2] == 0xA8 || self.bytes[self.pos + 2] == 0xA9) =>
                {
                    break;
                }
                _ if b.is_ascii() => self.pos += 1,
                _ => {
                    let ch = self.src[self.pos..].chars().next().unwrap();
                    self.pos += ch.len_utf8();
                }
            }
        }
        if !closed {
            return Err(LexError {
                message: "Unterminated regular expression literal".into(),
                span: Span::new(slash_start as u32, self.pos as u32),
            });
        }
        let pattern: Box<str> = self.src[pat_start..self.pos].into();
        self.pos += 1; // skip closing `/`
        let flags_start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if is_ident_continue_byte(b) {
                self.pos += 1;
            } else if !b.is_ascii() {
                let ch = self.src[self.pos..].chars().next().unwrap();
                if is_ident_continue_char(ch) {
                    self.pos += ch.len_utf8();
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        let flags_str = &self.src[flags_start..self.pos];
        let mut seen: u8 = 0;
        for b in flags_str.bytes() {
            let bit = match b {
                b'd' => 1 << 0,
                b'g' => 1 << 1,
                b'i' => 1 << 2,
                b'm' => 1 << 3,
                b's' => 1 << 4,
                b'u' => 1 << 5,
                b'v' => 1 << 6,
                b'y' => 1 << 7,
                _ => {
                    return Err(LexError {
                        message: format!("Invalid regular expression flags '{flags_str}'"),
                        span: Span::new(flags_start as u32, self.pos as u32),
                    });
                }
            };
            if (seen & bit) != 0 {
                return Err(LexError {
                    message: format!("Duplicate regular expression flag in '{flags_str}'"),
                    span: Span::new(flags_start as u32, self.pos as u32),
                });
            }
            seen |= bit;
        }
        if (seen & (1 << 5)) != 0 && (seen & (1 << 6)) != 0 {
            return Err(LexError {
                message: "Invalid regular expression flags: cannot combine 'u' and 'v'".into(),
                span: Span::new(flags_start as u32, self.pos as u32),
            });
        }
        validate_regexp_pattern(&pattern, flags_str, slash_start, self.pos)?;
        let flags: Box<str> = flags_str.into();
        Ok(Token {
            kind: TokenKind::RegExp(pattern, flags),
            span: Span::new(slash_start as u32, self.pos as u32),
            line_before: false,
            escaped: false,
            legacy_octal: false,
            has_lone_surrogate: false,
        })
    }

    fn lex_template(&mut self, is_head: bool) -> Result<(TokenKind, bool), LexError> {
        let start = self.pos as u32;
        if is_head {
            self.pos += 1; // skip opening '`'
        }
        let mut out = String::new();
        let mut raw = String::new();
        let mut legacy_octal = false;
        let mut invalid_escape = false;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            match b {
                b'`' => {
                    self.pos += 1;
                    self.last_template_raw = raw.into_boxed_str();
                    self.last_template_invalid_escape = invalid_escape || legacy_octal;
                    return Ok((
                        if is_head {
                            TokenKind::TemplateNoSub(out.into_boxed_str())
                        } else {
                            TokenKind::TemplateTail(out.into_boxed_str())
                        },
                        legacy_octal,
                    ));
                }
                b'$' if self.peek2() == Some(b'{') => {
                    self.pos += 2;
                    self.last_template_raw = raw.into_boxed_str();
                    self.last_template_invalid_escape = invalid_escape || legacy_octal;
                    return Ok((
                        if is_head {
                            TokenKind::TemplateHead(out.into_boxed_str())
                        } else {
                            TokenKind::TemplateMid(out.into_boxed_str())
                        },
                        legacy_octal,
                    ));
                }
                b'\\' => {
                    raw.push('\\');
                    self.pos += 1;
                    let esc_start = self.pos;
                    if self.peek() == Some(b'\r') {
                        self.pos += 1;
                        if self.peek() == Some(b'\n') {
                            self.pos += 1;
                        }
                        raw.push('\n');
                    } else {
                        let saved_out_len = out.len();
                        let mut lone = false;
                        if self.read_escape(&mut out, start, &mut legacy_octal, &mut lone).is_ok() {
                            raw.push_str(&self.src[esc_start..self.pos]);
                        } else {
                            // ES2018 Template Literal Revision: tagged templates allow invalid escapes
                            // (`cooked = undefined`, preserving exact `raw`). Untagged templates reject
                            // via `last_template_invalid_escape()` in the parser.
                            out.truncate(saved_out_len);
                            self.pos = esc_start;
                            invalid_escape = true;
                            if self.pos < self.bytes.len() {
                                if self.bytes[self.pos] == b'\r' {
                                    self.pos += 1;
                                    if self.peek() == Some(b'\n') {
                                        self.pos += 1;
                                    }
                                    raw.push('\n');
                                } else {
                                    let ch = self.src[self.pos..].chars().next().unwrap();
                                    self.pos += ch.len_utf8();
                                    raw.push(ch);
                                }
                            }
                        }
                    }
                }
                b'\r' => {
                    self.pos += 1;
                    if self.peek() == Some(b'\n') {
                        self.pos += 1;
                    }
                    out.push('\n');
                    raw.push('\n');
                }
                _ => {
                    let ch = self.src[self.pos..].chars().next().unwrap();
                    self.pos += ch.len_utf8();
                    kodra_ast::wtf16::push_scalar(&mut out, ch);
                    kodra_ast::wtf16::push_scalar(&mut raw, ch);
                }
            }
        }
        Err(LexError {
            message: "Unterminated template literal".into(),
            span: Span::new(start, self.pos as u32),
        })
    }

    fn lex_string(&mut self, quote: u8) -> Result<(TokenKind, bool, bool, bool), LexError> {
        let start = self.pos as u32;
        self.pos += 1; // skip opening quote
        let content_start = self.pos;
        // Fast path: scan for closing quote with zero escapes.
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == quote {
                let raw_slice = &self.src[content_start..self.pos];
                let s: Box<str> = kodra_ast::wtf16::escape_raw_str(raw_slice).into_owned().into_boxed_str();
                self.pos += 1;
                return Ok((TokenKind::Str(s), false, false, false));
            }
            if b == b'\\' {
                break;
            }
            if b == b'\n' || b == b'\r' {
                return Err(LexError {
                    message: "Unterminated string literal".into(),
                    span: Span::new(start, self.pos as u32),
                });
            }
            self.pos += 1;
        }
        // Slow path: string contains escape sequences.
        let mut out = kodra_ast::wtf16::escape_raw_str(&self.src[content_start..self.pos]).into_owned();
        let mut legacy_octal = false;
        let mut has_lone_surrogate = false;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == quote {
                self.pos += 1;
                return Ok((
                    TokenKind::Str(out.into_boxed_str()),
                    true,
                    legacy_octal,
                    has_lone_surrogate,
                ));
            }
            if b == b'\\' {
                self.pos += 1;
                self.read_escape(&mut out, start, &mut legacy_octal, &mut has_lone_surrogate)?;
            } else if b == b'\n' || b == b'\r' {
                return Err(LexError {
                    message: "Unterminated string literal".into(),
                    span: Span::new(start, self.pos as u32),
                });
            } else {
                let ch = self.src[self.pos..].chars().next().unwrap();
                self.pos += ch.len_utf8();
                kodra_ast::wtf16::push_scalar(&mut out, ch);
            }
        }
        Err(LexError {
            message: "Unterminated string literal".into(),
            span: Span::new(start, self.pos as u32),
        })
    }

    fn read_escape(
        &mut self,
        out: &mut String,
        start: u32,
        legacy_octal: &mut bool,
        has_lone_surrogate: &mut bool,
    ) -> Result<(), LexError> {
        let Some(e) = self.peek() else {
            return Err(LexError {
                message: "Unexpected EOF in escape sequence".into(),
                span: Span::new(start, self.pos as u32),
            });
        };
        self.pos += 1;
        match e {
            b'n' => out.push('\n'),
            b'r' => out.push('\r'),
            b't' => out.push('\t'),
            b'\\' => out.push('\\'),
            b'\'' => out.push('\''),
            b'"' => out.push('"'),
            b'`' => out.push('`'),
            b'0' => {
                if let Some(nb) = self.peek() {
                    if nb.is_ascii_digit() {
                        *legacy_octal = true;
                        if nb <= b'7' {
                            let mut val = (nb - b'0') as u32;
                            self.pos += 1;
                            if let Some(nb2) = self.peek() {
                                if (b'0'..=b'7').contains(&nb2) {
                                    let cand = val * 8 + (nb2 - b'0') as u32;
                                    if cand <= 0xFF {
                                        val = cand;
                                        self.pos += 1;
                                    }
                                }
                            }
                            out.push(char::from_u32(val).unwrap_or('\0'));
                        } else {
                            // `\08` or `\09`: push NUL, leave `'8'`/`'9'` for next char
                            out.push('\0');
                        }
                    } else {
                        out.push('\0');
                    }
                } else {
                    out.push('\0');
                }
            }
            b'1'..=b'7' => {
                *legacy_octal = true;
                let mut val = (e - b'0') as u32;
                let max_more = if e <= b'3' { 2 } else { 1 };
                for _ in 0..max_more {
                    if let Some(nb) = self.peek() {
                        if (b'0'..=b'7').contains(&nb) {
                            let cand = val * 8 + (nb - b'0') as u32;
                            if cand <= 0xFF {
                                val = cand;
                                self.pos += 1;
                                continue;
                            }
                        }
                    }
                    break;
                }
                out.push(char::from_u32(val).unwrap_or('\0'));
            }
            b'8' | b'9' => {
                *legacy_octal = true;
                out.push(e as char);
            }
            b'b' => out.push('\x08'),
            b'f' => out.push('\x0C'),
            b'v' => out.push('\x0B'),
            b'\n' => {}
            b'\r' => {
                if self.peek() == Some(b'\n') {
                    self.pos += 1;
                }
            }
            0xE2 if self.pos + 1 < self.bytes.len()
                && self.bytes[self.pos] == 0x80
                && (self.bytes[self.pos + 1] == 0xA8 || self.bytes[self.pos + 1] == 0xA9) =>
            {
                // Line continuation with U+2028 / U+2029
                self.pos += 2;
            }
            b'x' => {
                let code = self.read_hex_digits(2, start)?;
                out.push(char::from_u32(code).unwrap_or('\u{FFFD}'));
            }
            b'u' => {
                if self.peek() == Some(b'{') {
                    self.pos += 1;
                    let hex_start = self.pos;
                    while self.pos < self.bytes.len() && self.bytes[self.pos] != b'}' {
                        self.pos += 1;
                    }
                    let hex_str = &self.src[hex_start..self.pos];
                    if self.peek() != Some(b'}') {
                        return Err(LexError {
                            message: "Unterminated unicode escape".into(),
                            span: Span::new(start, self.pos as u32),
                        });
                    }
                    self.pos += 1;
                    if hex_str.is_empty() {
                        return Err(LexError {
                            message: "Invalid unicode escape".into(),
                            span: Span::new(start, self.pos as u32),
                        });
                    }
                    let code = u32::from_str_radix(hex_str, 16).map_err(|_| LexError {
                        message: "Invalid unicode escape".into(),
                        span: Span::new(start, self.pos as u32),
                    })?;
                    if code > 0x10_FFFF {
                        return Err(LexError {
                            message: "Undefined Unicode code-point".into(),
                            span: Span::new(start, self.pos as u32),
                        });
                    }
                    if (0xD800..=0xDFFF).contains(&code) {
                        *has_lone_surrogate = true;
                    }
                    kodra_ast::wtf16::push_code_point(out, code);
                } else {
                    let code = self.read_hex_digits(4, start)?;
                    // Handle surrogate pairs `\uD800..\uDBFF\uDC00..\uDFFF`.
                    if (0xD800..=0xDBFF).contains(&code)
                        && self.bytes.get(self.pos..self.pos + 2) == Some(b"\\u")
                    {
                        let saved = self.pos;
                        self.pos += 2;
                        if let Ok(low) = self.read_hex_digits(4, start) {
                            if (0xDC00..=0xDFFF).contains(&low) {
                                let cp = 0x10000 + (((code - 0xD800) << 10) | (low - 0xDC00));
                                kodra_ast::wtf16::push_code_point(out, cp);
                                return Ok(());
                            }
                        }
                        self.pos = saved;
                    }
                    if (0xD800..=0xDFFF).contains(&code) {
                        *has_lone_surrogate = true;
                    }
                    kodra_ast::wtf16::push_utf16_unit(out, code as u16);
                }
            }
            other => {
                if other.is_ascii() {
                    out.push(other as char);
                } else {
                    self.pos -= 1;
                    let ch = self.src[self.pos..].chars().next().unwrap();
                    self.pos += ch.len_utf8();
                    kodra_ast::wtf16::push_scalar(out, ch);
                }
            }
        }
        Ok(())
    }

    fn read_hex_digits(&mut self, count: usize, start: u32) -> Result<u32, LexError> {
        if self.pos + count > self.bytes.len() {
            return Err(LexError {
                message: "Incomplete hex escape".into(),
                span: Span::new(start, self.pos as u32),
            });
        }
        let s = &self.src[self.pos..self.pos + count];
        self.pos += count;
        u32::from_str_radix(s, 16).map_err(|_| LexError {
            message: format!("Invalid hex escape '{s}'"),
            span: Span::new(start, self.pos as u32),
        })
    }

    fn check_after_number(&self, start: usize) -> Result<(), LexError> {
        if let Some(b) = self.peek() {
            if b.is_ascii_digit() || is_ident_start_byte(b) || b == b'\\' {
                return Err(LexError {
                    message: "Identifier or digit directly after numeric literal".into(),
                    span: Span::new(start as u32, (self.pos + 1) as u32),
                });
            }
            if !b.is_ascii() {
                if let Some(ch) = self.src[self.pos..].chars().next() {
                    if is_ident_start_char(ch) {
                        return Err(LexError {
                            message: "Identifier directly after numeric literal".into(),
                            span: Span::new(start as u32, (self.pos + ch.len_utf8()) as u32),
                        });
                    }
                }
            }
        }
        Ok(())
    }

    fn scan_dec_digits(
        &mut self,
        start: usize,
        require_digits: bool,
    ) -> Result<(usize, bool), LexError> {
        let mut digits = 0usize;
        let mut has_sep = false;
        let mut prev_sep = false;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b.is_ascii_digit() {
                digits += 1;
                prev_sep = false;
                self.pos += 1;
            } else if b == b'_' {
                if digits == 0 || prev_sep {
                    return Err(LexError {
                        message: "Invalid numeric separator '_'".into(),
                        span: Span::new(start as u32, (self.pos + 1) as u32),
                    });
                }
                has_sep = true;
                prev_sep = true;
                self.pos += 1;
            } else {
                break;
            }
        }
        if prev_sep {
            return Err(LexError {
                message: "Numeric separator '_' cannot be trailing".into(),
                span: Span::new(start as u32, self.pos as u32),
            });
        }
        if require_digits && digits == 0 {
            return Err(LexError {
                message: "Expected digits in numeric literal".into(),
                span: Span::new(start as u32, self.pos as u32),
            });
        }
        Ok((digits, has_sep))
    }

    fn lex_number(&mut self) -> Result<(TokenKind, bool), LexError> {
        let start = self.pos;
        if self.bytes[self.pos] == b'0' && self.pos + 1 < self.bytes.len() {
            match self.bytes[self.pos + 1] {
                b'x' | b'X' => {
                    self.pos += 2;
                    return Ok((self.lex_radix_int(16, start)?, false));
                }
                b'b' | b'B' => {
                    self.pos += 2;
                    return Ok((self.lex_radix_int(2, start)?, false));
                }
                b'o' | b'O' => {
                    self.pos += 2;
                    return Ok((self.lex_radix_int(8, start)?, false));
                }
                b'_' => {
                    return Err(LexError {
                        message: "Numeric separator is not allowed after leading zero".into(),
                        span: Span::new(start as u32, (self.pos + 2) as u32),
                    });
                }
                b'0'..=b'9' => {
                    // Legacy octal (e.g. `010` -> 8, `077` -> 63) or non-octal decimal (`08`, `09`)
                    self.pos += 1;
                    let mut all_octal = true;
                    while self.pos < self.bytes.len() {
                        let b = self.bytes[self.pos];
                        if b.is_ascii_digit() {
                            if b > b'7' {
                                all_octal = false;
                            }
                            self.pos += 1;
                        } else if b == b'_' {
                            return Err(LexError {
                                message: "Numeric separator is not allowed in legacy octal literal".into(),
                                span: Span::new(start as u32, (self.pos + 1) as u32),
                            });
                        } else {
                            break;
                        }
                    }
                    // Legacy octal / leading-zero decimal cannot be BigInt (`010n`, `01n`, `08n`)
                    if self.peek() == Some(b'n') {
                        return Err(LexError {
                            message: "BigInt literal cannot have leading zero".into(),
                            span: Span::new(start as u32, (self.pos + 1) as u32),
                        });
                    }
                    // If followed by `.` or `e`/`E`, parse as regular decimal float (e.g. `08.5`, `09e2`)
                    // while still marking `legacy_octal = true` (invalid in strict mode, and non-octal float in sloppy).
                    if !matches!(self.peek(), Some(b'.' | b'e' | b'E')) {
                        self.check_after_number(start)?;
                        let raw = &self.src[start..self.pos];
                        if all_octal {
                            let mut val: u64 = 0;
                            let mut overflow = false;
                            for &b in &raw.as_bytes()[1..] {
                                let d = (b - b'0') as u64;
                                if !overflow {
                                    match val.checked_mul(8).and_then(|v| v.checked_add(d)) {
                                        Some(v) => val = v,
                                        None => overflow = true,
                                    }
                                }
                            }
                            if !overflow && val <= i32::MAX as u64 {
                                return Ok((TokenKind::Int(val as i32), true));
                            }
                            if !overflow {
                                return Ok((TokenKind::Float(val as f64), true));
                            }
                            let mut f = 0.0f64;
                            for &b in &raw.as_bytes()[1..] {
                                f = f * 8.0 + (b - b'0') as f64;
                            }
                            return Ok((TokenKind::Float(f), true));
                        } else {
                            if let Ok(i) = raw.parse::<i32>() {
                                return Ok((TokenKind::Int(i), true));
                            }
                            let f = raw.parse::<f64>().map_err(|_| LexError {
                                message: format!("Invalid number literal '{raw}'"),
                                span: Span::new(start as u32, self.pos as u32),
                            })?;
                            return Ok((TokenKind::Float(f), true));
                        }
                    }
                    // Leading-zero followed by `.` or `e`/`E` is illegal in ECMAScript!
                    // (e.g. `010.5`, `00.5` — only single `0.5` is valid; `08.5` is invalid per ES spec!)
                    if all_octal {
                        return Err(LexError {
                            message: "Invalid octal or leading-zero decimal literal".into(),
                            span: Span::new(start as u32, (self.pos + 1) as u32),
                        });
                    }
                    // Reset to fall through to standard decimal float parsing (for `08e2` etc.)
                    self.pos = start;
                }
                _ => {}
            }
        }

        let mut is_float = false;
        let (int_digits, mut has_sep) = if self.peek() == Some(b'.') {
            (0, false)
        } else {
            self.scan_dec_digits(start, true)?
        };
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            let (_frac_digits, frac_sep) = self.scan_dec_digits(start, int_digits == 0)?;
            has_sep |= frac_sep;
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let (_exp_digits, exp_sep) = self.scan_dec_digits(start, true)?;
            has_sep |= exp_sep;
        }
        if !is_float && self.peek() == Some(b'n') {
            let num_end = self.pos;
            self.pos += 1; // consume 'n'
            self.check_after_number(start)?;
            let raw = &self.src[start..num_end];
            let dec: Box<str> = if has_sep {
                raw.replace('_', "").into_boxed_str()
            } else {
                raw.into()
            };
            return Ok((TokenKind::BigInt(dec), false));
        }
        self.check_after_number(start)?;

        let raw = &self.src[start..self.pos];
        let cleaned;
        let text = if has_sep {
            cleaned = raw.replace('_', "");
            cleaned.as_str()
        } else {
            raw
        };

        if !is_float {
            if let Ok(i) = text.parse::<i32>() {
                return Ok((TokenKind::Int(i), false));
            }
        }
        let f = text.parse::<f64>().map_err(|_| LexError {
            message: format!("Invalid number literal '{raw}'"),
            span: Span::new(start as u32, self.pos as u32),
        })?;
        Ok((TokenKind::Float(f), false))
    }

    fn lex_radix_int(&mut self, radix: u32, start: usize) -> Result<TokenKind, LexError> {
        let digits_start = self.pos;
        let mut val: u64 = 0;
        let mut overflow = false;
        let mut digits = 0usize;
        let mut prev_sep = false;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'_' {
                if digits == 0 || prev_sep {
                    return Err(LexError {
                        message: "Invalid numeric separator '_' in radix literal".into(),
                        span: Span::new(start as u32, (self.pos + 1) as u32),
                    });
                }
                prev_sep = true;
                self.pos += 1;
                continue;
            }
            let d = match b {
                b'0'..=b'9' => (b - b'0') as u32,
                b'a'..=b'f' => (b - b'a' + 10) as u32,
                b'A'..=b'F' => (b - b'A' + 10) as u32,
                _ => break,
            };
            if d >= radix {
                return Err(LexError {
                    message: format!("Invalid digit '{}' for base-{radix} literal", b as char),
                    span: Span::new(start as u32, (self.pos + 1) as u32),
                });
            }
            digits += 1;
            prev_sep = false;
            self.pos += 1;
            if !overflow {
                match val.checked_mul(radix as u64).and_then(|v| v.checked_add(d as u64)) {
                    Some(v) => val = v,
                    None => overflow = true,
                }
            }
        }
        if prev_sep {
            return Err(LexError {
                message: "Numeric separator '_' cannot be trailing".into(),
                span: Span::new(start as u32, self.pos as u32),
            });
        }
        if digits == 0 {
            return Err(LexError {
                message: "Expected digits after radix prefix".into(),
                span: Span::new(start as u32, self.pos as u32),
            });
        }
        if self.peek() == Some(b'n') {
            let digits_end = self.pos;
            self.pos += 1; // consume 'n'
            self.check_after_number(start)?;
            if !overflow {
                return Ok(TokenKind::BigInt(val.to_string().into_boxed_str()));
            }
            let dec = radix_bytes_to_decimal(&self.bytes[digits_start..digits_end], radix);
            return Ok(TokenKind::BigInt(dec));
        }
        self.check_after_number(start)?;
        if !overflow && val <= i32::MAX as u64 {
            return Ok(TokenKind::Int(val as i32));
        }
        if !overflow {
            return Ok(TokenKind::Float(val as f64));
        }
        let mut f = 0.0f64;
        for &b in &self.bytes[digits_start..self.pos] {
            if b == b'_' {
                continue;
            }
            let d = match b {
                b'0'..=b'9' => (b - b'0') as f64,
                b'a'..=b'f' => (b - b'a' + 10) as f64,
                b'A'..=b'F' => (b - b'A' + 10) as f64,
                _ => continue,
            };
            f = f * (radix as f64) + d;
        }
        Ok(TokenKind::Float(f))
    }

    fn lex_private_ident(
        &mut self,
        interner: &mut Interner,
        start: u32,
    ) -> Result<(TokenKind, bool), LexError> {
        self.pos += 1; // skip '#'
        let Some(b) = self.peek() else {
            return Err(LexError {
                message: "Invalid or unexpected token '#'".into(),
                span: Span::new(start, self.pos as u32),
            });
        };
        if b == b'\\' {
            let first = self.read_unicode_ident_escape(start)?;
            if !is_ident_start_char(first) {
                return Err(LexError {
                    message: format!(
                        "Invalid Unicode escape sequence '\\u{{{:X}}}' at start of private identifier",
                        first as u32
                    ),
                    span: Span::new(start, self.pos as u32),
                });
            }
            let mut out = String::with_capacity(16);
            out.push('#');
            out.push(first);
            self.lex_ident_tail_into(&mut out, start)?;
            return Ok((TokenKind::PrivateIdent(interner.intern(&out)), true));
        }
        if is_ident_start_byte(b) {
            let ident_start = self.pos;
            self.pos += 1;
            while self.pos < self.bytes.len() {
                let nb = self.bytes[self.pos];
                if is_ident_continue_byte(nb) {
                    self.pos += 1;
                } else if nb == b'\\' {
                    let mut out = String::with_capacity(self.pos - ident_start + 8);
                    out.push('#');
                    out.push_str(&self.src[ident_start..self.pos]);
                    self.lex_ident_tail_into(&mut out, start)?;
                    return Ok((TokenKind::PrivateIdent(interner.intern(&out)), true));
                } else if !nb.is_ascii() {
                    let ch = self.src[self.pos..].chars().next().unwrap();
                    if is_ident_continue_char(ch) {
                        self.pos += ch.len_utf8();
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
            // Fast path: `#` + slice is already contiguous in `self.src[start..self.pos]`!
            let s = &self.src[start as usize..self.pos];
            return Ok((TokenKind::PrivateIdent(interner.intern(s)), false));
        }
        if !b.is_ascii() {
            let ch = self.src[self.pos..].chars().next().unwrap();
            if is_ident_start_char(ch) {
                let ident_start = self.pos;
                self.pos += ch.len_utf8();
                while self.pos < self.bytes.len() {
                    let nb = self.bytes[self.pos];
                    if is_ident_continue_byte(nb) {
                        self.pos += 1;
                    } else if nb == b'\\' {
                        let mut out = String::with_capacity(self.pos - ident_start + 8);
                        out.push('#');
                        out.push_str(&self.src[ident_start..self.pos]);
                        self.lex_ident_tail_into(&mut out, start)?;
                        return Ok((TokenKind::PrivateIdent(interner.intern(&out)), true));
                    } else if !nb.is_ascii() {
                        let c2 = self.src[self.pos..].chars().next().unwrap();
                        if is_ident_continue_char(c2) {
                            self.pos += c2.len_utf8();
                        } else {
                            break;
                        }
                    } else {
                        break;
                    }
                }
                let s = &self.src[start as usize..self.pos];
                return Ok((TokenKind::PrivateIdent(interner.intern(s)), false));
            }
        }
        Err(LexError {
            message: format!("Invalid private identifier after '#'"),
            span: Span::new(start, (self.pos + 1).min(self.bytes.len()) as u32),
        })
    }

    fn read_unicode_ident_escape(&mut self, start: u32) -> Result<char, LexError> {
        if self.peek() != Some(b'\\') || self.peek2() != Some(b'u') {
            return Err(LexError {
                message: "Invalid unicode escape in identifier".into(),
                span: Span::new(start, self.pos as u32),
            });
        }
        self.pos += 2; // skip `\u`
        let code = if self.peek() == Some(b'{') {
            self.pos += 1;
            let hex_start = self.pos;
            while self.pos < self.bytes.len() && self.bytes[self.pos] != b'}' {
                self.pos += 1;
            }
            let hex_str = &self.src[hex_start..self.pos];
            if self.peek() != Some(b'}') || hex_str.is_empty() {
                return Err(LexError {
                    message: "Invalid unicode escape in identifier".into(),
                    span: Span::new(start, self.pos as u32),
                });
            }
            self.pos += 1;
            u32::from_str_radix(hex_str, 16).map_err(|_| LexError {
                message: "Invalid unicode escape in identifier".into(),
                span: Span::new(start, self.pos as u32),
            })?
        } else {
            self.read_hex_digits(4, start)?
        };
        if code > 0x10_FFFF {
            return Err(LexError {
                message: "Undefined Unicode code-point in identifier".into(),
                span: Span::new(start, self.pos as u32),
            });
        }
        char::from_u32(code).ok_or_else(|| LexError {
            message: "Invalid surrogate code point in identifier".into(),
            span: Span::new(start, self.pos as u32),
        })
    }

    fn lex_ident_escaped(
        &mut self,
        interner: &mut Interner,
        start: u32,
    ) -> Result<TokenKind, LexError> {
        let first = self.read_unicode_ident_escape(start)?;
        if !is_ident_start_char(first) {
            return Err(LexError {
                message: format!("Invalid Unicode escape sequence '\\u{{{:X}}}' at start of identifier", first as u32),
                span: Span::new(start, self.pos as u32),
            });
        }
        let mut out = String::new();
        out.push(first);
        self.lex_ident_tail_into(&mut out, start)?;
        Ok(TokenKind::Ident(interner.intern(&out)))
    }

    fn lex_ident_tail_into(&mut self, out: &mut String, start: u32) -> Result<(), LexError> {
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if is_ident_continue_byte(b) {
                out.push(b as char);
                self.pos += 1;
            } else if b == b'\\' {
                let ch = self.read_unicode_ident_escape(start)?;
                if !is_ident_continue_char(ch) {
                    return Err(LexError {
                        message: format!("Invalid Unicode escape sequence '\\u{{{:X}}}' in identifier", ch as u32),
                        span: Span::new(start, self.pos as u32),
                    });
                }
                out.push(ch);
            } else if !b.is_ascii() {
                let ch = self.src[self.pos..].chars().next().unwrap();
                if is_ident_continue_char(ch) {
                    out.push(ch);
                    self.pos += ch.len_utf8();
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        Ok(())
    }

    fn lex_ident(&mut self, interner: &mut Interner) -> Result<(TokenKind, bool), LexError> {
        let start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if is_ident_continue_byte(b) {
                self.pos += 1;
            } else if b == b'\\' {
                let mut out = String::from(&self.src[start..self.pos]);
                self.lex_ident_tail_into(&mut out, start as u32)?;
                return Ok((TokenKind::Ident(interner.intern(&out)), true));
            } else if !b.is_ascii() {
                let ch = self.src[self.pos..].chars().next().unwrap();
                if is_ident_continue_char(ch) {
                    self.pos += ch.len_utf8();
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        let s = &self.src[start..self.pos];
        let kind = match s {
            "await" => TokenKind::Await,
            "break" => TokenKind::Break,
            "case" => TokenKind::Case,
            "catch" => TokenKind::Catch,
            "class" => TokenKind::Class,
            "const" => TokenKind::Const,
            "continue" => TokenKind::Continue,
            "debugger" => TokenKind::Debugger,
            "default" => TokenKind::Default,
            "delete" => TokenKind::Delete,
            "do" => TokenKind::Do,
            "else" => TokenKind::Else,
            "export" => TokenKind::Export,
            "extends" => TokenKind::Extends,
            "false" => TokenKind::False,
            "finally" => TokenKind::Finally,
            "for" => TokenKind::For,
            "function" => TokenKind::Function,
            "if" => TokenKind::If,
            "import" => TokenKind::Import,
            "in" => TokenKind::In,
            "instanceof" => TokenKind::Instanceof,
            "let" => TokenKind::Let,
            "new" => TokenKind::New,
            "null" => TokenKind::Null,
            "return" => TokenKind::Return,
            "super" => TokenKind::Super,
            "switch" => TokenKind::Switch,
            "this" => TokenKind::This,
            "throw" => TokenKind::Throw,
            "true" => TokenKind::True,
            "try" => TokenKind::Try,
            "typeof" => TokenKind::Typeof,
            "var" => TokenKind::Var,
            "void" => TokenKind::Void,
            "while" => TokenKind::While,
            "with" => TokenKind::With,
            "yield" => TokenKind::Yield,
            _ => TokenKind::Ident(interner.intern(s)),
        };
        Ok((kind, false))
    }
}

fn radix_bytes_to_decimal(bytes: &[u8], radix: u32) -> Box<str> {
    let mut dec: Vec<u8> = vec![0];
    for &b in bytes {
        if b == b'_' {
            continue;
        }
        let d = match b {
            b'0'..=b'9' => (b - b'0') as u32,
            b'a'..=b'f' => (b - b'a' + 10) as u32,
            b'A'..=b'F' => (b - b'A' + 10) as u32,
            _ => continue,
        };
        let mut carry = d;
        for digit in dec.iter_mut() {
            let v = (*digit as u32) * radix + carry;
            *digit = (v % 10) as u8;
            carry = v / 10;
        }
        while carry > 0 {
            dec.push((carry % 10) as u8);
            carry /= 10;
        }
    }
    while dec.len() > 1 && *dec.last().unwrap() == 0 {
        dec.pop();
    }
    let s: String = dec.into_iter().rev().map(|d| (b'0' + d) as char).collect();
    s.into_boxed_str()
}

#[inline]
const fn is_ident_start_byte(b: u8) -> bool {
    matches!(b, b'a'..=b'z' | b'A'..=b'Z' | b'_' | b'$')
}

#[inline]
const fn is_ident_continue_byte(b: u8) -> bool {
    matches!(b, b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'_' | b'$')
}

const EXTRA_ID_START_RANGES: &[(u32, u32)] = &[
    (0x88F, 0x88F), (0xC5C, 0xC5C), (0xCDC, 0xCDC), (0x16EE, 0x16F0),
    (0x1885, 0x1886), (0x2118, 0x2118), (0x212E, 0x212E), (0x2160, 0x2182),
    (0x2185, 0x2188), (0x3007, 0x3007), (0x3021, 0x3029), (0x3038, 0x303A),
    (0x309B, 0x309C), (0xA6E6, 0xA6EF), (0xA7CE, 0xA7CF), (0xA7D2, 0xA7D2),
    (0xA7D4, 0xA7D4), (0xA7F1, 0xA7F1), (0x10140, 0x10174), (0x10341, 0x10341),
    (0x1034A, 0x1034A), (0x103D1, 0x103D5), (0x10940, 0x10959), (0x10EC5, 0x10EC7),
    (0x11DB0, 0x11DDB), (0x12400, 0x1246E), (0x16EA0, 0x16EB8), (0x16EBB, 0x16ED3),
    (0x16FF2, 0x16FF6), (0x187F8, 0x187FF), (0x18D09, 0x18D1E), (0x18D80, 0x18DF2),
    (0x1E6C0, 0x1E6DE), (0x1E6E0, 0x1E6E2), (0x1E6E4, 0x1E6E5), (0x1E6E7, 0x1E6ED),
    (0x1E6F0, 0x1E6F4), (0x1E6FE, 0x1E6FF), (0x2B73A, 0x2B73F), (0x2CEA2, 0x2CEAD),
    (0x323B0, 0x33479),
];

const EXTRA_ID_CONTINUE_RANGES: &[(u32, u32)] = &[
    (0xB7, 0xB7), (0x300, 0x36F), (0x387, 0x387), (0x483, 0x487),
    (0x591, 0x5BD), (0x5BF, 0x5BF), (0x5C1, 0x5C2), (0x5C4, 0x5C5),
    (0x5C7, 0x5C7), (0x610, 0x61A), (0x64B, 0x65F), (0x670, 0x670),
    (0x6D6, 0x6DC), (0x6DF, 0x6E4), (0x6E7, 0x6E8), (0x6EA, 0x6ED),
    (0x711, 0x711), (0x730, 0x74A), (0x7A6, 0x7B0), (0x7EB, 0x7F3),
    (0x7FD, 0x7FD), (0x816, 0x819), (0x81B, 0x823), (0x825, 0x827),
    (0x829, 0x82D), (0x859, 0x85B), (0x897, 0x89F), (0x8CA, 0x8E1),
    (0x8E3, 0x903), (0x93A, 0x93C), (0x93E, 0x94F), (0x951, 0x957),
    (0x962, 0x963), (0x981, 0x983), (0x9BC, 0x9BC), (0x9BE, 0x9C4),
    (0x9C7, 0x9C8), (0x9CB, 0x9CD), (0x9D7, 0x9D7), (0x9E2, 0x9E3),
    (0x9FE, 0x9FE), (0xA01, 0xA03), (0xA3C, 0xA3C), (0xA3E, 0xA42),
    (0xA47, 0xA48), (0xA4B, 0xA4D), (0xA51, 0xA51), (0xA70, 0xA71),
    (0xA75, 0xA75), (0xA81, 0xA83), (0xABC, 0xABC), (0xABE, 0xAC5),
    (0xAC7, 0xAC9), (0xACB, 0xACD), (0xAE2, 0xAE3), (0xAFA, 0xAFF),
    (0xB01, 0xB03), (0xB3C, 0xB3C), (0xB3E, 0xB44), (0xB47, 0xB48),
    (0xB4B, 0xB4D), (0xB55, 0xB57), (0xB62, 0xB63), (0xB82, 0xB82),
    (0xBBE, 0xBC2), (0xBC6, 0xBC8), (0xBCA, 0xBCD), (0xBD7, 0xBD7),
    (0xC00, 0xC04), (0xC3C, 0xC3C), (0xC3E, 0xC44), (0xC46, 0xC48),
    (0xC4A, 0xC4D), (0xC55, 0xC56), (0xC62, 0xC63), (0xC81, 0xC83),
    (0xCBC, 0xCBC), (0xCBE, 0xCC4), (0xCC6, 0xCC8), (0xCCA, 0xCCD),
    (0xCD5, 0xCD6), (0xCE2, 0xCE3), (0xCF3, 0xCF3), (0xD00, 0xD03),
    (0xD3B, 0xD3C), (0xD3E, 0xD44), (0xD46, 0xD48), (0xD4A, 0xD4D),
    (0xD57, 0xD57), (0xD62, 0xD63), (0xD81, 0xD83), (0xDCA, 0xDCA),
    (0xDCF, 0xDD4), (0xDD6, 0xDD6), (0xDD8, 0xDDF), (0xDF2, 0xDF3),
    (0xE31, 0xE31), (0xE34, 0xE3A), (0xE47, 0xE4E), (0xEB1, 0xEB1),
    (0xEB4, 0xEBC), (0xEC8, 0xECE), (0xF18, 0xF19), (0xF35, 0xF35),
    (0xF37, 0xF37), (0xF39, 0xF39), (0xF3E, 0xF3F), (0xF71, 0xF84),
    (0xF86, 0xF87), (0xF8D, 0xF97), (0xF99, 0xFBC), (0xFC6, 0xFC6),
    (0x102B, 0x103E), (0x1056, 0x1059), (0x105E, 0x1060), (0x1062, 0x1064),
    (0x1067, 0x106D), (0x1071, 0x1074), (0x1082, 0x108D), (0x108F, 0x108F),
    (0x109A, 0x109D), (0x135D, 0x135F), (0x1369, 0x1371), (0x1712, 0x1715),
    (0x1732, 0x1734), (0x1752, 0x1753), (0x1772, 0x1773), (0x17B4, 0x17D3),
    (0x17DD, 0x17DD), (0x180B, 0x180D), (0x180F, 0x180F), (0x18A9, 0x18A9),
    (0x1920, 0x192B), (0x1930, 0x193B), (0x19DA, 0x19DA), (0x1A17, 0x1A1B),
    (0x1A55, 0x1A5E), (0x1A60, 0x1A7C), (0x1A7F, 0x1A7F), (0x1AB0, 0x1ABD),
    (0x1ABF, 0x1ADD), (0x1AE0, 0x1AEB), (0x1B00, 0x1B04), (0x1B34, 0x1B44),
    (0x1B6B, 0x1B73), (0x1B80, 0x1B82), (0x1BA1, 0x1BAD), (0x1BE6, 0x1BF3),
    (0x1C24, 0x1C37), (0x1CD0, 0x1CD2), (0x1CD4, 0x1CE8), (0x1CED, 0x1CED),
    (0x1CF4, 0x1CF4), (0x1CF7, 0x1CF9), (0x1DC0, 0x1DFF), (0x200C, 0x200D),
    (0x203F, 0x2040), (0x2054, 0x2054), (0x20D0, 0x20DC), (0x20E1, 0x20E1),
    (0x20E5, 0x20F0), (0x2CEF, 0x2CF1), (0x2D7F, 0x2D7F), (0x2DE0, 0x2DFF),
    (0x302A, 0x302F), (0x3099, 0x309A), (0x30FB, 0x30FB), (0xA66F, 0xA66F),
    (0xA674, 0xA67D), (0xA69E, 0xA69F), (0xA6F0, 0xA6F1), (0xA802, 0xA802),
    (0xA806, 0xA806), (0xA80B, 0xA80B), (0xA823, 0xA827), (0xA82C, 0xA82C),
    (0xA880, 0xA881), (0xA8B4, 0xA8C5), (0xA8E0, 0xA8F1), (0xA8FF, 0xA8FF),
    (0xA926, 0xA92D), (0xA947, 0xA953), (0xA980, 0xA983), (0xA9B3, 0xA9C0),
    (0xA9E5, 0xA9E5), (0xAA29, 0xAA36), (0xAA43, 0xAA43), (0xAA4C, 0xAA4D),
    (0xAA7B, 0xAA7D), (0xAAB0, 0xAAB0), (0xAAB2, 0xAAB4), (0xAAB7, 0xAAB8),
    (0xAABE, 0xAABF), (0xAAC1, 0xAAC1), (0xAAEB, 0xAAEF), (0xAAF5, 0xAAF6),
    (0xABE3, 0xABEA), (0xABEC, 0xABED), (0xFB1E, 0xFB1E), (0xFE00, 0xFE0F),
    (0xFE20, 0xFE2F), (0xFE33, 0xFE34), (0xFE4D, 0xFE4F), (0xFF3F, 0xFF3F),
    (0xFF65, 0xFF65), (0x101FD, 0x101FD), (0x102E0, 0x102E0), (0x10376, 0x1037A),
    (0x10A01, 0x10A03), (0x10A05, 0x10A06), (0x10A0C, 0x10A0F), (0x10A38, 0x10A3A),
    (0x10A3F, 0x10A3F), (0x10AE5, 0x10AE6), (0x10D24, 0x10D27), (0x10D69, 0x10D6D),
    (0x10EAB, 0x10EAC), (0x10EFA, 0x10EFF), (0x10F46, 0x10F50), (0x10F82, 0x10F85),
    (0x11000, 0x11002), (0x11038, 0x11046), (0x11070, 0x11070), (0x11073, 0x11074),
    (0x1107F, 0x11082), (0x110B0, 0x110BA), (0x110C2, 0x110C2), (0x11100, 0x11102),
    (0x11127, 0x11134), (0x11145, 0x11146), (0x11173, 0x11173), (0x11180, 0x11182),
    (0x111B3, 0x111C0), (0x111C9, 0x111CC), (0x111CE, 0x111CF), (0x1122C, 0x11237),
    (0x1123E, 0x1123E), (0x11241, 0x11241), (0x112DF, 0x112EA), (0x11300, 0x11303),
    (0x1133B, 0x1133C), (0x1133E, 0x11344), (0x11347, 0x11348), (0x1134B, 0x1134D),
    (0x11357, 0x11357), (0x11362, 0x11363), (0x11366, 0x1136C), (0x11370, 0x11374),
    (0x113B8, 0x113C0), (0x113C2, 0x113C2), (0x113C5, 0x113C5), (0x113C7, 0x113CA),
    (0x113CC, 0x113D0), (0x113D2, 0x113D2), (0x113E1, 0x113E2), (0x11435, 0x11446),
    (0x1145E, 0x1145E), (0x114B0, 0x114C3), (0x115AF, 0x115B5), (0x115B8, 0x115C0),
    (0x115DC, 0x115DD), (0x11630, 0x11640), (0x116AB, 0x116B7), (0x1171D, 0x1172B),
    (0x1182C, 0x1183A), (0x11930, 0x11935), (0x11937, 0x11938), (0x1193B, 0x1193E),
    (0x11940, 0x11940), (0x11942, 0x11943), (0x119D1, 0x119D7), (0x119DA, 0x119E0),
    (0x119E4, 0x119E4), (0x11A01, 0x11A0A), (0x11A33, 0x11A39), (0x11A3B, 0x11A3E),
    (0x11A47, 0x11A47), (0x11A51, 0x11A5B), (0x11A8A, 0x11A99), (0x11B60, 0x11B67),
    (0x11C2F, 0x11C36), (0x11C38, 0x11C3F), (0x11C92, 0x11CA7), (0x11CA9, 0x11CB6),
    (0x11D31, 0x11D36), (0x11D3A, 0x11D3A), (0x11D3C, 0x11D3D), (0x11D3F, 0x11D45),
    (0x11D47, 0x11D47), (0x11D8A, 0x11D8E), (0x11D90, 0x11D91), (0x11D93, 0x11D97),
    (0x11DE0, 0x11DE9), (0x11EF3, 0x11EF6), (0x11F00, 0x11F01), (0x11F03, 0x11F03),
    (0x11F34, 0x11F3A), (0x11F3E, 0x11F42), (0x11F5A, 0x11F5A), (0x13440, 0x13440),
    (0x13447, 0x13455), (0x1611E, 0x1612F), (0x16AF0, 0x16AF4), (0x16B30, 0x16B36),
    (0x16F4F, 0x16F4F), (0x16F51, 0x16F87), (0x16F8F, 0x16F92), (0x16FE4, 0x16FE4),
    (0x16FF0, 0x16FF1), (0x1BC9D, 0x1BC9E), (0x1CF00, 0x1CF2D), (0x1CF30, 0x1CF46),
    (0x1D165, 0x1D169), (0x1D16D, 0x1D172), (0x1D17B, 0x1D182), (0x1D185, 0x1D18B),
    (0x1D1AA, 0x1D1AD), (0x1D242, 0x1D244), (0x1DA00, 0x1DA36), (0x1DA3B, 0x1DA6C),
    (0x1DA75, 0x1DA75), (0x1DA84, 0x1DA84), (0x1DA9B, 0x1DA9F), (0x1DAA1, 0x1DAAF),
    (0x1E000, 0x1E006), (0x1E008, 0x1E018), (0x1E01B, 0x1E021), (0x1E023, 0x1E024),
    (0x1E026, 0x1E02A), (0x1E08F, 0x1E08F), (0x1E130, 0x1E136), (0x1E2AE, 0x1E2AE),
    (0x1E2EC, 0x1E2EF), (0x1E4EC, 0x1E4EF), (0x1E5EE, 0x1E5EF), (0x1E6E3, 0x1E6E3),
    (0x1E6E6, 0x1E6E6), (0x1E6EE, 0x1E6EF), (0x1E6F5, 0x1E6F5), (0x1E8D0, 0x1E8D6),
    (0x1E944, 0x1E94A), (0xE0100, 0xE01EF),
];

#[inline]
fn in_unicode_ranges(cp: u32, ranges: &[(u32, u32)]) -> bool {
    ranges
        .binary_search_by(|&(lo, hi)| {
            if cp < lo {
                std::cmp::Ordering::Greater
            } else if cp > hi {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

#[inline]
fn is_ident_start_char(ch: char) -> bool {
    if ch.is_ascii() {
        return is_ident_start_byte(ch as u8);
    }
    if ch == '\u{2E2F}' {
        return false;
    }
    ch.is_alphabetic() || in_unicode_ranges(ch as u32, EXTRA_ID_START_RANGES)
}

#[inline]
fn is_ident_continue_char(ch: char) -> bool {
    if ch.is_ascii() {
        return is_ident_continue_byte(ch as u8);
    }
    if ch == '\u{2E2F}' {
        return false;
    }
    let cp = ch as u32;
    ch.is_alphanumeric()
        || in_unicode_ranges(cp, EXTRA_ID_CONTINUE_RANGES)
        || in_unicode_ranges(cp, EXTRA_ID_START_RANGES)
}

#[inline]
fn is_unicode_whitespace(ch: char) -> bool {
    matches!(
        ch,
        '\u{00A0}'
            | '\u{1680}'
            | '\u{2000}'..='\u{200A}'
            | '\u{202F}'
            | '\u{205F}'
            | '\u{3000}'
            | '\u{FEFF}'
    )
}

fn validate_regexp_pattern(
    pattern: &str,
    flags: &str,
    slash_start: usize,
    end_pos: usize,
) -> Result<(), LexError> {
    let span = Span::new(slash_start as u32, end_pos as u32);
    let has_u = flags.contains('u');
    let has_v = flags.contains('v');
    let u_mode = has_u || has_v;

    let mut v = RegExpValidator {
        src: pattern,
        bytes: pattern.as_bytes(),
        pos: 0,
        has_v,
        u_mode,
        span,
        total_captures: 0,
        group_names: HashSet::new(),
    };
    v.prescan()?;
    v.pos = 0;
    v.validate_disjunction(false)?;
    if v.pos != v.bytes.len() {
        return Err(v.err("Unmatched ')' in regular expression"));
    }
    Ok(())
}

struct PrescanFrame {
    branch_names: HashSet<String>,
    union_names: HashSet<String>,
}

struct RegExpValidator<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    has_v: bool,
    u_mode: bool,
    span: Span,
    total_captures: u32,
    group_names: HashSet<String>,
}

impl<'a> RegExpValidator<'a> {
    fn err(&self, msg: impl Into<String>) -> LexError {
        LexError {
            message: msg.into(),
            span: self.span,
        }
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    #[inline]
    fn next_char(&mut self) -> Option<char> {
        if self.pos >= self.bytes.len() {
            return None;
        }
        let b = self.bytes[self.pos];
        if b.is_ascii() {
            self.pos += 1;
            Some(b as char)
        } else {
            let ch = self.src[self.pos..].chars().next()?;
            self.pos += ch.len_utf8();
            Some(ch)
        }
    }

    fn prescan(&mut self) -> Result<(), LexError> {
        let mut frames = vec![PrescanFrame {
            branch_names: HashSet::new(),
            union_names: HashSet::new(),
        }];
        let mut class_depth: usize = 0;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            match b {
                b'\\' => {
                    self.pos += 1;
                    if self.pos >= self.bytes.len() {
                        return Err(self.err("Trailing backslash in regular expression"));
                    }
                    let _ = self.next_char();
                }
                b'[' => {
                    self.pos += 1;
                    if class_depth == 0 || self.has_v {
                        class_depth += 1;
                    }
                }
                b']' if class_depth > 0 => {
                    self.pos += 1;
                    class_depth -= 1;
                }
                b'(' if class_depth == 0 => {
                    self.pos += 1;
                    if self.peek() == Some(b'?') {
                        self.pos += 1;
                        match self.peek() {
                            Some(b':') | Some(b'=') | Some(b'!') => {
                                self.pos += 1;
                            }
                            Some(b'<') => {
                                self.pos += 1;
                                match self.peek() {
                                    Some(b'=') | Some(b'!') => {
                                        self.pos += 1;
                                    }
                                    _ => {
                                        let name = self.parse_group_name()?;
                                        // Check duplicate in any active branch
                                        for f in &frames {
                                            if f.branch_names.contains(&name) {
                                                return Err(self.err(format!(
                                                    "Duplicate capture group name '{name}'"
                                                )));
                                            }
                                        }
                                        frames.last_mut().unwrap().branch_names.insert(name.clone());
                                        self.group_names.insert(name);
                                        self.total_captures += 1;
                                    }
                                }
                            }
                            Some(b'i' | b'm' | b's' | b'-') => {
                                self.parse_group_modifiers()?;
                            }
                            _ => {
                                return Err(self.err("Invalid group in regular expression"));
                            }
                        }
                    } else {
                        self.total_captures += 1;
                    }
                    frames.push(PrescanFrame {
                        branch_names: HashSet::new(),
                        union_names: HashSet::new(),
                    });
                }
                b'|' if class_depth == 0 => {
                    self.pos += 1;
                    let top = frames.last_mut().unwrap();
                    for name in top.branch_names.drain() {
                        top.union_names.insert(name);
                    }
                }
                b')' if class_depth == 0 => {
                    self.pos += 1;
                    if frames.len() <= 1 {
                        return Err(self.err("Unmatched ')' in regular expression"));
                    }
                    let mut closed = frames.pop().unwrap();
                    for name in closed.branch_names.drain() {
                        closed.union_names.insert(name);
                    }
                    let parent = frames.last_mut().unwrap();
                    for name in closed.union_names {
                        if !parent.branch_names.insert(name.clone()) {
                            return Err(self.err(format!(
                                "Duplicate capture group name '{name}'"
                            )));
                        }
                    }
                }
                _ => {
                    let _ = self.next_char();
                }
            }
        }
        if class_depth > 0 {
            return Err(self.err("Unterminated character class in regular expression"));
        }
        if frames.len() > 1 {
            return Err(self.err("Unterminated group in regular expression"));
        }
        Ok(())
    }

    fn parse_group_modifiers(&mut self) -> Result<(), LexError> {
        let mut add_mask: u8 = 0;
        let mut rem_mask: u8 = 0;
        let mut in_rem = false;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            match b {
                b':' => {
                    self.pos += 1;
                    if add_mask == 0 && rem_mask == 0 {
                        return Err(self.err("Invalid empty regular expression modifier group"));
                    }
                    return Ok(());
                }
                b'-' => {
                    if in_rem {
                        return Err(self.err("Multiple '-' in regular expression modifiers"));
                    }
                    in_rem = true;
                    self.pos += 1;
                }
                b'i' | b'm' | b's' => {
                    let bit = match b {
                        b'i' => 1,
                        b'm' => 2,
                        b's' => 4,
                        _ => unreachable!(),
                    };
                    if in_rem {
                        if (rem_mask & bit) != 0 || (add_mask & bit) != 0 {
                            return Err(self.err("Repeated modifier flag in regular expression"));
                        }
                        rem_mask |= bit;
                    } else {
                        if (add_mask & bit) != 0 {
                            return Err(self.err("Repeated modifier flag in regular expression"));
                        }
                        add_mask |= bit;
                    }
                    self.pos += 1;
                }
                _ => {
                    return Err(self.err("Invalid modifier flag in regular expression"));
                }
            }
        }
        Err(self.err("Unterminated modifier group in regular expression"))
    }

    fn parse_group_name(&mut self) -> Result<String, LexError> {
        let mut name = String::new();
        let mut first = true;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'>' {
                self.pos += 1;
                if name.is_empty() {
                    return Err(self.err("Empty capture group name"));
                }
                return Ok(name);
            }
            let ch = if b == b'\\' {
                self.pos += 1;
                if self.peek() != Some(b'u') {
                    return Err(self.err("Invalid escape in capture group name"));
                }
                self.pos += 1;
                let cp = self.read_regex_unicode_escape_cp(true)?;
                char::from_u32(cp)
                    .ok_or_else(|| self.err("Invalid Unicode code point in capture group name"))?
            } else {
                self.next_char()
                    .ok_or_else(|| self.err("Unterminated capture group name"))?
            };
            if first {
                if !is_ident_start_char(ch) {
                    return Err(self.err("Invalid start character in capture group name"));
                }
                first = false;
            } else if !is_ident_continue_char(ch) {
                return Err(self.err("Invalid character in capture group name"));
            }
            name.push(ch);
        }
        Err(self.err("Unterminated capture group name"))
    }

    fn read_hex_u32(&mut self, count: usize) -> Option<u32> {
        if self.pos + count > self.bytes.len() {
            return None;
        }
        let s = std::str::from_utf8(&self.bytes[self.pos..self.pos + count]).ok()?;
        let val = u32::from_str_radix(s, 16).ok()?;
        self.pos += count;
        Some(val)
    }

    /// Parse after `\u` has been consumed. Handles `\u{...}` and `\uXXXX` (with surrogate pair combining).
    fn read_regex_unicode_escape_cp(&mut self, combine_surrogates: bool) -> Result<u32, LexError> {
        if self.peek() == Some(b'{') {
            self.pos += 1;
            let start = self.pos;
            while self.pos < self.bytes.len() && self.bytes[self.pos] != b'}' {
                self.pos += 1;
            }
            if self.peek() != Some(b'}') || self.pos == start {
                return Err(self.err("Invalid Unicode escape in regular expression"));
            }
            let hex = &self.src[start..self.pos];
            self.pos += 1;
            let mut val: u32 = 0;
            for b in hex.bytes() {
                let d = match b {
                    b'0'..=b'9' => (b - b'0') as u32,
                    b'a'..=b'f' => (b - b'a' + 10) as u32,
                    b'A'..=b'F' => (b - b'A' + 10) as u32,
                    _ => return Err(self.err("Invalid Unicode escape in regular expression")),
                };
                val = val.saturating_mul(16).saturating_add(d);
                if val > 0x10_FFFF {
                    return Err(self.err("Unicode escape out of range in regular expression"));
                }
            }
            return Ok(val);
        }
        let code = self
            .read_hex_u32(4)
            .ok_or_else(|| self.err("Invalid \\u escape in regular expression"))?;
        if combine_surrogates
            && (0xD800..=0xDBFF).contains(&code)
            && self.bytes.get(self.pos..self.pos + 2) == Some(b"\\u")
        {
            let saved = self.pos;
            self.pos += 2;
            if let Some(low) = self.read_hex_u32(4) {
                if (0xDC00..=0xDFFF).contains(&low) {
                    return Ok(0x10000 + (((code - 0xD800) << 10) | (low - 0xDC00)));
                }
            }
            self.pos = saved;
        }
        Ok(code)
    }

    fn validate_disjunction(&mut self, in_group: bool) -> Result<(), LexError> {
        let mut can_quantify = false;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            match b {
                b'|' => {
                    self.pos += 1;
                    can_quantify = false;
                }
                b')' => {
                    if in_group {
                        return Ok(());
                    }
                    return Err(self.err("Unmatched ')' in regular expression"));
                }
                b'^' | b'$' => {
                    self.pos += 1;
                    can_quantify = false;
                }
                b'*' | b'+' | b'?' => {
                    if !can_quantify {
                        return Err(self.err("Nothing to repeat in regular expression"));
                    }
                    self.pos += 1;
                    if self.peek() == Some(b'?') {
                        self.pos += 1;
                    }
                    can_quantify = false;
                }
                b'{' => {
                    if let Some((min, max)) = self.try_parse_brace_quantifier() {
                        if !can_quantify {
                            return Err(self.err("Nothing to repeat in regular expression"));
                        }
                        if let Some(mx) = max {
                            if min > mx {
                                return Err(self.err("Numbers out of order in {} quantifier"));
                            }
                        }
                        if self.peek() == Some(b'?') {
                            self.pos += 1;
                        }
                        can_quantify = false;
                    } else if self.u_mode {
                        return Err(self.err("Lone quantifier bracket '{'"));
                    } else {
                        self.pos += 1;
                        can_quantify = true;
                    }
                }
                b'}' | b']' => {
                    if self.u_mode {
                        return Err(self.err("Lone closing bracket in regular expression"));
                    }
                    self.pos += 1;
                    can_quantify = true;
                }
                b'(' => {
                    self.pos += 1;
                    let mut quantifiable = true;
                    if self.peek() == Some(b'?') {
                        self.pos += 1;
                        match self.peek() {
                            Some(b':') => {
                                self.pos += 1;
                            }
                            Some(b'=') | Some(b'!') => {
                                self.pos += 1;
                                // Lookahead is only quantifiable in non-Unicode Annex B mode
                                quantifiable = !self.u_mode;
                            }
                            Some(b'<') => {
                                self.pos += 1;
                                match self.peek() {
                                    Some(b'=') | Some(b'!') => {
                                        self.pos += 1;
                                        // Lookbehind is NEVER quantifiable
                                        quantifiable = false;
                                    }
                                    _ => {
                                        let _ = self.parse_group_name()?;
                                    }
                                }
                            }
                            Some(b'i' | b'm' | b's' | b'-') => {
                                self.parse_group_modifiers()?;
                            }
                            _ => return Err(self.err("Invalid group in regular expression")),
                        }
                    }
                    self.validate_disjunction(true)?;
                    if self.peek() != Some(b')') {
                        return Err(self.err("Unterminated group in regular expression"));
                    }
                    self.pos += 1;
                    can_quantify = quantifiable;
                }
                b'[' => {
                    self.pos += 1;
                    if self.has_v {
                        self.validate_v_class()?;
                    } else {
                        self.validate_class()?;
                    }
                    can_quantify = true;
                }
                b'\\' => {
                    self.pos += 1;
                    can_quantify = self.validate_escape_outside_class()?;
                }
                _ => {
                    let _ = self.next_char();
                    can_quantify = true;
                }
            }
        }
        Ok(())
    }

    /// Tries to parse `{n}`, `{n,}`, `{n,m}` at current `self.pos` (pointing at `{`).
    /// On failure, restores `self.pos` and returns `None`.
    fn try_parse_brace_quantifier(&mut self) -> Option<(u64, Option<u64>)> {
        let saved = self.pos;
        self.pos += 1; // skip '{'
        let d1_start = self.pos;
        let mut min: u64 = 0;
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            min = min.saturating_mul(10).saturating_add((self.bytes[self.pos] - b'0') as u64);
            self.pos += 1;
        }
        if self.pos == d1_start {
            self.pos = saved;
            return None;
        }
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Some((min, Some(min)));
        }
        if self.peek() != Some(b',') {
            self.pos = saved;
            return None;
        }
        self.pos += 1; // skip ','
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Some((min, None));
        }
        let d2_start = self.pos;
        let mut max: u64 = 0;
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            max = max.saturating_mul(10).saturating_add((self.bytes[self.pos] - b'0') as u64);
            self.pos += 1;
        }
        if self.pos == d2_start || self.peek() != Some(b'}') {
            self.pos = saved;
            return None;
        }
        self.pos += 1; // skip '}'
        Some((min, Some(max)))
    }

    /// Returns whether the escape atom is quantifiable (`false` for `\b`/`\B`).
    fn validate_escape_outside_class(&mut self) -> Result<bool, LexError> {
        let Some(b) = self.peek() else {
            return Err(self.err("Trailing backslash in regular expression"));
        };
        match b {
            b'b' | b'B' => {
                self.pos += 1;
                Ok(false)
            }
            b'd' | b'D' | b's' | b'S' | b'w' | b'W' | b'f' | b'n' | b'r' | b't' | b'v' => {
                self.pos += 1;
                Ok(true)
            }
            b'0' => {
                self.pos += 1;
                if self.u_mode && self.peek().is_some_and(|c| c.is_ascii_digit()) {
                    return Err(self.err("Invalid decimal escape in Unicode regular expression"));
                }
                Ok(true)
            }
            b'1'..=b'9' => {
                let mut num: u32 = 0;
                while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                    num = num.saturating_mul(10).saturating_add((self.bytes[self.pos] - b'0') as u32);
                    self.pos += 1;
                }
                if self.u_mode && num > self.total_captures {
                    return Err(self.err("Invalid decimal backreference in Unicode regular expression"));
                }
                Ok(true)
            }
            b'x' => {
                self.pos += 1;
                if self.u_mode {
                    if self.read_hex_u32(2).is_none() {
                        return Err(self.err("Invalid \\x escape in Unicode regular expression"));
                    }
                } else {
                    let saved = self.pos;
                    if self.read_hex_u32(2).is_none() {
                        self.pos = saved;
                    }
                }
                Ok(true)
            }
            b'u' => {
                self.pos += 1;
                if self.u_mode {
                    let _ = self.read_regex_unicode_escape_cp(true)?;
                } else {
                    let saved = self.pos;
                    if self.read_hex_u32(4).is_none() {
                        self.pos = saved;
                    }
                }
                Ok(true)
            }
            b'c' => {
                self.pos += 1;
                if let Some(nb) = self.peek() {
                    if nb.is_ascii_alphabetic() {
                        self.pos += 1;
                        return Ok(true);
                    }
                }
                if self.u_mode {
                    return Err(self.err("Invalid control escape in Unicode regular expression"));
                }
                Ok(true)
            }
            b'k' => {
                self.pos += 1;
                if self.u_mode || !self.group_names.is_empty() {
                    if self.peek() != Some(b'<') {
                        return Err(self.err("Invalid \\k named backreference"));
                    }
                    self.pos += 1;
                    let name = self.parse_group_name()?;
                    if !self.group_names.contains(&name) {
                        return Err(self.err(format!("Undefined named capture group '{name}'")));
                    }
                }
                Ok(true)
            }
            b'p' | b'P' => {
                let negated = b == b'P';
                self.pos += 1;
                if self.u_mode {
                    let _ = self.validate_property_escape(negated)?;
                }
                Ok(true)
            }
            b'^' | b'$' | b'\\' | b'.' | b'*' | b'+' | b'?' | b'(' | b')' | b'[' | b']'
            | b'{' | b'}' | b'|' | b'/' => {
                self.pos += 1;
                Ok(true)
            }
            _ => {
                if self.u_mode {
                    return Err(self.err("Invalid escape in Unicode regular expression"));
                }
                let _ = self.next_char();
                Ok(true)
            }
        }
    }

    /// Parses `{Property}` right after `\p` or `\P`. Returns `may_contain_strings`.
    fn validate_property_escape(&mut self, negated: bool) -> Result<bool, LexError> {
        if self.peek() != Some(b'{') {
            return Err(self.err("Expected '{' after \\p or \\P"));
        }
        self.pos += 1;
        let start = self.pos;
        while self.pos < self.bytes.len() && self.bytes[self.pos] != b'}' {
            self.pos += 1;
        }
        if self.peek() != Some(b'}') {
            return Err(self.err("Unterminated Unicode property escape"));
        }
        let inner = &self.src[start..self.pos];
        self.pos += 1;
        validate_unicode_property(inner, negated, self.has_v).map_err(|msg| self.err(msg))
    }

    fn validate_class(&mut self) -> Result<(), LexError> {
        if self.peek() == Some(b'^') {
            self.pos += 1;
        }
        let mut prev: Option<ClassAtomInternal> = None;
        while self.pos < self.bytes.len() {
            if self.peek() == Some(b']') {
                self.pos += 1;
                return Ok(());
            }
            if self.peek() == Some(b'-')
                && prev.is_some()
                && self.bytes.get(self.pos + 1) != Some(&b']')
                && self.pos + 1 < self.bytes.len()
            {
                self.pos += 1; // consume '-'
                let rhs = self.read_class_atom()?;
                match (prev.unwrap(), rhs) {
                    (ClassAtomInternal::Char(a), ClassAtomInternal::Char(b)) => {
                        if a > b {
                            return Err(self.err("Range out of order in character class"));
                        }
                    }
                    _ => {
                        if self.u_mode {
                            return Err(self.err("Invalid character class range in Unicode mode"));
                        }
                    }
                }
                prev = None;
                continue;
            }
            let atom = self.read_class_atom()?;
            prev = Some(atom);
        }
        Err(self.err("Unterminated character class in regular expression"))
    }

    fn read_class_atom(&mut self) -> Result<ClassAtomInternal, LexError> {
        let Some(b) = self.peek() else {
            return Err(self.err("Unterminated character class"));
        };
        if b == b'\\' {
            self.pos += 1;
            let Some(eb) = self.peek() else {
                return Err(self.err("Trailing backslash in character class"));
            };
            match eb {
                b'd' | b'D' | b's' | b'S' | b'w' | b'W' => {
                    self.pos += 1;
                    Ok(ClassAtomInternal::ClassEscape)
                }
                b'p' | b'P' => {
                    let negated = eb == b'P';
                    self.pos += 1;
                    if self.u_mode {
                        let _ = self.validate_property_escape(negated)?;
                        Ok(ClassAtomInternal::ClassEscape)
                    } else {
                        Ok(ClassAtomInternal::Char(eb as u32))
                    }
                }
                b'b' => {
                    self.pos += 1;
                    Ok(ClassAtomInternal::Char(0x08))
                }
                b'f' => {
                    self.pos += 1;
                    Ok(ClassAtomInternal::Char(0x0C))
                }
                b'n' => {
                    self.pos += 1;
                    Ok(ClassAtomInternal::Char(0x0A))
                }
                b'r' => {
                    self.pos += 1;
                    Ok(ClassAtomInternal::Char(0x0D))
                }
                b't' => {
                    self.pos += 1;
                    Ok(ClassAtomInternal::Char(0x09))
                }
                b'v' => {
                    self.pos += 1;
                    Ok(ClassAtomInternal::Char(0x0B))
                }
                b'0' => {
                    self.pos += 1;
                    if self.u_mode && self.peek().is_some_and(|c| c.is_ascii_digit()) {
                        return Err(self.err("Invalid decimal escape in Unicode character class"));
                    }
                    Ok(ClassAtomInternal::Char(0))
                }
                b'1'..=b'9' => {
                    if self.u_mode {
                        return Err(self.err("Invalid decimal escape in Unicode character class"));
                    }
                    // Annex B octal escape inside character class
                    let mut val = (eb - b'0') as u32;
                    self.pos += 1;
                    if eb <= b'7' {
                        let max_more = if eb <= b'3' { 2 } else { 1 };
                        for _ in 0..max_more {
                            if let Some(nb) = self.peek() {
                                if (b'0'..=b'7').contains(&nb) {
                                    let cand = val * 8 + (nb - b'0') as u32;
                                    if cand <= 0xFF {
                                        val = cand;
                                        self.pos += 1;
                                        continue;
                                    }
                                }
                            }
                            break;
                        }
                    }
                    Ok(ClassAtomInternal::Char(val))
                }
                b'x' => {
                    self.pos += 1;
                    if let Some(val) = self.read_hex_u32(2) {
                        Ok(ClassAtomInternal::Char(val))
                    } else if self.u_mode {
                        Err(self.err("Invalid \\x escape in Unicode character class"))
                    } else {
                        Ok(ClassAtomInternal::Char(b'x' as u32))
                    }
                }
                b'u' => {
                    self.pos += 1;
                    if self.u_mode {
                        let cp = self.read_regex_unicode_escape_cp(true)?;
                        Ok(ClassAtomInternal::Char(cp))
                    } else {
                        let saved = self.pos;
                        if let Some(val) = self.read_hex_u32(4) {
                            Ok(ClassAtomInternal::Char(val))
                        } else {
                            self.pos = saved;
                            Ok(ClassAtomInternal::Char(b'u' as u32))
                        }
                    }
                }
                b'c' => {
                    self.pos += 1;
                    if let Some(nb) = self.peek() {
                        if nb.is_ascii_alphabetic() || (!self.u_mode && (nb.is_ascii_digit() || nb == b'_')) {
                            self.pos += 1;
                            return Ok(ClassAtomInternal::Char((nb % 32) as u32));
                        }
                    }
                    if self.u_mode {
                        Err(self.err("Invalid \\c escape in Unicode character class"))
                    } else {
                        Ok(ClassAtomInternal::Char(b'c' as u32))
                    }
                }
                b'^' | b'$' | b'\\' | b'.' | b'*' | b'+' | b'?' | b'(' | b')' | b'[' | b']'
                | b'{' | b'}' | b'|' | b'/' | b'-' => {
                    self.pos += 1;
                    Ok(ClassAtomInternal::Char(eb as u32))
                }
                _ => {
                    if self.u_mode {
                        Err(self.err("Invalid escape in Unicode character class"))
                    } else {
                        let ch = self.next_char().unwrap();
                        Ok(ClassAtomInternal::Char(ch as u32))
                    }
                }
            }
        } else {
            let ch = self.next_char().unwrap();
            Ok(ClassAtomInternal::Char(ch as u32))
        }
    }

    /// Validates an ES2024 `v`-mode character class `[...]`. Returns `may_contain_strings`.
    fn validate_v_class(&mut self) -> Result<bool, LexError> {
        let negated = if self.peek() == Some(b'^') {
            self.pos += 1;
            true
        } else {
            false
        };
        let mut may_contain_strings = false;
        let mut set_op: Option<u8> = None; // b'&' or b'-'
        let mut expect_operand = false;
        let mut operand_count: usize = 0;
        let mut saw_range = false;
        let mut prev_char: Option<u32> = None;

        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b']' {
                if expect_operand {
                    return Err(self.err("Expected operand after set operator in 'v' class"));
                }
                self.pos += 1;
                if negated && may_contain_strings {
                    return Err(
                        self.err("Negated character class cannot contain properties of strings")
                    );
                }
                return Ok(if negated { false } else { may_contain_strings });
            }
            // Check set operators `&&` (lookahead != '&') and `--`
            if (b == b'&' && self.bytes.get(self.pos + 1) == Some(&b'&'))
                || (b == b'-' && self.bytes.get(self.pos + 1) == Some(&b'-'))
            {
                if operand_count == 0
                    || expect_operand
                    || (set_op.is_none() && (operand_count > 1 || saw_range))
                {
                    return Err(self.err("Invalid set operator position in 'v' class"));
                }
                if b == b'&' && self.bytes.get(self.pos + 2) == Some(&b'&') {
                    return Err(self.err("Reserved '&&&' in 'v' class"));
                }
                if let Some(prev_op) = set_op {
                    if prev_op != b {
                        return Err(self.err("Cannot mix '&&' and '--' in same 'v' class"));
                    }
                } else {
                    set_op = Some(b);
                }
                self.pos += 2;
                expect_operand = true;
                prev_char = None;
                continue;
            }
            // Check range `-`
            if b == b'-' && !expect_operand {
                if set_op.is_some() {
                    return Err(
                        self.err("Cannot use character range with set operator in 'v' class")
                    );
                }
                if let Some(lhs_cp) = prev_char {
                    self.pos += 1;
                    let (rhs_opt, _) = self.read_v_class_operand()?;
                    let Some(rhs_cp) = rhs_opt else {
                        return Err(self.err("Invalid range endpoint in 'v' character class"));
                    };
                    if lhs_cp > rhs_cp {
                        return Err(self.err("Range out of order in 'v' character class"));
                    }
                    saw_range = true;
                    prev_char = None;
                    continue;
                } else {
                    return Err(self.err("Unescaped '-' in 'v' character class"));
                }
            }
            // Check forbidden double punctuators
            if matches!(
                b,
                b'!' | b'#' | b'$' | b'%' | b'*' | b'+' | b',' | b'.' | b':' | b';' | b'<'
                    | b'=' | b'>' | b'?' | b'@' | b'^' | b'`' | b'~'
            ) && self.bytes.get(self.pos + 1) == Some(&b)
            {
                return Err(self.err("Reserved double punctuator in 'v' character class"));
            }
            if set_op.is_some() && !expect_operand {
                return Err(self.err("Expected set operator in 'v' character class"));
            }
            let (single_cp, elem_strings) = self.read_v_class_operand()?;
            match set_op {
                None => {
                    if operand_count == 0 {
                        may_contain_strings = elem_strings;
                    } else {
                        may_contain_strings |= elem_strings;
                    }
                }
                Some(b'&') => {
                    may_contain_strings &= elem_strings;
                }
                Some(b'-') => {
                    // Subtraction A -- B -- C preserves only A's may_contain_strings
                }
                _ => unreachable!(),
            }
            operand_count += 1;
            expect_operand = false;
            prev_char = single_cp;
        }
        Err(self.err("Unterminated 'v' character class"))
    }

    /// Reads one operand in a `v`-mode character class. Returns `(Option<single_cp>, may_contain_strings)`.
    fn read_v_class_operand(&mut self) -> Result<(Option<u32>, bool), LexError> {
        let Some(b) = self.peek() else {
            return Err(self.err("Unterminated 'v' character class"));
        };
        match b {
            b'[' => {
                self.pos += 1;
                let has_str = self.validate_v_class()?;
                Ok((None, has_str))
            }
            b'(' | b')' | b']' | b'{' | b'}' | b'/' | b'-' | b'|' => {
                Err(self.err("Unescaped syntax character in 'v' character class"))
            }
            b'\\' => {
                self.pos += 1;
                let Some(eb) = self.peek() else {
                    return Err(self.err("Trailing backslash in 'v' character class"));
                };
                match eb {
                    b'd' | b'D' | b's' | b'S' | b'w' | b'W' => {
                        self.pos += 1;
                        Ok((None, false))
                    }
                    b'p' | b'P' => {
                        let negated = eb == b'P';
                        self.pos += 1;
                        let has_str = self.validate_property_escape(negated)?;
                        Ok((None, has_str))
                    }
                    b'q' => {
                        self.pos += 1;
                        let has_str = self.validate_v_string_disjunction()?;
                        Ok((None, has_str))
                    }
                    b'b' => {
                        self.pos += 1;
                        Ok((Some(0x08), false))
                    }
                    b'f' => {
                        self.pos += 1;
                        Ok((Some(0x0C), false))
                    }
                    b'n' => {
                        self.pos += 1;
                        Ok((Some(0x0A), false))
                    }
                    b'r' => {
                        self.pos += 1;
                        Ok((Some(0x0D), false))
                    }
                    b't' => {
                        self.pos += 1;
                        Ok((Some(0x09), false))
                    }
                    b'v' => {
                        self.pos += 1;
                        Ok((Some(0x0B), false))
                    }
                    b'0' => {
                        self.pos += 1;
                        if self.peek().is_some_and(|c| c.is_ascii_digit()) {
                            return Err(self.err("Invalid decimal escape in 'v' character class"));
                        }
                        Ok((Some(0), false))
                    }
                    b'x' => {
                        self.pos += 1;
                        let val = self
                            .read_hex_u32(2)
                            .ok_or_else(|| self.err("Invalid \\x escape in 'v' character class"))?;
                        Ok((Some(val), false))
                    }
                    b'u' => {
                        self.pos += 1;
                        let cp = self.read_regex_unicode_escape_cp(true)?;
                        Ok((Some(cp), false))
                    }
                    b'c' => {
                        self.pos += 1;
                        let Some(nb) = self.peek() else {
                            return Err(self.err("Invalid \\c escape in 'v' character class"));
                        };
                        if !nb.is_ascii_alphabetic() {
                            return Err(self.err("Invalid \\c escape in 'v' character class"));
                        }
                        self.pos += 1;
                        Ok((Some((nb % 32) as u32), false))
                    }
                    b'^' | b'$' | b'\\' | b'.' | b'*' | b'+' | b'?' | b'(' | b')' | b'[' | b']'
                    | b'{' | b'}' | b'|' | b'/' | b'-' | b'&' | b'!' | b'#' | b'%' | b','
                    | b':' | b';' | b'<' | b'=' | b'>' | b'@' | b'`' | b'~' => {
                        self.pos += 1;
                        Ok((Some(eb as u32), false))
                    }
                    _ => Err(self.err("Invalid escape in 'v' character class")),
                }
            }
            _ => {
                let ch = self.next_char().unwrap();
                Ok((Some(ch as u32), false))
            }
        }
    }

    /// Parses `{str1|str2|...}` right after `\q` in `v` mode. Returns `may_contain_strings`.
    fn validate_v_string_disjunction(&mut self) -> Result<bool, LexError> {
        if self.peek() != Some(b'{') {
            return Err(self.err("Expected '{' after \\q in 'v' mode"));
        }
        self.pos += 1;
        let mut may_contain_strings = false;
        let mut cur_len = 0usize;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            match b {
                b'}' => {
                    self.pos += 1;
                    if cur_len != 1 {
                        may_contain_strings = true;
                    }
                    return Ok(may_contain_strings);
                }
                b'|' => {
                    self.pos += 1;
                    if cur_len != 1 {
                        may_contain_strings = true;
                    }
                    cur_len = 0;
                }
                b'(' | b')' | b'[' | b']' | b'{' | b'/' | b'-' => {
                    return Err(self.err("Unescaped syntax character in \\q{...}"));
                }
                b'&' | b'!' | b'#' | b'$' | b'%' | b'*' | b'+' | b',' | b'.' | b':' | b';'
                | b'<' | b'=' | b'>' | b'?' | b'@' | b'^' | b'`' | b'~'
                    if self.bytes.get(self.pos + 1) == Some(&b) =>
                {
                    return Err(self.err("Reserved double punctuator in \\q{...}"));
                }
                b'\\' => {
                    let (cp, _) = self.read_v_class_operand()?;
                    if cp.is_none() {
                        return Err(self.err("Invalid escape inside \\q{...}"));
                    }
                    cur_len += 1;
                }
                _ => {
                    let _ = self.next_char();
                    cur_len += 1;
                }
            }
        }
        Err(self.err("Unterminated \\q{...} in 'v' mode"))
    }
}

#[derive(Clone, Copy)]
enum ClassAtomInternal {
    Char(u32),
    ClassEscape,
}

fn validate_unicode_property(
    inner: &str,
    negated: bool,
    has_v: bool,
) -> Result<bool, &'static str> {
    if inner.is_empty() {
        return Err("Empty Unicode property escape");
    }
    if !inner
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'=')
    {
        return Err("Invalid character in Unicode property escape");
    }
    if let Some((prop, val)) = inner.split_once('=') {
        if val.is_empty() || val.contains('=') {
            return Err("Invalid Unicode property value");
        }
        match prop {
            "General_Category" | "gc" => {
                if is_general_category_value(val) {
                    Ok(false)
                } else {
                    Err("Invalid General_Category value in Unicode property escape")
                }
            }
            "Script" | "sc" | "Script_Extensions" | "scx" => {
                if is_unicode_script_value(val) {
                    Ok(false)
                } else {
                    Err("Invalid Script value in Unicode property escape")
                }
            }
            _ => Err("Invalid or binary Unicode property with value"),
        }
    } else if is_unicode_string_property(inner) {
        if !has_v {
            return Err("Unicode property of strings requires 'v' flag");
        }
        if negated {
            return Err("Cannot negate Unicode property of strings with \\P");
        }
        Ok(true)
    } else if is_unicode_binary_property(inner) || is_general_category_value(inner) {
        Ok(false)
    } else {
        Err("Invalid Unicode property name")
    }
}

fn is_unicode_string_property(s: &str) -> bool {
    matches!(
        s,
        "Basic_Emoji"
            | "Emoji_Keycap_Sequence"
            | "RGI_Emoji_Modifier_Sequence"
            | "RGI_Emoji_Flag_Sequence"
            | "RGI_Emoji_Tag_Sequence"
            | "RGI_Emoji_ZWJ_Sequence"
            | "RGI_Emoji"
    )
}

fn is_unicode_binary_property(s: &str) -> bool {
    matches!(
        s,
        "ASCII"
            | "ASCII_Hex_Digit"
            | "AHex"
            | "Alphabetic"
            | "Alpha"
            | "Any"
            | "Assigned"
            | "Bidi_Control"
            | "Bidi_C"
            | "Bidi_Mirrored"
            | "Bidi_M"
            | "Case_Ignorable"
            | "CI"
            | "Cased"
            | "Changes_When_Casefolded"
            | "CWCF"
            | "Changes_When_Casemapped"
            | "CWCM"
            | "Changes_When_Lowercased"
            | "CWL"
            | "Changes_When_NFKC_Casefolded"
            | "CWKCF"
            | "Changes_When_Titlecased"
            | "CWT"
            | "Changes_When_Uppercased"
            | "CWU"
            | "Dash"
            | "Default_Ignorable_Code_Point"
            | "DI"
            | "Deprecated"
            | "Dep"
            | "Diacritic"
            | "Dia"
            | "Emoji"
            | "Emoji_Component"
            | "EComp"
            | "Emoji_Modifier"
            | "EMod"
            | "Emoji_Modifier_Base"
            | "EBase"
            | "Emoji_Presentation"
            | "EPres"
            | "Extended_Pictographic"
            | "ExtPict"
            | "Extender"
            | "Ext"
            | "Grapheme_Base"
            | "Gr_Base"
            | "Grapheme_Extend"
            | "Gr_Ext"
            | "Hex_Digit"
            | "Hex"
            | "IDS_Binary_Operator"
            | "IDSB"
            | "IDS_Trinary_Operator"
            | "IDST"
            | "ID_Continue"
            | "IDC"
            | "ID_Start"
            | "IDS"
            | "Ideographic"
            | "Ideo"
            | "Join_Control"
            | "Join_C"
            | "Logical_Order_Exception"
            | "LOE"
            | "Lowercase"
            | "Lower"
            | "Math"
            | "Noncharacter_Code_Point"
            | "NChar"
            | "Pattern_Syntax"
            | "Pat_Syn"
            | "Pattern_White_Space"
            | "Pat_WS"
            | "Quotation_Mark"
            | "QMark"
            | "Radical"
            | "Regional_Indicator"
            | "RI"
            | "Sentence_Terminal"
            | "STerm"
            | "Soft_Dotted"
            | "SD"
            | "Terminal_Punctuation"
            | "Term"
            | "Unified_Ideograph"
            | "UIdeo"
            | "Uppercase"
            | "Upper"
            | "Variation_Selector"
            | "VS"
            | "White_Space"
            | "space"
            | "XID_Continue"
            | "XIDC"
            | "XID_Start"
            | "XIDS"
    )
}

fn is_general_category_value(s: &str) -> bool {
    matches!(
        s,
        "C" | "Other"
            | "Cc"
            | "Control"
            | "cntrl"
            | "Cf"
            | "Format"
            | "Cn"
            | "Unassigned"
            | "Co"
            | "Private_Use"
            | "Cs"
            | "Surrogate"
            | "L"
            | "Letter"
            | "LC"
            | "Cased_Letter"
            | "Ll"
            | "Lowercase_Letter"
            | "Lm"
            | "Modifier_Letter"
            | "Lo"
            | "Other_Letter"
            | "Lt"
            | "Titlecase_Letter"
            | "Lu"
            | "Uppercase_Letter"
            | "M"
            | "Mark"
            | "Combining_Mark"
            | "Mc"
            | "Spacing_Mark"
            | "Me"
            | "Enclosing_Mark"
            | "Mn"
            | "Nonspacing_Mark"
            | "N"
            | "Number"
            | "Nd"
            | "Decimal_Number"
            | "digit"
            | "Nl"
            | "Letter_Number"
            | "No"
            | "Other_Number"
            | "P"
            | "Punctuation"
            | "punct"
            | "Pc"
            | "Connector_Punctuation"
            | "Pd"
            | "Dash_Punctuation"
            | "Pe"
            | "Close_Punctuation"
            | "Pf"
            | "Final_Punctuation"
            | "Pi"
            | "Initial_Punctuation"
            | "Po"
            | "Other_Punctuation"
            | "Ps"
            | "Open_Punctuation"
            | "S"
            | "Symbol"
            | "Sc"
            | "Currency_Symbol"
            | "Sk"
            | "Modifier_Symbol"
            | "Sm"
            | "Math_Symbol"
            | "So"
            | "Other_Symbol"
            | "Z"
            | "Separator"
            | "Zl"
            | "Line_Separator"
            | "Zp"
            | "Paragraph_Separator"
            | "Zs"
            | "Space_Separator"
    )
}

fn is_unicode_script_value(s: &str) -> bool {
    matches!(
        s,
        "Adlam" | "Adlm"
            | "Ahom"
            | "Anatolian_Hieroglyphs" | "Hluw"
            | "Arabic" | "Arab"
            | "Armenian" | "Armn"
            | "Avestan" | "Avst"
            | "Balinese" | "Bali"
            | "Bamum" | "Bamu"
            | "Bassa_Vah" | "Bass"
            | "Batak" | "Batk"
            | "Bengali" | "Beng"
            | "Beria_Erfe" | "Berf"
            | "Bhaiksuki" | "Bhks"
            | "Bopomofo" | "Bopo"
            | "Brahmi" | "Brah"
            | "Braille" | "Brai"
            | "Buginese" | "Bugi"
            | "Buhid" | "Buhd"
            | "Canadian_Aboriginal" | "Cans"
            | "Carian" | "Cari"
            | "Caucasian_Albanian" | "Aghb"
            | "Chakma" | "Cakm"
            | "Cham"
            | "Cherokee" | "Cher"
            | "Chorasmian" | "Chrs"
            | "Common" | "Zyyy"
            | "Coptic" | "Copt" | "Qaac"
            | "Cuneiform" | "Xsux"
            | "Cypriot" | "Cprt"
            | "Cypro_Minoan" | "Cpmn"
            | "Cyrillic" | "Cyrl"
            | "Deseret" | "Dsrt"
            | "Devanagari" | "Deva"
            | "Dives_Akuru" | "Diak"
            | "Dogra" | "Dogr"
            | "Duployan" | "Dupl"
            | "Egyptian_Hieroglyphs" | "Egyp"
            | "Elbasan" | "Elba"
            | "Elymaic" | "Elym"
            | "Ethiopic" | "Ethi"
            | "Garay" | "Gara"
            | "Georgian" | "Geor"
            | "Glagolitic" | "Glag"
            | "Gothic" | "Goth"
            | "Grantha" | "Gran"
            | "Greek" | "Grek"
            | "Gujarati" | "Gujr"
            | "Gunjala_Gondi" | "Gong"
            | "Gurmukhi" | "Guru"
            | "Gurung_Khema" | "Gukh"
            | "Han" | "Hani"
            | "Hangul" | "Hang"
            | "Hanifi_Rohingya" | "Rohg"
            | "Hanunoo" | "Hano"
            | "Hatran" | "Hatr"
            | "Hebrew" | "Hebr"
            | "Hiragana" | "Hira"
            | "Imperial_Aramaic" | "Armi"
            | "Inherited" | "Zinh" | "Qaai"
            | "Inscriptional_Pahlavi" | "Phli"
            | "Inscriptional_Parthian" | "Prti"
            | "Javanese" | "Java"
            | "Kaithi" | "Kthi"
            | "Kannada" | "Knda"
            | "Katakana" | "Kana"
            | "Kawi"
            | "Kayah_Li" | "Kali"
            | "Kharoshthi" | "Khar"
            | "Khitan_Small_Script" | "Kits"
            | "Khmer" | "Khmr"
            | "Khojki" | "Khoj"
            | "Khudawadi" | "Sind"
            | "Kirat_Rai" | "Krai"
            | "Lao" | "Laoo"
            | "Latin" | "Latn"
            | "Lepcha" | "Lepc"
            | "Limbu" | "Limb"
            | "Linear_A" | "Lina"
            | "Linear_B" | "Linb"
            | "Lisu"
            | "Lycian" | "Lyci"
            | "Lydian" | "Lydi"
            | "Mahajani" | "Mahj"
            | "Makasar" | "Maka"
            | "Malayalam" | "Mlym"
            | "Mandaic" | "Mand"
            | "Manichaean" | "Mani"
            | "Marchen" | "Marc"
            | "Masaram_Gondi" | "Gonm"
            | "Medefaidrin" | "Medf"
            | "Meetei_Mayek" | "Mtei"
            | "Mende_Kikakui" | "Mend"
            | "Meroitic_Cursive" | "Merc"
            | "Meroitic_Hieroglyphs" | "Mero"
            | "Miao" | "Plrd"
            | "Modi"
            | "Mongolian" | "Mong"
            | "Mro" | "Mroo"
            | "Multani" | "Mult"
            | "Myanmar" | "Mymr"
            | "Nabataean" | "Nbat"
            | "Nag_Mundari" | "Nagm"
            | "Nandinagari" | "Nand"
            | "New_Tai_Lue" | "Talu"
            | "Newa"
            | "Nko" | "Nkoo"
            | "Nushu" | "Nshu"
            | "Nyiakeng_Puachue_Hmong" | "Hmnp"
            | "Ogham" | "Ogam"
            | "Ol_Chiki" | "Olck"
            | "Ol_Onal" | "Onao"
            | "Old_Hungarian" | "Hung"
            | "Old_Italic" | "Ital"
            | "Old_North_Arabian" | "Narb"
            | "Old_Permic" | "Perm"
            | "Old_Persian" | "Xpeo"
            | "Old_Sogdian" | "Sogo"
            | "Old_South_Arabian" | "Sarb"
            | "Old_Turkic" | "Orkh"
            | "Old_Uyghur" | "Ougr"
            | "Oriya" | "Orya"
            | "Osage" | "Osge"
            | "Osmanya" | "Osma"
            | "Pahawh_Hmong" | "Hmng"
            | "Palmyrene" | "Palm"
            | "Pau_Cin_Hau" | "Pauc"
            | "Phags_Pa" | "Phag"
            | "Phoenician" | "Phnx"
            | "Psalter_Pahlavi" | "Phlp"
            | "Rejang" | "Rjng"
            | "Runic" | "Runr"
            | "Samaritan" | "Samr"
            | "Saurashtra" | "Saur"
            | "Sharada" | "Shrd"
            | "Shavian" | "Shaw"
            | "Siddham" | "Sidd"
            | "Sidetic" | "Sidt"
            | "SignWriting" | "Sgnw"
            | "Sinhala" | "Sinh"
            | "Sogdian" | "Sogd"
            | "Sora_Sompeng" | "Sora"
            | "Soyombo" | "Soyo"
            | "Sundanese" | "Sund"
            | "Sunuwar" | "Sunu"
            | "Syloti_Nagri" | "Sylo"
            | "Syriac" | "Syrc"
            | "Tagalog" | "Tglg"
            | "Tagbanwa" | "Tagb"
            | "Tai_Le" | "Tale"
            | "Tai_Tham" | "Lana"
            | "Tai_Viet" | "Tavt"
            | "Tai_Yo" | "Tayo"
            | "Takri" | "Takr"
            | "Tamil" | "Taml"
            | "Tangsa" | "Tnsa"
            | "Tangut" | "Tang"
            | "Telugu" | "Telu"
            | "Thaana" | "Thaa"
            | "Thai"
            | "Tibetan" | "Tibt"
            | "Tifinagh" | "Tfng"
            | "Tirhuta" | "Tirh"
            | "Todhri" | "Todr"
            | "Tolong_Siki" | "Tols"
            | "Toto"
            | "Tulu_Tigalari" | "Tutg"
            | "Ugaritic" | "Ugar"
            | "Unknown" | "Zzzz"
            | "Vai" | "Vaii"
            | "Vithkuqi" | "Vith"
            | "Wancho" | "Wcho"
            | "Warang_Citi" | "Wara"
            | "Yezidi" | "Yezi"
            | "Yi" | "Yiii"
            | "Zanabazar_Square" | "Zanb"
    )
}

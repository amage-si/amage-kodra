use kodra_ast::{Atom, Interner, Span};

#[derive(Debug, Clone, PartialEq)]
pub enum TokenKind {
    Eof,
    // Literals
    Int(i32),
    Float(f64),
    Str(Box<str>),
    TemplateNoSub(Box<str>),
    TemplateHead(Box<str>),
    TemplateMid(Box<str>),
    TemplateTail(Box<str>),
    RegExp(Box<str>, Box<str>),
    Ident(Atom),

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
    pub line_before: bool,
    last_template_raw: Box<str>,
}

impl<'a> Lexer<'a> {
    pub fn new(src: &'a str) -> Self {
        let mut pos = 0;
        let bytes = src.as_bytes();
        // Skip optional UTF-8 BOM or Unix shebang (`#!...`).
        if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
            pos = 3;
        }
        if bytes[pos..].starts_with(b"#!") {
            while pos < bytes.len() && bytes[pos] != b'\n' && bytes[pos] != b'\r' {
                pos += 1;
            }
        }
        Self {
            src,
            bytes,
            pos,
            line_before: false,
            last_template_raw: Box::from(""),
        }
    }

    #[inline]
    pub fn last_template_raw(&self) -> &str {
        &self.last_template_raw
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

    fn skip_ws_and_comments(&mut self) -> Result<(), LexError> {
        self.line_before = false;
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
                        while self.pos < len
                            && self.bytes[self.pos] != b'\n'
                            && self.bytes[self.pos] != b'\r'
                        {
                            self.pos += 1;
                        }
                    } else if self.pos + 1 < len && self.bytes[self.pos + 1] == b'*' {
                        let start = self.pos as u32;
                        self.pos += 2;
                        let mut closed = false;
                        while self.pos + 1 < len {
                            let c = self.bytes[self.pos];
                            if c == b'\n' || c == b'\r' {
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
                // UTF-8 whitespace (NBSP U+00A0, BOM U+FEFF, U+2028, U+2029)
                0xC2 if self.pos + 1 < len && self.bytes[self.pos + 1] == 0xA0 => {
                    self.pos += 2;
                }
                0xE2 if self.pos + 2 < len
                    && self.bytes[self.pos + 1] == 0x80
                    && (self.bytes[self.pos + 2] == 0xA8 || self.bytes[self.pos + 2] == 0xA9) =>
                {
                    self.line_before = true;
                    self.pos += 3;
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
            });
        };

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
                    self.lex_number()?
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
            b'"' | b'\'' => self.lex_string(b)?,
            b'`' => self.lex_template(true)?,
            b'0'..=b'9' => self.lex_number()?,
            b'\\' => self.lex_ident_escaped(interner, start)?,
            c if is_ident_start_byte(c) => self.lex_ident(interner)?,
            _ if !b.is_ascii() => {
                let ch = self.src[self.pos..].chars().next().unwrap();
                if is_ident_start_char(ch) {
                    self.lex_ident(interner)?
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
        })
    }

    /// Continue lexing a template literal after a `}` that closes `${expr}`.
    pub fn next_template_tail(&mut self) -> Result<Token, LexError> {
        let start = self.pos as u32;
        let kind = self.lex_template(false)?;
        Ok(Token {
            kind,
            span: Span::new(start, self.pos as u32),
            line_before: false,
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
        let flags: Box<str> = flags_str.into();
        Ok(Token {
            kind: TokenKind::RegExp(pattern, flags),
            span: Span::new(slash_start as u32, self.pos as u32),
            line_before: false,
        })
    }

    fn lex_template(&mut self, is_head: bool) -> Result<TokenKind, LexError> {
        let start = self.pos as u32;
        if is_head {
            self.pos += 1; // skip opening '`'
        }
        let mut out = String::new();
        let mut raw = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            match b {
                b'`' => {
                    self.pos += 1;
                    self.last_template_raw = raw.into_boxed_str();
                    return Ok(if is_head {
                        TokenKind::TemplateNoSub(out.into_boxed_str())
                    } else {
                        TokenKind::TemplateTail(out.into_boxed_str())
                    });
                }
                b'$' if self.peek2() == Some(b'{') => {
                    self.pos += 2;
                    self.last_template_raw = raw.into_boxed_str();
                    return Ok(if is_head {
                        TokenKind::TemplateHead(out.into_boxed_str())
                    } else {
                        TokenKind::TemplateMid(out.into_boxed_str())
                    });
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
                        self.read_escape(&mut out, start)?;
                        raw.push_str(&self.src[esc_start..self.pos]);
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
                    out.push(ch);
                    raw.push(ch);
                }
            }
        }
        Err(LexError {
            message: "Unterminated template literal".into(),
            span: Span::new(start, self.pos as u32),
        })
    }

    fn lex_string(&mut self, quote: u8) -> Result<TokenKind, LexError> {
        let start = self.pos as u32;
        self.pos += 1; // skip opening quote
        let content_start = self.pos;
        // Fast path: scan for closing quote with zero escapes.
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == quote {
                let s: Box<str> = self.src[content_start..self.pos].into();
                self.pos += 1;
                return Ok(TokenKind::Str(s));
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
        let mut out = String::from(&self.src[content_start..self.pos]);
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == quote {
                self.pos += 1;
                return Ok(TokenKind::Str(out.into_boxed_str()));
            }
            if b == b'\\' {
                self.pos += 1;
                self.read_escape(&mut out, start)?;
            } else if b == b'\n' || b == b'\r' {
                return Err(LexError {
                    message: "Unterminated string literal".into(),
                    span: Span::new(start, self.pos as u32),
                });
            } else {
                let ch = self.src[self.pos..].chars().next().unwrap();
                self.pos += ch.len_utf8();
                out.push(ch);
            }
        }
        Err(LexError {
            message: "Unterminated string literal".into(),
            span: Span::new(start, self.pos as u32),
        })
    }

    fn read_escape(&mut self, out: &mut String, start: u32) -> Result<(), LexError> {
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
            b'0' => out.push('\0'),
            b'b' => out.push('\x08'),
            b'f' => out.push('\x0C'),
            b'v' => out.push('\x0B'),
            b'\n' => {}
            b'\r' => {
                if self.peek() == Some(b'\n') {
                    self.pos += 1;
                }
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
                    out.push(char::from_u32(code).unwrap_or('\u{FFFD}'));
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
                                out.push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
                                return Ok(());
                            }
                        }
                        self.pos = saved;
                    }
                    out.push(char::from_u32(code).unwrap_or('\u{FFFD}'));
                }
            }
            other => {
                if other.is_ascii() {
                    out.push(other as char);
                } else {
                    self.pos -= 1;
                    let ch = self.src[self.pos..].chars().next().unwrap();
                    self.pos += ch.len_utf8();
                    out.push(ch);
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

    fn lex_number(&mut self) -> Result<TokenKind, LexError> {
        let start = self.pos;
        if self.bytes[self.pos] == b'0' && self.pos + 1 < self.bytes.len() {
            match self.bytes[self.pos + 1] {
                b'x' | b'X' => {
                    self.pos += 2;
                    return self.lex_radix_int(16, start);
                }
                b'b' | b'B' => {
                    self.pos += 2;
                    return self.lex_radix_int(2, start);
                }
                b'o' | b'O' => {
                    self.pos += 2;
                    return self.lex_radix_int(8, start);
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
                    // If followed by `.` or `e`/`E`, parse as regular decimal float (e.g. `010.5`, `010e2`).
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
                                return Ok(TokenKind::Int(val as i32));
                            }
                            if !overflow {
                                return Ok(TokenKind::Float(val as f64));
                            }
                            let mut f = 0.0f64;
                            for &b in &raw.as_bytes()[1..] {
                                f = f * 8.0 + (b - b'0') as f64;
                            }
                            return Ok(TokenKind::Float(f));
                        } else {
                            if let Ok(i) = raw.parse::<i32>() {
                                return Ok(TokenKind::Int(i));
                            }
                            let f = raw.parse::<f64>().map_err(|_| LexError {
                                message: format!("Invalid number literal '{raw}'"),
                                span: Span::new(start as u32, self.pos as u32),
                            })?;
                            return Ok(TokenKind::Float(f));
                        }
                    }
                    // Reset to fall through to standard decimal float parsing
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
                return Ok(TokenKind::Int(i));
            }
        }
        let f = text.parse::<f64>().map_err(|_| LexError {
            message: format!("Invalid number literal '{raw}'"),
            span: Span::new(start as u32, self.pos as u32),
        })?;
        Ok(TokenKind::Float(f))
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

    fn lex_ident(&mut self, interner: &mut Interner) -> Result<TokenKind, LexError> {
        let start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if is_ident_continue_byte(b) {
                self.pos += 1;
            } else if b == b'\\' {
                let mut out = String::from(&self.src[start..self.pos]);
                self.lex_ident_tail_into(&mut out, start as u32)?;
                return Ok(TokenKind::Ident(interner.intern(&out)));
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
        Ok(kind)
    }
}

#[inline]
const fn is_ident_start_byte(b: u8) -> bool {
    matches!(b, b'a'..=b'z' | b'A'..=b'Z' | b'_' | b'$')
}

#[inline]
const fn is_ident_continue_byte(b: u8) -> bool {
    matches!(b, b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'_' | b'$')
}

#[inline]
fn is_ident_start_char(ch: char) -> bool {
    ch.is_alphabetic() || ch == '_' || ch == '$'
}

#[inline]
fn is_ident_continue_char(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '_' || ch == '$' || ch == '\u{200C}' || ch == '\u{200D}'
}

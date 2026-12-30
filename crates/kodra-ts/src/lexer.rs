//! Fast zero-allocation JS/TS lexical scanner with contextual RegExp,
//! template continuation, and single-`>` type-mode lexing.

/// Byte span `[start, end)` in the original source buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TsSpan {
    pub start: u32,
    pub end: u32,
}

impl TsSpan {
    #[inline]
    pub const fn new(start: u32, end: u32) -> Self {
        Self { start, end }
    }

    #[inline]
    pub const fn merge(self, other: Self) -> Self {
        Self {
            start: if self.start < other.start {
                self.start
            } else {
                other.start
            },
            end: if self.end > other.end {
                self.end
            } else {
                other.end
            },
        }
    }
}

/// Lexer / transform error produced by `kodra-ts`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TsError {
    pub code: &'static str,
    pub message: String,
    pub span: TsSpan,
    pub hint: Option<String>,
}

impl TsError {
    pub fn new(code: &'static str, message: impl Into<String>, span: TsSpan) -> Self {
        Self {
            code,
            message: message.into(),
            span,
            hint: None,
        }
    }

    pub fn with_hint(mut self, hint: impl Into<String>) -> Self {
        self.hint = Some(hint.into());
        self
    }
}

impl std::fmt::Display for TsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "TsError [{}] at {}..{}: {}",
            self.code, self.span.start, self.span.end, self.message
        )?;
        if let Some(h) = &self.hint {
            write!(f, " (hint: {h})")?;
        }
        Ok(())
    }
}

impl std::error::Error for TsError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokKind {
    Eof,

    // Literals & identifiers (text lives in original source slice)
    Number,
    Str,
    TemplateNoSub,
    TemplateHead,
    TemplateMid,
    TemplateTail,
    RegExp,
    Ident,
    PrivateIdent,

    // Reserved / core keywords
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
    Enum,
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

    // Punctuation & delimiters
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
    At,            // @

    // Operators
    Plus,           // +
    Minus,          // -
    Star,           // *
    Slash,          // /
    Percent,        // %
    StarStar,       // **
    PlusPlus,       // ++
    MinusMinus,     // --
    Lt,             // <
    Lte,            // <=
    Gt,             // >
    Gte,            // >=
    EqEq,           // ==
    NotEq,          // !=
    StrictEq,       // ===
    StrictNotEq,    // !==
    Shl,            // <<
    Shr,            // >>
    Ushr,           // >>>
    Amp,            // &
    Pipe,           // |
    Caret,          // ^
    Tilde,          // ~
    Bang,           // !
    And,            // &&
    Or,             // ||
    Assign,         // =
    PlusAssign,     // +=
    MinusAssign,    // -=
    StarAssign,     // *=
    SlashAssign,    // /=
    PercentAssign,  // %=
    StarStarAssign, // **=
    ShlAssign,      // <<=
    ShrAssign,      // >>=
    UshrAssign,     // >>>=
    AmpAssign,      // &=
    PipeAssign,     // |=
    CaretAssign,    // ^=
    AndAssign,      // &&=
    OrAssign,       // ||=
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Token {
    pub kind: TokKind,
    pub span: TsSpan,
    pub line_before: bool,
    pub escaped: bool,
}

impl Token {
    #[inline]
    pub fn text<'a>(&self, src: &'a str) -> &'a str {
        &src[self.span.start as usize..self.span.end as usize]
    }
}

#[derive(Clone, Copy)]
pub struct Lexer<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    line_before: bool,
}

impl<'a> Lexer<'a> {
    pub fn new(src: &'a str) -> Self {
        let bytes = src.as_bytes();
        let mut pos = 0;
        if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
            pos = 3;
        }
        if bytes[pos..].starts_with(b"#!") {
            while pos < bytes.len() && bytes[pos] != b'\n' && bytes[pos] != b'\r' {
                if is_unicode_line_term(bytes, pos) {
                    break;
                }
                pos += 1;
            }
        }
        Self {
            src,
            bytes,
            pos,
            line_before: false,
        }
    }

    #[inline]
    pub fn src(&self) -> &'a str {
        self.src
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

    fn skip_ws_and_comments(&mut self) -> Result<(), TsError> {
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
                            if is_unicode_line_term(self.bytes, self.pos) {
                                break;
                            }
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
                            } else if is_unicode_line_term(self.bytes, self.pos) {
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
                            return Err(TsError::new(
                                "KODRA_E2001",
                                "Unterminated block comment",
                                TsSpan::new(start, self.pos as u32),
                            ));
                        }
                    } else {
                        break;
                    }
                }
                0xC2 if self.pos + 1 < len && self.bytes[self.pos + 1] == 0xA0 => {
                    self.pos += 2;
                }
                0xEF if self.pos + 2 < len
                    && self.bytes[self.pos + 1] == 0xBB
                    && self.bytes[self.pos + 2] == 0xBF =>
                {
                    self.pos += 3;
                }
                _ if is_unicode_line_term(self.bytes, self.pos) => {
                    self.line_before = true;
                    self.pos += 3;
                }
                _ if !b.is_ascii() => {
                    if let Some(ch) = self.src[self.pos..].chars().next() {
                        if ch.is_whitespace() {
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

    /// Lex the next token in standard JavaScript/TypeScript expression mode.
    #[inline]
    pub fn next_token(&mut self) -> Result<Token, TsError> {
        self.next_token_inner(false)
    }

    /// Lex the next token in TypeScript type-grammar mode: `>` is ALWAYS a single
    /// `TokKind::Gt` (never merged into `>>`, `>>>`, `>=`, `>>=`, `>>>=`) so nested
    /// generic closers like `Map<string, Array<number>>` parse naturally.
    #[inline]
    pub fn next_type_token(&mut self) -> Result<Token, TsError> {
        self.next_token_inner(true)
    }

    fn next_token_inner(&mut self, single_gt: bool) -> Result<Token, TsError> {
        self.skip_ws_and_comments()?;
        let line_before = self.line_before;
        let start = self.pos as u32;
        let Some(b) = self.peek() else {
            return Ok(Token {
                kind: TokKind::Eof,
                span: TsSpan::new(start, start),
                line_before,
                escaped: false,
            });
        };

        let mut escaped = false;
        let kind = match b {
            b'(' => {
                self.pos += 1;
                TokKind::LParen
            }
            b')' => {
                self.pos += 1;
                TokKind::RParen
            }
            b'{' => {
                self.pos += 1;
                TokKind::LBrace
            }
            b'}' => {
                self.pos += 1;
                TokKind::RBrace
            }
            b'[' => {
                self.pos += 1;
                TokKind::LBracket
            }
            b']' => {
                self.pos += 1;
                TokKind::RBracket
            }
            b';' => {
                self.pos += 1;
                TokKind::Semi
            }
            b',' => {
                self.pos += 1;
                TokKind::Comma
            }
            b':' => {
                self.pos += 1;
                TokKind::Colon
            }
            b'~' => {
                self.pos += 1;
                TokKind::Tilde
            }
            b'@' => {
                self.pos += 1;
                TokKind::At
            }
            b'.' => {
                if self.peek2() == Some(b'.') && self.peek3() == Some(b'.') {
                    self.pos += 3;
                    TokKind::DotDotDot
                } else if self.peek2().is_some_and(|c| c.is_ascii_digit()) {
                    self.scan_number();
                    TokKind::Number
                } else {
                    self.pos += 1;
                    TokKind::Dot
                }
            }
            b'?' => match self.peek2() {
                Some(b'?') => {
                    if self.peek3() == Some(b'=') {
                        self.pos += 3;
                        TokKind::NullishAssign
                    } else {
                        self.pos += 2;
                        TokKind::Nullish
                    }
                }
                Some(b'.') if !self.peek3().is_some_and(|c| c.is_ascii_digit()) => {
                    self.pos += 2;
                    TokKind::QuestionDot
                }
                _ => {
                    self.pos += 1;
                    TokKind::Question
                }
            },
            b'+' => match self.peek2() {
                Some(b'+') => {
                    self.pos += 2;
                    TokKind::PlusPlus
                }
                Some(b'=') => {
                    self.pos += 2;
                    TokKind::PlusAssign
                }
                _ => {
                    self.pos += 1;
                    TokKind::Plus
                }
            },
            b'-' => match self.peek2() {
                Some(b'-') => {
                    self.pos += 2;
                    TokKind::MinusMinus
                }
                Some(b'=') => {
                    self.pos += 2;
                    TokKind::MinusAssign
                }
                _ => {
                    self.pos += 1;
                    TokKind::Minus
                }
            },
            b'*' => match self.peek2() {
                Some(b'*') => {
                    if self.peek3() == Some(b'=') {
                        self.pos += 3;
                        TokKind::StarStarAssign
                    } else {
                        self.pos += 2;
                        TokKind::StarStar
                    }
                }
                Some(b'=') => {
                    self.pos += 2;
                    TokKind::StarAssign
                }
                _ => {
                    self.pos += 1;
                    TokKind::Star
                }
            },
            b'/' => {
                if self.peek2() == Some(b'=') {
                    self.pos += 2;
                    TokKind::SlashAssign
                } else {
                    self.pos += 1;
                    TokKind::Slash
                }
            }
            b'%' => {
                if self.peek2() == Some(b'=') {
                    self.pos += 2;
                    TokKind::PercentAssign
                } else {
                    self.pos += 1;
                    TokKind::Percent
                }
            }
            b'=' => match self.peek2() {
                Some(b'=') => {
                    if self.peek3() == Some(b'=') {
                        self.pos += 3;
                        TokKind::StrictEq
                    } else {
                        self.pos += 2;
                        TokKind::EqEq
                    }
                }
                Some(b'>') => {
                    self.pos += 2;
                    TokKind::Arrow
                }
                _ => {
                    self.pos += 1;
                    TokKind::Assign
                }
            },
            b'!' => match self.peek2() {
                Some(b'=') => {
                    if self.peek3() == Some(b'=') {
                        self.pos += 3;
                        TokKind::StrictNotEq
                    } else {
                        self.pos += 2;
                        TokKind::NotEq
                    }
                }
                _ => {
                    self.pos += 1;
                    TokKind::Bang
                }
            },
            b'<' => match self.peek2() {
                Some(b'=') => {
                    self.pos += 2;
                    TokKind::Lte
                }
                Some(b'<') => {
                    if self.peek3() == Some(b'=') {
                        self.pos += 3;
                        TokKind::ShlAssign
                    } else {
                        self.pos += 2;
                        TokKind::Shl
                    }
                }
                _ => {
                    self.pos += 1;
                    TokKind::Lt
                }
            },
            b'>' => {
                if single_gt {
                    self.pos += 1;
                    TokKind::Gt
                } else {
                    match self.peek2() {
                        Some(b'=') => {
                            self.pos += 2;
                            TokKind::Gte
                        }
                        Some(b'>') => match self.peek3() {
                            Some(b'>') => {
                                if self.bytes.get(self.pos + 3) == Some(&b'=') {
                                    self.pos += 4;
                                    TokKind::UshrAssign
                                } else {
                                    self.pos += 3;
                                    TokKind::Ushr
                                }
                            }
                            Some(b'=') => {
                                self.pos += 3;
                                TokKind::ShrAssign
                            }
                            _ => {
                                self.pos += 2;
                                TokKind::Shr
                            }
                        },
                        _ => {
                            self.pos += 1;
                            TokKind::Gt
                        }
                    }
                }
            }
            b'&' => match self.peek2() {
                Some(b'&') => {
                    if self.peek3() == Some(b'=') {
                        self.pos += 3;
                        TokKind::AndAssign
                    } else {
                        self.pos += 2;
                        TokKind::And
                    }
                }
                Some(b'=') => {
                    self.pos += 2;
                    TokKind::AmpAssign
                }
                _ => {
                    self.pos += 1;
                    TokKind::Amp
                }
            },
            b'|' => match self.peek2() {
                Some(b'|') => {
                    if self.peek3() == Some(b'=') {
                        self.pos += 3;
                        TokKind::OrAssign
                    } else {
                        self.pos += 2;
                        TokKind::Or
                    }
                }
                Some(b'=') => {
                    self.pos += 2;
                    TokKind::PipeAssign
                }
                _ => {
                    self.pos += 1;
                    TokKind::Pipe
                }
            },
            b'^' => {
                if self.peek2() == Some(b'=') {
                    self.pos += 2;
                    TokKind::CaretAssign
                } else {
                    self.pos += 1;
                    TokKind::Caret
                }
            }
            b'"' | b'\'' => {
                self.scan_string(b)?;
                TokKind::Str
            }
            b'`' => self.scan_template(true)?,
            b'0'..=b'9' => {
                self.scan_number();
                TokKind::Number
            }
            b'#' => {
                self.pos += 1;
                let esc = self.scan_ident_chars();
                escaped = esc;
                TokKind::PrivateIdent
            }
            b'\\' => {
                escaped = true;
                self.scan_ident_chars();
                if self.pos == start as usize {
                    self.pos += 1;
                    return Err(TsError::new(
                        "KODRA_E2001",
                        "Unexpected character '\\'",
                        TsSpan::new(start, self.pos as u32),
                    ));
                }
                TokKind::Ident
            }
            c if is_ident_start_byte(c) => {
                let esc = self.scan_ident_chars();
                escaped = esc;
                if esc {
                    TokKind::Ident
                } else {
                    classify_keyword(&self.src[start as usize..self.pos])
                }
            }
            _ if !b.is_ascii() => {
                let ch = self.src[self.pos..].chars().next().unwrap();
                if is_ident_start_char(ch) {
                    let esc = self.scan_ident_chars();
                    escaped = esc;
                    TokKind::Ident
                } else {
                    self.pos += ch.len_utf8();
                    return Err(TsError::new(
                        "KODRA_E2001",
                        format!("Unexpected character '{ch}'"),
                        TsSpan::new(start, self.pos as u32),
                    ));
                }
            }
            _ => {
                self.pos += 1;
                return Err(TsError::new(
                    "KODRA_E2001",
                    format!("Unexpected character '{}'", b as char),
                    TsSpan::new(start, self.pos as u32),
                ));
            }
        };

        Ok(Token {
            kind,
            span: TsSpan::new(start, self.pos as u32),
            line_before,
            escaped,
        })
    }

    /// Continue scanning a template literal right after a `}` that closes `${expr}`.
    pub fn next_template_tail(&mut self) -> Result<Token, TsError> {
        let start = self.pos as u32;
        let kind = self.scan_template(false)?;
        Ok(Token {
            kind,
            span: TsSpan::new(start, self.pos as u32),
            line_before: false,
            escaped: false,
        })
    }

    /// Re-lex a `/` or `/=` token starting at `slash_start` as a RegExp literal `/pattern/flags`.
    pub fn lex_regexp(&mut self, slash_start: usize) -> Result<Token, TsError> {
        self.pos = slash_start + 1;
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
                    if nb == b'\n' || nb == b'\r' || is_unicode_line_term(self.bytes, self.pos) {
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
                    self.pos += 1;
                    break;
                }
                b'\n' | b'\r' => break,
                _ if is_unicode_line_term(self.bytes, self.pos) => break,
                _ if b.is_ascii() => self.pos += 1,
                _ => {
                    let ch = self.src[self.pos..].chars().next().unwrap();
                    self.pos += ch.len_utf8();
                }
            }
        }
        if !closed {
            return Err(TsError::new(
                "KODRA_E2001",
                "Unterminated regular expression literal",
                TsSpan::new(slash_start as u32, self.pos as u32),
            ));
        }
        // Scan trailing flags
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
        Ok(Token {
            kind: TokKind::RegExp,
            span: TsSpan::new(slash_start as u32, self.pos as u32),
            line_before: false,
            escaped: false,
        })
    }

    fn scan_string(&mut self, quote: u8) -> Result<(), TsError> {
        let start = self.pos as u32;
        self.pos += 1;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == quote {
                self.pos += 1;
                return Ok(());
            }
            if b == b'\\' {
                self.pos += 1;
                if self.pos < self.bytes.len() {
                    let e = self.bytes[self.pos];
                    if e == b'\r' && self.bytes.get(self.pos + 1) == Some(&b'\n') {
                        self.pos += 2;
                    } else if e.is_ascii() {
                        self.pos += 1;
                    } else {
                        let ch = self.src[self.pos..].chars().next().unwrap();
                        self.pos += ch.len_utf8();
                    }
                }
            } else if b == b'\n' || b == b'\r' {
                return Err(TsError::new(
                    "KODRA_E2001",
                    "Unterminated string literal",
                    TsSpan::new(start, self.pos as u32),
                ));
            } else if b.is_ascii() {
                self.pos += 1;
            } else {
                let ch = self.src[self.pos..].chars().next().unwrap();
                self.pos += ch.len_utf8();
            }
        }
        Err(TsError::new(
            "KODRA_E2001",
            "Unterminated string literal",
            TsSpan::new(start, self.pos as u32),
        ))
    }

    fn scan_template(&mut self, is_head: bool) -> Result<TokKind, TsError> {
        let start = self.pos as u32;
        if is_head {
            self.pos += 1;
        }
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            match b {
                b'`' => {
                    self.pos += 1;
                    return Ok(if is_head {
                        TokKind::TemplateNoSub
                    } else {
                        TokKind::TemplateTail
                    });
                }
                b'$' if self.peek2() == Some(b'{') => {
                    self.pos += 2;
                    return Ok(if is_head {
                        TokKind::TemplateHead
                    } else {
                        TokKind::TemplateMid
                    });
                }
                b'\\' => {
                    self.pos += 1;
                    if self.pos < self.bytes.len() {
                        let e = self.bytes[self.pos];
                        if e == b'\r' && self.bytes.get(self.pos + 1) == Some(&b'\n') {
                            self.pos += 2;
                        } else if e.is_ascii() {
                            self.pos += 1;
                        } else {
                            let ch = self.src[self.pos..].chars().next().unwrap();
                            self.pos += ch.len_utf8();
                        }
                    }
                }
                _ if b.is_ascii() => self.pos += 1,
                _ => {
                    let ch = self.src[self.pos..].chars().next().unwrap();
                    self.pos += ch.len_utf8();
                }
            }
        }
        Err(TsError::new(
            "KODRA_E2001",
            "Unterminated template literal",
            TsSpan::new(start, self.pos as u32),
        ))
    }

    fn scan_number(&mut self) {
        if self.peek() == Some(b'0') {
            if let Some(b'x' | b'X' | b'b' | b'B' | b'o' | b'O') = self.peek2() {
                self.pos += 2;
                while let Some(c) = self.peek() {
                    if c.is_ascii_hexdigit() || c == b'_' {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                if self.peek() == Some(b'n') {
                    self.pos += 1;
                }
                return;
            }
        }
        while let Some(c) = self.peek() {
            if c.is_ascii_digit() || c == b'_' {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.peek() == Some(b'.') && self.peek2() != Some(b'.') {
            self.pos += 1;
            while let Some(c) = self.peek() {
                if c.is_ascii_digit() || c == b'_' {
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            while let Some(c) = self.peek() {
                if c.is_ascii_digit() || c == b'_' {
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }
        if self.peek() == Some(b'n') {
            self.pos += 1;
        }
    }

    fn scan_ident_chars(&mut self) -> bool {
        let mut escaped = false;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if is_ident_continue_byte(b) {
                self.pos += 1;
            } else if b == b'\\' && self.peek2() == Some(b'u') {
                escaped = true;
                self.pos += 2;
                if self.peek() == Some(b'{') {
                    self.pos += 1;
                    while self.pos < self.bytes.len() && self.bytes[self.pos] != b'}' {
                        self.pos += 1;
                    }
                    if self.peek() == Some(b'}') {
                        self.pos += 1;
                    }
                } else {
                    for _ in 0..4 {
                        if self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_hexdigit() {
                            self.pos += 1;
                        }
                    }
                }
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
        escaped
    }
}

#[inline]
fn is_unicode_line_term(bytes: &[u8], pos: usize) -> bool {
    pos + 2 < bytes.len()
        && bytes[pos] == 0xE2
        && bytes[pos + 1] == 0x80
        && (bytes[pos + 2] == 0xA8 || bytes[pos + 2] == 0xA9)
}

#[inline]
fn is_ident_start_byte(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_' || b == b'$'
}

#[inline]
fn is_ident_continue_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'$'
}

#[inline]
fn is_ident_start_char(ch: char) -> bool {
    ch.is_alphabetic() || ch == '_' || ch == '$'
}

#[inline]
fn is_ident_continue_char(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '_' || ch == '$' || ch == '\u{200C}' || ch == '\u{200D}'
}

fn classify_keyword(s: &str) -> TokKind {
    match s {
        "await" => TokKind::Await,
        "break" => TokKind::Break,
        "case" => TokKind::Case,
        "catch" => TokKind::Catch,
        "class" => TokKind::Class,
        "const" => TokKind::Const,
        "continue" => TokKind::Continue,
        "debugger" => TokKind::Debugger,
        "default" => TokKind::Default,
        "delete" => TokKind::Delete,
        "do" => TokKind::Do,
        "else" => TokKind::Else,
        "enum" => TokKind::Enum,
        "export" => TokKind::Export,
        "extends" => TokKind::Extends,
        "false" => TokKind::False,
        "finally" => TokKind::Finally,
        "for" => TokKind::For,
        "function" => TokKind::Function,
        "if" => TokKind::If,
        "import" => TokKind::Import,
        "in" => TokKind::In,
        "instanceof" => TokKind::Instanceof,
        "let" => TokKind::Let,
        "new" => TokKind::New,
        "null" => TokKind::Null,
        "return" => TokKind::Return,
        "super" => TokKind::Super,
        "switch" => TokKind::Switch,
        "this" => TokKind::This,
        "throw" => TokKind::Throw,
        "true" => TokKind::True,
        "try" => TokKind::Try,
        "typeof" => TokKind::Typeof,
        "var" => TokKind::Var,
        "void" => TokKind::Void,
        "while" => TokKind::While,
        "with" => TokKind::With,
        "yield" => TokKind::Yield,
        _ => TokKind::Ident,
    }
}

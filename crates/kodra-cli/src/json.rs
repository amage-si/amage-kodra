//! Zero-dependency RFC 8259 JSON writer for strict `--json` agent output.
//! After merging Pilar 1, this delegates cleanly to `kodra_diag::json::JsonWriter`.

pub struct JsonWriter {
    buf: String,
    need_comma: Vec<bool>,
}

impl Default for JsonWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl JsonWriter {
    pub fn new() -> Self {
        Self {
            buf: String::with_capacity(256),
            need_comma: Vec::with_capacity(8),
        }
    }

    pub fn into_string(self) -> String {
        self.buf
    }

    #[inline]
    fn before_value(&mut self) {
        if let Some(last) = self.need_comma.last_mut() {
            if *last {
                self.buf.push(',');
            } else {
                *last = true;
            }
        }
    }

    pub fn begin_object(&mut self) {
        self.before_value();
        self.buf.push('{');
        self.need_comma.push(false);
    }

    pub fn end_object(&mut self) {
        self.need_comma.pop();
        self.buf.push('}');
    }

    pub fn begin_array(&mut self) {
        self.before_value();
        self.buf.push('[');
        self.need_comma.push(false);
    }

    pub fn end_array(&mut self) {
        self.need_comma.pop();
        self.buf.push(']');
    }

    pub fn key(&mut self, name: &str) {
        if let Some(last) = self.need_comma.last_mut() {
            if *last {
                self.buf.push(',');
            } else {
                *last = true;
            }
        }
        write_escaped_str(&mut self.buf, name);
        self.buf.push(':');
        // Prevent the immediately following value from emitting another comma
        if let Some(last) = self.need_comma.last_mut() {
            *last = false;
        }
    }

    pub fn null(&mut self) {
        self.before_value();
        self.buf.push_str("null");
    }

    pub fn bool_val(&mut self, v: bool) {
        self.before_value();
        self.buf.push_str(if v { "true" } else { "false" });
    }

    pub fn u64_val(&mut self, v: u64) {
        self.before_value();
        use std::fmt::Write;
        let _ = write!(&mut self.buf, "{v}");
    }

    pub fn i64_val(&mut self, v: i64) {
        self.before_value();
        use std::fmt::Write;
        let _ = write!(&mut self.buf, "{v}");
    }

    #[allow(dead_code)]
    pub fn f64_val(&mut self, v: f64) {
        self.before_value();
        if v.is_finite() {
            use std::fmt::Write;
            let _ = write!(&mut self.buf, "{v:.3}");
        } else {
            self.buf.push_str("null");
        }
    }

    pub fn str_val(&mut self, s: &str) {
        self.before_value();
        write_escaped_str(&mut self.buf, s);
    }

    /// Write an already-formatted valid JSON value verbatim.
    pub fn raw_json(&mut self, raw: &str) {
        self.before_value();
        self.buf.push_str(raw);
    }

    // Convenience keyed helpers
    pub fn kv_str(&mut self, k: &str, v: &str) {
        self.key(k);
        self.str_val(v);
    }

    pub fn kv_opt_str(&mut self, k: &str, v: Option<&str>) {
        self.key(k);
        match v {
            Some(s) => self.str_val(s),
            None => self.null(),
        }
    }

    pub fn kv_bool(&mut self, k: &str, v: bool) {
        self.key(k);
        self.bool_val(v);
    }

    pub fn kv_u64(&mut self, k: &str, v: u64) {
        self.key(k);
        self.u64_val(v);
    }

    pub fn kv_i64(&mut self, k: &str, v: i64) {
        self.key(k);
        self.i64_val(v);
    }

    #[allow(dead_code)]
    pub fn kv_f64(&mut self, k: &str, v: f64) {
        self.key(k);
        self.f64_val(v);
    }

    pub fn kv_null(&mut self, k: &str) {
        self.key(k);
        self.null();
    }

    pub fn kv_raw(&mut self, k: &str, raw: &str) {
        self.key(k);
        self.raw_json(raw);
    }
}

pub fn write_escaped_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0C' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Minimal zero-dependency JSON parser for structured worker IPC lines in `kodra test`.
#[derive(Debug, Clone)]
pub enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
}

impl JsonVal {
    pub fn get(&self, key: &str) -> Option<&JsonVal> {
        if let JsonVal::Obj(entries) = self {
            for (k, v) in entries {
                if k == key {
                    return Some(v);
                }
            }
        }
        None
    }

    pub fn as_str(&self) -> Option<&str> {
        if let JsonVal::Str(s) = self {
            Some(s.as_str())
        } else {
            None
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        if let JsonVal::Num(n) = self {
            if *n >= 0.0 {
                return Some(*n as u64);
            }
        }
        None
    }

    pub fn as_bool(&self) -> Option<bool> {
        if let JsonVal::Bool(b) = self {
            Some(*b)
        } else {
            None
        }
    }

    pub fn as_arr(&self) -> Option<&[JsonVal]> {
        if let JsonVal::Arr(a) = self {
            Some(a.as_slice())
        } else {
            None
        }
    }
}

pub fn parse_json(input: &str) -> Option<JsonVal> {
    let mut p = MiniJsonParser {
        bytes: input.as_bytes(),
        pos: 0,
    };
    let val = p.parse_value()?;
    p.skip_ws();
    if p.pos == p.bytes.len() {
        Some(val)
    } else {
        None
    }
}

struct MiniJsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> MiniJsonParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\n' | b'\r')
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Option<JsonVal> {
        self.skip_ws();
        match self.peek()? {
            b'"' => Some(JsonVal::Str(self.parse_string()?)),
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b't' => {
                if self.bytes.get(self.pos..self.pos + 4) == Some(b"true") {
                    self.pos += 4;
                    Some(JsonVal::Bool(true))
                } else {
                    None
                }
            }
            b'f' => {
                if self.bytes.get(self.pos..self.pos + 5) == Some(b"false") {
                    self.pos += 5;
                    Some(JsonVal::Bool(false))
                } else {
                    None
                }
            }
            b'n' => {
                if self.bytes.get(self.pos..self.pos + 4) == Some(b"null") {
                    self.pos += 4;
                    Some(JsonVal::Null)
                } else {
                    None
                }
            }
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => None,
        }
    }

    fn parse_string(&mut self) -> Option<String> {
        if self.peek() != Some(b'"') {
            return None;
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Some(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self.bytes.get(self.pos)?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0C'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let hex = std::str::from_utf8(self.bytes.get(self.pos..self.pos + 4)?).ok()?;
                        self.pos += 4;
                        let code = u32::from_str_radix(hex, 16).ok()?;
                        if (0xD800..=0xDBFF).contains(&code)
                            && self.bytes.get(self.pos..self.pos + 2) == Some(b"\\u")
                        {
                            let hex2 = std::str::from_utf8(self.bytes.get(self.pos + 2..self.pos + 6)?).ok()?;
                            let low = u32::from_str_radix(hex2, 16).ok()?;
                            if (0xDC00..=0xDFFF).contains(&low) {
                                self.pos += 6;
                                let cp = 0x10000 + (((code - 0xD800) << 10) | (low - 0xDC00));
                                out.push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
                                continue;
                            }
                        }
                        out.push(char::from_u32(code).unwrap_or('\u{FFFD}'));
                    }
                    _ => return None,
                }
            } else if b.is_ascii() {
                out.push(b as char);
                self.pos += 1;
            } else {
                let s = std::str::from_utf8(&self.bytes[self.pos..]).ok()?;
                let ch = s.chars().next()?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        None
    }

    fn parse_number(&mut self) -> Option<JsonVal> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos]).ok()?;
        let n = s.parse::<f64>().ok()?;
        Some(JsonVal::Num(n))
    }

    fn parse_array(&mut self) -> Option<JsonVal> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Some(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek()? {
                b',' => self.pos += 1,
                b']' => {
                    self.pos += 1;
                    return Some(JsonVal::Arr(items));
                }
                _ => return None,
            }
        }
    }

    fn parse_object(&mut self) -> Option<JsonVal> {
        self.pos += 1; // '{'
        let mut entries = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Some(JsonVal::Obj(entries));
        }
        loop {
            self.skip_ws();
            let k = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return None;
            }
            self.pos += 1;
            let v = self.parse_value()?;
            entries.push((k, v));
            self.skip_ws();
            match self.peek()? {
                b',' => self.pos += 1,
                b'}' => {
                    self.pos += 1;
                    return Some(JsonVal::Obj(entries));
                }
                _ => return None,
            }
        }
    }
}

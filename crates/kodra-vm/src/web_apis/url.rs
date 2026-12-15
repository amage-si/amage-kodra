//! WHATWG URL Standard (`URL` and `URLSearchParams`) implementation.

use crate::builtins::{
    alloc_builtin_fn, def_accessor, def_accessor_atom, def_fn_named_len, is_callable,
    make_iter_result, set_prop_attrs, sym_key_atom, to_string_checked, SYM_ITERATOR,
    SYM_TO_STRING_TAG,
};
use crate::heap::{ObjKind, NO_EXTRA};
use crate::value::Value;
use crate::vm::Vm;
use crate::web_apis::{finalize_lazy_prototype, get_prop_str, is_valid_oid, register_global_ctor};
use kodra_ast::atoms;

// Hidden internal property keys for `URL`
const PROP_U_BRAND: &str = "\x01u:brand";
const PROP_U_SCHEME: &str = "\x01u:scheme";
const PROP_U_USER: &str = "\x01u:user";
const PROP_U_PASS: &str = "\x01u:pass";
const PROP_U_HOST_KIND: &str = "\x01u:hk";
const PROP_U_HOST: &str = "\x01u:host";
const PROP_U_PORT: &str = "\x01u:port";
const PROP_U_OPAQUE: &str = "\x01u:opq";
const PROP_U_PATH: &str = "\x01u:path";
const PROP_U_QUERY: &str = "\x01u:query";
const PROP_U_FRAG: &str = "\x01u:frag";
const PROP_U_SP: &str = "\x01u:sp";

// Hidden internal property keys for `URLSearchParams` & its iterator
const PROP_SP_BRAND: &str = "\x01sp:brand";
const PROP_SP_LIST: &str = "\x01sp:list";
const PROP_SP_URL: &str = "\x01sp:url";
const PROP_SPI_TARGET: &str = "\x01spi:target";
const PROP_SPI_MODE: &str = "\x01spi:mode";
const PROP_SPI_IDX: &str = "\x01spi:idx";

const SPI_ENTRIES: i32 = 0;
const SPI_KEYS: i32 = 1;
const SPI_VALUES: i32 = 2;

const HOST_NONE: i32 = 0;
const HOST_DOMAIN: i32 = 1;
const HOST_IPV4: i32 = 2;
const HOST_IPV6: i32 = 3;
const HOST_OPAQUE: i32 = 4;
const HOST_EMPTY: i32 = 5;

// ============================================================================
// Pure Rust WHATWG URL Parser & Serializer
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
enum UrlHost {
    Domain(String),
    Ipv4(u32),
    Ipv6([u16; 8]),
    Opaque(String),
    Empty,
}

impl UrlHost {
    fn kind_tag(&self) -> i32 {
        match self {
            Self::Domain(_) => HOST_DOMAIN,
            Self::Ipv4(_) => HOST_IPV4,
            Self::Ipv6(_) => HOST_IPV6,
            Self::Opaque(_) => HOST_OPAQUE,
            Self::Empty => HOST_EMPTY,
        }
    }

    fn serialize(&self) -> String {
        match self {
            Self::Domain(d) => d.clone(),
            Self::Ipv4(ip) => format!(
                "{}.{}.{}.{}",
                (ip >> 24) & 0xFF,
                (ip >> 16) & 0xFF,
                (ip >> 8) & 0xFF,
                ip & 0xFF
            ),
            Self::Ipv6(segs) => format!("[{}]", serialize_ipv6(segs)),
            Self::Opaque(s) => s.clone(),
            Self::Empty => String::new(),
        }
    }
}

#[derive(Debug, Clone)]
struct UrlRecord {
    scheme: String,
    username: String,
    password: String,
    host: Option<UrlHost>,
    port: Option<u16>,
    opaque_path: Option<String>,
    path: Vec<String>,
    query: Option<String>,
    fragment: Option<String>,
}

impl UrlRecord {
    fn is_special(&self) -> bool {
        is_special_scheme(&self.scheme)
    }

    fn cannot_have_credentials_or_port(&self) -> bool {
        matches!(self.host, None | Some(UrlHost::Empty)) || self.scheme == "file"
    }

    fn has_credentials(&self) -> bool {
        !self.username.is_empty() || !self.password.is_empty()
    }

    fn serialize_host(&self) -> String {
        self.host.as_ref().map_or_else(String::new, UrlHost::serialize)
    }

    fn serialize_host_and_port(&self) -> String {
        let Some(ref h) = self.host else {
            return String::new();
        };
        let hs = h.serialize();
        if let Some(p) = self.port {
            format!("{hs}:{p}")
        } else {
            hs
        }
    }

    fn serialize_path(&self) -> String {
        if let Some(ref opq) = self.opaque_path {
            return opq.clone();
        }
        if self.path.is_empty() {
            return String::new();
        }
        let mut out = String::new();
        for seg in &self.path {
            out.push('/');
            out.push_str(seg);
        }
        out
    }

    fn serialize_href(&self) -> String {
        let mut out = String::with_capacity(64);
        out.push_str(&self.scheme);
        out.push(':');
        if let Some(ref host) = self.host {
            out.push_str("//");
            if self.has_credentials() {
                out.push_str(&self.username);
                if !self.password.is_empty() {
                    out.push(':');
                    out.push_str(&self.password);
                }
                out.push('@');
            }
            out.push_str(&host.serialize());
            if let Some(port) = self.port {
                out.push(':');
                out.push_str(&port.to_string());
            }
        } else if self.opaque_path.is_none()
            && self.path.len() > 1
            && self.path[0].is_empty()
        {
            out.push_str("/.");
        }
        out.push_str(&self.serialize_path());
        if let Some(ref q) = self.query {
            out.push('?');
            out.push_str(q);
        }
        if let Some(ref f) = self.fragment {
            out.push('#');
            out.push_str(f);
        }
        out
    }

    fn serialize_origin(&self) -> String {
        match self.scheme.as_str() {
            "http" | "https" | "ws" | "wss" | "ftp" => {
                let hp = self.serialize_host_and_port();
                format!("{}://{hp}", self.scheme)
            }
            "blob" => {
                if let Some(ref opq) = self.opaque_path {
                    if let Ok(inner) = parse_url_record(opq, None) {
                        if matches!(
                            inner.scheme.as_str(),
                            "http" | "https" | "ws" | "wss" | "ftp"
                        ) {
                            return inner.serialize_origin();
                        }
                    }
                }
                "null".to_owned()
            }
            _ => "null".to_owned(),
        }
    }
}

#[inline]
fn is_special_scheme(s: &str) -> bool {
    matches!(s, "http" | "https" | "ws" | "wss" | "ftp" | "file")
}

#[inline]
fn default_port(scheme: &str) -> Option<u16> {
    match scheme {
        "http" | "ws" => Some(80),
        "https" | "wss" => Some(443),
        "ftp" => Some(21),
        _ => None,
    }
}

#[inline]
fn is_c0_control(b: u8) -> bool {
    b <= 0x1F || b > 0x7E
}

#[derive(Clone, Copy)]
enum EncodeSet {
    C0,
    Fragment,
    Query,
    SpecialQuery,
    Path,
    Userinfo,
}

#[inline]
fn should_percent_encode(b: u8, set: EncodeSet) -> bool {
    if is_c0_control(b) {
        return true;
    }
    match set {
        EncodeSet::C0 => false,
        EncodeSet::Fragment => matches!(b, b' ' | b'"' | b'<' | b'>' | b'`'),
        EncodeSet::Query => matches!(b, b' ' | b'"' | b'#' | b'<' | b'>'),
        EncodeSet::SpecialQuery => matches!(b, b' ' | b'"' | b'#' | b'<' | b'>' | b'\''),
        EncodeSet::Path => matches!(
            b,
            b' ' | b'"' | b'#' | b'<' | b'>' | b'?' | b'`' | b'{' | b'}'
        ),
        EncodeSet::Userinfo => matches!(
            b,
            b' ' | b'"'
                | b'#'
                | b'<'
                | b'>'
                | b'?'
                | b'`'
                | b'{'
                | b'}'
                | b'/'
                | b':'
                | b';'
                | b'='
                | b'@'
                | b'['
                | b'\\'
                | b']'
                | b'^'
                | b'|'
        ),
    }
}

fn percent_encode_str(s: &str, set: EncodeSet) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if should_percent_encode(b, set) {
            out.push('%');
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0F) as usize] as char);
        } else {
            out.push(b as char);
        }
    }
    out
}

#[inline]
fn hex_digit(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn percent_decode_bytes(input: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(input.len());
    let mut i = 0;
    while i < input.len() {
        if input[i] == b'%' && i + 2 < input.len() {
            if let (Some(hi), Some(lo)) = (hex_digit(input[i + 1]), hex_digit(input[i + 2])) {
                out.push((hi << 4) | lo);
                i += 3;
                continue;
            }
        }
        out.push(input[i]);
        i += 1;
    }
    out
}

/// WHATWG §1.3 preprocess: trim leading/trailing C0 controls & space, strip ASCII tab/CR/LF.
fn preprocess_url_input(raw: &str) -> String {
    let trimmed = raw.trim_matches(|c: char| (c as u32) <= 0x20);
    if !trimmed.bytes().any(|b| matches!(b, b'\t' | b'\n' | b'\r')) {
        return trimmed.to_owned();
    }
    let mut out = String::with_capacity(trimmed.len());
    for b in trimmed.chars() {
        if !matches!(b, '\t' | '\n' | '\r') {
            out.push(b);
        }
    }
    out
}

/// Remove ASCII tab/CR/LF without trimming spaces (used by setters like `pathname`, `search`, `hash`).
fn strip_tab_and_newline(raw: &str) -> String {
    if !raw.bytes().any(|b| matches!(b, b'\t' | b'\n' | b'\r')) {
        return raw.to_owned();
    }
    raw.chars()
        .filter(|&c| !matches!(c, '\t' | '\n' | '\r'))
        .collect()
}

fn is_single_dot_segment(s: &str) -> bool {
    s == "." || s.eq_ignore_ascii_case("%2e")
}

fn is_double_dot_segment(s: &str) -> bool {
    s == ".."
        || s.eq_ignore_ascii_case(".%2e")
        || s.eq_ignore_ascii_case("%2e.")
        || s.eq_ignore_ascii_case("%2e%2e")
}

fn is_windows_drive_letter(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() == 2 && b[0].is_ascii_alphabetic() && (b[1] == b':' || b[1] == b'|')
}

fn is_normalized_windows_drive_letter(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() == 2 && b[0].is_ascii_alphabetic() && b[1] == b':'
}

fn shorten_path(scheme: &str, path: &mut Vec<String>) {
    if scheme == "file" && path.len() == 1 && is_normalized_windows_drive_letter(&path[0]) {
        return;
    }
    path.pop();
}

// ---------- Host Parsing: IPv6, IPv4, Domain (with RFC 3492 Punycode), Opaque ----------

fn serialize_ipv6(segs: &[u16; 8]) -> String {
    // Find longest run of >= 2 consecutive zeros (first tie wins per RFC 5952 / WHATWG)
    let mut best_start = None;
    let mut best_len = 1usize;
    let mut cur_start = None;
    let mut cur_len = 0usize;
    for (i, &seg) in segs.iter().enumerate() {
        if seg == 0 {
            if cur_start.is_none() {
                cur_start = Some(i);
                cur_len = 1;
            } else {
                cur_len += 1;
            }
            if cur_len > best_len {
                best_len = cur_len;
                best_start = cur_start;
            }
        } else {
            cur_start = None;
            cur_len = 0;
        }
    }

    let mut out = String::new();
    let mut i = 0usize;
    while i < 8 {
        if best_start == Some(i) {
            out.push_str("::");
            i += best_len;
            continue;
        }
        if i > 0 && best_start.map_or(true, |s| i != s + best_len) {
            out.push(':');
        }
        out.push_str(&format!("{:x}", segs[i]));
        i += 1;
    }
    out
}

fn parse_ipv6(input: &str) -> Result<[u16; 8], &'static str> {
    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut address = [0u16; 8];
    let mut piece_idx = 0usize;
    let mut compress: Option<usize> = None;
    let mut i = 0usize;

    if i < len && bytes[i] == b':' {
        if i + 1 >= len || bytes[i + 1] != b':' {
            return Err("Invalid IPv6 address");
        }
        i += 2;
        piece_idx += 1;
        compress = Some(piece_idx);
    }

    while i < len {
        if piece_idx == 8 {
            return Err("Invalid IPv6 address");
        }
        if bytes[i] == b':' {
            if compress.is_some() {
                return Err("Invalid IPv6 address (multiple ::)");
            }
            i += 1;
            piece_idx += 1;
            compress = Some(piece_idx);
            continue;
        }
        let mut value: u16 = 0;
        let mut digits = 0usize;
        let start = i;
        while digits < 4 && i < len {
            if let Some(d) = hex_digit(bytes[i]) {
                value = value * 16 + d as u16;
                i += 1;
                digits += 1;
            } else {
                break;
            }
        }
        if i < len && bytes[i] == b'.' {
            if digits == 0 {
                return Err("Invalid embedded IPv4 in IPv6");
            }
            i = start;
            if piece_idx > 6 {
                return Err("Invalid embedded IPv4 position in IPv6");
            }
            let mut numbers_seen = 0usize;
            while i < len {
                let mut ipv4_piece: Option<u32> = None;
                if numbers_seen > 0 {
                    if bytes[i] == b'.' && numbers_seen < 4 {
                        i += 1;
                    } else {
                        return Err("Invalid embedded IPv4 in IPv6");
                    }
                }
                if i >= len || !bytes[i].is_ascii_digit() {
                    return Err("Invalid embedded IPv4 in IPv6");
                }
                while i < len && bytes[i].is_ascii_digit() {
                    let number = (bytes[i] - b'0') as u32;
                    ipv4_piece = match ipv4_piece {
                        None => Some(number),
                        Some(0) => return Err("Leading zero in IPv6 embedded IPv4"),
                        Some(prev) => {
                            let next = prev * 10 + number;
                            if next > 255 {
                                return Err("IPv4 octet overflow in IPv6");
                            }
                            Some(next)
                        }
                    };
                    i += 1;
                }
                address[piece_idx] = address[piece_idx] * 256 + ipv4_piece.unwrap() as u16;
                numbers_seen += 1;
                if numbers_seen == 2 || numbers_seen == 4 {
                    piece_idx += 1;
                }
            }
            if numbers_seen != 4 {
                return Err("Incomplete embedded IPv4 in IPv6");
            }
            break;
        } else if i < len && bytes[i] == b':' {
            i += 1;
            if i == len {
                return Err("Trailing colon in IPv6");
            }
        } else if i < len {
            return Err("Invalid character in IPv6");
        }
        address[piece_idx] = value;
        piece_idx += 1;
    }

    if let Some(comp) = compress {
        let mut swaps = piece_idx - comp;
        let mut p = 7usize;
        while p != 0 && swaps > 0 {
            address.swap(p, comp + swaps - 1);
            p -= 1;
            swaps -= 1;
        }
    } else if piece_idx != 8 {
        return Err("Too few pieces in IPv6");
    }
    Ok(address)
}

fn parse_ipv4_number(part: &str) -> Result<u64, ()> {
    if part.is_empty() {
        return Err(());
    }
    let mut radix = 10u64;
    let mut digits = part;
    if let Some(rest) = digits.strip_prefix("0x").or_else(|| digits.strip_prefix("0X")) {
        radix = 16;
        digits = rest;
        if digits.is_empty() {
            return Ok(0);
        }
    } else if digits.len() >= 2 && digits.starts_with('0') {
        radix = 8;
        digits = &digits[1..];
    }
    let mut acc = 0u64;
    for b in digits.bytes() {
        let d = match radix {
            8 if (b'0'..=b'7').contains(&b) => (b - b'0') as u64,
            10 if b.is_ascii_digit() => (b - b'0') as u64,
            16 => hex_digit(b).ok_or(())? as u64,
            _ => return Err(()),
        };
        acc = acc.saturating_mul(radix).saturating_add(d);
    }
    Ok(acc)
}

fn ends_in_a_number(input: &str) -> bool {
    let mut parts: Vec<&str> = input.split('.').collect();
    if parts.last() == Some(&"") {
        parts.pop();
    }
    let Some(&last) = parts.last() else {
        return false;
    };
    if last.is_empty() {
        return false;
    }
    if last.bytes().all(|b| b.is_ascii_digit()) {
        return true;
    }
    parse_ipv4_number(last).is_ok()
}

fn parse_ipv4(input: &str) -> Result<u32, &'static str> {
    let mut parts: Vec<&str> = input.split('.').collect();
    if parts.last() == Some(&"") {
        if parts.len() > 1 {
            parts.pop();
        }
    }
    if parts.len() > 4 {
        return Err("Too many IPv4 parts");
    }
    let mut nums = Vec::with_capacity(parts.len());
    for part in parts {
        let n = parse_ipv4_number(part).map_err(|_| "Invalid IPv4 number")?;
        nums.push(n);
    }
    for &n in &nums[..nums.len() - 1] {
        if n > 255 {
            return Err("IPv4 part out of range");
        }
    }
    let last = *nums.last().unwrap();
    let max_last = 1u64 << (8 * (5 - nums.len()));
    if last >= max_last {
        return Err("IPv4 final part out of range");
    }
    let mut ipv4 = last;
    for (i, &n) in nums[..nums.len() - 1].iter().enumerate() {
        ipv4 += n << (8 * (3 - i));
    }
    Ok(ipv4 as u32)
}

/// Minimal RFC 3492 Punycode encoder for internationalized domain labels (`xn--...`).
fn punycode_encode_label(label: &str) -> Result<String, &'static str> {
    if label.is_ascii() {
        return Ok(label.to_ascii_lowercase());
    }
    let chars: Vec<u32> = label
        .chars()
        .flat_map(|c| c.to_lowercase())
        .map(|c| c as u32)
        .collect();
    let mut out = String::from("xn--");
    let mut basic_count = 0usize;
    for &cp in &chars {
        if cp < 0x80 {
            out.push(cp as u8 as char);
            basic_count += 1;
        }
    }
    let mut handled = basic_count;
    if basic_count > 0 {
        out.push('-');
    }
    let mut n: u32 = 128;
    let mut delta: u32 = 0;
    let mut bias: u32 = 72;

    fn adapt(mut d: u32, num_points: u32, first_time: bool) -> u32 {
        d = if first_time { d / 700 } else { d >> 1 };
        d += d / num_points;
        let mut k = 0;
        while d > ((36 - 1) * 26) / 2 {
            d /= 35;
            k += 36;
        }
        k + (36 * d) / (d + 38)
    }

    fn digit_char(d: u32) -> char {
        if d < 26 {
            (b'a' + d as u8) as char
        } else {
            (b'0' + (d - 26) as u8) as char
        }
    }

    while handled < chars.len() {
        let m = chars
            .iter()
            .copied()
            .filter(|&c| c >= n)
            .min()
            .ok_or("Invalid IDN label")?;
        delta = delta
            .checked_add(
                (m - n)
                    .checked_mul((handled + 1) as u32)
                    .ok_or("Punycode overflow")?,
            )
            .ok_or("Punycode overflow")?;
        n = m;
        for &c in &chars {
            if c < n {
                delta = delta.checked_add(1).ok_or("Punycode overflow")?;
            } else if c == n {
                let mut q = delta;
                let mut k = 36u32;
                loop {
                    let t = if k <= bias {
                        1
                    } else if k >= bias + 26 {
                        26
                    } else {
                        k - bias
                    };
                    if q < t {
                        break;
                    }
                    out.push(digit_char(t + (q - t) % (36 - t)));
                    q = (q - t) / (36 - t);
                    k += 36;
                }
                out.push(digit_char(q));
                bias = adapt(delta, (handled + 1) as u32, handled == basic_count);
                delta = 0;
                handled += 1;
            }
        }
        delta += 1;
        n += 1;
    }
    Ok(out)
}

fn domain_to_ascii(domain: &str) -> Result<String, &'static str> {
    if domain.is_empty() {
        return Err("Empty domain");
    }
    let mut labels = Vec::new();
    for raw_label in domain.split(|c| matches!(c, '.' | '\u{3002}' | '\u{FF0E}' | '\u{FF61}')) {
        let encoded = punycode_encode_label(raw_label)?;
        labels.push(encoded);
    }
    let ascii = labels.join(".");
    if ascii.is_empty() {
        return Err("Empty domain");
    }
    if ascii.bytes().any(is_forbidden_domain_byte) {
        return Err("Forbidden domain code point");
    }
    Ok(ascii)
}

#[inline]
fn is_forbidden_host_byte(b: u8) -> bool {
    matches!(
        b,
        0x00 | b'\t'
            | b'\n'
            | b'\r'
            | b' '
            | b'#'
            | b'/'
            | b':'
            | b'<'
            | b'>'
            | b'?'
            | b'@'
            | b'['
            | b'\\'
            | b']'
            | b'^'
            | b'|'
    )
}

#[inline]
fn is_forbidden_domain_byte(b: u8) -> bool {
    is_forbidden_host_byte(b) || b <= 0x1F || b == b'%' || b == 0x7F
}

fn parse_host(input: &str, is_opaque: bool) -> Result<UrlHost, &'static str> {
    if input.starts_with('[') {
        if !input.ends_with(']') {
            return Err("Unclosed IPv6 host");
        }
        let inner = &input[1..input.len() - 1];
        return Ok(UrlHost::Ipv6(parse_ipv6(inner)?));
    }
    if is_opaque {
        for b in input.bytes() {
            if is_forbidden_host_byte(b) && b != b'|' {
                return Err("Forbidden host code point");
            }
        }
        return Ok(UrlHost::Opaque(percent_encode_str(input, EncodeSet::C0)));
    }
    let decoded_bytes = percent_decode_bytes(input.as_bytes());
    let decoded = std::str::from_utf8(&decoded_bytes).map_err(|_| "Invalid UTF-8 in host")?;
    let ascii_domain = domain_to_ascii(decoded)?;
    if ends_in_a_number(&ascii_domain) {
        return Ok(UrlHost::Ipv4(parse_ipv4(&ascii_domain)?));
    }
    Ok(UrlHost::Domain(ascii_domain))
}

fn parse_port_str(port_str: &str, scheme: &str) -> Result<Option<u16>, &'static str> {
    if port_str.is_empty() {
        return Ok(None);
    }
    if !port_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err("Invalid port");
    }
    let p: u32 = port_str.parse().map_err(|_| "Port out of range")?;
    if p > 65535 {
        return Err("Port exceeds 65535");
    }
    let p16 = p as u16;
    if default_port(scheme) == Some(p16) {
        Ok(None)
    } else {
        Ok(Some(p16))
    }
}

/// Split `rest` into `(before_query_or_hash, query, fragment)` with proper percent-encoding.
fn split_query_and_fragment(
    rest: &str,
    special: bool,
) -> (&str, Option<String>, Option<String>) {
    let hash_pos = rest.find('#');
    let (before_hash, raw_frag) = match hash_pos {
        Some(idx) => (&rest[..idx], Some(&rest[idx + 1..])),
        None => (rest, None),
    };
    let q_pos = before_hash.find('?');
    let (before_q, raw_q) = match q_pos {
        Some(idx) => (&before_hash[..idx], Some(&before_hash[idx + 1..])),
        None => (before_hash, None),
    };
    let q_set = if special {
        EncodeSet::SpecialQuery
    } else {
        EncodeSet::Query
    };
    let query = raw_q.map(|q| percent_encode_str(q, q_set));
    let fragment = raw_frag.map(|f| percent_encode_str(f, EncodeSet::Fragment));
    (before_q, query, fragment)
}

fn parse_path_into(
    raw_path: &str,
    scheme: &str,
    special: bool,
    path: &mut Vec<String>,
) {
    let mut seg = String::new();
    let bytes = raw_path.as_bytes();
    let mut i = 0usize;
    let is_sep = |b: u8| b == b'/' || (special && b == b'\\');

    let flush_seg = |seg: &mut String, at_end: bool, path: &mut Vec<String>| {
        if is_double_dot_segment(seg) {
            shorten_path(scheme, path);
            if at_end {
                path.push(String::new());
            }
        } else if is_single_dot_segment(seg) {
            if at_end {
                path.push(String::new());
            }
        } else {
            if scheme == "file" && path.is_empty() && is_windows_drive_letter(seg) {
                let b = seg.as_bytes();
                let normalized = format!("{}:", b[0] as char);
                path.push(normalized);
            } else {
                path.push(std::mem::take(seg));
            }
        }
        seg.clear();
    };

    while i < bytes.len() {
        if is_sep(bytes[i]) {
            flush_seg(&mut seg, false, path);
            i += 1;
        } else {
            let ch = raw_path[i..].chars().next().unwrap();
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            seg.push_str(&percent_encode_str(s, EncodeSet::Path));
            i += ch.len_utf8();
        }
    }
    flush_seg(&mut seg, true, path);
}

fn parse_authority_and_rest(
    input: &str,
    scheme: &str,
    special: bool,
) -> Result<(String, String, Option<UrlHost>, Option<u16>, Vec<String>, Option<String>, Option<String>), &'static str>
{
    let (before_qf, query, fragment) = split_query_and_fragment(input, special);
    let auth_end = before_qf
        .bytes()
        .position(|b| b == b'/' || (special && b == b'\\'))
        .unwrap_or(before_qf.len());
    let authority = &before_qf[..auth_end];
    let path_part = &before_qf[auth_end..];

    let (userinfo, hostport) = match authority.rfind('@') {
        Some(at) => (Some(&authority[..at]), &authority[at + 1..]),
        None => (None, authority),
    };

    let mut username = String::new();
    let mut password = String::new();
    if let Some(ui) = userinfo {
        if let Some(colon) = ui.find(':') {
            username = percent_encode_str(&ui[..colon], EncodeSet::Userinfo);
            password = percent_encode_str(&ui[colon + 1..], EncodeSet::Userinfo);
        } else {
            username = percent_encode_str(ui, EncodeSet::Userinfo);
        }
    }

    // Split host and port (respecting IPv6 brackets `[...]`)
    let (host_str, port_str) = if hostport.starts_with('[') {
        let close = hostport.find(']').ok_or("Unclosed IPv6 host")?;
        let after = &hostport[close + 1..];
        if after.is_empty() {
            (&hostport[..=close], "")
        } else if let Some(p) = after.strip_prefix(':') {
            (&hostport[..=close], p)
        } else {
            return Err("Invalid characters after IPv6 host");
        }
    } else if let Some(colon) = hostport.find(':') {
        (&hostport[..colon], &hostport[colon + 1..])
    } else {
        (hostport, "")
    };

    if host_str.is_empty() {
        if special && scheme != "file" {
            return Err("Missing host in special URL");
        }
        if !username.is_empty() || !password.is_empty() || !port_str.is_empty() {
            return Err("Empty host with credentials or port");
        }
    }

    let host = if host_str.is_empty() {
        Some(UrlHost::Empty)
    } else {
        Some(parse_host(host_str, !special)?)
    };
    let port = parse_port_str(port_str, scheme)?;

    let mut path = Vec::new();
    if !path_part.is_empty() {
        // Skip leading `/` or `\`
        parse_path_into(&path_part[1..], scheme, special, &mut path);
    } else if special {
        path.push(String::new());
    }

    Ok((username, password, host, port, path, query, fragment))
}

fn parse_file_url(rest: &str, base: Option<&UrlRecord>) -> Result<UrlRecord, &'static str> {
    let (before_qf, query, fragment) = split_query_and_fragment(rest, true);
    let bytes = before_qf.as_bytes();
    let is_sep = |b: u8| b == b'/' || b == b'\\';

    if bytes.len() >= 2 && is_sep(bytes[0]) && is_sep(bytes[1]) {
        // file://...
        let after = &before_qf[2..];
        let host_end = after
            .bytes()
            .position(is_sep)
            .unwrap_or(after.len());
        let host_raw = &after[..host_end];
        let path_part = &after[host_end..];
        let mut path = Vec::new();
        let host = if host_raw.is_empty() {
            Some(UrlHost::Empty)
        } else if is_windows_drive_letter(host_raw) {
            // file://C:/foo -> host is empty, path starts with C:
            let mut full = host_raw.to_owned();
            full.push_str(path_part);
            parse_path_into(&full, "file", true, &mut path);
            return Ok(UrlRecord {
                scheme: "file".to_owned(),
                username: String::new(),
                password: String::new(),
                host: Some(UrlHost::Empty),
                port: None,
                opaque_path: None,
                path,
                query,
                fragment,
            });
        } else {
            let h = parse_host(host_raw, false)?;
            if matches!(&h, UrlHost::Domain(d) if d == "localhost") {
                Some(UrlHost::Empty)
            } else {
                Some(h)
            }
        };
        if !path_part.is_empty() {
            parse_path_into(&path_part[1..], "file", true, &mut path);
        } else {
            path.push(String::new());
        }
        return Ok(UrlRecord {
            scheme: "file".to_owned(),
            username: String::new(),
            password: String::new(),
            host,
            port: None,
            opaque_path: None,
            path,
            query,
            fragment,
        });
    }

    // file:/... or file:foo (relative to file base if present)
    if bytes.first().copied().is_some_and(is_sep) {
        let mut path = Vec::new();
        parse_path_into(&before_qf[1..], "file", true, &mut path);
        return Ok(UrlRecord {
            scheme: "file".to_owned(),
            username: String::new(),
            password: String::new(),
            host: Some(UrlHost::Empty),
            port: None,
            opaque_path: None,
            path,
            query,
            fragment,
        });
    }

    if let Some(b) = base.filter(|b| b.scheme == "file") {
        let mut rec = b.clone();
        rec.query = query;
        rec.fragment = fragment;
        if !before_qf.is_empty() {
            shorten_path("file", &mut rec.path);
            parse_path_into(before_qf, "file", true, &mut rec.path);
        }
        return Ok(rec);
    }

    let mut path = Vec::new();
    parse_path_into(before_qf, "file", true, &mut path);
    Ok(UrlRecord {
        scheme: "file".to_owned(),
        username: String::new(),
        password: String::new(),
        host: Some(UrlHost::Empty),
        port: None,
        opaque_path: None,
        path,
        query,
        fragment,
    })
}

/// Detect a leading valid URL scheme (`[A-Za-z][A-Za-z0-9+.-]*:`).
fn split_scheme(input: &str) -> Option<(String, &str)> {
    let bytes = input.as_bytes();
    if bytes.is_empty() || !bytes[0].is_ascii_alphabetic() {
        return None;
    }
    for (i, &b) in bytes.iter().enumerate() {
        if b == b':' {
            let scheme = input[..i].to_ascii_lowercase();
            return Some((scheme, &input[i + 1..]));
        }
        if !(b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.')) {
            return None;
        }
    }
    None
}

fn parse_url_record(raw_input: &str, base: Option<&UrlRecord>) -> Result<UrlRecord, &'static str> {
    let input = preprocess_url_input(raw_input);

    // 1. Check if input starts with a scheme
    if let Some((scheme, after_colon)) = split_scheme(&input) {
        if scheme == "file" {
            return parse_file_url(after_colon, base);
        }
        let special = is_special_scheme(&scheme);
        if special {
            // Check for same-scheme relative URL (e.g. `new URL("http:foo", "http://ex.com/a/b")`)
            let starts_with_slashes = after_colon.starts_with("//")
                || after_colon.starts_with("/\\")
                || after_colon.starts_with("\\/")
                || after_colon.starts_with("\\\\");
            if !starts_with_slashes {
                if let Some(b) = base.filter(|b| b.scheme == scheme) {
                    return parse_relative_against_base(after_colon, b);
                }
            }
            // Strip leading `/` and `\` after special scheme (`http:example.com`, `http:///example.com`)
            let trimmed = after_colon.trim_start_matches(['/', '\\']);
            let (username, password, host, port, path, query, fragment) =
                parse_authority_and_rest(trimmed, &scheme, true)?;
            return Ok(UrlRecord {
                scheme,
                username,
                password,
                host,
                port,
                opaque_path: None,
                path,
                query,
                fragment,
            });
        }

        // Non-special scheme
        if let Some(after_slashes) = after_colon.strip_prefix("//") {
            let (username, password, host, port, path, query, fragment) =
                parse_authority_and_rest(after_slashes, &scheme, false)?;
            return Ok(UrlRecord {
                scheme,
                username,
                password,
                host,
                port,
                opaque_path: None,
                path,
                query,
                fragment,
            });
        }

        // Non-special scheme without `//`: either path starting with `/` or opaque path
        let (before_qf, query, fragment) = split_query_and_fragment(after_colon, false);
        if let Some(rest_path) = before_qf.strip_prefix('/') {
            let mut path = Vec::new();
            parse_path_into(rest_path, &scheme, false, &mut path);
            return Ok(UrlRecord {
                scheme,
                username: String::new(),
                password: String::new(),
                host: None,
                port: None,
                opaque_path: None,
                path,
                query,
                fragment,
            });
        }
        let opq = percent_encode_str(before_qf, EncodeSet::C0);
        return Ok(UrlRecord {
            scheme,
            username: String::new(),
            password: String::new(),
            host: None,
            port: None,
            opaque_path: Some(opq),
            path: Vec::new(),
            query,
            fragment,
        });
    }

    // 2. No scheme: MUST have a base URL!
    let Some(base_rec) = base else {
        return Err("Invalid URL");
    };
    parse_relative_against_base(&input, base_rec)
}

fn parse_relative_against_base(
    input: &str,
    base: &UrlRecord,
) -> Result<UrlRecord, &'static str> {
    if base.opaque_path.is_some() {
        // Against an opaque-path base, ONLY `#fragment` relative URLs are valid!
        if let Some(frag) = input.strip_prefix('#') {
            let mut rec = base.clone();
            rec.fragment = Some(percent_encode_str(frag, EncodeSet::Fragment));
            return Ok(rec);
        }
        return Err("Cannot resolve relative URL against opaque-path base");
    }

    let special = base.is_special();

    // Empty relative URL: copy base without fragment
    if input.is_empty() {
        let mut rec = base.clone();
        rec.fragment = None;
        return Ok(rec);
    }

    // Fragment-only `#...`
    if let Some(frag) = input.strip_prefix('#') {
        let mut rec = base.clone();
        rec.fragment = Some(percent_encode_str(frag, EncodeSet::Fragment));
        return Ok(rec);
    }

    // Query-only `?query[#frag]`
    if let Some(after_q) = input.strip_prefix('?') {
        let mut rec = base.clone();
        let (_, query, fragment) = split_query_and_fragment(&format!("?{after_q}"), special);
        rec.query = query;
        rec.fragment = fragment;
        return Ok(rec);
    }

    // Scheme-relative `//authority/...` (or `\/`, `/\`, `\\` for special schemes)
    let bytes = input.as_bytes();
    let is_sep = |b: u8| b == b'/' || (special && b == b'\\');
    if bytes.len() >= 2 && is_sep(bytes[0]) && is_sep(bytes[1]) {
        if base.scheme == "file" {
            return parse_file_url(input, Some(base));
        }
        let after = &input[2..];
        let trimmed = if special {
            after.trim_start_matches(['/', '\\'])
        } else {
            after
        };
        let (username, password, host, port, path, query, fragment) =
            parse_authority_and_rest(trimmed, &base.scheme, special)?;
        return Ok(UrlRecord {
            scheme: base.scheme.clone(),
            username,
            password,
            host,
            port,
            opaque_path: None,
            path,
            query,
            fragment,
        });
    }

    let (before_qf, query, fragment) = split_query_and_fragment(input, special);
    let mut rec = UrlRecord {
        scheme: base.scheme.clone(),
        username: base.username.clone(),
        password: base.password.clone(),
        host: base.host.clone(),
        port: base.port,
        opaque_path: None,
        path: Vec::new(),
        query,
        fragment,
    };

    // Root-relative `/...` (or `\...` for special schemes)
    if bytes.first().copied().is_some_and(is_sep) {
        if base.scheme == "file" {
            rec.host = Some(UrlHost::Empty);
        }
        parse_path_into(&before_qf[1..], &rec.scheme, special, &mut rec.path);
        return Ok(rec);
    }

    // Relative path against base directory
    rec.path = base.path.clone();
    shorten_path(&rec.scheme, &mut rec.path);
    parse_path_into(before_qf, &rec.scheme, special, &mut rec.path);
    Ok(rec)
}

// ---------- application/x-www-form-urlencoded (URLSearchParams) ----------

fn decode_form_component(bytes: &[u8]) -> String {
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                if let (Some(hi), Some(lo)) = (hex_digit(bytes[i + 1]), hex_digit(bytes[i + 2])) {
                    out.push((hi << 4) | lo);
                    i += 3;
                } else {
                    out.push(b'%');
                    i += 1;
                }
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn encode_form_component(s: &str, out: &mut String) {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    for b in s.bytes() {
        match b {
            b' ' => out.push('+'),
            b'*' | b'-' | b'.' | b'_' | b'0'..=b'9' | b'A'..=b'Z' | b'a'..=b'z' => {
                out.push(b as char);
            }
            _ => {
                out.push('%');
                out.push(HEX[(b >> 4) as usize] as char);
                out.push(HEX[(b & 0x0F) as usize] as char);
            }
        }
    }
}

fn parse_query_pairs(raw: &str) -> Vec<(String, String)> {
    let stripped = raw.strip_prefix('?').unwrap_or(raw);
    if stripped.is_empty() {
        return Vec::new();
    }
    let mut pairs = Vec::new();
    for part in stripped.split('&') {
        if part.is_empty() {
            continue;
        }
        let (k, v) = match part.find('=') {
            Some(eq) => (&part[..eq], &part[eq + 1..]),
            None => (part, ""),
        };
        pairs.push((
            decode_form_component(k.as_bytes()),
            decode_form_component(v.as_bytes()),
        ));
    }
    pairs
}

// ============================================================================
// JS VM Storage & Interop for `URL` and `URLSearchParams`
// ============================================================================

pub(crate) fn install_url_apis(vm: &mut Vm) {
    // 1. `URL` constructor + static `canParse` / `parse` + lazy `prototype` (8 objects total!)
    let url_name = vm.interner.intern("URL");
    let url_ctor = alloc_builtin_fn(vm, url_name, 1, url_ctor_fn);
    vm.web_apis_state.url_ctor = url_ctor;
    def_fn_named_len(vm, url_ctor, "canParse", 1, url_can_parse);
    def_fn_named_len(vm, url_ctor, "parse", 1, url_parse_static);
    def_accessor_atom(
        vm,
        url_ctor,
        atoms::PROTOTYPE,
        "prototype",
        Some(url_proto_getter),
        None,
    );
    register_global_ctor(vm, "URL", url_ctor);

    // 2. `URLSearchParams` constructor + lazy `prototype` (4 objects total!)
    let sp_name = vm.interner.intern("URLSearchParams");
    let sp_ctor = alloc_builtin_fn(vm, sp_name, 0, usp_ctor_fn);
    vm.web_apis_state.url_search_params_ctor = sp_ctor;
    def_accessor_atom(
        vm,
        sp_ctor,
        atoms::PROTOTYPE,
        "prototype",
        Some(usp_proto_getter),
        None,
    );
    register_global_ctor(vm, "URLSearchParams", sp_ctor);
}

fn url_proto_getter(vm: &mut Vm, _this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_obj_id(ensure_url_proto(vm)))
}

fn usp_proto_getter(vm: &mut Vm, _this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_obj_id(ensure_usp_proto(vm)))
}

pub(crate) fn ensure_url_proto(vm: &mut Vm) -> u32 {
    if is_valid_oid(vm.web_apis_state.url_proto) {
        return vm.web_apis_state.url_proto;
    }
    let proto = vm.heap.alloc_plain_obj();
    vm.web_apis_state.url_proto = proto;

    def_accessor(vm, proto, "href", Some(url_get_href), Some(url_set_href));
    def_accessor(vm, proto, "origin", Some(url_get_origin), None);
    def_accessor(vm, proto, "protocol", Some(url_get_protocol), Some(url_set_protocol));
    def_accessor(vm, proto, "username", Some(url_get_username), Some(url_set_username));
    def_accessor(vm, proto, "password", Some(url_get_password), Some(url_set_password));
    def_accessor(vm, proto, "host", Some(url_get_host), Some(url_set_host));
    def_accessor(vm, proto, "hostname", Some(url_get_hostname), Some(url_set_hostname));
    def_accessor(vm, proto, "port", Some(url_get_port), Some(url_set_port));
    def_accessor(vm, proto, "pathname", Some(url_get_pathname), Some(url_set_pathname));
    def_accessor(vm, proto, "search", Some(url_get_search), Some(url_set_search));
    def_accessor(vm, proto, "hash", Some(url_get_hash), Some(url_set_hash));
    def_accessor(vm, proto, "searchParams", Some(url_get_search_params), None);

    def_fn_named_len(vm, proto, "toString", 0, url_get_href);
    def_fn_named_len(vm, proto, "toJSON", 0, url_get_href);

    let k_tag = sym_key_atom(vm, SYM_TO_STRING_TAG);
    let tag_val = Value::from_str_id(vm.heap.alloc_str("URL"));
    vm.heap.set_own_prop(proto, k_tag, tag_val);
    set_prop_attrs(vm, proto, k_tag, false, false, true);

    let ctor = vm.web_apis_state.url_ctor;
    finalize_lazy_prototype(vm, ctor, proto);
    proto
}

pub(crate) fn ensure_usp_proto(vm: &mut Vm) -> u32 {
    if is_valid_oid(vm.web_apis_state.url_search_params_proto) {
        return vm.web_apis_state.url_search_params_proto;
    }
    let proto = vm.heap.alloc_plain_obj();
    vm.web_apis_state.url_search_params_proto = proto;

    def_accessor(vm, proto, "size", Some(usp_get_size), None);
    def_fn_named_len(vm, proto, "append", 2, usp_append);
    def_fn_named_len(vm, proto, "delete", 1, usp_delete);
    def_fn_named_len(vm, proto, "get", 1, usp_get);
    def_fn_named_len(vm, proto, "getAll", 1, usp_get_all);
    def_fn_named_len(vm, proto, "has", 1, usp_has);
    def_fn_named_len(vm, proto, "set", 2, usp_set);
    def_fn_named_len(vm, proto, "sort", 0, usp_sort);
    def_fn_named_len(vm, proto, "toString", 0, usp_to_string);
    def_fn_named_len(vm, proto, "forEach", 1, usp_for_each);
    let entries_fn = def_fn_named_len(vm, proto, "entries", 0, usp_entries);
    def_fn_named_len(vm, proto, "keys", 0, usp_keys);
    def_fn_named_len(vm, proto, "values", 0, usp_values);

    let k_iter = sym_key_atom(vm, SYM_ITERATOR);
    vm.heap
        .set_own_prop(proto, k_iter, Value::from_obj_id(entries_fn));
    set_prop_attrs(vm, proto, k_iter, true, false, true);

    let k_tag = sym_key_atom(vm, SYM_TO_STRING_TAG);
    let tag_val = Value::from_str_id(vm.heap.alloc_str("URLSearchParams"));
    vm.heap.set_own_prop(proto, k_tag, tag_val);
    set_prop_attrs(vm, proto, k_tag, false, false, true);

    // Lazily create the `URLSearchParams` iterator prototype inheriting from `%IteratorPrototype%`
    if !is_valid_oid(vm.web_apis_state.url_search_params_iter_proto) {
        let iter_shape = vm.heap.shapes.root_for_proto(vm.heap.iterator_proto);
        let iter_proto = vm.heap.alloc_obj(iter_shape, ObjKind::Plain, NO_EXTRA);
        vm.heap.mark_as_proto(iter_proto);
        def_fn_named_len(vm, iter_proto, "next", 0, usp_iter_next);
        let itag = Value::from_str_id(vm.heap.alloc_str("URLSearchParams Iterator"));
        vm.heap.set_own_prop(iter_proto, k_tag, itag);
        set_prop_attrs(vm, iter_proto, k_tag, false, false, true);
        vm.web_apis_state.url_search_params_iter_proto = iter_proto;
    }

    let ctor = vm.web_apis_state.url_search_params_ctor;
    finalize_lazy_prototype(vm, ctor, proto);
    proto
}

pub(crate) fn is_url_obj(vm: &Vm, oid: u32) -> bool {
    vm.interner
        .lookup(PROP_U_BRAND)
        .and_then(|a| vm.heap.get_own_prop(oid, a))
        == Some(Value::TRUE)
}

pub(crate) fn is_url_search_params_obj(vm: &Vm, oid: u32) -> bool {
    vm.interner
        .lookup(PROP_SP_BRAND)
        .and_then(|a| vm.heap.get_own_prop(oid, a))
        == Some(Value::TRUE)
}

#[allow(dead_code)]
pub(crate) fn url_href_string(vm: &Vm, oid: u32) -> Option<String> {
    if !is_url_obj(vm, oid) {
        return None;
    }
    Some(load_url_record(vm, oid).serialize_href())
}

#[allow(dead_code)]
pub(crate) fn url_search_params_to_string(vm: &Vm, oid: u32) -> Option<String> {
    if !is_url_search_params_obj(vm, oid) {
        return None;
    }
    Some(serialize_usp_list(vm, oid))
}

fn require_url_oid(vm: &mut Vm, this: Value) -> Result<u32, Value> {
    let Some(oid) = this.as_obj_id() else {
        return Err(vm.throw_type_error("Illegal invocation: receiver is not a URL"));
    };
    if !is_url_obj(vm, oid) {
        return Err(vm.throw_type_error("Illegal invocation: receiver is not a URL"));
    }
    Ok(oid)
}

fn require_usp_oid(vm: &mut Vm, this: Value) -> Result<u32, Value> {
    let Some(oid) = this.as_obj_id() else {
        return Err(vm.throw_type_error("Illegal invocation: receiver is not a URLSearchParams"));
    };
    if !is_url_search_params_obj(vm, oid) {
        return Err(vm.throw_type_error("Illegal invocation: receiver is not a URLSearchParams"));
    }
    Ok(oid)
}

fn get_str_prop_raw(vm: &Vm, oid: u32, key: &str) -> String {
    vm.interner
        .lookup(key)
        .and_then(|a| vm.heap.get_own_prop(oid, a))
        .and_then(Value::as_str_id)
        .map(|sid| vm.heap.str_ref(sid).to_owned())
        .unwrap_or_default()
}

fn get_opt_str_prop_raw(vm: &Vm, oid: u32, key: &str) -> Option<String> {
    let v = vm.interner.lookup(key).and_then(|a| vm.heap.get_own_prop(oid, a))?;
    if v.is_null() || v.is_undefined() {
        return None;
    }
    v.as_str_id().map(|sid| vm.heap.str_ref(sid).to_owned())
}

fn load_url_record(vm: &Vm, oid: u32) -> UrlRecord {
    let scheme = get_str_prop_raw(vm, oid, PROP_U_SCHEME);
    let username = get_str_prop_raw(vm, oid, PROP_U_USER);
    let password = get_str_prop_raw(vm, oid, PROP_U_PASS);
    let hk = vm
        .interner
        .lookup(PROP_U_HOST_KIND)
        .and_then(|a| vm.heap.get_own_prop(oid, a))
        .and_then(Value::as_int)
        .unwrap_or(HOST_NONE);
    let host_str = get_str_prop_raw(vm, oid, PROP_U_HOST);
    let host = match hk {
        HOST_DOMAIN => Some(UrlHost::Domain(host_str)),
        HOST_IPV4 => parse_ipv4(&host_str).ok().map(UrlHost::Ipv4),
        HOST_IPV6 => {
            let inner = host_str
                .strip_prefix('[')
                .and_then(|s| s.strip_suffix(']'))
                .unwrap_or(&host_str);
            parse_ipv6(inner).ok().map(UrlHost::Ipv6)
        }
        HOST_OPAQUE => Some(UrlHost::Opaque(host_str)),
        HOST_EMPTY => Some(UrlHost::Empty),
        _ => None,
    };
    let port_i = vm
        .interner
        .lookup(PROP_U_PORT)
        .and_then(|a| vm.heap.get_own_prop(oid, a))
        .and_then(Value::as_int)
        .unwrap_or(-1);
    let port = if port_i >= 0 { Some(port_i as u16) } else { None };
    let is_opaque = vm
        .interner
        .lookup(PROP_U_OPAQUE)
        .and_then(|a| vm.heap.get_own_prop(oid, a))
        == Some(Value::TRUE);
    let path_str = get_str_prop_raw(vm, oid, PROP_U_PATH);
    let (opaque_path, path) = if is_opaque {
        (Some(path_str), Vec::new())
    } else if path_str.is_empty() {
        (None, Vec::new())
    } else {
        let stripped = path_str.strip_prefix('/').unwrap_or(&path_str);
        (None, stripped.split('/').map(str::to_owned).collect())
    };
    let query = get_opt_str_prop_raw(vm, oid, PROP_U_QUERY);
    let fragment = get_opt_str_prop_raw(vm, oid, PROP_U_FRAG);

    UrlRecord {
        scheme,
        username,
        password,
        host,
        port,
        opaque_path,
        path,
        query,
        fragment,
    }
}

fn save_url_record(vm: &mut Vm, oid: u32, rec: &UrlRecord, sync_sp: bool) {
    let k_brand = vm.interner.intern(PROP_U_BRAND);
    let k_scheme = vm.interner.intern(PROP_U_SCHEME);
    let k_user = vm.interner.intern(PROP_U_USER);
    let k_pass = vm.interner.intern(PROP_U_PASS);
    let k_hk = vm.interner.intern(PROP_U_HOST_KIND);
    let k_host = vm.interner.intern(PROP_U_HOST);
    let k_port = vm.interner.intern(PROP_U_PORT);
    let k_opq = vm.interner.intern(PROP_U_OPAQUE);
    let k_path = vm.interner.intern(PROP_U_PATH);
    let k_query = vm.interner.intern(PROP_U_QUERY);
    let k_frag = vm.interner.intern(PROP_U_FRAG);

    let v_scheme = Value::from_str_id(vm.heap.alloc_str(&rec.scheme));
    let v_user = Value::from_str_id(vm.heap.alloc_str(&rec.username));
    let v_pass = Value::from_str_id(vm.heap.alloc_str(&rec.password));
    let (hk, host_s) = match &rec.host {
        Some(h) => (h.kind_tag(), h.serialize()),
        None => (HOST_NONE, String::new()),
    };
    let v_host = Value::from_str_id(vm.heap.alloc_string(host_s));
    let v_port = Value::from_int(rec.port.map_or(-1, |p| p as i32));
    let v_opq = Value::from_bool(rec.opaque_path.is_some());
    let v_path = Value::from_str_id(vm.heap.alloc_string(rec.serialize_path()));
    let v_query = match &rec.query {
        Some(q) => Value::from_str_id(vm.heap.alloc_str(q)),
        None => Value::NULL,
    };
    let v_frag = match &rec.fragment {
        Some(f) => Value::from_str_id(vm.heap.alloc_str(f)),
        None => Value::NULL,
    };

    vm.heap.set_own_prop(oid, k_brand, Value::TRUE);
    vm.heap.set_own_prop(oid, k_scheme, v_scheme);
    vm.heap.set_own_prop(oid, k_user, v_user);
    vm.heap.set_own_prop(oid, k_pass, v_pass);
    vm.heap.set_own_prop(oid, k_hk, Value::from_int(hk));
    vm.heap.set_own_prop(oid, k_host, v_host);
    vm.heap.set_own_prop(oid, k_port, v_port);
    vm.heap.set_own_prop(oid, k_opq, v_opq);
    vm.heap.set_own_prop(oid, k_path, v_path);
    vm.heap.set_own_prop(oid, k_query, v_query);
    vm.heap.set_own_prop(oid, k_frag, v_frag);

    if sync_sp {
        if let Some(k_sp) = vm.interner.lookup(PROP_U_SP) {
            if let Some(sp_oid) = vm.heap.get_own_prop(oid, k_sp).and_then(Value::as_obj_id) {
                let pairs = parse_query_pairs(rec.query.as_deref().unwrap_or(""));
                replace_usp_list_from_pairs(vm, sp_oid, &pairs);
            }
        }
    }
}

fn alloc_url_object(vm: &mut Vm, rec: &UrlRecord) -> Value {
    let proto = ensure_url_proto(vm);
    let shape = vm.heap.shapes.root_for_proto(proto);
    let oid = vm.heap.alloc_obj(shape, ObjKind::Plain, NO_EXTRA);
    let k_sp = vm.interner.intern(PROP_U_SP);
    vm.heap.set_own_prop(oid, k_sp, Value::UNDEFINED);
    save_url_record(vm, oid, rec, false);
    Value::from_obj_id(oid)
}

fn parse_url_args(vm: &mut Vm, args: &[Value]) -> Result<Result<UrlRecord, &'static str>, Value> {
    if args.is_empty() {
        return Err(vm.throw_type_error("URL requires at least 1 argument"));
    }
    let input = to_string_checked(vm, args[0])?;
    let base_rec = match args.get(1).copied() {
        Some(v) if !v.is_undefined() => {
            let base_str = to_string_checked(vm, v)?;
            match parse_url_record(&base_str, None) {
                Ok(b) => Some(b),
                Err(_) => return Ok(Err("Invalid base URL")),
            }
        }
        _ => None,
    };
    Ok(parse_url_record(&input, base_rec.as_ref()))
}

fn url_ctor_fn(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    match parse_url_args(vm, args)? {
        Ok(rec) => Ok(alloc_url_object(vm, &rec)),
        Err(msg) => Err(vm.throw_type_error(msg)),
    }
}

fn url_can_parse(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_bool(parse_url_args(vm, args)?.is_ok()))
}

fn url_parse_static(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    match parse_url_args(vm, args)? {
        Ok(rec) => Ok(alloc_url_object(vm, &rec)),
        Err(_) => Ok(Value::NULL),
    }
}

// ---------- URL Getters & Setters ----------

fn url_get_href(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let oid = require_url_oid(vm, this)?;
    let s = load_url_record(vm, oid).serialize_href();
    Ok(Value::from_str_id(vm.heap.alloc_string(s)))
}

fn url_set_href(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let oid = require_url_oid(vm, this)?;
    let val = to_string_checked(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    let rec = parse_url_record(&val, None).map_err(|m| vm.throw_type_error(m))?;
    save_url_record(vm, oid, &rec, true);
    Ok(Value::UNDEFINED)
}

fn url_get_origin(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let oid = require_url_oid(vm, this)?;
    let s = load_url_record(vm, oid).serialize_origin();
    Ok(Value::from_str_id(vm.heap.alloc_string(s)))
}

fn url_get_protocol(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let oid = require_url_oid(vm, this)?;
    let s = format!("{}:", get_str_prop_raw(vm, oid, PROP_U_SCHEME));
    Ok(Value::from_str_id(vm.heap.alloc_string(s)))
}

fn url_set_protocol(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let oid = require_url_oid(vm, this)?;
    let raw = to_string_checked(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    let cleaned = strip_tab_and_newline(&raw);
    let candidate = cleaned.split(':').next().unwrap_or("");
    let bytes = candidate.as_bytes();
    if bytes.is_empty()
        || !bytes[0].is_ascii_alphabetic()
        || !bytes
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
    {
        return Ok(Value::UNDEFINED);
    }
    let new_scheme = candidate.to_ascii_lowercase();
    let mut rec = load_url_record(vm, oid);
    let old_special = rec.is_special();
    let new_special = is_special_scheme(&new_scheme);
    // WHATWG spec forbids changing between special and non-special schemes
    if old_special != new_special {
        return Ok(Value::UNDEFINED);
    }
    if (rec.has_credentials() || rec.port.is_some()) && new_scheme == "file" {
        return Ok(Value::UNDEFINED);
    }
    if rec.scheme == "file" && matches!(rec.host, Some(UrlHost::Empty) | None) && new_scheme != "file" {
        return Ok(Value::UNDEFINED);
    }
    rec.scheme = new_scheme;
    if rec.port.is_some() && default_port(&rec.scheme) == rec.port {
        rec.port = None;
    }
    save_url_record(vm, oid, &rec, false);
    Ok(Value::UNDEFINED)
}

fn url_get_username(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let oid = require_url_oid(vm, this)?;
    let s = get_str_prop_raw(vm, oid, PROP_U_USER);
    Ok(Value::from_str_id(vm.heap.alloc_string(s)))
}

fn url_set_username(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let oid = require_url_oid(vm, this)?;
    let val = to_string_checked(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    let mut rec = load_url_record(vm, oid);
    if rec.cannot_have_credentials_or_port() {
        return Ok(Value::UNDEFINED);
    }
    rec.username = percent_encode_str(&val, EncodeSet::Userinfo);
    save_url_record(vm, oid, &rec, false);
    Ok(Value::UNDEFINED)
}

fn url_get_password(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let oid = require_url_oid(vm, this)?;
    let s = get_str_prop_raw(vm, oid, PROP_U_PASS);
    Ok(Value::from_str_id(vm.heap.alloc_string(s)))
}

fn url_set_password(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let oid = require_url_oid(vm, this)?;
    let val = to_string_checked(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    let mut rec = load_url_record(vm, oid);
    if rec.cannot_have_credentials_or_port() {
        return Ok(Value::UNDEFINED);
    }
    rec.password = percent_encode_str(&val, EncodeSet::Userinfo);
    save_url_record(vm, oid, &rec, false);
    Ok(Value::UNDEFINED)
}

fn url_get_host(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let oid = require_url_oid(vm, this)?;
    let s = load_url_record(vm, oid).serialize_host_and_port();
    Ok(Value::from_str_id(vm.heap.alloc_string(s)))
}

fn url_set_host(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let oid = require_url_oid(vm, this)?;
    let raw = to_string_checked(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    let mut rec = load_url_record(vm, oid);
    if rec.opaque_path.is_some() {
        return Ok(Value::UNDEFINED);
    }
    let cleaned = strip_tab_and_newline(&raw);
    let special = rec.is_special();
    // Truncate at first `/`, `?`, `#` (or `\` for special schemes)
    let end = cleaned
        .bytes()
        .position(|b| matches!(b, b'/' | b'?' | b'#') || (special && b == b'\\'))
        .unwrap_or(cleaned.len());
    let hostport = &cleaned[..end];
    if hostport.is_empty() {
        if rec.scheme == "file" {
            rec.host = Some(UrlHost::Empty);
            rec.port = None;
            save_url_record(vm, oid, &rec, false);
        } else if !special && !rec.has_credentials() && rec.port.is_none() {
            rec.host = Some(UrlHost::Empty);
            save_url_record(vm, oid, &rec, false);
        }
        return Ok(Value::UNDEFINED);
    }
    let (host_str, port_opt) = if hostport.starts_with('[') {
        let Some(close) = hostport.find(']') else {
            return Ok(Value::UNDEFINED);
        };
        let after = &hostport[close + 1..];
        if after.is_empty() {
            (&hostport[..=close], None)
        } else if let Some(p) = after.strip_prefix(':') {
            (&hostport[..=close], Some(p))
        } else {
            return Ok(Value::UNDEFINED);
        }
    } else if let Some(colon) = hostport.find(':') {
        (&hostport[..colon], Some(&hostport[colon + 1..]))
    } else {
        (hostport, None)
    };
    if host_str.is_empty() {
        return Ok(Value::UNDEFINED);
    }
    let Ok(new_host) = parse_host(host_str, !special) else {
        return Ok(Value::UNDEFINED);
    };
    if let Some(p_str) = port_opt {
        if rec.scheme == "file" {
            return Ok(Value::UNDEFINED);
        }
        let Ok(new_port) = parse_port_str(p_str, &rec.scheme) else {
            return Ok(Value::UNDEFINED);
        };
        rec.port = new_port;
    }
    rec.host = Some(new_host);
    save_url_record(vm, oid, &rec, false);
    Ok(Value::UNDEFINED)
}

fn url_get_hostname(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let oid = require_url_oid(vm, this)?;
    let s = load_url_record(vm, oid).serialize_host();
    Ok(Value::from_str_id(vm.heap.alloc_string(s)))
}

fn url_set_hostname(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let oid = require_url_oid(vm, this)?;
    let raw = to_string_checked(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    let mut rec = load_url_record(vm, oid);
    if rec.opaque_path.is_some() {
        return Ok(Value::UNDEFINED);
    }
    let cleaned = strip_tab_and_newline(&raw);
    let special = rec.is_special();
    let end = cleaned
        .bytes()
        .position(|b| matches!(b, b'/' | b'?' | b'#') || (special && b == b'\\'))
        .unwrap_or(cleaned.len());
    let host_str = &cleaned[..end];
    if host_str.is_empty() {
        if rec.scheme == "file" {
            rec.host = Some(UrlHost::Empty);
            save_url_record(vm, oid, &rec, false);
        } else if !special && !rec.has_credentials() && rec.port.is_none() {
            rec.host = Some(UrlHost::Empty);
            save_url_record(vm, oid, &rec, false);
        }
        return Ok(Value::UNDEFINED);
    }
    if !host_str.starts_with('[') && host_str.contains(':') {
        return Ok(Value::UNDEFINED);
    }
    if let Ok(new_host) = parse_host(host_str, !special) {
        rec.host = Some(new_host);
        save_url_record(vm, oid, &rec, false);
    }
    Ok(Value::UNDEFINED)
}

fn url_get_port(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let oid = require_url_oid(vm, this)?;
    let p = vm
        .interner
        .lookup(PROP_U_PORT)
        .and_then(|a| vm.heap.get_own_prop(oid, a))
        .and_then(Value::as_int)
        .unwrap_or(-1);
    let s = if p >= 0 { p.to_string() } else { String::new() };
    Ok(Value::from_str_id(vm.heap.alloc_string(s)))
}

fn url_set_port(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let oid = require_url_oid(vm, this)?;
    let raw = to_string_checked(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    let mut rec = load_url_record(vm, oid);
    if rec.cannot_have_credentials_or_port() {
        return Ok(Value::UNDEFINED);
    }
    let cleaned = strip_tab_and_newline(&raw);
    if cleaned.is_empty() {
        rec.port = None;
        save_url_record(vm, oid, &rec, false);
        return Ok(Value::UNDEFINED);
    }
    // WHATWG port setter parses leading ASCII digits up to first non-digit if valid
    let digits_end = cleaned
        .bytes()
        .position(|b| !b.is_ascii_digit())
        .unwrap_or(cleaned.len());
    let digits = &cleaned[..digits_end];
    if digits.is_empty() {
        return Ok(Value::UNDEFINED);
    }
    if let Ok(new_port) = parse_port_str(digits, &rec.scheme) {
        rec.port = new_port;
        save_url_record(vm, oid, &rec, false);
    }
    Ok(Value::UNDEFINED)
}

fn url_get_pathname(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let oid = require_url_oid(vm, this)?;
    let s = get_str_prop_raw(vm, oid, PROP_U_PATH);
    Ok(Value::from_str_id(vm.heap.alloc_string(s)))
}

fn url_set_pathname(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let oid = require_url_oid(vm, this)?;
    let raw = to_string_checked(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    let mut rec = load_url_record(vm, oid);
    if rec.opaque_path.is_some() {
        return Ok(Value::UNDEFINED);
    }
    let cleaned = strip_tab_and_newline(&raw);
    let special = rec.is_special();
    rec.path.clear();
    let trimmed = if special {
        cleaned.strip_prefix(['/', '\\']).unwrap_or(&cleaned)
    } else {
        cleaned.strip_prefix('/').unwrap_or(&cleaned)
    };
    parse_path_into(trimmed, &rec.scheme, special, &mut rec.path);
    save_url_record(vm, oid, &rec, false);
    Ok(Value::UNDEFINED)
}

fn url_get_search(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let oid = require_url_oid(vm, this)?;
    let q = get_opt_str_prop_raw(vm, oid, PROP_U_QUERY);
    let s = match q {
        Some(ref qs) if !qs.is_empty() => format!("?{qs}"),
        _ => String::new(),
    };
    Ok(Value::from_str_id(vm.heap.alloc_string(s)))
}

fn url_set_search(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let oid = require_url_oid(vm, this)?;
    let raw = to_string_checked(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    let mut rec = load_url_record(vm, oid);
    let cleaned = strip_tab_and_newline(&raw);
    let body = cleaned.strip_prefix('?').unwrap_or(&cleaned);
    if body.is_empty() {
        rec.query = None;
    } else {
        let q_set = if rec.is_special() {
            EncodeSet::SpecialQuery
        } else {
            EncodeSet::Query
        };
        rec.query = Some(percent_encode_str(body, q_set));
    }
    save_url_record(vm, oid, &rec, true);
    Ok(Value::UNDEFINED)
}

fn url_get_hash(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let oid = require_url_oid(vm, this)?;
    let f = get_opt_str_prop_raw(vm, oid, PROP_U_FRAG);
    let s = match f {
        Some(ref fs) if !fs.is_empty() => format!("#{fs}"),
        _ => String::new(),
    };
    Ok(Value::from_str_id(vm.heap.alloc_string(s)))
}

fn url_set_hash(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let oid = require_url_oid(vm, this)?;
    let raw = to_string_checked(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    let mut rec = load_url_record(vm, oid);
    let cleaned = strip_tab_and_newline(&raw);
    let body = cleaned.strip_prefix('#').unwrap_or(&cleaned);
    if body.is_empty() {
        rec.fragment = None;
    } else {
        rec.fragment = Some(percent_encode_str(body, EncodeSet::Fragment));
    }
    save_url_record(vm, oid, &rec, false);
    Ok(Value::UNDEFINED)
}

fn url_get_search_params(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let oid = require_url_oid(vm, this)?;
    let k_sp = vm.interner.intern(PROP_U_SP);
    if let Some(existing) = vm.heap.get_own_prop(oid, k_sp) {
        if existing.is_obj() {
            return Ok(existing);
        }
    }
    let q = get_opt_str_prop_raw(vm, oid, PROP_U_QUERY);
    let pairs = parse_query_pairs(q.as_deref().unwrap_or(""));
    let sp_val = alloc_usp_object(vm, &pairs, Some(oid));
    vm.heap.set_own_prop(oid, k_sp, sp_val);
    Ok(sp_val)
}

// ============================================================================
// `URLSearchParams` Implementation
// ============================================================================

fn alloc_usp_object(vm: &mut Vm, pairs: &[(String, String)], url_oid: Option<u32>) -> Value {
    let proto = ensure_usp_proto(vm);
    let shape = vm.heap.shapes.root_for_proto(proto);
    let oid = vm.heap.alloc_obj(shape, ObjKind::Plain, NO_EXTRA);

    let mut elems = Vec::with_capacity(pairs.len() * 2);
    for (k, v) in pairs {
        elems.push(Value::from_str_id(vm.heap.alloc_str(k)));
        elems.push(Value::from_str_id(vm.heap.alloc_str(v)));
    }
    let arr_oid = vm.heap.alloc_array(elems);

    let k_brand = vm.interner.intern(PROP_SP_BRAND);
    let k_list = vm.interner.intern(PROP_SP_LIST);
    let k_url = vm.interner.intern(PROP_SP_URL);
    vm.heap.set_own_prop(oid, k_brand, Value::TRUE);
    vm.heap
        .set_own_prop(oid, k_list, Value::from_obj_id(arr_oid));
    vm.heap.set_own_prop(
        oid,
        k_url,
        url_oid.map_or(Value::UNDEFINED, Value::from_obj_id),
    );
    Value::from_obj_id(oid)
}

fn usp_list_aid(vm: &Vm, sp_oid: u32) -> usize {
    let k_list = vm.interner.lookup(PROP_SP_LIST).unwrap();
    let arr_oid = vm.heap.get_own_prop(sp_oid, k_list).unwrap().as_obj_id().unwrap();
    vm.heap.objects[arr_oid as usize].extra as usize
}

fn replace_usp_list_from_pairs(vm: &mut Vm, sp_oid: u32, pairs: &[(String, String)]) {
    let mut elems = Vec::with_capacity(pairs.len() * 2);
    for (k, v) in pairs {
        elems.push(Value::from_str_id(vm.heap.alloc_str(k)));
        elems.push(Value::from_str_id(vm.heap.alloc_str(v)));
    }
    let aid = usp_list_aid(vm, sp_oid);
    vm.heap.arrays[aid] = elems;
    vm.heap.sync_array_header(aid);
}

fn serialize_usp_list(vm: &Vm, sp_oid: u32) -> String {
    let aid = usp_list_aid(vm, sp_oid);
    let elems = &vm.heap.arrays[aid];
    let mut out = String::new();
    let mut i = 0usize;
    while i + 1 < elems.len() {
        if i > 0 {
            out.push('&');
        }
        let k = elems[i]
            .as_str_id()
            .map_or("", |sid| vm.heap.str_ref(sid));
        let v = elems[i + 1]
            .as_str_id()
            .map_or("", |sid| vm.heap.str_ref(sid));
        encode_form_component(k, &mut out);
        out.push('=');
        encode_form_component(v, &mut out);
        i += 2;
    }
    out
}

fn sync_usp_to_url(vm: &mut Vm, sp_oid: u32) {
    let Some(k_url) = vm.interner.lookup(PROP_SP_URL) else {
        return;
    };
    let Some(url_oid) = vm.heap.get_own_prop(sp_oid, k_url).and_then(Value::as_obj_id) else {
        return;
    };
    let serialized = serialize_usp_list(vm, sp_oid);
    let k_query = vm.interner.intern(PROP_U_QUERY);
    let q_val = if serialized.is_empty() {
        Value::NULL
    } else {
        Value::from_str_id(vm.heap.alloc_string(serialized))
    };
    vm.heap.set_own_prop(url_oid, k_query, q_val);
}

fn usp_ctor_fn(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let init = args.first().copied().unwrap_or(Value::UNDEFINED);
    if init.is_undefined() {
        return Ok(alloc_usp_object(vm, &[], None));
    }

    // Fast path: cloning another `URLSearchParams`
    if let Some(init_oid) = init.as_obj_id() {
        if is_url_search_params_obj(vm, init_oid) {
            let aid = usp_list_aid(vm, init_oid);
            let snapshot = vm.heap.arrays[aid].clone();
            let mut pairs = Vec::with_capacity(snapshot.len() / 2);
            let mut i = 0;
            while i + 1 < snapshot.len() {
                let k = snapshot[i]
                    .as_str_id()
                    .map_or_else(String::new, |sid| vm.heap.str_ref(sid).to_owned());
                let v = snapshot[i + 1]
                    .as_str_id()
                    .map_or_else(String::new, |sid| vm.heap.str_ref(sid).to_owned());
                pairs.push((k, v));
                i += 2;
            }
            return Ok(alloc_usp_object(vm, &pairs, None));
        }

        // Check if object is iterable (`[Symbol.iterator]` present and not nullish)
        let sym_iter = Value::from_sym_id(SYM_ITERATOR);
        let iter_method = vm.get_elem(init, sym_iter)?;
        if !iter_method.is_nullish() {
            if !is_callable(vm, iter_method) {
                return Err(vm.throw_type_error("URLSearchParams init is not iterable"));
            }
            let items = vm.collect_strict_iterable(init)?;
            let mut pairs = Vec::with_capacity(items.len());
            for entry in items {
                let tuple = vm.collect_strict_iterable(entry)?;
                if tuple.len() != 2 {
                    return Err(vm.throw_type_error(
                        "URLSearchParams sequence pair must have exactly 2 elements",
                    ));
                }
                let k = to_string_checked(vm, tuple[0])?;
                let v = to_string_checked(vm, tuple[1])?;
                pairs.push((k, v));
            }
            return Ok(alloc_usp_object(vm, &pairs, None));
        }

        // Otherwise treat as a record<USVString, USVString> (own enumerable string keys)
        let prop_order = vm
            .heap
            .shapes
            .get(vm.heap.objects[init_oid as usize].shape)
            .prop_order
            .clone();
        let mut pairs = Vec::new();
        for atom in prop_order {
            let ks = vm.interner.resolve(atom).to_owned();
            if ks.starts_with('\x01') {
                continue;
            }
            if let Some((_, enumerable, _)) = crate::builtins::get_prop_attrs(vm, init_oid, atom) {
                if !enumerable {
                    continue;
                }
            }
            let val = get_prop_str(vm, init, &ks)?;
            let vs = to_string_checked(vm, val)?;
            pairs.push((ks, vs));
        }
        return Ok(alloc_usp_object(vm, &pairs, None));
    }

    // String or primitive
    let s = to_string_checked(vm, init)?;
    let pairs = parse_query_pairs(&s);
    Ok(alloc_usp_object(vm, &pairs, None))
}

fn usp_get_size(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let oid = require_usp_oid(vm, this)?;
    let aid = usp_list_aid(vm, oid);
    Ok(Value::from_int((vm.heap.arrays[aid].len() / 2) as i32))
}

fn usp_append(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let oid = require_usp_oid(vm, this)?;
    if args.len() < 2 {
        return Err(vm.throw_type_error("URLSearchParams.append requires 2 arguments"));
    }
    let name = to_string_checked(vm, args[0])?;
    let val = to_string_checked(vm, args[1])?;
    let k_v = Value::from_str_id(vm.heap.alloc_string(name));
    let v_v = Value::from_str_id(vm.heap.alloc_string(val));
    let aid = usp_list_aid(vm, oid);
    vm.heap.arrays[aid].push(k_v);
    vm.heap.arrays[aid].push(v_v);
    vm.heap.sync_array_header(aid);
    sync_usp_to_url(vm, oid);
    Ok(Value::UNDEFINED)
}

fn usp_delete(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let oid = require_usp_oid(vm, this)?;
    if args.is_empty() {
        return Err(vm.throw_type_error("URLSearchParams.delete requires at least 1 argument"));
    }
    let name = to_string_checked(vm, args[0])?;
    let filter_val = match args.get(1).copied() {
        Some(v) if !v.is_undefined() => Some(to_string_checked(vm, v)?),
        _ => None,
    };
    let aid = usp_list_aid(vm, oid);
    let old = std::mem::take(&mut vm.heap.arrays[aid]);
    let mut kept = Vec::with_capacity(old.len());
    let mut i = 0;
    while i + 1 < old.len() {
        let k_match = old[i]
            .as_str_id()
            .is_some_and(|sid| vm.heap.str_ref(sid) == name.as_str());
        let remove = if !k_match {
            false
        } else if let Some(ref fv) = filter_val {
            old[i + 1]
                .as_str_id()
                .is_some_and(|sid| vm.heap.str_ref(sid) == fv.as_str())
        } else {
            true
        };
        if !remove {
            kept.push(old[i]);
            kept.push(old[i + 1]);
        }
        i += 2;
    }
    vm.heap.arrays[aid] = kept;
    vm.heap.sync_array_header(aid);
    sync_usp_to_url(vm, oid);
    Ok(Value::UNDEFINED)
}

fn usp_get(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let oid = require_usp_oid(vm, this)?;
    if args.is_empty() {
        return Err(vm.throw_type_error("URLSearchParams.get requires 1 argument"));
    }
    let name = to_string_checked(vm, args[0])?;
    let aid = usp_list_aid(vm, oid);
    let elems = &vm.heap.arrays[aid];
    let mut i = 0;
    while i + 1 < elems.len() {
        if elems[i]
            .as_str_id()
            .is_some_and(|sid| vm.heap.str_ref(sid) == name.as_str())
        {
            return Ok(elems[i + 1]);
        }
        i += 2;
    }
    Ok(Value::NULL)
}

fn usp_get_all(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let oid = require_usp_oid(vm, this)?;
    if args.is_empty() {
        return Err(vm.throw_type_error("URLSearchParams.getAll requires 1 argument"));
    }
    let name = to_string_checked(vm, args[0])?;
    let aid = usp_list_aid(vm, oid);
    let mut out = Vec::new();
    let elems = &vm.heap.arrays[aid];
    let mut i = 0;
    while i + 1 < elems.len() {
        if elems[i]
            .as_str_id()
            .is_some_and(|sid| vm.heap.str_ref(sid) == name.as_str())
        {
            out.push(elems[i + 1]);
        }
        i += 2;
    }
    let arr_oid = vm.heap.alloc_array(out);
    Ok(Value::from_obj_id(arr_oid))
}

fn usp_has(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let oid = require_usp_oid(vm, this)?;
    if args.is_empty() {
        return Err(vm.throw_type_error("URLSearchParams.has requires at least 1 argument"));
    }
    let name = to_string_checked(vm, args[0])?;
    let filter_val = match args.get(1).copied() {
        Some(v) if !v.is_undefined() => Some(to_string_checked(vm, v)?),
        _ => None,
    };
    let aid = usp_list_aid(vm, oid);
    let elems = &vm.heap.arrays[aid];
    let mut i = 0;
    while i + 1 < elems.len() {
        if elems[i]
            .as_str_id()
            .is_some_and(|sid| vm.heap.str_ref(sid) == name.as_str())
        {
            if let Some(ref fv) = filter_val {
                if elems[i + 1]
                    .as_str_id()
                    .is_some_and(|sid| vm.heap.str_ref(sid) == fv.as_str())
                {
                    return Ok(Value::TRUE);
                }
            } else {
                return Ok(Value::TRUE);
            }
        }
        i += 2;
    }
    Ok(Value::FALSE)
}

fn usp_set(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let oid = require_usp_oid(vm, this)?;
    if args.len() < 2 {
        return Err(vm.throw_type_error("URLSearchParams.set requires 2 arguments"));
    }
    let name = to_string_checked(vm, args[0])?;
    let val = to_string_checked(vm, args[1])?;
    let k_v = Value::from_str_id(vm.heap.alloc_str(&name));
    let v_v = Value::from_str_id(vm.heap.alloc_string(val));

    let aid = usp_list_aid(vm, oid);
    let old = std::mem::take(&mut vm.heap.arrays[aid]);
    let mut kept = Vec::with_capacity(old.len() + 2);
    let mut found = false;
    let mut i = 0;
    while i + 1 < old.len() {
        let is_match = old[i]
            .as_str_id()
            .is_some_and(|sid| vm.heap.str_ref(sid) == name.as_str());
        if is_match {
            if !found {
                kept.push(k_v);
                kept.push(v_v);
                found = true;
            }
        } else {
            kept.push(old[i]);
            kept.push(old[i + 1]);
        }
        i += 2;
    }
    if !found {
        kept.push(k_v);
        kept.push(v_v);
    }
    vm.heap.arrays[aid] = kept;
    vm.heap.sync_array_header(aid);
    sync_usp_to_url(vm, oid);
    Ok(Value::UNDEFINED)
}

fn usp_sort(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let oid = require_usp_oid(vm, this)?;
    let aid = usp_list_aid(vm, oid);
    let elems = &vm.heap.arrays[aid];
    let mut pairs: Vec<(Value, Value)> = Vec::with_capacity(elems.len() / 2);
    let mut i = 0;
    while i + 1 < elems.len() {
        pairs.push((elems[i], elems[i + 1]));
        i += 2;
    }
    // Stable sort by UTF-16 code unit order (WHATWG URLSearchParams §6.1)
    pairs.sort_by(|(ka, _), (kb, _)| {
        let sa = ka.as_str_id().map_or("", |sid| vm.heap.str_ref(sid));
        let sb = kb.as_str_id().map_or("", |sid| vm.heap.str_ref(sid));
        sa.encode_utf16().cmp(sb.encode_utf16())
    });
    let mut out = Vec::with_capacity(pairs.len() * 2);
    for (k, v) in pairs {
        out.push(k);
        out.push(v);
    }
    vm.heap.arrays[aid] = out;
    vm.heap.sync_array_header(aid);
    sync_usp_to_url(vm, oid);
    Ok(Value::UNDEFINED)
}

fn usp_to_string(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let oid = require_usp_oid(vm, this)?;
    let s = serialize_usp_list(vm, oid);
    Ok(Value::from_str_id(vm.heap.alloc_string(s)))
}

fn usp_for_each(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let oid = require_usp_oid(vm, this)?;
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    if !is_callable(vm, cb) {
        return Err(vm.throw_type_error("URLSearchParams.forEach callback is not a function"));
    }
    let this_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let mut pair_idx = 0usize;
    loop {
        let aid = usp_list_aid(vm, oid);
        let pos = pair_idx * 2;
        if pos + 1 >= vm.heap.arrays[aid].len() {
            break;
        }
        let k = vm.heap.arrays[aid][pos];
        let v = vm.heap.arrays[aid][pos + 1];
        vm.call_value(cb, this_arg, &[v, k, this])?;
        pair_idx += 1;
    }
    Ok(Value::UNDEFINED)
}

fn alloc_usp_iterator(vm: &mut Vm, sp_oid: u32, mode: i32) -> Value {
    let _ = ensure_usp_proto(vm);
    let iter_proto = vm.web_apis_state.url_search_params_iter_proto;
    let shape = vm.heap.shapes.root_for_proto(iter_proto);
    let iter_oid = vm.heap.alloc_obj(shape, ObjKind::Plain, NO_EXTRA);
    let k_target = vm.interner.intern(PROP_SPI_TARGET);
    let k_mode = vm.interner.intern(PROP_SPI_MODE);
    let k_idx = vm.interner.intern(PROP_SPI_IDX);
    vm.heap
        .set_own_prop(iter_oid, k_target, Value::from_obj_id(sp_oid));
    vm.heap
        .set_own_prop(iter_oid, k_mode, Value::from_int(mode));
    vm.heap.set_own_prop(iter_oid, k_idx, Value::from_int(0));
    Value::from_obj_id(iter_oid)
}

fn usp_entries(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let oid = require_usp_oid(vm, this)?;
    Ok(alloc_usp_iterator(vm, oid, SPI_ENTRIES))
}

fn usp_keys(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let oid = require_usp_oid(vm, this)?;
    Ok(alloc_usp_iterator(vm, oid, SPI_KEYS))
}

fn usp_values(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let oid = require_usp_oid(vm, this)?;
    Ok(alloc_usp_iterator(vm, oid, SPI_VALUES))
}

fn usp_iter_next(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(iter_oid) = this.as_obj_id() else {
        return Err(vm.throw_type_error("Illegal invocation on URLSearchParams Iterator"));
    };
    let k_target = vm.interner.intern(PROP_SPI_TARGET);
    let Some(target_val) = vm.heap.get_own_prop(iter_oid, k_target) else {
        return Err(vm.throw_type_error("Illegal invocation on URLSearchParams Iterator"));
    };
    let Some(sp_oid) = target_val.as_obj_id() else {
        return Ok(make_iter_result(vm, Value::UNDEFINED, true));
    };
    let k_mode = vm.interner.intern(PROP_SPI_MODE);
    let k_idx = vm.interner.intern(PROP_SPI_IDX);
    let mode = vm
        .heap
        .get_own_prop(iter_oid, k_mode)
        .and_then(Value::as_int)
        .unwrap_or(SPI_ENTRIES);
    let idx = vm
        .heap
        .get_own_prop(iter_oid, k_idx)
        .and_then(Value::as_int)
        .unwrap_or(0) as usize;
    let aid = usp_list_aid(vm, sp_oid);
    let pos = idx * 2;
    if pos + 1 >= vm.heap.arrays[aid].len() {
        vm.heap.set_own_prop(iter_oid, k_target, Value::UNDEFINED);
        return Ok(make_iter_result(vm, Value::UNDEFINED, true));
    }
    let k = vm.heap.arrays[aid][pos];
    let v = vm.heap.arrays[aid][pos + 1];
    vm.heap
        .set_own_prop(iter_oid, k_idx, Value::from_int((idx + 1) as i32));
    let out = match mode {
        SPI_KEYS => k,
        SPI_VALUES => v,
        _ => {
            let pair_oid = vm.heap.alloc_array_from_slice(&[k, v]);
            Value::from_obj_id(pair_oid)
        }
    };
    Ok(make_iter_result(vm, out, false))
}

//! Zero-UB canonical valid-UTF-8 bijection for ECMA-262 UTF-16 strings (including lone surrogates).
//!
//! # Representation
//! Every well-formed JS string without `U+FDD0` is stored **verbatim as standard UTF-8** (zero
//! memory or CPU overhead on ASCII and normal Unicode).
//!
//! Whenever a string contains a lone UTF-16 surrogate `u ∈ 0xD800..=0xDFFF`, or a literal
//! `U+FDD0` (Unicode noncharacter sentinel), it is escaped using valid UTF-8:
//! - Lone surrogate `u ∈ 0xD800..=0xDFFF` → `'\u{FDD0}'` (`EF B7 90`) +
//!   `char::from_u32(0x10_0000 + (u - 0xD800))` (`F4 80 ..`, 4 UTF-8 bytes; 7 bytes total).
//! - Literal `'\u{FDD0}'` → `'\u{FDD0}'` + `'\u{FDD1}'` (`EF B7 90 EF B7 91`, 6 bytes total).
//!
//! # Canonical Fusion Invariant
//! A lone high surrogate (`0xD800..=0xDBFF`) immediately followed by a lone low surrogate
//! (`0xDC00..=0xDFFF`) is ALWAYS fused into the single supplementary Unicode scalar
//! `0x10000 + (((hi - 0xD800) << 10) | (lo - 0xDC00))`.
//! This guarantees a **strict 1-to-1 bijection** with UTF-16 `Vec<u16>`, so `===`, `Hash`,
//! `Interner`, `Atom`, and `Shape` remain pure byte equality with zero special cases!

use std::borrow::Cow;
use std::cmp::Ordering;

/// Noncharacter sentinel prefix (`U+FDD0` = UTF-8 `[0xEF, 0xB7, 0x90]`).
pub const SENTINEL: char = '\u{FDD0}';
/// Escaped follower for a literal `U+FDD0` (`U+FDD1` = UTF-8 `[0xEF, 0xB7, 0x91]`).
pub const SENTINEL_ESC: char = '\u{FDD1}';
/// UTF-8 byte sequence of `SENTINEL`.
pub const SENTINEL_BYTES: [u8; 3] = [0xEF, 0xB7, 0x90];
/// Plane-16 base code point used to carry lone surrogates `0xD800..=0xDFFF`.
const SURR_BASE: u32 = 0x10_0000;

/// Fast check: returns `true` iff `bytes` contains the 3-byte sentinel `[0xEF, 0xB7, 0x90]`.
/// Only call on non-ASCII strings (ASCII strings can never contain `0xEF`).
#[inline]
pub fn has_sentinel(bytes: &[u8]) -> bool {
    let n = bytes.len();
    if n < 6 {
        return false;
    }
    let mut i = 0usize;
    while i + 5 < n {
        if bytes[i] == 0xEF && bytes[i + 1] == 0xB7 && bytes[i + 2] == 0x90 {
            return true;
        }
        i += 1;
    }
    false
}

/// Fast check for raw unescaped source/JSON input containing a literal `U+FDD0`.
#[inline]
pub fn has_raw_sentinel(bytes: &[u8]) -> bool {
    let n = bytes.len();
    if n < 3 {
        return false;
    }
    let mut i = 0usize;
    while i + 2 < n {
        if bytes[i] == 0xEF && bytes[i + 1] == 0xB7 && bytes[i + 2] == 0x90 {
            return true;
        }
        i += 1;
    }
    false
}

/// Decode a sentinel sequence starting at `bytes[pos]` (where `bytes[pos..pos+3] == SENTINEL_BYTES`).
/// Returns `Some((utf16_unit, total_bytes_consumed, is_lone_surrogate))` if valid sentinel escape.
#[inline]
fn decode_sentinel_at(bytes: &[u8], pos: usize) -> Option<(u16, usize, bool)> {
    if pos + 6 > bytes.len()
        || bytes[pos] != 0xEF
        || bytes[pos + 1] != 0xB7
        || bytes[pos + 2] != 0x90
    {
        return None;
    }
    // Literal `U+FDD0` escaped as `U+FDD0 U+FDD1` (6 bytes)
    if bytes[pos + 3] == 0xEF && bytes[pos + 4] == 0xB7 && bytes[pos + 5] == 0x91 {
        return Some((0xFDD0, 6, false));
    }
    // Lone surrogate encoded as `U+FDD0` + 4-byte scalar `0x10_0000..=0x10_07FF` (7 bytes)
    // UTF-8 of 0x10_0000..=0x10_07FF:
    //   b0 = 0xF4, b1 = 0x80, b2 = 0x80..=0x9F, b3 = 0x80..=0xBF
    if pos + 7 <= bytes.len() && bytes[pos + 3] == 0xF4 && bytes[pos + 4] == 0x80 {
        let b2 = bytes[pos + 5];
        let b3 = bytes[pos + 6];
        if (0x80..=0x9F).contains(&b2) && (0x80..=0xBF).contains(&b3) {
            let offset = (((b2 & 0x3F) as u16) << 6) | ((b3 & 0x3F) as u16);
            return Some((0xD800 + offset, 7, true));
        }
    }
    None
}

/// If `bytes` ends with an encoded lone HIGH surrogate (`0xD800..=0xDBFF`), return its u16 value.
#[inline]
fn trailing_high_surrogate(bytes: &[u8]) -> Option<u16> {
    let n = bytes.len();
    if n < 7 {
        return None;
    }
    if let Some((u, 7, true)) = decode_sentinel_at(bytes, n - 7) {
        if (0xD800..=0xDBFF).contains(&u) {
            return Some(u);
        }
    }
    None
}

/// If `bytes` starts with an encoded lone LOW surrogate (`0xDC00..=0xDFFF`), return its u16 value.
#[inline]
fn leading_low_surrogate(bytes: &[u8]) -> Option<u16> {
    if bytes.len() < 7 {
        return None;
    }
    if let Some((u, 7, true)) = decode_sentinel_at(bytes, 0) {
        if (0xDC00..=0xDFFF).contains(&u) {
            return Some(u);
        }
    }
    None
}

/// O(1) check whether concatenating `lhs + rhs` fuses a trailing high surrogate with a leading low surrogate.
#[inline]
pub fn can_fuse_boundary(lhs: &[u8], rhs: &[u8]) -> bool {
    let ln = lhs.len();
    let rn = rhs.len();
    if ln < 7 || rn < 7 || lhs[ln - 7] != 0xEF || rhs[0] != 0xEF {
        return false;
    }
    trailing_high_surrogate(lhs).is_some() && leading_low_surrogate(rhs).is_some()
}

/// Concatenate two canonical `wtf16` strings, fusing any boundary surrogate pair.
pub fn concat_fused(lhs: &str, rhs: &str) -> String {
    if let (Some(hi), Some(lo)) = (
        trailing_high_surrogate(lhs.as_bytes()),
        leading_low_surrogate(rhs.as_bytes()),
    ) {
        let cp = 0x10000 + ((((hi as u32) - 0xD800) << 10) | ((lo as u32) - 0xDC00));
        let fused = char::from_u32(cp).unwrap();
        let mut out = String::with_capacity(lhs.len() + rhs.len() - 10);
        out.push_str(&lhs[..lhs.len() - 7]);
        out.push(fused);
        out.push_str(&rhs[7..]);
        out
    } else {
        let mut out = String::with_capacity(lhs.len() + rhs.len());
        out.push_str(lhs);
        out.push_str(rhs);
        out
    }
}

/// Append canonical `rhs` onto canonical `out`, fusing any boundary surrogate pair.
#[inline]
pub fn push_str_fused(out: &mut String, rhs: &str) {
    if !out.is_empty() && !rhs.is_empty() && can_fuse_boundary(out.as_bytes(), rhs.as_bytes()) {
        let hi = trailing_high_surrogate(out.as_bytes()).unwrap();
        let lo = leading_low_surrogate(rhs.as_bytes()).unwrap();
        let cp = 0x10000 + ((((hi as u32) - 0xD800) << 10) | ((lo as u32) - 0xDC00));
        out.truncate(out.len() - 7);
        out.push(char::from_u32(cp).unwrap());
        out.push_str(&rhs[7..]);
    } else {
        out.push_str(rhs);
    }
}

/// Push a valid Unicode scalar value, escaping literal `U+FDD0`.
#[inline]
pub fn push_scalar(out: &mut String, ch: char) {
    if ch == SENTINEL {
        out.push(SENTINEL);
        out.push(SENTINEL_ESC);
    } else {
        out.push(ch);
    }
}

/// Push a single UTF-16 code unit into a canonical `wtf16` `String`, fusing high+low pairs.
#[inline]
pub fn push_utf16_unit(out: &mut String, u: u16) {
    if (0xD800..=0xDFFF).contains(&u) {
        if (0xDC00..=0xDFFF).contains(&u) {
            if let Some(hi) = trailing_high_surrogate(out.as_bytes()) {
                let cp = 0x10000 + ((((hi as u32) - 0xD800) << 10) | ((u as u32) - 0xDC00));
                out.truncate(out.len() - 7);
                out.push(char::from_u32(cp).unwrap());
                return;
            }
        }
        out.push(SENTINEL);
        out.push(char::from_u32(SURR_BASE + (u as u32 - 0xD800)).unwrap());
    } else {
        push_scalar(out, char::from_u32(u as u32).unwrap());
    }
}

/// Push a single UTF-16 code unit into a canonical `wtf16` UTF-8 `Vec<u8>`, fusing high+low pairs.
#[inline]
pub fn push_utf16_unit_bytes(out: &mut Vec<u8>, u: u16) {
    if (0xD800..=0xDFFF).contains(&u) {
        if (0xDC00..=0xDFFF).contains(&u) {
            if let Some(hi) = trailing_high_surrogate(out) {
                let cp = 0x10000 + ((((hi as u32) - 0xD800) << 10) | ((u as u32) - 0xDC00));
                out.truncate(out.len() - 7);
                let mut tmp = [0u8; 4];
                let enc = char::from_u32(cp).unwrap().encode_utf8(&mut tmp);
                out.extend_from_slice(enc.as_bytes());
                return;
            }
        }
        out.extend_from_slice(&SENTINEL_BYTES);
        let mut tmp = [0u8; 4];
        let enc = char::from_u32(SURR_BASE + (u as u32 - 0xD800))
            .unwrap()
            .encode_utf8(&mut tmp);
        out.extend_from_slice(enc.as_bytes());
    } else if u == 0xFDD0 {
        out.extend_from_slice(&SENTINEL_BYTES);
        out.extend_from_slice(&[0xEF, 0xB7, 0x91]);
    } else {
        let mut tmp = [0u8; 4];
        let enc = char::from_u32(u as u32).unwrap().encode_utf8(&mut tmp);
        out.extend_from_slice(enc.as_bytes());
    }
}

/// Push a Unicode code point `0..=0x10_FFFF` (including lone surrogates `0xD800..=0xDFFF`).
#[inline]
pub fn push_code_point(out: &mut String, cp: u32) {
    if (0xD800..=0xDFFF).contains(&cp) {
        push_utf16_unit(out, cp as u16);
    } else if let Some(ch) = char::from_u32(cp) {
        push_scalar(out, ch);
    } else {
        out.push('\u{FFFD}');
    }
}

/// Encode a single UTF-16 code unit into its canonical `wtf16` string.
#[inline]
pub fn encode_single_u16(u: u16) -> String {
    let mut s = String::with_capacity(7);
    push_utf16_unit(&mut s, u);
    s
}

/// Encode a slice of UTF-16 code units into a canonical `wtf16` string.
pub fn from_utf16_units(units: &[u16]) -> String {
    let mut out = String::with_capacity(units.len());
    for &u in units {
        push_utf16_unit(&mut out, u);
    }
    out
}

/// Escape any literal `U+FDD0` in raw external UTF-8 input into canonical `wtf16`.
#[inline]
pub fn escape_raw_str(raw: &str) -> Cow<'_, str> {
    if !has_raw_sentinel(raw.as_bytes()) {
        return Cow::Borrowed(raw);
    }
    let mut out = String::with_capacity(raw.len() + 6);
    for ch in raw.chars() {
        push_scalar(&mut out, ch);
    }
    Cow::Owned(out)
}

/// Returns `true` iff `s` contains at least one encoded lone UTF-16 surrogate.
pub fn contains_lone_surrogate(s: &str) -> bool {
    let bytes = s.as_bytes();
    if !has_sentinel(bytes) {
        return false;
    }
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == 0xEF {
            if let Some((_, len, is_surr)) = decode_sentinel_at(bytes, i) {
                if is_surr {
                    return true;
                }
                i += len;
                continue;
            }
        }
        i += 1;
    }
    false
}

/// ECMA-262 `String.prototype.toWellFormed()`: replaces every lone surrogate with `U+FFFD`
/// while preserving any escaped literal `U+FDD0` in canonical `wtf16` form.
pub fn to_well_formed(s: &str) -> Cow<'_, str> {
    if !contains_lone_surrogate(s) {
        return Cow::Borrowed(s);
    }
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    let mut copy_from = 0usize;
    while i < bytes.len() {
        if bytes[i] == 0xEF {
            if let Some((_, len, is_surr)) = decode_sentinel_at(bytes, i) {
                if is_surr {
                    out.push_str(&s[copy_from..i]);
                    out.push('\u{FFFD}');
                    i += len;
                    copy_from = i;
                    continue;
                }
                i += len;
                continue;
            }
        }
        i += 1;
    }
    out.push_str(&s[copy_from..]);
    Cow::Owned(out)
}

/// Convert canonical `wtf16` to external valid UTF-8 (`TextEncoder`, `encodeURI`, host output):
/// lone surrogates become `U+FFFD`, escaped `U+FDD0 U+FDD1` becomes literal `U+FDD0`.
pub fn to_utf8_lossy(s: &str) -> Cow<'_, str> {
    let bytes = s.as_bytes();
    if !has_sentinel(bytes) {
        return Cow::Borrowed(s);
    }
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    let mut copy_from = 0usize;
    while i < bytes.len() {
        if bytes[i] == 0xEF {
            if let Some((_, len, is_surr)) = decode_sentinel_at(bytes, i) {
                out.push_str(&s[copy_from..i]);
                if is_surr {
                    out.push('\u{FFFD}');
                } else {
                    out.push(SENTINEL);
                }
                i += len;
                copy_from = i;
                continue;
            }
        }
        i += 1;
    }
    out.push_str(&s[copy_from..]);
    Cow::Owned(out)
}

/// Exact UTF-16 code unit iterator over a canonical `wtf16` string.
pub struct Utf16UnitsIter<'a> {
    bytes: &'a [u8],
    pos: usize,
    pending_lo: Option<u16>,
}

impl<'a> Iterator for Utf16UnitsIter<'a> {
    type Item = u16;

    #[inline]
    fn next(&mut self) -> Option<u16> {
        if let Some(lo) = self.pending_lo.take() {
            return Some(lo);
        }
        if self.pos >= self.bytes.len() {
            return None;
        }
        let b0 = self.bytes[self.pos];
        if b0 < 0x80 {
            self.pos += 1;
            return Some(b0 as u16);
        }
        if b0 == 0xEF {
            if let Some((u, len, _)) = decode_sentinel_at(self.bytes, self.pos) {
                self.pos += len;
                return Some(u);
            }
        }
        let (cp, clen) = decode_utf8_at(self.bytes, self.pos);
        self.pos += clen;
        if cp <= 0xFFFF {
            Some(cp as u16)
        } else {
            let v = cp - 0x10000;
            self.pending_lo = Some((0xDC00 + (v & 0x3FF)) as u16);
            Some((0xD800 + (v >> 10)) as u16)
        }
    }
}

#[inline(always)]
fn decode_utf8_at(bytes: &[u8], b: usize) -> (u32, usize) {
    let b0 = bytes[b];
    if b0 < 0x80 {
        (b0 as u32, 1)
    } else if b0 < 0xE0 {
        let b1 = bytes[b + 1];
        ((((b0 & 0x1F) as u32) << 6) | ((b1 & 0x3F) as u32), 2)
    } else if b0 < 0xF0 {
        let b1 = bytes[b + 1];
        let b2 = bytes[b + 2];
        (
            (((b0 & 0x0F) as u32) << 12) | (((b1 & 0x3F) as u32) << 6) | ((b2 & 0x3F) as u32),
            3,
        )
    } else {
        let b1 = bytes[b + 1];
        let b2 = bytes[b + 2];
        let b3 = bytes[b + 3];
        (
            (((b0 & 0x07) as u32) << 18)
                | (((b1 & 0x3F) as u32) << 12)
                | (((b2 & 0x3F) as u32) << 6)
                | ((b3 & 0x3F) as u32),
            4,
        )
    }
}

/// Iterate exact ECMA-262 UTF-16 code units of `s`.
#[inline]
pub fn utf16_units(s: &str) -> Utf16UnitsIter<'_> {
    Utf16UnitsIter {
        bytes: s.as_bytes(),
        pos: 0,
        pending_lo: None,
    }
}

/// Exact ECMA-262 UTF-16 length of `s` (handles ASCII, normal UTF-8, and `wtf16` sentinels).
#[inline]
pub fn utf16_len(s: &str) -> usize {
    if s.is_ascii() {
        return s.len();
    }
    let bytes = s.as_bytes();
    if !has_sentinel(bytes) {
        return s.encode_utf16().count();
    }
    let mut pos = 0usize;
    let mut count = 0usize;
    while pos < bytes.len() {
        let b0 = bytes[pos];
        if b0 < 0x80 {
            pos += 1;
            count += 1;
        } else if b0 == 0xEF {
            if let Some((_, len, _)) = decode_sentinel_at(bytes, pos) {
                pos += len;
                count += 1;
                continue;
            }
            pos += 3;
            count += 1;
        } else if b0 < 0xE0 {
            pos += 2;
            count += 1;
        } else if b0 < 0xF0 {
            pos += 3;
            count += 1;
        } else {
            pos += 4;
            count += 2;
        }
    }
    count
}

/// Exact ECMA-262 `charCodeAt(u16_idx)` for sentinel-bearing strings.
pub fn char_code_at(s: &str, u16_idx: usize) -> Option<u16> {
    utf16_units(s).nth(u16_idx)
}

/// Exact ECMA-262 `codePointAt(u16_idx)` for sentinel-bearing (or general) strings.
pub fn code_point_at(s: &str, u16_idx: usize) -> Option<u32> {
    let bytes = s.as_bytes();
    let mut pos = 0usize;
    let mut cur_u16 = 0usize;
    while pos < bytes.len() {
        let b0 = bytes[pos];
        if b0 < 0x80 {
            if cur_u16 == u16_idx {
                return Some(b0 as u32);
            }
            pos += 1;
            cur_u16 += 1;
            continue;
        }
        if b0 == 0xEF {
            if let Some((u, len, _)) = decode_sentinel_at(bytes, pos) {
                if cur_u16 == u16_idx {
                    return Some(u as u32);
                }
                pos += len;
                cur_u16 += 1;
                continue;
            }
        }
        let (cp, clen) = decode_utf8_at(bytes, pos);
        let step = if clen == 4 { 2 } else { 1 };
        if cur_u16 == u16_idx {
            return Some(cp);
        }
        if step == 2 && cur_u16 + 1 == u16_idx {
            return Some(0xDC00 + ((cp - 0x10000) & 0x3FF));
        }
        pos += clen;
        cur_u16 += step;
    }
    None
}

/// Convert UTF-16 index to `(byte_offset, is_low_surrogate_of_4byte_char)` for sentinel-bearing strings.
pub fn utf16_to_byte_offset(s: &str, u16_idx: usize) -> (usize, bool) {
    let bytes = s.as_bytes();
    let mut pos = 0usize;
    let mut cur_u16 = 0usize;
    while pos < bytes.len() {
        if cur_u16 == u16_idx {
            return (pos, false);
        }
        let b0 = bytes[pos];
        if b0 < 0x80 {
            pos += 1;
            cur_u16 += 1;
        } else if b0 == 0xEF {
            if let Some((_, len, _)) = decode_sentinel_at(bytes, pos) {
                pos += len;
                cur_u16 += 1;
                continue;
            }
            pos += 3;
            cur_u16 += 1;
        } else if b0 < 0xE0 {
            pos += 2;
            cur_u16 += 1;
        } else if b0 < 0xF0 {
            pos += 3;
            cur_u16 += 1;
        } else {
            if cur_u16 + 1 == u16_idx {
                return (pos, true);
            }
            pos += 4;
            cur_u16 += 2;
        }
    }
    (bytes.len(), false)
}

/// Convert byte offset to exact UTF-16 index for sentinel-bearing strings.
pub fn byte_to_utf16_offset(s: &str, byte_off: usize) -> usize {
    let limit = byte_off.min(s.len());
    utf16_len(&s[..limit])
}

/// Extract exact UTF-16 slice `[start_u16, end_u16)` into canonical `wtf16` `String`.
/// Handles lone surrogates AND splits of 4-byte supplementary characters accurately!
pub fn slice_utf16(s: &str, start_u16: usize, end_u16: usize) -> String {
    if start_u16 >= end_u16 {
        return String::new();
    }
    let mut out = String::new();
    for u in utf16_units(s).skip(start_u16).take(end_u16 - start_u16) {
        push_utf16_unit(&mut out, u);
    }
    out
}

/// Return the `idx`-th code-point item for `String.prototype[Symbol.iterator]` on sentinel strings.
/// Per ECMA-262 §22.1.5.1, astral surrogate pairs yield 1 2-unit string and lone surrogates yield 1 1-unit string.
pub fn iter_code_point_str(s: &str, item_idx: usize) -> Option<String> {
    let bytes = s.as_bytes();
    let mut pos = 0usize;
    let mut cur = 0usize;
    while pos < bytes.len() {
        let b0 = bytes[pos];
        let step_bytes = if b0 < 0x80 {
            1
        } else if b0 == 0xEF {
            if let Some((_, len, _)) = decode_sentinel_at(bytes, pos) {
                len
            } else {
                3
            }
        } else if b0 < 0xE0 {
            2
        } else if b0 < 0xF0 {
            3
        } else {
            4
        };
        if cur == item_idx {
            return Some(s[pos..pos + step_bytes].to_owned());
        }
        pos += step_bytes;
        cur += 1;
    }
    None
}

/// Return the next canonical `wtf16` code point slice starting at `byte_idx` and the next byte index.
/// A surrogate pair is already fused as a 4-byte UTF-8 char; a lone surrogate is a 7-byte sentinel
/// escape; an escaped `U+FDD0` is a 6-byte sentinel escape. O(1), zero allocation.
#[inline]
pub fn next_code_point_slice(s: &str, byte_idx: usize) -> Option<(&str, usize)> {
    let bytes = s.as_bytes();
    if byte_idx >= bytes.len() {
        return None;
    }
    let b0 = bytes[byte_idx];
    let step_bytes = if b0 < 0x80 {
        1
    } else if b0 == 0xEF {
        if let Some((_, len, _)) = decode_sentinel_at(bytes, byte_idx) {
            len
        } else {
            3
        }
    } else if b0 < 0xE0 {
        2
    } else if b0 < 0xF0 {
        3
    } else {
        4
    };
    let next = byte_idx + step_bytes;
    Some((&s[byte_idx..next], next))
}

/// Exact ECMA-262 code point count for `String.prototype[Symbol.iterator]` (e.g. `[...s].length`).
/// Each supplementary astral scalar counts as 1, each lone surrogate (7-byte sentinel) counts as 1,
/// and each escaped `U+FDD0` (6-byte sentinel) counts as 1.
#[inline]
pub fn code_point_count(s: &str) -> usize {
    if s.is_ascii() {
        return s.len();
    }
    if !has_sentinel(s.as_bytes()) {
        return s.chars().count();
    }
    let mut pos = 0usize;
    let mut count = 0usize;
    while let Some((_, next)) = next_code_point_slice(s, pos) {
        count += 1;
        pos = next;
    }
    count
}

/// Fuse any adjacent high+low lone surrogate escape sequences inside a concatenated `wtf16` string.
/// Zero-copy fast path whenever no sentinel byte `0xEF 0xB7 0x90` is present.
#[inline]
pub fn fuse_adjacent_surrogates(s: &str) -> std::borrow::Cow<'_, str> {
    let bytes = s.as_bytes();
    if !has_sentinel(bytes) {
        return std::borrow::Cow::Borrowed(s);
    }
    let mut out = String::with_capacity(bytes.len());
    let mut i = 0usize;
    let mut fused_any = false;
    while i < bytes.len() {
        if bytes[i] == 0xEF {
            if let Some((u, len, is_surr)) = decode_sentinel_at(bytes, i) {
                if is_surr && (0xD800..=0xDBFF).contains(&u) && i + len < bytes.len() && bytes[i + len] == 0xEF {
                    if let Some((lo, lo_len, true)) = decode_sentinel_at(bytes, i + len) {
                        if (0xDC00..=0xDFFF).contains(&lo) {
                            let cp = 0x10000 + ((((u as u32) - 0xD800) << 10) | ((lo as u32) - 0xDC00));
                            out.push(char::from_u32(cp).unwrap());
                            i += len + lo_len;
                            fused_any = true;
                            continue;
                        }
                    }
                }
                out.push_str(&s[i..i + len]);
                i += len;
                continue;
            }
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    if fused_any {
        std::borrow::Cow::Owned(out)
    } else {
        std::borrow::Cow::Borrowed(s)
    }
}

/// ECMA-262 UTF-16 code-unit lexicographic comparison with zero-overhead ASCII fast path
/// and exact lone-surrogate ordering.
#[inline]
pub fn cmp_utf16(a: &str, b: &str) -> Ordering {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    let min_len = ab.len().min(bb.len());
    let mut i = 0;
    while i < min_len && ab[i] == bb[i] {
        i += 1;
    }
    if i == min_len {
        return ab.len().cmp(&bb.len());
    }
    if ab[i] < 0x80 && bb[i] < 0x80 {
        return ab[i].cmp(&bb[i]);
    }
    if has_sentinel(ab) || has_sentinel(bb) {
        return utf16_units(a).cmp(utf16_units(b));
    }
    while i > 0 && (ab[i] & 0xC0) == 0x80 {
        i -= 1;
    }
    a[i..].encode_utf16().cmp(b[i..].encode_utf16())
}

/// Extract the high or low surrogate of the 4-byte UTF-8 character at `bytes[byte_off]`.
#[inline]
pub fn split_astral_surrogates(bytes: &[u8], byte_off: usize) -> (u16, u16) {
    let (cp, _) = decode_utf8_at(bytes, byte_off);
    let v = cp - 0x10000;
    ((0xD800 + (v >> 10)) as u16, (0xDC00 + (v & 0x3FF)) as u16)
}

/// Write a canonical `wtf16` string as a JSON-quoted string (with optional trailing `:`) per
/// ECMA-262 §25.5.2.2 `QuoteJSONString`: lone surrogates emit `\ud834`, escaped `U+FDD0` emits
/// raw UTF-8 `U+FDD0`.
pub fn write_json_escaped_bytes(s: &str, out: &mut Vec<u8>, with_colon: bool) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let bytes = s.as_bytes();
    out.reserve(bytes.len() + 8);
    out.push(b'"');
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b < 0x20 || b == b'"' || b == b'\\' {
            match b {
                b'"' => out.extend_from_slice(b"\\\""),
                b'\\' => out.extend_from_slice(b"\\\\"),
                b'\n' => out.extend_from_slice(b"\\n"),
                b'\r' => out.extend_from_slice(b"\\r"),
                b'\t' => out.extend_from_slice(b"\\t"),
                0x08 => out.extend_from_slice(b"\\b"),
                0x0C => out.extend_from_slice(b"\\f"),
                _ => out.extend_from_slice(&[
                    b'\\',
                    b'u',
                    b'0',
                    b'0',
                    HEX[(b >> 4) as usize],
                    HEX[(b & 0x0F) as usize],
                ]),
            }
            i += 1;
        } else if b == 0xEF {
            if let Some((u, len, is_surr)) = decode_sentinel_at(bytes, i) {
                if is_surr {
                    out.extend_from_slice(&[
                        b'\\',
                        b'u',
                        HEX[((u >> 12) & 0xF) as usize],
                        HEX[((u >> 8) & 0xF) as usize],
                        HEX[((u >> 4) & 0xF) as usize],
                        HEX[(u & 0xF) as usize],
                    ]);
                } else {
                    // Keep canonical wtf16 escaped U+FDD0 (`\xEF\xB7\x90\xEF\xB7\x91`) intact
                    // because `JSON.stringify` returns a JS string stored in canonical wtf16.
                    out.extend_from_slice(&bytes[i..i + len]);
                }
                i += len;
            } else {
                out.push(b);
                i += 1;
            }
        } else {
            out.push(b);
            i += 1;
        }
    }
    if with_colon {
        out.extend_from_slice(b"\":");
    } else {
        out.push(b'"');
    }
}

/// Append a JSON-escaped canonical `wtf16` string into a `String` buffer.
pub fn push_json_escaped_str(s: &str, out: &mut String) {
    let mut tmp = Vec::with_capacity(s.len() + 8);
    write_json_escaped_bytes(s, &mut tmp, false);
    // SAFETY: `write_json_escaped_bytes` emits only valid UTF-8 and ASCII JSON escapes.
    out.push_str(unsafe { std::str::from_utf8_unchecked(&tmp) });
}

/// Split `s` into alternating `(well_formed_utf8_segment, Option<lone_surrogate_u16>)` chunks so
/// algorithms like Unicode `normalize` can process well-formed text while preserving lone surrogates.
pub fn map_well_formed_segments(s: &str, mut f: impl FnMut(&str, &mut String)) -> String {
    let bytes = s.as_bytes();
    if !has_sentinel(bytes) {
        let mut out = String::with_capacity(s.len());
        f(s, &mut out);
        return out;
    }
    let mut out = String::with_capacity(s.len());
    let mut seg = String::new();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == 0xEF {
            if let Some((u, len, is_surr)) = decode_sentinel_at(bytes, i) {
                if is_surr {
                    if !seg.is_empty() {
                        let mut norm = String::new();
                        f(&seg, &mut norm);
                        out.push_str(&escape_raw_str(&norm));
                        seg.clear();
                    }
                    push_utf16_unit(&mut out, u);
                } else {
                    seg.push(SENTINEL);
                }
                i += len;
                continue;
            }
        }
        let ch = s[i..].chars().next().unwrap();
        seg.push(ch);
        i += ch.len_utf8();
    }
    if !seg.is_empty() {
        let mut norm = String::new();
        f(&seg, &mut norm);
        out.push_str(&escape_raw_str(&norm));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lone_surrogates_and_fusion_bijection() {
        let mut hi = String::new();
        push_utf16_unit(&mut hi, 0xD83D);
        let mut lo = String::new();
        push_utf16_unit(&mut lo, 0xDE00);

        assert!(contains_lone_surrogate(&hi));
        assert!(contains_lone_surrogate(&lo));
        assert_eq!(utf16_len(&hi), 1);
        assert_eq!(char_code_at(&hi, 0), Some(0xD83D));
        assert_eq!(code_point_at(&hi, 0), Some(0xD83D));

        assert!(can_fuse_boundary(hi.as_bytes(), lo.as_bytes()));
        let fused = concat_fused(&hi, &lo);
        assert_eq!(fused, "😀");
        assert!(!contains_lone_surrogate(&fused));
        assert!(!has_sentinel(fused.as_bytes()));

        assert_eq!(slice_utf16(&fused, 0, 1), hi);
        assert_eq!(slice_utf16(&fused, 1, 2), lo);

        // Order check: \u{10000} (0xD800 0xDC00) < \uFFFF (0xFFFF)
        assert_eq!(cmp_utf16("\u{10000}", "\u{FFFF}"), Ordering::Less);
        assert_eq!(cmp_utf16(&hi, "\u{FFFF}"), Ordering::Less);
        assert_eq!(cmp_utf16(&hi, &lo), Ordering::Less);

        // JSON quoting
        let mut j = String::new();
        push_json_escaped_str(&encode_single_u16(0xD834), &mut j);
        assert_eq!(j, "\"\\ud834\"");

        // Literal U+FDD0 roundtrip
        let lit = escape_raw_str("a\u{FDD0}b").into_owned();
        assert!(!contains_lone_surrogate(&lit));
        assert_eq!(utf16_len(&lit), 3);
        assert_eq!(char_code_at(&lit, 1), Some(0xFDD0));
        assert_eq!(to_utf8_lossy(&lit), "a\u{FDD0}b");
    }
}

//! `RE#` — Linear-time symbolic derivative / lazy-DFA + SIMD RegExp engine for `amage-kodra`.
//!
//! Inspired by *RE#: High Performance Derivative-Based Regex Matching with Intersection,
//! Complement and Lookarounds* (Varatalu et al., 2024) and *Hyperflex SIMD DFA* (2025).
//!
//! Architecture:
//! 1. **Exact ASCII Static Analysis**: extracts `AsciiSet` predicates (including Unicode `\p{...}`
//!    and ES2024 `v`-flag set algebra evaluated on `0..128`), anchoring (`^`/`$`), exact length
//!    bounds `(min_len, max_len)`, sound `first_bytes` (even across lookaheads & captures),
//!    required factors (literals, single bytes, small sets, ordered byte+set pairs), and capture
//!    metadata (`caps_always_none`, `cap0_whole_match`).
//! 2. **x86_64 SIMD Prefilters (SSE2 / SSSE3 `pshufb` nibble-table / AVX2 + SWAR fallback)**:
//!    - `memchr` / `memchr_not` / `memchr2` / `memchr3`
//!    - 2-byte rare-pair SIMD literal scanner (exact & ASCII case-insensitive)
//!    - Arbitrary 128-bit `AsciiSet` 16/32-byte/cycle `pshufb` nibble-table scanner
//!    - Direct zero-DFA kernels for `NeverMatches`, `SingleByte`, `ExactLiteral`, and
//!      `LiteralThenRepeatSet`.
//! 3. **RE# Symbolic Derivative / Minterm-Compressed Lazy DFA**:
//!    - Hash-consed `TermArena` with ACI canonicalization and first-class forward lookaheads
//!      `(?=...)` / `(?!...)` via `AndSuffix(cond, main)` + complement `Not` + intersection `Inter`.
//!    - Exact ECMA-262 zero-width assertions (`^`, `$`, `(?m:^)`, `(?m:$)`, `\b`, `\B`) via
//!      minterm-aligned context bits.
//!    - Strictly sound execution modes:
//!      - `FullAnchored` (`^...$` `!ml`): exact `Matched(0, len)` or `NoMatch` (even with lookaheads)
//!      - `FixedLen(k)` (`min_len == max_len`): exact `Matched(s, s + k)` or `NoMatch` (with lookaheads)
//!      - `SuffixAnchored` (`...$` `!ml`): exact `Matched(s, len)` or `NoMatch` (with lookaheads)
//!      - `ExactEnd` (`!has_lookahead && is_unambiguous_greedy`): exact `Matched(s, end)` or `NoMatch`
//!      - `NoMatchOnly`: proves `NoMatch` in strict `O(n)` even with captures, lazy quantifiers,
//!        and lookaheads (with adaptive hit-rate gate on short strings to prevent redundant work).
//!
//! Ownership contract (v0.6 Wave 6A): owned exclusively by the `resharp` worker.

use std::cell::RefCell;

use rustc_hash::{FxHashMap, FxHashSet};

use crate::regexp::{AsciiMatch, AsciiSet, ClassItem, Node, RegExpFlags, VClassExpr};

/// Result of a bounds-only (`test` / `search` / literal `replace`) query against `ReSharpEngine`.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReSharpBoundsOutcome {
    Matched(usize, usize),
    NoMatch,
    Fallback,
}

/// Result of a full capture (`exec` / `replace`) query against `ReSharpEngine`.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReSharpExecOutcome {
    /// Match found and all captures written into `out`.
    Matched,
    /// Proven non-match (linear DFA / SIMD prefilter rejected input).
    NoMatch,
    /// Engine declined (or match requires NFA capture extraction).
    Fallback,
}

/// Result of a hybrid `RE#` + native JIT capture query.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReSharpHybridOutcome {
    /// Match found and all captures written into output.
    Matched,
    /// Proven non-match across the remaining haystack.
    NoMatch,
    /// Exact leftmost match bounds `(start, end)` found by `RE#` SIMD DFA; caller can invoke
    /// the native x86-64 JIT anchored directly at `start` to populate capture groups.
    MatchedStart { start: usize, end: usize },
    /// Engine declined — run normal search.
    Fallback,
}

// ============================================================================
// Constants & Limits
// ============================================================================

const INLINE_CAPS_MAX: usize = 16;
const MAX_AST_NODES_FOR_DFA: usize = 4096;
const MAX_FINITE_REPEAT_FOR_DFA: usize = 32;
const MAX_DFA_STATES: usize = 2048;
const MAX_FROZEN_STATES: usize = 160;
const MAX_FROZEN_TRANS: usize = 8192;
const MAX_FROZEN_NOMATCH_STATES: usize = 64;
const MAX_FROZEN_NOMATCH_TRANS: usize = 4096;
const MAX_TERMS: usize = 16_384;
const STATE_DEAD: u16 = 0;
const STATE_MATCH_TOP: u16 = 1;
const STATE_UNKNOWN: u16 = u16::MAX;
const STATE_OVERFLOW: u16 = u16::MAX - 1;
const CANDIDATE_STEP_BUDGET: usize = 512;

const CTX_AT_START: u8 = 1 << 0;
const CTX_PREV_NL: u8 = 1 << 1;
const CTX_PREV_WORD: u8 = 1 << 2;
/// Up to 4 distinct single-byte ASCII lookbehind predicates encoded in `PrevCtx` bits `3..=6`.
const MAX_LB_SETS: usize = 4;

const TERM_BOT: TermId = TermId(0);
const TERM_EPS: TermId = TermId(1);
const TERM_TOP: TermId = TermId(2);

type Flags3 = (bool, bool, bool); // (ignore_case, multiline, dot_all)

// ============================================================================
// CPU Feature Detection & SIMD Primitives (SSE2 / SSSE3 / AVX2 + SWAR)
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct CpuFeatures {
    #[cfg(target_arch = "x86_64")]
    ssse3: bool,
    #[cfg(target_arch = "x86_64")]
    avx2: bool,
}

impl CpuFeatures {
    #[inline]
    fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            Self {
                ssse3: std::arch::is_x86_feature_detected!("ssse3"),
                avx2: std::arch::is_x86_feature_detected!("avx2"),
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Self {}
        }
    }
}

#[inline(always)]
fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

#[inline(always)]
fn ascii_set_intersect(a: AsciiSet, b: AsciiSet) -> AsciiSet {
    AsciiSet([a.0[0] & b.0[0], a.0[1] & b.0[1]])
}

#[inline(always)]
fn ascii_set_diff(a: AsciiSet, b: AsciiSet) -> AsciiSet {
    AsciiSet([a.0[0] & !b.0[0], a.0[1] & !b.0[1]])
}

#[inline(always)]
fn ascii_set_complement(a: AsciiSet) -> AsciiSet {
    AsciiSet([!a.0[0], !a.0[1]])
}

#[inline(always)]
fn ascii_set_count(a: AsciiSet) -> u32 {
    a.0[0].count_ones() + a.0[1].count_ones()
}

#[inline(always)]
fn ascii_set_line_term() -> AsciiSet {
    AsciiSet([(1u64 << 10) | (1u64 << 13), 0])
}

#[inline(always)]
fn ascii_set_word() -> AsciiSet {
    let mut s = AsciiSet::EMPTY;
    for b in b'0'..=b'9' {
        s.insert(b);
    }
    for b in b'A'..=b'Z' {
        s.insert(b);
    }
    for b in b'a'..=b'z' {
        s.insert(b);
    }
    s.insert(b'_');
    s
}

/// Build the 16-byte `(lo_lut, hi_lut)` nibble lookup tables for arbitrary `AsciiSet`
/// `pshufb` membership testing: `lo_lut[b & 0x0F] & hi_lut[b >> 4] != 0` iff `b < 128 && set.contains(b)`.
fn build_nibble_luts(set: AsciiSet) -> ([u8; 16], [u8; 16]) {
    let mut lo_lut = [0u8; 16];
    for hi in 0u8..8 {
        let bit = 1u8 << hi;
        for lo in 0u8..16 {
            let b = (hi << 4) | lo;
            if set.contains(b) {
                lo_lut[lo as usize] |= bit;
            }
        }
    }
    let mut hi_lut = [0u8; 16];
    for hi in 0u8..8 {
        hi_lut[hi as usize] = 1u8 << hi;
    }
    (lo_lut, hi_lut)
}

#[derive(Clone, Debug)]
enum SimdAsciiSet {
    Empty,
    All,
    Single(u8),
    NotSingle(u8),
    Two(u8, u8),
    Three(u8, u8, u8),
    /// Contiguous ASCII range `lo..=hi` (e.g. `\d` = `b'0'..=b'9'`, `[a-z]`, `[A-Z]`).
    Range(u8, u8),
    NibbleTable {
        lo_lut: [u8; 16],
        hi_lut: [u8; 16],
        set: AsciiSet,
    },
}

impl SimdAsciiSet {
    fn from_set(set: AsciiSet) -> Self {
        if set.is_empty() {
            return Self::Empty;
        }
        if set.is_all() {
            return Self::All;
        }
        let cnt = ascii_set_count(set);
        if cnt == 1 {
            return Self::Single(set.singleton().unwrap());
        }
        if cnt == 127 {
            let comp = ascii_set_complement(set);
            if let Some(excl) = comp.singleton() {
                return Self::NotSingle(excl);
            }
        }
        if cnt <= 3 {
            let mut vals = [0u8; 3];
            let mut n = 0usize;
            for b in 0u8..128 {
                if set.contains(b) {
                    vals[n] = b;
                    n += 1;
                }
            }
            return match n {
                2 => Self::Two(vals[0], vals[1]),
                3 => Self::Three(vals[0], vals[1], vals[2]),
                _ => unreachable!(),
            };
        }
        // Check contiguous range `[lo..=hi]` (e.g. `0-9`, `a-z`, `A-Z`)
        let lo = if set.0[0] != 0 {
            set.0[0].trailing_zeros() as u8
        } else {
            64 + set.0[1].trailing_zeros() as u8
        };
        let hi = if set.0[1] != 0 {
            127 - set.0[1].leading_zeros() as u8
        } else {
            63 - set.0[0].leading_zeros() as u8
        };
        if (hi - lo) as u32 + 1 == cnt {
            return Self::Range(lo, hi);
        }
        let (lo_lut, hi_lut) = build_nibble_luts(set);
        Self::NibbleTable {
            lo_lut,
            hi_lut,
            set,
        }
    }

    #[inline(always)]
    fn contains(&self, b: u8) -> bool {
        match *self {
            Self::Empty => false,
            Self::All => b < 128,
            Self::Single(x) => b == x,
            Self::NotSingle(x) => b != x && b < 128,
            Self::Two(x, y) => b == x || b == y,
            Self::Three(x, y, z) => b == x || b == y || b == z,
            Self::Range(lo, hi) => b.wrapping_sub(lo) <= (hi - lo),
            Self::NibbleTable { set, .. } => b < 128 && set.contains(b),
        }
    }

    #[inline(always)]
    fn find_first(&self, haystack: &[u8], cpu: CpuFeatures) -> Option<usize> {
        match self {
            Self::Empty => None,
            Self::All => {
                if haystack.is_empty() {
                    None
                } else {
                    Some(0)
                }
            }
            Self::Single(b) => simd_memchr(haystack, *b, cpu),
            Self::NotSingle(b) => simd_memchr_not(haystack, *b, cpu),
            Self::Two(b1, b2) => simd_memchr2(haystack, *b1, *b2, cpu),
            Self::Three(b1, b2, b3) => simd_memchr3(haystack, *b1, *b2, *b3, cpu),
            Self::Range(lo, hi) => simd_range_find(haystack, *lo, *hi, cpu),
            Self::NibbleTable {
                lo_lut,
                hi_lut,
                set,
            } => simd_nibble_find(haystack, lo_lut, hi_lut, *set, cpu),
        }
    }

    /// Find the first index in `haystack` whose byte is NOT in `self` (returns `haystack.len()`
    /// if every byte matches `self`).
    #[inline(always)]
    fn scan_while_matching(&self, haystack: &[u8], cpu: CpuFeatures) -> usize {
        match self {
            Self::Empty => 0,
            Self::All => haystack.len(),
            Self::Single(b) => simd_memchr_not(haystack, *b, cpu).unwrap_or(haystack.len()),
            Self::NotSingle(b) => simd_memchr(haystack, *b, cpu).unwrap_or(haystack.len()),
            Self::Two(b1, b2) => {
                let mut i = 0;
                let len = haystack.len();
                while i < len && (haystack[i] == *b1 || haystack[i] == *b2) {
                    i += 1;
                }
                i
            }
            Self::Three(b1, b2, b3) => {
                let mut i = 0;
                let len = haystack.len();
                while i < len
                    && (haystack[i] == *b1 || haystack[i] == *b2 || haystack[i] == *b3)
                {
                    i += 1;
                }
                i
            }
            Self::Range(lo, hi) => {
                simd_range_find_not(haystack, *lo, *hi, cpu).unwrap_or(haystack.len())
            }
            Self::NibbleTable {
                lo_lut,
                hi_lut,
                set,
            } => simd_nibble_find_not(haystack, lo_lut, hi_lut, *set, cpu)
                .unwrap_or(haystack.len()),
        }
    }
}

#[inline(always)]
fn simd_memchr(haystack: &[u8], needle: u8, cpu: CpuFeatures) -> Option<usize> {
    let len = haystack.len();
    #[cfg(target_arch = "x86_64")]
    {
        if len >= 32 && cpu.avx2 {
            // SAFETY: AVX2 checked via runtime CPU detection.
            return unsafe { memchr_avx2(haystack, needle) };
        }
        if len >= 16 {
            // SAFETY: SSE2 is baseline on all x86_64 targets.
            return unsafe { memchr_sse2(haystack, needle) };
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = cpu;
    memchr_swar(haystack, needle)
}

#[inline(always)]
fn simd_memchr_not(haystack: &[u8], excluded: u8, cpu: CpuFeatures) -> Option<usize> {
    let len = haystack.len();
    #[cfg(target_arch = "x86_64")]
    {
        if len >= 32 && cpu.avx2 {
            // SAFETY: AVX2 checked via runtime CPU detection.
            return unsafe { memchr_not_avx2(haystack, excluded) };
        }
        if len >= 16 {
            // SAFETY: SSE2 is baseline on all x86_64 targets.
            return unsafe { memchr_not_sse2(haystack, excluded) };
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = cpu;
    let mut i = 0;
    while i < len {
        if haystack[i] != excluded {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[inline(always)]
fn simd_memchr2(haystack: &[u8], b1: u8, b2: u8, cpu: CpuFeatures) -> Option<usize> {
    let len = haystack.len();
    #[cfg(target_arch = "x86_64")]
    {
        if len >= 32 && cpu.avx2 {
            // SAFETY: AVX2 checked via runtime CPU detection.
            return unsafe { memchr2_avx2(haystack, b1, b2) };
        }
        if len >= 16 {
            // SAFETY: SSE2 is baseline on all x86_64 targets.
            return unsafe { memchr2_sse2(haystack, b1, b2) };
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = cpu;
    if len >= 8 {
        let m1 = (b1 as u64).wrapping_mul(0x0101_0101_0101_0101u64);
        let m2 = (b2 as u64).wrapping_mul(0x0101_0101_0101_0101u64);
        let ptr = haystack.as_ptr();
        let check_word = |off: usize| -> Option<usize> {
            let w = unsafe { (ptr.add(off) as *const u64).read_unaligned() };
            let x1 = w ^ m1;
            let x2 = w ^ m2;
            let h1 = x1.wrapping_sub(0x0101_0101_0101_0101u64) & !x1;
            let h2 = x2.wrapping_sub(0x0101_0101_0101_0101u64) & !x2;
            let hit = (h1 | h2) & 0x8080_8080_8080_8080u64;
            if hit != 0 {
                return Some(off + (hit.trailing_zeros() >> 3) as usize);
            }
            None
        };
        if let Some(pos) = check_word(0) {
            return Some(pos);
        }
        if len > 8 {
            return check_word(len - 8);
        }
        return None;
    }
    let mut i = 0;
    while i < len {
        let b = haystack[i];
        if b == b1 || b == b2 {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[inline(always)]
fn simd_memchr3(haystack: &[u8], b1: u8, b2: u8, b3: u8, cpu: CpuFeatures) -> Option<usize> {
    let len = haystack.len();
    #[cfg(target_arch = "x86_64")]
    {
        if len >= 32 && cpu.avx2 {
            // SAFETY: AVX2 checked via runtime CPU detection.
            return unsafe { memchr3_avx2(haystack, b1, b2, b3) };
        }
        if len >= 16 {
            // SAFETY: SSE2 is baseline on all x86_64 targets.
            return unsafe { memchr3_sse2(haystack, b1, b2, b3) };
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = cpu;
    if len >= 8 {
        let m1 = (b1 as u64).wrapping_mul(0x0101_0101_0101_0101u64);
        let m2 = (b2 as u64).wrapping_mul(0x0101_0101_0101_0101u64);
        let m3 = (b3 as u64).wrapping_mul(0x0101_0101_0101_0101u64);
        let ptr = haystack.as_ptr();
        let check_word = |off: usize| -> Option<usize> {
            let w = unsafe { (ptr.add(off) as *const u64).read_unaligned() };
            let x1 = w ^ m1;
            let x2 = w ^ m2;
            let x3 = w ^ m3;
            let h1 = x1.wrapping_sub(0x0101_0101_0101_0101u64) & !x1;
            let h2 = x2.wrapping_sub(0x0101_0101_0101_0101u64) & !x2;
            let h3 = x3.wrapping_sub(0x0101_0101_0101_0101u64) & !x3;
            let hit = (h1 | h2 | h3) & 0x8080_8080_8080_8080u64;
            if hit != 0 {
                return Some(off + (hit.trailing_zeros() >> 3) as usize);
            }
            None
        };
        if let Some(pos) = check_word(0) {
            return Some(pos);
        }
        if len > 8 {
            return check_word(len - 8);
        }
        return None;
    }
    let mut i = 0;
    while i < len {
        let b = haystack[i];
        if b == b1 || b == b2 || b == b3 {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[inline(always)]
fn simd_nibble_find(
    haystack: &[u8],
    lo_lut: &[u8; 16],
    hi_lut: &[u8; 16],
    set: AsciiSet,
    cpu: CpuFeatures,
) -> Option<usize> {
    let len = haystack.len();
    #[cfg(target_arch = "x86_64")]
    {
        if len >= 32 && cpu.avx2 {
            // SAFETY: AVX2 checked via runtime CPU detection.
            return unsafe { nibble_find_avx2(haystack, lo_lut, hi_lut) };
        }
        if len >= 16 && cpu.ssse3 {
            // SAFETY: SSSE3 checked via runtime CPU detection.
            return unsafe { nibble_find_ssse3(haystack, lo_lut, hi_lut) };
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (lo_lut, hi_lut, cpu);
    // Fast `<16B` bit-6 SWAR reject when all target bytes sit in `< 64` (e.g. `[<>"'&]`, digits,
    // punctuation) or all sit in `>= 64` (letters): rejects 8..15B letter strings in 2–4 insns!
    #[cfg(target_endian = "little")]
    if len >= 8 {
        #[inline(always)]
        unsafe fn check_low_word(ptr: *const u8, off: usize, s0: u64) -> Option<usize> {
            let w = unsafe { (ptr.add(off) as *const u64).read_unaligned() };
            let mut mask = (!w) & 0x4040_4040_4040_4040u64;
            while mask != 0 {
                let lane = (mask.trailing_zeros() >> 3) as usize;
                let b = unsafe { *ptr.add(off + lane) };
                if b < 64 && ((s0 >> b) & 1) != 0 {
                    return Some(off + lane);
                }
                mask &= mask - 1;
            }
            None
        }
        #[inline(always)]
        unsafe fn check_hi_word(ptr: *const u8, off: usize, s1: u64) -> Option<usize> {
            let w = unsafe { (ptr.add(off) as *const u64).read_unaligned() };
            let mut mask = w & 0x4040_4040_4040_4040u64;
            while mask != 0 {
                let lane = (mask.trailing_zeros() >> 3) as usize;
                let b = unsafe { *ptr.add(off + lane) };
                if b >= 64 && b < 128 && ((s1 >> (b & 63)) & 1) != 0 {
                    return Some(off + lane);
                }
                mask &= mask - 1;
            }
            None
        }
        let s0 = set.0[0];
        let s1 = set.0[1];
        let ptr = haystack.as_ptr();
        if s1 == 0 {
            if let Some(pos) = unsafe { check_low_word(ptr, 0, s0) } {
                return Some(pos);
            }
            if len > 8 {
                if let Some(pos) = unsafe { check_low_word(ptr, len - 8, s0) } {
                    return Some(pos);
                }
            }
            return None;
        }
        if s0 == 0 {
            if let Some(pos) = unsafe { check_hi_word(ptr, 0, s1) } {
                return Some(pos);
            }
            if len > 8 {
                if let Some(pos) = unsafe { check_hi_word(ptr, len - 8, s1) } {
                    return Some(pos);
                }
            }
            return None;
        }
    }
    let mut i = 0;
    while i < len {
        let b = haystack[i];
        if b < 128 && set.contains(b) {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[inline(always)]
fn simd_nibble_find_not(
    haystack: &[u8],
    lo_lut: &[u8; 16],
    hi_lut: &[u8; 16],
    set: AsciiSet,
    cpu: CpuFeatures,
) -> Option<usize> {
    let len = haystack.len();
    #[cfg(target_arch = "x86_64")]
    {
        if len >= 32 && cpu.avx2 {
            // SAFETY: AVX2 checked via runtime CPU detection.
            return unsafe { nibble_find_not_avx2(haystack, lo_lut, hi_lut) };
        }
        if len >= 16 && cpu.ssse3 {
            // SAFETY: SSSE3 checked via runtime CPU detection.
            return unsafe { nibble_find_not_ssse3(haystack, lo_lut, hi_lut) };
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (lo_lut, hi_lut, cpu);
    let mut i = 0;
    while i < len {
        let b = haystack[i];
        if b >= 128 || !set.contains(b) {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[inline(always)]
fn memchr_swar(haystack: &[u8], needle: u8) -> Option<usize> {
    let len = haystack.len();
    let ptr = haystack.as_ptr();
    let mut i = 0usize;
    if len >= 8 {
        let pat = (needle as u64).wrapping_mul(0x0101_0101_0101_0101);
        while i + 8 <= len {
            // SAFETY: `i + 8 <= len`.
            let word = unsafe { (ptr.add(i) as *const u64).read_unaligned() };
            let x = word ^ pat;
            let hit = x.wrapping_sub(0x0101_0101_0101_0101) & !x & 0x8080_8080_8080_8080;
            if hit != 0 {
                return Some(i + (hit.trailing_zeros() >> 3) as usize);
            }
            i += 8;
        }
        if i < len {
            // Overlapping 8-byte SWAR tail: bytes `< i` already verified `!= needle`.
            let tail_start = len - 8;
            let word = unsafe { (ptr.add(tail_start) as *const u64).read_unaligned() };
            let x = word ^ pat;
            let hit = x.wrapping_sub(0x0101_0101_0101_0101) & !x & 0x8080_8080_8080_8080;
            if hit != 0 {
                return Some(tail_start + (hit.trailing_zeros() >> 3) as usize);
            }
            return None;
        }
        return None;
    }
    while i < len {
        if haystack[i] == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn memchr_sse2(haystack: &[u8], needle: u8) -> Option<usize> {
    use std::arch::x86_64::*;
    let len = haystack.len();
    let ptr = haystack.as_ptr();
    let v_needle = _mm_set1_epi8(needle as i8);
    let mut i = 0usize;
    while i + 16 <= len {
        let chunk = unsafe { _mm_loadu_si128(ptr.add(i) as *const __m128i) };
        let mask = _mm_movemask_epi8(_mm_cmpeq_epi8(chunk, v_needle)) as u32;
        if mask != 0 {
            return Some(i + mask.trailing_zeros() as usize);
        }
        i += 16;
    }
    if i < len {
        let start = len - 16;
        let chunk = unsafe { _mm_loadu_si128(ptr.add(start) as *const __m128i) };
        let mask = _mm_movemask_epi8(_mm_cmpeq_epi8(chunk, v_needle)) as u32;
        if mask != 0 {
            return Some(start + mask.trailing_zeros() as usize);
        }
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn memchr_avx2(haystack: &[u8], needle: u8) -> Option<usize> {
    use std::arch::x86_64::*;
    let len = haystack.len();
    let ptr = haystack.as_ptr();
    let v_needle = _mm256_set1_epi8(needle as i8);
    let mut i = 0usize;
    while i + 32 <= len {
        let chunk = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
        let mask = _mm256_movemask_epi8(_mm256_cmpeq_epi8(chunk, v_needle)) as u32;
        if mask != 0 {
            return Some(i + mask.trailing_zeros() as usize);
        }
        i += 32;
    }
    if i < len {
        let start = len - 32;
        let chunk = unsafe { _mm256_loadu_si256(ptr.add(start) as *const __m256i) };
        let mask = _mm256_movemask_epi8(_mm256_cmpeq_epi8(chunk, v_needle)) as u32;
        if mask != 0 {
            return Some(start + mask.trailing_zeros() as usize);
        }
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn memchr_not_sse2(haystack: &[u8], excluded: u8) -> Option<usize> {
    use std::arch::x86_64::*;
    let len = haystack.len();
    let ptr = haystack.as_ptr();
    let v_ex = _mm_set1_epi8(excluded as i8);
    let mut i = 0usize;
    while i + 16 <= len {
        let chunk = unsafe { _mm_loadu_si128(ptr.add(i) as *const __m128i) };
        let mask = (!_mm_movemask_epi8(_mm_cmpeq_epi8(chunk, v_ex)) as u32) & 0xFFFF;
        if mask != 0 {
            return Some(i + mask.trailing_zeros() as usize);
        }
        i += 16;
    }
    if i < len {
        let start = len - 16;
        let chunk = unsafe { _mm_loadu_si128(ptr.add(start) as *const __m128i) };
        let mask = (!_mm_movemask_epi8(_mm_cmpeq_epi8(chunk, v_ex)) as u32) & 0xFFFF;
        if mask != 0 {
            return Some(start + mask.trailing_zeros() as usize);
        }
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn memchr_not_avx2(haystack: &[u8], excluded: u8) -> Option<usize> {
    use std::arch::x86_64::*;
    let len = haystack.len();
    let ptr = haystack.as_ptr();
    let v_ex = _mm256_set1_epi8(excluded as i8);
    let mut i = 0usize;
    while i + 32 <= len {
        let chunk = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
        let mask = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(chunk, v_ex)) as u32);
        if mask != 0 {
            return Some(i + mask.trailing_zeros() as usize);
        }
        i += 32;
    }
    if i < len {
        let start = len - 32;
        let chunk = unsafe { _mm256_loadu_si256(ptr.add(start) as *const __m256i) };
        let mask = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(chunk, v_ex)) as u32);
        if mask != 0 {
            return Some(start + mask.trailing_zeros() as usize);
        }
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn memchr2_sse2(haystack: &[u8], b1: u8, b2: u8) -> Option<usize> {
    use std::arch::x86_64::*;
    let len = haystack.len();
    let ptr = haystack.as_ptr();
    let v1 = _mm_set1_epi8(b1 as i8);
    let v2 = _mm_set1_epi8(b2 as i8);
    let mut i = 0usize;
    while i + 16 <= len {
        let chunk = unsafe { _mm_loadu_si128(ptr.add(i) as *const __m128i) };
        let hit = _mm_or_si128(_mm_cmpeq_epi8(chunk, v1), _mm_cmpeq_epi8(chunk, v2));
        let mask = _mm_movemask_epi8(hit) as u32;
        if mask != 0 {
            return Some(i + mask.trailing_zeros() as usize);
        }
        i += 16;
    }
    if i < len {
        let start = len - 16;
        let chunk = unsafe { _mm_loadu_si128(ptr.add(start) as *const __m128i) };
        let hit = _mm_or_si128(_mm_cmpeq_epi8(chunk, v1), _mm_cmpeq_epi8(chunk, v2));
        let mask = _mm_movemask_epi8(hit) as u32;
        if mask != 0 {
            return Some(start + mask.trailing_zeros() as usize);
        }
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn memchr2_avx2(haystack: &[u8], b1: u8, b2: u8) -> Option<usize> {
    use std::arch::x86_64::*;
    let len = haystack.len();
    let ptr = haystack.as_ptr();
    let v1 = _mm256_set1_epi8(b1 as i8);
    let v2 = _mm256_set1_epi8(b2 as i8);
    let mut i = 0usize;
    while i + 32 <= len {
        let chunk = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
        let hit = _mm256_or_si256(_mm256_cmpeq_epi8(chunk, v1), _mm256_cmpeq_epi8(chunk, v2));
        let mask = _mm256_movemask_epi8(hit) as u32;
        if mask != 0 {
            return Some(i + mask.trailing_zeros() as usize);
        }
        i += 32;
    }
    if i < len {
        let start = len - 32;
        let chunk = unsafe { _mm256_loadu_si256(ptr.add(start) as *const __m256i) };
        let hit = _mm256_or_si256(_mm256_cmpeq_epi8(chunk, v1), _mm256_cmpeq_epi8(chunk, v2));
        let mask = _mm256_movemask_epi8(hit) as u32;
        if mask != 0 {
            return Some(start + mask.trailing_zeros() as usize);
        }
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn memchr3_sse2(haystack: &[u8], b1: u8, b2: u8, b3: u8) -> Option<usize> {
    use std::arch::x86_64::*;
    let len = haystack.len();
    let ptr = haystack.as_ptr();
    let v1 = _mm_set1_epi8(b1 as i8);
    let v2 = _mm_set1_epi8(b2 as i8);
    let v3 = _mm_set1_epi8(b3 as i8);
    let mut i = 0usize;
    while i + 16 <= len {
        let chunk = unsafe { _mm_loadu_si128(ptr.add(i) as *const __m128i) };
        let hit = _mm_or_si128(
            _mm_or_si128(_mm_cmpeq_epi8(chunk, v1), _mm_cmpeq_epi8(chunk, v2)),
            _mm_cmpeq_epi8(chunk, v3),
        );
        let mask = _mm_movemask_epi8(hit) as u32;
        if mask != 0 {
            return Some(i + mask.trailing_zeros() as usize);
        }
        i += 16;
    }
    if i < len {
        let start = len - 16;
        let chunk = unsafe { _mm_loadu_si128(ptr.add(start) as *const __m128i) };
        let hit = _mm_or_si128(
            _mm_or_si128(_mm_cmpeq_epi8(chunk, v1), _mm_cmpeq_epi8(chunk, v2)),
            _mm_cmpeq_epi8(chunk, v3),
        );
        let mask = _mm_movemask_epi8(hit) as u32;
        if mask != 0 {
            return Some(start + mask.trailing_zeros() as usize);
        }
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn memchr3_avx2(haystack: &[u8], b1: u8, b2: u8, b3: u8) -> Option<usize> {
    use std::arch::x86_64::*;
    let len = haystack.len();
    let ptr = haystack.as_ptr();
    let v1 = _mm256_set1_epi8(b1 as i8);
    let v2 = _mm256_set1_epi8(b2 as i8);
    let v3 = _mm256_set1_epi8(b3 as i8);
    let mut i = 0usize;
    while i + 32 <= len {
        let chunk = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
        let hit = _mm256_or_si256(
            _mm256_or_si256(_mm256_cmpeq_epi8(chunk, v1), _mm256_cmpeq_epi8(chunk, v2)),
            _mm256_cmpeq_epi8(chunk, v3),
        );
        let mask = _mm256_movemask_epi8(hit) as u32;
        if mask != 0 {
            return Some(i + mask.trailing_zeros() as usize);
        }
        i += 32;
    }
    if i < len {
        let start = len - 32;
        let chunk = unsafe { _mm256_loadu_si256(ptr.add(start) as *const __m256i) };
        let hit = _mm256_or_si256(
            _mm256_or_si256(_mm256_cmpeq_epi8(chunk, v1), _mm256_cmpeq_epi8(chunk, v2)),
            _mm256_cmpeq_epi8(chunk, v3),
        );
        let mask = _mm256_movemask_epi8(hit) as u32;
        if mask != 0 {
            return Some(start + mask.trailing_zeros() as usize);
        }
    }
    None
}

/// 16-byte/cycle SSSE3 `pshufb` nibble-table scanner for any arbitrary `AsciiSet`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn nibble_find_ssse3(
    haystack: &[u8],
    lo_lut: &[u8; 16],
    hi_lut: &[u8; 16],
) -> Option<usize> {
    use std::arch::x86_64::*;
    let len = haystack.len();
    let ptr = haystack.as_ptr();
    let v_lo = unsafe { _mm_loadu_si128(lo_lut.as_ptr() as *const __m128i) };
    let v_hi = unsafe { _mm_loadu_si128(hi_lut.as_ptr() as *const __m128i) };
    let mask_0f = _mm_set1_epi8(0x0F);
    let zero = _mm_setzero_si128();
    let mut i = 0usize;
    while i + 16 <= len {
        let chunk = unsafe { _mm_loadu_si128(ptr.add(i) as *const __m128i) };
        let lo = _mm_and_si128(chunk, mask_0f);
        let hi = _mm_and_si128(_mm_srli_epi16(chunk, 4), mask_0f);
        let hit = _mm_and_si128(_mm_shuffle_epi8(v_lo, lo), _mm_shuffle_epi8(v_hi, hi));
        let mask = (!_mm_movemask_epi8(_mm_cmpeq_epi8(hit, zero)) as u32) & 0xFFFF;
        if mask != 0 {
            return Some(i + mask.trailing_zeros() as usize);
        }
        i += 16;
    }
    if i < len {
        let start = len - 16;
        let chunk = unsafe { _mm_loadu_si128(ptr.add(start) as *const __m128i) };
        let lo = _mm_and_si128(chunk, mask_0f);
        let hi = _mm_and_si128(_mm_srli_epi16(chunk, 4), mask_0f);
        let hit = _mm_and_si128(_mm_shuffle_epi8(v_lo, lo), _mm_shuffle_epi8(v_hi, hi));
        let mask = (!_mm_movemask_epi8(_mm_cmpeq_epi8(hit, zero)) as u32) & 0xFFFF;
        if mask != 0 {
            return Some(start + mask.trailing_zeros() as usize);
        }
    }
    None
}

/// 32-byte/cycle AVX2 `vpshufb` nibble-table scanner for any arbitrary `AsciiSet`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn nibble_find_avx2(
    haystack: &[u8],
    lo_lut: &[u8; 16],
    hi_lut: &[u8; 16],
) -> Option<usize> {
    use std::arch::x86_64::*;
    let len = haystack.len();
    let ptr = haystack.as_ptr();
    let v_lo128 = unsafe { _mm_loadu_si128(lo_lut.as_ptr() as *const __m128i) };
    let v_hi128 = unsafe { _mm_loadu_si128(hi_lut.as_ptr() as *const __m128i) };
    let v_lo = _mm256_broadcastsi128_si256(v_lo128);
    let v_hi = _mm256_broadcastsi128_si256(v_hi128);
    let mask_0f = _mm256_set1_epi8(0x0F);
    let zero = _mm256_setzero_si256();
    let mut i = 0usize;
    while i + 32 <= len {
        let chunk = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
        let lo = _mm256_and_si256(chunk, mask_0f);
        let hi = _mm256_and_si256(_mm256_srli_epi16(chunk, 4), mask_0f);
        let hit = _mm256_and_si256(_mm256_shuffle_epi8(v_lo, lo), _mm256_shuffle_epi8(v_hi, hi));
        let mask = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(hit, zero)) as u32);
        if mask != 0 {
            return Some(i + mask.trailing_zeros() as usize);
        }
        i += 32;
    }
    if i < len {
        let start = len - 32;
        let chunk = unsafe { _mm256_loadu_si256(ptr.add(start) as *const __m256i) };
        let lo = _mm256_and_si256(chunk, mask_0f);
        let hi = _mm256_and_si256(_mm256_srli_epi16(chunk, 4), mask_0f);
        let hit = _mm256_and_si256(_mm256_shuffle_epi8(v_lo, lo), _mm256_shuffle_epi8(v_hi, hi));
        let mask = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(hit, zero)) as u32);
        if mask != 0 {
            return Some(start + mask.trailing_zeros() as usize);
        }
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn nibble_find_not_ssse3(
    haystack: &[u8],
    lo_lut: &[u8; 16],
    hi_lut: &[u8; 16],
) -> Option<usize> {
    use std::arch::x86_64::*;
    let len = haystack.len();
    let ptr = haystack.as_ptr();
    let v_lo = unsafe { _mm_loadu_si128(lo_lut.as_ptr() as *const __m128i) };
    let v_hi = unsafe { _mm_loadu_si128(hi_lut.as_ptr() as *const __m128i) };
    let mask_0f = _mm_set1_epi8(0x0F);
    let zero = _mm_setzero_si128();
    let mut i = 0usize;
    while i + 16 <= len {
        let chunk = unsafe { _mm_loadu_si128(ptr.add(i) as *const __m128i) };
        let lo = _mm_and_si128(chunk, mask_0f);
        let hi = _mm_and_si128(_mm_srli_epi16(chunk, 4), mask_0f);
        let hit = _mm_and_si128(_mm_shuffle_epi8(v_lo, lo), _mm_shuffle_epi8(v_hi, hi));
        let mask = _mm_movemask_epi8(_mm_cmpeq_epi8(hit, zero)) as u32;
        if mask != 0 {
            return Some(i + mask.trailing_zeros() as usize);
        }
        i += 16;
    }
    if i < len {
        let start = len - 16;
        let chunk = unsafe { _mm_loadu_si128(ptr.add(start) as *const __m128i) };
        let lo = _mm_and_si128(chunk, mask_0f);
        let hi = _mm_and_si128(_mm_srli_epi16(chunk, 4), mask_0f);
        let hit = _mm_and_si128(_mm_shuffle_epi8(v_lo, lo), _mm_shuffle_epi8(v_hi, hi));
        let mask = _mm_movemask_epi8(_mm_cmpeq_epi8(hit, zero)) as u32;
        if mask != 0 {
            return Some(start + mask.trailing_zeros() as usize);
        }
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn nibble_find_not_avx2(
    haystack: &[u8],
    lo_lut: &[u8; 16],
    hi_lut: &[u8; 16],
) -> Option<usize> {
    use std::arch::x86_64::*;
    let len = haystack.len();
    let ptr = haystack.as_ptr();
    let v_lo128 = unsafe { _mm_loadu_si128(lo_lut.as_ptr() as *const __m128i) };
    let v_hi128 = unsafe { _mm_loadu_si128(hi_lut.as_ptr() as *const __m128i) };
    let v_lo = _mm256_broadcastsi128_si256(v_lo128);
    let v_hi = _mm256_broadcastsi128_si256(v_hi128);
    let mask_0f = _mm256_set1_epi8(0x0F);
    let zero = _mm256_setzero_si256();
    let mut i = 0usize;
    while i + 32 <= len {
        let chunk = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
        let lo = _mm256_and_si256(chunk, mask_0f);
        let hi = _mm256_and_si256(_mm256_srli_epi16(chunk, 4), mask_0f);
        let hit = _mm256_and_si256(_mm256_shuffle_epi8(v_lo, lo), _mm256_shuffle_epi8(v_hi, hi));
        let mask = _mm256_movemask_epi8(_mm256_cmpeq_epi8(hit, zero)) as u32;
        if mask != 0 {
            return Some(i + mask.trailing_zeros() as usize);
        }
        i += 32;
    }
    if i < len {
        let start = len - 32;
        let chunk = unsafe { _mm256_loadu_si256(ptr.add(start) as *const __m256i) };
        let lo = _mm256_and_si256(chunk, mask_0f);
        let hi = _mm256_and_si256(_mm256_srli_epi16(chunk, 4), mask_0f);
        let hit = _mm256_and_si256(_mm256_shuffle_epi8(v_lo, lo), _mm256_shuffle_epi8(v_hi, hi));
        let mask = _mm256_movemask_epi8(_mm256_cmpeq_epi8(hit, zero)) as u32;
        if mask != 0 {
            return Some(start + mask.trailing_zeros() as usize);
        }
    }
    None
}

// ---------- SIMD Contiguous ASCII Range Scanner (`lo..=hi`) ----------

#[inline(always)]
fn simd_range_find(haystack: &[u8], lo: u8, hi: u8, cpu: CpuFeatures) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    {
        if haystack.len() >= 32 && cpu.avx2 {
            // SAFETY: AVX2 checked via runtime CPU detection; `len >= 32`.
            return unsafe { range_find_avx2(haystack, lo, hi) };
        }
        if haystack.len() >= 16 {
            // SAFETY: SSE2 is baseline on x86_64; `len >= 16`.
            return unsafe { range_find_sse2(haystack, lo, hi) };
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = cpu;
    let span = hi - lo;
    let mut i = 0;
    let len = haystack.len();
    while i < len {
        if haystack[i].wrapping_sub(lo) <= span {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[inline(always)]
fn simd_range_find_not(haystack: &[u8], lo: u8, hi: u8, cpu: CpuFeatures) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    {
        if haystack.len() >= 32 && cpu.avx2 {
            // SAFETY: AVX2 checked via runtime CPU detection; `len >= 32`.
            return unsafe { range_find_not_avx2(haystack, lo, hi) };
        }
        if haystack.len() >= 16 {
            // SAFETY: SSE2 is baseline on x86_64; `len >= 16`.
            return unsafe { range_find_not_sse2(haystack, lo, hi) };
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = cpu;
    let span = hi - lo;
    let mut i = 0;
    let len = haystack.len();
    while i < len {
        if haystack[i].wrapping_sub(lo) > span {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn range_find_sse2(haystack: &[u8], lo: u8, hi: u8) -> Option<usize> {
    use std::arch::x86_64::*;
    let len = haystack.len();
    let ptr = haystack.as_ptr();
    let bias = _mm_set1_epi8(lo.wrapping_add(0x80) as i8);
    let limit = _mm_set1_epi8((hi - lo).wrapping_add(0x80) as i8);
    let mut i = 0usize;
    while i + 16 <= len {
        let v = unsafe { _mm_loadu_si128(ptr.add(i) as *const __m128i) };
        let shifted = _mm_sub_epi8(v, bias);
        let out_mask = _mm_movemask_epi8(_mm_cmpgt_epi8(shifted, limit)) as u32;
        let in_mask = (!out_mask) & 0xFFFF;
        if in_mask != 0 {
            return Some(i + in_mask.trailing_zeros() as usize);
        }
        i += 16;
    }
    if i < len {
        let start = len - 16;
        let v = unsafe { _mm_loadu_si128(ptr.add(start) as *const __m128i) };
        let shifted = _mm_sub_epi8(v, bias);
        let out_mask = _mm_movemask_epi8(_mm_cmpgt_epi8(shifted, limit)) as u32;
        let in_mask = (!out_mask) & 0xFFFF;
        if in_mask != 0 {
            return Some(start + in_mask.trailing_zeros() as usize);
        }
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn range_find_avx2(haystack: &[u8], lo: u8, hi: u8) -> Option<usize> {
    use std::arch::x86_64::*;
    let len = haystack.len();
    let ptr = haystack.as_ptr();
    let bias = _mm256_set1_epi8(lo.wrapping_add(0x80) as i8);
    let limit = _mm256_set1_epi8((hi - lo).wrapping_add(0x80) as i8);
    let mut i = 0usize;
    while i + 32 <= len {
        let v = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
        let shifted = _mm256_sub_epi8(v, bias);
        let out_mask = _mm256_movemask_epi8(_mm256_cmpgt_epi8(shifted, limit)) as u32;
        let in_mask = !out_mask;
        if in_mask != 0 {
            return Some(i + in_mask.trailing_zeros() as usize);
        }
        i += 32;
    }
    if i < len {
        let start = len - 32;
        let v = unsafe { _mm256_loadu_si256(ptr.add(start) as *const __m256i) };
        let shifted = _mm256_sub_epi8(v, bias);
        let out_mask = _mm256_movemask_epi8(_mm256_cmpgt_epi8(shifted, limit)) as u32;
        let in_mask = !out_mask;
        if in_mask != 0 {
            return Some(start + in_mask.trailing_zeros() as usize);
        }
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn range_find_not_sse2(haystack: &[u8], lo: u8, hi: u8) -> Option<usize> {
    use std::arch::x86_64::*;
    let len = haystack.len();
    let ptr = haystack.as_ptr();
    let bias = _mm_set1_epi8(lo.wrapping_add(0x80) as i8);
    let limit = _mm_set1_epi8((hi - lo).wrapping_add(0x80) as i8);
    let mut i = 0usize;
    while i + 16 <= len {
        let v = unsafe { _mm_loadu_si128(ptr.add(i) as *const __m128i) };
        let shifted = _mm_sub_epi8(v, bias);
        let out_mask = _mm_movemask_epi8(_mm_cmpgt_epi8(shifted, limit)) as u32;
        if out_mask != 0 {
            return Some(i + out_mask.trailing_zeros() as usize);
        }
        i += 16;
    }
    if i < len {
        let start = len - 16;
        let v = unsafe { _mm_loadu_si128(ptr.add(start) as *const __m128i) };
        let shifted = _mm_sub_epi8(v, bias);
        let out_mask = _mm_movemask_epi8(_mm_cmpgt_epi8(shifted, limit)) as u32;
        if out_mask != 0 {
            return Some(start + out_mask.trailing_zeros() as usize);
        }
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn range_find_not_avx2(haystack: &[u8], lo: u8, hi: u8) -> Option<usize> {
    use std::arch::x86_64::*;
    let len = haystack.len();
    let ptr = haystack.as_ptr();
    let bias = _mm256_set1_epi8(lo.wrapping_add(0x80) as i8);
    let limit = _mm256_set1_epi8((hi - lo).wrapping_add(0x80) as i8);
    let mut i = 0usize;
    while i + 32 <= len {
        let v = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
        let shifted = _mm256_sub_epi8(v, bias);
        let out_mask = _mm256_movemask_epi8(_mm256_cmpgt_epi8(shifted, limit)) as u32;
        if out_mask != 0 {
            return Some(i + out_mask.trailing_zeros() as usize);
        }
        i += 32;
    }
    if i < len {
        let start = len - 32;
        let v = unsafe { _mm256_loadu_si256(ptr.add(start) as *const __m256i) };
        let shifted = _mm256_sub_epi8(v, bias);
        let out_mask = _mm256_movemask_epi8(_mm256_cmpgt_epi8(shifted, limit)) as u32;
        if out_mask != 0 {
            return Some(start + out_mask.trailing_zeros() as usize);
        }
    }
    None
}

// ---------- SIMD Literal Scanner (Exact & ASCII Case-Insensitive) ----------

#[derive(Clone, Debug)]
struct SimdLiteral {
    /// Stored lowercase when `ic == true`, raw bytes otherwise.
    bytes: Box<[u8]>,
    ic: bool,
    rare1_idx: usize,
    rare1: u8,
    rare1_exact: bool,
    rare2_idx: usize,
    rare2: u8,
}

fn byte_rarity(b: u8) -> u8 {
    match b {
        b' ' | b'e' | b't' | b'a' | b'o' | b'i' | b'n' | b's' | b'r' => 1,
        b'h' | b'l' | b'd' | b'c' | b'u' | b'm' | b'0' | b'1' | b'2' => 2,
        b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' => 3,
        b'-' | b'/' | b'.' | b',' | b'\n' => 4,
        _ => 6,
    }
}

impl SimdLiteral {
    fn new(raw: Vec<u8>, ic: bool) -> Self {
        debug_assert!(!raw.is_empty());
        let bytes: Vec<u8> = if ic {
            raw.into_iter().map(|b| b.to_ascii_lowercase()).collect()
        } else {
            raw
        };
        let has_alpha = ic && bytes.iter().any(|b| b.is_ascii_alphabetic());
        let ic = has_alpha;
        let len = bytes.len();
        let mut r1 = 0usize;
        let mut r1_score = 0u8;
        for (i, &b) in bytes.iter().enumerate() {
            let exact = !ic || !b.is_ascii_alphabetic();
            let s = byte_rarity(b) + if exact { 4 } else { 0 };
            if s > r1_score {
                r1_score = s;
                r1 = i;
            }
        }
        let mut r2 = if r1 == 0 { len.saturating_sub(1) } else { 0 };
        let mut r2_score = 0u8;
        for (i, &b) in bytes.iter().enumerate() {
            if i == r1 {
                continue;
            }
            let exact = !ic || !b.is_ascii_alphabetic();
            let s = byte_rarity(b) + if exact { 4 } else { 0 };
            if s > r2_score {
                r2_score = s;
                r2 = i;
            }
        }
        let rare1 = bytes[r1];
        let rare1_exact = !ic || !rare1.is_ascii_alphabetic();
        let rare2 = bytes[r2];
        Self {
            bytes: bytes.into_boxed_slice(),
            ic,
            rare1_idx: r1,
            rare1,
            rare1_exact,
            rare2_idx: r2,
            rare2,
        }
    }

    #[inline(always)]
    fn len(&self) -> usize {
        self.bytes.len()
    }

    #[inline(always)]
    fn matches_at(&self, haystack: &[u8], pos: usize) -> bool {
        let n = self.bytes.len();
        if pos + n > haystack.len() {
            return false;
        }
        let slice = &haystack[pos..pos + n];
        if !self.ic {
            slice == &*self.bytes
        } else {
            for i in 0..n {
                if slice[i].to_ascii_lowercase() != self.bytes[i] {
                    return false;
                }
            }
            true
        }
    }

    #[inline(always)]
    fn find_first(&self, haystack: &[u8], cpu: CpuFeatures) -> Option<usize> {
        let n = self.bytes.len();
        let hlen = haystack.len();
        if n > hlen {
            return None;
        }
        if n == 1 {
            return if self.rare1_exact {
                simd_memchr(haystack, self.rare1, cpu)
            } else {
                simd_memchr2(haystack, self.rare1, self.rare1.to_ascii_uppercase(), cpu)
            };
        }
        // SIMD 2-byte simultaneous rare-pair scan when exact and haystack is large enough
        #[cfg(target_arch = "x86_64")]
        if !self.ic && hlen >= n + 15 {
            if hlen >= n + 31 && cpu.avx2 {
                // SAFETY: AVX2 checked via runtime CPU detection; `hlen >= n + 31`.
                return unsafe { self.find_pair_avx2(haystack) };
            }
            // SAFETY: SSE2 is baseline on x86_64; `hlen >= n + 15`.
            return unsafe { self.find_pair_sse2(haystack) };
        }
        // Ultra-fast short-string 2-byte exact literal scan (e.g. `/ \|/` in marked tables, `&#`).
        if n == 2 && !self.ic {
            let b0 = self.bytes[0];
            let b1 = self.bytes[1];
            let last = hlen - 1;
            if last >= 8 {
                let mut pos = 0usize;
                while pos < last {
                    let rel = memchr_swar(&haystack[pos..last], b0)?;
                    let hit = pos + rel;
                    if unsafe { *haystack.get_unchecked(hit + 1) } == b1 {
                        return Some(hit);
                    }
                    pos = hit + 1;
                }
                return None;
            }
            let ptr = haystack.as_ptr();
            let mut i = 0usize;
            while i < last {
                // SAFETY: `i + 1 < hlen`.
                unsafe {
                    if *ptr.add(i) == b0 && *ptr.add(i + 1) == b1 {
                        return Some(i);
                    }
                }
                i += 1;
            }
            return None;
        }
        let max_start = hlen - n;
        let mut pos = 0usize;
        while pos <= max_start {
            let search_slice = &haystack[pos + self.rare1_idx..=max_start + self.rare1_idx];
            let rel = if self.rare1_exact {
                simd_memchr(search_slice, self.rare1, cpu)?
            } else {
                simd_memchr2(
                    search_slice,
                    self.rare1,
                    self.rare1.to_ascii_uppercase(),
                    cpu,
                )?
            };
            let cand = pos + rel;
            if self.matches_at(haystack, cand) {
                return Some(cand);
            }
            pos = cand + 1;
        }
        None
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    unsafe fn find_pair_sse2(&self, haystack: &[u8]) -> Option<usize> {
        use std::arch::x86_64::*;
        let n = self.bytes.len();
        let hlen = haystack.len();
        let max_start = hlen - n;
        let ptr = haystack.as_ptr();
        let o1 = self.rare1_idx;
        let o2 = self.rare2_idx;
        // SAFETY: SSE2 is guaranteed on every x86_64 CPU, and `find_first` ensures `hlen >= n + 15`.
        unsafe {
            let v1 = _mm_set1_epi8(self.rare1 as i8);
            let v2 = _mm_set1_epi8(self.rare2 as i8);
            let mut pos = 0usize;
            while pos + 16 <= max_start + 1 {
                let c1 = _mm_loadu_si128(ptr.add(pos + o1) as *const __m128i);
                let c2 = _mm_loadu_si128(ptr.add(pos + o2) as *const __m128i);
                let eq = _mm_and_si128(_mm_cmpeq_epi8(c1, v1), _mm_cmpeq_epi8(c2, v2));
                let mut mask = _mm_movemask_epi8(eq) as u32;
                while mask != 0 {
                    let bit = mask.trailing_zeros() as usize;
                    let cand = pos + bit;
                    if n == 2 || self.matches_at(haystack, cand) {
                        return Some(cand);
                    }
                    mask &= mask - 1;
                }
                pos += 16;
            }
            if pos <= max_start {
                let start = max_start + 1 - 16;
                let c1 = _mm_loadu_si128(ptr.add(start + o1) as *const __m128i);
                let c2 = _mm_loadu_si128(ptr.add(start + o2) as *const __m128i);
                let eq = _mm_and_si128(_mm_cmpeq_epi8(c1, v1), _mm_cmpeq_epi8(c2, v2));
                let mut mask = (_mm_movemask_epi8(eq) as u32) & (!0u32 << (pos - start));
                while mask != 0 {
                    let bit = mask.trailing_zeros() as usize;
                    let cand = start + bit;
                    if n == 2 || self.matches_at(haystack, cand) {
                        return Some(cand);
                    }
                    mask &= mask - 1;
                }
            }
        }
        None
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn find_pair_avx2(&self, haystack: &[u8]) -> Option<usize> {
        use std::arch::x86_64::*;
        let n = self.bytes.len();
        let hlen = haystack.len();
        let max_start = hlen - n;
        let ptr = haystack.as_ptr();
        let v1 = _mm256_set1_epi8(self.rare1 as i8);
        let v2 = _mm256_set1_epi8(self.rare2 as i8);
        let o1 = self.rare1_idx;
        let o2 = self.rare2_idx;
        let mut pos = 0usize;
        while pos + 32 <= max_start + 1 {
            let c1 = unsafe { _mm256_loadu_si256(ptr.add(pos + o1) as *const __m256i) };
            let c2 = unsafe { _mm256_loadu_si256(ptr.add(pos + o2) as *const __m256i) };
            let eq = _mm256_and_si256(_mm256_cmpeq_epi8(c1, v1), _mm256_cmpeq_epi8(c2, v2));
            let mut mask = _mm256_movemask_epi8(eq) as u32;
            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                let cand = pos + bit;
                if n == 2 || self.matches_at(haystack, cand) {
                    return Some(cand);
                }
                mask &= mask - 1;
            }
            pos += 32;
        }
        if pos <= max_start {
            let start = max_start + 1 - 32;
            let c1 = unsafe { _mm256_loadu_si256(ptr.add(start + o1) as *const __m256i) };
            let c2 = unsafe { _mm256_loadu_si256(ptr.add(start + o2) as *const __m256i) };
            let eq = _mm256_and_si256(_mm256_cmpeq_epi8(c1, v1), _mm256_cmpeq_epi8(c2, v2));
            let mut mask = (_mm256_movemask_epi8(eq) as u32) & (!0u32 << (pos - start));
            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                let cand = start + bit;
                if n == 2 || self.matches_at(haystack, cand) {
                    return Some(cand);
                }
                mask &= mask - 1;
            }
        }
        None
    }
}

// ============================================================================
// Exact ASCII Evaluation & Static AST Analysis
// ============================================================================

/// Evaluate a `v`-mode `VClassExpr` strictly on ASCII `0..128`.
/// Returns `None` if any leaf involves properties of strings or multi-codepoint/empty `\q{...}`.
fn eval_vclass_ascii(expr: &VClassExpr, ic: bool) -> Option<AsciiSet> {
    match expr {
        VClassExpr::Char(cp) => Some(AsciiSet::from_char(*cp, ic, true)),
        VClassExpr::Range(lo, hi) => {
            Some(AsciiSet::from_class_item(ClassItem::Range(*lo, *hi), ic, true, true))
        }
        VClassExpr::Digit(pos) => {
            Some(AsciiSet::from_class_item(ClassItem::Digit(*pos), ic, true, true))
        }
        VClassExpr::Word(pos) => {
            Some(AsciiSet::from_class_item(ClassItem::Word(*pos), ic, true, true))
        }
        VClassExpr::Space(pos) => {
            Some(AsciiSet::from_class_item(ClassItem::Space(*pos), ic, true, true))
        }
        VClassExpr::UnicodeProp(prop, pos) => Some(AsciiSet::from_class_item(
            ClassItem::UnicodeProp(*prop, *pos),
            ic,
            true,
            true,
        )),
        VClassExpr::UnicodeStringProp(_) => None,
        VClassExpr::StringDisjunction(strs) => {
            let mut acc = AsciiSet::EMPTY;
            for item in strs {
                if item.len() != 1 {
                    return None;
                }
                acc = acc.union(AsciiSet::from_char(item[0], ic, true));
            }
            Some(acc)
        }
        VClassExpr::Union(items) => {
            let mut acc = AsciiSet::EMPTY;
            for it in items {
                acc = acc.union(eval_vclass_ascii(it, ic)?);
            }
            Some(acc)
        }
        VClassExpr::Intersection(items) => {
            let first = items.first()?;
            let mut acc = eval_vclass_ascii(first, ic)?;
            for it in &items[1..] {
                acc = ascii_set_intersect(acc, eval_vclass_ascii(it, ic)?);
            }
            Some(acc)
        }
        VClassExpr::Subtraction(items) => {
            let first = items.first()?;
            let mut acc = eval_vclass_ascii(first, ic)?;
            for it in &items[1..] {
                acc = ascii_set_diff(acc, eval_vclass_ascii(it, ic)?);
            }
            Some(acc)
        }
        VClassExpr::Complement(inner) => {
            let s = eval_vclass_ascii(inner, ic)?;
            Some(ascii_set_complement(s))
        }
    }
}

/// If `node` consumes strictly one ASCII byte matching `AsciiSet` (with NO captures, NO anchors,
/// and folding simple single-byte lookaheads like `(?!A)B -> B \ A` and `(?=A)B -> B ∩ A`),
/// returns that `AsciiSet`.
fn single_byte_set(node: &Node, flags: Flags3, uni: bool, v_mode: bool) -> Option<AsciiSet> {
    let (ic, ml, dot_all) = flags;
    match node {
        Node::Char(c) => Some(AsciiSet::from_char(*c, ic, uni)),
        Node::Dot => Some(AsciiSet::from_dot(dot_all)),
        Node::CharClass(cc) => Some(AsciiSet::from_char_class(cc, ic, uni, v_mode)),
        Node::BuiltinClass(it) => Some(AsciiSet::from_class_item(*it, ic, uni, v_mode)),
        Node::VClass(expr) => eval_vclass_ascii(expr, ic),
        Node::Group { index: None, body } => single_byte_set(body, flags, uni, v_mode),
        Node::ModifierGroup {
            set_ic,
            set_ml,
            set_dot_all,
            body,
        } => single_byte_set(
            body,
            (
                set_ic.unwrap_or(ic),
                set_ml.unwrap_or(ml),
                set_dot_all.unwrap_or(dot_all),
            ),
            uni,
            v_mode,
        ),
        Node::Seq(xs) if xs.len() >= 2 => {
            // Fold leading single-byte lookaheads `(?!A)(?!B)...S` / `(?=A)...S`!
            let last = xs.last()?;
            let mut base = single_byte_set(last, flags, uni, v_mode)?;
            for prefix in &xs[..xs.len() - 1] {
                match prefix {
                    Node::Lookaround {
                        positive,
                        lookbehind: false,
                        body,
                    } => {
                        let la_set = single_byte_set(body, flags, uni, v_mode)?;
                        if *positive {
                            base = ascii_set_intersect(base, la_set);
                        } else {
                            base = ascii_set_diff(base, la_set);
                        }
                    }
                    Node::Empty => {}
                    _ => return None,
                }
            }
            Some(base)
        }
        Node::Alt(xs) if !xs.is_empty() => {
            let mut acc = AsciiSet::EMPTY;
            for x in xs {
                acc = acc.union(single_byte_set(x, flags, uni, v_mode)?);
            }
            Some(acc)
        }
        _ => None,
    }
}

/// Strictly single-byte ASCII set extractor for lookbehind bodies (`(?<=X)` / `(?<!X)`):
/// excludes captures, backrefs, nested lookarounds, anchors, and variable repeats.
fn single_byte_lookbehind_set(
    node: &Node,
    flags: Flags3,
    uni: bool,
    v_mode: bool,
) -> Option<AsciiSet> {
    let (ic, ml, dot_all) = flags;
    match node {
        Node::Char(c) => Some(AsciiSet::from_char(*c, ic, uni)),
        Node::Dot => Some(AsciiSet::from_dot(dot_all)),
        Node::CharClass(cc) => Some(AsciiSet::from_char_class(cc, ic, uni, v_mode)),
        Node::BuiltinClass(it) => Some(AsciiSet::from_class_item(*it, ic, uni, v_mode)),
        Node::VClass(expr) => eval_vclass_ascii(expr, ic),
        Node::Group { index: None, body } => single_byte_lookbehind_set(body, flags, uni, v_mode),
        Node::ModifierGroup {
            set_ic,
            set_ml,
            set_dot_all,
            body,
        } => single_byte_lookbehind_set(
            body,
            (
                set_ic.unwrap_or(ic),
                set_ml.unwrap_or(ml),
                set_dot_all.unwrap_or(dot_all),
            ),
            uni,
            v_mode,
        ),
        Node::Seq(xs) => {
            let mut found: Option<AsciiSet> = None;
            for x in xs {
                if matches!(x, Node::Empty) {
                    continue;
                }
                if found.is_some() {
                    return None;
                }
                found = Some(single_byte_lookbehind_set(x, flags, uni, v_mode)?);
            }
            found
        }
        Node::Alt(xs) if !xs.is_empty() => {
            let mut acc = AsciiSet::EMPTY;
            for x in xs {
                acc = acc.union(single_byte_lookbehind_set(x, flags, uni, v_mode)?);
            }
            Some(acc)
        }
        _ => None,
    }
}

/// Sound static summary of an AST node on ASCII input `0..128`.
#[derive(Clone, Copy, Debug)]
struct NodeSummary {
    unsat: bool,
    can_match_empty: bool,
    /// True iff whenever this node matches the empty string, it MUST be at EOF (`$` `!ml`).
    /// When `can_match_empty && empty_only_at_eof`, any match at `pos < len` MUST consume a byte
    /// from `first_bytes` (e.g. `/^(?:[ \t]*(?:\n|$))+/` or `/^[ \t]*$/`).
    empty_only_at_eof: bool,
    min_len: usize,
    max_len: Option<usize>,
    anchored_start: bool,
    anchored_end: bool,
    /// Sound over-approximation of the first consumed byte (valid for all non-empty matches,
    /// and for all matches when `!can_match_empty`).
    first_bytes: AsciiSet,
    has_backref: bool,
    has_lookbehind: bool,
    has_complex_lookbehind: bool,
    has_lookahead: bool,
    has_v_strings: bool,
}

impl NodeSummary {
    const EMPTY: Self = Self {
        unsat: false,
        can_match_empty: true,
        empty_only_at_eof: false,
        min_len: 0,
        max_len: Some(0),
        anchored_start: false,
        anchored_end: false,
        first_bytes: AsciiSet::EMPTY,
        has_backref: false,
        has_lookbehind: false,
        has_complex_lookbehind: false,
        has_lookahead: false,
        has_v_strings: false,
    };

    const UNSAT: Self = Self {
        unsat: true,
        can_match_empty: false,
        empty_only_at_eof: false,
        min_len: usize::MAX,
        max_len: Some(0),
        anchored_start: false,
        anchored_end: false,
        first_bytes: AsciiSet::EMPTY,
        has_backref: false,
        has_lookbehind: false,
        has_complex_lookbehind: false,
        has_lookahead: false,
        has_v_strings: false,
    };

    fn single_byte(set: AsciiSet) -> Self {
        if set.is_empty() {
            return Self::UNSAT;
        }
        Self {
            unsat: false,
            can_match_empty: false,
            empty_only_at_eof: false,
            min_len: 1,
            max_len: Some(1),
            anchored_start: false,
            anchored_end: false,
            first_bytes: set,
            has_backref: false,
            has_lookbehind: false,
            has_complex_lookbehind: false,
            has_lookahead: false,
            has_v_strings: false,
        }
    }
}

fn summarize_ast(node: &Node, flags: Flags3, uni: bool, v_mode: bool) -> NodeSummary {
    let (ic, ml, dot_all) = flags;
    match node {
        Node::Empty => NodeSummary::EMPTY,
        Node::Char(c) => NodeSummary::single_byte(AsciiSet::from_char(*c, ic, uni)),
        Node::Dot => NodeSummary::single_byte(AsciiSet::from_dot(dot_all)),
        Node::CharClass(cc) => {
            NodeSummary::single_byte(AsciiSet::from_char_class(cc, ic, uni, v_mode))
        }
        Node::BuiltinClass(it) => {
            NodeSummary::single_byte(AsciiSet::from_class_item(*it, ic, uni, v_mode))
        }
        Node::VClass(expr) => match eval_vclass_ascii(expr, ic) {
            Some(s) => NodeSummary::single_byte(s),
            None => NodeSummary {
                unsat: false,
                can_match_empty: true,
                empty_only_at_eof: false,
                min_len: 0,
                max_len: None,
                anchored_start: false,
                anchored_end: false,
                first_bytes: AsciiSet::ALL,
                has_backref: false,
                has_lookbehind: false,
                has_complex_lookbehind: false,
                has_lookahead: false,
                has_v_strings: true,
            },
        },
        Node::AnchorStart => NodeSummary {
            anchored_start: !ml,
            ..NodeSummary::EMPTY
        },
        Node::AnchorEnd => NodeSummary {
            anchored_end: !ml,
            empty_only_at_eof: !ml,
            ..NodeSummary::EMPTY
        },
        Node::WordBoundary(_) => NodeSummary::EMPTY,
        Node::Group { body, .. } => summarize_ast(body, flags, uni, v_mode),
        Node::ModifierGroup {
            set_ic,
            set_ml,
            set_dot_all,
            body,
        } => summarize_ast(
            body,
            (
                set_ic.unwrap_or(ic),
                set_ml.unwrap_or(ml),
                set_dot_all.unwrap_or(dot_all),
            ),
            uni,
            v_mode,
        ),
        Node::Backref(_) | Node::MultiBackref(_) | Node::DecimalEscape(_, _) | Node::NamedBackref(_) => {
            NodeSummary {
                unsat: false,
                can_match_empty: true,
                empty_only_at_eof: false,
                min_len: 0,
                max_len: None,
                anchored_start: false,
                anchored_end: false,
                first_bytes: AsciiSet::ALL,
                has_backref: true,
                has_lookbehind: false,
                has_complex_lookbehind: false,
                has_lookahead: false,
                has_v_strings: false,
            }
        }
        Node::Lookaround {
            positive,
            lookbehind,
            body,
        } => {
            if *lookbehind {
                if let Some(lb_set) = single_byte_lookbehind_set(body, flags, uni, v_mode) {
                    if *positive && lb_set.is_empty() {
                        return NodeSummary {
                            has_lookbehind: true,
                            ..NodeSummary::UNSAT
                        };
                    }
                    return NodeSummary {
                        has_lookbehind: true,
                        has_complex_lookbehind: false,
                        ..NodeSummary::EMPTY
                    };
                }
                let bs = summarize_ast(body, flags, uni, v_mode);
                return NodeSummary {
                    has_lookbehind: true,
                    has_complex_lookbehind: true,
                    has_backref: bs.has_backref,
                    has_lookahead: bs.has_lookahead,
                    has_v_strings: bs.has_v_strings,
                    ..NodeSummary::EMPTY
                };
            }
            let bs = summarize_ast(body, flags, uni, v_mode);
            if *positive && bs.unsat {
                // Positive lookahead whose body is unsatisfiable on ASCII can NEVER succeed!
                return NodeSummary {
                    has_lookahead: true,
                    has_lookbehind: bs.has_lookbehind,
                    has_complex_lookbehind: bs.has_complex_lookbehind,
                    ..NodeSummary::UNSAT
                };
            }
            NodeSummary {
                anchored_start: *positive && bs.anchored_start,
                has_backref: bs.has_backref,
                has_lookbehind: bs.has_lookbehind,
                has_complex_lookbehind: bs.has_complex_lookbehind,
                has_lookahead: true,
                has_v_strings: bs.has_v_strings,
                ..NodeSummary::EMPTY
            }
        }
        Node::Seq(xs) => {
            let mut acc = NodeSummary::EMPTY;
            // Track any leading lookahead constraints while `acc` has consumed 0 bytes.
            let mut lead_pos_filter = AsciiSet::ALL;
            let mut lead_neg_single = AsciiSet::EMPTY;
            let mut saw_consumer = false;
            let mut any_eof_on_empty = false;

            for x in xs {
                let s = summarize_ast(x, flags, uni, v_mode);
                acc.has_backref |= s.has_backref;
                acc.has_lookbehind |= s.has_lookbehind;
                acc.has_complex_lookbehind |= s.has_complex_lookbehind;
                acc.has_lookahead |= s.has_lookahead;
                acc.has_v_strings |= s.has_v_strings;
                if s.unsat {
                    acc.unsat = true;
                    acc.can_match_empty = false;
                    acc.empty_only_at_eof = false;
                    acc.min_len = usize::MAX;
                    acc.first_bytes = AsciiSet::EMPTY;
                    return acc;
                }
                if !saw_consumer {
                    if let Node::Lookaround {
                        positive,
                        lookbehind: false,
                        body,
                    } = x
                    {
                        if *positive {
                            let bs = summarize_ast(body, flags, uni, v_mode);
                            if !bs.can_match_empty {
                                lead_pos_filter = ascii_set_intersect(lead_pos_filter, bs.first_bytes);
                            }
                        } else if let Some(neg_set) = single_byte_set(body, flags, uni, v_mode) {
                            lead_neg_single = lead_neg_single.union(neg_set);
                        }
                    }
                    if s.anchored_start {
                        acc.anchored_start = true;
                    }
                }
                if acc.can_match_empty {
                    let filtered =
                        ascii_set_diff(ascii_set_intersect(s.first_bytes, lead_pos_filter), lead_neg_single);
                    acc.first_bytes = acc.first_bytes.union(filtered);
                    if s.can_match_empty && s.empty_only_at_eof {
                        any_eof_on_empty = true;
                    }
                }
                if !s.can_match_empty {
                    saw_consumer = true;
                    acc.can_match_empty = false;
                }
                acc.min_len = acc.min_len.saturating_add(s.min_len);
                acc.max_len = match (acc.max_len, s.max_len) {
                    (Some(a), Some(b)) => a.checked_add(b),
                    _ => None,
                };
                if s.anchored_end {
                    acc.anchored_end = true;
                } else if !s.can_match_empty {
                    acc.anchored_end = false;
                }
            }
            acc.empty_only_at_eof = acc.can_match_empty && any_eof_on_empty;
            if !acc.can_match_empty && acc.first_bytes.is_empty() {
                acc.unsat = true;
            }
            acc
        }
        Node::Alt(xs) => {
            if xs.is_empty() {
                return NodeSummary::EMPTY;
            }
            let mut any_sat = false;
            let mut can_match_empty = false;
            let mut all_empty_at_eof = true;
            let mut min_len = usize::MAX;
            let mut max_len: Option<usize> = Some(0);
            let mut anchored_start = true;
            let mut anchored_end = true;
            let mut first_bytes = AsciiSet::EMPTY;
            let mut has_backref = false;
            let mut has_lookbehind = false;
            let mut has_complex_lookbehind = false;
            let mut has_lookahead = false;
            let mut has_v_strings = false;

            for x in xs {
                let s = summarize_ast(x, flags, uni, v_mode);
                has_backref |= s.has_backref;
                has_lookbehind |= s.has_lookbehind;
                has_complex_lookbehind |= s.has_complex_lookbehind;
                has_lookahead |= s.has_lookahead;
                has_v_strings |= s.has_v_strings;
                if s.unsat {
                    continue;
                }
                any_sat = true;
                if s.can_match_empty {
                    can_match_empty = true;
                    all_empty_at_eof &= s.empty_only_at_eof;
                }
                min_len = min_len.min(s.min_len);
                max_len = match (max_len, s.max_len) {
                    (Some(a), Some(b)) => Some(a.max(b)),
                    _ => None,
                };
                anchored_start &= s.anchored_start;
                anchored_end &= s.anchored_end;
                first_bytes = first_bytes.union(s.first_bytes);
            }
            if !any_sat {
                return NodeSummary {
                    has_backref,
                    has_lookbehind,
                    has_complex_lookbehind,
                    has_lookahead,
                    has_v_strings,
                    ..NodeSummary::UNSAT
                };
            }
            NodeSummary {
                unsat: false,
                can_match_empty,
                empty_only_at_eof: can_match_empty && all_empty_at_eof,
                min_len,
                max_len,
                anchored_start,
                anchored_end,
                first_bytes,
                has_backref,
                has_lookbehind,
                has_complex_lookbehind,
                has_lookahead,
                has_v_strings,
            }
        }
        Node::Repeat {
            body, min, max, ..
        } => {
            if *max == Some(0) {
                return NodeSummary::EMPTY;
            }
            let bs = summarize_ast(body, flags, uni, v_mode);
            if bs.unsat {
                return if *min == 0 {
                    NodeSummary {
                        has_backref: bs.has_backref,
                        has_lookbehind: bs.has_lookbehind,
                        has_complex_lookbehind: bs.has_complex_lookbehind,
                        has_lookahead: bs.has_lookahead,
                        has_v_strings: bs.has_v_strings,
                        ..NodeSummary::EMPTY
                    }
                } else {
                    bs
                };
            }
            let min_len = min.saturating_mul(bs.min_len);
            let max_len = match (*max, bs.max_len) {
                (Some(m), Some(bl)) => m.checked_mul(bl),
                (_, Some(0)) => Some(0),
                _ => None,
            };
            let can_empty = *min == 0 || bs.can_match_empty;
            let empty_eof = *min >= 1 && bs.can_match_empty && bs.empty_only_at_eof;
            NodeSummary {
                unsat: false,
                can_match_empty: can_empty,
                empty_only_at_eof: empty_eof,
                min_len,
                max_len,
                anchored_start: *min >= 1 && bs.anchored_start,
                anchored_end: *min >= 1 && bs.anchored_end,
                first_bytes: bs.first_bytes,
                has_backref: bs.has_backref,
                has_lookbehind: bs.has_lookbehind,
                has_complex_lookbehind: bs.has_complex_lookbehind,
                has_lookahead: bs.has_lookahead,
                has_v_strings: bs.has_v_strings,
            }
        }
    }
}

/// Extract a concrete leading ASCII literal prefix from `node` (even if captures or lookaheads
/// follow!). Stops at any non-literal construct or mixed-case change.
fn extract_leading_literal(node: &Node, flags: Flags3, out: &mut Vec<u8>, out_ic: &mut Option<bool>) {
    let (ic, ml, dot_all) = flags;
    match node {
        Node::Empty => {}
        Node::Char(c) if *c < 128 => {
            let b = *c as u8;
            if b.is_ascii_alphabetic() {
                if let Some(prev_ic) = *out_ic {
                    if prev_ic != ic {
                        return;
                    }
                } else {
                    *out_ic = Some(ic);
                }
            }
            out.push(b);
        }
        Node::Group { body, .. } => extract_leading_literal(body, flags, out, out_ic),
        Node::ModifierGroup {
            set_ic,
            set_ml,
            set_dot_all,
            body,
        } => {
            let nf = (
                set_ic.unwrap_or(ic),
                set_ml.unwrap_or(ml),
                set_dot_all.unwrap_or(dot_all),
            );
            extract_leading_literal(body, nf, out, out_ic);
        }
        Node::Seq(xs) => {
            for x in xs {
                let before = out.len();
                match x {
                    Node::Char(c) if *c < 128 => {
                        extract_leading_literal(x, flags, out, out_ic);
                        if out.len() == before {
                            break;
                        }
                    }
                    Node::Group { body, .. } => {
                        let full = is_pure_ascii_literal(body, flags);
                        extract_leading_literal(body, flags, out, out_ic);
                        if !full {
                            break;
                        }
                    }
                    Node::Empty => {}
                    _ => break,
                }
            }
        }
        _ => {}
    }
}

fn is_pure_ascii_literal(node: &Node, flags: Flags3) -> bool {
    match node {
        Node::Empty => true,
        Node::Char(c) => *c < 128,
        Node::Group { body, .. } => is_pure_ascii_literal(body, flags),
        Node::Seq(xs) => xs.iter().all(|x| is_pure_ascii_literal(x, flags)),
        Node::ModifierGroup {
            set_ic,
            set_ml,
            set_dot_all,
            body,
        } => is_pure_ascii_literal(
            body,
            (
                set_ic.unwrap_or(flags.0),
                set_ml.unwrap_or(flags.1),
                set_dot_all.unwrap_or(flags.2),
            ),
        ),
        _ => false,
    }
}

/// Extract a sound required substring / byte / small set / ordered pair that MUST appear
/// in `bytes[start_pos..]` for ANY match to succeed.
#[derive(Clone, Debug)]
enum RequiredFactor {
    None,
    Byte { b: u8, min_off: usize },
    Set { set: SimdAsciiSet, min_off: usize },
    Literal { lit: SimdLiteral, min_off: usize },
    /// `first` MUST occur at some `pos >= start_pos + min_off`, AND `second_set` MUST occur
    /// strictly after `pos` (e.g. `\n` followed by `[=-]` in setext heading patterns!).
    TwoOrdered {
        first: u8,
        min_off: usize,
        second_set: SimdAsciiSet,
    },
    /// Required adjacent line-prefix sequence on the main spine:
    /// `anchor_byte` (`\n`), followed by `0..=max_opt` occurrences of `opt_byte` (`' '`),
    /// followed immediately by a byte in `next_set` (and when `run_to_eol` is true, that byte
    /// repeated `1+` times + `[ \t]*` + `(\n|$)` — e.g. setext heading underlines / table headers!).
    /// When `first_only` is true (anchored start & prefix never consumes `anchor_byte`), ONLY the
    /// very first `anchor_byte` from `start_pos` can match!
    LinePrefix {
        anchor_byte: u8,
        min_off: usize,
        first_only: bool,
        opt_byte: u8,
        max_opt: u8,
        next_set: AsciiSet,
        run_to_eol: bool,
    },
}

#[derive(Clone, Debug)]
struct ReqItem {
    min_off: usize,
    /// True iff this item lies on the main sequential spine (NOT inside a lookahead), so
    /// `spine_pos_a < spine_pos_b` guarantees the match of `a` ends strictly before `b` starts.
    on_spine: bool,
    kind: ReqItemKind,
}

#[derive(Clone, Debug)]
enum ReqItemKind {
    Literal(Vec<u8>, bool),
    Set(AsciiSet),
}

fn collect_required_items(
    node: &Node,
    flags: Flags3,
    uni: bool,
    v_mode: bool,
    base_off: usize,
    on_spine: bool,
    out: &mut Vec<ReqItem>,
) {
    let (ic, ml, dot_all) = flags;
    match node {
        Node::Char(c) => {
            let s = AsciiSet::from_char(*c, ic, uni);
            if !s.is_empty() {
                out.push(ReqItem {
                    min_off: base_off,
                    on_spine,
                    kind: ReqItemKind::Set(s),
                });
            }
        }
        Node::CharClass(cc) => {
            let s = AsciiSet::from_char_class(cc, ic, uni, v_mode);
            if !s.is_empty() && ascii_set_count(s) <= 8 {
                out.push(ReqItem {
                    min_off: base_off,
                    on_spine,
                    kind: ReqItemKind::Set(s),
                });
            }
        }
        Node::BuiltinClass(it) => {
            let s = AsciiSet::from_class_item(*it, ic, uni, v_mode);
            if !s.is_empty() && ascii_set_count(s) <= 8 {
                out.push(ReqItem {
                    min_off: base_off,
                    on_spine,
                    kind: ReqItemKind::Set(s),
                });
            }
        }
        Node::VClass(expr) => {
            if let Some(s) = eval_vclass_ascii(expr, ic) {
                if !s.is_empty() && ascii_set_count(s) <= 8 {
                    out.push(ReqItem {
                        min_off: base_off,
                        on_spine,
                        kind: ReqItemKind::Set(s),
                    });
                }
            }
        }
        Node::Group { body, .. } => {
            collect_required_items(body, flags, uni, v_mode, base_off, on_spine, out)
        }
        Node::ModifierGroup {
            set_ic,
            set_ml,
            set_dot_all,
            body,
        } => collect_required_items(
            body,
            (
                set_ic.unwrap_or(ic),
                set_ml.unwrap_or(ml),
                set_dot_all.unwrap_or(dot_all),
            ),
            uni,
            v_mode,
            base_off,
            on_spine,
            out,
        ),
        Node::Repeat {
            body, min, max, ..
        } => {
            if *min >= 1 && *max != Some(0) {
                // Only `min == 1 && max == Some(1)` stays sequentially ordered as a single element;
                // repeated items (`min >= 1` with `max != Some(1)`) still guarantee occurrence,
                // and their first occurrence precedes everything after the Repeat in `Seq`.
                collect_required_items(body, flags, uni, v_mode, base_off, on_spine, out);
            }
        }
        Node::Lookaround {
            positive: true,
            lookbehind: false,
            body,
        } => {
            collect_required_items(body, flags, uni, v_mode, base_off, false, out);
        }
        Node::Seq(xs) => {
            let mut off = base_off;
            let mut i = 0usize;
            while i < xs.len() {
                // Coalesce consecutive ASCII chars into a literal factor
                if matches!(xs[i], Node::Char(c) if c < 128) {
                    let start_off = off;
                    let mut lit = Vec::new();
                    while i < xs.len() {
                        if let Node::Char(c) = xs[i] {
                            if c < 128 {
                                lit.push(c as u8);
                                off = off.saturating_add(1);
                                i += 1;
                                continue;
                            }
                        }
                        break;
                    }
                    if lit.len() >= 2 {
                        out.push(ReqItem {
                            min_off: start_off,
                            on_spine,
                            kind: ReqItemKind::Literal(lit, ic),
                        });
                    } else if let Some(&b) = lit.first() {
                        out.push(ReqItem {
                            min_off: start_off,
                            on_spine,
                            kind: ReqItemKind::Set(AsciiSet::from_char(b as u32, ic, uni)),
                        });
                    }
                    continue;
                }
                collect_required_items(&xs[i], flags, uni, v_mode, off, on_spine, out);
                let s = summarize_ast(&xs[i], flags, uni, v_mode);
                off = off.saturating_add(s.min_len);
                i += 1;
            }
        }
        Node::Alt(xs) if !xs.is_empty() && xs.len() <= 16 => {
            // If EVERY satisfiable branch has a small required set, their union is required!
            let mut union_set = AsciiSet::EMPTY;
            let mut any = false;
            for branch in xs {
                let s = summarize_ast(branch, flags, uni, v_mode);
                if s.unsat {
                    continue;
                }
                any = true;
                if s.can_match_empty {
                    return;
                }
                let mut sub = Vec::new();
                collect_required_items(branch, flags, uni, v_mode, base_off, false, &mut sub);
                // Pick smallest single-byte / small-set required item from this branch
                let best = sub
                    .iter()
                    .filter_map(|it| match &it.kind {
                        ReqItemKind::Set(st) => Some(*st),
                        ReqItemKind::Literal(bs, lic) => {
                            // Pick rarest byte of literal as a required set
                            let mut best_s = AsciiSet::ALL;
                            for &b in bs {
                                let cs = AsciiSet::from_char(b as u32, *lic, uni);
                                if ascii_set_count(cs) < ascii_set_count(best_s) {
                                    best_s = cs;
                                }
                            }
                            Some(best_s)
                        }
                    })
                    .min_by_key(|st| ascii_set_count(*st));
                if let Some(st) = best {
                    union_set = union_set.union(st);
                    if ascii_set_count(union_set) > 8 {
                        return;
                    }
                } else {
                    return;
                }
            }
            if any && !union_set.is_empty() && ascii_set_count(union_set) <= 8 {
                out.push(ReqItem {
                    min_off: base_off,
                    on_spine,
                    kind: ReqItemKind::Set(union_set),
                });
            }
        }
        _ => {}
    }
}

fn node_never_matches_byte(
    node: &Node,
    byte: u8,
    flags: Flags3,
    uni: bool,
    v_mode: bool,
) -> bool {
    let (ic, ml, dot_all) = flags;
    match node {
        Node::Empty | Node::AnchorStart | Node::AnchorEnd | Node::WordBoundary(_) => true,
        Node::Lookaround { .. } => true, // zero-width, consumes 0 bytes
        Node::Char(c) => !AsciiSet::from_char(*c, ic, uni).contains(byte),
        Node::Dot => !AsciiSet::from_dot(dot_all).contains(byte),
        Node::CharClass(cc) => !AsciiSet::from_char_class(cc, ic, uni, v_mode).contains(byte),
        Node::BuiltinClass(it) => !AsciiSet::from_class_item(*it, ic, uni, v_mode).contains(byte),
        Node::VClass(expr) => eval_vclass_ascii(expr, ic).is_some_and(|s| !s.contains(byte)),
        Node::Group { body, .. } => node_never_matches_byte(body, byte, flags, uni, v_mode),
        Node::ModifierGroup {
            set_ic,
            set_ml,
            set_dot_all,
            body,
        } => node_never_matches_byte(
            body,
            byte,
            (
                set_ic.unwrap_or(ic),
                set_ml.unwrap_or(ml),
                set_dot_all.unwrap_or(dot_all),
            ),
            uni,
            v_mode,
        ),
        Node::Seq(xs) | Node::Alt(xs) => xs
            .iter()
            .all(|x| node_never_matches_byte(x, byte, flags, uni, v_mode)),
        Node::Repeat { body, .. } => node_never_matches_byte(body, byte, flags, uni, v_mode),
        _ => false,
    }
}

/// Checks if `node` is strictly `(b1+ | b2+)` (or single `b1+`) matching 1+ repetitions of a
/// single ASCII byte (e.g. `(=+|-+)` in Markdown setext headings).
fn is_homogenous_byte_run_alt(node: &Node, flags: Flags3, uni: bool) -> Option<AsciiSet> {
    let (ic, ml, dot_all) = flags;
    match node {
        Node::Group { body, .. } => is_homogenous_byte_run_alt(body, flags, uni),
        Node::ModifierGroup {
            set_ic,
            set_ml,
            set_dot_all,
            body,
        } => is_homogenous_byte_run_alt(
            body,
            (
                set_ic.unwrap_or(ic),
                set_ml.unwrap_or(ml),
                set_dot_all.unwrap_or(dot_all),
            ),
            uni,
        ),
        Node::Repeat { body, min, .. } if *min >= 1 => {
            if let Node::Char(c) = **body {
                let s = AsciiSet::from_char(c, ic, uni);
                if s.singleton().is_some() {
                    return Some(s);
                }
            }
            None
        }
        Node::Alt(xs) if !xs.is_empty() && xs.len() <= 4 => {
            let mut acc = AsciiSet::EMPTY;
            for x in xs {
                acc = acc.union(is_homogenous_byte_run_alt(x, flags, uni)?);
            }
            Some(acc)
        }
        _ => None,
    }
}

/// Checks if `tail` is strictly `[ \t]*` (optional) followed by `(?:\n+|$)` or `(?:\n|$)` (`!ml`).
fn is_hws_then_nl_or_eof(tail: &[Node], flags: Flags3, uni: bool, v_mode: bool) -> bool {
    let (_ic, ml, _dot_all) = flags;
    if ml || tail.is_empty() {
        return false;
    }
    let mut idx = 0usize;
    if idx + 1 < tail.len() {
        if let Node::Repeat { body, min: 0, .. } = &tail[idx] {
            if let Some(s) = single_byte_set(body, flags, uni, v_mode) {
                let hws = AsciiSet([(1u64 << b' ') | (1u64 << b'\t'), 0]);
                if ascii_set_diff(s, hws).is_empty() {
                    idx += 1;
                }
            }
        }
    }
    if idx + 1 != tail.len() {
        return false;
    }
    let last = match &tail[idx] {
        Node::Group { body, .. } => body.as_ref(),
        other => other,
    };
    if let Node::Alt(xs) = last {
        if xs.len() == 2 {
            let other = if matches!(xs[1], Node::AnchorEnd) {
                &xs[0]
            } else if matches!(xs[0], Node::AnchorEnd) {
                &xs[1]
            } else {
                return false;
            };
            if matches!(other, Node::Char(10)) {
                return true;
            }
            if let Node::Repeat { body, min, .. } = other {
                if *min >= 1 && matches!(**body, Node::Char(10)) {
                    return true;
                }
            }
        }
    }
    false
}

/// Extract a sound `RequiredFactor::LinePrefix` from a top-level `Seq` on the main spine.
fn try_extract_line_prefix(
    ast: &Node,
    flags: Flags3,
    uni: bool,
    v_mode: bool,
    anchored_start: bool,
) -> Option<RequiredFactor> {
    let mut cur = ast;
    let mut eff_flags = flags;
    loop {
        match cur {
            Node::Group { body, .. } => cur = body,
            Node::ModifierGroup {
                set_ic,
                set_ml,
                set_dot_all,
                body,
            } => {
                eff_flags = (
                    set_ic.unwrap_or(eff_flags.0),
                    set_ml.unwrap_or(eff_flags.1),
                    set_dot_all.unwrap_or(eff_flags.2),
                );
                cur = body;
            }
            _ => break,
        }
    }
    let Node::Seq(xs) = cur else {
        return None;
    };
    let mut min_off = 0usize;
    let mut before_no_nl = anchored_start;
    for i in 0..xs.len() {
        if matches!(xs[i], Node::Char(10)) && i + 1 < xs.len() {
            let mut j = i + 1;
            let mut opt_byte = b' ';
            let mut max_opt = 0u8;
            if let Node::Repeat {
                body,
                min: 0,
                max: Some(mx),
                ..
            } = &xs[j]
            {
                if *mx <= 16 {
                    if let Some(s) = single_byte_set(body, eff_flags, uni, v_mode) {
                        if let Some(b) = s.singleton() {
                            if b != b'\n' {
                                opt_byte = b;
                                max_opt = *mx as u8;
                                j += 1;
                            }
                        }
                    }
                }
            }
            if j < xs.len() {
                let s = summarize_ast(&xs[j], eff_flags, uni, v_mode);
                let cnt = ascii_set_count(s.first_bytes);
                if !s.unsat
                    && !s.can_match_empty
                    && cnt >= 1
                    && cnt <= 4
                    && !s.first_bytes.contains(b'\n')
                {
                    let run_to_eol = is_homogenous_byte_run_alt(&xs[j], eff_flags, uni)
                        .is_some_and(|hs| hs == s.first_bytes)
                        && is_hws_then_nl_or_eof(&xs[j + 1..], eff_flags, uni, v_mode);
                    return Some(RequiredFactor::LinePrefix {
                        anchor_byte: b'\n',
                        min_off,
                        first_only: before_no_nl,
                        opt_byte,
                        max_opt,
                        next_set: s.first_bytes,
                        run_to_eol,
                    });
                }
            }
        }
        let s = summarize_ast(&xs[i], eff_flags, uni, v_mode);
        min_off = min_off.saturating_add(s.min_len);
        if before_no_nl {
            before_no_nl = node_never_matches_byte(&xs[i], b'\n', eff_flags, uni, v_mode);
        }
    }
    None
}

fn build_required_factor(
    ast: &Node,
    flags: Flags3,
    uni: bool,
    v_mode: bool,
    anchored_start: bool,
    first_set_present: bool,
) -> RequiredFactor {
    if let Some(lp) = try_extract_line_prefix(ast, flags, uni, v_mode, anchored_start) {
        return lp;
    }
    let mut items = Vec::new();
    collect_required_items(ast, flags, uni, v_mode, 0, true, &mut items);
    if items.is_empty() {
        return RequiredFactor::None;
    }

    // Check for an ordered pair on the main sequential spine (single byte `b1` strictly followed
    // by small set `s2`, e.g. `\n` followed by `[=-]` in setext heading regexes!).
    let mut best_pair: Option<(usize, u8, AsciiSet, u32)> = None;
    for i in 0..items.len() {
        if !items[i].on_spine {
            continue;
        }
        if let ReqItemKind::Set(s1) = items[i].kind {
            if let Some(b1) = s1.singleton() {
                if items[i].min_off > 0 || !first_set_present {
                    for item2 in &items[i + 1..] {
                        if !item2.on_spine {
                            continue;
                        }
                        if item2.min_off > items[i].min_off {
                            if let ReqItemKind::Set(s2) = item2.kind {
                                let cnt2 = ascii_set_count(s2);
                                if cnt2 >= 1 && cnt2 <= 4 && !s2.contains(b1) {
                                    let score = (byte_rarity(b1) as u32) * 4 + (8 - cnt2);
                                    if best_pair.as_ref().is_none_or(|bp| score > bp.3) {
                                        best_pair = Some((items[i].min_off, b1, s2, score));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Score individual candidates: prefer longer literals, then rare single bytes, then tiny sets.
    let mut best_lit: Option<(usize, usize, Vec<u8>, bool)> = None;
    let mut best_single: Option<(usize, u8, u8)> = None;
    let mut best_set: Option<(usize, AsciiSet, u32)> = None;

    for item in items {
        // Don't redundantly re-check offset 0 if anchored first_set already checks byte 0!
        if anchored_start && first_set_present && item.min_off == 0 {
            if matches!(item.kind, ReqItemKind::Set(_)) {
                continue;
            }
        }
        match item.kind {
            ReqItemKind::Literal(bs, lic) if bs.len() >= 2 => {
                let score = bs.len() * 4 + if lic { 0 } else { 4 };
                if best_lit.as_ref().is_none_or(|bl| score > bl.0) {
                    best_lit = Some((score, item.min_off, bs, lic));
                }
            }
            ReqItemKind::Set(s) => {
                let cnt = ascii_set_count(s);
                if cnt == 1 {
                    let b = s.singleton().unwrap();
                    let r = byte_rarity(b);
                    if best_single.as_ref().is_none_or(|bs| r > bs.2) {
                        best_single = Some((item.min_off, b, r));
                    }
                } else if cnt <= 4 {
                    if best_set.as_ref().is_none_or(|bs| cnt < bs.2) {
                        best_set = Some((item.min_off, s, cnt));
                    }
                }
            }
            _ => {}
        }
    }

    if let Some((_, min_off, bs, lic)) = best_lit {
        return RequiredFactor::Literal {
            lit: SimdLiteral::new(bs, lic),
            min_off,
        };
    }
    if let Some((min_off, b1, s2, _)) = best_pair {
        return RequiredFactor::TwoOrdered {
            first: b1,
            min_off,
            second_set: SimdAsciiSet::from_set(s2),
        };
    }
    if let Some((min_off, b, _)) = best_single {
        return RequiredFactor::Byte { b, min_off };
    }
    if let Some((min_off, s, _)) = best_set {
        return RequiredFactor::Set {
            set: SimdAsciiSet::from_set(s),
            min_off,
        };
    }
    RequiredFactor::None
}

// ---------- Capture & Unambiguity Analysis ----------

/// Returns true iff `num_captures > 0` and EVERY capturing group in `node` occurs strictly inside
/// a negative lookahead `(?!...)` (so every capture is GUARANTEED `None` on any match!).
fn all_caps_inside_neg_lookahead(node: &Node, in_neg_la: bool) -> bool {
    match node {
        Node::Group { index: Some(_), body } => {
            if !in_neg_la {
                return false;
            }
            all_caps_inside_neg_lookahead(body, true)
        }
        Node::Group { index: None, body } | Node::ModifierGroup { body, .. } => {
            all_caps_inside_neg_lookahead(body, in_neg_la)
        }
        Node::Seq(xs) | Node::Alt(xs) => xs
            .iter()
            .all(|x| all_caps_inside_neg_lookahead(x, in_neg_la)),
        Node::Repeat { body, .. } => all_caps_inside_neg_lookahead(body, in_neg_la),
        Node::Lookaround {
            positive, body, ..
        } => all_caps_inside_neg_lookahead(body, in_neg_la || !*positive),
        _ => true,
    }
}

fn has_any_capture(node: &Node) -> bool {
    match node {
        Node::Group { index: Some(_), .. } => true,
        Node::Group { index: None, body }
        | Node::ModifierGroup { body, .. }
        | Node::Repeat { body, .. }
        | Node::Lookaround { body, .. } => has_any_capture(body),
        Node::Seq(xs) | Node::Alt(xs) => xs.iter().any(has_any_capture),
        _ => false,
    }
}

fn is_zero_width_no_cap(node: &Node) -> bool {
    match node {
        Node::Empty | Node::AnchorStart | Node::AnchorEnd | Node::WordBoundary(_) => true,
        Node::Lookaround { body, .. } => !has_any_capture(body),
        Node::Group { index: None, body } | Node::ModifierGroup { body, .. } => {
            is_zero_width_no_cap(body)
        }
        Node::Seq(xs) => xs.iter().all(is_zero_width_no_cap),
        _ => false,
    }
}

/// Returns true iff `num_captures == 1` and capture 1 wraps the entire matched span (with at most
/// leading/trailing zero-width assertions outside capture 1).
fn is_cap0_whole_match(node: &Node, num_captures: usize) -> bool {
    if num_captures != 1 {
        return false;
    }
    match node {
        Node::Group {
            index: Some(1),
            body,
        } => !has_any_capture(body),
        Node::Group { index: None, body } | Node::ModifierGroup { body, .. } => {
            is_cap0_whole_match(body, num_captures)
        }
        Node::Seq(xs) => {
            let mut found_group = false;
            for x in xs {
                if !found_group && is_cap0_whole_match(x, 1) {
                    found_group = true;
                } else if !is_zero_width_no_cap(x) {
                    return false;
                }
            }
            found_group
        }
        _ => false,
    }
}

/// Returns true iff `node` has NO lazy quantifiers, NO ambiguous/overlapping alternations, and
/// every variable-length greedy `Repeat` is possessive (body first-bytes disjoint from follow,
/// and follow is either immediately matching at end or cannot match empty / must end at EOF).
///
/// Under this invariant, `max_e` (the greedy longest match from a fixed start `s`) is 100%
/// mathematically guaranteed equal to ECMA-262 leftmost-first `e`!
#[derive(Clone, Copy)]
struct SimpleFollow {
    can_match_empty: bool,
    must_end_at_eof: bool,
    always_imm: bool,
    has_assert: bool,
    first_bytes: AsciiSet,
}

impl SimpleFollow {
    const END: Self = Self {
        can_match_empty: true,
        must_end_at_eof: false,
        always_imm: true,
        has_assert: false,
        first_bytes: AsciiSet::EMPTY,
    };

    fn allows_possessive(&self, body_set: AsciiSet) -> bool {
        if self.has_assert {
            return false;
        }
        if self.always_imm {
            return true;
        }
        if !body_set.is_disjoint(self.first_bytes) {
            return false;
        }
        !self.can_match_empty || self.must_end_at_eof
    }
}

fn follow_of(node: &Node, flags: Flags3, uni: bool, v_mode: bool) -> SimpleFollow {
    let (ic, ml, dot_all) = flags;
    match node {
        Node::Empty => SimpleFollow::END,
        Node::Char(c) => SimpleFollow {
            can_match_empty: false,
            must_end_at_eof: false,
            always_imm: false,
            has_assert: false,
            first_bytes: AsciiSet::from_char(*c, ic, uni),
        },
        Node::Dot => SimpleFollow {
            can_match_empty: false,
            must_end_at_eof: false,
            always_imm: false,
            has_assert: false,
            first_bytes: AsciiSet::from_dot(dot_all),
        },
        Node::CharClass(cc) => SimpleFollow {
            can_match_empty: false,
            must_end_at_eof: false,
            always_imm: false,
            has_assert: false,
            first_bytes: AsciiSet::from_char_class(cc, ic, uni, v_mode),
        },
        Node::BuiltinClass(it) => SimpleFollow {
            can_match_empty: false,
            must_end_at_eof: false,
            always_imm: false,
            has_assert: false,
            first_bytes: AsciiSet::from_class_item(*it, ic, uni, v_mode),
        },
        Node::VClass(expr) => match eval_vclass_ascii(expr, ic) {
            Some(s) => SimpleFollow {
                can_match_empty: false,
                must_end_at_eof: false,
                always_imm: false,
                has_assert: false,
                first_bytes: s,
            },
            None => SimpleFollow {
                can_match_empty: true,
                must_end_at_eof: false,
                always_imm: false,
                has_assert: true,
                first_bytes: AsciiSet::ALL,
            },
        },
        Node::AnchorEnd if !ml => SimpleFollow {
            can_match_empty: true,
            must_end_at_eof: true,
            always_imm: false,
            has_assert: false,
            first_bytes: AsciiSet::EMPTY,
        },
        Node::AnchorStart | Node::AnchorEnd | Node::WordBoundary(_) | Node::Lookaround { .. } => {
            SimpleFollow {
                can_match_empty: true,
                must_end_at_eof: false,
                always_imm: false,
                has_assert: true,
                first_bytes: AsciiSet::EMPTY,
            }
        }
        Node::Group { body, .. } => follow_of(body, flags, uni, v_mode),
        Node::ModifierGroup {
            set_ic,
            set_ml,
            set_dot_all,
            body,
        } => follow_of(
            body,
            (
                set_ic.unwrap_or(ic),
                set_ml.unwrap_or(ml),
                set_dot_all.unwrap_or(dot_all),
            ),
            uni,
            v_mode,
        ),
        Node::Seq(xs) => {
            let mut cur = SimpleFollow::END;
            for x in xs.iter().rev() {
                cur = compose_simple_follow(follow_of(x, flags, uni, v_mode), cur);
            }
            cur
        }
        Node::Alt(xs) => {
            if xs.is_empty() {
                return SimpleFollow::END;
            }
            let mut fb = AsciiSet::EMPTY;
            let mut cme = false;
            let mut meof = true;
            let mut ha = false;
            let mut aimm = true;
            for x in xs {
                let s = follow_of(x, flags, uni, v_mode);
                fb = fb.union(s.first_bytes);
                if s.can_match_empty {
                    cme = true;
                    meof &= s.must_end_at_eof;
                }
                ha |= s.has_assert;
                aimm &= s.always_imm;
            }
            SimpleFollow {
                can_match_empty: cme,
                must_end_at_eof: cme && meof,
                always_imm: aimm,
                has_assert: ha,
                first_bytes: fb,
            }
        }
        Node::Repeat {
            body, min, max, ..
        } => {
            if *max == Some(0) {
                return SimpleFollow::END;
            }
            let bs = follow_of(body, flags, uni, v_mode);
            SimpleFollow {
                can_match_empty: *min == 0 || bs.can_match_empty,
                must_end_at_eof: *min > 0 && bs.must_end_at_eof,
                always_imm: false,
                has_assert: bs.has_assert,
                first_bytes: bs.first_bytes,
            }
        }
        _ => SimpleFollow {
            can_match_empty: true,
            must_end_at_eof: false,
            always_imm: false,
            has_assert: true,
            first_bytes: AsciiSet::ALL,
        },
    }
}

fn compose_simple_follow(a: SimpleFollow, b: SimpleFollow) -> SimpleFollow {
    if !a.can_match_empty {
        return SimpleFollow {
            can_match_empty: false,
            must_end_at_eof: false,
            always_imm: false,
            has_assert: a.has_assert,
            first_bytes: a.first_bytes,
        };
    }
    let has_assert = a.has_assert || b.has_assert;
    if a.must_end_at_eof {
        // Any empty match of `a` MUST happen at EOF, so `b` cannot consume bytes after `a`'s empty match!
        return SimpleFollow {
            can_match_empty: b.can_match_empty,
            must_end_at_eof: !has_assert && b.can_match_empty,
            always_imm: false,
            has_assert,
            first_bytes: a.first_bytes,
        };
    }
    SimpleFollow {
        can_match_empty: b.can_match_empty,
        must_end_at_eof: !has_assert && a.first_bytes.is_empty() && b.must_end_at_eof,
        always_imm: a.always_imm && b.always_imm,
        has_assert,
        first_bytes: a.first_bytes.union(b.first_bytes),
    }
}

/// Extract a pure ASCII literal byte sequence from a node (no captures/lookarounds/repeats).
fn extract_pure_literal_bytes(node: &Node, ic: bool, out: &mut Vec<u8>) -> bool {
    match node {
        Node::Empty => true,
        Node::Char(c) if *c < 128 => {
            let b = *c as u8;
            out.push(if ic { b.to_ascii_lowercase() } else { b });
            true
        }
        Node::Seq(xs) => xs.iter().all(|x| extract_pure_literal_bytes(x, ic, out)),
        Node::Group { index: None, body } => extract_pure_literal_bytes(body, ic, out),
        _ => false,
    }
}

/// Returns true iff every branch of `xs` is a non-empty pure ASCII literal and no branch is a
/// prefix of any other branch (e.g. `GET|POST|PUT|DELETE`).
fn is_prefix_free_literal_alt(xs: &[Node], ic: bool) -> bool {
    if xs.len() < 2 || xs.len() > 64 {
        return false;
    }
    let mut lits: Vec<Vec<u8>> = Vec::with_capacity(xs.len());
    for x in xs {
        let mut buf = Vec::new();
        if !extract_pure_literal_bytes(x, ic, &mut buf) || buf.is_empty() {
            return false;
        }
        lits.push(buf);
    }
    for i in 0..lits.len() {
        for j in 0..lits.len() {
            if i != j && (lits[i].starts_with(&lits[j]) || lits[j].starts_with(&lits[i])) {
                return false;
            }
        }
    }
    true
}

fn is_unambiguous_greedy(
    node: &Node,
    flags: Flags3,
    uni: bool,
    v_mode: bool,
    follow: SimpleFollow,
) -> bool {
    let (ic, ml, dot_all) = flags;
    match node {
        Node::Empty
        | Node::Char(_)
        | Node::Dot
        | Node::CharClass(_)
        | Node::BuiltinClass(_)
        | Node::AnchorStart
        | Node::AnchorEnd
        | Node::WordBoundary(_) => true,
        Node::VClass(expr) => eval_vclass_ascii(expr, ic).is_some(),
        Node::Group { body, .. } => is_unambiguous_greedy(body, flags, uni, v_mode, follow),
        Node::ModifierGroup {
            set_ic,
            set_ml,
            set_dot_all,
            body,
        } => is_unambiguous_greedy(
            body,
            (
                set_ic.unwrap_or(ic),
                set_ml.unwrap_or(ml),
                set_dot_all.unwrap_or(dot_all),
            ),
            uni,
            v_mode,
            follow,
        ),
        Node::Seq(xs) => {
            let mut cur_follow = follow;
            for x in xs.iter().rev() {
                if !is_unambiguous_greedy(x, flags, uni, v_mode, cur_follow) {
                    return false;
                }
                cur_follow = compose_simple_follow(follow_of(x, flags, uni, v_mode), cur_follow);
            }
            true
        }
        Node::Alt(xs) => {
            if is_prefix_free_literal_alt(xs, ic) {
                return true;
            }
            // Every satisfiable branch must either be non-empty with pairwise disjoint `first_bytes`,
            // or (at most one) an EOF-only empty branch like `$` in `(?:\n|$)`.
            let mut seen = AsciiSet::EMPTY;
            let mut saw_eof_empty = false;
            for x in xs {
                let s = summarize_ast(x, flags, uni, v_mode);
                if s.unsat {
                    continue;
                }
                if s.can_match_empty {
                    if !s.empty_only_at_eof || saw_eof_empty || !s.first_bytes.is_empty() {
                        return false;
                    }
                    saw_eof_empty = true;
                } else {
                    if !seen.is_disjoint(s.first_bytes) {
                        return false;
                    }
                    seen = seen.union(s.first_bytes);
                }
                if !is_unambiguous_greedy(x, flags, uni, v_mode, follow) {
                    return false;
                }
            }
            true
        }
        Node::Repeat {
            body,
            min,
            max,
            greedy,
            ..
        } => {
            if *max == Some(0) {
                return true;
            }
            if *max == Some(*min) {
                if *min == 1 {
                    return is_unambiguous_greedy(body, flags, uni, v_mode, follow);
                }
                let bf = follow_of(body, flags, uni, v_mode);
                let iter_follow = SimpleFollow {
                    can_match_empty: bf.can_match_empty && follow.can_match_empty,
                    must_end_at_eof: false,
                    always_imm: false,
                    has_assert: bf.has_assert || follow.has_assert,
                    first_bytes: bf.first_bytes.union(follow.first_bytes),
                };
                return is_unambiguous_greedy(body, flags, uni, v_mode, iter_follow);
            }
            if !*greedy {
                return false;
            }
            // Variable-length greedy repeat: sound if single-byte (or non-empty / EOF-only-empty
            // body whose first_bytes is disjoint from follow) AND body is unambiguous!
            if let Some(bset) = single_byte_set(body, flags, uni, v_mode) {
                return follow.allows_possessive(bset);
            }
            let bs = summarize_ast(body, flags, uni, v_mode);
            if bs.unsat || (bs.can_match_empty && !bs.empty_only_at_eof) {
                return false;
            }
            if !follow.allows_possessive(bs.first_bytes) {
                return false;
            }
            // For optional `?` (`max == Some(1)`), `body` runs AT MOST ONCE, so its follow is
            // strictly `follow` (NOT `bs.first_bytes ∪ follow`)!
            if *max == Some(1) {
                return is_unambiguous_greedy(body, flags, uni, v_mode, follow);
            }
            // Body itself must also be unambiguous with follow = body | follow
            let loop_follow = SimpleFollow {
                can_match_empty: follow.can_match_empty,
                must_end_at_eof: false,
                always_imm: false,
                has_assert: follow.has_assert,
                first_bytes: bs.first_bytes.union(follow.first_bytes),
            };
            is_unambiguous_greedy(body, flags, uni, v_mode, loop_follow)
        }
        Node::Lookaround { .. }
        | Node::Backref(_)
        | Node::MultiBackref(_)
        | Node::DecimalEscape(_, _)
        | Node::NamedBackref(_) => false,
    }
}

// ============================================================================
// Direct Zero-DFA Fast Kernels
// ============================================================================

#[derive(Clone, Debug)]
/// O(1) anchored literal alternation lookup table (e.g. Acorn's 36-keyword regex
/// `/^(?:break|case|...|super)$/`): length-mask + first/last-byte bitsets + open-addressed hash.
struct AnchoredLitAltKernel {
    ic: bool,
    min_len: usize,
    max_len: usize,
    len_mask: u64,
    first_bytes: AsciiSet,
    last_bytes: AsciiSet,
    mask: usize,
    pool: Box<[u8]>,
    /// Open-addressed hash slots: `(hash, pool_off, len)`; `len == 0` = empty.
    slots: Box<[(u32, u16, u16)]>,
}

impl AnchoredLitAltKernel {
    #[inline(always)]
    fn hash_bytes(bytes: &[u8], ic: bool) -> u32 {
        let mut h = (bytes.len() as u32).wrapping_mul(0x9E37_79B9) ^ 0x811C_9DC5;
        if !ic {
            for &b in bytes {
                h = (h ^ (b as u32)).wrapping_mul(0x0100_0193);
            }
        } else {
            for &b in bytes {
                h = (h ^ (b.to_ascii_lowercase() as u32)).wrapping_mul(0x0100_0193);
            }
        }
        h ^ (h >> 16)
    }

    fn build(branches: &[Vec<u8>], ic: bool) -> Option<Self> {
        if branches.len() < 2 || branches.len() > 256 {
            return None;
        }
        let mut min_len = usize::MAX;
        let mut max_len = 0usize;
        let mut len_mask = 0u64;
        let mut first_bytes = AsciiSet::EMPTY;
        let mut last_bytes = AsciiSet::EMPTY;
        let mut pool = Vec::new();
        let mut entries: Vec<(u32, u16, u16)> = Vec::with_capacity(branches.len());

        for br in branches {
            let n = br.len();
            if n == 0 || n > 32 || pool.len() + n > u16::MAX as usize {
                return None;
            }
            min_len = min_len.min(n);
            max_len = max_len.max(n);
            len_mask |= 1u64 << n;
            let fb = br[0];
            let lb = br[n - 1];
            if ic {
                first_bytes.insert(fb.to_ascii_lowercase());
                first_bytes.insert(fb.to_ascii_uppercase());
                last_bytes.insert(lb.to_ascii_lowercase());
                last_bytes.insert(lb.to_ascii_uppercase());
            } else {
                first_bytes.insert(fb);
                last_bytes.insert(lb);
            }
            let off = pool.len() as u16;
            if ic {
                for &b in br {
                    pool.push(b.to_ascii_lowercase());
                }
            } else {
                pool.extend_from_slice(br);
            }
            let h = Self::hash_bytes(&pool[off as usize..off as usize + n], false);
            entries.push((h, off, n as u16));
        }

        let cap = (entries.len() * 2).next_power_of_two().max(8);
        let mask = cap - 1;
        let mut slots = vec![(0u32, 0u16, 0u16); cap];
        for (h, off, len) in entries {
            let mut idx = (h as usize) & mask;
            loop {
                let s = slots[idx];
                if s.2 == 0 {
                    slots[idx] = (h, off, len);
                    break;
                }
                // Deduplicate identical literals
                if s.0 == h
                    && s.2 == len
                    && pool[s.1 as usize..s.1 as usize + s.2 as usize]
                        == pool[off as usize..off as usize + len as usize]
                {
                    break;
                }
                idx = (idx + 1) & mask;
            }
        }

        Some(Self {
            ic,
            min_len,
            max_len,
            len_mask,
            first_bytes,
            last_bytes,
            mask,
            pool: pool.into_boxed_slice(),
            slots: slots.into_boxed_slice(),
        })
    }

    #[inline(always)]
    fn matches_whole(&self, bytes: &[u8]) -> bool {
        let n = bytes.len();
        if n < self.min_len || n > self.max_len || ((self.len_mask >> n) & 1) == 0 {
            return false;
        }
        // SAFETY: `n >= self.min_len >= 1`.
        let fb = unsafe { *bytes.get_unchecked(0) };
        let lb = unsafe { *bytes.get_unchecked(n - 1) };
        if !self.first_bytes.contains(fb) || !self.last_bytes.contains(lb) {
            return false;
        }
        let h = Self::hash_bytes(bytes, self.ic);
        let mut idx = (h as usize) & self.mask;
        loop {
            // SAFETY: `idx <= self.mask == self.slots.len() - 1`.
            let (sh, off, slen) = unsafe { *self.slots.get_unchecked(idx) };
            if slen == 0 {
                return false;
            }
            if sh == h && slen as usize == n {
                let target = &self.pool[off as usize..off as usize + n];
                let eq = if !self.ic {
                    bytes == target
                } else {
                    bytes
                        .iter()
                        .zip(target.iter())
                        .all(|(&a, &b)| a.to_ascii_lowercase() == b)
                };
                if eq {
                    return true;
                }
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

enum FastKernel {
    None,
    NeverMatches,
    SingleByte {
        set: SimdAsciiSet,
        anchored_start: bool,
        anchored_end: bool,
    },
    ExactLiteral {
        lit: SimdLiteral,
        anchored_start: bool,
        anchored_end: bool,
    },
    LiteralThenRepeatSet {
        lit: Option<SimdLiteral>,
        set: SimdAsciiSet,
        min: usize,
        max: usize,
        anchored_start: bool,
        anchored_end: bool,
    },
    AnchoredLiteralAlt(Box<AnchoredLitAltKernel>),
}

/// Strip outer non-multiline `^` and `$` and optional sole whole-match capture group.
fn unwrap_anchors_and_sole_cap<'a>(
    node: &'a Node,
    flags: Flags3,
    allow_sole_cap: bool,
) -> (Vec<&'a Node>, bool, bool, Flags3) {
    let (ic, ml, dot_all) = flags;
    match node {
        Node::Group { index: None, body } => {
            unwrap_anchors_and_sole_cap(body, flags, allow_sole_cap)
        }
        Node::Group {
            index: Some(1),
            body,
        } if allow_sole_cap && !has_any_capture(body) => {
            unwrap_anchors_and_sole_cap(body, flags, false)
        }
        Node::ModifierGroup {
            set_ic,
            set_ml,
            set_dot_all,
            body,
        } => unwrap_anchors_and_sole_cap(
            body,
            (
                set_ic.unwrap_or(ic),
                set_ml.unwrap_or(ml),
                set_dot_all.unwrap_or(dot_all),
            ),
            allow_sole_cap,
        ),
        Node::Seq(xs) => {
            let mut slice = xs.as_slice();
            let mut anc_s = false;
            let mut anc_e = false;
            while let Some(first) = slice.first() {
                if matches!(first, Node::AnchorStart) && !ml {
                    anc_s = true;
                    slice = &slice[1..];
                } else if matches!(first, Node::Empty) {
                    slice = &slice[1..];
                } else {
                    break;
                }
            }
            while let Some(last) = slice.last() {
                if matches!(last, Node::AnchorEnd) && !ml {
                    anc_e = true;
                    slice = &slice[..slice.len() - 1];
                } else if matches!(last, Node::Empty) {
                    slice = &slice[..slice.len() - 1];
                } else {
                    break;
                }
            }
            if slice.len() == 1 {
                let (inner, ia_s, ia_e, inner_flags) =
                    unwrap_anchors_and_sole_cap(&slice[0], flags, allow_sole_cap);
                return (inner, anc_s || ia_s, anc_e || ia_e, inner_flags);
            }
            (slice.iter().collect(), anc_s, anc_e, flags)
        }
        other => (vec![other], false, false, flags),
    }
}

fn try_build_fast_kernel(
    ast: &Node,
    flags: Flags3,
    uni: bool,
    v_mode: bool,
    summary: &NodeSummary,
    num_captures: usize,
    cap0_whole_match: bool,
) -> FastKernel {
    if summary.unsat {
        return FastKernel::NeverMatches;
    }
    if summary.has_lookbehind || (num_captures > 0 && !cap0_whole_match) {
        return FastKernel::None;
    }
    let (items, anc_s, anc_e, eff_flags) =
        unwrap_anchors_and_sole_cap(ast, flags, cap0_whole_match);
    if items.is_empty() {
        return FastKernel::None;
    }

    // 1. Check pure single-byte pattern (including folded `(?!A)B` like `w.punctuation`!)
    if items.len() == 1 {
        if let Some(set) = single_byte_set(items[0], eff_flags, uni, v_mode) {
            if set.is_empty() {
                return FastKernel::NeverMatches;
            }
            return FastKernel::SingleByte {
                set: SimdAsciiSet::from_set(set),
                anchored_start: anc_s,
                anchored_end: anc_e,
            };
        }
    } else if !anc_s && !anc_e {
        // Also check top-level `Seq` folding `(?!A)B`
        if let Some(set) = single_byte_set(ast, flags, uni, v_mode) {
            if set.is_empty() {
                return FastKernel::NeverMatches;
            }
            return FastKernel::SingleByte {
                set: SimdAsciiSet::from_set(set),
                anchored_start: false,
                anchored_end: false,
            };
        }
    } else {
        // Check if `items` is `[Lookaround(neg/pos single byte)..., SingleByte]`
        let last = *items.last().unwrap();
        if let Some(mut base) = single_byte_set(last, eff_flags, uni, v_mode) {
            let mut ok = true;
            for &prefix in &items[..items.len() - 1] {
                match prefix {
                    Node::Lookaround {
                        positive,
                        lookbehind: false,
                        body,
                    } => {
                        if let Some(la_set) = single_byte_set(body, eff_flags, uni, v_mode) {
                            if *positive {
                                base = ascii_set_intersect(base, la_set);
                            } else {
                                base = ascii_set_diff(base, la_set);
                            }
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    Node::Empty => {}
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                if base.is_empty() {
                    return FastKernel::NeverMatches;
                }
                return FastKernel::SingleByte {
                    set: SimdAsciiSet::from_set(base),
                    anchored_start: anc_s,
                    anchored_end: anc_e,
                };
            }
        }
    }

    // 2. Check pure ASCII literal (e.g. `/ \|/y`, `/\\\|/g`, `/%25/g`, `/^<a /i`, `/_/g`)
    let mut lit_buf = Vec::new();
    let mut all_lit = true;
    for &it in &items {
        if let Node::Char(c) = *it {
            if c < 128 {
                lit_buf.push(c as u8);
                continue;
            }
        }
        all_lit = false;
        break;
    }
    if all_lit && !lit_buf.is_empty() {
        return FastKernel::ExactLiteral {
            lit: SimdLiteral::new(lit_buf, eff_flags.0),
            anchored_start: anc_s,
            anchored_end: anc_e,
        };
    }

    // 3. Check `<optional literal> <SingleByteSet>{min, max}` (greedy, e.g. `/token=tok_\d+/g`,
    //    `/^[A-Z0-9-]+$/`, `/^ord_[0-9a-z]{6,}$/`, `/^\d{4}$/`, `/^[ \t]+/`, `/\s+/g`, `/^\S*/`)
    if let Some(Node::Repeat {
        body,
        min,
        max,
        greedy: true,
        first_cap,
        last_cap,
    }) = items.last().copied()
    {
        if first_cap == last_cap && *max != Some(0) {
            if let Some(rset) = single_byte_set(body, eff_flags, uni, v_mode) {
                if !rset.is_empty() {
                    let mut prefix = Vec::new();
                    let mut prefix_ok = true;
                    for &it in &items[..items.len() - 1] {
                        if let Node::Char(c) = *it {
                            if c < 128 {
                                prefix.push(c as u8);
                                continue;
                            }
                        }
                        prefix_ok = false;
                        break;
                    }
                    if prefix_ok {
                        let max_val = max.unwrap_or(usize::MAX);
                        let lit = if prefix.is_empty() {
                            None
                        } else {
                            Some(SimdLiteral::new(prefix, eff_flags.0))
                        };
                        return FastKernel::LiteralThenRepeatSet {
                            lit,
                            set: SimdAsciiSet::from_set(rset),
                            min: *min,
                            max: max_val,
                            anchored_start: anc_s,
                            anchored_end: anc_e,
                        };
                    }
                }
            }
        }
    }

    // 4. Check fully-anchored pure ASCII literal alternation (`^(?:break|case|...|super)$` in Acorn!)
    if anc_s && anc_e && items.len() == 1 {
        if let Node::Alt(xs) = items[0] {
            if xs.len() >= 2 && xs.len() <= 256 {
                let mut branches: Vec<Vec<u8>> = Vec::with_capacity(xs.len());
                let mut all_ok = true;
                for br in xs {
                    let mut buf = Vec::new();
                    if extract_pure_literal_bytes(br, eff_flags.0, &mut buf)
                        && !buf.is_empty()
                        && buf.len() <= 32
                    {
                        branches.push(buf);
                    } else {
                        all_ok = false;
                        break;
                    }
                }
                if all_ok {
                    if let Some(kernel) = AnchoredLitAltKernel::build(&branches, eff_flags.0) {
                        return FastKernel::AnchoredLiteralAlt(Box::new(kernel));
                    }
                }
            }
        }
    }

    FastKernel::None
}

// ============================================================================
// RE# Minterm Partition & Symbolic Derivative Engine
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct TermId(u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct PrevCtx(u8);

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Term {
    Bot,
    Eps,
    Top,
    Pred(u128),
    AnchorStart { ml: bool },
    AnchorEnd { ml: bool },
    WordBoundary { neg: bool },
    Seq(TermId, TermId),
    Alt(Box<[TermId]>),
    Inter(Box<[TermId]>),
    Not(TermId),
    Star(TermId),
    Loop {
        body: TermId,
        min: u32,
        max: Option<u32>,
    },
    Lookahead {
        positive: bool,
        body: TermId,
    },
    /// Single-byte ASCII lookbehind `(?<=S)` / `(?<!S)` resolved via `PrevCtx` bit `lb_bit` (`1 << (3..7)`).
    LookbehindSingle {
        positive: bool,
        lb_bit: u8,
    },
    /// `L(cond) ∩ L(main)` where `cond` is a whole-suffix lookahead obligation (`R·Σ*` or `¬(R·Σ*)`).
    AndSuffix(TermId, TermId),
}

struct MintermTable {
    byte_to_class: [u8; 256],
    /// `PrevCtx` bits produced AFTER consuming a byte in class `c` (masked by `ctx_mask`).
    class_next_ctx: [u8; 128],
    /// 2-bit `(next_nl as u8) | ((next_word as u8) << 1)` BEFORE consuming a byte in class `c`.
    class_before_ctx: [u8; 128],
    num_classes: usize,
    all_minterms_mask: u128,
    ctx_mask: u8,
    lb_sets: [AsciiSet; MAX_LB_SETS],
    lb_count: u8,
}

impl MintermTable {
    fn build(
        sets: &[AsciiSet],
        has_anc_start: bool,
        has_ml: bool,
        has_wb: bool,
        lb_sets_in: &[AsciiSet],
    ) -> Self {
        fn split_by(classes: &mut Vec<AsciiSet>, s: AsciiSet) {
            if s.is_empty() || s.is_all() {
                return;
            }
            let mut next = Vec::with_capacity(classes.len() * 2);
            for c in classes.drain(..) {
                let inside = ascii_set_intersect(c, s);
                let outside = ascii_set_diff(c, s);
                if !inside.is_empty() {
                    next.push(inside);
                }
                if !outside.is_empty() {
                    next.push(outside);
                }
            }
            *classes = next;
        }

        let mut classes: Vec<AsciiSet> = vec![AsciiSet::ALL];
        for &s in sets {
            split_by(&mut classes, s);
            if classes.len() >= 128 {
                break;
            }
        }
        if has_ml && classes.len() < 128 {
            split_by(&mut classes, ascii_set_line_term());
        }
        if has_wb && classes.len() < 128 {
            split_by(&mut classes, ascii_set_word());
        }
        for &lbs in lb_sets_in {
            if classes.len() >= 128 {
                break;
            }
            split_by(&mut classes, lbs);
        }

        let num_classes = classes.len();
        debug_assert!(num_classes >= 1 && num_classes <= 128);

        let mut ctx_mask = 0u8;
        if has_anc_start {
            ctx_mask |= CTX_AT_START;
        }
        if has_ml {
            ctx_mask |= CTX_PREV_NL;
        }
        if has_wb {
            ctx_mask |= CTX_PREV_WORD;
        }
        let lb_count = lb_sets_in.len().min(MAX_LB_SETS);
        let mut lb_sets = [AsciiSet::EMPTY; MAX_LB_SETS];
        for k in 0..lb_count {
            lb_sets[k] = lb_sets_in[k];
            ctx_mask |= 1u8 << (3 + k);
        }

        let mut byte_to_class = [0u8; 256];
        let mut class_next_ctx = [0u8; 128];
        let mut class_before_ctx = [0u8; 128];

        for (cid, &cset) in classes.iter().enumerate() {
            let mut rep = 0u8;
            let mut found_rep = false;
            for b in 0u8..128 {
                if cset.contains(b) {
                    byte_to_class[b as usize] = cid as u8;
                    if !found_rep {
                        rep = b;
                        found_rep = true;
                    }
                }
            }
            let is_nl = rep == b'\n' || rep == b'\r';
            let is_w = is_word_byte(rep);
            let mut nctx = 0u8;
            if is_nl {
                nctx |= CTX_PREV_NL;
            }
            if is_w {
                nctx |= CTX_PREV_WORD;
            }
            for k in 0..lb_count {
                if lb_sets[k].contains(rep) {
                    nctx |= 1u8 << (3 + k);
                }
            }
            class_next_ctx[cid] = nctx & ctx_mask;
            class_before_ctx[cid] = (is_nl as u8) | ((is_w as u8) << 1);
        }

        let all_minterms_mask = if num_classes == 128 {
            u128::MAX
        } else {
            (1u128 << num_classes) - 1
        };

        Self {
            byte_to_class,
            class_next_ctx,
            class_before_ctx,
            num_classes,
            all_minterms_mask,
            ctx_mask,
            lb_sets,
            lb_count: lb_count as u8,
        }
    }

    #[inline(always)]
    fn lb_bit_for(&self, set: AsciiSet) -> Option<u8> {
        for k in 0..self.lb_count as usize {
            if self.lb_sets[k] == set {
                return Some(1u8 << (3 + k));
            }
        }
        None
    }

    #[inline(always)]
    fn encode_set(&self, set: AsciiSet) -> u128 {
        if set.is_empty() {
            return 0;
        }
        if set.is_all() {
            return self.all_minterms_mask;
        }
        let mut mask = 0u128;
        let mut w0 = set.0[0];
        while w0 != 0 {
            let b = w0.trailing_zeros() as usize;
            mask |= 1u128 << self.byte_to_class[b];
            w0 &= w0 - 1;
        }
        let mut w1 = set.0[1];
        while w1 != 0 {
            let b = 64 + w1.trailing_zeros() as usize;
            mask |= 1u128 << self.byte_to_class[b];
            w1 &= w1 - 1;
        }
        mask
    }

    #[inline(always)]
    fn prev_ctx_at(&self, bytes: &[u8], pos: usize) -> PrevCtx {
        if self.ctx_mask == 0 {
            return PrevCtx(0);
        }
        let mut bits = 0u8;
        if pos == 0 {
            bits |= CTX_AT_START | CTX_PREV_NL;
        } else {
            let pb = bytes[pos - 1];
            if pb == b'\n' || pb == b'\r' {
                bits |= CTX_PREV_NL;
            }
            if is_word_byte(pb) {
                bits |= CTX_PREV_WORD;
            }
            for k in 0..self.lb_count as usize {
                if self.lb_sets[k].contains(pb) {
                    bits |= 1u8 << (3 + k);
                }
            }
        }
        PrevCtx(bits & self.ctx_mask)
    }
}

struct TermArena {
    terms: Vec<Term>,
    intern: FxHashMap<Term, TermId>,
    all_minterms_mask: u128,
    overflowed: bool,
}

impl TermArena {
    fn new(all_minterms_mask: u128) -> Self {
        let mut arena = Self {
            terms: Vec::with_capacity(64),
            intern: FxHashMap::default(),
            all_minterms_mask,
            overflowed: false,
        };
        let b = arena.intern_raw(Term::Bot);
        let e = arena.intern_raw(Term::Eps);
        let t = arena.intern_raw(Term::Top);
        debug_assert_eq!(b, TERM_BOT);
        debug_assert_eq!(e, TERM_EPS);
        debug_assert_eq!(t, TERM_TOP);
        arena
    }

    #[inline]
    fn intern_raw(&mut self, term: Term) -> TermId {
        if let Some(&id) = self.intern.get(&term) {
            return id;
        }
        if self.terms.len() >= MAX_TERMS {
            self.overflowed = true;
            return TERM_BOT;
        }
        let id = TermId(self.terms.len() as u32);
        self.terms.push(term.clone());
        self.intern.insert(term, id);
        id
    }

    #[inline]
    fn get(&self, id: TermId) -> &Term {
        &self.terms[id.0 as usize]
    }

    fn mk_pred(&mut self, mask: u128) -> TermId {
        if mask == 0 {
            TERM_BOT
        } else {
            self.intern_raw(Term::Pred(mask))
        }
    }

    fn mk_not(&mut self, a: TermId) -> TermId {
        if a == TERM_BOT {
            return TERM_TOP;
        }
        if a == TERM_TOP {
            return TERM_BOT;
        }
        if let Term::Not(inner) = *self.get(a) {
            return inner;
        }
        self.intern_raw(Term::Not(a))
    }

    fn mk_and_suffix(&mut self, cond: TermId, main: TermId) -> TermId {
        if cond == TERM_BOT || main == TERM_BOT {
            return TERM_BOT;
        }
        if cond == TERM_TOP {
            return main;
        }
        if main == TERM_TOP || cond == main {
            return cond;
        }
        if let Term::AndSuffix(c2, m2) = *self.get(main) {
            let combined = self.mk_inter(&[cond, c2]);
            return self.mk_and_suffix(combined, m2);
        }
        self.intern_raw(Term::AndSuffix(cond, main))
    }

    fn mk_seq(&mut self, a: TermId, b: TermId) -> TermId {
        if a == TERM_BOT || b == TERM_BOT {
            return TERM_BOT;
        }
        if a == TERM_EPS {
            return b;
        }
        if b == TERM_EPS {
            return a;
        }
        if a == TERM_TOP && b == TERM_TOP {
            return TERM_TOP;
        }
        // Hoist AndSuffix outward: `Seq(AndSuffix(c, m), b) = AndSuffix(c, Seq(m, b))`!
        if let Term::AndSuffix(c, m) = *self.get(a) {
            let tail = self.mk_seq(m, b);
            return self.mk_and_suffix(c, tail);
        }
        // Right-associate `Seq(Seq(x, y), b) = Seq(x, Seq(y, b))`
        if let Term::Seq(x, y) = *self.get(a) {
            let yb = self.mk_seq(y, b);
            return self.mk_seq(x, yb);
        }
        // If `a` is an `Alt` containing any `AndSuffix`, distribute `b` over `Alt` so `AndSuffix`
        // is hoisted out of `Seq`!
        let needs_dist = if let Term::Alt(xs) = self.get(a) {
            xs.iter()
                .any(|&x| matches!(self.get(x), Term::AndSuffix(_, _)))
        } else {
            false
        };
        if needs_dist {
            let xs: Vec<TermId> = match self.get(a) {
                Term::Alt(v) => v.to_vec(),
                _ => unreachable!(),
            };
            let mut mapped = Vec::with_capacity(xs.len());
            for x in xs {
                mapped.push(self.mk_seq(x, b));
            }
            return self.mk_alt(&mapped);
        }
        self.intern_raw(Term::Seq(a, b))
    }

    fn mk_alt(&mut self, raw: &[TermId]) -> TermId {
        let mut flat: Vec<TermId> = Vec::with_capacity(raw.len());
        let mut pred_mask = 0u128;
        for &t in raw {
            if t == TERM_BOT {
                continue;
            }
            if t == TERM_TOP {
                return TERM_TOP;
            }
            match self.get(t) {
                Term::Alt(inner) => {
                    for &x in inner.iter() {
                        if x == TERM_TOP {
                            return TERM_TOP;
                        }
                        if x == TERM_BOT {
                            continue;
                        }
                        if let Term::Pred(m) = *self.get(x) {
                            pred_mask |= m;
                        } else {
                            flat.push(x);
                        }
                    }
                }
                Term::Pred(m) => {
                    pred_mask |= *m;
                }
                _ => flat.push(t),
            }
        }
        if pred_mask != 0 {
            let pid = self.mk_pred(pred_mask);
            flat.push(pid);
        }
        if flat.is_empty() {
            return TERM_BOT;
        }
        flat.sort_unstable();
        flat.dedup();
        if flat.len() == 1 {
            return flat[0];
        }
        // Check `x | Not(x) == TOP`
        for &id in &flat {
            if let Term::Not(inner) = *self.get(id) {
                if flat.binary_search(&inner).is_ok() {
                    return TERM_TOP;
                }
            }
        }
        self.intern_raw(Term::Alt(flat.into_boxed_slice()))
    }

    fn mk_inter(&mut self, raw: &[TermId]) -> TermId {
        let mut flat: Vec<TermId> = Vec::with_capacity(raw.len());
        let mut has_pred = false;
        let mut pred_mask = self.all_minterms_mask;
        for &t in raw {
            if t == TERM_BOT {
                return TERM_BOT;
            }
            if t == TERM_TOP {
                continue;
            }
            match self.get(t) {
                Term::Inter(inner) => {
                    for &x in inner.iter() {
                        if x == TERM_BOT {
                            return TERM_BOT;
                        }
                        if x == TERM_TOP {
                            continue;
                        }
                        if let Term::Pred(m) = *self.get(x) {
                            has_pred = true;
                            pred_mask &= m;
                        } else {
                            flat.push(x);
                        }
                    }
                }
                Term::Pred(m) => {
                    has_pred = true;
                    pred_mask &= *m;
                }
                _ => flat.push(t),
            }
        }
        if has_pred {
            if pred_mask == 0 {
                return TERM_BOT;
            }
            let pid = self.mk_pred(pred_mask);
            flat.push(pid);
        }
        if flat.is_empty() {
            return TERM_TOP;
        }
        flat.sort_unstable();
        flat.dedup();
        if flat.len() == 1 {
            return flat[0];
        }
        // Check `x & Not(x) == BOT`
        for &id in &flat {
            if let Term::Not(inner) = *self.get(id) {
                if flat.binary_search(&inner).is_ok() {
                    return TERM_BOT;
                }
            }
        }
        self.intern_raw(Term::Inter(flat.into_boxed_slice()))
    }

    fn mk_star(&mut self, body: TermId) -> TermId {
        if body == TERM_BOT || body == TERM_EPS {
            return TERM_EPS;
        }
        if body == TERM_TOP {
            return TERM_TOP;
        }
        if let Term::Star(_) = *self.get(body) {
            return body;
        }
        if let Term::Pred(m) = *self.get(body) {
            if m == self.all_minterms_mask {
                return TERM_TOP;
            }
        }
        self.intern_raw(Term::Star(body))
    }

    fn mk_loop(&mut self, body: TermId, min: u32, max: Option<u32>) -> TermId {
        if max == Some(0) {
            return TERM_EPS;
        }
        if min == 0 && max.is_none() {
            return self.mk_star(body);
        }
        if min == 1 && max == Some(1) {
            return body;
        }
        if body == TERM_BOT {
            return if min == 0 { TERM_EPS } else { TERM_BOT };
        }
        if body == TERM_EPS {
            return TERM_EPS;
        }
        self.intern_raw(Term::Loop { body, min, max })
    }

    /// Nullability at EOF (`p == len`, so `at_end = true, next_nl = true, next_word = false`).
    fn null_eof(&self, id: TermId, prev: PrevCtx) -> bool {
        match self.get(id) {
            Term::Bot | Term::Pred(_) => false,
            Term::Eps | Term::Top | Term::Star(_) => true,
            Term::AnchorStart { ml } => {
                if *ml {
                    (prev.0 & (CTX_AT_START | CTX_PREV_NL)) != 0
                } else {
                    (prev.0 & CTX_AT_START) != 0
                }
            }
            Term::AnchorEnd { .. } => true,
            Term::WordBoundary { neg } => {
                let prev_w = (prev.0 & CTX_PREV_WORD) != 0;
                prev_w != *neg
            }
            Term::Seq(a, b) => self.null_eof(*a, prev) && self.null_eof(*b, prev),
            Term::Alt(xs) => xs.iter().any(|&x| self.null_eof(x, prev)),
            Term::Inter(xs) => xs.iter().all(|&x| self.null_eof(x, prev)),
            Term::Not(a) => !self.null_eof(*a, prev),
            Term::Loop { body, min, .. } => *min == 0 || self.null_eof(*body, prev),
            Term::Lookahead { positive, body } => self.null_eof(*body, prev) == *positive,
            Term::LookbehindSingle { positive, lb_bit } => {
                ((prev.0 & *lb_bit) != 0) == *positive
            }
            Term::AndSuffix(c, m) => self.null_eof(*c, prev) && self.null_eof(*m, prev),
        }
    }

    /// Nullability BEFORE a non-EOF byte with `(next_nl, next_word)` for lookahead-free `ExactEnd` DFAs.
    fn null_non_eof_pure(&self, id: TermId, prev: PrevCtx, next_nl: bool, next_word: bool) -> bool {
        match self.get(id) {
            Term::Bot | Term::Pred(_) => false,
            Term::Eps | Term::Top | Term::Star(_) => true,
            Term::AnchorStart { ml } => {
                if *ml {
                    (prev.0 & (CTX_AT_START | CTX_PREV_NL)) != 0
                } else {
                    (prev.0 & CTX_AT_START) != 0
                }
            }
            Term::AnchorEnd { ml } => *ml && next_nl,
            Term::WordBoundary { neg } => {
                let prev_w = (prev.0 & CTX_PREV_WORD) != 0;
                (prev_w != next_word) != *neg
            }
            Term::Seq(a, b) => {
                self.null_non_eof_pure(*a, prev, next_nl, next_word)
                    && self.null_non_eof_pure(*b, prev, next_nl, next_word)
            }
            Term::Alt(xs) => xs
                .iter()
                .any(|&x| self.null_non_eof_pure(x, prev, next_nl, next_word)),
            Term::Loop { body, min, .. } => {
                *min == 0 || self.null_non_eof_pure(*body, prev, next_nl, next_word)
            }
            Term::LookbehindSingle { positive, lb_bit } => {
                ((prev.0 & *lb_bit) != 0) == *positive
            }
            Term::Inter(_) | Term::Not(_) | Term::Lookahead { .. } | Term::AndSuffix(_, _) => false,
        }
    }

    /// Derivative of the lookahead/assertion condition required for `id` to match `ε` at non-EOF
    /// position `p` right before a byte of minterm class `cls`.
    fn null_deriv(&mut self, id: TermId, prev: PrevCtx, cls: usize, bctx: u8) -> TermId {
        if self.overflowed {
            return TERM_BOT;
        }
        let next_nl = (bctx & 1) != 0;
        let next_word = (bctx & 2) != 0;
        match self.get(id).clone() {
            Term::Bot | Term::Pred(_) => TERM_BOT,
            Term::Eps | Term::Top | Term::Star(_) => TERM_TOP,
            Term::AnchorStart { ml } => {
                let ok = if ml {
                    (prev.0 & (CTX_AT_START | CTX_PREV_NL)) != 0
                } else {
                    (prev.0 & CTX_AT_START) != 0
                };
                if ok { TERM_TOP } else { TERM_BOT }
            }
            Term::AnchorEnd { ml } => {
                if ml && next_nl {
                    TERM_TOP
                } else {
                    TERM_BOT
                }
            }
            Term::WordBoundary { neg } => {
                let prev_w = (prev.0 & CTX_PREV_WORD) != 0;
                if (prev_w != next_word) != neg {
                    TERM_TOP
                } else {
                    TERM_BOT
                }
            }
            Term::Lookahead { positive, body } => {
                let body_top = self.mk_seq(body, TERM_TOP);
                let d = self.deriv(body_top, prev, cls, bctx);
                if positive { d } else { self.mk_not(d) }
            }
            Term::LookbehindSingle { positive, lb_bit } => {
                if ((prev.0 & lb_bit) != 0) == positive {
                    TERM_TOP
                } else {
                    TERM_BOT
                }
            }
            Term::Seq(a, b) => {
                let na = self.null_deriv(a, prev, cls, bctx);
                if na == TERM_BOT {
                    return TERM_BOT;
                }
                let nb = self.null_deriv(b, prev, cls, bctx);
                self.mk_inter(&[na, nb])
            }
            Term::Alt(xs) => {
                let mut acc = Vec::with_capacity(xs.len());
                for &x in xs.iter() {
                    let nx = self.null_deriv(x, prev, cls, bctx);
                    if nx == TERM_TOP {
                        return TERM_TOP;
                    }
                    if nx != TERM_BOT {
                        acc.push(nx);
                    }
                }
                self.mk_alt(&acc)
            }
            Term::Inter(xs) => {
                let mut acc = Vec::with_capacity(xs.len());
                for &x in xs.iter() {
                    let nx = self.null_deriv(x, prev, cls, bctx);
                    if nx == TERM_BOT {
                        return TERM_BOT;
                    }
                    if nx != TERM_TOP {
                        acc.push(nx);
                    }
                }
                self.mk_inter(&acc)
            }
            Term::Not(a) => {
                let da = self.deriv(a, prev, cls, bctx);
                self.mk_not(da)
            }
            Term::Loop { body, min, .. } => {
                if min == 0 {
                    TERM_TOP
                } else {
                    self.null_deriv(body, prev, cls, bctx)
                }
            }
            Term::AndSuffix(cond, main) => {
                let dc = self.deriv(cond, prev, cls, bctx);
                if dc == TERM_BOT {
                    return TERM_BOT;
                }
                let nm = self.null_deriv(main, prev, cls, bctx);
                self.mk_inter(&[dc, nm])
            }
        }
    }

    /// Symbolic Brzozowski / RE# derivative `δ(id, prev, cls)` consuming 1 byte of minterm `cls`.
    fn deriv(&mut self, id: TermId, prev: PrevCtx, cls: usize, bctx: u8) -> TermId {
        if self.overflowed {
            return TERM_BOT;
        }
        match self.get(id).clone() {
            Term::Bot
            | Term::Eps
            | Term::AnchorStart { .. }
            | Term::AnchorEnd { .. }
            | Term::WordBoundary { .. }
            | Term::Lookahead { .. }
            | Term::LookbehindSingle { .. } => TERM_BOT,
            Term::Top => TERM_TOP,
            Term::Pred(mask) => {
                if ((mask >> cls) & 1) != 0 {
                    TERM_EPS
                } else {
                    TERM_BOT
                }
            }
            Term::Seq(a, b) => {
                let da = self.deriv(a, prev, cls, bctx);
                let left = self.mk_seq(da, b);
                if left == TERM_TOP {
                    return TERM_TOP;
                }
                let na = self.null_deriv(a, prev, cls, bctx);
                if na == TERM_BOT {
                    return left;
                }
                let db = self.deriv(b, prev, cls, bctx);
                let right = self.mk_and_suffix(na, db);
                self.mk_alt(&[left, right])
            }
            Term::Alt(xs) => {
                let mut acc = Vec::with_capacity(xs.len());
                for &x in xs.iter() {
                    let dx = self.deriv(x, prev, cls, bctx);
                    if dx == TERM_TOP {
                        return TERM_TOP;
                    }
                    if dx != TERM_BOT {
                        acc.push(dx);
                    }
                }
                self.mk_alt(&acc)
            }
            Term::Inter(xs) => {
                let mut acc = Vec::with_capacity(xs.len());
                for &x in xs.iter() {
                    let dx = self.deriv(x, prev, cls, bctx);
                    if dx == TERM_BOT {
                        return TERM_BOT;
                    }
                    if dx != TERM_TOP {
                        acc.push(dx);
                    }
                }
                self.mk_inter(&acc)
            }
            Term::Not(a) => {
                let da = self.deriv(a, prev, cls, bctx);
                self.mk_not(da)
            }
            Term::Star(body) => {
                let db = self.deriv(body, prev, cls, bctx);
                if db == TERM_BOT {
                    return TERM_BOT;
                }
                self.mk_seq(db, id)
            }
            Term::Loop { body, min, max } => {
                if min >= 1 {
                    let rest = self.mk_loop(body, min - 1, max.map(|m| m - 1));
                    let seq = self.mk_seq(body, rest);
                    self.deriv(seq, prev, cls, bctx)
                } else {
                    // min == 0, max is Some(k >= 1)
                    let db = self.deriv(body, prev, cls, bctx);
                    if db == TERM_BOT {
                        return TERM_BOT;
                    }
                    let rest = self.mk_loop(body, 0, max.map(|m| m - 1));
                    self.mk_seq(db, rest)
                }
            }
            Term::AndSuffix(cond, main) => {
                let dc = self.deriv(cond, prev, cls, bctx);
                if dc == TERM_BOT {
                    return TERM_BOT;
                }
                let dm = self.deriv(main, prev, cls, bctx);
                self.mk_and_suffix(dc, dm)
            }
        }
    }
}

// ---------- AST -> RE# Term Compiler ----------

struct AstStats {
    nodes: usize,
    has_anc_start: bool,
    has_ml: bool,
    has_wb: bool,
    too_complex: bool,
    seen_sets: FxHashSet<[u64; 2]>,
    sets: Vec<AsciiSet>,
    lb_sets: Vec<AsciiSet>,
}

impl AstStats {
    #[inline]
    fn push_set(&mut self, s: AsciiSet) {
        if !s.is_empty() && !s.is_all() && self.seen_sets.insert(s.0) {
            self.sets.push(s);
        }
    }
}

fn scan_ast_for_dfa(node: &Node, flags: Flags3, uni: bool, v_mode: bool, st: &mut AstStats) {
    if st.too_complex {
        return;
    }
    st.nodes += 1;
    if st.nodes > MAX_AST_NODES_FOR_DFA {
        st.too_complex = true;
        return;
    }
    let (ic, ml, dot_all) = flags;
    match node {
        Node::Empty => {}
        Node::Char(c) => st.push_set(AsciiSet::from_char(*c, ic, uni)),
        Node::Dot => st.push_set(AsciiSet::from_dot(dot_all)),
        Node::CharClass(cc) => st.push_set(AsciiSet::from_char_class(cc, ic, uni, v_mode)),
        Node::BuiltinClass(it) => st.push_set(AsciiSet::from_class_item(*it, ic, uni, v_mode)),
        Node::VClass(expr) => match eval_vclass_ascii(expr, ic) {
            Some(s) => st.push_set(s),
            None => st.too_complex = true,
        },
        Node::AnchorStart => {
            if ml {
                st.has_ml = true;
            } else {
                st.has_anc_start = true;
            }
        }
        Node::AnchorEnd => {
            if ml {
                st.has_ml = true;
            }
        }
        Node::WordBoundary(_) => {
            st.has_wb = true;
        }
        Node::Group { body, .. } => scan_ast_for_dfa(body, flags, uni, v_mode, st),
        Node::ModifierGroup {
            set_ic,
            set_ml,
            set_dot_all,
            body,
        } => scan_ast_for_dfa(
            body,
            (
                set_ic.unwrap_or(ic),
                set_ml.unwrap_or(ml),
                set_dot_all.unwrap_or(dot_all),
            ),
            uni,
            v_mode,
            st,
        ),
        Node::Seq(xs) | Node::Alt(xs) => {
            for x in xs {
                scan_ast_for_dfa(x, flags, uni, v_mode, st);
            }
        }
        Node::Repeat {
            body, min, max, ..
        } => {
            if *min > MAX_FINITE_REPEAT_FOR_DFA
                || max.is_some_and(|m| m > MAX_FINITE_REPEAT_FOR_DFA)
            {
                st.too_complex = true;
                return;
            }
            scan_ast_for_dfa(body, flags, uni, v_mode, st);
        }
        Node::Lookaround {
            lookbehind: false,
            body,
            ..
        } => {
            scan_ast_for_dfa(body, flags, uni, v_mode, st);
        }
        Node::Lookaround {
            lookbehind: true,
            body,
            ..
        } => {
            if let Some(s) = single_byte_lookbehind_set(body, flags, uni, v_mode) {
                if !s.is_empty() {
                    st.push_set(s);
                    if !st.lb_sets.contains(&s) {
                        if st.lb_sets.len() >= MAX_LB_SETS {
                            st.too_complex = true;
                        } else {
                            st.lb_sets.push(s);
                        }
                    }
                }
            } else {
                st.too_complex = true;
            }
        }
        Node::Backref(_)
        | Node::MultiBackref(_)
        | Node::DecimalEscape(_, _)
        | Node::NamedBackref(_) => {
            st.too_complex = true;
        }
    }
}

fn compile_ast_to_term(
    node: &Node,
    flags: Flags3,
    uni: bool,
    v_mode: bool,
    minterms: &MintermTable,
    arena: &mut TermArena,
) -> TermId {
    let (ic, ml, dot_all) = flags;
    match node {
        Node::Empty => TERM_EPS,
        Node::Char(c) => arena.mk_pred(minterms.encode_set(AsciiSet::from_char(*c, ic, uni))),
        Node::Dot => arena.mk_pred(minterms.encode_set(AsciiSet::from_dot(dot_all))),
        Node::CharClass(cc) => {
            arena.mk_pred(minterms.encode_set(AsciiSet::from_char_class(cc, ic, uni, v_mode)))
        }
        Node::BuiltinClass(it) => {
            arena.mk_pred(minterms.encode_set(AsciiSet::from_class_item(*it, ic, uni, v_mode)))
        }
        Node::VClass(expr) => {
            let s = eval_vclass_ascii(expr, ic).unwrap_or(AsciiSet::EMPTY);
            arena.mk_pred(minterms.encode_set(s))
        }
        Node::AnchorStart => arena.intern_raw(Term::AnchorStart { ml }),
        Node::AnchorEnd => arena.intern_raw(Term::AnchorEnd { ml }),
        Node::WordBoundary(neg) => arena.intern_raw(Term::WordBoundary { neg: *neg }),
        Node::Group { body, .. } => compile_ast_to_term(body, flags, uni, v_mode, minterms, arena),
        Node::ModifierGroup {
            set_ic,
            set_ml,
            set_dot_all,
            body,
        } => compile_ast_to_term(
            body,
            (
                set_ic.unwrap_or(ic),
                set_ml.unwrap_or(ml),
                set_dot_all.unwrap_or(dot_all),
            ),
            uni,
            v_mode,
            minterms,
            arena,
        ),
        Node::Seq(xs) => {
            let mut cur = TERM_EPS;
            for x in xs.iter().rev() {
                let tx = compile_ast_to_term(x, flags, uni, v_mode, minterms, arena);
                cur = arena.mk_seq(tx, cur);
            }
            cur
        }
        Node::Alt(xs) => {
            let mut parts = Vec::with_capacity(xs.len());
            for x in xs {
                parts.push(compile_ast_to_term(x, flags, uni, v_mode, minterms, arena));
            }
            arena.mk_alt(&parts)
        }
        Node::Repeat {
            body, min, max, ..
        } => {
            if *max == Some(0) {
                return TERM_EPS;
            }
            let tb = compile_ast_to_term(body, flags, uni, v_mode, minterms, arena);
            arena.mk_loop(tb, *min as u32, max.map(|m| m as u32))
        }
        Node::Lookaround {
            positive,
            lookbehind: false,
            body,
        } => {
            let tb = compile_ast_to_term(body, flags, uni, v_mode, minterms, arena);
            arena.intern_raw(Term::Lookahead {
                positive: *positive,
                body: tb,
            })
        }
        Node::Lookaround {
            positive,
            lookbehind: true,
            body,
        } => {
            if let Some(s) = single_byte_lookbehind_set(body, flags, uni, v_mode) {
                if s.is_empty() {
                    if *positive { TERM_BOT } else { TERM_EPS }
                } else if let Some(lb_bit) = minterms.lb_bit_for(s) {
                    arena.intern_raw(Term::LookbehindSingle {
                        positive: *positive,
                        lb_bit,
                    })
                } else {
                    TERM_BOT
                }
            } else {
                TERM_BOT
            }
        }
        _ => TERM_BOT,
    }
}

// ============================================================================
// Lazy DFA Runtime
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DfaMode {
    /// `^...$` (`!ml`): exact `Matched(0, len)` or `NoMatch` (supports lookaheads!).
    FullAnchored,
    /// `min_len == max_len`: exact `Matched(s, s + k)` or `NoMatch` (supports lookaheads!).
    FixedLen(usize),
    /// `...$` (`!ml`, not `^`): exact `Matched(s, len)` or `NoMatch` (supports lookaheads!).
    SuffixAnchored,
    /// `!has_lookahead && is_unambiguous_greedy`: exact `Matched(s, end)` or `NoMatch`.
    ExactEnd,
    /// Existence / `NoMatch`-only RE# DFA (any non-backref pattern, even with lazy quantifiers,
    /// captures, and lookaheads).
    NoMatchOnly,
}

struct LazyDfa {
    mode: DfaMode,
    arena: TermArena,
    /// Root term for anchored execution at a candidate start `s`:
    /// - `FullAnchored` / `SuffixAnchored` / `ExactEnd`: `root`
    /// - `FixedLen` / `NoMatchOnly`: `Seq(root, TOP)`
    anchored_root: TermId,
    /// Root term for unanchored whole-string existence scan `Seq(TOP, Seq(root, TOP))`.
    unanchored_root: TermId,
    /// Flat transition table: `trans[state * stride + cls]`.
    trans: Vec<u16>,
    accept_eof: Vec<bool>,
    /// 4-bit mask indexed by `class_before_ctx` (used by `ExactEnd`).
    accept_non_eof_mask: Vec<u8>,
    state_keys: Vec<(TermId, PrevCtx)>,
    key_to_state: FxHashMap<(TermId, PrevCtx), u16>,
    init_anchored: [u16; 128],
    init_unanchored: [u16; 128],
    stride: usize,
    overflowed: bool,
    mode_c_hits: u32,
    mode_c_misses: u32,
}

impl LazyDfa {
    fn new(
        mode: DfaMode,
        mut arena: TermArena,
        root: TermId,
        num_classes: usize,
    ) -> Self {
        let anchored_root = match mode {
            DfaMode::FullAnchored | DfaMode::SuffixAnchored | DfaMode::ExactEnd => root,
            DfaMode::FixedLen(_) | DfaMode::NoMatchOnly => arena.mk_seq(root, TERM_TOP),
        };
        let root_top = match mode {
            DfaMode::FullAnchored | DfaMode::SuffixAnchored => root,
            _ => arena.mk_seq(root, TERM_TOP),
        };
        let unanchored_root = arena.mk_seq(TERM_TOP, root_top);

        let stride = num_classes;
        let mut trans = Vec::with_capacity(stride * 16);
        // State 0 = STATE_DEAD (all transitions self-loop to STATE_DEAD)
        trans.resize(stride, STATE_DEAD);
        // State 1 = STATE_MATCH_TOP (all transitions self-loop to STATE_MATCH_TOP)
        trans.resize(stride * 2, STATE_MATCH_TOP);

        let accept_eof = vec![false, true];
        let accept_non_eof_mask = vec![0u8, 0x0Fu8];
        let state_keys = vec![(TERM_BOT, PrevCtx(0)), (TERM_TOP, PrevCtx(0))];

        let mut dfa = Self {
            mode,
            arena,
            anchored_root,
            unanchored_root,
            trans,
            accept_eof,
            accept_non_eof_mask,
            state_keys,
            key_to_state: FxHashMap::default(),
            init_anchored: [STATE_UNKNOWN; 128],
            init_unanchored: [STATE_UNKNOWN; 128],
            stride,
            overflowed: false,
            mode_c_hits: 0,
            mode_c_misses: 0,
        };
        if dfa.arena.overflowed {
            dfa.overflowed = true;
        }
        dfa
    }

    fn intern_state(&mut self, term: TermId, prev: PrevCtx) -> u16 {
        if self.overflowed || self.arena.overflowed {
            self.overflowed = true;
            return STATE_OVERFLOW;
        }
        if term == TERM_BOT {
            return STATE_DEAD;
        }
        if term == TERM_TOP {
            return STATE_MATCH_TOP;
        }
        let key = (term, prev);
        if let Some(&sid) = self.key_to_state.get(&key) {
            return sid;
        }
        let sid_usize = self.state_keys.len();
        if sid_usize >= MAX_DFA_STATES {
            self.overflowed = true;
            return STATE_OVERFLOW;
        }
        let sid = sid_usize as u16;
        self.state_keys.push(key);
        self.key_to_state.insert(key, sid);
        self.accept_eof.push(self.arena.null_eof(term, prev));
        let mask = if self.mode == DfaMode::ExactEnd {
            let mut m = 0u8;
            for bctx in 0u8..4 {
                let nl = (bctx & 1) != 0;
                let w = (bctx & 2) != 0;
                if self.arena.null_non_eof_pure(term, prev, nl, w) {
                    m |= 1u8 << bctx;
                }
            }
            m
        } else {
            0
        };
        self.accept_non_eof_mask.push(mask);
        let new_len = self.trans.len() + self.stride;
        self.trans.resize(new_len, STATE_UNKNOWN);
        sid
    }

    #[inline(always)]
    fn get_init_anchored(&mut self, prev: PrevCtx) -> u16 {
        let idx = (prev.0 & 127) as usize;
        let s = self.init_anchored[idx];
        if s != STATE_UNKNOWN {
            return s;
        }
        let sid = self.intern_state(self.anchored_root, prev);
        if sid != STATE_OVERFLOW {
            self.init_anchored[idx] = sid;
        }
        sid
    }

    #[inline(always)]
    fn get_init_unanchored(&mut self, prev: PrevCtx) -> u16 {
        let idx = (prev.0 & 127) as usize;
        let s = self.init_unanchored[idx];
        if s != STATE_UNKNOWN {
            return s;
        }
        let sid = self.intern_state(self.unanchored_root, prev);
        if sid != STATE_OVERFLOW {
            self.init_unanchored[idx] = sid;
        }
        sid
    }

    #[inline(always)]
    fn step(&mut self, state: u16, cls: usize, minterms: &MintermTable) -> u16 {
        let slot = (state as usize) * self.stride + cls;
        // SAFETY: `state < state_keys.len()`, `cls < stride`, `trans.len() == state_keys.len() * stride`.
        let cached = unsafe { *self.trans.get_unchecked(slot) };
        if cached != STATE_UNKNOWN {
            return cached;
        }
        self.compute_transition(state, cls, slot, minterms)
    }

    #[cold]
    fn compute_transition(
        &mut self,
        state: u16,
        cls: usize,
        slot: usize,
        minterms: &MintermTable,
    ) -> u16 {
        let (term, prev) = self.state_keys[state as usize];
        let bctx = minterms.class_before_ctx[cls];
        let next_term = self.arena.deriv(term, prev, cls, bctx);
        let next_prev = PrevCtx(minterms.class_next_ctx[cls]);
        let next_state = self.intern_state(next_term, next_prev);
        if next_state != STATE_OVERFLOW {
            self.trans[slot] = next_state;
        }
        next_state
    }

    /// Run `FullAnchored` / `SuffixAnchored` (must consume to `len` and accept at EOF).
    /// Returns `Some(true)` = match, `Some(false)` = no match, `None` = overflow/fallback.
    #[inline]
    fn run_to_eof(
        &mut self,
        bytes: &[u8],
        start: usize,
        minterms: &MintermTable,
        steps_out: &mut usize,
    ) -> Option<bool> {
        let prev = minterms.prev_ctx_at(bytes, start);
        let mut state = self.get_init_anchored(prev);
        if state == STATE_OVERFLOW {
            return None;
        }
        let len = bytes.len();
        let btc = &minterms.byte_to_class;
        let mut p = start;
        while p < len {
            let cls = btc[bytes[p] as usize] as usize;
            let next = self.step(state, cls, minterms);
            if next == STATE_DEAD {
                *steps_out += p - start + 1;
                return Some(false);
            }
            if next == STATE_OVERFLOW {
                return None;
            }
            state = next;
            p += 1;
        }
        *steps_out += len - start;
        Some(self.accept_eof[state as usize])
    }

    /// Run an existence DFA (`Seq(root, TOP)` anchored or `Seq(TOP, Seq(root, TOP))` unanchored).
    /// Early-exits on BOTH `STATE_MATCH_TOP` (proven match) and `STATE_DEAD` (proven no match).
    #[inline]
    fn run_existence(
        &mut self,
        bytes: &[u8],
        start: usize,
        anchored: bool,
        minterms: &MintermTable,
        steps_out: &mut usize,
    ) -> Option<bool> {
        let prev = minterms.prev_ctx_at(bytes, start);
        let mut state = if anchored {
            self.get_init_anchored(prev)
        } else {
            self.get_init_unanchored(prev)
        };
        if state == STATE_OVERFLOW {
            return None;
        }
        if state == STATE_MATCH_TOP {
            return Some(true);
        }
        if state == STATE_DEAD {
            return Some(false);
        }
        let len = bytes.len();
        let btc = &minterms.byte_to_class;
        let mut p = start;
        while p < len {
            let cls = btc[bytes[p] as usize] as usize;
            let next = self.step(state, cls, minterms);
            if next == STATE_MATCH_TOP {
                *steps_out += p - start + 1;
                return Some(true);
            }
            if next == STATE_DEAD {
                *steps_out += p - start + 1;
                return Some(false);
            }
            if next == STATE_OVERFLOW {
                return None;
            }
            state = next;
            p += 1;
        }
        *steps_out += len - start;
        Some(self.accept_eof[state as usize])
    }

    /// Run `ExactEnd` DFA from `start` returning `Some(Some(end))` = match, `Some(None)` = no match,
    /// `None` = overflow/fallback.
    #[inline]
    fn run_exact_end(
        &mut self,
        bytes: &[u8],
        start: usize,
        minterms: &MintermTable,
        steps_out: &mut usize,
    ) -> Option<Option<usize>> {
        let prev = minterms.prev_ctx_at(bytes, start);
        let mut state = self.get_init_anchored(prev);
        if state == STATE_OVERFLOW {
            return None;
        }
        let len = bytes.len();
        let btc = &minterms.byte_to_class;
        let cbc = &minterms.class_before_ctx;
        let mut last_end: Option<usize> = None;
        let mut p = start;
        while p < len {
            let cls = btc[bytes[p] as usize] as usize;
            let bctx = cbc[cls];
            if (self.accept_non_eof_mask[state as usize] & (1u8 << bctx)) != 0 {
                last_end = Some(p);
            }
            let next = self.step(state, cls, minterms);
            if next == STATE_DEAD {
                *steps_out += p - start + 1;
                return Some(last_end);
            }
            if next == STATE_OVERFLOW {
                return None;
            }
            state = next;
            p += 1;
        }
        *steps_out += len - start;
        if self.accept_eof[state as usize] {
            last_end = Some(len);
        }
        Some(last_end)
    }
}

// ============================================================================
// Prefilter & Top-Level `ReSharpEngine`
// ============================================================================

struct Prefilter {
    anchored_start: bool,
    anchored_end: bool,
    min_len: usize,
    max_len: Option<usize>,
    can_match_empty: bool,
    empty_only_at_eof: bool,
    first_set: Option<SimdAsciiSet>,
    literal_prefix: Option<SimdLiteral>,
    required: RequiredFactor,
}

impl Prefilter {
    /// Quick O(1) / SIMD rejection check before running DFA or falling back.
    /// Returns `None` ONLY when mathematically guaranteed that no match exists in `bytes[start_pos..]`.
    /// Returns `Some(first_cand)` with the first candidate start position `>= start_pos` so the
    /// caller does not repeat the initial SIMD scan!
    #[inline(always)]
    fn quick_check(
        &self,
        bytes: &[u8],
        start_pos: usize,
        sticky: bool,
        check_req: bool,
        cpu: CpuFeatures,
    ) -> Option<usize> {
        let len = bytes.len();
        if start_pos > len {
            return None;
        }
        if self.anchored_start && start_pos != 0 {
            return None;
        }
        let rem = len - start_pos;
        if rem < self.min_len {
            return None;
        }
        if (self.anchored_start || sticky) && self.anchored_end {
            if let Some(mx) = self.max_len {
                if rem > mx {
                    return None;
                }
            }
        }
        let first_cand = if self.anchored_start || sticky {
            if (!self.can_match_empty || self.empty_only_at_eof) && start_pos < len {
                if let Some(ref lit) = self.literal_prefix {
                    if !lit.matches_at(bytes, start_pos) {
                        return None;
                    }
                } else if let Some(ref fset) = self.first_set {
                    if !fset.contains(bytes[start_pos]) {
                        return None;
                    }
                }
            }
            start_pos
        } else if !self.can_match_empty {
            if let Some(ref lit) = self.literal_prefix {
                let rel = lit.find_first(&bytes[start_pos..], cpu)?;
                let cand = start_pos + rel;
                if len - cand < self.min_len {
                    return None;
                }
                cand
            } else if let Some(ref fset) = self.first_set {
                let rel = fset.find_first(&bytes[start_pos..], cpu)?;
                let cand = start_pos + rel;
                if len - cand < self.min_len {
                    return None;
                }
                cand
            } else {
                start_pos
            }
        } else {
            start_pos
        };
        if check_req && !self.check_required(bytes, first_cand, cpu) {
            return None;
        }
        Some(first_cand)
    }

    #[inline(always)]
    fn check_required(&self, bytes: &[u8], start_pos: usize, cpu: CpuFeatures) -> bool {
        match &self.required {
            RequiredFactor::None => true,
            RequiredFactor::Byte { b, min_off } => {
                let off = start_pos.saturating_add(*min_off);
                off < bytes.len() && simd_memchr(&bytes[off..], *b, cpu).is_some()
            }
            RequiredFactor::Set { set, min_off } => {
                let off = start_pos.saturating_add(*min_off);
                off < bytes.len() && set.find_first(&bytes[off..], cpu).is_some()
            }
            RequiredFactor::Literal { lit, min_off } => {
                let off = start_pos.saturating_add(*min_off);
                off < bytes.len() && lit.find_first(&bytes[off..], cpu).is_some()
            }
            RequiredFactor::TwoOrdered {
                first,
                min_off,
                second_set,
            } => {
                let off = start_pos.saturating_add(*min_off);
                if off >= bytes.len() {
                    return false;
                }
                let Some(rel) = simd_memchr(&bytes[off..], *first, cpu) else {
                    return false;
                };
                let after = off + rel + 1;
                after < bytes.len() && second_set.find_first(&bytes[after..], cpu).is_some()
            }
            RequiredFactor::LinePrefix {
                anchor_byte,
                min_off,
                first_only,
                opt_byte,
                max_opt,
                next_set,
                run_to_eol,
            } => {
                let len = bytes.len();
                if *first_only {
                    let Some(rel) = simd_memchr(&bytes[start_pos..], *anchor_byte, cpu) else {
                        return false;
                    };
                    if rel < *min_off {
                        return false;
                    }
                    let mut q = start_pos + rel + 1;
                    let max_q = len.min(q + (*max_opt as usize));
                    while q < max_q && bytes[q] == *opt_byte {
                        q += 1;
                    }
                    if q >= len || !next_set.contains(bytes[q]) {
                        return false;
                    }
                    if *run_to_eol {
                        let ch = bytes[q];
                        while q < len && bytes[q] == ch {
                            q += 1;
                        }
                        while q < len && (bytes[q] == b' ' || bytes[q] == b'\t') {
                            q += 1;
                        }
                        return q == len || bytes[q] == b'\n';
                    }
                    return true;
                }
                let mut search = start_pos.saturating_add(*min_off);
                while search < len {
                    let Some(rel) = simd_memchr(&bytes[search..], *anchor_byte, cpu) else {
                        return false;
                    };
                    let hit = search + rel;
                    let mut q = hit + 1;
                    let max_q = len.min(q + (*max_opt as usize));
                    while q < max_q && bytes[q] == *opt_byte {
                        q += 1;
                    }
                    if q < len && next_set.contains(bytes[q]) {
                        if !*run_to_eol {
                            return true;
                        }
                        let ch = bytes[q];
                        while q < len && bytes[q] == ch {
                            q += 1;
                        }
                        while q < len && (bytes[q] == b' ' || bytes[q] == b'\t') {
                            q += 1;
                        }
                        if q == len || bytes[q] == b'\n' {
                            return true;
                        }
                    }
                    search = hit + 1;
                }
                false
            }
        }
    }

    /// Find the next candidate start position `>= pos` (when `!sticky && !anchored_start`).
    #[inline(always)]
    fn next_candidate(&self, bytes: &[u8], pos: usize, cpu: CpuFeatures) -> Option<usize> {
        let len = bytes.len();
        if pos > len || len - pos < self.min_len {
            return None;
        }
        if self.can_match_empty {
            return Some(pos);
        }
        if let Some(ref lit) = self.literal_prefix {
            let rel = lit.find_first(&bytes[pos..], cpu)?;
            let cand = pos + rel;
            return if len - cand >= self.min_len {
                Some(cand)
            } else {
                None
            };
        }
        if let Some(ref fset) = self.first_set {
            let rel = fset.find_first(&bytes[pos..], cpu)?;
            let cand = pos + rel;
            return if len - cand >= self.min_len {
                Some(cand)
            } else {
                None
            };
        }
        Some(pos)
    }
}

/// Pre-compiled, immutable flat DFA with ZERO `RefCell`, ZERO `STATE_UNKNOWN`, ZERO
/// `STATE_OVERFLOW`, and power-of-2 pre-multiplied state offsets (ZERO multiplies in the hot loop!).
struct FrozenDfa {
    mode: DfaMode,
    /// Transition table indexed by `st_off | cls`, storing pre-shifted `next_state_id << shift`.
    /// State 0 (`0`) = `STATE_DEAD` (self-loops to `0`); State 1 (`1 << shift`) = `STATE_MATCH_TOP`.
    trans: Box<[u16]>,
    accept_eof: Box<[bool]>,
    accept_non_eof: Box<[bool]>,
    /// Pre-shifted initial state offset (`state_id << shift`) at `start == 0`.
    init_at_0: u16,
    /// Pre-shifted initial state offset (`state_id << shift`) at `start > 0`.
    init_after_0: u16,
    shift: u8,
}

impl FrozenDfa {
    /// Attempt to eagerly materialize all reachable anchored states into an immutable `FrozenDfa`.
    /// Only applies when `ctx_mask <= CTX_AT_START` (no multiline `^`/`$` and no `\b`/`\B`) and
    /// state/transition counts fit within compact L1-friendly bounds.
    fn try_freeze(
        lazy: &mut LazyDfa,
        minterms: &MintermTable,
        anchored_start: bool,
    ) -> Option<Self> {
        if lazy.overflowed || minterms.ctx_mask > CTX_AT_START {
            return None;
        }
        let is_no_match_only = lazy.mode == DfaMode::NoMatchOnly;
        if is_no_match_only && !anchored_start {
            return None;
        }
        let stride = lazy.stride;
        let stride_pow2 = stride.next_power_of_two();
        let shift = stride_pow2.trailing_zeros() as u8;
        let max_states = if is_no_match_only {
            MAX_FROZEN_NOMATCH_STATES
        } else {
            MAX_FROZEN_STATES
        };
        let max_trans = if is_no_match_only {
            MAX_FROZEN_NOMATCH_TRANS
        } else {
            MAX_FROZEN_TRANS
        };
        if lazy.state_keys.len() > max_states || lazy.state_keys.len() * stride_pow2 > max_trans {
            return None;
        }
        let init_at_0_raw = lazy.get_init_anchored(PrevCtx(minterms.ctx_mask & CTX_AT_START));
        let init_after_0_raw = if anchored_start {
            STATE_DEAD
        } else {
            lazy.get_init_anchored(PrevCtx(0))
        };
        if init_at_0_raw == STATE_OVERFLOW || init_after_0_raw == STATE_OVERFLOW {
            return None;
        }
        let mut queue: Vec<u16> = Vec::with_capacity(32);
        let mut queued = vec![false; max_states + 1];
        for s in [init_at_0_raw, init_after_0_raw] {
            if s >= 2 {
                if (s as usize) > max_states {
                    return None;
                }
                if !queued[s as usize] {
                    queued[s as usize] = true;
                    queue.push(s);
                }
            }
        }
        let mut qi = 0usize;
        while qi < queue.len() {
            let st = queue[qi];
            qi += 1;
            for cls in 0..stride {
                let next = lazy.step(st, cls, minterms);
                if next == STATE_OVERFLOW
                    || lazy.state_keys.len() > max_states
                    || lazy.state_keys.len() * stride_pow2 > max_trans
                {
                    return None;
                }
                if next >= 2 && !queued[next as usize] {
                    queued[next as usize] = true;
                    queue.push(next);
                }
            }
        }
        let num_states = lazy.state_keys.len();
        if num_states * stride_pow2 > max_trans || num_states * stride_pow2 > u16::MAX as usize {
            return None;
        }
        let mut trans = vec![0u16; num_states * stride_pow2];
        for s in 0..num_states {
            let dst_base = s << shift;
            let src_base = s * stride;
            for cls in 0..stride {
                let next = lazy.trans[src_base + cls];
                let shifted = if next == STATE_UNKNOWN || next == STATE_OVERFLOW {
                    0u16
                } else {
                    next << shift
                };
                trans[dst_base | cls] = shifted;
            }
        }
        let accept_non_eof: Vec<bool> = lazy
            .accept_non_eof_mask
            .iter()
            .map(|&m| m != 0)
            .collect();
        Some(Self {
            mode: lazy.mode,
            trans: trans.into_boxed_slice(),
            accept_eof: lazy.accept_eof.clone().into_boxed_slice(),
            accept_non_eof: accept_non_eof.into_boxed_slice(),
            init_at_0: init_at_0_raw << shift,
            init_after_0: init_after_0_raw << shift,
            shift,
        })
    }

    #[inline(always)]
    fn run_to_eof(&self, bytes: &[u8], start: usize, btc: &[u8; 256], steps_out: &mut usize) -> bool {
        let mut st = if start == 0 {
            self.init_at_0
        } else {
            self.init_after_0
        } as usize;
        let len = bytes.len();
        let ptr = bytes.as_ptr();
        let trans = self.trans.as_ptr();
        let mut p = start;
        // 4x unrolled zero-multiply loop: `st == 0` (STATE_DEAD) is self-looping so checking once
        // every 4 bytes is 100% exact!
        while p + 4 <= len {
            // SAFETY: `p + 4 <= len`, `bytes[k] < 256`, `btc[b] < stride <= stride_pow2`, and every
            // reachable pre-shifted state in `trans` satisfies `(st | cls) < self.trans.len()`.
            unsafe {
                let c0 = *btc.get_unchecked(*ptr.add(p) as usize) as usize;
                st = *trans.add(st | c0) as usize;
                let c1 = *btc.get_unchecked(*ptr.add(p + 1) as usize) as usize;
                st = *trans.add(st | c1) as usize;
                let c2 = *btc.get_unchecked(*ptr.add(p + 2) as usize) as usize;
                st = *trans.add(st | c2) as usize;
                let c3 = *btc.get_unchecked(*ptr.add(p + 3) as usize) as usize;
                st = *trans.add(st | c3) as usize;
            }
            if st == 0 {
                *steps_out += p + 4 - start;
                return false;
            }
            p += 4;
        }
        while p < len {
            unsafe {
                let cls = *btc.get_unchecked(*ptr.add(p) as usize) as usize;
                st = *trans.add(st | cls) as usize;
            }
            if st == 0 {
                *steps_out += p - start + 1;
                return false;
            }
            p += 1;
        }
        *steps_out += len - start;
        unsafe { *self.accept_eof.get_unchecked(st >> self.shift) }
    }

    #[inline(always)]
    fn run_existence(
        &self,
        bytes: &[u8],
        start: usize,
        btc: &[u8; 256],
        steps_out: &mut usize,
    ) -> bool {
        let mut st = if start == 0 {
            self.init_at_0
        } else {
            self.init_after_0
        } as usize;
        let match_top = 1usize << self.shift;
        if st <= match_top {
            return st != 0;
        }
        let len = bytes.len();
        let ptr = bytes.as_ptr();
        let trans = self.trans.as_ptr();
        let mut p = start;
        // 4x unrolled zero-multiply loop: BOTH `0` (STATE_DEAD) and `match_top` (STATE_MATCH_TOP)
        // are absorbing self-loop states, so `st <= match_top` handles both in 1 branch!
        while p + 4 <= len {
            unsafe {
                let c0 = *btc.get_unchecked(*ptr.add(p) as usize) as usize;
                st = *trans.add(st | c0) as usize;
                let c1 = *btc.get_unchecked(*ptr.add(p + 1) as usize) as usize;
                st = *trans.add(st | c1) as usize;
                let c2 = *btc.get_unchecked(*ptr.add(p + 2) as usize) as usize;
                st = *trans.add(st | c2) as usize;
                let c3 = *btc.get_unchecked(*ptr.add(p + 3) as usize) as usize;
                st = *trans.add(st | c3) as usize;
            }
            if st <= match_top {
                *steps_out += p + 4 - start;
                return st != 0;
            }
            p += 4;
        }
        while p < len {
            unsafe {
                let cls = *btc.get_unchecked(*ptr.add(p) as usize) as usize;
                st = *trans.add(st | cls) as usize;
            }
            if st <= match_top {
                *steps_out += p - start + 1;
                return st != 0;
            }
            p += 1;
        }
        *steps_out += len - start;
        unsafe { *self.accept_eof.get_unchecked(st >> self.shift) }
    }

    #[inline(always)]
    fn run_exact_end(
        &self,
        bytes: &[u8],
        start: usize,
        btc: &[u8; 256],
        steps_out: &mut usize,
    ) -> Option<usize> {
        let mut st = if start == 0 {
            self.init_at_0
        } else {
            self.init_after_0
        } as usize;
        let len = bytes.len();
        let shift = self.shift;
        let ptr = bytes.as_ptr();
        let trans = self.trans.as_ptr();
        let mut last_end = None;
        let mut p = start;
        while p < len {
            if unsafe { *self.accept_non_eof.get_unchecked(st >> shift) } {
                last_end = Some(p);
            }
            unsafe {
                let cls = *btc.get_unchecked(*ptr.add(p) as usize) as usize;
                st = *trans.add(st | cls) as usize;
            }
            if st == 0 {
                *steps_out += p - start + 1;
                return last_end;
            }
            p += 1;
        }
        *steps_out += len - start;
        if unsafe { *self.accept_eof.get_unchecked(st >> shift) } {
            last_end = Some(len);
        }
        last_end
    }
}

/// Defer eager `FrozenDfa::try_freeze` BFS until a regex's DFA has actually executed this many
/// times. Keeps 100% O(n) linear-time `LazyDfa` anti-ReDoS protection from call #1 while
/// eliminating ~15-20% cold-start DFA-freezing overhead on unused/one-shot `new RegExp(...)` calls!
const LAZY_FREEZE_THRESHOLD: u8 = 4;

struct CompiledDfa {
    minterms: MintermTable,
    mode: DfaMode,
    anchored_start: bool,
    freeze_eligible: bool,
    lazy_hits: std::cell::Cell<u8>,
    frozen: std::cell::OnceCell<Option<FrozenDfa>>,
    lazy: RefCell<LazyDfa>,
}

impl CompiledDfa {
    #[inline(always)]
    fn get_or_maybe_freeze(&self) -> Option<&FrozenDfa> {
        if let Some(opt) = self.frozen.get() {
            return opt.as_ref();
        }
        if !self.freeze_eligible {
            return None;
        }
        let hits = self.lazy_hits.get();
        if hits < LAZY_FREEZE_THRESHOLD {
            self.lazy_hits.set(hits + 1);
            return None;
        }
        self.freeze_cold()
    }

    #[cold]
    #[inline(never)]
    fn freeze_cold(&self) -> Option<&FrozenDfa> {
        let frozen = match self.lazy.try_borrow_mut() {
            Ok(mut lazy) => FrozenDfa::try_freeze(&mut lazy, &self.minterms, self.anchored_start),
            Err(_) => return None,
        };
        let _ = self.frozen.set(frozen);
        self.frozen.get().and_then(|o| o.as_ref())
    }
}

struct ReSharpInner {
    cpu: CpuFeatures,
    num_captures: usize,
    caps_always_none: bool,
    cap0_whole_match: bool,
    use_mode_c_on_exec: bool,
    is_frozen_full_anchored: bool,
    dfa_is_no_match_only: bool,
    /// Consecutive Mode-C `Matched` outcomes on `!can_emit` / `NoMatchOnly` calls (saturates at 8);
    /// skips redundant DFA double-scans on high-hit patterns like `marked` `inline.text` & `_backpedal`,
    /// resetting immediately on any non-match (preserving 100% anti-ReDoS protection).
    mode_c_match_streak: std::cell::Cell<u8>,
    mode_c_hits: std::cell::Cell<u32>,
    mode_c_misses: std::cell::Cell<u32>,
    kernel: FastKernel,
    prefilter: Prefilter,
    dfa: Option<CompiledDfa>,
}

/// Compiled `RE#` symbolic-derivative / lazy-DFA + SIMD engine attached to `CompiledRegexInner`.
/// Boxed so `Option<ReSharpEngine>` occupies only 8 bytes (null-pointer niche) inside `CompiledRegexInner`.
pub(crate) struct ReSharpEngine(Box<ReSharpInner>);

impl ReSharpEngine {
    /// Attempt to compile an ECMA-262 RegExp AST into a linear-time `ReSharpEngine`.
    /// Returns `None` if lookbehind / `v`-strings are present, or for anchored deterministic
    /// multi-capture patterns where `regexp.rs`'s `LinearDetOp` already executes in 1 straight pass.
    pub(crate) fn try_compile(
        ast: &Node,
        flags: RegExpFlags,
        num_captures: usize,
    ) -> Option<Self> {
        let cpu = CpuFeatures::detect();
        let init_flags = (flags.ignore_case, flags.multiline, flags.dot_all);
        let uni = flags.unicode || flags.unicode_sets;
        let v_mode = flags.unicode_sets;

        let summary = summarize_ast(ast, init_flags, uni, v_mode);
        if summary.has_complex_lookbehind || summary.has_v_strings {
            return None;
        }

        let caps_always_none =
            num_captures > 0 && all_caps_inside_neg_lookahead(ast, false);
        let cap0_whole_match = is_cap0_whole_match(ast, num_captures);

        let unambiguous = !summary.has_lookahead
            && !summary.has_backref
            && is_unambiguous_greedy(ast, init_flags, uni, v_mode, SimpleFollow::END);

        let can_emit_caps = num_captures == 0 || cap0_whole_match || caps_always_none;

        // Deterministic anchored full-string multi-capture patterns (like `LINE_RE`) are already
        // compiled to jump-free SWAR `LinearDetOp` superinstructions in `regexp.rs` — skip attaching
        // `ReSharpEngine` so `CompiledRegexInner` pays 0ns overhead on them!
        if !can_emit_caps
            && unambiguous
            && !summary.has_lookahead
            && !summary.has_backref
            && summary.anchored_start
            && summary.anchored_end
        {
            return None;
        }

        let kernel = try_build_fast_kernel(
            ast,
            init_flags,
            uni,
            v_mode,
            &summary,
            num_captures,
            cap0_whole_match,
        );

        let mut lit_buf = Vec::new();
        let mut lit_ic = None;
        if !summary.unsat && !summary.can_match_empty {
            extract_leading_literal(ast, init_flags, &mut lit_buf, &mut lit_ic);
        }
        let literal_prefix = if lit_buf.len() >= 2 {
            Some(SimdLiteral::new(lit_buf, lit_ic.unwrap_or(false)))
        } else {
            None
        };
        let first_set = if !summary.unsat
            && (!summary.can_match_empty || summary.empty_only_at_eof)
            && !summary.first_bytes.is_all()
            && !summary.first_bytes.is_empty()
        {
            Some(SimdAsciiSet::from_set(summary.first_bytes))
        } else {
            None
        };
        let mut required = if matches!(kernel, FastKernel::None) && !summary.unsat {
            build_required_factor(
                ast,
                init_flags,
                uni,
                v_mode,
                summary.anchored_start,
                first_set.is_some() || literal_prefix.is_some(),
            )
        } else {
            RequiredFactor::None
        };
        // Drop redundant `RequiredFactor::Set` at `min_off == 0` when `first_bytes` is already a subset.
        if let RequiredFactor::Set { ref set, min_off: 0 } = required {
            if first_set.is_some() && !summary.can_match_empty {
                let mut redundant = true;
                for b in 0u8..128 {
                    if summary.first_bytes.contains(b) && !set.contains(b) {
                        redundant = false;
                        break;
                    }
                }
                if redundant {
                    required = RequiredFactor::None;
                }
            }
        }

        let prefilter = Prefilter {
            anchored_start: summary.anchored_start,
            anchored_end: summary.anchored_end,
            min_len: if summary.unsat { usize::MAX } else { summary.min_len },
            max_len: summary.max_len,
            can_match_empty: summary.can_match_empty,
            empty_only_at_eof: summary.empty_only_at_eof,
            first_set,
            literal_prefix,
            required,
        };

        let use_mode_c_on_exec = summary.has_lookahead || !unambiguous;

        // Build RE# DFA (eagerly frozen immutable table for small DFAs, lazy DFA up to 2,048 states otherwise).
        let dfa = if matches!(kernel, FastKernel::None) && !summary.has_backref {
            let mut st = AstStats {
                nodes: 0,
                has_anc_start: false,
                has_ml: false,
                has_wb: false,
                too_complex: false,
                seen_sets: FxHashSet::default(),
                sets: Vec::new(),
                lb_sets: Vec::new(),
            };
            scan_ast_for_dfa(ast, init_flags, uni, v_mode, &mut st);
            if !st.too_complex {
                let minterms = MintermTable::build(
                    &st.sets,
                    st.has_anc_start,
                    st.has_ml,
                    st.has_wb,
                    &st.lb_sets,
                );
                let mut arena = TermArena::new(minterms.all_minterms_mask);
                let root = compile_ast_to_term(ast, init_flags, uni, v_mode, &minterms, &mut arena);
                if !arena.overflowed {
                    let mode = if summary.anchored_start && summary.anchored_end {
                        DfaMode::FullAnchored
                    } else if summary.max_len == Some(summary.min_len) {
                        DfaMode::FixedLen(summary.min_len)
                    } else if summary.anchored_end {
                        DfaMode::SuffixAnchored
                    } else if unambiguous {
                        DfaMode::ExactEnd
                    } else {
                        DfaMode::NoMatchOnly
                    };
                    let lazy = LazyDfa::new(mode, arena, root, minterms.num_classes);
                    let freeze_eligible = can_emit_caps
                        || (summary.anchored_start && mode == DfaMode::NoMatchOnly);
                    Some(CompiledDfa {
                        minterms,
                        mode,
                        anchored_start: summary.anchored_start,
                        freeze_eligible,
                        lazy_hits: std::cell::Cell::new(0),
                        frozen: std::cell::OnceCell::new(),
                        lazy: RefCell::new(lazy),
                    })
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let is_frozen_full_anchored = dfa
            .as_ref()
            .is_some_and(|d| d.mode == DfaMode::FullAnchored && d.freeze_eligible);
        let dfa_is_no_match_only = dfa.as_ref().is_some_and(|d| d.mode == DfaMode::NoMatchOnly);

        let has_useful_prefilter = prefilter.anchored_start
            || prefilter.min_len > 0
            || prefilter.first_set.is_some()
            || prefilter.literal_prefix.is_some()
            || !matches!(prefilter.required, RequiredFactor::None);

        if matches!(kernel, FastKernel::None) && dfa.is_none() && !has_useful_prefilter {
            return None;
        }

        Some(Self(Box::new(ReSharpInner {
            cpu,
            num_captures,
            caps_always_none,
            cap0_whole_match,
            use_mode_c_on_exec,
            is_frozen_full_anchored,
            dfa_is_no_match_only,
            mode_c_match_streak: std::cell::Cell::new(0),
            mode_c_hits: std::cell::Cell::new(0),
            mode_c_misses: std::cell::Cell::new(0),
            kernel,
            prefilter,
            dfa,
        })))
    }

    #[inline(always)]
    pub(crate) fn can_emit_exec_captures(&self) -> bool {
        self.0.can_emit_exec_captures()
    }

    #[inline(always)]
    pub(crate) fn has_fast_kernel(&self) -> bool {
        !matches!(self.0.kernel, FastKernel::None)
    }

    #[inline(always)]
    pub(crate) fn is_frozen_dfa(&self) -> bool {
        self.0.dfa.as_ref().is_some_and(|d| match d.frozen.get() {
            Some(opt) => opt.is_some(),
            None => d.freeze_eligible,
        })
    }

    #[inline(always)]
    pub(crate) fn is_no_match_only_dfa(&self) -> bool {
        self.0.dfa_is_no_match_only
    }

    #[inline(always)]
    pub(crate) fn notify_exec_no_match(&self) {
        if self.0.mode_c_match_streak.get() != 0 {
            self.0.mode_c_match_streak.set(0);
        }
    }

    #[inline(always)]
    pub(crate) fn notify_exec_match(&self) {
        let s = self.0.mode_c_match_streak.get();
        if s < 8 {
            self.0.mode_c_match_streak.set(s + 1);
        }
    }

    #[inline(always)]
    pub(crate) fn find_ascii_bounds(
        &self,
        bytes: &[u8],
        start_pos: usize,
        sticky: bool,
    ) -> ReSharpBoundsOutcome {
        self.0.find_ascii_bounds(bytes, start_pos, sticky)
    }

    #[inline(always)]
    pub(crate) fn has_line_prefix_required(&self) -> bool {
        matches!(self.0.prefilter.required, RequiredFactor::LinePrefix { .. })
    }

    #[inline(always)]
    pub(crate) fn line_prefix_rejects(&self, bytes: &[u8], start_pos: usize) -> bool {
        !self.0.prefilter.check_required(bytes, start_pos, self.0.cpu)
    }

    #[inline(always)]
    pub(crate) fn find_ascii_into(
        &self,
        bytes: &[u8],
        start_pos: usize,
        sticky: bool,
        out: &mut AsciiMatch,
    ) -> ReSharpExecOutcome {
        self.0.find_ascii_into(bytes, start_pos, sticky, out)
    }

    /// Hybrid `RE#` + JIT capture execution: when `RE#` cannot emit captures directly but has an
    /// exact SIMD DFA (`ExactEnd`/`FixedLen`/`SuffixAnchored`), returns `MatchedStart { start, end }`
    /// so the caller invokes the native x86-64 JIT anchored directly at `start` (zero outer scan!).
    #[inline(always)]
    pub(crate) fn find_ascii_hybrid(
        &self,
        bytes: &[u8],
        start_pos: usize,
        sticky: bool,
        out: &mut AsciiMatch,
    ) -> ReSharpHybridOutcome {
        self.0.find_ascii_hybrid(bytes, start_pos, sticky, out)
    }

    /// Zero-allocation hybrid `RE#` execution writing directly into caller-owned `[i32]` span slots.
    #[inline(always)]
    pub(crate) fn find_ascii_hybrid_spans(
        &self,
        bytes: &[u8],
        start_pos: usize,
        sticky: bool,
        caps_out: &mut [i32],
    ) -> ReSharpHybridOutcome {
        self.0.find_ascii_hybrid_spans(bytes, start_pos, sticky, caps_out)
    }

    /// Zero-init hybrid `RE#` execution writing directly into `MaybeUninit<[i32; 64]>` ONLY on
    /// `ReSharpHybridOutcome::Matched` (0 stack bytes touched on `NoMatch`/`Fallback`/`MatchedStart`).
    #[inline(always)]
    pub(crate) fn find_ascii_hybrid_spans_lazy(
        &self,
        bytes: &[u8],
        start_pos: usize,
        sticky: bool,
        caps_buf: &mut std::mem::MaybeUninit<[i32; 64]>,
    ) -> ReSharpHybridOutcome {
        self.0
            .find_ascii_hybrid_spans_lazy(bytes, start_pos, sticky, caps_buf)
    }
}

impl ReSharpInner {

    #[inline(always)]
    fn write_match_into_spans(&self, s: usize, e: usize, caps_out: &mut [i32]) {
        caps_out[0] = s as i32;
        caps_out[1] = e as i32;
        if self.num_captures == 0 {
            return;
        }
        if self.cap0_whole_match {
            caps_out[2] = s as i32;
            caps_out[3] = e as i32;
            return;
        }
        debug_assert!(self.caps_always_none);
        let end_slot = (2 + self.num_captures * 2).min(caps_out.len());
        caps_out[2..end_slot].fill(-1);
    }

    #[inline(always)]
    fn write_match_into_spans_uninit(
        &self,
        s: usize,
        e: usize,
        caps_buf: &mut std::mem::MaybeUninit<[i32; 64]>,
    ) {
        let p = caps_buf.as_mut_ptr() as *mut i32;
        // SAFETY: caller guarantees `self.num_captures <= 31`, so `(1 + num_captures) * 2 <= 64`.
        unsafe {
            p.write(s as i32);
            p.add(1).write(e as i32);
            if self.num_captures == 0 {
                return;
            }
            if self.cap0_whole_match {
                p.add(2).write(s as i32);
                p.add(3).write(e as i32);
                return;
            }
            debug_assert!(self.caps_always_none);
            let end_slot = (2 + self.num_captures * 2).min(64);
            for k in 2..end_slot {
                p.add(k).write(-1);
            }
        }
    }

    #[inline(always)]
    fn write_match_into(&self, s: usize, e: usize, out: &mut AsciiMatch) {
        out.start = s;
        out.end = e;
        out.num_caps = self.num_captures;
        if self.num_captures == 0 {
            if out.extra_caps.is_some() {
                out.extra_caps = None;
            }
            return;
        }
        if self.cap0_whole_match {
            out.inline_caps[0] = (s as u32, e as u32);
            if out.extra_caps.is_some() {
                out.extra_caps = None;
            }
            return;
        }
        debug_assert!(self.caps_always_none);
        let inline_n = self.num_captures.min(INLINE_CAPS_MAX);
        out.inline_caps[..inline_n].fill((u32::MAX, u32::MAX));
        out.extra_caps = if self.num_captures > INLINE_CAPS_MAX {
            Some(vec![None; self.num_captures - INLINE_CAPS_MAX])
        } else {
            None
        };
    }

    #[inline(always)]
    fn can_emit_exec_captures(&self) -> bool {
        self.num_captures == 0 || self.cap0_whole_match || self.caps_always_none
    }

    #[inline(always)]
    fn exec_fast_kernel(
        &self,
        bytes: &[u8],
        start_pos: usize,
        sticky: bool,
    ) -> ReSharpBoundsOutcome {
        let len = bytes.len();
        match &self.kernel {
            FastKernel::None => ReSharpBoundsOutcome::Fallback,
            FastKernel::NeverMatches => ReSharpBoundsOutcome::NoMatch,
            FastKernel::SingleByte {
                set,
                anchored_start,
                anchored_end,
            } => {
                if *anchored_start {
                    if start_pos != 0 || len == 0 || (*anchored_end && len != 1) {
                        return ReSharpBoundsOutcome::NoMatch;
                    }
                    return if set.contains(bytes[0]) {
                        ReSharpBoundsOutcome::Matched(0, 1)
                    } else {
                        ReSharpBoundsOutcome::NoMatch
                    };
                }
                if sticky {
                    if start_pos >= len || (*anchored_end && start_pos + 1 != len) {
                        return ReSharpBoundsOutcome::NoMatch;
                    }
                    return if set.contains(bytes[start_pos]) {
                        ReSharpBoundsOutcome::Matched(start_pos, start_pos + 1)
                    } else {
                        ReSharpBoundsOutcome::NoMatch
                    };
                }
                if *anchored_end {
                    if start_pos >= len {
                        return ReSharpBoundsOutcome::NoMatch;
                    }
                    return if set.contains(bytes[len - 1]) {
                        ReSharpBoundsOutcome::Matched(len - 1, len)
                    } else {
                        ReSharpBoundsOutcome::NoMatch
                    };
                }
                if start_pos >= len {
                    return ReSharpBoundsOutcome::NoMatch;
                }
                match set.find_first(&bytes[start_pos..], self.cpu) {
                    Some(rel) => {
                        let p = start_pos + rel;
                        ReSharpBoundsOutcome::Matched(p, p + 1)
                    }
                    None => ReSharpBoundsOutcome::NoMatch,
                }
            }
            FastKernel::ExactLiteral {
                lit,
                anchored_start,
                anchored_end,
            } => {
                let n = lit.len();
                if *anchored_start {
                    if start_pos != 0 || len < n || (*anchored_end && len != n) {
                        return ReSharpBoundsOutcome::NoMatch;
                    }
                    return if lit.matches_at(bytes, 0) {
                        ReSharpBoundsOutcome::Matched(0, n)
                    } else {
                        ReSharpBoundsOutcome::NoMatch
                    };
                }
                if sticky {
                    if start_pos + n > len || (*anchored_end && start_pos + n != len) {
                        return ReSharpBoundsOutcome::NoMatch;
                    }
                    return if lit.matches_at(bytes, start_pos) {
                        ReSharpBoundsOutcome::Matched(start_pos, start_pos + n)
                    } else {
                        ReSharpBoundsOutcome::NoMatch
                    };
                }
                if *anchored_end {
                    if len < n || start_pos > len - n {
                        return ReSharpBoundsOutcome::NoMatch;
                    }
                    let pos = len - n;
                    return if lit.matches_at(bytes, pos) {
                        ReSharpBoundsOutcome::Matched(pos, len)
                    } else {
                        ReSharpBoundsOutcome::NoMatch
                    };
                }
                if start_pos + n > len {
                    return ReSharpBoundsOutcome::NoMatch;
                }
                match lit.find_first(&bytes[start_pos..], self.cpu) {
                    Some(rel) => {
                        let p = start_pos + rel;
                        ReSharpBoundsOutcome::Matched(p, p + n)
                    }
                    None => ReSharpBoundsOutcome::NoMatch,
                }
            }
            FastKernel::LiteralThenRepeatSet {
                lit,
                set,
                min,
                max,
                anchored_start,
                anchored_end,
            } => {
                let llen = lit.as_ref().map_or(0, |l| l.len());
                let min_total = llen.saturating_add(*min);
                let max_total = if *max == usize::MAX {
                    usize::MAX
                } else {
                    llen.saturating_add(*max)
                };

                if *anchored_start || sticky {
                    if *anchored_start && start_pos != 0 {
                        return ReSharpBoundsOutcome::NoMatch;
                    }
                    let rem = len - start_pos;
                    if rem < min_total || (*anchored_end && rem > max_total) {
                        return ReSharpBoundsOutcome::NoMatch;
                    }
                    if let Some(l) = lit {
                        if !l.matches_at(bytes, start_pos) {
                            return ReSharpBoundsOutcome::NoMatch;
                        }
                    }
                    let rstart = start_pos + llen;
                    let limit = if *max == usize::MAX {
                        len
                    } else {
                        len.min(rstart.saturating_add(*max))
                    };
                    let matched = set.scan_while_matching(&bytes[rstart..limit], self.cpu);
                    if matched < *min {
                        return ReSharpBoundsOutcome::NoMatch;
                    }
                    let end = rstart + matched;
                    if *anchored_end && end != len {
                        return ReSharpBoundsOutcome::NoMatch;
                    }
                    return ReSharpBoundsOutcome::Matched(start_pos, end);
                }

                // Unanchored!
                if *anchored_end {
                    // For `lit? set{min,max}$`: if no lit, scan backward from EOF (or forward from start_pos).
                    if lit.is_none() {
                        if len - start_pos < *min {
                            return ReSharpBoundsOutcome::NoMatch;
                        }
                        let mut p = len;
                        let earliest = start_pos.max(len.saturating_sub(*max));
                        while p > earliest && set.contains(bytes[p - 1]) {
                            p -= 1;
                        }
                        return if len - p >= *min {
                            ReSharpBoundsOutcome::Matched(p, len)
                        } else {
                            ReSharpBoundsOutcome::NoMatch
                        };
                    }
                    let l = lit.as_ref().unwrap();
                    let mut search = start_pos;
                    while search + min_total <= len {
                        let Some(rel) = l.find_first(&bytes[search..], self.cpu) else {
                            return ReSharpBoundsOutcome::NoMatch;
                        };
                        let hit = search + rel;
                        let rem = len - hit;
                        if rem >= min_total && rem <= max_total {
                            let rstart = hit + llen;
                            if set.scan_while_matching(&bytes[rstart..len], self.cpu) == len - rstart
                            {
                                return ReSharpBoundsOutcome::Matched(hit, len);
                            }
                        }
                        search = hit + 1;
                    }
                    return ReSharpBoundsOutcome::NoMatch;
                }

                // Unanchored, no `$`!
                if let Some(l) = lit {
                    let mut search = start_pos;
                    while search + min_total <= len {
                        let Some(rel) = l.find_first(&bytes[search..], self.cpu) else {
                            return ReSharpBoundsOutcome::NoMatch;
                        };
                        let hit = search + rel;
                        let rstart = hit + llen;
                        let limit = if *max == usize::MAX {
                            len
                        } else {
                            len.min(rstart.saturating_add(*max))
                        };
                        let matched = set.scan_while_matching(&bytes[rstart..limit], self.cpu);
                        if matched >= *min {
                            return ReSharpBoundsOutcome::Matched(hit, rstart + matched);
                        }
                        search = hit + 1;
                    }
                    return ReSharpBoundsOutcome::NoMatch;
                }

                // Pure `set{min, max}` (no literal, no anchors):
                if *min == 0 {
                    let limit = if *max == usize::MAX {
                        len
                    } else {
                        len.min(start_pos.saturating_add(*max))
                    };
                    let matched = set.scan_while_matching(&bytes[start_pos..limit], self.cpu);
                    return ReSharpBoundsOutcome::Matched(start_pos, start_pos + matched);
                }
                let mut search = start_pos;
                while search + *min <= len {
                    let Some(rel) = set.find_first(&bytes[search..], self.cpu) else {
                        return ReSharpBoundsOutcome::NoMatch;
                    };
                    let hit = search + rel;
                    let limit = if *max == usize::MAX {
                        len
                    } else {
                        len.min(hit.saturating_add(*max))
                    };
                    let matched = set.scan_while_matching(&bytes[hit..limit], self.cpu);
                    if matched >= *min {
                        return ReSharpBoundsOutcome::Matched(hit, hit + matched);
                    }
                    // Safe to skip entire failed run `hit..hit+matched` because `bytes[hit+matched]`
                    // is NOT in `set`, so no run of length `>= min` can start inside it!
                    search = hit + matched + 1;
                }
                ReSharpBoundsOutcome::NoMatch
            }
            FastKernel::AnchoredLiteralAlt(alt) => {
                if start_pos != 0 {
                    return ReSharpBoundsOutcome::NoMatch;
                }
                if alt.matches_whole(bytes) {
                    ReSharpBoundsOutcome::Matched(0, len)
                } else {
                    ReSharpBoundsOutcome::NoMatch
                }
            }
        }
    }

    /// Run the RE# DFA (immutable `FrozenDfa` fast path or `RefCell<LazyDfa>`).
    /// `first_cand` is the pre-validated first candidate position from `prefilter.quick_check`.
    #[inline]
    fn run_dfa(
        &self,
        compiled: &CompiledDfa,
        bytes: &[u8],
        first_cand: usize,
        sticky: bool,
        no_match_only_mode: bool,
    ) -> ReSharpBoundsOutcome {
        let minterms = &compiled.minterms;
        let len = bytes.len();
        let mut steps = 0usize;

        if let Some(frozen) = compiled.get_or_maybe_freeze() {
            let btc = &minterms.byte_to_class;
            if no_match_only_mode || frozen.mode == DfaMode::NoMatchOnly {
                let rem = len - first_cand;
                if rem < 512 {
                    let hits = self.mode_c_hits.get();
                    let misses = self.mode_c_misses.get();
                    if hits.saturating_add(misses) >= 16 && misses.saturating_mul(3) < hits {
                        return ReSharpBoundsOutcome::Fallback;
                    }
                }
                let res = match frozen.mode {
                    DfaMode::FullAnchored => {
                        if first_cand != 0 {
                            false
                        } else {
                            frozen.run_to_eof(bytes, 0, btc, &mut steps)
                        }
                    }
                    DfaMode::NoMatchOnly => {
                        if first_cand != 0 {
                            false
                        } else {
                            frozen.run_existence(bytes, 0, btc, &mut steps)
                        }
                    }
                    DfaMode::SuffixAnchored if self.prefilter.anchored_start || sticky => {
                        frozen.run_to_eof(bytes, first_cand, btc, &mut steps)
                    }
                    DfaMode::ExactEnd if self.prefilter.anchored_start || sticky => {
                        frozen.run_exact_end(bytes, first_cand, btc, &mut steps).is_some()
                    }
                    DfaMode::FixedLen(_) if self.prefilter.anchored_start || sticky => {
                        frozen.run_existence(bytes, first_cand, btc, &mut steps)
                    }
                    _ => return ReSharpBoundsOutcome::Fallback,
                };
                if !res {
                    self.mode_c_misses.set(self.mode_c_misses.get().saturating_add(1));
                    self.mode_c_match_streak.set(0);
                    return ReSharpBoundsOutcome::NoMatch;
                }
                self.mode_c_hits.set(self.mode_c_hits.get().saturating_add(1));
                let s = self.mode_c_match_streak.get();
                if s < 8 {
                    self.mode_c_match_streak.set(s + 1);
                }
                return ReSharpBoundsOutcome::Fallback;
            }
            return match frozen.mode {
                DfaMode::FullAnchored => {
                    if first_cand != 0 {
                        return ReSharpBoundsOutcome::NoMatch;
                    }
                    if frozen.run_to_eof(bytes, 0, btc, &mut steps) {
                        ReSharpBoundsOutcome::Matched(0, len)
                    } else {
                        ReSharpBoundsOutcome::NoMatch
                    }
                }
                DfaMode::FixedLen(k) => {
                    if self.prefilter.anchored_start || sticky {
                        if self.prefilter.anchored_start && first_cand != 0 {
                            return ReSharpBoundsOutcome::NoMatch;
                        }
                        if len - first_cand < k {
                            return ReSharpBoundsOutcome::NoMatch;
                        }
                        return if frozen.run_existence(bytes, first_cand, btc, &mut steps) {
                            ReSharpBoundsOutcome::Matched(first_cand, first_cand + k)
                        } else {
                            ReSharpBoundsOutcome::NoMatch
                        };
                    }
                    let mut cand = first_cand;
                    loop {
                        if len - cand < k {
                            return ReSharpBoundsOutcome::NoMatch;
                        }
                        if frozen.run_existence(bytes, cand, btc, &mut steps) {
                            return ReSharpBoundsOutcome::Matched(cand, cand + k);
                        }
                        if steps > CANDIDATE_STEP_BUDGET {
                            return ReSharpBoundsOutcome::Fallback;
                        }
                        if cand == len {
                            break;
                        }
                        let Some(next_cand) =
                            self.prefilter.next_candidate(bytes, cand + 1, self.cpu)
                        else {
                            break;
                        };
                        cand = next_cand;
                    }
                    ReSharpBoundsOutcome::NoMatch
                }
                DfaMode::SuffixAnchored => {
                    if sticky {
                        return if frozen.run_to_eof(bytes, first_cand, btc, &mut steps) {
                            ReSharpBoundsOutcome::Matched(first_cand, len)
                        } else {
                            ReSharpBoundsOutcome::NoMatch
                        };
                    }
                    let mut cand = first_cand;
                    loop {
                        if frozen.run_to_eof(bytes, cand, btc, &mut steps) {
                            return ReSharpBoundsOutcome::Matched(cand, len);
                        }
                        if steps > CANDIDATE_STEP_BUDGET {
                            return ReSharpBoundsOutcome::Fallback;
                        }
                        if cand == len {
                            break;
                        }
                        let Some(next_cand) =
                            self.prefilter.next_candidate(bytes, cand + 1, self.cpu)
                        else {
                            break;
                        };
                        cand = next_cand;
                    }
                    ReSharpBoundsOutcome::NoMatch
                }
                DfaMode::ExactEnd => {
                    if self.prefilter.anchored_start || sticky {
                        if self.prefilter.anchored_start && first_cand != 0 {
                            return ReSharpBoundsOutcome::NoMatch;
                        }
                        return match frozen.run_exact_end(bytes, first_cand, btc, &mut steps) {
                            Some(end) => ReSharpBoundsOutcome::Matched(first_cand, end),
                            None => ReSharpBoundsOutcome::NoMatch,
                        };
                    }
                    let mut cand = first_cand;
                    loop {
                        if let Some(end) = frozen.run_exact_end(bytes, cand, btc, &mut steps) {
                            return ReSharpBoundsOutcome::Matched(cand, end);
                        }
                        if steps > CANDIDATE_STEP_BUDGET {
                            return ReSharpBoundsOutcome::Fallback;
                        }
                        if cand == len {
                            break;
                        }
                        let Some(next_cand) =
                            self.prefilter.next_candidate(bytes, cand + 1, self.cpu)
                        else {
                            break;
                        };
                        cand = next_cand;
                    }
                    ReSharpBoundsOutcome::NoMatch
                }
                DfaMode::NoMatchOnly => unreachable!(),
            };
        }

        let Ok(mut dfa) = compiled.lazy.try_borrow_mut() else {
            return ReSharpBoundsOutcome::Fallback;
        };
        if dfa.overflowed {
            return ReSharpBoundsOutcome::Fallback;
        }

        // When the caller can only use a `NoMatch` result (either `DfaMode::NoMatchOnly`, or
        // `find_ascii_into` on a pattern with unemittable captures), apply the adaptive hit-rate
        // gate on short strings (< 512 bytes) to avoid redundant DFA + NFA double-scans on
        // high-hit patterns! Long strings always run the linear DFA for O(n) anti-ReDoS safety.
        let effective_no_match_only = no_match_only_mode || dfa.mode == DfaMode::NoMatchOnly;
        if effective_no_match_only {
            let rem = len - first_cand;
            if rem < 512 {
                let total = dfa.mode_c_hits.saturating_add(dfa.mode_c_misses);
                if total >= 16 && dfa.mode_c_misses.saturating_mul(3) < dfa.mode_c_hits {
                    return ReSharpBoundsOutcome::Fallback;
                }
            }
            let anchored = self.prefilter.anchored_start || sticky;
            let res = if dfa.mode == DfaMode::FullAnchored {
                if first_cand != 0 {
                    Some(false)
                } else {
                    dfa.run_to_eof(bytes, 0, minterms, &mut steps)
                }
            } else if anchored && dfa.mode == DfaMode::ExactEnd {
                dfa.run_exact_end(bytes, first_cand, minterms, &mut steps)
                    .map(|opt| opt.is_some())
            } else if anchored && dfa.mode == DfaMode::SuffixAnchored {
                dfa.run_to_eof(bytes, first_cand, minterms, &mut steps)
            } else {
                dfa.run_existence(bytes, first_cand, anchored, minterms, &mut steps)
            };
            return match res {
                Some(false) => {
                    dfa.mode_c_misses = dfa.mode_c_misses.saturating_add(1);
                    self.mode_c_match_streak.set(0);
                    ReSharpBoundsOutcome::NoMatch
                }
                Some(true) => {
                    dfa.mode_c_hits = dfa.mode_c_hits.saturating_add(1);
                    let s = self.mode_c_match_streak.get();
                    if s < 8 {
                        self.mode_c_match_streak.set(s + 1);
                    }
                    ReSharpBoundsOutcome::Fallback
                }
                None => ReSharpBoundsOutcome::Fallback,
            };
        }

        match dfa.mode {
            DfaMode::FullAnchored => {
                if first_cand != 0 {
                    return ReSharpBoundsOutcome::NoMatch;
                }
                match dfa.run_to_eof(bytes, 0, minterms, &mut steps) {
                    Some(true) => ReSharpBoundsOutcome::Matched(0, len),
                    Some(false) => ReSharpBoundsOutcome::NoMatch,
                    None => ReSharpBoundsOutcome::Fallback,
                }
            }
            DfaMode::FixedLen(k) => {
                if self.prefilter.anchored_start || sticky {
                    if self.prefilter.anchored_start && first_cand != 0 {
                        return ReSharpBoundsOutcome::NoMatch;
                    }
                    if len - first_cand < k {
                        return ReSharpBoundsOutcome::NoMatch;
                    }
                    return match dfa.run_existence(bytes, first_cand, true, minterms, &mut steps) {
                        Some(true) => ReSharpBoundsOutcome::Matched(first_cand, first_cand + k),
                        Some(false) => ReSharpBoundsOutcome::NoMatch,
                        None => ReSharpBoundsOutcome::Fallback,
                    };
                }
                let mut cand = first_cand;
                loop {
                    if len - cand < k {
                        return ReSharpBoundsOutcome::NoMatch;
                    }
                    match dfa.run_existence(bytes, cand, true, minterms, &mut steps) {
                        Some(true) => return ReSharpBoundsOutcome::Matched(cand, cand + k),
                        Some(false) => {
                            if steps > CANDIDATE_STEP_BUDGET {
                                return match dfa.run_existence(
                                    bytes,
                                    cand + 1,
                                    false,
                                    minterms,
                                    &mut steps,
                                ) {
                                    Some(false) => ReSharpBoundsOutcome::NoMatch,
                                    _ => ReSharpBoundsOutcome::Fallback,
                                };
                            }
                            if cand == len {
                                break;
                            }
                            let Some(next_cand) =
                                self.prefilter.next_candidate(bytes, cand + 1, self.cpu)
                            else {
                                break;
                            };
                            cand = next_cand;
                        }
                        None => return ReSharpBoundsOutcome::Fallback,
                    }
                }
                ReSharpBoundsOutcome::NoMatch
            }
            DfaMode::SuffixAnchored => {
                if sticky {
                    return match dfa.run_to_eof(bytes, first_cand, minterms, &mut steps) {
                        Some(true) => ReSharpBoundsOutcome::Matched(first_cand, len),
                        Some(false) => ReSharpBoundsOutcome::NoMatch,
                        None => ReSharpBoundsOutcome::Fallback,
                    };
                }
                let mut cand = first_cand;
                loop {
                    match dfa.run_to_eof(bytes, cand, minterms, &mut steps) {
                        Some(true) => return ReSharpBoundsOutcome::Matched(cand, len),
                        Some(false) => {
                            if steps > CANDIDATE_STEP_BUDGET {
                                return match dfa.run_existence(
                                    bytes,
                                    cand + 1,
                                    false,
                                    minterms,
                                    &mut steps,
                                ) {
                                    Some(false) => ReSharpBoundsOutcome::NoMatch,
                                    _ => ReSharpBoundsOutcome::Fallback,
                                };
                            }
                            if cand == len {
                                break;
                            }
                            let Some(next_cand) =
                                self.prefilter.next_candidate(bytes, cand + 1, self.cpu)
                            else {
                                break;
                            };
                            cand = next_cand;
                        }
                        None => return ReSharpBoundsOutcome::Fallback,
                    }
                }
                ReSharpBoundsOutcome::NoMatch
            }
            DfaMode::ExactEnd => {
                if self.prefilter.anchored_start || sticky {
                    if self.prefilter.anchored_start && first_cand != 0 {
                        return ReSharpBoundsOutcome::NoMatch;
                    }
                    return match dfa.run_exact_end(bytes, first_cand, minterms, &mut steps) {
                        Some(Some(end)) => ReSharpBoundsOutcome::Matched(first_cand, end),
                        Some(None) => ReSharpBoundsOutcome::NoMatch,
                        None => ReSharpBoundsOutcome::Fallback,
                    };
                }
                let mut cand = first_cand;
                loop {
                    match dfa.run_exact_end(bytes, cand, minterms, &mut steps) {
                        Some(Some(end)) => return ReSharpBoundsOutcome::Matched(cand, end),
                        Some(None) => {
                            if steps > CANDIDATE_STEP_BUDGET {
                                return match dfa.run_existence(
                                    bytes,
                                    cand + 1,
                                    false,
                                    minterms,
                                    &mut steps,
                                ) {
                                    Some(false) => ReSharpBoundsOutcome::NoMatch,
                                    _ => ReSharpBoundsOutcome::Fallback,
                                };
                            }
                            if cand == len {
                                break;
                            }
                            let Some(next_cand) =
                                self.prefilter.next_candidate(bytes, cand + 1, self.cpu)
                            else {
                                break;
                            };
                            cand = next_cand;
                        }
                        None => return ReSharpBoundsOutcome::Fallback,
                    }
                }
                ReSharpBoundsOutcome::NoMatch
            }
            DfaMode::NoMatchOnly => unreachable!(),
        }
    }

    #[inline(always)]
    fn find_ascii_bounds(
        &self,
        bytes: &[u8],
        start_pos: usize,
        sticky: bool,
    ) -> ReSharpBoundsOutcome {
        if start_pos > bytes.len() {
            return ReSharpBoundsOutcome::NoMatch;
        }
        if !matches!(self.kernel, FastKernel::None) {
            return self.exec_fast_kernel(bytes, start_pos, sticky);
        }
        if self.dfa_is_no_match_only
            && self.mode_c_match_streak.get() >= 8
            && (bytes.len() - start_pos) < 4096
        {
            return ReSharpBoundsOutcome::Fallback;
        }
        // For short `FullAnchored` `FrozenDfa` inputs (e.g. Zod's `email()` regex on 24-byte strings),
        // the 4x-unrolled zero-multiply FrozenDfa already scans in 1 linear pass with early dead-state
        // exit — skip the redundant `RequiredFactor` pass (`memchr('@')`) to avoid scanning twice!
        let check_req = !(self.is_frozen_full_anchored && bytes.len() < 64);
        let Some(first_cand) =
            self.prefilter
                .quick_check(bytes, start_pos, sticky, check_req, self.cpu)
        else {
            return ReSharpBoundsOutcome::NoMatch;
        };
        if let Some(ref compiled) = self.dfa {
            return self.run_dfa(compiled, bytes, first_cand, sticky, false);
        }
        ReSharpBoundsOutcome::Fallback
    }

    #[inline(always)]
    fn find_ascii_into(
        &self,
        bytes: &[u8],
        start_pos: usize,
        sticky: bool,
        out: &mut AsciiMatch,
    ) -> ReSharpExecOutcome {
        if start_pos > bytes.len() {
            return ReSharpExecOutcome::NoMatch;
        }
        if !matches!(self.kernel, FastKernel::None) {
            return match self.exec_fast_kernel(bytes, start_pos, sticky) {
                ReSharpBoundsOutcome::Matched(s, e) => {
                    self.write_match_into(s, e, out);
                    ReSharpExecOutcome::Matched
                }
                ReSharpBoundsOutcome::NoMatch => ReSharpExecOutcome::NoMatch,
                ReSharpBoundsOutcome::Fallback => ReSharpExecOutcome::Fallback,
            };
        }
        let can_emit = self.can_emit_exec_captures();
        if !can_emit || self.dfa_is_no_match_only {
            let rem_total = bytes.len() - start_pos;
            // For short capture-bearing deterministic inputs (e.g. `/\[prio:(\d+)\]/` on short
            // strings) or hot-matching Mode-C / `NoMatchOnly` regexes (e.g. `marked`'s `inline.text`,
            // `_backpedal`, `/^\||\| *$/g`), RE# would always fall back to `regexp.rs` anyway —
            // avoid paying for a redundant SIMD prefilter / `RefCell` borrow before falling back!
            if (!can_emit && !self.use_mode_c_on_exec && rem_total < 512)
                || (self.mode_c_match_streak.get() >= 8 && rem_total < 4096)
            {
                return ReSharpExecOutcome::Fallback;
            }
            // Anchored capture patterns without a DFA (e.g. `block.fences` with backrefs):
            // on short strings, `RequiredFactor::Set` scans hundreds of bytes only to find a
            // stray byte later in the doc before falling back — skip straight to NFA!
            if !can_emit && self.dfa.is_none() && self.prefilter.anchored_start && rem_total < 512 {
                return ReSharpExecOutcome::Fallback;
            }
        }
        let check_req = if matches!(self.prefilter.required, RequiredFactor::LinePrefix { .. }) {
            true
        } else if self.is_frozen_full_anchored && bytes.len() < 64 {
            false
        } else if !can_emit && self.prefilter.anchored_start && (bytes.len() - start_pos) < 512 {
            false
        } else {
            can_emit || self.use_mode_c_on_exec || !self.prefilter.anchored_start
        };
        let Some(first_cand) =
            self.prefilter
                .quick_check(bytes, start_pos, sticky, check_req, self.cpu)
        else {
            return ReSharpExecOutcome::NoMatch;
        };
        if !can_emit {
            let rem = bytes.len() - first_cand;
            if (!self.use_mode_c_on_exec && rem < 512)
                || (self.mode_c_match_streak.get() >= 8 && rem < 4096)
            {
                return ReSharpExecOutcome::Fallback;
            }
            if let Some(ref compiled) = self.dfa {
                return match self.run_dfa(compiled, bytes, first_cand, sticky, true) {
                    ReSharpBoundsOutcome::NoMatch => ReSharpExecOutcome::NoMatch,
                    ReSharpBoundsOutcome::Matched(_, _) | ReSharpBoundsOutcome::Fallback => {
                        ReSharpExecOutcome::Fallback
                    }
                };
            }
            return ReSharpExecOutcome::Fallback;
        }
        if let Some(ref compiled) = self.dfa {
            return match self.run_dfa(compiled, bytes, first_cand, sticky, false) {
                ReSharpBoundsOutcome::Matched(s, e) => {
                    self.write_match_into(s, e, out);
                    ReSharpExecOutcome::Matched
                }
                ReSharpBoundsOutcome::NoMatch => ReSharpExecOutcome::NoMatch,
                ReSharpBoundsOutcome::Fallback => ReSharpExecOutcome::Fallback,
            };
        }
        ReSharpExecOutcome::Fallback
    }

    #[inline(always)]
    fn find_ascii_hybrid(
        &self,
        bytes: &[u8],
        start_pos: usize,
        sticky: bool,
        out: &mut AsciiMatch,
    ) -> ReSharpHybridOutcome {
        if start_pos > bytes.len() {
            return ReSharpHybridOutcome::NoMatch;
        }
        if !matches!(self.kernel, FastKernel::None) {
            return match self.exec_fast_kernel(bytes, start_pos, sticky) {
                ReSharpBoundsOutcome::Matched(s, e) => {
                    self.write_match_into(s, e, out);
                    ReSharpHybridOutcome::Matched
                }
                ReSharpBoundsOutcome::NoMatch => ReSharpHybridOutcome::NoMatch,
                ReSharpBoundsOutcome::Fallback => ReSharpHybridOutcome::Fallback,
            };
        }
        let can_emit = self.can_emit_exec_captures();
        if can_emit {
            return match self.find_ascii_into(bytes, start_pos, sticky, out) {
                ReSharpExecOutcome::Matched => ReSharpHybridOutcome::Matched,
                ReSharpExecOutcome::NoMatch => ReSharpHybridOutcome::NoMatch,
                ReSharpExecOutcome::Fallback => ReSharpHybridOutcome::Fallback,
            };
        }
        // `!can_emit`: if non-anchored and we have an EXACT-start RE# DFA (`!dfa_is_no_match_only`),
        // use RE#'s SIMD prefilter + DFA to find the exact leftmost `(m_start, m_end)` so the caller
        // invokes the native x86-64 JIT anchored directly at `m_start`!
        if !self.prefilter.anchored_start && !sticky && !self.dfa_is_no_match_only {
            if let Some(ref compiled) = self.dfa {
                let Some(first_cand) =
                    self.prefilter
                        .quick_check(bytes, start_pos, false, true, self.cpu)
                else {
                    return ReSharpHybridOutcome::NoMatch;
                };
                return match self.run_dfa(compiled, bytes, first_cand, false, false) {
                    ReSharpBoundsOutcome::Matched(s, e) => {
                        ReSharpHybridOutcome::MatchedStart { start: s, end: e }
                    }
                    ReSharpBoundsOutcome::NoMatch => ReSharpHybridOutcome::NoMatch,
                    ReSharpBoundsOutcome::Fallback => ReSharpHybridOutcome::Fallback,
                };
            }
        }
        match self.find_ascii_into(bytes, start_pos, sticky, out) {
            ReSharpExecOutcome::Matched => ReSharpHybridOutcome::Matched,
            ReSharpExecOutcome::NoMatch => ReSharpHybridOutcome::NoMatch,
            ReSharpExecOutcome::Fallback => ReSharpHybridOutcome::Fallback,
        }
    }

    #[inline(always)]
    fn find_ascii_hybrid_spans(
        &self,
        bytes: &[u8],
        start_pos: usize,
        sticky: bool,
        caps_out: &mut [i32],
    ) -> ReSharpHybridOutcome {
        if start_pos > bytes.len() {
            return ReSharpHybridOutcome::NoMatch;
        }
        if !matches!(self.kernel, FastKernel::None) {
            return match self.exec_fast_kernel(bytes, start_pos, sticky) {
                ReSharpBoundsOutcome::Matched(s, e) => {
                    self.write_match_into_spans(s, e, caps_out);
                    ReSharpHybridOutcome::Matched
                }
                ReSharpBoundsOutcome::NoMatch => ReSharpHybridOutcome::NoMatch,
                ReSharpBoundsOutcome::Fallback => ReSharpHybridOutcome::Fallback,
            };
        }
        let can_emit = self.can_emit_exec_captures();
        if can_emit {
            return match self.find_ascii_bounds(bytes, start_pos, sticky) {
                ReSharpBoundsOutcome::Matched(s, e) => {
                    self.write_match_into_spans(s, e, caps_out);
                    ReSharpHybridOutcome::Matched
                }
                ReSharpBoundsOutcome::NoMatch => ReSharpHybridOutcome::NoMatch,
                ReSharpBoundsOutcome::Fallback => ReSharpHybridOutcome::Fallback,
            };
        }
        // `!can_emit`: exact non-anchored DFA locates `(m_start, m_end)` for anchored JIT!
        if !self.prefilter.anchored_start && !sticky && !self.dfa_is_no_match_only {
            if let Some(ref compiled) = self.dfa {
                let Some(first_cand) =
                    self.prefilter
                        .quick_check(bytes, start_pos, false, true, self.cpu)
                else {
                    return ReSharpHybridOutcome::NoMatch;
                };
                return match self.run_dfa(compiled, bytes, first_cand, false, false) {
                    ReSharpBoundsOutcome::Matched(s, e) => {
                        ReSharpHybridOutcome::MatchedStart { start: s, end: e }
                    }
                    ReSharpBoundsOutcome::NoMatch => ReSharpHybridOutcome::NoMatch,
                    ReSharpBoundsOutcome::Fallback => ReSharpHybridOutcome::Fallback,
                };
            }
        }
        // Otherwise check LinePrefix / quick reject for anchored patterns without DFA double-scan
        if matches!(self.prefilter.required, RequiredFactor::LinePrefix { .. }) {
            if !self.prefilter.check_required(bytes, start_pos, self.cpu) {
                return ReSharpHybridOutcome::NoMatch;
            }
        }
        ReSharpHybridOutcome::Fallback
    }

    #[inline(always)]
    fn find_ascii_hybrid_spans_lazy(
        &self,
        bytes: &[u8],
        start_pos: usize,
        sticky: bool,
        caps_buf: &mut std::mem::MaybeUninit<[i32; 64]>,
    ) -> ReSharpHybridOutcome {
        if start_pos > bytes.len() {
            return ReSharpHybridOutcome::NoMatch;
        }
        if !matches!(self.kernel, FastKernel::None) {
            return match self.exec_fast_kernel(bytes, start_pos, sticky) {
                ReSharpBoundsOutcome::Matched(s, e) => {
                    self.write_match_into_spans_uninit(s, e, caps_buf);
                    ReSharpHybridOutcome::Matched
                }
                ReSharpBoundsOutcome::NoMatch => ReSharpHybridOutcome::NoMatch,
                ReSharpBoundsOutcome::Fallback => ReSharpHybridOutcome::Fallback,
            };
        }
        let can_emit = self.can_emit_exec_captures();
        if can_emit {
            return match self.find_ascii_bounds(bytes, start_pos, sticky) {
                ReSharpBoundsOutcome::Matched(s, e) => {
                    self.write_match_into_spans_uninit(s, e, caps_buf);
                    ReSharpHybridOutcome::Matched
                }
                ReSharpBoundsOutcome::NoMatch => ReSharpHybridOutcome::NoMatch,
                ReSharpBoundsOutcome::Fallback => ReSharpHybridOutcome::Fallback,
            };
        }
        if !self.prefilter.anchored_start && !sticky && !self.dfa_is_no_match_only {
            if let Some(ref compiled) = self.dfa {
                let Some(first_cand) =
                    self.prefilter
                        .quick_check(bytes, start_pos, false, true, self.cpu)
                else {
                    return ReSharpHybridOutcome::NoMatch;
                };
                return match self.run_dfa(compiled, bytes, first_cand, false, false) {
                    ReSharpBoundsOutcome::Matched(s, e) => {
                        ReSharpHybridOutcome::MatchedStart { start: s, end: e }
                    }
                    ReSharpBoundsOutcome::NoMatch => ReSharpHybridOutcome::NoMatch,
                    ReSharpBoundsOutcome::Fallback => ReSharpHybridOutcome::Fallback,
                };
            }
        }
        if matches!(self.prefilter.required, RequiredFactor::LinePrefix { .. }) {
            if !self.prefilter.check_required(bytes, start_pos, self.cpu) {
                return ReSharpHybridOutcome::NoMatch;
            }
        }
        ReSharpHybridOutcome::Fallback
    }
}

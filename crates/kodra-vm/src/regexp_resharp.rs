//! `RE#` — Linear-time symbolic derivative / lazy-DFA + SIMD RegExp engine for `amage-kodra`.
//!
//! Inspired by *RE#: High Performance Derivative-Based Regex Matching with Intersection,
//! Complement and Lookarounds* (Varatalu et al., 2024) and *Hyperflex SIMD DFA* (2025).
//!
//! Ownership contract (v0.6 Wave 6A): owned exclusively by the `resharp` worker.

use crate::regexp::{AsciiMatch, Node, RegExpFlags};

/// Result of a bounds-only (`test` / `search`) query against `ReSharpEngine`.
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
    /// Engine declined (or match requires NFA capture extraction starting at optional byte hint).
    Fallback,
}

/// Compiled `RE#` symbolic-derivative / lazy-DFA + SIMD engine attached to `CompiledRegexInner`.
pub(crate) struct ReSharpEngine {
    _private: (),
}

impl ReSharpEngine {
    /// Attempt to compile an ECMA-262 RegExp AST into a linear-time `ReSharpEngine`.
    /// Returns `None` if the pattern requires full backtracking (e.g. backreferences).
    pub(crate) fn try_compile(
        _ast: &Node,
        _flags: RegExpFlags,
        _num_captures: usize,
    ) -> Option<Self> {
        None
    }

    #[inline(always)]
    pub(crate) fn find_ascii_bounds(
        &self,
        _bytes: &[u8],
        _start_pos: usize,
        _sticky: bool,
    ) -> ReSharpBoundsOutcome {
        ReSharpBoundsOutcome::Fallback
    }

    #[inline(always)]
    pub(crate) fn find_ascii_into(
        &self,
        _bytes: &[u8],
        _start_pos: usize,
        _sticky: bool,
        _out: &mut AsciiMatch,
    ) -> ReSharpExecOutcome {
        ReSharpExecOutcome::Fallback
    }
}

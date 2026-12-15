//! High-performance ECMA-262 RegExp engine for `amage-kodra` (zero external dependencies).
//!
//! Architecture:
//! 1. **Two-tier thread-local compilation cache** (L1 direct-mapped 64-slot + L2 bounded FxHashMap)
//!    so compiled bytecode is reused across `.exec()`/`.test()`/`String.prototype.{replace,match,split,search}`
//!    and even RegExp literals created inside hot loops.
//! 2. **Static analysis & optimization pass** at compile time:
//!    - AST flattening (`Seq`, non-capturing `(?:...)`, `Empty` elimination)
//!    - Literal coalescing (`Byte`/`Literal`/`LiteralIcase` instructions)
//!    - 128-bit `AsciiSet` precomputation for every character class, builtin class, and Unicode prop
//!      evaluated against ASCII `0..128` (exact under active `(?ims-ims:...)` flags)
//!    - Sound `FIRST`/`FOLLOW` dataflow analysis for **automatic possessive promotion**
//!      (`RepeatDigitPossessive`, `RepeatSpacePossessive`, `RepeatClassPossessive`, `RepeatDigitExact`,
//!      `RepeatClassExact`) and **deterministic optional jumps** (`JumpUnlessByte`, `JumpUnlessClass`)
//!    - **Prefix-free literal alternation** (`LiteralAlt`) with zero backtracking
//!    - **Anchoring & SWAR rare-byte literal / first-byte bitset prefilters**
//! 3. **Dual execution engines**:
//!    - **Zero-allocation ASCII `&[u8]` bytecode VM** (straight-line fast path for deterministic
//!      programs, capture undo-log + failed-state memoization against catastrophic backtracking)
//!    - **Full Unicode `char` bytecode VM** (with zero-allocation whole-string fast paths for
//!      `^C+$` patterns and full `\p{...}` / lookaround / backreference / ES2025 modifier support)

use rustc_hash::FxHashMap;
use std::cell::{Cell, RefCell};
use std::ops::Deref;
use std::rc::Rc;

const MAX_BACKTRACK_STEPS: usize = 20_000_000;
const MAX_BACKTRACK_POPS: usize = 500_000;
const MAX_REGEXP_PATTERN_CHARS: usize = 256 * 1024;
const MAX_REGEXP_NESTING: usize = 256;
const MAX_REGEXP_CAPTURES: usize = 4096;
const MAX_REGEXP_LOOPS: usize = 4096;
const MAX_REGEXP_CODE: usize = 65_536;
const MAX_CACHEABLE_PATTERN_BYTES: usize = 8192;
const MAX_SCRATCH_RETAIN_CAP: usize = 65_536;
const INLINE_CAPS_MAX: usize = 16;
const L1_CACHE_SIZE: usize = 64; // power of 2
const L2_CACHE_MAX: usize = 512;

thread_local! {
    /// Active sandbox per-match RegExp step limit (`0` = engine default unlimited / 20M safety cap).
    static ACTIVE_MAX_REGEXP_STEPS: Cell<u64> = const { Cell::new(0) };
    /// Non-zero (`configured_limit`) when a RegExp execution aborted due to `ACTIVE_MAX_REGEXP_STEPS`.
    static REGEXP_STEP_LIMIT_HIT: Cell<u64> = const { Cell::new(0) };
}

/// Set the active thread-local anti-ReDoS RegExp step limit (`0` = unrestricted).
/// Clears any prior hit latch and returns the previous limit.
#[inline]
pub fn set_active_regexp_step_limit(limit: u64) -> u64 {
    REGEXP_STEP_LIMIT_HIT.with(|c| c.set(0));
    ACTIVE_MAX_REGEXP_STEPS.with(|c| {
        let prev = c.get();
        c.set(limit);
        prev
    })
}

/// Read the active thread-local anti-ReDoS RegExp step limit (`0` = unrestricted).
#[inline(always)]
pub fn active_regexp_step_limit() -> u64 {
    ACTIVE_MAX_REGEXP_STEPS.with(|c| c.get())
}

/// Consume and return `Some(limit)` if a RegExp match aborted due to `max_regexp_steps`.
#[inline]
pub fn take_regexp_step_limit_exceeded() -> Option<u64> {
    REGEXP_STEP_LIMIT_HIT.with(|c| {
        let v = c.get();
        if v != 0 {
            c.set(0);
            Some(v)
        } else {
            None
        }
    })
}

/// Trigger uncatchable `TerminationReason::RegExpStepLimit` (`KODRA_E8005`) on `vm` if the
/// most recent RegExp execution exceeded `max_regexp_steps`.
#[inline]
pub fn check_regexp_step_limit(vm: &mut crate::vm::Vm) -> Result<(), crate::value::Value> {
    if let Some(limit) = take_regexp_step_limit_exceeded() {
        return Err(vm.trigger_termination(crate::sandbox::TerminationReason::RegExpStepLimit {
            limit,
        }));
    }
    Ok(())
}

#[cold]
#[inline(never)]
fn mark_regexp_step_limit_exceeded(enforced_limit: u64) {
    if enforced_limit != 0 {
        REGEXP_STEP_LIMIT_HIT.with(|c| c.set(enforced_limit));
    }
}

#[inline(always)]
fn effective_regexp_limits() -> (usize, usize, u64) {
    let lim = active_regexp_step_limit();
    if lim != 0 {
        let s = (lim as usize).min(MAX_BACKTRACK_STEPS);
        (s, s.min(MAX_BACKTRACK_POPS), lim)
    } else {
        (MAX_BACKTRACK_STEPS, MAX_BACKTRACK_POPS, 0)
    }
}

// ============================================================================
// Unicode Properties (ECMA-262 \p{...} / \P{...})
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UnicodeProp {
    // Binary properties
    Ascii,
    AsciiHexDigit,
    Alphabetic,
    Any,
    Assigned,
    BidiControl,
    BidiMirrored,
    CaseIgnorable,
    Cased,
    ChangesWhenCasefolded,
    ChangesWhenCasemapped,
    ChangesWhenLowercased,
    ChangesWhenNfkcCasefolded,
    ChangesWhenTitlecased,
    ChangesWhenUppercased,
    Dash,
    DefaultIgnorable,
    Deprecated,
    Diacritic,
    Emoji,
    EmojiComponent,
    EmojiModifier,
    EmojiModifierBase,
    EmojiPresentation,
    ExtendedPictographic,
    Extender,
    GraphemeBase,
    GraphemeExtend,
    HexDigit,
    IdsBinaryOperator,
    IdsTrinaryOperator,
    IdContinue,
    IdStart,
    Ideographic,
    JoinControl,
    LogicalOrderException,
    Lowercase,
    Math,
    NoncharacterCodePoint,
    PatternSyntax,
    PatternWhiteSpace,
    QuotationMark,
    Radical,
    RegionalIndicator,
    SentenceTerminal,
    SoftDotted,
    TerminalPunctuation,
    UnifiedIdeograph,
    Uppercase,
    VariationSelector,
    WhiteSpace,
    XidContinue,
    XidStart,
    // General_Category values
    GcLetter,
    GcCasedLetter,
    GcUppercaseLetter,
    GcLowercaseLetter,
    GcTitlecaseLetter,
    GcModifierLetter,
    GcOtherLetter,
    GcMark,
    GcNonspacingMark,
    GcSpacingMark,
    GcEnclosingMark,
    GcNumber,
    GcDecimalNumber,
    GcLetterNumber,
    GcOtherNumber,
    GcPunctuation,
    GcConnectorPunctuation,
    GcDashPunctuation,
    GcOpenPunctuation,
    GcClosePunctuation,
    GcInitialPunctuation,
    GcFinalPunctuation,
    GcOtherPunctuation,
    GcSymbol,
    GcMathSymbol,
    GcCurrencySymbol,
    GcModifierSymbol,
    GcOtherSymbol,
    GcSeparator,
    GcSpaceSeparator,
    GcLineSeparator,
    GcParagraphSeparator,
    GcOther,
    GcControl,
    GcFormat,
    GcSurrogate,
    GcPrivateUse,
    GcUnassigned,
    // Core Scripts
    ScriptCommon,
    ScriptLatin,
    ScriptGreek,
    ScriptCyrillic,
    ScriptArabic,
    ScriptHebrew,
    ScriptHan,
    ScriptHiragana,
    ScriptKatakana,
    ScriptHangul,
    ScriptDevanagari,
    ScriptThai,
    ScriptArmenian,
    ScriptGeorgian,
    ScriptInherited,
    ScriptUnknown,
}

fn parse_gc_value(val: &str) -> Option<UnicodeProp> {
    match val {
        "L" | "Letter" => Some(UnicodeProp::GcLetter),
        "LC" | "Cased_Letter" => Some(UnicodeProp::GcCasedLetter),
        "Lu" | "Uppercase_Letter" => Some(UnicodeProp::GcUppercaseLetter),
        "Ll" | "Lowercase_Letter" => Some(UnicodeProp::GcLowercaseLetter),
        "Lt" | "Titlecase_Letter" => Some(UnicodeProp::GcTitlecaseLetter),
        "Lm" | "Modifier_Letter" => Some(UnicodeProp::GcModifierLetter),
        "Lo" | "Other_Letter" => Some(UnicodeProp::GcOtherLetter),
        "M" | "Mark" | "Combining_Mark" => Some(UnicodeProp::GcMark),
        "Mn" | "Nonspacing_Mark" => Some(UnicodeProp::GcNonspacingMark),
        "Mc" | "Spacing_Mark" => Some(UnicodeProp::GcSpacingMark),
        "Me" | "Enclosing_Mark" => Some(UnicodeProp::GcEnclosingMark),
        "N" | "Number" => Some(UnicodeProp::GcNumber),
        "Nd" | "Decimal_Number" | "digit" => Some(UnicodeProp::GcDecimalNumber),
        "Nl" | "Letter_Number" => Some(UnicodeProp::GcLetterNumber),
        "No" | "Other_Number" => Some(UnicodeProp::GcOtherNumber),
        "P" | "Punctuation" | "punct" => Some(UnicodeProp::GcPunctuation),
        "Pc" | "Connector_Punctuation" => Some(UnicodeProp::GcConnectorPunctuation),
        "Pd" | "Dash_Punctuation" => Some(UnicodeProp::GcDashPunctuation),
        "Ps" | "Open_Punctuation" => Some(UnicodeProp::GcOpenPunctuation),
        "Pe" | "Close_Punctuation" => Some(UnicodeProp::GcClosePunctuation),
        "Pi" | "Initial_Punctuation" => Some(UnicodeProp::GcInitialPunctuation),
        "Pf" | "Final_Punctuation" => Some(UnicodeProp::GcFinalPunctuation),
        "Po" | "Other_Punctuation" => Some(UnicodeProp::GcOtherPunctuation),
        "S" | "Symbol" => Some(UnicodeProp::GcSymbol),
        "Sm" | "Math_Symbol" => Some(UnicodeProp::GcMathSymbol),
        "Sc" | "Currency_Symbol" => Some(UnicodeProp::GcCurrencySymbol),
        "Sk" | "Modifier_Symbol" => Some(UnicodeProp::GcModifierSymbol),
        "So" | "Other_Symbol" => Some(UnicodeProp::GcOtherSymbol),
        "Z" | "Separator" => Some(UnicodeProp::GcSeparator),
        "Zs" | "Space_Separator" => Some(UnicodeProp::GcSpaceSeparator),
        "Zl" | "Line_Separator" => Some(UnicodeProp::GcLineSeparator),
        "Zp" | "Paragraph_Separator" => Some(UnicodeProp::GcParagraphSeparator),
        "C" | "Other" => Some(UnicodeProp::GcOther),
        "Cc" | "Control" | "cntrl" => Some(UnicodeProp::GcControl),
        "Cf" | "Format" => Some(UnicodeProp::GcFormat),
        "Cs" | "Surrogate" => Some(UnicodeProp::GcSurrogate),
        "Co" | "Private_Use" => Some(UnicodeProp::GcPrivateUse),
        "Cn" | "Unassigned" => Some(UnicodeProp::GcUnassigned),
        _ => None,
    }
}

fn parse_binary_prop(name: &str) -> Option<UnicodeProp> {
    match name {
        "ASCII" => Some(UnicodeProp::Ascii),
        "ASCII_Hex_Digit" | "AHex" => Some(UnicodeProp::AsciiHexDigit),
        "Alphabetic" | "Alpha" => Some(UnicodeProp::Alphabetic),
        "Any" => Some(UnicodeProp::Any),
        "Assigned" => Some(UnicodeProp::Assigned),
        "Bidi_Control" | "Bidi_C" => Some(UnicodeProp::BidiControl),
        "Bidi_Mirrored" | "Bidi_M" => Some(UnicodeProp::BidiMirrored),
        "Case_Ignorable" | "CI" => Some(UnicodeProp::CaseIgnorable),
        "Cased" => Some(UnicodeProp::Cased),
        "Changes_When_Casefolded" | "CWCF" => Some(UnicodeProp::ChangesWhenCasefolded),
        "Changes_When_Casemapped" | "CWCM" => Some(UnicodeProp::ChangesWhenCasemapped),
        "Changes_When_Lowercased" | "CWL" => Some(UnicodeProp::ChangesWhenLowercased),
        "Changes_When_NFKC_Casefolded" | "CWKCF" => Some(UnicodeProp::ChangesWhenNfkcCasefolded),
        "Changes_When_Titlecased" | "CWT" => Some(UnicodeProp::ChangesWhenTitlecased),
        "Changes_When_Uppercased" | "CWU" => Some(UnicodeProp::ChangesWhenUppercased),
        "Dash" => Some(UnicodeProp::Dash),
        "Default_Ignorable_Code_Point" | "DI" => Some(UnicodeProp::DefaultIgnorable),
        "Deprecated" | "Dep" => Some(UnicodeProp::Deprecated),
        "Diacritic" | "Dia" => Some(UnicodeProp::Diacritic),
        "Emoji" => Some(UnicodeProp::Emoji),
        "Emoji_Component" | "EComp" => Some(UnicodeProp::EmojiComponent),
        "Emoji_Modifier" | "EMod" => Some(UnicodeProp::EmojiModifier),
        "Emoji_Modifier_Base" | "EBase" => Some(UnicodeProp::EmojiModifierBase),
        "Emoji_Presentation" | "EPres" => Some(UnicodeProp::EmojiPresentation),
        "Extended_Pictographic" | "ExtPict" => Some(UnicodeProp::ExtendedPictographic),
        "Extender" | "Ext" => Some(UnicodeProp::Extender),
        "Grapheme_Base" | "Gr_Base" => Some(UnicodeProp::GraphemeBase),
        "Grapheme_Extend" | "Gr_Ext" => Some(UnicodeProp::GraphemeExtend),
        "Hex_Digit" | "Hex" => Some(UnicodeProp::HexDigit),
        "IDS_Binary_Operator" | "IDSB" => Some(UnicodeProp::IdsBinaryOperator),
        "IDS_Trinary_Operator" | "IDST" => Some(UnicodeProp::IdsTrinaryOperator),
        "ID_Continue" | "IDC" => Some(UnicodeProp::IdContinue),
        "ID_Start" | "IDS" => Some(UnicodeProp::IdStart),
        "Ideographic" | "Ideo" => Some(UnicodeProp::Ideographic),
        "Join_Control" | "Join_C" => Some(UnicodeProp::JoinControl),
        "Logical_Order_Exception" | "LOE" => Some(UnicodeProp::LogicalOrderException),
        "Lowercase" | "Lower" => Some(UnicodeProp::Lowercase),
        "Math" => Some(UnicodeProp::Math),
        "Noncharacter_Code_Point" | "NChar" => Some(UnicodeProp::NoncharacterCodePoint),
        "Pattern_Syntax" | "Pat_Syn" => Some(UnicodeProp::PatternSyntax),
        "Pattern_White_Space" | "Pat_WS" => Some(UnicodeProp::PatternWhiteSpace),
        "Quotation_Mark" | "QMark" => Some(UnicodeProp::QuotationMark),
        "Radical" => Some(UnicodeProp::Radical),
        "Regional_Indicator" | "RI" => Some(UnicodeProp::RegionalIndicator),
        "Sentence_Terminal" | "STerm" => Some(UnicodeProp::SentenceTerminal),
        "Soft_Dotted" | "SD" => Some(UnicodeProp::SoftDotted),
        "Terminal_Punctuation" | "Term" => Some(UnicodeProp::TerminalPunctuation),
        "Unified_Ideograph" | "UIdeo" => Some(UnicodeProp::UnifiedIdeograph),
        "Uppercase" | "Upper" => Some(UnicodeProp::Uppercase),
        "Variation_Selector" | "VS" => Some(UnicodeProp::VariationSelector),
        "White_Space" | "space" => Some(UnicodeProp::WhiteSpace),
        "XID_Continue" | "XIDC" => Some(UnicodeProp::XidContinue),
        "XID_Start" | "XIDS" => Some(UnicodeProp::XidStart),
        _ => None,
    }
}

fn parse_script_value(val: &str) -> Option<UnicodeProp> {
    match val {
        "Common" | "Zyyy" => Some(UnicodeProp::ScriptCommon),
        "Latin" | "Latn" => Some(UnicodeProp::ScriptLatin),
        "Greek" | "Grek" => Some(UnicodeProp::ScriptGreek),
        "Cyrillic" | "Cyrl" => Some(UnicodeProp::ScriptCyrillic),
        "Arabic" | "Arab" => Some(UnicodeProp::ScriptArabic),
        "Hebrew" | "Hebr" => Some(UnicodeProp::ScriptHebrew),
        "Han" | "Hani" => Some(UnicodeProp::ScriptHan),
        "Hiragana" | "Hira" => Some(UnicodeProp::ScriptHiragana),
        "Katakana" | "Kana" => Some(UnicodeProp::ScriptKatakana),
        "Hangul" | "Hang" => Some(UnicodeProp::ScriptHangul),
        "Devanagari" | "Deva" => Some(UnicodeProp::ScriptDevanagari),
        "Thai" => Some(UnicodeProp::ScriptThai),
        "Armenian" | "Armn" => Some(UnicodeProp::ScriptArmenian),
        "Georgian" | "Geor" => Some(UnicodeProp::ScriptGeorgian),
        "Inherited" | "Zinh" | "Qaai" => Some(UnicodeProp::ScriptInherited),
        "Unknown" | "Zzzz" => Some(UnicodeProp::ScriptUnknown),
        _ => None,
    }
}

fn parse_unicode_property_expr(expr: &str) -> Result<UnicodeProp, String> {
    if expr.is_empty()
        || !expr
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'=')
    {
        return Err(format!("Invalid Unicode property expression '{expr}'"));
    }
    if let Some((prop, val)) = expr.split_once('=') {
        if prop.is_empty() || val.is_empty() || val.contains('=') {
            return Err(format!("Invalid Unicode property expression '{expr}'"));
        }
        match prop {
            "General_Category" | "gc" => parse_gc_value(val)
                .ok_or_else(|| format!("Invalid General_Category value '{val}'")),
            "Script" | "sc" | "Script_Extensions" | "scx" => {
                parse_script_value(val).ok_or_else(|| format!("Invalid Script value '{val}'"))
            }
            _ => Err(format!("Invalid Unicode property name '{prop}'")),
        }
    } else {
        parse_binary_prop(expr)
            .or_else(|| parse_gc_value(expr))
            .ok_or_else(|| format!("Unknown Unicode property '{expr}'"))
    }
}

#[inline]
fn is_unicode_white_space(ch: char) -> bool {
    matches!(
        ch,
        '\u{0009}'..='\u{000D}'
            | '\u{0020}'
            | '\u{0085}'
            | '\u{00A0}'
            | '\u{1680}'
            | '\u{2000}'..='\u{200A}'
            | '\u{2028}'
            | '\u{2029}'
            | '\u{202F}'
            | '\u{205F}'
            | '\u{3000}'
    )
}

#[inline]
fn is_space_separator(ch: char) -> bool {
    matches!(
        ch,
        '\u{0020}'
            | '\u{00A0}'
            | '\u{1680}'
            | '\u{2000}'..='\u{200A}'
            | '\u{202F}'
            | '\u{205F}'
            | '\u{3000}'
    )
}

#[inline]
fn is_noncharacter(cp: u32) -> bool {
    (0xFDD0..=0xFDEF).contains(&cp) || (cp & 0xFFFE) == 0xFFFE
}

#[inline]
fn is_private_use(cp: u32) -> bool {
    (0xE000..=0xF8FF).contains(&cp)
        || (0xF0000..=0xFFFFD).contains(&cp)
        || (0x100000..=0x10FFFD).contains(&cp)
}

#[inline]
fn match_unicode_prop_single(prop: UnicodeProp, ch: char) -> bool {
    let cp = ch as u32;
    match prop {
        UnicodeProp::Ascii => cp <= 0x7F,
        UnicodeProp::AsciiHexDigit => ch.is_ascii_hexdigit(),
        UnicodeProp::HexDigit => {
            ch.is_ascii_hexdigit()
                || matches!(cp, 0xFF10..=0xFF19 | 0xFF21..=0xFF26 | 0xFF41..=0xFF46)
        }
        UnicodeProp::Any => true,
        UnicodeProp::WhiteSpace => is_unicode_white_space(ch),
        UnicodeProp::PatternWhiteSpace => matches!(
            cp,
            0x0009..=0x000D | 0x0020 | 0x0085 | 0x200E | 0x200F | 0x2028 | 0x2029
        ),
        UnicodeProp::BidiControl => matches!(
            cp,
            0x061C | 0x200E | 0x200F | 0x202A..=0x202E | 0x2066..=0x2069
        ),
        UnicodeProp::JoinControl => cp == 0x200C || cp == 0x200D,
        UnicodeProp::RegionalIndicator => (0x1F1E6..=0x1F1FF).contains(&cp),
        UnicodeProp::IdsBinaryOperator => {
            (0x2FF0..=0x2FF1).contains(&cp)
                || (0x2FF4..=0x2FFB).contains(&cp)
                || cp == 0x2FFC
                || cp == 0x2FFD
        }
        UnicodeProp::IdsTrinaryOperator => cp == 0x2FF2 || cp == 0x2FF3,
        UnicodeProp::NoncharacterCodePoint => is_noncharacter(cp),
        UnicodeProp::EmojiModifier => (0x1F3FB..=0x1F3FF).contains(&cp),
        UnicodeProp::VariationSelector => {
            cp == 0x180B
                || cp == 0x180C
                || cp == 0x180D
                || cp == 0x180F
                || (0xFE00..=0xFE0F).contains(&cp)
                || (0xE0100..=0xE01EF).contains(&cp)
        }
        UnicodeProp::Alphabetic => ch.is_alphabetic(),
        UnicodeProp::Lowercase => ch.is_lowercase(),
        UnicodeProp::Uppercase => ch.is_uppercase(),
        UnicodeProp::Cased => ch.is_lowercase() || ch.is_uppercase(),
        UnicodeProp::ChangesWhenLowercased => ch.to_lowercase().ne(std::iter::once(ch)),
        UnicodeProp::ChangesWhenUppercased => ch.to_uppercase().ne(std::iter::once(ch)),
        UnicodeProp::ChangesWhenCasefolded | UnicodeProp::ChangesWhenCasemapped => {
            ch.to_lowercase().ne(std::iter::once(ch)) || ch.to_uppercase().ne(std::iter::once(ch))
        }
        UnicodeProp::ChangesWhenTitlecased => ch.to_uppercase().ne(std::iter::once(ch)),
        UnicodeProp::ChangesWhenNfkcCasefolded => ch.to_lowercase().ne(std::iter::once(ch)),
        UnicodeProp::IdStart | UnicodeProp::XidStart => ch.is_alphabetic(),
        UnicodeProp::IdContinue | UnicodeProp::XidContinue => ch.is_alphanumeric() || ch == '_',
        UnicodeProp::Dash => matches!(
            cp,
            0x002D | 0x058A | 0x05BE | 0x1400 | 0x1806 | 0x2010..=0x2015 | 0x2053 | 0x207B
                | 0x208B | 0x2212 | 0x2E17 | 0x2E1A | 0x2E3A | 0x2E3B | 0x2E40 | 0x301C | 0x3030
                | 0x30A0 | 0xFE31 | 0xFE32 | 0xFE58 | 0xFE63 | 0xFF0D | 0x10EAD
        ),
        UnicodeProp::GcControl => ch.is_control(),
        UnicodeProp::GcLineSeparator => cp == 0x2028,
        UnicodeProp::GcParagraphSeparator => cp == 0x2029,
        UnicodeProp::GcSpaceSeparator => is_space_separator(ch),
        UnicodeProp::GcSeparator => cp == 0x2028 || cp == 0x2029 || is_space_separator(ch),
        UnicodeProp::GcPrivateUse => is_private_use(cp),
        UnicodeProp::GcSurrogate => (0xD800..=0xDFFF).contains(&cp),
        UnicodeProp::GcUppercaseLetter => ch.is_uppercase(),
        UnicodeProp::GcLowercaseLetter => ch.is_lowercase(),
        UnicodeProp::GcCasedLetter => ch.is_lowercase() || ch.is_uppercase(),
        UnicodeProp::GcLetter | UnicodeProp::GcOtherLetter => ch.is_alphabetic(),
        UnicodeProp::GcTitlecaseLetter => matches!(
            cp,
            0x01C5 | 0x01C8 | 0x01CB | 0x01F2 | 0x1F88..=0x1F8F | 0x1F98..=0x1F9F
                | 0x1FA8..=0x1FAF | 0x1FBC | 0x1FCC | 0x1FFC
        ),
        UnicodeProp::GcModifierLetter => {
            (0x02B0..=0x02C1).contains(&cp) || (0x02C6..=0x02D1).contains(&cp)
        }
        UnicodeProp::GcDecimalNumber => {
            ch.is_numeric() && ch.is_ascii_digit()
                || matches!(cp, 0x0660..=0x0669 | 0x06F0..=0x06F9 | 0x0966..=0x096F | 0xFF10..=0xFF19)
        }
        UnicodeProp::GcNumber | UnicodeProp::GcLetterNumber | UnicodeProp::GcOtherNumber => {
            ch.is_numeric()
        }
        UnicodeProp::GcPunctuation => {
            ch.is_ascii_punctuation()
                || matches!(cp, 0x2010..=0x2027 | 0x2030..=0x205E | 0x3001..=0x3003 | 0x3008..=0x3011)
        }
        UnicodeProp::GcConnectorPunctuation => matches!(
            cp,
            0x005F | 0x203F | 0x2040 | 0x2054 | 0xFE33 | 0xFE34 | 0xFE4D..=0xFE4F | 0xFF3F
        ),
        UnicodeProp::GcDashPunctuation => {
            matches!(cp, 0x002D | 0x2010..=0x2015 | 0xFE58 | 0xFE63 | 0xFF0D)
        }
        UnicodeProp::GcOpenPunctuation => matches!(
            cp,
            0x0028 | 0x005B | 0x007B | 0x3008 | 0x300A | 0x300C | 0x300E | 0x3010 | 0xFF08 | 0xFF3B | 0xFF5B
        ),
        UnicodeProp::GcClosePunctuation => matches!(
            cp,
            0x0029 | 0x005D | 0x007D | 0x3009 | 0x300B | 0x300D | 0x300F | 0x3011 | 0xFF09 | 0xFF3D | 0xFF5D
        ),
        UnicodeProp::GcInitialPunctuation => {
            matches!(cp, 0x00AB | 0x2018 | 0x201B | 0x201C | 0x201F | 0x2039)
        }
        UnicodeProp::GcFinalPunctuation => {
            matches!(cp, 0x00BB | 0x2019 | 0x201D | 0x203A)
        }
        UnicodeProp::GcOtherPunctuation => {
            ch.is_ascii_punctuation()
                && !matches!(
                    ch,
                    '_' | '-' | '(' | ')' | '[' | ']' | '{' | '}' | '+' | '<' | '=' | '>' | '^' | '`' | '|' | '~' | '$'
                )
        }
        UnicodeProp::GcCurrencySymbol => matches!(
            cp,
            0x0024 | 0x00A2..=0x00A5 | 0x20A0..=0x20CF | 0xFF04 | 0xFFE0 | 0xFFE1 | 0xFFE5 | 0xFFE6
        ),
        UnicodeProp::GcMathSymbol => matches!(
            cp,
            0x002B | 0x003C..=0x003E | 0x007C | 0x007E | 0x00AC | 0x00B1 | 0x00D7 | 0x00F7 | 0x2200..=0x22FF
        ),
        UnicodeProp::GcModifierSymbol => matches!(
            cp,
            0x005E | 0x0060 | 0x00A8 | 0x00AF | 0x00B4 | 0x00B8 | 0x02C2..=0x02C5 | 0x02D2..=0x02DF
        ),
        UnicodeProp::GcSymbol | UnicodeProp::GcOtherSymbol => matches!(
            cp,
            0x0024 | 0x002B | 0x003C..=0x003E | 0x005E | 0x0060 | 0x007C | 0x007E | 0x20A0..=0x2BFF | 0x1F000..=0x1FAFF
        ),
        UnicodeProp::GcMark
        | UnicodeProp::GcNonspacingMark
        | UnicodeProp::GcSpacingMark
        | UnicodeProp::GcEnclosingMark => {
            (0x0300..=0x036F).contains(&cp)
                || (0x1AB0..=0x1AFF).contains(&cp)
                || (0x20D0..=0x20FF).contains(&cp)
                || (0xFE20..=0xFE2F).contains(&cp)
        }
        UnicodeProp::GcFormat => matches!(
            cp,
            0x00AD | 0x061C | 0x200B..=0x200F | 0x202A..=0x202E | 0x2060..=0x206F | 0xFEFF
        ),
        UnicodeProp::GcUnassigned => is_noncharacter(cp) || cp >= 0xE01F0,
        UnicodeProp::GcOther => {
            ch.is_control()
                || is_private_use(cp)
                || is_noncharacter(cp)
                || matches!(cp, 0x00AD | 0x200B..=0x200F | 0xFEFF)
        }
        UnicodeProp::Assigned => !is_noncharacter(cp) && cp < 0xE01F0,
        UnicodeProp::Math => matches!(
            cp,
            0x002B | 0x003C..=0x003E | 0x005E | 0x007C | 0x007E | 0x00AC | 0x00B1 | 0x00D7 | 0x00F7 | 0x2200..=0x22FF
        ),
        UnicodeProp::QuotationMark => matches!(
            cp,
            0x0022 | 0x0027 | 0x00AB | 0x00BB | 0x2018..=0x201F | 0x2039 | 0x203A | 0x300C..=0x300F | 0xFF02 | 0xFF07
        ),
        UnicodeProp::TerminalPunctuation => matches!(
            cp,
            0x0021 | 0x002C | 0x002E | 0x003A | 0x003B | 0x003F | 0x203C | 0x203D | 0x2047..=0x2049 | 0x3001 | 0x3002
        ),
        UnicodeProp::SentenceTerminal => matches!(
            cp,
            0x0021 | 0x002E | 0x003F | 0x203C | 0x203D | 0x2047..=0x2049 | 0x3002 | 0xFF01 | 0xFF0E | 0xFF1F
        ),
        UnicodeProp::Emoji
        | UnicodeProp::EmojiPresentation
        | UnicodeProp::ExtendedPictographic
        | UnicodeProp::EmojiModifierBase
        | UnicodeProp::EmojiComponent => {
            (0x1F300..=0x1FAFF).contains(&cp) || (0x2600..=0x27BF).contains(&cp)
        }
        UnicodeProp::ScriptLatin => {
            ch.is_ascii_alphabetic()
                || (0x00C0..=0x024F).contains(&cp)
                || (0x1E00..=0x1EFF).contains(&cp)
        }
        UnicodeProp::ScriptGreek => {
            (0x0370..=0x03FF).contains(&cp) || (0x1F00..=0x1FFF).contains(&cp)
        }
        UnicodeProp::ScriptCyrillic => (0x0400..=0x052F).contains(&cp),
        UnicodeProp::ScriptArabic => {
            (0x0600..=0x06FF).contains(&cp) || (0x0750..=0x077F).contains(&cp)
        }
        UnicodeProp::ScriptHebrew => (0x0590..=0x05FF).contains(&cp),
        UnicodeProp::ScriptHan => {
            (0x4E00..=0x9FFF).contains(&cp)
                || (0x3400..=0x4DBF).contains(&cp)
                || (0x20000..=0x2A6DF).contains(&cp)
        }
        UnicodeProp::ScriptHiragana => (0x3040..=0x309F).contains(&cp),
        UnicodeProp::ScriptKatakana => (0x30A0..=0x30FF).contains(&cp),
        UnicodeProp::ScriptHangul => {
            (0xAC00..=0xD7AF).contains(&cp) || (0x1100..=0x11FF).contains(&cp)
        }
        UnicodeProp::ScriptDevanagari => (0x0900..=0x097F).contains(&cp),
        UnicodeProp::ScriptThai => (0x0E00..=0x0E7F).contains(&cp),
        UnicodeProp::ScriptArmenian => (0x0530..=0x058F).contains(&cp),
        UnicodeProp::ScriptGeorgian => (0x10A0..=0x10FF).contains(&cp),
        UnicodeProp::ScriptInherited => {
            (0x0300..=0x036F).contains(&cp) || (0x200C..=0x200D).contains(&cp)
        }
        UnicodeProp::ScriptCommon => {
            cp <= 0x40
                || (0x5B..=0x60).contains(&cp)
                || (0x7B..=0xBF).contains(&cp)
                || (0x2000..=0x206F).contains(&cp)
        }
        UnicodeProp::ScriptUnknown => is_noncharacter(cp) || is_private_use(cp),
        UnicodeProp::Ideographic | UnicodeProp::UnifiedIdeograph => {
            (0x4E00..=0x9FFF).contains(&cp) || (0x3400..=0x4DBF).contains(&cp)
        }
        UnicodeProp::BidiMirrored => {
            matches!(ch, '(' | ')' | '[' | ']' | '{' | '}' | '<' | '>' | '«' | '»')
        }
        UnicodeProp::CaseIgnorable => {
            matches!(ch, '\'' | '.' | ':' | '-') || (0x0300..=0x036F).contains(&cp)
        }
        UnicodeProp::DefaultIgnorable => matches!(
            cp,
            0x00AD | 0x034F | 0x061C | 0x115F | 0x1160 | 0x17B4 | 0x17B5 | 0x180B..=0x180F
                | 0x200B..=0x200F | 0x202A..=0x202E | 0x2060..=0x206F | 0x3164 | 0xFE00..=0xFE0F
                | 0xFEFF | 0xFFA0
        ),
        UnicodeProp::Deprecated => matches!(
            cp,
            0x0149 | 0x0673 | 0x0F77 | 0x0F79 | 0x17A3 | 0x17A4 | 0x206A..=0x206F | 0x2329 | 0x232A
        ),
        UnicodeProp::Diacritic => {
            (0x0300..=0x036F).contains(&cp)
                || matches!(cp, 0x005E | 0x0060 | 0x00A8 | 0x00AF | 0x00B4 | 0x00B8)
        }
        UnicodeProp::Extender => matches!(
            cp,
            0x00B7 | 0x02D0 | 0x02D1 | 0x0640 | 0x3005 | 0x3031..=0x3035 | 0x309D | 0x309E | 0x30FC..=0x30FE
        ),
        UnicodeProp::GraphemeBase => !ch.is_control() && !(0x0300..=0x036F).contains(&cp),
        UnicodeProp::GraphemeExtend => {
            (0x0300..=0x036F).contains(&cp) || (0xFE00..=0xFE0F).contains(&cp)
        }
        UnicodeProp::LogicalOrderException => matches!(cp, 0x0E40..=0x0E44 | 0x0EC0..=0x0EC4),
        UnicodeProp::PatternSyntax => ch.is_ascii_punctuation(),
        UnicodeProp::Radical => (0x2E80..=0x2FD5).contains(&cp),
        UnicodeProp::SoftDotted => matches!(ch, 'i' | 'j' | 'į' | 'ї' | 'ј'),
    }
}

#[inline]
fn match_unicode_prop(prop: UnicodeProp, pos: bool, ch: char, ignore_case: bool) -> bool {
    let mut hit = match_unicode_prop_single(prop, ch);
    if !hit && ignore_case {
        if let Some(lc) = ch.to_lowercase().next() {
            if lc != ch && match_unicode_prop_single(prop, lc) {
                hit = true;
            }
        }
        if !hit {
            if let Some(uc) = ch.to_uppercase().next() {
                if uc != ch && match_unicode_prop_single(prop, uc) {
                    hit = true;
                }
            }
        }
    }
    hit == pos
}

// ============================================================================
// Flags, Escaping, Character Predicates, InputText
// ============================================================================

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RegExpFlags {
    pub has_indices: bool,  // d
    pub global: bool,       // g
    pub ignore_case: bool,  // i
    pub multiline: bool,    // m
    pub dot_all: bool,      // s
    pub unicode: bool,      // u
    pub unicode_sets: bool, // v
    pub sticky: bool,       // y
}

impl RegExpFlags {
    pub fn parse(s: &str) -> Result<Self, String> {
        let mut f = Self::default();
        for ch in s.chars() {
            match ch {
                'd' => {
                    if f.has_indices {
                        return Err(format!("Duplicate regular expression flag '{ch}'"));
                    }
                    f.has_indices = true;
                }
                'g' => {
                    if f.global {
                        return Err(format!("Duplicate regular expression flag '{ch}'"));
                    }
                    f.global = true;
                }
                'i' => {
                    if f.ignore_case {
                        return Err(format!("Duplicate regular expression flag '{ch}'"));
                    }
                    f.ignore_case = true;
                }
                'm' => {
                    if f.multiline {
                        return Err(format!("Duplicate regular expression flag '{ch}'"));
                    }
                    f.multiline = true;
                }
                's' => {
                    if f.dot_all {
                        return Err(format!("Duplicate regular expression flag '{ch}'"));
                    }
                    f.dot_all = true;
                }
                'u' => {
                    if f.unicode {
                        return Err(format!("Duplicate regular expression flag '{ch}'"));
                    }
                    f.unicode = true;
                }
                'v' => {
                    if f.unicode_sets {
                        return Err(format!("Duplicate regular expression flag '{ch}'"));
                    }
                    f.unicode_sets = true;
                }
                'y' => {
                    if f.sticky {
                        return Err(format!("Duplicate regular expression flag '{ch}'"));
                    }
                    f.sticky = true;
                }
                _ => return Err(format!("Invalid regular expression flag '{ch}'")),
            }
        }
        if f.unicode && f.unicode_sets {
            return Err("Invalid regular expression flags: cannot combine 'u' and 'v'".into());
        }
        Ok(f)
    }

    pub fn canonical(&self) -> String {
        let mut s = String::with_capacity(8);
        if self.has_indices {
            s.push('d');
        }
        if self.global {
            s.push('g');
        }
        if self.ignore_case {
            s.push('i');
        }
        if self.multiline {
            s.push('m');
        }
        if self.dot_all {
            s.push('s');
        }
        if self.unicode {
            s.push('u');
        }
        if self.unicode_sets {
            s.push('v');
        }
        if self.sticky {
            s.push('y');
        }
        s
    }
}

pub fn escape_regexp_pattern(pat: &str) -> String {
    if pat.is_empty() {
        return "(?:)".to_owned();
    }
    let mut out = String::with_capacity(pat.len() + 4);
    let mut in_class = false;
    let mut escaped = false;
    for ch in pat.chars() {
        if escaped {
            match ch {
                '\n' => out.push('n'),
                '\r' => out.push('r'),
                '\u{2028}' => out.push_str("u2028"),
                '\u{2029}' => out.push_str("u2029"),
                _ => out.push(ch),
            }
            escaped = false;
            continue;
        }
        match ch {
            '\\' => {
                out.push('\\');
                escaped = true;
            }
            '[' => {
                in_class = true;
                out.push('[');
            }
            ']' => {
                in_class = false;
                out.push(']');
            }
            '/' if !in_class => {
                out.push_str("\\/");
            }
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\u{2028}' => out.push_str("\\u2028"),
            '\u{2029}' => out.push_str("\\u2029"),
            _ => out.push(ch),
        }
    }
    out
}

#[inline(always)]
fn is_line_terminator(c: char) -> bool {
    matches!(c, '\n' | '\r' | '\u{2028}' | '\u{2029}')
}

#[inline(always)]
fn is_word_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

#[inline(always)]
fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

#[inline(always)]
fn is_ascii_ws(b: u8) -> bool {
    b == b' ' || b.wrapping_sub(b'\t') <= (b'\r' - b'\t')
}

/// Exact ECMA-262 `\s` (WhiteSpace | LineTerminator). Notably excludes U+0085 (NEL).
#[inline(always)]
fn is_js_whitespace(c: char) -> bool {
    let cp = c as u32;
    if cp <= 0x7F {
        return is_ascii_ws(cp as u8);
    }
    matches!(
        cp,
        0x00A0
            | 0x1680
            | 0x2000..=0x200A
            | 0x2028
            | 0x2029
            | 0x202F
            | 0x205F
            | 0x3000
            | 0xFEFF
    )
}

#[inline(always)]
fn chars_eq(a: char, b: char, ignore_case: bool) -> bool {
    if !ignore_case {
        return a == b;
    }
    if a.is_ascii() && b.is_ascii() {
        return a.eq_ignore_ascii_case(&b);
    }
    a == b || a.to_lowercase().eq(b.to_lowercase()) || a.to_uppercase().eq(b.to_uppercase())
}

pub struct InputText<'a> {
    pub src: &'a str,
    pub chars: Vec<char>,
    pub byte_offsets: Vec<usize>,
    pub utf16_offsets: Vec<usize>,
}

impl<'a> InputText<'a> {
    pub fn new(src: &'a str) -> Self {
        let cap = src.len();
        let mut chars = Vec::with_capacity(cap);
        let mut byte_offsets = Vec::with_capacity(cap + 1);
        let mut utf16_offsets = Vec::with_capacity(cap + 1);
        let mut u16_pos = 0usize;
        for (b_idx, ch) in src.char_indices() {
            chars.push(ch);
            byte_offsets.push(b_idx);
            utf16_offsets.push(u16_pos);
            u16_pos += ch.len_utf16();
        }
        byte_offsets.push(src.len());
        utf16_offsets.push(u16_pos);
        Self {
            src,
            chars,
            byte_offsets,
            utf16_offsets,
        }
    }

    #[inline]
    pub fn utf16_len(&self) -> usize {
        *self.utf16_offsets.last().unwrap()
    }

    #[inline]
    pub fn utf16_to_char_pos(&self, u16_pos: usize) -> Option<usize> {
        let total = self.utf16_len();
        if u16_pos > total {
            return None;
        }
        if self.src.is_ascii() {
            return Some(u16_pos);
        }
        match self.utf16_offsets.binary_search(&u16_pos) {
            Ok(idx) => Some(idx),
            Err(idx) => Some(idx.min(self.chars.len())),
        }
    }

    #[inline]
    pub fn slice(&self, c_start: usize, c_end: usize) -> &'a str {
        &self.src[self.byte_offsets[c_start]..self.byte_offsets[c_end]]
    }
}

// ============================================================================
// 128-bit ASCII Byte Set
// ============================================================================

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct AsciiSet([u64; 2]);

impl AsciiSet {
    const EMPTY: Self = Self([0, 0]);
    const ALL: Self = Self([u64::MAX, u64::MAX]);

    #[inline(always)]
    fn insert(&mut self, b: u8) {
        if b < 128 {
            self.0[(b >> 6) as usize] |= 1u64 << (b & 63);
        }
    }

    #[inline(always)]
    fn contains(&self, b: u8) -> bool {
        // Callers only pass ASCII bytes (< 128); `& 1` guarantees branchless bounds-check elimination.
        (self.0[((b >> 6) as usize) & 1] >> (b & 63)) & 1 != 0
    }

    #[inline(always)]
    fn union(self, other: Self) -> Self {
        Self([self.0[0] | other.0[0], self.0[1] | other.0[1]])
    }

    #[inline(always)]
    fn is_disjoint(self, other: Self) -> bool {
        (self.0[0] & other.0[0]) == 0 && (self.0[1] & other.0[1]) == 0
    }

    #[inline(always)]
    fn is_empty(self) -> bool {
        self.0[0] == 0 && self.0[1] == 0
    }

    #[inline(always)]
    fn is_all(self) -> bool {
        self.0[0] == u64::MAX && self.0[1] == u64::MAX
    }

    #[inline]
    fn singleton(self) -> Option<u8> {
        let c0 = self.0[0].count_ones();
        let c1 = self.0[1].count_ones();
        if c0 + c1 != 1 {
            return None;
        }
        if c0 == 1 {
            Some(self.0[0].trailing_zeros() as u8)
        } else {
            Some(64 + self.0[1].trailing_zeros() as u8)
        }
    }

    fn is_digits(self) -> bool {
        self == Self::digits()
    }

    fn is_space(self) -> bool {
        self == Self::space()
    }

    fn is_word(self) -> bool {
        self == Self::word()
    }

    const fn digits() -> Self {
        // '0' = 48 ..= '9' = 57
        Self([0x03FFu64 << 48, 0])
    }

    const fn space() -> Self {
        // 9..=13 and 32
        Self([(0x1Fu64 << 9) | (1u64 << 32), 0])
    }

    fn word() -> Self {
        let mut s = Self::EMPTY;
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

    fn from_char(ch: char, ic: bool) -> Self {
        let mut s = Self::EMPTY;
        if !ic {
            if ch.is_ascii() {
                s.insert(ch as u8);
            }
            return s;
        }
        if ch.is_ascii() {
            let b = ch as u8;
            s.insert(b.to_ascii_lowercase());
            s.insert(b.to_ascii_uppercase());
            return s;
        }
        for b in 0u8..128 {
            if chars_eq(b as char, ch, true) {
                s.insert(b);
            }
        }
        s
    }

    fn from_dot(dot_all: bool) -> Self {
        if dot_all {
            Self::ALL
        } else {
            // Everything 0..128 except '\n' (10) and '\r' (13)
            Self([u64::MAX & !((1u64 << 10) | (1u64 << 13)), u64::MAX])
        }
    }

    fn from_class_item(item: ClassItem, ic: bool) -> Self {
        match item {
            ClassItem::Digit(true) => Self::digits(),
            ClassItem::Digit(false) => {
                let d = Self::digits();
                Self([!d.0[0], !d.0[1]])
            }
            ClassItem::Space(true) => Self::space(),
            ClassItem::Space(false) => {
                let sp = Self::space();
                Self([!sp.0[0], !sp.0[1]])
            }
            ClassItem::Word(true) => Self::word(),
            ClassItem::Word(false) => {
                let w = Self::word();
                Self([!w.0[0], !w.0[1]])
            }
            _ => {
                let mut s = Self::EMPTY;
                for b in 0u8..128 {
                    if match_class_item(item, b as char, ic) {
                        s.insert(b);
                    }
                }
                s
            }
        }
    }

    fn from_char_class(cc: &CharClassData, ic: bool) -> Self {
        let mut s = Self::EMPTY;
        for b in 0u8..128 {
            if cc.matches(b as char, ic) {
                s.insert(b);
            }
        }
        s
    }
}

// ============================================================================
// AST & Parser (ECMA-262)
// ============================================================================

#[derive(Clone, Copy, Debug)]
enum ClassItem {
    Single(char),
    Range(char, char),
    Digit(bool), // true = \d, false = \D
    Word(bool),  // true = \w, false = \W
    Space(bool), // true = \s, false = \S
    UnicodeProp(UnicodeProp, bool),
}

#[derive(Clone, Debug)]
struct CharClassData {
    negated: bool,
    items: Vec<ClassItem>,
}

#[inline]
fn match_class_item(item: ClassItem, ch: char, ignore_case: bool) -> bool {
    match item {
        ClassItem::Single(c) => chars_eq(ch, c, ignore_case),
        ClassItem::Range(lo, hi) => {
            if ch >= lo && ch <= hi {
                return true;
            }
            if ignore_case {
                if ch.is_ascii() {
                    let l = ch.to_ascii_lowercase();
                    let u = ch.to_ascii_uppercase();
                    return (l >= lo && l <= hi) || (u >= lo && u <= hi);
                }
                let l = ch.to_lowercase().next().unwrap_or(ch);
                let u = ch.to_uppercase().next().unwrap_or(ch);
                return (l >= lo && l <= hi) || (u >= lo && u <= hi);
            }
            false
        }
        ClassItem::Digit(pos) => ch.is_ascii_digit() == pos,
        ClassItem::Word(pos) => is_word_char(ch) == pos,
        ClassItem::Space(pos) => is_js_whitespace(ch) == pos,
        ClassItem::UnicodeProp(prop, pos) => match_unicode_prop(prop, pos, ch, ignore_case),
    }
}

impl CharClassData {
    #[inline]
    fn matches(&self, ch: char, ignore_case: bool) -> bool {
        let mut hit = false;
        for &it in &self.items {
            if match_class_item(it, ch, ignore_case) {
                hit = true;
                break;
            }
        }
        if self.negated {
            !hit
        } else {
            hit
        }
    }
}

#[derive(Clone, Debug)]
enum Node {
    Empty,
    Seq(Vec<Node>),
    Alt(Vec<Node>),
    Char(char),
    Dot,
    AnchorStart,
    AnchorEnd,
    WordBoundary(bool), // true = \B, false = \b
    CharClass(CharClassData),
    BuiltinClass(ClassItem),
    Group {
        index: Option<usize>, // 1-based capturing group index
        body: Box<Node>,
    },
    ModifierGroup {
        set_ic: Option<bool>,
        set_ml: Option<bool>,
        set_dot_all: Option<bool>,
        body: Box<Node>,
    },
    DecimalEscape(u32, String),
    NamedBackref(String),
    Backref(usize), // 1-based capture group index
    Lookaround {
        positive: bool,
        lookbehind: bool,
        body: Box<Node>,
    },
    Repeat {
        body: Box<Node>,
        min: usize,
        max: Option<usize>,
        greedy: bool,
        first_cap: usize, // 0-based inclusive
        last_cap: usize,  // 0-based exclusive
    },
}

struct RxParser {
    chars: Vec<char>,
    pos: usize,
    flags: RegExpFlags,
    capture_count: usize,
    group_names: Vec<Option<String>>,
    depth: usize,
}

impl RxParser {
    fn new(pattern: &str, flags: RegExpFlags) -> Self {
        Self {
            chars: pattern.chars().collect(),
            pos: 0,
            flags,
            capture_count: 0,
            group_names: Vec::new(),
            depth: 0,
        }
    }

    #[inline]
    fn is_unicode(&self) -> bool {
        self.flags.unicode || self.flags.unicode_sets
    }

    #[inline]
    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    #[inline]
    fn bump(&mut self) -> Option<char> {
        let c = self.chars.get(self.pos).copied()?;
        self.pos += 1;
        Some(c)
    }

    fn parse(mut self) -> Result<(Node, usize, Vec<Option<String>>), String> {
        let ast = self.parse_disjunction()?;
        if let Some(ch) = self.peek() {
            return Err(format!("Unexpected character '{ch}' in regular expression"));
        }
        let total_caps = self.capture_count;
        let names = self.group_names;
        let finalized = finalize_node(ast, total_caps, &names, self.flags)?;
        Ok((finalized, total_caps, names))
    }

    fn parse_disjunction(&mut self) -> Result<Node, String> {
        let first = self.parse_alternative()?;
        if self.peek() != Some('|') {
            return Ok(first);
        }
        let mut alts = vec![first];
        while self.peek() == Some('|') {
            self.pos += 1;
            alts.push(self.parse_alternative()?);
        }
        Ok(Node::Alt(alts))
    }

    fn parse_alternative(&mut self) -> Result<Node, String> {
        let mut items = Vec::new();
        while let Some(ch) = self.peek() {
            if ch == '|' || ch == ')' {
                break;
            }
            items.push(self.parse_term()?);
        }
        match items.len() {
            0 => Ok(Node::Empty),
            1 => Ok(items.pop().unwrap()),
            _ => Ok(Node::Seq(items)),
        }
    }

    fn parse_term(&mut self) -> Result<Node, String> {
        let first_cap = self.capture_count;
        let (node, quantifiable) = self.parse_atom_or_assertion()?;
        let last_cap = self.capture_count;
        if let Some((min, max, greedy)) = self.try_parse_quantifier()? {
            if !quantifiable {
                return Err("Nothing to repeat in regular expression".into());
            }
            return Ok(Node::Repeat {
                body: Box::new(node),
                min,
                max,
                greedy,
                first_cap,
                last_cap,
            });
        }
        Ok(node)
    }

    fn parse_atom_or_assertion(&mut self) -> Result<(Node, bool), String> {
        let ch = self
            .bump()
            .ok_or_else(|| "Unexpected end of regular expression".to_owned())?;
        match ch {
            '^' => Ok((Node::AnchorStart, false)),
            '$' => Ok((Node::AnchorEnd, false)),
            '.' => Ok((Node::Dot, true)),
            '*' | '+' | '?' => Err(format!("Nothing to repeat before '{ch}'")),
            '{' => {
                self.pos -= 1;
                if self.try_parse_quantifier()?.is_some() {
                    return Err("Nothing to repeat before '{'".into());
                }
                self.pos += 1;
                if self.is_unicode() {
                    return Err("Lone quantifier bracket '{'".into());
                }
                Ok((Node::Char('{'), true))
            }
            '}' | ']' => {
                if self.is_unicode() {
                    return Err(format!("Lone bracket '{ch}' in unicode RegExp"));
                }
                Ok((Node::Char(ch), true))
            }
            '[' => {
                let cc = self.parse_char_class()?;
                Ok((Node::CharClass(cc), true))
            }
            '(' => self.parse_group(),
            '\\' => self.parse_escape(),
            _ => Ok((Node::Char(ch), true)),
        }
    }

    fn parse_group(&mut self) -> Result<(Node, bool), String> {
        if self.depth >= MAX_REGEXP_NESTING {
            return Err("Regular expression nesting too deep".into());
        }
        self.depth += 1;
        let res = self.parse_group_inner();
        self.depth -= 1;
        res
    }

    fn parse_group_inner(&mut self) -> Result<(Node, bool), String> {
        let (node, quantifiable) = if self.peek() == Some('?') {
            self.pos += 1;
            match self.bump() {
                Some(':') => {
                    let body = self.parse_disjunction()?;
                    (
                        Node::Group {
                            index: None,
                            body: Box::new(body),
                        },
                        true,
                    )
                }
                Some('=') => {
                    let body = self.parse_disjunction()?;
                    (
                        Node::Lookaround {
                            positive: true,
                            lookbehind: false,
                            body: Box::new(body),
                        },
                        !self.is_unicode(),
                    )
                }
                Some('!') => {
                    let body = self.parse_disjunction()?;
                    (
                        Node::Lookaround {
                            positive: false,
                            lookbehind: false,
                            body: Box::new(body),
                        },
                        !self.is_unicode(),
                    )
                }
                Some('<') => match self.peek() {
                    Some('=') => {
                        self.pos += 1;
                        let body = self.parse_disjunction()?;
                        (
                            Node::Lookaround {
                                positive: true,
                                lookbehind: true,
                                body: Box::new(body),
                            },
                            false,
                        )
                    }
                    Some('!') => {
                        self.pos += 1;
                        let body = self.parse_disjunction()?;
                        (
                            Node::Lookaround {
                                positive: false,
                                lookbehind: true,
                                body: Box::new(body),
                            },
                            false,
                        )
                    }
                    _ => {
                        let mut name = String::new();
                        while let Some(c) = self.bump() {
                            if c == '>' {
                                break;
                            }
                            name.push(c);
                        }
                        if name.is_empty() {
                            return Err("Invalid capture group name".into());
                        }
                        if self
                            .group_names
                            .iter()
                            .any(|n| n.as_deref() == Some(name.as_str()))
                        {
                            return Err(format!("Duplicate capture group name '{name}'"));
                        }
                        if self.capture_count >= MAX_REGEXP_CAPTURES {
                            return Err("Too many capture groups in regular expression".into());
                        }
                        self.capture_count += 1;
                        let idx = self.capture_count;
                        self.group_names.push(Some(name));
                        let body = self.parse_disjunction()?;
                        (
                            Node::Group {
                                index: Some(idx),
                                body: Box::new(body),
                            },
                            true,
                        )
                    }
                },
                Some(first_mod @ ('i' | 'm' | 's' | '-')) => {
                    let mut add_ic = false;
                    let mut add_ml = false;
                    let mut add_s = false;
                    let mut rem_ic = false;
                    let mut rem_ml = false;
                    let mut rem_s = false;
                    let mut in_remove = false;
                    let mut count = 0usize;
                    let mut cur = Some(first_mod);
                    let mut saw_colon = false;
                    while let Some(mc) = cur {
                        match mc {
                            ':' => {
                                saw_colon = true;
                                break;
                            }
                            '-' => {
                                if in_remove {
                                    return Err("Duplicate '-' in RegExp modifier group".into());
                                }
                                in_remove = true;
                            }
                            'i' => {
                                if add_ic || rem_ic {
                                    return Err("Duplicate 'i' modifier in RegExp group".into());
                                }
                                if in_remove {
                                    rem_ic = true;
                                } else {
                                    add_ic = true;
                                }
                                count += 1;
                            }
                            'm' => {
                                if add_ml || rem_ml {
                                    return Err("Duplicate 'm' modifier in RegExp group".into());
                                }
                                if in_remove {
                                    rem_ml = true;
                                } else {
                                    add_ml = true;
                                }
                                count += 1;
                            }
                            's' => {
                                if add_s || rem_s {
                                    return Err("Duplicate 's' modifier in RegExp group".into());
                                }
                                if in_remove {
                                    rem_s = true;
                                } else {
                                    add_s = true;
                                }
                                count += 1;
                            }
                            _ => {
                                return Err(format!("Invalid modifier '{mc}' in RegExp group"));
                            }
                        }
                        cur = self.bump();
                    }
                    if !saw_colon || count == 0 {
                        return Err("Invalid RegExp modifier group".into());
                    }
                    let set_ic = if add_ic {
                        Some(true)
                    } else if rem_ic {
                        Some(false)
                    } else {
                        None
                    };
                    let set_ml = if add_ml {
                        Some(true)
                    } else if rem_ml {
                        Some(false)
                    } else {
                        None
                    };
                    let set_dot_all = if add_s {
                        Some(true)
                    } else if rem_s {
                        Some(false)
                    } else {
                        None
                    };
                    let body = self.parse_disjunction()?;
                    (
                        Node::ModifierGroup {
                            set_ic,
                            set_ml,
                            set_dot_all,
                            body: Box::new(body),
                        },
                        true,
                    )
                }
                _ => return Err("Invalid group in regular expression".into()),
            }
        } else {
            if self.capture_count >= MAX_REGEXP_CAPTURES {
                return Err("Too many capture groups in regular expression".into());
            }
            self.capture_count += 1;
            let idx = self.capture_count;
            self.group_names.push(None);
            let body = self.parse_disjunction()?;
            (
                Node::Group {
                    index: Some(idx),
                    body: Box::new(body),
                },
                true,
            )
        };
        if self.bump() != Some(')') {
            return Err("Unterminated group in regular expression".into());
        }
        Ok((node, quantifiable))
    }

    fn try_parse_quantifier(&mut self) -> Result<Option<(usize, Option<usize>, bool)>, String> {
        let Some(ch) = self.peek() else {
            return Ok(None);
        };
        let (min, max) = match ch {
            '*' => {
                self.pos += 1;
                (0usize, None)
            }
            '+' => {
                self.pos += 1;
                (1usize, None)
            }
            '?' => {
                self.pos += 1;
                (0usize, Some(1))
            }
            '{' => {
                let saved = self.pos;
                self.pos += 1;
                let n_start = self.pos;
                while self.peek().is_some_and(|c| c.is_ascii_digit()) {
                    self.pos += 1;
                }
                if self.pos == n_start {
                    self.pos = saved;
                    return Ok(None);
                }
                let n_str: String = self.chars[n_start..self.pos].iter().collect();
                let min_val = n_str.parse::<usize>().unwrap_or(usize::MAX);
                match self.peek() {
                    Some('}') => {
                        self.pos += 1;
                        (min_val, Some(min_val))
                    }
                    Some(',') => {
                        self.pos += 1;
                        if self.peek() == Some('}') {
                            self.pos += 1;
                            (min_val, None)
                        } else {
                            let m_start = self.pos;
                            while self.peek().is_some_and(|c| c.is_ascii_digit()) {
                                self.pos += 1;
                            }
                            if self.pos == m_start || self.peek() != Some('}') {
                                self.pos = saved;
                                return Ok(None);
                            }
                            let m_str: String = self.chars[m_start..self.pos].iter().collect();
                            let max_val = m_str.parse::<usize>().unwrap_or(usize::MAX);
                            self.pos += 1;
                            if max_val < min_val {
                                return Err("Numbers out of order in {} quantifier".into());
                            }
                            (min_val, Some(max_val))
                        }
                    }
                    _ => {
                        self.pos = saved;
                        return Ok(None);
                    }
                }
            }
            _ => return Ok(None),
        };
        let greedy = if self.peek() == Some('?') {
            self.pos += 1;
            false
        } else {
            true
        };
        Ok(Some((min, max, greedy)))
    }

    fn parse_hex(&mut self, count: usize) -> Option<u32> {
        if self.pos + count > self.chars.len() {
            return None;
        }
        let mut v = 0u32;
        for i in 0..count {
            let d = self.chars[self.pos + i].to_digit(16)?;
            v = (v << 4) | d;
        }
        self.pos += count;
        Some(v)
    }

    fn parse_unicode_prop(&mut self, positive: bool) -> Result<ClassItem, String> {
        if self.bump() != Some('{') {
            return Err("Invalid Unicode property escape: expected '{'".into());
        }
        let start = self.pos;
        while let Some(c) = self.peek() {
            if c == '}' {
                let expr: String = self.chars[start..self.pos].iter().collect();
                self.pos += 1;
                let prop = parse_unicode_property_expr(&expr)?;
                return Ok(ClassItem::UnicodeProp(prop, positive));
            }
            self.pos += 1;
        }
        Err("Unterminated Unicode property escape".into())
    }

    fn parse_unicode_escape(&mut self) -> Result<Option<char>, String> {
        if self.peek() == Some('{') && self.is_unicode() {
            let saved = self.pos;
            self.pos += 1;
            let h_start = self.pos;
            while self.peek().is_some_and(|c| c != '}') {
                self.pos += 1;
            }
            if self.peek() != Some('}') || self.pos == h_start {
                return Err("Invalid unicode escape in regular expression".into());
            }
            let hex: String = self.chars[h_start..self.pos].iter().collect();
            self.pos += 1;
            match u32::from_str_radix(&hex, 16) {
                Ok(cp) if cp <= 0x10_FFFF => Ok(Some(char::from_u32(cp).unwrap_or('\u{FFFD}'))),
                _ => {
                    self.pos = saved;
                    Err("Invalid unicode escape in regular expression".into())
                }
            }
        } else {
            let saved = self.pos;
            if let Some(code) = self.parse_hex(4) {
                if (0xD800..=0xDBFF).contains(&code)
                    && self.pos + 2 <= self.chars.len()
                    && self.chars[self.pos] == '\\'
                    && self.chars[self.pos + 1] == 'u'
                {
                    let s2 = self.pos;
                    self.pos += 2;
                    if let Some(low) = self.parse_hex(4) {
                        if (0xDC00..=0xDFFF).contains(&low) {
                            let cp = 0x10000 + (((code - 0xD800) << 10) | (low - 0xDC00));
                            return Ok(Some(char::from_u32(cp).unwrap_or('\u{FFFD}')));
                        }
                    }
                    self.pos = s2;
                }
                Ok(Some(char::from_u32(code).unwrap_or('\u{FFFD}')))
            } else {
                self.pos = saved;
                if self.is_unicode() {
                    Err("Invalid unicode escape in regular expression".into())
                } else {
                    Ok(None)
                }
            }
        }
    }

    fn parse_escape(&mut self) -> Result<(Node, bool), String> {
        let ch = self.bump().ok_or_else(|| "\\ at end of pattern".to_owned())?;
        match ch {
            'b' => Ok((Node::WordBoundary(false), false)),
            'B' => Ok((Node::WordBoundary(true), false)),
            'd' => Ok((Node::BuiltinClass(ClassItem::Digit(true)), true)),
            'D' => Ok((Node::BuiltinClass(ClassItem::Digit(false)), true)),
            'w' => Ok((Node::BuiltinClass(ClassItem::Word(true)), true)),
            'W' => Ok((Node::BuiltinClass(ClassItem::Word(false)), true)),
            's' => Ok((Node::BuiltinClass(ClassItem::Space(true)), true)),
            'S' => Ok((Node::BuiltinClass(ClassItem::Space(false)), true)),
            'n' => Ok((Node::Char('\n'), true)),
            'r' => Ok((Node::Char('\r'), true)),
            't' => Ok((Node::Char('\t'), true)),
            'f' => Ok((Node::Char('\x0C'), true)),
            'v' => Ok((Node::Char('\x0B'), true)),
            '0' => {
                if self.peek().is_some_and(|c| c.is_ascii_digit()) {
                    if self.is_unicode() {
                        return Err("Invalid decimal escape in unicode RegExp".into());
                    }
                    let mut val = 0u32;
                    for _ in 0..2 {
                        if let Some(d) = self.peek().and_then(|c| c.to_digit(8)) {
                            val = val * 8 + d;
                            self.pos += 1;
                        } else {
                            break;
                        }
                    }
                    Ok((Node::Char(char::from_u32(val).unwrap_or('\0')), true))
                } else {
                    Ok((Node::Char('\0'), true))
                }
            }
            '1'..='9' => {
                let mut digits = String::new();
                digits.push(ch);
                while self.peek().is_some_and(|c| c.is_ascii_digit()) {
                    digits.push(self.bump().unwrap());
                }
                let n = digits.parse::<u32>().unwrap_or(u32::MAX);
                Ok((Node::DecimalEscape(n, digits), true))
            }
            'k' if self.peek() == Some('<') => {
                let saved = self.pos;
                self.pos += 1;
                let mut name = String::new();
                let mut closed = false;
                while let Some(c) = self.bump() {
                    if c == '>' {
                        closed = true;
                        break;
                    }
                    name.push(c);
                }
                if closed && !name.is_empty() {
                    Ok((Node::NamedBackref(name), true))
                } else {
                    self.pos = saved;
                    if self.is_unicode() {
                        Err("Invalid named backreference".into())
                    } else {
                        Ok((Node::Char('k'), true))
                    }
                }
            }
            'p' | 'P' if self.is_unicode() => {
                let item = self.parse_unicode_prop(ch == 'p')?;
                Ok((Node::BuiltinClass(item), true))
            }
            'c' => {
                if let Some(c) = self.peek().filter(|c| c.is_ascii_alphabetic()) {
                    self.pos += 1;
                    let code = (c as u32) % 32;
                    Ok((Node::Char(char::from_u32(code).unwrap_or('\0')), true))
                } else if self.is_unicode() {
                    Err("Invalid control escape".into())
                } else {
                    Ok((Node::Char('c'), true))
                }
            }
            'x' => {
                if let Some(code) = self.parse_hex(2) {
                    Ok((Node::Char(char::from_u32(code).unwrap_or('\u{FFFD}')), true))
                } else if self.is_unicode() {
                    Err("Invalid hex escape in regular expression".into())
                } else {
                    Ok((Node::Char('x'), true))
                }
            }
            'u' => {
                if let Some(c) = self.parse_unicode_escape()? {
                    Ok((Node::Char(c), true))
                } else {
                    Ok((Node::Char('u'), true))
                }
            }
            other => {
                if self.is_unicode()
                    && !matches!(
                        other,
                        '^' | '$'
                            | '\\'
                            | '.'
                            | '*'
                            | '+'
                            | '?'
                            | '('
                            | ')'
                            | '['
                            | ']'
                            | '{'
                            | '}'
                            | '|'
                            | '/'
                    )
                {
                    return Err(format!("Invalid escape '\\{other}' in unicode RegExp"));
                }
                Ok((Node::Char(other), true))
            }
        }
    }

    fn parse_class_atom(&mut self) -> Result<ClassItem, String> {
        let ch = self
            .bump()
            .ok_or_else(|| "Unterminated character class".to_owned())?;
        if ch != '\\' {
            return Ok(ClassItem::Single(ch));
        }
        let esc = self
            .bump()
            .ok_or_else(|| "Unterminated character class".to_owned())?;
        match esc {
            'd' => Ok(ClassItem::Digit(true)),
            'D' => Ok(ClassItem::Digit(false)),
            'w' => Ok(ClassItem::Word(true)),
            'W' => Ok(ClassItem::Word(false)),
            's' => Ok(ClassItem::Space(true)),
            'S' => Ok(ClassItem::Space(false)),
            'b' => Ok(ClassItem::Single('\x08')),
            'n' => Ok(ClassItem::Single('\n')),
            'r' => Ok(ClassItem::Single('\r')),
            't' => Ok(ClassItem::Single('\t')),
            'f' => Ok(ClassItem::Single('\x0C')),
            'v' => Ok(ClassItem::Single('\x0B')),
            '0' => {
                if self.peek().is_some_and(|c| c.is_ascii_digit()) {
                    if self.is_unicode() {
                        return Err("Invalid escape in character class".into());
                    }
                    let mut val = 0u32;
                    for _ in 0..2 {
                        if let Some(d) = self.peek().and_then(|c| c.to_digit(8)) {
                            val = val * 8 + d;
                            self.pos += 1;
                        } else {
                            break;
                        }
                    }
                    Ok(ClassItem::Single(char::from_u32(val).unwrap_or('\0')))
                } else {
                    Ok(ClassItem::Single('\0'))
                }
            }
            'p' | 'P' if self.is_unicode() => self.parse_unicode_prop(esc == 'p'),
            'c' => {
                if let Some(c) = self.peek().filter(|c| c.is_ascii_alphabetic()) {
                    self.pos += 1;
                    Ok(ClassItem::Single(
                        char::from_u32((c as u32) % 32).unwrap_or('\0'),
                    ))
                } else if self.is_unicode() {
                    Err("Invalid control escape in character class".into())
                } else {
                    Ok(ClassItem::Single('c'))
                }
            }
            'x' => {
                if let Some(code) = self.parse_hex(2) {
                    Ok(ClassItem::Single(char::from_u32(code).unwrap_or('\u{FFFD}')))
                } else if self.is_unicode() {
                    Err("Invalid hex escape in character class".into())
                } else {
                    Ok(ClassItem::Single('x'))
                }
            }
            'u' => {
                if let Some(c) = self.parse_unicode_escape()? {
                    Ok(ClassItem::Single(c))
                } else {
                    Ok(ClassItem::Single('u'))
                }
            }
            other => {
                if self.is_unicode()
                    && !matches!(
                        other,
                        '^' | '$'
                            | '\\'
                            | '.'
                            | '*'
                            | '+'
                            | '?'
                            | '('
                            | ')'
                            | '['
                            | ']'
                            | '{'
                            | '}'
                            | '|'
                            | '/'
                            | '-'
                    )
                {
                    return Err(format!(
                        "Invalid escape '\\{other}' in unicode character class"
                    ));
                }
                Ok(ClassItem::Single(other))
            }
        }
    }

    fn parse_char_class(&mut self) -> Result<CharClassData, String> {
        let negated = if self.peek() == Some('^') {
            self.pos += 1;
            true
        } else {
            false
        };
        let mut items = Vec::new();
        while let Some(ch) = self.peek() {
            if ch == ']' {
                self.pos += 1;
                return Ok(CharClassData { negated, items });
            }
            let first = self.parse_class_atom()?;
            if self.peek() == Some('-') && self.chars.get(self.pos + 1).copied() != Some(']') {
                self.pos += 1;
                let second = self.parse_class_atom()?;
                match (first, second) {
                    (ClassItem::Single(lo), ClassItem::Single(hi)) => {
                        if lo > hi {
                            return Err("Range out of order in character class".into());
                        }
                        items.push(ClassItem::Range(lo, hi));
                    }
                    _ => {
                        if self.is_unicode() {
                            return Err("Invalid character class range".into());
                        }
                        items.push(first);
                        items.push(ClassItem::Single('-'));
                        items.push(second);
                    }
                }
            } else {
                items.push(first);
            }
        }
        Err("Unterminated character class".into())
    }
}

fn finalize_node(
    node: Node,
    total_caps: usize,
    group_names: &[Option<String>],
    flags: RegExpFlags,
) -> Result<Node, String> {
    match node {
        Node::Seq(xs) => {
            let mut out = Vec::with_capacity(xs.len());
            for x in xs {
                let fx = finalize_node(x, total_caps, group_names, flags)?;
                match fx {
                    Node::Empty => {}
                    Node::Seq(inner) => out.extend(inner),
                    other => out.push(other),
                }
            }
            match out.len() {
                0 => Ok(Node::Empty),
                1 => Ok(out.pop().unwrap()),
                _ => Ok(Node::Seq(out)),
            }
        }
        Node::Alt(xs) => {
            let mut out = Vec::with_capacity(xs.len());
            for x in xs {
                out.push(finalize_node(x, total_caps, group_names, flags)?);
            }
            if out.len() == 1 {
                Ok(out.pop().unwrap())
            } else {
                Ok(Node::Alt(out))
            }
        }
        Node::Group { index: None, body } => finalize_node(*body, total_caps, group_names, flags),
        Node::Group { index, body } => Ok(Node::Group {
            index,
            body: Box::new(finalize_node(*body, total_caps, group_names, flags)?),
        }),
        Node::ModifierGroup {
            set_ic,
            set_ml,
            set_dot_all,
            body,
        } => Ok(Node::ModifierGroup {
            set_ic,
            set_ml,
            set_dot_all,
            body: Box::new(finalize_node(*body, total_caps, group_names, flags)?),
        }),
        Node::Lookaround {
            positive,
            lookbehind,
            body,
        } => Ok(Node::Lookaround {
            positive,
            lookbehind,
            body: Box::new(finalize_node(*body, total_caps, group_names, flags)?),
        }),
        Node::Repeat {
            body,
            min,
            max,
            greedy,
            first_cap,
            last_cap,
        } => Ok(Node::Repeat {
            body: Box::new(finalize_node(*body, total_caps, group_names, flags)?),
            min,
            max,
            greedy,
            first_cap,
            last_cap,
        }),
        Node::DecimalEscape(n, digits) => {
            if n >= 1 && (n as usize) <= total_caps {
                Ok(Node::Backref(n as usize))
            } else if flags.unicode || flags.unicode_sets {
                Err(format!("Invalid decimal escape '\\{digits}'"))
            } else {
                let bytes = digits.as_bytes();
                let mut val = 0u32;
                let mut consumed = 0usize;
                for &b in bytes {
                    if (b'0'..=b'7').contains(&b) && val * 8 + (b - b'0') as u32 <= 255 {
                        val = val * 8 + (b - b'0') as u32;
                        consumed += 1;
                    } else {
                        break;
                    }
                }
                if consumed == 0 {
                    let mut seq: Vec<Node> = digits.chars().map(Node::Char).collect();
                    return Ok(if seq.len() == 1 {
                        seq.pop().unwrap()
                    } else {
                        Node::Seq(seq)
                    });
                }
                let mut seq = vec![Node::Char(char::from_u32(val).unwrap_or('\0'))];
                for ch in digits[consumed..].chars() {
                    seq.push(Node::Char(ch));
                }
                Ok(if seq.len() == 1 {
                    seq.pop().unwrap()
                } else {
                    Node::Seq(seq)
                })
            }
        }
        Node::NamedBackref(name) => {
            if let Some(pos) = group_names
                .iter()
                .position(|n| n.as_deref() == Some(name.as_str()))
            {
                Ok(Node::Backref(pos + 1))
            } else {
                Err(format!("Invalid named capture referenced '\\k<{name}>'"))
            }
        }
        other => Ok(other),
    }
}

// ============================================================================
// SWAR Fast Byte & Literal Search (Zero External Dependencies)
// ============================================================================

/// Rough inverse-frequency rank for ASCII bytes in English/code/logs:
/// lower score = rarer byte = better prefilter anchor.
fn ascii_rarity(b: u8) -> u8 {
    match b {
        b' ' | b'e' | b't' | b'a' | b'o' | b'i' | b'n' | b's' | b'r' => 9,
        b'h' | b'l' | b'd' | b'c' | b'u' | b'm' | b'p' | b'0'..=b'9' => 7,
        b'f' | b'g' | b'w' | b'y' | b'b' | b'v' | b'k' | b'/' | b'.' | b'-' => 5,
        b'A'..=b'Z' | b'x' | b'j' | b'q' | b'z' => 3,
        b'=' | b'_' | b':' | b'?' | b'&' | b'@' | b'#' | b'$' | b'%' | b'"' | b'\'' => 1,
        _ => 2,
    }
}

fn pick_rare_pair(needle: &[u8], ic: bool) -> (usize, u8, bool, usize, u8, bool) {
    let mut best_idx = 0usize;
    let mut best_score = 255u8;
    let mut second_idx = if needle.len() > 1 { needle.len() - 1 } else { 0 };
    let mut second_score = 255u8;
    for (i, &b) in needle.iter().enumerate() {
        let is_letter = b.is_ascii_alphabetic();
        let mut score = ascii_rarity(b);
        if ic && is_letter {
            // Prefer non-letter anchor when case-insensitive so we can use exact SSE2/SWAR scan
            score = score.saturating_add(20);
        }
        if score < best_score {
            if best_score < 255 && needle[best_idx] != b {
                second_idx = best_idx;
                second_score = best_score;
            }
            best_idx = i;
            best_score = score;
        } else if i != best_idx && score < second_score && needle[best_idx] != b {
            second_idx = i;
            second_score = score;
        }
    }
    if second_idx == best_idx && needle.len() > 1 {
        second_idx = if best_idx == 0 { needle.len() - 1 } else { 0 };
    }
    let b1 = needle[best_idx];
    let exact1 = !ic || !b1.is_ascii_alphabetic();
    let b2 = needle[second_idx];
    let exact2 = !ic || !b2.is_ascii_alphabetic();
    (
        best_idx,
        if exact1 { b1 } else { b1.to_ascii_lowercase() },
        exact1,
        second_idx,
        if exact2 { b2 } else { b2.to_ascii_lowercase() },
        exact2,
    )
}

#[inline(always)]
fn find_byte_swar(haystack: &[u8], needle: u8) -> Option<usize> {
    let len = haystack.len();
    let mut i = 0usize;
    #[cfg(target_arch = "x86_64")]
    {
        if len >= 16 {
            use std::arch::x86_64::*;
            // SAFETY: SSE2 is guaranteed on every x86_64 CPU.
            unsafe {
                let ptr = haystack.as_ptr();
                let vn = _mm_set1_epi8(needle as i8);
                while i + 16 <= len {
                    let chunk = _mm_loadu_si128(ptr.add(i) as *const __m128i);
                    let mask = _mm_movemask_epi8(_mm_cmpeq_epi8(chunk, vn)) as u32;
                    if mask != 0 {
                        return Some(i + mask.trailing_zeros() as usize);
                    }
                    i += 16;
                }
            }
        }
    }
    if len - i >= 8 {
        let mask = (needle as u64).wrapping_mul(0x0101_0101_0101_0101u64);
        while i + 8 <= len {
            let chunk = u64::from_ne_bytes(haystack[i..i + 8].try_into().unwrap());
            let x = chunk ^ mask;
            let hit = x.wrapping_sub(0x0101_0101_0101_0101u64) & !x & 0x8080_8080_8080_8080u64;
            if hit != 0 {
                #[cfg(target_endian = "little")]
                let off = (hit.trailing_zeros() >> 3) as usize;
                #[cfg(target_endian = "big")]
                let off = (hit.leading_zeros() >> 3) as usize;
                return Some(i + off);
            }
            i += 8;
        }
    }
    while i < len {
        if haystack[i] == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[inline(always)]
fn find_byte_icase_swar(haystack: &[u8], lower_letter: u8) -> Option<usize> {
    // Only valid when `lower_letter` is b'a'..=b'z': `(b | 0x20) == lower_letter` matches BOTH
    // `lower_letter` and its ASCII uppercase counterpart and NO other ASCII byte!
    let len = haystack.len();
    let mut i = 0usize;
    #[cfg(target_arch = "x86_64")]
    {
        if len >= 16 {
            use std::arch::x86_64::*;
            // SAFETY: SSE2 is guaranteed on every x86_64 CPU.
            unsafe {
                let ptr = haystack.as_ptr();
                let vn = _mm_set1_epi8(lower_letter as i8);
                let v20 = _mm_set1_epi8(0x20);
                while i + 16 <= len {
                    let chunk = _mm_loadu_si128(ptr.add(i) as *const __m128i);
                    let lowered = _mm_or_si128(chunk, v20);
                    let mask = _mm_movemask_epi8(_mm_cmpeq_epi8(lowered, vn)) as u32;
                    if mask != 0 {
                        return Some(i + mask.trailing_zeros() as usize);
                    }
                    i += 16;
                }
            }
        }
    }
    if len - i >= 8 {
        let mask = (lower_letter as u64).wrapping_mul(0x0101_0101_0101_0101u64);
        while i + 8 <= len {
            let chunk = u64::from_ne_bytes(haystack[i..i + 8].try_into().unwrap());
            let x = (chunk | 0x2020_2020_2020_2020u64) ^ mask;
            let hit = x.wrapping_sub(0x0101_0101_0101_0101u64) & !x & 0x8080_8080_8080_8080u64;
            if hit != 0 {
                #[cfg(target_endian = "little")]
                let off = (hit.trailing_zeros() >> 3) as usize;
                #[cfg(target_endian = "big")]
                let off = (hit.leading_zeros() >> 3) as usize;
                return Some(i + off);
            }
            i += 8;
        }
    }
    while i < len {
        if (haystack[i] | 0x20) == lower_letter {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[inline(always)]
fn eq_literal_icase(hay: &[u8], lower_lit: &[u8]) -> bool {
    debug_assert_eq!(hay.len(), lower_lit.len());
    for i in 0..lower_lit.len() {
        let hb = hay[i];
        let lb = lower_lit[i];
        if hb != lb && hb.to_ascii_lowercase() != lb {
            return false;
        }
    }
    true
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn find_literal_rare(
    haystack: &[u8],
    start: usize,
    needle: &[u8],
    rare_idx: usize,
    rare_byte: u8,
    rare_exact: bool,
    rare2_idx: usize,
    rare2_byte: u8,
    rare2_exact: bool,
    ic: bool,
) -> Option<usize> {
    let nlen = needle.len();
    if nlen == 0 {
        return if start <= haystack.len() {
            Some(start)
        } else {
            None
        };
    }
    if start + nlen > haystack.len() {
        return None;
    }
    if nlen == 1 {
        let rel = if rare_exact {
            find_byte_swar(&haystack[start..], rare_byte)?
        } else {
            find_byte_icase_swar(&haystack[start..], rare_byte)?
        };
        return Some(start + rel);
    }
    let limit = haystack.len() - nlen + 1;
    let mut i = start;

    // Dual-rare-byte SSE2 filter on x86_64: rejects false single-byte hits (e.g. `=` in URLs/logs)
    // at 16 bytes/cycle before ever touching the full literal compare!
    #[cfg(target_arch = "x86_64")]
    if rare_exact && rare2_exact && i + 16 <= limit {
        use std::arch::x86_64::*;
        // SAFETY: SSE2 is guaranteed on every x86_64 CPU.
        // Invariant `i + 16 <= limit = haystack.len() - nlen + 1` guarantees
        // `i + idx + 16 <= haystack.len()` for any `idx < nlen`.
        unsafe {
            let ptr = haystack.as_ptr();
            let v1 = _mm_set1_epi8(rare_byte as i8);
            let v2 = _mm_set1_epi8(rare2_byte as i8);
            while i + 16 <= limit {
                let c1 = _mm_loadu_si128(ptr.add(i + rare_idx) as *const __m128i);
                let c2 = _mm_loadu_si128(ptr.add(i + rare2_idx) as *const __m128i);
                let eq = _mm_and_si128(_mm_cmpeq_epi8(c1, v1), _mm_cmpeq_epi8(c2, v2));
                let mut mask = _mm_movemask_epi8(eq) as u32;
                while mask != 0 {
                    let off = mask.trailing_zeros() as usize;
                    let cand = i + off;
                    let ok = if !ic {
                        &haystack[cand..cand + nlen] == needle
                    } else {
                        eq_literal_icase(&haystack[cand..cand + nlen], needle)
                    };
                    if ok {
                        return Some(cand);
                    }
                    mask &= mask - 1;
                }
                i += 16;
            }
        }
    }

    let tail = nlen - 1 - rare_idx;
    let end = haystack.len() - tail;
    let mut pos = i + rare_idx;
    while pos < end {
        let rel = if rare_exact {
            find_byte_swar(&haystack[pos..end], rare_byte)?
        } else {
            find_byte_icase_swar(&haystack[pos..end], rare_byte)?
        };
        let hit = pos + rel;
        let cand = hit - rare_idx;
        let ok = if !ic {
            haystack[cand + rare2_idx] == rare2_byte && &haystack[cand..cand + nlen] == needle
        } else {
            eq_literal_icase(&haystack[cand..cand + nlen], needle)
        };
        if ok {
            return Some(cand);
        }
        pos = hit + 1;
    }
    None
}

// ============================================================================
// Static Follow-Set & First-Set Analysis (Possessive Promotion & Prefilters)
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct FollowSet {
    can_match_empty: bool,
    must_end_at_eof: bool,
    always_matches_immediately: bool,
    has_assert: bool,
    first_bytes: AsciiSet,
}

impl FollowSet {
    const END_OF_MATCH: Self = Self {
        can_match_empty: true,
        must_end_at_eof: false,
        always_matches_immediately: true,
        has_assert: false,
        first_bytes: AsciiSet::EMPTY,
    };

    const UNKNOWN: Self = Self {
        can_match_empty: true,
        must_end_at_eof: false,
        always_matches_immediately: false,
        has_assert: true,
        first_bytes: AsciiSet::ALL,
    };

    /// Returns true if a greedy repetition of `body_set` followed by `self` can NEVER succeed by
    /// backtracking fewer characters from `body_set`.
    #[inline]
    fn allows_possessive(&self, body_set: AsciiSet) -> bool {
        if self.has_assert {
            return false;
        }
        if self.always_matches_immediately {
            return true;
        }
        if !body_set.is_disjoint(self.first_bytes) {
            return false;
        }
        !self.can_match_empty || self.must_end_at_eof
    }

    /// Returns true if a greedy optional `(body)?` whose non-empty body starts with `body_first`
    /// is 100% deterministic (never needs to backtrack from taking `body` to skipping `body`).
    #[inline]
    fn allows_deterministic_optional(&self, body_first: AsciiSet) -> bool {
        if self.has_assert || body_first.is_empty() {
            return false;
        }
        if !body_first.is_disjoint(self.first_bytes) {
            return false;
        }
        !self.can_match_empty || self.must_end_at_eof
    }
}

/// Sound summary of an AST node when executed on ASCII input under `flags = (ic, ml, dot_all)`.
fn summarize_node(node: &Node, flags: (bool, bool, bool)) -> FollowSet {
    let (ic, ml, dot_all) = flags;
    match node {
        Node::Empty => FollowSet {
            can_match_empty: true,
            must_end_at_eof: false,
            always_matches_immediately: true,
            has_assert: false,
            first_bytes: AsciiSet::EMPTY,
        },
        Node::Char(c) => FollowSet {
            can_match_empty: false,
            must_end_at_eof: false,
            always_matches_immediately: false,
            has_assert: false,
            first_bytes: AsciiSet::from_char(*c, ic),
        },
        Node::Dot => FollowSet {
            can_match_empty: false,
            must_end_at_eof: false,
            always_matches_immediately: false,
            has_assert: false,
            first_bytes: AsciiSet::from_dot(dot_all),
        },
        Node::CharClass(cc) => FollowSet {
            can_match_empty: false,
            must_end_at_eof: false,
            always_matches_immediately: false,
            has_assert: false,
            first_bytes: AsciiSet::from_char_class(cc, ic),
        },
        Node::BuiltinClass(it) => FollowSet {
            can_match_empty: false,
            must_end_at_eof: false,
            always_matches_immediately: false,
            has_assert: false,
            first_bytes: AsciiSet::from_class_item(*it, ic),
        },
        Node::AnchorEnd if !ml => FollowSet {
            can_match_empty: true,
            must_end_at_eof: true,
            always_matches_immediately: false,
            has_assert: false,
            first_bytes: AsciiSet::EMPTY,
        },
        Node::AnchorStart | Node::AnchorEnd | Node::WordBoundary(_) | Node::Lookaround { .. } => {
            FollowSet {
                can_match_empty: true,
                must_end_at_eof: false,
                always_matches_immediately: false,
                has_assert: true,
                first_bytes: AsciiSet::EMPTY,
            }
        }
        Node::Backref(_) => FollowSet::UNKNOWN,
        Node::Group { body, .. } => summarize_node(body, flags),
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
            summarize_node(body, nf)
        }
        Node::Seq(xs) => {
            let mut acc = FollowSet::END_OF_MATCH;
            for x in xs.iter().rev() {
                acc = compose_follow(summarize_node(x, flags), acc);
            }
            acc
        }
        Node::Alt(xs) => {
            if xs.is_empty() {
                return FollowSet::END_OF_MATCH;
            }
            let mut first_bytes = AsciiSet::EMPTY;
            let mut can_match_empty = false;
            let mut must_end_at_eof = true;
            let mut has_assert = false;
            let mut all_imm = true;
            for x in xs {
                let s = summarize_node(x, flags);
                first_bytes = first_bytes.union(s.first_bytes);
                can_match_empty |= s.can_match_empty;
                must_end_at_eof &= s.must_end_at_eof;
                has_assert |= s.has_assert;
                all_imm &= s.always_matches_immediately;
            }
            FollowSet {
                can_match_empty,
                must_end_at_eof: can_match_empty && must_end_at_eof,
                always_matches_immediately: all_imm,
                has_assert,
                first_bytes,
            }
        }
        Node::Repeat {
            body, min, max, ..
        } => {
            if *max == Some(0) {
                return FollowSet::END_OF_MATCH;
            }
            let bs = summarize_node(body, flags);
            let can_empty = *min == 0 || bs.can_match_empty;
            FollowSet {
                can_match_empty: can_empty,
                must_end_at_eof: *min > 0 && bs.must_end_at_eof,
                always_matches_immediately: false,
                has_assert: bs.has_assert,
                first_bytes: bs.first_bytes,
            }
        }
        Node::DecimalEscape(_, _) | Node::NamedBackref(_) => FollowSet::UNKNOWN,
    }
}

fn compose_follow(first: FollowSet, second: FollowSet) -> FollowSet {
    if !first.can_match_empty {
        return FollowSet {
            can_match_empty: false,
            must_end_at_eof: false,
            always_matches_immediately: false,
            has_assert: first.has_assert,
            first_bytes: first.first_bytes,
        };
    }
    let first_bytes = first.first_bytes.union(second.first_bytes);
    let can_match_empty = second.can_match_empty;
    let has_assert = first.has_assert || second.has_assert;
    let must_end_at_eof = if has_assert {
        false
    } else if first.must_end_at_eof && second.can_match_empty && first.first_bytes.is_empty() {
        true
    } else {
        first.first_bytes.is_empty() && second.must_end_at_eof
    };
    let always_matches_immediately =
        first.always_matches_immediately && second.always_matches_immediately;
    FollowSet {
        can_match_empty,
        must_end_at_eof,
        always_matches_immediately,
        has_assert,
        first_bytes,
    }
}

/// If `node` consumes strictly one ASCII byte matching `AsciiSet` (with NO captures/asserts),
/// returns that `AsciiSet`.
fn node_single_ascii_set(node: &Node, flags: (bool, bool, bool)) -> Option<AsciiSet> {
    let (ic, ml, dot_all) = flags;
    match node {
        Node::Char(c) => Some(AsciiSet::from_char(*c, ic)),
        Node::Dot => Some(AsciiSet::from_dot(dot_all)),
        Node::CharClass(cc) => Some(AsciiSet::from_char_class(cc, ic)),
        Node::BuiltinClass(it) => Some(AsciiSet::from_class_item(*it, ic)),
        Node::Group { index: None, body } => node_single_ascii_set(body, flags),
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
            node_single_ascii_set(body, nf)
        }
        _ => None,
    }
}

/// Returns true iff every matching path of `node` is anchored at index 0 (`^` with `!multiline`).
fn is_anchored_start(node: &Node, ml: bool) -> bool {
    match node {
        Node::AnchorStart => !ml,
        Node::Seq(xs) => xs.first().is_some_and(|x| is_anchored_start(x, ml)),
        Node::Alt(xs) => !xs.is_empty() && xs.iter().all(|x| is_anchored_start(x, ml)),
        Node::Group { body, .. } => is_anchored_start(body, ml),
        Node::ModifierGroup { set_ml, body, .. } => {
            is_anchored_start(body, set_ml.unwrap_or(ml))
        }
        _ => false,
    }
}

/// Extract pure ASCII literal bytes from an AST node (e.g. a branch of `Alt` like `GET`, `POST`).
/// Returns `None` if the node contains anything other than ASCII `Char`s (or has captures/modifier changes).
fn extract_pure_ascii_literal(node: &Node, ic: bool, out: &mut Vec<u8>) -> bool {
    match node {
        Node::Char(c) if c.is_ascii() => {
            let b = *c as u8;
            out.push(if ic { b.to_ascii_lowercase() } else { b });
            true
        }
        Node::Seq(xs) => {
            for x in xs {
                if !extract_pure_ascii_literal(x, ic, out) {
                    return false;
                }
            }
            true
        }
        Node::Group { index: None, body } => extract_pure_ascii_literal(body, ic, out),
        _ => false,
    }
}

// ============================================================================
// ASCII Bytecode Engine (Zero-Allocation Fast Path)
// ============================================================================

#[derive(Clone, Debug)]
struct LiteralAltData {
    first_bytes: AsciiSet,
    ic: bool,
    prefix_free: bool,
    /// Each branch is `(offset_in_literals, byte_len)` in ECMA-262 left-to-right priority order.
    branches: Vec<(u32, u16)>,
}

const TPL_DIGIT: u8 = 128;
const TPL_SPACE: u8 = 129;
const TPL_WORD: u8 = 130;
const TPL_ANY: u8 = 131;
const TPL_DOT_NO_NL: u8 = 132;
const TPL_ICASE_BASE: u8 = 133; // 133..159 => 'a'..='z'
const TPL_CLASS_BASE: u8 = 160; // 160..255 => ascii_classes[t - 160]

#[inline(always)]
fn match_template(slice: &[u8], tpl: &[u8], classes: &[AsciiSet]) -> bool {
    debug_assert_eq!(slice.len(), tpl.len());
    for i in 0..tpl.len() {
        let t = tpl[i];
        let b = slice[i];
        if t < 128 {
            if b != t {
                return false;
            }
        } else if t == TPL_DIGIT {
            if !b.is_ascii_digit() {
                return false;
            }
        } else if t == TPL_SPACE {
            if !is_ascii_ws(b) {
                return false;
            }
        } else if t == TPL_WORD {
            if !is_word_byte(b) {
                return false;
            }
        } else if t == TPL_ANY {
            // matches any ASCII byte
        } else if t == TPL_DOT_NO_NL {
            if b == b'\n' || b == b'\r' {
                return false;
            }
        } else if t < TPL_CLASS_BASE {
            if (b | 0x20) != (b'a' + (t - TPL_ICASE_BASE)) {
                return false;
            }
        } else if !classes[(t - TPL_CLASS_BASE) as usize].contains(b) {
            return false;
        }
    }
    true
}

#[derive(Clone, Copy, Debug)]
struct SwarBlock {
    offset: u16,
    exact_mask: u64,
    exact_val: u64,
    digit_mask: u64,
}

#[inline(always)]
fn match_swar_template(slice: &[u8], blocks: &[SwarBlock]) -> bool {
    for blk in blocks {
        let o = blk.offset as usize;
        let c = u64::from_ne_bytes(slice[o..o + 8].try_into().unwrap());
        if (c & blk.exact_mask) != blk.exact_val {
            return false;
        }
        let dm = blk.digit_mask;
        if dm != 0 {
            let d = c & dm;
            let exp = 0x3030_3030_3030_3030u64 & dm;
            let add6 = 0x0606_0606_0606_0606u64 & dm;
            let hi = (d & 0xF0F0_F0F0_F0F0_F0F0u64) ^ exp;
            let lo = ((d.wrapping_add(add6)) & 0xF0F0_F0F0_F0F0_F0F0u64) ^ exp;
            if (hi | lo) != 0 {
                return false;
            }
        }
    }
    true
}

/// Compute SWAR fast-scan metadata for an `AsciiSet`:
/// - `0`: matches EVERY byte in `0x21..=0x7F` (e.g. `\S`)
/// - `33..=127`: matches EVERY byte in `0x21..=0x7F` EXCEPT that single byte (e.g. `[^\s?]`, `[^\s"]`)
/// - `255`: general bitset (no SWAR shortcut)
fn compute_swar_class_excl(set: AsciiSet) -> u8 {
    if set.contains(b' ') {
        return 255;
    }
    let mut excl = 0u8;
    for b in 33u8..128 {
        if !set.contains(b) {
            if excl != 0 {
                return 255;
            }
            excl = b;
        }
    }
    excl
}

#[inline(always)]
fn scan_class_possessive(
    bytes: &[u8],
    mut pos: usize,
    limit: usize,
    set: AsciiSet,
    swar_excl: u8,
) -> usize {
    if swar_excl != 255 {
        #[cfg(target_arch = "x86_64")]
        {
            if pos + 16 <= limit {
                use std::arch::x86_64::*;
                // SAFETY: SSE2 is baseline on every x86_64 CPU.
                // Since `bytes` is ASCII (`0x00..=0x7F`), `_mm_cmpgt_epi8(c, 0x20)` is 0xFF
                // for EVERY byte in `0x21..=0x7F` and 0x00 for `0x00..=0x20`.
                unsafe {
                    let ptr = bytes.as_ptr();
                    let v20 = _mm_set1_epi8(0x20);
                    if swar_excl == 0 {
                        while pos + 16 <= limit {
                            let c = _mm_loadu_si128(ptr.add(pos) as *const __m128i);
                            let ok = _mm_movemask_epi8(_mm_cmpgt_epi8(c, v20)) as u32;
                            if ok != 0xFFFF {
                                return pos + ((!ok) & 0xFFFF).trailing_zeros() as usize;
                            }
                            pos += 16;
                        }
                    } else {
                        let vex = _mm_set1_epi8(swar_excl as i8);
                        while pos + 16 <= limit {
                            let c = _mm_loadu_si128(ptr.add(pos) as *const __m128i);
                            let gt20 = _mm_cmpgt_epi8(c, v20);
                            let not_ex = _mm_andnot_si128(_mm_cmpeq_epi8(c, vex), gt20);
                            let ok = _mm_movemask_epi8(not_ex) as u32;
                            if ok != 0xFFFF {
                                return pos + ((!ok) & 0xFFFF).trailing_zeros() as usize;
                            }
                            pos += 16;
                        }
                    }
                }
            }
        }
        if swar_excl == 0 {
            while pos + 8 <= limit {
                let c = u64::from_ne_bytes(bytes[pos..pos + 8].try_into().unwrap());
                if (c.wrapping_sub(0x2121_2121_2121_2121u64) & 0x8080_8080_8080_8080u64) != 0 {
                    break;
                }
                pos += 8;
            }
        } else {
            let emask = (swar_excl as u64).wrapping_mul(0x0101_0101_0101_0101u64);
            while pos + 8 <= limit {
                let c = u64::from_ne_bytes(bytes[pos..pos + 8].try_into().unwrap());
                let low = c.wrapping_sub(0x2121_2121_2121_2121u64) & 0x8080_8080_8080_8080u64;
                let x = c ^ emask;
                let eq = x.wrapping_sub(0x0101_0101_0101_0101u64) & !x & 0x8080_8080_8080_8080u64;
                if (low | eq) != 0 {
                    break;
                }
                pos += 8;
            }
        }
    }
    let s0 = set.0[0];
    let s1 = set.0[1];
    while pos < limit {
        let b = bytes[pos];
        let w = if b < 64 { s0 } else { s1 };
        if ((w >> (b & 63)) & 1) == 0 {
            break;
        }
        pos += 1;
    }
    pos
}

#[derive(Clone, Copy, Debug)]
enum AsciiInst {
    Byte(u8),
    ByteIcase(u8), // stored lowercased
    Literal {
        off: u32,
        len: u16,
    },
    LiteralIcase {
        off: u32,
        len: u16,
    },
    /// Fused fixed-width sequence of bytes / classes / exact counts (1 bounds check, 1 dispatch!)
    FixedTemplate {
        off: u32,
        len: u16,
    },
    /// Branchless 64-bit SWAR fixed-width literal+digit template (`len >= 8`)
    SwarTemplate {
        blk_off: u16,
        blk_len: u16,
        byte_len: u16,
    },
    /// Capture-wrapped SWAR template: `SaveStart(cap) + SwarTemplate + SaveEnd(cap)`
    CapSwarTemplate {
        cap: u16,
        blk_off: u16,
        blk_len: u16,
        byte_len: u16,
    },
    /// Fused `Literal` + `RepeatDigitPossessive(min, MAX)` (e.g. `token=tok_\d+`, `u_\d+`)
    LiteralThenDigits {
        off: u32,
        len: u16,
        min: u32,
    },
    /// Capture-wrapped `LiteralThenDigits`
    CapLiteralThenDigits {
        cap: u16,
        off: u32,
        len: u16,
        min: u32,
    },
    /// Fused `Byte(byte)` + `RepeatClassPossessive(cid, min, MAX)` (e.g. `\/[^\s?]+`)
    ByteThenClassPossessive {
        byte: u8,
        cid: u16,
        min: u32,
    },
    /// Capture-wrapped `ByteThenClassPossessive`
    CapByteThenClassPossessive {
        cap: u16,
        byte: u8,
        cid: u16,
        min: u32,
    },
    /// Deterministic optional capture `(\?[^\s"]+)` -> 5 insts in 1!
    OptCapByteThenClassPossessive {
        cap: u16,
        byte: u8,
        cid: u16,
        min: u32,
    },
    /// Fused `\s+` + `Literal` (e.g. `\s+HTTP/2"`, `\s+uid=`)
    RepeatSpaceThenLiteral {
        min: u32,
        off: u32,
        len: u16,
    },
    /// Capture-wrapped `LiteralAlt`
    CapLiteralAlt {
        cap: u16,
        alt_idx: u16,
    },
    /// Capture-wrapped `RepeatDigitExact`
    CapRepeatDigitExact {
        cap: u16,
        count: u32,
    },
    /// Capture-wrapped `RepeatDigitPossessive`
    CapRepeatDigitPossessive {
        cap: u16,
        min: u32,
        max: u32,
    },
/// Fused `SaveStart(cap)` + `parts` repetitions of `\d+` separated by `delim` + `SaveEnd(cap)`
    /// (e.g. IPv4 `(\d+\.\d+\.\d+\.\d+)`, semver `(\d+\.\d+\.\d+)`, dates/times).
    CapRepeatDigitDelimited {
        cap: u16,
        parts: u8,
        delim: u8,
    },
    /// Fused `SaveStart(cap)` + `\d{min,}` + `SaveEnd(cap)` + `Literal(off, len)` (e.g. `(\d+)ms`).
    CapDigitsThenLiteral {
        cap: u16,
        min: u32,
        off: u32,
        len: u16,
    },
    /// Fused `AnchorEnd` + `Match` (1 dispatch!)
    MatchAtEnd,
    AnyByte,
    DotNoNl,
    Class(u16),
    Digit,
    Space,
    Word,
    RepeatClassExact {
        cid: u16,
        count: u32,
    },
    RepeatDigitExact(u32),
    RepeatClassPossessive {
        cid: u16,
        min: u32,
        max: u32,
    },
    RepeatDigitPossessive {
        min: u32,
        max: u32,
    },
    RepeatSpacePossessive {
        min: u32,
        max: u32,
    },
    /// Fused `\d+` followed by exact delimiter byte (e.g. `\d+\.` in IPv4/semver)
    RepeatDigitUntilByte {
        min: u32,
        byte: u8,
    },
    /// Fused `\s+` followed by exact delimiter byte (e.g. `\s+"`, `\s+/`)
    RepeatSpaceUntilByte {
        min: u32,
        byte: u8,
    },
    /// Fused possessive class repeat followed by exact delimiter byte
    RepeatClassUntilByte {
        cid: u16,
        min: u32,
        byte: u8,
    },
    RepeatClassGreedy {
        cid: u16,
        min: u32,
        max: u32,
    },
    RepeatClassLazy {
        cid: u16,
        min: u32,
        max: u32,
    },
    LiteralAlt(u16),
    JumpUnlessByte {
        byte: u8,
        skip_pc: u32,
    },
    JumpUnlessClass {
        cid: u16,
        skip_pc: u32,
    },
    AnchorStart,
    AnchorStartMl,
    AnchorEnd,
    AnchorEndMl,
    WordBoundary(bool),
    Fail,
    SaveStart(u16),
    SaveEnd(u16),
    Backref {
        group: u16,
        ic: bool,
    },
    Split {
        first: u32,
        second: u32,
    },
    Jump(u32),
    LoopInit(u16),
    LoopHead {
        slot: u16,
        min: u32,
        max: u32,
        greedy: bool,
        body_pc: u32,
        after_pc: u32,
    },
    LoopEnter {
        slot: u16,
        min: u32,
        first_cap: u16,
        last_cap: u16,
    },
    LoopTail {
        slot: u16,
        head_pc: u32,
    },
    Lookahead {
        positive: bool,
        sub_pc: u32,
        after_pc: u32,
    },
    Lookbehind {
        positive: bool,
        sub_pc: u32,
        after_pc: u32,
    },
    Match,
}

#[derive(Clone, Copy, Debug)]
enum Prefilter {
    None,
    /// Regex starts with `^` (non-multiline): ONLY test position 0!
    AnchoredStart,
    /// Whole pattern is strictly `Literal(off, len) + \d{min,}` (0 bytecode dispatch!)
    WholeLiteralThenDigits {
        off: u32,
        len: u16,
        rare_idx: u16,
        rare_byte: u8,
        rare_exact: bool,
        rare2_idx: u16,
        rare2_byte: u8,
        rare2_exact: bool,
        min: u32,
    },
    /// Leading exact/icase literal at start of pattern; `resume_pc` can skip re-matching it
    /// when `skip_bytes > 0`.
    LiteralPrefix {
        off: u32,
        len: u16,
        rare_idx: u16,
        rare_byte: u8,
        rare_exact: bool,
        rare2_idx: u16,
        rare2_byte: u8,
        rare2_exact: bool,
        ic: bool,
        resume_pc: u32,
        skip_bytes: u16,
    },
    /// Pattern must start with a single byte (exact).
    SingleByte(u8),
    /// Pattern must start with a byte in `AsciiSet`.
    FirstBytes(AsciiSet),
}

struct AsciiCompiler {
    code: Vec<AsciiInst>,
    classes: Vec<AsciiSet>,
    class_swar_excl: Vec<u8>,
    literals: Vec<u8>,
    templates: Vec<u8>,
    swar_blocks: Vec<SwarBlock>,
    literal_alts: Vec<LiteralAltData>,
    num_loops: usize,
    has_backtracking: bool,
    has_backrefs: bool,
    has_lookbehind: bool,
}

impl AsciiCompiler {
    fn new() -> Self {
        Self {
            code: Vec::with_capacity(32),
            classes: Vec::new(),
            class_swar_excl: Vec::new(),
            literals: Vec::new(),
            templates: Vec::new(),
            swar_blocks: Vec::new(),
            literal_alts: Vec::new(),
            num_loops: 0,
            has_backtracking: false,
            has_backrefs: false,
            has_lookbehind: false,
        }
    }

    fn intern_class(&mut self, set: AsciiSet) -> u16 {
        if let Some(pos) = self.classes.iter().position(|&s| s == set) {
            return pos as u16;
        }
        let id = self.classes.len() as u16;
        self.classes.push(set);
        self.class_swar_excl.push(compute_swar_class_excl(set));
        id
    }

    fn push_literal(&mut self, bytes: &[u8]) -> (u32, u16) {
        let off = self.literals.len() as u32;
        self.literals.extend_from_slice(bytes);
        (off, bytes.len() as u16)
    }

    fn emit_single_set(&mut self, set: AsciiSet) {
        if set.is_empty() {
            self.code.push(AsciiInst::Fail);
        } else if set.is_all() {
            self.code.push(AsciiInst::AnyByte);
        } else if let Some(b) = set.singleton() {
            self.code.push(AsciiInst::Byte(b));
        } else if set == AsciiSet::from_dot(false) {
            self.code.push(AsciiInst::DotNoNl);
        } else if set.is_digits() {
            self.code.push(AsciiInst::Digit);
        } else if set.is_space() {
            self.code.push(AsciiInst::Space);
        } else if set.is_word() {
            self.code.push(AsciiInst::Word);
        } else {
            let cid = self.intern_class(set);
            self.code.push(AsciiInst::Class(cid));
        }
    }

    fn emit_node(&mut self, node: &Node, flags: (bool, bool, bool), follow: FollowSet) {
        if self.code.len() > MAX_REGEXP_CODE || self.num_loops > MAX_REGEXP_LOOPS {
            return;
        }
        let (ic, ml, dot_all) = flags;
        match node {
            Node::Empty => {}
            Node::Seq(xs) => {
                // Precompute suffix follow sets right-to-left
                let mut follows = vec![FollowSet::END_OF_MATCH; xs.len()];
                let mut cur = follow;
                for i in (0..xs.len()).rev() {
                    follows[i] = cur;
                    cur = compose_follow(summarize_node(&xs[i], flags), cur);
                }

                // Walk items, coalescing consecutive ASCII `Char` nodes into `Literal` / `LiteralIcase`
                let mut i = 0usize;
                let mut lit_buf: Vec<u8> = Vec::new();
                while i < xs.len() {
                    if let Node::Char(c) = xs[i] {
                        if c.is_ascii() {
                            let start = i;
                            lit_buf.clear();
                            while i < xs.len() {
                                if let Node::Char(ch) = xs[i] {
                                    if ch.is_ascii() && lit_buf.len() < u16::MAX as usize {
                                        let b = ch as u8;
                                        lit_buf.push(if ic { b.to_ascii_lowercase() } else { b });
                                        i += 1;
                                        continue;
                                    }
                                }
                                break;
                            }
                            if lit_buf.len() == 1 {
                                let b = lit_buf[0];
                                if ic && b.is_ascii_alphabetic() {
                                    self.code.push(AsciiInst::ByteIcase(b));
                                } else {
                                    self.code.push(AsciiInst::Byte(b));
                                }
                            } else {
                                let has_alpha = ic && lit_buf.iter().any(|b| b.is_ascii_alphabetic());
                                let (off, len) = self.push_literal(&lit_buf);
                                if has_alpha {
                                    self.code.push(AsciiInst::LiteralIcase { off, len });
                                } else {
                                    self.code.push(AsciiInst::Literal { off, len });
                                }
                            }
                            debug_assert!(i > start);
                            continue;
                        }
                    }
                    self.emit_node(&xs[i], flags, follows[i]);
                    i += 1;
                }
            }
            Node::Alt(xs) => {
                if xs.is_empty() {
                    return;
                }
                // Try specialized `LiteralAlt` when all branches are non-empty pure ASCII literals
                if xs.len() >= 2 && xs.len() <= 64 && self.literal_alts.len() < u16::MAX as usize {
                    let mut branch_bytes: Vec<Vec<u8>> = Vec::with_capacity(xs.len());
                    let mut all_ok = true;
                    for b in xs {
                        let mut buf = Vec::new();
                        if extract_pure_ascii_literal(b, ic, &mut buf)
                            && !buf.is_empty()
                            && buf.len() <= u16::MAX as usize
                        {
                            branch_bytes.push(buf);
                        } else {
                            all_ok = false;
                            break;
                        }
                    }
                    if all_ok {
                        let mut first_bytes = AsciiSet::EMPTY;
                        let mut prefix_free = true;
                        for (bi, a) in branch_bytes.iter().enumerate() {
                            let fb = a[0];
                            if ic && fb.is_ascii_alphabetic() {
                                first_bytes.insert(fb.to_ascii_lowercase());
                                first_bytes.insert(fb.to_ascii_uppercase());
                            } else {
                                first_bytes.insert(fb);
                            }
                            for (bj, b) in branch_bytes.iter().enumerate() {
                                if bi != bj && (b.starts_with(a) || a.starts_with(b)) {
                                    prefix_free = false;
                                }
                            }
                        }
                        let mut branches = Vec::with_capacity(branch_bytes.len());
                        for buf in &branch_bytes {
                            branches.push(self.push_literal(buf));
                        }
                        let alt_idx = self.literal_alts.len() as u16;
                        if !prefix_free {
                            self.has_backtracking = true;
                        }
                        self.literal_alts.push(LiteralAltData {
                            first_bytes,
                            ic,
                            prefix_free,
                            branches,
                        });
                        self.code.push(AsciiInst::LiteralAlt(alt_idx));
                        return;
                    }
                }

                // General alternation
                self.has_backtracking = true;
                let mut end_jumps = Vec::with_capacity(xs.len());
                for (i, branch) in xs.iter().enumerate() {
                    let is_last = i + 1 == xs.len();
                    if !is_last {
                        let split_idx = self.code.len();
                        self.code.push(AsciiInst::Split {
                            first: (split_idx + 1) as u32,
                            second: 0,
                        });
                        self.emit_node(branch, flags, follow);
                        let j_end = self.code.len();
                        self.code.push(AsciiInst::Jump(0));
                        end_jumps.push(j_end);
                        let next_branch = self.code.len() as u32;
                        if let AsciiInst::Split { ref mut second, .. } = self.code[split_idx] {
                            *second = next_branch;
                        }
                    } else {
                        self.emit_node(branch, flags, follow);
                    }
                }
                let after_pc = self.code.len() as u32;
                for j in end_jumps {
                    self.code[j] = AsciiInst::Jump(after_pc);
                }
            }
            Node::Char(c) => {
                if c.is_ascii() {
                    let b = *c as u8;
                    if ic && b.is_ascii_alphabetic() {
                        self.code.push(AsciiInst::ByteIcase(b.to_ascii_lowercase()));
                    } else {
                        self.code.push(AsciiInst::Byte(b));
                    }
                } else {
                    self.emit_single_set(AsciiSet::from_char(*c, ic));
                }
            }
            Node::Dot => {
                if dot_all {
                    self.code.push(AsciiInst::AnyByte);
                } else {
                    self.code.push(AsciiInst::DotNoNl);
                }
            }
            Node::AnchorStart => {
                if ml {
                    self.code.push(AsciiInst::AnchorStartMl);
                } else {
                    self.code.push(AsciiInst::AnchorStart);
                }
            }
            Node::AnchorEnd => {
                if ml {
                    self.code.push(AsciiInst::AnchorEndMl);
                } else {
                    self.code.push(AsciiInst::AnchorEnd);
                }
            }
            Node::WordBoundary(neg) => self.code.push(AsciiInst::WordBoundary(*neg)),
            Node::CharClass(cc) => {
                let set = AsciiSet::from_char_class(cc, ic);
                self.emit_single_set(set);
            }
            Node::BuiltinClass(item) => {
                let set = AsciiSet::from_class_item(*item, ic);
                self.emit_single_set(set);
            }
            Node::Group { index, body } => {
                if let Some(idx) = index {
                    let g = (*idx - 1) as u16;
                    self.code.push(AsciiInst::SaveStart(g));
                    self.emit_node(body, flags, follow);
                    self.code.push(AsciiInst::SaveEnd(g));
                } else {
                    self.emit_node(body, flags, follow);
                }
            }
            Node::ModifierGroup {
                set_ic,
                set_ml,
                set_dot_all,
                body,
            } => {
                let next_flags = (
                    set_ic.unwrap_or(ic),
                    set_ml.unwrap_or(ml),
                    set_dot_all.unwrap_or(dot_all),
                );
                self.emit_node(body, next_flags, follow);
            }
            Node::Backref(idx) => {
                self.has_backrefs = true;
                self.code.push(AsciiInst::Backref {
                    group: *idx as u16,
                    ic,
                });
            }
            Node::Lookaround {
                positive,
                lookbehind,
                body,
            } => {
                if *lookbehind {
                    self.has_lookbehind = true;
                    self.has_backtracking = true;
                }
                let la_idx = self.code.len();
                let sub_pc = (la_idx + 1) as u32;
                self.code.push(if *lookbehind {
                    AsciiInst::Lookbehind {
                        positive: *positive,
                        sub_pc,
                        after_pc: 0,
                    }
                } else {
                    AsciiInst::Lookahead {
                        positive: *positive,
                        sub_pc,
                        after_pc: 0,
                    }
                });
                let sub_follow = if *lookbehind {
                    FollowSet::UNKNOWN
                } else {
                    FollowSet::END_OF_MATCH
                };
                self.emit_node(body, flags, sub_follow);
                self.code.push(AsciiInst::Match);
                let after_pc = self.code.len() as u32;
                match &mut self.code[la_idx] {
                    AsciiInst::Lookahead { after_pc: ap, .. }
                    | AsciiInst::Lookbehind { after_pc: ap, .. } => *ap = after_pc,
                    _ => unreachable!(),
                }
            }
            Node::Repeat {
                body,
                min,
                max,
                greedy,
                first_cap,
                last_cap,
            } => {
                let min_val = *min;
                let max_opt = *max;
                if max_opt == Some(0) {
                    return;
                }
                if min_val == 1 && max_opt == Some(1) {
                    self.emit_node(body, flags, follow);
                    return;
                }
                if min_val >= u32::MAX as usize {
                    self.code.push(AsciiInst::Fail);
                    return;
                }
                let min_u32 = min_val as u32;
                let max_u32 = match max_opt {
                    None => u32::MAX,
                    Some(m) if m >= u32::MAX as usize => u32::MAX,
                    Some(m) => m as u32,
                };

                // Optimization 1: Fused single-byte class repetition (NO captures inside body!)
                if *first_cap == *last_cap {
                    if let Some(set) = node_single_ascii_set(body, flags) {
                        if set.is_empty() {
                            if min_u32 > 0 {
                                self.code.push(AsciiInst::Fail);
                            }
                            return;
                        }
                        // Exact count (`\d{4}`, `\w{2}`, etc.): ZERO backtracking!
                        if min_u32 == max_u32 {
                            if set.is_digits() {
                                self.code.push(AsciiInst::RepeatDigitExact(min_u32));
                            } else {
                                let cid = self.intern_class(set);
                                self.code
                                    .push(AsciiInst::RepeatClassExact { cid, count: min_u32 });
                            }
                            return;
                        }
                        // Possessive promotion via disjoint FOLLOW / EOF / END_OF_MATCH!
                        if *greedy && follow.allows_possessive(set) {
                            if set.is_digits() {
                                self.code.push(AsciiInst::RepeatDigitPossessive {
                                    min: min_u32,
                                    max: max_u32,
                                });
                            } else if set.is_space() {
                                self.code.push(AsciiInst::RepeatSpacePossessive {
                                    min: min_u32,
                                    max: max_u32,
                                });
                            } else {
                                let cid = self.intern_class(set);
                                self.code.push(AsciiInst::RepeatClassPossessive {
                                    cid,
                                    min: min_u32,
                                    max: max_u32,
                                });
                            }
                            return;
                        }
                        // General single-byte backtracking repeat (1 compact range BT entry!)
                        self.has_backtracking = true;
                        let cid = self.intern_class(set);
                        if *greedy {
                            self.code.push(AsciiInst::RepeatClassGreedy {
                                cid,
                                min: min_u32,
                                max: max_u32,
                            });
                        } else {
                            self.code.push(AsciiInst::RepeatClassLazy {
                                cid,
                                min: min_u32,
                                max: max_u32,
                            });
                        }
                        return;
                    }
                }

                // Optimization 2: Deterministic optional `(body)?` when `first(body)` is disjoint from `follow`!
                if min_u32 == 0 && max_u32 == 1 && *greedy {
                    let body_sum = summarize_node(body, flags);
                    if !body_sum.can_match_empty
                        && !body_sum.has_assert
                        && follow.allows_deterministic_optional(body_sum.first_bytes)
                    {
                        let jump_idx = self.code.len();
                        if let Some(b) = body_sum.first_bytes.singleton() {
                            self.code.push(AsciiInst::JumpUnlessByte {
                                byte: b,
                                skip_pc: 0,
                            });
                        } else {
                            let cid = self.intern_class(body_sum.first_bytes);
                            self.code.push(AsciiInst::JumpUnlessClass { cid, skip_pc: 0 });
                        }
                        // Since max == 1, `body` executes at most once and then flows directly to `follow`!
                        self.emit_node(body, flags, follow);
                        let skip_pc = self.code.len() as u32;
                        match &mut self.code[jump_idx] {
                            AsciiInst::JumpUnlessByte { skip_pc: sp, .. }
                            | AsciiInst::JumpUnlessClass { skip_pc: sp, .. } => *sp = skip_pc,
                            _ => unreachable!(),
                        }
                        return;
                    }
                }

                // General loop (handles arbitrary body, captures reset, zero-width exit check)
                self.has_backtracking = true;
                let slot = self.num_loops as u16;
                self.num_loops += 1;
                self.code.push(AsciiInst::LoopInit(slot));
                let head_pc = self.code.len() as u32;
                let body_pc = head_pc + 1;
                self.code.push(AsciiInst::LoopHead {
                    slot,
                    min: min_u32,
                    max: max_u32,
                    greedy: *greedy,
                    body_pc,
                    after_pc: 0,
                });
                self.code.push(AsciiInst::LoopEnter {
                    slot,
                    min: min_u32,
                    first_cap: *first_cap as u16,
                    last_cap: *last_cap as u16,
                });
                let body_follow = if max_u32 == 1 {
                    follow
                } else {
                    FollowSet::UNKNOWN
                };
                self.emit_node(body, flags, body_follow);
                self.code.push(AsciiInst::LoopTail { slot, head_pc });
                let after_pc = self.code.len() as u32;
                if let AsciiInst::LoopHead {
                    after_pc: ref mut ap,
                    ..
                } = self.code[head_pc as usize]
                {
                    *ap = after_pc;
                }
            }
            Node::DecimalEscape(_, _) | Node::NamedBackref(_) => unreachable!(),
        }
    }

    fn can_encode_template(&self, inst: AsciiInst) -> Option<(usize, bool)> {
        // Returns `Some((byte_len, is_pure_exact_literal))` if encodable in `FixedTemplate`.
        match inst {
            AsciiInst::Byte(b) if b < 128 => Some((1, true)),
            AsciiInst::ByteIcase(lb) if lb.is_ascii_lowercase() => Some((1, false)),
            AsciiInst::Literal { len, .. } if len <= 256 => Some((len as usize, true)),
            AsciiInst::LiteralIcase { len, .. } if len <= 256 => Some((len as usize, false)),
            AsciiInst::Digit
            | AsciiInst::Space
            | AsciiInst::Word
            | AsciiInst::AnyByte
            | AsciiInst::DotNoNl => Some((1, false)),
            AsciiInst::Class(cid) if (cid as usize) < (255 - TPL_CLASS_BASE as usize) => {
                Some((1, false))
            }
            AsciiInst::RepeatDigitExact(c) if c > 0 && c <= 256 => Some((c as usize, false)),
            AsciiInst::RepeatClassExact { cid, count }
                if count > 0
                    && count <= 256
                    && (cid as usize) < (255 - TPL_CLASS_BASE as usize) =>
            {
                Some((count as usize, false))
            }
            _ => None,
        }
    }

    fn append_template_inst(&self, inst: AsciiInst, out: &mut Vec<u8>) {
        match inst {
            AsciiInst::Byte(b) => out.push(b),
            AsciiInst::ByteIcase(lb) => out.push(TPL_ICASE_BASE + (lb - b'a')),
            AsciiInst::Literal { off, len } => {
                out.extend_from_slice(&self.literals[off as usize..off as usize + len as usize]);
            }
            AsciiInst::LiteralIcase { off, len } => {
                for &b in &self.literals[off as usize..off as usize + len as usize] {
                    if b.is_ascii_lowercase() {
                        out.push(TPL_ICASE_BASE + (b - b'a'));
                    } else {
                        out.push(b);
                    }
                }
            }
            AsciiInst::Digit => out.push(TPL_DIGIT),
            AsciiInst::Space => out.push(TPL_SPACE),
            AsciiInst::Word => out.push(TPL_WORD),
            AsciiInst::AnyByte => out.push(TPL_ANY),
            AsciiInst::DotNoNl => out.push(TPL_DOT_NO_NL),
            AsciiInst::Class(cid) => out.push(TPL_CLASS_BASE + cid as u8),
            AsciiInst::RepeatDigitExact(c) => {
                for _ in 0..c {
                    out.push(TPL_DIGIT);
                }
            }
            AsciiInst::RepeatClassExact { cid, count } => {
                let tag = TPL_CLASS_BASE + cid as u8;
                for _ in 0..count {
                    out.push(tag);
                }
            }
            _ => unreachable!(),
        }
    }

    fn try_emit_swar_template(&mut self, tpl: &[u8]) -> Option<AsciiInst> {
        let len = tpl.len();
        if len < 8 || len > u16::MAX as usize {
            return None;
        }
        // Eligible iff every byte is exact ASCII (< 128) or TPL_DIGIT (128)
        if !tpl.iter().all(|&t| t <= TPL_DIGIT) {
            return None;
        }
        let blk_off = self.swar_blocks.len() as u16;
        let mut o = 0usize;
        while o + 8 <= len {
            let mut em = [0u8; 8];
            let mut ev = [0u8; 8];
            let mut dm = [0u8; 8];
            for k in 0..8 {
                let t = tpl[o + k];
                if t < 128 {
                    em[k] = 0xFF;
                    ev[k] = t;
                } else {
                    dm[k] = 0xFF;
                }
            }
            self.swar_blocks.push(SwarBlock {
                offset: o as u16,
                exact_mask: u64::from_ne_bytes(em),
                exact_val: u64::from_ne_bytes(ev),
                digit_mask: u64::from_ne_bytes(dm),
            });
            o += 8;
        }
        if len % 8 != 0 {
            let tail_o = len - 8;
            let mut em = [0u8; 8];
            let mut ev = [0u8; 8];
            let mut dm = [0u8; 8];
            for k in 0..8 {
                let t = tpl[tail_o + k];
                if t < 128 {
                    em[k] = 0xFF;
                    ev[k] = t;
                } else {
                    dm[k] = 0xFF;
                }
            }
            self.swar_blocks.push(SwarBlock {
                offset: tail_o as u16,
                exact_mask: u64::from_ne_bytes(em),
                exact_val: u64::from_ne_bytes(ev),
                digit_mask: u64::from_ne_bytes(dm),
            });
        }
        let blk_len = (self.swar_blocks.len() - blk_off as usize) as u16;
        Some(AsciiInst::SwarTemplate {
            blk_off,
            blk_len,
            byte_len: len as u16,
        })
    }

    fn compute_jump_targets(code: &[AsciiInst]) -> Vec<bool> {
        let mut is_target = vec![false; code.len()];
        if !code.is_empty() {
            is_target[0] = true;
        }
        for inst in code {
            match *inst {
                AsciiInst::Jump(t) => is_target[t as usize] = true,
                AsciiInst::Split { first, second } => {
                    is_target[first as usize] = true;
                    is_target[second as usize] = true;
                }
                AsciiInst::JumpUnlessByte { skip_pc, .. }
                | AsciiInst::JumpUnlessClass { skip_pc, .. } => {
                    is_target[skip_pc as usize] = true;
                }
                AsciiInst::LoopHead {
                    body_pc, after_pc, ..
                } => {
                    is_target[body_pc as usize] = true;
                    is_target[after_pc as usize] = true;
                }
                AsciiInst::LoopTail { head_pc, .. } => {
                    is_target[head_pc as usize] = true;
                }
                AsciiInst::Lookahead {
                    sub_pc, after_pc, ..
                }
                | AsciiInst::Lookbehind {
                    sub_pc, after_pc, ..
                } => {
                    is_target[sub_pc as usize] = true;
                    is_target[after_pc as usize] = true;
                }
                _ => {}
            }
        }
        is_target
    }

    fn remap_jumps(code: &mut [AsciiInst], old_to_new: &[u32]) {
        for inst in code {
            match inst {
                AsciiInst::Jump(t) => *t = old_to_new[*t as usize],
                AsciiInst::Split { first, second } => {
                    *first = old_to_new[*first as usize];
                    *second = old_to_new[*second as usize];
                }
                AsciiInst::JumpUnlessByte { skip_pc, .. }
                | AsciiInst::JumpUnlessClass { skip_pc, .. } => {
                    *skip_pc = old_to_new[*skip_pc as usize];
                }
                AsciiInst::LoopHead {
                    body_pc, after_pc, ..
                } => {
                    *body_pc = old_to_new[*body_pc as usize];
                    *after_pc = old_to_new[*after_pc as usize];
                }
                AsciiInst::LoopTail { head_pc, .. } => {
                    *head_pc = old_to_new[*head_pc as usize];
                }
                AsciiInst::Lookahead {
                    sub_pc, after_pc, ..
                }
                | AsciiInst::Lookbehind {
                    sub_pc, after_pc, ..
                } => {
                    *sub_pc = old_to_new[*sub_pc as usize];
                    *after_pc = old_to_new[*after_pc as usize];
                }
                _ => {}
            }
        }
    }

    /// Two-stage jump-target-safe peephole superinstruction fusion pass (runs ONCE at compile time!).
    fn optimize_peephole(&mut self, anchored_start: bool) {
        let n = self.code.len();
        if n < 2 {
            return;
        }
        // ---- Pass 1: Fuse templates, Literal+Digits, Byte+ClassPossessive, Repeat+Byte/Literal ----
        let is_target = Self::compute_jump_targets(&self.code);
        let mut new_code = Vec::with_capacity(n);
        let mut old_to_new = vec![0u32; n];
        let mut tpl_buf: Vec<u8> = Vec::new();
        let mut i = 0usize;
        while i < n {
            old_to_new[i] = new_code.len() as u32;
            let inst = self.code[i];

            // Rule 1: `Literal` + `RepeatDigitPossessive(min, MAX)` -> `LiteralThenDigits`
            if let AsciiInst::Literal { off, len } = inst {
                if i + 1 < n && !is_target[i + 1] {
                    if let AsciiInst::RepeatDigitPossessive {
                        min,
                        max: u32::MAX,
                    } = self.code[i + 1]
                    {
                        let is_whole_at_0 =
                            i == 0 && i + 2 < n && matches!(self.code[i + 2], AsciiInst::Match);
                        if i > 0 || anchored_start || is_whole_at_0 {
                            new_code.push(AsciiInst::LiteralThenDigits { off, len, min });
                            i += 2;
                            continue;
                        }
                    }
                }
            }

            // Rule 2: `Byte(b)` + `RepeatClassPossessive(cid, min, MAX)` -> `ByteThenClassPossessive`
            if let AsciiInst::Byte(byte) = inst {
                if i + 1 < n && !is_target[i + 1] {
                    if let AsciiInst::RepeatClassPossessive {
                        cid,
                        min,
                        max: u32::MAX,
                    } = self.code[i + 1]
                    {
                        new_code.push(AsciiInst::ByteThenClassPossessive { byte, cid, min });
                        i += 2;
                        continue;
                    }
                }
            }

            // Rule 3: `FixedTemplate` / `SwarTemplate` fusion of >= 2 consecutive fixed-width matchers
            let preserve_leading_lit = i == 0
                && !anchored_start
                && matches!(
                    inst,
                    AsciiInst::Literal { .. } | AsciiInst::LiteralIcase { .. }
                );
            if !preserve_leading_lit {
                if let Some((first_len, first_pure)) = self.can_encode_template(inst) {
                    if i + 1 < n
                        && !is_target[i + 1]
                        && self.can_encode_template(self.code[i + 1]).is_some()
                    {
                        let mut j = i + 1;
                        let mut total_len = first_len;
                        let mut all_pure = first_pure;
                        while j < n && !is_target[j] {
                            let Some((blen, bpure)) = self.can_encode_template(self.code[j]) else {
                                break;
                            };
                            if total_len + blen > 512 {
                                break;
                            }
                            total_len += blen;
                            all_pure &= bpure;
                            j += 1;
                        }
                        if j - i >= 2 && total_len >= 2 && !all_pure {
                            tpl_buf.clear();
                            for k in i..j {
                                self.append_template_inst(self.code[k], &mut tpl_buf);
                            }
                            if let Some(swar_inst) = self.try_emit_swar_template(&tpl_buf) {
                                new_code.push(swar_inst);
                            } else {
                                let off = self.templates.len() as u32;
                                let len = tpl_buf.len() as u16;
                                self.templates.extend_from_slice(&tpl_buf);
                                new_code.push(AsciiInst::FixedTemplate { off, len });
                            }
                            i = j;
                            continue;
                        }
                    }
                }
            }

            // Rule 4: `RepeatDigitPossessive(min, MAX)` + `Byte(b)` -> `RepeatDigitUntilByte`
            if let AsciiInst::RepeatDigitPossessive {
                min,
                max: u32::MAX,
            } = inst
            {
                if i + 1 < n && !is_target[i + 1] {
                    if let AsciiInst::Byte(byte) = self.code[i + 1] {
                        new_code.push(AsciiInst::RepeatDigitUntilByte { min, byte });
                        i += 2;
                        continue;
                    }
                }
            }

            // Rule 5: `RepeatSpacePossessive(min, MAX)` + `Byte(b)` / `Literal`
            if let AsciiInst::RepeatSpacePossessive {
                min,
                max: u32::MAX,
            } = inst
            {
                if i + 1 < n && !is_target[i + 1] {
                    match self.code[i + 1] {
                        AsciiInst::Byte(byte) => {
                            new_code.push(AsciiInst::RepeatSpaceUntilByte { min, byte });
                            i += 2;
                            continue;
                        }
                        AsciiInst::Literal { off, len } => {
                            new_code.push(AsciiInst::RepeatSpaceThenLiteral { min, off, len });
                            i += 2;
                            continue;
                        }
                        _ => {}
                    }
                }
            }

            // Rule 6: `RepeatClassPossessive(cid, min, MAX)` + `Byte(b)` -> `RepeatClassUntilByte`
            if let AsciiInst::RepeatClassPossessive {
                cid,
                min,
                max: u32::MAX,
            } = inst
            {
                if i + 1 < n && !is_target[i + 1] {
                    if let AsciiInst::Byte(byte) = self.code[i + 1] {
                        new_code.push(AsciiInst::RepeatClassUntilByte { cid, min, byte });
                        i += 2;
                        continue;
                    }
                }
            }

            // Rule 7: `AnchorEnd` + `Match` -> `MatchAtEnd`
            if matches!(inst, AsciiInst::AnchorEnd)
                && i + 1 < n
                && !is_target[i + 1]
                && matches!(self.code[i + 1], AsciiInst::Match)
            {
                new_code.push(AsciiInst::MatchAtEnd);
                i += 2;
                continue;
            }

            new_code.push(inst);
            i += 1;
        }
        Self::remap_jumps(&mut new_code, &old_to_new);
        self.code = new_code;

        // ---- Pass 2: Capture-wrapping fusion (`SaveStart + X + SaveEnd` & `JumpUnlessByte + CapByteThenClass`) ----
        // Only apply when deterministic so `cap_undo` semantics in NFA backtracking remain untouched!
        if !self.has_backtracking {
            let n2 = self.code.len();
            let is_target2 = Self::compute_jump_targets(&self.code);
            let mut c2 = Vec::with_capacity(n2);
            let mut map2 = vec![0u32; n2];
            let mut i = 0usize;
            while i < n2 {
                map2[i] = c2.len() as u32;
                if let AsciiInst::SaveStart(cap) = self.code[i] {
                    if i + 2 < n2 && !is_target2[i + 1] && !is_target2[i + 2] {
                        if let AsciiInst::SaveEnd(cap2) = self.code[i + 2] {
                            if cap == cap2 {
                                let fused = match self.code[i + 1] {
                                    AsciiInst::SwarTemplate {
                                        blk_off,
                                        blk_len,
                                        byte_len,
                                    } => Some(AsciiInst::CapSwarTemplate {
                                        cap,
                                        blk_off,
                                        blk_len,
                                        byte_len,
                                    }),
                                    AsciiInst::LiteralAlt(alt_idx) => {
                                        Some(AsciiInst::CapLiteralAlt { cap, alt_idx })
                                    }
                                    AsciiInst::ByteThenClassPossessive { byte, cid, min } => {
                                        Some(AsciiInst::CapByteThenClassPossessive {
                                            cap,
                                            byte,
                                            cid,
                                            min,
                                        })
                                    }
                                    AsciiInst::RepeatDigitExact(count) => {
                                        Some(AsciiInst::CapRepeatDigitExact { cap, count })
                                    }
                                    AsciiInst::RepeatDigitPossessive { min, max } => {
                                        Some(AsciiInst::CapRepeatDigitPossessive { cap, min, max })
                                    }
                                    AsciiInst::LiteralThenDigits { off, len, min } => {
                                        Some(AsciiInst::CapLiteralThenDigits { cap, off, len, min })
                                    }
                                    _ => None,
                                };
                                if let Some(fi) = fused {
                                    c2.push(fi);
                                    i += 3;
                                    continue;
                                }
                            }
                        }
                    }
                }
                c2.push(self.code[i]);
                i += 1;
            }
            Self::remap_jumps(&mut c2, &map2);

            // Pass 2b:
            // - `JumpUnlessByte { byte, skip_pc: i+2 }` + `CapByteThenClassPossessive` -> `OptCapByteThenClassPossessive`
            // - `SaveStart(cap)` + `RepeatDigitUntilByte(1, d)` × k + `RepeatDigitPossessive(1, MAX)` + `SaveEnd(cap)` -> `CapRepeatDigitDelimited`
            // - `CapRepeatDigitPossessive { cap, min, max: MAX }` + `Literal { off, len }` -> `CapDigitsThenLiteral`
            let n3 = c2.len();
            let is_target3 = Self::compute_jump_targets(&c2);
            let mut c3 = Vec::with_capacity(n3);
            let mut map3 = vec![0u32; n3];
            let mut i = 0usize;
            while i < n3 {
                map3[i] = c3.len() as u32;
                if let AsciiInst::JumpUnlessByte { byte, skip_pc } = c2[i] {
                    if i + 1 < n3 && !is_target3[i + 1] && skip_pc as usize == i + 2 {
                        if let AsciiInst::CapByteThenClassPossessive {
                            cap,
                            byte: b2,
                            cid,
                            min,
                        } = c2[i + 1]
                        {
                            if b2 == byte {
                                c3.push(AsciiInst::OptCapByteThenClassPossessive {
                                    cap,
                                    byte,
                                    cid,
                                    min,
                                });
                                i += 2;
                                continue;
                            }
                        }
                    }
                }
                if let AsciiInst::SaveStart(cap) = c2[i] {
                    if i + 3 < n3 && !is_target3[i + 1] {
                        if let AsciiInst::RepeatDigitUntilByte { min: 1, byte: delim } = c2[i + 1] {
                            let mut k = i + 2;
                            while k < n3 && !is_target3[k] {
                                if matches!(
                                    c2[k],
                                    AsciiInst::RepeatDigitUntilByte { min: 1, byte } if byte == delim
                                ) {
                                    k += 1;
                                } else {
                                    break;
                                }
                            }
                            let sep_count = k - (i + 1);
                            if sep_count >= 1
                                && sep_count < 16
                                && k + 1 < n3
                                && !is_target3[k]
                                && !is_target3[k + 1]
                                && matches!(
                                    c2[k],
                                    AsciiInst::RepeatDigitPossessive {
                                        min: 1,
                                        max: u32::MAX
                                    }
                                )
                                && matches!(c2[k + 1], AsciiInst::SaveEnd(cap2) if cap2 == cap)
                            {
                                c3.push(AsciiInst::CapRepeatDigitDelimited {
                                    cap,
                                    parts: (sep_count + 1) as u8,
                                    delim,
                                });
                                i = k + 2;
                                continue;
                            }
                        }
                    }
                }
                if let AsciiInst::CapRepeatDigitPossessive {
                    cap,
                    min,
                    max: u32::MAX,
                } = c2[i]
                {
                    if i + 1 < n3 && !is_target3[i + 1] {
                        if let AsciiInst::Literal { off, len } = c2[i + 1] {
                            c3.push(AsciiInst::CapDigitsThenLiteral { cap, min, off, len });
                            i += 2;
                            continue;
                        }
                    }
                }
                c3.push(c2[i]);
                i += 1;
            }
            Self::remap_jumps(&mut c3, &map3);
            self.code = c3;
        }
    }

    fn build_prefilter(&self, ast: &Node, flags: (bool, bool, bool)) -> Prefilter {
        let (_ic, ml, _dot_all) = flags;
        if is_anchored_start(ast, ml) {
            return Prefilter::AnchoredStart;
        }
        // Whole pattern is strictly `Literal + \d{min,}` (e.g. `/token=tok_\d+/g`, `/id=\d+/`)!
        if self.code.len() == 2 {
            if let (
                AsciiInst::LiteralThenDigits { off, len, min },
                AsciiInst::Match,
            ) = (self.code[0], self.code[1])
            {
                if len >= 1 {
                    let slice = &self.literals[off as usize..off as usize + len as usize];
                    let (rare_idx, rare_byte, rare_exact, rare2_idx, rare2_byte, rare2_exact) =
                        pick_rare_pair(slice, false);
                    return Prefilter::WholeLiteralThenDigits {
                        off,
                        len,
                        rare_idx: rare_idx as u16,
                        rare_byte,
                        rare_exact,
                        rare2_idx: rare2_idx as u16,
                        rare2_byte,
                        rare2_exact,
                        min,
                    };
                }
            }
        }
        // Check if instruction 0 is a leading literal (can even skip it on prefilter hit!)
        match self.code.first() {
            Some(&AsciiInst::Literal { off, len }) if len >= 1 => {
                let slice = &self.literals[off as usize..off as usize + len as usize];
                let (rare_idx, rare_byte, rare_exact, rare2_idx, rare2_byte, rare2_exact) =
                    pick_rare_pair(slice, false);
                return Prefilter::LiteralPrefix {
                    off,
                    len,
                    rare_idx: rare_idx as u16,
                    rare_byte,
                    rare_exact,
                    rare2_idx: rare2_idx as u16,
                    rare2_byte,
                    rare2_exact,
                    ic: false,
                    resume_pc: 1,
                    skip_bytes: len,
                };
            }
            Some(&AsciiInst::LiteralIcase { off, len }) if len >= 1 => {
                let slice = &self.literals[off as usize..off as usize + len as usize];
                let (rare_idx, rare_byte, rare_exact, rare2_idx, rare2_byte, rare2_exact) =
                    pick_rare_pair(slice, true);
                return Prefilter::LiteralPrefix {
                    off,
                    len,
                    rare_idx: rare_idx as u16,
                    rare_byte,
                    rare_exact,
                    rare2_idx: rare2_idx as u16,
                    rare2_byte,
                    rare2_exact,
                    ic: true,
                    resume_pc: 1,
                    skip_bytes: len,
                };
            }
            Some(&AsciiInst::Byte(b)) => {
                return Prefilter::SingleByte(b);
            }
            _ => {}
        }
        // Also check leading SaveStart(g) followed by Literal/Byte (e.g. `/(token=tok_\d+)/`)
        if let (Some(&AsciiInst::SaveStart(_)), Some(second)) = (self.code.first(), self.code.get(1))
        {
            match *second {
                AsciiInst::Literal { off, len } if len >= 2 => {
                    let slice = &self.literals[off as usize..off as usize + len as usize];
                    let (rare_idx, rare_byte, rare_exact, rare2_idx, rare2_byte, rare2_exact) =
                        pick_rare_pair(slice, false);
                    return Prefilter::LiteralPrefix {
                        off,
                        len,
                        rare_idx: rare_idx as u16,
                        rare_byte,
                        rare_exact,
                        rare2_idx: rare2_idx as u16,
                        rare2_byte,
                        rare2_exact,
                        ic: false,
                        resume_pc: 0,
                        skip_bytes: 0,
                    };
                }
                AsciiInst::LiteralIcase { off, len } if len >= 2 => {
                    let slice = &self.literals[off as usize..off as usize + len as usize];
                    let (rare_idx, rare_byte, rare_exact, rare2_idx, rare2_byte, rare2_exact) =
                        pick_rare_pair(slice, true);
                    return Prefilter::LiteralPrefix {
                        off,
                        len,
                        rare_idx: rare_idx as u16,
                        rare_byte,
                        rare_exact,
                        rare2_idx: rare2_idx as u16,
                        rare2_byte,
                        rare2_exact,
                        ic: true,
                        resume_pc: 0,
                        skip_bytes: 0,
                    };
                }
                _ => {}
            }
        }
        // Fallback: First-byte bitset prefilter if pattern cannot match empty
        let sum = summarize_node(ast, flags);
        if !sum.can_match_empty && !sum.has_assert && !sum.first_bytes.is_all() {
            if let Some(b) = sum.first_bytes.singleton() {
                return Prefilter::SingleByte(b);
            }
            return Prefilter::FirstBytes(sum.first_bytes);
        }
        Prefilter::None
    }
}

// ============================================================================
// ASCII Match Result & Zero-Allocation Execution
// ============================================================================

/// Stack-allocated match result for ASCII execution (0 heap allocs for <= 16 captures).
pub struct AsciiMatch {
    pub start: usize,
    pub end: usize,
    pub num_caps: usize,
    /// Pairs `(start, end)`; `u32::MAX` denotes unmatched capture.
    pub inline_caps: [(u32, u32); INLINE_CAPS_MAX],
    pub extra_caps: Option<Vec<Option<(usize, usize)>>>,
}

impl AsciiMatch {
    /// Lightweight placeholder for stack-owned output buffer passed to `find_ascii_into`.
    #[inline(always)]
    pub const fn empty() -> Self {
        Self {
            start: 0,
            end: 0,
            num_caps: 0,
            inline_caps: [(u32::MAX, u32::MAX); INLINE_CAPS_MAX],
            extra_caps: None,
        }
    }

    #[inline(always)]
    pub fn get_capture(&self, idx: usize) -> Option<(usize, usize)> {
        if idx < INLINE_CAPS_MAX {
            let (s, e) = self.inline_caps[idx];
            if s == u32::MAX {
                None
            } else {
                Some((s as usize, e as usize))
            }
        } else if let Some(ref extra) = self.extra_caps {
            extra[idx - INLINE_CAPS_MAX]
        } else {
            None
        }
    }
}

#[derive(Clone, Copy)]
struct LoopState {
    count: usize,
    start_pos: usize,
}

#[derive(Clone, Copy)]
enum BtEntry {
    Jump {
        pc: u32,
        pos: u32,
        cap_undo_len: u32,
        loop_undo_len: u32,
    },
    /// Greedy single-byte repeat: try `next_pos` down to `min_pos`
    RepeatGreedy {
        next_pc: u32,
        next_pos: u32,
        min_pos: u32,
        cap_undo_len: u32,
        loop_undo_len: u32,
    },
    /// Lazy single-byte repeat: consume 1 more byte matching `cid` if `count < max`
    RepeatLazy {
        next_pc: u32,
        cid: u16,
        pos: u32,
        rem: u32,
        cap_undo_len: u32,
        loop_undo_len: u32,
    },
    /// Prefix-overlapping LiteralAlt: try remaining branches starting from `branch_idx`
    LiteralAlt {
        next_pc: u32,
        alt_idx: u16,
        branch_idx: u16,
        pos: u32,
        cap_undo_len: u32,
        loop_undo_len: u32,
    },
}

struct ExecScratch {
    bt_stack: Vec<BtEntry>,
    cap_undo: Vec<(u16, u32)>,
    loop_undo: Vec<(u16, LoopState)>,
    loops: Vec<LoopState>,
    failed_memo: Vec<u64>,
}

impl ExecScratch {
    fn new() -> Self {
        Self {
            bt_stack: Vec::with_capacity(64),
            cap_undo: Vec::with_capacity(64),
            loop_undo: Vec::with_capacity(32),
            loops: Vec::new(),
            failed_memo: Vec::new(),
        }
    }

    #[inline]
    fn shrink_if_oversized(&mut self) {
        if self.bt_stack.capacity() > MAX_SCRATCH_RETAIN_CAP {
            self.bt_stack = Vec::with_capacity(64);
        }
        if self.cap_undo.capacity() > MAX_SCRATCH_RETAIN_CAP {
            self.cap_undo = Vec::with_capacity(64);
        }
        if self.loop_undo.capacity() > MAX_SCRATCH_RETAIN_CAP {
            self.loop_undo = Vec::with_capacity(32);
        }
        if self.failed_memo.capacity() > MAX_SCRATCH_RETAIN_CAP / 8 {
            self.failed_memo = Vec::new();
        }
    }
}

thread_local! {
    static EXEC_SCRATCH: RefCell<ExecScratch> = RefCell::new(ExecScratch::new());
}

// ============================================================================
// Unicode Bytecode Engine (Fallback for Non-ASCII Strings)
// ============================================================================

#[derive(Clone, Debug)]
enum RxInst {
    Char(char),
    Dot,
    Class(usize),
    BuiltinClass(ClassItem),
    AnchorStart,
    AnchorEnd,
    WordBoundary(bool),
    Backref(usize),
    SaveStart(usize),
    SaveEnd(usize),
    Split(usize, usize),
    Jump(usize),
    LoopInit(usize),
    LoopHead {
        slot: usize,
        min: usize,
        max: Option<usize>,
        greedy: bool,
        body_pc: usize,
        after_pc: usize,
    },
    LoopEnter {
        slot: usize,
        min: usize,
        first_cap: usize,
        last_cap: usize,
    },
    LoopTail {
        slot: usize,
        head_pc: usize,
    },
    Lookahead {
        positive: bool,
        sub_pc: usize,
        after_pc: usize,
    },
    Lookbehind {
        positive: bool,
        sub_pc: usize,
        after_pc: usize,
    },
    SetFlags {
        ic: bool,
        ml: bool,
        dot_all: bool,
    },
    Match,
}

#[derive(Clone, Copy, Debug)]
enum FastPath {
    None,
    AnchoredPlusBuiltin(ClassItem),
    AnchoredPlusClass(usize),
}

struct RxCompiler {
    code: Vec<RxInst>,
    classes: Vec<CharClassData>,
    num_loops: usize,
}

impl RxCompiler {
    fn emit_node(&mut self, node: &Node, cur_flags: (bool, bool, bool)) {
        if self.code.len() > MAX_REGEXP_CODE || self.num_loops > MAX_REGEXP_LOOPS {
            return;
        }
        match node {
            Node::Empty => {}
            Node::Seq(xs) => {
                for x in xs {
                    self.emit_node(x, cur_flags);
                }
            }
            Node::Alt(xs) => {
                if xs.is_empty() {
                    return;
                }
                let mut end_jumps = Vec::with_capacity(xs.len());
                for (i, branch) in xs.iter().enumerate() {
                    let is_last = i + 1 == xs.len();
                    if !is_last {
                        let split_idx = self.code.len();
                        self.code.push(RxInst::Split(split_idx + 1, 0));
                        self.emit_node(branch, cur_flags);
                        let j_end = self.code.len();
                        self.code.push(RxInst::Jump(0));
                        end_jumps.push(j_end);
                        let next_branch = self.code.len();
                        if let RxInst::Split(_, ref mut second) = self.code[split_idx] {
                            *second = next_branch;
                        }
                    } else {
                        self.emit_node(branch, cur_flags);
                    }
                }
                let after_pc = self.code.len();
                for j in end_jumps {
                    self.code[j] = RxInst::Jump(after_pc);
                }
            }
            Node::Char(c) => self.code.push(RxInst::Char(*c)),
            Node::Dot => self.code.push(RxInst::Dot),
            Node::AnchorStart => self.code.push(RxInst::AnchorStart),
            Node::AnchorEnd => self.code.push(RxInst::AnchorEnd),
            Node::WordBoundary(neg) => self.code.push(RxInst::WordBoundary(*neg)),
            Node::CharClass(cc) => {
                let cid = self.classes.len();
                self.classes.push(cc.clone());
                self.code.push(RxInst::Class(cid));
            }
            Node::BuiltinClass(item) => self.code.push(RxInst::BuiltinClass(*item)),
            Node::Group { index, body } => {
                if let Some(idx) = index {
                    let g = *idx - 1;
                    self.code.push(RxInst::SaveStart(g));
                    self.emit_node(body, cur_flags);
                    self.code.push(RxInst::SaveEnd(g));
                } else {
                    self.emit_node(body, cur_flags);
                }
            }
            Node::ModifierGroup {
                set_ic,
                set_ml,
                set_dot_all,
                body,
            } => {
                let next_flags = (
                    set_ic.unwrap_or(cur_flags.0),
                    set_ml.unwrap_or(cur_flags.1),
                    set_dot_all.unwrap_or(cur_flags.2),
                );
                if next_flags != cur_flags {
                    self.code.push(RxInst::SetFlags {
                        ic: next_flags.0,
                        ml: next_flags.1,
                        dot_all: next_flags.2,
                    });
                    self.emit_node(body, next_flags);
                    self.code.push(RxInst::SetFlags {
                        ic: cur_flags.0,
                        ml: cur_flags.1,
                        dot_all: cur_flags.2,
                    });
                } else {
                    self.emit_node(body, cur_flags);
                }
            }
            Node::Backref(idx) => self.code.push(RxInst::Backref(*idx)),
            Node::Lookaround {
                positive,
                lookbehind,
                body,
            } => {
                let la_idx = self.code.len();
                let sub_pc = la_idx + 1;
                self.code.push(if *lookbehind {
                    RxInst::Lookbehind {
                        positive: *positive,
                        sub_pc,
                        after_pc: 0,
                    }
                } else {
                    RxInst::Lookahead {
                        positive: *positive,
                        sub_pc,
                        after_pc: 0,
                    }
                });
                self.emit_node(body, cur_flags);
                self.code.push(RxInst::Match);
                let after_pc = self.code.len();
                match &mut self.code[la_idx] {
                    RxInst::Lookahead { after_pc: ap, .. }
                    | RxInst::Lookbehind { after_pc: ap, .. } => *ap = after_pc,
                    _ => unreachable!(),
                }
            }
            Node::Repeat {
                body,
                min,
                max,
                greedy,
                first_cap,
                last_cap,
            } => {
                let slot = self.num_loops;
                self.num_loops += 1;
                self.code.push(RxInst::LoopInit(slot));
                let head_pc = self.code.len();
                let body_pc = head_pc + 1;
                self.code.push(RxInst::LoopHead {
                    slot,
                    min: *min,
                    max: *max,
                    greedy: *greedy,
                    body_pc,
                    after_pc: 0,
                });
                self.code.push(RxInst::LoopEnter {
                    slot,
                    min: *min,
                    first_cap: *first_cap,
                    last_cap: *last_cap,
                });
                self.emit_node(body, cur_flags);
                self.code.push(RxInst::LoopTail { slot, head_pc });
                let after_pc = self.code.len();
                if let RxInst::LoopHead {
                    after_pc: ref mut ap,
                    ..
                } = self.code[head_pc]
                {
                    *ap = after_pc;
                }
            }
            Node::DecimalEscape(_, _) | Node::NamedBackref(_) => unreachable!(),
        }
    }
}

// ============================================================================
// CompiledRegex (Rc-backed, Cached, Deref to CompiledRegexInner)
// ============================================================================

pub struct RxMatch {
    pub start: usize,
    pub end: usize,
    pub captures: Vec<Option<(usize, usize)>>,
}

pub struct CompiledRegexInner {
    pub flags: RegExpFlags,
    pub num_captures: usize,
    pub group_names: Vec<Option<String>>,
    has_named: bool,
    // ASCII fast engine
    ascii_code: Vec<AsciiInst>,
    ascii_classes: Vec<AsciiSet>,
    ascii_class_swar_excl: Vec<u8>,
    ascii_literals: Vec<u8>,
    ascii_templates: Vec<u8>,
    ascii_swar_blocks: Vec<SwarBlock>,
    ascii_literal_alts: Vec<LiteralAltData>,
    ascii_anchored_entry_pc: usize,
    ascii_num_loops: usize,
    ascii_deterministic: bool,
    ascii_can_memo: bool,
    prefilter: Prefilter,
    // Full Unicode engine
    code: Vec<RxInst>,
    classes: Vec<CharClassData>,
    num_loops: usize,
    fast_path: FastPath,
    anchored_start_unicode: bool,
}

#[derive(Clone)]
pub struct CompiledRegex(Rc<CompiledRegexInner>);

impl Deref for CompiledRegex {
    type Target = CompiledRegexInner;

    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

// ---------- Two-tier + 2-slot MRU thread-local compilation cache ----------

struct L1Entry {
    hash: u64,
    pat: Box<str>,
    flags: Box<str>,
    compiled: CompiledRegex,
}

struct RegexCache {
    /// 2-entry MRU checked BEFORE hashing (100% hit rate for alternating hot regexes like LINE_RE + TOKEN_RE!)
    mru: [Option<L1Entry>; 2],
    l1: Vec<Option<L1Entry>>,
    l2: FxHashMap<(Box<str>, Box<str>), CompiledRegex>,
}

impl RegexCache {
    fn new() -> Self {
        let mut l1 = Vec::with_capacity(L1_CACHE_SIZE);
        for _ in 0..L1_CACHE_SIZE {
            l1.push(None);
        }
        Self {
            mru: [None, None],
            l1,
            l2: FxHashMap::default(),
        }
    }

    #[inline(always)]
    fn lookup_ref(&mut self, pattern: &str, flags_str: &str) -> Option<&CompiledRegexInner> {
        let pb = pattern.as_bytes();
        let fb = flags_str.as_bytes();
        if let Some(ref e0) = self.mru[0] {
            if e0.pat.as_bytes() == pb && e0.flags.as_bytes() == fb {
                return Some(&self.mru[0].as_ref().unwrap().compiled.0);
            }
        }
        if let Some(ref e1) = self.mru[1] {
            if e1.pat.as_bytes() == pb && e1.flags.as_bytes() == fb {
                return Some(&self.mru[1].as_ref().unwrap().compiled.0);
            }
        }
        let h = fast_key_hash(pattern, flags_str);
        let slot = (h as usize) & (L1_CACHE_SIZE - 1);
        if let Some(ref entry) = self.l1[slot] {
            if entry.hash == h && entry.flags.as_bytes() == fb && entry.pat.as_bytes() == pb {
                let promoted = L1Entry {
                    hash: h,
                    pat: entry.pat.clone(),
                    flags: entry.flags.clone(),
                    compiled: entry.compiled.clone(),
                };
                self.mru[1] = self.mru[0].take();
                self.mru[0] = Some(promoted);
                return Some(&self.mru[0].as_ref().unwrap().compiled.0);
            }
        }
        // Check L2
        let found = self
            .l2
            .iter()
            .find(|((p, f), _)| f.as_bytes() == fb && p.as_bytes() == pb)
            .map(|(_, c)| c.clone());
        if let Some(c) = found {
            let p_box: Box<str> = pattern.into();
            let f_box: Box<str> = flags_str.into();
            self.l1[slot] = Some(L1Entry {
                hash: h,
                pat: p_box.clone(),
                flags: f_box.clone(),
                compiled: c.clone(),
            });
            self.mru[1] = self.mru[0].take();
            self.mru[0] = Some(L1Entry {
                hash: h,
                pat: p_box,
                flags: f_box,
                compiled: c,
            });
            return Some(&self.mru[0].as_ref().unwrap().compiled.0);
        }
        None
    }

    fn insert(&mut self, pattern: &str, flags_str: &str, compiled: CompiledRegex) {
        let h = fast_key_hash(pattern, flags_str);
        let slot = (h as usize) & (L1_CACHE_SIZE - 1);
        if self.l2.len() >= L2_CACHE_MAX {
            self.l2.clear();
        }
        let p_box: Box<str> = pattern.into();
        let f_box: Box<str> = flags_str.into();
        self.l1[slot] = Some(L1Entry {
            hash: h,
            pat: p_box.clone(),
            flags: f_box.clone(),
            compiled: compiled.clone(),
        });
        self.mru[1] = self.mru[0].take();
        self.mru[0] = Some(L1Entry {
            hash: h,
            pat: p_box.clone(),
            flags: f_box.clone(),
            compiled: compiled.clone(),
        });
        self.l2.insert((p_box, f_box), compiled);
    }
}

#[inline(always)]
fn fast_key_hash(pat: &str, flags: &str) -> u64 {
    let pb = pat.as_bytes();
    let fb = flags.as_bytes();
    let mut h = (pb.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= (fb.len() as u64).wrapping_mul(0x517C_C1B7_2722_0A95);
    if !pb.is_empty() {
        h ^= (pb[0] as u64) << 8;
        h ^= (pb[pb.len() >> 1] as u64) << 16;
        h ^= (pb[pb.len() - 1] as u64) << 24;
        if pb.len() >= 8 {
            let head = u64::from_ne_bytes(pb[..8].try_into().unwrap());
            let tail = u64::from_ne_bytes(pb[pb.len() - 8..].try_into().unwrap());
            h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ head ^ tail.rotate_left(17);
        }
    }
    for &b in fb {
        h = h.wrapping_mul(0x94D0_49BB_1331_11EB) ^ (b as u64);
    }
    h ^ (h >> 31)
}

thread_local! {
    static REGEX_CACHE: RefCell<RegexCache> = RefCell::new(RegexCache::new());
}

impl CompiledRegex {
    /// Execute a closure directly with `&CompiledRegexInner` from the MRU/L1 cache with
    /// **ZERO `Rc::clone` and ZERO `Rc::drop`**!
    #[inline]
    pub fn with_compiled<R>(
        pattern: &str,
        flags_str: &str,
        f: impl FnOnce(&CompiledRegexInner) -> R,
    ) -> Result<R, String> {
        let mut f_opt = Some(f);
        let hit = REGEX_CACHE.with(|cell| {
            let mut cache = cell.borrow_mut();
            if let Some(inner) = cache.lookup_ref(pattern, flags_str) {
                let func = f_opt.take().unwrap();
                return Some(func(inner));
            }
            None
        });
        if let Some(res) = hit {
            return Ok(res);
        }
        let compiled = Self::compile_uncached(pattern, flags_str)?;
        let res = (f_opt.take().unwrap())(&compiled.0);
        if pattern.len() <= MAX_CACHEABLE_PATTERN_BYTES {
            REGEX_CACHE.with(|cell| {
                cell.borrow_mut().insert(pattern, flags_str, compiled);
            });
        }
        Ok(res)
    }

    /// Compile (or fetch from thread-local cache) a regular expression.
    pub fn compile(pattern: &str, flags_str: &str) -> Result<Self, String> {
        let hit = REGEX_CACHE.with(|cell| {
            let mut cache = cell.borrow_mut();
            let pb = pattern.as_bytes();
            let fb = flags_str.as_bytes();
            if let Some(ref e0) = cache.mru[0] {
                if e0.pat.as_bytes() == pb && e0.flags.as_bytes() == fb {
                    return Some(e0.compiled.clone());
                }
            }
            if let Some(ref e1) = cache.mru[1] {
                if e1.pat.as_bytes() == pb && e1.flags.as_bytes() == fb {
                    return Some(e1.compiled.clone());
                }
            }
            if cache.lookup_ref(pattern, flags_str).is_some() {
                return Some(cache.mru[0].as_ref().unwrap().compiled.clone());
            }
            None
        });
        if let Some(c) = hit {
            return Ok(c);
        }
        let compiled = Self::compile_uncached(pattern, flags_str)?;
        if pattern.len() <= MAX_CACHEABLE_PATTERN_BYTES {
            REGEX_CACHE.with(|cell| {
                cell.borrow_mut()
                    .insert(pattern, flags_str, compiled.clone());
            });
        }
        Ok(compiled)
    }

    fn compile_uncached(pattern: &str, flags_str: &str) -> Result<Self, String> {
        if pattern.len() > MAX_REGEXP_PATTERN_CHARS * 4
            || pattern.chars().count() > MAX_REGEXP_PATTERN_CHARS
        {
            return Err("Regular expression pattern too large".into());
        }
        let flags = RegExpFlags::parse(flags_str)?;
        let (ast, num_captures, group_names) = RxParser::new(pattern, flags).parse()?;
        let has_named = group_names.iter().any(|n| n.is_some());
        let init_flags = (flags.ignore_case, flags.multiline, flags.dot_all);
        let anchored_start_unicode = is_anchored_start(&ast, flags.multiline);

        // 1. Compile ASCII fast bytecode + peephole superinstruction fusion
        let mut ascii_comp = AsciiCompiler::new();
        ascii_comp.emit_node(&ast, init_flags, FollowSet::END_OF_MATCH);
        if ascii_comp.code.len() > MAX_REGEXP_CODE || ascii_comp.num_loops > MAX_REGEXP_LOOPS {
            return Err("Regular expression too complex".into());
        }
        ascii_comp.code.push(AsciiInst::Match);
        ascii_comp.optimize_peephole(anchored_start_unicode);
        let prefilter = ascii_comp.build_prefilter(&ast, init_flags);
        let ascii_deterministic = !ascii_comp.has_backtracking;
        let ascii_can_memo =
            ascii_comp.num_loops == 0 && !ascii_comp.has_backrefs && !ascii_comp.has_lookbehind;

        // 2. Compile full Unicode bytecode (for non-ASCII input strings)
        let mut uni_comp = RxCompiler {
            code: Vec::new(),
            classes: Vec::new(),
            num_loops: 0,
        };
        uni_comp.emit_node(&ast, init_flags);
        if uni_comp.code.len() > MAX_REGEXP_CODE || uni_comp.num_loops > MAX_REGEXP_LOOPS {
            return Err("Regular expression too complex".into());
        }
        uni_comp.code.push(RxInst::Match);

        let fast_path = if num_captures == 0 && !flags.multiline {
            if let Node::Seq(ref xs) = ast {
                if xs.len() == 3
                    && matches!(xs[0], Node::AnchorStart)
                    && matches!(xs[2], Node::AnchorEnd)
                {
                    if let Node::Repeat {
                        min: 1,
                        max: None,
                        ref body,
                        ..
                    } = xs[1]
                    {
                        match body.as_ref() {
                            Node::BuiltinClass(item) => FastPath::AnchoredPlusBuiltin(*item),
                            Node::CharClass(_) if uni_comp.classes.len() == 1 => {
                                FastPath::AnchoredPlusClass(0)
                            }
                            _ => FastPath::None,
                        }
                    } else {
                        FastPath::None
                    }
                } else {
                    FastPath::None
                }
            } else {
                FastPath::None
            }
        } else {
            FastPath::None
        };

        let ascii_anchored_entry_pc = if matches!(prefilter, Prefilter::AnchoredStart)
            && matches!(ascii_comp.code.first(), Some(AsciiInst::AnchorStart))
        {
            1
        } else {
            0
        };

        Ok(Self(Rc::new(CompiledRegexInner {
            flags,
            num_captures,
            group_names,
            has_named,
            ascii_code: ascii_comp.code,
            ascii_classes: ascii_comp.classes,
            ascii_class_swar_excl: ascii_comp.class_swar_excl,
            ascii_literals: ascii_comp.literals,
            ascii_templates: ascii_comp.templates,
            ascii_swar_blocks: ascii_comp.swar_blocks,
            ascii_literal_alts: ascii_comp.literal_alts,
            ascii_anchored_entry_pc,
            ascii_num_loops: ascii_comp.num_loops,
            ascii_deterministic,
            ascii_can_memo,
            prefilter,
            code: uni_comp.code,
            classes: uni_comp.classes,
            num_loops: uni_comp.num_loops,
            fast_path,
            anchored_start_unicode,
        })))
    }
}

impl CompiledRegexInner {
    #[inline(always)]
    pub fn has_named_groups(&self) -> bool {
        self.has_named
    }

    /// Zero-allocation test directly on `&str` (works for BOTH ASCII and Unicode!).
    #[inline]
    pub fn test_str(&self, src: &str, start_u16: usize, sticky: bool) -> Option<(usize, usize)> {
        if src.is_ascii() {
            if start_u16 > src.len() {
                return None;
            }
            return self.find_ascii_bounds(src.as_bytes(), start_u16, sticky);
        }
        // Fast path for whole-string anchored class patterns (`^\S+$`, `^\p{Assigned}+$`, etc.)
        // with ZERO `InputText` allocation!
        match self.fast_path {
            FastPath::AnchoredPlusBuiltin(item) => {
                if start_u16 != 0 || src.is_empty() {
                    return None;
                }
                let ic = self.flags.ignore_case;
                let mut u16_len = 0usize;
                for ch in src.chars() {
                    if !match_class_item(item, ch, ic) {
                        return None;
                    }
                    u16_len += ch.len_utf16();
                }
                return Some((0, u16_len));
            }
            FastPath::AnchoredPlusClass(cid) => {
                if start_u16 != 0 || src.is_empty() {
                    return None;
                }
                let ic = self.flags.ignore_case;
                let cls = &self.classes[cid];
                let mut u16_len = 0usize;
                for ch in src.chars() {
                    if !cls.matches(ch, ic) {
                        return None;
                    }
                    u16_len += ch.len_utf16();
                }
                return Some((0, u16_len));
            }
            FastPath::None => {}
        }
        let input = InputText::new(src);
        let start_cp = input.utf16_to_char_pos(start_u16)?;
        let m = self.find_from(&input, start_cp, sticky)?;
        Some((input.utf16_offsets[m.start], input.utf16_offsets[m.end]))
    }

    // ========================================================================
    // ASCII Fast Execution Path (Zero Heap Allocation!)
    // ========================================================================

    /// Find match bounds `(start_byte, end_byte)` on an ASCII byte slice without building capture
    /// structs (ideal for `.test()`, `.search()`, and literal `.replace()`).
    #[inline]
    pub fn find_ascii_bounds(
        &self,
        bytes: &[u8],
        start_pos: usize,
        sticky: bool,
    ) -> Option<(usize, usize)> {
        if self.ascii_deterministic && !self.has_backrefs_ascii() {
            return self.find_ascii_bounds_det(bytes, start_pos, sticky);
        }
        let m = self.find_ascii(bytes, start_pos, sticky)?;
        Some((m.start, m.end))
    }

    #[inline(always)]
    fn has_backrefs_ascii(&self) -> bool {
        !self.ascii_can_memo && self.ascii_num_loops == 0
    }

    #[inline]
    fn find_ascii_bounds_det(
        &self,
        bytes: &[u8],
        start_pos: usize,
        sticky: bool,
    ) -> Option<(usize, usize)> {
        let enforced_limit = active_regexp_step_limit();
        if enforced_limit != 0 {
            return self.find_ascii_bounds_det_impl::<true>(bytes, start_pos, sticky, enforced_limit);
        }
        self.find_ascii_bounds_det_impl::<false>(bytes, start_pos, sticky, 0)
    }

    #[inline]
    fn find_ascii_bounds_det_impl<const TRACKED: bool>(
        &self,
        bytes: &[u8],
        start_pos: usize,
        sticky: bool,
        enforced_limit: u64,
    ) -> Option<(usize, usize)> {
        let len = bytes.len();
        if start_pos > len {
            return None;
        }
        let step_limit = if TRACKED {
            (enforced_limit as usize).min(MAX_BACKTRACK_STEPS)
        } else {
            usize::MAX
        };
        let mut steps = 0usize;
        if sticky {
            let res = self.run_ascii_det_no_caps::<TRACKED>(bytes, 0, start_pos, &mut steps, step_limit);
            if TRACKED && res.is_none() && steps > step_limit {
                mark_regexp_step_limit_exceeded(enforced_limit);
            }
            return res.map(|end| (start_pos, end));
        }
        match self.prefilter {
            Prefilter::AnchoredStart => {
                if start_pos != 0 {
                    return None;
                }
                let res = self.run_ascii_det_no_caps::<TRACKED>(
                    bytes,
                    self.ascii_anchored_entry_pc,
                    0,
                    &mut steps,
                    step_limit,
                );
                if TRACKED && res.is_none() && steps > step_limit {
                    mark_regexp_step_limit_exceeded(enforced_limit);
                }
                res.map(|end| (0, end))
            }
            Prefilter::WholeLiteralThenDigits {
                off,
                len: llen,
                rare_idx,
                rare_byte,
                rare_exact,
                rare2_idx,
                rare2_byte,
                rare2_exact,
                min,
            } => {
                let needle = &self.ascii_literals[off as usize..off as usize + llen as usize];
                let mut search = start_pos;
                while let Some(hit) = find_literal_rare(
                    bytes,
                    search,
                    needle,
                    rare_idx as usize,
                    rare_byte,
                    rare_exact,
                    rare2_idx as usize,
                    rare2_byte,
                    rare2_exact,
                    false,
                ) {
                    let dstart = hit + llen as usize;
                    let mut end = dstart;
                    while end < len && bytes[end].is_ascii_digit() {
                        end += 1;
                    }
                    if end - dstart >= min as usize {
                        return Some((hit, end));
                    }
                    if TRACKED {
                        steps = steps.saturating_add(1 + ((end - dstart) >> 2));
                        if steps > step_limit {
                            mark_regexp_step_limit_exceeded(enforced_limit);
                            return None;
                        }
                    }
                    search = hit + 1;
                }
                None
            }
            Prefilter::LiteralPrefix {
                off,
                len: llen,
                rare_idx,
                rare_byte,
                rare_exact,
                rare2_idx,
                rare2_byte,
                rare2_exact,
                ic,
                resume_pc,
                skip_bytes,
            } => {
                let needle = &self.ascii_literals[off as usize..off as usize + llen as usize];
                let mut search = start_pos;
                while let Some(hit) = find_literal_rare(
                    bytes,
                    search,
                    needle,
                    rare_idx as usize,
                    rare_byte,
                    rare_exact,
                    rare2_idx as usize,
                    rare2_byte,
                    rare2_exact,
                    ic,
                ) {
                    if let Some(end) = self.run_ascii_det_no_caps::<TRACKED>(
                        bytes,
                        resume_pc as usize,
                        hit + skip_bytes as usize,
                        &mut steps,
                        step_limit,
                    ) {
                        return Some((hit, end));
                    }
                    if TRACKED && steps > step_limit {
                        mark_regexp_step_limit_exceeded(enforced_limit);
                        return None;
                    }
                    search = hit + 1;
                }
                None
            }
            Prefilter::SingleByte(b) => {
                let mut search = start_pos;
                while search < len {
                    let rel = find_byte_swar(&bytes[search..], b)?;
                    let hit = search + rel;
                    if let Some(end) =
                        self.run_ascii_det_no_caps::<TRACKED>(bytes, 0, hit, &mut steps, step_limit)
                    {
                        return Some((hit, end));
                    }
                    if TRACKED && steps > step_limit {
                        mark_regexp_step_limit_exceeded(enforced_limit);
                        return None;
                    }
                    search = hit + 1;
                }
                None
            }
            Prefilter::FirstBytes(set) => {
                let mut pos = start_pos;
                while pos < len {
                    if set.contains(bytes[pos]) {
                        if let Some(end) = self.run_ascii_det_no_caps::<TRACKED>(
                            bytes,
                            0,
                            pos,
                            &mut steps,
                            step_limit,
                        ) {
                            return Some((pos, end));
                        }
                        if TRACKED && steps > step_limit {
                            mark_regexp_step_limit_exceeded(enforced_limit);
                            return None;
                        }
                    }
                    pos += 1;
                }
                None
            }
            Prefilter::None => {
                for pos in start_pos..=len {
                    if let Some(end) =
                        self.run_ascii_det_no_caps::<TRACKED>(bytes, 0, pos, &mut steps, step_limit)
                    {
                        return Some((pos, end));
                    }
                    if TRACKED && steps > step_limit {
                        mark_regexp_step_limit_exceeded(enforced_limit);
                        return None;
                    }
                }
                None
            }
        }
    }

    /// Find full match writing directly into caller-owned `out: &mut AsciiMatch` (avoids copying
    /// the 176-byte struct on return and only initializes `out.inline_caps[..num_caps]`).
    #[inline]
    pub fn find_ascii_into(
        &self,
        bytes: &[u8],
        start_pos: usize,
        sticky: bool,
        out: &mut AsciiMatch,
    ) -> bool {
        let len = bytes.len();
        if start_pos > len {
            return false;
        }
        if self.ascii_deterministic {
            return self.find_ascii_det_into(bytes, start_pos, sticky, out);
        }
        if let Some(m) = self.find_ascii_nfa(bytes, start_pos, sticky) {
            *out = m;
            true
        } else {
            false
        }
    }

    #[inline]
    fn find_ascii_det_into(
        &self,
        bytes: &[u8],
        start_pos: usize,
        sticky: bool,
        out: &mut AsciiMatch,
    ) -> bool {
        let enforced_limit = active_regexp_step_limit();
        if enforced_limit != 0 {
            return self.find_ascii_det_into_impl::<true>(bytes, start_pos, sticky, out, enforced_limit);
        }
        self.find_ascii_det_into_impl::<false>(bytes, start_pos, sticky, out, 0)
    }

    #[inline]
    fn find_ascii_det_into_impl<const TRACKED: bool>(
        &self,
        bytes: &[u8],
        start_pos: usize,
        sticky: bool,
        out: &mut AsciiMatch,
        enforced_limit: u64,
    ) -> bool {
        let len = bytes.len();
        let step_limit = if TRACKED {
            (enforced_limit as usize).min(MAX_BACKTRACK_STEPS)
        } else {
            usize::MAX
        };
        let mut steps = 0usize;
        if sticky {
            let ok = self.exec_ascii_det_into::<TRACKED>(
                bytes,
                0,
                start_pos,
                start_pos,
                out,
                &mut steps,
                step_limit,
            );
            if TRACKED && !ok && steps > step_limit {
                mark_regexp_step_limit_exceeded(enforced_limit);
            }
            return ok;
        }
        match self.prefilter {
            Prefilter::AnchoredStart => {
                if start_pos != 0 {
                    return false;
                }
                let ok = self.exec_ascii_det_into::<TRACKED>(
                    bytes,
                    self.ascii_anchored_entry_pc,
                    0,
                    0,
                    out,
                    &mut steps,
                    step_limit,
                );
                if TRACKED && !ok && steps > step_limit {
                    mark_regexp_step_limit_exceeded(enforced_limit);
                }
                ok
            }
            Prefilter::WholeLiteralThenDigits {
                off,
                len: llen,
                rare_idx,
                rare_byte,
                rare_exact,
                rare2_idx,
                rare2_byte,
                rare2_exact,
                min,
            } => {
                let needle = &self.ascii_literals[off as usize..off as usize + llen as usize];
                let mut search = start_pos;
                while let Some(hit) = find_literal_rare(
                    bytes,
                    search,
                    needle,
                    rare_idx as usize,
                    rare_byte,
                    rare_exact,
                    rare2_idx as usize,
                    rare2_byte,
                    rare2_exact,
                    false,
                ) {
                    let dstart = hit + llen as usize;
                    let mut end = dstart;
                    while end < len && bytes[end].is_ascii_digit() {
                        end += 1;
                    }
                    if end - dstart >= min as usize {
                        out.start = hit;
                        out.end = end;
                        out.num_caps = 0;
                        out.extra_caps = None;
                        return true;
                    }
                    if TRACKED {
                        steps = steps.saturating_add(1 + ((end - dstart) >> 2));
                        if steps > step_limit {
                            mark_regexp_step_limit_exceeded(enforced_limit);
                            return false;
                        }
                    }
                    search = hit + 1;
                }
                false
            }
            Prefilter::LiteralPrefix {
                off,
                len: llen,
                rare_idx,
                rare_byte,
                rare_exact,
                rare2_idx,
                rare2_byte,
                rare2_exact,
                ic,
                resume_pc,
                skip_bytes,
            } => {
                let needle = &self.ascii_literals[off as usize..off as usize + llen as usize];
                let mut search = start_pos;
                while let Some(hit) = find_literal_rare(
                    bytes,
                    search,
                    needle,
                    rare_idx as usize,
                    rare_byte,
                    rare_exact,
                    rare2_idx as usize,
                    rare2_byte,
                    rare2_exact,
                    ic,
                ) {
                    if self.exec_ascii_det_into::<TRACKED>(
                        bytes,
                        resume_pc as usize,
                        hit + skip_bytes as usize,
                        hit,
                        out,
                        &mut steps,
                        step_limit,
                    ) {
                        return true;
                    }
                    if TRACKED && steps > step_limit {
                        mark_regexp_step_limit_exceeded(enforced_limit);
                        return false;
                    }
                    search = hit + 1;
                }
                false
            }
            Prefilter::SingleByte(b) => {
                let mut search = start_pos;
                while search < len {
                    let Some(rel) = find_byte_swar(&bytes[search..], b) else {
                        return false;
                    };
                    let hit = search + rel;
                    if self.exec_ascii_det_into::<TRACKED>(
                        bytes,
                        0,
                        hit,
                        hit,
                        out,
                        &mut steps,
                        step_limit,
                    ) {
                        return true;
                    }
                    if TRACKED && steps > step_limit {
                        mark_regexp_step_limit_exceeded(enforced_limit);
                        return false;
                    }
                    search = hit + 1;
                }
                false
            }
            Prefilter::FirstBytes(set) => {
                let mut pos = start_pos;
                while pos < len {
                    if set.contains(bytes[pos]) {
                        if self.exec_ascii_det_into::<TRACKED>(
                            bytes,
                            0,
                            pos,
                            pos,
                            out,
                            &mut steps,
                            step_limit,
                        ) {
                            return true;
                        }
                        if TRACKED && steps > step_limit {
                            mark_regexp_step_limit_exceeded(enforced_limit);
                            return false;
                        }
                    }
                    pos += 1;
                }
                false
            }
            Prefilter::None => {
                for pos in start_pos..=len {
                    if self.exec_ascii_det_into::<TRACKED>(
                        bytes,
                        0,
                        pos,
                        pos,
                        out,
                        &mut steps,
                        step_limit,
                    ) {
                        return true;
                    }
                    if TRACKED && steps > step_limit {
                        mark_regexp_step_limit_exceeded(enforced_limit);
                        return false;
                    }
                }
                false
            }
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn exec_ascii_det_into<const TRACKED: bool>(
        &self,
        bytes: &[u8],
        start_pc: usize,
        start_pos: usize,
        match_start: usize,
        out: &mut AsciiMatch,
        steps: &mut usize,
        step_limit: usize,
    ) -> bool {
        let num_caps = self.num_captures;
        let inline_n = num_caps.min(INLINE_CAPS_MAX);
        out.inline_caps[..inline_n].fill((u32::MAX, u32::MAX));
        out.extra_caps = if num_caps > INLINE_CAPS_MAX {
            Some(vec![None; num_caps - INLINE_CAPS_MAX])
        } else {
            None
        };
        if let Some(end) = self.run_ascii_det_inner::<TRACKED>(
            bytes,
            start_pc,
            start_pos,
            &mut out.inline_caps,
            &mut out.extra_caps,
            steps,
            step_limit,
        ) {
            out.start = match_start;
            out.end = end;
            out.num_caps = num_caps;
            true
        } else {
            false
        }
    }

    /// Find full match with all capture groups on an ASCII byte slice.
    #[inline]
    pub fn find_ascii(
        &self,
        bytes: &[u8],
        start_pos: usize,
        sticky: bool,
    ) -> Option<AsciiMatch> {
        let len = bytes.len();
        if start_pos > len {
            return None;
        }
        if self.ascii_deterministic {
            return self.find_ascii_det(bytes, start_pos, sticky);
        }
        self.find_ascii_nfa(bytes, start_pos, sticky)
    }

    #[inline]
    fn find_ascii_det(
        &self,
        bytes: &[u8],
        start_pos: usize,
        sticky: bool,
    ) -> Option<AsciiMatch> {
        let enforced_limit = active_regexp_step_limit();
        if enforced_limit != 0 {
            return self.find_ascii_det_impl::<true>(bytes, start_pos, sticky, enforced_limit);
        }
        self.find_ascii_det_impl::<false>(bytes, start_pos, sticky, 0)
    }

    #[inline]
    fn find_ascii_det_impl<const TRACKED: bool>(
        &self,
        bytes: &[u8],
        start_pos: usize,
        sticky: bool,
        enforced_limit: u64,
    ) -> Option<AsciiMatch> {
        let len = bytes.len();
        let step_limit = if TRACKED {
            (enforced_limit as usize).min(MAX_BACKTRACK_STEPS)
        } else {
            usize::MAX
        };
        let mut steps = 0usize;
        if sticky {
            let res = self.exec_ascii_det::<TRACKED>(
                bytes,
                0,
                start_pos,
                start_pos,
                &mut steps,
                step_limit,
            );
            if TRACKED && res.is_none() && steps > step_limit {
                mark_regexp_step_limit_exceeded(enforced_limit);
            }
            return res;
        }
        match self.prefilter {
            Prefilter::AnchoredStart => {
                if start_pos != 0 {
                    return None;
                }
                let res = self.exec_ascii_det::<TRACKED>(
                    bytes,
                    self.ascii_anchored_entry_pc,
                    0,
                    0,
                    &mut steps,
                    step_limit,
                );
                if TRACKED && res.is_none() && steps > step_limit {
                    mark_regexp_step_limit_exceeded(enforced_limit);
                }
                res
            }
            Prefilter::WholeLiteralThenDigits {
                off,
                len: llen,
                rare_idx,
                rare_byte,
                rare_exact,
                rare2_idx,
                rare2_byte,
                rare2_exact,
                min,
            } => {
                let needle = &self.ascii_literals[off as usize..off as usize + llen as usize];
                let mut search = start_pos;
                while let Some(hit) = find_literal_rare(
                    bytes,
                    search,
                    needle,
                    rare_idx as usize,
                    rare_byte,
                    rare_exact,
                    rare2_idx as usize,
                    rare2_byte,
                    rare2_exact,
                    false,
                ) {
                    let dstart = hit + llen as usize;
                    let mut end = dstart;
                    while end < len && bytes[end].is_ascii_digit() {
                        end += 1;
                    }
                    if end - dstart >= min as usize {
                        return Some(AsciiMatch {
                            start: hit,
                            end,
                            num_caps: 0,
                            inline_caps: [(u32::MAX, u32::MAX); INLINE_CAPS_MAX],
                            extra_caps: None,
                        });
                    }
                    if TRACKED {
                        steps = steps.saturating_add(1 + ((end - dstart) >> 2));
                        if steps > step_limit {
                            mark_regexp_step_limit_exceeded(enforced_limit);
                            return None;
                        }
                    }
                    search = hit + 1;
                }
                None
            }
            Prefilter::LiteralPrefix {
                off,
                len: llen,
                rare_idx,
                rare_byte,
                rare_exact,
                rare2_idx,
                rare2_byte,
                rare2_exact,
                ic,
                resume_pc,
                skip_bytes,
            } => {
                let needle = &self.ascii_literals[off as usize..off as usize + llen as usize];
                let mut search = start_pos;
                while let Some(hit) = find_literal_rare(
                    bytes,
                    search,
                    needle,
                    rare_idx as usize,
                    rare_byte,
                    rare_exact,
                    rare2_idx as usize,
                    rare2_byte,
                    rare2_exact,
                    ic,
                ) {
                    if let Some(m) = self.exec_ascii_det::<TRACKED>(
                        bytes,
                        resume_pc as usize,
                        hit + skip_bytes as usize,
                        hit,
                        &mut steps,
                        step_limit,
                    ) {
                        return Some(m);
                    }
                    if TRACKED && steps > step_limit {
                        mark_regexp_step_limit_exceeded(enforced_limit);
                        return None;
                    }
                    search = hit + 1;
                }
                None
            }
            Prefilter::SingleByte(b) => {
                let mut search = start_pos;
                while search < len {
                    let rel = find_byte_swar(&bytes[search..], b)?;
                    let hit = search + rel;
                    if let Some(m) =
                        self.exec_ascii_det::<TRACKED>(bytes, 0, hit, hit, &mut steps, step_limit)
                    {
                        return Some(m);
                    }
                    if TRACKED && steps > step_limit {
                        mark_regexp_step_limit_exceeded(enforced_limit);
                        return None;
                    }
                    search = hit + 1;
                }
                None
            }
            Prefilter::FirstBytes(set) => {
                let mut pos = start_pos;
                while pos < len {
                    if set.contains(bytes[pos]) {
                        if let Some(m) = self.exec_ascii_det::<TRACKED>(
                            bytes,
                            0,
                            pos,
                            pos,
                            &mut steps,
                            step_limit,
                        ) {
                            return Some(m);
                        }
                        if TRACKED && steps > step_limit {
                            mark_regexp_step_limit_exceeded(enforced_limit);
                            return None;
                        }
                    }
                    pos += 1;
                }
                None
            }
            Prefilter::None => {
                for pos in start_pos..=len {
                    if let Some(m) =
                        self.exec_ascii_det::<TRACKED>(bytes, 0, pos, pos, &mut steps, step_limit)
                    {
                        return Some(m);
                    }
                    if TRACKED && steps > step_limit {
                        mark_regexp_step_limit_exceeded(enforced_limit);
                        return None;
                    }
                }
                None
            }
        }
    }

    #[inline(always)]
    fn exec_ascii_det<const TRACKED: bool>(
        &self,
        bytes: &[u8],
        start_pc: usize,
        start_pos: usize,
        match_start: usize,
        steps: &mut usize,
        step_limit: usize,
    ) -> Option<AsciiMatch> {
        let num_caps = self.num_captures;
        let mut inline_caps = [(u32::MAX, u32::MAX); INLINE_CAPS_MAX];
        let mut extra_caps = if num_caps > INLINE_CAPS_MAX {
            Some(vec![None; num_caps - INLINE_CAPS_MAX])
        } else {
            None
        };
        let end = self.run_ascii_det_inner::<TRACKED>(
            bytes,
            start_pc,
            start_pos,
            &mut inline_caps,
            &mut extra_caps,
            steps,
            step_limit,
        )?;
        Some(AsciiMatch {
            start: match_start,
            end,
            num_caps,
            inline_caps,
            extra_caps,
        })
    }

    /// Ultra-tight straight-line bytecode runner for deterministic ASCII programs (ZERO backtracking,
    /// ZERO heap allocations, ZERO `steps` overhead when `TRACKED == false`).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn run_ascii_det_inner<const TRACKED: bool>(
        &self,
        bytes: &[u8],
        mut pc: usize,
        mut pos: usize,
        inline_caps: &mut [(u32, u32); INLINE_CAPS_MAX],
        extra_caps: &mut Option<Vec<Option<(usize, usize)>>>,
        steps: &mut usize,
        step_limit: usize,
    ) -> Option<usize> {
        #[inline(always)]
        fn save_cap_det(
            inline_caps: &mut [(u32, u32); INLINE_CAPS_MAX],
            extra_caps: &mut Option<Vec<Option<(usize, usize)>>>,
            cap: u16,
            s: usize,
            e: usize,
        ) {
            let gi = cap as usize;
            if gi < INLINE_CAPS_MAX {
                inline_caps[gi] = (s as u32, e as u32);
            } else if let Some(ex) = extra_caps.as_mut() {
                ex[gi - INLINE_CAPS_MAX] = Some((s, e));
            }
        }

        let len = bytes.len();
        let code = &self.ascii_code;
        let classes = &self.ascii_classes;
        let class_swar = &self.ascii_class_swar_excl;
        let literals = &self.ascii_literals;
        let templates = &self.ascii_templates;
        let swar_blocks = &self.ascii_swar_blocks;
        loop {
            if TRACKED {
                *steps = steps.saturating_add(1);
                if *steps > step_limit {
                    return None;
                }
            }
            match code[pc] {
                AsciiInst::SwarTemplate {
                    blk_off,
                    blk_len,
                    byte_len,
                } => {
                    let end = pos + byte_len as usize;
                    if end <= len
                        && match_swar_template(
                            &bytes[pos..end],
                            &swar_blocks[blk_off as usize..blk_off as usize + blk_len as usize],
                        )
                    {
                        pos = end;
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::CapSwarTemplate {
                    cap,
                    blk_off,
                    blk_len,
                    byte_len,
                } => {
                    let end = pos + byte_len as usize;
                    if end <= len
                        && match_swar_template(
                            &bytes[pos..end],
                            &swar_blocks[blk_off as usize..blk_off as usize + blk_len as usize],
                        )
                    {
                        save_cap_det(inline_caps, extra_caps, cap, pos, end);
                        pos = end;
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::CapLiteralThenDigits {
                    cap,
                    off,
                    len: llen,
                    min,
                } => {
                    let l = llen as usize;
                    let dstart = pos + l;
                    if dstart <= len
                        && &bytes[pos..dstart] == &literals[off as usize..off as usize + l]
                    {
                        let mut end = dstart;
                        while end < len && bytes[end].is_ascii_digit() {
                            end += 1;
                        }
                        if end - dstart >= min as usize {
                            save_cap_det(inline_caps, extra_caps, cap, pos, end);
                            pos = end;
                            pc += 1;
                            continue;
                        }
                    }
                    return None;
                }
                AsciiInst::ByteThenClassPossessive { byte, cid, min } => {
                    if pos < len && bytes[pos] == byte {
                        let cstart = pos + 1;
                        let end = scan_class_possessive(
                            bytes,
                            cstart,
                            len,
                            classes[cid as usize],
                            class_swar[cid as usize],
                        );
                        if end - cstart >= min as usize {
                            pos = end;
                            pc += 1;
                            continue;
                        }
                    }
                    return None;
                }
                AsciiInst::CapByteThenClassPossessive {
                    cap,
                    byte,
                    cid,
                    min,
                } => {
                    if pos < len && bytes[pos] == byte {
                        let cstart = pos + 1;
                        let end = scan_class_possessive(
                            bytes,
                            cstart,
                            len,
                            classes[cid as usize],
                            class_swar[cid as usize],
                        );
                        if end - cstart >= min as usize {
                            save_cap_det(inline_caps, extra_caps, cap, pos, end);
                            pos = end;
                            pc += 1;
                            continue;
                        }
                    }
                    return None;
                }
                AsciiInst::OptCapByteThenClassPossessive {
                    cap,
                    byte,
                    cid,
                    min,
                } => {
                    if pos < len && bytes[pos] == byte {
                        let cstart = pos + 1;
                        let end = scan_class_possessive(
                            bytes,
                            cstart,
                            len,
                            classes[cid as usize],
                            class_swar[cid as usize],
                        );
                        if end - cstart < min as usize {
                            return None;
                        }
                        save_cap_det(inline_caps, extra_caps, cap, pos, end);
                        pos = end;
                    }
                    pc += 1;
                }
                AsciiInst::RepeatSpaceThenLiteral {
                    min,
                    off,
                    len: llen,
                } => {
                    let start = pos;
                    if min == 1 && pos < len && bytes[pos] == b' ' {
                        pos += 1;
                        if pos < len && is_ascii_ws(bytes[pos]) {
                            pos += 1;
                            while pos < len && is_ascii_ws(bytes[pos]) {
                                pos += 1;
                            }
                        }
                    } else {
                        while pos < len && is_ascii_ws(bytes[pos]) {
                            pos += 1;
                        }
                        if pos - start < min as usize {
                            return None;
                        }
                    }
                    let l = llen as usize;
                    if pos + l <= len
                        && &bytes[pos..pos + l] == &literals[off as usize..off as usize + l]
                    {
                        pos += l;
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::CapLiteralAlt { cap, alt_idx } => {
                    if pos >= len {
                        return None;
                    }
                    let alt = &self.ascii_literal_alts[alt_idx as usize];
                    let fb = bytes[pos];
                    if !alt.first_bytes.contains(fb) {
                        return None;
                    }
                    let mut matched_len = 0usize;
                    if !alt.ic {
                        for &(off, llen) in &alt.branches {
                            let l = llen as usize;
                            let o = off as usize;
                            if literals[o] == fb
                                && pos + l <= len
                                && &bytes[pos..pos + l] == &literals[o..o + l]
                            {
                                matched_len = l;
                                break;
                            }
                        }
                    } else {
                        let fb_l = fb.to_ascii_lowercase();
                        for &(off, llen) in &alt.branches {
                            let l = llen as usize;
                            let o = off as usize;
                            if literals[o] == fb_l
                                && pos + l <= len
                                && eq_literal_icase(&bytes[pos..pos + l], &literals[o..o + l])
                            {
                                matched_len = l;
                                break;
                            }
                        }
                    }
                    if matched_len != 0 {
                        save_cap_det(inline_caps, extra_caps, cap, pos, pos + matched_len);
                        pos += matched_len;
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::CapRepeatDigitExact { cap, count } => {
                    let end = pos + count as usize;
                    if end > len {
                        return None;
                    }
                    let mut p = pos;
                    while p < end {
                        if !bytes[p].is_ascii_digit() {
                            return None;
                        }
                        p += 1;
                    }
                    save_cap_det(inline_caps, extra_caps, cap, pos, end);
                    pos = end;
                    pc += 1;
                }
                AsciiInst::CapRepeatDigitPossessive { cap, min, max } => {
                    let start = pos;
                    let limit = if max == u32::MAX {
                        len
                    } else {
                        len.min(start.saturating_add(max as usize))
                    };
                    while pos < limit && bytes[pos].is_ascii_digit() {
                        pos += 1;
                    }
                    if pos - start < min as usize {
                        return None;
                    }
                    save_cap_det(inline_caps, extra_caps, cap, start, pos);
                    pc += 1;
                }
                AsciiInst::CapRepeatDigitDelimited { cap, parts, delim } => {
                    let cap_start = pos;
                    let seps = (parts - 1) as usize;
                    let mut ok = true;
                    for _ in 0..seps {
                        let d0 = pos;
                        while pos < len && bytes[pos].is_ascii_digit() {
                            pos += 1;
                        }
                        if pos == d0 || pos >= len || bytes[pos] != delim {
                            ok = false;
                            break;
                        }
                        pos += 1;
                    }
                    if !ok {
                        return None;
                    }
                    let d_last = pos;
                    while pos < len && bytes[pos].is_ascii_digit() {
                        pos += 1;
                    }
                    if pos == d_last {
                        return None;
                    }
                    save_cap_det(inline_caps, extra_caps, cap, cap_start, pos);
                    pc += 1;
                }
                AsciiInst::CapDigitsThenLiteral {
                    cap,
                    min,
                    off,
                    len: llen,
                } => {
                    let start = pos;
                    while pos < len && bytes[pos].is_ascii_digit() {
                        pos += 1;
                    }
                    let l = llen as usize;
                    if pos - start >= min as usize
                        && pos + l <= len
                        && &bytes[pos..pos + l] == &literals[off as usize..off as usize + l]
                    {
                        save_cap_det(inline_caps, extra_caps, cap, start, pos);
                        pos += l;
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::MatchAtEnd => {
                    return if pos == len { Some(pos) } else { None };
                }
                AsciiInst::FixedTemplate { off, len: llen } => {
                    let l = llen as usize;
                    let end = pos + l;
                    if end <= len
                        && match_template(
                            &bytes[pos..end],
                            &templates[off as usize..off as usize + l],
                            classes,
                        )
                    {
                        pos = end;
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::LiteralThenDigits {
                    off,
                    len: llen,
                    min,
                } => {
                    let l = llen as usize;
                    let dstart = pos + l;
                    if dstart <= len
                        && &bytes[pos..dstart] == &literals[off as usize..off as usize + l]
                    {
                        let mut end = dstart;
                        while end < len && bytes[end].is_ascii_digit() {
                            end += 1;
                        }
                        if end - dstart >= min as usize {
                            pos = end;
                            pc += 1;
                            continue;
                        }
                    }
                    return None;
                }
                AsciiInst::Byte(b) => {
                    if pos < len && bytes[pos] == b {
                        pos += 1;
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::ByteIcase(lb) => {
                    if pos < len && (bytes[pos] | 0x20) == lb {
                        pos += 1;
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::Literal { off, len: llen } => {
                    let l = llen as usize;
                    let end = pos + l;
                    if end <= len && &bytes[pos..end] == &literals[off as usize..off as usize + l] {
                        pos = end;
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::LiteralIcase { off, len: llen } => {
                    let l = llen as usize;
                    let end = pos + l;
                    if end <= len
                        && eq_literal_icase(
                            &bytes[pos..end],
                            &literals[off as usize..off as usize + l],
                        )
                    {
                        pos = end;
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::AnyByte => {
                    if pos < len {
                        pos += 1;
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::DotNoNl => {
                    if pos < len {
                        let b = bytes[pos];
                        if b != b'\n' && b != b'\r' {
                            pos += 1;
                            pc += 1;
                            continue;
                        }
                    }
                    return None;
                }
                AsciiInst::Class(cid) => {
                    if pos < len && classes[cid as usize].contains(bytes[pos]) {
                        pos += 1;
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::Digit => {
                    if pos < len && bytes[pos].is_ascii_digit() {
                        pos += 1;
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::Space => {
                    if pos < len && is_ascii_ws(bytes[pos]) {
                        pos += 1;
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::Word => {
                    if pos < len && is_word_byte(bytes[pos]) {
                        pos += 1;
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::RepeatDigitExact(count) => {
                    let c = count as usize;
                    let end = pos + c;
                    if end > len {
                        return None;
                    }
                    let mut p = pos;
                    while p < end {
                        if !bytes[p].is_ascii_digit() {
                            return None;
                        }
                        p += 1;
                    }
                    pos = end;
                    pc += 1;
                }
                AsciiInst::RepeatClassExact { cid, count } => {
                    let c = count as usize;
                    let end = pos + c;
                    if end > len {
                        return None;
                    }
                    let set = classes[cid as usize];
                    let mut p = pos;
                    while p < end {
                        if !set.contains(bytes[p]) {
                            return None;
                        }
                        p += 1;
                    }
                    pos = end;
                    pc += 1;
                }
                AsciiInst::RepeatDigitPossessive { min, max } => {
                    let start = pos;
                    let limit = if max == u32::MAX {
                        len
                    } else {
                        len.min(start.saturating_add(max as usize))
                    };
                    while pos < limit && bytes[pos].is_ascii_digit() {
                        pos += 1;
                    }
                    if TRACKED {
                        *steps = steps.saturating_add((pos - start) >> 2);
                        if *steps > step_limit {
                            return None;
                        }
                    }
                    if pos - start < min as usize {
                        return None;
                    }
                    pc += 1;
                }
                AsciiInst::RepeatSpacePossessive { min, max } => {
                    if min == 1 && max == u32::MAX && pos < len && bytes[pos] == b' ' {
                        let start = pos;
                        pos += 1;
                        if pos < len && is_ascii_ws(bytes[pos]) {
                            pos += 1;
                            while pos < len && is_ascii_ws(bytes[pos]) {
                                pos += 1;
                            }
                        }
                        if TRACKED {
                            *steps = steps.saturating_add((pos - start) >> 2);
                            if *steps > step_limit {
                                return None;
                            }
                        }
                        pc += 1;
                    } else {
                        let start = pos;
                        let limit = if max == u32::MAX {
                            len
                        } else {
                            len.min(start.saturating_add(max as usize))
                        };
                        while pos < limit && is_ascii_ws(bytes[pos]) {
                            pos += 1;
                        }
                        if TRACKED {
                            *steps = steps.saturating_add((pos - start) >> 2);
                            if *steps > step_limit {
                                return None;
                            }
                        }
                        if pos - start < min as usize {
                            return None;
                        }
                        pc += 1;
                    }
                }
                AsciiInst::RepeatClassPossessive { cid, min, max } => {
                    let start = pos;
                    let limit = if max == u32::MAX {
                        len
                    } else {
                        len.min(start.saturating_add(max as usize))
                    };
                    let set = classes[cid as usize];
                    let s0 = set.0[0];
                    let s1 = set.0[1];
                    while pos < limit {
                        let b = bytes[pos];
                        let w = if b < 64 { s0 } else { s1 };
                        if ((w >> (b & 63)) & 1) == 0 {
                            break;
                        }
                        pos += 1;
                    }
                    if TRACKED {
                        *steps = steps.saturating_add((pos - start) >> 2);
                        if *steps > step_limit {
                            return None;
                        }
                    }
                    if pos - start < min as usize {
                        return None;
                    }
                    pc += 1;
                }
                AsciiInst::RepeatDigitUntilByte { min, byte } => {
                    let start = pos;
                    while pos < len && bytes[pos].is_ascii_digit() {
                        pos += 1;
                    }
                    if TRACKED {
                        *steps = steps.saturating_add((pos - start) >> 2);
                        if *steps > step_limit {
                            return None;
                        }
                    }
                    if pos - start >= min as usize && pos < len && bytes[pos] == byte {
                        pos += 1;
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::RepeatSpaceUntilByte { min, byte } => {
                    if min == 1 && pos < len && bytes[pos] == b' ' {
                        let start = pos;
                        pos += 1;
                        if pos < len && bytes[pos] == byte {
                            pos += 1;
                            pc += 1;
                            continue;
                        }
                        while pos < len && is_ascii_ws(bytes[pos]) {
                            pos += 1;
                        }
                        if TRACKED {
                            *steps = steps.saturating_add((pos - start) >> 2);
                            if *steps > step_limit {
                                return None;
                            }
                        }
                        if pos < len && bytes[pos] == byte {
                            pos += 1;
                            pc += 1;
                            continue;
                        }
                        return None;
                    }
                    let start = pos;
                    while pos < len && is_ascii_ws(bytes[pos]) {
                        pos += 1;
                    }
                    if TRACKED {
                        *steps = steps.saturating_add((pos - start) >> 2);
                        if *steps > step_limit {
                            return None;
                        }
                    }
                    if pos - start >= min as usize && pos < len && bytes[pos] == byte {
                        pos += 1;
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::RepeatClassUntilByte { cid, min, byte } => {
                    let start = pos;
                    let set = classes[cid as usize];
                    let s0 = set.0[0];
                    let s1 = set.0[1];
                    while pos < len {
                        let b = bytes[pos];
                        let w = if b < 64 { s0 } else { s1 };
                        if ((w >> (b & 63)) & 1) == 0 {
                            break;
                        }
                        pos += 1;
                    }
                    if TRACKED {
                        *steps = steps.saturating_add((pos - start) >> 2);
                        if *steps > step_limit {
                            return None;
                        }
                    }
                    if pos - start >= min as usize && pos < len && bytes[pos] == byte {
                        pos += 1;
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::LiteralAlt(alt_idx) => {
                    if pos >= len {
                        return None;
                    }
                    let alt = &self.ascii_literal_alts[alt_idx as usize];
                    let fb = bytes[pos];
                    if !alt.first_bytes.contains(fb) {
                        return None;
                    }
                    let mut matched = false;
                    if !alt.ic {
                        for &(off, llen) in &alt.branches {
                            let l = llen as usize;
                            let o = off as usize;
                            if literals[o] == fb
                                && pos + l <= len
                                && &bytes[pos..pos + l] == &literals[o..o + l]
                            {
                                pos += l;
                                matched = true;
                                break;
                            }
                        }
                    } else {
                        let fb_l = fb.to_ascii_lowercase();
                        for &(off, llen) in &alt.branches {
                            let l = llen as usize;
                            let o = off as usize;
                            if literals[o] == fb_l
                                && pos + l <= len
                                && eq_literal_icase(&bytes[pos..pos + l], &literals[o..o + l])
                            {
                                pos += l;
                                matched = true;
                                break;
                            }
                        }
                    }
                    if matched {
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::JumpUnlessByte { byte, skip_pc } => {
                    if pos < len && bytes[pos] == byte {
                        pc += 1;
                    } else {
                        pc = skip_pc as usize;
                    }
                }
                AsciiInst::JumpUnlessClass { cid, skip_pc } => {
                    if pos < len && classes[cid as usize].contains(bytes[pos]) {
                        pc += 1;
                    } else {
                        pc = skip_pc as usize;
                    }
                }
                AsciiInst::AnchorStart => {
                    if pos == 0 {
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::AnchorStartMl => {
                    if pos == 0 || bytes[pos - 1] == b'\n' || bytes[pos - 1] == b'\r' {
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::AnchorEnd => {
                    if pos == len {
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::AnchorEndMl => {
                    if pos == len || bytes[pos] == b'\n' || bytes[pos] == b'\r' {
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::WordBoundary(neg) => {
                    let prev_w = pos > 0 && is_word_byte(bytes[pos - 1]);
                    let next_w = pos < len && is_word_byte(bytes[pos]);
                    if (prev_w != next_w) != neg {
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::SaveStart(g) => {
                    let gi = g as usize;
                    if gi < INLINE_CAPS_MAX {
                        inline_caps[gi] = (pos as u32, pos as u32);
                    } else if let Some(ex) = extra_caps.as_mut() {
                        ex[gi - INLINE_CAPS_MAX] = Some((pos, pos));
                    }
                    pc += 1;
                }
                AsciiInst::SaveEnd(g) => {
                    let gi = g as usize;
                    if gi < INLINE_CAPS_MAX {
                        let s = inline_caps[gi].0;
                        if s != u32::MAX {
                            inline_caps[gi].1 = pos as u32;
                        }
                    } else if let Some(ex) = extra_caps.as_mut() {
                        if let Some((s, _)) = ex[gi - INLINE_CAPS_MAX] {
                            ex[gi - INLINE_CAPS_MAX] = Some((s, pos));
                        }
                    }
                    pc += 1;
                }
                AsciiInst::Backref { group, ic } => {
                    let gi = (group - 1) as usize;
                    let cap = if gi < INLINE_CAPS_MAX {
                        let (s, e) = inline_caps[gi];
                        if s == u32::MAX {
                            None
                        } else {
                            Some((s as usize, e as usize))
                        }
                    } else if let Some(ex) = extra_caps.as_ref() {
                        ex[gi - INLINE_CAPS_MAX]
                    } else {
                        None
                    };
                    if let Some((cs, ce)) = cap {
                        let blen = ce - cs;
                        if pos + blen <= len {
                            let ok = if !ic {
                                &bytes[pos..pos + blen] == &bytes[cs..ce]
                            } else {
                                bytes[pos..pos + blen].eq_ignore_ascii_case(&bytes[cs..ce])
                            };
                            if ok {
                                pos += blen;
                                pc += 1;
                                continue;
                            }
                        }
                        return None;
                    } else {
                        pc += 1;
                    }
                }
                AsciiInst::Lookahead {
                    positive,
                    sub_pc,
                    after_pc,
                } => {
                    let mut sub_inline = *inline_caps;
                    let mut sub_extra = extra_caps.clone();
                    let sub_res = self.run_ascii_det_inner::<TRACKED>(
                        bytes,
                        sub_pc as usize,
                        pos,
                        &mut sub_inline,
                        &mut sub_extra,
                        steps,
                        step_limit,
                    );
                    if TRACKED && *steps > step_limit {
                        return None;
                    }
                    match (positive, sub_res) {
                        (true, Some(_)) => {
                            *inline_caps = sub_inline;
                            *extra_caps = sub_extra;
                            pc = after_pc as usize;
                        }
                        (false, None) => {
                            pc = after_pc as usize;
                        }
                        _ => return None,
                    }
                }
                AsciiInst::Jump(target) => {
                    pc = target as usize;
                }
                AsciiInst::Fail => return None,
                AsciiInst::Match => return Some(pos),
                _ => unreachable!("non-deterministic opcode in deterministic runner"),
            }
        }
    }

    /// Even tighter deterministic runner for `.test()` / literal `.replace()` when no captures or
    /// backrefs need to be saved!
    #[inline]
    fn run_ascii_det_no_caps<const TRACKED: bool>(
        &self,
        bytes: &[u8],
        mut pc: usize,
        mut pos: usize,
        steps: &mut usize,
        step_limit: usize,
    ) -> Option<usize> {
        let len = bytes.len();
        let code = &self.ascii_code;
        let classes = &self.ascii_classes;
        let class_swar = &self.ascii_class_swar_excl;
        let literals = &self.ascii_literals;
        let templates = &self.ascii_templates;
        let swar_blocks = &self.ascii_swar_blocks;
        loop {
            if TRACKED {
                *steps = steps.saturating_add(1);
                if *steps > step_limit {
                    return None;
                }
            }
            match code[pc] {
                AsciiInst::SwarTemplate {
                    blk_off,
                    blk_len,
                    byte_len,
                }
                | AsciiInst::CapSwarTemplate {
                    blk_off,
                    blk_len,
                    byte_len,
                    ..
                } => {
                    let end = pos + byte_len as usize;
                    if end <= len
                        && match_swar_template(
                            &bytes[pos..end],
                            &swar_blocks[blk_off as usize..blk_off as usize + blk_len as usize],
                        )
                    {
                        pos = end;
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::ByteThenClassPossessive { byte, cid, min }
                | AsciiInst::CapByteThenClassPossessive {
                    byte, cid, min, ..
                } => {
                    if pos < len && bytes[pos] == byte {
                        let cstart = pos + 1;
                        let end = scan_class_possessive(
                            bytes,
                            cstart,
                            len,
                            classes[cid as usize],
                            class_swar[cid as usize],
                        );
                        if end - cstart >= min as usize {
                            pos = end;
                            pc += 1;
                            continue;
                        }
                    }
                    return None;
                }
                AsciiInst::OptCapByteThenClassPossessive {
                    byte, cid, min, ..
                } => {
                    if pos < len && bytes[pos] == byte {
                        let cstart = pos + 1;
                        let end = scan_class_possessive(
                            bytes,
                            cstart,
                            len,
                            classes[cid as usize],
                            class_swar[cid as usize],
                        );
                        if end - cstart < min as usize {
                            return None;
                        }
                        pos = end;
                    }
                    pc += 1;
                }
                AsciiInst::RepeatSpaceThenLiteral {
                    min,
                    off,
                    len: llen,
                } => {
                    let start = pos;
                    if min == 1 && pos < len && bytes[pos] == b' ' {
                        pos += 1;
                        if pos < len && is_ascii_ws(bytes[pos]) {
                            pos += 1;
                            while pos < len && is_ascii_ws(bytes[pos]) {
                                pos += 1;
                            }
                        }
                    } else {
                        while pos < len && is_ascii_ws(bytes[pos]) {
                            pos += 1;
                        }
                        if pos - start < min as usize {
                            return None;
                        }
                    }
                    let l = llen as usize;
                    if pos + l <= len
                        && &bytes[pos..pos + l] == &literals[off as usize..off as usize + l]
                    {
                        pos += l;
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::CapLiteralThenDigits {
                    off,
                    len: llen,
                    min,
                    ..
                } => {
                    let l = llen as usize;
                    let dstart = pos + l;
                    if dstart <= len
                        && &bytes[pos..dstart] == &literals[off as usize..off as usize + l]
                    {
                        let mut end = dstart;
                        while end < len && bytes[end].is_ascii_digit() {
                            end += 1;
                        }
                        if end - dstart >= min as usize {
                            pos = end;
                            pc += 1;
                            continue;
                        }
                    }
                    return None;
                }
                AsciiInst::CapLiteralAlt { alt_idx, .. } => {
                    if pos >= len {
                        return None;
                    }
                    let alt = &self.ascii_literal_alts[alt_idx as usize];
                    let fb = bytes[pos];
                    if !alt.first_bytes.contains(fb) {
                        return None;
                    }
                    let mut matched = false;
                    if !alt.ic {
                        for &(off, llen) in &alt.branches {
                            let l = llen as usize;
                            let o = off as usize;
                            if literals[o] == fb
                                && pos + l <= len
                                && &bytes[pos..pos + l] == &literals[o..o + l]
                            {
                                pos += l;
                                matched = true;
                                break;
                            }
                        }
                    } else {
                        let fb_l = fb.to_ascii_lowercase();
                        for &(off, llen) in &alt.branches {
                            let l = llen as usize;
                            let o = off as usize;
                            if literals[o] == fb_l
                                && pos + l <= len
                                && eq_literal_icase(&bytes[pos..pos + l], &literals[o..o + l])
                            {
                                pos += l;
                                matched = true;
                                break;
                            }
                        }
                    }
                    if matched {
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::CapRepeatDigitExact { count, .. } => {
                    let end = pos + count as usize;
                    if end > len {
                        return None;
                    }
                    while pos < end {
                        if !bytes[pos].is_ascii_digit() {
                            return None;
                        }
                        pos += 1;
                    }
                    pc += 1;
                }
                AsciiInst::CapRepeatDigitPossessive { min, max, .. } => {
                    let start = pos;
                    let limit = if max == u32::MAX {
                        len
                    } else {
                        len.min(start.saturating_add(max as usize))
                    };
                    while pos < limit && bytes[pos].is_ascii_digit() {
                        pos += 1;
                    }
                    if pos - start < min as usize {
                        return None;
                    }
                    pc += 1;
                }
                AsciiInst::CapRepeatDigitDelimited { parts, delim, .. } => {
                    let seps = (parts - 1) as usize;
                    let mut ok = true;
                    for _ in 0..seps {
                        let d0 = pos;
                        while pos < len && bytes[pos].is_ascii_digit() {
                            pos += 1;
                        }
                        if pos == d0 || pos >= len || bytes[pos] != delim {
                            ok = false;
                            break;
                        }
                        pos += 1;
                    }
                    if !ok {
                        return None;
                    }
                    let d_last = pos;
                    while pos < len && bytes[pos].is_ascii_digit() {
                        pos += 1;
                    }
                    if pos == d_last {
                        return None;
                    }
                    pc += 1;
                }
                AsciiInst::CapDigitsThenLiteral {
                    min,
                    off,
                    len: llen,
                    ..
                } => {
                    let start = pos;
                    while pos < len && bytes[pos].is_ascii_digit() {
                        pos += 1;
                    }
                    let l = llen as usize;
                    if pos - start >= min as usize
                        && pos + l <= len
                        && &bytes[pos..pos + l] == &literals[off as usize..off as usize + l]
                    {
                        pos += l;
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::MatchAtEnd => {
                    return if pos == len { Some(pos) } else { None };
                }
                AsciiInst::FixedTemplate { off, len: llen } => {
                    let l = llen as usize;
                    let end = pos + l;
                    if end <= len
                        && match_template(
                            &bytes[pos..end],
                            &templates[off as usize..off as usize + l],
                            classes,
                        )
                    {
                        pos = end;
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::LiteralThenDigits {
                    off,
                    len: llen,
                    min,
                } => {
                    let l = llen as usize;
                    let dstart = pos + l;
                    if dstart <= len
                        && &bytes[pos..dstart] == &literals[off as usize..off as usize + l]
                    {
                        let mut end = dstart;
                        while end < len && bytes[end].is_ascii_digit() {
                            end += 1;
                        }
                        if end - dstart >= min as usize {
                            pos = end;
                            pc += 1;
                            continue;
                        }
                    }
                    return None;
                }
                AsciiInst::Byte(b) => {
                    if pos < len && bytes[pos] == b {
                        pos += 1;
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::ByteIcase(lb) => {
                    if pos < len && (bytes[pos] | 0x20) == lb {
                        pos += 1;
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::Literal { off, len: llen } => {
                    let l = llen as usize;
                    let end = pos + l;
                    if end <= len && &bytes[pos..end] == &literals[off as usize..off as usize + l] {
                        pos = end;
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::LiteralIcase { off, len: llen } => {
                    let l = llen as usize;
                    let end = pos + l;
                    if end <= len
                        && eq_literal_icase(
                            &bytes[pos..end],
                            &literals[off as usize..off as usize + l],
                        )
                    {
                        pos = end;
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::AnyByte => {
                    if pos < len {
                        pos += 1;
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::DotNoNl => {
                    if pos < len {
                        let b = bytes[pos];
                        if b != b'\n' && b != b'\r' {
                            pos += 1;
                            pc += 1;
                            continue;
                        }
                    }
                    return None;
                }
                AsciiInst::Class(cid) => {
                    if pos < len && classes[cid as usize].contains(bytes[pos]) {
                        pos += 1;
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::Digit => {
                    if pos < len && bytes[pos].is_ascii_digit() {
                        pos += 1;
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::Space => {
                    if pos < len && is_ascii_ws(bytes[pos]) {
                        pos += 1;
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::Word => {
                    if pos < len && is_word_byte(bytes[pos]) {
                        pos += 1;
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::RepeatDigitExact(count) => {
                    let end = pos + count as usize;
                    if end > len {
                        return None;
                    }
                    while pos < end {
                        if !bytes[pos].is_ascii_digit() {
                            return None;
                        }
                        pos += 1;
                    }
                    pc += 1;
                }
                AsciiInst::RepeatClassExact { cid, count } => {
                    let end = pos + count as usize;
                    if end > len {
                        return None;
                    }
                    let set = classes[cid as usize];
                    while pos < end {
                        if !set.contains(bytes[pos]) {
                            return None;
                        }
                        pos += 1;
                    }
                    pc += 1;
                }
                AsciiInst::RepeatDigitPossessive { min, max } => {
                    let start = pos;
                    let limit = if max == u32::MAX {
                        len
                    } else {
                        len.min(start.saturating_add(max as usize))
                    };
                    while pos < limit && bytes[pos].is_ascii_digit() {
                        pos += 1;
                    }
                    if TRACKED {
                        *steps = steps.saturating_add((pos - start) >> 2);
                        if *steps > step_limit {
                            return None;
                        }
                    }
                    if pos - start < min as usize {
                        return None;
                    }
                    pc += 1;
                }
                AsciiInst::RepeatSpacePossessive { min, max } => {
                    if min == 1 && max == u32::MAX && pos < len && bytes[pos] == b' ' {
                        let start = pos;
                        pos += 1;
                        if pos < len && is_ascii_ws(bytes[pos]) {
                            pos += 1;
                            while pos < len && is_ascii_ws(bytes[pos]) {
                                pos += 1;
                            }
                        }
                        if TRACKED {
                            *steps = steps.saturating_add((pos - start) >> 2);
                            if *steps > step_limit {
                                return None;
                            }
                        }
                        pc += 1;
                    } else {
                        let start = pos;
                        let limit = if max == u32::MAX {
                            len
                        } else {
                            len.min(start.saturating_add(max as usize))
                        };
                        while pos < limit && is_ascii_ws(bytes[pos]) {
                            pos += 1;
                        }
                        if TRACKED {
                            *steps = steps.saturating_add((pos - start) >> 2);
                            if *steps > step_limit {
                                return None;
                            }
                        }
                        if pos - start < min as usize {
                            return None;
                        }
                        pc += 1;
                    }
                }
                AsciiInst::RepeatClassPossessive { cid, min, max } => {
                    let start = pos;
                    let limit = if max == u32::MAX {
                        len
                    } else {
                        len.min(start.saturating_add(max as usize))
                    };
                    let set = classes[cid as usize];
                    let s0 = set.0[0];
                    let s1 = set.0[1];
                    while pos < limit {
                        let b = bytes[pos];
                        let w = if b < 64 { s0 } else { s1 };
                        if ((w >> (b & 63)) & 1) == 0 {
                            break;
                        }
                        pos += 1;
                    }
                    if TRACKED {
                        *steps = steps.saturating_add((pos - start) >> 2);
                        if *steps > step_limit {
                            return None;
                        }
                    }
                    if pos - start < min as usize {
                        return None;
                    }
                    pc += 1;
                }
                AsciiInst::RepeatDigitUntilByte { min, byte } => {
                    let start = pos;
                    while pos < len && bytes[pos].is_ascii_digit() {
                        pos += 1;
                    }
                    if TRACKED {
                        *steps = steps.saturating_add((pos - start) >> 2);
                        if *steps > step_limit {
                            return None;
                        }
                    }
                    if pos - start >= min as usize && pos < len && bytes[pos] == byte {
                        pos += 1;
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::RepeatSpaceUntilByte { min, byte } => {
                    if min == 1 && pos < len && bytes[pos] == b' ' {
                        let start = pos;
                        pos += 1;
                        if pos < len && bytes[pos] == byte {
                            pos += 1;
                            pc += 1;
                            continue;
                        }
                        while pos < len && is_ascii_ws(bytes[pos]) {
                            pos += 1;
                        }
                        if TRACKED {
                            *steps = steps.saturating_add((pos - start) >> 2);
                            if *steps > step_limit {
                                return None;
                            }
                        }
                        if pos < len && bytes[pos] == byte {
                            pos += 1;
                            pc += 1;
                            continue;
                        }
                        return None;
                    }
                    let start = pos;
                    while pos < len && is_ascii_ws(bytes[pos]) {
                        pos += 1;
                    }
                    if TRACKED {
                        *steps = steps.saturating_add((pos - start) >> 2);
                        if *steps > step_limit {
                            return None;
                        }
                    }
                    if pos - start >= min as usize && pos < len && bytes[pos] == byte {
                        pos += 1;
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::RepeatClassUntilByte { cid, min, byte } => {
                    let start = pos;
                    let set = classes[cid as usize];
                    let s0 = set.0[0];
                    let s1 = set.0[1];
                    while pos < len {
                        let b = bytes[pos];
                        let w = if b < 64 { s0 } else { s1 };
                        if ((w >> (b & 63)) & 1) == 0 {
                            break;
                        }
                        pos += 1;
                    }
                    if TRACKED {
                        *steps = steps.saturating_add((pos - start) >> 2);
                        if *steps > step_limit {
                            return None;
                        }
                    }
                    if pos - start >= min as usize && pos < len && bytes[pos] == byte {
                        pos += 1;
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::LiteralAlt(alt_idx) => {
                    if pos >= len {
                        return None;
                    }
                    let alt = &self.ascii_literal_alts[alt_idx as usize];
                    let fb = bytes[pos];
                    if !alt.first_bytes.contains(fb) {
                        return None;
                    }
                    let mut matched = false;
                    if !alt.ic {
                        for &(off, llen) in &alt.branches {
                            let l = llen as usize;
                            let o = off as usize;
                            if literals[o] == fb
                                && pos + l <= len
                                && &bytes[pos..pos + l] == &literals[o..o + l]
                            {
                                pos += l;
                                matched = true;
                                break;
                            }
                        }
                    } else {
                        let fb_l = fb.to_ascii_lowercase();
                        for &(off, llen) in &alt.branches {
                            let l = llen as usize;
                            let o = off as usize;
                            if literals[o] == fb_l
                                && pos + l <= len
                                && eq_literal_icase(&bytes[pos..pos + l], &literals[o..o + l])
                            {
                                pos += l;
                                matched = true;
                                break;
                            }
                        }
                    }
                    if matched {
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::JumpUnlessByte { byte, skip_pc } => {
                    if pos < len && bytes[pos] == byte {
                        pc += 1;
                    } else {
                        pc = skip_pc as usize;
                    }
                }
                AsciiInst::JumpUnlessClass { cid, skip_pc } => {
                    if pos < len && classes[cid as usize].contains(bytes[pos]) {
                        pc += 1;
                    } else {
                        pc = skip_pc as usize;
                    }
                }
                AsciiInst::AnchorStart => {
                    if pos == 0 {
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::AnchorStartMl => {
                    if pos == 0 || bytes[pos - 1] == b'\n' || bytes[pos - 1] == b'\r' {
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::AnchorEnd => {
                    if pos == len {
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::AnchorEndMl => {
                    if pos == len || bytes[pos] == b'\n' || bytes[pos] == b'\r' {
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::WordBoundary(neg) => {
                    let prev_w = pos > 0 && is_word_byte(bytes[pos - 1]);
                    let next_w = pos < len && is_word_byte(bytes[pos]);
                    if (prev_w != next_w) != neg {
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                AsciiInst::SaveStart(_) | AsciiInst::SaveEnd(_) => {
                    pc += 1;
                }
                AsciiInst::Lookahead {
                    positive,
                    sub_pc,
                    after_pc,
                } => {
                    let hit = self
                        .run_ascii_det_no_caps::<TRACKED>(
                            bytes,
                            sub_pc as usize,
                            pos,
                            steps,
                            step_limit,
                        )
                        .is_some();
                    if TRACKED && *steps > step_limit {
                        return None;
                    }
                    if hit == positive {
                        pc = after_pc as usize;
                    } else {
                        return None;
                    }
                }
                AsciiInst::Jump(target) => {
                    pc = target as usize;
                }
                AsciiInst::Fail => return None,
                AsciiInst::Match => return Some(pos),
                _ => unreachable!("non-deterministic opcode in deterministic runner"),
            }
        }
    }

    // ---------- General Backtracking ASCII NFA (Undo-Log + Failed-State Memo) ----------

    fn find_ascii_nfa(&self, bytes: &[u8], start_pos: usize, sticky: bool) -> Option<AsciiMatch> {
        let len = bytes.len();
        let (step_limit, bt_limit, enforced_limit) = effective_regexp_limits();
        let mut steps = 0usize;
        let mut backtracks = 0usize;
        if sticky {
            return self.exec_ascii_nfa(
                bytes,
                0,
                start_pos,
                start_pos,
                &mut steps,
                &mut backtracks,
                step_limit,
                bt_limit,
                enforced_limit,
            );
        }
        match self.prefilter {
            Prefilter::AnchoredStart => {
                if start_pos != 0 {
                    return None;
                }
                self.exec_ascii_nfa(
                    bytes,
                    0,
                    0,
                    0,
                    &mut steps,
                    &mut backtracks,
                    step_limit,
                    bt_limit,
                    enforced_limit,
                )
            }
            Prefilter::WholeLiteralThenDigits { .. } => unreachable!(),
            Prefilter::LiteralPrefix {
                off,
                len: llen,
                rare_idx,
                rare_byte,
                rare_exact,
                rare2_idx,
                rare2_byte,
                rare2_exact,
                ic,
                resume_pc,
                skip_bytes,
            } => {
                let needle = &self.ascii_literals[off as usize..off as usize + llen as usize];
                let mut search = start_pos;
                while let Some(hit) = find_literal_rare(
                    bytes,
                    search,
                    needle,
                    rare_idx as usize,
                    rare_byte,
                    rare_exact,
                    rare2_idx as usize,
                    rare2_byte,
                    rare2_exact,
                    ic,
                ) {
                    if steps >= step_limit || backtracks >= bt_limit {
                        mark_regexp_step_limit_exceeded(enforced_limit);
                        return None;
                    }
                    if let Some(m) = self.exec_ascii_nfa(
                        bytes,
                        resume_pc as usize,
                        hit + skip_bytes as usize,
                        hit,
                        &mut steps,
                        &mut backtracks,
                        step_limit,
                        bt_limit,
                        enforced_limit,
                    ) {
                        return Some(m);
                    }
                    search = hit + 1;
                }
                None
            }
            Prefilter::SingleByte(b) => {
                let mut search = start_pos;
                while search < len {
                    if steps >= step_limit || backtracks >= bt_limit {
                        mark_regexp_step_limit_exceeded(enforced_limit);
                        return None;
                    }
                    let rel = find_byte_swar(&bytes[search..], b)?;
                    let hit = search + rel;
                    if let Some(m) = self.exec_ascii_nfa(
                        bytes,
                        0,
                        hit,
                        hit,
                        &mut steps,
                        &mut backtracks,
                        step_limit,
                        bt_limit,
                        enforced_limit,
                    ) {
                        return Some(m);
                    }
                    search = hit + 1;
                }
                None
            }
            Prefilter::FirstBytes(set) => {
                let mut pos = start_pos;
                while pos < len {
                    if steps >= step_limit || backtracks >= bt_limit {
                        mark_regexp_step_limit_exceeded(enforced_limit);
                        return None;
                    }
                    if set.contains(bytes[pos]) {
                        if let Some(m) = self.exec_ascii_nfa(
                            bytes,
                            0,
                            pos,
                            pos,
                            &mut steps,
                            &mut backtracks,
                            step_limit,
                            bt_limit,
                            enforced_limit,
                        ) {
                            return Some(m);
                        }
                    }
                    pos += 1;
                }
                None
            }
            Prefilter::None => {
                for pos in start_pos..=len {
                    if steps >= step_limit || backtracks >= bt_limit {
                        mark_regexp_step_limit_exceeded(enforced_limit);
                        return None;
                    }
                    if let Some(m) = self.exec_ascii_nfa(
                        bytes,
                        0,
                        pos,
                        pos,
                        &mut steps,
                        &mut backtracks,
                        step_limit,
                        bt_limit,
                        enforced_limit,
                    ) {
                        return Some(m);
                    }
                }
                None
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_ascii_nfa(
        &self,
        bytes: &[u8],
        start_pc: usize,
        start_pos: usize,
        match_start: usize,
        steps: &mut usize,
        backtracks: &mut usize,
        step_limit: usize,
        bt_limit: usize,
        enforced_limit: u64,
    ) -> Option<AsciiMatch> {
        let num_caps = self.num_captures;
        let mut caps_inline = [u32::MAX; INLINE_CAPS_MAX * 2];
        let mut caps_extra = if num_caps > INLINE_CAPS_MAX {
            vec![u32::MAX; num_caps * 2]
        } else {
            Vec::new()
        };
        let caps_slice: &mut [u32] = if num_caps > INLINE_CAPS_MAX {
            &mut caps_extra
        } else {
            &mut caps_inline[..num_caps * 2]
        };

        let end_opt = EXEC_SCRATCH.with(|cell| {
            if let Ok(mut scratch) = cell.try_borrow_mut() {
                let res = self.run_ascii_nfa(
                    bytes,
                    start_pc,
                    start_pos,
                    None,
                    caps_slice,
                    &mut scratch,
                    steps,
                    backtracks,
                    step_limit,
                    bt_limit,
                    enforced_limit,
                );
                scratch.shrink_if_oversized();
                res
            } else {
                let mut local = ExecScratch::new();
                self.run_ascii_nfa(
                    bytes,
                    start_pc,
                    start_pos,
                    None,
                    caps_slice,
                    &mut local,
                    steps,
                    backtracks,
                    step_limit,
                    bt_limit,
                    enforced_limit,
                )
            }
        });

        let end = end_opt?;
        let mut inline_caps = [(u32::MAX, u32::MAX); INLINE_CAPS_MAX];
        let inline_n = num_caps.min(INLINE_CAPS_MAX);
        for i in 0..inline_n {
            inline_caps[i] = (caps_slice[i * 2], caps_slice[i * 2 + 1]);
        }
        let extra_caps = if num_caps > INLINE_CAPS_MAX {
            let mut v = Vec::with_capacity(num_caps - INLINE_CAPS_MAX);
            for i in INLINE_CAPS_MAX..num_caps {
                let s = caps_slice[i * 2];
                let e = caps_slice[i * 2 + 1];
                if s == u32::MAX {
                    v.push(None);
                } else {
                    v.push(Some((s as usize, e as usize)));
                }
            }
            Some(v)
        } else {
            None
        };
        Some(AsciiMatch {
            start: match_start,
            end,
            num_caps,
            inline_caps,
            extra_caps,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_ascii_nfa(
        &self,
        bytes: &[u8],
        start_pc: usize,
        start_pos: usize,
        required_end: Option<usize>,
        caps: &mut [u32],
        scratch: &mut ExecScratch,
        steps: &mut usize,
        backtracks: &mut usize,
        step_limit: usize,
        bt_limit: usize,
        enforced_limit: u64,
    ) -> Option<usize> {
        let len = bytes.len();
        let code = &self.ascii_code;
        let classes = &self.ascii_classes;
        let class_swar = &self.ascii_class_swar_excl;
        let literals = &self.ascii_literals;
        let templates = &self.ascii_templates;
        let swar_blocks = &self.ascii_swar_blocks;

        scratch.bt_stack.clear();
        scratch.cap_undo.clear();
        scratch.loop_undo.clear();
        scratch.loops.clear();
        if self.ascii_num_loops > 0 {
            scratch.loops.resize(
                self.ascii_num_loops,
                LoopState {
                    count: 0,
                    start_pos: usize::MAX,
                },
            );
        }

        // Lazy failed-state memoization against catastrophic backtracking (ReDoS).
        let can_memo = self.ascii_can_memo && required_end.is_none();
        let stride = len + 1;
        let memo_bits = code.len().saturating_mul(stride);
        let mut memo_active = false;

        let mut pc = start_pc;
        let mut pos = start_pos;

        #[inline(always)]
        fn write_cap(
            caps: &mut [u32],
            cap_undo: &mut Vec<(u16, u32)>,
            has_bt: bool,
            slot: usize,
            val: u32,
        ) {
            let old = caps[slot];
            if old != val {
                if has_bt {
                    cap_undo.push((slot as u16, old));
                }
                caps[slot] = val;
            }
        }

        #[inline(always)]
        fn write_loop(
            loops: &mut [LoopState],
            loop_undo: &mut Vec<(u16, LoopState)>,
            has_bt: bool,
            slot: usize,
            val: LoopState,
        ) {
            if has_bt {
                loop_undo.push((slot as u16, loops[slot]));
            }
            loops[slot] = val;
        }

        loop {
            *steps += 1;
            if *steps > step_limit {
                mark_regexp_step_limit_exceeded(enforced_limit);
                return None;
            }

            let failed = match code[pc] {
                AsciiInst::SwarTemplate {
                    blk_off,
                    blk_len,
                    byte_len,
                } => {
                    let end = pos + byte_len as usize;
                    if end <= len
                        && match_swar_template(
                            &bytes[pos..end],
                            &swar_blocks[blk_off as usize..blk_off as usize + blk_len as usize],
                        )
                    {
                        pos = end;
                        pc += 1;
                        false
                    } else {
                        true
                    }
                }
                AsciiInst::ByteThenClassPossessive { byte, cid, min } => {
                    if pos < len && bytes[pos] == byte {
                        let cstart = pos + 1;
                        let end = scan_class_possessive(
                            bytes,
                            cstart,
                            len,
                            classes[cid as usize],
                            class_swar[cid as usize],
                        );
                        if end - cstart >= min as usize {
                            pos = end;
                            pc += 1;
                            false
                        } else {
                            true
                        }
                    } else {
                        true
                    }
                }
                AsciiInst::RepeatSpaceThenLiteral {
                    min,
                    off,
                    len: llen,
                } => {
                    let start = pos;
                    while pos < len && is_ascii_ws(bytes[pos]) {
                        pos += 1;
                    }
                    let l = llen as usize;
                    if pos - start >= min as usize
                        && pos + l <= len
                        && &bytes[pos..pos + l] == &literals[off as usize..off as usize + l]
                    {
                        pos += l;
                        pc += 1;
                        false
                    } else {
                        true
                    }
                }
                AsciiInst::MatchAtEnd => {
                    if pos != len {
                        true
                    } else if let Some(req) = required_end {
                        if pos != req {
                            true
                        } else {
                            return Some(pos);
                        }
                    } else {
                        return Some(pos);
                    }
                }
                AsciiInst::CapSwarTemplate { .. }
                | AsciiInst::CapLiteralThenDigits { .. }
                | AsciiInst::CapByteThenClassPossessive { .. }
                | AsciiInst::OptCapByteThenClassPossessive { .. }
                | AsciiInst::CapLiteralAlt { .. }
                | AsciiInst::CapRepeatDigitExact { .. }
                | AsciiInst::CapRepeatDigitPossessive { .. }
                | AsciiInst::CapRepeatDigitDelimited { .. }
                | AsciiInst::CapDigitsThenLiteral { .. } => {
                    unreachable!("Cap* opcodes only emitted for deterministic programs")
                }
                AsciiInst::FixedTemplate { off, len: llen } => {
                    let l = llen as usize;
                    let end = pos + l;
                    if end <= len
                        && match_template(
                            &bytes[pos..end],
                            &templates[off as usize..off as usize + l],
                            classes,
                        )
                    {
                        pos = end;
                        pc += 1;
                        false
                    } else {
                        true
                    }
                }
                AsciiInst::LiteralThenDigits {
                    off,
                    len: llen,
                    min,
                } => {
                    let l = llen as usize;
                    let dstart = pos + l;
                    if dstart <= len
                        && &bytes[pos..dstart] == &literals[off as usize..off as usize + l]
                    {
                        let mut end = dstart;
                        while end < len && bytes[end].is_ascii_digit() {
                            end += 1;
                        }
                        if end - dstart >= min as usize {
                            pos = end;
                            pc += 1;
                            false
                        } else {
                            true
                        }
                    } else {
                        true
                    }
                }
                AsciiInst::RepeatDigitUntilByte { min, byte } => {
                    let start = pos;
                    while pos < len && bytes[pos].is_ascii_digit() {
                        pos += 1;
                    }
                    if pos - start >= min as usize && pos < len && bytes[pos] == byte {
                        pos += 1;
                        pc += 1;
                        false
                    } else {
                        true
                    }
                }
                AsciiInst::RepeatSpaceUntilByte { min, byte } => {
                    let start = pos;
                    while pos < len && is_ascii_ws(bytes[pos]) {
                        pos += 1;
                    }
                    if pos - start >= min as usize && pos < len && bytes[pos] == byte {
                        pos += 1;
                        pc += 1;
                        false
                    } else {
                        true
                    }
                }
                AsciiInst::RepeatClassUntilByte { cid, min, byte } => {
                    let start = pos;
                    let set = classes[cid as usize];
                    while pos < len && set.contains(bytes[pos]) {
                        pos += 1;
                    }
                    if pos - start >= min as usize && pos < len && bytes[pos] == byte {
                        pos += 1;
                        pc += 1;
                        false
                    } else {
                        true
                    }
                }
                AsciiInst::Byte(b) => {
                    if pos < len && bytes[pos] == b {
                        pos += 1;
                        pc += 1;
                        false
                    } else {
                        true
                    }
                }
                AsciiInst::ByteIcase(lb) => {
                    if pos < len && (bytes[pos] | 0x20) == lb {
                        pos += 1;
                        pc += 1;
                        false
                    } else {
                        true
                    }
                }
                AsciiInst::Literal { off, len: llen } => {
                    let l = llen as usize;
                    let end = pos + l;
                    if end <= len && &bytes[pos..end] == &literals[off as usize..off as usize + l] {
                        pos = end;
                        pc += 1;
                        false
                    } else {
                        true
                    }
                }
                AsciiInst::LiteralIcase { off, len: llen } => {
                    let l = llen as usize;
                    let end = pos + l;
                    if end <= len
                        && eq_literal_icase(
                            &bytes[pos..end],
                            &literals[off as usize..off as usize + l],
                        )
                    {
                        pos = end;
                        pc += 1;
                        false
                    } else {
                        true
                    }
                }
                AsciiInst::AnyByte => {
                    if pos < len {
                        pos += 1;
                        pc += 1;
                        false
                    } else {
                        true
                    }
                }
                AsciiInst::DotNoNl => {
                    if pos < len && bytes[pos] != b'\n' && bytes[pos] != b'\r' {
                        pos += 1;
                        pc += 1;
                        false
                    } else {
                        true
                    }
                }
                AsciiInst::Class(cid) => {
                    if pos < len && classes[cid as usize].contains(bytes[pos]) {
                        pos += 1;
                        pc += 1;
                        false
                    } else {
                        true
                    }
                }
                AsciiInst::Digit => {
                    if pos < len && bytes[pos].is_ascii_digit() {
                        pos += 1;
                        pc += 1;
                        false
                    } else {
                        true
                    }
                }
                AsciiInst::Space => {
                    if pos < len && is_ascii_ws(bytes[pos]) {
                        pos += 1;
                        pc += 1;
                        false
                    } else {
                        true
                    }
                }
                AsciiInst::Word => {
                    if pos < len && is_word_byte(bytes[pos]) {
                        pos += 1;
                        pc += 1;
                        false
                    } else {
                        true
                    }
                }
                AsciiInst::RepeatDigitExact(count) => {
                    let end = pos + count as usize;
                    if end <= len && bytes[pos..end].iter().all(|b| b.is_ascii_digit()) {
                        pos = end;
                        pc += 1;
                        false
                    } else {
                        true
                    }
                }
                AsciiInst::RepeatClassExact { cid, count } => {
                    let end = pos + count as usize;
                    let set = classes[cid as usize];
                    if end <= len && bytes[pos..end].iter().all(|&b| set.contains(b)) {
                        pos = end;
                        pc += 1;
                        false
                    } else {
                        true
                    }
                }
                AsciiInst::RepeatDigitPossessive { min, max } => {
                    let start = pos;
                    let limit = if max == u32::MAX {
                        len
                    } else {
                        len.min(start.saturating_add(max as usize))
                    };
                    while pos < limit && bytes[pos].is_ascii_digit() {
                        pos += 1;
                    }
                    if enforced_limit != 0 {
                        *steps = steps.saturating_add((pos - start) >> 2);
                    }
                    if pos - start >= min as usize {
                        pc += 1;
                        false
                    } else {
                        true
                    }
                }
                AsciiInst::RepeatSpacePossessive { min, max } => {
                    let start = pos;
                    let limit = if max == u32::MAX {
                        len
                    } else {
                        len.min(start.saturating_add(max as usize))
                    };
                    while pos < limit && is_ascii_ws(bytes[pos]) {
                        pos += 1;
                    }
                    if enforced_limit != 0 {
                        *steps = steps.saturating_add((pos - start) >> 2);
                    }
                    if pos - start >= min as usize {
                        pc += 1;
                        false
                    } else {
                        true
                    }
                }
                AsciiInst::RepeatClassPossessive { cid, min, max } => {
                    let start = pos;
                    let limit = if max == u32::MAX {
                        len
                    } else {
                        len.min(start.saturating_add(max as usize))
                    };
                    let set = classes[cid as usize];
                    while pos < limit && set.contains(bytes[pos]) {
                        pos += 1;
                    }
                    if enforced_limit != 0 {
                        *steps = steps.saturating_add((pos - start) >> 2);
                    }
                    if pos - start >= min as usize {
                        pc += 1;
                        false
                    } else {
                        true
                    }
                }
                AsciiInst::RepeatClassGreedy { cid, min, max } => {
                    let start = pos;
                    let limit = if max == u32::MAX {
                        len
                    } else {
                        len.min(start.saturating_add(max as usize))
                    };
                    let set = classes[cid as usize];
                    let mut p = start;
                    while p < limit && set.contains(bytes[p]) {
                        p += 1;
                    }
                    if enforced_limit != 0 {
                        *steps = steps.saturating_add((p - start) >> 2);
                    }
                    let min_pos = start + min as usize;
                    if p < min_pos {
                        true
                    } else {
                        let next_pc = (pc + 1) as u32;
                        if p > min_pos {
                            scratch.bt_stack.push(BtEntry::RepeatGreedy {
                                next_pc,
                                next_pos: (p - 1) as u32,
                                min_pos: min_pos as u32,
                                cap_undo_len: scratch.cap_undo.len() as u32,
                                loop_undo_len: scratch.loop_undo.len() as u32,
                            });
                        }
                        pos = p;
                        pc += 1;
                        false
                    }
                }
                AsciiInst::RepeatClassLazy { cid, min, max } => {
                    let start = pos;
                    let min_end = start.saturating_add(min as usize);
                    let set = classes[cid as usize];
                    if min_end > len || !bytes[start..min_end].iter().all(|&b| set.contains(b)) {
                        true
                    } else {
                        let rem = if max == u32::MAX {
                            u32::MAX
                        } else {
                            max.saturating_sub(min)
                        };
                        let next_pc = (pc + 1) as u32;
                        if rem > 0 && min_end < len && set.contains(bytes[min_end]) {
                            scratch.bt_stack.push(BtEntry::RepeatLazy {
                                next_pc,
                                cid,
                                pos: min_end as u32,
                                rem,
                                cap_undo_len: scratch.cap_undo.len() as u32,
                                loop_undo_len: scratch.loop_undo.len() as u32,
                            });
                        }
                        pos = min_end;
                        pc += 1;
                        false
                    }
                }
                AsciiInst::LiteralAlt(alt_idx) => {
                    if pos >= len {
                        true
                    } else {
                        let alt = &self.ascii_literal_alts[alt_idx as usize];
                        let fb = bytes[pos];
                        if !alt.first_bytes.contains(fb) {
                            true
                        } else {
                            let mut hit_branch: Option<(usize, usize)> = None;
                            for (bi, &(off, llen)) in alt.branches.iter().enumerate() {
                                let l = llen as usize;
                                let o = off as usize;
                                let ok = if !alt.ic {
                                    literals[o] == fb
                                        && pos + l <= len
                                        && &bytes[pos..pos + l] == &literals[o..o + l]
                                } else {
                                    literals[o] == fb.to_ascii_lowercase()
                                        && pos + l <= len
                                        && eq_literal_icase(
                                            &bytes[pos..pos + l],
                                            &literals[o..o + l],
                                        )
                                };
                                if ok {
                                    hit_branch = Some((bi, l));
                                    break;
                                }
                            }
                            if let Some((bi, l)) = hit_branch {
                                if !alt.prefix_free && bi + 1 < alt.branches.len() {
                                    scratch.bt_stack.push(BtEntry::LiteralAlt {
                                        next_pc: (pc + 1) as u32,
                                        alt_idx,
                                        branch_idx: (bi + 1) as u16,
                                        pos: pos as u32,
                                        cap_undo_len: scratch.cap_undo.len() as u32,
                                        loop_undo_len: scratch.loop_undo.len() as u32,
                                    });
                                }
                                pos += l;
                                pc += 1;
                                false
                            } else {
                                true
                            }
                        }
                    }
                }
                AsciiInst::JumpUnlessByte { byte, skip_pc } => {
                    if pos < len && bytes[pos] == byte {
                        pc += 1;
                    } else {
                        pc = skip_pc as usize;
                    }
                    false
                }
                AsciiInst::JumpUnlessClass { cid, skip_pc } => {
                    if pos < len && classes[cid as usize].contains(bytes[pos]) {
                        pc += 1;
                    } else {
                        pc = skip_pc as usize;
                    }
                    false
                }
                AsciiInst::AnchorStart => {
                    if pos == 0 {
                        pc += 1;
                        false
                    } else {
                        true
                    }
                }
                AsciiInst::AnchorStartMl => {
                    if pos == 0 || bytes[pos - 1] == b'\n' || bytes[pos - 1] == b'\r' {
                        pc += 1;
                        false
                    } else {
                        true
                    }
                }
                AsciiInst::AnchorEnd => {
                    if pos == len {
                        pc += 1;
                        false
                    } else {
                        true
                    }
                }
                AsciiInst::AnchorEndMl => {
                    if pos == len || bytes[pos] == b'\n' || bytes[pos] == b'\r' {
                        pc += 1;
                        false
                    } else {
                        true
                    }
                }
                AsciiInst::WordBoundary(neg) => {
                    let prev_w = pos > 0 && is_word_byte(bytes[pos - 1]);
                    let next_w = pos < len && is_word_byte(bytes[pos]);
                    if (prev_w != next_w) != neg {
                        pc += 1;
                        false
                    } else {
                        true
                    }
                }
                AsciiInst::Fail => true,
                AsciiInst::SaveStart(g) => {
                    let has_bt = !scratch.bt_stack.is_empty();
                    let slot = (g as usize) * 2;
                    write_cap(caps, &mut scratch.cap_undo, has_bt, slot, pos as u32);
                    write_cap(caps, &mut scratch.cap_undo, has_bt, slot + 1, pos as u32);
                    pc += 1;
                    false
                }
                AsciiInst::SaveEnd(g) => {
                    let has_bt = !scratch.bt_stack.is_empty();
                    let slot = (g as usize) * 2;
                    if caps[slot] != u32::MAX {
                        write_cap(caps, &mut scratch.cap_undo, has_bt, slot + 1, pos as u32);
                    }
                    pc += 1;
                    false
                }
                AsciiInst::Backref { group, ic } => {
                    let slot = ((group - 1) as usize) * 2;
                    let cs = caps[slot];
                    if cs != u32::MAX {
                        let ce = caps[slot + 1] as usize;
                        let cs = cs as usize;
                        let blen = ce - cs;
                        if pos + blen <= len {
                            let ok = if !ic {
                                &bytes[pos..pos + blen] == &bytes[cs..ce]
                            } else {
                                bytes[pos..pos + blen].eq_ignore_ascii_case(&bytes[cs..ce])
                            };
                            if ok {
                                pos += blen;
                                pc += 1;
                                false
                            } else {
                                true
                            }
                        } else {
                            true
                        }
                    } else {
                        pc += 1;
                        false
                    }
                }
                AsciiInst::Split { first, second } => {
                    scratch.bt_stack.push(BtEntry::Jump {
                        pc: second,
                        pos: pos as u32,
                        cap_undo_len: scratch.cap_undo.len() as u32,
                        loop_undo_len: scratch.loop_undo.len() as u32,
                    });
                    pc = first as usize;
                    false
                }
                AsciiInst::Jump(target) => {
                    pc = target as usize;
                    false
                }
                AsciiInst::LoopInit(slot) => {
                    let has_bt = !scratch.bt_stack.is_empty();
                    write_loop(
                        &mut scratch.loops,
                        &mut scratch.loop_undo,
                        has_bt,
                        slot as usize,
                        LoopState {
                            count: 0,
                            start_pos: usize::MAX,
                        },
                    );
                    pc += 1;
                    false
                }
                AsciiInst::LoopHead {
                    slot,
                    min,
                    max,
                    greedy,
                    body_pc,
                    after_pc,
                } => {
                    let c = scratch.loops[slot as usize].count;
                    if c < min as usize {
                        pc = body_pc as usize;
                    } else if max != u32::MAX && c >= max as usize {
                        pc = after_pc as usize;
                    } else if greedy {
                        scratch.bt_stack.push(BtEntry::Jump {
                            pc: after_pc,
                            pos: pos as u32,
                            cap_undo_len: scratch.cap_undo.len() as u32,
                            loop_undo_len: scratch.loop_undo.len() as u32,
                        });
                        pc = body_pc as usize;
                    } else {
                        scratch.bt_stack.push(BtEntry::Jump {
                            pc: body_pc,
                            pos: pos as u32,
                            cap_undo_len: scratch.cap_undo.len() as u32,
                            loop_undo_len: scratch.loop_undo.len() as u32,
                        });
                        pc = after_pc as usize;
                    }
                    false
                }
                AsciiInst::LoopEnter {
                    slot,
                    min,
                    first_cap,
                    last_cap,
                } => {
                    let has_bt = !scratch.bt_stack.is_empty();
                    let cur = scratch.loops[slot as usize];
                    let next_state = LoopState {
                        count: cur.count + 1,
                        start_pos: if cur.count < min as usize {
                            usize::MAX
                        } else {
                            pos
                        },
                    };
                    write_loop(
                        &mut scratch.loops,
                        &mut scratch.loop_undo,
                        has_bt,
                        slot as usize,
                        next_state,
                    );
                    for g in first_cap..last_cap {
                        let gi = (g as usize) * 2;
                        write_cap(caps, &mut scratch.cap_undo, has_bt, gi, u32::MAX);
                        write_cap(caps, &mut scratch.cap_undo, has_bt, gi + 1, u32::MAX);
                    }
                    pc += 1;
                    false
                }
                AsciiInst::LoopTail { slot, head_pc } => {
                    let sp = scratch.loops[slot as usize].start_pos;
                    if sp != usize::MAX && pos == sp {
                        true
                    } else {
                        pc = head_pc as usize;
                        false
                    }
                }
                AsciiInst::Lookahead {
                    positive,
                    sub_pc,
                    after_pc,
                } => {
                    let mut sub_caps = caps.to_vec();
                    let mut sub_scratch = ExecScratch::new();
                    let sub = self.run_ascii_nfa(
                        bytes,
                        sub_pc as usize,
                        pos,
                        None,
                        &mut sub_caps,
                        &mut sub_scratch,
                        steps,
                        backtracks,
                        step_limit,
                        bt_limit,
                        enforced_limit,
                    );
                    if *steps > step_limit || *backtracks > bt_limit {
                        mark_regexp_step_limit_exceeded(enforced_limit);
                        return None;
                    }
                    match (positive, sub) {
                        (true, Some(_)) => {
                            let has_bt = !scratch.bt_stack.is_empty();
                            for i in 0..caps.len() {
                                write_cap(caps, &mut scratch.cap_undo, has_bt, i, sub_caps[i]);
                            }
                            pc = after_pc as usize;
                            false
                        }
                        (false, None) => {
                            pc = after_pc as usize;
                            false
                        }
                        _ => true,
                    }
                }
                AsciiInst::Lookbehind {
                    positive,
                    sub_pc,
                    after_pc,
                } => {
                    let mut matched_caps: Option<Vec<u32>> = None;
                    let mut sub_scratch = ExecScratch::new();
                    for s_pos in 0..=pos {
                        if *steps >= step_limit || *backtracks >= bt_limit {
                            mark_regexp_step_limit_exceeded(enforced_limit);
                            return None;
                        }
                        let mut sub_caps = caps.to_vec();
                        if self
                            .run_ascii_nfa(
                                bytes,
                                sub_pc as usize,
                                s_pos,
                                Some(pos),
                                &mut sub_caps,
                                &mut sub_scratch,
                                steps,
                                backtracks,
                                step_limit,
                                bt_limit,
                                enforced_limit,
                            )
                            .is_some()
                        {
                            matched_caps = Some(sub_caps);
                            break;
                        }
                        if *steps > step_limit || *backtracks > bt_limit {
                            mark_regexp_step_limit_exceeded(enforced_limit);
                            return None;
                        }
                    }
                    match (positive, matched_caps) {
                        (true, Some(sub_caps)) => {
                            let has_bt = !scratch.bt_stack.is_empty();
                            for i in 0..caps.len() {
                                write_cap(caps, &mut scratch.cap_undo, has_bt, i, sub_caps[i]);
                            }
                            pc = after_pc as usize;
                            false
                        }
                        (false, None) => {
                            pc = after_pc as usize;
                            false
                        }
                        _ => true,
                    }
                }
                AsciiInst::Match => {
                    if let Some(req) = required_end {
                        if pos != req {
                            true
                        } else {
                            return Some(pos);
                        }
                    } else {
                        return Some(pos);
                    }
                }
            };

            if failed {
                // Activate failed-state memoization lazily if heavy backtracking starts
                if !memo_active && can_memo && *backtracks >= 64 && memo_bits <= 1_000_000 {
                    let words = (memo_bits + 63) >> 6;
                    scratch.failed_memo.clear();
                    scratch.failed_memo.resize(words, 0);
                    memo_active = true;
                }

                // Pop backtrack stack until we find a non-memoized state
                let mut resumed = false;
                while let Some(entry) = scratch.bt_stack.pop() {
                    *backtracks += 1;
                    if *backtracks > bt_limit {
                        mark_regexp_step_limit_exceeded(enforced_limit);
                        return None;
                    }
                    match entry {
                        BtEntry::Jump {
                            pc: bpc,
                            pos: bpos,
                            cap_undo_len,
                            loop_undo_len,
                        } => {
                            let bpc_u = bpc as usize;
                            let bpos_u = bpos as usize;
                            while scratch.cap_undo.len() > cap_undo_len as usize {
                                let (slot, old) = scratch.cap_undo.pop().unwrap();
                                caps[slot as usize] = old;
                            }
                            while scratch.loop_undo.len() > loop_undo_len as usize {
                                let (slot, old) = scratch.loop_undo.pop().unwrap();
                                scratch.loops[slot as usize] = old;
                            }
                            if memo_active {
                                let bit = bpc_u * stride + bpos_u;
                                let w = &mut scratch.failed_memo[bit >> 6];
                                let m = 1u64 << (bit & 63);
                                if (*w & m) != 0 {
                                    continue;
                                }
                                *w |= m;
                            }
                            pc = bpc_u;
                            pos = bpos_u;
                            resumed = true;
                            break;
                        }
                        BtEntry::RepeatGreedy {
                            next_pc,
                            next_pos,
                            min_pos,
                            cap_undo_len,
                            loop_undo_len,
                        } => {
                            while scratch.cap_undo.len() > cap_undo_len as usize {
                                let (slot, old) = scratch.cap_undo.pop().unwrap();
                                caps[slot as usize] = old;
                            }
                            while scratch.loop_undo.len() > loop_undo_len as usize {
                                let (slot, old) = scratch.loop_undo.pop().unwrap();
                                scratch.loops[slot as usize] = old;
                            }
                            let mut try_pos = next_pos;
                            let next_pc_u = next_pc as usize;
                            if memo_active {
                                let mut found_pos = None;
                                loop {
                                    let bit = next_pc_u * stride + try_pos as usize;
                                    let w = &mut scratch.failed_memo[bit >> 6];
                                    let m = 1u64 << (bit & 63);
                                    if (*w & m) == 0 {
                                        *w |= m;
                                        found_pos = Some(try_pos);
                                        break;
                                    }
                                    if try_pos <= min_pos {
                                        break;
                                    }
                                    try_pos -= 1;
                                }
                                let Some(fp) = found_pos else {
                                    continue;
                                };
                                try_pos = fp;
                            }
                            if try_pos > min_pos {
                                scratch.bt_stack.push(BtEntry::RepeatGreedy {
                                    next_pc,
                                    next_pos: try_pos - 1,
                                    min_pos,
                                    cap_undo_len,
                                    loop_undo_len,
                                });
                            }
                            pc = next_pc_u;
                            pos = try_pos as usize;
                            resumed = true;
                            break;
                        }
                        BtEntry::RepeatLazy {
                            next_pc,
                            cid,
                            pos: cur_pos,
                            rem,
                            cap_undo_len,
                            loop_undo_len,
                        } => {
                            while scratch.cap_undo.len() > cap_undo_len as usize {
                                let (slot, old) = scratch.cap_undo.pop().unwrap();
                                caps[slot as usize] = old;
                            }
                            while scratch.loop_undo.len() > loop_undo_len as usize {
                                let (slot, old) = scratch.loop_undo.pop().unwrap();
                                scratch.loops[slot as usize] = old;
                            }
                            let new_pos = cur_pos as usize + 1;
                            let next_rem = if rem == u32::MAX { u32::MAX } else { rem - 1 };
                            if next_rem > 0
                                && new_pos < len
                                && classes[cid as usize].contains(bytes[new_pos])
                            {
                                scratch.bt_stack.push(BtEntry::RepeatLazy {
                                    next_pc,
                                    cid,
                                    pos: new_pos as u32,
                                    rem: next_rem,
                                    cap_undo_len,
                                    loop_undo_len,
                                });
                            }
                            let next_pc_u = next_pc as usize;
                            if memo_active {
                                let bit = next_pc_u * stride + new_pos;
                                let w = &mut scratch.failed_memo[bit >> 6];
                                let m = 1u64 << (bit & 63);
                                if (*w & m) != 0 {
                                    continue;
                                }
                                *w |= m;
                            }
                            pc = next_pc_u;
                            pos = new_pos;
                            resumed = true;
                            break;
                        }
                        BtEntry::LiteralAlt {
                            next_pc,
                            alt_idx,
                            branch_idx,
                            pos: bpos,
                            cap_undo_len,
                            loop_undo_len,
                        } => {
                            while scratch.cap_undo.len() > cap_undo_len as usize {
                                let (slot, old) = scratch.cap_undo.pop().unwrap();
                                caps[slot as usize] = old;
                            }
                            while scratch.loop_undo.len() > loop_undo_len as usize {
                                let (slot, old) = scratch.loop_undo.pop().unwrap();
                                scratch.loops[slot as usize] = old;
                            }
                            let alt = &self.ascii_literal_alts[alt_idx as usize];
                            let bpos_u = bpos as usize;
                            let fb = bytes[bpos_u];
                            let mut hit_branch = None;
                            for bi in (branch_idx as usize)..alt.branches.len() {
                                let (off, llen) = alt.branches[bi];
                                let l = llen as usize;
                                let o = off as usize;
                                let ok = if !alt.ic {
                                    literals[o] == fb
                                        && bpos_u + l <= len
                                        && &bytes[bpos_u..bpos_u + l] == &literals[o..o + l]
                                } else {
                                    literals[o] == fb.to_ascii_lowercase()
                                        && bpos_u + l <= len
                                        && eq_literal_icase(
                                            &bytes[bpos_u..bpos_u + l],
                                            &literals[o..o + l],
                                        )
                                };
                                if ok {
                                    hit_branch = Some((bi, l));
                                    break;
                                }
                            }
                            if let Some((bi, l)) = hit_branch {
                                if bi + 1 < alt.branches.len() {
                                    scratch.bt_stack.push(BtEntry::LiteralAlt {
                                        next_pc,
                                        alt_idx,
                                        branch_idx: (bi + 1) as u16,
                                        pos: bpos,
                                        cap_undo_len,
                                        loop_undo_len,
                                    });
                                }
                                pc = next_pc as usize;
                                pos = bpos_u + l;
                                resumed = true;
                                break;
                            }
                        }
                    }
                }
                if !resumed {
                    return None;
                }
            }
        }
    }

    // ========================================================================
    // Full Unicode Execution Path (Backwards-Compatible `find_from`)
    // ========================================================================

    pub fn find_from(
        &self,
        input: &InputText<'_>,
        start_pos: usize,
        sticky: bool,
    ) -> Option<RxMatch> {
        // If input is ASCII, delegate directly to our ultra-fast ASCII engine!
        if input.src.is_ascii() {
            let m = self.find_ascii(input.src.as_bytes(), start_pos, sticky)?;
            let mut captures = Vec::with_capacity(m.num_caps);
            for i in 0..m.num_caps {
                captures.push(m.get_capture(i));
            }
            return Some(RxMatch {
                start: m.start,
                end: m.end,
                captures,
            });
        }

        match self.fast_path {
            FastPath::AnchoredPlusBuiltin(item) => {
                if start_pos != 0 || input.chars.is_empty() {
                    return None;
                }
                let ic = self.flags.ignore_case;
                if input.chars.iter().all(|&c| match_class_item(item, c, ic)) {
                    return Some(RxMatch {
                        start: 0,
                        end: input.chars.len(),
                        captures: Vec::new(),
                    });
                }
                return None;
            }
            FastPath::AnchoredPlusClass(cid) => {
                if start_pos != 0 || input.chars.is_empty() {
                    return None;
                }
                let ic = self.flags.ignore_case;
                let cls = &self.classes[cid];
                if input.chars.iter().all(|&c| cls.matches(c, ic)) {
                    return Some(RxMatch {
                        start: 0,
                        end: input.chars.len(),
                        captures: Vec::new(),
                    });
                }
                return None;
            }
            FastPath::None => {}
        }

        let (step_limit, bt_limit, enforced_limit) = effective_regexp_limits();
        let mut steps = 0usize;
        let mut backtracks = 0usize;
        if sticky {
            return self.exec_at_with_steps(
                input,
                start_pos,
                &mut steps,
                &mut backtracks,
                step_limit,
                bt_limit,
                enforced_limit,
            );
        }
        if self.anchored_start_unicode {
            if start_pos != 0 {
                return None;
            }
            return self.exec_at_with_steps(
                input,
                0,
                &mut steps,
                &mut backtracks,
                step_limit,
                bt_limit,
                enforced_limit,
            );
        }
        let len = input.chars.len();
        for pos in start_pos..=len {
            if steps >= step_limit || backtracks >= bt_limit {
                mark_regexp_step_limit_exceeded(enforced_limit);
                return None;
            }
            if let Some(m) = self.exec_at_with_steps(
                input,
                pos,
                &mut steps,
                &mut backtracks,
                step_limit,
                bt_limit,
                enforced_limit,
            ) {
                return Some(m);
            }
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_at_with_steps(
        &self,
        input: &InputText<'_>,
        start_pos: usize,
        steps: &mut usize,
        backtracks: &mut usize,
        step_limit: usize,
        bt_limit: usize,
        enforced_limit: u64,
    ) -> Option<RxMatch> {
        let init_caps = vec![None; self.num_captures];
        let init_flags = (
            self.flags.ignore_case,
            self.flags.multiline,
            self.flags.dot_all,
        );
        let (end_pos, caps) = self.run_vm(
            input,
            0,
            start_pos,
            None,
            init_caps,
            init_flags,
            steps,
            backtracks,
            step_limit,
            bt_limit,
            enforced_limit,
        )?;
        Some(RxMatch {
            start: start_pos,
            end: end_pos,
            captures: caps,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_vm(
        &self,
        input: &InputText<'_>,
        start_pc: usize,
        start_pos: usize,
        required_end: Option<usize>,
        mut caps: Vec<Option<(usize, usize)>>,
        init_flags: (bool, bool, bool),
        steps: &mut usize,
        backtracks: &mut usize,
        step_limit: usize,
        bt_limit: usize,
        enforced_limit: u64,
    ) -> Option<(usize, Vec<Option<(usize, usize)>>)> {
        struct Frame {
            pc: usize,
            pos: usize,
            caps: Vec<Option<(usize, usize)>>,
            loops: Vec<LoopState>,
            ic: bool,
            ml: bool,
            dot_all: bool,
        }

        let chars = &input.chars;
        let len = chars.len();
        let mut ic = init_flags.0;
        let mut ml = init_flags.1;
        let mut dot_all = init_flags.2;

        let mut pc = start_pc;
        let mut pos = start_pos;
        let mut loops = vec![
            LoopState {
                count: 0,
                start_pos: usize::MAX,
            };
            self.num_loops
        ];
        let mut stack: Vec<Frame> = Vec::new();

        loop {
            *steps += 1;
            if *steps > step_limit {
                mark_regexp_step_limit_exceeded(enforced_limit);
                return None;
            }

            let failed = match &self.code[pc] {
                RxInst::Char(c) => {
                    if pos < len && chars_eq(chars[pos], *c, ic) {
                        pos += 1;
                        pc += 1;
                        false
                    } else {
                        true
                    }
                }
                RxInst::Dot => {
                    if pos < len && (dot_all || !is_line_terminator(chars[pos])) {
                        pos += 1;
                        pc += 1;
                        false
                    } else {
                        true
                    }
                }
                RxInst::Class(cid) => {
                    if pos < len && self.classes[*cid].matches(chars[pos], ic) {
                        pos += 1;
                        pc += 1;
                        false
                    } else {
                        true
                    }
                }
                RxInst::BuiltinClass(item) => {
                    if pos < len && match_class_item(*item, chars[pos], ic) {
                        pos += 1;
                        pc += 1;
                        false
                    } else {
                        true
                    }
                }
                RxInst::AnchorStart => {
                    if pos == 0 || (ml && pos > 0 && is_line_terminator(chars[pos - 1])) {
                        pc += 1;
                        false
                    } else {
                        true
                    }
                }
                RxInst::AnchorEnd => {
                    if pos == len || (ml && pos < len && is_line_terminator(chars[pos])) {
                        pc += 1;
                        false
                    } else {
                        true
                    }
                }
                RxInst::WordBoundary(negated) => {
                    let prev_w = pos > 0 && is_word_char(chars[pos - 1]);
                    let next_w = pos < len && is_word_char(chars[pos]);
                    let is_b = prev_w != next_w;
                    if is_b != *negated {
                        pc += 1;
                        false
                    } else {
                        true
                    }
                }
                RxInst::Backref(group_1based) => {
                    if let Some((cs, ce)) = caps[*group_1based - 1] {
                        let blen = ce - cs;
                        if pos + blen <= len {
                            let mut ok = true;
                            for i in 0..blen {
                                if !chars_eq(chars[pos + i], chars[cs + i], ic) {
                                    ok = false;
                                    break;
                                }
                            }
                            if ok {
                                pos += blen;
                                pc += 1;
                                false
                            } else {
                                true
                            }
                        } else {
                            true
                        }
                    } else {
                        pc += 1;
                        false
                    }
                }
                RxInst::SaveStart(g) => {
                    caps[*g] = Some((pos, pos));
                    pc += 1;
                    false
                }
                RxInst::SaveEnd(g) => {
                    if let Some((s, _)) = caps[*g] {
                        caps[*g] = Some((s, pos));
                    }
                    pc += 1;
                    false
                }
                RxInst::Split(first, second) => {
                    stack.push(Frame {
                        pc: *second,
                        pos,
                        caps: caps.clone(),
                        loops: loops.clone(),
                        ic,
                        ml,
                        dot_all,
                    });
                    pc = *first;
                    false
                }
                RxInst::Jump(target) => {
                    pc = *target;
                    false
                }
                RxInst::LoopInit(slot) => {
                    loops[*slot] = LoopState {
                        count: 0,
                        start_pos: usize::MAX,
                    };
                    pc += 1;
                    false
                }
                RxInst::LoopHead {
                    slot,
                    min,
                    max,
                    greedy,
                    body_pc,
                    after_pc,
                } => {
                    let c = loops[*slot].count;
                    if c < *min {
                        pc = *body_pc;
                    } else if max.is_some_and(|m| c >= m) {
                        pc = *after_pc;
                    } else if *greedy {
                        stack.push(Frame {
                            pc: *after_pc,
                            pos,
                            caps: caps.clone(),
                            loops: loops.clone(),
                            ic,
                            ml,
                            dot_all,
                        });
                        pc = *body_pc;
                    } else {
                        stack.push(Frame {
                            pc: *body_pc,
                            pos,
                            caps: caps.clone(),
                            loops: loops.clone(),
                            ic,
                            ml,
                            dot_all,
                        });
                        pc = *after_pc;
                    }
                    false
                }
                RxInst::LoopEnter {
                    slot,
                    min,
                    first_cap,
                    last_cap,
                } => {
                    let c = loops[*slot].count;
                    loops[*slot].count = c + 1;
                    loops[*slot].start_pos = if c < *min { usize::MAX } else { pos };
                    for slot_cap in &mut caps[*first_cap..*last_cap] {
                        *slot_cap = None;
                    }
                    pc += 1;
                    false
                }
                RxInst::LoopTail { slot, head_pc } => {
                    if loops[*slot].start_pos != usize::MAX && pos == loops[*slot].start_pos {
                        true
                    } else {
                        pc = *head_pc;
                        false
                    }
                }
                RxInst::Lookahead {
                    positive,
                    sub_pc,
                    after_pc,
                } => {
                    let sub = self.run_vm(
                        input,
                        *sub_pc,
                        pos,
                        None,
                        caps.clone(),
                        (ic, ml, dot_all),
                        steps,
                        backtracks,
                        step_limit,
                        bt_limit,
                        enforced_limit,
                    );
                    if *steps > step_limit || *backtracks > bt_limit {
                        mark_regexp_step_limit_exceeded(enforced_limit);
                        return None;
                    }
                    match (*positive, sub) {
                        (true, Some((_, new_caps))) => {
                            caps = new_caps;
                            pc = *after_pc;
                            false
                        }
                        (false, None) => {
                            pc = *after_pc;
                            false
                        }
                        _ => true,
                    }
                }
                RxInst::Lookbehind {
                    positive,
                    sub_pc,
                    after_pc,
                } => {
                    let mut matched_caps = None;
                    for s_pos in 0..=pos {
                        if *steps >= step_limit || *backtracks >= bt_limit {
                            mark_regexp_step_limit_exceeded(enforced_limit);
                            return None;
                        }
                        if let Some((_, new_caps)) = self.run_vm(
                            input,
                            *sub_pc,
                            s_pos,
                            Some(pos),
                            caps.clone(),
                            (ic, ml, dot_all),
                            steps,
                            backtracks,
                            step_limit,
                            bt_limit,
                            enforced_limit,
                        ) {
                            matched_caps = Some(new_caps);
                            break;
                        }
                        if *steps > step_limit || *backtracks > bt_limit {
                            mark_regexp_step_limit_exceeded(enforced_limit);
                            return None;
                        }
                    }
                    match (*positive, matched_caps) {
                        (true, Some(new_caps)) => {
                            caps = new_caps;
                            pc = *after_pc;
                            false
                        }
                        (false, None) => {
                            pc = *after_pc;
                            false
                        }
                        _ => true,
                    }
                }
                RxInst::SetFlags {
                    ic: nic,
                    ml: nml,
                    dot_all: nda,
                } => {
                    ic = *nic;
                    ml = *nml;
                    dot_all = *nda;
                    pc += 1;
                    false
                }
                RxInst::Match => {
                    if let Some(req) = required_end {
                        if pos != req {
                            true
                        } else {
                            return Some((pos, caps));
                        }
                    } else {
                        return Some((pos, caps));
                    }
                }
            };

            if failed {
                if let Some(frame) = stack.pop() {
                    *backtracks += 1;
                    if *backtracks > bt_limit {
                        mark_regexp_step_limit_exceeded(enforced_limit);
                        return None;
                    }
                    pc = frame.pc;
                    pos = frame.pos;
                    caps = frame.caps;
                    loops = frame.loops;
                    ic = frame.ic;
                    ml = frame.ml;
                    dot_all = frame.dot_all;
                } else {
                    return None;
                }
            }
        }
    }
}

// ============================================================================
// Replacement Expansion (Zero-Alloc Fast Paths + Full `$` Substitution)
// ============================================================================

/// Fast ASCII substitution expansion directly into an existing output `String` (zero intermediate
/// `String` or `InputText` allocations!).
pub fn push_expanded_ascii(
    out: &mut String,
    repl: &str,
    src: &str,
    m: &AsciiMatch,
    group_names: &[Option<String>],
) {
    if !repl.as_bytes().contains(&b'$') {
        out.push_str(repl);
        return;
    }
    let matched = &src[m.start..m.end];
    let before = &src[..m.start];
    let after = &src[m.end..];
    let has_named = group_names.iter().any(|n| n.is_some());
    let num_caps = m.num_caps;
    let bytes = repl.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'$' && i + 1 < bytes.len() {
            match bytes[i + 1] {
                b'$' => {
                    out.push('$');
                    i += 2;
                    continue;
                }
                b'&' => {
                    out.push_str(matched);
                    i += 2;
                    continue;
                }
                b'`' => {
                    out.push_str(before);
                    i += 2;
                    continue;
                }
                b'\'' => {
                    out.push_str(after);
                    i += 2;
                    continue;
                }
                b'0'..=b'9' if num_caps > 0 => {
                    let d1 = (bytes[i + 1] - b'0') as usize;
                    if i + 2 < bytes.len() && bytes[i + 2].is_ascii_digit() {
                        let d2 = (bytes[i + 2] - b'0') as usize;
                        let nn = d1 * 10 + d2;
                        if nn >= 1 && nn <= num_caps {
                            if let Some((cs, ce)) = m.get_capture(nn - 1) {
                                out.push_str(&src[cs..ce]);
                            }
                            i += 3;
                            continue;
                        }
                    }
                    if d1 >= 1 && d1 <= num_caps {
                        if let Some((cs, ce)) = m.get_capture(d1 - 1) {
                            out.push_str(&src[cs..ce]);
                        }
                        i += 2;
                        continue;
                    }
                }
                b'<' if has_named => {
                    if let Some(close_rel) = repl[i + 2..].find('>') {
                        let name = &repl[i + 2..i + 2 + close_rel];
                        if let Some(idx) =
                            group_names.iter().position(|n| n.as_deref() == Some(name))
                        {
                            if let Some((cs, ce)) = m.get_capture(idx) {
                                out.push_str(&src[cs..ce]);
                            }
                        }
                        i = i + 2 + close_rel + 1;
                        continue;
                    }
                }
                _ => {}
            }
        }
        let ch = repl[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
}

pub fn expand_substitution(
    repl: &str,
    input: &InputText<'_>,
    m_start: usize,
    m_end: usize,
    captures: &[Option<(usize, usize)>],
    group_names: &[Option<String>],
) -> String {
    if !repl.contains('$') {
        return repl.to_owned();
    }
    let matched = input.slice(m_start, m_end);
    let before = input.slice(0, m_start);
    let after = input.slice(m_end, input.chars.len());
    let has_named = group_names.iter().any(|n| n.is_some());
    let bytes = repl.as_bytes();
    let mut out = String::with_capacity(repl.len() + matched.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'$' && i + 1 < bytes.len() {
            match bytes[i + 1] {
                b'$' => {
                    out.push('$');
                    i += 2;
                    continue;
                }
                b'&' => {
                    out.push_str(matched);
                    i += 2;
                    continue;
                }
                b'`' => {
                    out.push_str(before);
                    i += 2;
                    continue;
                }
                b'\'' => {
                    out.push_str(after);
                    i += 2;
                    continue;
                }
                b'0'..=b'9' if !captures.is_empty() => {
                    let d1 = (bytes[i + 1] - b'0') as usize;
                    if i + 2 < bytes.len() && bytes[i + 2].is_ascii_digit() {
                        let d2 = (bytes[i + 2] - b'0') as usize;
                        let nn = d1 * 10 + d2;
                        if nn >= 1 && nn <= captures.len() {
                            if let Some((cs, ce)) = captures[nn - 1] {
                                out.push_str(input.slice(cs, ce));
                            }
                            i += 3;
                            continue;
                        }
                    }
                    if d1 >= 1 && d1 <= captures.len() {
                        if let Some((cs, ce)) = captures[d1 - 1] {
                            out.push_str(input.slice(cs, ce));
                        }
                        i += 2;
                        continue;
                    }
                }
                b'<' if has_named => {
                    if let Some(close_rel) = repl[i + 2..].find('>') {
                        let name = &repl[i + 2..i + 2 + close_rel];
                        if let Some(idx) =
                            group_names.iter().position(|n| n.as_deref() == Some(name))
                        {
                            if let Some((cs, ce)) = captures[idx] {
                                out.push_str(input.slice(cs, ce));
                            }
                        }
                        i = i + 2 + close_rel + 1;
                        continue;
                    }
                }
                _ => {}
            }
        }
        let ch = repl[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_re_and_token_re_compile_deterministic_with_prefilters() {
        let line_re = CompiledRegex::compile(
            r#"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z)\s+(\d+\.\d+\.\d+\.\d+)\s+"(GET|POST|PUT|DELETE)\s+(\/[^\s?]+)(\?[^\s"]+)?\s+HTTP\/2"\s+(\d{3})\s+(\d+)ms\s+uid=(u_\d+)$"#,
            "",
        )
        .unwrap();
        assert!(
            line_re.ascii_deterministic,
            "LINE_RE should compile 100% deterministically with possessive promotion!"
        );
        assert!(
            line_re.ascii_code.len() <= 18,
            "LINE_RE should fuse to <= 18 superinstructions, got {}",
            line_re.ascii_code.len()
        );
        assert!(matches!(line_re.prefilter, Prefilter::AnchoredStart));

        let sample = r#"2026-12-14T12:00:01Z 10.0.0.0 "GET /api/v1/orders/checkout?tenant=0&token=tok_100000 HTTP/2" 200 1ms uid=u_0"#;
        let m = line_re.find_ascii(sample.as_bytes(), 0, false).unwrap();
        assert_eq!((m.start, m.end), (0, sample.len()));
        assert_eq!(m.num_caps, 8);
        assert_eq!(&sample[m.get_capture(0).unwrap().0..m.get_capture(0).unwrap().1], "2026-12-14T12:00:01Z");
        assert_eq!(&sample[m.get_capture(2).unwrap().0..m.get_capture(2).unwrap().1], "GET");
        assert_eq!(&sample[m.get_capture(3).unwrap().0..m.get_capture(3).unwrap().1], "/api/v1/orders/checkout");
        assert_eq!(&sample[m.get_capture(4).unwrap().0..m.get_capture(4).unwrap().1], "?tenant=0&token=tok_100000");
        assert_eq!(&sample[m.get_capture(5).unwrap().0..m.get_capture(5).unwrap().1], "200");
        assert_eq!(&sample[m.get_capture(6).unwrap().0..m.get_capture(6).unwrap().1], "1");
        assert_eq!(&sample[m.get_capture(7).unwrap().0..m.get_capture(7).unwrap().1], "u_0");

        let token_re = CompiledRegex::compile(r"token=tok_\d+", "g").unwrap();
        assert!(token_re.ascii_deterministic);
        assert!(matches!(
            token_re.prefilter,
            Prefilter::WholeLiteralThenDigits { .. }
        ));
        let (ts, te) = token_re.find_ascii_bounds(sample.as_bytes(), 0, false).unwrap();
        assert_eq!(&sample[ts..te], "token=tok_100000");
    }

    #[test]
    fn catastrophic_backtracking_memoizes_in_milliseconds() {
        let re = CompiledRegex::compile(r"(a+)+b", "").unwrap();
        let evil = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaac";
        assert!(re.find_ascii(evil.as_bytes(), 0, false).is_none());
    }

    #[test]
    fn js_whitespace_excludes_nel() {
        assert!(!is_js_whitespace('\u{0085}'));
        assert!(is_js_whitespace('\u{00A0}'));
        assert!(is_js_whitespace('\u{FEFF}'));
        assert!(is_js_whitespace(' '));
        assert!(is_js_whitespace('\t'));
    }

    #[test]
    fn wave3_dual_rare_byte_sse2_literal_boundaries() {
        let re_exact = CompiledRegex::compile(r"token=tok_\d+", "g").unwrap();
        let re_icase = CompiledRegex::compile(r"Token=Tok_\d+", "gi").unwrap();
        for prefix_len in 0..=48usize {
            // Fill prefix with false single-byte `=` hits to exercise dual-rare-byte rejection
            let prefix: String = (0..prefix_len)
                .map(|i| if i % 5 == 0 { '=' } else { 'a' })
                .collect();
            let hay = format!("{prefix}token=tok_98765_tail");
            assert_eq!(
                re_exact.find_ascii_bounds(hay.as_bytes(), 0, false),
                Some((prefix_len, prefix_len + 15)),
                "exact failed at prefix_len={prefix_len}"
            );
            assert_eq!(
                re_icase.find_ascii_bounds(hay.as_bytes(), 0, false),
                Some((prefix_len, prefix_len + 15)),
                "icase failed at prefix_len={prefix_len}"
            );
            let miss = format!("{prefix}token=nop_98765_tail");
            assert_eq!(re_exact.find_ascii_bounds(miss.as_bytes(), 0, false), None);
        }
    }
}

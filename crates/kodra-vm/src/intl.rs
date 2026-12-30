//! Pure-Rust ECMA-402 `Intl` implementation (`DateTimeFormat`, `NumberFormat`,
//! `Collator`, `PluralRules`, `RelativeTimeFormat`, `ListFormat`, `Locale`,
//! `getCanonicalLocales`, `supportedValuesOf`).
//!
//! Designed for ~2 ms cold startup: `install_intl` allocates only 17 heap objects
//! at VM boot and materializes all 7 prototypes lazily on first access. All internal
//! constructors, prototypes, and per-instance state are rooted via `vm.set_global`
//! / hidden `\x01intl:*` properties so GC collects unused formatters cleanly with
//! zero global leaks and zero edits to `vm.rs` / `gc.rs`.

use crate::builtins::{
    alloc_builtin_fn, def_accessor, def_fn_meta, def_fn_named_len, make_iter_result,
    set_prop_attrs, sym_key_atom, to_number_checked, to_primitive, to_string_checked, SYM_ITERATOR,
    SYM_TO_STRING_TAG,
};
use crate::heap::{Accessor, BoundFnData, NativeFnPtr, ObjKind, NO_EXTRA};
use crate::shape::INVALID_OBJ;
use crate::value::Value;
use crate::vm::Vm;
use crate::web_apis::{finalize_lazy_prototype, get_prop_str, is_valid_oid};
use kodra_ast::atoms;

// ============================================================================
// Hidden Global Root Keys (stored in `vm.global_slots` — GC-rooted, invisible)
// ============================================================================

const G_INTL_OBJ: &str = "\x01intl:obj";
const G_LOCALE_CTOR: &str = "\x01intl:loc_ctor";
const G_LOCALE_PROTO: &str = "\x01intl:loc_proto";
const G_NF_CTOR: &str = "\x01intl:nf_ctor";
const G_NF_PROTO: &str = "\x01intl:nf_proto";
const G_NF_FMT_RAW: &str = "\x01intl:nf_fmt_raw";
const G_DTF_CTOR: &str = "\x01intl:dtf_ctor";
const G_DTF_PROTO: &str = "\x01intl:dtf_proto";
const G_DTF_FMT_RAW: &str = "\x01intl:dtf_fmt_raw";
const G_COLL_CTOR: &str = "\x01intl:coll_ctor";
const G_COLL_PROTO: &str = "\x01intl:coll_proto";
const G_COLL_CMP_RAW: &str = "\x01intl:coll_cmp_raw";
const G_PR_CTOR: &str = "\x01intl:pr_ctor";
const G_PR_PROTO: &str = "\x01intl:pr_proto";
const G_RTF_CTOR: &str = "\x01intl:rtf_ctor";
const G_RTF_PROTO: &str = "\x01intl:rtf_proto";
const G_LF_CTOR: &str = "\x01intl:lf_ctor";
const G_LF_PROTO: &str = "\x01intl:lf_proto";
const G_SEG_CTOR: &str = "\x01intl:seg_ctor";
const G_SEG_PROTO: &str = "\x01intl:seg_proto";
const G_SEGMENTS_PROTO: &str = "\x01intl:segments_proto";
const G_SEGMENTS_ITER_PROTO: &str = "\x01intl:segments_iter_proto";
const G_LAZY_PROTO_GETTER: &str = "\x01intl:lazy_proto";

// Hidden instance brand & payload properties (invisible to JS enumeration)
const P_BRAND: &str = "\x01intl:brand";
const P_DATA: &str = "\x01intl:data";
const P_BOUND_FN: &str = "\x01intl:bound";
const P_SEG_INPUT: &str = "\x01intl:seg_input";
const P_SEG_IDX: &str = "\x01intl:seg_idx";

const BRAND_LOCALE: i32 = 1;
const BRAND_NF: i32 = 2;
const BRAND_DTF: i32 = 3;
const BRAND_COLL: i32 = 4;
const BRAND_PR: i32 = 5;
const BRAND_RTF: i32 = 6;
const BRAND_LF: i32 = 7;
const BRAND_SEG: i32 = 8;
const BRAND_SEGMENTS: i32 = 9;
const BRAND_SEGMENTS_ITER: i32 = 10;

// ============================================================================
// Module 1: BCP-47 / UTS 35 Locale Tag Parser, Validator & Canonicalizer
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedLocale {
    language: String,
    script: Option<String>,
    region: Option<String>,
    variants: Vec<String>,
    /// Unicode `-u-` attributes (sorted, deduplicated, lowercase).
    u_attributes: Vec<String>,
    /// Unicode `-u-` keywords `(key, value)` (sorted by key, lowercase; empty value means boolean true).
    u_keywords: Vec<(String, String)>,
    /// Other extensions `(singleton, subtags_joined)` (sorted by singleton, lowercase).
    other_extensions: Vec<(char, String)>,
    /// Private-use `-x-...` subtags (lowercase).
    private_use: Vec<String>,
}

impl ParsedLocale {
    fn base_name(&self) -> String {
        let mut out = self.language.clone();
        if let Some(ref s) = self.script {
            out.push('-');
            out.push_str(s);
        }
        if let Some(ref r) = self.region {
            out.push('-');
            out.push_str(r);
        }
        for v in &self.variants {
            out.push('-');
            out.push_str(v);
        }
        out
    }

    fn canonical_tag(&self) -> String {
        let mut out = self.base_name();
        // Collect all extensions sorted by singleton
        let mut exts: Vec<(char, String)> = self.other_extensions.clone();
        if !self.u_attributes.is_empty() || !self.u_keywords.is_empty() {
            let mut u = String::new();
            for attr in &self.u_attributes {
                if !u.is_empty() {
                    u.push('-');
                }
                u.push_str(attr);
            }
            for (k, v) in &self.u_keywords {
                if !u.is_empty() {
                    u.push('-');
                }
                u.push_str(k);
                if !v.is_empty() && v != "true" {
                    u.push('-');
                    u.push_str(v);
                }
            }
            exts.push(('u', u));
        }
        exts.sort_by_key(|(c, _)| *c);
        for (c, body) in exts {
            out.push('-');
            out.push(c);
            out.push('-');
            out.push_str(&body);
        }
        if !self.private_use.is_empty() {
            out.push_str("-x");
            for p in &self.private_use {
                out.push('-');
                out.push_str(p);
            }
        }
        out
    }

    fn get_u_keyword(&self, key: &str) -> Option<&str> {
        self.u_keywords
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    fn set_u_keyword(&mut self, key: &str, val: &str) {
        let val_norm = if val == "true" {
            String::new()
        } else {
            val.to_ascii_lowercase()
        };
        if let Some(slot) = self.u_keywords.iter_mut().find(|(k, _)| k == key) {
            slot.1 = val_norm;
        } else {
            self.u_keywords.push((key.to_owned(), val_norm));
            self.u_keywords.sort_by(|a, b| a.0.cmp(&b.0));
        }
    }

    fn maximize(&self) -> Self {
        let mut out = self.clone();
        if out.script.is_some() && out.region.is_some() {
            return out;
        }
        // Lookup likely subtags by (lang, script, region) -> (lang, script, region)
        let (ml, ms, mr) = likely_subtags(
            &out.language,
            out.script.as_deref(),
            out.region.as_deref(),
        );
        if out.language == "und" {
            out.language = ml.to_owned();
        }
        if out.script.is_none() {
            out.script = Some(ms.to_owned());
        }
        if out.region.is_none() {
            out.region = Some(mr.to_owned());
        }
        out
    }

    fn minimize(&self) -> Self {
        let max = self.maximize();
        // Try language only
        let mut cand = ParsedLocale {
            language: max.language.clone(),
            script: None,
            region: None,
            variants: self.variants.clone(),
            u_attributes: self.u_attributes.clone(),
            u_keywords: self.u_keywords.clone(),
            other_extensions: self.other_extensions.clone(),
            private_use: self.private_use.clone(),
        };
        let c1 = cand.maximize();
        if c1.language == max.language && c1.script == max.script && c1.region == max.region {
            return cand;
        }
        // Try language + region
        cand.region = max.region.clone();
        let c2 = cand.maximize();
        if c2.language == max.language && c2.script == max.script && c2.region == max.region {
            return cand;
        }
        // Try language + script
        cand.region = None;
        cand.script = max.script.clone();
        let c3 = cand.maximize();
        if c3.language == max.language && c3.script == max.script && c3.region == max.region {
            return cand;
        }
        // Keep all three
        cand.region = max.region;
        cand
    }
}

fn likely_subtags(
    lang: &str,
    script: Option<&str>,
    region: Option<&str>,
) -> (&'static str, &'static str, &'static str) {
    // Specific (lang, script) combinations first
    match (lang, script, region) {
        ("en", Some("Shaw"), None) => return ("en", "Shaw", "GB"),
        ("zh", Some("Hant"), None) => return ("zh", "Hant", "TW"),
        ("zh", Some("Hans"), None) => return ("zh", "Hans", "CN"),
        ("zh", None, Some("TW")) => return ("zh", "Hant", "TW"),
        ("zh", None, Some("HK")) => return ("zh", "Hant", "HK"),
        ("zh", None, Some("MO")) => return ("zh", "Hant", "MO"),
        ("sr", Some("Latn"), None) => return ("sr", "Latn", "RS"),
        ("uz", Some("Cyrl"), None) => return ("uz", "Cyrl", "UZ"),
        ("pa", Some("Arab"), None) => return ("pa", "Arab", "PK"),
        ("az", Some("Cyrl"), None) => return ("az", "Cyrl", "AZ"),
        ("bs", Some("Cyrl"), None) => return ("bs", "Cyrl", "BA"),
        _ => {}
    }
    // Specific (lang, region) where script varies
    if let Some(r) = region {
        match (lang, r) {
            ("und", "BR") => return ("pt", "Latn", "BR"),
            ("und", "US") => return ("en", "Latn", "US"),
            ("und", "GB") => return ("en", "Latn", "GB"),
            ("und", "DE") => return ("de", "Latn", "DE"),
            ("und", "FR") => return ("fr", "Latn", "FR"),
            ("und", "ES") => return ("es", "Latn", "ES"),
            ("und", "IT") => return ("it", "Latn", "IT"),
            ("und", "JP") => return ("ja", "Jpan", "JP"),
            ("und", "CN") => return ("zh", "Hans", "CN"),
            ("und", "TW") => return ("zh", "Hant", "TW"),
            ("und", "KR") => return ("ko", "Kore", "KR"),
            ("und", "RU") => return ("ru", "Cyrl", "RU"),
            ("und", "PT") => return ("pt", "Latn", "PT"),
            ("und", "MX") => return ("es", "Latn", "MX"),
            ("und", "AR") => return ("es", "Latn", "AR"),
            _ => {}
        }
    }
    // Language defaults (CLDR likelySubtags)
    match lang {
        "en" | "und" => ("en", "Latn", "US"),
        "pt" => ("pt", "Latn", "BR"),
        "es" => ("es", "Latn", "ES"),
        "fr" => ("fr", "Latn", "FR"),
        "de" => ("de", "Latn", "DE"),
        "it" => ("it", "Latn", "IT"),
        "ja" => ("ja", "Jpan", "JP"),
        "zh" => ("zh", "Hans", "CN"),
        "ko" => ("ko", "Kore", "KR"),
        "ru" => ("ru", "Cyrl", "RU"),
        "nl" => ("nl", "Latn", "NL"),
        "pl" => ("pl", "Latn", "PL"),
        "tr" => ("tr", "Latn", "TR"),
        "sv" => ("sv", "Latn", "SE"),
        "da" => ("da", "Latn", "DK"),
        "nb" | "no" => ("nb", "Latn", "NO"),
        "nn" => ("nn", "Latn", "NO"),
        "fi" => ("fi", "Latn", "FI"),
        "cs" => ("cs", "Latn", "CZ"),
        "sk" => ("sk", "Latn", "SK"),
        "hu" => ("hu", "Latn", "HU"),
        "ro" => ("ro", "Latn", "RO"),
        "el" => ("el", "Grek", "GR"),
        "he" => ("he", "Hebr", "IL"),
        "ar" => ("ar", "Arab", "EG"),
        "fa" => ("fa", "Arab", "IR"),
        "hi" => ("hi", "Deva", "IN"),
        "bn" => ("bn", "Beng", "BD"),
        "th" => ("th", "Thai", "TH"),
        "vi" => ("vi", "Latn", "VN"),
        "id" => ("id", "Latn", "ID"),
        "ms" => ("ms", "Latn", "MY"),
        "uk" => ("uk", "Cyrl", "UA"),
        "bg" => ("bg", "Cyrl", "BG"),
        "sr" => ("sr", "Cyrl", "RS"),
        "hr" => ("hr", "Latn", "HR"),
        "sl" => ("sl", "Latn", "SI"),
        "ca" => ("ca", "Latn", "ES"),
        "eu" => ("eu", "Latn", "ES"),
        "gl" => ("gl", "Latn", "ES"),
        "af" => ("af", "Latn", "ZA"),
        "sw" => ("sw", "Latn", "TZ"),
        "fil" | "tl" => ("fil", "Latn", "PH"),
        "yue" => ("yue", "Hant", "HK"),
        _ => ("und", "Latn", "ZZ"),
    }
}

fn is_ascii_alpha(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphabetic())
}

fn is_ascii_alnum(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphanumeric())
}

fn is_ascii_digit(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

fn is_valid_language_subtag(s: &str) -> bool {
    let n = s.len();
    is_ascii_alpha(s) && ((2..=3).contains(&n) || (5..=8).contains(&n))
}

fn is_valid_script_subtag(s: &str) -> bool {
    s.len() == 4 && is_ascii_alpha(s)
}

fn is_valid_region_subtag(s: &str) -> bool {
    (s.len() == 2 && is_ascii_alpha(s)) || (s.len() == 3 && is_ascii_digit(s))
}

fn is_valid_variant_subtag(s: &str) -> bool {
    let b = s.as_bytes();
    if (5..=8).contains(&b.len()) && is_ascii_alnum(s) {
        return true;
    }
    b.len() == 4 && b[0].is_ascii_digit() && is_ascii_alnum(s)
}

fn is_valid_u_type_subtag(s: &str) -> bool {
    (3..=8).contains(&s.len()) && is_ascii_alnum(s)
}

fn is_valid_u_key(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() == 2 && b[0].is_ascii_alphanumeric() && b[1].is_ascii_alphabetic()
}

fn is_valid_u_value(s: &str) -> bool {
    !s.is_empty() && s.split('-').all(is_valid_u_type_subtag)
}

fn titlecase_script(s: &str) -> String {
    let mut out = String::with_capacity(4);
    for (i, b) in s.bytes().enumerate() {
        out.push(if i == 0 {
            b.to_ascii_uppercase() as char
        } else {
            b.to_ascii_lowercase() as char
        });
    }
    out
}

fn canonicalize_uts35_legacy_base(lang: &str, script: Option<&str>, region: Option<&str>, variants: &[String]) -> Option<(&'static str, Option<&'static str>, Option<&'static str>)> {
    if script.is_some() || region.is_some() || variants.len() != 1 {
        return None;
    }
    match (lang, variants[0].as_str()) {
        ("art", "lojban") => Some(("jbo", None, None)),
        ("cel", "gaulish") => Some(("xtg", None, None)),
        ("zh", "guoyu") => Some(("zh", None, None)),
        ("zh", "hakka") => Some(("hak", None, None)),
        ("zh", "xiang") => Some(("hsn", None, None)),
        _ => None,
    }
}

fn canonicalize_language_alias(lang: &str) -> (&'static str, Option<&'static str>, Option<&'static str>) {
    match lang {
        "iw" => ("he", None, None),
        "in" => ("id", None, None),
        "ji" => ("yi", None, None),
        "jw" => ("jv", None, None),
        "mo" => ("ro", None, None),
        "sh" | "hbs" => ("sr", Some("Latn"), None),
        "cmn" => ("zh", None, None),
        "scc" => ("sr", None, None),
        "scr" => ("hr", None, None),
        "mol" => ("ro", None, None),
        "tl" => ("fil", None, None),
        "cnr" => ("sr", None, Some("ME")),
        _ => ("", None, None),
    }
}

fn canonicalize_region_alias(reg: &str) -> Option<&'static str> {
    match reg {
        "BU" => Some("MM"),
        "DD" => Some("DE"),
        "FX" => Some("FR"),
        "SU" => Some("RU"),
        "TP" => Some("TL"),
        "YD" => Some("YE"),
        "ZR" => Some("CD"),
        "CT" => Some("KI"),
        "DY" => Some("BJ"),
        "FQ" => Some("AQ"),
        "HV" => Some("BF"),
        "JT" => Some("UM"),
        "MI" => Some("UM"),
        "NH" => Some("VU"),
        "NQ" => Some("AQ"),
        "PU" => Some("UM"),
        "PZ" => Some("PA"),
        "RH" => Some("ZW"),
        "VD" => Some("VN"),
        "WK" => Some("UM"),
        "UK" => Some("GB"),
        "076" => Some("BR"),
        "124" => Some("CA"),
        "156" => Some("CN"),
        "250" => Some("FR"),
        "276" => Some("DE"),
        "356" => Some("IN"),
        "380" => Some("IT"),
        "392" => Some("JP"),
        "410" => Some("KR"),
        "484" => Some("MX"),
        "554" => Some("NZ"),
        "620" => Some("PT"),
        "643" => Some("RU"),
        "724" => Some("ES"),
        "826" => Some("GB"),
        "840" => Some("US"),
        "891" => Some("RS"),
        _ => None,
    }
}

fn canonicalize_u_value(key: &str, val: &str) -> String {
    match (key, val) {
        ("kb" | "kc" | "kh" | "kk" | "kn", "yes") => "true".to_owned(),
        ("kb" | "kc" | "kh" | "kk" | "kn", "no") => "false".to_owned(),
        ("ca", "islamicc") => "islamic-civil".to_owned(),
        ("ca", "ethiopic-amete-alem") => "ethioaa".to_owned(),
        ("ca", "gregorian") => "gregory".to_owned(),
        ("co", "phonebook") => "phonebk".to_owned(),
        ("co", "traditional") => "trad".to_owned(),
        ("co", "dictionary") => "dict".to_owned(),
        ("ks", "primary") => "level1".to_owned(),
        ("ks", "secondary") => "level2".to_owned(),
        ("ks", "tertiary") => "level3".to_owned(),
        ("ks", "quaternary" | "quarternary") => "level4".to_owned(),
        ("ks", "identical") => "identic".to_owned(),
        ("ms", "imperial") => "uksystem".to_owned(),
        ("rg" | "sd", "no23") => "no50".to_owned(),
        ("rg" | "sd", "cn11") => "cn11".to_owned(),
        ("tz", "cnckg") => "cnsha".to_owned(),
        ("tz", "usnavajo") => "usden".to_owned(),
        _ => val.to_owned(),
    }
}

fn is_valid_t_key(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() == 2 && b[0].is_ascii_alphabetic() && b[1].is_ascii_digit()
}

fn parse_and_canonicalize_t_extension(body: &[&str]) -> Result<String, &'static str> {
    if body.is_empty() {
        return Err("Empty transformed extension");
    }
    let mut bi = 0;
    let mut out_parts: Vec<String> = Vec::new();
    // Optional tlang (starts with valid language subtag, NOT a tkey like `m0`/`s0`)
    if !is_valid_t_key(body[0]) {
        // Collect tlang subtags up to first tkey or end
        let start = bi;
        while bi < body.len() && !is_valid_t_key(body[bi]) {
            bi += 1;
        }
        let tlang_str = body[start..bi].join("-");
        let parsed = parse_bcp47_base_only(&tlang_str)?;
        out_parts.push(parsed.base_name().to_ascii_lowercase());
    }
    // Zero or more tfields: `tkey (3..8 alnum)+`
    let mut fields: Vec<(String, String)> = Vec::new();
    while bi < body.len() {
        if !is_valid_t_key(body[bi]) {
            return Err("Invalid transformed extension key");
        }
        let tk = body[bi].to_owned();
        bi += 1;
        if fields.iter().any(|(k, _)| k == &tk) {
            return Err("Duplicate transformed extension key");
        }
        let mut vals: Vec<&str> = Vec::new();
        while bi < body.len() && !is_valid_t_key(body[bi]) {
            if !is_valid_u_type_subtag(body[bi]) {
                return Err("Invalid transformed extension value");
            }
            vals.push(body[bi]);
            bi += 1;
        }
        if vals.is_empty() {
            return Err("Empty transformed extension value");
        }
        fields.push((tk, vals.join("-")));
    }
    fields.sort_by(|a, b| a.0.cmp(&b.0));
    for (k, v) in fields {
        out_parts.push(k);
        out_parts.push(v);
    }
    Ok(out_parts.join("-"))
}

fn parse_bcp47_base_only(lower: &str) -> Result<ParsedLocale, &'static str> {
    let parts: Vec<&str> = lower.split('-').collect();
    if parts.is_empty() {
        return Err("Invalid language tag");
    }
    let mut idx = 0;
    let raw_lang = parts[idx];
    if !is_valid_language_subtag(raw_lang) {
        return Err("Invalid language subtag");
    }
    idx += 1;
    let mut lang = raw_lang.to_owned();
    let mut script: Option<String> = None;
    if idx < parts.len() && is_valid_script_subtag(parts[idx]) {
        script = Some(titlecase_script(parts[idx]));
        idx += 1;
    }
    let mut region: Option<String> = None;
    if idx < parts.len() && is_valid_region_subtag(parts[idx]) {
        let r = parts[idx].to_ascii_uppercase();
        region = Some(canonicalize_region_alias(&r).unwrap_or(&r).to_owned());
        idx += 1;
    }
    let mut variants: Vec<String> = Vec::new();
    while idx < parts.len() && is_valid_variant_subtag(parts[idx]) {
        let v = parts[idx].to_owned();
        if variants.contains(&v) {
            return Err("Duplicate variant subtag");
        }
        variants.push(v);
        idx += 1;
    }
    if idx < parts.len() {
        return Err("Invalid subtag in language tag");
    }
    variants.sort();
    if let Some((ml, ms, mr)) =
        canonicalize_uts35_legacy_base(&lang, script.as_deref(), region.as_deref(), &variants)
    {
        lang = ml.to_owned();
        script = ms.map(str::to_owned);
        region = mr.map(str::to_owned);
        variants.clear();
    } else {
        let (alias_lang, alias_script, alias_region) = canonicalize_language_alias(&lang);
        if !alias_lang.is_empty() {
            lang = alias_lang.to_owned();
            if script.is_none() {
                script = alias_script.map(str::to_owned);
            }
            if region.is_none() {
                region = alias_region.map(str::to_owned);
            }
        }
    }
    Ok(ParsedLocale {
        language: lang,
        script,
        region,
        variants,
        u_attributes: Vec::new(),
        u_keywords: Vec::new(),
        other_extensions: Vec::new(),
        private_use: Vec::new(),
    })
}

/// Parse and canonicalize a UTS 35 Unicode locale identifier (ECMA-402 §6.2).
fn parse_bcp47(input: &str) -> Result<ParsedLocale, &'static str> {
    if input.is_empty() || !input.is_ascii() {
        return Err("Invalid language tag");
    }
    if input.starts_with('-') || input.ends_with('-') || input.contains("--") {
        return Err("Invalid language tag");
    }
    let lower = input.to_ascii_lowercase();
    let parts: Vec<&str> = lower.split('-').collect();
    if parts.is_empty() {
        return Err("Invalid language tag");
    }

    let mut idx = 0;
    // 1. Primary language subtag (2..=3 or 5..=8 alpha; extlangs & irregular grandfathered rejected per UTS 35)
    let raw_lang = parts[idx];
    if !is_valid_language_subtag(raw_lang) {
        return Err("Invalid language subtag");
    }
    idx += 1;
    let mut lang = raw_lang.to_owned();

    // 2. Optional script subtag (4 alpha)
    let mut script: Option<String> = None;
    if idx < parts.len() && is_valid_script_subtag(parts[idx]) {
        script = Some(titlecase_script(parts[idx]));
        idx += 1;
    }

    // 3. Optional region subtag (2 alpha or 3 digit)
    let mut region: Option<String> = None;
    if idx < parts.len() && is_valid_region_subtag(parts[idx]) {
        let r = parts[idx].to_ascii_uppercase();
        region = Some(canonicalize_region_alias(&r).unwrap_or(&r).to_owned());
        idx += 1;
    }

    // 4. Zero or more variant subtags (no duplicates)
    let mut variants: Vec<String> = Vec::new();
    while idx < parts.len() && is_valid_variant_subtag(parts[idx]) {
        let v = parts[idx].to_owned();
        if variants.contains(&v) {
            return Err("Duplicate variant subtag");
        }
        variants.push(v);
        idx += 1;
    }
    variants.sort();

    // Canonicalize UTS 35 legacy base tags (art-lojban, cel-gaulish, zh-guoyu, zh-hakka, zh-xiang) or language aliases
    if let Some((ml, ms, mr)) =
        canonicalize_uts35_legacy_base(&lang, script.as_deref(), region.as_deref(), &variants)
    {
        lang = ml.to_owned();
        script = ms.map(str::to_owned);
        region = mr.map(str::to_owned);
        variants.clear();
    } else {
        let (alias_lang, alias_script, alias_region) = canonicalize_language_alias(&lang);
        if !alias_lang.is_empty() {
            lang = alias_lang.to_owned();
            if script.is_none() {
                script = alias_script.map(str::to_owned);
            }
            if region.is_none() {
                region = alias_region.map(str::to_owned);
            }
        }
    }

    // 5. Extensions & Private Use
    let mut seen_singletons: Vec<char> = Vec::new();
    let mut u_attributes: Vec<String> = Vec::new();
    let mut u_keywords: Vec<(String, String)> = Vec::new();
    let mut other_extensions: Vec<(char, String)> = Vec::new();
    let mut private_use: Vec<String> = Vec::new();

    while idx < parts.len() {
        let seg = parts[idx];
        if seg.len() != 1 || !is_ascii_alnum(seg) {
            return Err("Invalid subtag in language tag");
        }
        let singleton = seg.as_bytes()[0] as char;
        idx += 1;

        if singleton == 'x' {
            if idx >= parts.len() {
                return Err("Empty private-use extension");
            }
            while idx < parts.len() {
                let p = parts[idx];
                if p.is_empty() || p.len() > 8 || !is_ascii_alnum(p) {
                    return Err("Invalid private-use subtag");
                }
                private_use.push(p.to_owned());
                idx += 1;
            }
            break;
        }

        if seen_singletons.contains(&singleton) {
            return Err("Duplicate extension singleton");
        }
        seen_singletons.push(singleton);

        // Gather all subtags until next singleton or end
        let start = idx;
        while idx < parts.len() && parts[idx].len() != 1 {
            idx += 1;
        }
        let body = &parts[start..idx];
        if body.is_empty() {
            return Err("Empty extension");
        }

        if singleton == 'u' {
            let mut bi = 0;
            // Attributes: 3..=8 alnum before first 2-char key
            while bi < body.len() && is_valid_u_type_subtag(body[bi]) {
                let attr = body[bi].to_owned();
                if !u_attributes.contains(&attr) {
                    u_attributes.push(attr);
                }
                bi += 1;
            }
            u_attributes.sort();
            // Keywords: 2-char key + zero or more 3..=8 type subtags
            while bi < body.len() {
                if !is_valid_u_key(body[bi]) {
                    return Err("Invalid unicode extension key");
                }
                let k = body[bi].to_owned();
                bi += 1;
                let mut vals: Vec<&str> = Vec::new();
                while bi < body.len() && is_valid_u_type_subtag(body[bi]) {
                    vals.push(body[bi]);
                    bi += 1;
                }
                if bi < body.len() && !is_valid_u_key(body[bi]) {
                    return Err("Invalid unicode extension subtag");
                }
                // Keep first occurrence of duplicate keys per UTS 35
                if !u_keywords.iter().any(|(ek, _)| ek == &k) {
                    let joined = vals.join("-");
                    let canon_val = canonicalize_u_value(&k, &joined);
                    let final_val = if canon_val == "true" {
                        String::new()
                    } else {
                        canon_val
                    };
                    u_keywords.push((k, final_val));
                }
            }
            u_keywords.sort_by(|a, b| a.0.cmp(&b.0));
        } else if singleton == 't' {
            let canon_t = parse_and_canonicalize_t_extension(body)?;
            other_extensions.push(('t', canon_t));
        } else {
            for &sub in body {
                if !(2..=8).contains(&sub.len()) || !is_ascii_alnum(sub) {
                    return Err("Invalid extension subtag");
                }
            }
            other_extensions.push((singleton, body.join("-")));
        }
    }
    other_extensions.sort_by_key(|(c, _)| *c);

    Ok(ParsedLocale {
        language: lang,
        script,
        region,
        variants,
        u_attributes,
        u_keywords,
        other_extensions,
        private_use,
    })
}

fn default_locale_tag() -> &'static str {
    "en-US"
}

// ============================================================================
// Module 2: Locale Registry & CLDR Data Tables
// ============================================================================

const SUPPORTED_LOCALES: &[&str] = &[
    "en", "en-US", "en-GB", "en-AU", "en-CA", "en-IN",
    "pt", "pt-BR", "pt-PT",
    "es", "es-ES", "es-419", "es-MX", "es-AR", "es-CO",
    "fr", "fr-FR", "fr-CA", "fr-CH", "fr-BE",
    "de", "de-DE", "de-AT", "de-CH",
    "it", "it-IT", "it-CH",
    "ja", "ja-JP",
    "zh", "zh-CN", "zh-TW", "zh-HK", "zh-Hans", "zh-Hans-CN", "zh-Hant", "zh-Hant-TW",
    "ko", "ko-KR",
    "ru", "ru-RU",
    "nl", "nl-NL", "nl-BE",
    "pl", "pl-PL",
    "tr", "tr-TR",
    "sv", "sv-SE",
    "lt", "lt-LT",
    "da", "da-DK",
    "nb", "nb-NO",
    "fi", "fi-FI",
    "cs", "cs-CZ",
    "hu", "hu-HU",
    "ro", "ro-RO",
    "el", "el-GR",
    "he", "he-IL",
    "ar", "ar-SA", "ar-EG",
    "hi", "hi-IN",
    "th", "th-TH",
    "vi", "vi-VN",
    "id", "id-ID",
    "uk", "uk-UA",
];

const SUPPORTED_CALENDARS: &[&str] = &[
    "buddhist", "chinese", "coptic", "dangi", "ethioaa", "ethiopic", "gregory", "hebrew",
    "indian", "islamic-civil", "islamic-tbla", "islamic-umalqura", "iso8601", "japanese",
    "persian", "roc",
];

const SUPPORTED_COLLATIONS: &[&str] = &[
    "compat", "dict", "emoji", "eor", "phonebk", "phonetic", "pinyin", "reformed", "searchjl",
    "stroke", "trad", "unihan", "zhuyin",
];

const SUPPORTED_CURRENCIES: &[&str] = &[
    "AED", "ARS", "AUD", "BGN", "BHD", "BRL", "CAD", "CHF", "CLP", "CNY", "COP", "CZK", "DKK",
    "EGP", "EUR", "GBP", "HKD", "HUF", "IDR", "ILS", "INR", "JPY", "KRW", "KWD", "MXN", "MYR",
    "NGN", "NOK", "NZD", "PEN", "PHP", "PLN", "QAR", "RON", "RUB", "SAR", "SEK", "SGD", "THB",
    "TRY", "TWD", "UAH", "USD", "UYU", "VND", "ZAR",
];

/// All CLDR numbering systems with contiguous 0..9 Unicode digit mappings (plus `hanidec`).
const NUMBERING_SYSTEM_DIGITS: &[(&str, u32)] = &[
    ("adlm", 0x1E950), ("ahom", 0x11730), ("arab", 0x0660), ("arabext", 0x06F0),
    ("bali", 0x1B50), ("beng", 0x09E6), ("bhks", 0x11C50), ("brah", 0x11066),
    ("cakm", 0x11136), ("cham", 0xAA50), ("deva", 0x0966), ("diak", 0x11950),
    ("fullwide", 0xFF10), ("gong", 0x11DA0), ("gonm", 0x11D50), ("gujr", 0x0AE6),
    ("guru", 0x0A66), ("hanidec", 0), ("hmng", 0x16B50), ("hmnp", 0x1E140),
    ("java", 0xA9D0), ("kali", 0xA900), ("kawi", 0x11F50), ("khmr", 0x17E0),
    ("knda", 0x0CE6), ("lana", 0x1A80), ("lanatham", 0x1A90), ("laoo", 0x0ED0),
    ("latn", 0x0030), ("lepc", 0x1C40), ("limb", 0x1946), ("mathbold", 0x1D7CE),
    ("mathdbl", 0x1D7D8), ("mathmono", 0x1D7F6), ("mathsanb", 0x1D7EC), ("mathsans", 0x1D7E2),
    ("mlym", 0x0D66), ("modi", 0x11650), ("mong", 0x1810), ("mroo", 0x16A60),
    ("mtei", 0xABF0), ("mymr", 0x1040), ("mymrshan", 0x1090), ("mymrtlng", 0xA9F0),
    ("nagm", 0x1E4F0), ("newa", 0x11450), ("nkoo", 0x07C0), ("olck", 0x1C50),
    ("orya", 0x0B66), ("osma", 0x104A0), ("rohg", 0x10D30), ("saur", 0xA8D0),
    ("segment", 0x1FBF0), ("shrd", 0x111D0), ("sind", 0x112F0), ("sinh", 0x0DE6),
    ("sora", 0x110F0), ("sund", 0x1BB0), ("takr", 0x116C0), ("talu", 0x19D0),
    ("tamldec", 0x0BE6), ("telu", 0x0C66), ("thai", 0x0E50), ("tibt", 0x0F20),
    ("tirh", 0x114D0), ("tnsa", 0x16AC0), ("vaii", 0xA620), ("wara", 0x118E0),
    ("wcho", 0x1E2F0),
];

fn is_supported_numbering_system(nu: &str) -> bool {
    NUMBERING_SYSTEM_DIGITS
        .binary_search_by_key(&nu, |&(k, _)| k)
        .is_ok()
}

const SUPPORTED_UNITS: &[&str] = &[
    "acre", "bit", "byte", "celsius", "centimeter", "day", "degree", "fahrenheit", "fluid-ounce",
    "foot", "gallon", "gigabit", "gigabyte", "gram", "hectare", "hour", "inch", "kilobit",
    "kilobyte", "kilogram", "kilometer", "liter", "megabit", "megabyte", "meter", "microsecond",
    "mile", "mile-scandinavian", "milliliter", "millimeter", "millisecond", "minute", "month",
    "nanosecond", "ounce", "percent", "petabyte", "pound", "second", "stone", "terabit",
    "terabyte", "week", "yard", "year",
];

fn match_supported_base_locale(base: &str) -> Option<&'static str> {
    if let Some(&found) = SUPPORTED_LOCALES.iter().find(|&&l| l.eq_ignore_ascii_case(base)) {
        return Some(found);
    }
    // Strip subtags from the right (BCP-47 Lookup fallback)
    let mut cur = base;
    while let Some(pos) = cur.rfind('-') {
        cur = &cur[..pos];
        if let Some(&found) = SUPPORTED_LOCALES.iter().find(|&&l| l.eq_ignore_ascii_case(cur)) {
            return Some(found);
        }
    }
    None
}

/// Resolve the best locale from a requested list of canonical BCP-47 tags.
/// Returns `(resolved_base_locale, matched_parsed_locale_with_u_ext)`.
fn resolve_locale(requested: &[ParsedLocale]) -> (String, Option<ParsedLocale>) {
    for req in requested {
        let base = req.base_name();
        if let Some(matched) = match_supported_base_locale(&base) {
            return (matched.to_owned(), Some(req.clone()));
        }
    }
    (default_locale_tag().to_owned(), None)
}

fn lang_of(locale: &str) -> &str {
    locale.split('-').next().unwrap_or("en")
}

fn region_of(locale: &str) -> Option<&str> {
    locale
        .split('-')
        .skip(1)
        .find(|s| (s.len() == 2 && is_ascii_alpha(s)) || (s.len() == 3 && is_ascii_digit(s)))
}

#[derive(Clone, Copy)]
struct NumberLocaleSymbols {
    decimal: &'static str,
    group: &'static str,
    min_group_digits: usize,
    secondary_group: usize,
    currency_prefix: bool,
    currency_space: &'static str,
    percent_space: &'static str,
    /// If true, negative currency puts `-` before symbol (`-$1.00`, `-R$ 1,00`).
    /// If false, negative currency puts `-` after symbol.
    neg_before_currency: bool,
}

fn number_symbols_for(locale: &str) -> NumberLocaleSymbols {
    let lang = lang_of(locale);
    let reg = region_of(locale);
    match (lang, reg) {
        ("pt", Some("PT")) => NumberLocaleSymbols {
            decimal: ",",
            group: "\u{00A0}",
            min_group_digits: 2,
            secondary_group: 3,
            currency_prefix: false,
            currency_space: "\u{00A0}",
            percent_space: "",
            neg_before_currency: true,
        },
        ("pt", _) => NumberLocaleSymbols {
            decimal: ",",
            group: ".",
            min_group_digits: 1,
            secondary_group: 3,
            currency_prefix: true,
            currency_space: "\u{00A0}",
            percent_space: "",
            neg_before_currency: true,
        },
        ("de", Some("CH")) => NumberLocaleSymbols {
            decimal: ".",
            group: "\u{2019}",
            min_group_digits: 1,
            secondary_group: 3,
            currency_prefix: true,
            currency_space: "\u{00A0}",
            percent_space: "\u{00A0}",
            neg_before_currency: true,
        },
        ("de", _) => NumberLocaleSymbols {
            decimal: ",",
            group: ".",
            min_group_digits: 1,
            secondary_group: 3,
            currency_prefix: false,
            currency_space: "\u{00A0}",
            percent_space: "\u{00A0}",
            neg_before_currency: true,
        },
        ("fr", Some("CA")) => NumberLocaleSymbols {
            decimal: ",",
            group: "\u{00A0}",
            min_group_digits: 1,
            secondary_group: 3,
            currency_prefix: false,
            currency_space: "\u{00A0}",
            percent_space: "\u{00A0}",
            neg_before_currency: true,
        },
        ("fr", _) => NumberLocaleSymbols {
            decimal: ",",
            group: "\u{202F}",
            min_group_digits: 1,
            secondary_group: 3,
            currency_prefix: false,
            currency_space: "\u{00A0}",
            percent_space: "\u{00A0}",
            neg_before_currency: true,
        },
        ("es", Some("MX")) | ("es", Some("419")) => NumberLocaleSymbols {
            decimal: ".",
            group: ",",
            min_group_digits: 1,
            secondary_group: 3,
            currency_prefix: true,
            currency_space: "",
            percent_space: "",
            neg_before_currency: true,
        },
        ("es", Some("AR")) | ("es", Some("CO")) => NumberLocaleSymbols {
            decimal: ",",
            group: ".",
            min_group_digits: 1,
            secondary_group: 3,
            currency_prefix: true,
            currency_space: "\u{00A0}",
            percent_space: "",
            neg_before_currency: true,
        },
        ("es", _) => NumberLocaleSymbols {
            decimal: ",",
            group: ".",
            min_group_digits: 2,
            secondary_group: 3,
            currency_prefix: false,
            currency_space: "\u{00A0}",
            percent_space: "\u{00A0}",
            neg_before_currency: true,
        },
        ("it", _) => NumberLocaleSymbols {
            decimal: ",",
            group: ".",
            min_group_digits: 2,
            secondary_group: 3,
            currency_prefix: false,
            currency_space: "\u{00A0}",
            percent_space: "",
            neg_before_currency: true,
        },
        ("ru", _) | ("uk", _) | ("sv", _) | ("fi", _) | ("cs", _) | ("nb", _) | ("lt", _) => {
            NumberLocaleSymbols {
                decimal: ",",
                group: "\u{00A0}",
                min_group_digits: 1,
                secondary_group: 3,
                currency_prefix: false,
                currency_space: "\u{00A0}",
                percent_space: "\u{00A0}",
                neg_before_currency: true,
            }
        }
        ("pl", _) | ("hu", _) => NumberLocaleSymbols {
            decimal: ",",
            group: "\u{00A0}",
            min_group_digits: 2,
            secondary_group: 3,
            currency_prefix: false,
            currency_space: "\u{00A0}",
            percent_space: "",
            neg_before_currency: true,
        },
        ("nl", _) | ("tr", _) | ("da", _) | ("ro", _) | ("el", _) | ("id", _) | ("vi", _) => {
            NumberLocaleSymbols {
                decimal: ",",
                group: ".",
                min_group_digits: 1,
                secondary_group: 3,
                currency_prefix: matches!(lang, "nl" | "tr" | "id"),
                currency_space: "\u{00A0}",
                percent_space: "",
                neg_before_currency: lang != "nl",
            }
        }
        ("ar", _) => NumberLocaleSymbols {
            decimal: ".",
            group: ",",
            min_group_digits: 1,
            secondary_group: 3,
            currency_prefix: false,
            currency_space: "\u{00A0}",
            percent_space: "",
            neg_before_currency: true,
        },
        ("en", Some("IN")) | ("hi", _) => NumberLocaleSymbols {
            decimal: ".",
            group: ",",
            min_group_digits: 1,
            secondary_group: 2,
            currency_prefix: true,
            currency_space: "",
            percent_space: "",
            neg_before_currency: true,
        },
        // en-US, en-GB, ja-JP, zh-CN, ko-KR, th-TH, he-IL, default
        _ => NumberLocaleSymbols {
            decimal: ".",
            group: ",",
            min_group_digits: 1,
            secondary_group: 3,
            currency_prefix: true,
            currency_space: "",
            percent_space: "",
            neg_before_currency: true,
        },
    }
}

fn currency_minor_digits(code: &str) -> u8 {
    match code {
        "BIF" | "CLP" | "DJF" | "GNF" | "ISK" | "JPY" | "KMF" | "KRW" | "PYG" | "RWF" | "UGX"
        | "VND" | "VUV" | "XAF" | "XOF" | "XPF" => 0,
        "BHD" | "IQD" | "JOD" | "KWD" | "LYD" | "OMR" | "TND" => 3,
        "CLF" | "UYW" => 4,
        _ => 2,
    }
}

fn currency_display_text(locale: &str, code: &str, display: &str, is_singular: bool) -> String {
    let lang = lang_of(locale);
    let reg = region_of(locale);
    match display {
        "code" => code.to_owned(),
        "narrowSymbol" => match code {
            "USD" | "CAD" | "AUD" | "NZD" | "MXN" | "ARS" | "CLP" | "COP" | "HKD" | "SGD"
            | "TWD" | "UYU" => "$".to_owned(),
            "BRL" => "R$".to_owned(),
            "EUR" => "€".to_owned(),
            "GBP" => "£".to_owned(),
            "JPY" | "CNY" => "¥".to_owned(),
            "KRW" => "₩".to_owned(),
            "INR" => "₹".to_owned(),
            "RUB" => "₽".to_owned(),
            "TRY" => "₺".to_owned(),
            "THB" => "฿".to_owned(),
            "VND" => "₫".to_owned(),
            "PLN" => "zł".to_owned(),
            "ILS" => "₪".to_owned(),
            "UAH" => "₴".to_owned(),
            "PHP" => "₱".to_owned(),
            "NGN" => "₦".to_owned(),
            "CHF" => "CHF".to_owned(),
            _ => code.to_owned(),
        },
        "symbol" => match (lang, reg, code) {
            ("ja", _, "JPY") => "￥".to_owned(),
            ("zh", _, "CNY") => "¥".to_owned(),
            ("en", Some("US"), "USD") | ("en", None, "USD") => "$".to_owned(),
            ("en", Some("CA"), "CAD") => "$".to_owned(),
            ("en", Some("AU"), "AUD") => "$".to_owned(),
            ("es", Some("MX"), "MXN") => "$".to_owned(),
            ("es", Some("AR"), "ARS") => "$".to_owned(),
            ("es", Some("CO"), "COP") => "$".to_owned(),
            (_, _, "BRL") => "R$".to_owned(),
            (_, _, "USD") => "US$".to_owned(),
            (_, _, "EUR") => "€".to_owned(),
            (_, _, "GBP") => "£".to_owned(),
            (_, _, "JPY") => "¥".to_owned(),
            (_, _, "CAD") => "CA$".to_owned(),
            (_, _, "AUD") => "A$".to_owned(),
            (_, _, "NZD") => "NZ$".to_owned(),
            (_, _, "MXN") => "MX$".to_owned(),
            (_, _, "CNY") => "CN¥".to_owned(),
            (_, _, "HKD") => "HK$".to_owned(),
            (_, _, "TWD") => "NT$".to_owned(),
            (_, _, "KRW") => "₩".to_owned(),
            (_, _, "INR") => "₹".to_owned(),
            (_, _, "RUB") => "RUB".to_owned(),
            (_, _, "CHF") => "CHF".to_owned(),
            (_, _, "ARS") => "ARS".to_owned(),
            _ => code.to_owned(),
        },
        "name" => match (lang, code, is_singular) {
            ("pt", "BRL", true) => "real brasileiro".to_owned(),
            ("pt", "BRL", false) => "reais brasileiros".to_owned(),
            ("pt", "USD", true) => "dólar americano".to_owned(),
            ("pt", "USD", false) => "dólares americanos".to_owned(),
            ("pt", "EUR", true) => "euro".to_owned(),
            ("pt", "EUR", false) => "euros".to_owned(),
            ("pt", "GBP", true) => "libra esterlina".to_owned(),
            ("pt", "GBP", false) => "libras esterlinas".to_owned(),
            ("pt", "JPY", true) => "iene japonês".to_owned(),
            ("pt", "JPY", false) => "ienes japoneses".to_owned(),
            ("es", "USD", true) => "dólar estadounidense".to_owned(),
            ("es", "USD", false) => "dólares estadounidenses".to_owned(),
            ("es", "EUR", true) => "euro".to_owned(),
            ("es", "EUR", false) => "euros".to_owned(),
            ("es", "BRL", true) => "real brasileño".to_owned(),
            ("es", "BRL", false) => "reales brasileños".to_owned(),
            ("fr", "EUR", true) => "euro".to_owned(),
            ("fr", "EUR", false) => "euros".to_owned(),
            ("fr", "USD", true) => "dollar des États-Unis".to_owned(),
            ("fr", "USD", false) => "dollars des États-Unis".to_owned(),
            ("de", "EUR", _) => "Euro".to_owned(),
            ("de", "USD", _) => "US-Dollar".to_owned(),
            (_, "BRL", true) => "Brazilian real".to_owned(),
            (_, "BRL", false) => "Brazilian reals".to_owned(),
            (_, "USD", true) => "US dollar".to_owned(),
            (_, "USD", false) => "US dollars".to_owned(),
            (_, "EUR", true) => "euro".to_owned(),
            (_, "EUR", false) => "euros".to_owned(),
            (_, "GBP", true) => "British pound".to_owned(),
            (_, "GBP", false) => "British pounds".to_owned(),
            (_, "JPY", true) => "Japanese yen".to_owned(),
            (_, "JPY", false) => "Japanese yen".to_owned(),
            (_, "CAD", true) => "Canadian dollar".to_owned(),
            (_, "CAD", false) => "Canadian dollars".to_owned(),
            (_, "AUD", true) => "Australian dollar".to_owned(),
            (_, "AUD", false) => "Australian dollars".to_owned(),
            (_, "CHF", true) => "Swiss franc".to_owned(),
            (_, "CHF", false) => "Swiss francs".to_owned(),
            (_, "CNY", _) => "Chinese yuan".to_owned(),
            (_, "ARS", true) => "Argentine peso".to_owned(),
            (_, "ARS", false) => "Argentine pesos".to_owned(),
            (_, "MXN", true) => "Mexican peso".to_owned(),
            (_, "MXN", false) => "Mexican pesos".to_owned(),
            _ => code.to_owned(),
        },
        _ => code.to_owned(),
    }
}

fn is_valid_simple_unit(u: &str) -> bool {
    SUPPORTED_UNITS.binary_search(&u).is_ok()
}

fn is_valid_unit_identifier(u: &str) -> bool {
    if is_valid_simple_unit(u) {
        return true;
    }
    if let Some((num, den)) = u.split_once("-per-") {
        return !den.contains("-per-") && is_valid_simple_unit(num) && is_valid_simple_unit(den);
    }
    false
}

fn simple_unit_label(lang: &str, unit: &str, display: &str, singular: bool) -> (&'static str, bool) {
    // Returns (label, needs_space_before_unit)
    match display {
        "short" | "narrow" => {
            let sp = display == "short";
            let lbl = match unit {
                "second" => "s",
                "millisecond" => "ms",
                "microsecond" => "μs",
                "nanosecond" => "ns",
                "minute" => "min",
                "hour" => if lang == "pt" || lang == "es" || lang == "fr" { "h" } else if display == "narrow" { "h" } else { "hr" },
                "day" => if lang == "pt" || lang == "es" { if singular { "dia" } else { "dias" } } else if display == "narrow" { "d" } else if singular { "day" } else { "days" },
                "week" => if display == "narrow" { "w" } else { "wk" },
                "month" => if display == "narrow" { "m" } else { "mth" },
                "year" => if display == "narrow" { "y" } else { "yr" },
                "byte" => if display == "narrow" { "B" } else { "byte" },
                "kilobyte" => "kB",
                "megabyte" => "MB",
                "gigabyte" => "GB",
                "terabyte" => "TB",
                "petabyte" => "PB",
                "bit" => "bit",
                "kilobit" => "kb",
                "megabit" => "Mb",
                "gigabit" => "Gb",
                "terabit" => "Tb",
                "kilometer" => "km",
                "meter" => "m",
                "centimeter" => "cm",
                "millimeter" => "mm",
                "mile" => "mi",
                "yard" => "yd",
                "foot" => "ft",
                "inch" => "in",
                "kilogram" => "kg",
                "gram" => "g",
                "pound" => "lb",
                "ounce" => "oz",
                "liter" => "L",
                "milliliter" => "mL",
                "gallon" => "gal",
                "celsius" => return ("°C", false),
                "fahrenheit" => return ("°F", false),
                "degree" => return ("°", false),
                "percent" => return ("%", false),
                "hectare" => "ha",
                "acre" => "ac",
                "stone" => "st",
                "fluid-ounce" => "fl oz",
                "mile-scandinavian" => "smi",
                _ => "u",
            };
            (lbl, sp)
        }
        _ => {
            // "long"
            let lbl = match (lang, unit, singular) {
                ("pt", "second", true) => "segundo",
                ("pt", "second", false) => "segundos",
                ("pt", "millisecond", true) => "milissegundo",
                ("pt", "millisecond", false) => "milissegundos",
                ("pt", "microsecond", true) => "microssegundo",
                ("pt", "microsecond", false) => "microssegundos",
                ("pt", "nanosecond", true) => "nanossegundo",
                ("pt", "nanosecond", false) => "nanossegundos",
                ("pt", "minute", true) => "minuto",
                ("pt", "minute", false) => "minutos",
                ("pt", "hour", true) => "hora",
                ("pt", "hour", false) => "horas",
                ("pt", "day", true) => "dia",
                ("pt", "day", false) => "dias",
                ("pt", "week", true) => "semana",
                ("pt", "week", false) => "semanas",
                ("pt", "month", true) => "mês",
                ("pt", "month", false) => "meses",
                ("pt", "year", true) => "ano",
                ("pt", "year", false) => "anos",
                ("pt", "kilometer", true) => "quilômetro",
                ("pt", "kilometer", false) => "quilômetros",
                ("pt", "meter", true) => "metro",
                ("pt", "meter", false) => "metros",
                ("pt", "centimeter", true) => "centímetro",
                ("pt", "centimeter", false) => "centímetros",
                ("pt", "millimeter", true) => "milímetro",
                ("pt", "millimeter", false) => "milímetros",
                ("pt", "kilogram", true) => "quilograma",
                ("pt", "kilogram", false) => "quilogramas",
                ("pt", "gram", true) => "grama",
                ("pt", "gram", false) => "gramas",
                ("pt", "liter", true) => "litro",
                ("pt", "liter", false) => "litros",
                ("pt", "byte", true) => "byte",
                ("pt", "byte", false) => "bytes",
                ("pt", "kilobyte", true) => "quilobyte",
                ("pt", "kilobyte", false) => "quilobytes",
                ("pt", "megabyte", true) => "megabyte",
                ("pt", "megabyte", false) => "megabytes",
                ("pt", "gigabyte", true) => "gigabyte",
                ("pt", "gigabyte", false) => "gigabytes",
                ("pt", "celsius", true) => "grau Celsius",
                ("pt", "celsius", false) => "graus Celsius",
                ("pt", "fahrenheit", true) => "grau Fahrenheit",
                ("pt", "fahrenheit", false) => "graus Fahrenheit",
                ("pt", "percent", _) => "por cento",
                (_, "second", true) => "second",
                (_, "second", false) => "seconds",
                (_, "millisecond", true) => "millisecond",
                (_, "millisecond", false) => "milliseconds",
                (_, "microsecond", true) => "microsecond",
                (_, "microsecond", false) => "microseconds",
                (_, "nanosecond", true) => "nanosecond",
                (_, "nanosecond", false) => "nanoseconds",
                (_, "minute", true) => "minute",
                (_, "minute", false) => "minutes",
                (_, "hour", true) => "hour",
                (_, "hour", false) => "hours",
                (_, "day", true) => "day",
                (_, "day", false) => "days",
                (_, "week", true) => "week",
                (_, "week", false) => "weeks",
                (_, "month", true) => "month",
                (_, "month", false) => "months",
                (_, "year", true) => "year",
                (_, "year", false) => "years",
                (_, "byte", true) => "byte",
                (_, "byte", false) => "bytes",
                (_, "kilobyte", true) => "kilobyte",
                (_, "kilobyte", false) => "kilobytes",
                (_, "megabyte", true) => "megabyte",
                (_, "megabyte", false) => "megabytes",
                (_, "gigabyte", true) => "gigabyte",
                (_, "gigabyte", false) => "gigabytes",
                (_, "terabyte", true) => "terabyte",
                (_, "terabyte", false) => "terabytes",
                (_, "petabyte", true) => "petabyte",
                (_, "petabyte", false) => "petabytes",
                (_, "bit", true) => "bit",
                (_, "bit", false) => "bits",
                (_, "kilobit", true) => "kilobit",
                (_, "kilobit", false) => "kilobits",
                (_, "megabit", true) => "megabit",
                (_, "megabit", false) => "megabits",
                (_, "gigabit", true) => "gigabit",
                (_, "gigabit", false) => "gigabits",
                (_, "terabit", true) => "terabit",
                (_, "terabit", false) => "terabits",
                (_, "kilometer", true) => "kilometer",
                (_, "kilometer", false) => "kilometers",
                (_, "meter", true) => "meter",
                (_, "meter", false) => "meters",
                (_, "centimeter", true) => "centimeter",
                (_, "centimeter", false) => "centimeters",
                (_, "millimeter", true) => "millimeter",
                (_, "millimeter", false) => "millimeters",
                (_, "mile", true) => "mile",
                (_, "mile", false) => "miles",
                (_, "yard", true) => "yard",
                (_, "yard", false) => "yards",
                (_, "foot", true) => "foot",
                (_, "foot", false) => "feet",
                (_, "inch", true) => "inch",
                (_, "inch", false) => "inches",
                (_, "kilogram", true) => "kilogram",
                (_, "kilogram", false) => "kilograms",
                (_, "gram", true) => "gram",
                (_, "gram", false) => "grams",
                (_, "pound", true) => "pound",
                (_, "pound", false) => "pounds",
                (_, "ounce", true) => "ounce",
                (_, "ounce", false) => "ounces",
                (_, "liter", true) => "liter",
                (_, "liter", false) => "liters",
                (_, "milliliter", true) => "milliliter",
                (_, "milliliter", false) => "milliliters",
                (_, "gallon", true) => "gallon",
                (_, "gallon", false) => "gallons",
                (_, "celsius", true) => "degree Celsius",
                (_, "celsius", false) => "degrees Celsius",
                (_, "fahrenheit", true) => "degree Fahrenheit",
                (_, "fahrenheit", false) => "degrees Fahrenheit",
                (_, "degree", true) => "degree",
                (_, "degree", false) => "degrees",
                (_, "percent", _) => "percent",
                (_, "hectare", true) => "hectare",
                (_, "hectare", false) => "hectares",
                (_, "acre", true) => "acre",
                (_, "acre", false) => "acres",
                (_, "stone", true) => "stone",
                (_, "stone", false) => "stone",
                (_, "fluid-ounce", true) => "fluid ounce",
                (_, "fluid-ounce", false) => "fluid ounces",
                (_, "mile-scandinavian", true) => "Scandinavian mile",
                (_, "mile-scandinavian", false) => "Scandinavian miles",
                _ => "unit",
            };
            (lbl, true)
        }
    }
}

fn format_unit_label(locale: &str, unit: &str, display: &str, singular: bool) -> (String, bool) {
    let lang = lang_of(locale);
    if let Some((num, den)) = unit.split_once("-per-") {
        let (nl, sp) = simple_unit_label(lang, num, display, singular);
        let (dl, _) = simple_unit_label(lang, den, display, true);
        let sep = if display == "long" {
            match lang {
                "pt" | "es" => " por ",
                "fr" => " par ",
                "de" => " pro ",
                _ => " per ",
            }
        } else {
            "/"
        };
        (format!("{nl}{sep}{dl}"), sp)
    } else {
        let (l, sp) = simple_unit_label(lang, unit, display, singular);
        (l.to_owned(), sp)
    }
}

/// Convert ASCII digits `'0'..='9'` in `s` to the requested numbering system (if non-`latn`).
fn transliterate_digits(s: &str, nu: &str) -> String {
    if nu == "latn" || nu.is_empty() {
        return s.to_owned();
    }
    if nu == "hanidec" {
        const HAN: [char; 10] = ['〇', '一', '二', '三', '四', '五', '六', '七', '八', '九'];
        return s
            .chars()
            .map(|c| {
                if c.is_ascii_digit() {
                    HAN[(c as u8 - b'0') as usize]
                } else {
                    c
                }
            })
            .collect();
    }
    let Ok(idx) = NUMBERING_SYSTEM_DIGITS.binary_search_by_key(&nu, |&(k, _)| k) else {
        return s.to_owned();
    };
    let base = NUMBERING_SYSTEM_DIGITS[idx].1;
    if base == 0 || base == 0x0030 {
        return s.to_owned();
    }
    s.chars()
        .map(|c| {
            if c.is_ascii_digit() {
                char::from_u32(base + (c as u32 - b'0' as u32)).unwrap_or(c)
            } else {
                c
            }
        })
        .collect()
}

// ============================================================================
// Module 3: ECMA-402 `Intl.NumberFormat` Core Engine
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
struct FormatPart {
    kind: &'static str,
    value: String,
    source: Option<&'static str>,
    unit: Option<String>,
}

impl FormatPart {
    fn new(kind: &'static str, value: impl Into<String>) -> Self {
        Self {
            kind,
            value: value.into(),
            source: None,
            unit: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SpecialNum {
    Finite,
    NaN,
    Infinity,
}

/// Exact decimal representation of a JS Number / BigInt / numeric string:
/// value = (-1)^neg * (0.d0 d1 ... d_{k-1}) * 10^(exp)
/// Wait — simpler convention: `int_digits` (no leading zeros unless "0") and `frac_digits` (no trailing zeros)!
/// Or scientific normalized: `digits` (each 0..=9, no leading zeros; empty => zero), `scale` = number of digits
/// before decimal point (so value = sum(digits[i] * 10^(scale - 1 - i))).
#[derive(Debug, Clone)]
struct DecimalVal {
    neg: bool,
    special: SpecialNum,
    /// Significant base-10 digits (values 0..=9), no leading zeros; empty means zero.
    digits: Vec<u8>,
    /// Position of decimal point relative to start of `digits`.
    /// Example: 123.45 -> digits=[1,2,3,4,5], dec_pos=3.
    /// Example: 0.0045 -> digits=[4,5], dec_pos=-2.
    /// Example: 1200 -> digits=[1,2], dec_pos=4.
    dec_pos: i32,
}

impl DecimalVal {
    fn is_zero(&self) -> bool {
        self.special == SpecialNum::Finite && self.digits.is_empty()
    }

    fn from_f64(x: f64) -> Self {
        if x.is_nan() {
            return Self {
                neg: false,
                special: SpecialNum::NaN,
                digits: Vec::new(),
                dec_pos: 0,
            };
        }
        let neg = x.is_sign_negative();
        if x.is_infinite() {
            return Self {
                neg,
                special: SpecialNum::Infinity,
                digits: Vec::new(),
                dec_pos: 0,
            };
        }
        let abs = x.abs();
        if abs == 0.0 {
            return Self {
                neg,
                special: SpecialNum::Finite,
                digits: Vec::new(),
                dec_pos: 0,
            };
        }
        // Use Rust's shortest round-trip Ryu/Dragonbox representation via `format!("{abs:e}")`
        let s = format!("{abs:e}");
        Self::parse_sci_str(neg, &s)
    }

    fn from_decimal_str(s: &str) -> Option<Self> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Some(Self::from_f64(0.0));
        }
        let (neg, rest) = if let Some(r) = trimmed.strip_prefix('-') {
            (true, r)
        } else if let Some(r) = trimmed.strip_prefix('+') {
            (false, r)
        } else {
            (false, trimmed)
        };
        if rest == "Infinity" {
            return Some(Self {
                neg,
                special: SpecialNum::Infinity,
                digits: Vec::new(),
                dec_pos: 0,
            });
        }
        if rest == "NaN" {
            return Some(Self {
                neg: false,
                special: SpecialNum::NaN,
                digits: Vec::new(),
                dec_pos: 0,
            });
        }
        // Validate strict JS numeric string
        let (mantissa, exp_part) = if let Some(p) = rest.find(['e', 'E']) {
            (&rest[..p], Some(&rest[p + 1..]))
        } else {
            (rest, None)
        };
        let exp_adj: i32 = if let Some(ep) = exp_part {
            ep.parse::<i32>().ok()?
        } else {
            0
        };
        let (int_part, frac_part) = if let Some(dot) = mantissa.find('.') {
            (&mantissa[..dot], &mantissa[dot + 1..])
        } else {
            (mantissa, "")
        };
        if int_part.is_empty() && frac_part.is_empty() {
            return None;
        }
        if !int_part.bytes().all(|b| b.is_ascii_digit())
            || !frac_part.bytes().all(|b| b.is_ascii_digit())
        {
            return None;
        }
        let mut raw_digits: Vec<u8> = Vec::with_capacity(int_part.len() + frac_part.len());
        for b in int_part.bytes() {
            raw_digits.push(b - b'0');
        }
        for b in frac_part.bytes() {
            raw_digits.push(b - b'0');
        }
        let mut dec_pos = int_part.len() as i32 + exp_adj;
        // Strip leading zeros
        let lead = raw_digits.iter().take_while(|&&d| d == 0).count();
        if lead == raw_digits.len() {
            return Some(Self {
                neg,
                special: SpecialNum::Finite,
                digits: Vec::new(),
                dec_pos: 0,
            });
        }
        dec_pos -= lead as i32;
        let mut digits = raw_digits[lead..].to_vec();
        while digits.last() == Some(&0) {
            digits.pop();
        }
        Some(Self {
            neg,
            special: SpecialNum::Finite,
            digits,
            dec_pos,
        })
    }

    fn parse_sci_str(neg: bool, s: &str) -> Self {
        let (mant, exp_s) = s.split_once('e').unwrap_or((s, "0"));
        let exp: i32 = exp_s.parse().unwrap_or(0);
        let mut digits = Vec::with_capacity(mant.len());
        let mut int_len = 0i32;
        let mut seen_dot = false;
        for b in mant.bytes() {
            if b == b'.' {
                seen_dot = true;
            } else if b.is_ascii_digit() {
                digits.push(b - b'0');
                if !seen_dot {
                    int_len += 1;
                }
            }
        }
        let mut dec_pos = int_len + exp;
        let lead = digits.iter().take_while(|&&d| d == 0).count();
        if lead == digits.len() {
            return Self {
                neg,
                special: SpecialNum::Finite,
                digits: Vec::new(),
                dec_pos: 0,
            };
        }
        dec_pos -= lead as i32;
        let mut trimmed = digits[lead..].to_vec();
        while trimmed.last() == Some(&0) {
            trimmed.pop();
        }
        Self {
            neg,
            special: SpecialNum::Finite,
            digits: trimmed,
            dec_pos,
        }
    }

    fn scale_pow10(&mut self, delta: i32) {
        if self.special == SpecialNum::Finite && !self.digits.is_empty() {
            self.dec_pos += delta;
        }
    }

    /// Round to keep at most `keep_digits` significant digits (relative to `self.digits[0]`).
    /// If `keep_digits <= 0`: rounds to 0 or 1 at position `dec_pos - keep_digits`!
    fn round_at_precision(&self, keep: i32, mode: &str, increment: u32) -> (Vec<u8>, i32, bool) {
        // Returns (rounded_digits_without_leading_zeros, new_dec_pos, is_zero)
        if self.digits.is_empty() {
            return (Vec::new(), 0, true);
        }
        if keep < 0 {
            // Even the leading digit is strictly below the rounding unit (e.g., 0.004 rounded to 0 frac digits)
            // Check whether ceil/expand/floor rounds up to 1 unit at `keep = 0`!
            let up = match mode {
                "expand" => true,
                "ceil" => !self.neg,
                "floor" => self.neg,
                _ => false,
            };
            if up {
                return (vec![1], self.dec_pos - keep, false);
            }
            return (Vec::new(), 0, true);
        }
        let keep_u = keep as usize;
        if keep_u == 0 {
            // Rounding right BEFORE the first digit (e.g., 0.6 rounded to 0 frac digits -> 1)
            let d0 = self.digits[0];
            let has_rest = self.digits.len() > 1;
            let up = should_round_up(0, d0, has_rest, self.neg, mode);
            if up {
                return (vec![1], self.dec_pos + 1, false);
            }
            return (Vec::new(), 0, true);
        }

        // If roundingIncrement > 1, we round the integer made of `keep_u` digits to a multiple of `increment`
        if increment > 1 && keep_u <= 18 {
            let mut val: u128 = 0;
            for i in 0..keep_u {
                let d = *self.digits.get(i).unwrap_or(&0) as u128;
                val = val * 10 + d;
            }
            let inc = increment as u128;
            let rem = val % inc;
            let has_tail = self.digits.len() > keep_u;
            let rounded = if rem == 0 && !has_tail {
                val
            } else {
                let low = val - rem;
                let high = low + inc;
                // Compare exact distance to midpoint: rem + fractional tail vs inc / 2
                let next_d = *self.digits.get(keep_u).unwrap_or(&0) as u128;
                let has_after = self.digits.len() > keep_u + 1;
                let rem10 = rem * 10 + next_d;
                let half10 = inc * 5;
                let cmp_half = if rem10 < half10 {
                    std::cmp::Ordering::Less
                } else if rem10 > half10 {
                    std::cmp::Ordering::Greater
                } else if has_after {
                    std::cmp::Ordering::Greater
                } else {
                    std::cmp::Ordering::Equal
                };
                let up = match mode {
                    "trunc" => false,
                    "expand" => true,
                    "ceil" => !self.neg,
                    "floor" => self.neg,
                    "halfExpand" => cmp_half != std::cmp::Ordering::Less,
                    "halfTrunc" => cmp_half == std::cmp::Ordering::Greater,
                    "halfCeil" => {
                        cmp_half == std::cmp::Ordering::Greater
                            || (cmp_half == std::cmp::Ordering::Equal && !self.neg)
                    }
                    "halfFloor" => {
                        cmp_half == std::cmp::Ordering::Greater
                            || (cmp_half == std::cmp::Ordering::Equal && self.neg)
                    }
                    "halfEven" => {
                        cmp_half == std::cmp::Ordering::Greater
                            || (cmp_half == std::cmp::Ordering::Equal && ((low / inc) % 2 == 1))
                    }
                    _ => cmp_half != std::cmp::Ordering::Less,
                };
                if up { high } else { low }
            };
            if rounded == 0 {
                return (Vec::new(), 0, true);
            }
            let rs = rounded.to_string();
            let mut rdigits: Vec<u8> = rs.bytes().map(|b| b - b'0').collect();
            let diff = rdigits.len() as i32 - keep_u as i32;
            while rdigits.last() == Some(&0) {
                rdigits.pop();
            }
            return (rdigits, self.dec_pos + diff, false);
        }

        if keep_u >= self.digits.len() {
            return (self.digits.clone(), self.dec_pos, false);
        }

        let next_digit = self.digits[keep_u];
        let has_rest = self.digits.len() > keep_u + 1;
        let prev_digit = self.digits[keep_u - 1];
        let up = should_round_up(prev_digit, next_digit, has_rest, self.neg, mode);

        let mut out = self.digits[..keep_u].to_vec();
        let mut new_dec_pos = self.dec_pos;
        if up {
            let mut carry = 1u8;
            for d in out.iter_mut().rev() {
                let sum = *d + carry;
                if sum >= 10 {
                    *d = 0;
                    carry = 1;
                } else {
                    *d = sum;
                    carry = 0;
                    break;
                }
            }
            if carry > 0 {
                out.insert(0, 1);
                new_dec_pos += 1;
            }
        }
        while out.last() == Some(&0) {
            out.pop();
        }
        if out.is_empty() {
            (Vec::new(), 0, true)
        } else {
            (out, new_dec_pos, false)
        }
    }
}

fn should_round_up(prev_digit: u8, next_digit: u8, has_rest: bool, neg: bool, mode: &str) -> bool {
    if next_digit == 0 && !has_rest {
        return false;
    }
    let cmp_half = if next_digit < 5 {
        std::cmp::Ordering::Less
    } else if next_digit > 5 || has_rest {
        std::cmp::Ordering::Greater
    } else {
        std::cmp::Ordering::Equal
    };
    match mode {
        "trunc" => false,
        "expand" => true,
        "ceil" => !neg,
        "floor" => neg,
        "halfExpand" => cmp_half != std::cmp::Ordering::Less,
        "halfTrunc" => cmp_half == std::cmp::Ordering::Greater,
        "halfCeil" => {
            cmp_half == std::cmp::Ordering::Greater
                || (cmp_half == std::cmp::Ordering::Equal && !neg)
        }
        "halfFloor" => {
            cmp_half == std::cmp::Ordering::Greater
                || (cmp_half == std::cmp::Ordering::Equal && neg)
        }
        "halfEven" => {
            cmp_half == std::cmp::Ordering::Greater
                || (cmp_half == std::cmp::Ordering::Equal && (prev_digit % 2 == 1))
        }
        _ => cmp_half != std::cmp::Ordering::Less,
    }
}

#[derive(Debug, Clone)]
struct NumberFormatConfig {
    locale: String,
    numbering_system: String,
    style: String,            // "decimal" | "currency" | "percent" | "unit"
    currency: Option<String>, // ISO 4217 uppercase 3-letter
    currency_display: String, // "symbol" | "narrowSymbol" | "code" | "name"
    currency_sign: String,    // "standard" | "accounting"
    unit: Option<String>,
    unit_display: String, // "short" | "long" | "narrow"
    min_int_digits: u8,
    min_frac_digits: Option<u8>,
    max_frac_digits: Option<u8>,
    min_sig_digits: Option<u8>,
    max_sig_digits: Option<u8>,
    use_grouping: String,         // "auto" | "always" | "min2" | "false"
    notation: String,             // "standard" | "scientific" | "engineering" | "compact"
    compact_display: String,      // "short" | "long"
    sign_display: String,         // "auto" | "never" | "always" | "exceptZero" | "negative"
    rounding_increment: u32,      // 1, 2, 5, 10, 20, 25, 50, 100, ...
    rounding_mode: String,        // "halfExpand", ...
    rounding_priority: String,    // "auto" | "morePrecision" | "lessPrecision"
    trailing_zero_display: String, // "auto" | "stripIfInteger"
}

impl NumberFormatConfig {
    fn encode(&self) -> String {
        format!(
            "{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}",
            self.locale,
            self.numbering_system,
            self.style,
            self.currency.as_deref().unwrap_or(""),
            self.currency_display,
            self.currency_sign,
            self.unit.as_deref().unwrap_or(""),
            self.unit_display,
            self.min_int_digits,
            self.min_frac_digits.map_or(String::new(), |v| v.to_string()),
            self.max_frac_digits.map_or(String::new(), |v| v.to_string()),
            self.min_sig_digits.map_or(String::new(), |v| v.to_string()),
            self.max_sig_digits.map_or(String::new(), |v| v.to_string()),
            self.use_grouping,
            self.notation,
            self.compact_display,
            self.sign_display,
            self.rounding_increment,
            self.rounding_mode,
            self.rounding_priority,
            self.trailing_zero_display,
        )
    }

    fn decode(s: &str) -> Self {
        let p: Vec<&str> = s.split('|').collect();
        let g = |i: usize| p.get(i).copied().unwrap_or("");
        Self {
            locale: g(0).to_owned(),
            numbering_system: g(1).to_owned(),
            style: g(2).to_owned(),
            currency: if g(3).is_empty() { None } else { Some(g(3).to_owned()) },
            currency_display: g(4).to_owned(),
            currency_sign: g(5).to_owned(),
            unit: if g(6).is_empty() { None } else { Some(g(6).to_owned()) },
            unit_display: g(7).to_owned(),
            min_int_digits: g(8).parse().unwrap_or(1),
            min_frac_digits: g(9).parse().ok(),
            max_frac_digits: g(10).parse().ok(),
            min_sig_digits: g(11).parse().ok(),
            max_sig_digits: g(12).parse().ok(),
            use_grouping: g(13).to_owned(),
            notation: g(14).to_owned(),
            compact_display: g(15).to_owned(),
            sign_display: g(16).to_owned(),
            rounding_increment: g(17).parse().unwrap_or(1),
            rounding_mode: g(18).to_owned(),
            rounding_priority: g(19).to_owned(),
            trailing_zero_display: g(20).to_owned(),
        }
    }
}

/// Produce formatted `(int_str, frac_str, rounded_is_zero, exponent_opt)` for a finite `DecimalVal`
/// using the digit/rounding options of `cfg`.
struct FormattedRawDigits {
    int_digits: String,
    frac_digits: String,
    is_zero: bool,
    exponent: Option<i32>,
    compact_suffix: Option<(&'static str, &'static str)>, // (space, suffix)
}

fn compact_info_for(locale: &str, display: &str, exp10: i32) -> Option<(i32, &'static str, &'static str)> {
    // Returns (divisor_exp10, space_before_suffix, suffix_text)
    let lang = lang_of(locale);
    match lang {
        "ja" => {
            if exp10 >= 12 {
                Some((12, "", "兆"))
            } else if exp10 >= 8 {
                Some((8, "", "億"))
            } else if exp10 >= 4 {
                Some((4, "", "万"))
            } else {
                None
            }
        }
        "zh" => {
            let trad = matches!(region_of(locale), Some("TW" | "HK" | "MO")) || locale.contains("Hant");
            if exp10 >= 12 {
                Some((12, "", "兆"))
            } else if exp10 >= 8 {
                Some((8, "", if trad { "億" } else { "亿" }))
            } else if exp10 >= 4 {
                Some((4, "", if trad { "萬" } else { "万" }))
            } else {
                None
            }
        }
        "ko" => {
            if exp10 >= 12 {
                Some((12, "", "조"))
            } else if exp10 >= 8 {
                Some((8, "", "억"))
            } else if exp10 >= 4 {
                Some((4, "", "만"))
            } else {
                None
            }
        }
        "pt" => {
            if display == "long" {
                if exp10 >= 12 {
                    Some((12, " ", "trilhões"))
                } else if exp10 >= 9 {
                    Some((9, " ", "bilhões"))
                } else if exp10 >= 6 {
                    Some((6, " ", "milhões"))
                } else if exp10 >= 3 {
                    Some((3, " ", "mil"))
                } else {
                    None
                }
            } else if exp10 >= 12 {
                Some((12, "\u{00A0}", "tri"))
            } else if exp10 >= 9 {
                Some((9, "\u{00A0}", "bi"))
            } else if exp10 >= 6 {
                Some((6, "\u{00A0}", "mi"))
            } else if exp10 >= 3 {
                Some((3, "\u{00A0}", "mil"))
            } else {
                None
            }
        }
        "es" => {
            if display == "long" {
                if exp10 >= 12 {
                    Some((12, " ", "billones"))
                } else if exp10 >= 6 {
                    Some((6, " ", "millones"))
                } else if exp10 >= 3 {
                    Some((3, " ", "mil"))
                } else {
                    None
                }
            } else if exp10 >= 12 {
                Some((12, "\u{00A0}", "B"))
            } else if exp10 >= 6 {
                Some((6, "\u{00A0}", "M"))
            } else if exp10 >= 3 {
                Some((3, "\u{00A0}", "mil"))
            } else {
                None
            }
        }
        "fr" => {
            if display == "long" {
                if exp10 >= 12 {
                    Some((12, " ", "billions"))
                } else if exp10 >= 9 {
                    Some((9, " ", "milliards"))
                } else if exp10 >= 6 {
                    Some((6, " ", "millions"))
                } else if exp10 >= 3 {
                    Some((3, " ", "mille"))
                } else {
                    None
                }
            } else if exp10 >= 12 {
                Some((12, "\u{00A0}", "Bn"))
            } else if exp10 >= 9 {
                Some((9, "\u{00A0}", "Md"))
            } else if exp10 >= 6 {
                Some((6, "\u{00A0}", "M"))
            } else if exp10 >= 3 {
                Some((3, "\u{00A0}", "k"))
            } else {
                None
            }
        }
        "de" => {
            if display == "long" {
                if exp10 >= 12 {
                    Some((12, " ", "Billionen"))
                } else if exp10 >= 9 {
                    Some((9, " ", "Milliarden"))
                } else if exp10 >= 6 {
                    Some((6, " ", "Millionen"))
                } else if exp10 >= 3 {
                    Some((3, " ", "Tausend"))
                } else {
                    None
                }
            } else if exp10 >= 12 {
                Some((12, "\u{00A0}", "Bio."))
            } else if exp10 >= 9 {
                Some((9, "\u{00A0}", "Mrd."))
            } else if exp10 >= 6 {
                Some((6, "\u{00A0}", "Mio."))
            } else {
                None
            }
        }
        _ => {
            // English & default
            if display == "long" {
                if exp10 >= 12 {
                    Some((12, " ", "trillion"))
                } else if exp10 >= 9 {
                    Some((9, " ", "billion"))
                } else if exp10 >= 6 {
                    Some((6, " ", "million"))
                } else if exp10 >= 3 {
                    Some((3, " ", "thousand"))
                } else {
                    None
                }
            } else if exp10 >= 12 {
                Some((12, "", "T"))
            } else if exp10 >= 9 {
                Some((9, "", "B"))
            } else if exp10 >= 6 {
                Some((6, "", "M"))
            } else if exp10 >= 3 {
                Some((3, "", "K"))
            } else {
                None
            }
        }
    }
}

fn format_raw_decimal(val: &DecimalVal, cfg: &NumberFormatConfig) -> FormattedRawDigits {
    let mut scaled = val.clone();
    if cfg.style == "percent" {
        scaled.scale_pow10(2);
    }

    let mut exponent: Option<i32> = None;
    let mut compact_suffix: Option<(&'static str, &'static str)> = None;

    // Handle scientific / engineering / compact scaling
    if cfg.notation == "scientific" || cfg.notation == "engineering" {
        if scaled.is_zero() {
            exponent = Some(0);
        } else {
            let raw_exp = scaled.dec_pos - 1;
            let adj_exp = if cfg.notation == "engineering" {
                raw_exp.div_euclid(3) * 3
            } else {
                raw_exp
            };
            scaled.scale_pow10(-adj_exp);
            exponent = Some(adj_exp);
        }
    } else if cfg.notation == "compact" && !scaled.is_zero() {
        let exp10 = scaled.dec_pos - 1;
        if let Some((div_exp, sp, suf)) = compact_info_for(&cfg.locale, &cfg.compact_display, exp10) {
            scaled.scale_pow10(-div_exp);
            compact_suffix = Some((sp, suf));
        }
    }

    // Decide significant-digit vs fraction-digit rounding
    let use_sig = cfg.min_sig_digits.is_some() || cfg.max_sig_digits.is_some();
    let use_frac = cfg.min_frac_digits.is_some() || cfg.max_frac_digits.is_some();

    let (rdigits, mut rdec_pos, is_zero, min_frac_out, max_frac_out) = if use_sig && !use_frac {
        let min_s = cfg.min_sig_digits.unwrap_or(1) as usize;
        let max_s = cfg.max_sig_digits.unwrap_or(21) as usize;
        let (d, dp, z) = scaled.round_at_precision(max_s as i32, &cfg.rounding_mode, 1);
        // Minimum fraction digits required to reach min_s significant digits
        let min_f = if z {
            min_s.saturating_sub(1)
        } else {
            (min_s as i32 - dp).max(0) as usize
        };
        let max_f = if z {
            min_f
        } else {
            (max_s as i32 - dp).max(0) as usize
        };
        (d, dp, z, min_f, max_f)
    } else {
        let min_f = cfg.min_frac_digits.unwrap_or(0) as usize;
        let max_f = cfg.max_frac_digits.unwrap_or(3) as usize;
        let keep = scaled.dec_pos + max_f as i32;
        let (mut d, mut dp, mut z) =
            scaled.round_at_precision(keep, &cfg.rounding_mode, cfg.rounding_increment);
        // If roundingPriority is active with both sig & frac
        if use_sig && use_frac {
            let max_s = cfg.max_sig_digits.unwrap_or(21) as usize;
            let min_s = cfg.min_sig_digits.unwrap_or(1) as usize;
            let (sd, sdp, sz) = scaled.round_at_precision(max_s as i32, &cfg.rounding_mode, 1);
            // Compare rounding magnitudes BEFORE carry distortion (ECMA-402 FormatNumericToString):
            // frac rounding rounds at 10^(-max_f), sig rounding rounds at 10^(sdp - max_s)
            let frac_mag = -(max_f as i32);
            let sig_mag = if sz { 0 } else { sdp - max_s as i32 };
            let pick_sig = match cfg.rounding_priority.as_str() {
                "morePrecision" => sig_mag < frac_mag,
                "lessPrecision" => sig_mag > frac_mag,
                _ => false,
            };
            if pick_sig {
                d = sd;
                dp = sdp;
                z = sz;
                let sf = if z {
                    min_s.saturating_sub(1)
                } else {
                    (min_s as i32 - dp).max(0) as usize
                };
                let mf = if z {
                    sf
                } else {
                    (max_s as i32 - dp).max(0) as usize
                };
                return build_digit_strings(
                    &d,
                    dp,
                    z,
                    cfg.min_int_digits as usize,
                    sf,
                    mf,
                    &cfg.trailing_zero_display,
                    exponent,
                    compact_suffix,
                );
            }
        }
        // Re-check scientific/engineering carry (e.g. 9.999 -> 10.00 => 1.00E+1)
        if !z && (cfg.notation == "scientific" || cfg.notation == "engineering") {
            let limit = if cfg.notation == "engineering" { 3 } else { 1 };
            if dp > limit {
                if let Some(ref mut e) = exponent {
                    let shift = if cfg.notation == "engineering" { 3 } else { 1 };
                    *e += shift;
                    dp -= shift;
                }
            }
        }
        (d, dp, z, min_f, max_f)
    };

    // Re-check scientific carry for significant digits too
    if !is_zero && (cfg.notation == "scientific" || cfg.notation == "engineering") {
        let limit = if cfg.notation == "engineering" { 3 } else { 1 };
        if rdec_pos > limit {
            if let Some(ref mut e) = exponent {
                let shift = if cfg.notation == "engineering" { 3 } else { 1 };
                *e += shift;
                rdec_pos -= shift;
            }
        }
    }

    build_digit_strings(
        &rdigits,
        rdec_pos,
        is_zero,
        cfg.min_int_digits as usize,
        min_frac_out,
        max_frac_out,
        &cfg.trailing_zero_display,
        exponent,
        compact_suffix,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_digit_strings(
    digits: &[u8],
    dec_pos: i32,
    is_zero: bool,
    min_int: usize,
    min_frac: usize,
    max_frac: usize,
    trailing_zero_display: &str,
    exponent: Option<i32>,
    compact_suffix: Option<(&'static str, &'static str)>,
) -> FormattedRawDigits {
    let mut int_s = String::new();
    let mut frac_s = String::new();

    if is_zero || digits.is_empty() {
        for _ in 0..min_int.max(1) {
            int_s.push('0');
        }
        if trailing_zero_display != "stripIfInteger" {
            for _ in 0..min_frac {
                frac_s.push('0');
            }
        }
    } else if dec_pos <= 0 {
        for _ in 0..min_int.max(1) {
            int_s.push('0');
        }
        let leading_zeros = (-dec_pos) as usize;
        for _ in 0..leading_zeros {
            if frac_s.len() < max_frac {
                frac_s.push('0');
            }
        }
        for &d in digits {
            if frac_s.len() < max_frac {
                frac_s.push((b'0' + d) as char);
            }
        }
        while frac_s.len() < min_frac {
            frac_s.push('0');
        }
        if trailing_zero_display == "stripIfInteger" && frac_s.bytes().all(|b| b == b'0') {
            frac_s.clear();
        }
    } else {
        let int_len = dec_pos as usize;
        for i in 0..int_len {
            let d = *digits.get(i).unwrap_or(&0);
            int_s.push((b'0' + d) as char);
        }
        if int_s.len() < min_int {
            let pad = min_int - int_s.len();
            let mut padded = String::with_capacity(min_int);
            for _ in 0..pad {
                padded.push('0');
            }
            padded.push_str(&int_s);
            int_s = padded;
        }
        if int_len < digits.len() {
            for &d in &digits[int_len..] {
                if frac_s.len() < max_frac {
                    frac_s.push((b'0' + d) as char);
                }
            }
        }
        while frac_s.len() < min_frac {
            frac_s.push('0');
        }
        if trailing_zero_display == "stripIfInteger" && frac_s.bytes().all(|b| b == b'0') {
            frac_s.clear();
        }
    }

    // Check if rounded value is effectively zero
    let eff_zero = int_s.bytes().all(|b| b == b'0') && frac_s.bytes().all(|b| b == b'0');

    FormattedRawDigits {
        int_digits: int_s,
        frac_digits: frac_s,
        is_zero: eff_zero,
        exponent,
        compact_suffix,
    }
}

fn push_grouped_integer(
    parts: &mut Vec<FormatPart>,
    int_digits: &str,
    syms: NumberLocaleSymbols,
    use_grouping: &str,
    nu: &str,
) {
    let len = int_digits.len();
    let should_group = match use_grouping {
        "false" => false,
        "always" => len > 3,
        "min2" => len >= 5,
        // "auto"
        _ => len >= 3 + syms.min_group_digits,
    };
    if !should_group {
        parts.push(FormatPart::new("integer", transliterate_digits(int_digits, nu)));
        return;
    }

    // Split from right: first group size 3, then `secondary_group` (3, or 2 for en-IN/hi-IN)
    let mut split_points: Vec<usize> = Vec::new();
    let mut pos = len;
    if pos > 3 {
        pos -= 3;
        split_points.push(pos);
        let sec = syms.secondary_group.max(1);
        while pos > sec {
            pos -= sec;
            split_points.push(pos);
        }
    }
    split_points.reverse();

    let mut prev = 0;
    for sp in split_points {
        parts.push(FormatPart::new(
            "integer",
            transliterate_digits(&int_digits[prev..sp], nu),
        ));
        parts.push(FormatPart::new("group", syms.group));
        prev = sp;
    }
    parts.push(FormatPart::new(
        "integer",
        transliterate_digits(&int_digits[prev..], nu),
    ));
}

fn format_number_parts(val: &DecimalVal, cfg: &NumberFormatConfig) -> Vec<FormatPart> {
    let syms = number_symbols_for(&cfg.locale);
    let mut parts: Vec<FormatPart> = Vec::new();

    if val.special == SpecialNum::NaN {
        if cfg.sign_display == "always" {
            parts.push(FormatPart::new("plusSign", "+"));
        }
        let nan_txt = if lang_of(&cfg.locale) == "zh"
            && (matches!(region_of(&cfg.locale), Some("TW" | "HK" | "MO"))
                || cfg.locale.contains("Hant"))
        {
            "非數值"
        } else {
            "NaN"
        };
        parts.push(FormatPart::new("nan", nan_txt));
        return parts;
    }

    let raw = if val.special == SpecialNum::Finite {
        Some(format_raw_decimal(val, cfg))
    } else {
        None
    };

    let is_zero = raw.as_ref().is_some_and(|r| r.is_zero);
    let is_neg = val.neg;

    // Determine sign according to `signDisplay`
    let sign_kind: Option<&'static str> = match cfg.sign_display.as_str() {
        "never" => None,
        "always" => Some(if is_neg { "minusSign" } else { "plusSign" }),
        "exceptZero" => {
            if is_zero {
                None
            } else {
                Some(if is_neg { "minusSign" } else { "plusSign" })
            }
        }
        "negative" => {
            if is_neg && !is_zero {
                Some("minusSign")
            } else {
                None
            }
        }
        // "auto"
        _ => {
            if is_neg {
                Some("minusSign")
            } else {
                None
            }
        }
    };

    let accounting_neg =
        cfg.style == "currency" && cfg.currency_sign == "accounting" && sign_kind == Some("minusSign");

    let is_singular = raw
        .as_ref()
        .is_some_and(|r| r.int_digits == "1" && r.frac_digits.is_empty());

    let currency_info: Option<(String, bool, &'static str)> = if cfg.style == "currency" {
        let code = cfg.currency.as_deref().unwrap_or("USD");
        let text = currency_display_text(&cfg.locale, code, &cfg.currency_display, is_singular);
        if cfg.currency_display == "name" {
            // Currency name is always placed after the number with a space
            Some((text, false, " "))
        } else {
            let space = if cfg.currency_display == "code" {
                "\u{00A0}"
            } else {
                syms.currency_space
            };
            Some((text, syms.currency_prefix, space))
        }
    } else {
        None
    };

    if accounting_neg {
        parts.push(FormatPart::new("literal", "("));
    } else if let Some(sk) = sign_kind {
        let sym = if sk == "minusSign" { "-" } else { "+" };
        // Place sign before currency prefix when neg_before_currency (standard in en-US, pt-BR, etc.)
        if currency_info.as_ref().is_none_or(|(_, pref, _)| !*pref || syms.neg_before_currency) {
            parts.push(FormatPart::new(sk, sym));
        }
    }

    if let Some((ref ctext, true, space)) = currency_info {
        parts.push(FormatPart::new("currency", ctext.clone()));
        if !space.is_empty() {
            parts.push(FormatPart::new("literal", space));
        }
        if !accounting_neg && !syms.neg_before_currency {
            if let Some(sk) = sign_kind {
                let sym = if sk == "minusSign" { "-" } else { "+" };
                parts.push(FormatPart::new(sk, sym));
            }
        }
    }

    // Number body
    if val.special == SpecialNum::Infinity {
        parts.push(FormatPart::new("infinity", "∞"));
    } else if let Some(ref r) = raw {
        let effective_grouping = if cfg.notation == "scientific" || cfg.notation == "engineering" {
            "false"
        } else {
            cfg.use_grouping.as_str()
        };
        push_grouped_integer(
            &mut parts,
            &r.int_digits,
            syms,
            effective_grouping,
            &cfg.numbering_system,
        );
        if !r.frac_digits.is_empty() {
            parts.push(FormatPart::new("decimal", syms.decimal));
            parts.push(FormatPart::new(
                "fraction",
                transliterate_digits(&r.frac_digits, &cfg.numbering_system),
            ));
        }
        if let Some((sp, suf)) = r.compact_suffix {
            if !sp.is_empty() {
                parts.push(FormatPart::new("literal", sp));
            }
            parts.push(FormatPart::new("compact", suf));
        }
        if let Some(exp) = r.exponent {
            parts.push(FormatPart::new("exponentSeparator", "E"));
            if exp < 0 {
                parts.push(FormatPart::new("exponentMinusSign", "-"));
            }
            parts.push(FormatPart::new(
                "exponentInteger",
                transliterate_digits(&exp.abs().to_string(), &cfg.numbering_system),
            ));
        }
    }

    // Suffixes: percent, unit, or postfix currency
    if cfg.style == "percent" {
        if !syms.percent_space.is_empty() {
            parts.push(FormatPart::new("literal", syms.percent_space));
        }
        parts.push(FormatPart::new("percentSign", "%"));
    } else if cfg.style == "unit" {
        if let Some(ref u) = cfg.unit {
            let (ulbl, needs_sp) = format_unit_label(&cfg.locale, u, &cfg.unit_display, is_singular);
            if needs_sp {
                parts.push(FormatPart::new("literal", " "));
            }
            parts.push(FormatPart::new("unit", ulbl));
        }
    } else if let Some((ref ctext, false, space)) = currency_info {
        if !space.is_empty() {
            parts.push(FormatPart::new("literal", space));
        }
        parts.push(FormatPart::new("currency", ctext.clone()));
    }

    if accounting_neg {
        parts.push(FormatPart::new("literal", ")"));
    }

    parts
}

fn concat_parts(parts: &[FormatPart]) -> String {
    let cap: usize = parts.iter().map(|p| p.value.len()).sum();
    let mut out = String::with_capacity(cap);
    for p in parts {
        out.push_str(&p.value);
    }
    out
}

fn format_number_range_parts(
    a: &DecimalVal,
    b: &DecimalVal,
    cfg: &NumberFormatConfig,
) -> Vec<FormatPart> {
    let mut pa = format_number_parts(a, cfg);
    let mut pb = format_number_parts(b, cfg);
    let sa = concat_parts(&pa);
    let sb = concat_parts(&pb);
    if sa == sb {
        // Approximately equal: insert `~` before first non-sign / start
        let mut out = Vec::with_capacity(pa.len() + 1);
        out.push(FormatPart {
            kind: "approximatelySign",
            value: "~".to_owned(),
            source: Some("shared"),
            unit: None,
        });
        for mut p in pa {
            p.source = Some("shared");
            out.push(p);
        }
        return out;
    }
    let mut out = Vec::with_capacity(pa.len() + pb.len() + 1);
    for p in &mut pa {
        p.source = Some("startRange");
    }
    out.extend(pa);
    out.push(FormatPart {
        kind: "literal",
        value: " \u{2013} ".to_owned(),
        source: Some("shared"),
        unit: None,
    });
    for p in &mut pb {
        p.source = Some("endRange");
    }
    out.extend(pb);
    out
}

// ============================================================================
// Module 4: IANA Time Zone / DST Engine & `Intl.DateTimeFormat` Core
// ============================================================================

/// Howard Hinnant civil-to-days algorithm (days since 1970-01-01).
fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y - era * 400; // [0, 399]
    let m = month;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + day - 1; // [0, 365]
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy; // [0, 146096]
    era * 146097 + doe - 719468
}

/// Howard Hinnant days-to-civil algorithm: returns `(year, month 1..=12, day 1..=31)`.
fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    (year, m, d)
}

fn is_leap_year(year: i64) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

fn days_in_month(year: i64, month: i64) -> i64 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => if is_leap_year(year) { 29 } else { 28 },
        _ => 30,
    }
}

/// Weekday for `(year, month 1..=12, day 1..=31)`: 0 = Sunday .. 6 = Saturday.
fn weekday_of(year: i64, month: i64, day: i64) -> i64 {
    (days_from_civil(year, month, day) + 4).rem_euclid(7)
}

/// Day-of-month (1..=31) of the `n`-th (1-based) `target_dow` (0=Sun..6=Sat) in `(year, month)`.
fn nth_weekday_of_month(year: i64, month: i64, target_dow: i64, n: i64) -> i64 {
    let first_dow = weekday_of(year, month, 1);
    let diff = (target_dow - first_dow).rem_euclid(7);
    1 + diff + (n - 1) * 7
}

/// Day-of-month (1..=31) of the last `target_dow` (0=Sun..6=Sat) in `(year, month)`.
fn last_weekday_of_month(year: i64, month: i64, target_dow: i64) -> i64 {
    let last_day = days_in_month(year, month);
    let last_dow = weekday_of(year, month, last_day);
    let diff = (last_dow - target_dow).rem_euclid(7);
    last_day - diff
}

fn make_utc_ms(year: i64, month: i64, day: i64, hour: i64, min: i64, sec: i64) -> i64 {
    let days = days_from_civil(year, month, day);
    days * 86_400_000 + hour * 3_600_000 + min * 60_000 + sec * 1_000
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DstRule {
    None,
    UsCanada,  // 2nd Sun Mar 02:00 local -> 1st Sun Nov 02:00 local (since 2007)
    Europe,    // Last Sun Mar 01:00 UTC -> Last Sun Oct 01:00 UTC
    Australia, // 1st Sun Oct 02:00 std -> 1st Sun Apr 03:00 dst
    NewZealand, // Last Sun Sep 02:00 std -> 1st Sun Apr 03:00 dst
}

#[derive(Debug, Clone, Copy)]
struct TzEntry {
    iana: &'static str,
    std_offset_min: i32,
    dst_offset_min: i32,
    rule: DstRule,
    std_short_en: &'static str,
    dst_short_en: &'static str,
    std_short_local: &'static str,
    std_long_en: &'static str,
    dst_long_en: &'static str,
    std_long_pt: &'static str,
}

const IANA_TIMEZONES: &[TzEntry] = &[
    TzEntry { iana: "Africa/Abidjan", std_offset_min: 0, dst_offset_min: 0, rule: DstRule::None, std_short_en: "GMT", dst_short_en: "GMT", std_short_local: "GMT", std_long_en: "Greenwich Mean Time", dst_long_en: "Greenwich Mean Time", std_long_pt: "Horário do Meridiano de Greenwich" },
    TzEntry { iana: "Africa/Cairo", std_offset_min: 120, dst_offset_min: 180, rule: DstRule::None, std_short_en: "EET", dst_short_en: "EEST", std_short_local: "EET", std_long_en: "Eastern European Standard Time", dst_long_en: "Eastern European Summer Time", std_long_pt: "Horário Padrão do Leste Europeu" },
    TzEntry { iana: "Africa/Johannesburg", std_offset_min: 120, dst_offset_min: 120, rule: DstRule::None, std_short_en: "SAST", dst_short_en: "SAST", std_short_local: "SAST", std_long_en: "South Africa Standard Time", dst_long_en: "South Africa Standard Time", std_long_pt: "Horário da África do Sul" },
    TzEntry { iana: "Africa/Lagos", std_offset_min: 60, dst_offset_min: 60, rule: DstRule::None, std_short_en: "WAT", dst_short_en: "WAT", std_short_local: "WAT", std_long_en: "West Africa Standard Time", dst_long_en: "West Africa Standard Time", std_long_pt: "Horário Padrão da África Ocidental" },
    TzEntry { iana: "America/Anchorage", std_offset_min: -540, dst_offset_min: -480, rule: DstRule::UsCanada, std_short_en: "AKST", dst_short_en: "AKDT", std_short_local: "AKST", std_long_en: "Alaska Standard Time", dst_long_en: "Alaska Daylight Time", std_long_pt: "Horário Padrão do Alasca" },
    TzEntry { iana: "America/Argentina/Buenos_Aires", std_offset_min: -180, dst_offset_min: -180, rule: DstRule::None, std_short_en: "GMT-3", dst_short_en: "GMT-3", std_short_local: "ART", std_long_en: "Argentina Standard Time", dst_long_en: "Argentina Standard Time", std_long_pt: "Horário Padrão da Argentina" },
    TzEntry { iana: "America/Bahia", std_offset_min: -180, dst_offset_min: -180, rule: DstRule::None, std_short_en: "GMT-3", dst_short_en: "GMT-3", std_short_local: "BRT", std_long_en: "Brasilia Standard Time", dst_long_en: "Brasilia Standard Time", std_long_pt: "Horário Padrão de Brasília" },
    TzEntry { iana: "America/Belem", std_offset_min: -180, dst_offset_min: -180, rule: DstRule::None, std_short_en: "GMT-3", dst_short_en: "GMT-3", std_short_local: "BRT", std_long_en: "Brasilia Standard Time", dst_long_en: "Brasilia Standard Time", std_long_pt: "Horário Padrão de Brasília" },
    TzEntry { iana: "America/Bogota", std_offset_min: -300, dst_offset_min: -300, rule: DstRule::None, std_short_en: "GMT-5", dst_short_en: "GMT-5", std_short_local: "COT", std_long_en: "Colombia Standard Time", dst_long_en: "Colombia Standard Time", std_long_pt: "Horário Padrão da Colômbia" },
    TzEntry { iana: "America/Caracas", std_offset_min: -240, dst_offset_min: -240, rule: DstRule::None, std_short_en: "GMT-4", dst_short_en: "GMT-4", std_short_local: "VET", std_long_en: "Venezuela Time", dst_long_en: "Venezuela Time", std_long_pt: "Horário da Venezuela" },
    TzEntry { iana: "America/Chicago", std_offset_min: -360, dst_offset_min: -300, rule: DstRule::UsCanada, std_short_en: "CST", dst_short_en: "CDT", std_short_local: "CST", std_long_en: "Central Standard Time", dst_long_en: "Central Daylight Time", std_long_pt: "Horário Padrão Central" },
    TzEntry { iana: "America/Cuiaba", std_offset_min: -240, dst_offset_min: -240, rule: DstRule::None, std_short_en: "GMT-4", dst_short_en: "GMT-4", std_short_local: "AMT", std_long_en: "Amazon Standard Time", dst_long_en: "Amazon Standard Time", std_long_pt: "Horário Padrão do Amazonas" },
    TzEntry { iana: "America/Denver", std_offset_min: -420, dst_offset_min: -360, rule: DstRule::UsCanada, std_short_en: "MST", dst_short_en: "MDT", std_short_local: "MST", std_long_en: "Mountain Standard Time", dst_long_en: "Mountain Daylight Time", std_long_pt: "Horário Padrão das Montanhas" },
    TzEntry { iana: "America/Fortaleza", std_offset_min: -180, dst_offset_min: -180, rule: DstRule::None, std_short_en: "GMT-3", dst_short_en: "GMT-3", std_short_local: "BRT", std_long_en: "Brasilia Standard Time", dst_long_en: "Brasilia Standard Time", std_long_pt: "Horário Padrão de Brasília" },
    TzEntry { iana: "America/Halifax", std_offset_min: -240, dst_offset_min: -180, rule: DstRule::UsCanada, std_short_en: "AST", dst_short_en: "ADT", std_short_local: "AST", std_long_en: "Atlantic Standard Time", dst_long_en: "Atlantic Daylight Time", std_long_pt: "Horário Padrão do Atlântico" },
    TzEntry { iana: "America/Lima", std_offset_min: -300, dst_offset_min: -300, rule: DstRule::None, std_short_en: "GMT-5", dst_short_en: "GMT-5", std_short_local: "PET", std_long_en: "Peru Standard Time", dst_long_en: "Peru Standard Time", std_long_pt: "Horário Padrão do Peru" },
    TzEntry { iana: "America/Los_Angeles", std_offset_min: -480, dst_offset_min: -420, rule: DstRule::UsCanada, std_short_en: "PST", dst_short_en: "PDT", std_short_local: "PST", std_long_en: "Pacific Standard Time", dst_long_en: "Pacific Daylight Time", std_long_pt: "Horário Padrão do Pacífico" },
    TzEntry { iana: "America/Manaus", std_offset_min: -240, dst_offset_min: -240, rule: DstRule::None, std_short_en: "GMT-4", dst_short_en: "GMT-4", std_short_local: "AMT", std_long_en: "Amazon Standard Time", dst_long_en: "Amazon Standard Time", std_long_pt: "Horário Padrão do Amazonas" },
    TzEntry { iana: "America/Mexico_City", std_offset_min: -360, dst_offset_min: -360, rule: DstRule::None, std_short_en: "CST", dst_short_en: "CST", std_short_local: "CST", std_long_en: "Central Standard Time", dst_long_en: "Central Standard Time", std_long_pt: "Horário Padrão Central" },
    TzEntry { iana: "America/Montevideo", std_offset_min: -180, dst_offset_min: -180, rule: DstRule::None, std_short_en: "GMT-3", dst_short_en: "GMT-3", std_short_local: "UYT", std_long_en: "Uruguay Standard Time", dst_long_en: "Uruguay Standard Time", std_long_pt: "Horário Padrão do Uruguai" },
    TzEntry { iana: "America/New_York", std_offset_min: -300, dst_offset_min: -240, rule: DstRule::UsCanada, std_short_en: "EST", dst_short_en: "EDT", std_short_local: "EST", std_long_en: "Eastern Standard Time", dst_long_en: "Eastern Daylight Time", std_long_pt: "Horário Padrão do Leste" },
    TzEntry { iana: "America/Noronha", std_offset_min: -120, dst_offset_min: -120, rule: DstRule::None, std_short_en: "GMT-2", dst_short_en: "GMT-2", std_short_local: "FNT", std_long_en: "Fernando de Noronha Standard Time", dst_long_en: "Fernando de Noronha Standard Time", std_long_pt: "Horário Padrão de Fernando de Noronha" },
    TzEntry { iana: "America/Phoenix", std_offset_min: -420, dst_offset_min: -420, rule: DstRule::None, std_short_en: "MST", dst_short_en: "MST", std_short_local: "MST", std_long_en: "Mountain Standard Time", dst_long_en: "Mountain Standard Time", std_long_pt: "Horário Padrão das Montanhas" },
    TzEntry { iana: "America/Recife", std_offset_min: -180, dst_offset_min: -180, rule: DstRule::None, std_short_en: "GMT-3", dst_short_en: "GMT-3", std_short_local: "BRT", std_long_en: "Brasilia Standard Time", dst_long_en: "Brasilia Standard Time", std_long_pt: "Horário Padrão de Brasília" },
    TzEntry { iana: "America/Rio_Branco", std_offset_min: -300, dst_offset_min: -300, rule: DstRule::None, std_short_en: "GMT-5", dst_short_en: "GMT-5", std_short_local: "ACT", std_long_en: "Acre Standard Time", dst_long_en: "Acre Standard Time", std_long_pt: "Horário Padrão do Acre" },
    TzEntry { iana: "America/Santiago", std_offset_min: -240, dst_offset_min: -180, rule: DstRule::None, std_short_en: "GMT-4", dst_short_en: "GMT-3", std_short_local: "CLT", std_long_en: "Chile Standard Time", dst_long_en: "Chile Summer Time", std_long_pt: "Horário Padrão do Chile" },
    TzEntry { iana: "America/Sao_Paulo", std_offset_min: -180, dst_offset_min: -180, rule: DstRule::None, std_short_en: "GMT-3", dst_short_en: "GMT-3", std_short_local: "BRT", std_long_en: "Brasilia Standard Time", dst_long_en: "Brasilia Standard Time", std_long_pt: "Horário Padrão de Brasília" },
    TzEntry { iana: "America/Toronto", std_offset_min: -300, dst_offset_min: -240, rule: DstRule::UsCanada, std_short_en: "EST", dst_short_en: "EDT", std_short_local: "EST", std_long_en: "Eastern Standard Time", dst_long_en: "Eastern Daylight Time", std_long_pt: "Horário Padrão do Leste" },
    TzEntry { iana: "America/Vancouver", std_offset_min: -480, dst_offset_min: -420, rule: DstRule::UsCanada, std_short_en: "PST", dst_short_en: "PDT", std_short_local: "PST", std_long_en: "Pacific Standard Time", dst_long_en: "Pacific Daylight Time", std_long_pt: "Horário Padrão do Pacífico" },
    TzEntry { iana: "Asia/Bangkok", std_offset_min: 420, dst_offset_min: 420, rule: DstRule::None, std_short_en: "GMT+7", dst_short_en: "GMT+7", std_short_local: "ICT", std_long_en: "Indochina Time", dst_long_en: "Indochina Time", std_long_pt: "Horário da Indochina" },
    TzEntry { iana: "Asia/Dubai", std_offset_min: 240, dst_offset_min: 240, rule: DstRule::None, std_short_en: "GMT+4", dst_short_en: "GMT+4", std_short_local: "GST", std_long_en: "Gulf Standard Time", dst_long_en: "Gulf Standard Time", std_long_pt: "Horário do Golfo" },
    TzEntry { iana: "Asia/Hong_Kong", std_offset_min: 480, dst_offset_min: 480, rule: DstRule::None, std_short_en: "GMT+8", dst_short_en: "GMT+8", std_short_local: "HKT", std_long_en: "Hong Kong Standard Time", dst_long_en: "Hong Kong Standard Time", std_long_pt: "Horário Padrão de Hong Kong" },
    TzEntry { iana: "Asia/Jakarta", std_offset_min: 420, dst_offset_min: 420, rule: DstRule::None, std_short_en: "GMT+7", dst_short_en: "GMT+7", std_short_local: "WIB", std_long_en: "Western Indonesia Time", dst_long_en: "Western Indonesia Time", std_long_pt: "Horário da Indonésia Ocidental" },
    TzEntry { iana: "Asia/Kolkata", std_offset_min: 330, dst_offset_min: 330, rule: DstRule::None, std_short_en: "GMT+5:30", dst_short_en: "GMT+5:30", std_short_local: "IST", std_long_en: "India Standard Time", dst_long_en: "India Standard Time", std_long_pt: "Horário Padrão da Índia" },
    TzEntry { iana: "Asia/Seoul", std_offset_min: 540, dst_offset_min: 540, rule: DstRule::None, std_short_en: "GMT+9", dst_short_en: "GMT+9", std_short_local: "KST", std_long_en: "Korean Standard Time", dst_long_en: "Korean Standard Time", std_long_pt: "Horário Padrão da Coreia" },
    TzEntry { iana: "Asia/Shanghai", std_offset_min: 480, dst_offset_min: 480, rule: DstRule::None, std_short_en: "GMT+8", dst_short_en: "GMT+8", std_short_local: "CST", std_long_en: "China Standard Time", dst_long_en: "China Standard Time", std_long_pt: "Horário Padrão da China" },
    TzEntry { iana: "Asia/Singapore", std_offset_min: 480, dst_offset_min: 480, rule: DstRule::None, std_short_en: "GMT+8", dst_short_en: "GMT+8", std_short_local: "SGT", std_long_en: "Singapore Standard Time", dst_long_en: "Singapore Standard Time", std_long_pt: "Horário Padrão de Singapura" },
    TzEntry { iana: "Asia/Taipei", std_offset_min: 480, dst_offset_min: 480, rule: DstRule::None, std_short_en: "GMT+8", dst_short_en: "GMT+8", std_short_local: "CST", std_long_en: "Taipei Standard Time", dst_long_en: "Taipei Standard Time", std_long_pt: "Horário Padrão de Taipei" },
    TzEntry { iana: "Asia/Tokyo", std_offset_min: 540, dst_offset_min: 540, rule: DstRule::None, std_short_en: "GMT+9", dst_short_en: "GMT+9", std_short_local: "JST", std_long_en: "Japan Standard Time", dst_long_en: "Japan Standard Time", std_long_pt: "Horário Padrão do Japão" },
    TzEntry { iana: "Australia/Brisbane", std_offset_min: 600, dst_offset_min: 600, rule: DstRule::None, std_short_en: "GMT+10", dst_short_en: "GMT+10", std_short_local: "AEST", std_long_en: "Australian Eastern Standard Time", dst_long_en: "Australian Eastern Standard Time", std_long_pt: "Horário Padrão do Leste da Austrália" },
    TzEntry { iana: "Australia/Melbourne", std_offset_min: 600, dst_offset_min: 660, rule: DstRule::Australia, std_short_en: "GMT+10", dst_short_en: "GMT+11", std_short_local: "AEST", std_long_en: "Australian Eastern Standard Time", dst_long_en: "Australian Eastern Daylight Time", std_long_pt: "Horário Padrão do Leste da Austrália" },
    TzEntry { iana: "Australia/Perth", std_offset_min: 480, dst_offset_min: 480, rule: DstRule::None, std_short_en: "GMT+8", dst_short_en: "GMT+8", std_short_local: "AWST", std_long_en: "Australian Western Standard Time", dst_long_en: "Australian Western Standard Time", std_long_pt: "Horário Padrão do Oeste da Austrália" },
    TzEntry { iana: "Australia/Sydney", std_offset_min: 600, dst_offset_min: 660, rule: DstRule::Australia, std_short_en: "GMT+10", dst_short_en: "GMT+11", std_short_local: "AEST", std_long_en: "Australian Eastern Standard Time", dst_long_en: "Australian Eastern Daylight Time", std_long_pt: "Horário Padrão do Leste da Austrália" },
    TzEntry { iana: "Europe/Amsterdam", std_offset_min: 60, dst_offset_min: 120, rule: DstRule::Europe, std_short_en: "GMT+1", dst_short_en: "GMT+2", std_short_local: "CET", std_long_en: "Central European Standard Time", dst_long_en: "Central European Summer Time", std_long_pt: "Horário Padrão da Europa Central" },
    TzEntry { iana: "Europe/Athens", std_offset_min: 120, dst_offset_min: 180, rule: DstRule::Europe, std_short_en: "GMT+2", dst_short_en: "GMT+3", std_short_local: "EET", std_long_en: "Eastern European Standard Time", dst_long_en: "Eastern European Summer Time", std_long_pt: "Horário Padrão do Leste Europeu" },
    TzEntry { iana: "Europe/Berlin", std_offset_min: 60, dst_offset_min: 120, rule: DstRule::Europe, std_short_en: "GMT+1", dst_short_en: "GMT+2", std_short_local: "CET", std_long_en: "Central European Standard Time", dst_long_en: "Central European Summer Time", std_long_pt: "Horário Padrão da Europa Central" },
    TzEntry { iana: "Europe/Bratislava", std_offset_min: 60, dst_offset_min: 120, rule: DstRule::Europe, std_short_en: "GMT+1", dst_short_en: "GMT+2", std_short_local: "CET", std_long_en: "Central European Standard Time", dst_long_en: "Central European Summer Time", std_long_pt: "Horário Padrão da Europa Central" },
    TzEntry { iana: "Europe/Brussels", std_offset_min: 60, dst_offset_min: 120, rule: DstRule::Europe, std_short_en: "GMT+1", dst_short_en: "GMT+2", std_short_local: "CET", std_long_en: "Central European Standard Time", dst_long_en: "Central European Summer Time", std_long_pt: "Horário Padrão da Europa Central" },
    TzEntry { iana: "Europe/Bucharest", std_offset_min: 120, dst_offset_min: 180, rule: DstRule::Europe, std_short_en: "GMT+2", dst_short_en: "GMT+3", std_short_local: "EET", std_long_en: "Eastern European Standard Time", dst_long_en: "Eastern European Summer Time", std_long_pt: "Horário Padrão do Leste Europeu" },
    TzEntry { iana: "Europe/Copenhagen", std_offset_min: 60, dst_offset_min: 120, rule: DstRule::Europe, std_short_en: "GMT+1", dst_short_en: "GMT+2", std_short_local: "CET", std_long_en: "Central European Standard Time", dst_long_en: "Central European Summer Time", std_long_pt: "Horário Padrão da Europa Central" },
    TzEntry { iana: "Europe/Dublin", std_offset_min: 0, dst_offset_min: 60, rule: DstRule::Europe, std_short_en: "GMT", dst_short_en: "GMT+1", std_short_local: "GMT", std_long_en: "Greenwich Mean Time", dst_long_en: "Irish Standard Time", std_long_pt: "Horário do Meridiano de Greenwich" },
    TzEntry { iana: "Europe/Helsinki", std_offset_min: 120, dst_offset_min: 180, rule: DstRule::Europe, std_short_en: "GMT+2", dst_short_en: "GMT+3", std_short_local: "EET", std_long_en: "Eastern European Standard Time", dst_long_en: "Eastern European Summer Time", std_long_pt: "Horário Padrão do Leste Europeu" },
    TzEntry { iana: "Europe/Istanbul", std_offset_min: 180, dst_offset_min: 180, rule: DstRule::None, std_short_en: "GMT+3", dst_short_en: "GMT+3", std_short_local: "TRT", std_long_en: "GMT+03:00", dst_long_en: "GMT+03:00", std_long_pt: "Horário da Turquia" },
    TzEntry { iana: "Europe/Kyiv", std_offset_min: 120, dst_offset_min: 180, rule: DstRule::Europe, std_short_en: "GMT+2", dst_short_en: "GMT+3", std_short_local: "EET", std_long_en: "Eastern European Standard Time", dst_long_en: "Eastern European Summer Time", std_long_pt: "Horário Padrão do Leste Europeu" },
    TzEntry { iana: "Europe/Lisbon", std_offset_min: 0, dst_offset_min: 60, rule: DstRule::Europe, std_short_en: "GMT", dst_short_en: "GMT+1", std_short_local: "WET", std_long_en: "Western European Standard Time", dst_long_en: "Western European Summer Time", std_long_pt: "Horário Padrão da Europa Ocidental" },
    TzEntry { iana: "Europe/London", std_offset_min: 0, dst_offset_min: 60, rule: DstRule::Europe, std_short_en: "GMT", dst_short_en: "GMT+1", std_short_local: "GMT", std_long_en: "Greenwich Mean Time", dst_long_en: "British Summer Time", std_long_pt: "Horário do Meridiano de Greenwich" },
    TzEntry { iana: "Europe/Madrid", std_offset_min: 60, dst_offset_min: 120, rule: DstRule::Europe, std_short_en: "GMT+1", dst_short_en: "GMT+2", std_short_local: "CET", std_long_en: "Central European Standard Time", dst_long_en: "Central European Summer Time", std_long_pt: "Horário Padrão da Europa Central" },
    TzEntry { iana: "Europe/Moscow", std_offset_min: 180, dst_offset_min: 180, rule: DstRule::None, std_short_en: "GMT+3", dst_short_en: "GMT+3", std_short_local: "MSK", std_long_en: "Moscow Standard Time", dst_long_en: "Moscow Standard Time", std_long_pt: "Horário Padrão de Moscou" },
    TzEntry { iana: "Europe/Oslo", std_offset_min: 60, dst_offset_min: 120, rule: DstRule::Europe, std_short_en: "GMT+1", dst_short_en: "GMT+2", std_short_local: "CET", std_long_en: "Central European Standard Time", dst_long_en: "Central European Summer Time", std_long_pt: "Horário Padrão da Europa Central" },
    TzEntry { iana: "Europe/Paris", std_offset_min: 60, dst_offset_min: 120, rule: DstRule::Europe, std_short_en: "GMT+1", dst_short_en: "GMT+2", std_short_local: "CET", std_long_en: "Central European Standard Time", dst_long_en: "Central European Summer Time", std_long_pt: "Horário Padrão da Europa Central" },
    TzEntry { iana: "Europe/Prague", std_offset_min: 60, dst_offset_min: 120, rule: DstRule::Europe, std_short_en: "GMT+1", dst_short_en: "GMT+2", std_short_local: "CET", std_long_en: "Central European Standard Time", dst_long_en: "Central European Summer Time", std_long_pt: "Horário Padrão da Europa Central" },
    TzEntry { iana: "Europe/Rome", std_offset_min: 60, dst_offset_min: 120, rule: DstRule::Europe, std_short_en: "GMT+1", dst_short_en: "GMT+2", std_short_local: "CET", std_long_en: "Central European Standard Time", dst_long_en: "Central European Summer Time", std_long_pt: "Horário Padrão da Europa Central" },
    TzEntry { iana: "Europe/Stockholm", std_offset_min: 60, dst_offset_min: 120, rule: DstRule::Europe, std_short_en: "GMT+1", dst_short_en: "GMT+2", std_short_local: "CET", std_long_en: "Central European Standard Time", dst_long_en: "Central European Summer Time", std_long_pt: "Horário Padrão da Europa Central" },
    TzEntry { iana: "Europe/Vienna", std_offset_min: 60, dst_offset_min: 120, rule: DstRule::Europe, std_short_en: "GMT+1", dst_short_en: "GMT+2", std_short_local: "CET", std_long_en: "Central European Standard Time", dst_long_en: "Central European Summer Time", std_long_pt: "Horário Padrão da Europa Central" },
    TzEntry { iana: "Europe/Warsaw", std_offset_min: 60, dst_offset_min: 120, rule: DstRule::Europe, std_short_en: "GMT+1", dst_short_en: "GMT+2", std_short_local: "CET", std_long_en: "Central European Standard Time", dst_long_en: "Central European Summer Time", std_long_pt: "Horário Padrão da Europa Central" },
    TzEntry { iana: "Europe/Zurich", std_offset_min: 60, dst_offset_min: 120, rule: DstRule::Europe, std_short_en: "GMT+1", dst_short_en: "GMT+2", std_short_local: "CET", std_long_en: "Central European Standard Time", dst_long_en: "Central European Summer Time", std_long_pt: "Horário Padrão da Europa Central" },
    TzEntry { iana: "Pacific/Apia", std_offset_min: 780, dst_offset_min: 780, rule: DstRule::None, std_short_en: "GMT+13", dst_short_en: "GMT+13", std_short_local: "WSST", std_long_en: "Apia Standard Time", dst_long_en: "Apia Standard Time", std_long_pt: "Horário Padrão de Apia" },
    TzEntry { iana: "Pacific/Auckland", std_offset_min: 720, dst_offset_min: 780, rule: DstRule::NewZealand, std_short_en: "GMT+12", dst_short_en: "GMT+13", std_short_local: "NZST", std_long_en: "New Zealand Standard Time", dst_long_en: "New Zealand Daylight Time", std_long_pt: "Horário Padrão da Nova Zelândia" },
    TzEntry { iana: "Pacific/Honolulu", std_offset_min: -600, dst_offset_min: -600, rule: DstRule::None, std_short_en: "HST", dst_short_en: "HST", std_short_local: "HST", std_long_en: "Hawaii-Aleutian Standard Time", dst_long_en: "Hawaii-Aleutian Standard Time", std_long_pt: "Horário Padrão do Havaí e Ilhas Aleutas" },
    TzEntry { iana: "UTC", std_offset_min: 0, dst_offset_min: 0, rule: DstRule::None, std_short_en: "UTC", dst_short_en: "UTC", std_short_local: "UTC", std_long_en: "Coordinated Universal Time", dst_long_en: "Coordinated Universal Time", std_long_pt: "Horário Universal Coordenado" },
];

fn lookup_tz_entry(canonical_tz: &str) -> Option<&'static TzEntry> {
    IANA_TIMEZONES
        .binary_search_by(|e| e.iana.cmp(canonical_tz))
        .ok()
        .map(|i| &IANA_TIMEZONES[i])
}

/// Parse & canonicalize a `timeZone` option string (`UTC`, IANA name, `Etc/GMT±N`, or `±HH:MM`).
fn canonicalize_timezone(input: &str) -> Result<String, &'static str> {
    if input.is_empty() || !input.is_ascii() {
        return Err("Invalid time zone specified");
    }
    let lower = input.to_ascii_lowercase();
    // Common UTC / GMT aliases
    match lower.as_str() {
        "utc" | "etc/utc" | "etc/gmt" | "gmt" | "etc/gmt+0" | "etc/gmt-0" | "etc/gmt0"
        | "etc/uct" | "etc/universal" | "etc/zulu" | "gmt+0" | "gmt-0" | "gmt0" | "greenwich"
        | "uct" | "universal" | "zulu" => return Ok("UTC".to_owned()),
        "us/eastern" => return Ok("America/New_York".to_owned()),
        "us/central" => return Ok("America/Chicago".to_owned()),
        "us/mountain" => return Ok("America/Denver".to_owned()),
        "us/pacific" => return Ok("America/Los_Angeles".to_owned()),
        "us/arizona" => return Ok("America/Phoenix".to_owned()),
        "us/hawaii" => return Ok("Pacific/Honolulu".to_owned()),
        "us/alaska" => return Ok("America/Anchorage".to_owned()),
        "brazil/east" => return Ok("America/Sao_Paulo".to_owned()),
        "brazil/west" => return Ok("America/Manaus".to_owned()),
        "brazil/acre" => return Ok("America/Rio_Branco".to_owned()),
        "brazil/denoronha" => return Ok("America/Noronha".to_owned()),
        "america/buenos_aires" => return Ok("America/Argentina/Buenos_Aires".to_owned()),
        "asia/calcutta" => return Ok("Asia/Kolkata".to_owned()),
        "europe/kiev" => return Ok("Europe/Kyiv".to_owned()),
        "asia/saigon" => return Ok("Asia/Bangkok".to_owned()),
        "hongkong" => return Ok("Asia/Hong_Kong".to_owned()),
        "japan" => return Ok("Asia/Tokyo".to_owned()),
        "singapore" => return Ok("Asia/Singapore".to_owned()),
        "gb" | "gb-eire" => return Ok("Europe/London".to_owned()),
        "australia/canberra" => return Ok("Australia/Sydney".to_owned()),
        _ => {}
    }

    // `Etc/GMT+N` (1..=12) or `Etc/GMT-N` (1..=14)
    if let Some(rest) = lower.strip_prefix("etc/gmt") {
        if let Some(sign) = rest.bytes().next() {
            if sign == b'+' || sign == b'-' {
                let num_s = &rest[1..];
                if !num_s.is_empty() && num_s.bytes().all(|b| b.is_ascii_digit()) {
                    if let Ok(n) = num_s.parse::<u32>() {
                        if n == 0 && num_s.len() == 1 {
                            return Ok("UTC".to_owned());
                        }
                        if (sign == b'+' && (1..=12).contains(&n))
                            || (sign == b'-' && (1..=14).contains(&n))
                        {
                            if !num_s.starts_with('0') {
                                return Ok(format!("Etc/GMT{}{n}", sign as char));
                            }
                        }
                    }
                }
            }
        }
        return Err("Invalid Etc/GMT time zone");
    }

    // Fixed numeric offset: `+HH:MM`, `-HH:MM`, `+HHMM`, `-HHMM`, `+HH`, `-HH`
    if matches!(input.as_bytes()[0], b'+' | b'-') {
        let sign = input.as_bytes()[0] as char;
        let rest = &input[1..];
        let (hh_s, mm_s) = if let Some((h, m)) = rest.split_once(':') {
            if h.len() != 2 || m.len() != 2 {
                return Err("Invalid offset time zone");
            }
            (h, m)
        } else if rest.len() == 4 {
            (&rest[..2], &rest[2..])
        } else if rest.len() == 2 {
            (rest, "00")
        } else {
            return Err("Invalid offset time zone");
        };
        if !is_ascii_digit(hh_s) || !is_ascii_digit(mm_s) {
            return Err("Invalid offset time zone");
        }
        let hh: u32 = hh_s.parse().map_err(|_| "Invalid offset time zone")?;
        let mm: u32 = mm_s.parse().map_err(|_| "Invalid offset time zone")?;
        if hh > 23 || mm > 59 {
            return Err("Offset time zone out of range");
        }
        // Normalize `-00:00` -> `+00:00` per ECMA-402
        let norm_sign = if hh == 0 && mm == 0 { '+' } else { sign };
        return Ok(format!("{norm_sign}{hh:02}:{mm:02}"));
    }

    // Case-insensitive search in known IANA table
    for e in IANA_TIMEZONES {
        if e.iana.eq_ignore_ascii_case(input) {
            return Ok(e.iana.to_owned());
        }
    }

    Err("Invalid time zone specified")
}

/// Resolve UTC offset in minutes and whether DST is active for `canonical_tz` at `utc_ms`.
fn tz_offset_and_dst(canonical_tz: &str, utc_ms: i64) -> (i32, bool, Option<&'static TzEntry>) {
    if canonical_tz == "UTC" {
        return (0, false, lookup_tz_entry("UTC"));
    }
    if let Some(rest) = canonical_tz.strip_prefix("Etc/GMT") {
        let sign = rest.as_bytes()[0];
        let hours: i32 = rest[1..].parse().unwrap_or(0);
        // POSIX inverted sign: `Etc/GMT+3` == UTC-3, `Etc/GMT-3` == UTC+3
        let offset = if sign == b'+' { -hours * 60 } else { hours * 60 };
        return (offset, false, None);
    }
    if matches!(canonical_tz.as_bytes()[0], b'+' | b'-') {
        let sign = if canonical_tz.as_bytes()[0] == b'-' { -1 } else { 1 };
        let hh: i32 = canonical_tz[1..3].parse().unwrap_or(0);
        let mm: i32 = canonical_tz[4..6].parse().unwrap_or(0);
        return (sign * (hh * 60 + mm), false, None);
    }
    if let Some(entry) = lookup_tz_entry(canonical_tz) {
        if entry.rule == DstRule::None || entry.std_offset_min == entry.dst_offset_min {
            return (entry.std_offset_min, false, Some(entry));
        }
        let approx_days = (utc_ms + entry.std_offset_min as i64 * 60_000).div_euclid(86_400_000);
        let (year, _, _) = civil_from_days(approx_days);
        let is_dst = match entry.rule {
            DstRule::None => false,
            DstRule::UsCanada => {
                let (start_m, start_day) = if year >= 2007 {
                    (3, nth_weekday_of_month(year, 3, 0, 2))
                } else {
                    (4, nth_weekday_of_month(year, 4, 0, 1))
                };
                let (end_m, end_day) = if year >= 2007 {
                    (11, nth_weekday_of_month(year, 11, 0, 1))
                } else {
                    (10, last_weekday_of_month(year, 10, 0))
                };
                let start_utc =
                    make_utc_ms(year, start_m, start_day, 2, 0, 0) - entry.std_offset_min as i64 * 60_000;
                let end_utc =
                    make_utc_ms(year, end_m, end_day, 2, 0, 0) - entry.dst_offset_min as i64 * 60_000;
                utc_ms >= start_utc && utc_ms < end_utc
            }
            DstRule::Europe => {
                let start_day = last_weekday_of_month(year, 3, 0);
                let end_day = last_weekday_of_month(year, 10, 0);
                let start_utc = make_utc_ms(year, 3, start_day, 1, 0, 0);
                let end_utc = make_utc_ms(year, 10, end_day, 1, 0, 0);
                utc_ms >= start_utc && utc_ms < end_utc
            }
            DstRule::Australia => {
                let end_day = nth_weekday_of_month(year, 4, 0, 1);
                let start_day = nth_weekday_of_month(year, 10, 0, 1);
                let end_utc =
                    make_utc_ms(year, 4, end_day, 3, 0, 0) - entry.dst_offset_min as i64 * 60_000;
                let start_utc =
                    make_utc_ms(year, 10, start_day, 2, 0, 0) - entry.std_offset_min as i64 * 60_000;
                utc_ms < end_utc || utc_ms >= start_utc
            }
            DstRule::NewZealand => {
                let end_day = nth_weekday_of_month(year, 4, 0, 1);
                let start_day = last_weekday_of_month(year, 9, 0);
                let end_utc =
                    make_utc_ms(year, 4, end_day, 3, 0, 0) - entry.dst_offset_min as i64 * 60_000;
                let start_utc =
                    make_utc_ms(year, 9, start_day, 2, 0, 0) - entry.std_offset_min as i64 * 60_000;
                utc_ms < end_utc || utc_ms >= start_utc
            }
        };
        let off = if is_dst {
            entry.dst_offset_min
        } else {
            entry.std_offset_min
        };
        return (off, is_dst, Some(entry));
    }
    (0, false, None)
}

fn format_gmt_offset(offset_min: i32, long: bool) -> String {
    if offset_min == 0 {
        return if long { "GMT".to_owned() } else { "GMT".to_owned() };
    }
    let sign = if offset_min < 0 { '-' } else { '+' };
    let abs = offset_min.abs();
    let hh = abs / 60;
    let mm = abs % 60;
    if long {
        format!("GMT{sign}{hh:02}:{mm:02}")
    } else if mm == 0 {
        format!("GMT{sign}{hh}")
    } else {
        format!("GMT{sign}{hh}:{mm:02}")
    }
}

fn format_tz_name(
    locale: &str,
    _canonical_tz: &str,
    offset_min: i32,
    is_dst: bool,
    entry: Option<&TzEntry>,
    style: &str,
) -> String {
    let lang = lang_of(locale);
    match style {
        "shortOffset" => format_gmt_offset(offset_min, false),
        "longOffset" => format_gmt_offset(offset_min, true),
        "short" | "shortGeneric" => {
            if let Some(e) = entry {
                if lang == "pt" && e.iana.starts_with("America/") && e.std_short_local == "BRT" {
                    return "BRT".to_owned();
                }
                if is_dst {
                    return e.dst_short_en.to_owned();
                }
                return e.std_short_en.to_owned();
            }
            format_gmt_offset(offset_min, false)
        }
        "long" | "longGeneric" => {
            if let Some(e) = entry {
                if lang == "pt" {
                    return e.std_long_pt.to_owned();
                }
                return if is_dst {
                    e.dst_long_en.to_owned()
                } else {
                    e.std_long_en.to_owned()
                };
            }
            format_gmt_offset(offset_min, true)
        }
        _ => format_gmt_offset(offset_min, false),
    }
}

fn default_timezone() -> String {
    if let Ok(tz) = std::env::var("TZ") {
        let trimmed = tz.trim().trim_start_matches(':');
        if let Ok(c) = canonicalize_timezone(trimmed) {
            return c;
        }
    }
    "UTC".to_owned()
}

// Locale-specific month & weekday names
fn month_name(locale: &str, month1: usize, style: &str) -> &'static str {
    let m = month1.saturating_sub(1).min(11);
    let lang = lang_of(locale);
    match (lang, style) {
        ("pt", "long") => [
            "janeiro", "fevereiro", "março", "abril", "maio", "junho",
            "julho", "agosto", "setembro", "outubro", "novembro", "dezembro",
        ][m],
        ("pt", "short") => [
            "jan.", "fev.", "mar.", "abr.", "mai.", "jun.",
            "jul.", "ago.", "set.", "out.", "nov.", "dez.",
        ][m],
        ("pt", "narrow") => ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"][m],
        ("es", "long") => [
            "enero", "febrero", "marzo", "abril", "mayo", "junio",
            "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre",
        ][m],
        ("es", "short") => [
            "ene", "feb", "mar", "abr", "may", "jun",
            "jul", "ago", "sept", "oct", "nov", "dic",
        ][m],
        ("es", "narrow") => ["E", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"][m],
        ("fr", "long") => [
            "janvier", "février", "mars", "avril", "mai", "juin",
            "juillet", "août", "septembre", "octobre", "novembre", "décembre",
        ][m],
        ("fr", "short") => [
            "janv.", "févr.", "mars", "avr.", "mai", "juin",
            "juil.", "août", "sept.", "oct.", "nov.", "déc.",
        ][m],
        ("fr", "narrow") => ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"][m],
        ("de", "long") => [
            "Januar", "Februar", "März", "April", "Mai", "Juni",
            "Juli", "August", "September", "Oktober", "November", "Dezember",
        ][m],
        ("de", "short") => [
            "Jan.", "Feb.", "März", "Apr.", "Mai", "Juni",
            "Juli", "Aug.", "Sept.", "Okt.", "Nov.", "Dez.",
        ][m],
        ("de", "narrow") => ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"][m],
        ("it", "long") => [
            "gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno",
            "luglio", "agosto", "settembre", "ottobre", "novembre", "dicembre",
        ][m],
        ("it", "short") => [
            "gen", "feb", "mar", "apr", "mag", "giu",
            "lug", "ago", "set", "ott", "nov", "dic",
        ][m],
        ("it", "narrow") => ["G", "F", "M", "A", "M", "G", "L", "A", "S", "O", "N", "D"][m],
        ("ja", _) => [
            "1月", "2月", "3月", "4月", "5月", "6月",
            "7月", "8月", "9月", "10月", "11月", "12月",
        ][m],
        ("zh", _) => [
            "1月", "2月", "3月", "4月", "5月", "6月",
            "7月", "8月", "9月", "10月", "11月", "12月",
        ][m],
        ("ko", _) => [
            "1월", "2월", "3월", "4월", "5월", "6월",
            "7월", "8월", "9월", "10월", "11월", "12월",
        ][m],
        ("ru", "long") => [
            "января", "февраля", "марта", "апреля", "мая", "июня",
            "июля", "августа", "сентября", "октября", "ноября", "декабря",
        ][m],
        ("ru", "short") => [
            "янв.", "февр.", "мар.", "апр.", "мая", "июн.",
            "июл.", "авг.", "сент.", "окт.", "нояб.", "дек.",
        ][m],
        ("ru", "narrow") => ["Я", "Ф", "М", "А", "М", "И", "И", "А", "С", "О", "Н", "Д"][m],
        // English & default
        (_, "long") => [
            "January", "February", "March", "April", "May", "June",
            "July", "August", "September", "October", "November", "December",
        ][m],
        (_, "short") => [
            "Jan", "Feb", "Mar", "Apr", "May", "Jun",
            "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
        ][m],
        _ => ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"][m],
    }
}

fn weekday_name(locale: &str, dow: usize, style: &str) -> &'static str {
    let d = dow % 7;
    let lang = lang_of(locale);
    match (lang, style) {
        ("pt", "long") => [
            "domingo", "segunda-feira", "terça-feira", "quarta-feira",
            "quinta-feira", "sexta-feira", "sábado",
        ][d],
        ("pt", "short") => ["dom.", "seg.", "ter.", "qua.", "qui.", "sex.", "sáb."][d],
        ("pt", "narrow") => ["D", "S", "T", "Q", "Q", "S", "S"][d],
        ("es", "long") => ["domingo", "lunes", "martes", "miércoles", "jueves", "viernes", "sábado"][d],
        ("es", "short") => ["dom", "lun", "mar", "mié", "jue", "vie", "sáb"][d],
        ("es", "narrow") => ["D", "L", "M", "X", "J", "V", "S"][d],
        ("fr", "long") => ["dimanche", "lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi"][d],
        ("fr", "short") => ["dim.", "lun.", "mar.", "mer.", "jeu.", "ven.", "sam."][d],
        ("fr", "narrow") => ["D", "L", "M", "M", "J", "V", "S"][d],
        ("de", "long") => ["Sonntag", "Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag"][d],
        ("de", "short") => ["So.", "Mo.", "Di.", "Mi.", "Do.", "Fr.", "Sa."][d],
        ("de", "narrow") => ["S", "M", "D", "M", "D", "F", "S"][d],
        ("it", "long") => ["domenica", "lunedì", "martedì", "mercoledì", "giovedì", "venerdì", "sabato"][d],
        ("it", "short") => ["dom", "lun", "mar", "mer", "gio", "ven", "sab"][d],
        ("it", "narrow") => ["D", "L", "M", "M", "G", "V", "S"][d],
        ("ja", "long") => ["日曜日", "月曜日", "火曜日", "水曜日", "木曜日", "金曜日", "土曜日"][d],
        ("ja", _) => ["日", "月", "火", "水", "木", "金", "土"][d],
        ("zh", "long") => ["星期日", "星期一", "星期二", "星期三", "星期四", "星期五", "星期六"][d],
        ("zh", "short") => ["周日", "周一", "周二", "周三", "周四", "周五", "周六"][d],
        ("zh", _) => ["日", "一", "二", "三", "四", "五", "六"][d],
        ("ko", "long") => ["일요일", "월요일", "화요일", "수요일", "목요일", "금요일", "토요일"][d],
        ("ko", _) => ["일", "월", "화", "수", "목", "금", "토"][d],
        ("ru", "long") => ["воскресенье", "понедельник", "вторник", "среда", "четверг", "пятница", "суббота"][d],
        ("ru", "short") => ["вс", "пн", "вт", "ср", "чт", "пт", "сб"][d],
        ("ru", _) => ["В", "П", "В", "С", "Ч", "П", "С"][d],
        // English & default
        (_, "long") => ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"][d],
        (_, "short") => ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"][d],
        _ => ["S", "M", "T", "W", "T", "F", "S"][d],
    }
}

fn default_hour_cycle_for(locale: &str) -> &'static str {
    let lang = lang_of(locale);
    let reg = region_of(locale);
    match (lang, reg) {
        ("en", Some("GB")) => "h23",
        ("en", _) => "h12",
        _ => "h23",
    }
}

#[derive(Debug, Clone)]
struct DateTimeFormatConfig {
    locale: String,
    calendar: String,
    numbering_system: String,
    time_zone: String,
    hour_cycle: Option<String>, // "h11" | "h12" | "h23" | "h24"
    hour12: Option<bool>,
    date_style: Option<String>, // "full" | "long" | "medium" | "short"
    time_style: Option<String>, // "full" | "long" | "medium" | "short"
    weekday: Option<String>,
    era: Option<String>,
    year: Option<String>,
    month: Option<String>,
    day: Option<String>,
    day_period: Option<String>,
    hour: Option<String>,
    minute: Option<String>,
    second: Option<String>,
    fractional_second_digits: Option<u8>,
    time_zone_name: Option<String>,
}

impl DateTimeFormatConfig {
    fn encode(&self) -> String {
        fn opt(o: &Option<String>) -> &str {
            o.as_deref().unwrap_or("")
        }
        format!(
            "{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}",
            self.locale,
            self.calendar,
            self.numbering_system,
            self.time_zone,
            opt(&self.hour_cycle),
            self.hour12.map_or("", |b| if b { "1" } else { "0" }),
            opt(&self.date_style),
            opt(&self.time_style),
            opt(&self.weekday),
            opt(&self.era),
            opt(&self.year),
            opt(&self.month),
            opt(&self.day),
            opt(&self.day_period),
            opt(&self.hour),
            opt(&self.minute),
            opt(&self.second),
            self.fractional_second_digits.map_or(String::new(), |v| v.to_string()),
            opt(&self.time_zone_name),
        )
    }

    fn decode(s: &str) -> Self {
        let p: Vec<&str> = s.split('|').collect();
        let g = |i: usize| p.get(i).copied().unwrap_or("");
        let opt = |i: usize| {
            let v = g(i);
            if v.is_empty() { None } else { Some(v.to_owned()) }
        };
        Self {
            locale: g(0).to_owned(),
            calendar: g(1).to_owned(),
            numbering_system: g(2).to_owned(),
            time_zone: g(3).to_owned(),
            hour_cycle: opt(4),
            hour12: match g(5) {
                "1" => Some(true),
                "0" => Some(false),
                _ => None,
            },
            date_style: opt(6),
            time_style: opt(7),
            weekday: opt(8),
            era: opt(9),
            year: opt(10),
            month: opt(11),
            day: opt(12),
            day_period: opt(13),
            hour: opt(14),
            minute: opt(15),
            second: opt(16),
            fractional_second_digits: g(17).parse().ok(),
            time_zone_name: opt(18),
        }
    }
}

struct LocalDateTime {
    year: i64,
    month: i64, // 1..=12
    day: i64,   // 1..=31
    dow: i64,   // 0=Sun..6=Sat
    hour: i64,  // 0..=23
    minute: i64,
    second: i64,
    millis: i64,
    offset_min: i32,
    is_dst: bool,
    tz_entry: Option<&'static TzEntry>,
}

fn decompose_local(ms: f64, tz: &str) -> Option<LocalDateTime> {
    if !ms.is_finite() || ms.abs() > 8.64e15 {
        return None;
    }
    let utc_ms = ms.trunc() as i64;
    let (offset_min, is_dst, tz_entry) = tz_offset_and_dst(tz, utc_ms);
    let local_ms = utc_ms + offset_min as i64 * 60_000;
    let days = local_ms.div_euclid(86_400_000);
    let rem_ms = local_ms.rem_euclid(86_400_000);
    let (year, month, day) = civil_from_days(days);
    let dow = (days + 4).rem_euclid(7);
    let total_sec = rem_ms / 1000;
    let millis = rem_ms % 1000;
    let second = total_sec % 60;
    let total_min = total_sec / 60;
    let minute = total_min % 60;
    let hour = total_min / 60;
    Some(LocalDateTime {
        year,
        month,
        day,
        dow,
        hour,
        minute,
        second,
        millis,
        offset_min,
        is_dst,
        tz_entry,
    })
}

fn format_year_str(year: i64, style: &str, nu: &str) -> String {
    let display_year = if year <= 0 { 1 - year } else { year };
    let raw = if style == "2-digit" {
        format!("{:02}", display_year.rem_euclid(100))
    } else {
        display_year.to_string()
    };
    transliterate_digits(&raw, nu)
}

fn format_num_field(n: i64, style: &str, nu: &str) -> String {
    let raw = if style == "2-digit" {
        format!("{n:02}")
    } else {
        n.to_string()
    };
    transliterate_digits(&raw, nu)
}

fn format_hour_value(hour24: i64, hc: &str) -> (i64, Option<&'static str>) {
    match hc {
        "h11" => {
            let h = hour24 % 12;
            (h, Some(if hour24 < 12 { "AM" } else { "PM" }))
        }
        "h12" => {
            let h = match hour24 % 12 {
                0 => 12,
                x => x,
            };
            (h, Some(if hour24 < 12 { "AM" } else { "PM" }))
        }
        "h24" => (if hour24 == 0 { 24 } else { hour24 }, None),
        // "h23"
        _ => (hour24, None),
    }
}

fn is_iso_ymd_locale(lang: &str, reg: Option<&str>) -> bool {
    matches!((lang, reg), ("en" | "fr", Some("CA")) | ("sv" | "lt", _))
}

fn push_date_parts(
    parts: &mut Vec<FormatPart>,
    dt: &LocalDateTime,
    locale: &str,
    nu: &str,
    weekday: Option<&str>,
    era: Option<&str>,
    year: Option<&str>,
    month: Option<&str>,
    day: Option<&str>,
    is_style_mode: bool,
) {
    let lang = lang_of(locale);
    let reg = region_of(locale);

    // Weekday prefix (non-CJK)
    if let Some(wd) = weekday {
        if !matches!(lang, "ja" | "zh" | "ko") {
            parts.push(FormatPart::new(
                "weekday",
                weekday_name(locale, dt.dow as usize, wd),
            ));
            if year.is_some() || month.is_some() || day.is_some() {
                let sep = if matches!(lang, "fr" | "it") && wd == "long" && is_style_mode {
                    " "
                } else {
                    ", "
                };
                parts.push(FormatPart::new("literal", sep));
            }
        }
    }

    let month_is_text = matches!(month, Some("long" | "short" | "narrow"));

    if !month_is_text && matches!(lang, "ko" | "hu") {
        // Numeric dotted YMD with trailing dot (ko-KR: "2026. 1. 5.", hu-HU: "2026. 01. 05.")
        let mut need_sep = false;
        if let Some(y) = year {
            parts.push(FormatPart::new("year", format_year_str(dt.year, y, nu)));
            need_sep = true;
        }
        if let Some(m) = month {
            if need_sep {
                parts.push(FormatPart::new("literal", ". "));
            }
            parts.push(FormatPart::new("month", format_num_field(dt.month, m, nu)));
            need_sep = true;
        }
        if let Some(d) = day {
            if need_sep {
                parts.push(FormatPart::new("literal", ". "));
            }
            parts.push(FormatPart::new("day", format_num_field(dt.day, d, nu)));
            need_sep = true;
        }
        if need_sep {
            parts.push(FormatPart::new("literal", "."));
        }
        if let Some(wd) = weekday && lang == "ko" {
            parts.push(FormatPart::new("literal", " "));
            parts.push(FormatPart::new(
                "weekday",
                weekday_name(locale, dt.dow as usize, wd),
            ));
        }
    } else if matches!(lang, "ja" | "zh" | "ko") {
        // YMD CJK order
        if let Some(y) = year {
            parts.push(FormatPart::new("year", format_year_str(dt.year, y, nu)));
            if month.is_some() || day.is_some() {
                let sep = if month_is_text {
                    if lang == "ko" { "년 " } else { "年" }
                } else {
                    "/"
                };
                parts.push(FormatPart::new("literal", sep));
            }
        }
        if let Some(m) = month {
            if month_is_text {
                parts.push(FormatPart::new("month", month_name(locale, dt.month as usize, m)));
            } else {
                parts.push(FormatPart::new("month", format_num_field(dt.month, m, nu)));
            }
            if day.is_some() && !month_is_text {
                parts.push(FormatPart::new("literal", "/"));
            }
        }
        if let Some(d) = day {
            parts.push(FormatPart::new("day", format_num_field(dt.day, d, nu)));
            if month_is_text {
                parts.push(FormatPart::new("literal", if lang == "ko" { "일" } else { "日" }));
            }
        }
        if let Some(wd) = weekday {
            if lang == "ko" {
                parts.push(FormatPart::new("literal", " "));
            }
            parts.push(FormatPart::new(
                "weekday",
                weekday_name(locale, dt.dow as usize, wd),
            ));
        }
    } else if !month_is_text && is_iso_ymd_locale(lang, reg) && (year.is_some() || lang != "sv") {
        // ISO-8601 numeric YMD order (en-CA, fr-CA, sv, sv-SE, lt): YYYY-MM-DD
        let mut need_sep = false;
        if let Some(y) = year {
            parts.push(FormatPart::new("year", format_year_str(dt.year, y, nu)));
            need_sep = true;
        }
        if let Some(m) = month {
            if need_sep {
                parts.push(FormatPart::new("literal", "-"));
            }
            let style = if year.is_some() && m == "numeric" {
                "2-digit"
            } else {
                m
            };
            parts.push(FormatPart::new("month", format_num_field(dt.month, style, nu)));
            need_sep = true;
        }
        if let Some(d) = day {
            if need_sep {
                parts.push(FormatPart::new("literal", "-"));
            }
            let style = if year.is_some() && d == "numeric" {
                "2-digit"
            } else {
                d
            };
            parts.push(FormatPart::new("day", format_num_field(dt.day, style, nu)));
        }
    } else if lang == "en" && !matches!(reg, Some("GB" | "AU")) {
        // US English: MDY
        if month_is_text {
            if let Some(m) = month {
                parts.push(FormatPart::new("month", month_name(locale, dt.month as usize, m)));
            }
            if let Some(d) = day {
                if month.is_some() {
                    parts.push(FormatPart::new("literal", " "));
                }
                parts.push(FormatPart::new("day", format_num_field(dt.day, d, nu)));
            }
            if let Some(y) = year {
                if day.is_some() {
                    parts.push(FormatPart::new("literal", ", "));
                } else if month.is_some() {
                    parts.push(FormatPart::new("literal", " "));
                }
                parts.push(FormatPart::new("year", format_year_str(dt.year, y, nu)));
            }
        } else {
            // Numeric M/D/YYYY
            let mut need_sep = false;
            if let Some(m) = month {
                parts.push(FormatPart::new("month", format_num_field(dt.month, m, nu)));
                need_sep = true;
            }
            if let Some(d) = day {
                if need_sep {
                    parts.push(FormatPart::new("literal", "/"));
                }
                parts.push(FormatPart::new("day", format_num_field(dt.day, d, nu)));
                need_sep = true;
            }
            if let Some(y) = year {
                if need_sep {
                    parts.push(FormatPart::new("literal", "/"));
                }
                parts.push(FormatPart::new("year", format_year_str(dt.year, y, nu)));
            }
        }
    } else {
        // DMY (pt-BR, pt-PT, en-GB, es, fr, de, it, ru, etc.)
        if month_is_text {
            if let Some(d) = day {
                parts.push(FormatPart::new("day", format_num_field(dt.day, d, nu)));
                if month.is_some() {
                    let sep = match lang {
                        "pt" | "es" => " de ",
                        "de" => ". ",
                        _ => " ",
                    };
                    parts.push(FormatPart::new("literal", sep));
                }
            }
            if let Some(m) = month {
                parts.push(FormatPart::new("month", month_name(locale, dt.month as usize, m)));
            }
            if let Some(y) = year {
                if month.is_some() || day.is_some() {
                    let sep = match lang {
                        "pt" | "es" => " de ",
                        _ => " ",
                    };
                    parts.push(FormatPart::new("literal", sep));
                }
                parts.push(FormatPart::new("year", format_year_str(dt.year, y, nu)));
            }
        } else {
            let sep = match lang {
                "nl" => "-",
                "cs" => ". ",
                "de" | "ru" | "da" | "fi" | "nb" | "pl" | "tr" => ".",
                _ => "/",
            };
            let mut need_sep = false;
            if let Some(d) = day {
                parts.push(FormatPart::new("day", format_num_field(dt.day, d, nu)));
                need_sep = true;
            }
            if let Some(m) = month {
                if need_sep {
                    parts.push(FormatPart::new("literal", sep));
                }
                parts.push(FormatPart::new("month", format_num_field(dt.month, m, nu)));
                need_sep = true;
            }
            if let Some(y) = year {
                if need_sep {
                    parts.push(FormatPart::new("literal", sep));
                }
                parts.push(FormatPart::new("year", format_year_str(dt.year, y, nu)));
            }
        }
    }

    if let Some(er) = era {
        parts.push(FormatPart::new("literal", " "));
        let era_str = match (er, dt.year <= 0) {
            ("long", false) => "Anno Domini",
            ("long", true) => "Before Christ",
            ("narrow", false) => "A",
            ("narrow", true) => "B",
            (_, false) => "AD",
            (_, true) => "BC",
        };
        parts.push(FormatPart::new("era", era_str));
    }
}

fn named_day_period(locale: &str, hour24: i64, minute: i64, style: &str) -> &'static str {
    let lang = lang_of(locale);
    let mins = hour24 * 60 + minute;
    match lang {
        "pt" => {
            if mins == 0 {
                "meia-noite"
            } else if mins == 720 {
                "meio-dia"
            } else if (360..720).contains(&mins) {
                "da manhã"
            } else if (720..1140).contains(&mins) {
                "da tarde"
            } else {
                "da noite"
            }
        }
        _ => {
            // English CLDR dayPeriod rules
            if mins == 720 {
                if style == "narrow" { "n" } else { "noon" }
            } else if (360..720).contains(&mins) {
                "in the morning"
            } else if (720..1080).contains(&mins) {
                "in the afternoon"
            } else if (1080..1260).contains(&mins) {
                "in the evening"
            } else {
                "at night"
            }
        }
    }
}

fn push_time_parts(
    parts: &mut Vec<FormatPart>,
    dt: &LocalDateTime,
    cfg: &DateTimeFormatConfig,
    hour: Option<&str>,
    minute: Option<&str>,
    second: Option<&str>,
    frac_digits: Option<u8>,
    tz_name: Option<&str>,
) {
    let nu = &cfg.numbering_system;
    let hc = cfg
        .hour_cycle
        .as_deref()
        .unwrap_or_else(|| default_hour_cycle_for(&cfg.locale));
    let (h_val, dp) = format_hour_value(dt.hour, hc);

    let mut has_time = false;
    if let Some(h_style) = hour {
        parts.push(FormatPart::new("hour", format_num_field(h_val, h_style, nu)));
        has_time = true;
    }
    if let Some(m_style) = minute {
        if has_time {
            parts.push(FormatPart::new("literal", ":"));
        }
        // Per CLDR, minute paired with hour or second is 2-digit
        let eff = if hour.is_some() || second.is_some() { "2-digit" } else { m_style };
        parts.push(FormatPart::new("minute", format_num_field(dt.minute, eff, nu)));
        has_time = true;
    }
    if let Some(s_style) = second {
        if has_time {
            parts.push(FormatPart::new("literal", ":"));
        }
        let eff = if minute.is_some() { "2-digit" } else { s_style };
        parts.push(FormatPart::new("second", format_num_field(dt.second, eff, nu)));
        has_time = true;
    }
    if let Some(fd) = frac_digits {
        let syms = number_symbols_for(&cfg.locale);
        parts.push(FormatPart::new("literal", syms.decimal));
        let ms_str = format!("{:03}", dt.millis);
        let slice = &ms_str[..fd.clamp(1, 3) as usize];
        parts.push(FormatPart::new(
            "fractionalSecond",
            transliterate_digits(slice, nu),
        ));
    }
    if let Some(ref dp_style) = cfg.day_period {
        if has_time {
            parts.push(FormatPart::new("literal", " "));
        }
        let lbl = named_day_period(&cfg.locale, dt.hour, dt.minute, dp_style);
        parts.push(FormatPart::new("dayPeriod", lbl));
        has_time = true;
    } else if let Some(period) = dp {
        if hour.is_some() {
            parts.push(FormatPart::new("literal", " "));
            parts.push(FormatPart::new("dayPeriod", period));
        }
    }
    if let Some(tzn) = tz_name {
        if has_time {
            parts.push(FormatPart::new("literal", " "));
        }
        let s = format_tz_name(
            &cfg.locale,
            &cfg.time_zone,
            dt.offset_min,
            dt.is_dst,
            dt.tz_entry,
            tzn,
        );
        parts.push(FormatPart::new("timeZoneName", s));
    }
}

fn date_time_joiner(locale: &str, date_style: Option<&str>) -> &'static str {
    let lang = lang_of(locale);
    let is_long = matches!(date_style, Some("full" | "long"));
    match (lang, is_long) {
        ("pt", true) => " às ",
        ("en", true) => " at ",
        ("fr", true) => " à ",
        ("de", true) => " um ",
        ("it", true) => " alle ore ",
        ("ja" | "zh" | "ko", _) => " ",
        _ => ", ",
    }
}

fn format_datetime_parts(ms: f64, cfg: &DateTimeFormatConfig) -> Result<Vec<FormatPart>, &'static str> {
    let dt = decompose_local(ms, &cfg.time_zone).ok_or("Invalid time value")?;
    let mut parts: Vec<FormatPart> = Vec::new();
    let lang = lang_of(&cfg.locale);
    let reg = region_of(&cfg.locale);

    if cfg.date_style.is_some() || cfg.time_style.is_some() {
        // Expand dateStyle / timeStyle
        if let Some(ref ds) = cfg.date_style {
            let (wd, y, m, d) = match ds.as_str() {
                "full" => (Some("long"), Some("numeric"), Some("long"), Some("numeric")),
                "long" => (None, Some("numeric"), Some("long"), Some("numeric")),
                "medium" => {
                    if lang == "lt" {
                        (None, Some("numeric"), Some("2-digit"), Some("2-digit"))
                    } else if lang == "ja" {
                        (None, Some("numeric"), Some("2-digit"), Some("2-digit"))
                    } else if matches!(lang, "zh" | "ko") {
                        (None, Some("numeric"), Some("numeric"), Some("numeric"))
                    } else {
                        (None, Some("numeric"), Some("short"), Some("numeric"))
                    }
                }
                // "short"
                _ => {
                    if is_iso_ymd_locale(lang, reg) {
                        (None, Some("numeric"), Some("2-digit"), Some("2-digit"))
                    } else if lang == "ko" {
                        (None, Some("2-digit"), Some("numeric"), Some("numeric"))
                    } else if lang == "ja" || lang == "hu" {
                        (None, Some("numeric"), Some("2-digit"), Some("2-digit"))
                    } else if lang == "en" && !matches!(reg, Some("GB" | "AU")) {
                        (None, Some("2-digit"), Some("numeric"), Some("numeric"))
                    } else if lang == "pt" || lang == "fr" || lang == "it" || lang == "de" || (lang == "en" && matches!(reg, Some("GB" | "AU"))) {
                        (None, Some("numeric"), Some("2-digit"), Some("2-digit"))
                    } else {
                        (None, Some("numeric"), Some("numeric"), Some("numeric"))
                    }
                }
            };
            push_date_parts(
                &mut parts,
                &dt,
                &cfg.locale,
                &cfg.numbering_system,
                wd,
                None,
                y,
                m,
                d,
                true,
            );
        }

        if cfg.date_style.is_some() && cfg.time_style.is_some() {
            parts.push(FormatPart::new(
                "literal",
                date_time_joiner(&cfg.locale, cfg.date_style.as_deref()),
            ));
        }

        if let Some(ref ts) = cfg.time_style {
            let h_style = if lang == "pt" || lang == "fr" || lang == "de" || lang == "es" || lang == "it" {
                "2-digit"
            } else {
                "numeric"
            };
            let (h, m, s, tzn) = match ts.as_str() {
                "full" => (Some(h_style), Some("2-digit"), Some("2-digit"), Some("long")),
                "long" => (Some(h_style), Some("2-digit"), Some("2-digit"), Some("short")),
                "medium" => (Some(h_style), Some("2-digit"), Some("2-digit"), None),
                // "short"
                _ => (Some(h_style), Some("2-digit"), None, None),
            };
            push_time_parts(&mut parts, &dt, cfg, h, m, s, None, tzn);
        }
        return Ok(parts);
    }

    // Explicit component mode
    let has_date = cfg.weekday.is_some()
        || cfg.era.is_some()
        || cfg.year.is_some()
        || cfg.month.is_some()
        || cfg.day.is_some();
    let has_time = cfg.hour.is_some()
        || cfg.minute.is_some()
        || cfg.second.is_some()
        || cfg.fractional_second_digits.is_some()
        || cfg.day_period.is_some();

    if has_date {
        push_date_parts(
            &mut parts,
            &dt,
            &cfg.locale,
            &cfg.numbering_system,
            cfg.weekday.as_deref(),
            cfg.era.as_deref(),
            cfg.year.as_deref(),
            cfg.month.as_deref(),
            cfg.day.as_deref(),
            false,
        );
    }
    if has_date && (has_time || cfg.time_zone_name.is_some()) {
        parts.push(FormatPart::new("literal", ", "));
    }
    if has_time || cfg.time_zone_name.is_some() {
        push_time_parts(
            &mut parts,
            &dt,
            cfg,
            cfg.hour.as_deref(),
            cfg.minute.as_deref(),
            cfg.second.as_deref(),
            cfg.fractional_second_digits,
            cfg.time_zone_name.as_deref(),
        );
    }

    Ok(parts)
}

fn format_datetime_range_parts(
    ms1: f64,
    ms2: f64,
    cfg: &DateTimeFormatConfig,
) -> Result<Vec<FormatPart>, &'static str> {
    let mut p1 = format_datetime_parts(ms1, cfg)?;
    let mut p2 = format_datetime_parts(ms2, cfg)?;
    let s1 = concat_parts(&p1);
    let s2 = concat_parts(&p2);
    if s1 == s2 {
        for p in &mut p1 {
            p.source = Some("shared");
        }
        return Ok(p1);
    }
    let mut out = Vec::with_capacity(p1.len() + p2.len() + 1);
    for p in &mut p1 {
        p.source = Some("startRange");
    }
    out.extend(p1);
    out.push(FormatPart {
        kind: "literal",
        value: " \u{2013} ".to_owned(),
        source: Some("shared"),
        unit: None,
    });
    for p in &mut p2 {
        p.source = Some("endRange");
    }
    out.extend(p2);
    Ok(out)
}

// ============================================================================
// Module 5: ECMA-402 `Intl.Collator` Core Engine
// ============================================================================

#[derive(Debug, Clone)]
struct CollatorConfig {
    locale: String,
    usage: String,       // "sort" | "search"
    sensitivity: String, // "base" | "accent" | "case" | "variant"
    ignore_punctuation: bool,
    collation: String,   // "default" | ...
    numeric: bool,
    case_first: String,  // "upper" | "lower" | "false"
}

impl CollatorConfig {
    fn encode(&self) -> String {
        format!(
            "{}|{}|{}|{}|{}|{}|{}",
            self.locale,
            self.usage,
            self.sensitivity,
            if self.ignore_punctuation { "1" } else { "0" },
            self.collation,
            if self.numeric { "1" } else { "0" },
            self.case_first,
        )
    }

    fn decode(s: &str) -> Self {
        let p: Vec<&str> = s.split('|').collect();
        let g = |i: usize| p.get(i).copied().unwrap_or("");
        Self {
            locale: g(0).to_owned(),
            usage: g(1).to_owned(),
            sensitivity: g(2).to_owned(),
            ignore_punctuation: g(3) == "1",
            collation: g(4).to_owned(),
            numeric: g(5) == "1",
            case_first: g(6).to_owned(),
        }
    }
}

/// Decompose a Latin/Unicode character into `(base_primary_str, secondary_diacritic_rank, is_upper)`.
/// Handles all common Western/Central/Eastern European accented characters (`pt-BR`, `es`, `fr`, `de`, `it`, `pl`, `cs`, etc.).
fn decompose_collation_char(c: char) -> (&'static str, u16, bool) {
    match c {
        // ASCII letters
        'a'..='z' => {
            const LOWER: [&str; 26] = [
                "a","b","c","d","e","f","g","h","i","j","k","l","m",
                "n","o","p","q","r","s","t","u","v","w","x","y","z",
            ];
            (LOWER[(c as u8 - b'a') as usize], 0, false)
        }
        'A'..='Z' => {
            const LOWER: [&str; 26] = [
                "a","b","c","d","e","f","g","h","i","j","k","l","m",
                "n","o","p","q","r","s","t","u","v","w","x","y","z",
            ];
            (LOWER[(c as u8 - b'A') as usize], 0, true)
        }
        // Latin-1 Supplement accented letters (diacritic rank: 1=acute, 2=grave, 3=breve, 4=circumflex, 5=caron, 6=ring, 7=diaeresis, 8=tilde, 9=cedilla, 10=stroke, 11=ogonek, 12=macron, 13=dot)
        'á' => ("a", 1, false), 'Á' => ("a", 1, true),
        'à' => ("a", 2, false), 'À' => ("a", 2, true),
        'ă' => ("a", 3, false), 'Ă' => ("a", 3, true),
        'â' => ("a", 4, false), 'Â' => ("a", 4, true),
        'å' => ("a", 6, false), 'Å' => ("a", 6, true),
        'ä' => ("a", 7, false), 'Ä' => ("a", 7, true),
        'ã' => ("a", 8, false), 'Ã' => ("a", 8, true),
        'ą' => ("a", 11, false), 'Ą' => ("a", 11, true),
        'ā' => ("a", 12, false), 'Ā' => ("a", 12, true),
        'æ' => ("ae", 20, false), 'Æ' => ("ae", 20, true),
        'ć' => ("c", 1, false), 'Ć' => ("c", 1, true),
        'ĉ' => ("c", 4, false), 'Ĉ' => ("c", 4, true),
        'č' => ("c", 5, false), 'Č' => ("c", 5, true),
        'ç' => ("c", 9, false), 'Ç' => ("c", 9, true),
        'ċ' => ("c", 13, false), 'Ċ' => ("c", 13, true),
        'ď' => ("d", 5, false), 'Ď' => ("d", 5, true),
        'đ' => ("d", 10, false), 'Đ' => ("d", 10, true),
        'ð' => ("d", 15, false), 'Ð' => ("d", 15, true),
        'é' => ("e", 1, false), 'É' => ("e", 1, true),
        'è' => ("e", 2, false), 'È' => ("e", 2, true),
        'ĕ' => ("e", 3, false), 'Ĕ' => ("e", 3, true),
        'ê' => ("e", 4, false), 'Ê' => ("e", 4, true),
        'ě' => ("e", 5, false), 'Ě' => ("e", 5, true),
        'ë' => ("e", 7, false), 'Ë' => ("e", 7, true),
        'ę' => ("e", 11, false), 'Ę' => ("e", 11, true),
        'ē' => ("e", 12, false), 'Ē' => ("e", 12, true),
        'ė' => ("e", 13, false), 'Ė' => ("e", 13, true),
        'ğ' => ("g", 3, false), 'Ğ' => ("g", 3, true),
        'ĝ' => ("g", 4, false), 'Ĝ' => ("g", 4, true),
        'ġ' => ("g", 13, false), 'Ġ' => ("g", 13, true),
        'ģ' => ("g", 9, false), 'Ģ' => ("g", 9, true),
        'ĥ' => ("h", 4, false), 'Ĥ' => ("h", 4, true),
        'ħ' => ("h", 10, false), 'Ħ' => ("h", 10, true),
        'í' => ("i", 1, false), 'Í' => ("i", 1, true),
        'ì' => ("i", 2, false), 'Ì' => ("i", 2, true),
        'ĭ' => ("i", 3, false), 'Ĭ' => ("i", 3, true),
        'î' => ("i", 4, false), 'Î' => ("i", 4, true),
        'ï' => ("i", 7, false), 'Ï' => ("i", 7, true),
        'ĩ' => ("i", 8, false), 'Ĩ' => ("i", 8, true),
        'į' => ("i", 11, false), 'Į' => ("i", 11, true),
        'ī' => ("i", 12, false), 'Ī' => ("i", 12, true),
        'ı' => ("i", 14, false), 'İ' => ("i", 13, true),
        'ĵ' => ("j", 4, false), 'Ĵ' => ("j", 4, true),
        'ķ' => ("k", 9, false), 'Ķ' => ("k", 9, true),
        'ĺ' => ("l", 1, false), 'Ĺ' => ("l", 1, true),
        'ľ' => ("l", 5, false), 'Ľ' => ("l", 5, true),
        'ļ' => ("l", 9, false), 'Ļ' => ("l", 9, true),
        'ł' => ("l", 10, false), 'Ł' => ("l", 10, true),
        'ń' => ("n", 1, false), 'Ń' => ("n", 1, true),
        'ň' => ("n", 5, false), 'Ň' => ("n", 5, true),
        'ñ' => ("n", 8, false), 'Ñ' => ("n", 8, true),
        'ņ' => ("n", 9, false), 'Ņ' => ("n", 9, true),
        'ó' => ("o", 1, false), 'Ó' => ("o", 1, true),
        'ò' => ("o", 2, false), 'Ò' => ("o", 2, true),
        'ŏ' => ("o", 3, false), 'Ŏ' => ("o", 3, true),
        'ô' => ("o", 4, false), 'Ô' => ("o", 4, true),
        'ö' => ("o", 7, false), 'Ö' => ("o", 7, true),
        'õ' => ("o", 8, false), 'Õ' => ("o", 8, true),
        'ø' => ("o", 10, false), 'Ø' => ("o", 10, true),
        'ō' => ("o", 12, false), 'Ō' => ("o", 12, true),
        'ő' => ("o", 14, false), 'Ő' => ("o", 14, true),
        'œ' => ("oe", 20, false), 'Œ' => ("oe", 20, true),
        'ŕ' => ("r", 1, false), 'Ŕ' => ("r", 1, true),
        'ř' => ("r", 5, false), 'Ř' => ("r", 5, true),
        'ŗ' => ("r", 9, false), 'Ŗ' => ("r", 9, true),
        'ś' => ("s", 1, false), 'Ś' => ("s", 1, true),
        'ŝ' => ("s", 4, false), 'Ŝ' => ("s", 4, true),
        'š' => ("s", 5, false), 'Š' => ("s", 5, true),
        'ş' => ("s", 9, false), 'Ş' => ("s", 9, true),
        'ș' => ("s", 15, false), 'Ș' => ("s", 15, true),
        'ß' => ("ss", 20, false), 'ẞ' => ("ss", 20, true),
        'ť' => ("t", 5, false), 'Ť' => ("t", 5, true),
        'ţ' => ("t", 9, false), 'Ţ' => ("t", 9, true),
        'ŧ' => ("t", 10, false), 'Ŧ' => ("t", 10, true),
        'ț' => ("t", 15, false), 'Ț' => ("t", 15, true),
        'ú' => ("u", 1, false), 'Ú' => ("u", 1, true),
        'ù' => ("u", 2, false), 'Ù' => ("u", 2, true),
        'ŭ' => ("u", 3, false), 'Ŭ' => ("u", 3, true),
        'û' => ("u", 4, false), 'Û' => ("u", 4, true),
        'ů' => ("u", 6, false), 'Ů' => ("u", 6, true),
        'ü' => ("u", 7, false), 'Ü' => ("u", 7, true),
        'ũ' => ("u", 8, false), 'Ũ' => ("u", 8, true),
        'ų' => ("u", 11, false), 'Ų' => ("u", 11, true),
        'ū' => ("u", 12, false), 'Ū' => ("u", 12, true),
        'ű' => ("u", 14, false), 'Ű' => ("u", 14, true),
        'ŵ' => ("w", 4, false), 'Ŵ' => ("w", 4, true),
        'ý' => ("y", 1, false), 'Ý' => ("y", 1, true),
        'ŷ' => ("y", 4, false), 'Ŷ' => ("y", 4, true),
        'ÿ' => ("y", 7, false), 'Ÿ' => ("y", 7, true),
        'ź' => ("z", 1, false), 'Ź' => ("z", 1, true),
        'ž' => ("z", 5, false), 'Ž' => ("z", 5, true),
        'ż' => ("z", 13, false), 'Ż' => ("z", 13, true),
        _ => ("", 0, c.is_uppercase()),
    }
}

fn is_combining_mark(c: char) -> bool {
    matches!(c as u32, 0x0300..=0x036F | 0x1AB0..=0x1AFF | 0x1DC0..=0x1DFF | 0xFE20..=0xFE2F)
}

fn is_ignored_punctuation(c: char) -> bool {
    c.is_whitespace()
        || c.is_ascii_punctuation()
        || matches!(
            c as u32,
            0x00A0 | 0x00A1..=0x00BF | 0x2000..=0x206F | 0x3000..=0x303F | 0xFE50..=0xFE6F
        )
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum CollationToken {
    /// Numeric token when `numeric: true`: `(trimmed_digits_without_leading_zeros, raw_len)`.
    Num(String, usize),
    /// Single collation element: `(primary_weight, secondary_diacritic, tertiary_case_upper, raw_cp)`.
    Char(u32, u16, bool, u32),
}

const PRIMARY_DIGIT_BASE: u32 = 0x0020_0000;
const PRIMARY_LATIN_BASE: u32 = 0x0030_0000;

fn primary_weight_for(c: char) -> u32 {
    // Unicode UCA / ICU primary ordering:
    // whitespace < punctuation < symbols & emoji < currency < digits < Latin < other scripts.
    if c.is_whitespace() {
        return 0x0001_0000 + (c as u32 & 0xFFFF);
    }
    if c.is_ascii_digit() {
        return PRIMARY_DIGIT_BASE + (c as u32 - '0' as u32);
    }
    if c.is_ascii_lowercase() {
        return PRIMARY_LATIN_BASE + (c as u32 - 'a' as u32) * 16;
    }
    // Exact UCA/CLDR order for ASCII punctuation + common Unicode punctuation/symbols/currency.
    match c {
        '_' => return 0x0002_0010,
        '-' => return 0x0002_0020,
        '\u{2013}' => return 0x0002_0021, // –
        '\u{2014}' => return 0x0002_0022, // —
        ',' => return 0x0002_0030,
        ';' => return 0x0002_0031,
        ':' => return 0x0002_0032,
        '!' => return 0x0002_0033,
        '?' => return 0x0002_0034,
        '.' => return 0x0002_0035,
        '\u{2026}' => return 0x0002_0036, // …
        '\'' => return 0x0002_0037,
        '"' => return 0x0002_0038,
        '(' => return 0x0002_0040,
        ')' => return 0x0002_0041,
        '[' => return 0x0002_0042,
        ']' => return 0x0002_0043,
        '{' => return 0x0002_0044,
        '}' => return 0x0002_0045,
        '\u{00A7}' => return 0x0002_0050, // §
        '@' => return 0x0002_0051,
        '*' => return 0x0002_0052,
        '/' => return 0x0002_0053,
        '\\' => return 0x0002_0054,
        '&' => return 0x0002_0055,
        '#' => return 0x0002_0056,
        '%' => return 0x0002_0057,
        '`' => return 0x0002_0060,
        '^' => return 0x0002_0061,
        '\u{00B0}' => return 0x0002_0062, // °
        '\u{2192}' => return 0x0002_0063, // →
        '+' => return 0x0002_0070,
        '<' => return 0x0002_0071,
        '=' => return 0x0002_0072,
        '>' => return 0x0002_0073,
        '|' => return 0x0002_0074,
        '~' => return 0x0002_0075,
        '$' => return 0x0018_0010,
        '\u{00A2}' => return 0x0018_0011, // ¢
        '\u{00A3}' => return 0x0018_0012, // £
        '\u{00A4}' => return 0x0018_0013, // ¤
        '\u{00A5}' => return 0x0018_0014, // ¥
        '\u{20AC}' => return 0x0018_0020, // €
        _ => {}
    }
    let cp = c as u32;
    if matches!(cp, 0x20A0..=0x20CF) {
        return 0x0018_0100 + (cp - 0x20A0);
    }
    if matches!(
        cp,
        0x00A1..=0x00BF | 0x2000..=0x206F | 0x3000..=0x303F | 0xFE50..=0xFE6F
    ) {
        return 0x0003_0000 + cp;
    }
    if matches!(
        cp,
        0x2100..=0x2BFF | 0x1F000..=0x1FFFF | 0xFE00..=0xFE0F
    ) {
        return 0x0004_0000 + cp;
    }
    0x0040_0000 + cp
}

fn tokenize_for_collation(s: &str, cfg: &CollatorConfig) -> Vec<CollationToken> {
    let chars: Vec<char> = s.chars().collect();
    let mut out = Vec::with_capacity(chars.len());
    let mut i = 0;
    let spanish_trad = lang_of(&cfg.locale) == "es";

    while i < chars.len() {
        let c = chars[i];
        if cfg.ignore_punctuation && is_ignored_punctuation(c) {
            i += 1;
            continue;
        }
        if cfg.numeric && c.is_ascii_digit() {
            let start = i;
            while i < chars.len() && chars[i].is_ascii_digit() {
                i += 1;
            }
            let raw: String = chars[start..i].iter().collect();
            let trimmed = raw.trim_start_matches('0');
            let canon = if trimmed.is_empty() { "0" } else { trimmed };
            out.push(CollationToken::Num(canon.to_owned(), raw.len()));
            continue;
        }
        // Combining diacritic following previous base char
        if is_combining_mark(c) {
            if let Some(CollationToken::Char(_, sec, _, _)) = out.last_mut() {
                *sec = (*sec).saturating_add(match c {
                    '\u{0301}' => 1, // acute
                    '\u{0300}' => 2, // grave
                    '\u{0306}' => 3, // breve
                    '\u{0302}' => 4, // circumflex
                    '\u{030C}' => 5, // caron
                    '\u{030A}' => 6, // ring
                    '\u{0308}' => 7, // diaeresis
                    '\u{0303}' => 8, // tilde
                    '\u{0327}' => 9, // cedilla
                    _ => 16,
                });
            }
            i += 1;
            continue;
        }

        // German phonebook collation expands ä -> ae, ö -> oe, ü -> ue at primary level
        if lang_of(&cfg.locale) == "de" && cfg.collation == "phonebk" {
            let expanded = match c {
                'ä' | 'Ä' => Some(("ae", c == 'Ä')),
                'ö' | 'Ö' => Some(("oe", c == 'Ö')),
                'ü' | 'Ü' => Some(("ue", c == 'Ü')),
                _ => None,
            };
            if let Some((pair, is_upper)) = expanded {
                for (bi, bc) in pair.chars().enumerate() {
                    out.push(CollationToken::Char(
                        primary_weight_for(bc),
                        if bi == 0 { 7 } else { 0 },
                        is_upper,
                        c as u32,
                    ));
                }
                i += 1;
                continue;
            }
        }

        // Spanish `ñ` / `Ñ` sorts after `n` as a primary letter in standard Spanish collation!
        if spanish_trad && matches!(c, 'ñ' | 'Ñ') {
            out.push(CollationToken::Char(
                PRIMARY_LATIN_BASE + (b'n' - b'a') as u32 * 16 + 8,
                0,
                c == 'Ñ',
                c as u32,
            ));
            i += 1;
            continue;
        }

        let (base, sec, is_upper) = decompose_collation_char(c);
        if !base.is_empty() {
            for (bi, bc) in base.chars().enumerate() {
                let s_rank = if bi == 0 { sec } else { 0 };
                out.push(CollationToken::Char(
                    primary_weight_for(bc),
                    s_rank,
                    is_upper,
                    c as u32,
                ));
            }
        } else {
            let low = c.to_lowercase().next().unwrap_or(c);
            out.push(CollationToken::Char(
                primary_weight_for(low),
                0,
                c.is_uppercase(),
                c as u32,
            ));
        }
        i += 1;
    }
    out
}

fn compare_tokens_primary(a: &CollationToken, b: &CollationToken) -> std::cmp::Ordering {
    match (a, b) {
        (CollationToken::Num(na, _), CollationToken::Num(nb, _)) => {
            na.len().cmp(&nb.len()).then_with(|| na.cmp(nb))
        }
        (CollationToken::Num(_, _), CollationToken::Char(pb, _, _, _)) => PRIMARY_DIGIT_BASE.cmp(pb),
        (CollationToken::Char(pa, _, _, _), CollationToken::Num(_, _)) => pa.cmp(&PRIMARY_DIGIT_BASE),
        (CollationToken::Char(pa, _, _, _), CollationToken::Char(pb, _, _, _)) => pa.cmp(pb),
    }
}

fn collate_strings(a: &str, b: &str, cfg: &CollatorConfig) -> i32 {
    if a == b {
        return 0;
    }
    let ta = tokenize_for_collation(a, cfg);
    let tb = tokenize_for_collation(b, cfg);

    // Level 1: Primary (base letters & numeric magnitude)
    for (xa, xb) in ta.iter().zip(tb.iter()) {
        match compare_tokens_primary(xa, xb) {
            std::cmp::Ordering::Less => return -1,
            std::cmp::Ordering::Greater => return 1,
            std::cmp::Ordering::Equal => {}
        }
    }
    if ta.len() != tb.len() {
        return if ta.len() < tb.len() { -1 } else { 1 };
    }

    let check_accent = matches!(cfg.sensitivity.as_str(), "accent" | "variant");
    let check_case = matches!(cfg.sensitivity.as_str(), "case" | "variant");

    // Level 2: Secondary (diacritics / accents)
    if check_accent {
        for (xa, xb) in ta.iter().zip(tb.iter()) {
            if let (CollationToken::Char(_, sa, _, _), CollationToken::Char(_, sb, _, _)) = (xa, xb) {
                if sa != sb {
                    return if sa < sb { -1 } else { 1 };
                }
            }
        }
    }

    // Level 3: Tertiary (case)
    if check_case {
        let upper_first = cfg.case_first == "upper";
        for (xa, xb) in ta.iter().zip(tb.iter()) {
            if let (CollationToken::Char(_, _, ua, _), CollationToken::Char(_, _, ub, _)) = (xa, xb) {
                if ua != ub {
                    let a_less = if upper_first { *ua && !*ub } else { !*ua && *ub };
                    return if a_less { -1 } else { 1 };
                }
            }
        }
    }

    // Level 4: Variant tie-breaker (numeric leading-zero length; do NOT break canonical NFC/NFD equivalence!)
    if cfg.sensitivity == "variant" {
        for (xa, xb) in ta.iter().zip(tb.iter()) {
            match (xa, xb) {
                (CollationToken::Num(_, la), CollationToken::Num(_, lb)) if la != lb => {
                    return if la < lb { -1 } else { 1 };
                }
                (CollationToken::Char(pa, sa, _, ca), CollationToken::Char(pb, sb, _, cb))
                    if pa == pb && sa == sb && *sa == 0 && ca != cb =>
                {
                    return if ca < cb { -1 } else { 1 };
                }
                _ => {}
            }
        }
    }

    0
}

// ============================================================================
// Module 6: ECMA-402 `Intl.PluralRules` Core Engine (CLDR Cardinal & Ordinal)
// ============================================================================

#[derive(Debug, Clone)]
struct PluralRulesConfig {
    locale: String,
    kind: String, // "cardinal" | "ordinal"
    min_int_digits: u8,
    min_frac_digits: Option<u8>,
    max_frac_digits: Option<u8>,
    min_sig_digits: Option<u8>,
    max_sig_digits: Option<u8>,
    rounding_increment: u32,
    rounding_mode: String,
    rounding_priority: String,
    trailing_zero_display: String,
    notation: String,
    compact_display: String,
}

impl PluralRulesConfig {
    fn encode(&self) -> String {
        format!(
            "{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}",
            self.locale,
            self.kind,
            self.min_int_digits,
            self.min_frac_digits.map_or(String::new(), |v| v.to_string()),
            self.max_frac_digits.map_or(String::new(), |v| v.to_string()),
            self.min_sig_digits.map_or(String::new(), |v| v.to_string()),
            self.max_sig_digits.map_or(String::new(), |v| v.to_string()),
            self.rounding_increment,
            self.rounding_mode,
            self.rounding_priority,
            self.trailing_zero_display,
            self.notation,
            self.compact_display,
        )
    }

    fn decode(s: &str) -> Self {
        let p: Vec<&str> = s.split('|').collect();
        let g = |i: usize| p.get(i).copied().unwrap_or("");
        Self {
            locale: g(0).to_owned(),
            kind: g(1).to_owned(),
            min_int_digits: g(2).parse().unwrap_or(1),
            min_frac_digits: g(3).parse().ok(),
            max_frac_digits: g(4).parse().ok(),
            min_sig_digits: g(5).parse().ok(),
            max_sig_digits: g(6).parse().ok(),
            rounding_increment: g(7).parse().unwrap_or(1),
            rounding_mode: g(8).to_owned(),
            rounding_priority: g(9).to_owned(),
            trailing_zero_display: g(10).to_owned(),
            notation: g(11).to_owned(),
            compact_display: g(12).to_owned(),
        }
    }

    fn to_nf_config(&self) -> NumberFormatConfig {
        NumberFormatConfig {
            locale: self.locale.clone(),
            numbering_system: "latn".to_owned(),
            style: "decimal".to_owned(),
            currency: None,
            currency_display: "symbol".to_owned(),
            currency_sign: "standard".to_owned(),
            unit: None,
            unit_display: "short".to_owned(),
            min_int_digits: self.min_int_digits,
            min_frac_digits: self.min_frac_digits,
            max_frac_digits: self.max_frac_digits,
            min_sig_digits: self.min_sig_digits,
            max_sig_digits: self.max_sig_digits,
            use_grouping: "false".to_owned(),
            notation: self.notation.clone(),
            compact_display: self.compact_display.clone(),
            sign_display: "auto".to_owned(),
            rounding_increment: self.rounding_increment,
            rounding_mode: self.rounding_mode.clone(),
            rounding_priority: self.rounding_priority.clone(),
            trailing_zero_display: self.trailing_zero_display.clone(),
        }
    }
}

fn plural_categories_for(locale: &str, kind: &str) -> &'static [&'static str] {
    let lang = lang_of(locale);
    if kind == "ordinal" {
        match lang {
            "en" => &["one", "two", "few", "other"],
            "fr" | "sv" | "uk" => &["one", "other"],
            "it" => &["many", "other"],
            "ca" => &["one", "two", "few", "other"],
            _ => &["other"],
        }
    } else {
        match lang {
            "ja" | "zh" | "ko" | "vi" | "th" | "id" | "ms" => &["other"],
            "pt" | "es" | "fr" | "it" | "ca" => &["one", "many", "other"],
            "ru" | "uk" | "pl" => &["one", "few", "many", "other"],
            "cs" | "sk" => &["one", "few", "many", "other"],
            "ar" => &["zero", "one", "two", "few", "many", "other"],
            "ro" => &["one", "few", "other"],
            "he" => &["one", "two", "other"],
            _ => &["one", "other"],
        }
    }
}

/// Evaluate CLDR plural category from exact formatted `(int_digits, frac_digits)`.
fn select_plural_from_digits(locale: &str, kind: &str, int_s: &str, frac_s: &str) -> &'static str {
    let lang = lang_of(locale);
    let i: u64 = int_s.parse().unwrap_or(u64::MAX);
    let v: usize = frac_s.len();
    let frac_trimmed = frac_s.trim_end_matches('0');
    let f: u64 = if frac_s.is_empty() { 0 } else { frac_s.parse().unwrap_or(1) };
    let t: u64 = if frac_trimmed.is_empty() { 0 } else { frac_trimmed.parse().unwrap_or(1) };
    let is_int = v == 0 || f == 0;
    let i10 = i % 10;
    let i100 = i % 100;

    if kind == "ordinal" {
        return match lang {
            "en" => {
                if i10 == 1 && i100 != 11 {
                    "one"
                } else if i10 == 2 && i100 != 12 {
                    "two"
                } else if i10 == 3 && i100 != 13 {
                    "few"
                } else {
                    "other"
                }
            }
            "fr" => {
                if i == 1 && is_int { "one" } else { "other" }
            }
            "sv" => {
                if (i10 == 1 || i10 == 2) && i100 != 11 && i100 != 12 {
                    "one"
                } else {
                    "other"
                }
            }
            "it" => {
                if matches!(i, 8 | 11 | 80 | 800) && is_int {
                    "many"
                } else {
                    "other"
                }
            }
            "ca" => {
                if i == 1 || i == 3 {
                    "one"
                } else if i == 2 {
                    "two"
                } else if i == 4 {
                    "few"
                } else {
                    "other"
                }
            }
            _ => "other",
        };
    }

    // Cardinal rules
    match lang {
        "ja" | "zh" | "ko" | "vi" | "th" | "id" | "ms" => "other",
        "pt" => {
            if i == 0 || i == 1 {
                "one"
            } else if i != 0 && i % 1_000_000 == 0 && v == 0 {
                "many"
            } else {
                "other"
            }
        }
        "fr" => {
            if i == 0 || i == 1 {
                "one"
            } else if i != 0 && i % 1_000_000 == 0 && v == 0 {
                "many"
            } else {
                "other"
            }
        }
        "es" => {
            if i == 1 && is_int {
                "one"
            } else if i != 0 && i % 1_000_000 == 0 && v == 0 {
                "many"
            } else {
                "other"
            }
        }
        "it" | "ca" => {
            if i == 1 && v == 0 {
                "one"
            } else if i != 0 && i % 1_000_000 == 0 && v == 0 {
                "many"
            } else {
                "other"
            }
        }
        "ru" | "uk" => {
            if v == 0 && i10 == 1 && i100 != 11 {
                "one"
            } else if v == 0 && (2..=4).contains(&i10) && !(12..=14).contains(&i100) {
                "few"
            } else if v == 0 && (i10 == 0 || (5..=9).contains(&i10) || (11..=14).contains(&i100)) {
                "many"
            } else {
                "other"
            }
        }
        "pl" => {
            if i == 1 && v == 0 {
                "one"
            } else if v == 0 && (2..=4).contains(&i10) && !(12..=14).contains(&i100) {
                "few"
            } else if v == 0
                && ((i != 1 && (0..=1).contains(&i10))
                    || (5..=9).contains(&i10)
                    || (12..=14).contains(&i100))
            {
                "many"
            } else {
                "other"
            }
        }
        "cs" | "sk" => {
            if i == 1 && v == 0 {
                "one"
            } else if (2..=4).contains(&i) && v == 0 {
                "few"
            } else if v != 0 {
                "many"
            } else {
                "other"
            }
        }
        "ar" => {
            if i == 0 && is_int {
                "zero"
            } else if i == 1 && is_int {
                "one"
            } else if i == 2 && is_int {
                "two"
            } else if (3..=10).contains(&i100) && is_int {
                "few"
            } else if (11..=99).contains(&i100) && is_int {
                "many"
            } else {
                "other"
            }
        }
        "ro" => {
            if i == 1 && v == 0 {
                "one"
            } else if v != 0 || i == 0 || (i != 1 && (1..=19).contains(&i100)) {
                "few"
            } else {
                "other"
            }
        }
        "he" => {
            if i == 1 && v == 0 {
                "one"
            } else if i == 2 && v == 0 {
                "two"
            } else {
                "other"
            }
        }
        "tr" => {
            if i == 1 && is_int { "one" } else { "other" }
        }
        // English, German, Dutch, Swedish, Danish, Norwegian, Finnish, Greek, etc.
        _ => {
            let _ = t;
            if i == 1 && v == 0 { "one" } else { "other" }
        }
    }
}

fn select_plural(n: f64, cfg: &PluralRulesConfig) -> &'static str {
    if !n.is_finite() {
        return "other";
    }
    let nf_cfg = cfg.to_nf_config();
    let dv = DecimalVal::from_f64(n.abs());
    let raw = format_raw_decimal(&dv, &nf_cfg);
    select_plural_from_digits(&cfg.locale, &cfg.kind, &raw.int_digits, &raw.frac_digits)
}

// ============================================================================
// Module 7: ECMA-402 `Intl.RelativeTimeFormat` Core Engine
// ============================================================================

#[derive(Debug, Clone)]
struct RelativeTimeFormatConfig {
    locale: String,
    numbering_system: String,
    style: String,   // "long" | "short" | "narrow"
    numeric: String, // "always" | "auto"
}

impl RelativeTimeFormatConfig {
    fn encode(&self) -> String {
        format!(
            "{}|{}|{}|{}",
            self.locale, self.numbering_system, self.style, self.numeric
        )
    }

    fn decode(s: &str) -> Self {
        let p: Vec<&str> = s.split('|').collect();
        let g = |i: usize| p.get(i).copied().unwrap_or("");
        Self {
            locale: g(0).to_owned(),
            numbering_system: g(1).to_owned(),
            style: g(2).to_owned(),
            numeric: g(3).to_owned(),
        }
    }
}

fn normalize_rtf_unit(u: &str) -> Option<&'static str> {
    match u {
        "year" | "years" => Some("year"),
        "quarter" | "quarters" => Some("quarter"),
        "month" | "months" => Some("month"),
        "week" | "weeks" => Some("week"),
        "day" | "days" => Some("day"),
        "hour" | "hours" => Some("hour"),
        "minute" | "minutes" => Some("minute"),
        "second" | "seconds" => Some("second"),
        _ => None,
    }
}

/// Auto relative word lookup (e.g. `yesterday`, `ontem`, `anteontem`, `demain`) when `numeric == "auto"`.
fn rtf_auto_word(lang: &str, unit: &str, value: i64) -> Option<&'static str> {
    match (lang, unit, value) {
        // Portuguese (CLDR pt)
        ("pt", "year", -1) => Some("ano passado"),
        ("pt", "year", 0) => Some("este ano"),
        ("pt", "year", 1) => Some("próximo ano"),
        ("pt", "quarter", -1) => Some("último trimestre"),
        ("pt", "quarter", 0) => Some("este trimestre"),
        ("pt", "quarter", 1) => Some("próximo trimestre"),
        ("pt", "month", -1) => Some("mês passado"),
        ("pt", "month", 0) => Some("este mês"),
        ("pt", "month", 1) => Some("próximo mês"),
        ("pt", "week", -1) => Some("semana passada"),
        ("pt", "week", 0) => Some("esta semana"),
        ("pt", "week", 1) => Some("próxima semana"),
        ("pt", "day", -2) => Some("anteontem"),
        ("pt", "day", -1) => Some("ontem"),
        ("pt", "day", 0) => Some("hoje"),
        ("pt", "day", 1) => Some("amanhã"),
        ("pt", "day", 2) => Some("depois de amanhã"),
        ("pt", "hour", 0) => Some("esta hora"),
        ("pt", "minute", 0) => Some("este minuto"),
        ("pt", "second", 0) => Some("agora"),
        // Spanish
        ("es", "year", -1) => Some("el año pasado"),
        ("es", "year", 0) => Some("este año"),
        ("es", "year", 1) => Some("el próximo año"),
        ("es", "month", -1) => Some("el mes pasado"),
        ("es", "month", 0) => Some("este mes"),
        ("es", "month", 1) => Some("el próximo mes"),
        ("es", "week", -1) => Some("la semana pasada"),
        ("es", "week", 0) => Some("esta semana"),
        ("es", "week", 1) => Some("la próxima semana"),
        ("es", "day", -2) => Some("anteayer"),
        ("es", "day", -1) => Some("ayer"),
        ("es", "day", 0) => Some("hoy"),
        ("es", "day", 1) => Some("mañana"),
        ("es", "day", 2) => Some("pasado mañana"),
        ("es", "second", 0) => Some("ahora"),
        // French
        ("fr", "year", -1) => Some("l’année dernière"),
        ("fr", "year", 0) => Some("cette année"),
        ("fr", "year", 1) => Some("l’année prochaine"),
        ("fr", "month", -1) => Some("le mois dernier"),
        ("fr", "month", 0) => Some("ce mois-ci"),
        ("fr", "month", 1) => Some("le mois prochain"),
        ("fr", "week", -1) => Some("la semaine dernière"),
        ("fr", "week", 0) => Some("cette semaine"),
        ("fr", "week", 1) => Some("la semaine prochaine"),
        ("fr", "day", -2) => Some("avant-hier"),
        ("fr", "day", -1) => Some("hier"),
        ("fr", "day", 0) => Some("aujourd’hui"),
        ("fr", "day", 1) => Some("demain"),
        ("fr", "day", 2) => Some("après-demain"),
        ("fr", "second", 0) => Some("maintenant"),
        // German
        ("de", "year", -1) => Some("letztes Jahr"),
        ("de", "year", 0) => Some("dieses Jahr"),
        ("de", "year", 1) => Some("nächstes Jahr"),
        ("de", "month", -1) => Some("letzten Monat"),
        ("de", "month", 0) => Some("diesen Monat"),
        ("de", "month", 1) => Some("nächsten Monat"),
        ("de", "week", -1) => Some("letzte Woche"),
        ("de", "week", 0) => Some("diese Woche"),
        ("de", "week", 1) => Some("nächste Woche"),
        ("de", "day", -2) => Some("vorgestern"),
        ("de", "day", -1) => Some("gestern"),
        ("de", "day", 0) => Some("heute"),
        ("de", "day", 1) => Some("morgen"),
        ("de", "day", 2) => Some("übermorgen"),
        ("de", "second", 0) => Some("jetzt"),
        // Italian
        ("it", "year", -1) => Some("anno scorso"),
        ("it", "year", 0) => Some("quest’anno"),
        ("it", "year", 1) => Some("anno prossimo"),
        ("it", "month", -1) => Some("mese scorso"),
        ("it", "month", 0) => Some("questo mese"),
        ("it", "month", 1) => Some("mese prossimo"),
        ("it", "week", -1) => Some("settimana scorsa"),
        ("it", "week", 0) => Some("questa settimana"),
        ("it", "week", 1) => Some("settimana prossima"),
        ("it", "day", -2) => Some("l’altro ieri"),
        ("it", "day", -1) => Some("ieri"),
        ("it", "day", 0) => Some("oggi"),
        ("it", "day", 1) => Some("domani"),
        ("it", "day", 2) => Some("dopodomani"),
        ("it", "second", 0) => Some("ora"),
        // Japanese
        ("ja", "year", -1) => Some("昨年"),
        ("ja", "year", 0) => Some("今年"),
        ("ja", "year", 1) => Some("来年"),
        ("ja", "month", -1) => Some("先月"),
        ("ja", "month", 0) => Some("今月"),
        ("ja", "month", 1) => Some("来月"),
        ("ja", "week", -1) => Some("先週"),
        ("ja", "week", 0) => Some("今週"),
        ("ja", "week", 1) => Some("来週"),
        ("ja", "day", -2) => Some("一昨日"),
        ("ja", "day", -1) => Some("昨日"),
        ("ja", "day", 0) => Some("今日"),
        ("ja", "day", 1) => Some("明日"),
        ("ja", "day", 2) => Some("明後日"),
        ("ja", "second", 0) => Some("今"),
        // Chinese
        ("zh", "year", -1) => Some("去年"),
        ("zh", "year", 0) => Some("今年"),
        ("zh", "year", 1) => Some("明年"),
        ("zh", "month", -1) => Some("上个月"),
        ("zh", "month", 0) => Some("本月"),
        ("zh", "month", 1) => Some("下个月"),
        ("zh", "week", -1) => Some("上周"),
        ("zh", "week", 0) => Some("本周"),
        ("zh", "week", 1) => Some("下周"),
        ("zh", "day", -2) => Some("前天"),
        ("zh", "day", -1) => Some("昨天"),
        ("zh", "day", 0) => Some("今天"),
        ("zh", "day", 1) => Some("明天"),
        ("zh", "day", 2) => Some("后天"),
        ("zh", "second", 0) => Some("现在"),
        // English & default
        ("en", "year", -1) => Some("last year"),
        ("en", "year", 0) => Some("this year"),
        ("en", "year", 1) => Some("next year"),
        ("en", "quarter", -1) => Some("last quarter"),
        ("en", "quarter", 0) => Some("this quarter"),
        ("en", "quarter", 1) => Some("next quarter"),
        ("en", "month", -1) => Some("last month"),
        ("en", "month", 0) => Some("this month"),
        ("en", "month", 1) => Some("next month"),
        ("en", "week", -1) => Some("last week"),
        ("en", "week", 0) => Some("this week"),
        ("en", "week", 1) => Some("next week"),
        ("en", "day", -1) => Some("yesterday"),
        ("en", "day", 0) => Some("today"),
        ("en", "day", 1) => Some("tomorrow"),
        ("en", "hour", 0) => Some("this hour"),
        ("en", "minute", 0) => Some("this minute"),
        ("en", "second", 0) => Some("now"),
        _ => None,
    }
}

/// Returns `(prefix_literal, suffix_literal)` around the formatted absolute number for RelativeTimeFormat.
fn rtf_pattern(
    lang: &str,
    unit: &str,
    style: &str,
    is_past: bool,
    singular: bool,
) -> (&'static str, &'static str) {
    let short_or_narrow = style != "long";
    match lang {
        "pt" => {
            let pref = if is_past { "há " } else { "em " };
            let u = match (unit, short_or_narrow, singular) {
                ("year", true, true) => " ano",
                ("year", true, false) => " anos",
                ("year", false, true) => " ano",
                ("year", false, false) => " anos",
                ("quarter", true, _) => " trim.",
                ("quarter", false, true) => " trimestre",
                ("quarter", false, false) => " trimestres",
                ("month", true, true) => " mês",
                ("month", true, false) => " meses",
                ("month", false, true) => " mês",
                ("month", false, false) => " meses",
                ("week", true, _) => " sem.",
                ("week", false, true) => " semana",
                ("week", false, false) => " semanas",
                ("day", _, true) => " dia",
                ("day", _, false) => " dias",
                ("hour", true, _) => " h",
                ("hour", false, true) => " hora",
                ("hour", false, false) => " horas",
                ("minute", true, _) => " min.",
                ("minute", false, true) => " minuto",
                ("minute", false, false) => " minutos",
                ("second", true, _) => " seg.",
                ("second", false, true) => " segundo",
                ("second", false, false) => " segundos",
                _ => "",
            };
            (pref, u)
        }
        "es" => {
            let pref = if is_past { "hace " } else { "dentro de " };
            let u = match (unit, short_or_narrow, singular) {
                ("year", true, _) => " a",
                ("year", false, true) => " año",
                ("year", false, false) => " años",
                ("quarter", true, _) => " trim.",
                ("quarter", false, true) => " trimestre",
                ("quarter", false, false) => " trimestres",
                ("month", true, _) => " m",
                ("month", false, true) => " mes",
                ("month", false, false) => " meses",
                ("week", true, _) => " sem.",
                ("week", false, true) => " semana",
                ("week", false, false) => " semanas",
                ("day", true, _) => " d",
                ("day", false, true) => " día",
                ("day", false, false) => " días",
                ("hour", true, _) => " h",
                ("hour", false, true) => " hora",
                ("hour", false, false) => " horas",
                ("minute", true, _) => " min",
                ("minute", false, true) => " minuto",
                ("minute", false, false) => " minutos",
                ("second", true, _) => " s",
                ("second", false, true) => " segundo",
                ("second", false, false) => " segundos",
                _ => "",
            };
            (pref, u)
        }
        "fr" => {
            let pref = if is_past { "il y a " } else { "dans " };
            let u = match (unit, short_or_narrow, singular) {
                ("year", true, _) => " a",
                ("year", false, true) => " an",
                ("year", false, false) => " ans",
                ("quarter", true, _) => " trim.",
                ("quarter", false, true) => " trimestre",
                ("quarter", false, false) => " trimestres",
                ("month", true, _) => " m.",
                ("month", false, _) => " mois",
                ("week", true, _) => " sem.",
                ("week", false, true) => " semaine",
                ("week", false, false) => " semaines",
                ("day", true, _) => " j",
                ("day", false, true) => " jour",
                ("day", false, false) => " jours",
                ("hour", true, _) => " h",
                ("hour", false, true) => " heure",
                ("hour", false, false) => " heures",
                ("minute", true, _) => " min",
                ("minute", false, true) => " minute",
                ("minute", false, false) => " minutes",
                ("second", true, _) => " s",
                ("second", false, true) => " seconde",
                ("second", false, false) => " secondes",
                _ => "",
            };
            (pref, u)
        }
        "de" => {
            let pref = if is_past { "vor " } else { "in " };
            let u = match (unit, short_or_narrow, singular) {
                ("year", true, _) => " J.",
                ("year", false, true) => " Jahr",
                ("year", false, false) => " Jahren",
                ("quarter", true, _) => " Quart.",
                ("quarter", false, true) => " Quartal",
                ("quarter", false, false) => " Quartalen",
                ("month", true, _) => " Mon.",
                ("month", false, true) => " Monat",
                ("month", false, false) => " Monaten",
                ("week", true, _) => " Wo.",
                ("week", false, true) => " Woche",
                ("week", false, false) => " Wochen",
                ("day", true, _) => " Tg.",
                ("day", false, true) => " Tag",
                ("day", false, false) => " Tagen",
                ("hour", true, _) => " Std.",
                ("hour", false, true) => " Stunde",
                ("hour", false, false) => " Stunden",
                ("minute", true, _) => " Min.",
                ("minute", false, true) => " Minute",
                ("minute", false, false) => " Minuten",
                ("second", true, _) => " Sek.",
                ("second", false, true) => " Sekunde",
                ("second", false, false) => " Sekunden",
                _ => "",
            };
            (pref, u)
        }
        "it" => {
            if is_past {
                let u = match (unit, short_or_narrow, singular) {
                    ("year", true, _) => " anni fa",
                    ("year", false, true) => " anno fa",
                    ("year", false, false) => " anni fa",
                    ("quarter", _, true) => " trimestre fa",
                    ("quarter", _, false) => " trimestri fa",
                    ("month", _, true) => " mese fa",
                    ("month", _, false) => " mesi fa",
                    ("week", true, _) => " sett. fa",
                    ("week", false, true) => " settimana fa",
                    ("week", false, false) => " settimane fa",
                    ("day", true, _) => " g fa",
                    ("day", false, true) => " giorno fa",
                    ("day", false, false) => " giorni fa",
                    ("hour", true, _) => " h fa",
                    ("hour", false, true) => " ora fa",
                    ("hour", false, false) => " ore fa",
                    ("minute", true, _) => " min fa",
                    ("minute", false, true) => " minuto fa",
                    ("minute", false, false) => " minuti fa",
                    ("second", true, _) => " s fa",
                    ("second", false, true) => " secondo fa",
                    ("second", false, false) => " secondi fa",
                    _ => " fa",
                };
                ("", u)
            } else {
                let u = match (unit, short_or_narrow, singular) {
                    ("year", _, true) => " anno",
                    ("year", _, false) => " anni",
                    ("quarter", _, true) => " trimestre",
                    ("quarter", _, false) => " trimestres",
                    ("month", _, true) => " mese",
                    ("month", _, false) => " mesi",
                    ("week", true, _) => " sett.",
                    ("week", false, true) => " settimana",
                    ("week", false, false) => " settimane",
                    ("day", true, _) => " g",
                    ("day", false, true) => " giorno",
                    ("day", false, false) => " giorni",
                    ("hour", true, _) => " h",
                    ("hour", false, true) => " ora",
                    ("hour", false, false) => " ore",
                    ("minute", true, _) => " min",
                    ("minute", false, true) => " minuto",
                    ("minute", false, false) => " minuti",
                    ("second", true, _) => " s",
                    ("second", false, true) => " secondo",
                    ("second", false, false) => " secondi",
                    _ => "",
                };
                ("tra ", u)
            }
        }
        "ja" => {
            let suf = match (unit, is_past) {
                ("year", true) => " 年前",
                ("year", false) => " 年後",
                ("quarter", true) => " 四半期前",
                ("quarter", false) => " 四半期後",
                ("month", true) => " か月前",
                ("month", false) => " か月後",
                ("week", true) => " 週間前",
                ("week", false) => " 週間後",
                ("day", true) => " 日前",
                ("day", false) => " 日後",
                ("hour", true) => " 時間前",
                ("hour", false) => " 時間後",
                ("minute", true) => " 分前",
                ("minute", false) => " 分後",
                ("second", true) => " 秒前",
                ("second", false) => " 秒後",
                _ => "",
            };
            ("", suf)
        }
        "zh" => {
            let suf = match (unit, is_past) {
                ("year", true) => "年前",
                ("year", false) => "年后",
                ("quarter", true) => "个季度前",
                ("quarter", false) => "个季度后",
                ("month", true) => "个月前",
                ("month", false) => "个月后",
                ("week", true) => "周前",
                ("week", false) => "周后",
                ("day", true) => "天前",
                ("day", false) => "天后",
                ("hour", true) => "小时前",
                ("hour", false) => "小时后",
                ("minute", true) => "分钟前",
                ("minute", false) => "分钟后",
                ("second", true) => "秒前",
                ("second", false) => "秒后",
                _ => "",
            };
            ("", suf)
        }
        "pl" => {
            let pref = if is_past { "" } else { "za " };
            let tail = if is_past { " temu" } else { "" };
            let u = match (unit, style, singular, is_past) {
                ("year", "narrow", _, false) => " r.",
                ("year", "narrow", _, true) => " r. temu",
                ("year", "short", _, false) => " l.",
                ("year", "short", _, true) => " l. temu",
                ("year", _, true, false) => " rok",
                ("year", _, true, true) => " rok temu",
                ("year", _, false, false) => " lat",
                ("year", _, false, true) => " lat temu",
                ("quarter", "short" | "narrow", _, false) => " kw.",
                ("quarter", "short" | "narrow", _, true) => " kw. temu",
                ("quarter", _, true, false) => " kwartał",
                ("quarter", _, true, true) => " kwartał temu",
                ("quarter", _, false, false) => " kwartałów",
                ("quarter", _, false, true) => " kwartałów temu",
                ("month", "short" | "narrow", _, false) => " mies.",
                ("month", "short" | "narrow", _, true) => " mies. temu",
                ("month", _, true, false) => " miesiąc",
                ("month", _, true, true) => " miesiąc temu",
                ("month", _, false, false) => " miesięcy",
                ("month", _, false, true) => " miesięcy temu",
                ("week", "short" | "narrow", _, false) => " tydz.",
                ("week", "short" | "narrow", _, true) => " tydz. temu",
                ("week", _, true, false) => " tydzień",
                ("week", _, true, true) => " tydzień temu",
                ("week", _, false, false) => " tygodni",
                ("week", _, false, true) => " tygodni temu",
                ("day", "narrow" | "short", _, false) => " dni",
                ("day", "narrow" | "short", _, true) => " dni temu",
                ("day", _, true, false) => " dzień",
                ("day", _, true, true) => " dzień temu",
                ("day", _, false, false) => " dni",
                ("day", _, false, true) => " dni temu",
                ("hour", "narrow", _, false) => " g.",
                ("hour", "narrow", _, true) => " g. temu",
                ("hour", "short", _, false) => " godz.",
                ("hour", "short", _, true) => " godz. temu",
                ("hour", _, true, false) => " godzinę",
                ("hour", _, true, true) => " godzinę temu",
                ("hour", _, false, false) => " godzin",
                ("hour", _, false, true) => " godzin temu",
                ("minute", "short" | "narrow", _, false) => " min",
                ("minute", "short" | "narrow", _, true) => " min temu",
                ("minute", _, true, false) => " minutę",
                ("minute", _, true, true) => " minutę temu",
                ("minute", _, false, false) => " minut",
                ("minute", _, false, true) => " minut temu",
                ("second", "narrow", _, false) => " s",
                ("second", "narrow", _, true) => " s temu",
                ("second", "short", _, false) => " sek.",
                ("second", "short", _, true) => " sek. temu",
                ("second", _, true, false) => " sekundę",
                ("second", _, true, true) => " sekundę temu",
                ("second", _, false, false) => " sekund",
                ("second", _, false, true) => " sekund temu",
                _ => tail,
            };
            (pref, u)
        }
        // English & default
        _ => {
            let u = match (unit, style, singular) {
                ("year", "narrow", _) => "y",
                ("year", "short", true) => " yr.",
                ("year", "short", false) => " yr.",
                ("year", _, true) => " year",
                ("year", _, false) => " years",
                ("quarter", "narrow", _) => "q",
                ("quarter", "short", true) => " qtr.",
                ("quarter", "short", false) => " qtrs.",
                ("quarter", _, true) => " quarter",
                ("quarter", _, false) => " quarters",
                ("month", "narrow", _) => "mo",
                ("month", "short", true) => " mo.",
                ("month", "short", false) => " mo.",
                ("month", _, true) => " month",
                ("month", _, false) => " months",
                ("week", "narrow", _) => "w",
                ("week", "short", true) => " wk.",
                ("week", "short", false) => " wk.",
                ("week", _, true) => " week",
                ("week", _, false) => " weeks",
                ("day", "narrow", _) => "d",
                ("day", "short", true) => " day",
                ("day", "short", false) => " days",
                ("day", _, true) => " day",
                ("day", _, false) => " days",
                ("hour", "narrow", _) => "h",
                ("hour", "short", true) => " hr.",
                ("hour", "short", false) => " hr.",
                ("hour", _, true) => " hour",
                ("hour", _, false) => " hours",
                ("minute", "narrow", _) => "m",
                ("minute", "short", _) => " min.",
                ("minute", _, true) => " minute",
                ("minute", _, false) => " minutes",
                ("second", "narrow", _) => "s",
                ("second", "short", _) => " sec.",
                ("second", _, true) => " second",
                ("second", _, false) => " seconds",
                _ => "",
            };
            if is_past {
                let suf = match (unit, style, singular) {
                    ("year", "narrow", _) => "y ago",
                    ("year", "short", _) => " yr. ago",
                    ("year", _, true) => " year ago",
                    ("year", _, false) => " years ago",
                    ("quarter", "narrow", _) => "q ago",
                    ("quarter", "short", true) => " qtr. ago",
                    ("quarter", "short", false) => " qtrs. ago",
                    ("quarter", _, true) => " quarter ago",
                    ("quarter", _, false) => " quarters ago",
                    ("month", "narrow", _) => "mo ago",
                    ("month", "short", _) => " mo. ago",
                    ("month", _, true) => " month ago",
                    ("month", _, false) => " months ago",
                    ("week", "narrow", _) => "w ago",
                    ("week", "short", _) => " wk. ago",
                    ("week", _, true) => " week ago",
                    ("week", _, false) => " weeks ago",
                    ("day", "narrow", _) => "d ago",
                    ("day", _, true) => " day ago",
                    ("day", _, false) => " days ago",
                    ("hour", "narrow", _) => "h ago",
                    ("hour", "short", _) => " hr. ago",
                    ("hour", _, true) => " hour ago",
                    ("hour", _, false) => " hours ago",
                    ("minute", "narrow", _) => "m ago",
                    ("minute", "short", _) => " min. ago",
                    ("minute", _, true) => " minute ago",
                    ("minute", _, false) => " minutes ago",
                    ("second", "narrow", _) => "s ago",
                    ("second", "short", _) => " sec. ago",
                    ("second", _, true) => " second ago",
                    ("second", _, false) => " seconds ago",
                    _ => " ago",
                };
                ("", suf)
            } else {
                ("in ", u)
            }
        }
    }
}

fn format_relative_time_parts(
    value: f64,
    unit: &str,
    cfg: &RelativeTimeFormatConfig,
) -> Vec<FormatPart> {
    let lang = lang_of(&cfg.locale);
    if cfg.numeric == "auto" && value.fract() == 0.0 && (-2.0..=2.0).contains(&value) {
        let iv = value as i64;
        if let Some(word) = rtf_auto_word(lang, unit, iv) {
            return vec![FormatPart::new("literal", word)];
        }
    }
    let is_past = value.is_sign_negative();
    let abs_val = value.abs();
    let nf_cfg = NumberFormatConfig {
        locale: cfg.locale.clone(),
        numbering_system: cfg.numbering_system.clone(),
        style: "decimal".to_owned(),
        currency: None,
        currency_display: "symbol".to_owned(),
        currency_sign: "standard".to_owned(),
        unit: None,
        unit_display: "short".to_owned(),
        min_int_digits: 1,
        min_frac_digits: Some(0),
        max_frac_digits: Some(3),
        min_sig_digits: None,
        max_sig_digits: None,
        use_grouping: "auto".to_owned(),
        notation: "standard".to_owned(),
        compact_display: "short".to_owned(),
        sign_display: "auto".to_owned(),
        rounding_increment: 1,
        rounding_mode: "halfExpand".to_owned(),
        rounding_priority: "auto".to_owned(),
        trailing_zero_display: "auto".to_owned(),
    };
    let dv = DecimalVal::from_f64(abs_val);
    let mut num_parts = format_number_parts(&dv, &nf_cfg);
    for p in &mut num_parts {
        p.unit = Some(unit.to_owned());
    }
    let singular = (abs_val - 1.0).abs() < f64::EPSILON
        || (lang == "pt" && abs_val < 2.0 && abs_val != 0.0)
        || (lang == "fr" && abs_val < 2.0);
    let (pref, suf) = rtf_pattern(lang, unit, &cfg.style, is_past, singular);

    let mut out = Vec::with_capacity(num_parts.len() + 2);
    if !pref.is_empty() {
        out.push(FormatPart::new("literal", pref));
    }
    out.extend(num_parts);
    if !suf.is_empty() {
        out.push(FormatPart::new("literal", suf));
    }
    out
}

// ============================================================================
// Module 8: ECMA-402 `Intl.ListFormat` Core Engine
// ============================================================================

#[derive(Debug, Clone)]
struct ListFormatConfig {
    locale: String,
    kind: String,  // "conjunction" | "disjunction" | "unit"
    style: String, // "long" | "short" | "narrow"
}

impl ListFormatConfig {
    fn encode(&self) -> String {
        format!("{}|{}|{}", self.locale, self.kind, self.style)
    }

    fn decode(s: &str) -> Self {
        let p: Vec<&str> = s.split('|').collect();
        let g = |i: usize| p.get(i).copied().unwrap_or("");
        Self {
            locale: g(0).to_owned(),
            kind: g(1).to_owned(),
            style: g(2).to_owned(),
        }
    }
}

/// Returns `(pair_sep, mid_sep, end_sep)` for `ListFormat`.
fn list_separators_for(locale: &str, kind: &str, style: &str) -> (&'static str, &'static str, &'static str) {
    let lang = lang_of(locale);
    if kind == "unit" {
        return match (lang, style) {
            ("ja" | "zh", "narrow") => ("", "", ""),
            (_, "narrow") => (" ", " ", " "),
            ("ja" | "zh", _) => ("、", "、", "、"),
            ("es", "short" | "long") => (" y ", ", ", " y "),
            (_, "short") => (", ", ", ", ", "),
            ("pt" | "it", "long") => (" e ", ", ", " e "),
            ("fr", "long") => (" et ", ", ", " et "),
            ("de", "long") => (" und ", ", ", " und "),
            _ => (", ", ", ", ", "),
        };
    }
    if kind == "disjunction" {
        return match (lang, style) {
            ("pt", _) => (" ou ", ", ", " ou "),
            ("es", _) => (" o ", ", ", " o "),
            ("fr", _) => (" ou ", ", ", " ou "),
            ("de", _) => (" oder ", ", ", " oder "),
            ("it", _) => (" o ", ", ", " o "),
            ("ja", _) => ("または", "、", "、または"),
            ("zh", _) => ("或", "、", "或"),
            ("ru", _) => (" или ", ", ", " или "),
            ("en", "short" | "narrow") => (" or ", ", ", ", or "),
            _ => (" or ", ", ", ", or "),
        };
    }
    // conjunction
    match (lang, style) {
        ("pt", _) => (" e ", ", ", " e "),
        ("es", _) => (" y ", ", ", " y "),
        ("fr", _) => (" et ", ", ", " et "),
        ("de", _) => (" und ", ", ", " und "),
        ("it", _) => (" e ", ", ", " e "),
        ("ja", _) => ("、", "、", "、"),
        ("zh", _) => ("和", "、", "和"),
        ("ru", _) => (" и ", ", ", " и "),
        ("en", "short") => (" & ", ", ", ", & "),
        ("en", "narrow") => (", ", ", ", ", "),
        // en long: Oxford comma (", and ") for 3+, " and " for 2!
        _ => (" and ", ", ", ", and "),
    }
}

fn format_list_parts(items: &[String], cfg: &ListFormatConfig) -> Vec<FormatPart> {
    let n = items.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![FormatPart::new("element", items[0].clone())];
    }
    let (pair_sep, mid_sep, end_sep) = list_separators_for(&cfg.locale, &cfg.kind, &cfg.style);
    let mut out = Vec::with_capacity(n * 2 - 1);
    if n == 2 {
        out.push(FormatPart::new("element", items[0].clone()));
        if !pair_sep.is_empty() {
            out.push(FormatPart::new("literal", pair_sep));
        }
        out.push(FormatPart::new("element", items[1].clone()));
        return out;
    }
    for (idx, item) in items.iter().enumerate() {
        out.push(FormatPart::new("element", item.clone()));
        if idx + 2 == n {
            if !end_sep.is_empty() {
                out.push(FormatPart::new("literal", end_sep));
            }
        } else if idx + 1 < n && !mid_sep.is_empty() {
            out.push(FormatPart::new("literal", mid_sep));
        }
    }
    out
}

// ============================================================================
// Module 9: JS VM Bindings, Constructors, Lazy Prototypes & Shared Contracts
// ============================================================================

fn get_global_oid(vm: &mut Vm, key: &str) -> u32 {
    let atom = vm.interner.intern(key);
    vm.get_global(atom)
        .and_then(Value::as_obj_id)
        .unwrap_or(0)
}

fn set_global_oid(vm: &mut Vm, key: &str, oid: u32) {
    let atom = vm.interner.intern(key);
    vm.set_global(atom, Value::from_obj_id(oid));
}

fn alloc_str_val(vm: &mut Vm, s: &str) -> Value {
    Value::from_str_id(vm.heap.alloc_str(s))
}

fn alloc_string_val(vm: &mut Vm, s: String) -> Value {
    Value::from_str_id(vm.heap.alloc_string(s))
}

fn set_data_prop(vm: &mut Vm, oid: u32, name: &str, val: Value) {
    let atom = vm.interner.intern(name);
    vm.heap.set_own_prop(oid, atom, val);
}

fn set_to_string_tag(vm: &mut Vm, oid: u32, tag: &str) {
    let k = sym_key_atom(vm, SYM_TO_STRING_TAG);
    let v = alloc_str_val(vm, tag);
    vm.heap.set_own_prop(oid, k, v);
    set_prop_attrs(vm, oid, k, false, false, true);
}

fn set_instance_data(vm: &mut Vm, oid: u32, brand: i32, payload: String) {
    let kb = vm.interner.intern(P_BRAND);
    let kd = vm.interner.intern(P_DATA);
    let v = alloc_string_val(vm, payload);
    vm.heap.set_own_prop(oid, kb, Value::from_int(brand));
    vm.heap.set_own_prop(oid, kd, v);
}

fn get_instance_brand(vm: &Vm, val: Value) -> Option<(u32, i32)> {
    let oid = val.as_obj_id()?;
    let kb = vm.interner.lookup(P_BRAND)?;
    let b = vm.heap.get_own_prop(oid, kb)?;
    if b.is_int() {
        Some((oid, b.as_int_unchecked()))
    } else {
        None
    }
}

fn require_brand(vm: &mut Vm, this: Value, expected: i32, type_name: &str) -> Result<(u32, String), Value> {
    if let Some((oid, b)) = get_instance_brand(vm, this) {
        if b == expected {
            if let Some(kd) = vm.interner.lookup(P_DATA) {
                if let Some(sid) = vm.heap.get_own_prop(oid, kd).and_then(Value::as_str_id) {
                    return Ok((oid, vm.heap.str_ref(sid).to_owned()));
                }
            }
        }
    }
    Err(vm.throw_type_error(format!(
        "Method called on incompatible receiver (expected {type_name})"
    )))
}

fn parts_to_js_array(vm: &mut Vm, parts: &[FormatPart]) -> Value {
    let mut elems = Vec::with_capacity(parts.len());
    for p in parts {
        let obj = vm.heap.alloc_plain_obj();
        let tv = alloc_str_val(vm, p.kind);
        let vv = alloc_str_val(vm, &p.value);
        set_data_prop(vm, obj, "type", tv);
        set_data_prop(vm, obj, "value", vv);
        if let Some(src) = p.source {
            let sv = alloc_str_val(vm, src);
            set_data_prop(vm, obj, "source", sv);
        }
        if let Some(ref u) = p.unit {
            let uv = alloc_str_val(vm, u);
            set_data_prop(vm, obj, "unit", uv);
        }
        elems.push(Value::from_obj_id(obj));
    }
    Value::from_obj_id(vm.heap.alloc_array(elems))
}

fn has_index_prop(vm: &mut Vm, oid: u32, idx: usize) -> Result<bool, Value> {
    let kind = vm.heap.objects[oid as usize].kind;
    if kind == ObjKind::Proxy {
        return crate::proxy_reflect::proxy_has(vm, oid, Value::from_int(idx as i32));
    }
    if kind == ObjKind::Array {
        let extra = vm.heap.objects[oid as usize].extra as usize;
        if let Some(&v) = vm.heap.arrays[extra].get(idx) {
            if v != Value::EMPTY {
                return Ok(true);
            }
        }
    }
    let key_s = idx.to_string();
    let atom = vm.interner.intern(&key_s);
    if vm.heap.get_prop_chain(oid, atom).is_some() {
        return Ok(true);
    }
    let mut cur = oid;
    while cur != INVALID_OBJ {
        if vm.heap.accessors.contains_key(&(cur, atom)) {
            return Ok(true);
        }
        cur = vm.heap.get_proto(cur);
    }
    Ok(false)
}

/// ECMA-402 §9.2.1 `CanonicalizeLocaleList(locales)`.
fn canonicalize_locale_list(vm: &mut Vm, locales: Value) -> Result<Vec<ParsedLocale>, Value> {
    if locales.is_undefined() {
        return Ok(Vec::new());
    }
    if locales.is_null() {
        return Err(vm.throw_type_error("Cannot convert null to object"));
    }
    if let Some(sid) = locales.as_str_id() {
        let s = vm.heap.str_ref(sid).to_owned();
        let parsed = parse_bcp47(&s).map_err(|m| vm.throw_range_error(format!("{m}: {s}")))?;
        return Ok(vec![parsed]);
    }
    // Check if `locales` is an `Intl.Locale` instance
    if let Some((oid, BRAND_LOCALE)) = get_instance_brand(vm, locales) {
        if let Some(kd) = vm.interner.lookup(P_DATA) {
            if let Some(sid) = vm.heap.get_own_prop(oid, kd).and_then(Value::as_str_id) {
                let s = vm.heap.str_ref(sid).to_owned();
                let parsed = parse_bcp47(&s).map_err(|m| vm.throw_range_error(format!("{m}: {s}")))?;
                return Ok(vec![parsed]);
            }
        }
    }
    // Non-object primitives (number/boolean/symbol/bigint) have no `length` -> empty list
    let Some(oid) = locales.as_obj_id() else {
        return Ok(Vec::new());
    };
    let len_val = get_prop_str(vm, locales, "length")?;
    let len_f = to_number_checked(vm, len_val)?;
    let len: usize = if len_f.is_nan() || len_f <= 0.0 {
        0
    } else if !len_f.is_finite() {
        return Err(vm.throw_range_error("Invalid locales array length"));
    } else {
        len_f.trunc().min(100_000.0) as usize
    };

    let mut seen: Vec<String> = Vec::new();
    let mut out: Vec<ParsedLocale> = Vec::new();
    for k in 0..len {
        if !has_index_prop(vm, oid, k)? {
            continue;
        }
        let k_val = vm.get_elem(locales, Value::from_int(k as i32))?;
        if !k_val.is_str() && !k_val.is_obj() {
            return Err(vm.throw_type_error("Language ID should be string or object"));
        }
        let tag_str = if let Some((loid, BRAND_LOCALE)) = get_instance_brand(vm, k_val) {
            if let Some(kd) = vm.interner.lookup(P_DATA) {
                if let Some(sid) = vm.heap.get_own_prop(loid, kd).and_then(Value::as_str_id) {
                    vm.heap.str_ref(sid).to_owned()
                } else {
                    to_string_checked(vm, k_val)?
                }
            } else {
                to_string_checked(vm, k_val)?
            }
        } else {
            to_string_checked(vm, k_val)?
        };
        let parsed =
            parse_bcp47(&tag_str).map_err(|m| vm.throw_range_error(format!("{m}: {tag_str}")))?;
        let canon = parsed.canonical_tag();
        if !seen.contains(&canon) {
            seen.push(canon);
            out.push(parsed);
        }
    }
    Ok(out)
}

fn coerce_options_to_object(vm: &mut Vm, options: Value, strict_object: bool) -> Result<Option<Value>, Value> {
    if options.is_undefined() {
        return Ok(None);
    }
    if options.is_null() {
        return Err(vm.throw_type_error("Cannot convert null to object"));
    }
    if strict_object && !options.is_obj() {
        return Err(vm.throw_type_error("Options argument must be an object"));
    }
    if options.is_obj() {
        Ok(Some(options))
    } else {
        // Non-null primitive with `CoerceOptionsToObject` has no own option properties
        Ok(None)
    }
}

fn get_string_opt(
    vm: &mut Vm,
    opts: Option<Value>,
    key: &str,
    allowed: &[&str],
) -> Result<Option<String>, Value> {
    let Some(o) = opts else {
        return Ok(None);
    };
    let v = get_prop_str(vm, o, key)?;
    if v.is_undefined() {
        return Ok(None);
    }
    let s = to_string_checked(vm, v)?;
    if !allowed.is_empty() && !allowed.contains(&s.as_str()) {
        return Err(vm.throw_range_error(format!(
            "Value {s} out of range for option {key}"
        )));
    }
    Ok(Some(s))
}

fn get_bool_opt(vm: &mut Vm, opts: Option<Value>, key: &str) -> Result<Option<bool>, Value> {
    let Some(o) = opts else {
        return Ok(None);
    };
    let v = get_prop_str(vm, o, key)?;
    if v.is_undefined() {
        return Ok(None);
    }
    Ok(Some(vm.is_truthy(v)))
}

fn get_int_opt(
    vm: &mut Vm,
    opts: Option<Value>,
    key: &str,
    min: i64,
    max: i64,
) -> Result<Option<i64>, Value> {
    let Some(o) = opts else {
        return Ok(None);
    };
    let v = get_prop_str(vm, o, key)?;
    if v.is_undefined() {
        return Ok(None);
    }
    let n = to_number_checked(vm, v)?;
    if n.is_nan() || n < min as f64 || n > max as f64 {
        return Err(vm.throw_range_error(format!(
            "Option {key} value out of range [{min}, {max}]"
        )));
    }
    Ok(Some(n.floor() as i64))
}

fn supported_locales_of_impl(vm: &mut Vm, args: &[Value]) -> Result<Value, Value> {
    let locales_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let options_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let requested = canonicalize_locale_list(vm, locales_arg)?;
    let opts = coerce_options_to_object(vm, options_arg, false)?;
    let _matcher = get_string_opt(vm, opts, "localeMatcher", &["lookup", "best fit"])?;
    let mut out = Vec::new();
    for req in requested {
        if match_supported_base_locale(&req.base_name()).is_some() {
            out.push(alloc_string_val(vm, req.canonical_tag()));
        }
    }
    Ok(Value::from_obj_id(vm.heap.alloc_array(out)))
}

// ============================================================================
// Startup Installation (17 objects total; all 7 prototypes lazy!)
// ============================================================================

/// Install the global `Intl` namespace and all ECMA-402 constructors on `vm`.
pub fn install_intl(vm: &mut Vm) {
    let intl_obj = vm.heap.alloc_plain_obj();
    set_to_string_tag(vm, intl_obj, "Intl");
    set_global_oid(vm, G_INTL_OBJ, intl_obj);

    // Register `globalThis.Intl` ({ writable: true, enumerable: false, configurable: true })
    let intl_atom = vm.interner.intern("Intl");
    let intl_val = Value::from_obj_id(intl_obj);
    vm.set_global(intl_atom, intl_val);
    vm.heap.set_own_prop(vm.global_obj, intl_atom, intl_val);
    set_prop_attrs(vm, vm.global_obj, intl_atom, true, false, true);

    // 1. Static functions on `Intl` (2 objects)
    def_fn_named_len(vm, intl_obj, "getCanonicalLocales", 1, intl_get_canonical_locales);
    def_fn_named_len(vm, intl_obj, "supportedValuesOf", 1, intl_supported_values_of);

    // 2. Single shared lazy `.prototype` getter reused across all 7 constructors (1 object)
    let g_atom = vm.interner.intern("get prototype");
    let lazy_getter = alloc_builtin_fn(vm, g_atom, 0, intl_lazy_proto_getter);
    set_global_oid(vm, G_LAZY_PROTO_GETTER, lazy_getter);

    // 3. Install 7 constructors (7 objects) + 6 `supportedLocalesOf` (6 objects) = 17 objects total!
    let loc_ctor = install_intl_ctor(vm, intl_obj, lazy_getter, "Locale", 1, intl_locale_ctor, G_LOCALE_CTOR, false);
    let _ = loc_ctor;
    install_intl_ctor(vm, intl_obj, lazy_getter, "NumberFormat", 0, intl_nf_ctor, G_NF_CTOR, true);
    install_intl_ctor(vm, intl_obj, lazy_getter, "DateTimeFormat", 0, intl_dtf_ctor, G_DTF_CTOR, true);
    install_intl_ctor(vm, intl_obj, lazy_getter, "Collator", 0, intl_coll_ctor, G_COLL_CTOR, true);
    install_intl_ctor(vm, intl_obj, lazy_getter, "PluralRules", 0, intl_pr_ctor, G_PR_CTOR, true);
    install_intl_ctor(vm, intl_obj, lazy_getter, "RelativeTimeFormat", 0, intl_rtf_ctor, G_RTF_CTOR, true);
    install_intl_ctor(vm, intl_obj, lazy_getter, "ListFormat", 0, intl_lf_ctor, G_LF_CTOR, true);
    install_intl_ctor(vm, intl_obj, lazy_getter, "Segmenter", 0, intl_seg_ctor, G_SEG_CTOR, true);
}

#[allow(clippy::too_many_arguments)]
fn install_intl_ctor(
    vm: &mut Vm,
    intl_obj: u32,
    lazy_getter: u32,
    name: &str,
    arity: i32,
    func: NativeFnPtr,
    global_key: &str,
    with_supported_locales_of: bool,
) -> u32 {
    let atom = vm.interner.intern(name);
    let ctor = alloc_builtin_fn(vm, atom, arity, func);
    set_global_oid(vm, global_key, ctor);

    vm.heap.accessors.insert(
        (ctor, atoms::PROTOTYPE),
        Accessor {
            getter: Some(Value::from_obj_id(lazy_getter)),
            setter: None,
        },
    );
    vm.heap.mark_obj_accessor(ctor);

    if with_supported_locales_of {
        def_fn_named_len(vm, ctor, "supportedLocalesOf", 1, intl_supported_locales_of);
    }

    vm.heap.set_own_prop(intl_obj, atom, Value::from_obj_id(ctor));
    set_prop_attrs(vm, intl_obj, atom, true, false, true);
    ctor
}

pub(crate) fn try_materialize_lazy_proto(vm: &mut Vm, oid: u32) -> Option<u32> {
    if oid == get_global_oid(vm, G_LOCALE_CTOR) {
        Some(ensure_locale_proto(vm))
    } else if oid == get_global_oid(vm, G_NF_CTOR) {
        Some(ensure_nf_proto(vm))
    } else if oid == get_global_oid(vm, G_DTF_CTOR) {
        Some(ensure_dtf_proto(vm))
    } else if oid == get_global_oid(vm, G_COLL_CTOR) {
        Some(ensure_coll_proto(vm))
    } else if oid == get_global_oid(vm, G_PR_CTOR) {
        Some(ensure_pr_proto(vm))
    } else if oid == get_global_oid(vm, G_RTF_CTOR) {
        Some(ensure_rtf_proto(vm))
    } else if oid == get_global_oid(vm, G_LF_CTOR) {
        Some(ensure_lf_proto(vm))
    } else if oid == get_global_oid(vm, G_SEG_CTOR) {
        Some(ensure_seg_proto(vm))
    } else {
        None
    }
}

pub(crate) fn materialize_all_protos(vm: &mut Vm) {
    let _ = ensure_locale_proto(vm);
    let _ = ensure_nf_proto(vm);
    let _ = ensure_dtf_proto(vm);
    let _ = ensure_coll_proto(vm);
    let _ = ensure_pr_proto(vm);
    let _ = ensure_rtf_proto(vm);
    let _ = ensure_lf_proto(vm);
    let _ = ensure_seg_proto(vm);
}

fn intl_lazy_proto_getter(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(oid) = this.as_obj_id() else {
        return Ok(Value::UNDEFINED);
    };
    match try_materialize_lazy_proto(vm, oid) {
        Some(proto) => Ok(Value::from_obj_id(proto)),
        None => Ok(Value::UNDEFINED),
    }
}

fn intl_supported_locales_of(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    supported_locales_of_impl(vm, args)
}

// ============================================================================
// `Intl.getCanonicalLocales` & `Intl.supportedValuesOf`
// ============================================================================

fn intl_get_canonical_locales(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let locales_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let parsed = canonicalize_locale_list(vm, locales_arg)?;
    let elems: Vec<Value> = parsed
        .into_iter()
        .map(|p| alloc_string_val(vm, p.canonical_tag()))
        .collect();
    Ok(Value::from_obj_id(vm.heap.alloc_array(elems)))
}

fn intl_supported_values_of(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let key_val = args.first().copied().unwrap_or(Value::UNDEFINED);
    let key = to_string_checked(vm, key_val)?;
    let list: Vec<Value> = match key.as_str() {
        "calendar" => SUPPORTED_CALENDARS.iter().map(|&s| alloc_str_val(vm, s)).collect(),
        "collation" => SUPPORTED_COLLATIONS.iter().map(|&s| alloc_str_val(vm, s)).collect(),
        "currency" => SUPPORTED_CURRENCIES.iter().map(|&s| alloc_str_val(vm, s)).collect(),
        "numberingSystem" => NUMBERING_SYSTEM_DIGITS
            .iter()
            .map(|&(s, _)| alloc_str_val(vm, s))
            .collect(),
        "timeZone" => {
            let mut tzs: Vec<String> = IANA_TIMEZONES.iter().map(|e| e.iana.to_owned()).collect();
            for n in 1..=12 {
                tzs.push(format!("Etc/GMT+{n}"));
            }
            for n in 1..=14 {
                tzs.push(format!("Etc/GMT-{n}"));
            }
            tzs.sort();
            tzs.into_iter().map(|s| alloc_string_val(vm, s)).collect()
        }
        "unit" => SUPPORTED_UNITS.iter().map(|&s| alloc_str_val(vm, s)).collect(),
        _ => {
            return Err(vm.throw_range_error(format!(
                "Invalid key {key} for Intl.supportedValuesOf"
            )));
        }
    };
    Ok(Value::from_obj_id(vm.heap.alloc_array(list)))
}

// ============================================================================
// `Intl.Locale`
// ============================================================================

fn ensure_locale_proto(vm: &mut Vm) -> u32 {
    let existing = get_global_oid(vm, G_LOCALE_PROTO);
    if is_valid_oid(existing) {
        return existing;
    }
    let proto = vm.heap.alloc_plain_obj();
    set_global_oid(vm, G_LOCALE_PROTO, proto);
    set_to_string_tag(vm, proto, "Intl.Locale");

    def_fn_named_len(vm, proto, "maximize", 0, locale_maximize);
    def_fn_named_len(vm, proto, "minimize", 0, locale_minimize);
    def_fn_named_len(vm, proto, "toString", 0, locale_to_string);
    def_fn_named_len(vm, proto, "getCalendars", 0, locale_get_calendars);
    def_fn_named_len(vm, proto, "getCollations", 0, locale_get_collations);
    def_fn_named_len(vm, proto, "getHourCycles", 0, locale_get_hour_cycles);
    def_fn_named_len(vm, proto, "getNumberingSystems", 0, locale_get_numbering_systems);
    def_fn_named_len(vm, proto, "getTimeZones", 0, locale_get_time_zones);
    def_fn_named_len(vm, proto, "getTextInfo", 0, locale_get_text_info);
    def_fn_named_len(vm, proto, "getWeekInfo", 0, locale_get_week_info);

    def_accessor(vm, proto, "baseName", Some(locale_get_base_name), None);
    def_accessor(vm, proto, "language", Some(locale_get_language), None);
    def_accessor(vm, proto, "script", Some(locale_get_script), None);
    def_accessor(vm, proto, "region", Some(locale_get_region), None);
    def_accessor(vm, proto, "variants", Some(locale_get_variants), None);
    def_accessor(vm, proto, "calendar", Some(locale_get_calendar), None);
    def_accessor(vm, proto, "collation", Some(locale_get_collation), None);
    def_accessor(vm, proto, "firstDayOfWeek", Some(locale_get_first_day_of_week), None);
    def_accessor(vm, proto, "hourCycle", Some(locale_get_hour_cycle), None);
    def_accessor(vm, proto, "caseFirst", Some(locale_get_case_first), None);
    def_accessor(vm, proto, "numeric", Some(locale_get_numeric), None);
    def_accessor(vm, proto, "numberingSystem", Some(locale_get_numbering_system), None);

    let ctor = get_global_oid(vm, G_LOCALE_CTOR);
    finalize_lazy_prototype(vm, ctor, proto);
    proto
}

fn alloc_locale_obj(vm: &mut Vm, parsed: &ParsedLocale) -> Value {
    let proto = ensure_locale_proto(vm);
    let shape = vm.heap.shapes.root_for_proto(proto);
    let oid = vm.heap.alloc_obj(shape, ObjKind::Plain, NO_EXTRA);
    set_instance_data(vm, oid, BRAND_LOCALE, parsed.canonical_tag());
    Value::from_obj_id(oid)
}

fn intl_locale_ctor(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    if vm.current_new_target.is_undefined() {
        return Err(vm.throw_type_error("Constructor Intl.Locale requires 'new'"));
    }
    let tag_val = args.first().copied().unwrap_or(Value::UNDEFINED);
    if !tag_val.is_str() && !tag_val.is_obj() {
        return Err(vm.throw_type_error("First argument to Intl.Locale must be a string or object"));
    }
    let tag_str = if let Some((oid, BRAND_LOCALE)) = get_instance_brand(vm, tag_val) {
        if let Some(kd) = vm.interner.lookup(P_DATA) {
            if let Some(sid) = vm.heap.get_own_prop(oid, kd).and_then(Value::as_str_id) {
                vm.heap.str_ref(sid).to_owned()
            } else {
                to_string_checked(vm, tag_val)?
            }
        } else {
            to_string_checked(vm, tag_val)?
        }
    } else {
        to_string_checked(vm, tag_val)?
    };
    let mut parsed =
        parse_bcp47(&tag_str).map_err(|m| vm.throw_range_error(format!("{m}: {tag_str}")))?;

    let opts = coerce_options_to_object(vm, args.get(1).copied().unwrap_or(Value::UNDEFINED), false)?;

    // Apply overrides in ECMA-402 §14.1.1 order
    if let Some(lang) = get_string_opt(vm, opts, "language", &[])? {
        let lower = lang.to_ascii_lowercase();
        if !is_valid_language_subtag(&lower) {
            return Err(vm.throw_range_error(format!("Invalid language option: {lang}")));
        }
        parsed.language = lower;
    }
    if let Some(script) = get_string_opt(vm, opts, "script", &[])? {
        if !is_valid_script_subtag(&script) {
            return Err(vm.throw_range_error(format!("Invalid script option: {script}")));
        }
        parsed.script = Some(titlecase_script(&script));
    }
    if let Some(region) = get_string_opt(vm, opts, "region", &[])? {
        if !is_valid_region_subtag(&region) {
            return Err(vm.throw_range_error(format!("Invalid region option: {region}")));
        }
        let up = region.to_ascii_uppercase();
        parsed.region = Some(canonicalize_region_alias(&up).unwrap_or(&up).to_owned());
    }
    if let Some(variants_s) = get_string_opt(vm, opts, "variants", &[])? {
        if variants_s.is_empty() || variants_s.starts_with('-') || variants_s.ends_with('-') {
            return Err(vm.throw_range_error(format!("Invalid variants option: {variants_s}")));
        }
        let mut vs: Vec<String> = Vec::new();
        for seg in variants_s.to_ascii_lowercase().split('-') {
            if !is_valid_variant_subtag(seg) || vs.contains(&seg.to_owned()) {
                return Err(vm.throw_range_error(format!("Invalid variants option: {variants_s}")));
            }
            vs.push(seg.to_owned());
        }
        vs.sort();
        parsed.variants = vs;
    }
    if let Some(cal) = get_string_opt(vm, opts, "calendar", &[])? {
        let low = cal.to_ascii_lowercase();
        if !is_valid_u_value(&low) {
            return Err(vm.throw_range_error(format!("Invalid calendar option: {cal}")));
        }
        let canon = canonicalize_u_value("ca", &low);
        parsed.set_u_keyword("ca", &canon);
    }
    if let Some(coll) = get_string_opt(vm, opts, "collation", &[])? {
        let low = coll.to_ascii_lowercase();
        if !is_valid_u_value(&low) {
            return Err(vm.throw_range_error(format!("Invalid collation option: {coll}")));
        }
        let canon = canonicalize_u_value("co", &low);
        parsed.set_u_keyword("co", &canon);
    }
    if let Some(fw) = get_string_opt(vm, opts, "firstDayOfWeek", &[])? {
        let fw_low = fw.to_ascii_lowercase();
        let norm = match fw_low.as_str() {
            "0" | "7" | "sun" => "sun",
            "1" | "mon" => "mon",
            "2" | "tue" => "tue",
            "3" | "wed" => "wed",
            "4" | "thu" => "thu",
            "5" | "fri" => "fri",
            "6" | "sat" => "sat",
            _ => {
                return Err(vm.throw_range_error(format!("Invalid firstDayOfWeek option: {fw}")));
            }
        };
        parsed.set_u_keyword("fw", norm);
    }
    if let Some(hc) = get_string_opt(vm, opts, "hourCycle", &["h11", "h12", "h23", "h24"])? {
        parsed.set_u_keyword("hc", &hc);
    }
    if let Some(kf) = get_string_opt(vm, opts, "caseFirst", &["upper", "lower", "false"])? {
        parsed.set_u_keyword("kf", &kf);
    }
    if let Some(kn) = get_bool_opt(vm, opts, "numeric")? {
        parsed.set_u_keyword("kn", if kn { "true" } else { "false" });
    }
    if let Some(nu) = get_string_opt(vm, opts, "numberingSystem", &[])? {
        let low = nu.to_ascii_lowercase();
        if !is_valid_u_value(&low) {
            return Err(vm.throw_range_error(format!("Invalid numberingSystem option: {nu}")));
        }
        parsed.set_u_keyword("nu", &low);
    }

    // Re-canonicalize cleanly
    let re = parse_bcp47(&parsed.canonical_tag())
        .map_err(|m| vm.throw_range_error(m))?;
    let default_proto = ensure_locale_proto(vm);
    let proto = crate::builtins::proto_from_new_target(vm, default_proto)?;
    let shape = vm.heap.shapes.root_for_proto(proto);
    let oid = vm.heap.alloc_obj(shape, ObjKind::Plain, NO_EXTRA);
    set_instance_data(vm, oid, BRAND_LOCALE, re.canonical_tag());
    Ok(Value::from_obj_id(oid))
}

fn require_locale(vm: &mut Vm, this: Value) -> Result<ParsedLocale, Value> {
    let (_, tag) = require_brand(vm, this, BRAND_LOCALE, "Intl.Locale")?;
    parse_bcp47(&tag).map_err(|m| vm.throw_range_error(m))
}

fn locale_to_string(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let (_, tag) = require_brand(vm, this, BRAND_LOCALE, "Intl.Locale")?;
    Ok(alloc_string_val(vm, tag))
}

fn locale_maximize(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let p = require_locale(vm, this)?;
    Ok(alloc_locale_obj(vm, &p.maximize()))
}

fn locale_minimize(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let p = require_locale(vm, this)?;
    Ok(alloc_locale_obj(vm, &p.minimize()))
}

fn locale_get_base_name(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let p = require_locale(vm, this)?;
    Ok(alloc_string_val(vm, p.base_name()))
}

fn locale_get_language(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let p = require_locale(vm, this)?;
    Ok(alloc_string_val(vm, p.language))
}

fn locale_get_script(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let p = require_locale(vm, this)?;
    Ok(p.script.map_or(Value::UNDEFINED, |s| alloc_string_val(vm, s)))
}

fn locale_get_region(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let p = require_locale(vm, this)?;
    Ok(p.region.map_or(Value::UNDEFINED, |s| alloc_string_val(vm, s)))
}

fn locale_get_calendar(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let p = require_locale(vm, this)?;
    Ok(p.get_u_keyword("ca")
        .filter(|s| !s.is_empty())
        .map_or(Value::UNDEFINED, |s| alloc_str_val(vm, s)))
}

fn locale_get_collation(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let p = require_locale(vm, this)?;
    Ok(p.get_u_keyword("co")
        .filter(|s| !s.is_empty())
        .map_or(Value::UNDEFINED, |s| alloc_str_val(vm, s)))
}

fn locale_get_hour_cycle(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let p = require_locale(vm, this)?;
    Ok(p.get_u_keyword("hc")
        .filter(|s| !s.is_empty())
        .map_or(Value::UNDEFINED, |s| alloc_str_val(vm, s)))
}

fn locale_get_case_first(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let p = require_locale(vm, this)?;
    Ok(p.get_u_keyword("kf")
        .filter(|s| !s.is_empty())
        .map_or(Value::UNDEFINED, |s| alloc_str_val(vm, s)))
}

fn locale_get_numeric(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let p = require_locale(vm, this)?;
    let kn = match p.get_u_keyword("kn") {
        Some("") | Some("true") => true,
        _ => false,
    };
    Ok(Value::from_bool(kn))
}

fn locale_get_numbering_system(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let p = require_locale(vm, this)?;
    Ok(p.get_u_keyword("nu")
        .filter(|s| !s.is_empty())
        .map_or(Value::UNDEFINED, |s| alloc_str_val(vm, s)))
}

fn locale_get_variants(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let p = require_locale(vm, this)?;
    if p.variants.is_empty() {
        Ok(Value::UNDEFINED)
    } else {
        Ok(alloc_string_val(vm, p.variants.join("-")))
    }
}

fn locale_get_first_day_of_week(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let p = require_locale(vm, this)?;
    Ok(p.get_u_keyword("fw")
        .filter(|s| !s.is_empty())
        .map_or(Value::UNDEFINED, |s| alloc_str_val(vm, s)))
}

/// Extract effective region for `Intl.Locale` info methods: `-u-rg-` > `-u-sd-` > `maximize().region`.
fn effective_info_region(p: &ParsedLocale) -> Option<String> {
    if let Some(rg) = p.get_u_keyword("rg") {
        if rg.len() >= 2 && rg[..2].bytes().all(|b| b.is_ascii_alphabetic()) {
            let up = rg[..2].to_ascii_uppercase();
            return Some(canonicalize_region_alias(&up).unwrap_or(&up).to_owned());
        }
    }
    if let Some(sd) = p.get_u_keyword("sd") {
        if sd.len() >= 2 && sd[..2].bytes().all(|b| b.is_ascii_alphabetic()) {
            let up = sd[..2].to_ascii_uppercase();
            return Some(canonicalize_region_alias(&up).unwrap_or(&up).to_owned());
        }
    }
    p.maximize().region
}

fn locale_get_calendars(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let p = require_locale(vm, this)?;
    let list: Vec<Value> = if let Some(ca) = p.get_u_keyword("ca").filter(|s| !s.is_empty()) {
        vec![alloc_str_val(vm, ca)]
    } else {
        let reg = effective_info_region(&p);
        match reg.as_deref() {
            Some("TH") => vec![alloc_str_val(vm, "buddhist"), alloc_str_val(vm, "gregory")],
            Some("JP") => vec![alloc_str_val(vm, "gregory"), alloc_str_val(vm, "japanese")],
            Some("TW") => vec![alloc_str_val(vm, "gregory"), alloc_str_val(vm, "roc")],
            Some("SA") => vec![alloc_str_val(vm, "islamic-umalqura"), alloc_str_val(vm, "gregory")],
            Some("IR") => vec![alloc_str_val(vm, "persian"), alloc_str_val(vm, "gregory")],
            Some("IL") => vec![alloc_str_val(vm, "gregory"), alloc_str_val(vm, "hebrew")],
            _ => vec![alloc_str_val(vm, "gregory")],
        }
    };
    Ok(Value::from_obj_id(vm.heap.alloc_array(list)))
}

fn locale_get_collations(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let p = require_locale(vm, this)?;
    let list: Vec<Value> = if let Some(co) = p.get_u_keyword("co").filter(|s| !s.is_empty()) {
        vec![alloc_str_val(vm, co)]
    } else {
        match p.language.as_str() {
            "de" => vec![alloc_str_val(vm, "phonebk"), alloc_str_val(vm, "emoji"), alloc_str_val(vm, "eor")],
            "es" => vec![alloc_str_val(vm, "trad"), alloc_str_val(vm, "emoji"), alloc_str_val(vm, "eor")],
            "zh" => vec![alloc_str_val(vm, "pinyin"), alloc_str_val(vm, "stroke"), alloc_str_val(vm, "zhuyin")],
            _ => vec![alloc_str_val(vm, "emoji"), alloc_str_val(vm, "eor")],
        }
    };
    Ok(Value::from_obj_id(vm.heap.alloc_array(list)))
}

fn locale_get_hour_cycles(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let p = require_locale(vm, this)?;
    let list: Vec<Value> = if let Some(hc) = p.get_u_keyword("hc").filter(|s| !s.is_empty()) {
        vec![alloc_str_val(vm, hc)]
    } else {
        let reg = effective_info_region(&p);
        let hc = match reg.as_deref() {
            Some("US" | "CA" | "AU" | "NZ" | "IN" | "PH" | "CO" | "MX" | "EG" | "SA") => "h12",
            _ => "h23",
        };
        vec![alloc_str_val(vm, hc)]
    };
    Ok(Value::from_obj_id(vm.heap.alloc_array(list)))
}

fn locale_get_numbering_systems(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let p = require_locale(vm, this)?;
    let list: Vec<Value> = if let Some(nu) = p.get_u_keyword("nu").filter(|s| !s.is_empty()) {
        vec![alloc_str_val(vm, nu)]
    } else {
        let max = p.maximize();
        let nu = match (max.language.as_str(), max.region.as_deref()) {
            ("ar", Some("EG" | "SA" | "IQ" | "SY")) => "arab",
            ("fa", _) => "arabext",
            ("bn", _) => "beng",
            _ => "latn",
        };
        vec![alloc_str_val(vm, nu)]
    };
    Ok(Value::from_obj_id(vm.heap.alloc_array(list)))
}

fn locale_get_time_zones(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let p = require_locale(vm, this)?;
    let Some(ref reg) = p.region else {
        return Ok(Value::UNDEFINED);
    };
    let zones: &[&str] = match reg.as_str() {
        "BR" => &["America/Bahia", "America/Belem", "America/Cuiaba", "America/Fortaleza", "America/Manaus", "America/Noronha", "America/Recife", "America/Rio_Branco", "America/Sao_Paulo"],
        "US" => &["America/Anchorage", "America/Chicago", "America/Denver", "America/Los_Angeles", "America/New_York", "America/Phoenix", "Pacific/Honolulu"],
        "GB" => &["Europe/London"],
        "FR" => &["Europe/Paris"],
        "DE" => &["Europe/Berlin"],
        "ES" => &["Europe/Madrid"],
        "PT" => &["Europe/Lisbon"],
        "IT" => &["Europe/Rome"],
        "JP" => &["Asia/Tokyo"],
        "CN" => &["Asia/Shanghai"],
        "KR" => &["Asia/Seoul"],
        "AU" => &["Australia/Brisbane", "Australia/Melbourne", "Australia/Perth", "Australia/Sydney"],
        "CA" => &["America/Halifax", "America/Toronto", "America/Vancouver"],
        "AR" => &["America/Argentina/Buenos_Aires"],
        "MX" => &["America/Mexico_City"],
        "RU" => &["Europe/Moscow"],
        "IN" => &["Asia/Kolkata"],
        "NZ" => &["Pacific/Auckland"],
        _ => &[],
    };
    let elems: Vec<Value> = zones.iter().map(|&z| alloc_str_val(vm, z)).collect();
    Ok(Value::from_obj_id(vm.heap.alloc_array(elems)))
}

fn locale_get_text_info(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let p = require_locale(vm, this)?;
    let dir = match p.language.as_str() {
        "ar" | "he" | "fa" | "ur" | "ps" | "sd" | "ug" | "yi" | "dv" => "rtl",
        _ => "ltr",
    };
    let o = vm.heap.alloc_plain_obj();
    let v = alloc_str_val(vm, dir);
    set_data_prop(vm, o, "direction", v);
    Ok(Value::from_obj_id(o))
}

fn locale_get_week_info(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let p = require_locale(vm, this)?;
    let reg_owned = effective_info_region(&p);
    let region = reg_owned.as_deref().unwrap_or("001");
    let first_day: i32 = match p.get_u_keyword("fw") {
        Some("mon") => 1,
        Some("tue") => 2,
        Some("wed") => 3,
        Some("thu") => 4,
        Some("fri") => 5,
        Some("sat") => 6,
        Some("sun") => 7,
        _ => match region {
            "US" | "BR" | "CA" | "JP" | "MX" | "CN" | "KR" | "IL" | "ZA" | "IN" | "PH" | "TW" | "HK" => 7,
            "EG" | "AF" | "IR" | "IQ" | "SY" => 6,
            _ => 1,
        },
    };
    let weekend: Vec<Value> = match region {
        "IL" | "SA" | "EG" | "IQ" | "JO" | "KW" | "BH" | "OM" | "QA" | "SY" | "YE" => {
            vec![Value::from_int(5), Value::from_int(6)]
        }
        "IR" | "AF" => vec![Value::from_int(5)],
        _ => vec![Value::from_int(6), Value::from_int(7)],
    };
    let o = vm.heap.alloc_plain_obj();
    set_data_prop(vm, o, "firstDay", Value::from_int(first_day));
    let wk = Value::from_obj_id(vm.heap.alloc_array(weekend));
    set_data_prop(vm, o, "weekend", wk);
    Ok(Value::from_obj_id(o))
}

// ============================================================================
// `Intl.NumberFormat` & `format_number_locale`
// ============================================================================

fn ensure_nf_proto(vm: &mut Vm) -> u32 {
    let existing = get_global_oid(vm, G_NF_PROTO);
    if is_valid_oid(existing) {
        return existing;
    }
    let proto = vm.heap.alloc_plain_obj();
    set_global_oid(vm, G_NF_PROTO, proto);
    set_to_string_tag(vm, proto, "Intl.NumberFormat");

    def_accessor(vm, proto, "format", Some(nf_get_format), None);
    def_fn_named_len(vm, proto, "formatToParts", 1, nf_format_to_parts);
    def_fn_named_len(vm, proto, "formatRange", 2, nf_format_range);
    def_fn_named_len(vm, proto, "formatRangeToParts", 2, nf_format_range_to_parts);
    def_fn_named_len(vm, proto, "resolvedOptions", 0, nf_resolved_options);

    let ctor = get_global_oid(vm, G_NF_CTOR);
    finalize_lazy_prototype(vm, ctor, proto);
    proto
}

fn parse_nf_config(
    vm: &mut Vm,
    locales_arg: Value,
    options_arg: Value,
) -> Result<NumberFormatConfig, Value> {
    let requested = canonicalize_locale_list(vm, locales_arg)?;
    let opts = coerce_options_to_object(vm, options_arg, false)?;

    let _locale_matcher = get_string_opt(vm, opts, "localeMatcher", &["lookup", "best fit"])?;
    let nu_opt = get_string_opt(vm, opts, "numberingSystem", &[])?;
    if let Some(ref nu) = nu_opt {
        if !is_valid_u_value(&nu.to_ascii_lowercase()) {
            return Err(vm.throw_range_error(format!("Invalid numberingSystem: {nu}")));
        }
    }

    let (mut base_locale, matched_req) = resolve_locale(&requested);
    let nu_from_tag = matched_req
        .as_ref()
        .and_then(|p| p.get_u_keyword("nu"))
        .filter(|s| is_supported_numbering_system(s))
        .map(str::to_owned);
    let nu_from_opt = nu_opt
        .map(|s| s.to_ascii_lowercase())
        .filter(|s| is_supported_numbering_system(s));
    let (numbering_system, nu_resolved_from_tag) = if let Some(opt_nu) = nu_from_opt {
        let same_as_tag = nu_from_tag.as_deref() == Some(opt_nu.as_str());
        (opt_nu, same_as_tag)
    } else if let Some(tag_nu) = nu_from_tag {
        (tag_nu, true)
    } else {
        ("latn".to_owned(), false)
    };
    if nu_resolved_from_tag {
        base_locale.push_str("-u-nu-");
        base_locale.push_str(&numbering_system);
    }

    let style = get_string_opt(
        vm,
        opts,
        "style",
        &["decimal", "percent", "currency", "unit"],
    )?
    .unwrap_or_else(|| "decimal".to_owned());

    let currency_opt = get_string_opt(vm, opts, "currency", &[])?;
    let currency = if let Some(c) = currency_opt {
        if c.len() != 3 || !is_ascii_alpha(&c) {
            return Err(vm.throw_range_error(format!("Invalid currency code: {c}")));
        }
        Some(c.to_ascii_uppercase())
    } else {
        None
    };
    if style == "currency" && currency.is_none() {
        return Err(vm.throw_type_error("Currency code is required with currency style"));
    }

    let currency_display = get_string_opt(
        vm,
        opts,
        "currencyDisplay",
        &["code", "symbol", "narrowSymbol", "name"],
    )?
    .unwrap_or_else(|| "symbol".to_owned());

    let currency_sign = get_string_opt(vm, opts, "currencySign", &["standard", "accounting"])?
        .unwrap_or_else(|| "standard".to_owned());

    let unit_opt = get_string_opt(vm, opts, "unit", &[])?;
    if let Some(ref u) = unit_opt {
        if !is_valid_unit_identifier(u) {
            return Err(vm.throw_range_error(format!("Invalid unit argument: {u}")));
        }
    }
    if style == "unit" && unit_opt.is_none() {
        return Err(vm.throw_type_error("Unit is required with unit style"));
    }
    let unit_display = get_string_opt(vm, opts, "unitDisplay", &["short", "narrow", "long"])?
        .unwrap_or_else(|| "short".to_owned());

    let min_int_digits = get_int_opt(vm, opts, "minimumIntegerDigits", 1, 21)?
        .unwrap_or(1) as u8;
    let mnfd_opt = get_int_opt(vm, opts, "minimumFractionDigits", 0, 100)?.map(|v| v as u8);
    let mxfd_opt = get_int_opt(vm, opts, "maximumFractionDigits", 0, 100)?.map(|v| v as u8);
    let mnsd_opt = get_int_opt(vm, opts, "minimumSignificantDigits", 1, 21)?.map(|v| v as u8);
    let mxsd_opt = get_int_opt(vm, opts, "maximumSignificantDigits", 1, 21)?.map(|v| v as u8);

    let rounding_increment = get_int_opt(vm, opts, "roundingIncrement", 1, 5000)?.unwrap_or(1) as u32;
    const VALID_INCREMENTS: &[u32] = &[
        1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 2500, 5000,
    ];
    if !VALID_INCREMENTS.contains(&rounding_increment) {
        return Err(vm.throw_range_error(format!(
            "Invalid roundingIncrement: {rounding_increment}"
        )));
    }

    let rounding_mode = get_string_opt(
        vm,
        opts,
        "roundingMode",
        &[
            "ceil", "floor", "expand", "trunc", "halfCeil", "halfFloor", "halfExpand",
            "halfTrunc", "halfEven",
        ],
    )?
    .unwrap_or_else(|| "halfExpand".to_owned());

    let rounding_priority = get_string_opt(
        vm,
        opts,
        "roundingPriority",
        &["auto", "morePrecision", "lessPrecision"],
    )?
    .unwrap_or_else(|| "auto".to_owned());

    let trailing_zero_display = get_string_opt(
        vm,
        opts,
        "trailingZeroDisplay",
        &["auto", "stripIfInteger"],
    )?
    .unwrap_or_else(|| "auto".to_owned());

    let notation = get_string_opt(
        vm,
        opts,
        "notation",
        &["standard", "scientific", "engineering", "compact"],
    )?
    .unwrap_or_else(|| "standard".to_owned());

    let compact_display = get_string_opt(vm, opts, "compactDisplay", &["short", "long"])?
        .unwrap_or_else(|| "short".to_owned());

    // `useGrouping` supports boolean OR string ("always" | "auto" | "min2" | "false" | "true")
    let use_grouping = if let Some(o) = opts {
        let v = get_prop_str(vm, o, "useGrouping")?;
        if v.is_undefined() {
            if notation == "compact" {
                "min2".to_owned()
            } else {
                "auto".to_owned()
            }
        } else if v.is_bool() {
            if v == Value::TRUE {
                "always".to_owned()
            } else {
                "false".to_owned()
            }
        } else if v.is_null() {
            "false".to_owned()
        } else {
            let s = to_string_checked(vm, v)?;
            match s.as_str() {
                "always" | "auto" | "min2" => s,
                "false" => "false".to_owned(),
                "true" => "auto".to_owned(),
                _ => {
                    if !vm.is_truthy(v) {
                        "false".to_owned()
                    } else {
                        return Err(vm.throw_range_error(format!("Invalid useGrouping: {s}")));
                    }
                }
            }
        }
    } else if notation == "compact" {
        "min2".to_owned()
    } else {
        "auto".to_owned()
    };

    let sign_display = get_string_opt(
        vm,
        opts,
        "signDisplay",
        &["auto", "never", "always", "exceptZero", "negative"],
    )?
    .unwrap_or_else(|| "auto".to_owned());

    // Resolve digit defaults per ECMA-402 SetNumberFormatDigitOptions
    let has_sd = mnsd_opt.is_some() || mxsd_opt.is_some();
    let has_fd = mnfd_opt.is_some() || mxfd_opt.is_some();
    let (default_mnfd, default_mxfd) = if style == "currency" && notation == "standard" {
        let d = currency_minor_digits(currency.as_deref().unwrap_or("USD"));
        (d, d)
    } else if style == "percent" {
        (0u8, 0u8)
    } else if notation == "compact" {
        (0u8, 0u8)
    } else {
        (0u8, 3u8)
    };

    let mut min_frac_digits = None;
    let mut max_frac_digits = None;
    let mut min_sig_digits = None;
    let mut max_sig_digits = None;
    let mut eff_priority = rounding_priority;

    if has_sd {
        let mn = mnsd_opt.unwrap_or(1);
        let mx = mxsd_opt.unwrap_or(21);
        if mn > mx {
            return Err(vm.throw_range_error(
                "minimumSignificantDigits cannot exceed maximumSignificantDigits",
            ));
        }
        min_sig_digits = Some(mn);
        max_sig_digits = Some(mx);
    }

    if has_fd || !has_sd || eff_priority != "auto" {
        if has_fd || !has_sd {
            let mn = match (mnfd_opt, mxfd_opt) {
                (Some(mn), _) => mn,
                (None, Some(mx)) => default_mnfd.min(mx),
                (None, None) => default_mnfd,
            };
            let mx = match (mnfd_opt, mxfd_opt) {
                (_, Some(mx)) => mx,
                (Some(mn), None) => mn.max(default_mxfd),
                (None, None) => default_mxfd,
            };
            if mn > mx {
                return Err(vm.throw_range_error(
                    "minimumFractionDigits cannot exceed maximumFractionDigits",
                ));
            }
            if !has_sd || eff_priority != "auto" {
                min_frac_digits = Some(mn);
                max_frac_digits = Some(mx);
            }
        }
    }

    // Compact notation default: 0 frac digits + 1..=2 sig digits with `morePrecision`
    if notation == "compact" && !has_sd && !has_fd {
        min_frac_digits = Some(0);
        max_frac_digits = Some(0);
        min_sig_digits = Some(1);
        max_sig_digits = Some(2);
        eff_priority = "morePrecision".to_owned();
    }

    if rounding_increment != 1 {
        if eff_priority != "auto" || min_sig_digits.is_some() || max_sig_digits.is_some() {
            return Err(vm.throw_type_error(
                "roundingIncrement cannot be used with significant digits or roundingPriority",
            ));
        }
        if min_frac_digits != max_frac_digits {
            return Err(vm.throw_range_error(
                "roundingIncrement requires minimumFractionDigits === maximumFractionDigits",
            ));
        }
    }

    Ok(NumberFormatConfig {
        locale: base_locale,
        numbering_system,
        style,
        currency,
        currency_display,
        currency_sign,
        unit: unit_opt,
        unit_display,
        min_int_digits,
        min_frac_digits,
        max_frac_digits,
        min_sig_digits,
        max_sig_digits,
        use_grouping,
        notation,
        compact_display,
        sign_display,
        rounding_increment,
        rounding_mode,
        rounding_priority: eff_priority,
        trailing_zero_display,
    })
}

fn value_to_decimal_val(vm: &mut Vm, val: Value) -> Result<DecimalVal, Value> {
    if val.is_int() {
        return Ok(DecimalVal::from_f64(val.as_int_unchecked() as f64));
    }
    if let Some(f) = val.as_f64() {
        return Ok(DecimalVal::from_f64(f));
    }
    if let Some(bid) = val.as_bigint_id() {
        let s = vm.heap.bigints[bid as usize].to_decimal_string();
        return Ok(DecimalVal::from_decimal_str(&s).unwrap_or_else(|| DecimalVal::from_f64(f64::NAN)));
    }
    if let Some(sid) = val.as_str_id() {
        let s = vm.heap.str_ref(sid).to_owned();
        if let Some(dv) = DecimalVal::from_decimal_str(&s) {
            return Ok(dv);
        }
        return Ok(DecimalVal::from_f64(to_number_checked(vm, val)?));
    }
    let prim = to_primitive(vm, val, true)?;
    if let Some(bid) = prim.as_bigint_id() {
        let s = vm.heap.bigints[bid as usize].to_decimal_string();
        return Ok(DecimalVal::from_decimal_str(&s).unwrap_or_else(|| DecimalVal::from_f64(f64::NAN)));
    }
    if let Some(sid) = prim.as_str_id() {
        let s = vm.heap.str_ref(sid).to_owned();
        if let Some(dv) = DecimalVal::from_decimal_str(&s) {
            return Ok(dv);
        }
    }
    let n = to_number_checked(vm, prim)?;
    Ok(DecimalVal::from_f64(n))
}

fn intl_nf_ctor(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let locales_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let options_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let cfg = parse_nf_config(vm, locales_arg, options_arg)?;
    let default_proto = ensure_nf_proto(vm);
    let proto = crate::builtins::proto_from_new_target(vm, default_proto)?;
    let shape = vm.heap.shapes.root_for_proto(proto);
    let oid = vm.heap.alloc_obj(shape, ObjKind::Plain, NO_EXTRA);
    set_instance_data(vm, oid, BRAND_NF, cfg.encode());
    Ok(Value::from_obj_id(oid))
}

fn nf_format_raw(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (_, data) = require_brand(vm, this, BRAND_NF, "Intl.NumberFormat")?;
    let cfg = NumberFormatConfig::decode(&data);
    let x = args.first().copied().unwrap_or(Value::UNDEFINED);
    let dv = value_to_decimal_val(vm, x)?;
    let parts = format_number_parts(&dv, &cfg);
    Ok(alloc_string_val(vm, concat_parts(&parts)))
}

fn get_or_alloc_bound_method(
    vm: &mut Vm,
    inst_oid: u32,
    raw_global_key: &str,
    raw_fn: NativeFnPtr,
    arity: i32,
) -> Value {
    let k_bound = vm.interner.intern(P_BOUND_FN);
    if let Some(existing) = vm.heap.get_own_prop(inst_oid, k_bound) {
        if existing.is_obj() {
            return existing;
        }
    }
    let mut target = get_global_oid(vm, raw_global_key);
    if !is_valid_oid(target) {
        target = vm.heap.alloc_native_fn(atoms::EMPTY, raw_fn);
        set_global_oid(vm, raw_global_key, target);
    }
    let boid = vm.heap.alloc_bound_fn(BoundFnData {
        target,
        bound_this: Value::from_obj_id(inst_oid),
        bound_args: Vec::new(),
    });
    def_fn_meta(vm, boid, "", arity);
    let bval = Value::from_obj_id(boid);
    vm.heap.set_own_prop(inst_oid, k_bound, bval);
    bval
}

fn nf_get_format(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let (oid, _) = require_brand(vm, this, BRAND_NF, "Intl.NumberFormat")?;
    Ok(get_or_alloc_bound_method(vm, oid, G_NF_FMT_RAW, nf_format_raw, 1))
}

fn nf_format_to_parts(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (_, data) = require_brand(vm, this, BRAND_NF, "Intl.NumberFormat")?;
    let cfg = NumberFormatConfig::decode(&data);
    let x = args.first().copied().unwrap_or(Value::UNDEFINED);
    let dv = value_to_decimal_val(vm, x)?;
    let parts = format_number_parts(&dv, &cfg);
    Ok(parts_to_js_array(vm, &parts))
}

fn parse_nf_range_args(vm: &mut Vm, args: &[Value]) -> Result<(DecimalVal, DecimalVal), Value> {
    let start_v = args.first().copied().unwrap_or(Value::UNDEFINED);
    let end_v = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    if start_v.is_undefined() || end_v.is_undefined() {
        return Err(vm.throw_type_error("formatRange requires start and end arguments"));
    }
    let a = value_to_decimal_val(vm, start_v)?;
    let b = value_to_decimal_val(vm, end_v)?;
    if a.special == SpecialNum::NaN || b.special == SpecialNum::NaN {
        return Err(vm.throw_range_error("Invalid NaN argument to formatRange"));
    }
    Ok((a, b))
}

fn nf_format_range(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (_, data) = require_brand(vm, this, BRAND_NF, "Intl.NumberFormat")?;
    let cfg = NumberFormatConfig::decode(&data);
    let (a, b) = parse_nf_range_args(vm, args)?;
    let parts = format_number_range_parts(&a, &b, &cfg);
    Ok(alloc_string_val(vm, concat_parts(&parts)))
}

fn nf_format_range_to_parts(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (_, data) = require_brand(vm, this, BRAND_NF, "Intl.NumberFormat")?;
    let cfg = NumberFormatConfig::decode(&data);
    let (a, b) = parse_nf_range_args(vm, args)?;
    let parts = format_number_range_parts(&a, &b, &cfg);
    Ok(parts_to_js_array(vm, &parts))
}

fn nf_resolved_options(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let (_, data) = require_brand(vm, this, BRAND_NF, "Intl.NumberFormat")?;
    let cfg = NumberFormatConfig::decode(&data);
    let o = vm.heap.alloc_plain_obj();
    let v = alloc_str_val(vm, &cfg.locale);
    set_data_prop(vm, o, "locale", v);
    let v = alloc_str_val(vm, &cfg.numbering_system);
    set_data_prop(vm, o, "numberingSystem", v);
    let v = alloc_str_val(vm, &cfg.style);
    set_data_prop(vm, o, "style", v);
    if cfg.style == "currency" {
        if let Some(ref c) = cfg.currency {
            let v = alloc_str_val(vm, c);
            set_data_prop(vm, o, "currency", v);
        }
        let v = alloc_str_val(vm, &cfg.currency_display);
        set_data_prop(vm, o, "currencyDisplay", v);
        let v = alloc_str_val(vm, &cfg.currency_sign);
        set_data_prop(vm, o, "currencySign", v);
    } else if cfg.style == "unit" {
        if let Some(ref u) = cfg.unit {
            let v = alloc_str_val(vm, u);
            set_data_prop(vm, o, "unit", v);
        }
        let v = alloc_str_val(vm, &cfg.unit_display);
        set_data_prop(vm, o, "unitDisplay", v);
    }
    set_data_prop(vm, o, "minimumIntegerDigits", Value::from_int(cfg.min_int_digits as i32));
    if let Some(v) = cfg.min_frac_digits {
        set_data_prop(vm, o, "minimumFractionDigits", Value::from_int(v as i32));
    }
    if let Some(v) = cfg.max_frac_digits {
        set_data_prop(vm, o, "maximumFractionDigits", Value::from_int(v as i32));
    }
    if let Some(v) = cfg.min_sig_digits {
        set_data_prop(vm, o, "minimumSignificantDigits", Value::from_int(v as i32));
    }
    if let Some(v) = cfg.max_sig_digits {
        set_data_prop(vm, o, "maximumSignificantDigits", Value::from_int(v as i32));
    }
    let ug_val = if cfg.use_grouping == "false" {
        Value::FALSE
    } else {
        alloc_str_val(vm, &cfg.use_grouping)
    };
    set_data_prop(vm, o, "useGrouping", ug_val);
    let v = alloc_str_val(vm, &cfg.notation);
    set_data_prop(vm, o, "notation", v);
    if cfg.notation == "compact" {
        let v = alloc_str_val(vm, &cfg.compact_display);
        set_data_prop(vm, o, "compactDisplay", v);
    }
    let v = alloc_str_val(vm, &cfg.sign_display);
    set_data_prop(vm, o, "signDisplay", v);
    set_data_prop(vm, o, "roundingIncrement", Value::from_int(cfg.rounding_increment as i32));
    let v = alloc_str_val(vm, &cfg.rounding_mode);
    set_data_prop(vm, o, "roundingMode", v);
    let v = alloc_str_val(vm, &cfg.rounding_priority);
    set_data_prop(vm, o, "roundingPriority", v);
    let v = alloc_str_val(vm, &cfg.trailing_zero_display);
    set_data_prop(vm, o, "trailingZeroDisplay", v);
    Ok(Value::from_obj_id(o))
}

/// Format a JS `Number` for `Number.prototype.toLocaleString(locales, options)`.
pub fn format_number_locale(
    vm: &mut Vm,
    value: f64,
    args: &[Value],
) -> Result<Option<String>, Value> {
    let locales_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let options_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let cfg = parse_nf_config(vm, locales_arg, options_arg)?;
    let dv = DecimalVal::from_f64(value);
    let parts = format_number_parts(&dv, &cfg);
    Ok(Some(concat_parts(&parts)))
}

// ============================================================================
// `Intl.DateTimeFormat` & `format_date_locale`
// ============================================================================

fn ensure_dtf_proto(vm: &mut Vm) -> u32 {
    let existing = get_global_oid(vm, G_DTF_PROTO);
    if is_valid_oid(existing) {
        return existing;
    }
    let proto = vm.heap.alloc_plain_obj();
    set_global_oid(vm, G_DTF_PROTO, proto);
    set_to_string_tag(vm, proto, "Intl.DateTimeFormat");

    def_accessor(vm, proto, "format", Some(dtf_get_format), None);
    def_fn_named_len(vm, proto, "formatToParts", 1, dtf_format_to_parts);
    def_fn_named_len(vm, proto, "formatRange", 2, dtf_format_range);
    def_fn_named_len(vm, proto, "formatRangeToParts", 2, dtf_format_range_to_parts);
    def_fn_named_len(vm, proto, "resolvedOptions", 0, dtf_resolved_options);

    let ctor = get_global_oid(vm, G_DTF_CTOR);
    finalize_lazy_prototype(vm, ctor, proto);
    proto
}

fn parse_dtf_config(
    vm: &mut Vm,
    locales_arg: Value,
    options_arg: Value,
    default_mode: &str, // "date" (default for ctor / toLocaleDateString), "time", or "all"
) -> Result<DateTimeFormatConfig, Value> {
    let requested = canonicalize_locale_list(vm, locales_arg)?;
    let opts = coerce_options_to_object(vm, options_arg, false)?;

    let _locale_matcher = get_string_opt(vm, opts, "localeMatcher", &["lookup", "best fit"])?;

    let cal_opt = get_string_opt(vm, opts, "calendar", &[])?;
    if let Some(ref c) = cal_opt {
        if !is_valid_u_value(&c.to_ascii_lowercase()) {
            return Err(vm.throw_range_error(format!("Invalid calendar: {c}")));
        }
    }
    let nu_opt = get_string_opt(vm, opts, "numberingSystem", &[])?;
    if let Some(ref nu) = nu_opt {
        if !is_valid_u_value(&nu.to_ascii_lowercase()) {
            return Err(vm.throw_range_error(format!("Invalid numberingSystem: {nu}")));
        }
    }
    let hour12_opt = get_bool_opt(vm, opts, "hour12")?;
    let hc_opt = get_string_opt(vm, opts, "hourCycle", &["h11", "h12", "h23", "h24"])?;

    let (base_locale, matched_req) = resolve_locale(&requested);

    let cal_from_tag = matched_req
        .as_ref()
        .and_then(|p| p.get_u_keyword("ca"))
        .filter(|s| SUPPORTED_CALENDARS.contains(s))
        .map(str::to_owned);
    let calendar = cal_opt
        .map(|s| canonicalize_u_value("ca", &s.to_ascii_lowercase()))
        .filter(|s| SUPPORTED_CALENDARS.contains(&s.as_str()))
        .or(cal_from_tag)
        .unwrap_or_else(|| "gregory".to_owned());

    let nu_from_tag = matched_req
        .as_ref()
        .and_then(|p| p.get_u_keyword("nu"))
        .filter(|s| is_supported_numbering_system(s))
        .map(str::to_owned);
    let numbering_system = nu_opt
        .map(|s| s.to_ascii_lowercase())
        .filter(|s| is_supported_numbering_system(s))
        .or(nu_from_tag)
        .unwrap_or_else(|| "latn".to_owned());

    let tz_opt = get_string_opt(vm, opts, "timeZone", &[])?;
    let time_zone = if let Some(tz) = tz_opt {
        canonicalize_timezone(&tz).map_err(|m| vm.throw_range_error(format!("{m}: {tz}")))?
    } else {
        default_timezone()
    };

    let weekday = get_string_opt(vm, opts, "weekday", &["narrow", "short", "long"])?;
    let era = get_string_opt(vm, opts, "era", &["narrow", "short", "long"])?;
    let year = get_string_opt(vm, opts, "year", &["2-digit", "numeric"])?;
    let month = get_string_opt(
        vm,
        opts,
        "month",
        &["2-digit", "numeric", "narrow", "short", "long"],
    )?;
    let day = get_string_opt(vm, opts, "day", &["2-digit", "numeric"])?;
    let day_period = get_string_opt(vm, opts, "dayPeriod", &["narrow", "short", "long"])?;
    let hour = get_string_opt(vm, opts, "hour", &["2-digit", "numeric"])?;
    let minute = get_string_opt(vm, opts, "minute", &["2-digit", "numeric"])?;
    let second = get_string_opt(vm, opts, "second", &["2-digit", "numeric"])?;
    let frac_digits = get_int_opt(vm, opts, "fractionalSecondDigits", 1, 3)?.map(|v| v as u8);
    let time_zone_name = get_string_opt(
        vm,
        opts,
        "timeZoneName",
        &[
            "short",
            "long",
            "shortOffset",
            "longOffset",
            "shortGeneric",
            "longGeneric",
        ],
    )?;
    let _format_matcher = get_string_opt(vm, opts, "formatMatcher", &["basic", "best fit"])?;
    let date_style = get_string_opt(vm, opts, "dateStyle", &["full", "long", "medium", "short"])?;
    let time_style = get_string_opt(vm, opts, "timeStyle", &["full", "long", "medium", "short"])?;

    let has_explicit = weekday.is_some()
        || era.is_some()
        || year.is_some()
        || month.is_some()
        || day.is_some()
        || day_period.is_some()
        || hour.is_some()
        || minute.is_some()
        || second.is_some()
        || frac_digits.is_some()
        || time_zone_name.is_some();

    if (date_style.is_some() || time_style.is_some()) && has_explicit {
        return Err(vm.throw_type_error(
            "Invalid option: dateStyle/timeStyle cannot be combined with explicit date/time fields",
        ));
    }
    if default_mode == "date" && time_style.is_some() {
        return Err(vm.throw_type_error(
            "Invalid option: timeStyle cannot be used with toLocaleDateString",
        ));
    }
    if default_mode == "time" && date_style.is_some() {
        return Err(vm.throw_type_error(
            "Invalid option: dateStyle cannot be used with toLocaleTimeString",
        ));
    }

    let mut eff_year = year;
    let mut eff_month = month;
    let mut eff_day = day;
    let mut eff_hour = hour;
    let mut eff_minute = minute;
    let mut eff_second = second;

    // Default fields when neither dateStyle/timeStyle nor explicit date/time fields are given
    let has_date_fields = weekday.is_some() || eff_year.is_some() || eff_month.is_some() || eff_day.is_some();
    let has_time_fields = day_period.is_some()
        || eff_hour.is_some()
        || eff_minute.is_some()
        || eff_second.is_some()
        || frac_digits.is_some();

    if date_style.is_none() && time_style.is_none() {
        match default_mode {
            "all" => {
                if !has_date_fields && !has_time_fields {
                    let pad2 = lang_of(&base_locale) == "pt"
                        || is_iso_ymd_locale(lang_of(&base_locale), region_of(&base_locale));
                    eff_year = Some("numeric".to_owned());
                    eff_month = Some(if pad2 { "2-digit" } else { "numeric" }.to_owned());
                    eff_day = Some(if pad2 { "2-digit" } else { "numeric" }.to_owned());
                    eff_hour = Some("numeric".to_owned());
                    eff_minute = Some("2-digit".to_owned());
                    eff_second = Some("2-digit".to_owned());
                }
            }
            "time" => {
                if !has_time_fields {
                    eff_hour = Some("numeric".to_owned());
                    eff_minute = Some("2-digit".to_owned());
                    eff_second = Some("2-digit".to_owned());
                }
            }
            // "date" or constructor default
            _ => {
                if !has_date_fields && !has_time_fields {
                    let lang = lang_of(&base_locale);
                    let reg = region_of(&base_locale);
                    let pt_or_dmy2 = matches!(lang, "pt" | "fr" | "it" | "ru" | "tr" | "hu")
                        || (lang == "en" && matches!(reg, Some("GB" | "AU")))
                        || is_iso_ymd_locale(lang, reg);
                    eff_year = Some("numeric".to_owned());
                    eff_month = Some(if pt_or_dmy2 { "2-digit" } else { "numeric" }.to_owned());
                    eff_day = Some(if pt_or_dmy2 { "2-digit" } else { "numeric" }.to_owned());
                }
            }
        }
    }

    // Resolve `hourCycle` & `hour12` whenever time formatting is active
    let has_hour = eff_hour.is_some() || time_style.is_some();
    let (hour_cycle, hour12) = if has_hour {
        let tag_hc = matched_req
            .as_ref()
            .and_then(|p| p.get_u_keyword("hc"))
            .filter(|s| matches!(*s, "h11" | "h12" | "h23" | "h24"));
        let hc = if let Some(h12) = hour12_opt {
            if h12 {
                "h12".to_owned()
            } else {
                "h23".to_owned()
            }
        } else if let Some(h) = hc_opt {
            h
        } else if let Some(h) = tag_hc {
            h.to_owned()
        } else {
            default_hour_cycle_for(&base_locale).to_owned()
        };
        let is_12 = matches!(hc.as_str(), "h11" | "h12");
        (Some(hc), Some(is_12))
    } else {
        (None, None)
    };

    Ok(DateTimeFormatConfig {
        locale: base_locale,
        calendar,
        numbering_system,
        time_zone,
        hour_cycle,
        hour12,
        date_style,
        time_style,
        weekday,
        era,
        year: eff_year,
        month: eff_month,
        day: eff_day,
        day_period,
        hour: eff_hour,
        minute: eff_minute,
        second: eff_second,
        fractional_second_digits: frac_digits,
        time_zone_name,
    })
}

fn value_to_time_ms(vm: &mut Vm, val: Value) -> Result<f64, Value> {
    if val.is_undefined() {
        return Ok(vm.current_now_ms());
    }
    if let Some(oid) = val.as_obj_id() {
        let o = vm.heap.objects[oid as usize];
        if o.kind == ObjKind::Date {
            return Ok(vm.heap.dates[o.extra as usize]);
        }
    }
    to_number_checked(vm, val)
}

fn intl_dtf_ctor(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let locales_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let options_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let cfg = parse_dtf_config(vm, locales_arg, options_arg, "ctor")?;
    let default_proto = ensure_dtf_proto(vm);
    let proto = crate::builtins::proto_from_new_target(vm, default_proto)?;
    let shape = vm.heap.shapes.root_for_proto(proto);
    let oid = vm.heap.alloc_obj(shape, ObjKind::Plain, NO_EXTRA);
    set_instance_data(vm, oid, BRAND_DTF, cfg.encode());
    Ok(Value::from_obj_id(oid))
}

fn dtf_format_raw(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (_, data) = require_brand(vm, this, BRAND_DTF, "Intl.DateTimeFormat")?;
    let cfg = DateTimeFormatConfig::decode(&data);
    let ms = value_to_time_ms(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    let parts = format_datetime_parts(ms, &cfg).map_err(|m| vm.throw_range_error(m))?;
    Ok(alloc_string_val(vm, concat_parts(&parts)))
}

fn dtf_get_format(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let (oid, _) = require_brand(vm, this, BRAND_DTF, "Intl.DateTimeFormat")?;
    Ok(get_or_alloc_bound_method(vm, oid, G_DTF_FMT_RAW, dtf_format_raw, 1))
}

fn dtf_format_to_parts(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (_, data) = require_brand(vm, this, BRAND_DTF, "Intl.DateTimeFormat")?;
    let cfg = DateTimeFormatConfig::decode(&data);
    let ms = value_to_time_ms(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    let parts = format_datetime_parts(ms, &cfg).map_err(|m| vm.throw_range_error(m))?;
    Ok(parts_to_js_array(vm, &parts))
}

fn parse_dtf_range_args(vm: &mut Vm, args: &[Value]) -> Result<(f64, f64), Value> {
    let s = args.first().copied().unwrap_or(Value::UNDEFINED);
    let e = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    if s.is_undefined() || e.is_undefined() {
        return Err(vm.throw_type_error("formatRange requires startDate and endDate"));
    }
    let ms1 = value_to_time_ms(vm, s)?;
    let ms2 = value_to_time_ms(vm, e)?;
    if !ms1.is_finite() || !ms2.is_finite() || ms1.abs() > 8.64e15 || ms2.abs() > 8.64e15 {
        return Err(vm.throw_range_error("Invalid time value"));
    }
    Ok((ms1, ms2))
}

fn dtf_format_range(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (_, data) = require_brand(vm, this, BRAND_DTF, "Intl.DateTimeFormat")?;
    let cfg = DateTimeFormatConfig::decode(&data);
    let (ms1, ms2) = parse_dtf_range_args(vm, args)?;
    let parts = format_datetime_range_parts(ms1, ms2, &cfg).map_err(|m| vm.throw_range_error(m))?;
    Ok(alloc_string_val(vm, concat_parts(&parts)))
}

fn dtf_format_range_to_parts(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (_, data) = require_brand(vm, this, BRAND_DTF, "Intl.DateTimeFormat")?;
    let cfg = DateTimeFormatConfig::decode(&data);
    let (ms1, ms2) = parse_dtf_range_args(vm, args)?;
    let parts = format_datetime_range_parts(ms1, ms2, &cfg).map_err(|m| vm.throw_range_error(m))?;
    Ok(parts_to_js_array(vm, &parts))
}

fn dtf_resolved_options(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let (_, data) = require_brand(vm, this, BRAND_DTF, "Intl.DateTimeFormat")?;
    let cfg = DateTimeFormatConfig::decode(&data);
    let o = vm.heap.alloc_plain_obj();
    let v = alloc_str_val(vm, &cfg.locale);
    set_data_prop(vm, o, "locale", v);
    let v = alloc_str_val(vm, &cfg.calendar);
    set_data_prop(vm, o, "calendar", v);
    let v = alloc_str_val(vm, &cfg.numbering_system);
    set_data_prop(vm, o, "numberingSystem", v);
    let v = alloc_str_val(vm, &cfg.time_zone);
    set_data_prop(vm, o, "timeZone", v);
    if let Some(ref hc) = cfg.hour_cycle {
        let v = alloc_str_val(vm, hc);
        set_data_prop(vm, o, "hourCycle", v);
    }
    if let Some(h12) = cfg.hour12 {
        set_data_prop(vm, o, "hour12", Value::from_bool(h12));
    }
    for (k, opt) in [
        ("weekday", &cfg.weekday),
        ("era", &cfg.era),
        ("year", &cfg.year),
        ("month", &cfg.month),
        ("day", &cfg.day),
        ("dayPeriod", &cfg.day_period),
        ("hour", &cfg.hour),
        ("minute", &cfg.minute),
        ("second", &cfg.second),
        ("timeZoneName", &cfg.time_zone_name),
        ("dateStyle", &cfg.date_style),
        ("timeStyle", &cfg.time_style),
    ] {
        if let Some(s) = opt {
            let v = alloc_str_val(vm, s);
            set_data_prop(vm, o, k, v);
        }
    }
    if let Some(fd) = cfg.fractional_second_digits {
        set_data_prop(vm, o, "fractionalSecondDigits", Value::from_int(fd as i32));
    }
    Ok(Value::from_obj_id(o))
}

/// Format a JS `Date` epoch millisecond for `toLocaleString` (`"all"`),
/// `toLocaleDateString` (`"date"`), or `toLocaleTimeString` (`"time"`).
pub fn format_date_locale(
    vm: &mut Vm,
    ms: f64,
    kind: &str,
    args: &[Value],
) -> Result<Option<String>, Value> {
    if !ms.is_finite() || ms.abs() > 8.64e15 {
        return Ok(Some("Invalid Date".to_owned()));
    }
    let locales_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let options_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let mode = match kind {
        "date" => "date",
        "time" => "time",
        _ => "all",
    };
    let cfg = parse_dtf_config(vm, locales_arg, options_arg, mode)?;
    let parts = format_datetime_parts(ms, &cfg).map_err(|m| vm.throw_range_error(m))?;
    Ok(Some(concat_parts(&parts)))
}

// ============================================================================
// `Intl.Collator`
// ============================================================================

fn ensure_coll_proto(vm: &mut Vm) -> u32 {
    let existing = get_global_oid(vm, G_COLL_PROTO);
    if is_valid_oid(existing) {
        return existing;
    }
    let proto = vm.heap.alloc_plain_obj();
    set_global_oid(vm, G_COLL_PROTO, proto);
    set_to_string_tag(vm, proto, "Intl.Collator");

    def_accessor(vm, proto, "compare", Some(coll_get_compare), None);
    def_fn_named_len(vm, proto, "resolvedOptions", 0, coll_resolved_options);

    let ctor = get_global_oid(vm, G_COLL_CTOR);
    finalize_lazy_prototype(vm, ctor, proto);
    proto
}

fn parse_collator_config(
    vm: &mut Vm,
    locales_arg: Value,
    options_arg: Value,
) -> Result<CollatorConfig, Value> {
    let requested = canonicalize_locale_list(vm, locales_arg)?;
    let opts = coerce_options_to_object(vm, options_arg, false)?;

    let usage = get_string_opt(vm, opts, "usage", &["sort", "search"])?
        .unwrap_or_else(|| "sort".to_owned());
    let _locale_matcher = get_string_opt(vm, opts, "localeMatcher", &["lookup", "best fit"])?;
    let coll_opt = get_string_opt(vm, opts, "collation", &[])?;
    let numeric_opt = get_bool_opt(vm, opts, "numeric")?;
    let kf_opt = get_string_opt(vm, opts, "caseFirst", &["upper", "lower", "false"])?;
    let sensitivity = get_string_opt(
        vm,
        opts,
        "sensitivity",
        &["base", "accent", "case", "variant"],
    )?
    .unwrap_or_else(|| "variant".to_owned());
    let (mut base_locale, matched_req) = resolve_locale(&requested);

    let ignore_punctuation =
        get_bool_opt(vm, opts, "ignorePunctuation")?.unwrap_or_else(|| lang_of(&base_locale) == "th");

    let tag_kn = matched_req.as_ref().and_then(|p| p.get_u_keyword("kn"));
    let tag_kn_valid = matches!(tag_kn, Some("") | Some("true") | Some("false"));
    let tag_kn_bool = matches!(tag_kn, Some("") | Some("true"));
    let numeric = numeric_opt.unwrap_or(tag_kn_bool);

    let tag_kf = matched_req
        .as_ref()
        .and_then(|p| p.get_u_keyword("kf"))
        .filter(|s| matches!(*s, "upper" | "lower" | "false"));
    let case_first = kf_opt
        .clone()
        .or_else(|| tag_kf.map(str::to_owned))
        .unwrap_or_else(|| "false".to_owned());

    let tag_co = matched_req
        .as_ref()
        .and_then(|p| p.get_u_keyword("co"))
        .filter(|s| SUPPORTED_COLLATIONS.contains(s))
        .map(str::to_owned);
    let co_from_opt = coll_opt
        .map(|s| s.to_ascii_lowercase())
        .filter(|s| SUPPORTED_COLLATIONS.contains(&s.as_str()));
    let collation = co_from_opt
        .clone()
        .or_else(|| tag_co.clone())
        .unwrap_or_else(|| "default".to_owned());

    // Append active `-u-` extensions from the requested locale tag per ECMA-402 ResolveLocale
    let mut active_u: Vec<(&str, String)> = Vec::new();
    if let Some(ref tco) = tag_co {
        if co_from_opt.as_deref().is_none_or(|o| o == tco.as_str()) {
            active_u.push(("co", tco.clone()));
        }
    }
    if let Some(tkf) = tag_kf {
        if kf_opt.as_deref().is_none_or(|o| o == tkf) {
            active_u.push(("kf", tkf.to_owned()));
        }
    }
    if tag_kn_valid && numeric_opt.is_none_or(|o| o == tag_kn_bool) {
        active_u.push(("kn", if tag_kn_bool { String::new() } else { "false".to_owned() }));
    }
    if !active_u.is_empty() {
        active_u.sort_by_key(|(k, _)| *k);
        base_locale.push_str("-u");
        for (k, v) in active_u {
            base_locale.push('-');
            base_locale.push_str(k);
            if !v.is_empty() {
                base_locale.push('-');
                base_locale.push_str(&v);
            }
        }
    }

    Ok(CollatorConfig {
        locale: base_locale,
        usage,
        sensitivity,
        ignore_punctuation,
        collation,
        numeric,
        case_first,
    })
}

/// ECMA-402 `String.prototype.localeCompare(that [, locales [, options]])` entry point.
pub(crate) fn locale_compare_ecma402(
    vm: &mut Vm,
    a: &str,
    b: &str,
    locales_arg: Value,
    options_arg: Value,
) -> Result<i32, Value> {
    // Fast zero-alloc path for the pervasive `a.localeCompare(b)` and `a.localeCompare(b, "pt-BR")` calls
    // without options or Unicode `-u-` locale extensions.
    if options_arg.is_undefined() {
        if locales_arg.is_undefined() {
            let cfg = CollatorConfig {
                locale: "en-US".to_owned(),
                usage: "sort".to_owned(),
                sensitivity: "variant".to_owned(),
                ignore_punctuation: false,
                collation: "default".to_owned(),
                numeric: false,
                case_first: "false".to_owned(),
            };
            return Ok(collate_strings(a, b, &cfg));
        }
        if let Some(lsid) = locales_arg.as_str_id() {
            let lstr = vm.heap.strings[lsid as usize].as_str();
            if matches!(lstr, "pt-BR" | "pt" | "en-US" | "en" | "fr-FR" | "fr" | "it" | "de-DE" | "de" | "es" | "es-ES") {
                let cfg = CollatorConfig {
                    locale: lstr.to_owned(),
                    usage: "sort".to_owned(),
                    sensitivity: "variant".to_owned(),
                    ignore_punctuation: false,
                    collation: "default".to_owned(),
                    numeric: false,
                    case_first: "false".to_owned(),
                };
                return Ok(collate_strings(a, b, &cfg));
            }
        }
    }
    let cfg = parse_collator_config(vm, locales_arg, options_arg)?;
    Ok(collate_strings(a, b, &cfg))
}

fn intl_coll_ctor(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let locales_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let options_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let cfg = parse_collator_config(vm, locales_arg, options_arg)?;

    let default_proto = ensure_coll_proto(vm);
    let proto = crate::builtins::proto_from_new_target(vm, default_proto)?;
    let shape = vm.heap.shapes.root_for_proto(proto);
    let oid = vm.heap.alloc_obj(shape, ObjKind::Plain, NO_EXTRA);
    set_instance_data(vm, oid, BRAND_COLL, cfg.encode());
    Ok(Value::from_obj_id(oid))
}

fn coll_compare_raw(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (_, data) = require_brand(vm, this, BRAND_COLL, "Intl.Collator")?;
    let cfg = CollatorConfig::decode(&data);
    let a = to_string_checked(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    let b = to_string_checked(vm, args.get(1).copied().unwrap_or(Value::UNDEFINED))?;
    Ok(Value::from_int(collate_strings(&a, &b, &cfg)))
}

fn coll_get_compare(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let (oid, _) = require_brand(vm, this, BRAND_COLL, "Intl.Collator")?;
    Ok(get_or_alloc_bound_method(vm, oid, G_COLL_CMP_RAW, coll_compare_raw, 2))
}

fn coll_resolved_options(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let (_, data) = require_brand(vm, this, BRAND_COLL, "Intl.Collator")?;
    let cfg = CollatorConfig::decode(&data);
    let o = vm.heap.alloc_plain_obj();
    let v = alloc_str_val(vm, &cfg.locale);
    set_data_prop(vm, o, "locale", v);
    let v = alloc_str_val(vm, &cfg.usage);
    set_data_prop(vm, o, "usage", v);
    let v = alloc_str_val(vm, &cfg.sensitivity);
    set_data_prop(vm, o, "sensitivity", v);
    set_data_prop(vm, o, "ignorePunctuation", Value::from_bool(cfg.ignore_punctuation));
    let v = alloc_str_val(vm, &cfg.collation);
    set_data_prop(vm, o, "collation", v);
    set_data_prop(vm, o, "numeric", Value::from_bool(cfg.numeric));
    let v = alloc_str_val(vm, &cfg.case_first);
    set_data_prop(vm, o, "caseFirst", v);
    Ok(Value::from_obj_id(o))
}

// ============================================================================
// `Intl.PluralRules`
// ============================================================================

fn ensure_pr_proto(vm: &mut Vm) -> u32 {
    let existing = get_global_oid(vm, G_PR_PROTO);
    if is_valid_oid(existing) {
        return existing;
    }
    let proto = vm.heap.alloc_plain_obj();
    set_global_oid(vm, G_PR_PROTO, proto);
    set_to_string_tag(vm, proto, "Intl.PluralRules");

    def_fn_named_len(vm, proto, "select", 1, pr_select);
    def_fn_named_len(vm, proto, "selectRange", 2, pr_select_range);
    def_fn_named_len(vm, proto, "resolvedOptions", 0, pr_resolved_options);

    let ctor = get_global_oid(vm, G_PR_CTOR);
    finalize_lazy_prototype(vm, ctor, proto);
    proto
}

fn intl_pr_ctor(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    if vm.current_new_target.is_undefined() {
        return Err(vm.throw_type_error("Constructor Intl.PluralRules requires 'new'"));
    }
    let locales_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let options_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let requested = canonicalize_locale_list(vm, locales_arg)?;
    let opts = coerce_options_to_object(vm, options_arg, false)?;

    let _locale_matcher = get_string_opt(vm, opts, "localeMatcher", &["lookup", "best fit"])?;
    let kind = get_string_opt(vm, opts, "type", &["cardinal", "ordinal"])?
        .unwrap_or_else(|| "cardinal".to_owned());
    let notation = get_string_opt(
        vm,
        opts,
        "notation",
        &["standard", "scientific", "engineering", "compact"],
    )?
    .unwrap_or_else(|| "standard".to_owned());
    let compact_display = get_string_opt(vm, opts, "compactDisplay", &["short", "long"])?
        .unwrap_or_else(|| "short".to_owned());

    let min_int_digits = get_int_opt(vm, opts, "minimumIntegerDigits", 1, 21)?.unwrap_or(1) as u8;
    let mnfd_opt = get_int_opt(vm, opts, "minimumFractionDigits", 0, 100)?.map(|v| v as u8);
    let mxfd_opt = get_int_opt(vm, opts, "maximumFractionDigits", 0, 100)?.map(|v| v as u8);
    let mnsd_opt = get_int_opt(vm, opts, "minimumSignificantDigits", 1, 21)?.map(|v| v as u8);
    let mxsd_opt = get_int_opt(vm, opts, "maximumSignificantDigits", 1, 21)?.map(|v| v as u8);

    let rounding_increment = get_int_opt(vm, opts, "roundingIncrement", 1, 5000)?.unwrap_or(1) as u32;
    let rounding_mode = get_string_opt(
        vm,
        opts,
        "roundingMode",
        &[
            "ceil", "floor", "expand", "trunc", "halfCeil", "halfFloor", "halfExpand",
            "halfTrunc", "halfEven",
        ],
    )?
    .unwrap_or_else(|| "halfExpand".to_owned());
    let rounding_priority = get_string_opt(
        vm,
        opts,
        "roundingPriority",
        &["auto", "morePrecision", "lessPrecision"],
    )?
    .unwrap_or_else(|| "auto".to_owned());
    let trailing_zero_display = get_string_opt(
        vm,
        opts,
        "trailingZeroDisplay",
        &["auto", "stripIfInteger"],
    )?
    .unwrap_or_else(|| "auto".to_owned());

    let has_sd = mnsd_opt.is_some() || mxsd_opt.is_some();
    let has_fd = mnfd_opt.is_some() || mxfd_opt.is_some();

    let (min_sig_digits, max_sig_digits) = if has_sd {
        let mn = mnsd_opt.unwrap_or(1);
        let mx = mxsd_opt.unwrap_or(21);
        if mn > mx {
            return Err(vm.throw_range_error("minimumSignificantDigits > maximumSignificantDigits"));
        }
        (Some(mn), Some(mx))
    } else {
        (None, None)
    };

    let (min_frac_digits, max_frac_digits) = if !has_sd || has_fd || rounding_priority != "auto" {
        let mn = mnfd_opt.unwrap_or(0);
        let mx = mxfd_opt.unwrap_or_else(|| mn.max(3));
        if mn > mx {
            return Err(vm.throw_range_error("minimumFractionDigits > maximumFractionDigits"));
        }
        (Some(mn), Some(mx))
    } else {
        (None, None)
    };

    let (base_locale, _) = resolve_locale(&requested);

    let cfg = PluralRulesConfig {
        locale: base_locale,
        kind,
        min_int_digits,
        min_frac_digits,
        max_frac_digits,
        min_sig_digits,
        max_sig_digits,
        rounding_increment,
        rounding_mode,
        rounding_priority,
        trailing_zero_display,
        notation,
        compact_display,
    };

    let default_proto = ensure_pr_proto(vm);
    let proto = crate::builtins::proto_from_new_target(vm, default_proto)?;
    let shape = vm.heap.shapes.root_for_proto(proto);
    let oid = vm.heap.alloc_obj(shape, ObjKind::Plain, NO_EXTRA);
    set_instance_data(vm, oid, BRAND_PR, cfg.encode());
    Ok(Value::from_obj_id(oid))
}

fn pr_select(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (_, data) = require_brand(vm, this, BRAND_PR, "Intl.PluralRules")?;
    let cfg = PluralRulesConfig::decode(&data);
    let n = to_number_checked(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    Ok(alloc_str_val(vm, select_plural(n, &cfg)))
}

fn pr_select_range(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (_, data) = require_brand(vm, this, BRAND_PR, "Intl.PluralRules")?;
    let cfg = PluralRulesConfig::decode(&data);
    let s = args.first().copied().unwrap_or(Value::UNDEFINED);
    let e = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    if s.is_undefined() || e.is_undefined() {
        return Err(vm.throw_type_error("selectRange requires start and end arguments"));
    }
    let ns = to_number_checked(vm, s)?;
    let ne = to_number_checked(vm, e)?;
    if ns.is_nan() || ne.is_nan() {
        return Err(vm.throw_range_error("Invalid NaN argument to selectRange"));
    }
    // CLDR range rule default: category of the end of the range (or "other" when start != end in English/pt/etc.)
    let cat_e = select_plural(ne, &cfg);
    Ok(alloc_str_val(vm, cat_e))
}

fn pr_resolved_options(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let (_, data) = require_brand(vm, this, BRAND_PR, "Intl.PluralRules")?;
    let cfg = PluralRulesConfig::decode(&data);
    let o = vm.heap.alloc_plain_obj();
    let v = alloc_str_val(vm, &cfg.locale);
    set_data_prop(vm, o, "locale", v);
    let v = alloc_str_val(vm, &cfg.kind);
    set_data_prop(vm, o, "type", v);
    let v = alloc_str_val(vm, &cfg.notation);
    set_data_prop(vm, o, "notation", v);
    if cfg.notation == "compact" {
        let v = alloc_str_val(vm, &cfg.compact_display);
        set_data_prop(vm, o, "compactDisplay", v);
    }
    set_data_prop(vm, o, "minimumIntegerDigits", Value::from_int(cfg.min_int_digits as i32));
    if let Some(v) = cfg.min_frac_digits {
        set_data_prop(vm, o, "minimumFractionDigits", Value::from_int(v as i32));
    }
    if let Some(v) = cfg.max_frac_digits {
        set_data_prop(vm, o, "maximumFractionDigits", Value::from_int(v as i32));
    }
    if let Some(v) = cfg.min_sig_digits {
        set_data_prop(vm, o, "minimumSignificantDigits", Value::from_int(v as i32));
    }
    if let Some(v) = cfg.max_sig_digits {
        set_data_prop(vm, o, "maximumSignificantDigits", Value::from_int(v as i32));
    }
    let cats: Vec<Value> = plural_categories_for(&cfg.locale, &cfg.kind)
        .iter()
        .map(|&s| alloc_str_val(vm, s))
        .collect();
    let cats_arr = Value::from_obj_id(vm.heap.alloc_array(cats));
    set_data_prop(vm, o, "pluralCategories", cats_arr);
    set_data_prop(vm, o, "roundingIncrement", Value::from_int(cfg.rounding_increment as i32));
    let v = alloc_str_val(vm, &cfg.rounding_mode);
    set_data_prop(vm, o, "roundingMode", v);
    let v = alloc_str_val(vm, &cfg.rounding_priority);
    set_data_prop(vm, o, "roundingPriority", v);
    let v = alloc_str_val(vm, &cfg.trailing_zero_display);
    set_data_prop(vm, o, "trailingZeroDisplay", v);
    Ok(Value::from_obj_id(o))
}

// ============================================================================
// `Intl.RelativeTimeFormat`
// ============================================================================

fn ensure_rtf_proto(vm: &mut Vm) -> u32 {
    let existing = get_global_oid(vm, G_RTF_PROTO);
    if is_valid_oid(existing) {
        return existing;
    }
    let proto = vm.heap.alloc_plain_obj();
    set_global_oid(vm, G_RTF_PROTO, proto);
    set_to_string_tag(vm, proto, "Intl.RelativeTimeFormat");

    def_fn_named_len(vm, proto, "format", 2, rtf_format);
    def_fn_named_len(vm, proto, "formatToParts", 2, rtf_format_to_parts);
    def_fn_named_len(vm, proto, "resolvedOptions", 0, rtf_resolved_options);

    let ctor = get_global_oid(vm, G_RTF_CTOR);
    finalize_lazy_prototype(vm, ctor, proto);
    proto
}

fn intl_rtf_ctor(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    if vm.current_new_target.is_undefined() {
        return Err(vm.throw_type_error("Constructor Intl.RelativeTimeFormat requires 'new'"));
    }
    let locales_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let options_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let requested = canonicalize_locale_list(vm, locales_arg)?;
    let opts = coerce_options_to_object(vm, options_arg, false)?;

    let _locale_matcher = get_string_opt(vm, opts, "localeMatcher", &["lookup", "best fit"])?;
    let nu_opt = get_string_opt(vm, opts, "numberingSystem", &[])?;
    if let Some(ref nu) = nu_opt {
        if !is_valid_u_value(&nu.to_ascii_lowercase()) {
            return Err(vm.throw_range_error(format!("Invalid numberingSystem: {nu}")));
        }
    }
    let style = get_string_opt(vm, opts, "style", &["long", "short", "narrow"])?
        .unwrap_or_else(|| "long".to_owned());
    let numeric = get_string_opt(vm, opts, "numeric", &["always", "auto"])?
        .unwrap_or_else(|| "always".to_owned());

    let (mut base_locale, matched_req) = resolve_locale(&requested);
    let nu_from_tag = matched_req
        .as_ref()
        .and_then(|p| p.get_u_keyword("nu"))
        .filter(|s| is_supported_numbering_system(s))
        .map(str::to_owned);
    let nu_from_opt = nu_opt
        .map(|s| s.to_ascii_lowercase())
        .filter(|s| is_supported_numbering_system(s));
    let (numbering_system, nu_from_tag_active) = if let Some(o_nu) = nu_from_opt {
        let same = nu_from_tag.as_deref() == Some(o_nu.as_str());
        (o_nu, same)
    } else if let Some(t_nu) = nu_from_tag {
        (t_nu, true)
    } else {
        ("latn".to_owned(), false)
    };
    if nu_from_tag_active {
        base_locale.push_str("-u-nu-");
        base_locale.push_str(&numbering_system);
    }

    let cfg = RelativeTimeFormatConfig {
        locale: base_locale,
        numbering_system,
        style,
        numeric,
    };

    let default_proto = ensure_rtf_proto(vm);
    let proto = crate::builtins::proto_from_new_target(vm, default_proto)?;
    let shape = vm.heap.shapes.root_for_proto(proto);
    let oid = vm.heap.alloc_obj(shape, ObjKind::Plain, NO_EXTRA);
    set_instance_data(vm, oid, BRAND_RTF, cfg.encode());
    Ok(Value::from_obj_id(oid))
}

fn parse_rtf_args(vm: &mut Vm, args: &[Value]) -> Result<(f64, &'static str), Value> {
    let val = to_number_checked(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    let unit_raw = to_string_checked(vm, args.get(1).copied().unwrap_or(Value::UNDEFINED))?;
    if !val.is_finite() {
        return Err(vm.throw_range_error("Value need to be finite number for Intl.RelativeTimeFormat"));
    }
    let Some(unit) = normalize_rtf_unit(&unit_raw) else {
        return Err(vm.throw_range_error(format!(
            "Invalid unit argument for Intl.RelativeTimeFormat: {unit_raw}"
        )));
    };
    Ok((val, unit))
}

fn rtf_format(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (_, data) = require_brand(vm, this, BRAND_RTF, "Intl.RelativeTimeFormat")?;
    let cfg = RelativeTimeFormatConfig::decode(&data);
    let (val, unit) = parse_rtf_args(vm, args)?;
    let parts = format_relative_time_parts(val, unit, &cfg);
    Ok(alloc_string_val(vm, concat_parts(&parts)))
}

fn rtf_format_to_parts(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (_, data) = require_brand(vm, this, BRAND_RTF, "Intl.RelativeTimeFormat")?;
    let cfg = RelativeTimeFormatConfig::decode(&data);
    let (val, unit) = parse_rtf_args(vm, args)?;
    let parts = format_relative_time_parts(val, unit, &cfg);
    Ok(parts_to_js_array(vm, &parts))
}

fn rtf_resolved_options(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let (_, data) = require_brand(vm, this, BRAND_RTF, "Intl.RelativeTimeFormat")?;
    let cfg = RelativeTimeFormatConfig::decode(&data);
    let o = vm.heap.alloc_plain_obj();
    let v = alloc_str_val(vm, &cfg.locale);
    set_data_prop(vm, o, "locale", v);
    let v = alloc_str_val(vm, &cfg.style);
    set_data_prop(vm, o, "style", v);
    let v = alloc_str_val(vm, &cfg.numeric);
    set_data_prop(vm, o, "numeric", v);
    let v = alloc_str_val(vm, &cfg.numbering_system);
    set_data_prop(vm, o, "numberingSystem", v);
    Ok(Value::from_obj_id(o))
}

// ============================================================================
// `Intl.ListFormat`
// ============================================================================

fn ensure_lf_proto(vm: &mut Vm) -> u32 {
    let existing = get_global_oid(vm, G_LF_PROTO);
    if is_valid_oid(existing) {
        return existing;
    }
    let proto = vm.heap.alloc_plain_obj();
    set_global_oid(vm, G_LF_PROTO, proto);
    set_to_string_tag(vm, proto, "Intl.ListFormat");

    def_fn_named_len(vm, proto, "format", 1, lf_format);
    def_fn_named_len(vm, proto, "formatToParts", 1, lf_format_to_parts);
    def_fn_named_len(vm, proto, "resolvedOptions", 0, lf_resolved_options);

    let ctor = get_global_oid(vm, G_LF_CTOR);
    finalize_lazy_prototype(vm, ctor, proto);
    proto
}

fn intl_lf_ctor(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    if vm.current_new_target.is_undefined() {
        return Err(vm.throw_type_error("Constructor Intl.ListFormat requires 'new'"));
    }
    let locales_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let options_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let requested = canonicalize_locale_list(vm, locales_arg)?;
    let opts = coerce_options_to_object(vm, options_arg, true)?;

    let _locale_matcher = get_string_opt(vm, opts, "localeMatcher", &["lookup", "best fit"])?;
    let kind = get_string_opt(vm, opts, "type", &["conjunction", "disjunction", "unit"])?
        .unwrap_or_else(|| "conjunction".to_owned());
    let style = get_string_opt(vm, opts, "style", &["long", "short", "narrow"])?
        .unwrap_or_else(|| "long".to_owned());

    let (base_locale, _) = resolve_locale(&requested);

    let cfg = ListFormatConfig {
        locale: base_locale,
        kind,
        style,
    };

    let default_proto = ensure_lf_proto(vm);
    let proto = crate::builtins::proto_from_new_target(vm, default_proto)?;
    let shape = vm.heap.shapes.root_for_proto(proto);
    let oid = vm.heap.alloc_obj(shape, ObjKind::Plain, NO_EXTRA);
    set_instance_data(vm, oid, BRAND_LF, cfg.encode());
    Ok(Value::from_obj_id(oid))
}

fn collect_string_list(vm: &mut Vm, list_arg: Value) -> Result<Vec<String>, Value> {
    if list_arg.is_undefined() {
        return Ok(Vec::new());
    }
    let iter = vm.iter_init(list_arg)?;
    let mut out = Vec::new();
    loop {
        let (v, done) = vm.iter_next(iter)?;
        if done {
            break;
        }
        if let Some(sid) = v.as_str_id() {
            out.push(vm.heap.str_ref(sid).to_owned());
        } else {
            // Close iterator per ECMA-402 §13.5.3 `StringListFromIterable`
            if let Ok(ret_fn) = get_prop_str(vm, iter, "return") {
                if !ret_fn.is_undefined() && !ret_fn.is_null() {
                    let _ = vm.call_value(ret_fn, iter, &[]);
                }
            }
            return Err(vm.throw_type_error(
                "Iterable element for Intl.ListFormat must be a string",
            ));
        }
    }
    Ok(out)
}

fn lf_format(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (_, data) = require_brand(vm, this, BRAND_LF, "Intl.ListFormat")?;
    let cfg = ListFormatConfig::decode(&data);
    let items = collect_string_list(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    let parts = format_list_parts(&items, &cfg);
    Ok(alloc_string_val(vm, concat_parts(&parts)))
}

fn lf_format_to_parts(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (_, data) = require_brand(vm, this, BRAND_LF, "Intl.ListFormat")?;
    let cfg = ListFormatConfig::decode(&data);
    let items = collect_string_list(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    let parts = format_list_parts(&items, &cfg);
    Ok(parts_to_js_array(vm, &parts))
}

fn lf_resolved_options(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let (_, data) = require_brand(vm, this, BRAND_LF, "Intl.ListFormat")?;
    let cfg = ListFormatConfig::decode(&data);
    let o = vm.heap.alloc_plain_obj();
    let v = alloc_str_val(vm, &cfg.locale);
    set_data_prop(vm, o, "locale", v);
    let v = alloc_str_val(vm, &cfg.kind);
    set_data_prop(vm, o, "type", v);
    let v = alloc_str_val(vm, &cfg.style);
    set_data_prop(vm, o, "style", v);
    Ok(Value::from_obj_id(o))
}

// ============================================================================
// `Intl.Segmenter` (ECMA-402 §19 — Grapheme, Word & Sentence Segmentation)
// ============================================================================

struct SegmenterConfig {
    locale: String,
    granularity: String,
}

impl SegmenterConfig {
    fn encode(&self) -> String {
        format!("{}|{}", self.locale, self.granularity)
    }

    fn decode(s: &str) -> Self {
        let mut it = s.splitn(2, '|');
        Self {
            locale: it.next().unwrap_or("en").to_owned(),
            granularity: it.next().unwrap_or("grapheme").to_owned(),
        }
    }
}

#[inline]
fn is_regional_indicator(cp: u32) -> bool {
    (0x1F1E6..=0x1F1FF).contains(&cp)
}

#[inline]
fn is_grapheme_extend(cp: u32) -> bool {
    matches!(
        cp,
        0x0300..=0x036F // Combining Diacritical Marks
        | 0x0483..=0x0489
        | 0x0591..=0x05BD
        | 0x05BF
        | 0x05C1..=0x05C2
        | 0x05C4..=0x05C5
        | 0x05C7
        | 0x0610..=0x061A
        | 0x064B..=0x065F
        | 0x0670
        | 0x06D6..=0x06DC
        | 0x06DF..=0x06E4
        | 0x06E7..=0x06E8
        | 0x06EA..=0x06ED
        | 0x0900..=0x0903
        | 0x093A..=0x094F
        | 0x0951..=0x0957
        | 0x0962..=0x0963
        | 0x1AB0..=0x1AFF
        | 0x1DC0..=0x1DFF
        | 0x200C // ZWNJ
        | 0x20D0..=0x20FF // Combining Diacritical Marks for Symbols (incl. U+20E3 keycap)
        | 0xFE00..=0xFE0F // Variation Selectors
        | 0xFE20..=0xFE2F // Combining Half Marks
        | 0x1F3FB..=0x1F3FF // Emoji Fitzpatrick skin tone modifiers
        | 0xE0020..=0xE007F // Tag characters (subdivision flags)
        | 0xE0100..=0xE01EF // Variation Selectors Supplement
    )
}

#[inline]
fn is_hangul_l(cp: u32) -> bool {
    (0x1100..=0x115F).contains(&cp) || (0xA960..=0xA97C).contains(&cp)
}

#[inline]
fn is_hangul_v(cp: u32) -> bool {
    (0x1160..=0x11A7).contains(&cp) || (0xD7B0..=0xD7C6).contains(&cp)
}

#[inline]
fn is_hangul_t(cp: u32) -> bool {
    (0x11A8..=0x11FF).contains(&cp) || (0xD7CB..=0xD7FB).contains(&cp)
}

#[inline]
fn is_hangul_lv(cp: u32) -> bool {
    (0xAC00..=0xD7A3).contains(&cp) && ((cp - 0xAC00) % 28 == 0)
}

#[inline]
fn is_hangul_lvt(cp: u32) -> bool {
    (0xAC00..=0xD7A3).contains(&cp) && ((cp - 0xAC00) % 28 != 0)
}

struct SegSlice {
    byte_start: usize,
    byte_end: usize,
    u16_start: usize,
    u16_end: usize,
    is_word_like: Option<bool>,
}

/// Extract `(byte_start, byte_end, u16_start, u16_len, code_point)` tokens from a canonical `wtf16` string.
fn collect_cp_tokens(s: &str) -> Vec<(usize, usize, usize, usize, u32)> {
    let mut toks = Vec::new();
    let mut byte_pos = 0usize;
    let mut u16_pos = 0usize;
    while let Some((piece, next_byte)) = kodra_ast::wtf16::next_code_point_slice(s, byte_pos) {
        let mut units = kodra_ast::wtf16::utf16_units(piece);
        let u0 = units.next().unwrap_or(0);
        let (cp, u16_len) = if let Some(u1) = units.next() {
            let cp = 0x10000 + ((((u0 as u32) - 0xD800) << 10) | ((u1 as u32) - 0xDC00));
            (cp, 2usize)
        } else {
            (u0 as u32, 1usize)
        };
        toks.push((byte_pos, next_byte, u16_pos, u16_len, cp));
        byte_pos = next_byte;
        u16_pos += u16_len;
    }
    toks
}

fn segment_graphemes(s: &str) -> Vec<SegSlice> {
    let toks = collect_cp_tokens(s);
    if toks.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < toks.len() {
        let start = i;
        let mut ri_count = if is_regional_indicator(toks[i].4) { 1usize } else { 0 };
        i += 1;
        while i < toks.len() {
            let prev = toks[i - 1].4;
            let cur = toks[i].4;
            // GB3: CR × LF
            if prev == 0x0D && cur == 0x0A {
                i += 1;
                break;
            }
            // GB4/GB5: Break before/after CR, LF, Control
            if prev == 0x0D || prev == 0x0A || cur == 0x0D || cur == 0x0A {
                break;
            }
            // GB6-GB8: Hangul syllable sequences
            if (is_hangul_l(prev) && (is_hangul_l(cur) || is_hangul_v(cur) || is_hangul_lv(cur) || is_hangul_lvt(cur)))
                || ((is_hangul_lv(prev) || is_hangul_v(prev)) && (is_hangul_v(cur) || is_hangul_t(cur)))
                || ((is_hangul_lvt(prev) || is_hangul_t(prev)) && is_hangul_t(cur))
            {
                i += 1;
                continue;
            }
            // GB9/GB9a: × (Extend | ZWJ)
            if is_grapheme_extend(cur) || cur == 0x200D {
                i += 1;
                continue;
            }
            // GB11: Extended_Pictographic Extend* ZWJ × Extended_Pictographic
            if prev == 0x200D && cur >= 0x2000 {
                i += 1;
                continue;
            }
            // GB12/GB13: Regional Indicator pairs
            if is_regional_indicator(cur) && ri_count % 2 == 1 {
                ri_count += 1;
                i += 1;
                continue;
            }
            break;
        }
        let last = i - 1;
        out.push(SegSlice {
            byte_start: toks[start].0,
            byte_end: toks[last].1,
            u16_start: toks[start].2,
            u16_end: toks[last].2 + toks[last].3,
            is_word_like: None,
        });
    }
    out
}

#[inline]
fn is_word_letter(cp: u32) -> bool {
    char::from_u32(cp).is_some_and(|c| c.is_alphabetic() || c == '_')
}

#[inline]
fn is_word_digit(cp: u32) -> bool {
    char::from_u32(cp).is_some_and(|c| c.is_numeric())
}

#[inline]
fn is_cjk_ideograph(cp: u32) -> bool {
    matches!(
        cp,
        0x3040..=0x309F // Hiragana
        | 0x30A0..=0x30FF // Katakana
        | 0x3400..=0x4DBF // CJK Ext A
        | 0x4E00..=0x9FFF // CJK Unified
        | 0xF900..=0xFAFF // CJK Compatibility
    )
}

fn segment_words(s: &str) -> Vec<SegSlice> {
    let toks = collect_cp_tokens(s);
    if toks.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < toks.len() {
        let start = i;
        let cp0 = toks[i].4;
        if cp0 == 0x0D && i + 1 < toks.len() && toks[i + 1].4 == 0x0A {
            i += 2;
            out.push(SegSlice {
                byte_start: toks[start].0,
                byte_end: toks[i - 1].1,
                u16_start: toks[start].2,
                u16_end: toks[i - 1].2 + toks[i - 1].3,
                is_word_like: Some(false),
            });
            continue;
        }
        if is_cjk_ideograph(cp0) {
            i += 1;
            while i < toks.len() && is_grapheme_extend(toks[i].4) {
                i += 1;
            }
            out.push(SegSlice {
                byte_start: toks[start].0,
                byte_end: toks[i - 1].1,
                u16_start: toks[start].2,
                u16_end: toks[i - 1].2 + toks[i - 1].3,
                is_word_like: Some(true),
            });
            continue;
        }
        if is_word_letter(cp0) || is_word_digit(cp0) {
            i += 1;
            while i < toks.len() {
                let c = toks[i].4;
                if is_cjk_ideograph(c) {
                    break;
                }
                if is_word_letter(c) || is_word_digit(c) || is_grapheme_extend(c) || c == 0x200D {
                    i += 1;
                    continue;
                }
                // MidLetter / MidNumLet (e.g. `don't`, `3.14`, `1,000`) when followed by letter/digit
                let is_mid_letter = matches!(c, 0x0027 | 0x2019);
                let is_mid_num = matches!(c, 0x002E | 0x002C);
                if (is_mid_letter
                    && is_word_letter(toks[i - 1].4)
                    && i + 1 < toks.len()
                    && is_word_letter(toks[i + 1].4))
                    || (is_mid_num
                        && is_word_digit(toks[i - 1].4)
                        && i + 1 < toks.len()
                        && is_word_digit(toks[i + 1].4))
                {
                    i += 1;
                    continue;
                }
                break;
            }
            out.push(SegSlice {
                byte_start: toks[start].0,
                byte_end: toks[i - 1].1,
                u16_start: toks[start].2,
                u16_end: toks[i - 1].2 + toks[i - 1].3,
                is_word_like: Some(true),
            });
            continue;
        }
        // Horizontal whitespace runs stay grouped per UAX #29 WB3d
        if char::from_u32(cp0).is_some_and(|c| c.is_whitespace() && c != '\n' && c != '\r') {
            i += 1;
            while i < toks.len()
                && char::from_u32(toks[i].4)
                    .is_some_and(|c| c.is_whitespace() && c != '\n' && c != '\r')
            {
                i += 1;
            }
            out.push(SegSlice {
                byte_start: toks[start].0,
                byte_end: toks[i - 1].1,
                u16_start: toks[start].2,
                u16_end: toks[i - 1].2 + toks[i - 1].3,
                is_word_like: Some(false),
            });
            continue;
        }
        // Punctuation / symbols / emoji: absorb grapheme cluster tail
        i += 1;
        while i < toks.len() && (is_grapheme_extend(toks[i].4) || toks[i].4 == 0x200D) {
            i += 1;
            if i < toks.len() && toks[i - 1].4 == 0x200D {
                i += 1;
            }
        }
        out.push(SegSlice {
            byte_start: toks[start].0,
            byte_end: toks[i - 1].1,
            u16_start: toks[start].2,
            u16_end: toks[i - 1].2 + toks[i - 1].3,
            is_word_like: Some(false),
        });
    }
    out
}

fn segment_sentences(s: &str) -> Vec<SegSlice> {
    let toks = collect_cp_tokens(s);
    if toks.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < toks.len() {
        let start = i;
        while i < toks.len() {
            let cp = toks[i].4;
            if cp == 0x0A {
                i += 1;
                break;
            }
            if cp == 0x0D {
                i += 1;
                if i < toks.len() && toks[i].4 == 0x0A {
                    i += 1;
                }
                break;
            }
            let is_term = matches!(cp, 0x002E | 0x0021 | 0x003F | 0x3002 | 0xFF01 | 0xFF1F);
            if is_term {
                // Avoid splitting inside decimal numbers like `3.14`
                if cp == 0x002E
                    && i > start
                    && is_word_digit(toks[i - 1].4)
                    && i + 1 < toks.len()
                    && is_word_digit(toks[i + 1].4)
                {
                    i += 1;
                    continue;
                }
                i += 1;
                // Absorb repeated terminators (`...`, `?!`)
                while i < toks.len()
                    && matches!(toks[i].4, 0x002E | 0x0021 | 0x003F | 0x3002 | 0xFF01 | 0xFF1F)
                {
                    i += 1;
                }
                // Absorb closing quotes / brackets
                while i < toks.len()
                    && matches!(
                        toks[i].4,
                        0x0022 | 0x0027 | 0x0029 | 0x005D | 0x007D | 0x201D | 0x2019 | 0x00BB
                    )
                {
                    i += 1;
                }
                // Absorb trailing horizontal whitespace
                while i < toks.len()
                    && char::from_u32(toks[i].4)
                        .is_some_and(|c| c.is_whitespace() && c != '\n' && c != '\r')
                {
                    i += 1;
                }
                // Absorb trailing newline if immediately following
                if i < toks.len() && toks[i].4 == 0x0D {
                    i += 1;
                    if i < toks.len() && toks[i].4 == 0x0A {
                        i += 1;
                    }
                } else if i < toks.len() && toks[i].4 == 0x0A {
                    i += 1;
                }
                break;
            }
            i += 1;
        }
        let last = i - 1;
        out.push(SegSlice {
            byte_start: toks[start].0,
            byte_end: toks[last].1,
            u16_start: toks[start].2,
            u16_end: toks[last].2 + toks[last].3,
            is_word_like: None,
        });
    }
    out
}

fn compute_segments(input: &str, granularity: &str) -> Vec<SegSlice> {
    match granularity {
        "word" => segment_words(input),
        "sentence" => segment_sentences(input),
        _ => segment_graphemes(input),
    }
}

fn alloc_segment_data_obj(vm: &mut Vm, input_val: Value, seg: &str, u16_idx: usize, is_word_like: Option<bool>) -> Value {
    let o = vm.heap.alloc_plain_obj();
    let seg_v = alloc_str_val(vm, seg);
    set_data_prop(vm, o, "segment", seg_v);
    set_data_prop(vm, o, "index", Value::from_number(u16_idx as f64));
    set_data_prop(vm, o, "input", input_val);
    if let Some(wl) = is_word_like {
        set_data_prop(vm, o, "isWordLike", Value::from_bool(wl));
    }
    Value::from_obj_id(o)
}

fn ensure_seg_proto(vm: &mut Vm) -> u32 {
    let existing = get_global_oid(vm, G_SEG_PROTO);
    if is_valid_oid(existing) {
        return existing;
    }
    let proto = vm.heap.alloc_plain_obj();
    set_global_oid(vm, G_SEG_PROTO, proto);
    set_to_string_tag(vm, proto, "Intl.Segmenter");

    def_fn_named_len(vm, proto, "segment", 1, seg_segment);
    def_fn_named_len(vm, proto, "resolvedOptions", 0, seg_resolved_options);

    let ctor = get_global_oid(vm, G_SEG_CTOR);
    finalize_lazy_prototype(vm, ctor, proto);
    proto
}

fn ensure_segments_proto(vm: &mut Vm) -> u32 {
    let existing = get_global_oid(vm, G_SEGMENTS_PROTO);
    if is_valid_oid(existing) {
        return existing;
    }
    let proto = vm.heap.alloc_plain_obj();
    vm.heap.mark_as_proto(proto);
    set_global_oid(vm, G_SEGMENTS_PROTO, proto);

    def_fn_named_len(vm, proto, "containing", 1, segments_containing);
    let k_iter = sym_key_atom(vm, SYM_ITERATOR);
    let iter_fn = alloc_builtin_fn(vm, k_iter, 0, segments_symbol_iterator);
    vm.heap
        .set_own_prop(proto, k_iter, Value::from_obj_id(iter_fn));
    set_prop_attrs(vm, proto, k_iter, true, false, true);
    proto
}

fn ensure_segments_iter_proto(vm: &mut Vm) -> u32 {
    let existing = get_global_oid(vm, G_SEGMENTS_ITER_PROTO);
    if is_valid_oid(existing) {
        return existing;
    }
    let proto = vm.heap.alloc_plain_obj();
    if vm.heap.iterator_proto != INVALID_OBJ {
        vm.heap.set_proto(proto, vm.heap.iterator_proto);
    }
    vm.heap.mark_as_proto(proto);
    set_global_oid(vm, G_SEGMENTS_ITER_PROTO, proto);
    set_to_string_tag(vm, proto, "Segmenter String Iterator");

    def_fn_named_len(vm, proto, "next", 0, segments_iter_next);
    let k_iter = sym_key_atom(vm, SYM_ITERATOR);
    let self_fn = alloc_builtin_fn(vm, k_iter, 0, segments_iter_self);
    vm.heap
        .set_own_prop(proto, k_iter, Value::from_obj_id(self_fn));
    set_prop_attrs(vm, proto, k_iter, true, false, true);
    proto
}

fn intl_seg_ctor(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    if vm.current_new_target.is_undefined() {
        return Err(vm.throw_type_error("Constructor Intl.Segmenter requires 'new'"));
    }
    let locales_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let options_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let requested = canonicalize_locale_list(vm, locales_arg)?;
    let opts = coerce_options_to_object(vm, options_arg, true)?;

    let _locale_matcher = get_string_opt(vm, opts, "localeMatcher", &["lookup", "best fit"])?;
    let granularity = get_string_opt(vm, opts, "granularity", &["grapheme", "word", "sentence"])?
        .unwrap_or_else(|| "grapheme".to_owned());

    let (base_locale, _) = resolve_locale(&requested);
    let cfg = SegmenterConfig {
        locale: base_locale,
        granularity,
    };

    let default_proto = ensure_seg_proto(vm);
    let proto = crate::builtins::proto_from_new_target(vm, default_proto)?;
    let shape = vm.heap.shapes.root_for_proto(proto);
    let oid = vm.heap.alloc_obj(shape, ObjKind::Plain, NO_EXTRA);
    set_instance_data(vm, oid, BRAND_SEG, cfg.encode());
    Ok(Value::from_obj_id(oid))
}

fn seg_resolved_options(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let (_, data) = require_brand(vm, this, BRAND_SEG, "Intl.Segmenter")?;
    let cfg = SegmenterConfig::decode(&data);
    let o = vm.heap.alloc_plain_obj();
    let v = alloc_str_val(vm, &cfg.locale);
    set_data_prop(vm, o, "locale", v);
    let v = alloc_str_val(vm, &cfg.granularity);
    set_data_prop(vm, o, "granularity", v);
    Ok(Value::from_obj_id(o))
}

fn seg_segment(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (_, data) = require_brand(vm, this, BRAND_SEG, "Intl.Segmenter")?;
    let input_str = to_string_checked(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    let input_val = alloc_string_val(vm, input_str);
    let proto = ensure_segments_proto(vm);
    let shape = vm.heap.shapes.root_for_proto(proto);
    let oid = vm.heap.alloc_obj(shape, ObjKind::Plain, NO_EXTRA);
    set_instance_data(vm, oid, BRAND_SEGMENTS, data);
    let k_in = vm.interner.intern(P_SEG_INPUT);
    vm.heap.set_own_prop(oid, k_in, input_val);
    Ok(Value::from_obj_id(oid))
}

fn segments_containing(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (oid, data) = require_brand(vm, this, BRAND_SEGMENTS, "Segments")?;
    let cfg = SegmenterConfig::decode(&data);
    let k_in = vm.interner.intern(P_SEG_INPUT);
    let input_val = vm
        .heap
        .get_own_prop(oid, k_in)
        .unwrap_or(Value::from_str_id(0));
    let input_str = input_val
        .as_str_id()
        .map(|sid| vm.heap.str_ref(sid).to_owned())
        .unwrap_or_default();

    let n = match args.first().copied() {
        None => 0.0,
        Some(v) if v.is_undefined() => 0.0,
        Some(v) => {
            let num = to_number_checked(vm, v)?;
            if num.is_nan() || num == 0.0 {
                0.0
            } else {
                num.trunc()
            }
        }
    };
    let u16_len = kodra_ast::wtf16::utf16_len(&input_str);
    if n < 0.0 || n >= u16_len as f64 || !n.is_finite() {
        return Ok(Value::UNDEFINED);
    }
    let idx = n as usize;
    let segs = compute_segments(&input_str, &cfg.granularity);
    for seg in segs {
        if idx >= seg.u16_start && idx < seg.u16_end {
            let slice = &input_str[seg.byte_start..seg.byte_end];
            return Ok(alloc_segment_data_obj(
                vm,
                input_val,
                slice,
                seg.u16_start,
                seg.is_word_like,
            ));
        }
    }
    Ok(Value::UNDEFINED)
}

fn segments_symbol_iterator(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let (oid, data) = require_brand(vm, this, BRAND_SEGMENTS, "Segments")?;
    let k_in = vm.interner.intern(P_SEG_INPUT);
    let input_val = vm
        .heap
        .get_own_prop(oid, k_in)
        .unwrap_or(Value::from_str_id(0));
    let proto = ensure_segments_iter_proto(vm);
    let shape = vm.heap.shapes.root_for_proto(proto);
    let iter_oid = vm.heap.alloc_obj(shape, ObjKind::Plain, NO_EXTRA);
    set_instance_data(vm, iter_oid, BRAND_SEGMENTS_ITER, data);
    vm.heap.set_own_prop(iter_oid, k_in, input_val);
    let k_idx = vm.interner.intern(P_SEG_IDX);
    vm.heap.set_own_prop(iter_oid, k_idx, Value::from_int(0));
    Ok(Value::from_obj_id(iter_oid))
}

fn segments_iter_self(_vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(this)
}

fn segments_iter_next(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let (oid, data) = require_brand(vm, this, BRAND_SEGMENTS_ITER, "Segment Iterator")?;
    let cfg = SegmenterConfig::decode(&data);
    let k_in = vm.interner.intern(P_SEG_INPUT);
    let k_idx = vm.interner.intern(P_SEG_IDX);
    let input_val = vm
        .heap
        .get_own_prop(oid, k_in)
        .unwrap_or(Value::from_str_id(0));
    let cur_idx = vm
        .heap
        .get_own_prop(oid, k_idx)
        .and_then(Value::as_int)
        .unwrap_or(0) as usize;
    let input_str = input_val
        .as_str_id()
        .map(|sid| vm.heap.str_ref(sid).to_owned())
        .unwrap_or_default();
    let segs = compute_segments(&input_str, &cfg.granularity);
    if cur_idx >= segs.len() {
        return Ok(make_iter_result(vm, Value::UNDEFINED, true));
    }
    let seg = &segs[cur_idx];
    vm.heap
        .set_own_prop(oid, k_idx, Value::from_int((cur_idx + 1) as i32));
    let slice = &input_str[seg.byte_start..seg.byte_end];
    let obj = alloc_segment_data_obj(vm, input_val, slice, seg.u16_start, seg.is_word_like);
    Ok(make_iter_result(vm, obj, false))
}

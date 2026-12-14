/// Fast zero-dependency YAML frontmatter parser for TC39 Test262 files (`/*--- ... ---*/`).

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct NegativeSpec {
    pub phase: String,
    pub error_type: String,
}

#[derive(Debug, Clone, Default)]
pub struct Frontmatter {
    pub includes: Vec<String>,
    pub flags: Vec<String>,
    pub features: Vec<String>,
    pub negative: Option<NegativeSpec>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Section {
    None,
    Includes,
    Flags,
    Features,
    Negative,
    Other,
}

impl Frontmatter {
    pub fn parse(src: &str) -> Self {
        let mut fm = Self::default();
        let Some(start_idx) = src.find("/*---") else {
            return fm;
        };
        let rest = &src[start_idx + 5..];
        let Some(end_idx) = rest.find("---*/") else {
            return fm;
        };
        let yaml = &rest[..end_idx];

        let mut section = Section::None;
        let mut neg = NegativeSpec::default();
        let mut has_neg = false;

        for raw_line in yaml.lines() {
            let line = raw_line.trim_end_matches('\r');
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }

            let is_indented = line.starts_with(' ') || line.starts_with('\t');
            let is_list_item = trimmed == "-" || trimmed.starts_with("- ");
            if !is_indented && !is_list_item {
                if let Some((key, val_raw)) = trimmed.split_once(':') {
                    let key = key.trim();
                    let val = strip_inline_comment(val_raw).trim();
                    match key {
                        "includes" => {
                            section = Section::Includes;
                            if !val.is_empty() {
                                parse_inline_list(val, &mut fm.includes);
                                section = Section::None;
                            }
                        }
                        "flags" => {
                            section = Section::Flags;
                            if !val.is_empty() {
                                parse_inline_list(val, &mut fm.flags);
                                section = Section::None;
                            }
                        }
                        "features" => {
                            section = Section::Features;
                            if !val.is_empty() {
                                parse_inline_list(val, &mut fm.features);
                                section = Section::None;
                            }
                        }
                        "negative" => {
                            has_neg = true;
                            section = Section::Negative;
                            if !val.is_empty() {
                                parse_inline_negative(val, &mut neg);
                                section = Section::None;
                            }
                        }
                        _ => {
                            section = Section::Other;
                        }
                    }
                } else {
                    section = Section::Other;
                }
                continue;
            }

            match section {
                Section::Includes => {
                    if let Some(item) = parse_list_item(trimmed) {
                        fm.includes.push(item);
                    }
                }
                Section::Flags => {
                    if let Some(item) = parse_list_item(trimmed) {
                        fm.flags.push(item);
                    }
                }
                Section::Features => {
                    if let Some(item) = parse_list_item(trimmed) {
                        fm.features.push(item);
                    }
                }
                Section::Negative => {
                    if let Some((k, v)) = trimmed.split_once(':') {
                        let k = k.trim();
                        let v = unquote(strip_inline_comment(v).trim());
                        match k {
                            "phase" => neg.phase = v.to_owned(),
                            "type" => neg.error_type = v.to_owned(),
                            _ => {}
                        }
                    }
                }
                Section::None | Section::Other => {}
            }
        }

        if has_neg {
            fm.negative = Some(neg);
        }
        fm
    }

    #[inline]
    pub fn has_flag(&self, name: &str) -> bool {
        self.flags.iter().any(|f| f == name)
    }

    #[inline]
    pub fn is_module(&self) -> bool {
        self.has_flag("module")
    }

    #[inline]
    pub fn is_async(&self) -> bool {
        self.has_flag("async")
    }

    #[inline]
    pub fn is_only_strict(&self) -> bool {
        self.has_flag("onlyStrict")
    }

    #[inline]
    pub fn is_raw(&self) -> bool {
        self.has_flag("raw")
    }
}

fn strip_inline_comment(s: &str) -> &str {
    let bytes = s.as_bytes();
    let mut in_single = false;
    let mut in_double = false;
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'\'' if !in_double => in_single = !in_single,
            b'"' if !in_single => in_double = !in_double,
            b'#' if !in_single && !in_double => {
                if i == 0 || bytes[i - 1].is_ascii_whitespace() {
                    return &s[..i];
                }
            }
            _ => {}
        }
    }
    s
}

fn unquote(s: &str) -> &str {
    let s = s.trim();
    if s.len() >= 2 {
        let first = s.as_bytes()[0];
        let last = s.as_bytes()[s.len() - 1];
        if (first == b'"' && last == b'"') || (first == b'\'' && last == b'\'') {
            return &s[1..s.len() - 1];
        }
    }
    s
}

fn parse_inline_list(val: &str, out: &mut Vec<String>) {
    let inner = val
        .trim()
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(val);
    for part in inner.split(',') {
        let item = unquote(part.trim());
        if !item.is_empty() {
            out.push(item.to_owned());
        }
    }
}

fn parse_list_item(trimmed: &str) -> Option<String> {
    let rest = trimmed.strip_prefix('-')?;
    let val = unquote(strip_inline_comment(rest).trim());
    if val.is_empty() {
        None
    } else {
        Some(val.to_owned())
    }
}

fn parse_inline_negative(val: &str, neg: &mut NegativeSpec) {
    let inner = val
        .trim()
        .strip_prefix('{')
        .and_then(|s| s.strip_suffix('}'))
        .unwrap_or(val);
    for part in inner.split(',') {
        if let Some((k, v)) = part.split_once(':') {
            let k = k.trim();
            let v = unquote(v.trim());
            match k {
                "phase" => neg.phase = v.to_owned(),
                "type" => neg.error_type = v.to_owned(),
                _ => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_inline_and_multiline_frontmatter() {
        let src = concat!(
            "// header\r\n",
            "/*---\r\n",
            "description: test\r\n",
            "includes: [propertyHelper.js, 'compareArray.js']\r\n",
            "flags:\r\n",
            "  - onlyStrict\r\n",
            "- async # comment\r\n",
            "features:\r\n",
            "  - Symbol\r\n",
            "  - BigInt\r\n",
            "negative:\r\n",
            "    phase: runtime\r\n",
            "    type: TypeError\r\n",
            "---*/\r\n",
            "assert(true);\r\n",
        );
        let fm = Frontmatter::parse(src);
        assert_eq!(fm.includes, vec!["propertyHelper.js", "compareArray.js"]);
        assert_eq!(fm.flags, vec!["onlyStrict", "async"]);
        assert_eq!(fm.features, vec!["Symbol", "BigInt"]);
        assert!(fm.is_only_strict());
        assert!(fm.is_async());
        assert!(!fm.is_module());
        assert_eq!(
            fm.negative,
            Some(NegativeSpec {
                phase: "runtime".into(),
                error_type: "TypeError".into(),
            })
        );
    }

    #[test]
    fn parses_inline_negative_and_missing_frontmatter() {
        let src = "/*---\nnegative: { phase: parse, type: SyntaxError }\n---*/\n1+;";
        let fm = Frontmatter::parse(src);
        assert_eq!(
            fm.negative,
            Some(NegativeSpec {
                phase: "parse".into(),
                error_type: "SyntaxError".into(),
            })
        );

        let bare = Frontmatter::parse("var x = 1;");
        assert!(bare.includes.is_empty());
        assert!(bare.flags.is_empty());
        assert!(bare.negative.is_none());
    }
}

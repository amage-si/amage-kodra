//! Deterministic filesystem ES module loader with native TypeScript stripping
//! and full Pilar 1 `LoadedModule` / `ModuleLoadError` integration.
//!
//! Resolution precedence (deterministic, zero silent ambiguity):
//! 1. Exact path if it exists as a regular file (NEVER falls back if the exact file exists).
//! 2. For relative specifiers (`./` or `../`) when exact path does not exist:
//!    - `.js` -> try `.ts`, `.mts` (TypeScript NodeNext ESM convention)
//!    - `.mjs` -> try `.mts`, `.ts`
//!    - `.cjs` -> try `.cts`, `.ts`
//!    - Extensionless -> try `.ts`, `.mts`, `.js`, `.mjs`, then directory `/index.{ts,mts,js,mjs}`
//! 3. Canonicalize symlinks so identical target files always share one module instance.
//! 4. Pure `.js`/`.mjs` files return `LoadedModule::js` directly (ZERO TS cost, ZERO copy!).

use crate::diag_bridge::ts_offset_map;
use crate::ts_hints::convert_ts_type_table_without_interner;
use kodra_ast::Span;
use kodra_diag::codes;
use kodra_ts::{is_dts_path, is_ts_path, is_tsx_path, strip_typescript_with_options, StripOptions};
use kodra_vm::{LoadedModule, ModuleLoadError, ModuleLoader};
use std::fs;
use std::path::{Component, Path, PathBuf};

#[derive(Debug, Clone)]
pub struct CliModuleLoader {
    pub base_dir: PathBuf,
    pub force_ts: bool,
}

impl CliModuleLoader {
    pub fn new(base_dir: impl Into<PathBuf>, force_ts: bool) -> Self {
        Self {
            base_dir: base_dir.into(),
            force_ts,
        }
    }

    pub fn resolve_path(&self, specifier: &str, referrer: Option<&str>) -> Result<PathBuf, String> {
        let base = referrer
            .and_then(|r| Path::new(r).parent())
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(&self.base_dir);

        let is_relative = specifier.starts_with("./") || specifier.starts_with("../");
        let candidate = if Path::new(specifier).is_absolute() {
            PathBuf::from(specifier)
        } else {
            base.join(specifier)
        };

        // 1. Exact file wins unconditionally (never fall back when exact file exists!)
        if candidate.is_file() {
            return Ok(canonical_or_norm(&candidate));
        }

        // 2. Deterministic TS/extensionless fallback for relative or absolute paths
        if is_relative || Path::new(specifier).is_absolute() {
            let s = candidate.to_string_lossy();
            if let Some(stem) = s.strip_suffix(".js") {
                for ext in [".ts", ".mts"] {
                    let alt = PathBuf::from(format!("{stem}{ext}"));
                    if alt.is_file() {
                        return Ok(canonical_or_norm(&alt));
                    }
                }
            } else if let Some(stem) = s.strip_suffix(".mjs") {
                for ext in [".mts", ".ts"] {
                    let alt = PathBuf::from(format!("{stem}{ext}"));
                    if alt.is_file() {
                        return Ok(canonical_or_norm(&alt));
                    }
                }
            } else if let Some(stem) = s.strip_suffix(".cjs") {
                for ext in [".cts", ".ts"] {
                    let alt = PathBuf::from(format!("{stem}{ext}"));
                    if alt.is_file() {
                        return Ok(canonical_or_norm(&alt));
                    }
                }
            } else if candidate.extension().is_none() {
                for ext in ["ts", "mts", "js", "mjs"] {
                    let alt = candidate.with_extension(ext);
                    if alt.is_file() {
                        return Ok(canonical_or_norm(&alt));
                    }
                }
                if candidate.is_dir() {
                    for idx in ["index.ts", "index.mts", "index.js", "index.mjs"] {
                        let alt = candidate.join(idx);
                        if alt.is_file() {
                            return Ok(canonical_or_norm(&alt));
                        }
                    }
                }
            }
        }

        Err(format!(
            "Cannot resolve module '{specifier}' from '{}'",
            base.display()
        ))
    }
}

/// Build a `LoadedModule` from raw source text (performing TS strip/lower when applicable,
/// preserving the original `.ts` text for diagnostic snippets and exact `OffsetMap`).
pub fn build_loaded_module(
    filename: &str,
    raw: String,
    force_ts: bool,
) -> Result<LoadedModule, ModuleLoadError> {
    if is_dts_path(filename) {
        return Err(ModuleLoadError::typescript(
            format!("Cannot execute TypeScript declaration file '{filename}'"),
            codes::E2003_TS_DTS_EXECUTION,
            filename.to_owned(),
            raw,
            Span::new(0, 0),
            Some("`.d.ts` files contain only type declarations and cannot be executed.".to_owned()),
        ));
    }
    if is_tsx_path(filename) {
        return Err(ModuleLoadError::typescript(
            format!("JSX/TSX file '{filename}' is not supported by kodra-ts"),
            codes::E2002_TS_UNSUPPORTED,
            filename.to_owned(),
            raw,
            Span::new(0, 0),
            Some("Use plain `.ts` or `.mts` files without JSX syntax.".to_owned()),
        ));
    }
    if force_ts || is_ts_path(filename) {
        match strip_typescript_with_options(
            &raw,
            &StripOptions {
                filename: Some(filename.to_owned()),
            },
        ) {
            Ok(out) => {
                let hints = convert_ts_type_table_without_interner(&out.type_table, &out.code);
                let loaded = if let Some(map) = ts_offset_map(&out.offset_segments) {
                    LoadedModule::lowered(raw, out.code, map)
                } else {
                    LoadedModule::erased(raw, out.code)
                };
                Ok(loaded.with_type_hints(hints))
            }
            Err(e) => Err(ModuleLoadError::typescript(
                e.message,
                e.code,
                filename.to_owned(),
                raw,
                Span::new(e.span.start, e.span.end),
                e.hint,
            )),
        }
    } else {
        Ok(LoadedModule::js(raw))
    }
}

impl ModuleLoader for CliModuleLoader {
    fn resolve(&self, specifier: &str, referrer: Option<&str>) -> Result<String, String> {
        let p = self.resolve_path(specifier, referrer)?;
        Ok(p.to_string_lossy().into_owned())
    }

    fn resolve_module(
        &self,
        specifier: &str,
        referrer: Option<&str>,
    ) -> Result<String, ModuleLoadError> {
        self.resolve(specifier, referrer).map_err(|msg| {
            let mut err = ModuleLoadError::resolve(msg);
            if !specifier.starts_with("./") && !specifier.starts_with("../") && !specifier.starts_with('/') {
                err.hint = Some(
                    "Bare package specifiers are not resolved automatically; use a relative path like './file.ts'.".to_owned(),
                );
            }
            err
        })
    }

    fn load(&self, resolved_id: &str) -> Result<String, String> {
        let loaded = self.load_module(resolved_id).map_err(|e| e.message)?;
        Ok(loaded.executable_str().to_owned())
    }

    fn load_module(&self, resolved_id: &str) -> Result<LoadedModule, ModuleLoadError> {
        let raw = fs::read_to_string(resolved_id)
            .map_err(|e| ModuleLoadError::io(format!("Cannot load module '{resolved_id}': {e}")))?;
        build_loaded_module(resolved_id, raw, self.force_ts)
    }
}

fn canonical_or_norm(path: &Path) -> PathBuf {
    path.canonicalize().unwrap_or_else(|_| normalize_path(path))
}

fn normalize_path(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push(comp);
                }
            }
            other => out.push(other),
        }
    }
    out
}

pub fn is_module_path(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    lower.ends_with(".mjs") || lower.ends_with(".mts")
}

/// Detect if source text uses top-level `import` / `export` so `kodra run foo.ts`
/// works seamlessly for both script-style `.ts` and ES-module `.ts` files!
pub fn source_looks_like_esm(src: &str) -> bool {
    use kodra_ts::lexer::TokKind;
    let mut lex = kodra_ts::lexer::Lexer::new(src);
    let mut brace_depth = 0u32;
    let mut paren_depth = 0u32;
    let mut bracket_depth = 0u32;
    let mut template_brace_stack: Vec<u32> = Vec::new();
    let mut prev_is_stmt_boundary = true;
    let mut can_start_regex = true;
    let mut last_pos = 0usize;
    loop {
        let tok = match lex.next_token() {
            Ok(t) => t,
            Err(_) => {
                // Recover past any lexical error (e.g. non-ASCII regex/JSX noise)
                // without losing top-level `export`/`import` later in the file.
                if lex.pos() <= last_pos {
                    return false;
                }
                last_pos = lex.pos();
                prev_is_stmt_boundary = false;
                can_start_regex = true;
                continue;
            }
        };
        last_pos = lex.pos();
        let tok = if matches!(tok.kind, TokKind::Slash | TokKind::SlashAssign) && can_start_regex {
            match lex.lex_regexp(tok.span.start as usize) {
                Ok(rt) => {
                    last_pos = lex.pos();
                    rt
                }
                Err(_) => {
                    last_pos = lex.pos();
                    tok
                }
            }
        } else {
            tok
        };
        match tok.kind {
            TokKind::Eof => return false,
            TokKind::TemplateHead => {
                template_brace_stack.push(brace_depth);
                brace_depth += 1;
                prev_is_stmt_boundary = false;
                can_start_regex = true;
            }
            TokKind::LBrace => {
                brace_depth += 1;
                prev_is_stmt_boundary = true;
                can_start_regex = true;
            }
            TokKind::RBrace => {
                brace_depth = brace_depth.saturating_sub(1);
                if template_brace_stack.last().copied() == Some(brace_depth) {
                    template_brace_stack.pop();
                    if let Ok(tail) = lex.next_template_tail() {
                        last_pos = lex.pos();
                        if tail.kind == TokKind::TemplateMid {
                            template_brace_stack.push(brace_depth);
                            brace_depth += 1;
                            can_start_regex = true;
                        } else {
                            can_start_regex = false;
                        }
                    } else {
                        can_start_regex = false;
                    }
                    prev_is_stmt_boundary = false;
                } else {
                    prev_is_stmt_boundary = true;
                    can_start_regex = true;
                }
            }
            TokKind::LParen => {
                paren_depth += 1;
                prev_is_stmt_boundary = false;
                can_start_regex = true;
            }
            TokKind::RParen => {
                paren_depth = paren_depth.saturating_sub(1);
                prev_is_stmt_boundary = false;
                can_start_regex = false;
            }
            TokKind::LBracket => {
                bracket_depth += 1;
                prev_is_stmt_boundary = false;
                can_start_regex = true;
            }
            TokKind::RBracket => {
                bracket_depth = bracket_depth.saturating_sub(1);
                prev_is_stmt_boundary = false;
                can_start_regex = false;
            }
            TokKind::Semi => {
                prev_is_stmt_boundary = true;
                can_start_regex = true;
            }
            TokKind::Export
                if brace_depth == 0
                    && paren_depth == 0
                    && bracket_depth == 0
                    && (prev_is_stmt_boundary || tok.line_before) =>
            {
                return true;
            }
            TokKind::Import
                if brace_depth == 0
                    && paren_depth == 0
                    && bracket_depth == 0
                    && (prev_is_stmt_boundary || tok.line_before) =>
            {
                if let Ok(next) = lex.next_token() {
                    if !matches!(next.kind, TokKind::LParen | TokKind::Dot) {
                        return true;
                    }
                }
                prev_is_stmt_boundary = false;
                can_start_regex = false;
            }
            TokKind::Ident
            | TokKind::PrivateIdent
            | TokKind::Number
            | TokKind::Str
            | TokKind::RegExp
            | TokKind::TemplateNoSub
            | TokKind::TemplateTail
            | TokKind::This
            | TokKind::Super
            | TokKind::True
            | TokKind::False
            | TokKind::Null
            | TokKind::PlusPlus
            | TokKind::MinusMinus => {
                prev_is_stmt_boundary = false;
                can_start_regex = false;
            }
            _ => {
                prev_is_stmt_boundary = false;
                can_start_regex = true;
            }
        }
    }
}

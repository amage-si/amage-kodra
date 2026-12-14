//! Deterministic filesystem ES module loader with native TypeScript stripping.
//!
//! Resolution precedence (deterministic, zero silent ambiguity):
//! 1. Exact path if it exists as a regular file (NEVER falls back if the exact file exists).
//! 2. For relative specifiers (`./` or `../`) when exact path does not exist:
//!    - `.js` -> try `.ts`, `.mts` (TypeScript NodeNext ESM convention)
//!    - `.mjs` -> try `.mts`, `.ts`
//!    - `.cjs` -> try `.cts`, `.ts`
//!    - Extensionless -> try `.ts`, `.mts`, `.js`, `.mjs`, then `/index.{ts,mts,js,mjs}`
//! 3. Canonicalize symlinks so identical target files always share one module instance.
//! 4. Pure `.js`/`.mjs` files bypass `kodra-ts` completely (ZERO overhead!).

use kodra_ts::{is_dts_path, is_ts_path, is_tsx_path, strip_typescript_with_options, StripOptions};
use kodra_vm::ModuleLoader;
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

impl ModuleLoader for CliModuleLoader {
    fn resolve(&self, specifier: &str, referrer: Option<&str>) -> Result<String, String> {
        let p = self.resolve_path(specifier, referrer)?;
        Ok(p.to_string_lossy().into_owned())
    }

    fn load(&self, resolved_id: &str) -> Result<String, String> {
        if is_dts_path(resolved_id) {
            return Err(format!(
                "Cannot execute TypeScript declaration file '{resolved_id}'"
            ));
        }
        if is_tsx_path(resolved_id) {
            return Err(format!(
                "JSX/TSX file '{resolved_id}' is not supported by kodra-ts"
            ));
        }
        let raw = fs::read_to_string(resolved_id)
            .map_err(|e| format!("Cannot load module '{resolved_id}': {e}"))?;
        if self.force_ts || is_ts_path(resolved_id) {
            let out = strip_typescript_with_options(
                &raw,
                &StripOptions {
                    filename: Some(resolved_id.to_owned()),
                },
            )
            .map_err(|e| e.to_string())?;
            Ok(out.code)
        } else {
            Ok(raw)
        }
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

/// Heuristic: detect if a `.ts` file uses top-level `import` / `export` so `kodra run foo.ts`
/// works seamlessly for both script-style `.ts` and ES-module `.ts` files!
pub fn source_looks_like_esm(src: &str) -> bool {
    let mut lex = kodra_ts::lexer::Lexer::new(src);
    let mut brace_depth = 0u32;
    let mut paren_depth = 0u32;
    let mut bracket_depth = 0u32;
    let mut prev_is_stmt_boundary = true;
    loop {
        let Ok(tok) = lex.next_token() else {
            return false;
        };
        match tok.kind {
            kodra_ts::lexer::TokKind::Eof => return false,
            kodra_ts::lexer::TokKind::LBrace => {
                brace_depth += 1;
                prev_is_stmt_boundary = true;
            }
            kodra_ts::lexer::TokKind::RBrace => {
                brace_depth = brace_depth.saturating_sub(1);
                prev_is_stmt_boundary = true;
            }
            kodra_ts::lexer::TokKind::LParen => {
                paren_depth += 1;
                prev_is_stmt_boundary = false;
            }
            kodra_ts::lexer::TokKind::RParen => {
                paren_depth = paren_depth.saturating_sub(1);
                prev_is_stmt_boundary = false;
            }
            kodra_ts::lexer::TokKind::LBracket => {
                bracket_depth += 1;
                prev_is_stmt_boundary = false;
            }
            kodra_ts::lexer::TokKind::RBracket => {
                bracket_depth = bracket_depth.saturating_sub(1);
                prev_is_stmt_boundary = false;
            }
            kodra_ts::lexer::TokKind::Semi => {
                prev_is_stmt_boundary = true;
            }
            kodra_ts::lexer::TokKind::Export
                if brace_depth == 0
                    && paren_depth == 0
                    && bracket_depth == 0
                    && (prev_is_stmt_boundary || tok.line_before) =>
            {
                return true;
            }
            kodra_ts::lexer::TokKind::Import
                if brace_depth == 0
                    && paren_depth == 0
                    && bracket_depth == 0
                    && (prev_is_stmt_boundary || tok.line_before) =>
            {
                // Ignore dynamic `import(...)` and `import.meta`!
                if let Ok(next) = lex.next_token() {
                    if !matches!(
                        next.kind,
                        kodra_ts::lexer::TokKind::LParen | kodra_ts::lexer::TokKind::Dot
                    ) {
                        return true;
                    }
                }
                prev_is_stmt_boundary = false;
            }
            _ => {
                prev_is_stmt_boundary = false;
            }
        }
    }
}

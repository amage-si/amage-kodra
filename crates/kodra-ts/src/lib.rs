//! `kodra-ts` — Zero-dependency, sub-millisecond native TypeScript stripper and light lowering engine.
//!
//! # Guarantees
//! - **1:1 Byte-Offset & Line Identity** for all erasable TypeScript syntax (`interface`, `type`,
//!   `declare`, type annotations, generics, `as`/`satisfies`, non-null `!`, `import type`/`export type`,
//!   class modifiers, overload signatures) — replacing erased bytes with ASCII spaces (and a single
//!   leading `;` ASI barrier on erased statements) while preserving `\n`, `\r`, U+2028, and U+2029.
//!   When only type erasure occurs, `StripOutput::is_byte_identity` is `true` and `offset_segments`
//!   is empty (zero overhead).
//! - **Line-Preserving Lowering + Exact `TsOffsetSegment`s** for standard `enum` (numeric, string,
//!   auto-increment, constant bitflags, reverse-mapping, single-eval initializers, scope-aware
//!   shadowing) and safe constructor parameter properties (`constructor(public x: number)`).
//! - **Honest Explicit Diagnostics (`KODRA_E2xxx`)** for unsupported constructs (`namespace` with
//!   runtime, decorators, JSX/TSX, `<Type>expr`, `import =` / `export =`, `.d.ts` execution,
//!   conditional `super()` with parameter properties) — never silently miscompiling!

pub mod hints;
pub mod lexer;
pub mod patch;
pub mod stripper;
pub mod types;

pub use hints::{
    parse_type_ref, TsFieldDef, TsFnHint, TsInterfaceDef, TsParamDef, TsTypeRef, TsTypeTable,
};
pub use lexer::{TsError, TsSpan};
pub use patch::{map_offset, map_span, TsOffsetMapping, TsOffsetSegment};

/// Options controlling TypeScript transformation.
#[derive(Debug, Clone, Default)]
pub struct StripOptions {
    /// Optional filename (used to reject executing `.d.ts`/`.d.mts`/`.d.cts` declaration files).
    pub filename: Option<String>,
}

/// Output of stripping/lowering TypeScript source to executable JavaScript.
#[derive(Debug, Clone)]
pub struct StripOutput {
    /// Executable JavaScript source.
    pub code: String,
    /// Offset segments mapping generated JS byte offsets back to original `.ts` byte offsets.
    /// Empty when `is_byte_identity == true` (100% 1:1 identity fast path).
    pub offset_segments: Vec<TsOffsetSegment>,
    /// `true` iff every byte offset in `code` maps 1:1 to the exact same byte offset in original source.
    pub is_byte_identity: bool,
    /// `true` if any TypeScript syntax was erased or lowered.
    pub has_ts_syntax: bool,
    /// Structured TypeScript type hints (interfaces, classes, type aliases, and function
    /// signatures keyed by executable JS byte offsets) extracted in the same single pass.
    /// Empty (zero heap allocations) for plain JavaScript inputs.
    pub type_table: TsTypeTable,
}

impl StripOutput {
    /// Map a generated JS byte offset back to the original `.ts` byte offset.
    #[inline]
    pub fn map_offset(&self, exec_offset: u32) -> u32 {
        patch::map_offset(&self.offset_segments, exec_offset)
    }

    /// Map a generated JS span back to the original `.ts` span.
    #[inline]
    pub fn map_span(&self, span: TsSpan) -> TsSpan {
        patch::map_span(&self.offset_segments, span)
    }
}

/// Strip/lower TypeScript source to executable JavaScript with default options.
pub fn strip_typescript(src: &str) -> Result<StripOutput, TsError> {
    strip_typescript_with_options(src, &StripOptions::default())
}

/// Strip/lower TypeScript source to executable JavaScript with explicit options.
pub fn strip_typescript_with_options(
    src: &str,
    opts: &StripOptions,
) -> Result<StripOutput, TsError> {
    if let Some(ref name) = opts.filename {
        if is_dts_path(name) {
            return Err(TsError::new(
                "KODRA_E2003",
                format!("Cannot execute TypeScript declaration file '{name}'"),
                TsSpan::new(0, 0),
            )
            .with_hint("`.d.ts` files contain only type declarations and no runtime JavaScript."));
        }
        if is_tsx_path(name) {
            return Err(TsError::new(
                "KODRA_E2002",
                format!("JSX/TSX file '{name}' is not supported by kodra-ts"),
                TsSpan::new(0, 0),
            )
            .with_hint("Use plain `.ts` or `.mts` files without JSX syntax."));
        }
    }

    let res = stripper::Stripper::run(src)?;
    let is_byte_identity = res.offset_segments.is_empty() && res.code.len() == src.len();
    Ok(StripOutput {
        code: res.code,
        offset_segments: res.offset_segments,
        is_byte_identity,
        has_ts_syntax: res.has_ts_syntax,
        type_table: res.type_table,
    })
}

/// Returns `true` if `path` has a TypeScript source extension (`.ts`, `.mts`, `.cts`)
/// and is NOT a declaration file (`.d.ts`, `.d.mts`, `.d.cts`).
pub fn is_ts_path(path: &str) -> bool {
    if is_dts_path(path) {
        return false;
    }
    let lower = path.to_ascii_lowercase();
    lower.ends_with(".ts") || lower.ends_with(".mts") || lower.ends_with(".cts")
}

/// Returns `true` if `path` is a TypeScript declaration file (`.d.ts`, `.d.mts`, `.d.cts`).
pub fn is_dts_path(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    lower.ends_with(".d.ts") || lower.ends_with(".d.mts") || lower.ends_with(".d.cts")
}

/// Returns `true` if `path` is a JSX/TSX file (`.tsx`, `.jsx`).
pub fn is_tsx_path(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    lower.ends_with(".tsx") || lower.ends_with(".jsx")
}

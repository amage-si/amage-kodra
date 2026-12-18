//! Bridge `kodra_ts::TsTypeTable` -> `kodra_bytecode::ProgramTypeHints` so extracted
//! TypeScript annotations flow cleanly into `kodra-vm` / `kodra-jit` with O(log N) lookup
//! and zero dependency from `kodra-vm` on `kodra-ts`.

use kodra_ast::Interner;
use kodra_bytecode::{ChunkTypeHints, ProgramTypeHints, TsFieldHint, TsTypeHint};
use kodra_ts::lexer::{Lexer, TokKind};
use kodra_ts::{TsFnHint, TsTypeRef, TsTypeTable};

/// Convert a [`TsTypeTable`] into [`ProgramTypeHints`] using `interner` for flattened
/// `this` class/interface field names (`this_fields`).
pub fn convert_ts_type_table(table: &TsTypeTable, interner: &mut Interner) -> ProgramTypeHints {
    convert_ts_type_table_inner(table, None, Some(interner))
}

/// Convert a [`TsTypeTable`] into [`ProgramTypeHints`] using the stripped executable JS
/// (`exec_code`) to also populate verified alternate prefix/suffix offsets (`export`,
/// `export default`, `async`, `static`, `get`, `set`, method keys, arrow `(`) so both
/// statement-start and `function`-keyword spans match in O(log N).
pub fn convert_ts_type_table_with_code(
    table: &TsTypeTable,
    exec_code: &str,
    interner: Option<&mut Interner>,
) -> ProgramTypeHints {
    convert_ts_type_table_inner(table, Some(exec_code), interner)
}

/// Convert a [`TsTypeTable`] into [`ProgramTypeHints`] without an [`Interner`] (used by
/// [`crate::loader::build_loaded_module`] when loading `.ts`/`.mts` modules).
///
/// Converts `param_types`, `return_type`, and verified alternate start offsets cleanly,
/// leaving `this_fields` empty when no interner is available.
pub fn convert_ts_type_table_without_interner(
    table: &TsTypeTable,
    exec_code: &str,
) -> ProgramTypeHints {
    convert_ts_type_table_inner(table, Some(exec_code), None)
}

fn convert_ts_type_table_inner(
    table: &TsTypeTable,
    exec_code: Option<&str>,
    mut interner: Option<&mut Interner>,
) -> ProgramTypeHints {
    if table.is_empty() || table.functions.is_empty() {
        return ProgramTypeHints::default();
    }

    let mut canonical_entries: Vec<(u32, ChunkTypeHints)> =
        Vec::with_capacity(table.functions.len());
    let mut alt_entries: Vec<(u32, ChunkTypeHints)> = Vec::new();
    let mut alt_buf: Vec<u32> = Vec::with_capacity(4);

    for fn_hint in &table.functions {
        let chunk_hints = build_chunk_hints(table, fn_hint, interner.as_deref_mut());
        canonical_entries.push((fn_hint.exec_offset, chunk_hints));

        if let Some(code) = exec_code {
            alt_buf.clear();
            collect_verified_alt_offsets(table, code, fn_hint.exec_offset, &mut alt_buf);
            if !alt_buf.is_empty() {
                let last_hints = &canonical_entries
                    .last()
                    .expect("just pushed canonical entry")
                    .1;
                for &alt_off in &alt_buf {
                    if alt_off != fn_hint.exec_offset {
                        alt_entries.push((alt_off, last_hints.clone()));
                    }
                }
            }
        }
    }

    // Push canonical entries before alt entries so stable sort + dedup always prefers canonical.
    canonical_entries.extend(alt_entries);
    canonical_entries.sort_by_key(|(off, _)| *off);
    canonical_entries.dedup_by_key(|(off, _)| *off);

    ProgramTypeHints {
        functions: canonical_entries,
    }
}

fn build_chunk_hints(
    table: &TsTypeTable,
    fn_hint: &TsFnHint,
    interner: Option<&mut Interner>,
) -> ChunkTypeHints {
    let param_types: Vec<TsTypeHint> = fn_hint
        .params
        .iter()
        .map(|p| {
            if p.is_rest {
                TsTypeHint::Array
            } else if p.optional {
                // Optional parameters may receive `undefined` at runtime.
                TsTypeHint::Unknown
            } else {
                map_type_ref(table, &p.ty)
            }
        })
        .collect();

    let return_type = map_type_ref(table, &fn_hint.return_ty);

    let this_fields = match (fn_hint.owner_class.as_deref(), interner) {
        (Some(class_name), Some(interner)) => {
            let flat = table.resolve_flattened_fields(class_name);
            flat.into_iter()
                .map(|field| {
                    let ty = if field.optional {
                        TsTypeHint::Unknown
                    } else {
                        map_type_ref(table, &field.ty)
                    };
                    TsFieldHint {
                        name: interner.intern(&field.name),
                        ty,
                    }
                })
                .collect()
        }
        _ => Vec::new(),
    };

    ChunkTypeHints {
        param_types,
        return_type,
        this_fields,
    }
}

fn map_type_ref(table: &TsTypeTable, ty: &TsTypeRef) -> TsTypeHint {
    match table.resolve_type(ty) {
        TsTypeRef::Number => TsTypeHint::Number,
        TsTypeRef::String => TsTypeHint::String,
        TsTypeRef::Boolean => TsTypeHint::Boolean,
        TsTypeRef::Null => TsTypeHint::Null,
        TsTypeRef::Undefined | TsTypeRef::Void => TsTypeHint::Undefined,
        TsTypeRef::Array(_) => TsTypeHint::Array,
        TsTypeRef::Named(name) => {
            if table.resolve_interface(&name).is_some() {
                TsTypeHint::Object
            } else {
                TsTypeHint::Unknown
            }
        }
        TsTypeRef::BigInt | TsTypeRef::Unknown => TsTypeHint::Unknown,
    }
}

/// Probe up to a handful of adjacent prefix/suffix tokens around `canonical_offset` in
/// `exec_code` and verify each candidate against `TsTypeTable::find_fn_at_offset` (O(log N)).
///
/// Only candidates that resolve back to `canonical_offset` are emitted, making false
/// matches on adjacent untyped functions impossible.
fn collect_verified_alt_offsets(
    table: &TsTypeTable,
    exec_code: &str,
    canonical_offset: u32,
    out: &mut Vec<u32>,
) {
    let bytes = exec_code.as_bytes();
    let base = (canonical_offset as usize).min(bytes.len());

    // 1. Backward scan over prefix keywords (`export`, `default`, `async`, `static`, `get`, `set`, `*`).
    let mut pos = base;
    for _ in 0..4 {
        pos = skip_ws_and_block_comments_back(bytes, pos);
        if pos == 0 {
            break;
        }
        let b = bytes[pos - 1];
        if b == b'*' {
            let cand = (pos - 1) as u32;
            if is_verified_alt(table, cand, canonical_offset) {
                out.push(cand);
            }
            pos -= 1;
            continue;
        }
        if is_ascii_ident_byte(b) {
            let end = pos;
            while pos > 0 && is_ascii_ident_byte(bytes[pos - 1]) {
                pos -= 1;
            }
            let kw = &bytes[pos..end];
            let cand = pos as u32;
            if is_verified_alt(table, cand, canonical_offset) {
                out.push(cand);
            }
            if !matches!(
                kw,
                b"export" | b"default" | b"async" | b"static" | b"get" | b"set"
            ) {
                break;
            }
        } else {
            break;
        }
    }

    // 2. Forward scan over method/arrow tokens (`static`, `async`, `get`, `set`, `*`, key, `(`).
    if base < exec_code.len() && exec_code.is_char_boundary(base) {
        let mut lex = Lexer::new(&exec_code[base..]);
        for _ in 0..5 {
            let Ok(tok) = lex.next_token() else {
                break;
            };
            match tok.kind {
                TokKind::Eof
                | TokKind::LBrace
                | TokKind::RBrace
                | TokKind::Semi
                | TokKind::Arrow
                | TokKind::RParen => break,
                _ => {
                    let cand = canonical_offset.saturating_add(tok.span.start);
                    if cand != canonical_offset && is_verified_alt(table, cand, canonical_offset) {
                        out.push(cand);
                    }
                    if tok.kind == TokKind::LParen {
                        break;
                    }
                }
            }
        }
    }
}

#[inline]
fn is_verified_alt(table: &TsTypeTable, candidate: u32, canonical_offset: u32) -> bool {
    candidate != canonical_offset
        && table
            .find_fn_at_offset(candidate)
            .is_some_and(|h| h.exec_offset == canonical_offset)
}

#[inline]
fn is_ascii_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'$'
}

fn skip_ws_and_block_comments_back(bytes: &[u8], mut pos: usize) -> usize {
    loop {
        while pos > 0 && matches!(bytes[pos - 1], b' ' | b'\t' | b'\n' | b'\r') {
            pos -= 1;
        }
        if pos >= 2 && bytes[pos - 2] == b'*' && bytes[pos - 1] == b'/' {
            let search_floor = pos.saturating_sub(1024);
            let mut found = None;
            let mut i = pos - 2;
            while i >= search_floor + 2 {
                if bytes[i - 2] == b'/' && bytes[i - 1] == b'*' {
                    found = Some(i - 2);
                    break;
                }
                i -= 1;
            }
            if let Some(comment_start) = found {
                pos = comment_start;
                continue;
            }
        }
        break;
    }
    pos
}

#[cfg(test)]
mod tests {
    use super::*;
    use kodra_ts::strip_typescript;

    #[test]
    fn converts_aliases_flattened_fields_and_alt_offsets() {
        let src = r#"
type Cents = number;
type Fee = Cents;
type LoopA = LoopB;
type LoopB = LoopA;

interface Base {
    id: string;
    weight: number;
}

class Entity implements Base {
    id: string = "";
    weight: number = 1;
    label?: string;
}

class SpecialEntity extends Entity {
    score: Fee = 0;

    public compute(amount: Fee, opt?: number, ...tags: string[]): Fee {
        return amount + this.score;
    }
}

function untyped(x) { return x; }
export function exportedAdd(a: Cents, b: number, e: SpecialEntity): Fee { return a + b; }
export async function exportedAsync(flag: boolean): Promise<boolean> { return flag; }
const arrow = async (x: number, bad: LoopA): Promise<void> => {};
"#;
        let out = strip_typescript(src).expect("strip ts");
        let mut interner = Interner::new();
        let hints = convert_ts_type_table_with_code(&out.type_table, &out.code, Some(&mut interner));

        // Sorted strictly ascending by offset
        assert!(hints.functions.windows(2).all(|w| w[0].0 < w[1].0));

        // Class method `compute`: flattened fields from Entity + SpecialEntity
        let compute_off = out.code.find("compute(").unwrap() as u32;
        let ch = hints
            .find_at_offset(compute_off)
            .expect("compute hints at exec_offset");
        assert_eq!(
            ch.param_types,
            vec![TsTypeHint::Number, TsTypeHint::Unknown, TsTypeHint::Array]
        );
        assert_eq!(ch.return_type, TsTypeHint::Number);
        let field_map: Vec<(&str, TsTypeHint)> = ch
            .this_fields
            .iter()
            .map(|f| (interner.resolve(f.name), f.ty))
            .collect();
        assert_eq!(
            field_map,
            vec![
                ("id", TsTypeHint::String),
                ("weight", TsTypeHint::Number),
                ("label", TsTypeHint::Unknown),
                ("score", TsTypeHint::Number),
            ]
        );

        // Adjacent untyped function must NOT match
        let untyped_off = out.code.find("function untyped").unwrap() as u32;
        assert!(hints.find_at_offset(untyped_off).is_none());

        // `export function` matches both `export` and `function` offsets
        let exp_off = out.code.find("export function exportedAdd").unwrap() as u32;
        let fn_off = out.code.find("function exportedAdd").unwrap() as u32;
        let eh = hints.find_at_offset(exp_off).expect("export offset match");
        let fh = hints.find_at_offset(fn_off).expect("function offset match");
        assert_eq!(eh, fh);
        assert_eq!(
            eh.param_types,
            vec![TsTypeHint::Number, TsTypeHint::Number, TsTypeHint::Object]
        );
        assert_eq!(eh.return_type, TsTypeHint::Number);

        // `export async function` matches `export`, `async`, and `function` offsets
        let ea_exp = out.code.find("export async function exportedAsync").unwrap() as u32;
        let ea_async = out.code.find("async function exportedAsync").unwrap() as u32;
        let ea_fn = out.code.find("function exportedAsync").unwrap() as u32;
        assert!(hints.find_at_offset(ea_exp).is_some());
        assert!(hints.find_at_offset(ea_async).is_some());
        assert!(hints.find_at_offset(ea_fn).is_some());
        assert_eq!(
            hints.find_at_offset(ea_fn).unwrap().param_types,
            vec![TsTypeHint::Boolean]
        );

        // Async arrow: matches both `async` and `(` offsets; cyclic alias collapses to Unknown
        let arr_async = out.code.find("async (x").unwrap() as u32;
        let arr_lparen = arr_async + "async ".len() as u32;
        let ah = hints.find_at_offset(arr_async).expect("arrow async offset");
        assert_eq!(hints.find_at_offset(arr_lparen), Some(ah));
        assert_eq!(ah.param_types, vec![TsTypeHint::Number, TsTypeHint::Unknown]);

        // Without-interner converter preserves params & returns without requiring Interner
        let no_int = convert_ts_type_table_without_interner(&out.type_table, &out.code);
        let c_no_int = no_int.find_at_offset(compute_off).unwrap();
        assert_eq!(c_no_int.param_types, ch.param_types);
        assert_eq!(c_no_int.return_type, ch.return_type);
        assert!(c_no_int.this_fields.is_empty());
        assert!(no_int.find_at_offset(exp_off).is_some());
    }

    #[test]
    fn converts_benchmark_20_typescript_service() {
        let src = include_str!("../../../benchmarks/20_typescript_real_service.ts");
        let out = strip_typescript(src).expect("strip benchmark 20");
        assert_eq!(out.type_table.functions.len(), 5);

        let mut interner = Interner::new();
        let hints = convert_ts_type_table(&out.type_table, &mut interner);
        assert_eq!(hints.functions.len(), 5);

        let compute_fee_off = out.code.find("computeFee(").unwrap() as u32;
        let cf = hints
            .find_at_offset(compute_fee_off)
            .expect("computeFee hint");
        assert_eq!(cf.param_types, vec![TsTypeHint::Number, TsTypeHint::Number]);
        assert_eq!(cf.return_type, TsTypeHint::Number);
        assert_eq!(cf.this_fields.len(), 1);
        assert_eq!(interner.resolve(cf.this_fields[0].name), "tenants");
    }

    #[test]
    fn loader_attaches_program_type_hints_for_ts_modules_only() {
        let ts_loaded = crate::loader::build_loaded_module(
            "math.ts",
            "export function add(a: number, b: number): number { return a + b; }\n".to_owned(),
            false,
        )
        .expect("load ts module");
        let hints = ts_loaded
            .type_hints
            .as_ref()
            .expect("expected ProgramTypeHints attached on .ts LoadedModule");
        let exp_off = ts_loaded
            .executable_str()
            .find("export function add")
            .unwrap() as u32;
        let fn_off = ts_loaded.executable_str().find("function add").unwrap() as u32;
        assert_eq!(
            hints.find_at_offset(exp_off).map(|h| (&h.param_types[..], h.return_type)),
            Some((
                &[TsTypeHint::Number, TsTypeHint::Number][..],
                TsTypeHint::Number
            ))
        );
        assert_eq!(hints.find_at_offset(fn_off), hints.find_at_offset(exp_off));

        let js_loaded = crate::loader::build_loaded_module(
            "plain.js",
            "export function add(a, b) { return a + b; }\n".to_owned(),
            false,
        )
        .expect("load js module");
        assert!(js_loaded.type_hints.is_none());
    }
}

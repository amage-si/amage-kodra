//! Pure-Rust ECMA-402 `Intl` implementation (`DateTimeFormat`, `NumberFormat`,
//! `Collator`, `PluralRules`, `RelativeTimeFormat`, `ListFormat`, `Locale`).
//!
//! Shared-contract stub for v0.5 parallel development — owned by the `intl` worker.

use crate::{Value, Vm};

/// Install the global `Intl` namespace and all ECMA-402 constructors on `vm`.
pub fn install_intl(_vm: &mut Vm) {}

/// Format a JS `Number` for `Number.prototype.toLocaleString(locales, options)`.
/// Returns `Ok(None)` when `Intl.NumberFormat` is not installed yet.
pub fn format_number_locale(
    _vm: &mut Vm,
    _value: f64,
    _args: &[Value],
) -> Result<Option<String>, Value> {
    Ok(None)
}

/// Format a JS `Date` epoch millisecond for `toLocaleString` (`"all"`),
/// `toLocaleDateString` (`"date"`), or `toLocaleTimeString` (`"time"`).
/// Returns `Ok(None)` when `Intl.DateTimeFormat` is not installed yet.
pub fn format_date_locale(
    _vm: &mut Vm,
    _ms: f64,
    _kind: &str,
    _args: &[Value],
) -> Result<Option<String>, Value> {
    Ok(None)
}

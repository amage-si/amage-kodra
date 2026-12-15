//! WHATWG / W3C Web Platform Core APIs:
//! `URL`, `URLSearchParams`, `DOMException`, `atob`/`btoa`, `structuredClone`,
//! and `crypto` (`getRandomValues`, `randomUUID`, `SubtleCrypto`).

use crate::value::Value;
use crate::vm::Vm;

/// Per-VM state for Web Platform Core APIs (populated lazily to keep cold startup ~2 ms).
#[derive(Default)]
pub struct WebApisState {
    pub url_proto: u32,
    pub url_search_params_proto: u32,
    pub dom_exception_proto: u32,
    pub crypto_obj: u32,
    pub subtle_crypto_obj: u32,
    pub crypto_key_proto: u32,
}

pub(crate) fn install_web_apis(_vm: &mut Vm) {
    // Populated by Wave 4 Web Core agent (`feat/wave4-web-core`).
}

pub(crate) fn trace_web_apis_roots(state: &WebApisState, mark_obj: &mut dyn FnMut(u32)) {
    for oid in [
        state.url_proto,
        state.url_search_params_proto,
        state.dom_exception_proto,
        state.crypto_obj,
        state.subtle_crypto_obj,
        state.crypto_key_proto,
    ] {
        if oid != 0 && oid != crate::shape::INVALID_OBJ {
            mark_obj(oid);
        }
    }
}

pub(crate) fn trace_web_apis_values(_state: &WebApisState, _mark_val: &mut dyn FnMut(Value)) {}

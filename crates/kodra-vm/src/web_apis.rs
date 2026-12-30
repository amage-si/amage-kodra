//! WHATWG / W3C Web Platform Core APIs:
//! `URL`, `URLSearchParams`, `DOMException`, `atob`/`btoa`, `structuredClone`,
//! and `crypto` (`getRandomValues`, `randomUUID`, `SubtleCrypto`, `CryptoKey`).
//!
//! Designed for ~2 ms cold startup: `install_web_apis` allocates < 30 objects at VM boot
//! and materializes all heavy prototypes & `crypto.subtle` lazily on first access.

mod clone_base64;
mod crypto_api;
mod crypto_asym;
mod crypto_primitives;
mod dom_exception;
pub(crate) mod events;
pub(crate) mod form_data;
mod url;

#[allow(unused_imports)]
pub(crate) use dom_exception::{
    alloc_dom_exception_with_frames, is_dom_exception, throw_dom_exception,
};
#[allow(unused_imports)]
pub(crate) use url::{
    is_url_obj, is_url_search_params_obj, url_href_string, url_search_params_to_string,
};

use crate::builtins::{alloc_builtin_fn, set_prop_attrs};
use crate::heap::{ArrayBufferData, NativeFnPtr, ObjKind};
use crate::shape::INVALID_OBJ;
use crate::typed_array::{resolve_data_view_raw, resolve_typed_array_raw};
use crate::value::Value;
use crate::vm::Vm;
use kodra_ast::atoms;

/// Per-VM state for Web Platform Core APIs (populated lazily to keep cold startup ~2 ms).
#[derive(Default, Clone)]
pub struct WebApisState {
    pub url_proto: u32,
    pub url_search_params_proto: u32,
    pub dom_exception_proto: u32,
    pub crypto_obj: u32,
    pub subtle_crypto_obj: u32,
    pub crypto_key_proto: u32,

    // Constructors & auxiliary prototypes rooted across GC
    pub(crate) url_ctor: u32,
    pub(crate) url_search_params_ctor: u32,
    pub(crate) url_search_params_iter_proto: u32,
    pub(crate) dom_exception_ctor: u32,
    pub(crate) crypto_ctor: u32,
    pub(crate) crypto_proto: u32,
    pub(crate) subtle_crypto_ctor: u32,
    pub(crate) subtle_crypto_proto: u32,
    pub(crate) crypto_key_ctor: u32,
    pub(crate) event_ctor: u32,
    pub(crate) event_proto: u32,
    pub(crate) custom_event_ctor: u32,
    pub(crate) custom_event_proto: u32,
    pub(crate) event_target_ctor: u32,
    pub(crate) event_target_proto: u32,
    pub(crate) form_data_ctor: u32,
    pub(crate) form_data_proto: u32,
    pub(crate) form_data_iter_proto: u32,

    // Opaque cryptographic key material kept outside the JS heap (respects `extractable == false`)
    pub(crate) crypto_keys: Vec<crypto_api::CryptoKeyData>,
    // DOM Event / EventTarget & FormData backing stores (empty at VM startup!)
    pub(crate) events: Vec<events::EventData>,
    pub(crate) event_targets: Vec<events::EventTargetData>,
    pub(crate) form_datas: Vec<form_data::FormDataStore>,
    pub(crate) form_data_iters: Vec<form_data::FormDataIter>,
}

impl WebApisState {
    #[inline]
    pub fn event_count(&self) -> usize {
        self.events.len()
    }

    #[inline]
    pub fn form_data_count(&self) -> usize {
        self.form_datas.len()
    }
}

pub(crate) fn install_web_apis(vm: &mut Vm) {
    // 1. Replace `atob`, `btoa`, and `structuredClone` in-place (ZERO new objects at startup!)
    clone_base64::install_clone_and_base64(vm);

    // 2. Install `DOMException` constructor + legacy constants (prototype materialized lazily)
    dom_exception::install_dom_exception(vm);

    // 3. Install `URL` & `URLSearchParams` constructors (prototypes materialized lazily)
    url::install_url_apis(vm);

    // 4. Install `crypto` & `CryptoKey` (`crypto.subtle` & `CryptoKey.prototype` materialized lazily)
    crypto_api::install_crypto_apis(vm);

    // 5. Install `Event`, `CustomEvent`, `EventTarget` & `FormData` (prototypes materialized lazily)
    events::install_event_apis(vm);
    form_data::install_form_data(vm);
}

pub(crate) fn trace_web_apis_roots(state: &WebApisState, mark_obj: &mut dyn FnMut(u32)) {
    for oid in [
        state.url_proto,
        state.url_search_params_proto,
        state.dom_exception_proto,
        state.crypto_obj,
        state.subtle_crypto_obj,
        state.crypto_key_proto,
        state.url_ctor,
        state.url_search_params_ctor,
        state.url_search_params_iter_proto,
        state.dom_exception_ctor,
        state.crypto_ctor,
        state.crypto_proto,
        state.subtle_crypto_ctor,
        state.subtle_crypto_proto,
        state.crypto_key_ctor,
        state.event_ctor,
        state.event_proto,
        state.custom_event_ctor,
        state.custom_event_proto,
        state.event_target_ctor,
        state.event_target_proto,
        state.form_data_ctor,
        state.form_data_proto,
        state.form_data_iter_proto,
    ] {
        if oid != 0 && oid != INVALID_OBJ {
            mark_obj(oid);
        }
    }
}

pub(crate) fn trace_web_apis_values(state: &WebApisState, mark_val: &mut dyn FnMut(Value)) {
    for ev in &state.events {
        mark_val(ev.target);
        mark_val(ev.current_target);
        mark_val(ev.detail);
    }
    for et in &state.event_targets {
        for l in &et.listeners {
            if !l.removed {
                mark_val(l.callback);
            }
        }
    }
    for fd in &state.form_datas {
        for (_, v) in &fd.entries {
            if let form_data::FormDataValue::File(fv) = v {
                mark_val(*fv);
            }
        }
    }
}

// ============================================================================
// Shared internal VM helpers for `web_apis` submodules
// ============================================================================

#[inline]
pub(crate) fn is_valid_oid(oid: u32) -> bool {
    oid != 0 && oid != INVALID_OBJ
}

/// Register a global constructor function (`writable: true, enumerable: false, configurable: true`).
pub(crate) fn register_global_ctor(vm: &mut Vm, name: &str, ctor_oid: u32) {
    let atom = vm.interner.intern(name);
    let val = Value::from_obj_id(ctor_oid);
    vm.set_global(atom, val);
    vm.heap.set_own_prop(vm.global_obj, atom, val);
    set_prop_attrs(vm, vm.global_obj, atom, true, false, true);
}

/// Replace an existing global `NativeFn` pointer in place (0 heap allocations), or create it if absent.
pub(crate) fn replace_global_native_fn(vm: &mut Vm, name: &str, arity: i32, func: NativeFnPtr) {
    let atom = vm.interner.intern(name);
    if let Some(oid) = vm.get_global(atom).and_then(Value::as_obj_id) {
        let obj = vm.heap.objects[oid as usize];
        if obj.kind == ObjKind::NativeFn {
            vm.heap.native_fns[obj.extra as usize].func = func;
            return;
        }
    }
    let fn_oid = alloc_builtin_fn(vm, atom, arity, func);
    let val = Value::from_obj_id(fn_oid);
    vm.set_global(atom, val);
    vm.heap.set_own_prop(vm.global_obj, atom, val);
    set_prop_attrs(vm, vm.global_obj, atom, true, false, true);
}

/// Materialize a lazy `.prototype` property onto `ctor_oid` as a permanent non-writable,
/// non-enumerable, non-configurable own data property and bind `proto_oid.constructor = ctor_oid`.
pub(crate) fn finalize_lazy_prototype(vm: &mut Vm, ctor_oid: u32, proto_oid: u32) {
    vm.heap.mark_as_proto(proto_oid);
    if is_valid_oid(ctor_oid) {
        if vm.heap.remove_accessor(ctor_oid, atoms::PROTOTYPE).is_some() {
            vm.heap.maybe_clear_obj_accessor(ctor_oid);
        }
        vm.heap
            .set_own_prop(ctor_oid, atoms::PROTOTYPE, Value::from_obj_id(proto_oid));
        set_prop_attrs(vm, ctor_oid, atoms::PROTOTYPE, false, false, false);
        vm.heap
            .set_own_prop(proto_oid, atoms::CONSTRUCTOR, Value::from_obj_id(ctor_oid));
        set_prop_attrs(vm, proto_oid, atoms::CONSTRUCTOR, true, false, true);
    }
    vm.note_proto_mutation(proto_oid);
}

/// Read property `key` from `obj_val` (handling Proxy, accessors, and prototype chain).
#[inline]
pub(crate) fn get_prop_str(vm: &mut Vm, obj_val: Value, key: &str) -> Result<Value, Value> {
    let sid = vm.heap.alloc_str(key);
    vm.get_elem(obj_val, Value::from_str_id(sid))
}

/// Extract a copy of bytes from any WebIDL `BufferSource` (`ArrayBuffer`, `SharedArrayBuffer`,
/// `TypedArray`, or `DataView`), rejecting detached buffers and non-BufferSource values with `TypeError`.
pub(crate) fn read_buffer_source(vm: &mut Vm, val: Value) -> Result<Vec<u8>, Value> {
    let Some(oid) = val.as_obj_id() else {
        return Err(vm.throw_type_error(
            "Expected an ArrayBuffer, TypedArray, or DataView (BufferSource)",
        ));
    };
    let obj = vm.heap.objects[oid as usize];
    match obj.kind {
        ObjKind::ArrayBuffer => {
            let buf = &vm.heap.array_buffers[obj.extra as usize];
            if buf.detached {
                return Err(vm.throw_type_error("Cannot read from a detached ArrayBuffer"));
            }
            Ok(buf.data.clone())
        }
        ObjKind::TypedArray => {
            let Some((ptr, elem_len, kind)) = resolve_typed_array_raw(vm, oid) else {
                return Err(vm.throw_type_error("TypedArray buffer is detached or out of bounds"));
            };
            let byte_len = elem_len * kind.element_size();
            let slice = unsafe { std::slice::from_raw_parts(ptr, byte_len) };
            Ok(slice.to_vec())
        }
        ObjKind::DataView => {
            let Some((ptr, byte_len)) = resolve_data_view_raw(vm, oid) else {
                return Err(vm.throw_type_error("DataView buffer is detached or out of bounds"));
            };
            let slice = unsafe { std::slice::from_raw_parts(ptr, byte_len) };
            Ok(slice.to_vec())
        }
        _ => Err(vm.throw_type_error(
            "Expected an ArrayBuffer, TypedArray, or DataView (BufferSource)",
        )),
    }
}

/// Allocate a fresh JS `ArrayBuffer` owning `bytes` (charging sandbox heap limits when enabled).
pub(crate) fn alloc_array_buffer_from_vec(vm: &mut Vm, bytes: Vec<u8>) -> Result<Value, Value> {
    let len = bytes.len();
    if vm.heap.would_exceed_memory_limit(len) {
        return Err(vm.throw_range_error("ArrayBuffer allocation exceeds sandbox memory limit"));
    }
    let oid = vm.heap.alloc_array_buffer(ArrayBufferData {
        data: bytes,
        max_byte_length: None,
        detached: false,
        shared: false,
        immutable: false,
    });
    Ok(Value::from_obj_id(oid))
}

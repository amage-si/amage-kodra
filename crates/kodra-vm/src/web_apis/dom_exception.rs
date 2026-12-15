//! WHATWG WebIDL `DOMException` implementation.

use crate::builtins::{
    alloc_builtin_fn, def_accessor_atom, set_prop_attrs, sym_key_atom, to_string_checked,
    SYM_TO_STRING_TAG,
};
use crate::heap::{ErrorData, ObjKind, RawStackFrame, NO_EXTRA};
use crate::value::Value;
use crate::vm::Vm;
use crate::web_apis::{finalize_lazy_prototype, is_valid_oid, register_global_ctor};
use kodra_ast::atoms;

const PROP_DE_BRAND: &str = "\x01de:brand";

/// WHATWG WebIDL §2.8.1 legacy `DOMException` numeric error codes.
pub(crate) const DOM_EXCEPTION_CONSTANTS: &[(&str, i32)] = &[
    ("INDEX_SIZE_ERR", 1),
    ("DOMSTRING_SIZE_ERR", 2),
    ("HIERARCHY_REQUEST_ERR", 3),
    ("WRONG_DOCUMENT_ERR", 4),
    ("INVALID_CHARACTER_ERR", 5),
    ("NO_DATA_ALLOWED_ERR", 6),
    ("NO_MODIFICATION_ALLOWED_ERR", 7),
    ("NOT_FOUND_ERR", 8),
    ("NOT_SUPPORTED_ERR", 9),
    ("INUSE_ATTRIBUTE_ERR", 10),
    ("INVALID_STATE_ERR", 11),
    ("SYNTAX_ERR", 12),
    ("INVALID_MODIFICATION_ERR", 13),
    ("NAMESPACE_ERR", 14),
    ("INVALID_ACCESS_ERR", 15),
    ("VALIDATION_ERR", 16),
    ("TYPE_MISMATCH_ERR", 17),
    ("SECURITY_ERR", 18),
    ("NETWORK_ERR", 19),
    ("ABORT_ERR", 20),
    ("URL_MISMATCH_ERR", 21),
    ("QUOTA_EXCEEDED_ERR", 22),
    ("TIMEOUT_ERR", 23),
    ("INVALID_NODE_TYPE_ERR", 24),
    ("DATA_CLONE_ERR", 25),
];

/// Map a standard WebIDL `DOMException` name to its legacy numeric `.code` (0 for modern names).
#[inline]
pub(crate) fn dom_exception_code(name: &str) -> i32 {
    match name {
        "IndexSizeError" => 1,
        "DOMStringSizeError" => 2,
        "HierarchyRequestError" => 3,
        "WrongDocumentError" => 4,
        "InvalidCharacterError" => 5,
        "NoDataAllowedError" => 6,
        "NoModificationAllowedError" => 7,
        "NotFoundError" => 8,
        "NotSupportedError" => 9,
        "InUseAttributeError" => 10,
        "InvalidStateError" => 11,
        "SyntaxError" => 12,
        "InvalidModificationError" => 13,
        "NamespaceError" => 14,
        "InvalidAccessError" => 15,
        "ValidationError" => 16,
        "TypeMismatchError" => 17,
        "SecurityError" => 18,
        "NetworkError" => 19,
        "AbortError" => 20,
        "URLMismatchError" => 21,
        "QuotaExceededError" => 22,
        "TimeoutError" => 23,
        "InvalidNodeTypeError" => 24,
        "DataCloneError" => 25,
        _ => 0,
    }
}

/// Install the `DOMException` global constructor (allocates only 4 objects at VM startup;
/// `DOMException.prototype` is materialized lazily on first access or construction).
pub(crate) fn install_dom_exception(vm: &mut Vm) {
    let name_atom = vm.interner.intern("DOMException");
    let ctor = alloc_builtin_fn(vm, name_atom, 0, dom_exception_ctor);
    vm.web_apis_state.dom_exception_ctor = ctor;

    // Attach static numeric constants directly on constructor (0 heap objects: immediate i32s!)
    for &(const_name, code) in DOM_EXCEPTION_CONSTANTS {
        let atom = vm.interner.intern(const_name);
        vm.heap.set_own_prop(ctor, atom, Value::from_int(code));
        set_prop_attrs(vm, ctor, atom, false, true, false);
    }

    def_accessor_atom(
        vm,
        ctor,
        atoms::PROTOTYPE,
        "prototype",
        Some(dom_exception_proto_getter),
        None,
    );

    register_global_ctor(vm, "DOMException", ctor);
}

fn dom_exception_proto_getter(vm: &mut Vm, _this: Value, _args: &[Value]) -> Result<Value, Value> {
    let proto = ensure_dom_exception_proto(vm);
    Ok(Value::from_obj_id(proto))
}

pub(crate) fn ensure_dom_exception_proto(vm: &mut Vm) -> u32 {
    if is_valid_oid(vm.web_apis_state.dom_exception_proto) {
        return vm.web_apis_state.dom_exception_proto;
    }
    let err_proto = vm.heap.error_proto;
    let shape = vm.heap.shapes.root_for_proto(err_proto);
    let proto = vm.heap.alloc_obj(shape, ObjKind::Plain, NO_EXTRA);
    vm.web_apis_state.dom_exception_proto = proto;

    let k_to_string_tag = sym_key_atom(vm, SYM_TO_STRING_TAG);
    let tag_val = Value::from_str_id(vm.heap.alloc_str("DOMException"));
    vm.heap.set_own_prop(proto, k_to_string_tag, tag_val);
    set_prop_attrs(vm, proto, k_to_string_tag, false, false, true);

    for &(const_name, code) in DOM_EXCEPTION_CONSTANTS {
        let atom = vm.interner.intern(const_name);
        vm.heap.set_own_prop(proto, atom, Value::from_int(code));
        set_prop_attrs(vm, proto, atom, false, true, false);
    }

    let ctor = vm.web_apis_state.dom_exception_ctor;
    finalize_lazy_prototype(vm, ctor, proto);
    proto
}

pub(crate) fn is_dom_exception(vm: &Vm, oid: u32) -> bool {
    if vm.heap.objects[oid as usize].kind != ObjKind::Error {
        return false;
    }
    if let Some(atom) = vm.interner.lookup(PROP_DE_BRAND) {
        if vm.heap.get_own_prop(oid, atom) == Some(Value::TRUE) {
            return true;
        }
    }
    false
}

/// Allocate a `DOMException` instance inheriting from `DOMException.prototype -> Error.prototype`,
/// capturing the active VM stack frames. Ready for `Err(...)` or rejected `Promise`.
pub(crate) fn throw_dom_exception(vm: &mut Vm, name: &str, msg: &str) -> Value {
    let (frames, frames_truncated, omitted_frames) = vm.capture_raw_stack();
    alloc_dom_exception_with_frames(vm, name, msg, frames, frames_truncated, omitted_frames)
}

pub(crate) fn alloc_dom_exception_with_frames(
    vm: &mut Vm,
    name: &str,
    msg: &str,
    frames: Vec<RawStackFrame>,
    frames_truncated: bool,
    omitted_frames: u32,
) -> Value {
    let proto = ensure_dom_exception_proto(vm);
    let shape = vm.heap.shapes.root_for_proto(proto);
    let code = dom_exception_code(name);
    let data = ErrorData {
        name: name.into(),
        message: msg.into(),
        frames,
        frames_truncated,
        omitted_frames,
        code: None,
        hint: None,
        suggestion_replacement: None,
        explicit_span: None,
    };
    let eid = if let Some(id) = vm.heap.free_errors.pop() {
        vm.heap.errors[id as usize] = data;
        id
    } else {
        let id = vm.heap.errors.len() as u32;
        vm.heap.errors.push(data);
        id
    };
    let oid = vm.heap.alloc_obj(shape, ObjKind::Error, eid);

    let name_val = Value::from_str_id(vm.heap.alloc_str(name));
    let msg_val = Value::from_str_id(vm.heap.alloc_str(msg));
    let k_code = vm.interner.intern("code");
    let k_brand = vm.interner.intern(PROP_DE_BRAND);

    vm.heap.set_own_prop(oid, atoms::NAME, name_val);
    set_prop_attrs(vm, oid, atoms::NAME, true, false, true);
    vm.heap.set_own_prop(oid, atoms::MESSAGE, msg_val);
    set_prop_attrs(vm, oid, atoms::MESSAGE, true, false, true);
    vm.heap.set_own_prop(oid, k_code, Value::from_int(code));
    set_prop_attrs(vm, oid, k_code, false, false, true);
    vm.heap.set_own_prop(oid, k_brand, Value::TRUE);

    Value::from_obj_id(oid)
}

fn dom_exception_ctor(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let msg = match args.first().copied() {
        Some(v) if !v.is_undefined() => to_string_checked(vm, v)?,
        _ => String::new(),
    };
    let name = match args.get(1).copied() {
        Some(v) if !v.is_undefined() => to_string_checked(vm, v)?,
        _ => "Error".to_owned(),
    };
    Ok(throw_dom_exception(vm, &name, &msg))
}

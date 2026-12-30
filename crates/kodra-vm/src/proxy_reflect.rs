//! ES2025/2026 `Proxy`, `Reflect`, `WeakMap`, `WeakSet`, and `WeakRef` runtime & builtins.

use std::cell::RefCell;
use std::sync::OnceLock;

use crate::builtins::{
    alloc_builtin_fn, def_fn_len, def_fn_meta, def_fn_named_len, define_property_inner,
    get_own_property_descriptor_atom, get_prop_attrs, is_callable, set_prop_attrs, sym_key_atom,
    throw_error_kind, to_integer_or_infinity, to_number_checked, to_primitive, to_string_checked,
    SYM_ITERATOR, SYM_TO_STRING_TAG,
};
use crate::heap::{
    BoundFnData, NativeFnPtr, ObjKind, TypedArrayKind, FLAG_ARGUMENTS, FLAG_FROZEN,
    FLAG_HAS_OWN_META, FLAG_IS_PROTO, FLAG_NON_EXTENSIBLE, FLAG_SEALED, INLINE_SLOTS, NO_EXTRA,
};
use crate::shape::{ShapeId, INVALID_OBJ};
use crate::value::Value;
use crate::vm::{Vm, FRAME_CONSTRUCT, FRAME_NATIVE};
use kodra_ast::{atoms, Atom};
use rustc_hash::{FxHashMap, FxHashSet};

// Capability bits cached in `JsObject.inline_slots[0]` of every Proxy object created via
// `ProxyCreate` so `typeof revokedFnProxy === "function"` and `IsConstructor(proxy)` remain
// accurate even after `revoke()` clears `target`/`handler` to `INVALID_OBJ` for GC reclamation.
const PROXY_CAP_CALLABLE: i32 = 1 << 0;
const PROXY_CAP_CONSTRUCT: i32 = 1 << 1;

const MAX_PROXY_DEPTH: u16 = 256;
const MAX_ARRAY_LIKE_LEN: u64 = 10_000_000;

#[cold]
#[inline(never)]
fn throw_proxy_depth_err(vm: &mut Vm) -> Value {
    throw_error_kind(vm, "RangeError", "Maximum call stack size exceeded")
}

#[cold]
#[inline(never)]
fn throw_proxy_revoked_err(vm: &mut Vm, trap_name: &str) -> Value {
    let err = throw_error_kind(
        vm,
        "TypeError",
        format!("Cannot perform '{trap_name}' on a proxy that has been revoked"),
    );
    // ECMA-262: use the active function's realm `%TypeError.prototype%` when invoked from a
    // cross-realm closure (e.g. `Proxy/revocable/tco-fn-realm.js`).
    if let Some(err_oid) = err.as_obj_id() {
        let caller_closure = vm
            .active_frames
            .iter()
            .rev()
            .find(|f| (f.flags & FRAME_NATIVE) == 0 && f.closure_obj != INVALID_OBJ)
            .map(|f| f.closure_obj);
        if let Some(closure_oid) = caller_closure {
            if let Ok(Some(realm_global)) =
                get_function_realm_global(vm, Value::from_obj_id(closure_oid))
            {
                if realm_global != vm.global_obj {
                    let a_te = vm.interner.intern("TypeError");
                    if let Some(te_ctor) = vm
                        .heap
                        .get_own_prop(realm_global, a_te)
                        .and_then(Value::as_obj_id)
                    {
                        if let Some(te_proto) = vm
                            .heap
                            .get_own_prop(te_ctor, atoms::PROTOTYPE)
                            .and_then(Value::as_obj_id)
                        {
                            vm.heap.set_proto(err_oid, te_proto);
                        }
                    }
                }
            }
        }
    }
    err
}

#[cold]
#[inline(never)]
fn throw_proxy_trap_not_fn(vm: &mut Vm, trap_name: &str) -> Value {
    throw_error_kind(
        vm,
        "TypeError",
        format!("'{trap_name}' on proxy: trap is not a function"),
    )
}

#[cold]
#[inline(never)]
fn throw_reflect_non_obj(vm: &mut Vm, method: &str) -> Value {
    throw_error_kind(vm, "TypeError", format!("Reflect.{method} called on non-object"))
}

#[cold]
#[inline(never)]
fn throw_weak_map_incompat(vm: &mut Vm, method: &str) -> Value {
    throw_error_kind(
        vm,
        "TypeError",
        format!("Method WeakMap.prototype.{method} called on incompatible receiver"),
    )
}

#[cold]
#[inline(never)]
fn throw_weak_key_invalid(vm: &mut Vm) -> Value {
    throw_error_kind(vm, "TypeError", "Invalid value used as weak map key")
}

#[inline(always)]
fn enter_proxy_depth(vm: &mut Vm) -> Result<(), Value> {
    if vm.proxy_depth >= MAX_PROXY_DEPTH {
        return Err(throw_proxy_depth_err(vm));
    }
    vm.proxy_depth += 1;
    Ok(())
}

#[inline(always)]
fn leave_proxy_depth(vm: &mut Vm) {
    vm.proxy_depth -= 1;
}

// ============================================================================
// Common ECMA-262 Abstract Operations
// ============================================================================

/// ECMA-262 §7.2.10 `SameValue(x, y)`.
#[inline]
fn same_value(vm: &Vm, a: Value, b: Value) -> bool {
    if a.is_number() && b.is_number() {
        let fa = a.as_number().unwrap();
        let fb = b.as_number().unwrap();
        if fa.is_nan() && fb.is_nan() {
            return true;
        }
        if fa == 0.0 && fb == 0.0 {
            return fa.is_sign_positive() == fb.is_sign_positive();
        }
        return fa == fb;
    }
    vm.strict_eq(a, b)
}

/// ECMA-262 §7.1.19 `ToPropertyKey(argument)`: always returns a `String` or `Symbol` `Value`.
#[inline(always)]
fn to_property_key(vm: &mut Vm, key: Value) -> Result<Value, Value> {
    if key.is_str() || key.is_sym() {
        return Ok(key);
    }
    to_property_key_slow(vm, key)
}

#[cold]
fn to_property_key_slow(vm: &mut Vm, key: Value) -> Result<Value, Value> {
    let prim = to_primitive(vm, key, false)?;
    if prim.is_sym() {
        return Ok(prim);
    }
    let s = to_string_checked(vm, prim)?;
    Ok(Value::from_str_id(vm.heap.alloc_string(s)))
}

/// Convert an already-normalized property key (`String` or `Symbol` `Value`) to an `Atom`.
#[inline(always)]
fn prop_key_val_to_atom(vm: &mut Vm, key: Value) -> Atom {
    if let Some(sid) = key.as_str_id() {
        return vm.str_id_to_atom(sid);
    }
    if let Some(sym_id) = key.as_sym_id() {
        return sym_key_atom(vm, sym_id);
    }
    let s = vm.val_to_rust_string(key);
    vm.interner.intern(&s)
}

#[inline]
fn parse_canonical_array_index(s: &str) -> Option<u32> {
    let b = s.as_bytes();
    if b.is_empty() || b.len() > 10 {
        return None;
    }
    if b.len() > 1 && b[0] == b'0' {
        return None;
    }
    let mut val = 0u64;
    for &c in b {
        if !c.is_ascii_digit() {
            return None;
        }
        val = val * 10 + (c - b'0') as u64;
    }
    if val < (u32::MAX as u64) {
        Some(val as u32)
    } else {
        None
    }
}

#[inline]
fn parse_sym_key(s: &str) -> Option<u32> {
    s.strip_prefix("\x01sym:").and_then(|n| n.parse::<u32>().ok())
}

#[inline]
fn is_internal_key(s: &str) -> bool {
    s.starts_with('\x01')
}

/// ECMA-262 §7.1.22 `ToLength(argument)` -> `0 ..= 2^53 - 1`.
fn to_length_checked(vm: &mut Vm, val: Value) -> Result<u64, Value> {
    if let Some(i) = val.as_int() {
        return Ok(if i <= 0 { 0 } else { i as u64 });
    }
    let n = to_integer_or_infinity(vm, val)?;
    if n <= 0.0 {
        Ok(0)
    } else if n >= 9_007_199_254_740_991.0 {
        Ok(9_007_199_254_740_991)
    } else {
        Ok(n as u64)
    }
}

/// ECMA-262 §7.2.4 `IsConstructor(argument)`.
pub(crate) fn is_constructor(vm: &Vm, v: Value) -> bool {
    is_constructor_depth(vm, v, 0)
}

fn is_constructor_depth(vm: &Vm, v: Value, depth: usize) -> bool {
    if depth > 64 {
        return false;
    }
    let Some(oid) = v.as_obj_id() else {
        return false;
    };
    let obj = vm.heap.objects[oid as usize];
    match obj.kind {
        ObjKind::Closure => {
            if let Some(a) = vm.interner.lookup(PROP_REALM_NON_CTOR) {
                if vm.heap.get_own_prop(oid, a) == Some(Value::TRUE) {
                    return false;
                }
            }
            let cid = obj.extra as usize;
            let cidx = vm.heap.closures[cid].chunk_idx as usize;
            let ch = &vm.program.chunks[cidx];
            !ch.is_generator && !ch.is_arrow && !ch.is_async && !ch.is_method
        }
        ObjKind::BoundFn => {
            let target = vm.heap.bound_fns[obj.extra as usize].target;
            target != INVALID_OBJ && is_constructor_depth(vm, Value::from_obj_id(target), depth + 1)
        }
        ObjKind::Proxy => proxy_is_constructor(vm, oid),
        ObjKind::NativeFn => {
            if oid == vm.heap.function_proto {
                return false;
            }
            if let Some(a) = vm.interner.lookup(PROP_REALM_NON_CTOR) {
                if vm.heap.get_own_prop(oid, a) == Some(Value::TRUE) {
                    return false;
                }
            }
            let nf = vm.heap.native_fns[obj.extra as usize];
            if std::ptr::fn_addr_eq(nf.func, proxy_ctor_fn as crate::heap::NativeFnPtr) {
                return true;
            }
            (vm.heap.get_own_prop(oid, atoms::PROTOTYPE).is_some()
                && matches!(
                    get_prop_attrs(vm, oid, atoms::PROTOTYPE),
                    Some((false, false, false))
                ))
                || vm.heap.accessors.contains_key(&(oid, atoms::PROTOTYPE))
        }
        _ => false,
    }
}

fn proxy_is_constructor(vm: &Vm, proxy_oid: u32) -> bool {
    let obj = &vm.heap.objects[proxy_oid as usize];
    if let Some(caps) = obj.inline_slots[0].as_int() {
        return (caps & PROXY_CAP_CONSTRUCT) != 0;
    }
    let extra = obj.extra as usize;
    let p = &vm.heap.proxies[extra];
    if p.revoked || p.target == INVALID_OBJ {
        return false;
    }
    is_constructor_depth(vm, Value::from_obj_id(p.target), 0)
}

// ============================================================================
// Property Descriptor Helpers (ECMA-262 §6.2.6 & §10.1.6.3)
// ============================================================================

#[derive(Clone, Copy, Debug, Default)]
struct PropDesc {
    value: Option<Value>,
    writable: Option<bool>,
    get: Option<Value>,
    set: Option<Value>,
    enumerable: Option<bool>,
    configurable: Option<bool>,
}

impl PropDesc {
    #[inline]
    fn is_accessor(&self) -> bool {
        self.get.is_some() || self.set.is_some()
    }

    #[inline]
    fn is_data(&self) -> bool {
        self.value.is_some() || self.writable.is_some()
    }

    #[inline]
    fn is_generic(&self) -> bool {
        !self.is_accessor() && !self.is_data()
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.value.is_none()
            && self.writable.is_none()
            && self.get.is_none()
            && self.set.is_none()
            && self.enumerable.is_none()
            && self.configurable.is_none()
    }
}

/// ECMA-262 §6.2.6.5 `ToPropertyDescriptor(Obj)` (Proxy-aware via `obj_has_prop` / `obj_get`).
fn to_property_descriptor(vm: &mut Vm, desc_val: Value) -> Result<PropDesc, Value> {
    let Some(doid) = desc_val.as_obj_id() else {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Property description must be an object",
        ));
    };
    let root_mark = vm.temp_roots.len();
    vm.temp_roots.push(desc_val);
    let res = to_property_descriptor_inner(vm, doid, desc_val);
    vm.temp_roots.truncate(root_mark);
    res
}

fn to_property_descriptor_inner(
    vm: &mut Vm,
    doid: u32,
    desc_val: Value,
) -> Result<PropDesc, Value> {
    let k_enum = Value::from_str_id(vm.heap.alloc_str("enumerable"));
    let k_conf = Value::from_str_id(vm.heap.alloc_str("configurable"));
    let k_val = Value::from_str_id(vm.heap.alloc_str("value"));
    let k_writ = Value::from_str_id(vm.heap.alloc_str("writable"));
    let k_get = Value::from_str_id(vm.heap.alloc_str("get"));
    let k_set = Value::from_str_id(vm.heap.alloc_str("set"));

    let enumerable = if obj_has_prop(vm, doid, k_enum)? {
        let v = obj_get(vm, doid, k_enum, desc_val)?;
        Some(vm.is_truthy(v))
    } else {
        None
    };
    let configurable = if obj_has_prop(vm, doid, k_conf)? {
        let v = obj_get(vm, doid, k_conf, desc_val)?;
        Some(vm.is_truthy(v))
    } else {
        None
    };
    let value = if obj_has_prop(vm, doid, k_val)? {
        let v = obj_get(vm, doid, k_val, desc_val)?;
        vm.temp_roots.push(v);
        Some(v)
    } else {
        None
    };
    let writable = if obj_has_prop(vm, doid, k_writ)? {
        let v = obj_get(vm, doid, k_writ, desc_val)?;
        Some(vm.is_truthy(v))
    } else {
        None
    };
    let get = if obj_has_prop(vm, doid, k_get)? {
        let g = obj_get(vm, doid, k_get, desc_val)?;
        if !g.is_undefined() && !is_callable(vm, g) {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                "Getter must be a function",
            ));
        }
        vm.temp_roots.push(g);
        Some(g)
    } else {
        None
    };
    let set = if obj_has_prop(vm, doid, k_set)? {
        let s = obj_get(vm, doid, k_set, desc_val)?;
        if !s.is_undefined() && !is_callable(vm, s) {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                "Setter must be a function",
            ));
        }
        vm.temp_roots.push(s);
        Some(s)
    } else {
        None
    };

    let desc = PropDesc {
        value,
        writable,
        get,
        set,
        enumerable,
        configurable,
    };
    if desc.is_accessor() && desc.is_data() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Invalid property descriptor. Cannot both specify accessors and a value or writable attribute",
        ));
    }
    Ok(desc)
}

/// ECMA-262 §6.2.6.6 `CompletePropertyDescriptor(Desc)`.
fn complete_property_descriptor(desc: &mut PropDesc) {
    if desc.is_generic() || desc.is_data() {
        if desc.value.is_none() {
            desc.value = Some(Value::UNDEFINED);
        }
        if desc.writable.is_none() {
            desc.writable = Some(false);
        }
    } else {
        if desc.get.is_none() {
            desc.get = Some(Value::UNDEFINED);
        }
        if desc.set.is_none() {
            desc.set = Some(Value::UNDEFINED);
        }
    }
    if desc.enumerable.is_none() {
        desc.enumerable = Some(false);
    }
    if desc.configurable.is_none() {
        desc.configurable = Some(false);
    }
}

/// ECMA-262 §6.2.6.4 `FromPropertyDescriptor(Desc)`.
fn from_property_descriptor(vm: &mut Vm, desc: PropDesc) -> Value {
    let oid = vm.heap.alloc_plain_obj();
    if let Some(v) = desc.value {
        vm.heap.set_own_prop(oid, atoms::VALUE, v);
    }
    if let Some(w) = desc.writable {
        let a_w = vm.interner.intern("writable");
        vm.heap.set_own_prop(oid, a_w, Value::from_bool(w));
    }
    if let Some(g) = desc.get {
        vm.heap.set_own_prop(oid, atoms::GET, g);
    }
    if let Some(s) = desc.set {
        vm.heap.set_own_prop(oid, atoms::SET_FN, s);
    }
    if let Some(e) = desc.enumerable {
        let a_e = vm.interner.intern("enumerable");
        vm.heap.set_own_prop(oid, a_e, Value::from_bool(e));
    }
    if let Some(c) = desc.configurable {
        let a_c = vm.interner.intern("configurable");
        vm.heap.set_own_prop(oid, a_c, Value::from_bool(c));
    }
    Value::from_obj_id(oid)
}

fn parse_desc_from_val(vm: &mut Vm, val: Value) -> Result<Option<PropDesc>, Value> {
    if val.is_undefined() {
        return Ok(None);
    }
    Ok(Some(to_property_descriptor(vm, val)?))
}

/// ECMA-262 §10.1.6.3 `ValidateAndApplyPropertyDescriptor(undefined, P, extensible, Desc, current)`.
fn is_compatible_property_descriptor(
    vm: &Vm,
    extensible: bool,
    desc: PropDesc,
    current: Option<PropDesc>,
) -> bool {
    let Some(cur) = current else {
        return extensible;
    };
    if desc.is_empty() {
        return true;
    }
    if cur.configurable == Some(false) {
        if desc.configurable == Some(true) {
            return false;
        }
        if desc.enumerable.is_some() && desc.enumerable != cur.enumerable {
            return false;
        }
        if !desc.is_generic() && desc.is_accessor() != cur.is_accessor() {
            return false;
        }
        if cur.is_accessor() {
            if let Some(g) = desc.get {
                if !same_value(vm, g, cur.get.unwrap_or(Value::UNDEFINED)) {
                    return false;
                }
            }
            if let Some(s) = desc.set {
                if !same_value(vm, s, cur.set.unwrap_or(Value::UNDEFINED)) {
                    return false;
                }
            }
        } else if cur.writable == Some(false) {
            if desc.writable == Some(true) {
                return false;
            }
            if let Some(v) = desc.value {
                if !same_value(vm, v, cur.value.unwrap_or(Value::UNDEFINED)) {
                    return false;
                }
            }
        }
    }
    true
}

// ============================================================================
// Unified Object Internal Methods (Proxy + Ordinary + Exotic)
// ============================================================================

fn obj_get_proto(vm: &mut Vm, oid: u32) -> Result<Value, Value> {
    if vm.heap.objects[oid as usize].kind == ObjKind::Proxy {
        return proxy_get_proto(vm, oid);
    }
    let p = vm.heap.get_proto(oid);
    Ok(if p == INVALID_OBJ {
        Value::NULL
    } else {
        Value::from_obj_id(p)
    })
}

fn obj_set_proto(vm: &mut Vm, oid: u32, proto: Value) -> Result<bool, Value> {
    if !proto.is_obj() && !proto.is_null() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Object prototype may only be an Object or null",
        ));
    }
    let kind = vm.heap.objects[oid as usize].kind;
    if kind == ObjKind::Proxy {
        return proxy_set_proto(vm, oid, proto);
    }
    if kind == ObjKind::ModuleNamespace {
        return Ok(proto.is_null());
    }
    let p = proto.as_obj_id().unwrap_or(INVALID_OBJ);
    if vm.heap.get_proto(oid) == p {
        return Ok(true);
    }
    if (vm.heap.objects[oid as usize].flags & FLAG_NON_EXTENSIBLE) != 0 {
        return Ok(false);
    }
    // ECMA-262 §10.1.2.1 step 7: reject prototype cycles, stopping at exotic/Proxy objects!
    let mut cur = p;
    let mut depth = 0usize;
    while cur != INVALID_OBJ && depth < 1024 {
        if cur == oid {
            return Ok(false);
        }
        if vm.heap.objects[cur as usize].kind == ObjKind::Proxy {
            break;
        }
        cur = vm.heap.get_proto(cur);
        depth += 1;
    }
    vm.heap.set_proto(oid, p);
    vm.note_proto_mutation(oid);
    Ok(true)
}

fn obj_is_extensible(vm: &mut Vm, oid: u32) -> Result<bool, Value> {
    let obj = vm.heap.objects[oid as usize];
    if obj.kind == ObjKind::Proxy {
        return proxy_is_extensible(vm, oid);
    }
    if obj.kind == ObjKind::ModuleNamespace {
        return Ok(false);
    }
    Ok((obj.flags & FLAG_NON_EXTENSIBLE) == 0)
}

fn obj_prevent_extensions(vm: &mut Vm, oid: u32) -> Result<bool, Value> {
    let kind = vm.heap.objects[oid as usize].kind;
    if kind == ObjKind::Proxy {
        return proxy_prevent_extensions(vm, oid);
    }
    if kind == ObjKind::ModuleNamespace {
        return Ok(true);
    }
    vm.heap.objects[oid as usize].flags |= FLAG_NON_EXTENSIBLE;
    Ok(true)
}

fn obj_get_own_prop_desc(vm: &mut Vm, oid: u32, key: Value) -> Result<Value, Value> {
    let obj = vm.heap.objects[oid as usize];
    if obj.kind == ObjKind::Proxy {
        return proxy_get_own_prop_desc(vm, oid, key);
    }
    let atom = prop_key_val_to_atom(vm, key);
    if obj.kind == ObjKind::ModuleNamespace && !key.is_sym() {
        let extra = obj.extra as usize;
        let has_binding = vm.heap.module_namespaces[extra]
            .live_bindings
            .iter()
            .any(|&(exp, _, _)| exp == atom);
        if has_binding {
            let v = crate::modules::module_ns_get(vm, oid, atom)?;
            return Ok(from_property_descriptor(
                vm,
                PropDesc {
                    value: Some(v),
                    writable: Some(true),
                    get: None,
                    set: None,
                    enumerable: Some(true),
                    configurable: Some(false),
                },
            ));
        }
    }
    if obj.kind == ObjKind::TypedArray && !key.is_sym() {
        let ks = vm.interner.resolve(atom).to_owned();
        if let Some(num) = crate::typed_array::canonical_numeric_index_string(&ks) {
            let Some(idx) = crate::typed_array::is_valid_integer_index(vm, oid, num) else {
                return Ok(Value::UNDEFINED);
            };
            let v = crate::typed_array::read_ta_elem_unchecked(vm, oid, idx);
            let mutable = !crate::typed_array::is_typed_array_immutable(vm, oid);
            return Ok(from_property_descriptor(
                vm,
                PropDesc {
                    value: Some(v),
                    writable: Some(mutable),
                    get: None,
                    set: None,
                    enumerable: Some(true),
                    configurable: Some(mutable),
                },
            ));
        }
    }
    if obj.kind == ObjKind::RegExp && atom == atoms::LAST_INDEX {
        let li_val = vm.heap.get_own_prop(oid, atom).unwrap_or_else(|| {
            Value::from_number(vm.heap.regexps[obj.extra as usize].last_index as f64)
        });
        let frozen = (obj.flags & FLAG_FROZEN) != 0;
        let w = get_prop_attrs(vm, oid, atom).map_or(!frozen, |(w, _, _)| w && !frozen);
        return Ok(from_property_descriptor(
            vm,
            PropDesc {
                value: Some(li_val),
                writable: Some(w),
                get: None,
                set: None,
                enumerable: Some(false),
                configurable: Some(false),
            },
        ));
    }
    Ok(get_own_property_descriptor_atom(
        vm,
        Value::from_obj_id(oid),
        atom,
    ))
}

fn obj_define_own_prop_parsed(
    vm: &mut Vm,
    oid: u32,
    key: Value,
    desc: PropDesc,
) -> Result<bool, Value> {
    let obj = vm.heap.objects[oid as usize];
    if obj.kind == ObjKind::Proxy {
        return proxy_define_prop_parsed(vm, oid, key, desc);
    }
    if obj.kind == ObjKind::ModuleNamespace {
        let cur_val = obj_get_own_prop_desc(vm, oid, key)?;
        let Some(cur) = parse_desc_from_val(vm, cur_val)? else {
            return Ok(false);
        };
        if key.is_sym() {
            return Ok(is_compatible_property_descriptor(vm, false, desc, Some(cur)));
        }
        if desc.configurable == Some(true)
            || desc.enumerable == Some(false)
            || desc.is_accessor()
            || desc.writable == Some(false)
        {
            return Ok(false);
        }
        if let Some(v) = desc.value {
            if !same_value(vm, v, cur.value.unwrap_or(Value::UNDEFINED)) {
                return Ok(false);
            }
        }
        return Ok(true);
    }

    if obj.kind == ObjKind::TypedArray && !key.is_sym() {
        let atom = prop_key_val_to_atom(vm, key);
        let ks = vm.interner.resolve(atom).to_owned();
        if let Some(num) = crate::typed_array::canonical_numeric_index_string(&ks) {
            let Some(idx) = crate::typed_array::is_valid_integer_index(vm, oid, num) else {
                return Ok(false);
            };
            if crate::typed_array::is_typed_array_immutable(vm, oid) {
                let cur_val = crate::typed_array::read_ta_elem_unchecked(vm, oid, idx);
                let cur = PropDesc {
                    value: Some(cur_val),
                    writable: Some(false),
                    get: None,
                    set: None,
                    enumerable: Some(true),
                    configurable: Some(false),
                };
                return Ok(is_compatible_property_descriptor(vm, false, desc, Some(cur)));
            }
            if desc.configurable == Some(false)
                || desc.enumerable == Some(false)
                || desc.is_accessor()
                || desc.writable == Some(false)
            {
                return Ok(false);
            }
            if let Some(v) = desc.value {
                crate::typed_array::ta_set_elem_checked(vm, oid, num, v)?;
            }
            return Ok(true);
        }
    }

    let atom = prop_key_val_to_atom(vm, key);
    let flags = obj.flags;
    let is_arr = obj.kind == ObjKind::Array && (flags & FLAG_ARGUMENTS) == 0;

    // Special Array.length semantics (ECMA-262 §10.4.2.4): validate ToUint32/RangeError first,
    // then return `false` for non-configurable/non-writable incompatibilities.
    if is_arr && atom == atoms::LENGTH {
        if let Some(lv) = desc.value {
            let n1 = to_number_checked(vm, lv)?;
            let new_len_u32 = Value::to_i32_from_f64(n1) as u32;
            let n2 = if lv.is_obj() {
                to_number_checked(vm, lv)?
            } else {
                n1
            };
            if !n2.is_finite() || (new_len_u32 as f64) != n2 {
                return Err(throw_error_kind(
                    vm,
                    "RangeError",
                    "Invalid array length",
                ));
            }
            if desc.configurable == Some(true)
                || desc.enumerable == Some(true)
                || desc.is_accessor()
            {
                return Ok(false);
            }
            let len_w = get_prop_attrs(vm, oid, atoms::LENGTH)
                .map_or((flags & FLAG_FROZEN) == 0, |(w, _, _)| w)
                && (flags & FLAG_FROZEN) == 0;
            let old_len = vm.heap.array_len_u32(obj.extra as usize);
            if !len_w && (desc.writable == Some(true) || new_len_u32 != old_len) {
                return Ok(false);
            }
            // Build descriptor with already-validated numeric value so `define_property_inner`
            // doesn't re-invoke user `valueOf` a second time!
            let clean_desc = PropDesc {
                value: Some(Value::from_number(new_len_u32 as f64)),
                ..desc
            };
            let desc_obj = from_property_descriptor(vm, clean_desc);
            return match define_property_inner(vm, oid, atom, desc_obj) {
                Ok(()) => Ok(true),
                Err(_) => Ok(false),
            };
        } else {
            if desc.configurable == Some(true)
                || desc.enumerable == Some(true)
                || desc.is_accessor()
            {
                return Ok(false);
            }
            let len_w = get_prop_attrs(vm, oid, atoms::LENGTH)
                .map_or((flags & FLAG_FROZEN) == 0, |(w, _, _)| w)
                && (flags & FLAG_FROZEN) == 0;
            if !len_w && desc.writable == Some(true) {
                return Ok(false);
            }
            let desc_obj = from_property_descriptor(vm, desc);
            return match define_property_inner(vm, oid, atom, desc_obj) {
                Ok(()) => Ok(true),
                Err(_) => Ok(false),
            };
        }
    }

    if is_arr && !key.is_sym() {
        let ks = vm.interner.resolve(atom);
        if let Some(idx) = parse_canonical_array_index(ks) {
            let old_len = vm.heap.array_len_u32(obj.extra as usize);
            if idx >= old_len {
                let len_w = get_prop_attrs(vm, oid, atoms::LENGTH)
                    .map_or((flags & FLAG_FROZEN) == 0, |(w, _, _)| w)
                    && (flags & FLAG_FROZEN) == 0;
                if !len_w {
                    return Ok(false);
                }
            }
        }
    }

    let extensible = (flags & FLAG_NON_EXTENSIBLE) == 0;
    let cur_val = get_own_property_descriptor_atom(vm, Value::from_obj_id(oid), atom);
    let cur_desc = parse_desc_from_val(vm, cur_val)?;
    if !is_compatible_property_descriptor(vm, extensible, desc, cur_desc) {
        return Ok(false);
    }

    // Materialize implicit properties (`Closure`/`BoundFn`/`NativeFn` `length`/`name`,
    // `RegExp.lastIndex`) before delegating so `define_property_inner` sees them as existing!
    if let Some(cd) = cur_desc {
        let has_slot = vm.heap.get_own_prop(oid, atom).is_some();
        let has_acc = vm.heap.accessors.contains_key(&(oid, atom));
        let is_arr_dense = is_arr && !key.is_sym() && {
            let ks = vm.interner.resolve(atom);
            parse_canonical_array_index(ks).is_some_and(|i| {
                let arr = &vm.heap.arrays[obj.extra as usize];
                (i as usize) < arr.len() && arr[i as usize] != Value::EMPTY
            })
        };
        if !has_slot && !has_acc && !is_arr_dense {
            vm.heap
                .set_own_prop(oid, atom, cd.value.unwrap_or(Value::UNDEFINED));
            set_prop_attrs(
                vm,
                oid,
                atom,
                cd.writable.unwrap_or(false),
                cd.enumerable.unwrap_or(false),
                cd.configurable.unwrap_or(false),
            );
        }
    }

    let desc_obj = from_property_descriptor(vm, desc);
    if define_property_inner(vm, oid, atom, desc_obj).is_err() {
        return Ok(false);
    }

    // Sync `RegExpData.last_index` if `lastIndex` was updated.
    if obj.kind == ObjKind::RegExp && atom == atoms::LAST_INDEX {
        if let Some(v) = desc.value {
            if let Some(n) = v.as_number() {
                if n.is_finite() && n >= 0.0 {
                    vm.heap.regexps[obj.extra as usize].last_index = n as usize;
                }
            }
        }
    }

    Ok(true)
}

fn obj_has_prop(vm: &mut Vm, oid: u32, key: Value) -> Result<bool, Value> {
    enter_proxy_depth(vm)?;
    let res = obj_has_prop_inner(vm, oid, key);
    leave_proxy_depth(vm);
    res
}

fn obj_has_prop_inner(vm: &mut Vm, oid: u32, key: Value) -> Result<bool, Value> {
    let obj = vm.heap.objects[oid as usize];
    if obj.kind == ObjKind::Proxy {
        return proxy_has(vm, oid, key);
    }
    if obj.kind == ObjKind::TypedArray && !key.is_sym() {
        let atom = prop_key_val_to_atom(vm, key);
        let ks = vm.interner.resolve(atom).to_owned();
        if let Some(num) = crate::typed_array::canonical_numeric_index_string(&ks) {
            return Ok(crate::typed_array::is_valid_integer_index(vm, oid, num).is_some());
        }
    }
    let has_own = !obj_get_own_prop_desc(vm, oid, key)?.is_undefined();
    if has_own {
        return Ok(true);
    }
    let parent = obj_get_proto(vm, oid)?;
    if let Some(poid) = parent.as_obj_id() {
        return obj_has_prop(vm, poid, key);
    }
    Ok(false)
}

#[inline(never)]
fn obj_get(vm: &mut Vm, oid: u32, key: Value, receiver: Value) -> Result<Value, Value> {
    let (kind, flags, shape) = {
        let obj = &vm.heap.objects[oid as usize];
        (obj.kind, obj.flags, obj.shape)
    };
    // Ultra-fast path for ordinary own data property lookup (16-entry GC-safe MRU slot cache).
    if kind == ObjKind::Plain {
        if (flags & FLAG_HAS_OWN_META) == 0 {
            if let Some(sid) = key.as_str_id() {
                let idx = ((shape.wrapping_mul(0x9E37_79B9) ^ sid) & 15) as usize;
                let gc_gen = vm.heap.total_gc_runs as u32;
                let e = vm.reflect_slot_cache[idx];
                if e.0 == shape && e.1 == sid && e.2 == gc_gen {
                    let slot = e.3 as usize;
                    let obj = &vm.heap.objects[oid as usize];
                    return Ok(if slot < INLINE_SLOTS {
                        obj.inline_slots[slot]
                    } else {
                        vm.heap.overflow_slots[obj.overflow as usize][slot - INLINE_SLOTS]
                    });
                }
                let atom = vm.str_id_to_atom(sid);
                if let Some(slot) = vm.heap.shapes.get(shape).lookup(atom) {
                    vm.reflect_slot_cache[idx] = (shape, sid, gc_gen, slot);
                    return Ok(vm.heap.get_slot(oid, slot));
                }
            } else {
                let atom = prop_key_val_to_atom(vm, key);
                if let Some(v) = vm.heap.get_own_prop(oid, atom) {
                    return Ok(v);
                }
            }
        } else {
            let atom = prop_key_val_to_atom(vm, key);
            if !vm.heap.accessors.contains_key(&(oid, atom)) {
                if let Some(v) = vm.heap.get_own_prop(oid, atom) {
                    return Ok(v);
                }
            }
        }
    }
    enter_proxy_depth(vm)?;
    let res = obj_get_slow(vm, oid, key, receiver);
    leave_proxy_depth(vm);
    res
}

fn obj_get_slow(vm: &mut Vm, oid: u32, key: Value, receiver: Value) -> Result<Value, Value> {
    let obj = vm.heap.objects[oid as usize];
    if obj.kind == ObjKind::Proxy {
        return proxy_get(vm, oid, key, receiver);
    }
    let atom = prop_key_val_to_atom(vm, key);

    if obj.kind == ObjKind::ModuleNamespace && !key.is_sym() {
        let extra = obj.extra as usize;
        if vm.heap.module_namespaces[extra]
            .live_bindings
            .iter()
            .any(|&(exp, _, _)| exp == atom)
        {
            return crate::modules::module_ns_get(vm, oid, atom);
        }
    }
    if obj.kind == ObjKind::TypedArray && !key.is_sym() {
        if let Some(v) = crate::typed_array::get_typed_array_elem(vm, oid, key)? {
            return Ok(v);
        }
    }

    // Own property lookup (fast path for ordinary properties + accessors + array elements)
    if !vm.heap.accessors.is_empty() {
        if let Some(acc) = vm.heap.accessors.get(&(oid, atom)).cloned() {
            return if let Some(getter) = acc.getter {
                vm.call_value(getter, receiver, &[])
            } else {
                Ok(Value::UNDEFINED)
            };
        }
    }

    if obj.kind == ObjKind::Array && (obj.flags & FLAG_ARGUMENTS) == 0 {
        if atom == atoms::LENGTH {
            return Ok(vm.heap.array_len_value(obj.extra as usize));
        }
        if !key.is_sym() {
            let ks = vm.interner.resolve(atom);
            if let Some(idx) = parse_canonical_array_index(ks) {
                let arr = &vm.heap.arrays[obj.extra as usize];
                if (idx as usize) < arr.len() && arr[idx as usize] != Value::EMPTY {
                    return Ok(arr[idx as usize]);
                }
            }
        }
    }

    if let Some(v) = vm.heap.get_own_prop(oid, atom) {
        return Ok(v);
    }

    // Check implicit own properties on RegExp / Closure / NativeFn / BoundFn
    if (obj.kind == ObjKind::RegExp && atom == atoms::LAST_INDEX)
        || (matches!(
            obj.kind,
            ObjKind::Closure | ObjKind::NativeFn | ObjKind::BoundFn
        ) && (atom == atoms::LENGTH || atom == atoms::NAME))
    {
        let desc_val = get_own_property_descriptor_atom(vm, Value::from_obj_id(oid), atom);
        if let Some(doid) = desc_val.as_obj_id() {
            if let Some(v) = vm.heap.get_own_prop(doid, atoms::VALUE) {
                return Ok(v);
            }
        }
    }

    let parent = obj_get_proto(vm, oid)?;
    if let Some(poid) = parent.as_obj_id() {
        return obj_get(vm, poid, key, receiver);
    }
    Ok(Value::UNDEFINED)
}

/// Epoch-guarded 4-entry MRU cache mapping a plain Proxy handler's `ShapeId` to
/// `(get_slot, set_slot, lacks_define_traps)` (`u16::MAX` = absent).
#[inline(always)]
fn lookup_plain_handler_cache(vm: &mut Vm, handler_oid: u32) -> Option<(u16, u16, bool)> {
    let (h_kind, h_flags, h_shape) = {
        let h_obj = unsafe { vm.heap.objects.get_unchecked(handler_oid as usize) };
        (h_obj.kind, h_obj.flags, h_obj.shape)
    };
    if h_kind != ObjKind::Plain || (h_flags & FLAG_HAS_OWN_META) != 0 {
        return None;
    }
    let epoch = vm.proto_epoch;
    let c0 = vm.proxy_handler_cache[0];
    if c0.0 == h_shape && c0.4 == epoch {
        return Some((c0.1, c0.2, c0.3));
    }
    for i in 1..4 {
        let e = vm.proxy_handler_cache[i];
        if e.0 == h_shape && e.4 == epoch {
            // Promote to slot 0 (MRU) so repeated monomorphic traps hit in 1 compare!
            vm.proxy_handler_cache[i] = c0;
            vm.proxy_handler_cache[0] = e;
            return Some((e.1, e.2, e.3));
        }
    }
    populate_plain_handler_cache_cold(vm, h_shape)
}

#[cold]
#[inline(never)]
fn populate_plain_handler_cache_cold(vm: &mut Vm, shape: u32) -> Option<(u16, u16, bool)> {
    let h_proto = vm.heap.shapes.get(shape).proto;
    let clean_proto = h_proto == INVALID_OBJ
        || (h_proto == vm.heap.object_proto && vm.object_proto_lacks_proxy_traps());
    if !clean_proto {
        return None;
    }
    let a_gopd = vm.atom_get_own_prop_desc;
    let h_shape = vm.heap.shapes.get(shape);
    let g_slot = h_shape.lookup(atoms::GET).unwrap_or(u16::MAX);
    let s_slot = h_shape.lookup(atoms::SET_FN).unwrap_or(u16::MAX);
    let lacks_def = h_shape.lookup(a_gopd).is_none() && h_shape.lookup(atoms::DEFINE_PROPERTY).is_none();
    // Insert at slot 0 (MRU), shifting older entries down
    vm.proxy_handler_cache[3] = vm.proxy_handler_cache[2];
    vm.proxy_handler_cache[2] = vm.proxy_handler_cache[1];
    vm.proxy_handler_cache[1] = vm.proxy_handler_cache[0];
    vm.proxy_handler_cache[0] = (shape, g_slot, s_slot, lacks_def, vm.proto_epoch);
    Some((g_slot, s_slot, lacks_def))
}

/// Returns `true` iff `handler_oid` is a plain object whose prototype is null or clean `Object.prototype`
/// and lacks both `getOwnPropertyDescriptor` and `defineProperty` traps (cached O(1) on hit!).
#[inline(always)]
fn plain_handler_lacks_define_traps(vm: &mut Vm, handler_oid: u32) -> bool {
    if let Some((_, _, true)) = lookup_plain_handler_cache(vm, handler_oid) {
        return true;
    }
    plain_handler_lacks_define_traps_slow(vm, handler_oid)
}

#[cold]
#[inline(never)]
fn plain_handler_lacks_define_traps_slow(vm: &mut Vm, handler_oid: u32) -> bool {
    let (h_kind, h_flags, h_shape_id) = {
        let h_obj = &vm.heap.objects[handler_oid as usize];
        (h_obj.kind, h_obj.flags, h_obj.shape)
    };
    if h_kind != ObjKind::Plain {
        return false;
    }
    let a_gopd = vm.atom_get_own_prop_desc;
    let a_def = atoms::DEFINE_PROPERTY;
    if (h_flags & FLAG_HAS_OWN_META) != 0
        && (vm.heap.accessors.contains_key(&(handler_oid, a_gopd))
            || vm.heap.accessors.contains_key(&(handler_oid, a_def)))
    {
        return false;
    }
    let h_shape = vm.heap.shapes.get(h_shape_id);
    if let Some(slot) = h_shape.lookup(a_gopd) {
        if !vm.heap.get_slot(handler_oid, slot).is_nullish() {
            return false;
        }
    }
    if let Some(slot) = h_shape.lookup(a_def) {
        if !vm.heap.get_slot(handler_oid, slot).is_nullish() {
            return false;
        }
    }
    let h_proto = h_shape.proto;
    if h_proto == INVALID_OBJ {
        return true;
    }
    h_proto == vm.heap.object_proto && vm.object_proto_lacks_proxy_traps()
}

/// Fast zero-allocation write of `val` onto `receiver` for a writable data property `atom`
/// (ECMA-262 §10.1.9.1 steps 2.a–2.e). Returns `Some(ok)` when handled without side effects.
#[inline(never)]
fn try_fast_set_on_receiver(
    vm: &mut Vm,
    oid: u32,
    oid_slot: Option<u16>,
    atom: Atom,
    val: Value,
    receiver: Value,
) -> Option<bool> {
    let Some(roid) = receiver.as_obj_id() else {
        return Some(false);
    };
    // Case 1: receiver === target (direct plain object overwrite/add)
    if roid == oid {
        if let Some(slot) = oid_slot {
            vm.heap.set_slot(oid, slot, val);
            vm.note_proto_mutation(oid);
            return Some(true);
        }
        let flags = vm.heap.objects[oid as usize].flags;
        if (flags & FLAG_NON_EXTENSIBLE) != 0 {
            return Some(false);
        }
        vm.heap.set_own_prop(oid, atom, val);
        vm.note_proto_mutation(oid);
        return Some(true);
    }

    let (r_kind, r_flags, r_shape, r_extra) = {
        let r_obj = &vm.heap.objects[roid as usize];
        (r_obj.kind, r_obj.flags, r_obj.shape, r_obj.extra)
    };
    // Case 2: receiver is another ordinary Plain object (FLAG_HAS_OWN_META == 0 implies no own accessors)
    if r_kind == ObjKind::Plain
        && (r_flags & (FLAG_HAS_OWN_META | FLAG_SEALED | FLAG_FROZEN)) == 0
    {
        if let Some(r_slot) = vm.heap.shapes.get(r_shape).lookup(atom) {
            vm.heap.set_slot(roid, r_slot, val);
            vm.note_proto_mutation(roid);
            return Some(true);
        }
        if (r_flags & FLAG_NON_EXTENSIBLE) != 0 {
            return Some(false);
        }
        vm.heap.set_own_prop(roid, atom, val);
        vm.note_proto_mutation(roid);
        return Some(true);
    }

    // Case 3: receiver is a Proxy whose handler has neither `getOwnPropertyDescriptor`
    // nor `defineProperty` traps (the exact hot path of `Reflect.set(target, prop, val, receiver)`!).
    if r_kind == ObjKind::Proxy && vm.proxy_depth + 2 <= MAX_PROXY_DEPTH {
        let p = vm.heap.proxies[r_extra as usize];
        if !p.revoked && p.target != INVALID_OBJ && p.handler != INVALID_OBJ {
            if plain_handler_lacks_define_traps(vm, p.handler) {
                let pt = p.target;
                let (pt_kind, pt_flags, pt_shape) = {
                    let pt_obj = &vm.heap.objects[pt as usize];
                    (pt_obj.kind, pt_obj.flags, pt_obj.shape)
                };
                if pt_kind == ObjKind::Plain
                    && (pt_flags & (FLAG_HAS_OWN_META | FLAG_SEALED | FLAG_FROZEN)) == 0
                {
                    // `pt == oid` is the canonical reactive Proxy case: reuse `oid_slot` directly!
                    let existing_slot = if pt == oid {
                        oid_slot
                    } else {
                        vm.heap.shapes.get(pt_shape).lookup(atom)
                    };
                    if let Some(slot) = existing_slot {
                        vm.heap.set_slot(pt, slot, val);
                        vm.note_proto_mutation(pt);
                        return Some(true);
                    }
                    if (pt_flags & FLAG_NON_EXTENSIBLE) != 0 {
                        return Some(false);
                    }
                    vm.heap.set_own_prop(pt, atom, val);
                    vm.note_proto_mutation(pt);
                    return Some(true);
                }
            }
        }
    }

    None
}

/// ECMA-262 §10.1.9.1 `OrdinarySetWithOwnDescriptor(O, P, V, Receiver, ownDesc)`.
#[inline(never)]
fn obj_set(
    vm: &mut Vm,
    oid: u32,
    key: Value,
    val: Value,
    receiver: Value,
) -> Result<bool, Value> {
    let (kind, flags, shape) = {
        let obj = &vm.heap.objects[oid as usize];
        (obj.kind, obj.flags, obj.shape)
    };
    if kind == ObjKind::Plain
        && (flags & (FLAG_HAS_OWN_META | FLAG_SEALED | FLAG_FROZEN)) == 0
    {
        // Ultra-fast cached `(shape, str_id) -> slot` overwrite path (zero atom lookup, zero Shape scan!)
        if let Some(sid) = key.as_str_id() {
            let idx = ((shape.wrapping_mul(0x9E37_79B9) ^ sid) & 15) as usize;
            let gc_gen = vm.heap.total_gc_runs as u32;
            let e = vm.reflect_slot_cache[idx];
            let slot_opt = if e.0 == shape && e.1 == sid && e.2 == gc_gen {
                Some(e.3)
            } else {
                let atom = vm.str_id_to_atom(sid);
                let found = vm.heap.shapes.get(shape).lookup(atom);
                if let Some(slot) = found {
                    vm.reflect_slot_cache[idx] = (shape, sid, gc_gen, slot);
                }
                found
            };
            if let Some(slot) = slot_opt {
                if let Some(roid) = receiver.as_obj_id() {
                    if roid == oid {
                        vm.heap.set_slot(oid, slot, val);
                        if (flags & FLAG_IS_PROTO) != 0 {
                            vm.bump_proto_epoch();
                        }
                        return Ok(true);
                    }
                    let (r_kind, r_extra) = {
                        let r_obj = &vm.heap.objects[roid as usize];
                        (r_obj.kind, r_obj.extra)
                    };
                    if r_kind == ObjKind::Proxy && vm.proxy_depth + 2 <= MAX_PROXY_DEPTH {
                        let p = vm.heap.proxies[r_extra as usize];
                        if !p.revoked
                            && p.target == oid
                            && p.handler != INVALID_OBJ
                            && matches!(lookup_plain_handler_cache(vm, p.handler), Some((_, _, true)))
                        {
                            vm.heap.set_slot(oid, slot, val);
                            if (flags & FLAG_IS_PROTO) != 0 {
                                vm.bump_proto_epoch();
                            }
                            return Ok(true);
                        }
                    }
                }
                let atom = vm.str_id_to_atom(sid);
                if let Some(ok) = try_fast_set_on_receiver(vm, oid, Some(slot), atom, val, receiver)
                {
                    return Ok(ok);
                }
            } else {
                let atom = vm.str_id_to_atom(sid);
                let proto = vm.heap.shapes.get(shape).proto;
                let clean_missing = proto == INVALID_OBJ
                    || (proto == vm.heap.object_proto
                        && !vm.heap.accessors.contains_key(&(proto, atom))
                        && {
                            let op_sh = vm.heap.shapes.get(vm.heap.objects[proto as usize].shape);
                            op_sh.proto == INVALID_OBJ && op_sh.lookup(atom).is_none()
                        });
                if clean_missing {
                    if let Some(ok) = try_fast_set_on_receiver(vm, oid, None, atom, val, receiver) {
                        return Ok(ok);
                    }
                }
            }
        } else {
            let atom = prop_key_val_to_atom(vm, key);
            if let Some(slot) = vm.heap.shapes.get(shape).lookup(atom) {
                if let Some(ok) = try_fast_set_on_receiver(vm, oid, Some(slot), atom, val, receiver)
                {
                    return Ok(ok);
                }
            } else {
                let proto = vm.heap.shapes.get(shape).proto;
                let clean_missing = proto == INVALID_OBJ
                    || (proto == vm.heap.object_proto
                        && !vm.heap.accessors.contains_key(&(proto, atom))
                        && {
                            let op_sh = vm.heap.shapes.get(vm.heap.objects[proto as usize].shape);
                            op_sh.proto == INVALID_OBJ && op_sh.lookup(atom).is_none()
                        });
                if clean_missing {
                    if let Some(ok) = try_fast_set_on_receiver(vm, oid, None, atom, val, receiver) {
                        return Ok(ok);
                    }
                }
            }
        }
    }
    enter_proxy_depth(vm)?;
    let res = obj_set_slow(vm, oid, key, val, receiver);
    leave_proxy_depth(vm);
    res
}

fn obj_set_slow(
    vm: &mut Vm,
    oid: u32,
    key: Value,
    val: Value,
    receiver: Value,
) -> Result<bool, Value> {
    let kind = vm.heap.objects[oid as usize].kind;
    if kind == ObjKind::Proxy {
        return proxy_set(vm, oid, key, val, receiver);
    }
    if kind == ObjKind::TypedArray && !key.is_sym() {
        let atom = prop_key_val_to_atom(vm, key);
        let ks = vm.interner.resolve(atom).to_owned();
        if let Some(num) = crate::typed_array::canonical_numeric_index_string(&ks) {
            if crate::typed_array::is_typed_array_immutable(vm, oid) {
                return Ok(false);
            }
            if same_value(vm, Value::from_obj_id(oid), receiver) {
                crate::typed_array::ta_set_elem_checked(vm, oid, num, val)?;
                return Ok(true);
            }
            if crate::typed_array::is_valid_integer_index(vm, oid, num).is_none() {
                return Ok(true);
            }
            // Valid index with altered Receiver: fall through to OrdinarySet below!
        }
    }

    let own_desc_val = obj_get_own_prop_desc(vm, oid, key)?;
    let mut own_desc = parse_desc_from_val(vm, own_desc_val)?;

    if own_desc.is_none() {
        let parent = obj_get_proto(vm, oid)?;
        if let Some(poid) = parent.as_obj_id() {
            return obj_set(vm, poid, key, val, receiver);
        }
        own_desc = Some(PropDesc {
            value: Some(Value::UNDEFINED),
            writable: Some(true),
            get: None,
            set: None,
            enumerable: Some(true),
            configurable: Some(true),
        });
    }

    let desc = own_desc.unwrap();
    if desc.is_data() {
        if desc.writable == Some(false) {
            return Ok(false);
        }
        let Some(roid) = receiver.as_obj_id() else {
            return Ok(false);
        };
        let existing_val = obj_get_own_prop_desc(vm, roid, key)?;
        let existing = parse_desc_from_val(vm, existing_val)?;
        if let Some(ed) = existing {
            if ed.is_accessor() || ed.writable == Some(false) {
                return Ok(false);
            }
            let value_desc = PropDesc {
                value: Some(val),
                writable: None,
                get: None,
                set: None,
                enumerable: None,
                configurable: None,
            };
            return obj_define_own_prop_parsed(vm, roid, key, value_desc);
        }
        let new_desc = PropDesc {
            value: Some(val),
            writable: Some(true),
            get: None,
            set: None,
            enumerable: Some(true),
            configurable: Some(true),
        };
        return obj_define_own_prop_parsed(vm, roid, key, new_desc);
    }

    // Accessor descriptor
    let setter = desc.set.unwrap_or(Value::UNDEFINED);
    if setter.is_undefined() {
        return Ok(false);
    }
    vm.call_value(setter, receiver, &[val])?;
    Ok(true)
}

fn obj_delete(vm: &mut Vm, oid: u32, key: Value) -> Result<bool, Value> {
    let obj = vm.heap.objects[oid as usize];
    if obj.kind == ObjKind::Proxy {
        return proxy_delete(vm, oid, key);
    }
    let atom = prop_key_val_to_atom(vm, key);
    if obj.kind == ObjKind::ModuleNamespace && !key.is_sym() {
        let has_binding = vm.heap.module_namespaces[obj.extra as usize]
            .live_bindings
            .iter()
            .any(|&(exp, _, _)| exp == atom);
        return Ok(!has_binding);
    }
    if obj.kind == ObjKind::TypedArray && !key.is_sym() {
        let ks = vm.interner.resolve(atom).to_owned();
        if let Some(num) = crate::typed_array::canonical_numeric_index_string(&ks) {
            return Ok(crate::typed_array::is_valid_integer_index(vm, oid, num).is_none());
        }
    }

    let desc_val = get_own_property_descriptor_atom(vm, Value::from_obj_id(oid), atom);
    let Some(desc) = parse_desc_from_val(vm, desc_val)? else {
        return Ok(true);
    };
    if desc.configurable == Some(false) {
        return Ok(false);
    }
    if (obj.flags & (FLAG_SEALED | FLAG_FROZEN)) != 0 {
        return Ok(false);
    }

    if obj.kind == ObjKind::Array && (obj.flags & FLAG_ARGUMENTS) == 0 && !key.is_sym() {
        let ks = vm.interner.resolve(atom).to_owned();
        if let Some(idx) = parse_canonical_array_index(&ks) {
            let aid = obj.extra as usize;
            if (idx as usize) < vm.heap.arrays[aid].len() {
                vm.heap.arrays[aid][idx as usize] = Value::EMPTY;
            }
        }
    }

    vm.note_proto_mutation(oid);
    if vm.heap.remove_accessor(oid, atom).is_some() {
        vm.heap.maybe_clear_obj_accessor(oid);
    }
    vm.heap.delete_own_prop(oid, atom);

    // Prevent implicit `length`/`name` re-synthesis after deletion on functions.
    if matches!(
        obj.kind,
        ObjKind::Closure | ObjKind::NativeFn | ObjKind::BoundFn
    ) && (atom == atoms::LENGTH || atom == atoms::NAME)
    {
        set_prop_attrs(vm, oid, atom, false, false, true);
    }

    Ok(true)
}

fn lookup_internal_key_order(vm: &Vm, oid: u32) -> Option<usize> {
    if (vm.heap.objects[oid as usize].flags & FLAG_HAS_OWN_META) == 0 {
        return None;
    }
    let store_atom = vm.interner.lookup("\x01store:key_order")?;
    let map_oid = vm.get_global(store_atom)?.as_obj_id()?;
    let map_obj = vm.heap.objects[map_oid as usize];
    if map_obj.kind != ObjKind::Map {
        return None;
    }
    let kv = Value::from_int(oid as i32);
    let m = &vm.heap.maps[map_obj.extra as usize];
    let order_oid = m.get_val(&vm.heap, kv)?.as_obj_id()?;
    Some(vm.heap.objects[order_oid as usize].extra as usize)
}

/// ECMA-262 §10.1.11.1 `OrdinaryOwnPropertyKeys(O)` (ascending array indices, strings, symbols).
fn obj_own_keys(vm: &mut Vm, oid: u32) -> Result<Vec<Value>, Value> {
    let obj = vm.heap.objects[oid as usize];
    if obj.kind == ObjKind::Proxy {
        return proxy_own_keys(vm, oid);
    }
    if obj.kind == ObjKind::Plain
        && (obj.flags & (FLAG_HAS_OWN_META | FLAG_ARGUMENTS)) == 0
        && obj.shape != 0
        && vm.ensure_shape_own_keys_cache(obj.shape)
    {
        let sids = &vm.heap.shape_own_keys_cache[&obj.shape].1;
        return Ok(sids.iter().map(|&s| Value::from_str_id(s)).collect());
    }

    let mut seen: FxHashSet<Atom> = FxHashSet::default();
    let mut indices: Vec<(u32, Atom)> = Vec::new();
    let mut strings: Vec<Atom> = Vec::new();
    let mut symbols: Vec<Atom> = Vec::new();

    if obj.kind == ObjKind::ModuleNamespace {
        let mut names: Vec<Atom> = vm.heap.module_namespaces[obj.extra as usize]
            .live_bindings
            .iter()
            .map(|&(exp, _, _)| exp)
            .collect();
        names.sort_by(|&a, &b| vm.interner.resolve(a).cmp(vm.interner.resolve(b)));
        let mut out = Vec::with_capacity(names.len() + 1);
        for a in names {
            let s = vm.interner.resolve(a).to_owned();
            out.push(Value::from_str_id(vm.heap.alloc_str(&s)));
        }
        // Include `[Symbol.toStringTag]` if present on the namespace object
        let prop_order = vm.heap.shapes.get(obj.shape).prop_order.clone();
        for &a in &*prop_order {
            if let Some(sym_id) = parse_sym_key(vm.interner.resolve(a)) {
                out.push(Value::from_sym_id(sym_id));
            }
        }
        return Ok(out);
    }

    if obj.kind == ObjKind::TypedArray {
        for s in crate::typed_array::typed_array_own_index_keys(vm, oid) {
            if let Some(idx) = parse_canonical_array_index(&s) {
                let atom = vm.interner.intern(&s);
                if seen.insert(atom) {
                    indices.push((idx, atom));
                }
            }
        }
    }

    if obj.kind == ObjKind::Array && (obj.flags & FLAG_ARGUMENTS) == 0 {
        let len = vm.heap.arrays[obj.extra as usize].len();
        for i in 0..len {
            if vm.heap.arrays[obj.extra as usize][i] == Value::EMPTY {
                continue;
            }
            let s = i.to_string();
            let atom = vm.interner.intern(&s);
            if seen.insert(atom) {
                indices.push((i as u32, atom));
            }
        }
    }

    let prop_order = vm.heap.shapes.get(obj.shape).prop_order.clone();
    for &atom in &*prop_order {
        let s = vm.interner.resolve(atom);
        if is_internal_key(s) {
            if parse_sym_key(s).is_some() && seen.insert(atom) {
                symbols.push(atom);
            }
            continue;
        }
        if seen.insert(atom) {
            if let Some(idx) = parse_canonical_array_index(s) {
                indices.push((idx, atom));
            } else {
                strings.push(atom);
            }
        }
    }

    if !vm.heap.accessors.is_empty() {
        let acc_atoms: Vec<Atom> = vm
            .heap
            .accessors
            .keys()
            .filter_map(|&(o, a)| if o == oid { Some(a) } else { None })
            .collect();
        for atom in acc_atoms {
            let s = vm.interner.resolve(atom);
            if is_internal_key(s) {
                if parse_sym_key(s).is_some() && seen.insert(atom) {
                    symbols.push(atom);
                }
                continue;
            }
            if seen.insert(atom) {
                if let Some(idx) = parse_canonical_array_index(s) {
                    indices.push((idx, atom));
                } else {
                    strings.push(atom);
                }
            }
        }
    }

    indices.sort_unstable_by_key(|&(idx, _)| idx);

    if let Some(aid) = lookup_internal_key_order(vm, oid) {
        let rank = |a: Atom| -> usize {
            let target = Value::from_int(a.0 as i32);
            vm.heap.arrays[aid]
                .iter()
                .position(|&v| v == target)
                .unwrap_or(usize::MAX)
        };
        strings.sort_by_key(|&a| rank(a));
        symbols.sort_by_key(|&a| rank(a));
    }

    // Add implicit own string keys (`Array.length`, `RegExp.lastIndex`, `Function.{length,name}`)
    let mut implicit_strings: Vec<Atom> = Vec::new();
    if obj.kind == ObjKind::Array && (obj.flags & FLAG_ARGUMENTS) == 0 {
        if seen.insert(atoms::LENGTH) {
            implicit_strings.push(atoms::LENGTH);
        }
    } else if obj.kind == ObjKind::RegExp {
        if seen.insert(atoms::LAST_INDEX) {
            implicit_strings.push(atoms::LAST_INDEX);
        }
    } else if matches!(obj.kind, ObjKind::Closure | ObjKind::BoundFn) {
        for a in [atoms::LENGTH, atoms::NAME] {
            if !seen.contains(&a)
                && !get_own_property_descriptor_atom(vm, Value::from_obj_id(oid), a).is_undefined()
            {
                seen.insert(a);
                implicit_strings.push(a);
            }
        }
    }

    let mut out =
        Vec::with_capacity(indices.len() + implicit_strings.len() + strings.len() + symbols.len());
    for (_, atom) in indices {
        let s = vm.interner.resolve(atom).to_owned();
        out.push(Value::from_str_id(vm.heap.alloc_str(&s)));
    }
    for atom in implicit_strings {
        let s = vm.interner.resolve(atom).to_owned();
        out.push(Value::from_str_id(vm.heap.alloc_str(&s)));
    }
    for atom in strings {
        let s = vm.interner.resolve(atom).to_owned();
        out.push(Value::from_str_id(vm.heap.alloc_str(&s)));
    }
    for atom in symbols {
        if let Some(sym_id) = parse_sym_key(vm.interner.resolve(atom)) {
            out.push(Value::from_sym_id(sym_id));
        }
    }
    Ok(out)
}

/// ECMA-262 §7.3.18 `CreateListFromArrayLike(obj [, elementTypes])`.
fn create_list_from_array_like(
    vm: &mut Vm,
    obj_val: Value,
    prop_keys_only: bool,
) -> Result<Vec<Value>, Value> {
    let Some(oid) = obj_val.as_obj_id() else {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "CreateListFromArrayLike called on non-object",
        ));
    };
    let root_mark = vm.temp_roots.len();
    vm.temp_roots.push(obj_val);
    let res = create_list_from_array_like_inner(vm, oid, obj_val, prop_keys_only);
    vm.temp_roots.truncate(root_mark);
    res
}

fn create_list_from_array_like_inner(
    vm: &mut Vm,
    oid: u32,
    obj_val: Value,
    prop_keys_only: bool,
) -> Result<Vec<Value>, Value> {
    let len_key = Value::from_str_id(vm.heap.alloc_str("length"));
    let len_val = obj_get(vm, oid, len_key, obj_val)?;
    let len = to_length_checked(vm, len_val)?;
    if len > MAX_ARRAY_LIKE_LEN {
        return Err(throw_error_kind(
            vm,
            "RangeError",
            "Array-like length exceeds maximum allowed size",
        ));
    }
    let mut list = Vec::with_capacity(len as usize);
    for i in 0..len {
        let idx_str = i.to_string();
        let idx_key = Value::from_str_id(vm.heap.alloc_str(&idx_str));
        let next = obj_get(vm, oid, idx_key, obj_val)?;
        if prop_keys_only && !next.is_str() && !next.is_sym() {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                "Proxy ownKeys trap result element is not a String or Symbol",
            ));
        }
        vm.temp_roots.push(next);
        list.push(next);
    }
    Ok(list)
}

/// ECMA-262 §7.3.24 `GetFunctionRealm(obj)` -> returns `Some(realm_global_oid)` if `obj`
/// belongs to a secondary realm created by `$262.createRealm()`, or `None` for the current realm.
fn get_function_realm_global(vm: &mut Vm, func: Value) -> Result<Option<u32>, Value> {
    get_function_realm_global_depth(vm, func, 0)
}

fn get_function_realm_global_depth(
    vm: &mut Vm,
    func: Value,
    depth: usize,
) -> Result<Option<u32>, Value> {
    if depth > 64 {
        return Ok(None);
    }
    let Some(oid) = func.as_obj_id() else {
        return Ok(None);
    };
    let obj = vm.heap.objects[oid as usize];
    match obj.kind {
        ObjKind::Proxy => {
            let p = vm.heap.proxies[obj.extra as usize];
            if p.revoked || p.target == INVALID_OBJ || p.handler == INVALID_OBJ {
                return Err(throw_error_kind(
                    vm,
                    "TypeError",
                    "Cannot get realm of a revoked Proxy",
                ));
            }
            get_function_realm_global_depth(vm, Value::from_obj_id(p.target), depth + 1)
        }
        ObjKind::BoundFn => {
            let target = vm.heap.bound_fns[obj.extra as usize].target;
            if target == INVALID_OBJ {
                return Ok(None);
            }
            get_function_realm_global_depth(vm, Value::from_obj_id(target), depth + 1)
        }
        _ => {
            if let Some(realm_atom) = vm.interner.lookup(PROP_REALM_GLOBAL) {
                if let Some(rg) = vm
                    .heap
                    .get_own_prop(oid, realm_atom)
                    .and_then(Value::as_obj_id)
                {
                    return Ok(Some(rg));
                }
                let proto = vm.heap.get_proto(oid);
                if proto != INVALID_OBJ {
                    if let Some(rg) = vm
                        .heap
                        .get_own_prop(proto, realm_atom)
                        .and_then(Value::as_obj_id)
                    {
                        return Ok(Some(rg));
                    }
                }
            }
            Ok(None)
        }
    }
}

/// Look up `realm_global[intrinsic_name].prototype` when `newTarget` comes from another realm.
fn lookup_realm_intrinsic_proto(
    vm: &Vm,
    realm_global: u32,
    intrinsic_name: &str,
) -> Option<u32> {
    let atom = vm.interner.lookup(intrinsic_name)?;
    if let Some(ctor_oid) = vm.heap.get_own_prop(realm_global, atom).and_then(Value::as_obj_id) {
        if let Some(p) = vm
            .heap
            .get_own_prop(ctor_oid, atoms::PROTOTYPE)
            .and_then(Value::as_obj_id)
        {
            return Some(p);
        }
    }
    if let Some(intl_atom) = vm.interner.lookup("Intl") {
        if let Some(intl_oid) = vm.heap.get_own_prop(realm_global, intl_atom).and_then(Value::as_obj_id) {
            if let Some(ctor_oid) = vm.heap.get_own_prop(intl_oid, atom).and_then(Value::as_obj_id) {
                if let Some(p) = vm
                    .heap
                    .get_own_prop(ctor_oid, atoms::PROTOTYPE)
                    .and_then(Value::as_obj_id)
                {
                    return Some(p);
                }
            }
        }
    }
    None
}

/// ECMA-262 §10.1.14 `GetPrototypeFromConstructor(constructor, intrinsicDefaultProto)`.
fn get_prototype_from_constructor(
    vm: &mut Vm,
    ctor: Value,
    intrinsic_name: &str,
    default_proto: u32,
) -> Result<u32, Value> {
    let Some(coid) = ctor.as_obj_id() else {
        return Ok(default_proto);
    };
    let proto_key = Value::from_str_id(vm.heap.alloc_str("prototype"));
    let proto_val = obj_get(vm, coid, proto_key, ctor)?;
    if let Some(poid) = proto_val.as_obj_id() {
        return Ok(poid);
    }
    if let Some(realm_global) = get_function_realm_global(vm, ctor)? {
        if let Some(rproto) = lookup_realm_intrinsic_proto(vm, realm_global, intrinsic_name) {
            return Ok(rproto);
        }
    }
    Ok(default_proto)
}

/// ECMA-262 §7.3.14 `Construct(F, argumentsList, newTarget)`.
fn construct_with_new_target(
    vm: &mut Vm,
    target: Value,
    args: &[Value],
    new_target: Value,
) -> Result<Value, Value> {
    enter_proxy_depth(vm)?;
    let res = construct_with_new_target_inner(vm, target, args, new_target);
    leave_proxy_depth(vm);
    res
}

fn construct_with_new_target_inner(
    vm: &mut Vm,
    target: Value,
    args: &[Value],
    new_target: Value,
) -> Result<Value, Value> {
    let Some(toid) = target.as_obj_id() else {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Target is not a constructor",
        ));
    };

    // Unwrap realm-wrapped constructor closures so `Reflect.construct(other.ArrayBuffer, ..., C)`
    // runs the underlying native constructor with exact spec prototype-from-newTarget semantics!
    if let Some(orig_atom) = vm.interner.lookup(PROP_REALM_ORIG_CTOR) {
        if let Some(orig_ctor) = vm.heap.get_own_prop(toid, orig_atom) {
            if let Some(rid_atom) = vm.interner.lookup(PROP_REALM_ID) {
                if let Some(rid) = vm.heap.get_own_prop(toid, rid_atom).and_then(Value::as_int) {
                    let is_proxy_ctor = vm
                        .interner
                        .lookup(PROP_REALM_IS_PROXY)
                        .and_then(|a| vm.heap.get_own_prop(toid, a))
                        == Some(Value::TRUE);
                    if is_proxy_ctor {
                        let t = args.first().copied().unwrap_or(Value::UNDEFINED);
                        let h = args.get(1).copied().unwrap_or(Value::UNDEFINED);
                        return proxy_create(vm, t, h);
                    }
                    let effective_nt = if same_value(vm, target, new_target) {
                        target
                    } else {
                        new_target
                    };
                    return with_activated_realm(vm, rid as u32, |vm| {
                        construct_with_new_target_inner(vm, orig_ctor, args, effective_nt)
                    });
                }
            }
        }
    }

    let obj = vm.heap.objects[toid as usize];
    match obj.kind {
        ObjKind::Proxy => proxy_construct(vm, toid, args, new_target),
        ObjKind::BoundFn => {
            let bf = vm.heap.bound_fns[obj.extra as usize].clone();
            let mut combined = bf.bound_args;
            combined.extend_from_slice(args);
            let next_target = Value::from_obj_id(bf.target);
            let next_nt = if same_value(vm, target, new_target) {
                next_target
            } else {
                new_target
            };
            construct_with_new_target(vm, next_target, &combined, next_nt)
        }
        ObjKind::Closure => {
            let cid = obj.extra as usize;
            let cidx = vm.heap.closures[cid].chunk_idx as usize;
            let (is_bad, is_derived) = {
                let ch = &vm.program.chunks[cidx];
                (
                    ch.is_generator || ch.is_arrow || ch.is_async || ch.is_method,
                    ch.is_derived_ctor,
                )
            };
            if is_bad {
                return Err(throw_error_kind(
                    vm,
                    "TypeError",
                    "Value is not a constructor",
                ));
            }
            if is_derived {
                let prev_nt = vm.current_new_target;
                vm.current_new_target = new_target;
                let res = vm.call_closure_with_flags(toid, Value::EMPTY, args, FRAME_CONSTRUCT);
                vm.current_new_target = prev_nt;
                return res;
            }
            let proto =
                get_prototype_from_constructor(vm, new_target, "Object", vm.heap.object_proto)?;
            vm.heap.mark_as_proto(proto);
            let shape = vm.heap.shapes.root_for_proto(proto);
            let inst_oid = vm.heap.alloc_obj(shape, ObjKind::Plain, NO_EXTRA);
            let inst_val = Value::from_obj_id(inst_oid);
            let root_mark = vm.temp_roots.len();
            vm.temp_roots.push(inst_val);
            let prev_nt = vm.current_new_target;
            vm.current_new_target = new_target;
            let ret = vm.call_closure_with_flags(toid, inst_val, args, FRAME_CONSTRUCT);
            vm.current_new_target = prev_nt;
            vm.temp_roots.truncate(root_mark);
            let ret = ret?;
            if ret.is_obj() {
                Ok(ret)
            } else {
                Ok(inst_val)
            }
        }
        ObjKind::NativeFn => {
            let nf = vm.heap.native_fns[obj.extra as usize];
            let func = nf.func;
            if std::ptr::fn_addr_eq(func, proxy_ctor_fn as crate::heap::NativeFnPtr) {
                let t = args.first().copied().unwrap_or(Value::UNDEFINED);
                let h = args.get(1).copied().unwrap_or(Value::UNDEFINED);
                return proxy_create(vm, t, h);
            }
            if std::ptr::fn_addr_eq(func, weak_map_ctor_fn as crate::heap::NativeFnPtr) {
                let proto = get_prototype_from_constructor(
                    vm,
                    new_target,
                    "WeakMap",
                    vm.heap.weak_map_proto,
                )?;
                return weak_map_construct_with_proto(vm, proto, args);
            }
            if std::ptr::fn_addr_eq(func, weak_set_ctor_fn as crate::heap::NativeFnPtr) {
                let proto = get_prototype_from_constructor(
                    vm,
                    new_target,
                    "WeakSet",
                    vm.heap.weak_set_proto,
                )?;
                return weak_set_construct_with_proto(vm, proto, args);
            }
            if std::ptr::fn_addr_eq(func, weak_ref_ctor_fn as crate::heap::NativeFnPtr) {
                let proto = get_prototype_from_constructor(
                    vm,
                    new_target,
                    "WeakRef",
                    vm.heap.weak_ref_proto,
                )?;
                return weak_ref_construct_with_proto(vm, proto, args);
            }
            if let Some(bkind) = crate::typed_array::classify_binary_ctor(func) {
                return match bkind {
                    crate::typed_array::BinaryCtorKind::ArrayBuffer => {
                        let def_p = vm.heap.array_buffer_proto;
                        crate::typed_array::construct_ab_with_proto(vm, args, false, |vm| {
                            get_prototype_from_constructor(vm, new_target, "ArrayBuffer", def_p)
                        })
                    }
                    crate::typed_array::BinaryCtorKind::SharedArrayBuffer => {
                        let def_p = vm.heap.shared_array_buffer_proto;
                        crate::typed_array::construct_ab_with_proto(vm, args, true, |vm| {
                            get_prototype_from_constructor(
                                vm,
                                new_target,
                                "SharedArrayBuffer",
                                def_p,
                            )
                        })
                    }
                    crate::typed_array::BinaryCtorKind::DataView => {
                        let def_p = vm.heap.data_view_proto;
                        crate::typed_array::construct_dv_with_proto(vm, args, |vm| {
                            get_prototype_from_constructor(vm, new_target, "DataView", def_p)
                        })
                    }
                    crate::typed_array::BinaryCtorKind::TypedArray(ta_kind) => {
                        let def_p = vm.heap.typed_array_protos[ta_kind as usize];
                        let name = ta_kind.name();
                        crate::typed_array::construct_ta_with_proto(vm, args, ta_kind, |vm| {
                            get_prototype_from_constructor(vm, new_target, name, def_p)
                        })
                    }
                };
            }
            let ctor_name = vm.interner.resolve(nf.name).to_owned();
            if vm.heap.accessors.contains_key(&(toid, atoms::PROTOTYPE)) {
                let _ = crate::intl::try_materialize_lazy_proto(vm, toid);
            }
            let default_proto = vm
                .heap
                .get_own_prop(toid, atoms::PROTOTYPE)
                .and_then(Value::as_obj_id)
                .unwrap_or(vm.heap.object_proto);
            let custom_proto = if !same_value(vm, target, new_target) {
                Some(get_prototype_from_constructor(
                    vm,
                    new_target,
                    &ctor_name,
                    default_proto,
                )?)
            } else {
                None
            };
            let res = vm.construct_value(target, args)?;
            if !res.is_obj()
                && matches!(ctor_name.as_str(), "Boolean" | "Number" | "String")
            {
                let proto = custom_proto.unwrap_or(default_proto);
                let shape = vm.heap.shapes.root_for_proto(proto);
                let box_oid = vm.heap.alloc_obj(shape, ObjKind::Plain, NO_EXTRA);
                vm.heap.objects[box_oid as usize].flags |= FLAG_HAS_OWN_META;
                store_boxed_primitive_shared(vm, box_oid, res);
                if ctor_name == "String" {
                    if let Some(sid) = res.as_str_id() {
                        let u16_len = kodra_ast::wtf16::utf16_len(vm.heap.str_ref(sid));
                        vm.heap
                            .set_own_prop(box_oid, atoms::LENGTH, Value::from_int(u16_len as i32));
                        set_prop_attrs(vm, box_oid, atoms::LENGTH, false, false, false);
                    }
                }
                return Ok(Value::from_obj_id(box_oid));
            }
            if let (Some(res_oid), Some(p_oid)) = (res.as_obj_id(), custom_proto) {
                if p_oid != INVALID_OBJ && vm.heap.objects[res_oid as usize].kind != ObjKind::Proxy {
                    vm.heap.set_proto(res_oid, p_oid);
                    vm.note_proto_mutation(res_oid);
                }
                if vm.heap.objects[res_oid as usize].kind == ObjKind::Error {
                    if let Some(nt_oid) = new_target.as_obj_id() {
                        let eid = vm.heap.objects[res_oid as usize].extra as usize;
                        let (frames, trunc, omitted) = vm.capture_raw_stack_skipping(Some(nt_oid));
                        vm.heap.errors[eid].frames = frames;
                        vm.heap.errors[eid].frames_truncated = trunc;
                        vm.heap.errors[eid].omitted_frames = omitted;
                    }
                }
            }
            Ok(res)
        }
        _ => Err(throw_error_kind(vm, "TypeError", "Not a constructor")),
    }
}

// ============================================================================
// Proxy Core & All 13 Internal Methods (ECMA-262 §10.5)
// ============================================================================

#[inline(always)]
fn get_proxy_parts(vm: &mut Vm, proxy_oid: u32, trap_name: &str) -> Result<(u32, u32), Value> {
    let extra = unsafe { vm.heap.objects.get_unchecked(proxy_oid as usize).extra as usize };
    let p = unsafe { *vm.heap.proxies.get_unchecked(extra) };
    if p.revoked || p.target == INVALID_OBJ || p.handler == INVALID_OBJ {
        return Err(throw_proxy_revoked_err(vm, trap_name));
    }
    Ok((p.target, p.handler))
}

/// ECMA-262 §7.3.10 `GetMethod(handler, trapName)` with zero-alloc fast path for plain handlers.
#[inline(never)]
fn get_trap_atom(
    vm: &mut Vm,
    handler_oid: u32,
    trap_atom: Atom,
    trap_name: &str,
) -> Result<Option<Value>, Value> {
    let (h_kind, h_flags, h_shape) = {
        let h_obj = &vm.heap.objects[handler_oid as usize];
        (h_obj.kind, h_obj.flags, h_obj.shape)
    };
    if h_kind == ObjKind::Plain
        && ((h_flags & FLAG_HAS_OWN_META) == 0
            || !vm.heap.accessors.contains_key(&(handler_oid, trap_atom)))
    {
        if let Some(trap) = vm.heap.get_own_prop(handler_oid, trap_atom) {
            if trap.is_nullish() {
                return Ok(None);
            }
            if let Some(toid) = trap.as_obj_id() {
                if vm.heap.objects[toid as usize].kind == ObjKind::Closure {
                    return Ok(Some(trap));
                }
            }
            if !is_callable(vm, trap) {
                return Err(throw_proxy_trap_not_fn(vm, trap_name));
            }
            return Ok(Some(trap));
        }
        let h_proto = vm.heap.shapes.get(h_shape).proto;
        if h_proto == INVALID_OBJ {
            return Ok(None);
        }
        if h_proto == vm.heap.object_proto && vm.object_proto_lacks_proxy_traps() {
            return Ok(None);
        }
    }
    let key = vm.atom_to_str_val(trap_atom);
    let handler_val = Value::from_obj_id(handler_oid);
    let trap = obj_get(vm, handler_oid, key, handler_val)?;
    if trap.is_nullish() {
        return Ok(None);
    }
    if !is_callable(vm, trap) {
        return Err(throw_proxy_trap_not_fn(vm, trap_name));
    }
    Ok(Some(trap))
}

/// ECMA-262 §7.3.10 `GetMethod(handler, trapName)` (Proxy-aware when handler is itself a Proxy).
fn get_trap(vm: &mut Vm, handler_oid: u32, trap_name: &str) -> Result<Option<Value>, Value> {
    let atom = vm.interner.intern(trap_name);
    get_trap_atom(vm, handler_oid, atom, trap_name)
}

/// ECMA-262 §10.5.14 `ProxyCreate(target, handler)`.
fn proxy_create(vm: &mut Vm, target: Value, handler: Value) -> Result<Value, Value> {
    let Some(target_oid) = target.as_obj_id() else {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Cannot create proxy with a non-object as target",
        ));
    };
    let Some(handler_oid) = handler.as_obj_id() else {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Cannot create proxy with a non-object as handler",
        ));
    };
    let mut caps = 0i32;
    if is_callable(vm, target) {
        caps |= PROXY_CAP_CALLABLE;
    }
    if is_constructor(vm, target) {
        caps |= PROXY_CAP_CONSTRUCT;
    }
    let proxy_oid = vm.heap.alloc_proxy(target_oid, handler_oid);
    vm.heap.objects[proxy_oid as usize].inline_slots[0] = Value::from_int(caps);
    Ok(Value::from_obj_id(proxy_oid))
}

fn proxy_ctor_fn(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    if vm.current_new_target.is_undefined() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Constructor Proxy requires 'new'",
        ));
    }
    let target = args.first().copied().unwrap_or(Value::UNDEFINED);
    let handler = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    proxy_create(vm, target, handler)
}

fn proxy_revoke_inner(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(box_oid) = this.as_obj_id() else {
        return Ok(Value::UNDEFINED);
    };
    let a_p = vm.interner.intern("p");
    let Some(p_oid) = vm.heap.get_own_prop(box_oid, a_p).and_then(Value::as_obj_id) else {
        return Ok(Value::UNDEFINED);
    };
    // Clear box reference so GC can collect the proxy too if unreferenced elsewhere
    vm.heap.set_own_prop(box_oid, a_p, Value::UNDEFINED);
    if (p_oid as usize) < vm.heap.objects.len()
        && vm.heap.objects[p_oid as usize].kind == ObjKind::Proxy
    {
        let extra = vm.heap.objects[p_oid as usize].extra as usize;
        let pd = &mut vm.heap.proxies[extra];
        pd.revoked = true;
        pd.target = INVALID_OBJ;
        pd.handler = INVALID_OBJ;
    }
    Ok(Value::UNDEFINED)
}

fn proxy_revocable_fn(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let target = args.first().copied().unwrap_or(Value::UNDEFINED);
    let handler = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let proxy_val = proxy_create(vm, target, handler)?;

    let root_mark = vm.temp_roots.len();
    vm.temp_roots.push(proxy_val);

    let box_oid = vm.heap.alloc_plain_obj();
    let a_p = vm.interner.intern("p");
    vm.heap.set_own_prop(box_oid, a_p, proxy_val);

    let inner_fn = vm.heap.alloc_native_fn(atoms::EMPTY, proxy_revoke_inner);
    let revoke_oid = vm.heap.alloc_bound_fn(BoundFnData {
        target: inner_fn,
        bound_this: Value::from_obj_id(box_oid),
        bound_args: Vec::new(),
    });
    def_fn_meta(vm, revoke_oid, "", 0);

    let out_oid = vm.heap.alloc_plain_obj();
    let a_proxy = vm.interner.intern("proxy");
    let a_revoke = vm.interner.intern("revoke");
    vm.heap.set_own_prop(out_oid, a_proxy, proxy_val);
    vm.heap
        .set_own_prop(out_oid, a_revoke, Value::from_obj_id(revoke_oid));

    vm.temp_roots.truncate(root_mark);
    Ok(Value::from_obj_id(out_oid))
}

/// ECMA-262 §10.5.8 `Proxy.[[Get]](P, Receiver)`.
#[inline]
pub(crate) fn proxy_get(
    vm: &mut Vm,
    proxy_oid: u32,
    raw_key: Value,
    receiver: Value,
) -> Result<Value, Value> {
    let key = to_property_key(vm, raw_key)?;
    proxy_get_normalized(vm, proxy_oid, key, receiver)
}

/// Fast entry for `Op::GetProp` where `key` is already an interned String `Value` from `Atom`.
#[inline]
pub(crate) fn proxy_get_normalized(
    vm: &mut Vm,
    proxy_oid: u32,
    key: Value,
    receiver: Value,
) -> Result<Value, Value> {
    enter_proxy_depth(vm)?;
    let res = proxy_get_inner(vm, proxy_oid, key, receiver);
    leave_proxy_depth(vm);
    res
}

#[cold]
#[inline(never)]
fn proxy_get_check_invariants_slow(
    vm: &mut Vm,
    target: u32,
    key: Value,
    trap_res: Value,
    need_roots: bool,
) -> Result<Value, Value> {
    if need_roots {
        vm.temp_roots.push(trap_res);
    }
    let target_desc_val = obj_get_own_prop_desc(vm, target, key)?;
    if let Some(td) = parse_desc_from_val(vm, target_desc_val)? {
        if td.configurable == Some(false) {
            if td.is_data() && td.writable == Some(false) {
                if !same_value(vm, trap_res, td.value.unwrap_or(Value::UNDEFINED)) {
                    return Err(throw_error_kind(
                        vm,
                        "TypeError",
                        "'get' on proxy: property is a read-only and non-configurable data property on the proxy target but the proxy did not return its actual value",
                    ));
                }
            } else if td.is_accessor()
                && td.get.unwrap_or(Value::UNDEFINED).is_undefined()
                && !trap_res.is_undefined()
            {
                return Err(throw_error_kind(
                    vm,
                    "TypeError",
                    "'get' on proxy: property is a non-configurable accessor property without a getter on the proxy target and the proxy did not return undefined",
                ));
            }
        }
    }
    Ok(trap_res)
}

#[cold]
#[inline(never)]
fn proxy_get_trap_fallback(
    vm: &mut Vm,
    target: u32,
    handler: u32,
    key: Value,
    receiver: Value,
) -> Result<Option<Value>, Value> {
    let _ = (target, key, receiver);
    get_trap_atom(vm, handler, atoms::GET, "get")
}

#[cold]
#[inline(never)]
fn proxy_set_trap_fallback(
    vm: &mut Vm,
    target: u32,
    handler: u32,
    key: Value,
    receiver: Value,
) -> Result<Option<Value>, Value> {
    let _ = (target, key, receiver);
    get_trap_atom(vm, handler, atoms::SET_FN, "set")
}

fn proxy_get_inner(
    vm: &mut Vm,
    proxy_oid: u32,
    key: Value,
    receiver: Value,
) -> Result<Value, Value> {
    let (target, handler) = get_proxy_parts(vm, proxy_oid, "get")?;
    let need_roots = vm.jit_depth == 0;
    let root_mark = vm.temp_roots.len();
    if need_roots {
        vm.temp_roots.extend_from_slice(&[
            key,
            receiver,
            Value::from_obj_id(target),
            Value::from_obj_id(handler),
        ]);
    }
    // Single-pass trap lookup: returns `Ok((Some(trap), closure_oid_or_invalid))` to avoid redundant
    // `objects[toid].kind == ObjKind::Closure` lookup on hot Proxy `get` traps!
    let trap_opt: Result<(Option<Value>, u32), Value> =
        if let Some((g_slot, _, _)) = lookup_plain_handler_cache(vm, handler) {
            if g_slot == u16::MAX {
                Ok((None, INVALID_OBJ))
            } else {
                let slot = g_slot as usize;
                let t = if slot < INLINE_SLOTS {
                    unsafe { vm.heap.objects.get_unchecked(handler as usize).inline_slots[slot] }
                } else {
                    vm.heap.get_slot(handler, g_slot)
                };
                if t.is_nullish() {
                    Ok((None, INVALID_OBJ))
                } else if let Some(toid) = t.as_obj_id() {
                    if unsafe { vm.heap.objects.get_unchecked(toid as usize).kind }
                        == ObjKind::Closure
                    {
                        Ok((Some(t), toid))
                    } else if is_callable(vm, t) {
                        Ok((Some(t), INVALID_OBJ))
                    } else {
                        Err(throw_proxy_trap_not_fn(vm, "get"))
                    }
                } else {
                    Err(throw_proxy_trap_not_fn(vm, "get"))
                }
            }
        } else {
            proxy_get_trap_fallback(vm, target, handler, key, receiver).map(|opt| (opt, INVALID_OBJ))
        };
    let res = match trap_opt {
        Err(e) => Err(e),
        Ok((None, _)) => obj_get(vm, target, key, receiver),
        Ok((Some(trap), closure_oid)) => {
            let trap_args = [Value::from_obj_id(target), key, receiver];
            let call_res = if closure_oid != INVALID_OBJ {
                vm.call_closure_fast(closure_oid, Value::from_obj_id(handler), &trap_args)
            } else if let Some(toid) = trap.as_obj_id() {
                if unsafe { vm.heap.objects.get_unchecked(toid as usize).kind } == ObjKind::Closure
                {
                    vm.call_closure_fast(toid, Value::from_obj_id(handler), &trap_args)
                } else {
                    vm.call_value(trap, Value::from_obj_id(handler), &trap_args)
                }
            } else {
                vm.call_value(trap, Value::from_obj_id(handler), &trap_args)
            };
            match call_res {
                Err(e) => Err(e),
                Ok(trap_res) => {
                    let t_obj = unsafe { vm.heap.objects.get_unchecked(target as usize) };
                    if t_obj.kind == ObjKind::Plain
                        && (t_obj.flags & (FLAG_HAS_OWN_META | FLAG_SEALED | FLAG_FROZEN)) == 0
                    {
                        Ok(trap_res)
                    } else {
                        proxy_get_check_invariants_slow(vm, target, key, trap_res, need_roots)
                    }
                }
            }
        }
    };
    if need_roots {
        vm.temp_roots.truncate(root_mark);
    }
    res
}

/// ECMA-262 §10.5.9 `Proxy.[[Set]](P, V, Receiver)`.
#[inline]
pub(crate) fn proxy_set(
    vm: &mut Vm,
    proxy_oid: u32,
    raw_key: Value,
    val: Value,
    receiver: Value,
) -> Result<bool, Value> {
    let key = to_property_key(vm, raw_key)?;
    proxy_set_normalized(vm, proxy_oid, key, val, receiver)
}

/// Fast entry for `Op::SetProp` where `key` is already an interned String `Value` from `Atom`.
#[inline]
pub(crate) fn proxy_set_normalized(
    vm: &mut Vm,
    proxy_oid: u32,
    key: Value,
    val: Value,
    receiver: Value,
) -> Result<bool, Value> {
    enter_proxy_depth(vm)?;
    let res = proxy_set_inner(vm, proxy_oid, key, val, receiver);
    leave_proxy_depth(vm);
    res
}

#[cold]
#[inline(never)]
fn proxy_set_check_invariants_slow(
    vm: &mut Vm,
    target: u32,
    key: Value,
    val: Value,
) -> Result<bool, Value> {
    let target_desc_val = obj_get_own_prop_desc(vm, target, key)?;
    if let Some(td) = parse_desc_from_val(vm, target_desc_val)? {
        if td.configurable == Some(false) {
            if td.is_data() && td.writable == Some(false) {
                if !same_value(vm, val, td.value.unwrap_or(Value::UNDEFINED)) {
                    return Err(throw_error_kind(
                        vm,
                        "TypeError",
                        "'set' on proxy: trap returned truish for property which exists in the proxy target as a non-configurable and non-writable data property with a different value",
                    ));
                }
            } else if td.is_accessor() && td.set.unwrap_or(Value::UNDEFINED).is_undefined() {
                return Err(throw_error_kind(
                    vm,
                    "TypeError",
                    "'set' on proxy: trap returned truish for property which exists in the proxy target as a non-configurable and non-writable accessor property without a setter",
                ));
            }
        }
    }
    Ok(true)
}

fn proxy_set_inner(
    vm: &mut Vm,
    proxy_oid: u32,
    key: Value,
    val: Value,
    receiver: Value,
) -> Result<bool, Value> {
    let (target, handler) = get_proxy_parts(vm, proxy_oid, "set")?;
    let need_roots = vm.jit_depth == 0;
    let root_mark = vm.temp_roots.len();
    if need_roots {
        vm.temp_roots.extend_from_slice(&[
            key,
            val,
            receiver,
            Value::from_obj_id(target),
            Value::from_obj_id(handler),
        ]);
    }
    let trap_opt: Result<(Option<Value>, u32), Value> =
        if let Some((_, s_slot, _)) = lookup_plain_handler_cache(vm, handler) {
            if s_slot == u16::MAX {
                Ok((None, INVALID_OBJ))
            } else {
                let slot = s_slot as usize;
                let t = if slot < INLINE_SLOTS {
                    unsafe { vm.heap.objects.get_unchecked(handler as usize).inline_slots[slot] }
                } else {
                    vm.heap.get_slot(handler, s_slot)
                };
                if t.is_nullish() {
                    Ok((None, INVALID_OBJ))
                } else if let Some(toid) = t.as_obj_id() {
                    if unsafe { vm.heap.objects.get_unchecked(toid as usize).kind }
                        == ObjKind::Closure
                    {
                        Ok((Some(t), toid))
                    } else if is_callable(vm, t) {
                        Ok((Some(t), INVALID_OBJ))
                    } else {
                        Err(throw_proxy_trap_not_fn(vm, "set"))
                    }
                } else {
                    Err(throw_proxy_trap_not_fn(vm, "set"))
                }
            }
        } else {
            proxy_set_trap_fallback(vm, target, handler, key, receiver).map(|opt| (opt, INVALID_OBJ))
        };
    let res = match trap_opt {
        Err(e) => Err(e),
        Ok((None, _)) => obj_set(vm, target, key, val, receiver),
        Ok((Some(trap), closure_oid)) => {
            let trap_args = [Value::from_obj_id(target), key, val, receiver];
            let call_res = if closure_oid != INVALID_OBJ {
                vm.call_closure_fast(closure_oid, Value::from_obj_id(handler), &trap_args)
            } else if let Some(toid) = trap.as_obj_id() {
                if unsafe { vm.heap.objects.get_unchecked(toid as usize).kind } == ObjKind::Closure
                {
                    vm.call_closure_fast(toid, Value::from_obj_id(handler), &trap_args)
                } else {
                    vm.call_value(trap, Value::from_obj_id(handler), &trap_args)
                }
            } else {
                vm.call_value(trap, Value::from_obj_id(handler), &trap_args)
            };
            match call_res {
                Err(e) => Err(e),
                Ok(trap_res) => {
                    let truthy = if trap_res == Value::TRUE {
                        true
                    } else if trap_res == Value::FALSE {
                        false
                    } else {
                        vm.is_truthy(trap_res)
                    };
                    if !truthy {
                        Ok(false)
                    } else {
                        let t_obj = unsafe { vm.heap.objects.get_unchecked(target as usize) };
                        if t_obj.kind == ObjKind::Plain
                            && (t_obj.flags & (FLAG_HAS_OWN_META | FLAG_SEALED | FLAG_FROZEN)) == 0
                        {
                            Ok(true)
                        } else {
                            proxy_set_check_invariants_slow(vm, target, key, val)
                        }
                    }
                }
            }
        }
    };
    if need_roots {
        vm.temp_roots.truncate(root_mark);
    }
    res
}

/// ECMA-262 §10.5.7 `Proxy.[[HasProperty]](P)`.
pub(crate) fn proxy_has(vm: &mut Vm, proxy_oid: u32, raw_key: Value) -> Result<bool, Value> {
    enter_proxy_depth(vm)?;
    let res = proxy_has_inner(vm, proxy_oid, raw_key);
    leave_proxy_depth(vm);
    res
}

fn proxy_has_inner(vm: &mut Vm, proxy_oid: u32, raw_key: Value) -> Result<bool, Value> {
    let key = to_property_key(vm, raw_key)?;
    let (target, handler) = get_proxy_parts(vm, proxy_oid, "has")?;
    let root_mark = vm.temp_roots.len();
    vm.temp_roots.extend_from_slice(&[
        key,
        Value::from_obj_id(target),
        Value::from_obj_id(handler),
    ]);
    let res = (|| {
        let Some(trap) = get_trap_atom(vm, handler, atoms::HAS, "has")? else {
            return obj_has_prop(vm, target, key);
        };
        let trap_res = vm.call_value(
            trap,
            Value::from_obj_id(handler),
            &[Value::from_obj_id(target), key],
        )?;
        let bool_res = vm.is_truthy(trap_res);
        if !bool_res {
            let t_obj = vm.heap.objects[target as usize];
            if t_obj.kind == ObjKind::Plain
                && (t_obj.flags & (FLAG_HAS_OWN_META | FLAG_SEALED | FLAG_FROZEN | FLAG_NON_EXTENSIBLE)) == 0
            {
                return Ok(false);
            }
            let target_desc_val = obj_get_own_prop_desc(vm, target, key)?;
            if let Some(td) = parse_desc_from_val(vm, target_desc_val)? {
                if td.configurable == Some(false) {
                    return Err(throw_error_kind(
                        vm,
                        "TypeError",
                        "'has' on proxy: trap returned falsish for property which exists in the proxy target as non-configurable",
                    ));
                }
                if !obj_is_extensible(vm, target)? {
                    return Err(throw_error_kind(
                        vm,
                        "TypeError",
                        "'has' on proxy: trap returned falsish for property but the proxy target is not extensible",
                    ));
                }
            }
        }
        Ok(bool_res)
    })();
    vm.temp_roots.truncate(root_mark);
    res
}

/// ECMA-262 §10.5.10 `Proxy.[[Delete]](P)`.
pub(crate) fn proxy_delete(vm: &mut Vm, proxy_oid: u32, raw_key: Value) -> Result<bool, Value> {
    enter_proxy_depth(vm)?;
    let res = proxy_delete_inner(vm, proxy_oid, raw_key);
    leave_proxy_depth(vm);
    res
}

fn proxy_delete_inner(vm: &mut Vm, proxy_oid: u32, raw_key: Value) -> Result<bool, Value> {
    let key = to_property_key(vm, raw_key)?;
    let (target, handler) = get_proxy_parts(vm, proxy_oid, "deleteProperty")?;
    let root_mark = vm.temp_roots.len();
    vm.temp_roots.extend_from_slice(&[
        key,
        Value::from_obj_id(target),
        Value::from_obj_id(handler),
    ]);
    let res = (|| {
        let Some(trap) = get_trap(vm, handler, "deleteProperty")? else {
            return obj_delete(vm, target, key);
        };
        let trap_res = vm.call_value(
            trap,
            Value::from_obj_id(handler),
            &[Value::from_obj_id(target), key],
        )?;
        if !vm.is_truthy(trap_res) {
            return Ok(false);
        }
        let t_obj = vm.heap.objects[target as usize];
        if t_obj.kind == ObjKind::Plain
            && (t_obj.flags & (FLAG_HAS_OWN_META | FLAG_SEALED | FLAG_FROZEN | FLAG_NON_EXTENSIBLE)) == 0
        {
            return Ok(true);
        }
        let target_desc_val = obj_get_own_prop_desc(vm, target, key)?;
        if let Some(td) = parse_desc_from_val(vm, target_desc_val)? {
            if td.configurable == Some(false) {
                return Err(throw_error_kind(
                    vm,
                    "TypeError",
                    "'deleteProperty' on proxy: trap returned truish for property which is non-configurable in the proxy target",
                ));
            }
            if !obj_is_extensible(vm, target)? {
                return Err(throw_error_kind(
                    vm,
                    "TypeError",
                    "'deleteProperty' on proxy: trap returned truish for property but the proxy target is non-extensible",
                ));
            }
        }
        Ok(true)
    })();
    vm.temp_roots.truncate(root_mark);
    res
}

/// ECMA-262 §10.5.12 `Proxy.[[Call]](thisArgument, argumentsList)`.
pub(crate) fn proxy_apply(
    vm: &mut Vm,
    proxy_oid: u32,
    this_arg: Value,
    args: &[Value],
) -> Result<Value, Value> {
    enter_proxy_depth(vm)?;
    let res = proxy_apply_inner(vm, proxy_oid, this_arg, args);
    leave_proxy_depth(vm);
    res
}

fn proxy_apply_inner(
    vm: &mut Vm,
    proxy_oid: u32,
    this_arg: Value,
    args: &[Value],
) -> Result<Value, Value> {
    if !proxy_is_callable(vm, proxy_oid) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Proxy target is not a function",
        ));
    }
    let (target, handler) = get_proxy_parts(vm, proxy_oid, "apply")?;
    let root_mark = vm.temp_roots.len();
    vm.temp_roots.extend_from_slice(&[
        this_arg,
        Value::from_obj_id(target),
        Value::from_obj_id(handler),
    ]);
    vm.temp_roots.extend_from_slice(args);
    let res = (|| {
        let Some(trap) = get_trap_atom(vm, handler, atoms::APPLY, "apply")? else {
            return vm.call_value(Value::from_obj_id(target), this_arg, args);
        };
        let arg_array = Value::from_obj_id(vm.heap.alloc_array(args.to_vec()));
        vm.temp_roots.push(arg_array);
        vm.call_value(
            trap,
            Value::from_obj_id(handler),
            &[Value::from_obj_id(target), this_arg, arg_array],
        )
    })();
    vm.temp_roots.truncate(root_mark);
    res
}

/// ECMA-262 §10.5.13 `Proxy.[[Construct]](argumentsList, newTarget)`.
pub(crate) fn proxy_construct(
    vm: &mut Vm,
    proxy_oid: u32,
    args: &[Value],
    new_target: Value,
) -> Result<Value, Value> {
    enter_proxy_depth(vm)?;
    let res = proxy_construct_inner(vm, proxy_oid, args, new_target);
    leave_proxy_depth(vm);
    res
}

fn proxy_construct_inner(
    vm: &mut Vm,
    proxy_oid: u32,
    args: &[Value],
    new_target: Value,
) -> Result<Value, Value> {
    if !proxy_is_constructor(vm, proxy_oid) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Proxy target is not a constructor",
        ));
    }
    let (target, handler) = get_proxy_parts(vm, proxy_oid, "construct")?;
    let root_mark = vm.temp_roots.len();
    vm.temp_roots.extend_from_slice(&[
        new_target,
        Value::from_obj_id(target),
        Value::from_obj_id(handler),
    ]);
    vm.temp_roots.extend_from_slice(args);
    let res = (|| {
        let Some(trap) = get_trap(vm, handler, "construct")? else {
            return construct_with_new_target(vm, Value::from_obj_id(target), args, new_target);
        };
        let arg_array = Value::from_obj_id(vm.heap.alloc_array(args.to_vec()));
        vm.temp_roots.push(arg_array);
        let new_obj = vm.call_value(
            trap,
            Value::from_obj_id(handler),
            &[Value::from_obj_id(target), arg_array, new_target],
        )?;
        if !new_obj.is_obj() {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                "'construct' on proxy: trap returned non-object",
            ));
        }
        Ok(new_obj)
    })();
    vm.temp_roots.truncate(root_mark);
    res
}

/// ECMA-262 §10.5.11 `Proxy.[[OwnPropertyKeys]]()`.
pub(crate) fn proxy_own_keys(vm: &mut Vm, proxy_oid: u32) -> Result<Vec<Value>, Value> {
    enter_proxy_depth(vm)?;
    let res = proxy_own_keys_inner(vm, proxy_oid);
    leave_proxy_depth(vm);
    res
}

fn proxy_own_keys_inner(vm: &mut Vm, proxy_oid: u32) -> Result<Vec<Value>, Value> {
    let (target, handler) = get_proxy_parts(vm, proxy_oid, "ownKeys")?;
    let root_mark = vm.temp_roots.len();
    vm.temp_roots
        .extend_from_slice(&[Value::from_obj_id(target), Value::from_obj_id(handler)]);
    let res = (|| {
        let Some(trap) = get_trap(vm, handler, "ownKeys")? else {
            return obj_own_keys(vm, target);
        };
        let trap_result_array =
            vm.call_value(trap, Value::from_obj_id(handler), &[Value::from_obj_id(target)])?;
        let trap_result = create_list_from_array_like(vm, trap_result_array, true)?;
        vm.temp_roots.extend_from_slice(&trap_result);

        // Step 9: Check for duplicate entries in trap_result
        let mut unchecked_keys: FxHashSet<Atom> =
            FxHashSet::with_capacity_and_hasher(trap_result.len(), Default::default());
        for &k in &trap_result {
            let atom = prop_key_val_to_atom(vm, k);
            if !unchecked_keys.insert(atom) {
                return Err(throw_error_kind(
                    vm,
                    "TypeError",
                    "'ownKeys' on proxy: trap returned duplicate entries",
                ));
            }
        }

        let extensible_target = obj_is_extensible(vm, target)?;
        let target_keys = obj_own_keys(vm, target)?;
        vm.temp_roots.extend_from_slice(&target_keys);

        let mut target_configurable_keys: Vec<Atom> = Vec::new();
        let mut target_nonconfigurable_keys: Vec<Atom> = Vec::new();
        for &tk in &target_keys {
            let desc_val = obj_get_own_prop_desc(vm, target, tk)?;
            let atom = prop_key_val_to_atom(vm, tk);
            if let Some(td) = parse_desc_from_val(vm, desc_val)? {
                if td.configurable == Some(false) {
                    target_nonconfigurable_keys.push(atom);
                } else {
                    target_configurable_keys.push(atom);
                }
            } else {
                target_configurable_keys.push(atom);
            }
        }

        if extensible_target && target_nonconfigurable_keys.is_empty() {
            return Ok(trap_result);
        }

        for atom in target_nonconfigurable_keys {
            if !unchecked_keys.remove(&atom) {
                return Err(throw_error_kind(
                    vm,
                    "TypeError",
                    "'ownKeys' on proxy: trap result did not include non-configurable property",
                ));
            }
        }

        if extensible_target {
            return Ok(trap_result);
        }

        for atom in target_configurable_keys {
            if !unchecked_keys.remove(&atom) {
                return Err(throw_error_kind(
                    vm,
                    "TypeError",
                    "'ownKeys' on proxy: trap result did not include property of non-extensible target",
                ));
            }
        }

        if !unchecked_keys.is_empty() {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                "'ownKeys' on proxy: trap returned extra keys but proxy target is non-extensible",
            ));
        }

        Ok(trap_result)
    })();
    vm.temp_roots.truncate(root_mark);
    res
}

/// ECMA-262 §10.5.5 `Proxy.[[GetOwnProperty]](P)`.
pub(crate) fn proxy_get_own_prop_desc(
    vm: &mut Vm,
    proxy_oid: u32,
    raw_key: Value,
) -> Result<Value, Value> {
    enter_proxy_depth(vm)?;
    let res = proxy_get_own_prop_desc_inner(vm, proxy_oid, raw_key);
    leave_proxy_depth(vm);
    res
}

fn proxy_get_own_prop_desc_inner(
    vm: &mut Vm,
    proxy_oid: u32,
    raw_key: Value,
) -> Result<Value, Value> {
    let key = to_property_key(vm, raw_key)?;
    let (target, handler) = get_proxy_parts(vm, proxy_oid, "getOwnPropertyDescriptor")?;
    let root_mark = vm.temp_roots.len();
    vm.temp_roots.extend_from_slice(&[
        key,
        Value::from_obj_id(target),
        Value::from_obj_id(handler),
    ]);
    let res = (|| {
        let a_gopd = vm.atom_get_own_prop_desc;
        let Some(trap) = get_trap_atom(vm, handler, a_gopd, "getOwnPropertyDescriptor")? else {
            return obj_get_own_prop_desc(vm, target, key);
        };
        let trap_result_obj = vm.call_value(
            trap,
            Value::from_obj_id(handler),
            &[Value::from_obj_id(target), key],
        )?;
        vm.temp_roots.push(trap_result_obj);
        if !trap_result_obj.is_obj() && !trap_result_obj.is_undefined() {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                "'getOwnPropertyDescriptor' on proxy: trap returned neither object nor undefined",
            ));
        }
        let target_desc_val = obj_get_own_prop_desc(vm, target, key)?;
        let target_desc = parse_desc_from_val(vm, target_desc_val)?;
        if trap_result_obj.is_undefined() {
            if let Some(td) = target_desc {
                if td.configurable == Some(false) {
                    return Err(throw_error_kind(
                        vm,
                        "TypeError",
                        "'getOwnPropertyDescriptor' on proxy: trap returned undefined for non-configurable property",
                    ));
                }
                if !obj_is_extensible(vm, target)? {
                    return Err(throw_error_kind(
                        vm,
                        "TypeError",
                        "'getOwnPropertyDescriptor' on proxy: trap returned undefined for property of non-extensible target",
                    ));
                }
            }
            return Ok(Value::UNDEFINED);
        }
        let extensible_target = obj_is_extensible(vm, target)?;
        let mut result_desc = to_property_descriptor(vm, trap_result_obj)?;
        complete_property_descriptor(&mut result_desc);
        if !is_compatible_property_descriptor(vm, extensible_target, result_desc, target_desc) {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                "'getOwnPropertyDescriptor' on proxy: trap returned descriptor that is incompatible with target property",
            ));
        }
        if result_desc.configurable == Some(false) {
            let Some(td) = target_desc else {
                return Err(throw_error_kind(
                    vm,
                    "TypeError",
                    "'getOwnPropertyDescriptor' on proxy: trap reported non-configurability for non-existent property",
                ));
            };
            if td.configurable == Some(true) {
                return Err(throw_error_kind(
                    vm,
                    "TypeError",
                    "'getOwnPropertyDescriptor' on proxy: trap reported non-configurability for configurable target property",
                ));
            }
            if result_desc.writable == Some(false) && td.writable == Some(true) {
                return Err(throw_error_kind(
                    vm,
                    "TypeError",
                    "'getOwnPropertyDescriptor' on proxy: trap reported non-configurable non-writable for writable target property",
                ));
            }
        }
        Ok(from_property_descriptor(vm, result_desc))
    })();
    vm.temp_roots.truncate(root_mark);
    res
}

/// ECMA-262 §10.5.6 `Proxy.[[DefineOwnProperty]](P, Desc)`.
pub(crate) fn proxy_define_prop(
    vm: &mut Vm,
    proxy_oid: u32,
    raw_key: Value,
    raw_desc: Value,
) -> Result<bool, Value> {
    let key = to_property_key(vm, raw_key)?;
    let desc = to_property_descriptor(vm, raw_desc)?;
    proxy_define_prop_parsed(vm, proxy_oid, key, desc)
}

fn proxy_define_prop_parsed(
    vm: &mut Vm,
    proxy_oid: u32,
    key: Value,
    desc: PropDesc,
) -> Result<bool, Value> {
    enter_proxy_depth(vm)?;
    let res = proxy_define_prop_parsed_inner(vm, proxy_oid, key, desc);
    leave_proxy_depth(vm);
    res
}

fn proxy_define_prop_parsed_inner(
    vm: &mut Vm,
    proxy_oid: u32,
    key: Value,
    desc: PropDesc,
) -> Result<bool, Value> {
    let (target, handler) = get_proxy_parts(vm, proxy_oid, "defineProperty")?;
    let root_mark = vm.temp_roots.len();
    vm.temp_roots.extend_from_slice(&[
        key,
        Value::from_obj_id(target),
        Value::from_obj_id(handler),
    ]);
    if let Some(v) = desc.value {
        vm.temp_roots.push(v);
    }
    if let Some(g) = desc.get {
        vm.temp_roots.push(g);
    }
    if let Some(s) = desc.set {
        vm.temp_roots.push(s);
    }
    let res = (|| {
        let Some(trap) = get_trap_atom(vm, handler, atoms::DEFINE_PROPERTY, "defineProperty")?
        else {
            return obj_define_own_prop_parsed(vm, target, key, desc);
        };
        let desc_obj = from_property_descriptor(vm, desc);
        vm.temp_roots.push(desc_obj);
        let trap_res = vm.call_value(
            trap,
            Value::from_obj_id(handler),
            &[Value::from_obj_id(target), key, desc_obj],
        )?;
        if !vm.is_truthy(trap_res) {
            return Ok(false);
        }
        let target_desc_val = obj_get_own_prop_desc(vm, target, key)?;
        let target_desc = parse_desc_from_val(vm, target_desc_val)?;
        let extensible_target = obj_is_extensible(vm, target)?;
        let setting_config_false = desc.configurable == Some(false);

        if let Some(td) = target_desc {
            if !is_compatible_property_descriptor(vm, extensible_target, desc, Some(td)) {
                return Err(throw_error_kind(
                    vm,
                    "TypeError",
                    "'defineProperty' on proxy: trap returned truish for adding property that is incompatible with the existing property in the proxy target",
                ));
            }
            if setting_config_false && td.configurable == Some(true) {
                return Err(throw_error_kind(
                    vm,
                    "TypeError",
                    "'defineProperty' on proxy: trap returned truish for defining non-configurable property which is configurable in the proxy target",
                ));
            }
            if td.is_data()
                && td.configurable == Some(false)
                && td.writable == Some(true)
                && desc.writable == Some(false)
            {
                return Err(throw_error_kind(
                    vm,
                    "TypeError",
                    "'defineProperty' on proxy: trap returned truish for defining non-writable property which is writable in the proxy target",
                ));
            }
        } else {
            if !extensible_target {
                return Err(throw_error_kind(
                    vm,
                    "TypeError",
                    "'defineProperty' on proxy: trap returned truish for adding property to non-extensible proxy target",
                ));
            }
            if setting_config_false {
                return Err(throw_error_kind(
                    vm,
                    "TypeError",
                    "'defineProperty' on proxy: trap returned truish for defining non-configurable property which is non-existent in the proxy target",
                ));
            }
        }
        Ok(true)
    })();
    vm.temp_roots.truncate(root_mark);
    res
}

/// ECMA-262 §10.5.1 `Proxy.[[GetPrototypeOf]]()`.
pub(crate) fn proxy_get_proto(vm: &mut Vm, proxy_oid: u32) -> Result<Value, Value> {
    enter_proxy_depth(vm)?;
    let res = proxy_get_proto_inner(vm, proxy_oid);
    leave_proxy_depth(vm);
    res
}

fn proxy_get_proto_inner(vm: &mut Vm, proxy_oid: u32) -> Result<Value, Value> {
    let (target, handler) = get_proxy_parts(vm, proxy_oid, "getPrototypeOf")?;
    let root_mark = vm.temp_roots.len();
    vm.temp_roots
        .extend_from_slice(&[Value::from_obj_id(target), Value::from_obj_id(handler)]);
    let res = (|| {
        let Some(trap) = get_trap(vm, handler, "getPrototypeOf")? else {
            return obj_get_proto(vm, target);
        };
        let handler_proto =
            vm.call_value(trap, Value::from_obj_id(handler), &[Value::from_obj_id(target)])?;
        vm.temp_roots.push(handler_proto);
        if !handler_proto.is_obj() && !handler_proto.is_null() {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                "'getPrototypeOf' on proxy: trap returned neither object nor null",
            ));
        }
        if obj_is_extensible(vm, target)? {
            return Ok(handler_proto);
        }
        let target_proto = obj_get_proto(vm, target)?;
        if !same_value(vm, handler_proto, target_proto) {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                "'getPrototypeOf' on proxy: proxy target is non-extensible but the trap did not return its actual prototype",
            ));
        }
        Ok(handler_proto)
    })();
    vm.temp_roots.truncate(root_mark);
    res
}

/// ECMA-262 §10.5.2 `Proxy.[[SetPrototypeOf]](V)`.
pub(crate) fn proxy_set_proto(vm: &mut Vm, proxy_oid: u32, proto: Value) -> Result<bool, Value> {
    enter_proxy_depth(vm)?;
    let res = proxy_set_proto_inner(vm, proxy_oid, proto);
    leave_proxy_depth(vm);
    res
}

fn proxy_set_proto_inner(vm: &mut Vm, proxy_oid: u32, proto: Value) -> Result<bool, Value> {
    if !proto.is_obj() && !proto.is_null() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Object prototype may only be an Object or null",
        ));
    }
    let (target, handler) = get_proxy_parts(vm, proxy_oid, "setPrototypeOf")?;
    let root_mark = vm.temp_roots.len();
    vm.temp_roots.extend_from_slice(&[
        proto,
        Value::from_obj_id(target),
        Value::from_obj_id(handler),
    ]);
    let res = (|| {
        let Some(trap) = get_trap(vm, handler, "setPrototypeOf")? else {
            return obj_set_proto(vm, target, proto);
        };
        let trap_res = vm.call_value(
            trap,
            Value::from_obj_id(handler),
            &[Value::from_obj_id(target), proto],
        )?;
        if !vm.is_truthy(trap_res) {
            return Ok(false);
        }
        if obj_is_extensible(vm, target)? {
            return Ok(true);
        }
        let target_proto = obj_get_proto(vm, target)?;
        if !same_value(vm, proto, target_proto) {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                "'setPrototypeOf' on proxy: trap returned truish for setting a new prototype on the non-extensible proxy target",
            ));
        }
        Ok(true)
    })();
    vm.temp_roots.truncate(root_mark);
    res
}

/// ECMA-262 §10.5.3 `Proxy.[[IsExtensible]]()`.
pub(crate) fn proxy_is_extensible(vm: &mut Vm, proxy_oid: u32) -> Result<bool, Value> {
    enter_proxy_depth(vm)?;
    let res = proxy_is_extensible_inner(vm, proxy_oid);
    leave_proxy_depth(vm);
    res
}

fn proxy_is_extensible_inner(vm: &mut Vm, proxy_oid: u32) -> Result<bool, Value> {
    let (target, handler) = get_proxy_parts(vm, proxy_oid, "isExtensible")?;
    let root_mark = vm.temp_roots.len();
    vm.temp_roots
        .extend_from_slice(&[Value::from_obj_id(target), Value::from_obj_id(handler)]);
    let res = (|| {
        let Some(trap) = get_trap(vm, handler, "isExtensible")? else {
            return obj_is_extensible(vm, target);
        };
        let trap_res =
            vm.call_value(trap, Value::from_obj_id(handler), &[Value::from_obj_id(target)])?;
        let bool_res = vm.is_truthy(trap_res);
        let target_res = obj_is_extensible(vm, target)?;
        if bool_res != target_res {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                "'isExtensible' on proxy: trap result does not reflect extensibility of proxy target",
            ));
        }
        Ok(bool_res)
    })();
    vm.temp_roots.truncate(root_mark);
    res
}

/// ECMA-262 §10.5.4 `Proxy.[[PreventExtensions]]()`.
pub(crate) fn proxy_prevent_extensions(vm: &mut Vm, proxy_oid: u32) -> Result<bool, Value> {
    enter_proxy_depth(vm)?;
    let res = proxy_prevent_extensions_inner(vm, proxy_oid);
    leave_proxy_depth(vm);
    res
}

fn proxy_prevent_extensions_inner(vm: &mut Vm, proxy_oid: u32) -> Result<bool, Value> {
    let (target, handler) = get_proxy_parts(vm, proxy_oid, "preventExtensions")?;
    let root_mark = vm.temp_roots.len();
    vm.temp_roots
        .extend_from_slice(&[Value::from_obj_id(target), Value::from_obj_id(handler)]);
    let res = (|| {
        let Some(trap) = get_trap(vm, handler, "preventExtensions")? else {
            return obj_prevent_extensions(vm, target);
        };
        let trap_res =
            vm.call_value(trap, Value::from_obj_id(handler), &[Value::from_obj_id(target)])?;
        let bool_res = vm.is_truthy(trap_res);
        if bool_res && obj_is_extensible(vm, target)? {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                "'preventExtensions' on proxy: trap returned truish but the proxy target is extensible",
            ));
        }
        Ok(bool_res)
    })();
    vm.temp_roots.truncate(root_mark);
    res
}

pub(crate) fn proxy_is_callable(vm: &Vm, proxy_oid: u32) -> bool {
    let obj = &vm.heap.objects[proxy_oid as usize];
    if let Some(caps) = obj.inline_slots[0].as_int() {
        return (caps & PROXY_CAP_CALLABLE) != 0;
    }
    let extra = obj.extra as usize;
    let p = &vm.heap.proxies[extra];
    if p.revoked || p.target == INVALID_OBJ {
        return false;
    }
    let t = &vm.heap.objects[p.target as usize];
    matches!(t.kind, ObjKind::Closure | ObjKind::NativeFn | ObjKind::BoundFn)
        || (t.kind == ObjKind::Proxy && proxy_is_callable(vm, p.target))
}

pub(crate) fn proxy_is_array(vm: &mut Vm, proxy_oid: u32) -> Result<bool, Value> {
    enter_proxy_depth(vm)?;
    let res = proxy_is_array_inner(vm, proxy_oid);
    leave_proxy_depth(vm);
    res
}

fn proxy_is_array_inner(vm: &mut Vm, proxy_oid: u32) -> Result<bool, Value> {
    let extra = vm.heap.objects[proxy_oid as usize].extra as usize;
    let p = vm.heap.proxies[extra];
    if p.revoked || p.target == INVALID_OBJ {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Cannot perform 'isArray' on a proxy that has been revoked",
        ));
    }
    let t = vm.heap.objects[p.target as usize];
    if t.kind == ObjKind::Proxy {
        return proxy_is_array(vm, p.target);
    }
    Ok(t.kind == ObjKind::Array && (t.flags & FLAG_ARGUMENTS) == 0)
}

// ============================================================================
// Reflect Namespace Methods (ECMA-262 §28.1 — All 13 Static Methods)
// ============================================================================

#[inline(always)]
fn require_reflect_target(vm: &mut Vm, args: &[Value], method: &str) -> Result<(u32, Value), Value> {
    let target = args.first().copied().unwrap_or(Value::UNDEFINED);
    let Some(oid) = target.as_obj_id() else {
        return Err(throw_reflect_non_obj(vm, method));
    };
    Ok((oid, target))
}

#[cold]
#[inline(never)]
fn reflect_get_slow(
    vm: &mut Vm,
    oid: u32,
    raw_key: Value,
    receiver: Value,
) -> Result<(Value, bool), Value> {
    if let Some(sid) = raw_key.as_str_id() {
        let (kind, flags, shape) = {
            let obj = &vm.heap.objects[oid as usize];
            (obj.kind, obj.flags, obj.shape)
        };
        if kind == ObjKind::Plain && (flags & FLAG_HAS_OWN_META) == 0 {
            let atom = vm.str_id_to_atom(sid);
            if let Some(slot) = vm.heap.shapes.get(shape).lookup(atom) {
                let idx = ((shape.wrapping_mul(0x9E37_79B9) ^ sid) & 15) as usize;
                let gc_gen = vm.heap.total_gc_runs as u32;
                vm.reflect_slot_cache[idx] = (shape, sid, gc_gen, slot);
                return Ok((vm.heap.get_slot(oid, slot), true));
            }
        }
    }
    let key = to_property_key(vm, raw_key)?;
    Ok((obj_get(vm, oid, key, receiver)?, false))
}

/// Fast non-allocating `Reflect.get(target, key, receiver)` entry for `Op::CallThis` & `jit_call_at`.
/// Returns `Ok((val, pure_no_jit_ptr_change))`.
#[inline]
pub(crate) fn reflect_get_fast(
    vm: &mut Vm,
    target: Value,
    raw_key: Value,
    receiver: Value,
) -> Result<(Value, bool), Value> {
    let Some(oid) = target.as_obj_id() else {
        return Err(throw_reflect_non_obj(vm, "get"));
    };
    if let Some(sid) = raw_key.as_str_id() {
        let obj = unsafe { vm.heap.objects.get_unchecked(oid as usize) };
        if obj.kind == ObjKind::Plain && (obj.flags & FLAG_HAS_OWN_META) == 0 {
            let shape = obj.shape;
            let idx = ((shape.wrapping_mul(0x9E37_79B9) ^ sid) & 15) as usize;
            let gc_gen = vm.heap.total_gc_runs as u32;
            let e = vm.reflect_slot_cache[idx];
            if e.0 == shape && e.1 == sid && e.2 == gc_gen {
                let slot = e.3 as usize;
                if slot < INLINE_SLOTS {
                    return Ok((obj.inline_slots[slot], true));
                }
            }
        }
    }
    reflect_get_slow(vm, oid, raw_key, receiver)
}

#[cold]
#[inline(never)]
fn reflect_set_slow(
    vm: &mut Vm,
    oid: u32,
    raw_key: Value,
    val: Value,
    receiver: Value,
) -> Result<(Value, bool), Value> {
    if let Some(sid) = raw_key.as_str_id() {
        let (kind, flags, shape) = {
            let obj = &vm.heap.objects[oid as usize];
            (obj.kind, obj.flags, obj.shape)
        };
        if kind == ObjKind::Plain
            && (flags & (FLAG_HAS_OWN_META | FLAG_SEALED | FLAG_FROZEN)) == 0
        {
            let atom = vm.str_id_to_atom(sid);
            if let Some(slot) = vm.heap.shapes.get(shape).lookup(atom) {
                let idx = ((shape.wrapping_mul(0x9E37_79B9) ^ sid) & 15) as usize;
                let gc_gen = vm.heap.total_gc_runs as u32;
                vm.reflect_slot_cache[idx] = (shape, sid, gc_gen, slot);
                if let Some(roid) = receiver.as_obj_id() {
                    if roid == oid {
                        vm.heap.set_slot(oid, slot, val);
                        if (flags & FLAG_IS_PROTO) != 0 {
                            vm.bump_proto_epoch();
                        }
                        return Ok((Value::TRUE, true));
                    }
                    let (r_kind, r_extra) = {
                        let r_obj = &vm.heap.objects[roid as usize];
                        (r_obj.kind, r_obj.extra)
                    };
                    if r_kind == ObjKind::Proxy && vm.proxy_depth + 2 <= MAX_PROXY_DEPTH {
                        let p = vm.heap.proxies[r_extra as usize];
                        if !p.revoked
                            && p.target == oid
                            && p.handler != INVALID_OBJ
                            && matches!(
                                lookup_plain_handler_cache(vm, p.handler),
                                Some((_, _, true))
                            )
                        {
                            vm.heap.set_slot(oid, slot, val);
                            if (flags & FLAG_IS_PROTO) != 0 {
                                vm.bump_proto_epoch();
                            }
                            return Ok((Value::TRUE, true));
                        }
                    }
                }
            }
        }
    }
    let key = to_property_key(vm, raw_key)?;
    Ok((Value::from_bool(obj_set(vm, oid, key, val, receiver)?), false))
}

/// Zero-frame-overhead inline fast path for `Reflect.set(target, str_key, val, receiver)`
/// called from `jit_call_at` before `enter_jit_logical_site`. Returns `Some(Value::TRUE.bits())`
/// on pure non-throwing cache hit, or `None` to fall back to `reflect_set_fast`.
#[inline(always)]
pub(crate) fn reflect_set_inline_hit(
    vm: &mut Vm,
    oid: u32,
    sid: u32,
    val: Value,
    receiver: Value,
) -> Option<u64> {
    let (kind, flags, shape) = {
        let obj = unsafe { vm.heap.objects.get_unchecked(oid as usize) };
        (obj.kind, obj.flags, obj.shape)
    };
    if kind != ObjKind::Plain
        || (flags & (FLAG_HAS_OWN_META | FLAG_SEALED | FLAG_FROZEN)) != 0
    {
        return None;
    }
    let idx = ((shape.wrapping_mul(0x9E37_79B9) ^ sid) & 15) as usize;
    let gc_gen = vm.heap.total_gc_runs as u32;
    let e = vm.reflect_slot_cache[idx];
    if e.0 != shape || e.1 != sid || e.2 != gc_gen {
        return None;
    }
    let slot = e.3 as usize;
    if slot >= INLINE_SLOTS {
        return None;
    }
    let roid = receiver.as_obj_id()?;
    if roid == oid {
        unsafe {
            vm.heap.objects.get_unchecked_mut(oid as usize).inline_slots[slot] = val;
        }
        vm.heap.write_barrier_obj(oid, val);
        if (flags & FLAG_IS_PROTO) != 0 {
            vm.bump_proto_epoch();
        }
        return Some(Value::TRUE.bits());
    }
    let (r_kind, r_extra) = {
        let r_obj = unsafe { vm.heap.objects.get_unchecked(roid as usize) };
        (r_obj.kind, r_obj.extra)
    };
    if r_kind == ObjKind::Proxy && vm.proxy_depth + 2 <= MAX_PROXY_DEPTH {
        let p = unsafe { *vm.heap.proxies.get_unchecked(r_extra as usize) };
        if !p.revoked
            && p.target == oid
            && p.handler != INVALID_OBJ
            && matches!(lookup_plain_handler_cache(vm, p.handler), Some((_, _, true)))
        {
            unsafe {
                vm.heap.objects.get_unchecked_mut(oid as usize).inline_slots[slot] = val;
            }
            vm.heap.write_barrier_obj(oid, val);
            if (flags & FLAG_IS_PROTO) != 0 {
                vm.bump_proto_epoch();
            }
            return Some(Value::TRUE.bits());
        }
    }
    None
}

/// Fast non-allocating `Reflect.set(target, key, val, receiver)` entry for `Op::CallThis` & `jit_call_at`.
/// Returns `Ok((bool_res, pure_no_jit_ptr_change))`.
#[inline]
pub(crate) fn reflect_set_fast(
    vm: &mut Vm,
    target: Value,
    raw_key: Value,
    val: Value,
    receiver: Value,
) -> Result<(Value, bool), Value> {
    let Some(oid) = target.as_obj_id() else {
        return Err(throw_reflect_non_obj(vm, "set"));
    };
    if let Some(sid) = raw_key.as_str_id() {
        let (kind, flags, shape) = {
            let obj = unsafe { vm.heap.objects.get_unchecked(oid as usize) };
            (obj.kind, obj.flags, obj.shape)
        };
        if kind == ObjKind::Plain
            && (flags & (FLAG_HAS_OWN_META | FLAG_SEALED | FLAG_FROZEN)) == 0
        {
            let idx = ((shape.wrapping_mul(0x9E37_79B9) ^ sid) & 15) as usize;
            let gc_gen = vm.heap.total_gc_runs as u32;
            let e = vm.reflect_slot_cache[idx];
            if e.0 == shape && e.1 == sid && e.2 == gc_gen {
                let slot = e.3 as usize;
                if slot < INLINE_SLOTS {
                    if let Some(roid) = receiver.as_obj_id() {
                        if roid == oid {
                            unsafe {
                                vm.heap.objects.get_unchecked_mut(oid as usize).inline_slots[slot] =
                                    val;
                            }
                            vm.heap.write_barrier_obj(oid, val);
                            if (flags & FLAG_IS_PROTO) != 0 {
                                vm.bump_proto_epoch();
                            }
                            return Ok((Value::TRUE, true));
                        }
                        let (r_kind, r_extra) = {
                            let r_obj = unsafe { vm.heap.objects.get_unchecked(roid as usize) };
                            (r_obj.kind, r_obj.extra)
                        };
                        if r_kind == ObjKind::Proxy && vm.proxy_depth + 2 <= MAX_PROXY_DEPTH {
                            let p = unsafe { *vm.heap.proxies.get_unchecked(r_extra as usize) };
                            if !p.revoked
                                && p.target == oid
                                && p.handler != INVALID_OBJ
                                && matches!(
                                    lookup_plain_handler_cache(vm, p.handler),
                                    Some((_, _, true))
                                )
                            {
                                unsafe {
                                    vm.heap.objects.get_unchecked_mut(oid as usize).inline_slots
                                        [slot] = val;
                                }
                                vm.heap.write_barrier_obj(oid, val);
                                if (flags & FLAG_IS_PROTO) != 0 {
                                    vm.bump_proto_epoch();
                                }
                                return Ok((Value::TRUE, true));
                            }
                        }
                    }
                }
            }
        }
    }
    reflect_set_slow(vm, oid, raw_key, val, receiver)
}

fn reflect_apply(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let target = args.first().copied().unwrap_or(Value::UNDEFINED);
    let this_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let args_list_val = args.get(2).copied().unwrap_or(Value::UNDEFINED);
    if !is_callable(vm, target) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Reflect.apply target is not a function",
        ));
    }
    let args_list = create_list_from_array_like(vm, args_list_val, false)?;
    let root_mark = vm.temp_roots.len();
    vm.temp_roots.extend_from_slice(&args_list);
    let res = vm.call_value(target, this_arg, &args_list);
    vm.temp_roots.truncate(root_mark);
    res
}

fn reflect_construct(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let target = args.first().copied().unwrap_or(Value::UNDEFINED);
    let args_list_val = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    if !is_constructor(vm, target) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Reflect.construct target is not a constructor",
        ));
    }
    let new_target = if args.len() < 3 {
        target
    } else {
        let nt = args[2];
        if !is_constructor(vm, nt) {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                "Reflect.construct newTarget is not a constructor",
            ));
        }
        nt
    };
    let args_list = create_list_from_array_like(vm, args_list_val, false)?;
    let root_mark = vm.temp_roots.len();
    vm.temp_roots.extend_from_slice(&args_list);
    let res = construct_with_new_target(vm, target, &args_list, new_target);
    vm.temp_roots.truncate(root_mark);
    res
}

fn reflect_define_property(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let (oid, _) = require_reflect_target(vm, args, "defineProperty")?;
    let raw_key = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let raw_desc = args.get(2).copied().unwrap_or(Value::UNDEFINED);
    let key = to_property_key(vm, raw_key)?;
    let desc = to_property_descriptor(vm, raw_desc)?;
    let ok = obj_define_own_prop_parsed(vm, oid, key, desc)?;
    Ok(Value::from_bool(ok))
}

fn reflect_delete_property(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let (oid, _) = require_reflect_target(vm, args, "deleteProperty")?;
    let raw_key = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let key = to_property_key(vm, raw_key)?;
    let ok = obj_delete(vm, oid, key)?;
    Ok(Value::from_bool(ok))
}

fn reflect_get(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let (oid, target) = require_reflect_target(vm, args, "get")?;
    let raw_key = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let key = to_property_key(vm, raw_key)?;
    let receiver = if args.len() < 3 { target } else { args[2] };
    obj_get(vm, oid, key, receiver)
}

fn reflect_get_own_property_descriptor(
    vm: &mut Vm,
    _this: Value,
    args: &[Value],
) -> Result<Value, Value> {
    let (oid, _) = require_reflect_target(vm, args, "getOwnPropertyDescriptor")?;
    let raw_key = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let key = to_property_key(vm, raw_key)?;
    obj_get_own_prop_desc(vm, oid, key)
}

fn reflect_get_prototype_of(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let (oid, _) = require_reflect_target(vm, args, "getPrototypeOf")?;
    obj_get_proto(vm, oid)
}

fn reflect_has(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let (oid, _) = require_reflect_target(vm, args, "has")?;
    let raw_key = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let key = to_property_key(vm, raw_key)?;
    Ok(Value::from_bool(obj_has_prop(vm, oid, key)?))
}

fn reflect_is_extensible(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let (oid, _) = require_reflect_target(vm, args, "isExtensible")?;
    Ok(Value::from_bool(obj_is_extensible(vm, oid)?))
}

fn reflect_own_keys(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let (oid, _) = require_reflect_target(vm, args, "ownKeys")?;
    let obj = vm.heap.objects[oid as usize];
    if obj.kind == ObjKind::Plain
        && (obj.flags & (FLAG_HAS_OWN_META | FLAG_ARGUMENTS)) == 0
        && obj.shape != 0
        && vm.ensure_shape_own_keys_cache(obj.shape)
    {
        let n = vm.heap.shape_own_keys_cache[&obj.shape].1.len();
        if n <= 64 {
            let mut stack = [Value::UNDEFINED; 64];
            {
                let sids = &vm.heap.shape_own_keys_cache[&obj.shape].1;
                for (i, &sid) in sids.iter().enumerate() {
                    stack[i] = Value::from_str_id(sid);
                }
            }
            return Ok(Value::from_obj_id(
                vm.heap.alloc_array_from_slice(&stack[..n]),
            ));
        }
        let vals: Vec<Value> = vm.heap.shape_own_keys_cache[&obj.shape]
            .1
            .iter()
            .map(|&sid| Value::from_str_id(sid))
            .collect();
        return Ok(Value::from_obj_id(vm.heap.alloc_array_from_slice(&vals)));
    }
    let keys = obj_own_keys(vm, oid)?;
    Ok(Value::from_obj_id(vm.heap.alloc_array(keys)))
}

fn reflect_prevent_extensions(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let (oid, _) = require_reflect_target(vm, args, "preventExtensions")?;
    Ok(Value::from_bool(obj_prevent_extensions(vm, oid)?))
}

fn reflect_set(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let (oid, target) = require_reflect_target(vm, args, "set")?;
    let raw_key = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let val = args.get(2).copied().unwrap_or(Value::UNDEFINED);
    let key = to_property_key(vm, raw_key)?;
    let receiver = if args.len() < 4 { target } else { args[3] };
    Ok(Value::from_bool(obj_set(vm, oid, key, val, receiver)?))
}

fn reflect_set_prototype_of(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let (oid, _) = require_reflect_target(vm, args, "setPrototypeOf")?;
    let proto = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    if !proto.is_obj() && !proto.is_null() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Object prototype may only be an Object or null",
        ));
    }
    Ok(Value::from_bool(obj_set_proto(vm, oid, proto)?))
}

// ============================================================================
// WeakMap, WeakSet, & WeakRef (ES2023 Symbols + ES2026 Upsert + Real Ephemeron GC)
// ============================================================================

/// Returns `true` iff `sym` is registered in the global `Symbol.for` registry.
fn is_registered_symbol(vm: &Vm, sym: Value) -> bool {
    let Some(atom) = vm.interner.lookup("\x01store:sym_rev") else {
        return false;
    };
    let Some(oid) = vm.get_global(atom).and_then(Value::as_obj_id) else {
        return false;
    };
    let obj = vm.heap.objects[oid as usize];
    if obj.kind != ObjKind::Map {
        return false;
    }
    vm.heap.maps[obj.extra as usize].has_val(&vm.heap, sym)
}

/// ECMA-262 §7.2.15 `CanBeHeldWeakly(v)`: Objects and non-registered Symbols (ES2023).
#[inline(always)]
fn is_valid_weak_key(vm: &Vm, val: Value) -> bool {
    val.is_obj() || (val.is_sym() && !is_registered_symbol(vm, val))
}

/// ECMA-262 §7.4.6 `IteratorClose(iteratorRecord, completion)` for WeakMap/WeakSet constructors.
fn iterator_close_abrupt(vm: &mut Vm, iter: Value) {
    let Some(iter_oid) = iter.as_obj_id() else {
        return;
    };
    let ret_key = Value::from_str_id(vm.heap.alloc_str("return"));
    let Ok(ret_fn) = obj_get(vm, iter_oid, ret_key, iter) else {
        return;
    };
    if ret_fn.is_nullish() || !is_callable(vm, ret_fn) {
        return;
    }
    let _ = vm.call_value(ret_fn, iter, &[]);
}

/// Read a property on any JS value (object/Proxy or primitive via its prototype).
fn get_val_prop_key(vm: &mut Vm, val: Value, key: Value) -> Result<Value, Value> {
    if let Some(oid) = val.as_obj_id() {
        return obj_get(vm, oid, key, val);
    }
    if val.is_nullish() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Cannot read properties of null or undefined",
        ));
    }
    let proto = if val.is_str() {
        vm.heap.string_proto
    } else if val.is_number() {
        vm.heap.number_proto
    } else if val.is_bool() {
        vm.heap.boolean_proto
    } else if val.is_sym() {
        vm.heap.symbol_proto
    } else if val.is_bigint() {
        vm.heap.bigint_proto
    } else {
        vm.heap.object_proto
    };
    if proto == INVALID_OBJ {
        return Ok(Value::UNDEFINED);
    }
    obj_get(vm, proto, key, val)
}

/// Proxy-aware `GetIterator` + streaming iteration with abrupt `IteratorClose`.
fn for_each_iterable_weak<F>(vm: &mut Vm, iterable: Value, mut f: F) -> Result<(), Value>
where
    F: FnMut(&mut Vm, Value) -> Result<(), Value>,
{
    if iterable.is_nullish() {
        return Err(throw_error_kind(vm, "TypeError", "Value is not iterable"));
    }
    let iter_sym = Value::from_sym_id(SYM_ITERATOR);
    let iter_method = get_val_prop_key(vm, iterable, iter_sym)?;
    if iter_method.is_nullish() {
        return Err(throw_error_kind(vm, "TypeError", "Value is not iterable"));
    }
    if !is_callable(vm, iter_method) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Symbol.iterator is not a function",
        ));
    }
    let iter = vm.call_value(iter_method, iterable, &[])?;
    let Some(iter_oid) = iter.as_obj_id() else {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Result of the Symbol.iterator method is not an object",
        ));
    };

    let root_mark = vm.temp_roots.len();
    vm.temp_roots.push(iter);
    let res = (|| {
        let next_key = Value::from_str_id(vm.heap.alloc_str("next"));
        let done_key = Value::from_str_id(vm.heap.alloc_str("done"));
        let val_key = Value::from_str_id(vm.heap.alloc_str("value"));
        let next_fn = obj_get(vm, iter_oid, next_key, iter)?;
        if !is_callable(vm, next_fn) {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                "Iterator next is not a function",
            ));
        }
        vm.temp_roots.push(next_fn);
        let mut steps = 0usize;
        loop {
            steps += 1;
            if steps > 10_000_000 {
                return Err(throw_error_kind(
                    vm,
                    "RangeError",
                    "Iterator exceeded maximum steps",
                ));
            }
            let step = vm.call_value(next_fn, iter, &[])?;
            let Some(step_oid) = step.as_obj_id() else {
                return Err(throw_error_kind(
                    vm,
                    "TypeError",
                    "Iterator result is not an object",
                ));
            };
            let done = obj_get(vm, step_oid, done_key, step)?;
            if vm.is_truthy(done) {
                break;
            }
            let item = obj_get(vm, step_oid, val_key, step)?;
            if let Err(e) = f(vm, item) {
                iterator_close_abrupt(vm, iter);
                return Err(e);
            }
        }
        Ok(())
    })();
    vm.temp_roots.truncate(root_mark);
    res
}

// ---------- WeakMap ----------

#[inline(always)]
fn require_weak_map_id(vm: &mut Vm, this: Value, method: &str) -> Result<usize, Value> {
    if let Some(oid) = this.as_obj_id() {
        let obj = &vm.heap.objects[oid as usize];
        if obj.kind == ObjKind::WeakMap {
            return Ok(obj.extra as usize);
        }
    }
    Err(throw_weak_map_incompat(vm, method))
}

#[cold]
#[inline(never)]
fn weak_map_get_slow(vm: &mut Vm, wmid: usize, key: Value) -> Value {
    if !key.is_obj() && !is_valid_weak_key(vm, key) {
        return Value::UNDEFINED;
    }
    let kb = key.bits();
    let wm = &mut vm.heap.weak_maps[wmid];
    if wm.inline_key == kb {
        return wm.inline_val;
    }
    if wm.entries.is_empty() {
        return Value::UNDEFINED;
    }
    if let Some(&v) = wm.entries.get(&kb) {
        wm.inline_key = kb;
        wm.inline_val = v;
        v
    } else {
        Value::UNDEFINED
    }
}

#[cold]
#[inline(never)]
fn weak_map_set_slow(vm: &mut Vm, wmid: usize, this: Value, key: Value, val: Value) -> Result<Value, Value> {
    if !key.is_obj() && !is_valid_weak_key(vm, key) {
        return Err(throw_weak_key_invalid(vm));
    }
    weak_map_insert_raw(&mut vm.heap.weak_maps[wmid], key.bits(), val);
    Ok(this)
}

/// Fast `WeakMap.prototype.get(key)` entry (zero slice packing, never mutates JIT ptr tables).
#[inline]
pub(crate) fn weak_map_get_fast(vm: &mut Vm, this: Value, key: Value) -> Result<Value, Value> {
    let wmid = require_weak_map_id(vm, this, "get")?;
    if key.is_obj() {
        let kb = key.bits();
        let wm = unsafe { vm.heap.weak_maps.get_unchecked(wmid) };
        if wm.inline_key == kb {
            return Ok(wm.inline_val);
        }
        if wm.entries.is_empty() {
            return Ok(Value::UNDEFINED);
        }
    }
    Ok(weak_map_get_slow(vm, wmid, key))
}

/// Fast `WeakMap.prototype.set(key, val)` entry (zero slice packing, never mutates JIT ptr tables).
#[inline]
pub(crate) fn weak_map_set_fast(
    vm: &mut Vm,
    this: Value,
    key: Value,
    val: Value,
) -> Result<Value, Value> {
    let wmid = require_weak_map_id(vm, this, "set")?;
    if key.is_obj() {
        let kb = key.bits();
        let wm = unsafe { vm.heap.weak_maps.get_unchecked_mut(wmid) };
        if wm.entries.is_empty() && (wm.inline_key == 0 || wm.inline_key == kb) {
            wm.inline_key = kb;
            wm.inline_val = val;
            return Ok(this);
        }
    }
    weak_map_set_slow(vm, wmid, this, key, val)
}

fn weak_map_construct_with_proto(
    vm: &mut Vm,
    proto: u32,
    args: &[Value],
) -> Result<Value, Value> {
    let oid = vm.heap.alloc_weak_map();
    if proto != INVALID_OBJ && proto != vm.heap.weak_map_proto {
        vm.heap.set_proto(oid, proto);
    }
    let wm_val = Value::from_obj_id(oid);
    if let Some(&iterable) = args.first() {
        if !iterable.is_nullish() {
            let root_mark = vm.temp_roots.len();
            vm.temp_roots.push(wm_val);
            let res = (|| {
                let set_key = Value::from_str_id(vm.heap.alloc_str("set"));
                let adder = obj_get(vm, oid, set_key, wm_val)?;
                if !is_callable(vm, adder) {
                    return Err(throw_error_kind(
                        vm,
                        "TypeError",
                        "WeakMap.prototype.set is not a function",
                    ));
                }
                vm.temp_roots.push(adder);
                let k0 = Value::from_str_id(vm.heap.alloc_str("0"));
                let k1 = Value::from_str_id(vm.heap.alloc_str("1"));
                for_each_iterable_weak(vm, iterable, |vm, item| {
                    let Some(item_oid) = item.as_obj_id() else {
                        return Err(throw_error_kind(
                            vm,
                            "TypeError",
                            "Iterator value is not an entry object",
                        ));
                    };
                    let k = obj_get(vm, item_oid, k0, item)?;
                    let v = obj_get(vm, item_oid, k1, item)?;
                    vm.call_value(adder, wm_val, &[k, v])?;
                    Ok(())
                })
            })();
            vm.temp_roots.truncate(root_mark);
            res?;
        }
    }
    Ok(wm_val)
}

fn weak_map_ctor_fn(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    if vm.current_new_target.is_undefined() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Constructor WeakMap requires 'new'",
        ));
    }
    let proto = crate::builtins::proto_from_new_target(vm, vm.heap.weak_map_proto)?;
    weak_map_construct_with_proto(vm, proto, args)
}

fn weak_map_get(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let wmid = require_weak_map_id(vm, this, "get")?;
    let key = args.first().copied().unwrap_or(Value::UNDEFINED);
    if !is_valid_weak_key(vm, key) {
        return Ok(Value::UNDEFINED);
    }
    let kb = key.bits();
    let wm = &mut vm.heap.weak_maps[wmid];
    if wm.inline_key == kb {
        return Ok(wm.inline_val);
    }
    if wm.entries.is_empty() {
        return Ok(Value::UNDEFINED);
    }
    if let Some(&v) = wm.entries.get(&kb) {
        wm.inline_key = kb;
        wm.inline_val = v;
        Ok(v)
    } else {
        Ok(Value::UNDEFINED)
    }
}

fn weak_map_has(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let wmid = require_weak_map_id(vm, this, "has")?;
    let key = args.first().copied().unwrap_or(Value::UNDEFINED);
    if !is_valid_weak_key(vm, key) {
        return Ok(Value::FALSE);
    }
    let kb = key.bits();
    let wm = &vm.heap.weak_maps[wmid];
    if wm.inline_key == kb {
        return Ok(Value::TRUE);
    }
    if wm.entries.is_empty() {
        return Ok(Value::FALSE);
    }
    Ok(Value::from_bool(wm.entries.contains_key(&kb)))
}

fn weak_map_delete(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let wmid = require_weak_map_id(vm, this, "delete")?;
    let key = args.first().copied().unwrap_or(Value::UNDEFINED);
    if !is_valid_weak_key(vm, key) {
        return Ok(Value::FALSE);
    }
    let kb = key.bits();
    let wm = &mut vm.heap.weak_maps[wmid];
    if wm.entries.is_empty() {
        if wm.inline_key == kb {
            wm.inline_key = 0;
            wm.inline_val = Value::UNDEFINED;
            return Ok(Value::TRUE);
        }
        return Ok(Value::FALSE);
    }
    if wm.inline_key == kb {
        wm.inline_key = 0;
        wm.inline_val = Value::UNDEFINED;
    }
    Ok(Value::from_bool(wm.entries.remove(&kb).is_some()))
}

#[inline(always)]
fn weak_map_insert_raw(wm: &mut crate::heap::WeakMapData, kb: u64, val: Value) {
    if wm.entries.is_empty() {
        if wm.inline_key == 0 || wm.inline_key == kb {
            wm.inline_key = kb;
            wm.inline_val = val;
            return;
        }
        let prev_k = wm.inline_key;
        let prev_v = wm.inline_val;
        wm.entries.reserve(4);
        wm.entries.insert(prev_k, prev_v);
        wm.entries.insert(kb, val);
        wm.inline_key = kb;
        wm.inline_val = val;
        return;
    }
    wm.entries.insert(kb, val);
    wm.inline_key = kb;
    wm.inline_val = val;
}

fn weak_map_set(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let key = args.first().copied().unwrap_or(Value::UNDEFINED);
    let val = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    weak_map_set_fast(vm, this, key, val)
}

fn weak_map_get_or_insert(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let wmid = require_weak_map_id(vm, this, "getOrInsert")?;
    let key = args.first().copied().unwrap_or(Value::UNDEFINED);
    let default_val = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    if !is_valid_weak_key(vm, key) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Invalid value used as weak map key",
        ));
    }
    let kb = key.bits();
    let wm = &mut vm.heap.weak_maps[wmid];
    if wm.inline_key == kb {
        return Ok(wm.inline_val);
    }
    if !wm.entries.is_empty() {
        if let Some(&existing) = wm.entries.get(&kb) {
            wm.inline_key = kb;
            wm.inline_val = existing;
            return Ok(existing);
        }
    }
    weak_map_insert_raw(wm, kb, default_val);
    Ok(default_val)
}

fn weak_map_get_or_insert_computed(
    vm: &mut Vm,
    this: Value,
    args: &[Value],
) -> Result<Value, Value> {
    let wmid = require_weak_map_id(vm, this, "getOrInsertComputed")?;
    let key = args.first().copied().unwrap_or(Value::UNDEFINED);
    let cb = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    if !is_valid_weak_key(vm, key) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Invalid value used as weak map key",
        ));
    }
    if !is_callable(vm, cb) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "WeakMap.prototype.getOrInsertComputed callback must be a function",
        ));
    }
    let kb = key.bits();
    {
        let wm = &mut vm.heap.weak_maps[wmid];
        if wm.inline_key == kb {
            return Ok(wm.inline_val);
        }
        if !wm.entries.is_empty() {
            if let Some(&existing) = wm.entries.get(&kb) {
                wm.inline_key = kb;
                wm.inline_val = existing;
                return Ok(existing);
            }
        }
    }
    let computed = vm.call_value(cb, Value::UNDEFINED, &[key])?;
    weak_map_insert_raw(&mut vm.heap.weak_maps[wmid], kb, computed);
    Ok(computed)
}

// ---------- WeakSet ----------

#[inline]
fn require_weak_set_id(vm: &mut Vm, this: Value, method: &str) -> Result<usize, Value> {
    if let Some(oid) = this.as_obj_id() {
        let obj = vm.heap.objects[oid as usize];
        if obj.kind == ObjKind::WeakSet {
            return Ok(obj.extra as usize);
        }
    }
    Err(throw_error_kind(
        vm,
        "TypeError",
        format!("Method WeakSet.prototype.{method} called on incompatible receiver"),
    ))
}

fn weak_set_construct_with_proto(
    vm: &mut Vm,
    proto: u32,
    args: &[Value],
) -> Result<Value, Value> {
    let oid = vm.heap.alloc_weak_set();
    if proto != INVALID_OBJ && proto != vm.heap.weak_set_proto {
        vm.heap.set_proto(oid, proto);
    }
    let ws_val = Value::from_obj_id(oid);
    if let Some(&iterable) = args.first() {
        if !iterable.is_nullish() {
            let root_mark = vm.temp_roots.len();
            vm.temp_roots.push(ws_val);
            let res = (|| {
                let add_key = Value::from_str_id(vm.heap.alloc_str("add"));
                let adder = obj_get(vm, oid, add_key, ws_val)?;
                if !is_callable(vm, adder) {
                    return Err(throw_error_kind(
                        vm,
                        "TypeError",
                        "WeakSet.prototype.add is not a function",
                    ));
                }
                vm.temp_roots.push(adder);
                for_each_iterable_weak(vm, iterable, |vm, item| {
                    vm.call_value(adder, ws_val, &[item])?;
                    Ok(())
                })
            })();
            vm.temp_roots.truncate(root_mark);
            res?;
        }
    }
    Ok(ws_val)
}

fn weak_set_ctor_fn(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    if vm.current_new_target.is_undefined() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Constructor WeakSet requires 'new'",
        ));
    }
    let proto = crate::builtins::proto_from_new_target(vm, vm.heap.weak_set_proto)?;
    weak_set_construct_with_proto(vm, proto, args)
}

fn weak_set_add(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let wsid = require_weak_set_id(vm, this, "add")?;
    let val = args.first().copied().unwrap_or(Value::UNDEFINED);
    if !is_valid_weak_key(vm, val) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Invalid value used in weak set",
        ));
    }
    vm.heap.weak_sets[wsid].items.insert(val.bits());
    Ok(this)
}

fn weak_set_has(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let wsid = require_weak_set_id(vm, this, "has")?;
    let val = args.first().copied().unwrap_or(Value::UNDEFINED);
    if !is_valid_weak_key(vm, val) {
        return Ok(Value::FALSE);
    }
    Ok(Value::from_bool(
        vm.heap.weak_sets[wsid].items.contains(&val.bits()),
    ))
}

fn weak_set_delete(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let wsid = require_weak_set_id(vm, this, "delete")?;
    let val = args.first().copied().unwrap_or(Value::UNDEFINED);
    if !is_valid_weak_key(vm, val) {
        return Ok(Value::FALSE);
    }
    Ok(Value::from_bool(
        vm.heap.weak_sets[wsid].items.remove(&val.bits()),
    ))
}

// ---------- WeakRef ----------

#[inline]
fn require_weak_ref_id(vm: &mut Vm, this: Value, method: &str) -> Result<usize, Value> {
    if let Some(oid) = this.as_obj_id() {
        let obj = vm.heap.objects[oid as usize];
        if obj.kind == ObjKind::WeakRef {
            return Ok(obj.extra as usize);
        }
    }
    Err(throw_error_kind(
        vm,
        "TypeError",
        format!("Method WeakRef.prototype.{method} called on incompatible receiver"),
    ))
}

fn weak_ref_construct_with_proto(
    vm: &mut Vm,
    proto: u32,
    args: &[Value],
) -> Result<Value, Value> {
    let target = args.first().copied().unwrap_or(Value::UNDEFINED);
    if !is_valid_weak_key(vm, target) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "WeakRef: target must be an object or non-registered symbol",
        ));
    }
    let oid = vm.heap.alloc_weak_ref(target.bits());
    if proto != INVALID_OBJ && proto != vm.heap.weak_ref_proto {
        vm.heap.set_proto(oid, proto);
    }
    Ok(Value::from_obj_id(oid))
}

fn weak_ref_ctor_fn(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    weak_ref_construct_with_proto(vm, vm.heap.weak_ref_proto, args)
}

fn weak_ref_deref(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let wrid = require_weak_ref_id(vm, this, "deref")?;
    match vm.heap.weak_refs[wrid].target {
        Some(bits) => Ok(Value::from_bits(bits)),
        None => Ok(Value::UNDEFINED),
    }
}

// ============================================================================
// Proxy-Aware Object Builtin Wrappers (zero-overhead fast path for non-Proxies)
// ============================================================================

static ORIG_OBJ_HAS_OWN_PROP: OnceLock<NativeFnPtr> = OnceLock::new();
static ORIG_OBJ_HAS_OWN: OnceLock<NativeFnPtr> = OnceLock::new();
static ORIG_OBJ_PROP_IS_ENUM: OnceLock<NativeFnPtr> = OnceLock::new();
static ORIG_OBJ_SEAL: OnceLock<NativeFnPtr> = OnceLock::new();
static ORIG_OBJ_FREEZE: OnceLock<NativeFnPtr> = OnceLock::new();
static ORIG_OBJ_IS_SEALED: OnceLock<NativeFnPtr> = OnceLock::new();
static ORIG_OBJ_IS_FROZEN: OnceLock<NativeFnPtr> = OnceLock::new();
static ORIG_OBJ_GET_OWN_PROP_DESCS: OnceLock<NativeFnPtr> = OnceLock::new();
static ORIG_OBJ_ASSIGN: OnceLock<NativeFnPtr> = OnceLock::new();
static ORIG_OBJ_DEFINE_PROPS: OnceLock<NativeFnPtr> = OnceLock::new();
static ORIG_OBJ_DEFINE_PROP: OnceLock<NativeFnPtr> = OnceLock::new();
static ORIG_OBJ_GET_OWN_PROP_DESC: OnceLock<NativeFnPtr> = OnceLock::new();

#[inline]
fn is_proxy_val(vm: &Vm, v: Value) -> Option<u32> {
    let oid = v.as_obj_id()?;
    if vm.heap.objects[oid as usize].kind == ObjKind::Proxy {
        Some(oid)
    } else {
        None
    }
}

#[inline]
fn is_proxy_or_ta_val(vm: &Vm, v: Value) -> Option<u32> {
    let oid = v.as_obj_id()?;
    if matches!(
        vm.heap.objects[oid as usize].kind,
        ObjKind::Proxy | ObjKind::TypedArray
    ) {
        Some(oid)
    } else {
        None
    }
}

fn wrap_native_method(
    vm: &mut Vm,
    holder_oid: u32,
    prop_name: &str,
    slot: Option<&'static OnceLock<NativeFnPtr>>,
    wrapper: NativeFnPtr,
) {
    let atom = vm.interner.intern(prop_name);
    let Some(fn_oid) = vm.heap.get_own_prop(holder_oid, atom).and_then(Value::as_obj_id) else {
        return;
    };
    let obj = vm.heap.objects[fn_oid as usize];
    if obj.kind == ObjKind::NativeFn && obj.extra != NO_EXTRA {
        let nf = &mut vm.heap.native_fns[obj.extra as usize];
        if !std::ptr::fn_addr_eq(nf.func, wrapper) {
            if let Some(s) = slot {
                let _ = s.set(nf.func);
            }
            nf.func = wrapper;
        }
    }
}

fn proxy_aware_has_own_property(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if let Some(oid) = is_proxy_or_ta_val(vm, this) {
        let raw_key = args.first().copied().unwrap_or(Value::UNDEFINED);
        let key = to_property_key(vm, raw_key)?;
        let desc = obj_get_own_prop_desc(vm, oid, key)?;
        return Ok(Value::from_bool(!desc.is_undefined()));
    }
    let orig = ORIG_OBJ_HAS_OWN_PROP.get().copied().unwrap();
    orig(vm, this, args)
}

fn proxy_aware_object_has_own(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let target = args.first().copied().unwrap_or(Value::UNDEFINED);
    if let Some(oid) = is_proxy_or_ta_val(vm, target) {
        let raw_key = args.get(1).copied().unwrap_or(Value::UNDEFINED);
        let key = to_property_key(vm, raw_key)?;
        let desc = obj_get_own_prop_desc(vm, oid, key)?;
        return Ok(Value::from_bool(!desc.is_undefined()));
    }
    let orig = ORIG_OBJ_HAS_OWN.get().copied().unwrap();
    orig(vm, this, args)
}

fn proxy_aware_prop_is_enum(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if let Some(oid) = is_proxy_or_ta_val(vm, this) {
        let raw_key = args.first().copied().unwrap_or(Value::UNDEFINED);
        let key = to_property_key(vm, raw_key)?;
        let desc_val = obj_get_own_prop_desc(vm, oid, key)?;
        let is_enum = parse_desc_from_val(vm, desc_val)?
            .and_then(|d| d.enumerable)
            .unwrap_or(false);
        return Ok(Value::from_bool(is_enum));
    }
    let orig = ORIG_OBJ_PROP_IS_ENUM.get().copied().unwrap();
    orig(vm, this, args)
}

fn proxy_aware_is_prototype_of(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let v = args.first().copied().unwrap_or(Value::UNDEFINED);
    let Some(mut cur) = v.as_obj_id() else {
        return Ok(Value::FALSE);
    };
    if this.is_nullish() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Cannot convert undefined or null to object",
        ));
    }
    let Some(target) = this.as_obj_id() else {
        return Ok(Value::FALSE);
    };
    let mut depth = 0usize;
    while depth < 256 {
        let p = obj_get_proto(vm, cur)?;
        let Some(poid) = p.as_obj_id() else {
            return Ok(Value::FALSE);
        };
        if poid == target {
            return Ok(Value::TRUE);
        }
        cur = poid;
        depth += 1;
    }
    Ok(Value::FALSE)
}

fn proxy_set_integrity_level(vm: &mut Vm, oid: u32, freeze: bool) -> Result<(), Value> {
    if !proxy_prevent_extensions(vm, oid)? {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Cannot prevent extensions on proxy",
        ));
    }
    let keys = proxy_own_keys(vm, oid)?;
    let root_mark = vm.temp_roots.len();
    vm.temp_roots.extend_from_slice(&keys);
    let res = (|| {
        for k in keys {
            if !freeze {
                let d = PropDesc {
                    configurable: Some(false),
                    ..Default::default()
                };
                if !proxy_define_prop_parsed(vm, oid, k, d)? {
                    return Err(throw_error_kind(
                        vm,
                        "TypeError",
                        "Cannot define property on proxy during Object.seal",
                    ));
                }
            } else {
                let cur_val = proxy_get_own_prop_desc(vm, oid, k)?;
                if let Some(cd) = parse_desc_from_val(vm, cur_val)? {
                    let d = if cd.is_accessor() {
                        PropDesc {
                            configurable: Some(false),
                            ..Default::default()
                        }
                    } else {
                        PropDesc {
                            configurable: Some(false),
                            writable: Some(false),
                            ..Default::default()
                        }
                    };
                    if !proxy_define_prop_parsed(vm, oid, k, d)? {
                        return Err(throw_error_kind(
                            vm,
                            "TypeError",
                            "Cannot define property on proxy during Object.freeze",
                        ));
                    }
                }
            }
        }
        Ok(())
    })();
    vm.temp_roots.truncate(root_mark);
    res
}

fn proxy_test_integrity_level(vm: &mut Vm, oid: u32, check_frozen: bool) -> Result<bool, Value> {
    if proxy_is_extensible(vm, oid)? {
        return Ok(false);
    }
    let keys = proxy_own_keys(vm, oid)?;
    let root_mark = vm.temp_roots.len();
    vm.temp_roots.extend_from_slice(&keys);
    let res = (|| {
        for k in keys {
            let desc_val = proxy_get_own_prop_desc(vm, oid, k)?;
            if let Some(cd) = parse_desc_from_val(vm, desc_val)? {
                if cd.configurable == Some(true) {
                    return Ok(false);
                }
                if check_frozen && cd.is_data() && cd.writable == Some(true) {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    })();
    vm.temp_roots.truncate(root_mark);
    res
}

fn proxy_aware_object_seal(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let v = args.first().copied().unwrap_or(Value::UNDEFINED);
    if let Some(oid) = is_proxy_val(vm, v) {
        proxy_set_integrity_level(vm, oid, false)?;
        return Ok(v);
    }
    let orig = ORIG_OBJ_SEAL.get().copied().unwrap();
    orig(vm, this, args)
}

fn proxy_aware_object_freeze(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let v = args.first().copied().unwrap_or(Value::UNDEFINED);
    if let Some(oid) = is_proxy_val(vm, v) {
        proxy_set_integrity_level(vm, oid, true)?;
        return Ok(v);
    }
    let orig = ORIG_OBJ_FREEZE.get().copied().unwrap();
    orig(vm, this, args)
}

fn proxy_aware_object_is_sealed(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let v = args.first().copied().unwrap_or(Value::UNDEFINED);
    if let Some(oid) = is_proxy_val(vm, v) {
        return Ok(Value::from_bool(proxy_test_integrity_level(vm, oid, false)?));
    }
    let orig = ORIG_OBJ_IS_SEALED.get().copied().unwrap();
    orig(vm, this, args)
}

fn proxy_aware_object_is_frozen(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let v = args.first().copied().unwrap_or(Value::UNDEFINED);
    if let Some(oid) = is_proxy_val(vm, v) {
        return Ok(Value::from_bool(proxy_test_integrity_level(vm, oid, true)?));
    }
    let orig = ORIG_OBJ_IS_FROZEN.get().copied().unwrap();
    orig(vm, this, args)
}

fn proxy_aware_get_own_prop_descs(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let target = args.first().copied().unwrap_or(Value::UNDEFINED);
    if let Some(oid) = is_proxy_or_ta_val(vm, target) {
        let keys = obj_own_keys(vm, oid)?;
        let out = vm.heap.alloc_plain_obj();
        let out_val = Value::from_obj_id(out);
        let root_mark = vm.temp_roots.len();
        vm.temp_roots.push(out_val);
        vm.temp_roots.extend_from_slice(&keys);
        let res = (|| {
            for k in keys {
                let desc = obj_get_own_prop_desc(vm, oid, k)?;
                if !desc.is_undefined() {
                    let atom = prop_key_val_to_atom(vm, k);
                    vm.heap.set_own_prop(out, atom, desc);
                }
            }
            Ok(out_val)
        })();
        vm.temp_roots.truncate(root_mark);
        return res;
    }
    let orig = ORIG_OBJ_GET_OWN_PROP_DESCS.get().copied().unwrap();
    orig(vm, this, args)
}

fn proxy_aware_define_property(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let obj = args.first().copied().unwrap_or(Value::UNDEFINED);
    if let Some(oid) = obj.as_obj_id() {
        if vm.heap.objects[oid as usize].kind == ObjKind::TypedArray {
            let raw_key = args.get(1).copied().unwrap_or(Value::UNDEFINED);
            let raw_desc = args.get(2).copied().unwrap_or(Value::UNDEFINED);
            let key = to_property_key(vm, raw_key)?;
            let desc = to_property_descriptor(vm, raw_desc)?;
            if !obj_define_own_prop_parsed(vm, oid, key, desc)? {
                return Err(throw_error_kind(
                    vm,
                    "TypeError",
                    "Cannot define property on TypedArray",
                ));
            }
            return Ok(obj);
        }
    }
    let orig = ORIG_OBJ_DEFINE_PROP.get().copied().unwrap();
    orig(vm, this, args)
}

fn proxy_aware_get_own_prop_desc(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let target = args.first().copied().unwrap_or(Value::UNDEFINED);
    if let Some(oid) = target.as_obj_id() {
        let kind = vm.heap.objects[oid as usize].kind;
        if kind == ObjKind::TypedArray || kind == ObjKind::RegExp {
            let raw_key = args.get(1).copied().unwrap_or(Value::UNDEFINED);
            let key = to_property_key(vm, raw_key)?;
            return obj_get_own_prop_desc(vm, oid, key);
        }
    }
    let orig = ORIG_OBJ_GET_OWN_PROP_DESC.get().copied().unwrap();
    orig(vm, this, args)
}

fn proxy_aware_object_assign(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let any_proxy = args.iter().any(|&v| is_proxy_val(vm, v).is_some());
    if !any_proxy {
        let orig = ORIG_OBJ_ASSIGN.get().copied().unwrap();
        return orig(vm, this, args);
    }
    let target = args.first().copied().unwrap_or(Value::UNDEFINED);
    if target.is_nullish() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Cannot convert undefined or null to object",
        ));
    }
    let to = if target.is_obj() {
        target
    } else {
        // Delegate boxing to original `Object.assign(target)` with no sources
        let orig = ORIG_OBJ_ASSIGN.get().copied().unwrap();
        orig(vm, Value::UNDEFINED, &[target])?
    };
    let toid = to.as_obj_id().unwrap();
    let root_mark = vm.temp_roots.len();
    vm.temp_roots.push(to);
    let res = (|| {
        for &src in args.get(1..).unwrap_or(&[]) {
            if src.is_nullish() {
                continue;
            }
            if let Some(sid) = src.as_str_id() {
                let chars: Vec<char> = vm.heap.str_ref(sid).chars().collect();
                let mut cbuf = [0u8; 4];
                for (i, ch) in chars.into_iter().enumerate() {
                    let k = Value::from_str_id(vm.heap.alloc_string(i.to_string()));
                    let v = Value::from_str_id(vm.heap.alloc_str(ch.encode_utf8(&mut cbuf)));
                    if !obj_set(vm, toid, k, v, to)? {
                        return Err(throw_error_kind(
                            vm,
                            "TypeError",
                            "Cannot assign to read only property",
                        ));
                    }
                }
                continue;
            }
            let Some(soid) = src.as_obj_id() else {
                continue;
            };
            let keys = obj_own_keys(vm, soid)?;
            for k in keys {
                let desc_val = obj_get_own_prop_desc(vm, soid, k)?;
                let is_enum = parse_desc_from_val(vm, desc_val)?
                    .and_then(|d| d.enumerable)
                    .unwrap_or(false);
                if !is_enum {
                    continue;
                }
                let v = obj_get(vm, soid, k, src)?;
                if !obj_set(vm, toid, k, v, to)? {
                    return Err(throw_error_kind(
                        vm,
                        "TypeError",
                        "Cannot assign to read only property",
                    ));
                }
            }
        }
        Ok(to)
    })();
    vm.temp_roots.truncate(root_mark);
    res
}

fn proxy_aware_define_properties(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let obj = args.first().copied().unwrap_or(Value::UNDEFINED);
    let props = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    if is_proxy_or_ta_val(vm, obj).is_none() && is_proxy_or_ta_val(vm, props).is_none() {
        let orig = ORIG_OBJ_DEFINE_PROPS.get().copied().unwrap();
        return orig(vm, this, args);
    }
    let Some(oid) = obj.as_obj_id() else {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Object.defineProperties called on non-object",
        ));
    };
    if props.is_nullish() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Cannot convert undefined or null to object",
        ));
    }
    let Some(poid) = props.as_obj_id() else {
        return Ok(obj);
    };
    let root_mark = vm.temp_roots.len();
    vm.temp_roots.extend_from_slice(&[obj, props]);
    let res = (|| {
        let keys = obj_own_keys(vm, poid)?;
        vm.temp_roots.extend_from_slice(&keys);
        let mut descriptors: Vec<(Value, PropDesc)> = Vec::new();
        for k in keys {
            let desc_val = obj_get_own_prop_desc(vm, poid, k)?;
            let is_enum = parse_desc_from_val(vm, desc_val)?
                .and_then(|d| d.enumerable)
                .unwrap_or(false);
            if !is_enum {
                continue;
            }
            let prop_desc_obj = obj_get(vm, poid, k, props)?;
            let parsed = to_property_descriptor(vm, prop_desc_obj)?;
            descriptors.push((k, parsed));
        }
        for (k, parsed) in descriptors {
            if !obj_define_own_prop_parsed(vm, oid, k, parsed)? {
                return Err(throw_error_kind(
                    vm,
                    "TypeError",
                    "Cannot define property on object",
                ));
            }
        }
        Ok(obj)
    })();
    vm.temp_roots.truncate(root_mark);
    res
}

fn install_proxy_object_wrappers(vm: &mut Vm) {
    let obj_proto = vm.heap.object_proto;
    wrap_native_method(
        vm,
        obj_proto,
        "hasOwnProperty",
        Some(&ORIG_OBJ_HAS_OWN_PROP),
        proxy_aware_has_own_property,
    );
    wrap_native_method(
        vm,
        obj_proto,
        "propertyIsEnumerable",
        Some(&ORIG_OBJ_PROP_IS_ENUM),
        proxy_aware_prop_is_enum,
    );
    wrap_native_method(
        vm,
        obj_proto,
        "isPrototypeOf",
        None,
        proxy_aware_is_prototype_of,
    );
    if let Some(obj_ctor) = vm.get_global(atoms::OBJECT).and_then(Value::as_obj_id) {
        wrap_native_method(
            vm,
            obj_ctor,
            "hasOwn",
            Some(&ORIG_OBJ_HAS_OWN),
            proxy_aware_object_has_own,
        );
        wrap_native_method(
            vm,
            obj_ctor,
            "seal",
            Some(&ORIG_OBJ_SEAL),
            proxy_aware_object_seal,
        );
        wrap_native_method(
            vm,
            obj_ctor,
            "freeze",
            Some(&ORIG_OBJ_FREEZE),
            proxy_aware_object_freeze,
        );
        wrap_native_method(
            vm,
            obj_ctor,
            "isSealed",
            Some(&ORIG_OBJ_IS_SEALED),
            proxy_aware_object_is_sealed,
        );
        wrap_native_method(
            vm,
            obj_ctor,
            "isFrozen",
            Some(&ORIG_OBJ_IS_FROZEN),
            proxy_aware_object_is_frozen,
        );
        wrap_native_method(
            vm,
            obj_ctor,
            "getOwnPropertyDescriptors",
            Some(&ORIG_OBJ_GET_OWN_PROP_DESCS),
            proxy_aware_get_own_prop_descs,
        );
        wrap_native_method(
            vm,
            obj_ctor,
            "assign",
            Some(&ORIG_OBJ_ASSIGN),
            proxy_aware_object_assign,
        );
        wrap_native_method(
            vm,
            obj_ctor,
            "defineProperties",
            Some(&ORIG_OBJ_DEFINE_PROPS),
            proxy_aware_define_properties,
        );
        wrap_native_method(
            vm,
            obj_ctor,
            "defineProperty",
            Some(&ORIG_OBJ_DEFINE_PROP),
            proxy_aware_define_property,
        );
        wrap_native_method(
            vm,
            obj_ctor,
            "getOwnPropertyDescriptor",
            Some(&ORIG_OBJ_GET_OWN_PROP_DESC),
            proxy_aware_get_own_prop_desc,
        );
    }
}

// ============================================================================
// Global Builtins Installation
// ============================================================================

pub(crate) fn install_proxy_reflect_weak_builtins(vm: &mut Vm) {
    install_proxy_object_wrappers(vm);
    // ECMA-262 §23.1.3: `Array.prototype` has own property `length: 0` (writable, non-enum, non-conf).
    if vm.heap.array_proto != INVALID_OBJ
        && vm.heap.get_own_prop(vm.heap.array_proto, atoms::LENGTH).is_none()
    {
        vm.heap
            .set_own_prop(vm.heap.array_proto, atoms::LENGTH, Value::from_int(0));
        set_prop_attrs(vm, vm.heap.array_proto, atoms::LENGTH, true, false, false);
    }
    let global_obj = vm.global_obj;
    let k_sym_to_string_tag = sym_key_atom(vm, SYM_TO_STRING_TAG);

    // 1. Proxy (NO `Proxy.prototype` property per ECMA-262 §28.2.2!)
    let a_proxy = vm.interner.intern("Proxy");
    let proxy_ctor = alloc_builtin_fn(vm, a_proxy, 2, proxy_ctor_fn);
    def_fn_named_len(vm, proxy_ctor, "revocable", 2, proxy_revocable_fn);
    vm.set_global(a_proxy, Value::from_obj_id(proxy_ctor));
    vm.heap
        .set_own_prop(global_obj, a_proxy, Value::from_obj_id(proxy_ctor));
    set_prop_attrs(vm, global_obj, a_proxy, true, false, true);

    // 2. Reflect namespace (plain object, NOT callable, NOT a constructor)
    let reflect_obj = vm.heap.alloc_plain_obj();
    def_fn_named_len(vm, reflect_obj, "apply", 3, reflect_apply);
    def_fn_named_len(vm, reflect_obj, "construct", 2, reflect_construct);
    def_fn_named_len(vm, reflect_obj, "defineProperty", 3, reflect_define_property);
    def_fn_named_len(vm, reflect_obj, "deleteProperty", 2, reflect_delete_property);
    def_fn_named_len(vm, reflect_obj, "get", 2, reflect_get);
    def_fn_named_len(
        vm,
        reflect_obj,
        "getOwnPropertyDescriptor",
        2,
        reflect_get_own_property_descriptor,
    );
    def_fn_named_len(
        vm,
        reflect_obj,
        "getPrototypeOf",
        1,
        reflect_get_prototype_of,
    );
    def_fn_named_len(vm, reflect_obj, "has", 2, reflect_has);
    def_fn_named_len(vm, reflect_obj, "isExtensible", 1, reflect_is_extensible);
    def_fn_named_len(vm, reflect_obj, "ownKeys", 1, reflect_own_keys);
    def_fn_named_len(
        vm,
        reflect_obj,
        "preventExtensions",
        1,
        reflect_prevent_extensions,
    );
    def_fn_named_len(vm, reflect_obj, "set", 3, reflect_set);
    def_fn_named_len(
        vm,
        reflect_obj,
        "setPrototypeOf",
        2,
        reflect_set_prototype_of,
    );
    let reflect_tag = Value::from_str_id(vm.heap.alloc_str("Reflect"));
    vm.heap
        .set_own_prop(reflect_obj, k_sym_to_string_tag, reflect_tag);
    set_prop_attrs(vm, reflect_obj, k_sym_to_string_tag, false, false, true);
    vm.set_global(atoms::REFLECT, Value::from_obj_id(reflect_obj));
    vm.heap
        .set_own_prop(global_obj, atoms::REFLECT, Value::from_obj_id(reflect_obj));
    set_prop_attrs(vm, global_obj, atoms::REFLECT, true, false, true);

    // 3. WeakMap
    let weak_map_proto = vm.heap.alloc_plain_obj();
    vm.heap.mark_as_proto(weak_map_proto);
    vm.heap.weak_map_proto = weak_map_proto;
    vm.heap.weak_map_root_shape = vm.heap.shapes.root_for_proto(weak_map_proto);
    def_fn_len(vm, weak_map_proto, atoms::GET, 1, weak_map_get);
    def_fn_len(vm, weak_map_proto, atoms::SET_FN, 2, weak_map_set);
    def_fn_len(vm, weak_map_proto, atoms::HAS, 1, weak_map_has);
    def_fn_len(vm, weak_map_proto, atoms::DELETE, 1, weak_map_delete);
    def_fn_named_len(vm, weak_map_proto, "getOrInsert", 2, weak_map_get_or_insert);
    def_fn_named_len(
        vm,
        weak_map_proto,
        "getOrInsertComputed",
        2,
        weak_map_get_or_insert_computed,
    );
    let wm_tag = Value::from_str_id(vm.heap.alloc_str("WeakMap"));
    vm.heap
        .set_own_prop(weak_map_proto, k_sym_to_string_tag, wm_tag);
    set_prop_attrs(vm, weak_map_proto, k_sym_to_string_tag, false, false, true);
    let a_weak_map = vm.interner.intern("WeakMap");
    let weak_map_ctor = alloc_builtin_fn(vm, a_weak_map, 0, weak_map_ctor_fn);
    vm.heap.set_own_prop(
        weak_map_ctor,
        atoms::PROTOTYPE,
        Value::from_obj_id(weak_map_proto),
    );
    set_prop_attrs(vm, weak_map_ctor, atoms::PROTOTYPE, false, false, false);
    vm.heap.set_own_prop(
        weak_map_proto,
        atoms::CONSTRUCTOR,
        Value::from_obj_id(weak_map_ctor),
    );
    set_prop_attrs(vm, weak_map_proto, atoms::CONSTRUCTOR, true, false, true);
    vm.set_global(a_weak_map, Value::from_obj_id(weak_map_ctor));
    vm.heap
        .set_own_prop(global_obj, a_weak_map, Value::from_obj_id(weak_map_ctor));
    set_prop_attrs(vm, global_obj, a_weak_map, true, false, true);

    // 4. WeakSet
    let weak_set_proto = vm.heap.alloc_plain_obj();
    vm.heap.mark_as_proto(weak_set_proto);
    vm.heap.weak_set_proto = weak_set_proto;
    vm.heap.weak_set_root_shape = vm.heap.shapes.root_for_proto(weak_set_proto);
    def_fn_len(vm, weak_set_proto, atoms::ADD, 1, weak_set_add);
    def_fn_len(vm, weak_set_proto, atoms::HAS, 1, weak_set_has);
    def_fn_len(vm, weak_set_proto, atoms::DELETE, 1, weak_set_delete);
    let ws_tag = Value::from_str_id(vm.heap.alloc_str("WeakSet"));
    vm.heap
        .set_own_prop(weak_set_proto, k_sym_to_string_tag, ws_tag);
    set_prop_attrs(vm, weak_set_proto, k_sym_to_string_tag, false, false, true);
    let a_weak_set = vm.interner.intern("WeakSet");
    let weak_set_ctor = alloc_builtin_fn(vm, a_weak_set, 0, weak_set_ctor_fn);
    vm.heap.set_own_prop(
        weak_set_ctor,
        atoms::PROTOTYPE,
        Value::from_obj_id(weak_set_proto),
    );
    set_prop_attrs(vm, weak_set_ctor, atoms::PROTOTYPE, false, false, false);
    vm.heap.set_own_prop(
        weak_set_proto,
        atoms::CONSTRUCTOR,
        Value::from_obj_id(weak_set_ctor),
    );
    set_prop_attrs(vm, weak_set_proto, atoms::CONSTRUCTOR, true, false, true);
    vm.set_global(a_weak_set, Value::from_obj_id(weak_set_ctor));
    vm.heap
        .set_own_prop(global_obj, a_weak_set, Value::from_obj_id(weak_set_ctor));
    set_prop_attrs(vm, global_obj, a_weak_set, true, false, true);

    // 5. WeakRef
    let weak_ref_proto = vm.heap.alloc_plain_obj();
    vm.heap.mark_as_proto(weak_ref_proto);
    vm.heap.weak_ref_proto = weak_ref_proto;
    vm.heap.weak_ref_root_shape = vm.heap.shapes.root_for_proto(weak_ref_proto);
    def_fn_named_len(vm, weak_ref_proto, "deref", 0, weak_ref_deref);
    let wr_tag = Value::from_str_id(vm.heap.alloc_str("WeakRef"));
    vm.heap
        .set_own_prop(weak_ref_proto, k_sym_to_string_tag, wr_tag);
    set_prop_attrs(vm, weak_ref_proto, k_sym_to_string_tag, false, false, true);
    let a_weak_ref = vm.interner.intern("WeakRef");
    let weak_ref_ctor = alloc_builtin_fn(vm, a_weak_ref, 1, weak_ref_ctor_fn);
    vm.heap.set_own_prop(
        weak_ref_ctor,
        atoms::PROTOTYPE,
        Value::from_obj_id(weak_ref_proto),
    );
    set_prop_attrs(vm, weak_ref_ctor, atoms::PROTOTYPE, false, false, false);
    vm.heap.set_own_prop(
        weak_ref_proto,
        atoms::CONSTRUCTOR,
        Value::from_obj_id(weak_ref_ctor),
    );
    set_prop_attrs(vm, weak_ref_proto, atoms::CONSTRUCTOR, true, false, true);
    vm.set_global(a_weak_ref, Value::from_obj_id(weak_ref_ctor));
    vm.heap
        .set_own_prop(global_obj, a_weak_ref, Value::from_obj_id(weak_ref_ctor));
    set_prop_attrs(vm, global_obj, a_weak_ref, true, false, true);
}

// ============================================================================
// Multi-Realm & Test262 `$262` Host Support
// ============================================================================

const PROP_REALM_GLOBAL: &str = "\x01realm";
const PROP_REALM_ORIG_CTOR: &str = "\x01realm_orig";
const PROP_REALM_ID: &str = "\x01realm_id";
const PROP_REALM_IS_PROXY: &str = "\x01realm_is_proxy";
const PROP_REALM_NON_CTOR: &str = "\x01realm_non_ctor";
const GLOBAL_REALM_ROOTS: &str = "\x01realm:roots";
const GLOBAL_REALM_WRAP_CTOR: &str = "\x01realm:wrap_ctor";
const GLOBAL_REALM_WRAP_EVAL: &str = "\x01realm:wrap_eval";
const GLOBAL_REALM_WRAP_METHOD: &str = "\x01realm:wrap_method";
const SHARED_VM_STORES: [&str; 3] = ["\x01store:prim", "\x01store:pmeta", "\x01store:key_order"];

/// Writes a boxed primitive value into the VM-wide `"\x01store:prim"` map (matching `builtins.rs`).
fn store_boxed_primitive_shared(vm: &mut Vm, oid: u32, prim: Value) {
    let a_store = vm.interner.intern("\x01store:prim");
    let map_oid = if let Some(v) = vm.get_global(a_store).and_then(Value::as_obj_id) {
        v
    } else {
        let m = vm.heap.alloc_map(crate::heap::MapData::default());
        vm.set_global(a_store, Value::from_obj_id(m));
        m
    };
    let map_extra = vm.heap.objects[map_oid as usize].extra as usize;
    let kv = Value::from_int(oid as i32);
    crate::builtins::fast_map_set(vm, map_extra, kv, prim);
}

fn capture_shared_vm_stores(vm: &Vm) -> [Option<(Atom, Value)>; 3] {
    let mut out = [None; 3];
    for (i, &name) in SHARED_VM_STORES.iter().enumerate() {
        if let Some(a) = vm.interner.lookup(name) {
            if let Some(v) = vm.get_global(a) {
                out[i] = Some((a, v));
            }
        }
    }
    out
}

fn apply_shared_vm_stores(vm: &mut Vm, stores: &[Option<(Atom, Value)>; 3]) {
    for entry in stores.iter().flatten() {
        vm.set_global(entry.0, entry.1);
    }
}

struct RealmSnapshot {
    object_proto: u32,
    array_proto: u32,
    function_proto: u32,
    string_proto: u32,
    number_proto: u32,
    map_proto: u32,
    set_proto: u32,
    date_proto: u32,
    regexp_proto: u32,
    error_proto: u32,
    type_error_proto: u32,
    reference_error_proto: u32,
    range_error_proto: u32,
    syntax_error_proto: u32,
    uri_error_proto: u32,
    eval_error_proto: u32,
    promise_proto: u32,
    iterator_proto: u32,
    async_iterator_proto: u32,
    generator_proto: u32,
    generator_fn_proto: u32,
    async_generator_proto: u32,
    async_generator_fn_proto: u32,
    boolean_proto: u32,
    symbol_proto: u32,
    bigint_proto: u32,
    array_buffer_proto: u32,
    shared_array_buffer_proto: u32,
    typed_array_proto: u32,
    typed_array_protos: [u32; TypedArrayKind::COUNT],
    data_view_proto: u32,
    weak_map_proto: u32,
    weak_set_proto: u32,
    weak_ref_proto: u32,

    plain_root_shape: ShapeId,
    array_root_shape: ShapeId,
    fn_root_shape: ShapeId,
    map_root_shape: ShapeId,
    set_root_shape: ShapeId,
    date_root_shape: ShapeId,
    regexp_root_shape: ShapeId,
    error_root_shape: ShapeId,
    type_error_root_shape: ShapeId,
    reference_error_root_shape: ShapeId,
    range_error_root_shape: ShapeId,
    syntax_error_root_shape: ShapeId,
    uri_error_root_shape: ShapeId,
    eval_error_root_shape: ShapeId,
    promise_root_shape: ShapeId,
    iterator_root_shape: ShapeId,
    generator_root_shape: ShapeId,
    generator_fn_root_shape: ShapeId,
    async_generator_root_shape: ShapeId,
    async_generator_fn_root_shape: ShapeId,
    array_buffer_root_shape: ShapeId,
    shared_array_buffer_root_shape: ShapeId,
    typed_array_root_shapes: [ShapeId; TypedArrayKind::COUNT],
    data_view_root_shape: ShapeId,
    weak_map_root_shape: ShapeId,
    weak_set_root_shape: ShapeId,
    weak_ref_root_shape: ShapeId,
    iter_result_shape: ShapeId,

    global_obj: u32,
    global_slots: Vec<Value>,
    orig_array_iter: Option<Value>,
    orig_string_iter: Option<Value>,
    orig_map_iter: Option<Value>,
    orig_set_iter: Option<Value>,
    orig_iter_proto_iter: Option<Value>,
}

impl RealmSnapshot {
    fn capture(vm: &Vm) -> Self {
        let h = &vm.heap;
        Self {
            object_proto: h.object_proto,
            array_proto: h.array_proto,
            function_proto: h.function_proto,
            string_proto: h.string_proto,
            number_proto: h.number_proto,
            map_proto: h.map_proto,
            set_proto: h.set_proto,
            date_proto: h.date_proto,
            regexp_proto: h.regexp_proto,
            error_proto: h.error_proto,
            type_error_proto: h.type_error_proto,
            reference_error_proto: h.reference_error_proto,
            range_error_proto: h.range_error_proto,
            syntax_error_proto: h.syntax_error_proto,
            uri_error_proto: h.uri_error_proto,
            eval_error_proto: h.eval_error_proto,
            promise_proto: h.promise_proto,
            iterator_proto: h.iterator_proto,
            async_iterator_proto: h.async_iterator_proto,
            generator_proto: h.generator_proto,
            generator_fn_proto: h.generator_fn_proto,
            async_generator_proto: h.async_generator_proto,
            async_generator_fn_proto: h.async_generator_fn_proto,
            boolean_proto: h.boolean_proto,
            symbol_proto: h.symbol_proto,
            bigint_proto: h.bigint_proto,
            array_buffer_proto: h.array_buffer_proto,
            shared_array_buffer_proto: h.shared_array_buffer_proto,
            typed_array_proto: h.typed_array_proto,
            typed_array_protos: h.typed_array_protos,
            data_view_proto: h.data_view_proto,
            weak_map_proto: h.weak_map_proto,
            weak_set_proto: h.weak_set_proto,
            weak_ref_proto: h.weak_ref_proto,

            plain_root_shape: h.plain_root_shape,
            array_root_shape: h.array_root_shape,
            fn_root_shape: h.fn_root_shape,
            map_root_shape: h.map_root_shape,
            set_root_shape: h.set_root_shape,
            date_root_shape: h.date_root_shape,
            regexp_root_shape: h.regexp_root_shape,
            error_root_shape: h.error_root_shape,
            type_error_root_shape: h.type_error_root_shape,
            reference_error_root_shape: h.reference_error_root_shape,
            range_error_root_shape: h.range_error_root_shape,
            syntax_error_root_shape: h.syntax_error_root_shape,
            uri_error_root_shape: h.uri_error_root_shape,
            eval_error_root_shape: h.eval_error_root_shape,
            promise_root_shape: h.promise_root_shape,
            iterator_root_shape: h.iterator_root_shape,
            generator_root_shape: h.generator_root_shape,
            generator_fn_root_shape: h.generator_fn_root_shape,
            async_generator_root_shape: h.async_generator_root_shape,
            async_generator_fn_root_shape: h.async_generator_fn_root_shape,
            array_buffer_root_shape: h.array_buffer_root_shape,
            shared_array_buffer_root_shape: h.shared_array_buffer_root_shape,
            typed_array_root_shapes: h.typed_array_root_shapes,
            data_view_root_shape: h.data_view_root_shape,
            weak_map_root_shape: h.weak_map_root_shape,
            weak_set_root_shape: h.weak_set_root_shape,
            weak_ref_root_shape: h.weak_ref_root_shape,
            iter_result_shape: h.iter_result_shape,

            global_obj: vm.global_obj,
            global_slots: vm.global_slots.clone(),
            orig_array_iter: vm.orig_array_iter,
            orig_string_iter: vm.orig_string_iter,
            orig_map_iter: vm.orig_map_iter,
            orig_set_iter: vm.orig_set_iter,
            orig_iter_proto_iter: vm.orig_iter_proto_iter,
        }
    }

    fn install(self, vm: &mut Vm) {
        let h = &mut vm.heap;
        h.object_proto = self.object_proto;
        h.array_proto = self.array_proto;
        h.function_proto = self.function_proto;
        h.string_proto = self.string_proto;
        h.number_proto = self.number_proto;
        h.map_proto = self.map_proto;
        h.set_proto = self.set_proto;
        h.date_proto = self.date_proto;
        h.regexp_proto = self.regexp_proto;
        h.error_proto = self.error_proto;
        h.type_error_proto = self.type_error_proto;
        h.reference_error_proto = self.reference_error_proto;
        h.range_error_proto = self.range_error_proto;
        h.syntax_error_proto = self.syntax_error_proto;
        h.uri_error_proto = self.uri_error_proto;
        h.eval_error_proto = self.eval_error_proto;
        h.promise_proto = self.promise_proto;
        h.iterator_proto = self.iterator_proto;
        h.async_iterator_proto = self.async_iterator_proto;
        h.generator_proto = self.generator_proto;
        h.generator_fn_proto = self.generator_fn_proto;
        h.async_generator_proto = self.async_generator_proto;
        h.async_generator_fn_proto = self.async_generator_fn_proto;
        h.boolean_proto = self.boolean_proto;
        h.symbol_proto = self.symbol_proto;
        h.bigint_proto = self.bigint_proto;
        h.array_buffer_proto = self.array_buffer_proto;
        h.shared_array_buffer_proto = self.shared_array_buffer_proto;
        h.typed_array_proto = self.typed_array_proto;
        h.typed_array_protos = self.typed_array_protos;
        h.data_view_proto = self.data_view_proto;
        h.weak_map_proto = self.weak_map_proto;
        h.weak_set_proto = self.weak_set_proto;
        h.weak_ref_proto = self.weak_ref_proto;

        h.plain_root_shape = self.plain_root_shape;
        h.array_root_shape = self.array_root_shape;
        vm.array_shape_id = self.array_root_shape;
        h.fn_root_shape = self.fn_root_shape;
        h.map_root_shape = self.map_root_shape;
        h.set_root_shape = self.set_root_shape;
        h.date_root_shape = self.date_root_shape;
        h.regexp_root_shape = self.regexp_root_shape;
        h.error_root_shape = self.error_root_shape;
        h.type_error_root_shape = self.type_error_root_shape;
        h.reference_error_root_shape = self.reference_error_root_shape;
        h.range_error_root_shape = self.range_error_root_shape;
        h.syntax_error_root_shape = self.syntax_error_root_shape;
        h.uri_error_root_shape = self.uri_error_root_shape;
        h.eval_error_root_shape = self.eval_error_root_shape;
        h.promise_root_shape = self.promise_root_shape;
        h.iterator_root_shape = self.iterator_root_shape;
        h.generator_root_shape = self.generator_root_shape;
        h.generator_fn_root_shape = self.generator_fn_root_shape;
        h.async_generator_root_shape = self.async_generator_root_shape;
        h.async_generator_fn_root_shape = self.async_generator_fn_root_shape;
        h.array_buffer_root_shape = self.array_buffer_root_shape;
        h.shared_array_buffer_root_shape = self.shared_array_buffer_root_shape;
        h.typed_array_root_shapes = self.typed_array_root_shapes;
        h.data_view_root_shape = self.data_view_root_shape;
        h.weak_map_root_shape = self.weak_map_root_shape;
        h.weak_set_root_shape = self.weak_set_root_shape;
        h.weak_ref_root_shape = self.weak_ref_root_shape;
        h.iter_result_shape = self.iter_result_shape;

        vm.global_obj = self.global_obj;
        vm.global_slots = self.global_slots;
        vm.orig_array_iter = self.orig_array_iter;
        vm.orig_string_iter = self.orig_string_iter;
        vm.orig_map_iter = self.orig_map_iter;
        vm.orig_set_iter = self.orig_set_iter;
        vm.orig_iter_proto_iter = self.orig_iter_proto_iter;
        sync_vm_realm_ptrs(vm);
    }

    fn collect_root_values(&self, out: &mut Vec<Value>) {
        for oid in [
            self.global_obj,
            self.object_proto,
            self.array_proto,
            self.function_proto,
            self.string_proto,
            self.number_proto,
            self.map_proto,
            self.set_proto,
            self.date_proto,
            self.regexp_proto,
            self.error_proto,
            self.type_error_proto,
            self.reference_error_proto,
            self.range_error_proto,
            self.syntax_error_proto,
            self.uri_error_proto,
            self.eval_error_proto,
            self.promise_proto,
            self.iterator_proto,
            self.async_iterator_proto,
            self.generator_proto,
            self.generator_fn_proto,
            self.async_generator_proto,
            self.async_generator_fn_proto,
            self.boolean_proto,
            self.symbol_proto,
            self.bigint_proto,
            self.array_buffer_proto,
            self.shared_array_buffer_proto,
            self.typed_array_proto,
            self.data_view_proto,
            self.weak_map_proto,
            self.weak_set_proto,
            self.weak_ref_proto,
        ] {
            if oid != INVALID_OBJ {
                out.push(Value::from_obj_id(oid));
            }
        }
        for oid in self.typed_array_protos {
            if oid != INVALID_OBJ {
                out.push(Value::from_obj_id(oid));
            }
        }
        for &v in &self.global_slots {
            if v.is_obj() {
                out.push(v);
            }
        }
    }
}

#[derive(Default)]
struct RealmRegistry {
    next_id: u32,
    active_id: u32,
    primary_wrapped: bool,
    realms: FxHashMap<u32, RealmSnapshot>,
}

thread_local! {
    static REALM_STORE: RefCell<RealmRegistry> = RefCell::new(RealmRegistry::default());
}

/// Clears all thread-local secondary realm snapshots (call between independent `Vm` runs).
pub fn clear_realm_registry() {
    REALM_STORE.with(|s| {
        let mut reg = s.borrow_mut();
        reg.realms.clear();
        reg.next_id = 0;
        reg.active_id = 0;
        reg.primary_wrapped = false;
    });
}

#[inline]
fn sync_vm_realm_ptrs(vm: &mut Vm) {
    vm.objects_ptr = vm.heap.objects.as_ptr();
    vm.objects_len = vm.heap.objects.len();
    vm.global_slots_ptr = vm.global_slots.as_ptr();
    vm.global_slots_len = vm.global_slots.len();
    vm.array_headers_ptr = vm.heap.array_headers.as_ptr();
    vm.overflow_headers_ptr = vm.heap.overflow_headers.as_ptr();
    vm.strings_ptr = vm.heap.strings.as_ptr();
    vm.has_sparse_arrays = (!vm.heap.array_sparse_lengths.is_empty()) as u8;
    vm.bump_proto_epoch();
}

fn with_activated_realm<R>(
    vm: &mut Vm,
    realm_id: u32,
    f: impl FnOnce(&mut Vm) -> R,
) -> R {
    let prev_id = REALM_STORE.with(|s| s.borrow().active_id);
    if realm_id == prev_id {
        return f(vm);
    }
    let maybe_target = REALM_STORE.with(|s| s.borrow_mut().realms.remove(&realm_id));
    let Some(target_snap) = maybe_target else {
        return f(vm);
    };
    let shared_in = capture_shared_vm_stores(vm);
    let prev_snap = RealmSnapshot::capture(vm);
    REALM_STORE.with(|s| {
        let mut reg = s.borrow_mut();
        reg.realms.insert(prev_id, prev_snap);
        reg.active_id = realm_id;
    });
    target_snap.install(vm);
    apply_shared_vm_stores(vm, &shared_in);
    let res = f(vm);
    let shared_out = capture_shared_vm_stores(vm);
    let updated_target = RealmSnapshot::capture(vm);
    let prev_snap_back = REALM_STORE.with(|s| {
        let mut reg = s.borrow_mut();
        reg.realms.insert(realm_id, updated_target);
        reg.active_id = prev_id;
        reg.realms.remove(&prev_id)
    });
    if let Some(snap) = prev_snap_back {
        snap.install(vm);
    }
    apply_shared_vm_stores(vm, &shared_out);
    res
}

fn eval_source_in_active_realm(vm: &mut Vm, src: &str) -> Result<Value, Value> {
    let ast = kodra_parser::parse(src, &mut vm.interner)
        .map_err(|e| throw_error_kind(vm, "SyntaxError", e.to_string()))?;
    let compiled = kodra_bytecode::compile(&ast, &mut vm.interner)
        .map_err(|e| throw_error_kind(vm, "SyntaxError", e.to_string()))?;
    vm.run_program(compiled).map_err(|re| {
        if re.thrown != Value::UNDEFINED && re.thrown != Value::EMPTY {
            re.thrown
        } else {
            throw_error_kind(vm, "Error", re.message)
        }
    })
}

fn native_realm_invoke(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let rid = args.first().and_then(|v| v.as_int()).unwrap_or(0) as u32;
    let orig_fn = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let call_this = args.get(2).copied().unwrap_or(Value::UNDEFINED);
    let arguments_val = args.get(3).copied().unwrap_or(Value::UNDEFINED);
    let mode = args.get(4).and_then(|v| v.as_int()).unwrap_or(0);
    let is_proxy = mode == 1;
    let is_method = mode == 2;

    let call_args: Vec<Value> = if let Some(aoid) = arguments_val.as_obj_id() {
        let obj = vm.heap.objects[aoid as usize];
        if obj.kind == ObjKind::Array {
            vm.heap.arrays[obj.extra as usize].clone()
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };

    // Determine whether the enclosing JS wrapper closure was invoked via `new`.
    // Prefer the explicit `new.target !== void 0` boolean passed by `wrapCtor`/`wrapMethod`
    // (100% accurate even when Baseline/Apex inline `Op::Construct` elides `active_frames` push).
    let is_construct = args
        .get(5)
        .and_then(|v| v.as_bool())
        .unwrap_or_else(|| {
            vm.active_frames
                .iter()
                .rev()
                .find(|f| (f.flags & FRAME_NATIVE) == 0)
                .is_some_and(|f| (f.flags & FRAME_CONSTRUCT) != 0)
        });

    if is_proxy && !is_construct {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Constructor Proxy requires 'new'",
        ));
    }
    if is_method && is_construct {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Function is not a constructor",
        ));
    }

    let root_mark = vm.temp_roots.len();
    vm.temp_roots.push(orig_fn);
    vm.temp_roots.push(call_this);
    vm.temp_roots.extend_from_slice(&call_args);

    let res = with_activated_realm(vm, rid, |vm| {
        if is_construct {
            vm.construct_value(orig_fn, &call_args)
        } else {
            vm.call_value(orig_fn, call_this, &call_args)
        }
    });

    vm.temp_roots.truncate(root_mark);
    res
}

fn native_realm_eval(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let rid = args.first().and_then(|v| v.as_int()).unwrap_or(0) as u32;
    let src_val = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let is_script = args.get(2).and_then(|v| v.as_int()).unwrap_or(0) == 1;

    if !is_script && !src_val.is_str() {
        return Ok(src_val);
    }
    let src = if let Some(sid) = src_val.as_str_id() {
        vm.heap.str_ref(sid).to_owned()
    } else {
        to_string_checked(vm, src_val)?
    };
    with_activated_realm(vm, rid, |vm| eval_source_in_active_realm(vm, &src))
}

fn ensure_realm_wrap_factories(vm: &mut Vm) -> Result<(Value, Value, Value), Value> {
    let a_wc = vm.interner.intern(GLOBAL_REALM_WRAP_CTOR);
    let a_we = vm.interner.intern(GLOBAL_REALM_WRAP_EVAL);
    let a_wm = vm.interner.intern(GLOBAL_REALM_WRAP_METHOD);
    if let (Some(wc), Some(we), Some(wm)) = (
        vm.get_global(a_wc),
        vm.get_global(a_we),
        vm.get_global(a_wm),
    ) {
        if wc.is_obj() && we.is_obj() && wm.is_obj() {
            return Ok((wc, we, wm));
        }
    }
    let factory_src = r#"(function(invokeNative, evalNative) {
  function wrapCtor(rid, origFn, isProxy) {
    if (isProxy) {
      return function Proxy(...args) {
        return invokeNative(rid, origFn, this, args, 1, new.target !== void 0);
      };
    }
    return function(...args) {
      return invokeNative(rid, origFn, this, args, 0, new.target !== void 0);
    };
  }
  function wrapEval(rid, isScript) {
    return function(src) {
      return evalNative(rid, src, isScript);
    };
  }
  function wrapMethod(rid, origFn) {
    return function(...args) {
      return invokeNative(rid, origFn, this, args, 2, new.target !== void 0);
    };
  }
  return [wrapCtor, wrapEval, wrapMethod];
})"#;
    let factory_fn = eval_source_in_active_realm(vm, factory_src)?;
    let invoke_atom = vm.interner.intern("__kodra_realm_invoke");
    let eval_atom = vm.interner.intern("__kodra_realm_eval");
    let invoke_fn = Value::from_obj_id(vm.heap.alloc_native_fn(invoke_atom, native_realm_invoke));
    let eval_fn = Value::from_obj_id(vm.heap.alloc_native_fn(eval_atom, native_realm_eval));
    let triple = vm.call_value(factory_fn, Value::UNDEFINED, &[invoke_fn, eval_fn])?;
    let triple_oid = triple.as_obj_id().ok_or_else(|| {
        throw_error_kind(vm, "Error", "Failed to initialize realm wrapper factories")
    })?;
    let extra = vm.heap.objects[triple_oid as usize].extra as usize;
    let wc = vm.heap.arrays[extra][0];
    let we = vm.heap.arrays[extra][1];
    let wm = vm.heap.arrays[extra][2];
    vm.set_global(a_wc, wc);
    vm.set_global(a_we, we);
    vm.set_global(a_wm, wm);
    Ok((wc, we, wm))
}

fn wrap_one_realm_method(
    vm: &mut Vm,
    wrap_method_fn: Value,
    rid: u32,
    realm_global_val: Value,
    orig_val: Value,
) -> Result<Value, Value> {
    let rid_val = Value::from_int(rid as i32);
    let wrapped = vm.call_value(wrap_method_fn, Value::UNDEFINED, &[rid_val, orig_val])?;
    if let Some(w_oid) = wrapped.as_obj_id() {
        vm.heap.set_proto(w_oid, vm.heap.function_proto);
        vm.heap.delete_own_prop(w_oid, atoms::PROTOTYPE);
        if let Some(orig_oid) = orig_val.as_obj_id() {
            copy_own_props_and_accessors(vm, orig_oid, w_oid);
        }
        let a_realm = vm.interner.intern(PROP_REALM_GLOBAL);
        let a_rid = vm.interner.intern(PROP_REALM_ID);
        let a_non_ctor = vm.interner.intern(PROP_REALM_NON_CTOR);
        vm.heap.set_own_prop(w_oid, a_realm, realm_global_val);
        vm.heap.set_own_prop(w_oid, a_rid, rid_val);
        vm.heap.set_own_prop(w_oid, a_non_ctor, Value::TRUE);
    }
    Ok(wrapped)
}

fn wrap_realm_proto_accessors_and_methods(
    vm: &mut Vm,
    wrap_method_fn: Value,
    rid: u32,
    realm_global_val: Value,
    wrap_proto_methods: bool,
) -> Result<(), Value> {
    // 1. Wrap `Error.prototype.stack` accessor so cross-realm calls check each realm's
    //    own `%Error.prototype%` without infinite recursion and throw the setter's realm `TypeError`.
    let err_proto = vm.heap.error_proto;
    if err_proto != INVALID_OBJ {
        let a_stack = vm.interner.intern("stack");
        if let Some(mut acc) = vm.heap.accessors.get(&(err_proto, a_stack)).cloned() {
            if let Some(g) = acc.getter {
                acc.getter = Some(wrap_one_realm_method(
                    vm,
                    wrap_method_fn,
                    rid,
                    realm_global_val,
                    g,
                )?);
            }
            if let Some(s) = acc.setter {
                acc.setter = Some(wrap_one_realm_method(
                    vm,
                    wrap_method_fn,
                    rid,
                    realm_global_val,
                    s,
                )?);
            }
            vm.heap.insert_accessor(err_proto, a_stack, acc);
        }
    }

    // 2. Wrap `RegExp.prototype` flag/source getters so cross-realm checks against
    //    `%RegExp.prototype%` throw the getter's realm `TypeError`.
    let re_proto = vm.heap.regexp_proto;
    if re_proto != INVALID_OBJ {
        for name in [
            "dotAll",
            "global",
            "hasIndices",
            "ignoreCase",
            "multiline",
            "source",
            "sticky",
            "unicode",
            "unicodeSets",
            "flags",
        ] {
            let a = vm.interner.intern(name);
            if let Some(mut acc) = vm.heap.accessors.get(&(re_proto, a)).cloned() {
                if let Some(g) = acc.getter {
                    acc.getter = Some(wrap_one_realm_method(
                        vm,
                        wrap_method_fn,
                        rid,
                        realm_global_val,
                        g,
                    )?);
                }
                vm.heap.insert_accessor(re_proto, a, acc);
            }
        }
    }

    if wrap_proto_methods {
        // 3. Wrap `Function.prototype.{apply,call,bind}` and `String.prototype.{toString,valueOf}`
        //    so brand-check and arg-validation TypeErrors originate from the method's own realm.
        let fn_proto = vm.heap.function_proto;
        if fn_proto != INVALID_OBJ {
            for name in ["apply", "call", "bind"] {
                let a = vm.interner.intern(name);
                if let Some(orig) = vm.heap.get_own_prop(fn_proto, a) {
                    let attrs = get_prop_attrs(vm, fn_proto, a);
                    let wrapped =
                        wrap_one_realm_method(vm, wrap_method_fn, rid, realm_global_val, orig)?;
                    vm.heap.set_own_prop(fn_proto, a, wrapped);
                    if let Some((w, e, c)) = attrs {
                        set_prop_attrs(vm, fn_proto, a, w, e, c);
                    }
                }
            }
        }
        let str_proto = vm.heap.string_proto;
        if str_proto != INVALID_OBJ {
            for name in ["toString", "valueOf"] {
                let a = vm.interner.intern(name);
                if let Some(orig) = vm.heap.get_own_prop(str_proto, a) {
                    let attrs = get_prop_attrs(vm, str_proto, a);
                    let wrapped =
                        wrap_one_realm_method(vm, wrap_method_fn, rid, realm_global_val, orig)?;
                    vm.heap.set_own_prop(str_proto, a, wrapped);
                    if let Some((w, e, c)) = attrs {
                        set_prop_attrs(vm, str_proto, a, w, e, c);
                    }
                }
            }
        }
    }
    Ok(())
}

fn copy_own_props_and_accessors(vm: &mut Vm, src_oid: u32, dst_oid: u32) {
    let shape_id = vm.heap.objects[src_oid as usize].shape;
    let keys = vm.heap.shapes.get(shape_id).prop_order.clone();
    for (slot, &k) in keys.iter().enumerate() {
        let v = vm.heap.get_slot(src_oid, slot as u16);
        let attrs = get_prop_attrs(vm, src_oid, k);
        vm.heap.set_own_prop(dst_oid, k, v);
        if let Some((w, e, c)) = attrs {
            set_prop_attrs(vm, dst_oid, k, w, e, c);
        }
    }
    let accs: Vec<(Atom, crate::heap::Accessor)> = vm
        .heap
        .accessors
        .iter()
        .filter_map(|(&(o, a), acc)| if o == src_oid { Some((a, acc.clone())) } else { None })
        .collect();
    for (a, acc) in accs {
        let attrs = get_prop_attrs(vm, src_oid, a);
        vm.heap.insert_accessor(dst_oid, a, acc);
        vm.heap.objects[dst_oid as usize].flags |= FLAG_HAS_OWN_META;
        if let Some((w, e, c)) = attrs {
            set_prop_attrs(vm, dst_oid, a, w, e, c);
        }
    }
}

fn hydrate_active_realm_protos(vm: &mut Vm) {
    let lookup_proto = |vm: &Vm, name: &str| -> Option<u32> {
        let a = vm.interner.lookup(name)?;
        let ctor_oid = vm.get_global(a)?.as_obj_id()?;
        vm.heap
            .get_own_prop(ctor_oid, atoms::PROTOTYPE)?
            .as_obj_id()
    };
    if let Some(p) = lookup_proto(vm, "TypeError") {
        vm.heap.type_error_proto = p;
        vm.heap.type_error_root_shape = vm.heap.shapes.root_for_proto(p);
    }
    if let Some(p) = lookup_proto(vm, "ReferenceError") {
        vm.heap.reference_error_proto = p;
        vm.heap.reference_error_root_shape = vm.heap.shapes.root_for_proto(p);
    }
    if let Some(p) = lookup_proto(vm, "RangeError") {
        vm.heap.range_error_proto = p;
        vm.heap.range_error_root_shape = vm.heap.shapes.root_for_proto(p);
    }
    if let Some(p) = lookup_proto(vm, "SyntaxError") {
        vm.heap.syntax_error_proto = p;
        vm.heap.syntax_error_root_shape = vm.heap.shapes.root_for_proto(p);
    }
    if let Some(p) = lookup_proto(vm, "URIError") {
        vm.heap.uri_error_proto = p;
        vm.heap.uri_error_root_shape = vm.heap.shapes.root_for_proto(p);
    }
    if let Some(p) = lookup_proto(vm, "EvalError") {
        vm.heap.eval_error_proto = p;
        vm.heap.eval_error_root_shape = vm.heap.shapes.root_for_proto(p);
    }
    if let Some(p) = lookup_proto(vm, "Boolean") {
        vm.heap.boolean_proto = p;
    }
    if let Some(p) = lookup_proto(vm, "Symbol") {
        vm.heap.symbol_proto = p;
    }
    if vm.heap.iterator_proto != INVALID_OBJ {
        vm.heap.iterator_root_shape = vm.heap.shapes.root_for_proto(vm.heap.iterator_proto);
    }
    vm.heap.iter_result_shape = vm
        .heap
        .shapes
        .shape_for_keys(vm.heap.object_proto, &[atoms::VALUE, atoms::DONE]);

    let sa = sym_key_atom(vm, SYM_ITERATOR);
    vm.orig_array_iter = vm.heap.get_own_prop(vm.heap.array_proto, sa);
    vm.orig_string_iter = vm.heap.get_own_prop(vm.heap.string_proto, sa);
    vm.orig_map_iter = vm.heap.get_own_prop(vm.heap.map_proto, sa);
    vm.orig_set_iter = vm.heap.get_own_prop(vm.heap.set_proto, sa);
    if vm.heap.iterator_proto != INVALID_OBJ {
        vm.orig_iter_proto_iter = vm.heap.get_own_prop(vm.heap.iterator_proto, sa);
    }
}

/// Creates a fresh secondary ECMAScript Realm inside the same `Vm` heap and returns a
/// Test262 `$262`-compatible realm host object (`{ global, evalScript, createRealm, detachArrayBuffer, gc }`).
pub fn create_realm(vm: &mut Vm) -> Result<Value, Value> {
    // 1. Ensure helper wrap factories exist in the caller realm BEFORE swapping realms.
    let (wrap_ctor_fn, wrap_eval_fn, wrap_method_fn) = ensure_realm_wrap_factories(vm)?;
    let root_mark = vm.temp_roots.len();
    vm.temp_roots.push(wrap_ctor_fn);
    vm.temp_roots.push(wrap_eval_fn);
    vm.temp_roots.push(wrap_method_fn);

    // Lazily wrap primary realm (rid = 0) prototype accessors so reverse cross-realm calls
    // (secondary realm -> primary realm prototype) activate realm 0 cleanly without recursion.
    let need_primary_wrap = REALM_STORE.with(|s| {
        let reg = s.borrow();
        !reg.primary_wrapped && reg.active_id == 0
    });
    if need_primary_wrap {
        let primary_global_val = Value::from_obj_id(vm.global_obj);
        if let Err(e) = wrap_realm_proto_accessors_and_methods(
            vm,
            wrap_method_fn,
            0,
            primary_global_val,
            false,
        ) {
            vm.temp_roots.truncate(root_mark);
            return Err(e);
        }
        REALM_STORE.with(|s| s.borrow_mut().primary_wrapped = true);
    }

    let shared_stores = capture_shared_vm_stores(vm);
    let caller_snap = RealmSnapshot::capture(vm);
    let saved_symbols = std::mem::take(&mut vm.heap.symbols);

    // Prepare clean global_slots & reset Heap proto caches so `install_builtins` builds a
    // brand-new, completely distinct set of intrinsics for the secondary realm.
    vm.global_slots = vec![Value::EMPTY; caller_snap.global_slots.len()];
    apply_shared_vm_stores(vm, &shared_stores);
    vm.heap.object_proto = INVALID_OBJ;
    vm.heap.array_proto = INVALID_OBJ;
    vm.heap.function_proto = INVALID_OBJ;
    vm.heap.string_proto = INVALID_OBJ;
    vm.heap.number_proto = INVALID_OBJ;
    vm.heap.map_proto = INVALID_OBJ;
    vm.heap.set_proto = INVALID_OBJ;
    vm.heap.date_proto = INVALID_OBJ;
    vm.heap.regexp_proto = INVALID_OBJ;
    vm.heap.error_proto = INVALID_OBJ;
    vm.heap.type_error_proto = INVALID_OBJ;
    vm.heap.reference_error_proto = INVALID_OBJ;
    vm.heap.range_error_proto = INVALID_OBJ;
    vm.heap.syntax_error_proto = INVALID_OBJ;
    vm.heap.uri_error_proto = INVALID_OBJ;
    vm.heap.eval_error_proto = INVALID_OBJ;
    vm.heap.promise_proto = INVALID_OBJ;
    vm.heap.iterator_proto = INVALID_OBJ;
    vm.heap.async_iterator_proto = INVALID_OBJ;
    vm.heap.boolean_proto = INVALID_OBJ;
    vm.heap.symbol_proto = INVALID_OBJ;
    vm.heap.bigint_proto = INVALID_OBJ;
    vm.heap.array_buffer_proto = INVALID_OBJ;
    vm.heap.shared_array_buffer_proto = INVALID_OBJ;
    vm.heap.typed_array_proto = INVALID_OBJ;
    vm.heap.typed_array_protos = [INVALID_OBJ; TypedArrayKind::COUNT];
    vm.heap.data_view_proto = INVALID_OBJ;
    vm.heap.weak_map_proto = INVALID_OBJ;
    vm.heap.weak_set_proto = INVALID_OBJ;
    vm.heap.weak_ref_proto = INVALID_OBJ;
    vm.heap.type_error_root_shape = 0;
    vm.heap.reference_error_root_shape = 0;
    vm.heap.range_error_root_shape = 0;
    vm.heap.syntax_error_root_shape = 0;
    vm.heap.uri_error_root_shape = 0;
    vm.heap.eval_error_root_shape = 0;
    vm.heap.iterator_root_shape = 0;
    sync_vm_realm_ptrs(vm);

    crate::builtins::install_builtins(vm);
    vm.heap.symbols = saved_symbols;
    hydrate_active_realm_protos(vm);
    crate::intl::materialize_all_protos(vm);

    let other_global = vm.global_obj;
    let other_global_val = Value::from_obj_id(other_global);
    let rid = REALM_STORE.with(|s| {
        let mut reg = s.borrow_mut();
        reg.next_id += 1;
        reg.next_id
    });
    let rid_val = Value::from_int(rid as i32);

    // Tag `other.Function.prototype`, `other.Object.prototype`, and `other_global` with `"\x01realm"`.
    let a_realm = vm.interner.intern(PROP_REALM_GLOBAL);
    let a_orig = vm.interner.intern(PROP_REALM_ORIG_CTOR);
    let a_rid = vm.interner.intern(PROP_REALM_ID);
    let a_is_proxy = vm.interner.intern(PROP_REALM_IS_PROXY);
    let a_non_ctor = vm.interner.intern(PROP_REALM_NON_CTOR);
    vm.heap
        .set_own_prop(vm.heap.function_proto, a_realm, other_global_val);
    vm.heap
        .set_own_prop(vm.heap.object_proto, a_realm, other_global_val);
    vm.heap
        .set_own_prop(other_global, a_realm, other_global_val);

    // Wrap realm constructors so calling/constructing them from another realm activates this realm!
    let wrap_names: &[(&str, bool, bool)] = &[
        ("Object", false, false),
        ("Function", false, false),
        ("Array", false, false),
        ("String", false, false),
        ("Number", false, false),
        ("Boolean", false, false),
        ("Symbol", false, true),
        ("BigInt", false, false),
        ("Date", false, false),
        ("RegExp", false, false),
        ("Map", false, false),
        ("Set", false, false),
        ("WeakMap", false, false),
        ("WeakSet", false, false),
        ("WeakRef", false, false),
        ("Promise", false, false),
        ("Error", false, false),
        ("TypeError", false, false),
        ("RangeError", false, false),
        ("ReferenceError", false, false),
        ("SyntaxError", false, false),
        ("EvalError", false, false),
        ("URIError", false, false),
        ("AggregateError", false, false),
        ("ArrayBuffer", false, false),
        ("SharedArrayBuffer", false, false),
        ("DataView", false, false),
        ("Int8Array", false, false),
        ("Uint8Array", false, false),
        ("Uint8ClampedArray", false, false),
        ("Int16Array", false, false),
        ("Uint16Array", false, false),
        ("Int32Array", false, false),
        ("Uint32Array", false, false),
        ("Float16Array", false, false),
        ("Float32Array", false, false),
        ("Float64Array", false, false),
        ("BigInt64Array", false, false),
        ("BigUint64Array", false, false),
        ("Proxy", true, false),
    ];

    let mut wrap_err: Option<Value> = None;
    for &(name, is_proxy, non_ctor) in wrap_names {
        let atom = vm.interner.intern(name);
        let Some(orig_val) = vm.heap.get_own_prop(other_global, atom) else {
            continue;
        };
        let Some(orig_oid) = orig_val.as_obj_id() else {
            continue;
        };
        let wrapped = match vm.call_value(
            wrap_ctor_fn,
            Value::UNDEFINED,
            &[rid_val, orig_val, Value::from_bool(is_proxy)],
        ) {
            Ok(v) => v,
            Err(e) => {
                wrap_err = Some(e);
                break;
            }
        };
        if let Some(w_oid) = wrapped.as_obj_id() {
            let orig_proto_chain = vm.heap.get_proto(orig_oid);
            if orig_proto_chain != INVALID_OBJ {
                vm.heap.set_proto(w_oid, orig_proto_chain);
            }
            copy_own_props_and_accessors(vm, orig_oid, w_oid);
            if is_proxy {
                vm.heap.delete_own_prop(w_oid, atoms::PROTOTYPE);
                vm.heap.set_own_prop(w_oid, a_is_proxy, Value::TRUE);
            }
            if non_ctor {
                vm.heap.set_own_prop(w_oid, a_non_ctor, Value::TRUE);
            }
            vm.heap.set_own_prop(w_oid, a_realm, other_global_val);
            vm.heap.set_own_prop(w_oid, a_orig, orig_val);
            vm.heap.set_own_prop(w_oid, a_rid, rid_val);

            // Re-point `proto.constructor` to `wrapped` so `x.constructor === other.Ctor`!
            if let Some(p_oid) = vm
                .heap
                .get_own_prop(w_oid, atoms::PROTOTYPE)
                .and_then(Value::as_obj_id)
            {
                vm.heap.set_own_prop(p_oid, atoms::CONSTRUCTOR, wrapped);
                set_prop_attrs(vm, p_oid, atoms::CONSTRUCTOR, true, false, true);
            }

            vm.set_global(atom, wrapped);
            vm.heap.set_own_prop(other_global, atom, wrapped);
            set_prop_attrs(vm, other_global, atom, true, false, true);
        }
    }

    // Wrap realm prototype accessors & non-generic methods (Error.prototype.stack, RegExp.prototype
    // flag getters, Function.prototype.{apply,call,bind}, String.prototype.{toString,valueOf}).
    if wrap_err.is_none() {
        if let Err(e) = wrap_realm_proto_accessors_and_methods(
            vm,
            wrap_method_fn,
            rid,
            other_global_val,
            true,
        ) {
            wrap_err = Some(e);
        }
    }

    // Wrap `other.eval` and build `realm.evalScript`
    let mut realm_eval_script_val = Value::UNDEFINED;
    if wrap_err.is_none() {
        match vm.call_value(wrap_eval_fn, Value::UNDEFINED, &[rid_val, Value::from_int(0)]) {
            Ok(ev_val) => {
                if let Some(eoid) = ev_val.as_obj_id() {
                    def_fn_meta(vm, eoid, "eval", 1);
                    vm.heap.set_own_prop(eoid, a_realm, other_global_val);
                    vm.heap.set_own_prop(eoid, a_non_ctor, Value::TRUE);
                }
                let a_eval = vm.interner.intern("eval");
                vm.set_global(a_eval, ev_val);
                vm.heap.set_own_prop(other_global, a_eval, ev_val);
                set_prop_attrs(vm, other_global, a_eval, true, false, true);
            }
            Err(e) => wrap_err = Some(e),
        }
    }
    if wrap_err.is_none() {
        match vm.call_value(wrap_eval_fn, Value::UNDEFINED, &[rid_val, Value::from_int(1)]) {
            Ok(es_val) => {
                if let Some(eoid) = es_val.as_obj_id() {
                    def_fn_meta(vm, eoid, "evalScript", 1);
                    vm.heap.set_own_prop(eoid, a_realm, other_global_val);
                    vm.heap.set_own_prop(eoid, a_non_ctor, Value::TRUE);
                }
                realm_eval_script_val = es_val;
            }
            Err(e) => wrap_err = Some(e),
        }
    }

    // Build the `$262` host object for the secondary realm and install it on `other_global.$262`
    let realm_host_oid = alloc_t262_host_obj(vm, other_global, realm_eval_script_val);
    let realm_host_val = Value::from_obj_id(realm_host_oid);
    let a_262 = vm.interner.intern("$262");
    vm.set_global(a_262, realm_host_val);
    vm.heap.set_own_prop(other_global, a_262, realm_host_val);

    // Capture the completed secondary realm snapshot & restore the caller realm!
    let shared_after = capture_shared_vm_stores(vm);
    let other_snap = RealmSnapshot::capture(vm);
    let mut new_roots = Vec::new();
    other_snap.collect_root_values(&mut new_roots);
    new_roots.push(realm_host_val);

    caller_snap.install(vm);
    apply_shared_vm_stores(vm, &shared_after);

    // Pin all secondary-realm roots on the caller's global object so GC never sweeps live realms!
    let a_roots = vm.interner.intern(GLOBAL_REALM_ROOTS);
    if let Some(existing_oid) = vm
        .heap
        .get_own_prop(vm.global_obj, a_roots)
        .and_then(Value::as_obj_id)
    {
        let extra = vm.heap.ensure_owned_array_id(existing_oid) as usize;
        vm.heap.arrays[extra].extend_from_slice(&new_roots);
    } else {
        let arr_oid = vm.heap.alloc_array(new_roots);
        vm.heap
            .set_own_prop(vm.global_obj, a_roots, Value::from_obj_id(arr_oid));
    }

    REALM_STORE.with(|s| {
        s.borrow_mut().realms.insert(rid, other_snap);
    });

    vm.temp_roots.truncate(root_mark);
    if let Some(e) = wrap_err {
        return Err(e);
    }
    Ok(realm_host_val)
}

fn host_262_detach_array_buffer(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let ab = args.first().copied().unwrap_or(Value::UNDEFINED);
    crate::typed_array::detach_array_buffer(vm, ab)?;
    Ok(Value::UNDEFINED)
}

fn host_262_gc(vm: &mut Vm, _this: Value, _args: &[Value]) -> Result<Value, Value> {
    let _ = vm.collect_garbage();
    Ok(Value::UNDEFINED)
}

fn host_262_eval_script(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let src_val = args.first().copied().unwrap_or(Value::UNDEFINED);
    let src = if let Some(sid) = src_val.as_str_id() {
        vm.heap.str_ref(sid).to_owned()
    } else {
        to_string_checked(vm, src_val)?
    };
    eval_source_in_active_realm(vm, &src)
}

fn host_262_create_realm(vm: &mut Vm, _this: Value, _args: &[Value]) -> Result<Value, Value> {
    create_realm(vm)
}

fn alloc_t262_host_obj(vm: &mut Vm, global_oid: u32, eval_script_override: Value) -> u32 {
    let host_oid = vm.heap.alloc_plain_obj();
    let a_global = vm.interner.intern("global");
    vm.heap
        .set_own_prop(host_oid, a_global, Value::from_obj_id(global_oid));
    def_fn_named_len(
        vm,
        host_oid,
        "detachArrayBuffer",
        1,
        host_262_detach_array_buffer,
    );
    def_fn_named_len(vm, host_oid, "gc", 0, host_262_gc);
    def_fn_named_len(vm, host_oid, "createRealm", 0, host_262_create_realm);
    if eval_script_override.is_obj() {
        let a_es = vm.interner.intern("evalScript");
        vm.heap.set_own_prop(host_oid, a_es, eval_script_override);
        set_prop_attrs(vm, host_oid, a_es, true, false, true);
    } else {
        def_fn_named_len(vm, host_oid, "evalScript", 1, host_262_eval_script);
    }
    host_oid
}

/// Installs the Test262 `$262` host global object (`global`, `detachArrayBuffer`, `gc`,
/// `evalScript`, `createRealm`) on `vm`. Zero multi-realm overhead until `createRealm()` is called.
pub fn install_test262_host_object(vm: &mut Vm) {
    let host_oid = alloc_t262_host_obj(vm, vm.global_obj, Value::UNDEFINED);
    let host_val = Value::from_obj_id(host_oid);
    let a_262 = vm.interner.intern("$262");
    vm.set_global(a_262, host_val);
    vm.heap.set_own_prop(vm.global_obj, a_262, host_val);
    set_prop_attrs(vm, vm.global_obj, a_262, true, false, true);
}

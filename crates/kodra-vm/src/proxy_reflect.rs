//! ES2025 `Proxy`, `Reflect`, `WeakMap`, `WeakSet`, and `WeakRef` runtime & builtins.

use crate::value::Value;
use crate::vm::Vm;

pub(crate) fn install_proxy_reflect_weak_builtins(_vm: &mut Vm) {}

pub(crate) fn proxy_get(
    vm: &mut Vm,
    _proxy_oid: u32,
    _key: Value,
    _receiver: Value,
) -> Result<Value, Value> {
    Err(vm.throw_type_error("Proxy trap not yet implemented"))
}

pub(crate) fn proxy_set(
    vm: &mut Vm,
    _proxy_oid: u32,
    _key: Value,
    _val: Value,
    _receiver: Value,
) -> Result<bool, Value> {
    Err(vm.throw_type_error("Proxy trap not yet implemented"))
}

pub(crate) fn proxy_has(vm: &mut Vm, _proxy_oid: u32, _key: Value) -> Result<bool, Value> {
    Err(vm.throw_type_error("Proxy trap not yet implemented"))
}

pub(crate) fn proxy_delete(vm: &mut Vm, _proxy_oid: u32, _key: Value) -> Result<bool, Value> {
    Err(vm.throw_type_error("Proxy trap not yet implemented"))
}

pub(crate) fn proxy_apply(
    vm: &mut Vm,
    _proxy_oid: u32,
    _this_arg: Value,
    _args: &[Value],
) -> Result<Value, Value> {
    Err(vm.throw_type_error("Proxy trap not yet implemented"))
}

pub(crate) fn proxy_construct(
    vm: &mut Vm,
    _proxy_oid: u32,
    _args: &[Value],
    _new_target: Value,
) -> Result<Value, Value> {
    Err(vm.throw_type_error("Proxy trap not yet implemented"))
}

pub(crate) fn proxy_own_keys(vm: &mut Vm, _proxy_oid: u32) -> Result<Vec<Value>, Value> {
    Err(vm.throw_type_error("Proxy trap not yet implemented"))
}

pub(crate) fn proxy_get_own_prop_desc(
    vm: &mut Vm,
    _proxy_oid: u32,
    _key: Value,
) -> Result<Value, Value> {
    Err(vm.throw_type_error("Proxy trap not yet implemented"))
}

pub(crate) fn proxy_define_prop(
    vm: &mut Vm,
    _proxy_oid: u32,
    _key: Value,
    _desc: Value,
) -> Result<bool, Value> {
    Err(vm.throw_type_error("Proxy trap not yet implemented"))
}

pub(crate) fn proxy_get_proto(vm: &mut Vm, _proxy_oid: u32) -> Result<Value, Value> {
    Err(vm.throw_type_error("Proxy trap not yet implemented"))
}

pub(crate) fn proxy_set_proto(vm: &mut Vm, _proxy_oid: u32, _proto: Value) -> Result<bool, Value> {
    Err(vm.throw_type_error("Proxy trap not yet implemented"))
}

pub(crate) fn proxy_is_extensible(vm: &mut Vm, _proxy_oid: u32) -> Result<bool, Value> {
    Err(vm.throw_type_error("Proxy trap not yet implemented"))
}

pub(crate) fn proxy_prevent_extensions(vm: &mut Vm, _proxy_oid: u32) -> Result<bool, Value> {
    Err(vm.throw_type_error("Proxy trap not yet implemented"))
}

pub(crate) fn proxy_is_callable(vm: &Vm, proxy_oid: u32) -> bool {
    let extra = vm.heap.objects[proxy_oid as usize].extra as usize;
    let p = &vm.heap.proxies[extra];
    if p.revoked {
        return false;
    }
    let t = &vm.heap.objects[p.target as usize];
    matches!(
        t.kind,
        crate::heap::ObjKind::Closure
            | crate::heap::ObjKind::NativeFn
            | crate::heap::ObjKind::BoundFn
    ) || (t.kind == crate::heap::ObjKind::Proxy && proxy_is_callable(vm, p.target))
}

pub(crate) fn proxy_is_array(vm: &mut Vm, proxy_oid: u32) -> Result<bool, Value> {
    let extra = vm.heap.objects[proxy_oid as usize].extra as usize;
    let p = vm.heap.proxies[extra];
    if p.revoked {
        return Err(vm.throw_type_error("Cannot perform 'isArray' on a proxy that has been revoked"));
    }
    let t = vm.heap.objects[p.target as usize];
    if t.kind == crate::heap::ObjKind::Proxy {
        return proxy_is_array(vm, p.target);
    }
    Ok(t.kind == crate::heap::ObjKind::Array)
}

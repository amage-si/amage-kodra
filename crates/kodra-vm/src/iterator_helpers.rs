//! ES2025/2026 Iterator Helpers (`Iterator`, `Iterator.from`, `Iterator.concat`,
//! `Iterator.prototype.{map, filter, take, drop, flatMap, reduce, toArray, forEach, some, every, find}`,
//! `Iterator.prototype[Symbol.dispose]`, and `AsyncIteratorPrototype[Symbol.asyncDispose]`).

use crate::builtins::{
    self, alloc_builtin_fn, def_accessor_atom, def_fn_named_len, get_prop_atom_checked,
    get_sym_prop_val, has_own_key, is_callable, iterator_close_es, make_iter_result,
    make_rejected_promise, make_resolved_promise, promise_resolve_es, promise_then,
    proto_from_new_target, set_prop_atom_strict, set_prop_attrs, sym_key_atom, throw_error_kind,
    to_number_checked, SYM_ASYNC_DISPOSE, SYM_DISPOSE, SYM_ITERATOR, SYM_TO_STRING_TAG,
};
use crate::heap::{ObjKind, NO_EXTRA};
use crate::shape::INVALID_OBJ;
use crate::value::Value;
use crate::vm::Vm;
use kodra_ast::{atoms, Atom};

const KIND_MAP: i32 = 1;
const KIND_FILTER: i32 = 2;
const KIND_TAKE: i32 = 3;
const KIND_DROP: i32 = 4;
const KIND_FLAT_MAP: i32 = 5;
const KIND_CONCAT: i32 = 6;

const STATE_SUSPENDED_START: i32 = 0;
const STATE_SUSPENDED_YIELD: i32 = 1;
const STATE_EXECUTING: i32 = 2;
const STATE_COMPLETED: i32 = 3;

struct IterHelperAtoms {
    ctor_slot: Atom,
    wrap_proto_slot: Atom,
    helper_proto_slot: Atom,
    wrap_iter: Atom,
    wrap_next: Atom,
    kind: Atom,
    state: Atom,
    iter: Atom,
    next: Atom,
    func: Atom,
    counter: Atom,
    inner_iter: Atom,
    inner_next: Atom,
    extra: Atom,
}

fn helper_atoms(vm: &mut Vm) -> IterHelperAtoms {
    IterHelperAtoms {
        ctor_slot: vm.interner.intern("\x01iter_ctor"),
        wrap_proto_slot: vm.interner.intern("\x01wrap_iter_proto"),
        helper_proto_slot: vm.interner.intern("\x01iter_helper_proto"),
        wrap_iter: vm.interner.intern("\x01wrap_iter"),
        wrap_next: vm.interner.intern("\x01wrap_next"),
        kind: vm.interner.intern("\x01ih_kind"),
        state: vm.interner.intern("\x01ih_state"),
        iter: vm.interner.intern("\x01ih_iter"),
        next: vm.interner.intern("\x01ih_next"),
        func: vm.interner.intern("\x01ih_fn"),
        counter: vm.interner.intern("\x01ih_counter"),
        inner_iter: vm.interner.intern("\x01ih_inner_iter"),
        inner_next: vm.interner.intern("\x01ih_inner_next"),
        extra: vm.interner.intern("\x01ih_extra"),
    }
}

pub(crate) fn install_iterator_builtins(vm: &mut Vm, global_obj: u32) {
    let iter_proto = vm.heap.iterator_proto;
    let ha = helper_atoms(vm);
    let k_sym_to_string_tag = sym_key_atom(vm, SYM_TO_STRING_TAG);
    let k_sym_dispose = sym_key_atom(vm, SYM_DISPOSE);

    // 1. `%Iterator%` abstract constructor
    let iter_name = vm.interner.intern("Iterator");
    let iter_ctor = alloc_builtin_fn(vm, iter_name, 0, iterator_ctor_fn);
    vm.heap
        .set_own_prop(iter_ctor, atoms::PROTOTYPE, Value::from_obj_id(iter_proto));
    set_prop_attrs(vm, iter_ctor, atoms::PROTOTYPE, false, false, false);
    def_fn_named_len(vm, iter_ctor, "from", 1, iterator_from);
    def_fn_named_len(vm, iter_ctor, "concat", 0, iterator_concat);
    vm.heap.mark_as_proto(iter_ctor);

    // Keep realm-local `%Iterator%` on a hidden slot of `%IteratorPrototype%`
    vm.heap
        .set_own_prop(iter_proto, ha.ctor_slot, Value::from_obj_id(iter_ctor));

    // 2. `%WrapForValidIteratorPrototype%`
    let wrap_proto = vm
        .heap
        .alloc_obj(vm.heap.iterator_root_shape, ObjKind::Plain, NO_EXTRA);
    vm.heap.mark_as_proto(wrap_proto);
    def_fn_named_len(vm, wrap_proto, "next", 0, wrap_iter_next);
    def_fn_named_len(vm, wrap_proto, "return", 0, wrap_iter_return);
    vm.heap
        .set_own_prop(iter_proto, ha.wrap_proto_slot, Value::from_obj_id(wrap_proto));

    // 3. `%IteratorHelperPrototype%`
    let helper_proto = vm
        .heap
        .alloc_obj(vm.heap.iterator_root_shape, ObjKind::Plain, NO_EXTRA);
    vm.heap.mark_as_proto(helper_proto);
    def_fn_named_len(vm, helper_proto, "next", 0, helper_next);
    def_fn_named_len(vm, helper_proto, "return", 0, helper_return);
    let helper_tag = Value::from_str_id(vm.heap.alloc_str("Iterator Helper"));
    vm.heap
        .set_own_prop(helper_proto, k_sym_to_string_tag, helper_tag);
    set_prop_attrs(vm, helper_proto, k_sym_to_string_tag, false, false, true);
    vm.heap
        .set_own_prop(iter_proto, ha.helper_proto_slot, Value::from_obj_id(helper_proto));

    // 4. `%IteratorPrototype%` ES2025 accessors & helper methods
    // Replace any data `[Symbol.toStringTag]` with the ES2025 accessor.
    vm.heap.delete_own_prop(iter_proto, k_sym_to_string_tag);
    def_accessor_atom(
        vm,
        iter_proto,
        atoms::CONSTRUCTOR,
        "constructor",
        Some(iter_proto_get_constructor),
        Some(iter_proto_set_constructor),
    );
    def_accessor_atom(
        vm,
        iter_proto,
        k_sym_to_string_tag,
        "[Symbol.toStringTag]",
        Some(iter_proto_get_to_string_tag),
        Some(iter_proto_set_to_string_tag),
    );

    def_fn_named_len(vm, iter_proto, "map", 1, iter_proto_map);
    def_fn_named_len(vm, iter_proto, "filter", 1, iter_proto_filter);
    def_fn_named_len(vm, iter_proto, "take", 1, iter_proto_take);
    def_fn_named_len(vm, iter_proto, "drop", 1, iter_proto_drop);
    def_fn_named_len(vm, iter_proto, "flatMap", 1, iter_proto_flat_map);
    def_fn_named_len(vm, iter_proto, "reduce", 1, iter_proto_reduce);
    def_fn_named_len(vm, iter_proto, "toArray", 0, iter_proto_to_array);
    def_fn_named_len(vm, iter_proto, "forEach", 1, iter_proto_for_each);
    def_fn_named_len(vm, iter_proto, "some", 1, iter_proto_some);
    def_fn_named_len(vm, iter_proto, "every", 1, iter_proto_every);
    def_fn_named_len(vm, iter_proto, "find", 1, iter_proto_find);

    let dispose_name = vm.interner.intern("[Symbol.dispose]");
    let dispose_fn = alloc_builtin_fn(vm, dispose_name, 0, iter_proto_dispose);
    vm.heap
        .set_own_prop(iter_proto, k_sym_dispose, Value::from_obj_id(dispose_fn));
    set_prop_attrs(vm, iter_proto, k_sym_dispose, true, false, true);

    vm.set_global(iter_name, Value::from_obj_id(iter_ctor));
    vm.heap
        .set_own_prop(global_obj, iter_name, Value::from_obj_id(iter_ctor));
    set_prop_attrs(vm, global_obj, iter_name, true, false, true);
}

pub(crate) fn install_async_iterator_dispose(vm: &mut Vm, async_iter_proto: u32) {
    let k_sym_async_dispose = sym_key_atom(vm, SYM_ASYNC_DISPOSE);
    if vm.heap.get_own_prop(async_iter_proto, k_sym_async_dispose).is_some() {
        return;
    }
    let fn_name = vm.interner.intern("[Symbol.asyncDispose]");
    let fn_oid = alloc_builtin_fn(vm, fn_name, 0, async_iter_proto_async_dispose);
    vm.heap
        .set_own_prop(async_iter_proto, k_sym_async_dispose, Value::from_obj_id(fn_oid));
    set_prop_attrs(vm, async_iter_proto, k_sym_async_dispose, true, false, true);
}

// ---------- Abstract Operations ----------

fn get_method_atom(vm: &mut Vm, val: Value, atom: Atom) -> Result<Option<Value>, Value> {
    let f = if let Some(oid) = val.as_obj_id() {
        get_prop_atom_checked(vm, oid, atom)?
    } else {
        builtins::get_val_prop_atom(vm, val, atom)?
    };
    if f.is_nullish() {
        return Ok(None);
    }
    if !is_callable(vm, f) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Property is not a function",
        ));
    }
    Ok(Some(f))
}

fn get_iterator_direct(vm: &mut Vm, obj: Value) -> Result<(Value, Value), Value> {
    let Some(oid) = obj.as_obj_id() else {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Iterator helper method called on non-object",
        ));
    };
    let next_method = get_prop_atom_checked(vm, oid, atoms::NEXT)?;
    Ok((obj, next_method))
}

fn get_iterator_flattenable(
    vm: &mut Vm,
    obj: Value,
    allow_string_primitives: bool,
) -> Result<(Value, Value), Value> {
    if !obj.is_obj() && !(allow_string_primitives && obj.is_str()) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Expected an object or iterable",
        ));
    }
    let method = get_sym_prop_val(vm, obj, SYM_ITERATOR)?;
    let iterator = if method.is_nullish() {
        if !obj.is_obj() {
            return Err(throw_error_kind(vm, "TypeError", "Value is not an object"));
        }
        obj
    } else {
        if !is_callable(vm, method) {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                "Symbol.iterator is not a function",
            ));
        }
        let it = vm.call_value(method, obj, &[])?;
        if !it.is_obj() {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                "Iterator result from Symbol.iterator is not an object",
            ));
        }
        it
    };
    let iter_oid = iterator.as_obj_id().unwrap();
    let next_method = get_prop_atom_checked(vm, iter_oid, atoms::NEXT)?;
    Ok((iterator, next_method))
}

fn iterator_step_done(
    vm: &mut Vm,
    iter: Value,
    next_method: Value,
) -> Result<bool, Value> {
    if !is_callable(vm, next_method) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Iterator next is not a function",
        ));
    }
    let res = vm.call_value(next_method, iter, &[])?;
    let Some(res_oid) = res.as_obj_id() else {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Iterator result is not an object",
        ));
    };
    let done = get_prop_atom_checked(vm, res_oid, atoms::DONE)?;
    Ok(vm.is_truthy(done))
}

fn iterator_step_value(
    vm: &mut Vm,
    iter: Value,
    next_method: Value,
) -> Result<Option<Value>, Value> {
    if !is_callable(vm, next_method) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Iterator next is not a function",
        ));
    }
    let res = vm.call_value(next_method, iter, &[])?;
    let Some(res_oid) = res.as_obj_id() else {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Iterator result is not an object",
        ));
    };
    let done = get_prop_atom_checked(vm, res_oid, atoms::DONE)?;
    if vm.is_truthy(done) {
        return Ok(None);
    }
    let val = get_prop_atom_checked(vm, res_oid, atoms::VALUE)?;
    Ok(Some(val))
}

fn has_prototype_in_chain(vm: &mut Vm, obj: Value, target_proto: u32) -> Result<bool, Value> {
    let Some(mut cur) = obj.as_obj_id() else {
        return Ok(false);
    };
    let mut depth = 0usize;
    while cur != INVALID_OBJ && depth < 128 {
        let next_proto = if vm.heap.objects[cur as usize].kind == ObjKind::Proxy {
            crate::proxy_reflect::proxy_get_proto(vm, cur)?
                .as_obj_id()
                .unwrap_or(INVALID_OBJ)
        } else {
            vm.heap.get_proto(cur)
        };
        if next_proto == target_proto {
            return Ok(true);
        }
        cur = next_proto;
        depth += 1;
    }
    Ok(false)
}

fn setter_that_ignores_prototype_properties(
    vm: &mut Vm,
    this: Value,
    home: u32,
    key: Atom,
    val: Value,
) -> Result<(), Value> {
    let Some(oid) = this.as_obj_id() else {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Cannot assign property on non-object",
        ));
    };
    if oid == home {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Cannot set property directly on Iterator.prototype",
        ));
    }
    let key_val = builtins::atom_to_key_val_pub(vm, key);
    if has_own_key(vm, this, key_val)? {
        set_prop_atom_strict(vm, oid, key, val)?;
    } else {
        builtins::create_data_property_atom_or_throw(vm, oid, key, val)?;
    }
    Ok(())
}

// ---------- Iterator Constructor & Static Methods ----------

fn iterator_ctor_fn(vm: &mut Vm, _this: Value, _args: &[Value]) -> Result<Value, Value> {
    let new_target = vm.current_new_target;
    if new_target.is_undefined() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Constructor Iterator requires 'new'",
        ));
    }
    let ha = helper_atoms(vm);
    let active_ctor = vm.heap.get_own_prop(vm.heap.iterator_proto, ha.ctor_slot);
    if active_ctor == Some(new_target) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Abstract class Iterator not directly constructable",
        ));
    }
    let proto = proto_from_new_target(vm, vm.heap.iterator_proto)?;
    if proto != INVALID_OBJ {
        vm.heap.mark_as_proto(proto);
    }
    let shape = vm.heap.shapes.root_for_proto(proto);
    let oid = vm.heap.alloc_obj(shape, ObjKind::Plain, NO_EXTRA);
    Ok(Value::from_obj_id(oid))
}

fn iterator_from(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let o = args.first().copied().unwrap_or(Value::UNDEFINED);
    let (iter, next_method) = get_iterator_flattenable(vm, o, true)?;
    let ha = helper_atoms(vm);
    let iter_ctor = vm
        .heap
        .get_own_prop(vm.heap.iterator_proto, ha.ctor_slot)
        .and_then(Value::as_obj_id);
    let expected_proto = if let Some(cid) = iter_ctor {
        get_prop_atom_checked(vm, cid, atoms::PROTOTYPE)?
            .as_obj_id()
            .unwrap_or(vm.heap.iterator_proto)
    } else {
        vm.heap.iterator_proto
    };
    if has_prototype_in_chain(vm, iter, expected_proto)? {
        return Ok(iter);
    }
    let wrap_proto = vm
        .heap
        .get_own_prop(vm.heap.iterator_proto, ha.wrap_proto_slot)
        .and_then(Value::as_obj_id)
        .unwrap_or(vm.heap.iterator_proto);
    let shape = vm.heap.shapes.root_for_proto(wrap_proto);
    let oid = vm.heap.alloc_obj(shape, ObjKind::Plain, NO_EXTRA);
    vm.heap.set_own_prop(oid, ha.wrap_iter, iter);
    vm.heap.set_own_prop(oid, ha.wrap_next, next_method);
    Ok(Value::from_obj_id(oid))
}

fn iterator_concat(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let mut flat_pairs: Vec<Value> = Vec::with_capacity(args.len() * 2);
    for &item in args {
        if !item.is_obj() {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                "Iterator.concat arguments must be objects",
            ));
        }
        let method = get_sym_prop_val(vm, item, SYM_ITERATOR)?;
        if method.is_nullish() || !is_callable(vm, method) {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                "Iterator.concat argument is not iterable",
            ));
        }
        flat_pairs.push(item);
        flat_pairs.push(method);
    }
    let list_oid = vm.heap.alloc_array(flat_pairs);
    let helper = alloc_iter_helper(
        vm,
        KIND_CONCAT,
        Value::UNDEFINED,
        Value::UNDEFINED,
        Value::UNDEFINED,
        0.0,
        Value::from_obj_id(list_oid),
    );
    Ok(helper)
}

// ---------- %WrapForValidIteratorPrototype% ----------

fn wrap_iter_next(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(oid) = this.as_obj_id() else {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "WrapForValidIterator.next called on incompatible receiver",
        ));
    };
    let ha = helper_atoms(vm);
    let Some(iter) = vm.heap.get_own_prop(oid, ha.wrap_iter) else {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "WrapForValidIterator.next called on incompatible receiver",
        ));
    };
    let next_method = vm
        .heap
        .get_own_prop(oid, ha.wrap_next)
        .unwrap_or(Value::UNDEFINED);
    vm.call_value(next_method, iter, &[])
}

fn wrap_iter_return(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(oid) = this.as_obj_id() else {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "WrapForValidIterator.return called on incompatible receiver",
        ));
    };
    let ha = helper_atoms(vm);
    let Some(iter) = vm.heap.get_own_prop(oid, ha.wrap_iter) else {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "WrapForValidIterator.return called on incompatible receiver",
        ));
    };
    let ret_atom = vm.cached_atoms.ret;
    let Some(ret_fn) = get_method_atom(vm, iter, ret_atom)? else {
        return Ok(make_iter_result(vm, Value::UNDEFINED, true));
    };
    vm.call_value(ret_fn, iter, &[])
}

// ---------- %IteratorPrototype% Accessors ----------

fn iter_proto_get_constructor(vm: &mut Vm, _this: Value, _args: &[Value]) -> Result<Value, Value> {
    let ha = helper_atoms(vm);
    Ok(vm
        .heap
        .get_own_prop(vm.heap.iterator_proto, ha.ctor_slot)
        .unwrap_or(Value::UNDEFINED))
}

fn iter_proto_set_constructor(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let v = args.first().copied().unwrap_or(Value::UNDEFINED);
    setter_that_ignores_prototype_properties(vm, this, vm.heap.iterator_proto, atoms::CONSTRUCTOR, v)?;
    Ok(Value::UNDEFINED)
}

fn iter_proto_get_to_string_tag(vm: &mut Vm, _this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_str_id(vm.heap.alloc_str("Iterator")))
}

fn iter_proto_set_to_string_tag(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let v = args.first().copied().unwrap_or(Value::UNDEFINED);
    let k_tag = sym_key_atom(vm, SYM_TO_STRING_TAG);
    setter_that_ignores_prototype_properties(vm, this, vm.heap.iterator_proto, k_tag, v)?;
    Ok(Value::UNDEFINED)
}

// ---------- %IteratorHelperPrototype% Allocation & Execution ----------

fn alloc_iter_helper(
    vm: &mut Vm,
    kind: i32,
    iter: Value,
    next_method: Value,
    func: Value,
    counter: f64,
    extra: Value,
) -> Value {
    let ha = helper_atoms(vm);
    let proto = vm
        .heap
        .get_own_prop(vm.heap.iterator_proto, ha.helper_proto_slot)
        .and_then(Value::as_obj_id)
        .unwrap_or(vm.heap.iterator_proto);
    let shape = vm.heap.shapes.root_for_proto(proto);
    let oid = vm.heap.alloc_obj(shape, ObjKind::Plain, NO_EXTRA);
    vm.heap.set_own_prop(oid, ha.kind, Value::from_int(kind));
    vm.heap
        .set_own_prop(oid, ha.state, Value::from_int(STATE_SUSPENDED_START));
    vm.heap.set_own_prop(oid, ha.iter, iter);
    vm.heap.set_own_prop(oid, ha.next, next_method);
    vm.heap.set_own_prop(oid, ha.func, func);
    vm.heap
        .set_own_prop(oid, ha.counter, Value::from_number(counter));
    vm.heap.set_own_prop(oid, ha.inner_iter, Value::UNDEFINED);
    vm.heap.set_own_prop(oid, ha.inner_next, Value::UNDEFINED);
    vm.heap.set_own_prop(oid, ha.extra, extra);
    Value::from_obj_id(oid)
}

fn require_iter_helper(vm: &mut Vm, this: Value, ha: &IterHelperAtoms) -> Result<(u32, i32, i32), Value> {
    let Some(oid) = this.as_obj_id() else {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "IteratorHelper method called on incompatible receiver",
        ));
    };
    let Some(kind) = vm.heap.get_own_prop(oid, ha.kind).and_then(Value::as_int) else {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "IteratorHelper method called on incompatible receiver",
        ));
    };
    let state = vm
        .heap
        .get_own_prop(oid, ha.state)
        .and_then(Value::as_int)
        .unwrap_or(STATE_COMPLETED);
    Ok((oid, kind, state))
}

fn helper_return(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let ha = helper_atoms(vm);
    let (oid, kind, state) = require_iter_helper(vm, this, &ha)?;
    if state == STATE_EXECUTING {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Iterator helper is already executing",
        ));
    }
    if state == STATE_COMPLETED {
        return Ok(make_iter_result(vm, Value::UNDEFINED, true));
    }
    vm.heap
        .set_own_prop(oid, ha.state, Value::from_int(STATE_EXECUTING));
    let iter = vm.heap.get_own_prop(oid, ha.iter).unwrap_or(Value::UNDEFINED);
    let inner_iter = vm
        .heap
        .get_own_prop(oid, ha.inner_iter)
        .unwrap_or(Value::UNDEFINED);
    vm.heap.set_own_prop(oid, ha.inner_iter, Value::UNDEFINED);
    vm.heap.set_own_prop(oid, ha.inner_next, Value::UNDEFINED);

    if state == STATE_SUSPENDED_START {
        if kind != KIND_CONCAT && iter.is_obj() {
            let close_res = iterator_close_es(vm, iter, false);
            vm.heap
                .set_own_prop(oid, ha.state, Value::from_int(STATE_COMPLETED));
            close_res?;
        } else {
            vm.heap
                .set_own_prop(oid, ha.state, Value::from_int(STATE_COMPLETED));
        }
        return Ok(make_iter_result(vm, Value::UNDEFINED, true));
    }

    // STATE_SUSPENDED_YIELD
    if kind == KIND_FLAT_MAP && inner_iter.is_obj() {
        let inner_res = iterator_close_es(vm, inner_iter, false);
        match inner_res {
            Ok(()) => {
                let outer_res = iterator_close_es(vm, iter, false);
                vm.heap
                    .set_own_prop(oid, ha.state, Value::from_int(STATE_COMPLETED));
                outer_res?;
            }
            Err(e) => {
                let _ = iterator_close_es(vm, iter, true);
                vm.heap
                    .set_own_prop(oid, ha.state, Value::from_int(STATE_COMPLETED));
                return Err(e);
            }
        }
        return Ok(make_iter_result(vm, Value::UNDEFINED, true));
    }
    let close_res = if kind == KIND_CONCAT {
        if inner_iter.is_obj() {
            iterator_close_es(vm, inner_iter, false)
        } else {
            Ok(())
        }
    } else if iter.is_obj() {
        iterator_close_es(vm, iter, false)
    } else {
        Ok(())
    };
    vm.heap
        .set_own_prop(oid, ha.state, Value::from_int(STATE_COMPLETED));
    close_res?;
    Ok(make_iter_result(vm, Value::UNDEFINED, true))
}

fn helper_next(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let ha = helper_atoms(vm);
    let (oid, kind, state) = require_iter_helper(vm, this, &ha)?;
    if state == STATE_EXECUTING {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Iterator helper is already executing",
        ));
    }
    if state == STATE_COMPLETED {
        return Ok(make_iter_result(vm, Value::UNDEFINED, true));
    }
    vm.heap
        .set_own_prop(oid, ha.state, Value::from_int(STATE_EXECUTING));

    let iter = vm.heap.get_own_prop(oid, ha.iter).unwrap_or(Value::UNDEFINED);
    let next_method = vm.heap.get_own_prop(oid, ha.next).unwrap_or(Value::UNDEFINED);
    let func = vm.heap.get_own_prop(oid, ha.func).unwrap_or(Value::UNDEFINED);
    let mut counter = vm
        .heap
        .get_own_prop(oid, ha.counter)
        .and_then(Value::as_number)
        .unwrap_or(0.0);

    match kind {
        KIND_MAP => {
            let val = match iterator_step_value(vm, iter, next_method) {
                Ok(Some(v)) => v,
                Ok(None) => {
                    vm.heap
                        .set_own_prop(oid, ha.state, Value::from_int(STATE_COMPLETED));
                    return Ok(make_iter_result(vm, Value::UNDEFINED, true));
                }
                Err(e) => {
                    vm.heap
                        .set_own_prop(oid, ha.state, Value::from_int(STATE_COMPLETED));
                    return Err(e);
                }
            };
            let idx = counter;
            counter += 1.0;
            vm.heap
                .set_own_prop(oid, ha.counter, Value::from_number(counter));
            match vm.call_value(func, Value::UNDEFINED, &[val, Value::from_number(idx)]) {
                Ok(mapped) => {
                    vm.heap
                        .set_own_prop(oid, ha.state, Value::from_int(STATE_SUSPENDED_YIELD));
                    Ok(make_iter_result(vm, mapped, false))
                }
                Err(e) => {
                    vm.heap
                        .set_own_prop(oid, ha.state, Value::from_int(STATE_COMPLETED));
                    let _ = iterator_close_es(vm, iter, true);
                    Err(e)
                }
            }
        }
        KIND_FILTER => loop {
            let val = match iterator_step_value(vm, iter, next_method) {
                Ok(Some(v)) => v,
                Ok(None) => {
                    vm.heap
                        .set_own_prop(oid, ha.state, Value::from_int(STATE_COMPLETED));
                    return Ok(make_iter_result(vm, Value::UNDEFINED, true));
                }
                Err(e) => {
                    vm.heap
                        .set_own_prop(oid, ha.state, Value::from_int(STATE_COMPLETED));
                    return Err(e);
                }
            };
            let idx = counter;
            counter += 1.0;
            vm.heap
                .set_own_prop(oid, ha.counter, Value::from_number(counter));
            match vm.call_value(func, Value::UNDEFINED, &[val, Value::from_number(idx)]) {
                Ok(sel) => {
                    if vm.is_truthy(sel) {
                        vm.heap.set_own_prop(
                            oid,
                            ha.state,
                            Value::from_int(STATE_SUSPENDED_YIELD),
                        );
                        return Ok(make_iter_result(vm, val, false));
                    }
                }
                Err(e) => {
                    vm.heap
                        .set_own_prop(oid, ha.state, Value::from_int(STATE_COMPLETED));
                    let _ = iterator_close_es(vm, iter, true);
                    return Err(e);
                }
            }
        },
        KIND_TAKE => {
            if counter == 0.0 {
                vm.heap
                    .set_own_prop(oid, ha.state, Value::from_int(STATE_COMPLETED));
                iterator_close_es(vm, iter, false)?;
                return Ok(make_iter_result(vm, Value::UNDEFINED, true));
            }
            if counter.is_finite() {
                counter -= 1.0;
                vm.heap
                    .set_own_prop(oid, ha.counter, Value::from_number(counter));
            }
            match iterator_step_value(vm, iter, next_method) {
                Ok(Some(val)) => {
                    vm.heap
                        .set_own_prop(oid, ha.state, Value::from_int(STATE_SUSPENDED_YIELD));
                    Ok(make_iter_result(vm, val, false))
                }
                Ok(None) => {
                    vm.heap
                        .set_own_prop(oid, ha.state, Value::from_int(STATE_COMPLETED));
                    Ok(make_iter_result(vm, Value::UNDEFINED, true))
                }
                Err(e) => {
                    vm.heap
                        .set_own_prop(oid, ha.state, Value::from_int(STATE_COMPLETED));
                    Err(e)
                }
            }
        }
        KIND_DROP => {
            while counter > 0.0 {
                if counter.is_finite() {
                    counter -= 1.0;
                    vm.heap
                        .set_own_prop(oid, ha.counter, Value::from_number(counter));
                }
                match iterator_step_done(vm, iter, next_method) {
                    Ok(false) => {}
                    Ok(true) => {
                        vm.heap
                            .set_own_prop(oid, ha.state, Value::from_int(STATE_COMPLETED));
                        return Ok(make_iter_result(vm, Value::UNDEFINED, true));
                    }
                    Err(e) => {
                        vm.heap
                            .set_own_prop(oid, ha.state, Value::from_int(STATE_COMPLETED));
                        return Err(e);
                    }
                }
            }
            match iterator_step_value(vm, iter, next_method) {
                Ok(Some(val)) => {
                    vm.heap
                        .set_own_prop(oid, ha.state, Value::from_int(STATE_SUSPENDED_YIELD));
                    Ok(make_iter_result(vm, val, false))
                }
                Ok(None) => {
                    vm.heap
                        .set_own_prop(oid, ha.state, Value::from_int(STATE_COMPLETED));
                    Ok(make_iter_result(vm, Value::UNDEFINED, true))
                }
                Err(e) => {
                    vm.heap
                        .set_own_prop(oid, ha.state, Value::from_int(STATE_COMPLETED));
                    Err(e)
                }
            }
        }
        KIND_FLAT_MAP => loop {
            let inner_iter = vm
                .heap
                .get_own_prop(oid, ha.inner_iter)
                .unwrap_or(Value::UNDEFINED);
            if inner_iter.is_obj() {
                let inner_next = vm
                    .heap
                    .get_own_prop(oid, ha.inner_next)
                    .unwrap_or(Value::UNDEFINED);
                match iterator_step_value(vm, inner_iter, inner_next) {
                    Ok(Some(iv)) => {
                        vm.heap.set_own_prop(
                            oid,
                            ha.state,
                            Value::from_int(STATE_SUSPENDED_YIELD),
                        );
                        return Ok(make_iter_result(vm, iv, false));
                    }
                    Ok(None) => {
                        vm.heap.set_own_prop(oid, ha.inner_iter, Value::UNDEFINED);
                        vm.heap.set_own_prop(oid, ha.inner_next, Value::UNDEFINED);
                    }
                    Err(e) => {
                        vm.heap.set_own_prop(oid, ha.inner_iter, Value::UNDEFINED);
                        vm.heap.set_own_prop(oid, ha.inner_next, Value::UNDEFINED);
                        vm.heap
                            .set_own_prop(oid, ha.state, Value::from_int(STATE_COMPLETED));
                        let _ = iterator_close_es(vm, iter, true);
                        return Err(e);
                    }
                }
            }
            let val = match iterator_step_value(vm, iter, next_method) {
                Ok(Some(v)) => v,
                Ok(None) => {
                    vm.heap
                        .set_own_prop(oid, ha.state, Value::from_int(STATE_COMPLETED));
                    return Ok(make_iter_result(vm, Value::UNDEFINED, true));
                }
                Err(e) => {
                    vm.heap
                        .set_own_prop(oid, ha.state, Value::from_int(STATE_COMPLETED));
                    return Err(e);
                }
            };
            let idx = counter;
            counter += 1.0;
            vm.heap
                .set_own_prop(oid, ha.counter, Value::from_number(counter));
            let mapped = match vm.call_value(func, Value::UNDEFINED, &[val, Value::from_number(idx)])
            {
                Ok(m) => m,
                Err(e) => {
                    vm.heap
                        .set_own_prop(oid, ha.state, Value::from_int(STATE_COMPLETED));
                    let _ = iterator_close_es(vm, iter, true);
                    return Err(e);
                }
            };
            let (in_iter, in_next) = match get_iterator_flattenable(vm, mapped, false) {
                Ok(pair) => pair,
                Err(e) => {
                    vm.heap
                        .set_own_prop(oid, ha.state, Value::from_int(STATE_COMPLETED));
                    let _ = iterator_close_es(vm, iter, true);
                    return Err(e);
                }
            };
            vm.heap.set_own_prop(oid, ha.inner_iter, in_iter);
            vm.heap.set_own_prop(oid, ha.inner_next, in_next);
        },
        KIND_CONCAT => {
            let list_oid = vm
                .heap
                .get_own_prop(oid, ha.extra)
                .and_then(Value::as_obj_id)
                .unwrap_or(INVALID_OBJ);
            loop {
                let inner_iter = vm
                    .heap
                    .get_own_prop(oid, ha.inner_iter)
                    .unwrap_or(Value::UNDEFINED);
                if inner_iter.is_obj() {
                    let inner_next = vm
                        .heap
                        .get_own_prop(oid, ha.inner_next)
                        .unwrap_or(Value::UNDEFINED);
                    match iterator_step_value(vm, inner_iter, inner_next) {
                        Ok(Some(iv)) => {
                            vm.heap.set_own_prop(
                                oid,
                                ha.state,
                                Value::from_int(STATE_SUSPENDED_YIELD),
                            );
                            return Ok(make_iter_result(vm, iv, false));
                        }
                        Ok(None) => {
                            vm.heap.set_own_prop(oid, ha.inner_iter, Value::UNDEFINED);
                            vm.heap.set_own_prop(oid, ha.inner_next, Value::UNDEFINED);
                        }
                        Err(e) => {
                            vm.heap.set_own_prop(oid, ha.inner_iter, Value::UNDEFINED);
                            vm.heap.set_own_prop(oid, ha.inner_next, Value::UNDEFINED);
                            vm.heap
                                .set_own_prop(oid, ha.state, Value::from_int(STATE_COMPLETED));
                            return Err(e);
                        }
                    }
                }
                if list_oid == INVALID_OBJ {
                    vm.heap
                        .set_own_prop(oid, ha.state, Value::from_int(STATE_COMPLETED));
                    return Ok(make_iter_result(vm, Value::UNDEFINED, true));
                }
                let aid = vm.heap.objects[list_oid as usize].extra as usize;
                let idx = counter as usize;
                if idx + 1 >= vm.heap.arrays[aid].len() {
                    vm.heap
                        .set_own_prop(oid, ha.state, Value::from_int(STATE_COMPLETED));
                    return Ok(make_iter_result(vm, Value::UNDEFINED, true));
                }
                let item = vm.heap.arrays[aid][idx];
                let method = vm.heap.arrays[aid][idx + 1];
                counter = (idx + 2) as f64;
                vm.heap
                    .set_own_prop(oid, ha.counter, Value::from_number(counter));
                let it = match vm.call_value(method, item, &[]) {
                    Ok(v) if v.is_obj() => v,
                    Ok(_) => {
                        vm.heap
                            .set_own_prop(oid, ha.state, Value::from_int(STATE_COMPLETED));
                        return Err(throw_error_kind(
                            vm,
                            "TypeError",
                            "Iterator.concat iterable did not return an object",
                        ));
                    }
                    Err(e) => {
                        vm.heap
                            .set_own_prop(oid, ha.state, Value::from_int(STATE_COMPLETED));
                        return Err(e);
                    }
                };
                let nxt = match get_prop_atom_checked(vm, it.as_obj_id().unwrap(), atoms::NEXT) {
                    Ok(n) => n,
                    Err(e) => {
                        vm.heap
                            .set_own_prop(oid, ha.state, Value::from_int(STATE_COMPLETED));
                        return Err(e);
                    }
                };
                vm.heap.set_own_prop(oid, ha.inner_iter, it);
                vm.heap.set_own_prop(oid, ha.inner_next, nxt);
            }
        }
        _ => {
            vm.heap
                .set_own_prop(oid, ha.state, Value::from_int(STATE_COMPLETED));
            Ok(make_iter_result(vm, Value::UNDEFINED, true))
        }
    }
}

// ---------- %IteratorPrototype% Lazy Helper Constructors ----------

fn iter_proto_map(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if !this.is_obj() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Iterator.prototype.map called on non-object",
        ));
    }
    let mapper = args.first().copied().unwrap_or(Value::UNDEFINED);
    if !is_callable(vm, mapper) {
        let _ = iterator_close_es(vm, this, true);
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Iterator.prototype.map mapper is not a function",
        ));
    }
    let (iter, next_method) = get_iterator_direct(vm, this)?;
    Ok(alloc_iter_helper(
        vm,
        KIND_MAP,
        iter,
        next_method,
        mapper,
        0.0,
        Value::UNDEFINED,
    ))
}

fn iter_proto_filter(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if !this.is_obj() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Iterator.prototype.filter called on non-object",
        ));
    }
    let predicate = args.first().copied().unwrap_or(Value::UNDEFINED);
    if !is_callable(vm, predicate) {
        let _ = iterator_close_es(vm, this, true);
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Iterator.prototype.filter predicate is not a function",
        ));
    }
    let (iter, next_method) = get_iterator_direct(vm, this)?;
    Ok(alloc_iter_helper(
        vm,
        KIND_FILTER,
        iter,
        next_method,
        predicate,
        0.0,
        Value::UNDEFINED,
    ))
}

fn parse_limit_or_close(vm: &mut Vm, this: Value, limit_arg: Value) -> Result<f64, Value> {
    let num_limit = match to_number_checked(vm, limit_arg) {
        Ok(n) => n,
        Err(e) => {
            let _ = iterator_close_es(vm, this, true);
            return Err(e);
        }
    };
    if num_limit.is_nan()
        || (num_limit.is_finite() && num_limit > 9_007_199_254_740_991.0)
    {
        let _ = iterator_close_es(vm, this, true);
        return Err(throw_error_kind(
            vm,
            "RangeError",
            "Iterator limit must be a non-negative integer or Infinity",
        ));
    }
    let int_limit = if num_limit.is_infinite() {
        num_limit
    } else {
        let t = num_limit.trunc();
        if t == 0.0 { 0.0 } else { t }
    };
    if int_limit < 0.0 {
        let _ = iterator_close_es(vm, this, true);
        return Err(throw_error_kind(
            vm,
            "RangeError",
            "Iterator limit must be a non-negative integer or Infinity",
        ));
    }
    Ok(int_limit)
}

fn iter_proto_take(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if !this.is_obj() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Iterator.prototype.take called on non-object",
        ));
    }
    let limit = parse_limit_or_close(vm, this, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    let (iter, next_method) = get_iterator_direct(vm, this)?;
    Ok(alloc_iter_helper(
        vm,
        KIND_TAKE,
        iter,
        next_method,
        Value::UNDEFINED,
        limit,
        Value::UNDEFINED,
    ))
}

fn iter_proto_drop(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if !this.is_obj() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Iterator.prototype.drop called on non-object",
        ));
    }
    let limit = parse_limit_or_close(vm, this, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    let (iter, next_method) = get_iterator_direct(vm, this)?;
    Ok(alloc_iter_helper(
        vm,
        KIND_DROP,
        iter,
        next_method,
        Value::UNDEFINED,
        limit,
        Value::UNDEFINED,
    ))
}

fn iter_proto_flat_map(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if !this.is_obj() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Iterator.prototype.flatMap called on non-object",
        ));
    }
    let mapper = args.first().copied().unwrap_or(Value::UNDEFINED);
    if !is_callable(vm, mapper) {
        let _ = iterator_close_es(vm, this, true);
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Iterator.prototype.flatMap mapper is not a function",
        ));
    }
    let (iter, next_method) = get_iterator_direct(vm, this)?;
    Ok(alloc_iter_helper(
        vm,
        KIND_FLAT_MAP,
        iter,
        next_method,
        mapper,
        0.0,
        Value::UNDEFINED,
    ))
}

// ---------- %IteratorPrototype% Eager Consumers ----------

fn iter_proto_reduce(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if !this.is_obj() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Iterator.prototype.reduce called on non-object",
        ));
    }
    let reducer = args.first().copied().unwrap_or(Value::UNDEFINED);
    if !is_callable(vm, reducer) {
        let _ = iterator_close_es(vm, this, true);
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Iterator.prototype.reduce reducer is not a function",
        ));
    }
    let (iter, next_method) = get_iterator_direct(vm, this)?;
    let (mut acc, mut counter) = if args.len() < 2 {
        match iterator_step_value(vm, iter, next_method)? {
            Some(v) => (v, 1.0f64),
            None => {
                return Err(throw_error_kind(
                    vm,
                    "TypeError",
                    "Reduce of empty iterator with no initial value",
                ));
            }
        }
    } else {
        (args[1], 0.0f64)
    };
    while let Some(val) = iterator_step_value(vm, iter, next_method)? {
        match vm.call_value(
            reducer,
            Value::UNDEFINED,
            &[acc, val, Value::from_number(counter)],
        ) {
            Ok(next_acc) => acc = next_acc,
            Err(e) => {
                let _ = iterator_close_es(vm, iter, true);
                return Err(e);
            }
        }
        counter += 1.0;
    }
    Ok(acc)
}

fn iter_proto_to_array(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let (iter, next_method) = get_iterator_direct(vm, this)?;
    let mut items = Vec::new();
    while let Some(val) = iterator_step_value(vm, iter, next_method)? {
        items.push(val);
    }
    Ok(Value::from_obj_id(vm.heap.alloc_array(items)))
}

fn iter_proto_for_each(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if !this.is_obj() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Iterator.prototype.forEach called on non-object",
        ));
    }
    let procedure = args.first().copied().unwrap_or(Value::UNDEFINED);
    if !is_callable(vm, procedure) {
        let _ = iterator_close_es(vm, this, true);
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Iterator.prototype.forEach procedure is not a function",
        ));
    }
    let (iter, next_method) = get_iterator_direct(vm, this)?;
    let mut counter = 0.0f64;
    while let Some(val) = iterator_step_value(vm, iter, next_method)? {
        if let Err(e) = vm.call_value(
            procedure,
            Value::UNDEFINED,
            &[val, Value::from_number(counter)],
        ) {
            let _ = iterator_close_es(vm, iter, true);
            return Err(e);
        }
        counter += 1.0;
    }
    Ok(Value::UNDEFINED)
}

fn iter_proto_some(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if !this.is_obj() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Iterator.prototype.some called on non-object",
        ));
    }
    let predicate = args.first().copied().unwrap_or(Value::UNDEFINED);
    if !is_callable(vm, predicate) {
        let _ = iterator_close_es(vm, this, true);
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Iterator.prototype.some predicate is not a function",
        ));
    }
    let (iter, next_method) = get_iterator_direct(vm, this)?;
    let mut counter = 0.0f64;
    while let Some(val) = iterator_step_value(vm, iter, next_method)? {
        let res = match vm.call_value(
            predicate,
            Value::UNDEFINED,
            &[val, Value::from_number(counter)],
        ) {
            Ok(v) => v,
            Err(e) => {
                let _ = iterator_close_es(vm, iter, true);
                return Err(e);
            }
        };
        if vm.is_truthy(res) {
            iterator_close_es(vm, iter, false)?;
            return Ok(Value::TRUE);
        }
        counter += 1.0;
    }
    Ok(Value::FALSE)
}

fn iter_proto_every(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if !this.is_obj() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Iterator.prototype.every called on non-object",
        ));
    }
    let predicate = args.first().copied().unwrap_or(Value::UNDEFINED);
    if !is_callable(vm, predicate) {
        let _ = iterator_close_es(vm, this, true);
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Iterator.prototype.every predicate is not a function",
        ));
    }
    let (iter, next_method) = get_iterator_direct(vm, this)?;
    let mut counter = 0.0f64;
    while let Some(val) = iterator_step_value(vm, iter, next_method)? {
        let res = match vm.call_value(
            predicate,
            Value::UNDEFINED,
            &[val, Value::from_number(counter)],
        ) {
            Ok(v) => v,
            Err(e) => {
                let _ = iterator_close_es(vm, iter, true);
                return Err(e);
            }
        };
        if !vm.is_truthy(res) {
            iterator_close_es(vm, iter, false)?;
            return Ok(Value::FALSE);
        }
        counter += 1.0;
    }
    Ok(Value::TRUE)
}

fn iter_proto_find(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if !this.is_obj() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Iterator.prototype.find called on non-object",
        ));
    }
    let predicate = args.first().copied().unwrap_or(Value::UNDEFINED);
    if !is_callable(vm, predicate) {
        let _ = iterator_close_es(vm, this, true);
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Iterator.prototype.find predicate is not a function",
        ));
    }
    let (iter, next_method) = get_iterator_direct(vm, this)?;
    let mut counter = 0.0f64;
    while let Some(val) = iterator_step_value(vm, iter, next_method)? {
        let res = match vm.call_value(
            predicate,
            Value::UNDEFINED,
            &[val, Value::from_number(counter)],
        ) {
            Ok(v) => v,
            Err(e) => {
                let _ = iterator_close_es(vm, iter, true);
                return Err(e);
            }
        };
        if vm.is_truthy(res) {
            iterator_close_es(vm, iter, false)?;
            return Ok(val);
        }
        counter += 1.0;
    }
    Ok(Value::UNDEFINED)
}

// ---------- Symbol.dispose & Symbol.asyncDispose ----------

fn iter_proto_dispose(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let ret_atom = vm.cached_atoms.ret;
    if let Some(ret_fn) = get_method_atom(vm, this, ret_atom)? {
        vm.call_value(ret_fn, this, &[])?;
    }
    Ok(Value::UNDEFINED)
}

fn return_undefined_cb(_vm: &mut Vm, _this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(Value::UNDEFINED)
}

fn async_iter_proto_async_dispose(
    vm: &mut Vm,
    this: Value,
    _args: &[Value],
) -> Result<Value, Value> {
    let ret_atom = vm.cached_atoms.ret;
    let ret_opt = match get_method_atom(vm, this, ret_atom) {
        Ok(m) => m,
        Err(e) => return Ok(make_rejected_promise(vm, e)),
    };
    let Some(ret_fn) = ret_opt else {
        return Ok(make_resolved_promise(vm, Value::UNDEFINED));
    };
    let result = match vm.call_value(ret_fn, this, &[]) {
        Ok(v) => v,
        Err(e) => return Ok(make_rejected_promise(vm, e)),
    };
    let prom_ctor = vm
        .get_global(atoms::PROMISE)
        .unwrap_or(Value::UNDEFINED);
    let resolved = match promise_resolve_es(vm, prom_ctor, result) {
        Ok(p) => p,
        Err(e) => return Ok(make_rejected_promise(vm, e)),
    };
    let on_fulfilled = Value::from_obj_id(alloc_builtin_fn(
        vm,
        atoms::EMPTY,
        0,
        return_undefined_cb,
    ));
    match promise_then(vm, resolved, &[on_fulfilled]) {
        Ok(p) => Ok(p),
        Err(e) => Ok(make_rejected_promise(vm, e)),
    }
}

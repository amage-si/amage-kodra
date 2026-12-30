//! WHATWG DOM `Event`, `CustomEvent`, and `EventTarget` (WinterCG Core).
//!
//! All three constructors are subclassable (`class MyEvent extends Event`,
//! `class MyTarget extends EventTarget`) via `proto_from_new_target`, use lazy
//! prototype materialization (~3 objects at VM startup), and integrate cleanly
//! with `AbortSignal` (`AbortSignal.prototype` inherits from `EventTarget.prototype`,
//! and `addEventListener(..., { signal })` removes listeners on abort).

use crate::builtins::{
    alloc_builtin_fn, def_accessor, def_accessor_atom, def_fn_named_len, is_callable,
    proto_from_new_target, set_prop_attrs, sym_key_atom, to_string_checked, SYM_TO_STRING_TAG,
};
use crate::heap::{BoundFnData, ObjKind, NO_EXTRA};
use crate::value::Value;
use crate::vm::Vm;
use crate::web_apis::{
    finalize_lazy_prototype, get_prop_str, is_valid_oid, register_global_ctor, throw_dom_exception,
};
use kodra_ast::atoms;

const PROP_EVENT_ID: &str = "\x01ev:id";
const PROP_CE_BRAND: &str = "\x01ce:brand";
const PROP_ET_ID: &str = "\x01et:id";

const PHASE_NONE: i32 = 0;
const PHASE_CAPTURING: i32 = 1;
const PHASE_AT_TARGET: i32 = 2;
const PHASE_BUBBLING: i32 = 3;

#[derive(Clone)]
pub(crate) struct EventData {
    pub(crate) event_type: String,
    pub(crate) bubbles: bool,
    pub(crate) cancelable: bool,
    pub(crate) composed: bool,
    pub(crate) default_prevented: bool,
    pub(crate) stop_propagation: bool,
    pub(crate) stop_immediate_propagation: bool,
    pub(crate) dispatching: bool,
    pub(crate) in_passive_listener: bool,
    pub(crate) is_trusted: bool,
    pub(crate) event_phase: i32,
    pub(crate) time_stamp: f64,
    pub(crate) target: Value,
    pub(crate) current_target: Value,
    pub(crate) detail: Value,
}

#[derive(Clone)]
pub(crate) struct EventListenerEntry {
    pub(crate) event_type: String,
    pub(crate) callback: Value,
    pub(crate) capture: bool,
    pub(crate) once: bool,
    pub(crate) passive: bool,
    pub(crate) removed: bool,
}

#[derive(Clone, Default)]
pub(crate) struct EventTargetData {
    pub(crate) listeners: Vec<EventListenerEntry>,
}

// ============================================================================
// Startup Installation (Strictly lazy prototypes!)
// ============================================================================

pub(crate) fn install_event_apis(vm: &mut Vm) {
    // 1. `Event`
    let ev_name = vm.interner.intern("Event");
    let ev_ctor = alloc_builtin_fn(vm, ev_name, 1, event_ctor);
    vm.web_apis_state.event_ctor = ev_ctor;
    install_event_phase_constants(vm, ev_ctor);
    def_accessor_atom(
        vm,
        ev_ctor,
        atoms::PROTOTYPE,
        "prototype",
        Some(event_proto_getter),
        None,
    );
    register_global_ctor(vm, "Event", ev_ctor);

    // 2. `CustomEvent` (inherits static prototype from `Event`)
    let ce_name = vm.interner.intern("CustomEvent");
    let ce_ctor = alloc_builtin_fn(vm, ce_name, 1, custom_event_ctor);
    vm.web_apis_state.custom_event_ctor = ce_ctor;
    vm.heap.set_proto(ce_ctor, ev_ctor);
    def_accessor_atom(
        vm,
        ce_ctor,
        atoms::PROTOTYPE,
        "prototype",
        Some(custom_event_proto_getter),
        None,
    );
    register_global_ctor(vm, "CustomEvent", ce_ctor);

    // 3. `EventTarget`
    let et_name = vm.interner.intern("EventTarget");
    let et_ctor = alloc_builtin_fn(vm, et_name, 0, event_target_ctor);
    vm.web_apis_state.event_target_ctor = et_ctor;
    def_accessor_atom(
        vm,
        et_ctor,
        atoms::PROTOTYPE,
        "prototype",
        Some(event_target_proto_getter),
        None,
    );
    register_global_ctor(vm, "EventTarget", et_ctor);
}

fn install_event_phase_constants(vm: &mut Vm, target_oid: u32) {
    for &(name, val) in &[
        ("NONE", PHASE_NONE),
        ("CAPTURING_PHASE", PHASE_CAPTURING),
        ("AT_TARGET", PHASE_AT_TARGET),
        ("BUBBLING_PHASE", PHASE_BUBBLING),
    ] {
        let atom = vm.interner.intern(name);
        vm.heap.set_own_prop(target_oid, atom, Value::from_int(val));
        set_prop_attrs(vm, target_oid, atom, false, true, false);
    }
}

fn event_proto_getter(vm: &mut Vm, _this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_obj_id(ensure_event_proto(vm)))
}

fn custom_event_proto_getter(vm: &mut Vm, _this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_obj_id(ensure_custom_event_proto(vm)))
}

fn event_target_proto_getter(vm: &mut Vm, _this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_obj_id(ensure_event_target_proto(vm)))
}

pub(crate) fn ensure_event_proto(vm: &mut Vm) -> u32 {
    if is_valid_oid(vm.web_apis_state.event_proto) {
        return vm.web_apis_state.event_proto;
    }
    let proto = vm.heap.alloc_plain_obj();
    vm.web_apis_state.event_proto = proto;

    install_event_phase_constants(vm, proto);
    def_accessor(vm, proto, "type", Some(event_get_type), None);
    def_accessor(vm, proto, "bubbles", Some(event_get_bubbles), None);
    def_accessor(vm, proto, "cancelable", Some(event_get_cancelable), None);
    def_accessor(vm, proto, "composed", Some(event_get_composed), None);
    def_accessor(
        vm,
        proto,
        "defaultPrevented",
        Some(event_get_default_prevented),
        None,
    );
    def_accessor(vm, proto, "target", Some(event_get_target), None);
    def_accessor(vm, proto, "srcElement", Some(event_get_target), None);
    def_accessor(
        vm,
        proto,
        "currentTarget",
        Some(event_get_current_target),
        None,
    );
    def_accessor(vm, proto, "eventPhase", Some(event_get_event_phase), None);
    def_accessor(vm, proto, "isTrusted", Some(event_get_is_trusted), None);
    def_accessor(vm, proto, "timeStamp", Some(event_get_time_stamp), None);
    def_accessor(
        vm,
        proto,
        "cancelBubble",
        Some(event_get_cancel_bubble),
        Some(event_set_cancel_bubble),
    );
    def_accessor(
        vm,
        proto,
        "returnValue",
        Some(event_get_return_value),
        Some(event_set_return_value),
    );

    def_fn_named_len(vm, proto, "preventDefault", 0, event_prevent_default);
    def_fn_named_len(vm, proto, "stopPropagation", 0, event_stop_propagation);
    def_fn_named_len(
        vm,
        proto,
        "stopImmediatePropagation",
        0,
        event_stop_immediate_propagation,
    );
    def_fn_named_len(vm, proto, "composedPath", 0, event_composed_path);
    def_fn_named_len(vm, proto, "initEvent", 1, event_init_event);

    let k_tag = sym_key_atom(vm, SYM_TO_STRING_TAG);
    let tag_val = Value::from_str_id(vm.heap.alloc_str("Event"));
    vm.heap.set_own_prop(proto, k_tag, tag_val);
    set_prop_attrs(vm, proto, k_tag, false, false, true);

    let ctor = vm.web_apis_state.event_ctor;
    finalize_lazy_prototype(vm, ctor, proto);
    proto
}

pub(crate) fn ensure_custom_event_proto(vm: &mut Vm) -> u32 {
    if is_valid_oid(vm.web_apis_state.custom_event_proto) {
        return vm.web_apis_state.custom_event_proto;
    }
    let ev_proto = ensure_event_proto(vm);
    let shape = vm.heap.shapes.root_for_proto(ev_proto);
    let proto = vm.heap.alloc_obj(shape, ObjKind::Plain, NO_EXTRA);
    vm.web_apis_state.custom_event_proto = proto;

    def_accessor(vm, proto, "detail", Some(custom_event_get_detail), None);
    def_fn_named_len(vm, proto, "initCustomEvent", 1, custom_event_init);

    let k_tag = sym_key_atom(vm, SYM_TO_STRING_TAG);
    let tag_val = Value::from_str_id(vm.heap.alloc_str("CustomEvent"));
    vm.heap.set_own_prop(proto, k_tag, tag_val);
    set_prop_attrs(vm, proto, k_tag, false, false, true);

    let ctor = vm.web_apis_state.custom_event_ctor;
    finalize_lazy_prototype(vm, ctor, proto);
    proto
}

pub(crate) fn ensure_event_target_proto(vm: &mut Vm) -> u32 {
    if is_valid_oid(vm.web_apis_state.event_target_proto) {
        return vm.web_apis_state.event_target_proto;
    }
    let proto = vm.heap.alloc_plain_obj();
    vm.web_apis_state.event_target_proto = proto;

    def_fn_named_len(vm, proto, "addEventListener", 2, et_add_event_listener);
    def_fn_named_len(
        vm,
        proto,
        "removeEventListener",
        2,
        et_remove_event_listener,
    );
    def_fn_named_len(vm, proto, "dispatchEvent", 1, et_dispatch_event);

    let k_tag = sym_key_atom(vm, SYM_TO_STRING_TAG);
    let tag_val = Value::from_str_id(vm.heap.alloc_str("EventTarget"));
    vm.heap.set_own_prop(proto, k_tag, tag_val);
    set_prop_attrs(vm, proto, k_tag, false, false, true);

    let ctor = vm.web_apis_state.event_target_ctor;
    finalize_lazy_prototype(vm, ctor, proto);
    proto
}

// ============================================================================
// Internal Event Allocation & Access Helpers
// ============================================================================

#[inline]
fn get_event_id(vm: &Vm, val: Value) -> Option<usize> {
    let oid = val.as_obj_id()?;
    let atom = vm.interner.lookup(PROP_EVENT_ID)?;
    let id = vm.heap.get_own_prop(oid, atom)?.as_int()?;
    if id >= 0 && (id as usize) < vm.web_apis_state.events.len() {
        Some(id as usize)
    } else {
        None
    }
}

fn require_event_id(vm: &mut Vm, this: Value) -> Result<usize, Value> {
    get_event_id(vm, this)
        .ok_or_else(|| vm.throw_type_error("Illegal invocation: receiver is not an Event"))
}

fn require_custom_event_id(vm: &mut Vm, this: Value) -> Result<usize, Value> {
    let Some(oid) = this.as_obj_id() else {
        return Err(vm.throw_type_error("Illegal invocation: receiver is not a CustomEvent"));
    };
    let has_brand = vm
        .interner
        .lookup(PROP_CE_BRAND)
        .and_then(|a| vm.heap.get_own_prop(oid, a))
        == Some(Value::TRUE);
    if !has_brand {
        return Err(vm.throw_type_error("Illegal invocation: receiver is not a CustomEvent"));
    }
    require_event_id(vm, this)
}

/// Allocate a genuine `Event` instance for internal DOM emitters (e.g., `AbortSignal`).
pub(crate) fn alloc_internal_event(
    vm: &mut Vm,
    event_type: &str,
    target: Value,
    is_trusted: bool,
) -> Value {
    let proto = ensure_event_proto(vm);
    let shape = vm.heap.shapes.root_for_proto(proto);
    let oid = vm.heap.alloc_obj(shape, ObjKind::Plain, NO_EXTRA);
    let id = vm.web_apis_state.events.len();
    let ts = vm.current_now_ms();
    vm.web_apis_state.events.push(EventData {
        event_type: event_type.to_owned(),
        bubbles: false,
        cancelable: false,
        composed: false,
        default_prevented: false,
        stop_propagation: false,
        stop_immediate_propagation: false,
        dispatching: false,
        in_passive_listener: false,
        is_trusted,
        event_phase: if target.is_null() {
            PHASE_NONE
        } else {
            PHASE_AT_TARGET
        },
        time_stamp: ts,
        target,
        current_target: target,
        detail: Value::NULL,
    });
    let k_id = vm.interner.intern(PROP_EVENT_ID);
    vm.heap.set_own_prop(oid, k_id, Value::from_int(id as i32));
    Value::from_obj_id(oid)
}

fn parse_event_init(vm: &mut Vm, init: Value) -> Result<(bool, bool, bool), Value> {
    if init.is_nullish() {
        return Ok((false, false, false));
    }
    if !init.is_obj() {
        return Err(vm.throw_type_error("EventInit must be an object"));
    }
    let b_v = get_prop_str(vm, init, "bubbles")?;
    let c_v = get_prop_str(vm, init, "cancelable")?;
    let cmp_v = get_prop_str(vm, init, "composed")?;
    let bubbles = vm.is_truthy(b_v);
    let cancelable = vm.is_truthy(c_v);
    let composed = vm.is_truthy(cmp_v);
    Ok((bubbles, cancelable, composed))
}

fn event_ctor(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    if vm.current_new_target.is_undefined() {
        return Err(vm.throw_type_error(
            "Failed to construct 'Event': Please use the 'new' operator",
        ));
    }
    let Some(&type_arg) = args.first() else {
        return Err(vm.throw_type_error(
            "Failed to construct 'Event': 1 argument required, but only 0 present",
        ));
    };
    let event_type = to_string_checked(vm, type_arg)?;
    let init = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let (bubbles, cancelable, composed) = parse_event_init(vm, init)?;

    let default_proto = ensure_event_proto(vm);
    let proto = proto_from_new_target(vm, default_proto)?;
    let shape = vm.heap.shapes.root_for_proto(proto);
    let oid = vm.heap.alloc_obj(shape, ObjKind::Plain, NO_EXTRA);
    let id = vm.web_apis_state.events.len();
    let ts = vm.current_now_ms();
    vm.web_apis_state.events.push(EventData {
        event_type,
        bubbles,
        cancelable,
        composed,
        default_prevented: false,
        stop_propagation: false,
        stop_immediate_propagation: false,
        dispatching: false,
        in_passive_listener: false,
        is_trusted: false,
        event_phase: PHASE_NONE,
        time_stamp: ts,
        target: Value::NULL,
        current_target: Value::NULL,
        detail: Value::NULL,
    });
    let k_id = vm.interner.intern(PROP_EVENT_ID);
    vm.heap.set_own_prop(oid, k_id, Value::from_int(id as i32));
    Ok(Value::from_obj_id(oid))
}

fn custom_event_ctor(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    if vm.current_new_target.is_undefined() {
        return Err(vm.throw_type_error(
            "Failed to construct 'CustomEvent': Please use the 'new' operator",
        ));
    }
    let Some(&type_arg) = args.first() else {
        return Err(vm.throw_type_error(
            "Failed to construct 'CustomEvent': 1 argument required, but only 0 present",
        ));
    };
    let event_type = to_string_checked(vm, type_arg)?;
    let init = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let (bubbles, cancelable, composed) = parse_event_init(vm, init)?;
    let detail = if init.is_obj() {
        let d = get_prop_str(vm, init, "detail")?;
        if d.is_undefined() {
            Value::NULL
        } else {
            d
        }
    } else {
        Value::NULL
    };

    let default_proto = ensure_custom_event_proto(vm);
    let proto = proto_from_new_target(vm, default_proto)?;
    let shape = vm.heap.shapes.root_for_proto(proto);
    let oid = vm.heap.alloc_obj(shape, ObjKind::Plain, NO_EXTRA);
    let id = vm.web_apis_state.events.len();
    let ts = vm.current_now_ms();
    vm.web_apis_state.events.push(EventData {
        event_type,
        bubbles,
        cancelable,
        composed,
        default_prevented: false,
        stop_propagation: false,
        stop_immediate_propagation: false,
        dispatching: false,
        in_passive_listener: false,
        is_trusted: false,
        event_phase: PHASE_NONE,
        time_stamp: ts,
        target: Value::NULL,
        current_target: Value::NULL,
        detail,
    });
    let k_id = vm.interner.intern(PROP_EVENT_ID);
    let k_ce = vm.interner.intern(PROP_CE_BRAND);
    vm.heap.set_own_prop(oid, k_id, Value::from_int(id as i32));
    vm.heap.set_own_prop(oid, k_ce, Value::TRUE);
    Ok(Value::from_obj_id(oid))
}

// ============================================================================
// `Event` & `CustomEvent` Prototype Getters / Methods
// ============================================================================

fn event_get_type(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let id = require_event_id(vm, this)?;
    let s = vm.web_apis_state.events[id].event_type.clone();
    Ok(Value::from_str_id(vm.heap.alloc_string(s)))
}

fn event_get_bubbles(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let id = require_event_id(vm, this)?;
    Ok(Value::from_bool(vm.web_apis_state.events[id].bubbles))
}

fn event_get_cancelable(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let id = require_event_id(vm, this)?;
    Ok(Value::from_bool(vm.web_apis_state.events[id].cancelable))
}

fn event_get_composed(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let id = require_event_id(vm, this)?;
    Ok(Value::from_bool(vm.web_apis_state.events[id].composed))
}

fn event_get_default_prevented(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let id = require_event_id(vm, this)?;
    Ok(Value::from_bool(
        vm.web_apis_state.events[id].default_prevented,
    ))
}

fn event_get_target(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let id = require_event_id(vm, this)?;
    Ok(vm.web_apis_state.events[id].target)
}

fn event_get_current_target(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let id = require_event_id(vm, this)?;
    Ok(vm.web_apis_state.events[id].current_target)
}

fn event_get_event_phase(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let id = require_event_id(vm, this)?;
    Ok(Value::from_int(vm.web_apis_state.events[id].event_phase))
}

fn event_get_is_trusted(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let id = require_event_id(vm, this)?;
    Ok(Value::from_bool(vm.web_apis_state.events[id].is_trusted))
}

fn event_get_time_stamp(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let id = require_event_id(vm, this)?;
    Ok(Value::from_number(vm.web_apis_state.events[id].time_stamp))
}

fn event_get_cancel_bubble(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let id = require_event_id(vm, this)?;
    Ok(Value::from_bool(
        vm.web_apis_state.events[id].stop_propagation,
    ))
}

fn event_set_cancel_bubble(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let id = require_event_id(vm, this)?;
    let v = args.first().copied().unwrap_or(Value::UNDEFINED);
    if vm.is_truthy(v) {
        vm.web_apis_state.events[id].stop_propagation = true;
    }
    Ok(Value::UNDEFINED)
}

fn event_get_return_value(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let id = require_event_id(vm, this)?;
    Ok(Value::from_bool(
        !vm.web_apis_state.events[id].default_prevented,
    ))
}

fn event_set_return_value(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let id = require_event_id(vm, this)?;
    let v = args.first().copied().unwrap_or(Value::UNDEFINED);
    let truthy = vm.is_truthy(v);
    let ev = &mut vm.web_apis_state.events[id];
    if !truthy && ev.cancelable && !ev.in_passive_listener {
        ev.default_prevented = true;
    }
    Ok(Value::UNDEFINED)
}

fn event_prevent_default(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let id = require_event_id(vm, this)?;
    let ev = &mut vm.web_apis_state.events[id];
    if ev.cancelable && !ev.in_passive_listener {
        ev.default_prevented = true;
    }
    Ok(Value::UNDEFINED)
}

fn event_stop_propagation(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let id = require_event_id(vm, this)?;
    vm.web_apis_state.events[id].stop_propagation = true;
    Ok(Value::UNDEFINED)
}

fn event_stop_immediate_propagation(
    vm: &mut Vm,
    this: Value,
    _args: &[Value],
) -> Result<Value, Value> {
    let id = require_event_id(vm, this)?;
    let ev = &mut vm.web_apis_state.events[id];
    ev.stop_propagation = true;
    ev.stop_immediate_propagation = true;
    Ok(Value::UNDEFINED)
}

fn event_composed_path(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let id = require_event_id(vm, this)?;
    let ev = &vm.web_apis_state.events[id];
    let elems = if ev.dispatching && !ev.current_target.is_nullish() {
        vec![ev.current_target]
    } else {
        Vec::new()
    };
    Ok(Value::from_obj_id(vm.heap.alloc_array(elems)))
}

fn event_init_event(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let id = require_event_id(vm, this)?;
    if vm.web_apis_state.events[id].dispatching {
        return Ok(Value::UNDEFINED);
    }
    let Some(&type_arg) = args.first() else {
        return Err(vm.throw_type_error("Event.initEvent requires at least 1 argument"));
    };
    let event_type = to_string_checked(vm, type_arg)?;
    let bubbles = args.get(1).copied().is_some_and(|v| vm.is_truthy(v));
    let cancelable = args.get(2).copied().is_some_and(|v| vm.is_truthy(v));
    let ev = &mut vm.web_apis_state.events[id];
    ev.event_type = event_type;
    ev.bubbles = bubbles;
    ev.cancelable = cancelable;
    ev.default_prevented = false;
    ev.stop_propagation = false;
    ev.stop_immediate_propagation = false;
    ev.is_trusted = false;
    ev.target = Value::NULL;
    Ok(Value::UNDEFINED)
}

fn custom_event_get_detail(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let id = require_custom_event_id(vm, this)?;
    Ok(vm.web_apis_state.events[id].detail)
}

fn custom_event_init(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let id = require_custom_event_id(vm, this)?;
    if vm.web_apis_state.events[id].dispatching {
        return Ok(Value::UNDEFINED);
    }
    let Some(&type_arg) = args.first() else {
        return Err(vm.throw_type_error("CustomEvent.initCustomEvent requires at least 1 argument"));
    };
    let event_type = to_string_checked(vm, type_arg)?;
    let bubbles = args.get(1).copied().is_some_and(|v| vm.is_truthy(v));
    let cancelable = args.get(2).copied().is_some_and(|v| vm.is_truthy(v));
    let detail = args
        .get(3)
        .copied()
        .filter(|v| !v.is_undefined())
        .unwrap_or(Value::NULL);
    let ev = &mut vm.web_apis_state.events[id];
    ev.event_type = event_type;
    ev.bubbles = bubbles;
    ev.cancelable = cancelable;
    ev.detail = detail;
    ev.default_prevented = false;
    ev.stop_propagation = false;
    ev.stop_immediate_propagation = false;
    ev.is_trusted = false;
    ev.target = Value::NULL;
    Ok(Value::UNDEFINED)
}

// ============================================================================
// `EventTarget` Constructor & Methods
// ============================================================================

fn event_target_ctor(vm: &mut Vm, _this: Value, _args: &[Value]) -> Result<Value, Value> {
    if vm.current_new_target.is_undefined() {
        return Err(vm.throw_type_error(
            "Failed to construct 'EventTarget': Please use the 'new' operator",
        ));
    }
    let default_proto = ensure_event_target_proto(vm);
    let proto = proto_from_new_target(vm, default_proto)?;
    let shape = vm.heap.shapes.root_for_proto(proto);
    let oid = vm.heap.alloc_obj(shape, ObjKind::Plain, NO_EXTRA);
    let id = vm.web_apis_state.event_targets.len();
    vm.web_apis_state
        .event_targets
        .push(EventTargetData::default());
    let k_id = vm.interner.intern(PROP_ET_ID);
    vm.heap.set_own_prop(oid, k_id, Value::from_int(id as i32));
    Ok(Value::from_obj_id(oid))
}

fn require_event_target_id(vm: &mut Vm, this: Value) -> Result<usize, Value> {
    let Some(oid) = this.as_obj_id() else {
        return Err(vm.throw_type_error("Illegal invocation: receiver is not an EventTarget"));
    };
    if let Some(atom) = vm.interner.lookup(PROP_ET_ID) {
        if let Some(id) = vm.heap.get_own_prop(oid, atom).and_then(Value::as_int) {
            if id >= 0 && (id as usize) < vm.web_apis_state.event_targets.len() {
                return Ok(id as usize);
            }
        }
    }
    // Allow `AbortSignal` instances (which inherit from `EventTarget.prototype`) to participate seamlessly
    if crate::web_streams::is_abort_signal_obj(vm, this) {
        let id = vm.web_apis_state.event_targets.len();
        vm.web_apis_state
            .event_targets
            .push(EventTargetData::default());
        let k_id = vm.interner.intern(PROP_ET_ID);
        vm.heap.set_own_prop(oid, k_id, Value::from_int(id as i32));
        return Ok(id);
    }
    Err(vm.throw_type_error("Illegal invocation: receiver is not an EventTarget"))
}

fn parse_add_listener_opts(
    vm: &mut Vm,
    opt: Value,
) -> Result<(bool, bool, bool, Option<Value>), Value> {
    if opt.is_nullish() {
        return Ok((false, false, false, None));
    }
    if opt.is_obj() {
        let cap_v = get_prop_str(vm, opt, "capture")?;
        let once_v = get_prop_str(vm, opt, "once")?;
        let pas_v = get_prop_str(vm, opt, "passive")?;
        let sig = get_prop_str(vm, opt, "signal")?;
        let capture = vm.is_truthy(cap_v);
        let once = vm.is_truthy(once_v);
        let passive = vm.is_truthy(pas_v);
        let signal = if sig.is_undefined() { None } else { Some(sig) };
        Ok((capture, once, passive, signal))
    } else {
        Ok((vm.is_truthy(opt), false, false, None))
    }
}

fn parse_remove_listener_capture(vm: &mut Vm, opt: Value) -> Result<bool, Value> {
    if opt.is_nullish() {
        return Ok(false);
    }
    if opt.is_obj() {
        let cap_v = get_prop_str(vm, opt, "capture")?;
        Ok(vm.is_truthy(cap_v))
    } else {
        Ok(vm.is_truthy(opt))
    }
}

fn et_abort_remove_cb(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(et_id) = this.as_int().map(|i| i as usize) else {
        return Ok(Value::UNDEFINED);
    };
    let ev_type = args
        .first()
        .copied()
        .and_then(Value::as_str_id)
        .map(|sid| vm.heap.str_ref(sid).to_owned())
        .unwrap_or_default();
    let cb = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let capture = args.get(2).copied().is_some_and(|v| vm.is_truthy(v));
    if let Some(et) = vm.web_apis_state.event_targets.get_mut(et_id) {
        for entry in &mut et.listeners {
            if !entry.removed
                && entry.event_type == ev_type
                && entry.callback == cb
                && entry.capture == capture
            {
                entry.removed = true;
            }
        }
        et.listeners.retain(|e| !e.removed);
    }
    Ok(Value::UNDEFINED)
}

fn et_add_event_listener(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let et_id = require_event_target_id(vm, this)?;
    let type_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let callback = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let opts_arg = args.get(2).copied().unwrap_or(Value::UNDEFINED);

    let event_type = to_string_checked(vm, type_arg)?;
    let (capture, once, passive, signal) = parse_add_listener_opts(vm, opts_arg)?;

    if callback.is_nullish() {
        return Ok(Value::UNDEFINED);
    }
    if !callback.is_obj() {
        return Err(vm.throw_type_error(
            "EventTarget.addEventListener: callback must be a function, an EventListener object, or null",
        ));
    }

    if let Some(sig_val) = signal {
        if !crate::web_streams::is_abort_signal_obj(vm, sig_val) {
            return Err(vm.throw_type_error(
                "EventTarget.addEventListener: signal option must be an AbortSignal",
            ));
        }
        if crate::web_streams::abort_signal_is_aborted(vm, sig_val) {
            return Ok(Value::UNDEFINED);
        }
    }

    let dup = vm.web_apis_state.event_targets[et_id]
        .listeners
        .iter()
        .any(|e| {
            !e.removed
                && e.event_type == event_type
                && e.callback == callback
                && e.capture == capture
        });
    if !dup {
        vm.web_apis_state.event_targets[et_id]
            .listeners
            .push(EventListenerEntry {
                event_type: event_type.clone(),
                callback,
                capture,
                once,
                passive,
                removed: false,
            });

        if let Some(sig_val) = signal {
            let target_fn = vm.heap.alloc_native_fn(atoms::EMPTY, et_abort_remove_cb);
            let type_val = Value::from_str_id(vm.heap.alloc_string(event_type));
            let bound = vm.heap.alloc_bound_fn(BoundFnData {
                target: target_fn,
                bound_this: Value::from_int(et_id as i32),
                bound_args: vec![type_val, callback, Value::from_bool(capture)],
            });
            let _ = crate::web_streams::abort_signal_register_listener(
                vm,
                sig_val,
                Value::from_obj_id(bound),
            );
        }
    }

    Ok(Value::UNDEFINED)
}

fn et_remove_event_listener(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let et_id = require_event_target_id(vm, this)?;
    let type_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let callback = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let opts_arg = args.get(2).copied().unwrap_or(Value::UNDEFINED);

    let event_type = to_string_checked(vm, type_arg)?;
    let capture = parse_remove_listener_capture(vm, opts_arg)?;

    if callback.is_nullish() {
        return Ok(Value::UNDEFINED);
    }
    let et = &mut vm.web_apis_state.event_targets[et_id];
    for entry in &mut et.listeners {
        if !entry.removed
            && entry.event_type == event_type
            && entry.callback == callback
            && entry.capture == capture
        {
            entry.removed = true;
            break;
        }
    }
    et.listeners.retain(|e| !e.removed);
    Ok(Value::UNDEFINED)
}

fn et_dispatch_event(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let et_id = require_event_target_id(vm, this)?;
    let Some(&event_val) = args.first() else {
        return Err(vm.throw_type_error(
            "Failed to execute 'dispatchEvent' on 'EventTarget': 1 argument required",
        ));
    };
    let Some(ev_id) = get_event_id(vm, event_val) else {
        return Err(vm.throw_type_error(
            "Failed to execute 'dispatchEvent' on 'EventTarget': parameter 1 is not of type 'Event'",
        ));
    };
    if vm.web_apis_state.events[ev_id].dispatching {
        return Err(throw_dom_exception(
            vm,
            "InvalidStateError",
            "The event is already being dispatched.",
        ));
    }

    let ev_type = {
        let ev = &mut vm.web_apis_state.events[ev_id];
        ev.dispatching = true;
        ev.stop_propagation = false;
        ev.stop_immediate_propagation = false;
        ev.target = this;
        ev.current_target = this;
        ev.event_phase = PHASE_AT_TARGET;
        ev.event_type.clone()
    };

    // Snapshot matching listeners (per WHATWG DOM §2.9)
    let snapshot: Vec<(Value, bool, bool, bool)> = vm.web_apis_state.event_targets[et_id]
        .listeners
        .iter()
        .filter(|e| !e.removed && e.event_type == ev_type)
        .map(|e| (e.callback, e.capture, e.once, e.passive))
        .collect();

    let root_mark = vm.temp_roots.len();
    vm.temp_roots.push(this);
    vm.temp_roots.push(event_val);
    for &(cb, _, _, _) in &snapshot {
        vm.temp_roots.push(cb);
    }

    let mut first_err: Option<Value> = None;
    for (cb, capture, once, passive) in snapshot {
        if vm.web_apis_state.events[ev_id].stop_immediate_propagation {
            break;
        }
        // Verify listener was not removed by an earlier listener during this dispatch
        let still_present = {
            let et = &mut vm.web_apis_state.event_targets[et_id];
            if let Some(pos) = et.listeners.iter().position(|e| {
                !e.removed && e.event_type == ev_type && e.callback == cb && e.capture == capture
            }) {
                if once {
                    et.listeners.remove(pos);
                }
                true
            } else {
                false
            }
        };
        if !still_present {
            continue;
        }

        vm.web_apis_state.events[ev_id].in_passive_listener = passive;
        let call_res = if is_callable(vm, cb) {
            vm.call_value(cb, this, &[event_val])
        } else {
            match get_prop_str(vm, cb, "handleEvent") {
                Ok(he) if is_callable(vm, he) => vm.call_value(he, cb, &[event_val]),
                Ok(_) => Err(vm.throw_type_error("EventListener object has no callable handleEvent")),
                Err(e) => Err(e),
            }
        };
        vm.web_apis_state.events[ev_id].in_passive_listener = false;
        if let Err(e) = call_res {
            first_err = Some(e);
            break;
        }
    }

    vm.temp_roots.truncate(root_mark);
    let canceled = {
        let ev = &mut vm.web_apis_state.events[ev_id];
        ev.dispatching = false;
        ev.current_target = Value::NULL;
        ev.event_phase = PHASE_NONE;
        ev.default_prevented
    };

    if let Some(err) = first_err {
        return Err(err);
    }
    Ok(Value::from_bool(!canceled))
}

use crate::heap::{
    map_key_hash, BoundFnData, ErrorData, IterData, IterKind, MapData, NativeFnData, NativeFnPtr,
    ObjKind, PromiseReaction, PromiseState, SetData, NO_EXTRA,
};
use crate::json::{json_parse, json_stringify};
use crate::shape::INVALID_OBJ;
use crate::value::{Value, JIT_EXCEPTION_BITS};
use crate::vm::{JitFn, Vm};
use kodra_ast::{atoms, Atom};
use rustc_hash::FxHashMap;
use std::borrow::Cow;
use std::collections::hash_map::Entry;
use std::mem::MaybeUninit;
use std::time::{SystemTime, UNIX_EPOCH};

/// Object integrity & metadata flags stored in unused upper bits of `JsObject.flags`
/// (bits 0..=2 are reserved by `heap.rs` for `FLAG_IS_PROTO`, `FLAG_GC_MARK`, `FLAG_GC_FREE`).
const FLAG_NON_EXTENSIBLE: u8 = 1 << 3;
const FLAG_SEALED: u8 = 1 << 4;
const FLAG_FROZEN: u8 = 1 << 5;
/// Bit 6: object is a JS Iterator (`ArrayIterator`/`MapIterator`/`SetIterator`/`StringIterator`).
const FLAG_IS_ITERATOR: u8 = 1 << 6;
/// Bit 7: object has at least one own accessor or non-default property descriptor metadata.
const FLAG_HAS_OWN_META: u8 = 1 << 7;

// Property attribute bitmask stored in hidden `\x01pmeta` map when non-default
const ATTR_WRITABLE: i32 = 1 << 0;
const ATTR_ENUMERABLE: i32 = 1 << 1;
const ATTR_CONFIGURABLE: i32 = 1 << 2;
const ATTR_DEFAULT_DATA: i32 = ATTR_WRITABLE | ATTR_ENUMERABLE | ATTR_CONFIGURABLE;

// Well-known Symbol IDs (allocated deterministically in `install_builtins` on a fresh Heap)
pub(crate) const SYM_ITERATOR: u32 = 0;
pub(crate) const SYM_ASYNC_ITERATOR: u32 = 1;
pub(crate) const SYM_TO_STRING_TAG: u32 = 2;
pub(crate) const SYM_SPECIES: u32 = 3;
pub(crate) const SYM_HAS_INSTANCE: u32 = 4;
pub(crate) const SYM_TO_PRIMITIVE: u32 = 5;
pub(crate) const SYM_IS_CONCAT_SPREADABLE: u32 = 6;
const SYM_MATCH: u32 = 7;
const SYM_MATCH_ALL: u32 = 8;
const SYM_REPLACE: u32 = 9;
const SYM_SEARCH: u32 = 10;
const SYM_SPLIT: u32 = 11;
const SYM_UNSCOPABLES: u32 = 12;
const SYM_DISPOSE: u32 = 13;
const SYM_ASYNC_DISPOSE: u32 = 14;

/// Maximum dense array allocation allowed in `new Array(n)` / `defineProperty` to avoid OOM SIGABRT.
const MAX_DENSE_ARRAY_LEN: usize = 4_194_304;

const STORE_PMETA: &str = "\x01store:pmeta";
const STORE_PRIM: &str = "\x01store:prim";
const STORE_ITER: &str = "\x01store:iter";
const STORE_RAW_JSON: &str = "\x01store:raw_json";
const STORE_SYM_REG: &str = "\x01store:sym_reg";
const STORE_SYM_REV: &str = "\x01store:sym_rev";
const STORE_KEY_ORDER: &str = "\x01store:key_order";

fn get_or_init_internal_map(vm: &mut Vm, store_name: &str) -> usize {
    let atom = vm.interner.intern(store_name);
    if let Some(oid) = vm.get_global(atom).and_then(Value::as_obj_id) {
        let obj = vm.heap.objects[oid as usize];
        if obj.kind == ObjKind::Map {
            return obj.extra as usize;
        }
    }
    let oid = vm.heap.alloc_map(MapData::default());
    vm.set_global(atom, Value::from_obj_id(oid));
    vm.heap.objects[oid as usize].extra as usize
}

#[inline]
fn get_internal_map(vm: &Vm, store_name: &str) -> Option<usize> {
    let atom = vm.interner.lookup(store_name)?;
    let oid = vm.get_global(atom)?.as_obj_id()?;
    let obj = vm.heap.objects[oid as usize];
    if obj.kind == ObjKind::Map {
        Some(obj.extra as usize)
    } else {
        None
    }
}

#[inline]
fn internal_map_get_u32(vm: &Vm, store_name: &str, key_u32: u32) -> Option<Value> {
    let mid = get_internal_map(vm, store_name)?;
    let kv = Value::from_int(key_u32 as i32);
    let kh = map_key_hash(&vm.heap, kv);
    let m = &vm.heap.maps[mid];
    m.index.get(&kh).map(|&idx| m.entries[idx].1)
}

fn internal_map_set_u32(vm: &mut Vm, store_name: &str, key_u32: u32, val: Value) {
    let mid = get_or_init_internal_map(vm, store_name);
    let kv = Value::from_int(key_u32 as i32);
    let kh = map_key_hash(&vm.heap, kv);
    let m = &mut vm.heap.maps[mid];
    match m.index.entry(kh) {
        Entry::Occupied(e) => {
            m.entries[*e.get()].1 = val;
        }
        Entry::Vacant(e) => {
            let idx = m.entries.len();
            m.entries.push((kv, val));
            e.insert(idx);
            m.live_count += 1;
        }
    }
}

fn internal_map_remove_u32(vm: &mut Vm, store_name: &str, key_u32: u32) {
    let Some(mid) = get_internal_map(vm, store_name) else {
        return;
    };
    let kv = Value::from_int(key_u32 as i32);
    let kh = map_key_hash(&vm.heap, kv);
    let m = &mut vm.heap.maps[mid];
    if let Some(idx) = m.index.remove(&kh) {
        m.entries[idx] = (Value::EMPTY, Value::UNDEFINED);
        m.live_count -= 1;
    }
}

const WELL_KNOWN_SYM_KEYS: [&str; 15] = [
    "\x01sym:0",
    "\x01sym:1",
    "\x01sym:2",
    "\x01sym:3",
    "\x01sym:4",
    "\x01sym:5",
    "\x01sym:6",
    "\x01sym:7",
    "\x01sym:8",
    "\x01sym:9",
    "\x01sym:10",
    "\x01sym:11",
    "\x01sym:12",
    "\x01sym:13",
    "\x01sym:14",
];

const WELL_KNOWN_LEGACY_SYM_KEYS: [&str; 15] = [
    "Symbol(Symbol.iterator)",
    "Symbol(Symbol.asyncIterator)",
    "Symbol(Symbol.toStringTag)",
    "Symbol(Symbol.species)",
    "Symbol(Symbol.hasInstance)",
    "Symbol(Symbol.toPrimitive)",
    "Symbol(Symbol.isConcatSpreadable)",
    "Symbol(Symbol.match)",
    "Symbol(Symbol.matchAll)",
    "Symbol(Symbol.replace)",
    "Symbol(Symbol.search)",
    "Symbol(Symbol.split)",
    "Symbol(Symbol.unscopables)",
    "Symbol(Symbol.dispose)",
    "Symbol(Symbol.asyncDispose)",
];

/// Shared Symbol property-key convention with `vm.rs`.
#[inline]
pub(crate) fn sym_key_atom(vm: &mut Vm, sym_id: u32) -> Atom {
    if (sym_id as usize) < WELL_KNOWN_SYM_KEYS.len() {
        return vm.interner.intern(WELL_KNOWN_SYM_KEYS[sym_id as usize]);
    }
    let mut buf = [0u8; 24];
    buf[..5].copy_from_slice(b"\x01sym:");
    let mut digits = [0u8; 10];
    let mut dlen = 0usize;
    let mut n = sym_id;
    if n == 0 {
        digits[0] = b'0';
        dlen = 1;
    } else {
        while n > 0 {
            digits[dlen] = b'0' + (n % 10) as u8;
            n /= 10;
            dlen += 1;
        }
    }
    for i in 0..dlen {
        buf[5 + i] = digits[dlen - 1 - i];
    }
    // SAFETY: prefix + ASCII digits are valid UTF-8.
    let key = unsafe { std::str::from_utf8_unchecked(&buf[..5 + dlen]) };
    vm.interner.intern(key)
}

#[inline]
fn is_internal_key(s: &str) -> bool {
    s.starts_with('\x01')
}

#[inline]
fn parse_sym_key(s: &str) -> Option<u32> {
    s.strip_prefix("\x01sym:").and_then(|n| n.parse::<u32>().ok())
}

pub(crate) fn set_prop_attrs(
    vm: &mut Vm,
    oid: u32,
    key: Atom,
    writable: bool,
    enumerable: bool,
    configurable: bool,
) {
    let bits = (if writable { ATTR_WRITABLE } else { 0 })
        | (if enumerable { ATTR_ENUMERABLE } else { 0 })
        | (if configurable { ATTR_CONFIGURABLE } else { 0 });
    let had_meta = (vm.heap.objects[oid as usize].flags & FLAG_HAS_OWN_META) != 0;
    let meta_oid = if had_meta {
        if let Some(m) = internal_map_get_u32(vm, STORE_PMETA, oid).and_then(Value::as_obj_id) {
            m
        } else {
            if bits == ATTR_DEFAULT_DATA {
                return;
            }
            let null_shape = vm.heap.shapes.root_for_proto(INVALID_OBJ);
            let m = vm.heap.alloc_obj(null_shape, ObjKind::Plain, NO_EXTRA);
            internal_map_set_u32(vm, STORE_PMETA, oid, Value::from_obj_id(m));
            m
        }
    } else {
        if bits == ATTR_DEFAULT_DATA {
            return;
        }
        // Fresh metadata table (also clears any stale entry from a previously GC-reused oid)
        let null_shape = vm.heap.shapes.root_for_proto(INVALID_OBJ);
        let m = vm.heap.alloc_obj(null_shape, ObjKind::Plain, NO_EXTRA);
        internal_map_set_u32(vm, STORE_PMETA, oid, Value::from_obj_id(m));
        internal_map_remove_u32(vm, STORE_PRIM, oid);
        m
    };
    vm.heap.objects[oid as usize].flags |= FLAG_HAS_OWN_META;
    vm.heap.set_own_prop(meta_oid, key, Value::from_int(bits));
}

#[inline]
pub(crate) fn get_prop_attrs(vm: &Vm, oid: u32, key: Atom) -> Option<(bool, bool, bool)> {
    if (vm.heap.objects[oid as usize].flags & FLAG_HAS_OWN_META) == 0 {
        return None;
    }
    let meta_oid = internal_map_get_u32(vm, STORE_PMETA, oid)?.as_obj_id()?;
    let bits = vm.heap.get_own_prop(meta_oid, key)?.as_int()?;
    Some((
        (bits & ATTR_WRITABLE) != 0,
        (bits & ATTR_ENUMERABLE) != 0,
        (bits & ATTR_CONFIGURABLE) != 0,
    ))
}

pub(crate) fn def_fn_meta(vm: &mut Vm, fn_oid: u32, name_str: &str, arity: i32) {
    let n_sid = vm.heap.alloc_str(name_str);
    vm.heap.set_own_prop(fn_oid, atoms::LENGTH, Value::from_int(arity));
    vm.heap.set_own_prop(fn_oid, atoms::NAME, Value::from_str_id(n_sid));
    set_prop_attrs(vm, fn_oid, atoms::LENGTH, false, false, true);
    set_prop_attrs(vm, fn_oid, atoms::NAME, false, false, true);
}

pub(crate) fn alloc_builtin_fn(vm: &mut Vm, name: Atom, arity: i32, func: NativeFnPtr) -> u32 {
    let f = vm.heap.alloc_native_fn(name, func);
    let name_str = vm.interner.resolve(name).to_owned();
    def_fn_meta(vm, f, &name_str, arity);
    f
}

pub(crate) fn def_fn_len(vm: &mut Vm, obj: u32, name: Atom, arity: i32, func: NativeFnPtr) -> u32 {
    let f = alloc_builtin_fn(vm, name, arity, func);
    vm.heap.set_own_prop(obj, name, Value::from_obj_id(f));
    set_prop_attrs(vm, obj, name, true, false, true);
    f
}

pub(crate) fn def_fn_named_len(vm: &mut Vm, obj: u32, name: &str, arity: i32, func: NativeFnPtr) -> u32 {
    let atom = vm.interner.intern(name);
    def_fn_len(vm, obj, atom, arity, func)
}

pub(crate) fn def_fn(vm: &mut Vm, obj: u32, name: Atom, func: NativeFnPtr) {
    def_fn_len(vm, obj, name, 0, func);
}

pub(crate) fn def_const_named(vm: &mut Vm, obj: u32, name: &str, val: Value) {
    let atom = vm.interner.intern(name);
    vm.heap.set_own_prop(obj, atom, val);
    set_prop_attrs(vm, obj, atom, false, false, false);
}

pub(crate) fn def_global_fn_named(vm: &mut Vm, global_obj: u32, name: &str, func: NativeFnPtr) {
    def_global_fn_named_len(vm, global_obj, name, 1, func);
}

pub(crate) fn def_global_fn_named_len(vm: &mut Vm, global_obj: u32, name: &str, arity: i32, func: NativeFnPtr) {
    let atom = vm.interner.intern(name);
    let f = Value::from_obj_id(alloc_builtin_fn(vm, atom, arity, func));
    vm.set_global(atom, f);
    vm.heap.set_own_prop(global_obj, atom, f);
    set_prop_attrs(vm, global_obj, atom, true, false, true);
}

pub(crate) fn def_accessor(
    vm: &mut Vm,
    proto: u32,
    name: &str,
    getter: Option<NativeFnPtr>,
    setter: Option<NativeFnPtr>,
) {
    let atom = vm.interner.intern(name);
    def_accessor_atom(vm, proto, atom, name, getter, setter);
}

pub(crate) fn def_accessor_atom(
    vm: &mut Vm,
    proto: u32,
    atom: Atom,
    display_name: &str,
    getter: Option<NativeFnPtr>,
    setter: Option<NativeFnPtr>,
) {
    let get_val = getter.map(|f| {
        let gname = vm.interner.intern(&format!("get {display_name}"));
        Value::from_obj_id(alloc_builtin_fn(vm, gname, 0, f))
    });
    let set_val = setter.map(|f| {
        let sname = vm.interner.intern(&format!("set {display_name}"));
        Value::from_obj_id(alloc_builtin_fn(vm, sname, 1, f))
    });
    vm.heap.accessors.insert(
        (proto, atom),
        crate::heap::Accessor {
            getter: get_val,
            setter: set_val,
        },
    );
    set_prop_attrs(vm, proto, atom, false, false, true);
}

fn alloc_error_typed(vm: &mut Vm, name: &str, msg: Option<String>) -> u32 {
    let (shape, is_builtin_kind) = match name {
        "TypeError" if vm.heap.type_error_proto != INVALID_OBJ => {
            (vm.heap.type_error_root_shape, true)
        }
        "ReferenceError" if vm.heap.reference_error_proto != INVALID_OBJ => {
            (vm.heap.reference_error_root_shape, true)
        }
        "RangeError" if vm.heap.range_error_proto != INVALID_OBJ => {
            (vm.heap.range_error_root_shape, true)
        }
        "SyntaxError" if vm.heap.syntax_error_proto != INVALID_OBJ => {
            (vm.heap.syntax_error_root_shape, true)
        }
        "URIError" if vm.heap.uri_error_proto != INVALID_OBJ => {
            (vm.heap.uri_error_root_shape, true)
        }
        "EvalError" if vm.heap.eval_error_proto != INVALID_OBJ => {
            (vm.heap.eval_error_root_shape, true)
        }
        "Error" if vm.heap.error_proto != INVALID_OBJ => (vm.heap.error_root_shape, true),
        _ => (vm.heap.error_root_shape, false),
    };
    let (frames, frames_truncated, omitted_frames) = vm.capture_raw_stack();
    let msg_str = msg.as_deref().unwrap_or("");
    let code = Some(crate::diag::default_runtime_code(name, msg_str));
    let data = ErrorData {
        name: name.into(),
        message: msg_str.into(),
        frames,
        frames_truncated,
        omitted_frames,
        code,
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
    if !is_builtin_kind {
        let n_val = Value::from_str_id(vm.heap.alloc_str(name));
        vm.heap.set_own_prop(oid, atoms::NAME, n_val);
        set_prop_attrs(vm, oid, atoms::NAME, true, false, true);
    }
    if let Some(m) = msg {
        let m_val = Value::from_str_id(vm.heap.alloc_string(m));
        vm.heap.set_own_prop(oid, atoms::MESSAGE, m_val);
        set_prop_attrs(vm, oid, atoms::MESSAGE, true, false, true);
    }
    oid
}

pub(crate) fn throw_error_kind(vm: &mut Vm, name: &str, msg: impl Into<String>) -> Value {
    let oid = alloc_error_typed(vm, name, Some(msg.into()));
    Value::from_obj_id(oid)
}

fn alloc_well_known_sym(vm: &mut Vm, desc: &str) -> u32 {
    let id = vm.heap.symbols.len() as u32;
    vm.heap.symbols.push(Some(desc.into()));
    id
}

#[inline]
pub(crate) fn is_callable(vm: &Vm, v: Value) -> bool {
    v.as_obj_id().is_some_and(|oid| {
        let k = vm.heap.objects[oid as usize].kind;
        matches!(k, ObjKind::Closure | ObjKind::NativeFn | ObjKind::BoundFn)
            || (k == ObjKind::Proxy && crate::proxy_reflect::proxy_is_callable(vm, oid))
    })
}

fn set_boxed_primitive(vm: &mut Vm, oid: u32, prim: Value) {
    if (vm.heap.objects[oid as usize].flags & FLAG_HAS_OWN_META) == 0 {
        internal_map_remove_u32(vm, STORE_PMETA, oid);
    }
    vm.heap.objects[oid as usize].flags |= FLAG_HAS_OWN_META;
    internal_map_set_u32(vm, STORE_PRIM, oid, prim);
}

/// Box a JS primitive value (`boolean`/`number`/`string`/`symbol`) into its wrapper object.
fn box_primitive_obj(vm: &mut Vm, v: Value) -> Result<Value, Value> {
    if v.is_obj() {
        return Ok(v);
    }
    if v.is_nullish() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Cannot convert undefined or null to object",
        ));
    }
    let proto = if v.is_bool() {
        vm.heap.boolean_proto
    } else if v.is_number() {
        vm.heap.number_proto
    } else if v.is_str() {
        vm.heap.string_proto
    } else if v.is_sym() {
        vm.heap.symbol_proto
    } else if v.is_bigint() {
        vm.heap.bigint_proto
    } else {
        vm.heap.object_proto
    };
    let shape = vm.heap.shapes.root_for_proto(proto);
    let oid = vm.heap.alloc_obj(shape, ObjKind::Plain, NO_EXTRA);
    set_boxed_primitive(vm, oid, v);
    if let Some(sid) = v.as_str_id() {
        let s = vm.heap.str_ref(sid).to_owned();
        let chars: Vec<char> = s.chars().collect();
        let mut buf = [0u8; 4];
        for (i, ch) in chars.iter().enumerate() {
            let cs = ch.encode_utf8(&mut buf);
            let k = vm.interner.intern(&i.to_string());
            let cv = Value::from_str_id(vm.heap.alloc_str(cs));
            vm.heap.set_own_prop(oid, k, cv);
            set_prop_attrs(vm, oid, k, false, true, false);
        }
        vm.heap.set_own_prop(oid, atoms::LENGTH, Value::from_int(chars.len() as i32));
        set_prop_attrs(vm, oid, atoms::LENGTH, false, false, false);
    }
    Ok(Value::from_obj_id(oid))
}

/// Unwrap boxed primitive value from a wrapper object, if present.
#[inline]
fn unbox_primitive(vm: &Vm, v: Value) -> Option<Value> {
    let oid = v.as_obj_id()?;
    if (vm.heap.objects[oid as usize].flags & FLAG_HAS_OWN_META) == 0 {
        return None;
    }
    internal_map_get_u32(vm, STORE_PRIM, oid)
}

/// Find an accessor along the prototype chain of `oid`.
fn find_accessor_chain(vm: &Vm, oid: u32, atom: Atom) -> Option<crate::heap::Accessor> {
    let mut cur = oid;
    let mut depth = 0;
    while cur != INVALID_OBJ && depth < 64 {
        if let Some(acc) = vm.heap.accessors.get(&(cur, atom)) {
            return Some(acc.clone());
        }
        cur = vm.heap.get_proto(cur);
        depth += 1;
    }
    None
}

/// Read property `atom` from object `oid` (invoking getters along the prototype chain).
fn get_prop_atom_checked(vm: &mut Vm, oid: u32, atom: Atom) -> Result<Value, Value> {
    let recv = Value::from_obj_id(oid);
    let obj = vm.heap.objects[oid as usize];
    if obj.kind == ObjKind::Array && (obj.flags & FLAG_IS_ITERATOR) == 0 {
        if atom == atoms::LENGTH {
            return Ok(vm.heap.array_len_value(obj.extra as usize));
        }
        let ks = vm.interner.resolve(atom);
        if let Some(idx) = parse_canonical_array_index(ks) {
            if let Some(acc) = vm.heap.accessors.get(&(oid, atom)).cloned() {
                return if let Some(g) = acc.getter {
                    vm.call_value(g, recv, &[])
                } else {
                    Ok(Value::UNDEFINED)
                };
            }
            let arr = &vm.heap.arrays[obj.extra as usize];
            if (idx as usize) < arr.len() && arr[idx as usize] != Value::EMPTY {
                return Ok(arr[idx as usize]);
            }
        }
    }
    let mut cur = oid;
    let mut depth = 0;
    while cur != INVALID_OBJ && depth < 64 {
        if let Some(acc) = vm.heap.accessors.get(&(cur, atom)).cloned() {
            return if let Some(g) = acc.getter {
                vm.call_value(g, recv, &[])
            } else {
                Ok(Value::UNDEFINED)
            };
        }
        if let Some(v) = vm.heap.get_own_prop(cur, atom) {
            return Ok(v);
        }
        // Check array elements on prototype objects (e.g. `Array.prototype[1] = 1`)
        let cur_obj = vm.heap.objects[cur as usize];
        if cur != oid && cur_obj.kind == ObjKind::Array && (cur_obj.flags & FLAG_IS_ITERATOR) == 0 {
            let ks = vm.interner.resolve(atom);
            if let Some(idx) = parse_canonical_array_index(ks) {
                let arr = &vm.heap.arrays[cur_obj.extra as usize];
                if (idx as usize) < arr.len() && arr[idx as usize] != Value::EMPTY {
                    return Ok(arr[idx as usize]);
                }
            }
        }
        cur = vm.heap.get_proto(cur);
        depth += 1;
    }
    Ok(Value::UNDEFINED)
}

/// Read property `atom` from any JS value (handling primitives via their prototype).
fn get_val_prop_atom(vm: &mut Vm, val: Value, atom: Atom) -> Result<Value, Value> {
    if let Some(oid) = val.as_obj_id() {
        return get_prop_atom_checked(vm, oid, atom);
    }
    if val.is_nullish() {
        let name = vm.interner.resolve(atom).to_owned();
        return Err(throw_error_kind(
            vm,
            "TypeError",
            format!("Cannot read properties of null/undefined (reading '{name}')"),
        ));
    }
    if let Some(sid) = val.as_str_id() {
        if atom == atoms::LENGTH {
            return Ok(Value::from_int(vm.heap.str_ref(sid).encode_utf16().count() as i32));
        }
        let ks = vm.interner.resolve(atom);
        if let Some(idx) = parse_canonical_array_index(ks) {
            let s = vm.heap.str_ref(sid);
            if let Some(ch) = s.chars().nth(idx as usize) {
                let mut buf = [0u8; 4];
                return Ok(Value::from_str_id(vm.heap.alloc_str(ch.encode_utf8(&mut buf))));
            }
        }
    }
    let proto = if val.is_str() {
        vm.heap.string_proto
    } else if val.is_number() {
        vm.heap.number_proto
    } else if val.is_bool() {
        vm.heap.boolean_proto
    } else if val.is_sym() {
        vm.heap.symbol_proto
    } else {
        vm.heap.object_proto
    };
    if proto == INVALID_OBJ {
        return Ok(Value::UNDEFINED);
    }
    let mut cur = proto;
    let mut depth = 0;
    while cur != INVALID_OBJ && depth < 64 {
        if let Some(acc) = vm.heap.accessors.get(&(cur, atom)).cloned() {
            return if let Some(g) = acc.getter {
                vm.call_value(g, val, &[])
            } else {
                Ok(Value::UNDEFINED)
            };
        }
        if let Some(v) = vm.heap.get_own_prop(cur, atom) {
            return Ok(v);
        }
        cur = vm.heap.get_proto(cur);
        depth += 1;
    }
    Ok(Value::UNDEFINED)
}

/// Read a well-known Symbol property (e.g. `SYM_ITERATOR`, `SYM_TO_STRING_TAG`) on any value,
/// checking the shared `\x01sym:{id}` key first (and pre-merge `"Symbol(...)"` fallback for user-set keys).
fn get_sym_prop_val(vm: &mut Vm, val: Value, sym_id: u32) -> Result<Value, Value> {
    let atom = sym_key_atom(vm, sym_id);
    let v = get_val_prop_atom(vm, val, atom)?;
    if !v.is_undefined() {
        return Ok(v);
    }
    // Compatibility fallback while pre-merge `vm.rs` stores JS `obj[Symbol.foo] = x` under `"Symbol(Symbol.foo)"`.
    if let Some(oid) = val.as_obj_id() {
        if (sym_id as usize) < WELL_KNOWN_LEGACY_SYM_KEYS.len() {
            if let Some(legacy_atom) = vm.interner.lookup(WELL_KNOWN_LEGACY_SYM_KEYS[sym_id as usize]) {
                let lv = get_prop_atom_checked(vm, oid, legacy_atom)?;
                if !lv.is_undefined() {
                    return Ok(lv);
                }
            }
        } else if let Some(desc) = vm.heap.symbols.get(sym_id as usize).and_then(|d| d.as_deref()) {
            let legacy_key = format!("Symbol({desc})");
            if let Some(legacy_atom) = vm.interner.lookup(&legacy_key) {
                let lv = get_prop_atom_checked(vm, oid, legacy_atom)?;
                if !lv.is_undefined() {
                    return Ok(lv);
                }
            }
        }
    }
    Ok(Value::UNDEFINED)
}

/// Convert a JS property key `Value` (string/number/object/Symbol) into an `Atom`.
pub(crate) fn val_to_prop_key_atom(vm: &mut Vm, key: Value) -> Result<Atom, Value> {
    if let Some(sid) = key.as_sym_id() {
        return Ok(sym_key_atom(vm, sid));
    }
    if let Some(sid) = key.as_str_id() {
        let s: &str = &vm.heap.strings[sid as usize];
        return Ok(vm.interner.intern(s));
    }
    if let Some(i) = key.as_int() {
        let mut buf = [0u8; 36];
        let s = format_i32_radix(i, 10, &mut buf);
        return Ok(vm.interner.intern(s));
    }
    let prim = to_primitive(vm, key, false)?;
    if let Some(sid) = prim.as_sym_id() {
        return Ok(sym_key_atom(vm, sid));
    }
    let s = vm.val_to_rust_string(prim);
    Ok(vm.interner.intern(&s))
}

/// Hint for ECMA-262 §7.1.1 `ToPrimitive`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum PrimHint {
    Default,
    Number,
    String,
}

/// ECMA-262 §7.1.1.1 `OrdinaryToPrimitive(O, hint)`.
fn ordinary_to_primitive(vm: &mut Vm, val: Value, hint_number: bool) -> Result<Value, Value> {
    let oid = val.as_obj_id().unwrap();
    let order = if hint_number {
        [atoms::VALUE_OF, atoms::TO_STRING]
    } else {
        [atoms::TO_STRING, atoms::VALUE_OF]
    };
    for method_atom in order {
        let m = get_prop_atom_checked(vm, oid, method_atom)?;
        if is_callable(vm, m) {
            let res = vm.call_value(m, val, &[])?;
            if !res.is_obj() {
                return Ok(res);
            }
        }
    }
    Err(throw_error_kind(
        vm,
        "TypeError",
        "Cannot convert object to primitive value",
    ))
}

/// ECMA-262 §7.1.1 `ToPrimitive(input [, preferredType])`.
fn to_primitive_hint(vm: &mut Vm, val: Value, hint: PrimHint) -> Result<Value, Value> {
    if !val.is_obj() {
        return Ok(val);
    }
    // 1. Check `[Symbol.toPrimitive]`
    let exotic = get_sym_prop_val(vm, val, SYM_TO_PRIMITIVE)?;
    if !exotic.is_nullish() {
        if !is_callable(vm, exotic) {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                "Symbol.toPrimitive property is not a function",
            ));
        }
        let hint_str = match hint {
            PrimHint::Default => "default",
            PrimHint::Number => "number",
            PrimHint::String => "string",
        };
        let hint_val = Value::from_str_id(vm.heap.alloc_str(hint_str));
        let res = vm.call_value(exotic, val, &[hint_val])?;
        if res.is_obj() {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                "Cannot convert object to primitive value",
            ));
        }
        return Ok(res);
    }
    // 2. OrdinaryToPrimitive (default hint falls back to "number")
    ordinary_to_primitive(vm, val, hint != PrimHint::String)
}

/// ECMA-262 `ToPrimitive(input, hint)` (`hint_number = true` -> `"number"`, `false` -> `"string"`).
pub(crate) fn to_primitive(vm: &mut Vm, val: Value, hint_number: bool) -> Result<Value, Value> {
    to_primitive_hint(
        vm,
        val,
        if hint_number { PrimHint::Number } else { PrimHint::String },
    )
}

/// ECMA-262 `ToNumber(val)` with Symbol `TypeError` and `ToPrimitive` abrupt propagation.
pub(crate) fn to_number_checked(vm: &mut Vm, val: Value) -> Result<f64, Value> {
    if val.is_int() {
        return Ok(val.as_int_unchecked() as f64);
    }
    if val.is_bigint() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Cannot convert a BigInt value to a number",
        ));
    }
    if let Some(f) = val.as_f64() {
        return Ok(f);
    }
    if val.is_sym() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Cannot convert a Symbol value to a number",
        ));
    }
    if val.is_obj() {
        let prim = to_primitive(vm, val, true)?;
        return to_number_checked(vm, prim);
    }
    if let Some(sid) = val.as_str_id() {
        let s = vm.heap.str_ref(sid).trim();
        if s.is_empty() {
            return Ok(0.0);
        }
        if let Some(bin) = s.strip_prefix("0b").or_else(|| s.strip_prefix("0B")) {
            return Ok(u64::from_str_radix(bin, 2).map(|u| u as f64).unwrap_or(f64::NAN));
        }
        if let Some(oct) = s.strip_prefix("0o").or_else(|| s.strip_prefix("0O")) {
            return Ok(u64::from_str_radix(oct, 8).map(|u| u as f64).unwrap_or(f64::NAN));
        }
    }
    Ok(vm.to_number(val))
}

/// ECMA-262 `ToString(val)` with Symbol `TypeError` and `ToPrimitive` abrupt propagation.
pub(crate) fn to_string_checked(vm: &mut Vm, val: Value) -> Result<String, Value> {
    if let Some(sid) = val.as_str_id() {
        return Ok(vm.heap.str_ref(sid).to_owned());
    }
    if val.is_sym() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Cannot convert a Symbol value to a string",
        ));
    }
    if val.is_obj() {
        let prim = to_primitive(vm, val, false)?;
        return to_string_checked(vm, prim);
    }
    Ok(vm.val_to_rust_string(val))
}

/// ECMA-262 `ToIntegerOrInfinity(val)`.
#[inline]
pub(crate) fn to_integer_or_infinity(vm: &mut Vm, val: Value) -> Result<f64, Value> {
    if val.is_int() {
        return Ok(val.as_int_unchecked() as f64);
    }
    let n = to_number_checked(vm, val)?;
    if n.is_nan() || n == 0.0 {
        Ok(0.0)
    } else if n.is_infinite() {
        Ok(n)
    } else {
        Ok(n.trunc())
    }
}

/// ECMA-262 `ToLength(val)` -> `0 ..= 2^53 - 1`.
#[inline]
fn to_length_checked(vm: &mut Vm, val: Value) -> Result<u64, Value> {
    if val.is_int() {
        let i = val.as_int_unchecked();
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

#[inline]
fn to_relative_index_checked(vm: &mut Vm, val: Value, len: u64) -> Result<u64, Value> {
    let n = to_integer_or_infinity(vm, val)?;
    if n.is_infinite() {
        return Ok(if n.is_sign_negative() { 0 } else { len });
    }
    let len_f = len as f64;
    if n < 0.0 {
        Ok((len_f + n).max(0.0) as u64)
    } else {
        Ok(n.min(len_f) as u64)
    }
}

/// ECMA-262 §7.4.6 `IteratorClose`: calls `iterator.return()` suppressing close errors
/// when `abrupt == true` so the original error wins.
fn iterator_close_es(vm: &mut Vm, iter: Value, abrupt: bool) -> Result<(), Value> {
    let Some(iter_oid) = iter.as_obj_id() else {
        return Ok(());
    };
    let a_return = vm.interner.intern("return");
    let ret_fn = match get_prop_atom_checked(vm, iter_oid, a_return) {
        Ok(v) => v,
        Err(e) => return if abrupt { Ok(()) } else { Err(e) },
    };
    if ret_fn.is_nullish() {
        return Ok(());
    }
    if !is_callable(vm, ret_fn) {
        return if abrupt {
            Ok(())
        } else {
            Err(throw_error_kind(
                vm,
                "TypeError",
                "Iterator return property is not callable",
            ))
        };
    }
    match vm.call_value(ret_fn, iter, &[]) {
        Ok(res) => {
            if !abrupt && !res.is_obj() {
                Err(throw_error_kind(
                    vm,
                    "TypeError",
                    "Iterator result is not an object",
                ))
            } else {
                Ok(())
            }
        }
        Err(e) => if abrupt { Ok(()) } else { Err(e) },
    }
}

/// Streaming ECMA-262 `GetIterator` loop with `IteratorClose` on error and fast paths for
/// unmodified dense Arrays, Sets, and Maps.
fn for_each_iterable_es<F>(vm: &mut Vm, iterable: Value, mut f: F) -> Result<(), Value>
where
    F: FnMut(&mut Vm, Value) -> Result<(), Value>,
{
    if iterable.is_nullish() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Value is not iterable",
        ));
    }
    let iter_method = get_sym_prop_val(vm, iterable, SYM_ITERATOR)?;
    if iter_method.is_nullish() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Value is not iterable",
        ));
    }
    if !is_callable(vm, iter_method) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Symbol.iterator is not a function",
        ));
    }
    if let Some(oid) = iterable.as_obj_id() {
        let obj = vm.heap.objects[oid as usize];
        if (obj.flags & (FLAG_IS_ITERATOR | FLAG_HAS_OWN_META)) == 0 {
            let method_is_builtin = iter_method.as_obj_id().is_some_and(|moid| {
                vm.heap.objects[moid as usize].kind == ObjKind::NativeFn
            });
            if method_is_builtin {
                let sym_atom = sym_key_atom(vm, SYM_ITERATOR);
                match obj.kind {
                    ObjKind::Array
                        if vm.heap.get_own_prop(oid, sym_atom).is_none()
                            && vm.heap.get_own_prop(vm.heap.array_proto, sym_atom)
                                == Some(iter_method) =>
                    {
                        let elems = vm.heap.arrays[obj.extra as usize].clone();
                        for raw in elems {
                            let v = if raw == Value::EMPTY { Value::UNDEFINED } else { raw };
                            f(vm, v)?;
                        }
                        return Ok(());
                    }
                    ObjKind::Set
                        if vm.heap.get_own_prop(oid, sym_atom).is_none()
                            && vm.heap.get_own_prop(vm.heap.set_proto, sym_atom)
                                == Some(iter_method) =>
                    {
                        let items: Vec<Value> = vm.heap.sets[obj.extra as usize]
                            .items
                            .iter()
                            .copied()
                            .filter(|&v| v != Value::EMPTY)
                            .collect();
                        for v in items {
                            f(vm, v)?;
                        }
                        return Ok(());
                    }
                    ObjKind::Map
                        if vm.heap.get_own_prop(oid, sym_atom).is_none()
                            && vm.heap.get_own_prop(vm.heap.map_proto, sym_atom)
                                == Some(iter_method) =>
                    {
                        let pairs: Vec<(Value, Value)> = vm.heap.maps[obj.extra as usize]
                            .entries
                            .iter()
                            .copied()
                            .filter(|&(k, _)| k != Value::EMPTY)
                            .collect();
                        for (k, v) in pairs {
                            let pair = Value::from_obj_id(vm.heap.alloc_array(vec![k, v]));
                            f(vm, pair)?;
                        }
                        return Ok(());
                    }
                    _ => {}
                }
            }
        }
    }
    let iter = vm.call_value(iter_method, iterable, &[])?;
    let Some(iter_oid) = iter.as_obj_id() else {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Result of the Symbol.iterator method is not an object",
        ));
    };
    let next_fn = get_prop_atom_checked(vm, iter_oid, atoms::NEXT)?;
    if !is_callable(vm, next_fn) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Iterator next is not a function",
        ));
    }
    let mut steps = 0usize;
    loop {
        steps += 1;
        if steps > 10_000_000 {
            return Err(throw_error_kind(vm, "RangeError", "Iterator exceeded maximum steps"));
        }
        let step = vm.call_value(next_fn, iter, &[])?;
        let Some(step_oid) = step.as_obj_id() else {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                "Iterator result is not an object",
            ));
        };
        let done = get_prop_atom_checked(vm, step_oid, atoms::DONE)?;
        if vm.is_truthy(done) {
            break;
        }
        let val = get_prop_atom_checked(vm, step_oid, atoms::VALUE)?;
        if let Err(e) = f(vm, val) {
            let _ = iterator_close_es(vm, iter, true);
            return Err(e);
        }
    }
    Ok(())
}

/// ECMA-262 `GetIterator` + drain all elements using `[Symbol.iterator]`.
fn collect_iterable_es(vm: &mut Vm, iterable: Value) -> Result<Vec<Value>, Value> {
    let mut out = Vec::new();
    for_each_iterable_es(vm, iterable, |_vm, v| {
        out.push(v);
        Ok(())
    })?;
    Ok(out)
}

/// If `cb` is a closure with no captured upvalues and JIT is enabled, return its `chunk_idx`.
#[inline]
fn resolve_jit_chunk(vm: &Vm, cb: Value) -> Option<usize> {
    if !vm.jit_enabled {
        return None;
    }
    let oid = cb.as_obj_id()?;
    let obj = vm.heap.objects[oid as usize];
    if obj.kind == ObjKind::Closure {
        let cl = &vm.heap.closures[obj.extra as usize];
        if cl.upvalues.is_empty() {
            return Some(cl.chunk_idx as usize);
        }
    }
    None
}

/// Invoke an already-compiled Cranelift `JitFn` directly, assuming `vm.sync_jit_ptrs()`
/// was called before entering the loop (and JIT helpers re-sync on allocation).
///
/// Maintains `vm.jit_depth` around the native call on BOTH `Ok` and `Err` paths so the
/// arena GC never runs while native Cranelift CPU registers hold live `Value`s.
#[inline(always)]
fn call_jit_direct(
    vm: &mut Vm,
    jit_fn: JitFn,
    this_bits: u64,
    args: &[Value],
) -> Result<Value, Value> {
    vm.jit_depth += 1;
    let ret_bits = jit_fn(
        vm as *mut Vm,
        this_bits,
        args.as_ptr() as *const u64,
        args.len() as u32,
    );
    vm.jit_depth -= 1;
    if ret_bits == JIT_EXCEPTION_BITS {
        let err = Value::from_bits(vm.pending_exception_bits);
        vm.pending_exception_bits = 0;
        return Err(err);
    }
    Ok(Value::from_bits(ret_bits))
}

#[inline]
fn val_as_cow_str<'a>(vm: &'a Vm, v: Value) -> Cow<'a, str> {
    if let Some(sid) = v.as_str_id() {
        Cow::Borrowed(vm.heap.str_ref(sid))
    } else {
        Cow::Owned(vm.val_to_rust_string(v))
    }
}

/// Stack-backed small substring to avoid intermediate heap allocation when `len <= 32`
/// (which `Heap::alloc_str` interns directly without allocating on hit).
enum SmallSub {
    Empty,
    Stack(MaybeUninit<[u8; 32]>, usize),
    Owned(String),
}

impl SmallSub {
    #[inline]
    fn from_str(s: &str) -> Self {
        let len = s.len();
        if len == 0 {
            Self::Empty
        } else if len <= 32 {
            let mut buf = MaybeUninit::<[u8; 32]>::uninit();
            unsafe {
                std::ptr::copy_nonoverlapping(s.as_bytes().as_ptr(), buf.as_mut_ptr() as *mut u8, len);
            }
            Self::Stack(buf, len)
        } else {
            Self::Owned(s.to_owned())
        }
    }

    #[inline]
    fn alloc(self, vm: &mut Vm) -> Value {
        match self {
            Self::Empty => Value::from_str_id(0),
            Self::Stack(buf, len) => {
                // SAFETY: `buf[..len]` was copied verbatim from a valid UTF-8 `&str`.
                let s = unsafe {
                    std::str::from_utf8_unchecked(std::slice::from_raw_parts(
                        buf.as_ptr() as *const u8,
                        len,
                    ))
                };
                Value::from_str_id(vm.heap.alloc_str(s))
            }
            Self::Owned(s) => Value::from_str_id(vm.heap.alloc_string(s)),
        }
    }
}

fn fn_proto_noop(_vm: &mut Vm, _this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(Value::UNDEFINED)
}

fn species_this_getter(_vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(this)
}

thread_local! {
    static ARRAY_SPECIES_CACHE: std::cell::Cell<(usize, u64, u64, u32)> =
        const { std::cell::Cell::new((0, u64::MAX, 0, u32::MAX)) };
    static PROMISE_ENV_CACHE: std::cell::Cell<(usize, u64, u64, u32)> =
        const { std::cell::Cell::new((0, u64::MAX, 0, u32::MAX)) };
    static ARR_ITER_CACHE: std::cell::Cell<(usize, u64, u32)> =
        const { std::cell::Cell::new((0, u64::MAX, u32::MAX)) };
    static DUMMY_PID_CACHE: std::cell::Cell<(usize, u32, u32)> =
        const { std::cell::Cell::new((0, u32::MAX, u32::MAX)) };
}

#[inline]
fn reset_builtin_tls_caches() {
    ARRAY_SPECIES_CACHE.with(|c| c.set((0, u64::MAX, 0, u32::MAX)));
    PROMISE_ENV_CACHE.with(|c| c.set((0, u64::MAX, 0, u32::MAX)));
    ARR_ITER_CACHE.with(|c| c.set((0, u64::MAX, u32::MAX)));
    DUMMY_PID_CACHE.with(|c| c.set((0, u32::MAX, u32::MAX)));
}

pub fn install_builtins(vm: &mut Vm) {
    reset_builtin_tls_caches();
    // 0. Allocate ES2025 well-known Symbols deterministically (IDs 0..=12)
    let sym_iterator_id = alloc_well_known_sym(vm, "Symbol.iterator");
    let sym_async_iterator_id = alloc_well_known_sym(vm, "Symbol.asyncIterator");
    let sym_to_string_tag_id = alloc_well_known_sym(vm, "Symbol.toStringTag");
    let sym_species_id = alloc_well_known_sym(vm, "Symbol.species");
    let sym_has_instance_id = alloc_well_known_sym(vm, "Symbol.hasInstance");
    let sym_to_primitive_id = alloc_well_known_sym(vm, "Symbol.toPrimitive");
    let sym_is_concat_spreadable_id = alloc_well_known_sym(vm, "Symbol.isConcatSpreadable");
    let sym_match_id = alloc_well_known_sym(vm, "Symbol.match");
    let sym_match_all_id = alloc_well_known_sym(vm, "Symbol.matchAll");
    let sym_replace_id = alloc_well_known_sym(vm, "Symbol.replace");
    let sym_search_id = alloc_well_known_sym(vm, "Symbol.search");
    let sym_split_id = alloc_well_known_sym(vm, "Symbol.split");
    let sym_unscopables_id = alloc_well_known_sym(vm, "Symbol.unscopables");
    let sym_dispose_id = alloc_well_known_sym(vm, "Symbol.dispose");
    let sym_async_dispose_id = alloc_well_known_sym(vm, "Symbol.asyncDispose");
    debug_assert_eq!(sym_iterator_id, SYM_ITERATOR);
    debug_assert_eq!(sym_async_iterator_id, SYM_ASYNC_ITERATOR);
    debug_assert_eq!(sym_to_string_tag_id, SYM_TO_STRING_TAG);
    debug_assert_eq!(sym_species_id, SYM_SPECIES);
    debug_assert_eq!(sym_has_instance_id, SYM_HAS_INSTANCE);
    debug_assert_eq!(sym_to_primitive_id, SYM_TO_PRIMITIVE);
    debug_assert_eq!(sym_is_concat_spreadable_id, SYM_IS_CONCAT_SPREADABLE);
    debug_assert_eq!(sym_match_id, SYM_MATCH);
    debug_assert_eq!(sym_match_all_id, SYM_MATCH_ALL);
    debug_assert_eq!(sym_replace_id, SYM_REPLACE);
    debug_assert_eq!(sym_search_id, SYM_SEARCH);
    debug_assert_eq!(sym_split_id, SYM_SPLIT);
    debug_assert_eq!(sym_unscopables_id, SYM_UNSCOPABLES);
    debug_assert_eq!(sym_dispose_id, SYM_DISPOSE);
    debug_assert_eq!(sym_async_dispose_id, SYM_ASYNC_DISPOSE);

    let k_sym_iterator = sym_key_atom(vm, SYM_ITERATOR);
    let k_sym_to_string_tag = sym_key_atom(vm, SYM_TO_STRING_TAG);
    let k_sym_species = sym_key_atom(vm, SYM_SPECIES);
    let k_sym_has_instance = sym_key_atom(vm, SYM_HAS_INSTANCE);
    let k_sym_to_primitive = sym_key_atom(vm, SYM_TO_PRIMITIVE);
    let k_sym_match = sym_key_atom(vm, SYM_MATCH);
    let k_sym_match_all = sym_key_atom(vm, SYM_MATCH_ALL);
    let k_sym_replace = sym_key_atom(vm, SYM_REPLACE);
    let k_sym_search = sym_key_atom(vm, SYM_SEARCH);
    let k_sym_split = sym_key_atom(vm, SYM_SPLIT);

    // 1. Create prototype chain roots
    let null_root = vm.heap.shapes.root_for_proto(INVALID_OBJ);
    let obj_proto = vm.heap.alloc_obj(null_root, ObjKind::Plain, NO_EXTRA);
    vm.heap.object_proto = obj_proto;
    vm.heap.plain_root_shape = vm.heap.shapes.root_for_proto(obj_proto);

    // Function.prototype is a callable NativeFn whose prototype is Object.prototype!
    let fn_proto_nid = vm.heap.native_fns.len() as u32;
    vm.heap.native_fns.push(NativeFnData {
        name: atoms::EMPTY,
        func: fn_proto_noop,
    });
    let fn_proto = vm.heap.alloc_obj(vm.heap.plain_root_shape, ObjKind::NativeFn, fn_proto_nid);
    vm.heap.function_proto = fn_proto;
    vm.heap.fn_root_shape = vm.heap.shapes.root_for_proto(fn_proto);
    def_fn_meta(vm, fn_proto, "", 0);

    let arr_proto = vm.heap.alloc_plain_obj();
    vm.heap.array_proto = arr_proto;
    vm.heap.array_root_shape = vm.heap.shapes.root_for_proto(arr_proto);

    let str_proto = vm.heap.alloc_plain_obj();
    vm.heap.string_proto = str_proto;
    set_boxed_primitive(vm, str_proto, Value::from_str_id(0));
    vm.heap.set_own_prop(str_proto, atoms::LENGTH, Value::from_int(0));
    set_prop_attrs(vm, str_proto, atoms::LENGTH, false, false, false);

    let num_proto = vm.heap.alloc_plain_obj();
    vm.heap.number_proto = num_proto;
    set_boxed_primitive(vm, num_proto, Value::from_int(0));

    let bool_proto = vm.heap.alloc_plain_obj();
    vm.heap.boolean_proto = bool_proto;
    vm.heap.mark_as_proto(bool_proto);
    set_boxed_primitive(vm, bool_proto, Value::FALSE);

    let sym_proto = vm.heap.alloc_plain_obj();
    vm.heap.symbol_proto = sym_proto;
    vm.heap.mark_as_proto(sym_proto);

    let map_proto = vm.heap.alloc_plain_obj();
    vm.heap.map_proto = map_proto;
    vm.heap.map_root_shape = vm.heap.shapes.root_for_proto(map_proto);

    let set_proto = vm.heap.alloc_plain_obj();
    vm.heap.set_proto = set_proto;
    vm.heap.set_root_shape = vm.heap.shapes.root_for_proto(set_proto);

    let date_proto = vm.heap.alloc_plain_obj();
    vm.heap.date_proto = date_proto;
    vm.heap.date_root_shape = vm.heap.shapes.root_for_proto(date_proto);

    let regexp_proto = vm.heap.alloc_plain_obj();
    vm.heap.regexp_proto = regexp_proto;
    vm.heap.regexp_root_shape = vm.heap.shapes.root_for_proto(regexp_proto);

    let err_proto = vm.heap.alloc_plain_obj();
    vm.heap.error_proto = err_proto;
    vm.heap.error_root_shape = vm.heap.shapes.root_for_proto(err_proto);

    let prom_proto = vm.heap.alloc_plain_obj();
    vm.heap.promise_proto = prom_proto;
    vm.heap.promise_root_shape = vm.heap.shapes.root_for_proto(prom_proto);

    // %IteratorPrototype% + specialized iterator prototypes
    let iter_proto = vm.heap.alloc_plain_obj();
    vm.heap.iterator_proto = iter_proto;
    vm.heap.mark_as_proto(iter_proto);
    vm.heap.iterator_root_shape = vm.heap.shapes.root_for_proto(iter_proto);
    def_fn_len(vm, iter_proto, atoms::NEXT, 0, iterator_next);
    let iter_self_name = vm.interner.intern("[Symbol.iterator]");
    let iter_self_fn = alloc_builtin_fn(vm, iter_self_name, 0, iterator_self);
    vm.heap.set_own_prop(iter_proto, k_sym_iterator, Value::from_obj_id(iter_self_fn));
    set_prop_attrs(vm, iter_proto, k_sym_iterator, true, false, true);

    let make_sub_iter_proto = |vm: &mut Vm, tag: &str, key_global: &str| -> u32 {
        let p = vm.heap.alloc_obj(vm.heap.iterator_root_shape, ObjKind::Plain, NO_EXTRA);
        vm.heap.mark_as_proto(p);
        def_fn_len(vm, p, atoms::NEXT, 0, iterator_next);
        let tag_val = Value::from_str_id(vm.heap.alloc_str(tag));
        vm.heap.set_own_prop(p, k_sym_to_string_tag, tag_val);
        set_prop_attrs(vm, p, k_sym_to_string_tag, false, false, true);
        let k = vm.interner.intern(key_global);
        vm.set_global(k, Value::from_obj_id(p));
        p
    };
    let _arr_iter_proto = make_sub_iter_proto(vm, "Array Iterator", "\x01arr_iter_proto");
    let _map_iter_proto = make_sub_iter_proto(vm, "Map Iterator", "\x01map_iter_proto");
    let _set_iter_proto = make_sub_iter_proto(vm, "Set Iterator", "\x01set_iter_proto");
    let _str_iter_proto = make_sub_iter_proto(vm, "String Iterator", "\x01str_iter_proto");
    let _regexp_str_iter_proto =
        make_sub_iter_proto(vm, "RegExp String Iterator", "\x01regexp_str_iter_proto");

    let global_obj = vm.heap.alloc_plain_obj();
    vm.global_obj = global_obj;

    // 2. Object.prototype & Object constructor
    def_fn_len(vm, obj_proto, atoms::HAS_OWN_PROPERTY, 1, obj_has_own_property);
    def_fn_len(vm, obj_proto, atoms::TO_STRING, 0, obj_to_string);
    def_fn_named_len(vm, obj_proto, "toLocaleString", 0, obj_to_locale_string);
    def_fn_len(vm, obj_proto, atoms::VALUE_OF, 0, obj_value_of);
    def_fn_named_len(vm, obj_proto, "isPrototypeOf", 1, obj_is_prototype_of);
    def_fn_named_len(vm, obj_proto, "propertyIsEnumerable", 1, obj_property_is_enumerable);
    def_accessor(vm, obj_proto, "__proto__", Some(obj_proto_getter), Some(obj_proto_setter));
    def_fn_named_len(vm, obj_proto, "__defineGetter__", 2, obj_define_getter);
    def_fn_named_len(vm, obj_proto, "__defineSetter__", 2, obj_define_setter);
    def_fn_named_len(vm, obj_proto, "__lookupGetter__", 1, obj_lookup_getter);
    def_fn_named_len(vm, obj_proto, "__lookupSetter__", 1, obj_lookup_setter);

    let object_ctor = alloc_builtin_fn(vm, atoms::OBJECT, 1, object_ctor_fn);
    vm.heap.set_own_prop(object_ctor, atoms::PROTOTYPE, Value::from_obj_id(obj_proto));
    set_prop_attrs(vm, object_ctor, atoms::PROTOTYPE, false, false, false);
    vm.heap.set_own_prop(obj_proto, atoms::CONSTRUCTOR, Value::from_obj_id(object_ctor));
    set_prop_attrs(vm, obj_proto, atoms::CONSTRUCTOR, true, false, true);
    def_fn_len(vm, object_ctor, atoms::KEYS, 1, object_keys);
    def_fn_len(vm, object_ctor, atoms::VALUES, 1, object_values);
    def_fn_len(vm, object_ctor, atoms::ENTRIES, 1, object_entries);
    def_fn_len(vm, object_ctor, atoms::FROM_ENTRIES, 1, object_from_entries);
    def_fn_len(vm, object_ctor, atoms::ASSIGN, 2, object_assign);
    def_fn_len(vm, object_ctor, atoms::CREATE, 2, object_create);
    def_fn_len(vm, object_ctor, atoms::HAS_OWN, 2, object_has_own);
    def_fn_len(vm, object_ctor, atoms::IS, 2, object_is);
    def_fn_len(vm, object_ctor, atoms::FREEZE, 1, object_freeze);
    def_fn_named_len(vm, object_ctor, "seal", 1, object_seal);
    def_fn_named_len(vm, object_ctor, "preventExtensions", 1, object_prevent_extensions);
    def_fn_named_len(vm, object_ctor, "isExtensible", 1, object_is_extensible);
    def_fn_named_len(vm, object_ctor, "isSealed", 1, object_is_sealed);
    def_fn_named_len(vm, object_ctor, "isFrozen", 1, object_is_frozen);
    def_fn_len(vm, object_ctor, atoms::GET_PROTOTYPE_OF, 1, object_get_proto);
    def_fn_len(vm, object_ctor, atoms::SET_PROTOTYPE_OF, 2, object_set_proto);
    def_fn_len(vm, object_ctor, atoms::DEFINE_PROPERTY, 3, object_define_property);
    def_fn_named_len(vm, object_ctor, "defineProperties", 2, object_define_properties);
    def_fn_named_len(vm, object_ctor, "getOwnPropertyDescriptor", 2, object_get_own_property_descriptor);
    def_fn_named_len(vm, object_ctor, "getOwnPropertyDescriptors", 1, object_get_own_property_descriptors);
    def_fn_named_len(vm, object_ctor, "getOwnPropertyNames", 1, object_get_own_property_names);
    def_fn_named_len(vm, object_ctor, "getOwnPropertySymbols", 1, object_get_own_property_symbols);
    def_fn_named_len(vm, object_ctor, "groupBy", 2, object_group_by);
    vm.set_global(atoms::OBJECT, Value::from_obj_id(object_ctor));
    vm.heap.set_own_prop(global_obj, atoms::OBJECT, Value::from_obj_id(object_ctor));
    set_prop_attrs(vm, global_obj, atoms::OBJECT, true, false, true);

    // 3. Function.prototype & Function constructor
    def_fn_len(vm, fn_proto, atoms::CALL, 1, fn_call);
    def_fn_len(vm, fn_proto, atoms::APPLY, 2, fn_apply);
    def_fn_len(vm, fn_proto, atoms::BIND, 1, fn_bind);
    def_fn_len(vm, fn_proto, atoms::TO_STRING, 0, fn_to_string);
    let has_inst_name = vm.interner.intern("[Symbol.hasInstance]");
    let has_inst_fn = alloc_builtin_fn(vm, has_inst_name, 1, fn_has_instance);
    vm.heap.set_own_prop(fn_proto, k_sym_has_instance, Value::from_obj_id(has_inst_fn));
    set_prop_attrs(vm, fn_proto, k_sym_has_instance, false, false, false);
    def_accessor(vm, fn_proto, "name", Some(fn_name_getter), None);
    def_accessor(vm, fn_proto, "length", Some(fn_length_getter), None);
    let thrower_fn = Value::from_obj_id(alloc_builtin_fn(vm, atoms::EMPTY, 0, fn_throw_type_error));
    for restricted in ["caller", "arguments"] {
        let a = vm.interner.intern(restricted);
        vm.heap.accessors.insert(
            (fn_proto, a),
            crate::heap::Accessor {
                getter: Some(thrower_fn),
                setter: Some(thrower_fn),
            },
        );
        set_prop_attrs(vm, fn_proto, a, false, false, true);
    }
    let fn_ctor = alloc_builtin_fn(vm, atoms::FUNCTION, 1, fn_ctor_fn);
    vm.heap.set_own_prop(fn_ctor, atoms::PROTOTYPE, Value::from_obj_id(fn_proto));
    set_prop_attrs(vm, fn_ctor, atoms::PROTOTYPE, false, false, false);
    vm.heap.set_own_prop(fn_proto, atoms::CONSTRUCTOR, Value::from_obj_id(fn_ctor));
    set_prop_attrs(vm, fn_proto, atoms::CONSTRUCTOR, true, false, true);
    vm.set_global(atoms::FUNCTION, Value::from_obj_id(fn_ctor));
    vm.heap.set_own_prop(global_obj, atoms::FUNCTION, Value::from_obj_id(fn_ctor));
    set_prop_attrs(vm, global_obj, atoms::FUNCTION, true, false, true);

    // 4. Array.prototype & Array constructor
    def_fn_len(vm, arr_proto, atoms::PUSH, 1, arr_push);
    def_fn_len(vm, arr_proto, atoms::POP, 0, arr_pop);
    def_fn_len(vm, arr_proto, atoms::SHIFT, 0, arr_shift);
    def_fn_len(vm, arr_proto, atoms::UNSHIFT, 1, arr_unshift);
    def_fn_len(vm, arr_proto, atoms::MAP_FN, 1, arr_map);
    def_fn_len(vm, arr_proto, atoms::FILTER, 1, arr_filter);
    def_fn_len(vm, arr_proto, atoms::REDUCE, 1, arr_reduce);
    def_fn_named_len(vm, arr_proto, "reduceRight", 1, arr_reduce_right);
    def_fn_len(vm, arr_proto, atoms::FOR_EACH, 1, arr_for_each);
    def_fn_len(vm, arr_proto, atoms::FIND, 1, arr_find);
    def_fn_len(vm, arr_proto, atoms::FIND_INDEX, 1, arr_find_index);
    def_fn_len(vm, arr_proto, atoms::SOME, 1, arr_some);
    def_fn_len(vm, arr_proto, atoms::EVERY, 1, arr_every);
    def_fn_len(vm, arr_proto, atoms::INCLUDES, 1, arr_includes);
    def_fn_len(vm, arr_proto, atoms::INDEX_OF, 1, arr_index_of);
    def_fn_len(vm, arr_proto, atoms::LAST_INDEX_OF, 1, arr_last_index_of);
    def_fn_len(vm, arr_proto, atoms::SLICE, 2, arr_slice);
    def_fn_len(vm, arr_proto, atoms::SPLICE, 2, arr_splice);
    def_fn_len(vm, arr_proto, atoms::CONCAT, 1, arr_concat);
    def_fn_len(vm, arr_proto, atoms::JOIN, 1, arr_join);
    def_fn_len(vm, arr_proto, atoms::REVERSE, 0, arr_reverse);
    def_fn_len(vm, arr_proto, atoms::SORT, 1, arr_sort);
    def_fn_len(vm, arr_proto, atoms::FLAT, 0, arr_flat);
    def_fn_len(vm, arr_proto, atoms::FLAT_MAP, 1, arr_flat_map);
    def_fn_len(vm, arr_proto, atoms::FILL, 1, arr_fill);
    def_fn_named_len(vm, arr_proto, "copyWithin", 2, arr_copy_within);
    def_fn_len(vm, arr_proto, atoms::AT, 1, arr_at);
    def_fn_len(vm, arr_proto, atoms::TO_STRING, 0, arr_to_string);
    def_fn_named_len(vm, arr_proto, "toLocaleString", 0, arr_to_locale_string);
    def_fn_named_len(vm, arr_proto, "findLast", 1, arr_find_last);
    def_fn_named_len(vm, arr_proto, "findLastIndex", 1, arr_find_last_index);
    def_fn_named_len(vm, arr_proto, "toSorted", 1, arr_to_sorted);
    def_fn_named_len(vm, arr_proto, "toReversed", 0, arr_to_reversed);
    def_fn_named_len(vm, arr_proto, "toSpliced", 2, arr_to_spliced);
    def_fn_named_len(vm, arr_proto, "with", 2, arr_with);
    def_fn_len(vm, arr_proto, atoms::KEYS, 0, arr_keys);
    let arr_values_fn = def_fn_len(vm, arr_proto, atoms::VALUES, 0, arr_values);
    def_fn_len(vm, arr_proto, atoms::ENTRIES, 0, arr_entries);
    // ECMA-262: `Array.prototype[Symbol.iterator] === Array.prototype.values`
    vm.heap.set_own_prop(arr_proto, k_sym_iterator, Value::from_obj_id(arr_values_fn));
    set_prop_attrs(vm, arr_proto, k_sym_iterator, true, false, true);

    let array_ctor = alloc_builtin_fn(vm, atoms::ARRAY, 1, array_ctor_fn);
    vm.heap.set_own_prop(array_ctor, atoms::PROTOTYPE, Value::from_obj_id(arr_proto));
    set_prop_attrs(vm, array_ctor, atoms::PROTOTYPE, false, false, false);
    vm.heap.set_own_prop(arr_proto, atoms::CONSTRUCTOR, Value::from_obj_id(array_ctor));
    set_prop_attrs(vm, arr_proto, atoms::CONSTRUCTOR, true, false, true);
    def_fn_len(vm, array_ctor, atoms::IS_ARRAY, 1, array_is_array);
    def_fn_len(vm, array_ctor, atoms::FROM, 1, array_from);
    def_fn_named_len(vm, array_ctor, "fromAsync", 1, array_from_async);
    def_fn_named_len(vm, array_ctor, "of", 0, array_of);
    def_accessor_atom(vm, array_ctor, k_sym_species, "[Symbol.species]", Some(species_this_getter), None);
    vm.heap.mark_as_proto(array_ctor);
    vm.set_global(atoms::ARRAY, Value::from_obj_id(array_ctor));
    vm.heap.set_own_prop(global_obj, atoms::ARRAY, Value::from_obj_id(array_ctor));
    set_prop_attrs(vm, global_obj, atoms::ARRAY, true, false, true);

    // 5. String.prototype & String constructor
    def_fn_len(vm, str_proto, atoms::REPEAT, 1, str_repeat);
    def_fn_len(vm, str_proto, atoms::PAD_START, 1, str_pad_start);
    def_fn_len(vm, str_proto, atoms::PAD_END, 1, str_pad_end);
    def_fn_len(vm, str_proto, atoms::SLICE, 2, str_slice);
    def_fn_len(vm, str_proto, atoms::SUBSTRING, 2, str_substring);
    def_fn_named_len(vm, str_proto, "substr", 2, str_substr);
    def_fn_len(vm, str_proto, atoms::SPLIT, 2, str_split);
    def_fn_len(vm, str_proto, atoms::INDEX_OF, 1, str_index_of);
    def_fn_len(vm, str_proto, atoms::LAST_INDEX_OF, 1, str_last_index_of);
    def_fn_len(vm, str_proto, atoms::INCLUDES, 1, str_includes);
    def_fn_len(vm, str_proto, atoms::STARTS_WITH, 1, str_starts_with);
    def_fn_len(vm, str_proto, atoms::ENDS_WITH, 1, str_ends_with);
    def_fn_len(vm, str_proto, atoms::TRIM, 0, str_trim);
    def_fn_len(vm, str_proto, atoms::TRIM_START, 0, str_trim_start);
    def_fn_len(vm, str_proto, atoms::TRIM_END, 0, str_trim_end);
    def_fn_named_len(vm, str_proto, "trimLeft", 0, str_trim_start);
    def_fn_named_len(vm, str_proto, "trimRight", 0, str_trim_end);
    def_fn_len(vm, str_proto, atoms::TO_LOWER_CASE, 0, str_to_lower);
    def_fn_len(vm, str_proto, atoms::TO_UPPER_CASE, 0, str_to_upper);
    def_fn_named_len(vm, str_proto, "toLocaleLowerCase", 0, str_to_lower);
    def_fn_named_len(vm, str_proto, "toLocaleUpperCase", 0, str_to_upper);
    def_fn_len(vm, str_proto, atoms::CHAR_AT, 1, str_char_at);
    def_fn_len(vm, str_proto, atoms::CHAR_CODE_AT, 1, str_char_code_at);
    def_fn_len(vm, str_proto, atoms::REPLACE, 2, str_replace);
    def_fn_len(vm, str_proto, atoms::REPLACE_ALL, 2, str_replace_all);
    def_fn_len(vm, str_proto, atoms::MATCH, 1, str_match);
    def_fn_named_len(vm, str_proto, "matchAll", 1, str_match_all);
    def_fn_len(vm, str_proto, atoms::SEARCH, 1, str_search);
    def_fn_len(vm, str_proto, atoms::CONCAT, 1, str_concat);
    def_fn_len(vm, str_proto, atoms::AT, 1, str_at);
    def_fn_len(vm, str_proto, atoms::TO_STRING, 0, str_to_string);
    def_fn_len(vm, str_proto, atoms::VALUE_OF, 0, str_value_of);
    def_fn_named_len(vm, str_proto, "codePointAt", 1, str_code_point_at);
    def_fn_named_len(vm, str_proto, "localeCompare", 1, str_locale_compare);
    def_fn_named_len(vm, str_proto, "normalize", 0, str_normalize);
    def_fn_named_len(vm, str_proto, "isWellFormed", 0, str_is_well_formed);
    def_fn_named_len(vm, str_proto, "toWellFormed", 0, str_to_well_formed);
    let str_iter_fn = alloc_builtin_fn(vm, iter_self_name, 0, str_iterator);
    vm.heap.set_own_prop(str_proto, k_sym_iterator, Value::from_obj_id(str_iter_fn));
    set_prop_attrs(vm, str_proto, k_sym_iterator, true, false, true);

    let string_ctor = alloc_builtin_fn(vm, atoms::STRING, 1, string_ctor_fn);
    vm.heap.set_own_prop(string_ctor, atoms::PROTOTYPE, Value::from_obj_id(str_proto));
    set_prop_attrs(vm, string_ctor, atoms::PROTOTYPE, false, false, false);
    vm.heap.set_own_prop(str_proto, atoms::CONSTRUCTOR, Value::from_obj_id(string_ctor));
    set_prop_attrs(vm, str_proto, atoms::CONSTRUCTOR, true, false, true);
    def_fn_len(vm, string_ctor, atoms::FROM_CHAR_CODE, 1, string_from_char_code);
    def_fn_named_len(vm, string_ctor, "fromCodePoint", 1, string_from_code_point);
    def_fn_named_len(vm, string_ctor, "raw", 1, string_raw);
    vm.set_global(atoms::STRING, Value::from_obj_id(string_ctor));
    vm.heap.set_own_prop(global_obj, atoms::STRING, Value::from_obj_id(string_ctor));
    set_prop_attrs(vm, global_obj, atoms::STRING, true, false, true);

    // 6. Number.prototype & Number constructor
    def_fn_len(vm, num_proto, atoms::TO_STRING, 0, num_to_string);
    def_fn_len(vm, num_proto, atoms::TO_FIXED, 1, num_to_fixed);
    def_fn_named_len(vm, num_proto, "toExponential", 1, num_to_exponential);
    def_fn_named_len(vm, num_proto, "toPrecision", 1, num_to_precision);
    def_fn_len(vm, num_proto, atoms::VALUE_OF, 0, num_value_of);

    let number_ctor = alloc_builtin_fn(vm, atoms::NUMBER, 1, number_ctor_fn);
    vm.heap.set_own_prop(number_ctor, atoms::PROTOTYPE, Value::from_obj_id(num_proto));
    set_prop_attrs(vm, number_ctor, atoms::PROTOTYPE, false, false, false);
    vm.heap.set_own_prop(num_proto, atoms::CONSTRUCTOR, Value::from_obj_id(number_ctor));
    set_prop_attrs(vm, num_proto, atoms::CONSTRUCTOR, true, false, true);
    def_fn_len(vm, number_ctor, atoms::IS_INTEGER, 1, number_is_integer);
    def_fn_len(vm, number_ctor, atoms::IS_SAFE_INTEGER, 1, number_is_safe_integer);
    def_fn_len(vm, number_ctor, atoms::IS_FINITE, 1, number_is_finite);
    def_fn_len(vm, number_ctor, atoms::IS_NAN, 1, number_is_nan);
    def_fn_len(vm, number_ctor, atoms::PARSE_INT, 2, global_parse_int);
    def_fn_len(vm, number_ctor, atoms::PARSE_FLOAT, 1, global_parse_float);
    vm.heap.set_own_prop(number_ctor, atoms::MAX_SAFE_INTEGER, Value::from_f64(9007199254740991.0));
    vm.heap.set_own_prop(number_ctor, atoms::MIN_SAFE_INTEGER, Value::from_f64(-9007199254740991.0));
    vm.heap.set_own_prop(number_ctor, atoms::EPSILON, Value::from_f64(f64::EPSILON));
    vm.heap.set_own_prop(number_ctor, atoms::NAN, Value::NAN);
    set_prop_attrs(vm, number_ctor, atoms::MAX_SAFE_INTEGER, false, false, false);
    set_prop_attrs(vm, number_ctor, atoms::MIN_SAFE_INTEGER, false, false, false);
    set_prop_attrs(vm, number_ctor, atoms::EPSILON, false, false, false);
    set_prop_attrs(vm, number_ctor, atoms::NAN, false, false, false);
    def_const_named(vm, number_ctor, "MAX_VALUE", Value::from_f64(f64::MAX));
    def_const_named(vm, number_ctor, "MIN_VALUE", Value::from_f64(f64::from_bits(1)));
    def_const_named(vm, number_ctor, "POSITIVE_INFINITY", Value::from_f64(f64::INFINITY));
    def_const_named(vm, number_ctor, "NEGATIVE_INFINITY", Value::from_f64(f64::NEG_INFINITY));
    vm.set_global(atoms::NUMBER, Value::from_obj_id(number_ctor));
    vm.heap.set_own_prop(global_obj, atoms::NUMBER, Value::from_obj_id(number_ctor));
    set_prop_attrs(vm, global_obj, atoms::NUMBER, true, false, true);

    // 7. Boolean.prototype & Boolean constructor
    def_fn_len(vm, bool_proto, atoms::TO_STRING, 0, bool_to_string);
    def_fn_len(vm, bool_proto, atoms::VALUE_OF, 0, bool_value_of);
    let bool_ctor = alloc_builtin_fn(vm, atoms::BOOLEAN, 1, boolean_ctor_fn);
    vm.heap.set_own_prop(bool_ctor, atoms::PROTOTYPE, Value::from_obj_id(bool_proto));
    set_prop_attrs(vm, bool_ctor, atoms::PROTOTYPE, false, false, false);
    vm.heap.set_own_prop(bool_proto, atoms::CONSTRUCTOR, Value::from_obj_id(bool_ctor));
    set_prop_attrs(vm, bool_proto, atoms::CONSTRUCTOR, true, false, true);
    vm.set_global(atoms::BOOLEAN, Value::from_obj_id(bool_ctor));
    vm.heap.set_own_prop(global_obj, atoms::BOOLEAN, Value::from_obj_id(bool_ctor));
    set_prop_attrs(vm, global_obj, atoms::BOOLEAN, true, false, true);

    // 8. Math object
    let math_obj = vm.heap.alloc_plain_obj();
    def_fn_len(vm, math_obj, atoms::FLOOR, 1, math_floor);
    def_fn_len(vm, math_obj, atoms::CEIL, 1, math_ceil);
    def_fn_len(vm, math_obj, atoms::ROUND, 1, math_round);
    def_fn_len(vm, math_obj, atoms::ABS, 1, math_abs);
    def_fn_len(vm, math_obj, atoms::MIN, 2, math_min);
    def_fn_len(vm, math_obj, atoms::MAX, 2, math_max);
    def_fn_len(vm, math_obj, atoms::SQRT, 1, math_sqrt);
    def_fn_len(vm, math_obj, atoms::POW, 2, math_pow);
    def_fn_len(vm, math_obj, atoms::RANDOM, 0, math_random);
    def_fn_len(vm, math_obj, atoms::LOG, 1, math_log);
    def_fn_len(vm, math_obj, atoms::MATH_LOG, 1, math_log2);
    def_fn_len(vm, math_obj, atoms::LOG10, 1, math_log10);
    def_fn_named_len(vm, math_obj, "log1p", 1, math_log1p);
    def_fn_len(vm, math_obj, atoms::TRUNC, 1, math_trunc);
    def_fn_len(vm, math_obj, atoms::SIGN, 1, math_sign);
    def_fn_len(vm, math_obj, atoms::IMUL, 2, math_imul);
    def_fn_len(vm, math_obj, atoms::CLZ32, 1, math_clz32);
    def_fn_len(vm, math_obj, atoms::SIN, 1, math_sin);
    def_fn_len(vm, math_obj, atoms::COS, 1, math_cos);
    def_fn_named_len(vm, math_obj, "exp", 1, math_exp);
    def_fn_named_len(vm, math_obj, "expm1", 1, math_expm1);
    def_fn_named_len(vm, math_obj, "cbrt", 1, math_cbrt);
    def_fn_named_len(vm, math_obj, "hypot", 2, math_hypot);
    def_fn_named_len(vm, math_obj, "tan", 1, math_tan);
    def_fn_named_len(vm, math_obj, "asin", 1, math_asin);
    def_fn_named_len(vm, math_obj, "acos", 1, math_acos);
    def_fn_named_len(vm, math_obj, "atan", 1, math_atan);
    def_fn_named_len(vm, math_obj, "atan2", 2, math_atan2);
    def_fn_named_len(vm, math_obj, "asinh", 1, math_asinh);
    def_fn_named_len(vm, math_obj, "acosh", 1, math_acosh);
    def_fn_named_len(vm, math_obj, "atanh", 1, math_atanh);
    def_fn_named_len(vm, math_obj, "fround", 1, math_fround);
    def_fn_named_len(vm, math_obj, "f16round", 1, math_f16round);
    def_fn_named_len(vm, math_obj, "sinh", 1, math_sinh);
    def_fn_named_len(vm, math_obj, "cosh", 1, math_cosh);
    def_fn_named_len(vm, math_obj, "tanh", 1, math_tanh);
    def_fn_named_len(vm, math_obj, "sumPrecise", 1, math_sum_precise);
    vm.heap.set_own_prop(math_obj, atoms::PI, Value::from_f64(std::f64::consts::PI));
    vm.heap.set_own_prop(math_obj, atoms::E, Value::from_f64(std::f64::consts::E));
    set_prop_attrs(vm, math_obj, atoms::PI, false, false, false);
    set_prop_attrs(vm, math_obj, atoms::E, false, false, false);
    def_const_named(vm, math_obj, "LN2", Value::from_f64(std::f64::consts::LN_2));
    def_const_named(vm, math_obj, "LN10", Value::from_f64(std::f64::consts::LN_10));
    def_const_named(vm, math_obj, "LOG2E", Value::from_f64(std::f64::consts::LOG2_E));
    def_const_named(vm, math_obj, "LOG10E", Value::from_f64(std::f64::consts::LOG10_E));
    def_const_named(vm, math_obj, "SQRT2", Value::from_f64(std::f64::consts::SQRT_2));
    def_const_named(vm, math_obj, "SQRT1_2", Value::from_f64(std::f64::consts::FRAC_1_SQRT_2));
    let math_tag = Value::from_str_id(vm.heap.alloc_str("Math"));
    vm.heap.set_own_prop(math_obj, k_sym_to_string_tag, math_tag);
    set_prop_attrs(vm, math_obj, k_sym_to_string_tag, false, false, true);
    vm.set_global(atoms::MATH, Value::from_obj_id(math_obj));
    vm.heap.set_own_prop(global_obj, atoms::MATH, Value::from_obj_id(math_obj));
    set_prop_attrs(vm, global_obj, atoms::MATH, true, false, true);

    // 9. JSON object
    let json_obj = vm.heap.alloc_plain_obj();
    def_fn_len(vm, json_obj, atoms::PARSE, 2, json_parse_fn);
    def_fn_len(vm, json_obj, atoms::STRINGIFY, 3, json_stringify_fn);
    def_fn_named_len(vm, json_obj, "rawJSON", 1, json_raw_json);
    def_fn_named_len(vm, json_obj, "isRawJSON", 1, json_is_raw_json);
    let json_tag = Value::from_str_id(vm.heap.alloc_str("JSON"));
    vm.heap.set_own_prop(json_obj, k_sym_to_string_tag, json_tag);
    set_prop_attrs(vm, json_obj, k_sym_to_string_tag, false, false, true);
    vm.set_global(atoms::JSON, Value::from_obj_id(json_obj));
    vm.heap.set_own_prop(global_obj, atoms::JSON, Value::from_obj_id(json_obj));
    set_prop_attrs(vm, global_obj, atoms::JSON, true, false, true);

    // 10. Map & Set
    def_accessor(vm, map_proto, "size", Some(map_size_getter), None);
    def_fn_len(vm, map_proto, atoms::GET, 1, map_get);
    def_fn_len(vm, map_proto, atoms::SET_FN, 2, map_set);
    def_fn_len(vm, map_proto, atoms::HAS, 1, map_has);
    def_fn_len(vm, map_proto, atoms::DELETE, 1, map_delete);
    def_fn_len(vm, map_proto, atoms::CLEAR, 0, map_clear);
    def_fn_len(vm, map_proto, atoms::FOR_EACH, 1, map_for_each);
    def_fn_len(vm, map_proto, atoms::KEYS, 0, map_keys);
    def_fn_len(vm, map_proto, atoms::VALUES, 0, map_values);
    def_fn_named_len(vm, map_proto, "getOrInsert", 2, map_get_or_insert);
    def_fn_named_len(vm, map_proto, "getOrInsertComputed", 2, map_get_or_insert_computed);
    let map_entries_fn = def_fn_len(vm, map_proto, atoms::ENTRIES, 0, map_entries);
    vm.heap.set_own_prop(map_proto, k_sym_iterator, Value::from_obj_id(map_entries_fn));
    set_prop_attrs(vm, map_proto, k_sym_iterator, true, false, true);
    let map_tag = Value::from_str_id(vm.heap.alloc_str("Map"));
    vm.heap.set_own_prop(map_proto, k_sym_to_string_tag, map_tag);
    set_prop_attrs(vm, map_proto, k_sym_to_string_tag, false, false, true);
    let map_ctor = alloc_builtin_fn(vm, atoms::MAP, 0, map_ctor_fn);
    vm.heap.set_own_prop(map_ctor, atoms::PROTOTYPE, Value::from_obj_id(map_proto));
    set_prop_attrs(vm, map_ctor, atoms::PROTOTYPE, false, false, false);
    vm.heap.set_own_prop(map_proto, atoms::CONSTRUCTOR, Value::from_obj_id(map_ctor));
    set_prop_attrs(vm, map_proto, atoms::CONSTRUCTOR, true, false, true);
    def_fn_named_len(vm, map_ctor, "groupBy", 2, map_group_by);
    def_accessor_atom(vm, map_ctor, k_sym_species, "[Symbol.species]", Some(species_this_getter), None);
    vm.set_global(atoms::MAP, Value::from_obj_id(map_ctor));
    vm.heap.set_own_prop(global_obj, atoms::MAP, Value::from_obj_id(map_ctor));
    set_prop_attrs(vm, global_obj, atoms::MAP, true, false, true);

    def_accessor(vm, set_proto, "size", Some(set_size_getter), None);
    def_fn_len(vm, set_proto, atoms::ADD, 1, set_add);
    def_fn_len(vm, set_proto, atoms::HAS, 1, set_has);
    def_fn_len(vm, set_proto, atoms::DELETE, 1, set_delete);
    def_fn_len(vm, set_proto, atoms::CLEAR, 0, set_clear);
    def_fn_len(vm, set_proto, atoms::FOR_EACH, 1, set_for_each);
    def_fn_named_len(vm, set_proto, "union", 1, set_union);
    def_fn_named_len(vm, set_proto, "intersection", 1, set_intersection);
    def_fn_named_len(vm, set_proto, "difference", 1, set_difference);
    def_fn_named_len(vm, set_proto, "symmetricDifference", 1, set_symmetric_difference);
    def_fn_named_len(vm, set_proto, "isSubsetOf", 1, set_is_subset_of);
    def_fn_named_len(vm, set_proto, "isSupersetOf", 1, set_is_superset_of);
    def_fn_named_len(vm, set_proto, "isDisjointFrom", 1, set_is_disjoint_from);
    let set_values_fn = def_fn_len(vm, set_proto, atoms::VALUES, 0, set_values);
    // ECMA-262: `Set.prototype.keys === Set.prototype.values === Set.prototype[Symbol.iterator]`
    vm.heap.set_own_prop(set_proto, atoms::KEYS, Value::from_obj_id(set_values_fn));
    set_prop_attrs(vm, set_proto, atoms::KEYS, true, false, true);
    vm.heap.set_own_prop(set_proto, k_sym_iterator, Value::from_obj_id(set_values_fn));
    set_prop_attrs(vm, set_proto, k_sym_iterator, true, false, true);
    def_fn_len(vm, set_proto, atoms::ENTRIES, 0, set_entries);
    let set_tag = Value::from_str_id(vm.heap.alloc_str("Set"));
    vm.heap.set_own_prop(set_proto, k_sym_to_string_tag, set_tag);
    set_prop_attrs(vm, set_proto, k_sym_to_string_tag, false, false, true);
    let set_ctor = alloc_builtin_fn(vm, atoms::SET, 0, set_ctor_fn);
    vm.heap.set_own_prop(set_ctor, atoms::PROTOTYPE, Value::from_obj_id(set_proto));
    set_prop_attrs(vm, set_ctor, atoms::PROTOTYPE, false, false, false);
    vm.heap.set_own_prop(set_proto, atoms::CONSTRUCTOR, Value::from_obj_id(set_ctor));
    set_prop_attrs(vm, set_proto, atoms::CONSTRUCTOR, true, false, true);
    def_accessor_atom(vm, set_ctor, k_sym_species, "[Symbol.species]", Some(species_this_getter), None);
    vm.set_global(atoms::SET, Value::from_obj_id(set_ctor));
    vm.heap.set_own_prop(global_obj, atoms::SET, Value::from_obj_id(set_ctor));
    set_prop_attrs(vm, global_obj, atoms::SET, true, false, true);

    // 11. Date (full ES2025 Date & Date.prototype.*)
    def_fn_len(vm, date_proto, atoms::GET_TIME, 0, date_get_time);
    def_fn_len(vm, date_proto, atoms::VALUE_OF, 0, date_value_of);
    def_fn_named_len(vm, date_proto, "getTimezoneOffset", 0, date_get_timezone_offset);
    def_fn_named_len(vm, date_proto, "getFullYear", 0, date_get_utc_full_year);
    def_fn_named_len(vm, date_proto, "getUTCFullYear", 0, date_get_utc_full_year);
    def_fn_named_len(vm, date_proto, "getYear", 0, date_get_year);
    def_fn_named_len(vm, date_proto, "getMonth", 0, date_get_utc_month);
    def_fn_named_len(vm, date_proto, "getUTCMonth", 0, date_get_utc_month);
    def_fn_named_len(vm, date_proto, "getDate", 0, date_get_utc_date);
    def_fn_named_len(vm, date_proto, "getUTCDate", 0, date_get_utc_date);
    def_fn_named_len(vm, date_proto, "getDay", 0, date_get_utc_day);
    def_fn_named_len(vm, date_proto, "getUTCDay", 0, date_get_utc_day);
    def_fn_named_len(vm, date_proto, "getHours", 0, date_get_utc_hours);
    def_fn_named_len(vm, date_proto, "getUTCHours", 0, date_get_utc_hours);
    def_fn_named_len(vm, date_proto, "getMinutes", 0, date_get_utc_minutes);
    def_fn_named_len(vm, date_proto, "getUTCMinutes", 0, date_get_utc_minutes);
    def_fn_named_len(vm, date_proto, "getSeconds", 0, date_get_utc_seconds);
    def_fn_named_len(vm, date_proto, "getUTCSeconds", 0, date_get_utc_seconds);
    def_fn_named_len(vm, date_proto, "getMilliseconds", 0, date_get_utc_milliseconds);
    def_fn_named_len(vm, date_proto, "getUTCMilliseconds", 0, date_get_utc_milliseconds);

    def_fn_named_len(vm, date_proto, "setTime", 1, date_set_time);
    def_fn_named_len(vm, date_proto, "setMilliseconds", 1, date_set_utc_milliseconds);
    def_fn_named_len(vm, date_proto, "setUTCMilliseconds", 1, date_set_utc_milliseconds);
    def_fn_named_len(vm, date_proto, "setSeconds", 2, date_set_utc_seconds);
    def_fn_named_len(vm, date_proto, "setUTCSeconds", 2, date_set_utc_seconds);
    def_fn_named_len(vm, date_proto, "setMinutes", 3, date_set_utc_minutes);
    def_fn_named_len(vm, date_proto, "setUTCMinutes", 3, date_set_utc_minutes);
    def_fn_named_len(vm, date_proto, "setHours", 4, date_set_utc_hours);
    def_fn_named_len(vm, date_proto, "setUTCHours", 4, date_set_utc_hours);
    def_fn_named_len(vm, date_proto, "setDate", 1, date_set_utc_date);
    def_fn_named_len(vm, date_proto, "setUTCDate", 1, date_set_utc_date);
    def_fn_named_len(vm, date_proto, "setMonth", 2, date_set_utc_month);
    def_fn_named_len(vm, date_proto, "setUTCMonth", 2, date_set_utc_month);
    def_fn_named_len(vm, date_proto, "setFullYear", 3, date_set_utc_full_year);
    def_fn_named_len(vm, date_proto, "setUTCFullYear", 3, date_set_utc_full_year);
    def_fn_named_len(vm, date_proto, "setYear", 1, date_set_year);

    def_fn_len(vm, date_proto, atoms::TO_ISO_STRING, 0, date_to_iso_string);
    def_fn_named_len(vm, date_proto, "toJSON", 1, date_to_json);
    let date_to_utc_fn = def_fn_named_len(vm, date_proto, "toUTCString", 0, date_to_utc_string);
    // ECMA-262 Annex B §B.2.3.3: `Date.prototype.toGMTString === Date.prototype.toUTCString`
    let a_to_gmt = vm.interner.intern("toGMTString");
    vm.heap.set_own_prop(date_proto, a_to_gmt, Value::from_obj_id(date_to_utc_fn));
    set_prop_attrs(vm, date_proto, a_to_gmt, true, false, true);
    def_fn_named_len(vm, date_proto, "toDateString", 0, date_to_date_string);
    def_fn_named_len(vm, date_proto, "toTimeString", 0, date_to_time_string);
    def_fn_len(vm, date_proto, atoms::TO_STRING, 0, date_to_string);
    def_fn_named_len(vm, date_proto, "toLocaleString", 0, date_to_string);
    def_fn_named_len(vm, date_proto, "toLocaleDateString", 0, date_to_date_string);
    def_fn_named_len(vm, date_proto, "toLocaleTimeString", 0, date_to_time_string);
    let date_to_prim_name = vm.interner.intern("[Symbol.toPrimitive]");
    let date_to_prim_fn = alloc_builtin_fn(vm, date_to_prim_name, 1, date_sym_to_primitive);
    vm.heap.set_own_prop(date_proto, k_sym_to_primitive, Value::from_obj_id(date_to_prim_fn));
    set_prop_attrs(vm, date_proto, k_sym_to_primitive, false, false, true);

    let date_ctor = alloc_builtin_fn(vm, atoms::DATE, 7, date_ctor_fn);
    vm.heap.set_own_prop(date_ctor, atoms::PROTOTYPE, Value::from_obj_id(date_proto));
    set_prop_attrs(vm, date_ctor, atoms::PROTOTYPE, false, false, false);
    vm.heap.set_own_prop(date_proto, atoms::CONSTRUCTOR, Value::from_obj_id(date_ctor));
    set_prop_attrs(vm, date_proto, atoms::CONSTRUCTOR, true, false, true);
    def_fn_len(vm, date_ctor, atoms::NOW, 0, date_now);
    def_fn_len(vm, date_ctor, atoms::PARSE, 1, date_parse_fn);
    def_fn_named_len(vm, date_ctor, "UTC", 7, date_utc_fn);
    vm.set_global(atoms::DATE, Value::from_obj_id(date_ctor));
    vm.heap.set_own_prop(global_obj, atoms::DATE, Value::from_obj_id(date_ctor));
    set_prop_attrs(vm, global_obj, atoms::DATE, true, false, true);

    // 12. Promise
    def_fn_len(vm, prom_proto, atoms::THEN, 2, promise_then);
    def_fn_len(vm, prom_proto, atoms::CATCH, 1, promise_catch);
    def_fn_len(vm, prom_proto, atoms::FINALLY, 1, promise_finally);
    let prom_tag = Value::from_str_id(vm.heap.alloc_str("Promise"));
    vm.heap.set_own_prop(prom_proto, k_sym_to_string_tag, prom_tag);
    set_prop_attrs(vm, prom_proto, k_sym_to_string_tag, false, false, true);
    let prom_ctor = alloc_builtin_fn(vm, atoms::PROMISE, 1, promise_ctor_fn);
    vm.heap.set_own_prop(prom_ctor, atoms::PROTOTYPE, Value::from_obj_id(prom_proto));
    set_prop_attrs(vm, prom_ctor, atoms::PROTOTYPE, false, false, false);
    vm.heap.set_own_prop(prom_proto, atoms::CONSTRUCTOR, Value::from_obj_id(prom_ctor));
    set_prop_attrs(vm, prom_proto, atoms::CONSTRUCTOR, true, false, true);
    def_fn_len(vm, prom_ctor, atoms::RESOLVE, 1, promise_resolve);
    def_fn_len(vm, prom_ctor, atoms::REJECT, 1, promise_reject);
    def_fn_len(vm, prom_ctor, atoms::ALL, 1, promise_all);
    def_fn_len(vm, prom_ctor, atoms::RACE, 1, promise_race);
    def_fn_len(vm, prom_ctor, atoms::ALL_SETTLED, 1, promise_all_settled);
    def_fn_named_len(vm, prom_ctor, "any", 1, promise_any);
    def_fn_named_len(vm, prom_ctor, "withResolvers", 0, promise_with_resolvers);
    def_fn_named_len(vm, prom_ctor, "try", 1, promise_try);
    def_fn_named_len(vm, prom_ctor, "allKeyed", 1, promise_all_keyed);
    def_fn_named_len(vm, prom_ctor, "allSettledKeyed", 1, promise_all_settled_keyed);
    def_accessor_atom(vm, prom_ctor, k_sym_species, "[Symbol.species]", Some(species_this_getter), None);
    vm.heap.mark_as_proto(prom_ctor);
    vm.set_global(atoms::PROMISE, Value::from_obj_id(prom_ctor));
    vm.heap.set_own_prop(global_obj, atoms::PROMISE, Value::from_obj_id(prom_ctor));
    set_prop_attrs(vm, global_obj, atoms::PROMISE, true, false, true);

    // 13. Error.prototype & all 6 Error subclasses (wired to Heap Phase-2 fields!)
    let err_name_val = Value::from_str_id(vm.heap.alloc_str("Error"));
    let empty_str_val = Value::from_str_id(0);
    vm.heap.set_own_prop(err_proto, atoms::NAME, err_name_val);
    vm.heap.set_own_prop(err_proto, atoms::MESSAGE, empty_str_val);
    set_prop_attrs(vm, err_proto, atoms::NAME, true, false, true);
    set_prop_attrs(vm, err_proto, atoms::MESSAGE, true, false, true);
    def_fn_len(vm, err_proto, atoms::TO_STRING, 0, error_to_string);
    def_accessor(vm, err_proto, "stack", Some(error_stack_getter), Some(error_stack_setter));

    let error_ctor_obj = alloc_builtin_fn(vm, atoms::ERROR, 1, error_ctor);
    vm.heap.set_own_prop(error_ctor_obj, atoms::PROTOTYPE, Value::from_obj_id(err_proto));
    set_prop_attrs(vm, error_ctor_obj, atoms::PROTOTYPE, false, false, false);
    vm.heap.set_own_prop(err_proto, atoms::CONSTRUCTOR, Value::from_obj_id(error_ctor_obj));
    set_prop_attrs(vm, err_proto, atoms::CONSTRUCTOR, true, false, true);
    def_fn_named_len(vm, error_ctor_obj, "isError", 1, error_is_error);
    vm.set_global(atoms::ERROR, Value::from_obj_id(error_ctor_obj));
    vm.heap.set_own_prop(global_obj, atoms::ERROR, Value::from_obj_id(error_ctor_obj));
    set_prop_attrs(vm, global_obj, atoms::ERROR, true, false, true);

    let sub_err_shape = vm.heap.shapes.root_for_proto(err_proto);
    for (name_str, fn_ptr) in [
        ("TypeError", type_error_ctor as NativeFnPtr),
        ("RangeError", range_error_ctor),
        ("ReferenceError", reference_error_ctor),
        ("SyntaxError", syntax_error_ctor),
        ("URIError", uri_error_ctor),
        ("EvalError", eval_error_ctor),
    ] {
        let atom = vm.interner.intern(name_str);
        let sub_proto = vm.heap.alloc_obj(sub_err_shape, ObjKind::Plain, NO_EXTRA);
        vm.heap.mark_as_proto(sub_proto);
        let sub_root = vm.heap.shapes.root_for_proto(sub_proto);
        match name_str {
            "TypeError" => {
                vm.heap.type_error_proto = sub_proto;
                vm.heap.type_error_root_shape = sub_root;
            }
            "RangeError" => {
                vm.heap.range_error_proto = sub_proto;
                vm.heap.range_error_root_shape = sub_root;
            }
            "ReferenceError" => {
                vm.heap.reference_error_proto = sub_proto;
                vm.heap.reference_error_root_shape = sub_root;
            }
            "SyntaxError" => {
                vm.heap.syntax_error_proto = sub_proto;
                vm.heap.syntax_error_root_shape = sub_root;
            }
            "URIError" => {
                vm.heap.uri_error_proto = sub_proto;
                vm.heap.uri_error_root_shape = sub_root;
            }
            "EvalError" => {
                vm.heap.eval_error_proto = sub_proto;
                vm.heap.eval_error_root_shape = sub_root;
            }
            _ => {}
        }
        let nval = Value::from_str_id(vm.heap.alloc_str(name_str));
        vm.heap.set_own_prop(sub_proto, atoms::NAME, nval);
        vm.heap.set_own_prop(sub_proto, atoms::MESSAGE, empty_str_val);
        set_prop_attrs(vm, sub_proto, atoms::NAME, true, false, true);
        set_prop_attrs(vm, sub_proto, atoms::MESSAGE, true, false, true);
        let ctor = alloc_builtin_fn(vm, atom, 1, fn_ptr);
        vm.heap.set_proto(ctor, error_ctor_obj);
        vm.heap.set_own_prop(ctor, atoms::PROTOTYPE, Value::from_obj_id(sub_proto));
        set_prop_attrs(vm, ctor, atoms::PROTOTYPE, false, false, false);
        vm.heap.set_own_prop(sub_proto, atoms::CONSTRUCTOR, Value::from_obj_id(ctor));
        set_prop_attrs(vm, sub_proto, atoms::CONSTRUCTOR, true, false, true);
        vm.set_global(atom, Value::from_obj_id(ctor));
        vm.heap.set_own_prop(global_obj, atom, Value::from_obj_id(ctor));
        set_prop_attrs(vm, global_obj, atom, true, false, true);
    }
    // AggregateError (ES2021 §20.5.7)
    {
        let agg_atom = vm.interner.intern("AggregateError");
        let agg_proto = vm.heap.alloc_obj(sub_err_shape, ObjKind::Plain, NO_EXTRA);
        vm.heap.mark_as_proto(agg_proto);
        let agg_name_val = Value::from_str_id(vm.heap.alloc_str("AggregateError"));
        vm.heap.set_own_prop(agg_proto, atoms::NAME, agg_name_val);
        vm.heap.set_own_prop(agg_proto, atoms::MESSAGE, empty_str_val);
        set_prop_attrs(vm, agg_proto, atoms::NAME, true, false, true);
        set_prop_attrs(vm, agg_proto, atoms::MESSAGE, true, false, true);
        let agg_ctor = alloc_builtin_fn(vm, agg_atom, 2, aggregate_error_ctor);
        vm.heap.set_proto(agg_ctor, error_ctor_obj);
        vm.heap.set_own_prop(agg_ctor, atoms::PROTOTYPE, Value::from_obj_id(agg_proto));
        set_prop_attrs(vm, agg_ctor, atoms::PROTOTYPE, false, false, false);
        vm.heap.set_own_prop(agg_proto, atoms::CONSTRUCTOR, Value::from_obj_id(agg_ctor));
        set_prop_attrs(vm, agg_proto, atoms::CONSTRUCTOR, true, false, true);
        let agg_proto_key = vm.interner.intern("\x01agg_err_proto");
        vm.set_global(agg_proto_key, Value::from_obj_id(agg_proto));
        vm.set_global(agg_atom, Value::from_obj_id(agg_ctor));
        vm.heap.set_own_prop(global_obj, agg_atom, Value::from_obj_id(agg_ctor));
        set_prop_attrs(vm, global_obj, agg_atom, true, false, true);
    }

    // 14. RegExp.prototype & RegExp constructor
    def_fn_len(vm, regexp_proto, atoms::TEST, 1, regexp_test);
    def_fn_len(vm, regexp_proto, atoms::EXEC, 1, regexp_exec);
    def_fn_len(vm, regexp_proto, atoms::TO_STRING, 0, regexp_to_string);
    for (sym_k, disp, arity, fptr) in [
        (k_sym_match, "[Symbol.match]", 1, regexp_sym_match as NativeFnPtr),
        (k_sym_match_all, "[Symbol.matchAll]", 1, regexp_sym_match_all),
        (k_sym_replace, "[Symbol.replace]", 2, regexp_sym_replace),
        (k_sym_search, "[Symbol.search]", 1, regexp_sym_search),
        (k_sym_split, "[Symbol.split]", 2, regexp_sym_split),
    ] {
        let nm = vm.interner.intern(disp);
        let fid = alloc_builtin_fn(vm, nm, arity, fptr);
        vm.heap.set_own_prop(regexp_proto, sym_k, Value::from_obj_id(fid));
        set_prop_attrs(vm, regexp_proto, sym_k, true, false, true);
    }
    def_accessor(vm, regexp_proto, "source", Some(regexp_source_getter), None);
    def_accessor(vm, regexp_proto, "flags", Some(regexp_flags_getter), None);
    def_accessor(vm, regexp_proto, "global", Some(regexp_global_getter), None);
    def_accessor(vm, regexp_proto, "ignoreCase", Some(regexp_ignore_case_getter), None);
    def_accessor(vm, regexp_proto, "multiline", Some(regexp_multiline_getter), None);
    def_accessor(vm, regexp_proto, "dotAll", Some(regexp_dot_all_getter), None);
    def_accessor(vm, regexp_proto, "unicode", Some(regexp_unicode_getter), None);
    def_accessor(vm, regexp_proto, "unicodeSets", Some(regexp_unicode_sets_getter), None);
    def_accessor(vm, regexp_proto, "sticky", Some(regexp_sticky_getter), None);
    def_accessor(vm, regexp_proto, "hasIndices", Some(regexp_has_indices_getter), None);
    def_accessor(
        vm,
        regexp_proto,
        "lastIndex",
        Some(regexp_last_index_getter),
        Some(regexp_last_index_setter),
    );
    let regexp_ctor = alloc_builtin_fn(vm, atoms::REGEXP, 2, regexp_ctor_fn);
    vm.heap.set_own_prop(regexp_ctor, atoms::PROTOTYPE, Value::from_obj_id(regexp_proto));
    set_prop_attrs(vm, regexp_ctor, atoms::PROTOTYPE, false, false, false);
    vm.heap.set_own_prop(regexp_proto, atoms::CONSTRUCTOR, Value::from_obj_id(regexp_ctor));
    set_prop_attrs(vm, regexp_proto, atoms::CONSTRUCTOR, true, false, true);
    def_accessor_atom(vm, regexp_ctor, k_sym_species, "[Symbol.species]", Some(species_this_getter), None);
    vm.set_global(atoms::REGEXP, Value::from_obj_id(regexp_ctor));
    vm.heap.set_own_prop(global_obj, atoms::REGEXP, Value::from_obj_id(regexp_ctor));
    set_prop_attrs(vm, global_obj, atoms::REGEXP, true, false, true);

    // 15. Symbol.prototype & Symbol constructor (with well-known Symbols & global registry)
    def_fn_len(vm, sym_proto, atoms::TO_STRING, 0, symbol_to_string);
    def_fn_len(vm, sym_proto, atoms::VALUE_OF, 0, symbol_value_of);
    def_accessor(vm, sym_proto, "description", Some(symbol_description_getter), None);
    let sym_to_prim_name = vm.interner.intern("[Symbol.toPrimitive]");
    let sym_to_prim_fn = alloc_builtin_fn(vm, sym_to_prim_name, 1, symbol_value_of);
    vm.heap.set_own_prop(sym_proto, k_sym_to_primitive, Value::from_obj_id(sym_to_prim_fn));
    set_prop_attrs(vm, sym_proto, k_sym_to_primitive, false, false, true);
    let sym_tag = Value::from_str_id(vm.heap.alloc_str("Symbol"));
    vm.heap.set_own_prop(sym_proto, k_sym_to_string_tag, sym_tag);
    set_prop_attrs(vm, sym_proto, k_sym_to_string_tag, false, false, true);

    let sym_ctor = alloc_builtin_fn(vm, atoms::SYMBOL, 0, symbol_ctor_fn);
    vm.heap.set_own_prop(sym_ctor, atoms::PROTOTYPE, Value::from_obj_id(sym_proto));
    set_prop_attrs(vm, sym_ctor, atoms::PROTOTYPE, false, false, false);
    vm.heap.set_own_prop(sym_proto, atoms::CONSTRUCTOR, Value::from_obj_id(sym_ctor));
    set_prop_attrs(vm, sym_proto, atoms::CONSTRUCTOR, true, false, true);
    def_fn_named_len(vm, sym_ctor, "for", 1, symbol_for);
    def_fn_named_len(vm, sym_ctor, "keyFor", 1, symbol_key_for);
    for (prop_name, sym_id) in [
        ("iterator", SYM_ITERATOR),
        ("asyncIterator", SYM_ASYNC_ITERATOR),
        ("toStringTag", SYM_TO_STRING_TAG),
        ("species", SYM_SPECIES),
        ("hasInstance", SYM_HAS_INSTANCE),
        ("toPrimitive", SYM_TO_PRIMITIVE),
        ("isConcatSpreadable", SYM_IS_CONCAT_SPREADABLE),
        ("match", SYM_MATCH),
        ("matchAll", SYM_MATCH_ALL),
        ("replace", SYM_REPLACE),
        ("search", SYM_SEARCH),
        ("split", SYM_SPLIT),
        ("unscopables", SYM_UNSCOPABLES),
        ("dispose", SYM_DISPOSE),
        ("asyncDispose", SYM_ASYNC_DISPOSE),
    ] {
        def_const_named(vm, sym_ctor, prop_name, Value::from_sym_id(sym_id));
    }
    // Per-VM Symbol global registry stored in hidden global Map slots (never leaks into for..in)
    let _ = get_or_init_internal_map(vm, STORE_SYM_REG);
    let _ = get_or_init_internal_map(vm, STORE_SYM_REV);
    vm.set_global(atoms::SYMBOL, Value::from_obj_id(sym_ctor));
    vm.heap.set_own_prop(global_obj, atoms::SYMBOL, Value::from_obj_id(sym_ctor));
    set_prop_attrs(vm, global_obj, atoms::SYMBOL, true, false, true);

    // 16. console & performance
    let console_obj = vm.heap.alloc_plain_obj();
    def_fn(vm, console_obj, atoms::LOG, console_log);
    def_fn(vm, console_obj, atoms::WARN, console_err);
    def_fn(vm, console_obj, atoms::ERROR_FN, console_err);
    def_fn_named_len(vm, console_obj, "info", 0, console_log);
    def_fn_named_len(vm, console_obj, "debug", 0, console_log);
    vm.set_global(atoms::CONSOLE, Value::from_obj_id(console_obj));
    vm.heap.set_own_prop(global_obj, atoms::CONSOLE, Value::from_obj_id(console_obj));
    set_prop_attrs(vm, global_obj, atoms::CONSOLE, true, false, true);

    let perf_obj = vm.heap.alloc_plain_obj();
    def_fn(vm, perf_obj, atoms::NOW, performance_now);
    vm.set_global(atoms::PERFORMANCE, Value::from_obj_id(perf_obj));
    vm.heap.set_own_prop(global_obj, atoms::PERFORMANCE, Value::from_obj_id(perf_obj));
    set_prop_attrs(vm, global_obj, atoms::PERFORMANCE, true, false, true);

    // 17. Global values & helper functions
    vm.set_global(atoms::UNDEFINED, Value::UNDEFINED);
    vm.set_global(atoms::NAN, Value::NAN);
    vm.set_global(atoms::INFINITY, Value::from_f64(f64::INFINITY));
    vm.set_global(atoms::GLOBAL_THIS, Value::from_obj_id(global_obj));
    vm.heap.set_own_prop(global_obj, atoms::UNDEFINED, Value::UNDEFINED);
    vm.heap.set_own_prop(global_obj, atoms::NAN, Value::NAN);
    vm.heap.set_own_prop(global_obj, atoms::INFINITY, Value::from_f64(f64::INFINITY));
    vm.heap.set_own_prop(global_obj, atoms::GLOBAL_THIS, Value::from_obj_id(global_obj));
    set_prop_attrs(vm, global_obj, atoms::UNDEFINED, false, false, false);
    set_prop_attrs(vm, global_obj, atoms::NAN, false, false, false);
    set_prop_attrs(vm, global_obj, atoms::INFINITY, false, false, false);
    set_prop_attrs(vm, global_obj, atoms::GLOBAL_THIS, true, false, true);

    let parse_int_fn = alloc_builtin_fn(vm, atoms::PARSE_INT, 2, global_parse_int);
    vm.set_global(atoms::PARSE_INT, Value::from_obj_id(parse_int_fn));
    vm.heap.set_own_prop(global_obj, atoms::PARSE_INT, Value::from_obj_id(parse_int_fn));
    set_prop_attrs(vm, global_obj, atoms::PARSE_INT, true, false, true);
    let parse_float_fn = alloc_builtin_fn(vm, atoms::PARSE_FLOAT, 1, global_parse_float);
    vm.set_global(atoms::PARSE_FLOAT, Value::from_obj_id(parse_float_fn));
    vm.heap.set_own_prop(global_obj, atoms::PARSE_FLOAT, Value::from_obj_id(parse_float_fn));
    set_prop_attrs(vm, global_obj, atoms::PARSE_FLOAT, true, false, true);
    let is_nan_fn = alloc_builtin_fn(vm, atoms::IS_NAN, 1, global_is_nan);
    vm.set_global(atoms::IS_NAN, Value::from_obj_id(is_nan_fn));
    vm.heap.set_own_prop(global_obj, atoms::IS_NAN, Value::from_obj_id(is_nan_fn));
    set_prop_attrs(vm, global_obj, atoms::IS_NAN, true, false, true);
    let is_fin_fn = alloc_builtin_fn(vm, atoms::IS_FINITE, 1, global_is_finite);
    vm.set_global(atoms::IS_FINITE, Value::from_obj_id(is_fin_fn));
    vm.heap.set_own_prop(global_obj, atoms::IS_FINITE, Value::from_obj_id(is_fin_fn));
    set_prop_attrs(vm, global_obj, atoms::IS_FINITE, true, false, true);

    def_global_fn_named_len(vm, global_obj, "eval", 1, global_eval);
    def_global_fn_named(vm, global_obj, "atob", global_atob);
    def_global_fn_named(vm, global_obj, "btoa", global_btoa);
    def_global_fn_named(vm, global_obj, "encodeURI", global_encode_uri);
    def_global_fn_named(vm, global_obj, "decodeURI", global_decode_uri);
    def_global_fn_named(vm, global_obj, "encodeURIComponent", global_encode_uri_component);
    def_global_fn_named(vm, global_obj, "decodeURIComponent", global_decode_uri_component);
    def_global_fn_named(vm, global_obj, "structuredClone", global_structured_clone);

    // Modular ES2025/2026 builtin suites
    crate::typed_array::install_typed_array_builtins(vm);
    crate::bigint::install_bigint_builtins(vm);
    crate::proxy_reflect::install_proxy_reflect_weak_builtins(vm);
}

pub(crate) fn make_resolved_promise(vm: &mut Vm, value: Value) -> Value {
    let (oid, _) = vm.heap.alloc_promise_data(crate::heap::PromiseData {
        state: PromiseState::Fulfilled,
        result: value,
        reactions: Vec::new(),
    });
    Value::from_obj_id(oid)
}

pub(crate) fn make_rejected_promise(vm: &mut Vm, reason: Value) -> Value {
    let (oid, _) = vm.heap.alloc_promise_data(crate::heap::PromiseData {
        state: PromiseState::Rejected,
        result: reason,
        reactions: Vec::new(),
    });
    Value::from_obj_id(oid)
}

// ---------- Iterators ----------

fn iterator_self(_vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(this)
}

pub(crate) fn make_iter_result(vm: &mut Vm, value: Value, done: bool) -> Value {
    let o = vm.heap.alloc_plain_obj();
    vm.heap.set_own_prop(o, atoms::VALUE, value);
    vm.heap.set_own_prop(o, atoms::DONE, Value::from_bool(done));
    Value::from_obj_id(o)
}

fn get_sub_iter_proto(vm: &Vm, key_global: &str) -> u32 {
    if let Some(a) = vm.interner.lookup(key_global) {
        if let Some(oid) = vm.get_global(a).and_then(Value::as_obj_id) {
            return oid;
        }
    }
    vm.heap.iterator_proto
}

const ITER_MODE_ARR_KEYS: i32 = 1;
const ITER_MODE_ARR_VALUES: i32 = 2;
const ITER_MODE_ARR_ENTRIES: i32 = 3;
const ITER_MODE_MAP_KEYS: i32 = 4;
const ITER_MODE_MAP_VALUES: i32 = 5;
const ITER_MODE_MAP_ENTRIES: i32 = 6;
const ITER_MODE_SET_VALUES: i32 = 7;
const ITER_MODE_SET_ENTRIES: i32 = 8;
const ITER_MODE_STRING: i32 = 9;

fn alloc_builtin_iterator(
    vm: &mut Vm,
    proto_key: &str,
    target: Value,
    mode: i32,
    snapshot_elems: Option<Vec<Value>>,
) -> Value {
    let proto = get_sub_iter_proto(vm, proto_key);
    let shape = vm.heap.shapes.root_for_proto(proto);
    let oid = if let Some(mut elems) = snapshot_elems {
        let hdr = crate::heap::ArrayHeader {
            ptr: elems.as_mut_ptr(),
            len: elems.len(),
        };
        let arr_id = if let Some(id) = vm.heap.free_arrays.pop() {
            let idx = id as usize;
            vm.heap.arrays[idx] = elems;
            vm.heap.array_headers[idx] = hdr;
            id
        } else {
            let id = vm.heap.arrays.len() as u32;
            vm.heap.arrays.push(elems);
            vm.heap.array_headers.push(hdr);
            id
        };
        vm.heap.alloc_obj(shape, ObjKind::Array, arr_id)
    } else {
        let data = IterData {
            kind: IterKind::Empty,
            index: 0,
        };
        let iid = if let Some(id) = vm.heap.free_iters.pop() {
            vm.heap.iters[id as usize] = data;
            id
        } else {
            let id = vm.heap.iters.len() as u32;
            vm.heap.iters.push(data);
            id
        };
        vm.heap.alloc_obj(shape, ObjKind::Iterator, iid)
    };
    vm.heap.objects[oid as usize].flags |= FLAG_IS_ITERATOR;
    // Store live iterator state `[target, mode, idx, done]` in hidden global Map (zero own-prop leakage!)
    let state_arr = vm.heap.alloc_array(vec![
        target,
        Value::from_int(mode),
        Value::from_int(0),
        Value::FALSE,
    ]);
    internal_map_set_u32(vm, STORE_ITER, oid, Value::from_obj_id(state_arr));
    Value::from_obj_id(oid)
}

fn iterator_next(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(oid) = this.as_obj_id() else {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Iterator.prototype.next called on non-object",
        ));
    };
    // 1. Check our hidden-store builtin iterators (Array/Map/Set/String/RegExpString)
    if (vm.heap.objects[oid as usize].flags & FLAG_IS_ITERATOR) != 0 {
        if let Some(state_oid) = internal_map_get_u32(vm, STORE_ITER, oid).and_then(Value::as_obj_id) {
            let state_aid = vm.heap.objects[state_oid as usize].extra as usize;
            let (target, mode, idx, done) = {
                let s = &vm.heap.arrays[state_aid];
                (
                    s[0],
                    s[1].as_int().unwrap_or(0),
                    s[2].as_number().unwrap_or(0.0) as u64,
                    s[3] == Value::TRUE,
                )
            };
            if done {
                return Ok(make_iter_result(vm, Value::UNDEFINED, true));
            }
            match mode {
                ITER_MODE_ARR_KEYS | ITER_MODE_ARR_VALUES | ITER_MODE_ARR_ENTRIES => {
                    let len = if let Some(toid) = target.as_obj_id() {
                        let tobj = vm.heap.objects[toid as usize];
                        if tobj.kind == ObjKind::Array && (tobj.flags & FLAG_IS_ITERATOR) == 0 {
                            vm.heap.array_len_u32(tobj.extra as usize) as u64
                        } else {
                            read_array_like_len(vm, target)?
                        }
                    } else {
                        read_array_like_len(vm, target)?
                    };
                    if idx >= len {
                        vm.heap.arrays[state_aid][3] = Value::TRUE;
                        return Ok(make_iter_result(vm, Value::UNDEFINED, true));
                    }
                    vm.heap.arrays[state_aid][2] = Value::from_number((idx + 1) as f64);
                    let val = match mode {
                        ITER_MODE_ARR_KEYS => Value::from_number(idx as f64),
                        ITER_MODE_ARR_VALUES => get_array_like_elem(vm, target, idx)?,
                        _ => {
                            let elem = get_array_like_elem(vm, target, idx)?;
                            let pair = vm
                                .heap
                                .alloc_array(vec![Value::from_number(idx as f64), elem]);
                            Value::from_obj_id(pair)
                        }
                    };
                    return Ok(make_iter_result(vm, val, false));
                }
                ITER_MODE_MAP_KEYS | ITER_MODE_MAP_VALUES | ITER_MODE_MAP_ENTRIES => {
                    let mid = get_map_id(vm, target)?;
                    let mut i = idx as usize;
                    let entries = &vm.heap.maps[mid].entries;
                    while i < entries.len() && entries[i].0 == Value::EMPTY {
                        i += 1;
                    }
                    if i >= entries.len() {
                        vm.heap.arrays[state_aid][3] = Value::TRUE;
                        return Ok(make_iter_result(vm, Value::UNDEFINED, true));
                    }
                    let (k, v) = entries[i];
                    vm.heap.arrays[state_aid][2] = Value::from_number((i + 1) as f64);
                    let val = match mode {
                        ITER_MODE_MAP_KEYS => k,
                        ITER_MODE_MAP_VALUES => v,
                        _ => Value::from_obj_id(vm.heap.alloc_array(vec![k, v])),
                    };
                    return Ok(make_iter_result(vm, val, false));
                }
                ITER_MODE_SET_VALUES | ITER_MODE_SET_ENTRIES => {
                    let sid = get_set_id(vm, target)?;
                    let mut i = idx as usize;
                    let items = &vm.heap.sets[sid].items;
                    while i < items.len() && items[i] == Value::EMPTY {
                        i += 1;
                    }
                    if i >= items.len() {
                        vm.heap.arrays[state_aid][3] = Value::TRUE;
                        return Ok(make_iter_result(vm, Value::UNDEFINED, true));
                    }
                    let v = items[i];
                    vm.heap.arrays[state_aid][2] = Value::from_number((i + 1) as f64);
                    let val = if mode == ITER_MODE_SET_VALUES {
                        v
                    } else {
                        Value::from_obj_id(vm.heap.alloc_array(vec![v, v]))
                    };
                    return Ok(make_iter_result(vm, val, false));
                }
                ITER_MODE_STRING => {
                    let byte_idx = idx as usize;
                    let s_id = target
                        .as_str_id()
                        .or_else(|| unbox_primitive(vm, target).and_then(Value::as_str_id));
                    let Some(sid) = s_id else {
                        vm.heap.arrays[state_aid][3] = Value::TRUE;
                        return Ok(make_iter_result(vm, Value::UNDEFINED, true));
                    };
                    let s = vm.heap.str_ref(sid);
                    if byte_idx >= s.len() {
                        vm.heap.arrays[state_aid][3] = Value::TRUE;
                        return Ok(make_iter_result(vm, Value::UNDEFINED, true));
                    }
                    let ch = s[byte_idx..].chars().next().unwrap();
                    let next_byte = byte_idx + ch.len_utf8();
                    let mut buf = [0u8; 4];
                    let ch_str = ch.encode_utf8(&mut buf);
                    let ch_val = Value::from_str_id(vm.heap.alloc_str(ch_str));
                    vm.heap.arrays[state_aid][2] = Value::from_number(next_byte as f64);
                    return Ok(make_iter_result(vm, ch_val, false));
                }
                _ => {}
            }
        }
    }

    // 2. Native `ObjKind::Iterator` created by `vm.heap.alloc_iter(...)`
    let obj = vm.heap.objects[oid as usize];
    if obj.kind == ObjKind::Iterator && obj.extra != NO_EXTRA {
        let iter_id = obj.extra as usize;
        let kind = vm.heap.iters[iter_id].kind.clone();
        let idx = vm.heap.iters[iter_id].index;
        let (val, done) = match kind {
            IterKind::Array(aid) => {
                let arr = &vm.heap.arrays[aid as usize];
                if idx < arr.len() {
                    let v = arr[idx];
                    vm.heap.iters[iter_id].index = idx + 1;
                    (v, false)
                } else {
                    vm.heap.iters[iter_id].kind = IterKind::Empty;
                    (Value::UNDEFINED, true)
                }
            }
            IterKind::String(sid) => {
                let s = vm.heap.str_ref(sid);
                if let Some(ch) = s.chars().nth(idx) {
                    vm.heap.iters[iter_id].index = idx + 1;
                    let mut buf = [0u8; 4];
                    let cs = ch.encode_utf8(&mut buf);
                    (Value::from_str_id(vm.heap.alloc_str(cs)), false)
                } else {
                    vm.heap.iters[iter_id].kind = IterKind::Empty;
                    (Value::UNDEFINED, true)
                }
            }
            IterKind::Set(set_id) => {
                let items = &vm.heap.sets[set_id as usize].items;
                let mut i = idx;
                while i < items.len() && items[i] == Value::EMPTY {
                    i += 1;
                }
                if i < items.len() {
                    let v = items[i];
                    vm.heap.iters[iter_id].index = i + 1;
                    (v, false)
                } else {
                    vm.heap.iters[iter_id].kind = IterKind::Empty;
                    (Value::UNDEFINED, true)
                }
            }
            IterKind::Map(map_id) => {
                let entries = &vm.heap.maps[map_id as usize].entries;
                let mut i = idx;
                while i < entries.len() && entries[i].0 == Value::EMPTY {
                    i += 1;
                }
                if i < entries.len() {
                    let (k, v) = entries[i];
                    vm.heap.iters[iter_id].index = i + 1;
                    let pair = vm.heap.alloc_array(vec![k, v]);
                    (Value::from_obj_id(pair), false)
                } else {
                    vm.heap.iters[iter_id].kind = IterKind::Empty;
                    (Value::UNDEFINED, true)
                }
            }
            IterKind::Empty => (Value::UNDEFINED, true),
        };
        return Ok(make_iter_result(vm, val, done));
    }

    Err(throw_error_kind(
        vm,
        "TypeError",
        "Method Iterator.prototype.next called on incompatible receiver",
    ))
}

// ---------- console & performance ----------

fn console_log(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let mut parts = Vec::with_capacity(args.len());
    for &a in args {
        parts.push(vm.val_to_rust_string(a));
    }
    let line = parts.join(" ");
    vm.record_console_output(kodra_diag::OutputStream::Stdout, line);
    Ok(Value::UNDEFINED)
}

fn console_err(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let mut parts = Vec::with_capacity(args.len());
    for &a in args {
        parts.push(vm.val_to_rust_string(a));
    }
    let line = parts.join(" ");
    vm.record_console_output(kodra_diag::OutputStream::Stderr, line);
    Ok(Value::UNDEFINED)
}

fn performance_now(vm: &mut Vm, _this: Value, _args: &[Value]) -> Result<Value, Value> {
    let ms = vm.start_instant.elapsed().as_secs_f64() * 1000.0;
    Ok(Value::from_f64(ms))
}

// ---------- Object ----------

fn object_ctor_fn(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    if let Some(&v) = args.first() {
        if v.is_obj() {
            return Ok(v);
        }
        if !v.is_nullish() {
            return box_primitive_obj(vm, v);
        }
    }
    Ok(Value::from_obj_id(vm.heap.alloc_plain_obj()))
}

fn has_own_key(vm: &mut Vm, target: Value, key_val: Value) -> Result<bool, Value> {
    let atom = val_to_prop_key_atom(vm, key_val)?;
    let ks = vm.interner.resolve(atom).to_owned();
    if let Some(sid) = target.as_str_id() {
        if ks == "length" {
            return Ok(true);
        }
        if let Some(idx) = parse_canonical_array_index(&ks) {
            let s = vm.heap.str_ref(sid);
            let len = if s.is_ascii() { s.len() } else { s.encode_utf16().count() };
            return Ok((idx as usize) < len);
        }
        return Ok(false);
    }
    let Some(oid) = target.as_obj_id() else {
        return Ok(false);
    };
    let obj = vm.heap.objects[oid as usize];
    if obj.kind == ObjKind::Array && (obj.flags & FLAG_IS_ITERATOR) == 0 {
        if ks == "length" {
            return Ok(true);
        }
        if let Some(idx) = parse_canonical_array_index(&ks) {
            let arr = &vm.heap.arrays[obj.extra as usize];
            if (idx as usize) < arr.len() && arr[idx as usize] != Value::EMPTY {
                return Ok(true);
            }
        }
    } else if obj.kind == ObjKind::RegExp && ks == "lastIndex" {
        return Ok(true);
    } else if matches!(obj.kind, ObjKind::Closure | ObjKind::BoundFn)
        && (atom == atoms::LENGTH || atom == atoms::NAME)
        && get_prop_attrs(vm, oid, atom).is_none()
    {
        return Ok(true);
    }
    Ok(vm.heap.get_own_prop(oid, atom).is_some() || vm.heap.accessors.contains_key(&(oid, atom)))
}

fn obj_has_own_property(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if this.is_nullish() {
        return Err(throw_error_kind(vm, "TypeError", "Cannot convert undefined or null to object"));
    }
    let key = args.first().copied().unwrap_or(Value::UNDEFINED);
    Ok(Value::from_bool(has_own_key(vm, this, key)?))
}

fn obj_value_of(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    if this.is_nullish() {
        return Err(throw_error_kind(vm, "TypeError", "Cannot convert undefined or null to object"));
    }
    if this.is_obj() {
        return Ok(this);
    }
    box_primitive_obj(vm, this)
}

fn obj_is_prototype_of(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let v = args.first().copied().unwrap_or(Value::UNDEFINED);
    let Some(mut cur) = v.as_obj_id() else {
        return Ok(Value::FALSE);
    };
    if this.is_nullish() {
        return Err(throw_error_kind(vm, "TypeError", "Cannot convert undefined or null to object"));
    }
    let Some(target) = this.as_obj_id() else {
        return Ok(Value::FALSE);
    };
    let mut depth = 0;
    while depth < 64 {
        cur = vm.heap.get_proto(cur);
        if cur == INVALID_OBJ {
            break;
        }
        if cur == target {
            return Ok(Value::TRUE);
        }
        depth += 1;
    }
    Ok(Value::FALSE)
}

fn obj_property_is_enumerable(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if this.is_nullish() {
        return Err(throw_error_kind(vm, "TypeError", "Cannot convert undefined or null to object"));
    }
    let key = args.first().copied().unwrap_or(Value::UNDEFINED);
    let atom = val_to_prop_key_atom(vm, key)?;
    let ks = vm.interner.resolve(atom).to_owned();
    if let Some(sid) = this.as_str_id() {
        if let Some(idx) = parse_canonical_array_index(&ks) {
            let s = vm.heap.str_ref(sid);
            let len = if s.is_ascii() { s.len() } else { s.encode_utf16().count() };
            return Ok(Value::from_bool((idx as usize) < len));
        }
        return Ok(Value::FALSE);
    }
    let Some(oid) = this.as_obj_id() else {
        return Ok(Value::FALSE);
    };
    let obj = vm.heap.objects[oid as usize];
    if obj.kind == ObjKind::Array && (obj.flags & FLAG_IS_ITERATOR) == 0 {
        if ks == "length" {
            return Ok(Value::FALSE);
        }
        if let Some(idx) = parse_canonical_array_index(&ks) {
            let arr = &vm.heap.arrays[obj.extra as usize];
            if (idx as usize) < arr.len() && arr[idx as usize] != Value::EMPTY {
                if let Some((_, e, _)) = get_prop_attrs(vm, oid, atom) {
                    return Ok(Value::from_bool(e));
                }
                return Ok(Value::TRUE);
            }
        }
    } else if obj.kind == ObjKind::RegExp && ks == "lastIndex" {
        return Ok(Value::FALSE);
    }
    let exists = vm.heap.get_own_prop(oid, atom).is_some() || vm.heap.accessors.contains_key(&(oid, atom));
    if !exists {
        return Ok(Value::FALSE);
    }
    if let Some((_, e, _)) = get_prop_attrs(vm, oid, atom) {
        return Ok(Value::from_bool(e));
    }
    Ok(Value::from_bool(!is_arguments_non_enum_builtin_key(vm, oid, atom)))
}

fn obj_to_locale_string(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let o = box_primitive_obj(vm, this)?;
    let oid = o.as_obj_id().unwrap();
    let to_str = get_prop_atom_checked(vm, oid, atoms::TO_STRING)?;
    if !is_callable(vm, to_str) {
        return Err(throw_error_kind(vm, "TypeError", "toString is not a function"));
    }
    vm.call_value(to_str, this, &[])
}

fn obj_proto_getter(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    if this.is_nullish() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Cannot convert undefined or null to object",
        ));
    }
    object_get_proto(vm, Value::UNDEFINED, &[this])
}

fn obj_proto_setter(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if this.is_nullish() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Cannot convert undefined or null to object",
        ));
    }
    let proto = args.first().copied().unwrap_or(Value::UNDEFINED);
    if !proto.is_obj() && !proto.is_null() {
        return Ok(Value::UNDEFINED);
    }
    if !this.is_obj() {
        return Ok(Value::UNDEFINED);
    }
    object_set_proto(vm, Value::UNDEFINED, &[this, proto])?;
    Ok(Value::UNDEFINED)
}

fn obj_define_getter(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let o = box_primitive_obj(vm, this)?;
    let oid = o.as_obj_id().unwrap();
    let getter = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    if !is_callable(vm, getter) {
        return Err(throw_error_kind(vm, "TypeError", "Getter must be a function"));
    }
    let key = val_to_prop_key_atom(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    let desc = vm.heap.alloc_plain_obj();
    let a_e = vm.interner.intern("enumerable");
    let a_c = vm.interner.intern("configurable");
    vm.heap.set_own_prop(desc, atoms::GET, getter);
    vm.heap.set_own_prop(desc, a_e, Value::TRUE);
    vm.heap.set_own_prop(desc, a_c, Value::TRUE);
    define_property_inner(vm, oid, key, Value::from_obj_id(desc))?;
    Ok(Value::UNDEFINED)
}

fn obj_define_setter(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let o = box_primitive_obj(vm, this)?;
    let oid = o.as_obj_id().unwrap();
    let setter = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    if !is_callable(vm, setter) {
        return Err(throw_error_kind(vm, "TypeError", "Setter must be a function"));
    }
    let key = val_to_prop_key_atom(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    let desc = vm.heap.alloc_plain_obj();
    let a_e = vm.interner.intern("enumerable");
    let a_c = vm.interner.intern("configurable");
    vm.heap.set_own_prop(desc, atoms::SET_FN, setter);
    vm.heap.set_own_prop(desc, a_e, Value::TRUE);
    vm.heap.set_own_prop(desc, a_c, Value::TRUE);
    define_property_inner(vm, oid, key, Value::from_obj_id(desc))?;
    Ok(Value::UNDEFINED)
}

fn obj_lookup_getter(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let o = box_primitive_obj(vm, this)?;
    let mut cur = o.as_obj_id().unwrap();
    let key = val_to_prop_key_atom(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    let mut depth = 0;
    while cur != INVALID_OBJ && depth < 64 {
        if let Some(acc) = vm.heap.accessors.get(&(cur, key)) {
            return Ok(acc.getter.unwrap_or(Value::UNDEFINED));
        }
        if vm.heap.get_own_prop(cur, key).is_some() {
            return Ok(Value::UNDEFINED);
        }
        cur = vm.heap.get_proto(cur);
        depth += 1;
    }
    Ok(Value::UNDEFINED)
}

fn obj_lookup_setter(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let o = box_primitive_obj(vm, this)?;
    let mut cur = o.as_obj_id().unwrap();
    let key = val_to_prop_key_atom(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    let mut depth = 0;
    while cur != INVALID_OBJ && depth < 64 {
        if let Some(acc) = vm.heap.accessors.get(&(cur, key)) {
            return Ok(acc.setter.unwrap_or(Value::UNDEFINED));
        }
        if vm.heap.get_own_prop(cur, key).is_some() {
            return Ok(Value::UNDEFINED);
        }
        cur = vm.heap.get_proto(cur);
        depth += 1;
    }
    Ok(Value::UNDEFINED)
}

fn obj_to_string(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    if this.is_undefined() {
        return Ok(Value::from_str_id(vm.heap.alloc_str("[object Undefined]")));
    }
    if this.is_null() {
        return Ok(Value::from_str_id(vm.heap.alloc_str("[object Null]")));
    }
    // Check `[Symbol.toStringTag]` on object or primitive's prototype (ECMA-262 §20.1.3.6)
    let tag_val = get_sym_prop_val(vm, this, SYM_TO_STRING_TAG)?;
    if let Some(sid) = tag_val.as_str_id() {
        let tag_s = vm.heap.str_ref(sid).to_owned();
        let out = format!("[object {tag_s}]");
        return Ok(Value::from_str_id(vm.heap.alloc_string(out)));
    }
    let builtin_tag = if this.is_bool() {
        "[object Boolean]"
    } else if this.is_number() {
        "[object Number]"
    } else if this.is_str() {
        "[object String]"
    } else if this.is_sym() {
        "[object Symbol]"
    } else if this.is_bigint() {
        "[object BigInt]"
    } else if let Some(oid) = this.as_obj_id() {
        if let Some(prim) = unbox_primitive(vm, this) {
            if prim.is_bool() {
                "[object Boolean]"
            } else if prim.is_number() {
                "[object Number]"
            } else if prim.is_str() {
                "[object String]"
            } else if prim.is_sym() {
                "[object Symbol]"
            } else {
                "[object Object]"
            }
        } else {
            let obj = vm.heap.objects[oid as usize];
            match obj.kind {
                ObjKind::Plain if (obj.flags & crate::heap::FLAG_ARGUMENTS) != 0 => {
                    "[object Arguments]"
                }
                ObjKind::Array if (obj.flags & FLAG_IS_ITERATOR) == 0 => "[object Array]",
                ObjKind::Closure | ObjKind::NativeFn | ObjKind::BoundFn => "[object Function]",
                ObjKind::Map => "[object Map]",
                ObjKind::Set => "[object Set]",
                ObjKind::Date => "[object Date]",
                ObjKind::RegExp => "[object RegExp]",
                ObjKind::Error => "[object Error]",
                ObjKind::Promise => "[object Promise]",
                ObjKind::ArrayBuffer => {
                    if vm.heap.array_buffers[obj.extra as usize].shared {
                        "[object SharedArrayBuffer]"
                    } else {
                        "[object ArrayBuffer]"
                    }
                }
                ObjKind::TypedArray => match vm.heap.typed_arrays[obj.extra as usize].kind {
                    crate::heap::TypedArrayKind::Int8 => "[object Int8Array]",
                    crate::heap::TypedArrayKind::Uint8 => "[object Uint8Array]",
                    crate::heap::TypedArrayKind::Uint8Clamped => "[object Uint8ClampedArray]",
                    crate::heap::TypedArrayKind::Int16 => "[object Int16Array]",
                    crate::heap::TypedArrayKind::Uint16 => "[object Uint16Array]",
                    crate::heap::TypedArrayKind::Int32 => "[object Int32Array]",
                    crate::heap::TypedArrayKind::Uint32 => "[object Uint32Array]",
                    crate::heap::TypedArrayKind::Float16 => "[object Float16Array]",
                    crate::heap::TypedArrayKind::Float32 => "[object Float32Array]",
                    crate::heap::TypedArrayKind::Float64 => "[object Float64Array]",
                    crate::heap::TypedArrayKind::BigInt64 => "[object BigInt64Array]",
                    crate::heap::TypedArrayKind::BigUint64 => "[object BigUint64Array]",
                },
                ObjKind::DataView => "[object DataView]",
                ObjKind::WeakMap => "[object WeakMap]",
                ObjKind::WeakSet => "[object WeakSet]",
                ObjKind::WeakRef => "[object WeakRef]",
                ObjKind::ModuleNamespace => "[object Module]",
                ObjKind::Proxy => {
                    if crate::proxy_reflect::proxy_is_array(vm, oid)? {
                        "[object Array]"
                    } else if crate::proxy_reflect::proxy_is_callable(vm, oid) {
                        "[object Function]"
                    } else {
                        "[object Object]"
                    }
                }
                _ => "[object Object]",
            }
        }
    } else {
        "[object Object]"
    };
    Ok(Value::from_str_id(vm.heap.alloc_str(builtin_tag)))
}

#[inline]
fn is_arguments_non_enum_builtin_key(vm: &Vm, oid: u32, atom: Atom) -> bool {
    let obj = vm.heap.objects[oid as usize];
    if obj.kind == ObjKind::Plain && (obj.flags & crate::heap::FLAG_ARGUMENTS) != 0 {
        if atom == atoms::LENGTH {
            return true;
        }
        let s = vm.interner.resolve(atom);
        if parse_sym_key(s) == Some(SYM_ITERATOR) || s == "callee" {
            return true;
        }
    }
    false
}

fn is_own_slot_enumerable(vm: &Vm, oid: u32, atom: Atom) -> bool {
    if let Some((_, e, _)) = get_prop_attrs(vm, oid, atom) {
        return e;
    }
    !is_arguments_non_enum_builtin_key(vm, oid, atom)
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
    let mut v: u64 = 0;
    for &c in b {
        if !c.is_ascii_digit() {
            return None;
        }
        v = v * 10 + (c - b'0') as u64;
    }
    if v < u32::MAX as u64 {
        Some(v as u32)
    } else {
        None
    }
}

fn object_keys(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let target = args.first().copied().unwrap_or(Value::UNDEFINED);
    if target.is_nullish() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Cannot convert undefined or null to object",
        ));
    }
    let mut keys = Vec::new();
    if let Some(sid) = target.as_str_id() {
        let s = vm.heap.str_ref(sid);
        let len = if s.is_ascii() { s.len() } else { s.encode_utf16().count() };
        keys.reserve(len);
        for i in 0..len {
            let mut buf = [0u8; 36];
            let s = format_i32_radix(i as i32, 10, &mut buf);
            keys.push(Value::from_str_id(vm.heap.alloc_str(s)));
        }
        return Ok(Value::from_obj_id(vm.heap.alloc_array(keys)));
    }
    if let Some(oid) = target.as_obj_id() {
        let kind = vm.heap.objects[oid as usize].kind;
        if kind == ObjKind::Proxy {
            let own = crate::proxy_reflect::proxy_own_keys(vm, oid)?;
            for k in own {
                if !k.is_sym() {
                    let desc = crate::proxy_reflect::proxy_get_own_prop_desc(vm, oid, k)?;
                    if let Some(doid) = desc.as_obj_id() {
                        let enum_atom = vm.interner.intern("enumerable");
                        let e = vm
                            .heap
                            .get_prop_chain(doid, enum_atom)
                            .map(|(v, _, _)| vm.is_truthy(v))
                            .unwrap_or(false);
                        if e {
                            keys.push(k);
                        }
                    }
                }
            }
            return Ok(Value::from_obj_id(vm.heap.alloc_array(keys)));
        }
        if kind == ObjKind::TypedArray {
            for s in crate::typed_array::typed_array_own_index_keys(vm, oid) {
                keys.push(Value::from_str_id(vm.heap.alloc_str(&s)));
            }
        }
        let ordered = own_property_keys_ordered(vm, oid, false);
        keys.reserve(ordered.len());
        for atom in ordered {
            if is_own_slot_enumerable(vm, oid, atom) {
                let s = vm.interner.resolve(atom).to_owned();
                keys.push(Value::from_str_id(vm.heap.alloc_str(&s)));
            }
        }
    }
    Ok(Value::from_obj_id(vm.heap.alloc_array(keys)))
}

fn object_values(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let target = args.first().copied().unwrap_or(Value::UNDEFINED);
    if target.is_nullish() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Cannot convert undefined or null to object",
        ));
    }
    let mut vals = Vec::new();
    if let Some(sid) = target.as_str_id() {
        let chars: Vec<char> = vm.heap.str_ref(sid).chars().collect();
        let mut buf = [0u8; 4];
        for ch in chars {
            vals.push(Value::from_str_id(vm.heap.alloc_str(ch.encode_utf8(&mut buf))));
        }
        return Ok(Value::from_obj_id(vm.heap.alloc_array(vals)));
    }
    if let Some(oid) = target.as_obj_id() {
        let kind = vm.heap.objects[oid as usize].kind;
        if kind == ObjKind::Proxy {
            let own = crate::proxy_reflect::proxy_own_keys(vm, oid)?;
            let enum_atom = vm.interner.intern("enumerable");
            for k in own {
                if !k.is_sym() {
                    let desc = crate::proxy_reflect::proxy_get_own_prop_desc(vm, oid, k)?;
                    if let Some(doid) = desc.as_obj_id() {
                        let e = vm
                            .heap
                            .get_prop_chain(doid, enum_atom)
                            .map(|(v, _, _)| vm.is_truthy(v))
                            .unwrap_or(false);
                        if e {
                            vals.push(crate::proxy_reflect::proxy_get(vm, oid, k, target)?);
                        }
                    }
                }
            }
            return Ok(Value::from_obj_id(vm.heap.alloc_array(vals)));
        }
        if kind == ObjKind::TypedArray {
            for s in crate::typed_array::typed_array_own_index_keys(vm, oid) {
                let kv = Value::from_str_id(vm.heap.alloc_str(&s));
                if let Some(v) = crate::typed_array::get_typed_array_elem(vm, oid, kv)? {
                    vals.push(v);
                }
            }
        }
        let ordered = own_property_keys_ordered(vm, oid, false);
        vals.reserve(ordered.len());
        for atom in ordered {
            if is_own_prop_present_and_enumerable(vm, oid, atom) {
                vals.push(get_prop_atom_checked(vm, oid, atom)?);
            }
        }
    }
    Ok(Value::from_obj_id(vm.heap.alloc_array(vals)))
}

fn object_entries(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let target = args.first().copied().unwrap_or(Value::UNDEFINED);
    if target.is_nullish() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Cannot convert undefined or null to object",
        ));
    }
    let mut out = Vec::new();
    if let Some(sid) = target.as_str_id() {
        let chars: Vec<char> = vm.heap.str_ref(sid).chars().collect();
        let mut buf = [0u8; 4];
        for (i, ch) in chars.into_iter().enumerate() {
            let ks = Value::from_str_id(vm.heap.alloc_string(i.to_string()));
            let cv = Value::from_str_id(vm.heap.alloc_str(ch.encode_utf8(&mut buf)));
            out.push(Value::from_obj_id(vm.heap.alloc_array(vec![ks, cv])));
        }
        return Ok(Value::from_obj_id(vm.heap.alloc_array(out)));
    }
    if let Some(oid) = target.as_obj_id() {
        let kind = vm.heap.objects[oid as usize].kind;
        if kind == ObjKind::Proxy {
            let own = crate::proxy_reflect::proxy_own_keys(vm, oid)?;
            let enum_atom = vm.interner.intern("enumerable");
            for k in own {
                if !k.is_sym() {
                    let desc = crate::proxy_reflect::proxy_get_own_prop_desc(vm, oid, k)?;
                    if let Some(doid) = desc.as_obj_id() {
                        let e = vm
                            .heap
                            .get_prop_chain(doid, enum_atom)
                            .map(|(v, _, _)| vm.is_truthy(v))
                            .unwrap_or(false);
                        if e {
                            let v = crate::proxy_reflect::proxy_get(vm, oid, k, target)?;
                            out.push(Value::from_obj_id(vm.heap.alloc_array(vec![k, v])));
                        }
                    }
                }
            }
            return Ok(Value::from_obj_id(vm.heap.alloc_array(out)));
        }
        if kind == ObjKind::TypedArray {
            for s in crate::typed_array::typed_array_own_index_keys(vm, oid) {
                let kv = Value::from_str_id(vm.heap.alloc_str(&s));
                if let Some(v) = crate::typed_array::get_typed_array_elem(vm, oid, kv)? {
                    out.push(Value::from_obj_id(vm.heap.alloc_array(vec![kv, v])));
                }
            }
        }
        let ordered = own_property_keys_ordered(vm, oid, false);
        out.reserve(ordered.len());
        for atom in ordered {
            if is_own_prop_present_and_enumerable(vm, oid, atom) {
                let s = vm.interner.resolve(atom).to_owned();
                let ks = Value::from_str_id(vm.heap.alloc_str(&s));
                let v = get_prop_atom_checked(vm, oid, atom)?;
                out.push(Value::from_obj_id(vm.heap.alloc_array(vec![ks, v])));
            }
        }
    }
    Ok(Value::from_obj_id(vm.heap.alloc_array(out)))
}

fn object_from_entries(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let iter = args.first().copied().unwrap_or(Value::UNDEFINED);
    let obj = vm.heap.alloc_plain_obj();
    let a0 = vm.interner.intern("0");
    let a1 = vm.interner.intern("1");
    for_each_iterable_es(vm, iter, |vm, pair| {
        let Some(poid) = pair.as_obj_id() else {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                "Iterator value is not an entry object",
            ));
        };
        let k = get_prop_atom_checked(vm, poid, a0)?;
        let v = get_prop_atom_checked(vm, poid, a1)?;
        let atom = val_to_prop_key_atom(vm, k)?;
        vm.heap.set_own_prop(obj, atom, v);
        Ok(())
    })?;
    Ok(Value::from_obj_id(obj))
}

/// Collect all own property keys of `oid` in ECMA-262 §10.1.11.1 `OrdinaryOwnPropertyKeys` order:
/// ascending canonical array indices, then other string keys, then (if requested) symbol keys.
fn own_property_keys_ordered(vm: &mut Vm, oid: u32, include_symbols: bool) -> Vec<Atom> {
    let mut seen: rustc_hash::FxHashSet<Atom> = rustc_hash::FxHashSet::default();
    let mut indices: Vec<(u32, Atom)> = Vec::new();
    let mut strings: Vec<Atom> = Vec::new();
    let mut symbols: Vec<Atom> = Vec::new();

    let obj = vm.heap.objects[oid as usize];
    if obj.kind == ObjKind::Array && (obj.flags & FLAG_IS_ITERATOR) == 0 {
        let len = vm.heap.arrays[obj.extra as usize].len();
        for i in 0..len {
            if vm.heap.arrays[obj.extra as usize][i] == Value::EMPTY {
                continue;
            }
            let atom = idx_to_atom(vm, i as u64);
            if seen.insert(atom) {
                indices.push((i as u32, atom));
            }
        }
    }

    let prop_order = vm.heap.shapes.get(obj.shape).prop_order.clone();
    for atom in prop_order {
        let s = vm.interner.resolve(atom);
        if is_internal_key(s) {
            if include_symbols && parse_sym_key(s).is_some() && seen.insert(atom) {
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
                if include_symbols && parse_sym_key(s).is_some() && seen.insert(atom) {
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
    // Preserve exact property insertion order across data <-> accessor conversions when recorded
    if (obj.flags & FLAG_HAS_OWN_META) != 0 {
        if let Some(order_oid) = internal_map_get_u32(vm, STORE_KEY_ORDER, oid).and_then(Value::as_obj_id) {
            let aid = vm.heap.objects[order_oid as usize].extra as usize;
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
    }
    let mut out = Vec::with_capacity(indices.len() + strings.len() + symbols.len());
    for (_, a) in indices {
        out.push(a);
    }
    out.extend(strings);
    out.extend(symbols);
    out
}

/// Snapshot & maintain key insertion order for `oid` before moving an own key between shape slots and `accessors`.
fn record_key_order_for_accessor(vm: &mut Vm, oid: u32, atom: Atom) {
    let order_oid = if let Some(existing) =
        internal_map_get_u32(vm, STORE_KEY_ORDER, oid).and_then(Value::as_obj_id)
    {
        existing
    } else {
        let snap = own_property_keys_ordered(vm, oid, true);
        let vals: Vec<Value> = snap.into_iter().map(|a| Value::from_int(a.0 as i32)).collect();
        let arr_oid = vm.heap.alloc_array(vals);
        internal_map_set_u32(vm, STORE_KEY_ORDER, oid, Value::from_obj_id(arr_oid));
        arr_oid
    };
    let aid = vm.heap.objects[order_oid as usize].extra as usize;
    let target = Value::from_int(atom.0 as i32);
    if !vm.heap.arrays[aid].contains(&target) {
        vm.heap.arrays[aid].push(target);
        vm.heap.sync_array_header(aid);
    }
}

/// Returns `true` iff `atom` currently exists as an own property of `oid` AND is enumerable.
fn is_own_prop_present_and_enumerable(vm: &Vm, oid: u32, atom: Atom) -> bool {
    let obj = vm.heap.objects[oid as usize];
    let mut exists = vm.heap.get_own_prop(oid, atom).is_some()
        || vm.heap.accessors.contains_key(&(oid, atom));
    if !exists && obj.kind == ObjKind::Array && (obj.flags & FLAG_IS_ITERATOR) == 0 {
        let ks = vm.interner.resolve(atom);
        if let Some(idx) = parse_canonical_array_index(ks) {
            let arr = &vm.heap.arrays[obj.extra as usize];
            if (idx as usize) < arr.len() && arr[idx as usize] != Value::EMPTY {
                exists = true;
            }
        }
    }
    if !exists {
        return false;
    }
    is_own_slot_enumerable(vm, oid, atom)
}

fn object_assign(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let target = args.first().copied().unwrap_or(Value::UNDEFINED);
    if target.is_nullish() {
        return Err(throw_error_kind(vm, "TypeError", "Cannot convert undefined or null to object"));
    }
    let to = box_primitive_obj(vm, target)?;
    let toid = to.as_obj_id().unwrap();
    for &src in args.get(1..).unwrap_or(&[]) {
        if src.is_nullish() {
            continue;
        }
        if let Some(sid) = src.as_str_id() {
            let chars: Vec<char> = vm.heap.str_ref(sid).chars().collect();
            let mut buf = [0u8; 4];
            for (i, ch) in chars.into_iter().enumerate() {
                let k = idx_to_atom(vm, i as u64);
                let cv = Value::from_str_id(vm.heap.alloc_str(ch.encode_utf8(&mut buf)));
                set_prop_atom_strict(vm, toid, k, cv)?;
            }
            continue;
        }
        if let Some(soid) = src.as_obj_id() {
            let keys = own_property_keys_ordered(vm, soid, true);
            for atom in keys {
                if !is_own_prop_present_and_enumerable(vm, soid, atom) {
                    continue;
                }
                let v = get_prop_atom_checked(vm, soid, atom)?;
                set_prop_atom_strict(vm, toid, atom, v)?;
            }
        }
    }
    Ok(to)
}

fn object_create(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let proto_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let proto = if proto_arg.is_null() {
        INVALID_OBJ
    } else if let Some(oid) = proto_arg.as_obj_id() {
        oid
    } else {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Object prototype may only be an Object or null",
        ));
    };
    let shape = vm.heap.shapes.root_for_proto(proto);
    let obj = vm.heap.alloc_obj(shape, ObjKind::Plain, NO_EXTRA);
    let obj_val = Value::from_obj_id(obj);
    if let Some(&props) = args.get(1) {
        if !props.is_undefined() {
            object_define_properties(vm, Value::UNDEFINED, &[obj_val, props])?;
        }
    }
    Ok(obj_val)
}

fn object_has_own(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let target = args.first().copied().unwrap_or(Value::UNDEFINED);
    if target.is_nullish() {
        return Err(throw_error_kind(vm, "TypeError", "Cannot convert undefined or null to object"));
    }
    let key = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    Ok(Value::from_bool(has_own_key(vm, target, key)?))
}

fn object_is(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let a = args.first().copied().unwrap_or(Value::UNDEFINED);
    let b = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    if a.is_number() && b.is_number() {
        let fa = a.as_number().unwrap();
        let fb = b.as_number().unwrap();
        if fa.is_nan() && fb.is_nan() {
            return Ok(Value::TRUE);
        }
        if fa == 0.0 && fb == 0.0 {
            return Ok(Value::from_bool(fa.is_sign_positive() == fb.is_sign_positive()));
        }
        return Ok(Value::from_bool(fa == fb));
    }
    Ok(Value::from_bool(vm.strict_eq(a, b)))
}

fn object_prevent_extensions(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let v = args.first().copied().unwrap_or(Value::UNDEFINED);
    if let Some(oid) = v.as_obj_id() {
        if vm.heap.objects[oid as usize].kind == ObjKind::Proxy {
            let ok = crate::proxy_reflect::proxy_prevent_extensions(vm, oid)?;
            if !ok {
                return Err(throw_error_kind(vm, "TypeError", "Proxy preventExtensions returned false"));
            }
            return Ok(v);
        }
        vm.heap.objects[oid as usize].flags |= FLAG_NON_EXTENSIBLE;
    }
    Ok(v)
}

fn object_seal(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let v = args.first().copied().unwrap_or(Value::UNDEFINED);
    if let Some(oid) = v.as_obj_id() {
        vm.heap.objects[oid as usize].flags |= FLAG_NON_EXTENSIBLE | FLAG_SEALED;
    }
    Ok(v)
}

fn object_freeze(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let v = args.first().copied().unwrap_or(Value::UNDEFINED);
    if let Some(oid) = v.as_obj_id() {
        vm.heap.objects[oid as usize].flags |= FLAG_NON_EXTENSIBLE | FLAG_SEALED | FLAG_FROZEN;
    }
    Ok(v)
}

fn object_is_extensible(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let v = args.first().copied().unwrap_or(Value::UNDEFINED);
    let Some(oid) = v.as_obj_id() else {
        return Ok(Value::FALSE);
    };
    if vm.heap.objects[oid as usize].kind == ObjKind::Proxy {
        return Ok(Value::from_bool(crate::proxy_reflect::proxy_is_extensible(vm, oid)?));
    }
    Ok(Value::from_bool((vm.heap.objects[oid as usize].flags & FLAG_NON_EXTENSIBLE) == 0))
}

fn test_integrity_level(vm: &mut Vm, oid: u32, check_frozen: bool) -> bool {
    let obj = vm.heap.objects[oid as usize];
    let flags = obj.flags;
    if (flags & FLAG_NON_EXTENSIBLE) == 0 {
        return false;
    }
    if check_frozen && (flags & FLAG_FROZEN) != 0 {
        return true;
    }
    if !check_frozen && (flags & FLAG_SEALED) != 0 {
        return true;
    }
    let sealed = (flags & FLAG_SEALED) != 0;
    let frozen = (flags & FLAG_FROZEN) != 0;
    // Check Array.length for frozen
    if obj.kind == ObjKind::Array && (flags & FLAG_IS_ITERATOR) == 0 && check_frozen {
        let len_w = get_prop_attrs(vm, oid, atoms::LENGTH)
            .map_or(!frozen, |(w, _, _)| w)
            && !frozen;
        if len_w {
            return false;
        }
    }
    // Check RegExp.lastIndex for frozen
    if obj.kind == ObjKind::RegExp && check_frozen {
        let li_w = get_prop_attrs(vm, oid, atoms::LAST_INDEX)
            .map_or(!frozen, |(w, _, _)| w)
            && !frozen;
        if li_w {
            return false;
        }
    }
    // Check implicit Closure/BoundFn length & name (configurable: true unless sealed)
    if matches!(obj.kind, ObjKind::Closure | ObjKind::BoundFn) {
        for a in [atoms::LENGTH, atoms::NAME] {
            if vm.heap.get_own_prop(oid, a).is_none() && !vm.heap.accessors.contains_key(&(oid, a)) {
                let c = get_prop_attrs(vm, oid, a).map_or(!sealed, |(_, _, c)| c) && !sealed;
                if c {
                    return false;
                }
            }
        }
    }
    let keys = own_property_keys_ordered(vm, oid, true);
    for atom in keys {
        let is_acc = vm.heap.accessors.contains_key(&(oid, atom));
        let (w, _, c) = get_prop_attrs(vm, oid, atom).unwrap_or((!frozen, true, !sealed));
        if c && !sealed {
            return false;
        }
        if check_frozen && !is_acc && w && !frozen {
            return false;
        }
    }
    true
}

fn object_is_sealed(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let v = args.first().copied().unwrap_or(Value::UNDEFINED);
    let Some(oid) = v.as_obj_id() else {
        return Ok(Value::TRUE);
    };
    Ok(Value::from_bool(test_integrity_level(vm, oid, false)))
}

fn object_is_frozen(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let v = args.first().copied().unwrap_or(Value::UNDEFINED);
    let Some(oid) = v.as_obj_id() else {
        return Ok(Value::TRUE);
    };
    Ok(Value::from_bool(test_integrity_level(vm, oid, true)))
}

fn object_get_proto(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let target = args.first().copied().unwrap_or(Value::UNDEFINED);
    if target.is_nullish() {
        return Err(throw_error_kind(vm, "TypeError", "Cannot convert undefined or null to object"));
    }
    if target.is_str() {
        return Ok(Value::from_obj_id(vm.heap.string_proto));
    }
    if target.is_number() {
        return Ok(Value::from_obj_id(vm.heap.number_proto));
    }
    if target.is_bool() {
        return Ok(Value::from_obj_id(vm.heap.boolean_proto));
    }
    if target.is_sym() {
        return Ok(Value::from_obj_id(vm.heap.symbol_proto));
    }
    if target.is_bigint() {
        return Ok(Value::from_obj_id(vm.heap.bigint_proto));
    }
    let Some(oid) = target.as_obj_id() else {
        return Ok(Value::NULL);
    };
    if vm.heap.objects[oid as usize].kind == ObjKind::Proxy {
        return crate::proxy_reflect::proxy_get_proto(vm, oid);
    }
    let p = vm.heap.get_proto(oid);
    if p == INVALID_OBJ {
        Ok(Value::NULL)
    } else {
        Ok(Value::from_obj_id(p))
    }
}

fn object_set_proto(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let obj = args.first().copied().unwrap_or(Value::UNDEFINED);
    let proto = args.get(1).copied().unwrap_or(Value::NULL);
    if obj.is_nullish() {
        return Err(throw_error_kind(vm, "TypeError", "Object.setPrototypeOf called on null or undefined"));
    }
    if !proto.is_null() && !proto.is_obj() {
        return Err(throw_error_kind(vm, "TypeError", "Object prototype may only be an Object or null"));
    }
    if let Some(oid) = obj.as_obj_id() {
        if vm.heap.objects[oid as usize].kind == ObjKind::Proxy {
            let ok = crate::proxy_reflect::proxy_set_proto(vm, oid, proto)?;
            if !ok {
                return Err(throw_error_kind(vm, "TypeError", "Proxy setPrototypeOf returned false"));
            }
            return Ok(obj);
        }
        let p = proto.as_obj_id().unwrap_or(INVALID_OBJ);
        if vm.heap.get_proto(oid) == p {
            return Ok(obj);
        }
        if (vm.heap.objects[oid as usize].flags & FLAG_NON_EXTENSIBLE) != 0 {
            return Err(throw_error_kind(vm, "TypeError", "Cannot set prototype of non-extensible object"));
        }
        // ECMA-262 §10.1.2.1 step 7: reject prototype cycles
        let mut cur = p;
        let mut depth = 0;
        while cur != INVALID_OBJ && depth < 1024 {
            if cur == oid {
                return Err(throw_error_kind(vm, "TypeError", "Cyclic __proto__ value"));
            }
            cur = vm.heap.get_proto(cur);
            depth += 1;
        }
        vm.heap.set_proto(oid, p);
        vm.note_proto_mutation(oid);
    }
    Ok(obj)
}

fn desc_has_prop(vm: &Vm, doid: u32, atom: Atom) -> bool {
    vm.heap.get_prop_chain(doid, atom).is_some() || find_accessor_chain(vm, doid, atom).is_some()
}

#[derive(Clone, Copy)]
struct ParsedPropDesc {
    enumerable: Option<bool>,
    configurable: Option<bool>,
    value: Option<Value>,
    writable: Option<bool>,
    getter: Option<Value>,
    setter: Option<Value>,
}

impl ParsedPropDesc {
    #[inline]
    fn is_accessor(&self) -> bool {
        self.getter.is_some() || self.setter.is_some()
    }
    #[inline]
    fn is_data(&self) -> bool {
        self.value.is_some() || self.writable.is_some()
    }
}

/// ECMA-262 §6.2.6.5 `ToPropertyDescriptor(Obj)`.
fn to_property_descriptor(vm: &mut Vm, desc: Value) -> Result<ParsedPropDesc, Value> {
    let Some(doid) = desc.as_obj_id() else {
        return Err(throw_error_kind(vm, "TypeError", "Property description must be an object"));
    };
    let a_w = vm.interner.intern("writable");
    let a_e = vm.interner.intern("enumerable");
    let a_c = vm.interner.intern("configurable");

    let enumerable = if desc_has_prop(vm, doid, a_e) {
        let v = get_prop_atom_checked(vm, doid, a_e)?;
        Some(vm.is_truthy(v))
    } else {
        None
    };
    let configurable = if desc_has_prop(vm, doid, a_c) {
        let v = get_prop_atom_checked(vm, doid, a_c)?;
        Some(vm.is_truthy(v))
    } else {
        None
    };
    let value = if desc_has_prop(vm, doid, atoms::VALUE) {
        Some(get_prop_atom_checked(vm, doid, atoms::VALUE)?)
    } else {
        None
    };
    let writable = if desc_has_prop(vm, doid, a_w) {
        let v = get_prop_atom_checked(vm, doid, a_w)?;
        Some(vm.is_truthy(v))
    } else {
        None
    };
    let getter = if desc_has_prop(vm, doid, atoms::GET) {
        let g = get_prop_atom_checked(vm, doid, atoms::GET)?;
        if !g.is_undefined() && !is_callable(vm, g) {
            return Err(throw_error_kind(vm, "TypeError", "Getter must be a function"));
        }
        Some(g)
    } else {
        None
    };
    let setter = if desc_has_prop(vm, doid, atoms::SET_FN) {
        let s = get_prop_atom_checked(vm, doid, atoms::SET_FN)?;
        if !s.is_undefined() && !is_callable(vm, s) {
            return Err(throw_error_kind(vm, "TypeError", "Setter must be a function"));
        }
        Some(s)
    } else {
        None
    };

    let parsed = ParsedPropDesc {
        enumerable,
        configurable,
        value,
        writable,
        getter,
        setter,
    };
    if parsed.is_accessor() && parsed.is_data() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Invalid property descriptor. Cannot both specify accessors and a value or writable attribute",
        ));
    }
    Ok(parsed)
}

fn array_set_length_spec(
    vm: &mut Vm,
    oid: u32,
    aid: usize,
    flags: u8,
    desc: ParsedPropDesc,
) -> Result<(), Value> {
    let len_writable = get_prop_attrs(vm, oid, atoms::LENGTH)
        .map_or((flags & FLAG_FROZEN) == 0, |(w, _, _)| w)
        && (flags & FLAG_FROZEN) == 0;
    if desc.configurable == Some(true) || desc.enumerable == Some(true) || desc.is_accessor() {
        return Err(throw_error_kind(vm, "TypeError", "Cannot redefine property: length"));
    }
    if !len_writable && desc.writable == Some(true) {
        return Err(throw_error_kind(vm, "TypeError", "Cannot redefine property: length"));
    }
    let Some(lv) = desc.value else {
        if desc.writable == Some(false) {
            set_prop_attrs(vm, oid, atoms::LENGTH, false, false, false);
        }
        return Ok(());
    };
    // ECMA-262 §10.4.2.4 steps 3-5: ToUint32 + ToNumber equality check
    let n1 = to_number_checked(vm, lv)?;
    let new_len_u32 = Value::to_i32_from_f64(n1) as u32;
    let n2 = if lv.is_obj() { to_number_checked(vm, lv)? } else { n1 };
    if !n2.is_finite() || (new_len_u32 as f64) != n2 {
        return Err(throw_error_kind(vm, "RangeError", "Invalid array length"));
    }

    let old_len = vm.heap.array_len_u32(aid);
    if !len_writable && new_len_u32 != old_len {
        return Err(throw_error_kind(vm, "TypeError", "Cannot redefine property: length"));
    }

    let new_writable = desc.writable.unwrap_or(len_writable);
    if new_len_u32 >= old_len {
        if new_len_u32 > vm.heap.arrays[aid].len() as u32 {
            if (new_len_u32 as usize) <= MAX_DENSE_ARRAY_LEN
                && (flags & FLAG_HAS_OWN_META) == 0
                && !vm.heap.array_sparse_lengths.contains_key(&(aid as u32))
            {
                vm.heap.arrays[aid].resize(new_len_u32 as usize, Value::UNDEFINED);
                vm.heap.sync_array_header(aid);
            } else {
                vm.heap.array_sparse_lengths.insert(aid as u32, (new_len_u32, oid));
            }
        }
        if !new_writable {
            set_prop_attrs(vm, oid, atoms::LENGTH, false, false, false);
        }
        return Ok(());
    }

    // Shrinking array: delete configurable elements >= new_len_u32 from highest index downward
    let sealed = (flags & (FLAG_SEALED | FLAG_FROZEN)) != 0;
    let mut to_check: Vec<u32> = Vec::new();
    let dense_len = vm.heap.arrays[aid].len();
    if (new_len_u32 as usize) < dense_len {
        for i in (new_len_u32 as usize)..dense_len {
            if vm.heap.arrays[aid][i] != Value::EMPTY {
                to_check.push(i as u32);
            }
        }
    }
    let keys = own_property_keys_ordered(vm, oid, false);
    for atom in keys {
        if let Some(idx) = parse_canonical_array_index(vm.interner.resolve(atom)) {
            if idx >= new_len_u32 && (idx as usize >= dense_len || vm.heap.arrays[aid][idx as usize] == Value::EMPTY) {
                to_check.push(idx);
            }
        }
    }
    to_check.sort_unstable_by(|a, b| b.cmp(a));
    to_check.dedup();

    let mut failed_idx: Option<u32> = None;
    for idx in to_check {
        let atom = idx_to_atom(vm, idx as u64);
        let configurable = get_prop_attrs(vm, oid, atom).map_or(!sealed, |(_, _, c)| c) && !sealed;
        if !configurable {
            failed_idx = Some(idx);
            break;
        }
        if (idx as usize) < vm.heap.arrays[aid].len() {
            vm.heap.arrays[aid][idx as usize] = Value::EMPTY;
        }
        vm.heap.delete_own_prop(oid, atom);
        vm.heap.accessors.remove(&(oid, atom));
    }

    let final_len = match failed_idx {
        Some(k) => k + 1,
        None => new_len_u32,
    };
    if (final_len as usize) <= vm.heap.arrays[aid].len() {
        vm.heap.arrays[aid].truncate(final_len as usize);
        vm.heap.sync_array_header(aid);
        vm.heap.array_sparse_lengths.remove(&(aid as u32));
    } else {
        vm.heap.array_sparse_lengths.insert(aid as u32, (final_len, oid));
    }
    if !new_writable {
        set_prop_attrs(vm, oid, atoms::LENGTH, false, false, false);
    }
    if failed_idx.is_some() {
        return Err(throw_error_kind(vm, "TypeError", "Cannot redefine property: length"));
    }
    Ok(())
}

fn define_property_parsed(
    vm: &mut Vm,
    oid: u32,
    atom: Atom,
    desc: ParsedPropDesc,
) -> Result<(), Value> {
    let is_accessor = desc.is_accessor();
    let is_data = desc.is_data();
    let obj = vm.heap.objects[oid as usize];
    let flags = obj.flags;
    let is_arr = obj.kind == ObjKind::Array && (flags & FLAG_IS_ITERATOR) == 0;

    // Special `Array.length` validation (ECMA-262 §10.4.2.4)
    if is_arr && atom == atoms::LENGTH {
        return array_set_length_spec(vm, oid, obj.extra as usize, flags, desc);
    }

    let ks = vm.interner.resolve(atom).to_owned();
    let arr_idx = if is_arr {
        parse_canonical_array_index(&ks)
    } else {
        None
    };

    // ECMA-262 §10.4.2.1 step 3.c: cannot define new element at index >= array.length if length is non-writable!
    if let Some(idx) = arr_idx {
        let aid = obj.extra as usize;
        let old_len = vm.heap.array_len_u32(aid);
        if idx >= old_len {
            let len_w = get_prop_attrs(vm, oid, atoms::LENGTH)
                .map_or((flags & FLAG_FROZEN) == 0, |(w, _, _)| w)
                && (flags & FLAG_FROZEN) == 0;
            if !len_w {
                return Err(throw_error_kind(
                    vm,
                    "TypeError",
                    format!("Cannot define property {ks}, array length is not writable"),
                ));
            }
        }
    }

    let exists_in_arr = arr_idx.is_some_and(|i| {
        let arr = &vm.heap.arrays[obj.extra as usize];
        (i as usize) < arr.len() && arr[i as usize] != Value::EMPTY
    });
    let exists_acc = vm.heap.accessors.contains_key(&(oid, atom));
    let exists_prop = vm.heap.get_own_prop(oid, atom).is_some();
    let exists = exists_in_arr || exists_acc || exists_prop;

    if !exists && (flags & FLAG_NON_EXTENSIBLE) != 0 {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            format!("Cannot define property {ks}, object is not extensible"),
        ));
    }

    // Helper to update sparse array length when defining an index >= current array length
    let bump_arr_len = |vm: &mut Vm, idx: u32| {
        let aid = vm.heap.objects[oid as usize].extra as usize;
        let new_len = idx + 1;
        if new_len > vm.heap.array_len_u32(aid) {
            vm.heap.array_sparse_lengths.insert(aid as u32, (new_len, oid));
        }
    };

    // Validate redefinition against existing non-configurable / non-writable property!
    if exists {
        let cur_attrs = get_prop_attrs(vm, oid, atom).unwrap_or((
            (flags & FLAG_FROZEN) == 0,
            true,
            (flags & FLAG_SEALED) == 0,
        ));
        let (cur_w_raw, cur_e, cur_c_raw) = cur_attrs;
        let cur_w = cur_w_raw && (flags & FLAG_FROZEN) == 0;
        let cur_c = cur_c_raw && (flags & FLAG_SEALED) == 0;
        if !cur_c {
            if desc.configurable == Some(true) {
                return Err(throw_error_kind(vm, "TypeError", format!("Cannot redefine property: {ks}")));
            }
            if let Some(de) = desc.enumerable {
                if de != cur_e {
                    return Err(throw_error_kind(vm, "TypeError", format!("Cannot redefine property: {ks}")));
                }
            }
            if is_accessor && !exists_acc {
                return Err(throw_error_kind(vm, "TypeError", format!("Cannot redefine property: {ks}")));
            }
            if is_data && exists_acc {
                return Err(throw_error_kind(vm, "TypeError", format!("Cannot redefine property: {ks}")));
            }
            if !exists_acc {
                if !cur_w {
                    if desc.writable == Some(true) {
                        return Err(throw_error_kind(vm, "TypeError", format!("Cannot redefine property: {ks}")));
                    }
                    if let Some(nv) = desc.value {
                        let cur_v = if exists_in_arr {
                            vm.heap.arrays[obj.extra as usize][arr_idx.unwrap() as usize]
                        } else {
                            vm.heap.get_own_prop(oid, atom).unwrap_or(Value::UNDEFINED)
                        };
                        let same = object_is(vm, Value::UNDEFINED, &[cur_v, nv])? == Value::TRUE;
                        if !same {
                            return Err(throw_error_kind(vm, "TypeError", format!("Cannot redefine property: {ks}")));
                        }
                    }
                }
            } else {
                let cur_acc = vm.heap.accessors.get(&(oid, atom)).cloned().unwrap();
                if let Some(ng) = desc.getter {
                    let og = cur_acc.getter.unwrap_or(Value::UNDEFINED);
                    if !vm.strict_eq(ng, og) {
                        return Err(throw_error_kind(vm, "TypeError", format!("Cannot redefine property: {ks}")));
                    }
                }
                if let Some(ns) = desc.setter {
                    let os = cur_acc.setter.unwrap_or(Value::UNDEFINED);
                    if !vm.strict_eq(ns, os) {
                        return Err(throw_error_kind(vm, "TypeError", format!("Cannot redefine property: {ks}")));
                    }
                }
            }
        }
        let new_e = desc.enumerable.unwrap_or(cur_e);
        let new_c = desc.configurable.unwrap_or(cur_c);

        if is_accessor {
            let prev = if exists_acc {
                vm.heap.accessors.get(&(oid, atom)).cloned()
            } else {
                None
            };
            let getter = if desc.getter.is_some() {
                desc.getter.filter(|v| !v.is_undefined())
            } else {
                prev.as_ref().and_then(|p| p.getter)
            };
            let setter = if desc.setter.is_some() {
                desc.setter.filter(|v| !v.is_undefined())
            } else {
                prev.as_ref().and_then(|p| p.setter)
            };
            if exists_prop && !exists_acc {
                record_key_order_for_accessor(vm, oid, atom);
            }
            if exists_in_arr {
                let aid = obj.extra as usize;
                vm.heap.arrays[aid][arr_idx.unwrap() as usize] = Value::EMPTY;
            }
            vm.heap.delete_own_prop(oid, atom);
            vm.heap.accessors.insert(
                (oid, atom),
                crate::heap::Accessor { getter, setter },
            );
            vm.heap.objects[oid as usize].flags |= FLAG_HAS_OWN_META;
            set_prop_attrs(vm, oid, atom, false, new_e, new_c);
            if let Some(idx) = arr_idx {
                bump_arr_len(vm, idx);
            }
            vm.note_proto_mutation(oid);
        } else if is_data {
            // Converting accessor -> data defaults omitted `writable` to `false` and `value` to `undefined`!
            let new_w = if exists_acc {
                desc.writable.unwrap_or(false)
            } else {
                desc.writable.unwrap_or(cur_w)
            };
            vm.heap.accessors.remove(&(oid, atom));
            let val_to_write = if exists_acc {
                Some(desc.value.unwrap_or(Value::UNDEFINED))
            } else {
                desc.value
            };
            if let Some(val) = val_to_write {
                if let Some(i) = arr_idx {
                    let aid = obj.extra as usize;
                    if (i as usize) < vm.heap.arrays[aid].len() {
                        vm.heap.arrays[aid][i as usize] = val;
                        vm.heap.delete_own_prop(oid, atom);
                    } else {
                        vm.heap.set_own_prop(oid, atom, val);
                        bump_arr_len(vm, i);
                    }
                } else {
                    vm.heap.set_own_prop(oid, atom, val);
                }
            }
            set_prop_attrs(vm, oid, atom, new_w, new_e, new_c);
            vm.note_proto_mutation(oid);
        } else {
            // Generic descriptor updating only enumerable/configurable
            let new_w = if exists_acc { false } else { cur_w };
            set_prop_attrs(vm, oid, atom, new_w, new_e, new_c);
            vm.note_proto_mutation(oid);
        }
        return Ok(());
    }

    // Creating a brand-new property: unspecified attributes default to `false` (ECMA-262)!
    let new_w = desc.writable.unwrap_or(false);
    let new_e = desc.enumerable.unwrap_or(false);
    let new_c = desc.configurable.unwrap_or(false);
    if is_accessor {
        record_key_order_for_accessor(vm, oid, atom);
        let getter = desc.getter.filter(|v| !v.is_undefined());
        let setter = desc.setter.filter(|v| !v.is_undefined());
        vm.heap.accessors.insert(
            (oid, atom),
            crate::heap::Accessor { getter, setter },
        );
        vm.heap.objects[oid as usize].flags |= FLAG_HAS_OWN_META;
        set_prop_attrs(vm, oid, atom, false, new_e, new_c);
        if let Some(idx) = arr_idx {
            bump_arr_len(vm, idx);
        }
        vm.note_proto_mutation(oid);
    } else {
        let val = desc.value.unwrap_or(Value::UNDEFINED);
        if let Some(idx) = arr_idx {
            let aid = obj.extra as usize;
            let dense_len = vm.heap.arrays[aid].len();
            if (idx as usize) < dense_len {
                // Filling a hole inside existing dense backing
                vm.heap.arrays[aid][idx as usize] = val;
            } else if (idx as usize) == dense_len && dense_len < MAX_DENSE_ARRAY_LEN {
                // Appending right at the dense boundary keeps `arr[idx]` fast and shadows prototype accessors
                vm.heap.arrays[aid].push(val);
                vm.heap.sync_array_header(aid);
            } else {
                // Sparse index beyond dense length:
                // store as own prop + `array_sparse_lengths` (no fake UNDEFINED holes!)
                vm.heap.set_own_prop(oid, atom, val);
                bump_arr_len(vm, idx);
            }
            set_prop_attrs(vm, oid, atom, new_w, new_e, new_c);
            vm.note_proto_mutation(oid);
            return Ok(());
        }
        vm.heap.set_own_prop(oid, atom, val);
        set_prop_attrs(vm, oid, atom, new_w, new_e, new_c);
        vm.note_proto_mutation(oid);
    }
    Ok(())
}

pub(crate) fn define_property_inner(vm: &mut Vm, oid: u32, atom: Atom, desc: Value) -> Result<(), Value> {
    let parsed = to_property_descriptor(vm, desc)?;
    define_property_parsed(vm, oid, atom, parsed)
}

fn object_define_property(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let obj = args.first().copied().unwrap_or(Value::UNDEFINED);
    let key = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let desc = args.get(2).copied().unwrap_or(Value::UNDEFINED);
    let Some(oid) = obj.as_obj_id() else {
        return Err(throw_error_kind(vm, "TypeError", "Object.defineProperty called on non-object"));
    };
    if vm.heap.objects[oid as usize].kind == ObjKind::Proxy {
        let ok = crate::proxy_reflect::proxy_define_prop(vm, oid, key, desc)?;
        if !ok {
            return Err(throw_error_kind(vm, "TypeError", "Proxy defineProperty returned false"));
        }
        return Ok(obj);
    }
    let atom = val_to_prop_key_atom(vm, key)?;
    define_property_inner(vm, oid, atom, desc)?;
    Ok(obj)
}

fn object_define_properties(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let obj = args.first().copied().unwrap_or(Value::UNDEFINED);
    let props = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let Some(oid) = obj.as_obj_id() else {
        return Err(throw_error_kind(vm, "TypeError", "Object.defineProperties called on non-object"));
    };
    let props_obj = box_primitive_obj(vm, props)?;
    let poid = props_obj.as_obj_id().unwrap();
    let keys = own_property_keys_ordered(vm, poid, true);
    // Pass 1 (ECMA-262 §20.1.2.3.1): Get + ToPropertyDescriptor for all own enumerable keys first
    let mut descriptors: Vec<(Atom, ParsedPropDesc)> = Vec::new();
    for atom in keys {
        if !is_own_prop_present_and_enumerable(vm, poid, atom) {
            continue;
        }
        let desc_val = get_prop_atom_checked(vm, poid, atom)?;
        let parsed = to_property_descriptor(vm, desc_val)?;
        descriptors.push((atom, parsed));
    }
    // Pass 2: Apply all validated descriptors
    for (atom, parsed) in descriptors {
        define_property_parsed(vm, oid, atom, parsed)?;
    }
    Ok(obj)
}

fn build_data_descriptor(
    vm: &mut Vm,
    value: Value,
    writable: bool,
    enumerable: bool,
    configurable: bool,
) -> Value {
    let d = vm.heap.alloc_plain_obj();
    let a_w = vm.interner.intern("writable");
    let a_e = vm.interner.intern("enumerable");
    let a_c = vm.interner.intern("configurable");
    vm.heap.set_own_prop(d, atoms::VALUE, value);
    vm.heap.set_own_prop(d, a_w, Value::from_bool(writable));
    vm.heap.set_own_prop(d, a_e, Value::from_bool(enumerable));
    vm.heap.set_own_prop(d, a_c, Value::from_bool(configurable));
    Value::from_obj_id(d)
}

fn build_accessor_descriptor(
    vm: &mut Vm,
    getter: Value,
    setter: Value,
    enumerable: bool,
    configurable: bool,
) -> Value {
    let d = vm.heap.alloc_plain_obj();
    let a_e = vm.interner.intern("enumerable");
    let a_c = vm.interner.intern("configurable");
    vm.heap.set_own_prop(d, atoms::GET, getter);
    vm.heap.set_own_prop(d, atoms::SET_FN, setter);
    vm.heap.set_own_prop(d, a_e, Value::from_bool(enumerable));
    vm.heap.set_own_prop(d, a_c, Value::from_bool(configurable));
    Value::from_obj_id(d)
}

pub(crate) fn get_own_property_descriptor_atom(vm: &mut Vm, target: Value, atom: Atom) -> Value {
    let ks = vm.interner.resolve(atom).to_owned();
    if let Some(sid) = target.as_str_id() {
        let s = vm.heap.str_ref(sid);
        let u16_len = if s.is_ascii() { s.len() } else { s.encode_utf16().count() };
        if ks == "length" {
            return build_data_descriptor(vm, Value::from_int(u16_len as i32), false, false, false);
        }
        if let Some(idx) = parse_canonical_array_index(&ks) {
            let i = idx as usize;
            if i < u16_len {
                let ch_val = if s.is_ascii() {
                    let b = s.as_bytes()[i];
                    let buf = [b];
                    let cs = unsafe { std::str::from_utf8_unchecked(&buf) };
                    Value::from_str_id(vm.heap.alloc_str(cs))
                } else {
                    let ch = s.chars().nth(i).unwrap_or('\0');
                    let mut buf = [0u8; 4];
                    Value::from_str_id(vm.heap.alloc_str(ch.encode_utf8(&mut buf)))
                };
                return build_data_descriptor(vm, ch_val, false, true, false);
            }
        }
        return Value::UNDEFINED;
    }
    let Some(oid) = target.as_obj_id() else {
        return Value::UNDEFINED;
    };
    let obj = vm.heap.objects[oid as usize];
    let frozen = (obj.flags & FLAG_FROZEN) != 0;
    let sealed = (obj.flags & FLAG_SEALED) != 0;
    let custom_attrs = get_prop_attrs(vm, oid, atom);

    if let Some(acc) = vm.heap.accessors.get(&(oid, atom)).cloned() {
        let (_, e, c) = custom_attrs.unwrap_or((false, true, !sealed));
        return build_accessor_descriptor(
            vm,
            acc.getter.unwrap_or(Value::UNDEFINED),
            acc.setter.unwrap_or(Value::UNDEFINED),
            e,
            c && !sealed,
        );
    }
    match obj.kind {
        ObjKind::Array if (obj.flags & FLAG_IS_ITERATOR) == 0 => {
            if atom == atoms::LENGTH {
                let len_val = vm.heap.array_len_value(obj.extra as usize);
                let (w, _, _) = custom_attrs.unwrap_or((!frozen, false, false));
                return build_data_descriptor(vm, len_val, w && !frozen, false, false);
            }
            if let Some(idx) = parse_canonical_array_index(&ks) {
                let arr = &vm.heap.arrays[obj.extra as usize];
                if (idx as usize) < arr.len() && arr[idx as usize] != Value::EMPTY {
                    let val = arr[idx as usize];
                    let (w, e, c) = custom_attrs.unwrap_or((!frozen, true, !sealed));
                    return build_data_descriptor(vm, val, w && !frozen, e, c && !sealed);
                }
            }
        }
        ObjKind::RegExp => {
            if atom == atoms::LAST_INDEX {
                let li = vm.heap.regexps[obj.extra as usize].last_index;
                return build_data_descriptor(vm, Value::from_number(li as f64), !frozen, false, false);
            }
        }
        ObjKind::Closure => {
            if atom == atoms::LENGTH && vm.heap.get_own_prop(oid, atom).is_none() && custom_attrs.is_none() {
                let cl = &vm.heap.closures[obj.extra as usize];
                let n = vm.program.chunks[cl.chunk_idx as usize].param_count as i32;
                return build_data_descriptor(vm, Value::from_int(n), false, false, !sealed);
            }
            if atom == atoms::NAME && vm.heap.get_own_prop(oid, atom).is_none() && custom_attrs.is_none() {
                let cl = &vm.heap.closures[obj.extra as usize];
                let nm = vm.program.chunks[cl.chunk_idx as usize]
                    .name
                    .map(|a| vm.interner.resolve(a).to_owned())
                    .unwrap_or_default();
                let s = Value::from_str_id(vm.heap.alloc_string(nm));
                return build_data_descriptor(vm, s, false, false, !sealed);
            }
        }
        ObjKind::NativeFn => {
            if atom == atoms::LENGTH && vm.heap.get_own_prop(oid, atom).is_none() && custom_attrs.is_none() {
                return build_data_descriptor(vm, Value::from_int(0), false, false, !sealed);
            }
            if atom == atoms::NAME && vm.heap.get_own_prop(oid, atom).is_none() && custom_attrs.is_none() {
                let na = vm.heap.native_fns[obj.extra as usize].name;
                let nm = vm.interner.resolve(na).to_owned();
                let s = Value::from_str_id(vm.heap.alloc_string(nm));
                return build_data_descriptor(vm, s, false, false, !sealed);
            }
        }
        ObjKind::BoundFn => {
            if atom == atoms::LENGTH && vm.heap.get_own_prop(oid, atom).is_none() && custom_attrs.is_none() {
                let n = fn_length_of_obj(vm, oid);
                return build_data_descriptor(vm, Value::from_int(n), false, false, !sealed);
            }
            if atom == atoms::NAME && vm.heap.get_own_prop(oid, atom).is_none() && custom_attrs.is_none() {
                let nm = fn_name_of_obj(vm, oid);
                let s = Value::from_str_id(vm.heap.alloc_string(nm));
                return build_data_descriptor(vm, s, false, false, !sealed);
            }
        }
        _ => {}
    }
    if let Some(val) = vm.heap.get_own_prop(oid, atom) {
        let def_e = !is_arguments_non_enum_builtin_key(vm, oid, atom);
        let (w, e, c) = custom_attrs.unwrap_or((!frozen, def_e, !sealed));
        return build_data_descriptor(vm, val, w && !frozen, e, c && !sealed);
    }
    Value::UNDEFINED
}

fn object_get_own_property_descriptor(
    vm: &mut Vm,
    _this: Value,
    args: &[Value],
) -> Result<Value, Value> {
    let target = args.first().copied().unwrap_or(Value::UNDEFINED);
    if target.is_nullish() {
        return Err(throw_error_kind(vm, "TypeError", "Cannot convert undefined or null to object"));
    }
    let key = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    if let Some(oid) = target.as_obj_id() {
        if vm.heap.objects[oid as usize].kind == ObjKind::Proxy {
            return crate::proxy_reflect::proxy_get_own_prop_desc(vm, oid, key);
        }
    }
    let atom = val_to_prop_key_atom(vm, key)?;
    Ok(get_own_property_descriptor_atom(vm, target, atom))
}

fn object_get_own_property_descriptors(
    vm: &mut Vm,
    _this: Value,
    args: &[Value],
) -> Result<Value, Value> {
    let target = args.first().copied().unwrap_or(Value::UNDEFINED);
    if target.is_nullish() {
        return Err(throw_error_kind(vm, "TypeError", "Cannot convert undefined or null to object"));
    }
    let names_val = object_get_own_property_names(vm, Value::UNDEFINED, &[target])?;
    let syms_val = object_get_own_property_symbols(vm, Value::UNDEFINED, &[target])?;
    let mut keys: Vec<Value> = if let Some(aid) = names_val.as_obj_id().map(|o| vm.heap.objects[o as usize].extra as usize) {
        vm.heap.arrays[aid].clone()
    } else {
        Vec::new()
    };
    if let Some(aid) = syms_val.as_obj_id().map(|o| vm.heap.objects[o as usize].extra as usize) {
        keys.extend_from_slice(&vm.heap.arrays[aid]);
    }
    let out = vm.heap.alloc_plain_obj();
    for kv in keys {
        let atom = val_to_prop_key_atom(vm, kv)?;
        let desc = get_own_property_descriptor_atom(vm, target, atom);
        if !desc.is_undefined() {
            vm.heap.set_own_prop(out, atom, desc);
        }
    }
    Ok(Value::from_obj_id(out))
}

fn object_get_own_property_names(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let target = args.first().copied().unwrap_or(Value::UNDEFINED);
    if target.is_nullish() {
        return Err(throw_error_kind(vm, "TypeError", "Cannot convert undefined or null to object"));
    }
    let mut keys = Vec::new();
    if let Some(oid) = target.as_obj_id() {
        let obj = vm.heap.objects[oid as usize];
        if obj.kind == ObjKind::Proxy {
            let own = crate::proxy_reflect::proxy_own_keys(vm, oid)?;
            for k in own {
                if !k.is_sym() {
                    keys.push(k);
                }
            }
            return Ok(Value::from_obj_id(vm.heap.alloc_array(keys)));
        }
        if obj.kind == ObjKind::TypedArray {
            for s in crate::typed_array::typed_array_own_index_keys(vm, oid) {
                keys.push(Value::from_str_id(vm.heap.alloc_str(&s)));
            }
        }
        let ordered = own_property_keys_ordered(vm, oid, false);
        let mut seen: rustc_hash::FxHashSet<Atom> = rustc_hash::FxHashSet::default();
        // Partition ordered keys so canonical array indices come before implicit keys (`length`, `lastIndex`, `name`)
        let mut split_idx = 0usize;
        while split_idx < ordered.len()
            && parse_canonical_array_index(vm.interner.resolve(ordered[split_idx])).is_some()
        {
            split_idx += 1;
        }
        for &atom in &ordered[..split_idx] {
            if seen.insert(atom) {
                let s = vm.interner.resolve(atom).to_owned();
                keys.push(Value::from_str_id(vm.heap.alloc_str(&s)));
            }
        }
        if obj.kind == ObjKind::Array && (obj.flags & FLAG_IS_ITERATOR) == 0 {
            if seen.insert(atoms::LENGTH) {
                keys.push(Value::from_str_id(vm.heap.alloc_str("length")));
            }
        } else if obj.kind == ObjKind::RegExp {
            if seen.insert(atoms::LAST_INDEX) {
                keys.push(Value::from_str_id(vm.heap.alloc_str("lastIndex")));
            }
        } else if matches!(obj.kind, ObjKind::Closure | ObjKind::BoundFn) {
            if seen.insert(atoms::LENGTH) {
                keys.push(Value::from_str_id(vm.heap.alloc_str("length")));
            }
            if seen.insert(atoms::NAME) {
                keys.push(Value::from_str_id(vm.heap.alloc_str("name")));
            }
        }
        for &atom in &ordered[split_idx..] {
            if seen.insert(atom) {
                let s = vm.interner.resolve(atom).to_owned();
                keys.push(Value::from_str_id(vm.heap.alloc_str(&s)));
            }
        }
    } else if let Some(sid) = target.as_str_id() {
        let s = vm.heap.str_ref(sid);
        let len = if s.is_ascii() {
            s.len()
        } else {
            s.encode_utf16().count()
        };
        keys.reserve(len + 1);
        for i in 0..len {
            let mut buf = [0u8; 36];
            let s = format_i32_radix(i as i32, 10, &mut buf);
            keys.push(Value::from_str_id(vm.heap.alloc_str(s)));
        }
        keys.push(Value::from_str_id(vm.heap.alloc_str("length")));
    }
    Ok(Value::from_obj_id(vm.heap.alloc_array(keys)))
}

fn object_get_own_property_symbols(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let target = args.first().copied().unwrap_or(Value::UNDEFINED);
    if target.is_nullish() {
        return Err(throw_error_kind(vm, "TypeError", "Cannot convert undefined or null to object"));
    }
    let mut syms = Vec::new();
    if let Some(oid) = target.as_obj_id() {
        if vm.heap.objects[oid as usize].kind == ObjKind::Proxy {
            let own = crate::proxy_reflect::proxy_own_keys(vm, oid)?;
            for k in own {
                if k.is_sym() {
                    syms.push(k);
                }
            }
            return Ok(Value::from_obj_id(vm.heap.alloc_array(syms)));
        }
        let ordered = own_property_keys_ordered(vm, oid, true);
        for atom in ordered {
            if let Some(sym_id) = parse_sym_key(vm.interner.resolve(atom)) {
                syms.push(Value::from_sym_id(sym_id));
            }
        }
    }
    Ok(Value::from_obj_id(vm.heap.alloc_array(syms)))
}

fn object_group_by(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let iterable = args.first().copied().unwrap_or(Value::UNDEFINED);
    let cb = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    if !is_callable(vm, cb) {
        return Err(throw_error_kind(vm, "TypeError", "Object.groupBy callback must be a function"));
    }
    let items = collect_iterable_es(vm, iterable)?;
    let mut groups: Vec<(Atom, Vec<Value>)> = Vec::new();
    let mut group_idx: FxHashMap<Atom, usize> = FxHashMap::default();

    let push_group = |vm: &mut Vm,
                      groups: &mut Vec<(Atom, Vec<Value>)>,
                      group_idx: &mut FxHashMap<Atom, usize>,
                      key_val: Value,
                      item: Value| -> Result<(), Value> {
        let atom = val_to_prop_key_atom(vm, key_val)?;
        if let Some(&g) = group_idx.get(&atom) {
            groups[g].1.push(item);
        } else {
            let g = groups.len();
            group_idx.insert(atom, g);
            groups.push((atom, vec![item]));
        }
        Ok(())
    };

    let len = items.len();
    let jit_chunk = resolve_jit_chunk(vm, cb);
    let mut jit_fn = jit_chunk.and_then(|c| vm.jit_entries.get(c).copied().flatten());
    let mut i = 0usize;

    if jit_fn.is_none() {
        let mut checks_left = jit_chunk.map_or(0, |_| vm.jit_threshold.saturating_add(1));
        while i < len {
            let item = items[i];
            let key_val = vm.call_value(cb, Value::UNDEFINED, &[item, Value::from_int(i as i32)])?;
            push_group(vm, &mut groups, &mut group_idx, key_val, item)?;
            i += 1;
            if checks_left > 0 {
                checks_left -= 1;
                if let Some(c) = jit_chunk {
                    if let Some(f) = vm.jit_entries.get(c).copied().flatten() {
                        jit_fn = Some(f);
                        break;
                    }
                }
            }
        }
    }

    if let Some(f) = jit_fn {
        if i < len {
            vm.pending_exception_bits = 0;
            vm.sync_jit_ptrs();
            let undef_bits = Value::UNDEFINED.bits();
            let mut call_args = [Value::UNDEFINED, Value::UNDEFINED];
            while i < len {
                let item = items[i];
                call_args[0] = item;
                call_args[1] = Value::from_int(i as i32);
                let key_val = call_jit_direct(vm, f, undef_bits, &call_args)?;
                push_group(vm, &mut groups, &mut group_idx, key_val, item)?;
                i += 1;
            }
        }
    }

    let null_shape = vm.heap.shapes.root_for_proto(INVALID_OBJ);
    let out = vm.heap.alloc_obj(null_shape, ObjKind::Plain, NO_EXTRA);
    for (atom, elems) in groups {
        let arr_oid = vm.heap.alloc_array(elems);
        vm.heap.set_own_prop(out, atom, Value::from_obj_id(arr_oid));
    }
    Ok(Value::from_obj_id(out))
}

// ---------- Global eval & Function ----------

fn global_eval(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(&arg) = args.first() else {
        return Ok(Value::UNDEFINED);
    };
    let Some(sid) = arg.as_str_id() else {
        // ECMA-262: non-string argument to eval() is returned unchanged!
        return Ok(arg);
    };
    let src = vm.heap.str_ref(sid).to_owned();
    let ast = kodra_parser::parse(&src, &mut vm.interner)
        .map_err(|e| throw_error_kind(vm, "SyntaxError", e.to_string()))?;
    let compiled = kodra_bytecode::compile(&ast, &mut vm.interner)
        .map_err(|e| throw_error_kind(vm, "SyntaxError", e.to_string()))?;
    vm.run_program(compiled).map_err(|re| {
        if re.thrown != Value::UNDEFINED {
            re.thrown
        } else {
            throw_error_kind(vm, "Error", re.message)
        }
    })
}

fn fn_call(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if !is_callable(vm, this) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Function.prototype.call called on non-function",
        ));
    }
    let recv = args.first().copied().unwrap_or(Value::UNDEFINED);
    let call_args = if args.len() > 1 { &args[1..] } else { &[] };
    vm.call_value(this, recv, call_args)
}

fn fn_apply(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if !is_callable(vm, this) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Function.prototype.apply called on non-function",
        ));
    }
    let recv = args.first().copied().unwrap_or(Value::UNDEFINED);
    let call_args = if let Some(&arr_v) = args.get(1) {
        if arr_v.is_nullish() {
            Vec::new()
        } else if arr_v.is_obj() {
            let len = read_array_like_len(vm, arr_v)?;
            let n = len.min(1_048_576) as usize;
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                out.push(get_array_like_elem(vm, arr_v, i as u64)?);
            }
            out
        } else {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                "CreateListFromArrayLike called on non-object",
            ));
        }
    } else {
        Vec::new()
    };
    vm.call_value(this, recv, &call_args)
}

fn fn_ctor_fn(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let (params, body) = if args.is_empty() {
        (String::new(), String::new())
    } else if args.len() == 1 {
        (String::new(), to_string_checked(vm, args[0])?)
    } else {
        let mut p_parts = Vec::with_capacity(args.len() - 1);
        for &a in &args[..args.len() - 1] {
            p_parts.push(to_string_checked(vm, a)?);
        }
        let body = to_string_checked(vm, args[args.len() - 1])?;
        (p_parts.join(","), body)
    };
    // Validate parameter list independently so injected `)` cannot escape into body
    if !params.is_empty() {
        let check_params = format!("(function anonymous({params}\n) {{}})");
        kodra_parser::parse(&check_params, &mut vm.interner)
            .map_err(|e| throw_error_kind(vm, "SyntaxError", e.to_string()))?;
    }
    let src = format!("(function anonymous({params}\n) {{\n{body}\n}})");
    let ast = kodra_parser::parse(&src, &mut vm.interner)
        .map_err(|e| throw_error_kind(vm, "SyntaxError", e.to_string()))?;
    let compiled = kodra_bytecode::compile(&ast, &mut vm.interner)
        .map_err(|e| throw_error_kind(vm, "SyntaxError", e.to_string()))?;
    let val = vm.run_program(compiled).map_err(|re| {
        if re.thrown != Value::UNDEFINED {
            re.thrown
        } else {
            throw_error_kind(vm, "Error", re.message)
        }
    })?;
    if let Some(oid) = val.as_obj_id() {
        let arity = fn_length_of_obj(vm, oid);
        def_fn_meta(vm, oid, "anonymous", arity);
    }
    Ok(val)
}

fn fn_has_instance(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if !is_callable(vm, this) {
        return Ok(Value::FALSE);
    }
    let v = args.first().copied().unwrap_or(Value::UNDEFINED);
    let Some(mut cur) = v.as_obj_id() else {
        return Ok(Value::FALSE);
    };
    let this_oid = this.as_obj_id().unwrap();
    let proto_val = get_prop_atom_checked(vm, this_oid, atoms::PROTOTYPE)?;
    let Some(target_proto) = proto_val.as_obj_id() else {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Function has non-object prototype in instanceof check",
        ));
    };
    let mut depth = 0;
    while depth < 64 {
        cur = vm.heap.get_proto(cur);
        if cur == INVALID_OBJ {
            break;
        }
        if cur == target_proto {
            return Ok(Value::TRUE);
        }
        depth += 1;
    }
    Ok(Value::FALSE)
}

fn fn_throw_type_error(vm: &mut Vm, _this: Value, _args: &[Value]) -> Result<Value, Value> {
    Err(throw_error_kind(
        vm,
        "TypeError",
        "'caller', 'callee', and 'arguments' properties may not be accessed on strict mode functions or the arguments objects for calls to them",
    ))
}

fn fn_name_of_obj(vm: &Vm, oid: u32) -> String {
    if let Some(v) = vm.heap.get_own_prop(oid, atoms::NAME) {
        if let Some(sid) = v.as_str_id() {
            return vm.heap.str_ref(sid).to_owned();
        }
    }
    let obj = vm.heap.objects[oid as usize];
    match obj.kind {
        ObjKind::Closure => {
            let cl = &vm.heap.closures[obj.extra as usize];
            vm.program.chunks[cl.chunk_idx as usize]
                .name
                .map(|a| vm.interner.resolve(a).to_owned())
                .unwrap_or_default()
        }
        ObjKind::NativeFn => {
            let a = vm.heap.native_fns[obj.extra as usize].name;
            vm.interner.resolve(a).to_owned()
        }
        ObjKind::BoundFn => {
            let target = vm.heap.bound_fns[obj.extra as usize].target;
            format!("bound {}", fn_name_of_obj(vm, target))
        }
        _ => String::new(),
    }
}

fn fn_length_of_obj(vm: &Vm, oid: u32) -> i32 {
    if let Some(v) = vm.heap.get_own_prop(oid, atoms::LENGTH) {
        if let Some(n) = v.as_number() {
            return n.max(0.0) as i32;
        }
    }
    let obj = vm.heap.objects[oid as usize];
    match obj.kind {
        ObjKind::Closure => {
            let cl = &vm.heap.closures[obj.extra as usize];
            vm.program.chunks[cl.chunk_idx as usize].param_count as i32
        }
        ObjKind::BoundFn => {
            let bf = &vm.heap.bound_fns[obj.extra as usize];
            (fn_length_of_obj(vm, bf.target) - bf.bound_args.len() as i32).max(0)
        }
        _ => 0,
    }
}

fn fn_name_getter(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(oid) = this.as_obj_id() else {
        return Ok(Value::from_str_id(0));
    };
    let name = fn_name_of_obj(vm, oid);
    Ok(Value::from_str_id(vm.heap.alloc_string(name)))
}

fn fn_length_getter(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(oid) = this.as_obj_id() else {
        return Ok(Value::from_int(0));
    };
    Ok(Value::from_int(fn_length_of_obj(vm, oid)))
}

fn fn_to_string(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(oid) = this.as_obj_id() else {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Function.prototype.toString requires that 'this' be a Function",
        ));
    };
    let kind = vm.heap.objects[oid as usize].kind;
    if !matches!(kind, ObjKind::Closure | ObjKind::NativeFn | ObjKind::BoundFn) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Function.prototype.toString requires that 'this' be a Function",
        ));
    }
    let name = fn_name_of_obj(vm, oid);
    let s = if name.is_empty() || kind == ObjKind::BoundFn {
        "function () { [native code] }".to_owned()
    } else {
        format!("function {name}() {{ [native code] }}")
    };
    Ok(Value::from_str_id(vm.heap.alloc_string(s)))
}

fn fn_bind(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if !is_callable(vm, this) {
        return Err(throw_error_kind(vm, "TypeError", "Bind must be called on a function"));
    }
    let target = this.as_obj_id().unwrap();
    let bound_this = args.first().copied().unwrap_or(Value::UNDEFINED);
    let bound_args = if args.len() > 1 { args[1..].to_vec() } else { Vec::new() };
    let new_len = (fn_length_of_obj(vm, target) - bound_args.len() as i32).max(0);
    let new_name = format!("bound {}", fn_name_of_obj(vm, target));
    let oid = vm.heap.alloc_bound_fn(BoundFnData { target, bound_this, bound_args });
    def_fn_meta(vm, oid, &new_name, new_len);
    Ok(Value::from_obj_id(oid))
}

// ---------- Array ----------

#[inline]
fn is_real_array(vm: &Vm, v: Value) -> bool {
    v.as_obj_id().is_some_and(|oid| {
        let o = vm.heap.objects[oid as usize];
        o.kind == ObjKind::Array && (o.flags & FLAG_IS_ITERATOR) == 0
    })
}

/// Fast path returning dense `arrays` index when `this` is a plain, mutable, accessor-free JS Array.
#[inline]
fn fast_dense_array_id(vm: &Vm, this: Value) -> Option<usize> {
    let oid = this.as_obj_id()?;
    let obj = vm.heap.objects[oid as usize];
    if obj.kind == ObjKind::Array
        && (obj.flags & (FLAG_IS_ITERATOR | FLAG_HAS_OWN_META | FLAG_FROZEN | FLAG_SEALED | FLAG_NON_EXTENSIBLE)) == 0
        && (vm.heap.array_sparse_lengths.is_empty()
            || !vm.heap.array_sparse_lengths.contains_key(&obj.extra))
    {
        Some(obj.extra as usize)
    } else {
        None
    }
}

/// Read-only dense array fast path (allows frozen/sealed/non-extensible arrays as long as no own accessors).
#[inline]
fn fast_dense_array_ro(vm: &Vm, this: Value) -> Option<usize> {
    let oid = this.as_obj_id()?;
    let obj = vm.heap.objects[oid as usize];
    if obj.kind == ObjKind::Array
        && (obj.flags & (FLAG_IS_ITERATOR | FLAG_HAS_OWN_META)) == 0
        && (vm.heap.array_sparse_lengths.is_empty()
            || !vm.heap.array_sparse_lengths.contains_key(&obj.extra))
    {
        Some(obj.extra as usize)
    } else {
        None
    }
}

#[inline]
fn idx_to_atom(vm: &mut Vm, idx: u64) -> Atom {
    if idx <= i32::MAX as u64 {
        let mut buf = [0u8; 36];
        let s = format_i32_radix(idx as i32, 10, &mut buf);
        vm.interner.intern(s)
    } else {
        let s = idx.to_string();
        vm.interner.intern(&s)
    }
}

fn read_array_like_len(vm: &mut Vm, target: Value) -> Result<u64, Value> {
    let lv = get_val_prop_atom(vm, target, atoms::LENGTH)?;
    to_length_checked(vm, lv)
}

fn has_array_like_elem(vm: &mut Vm, target: Value, idx: u64) -> Result<bool, Value> {
    if let Some(sid) = target.as_str_id() {
        let s = vm.heap.str_ref(sid);
        let len = if s.is_ascii() { s.len() } else { s.encode_utf16().count() };
        return Ok((idx as usize) < len);
    }
    let Some(oid) = target.as_obj_id() else {
        return Ok(false);
    };
    let atom = idx_to_atom(vm, idx);
    let obj = vm.heap.objects[oid as usize];
    if obj.kind == ObjKind::Array && (obj.flags & FLAG_IS_ITERATOR) == 0 {
        let arr = &vm.heap.arrays[obj.extra as usize];
        if (idx as usize) < arr.len() && arr[idx as usize] != Value::EMPTY {
            return Ok(true);
        }
        if vm.heap.accessors.contains_key(&(oid, atom)) || vm.heap.get_own_prop(oid, atom).is_some() {
            return Ok(true);
        }
    }
    let mut cur = oid;
    let mut depth = 0;
    while cur != INVALID_OBJ && depth < 64 {
        if vm.heap.accessors.contains_key(&(cur, atom)) || vm.heap.get_own_prop(cur, atom).is_some() {
            return Ok(true);
        }
        if cur != oid {
            let co = vm.heap.objects[cur as usize];
            if co.kind == ObjKind::Array && (co.flags & FLAG_IS_ITERATOR) == 0 {
                let arr = &vm.heap.arrays[co.extra as usize];
                if (idx as usize) < arr.len() && arr[idx as usize] != Value::EMPTY {
                    return Ok(true);
                }
            }
        }
        cur = vm.heap.get_proto(cur);
        depth += 1;
    }
    Ok(false)
}

fn get_array_like_elem(vm: &mut Vm, target: Value, idx: u64) -> Result<Value, Value> {
    if let Some(oid) = target.as_obj_id() {
        let obj = vm.heap.objects[oid as usize];
        if obj.kind == ObjKind::Array
            && (obj.flags & (FLAG_IS_ITERATOR | FLAG_HAS_OWN_META)) == 0
            && (idx as usize) < vm.heap.arrays[obj.extra as usize].len()
        {
            let v = vm.heap.arrays[obj.extra as usize][idx as usize];
            if v != Value::EMPTY {
                return Ok(v);
            }
        }
        let atom = idx_to_atom(vm, idx);
        return get_prop_atom_checked(vm, oid, atom);
    }
    let atom = idx_to_atom(vm, idx);
    get_val_prop_atom(vm, target, atom)
}

fn set_prop_atom_strict(vm: &mut Vm, oid: u32, atom: Atom, val: Value) -> Result<(), Value> {
    let recv = Value::from_obj_id(oid);
    // 1. Check OWN accessor first (ECMA-262 §10.1.9.2 OrdinarySetWithOwnDescriptor)
    if let Some(acc) = vm.heap.accessors.get(&(oid, atom)).cloned() {
        if let Some(setter) = acc.setter {
            vm.call_value(setter, recv, &[val])?;
            return Ok(());
        }
        let name = vm.interner.resolve(atom).to_owned();
        return Err(throw_error_kind(
            vm,
            "TypeError",
            format!("Cannot set property {name} which has only a getter"),
        ));
    }
    let obj = vm.heap.objects[oid as usize];
    let is_arr = obj.kind == ObjKind::Array && (obj.flags & FLAG_IS_ITERATOR) == 0;
    let is_own = vm.heap.get_own_prop(oid, atom).is_some()
        || (is_arr
            && (atom == atoms::LENGTH
                || parse_canonical_array_index(vm.interner.resolve(atom)).is_some_and(|i| {
                    let arr = &vm.heap.arrays[obj.extra as usize];
                    (i as usize) < arr.len() && arr[i as usize] != Value::EMPTY
                })));
    if is_own {
        if (obj.flags & FLAG_FROZEN) != 0 {
            let name = vm.interner.resolve(atom).to_owned();
            return Err(throw_error_kind(
                vm,
                "TypeError",
                format!("Cannot assign to read only property '{name}'"),
            ));
        }
        if let Some((w, _, _)) = get_prop_attrs(vm, oid, atom) {
            if !w {
                let name = vm.interner.resolve(atom).to_owned();
                return Err(throw_error_kind(
                    vm,
                    "TypeError",
                    format!("Cannot assign to read only property '{name}'"),
                ));
            }
        }
    } else {
        // 2. Only walk prototype chain when property is NOT an own data property!
        let mut cur = vm.heap.get_proto(oid);
        let mut depth = 0;
        while cur != INVALID_OBJ && depth < 64 {
            if let Some(acc) = vm.heap.accessors.get(&(cur, atom)).cloned() {
                if let Some(setter) = acc.setter {
                    vm.call_value(setter, recv, &[val])?;
                    return Ok(());
                }
                let name = vm.interner.resolve(atom).to_owned();
                return Err(throw_error_kind(
                    vm,
                    "TypeError",
                    format!("Cannot set property {name} which has only a getter"),
                ));
            }
            let co = vm.heap.objects[cur as usize];
            if vm.heap.get_own_prop(cur, atom).is_some() {
                if (co.flags & FLAG_FROZEN) != 0
                    || get_prop_attrs(vm, cur, atom).is_some_and(|(w, _, _)| !w)
                {
                    let name = vm.interner.resolve(atom).to_owned();
                    return Err(throw_error_kind(
                        vm,
                        "TypeError",
                        format!("Cannot assign to read only property '{name}'"),
                    ));
                }
                break;
            }
            cur = vm.heap.get_proto(cur);
            depth += 1;
        }
        if (obj.flags & (FLAG_NON_EXTENSIBLE | FLAG_SEALED | FLAG_FROZEN)) != 0 {
            let name = vm.interner.resolve(atom).to_owned();
            return Err(throw_error_kind(
                vm,
                "TypeError",
                format!("Cannot add property {name}, object is not extensible"),
            ));
        }
    }
    if is_arr {
        let aid = obj.extra as usize;
        if atom == atoms::LENGTH {
            return array_set_length_spec(
                vm,
                oid,
                aid,
                obj.flags,
                ParsedPropDesc {
                    enumerable: None,
                    configurable: None,
                    value: Some(val),
                    writable: None,
                    getter: None,
                    setter: None,
                },
            );
        }
        let ks = vm.interner.resolve(atom);
        if let Some(idx) = parse_canonical_array_index(ks) {
            let old_len = vm.heap.array_len_u32(aid);
            if idx >= old_len {
                let len_w = get_prop_attrs(vm, oid, atoms::LENGTH)
                    .map_or((obj.flags & FLAG_FROZEN) == 0, |(w, _, _)| w);
                if !len_w {
                    return Err(throw_error_kind(
                        vm,
                        "TypeError",
                        format!("Cannot add property {idx}, array length is not writable"),
                    ));
                }
            }
            let u = idx as usize;
            let dense_len = vm.heap.arrays[aid].len();
            if u < dense_len {
                vm.heap.arrays[aid][u] = val;
                return Ok(());
            } else if u == dense_len && dense_len < MAX_DENSE_ARRAY_LEN {
                vm.heap.arrays[aid].push(val);
                vm.heap.sync_array_header(aid);
                return Ok(());
            } else {
                vm.heap.set_own_prop(oid, atom, val);
                if idx + 1 > old_len {
                    vm.heap.array_sparse_lengths.insert(aid as u32, (idx + 1, oid));
                }
                vm.note_proto_mutation(oid);
                return Ok(());
            }
        }
    }
    vm.heap.set_own_prop(oid, atom, val);
    vm.note_proto_mutation(oid);
    Ok(())
}

fn set_array_like_elem(vm: &mut Vm, target: Value, idx: u64, val: Value) -> Result<(), Value> {
    let Some(oid) = target.as_obj_id() else {
        return Err(throw_error_kind(vm, "TypeError", "Cannot set property on non-object"));
    };
    let atom = idx_to_atom(vm, idx);
    set_prop_atom_strict(vm, oid, atom, val)
}

fn delete_array_like_elem(vm: &mut Vm, target: Value, idx: u64) -> Result<(), Value> {
    let Some(oid) = target.as_obj_id() else {
        return Err(throw_error_kind(vm, "TypeError", "Cannot delete property on non-object"));
    };
    let atom = idx_to_atom(vm, idx);
    let obj = vm.heap.objects[oid as usize];
    let has_own_arr = obj.kind == ObjKind::Array
        && (obj.flags & FLAG_IS_ITERATOR) == 0
        && (idx as usize) < vm.heap.arrays[obj.extra as usize].len()
        && vm.heap.arrays[obj.extra as usize][idx as usize] != Value::EMPTY;
    let has_own_prop = vm.heap.get_own_prop(oid, atom).is_some()
        || vm.heap.accessors.contains_key(&(oid, atom));
    if !has_own_arr && !has_own_prop {
        return Ok(());
    }
    if (obj.flags & (FLAG_SEALED | FLAG_FROZEN)) != 0 {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            format!("Cannot delete property '{idx}'"),
        ));
    }
    if let Some((_, _, c)) = get_prop_attrs(vm, oid, atom) {
        if !c {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                format!("Cannot delete property '{idx}'"),
            ));
        }
    }
    if has_own_arr {
        vm.heap.arrays[obj.extra as usize][idx as usize] = Value::EMPTY;
    }
    vm.heap.delete_own_prop(oid, atom);
    vm.heap.accessors.remove(&(oid, atom));
    Ok(())
}

fn set_array_like_len(vm: &mut Vm, target: Value, new_len: u64) -> Result<(), Value> {
    let Some(oid) = target.as_obj_id() else {
        return Err(throw_error_kind(vm, "TypeError", "Cannot set length on non-object"));
    };
    set_prop_atom_strict(vm, oid, atoms::LENGTH, Value::from_number(new_len as f64))
}

fn array_ctor_fn(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    if args.len() == 1 && args[0].is_number() {
        let n = args[0].as_number().unwrap();
        if !n.is_finite() || n < 0.0 || n >= 4294967296.0 || n.fract() != 0.0 {
            return Err(throw_error_kind(vm, "RangeError", "Invalid array length"));
        }
        let len = n as usize;
        if len > MAX_DENSE_ARRAY_LEN {
            return Ok(Value::from_obj_id(vm.heap.alloc_array(Vec::new())));
        }
        return Ok(Value::from_obj_id(vm.heap.alloc_array(vec![Value::UNDEFINED; len])));
    }
    Ok(Value::from_obj_id(vm.heap.alloc_array(args.to_vec())))
}

fn array_is_array(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let v = args.first().copied().unwrap_or(Value::UNDEFINED);
    if let Some(oid) = v.as_obj_id() {
        if vm.heap.objects[oid as usize].kind == ObjKind::Proxy {
            return Ok(Value::from_bool(crate::proxy_reflect::proxy_is_array(vm, oid)?));
        }
    }
    Ok(Value::from_bool(is_real_array(vm, v)))
}

fn array_of(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let is_custom_ctor = is_callable(vm, this)
        && vm.get_global(atoms::ARRAY) != Some(this);
    if is_custom_ctor {
        let out = vm.construct_value(this, &[Value::from_int(args.len() as i32)])?;
        for (i, &v) in args.iter().enumerate() {
            create_data_property_or_throw(vm, out, i as u64, v)?;
        }
        set_array_like_len(vm, out, args.len() as u64)?;
        return Ok(out);
    }
    Ok(Value::from_obj_id(vm.heap.alloc_array(args.to_vec())))
}

fn array_from(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let src = args.first().copied().unwrap_or(Value::UNDEFINED);
    let map_fn = args.get(1).copied().filter(|v| !v.is_undefined());
    if let Some(cb) = map_fn {
        if !is_callable(vm, cb) {
            return Err(throw_error_kind(vm, "TypeError", "Array.from mapFn must be a function"));
        }
    }
    let this_arg = args.get(2).copied().unwrap_or(Value::UNDEFINED);
    if src.is_nullish() {
        return Err(throw_error_kind(vm, "TypeError", "Cannot convert undefined or null to object"));
    }

    let is_custom_ctor = is_callable(vm, this) && vm.get_global(atoms::ARRAY) != Some(this);
    let iter_method = get_sym_prop_val(vm, src, SYM_ITERATOR)?;
    let has_iter = !iter_method.is_nullish();

    // Streaming iterable path when custom constructor or mapFn is given (guarantees IteratorClose on throw!)
    if has_iter && (is_custom_ctor || map_fn.is_some()) && fast_dense_array_ro(vm, src).is_none() {
        let out = if is_custom_ctor {
            vm.construct_value(this, &[])?
        } else {
            Value::from_obj_id(vm.heap.alloc_array(Vec::new()))
        };
        let mut k = 0u64;
        for_each_iterable_es(vm, src, |vm, item| {
            let val = if let Some(cb) = map_fn {
                vm.call_value(cb, this_arg, &[item, Value::from_number(k as f64)])?
            } else {
                item
            };
            create_data_property_or_throw(vm, out, k, val)?;
            k += 1;
            Ok(())
        })?;
        set_array_like_len(vm, out, k)?;
        return Ok(out);
    }

    let mut items = if has_iter {
        collect_iterable_es(vm, src)?
    } else {
        let len = read_array_like_len(vm, src)?;
        let n = len.min(MAX_DENSE_ARRAY_LEN as u64) as usize;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(get_array_like_elem(vm, src, i as u64)?);
        }
        out
    };

    if let Some(cb) = map_fn {
        let len = items.len();
        let mut mapped = Vec::with_capacity(len);
        let jit_chunk = resolve_jit_chunk(vm, cb);
        let mut jit_fn = jit_chunk.and_then(|c| vm.jit_entries.get(c).copied().flatten());
        let mut i = 0usize;

        if jit_fn.is_none() {
            let mut checks_left = jit_chunk.map_or(0, |_| vm.jit_threshold.saturating_add(1));
            while i < len {
                let v = vm.call_value(cb, this_arg, &[items[i], Value::from_int(i as i32)])?;
                mapped.push(v);
                i += 1;
                if checks_left > 0 {
                    checks_left -= 1;
                    if let Some(c) = jit_chunk {
                        if let Some(f) = vm.jit_entries.get(c).copied().flatten() {
                            jit_fn = Some(f);
                            break;
                        }
                    }
                }
            }
        }

        if let Some(f) = jit_fn {
            if i < len {
                vm.pending_exception_bits = 0;
                vm.sync_jit_ptrs();
                let this_bits = this_arg.bits();
                let mut call_args = [Value::UNDEFINED, Value::UNDEFINED];
                while i < len {
                    call_args[0] = items[i];
                    call_args[1] = Value::from_int(i as i32);
                    let v = call_jit_direct(vm, f, this_bits, &call_args)?;
                    mapped.push(v);
                    i += 1;
                }
            }
        }
        items = mapped;
    }

    if is_custom_ctor {
        let out = if has_iter {
            vm.construct_value(this, &[])?
        } else {
            vm.construct_value(this, &[Value::from_int(items.len() as i32)])?
        };
        for (i, v) in items.iter().copied().enumerate() {
            create_data_property_or_throw(vm, out, i as u64, v)?;
        }
        set_array_like_len(vm, out, items.len() as u64)?;
        return Ok(out);
    }
    Ok(Value::from_obj_id(vm.heap.alloc_array(items)))
}

// ---------- Array.fromAsync (ES2026 §23.1.2.2) ----------

fn from_async_set_field(vm: &mut Vm, st: u32, name: &str, v: Value) {
    let a = vm.interner.intern(name);
    vm.heap.set_own_prop(st, a, v);
}

fn from_async_get_field(vm: &mut Vm, st: u32, name: &str) -> Value {
    let a = vm.interner.intern(name);
    vm.heap.get_own_prop(st, a).unwrap_or(Value::UNDEFINED)
}

fn from_async_reject_out(vm: &mut Vm, st: u32, err: Value) {
    let out_p = from_async_get_field(vm, st, "out_p");
    if let Some(oid) = out_p.as_obj_id() {
        let pid = vm.heap.objects[oid as usize].extra;
        vm.settle_promise(pid, PromiseState::Rejected, err);
    }
}

fn from_async_resolve_out(vm: &mut Vm, st: u32, val: Value) {
    let out_p = from_async_get_field(vm, st, "out_p");
    if let Some(oid) = out_p.as_obj_id() {
        resolve_promise_inner(vm, oid, val);
    }
}

fn from_async_close_and_reject(vm: &mut Vm, st: u32, orig_err: Value) {
    let iter = from_async_get_field(vm, st, "iter");
    let is_async = from_async_get_field(vm, st, "is_async") == Value::TRUE;
    if !iter.is_obj() {
        from_async_reject_out(vm, st, orig_err);
        return;
    }
    if !is_async {
        let _ = iterator_close_es(vm, iter, true);
        from_async_reject_out(vm, st, orig_err);
        return;
    }
    // AsyncIteratorClose(iter, ThrowCompletion(orig_err)): call iter.return(), await result, then reject with orig_err
    let iter_oid = iter.as_obj_id().unwrap();
    let a_return = vm.interner.intern("return");
    let ret_fn = match get_prop_atom_checked(vm, iter_oid, a_return) {
        Ok(v) if !v.is_nullish() && is_callable(vm, v) => v,
        _ => {
            from_async_reject_out(vm, st, orig_err);
            return;
        }
    };
    let ret_res = match vm.call_value(ret_fn, iter, &[]) {
        Ok(v) => v,
        Err(_) => {
            from_async_reject_out(vm, st, orig_err);
            return;
        }
    };
    let finish = make_bound_native(
        vm,
        atoms::EMPTY,
        from_async_finish_reject_cb,
        Value::from_obj_id(st),
        &[orig_err],
    );
    let _ = await_value_with_callbacks(vm, ret_res, finish, finish);
}

fn from_async_finish_reject_cb(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if let Some(st) = this.as_obj_id() {
        let orig_err = args.first().copied().unwrap_or(Value::UNDEFINED);
        from_async_reject_out(vm, st, orig_err);
    }
    Ok(Value::UNDEFINED)
}

fn from_async_iter_step(vm: &mut Vm, st: u32) {
    let k = from_async_get_field(vm, st, "k").as_number().unwrap_or(0.0) as u64;
    if k >= 9_007_199_254_740_991 {
        let err = throw_error_kind(vm, "TypeError", "Array length exceeds 2^53 - 1");
        from_async_close_and_reject(vm, st, err);
        return;
    }
    let iter = from_async_get_field(vm, st, "iter");
    let next_fn = from_async_get_field(vm, st, "next_fn");
    let is_async = from_async_get_field(vm, st, "is_async") == Value::TRUE;
    let next_res = match vm.call_value(next_fn, iter, &[]) {
        Ok(v) => v,
        Err(e) => {
            from_async_reject_out(vm, st, e);
            return;
        }
    };
    if is_async {
        let on_res = make_bound_native(
            vm,
            atoms::EMPTY,
            from_async_on_iter_result,
            Value::from_obj_id(st),
            &[],
        );
        let on_err = make_bound_native(
            vm,
            atoms::EMPTY,
            from_async_on_direct_reject,
            Value::from_obj_id(st),
            &[],
        );
        if let Err(e) = await_value_with_callbacks(vm, next_res, on_res, on_err) {
            from_async_reject_out(vm, st, e);
        }
    } else {
        from_async_handle_iter_result(vm, st, next_res, false);
    }
}

fn from_async_on_direct_reject(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if let Some(st) = this.as_obj_id() {
        from_async_reject_out(vm, st, args.first().copied().unwrap_or(Value::UNDEFINED));
    }
    Ok(Value::UNDEFINED)
}

fn from_async_on_close_reject(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if let Some(st) = this.as_obj_id() {
        from_async_close_and_reject(vm, st, args.first().copied().unwrap_or(Value::UNDEFINED));
    }
    Ok(Value::UNDEFINED)
}

fn from_async_on_iter_result(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if let Some(st) = this.as_obj_id() {
        let res = args.first().copied().unwrap_or(Value::UNDEFINED);
        from_async_handle_iter_result(vm, st, res, true);
    }
    Ok(Value::UNDEFINED)
}

fn from_async_handle_iter_result(vm: &mut Vm, st: u32, iter_res: Value, is_async: bool) {
    let Some(roid) = iter_res.as_obj_id() else {
        let err = throw_error_kind(vm, "TypeError", "Iterator result is not an object");
        from_async_reject_out(vm, st, err);
        return;
    };
    let done_val = match get_prop_atom_checked(vm, roid, atoms::DONE) {
        Ok(v) => v,
        Err(e) => {
            from_async_reject_out(vm, st, e);
            return;
        }
    };
    if vm.is_truthy(done_val) {
        let arr_a = from_async_get_field(vm, st, "a");
        let k = from_async_get_field(vm, st, "k").as_number().unwrap_or(0.0) as u64;
        if let Err(e) = set_array_like_len(vm, arr_a, k) {
            from_async_reject_out(vm, st, e);
            return;
        }
        from_async_resolve_out(vm, st, arr_a);
        return;
    }
    let raw_val = match get_prop_atom_checked(vm, roid, atoms::VALUE) {
        Ok(v) => v,
        Err(e) => {
            from_async_reject_out(vm, st, e);
            return;
        }
    };
    if is_async {
        // Async iterator: do NOT await `result.value` itself!
        from_async_iter_map_and_store(vm, st, raw_val);
    } else {
        // Sync iterator wrapped via CreateAsyncFromSyncIterator: await `result.value`!
        let on_val = make_bound_native(
            vm,
            atoms::EMPTY,
            from_async_on_sync_val_awaited,
            Value::from_obj_id(st),
            &[],
        );
        let on_err = make_bound_native(
            vm,
            atoms::EMPTY,
            from_async_on_close_reject,
            Value::from_obj_id(st),
            &[],
        );
        if let Err(e) = await_value_with_callbacks(vm, raw_val, on_val, on_err) {
            from_async_close_and_reject(vm, st, e);
        }
    }
}

fn from_async_on_sync_val_awaited(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if let Some(st) = this.as_obj_id() {
        let val = args.first().copied().unwrap_or(Value::UNDEFINED);
        from_async_iter_map_and_store(vm, st, val);
    }
    Ok(Value::UNDEFINED)
}

fn from_async_iter_map_and_store(vm: &mut Vm, st: u32, val: Value) {
    let mapfn = from_async_get_field(vm, st, "mapfn");
    if is_callable(vm, mapfn) {
        let this_arg = from_async_get_field(vm, st, "this_arg");
        let k = from_async_get_field(vm, st, "k");
        let mapped = match vm.call_value(mapfn, this_arg, &[val, k]) {
            Ok(v) => v,
            Err(e) => {
                from_async_close_and_reject(vm, st, e);
                return;
            }
        };
        let on_mapped = make_bound_native(
            vm,
            atoms::EMPTY,
            from_async_on_iter_mapped,
            Value::from_obj_id(st),
            &[],
        );
        let on_err = make_bound_native(
            vm,
            atoms::EMPTY,
            from_async_on_close_reject,
            Value::from_obj_id(st),
            &[],
        );
        if let Err(e) = await_value_with_callbacks(vm, mapped, on_mapped, on_err) {
            from_async_close_and_reject(vm, st, e);
        }
    } else {
        from_async_iter_store_and_continue(vm, st, val);
    }
}

fn from_async_on_iter_mapped(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if let Some(st) = this.as_obj_id() {
        let val = args.first().copied().unwrap_or(Value::UNDEFINED);
        from_async_iter_store_and_continue(vm, st, val);
    }
    Ok(Value::UNDEFINED)
}

fn from_async_iter_store_and_continue(vm: &mut Vm, st: u32, val: Value) {
    let arr_a = from_async_get_field(vm, st, "a");
    let k = from_async_get_field(vm, st, "k").as_number().unwrap_or(0.0) as u64;
    if let Err(e) = create_data_property_or_throw(vm, arr_a, k, val) {
        from_async_close_and_reject(vm, st, e);
        return;
    }
    from_async_set_field(vm, st, "k", Value::from_number((k + 1) as f64));
    from_async_iter_step(vm, st);
}

fn from_async_arr_step(vm: &mut Vm, st: u32) {
    let k = from_async_get_field(vm, st, "k").as_number().unwrap_or(0.0) as u64;
    let len = from_async_get_field(vm, st, "len").as_number().unwrap_or(0.0) as u64;
    let arr_a = from_async_get_field(vm, st, "a");
    if k >= len {
        if let Err(e) = set_array_like_len(vm, arr_a, len) {
            from_async_reject_out(vm, st, e);
            return;
        }
        from_async_resolve_out(vm, st, arr_a);
        return;
    }
    let src = from_async_get_field(vm, st, "src");
    let raw_val = match get_array_like_elem(vm, src, k) {
        Ok(v) => v,
        Err(e) => {
            from_async_reject_out(vm, st, e);
            return;
        }
    };
    let on_val = make_bound_native(
        vm,
        atoms::EMPTY,
        from_async_on_arr_val_awaited,
        Value::from_obj_id(st),
        &[],
    );
    let on_err = make_bound_native(
        vm,
        atoms::EMPTY,
        from_async_on_direct_reject,
        Value::from_obj_id(st),
        &[],
    );
    if let Err(e) = await_value_with_callbacks(vm, raw_val, on_val, on_err) {
        from_async_reject_out(vm, st, e);
    }
}

fn from_async_on_arr_val_awaited(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(st) = this.as_obj_id() else {
        return Ok(Value::UNDEFINED);
    };
    let val = args.first().copied().unwrap_or(Value::UNDEFINED);
    let mapfn = from_async_get_field(vm, st, "mapfn");
    if is_callable(vm, mapfn) {
        let this_arg = from_async_get_field(vm, st, "this_arg");
        let k = from_async_get_field(vm, st, "k");
        let mapped = match vm.call_value(mapfn, this_arg, &[val, k]) {
            Ok(v) => v,
            Err(e) => {
                from_async_reject_out(vm, st, e);
                return Ok(Value::UNDEFINED);
            }
        };
        let on_mapped = make_bound_native(
            vm,
            atoms::EMPTY,
            from_async_on_arr_mapped,
            Value::from_obj_id(st),
            &[],
        );
        let on_err = make_bound_native(
            vm,
            atoms::EMPTY,
            from_async_on_direct_reject,
            Value::from_obj_id(st),
            &[],
        );
        if let Err(e) = await_value_with_callbacks(vm, mapped, on_mapped, on_err) {
            from_async_reject_out(vm, st, e);
        }
    } else {
        from_async_arr_store_and_continue(vm, st, val);
    }
    Ok(Value::UNDEFINED)
}

fn from_async_on_arr_mapped(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if let Some(st) = this.as_obj_id() {
        let val = args.first().copied().unwrap_or(Value::UNDEFINED);
        from_async_arr_store_and_continue(vm, st, val);
    }
    Ok(Value::UNDEFINED)
}

fn from_async_arr_store_and_continue(vm: &mut Vm, st: u32, val: Value) {
    let arr_a = from_async_get_field(vm, st, "a");
    let k = from_async_get_field(vm, st, "k").as_number().unwrap_or(0.0) as u64;
    if let Err(e) = create_data_property_or_throw(vm, arr_a, k, val) {
        from_async_reject_out(vm, st, e);
        return;
    }
    from_async_set_field(vm, st, "k", Value::from_number((k + 1) as f64));
    from_async_arr_step(vm, st);
}

fn array_from_async_inner(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let items = args.first().copied().unwrap_or(Value::UNDEFINED);
    let mapfn = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let this_arg = args.get(2).copied().unwrap_or(Value::UNDEFINED);
    if !mapfn.is_undefined() && !is_callable(vm, mapfn) {
        return Err(throw_error_kind(vm, "TypeError", "Array.fromAsync mapfn is not a function"));
    }
    if items.is_nullish() {
        return Err(throw_error_kind(vm, "TypeError", "Cannot convert undefined or null to object"));
    }

    let async_iter_method = get_sym_prop_val(vm, items, SYM_ASYNC_ITERATOR)?;
    let (iter_method, is_async) = if !async_iter_method.is_nullish() {
        if !is_callable(vm, async_iter_method) {
            return Err(throw_error_kind(vm, "TypeError", "Symbol.asyncIterator is not a function"));
        }
        (Some(async_iter_method), true)
    } else {
        let sync_iter_method = get_sym_prop_val(vm, items, SYM_ITERATOR)?;
        if !sync_iter_method.is_nullish() {
            if !is_callable(vm, sync_iter_method) {
                return Err(throw_error_kind(vm, "TypeError", "Symbol.iterator is not a function"));
            }
            (Some(sync_iter_method), false)
        } else {
            (None, false)
        }
    };

    let is_custom_ctor = is_callable(vm, this) && vm.get_global(atoms::ARRAY) != Some(this);
    let (out_oid, _) = vm.alloc_pending_promise();
    let out_p = Value::from_obj_id(out_oid);

    if let Some(method) = iter_method {
        let iter_obj = vm.call_value(method, items, &[])?;
        let Some(iter_oid) = iter_obj.as_obj_id() else {
            return Err(throw_error_kind(vm, "TypeError", "Iterator is not an object"));
        };
        let next_fn = get_prop_atom_checked(vm, iter_oid, atoms::NEXT)?;
        let arr_a = if is_custom_ctor {
            vm.construct_value(this, &[])?
        } else {
            Value::from_obj_id(vm.heap.alloc_array(Vec::new()))
        };
        let st = vm.heap.alloc_plain_obj();
        from_async_set_field(vm, st, "out_p", out_p);
        from_async_set_field(vm, st, "a", arr_a);
        from_async_set_field(vm, st, "iter", iter_obj);
        from_async_set_field(vm, st, "next_fn", next_fn);
        from_async_set_field(vm, st, "is_async", Value::from_bool(is_async));
        from_async_set_field(vm, st, "mapfn", mapfn);
        from_async_set_field(vm, st, "this_arg", this_arg);
        from_async_set_field(vm, st, "k", Value::from_int(0));
        from_async_iter_step(vm, st);
        return Ok(out_p);
    }

    // Array-like path
    let array_like = box_primitive_obj(vm, items)?;
    let len = read_array_like_len(vm, array_like)?;
    let arr_a = if is_custom_ctor {
        vm.construct_value(this, &[Value::from_number(len as f64)])?
    } else {
        if len > u32::MAX as u64 {
            return Err(throw_error_kind(vm, "RangeError", "Invalid array length"));
        }
        let oid = vm.heap.alloc_array(Vec::new());
        if len > 0 {
            let aid = vm.heap.objects[oid as usize].extra;
            vm.heap.array_sparse_lengths.insert(aid, (len as u32, oid));
        }
        Value::from_obj_id(oid)
    };
    let st = vm.heap.alloc_plain_obj();
    from_async_set_field(vm, st, "out_p", out_p);
    from_async_set_field(vm, st, "a", arr_a);
    from_async_set_field(vm, st, "src", array_like);
    from_async_set_field(vm, st, "len", Value::from_number(len as f64));
    from_async_set_field(vm, st, "mapfn", mapfn);
    from_async_set_field(vm, st, "this_arg", this_arg);
    from_async_set_field(vm, st, "k", Value::from_int(0));
    from_async_arr_step(vm, st);
    Ok(out_p)
}

fn array_from_async(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    match array_from_async_inner(vm, this, args) {
        Ok(p) => Ok(p),
        Err(e) => Ok(vm.alloc_rejected_promise(e)),
    }
}

fn arr_push(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if let Some(aid) = fast_dense_array_id(vm, this) {
        let arr = &mut vm.heap.arrays[aid];
        if args.len() == 1 {
            arr.push(args[0]);
        } else {
            arr.extend_from_slice(args);
        }
        let new_len = arr.len() as i32;
        vm.heap.sync_array_header(aid);
        return Ok(Value::from_int(new_len));
    }
    let o = box_primitive_obj(vm, this)?;
    let mut len = read_array_like_len(vm, o)?;
    if len + (args.len() as u64) > 9_007_199_254_740_991 {
        return Err(throw_error_kind(vm, "TypeError", "Array length exceeds 2^53 - 1"));
    }
    for &arg in args {
        set_array_like_elem(vm, o, len, arg)?;
        len += 1;
    }
    set_array_like_len(vm, o, len)?;
    Ok(Value::from_number(len as f64))
}

fn arr_pop(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    if let Some(aid) = fast_dense_array_id(vm, this) {
        let out = vm.heap.arrays[aid].pop().unwrap_or(Value::UNDEFINED);
        vm.heap.sync_array_header(aid);
        return Ok(if out == Value::EMPTY { Value::UNDEFINED } else { out });
    }
    let o = box_primitive_obj(vm, this)?;
    let len = read_array_like_len(vm, o)?;
    if len == 0 {
        set_array_like_len(vm, o, 0)?;
        return Ok(Value::UNDEFINED);
    }
    let new_len = len - 1;
    let elem = get_array_like_elem(vm, o, new_len)?;
    delete_array_like_elem(vm, o, new_len)?;
    set_array_like_len(vm, o, new_len)?;
    Ok(elem)
}

fn arr_shift(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    if let Some(aid) = fast_dense_array_id(vm, this) {
        if vm.heap.arrays[aid].is_empty() {
            return Ok(Value::UNDEFINED);
        }
        let out = vm.heap.arrays[aid].remove(0);
        vm.heap.sync_array_header(aid);
        return Ok(if out == Value::EMPTY { Value::UNDEFINED } else { out });
    }
    let o = box_primitive_obj(vm, this)?;
    let len = read_array_like_len(vm, o)?;
    if len == 0 {
        set_array_like_len(vm, o, 0)?;
        return Ok(Value::UNDEFINED);
    }
    let first = get_array_like_elem(vm, o, 0)?;
    for k in 1..len {
        let to = k - 1;
        if has_array_like_elem(vm, o, k)? {
            let v = get_array_like_elem(vm, o, k)?;
            set_array_like_elem(vm, o, to, v)?;
        } else {
            delete_array_like_elem(vm, o, to)?;
        }
    }
    delete_array_like_elem(vm, o, len - 1)?;
    set_array_like_len(vm, o, len - 1)?;
    Ok(first)
}

fn arr_unshift(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if let Some(aid) = fast_dense_array_id(vm, this) {
        let arr = &mut vm.heap.arrays[aid];
        arr.splice(0..0, args.iter().copied());
        let len = arr.len() as i32;
        vm.heap.sync_array_header(aid);
        return Ok(Value::from_int(len));
    }
    let o = box_primitive_obj(vm, this)?;
    let len = read_array_like_len(vm, o)?;
    let arg_count = args.len() as u64;
    if arg_count > 0 {
        if len + arg_count > 9_007_199_254_740_991 {
            return Err(throw_error_kind(vm, "TypeError", "Array length exceeds 2^53 - 1"));
        }
        for k in (0..len).rev() {
            let to = k + arg_count;
            if has_array_like_elem(vm, o, k)? {
                let v = get_array_like_elem(vm, o, k)?;
                set_array_like_elem(vm, o, to, v)?;
            } else {
                delete_array_like_elem(vm, o, to)?;
            }
        }
        for (j, &a) in args.iter().enumerate() {
            set_array_like_elem(vm, o, j as u64, a)?;
        }
    }
    let new_len = len + arg_count;
    set_array_like_len(vm, o, new_len)?;
    Ok(Value::from_number(new_len as f64))
}

/// O(1) check that `ArraySpeciesCreate(this, n)` is guaranteed to return a fresh standard Array
/// with zero observable property accesses (keeps benchmark fast paths at full speed).
#[inline]
fn is_default_array_species(vm: &mut Vm, val: Value) -> bool {
    let Some(oid) = val.as_obj_id() else {
        return false;
    };
    let obj = vm.heap.objects[oid as usize];
    if obj.kind != ObjKind::Array || (obj.flags & (FLAG_IS_ITERATOR | FLAG_HAS_OWN_META)) != 0 {
        return false;
    }
    // Untouched standard Array shares `array_root_shape`: 0 own props & proto == `array_proto`.
    if obj.shape != vm.heap.array_root_shape {
        if vm.heap.get_own_prop(oid, atoms::CONSTRUCTOR).is_some()
            || vm.heap.accessors.contains_key(&(oid, atoms::CONSTRUCTOR))
        {
            return false;
        }
        if vm.heap.get_proto(oid) != vm.heap.array_proto {
            return false;
        }
    }
    let Some(array_ctor) = vm.get_global(atoms::ARRAY) else {
        return false;
    };

    // Fast path: `array_proto` and `array_ctor` both carry `FLAG_IS_PROTO`, so any mutation
    // to `Array.prototype.constructor` or `Array[Symbol.species]` bumps `vm.proto_epoch`.
    let cache_key = (
        vm as *const Vm as usize,
        vm.proto_epoch,
        array_ctor.bits(),
        vm.heap.array_proto,
    );
    if ARRAY_SPECIES_CACHE.with(|c| c.get() == cache_key) {
        return true;
    }

    if vm.heap.get_own_prop(vm.heap.array_proto, atoms::CONSTRUCTOR) != Some(array_ctor)
        || vm.heap.accessors.contains_key(&(vm.heap.array_proto, atoms::CONSTRUCTOR))
    {
        return false;
    }
    let Some(ctor_oid) = array_ctor.as_obj_id() else {
        return false;
    };
    let k_species = sym_key_atom(vm, SYM_SPECIES);
    if vm.heap.get_own_prop(ctor_oid, k_species).is_some() {
        return false;
    }
    // Verify `Array[Symbol.species]` getter is still the unmodified `species_this_getter`
    let ok = vm
        .heap
        .accessors
        .get(&(ctor_oid, k_species))
        .and_then(|acc| acc.getter)
        .and_then(Value::as_obj_id)
        .is_some_and(|goid| {
            let gobj = vm.heap.objects[goid as usize];
            gobj.kind == ObjKind::NativeFn
                && std::ptr::fn_addr_eq(
                    vm.heap.native_fns[gobj.extra as usize].func,
                    species_this_getter as NativeFnPtr,
                )
        });
    if ok {
        ARRAY_SPECIES_CACHE.with(|c| c.set(cache_key));
    }
    ok
}

/// ECMA-262 §10.4.2.3 `ArraySpeciesCreate(originalArray, length)`.
fn array_species_create(vm: &mut Vm, orig: Value, length: u64) -> Result<Value, Value> {
    let is_arr = is_real_array(vm, orig);
    if !is_arr {
        if length > MAX_DENSE_ARRAY_LEN as u64 {
            return Err(throw_error_kind(vm, "RangeError", "Invalid array length"));
        }
        return Ok(Value::from_obj_id(vm.heap.alloc_array(vec![Value::EMPTY; length as usize])));
    }
    let oid = orig.as_obj_id().unwrap();
    let c = get_prop_atom_checked(vm, oid, atoms::CONSTRUCTOR)?;
    let ctor = if c.is_undefined() {
        None
    } else if !c.is_obj() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Array constructor property is not an object",
        ));
    } else {
        let s = get_sym_prop_val(vm, c, SYM_SPECIES)?;
        if s.is_nullish() {
            None
        } else {
            Some(s)
        }
    };
    match ctor {
        None => {
            if length > MAX_DENSE_ARRAY_LEN as u64 {
                return Err(throw_error_kind(vm, "RangeError", "Invalid array length"));
            }
            Ok(Value::from_obj_id(vm.heap.alloc_array(vec![Value::EMPTY; length as usize])))
        }
        Some(s) => {
            if !is_callable(vm, s) {
                return Err(throw_error_kind(
                    vm,
                    "TypeError",
                    "Symbol.species constructor is not a function",
                ));
            }
            vm.construct_value(s, &[Value::from_number(length as f64)])
        }
    }
}

/// ECMA-262 §7.3.7 `CreateDataPropertyOrThrow(O, P, V)`.
fn create_data_property_or_throw(vm: &mut Vm, target: Value, idx: u64, val: Value) -> Result<(), Value> {
    let Some(oid) = target.as_obj_id() else {
        return Err(throw_error_kind(vm, "TypeError", "Cannot define property on non-object"));
    };
    let obj = vm.heap.objects[oid as usize];
    // Fast path for normal mutable Array
    if obj.kind == ObjKind::Array
        && (obj.flags & (FLAG_IS_ITERATOR | FLAG_HAS_OWN_META | FLAG_NON_EXTENSIBLE | FLAG_SEALED | FLAG_FROZEN)) == 0
        && idx < MAX_DENSE_ARRAY_LEN as u64
    {
        let u = idx as usize;
        let aid = obj.extra as usize;
        if u >= vm.heap.arrays[aid].len() {
            vm.heap.arrays[aid].resize(u + 1, Value::EMPTY);
            vm.heap.sync_array_header(aid);
        }
        vm.heap.arrays[aid][u] = val;
        return Ok(());
    }
    let atom = idx_to_atom(vm, idx);
    let exists_own = vm.heap.get_own_prop(oid, atom).is_some()
        || vm.heap.accessors.contains_key(&(oid, atom))
        || (obj.kind == ObjKind::Array
            && (obj.flags & FLAG_IS_ITERATOR) == 0
            && (idx as usize) < vm.heap.arrays[obj.extra as usize].len()
            && vm.heap.arrays[obj.extra as usize][idx as usize] != Value::EMPTY);
    if !exists_own {
        if (obj.flags & FLAG_NON_EXTENSIBLE) != 0 {
            let ks = vm.interner.resolve(atom).to_owned();
            return Err(throw_error_kind(
                vm,
                "TypeError",
                format!("Cannot define property {ks}, object is not extensible"),
            ));
        }
    } else if let Some((_, _, c)) = get_prop_attrs(vm, oid, atom) {
        if !c {
            let ks = vm.interner.resolve(atom).to_owned();
            return Err(throw_error_kind(
                vm,
                "TypeError",
                format!("Cannot redefine property: {ks}"),
            ));
        }
    } else if (obj.flags & (FLAG_SEALED | FLAG_FROZEN)) != 0 {
        let ks = vm.interner.resolve(atom).to_owned();
        return Err(throw_error_kind(
            vm,
            "TypeError",
            format!("Cannot redefine property: {ks}"),
        ));
    }
    vm.heap.accessors.remove(&(oid, atom));
    if obj.kind == ObjKind::Array && (obj.flags & FLAG_IS_ITERATOR) == 0 && idx < MAX_DENSE_ARRAY_LEN as u64 {
        let u = idx as usize;
        let aid = obj.extra as usize;
        if u >= vm.heap.arrays[aid].len() {
            vm.heap.arrays[aid].resize(u + 1, Value::EMPTY);
            vm.heap.sync_array_header(aid);
        }
        vm.heap.arrays[aid][u] = val;
    } else {
        vm.heap.set_own_prop(oid, atom, val);
    }
    set_prop_attrs(vm, oid, atom, true, true, true);
    Ok(())
}

fn arr_map(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    let this_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    if is_default_array_species(vm, this) {
        if let Some(aid) = fast_dense_array_ro(vm, this) {
            let jit_chunk = resolve_jit_chunk(vm, cb);
            if jit_chunk.is_none() && !is_callable(vm, cb) {
                return Err(throw_error_kind(vm, "TypeError", "Array.prototype.map callback is not a function"));
            }
            let len = vm.heap.arrays[aid].len();
            let mut out = Vec::with_capacity(len);
            if len == 0 {
                return Ok(Value::from_obj_id(vm.heap.alloc_array(out)));
            }

            let mut jit_fn = jit_chunk.and_then(|c| vm.jit_entries.get(c).copied().flatten());
            let mut i = 0usize;

            if jit_fn.is_none() {
                let mut checks_left = jit_chunk.map_or(0, |_| vm.jit_threshold.saturating_add(1));
                while i < len {
                    let Some(&elem) = vm.heap.arrays[aid].get(i) else {
                        out.push(Value::EMPTY);
                        i += 1;
                        continue;
                    };
                    if elem == Value::EMPTY {
                        out.push(Value::EMPTY);
                        i += 1;
                        continue;
                    }
                    let v = vm.call_value(cb, this_arg, &[elem, Value::from_int(i as i32), this])?;
                    out.push(v);
                    i += 1;
                    if checks_left > 0 {
                        checks_left -= 1;
                        if let Some(c) = jit_chunk {
                            if let Some(f) = vm.jit_entries.get(c).copied().flatten() {
                                jit_fn = Some(f);
                                break;
                            }
                        }
                    }
                }
            }

            if let Some(f) = jit_fn {
                if i < len {
                    vm.pending_exception_bits = 0;
                    vm.sync_jit_ptrs();
                    let this_bits = this_arg.bits();
                    let mut call_args = [Value::UNDEFINED, Value::UNDEFINED, this];
                    vm.jit_depth += 1;
                    let mut err: Option<Value> = None;
                    while i < len {
                        let Some(&elem) = vm.heap.arrays[aid].get(i) else {
                            out.push(Value::EMPTY);
                            i += 1;
                            continue;
                        };
                        if elem == Value::EMPTY {
                            out.push(Value::EMPTY);
                            i += 1;
                            continue;
                        }
                        call_args[0] = elem;
                        call_args[1] = Value::from_int(i as i32);
                        let ret_bits = f(
                            vm as *mut Vm,
                            this_bits,
                            call_args.as_ptr() as *const u64,
                            3,
                        );
                        if ret_bits == JIT_EXCEPTION_BITS {
                            let e = Value::from_bits(vm.pending_exception_bits);
                            vm.pending_exception_bits = 0;
                            err = Some(e);
                            break;
                        }
                        out.push(Value::from_bits(ret_bits));
                        i += 1;
                    }
                    vm.jit_depth -= 1;
                    if let Some(e) = err {
                        return Err(e);
                    }
                }
            }

            return Ok(Value::from_obj_id(vm.heap.alloc_array(out)));
        }
    }

    let o = box_primitive_obj(vm, this)?;
    let len = read_array_like_len(vm, o)?;
    if !is_callable(vm, cb) {
        return Err(throw_error_kind(vm, "TypeError", "Array.prototype.map callback is not a function"));
    }
    let a = array_species_create(vm, o, len)?;
    for i in 0..len {
        if has_array_like_elem(vm, o, i)? {
            let elem = get_array_like_elem(vm, o, i)?;
            let mapped = vm.call_value(cb, this_arg, &[elem, Value::from_number(i as f64), o])?;
            create_data_property_or_throw(vm, a, i, mapped)?;
        }
    }
    Ok(a)
}

fn arr_filter(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    let this_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    if is_default_array_species(vm, this) {
        if let Some(aid) = fast_dense_array_ro(vm, this) {
            let jit_chunk = resolve_jit_chunk(vm, cb);
            if jit_chunk.is_none() && !is_callable(vm, cb) {
                return Err(throw_error_kind(vm, "TypeError", "Array.prototype.filter callback is not a function"));
            }
            let len = vm.heap.arrays[aid].len();
            if len == 0 {
                return Ok(Value::from_obj_id(vm.heap.alloc_array(Vec::new())));
            }
            let mut out = Vec::with_capacity(len.min(16));

            let mut jit_fn = jit_chunk.and_then(|c| vm.jit_entries.get(c).copied().flatten());
            let mut i = 0usize;

            if jit_fn.is_none() {
                let mut checks_left = jit_chunk.map_or(0, |_| vm.jit_threshold.saturating_add(1));
                while i < len {
                    let Some(&elem) = vm.heap.arrays[aid].get(i) else {
                        i += 1;
                        continue;
                    };
                    if elem == Value::EMPTY {
                        i += 1;
                        continue;
                    }
                    let keep = vm.call_value(cb, this_arg, &[elem, Value::from_int(i as i32), this])?;
                    if vm.is_truthy(keep) {
                        out.push(elem);
                    }
                    i += 1;
                    if checks_left > 0 {
                        checks_left -= 1;
                        if let Some(c) = jit_chunk {
                            if let Some(f) = vm.jit_entries.get(c).copied().flatten() {
                                jit_fn = Some(f);
                                break;
                            }
                        }
                    }
                }
            }

            if let Some(f) = jit_fn {
                if i < len {
                    vm.pending_exception_bits = 0;
                    vm.sync_jit_ptrs();
                    let this_bits = this_arg.bits();
                    let mut call_args = [Value::UNDEFINED, Value::UNDEFINED, this];
                    vm.jit_depth += 1;
                    let mut err: Option<Value> = None;
                    while i < len {
                        let Some(&elem) = vm.heap.arrays[aid].get(i) else {
                            i += 1;
                            continue;
                        };
                        if elem == Value::EMPTY {
                            i += 1;
                            continue;
                        }
                        call_args[0] = elem;
                        call_args[1] = Value::from_int(i as i32);
                        let ret_bits = f(
                            vm as *mut Vm,
                            this_bits,
                            call_args.as_ptr() as *const u64,
                            3,
                        );
                        if ret_bits == JIT_EXCEPTION_BITS {
                            let e = Value::from_bits(vm.pending_exception_bits);
                            vm.pending_exception_bits = 0;
                            err = Some(e);
                            break;
                        }
                        let keep = Value::from_bits(ret_bits);
                        if keep == Value::TRUE || (keep != Value::FALSE && vm.is_truthy(keep)) {
                            out.push(elem);
                        }
                        i += 1;
                    }
                    vm.jit_depth -= 1;
                    if let Some(e) = err {
                        return Err(e);
                    }
                }
            }

            return Ok(Value::from_obj_id(vm.heap.alloc_array(out)));
        }
    }

    let o = box_primitive_obj(vm, this)?;
    let len = read_array_like_len(vm, o)?;
    if !is_callable(vm, cb) {
        return Err(throw_error_kind(vm, "TypeError", "Array.prototype.filter callback is not a function"));
    }
    let a = array_species_create(vm, o, 0)?;
    let mut to = 0u64;
    for i in 0..len {
        if has_array_like_elem(vm, o, i)? {
            let elem = get_array_like_elem(vm, o, i)?;
            let keep = vm.call_value(cb, this_arg, &[elem, Value::from_number(i as f64), o])?;
            if vm.is_truthy(keep) {
                create_data_property_or_throw(vm, a, to, elem)?;
                to += 1;
            }
        }
    }
    Ok(a)
}

fn arr_reduce(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    if let Some(aid) = fast_dense_array_ro(vm, this) {
        let len = vm.heap.arrays[aid].len();
        if !is_callable(vm, cb) {
            return Err(throw_error_kind(vm, "TypeError", "Array.prototype.reduce callback is not a function"));
        }
        let (mut acc, mut i) = if args.len() >= 2 {
            (args[1], 0usize)
        } else {
            let mut k = 0usize;
            let mut found = None;
            while k < len {
                let e = vm.heap.arrays[aid][k];
                k += 1;
                if e != Value::EMPTY {
                    found = Some(e);
                    break;
                }
            }
            match found {
                Some(v) => (v, k),
                None => return Err(throw_error_kind(vm, "TypeError", "Reduce of empty array with no initial value")),
            }
        };
        if i >= len {
            return Ok(acc);
        }

        let jit_chunk = resolve_jit_chunk(vm, cb);
        let mut jit_fn = jit_chunk.and_then(|c| vm.jit_entries.get(c).copied().flatten());

        if jit_fn.is_none() {
            let mut checks_left = jit_chunk.map_or(0, |_| vm.jit_threshold.saturating_add(1));
            while i < len {
                let Some(&elem) = vm.heap.arrays[aid].get(i) else {
                    i += 1;
                    continue;
                };
                if elem == Value::EMPTY {
                    i += 1;
                    continue;
                }
                acc = vm.call_value(cb, Value::UNDEFINED, &[acc, elem, Value::from_int(i as i32), this])?;
                i += 1;
                if checks_left > 0 {
                    checks_left -= 1;
                    if let Some(c) = jit_chunk {
                        if let Some(f) = vm.jit_entries.get(c).copied().flatten() {
                            jit_fn = Some(f);
                            break;
                        }
                    }
                }
            }
        }

        if let Some(f) = jit_fn {
            if i < len {
                vm.pending_exception_bits = 0;
                vm.sync_jit_ptrs();
                let undef_bits = Value::UNDEFINED.bits();
                let mut call_args = [Value::UNDEFINED, Value::UNDEFINED, Value::UNDEFINED, this];
                vm.jit_depth += 1;
                let mut err: Option<Value> = None;
                while i < len {
                    let Some(&elem) = vm.heap.arrays[aid].get(i) else {
                        i += 1;
                        continue;
                    };
                    if elem == Value::EMPTY {
                        i += 1;
                        continue;
                    }
                    call_args[0] = acc;
                    call_args[1] = elem;
                    call_args[2] = Value::from_int(i as i32);
                    let ret_bits = f(
                        vm as *mut Vm,
                        undef_bits,
                        call_args.as_ptr() as *const u64,
                        4,
                    );
                    if ret_bits == JIT_EXCEPTION_BITS {
                        let e = Value::from_bits(vm.pending_exception_bits);
                        vm.pending_exception_bits = 0;
                        err = Some(e);
                        break;
                    }
                    acc = Value::from_bits(ret_bits);
                    i += 1;
                }
                vm.jit_depth -= 1;
                if let Some(e) = err {
                    return Err(e);
                }
            }
        }

        return Ok(acc);
    }

    let o = box_primitive_obj(vm, this)?;
    let len = read_array_like_len(vm, o)?;
    if !is_callable(vm, cb) {
        return Err(throw_error_kind(vm, "TypeError", "Array.prototype.reduce callback is not a function"));
    }
    let (mut acc, mut k) = if args.len() >= 2 {
        (args[1], 0u64)
    } else {
        let mut idx = 0u64;
        let mut found = None;
        while idx < len {
            if has_array_like_elem(vm, o, idx)? {
                found = Some(get_array_like_elem(vm, o, idx)?);
                idx += 1;
                break;
            }
            idx += 1;
        }
        match found {
            Some(v) => (v, idx),
            None => return Err(throw_error_kind(vm, "TypeError", "Reduce of empty array with no initial value")),
        }
    };
    while k < len {
        if has_array_like_elem(vm, o, k)? {
            let elem = get_array_like_elem(vm, o, k)?;
            acc = vm.call_value(cb, Value::UNDEFINED, &[acc, elem, Value::from_number(k as f64), o])?;
        }
        k += 1;
    }
    Ok(acc)
}

fn arr_for_each(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    let this_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    if let Some(aid) = fast_dense_array_ro(vm, this) {
        let len = vm.heap.arrays[aid].len();
        if !is_callable(vm, cb) {
            return Err(throw_error_kind(vm, "TypeError", "Array.prototype.forEach callback is not a function"));
        }
        if len == 0 {
            return Ok(Value::UNDEFINED);
        }

        let jit_chunk = resolve_jit_chunk(vm, cb);
        let mut jit_fn = jit_chunk.and_then(|c| vm.jit_entries.get(c).copied().flatten());
        let mut i = 0usize;

        if jit_fn.is_none() {
            let mut checks_left = jit_chunk.map_or(0, |_| vm.jit_threshold.saturating_add(1));
            while i < len {
                let Some(&elem) = vm.heap.arrays[aid].get(i) else {
                    i += 1;
                    continue;
                };
                if elem == Value::EMPTY {
                    i += 1;
                    continue;
                }
                vm.call_value(cb, this_arg, &[elem, Value::from_int(i as i32), this])?;
                i += 1;
                if checks_left > 0 {
                    checks_left -= 1;
                    if let Some(c) = jit_chunk {
                        if let Some(f) = vm.jit_entries.get(c).copied().flatten() {
                            jit_fn = Some(f);
                            break;
                        }
                    }
                }
            }
        }

        if let Some(f) = jit_fn {
            if i < len {
                vm.pending_exception_bits = 0;
                vm.sync_jit_ptrs();
                let this_bits = this_arg.bits();
                let mut call_args = [Value::UNDEFINED, Value::UNDEFINED, this];
                while i < len {
                    let Some(&elem) = vm.heap.arrays[aid].get(i) else {
                        i += 1;
                        continue;
                    };
                    if elem == Value::EMPTY {
                        i += 1;
                        continue;
                    }
                    call_args[0] = elem;
                    call_args[1] = Value::from_int(i as i32);
                    call_jit_direct(vm, f, this_bits, &call_args)?;
                    i += 1;
                }
            }
        }

        return Ok(Value::UNDEFINED);
    }

    let o = box_primitive_obj(vm, this)?;
    let len = read_array_like_len(vm, o)?;
    if !is_callable(vm, cb) {
        return Err(throw_error_kind(vm, "TypeError", "Array.prototype.forEach callback is not a function"));
    }
    for i in 0..len {
        if has_array_like_elem(vm, o, i)? {
            let elem = get_array_like_elem(vm, o, i)?;
            vm.call_value(cb, this_arg, &[elem, Value::from_number(i as f64), o])?;
        }
    }
    Ok(Value::UNDEFINED)
}

fn arr_reduce_right(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    if let Some(aid) = fast_dense_array_ro(vm, this) {
        let len = vm.heap.arrays[aid].len();
        if !is_callable(vm, cb) {
            return Err(throw_error_kind(vm, "TypeError", "Array.prototype.reduceRight callback is not a function"));
        }
        let (mut acc, mut rem) = if args.len() >= 2 {
            (args[1], len)
        } else {
            let mut k = len;
            let mut found = None;
            while k > 0 {
                k -= 1;
                let e = vm.heap.arrays[aid][k];
                if e != Value::EMPTY {
                    found = Some(e);
                    break;
                }
            }
            match found {
                Some(v) => (v, k),
                None => return Err(throw_error_kind(vm, "TypeError", "Reduce of empty array with no initial value")),
            }
        };
        while rem > 0 {
            rem -= 1;
            let Some(&elem) = vm.heap.arrays[aid].get(rem) else {
                continue;
            };
            if elem == Value::EMPTY {
                continue;
            }
            acc = vm.call_value(cb, Value::UNDEFINED, &[acc, elem, Value::from_int(rem as i32), this])?;
        }
        return Ok(acc);
    }

    let o = box_primitive_obj(vm, this)?;
    let len = read_array_like_len(vm, o)?;
    if !is_callable(vm, cb) {
        return Err(throw_error_kind(vm, "TypeError", "Array.prototype.reduceRight callback is not a function"));
    }
    let (mut acc, mut rem) = if args.len() >= 2 {
        (args[1], len)
    } else {
        let mut k = len;
        let mut found = None;
        while k > 0 {
            k -= 1;
            if has_array_like_elem(vm, o, k)? {
                found = Some(get_array_like_elem(vm, o, k)?);
                break;
            }
        }
        match found {
            Some(v) => (v, k),
            None => return Err(throw_error_kind(vm, "TypeError", "Reduce of empty array with no initial value")),
        }
    };
    while rem > 0 {
        rem -= 1;
        if has_array_like_elem(vm, o, rem)? {
            let elem = get_array_like_elem(vm, o, rem)?;
            acc = vm.call_value(cb, Value::UNDEFINED, &[acc, elem, Value::from_number(rem as f64), o])?;
        }
    }
    Ok(acc)
}

fn arr_find(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    let this_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    if let Some(aid) = fast_dense_array_ro(vm, this) {
        let len = vm.heap.arrays[aid].len();
        if !is_callable(vm, cb) {
            return Err(throw_error_kind(vm, "TypeError", "Array.prototype.find predicate is not a function"));
        }
        if len == 0 {
            return Ok(Value::UNDEFINED);
        }

        let jit_chunk = resolve_jit_chunk(vm, cb);
        let mut jit_fn = jit_chunk.and_then(|c| vm.jit_entries.get(c).copied().flatten());
        let mut i = 0usize;

        if jit_fn.is_none() {
            let mut checks_left = jit_chunk.map_or(0, |_| vm.jit_threshold.saturating_add(1));
            while i < len {
                let raw = vm.heap.arrays[aid].get(i).copied().unwrap_or(Value::UNDEFINED);
                let elem = if raw == Value::EMPTY { Value::UNDEFINED } else { raw };
                let ok = vm.call_value(cb, this_arg, &[elem, Value::from_int(i as i32), this])?;
                if vm.is_truthy(ok) {
                    return Ok(elem);
                }
                i += 1;
                if checks_left > 0 {
                    checks_left -= 1;
                    if let Some(c) = jit_chunk {
                        if let Some(f) = vm.jit_entries.get(c).copied().flatten() {
                            jit_fn = Some(f);
                            break;
                        }
                    }
                }
            }
        }

        if let Some(f) = jit_fn {
            if i < len {
                vm.pending_exception_bits = 0;
                vm.sync_jit_ptrs();
                let this_bits = this_arg.bits();
                let mut call_args = [Value::UNDEFINED, Value::UNDEFINED, this];
                while i < len {
                    let raw = vm.heap.arrays[aid].get(i).copied().unwrap_or(Value::UNDEFINED);
                    let elem = if raw == Value::EMPTY { Value::UNDEFINED } else { raw };
                    call_args[0] = elem;
                    call_args[1] = Value::from_int(i as i32);
                    let ok = call_jit_direct(vm, f, this_bits, &call_args)?;
                    if vm.is_truthy(ok) {
                        return Ok(elem);
                    }
                    i += 1;
                }
            }
        }

        return Ok(Value::UNDEFINED);
    }

    let o = box_primitive_obj(vm, this)?;
    let len = read_array_like_len(vm, o)?;
    if !is_callable(vm, cb) {
        return Err(throw_error_kind(vm, "TypeError", "Array.prototype.find predicate is not a function"));
    }
    for i in 0..len {
        let elem = get_array_like_elem(vm, o, i)?;
        let ok = vm.call_value(cb, this_arg, &[elem, Value::from_number(i as f64), o])?;
        if vm.is_truthy(ok) {
            return Ok(elem);
        }
    }
    Ok(Value::UNDEFINED)
}

fn arr_find_index(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    let this_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    if let Some(aid) = fast_dense_array_ro(vm, this) {
        let len = vm.heap.arrays[aid].len();
        if !is_callable(vm, cb) {
            return Err(throw_error_kind(vm, "TypeError", "Array.prototype.findIndex predicate is not a function"));
        }
        if len == 0 {
            return Ok(Value::from_int(-1));
        }

        let jit_chunk = resolve_jit_chunk(vm, cb);
        let mut jit_fn = jit_chunk.and_then(|c| vm.jit_entries.get(c).copied().flatten());
        let mut i = 0usize;

        if jit_fn.is_none() {
            let mut checks_left = jit_chunk.map_or(0, |_| vm.jit_threshold.saturating_add(1));
            while i < len {
                let raw = vm.heap.arrays[aid].get(i).copied().unwrap_or(Value::UNDEFINED);
                let elem = if raw == Value::EMPTY { Value::UNDEFINED } else { raw };
                let ok = vm.call_value(cb, this_arg, &[elem, Value::from_int(i as i32), this])?;
                if vm.is_truthy(ok) {
                    return Ok(Value::from_int(i as i32));
                }
                i += 1;
                if checks_left > 0 {
                    checks_left -= 1;
                    if let Some(c) = jit_chunk {
                        if let Some(f) = vm.jit_entries.get(c).copied().flatten() {
                            jit_fn = Some(f);
                            break;
                        }
                    }
                }
            }
        }

        if let Some(f) = jit_fn {
            if i < len {
                vm.pending_exception_bits = 0;
                vm.sync_jit_ptrs();
                let this_bits = this_arg.bits();
                let mut call_args = [Value::UNDEFINED, Value::UNDEFINED, this];
                while i < len {
                    let raw = vm.heap.arrays[aid].get(i).copied().unwrap_or(Value::UNDEFINED);
                    let elem = if raw == Value::EMPTY { Value::UNDEFINED } else { raw };
                    call_args[0] = elem;
                    call_args[1] = Value::from_int(i as i32);
                    let ok = call_jit_direct(vm, f, this_bits, &call_args)?;
                    if vm.is_truthy(ok) {
                        return Ok(Value::from_int(i as i32));
                    }
                    i += 1;
                }
            }
        }

        return Ok(Value::from_int(-1));
    }

    let o = box_primitive_obj(vm, this)?;
    let len = read_array_like_len(vm, o)?;
    if !is_callable(vm, cb) {
        return Err(throw_error_kind(vm, "TypeError", "Array.prototype.findIndex predicate is not a function"));
    }
    for i in 0..len {
        let elem = get_array_like_elem(vm, o, i)?;
        let ok = vm.call_value(cb, this_arg, &[elem, Value::from_number(i as f64), o])?;
        if vm.is_truthy(ok) {
            return Ok(Value::from_number(i as f64));
        }
    }
    Ok(Value::from_int(-1))
}

fn arr_find_last(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    let this_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    if let Some(aid) = fast_dense_array_ro(vm, this) {
        let len = vm.heap.arrays[aid].len();
        if !is_callable(vm, cb) {
            return Err(throw_error_kind(vm, "TypeError", "Array.prototype.findLast predicate is not a function"));
        }
        if len == 0 {
            return Ok(Value::UNDEFINED);
        }

        let jit_chunk = resolve_jit_chunk(vm, cb);
        let mut jit_fn = jit_chunk.and_then(|c| vm.jit_entries.get(c).copied().flatten());
        let mut rem = len;

        if jit_fn.is_none() {
            let mut checks_left = jit_chunk.map_or(0, |_| vm.jit_threshold.saturating_add(1));
            while rem > 0 {
                let i = rem - 1;
                let raw = vm.heap.arrays[aid].get(i).copied().unwrap_or(Value::UNDEFINED);
                let elem = if raw == Value::EMPTY { Value::UNDEFINED } else { raw };
                let ok = vm.call_value(cb, this_arg, &[elem, Value::from_int(i as i32), this])?;
                if vm.is_truthy(ok) {
                    return Ok(elem);
                }
                rem -= 1;
                if checks_left > 0 {
                    checks_left -= 1;
                    if let Some(c) = jit_chunk {
                        if let Some(f) = vm.jit_entries.get(c).copied().flatten() {
                            jit_fn = Some(f);
                            break;
                        }
                    }
                }
            }
        }

        if let Some(f) = jit_fn {
            if rem > 0 {
                vm.pending_exception_bits = 0;
                vm.sync_jit_ptrs();
                let this_bits = this_arg.bits();
                let mut call_args = [Value::UNDEFINED, Value::UNDEFINED, this];
                while rem > 0 {
                    let i = rem - 1;
                    let raw = vm.heap.arrays[aid].get(i).copied().unwrap_or(Value::UNDEFINED);
                    let elem = if raw == Value::EMPTY { Value::UNDEFINED } else { raw };
                    call_args[0] = elem;
                    call_args[1] = Value::from_int(i as i32);
                    let ok = call_jit_direct(vm, f, this_bits, &call_args)?;
                    if vm.is_truthy(ok) {
                        return Ok(elem);
                    }
                    rem -= 1;
                }
            }
        }

        return Ok(Value::UNDEFINED);
    }

    let o = box_primitive_obj(vm, this)?;
    let len = read_array_like_len(vm, o)?;
    if !is_callable(vm, cb) {
        return Err(throw_error_kind(vm, "TypeError", "Array.prototype.findLast predicate is not a function"));
    }
    for i in (0..len).rev() {
        let elem = get_array_like_elem(vm, o, i)?;
        let ok = vm.call_value(cb, this_arg, &[elem, Value::from_number(i as f64), o])?;
        if vm.is_truthy(ok) {
            return Ok(elem);
        }
    }
    Ok(Value::UNDEFINED)
}

fn arr_find_last_index(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    let this_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    if let Some(aid) = fast_dense_array_ro(vm, this) {
        let len = vm.heap.arrays[aid].len();
        if !is_callable(vm, cb) {
            return Err(throw_error_kind(vm, "TypeError", "Array.prototype.findLastIndex predicate is not a function"));
        }
        if len == 0 {
            return Ok(Value::from_int(-1));
        }

        let jit_chunk = resolve_jit_chunk(vm, cb);
        let mut jit_fn = jit_chunk.and_then(|c| vm.jit_entries.get(c).copied().flatten());
        let mut rem = len;

        if jit_fn.is_none() {
            let mut checks_left = jit_chunk.map_or(0, |_| vm.jit_threshold.saturating_add(1));
            while rem > 0 {
                let i = rem - 1;
                let raw = vm.heap.arrays[aid].get(i).copied().unwrap_or(Value::UNDEFINED);
                let elem = if raw == Value::EMPTY { Value::UNDEFINED } else { raw };
                let ok = vm.call_value(cb, this_arg, &[elem, Value::from_int(i as i32), this])?;
                if vm.is_truthy(ok) {
                    return Ok(Value::from_int(i as i32));
                }
                rem -= 1;
                if checks_left > 0 {
                    checks_left -= 1;
                    if let Some(c) = jit_chunk {
                        if let Some(f) = vm.jit_entries.get(c).copied().flatten() {
                            jit_fn = Some(f);
                            break;
                        }
                    }
                }
            }
        }

        if let Some(f) = jit_fn {
            if rem > 0 {
                vm.pending_exception_bits = 0;
                vm.sync_jit_ptrs();
                let this_bits = this_arg.bits();
                let mut call_args = [Value::UNDEFINED, Value::UNDEFINED, this];
                while rem > 0 {
                    let i = rem - 1;
                    let raw = vm.heap.arrays[aid].get(i).copied().unwrap_or(Value::UNDEFINED);
                    let elem = if raw == Value::EMPTY { Value::UNDEFINED } else { raw };
                    call_args[0] = elem;
                    call_args[1] = Value::from_int(i as i32);
                    let ok = call_jit_direct(vm, f, this_bits, &call_args)?;
                    if vm.is_truthy(ok) {
                        return Ok(Value::from_int(i as i32));
                    }
                    rem -= 1;
                }
            }
        }

        return Ok(Value::from_int(-1));
    }

    let o = box_primitive_obj(vm, this)?;
    let len = read_array_like_len(vm, o)?;
    if !is_callable(vm, cb) {
        return Err(throw_error_kind(vm, "TypeError", "Array.prototype.findLastIndex predicate is not a function"));
    }
    for i in (0..len).rev() {
        let elem = get_array_like_elem(vm, o, i)?;
        let ok = vm.call_value(cb, this_arg, &[elem, Value::from_number(i as f64), o])?;
        if vm.is_truthy(ok) {
            return Ok(Value::from_number(i as f64));
        }
    }
    Ok(Value::from_int(-1))
}

fn arr_some(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    let this_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    if let Some(aid) = fast_dense_array_ro(vm, this) {
        let len = vm.heap.arrays[aid].len();
        if !is_callable(vm, cb) {
            return Err(throw_error_kind(vm, "TypeError", "Array.prototype.some callback is not a function"));
        }
        if len == 0 {
            return Ok(Value::FALSE);
        }

        let jit_chunk = resolve_jit_chunk(vm, cb);
        let mut jit_fn = jit_chunk.and_then(|c| vm.jit_entries.get(c).copied().flatten());
        let mut i = 0usize;

        if jit_fn.is_none() {
            let mut checks_left = jit_chunk.map_or(0, |_| vm.jit_threshold.saturating_add(1));
            while i < len {
                let Some(&elem) = vm.heap.arrays[aid].get(i) else {
                    i += 1;
                    continue;
                };
                if elem == Value::EMPTY {
                    i += 1;
                    continue;
                }
                let ok = vm.call_value(cb, this_arg, &[elem, Value::from_int(i as i32), this])?;
                if vm.is_truthy(ok) {
                    return Ok(Value::TRUE);
                }
                i += 1;
                if checks_left > 0 {
                    checks_left -= 1;
                    if let Some(c) = jit_chunk {
                        if let Some(f) = vm.jit_entries.get(c).copied().flatten() {
                            jit_fn = Some(f);
                            break;
                        }
                    }
                }
            }
        }

        if let Some(f) = jit_fn {
            if i < len {
                vm.pending_exception_bits = 0;
                vm.sync_jit_ptrs();
                let this_bits = this_arg.bits();
                let mut call_args = [Value::UNDEFINED, Value::UNDEFINED, this];
                while i < len {
                    let Some(&elem) = vm.heap.arrays[aid].get(i) else {
                        i += 1;
                        continue;
                    };
                    if elem == Value::EMPTY {
                        i += 1;
                        continue;
                    }
                    call_args[0] = elem;
                    call_args[1] = Value::from_int(i as i32);
                    let ok = call_jit_direct(vm, f, this_bits, &call_args)?;
                    if vm.is_truthy(ok) {
                        return Ok(Value::TRUE);
                    }
                    i += 1;
                }
            }
        }

        return Ok(Value::FALSE);
    }

    let o = box_primitive_obj(vm, this)?;
    let len = read_array_like_len(vm, o)?;
    if !is_callable(vm, cb) {
        return Err(throw_error_kind(vm, "TypeError", "Array.prototype.some callback is not a function"));
    }
    for i in 0..len {
        if has_array_like_elem(vm, o, i)? {
            let elem = get_array_like_elem(vm, o, i)?;
            let ok = vm.call_value(cb, this_arg, &[elem, Value::from_number(i as f64), o])?;
            if vm.is_truthy(ok) {
                return Ok(Value::TRUE);
            }
        }
    }
    Ok(Value::FALSE)
}

fn arr_every(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    let this_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    if let Some(aid) = fast_dense_array_ro(vm, this) {
        let len = vm.heap.arrays[aid].len();
        if !is_callable(vm, cb) {
            return Err(throw_error_kind(vm, "TypeError", "Array.prototype.every callback is not a function"));
        }
        if len == 0 {
            return Ok(Value::TRUE);
        }

        let jit_chunk = resolve_jit_chunk(vm, cb);
        let mut jit_fn = jit_chunk.and_then(|c| vm.jit_entries.get(c).copied().flatten());
        let mut i = 0usize;

        if jit_fn.is_none() {
            let mut checks_left = jit_chunk.map_or(0, |_| vm.jit_threshold.saturating_add(1));
            while i < len {
                let Some(&elem) = vm.heap.arrays[aid].get(i) else {
                    i += 1;
                    continue;
                };
                if elem == Value::EMPTY {
                    i += 1;
                    continue;
                }
                let ok = vm.call_value(cb, this_arg, &[elem, Value::from_int(i as i32), this])?;
                if !vm.is_truthy(ok) {
                    return Ok(Value::FALSE);
                }
                i += 1;
                if checks_left > 0 {
                    checks_left -= 1;
                    if let Some(c) = jit_chunk {
                        if let Some(f) = vm.jit_entries.get(c).copied().flatten() {
                            jit_fn = Some(f);
                            break;
                        }
                    }
                }
            }
        }

        if let Some(f) = jit_fn {
            if i < len {
                vm.pending_exception_bits = 0;
                vm.sync_jit_ptrs();
                let this_bits = this_arg.bits();
                let mut call_args = [Value::UNDEFINED, Value::UNDEFINED, this];
                while i < len {
                    let Some(&elem) = vm.heap.arrays[aid].get(i) else {
                        i += 1;
                        continue;
                    };
                    if elem == Value::EMPTY {
                        i += 1;
                        continue;
                    }
                    call_args[0] = elem;
                    call_args[1] = Value::from_int(i as i32);
                    let ok = call_jit_direct(vm, f, this_bits, &call_args)?;
                    if !vm.is_truthy(ok) {
                        return Ok(Value::FALSE);
                    }
                    i += 1;
                }
            }
        }

        return Ok(Value::TRUE);
    }

    let o = box_primitive_obj(vm, this)?;
    let len = read_array_like_len(vm, o)?;
    if !is_callable(vm, cb) {
        return Err(throw_error_kind(vm, "TypeError", "Array.prototype.every callback is not a function"));
    }
    for i in 0..len {
        if has_array_like_elem(vm, o, i)? {
            let elem = get_array_like_elem(vm, o, i)?;
            let ok = vm.call_value(cb, this_arg, &[elem, Value::from_number(i as f64), o])?;
            if !vm.is_truthy(ok) {
                return Ok(Value::FALSE);
            }
        }
    }
    Ok(Value::TRUE)
}

#[inline]
fn same_value_zero(vm: &Vm, a: Value, b: Value) -> bool {
    vm.strict_eq(a, b)
        || (a.as_f64().is_some_and(f64::is_nan) && b.as_f64().is_some_and(f64::is_nan))
}

fn arr_includes(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let needle = args.first().copied().unwrap_or(Value::UNDEFINED);
    if let Some(aid) = fast_dense_array_ro(vm, this) {
        let len = vm.heap.arrays[aid].len() as u64;
        if len == 0 {
            return Ok(Value::FALSE);
        }
        let n = match args.get(1).copied() {
            Some(v) => to_integer_or_infinity(vm, v)?,
            None => 0.0,
        };
        if n == f64::INFINITY {
            return Ok(Value::FALSE);
        }
        let k = if n == f64::NEG_INFINITY {
            0usize
        } else if n < 0.0 {
            ((len as f64) + n).max(0.0) as usize
        } else {
            (n as usize).min(len as usize)
        };
        let arr = &vm.heap.arrays[aid];
        for &raw in &arr[k..] {
            let e = if raw == Value::EMPTY { Value::UNDEFINED } else { raw };
            if same_value_zero(vm, e, needle) {
                return Ok(Value::TRUE);
            }
        }
        return Ok(Value::FALSE);
    }

    let o = box_primitive_obj(vm, this)?;
    let len = read_array_like_len(vm, o)?;
    if len == 0 {
        return Ok(Value::FALSE);
    }
    let n = match args.get(1).copied() {
        Some(v) => to_integer_or_infinity(vm, v)?,
        None => 0.0,
    };
    if n == f64::INFINITY {
        return Ok(Value::FALSE);
    }
    let start = if n == f64::NEG_INFINITY {
        0u64
    } else if n < 0.0 {
        ((len as f64) + n).max(0.0) as u64
    } else {
        (n as u64).min(len)
    };
    for k in start..len {
        let e = get_array_like_elem(vm, o, k)?;
        if same_value_zero(vm, e, needle) {
            return Ok(Value::TRUE);
        }
    }
    Ok(Value::FALSE)
}

fn arr_index_of(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let needle = args.first().copied().unwrap_or(Value::UNDEFINED);
    if let Some(aid) = fast_dense_array_ro(vm, this) {
        let len = vm.heap.arrays[aid].len() as u64;
        if len == 0 {
            return Ok(Value::from_int(-1));
        }
        let n = match args.get(1).copied() {
            Some(v) => to_integer_or_infinity(vm, v)?,
            None => 0.0,
        };
        if n >= len as f64 {
            return Ok(Value::from_int(-1));
        }
        let start = if n < 0.0 {
            ((len as f64) + n).max(0.0) as usize
        } else {
            n as usize
        };
        let arr = &vm.heap.arrays[aid];
        for (i, &e) in arr.iter().enumerate().skip(start) {
            if e != Value::EMPTY && vm.strict_eq(e, needle) {
                return Ok(Value::from_int(i as i32));
            }
        }
        return Ok(Value::from_int(-1));
    }

    let o = box_primitive_obj(vm, this)?;
    let len = read_array_like_len(vm, o)?;
    if len == 0 {
        return Ok(Value::from_int(-1));
    }
    let n = match args.get(1).copied() {
        Some(v) => to_integer_or_infinity(vm, v)?,
        None => 0.0,
    };
    if n >= len as f64 {
        return Ok(Value::from_int(-1));
    }
    let start = if n < 0.0 {
        ((len as f64) + n).max(0.0) as u64
    } else {
        n as u64
    };
    for k in start..len {
        if has_array_like_elem(vm, o, k)? {
            let e = get_array_like_elem(vm, o, k)?;
            if vm.strict_eq(e, needle) {
                return Ok(Value::from_number(k as f64));
            }
        }
    }
    Ok(Value::from_int(-1))
}

fn arr_last_index_of(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let needle = args.first().copied().unwrap_or(Value::UNDEFINED);
    if let Some(aid) = fast_dense_array_ro(vm, this) {
        let len = vm.heap.arrays[aid].len() as u64;
        if len == 0 {
            return Ok(Value::from_int(-1));
        }
        let n = if args.len() >= 2 {
            to_integer_or_infinity(vm, args[1])?
        } else {
            (len - 1) as f64
        };
        if n == f64::NEG_INFINITY {
            return Ok(Value::from_int(-1));
        }
        let k = if n >= 0.0 {
            n.min((len - 1) as f64)
        } else {
            (len as f64) + n
        };
        if k < 0.0 {
            return Ok(Value::from_int(-1));
        }
        let ku = k as usize;
        if ku < vm.heap.arrays[aid].len() {
            let arr = &vm.heap.arrays[aid];
            for i in (0..=ku).rev() {
                let e = arr[i];
                if e != Value::EMPTY && vm.strict_eq(e, needle) {
                    return Ok(Value::from_int(i as i32));
                }
            }
            return Ok(Value::from_int(-1));
        }
        // Array shrank during `fromIndex` coercion: fall back to ES spec prototype-aware `HasProperty`!
        let mut idx = k as u64;
        loop {
            if has_array_like_elem(vm, this, idx)? {
                let e = get_array_like_elem(vm, this, idx)?;
                if vm.strict_eq(e, needle) {
                    return Ok(Value::from_number(idx as f64));
                }
            }
            if idx == 0 {
                break;
            }
            idx -= 1;
        }
        return Ok(Value::from_int(-1));
    }

    let o = box_primitive_obj(vm, this)?;
    let len = read_array_like_len(vm, o)?;
    if len == 0 {
        return Ok(Value::from_int(-1));
    }
    let n = if args.len() >= 2 {
        to_integer_or_infinity(vm, args[1])?
    } else {
        (len - 1) as f64
    };
    if n == f64::NEG_INFINITY {
        return Ok(Value::from_int(-1));
    }
    let k = if n >= 0.0 {
        n.min((len - 1) as f64)
    } else {
        (len as f64) + n
    };
    if k < 0.0 {
        return Ok(Value::from_int(-1));
    }
    for i in (0..=(k as u64)).rev() {
        if has_array_like_elem(vm, o, i)? {
            let e = get_array_like_elem(vm, o, i)?;
            if vm.strict_eq(e, needle) {
                return Ok(Value::from_number(i as f64));
            }
        }
    }
    Ok(Value::from_int(-1))
}

fn arr_slice(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if is_default_array_species(vm, this) {
        if let Some(aid) = fast_dense_array_ro(vm, this) {
            let len = vm.heap.arrays[aid].len() as u64;
            let start = match args.first().copied() {
                Some(v) if !v.is_undefined() => to_relative_index_checked(vm, v, len)? as usize,
                _ => 0,
            };
            let end = match args.get(1).copied() {
                Some(v) if !v.is_undefined() => to_relative_index_checked(vm, v, len)? as usize,
                _ => len as usize,
            };
            if is_default_array_species(vm, this)
                && end <= vm.heap.arrays[aid].len()
                && start <= end
            {
                let slice = if start < end {
                    vm.heap.arrays[aid][start..end].to_vec()
                } else {
                    Vec::new()
                };
                return Ok(Value::from_obj_id(vm.heap.alloc_array(slice)));
            }
        }
    }

    let o = box_primitive_obj(vm, this)?;
    let len = read_array_like_len(vm, o)?;
    let start = match args.first().copied() {
        Some(v) if !v.is_undefined() => to_relative_index_checked(vm, v, len)?,
        _ => 0,
    };
    let end = match args.get(1).copied() {
        Some(v) if !v.is_undefined() => to_relative_index_checked(vm, v, len)?,
        _ => len,
    };
    let count = end.saturating_sub(start);
    let a = array_species_create(vm, o, count)?;
    let mut n = 0u64;
    for k in start..end {
        if has_array_like_elem(vm, o, k)? {
            let v = get_array_like_elem(vm, o, k)?;
            create_data_property_or_throw(vm, a, n, v)?;
        }
        n += 1;
    }
    set_array_like_len(vm, a, n)?;
    Ok(a)
}

fn arr_splice(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if is_default_array_species(vm, this) {
        if let Some(aid) = fast_dense_array_id(vm, this) {
            let len = vm.heap.arrays[aid].len() as u64;
            let start = match args.first().copied() {
                Some(v) => to_relative_index_checked(vm, v, len)? as usize,
                None => 0,
            };
            let delete_count = if args.is_empty() {
                0usize
            } else if args.len() == 1 {
                (len as usize) - start
            } else {
                let dc = to_integer_or_infinity(vm, args[1])?;
                if dc <= 0.0 {
                    0
                } else if dc == f64::INFINITY {
                    (len as usize) - start
                } else {
                    (dc as usize).min((len as usize) - start)
                }
            };
            if is_default_array_species(vm, this)
                && fast_dense_array_id(vm, this) == Some(aid)
                && start + delete_count <= vm.heap.arrays[aid].len()
            {
                let insert = if args.len() > 2 { &args[2..] } else { &[] };
                let removed: Vec<Value> = vm.heap.arrays[aid]
                    .splice(start..start + delete_count, insert.iter().copied())
                    .collect();
                vm.heap.sync_array_header(aid);
                return Ok(Value::from_obj_id(vm.heap.alloc_array(removed)));
            }
        }
    }

    let o = box_primitive_obj(vm, this)?;
    let len = read_array_like_len(vm, o)?;
    let actual_start = match args.first().copied() {
        Some(v) => to_relative_index_checked(vm, v, len)?,
        None => 0,
    };
    let insert = if args.len() > 2 { &args[2..] } else { &[] };
    let insert_count = insert.len() as u64;
    let actual_delete_count = if args.is_empty() {
        0u64
    } else if args.len() == 1 {
        len - actual_start
    } else {
        let dc = to_integer_or_infinity(vm, args[1])?;
        if dc <= 0.0 {
            0
        } else if dc == f64::INFINITY {
            len - actual_start
        } else {
            (dc as u64).min(len - actual_start)
        }
    };
    if len - actual_delete_count + insert_count > 9_007_199_254_740_991 {
        return Err(throw_error_kind(vm, "TypeError", "Array length exceeds 2^53 - 1"));
    }
    let a = array_species_create(vm, o, actual_delete_count)?;
    for k in 0..actual_delete_count {
        let from = actual_start + k;
        if has_array_like_elem(vm, o, from)? {
            let v = get_array_like_elem(vm, o, from)?;
            create_data_property_or_throw(vm, a, k, v)?;
        }
    }
    set_array_like_len(vm, a, actual_delete_count)?;
    if insert_count < actual_delete_count {
        for k in actual_start..(len - actual_delete_count) {
            let from = k + actual_delete_count;
            let to = k + insert_count;
            if has_array_like_elem(vm, o, from)? {
                let v = get_array_like_elem(vm, o, from)?;
                set_array_like_elem(vm, o, to, v)?;
            } else {
                delete_array_like_elem(vm, o, to)?;
            }
        }
        for k in ((len - actual_delete_count + insert_count)..len).rev() {
            delete_array_like_elem(vm, o, k)?;
        }
    } else if insert_count > actual_delete_count {
        for k in (actual_start..(len - actual_delete_count)).rev() {
            let from = k + actual_delete_count;
            let to = k + insert_count;
            if has_array_like_elem(vm, o, from)? {
                let v = get_array_like_elem(vm, o, from)?;
                set_array_like_elem(vm, o, to, v)?;
            } else {
                delete_array_like_elem(vm, o, to)?;
            }
        }
    }
    for (i, &val) in insert.iter().enumerate() {
        set_array_like_elem(vm, o, actual_start + i as u64, val)?;
    }
    set_array_like_len(vm, o, len - actual_delete_count + insert_count)?;
    Ok(a)
}

fn is_concat_spreadable(vm: &mut Vm, val: Value) -> Result<bool, Value> {
    if !val.is_obj() {
        return Ok(false);
    }
    let spreadable = get_sym_prop_val(vm, val, SYM_IS_CONCAT_SPREADABLE)?;
    if !spreadable.is_undefined() {
        return Ok(vm.is_truthy(spreadable));
    }
    Ok(is_real_array(vm, val))
}

fn arr_concat(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    // Fast path when `this` and all array args are plain dense arrays with default species & no `isConcatSpreadable`
    if is_default_array_species(vm, this) {
        if let Some(aid) = fast_dense_array_ro(vm, this) {
            let sym_atom = sym_key_atom(vm, SYM_IS_CONCAT_SPREADABLE);
            if vm.heap.get_prop_chain(this.as_obj_id().unwrap(), sym_atom).is_none()
                && args.iter().all(|&a| {
                    !a.is_obj()
                        || (fast_dense_array_ro(vm, a).is_some()
                            && vm.heap.get_prop_chain(a.as_obj_id().unwrap(), sym_atom).is_none())
                })
            {
                let mut out = vm.heap.arrays[aid].clone();
                for &a in args {
                    if let Some(a_aid) = fast_dense_array_ro(vm, a) {
                        out.extend_from_slice(&vm.heap.arrays[a_aid]);
                    } else {
                        out.push(a);
                    }
                }
                return Ok(Value::from_obj_id(vm.heap.alloc_array(out)));
            }
        }
    }

    let o = box_primitive_obj(vm, this)?;
    let a = array_species_create(vm, o, 0)?;
    let mut n = 0u64;
    let push_item = |vm: &mut Vm, item: Value, a: Value, n: &mut u64| -> Result<(), Value> {
        if is_concat_spreadable(vm, item)? {
            let len = read_array_like_len(vm, item)?;
            if *n + len > 9_007_199_254_740_991 {
                return Err(throw_error_kind(vm, "TypeError", "Array length exceeds 2^53 - 1"));
            }
            if len > MAX_DENSE_ARRAY_LEN as u64 {
                // Sparse huge-length object: visit only actually present numeric indices `< len`
                // in ascending order (avoids O(2^53) timeout while remaining spec-exact).
                let mut present: Vec<u64> = Vec::new();
                if let Some(ioid) = item.as_obj_id() {
                    let mut cur = ioid;
                    let mut depth = 0;
                    while cur != INVALID_OBJ && depth < 64 {
                        let co = vm.heap.objects[cur as usize];
                        if co.kind == ObjKind::Array && (co.flags & FLAG_IS_ITERATOR) == 0 {
                            let arr = &vm.heap.arrays[co.extra as usize];
                            for (i, &ev) in arr.iter().enumerate() {
                                if (i as u64) < len && ev != Value::EMPTY {
                                    present.push(i as u64);
                                }
                            }
                        }
                        for &atom in &vm.heap.shapes.get(co.shape).prop_order {
                            let s = vm.interner.resolve(atom);
                            if !is_internal_key(s) {
                                if let Ok(k) = s.parse::<u64>() {
                                    if k < len && k.to_string() == s {
                                        present.push(k);
                                    }
                                }
                            }
                        }
                        if !vm.heap.accessors.is_empty() {
                            for &(ao, atom) in vm.heap.accessors.keys() {
                                if ao == cur {
                                    let s = vm.interner.resolve(atom);
                                    if !is_internal_key(s) {
                                        if let Ok(k) = s.parse::<u64>() {
                                            if k < len && k.to_string() == s {
                                                present.push(k);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        cur = vm.heap.get_proto(cur);
                        depth += 1;
                    }
                }
                present.sort_unstable();
                present.dedup();
                let base_n = *n;
                for k in present {
                    if has_array_like_elem(vm, item, k)? {
                        let v = get_array_like_elem(vm, item, k)?;
                        create_data_property_or_throw(vm, a, base_n + k, v)?;
                    }
                }
                *n = base_n + len;
            } else {
                for k in 0..len {
                    if has_array_like_elem(vm, item, k)? {
                        let v = get_array_like_elem(vm, item, k)?;
                        create_data_property_or_throw(vm, a, *n, v)?;
                    }
                    *n += 1;
                }
            }
        } else {
            if *n >= 9_007_199_254_740_991 {
                return Err(throw_error_kind(vm, "TypeError", "Array length exceeds 2^53 - 1"));
            }
            create_data_property_or_throw(vm, a, *n, item)?;
            *n += 1;
        }
        Ok(())
    };
    push_item(vm, o, a, &mut n)?;
    for &arg in args {
        push_item(vm, arg, a, &mut n)?;
    }
    set_array_like_len(vm, a, n)?;
    Ok(a)
}

fn arr_join(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if let Some(aid) = fast_dense_array_ro(vm, this) {
        let sep_arg = args.first().copied();
        let sep_fast: Option<Option<u32>> = match sep_arg {
            None => Some(None),
            Some(v) if v.is_undefined() => Some(None),
            Some(v) if v.is_str() => Some(Some(v.as_str_id().unwrap())),
            _ => None,
        };
        if let Some(sep_sid) = sep_fast {
            let arr = &vm.heap.arrays[aid];
            let len = arr.len();
            if len == 0 {
                return Ok(Value::from_str_id(0));
            }
            if len == 1 {
                let e = arr[0];
                if e.is_str() {
                    return Ok(e);
                }
                if e.is_nullish() || e == Value::EMPTY || e == this {
                    return Ok(Value::from_str_id(0));
                }
            }
            let sep_bytes: &[u8] = match sep_sid {
                None => b",",
                Some(sid) => vm.heap.str_ref(sid).as_bytes(),
            };
            // Pre-scan for side-effect-free primitives (strings/nullish/empty/ints/bools):
            // computes exact or tight capacity and avoids cloning `elems` or any element string!
            let mut all_simple = true;
            let mut all_str_or_empty = true;
            let mut total_len = sep_bytes.len().saturating_mul(len - 1);
            for &e in arr {
                if let Some(sid) = e.as_str_id() {
                    total_len = total_len.saturating_add(vm.heap.str_ref(sid).len());
                } else if e.is_nullish() || e == Value::EMPTY || e == this {
                    // contributes 0 bytes
                } else if e.is_int() {
                    all_str_or_empty = false;
                    total_len = total_len.saturating_add(11);
                } else if e.is_bool() {
                    all_str_or_empty = false;
                    total_len = total_len.saturating_add(5);
                } else {
                    all_simple = false;
                    break;
                }
            }
            if all_simple {
                if total_len == 0 {
                    return Ok(Value::from_str_id(0));
                }
                let sep_len = sep_bytes.len();
                if all_str_or_empty {
                    if total_len <= 32 {
                        let mut stack_buf = MaybeUninit::<[u8; 32]>::uninit();
                        let dst = stack_buf.as_mut_ptr() as *mut u8;
                        let mut pos = 0usize;
                        unsafe {
                            for (i, &e) in arr.iter().enumerate() {
                                if i > 0 && sep_len > 0 {
                                    std::ptr::copy_nonoverlapping(sep_bytes.as_ptr(), dst.add(pos), sep_len);
                                    pos += sep_len;
                                }
                                if let Some(sid) = e.as_str_id() {
                                    let sb = vm.heap.str_ref(sid).as_bytes();
                                    std::ptr::copy_nonoverlapping(sb.as_ptr(), dst.add(pos), sb.len());
                                    pos += sb.len();
                                }
                            }
                            let s = std::str::from_utf8_unchecked(std::slice::from_raw_parts(dst, pos));
                            return Ok(Value::from_str_id(vm.heap.alloc_str(s)));
                        }
                    }
                    let mut buf = Vec::<u8>::with_capacity(total_len);
                    let dst = buf.as_mut_ptr();
                    let mut pos = 0usize;
                    unsafe {
                        for (i, &e) in arr.iter().enumerate() {
                            if i > 0 && sep_len > 0 {
                                std::ptr::copy_nonoverlapping(sep_bytes.as_ptr(), dst.add(pos), sep_len);
                                pos += sep_len;
                            }
                            if let Some(sid) = e.as_str_id() {
                                let sb = vm.heap.str_ref(sid).as_bytes();
                                std::ptr::copy_nonoverlapping(sb.as_ptr(), dst.add(pos), sb.len());
                                pos += sb.len();
                            }
                        }
                        buf.set_len(pos);
                        let out = String::from_utf8_unchecked(buf);
                        return Ok(Value::from_str_id(vm.heap.alloc_string(out)));
                    }
                }
                let mut buf = Vec::with_capacity(total_len);
                let mut num_buf = [0u8; 36];
                for (i, &e) in arr.iter().enumerate() {
                    if i > 0 && sep_len > 0 {
                        buf.extend_from_slice(sep_bytes);
                    }
                    if let Some(sid) = e.as_str_id() {
                        buf.extend_from_slice(vm.heap.str_ref(sid).as_bytes());
                    } else if e.is_nullish() || e == Value::EMPTY || e == this {
                        // empty
                    } else if e.is_int() {
                        let s = format_i32_radix(e.as_int_unchecked(), 10, &mut num_buf);
                        buf.extend_from_slice(s.as_bytes());
                    } else if let Some(b) = e.as_bool() {
                        buf.extend_from_slice(if b { b"true" } else { b"false" });
                    }
                }
                // SAFETY: all inputs are valid UTF-8 strings or ASCII literals.
                let out = unsafe { String::from_utf8_unchecked(buf) };
                return Ok(Value::from_str_id(vm.heap.alloc_string(out)));
            }
        }

        let sep = match sep_arg {
            Some(v) if !v.is_undefined() => to_string_checked(vm, v)?,
            _ => ",".to_owned(),
        };
        let elems = vm.heap.arrays[aid].clone();
        let mut out = String::with_capacity(elems.len().saturating_mul(sep.len() + 4));
        for (i, e) in elems.into_iter().enumerate() {
            if i > 0 {
                out.push_str(&sep);
            }
            if !e.is_nullish() && e != Value::EMPTY {
                if e == this {
                    // Prevent infinite recursion on circular array self-reference (`a = []; a[0] = a; a.join()`)
                    continue;
                }
                if let Some(sid) = e.as_str_id() {
                    out.push_str(vm.heap.str_ref(sid));
                } else {
                    out.push_str(&to_string_checked(vm, e)?);
                }
            }
        }
        return Ok(Value::from_str_id(vm.heap.alloc_string(out)));
    }

    let o = box_primitive_obj(vm, this)?;
    let len = read_array_like_len(vm, o)?;
    let sep = match args.first().copied() {
        Some(v) if !v.is_undefined() => to_string_checked(vm, v)?,
        _ => ",".to_owned(),
    };
    let mut out = String::new();
    for k in 0..len {
        if k > 0 {
            out.push_str(&sep);
        }
        let e = get_array_like_elem(vm, o, k)?;
        if !e.is_nullish() && e != Value::EMPTY && e != o {
            out.push_str(&to_string_checked(vm, e)?);
        }
    }
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn arr_to_string(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let o = box_primitive_obj(vm, this)?;
    let oid = o.as_obj_id().unwrap();
    let func = get_prop_atom_checked(vm, oid, atoms::JOIN)?;
    if is_callable(vm, func) {
        vm.call_value(func, o, &[])
    } else {
        obj_to_string(vm, o, &[])
    }
}

fn arr_to_locale_string(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let o = box_primitive_obj(vm, this)?;
    let len = read_array_like_len(vm, o)?;
    let a_tls = vm.interner.intern("toLocaleString");
    let mut out = String::new();
    for k in 0..len {
        if k > 0 {
            out.push(',');
        }
        let e = get_array_like_elem(vm, o, k)?;
        if !e.is_nullish() && e != Value::EMPTY && e != o {
            let m = get_val_prop_atom(vm, e, a_tls)?;
            if !is_callable(vm, m) {
                return Err(throw_error_kind(vm, "TypeError", "toLocaleString is not a function"));
            }
            let s = vm.call_value(m, e, args)?;
            out.push_str(&to_string_checked(vm, s)?);
        }
    }
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn arr_reverse(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    if let Some(aid) = fast_dense_array_id(vm, this) {
        vm.heap.arrays[aid].reverse();
        return Ok(this);
    }
    let o = box_primitive_obj(vm, this)?;
    let len = read_array_like_len(vm, o)?;
    let middle = len / 2;
    for lower in 0..middle {
        let upper = len - lower - 1;
        let lower_exists = has_array_like_elem(vm, o, lower)?;
        let lower_val = if lower_exists { get_array_like_elem(vm, o, lower)? } else { Value::UNDEFINED };
        let upper_exists = has_array_like_elem(vm, o, upper)?;
        let upper_val = if upper_exists { get_array_like_elem(vm, o, upper)? } else { Value::UNDEFINED };
        match (lower_exists, upper_exists) {
            (true, true) => {
                set_array_like_elem(vm, o, lower, upper_val)?;
                set_array_like_elem(vm, o, upper, lower_val)?;
            }
            (false, true) => {
                set_array_like_elem(vm, o, lower, upper_val)?;
                delete_array_like_elem(vm, o, upper)?;
            }
            (true, false) => {
                delete_array_like_elem(vm, o, lower)?;
                set_array_like_elem(vm, o, upper, lower_val)?;
            }
            (false, false) => {}
        }
    }
    Ok(o)
}

#[inline(always)]
fn cmp_ord_le(vm: &mut Vm, ord: Value) -> Result<bool, Value> {
    if ord.is_int() {
        return Ok(ord.as_int_unchecked() <= 0);
    }
    if let Some(d) = ord.as_f64() {
        return Ok(d <= 0.0 || d.is_nan());
    }
    let d = to_number_checked(vm, ord)?;
    Ok(d <= 0.0 || d.is_nan())
}

#[inline]
fn calc_min_run(mut n: usize) -> usize {
    let mut r = 0usize;
    while n >= 16 {
        r |= n & 1;
        n >>= 1;
    }
    n + r
}

fn binary_insertion_sort<F>(
    vm: &mut Vm,
    slice: &mut [Value],
    start: usize,
    cmp_le: &mut F,
) -> Result<(), Value>
where
    F: FnMut(&mut Vm, Value, Value) -> Result<bool, Value>,
{
    let n = slice.len();
    let mut i = start.max(1);
    while i < n {
        let pivot = slice[i];
        if !cmp_le(vm, slice[i - 1], pivot)? {
            let mut left = 0usize;
            let mut right = i - 1;
            while left < right {
                let mid = left + ((right - left) >> 1);
                if cmp_le(vm, slice[mid], pivot)? {
                    left = mid + 1;
                } else {
                    right = mid;
                }
            }
            slice.copy_within(left..i, left + 1);
            slice[left] = pivot;
        }
        i += 1;
    }
    Ok(())
}

fn merge_adjacent_runs<F>(
    vm: &mut Vm,
    slice: &mut [Value],
    mid: usize,
    scratch: &mut Vec<Value>,
    cmp_le: &mut F,
) -> Result<(), Value>
where
    F: FnMut(&mut Vm, Value, Value) -> Result<bool, Value>,
{
    let n = slice.len();
    let right_len = n - mid;
    if mid == 0 || right_len == 0 {
        return Ok(());
    }
    if cmp_le(vm, slice[mid - 1], slice[mid])? {
        return Ok(());
    }
    if mid <= right_len {
        scratch.clear();
        scratch.extend_from_slice(&slice[..mid]);
        let mut i = 0usize;
        let mut j = mid;
        let mut k = 0usize;
        while i < mid && j < n {
            let lv = scratch[i];
            let rv = slice[j];
            if cmp_le(vm, lv, rv)? {
                slice[k] = lv;
                i += 1;
            } else {
                slice[k] = rv;
                j += 1;
            }
            k += 1;
        }
        if i < mid {
            slice[k..k + (mid - i)].copy_from_slice(&scratch[i..mid]);
        }
    } else {
        scratch.clear();
        scratch.extend_from_slice(&slice[mid..]);
        let mut i = mid;
        let mut j = right_len;
        let mut k = n;
        while i > 0 && j > 0 {
            k -= 1;
            let lv = slice[i - 1];
            let rv = scratch[j - 1];
            if cmp_le(vm, lv, rv)? {
                j -= 1;
                slice[k] = rv;
            } else {
                i -= 1;
                slice[k] = lv;
            }
        }
        if j > 0 {
            slice[..j].copy_from_slice(&scratch[..j]);
        }
    }
    Ok(())
}

fn timsort_with_cmp<F>(
    vm: &mut Vm,
    slice: &mut [Value],
    initial_sorted_prefix: usize,
    cmp_le: &mut F,
) -> Result<(), Value>
where
    F: FnMut(&mut Vm, Value, Value) -> Result<bool, Value>,
{
    let n = slice.len();
    if n <= 1 {
        return Ok(());
    }
    if n == 2 {
        if initial_sorted_prefix < 2 && !cmp_le(vm, slice[0], slice[1])? {
            slice.swap(0, 1);
        }
        return Ok(());
    }
    let min_run = calc_min_run(n);
    if n <= min_run {
        return binary_insertion_sort(vm, slice, initial_sorted_prefix.max(1), cmp_le);
    }

    let mut runs: Vec<(usize, usize)> = Vec::with_capacity(64);
    let mut scratch: Vec<Value> = Vec::with_capacity(n / 2);
    let mut pos = 0usize;

    if initial_sorted_prefix > 0 {
        let mut run_len = initial_sorted_prefix.min(n);
        if run_len < min_run {
            let force = n.min(min_run);
            binary_insertion_sort(vm, &mut slice[..force], run_len, cmp_le)?;
            run_len = force;
        }
        runs.push((0, run_len));
        pos = run_len;
    }

    while pos < n {
        let mut end = pos + 1;
        if end < n {
            if cmp_le(vm, slice[pos], slice[end])? {
                end += 1;
                while end < n && cmp_le(vm, slice[end - 1], slice[end])? {
                    end += 1;
                }
            } else {
                // Strictly descending run (`a > b > c ...`): reversing preserves stability.
                end += 1;
                while end < n && !cmp_le(vm, slice[end - 1], slice[end])? {
                    end += 1;
                }
                slice[pos..end].reverse();
            }
        }
        let mut run_len = end - pos;
        if run_len < min_run {
            let force = (n - pos).min(min_run);
            binary_insertion_sort(vm, &mut slice[pos..pos + force], run_len, cmp_le)?;
            run_len = force;
        }
        runs.push((pos, run_len));
        pos += run_len;

        while runs.len() > 1 {
            let m = runs.len();
            let merge_idx = if m >= 3 && runs[m - 3].1 <= runs[m - 2].1 + runs[m - 1].1 {
                if runs[m - 3].1 < runs[m - 1].1 {
                    m - 3
                } else {
                    m - 2
                }
            } else if m >= 4 && runs[m - 4].1 <= runs[m - 3].1 + runs[m - 2].1 {
                m - 3
            } else if runs[m - 2].1 <= runs[m - 1].1 {
                m - 2
            } else {
                break;
            };
            let (s1, l1) = runs[merge_idx];
            let (_, l2) = runs[merge_idx + 1];
            merge_adjacent_runs(vm, &mut slice[s1..s1 + l1 + l2], l1, &mut scratch, cmp_le)?;
            runs[merge_idx].1 = l1 + l2;
            runs.remove(merge_idx + 1);
        }
    }

    while runs.len() > 1 {
        let m = runs.len();
        let merge_idx = if m >= 3 && runs[m - 3].1 < runs[m - 1].1 {
            m - 3
        } else {
            m - 2
        };
        let (s1, l1) = runs[merge_idx];
        let (_, l2) = runs[merge_idx + 1];
        merge_adjacent_runs(vm, &mut slice[s1..s1 + l1 + l2], l1, &mut scratch, cmp_le)?;
        runs[merge_idx].1 = l1 + l2;
        runs.remove(merge_idx + 1);
    }

    Ok(())
}

fn sort_defined_values(
    vm: &mut Vm,
    defined: &mut Vec<Value>,
    cmp: Option<Value>,
) -> Result<(), Value> {
    let n = defined.len();
    if n <= 1 {
        return Ok(());
    }
    if let Some(cb) = cmp {
        let jit_chunk = resolve_jit_chunk(vm, cb);
        let mut jit_fn = jit_chunk.and_then(|c| vm.jit_entries.get(c).copied().flatten());
        let mut sorted_prefix = 0usize;

        // If `cb` is JIT-eligible but still cold, sort a small prefix through `call_value`
        // so it hits `jit_threshold` and compiles before sorting the bulk of the array.
        if jit_fn.is_none() && jit_chunk.is_some() && n >= 16 {
            let warm_n = n.min(16);
            binary_insertion_sort(vm, &mut defined[..warm_n], 1, &mut |vm, a, b| {
                let ord = vm.call_value(cb, Value::UNDEFINED, &[a, b])?;
                cmp_ord_le(vm, ord)
            })?;
            sorted_prefix = warm_n;
            jit_fn = jit_chunk.and_then(|c| vm.jit_entries.get(c).copied().flatten());
        }

        if let Some(f) = jit_fn {
            vm.pending_exception_bits = 0;
            vm.sync_jit_ptrs();
            let undef_bits = Value::UNDEFINED.bits();
            vm.jit_depth += 1;
            let sort_res = timsort_with_cmp(vm, defined.as_mut_slice(), sorted_prefix, &mut |vm, a, b| {
                let call_args = [a.bits(), b.bits()];
                let ord_bits = f(vm as *mut Vm, undef_bits, call_args.as_ptr(), 2);
                if ord_bits == JIT_EXCEPTION_BITS {
                    let err = Value::from_bits(vm.pending_exception_bits);
                    vm.pending_exception_bits = 0;
                    return Err(err);
                }
                let ord = Value::from_bits(ord_bits);
                if ord.is_int() {
                    return Ok(ord.as_int_unchecked() <= 0);
                }
                if let Some(d) = ord.as_f64() {
                    return Ok(d <= 0.0 || d.is_nan());
                }
                vm.jit_depth -= 1;
                let res = to_number_checked(vm, ord);
                vm.sync_jit_ptrs();
                vm.jit_depth += 1;
                let d = res?;
                Ok(d <= 0.0 || d.is_nan())
            });
            vm.jit_depth -= 1;
            sort_res?;
        } else {
            timsort_with_cmp(vm, defined.as_mut_slice(), sorted_prefix, &mut |vm, a, b| {
                let ord = vm.call_value(cb, Value::UNDEFINED, &[a, b])?;
                cmp_ord_le(vm, ord)
            })?;
        }
    } else {
        // Default lexicographic string sort (ECMA-262): fast path when all elements are strings
        if defined.iter().all(|v| v.is_str()) {
            defined.sort_by(|a, b| {
                let sa = vm.heap.str_ref(a.as_str_id().unwrap());
                let sb = vm.heap.str_ref(b.as_str_id().unwrap());
                sa.cmp(sb)
            });
            return Ok(());
        }
        let mut keyed: Vec<(String, Value)> = Vec::with_capacity(n);
        for v in defined.drain(..) {
            let s = to_string_checked(vm, v)?;
            keyed.push((s, v));
        }
        keyed.sort_by(|a, b| a.0.cmp(&b.0));
        defined.extend(keyed.into_iter().map(|(_, v)| v));
    }
    Ok(())
}

fn sort_values(vm: &mut Vm, elems: &mut Vec<Value>, cmp: Option<Value>) -> Result<(), Value> {
    if elems.len() <= 1 {
        return Ok(());
    }
    let mut defined = Vec::with_capacity(elems.len());
    let mut undef_count = 0usize;
    for &v in elems.iter() {
        if v.is_undefined() {
            undef_count += 1;
        } else {
            defined.push(v);
        }
    }
    sort_defined_values(vm, &mut defined, cmp)?;
    if undef_count > 0 {
        defined.resize(defined.len() + undef_count, Value::UNDEFINED);
    }
    *elems = defined;
    Ok(())
}

fn arr_sort(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let cmp = args.first().copied().filter(|v| !v.is_undefined());
    if let Some(cb) = cmp {
        if !is_callable(vm, cb) {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                "The comparison function must be either a function or undefined",
            ));
        }
    }
    if let Some(aid) = fast_dense_array_id(vm, this) {
        let total = vm.heap.arrays[aid].len();
        if total <= 1 {
            return Ok(this);
        }
        let mut defined = Vec::with_capacity(total);
        let mut undef_count = 0usize;
        let mut hole_count = 0usize;
        for &v in &vm.heap.arrays[aid] {
            if v == Value::EMPTY {
                hole_count += 1;
            } else if v.is_undefined() {
                undef_count += 1;
            } else {
                defined.push(v);
            }
        }
        sort_defined_values(vm, &mut defined, cmp)?;
        if undef_count > 0 {
            defined.resize(defined.len() + undef_count, Value::UNDEFINED);
        }
        if hole_count > 0 {
            defined.resize(defined.len() + hole_count, Value::EMPTY);
        }
        vm.heap.arrays[aid] = defined;
        vm.heap.sync_array_header(aid);
        return Ok(this);
    }

    let o = box_primitive_obj(vm, this)?;
    let len = read_array_like_len(vm, o)?;
    let mut items = Vec::new();
    for k in 0..len {
        if has_array_like_elem(vm, o, k)? {
            items.push(get_array_like_elem(vm, o, k)?);
        }
    }
    sort_values(vm, &mut items, cmp)?;
    let item_count = items.len() as u64;
    for (j, v) in items.into_iter().enumerate() {
        set_array_like_elem(vm, o, j as u64, v)?;
    }
    for j in item_count..len {
        delete_array_like_elem(vm, o, j)?;
    }
    Ok(o)
}

fn arr_to_sorted(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let cmp = args.first().copied().filter(|v| !v.is_undefined());
    if let Some(cb) = cmp {
        if !is_callable(vm, cb) {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                "The comparison function must be either a function or undefined",
            ));
        }
    }
    if let Some(aid) = fast_dense_array_ro(vm, this) {
        let total = vm.heap.arrays[aid].len();
        let mut defined = Vec::with_capacity(total);
        let mut undef_count = 0usize;
        for &v in &vm.heap.arrays[aid] {
            if v == Value::EMPTY || v.is_undefined() {
                undef_count += 1;
            } else {
                defined.push(v);
            }
        }
        sort_defined_values(vm, &mut defined, cmp)?;
        if undef_count > 0 {
            defined.resize(defined.len() + undef_count, Value::UNDEFINED);
        }
        return Ok(Value::from_obj_id(vm.heap.alloc_array(defined)));
    }
    let o = box_primitive_obj(vm, this)?;
    let len = read_array_like_len(vm, o)?;
    if len > MAX_DENSE_ARRAY_LEN as u64 {
        return Err(throw_error_kind(vm, "RangeError", "Invalid array length"));
    }
    let mut elems = Vec::with_capacity(len as usize);
    for k in 0..len {
        elems.push(get_array_like_elem(vm, o, k)?);
    }
    sort_values(vm, &mut elems, cmp)?;
    Ok(Value::from_obj_id(vm.heap.alloc_array(elems)))
}

fn to_relative_index(n: f64, len: usize) -> usize {
    if n.is_nan() || n == 0.0 {
        return 0;
    }
    if n.is_infinite() {
        return if n.is_sign_negative() { 0 } else { len };
    }
    let rel = n.trunc();
    let len_f = len as f64;
    if rel < 0.0 {
        (len_f + rel).max(0.0) as usize
    } else {
        rel.min(len_f) as usize
    }
}

fn arr_to_spliced(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if let Some(aid) = fast_dense_array_ro(vm, this) {
        let len = vm.heap.arrays[aid].len() as u64;
        let actual_start = match args.first().copied() {
            Some(v) => to_relative_index_checked(vm, v, len)? as usize,
            None => 0,
        };
        let skip_count = if args.is_empty() {
            0usize
        } else if args.len() == 1 {
            (len as usize) - actual_start
        } else {
            let dc = to_integer_or_infinity(vm, args[1])?;
            if dc <= 0.0 {
                0
            } else if dc == f64::INFINITY {
                (len as usize) - actual_start
            } else {
                (dc as usize).min((len as usize) - actual_start)
            }
        };
        let insert = if args.len() > 2 { &args[2..] } else { &[] };
        let new_len = (len as usize) - skip_count + insert.len();
        let mut out = Vec::with_capacity(new_len);
        {
            let arr = &vm.heap.arrays[aid];
            for &v in &arr[..actual_start] {
                out.push(if v == Value::EMPTY { Value::UNDEFINED } else { v });
            }
            out.extend_from_slice(insert);
            for &v in &arr[actual_start + skip_count..] {
                out.push(if v == Value::EMPTY { Value::UNDEFINED } else { v });
            }
        }
        return Ok(Value::from_obj_id(vm.heap.alloc_array(out)));
    }

    let o = box_primitive_obj(vm, this)?;
    let len = read_array_like_len(vm, o)?;
    let actual_start = match args.first().copied() {
        Some(v) => to_relative_index_checked(vm, v, len)?,
        None => 0,
    };
    let insert = if args.len() > 2 { &args[2..] } else { &[] };
    let skip_count = if args.is_empty() {
        0u64
    } else if args.len() == 1 {
        len - actual_start
    } else {
        let dc = to_integer_or_infinity(vm, args[1])?;
        if dc <= 0.0 {
            0
        } else if dc == f64::INFINITY {
            len - actual_start
        } else {
            (dc as u64).min(len - actual_start)
        }
    };
    let new_len = len - skip_count + (insert.len() as u64);
    if new_len > MAX_DENSE_ARRAY_LEN as u64 {
        return Err(throw_error_kind(vm, "RangeError", "Invalid array length"));
    }
    let mut out = Vec::with_capacity(new_len as usize);
    for i in 0..actual_start {
        out.push(get_array_like_elem(vm, o, i)?);
    }
    out.extend_from_slice(insert);
    for i in (actual_start + skip_count)..len {
        out.push(get_array_like_elem(vm, o, i)?);
    }
    Ok(Value::from_obj_id(vm.heap.alloc_array(out)))
}

fn arr_copy_within(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if let Some(aid) = fast_dense_array_id(vm, this) {
        let len = vm.heap.arrays[aid].len() as u64;
        let to = match args.first().copied() {
            Some(v) => to_relative_index_checked(vm, v, len)?,
            None => 0,
        };
        let from = match args.get(1).copied() {
            Some(v) => to_relative_index_checked(vm, v, len)?,
            None => 0,
        };
        let fin = match args.get(2).copied() {
            Some(v) if !v.is_undefined() => to_relative_index_checked(vm, v, len)?,
            _ => len,
        };
        let count = fin.saturating_sub(from).min(len.saturating_sub(to));
        let cur_len = vm.heap.arrays[aid].len() as u64;
        if count == 0 {
            return Ok(this);
        }
        if fast_dense_array_id(vm, this) == Some(aid)
            && from + count <= cur_len
            && to + count <= cur_len
        {
            vm.heap.arrays[aid].copy_within((from as usize)..((from + count) as usize), to as usize);
            return Ok(this);
        }
        // Coercion resized or mutated the array — execute spec-safe element loop!
        let mut from_i = from;
        let mut to_i = to;
        let mut rem = count;
        let forward = !(from_i < to_i && to_i < from_i + rem);
        if !forward {
            from_i += rem - 1;
            to_i += rem - 1;
        }
        while rem > 0 {
            if has_array_like_elem(vm, this, from_i)? {
                let v = get_array_like_elem(vm, this, from_i)?;
                set_array_like_elem(vm, this, to_i, v)?;
            } else {
                delete_array_like_elem(vm, this, to_i)?;
            }
            rem -= 1;
            if rem > 0 {
                if forward {
                    from_i += 1;
                    to_i += 1;
                } else {
                    from_i -= 1;
                    to_i -= 1;
                }
            }
        }
        return Ok(this);
    }

    let o = box_primitive_obj(vm, this)?;
    let len = read_array_like_len(vm, o)?;
    let mut to = match args.first().copied() {
        Some(v) => to_relative_index_checked(vm, v, len)?,
        None => 0,
    };
    let mut from = match args.get(1).copied() {
        Some(v) => to_relative_index_checked(vm, v, len)?,
        None => 0,
    };
    let fin = match args.get(2).copied() {
        Some(v) if !v.is_undefined() => to_relative_index_checked(vm, v, len)?,
        _ => len,
    };
    let mut count = fin.saturating_sub(from).min(len.saturating_sub(to));
    let forward = !(from < to && to < from + count);
    if !forward && count > 0 {
        from += count - 1;
        to += count - 1;
    }
    while count > 0 {
        if has_array_like_elem(vm, o, from)? {
            let v = get_array_like_elem(vm, o, from)?;
            set_array_like_elem(vm, o, to, v)?;
        } else {
            delete_array_like_elem(vm, o, to)?;
        }
        count -= 1;
        if count > 0 {
            if forward {
                from += 1;
                to += 1;
            } else {
                from -= 1;
                to -= 1;
            }
        }
    }
    Ok(o)
}

fn arr_to_reversed(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    if let Some(aid) = fast_dense_array_ro(vm, this) {
        let mut out: Vec<Value> = vm.heap.arrays[aid]
            .iter()
            .map(|&v| if v == Value::EMPTY { Value::UNDEFINED } else { v })
            .collect();
        out.reverse();
        return Ok(Value::from_obj_id(vm.heap.alloc_array(out)));
    }
    let o = box_primitive_obj(vm, this)?;
    let len = read_array_like_len(vm, o)?;
    if len > MAX_DENSE_ARRAY_LEN as u64 {
        return Err(throw_error_kind(vm, "RangeError", "Invalid array length"));
    }
    let mut out = Vec::with_capacity(len as usize);
    for k in (0..len).rev() {
        out.push(get_array_like_elem(vm, o, k)?);
    }
    Ok(Value::from_obj_id(vm.heap.alloc_array(out)))
}

fn arr_with(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let o = box_primitive_obj(vm, this)?;
    let len = if let Some(aid) = fast_dense_array_ro(vm, o) {
        vm.heap.arrays[aid].len() as u64
    } else {
        read_array_like_len(vm, o)?
    };
    let rel = to_integer_or_infinity(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    let len_f = len as f64;
    let actual = if rel < 0.0 { len_f + rel } else { rel };
    if !actual.is_finite() || actual < 0.0 || actual >= len_f {
        return Err(throw_error_kind(vm, "RangeError", "Invalid index"));
    }
    if len > MAX_DENSE_ARRAY_LEN as u64 {
        return Err(throw_error_kind(vm, "RangeError", "Invalid array length"));
    }
    let replace_val = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let actual_idx = actual as usize;
    if let Some(aid) = fast_dense_array_ro(vm, o) {
        let mut out: Vec<Value> = vm.heap.arrays[aid]
            .iter()
            .map(|&v| if v == Value::EMPTY { Value::UNDEFINED } else { v })
            .collect();
        out[actual_idx] = replace_val;
        return Ok(Value::from_obj_id(vm.heap.alloc_array(out)));
    }
    let mut out = Vec::with_capacity(len as usize);
    for k in 0..len {
        if k as usize == actual_idx {
            out.push(replace_val);
        } else {
            out.push(get_array_like_elem(vm, o, k)?);
        }
    }
    Ok(Value::from_obj_id(vm.heap.alloc_array(out)))
}

fn arr_keys(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let o = box_primitive_obj(vm, this)?;
    let snapshot = if let Some(aid) = fast_dense_array_ro(vm, o) {
        let len = vm.heap.arrays[aid].len();
        if len <= 65_536 {
            Some((0..len).map(|i| Value::from_int(i as i32)).collect())
        } else {
            None
        }
    } else {
        None
    };
    Ok(alloc_builtin_iterator(
        vm,
        "\x01arr_iter_proto",
        o,
        ITER_MODE_ARR_KEYS,
        snapshot,
    ))
}

fn arr_values(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let o = box_primitive_obj(vm, this)?;
    let snapshot = if let Some(aid) = fast_dense_array_ro(vm, o) {
        let arr = &vm.heap.arrays[aid];
        if arr.len() <= 65_536 {
            Some(
                arr.iter()
                    .map(|&v| if v == Value::EMPTY { Value::UNDEFINED } else { v })
                    .collect(),
            )
        } else {
            None
        }
    } else {
        None
    };
    Ok(alloc_builtin_iterator(
        vm,
        "\x01arr_iter_proto",
        o,
        ITER_MODE_ARR_VALUES,
        snapshot,
    ))
}

fn arr_entries(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let o = box_primitive_obj(vm, this)?;
    let snapshot = if let Some(aid) = fast_dense_array_ro(vm, o) {
        let elems = vm.heap.arrays[aid].clone();
        if elems.len() <= 65_536 {
            let mut out = Vec::with_capacity(elems.len());
            for (i, raw) in elems.into_iter().enumerate() {
                let v = if raw == Value::EMPTY { Value::UNDEFINED } else { raw };
                let pair = vm.heap.alloc_array(vec![Value::from_int(i as i32), v]);
                out.push(Value::from_obj_id(pair));
            }
            Some(out)
        } else {
            None
        }
    } else {
        None
    };
    Ok(alloc_builtin_iterator(
        vm,
        "\x01arr_iter_proto",
        o,
        ITER_MODE_ARR_ENTRIES,
        snapshot,
    ))
}

fn arr_flat(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let o = box_primitive_obj(vm, this)?;
    let len = read_array_like_len(vm, o)?;
    let depth = match args.first().copied() {
        Some(v) if !v.is_undefined() => {
            let n = to_integer_or_infinity(vm, v)?;
            if n <= 0.0 {
                0
            } else if n == f64::INFINITY {
                256
            } else {
                (n as usize).min(256)
            }
        }
        _ => 1,
    };
    let a = array_species_create(vm, o, 0)?;
    let mut target_idx = 0u64;
    flatten_into_array(vm, a, o, len, target_idx, depth, &mut target_idx)?;
    Ok(a)
}

fn flatten_into_array(
    vm: &mut Vm,
    target: Value,
    source: Value,
    source_len: u64,
    _start: u64,
    depth: usize,
    target_idx: &mut u64,
) -> Result<(), Value> {
    for k in 0..source_len {
        if has_array_like_elem(vm, source, k)? {
            let e = get_array_like_elem(vm, source, k)?;
            if depth > 0 && is_real_array(vm, e) {
                let sub_len = read_array_like_len(vm, e)?;
                flatten_into_array(vm, target, e, sub_len, *target_idx, depth - 1, target_idx)?;
            } else {
                if *target_idx >= 9_007_199_254_740_991 {
                    return Err(throw_error_kind(vm, "TypeError", "Array length exceeds 2^53 - 1"));
                }
                create_data_property_or_throw(vm, target, *target_idx, e)?;
                *target_idx += 1;
            }
        }
    }
    Ok(())
}

fn arr_flat_map(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let o = box_primitive_obj(vm, this)?;
    let len = read_array_like_len(vm, o)?;
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    if !is_callable(vm, cb) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Array.prototype.flatMap callback is not a function",
        ));
    }
    let this_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let a = array_species_create(vm, o, 0)?;
    let mut target_idx = 0u64;
    for k in 0..len {
        if has_array_like_elem(vm, o, k)? {
            let elem = get_array_like_elem(vm, o, k)?;
            let mapped = vm.call_value(cb, this_arg, &[elem, Value::from_number(k as f64), o])?;
            if is_real_array(vm, mapped) {
                let sub_len = read_array_like_len(vm, mapped)?;
                flatten_into_array(vm, a, mapped, sub_len, target_idx, 0, &mut target_idx)?;
            } else {
                if target_idx >= 9_007_199_254_740_991 {
                    return Err(throw_error_kind(vm, "TypeError", "Array length exceeds 2^53 - 1"));
                }
                create_data_property_or_throw(vm, a, target_idx, mapped)?;
                target_idx += 1;
            }
        }
    }
    Ok(a)
}

fn arr_fill(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let val = args.first().copied().unwrap_or(Value::UNDEFINED);
    if let Some(aid) = fast_dense_array_id(vm, this) {
        let len = vm.heap.arrays[aid].len() as u64;
        let start = match args.get(1).copied() {
            Some(v) if !v.is_undefined() => to_relative_index_checked(vm, v, len)?,
            _ => 0,
        };
        let end = match args.get(2).copied() {
            Some(v) if !v.is_undefined() => to_relative_index_checked(vm, v, len)?,
            _ => len,
        };
        if start >= end {
            return Ok(this);
        }
        if fast_dense_array_id(vm, this) == Some(aid)
            && (end as usize) <= vm.heap.arrays[aid].len()
        {
            for slot in &mut vm.heap.arrays[aid][(start as usize)..(end as usize)] {
                *slot = val;
            }
            return Ok(this);
        }
        for k in start..end {
            set_array_like_elem(vm, this, k, val)?;
        }
        return Ok(this);
    }

    let o = box_primitive_obj(vm, this)?;
    let len = read_array_like_len(vm, o)?;
    let start = match args.get(1).copied() {
        Some(v) if !v.is_undefined() => to_relative_index_checked(vm, v, len)?,
        _ => 0,
    };
    let end = match args.get(2).copied() {
        Some(v) if !v.is_undefined() => to_relative_index_checked(vm, v, len)?,
        _ => len,
    };
    for k in start..end {
        set_array_like_elem(vm, o, k, val)?;
    }
    Ok(o)
}

fn arr_at(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if let Some(aid) = fast_dense_array_ro(vm, this) {
        let len = vm.heap.arrays[aid].len() as i64;
        let rel = to_integer_or_infinity(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
        if !rel.is_finite() {
            return Ok(Value::UNDEFINED);
        }
        let k = if rel < 0.0 { (len as f64) + rel } else { rel };
        if k < 0.0 || k >= len as f64 {
            return Ok(Value::UNDEFINED);
        }
        let ku = k as usize;
        if ku < vm.heap.arrays[aid].len() {
            let raw = vm.heap.arrays[aid][ku];
            return Ok(if raw == Value::EMPTY { Value::UNDEFINED } else { raw });
        }
        return get_array_like_elem(vm, this, ku as u64);
    }

    let o = box_primitive_obj(vm, this)?;
    let len = read_array_like_len(vm, o)?;
    let rel = to_integer_or_infinity(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    if !rel.is_finite() {
        return Ok(Value::UNDEFINED);
    }
    let k = if rel < 0.0 { (len as f64) + rel } else { rel };
    if k < 0.0 || k >= len as f64 {
        return Ok(Value::UNDEFINED);
    }
    get_array_like_elem(vm, o, k as u64)
}

// ---------- String ----------

fn str_iterator(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    if this.is_nullish() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "String.prototype[Symbol.iterator] requires that 'this' not be null or undefined",
        ));
    }
    let s = to_string_checked(vm, this)?;
    let sid = vm.heap.alloc_string(s);
    let target = Value::from_str_id(sid);
    Ok(alloc_builtin_iterator(
        vm,
        "\x01str_iter_proto",
        target,
        ITER_MODE_STRING,
        None,
    ))
}

fn string_ctor_fn(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    if args.is_empty() {
        return Ok(Value::from_str_id(0));
    }
    let v = args[0];
    // ECMA-262 §22.1.1.1: `String(sym)` produces `"Symbol(desc)"` without throwing!
    if v.is_sym() {
        let s = vm.val_to_rust_string(v);
        return Ok(Value::from_str_id(vm.heap.alloc_string(s)));
    }
    let s = to_string_checked(vm, v)?;
    Ok(Value::from_str_id(vm.heap.alloc_string(s)))
}

fn string_from_char_code(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let mut out = String::with_capacity(args.len());
    for &a in args {
        let n = to_number_checked(vm, a)?;
        let code = (Value::to_i32_from_f64(n) as u32) & 0xFFFF;
        out.push(char::from_u32(code).unwrap_or('\u{FFFD}'));
    }
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn string_from_code_point(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    if args.is_empty() {
        return Ok(Value::from_str_id(0));
    }
    let mut out = String::with_capacity(args.len());
    for &a in args {
        let n = to_number_checked(vm, a)?;
        if !n.is_finite() || n.fract() != 0.0 || n < 0.0 || n > 0x10_FFFF as f64 {
            return Err(throw_error_kind(vm, "RangeError", format!("Invalid code point {n}")));
        }
        let cp = n as u32;
        out.push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
    }
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn string_raw(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let template = args.first().copied().unwrap_or(Value::UNDEFINED);
    if template.is_nullish() {
        return Err(throw_error_kind(vm, "TypeError", "Cannot convert undefined or null to object"));
    }
    let raw_atom = vm.interner.intern("raw");
    let raw = get_val_prop_atom(vm, template, raw_atom)?;
    if raw.is_nullish() {
        return Err(throw_error_kind(vm, "TypeError", "Cannot convert undefined or null to object"));
    }
    let len = read_array_like_len(vm, raw)?;
    if len == 0 {
        return Ok(Value::from_str_id(0));
    }
    let subs = if args.len() > 1 { &args[1..] } else { &[] };
    let mut out = String::new();
    for i in 0..len {
        let seg = get_array_like_elem(vm, raw, i)?;
        out.push_str(&to_string_checked(vm, seg)?);
        if i + 1 < len {
            if let Some(&sub) = subs.get(i as usize) {
                out.push_str(&to_string_checked(vm, sub)?);
            }
        }
    }
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn str_to_string(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    if this.is_str() {
        return Ok(this);
    }
    if let Some(p) = unbox_primitive(vm, this) {
        if p.is_str() {
            return Ok(p);
        }
    }
    Err(throw_error_kind(
        vm,
        "TypeError",
        "String.prototype.toString requires that 'this' be a String",
    ))
}

fn str_value_of(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    if this.is_str() {
        return Ok(this);
    }
    if let Some(p) = unbox_primitive(vm, this) {
        if p.is_str() {
            return Ok(p);
        }
    }
    Err(throw_error_kind(
        vm,
        "TypeError",
        "String.prototype.valueOf requires that 'this' be a String",
    ))
}

/// ECMA-262 `RequireObjectCoercible(this)` + `ToString(this)`.
#[inline]
fn require_str_this(vm: &mut Vm, this: Value) -> Result<String, Value> {
    if this.is_nullish() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Cannot convert undefined or null to object",
        ));
    }
    if let Some(sid) = this.as_str_id() {
        return Ok(vm.heap.str_ref(sid).to_owned());
    }
    to_string_checked(vm, this)
}

/// ECMA-262 §7.2.8 `IsRegExp(argument)`.
fn is_regexp_es(vm: &mut Vm, v: Value) -> Result<bool, Value> {
    let Some(oid) = v.as_obj_id() else {
        return Ok(false);
    };
    let matcher = get_sym_prop_val(vm, v, SYM_MATCH)?;
    if !matcher.is_undefined() {
        return Ok(vm.is_truthy(matcher));
    }
    Ok(vm.heap.objects[oid as usize].kind == ObjKind::RegExp)
}

#[inline]
fn is_js_trim_ws(c: char) -> bool {
    c.is_whitespace() || c == '\u{FEFF}'
}

#[inline]
fn clamp_f64_to_usize(n: f64, max: usize) -> usize {
    if n.is_nan() || n <= 0.0 {
        0
    } else if n >= max as f64 {
        max
    } else {
        n as usize
    }
}

fn str_substr(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let s = require_str_this(vm, this)?;
    if s.is_ascii() {
        let len = s.len();
        let start = match args.first().copied() {
            Some(v) if !v.is_undefined() => {
                to_relative_index(to_integer_or_infinity(vm, v)?, len)
            }
            _ => 0,
        };
        let max_len = len - start;
        let count = match args.get(1).copied() {
            Some(v) if !v.is_undefined() => clamp_f64_to_usize(to_integer_or_infinity(vm, v)?, max_len),
            _ => max_len,
        };
        if count == 0 {
            return Ok(Value::from_str_id(0));
        }
        return Ok(SmallSub::from_str(&s[start..start + count]).alloc(vm));
    }
    let units: Vec<u16> = s.encode_utf16().collect();
    let len = units.len();
    let start = match args.first().copied() {
        Some(v) if !v.is_undefined() => to_relative_index(to_integer_or_infinity(vm, v)?, len),
        _ => 0,
    };
    let max_len = len - start;
    let count = match args.get(1).copied() {
        Some(v) if !v.is_undefined() => clamp_f64_to_usize(to_integer_or_infinity(vm, v)?, max_len),
        _ => max_len,
    };
    if count == 0 {
        return Ok(Value::from_str_id(0));
    }
    let out = String::from_utf16_lossy(&units[start..start + count]);
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn str_locale_compare(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let a = require_str_this(vm, this)?;
    let b = to_string_checked(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    let ord = {
        let mut ca = a.chars();
        let mut cb = b.chars();
        let mut primary = std::cmp::Ordering::Equal;
        let mut case_tie = std::cmp::Ordering::Equal;
        loop {
            match (ca.next(), cb.next()) {
                (None, None) => break,
                (None, Some(_)) => {
                    primary = std::cmp::Ordering::Less;
                    break;
                }
                (Some(_), None) => {
                    primary = std::cmp::Ordering::Greater;
                    break;
                }
                (Some(x), Some(y)) => {
                    if x == y {
                        continue;
                    }
                    let lx = x.to_lowercase().next().unwrap_or(x);
                    let ly = y.to_lowercase().next().unwrap_or(y);
                    if lx != ly {
                        primary = lx.cmp(&ly);
                        break;
                    }
                    if case_tie == std::cmp::Ordering::Equal {
                        let x_lower = x.is_lowercase();
                        let y_lower = y.is_lowercase();
                        case_tie = if x_lower && !y_lower {
                            std::cmp::Ordering::Less
                        } else if !x_lower && y_lower {
                            std::cmp::Ordering::Greater
                        } else {
                            x.cmp(&y)
                        };
                    }
                }
            }
        }
        if primary != std::cmp::Ordering::Equal {
            primary
        } else {
            case_tie
        }
    };
    let res = match ord {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    };
    Ok(Value::from_int(res))
}

fn str_normalize(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let s = require_str_this(vm, this)?;
    let form = match args.first().copied() {
        Some(v) if !v.is_undefined() => to_string_checked(vm, v)?,
        _ => "NFC".to_owned(),
    };
    if !matches!(form.as_str(), "NFC" | "NFD" | "NFKC" | "NFKD") {
        return Err(throw_error_kind(
            vm,
            "RangeError",
            "The normalization form should be one of NFC, NFD, NFKC, NFKD.",
        ));
    }
    if this.is_str() {
        return Ok(this);
    }
    Ok(Value::from_str_id(vm.heap.alloc_string(s)))
}

fn str_is_well_formed(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let _ = require_str_this(vm, this)?;
    Ok(Value::TRUE)
}

fn str_to_well_formed(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let s = require_str_this(vm, this)?;
    if this.is_str() {
        return Ok(this);
    }
    Ok(Value::from_str_id(vm.heap.alloc_string(s)))
}

fn str_repeat(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if this.is_nullish() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "String.prototype.repeat called on null or undefined",
        ));
    }
    let s_owned = if this.is_str() { None } else { Some(to_string_checked(vm, this)?) };
    let count_f = to_integer_or_infinity(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    if count_f < 0.0 || count_f.is_infinite() {
        return Err(throw_error_kind(vm, "RangeError", "Invalid count value"));
    }
    let count = count_f as usize;
    if count == 0 {
        return Ok(Value::from_str_id(0));
    }
    if count == 1 {
        if let Some(owned) = s_owned {
            return Ok(Value::from_str_id(vm.heap.alloc_string(owned)));
        }
        return Ok(this);
    }
    if let Some(owned) = s_owned {
        if owned.len().saturating_mul(count) > 64 * 1024 * 1024 {
            return Err(throw_error_kind(vm, "RangeError", "Invalid string length"));
        }
        let out = owned.repeat(count);
        return Ok(Value::from_str_id(vm.heap.alloc_string(out)));
    }
    let s = val_as_cow_str(vm, this);
    if s.len().saturating_mul(count) > 64 * 1024 * 1024 {
        drop(s);
        return Err(throw_error_kind(vm, "RangeError", "Invalid string length"));
    }
    let out = s.repeat(count);
    drop(s);
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn str_pad_start(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let s_owned = require_str_this(vm, this)?;
    let target_u64 = match args.first().copied() {
        Some(v) => to_length_checked(vm, v)?,
        None => 0,
    };
    let s = s_owned.as_str();
    let cur_len = if s.is_ascii() { s.len() } else { s.chars().count() };
    if target_u64 <= cur_len as u64 {
        return if this.is_str() {
            Ok(this)
        } else {
            Ok(Value::from_str_id(vm.heap.alloc_string(s_owned)))
        };
    }
    let pad_owned = match args.get(1).copied() {
        Some(v) if !v.is_undefined() => to_string_checked(vm, v)?,
        _ => " ".to_owned(),
    };
    if pad_owned.is_empty() {
        return if this.is_str() {
            Ok(this)
        } else {
            Ok(Value::from_str_id(vm.heap.alloc_string(s_owned)))
        };
    }
    if target_u64 > 64 * 1024 * 1024 {
        return Err(throw_error_kind(vm, "RangeError", "Invalid string length"));
    }
    let target = target_u64 as usize;
    let pad = pad_owned.as_str();
    if s.is_ascii() && pad.is_ascii() {
        let need = target - cur_len;
        let pad_bytes = pad.as_bytes();
        let pad_len = pad_bytes.len();
        if target <= 32 {
            let mut buf = [0u8; 32];
            if pad_len == 1 {
                buf[..need].fill(pad_bytes[0]);
            } else {
                let mut pos = 0;
                while pos + pad_len <= need {
                    buf[pos..pos + pad_len].copy_from_slice(pad_bytes);
                    pos += pad_len;
                }
                if pos < need {
                    buf[pos..need].copy_from_slice(&pad_bytes[..need - pos]);
                }
            }
            buf[need..target].copy_from_slice(s.as_bytes());
            let res = unsafe { std::str::from_utf8_unchecked(&buf[..target]) };
            return Ok(Value::from_str_id(vm.heap.alloc_str(res)));
        }
        let mut out = String::with_capacity(target);
        if pad_len == 1 {
            unsafe { out.as_mut_vec().resize(need, pad_bytes[0]) };
        } else {
            let full = need / pad_len;
            let rem = need % pad_len;
            for _ in 0..full {
                out.push_str(pad);
            }
            if rem > 0 {
                out.push_str(&pad[..rem]);
            }
        }
        out.push_str(s);
        return Ok(Value::from_str_id(vm.heap.alloc_string(out)));
    }
    let need = target - cur_len;
    let mut out = String::with_capacity(s.len() + need);
    let pad_chars: Vec<char> = pad.chars().collect();
    for i in 0..need {
        out.push(pad_chars[i % pad_chars.len()]);
    }
    out.push_str(s);
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn str_pad_end(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let s_owned = require_str_this(vm, this)?;
    let target_u64 = match args.first().copied() {
        Some(v) => to_length_checked(vm, v)?,
        None => 0,
    };
    let s = s_owned.as_str();
    let cur_len = if s.is_ascii() { s.len() } else { s.chars().count() };
    if target_u64 <= cur_len as u64 {
        return if this.is_str() {
            Ok(this)
        } else {
            Ok(Value::from_str_id(vm.heap.alloc_string(s_owned)))
        };
    }
    let pad_owned = match args.get(1).copied() {
        Some(v) if !v.is_undefined() => to_string_checked(vm, v)?,
        _ => " ".to_owned(),
    };
    if pad_owned.is_empty() {
        return if this.is_str() {
            Ok(this)
        } else {
            Ok(Value::from_str_id(vm.heap.alloc_string(s_owned)))
        };
    }
    if target_u64 > 64 * 1024 * 1024 {
        return Err(throw_error_kind(vm, "RangeError", "Invalid string length"));
    }
    let target = target_u64 as usize;
    let pad = pad_owned.as_str();
    if s.is_ascii() && pad.is_ascii() {
        let need = target - cur_len;
        let pad_bytes = pad.as_bytes();
        let pad_len = pad_bytes.len();
        if target <= 32 {
            let mut buf = [0u8; 32];
            buf[..cur_len].copy_from_slice(s.as_bytes());
            if pad_len == 1 {
                buf[cur_len..target].fill(pad_bytes[0]);
            } else {
                let mut pos = cur_len;
                while pos + pad_len <= target {
                    buf[pos..pos + pad_len].copy_from_slice(pad_bytes);
                    pos += pad_len;
                }
                if pos < target {
                    buf[pos..target].copy_from_slice(&pad_bytes[..target - pos]);
                }
            }
            let res = unsafe { std::str::from_utf8_unchecked(&buf[..target]) };
            return Ok(Value::from_str_id(vm.heap.alloc_str(res)));
        }
        let mut out = String::with_capacity(target);
        out.push_str(s);
        if pad_len == 1 {
            unsafe { out.as_mut_vec().resize(target, pad_bytes[0]) };
        } else {
            let full = need / pad_len;
            let rem = need % pad_len;
            for _ in 0..full {
                out.push_str(pad);
            }
            if rem > 0 {
                out.push_str(&pad[..rem]);
            }
        }
        return Ok(Value::from_str_id(vm.heap.alloc_string(out)));
    }
    let need = target - cur_len;
    let mut out = String::with_capacity(s.len() + need);
    out.push_str(s);
    let pad_chars: Vec<char> = pad.chars().collect();
    for i in 0..need {
        out.push(pad_chars[i % pad_chars.len()]);
    }
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn str_slice(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let s = require_str_this(vm, this)?;
    if s.is_ascii() {
        let len = s.len();
        let start = match args.first().copied() {
            Some(v) if !v.is_undefined() => to_relative_index(to_integer_or_infinity(vm, v)?, len),
            _ => 0,
        };
        let end = match args.get(1).copied() {
            Some(v) if !v.is_undefined() => to_relative_index(to_integer_or_infinity(vm, v)?, len),
            _ => len,
        };
        if start >= end {
            return Ok(Value::from_str_id(0));
        }
        if start == 0 && end == len && this.is_str() {
            return Ok(this);
        }
        return Ok(SmallSub::from_str(&s[start..end]).alloc(vm));
    }
    let chars: Vec<char> = s.chars().collect();
    let len = chars.len();
    let start = match args.first().copied() {
        Some(v) if !v.is_undefined() => to_relative_index(to_integer_or_infinity(vm, v)?, len),
        _ => 0,
    };
    let end = match args.get(1).copied() {
        Some(v) if !v.is_undefined() => to_relative_index(to_integer_or_infinity(vm, v)?, len),
        _ => len,
    };
    if start >= end {
        return Ok(Value::from_str_id(0));
    }
    let out: String = chars[start..end].iter().collect();
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn str_substring(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let s = require_str_this(vm, this)?;
    if s.is_ascii() {
        let len = s.len();
        let mut a = match args.first().copied() {
            Some(v) if !v.is_undefined() => clamp_f64_to_usize(to_integer_or_infinity(vm, v)?, len),
            _ => 0,
        };
        let mut b = match args.get(1).copied() {
            Some(v) if !v.is_undefined() => clamp_f64_to_usize(to_integer_or_infinity(vm, v)?, len),
            _ => len,
        };
        if a > b {
            std::mem::swap(&mut a, &mut b);
        }
        if a == b {
            return Ok(Value::from_str_id(0));
        }
        if a == 0 && b == len && this.is_str() {
            return Ok(this);
        }
        return Ok(SmallSub::from_str(&s[a..b]).alloc(vm));
    }
    let chars: Vec<char> = s.chars().collect();
    let len = chars.len();
    let mut a = match args.first().copied() {
        Some(v) if !v.is_undefined() => clamp_f64_to_usize(to_integer_or_infinity(vm, v)?, len),
        _ => 0,
    };
    let mut b = match args.get(1).copied() {
        Some(v) if !v.is_undefined() => clamp_f64_to_usize(to_integer_or_infinity(vm, v)?, len),
        _ => len,
    };
    if a > b {
        std::mem::swap(&mut a, &mut b);
    }
    if a == b {
        return Ok(Value::from_str_id(0));
    }
    let out: String = chars[a..b].iter().collect();
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn str_split(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    str_split_inner(vm, this, args, true)
}

#[inline]
fn count_utf8_chars(bytes: &[u8]) -> usize {
    let mut cont = 0usize;
    for &b in bytes {
        if (b & 0xC0) == 0x80 {
            cont += 1;
        }
    }
    bytes.len() - cont
}

fn str_split_inner(
    vm: &mut Vm,
    this: Value,
    args: &[Value],
    dispatch_sym: bool,
) -> Result<Value, Value> {
    if this.is_nullish() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "String.prototype.split called on null or undefined",
        ));
    }
    let sep_arg = args.first().copied();
    // Ultra-fast path: primitive `this` string and primitive `sep` string (no Symbol.split possible!)
    if let (Some(s_id), Some(sep_v)) = (this.as_str_id(), sep_arg) {
        if let Some(sep_id) = sep_v.as_str_id() {
            let limit_opt = match args.get(1).copied() {
                Some(v) if !v.is_undefined() => {
                    let n = to_number_checked(vm, v)?;
                    let u = if !n.is_finite() || n == 0.0 {
                        0u32
                    } else {
                        (n.trunc().rem_euclid(4294967296.0)) as u32
                    };
                    Some(u as usize)
                }
                _ => None,
            };
            if limit_opt == Some(0) {
                return Ok(Value::from_obj_id(vm.heap.alloc_array(Vec::new())));
            }
            let lim = limit_opt.unwrap_or(usize::MAX);
            let s_len = vm.heap.str_ref(s_id).len();
            let sep_len = vm.heap.str_ref(sep_id).len();
            // Single-byte ASCII separator fast path (covers " ", ",", "/", "-", "\n", etc.)
            if sep_len == 1 {
                let sep_b = vm.heap.str_ref(sep_id).as_bytes()[0];
                if sep_b < 0x80 {
                    if s_len <= 512 {
                        let mut stack_buf = MaybeUninit::<[u8; 512]>::uninit();
                        let sb = vm.heap.str_ref(s_id).as_bytes();
                        // SAFETY: `s_len <= 512`, and we copy exact `s_len` valid UTF-8 bytes before reading.
                        let slice: &[u8] = unsafe {
                            let ptr = stack_buf.as_mut_ptr() as *mut u8;
                            std::ptr::copy_nonoverlapping(sb.as_ptr(), ptr, s_len);
                            std::slice::from_raw_parts(ptr, s_len)
                        };
                        // Single-pass delimiter collection into a small stack array (covers <= 31 delimiters)
                        let mut delims = [0u16; 32];
                        let mut dcount = 0usize;
                        let mut overflow_delims = false;
                        for (idx, &b) in slice.iter().enumerate() {
                            if b == sep_b {
                                if dcount < 32 {
                                    delims[dcount] = idx as u16;
                                    dcount += 1;
                                    if dcount >= lim {
                                        break;
                                    }
                                } else {
                                    overflow_delims = true;
                                    break;
                                }
                            }
                        }
                        if !overflow_delims {
                            let part_count = (dcount + 1).min(lim);
                            let mut parts = Vec::with_capacity(part_count);
                            let mut start = 0usize;
                            for &dpos in &delims[..dcount] {
                                let end = dpos as usize;
                                if start == end {
                                    parts.push(Value::from_str_id(0));
                                } else {
                                    let seg = unsafe { std::str::from_utf8_unchecked(&slice[start..end]) };
                                    parts.push(Value::from_str_id(vm.heap.alloc_str(seg)));
                                }
                                start = end + 1;
                                if parts.len() >= lim {
                                    return Ok(Value::from_obj_id(vm.heap.alloc_array(parts)));
                                }
                            }
                            if start == s_len {
                                parts.push(Value::from_str_id(0));
                            } else {
                                let seg = unsafe { std::str::from_utf8_unchecked(&slice[start..s_len]) };
                                parts.push(Value::from_str_id(vm.heap.alloc_str(seg)));
                            }
                            return Ok(Value::from_obj_id(vm.heap.alloc_array(parts)));
                        }
                        let mut parts = Vec::with_capacity(32);
                        let mut start = 0usize;
                        for (idx, &b) in slice.iter().enumerate() {
                            if b == sep_b {
                                if start == idx {
                                    parts.push(Value::from_str_id(0));
                                } else {
                                    let seg = unsafe { std::str::from_utf8_unchecked(&slice[start..idx]) };
                                    parts.push(Value::from_str_id(vm.heap.alloc_str(seg)));
                                }
                                start = idx + 1;
                                if parts.len() >= lim {
                                    return Ok(Value::from_obj_id(vm.heap.alloc_array(parts)));
                                }
                            }
                        }
                        if start == s_len {
                            parts.push(Value::from_str_id(0));
                        } else {
                            let seg = unsafe { std::str::from_utf8_unchecked(&slice[start..s_len]) };
                            parts.push(Value::from_str_id(vm.heap.alloc_str(seg)));
                        }
                        return Ok(Value::from_obj_id(vm.heap.alloc_array(parts)));
                    } else {
                        let sb = vm.heap.str_ref(s_id).as_bytes();
                        let mut ranges: Vec<(usize, usize)> = Vec::new();
                        let mut start = 0usize;
                        for (idx, &b) in sb.iter().enumerate() {
                            if b == sep_b {
                                ranges.push((start, idx));
                                start = idx + 1;
                                if ranges.len() >= lim {
                                    break;
                                }
                            }
                        }
                        if ranges.len() < lim {
                            ranges.push((start, s_len));
                        }
                        let owned = vm.heap.str_ref(s_id).to_owned();
                        let mut parts = Vec::with_capacity(ranges.len());
                        for (a, b) in ranges {
                            if a == b {
                                parts.push(Value::from_str_id(0));
                            } else {
                                parts.push(Value::from_str_id(vm.heap.alloc_str(&owned[a..b])));
                            }
                        }
                        return Ok(Value::from_obj_id(vm.heap.alloc_array(parts)));
                    }
                }
            } else if sep_len > 1 && s_len <= 512 && sep_len <= 64 {
                let mut s_buf = [0u8; 512];
                let mut sep_buf = [0u8; 64];
                s_buf[..s_len].copy_from_slice(vm.heap.str_ref(s_id).as_bytes());
                sep_buf[..sep_len].copy_from_slice(vm.heap.str_ref(sep_id).as_bytes());
                let s_str = unsafe { std::str::from_utf8_unchecked(&s_buf[..s_len]) };
                let sep_str = unsafe { std::str::from_utf8_unchecked(&sep_buf[..sep_len]) };
                let mut parts = Vec::new();
                for seg in s_str.split(sep_str).take(lim) {
                    if seg.is_empty() {
                        parts.push(Value::from_str_id(0));
                    } else {
                        parts.push(Value::from_str_id(vm.heap.alloc_str(seg)));
                    }
                }
                return Ok(Value::from_obj_id(vm.heap.alloc_array(parts)));
            }
        }
    }
    // Delegate `[Symbol.split]` on Object separators (including RegExp overrides/subclasses; not primitives!)
    if dispatch_sym {
        if let Some(sep_v) = sep_arg {
            if sep_v.is_obj() {
                let splitter = get_sym_prop_val(vm, sep_v, SYM_SPLIT)?;
                if !splitter.is_nullish() {
                    if !is_callable(vm, splitter) {
                        return Err(throw_error_kind(vm, "TypeError", "Symbol.split is not a function"));
                    }
                    let lim = args.get(1).copied().unwrap_or(Value::UNDEFINED);
                    return vm.call_value(splitter, sep_v, &[this, lim]);
                }
            }
        }
    }
    let s = require_str_this(vm, this)?;
    let limit = match args.get(1).copied() {
        Some(v) if !v.is_undefined() => {
            let n = to_number_checked(vm, v)?;
            let u = if !n.is_finite() || n == 0.0 {
                0u32
            } else {
                (n.trunc().rem_euclid(4294967296.0)) as u32
            };
            Some(u as usize)
        }
        _ => None,
    };
    let Some(sep_v) = sep_arg.filter(|v| !v.is_undefined()) else {
        if limit == Some(0) {
            return Ok(Value::from_obj_id(vm.heap.alloc_array(Vec::new())));
        }
        let id = vm.heap.alloc_string(s);
        return Ok(Value::from_obj_id(vm.heap.alloc_array(vec![Value::from_str_id(id)])));
    };
    // RegExp separator
    if let Some(oid) = sep_v.as_obj_id() {
        let obj = vm.heap.objects[oid as usize];
        if obj.kind == ObjKind::RegExp {
            if limit == Some(0) {
                return Ok(Value::from_obj_id(vm.heap.alloc_array(Vec::new())));
            }
            let pat = vm.heap.regexps[obj.extra as usize].pattern.clone();
            let flags_raw = vm.heap.regexps[obj.extra as usize].flags.clone();
            let compiled = regexp_engine::CompiledRegex::compile(&pat, &flags_raw)
                .map_err(|e| throw_error_kind(vm, "SyntaxError", e))?;
            let lim = limit.unwrap_or(u32::MAX as usize);
            let input = regexp_engine::InputText::new(&s);
            let mut parts: Vec<Value> = Vec::new();
            if input.chars.is_empty() {
                if compiled.find_from(&input, 0, false).is_none() {
                    parts.push(Value::from_str_id(0));
                }
                return Ok(Value::from_obj_id(vm.heap.alloc_array(parts)));
            }
            let mut p = 0usize;
            let mut q = 0usize;
            let len = input.chars.len();
            while q < len {
                let Some(m) = compiled.find_from(&input, q, false) else {
                    break;
                };
                if m.end == p {
                    q += 1;
                    continue;
                }
                let seg = input.slice(p, m.start);
                parts.push(Value::from_str_id(vm.heap.alloc_str(seg)));
                if parts.len() >= lim {
                    return Ok(Value::from_obj_id(vm.heap.alloc_array(parts)));
                }
                for cap in &m.captures {
                    match cap {
                        Some((cs, ce)) => {
                            let cseg = input.slice(*cs, *ce);
                            parts.push(Value::from_str_id(vm.heap.alloc_str(cseg)));
                        }
                        None => parts.push(Value::UNDEFINED),
                    }
                    if parts.len() >= lim {
                        return Ok(Value::from_obj_id(vm.heap.alloc_array(parts)));
                    }
                }
                p = m.end;
                q = p;
            }
            let tail = input.slice(p, len);
            parts.push(Value::from_str_id(vm.heap.alloc_str(tail)));
            return Ok(Value::from_obj_id(vm.heap.alloc_array(parts)));
        }
    }
    let sep = to_string_checked(vm, sep_v)?;
    if limit == Some(0) {
        return Ok(Value::from_obj_id(vm.heap.alloc_array(Vec::new())));
    }
    let mut parts: Vec<Value> = if sep.is_empty() {
        let mut buf = [0u8; 4];
        s.chars()
            .map(|c| Value::from_str_id(vm.heap.alloc_str(c.encode_utf8(&mut buf))))
            .collect()
    } else {
        s.split(&sep)
            .map(|p| Value::from_str_id(vm.heap.alloc_str(p)))
            .collect()
    };
    if let Some(lim) = limit {
        parts.truncate(lim);
    }
    Ok(Value::from_obj_id(vm.heap.alloc_array(parts)))
}

fn str_index_of(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if let Some(s_id) = this.as_str_id() {
        let search_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
        if let Some(n_id) = search_arg.as_str_id() {
            let from_arg = args.get(1).copied();
            if from_arg.is_none_or(|v| v.is_undefined()) {
                let s = vm.heap.str_ref(s_id);
                let needle = vm.heap.str_ref(n_id);
                return match s.find(needle) {
                    Some(byte_idx) => {
                        let prefix = &s.as_bytes()[..byte_idx];
                        let char_idx = if prefix.is_ascii() {
                            byte_idx
                        } else {
                            count_utf8_chars(prefix)
                        };
                        Ok(Value::from_int(char_idx as i32))
                    }
                    None => Ok(Value::from_int(-1)),
                };
            }
            let n = to_integer_or_infinity(vm, from_arg.unwrap())?;
            let s = vm.heap.str_ref(s_id);
            let needle = vm.heap.str_ref(n_id);
            let from = clamp_f64_to_usize(n, s.len());
            if s.is_ascii() {
                if !needle.is_ascii() {
                    return Ok(Value::from_int(-1));
                }
                let byte_start = from.min(s.len());
                return match s[byte_start..].find(needle) {
                    Some(rel) => Ok(Value::from_int((byte_start + rel) as i32)),
                    None => Ok(Value::from_int(-1)),
                };
            }
            let byte_start = s.char_indices().nth(from).map(|(b, _)| b).unwrap_or(s.len());
            return match s[byte_start..].find(needle) {
                Some(rel) => Ok(Value::from_int(count_utf8_chars(&s.as_bytes()[..byte_start + rel]) as i32)),
                None => Ok(Value::from_int(-1)),
            };
        }
    }
    let s = require_str_this(vm, this)?;
    let needle = to_string_checked(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    let from = match args.get(1).copied() {
        Some(v) if !v.is_undefined() => {
            let n = to_integer_or_infinity(vm, v)?;
            clamp_f64_to_usize(n, s.len())
        }
        _ => 0,
    };
    if s.is_ascii() {
        if !needle.is_ascii() {
            return Ok(Value::from_int(-1));
        }
        let byte_start = from.min(s.len());
        return match s[byte_start..].find(&needle) {
            Some(rel) => Ok(Value::from_int((byte_start + rel) as i32)),
            None => Ok(Value::from_int(-1)),
        };
    }
    let byte_start = s.char_indices().nth(from).map(|(b, _)| b).unwrap_or(s.len());
    if let Some(rel) = s[byte_start..].find(&needle) {
        let char_idx = count_utf8_chars(&s.as_bytes()[..byte_start + rel]);
        Ok(Value::from_int(char_idx as i32))
    } else {
        Ok(Value::from_int(-1))
    }
}

fn str_last_index_of(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let s = require_str_this(vm, this)?;
    let needle = to_string_checked(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    let pos_num = match args.get(1).copied() {
        Some(v) if !v.is_undefined() => Some(to_number_checked(vm, v)?),
        _ => None,
    };
    if s.is_ascii() {
        if !needle.is_ascii() {
            return Ok(Value::from_int(-1));
        }
        let len = s.len();
        let pos = match pos_num {
            Some(n) => {
                if n.is_nan() || n >= len as f64 {
                    len
                } else if n <= 0.0 {
                    0
                } else {
                    n.trunc() as usize
                }
            }
            None => len,
        };
        if needle.is_empty() {
            return Ok(Value::from_int(pos as i32));
        }
        let end_bound = pos.saturating_add(needle.len()).min(len);
        return match s[..end_bound].rfind(&needle) {
            Some(p) => Ok(Value::from_int(p as i32)),
            None => Ok(Value::from_int(-1)),
        };
    }
    let chars: Vec<char> = s.chars().collect();
    let len = chars.len();
    let pos = match pos_num {
        Some(n) => {
            if n.is_nan() || n >= len as f64 {
                len
            } else if n <= 0.0 {
                0
            } else {
                n.trunc() as usize
            }
        }
        None => len,
    };
    if needle.is_empty() {
        return Ok(Value::from_int(pos as i32));
    }
    let n_chars: Vec<char> = needle.chars().collect();
    let n_len = n_chars.len();
    if n_len > len {
        return Ok(Value::from_int(-1));
    }
    let max_start = pos.min(len - n_len);
    for i in (0..=max_start).rev() {
        if chars[i..i + n_len] == n_chars[..] {
            return Ok(Value::from_int(i as i32));
        }
    }
    Ok(Value::from_int(-1))
}

fn str_includes(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let search_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    if let (Some(s_id), Some(n_id)) = (this.as_str_id(), search_arg.as_str_id()) {
        if args.get(1).is_none_or(|v| v.is_undefined()) {
            return Ok(Value::from_bool(
                vm.heap.str_ref(s_id).contains(vm.heap.str_ref(n_id)),
            ));
        }
    }
    let s = require_str_this(vm, this)?;
    if is_regexp_es(vm, search_arg)? {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "First argument to String.prototype.includes must not be a regular expression",
        ));
    }
    let needle = to_string_checked(vm, search_arg)?;
    let pos = match args.get(1).copied() {
        Some(v) if !v.is_undefined() => {
            let n = to_integer_or_infinity(vm, v)?;
            let max = if s.is_ascii() { s.len() } else { s.chars().count() };
            clamp_f64_to_usize(n, max)
        }
        _ => 0,
    };
    if s.is_ascii() {
        return Ok(Value::from_bool(s[pos..].contains(&needle)));
    }
    let byte_start = s.char_indices().nth(pos).map(|(b, _)| b).unwrap_or(s.len());
    Ok(Value::from_bool(s[byte_start..].contains(&needle)))
}

fn str_starts_with(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let search_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    if let (Some(s_id), Some(p_id)) = (this.as_str_id(), search_arg.as_str_id()) {
        if args.get(1).is_none_or(|v| v.is_undefined()) {
            return Ok(Value::from_bool(
                vm.heap.str_ref(s_id).starts_with(vm.heap.str_ref(p_id)),
            ));
        }
    }
    let s = require_str_this(vm, this)?;
    if is_regexp_es(vm, search_arg)? {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "First argument to String.prototype.startsWith must not be a regular expression",
        ));
    }
    let prefix = to_string_checked(vm, search_arg)?;
    let len = if s.is_ascii() { s.len() } else { s.chars().count() };
    let pos = match args.get(1).copied() {
        Some(v) if !v.is_undefined() => clamp_f64_to_usize(to_integer_or_infinity(vm, v)?, len),
        _ => 0,
    };
    if s.is_ascii() {
        return Ok(Value::from_bool(s[pos..].starts_with(&prefix)));
    }
    let byte_start = s.char_indices().nth(pos).map(|(b, _)| b).unwrap_or(s.len());
    Ok(Value::from_bool(s[byte_start..].starts_with(&prefix)))
}

fn str_ends_with(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let search_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    if let (Some(s_id), Some(suf_id)) = (this.as_str_id(), search_arg.as_str_id()) {
        if args.get(1).is_none_or(|v| v.is_undefined()) {
            return Ok(Value::from_bool(
                vm.heap.str_ref(s_id).ends_with(vm.heap.str_ref(suf_id)),
            ));
        }
    }
    let s = require_str_this(vm, this)?;
    if is_regexp_es(vm, search_arg)? {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "First argument to String.prototype.endsWith must not be a regular expression",
        ));
    }
    let suffix = to_string_checked(vm, search_arg)?;
    let len = if s.is_ascii() { s.len() } else { s.chars().count() };
    let end = match args.get(1).copied() {
        Some(v) if !v.is_undefined() => clamp_f64_to_usize(to_integer_or_infinity(vm, v)?, len),
        _ => len,
    };
    if s.is_ascii() {
        return Ok(Value::from_bool(s[..end].ends_with(&suffix)));
    }
    let byte_end = s.char_indices().nth(end).map(|(b, _)| b).unwrap_or(s.len());
    Ok(Value::from_bool(s[..byte_end].ends_with(&suffix)))
}

#[inline(always)]
fn is_ascii_js_ws(b: u8) -> bool {
    b == b' ' || (b >= 0x09 && b <= 0x0D)
}

#[inline]
fn trim_str_fast(s: &str, trim_start: bool, trim_end: bool) -> &str {
    let bytes = s.as_bytes();
    let mut lo = 0usize;
    let mut hi = bytes.len();
    if trim_start {
        while lo < hi {
            let b = bytes[lo];
            if is_ascii_js_ws(b) {
                lo += 1;
            } else if b < 0x80 {
                break;
            } else {
                let rest = &s[lo..hi];
                let trimmed = rest.trim_start_matches(is_js_trim_ws);
                lo = hi - trimmed.len();
                break;
            }
        }
    }
    if trim_end {
        while hi > lo {
            let b = bytes[hi - 1];
            if is_ascii_js_ws(b) {
                hi -= 1;
            } else if b < 0x80 {
                break;
            } else {
                let rest = &s[lo..hi];
                let trimmed = rest.trim_end_matches(is_js_trim_ws);
                hi = lo + trimmed.len();
                break;
            }
        }
    }
    &s[lo..hi]
}

fn str_trim(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    if let Some(sid) = this.as_str_id() {
        let s = vm.heap.str_ref(sid);
        let bytes = s.as_bytes();
        if bytes.is_empty() {
            return Ok(this);
        }
        let f = bytes[0];
        let l = bytes[bytes.len() - 1];
        if f > b' ' && f < 0x80 && l > b' ' && l < 0x80 {
            return Ok(this);
        }
        let trimmed = trim_str_fast(s, true, true);
        if trimmed.len() == s.len() {
            return Ok(this);
        }
        return Ok(SmallSub::from_str(trimmed).alloc(vm));
    }
    let s = require_str_this(vm, this)?;
    let trimmed = trim_str_fast(&s, true, true);
    Ok(SmallSub::from_str(trimmed).alloc(vm))
}

fn str_trim_start(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    if let Some(sid) = this.as_str_id() {
        let s = vm.heap.str_ref(sid);
        let bytes = s.as_bytes();
        if bytes.is_empty() {
            return Ok(this);
        }
        let f = bytes[0];
        if f > b' ' && f < 0x80 {
            return Ok(this);
        }
        let trimmed = trim_str_fast(s, true, false);
        if trimmed.len() == s.len() {
            return Ok(this);
        }
        return Ok(SmallSub::from_str(trimmed).alloc(vm));
    }
    let s = require_str_this(vm, this)?;
    let trimmed = trim_str_fast(&s, true, false);
    Ok(SmallSub::from_str(trimmed).alloc(vm))
}

fn str_trim_end(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    if let Some(sid) = this.as_str_id() {
        let s = vm.heap.str_ref(sid);
        let bytes = s.as_bytes();
        if bytes.is_empty() {
            return Ok(this);
        }
        let l = bytes[bytes.len() - 1];
        if l > b' ' && l < 0x80 {
            return Ok(this);
        }
        let trimmed = trim_str_fast(s, false, true);
        if trimmed.len() == s.len() {
            return Ok(this);
        }
        return Ok(SmallSub::from_str(trimmed).alloc(vm));
    }
    let s = require_str_this(vm, this)?;
    let trimmed = trim_str_fast(&s, false, true);
    Ok(SmallSub::from_str(trimmed).alloc(vm))
}

/// Fast UTF-8 lowercase that handles ASCII bytes and already-lowercase Latin-1 (`U+00E0..=U+00FF`)
/// plus General Punctuation (`U+2000..=U+203F`, e.g. `—`/`–`/quotes) in a single byte scan,
/// falling back to `str::to_lowercase()` for any other non-ASCII code point (Greek sigma, etc.).
#[inline]
fn fast_to_lowercase_str(s: &str) -> Option<String> {
    let bytes = s.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut has_upper = false;
    while i < len {
        let b = bytes[i];
        if b < 0x80 {
            if b.is_ascii_uppercase() {
                has_upper = true;
            }
            i += 1;
        } else if b == 0xC3 && i + 1 < len && bytes[i + 1] >= 0xA0 && bytes[i + 1] <= 0xBF {
            // U+00E0..=U+00FF (à..ÿ, ÷): all lowercase or uncased, 100% unchanged by toLowerCase!
            i += 2;
        } else if b == 0xE2
            && i + 2 < len
            && bytes[i + 1] == 0x80
            && bytes[i + 2] >= 0x80
            && bytes[i + 2] <= 0xBF
        {
            // U+2000..=U+203F (General Punctuation: em-dash, en-dash, spaces, quotes): uncased!
            i += 3;
        } else {
            return Some(s.to_lowercase());
        }
    }
    if !has_upper {
        return None;
    }
    let mut out = Vec::with_capacity(len);
    for &b in bytes {
        out.push(if b.is_ascii_uppercase() { b | 0x20 } else { b });
    }
    // SAFETY: ASCII `A..=Z` -> `a..=z` never touches bytes `>= 0x80`, preserving valid UTF-8.
    Some(unsafe { String::from_utf8_unchecked(out) })
}

fn str_to_lower(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    if let Some(sid) = this.as_str_id() {
        let s = vm.heap.str_ref(sid);
        let bytes = s.as_bytes();
        let len = bytes.len();
        if len <= 256 {
            // Single-pass stack lowercase for short/medium strings (zero intermediate Vec/String alloc!)
            let mut buf = MaybeUninit::<[u8; 256]>::uninit();
            let dst = buf.as_mut_ptr() as *mut u8;
            let mut i = 0usize;
            let mut has_upper = false;
            let mut need_full_unicode = false;
            while i < len {
                let b = bytes[i];
                if b < 0x80 {
                    let lb = if b.is_ascii_uppercase() {
                        has_upper = true;
                        b | 0x20
                    } else {
                        b
                    };
                    unsafe { *dst.add(i) = lb };
                    i += 1;
                } else if b == 0xC3 && i + 1 < len && bytes[i + 1] >= 0xA0 && bytes[i + 1] <= 0xBF {
                    unsafe {
                        *dst.add(i) = b;
                        *dst.add(i + 1) = bytes[i + 1];
                    }
                    i += 2;
                } else if b == 0xE2
                    && i + 2 < len
                    && bytes[i + 1] == 0x80
                    && bytes[i + 2] >= 0x80
                    && bytes[i + 2] <= 0xBF
                {
                    unsafe {
                        *dst.add(i) = b;
                        *dst.add(i + 1) = bytes[i + 1];
                        *dst.add(i + 2) = bytes[i + 2];
                    }
                    i += 3;
                } else {
                    need_full_unicode = true;
                    break;
                }
            }
            if !need_full_unicode {
                if !has_upper {
                    return Ok(this);
                }
                let out_s = unsafe {
                    std::str::from_utf8_unchecked(std::slice::from_raw_parts(dst, len))
                };
                return Ok(Value::from_str_id(vm.heap.alloc_str(out_s)));
            }
            let lower = s.to_lowercase();
            return Ok(Value::from_str_id(vm.heap.alloc_string(lower)));
        }
        let Some(lower) = fast_to_lowercase_str(s) else {
            return Ok(this);
        };
        return Ok(Value::from_str_id(vm.heap.alloc_string(lower)));
    }
    let s = require_str_this(vm, this)?;
    let out = fast_to_lowercase_str(&s).unwrap_or(s);
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn str_to_upper(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    if let Some(sid) = this.as_str_id() {
        let s = vm.heap.str_ref(sid);
        let bytes = s.as_bytes();
        if bytes.is_ascii() {
            if !bytes.iter().any(|b| b.is_ascii_lowercase()) {
                return Ok(this);
            }
            let mut out = Vec::with_capacity(bytes.len());
            for &b in bytes {
                out.push(if b.is_ascii_lowercase() { b & !0x20 } else { b });
            }
            let out_s = unsafe { String::from_utf8_unchecked(out) };
            return Ok(Value::from_str_id(vm.heap.alloc_string(out_s)));
        }
        let out = s.to_uppercase();
        return Ok(Value::from_str_id(vm.heap.alloc_string(out)));
    }
    let s = require_str_this(vm, this)?.to_uppercase();
    Ok(Value::from_str_id(vm.heap.alloc_string(s)))
}

fn str_char_at(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let s = require_str_this(vm, this)?;
    let pos_f = match args.first().copied() {
        Some(v) => to_integer_or_infinity(vm, v)?,
        None => 0.0,
    };
    if !pos_f.is_finite() || pos_f < 0.0 {
        return Ok(Value::from_str_id(0));
    }
    let idx = pos_f as usize;
    if s.is_ascii() {
        let Some(&b) = s.as_bytes().get(idx) else {
            return Ok(Value::from_str_id(0));
        };
        let buf = [b];
        let cs = unsafe { std::str::from_utf8_unchecked(&buf) };
        return Ok(Value::from_str_id(vm.heap.alloc_str(cs)));
    }
    if let Some(ch) = s.chars().nth(idx) {
        let mut buf = [0u8; 4];
        Ok(Value::from_str_id(vm.heap.alloc_str(ch.encode_utf8(&mut buf))))
    } else {
        Ok(Value::from_str_id(0))
    }
}

fn str_char_code_at(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let s = require_str_this(vm, this)?;
    let pos_f = match args.first().copied() {
        Some(v) => to_integer_or_infinity(vm, v)?,
        None => 0.0,
    };
    if !pos_f.is_finite() || pos_f < 0.0 {
        return Ok(Value::NAN);
    }
    let idx = pos_f as usize;
    if s.is_ascii() {
        return match s.as_bytes().get(idx) {
            Some(&b) => Ok(Value::from_int(b as i32)),
            None => Ok(Value::NAN),
        };
    }
    if let Some(unit) = s.encode_utf16().nth(idx) {
        Ok(Value::from_int(unit as i32))
    } else {
        Ok(Value::NAN)
    }
}

fn str_code_point_at(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let s = require_str_this(vm, this)?;
    let pos_f = match args.first().copied() {
        Some(v) => to_integer_or_infinity(vm, v)?,
        None => 0.0,
    };
    if !pos_f.is_finite() || pos_f < 0.0 {
        return Ok(Value::UNDEFINED);
    }
    let target = pos_f as usize;
    if s.is_ascii() {
        return match s.as_bytes().get(target) {
            Some(&b) => Ok(Value::from_int(b as i32)),
            None => Ok(Value::UNDEFINED),
        };
    }
    let mut utf16_pos = 0usize;
    for ch in s.chars() {
        let len_u16 = ch.len_utf16();
        if utf16_pos == target {
            return Ok(Value::from_int(ch as u32 as i32));
        }
        if len_u16 == 2 && utf16_pos + 1 == target {
            let mut buf = [0u16; 2];
            ch.encode_utf16(&mut buf);
            return Ok(Value::from_int(buf[1] as i32));
        }
        utf16_pos += len_u16;
    }
    Ok(Value::UNDEFINED)
}

fn str_match(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    str_match_inner(vm, this, args, true)
}

fn str_match_inner(
    vm: &mut Vm,
    this: Value,
    args: &[Value],
    dispatch_sym: bool,
) -> Result<Value, Value> {
    if this.is_nullish() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "String.prototype.match called on null or undefined",
        ));
    }
    let rx_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    if dispatch_sym {
        if rx_arg.is_obj() {
            let matcher = get_sym_prop_val(vm, rx_arg, SYM_MATCH)?;
            if !matcher.is_nullish() {
                if !is_callable(vm, matcher) {
                    return Err(throw_error_kind(vm, "TypeError", "Symbol.match is not a function"));
                }
                return vm.call_value(matcher, rx_arg, &[this]);
            }
        }
        let s = require_str_this(vm, this)?;
        let s_val = Value::from_str_id(vm.heap.alloc_string(s));
        let rx = regexp_ctor_fn(vm, Value::UNDEFINED, &[rx_arg, Value::UNDEFINED])?;
        let matcher = get_sym_prop_val(vm, rx, SYM_MATCH)?;
        if !is_callable(vm, matcher) {
            return Err(throw_error_kind(vm, "TypeError", "Symbol.match is not a function"));
        }
        return vm.call_value(matcher, rx, &[s_val]);
    }
    let s = require_str_this(vm, this)?;
    let (pat, flags_raw, rx_extra) = if let Some(oid) = rx_arg.as_obj_id() {
        let obj = vm.heap.objects[oid as usize];
        if obj.kind == ObjKind::RegExp {
            let r = &vm.heap.regexps[obj.extra as usize];
            (r.pattern.clone(), r.flags.clone(), Some(obj.extra as usize))
        } else {
            (to_string_checked(vm, rx_arg)?.into_boxed_str(), Box::from(""), None)
        }
    } else if rx_arg.is_undefined() {
        (Box::from(""), Box::from(""), None)
    } else {
        (to_string_checked(vm, rx_arg)?.into_boxed_str(), Box::from(""), None)
    };
    let compiled = regexp_engine::CompiledRegex::compile(&pat, &flags_raw)
        .map_err(|e| throw_error_kind(vm, "SyntaxError", e))?;
    let input = regexp_engine::InputText::new(&s);
    if !compiled.flags.global {
        let start_u16 = if compiled.flags.sticky {
            rx_extra.map_or(0, |ex| vm.heap.regexps[ex].last_index)
        } else {
            0
        };
        let m_opt = input
            .utf16_to_char_pos(start_u16)
            .and_then(|cp| compiled.find_from(&input, cp, compiled.flags.sticky));
        if let Some(ex) = rx_extra {
            if compiled.flags.sticky {
                vm.heap.regexps[ex].last_index =
                    m_opt.as_ref().map_or(0, |m| input.utf16_offsets[m.end]);
            }
        }
        return match m_opt {
            Some(m) => Ok(build_regexp_match_array(vm, &input, &compiled, &m)),
            None => Ok(Value::NULL),
        };
    }
    if let Some(ex) = rx_extra {
        vm.heap.regexps[ex].last_index = 0;
    }
    let mut results = Vec::new();
    let mut pos = 0usize;
    let len = input.chars.len();
    loop {
        let Some(m) = compiled.find_from(&input, pos, compiled.flags.sticky) else {
            break;
        };
        let matched = input.slice(m.start, m.end);
        results.push(Value::from_str_id(vm.heap.alloc_str(matched)));
        if m.end == m.start {
            if m.end >= len {
                break;
            }
            pos = m.end + 1;
        } else {
            pos = m.end;
        }
    }
    if let Some(ex) = rx_extra {
        vm.heap.regexps[ex].last_index = 0;
    }
    if results.is_empty() {
        Ok(Value::NULL)
    } else {
        Ok(Value::from_obj_id(vm.heap.alloc_array(results)))
    }
}

fn str_match_all(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    str_match_all_inner(vm, this, args, true)
}

fn str_match_all_inner(
    vm: &mut Vm,
    this: Value,
    args: &[Value],
    dispatch_sym: bool,
) -> Result<Value, Value> {
    if this.is_nullish() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "String.prototype.matchAll called on null or undefined",
        ));
    }
    let rx_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    if dispatch_sym {
        if rx_arg.is_obj() {
            if is_regexp_es(vm, rx_arg)? {
                let oid = rx_arg.as_obj_id().unwrap();
                let fl = get_prop_atom_checked(vm, oid, atoms::FLAGS)?;
                if fl.is_nullish() {
                    return Err(throw_error_kind(
                        vm,
                        "TypeError",
                        "String.prototype.matchAll called with a RegExp whose flags is null or undefined",
                    ));
                }
                let fs = to_string_checked(vm, fl)?;
                if !fs.contains('g') {
                    return Err(throw_error_kind(
                        vm,
                        "TypeError",
                        "String.prototype.matchAll called with a non-global RegExp argument",
                    ));
                }
            }
            let matcher = get_sym_prop_val(vm, rx_arg, SYM_MATCH_ALL)?;
            if !matcher.is_nullish() {
                if !is_callable(vm, matcher) {
                    return Err(throw_error_kind(vm, "TypeError", "Symbol.matchAll is not a function"));
                }
                return vm.call_value(matcher, rx_arg, &[this]);
            }
        }
        let s = require_str_this(vm, this)?;
        let s_val = Value::from_str_id(vm.heap.alloc_string(s));
        let g_val = Value::from_str_id(vm.heap.alloc_str("g"));
        let rx = regexp_ctor_fn(vm, Value::UNDEFINED, &[rx_arg, g_val])?;
        let matcher = get_sym_prop_val(vm, rx, SYM_MATCH_ALL)?;
        if !is_callable(vm, matcher) {
            return Err(throw_error_kind(vm, "TypeError", "Symbol.matchAll is not a function"));
        }
        return vm.call_value(matcher, rx, &[s_val]);
    }
    let s = require_str_this(vm, this)?;
    let (pat, flags_raw, start_u16) = if let Some(oid) = rx_arg.as_obj_id() {
        let obj = vm.heap.objects[oid as usize];
        if obj.kind == ObjKind::RegExp {
            let r = &vm.heap.regexps[obj.extra as usize];
            (r.pattern.clone(), r.flags.clone(), r.last_index)
        } else {
            (to_string_checked(vm, rx_arg)?.into_boxed_str(), Box::from("g"), 0)
        }
    } else if rx_arg.is_undefined() {
        (Box::from(""), Box::from("g"), 0)
    } else {
        (to_string_checked(vm, rx_arg)?.into_boxed_str(), Box::from("g"), 0)
    };
    let compiled = regexp_engine::CompiledRegex::compile(&pat, &flags_raw)
        .map_err(|e| throw_error_kind(vm, "SyntaxError", e))?;
    let input = regexp_engine::InputText::new(&s);
    let mut matches = Vec::new();
    if let Some(mut pos) = input.utf16_to_char_pos(start_u16) {
        let len = input.chars.len();
        loop {
            let Some(m) = compiled.find_from(&input, pos, compiled.flags.sticky) else {
                break;
            };
            matches.push(build_regexp_match_array(vm, &input, &compiled, &m));
            if !compiled.flags.global {
                break;
            }
            if m.end == m.start {
                if m.end >= len {
                    break;
                }
                pos = m.end + 1;
            } else {
                pos = m.end;
            }
        }
    }
    let arr_target = Value::from_obj_id(vm.heap.alloc_array(matches.clone()));
    Ok(alloc_builtin_iterator(
        vm,
        "\x01regexp_str_iter_proto",
        arr_target,
        ITER_MODE_ARR_VALUES,
        Some(matches),
    ))
}

fn str_search(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    str_search_inner(vm, this, args, true)
}

fn str_search_inner(
    vm: &mut Vm,
    this: Value,
    args: &[Value],
    dispatch_sym: bool,
) -> Result<Value, Value> {
    if this.is_nullish() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "String.prototype.search called on null or undefined",
        ));
    }
    let rx_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    if dispatch_sym {
        if rx_arg.is_obj() {
            let searcher = get_sym_prop_val(vm, rx_arg, SYM_SEARCH)?;
            if !searcher.is_nullish() {
                if !is_callable(vm, searcher) {
                    return Err(throw_error_kind(vm, "TypeError", "Symbol.search is not a function"));
                }
                return vm.call_value(searcher, rx_arg, &[this]);
            }
        }
        let s = require_str_this(vm, this)?;
        let s_val = Value::from_str_id(vm.heap.alloc_string(s));
        let rx = regexp_ctor_fn(vm, Value::UNDEFINED, &[rx_arg, Value::UNDEFINED])?;
        let searcher = get_sym_prop_val(vm, rx, SYM_SEARCH)?;
        if !is_callable(vm, searcher) {
            return Err(throw_error_kind(vm, "TypeError", "Symbol.search is not a function"));
        }
        return vm.call_value(searcher, rx, &[s_val]);
    }
    let s = require_str_this(vm, this)?;
    let (pat, flags_raw) = if let Some(oid) = rx_arg.as_obj_id() {
        let obj = vm.heap.objects[oid as usize];
        if obj.kind == ObjKind::RegExp {
            let r = &vm.heap.regexps[obj.extra as usize];
            (r.pattern.clone(), r.flags.clone())
        } else {
            (to_string_checked(vm, rx_arg)?.into_boxed_str(), Box::from(""))
        }
    } else if rx_arg.is_undefined() {
        (Box::from(""), Box::from(""))
    } else {
        (to_string_checked(vm, rx_arg)?.into_boxed_str(), Box::from(""))
    };
    let compiled = regexp_engine::CompiledRegex::compile(&pat, &flags_raw)
        .map_err(|e| throw_error_kind(vm, "SyntaxError", e))?;
    let input = regexp_engine::InputText::new(&s);
    match compiled.find_from(&input, 0, compiled.flags.sticky) {
        Some(m) => Ok(Value::from_int(input.utf16_offsets[m.start] as i32)),
        None => Ok(Value::from_int(-1)),
    }
}

fn invoke_replacer_for_match(
    vm: &mut Vm,
    repl_val: Value,
    repl_is_fn: bool,
    repl_str: &str,
    orig_val: Value,
    input: &regexp_engine::InputText<'_>,
    compiled: Option<&regexp_engine::CompiledRegex>,
    m_start: usize,
    m_end: usize,
    captures: &[Option<(usize, usize)>],
) -> Result<String, Value> {
    if repl_is_fn {
        let matched = input.slice(m_start, m_end);
        let mut call_args = Vec::with_capacity(captures.len() + 4);
        call_args.push(Value::from_str_id(vm.heap.alloc_str(matched)));
        for cap in captures {
            match cap {
                Some((cs, ce)) => {
                    let cs_str = input.slice(*cs, *ce);
                    call_args.push(Value::from_str_id(vm.heap.alloc_str(cs_str)));
                }
                None => call_args.push(Value::UNDEFINED),
            }
        }
        call_args.push(Value::from_int(input.utf16_offsets[m_start] as i32));
        call_args.push(orig_val);
        if let Some(c) = compiled {
            if c.has_named_groups() {
                call_args.push(build_regexp_groups_obj(vm, input, c, captures));
            }
        }
        let ret = vm.call_value(repl_val, Value::UNDEFINED, &call_args)?;
        to_string_checked(vm, ret)
    } else {
        let group_names = compiled.map(|c| c.group_names.as_slice()).unwrap_or(&[]);
        Ok(regexp_engine::expand_substitution(
            repl_str,
            input,
            m_start,
            m_end,
            captures,
            group_names,
        ))
    }
}

fn str_replace_impl(
    vm: &mut Vm,
    this: Value,
    args: &[Value],
    all: bool,
    dispatch_sym: bool,
) -> Result<Value, Value> {
    if this.is_nullish() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "String.prototype.replace called on null or undefined",
        ));
    }
    let search_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let repl_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let repl_is_fn = is_callable(vm, repl_arg);

    if dispatch_sym && search_arg.is_obj() {
        if all && is_regexp_es(vm, search_arg)? {
            let oid = search_arg.as_obj_id().unwrap();
            let fl = get_prop_atom_checked(vm, oid, atoms::FLAGS)?;
            if fl.is_nullish() {
                return Err(throw_error_kind(
                    vm,
                    "TypeError",
                    "String.prototype.replaceAll called with a RegExp whose flags is null or undefined",
                ));
            }
            let fs = to_string_checked(vm, fl)?;
            if !fs.contains('g') {
                return Err(throw_error_kind(
                    vm,
                    "TypeError",
                    "String.prototype.replaceAll called with a non-global RegExp argument",
                ));
            }
        }
        let replacer = get_sym_prop_val(vm, search_arg, SYM_REPLACE)?;
        if !replacer.is_nullish() {
            if !is_callable(vm, replacer) {
                return Err(throw_error_kind(vm, "TypeError", "Symbol.replace is not a function"));
            }
            return vm.call_value(replacer, search_arg, &[this, repl_arg]);
        }
    }

    let is_regexp = search_arg
        .as_obj_id()
        .is_some_and(|oid| vm.heap.objects[oid as usize].kind == ObjKind::RegExp);

    if is_regexp {
        let oid = search_arg.as_obj_id().unwrap();
        let ex = vm.heap.objects[oid as usize].extra as usize;
        let pat = vm.heap.regexps[ex].pattern.clone();
        let flags_raw = vm.heap.regexps[ex].flags.clone();
        let compiled = regexp_engine::CompiledRegex::compile(&pat, &flags_raw)
            .map_err(|e| throw_error_kind(vm, "SyntaxError", e))?;
        if all && !compiled.flags.global {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                "String.prototype.replaceAll called with a non-global RegExp argument",
            ));
        }
        let s = require_str_this(vm, this)?;
        let orig_val = if this.is_str() {
            this
        } else {
            Value::from_str_id(vm.heap.alloc_str(&s))
        };
        let repl_str = if repl_is_fn {
            String::new()
        } else {
            to_string_checked(vm, repl_arg)?
        };
        let input = regexp_engine::InputText::new(&s);
        let global = compiled.flags.global;
        let sticky = compiled.flags.sticky;

        if global {
            vm.heap.regexps[ex].last_index = 0;
        }
        let start_u16 = if !global && sticky {
            vm.heap.regexps[ex].last_index
        } else {
            0
        };
        let Some(mut search_pos) = input.utf16_to_char_pos(start_u16) else {
            if !global && sticky {
                vm.heap.regexps[ex].last_index = 0;
            }
            return Ok(orig_val);
        };

        let mut matches = Vec::new();
        let len = input.chars.len();
        loop {
            let Some(m) = compiled.find_from(&input, search_pos, sticky) else {
                break;
            };
            matches.push(m);
            if !global {
                if sticky {
                    vm.heap.regexps[ex].last_index =
                        input.utf16_offsets[matches.last().unwrap().end];
                }
                break;
            }
            let last = matches.last().unwrap();
            if last.end == last.start {
                if last.end >= len {
                    break;
                }
                search_pos = last.end + 1;
            } else {
                search_pos = last.end;
            }
        }
        if global {
            vm.heap.regexps[ex].last_index = 0;
        } else if sticky && matches.is_empty() {
            vm.heap.regexps[ex].last_index = 0;
        }
        if matches.is_empty() {
            return Ok(orig_val);
        }

        let mut out = String::with_capacity(s.len());
        let mut cursor = 0usize;
        for m in matches {
            if m.start >= cursor {
                out.push_str(input.slice(cursor, m.start));
                let rep = invoke_replacer_for_match(
                    vm,
                    repl_arg,
                    repl_is_fn,
                    &repl_str,
                    orig_val,
                    &input,
                    Some(&compiled),
                    m.start,
                    m.end,
                    &m.captures,
                )?;
                out.push_str(&rep);
                cursor = m.end;
            }
        }
        out.push_str(input.slice(cursor, len));
        return Ok(Value::from_str_id(vm.heap.alloc_string(out)));
    }

    // String search fast path (no function replacer and no `$` substitution sequences, primitive strings only)
    if !repl_is_fn {
        if let (Some(s_id), Some(search_id), Some(repl_id)) =
            (this.as_str_id(), search_arg.as_str_id(), repl_arg.as_str_id())
        {
            let s = vm.heap.str_ref(s_id);
            let search = vm.heap.str_ref(search_id);
            let repl = vm.heap.str_ref(repl_id);
            if !repl.as_bytes().contains(&b'$') && (!all || !search.is_empty()) {
                let sb = s.as_bytes();
                let nb = search.as_bytes();
                let rb = repl.as_bytes();
                if nb.len() == 1 && nb[0] < 0x80 {
                    let needle = nb[0];
                    let Some(first) = sb.iter().position(|&b| b == needle) else {
                        return Ok(this);
                    };
                    if !all {
                        let mut out = Vec::with_capacity(sb.len() - 1 + rb.len());
                        out.extend_from_slice(&sb[..first]);
                        out.extend_from_slice(rb);
                        out.extend_from_slice(&sb[first + 1..]);
                        let out_s = unsafe { String::from_utf8_unchecked(out) };
                        return Ok(Value::from_str_id(vm.heap.alloc_string(out_s)));
                    }
                    let mut count = 1usize;
                    for &b in &sb[first + 1..] {
                        if b == needle {
                            count += 1;
                        }
                    }
                    let new_len = sb.len() - count + count * rb.len();
                    if new_len <= 256 {
                        let mut stack = MaybeUninit::<[u8; 256]>::uninit();
                        let dst = stack.as_mut_ptr() as *mut u8;
                        let mut wp = 0usize;
                        unsafe {
                            std::ptr::copy_nonoverlapping(sb.as_ptr(), dst, first);
                            wp += first;
                            std::ptr::copy_nonoverlapping(rb.as_ptr(), dst.add(wp), rb.len());
                            wp += rb.len();
                            let mut cur = first + 1;
                            while cur < sb.len() {
                                if let Some(rel) = sb[cur..].iter().position(|&b| b == needle) {
                                    std::ptr::copy_nonoverlapping(sb.as_ptr().add(cur), dst.add(wp), rel);
                                    wp += rel;
                                    std::ptr::copy_nonoverlapping(rb.as_ptr(), dst.add(wp), rb.len());
                                    wp += rb.len();
                                    cur += rel + 1;
                                } else {
                                    let tail = sb.len() - cur;
                                    std::ptr::copy_nonoverlapping(sb.as_ptr().add(cur), dst.add(wp), tail);
                                    wp += tail;
                                    break;
                                }
                            }
                            let out_s = std::str::from_utf8_unchecked(std::slice::from_raw_parts(dst, wp));
                            return Ok(Value::from_str_id(vm.heap.alloc_str(out_s)));
                        }
                    }
                    let mut out = Vec::with_capacity(new_len);
                    out.extend_from_slice(&sb[..first]);
                    out.extend_from_slice(rb);
                    let mut cur = first + 1;
                    while cur < sb.len() {
                        if let Some(rel) = sb[cur..].iter().position(|&b| b == needle) {
                            out.extend_from_slice(&sb[cur..cur + rel]);
                            out.extend_from_slice(rb);
                            cur += rel + 1;
                        } else {
                            out.extend_from_slice(&sb[cur..]);
                            break;
                        }
                    }
                    let out_s = unsafe { String::from_utf8_unchecked(out) };
                    return Ok(Value::from_str_id(vm.heap.alloc_string(out_s)));
                }
                if nb.is_empty() {
                    // `!all`: prepend `repl` at index 0
                    let mut out = String::with_capacity(rb.len() + sb.len());
                    out.push_str(repl);
                    out.push_str(s);
                    return Ok(Value::from_str_id(vm.heap.alloc_string(out)));
                }
                let Some(first) = s.find(search) else {
                    return Ok(this);
                };
                if !all {
                    let mut out = String::with_capacity(s.len() - search.len() + repl.len());
                    out.push_str(&s[..first]);
                    out.push_str(repl);
                    out.push_str(&s[first + search.len()..]);
                    return Ok(Value::from_str_id(vm.heap.alloc_string(out)));
                }
                let mut out = String::with_capacity(s.len() + repl.len());
                out.push_str(&s[..first]);
                out.push_str(repl);
                let mut cur = first + search.len();
                while let Some(rel) = s[cur..].find(search) {
                    out.push_str(&s[cur..cur + rel]);
                    out.push_str(repl);
                    cur += rel + search.len();
                }
                out.push_str(&s[cur..]);
                return Ok(Value::from_str_id(vm.heap.alloc_string(out)));
            }
        }
    }

    // General string search path (supports `$&`, `` $` ``, `$'`, `$$`, function replacer, and empty search in replaceAll)
    let s = require_str_this(vm, this)?;
    let orig_val = if this.is_str() {
        this
    } else {
        Value::from_str_id(vm.heap.alloc_str(&s))
    };
    let search = to_string_checked(vm, search_arg)?;
    let repl_str = if repl_is_fn {
        String::new()
    } else {
        to_string_checked(vm, repl_arg)?
    };
    let input = regexp_engine::InputText::new(&s);
    let search_chars = search.chars().count();
    let len = input.chars.len();

    let mut positions: Vec<(usize, usize)> = Vec::new();
    if search.is_empty() {
        if all {
            for i in 0..=len {
                positions.push((i, i));
            }
        } else {
            positions.push((0, 0));
        }
    } else {
        let mut byte_cursor = 0usize;
        while byte_cursor <= s.len() {
            let Some(rel) = s[byte_cursor..].find(&search) else {
                break;
            };
            let b_start = byte_cursor + rel;
            let c_start = input.byte_offsets.binary_search(&b_start).unwrap_or(0);
            let c_end = c_start + search_chars;
            positions.push((c_start, c_end));
            if !all {
                break;
            }
            byte_cursor = b_start + search.len();
        }
    }
    if positions.is_empty() {
        return Ok(orig_val);
    }

    let mut out = String::with_capacity(s.len());
    let mut cursor = 0usize;
    for (m_start, m_end) in positions {
        out.push_str(input.slice(cursor, m_start));
        let rep = invoke_replacer_for_match(
            vm,
            repl_arg,
            repl_is_fn,
            &repl_str,
            orig_val,
            &input,
            None,
            m_start,
            m_end,
            &[],
        )?;
        out.push_str(&rep);
        cursor = m_end;
    }
    out.push_str(input.slice(cursor, len));
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn str_replace(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    str_replace_impl(vm, this, args, false, true)
}

fn str_replace_all(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    str_replace_impl(vm, this, args, true, true)
}

fn str_concat(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let mut out = require_str_this(vm, this)?;
    for &a in args {
        out.push_str(&to_string_checked(vm, a)?);
    }
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn str_at(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let s = require_str_this(vm, this)?;
    let rel = to_integer_or_infinity(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    if !rel.is_finite() {
        return Ok(Value::UNDEFINED);
    }
    if s.is_ascii() {
        let len = s.len() as f64;
        let k = if rel < 0.0 { len + rel } else { rel };
        if k < 0.0 || k >= len {
            return Ok(Value::UNDEFINED);
        }
        let b = s.as_bytes()[k as usize];
        let buf = [b];
        let cs = unsafe { std::str::from_utf8_unchecked(&buf) };
        return Ok(Value::from_str_id(vm.heap.alloc_str(cs)));
    }
    let len = s.chars().count() as f64;
    let k = if rel < 0.0 { len + rel } else { rel };
    if k < 0.0 || k >= len {
        return Ok(Value::UNDEFINED);
    }
    let ch = s.chars().nth(k as usize).unwrap();
    let mut buf = [0u8; 4];
    Ok(Value::from_str_id(vm.heap.alloc_str(ch.encode_utf8(&mut buf))))
}

// ---------- Number & Global Numeric Helpers ----------

#[inline]
fn unwrap_number_this(vm: &mut Vm, this: Value, method: &str) -> Result<Value, Value> {
    if this.is_number() {
        return Ok(this);
    }
    if let Some(p) = unbox_primitive(vm, this) {
        if p.is_number() {
            return Ok(p);
        }
    }
    Err(throw_error_kind(
        vm,
        "TypeError",
        format!("Number.prototype.{method} requires that 'this' be a Number"),
    ))
}

#[inline]
fn unwrap_bool_this(vm: &mut Vm, this: Value, method: &str) -> Result<bool, Value> {
    if let Some(b) = this.as_bool() {
        return Ok(b);
    }
    if let Some(p) = unbox_primitive(vm, this) {
        if let Some(b) = p.as_bool() {
            return Ok(b);
        }
    }
    Err(throw_error_kind(
        vm,
        "TypeError",
        format!("Boolean.prototype.{method} requires that 'this' be a Boolean"),
    ))
}

fn number_ctor_fn(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let n = match args.first().copied() {
        Some(v) => {
            let prim = to_primitive_hint(vm, v, PrimHint::Number)?;
            if let Some(bid) = prim.as_bigint_id() {
                vm.heap.bigints[bid as usize].to_f64()
            } else {
                to_number_checked(vm, prim)?
            }
        }
        None => 0.0,
    };
    Ok(Value::from_number(n))
}

fn boolean_ctor_fn(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_bool(args.first().is_some_and(|&v| vm.is_truthy(v))))
}

fn bool_to_string(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let b = unwrap_bool_this(vm, this, "toString")?;
    Ok(Value::from_str_id(vm.heap.alloc_str(if b { "true" } else { "false" })))
}

fn bool_value_of(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let b = unwrap_bool_this(vm, this, "valueOf")?;
    Ok(Value::from_bool(b))
}

fn num_value_of(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    unwrap_number_this(vm, this, "valueOf")
}

/// Stack-buffer `i32` radix formatter (max 33 bytes for `i32::MIN` in base 2). Zero heap allocations!
#[inline]
fn format_i32_radix(n: i32, radix: u32, buf: &mut [u8; 36]) -> &str {
    const DIGITS: &[u8; 36] = b"0123456789abcdefghijklmnopqrstuvwxyz";
    if n == 0 {
        buf[35] = b'0';
        // SAFETY: b'0' is valid ASCII.
        return unsafe { std::str::from_utf8_unchecked(&buf[35..36]) };
    }
    let neg = n < 0;
    let mut mag: u32 = n.unsigned_abs();
    let mut pos = buf.len();
    while mag > 0 {
        pos -= 1;
        buf[pos] = DIGITS[(mag % radix) as usize];
        mag /= radix;
    }
    if neg {
        pos -= 1;
        buf[pos] = b'-';
    }
    // SAFETY: all written bytes are ASCII digits or '-'.
    unsafe { std::str::from_utf8_unchecked(&buf[pos..]) }
}

fn num_to_string(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let this = unwrap_number_this(vm, this, "toString")?;
    let radix = match args.first().copied() {
        Some(v) if !v.is_undefined() => {
            let f = to_integer_or_infinity(vm, v)?;
            if !f.is_finite() || !(2.0..=36.0).contains(&f) {
                return Err(throw_error_kind(
                    vm,
                    "RangeError",
                    "toString() radix must be between 2 and 36",
                ));
            }
            f as i32
        }
        _ => 10,
    };
    if let Some(i) = this.as_int() {
        let mut buf = [0u8; 36];
        let s = format_i32_radix(i, radix as u32, &mut buf);
        return Ok(Value::from_str_id(vm.heap.alloc_str(s)));
    }
    let n = vm.to_number(this);
    if radix == 10 || !n.is_finite() {
        let s = crate::value::format_js_number(n);
        return Ok(Value::from_str_id(vm.heap.alloc_string(s)));
    }
    if n == 0.0 {
        return Ok(Value::from_str_id(vm.heap.alloc_str("0")));
    }
    if n.fract() == 0.0 && n >= (i32::MIN as f64) && n <= (i32::MAX as f64) {
        let mut buf = [0u8; 36];
        let s = format_i32_radix(n as i32, radix as u32, &mut buf);
        return Ok(Value::from_str_id(vm.heap.alloc_str(s)));
    }
    let s = format_radix_number(n, radix as u32);
    Ok(Value::from_str_id(vm.heap.alloc_string(s)))
}

fn format_radix_number(n: f64, radix: u32) -> String {
    const DIGITS: &[u8] = b"0123456789abcdefghijklmnopqrstuvwxyz";
    if n == 0.0 {
        return "0".to_owned();
    }
    let neg = n < 0.0;
    let abs = n.abs();
    let r_f64 = radix as f64;
    let mut buf = Vec::new();
    let mut int_f = abs.trunc();
    if int_f == 0.0 {
        buf.push(b'0');
    } else if int_f <= (u64::MAX as f64) {
        let mut int_part = int_f as u64;
        while int_part > 0 {
            buf.push(DIGITS[(int_part % radix as u64) as usize]);
            int_part /= radix as u64;
        }
        buf.reverse();
    } else {
        while int_f >= 1.0 {
            let rem = (int_f % r_f64) as usize;
            buf.push(DIGITS[rem.min(35)]);
            int_f = (int_f / r_f64).floor();
        }
        buf.reverse();
    }
    let mut out = String::new();
    if neg {
        out.push('-');
    }
    out.push_str(std::str::from_utf8(&buf).unwrap());
    let mut frac = abs.fract();
    if frac > 0.0 {
        out.push('.');
        for _ in 0..52 {
            frac *= r_f64;
            let d = frac.trunc() as usize;
            out.push(DIGITS[d.min(35)] as char);
            frac -= d as f64;
            if frac <= 1e-12 {
                break;
            }
        }
    }
    out
}

fn num_to_fixed(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let this = unwrap_number_this(vm, this, "toFixed")?;
    let n = this.as_number().unwrap();
    let digits = match args.first().copied() {
        Some(v) if !v.is_undefined() => to_integer_or_infinity(vm, v)?,
        _ => 0.0,
    };
    if !digits.is_finite() || digits < 0.0 || digits > 100.0 {
        return Err(throw_error_kind(
            vm,
            "RangeError",
            "toFixed() digits argument must be between 0 and 100",
        ));
    }
    let s = if !n.is_finite() {
        crate::value::format_js_number(n)
    } else if n == 0.0 {
        let d = digits as usize;
        if d == 0 {
            "0".to_owned()
        } else {
            format!("0.{}", "0".repeat(d))
        }
    } else {
        format!("{:.*}", digits as usize, n)
    };
    Ok(Value::from_str_id(vm.heap.alloc_string(s)))
}

fn normalize_rust_exp(raw: &str) -> String {
    if let Some(ep) = raw.find('e') {
        let (mant, exp_part) = raw.split_at(ep);
        let exp_s = &exp_part[1..];
        if exp_s.starts_with('-') || exp_s.starts_with('+') {
            raw.to_owned()
        } else {
            format!("{mant}e+{exp_s}")
        }
    } else {
        raw.to_owned()
    }
}

fn shortest_decimal_digits_and_exp(abs: f64) -> (String, i32) {
    let mut buf = ryu::Buffer::new();
    let s = buf.format_finite(abs);
    let (mant, base_exp) = if let Some(ep) = s.find('e') {
        (&s[..ep], s[ep + 1..].parse::<i32>().unwrap_or(0))
    } else {
        (s, 0)
    };
    let mut digits = String::with_capacity(mant.len());
    let mut dot_pos: Option<usize> = None;
    for ch in mant.chars() {
        if ch == '.' {
            dot_pos = Some(digits.len());
        } else {
            digits.push(ch);
        }
    }
    let int_digits = dot_pos.unwrap_or(digits.len()) as i32;
    let leading_zeros = digits.bytes().take_while(|&b| b == b'0').count();
    let trimmed = digits[leading_zeros..].trim_end_matches('0');
    if trimmed.is_empty() {
        return ("0".to_owned(), 0);
    }
    let exp = base_exp + int_digits - 1 - (leading_zeros as i32);
    (trimmed.to_owned(), exp)
}

fn num_to_exponential(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let this = unwrap_number_this(vm, this, "toExponential")?;
    let x = this.as_number().unwrap();
    let frac_arg = args.first().copied().filter(|v| !v.is_undefined());
    let frac_num = match frac_arg {
        Some(v) => Some(to_integer_or_infinity(vm, v)?),
        None => None,
    };
    if !x.is_finite() {
        let s = crate::value::format_js_number(x);
        return Ok(Value::from_str_id(vm.heap.alloc_string(s)));
    }
    if let Some(f) = frac_num {
        if !f.is_finite() || f < 0.0 || f > 100.0 {
            return Err(throw_error_kind(
                vm,
                "RangeError",
                "toExponential() argument must be between 0 and 100",
            ));
        }
        let d = f as usize;
        let out = if x == 0.0 {
            if d == 0 {
                "0e+0".to_owned()
            } else {
                format!("0.{}e+0", "0".repeat(d))
            }
        } else {
            normalize_rust_exp(&format!("{x:.*e}", d))
        };
        return Ok(Value::from_str_id(vm.heap.alloc_string(out)));
    }
    let out = if x == 0.0 {
        "0e+0".to_owned()
    } else {
        let neg = x < 0.0;
        let (digits, exp) = shortest_decimal_digits_and_exp(x.abs());
        let mut s = String::new();
        if neg {
            s.push('-');
        }
        s.push_str(&digits[..1]);
        if digits.len() > 1 {
            s.push('.');
            s.push_str(&digits[1..]);
        }
        if exp >= 0 {
            let _ = std::fmt::Write::write_fmt(&mut s, format_args!("e+{exp}"));
        } else {
            let _ = std::fmt::Write::write_fmt(&mut s, format_args!("e{exp}"));
        }
        s
    };
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn num_to_precision(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let this = unwrap_number_this(vm, this, "toPrecision")?;
    let x = this.as_number().unwrap();
    let Some(prec_arg) = args.first().copied().filter(|v| !v.is_undefined()) else {
        let s = crate::value::format_js_number(x);
        return Ok(Value::from_str_id(vm.heap.alloc_string(s)));
    };
    let p_num = to_integer_or_infinity(vm, prec_arg)?;
    if !x.is_finite() {
        let s = crate::value::format_js_number(x);
        return Ok(Value::from_str_id(vm.heap.alloc_string(s)));
    }
    if !p_num.is_finite() || p_num < 1.0 || p_num > 100.0 {
        return Err(throw_error_kind(
            vm,
            "RangeError",
            "toPrecision() argument must be between 1 and 100",
        ));
    }
    let p = p_num as usize;
    if x == 0.0 {
        let s = if p == 1 {
            "0".to_owned()
        } else {
            format!("0.{}", "0".repeat(p - 1))
        };
        return Ok(Value::from_str_id(vm.heap.alloc_string(s)));
    }
    let neg = x < 0.0;
    let abs = x.abs();
    let raw = format!("{abs:.*e}", p - 1);
    let ep = raw.find('e').unwrap();
    let mant = &raw[..ep];
    let e: i32 = raw[ep + 1..].parse().unwrap_or(0);
    let digits: String = mant.chars().filter(|&c| c != '.').collect();
    let mut out = String::new();
    if neg {
        out.push('-');
    }
    if e < -6 || e >= p as i32 {
        out.push_str(&digits[..1]);
        if p > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        if e >= 0 {
            let _ = std::fmt::Write::write_fmt(&mut out, format_args!("e+{e}"));
        } else {
            let _ = std::fmt::Write::write_fmt(&mut out, format_args!("e{e}"));
        }
    } else if e == (p as i32) - 1 {
        out.push_str(&digits);
    } else if e >= 0 {
        let split = (e as usize) + 1;
        out.push_str(&digits[..split]);
        out.push('.');
        out.push_str(&digits[split..]);
    } else {
        out.push_str("0.");
        for _ in 0..((-e - 1) as usize) {
            out.push('0');
        }
        out.push_str(&digits);
    }
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn number_is_integer(_vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let v = args.first().copied().unwrap_or(Value::UNDEFINED);
    let ok = v.as_number().is_some_and(|n| n.is_finite() && n.fract() == 0.0);
    Ok(Value::from_bool(ok))
}

fn number_is_safe_integer(_vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let v = args.first().copied().unwrap_or(Value::UNDEFINED);
    let ok = v
        .as_number()
        .is_some_and(|n| n.is_finite() && n.fract() == 0.0 && n.abs() <= 9007199254740991.0);
    Ok(Value::from_bool(ok))
}

fn number_is_finite(_vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let v = args.first().copied().unwrap_or(Value::UNDEFINED);
    Ok(Value::from_bool(v.as_number().is_some_and(f64::is_finite)))
}

fn number_is_nan(_vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let v = args.first().copied().unwrap_or(Value::UNDEFINED);
    Ok(Value::from_bool(v.as_number().is_some_and(f64::is_nan)))
}

fn global_is_nan(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let n = vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED));
    Ok(Value::from_bool(n.is_nan()))
}

fn global_is_finite(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let n = vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED));
    Ok(Value::from_bool(n.is_finite()))
}

fn global_parse_int(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let s = vm.val_to_rust_string(args.first().copied().unwrap_or(Value::UNDEFINED));
    let mut s = s.trim_start();
    let neg = if let Some(rest) = s.strip_prefix('-') {
        s = rest;
        true
    } else if let Some(rest) = s.strip_prefix('+') {
        s = rest;
        false
    } else {
        false
    };
    let mut radix = args.get(1).map(|&v| vm.to_i32(v)).unwrap_or(0);
    if radix == 0 {
        if let Some(rest) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
            s = rest;
            radix = 16;
        } else {
            radix = 10;
        }
    } else if radix == 16 {
        if let Some(rest) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
            s = rest;
        }
    }
    if !(2..=36).contains(&radix) {
        return Ok(Value::NAN);
    }
    let r = radix as u32;
    let mut acc = 0.0f64;
    let mut count = 0usize;
    for ch in s.chars() {
        let Some(d) = ch.to_digit(r) else { break };
        acc = acc * (r as f64) + (d as f64);
        count += 1;
    }
    if count == 0 {
        return Ok(Value::NAN);
    }
    Ok(Value::from_number(if neg { -acc } else { acc }))
}

fn global_parse_float(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let s = vm.val_to_rust_string(args.first().copied().unwrap_or(Value::UNDEFINED));
    let s = s.trim_start();
    if s.starts_with("Infinity") || s.starts_with("+Infinity") {
        return Ok(Value::from_f64(f64::INFINITY));
    }
    if s.starts_with("-Infinity") {
        return Ok(Value::from_f64(f64::NEG_INFINITY));
    }
    // Find longest valid numeric prefix
    let mut end = 0;
    let bytes = s.as_bytes();
    if matches!(bytes.first(), Some(b'+' | b'-')) {
        end += 1;
    }
    let mut seen_dot = false;
    let mut seen_exp = false;
    while end < bytes.len() {
        match bytes[end] {
            b'0'..=b'9' => end += 1,
            b'.' if !seen_dot && !seen_exp => {
                seen_dot = true;
                end += 1;
            }
            b'e' | b'E' if !seen_exp => {
                seen_exp = true;
                end += 1;
                if matches!(bytes.get(end), Some(b'+' | b'-')) {
                    end += 1;
                }
            }
            _ => break,
        }
    }
    while end > 0 && !bytes[end - 1].is_ascii_digit() && bytes[end - 1] != b'.' {
        end -= 1;
    }
    let val = s[..end].parse::<f64>().unwrap_or(f64::NAN);
    Ok(Value::from_f64(val))
}

// ---------- Math ----------

fn math_floor(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let v = args.first().copied().unwrap_or(Value::UNDEFINED);
    if v.is_int() {
        return Ok(v);
    }
    let n = if let Some(f) = v.as_f64() { f } else { vm.to_number(v) };
    Ok(Value::from_number(n.floor()))
}
fn math_ceil(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let v = args.first().copied().unwrap_or(Value::UNDEFINED);
    if v.is_int() {
        return Ok(v);
    }
    let n = if let Some(f) = v.as_f64() { f } else { vm.to_number(v) };
    Ok(Value::from_number(n.ceil()))
}
fn math_round(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let x = vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED));
    // Exact ECMA-262 Math.round: rounds half toward +Infinity, preserves -0 for [-0.5, -0].
    let r = if !x.is_finite() || x == 0.0 || x.abs() >= 4503599627370496.0 {
        x
    } else if x < 0.0 && x >= -0.5 {
        -0.0
    } else if x > 0.0 && x < 0.5 {
        0.0
    } else if x > 0.0 {
        let f = x.floor();
        if x - f >= 0.5 { f + 1.0 } else { f }
    } else {
        let c = x.ceil();
        let res = if c - x > 0.5 { c - 1.0 } else { c };
        if res == 0.0 { -0.0 } else { res }
    };
    Ok(Value::from_number(r))
}
fn math_abs(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_number(vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED)).abs()))
}
fn math_min(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let mut best = f64::INFINITY;
    let mut has_nan = false;
    for &a in args {
        let n = to_number_checked(vm, a)?;
        if n.is_nan() {
            has_nan = true;
        } else if !has_nan && (n < best || (n == 0.0 && best == 0.0 && n.is_sign_negative())) {
            best = n;
        }
    }
    Ok(if has_nan { Value::NAN } else { Value::from_number(best) })
}
fn math_max(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let mut best = f64::NEG_INFINITY;
    let mut has_nan = false;
    for &a in args {
        let n = to_number_checked(vm, a)?;
        if n.is_nan() {
            has_nan = true;
        } else if !has_nan && (n > best || (n == 0.0 && best == 0.0 && n.is_sign_positive())) {
            best = n;
        }
    }
    Ok(if has_nan { Value::NAN } else { Value::from_number(best) })
}
fn math_sqrt(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_f64(vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED)).sqrt()))
}
fn math_pow(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let a = vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED));
    let b = vm.to_number(args.get(1).copied().unwrap_or(Value::UNDEFINED));
    let r = if b.is_nan() {
        f64::NAN
    } else if b == 0.0 {
        1.0
    } else if a.abs() == 1.0 && b.is_infinite() {
        f64::NAN
    } else {
        a.powf(b)
    };
    Ok(Value::from_number(r))
}
fn math_random(vm: &mut Vm, _this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_f64(vm.next_random()))
}
fn math_log(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_f64(vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED)).ln()))
}
fn math_log2(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_f64(vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED)).log2()))
}
fn math_log10(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_f64(vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED)).log10()))
}
fn math_trunc(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_number(vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED)).trunc()))
}
fn math_sign(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let x = vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED));
    let r = if x.is_nan() || x == 0.0 { x } else if x > 0.0 { 1.0 } else { -1.0 };
    Ok(Value::from_number(r))
}
fn math_imul(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let a = vm.to_i32(args.first().copied().unwrap_or(Value::UNDEFINED));
    let b = vm.to_i32(args.get(1).copied().unwrap_or(Value::UNDEFINED));
    Ok(Value::from_int(a.wrapping_mul(b)))
}
fn math_clz32(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let a = vm.to_i32(args.first().copied().unwrap_or(Value::UNDEFINED)) as u32;
    Ok(Value::from_int(a.leading_zeros() as i32))
}
fn math_sin(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_f64(vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED)).sin()))
}
fn math_cos(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_f64(vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED)).cos()))
}
fn math_exp(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_f64(vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED)).exp()))
}
fn math_cbrt(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_f64(vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED)).cbrt()))
}
fn math_hypot(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    if args.is_empty() {
        return Ok(Value::from_int(0));
    }
    if args.len() == 2 {
        let a = vm.to_number(args[0]);
        let b = vm.to_number(args[1]);
        if a.is_infinite() || b.is_infinite() {
            return Ok(Value::from_f64(f64::INFINITY));
        }
        if a.is_nan() || b.is_nan() {
            return Ok(Value::NAN);
        }
        return Ok(Value::from_number(a.hypot(b)));
    }
    let mut vals = Vec::with_capacity(args.len());
    let mut has_inf = false;
    let mut has_nan = false;
    let mut max_abs = 0.0f64;
    for &a in args {
        let n = vm.to_number(a);
        if n.is_infinite() {
            has_inf = true;
        } else if n.is_nan() {
            has_nan = true;
        } else {
            let abs = n.abs();
            if abs > max_abs {
                max_abs = abs;
            }
            vals.push(abs);
        }
    }
    if has_inf {
        return Ok(Value::from_f64(f64::INFINITY));
    }
    if has_nan {
        return Ok(Value::NAN);
    }
    if max_abs == 0.0 {
        return Ok(Value::from_int(0));
    }
    let mut sum = 0.0f64;
    for v in vals {
        let r = v / max_abs;
        sum += r * r;
    }
    Ok(Value::from_number(max_abs * sum.sqrt()))
}
fn math_tan(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_f64(vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED)).tan()))
}
fn math_asin(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_f64(vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED)).asin()))
}
fn math_acos(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_f64(vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED)).acos()))
}
fn math_atan(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_f64(vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED)).atan()))
}
fn math_atan2(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let y = vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED));
    let x = vm.to_number(args.get(1).copied().unwrap_or(Value::UNDEFINED));
    Ok(Value::from_f64(y.atan2(x)))
}
fn math_fround(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let x = vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED));
    Ok(Value::from_f64((x as f32) as f64))
}
fn f64_to_f16_round(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 || x.is_infinite() {
        return x;
    }
    let bits = x.to_bits();
    let sign = (bits >> 63) & 1;
    let mut exp = ((bits >> 52) & 0x7FF) as i32 - 1023;
    let frac = bits & ((1u64 << 52) - 1);
    let sig = (1u64 << 52) | frac;

    if exp > 15 {
        return if sign != 0 { f64::NEG_INFINITY } else { f64::INFINITY };
    }
    if exp < -25 {
        return if sign != 0 { -0.0 } else { 0.0 };
    }
    if exp >= -14 {
        let mut q = sig >> 42;
        let rem = sig & ((1u64 << 42) - 1);
        let half = 1u64 << 41;
        if rem > half || (rem == half && (q & 1) == 1) {
            q += 1;
            if q == 2048 {
                q = 1024;
                exp += 1;
                if exp > 15 {
                    return if sign != 0 { f64::NEG_INFINITY } else { f64::INFINITY };
                }
            }
        }
        let out_bits = (sign << 63) | (((exp + 1023) as u64) << 52) | ((q & 0x3FF) << 42);
        return f64::from_bits(out_bits);
    }
    // Binary16 subnormal range: exp in -25..=-15
    let shift = (28 - exp) as u32;
    let mut q = sig >> shift;
    let half = 1u64 << (shift - 1);
    let rem = sig & ((1u64 << shift) - 1);
    if rem > half || (rem == half && (q & 1) == 1) {
        q += 1;
    }
    if q == 0 {
        return if sign != 0 { -0.0 } else { 0.0 };
    }
    let mag = (q as f64) * f64::from_bits(((1023 - 24) as u64) << 52);
    if sign != 0 { -mag } else { mag }
}
fn math_f16round(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let x = vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED));
    Ok(Value::from_f64(f64_to_f16_round(x)))
}
fn math_log1p(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_f64(vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED)).ln_1p()))
}
fn math_expm1(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_f64(vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED)).exp_m1()))
}
fn math_asinh(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_f64(vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED)).asinh()))
}
fn math_acosh(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_f64(vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED)).acosh()))
}
fn math_atanh(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_f64(vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED)).atanh()))
}
fn math_sinh(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_f64(vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED)).sinh()))
}
fn math_cosh(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_f64(vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED)).cosh()))
}
fn math_tanh(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_f64(to_number_checked(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?.tanh()))
}

/// Exact Kulisch 2304-bit fixed-point accumulator for ES2026 `Math.sumPrecise(items)`.
fn math_sum_precise(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let items = args.first().copied().unwrap_or(Value::UNDEFINED);
    let mut acc = [0u64; 36]; // bit 0 == 2^-1074, two's complement signed
    let mut all_neg_zero = true;
    let mut has_nan = false;
    let mut has_pos_inf = false;
    let mut has_neg_inf = false;

    for_each_iterable_es(vm, items, |vm, v| {
        let Some(x) = v.as_number() else {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                "Math.sumPrecise requires iterable elements to be numbers",
            ));
        };
        if x.is_nan() {
            has_nan = true;
            return Ok(());
        }
        if x.is_infinite() {
            if x.is_sign_positive() {
                has_pos_inf = true;
            } else {
                has_neg_inf = true;
            }
            return Ok(());
        }
        if x == 0.0 {
            if x.is_sign_positive() {
                all_neg_zero = false;
            }
            return Ok(());
        }
        all_neg_zero = false;
        if has_nan || has_pos_inf || has_neg_inf {
            return Ok(());
        }
        let bits = x.to_bits();
        let neg = (bits >> 63) != 0;
        let exp_raw = ((bits >> 52) & 0x7FF) as i32;
        let frac = bits & ((1u64 << 52) - 1);
        let (sig, bit_pos) = if exp_raw == 0 {
            (frac, 0usize)
        } else {
            ((1u64 << 52) | frac, (exp_raw - 1) as usize)
        };
        let w = bit_pos / 64;
        let sh = bit_pos % 64;
        let lo = sig << sh;
        let hi = if sh == 0 { 0u64 } else { sig >> (64 - sh) };
        if !neg {
            let (s0, c0) = acc[w].overflowing_add(lo);
            acc[w] = s0;
            let (s1, c1a) = acc[w + 1].overflowing_add(hi);
            let (s1b, c1b) = s1.overflowing_add(c0 as u64);
            acc[w + 1] = s1b;
            let mut carry = c1a || c1b;
            let mut idx = w + 2;
            while carry && idx < acc.len() {
                let (s, c) = acc[idx].overflowing_add(1);
                acc[idx] = s;
                carry = c;
                idx += 1;
            }
        } else {
            let (s0, b0) = acc[w].overflowing_sub(lo);
            acc[w] = s0;
            let (s1, b1a) = acc[w + 1].overflowing_sub(hi);
            let (s1b, b1b) = s1.overflowing_sub(b0 as u64);
            acc[w + 1] = s1b;
            let mut borrow = b1a || b1b;
            let mut idx = w + 2;
            while borrow && idx < acc.len() {
                let (s, b) = acc[idx].overflowing_sub(1);
                acc[idx] = s;
                borrow = b;
                idx += 1;
            }
        }
        Ok(())
    })?;

    if has_nan || (has_pos_inf && has_neg_inf) {
        return Ok(Value::NAN);
    }
    if has_pos_inf {
        return Ok(Value::from_f64(f64::INFINITY));
    }
    if has_neg_inf {
        return Ok(Value::from_f64(f64::NEG_INFINITY));
    }

    let is_neg = (acc[acc.len() - 1] >> 63) != 0;
    if is_neg {
        let mut carry = true;
        for w in acc.iter_mut() {
            let inv = !*w;
            let (s, c) = inv.overflowing_add(carry as u64);
            *w = s;
            carry = c;
        }
    }

    // Locate MSB in magnitude `acc`
    let mut top_word = acc.len();
    while top_word > 0 && acc[top_word - 1] == 0 {
        top_word -= 1;
    }
    if top_word == 0 {
        return Ok(Value::from_f64(if all_neg_zero { -0.0 } else { 0.0 }));
    }
    let hw = top_word - 1;
    let msb = hw * 64 + (63 - acc[hw].leading_zeros() as usize);

    if msb < 52 {
        let out_bits = ((is_neg as u64) << 63) | acc[0];
        return Ok(Value::from_f64(f64::from_bits(out_bits)));
    }

    let shift = msb - 52;
    let sw = shift / 64;
    let sb = shift % 64;
    let mut sig = if sb == 0 {
        acc[sw]
    } else {
        let hi_part = if sw + 1 < acc.len() { acc[sw + 1] << (64 - sb) } else { 0 };
        (acc[sw] >> sb) | hi_part
    };
    sig &= (1u64 << 53) - 1;

    let mut round_bit = false;
    let mut sticky = false;
    if shift > 0 {
        let rpos = shift - 1;
        let rw = rpos / 64;
        let rb = rpos % 64;
        round_bit = ((acc[rw] >> rb) & 1) != 0;
        let lower_mask = if rb == 0 { 0u64 } else { (1u64 << rb) - 1 };
        if (acc[rw] & lower_mask) != 0 {
            sticky = true;
        } else {
            for &word in &acc[..rw] {
                if word != 0 {
                    sticky = true;
                    break;
                }
            }
        }
    }

    let mut unbiased_exp = (msb as i32) - 1074;
    if round_bit && (sticky || (sig & 1) == 1) {
        sig += 1;
        if sig == (1u64 << 53) {
            sig >>= 1;
            unbiased_exp += 1;
        }
    }
    let biased_exp = unbiased_exp + 1023;
    if biased_exp >= 2047 {
        return Ok(Value::from_f64(if is_neg { f64::NEG_INFINITY } else { f64::INFINITY }));
    }
    let out_bits = ((is_neg as u64) << 63) | ((biased_exp as u64) << 52) | (sig & ((1u64 << 52) - 1));
    Ok(Value::from_f64(f64::from_bits(out_bits)))
}

// ---------- JSON ----------

enum JsonSrcNode {
    Prim(String),
    Array(Vec<JsonSrcNode>),
    Object(Vec<(String, JsonSrcNode)>),
}

struct JsonSrcScanner<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonSrcScanner<'a> {
    fn new(src: &'a str) -> Self {
        Self { src, bytes: src.as_bytes(), pos: 0 }
    }
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }
    fn scan_string_raw(&mut self) -> Option<&'a str> {
        let start = self.pos;
        if self.bytes.get(self.pos) != Some(&b'"') {
            return None;
        }
        self.pos += 1;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'\\' {
                self.pos += 2;
                continue;
            }
            if b == b'"' {
                self.pos += 1;
                return Some(&self.src[start..self.pos]);
            }
            self.pos += 1;
        }
        None
    }
    fn decode_json_key(raw: &str) -> String {
        let inner = &raw[1..raw.len() - 1];
        if !inner.contains('\\') {
            return inner.to_owned();
        }
        let mut out = String::with_capacity(inner.len());
        let bytes = inner.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'\\' && i + 1 < bytes.len() {
                i += 1;
                match bytes[i] {
                    b'"' => { out.push('"'); i += 1; }
                    b'\\' => { out.push('\\'); i += 1; }
                    b'/' => { out.push('/'); i += 1; }
                    b'b' => { out.push('\u{0008}'); i += 1; }
                    b'f' => { out.push('\u{000C}'); i += 1; }
                    b'n' => { out.push('\n'); i += 1; }
                    b'r' => { out.push('\r'); i += 1; }
                    b't' => { out.push('\t'); i += 1; }
                    b'u' if i + 5 <= bytes.len() => {
                        if let Ok(code) = u32::from_str_radix(&inner[i + 1..i + 5], 16) {
                            if let Some(c) = char::from_u32(code) {
                                out.push(c);
                            }
                        }
                        i += 5;
                    }
                    other => { out.push(other as char); i += 1; }
                }
            } else {
                let ch = inner[i..].chars().next().unwrap();
                out.push(ch);
                i += ch.len_utf8();
            }
        }
        out
    }
    fn scan_value(&mut self) -> Option<JsonSrcNode> {
        self.skip_ws();
        let b = *self.bytes.get(self.pos)?;
        match b {
            b'{' => {
                self.pos += 1;
                self.skip_ws();
                let mut entries: Vec<(String, JsonSrcNode)> = Vec::new();
                if self.bytes.get(self.pos) == Some(&b'}') {
                    self.pos += 1;
                    return Some(JsonSrcNode::Object(entries));
                }
                loop {
                    self.skip_ws();
                    let raw_k = self.scan_string_raw()?;
                    let key = Self::decode_json_key(raw_k);
                    self.skip_ws();
                    if self.bytes.get(self.pos) != Some(&b':') { return None; }
                    self.pos += 1;
                    let val = self.scan_value()?;
                    if let Some(slot) = entries.iter_mut().find(|(k, _)| k == &key) {
                        slot.1 = val;
                    } else {
                        entries.push((key, val));
                    }
                    self.skip_ws();
                    match self.bytes.get(self.pos) {
                        Some(&b',') => { self.pos += 1; }
                        Some(&b'}') => { self.pos += 1; break; }
                        _ => return None,
                    }
                }
                Some(JsonSrcNode::Object(entries))
            }
            b'[' => {
                self.pos += 1;
                self.skip_ws();
                let mut items = Vec::new();
                if self.bytes.get(self.pos) == Some(&b']') {
                    self.pos += 1;
                    return Some(JsonSrcNode::Array(items));
                }
                loop {
                    let val = self.scan_value()?;
                    items.push(val);
                    self.skip_ws();
                    match self.bytes.get(self.pos) {
                        Some(&b',') => { self.pos += 1; }
                        Some(&b']') => { self.pos += 1; break; }
                        _ => return None,
                    }
                }
                Some(JsonSrcNode::Array(items))
            }
            b'"' => {
                let raw = self.scan_string_raw()?;
                Some(JsonSrcNode::Prim(raw.to_owned()))
            }
            _ => {
                let start = self.pos;
                while self.pos < self.bytes.len() {
                    match self.bytes[self.pos] {
                        b' ' | b'\t' | b'\r' | b'\n' | b',' | b']' | b'}' => break,
                        _ => self.pos += 1,
                    }
                }
                Some(JsonSrcNode::Prim(self.src[start..self.pos].to_owned()))
            }
        }
    }
}

fn delete_own_prop_if_configurable(vm: &mut Vm, oid: u32, atom: Atom, arr_idx: Option<u64>) {
    let obj = vm.heap.objects[oid as usize];
    if (obj.flags & (FLAG_SEALED | FLAG_FROZEN)) != 0 {
        return;
    }
    if let Some((_, _, c)) = get_prop_attrs(vm, oid, atom) {
        if !c {
            return;
        }
    }
    if let Some(i) = arr_idx {
        if obj.kind == ObjKind::Array
            && (obj.flags & FLAG_IS_ITERATOR) == 0
            && (i as usize) < vm.heap.arrays[obj.extra as usize].len()
        {
            vm.heap.arrays[obj.extra as usize][i as usize] = Value::EMPTY;
        }
    }
    vm.heap.delete_own_prop(oid, atom);
    vm.heap.accessors.remove(&(oid, atom));
}

fn create_data_prop_no_throw(vm: &mut Vm, oid: u32, atom: Atom, val: Value, arr_idx: Option<u64>) {
    let obj = vm.heap.objects[oid as usize];
    let exists_arr = arr_idx.is_some_and(|i| {
        obj.kind == ObjKind::Array
            && (obj.flags & FLAG_IS_ITERATOR) == 0
            && (i as usize) < vm.heap.arrays[obj.extra as usize].len()
            && vm.heap.arrays[obj.extra as usize][i as usize] != Value::EMPTY
    });
    let exists = exists_arr
        || vm.heap.get_own_prop(oid, atom).is_some()
        || vm.heap.accessors.contains_key(&(oid, atom));
    if !exists {
        if (obj.flags & (FLAG_NON_EXTENSIBLE | FLAG_SEALED | FLAG_FROZEN)) != 0 {
            return;
        }
    } else {
        if (obj.flags & (FLAG_SEALED | FLAG_FROZEN)) != 0 {
            return;
        }
        if let Some((_, _, c)) = get_prop_attrs(vm, oid, atom) {
            if !c {
                return;
            }
        }
    }
    vm.heap.accessors.remove(&(oid, atom));
    if let Some(i) = arr_idx {
        if obj.kind == ObjKind::Array
            && (obj.flags & FLAG_IS_ITERATOR) == 0
            && (i as usize) < MAX_DENSE_ARRAY_LEN
        {
            let aid = obj.extra as usize;
            let u = i as usize;
            if u < vm.heap.arrays[aid].len() {
                vm.heap.arrays[aid][u] = val;
                set_prop_attrs(vm, oid, atom, true, true, true);
                return;
            }
        }
    }
    vm.heap.set_own_prop(oid, atom, val);
    set_prop_attrs(vm, oid, atom, true, true, true);
}

fn json_internalize(
    vm: &mut Vm,
    holder: Value,
    name: Atom,
    reviver: Value,
    src_node: Option<&JsonSrcNode>,
    orig_val: Option<Value>,
) -> Result<Value, Value> {
    let holder_oid = holder.as_obj_id().unwrap();
    let val = get_prop_atom_checked(vm, holder_oid, name)?;
    let same_as_parsed = orig_val.is_some_and(|ov| vm.strict_eq(val, ov)
        || (val.is_number() && ov.is_number() && val.as_number() == ov.as_number()));
    let effective_src = if same_as_parsed { src_node } else { None };

    if let Some(void) = val.as_obj_id() {
        let obj = vm.heap.objects[void as usize];
        if obj.kind == ObjKind::Array && (obj.flags & FLAG_IS_ITERATOR) == 0 {
            let len = read_array_like_len(vm, val)?;
            let orig_elems: Vec<Value> = if effective_src.is_some() {
                vm.heap.arrays[obj.extra as usize].clone()
            } else {
                Vec::new()
            };
            let child_srcs = match effective_src {
                Some(JsonSrcNode::Array(v)) => Some(v.as_slice()),
                _ => None,
            };
            for i in 0..len {
                let k_atom = idx_to_atom(vm, i);
                let csrc = child_srcs.and_then(|s| s.get(i as usize));
                let corig = orig_elems.get(i as usize).copied();
                let new_el = json_internalize(vm, val, k_atom, reviver, csrc, corig)?;
                if new_el.is_undefined() {
                    delete_own_prop_if_configurable(vm, void, k_atom, Some(i));
                } else {
                    create_data_prop_no_throw(vm, void, k_atom, new_el, Some(i));
                }
            }
        } else {
            let ordered = own_property_keys_ordered(vm, void, false);
            let mut orig_map: FxHashMap<Atom, Value> = FxHashMap::default();
            if effective_src.is_some() {
                for &ka in &ordered {
                    if let Some(v) = vm.heap.get_own_prop(void, ka) {
                        orig_map.insert(ka, v);
                    }
                }
            }
            let child_srcs = match effective_src {
                Some(JsonSrcNode::Object(v)) => Some(v.as_slice()),
                _ => None,
            };
            for k_atom in ordered {
                if !is_own_slot_enumerable(vm, void, k_atom) {
                    continue;
                }
                let ks = vm.interner.resolve(k_atom).to_owned();
                let csrc = child_srcs
                    .and_then(|s| s.iter().find(|(k, _)| k == &ks).map(|(_, n)| n));
                let corig = orig_map.get(&k_atom).copied();
                let new_el = json_internalize(vm, val, k_atom, reviver, csrc, corig)?;
                if new_el.is_undefined() {
                    delete_own_prop_if_configurable(vm, void, k_atom, None);
                } else {
                    create_data_prop_no_throw(vm, void, k_atom, new_el, None);
                }
            }
        }
    }
    let ctx = vm.heap.alloc_plain_obj();
    if !val.is_obj() {
        if let Some(JsonSrcNode::Prim(raw)) = effective_src {
            let a_source = vm.interner.intern("source");
            let sv = Value::from_str_id(vm.heap.alloc_str(raw));
            vm.heap.set_own_prop(ctx, a_source, sv);
        }
    }
    let key_s = vm.interner.resolve(name).to_owned();
    let key_v = Value::from_str_id(vm.heap.alloc_str(&key_s));
    vm.call_value(reviver, holder, &[key_v, val, Value::from_obj_id(ctx)])
}

fn json_parse_fn(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let s = to_string_checked(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    let val = json_parse(&s, &mut vm.heap, &mut vm.interner)
        .map_err(|e| throw_error_kind(vm, "SyntaxError", e))?;
    if let Some(&reviver) = args.get(1) {
        if is_callable(vm, reviver) {
            let src_tree = JsonSrcScanner::new(&s).scan_value();
            let root = vm.heap.alloc_plain_obj();
            vm.heap.set_own_prop(root, atoms::EMPTY, val);
            return json_internalize(
                vm,
                Value::from_obj_id(root),
                atoms::EMPTY,
                reviver,
                src_tree.as_ref(),
                Some(val),
            );
        }
    }
    Ok(val)
}

fn json_raw_json(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let text = to_string_checked(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    if text.is_empty() {
        return Err(throw_error_kind(vm, "SyntaxError", "JSON.rawJSON text cannot be empty"));
    }
    let first_ch = text.chars().next().unwrap();
    let last_ch = text.chars().last().unwrap();
    if matches!(first_ch, '\t' | '\n' | '\r' | ' ') || matches!(last_ch, '\t' | '\n' | '\r' | ' ') {
        return Err(throw_error_kind(
            vm,
            "SyntaxError",
            "JSON.rawJSON text cannot start or end with whitespace",
        ));
    }
    let parsed = json_parse(&text, &mut vm.heap, &mut vm.interner)
        .map_err(|e| throw_error_kind(vm, "SyntaxError", e))?;
    if parsed.is_obj() {
        return Err(throw_error_kind(
            vm,
            "SyntaxError",
            "JSON.rawJSON cannot represent an object or array",
        ));
    }
    let null_shape = vm.heap.shapes.root_for_proto(INVALID_OBJ);
    let oid = vm.heap.alloc_obj(null_shape, ObjKind::Plain, NO_EXTRA);
    let raw_val = Value::from_str_id(vm.heap.alloc_string(text));
    let a_raw_json = vm.interner.intern("rawJSON");
    vm.heap.set_own_prop(oid, a_raw_json, raw_val);
    set_prop_attrs(vm, oid, a_raw_json, false, true, false);
    vm.heap.objects[oid as usize].flags |= FLAG_NON_EXTENSIBLE | FLAG_SEALED | FLAG_FROZEN;
    internal_map_set_u32(vm, STORE_RAW_JSON, oid, raw_val);
    Ok(Value::from_obj_id(oid))
}

fn json_is_raw_json(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let v = args.first().copied().unwrap_or(Value::UNDEFINED);
    let is_raw = v.as_obj_id().is_some_and(|oid| {
        (vm.heap.objects[oid as usize].flags & FLAG_HAS_OWN_META) != 0
            && internal_map_get_u32(vm, STORE_RAW_JSON, oid).is_some()
    });
    Ok(Value::from_bool(is_raw))
}

enum JsonReplacer {
    None,
    Fn(Value),
    List(Vec<String>),
}

fn json_stringify_fn(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let val = args.first().copied().unwrap_or(Value::UNDEFINED);
    let replacer_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let replacer = if is_callable(vm, replacer_arg) {
        JsonReplacer::Fn(replacer_arg)
    } else if is_real_array(vm, replacer_arg) {
        let len = read_array_like_len(vm, replacer_arg)?;
        let mut list: Vec<String> = Vec::new();
        for k in 0..len {
            let v = get_array_like_elem(vm, replacer_arg, k)?;
            let item_str = if v.is_str() || v.is_number() {
                Some(to_string_checked(vm, v)?)
            } else if let Some(p) = unbox_primitive(vm, v) {
                if p.is_str() || p.is_number() {
                    Some(to_string_checked(vm, v)?)
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(s) = item_str {
                if !list.contains(&s) {
                    list.push(s);
                }
            }
        }
        JsonReplacer::List(list)
    } else {
        JsonReplacer::None
    };

    let space_arg = args.get(2).copied().filter(|v| !v.is_nullish());
    let indent: Option<String> = if let Some(sv) = space_arg {
        let sv_eff = if let Some(p) = unbox_primitive(vm, sv) {
            if p.is_number() {
                Value::from_number(to_number_checked(vm, sv)?)
            } else if p.is_str() {
                let s = to_string_checked(vm, sv)?;
                Value::from_str_id(vm.heap.alloc_string(s))
            } else {
                sv
            }
        } else {
            sv
        };
        if sv_eff.is_number() {
            let n = to_integer_or_infinity(vm, sv_eff)?.clamp(0.0, 10.0) as usize;
            if n == 0 { None } else { Some(" ".repeat(n)) }
        } else if sv_eff.is_str() {
            let s = vm.val_to_rust_string(sv_eff);
            let cut: String = s.chars().take(10).collect();
            if cut.is_empty() { None } else { Some(cut) }
        } else {
            None
        }
    } else {
        None
    };

    // Fast path: no replacer, no indent, and no custom `.toJSON()` / non-default meta / accessors!
    if matches!(replacer, JsonReplacer::None) && indent.is_none() && !has_custom_to_json(vm, val, 0) {
        return match json_stringify(val, &vm.heap, &vm.interner) {
            Ok(Some(s)) => Ok(Value::from_str_id(vm.heap.alloc_string(s))),
            Ok(None) => Ok(Value::UNDEFINED),
            Err(e) => Err(throw_error_kind(vm, "TypeError", e)),
        };
    }

    // General ECMA-262 path with replacer, `.toJSON()`, rawJSON, boxed primitives & indent
    let wrapper = vm.heap.alloc_plain_obj();
    vm.heap.set_own_prop(wrapper, atoms::EMPTY, val);
    let mut out = String::with_capacity(128);
    let mut ancestors: Vec<u32> = Vec::new();
    match stringify_with_hooks(
        vm,
        Value::from_obj_id(wrapper),
        "",
        val,
        &replacer,
        indent.as_deref(),
        0,
        &mut ancestors,
        &mut out,
    )? {
        true => Ok(Value::from_str_id(vm.heap.alloc_string(out))),
        false => Ok(Value::UNDEFINED),
    }
}

fn has_custom_to_json(vm: &Vm, val: Value, depth: usize) -> bool {
    if depth > 64 {
        return true;
    }
    if val.is_bigint() {
        return true;
    }
    let Some(oid) = val.as_obj_id() else {
        return false;
    };
    let obj = vm.heap.objects[oid as usize];
    if (obj.flags & (FLAG_HAS_OWN_META | FLAG_IS_ITERATOR)) != 0 {
        return true;
    }
    match obj.kind {
        ObjKind::Date | ObjKind::Proxy | ObjKind::TypedArray => true,
        ObjKind::Array => {
            if !vm.heap.array_sparse_lengths.is_empty()
                && vm.heap.array_sparse_lengths.contains_key(&obj.extra)
            {
                return true;
            }
            if vm.heap.accessors.keys().any(|&(o, _)| o == oid) {
                return true;
            }
            let arr = &vm.heap.arrays[obj.extra as usize];
            for &e in arr {
                if has_custom_to_json(vm, e, depth + 1) {
                    return true;
                }
            }
            false
        }
        ObjKind::Plain => {
            if vm.heap.get_prop_chain(oid, atoms::TO_JSON).is_some()
                || find_accessor_chain(vm, oid, atoms::TO_JSON).is_some()
            {
                return true;
            }
            if vm.heap.accessors.keys().any(|&(o, _)| o == oid) {
                return true;
            }
            let shape = vm.heap.shapes.get(obj.shape);
            let n = shape.prop_count();
            for s in 0..n {
                let a = shape.prop_order[s];
                if is_internal_key(vm.interner.resolve(a)) {
                    return true;
                }
                if has_custom_to_json(vm, vm.heap.get_slot(oid, s as u16), depth + 1) {
                    return true;
                }
            }
            false
        }
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
fn stringify_with_hooks(
    vm: &mut Vm,
    holder: Value,
    key_str: &str,
    mut val: Value,
    replacer: &JsonReplacer,
    indent: Option<&str>,
    depth: usize,
    ancestors: &mut Vec<u32>,
    out: &mut String,
) -> Result<bool, Value> {
    if depth > 256 {
        return Err(throw_error_kind(vm, "TypeError", "Converting circular structure to JSON"));
    }
    // Step 2: Invoke `.toJSON(key)` if callable on objects (including Date.prototype.toJSON!)
    if let Some(oid) = val.as_obj_id() {
        let to_json_fn = get_prop_atom_checked(vm, oid, atoms::TO_JSON)?;
        if is_callable(vm, to_json_fn) {
            let kv = Value::from_str_id(vm.heap.alloc_str(key_str));
            val = vm.call_value(to_json_fn, val, &[kv])?;
        }
    }
    // Step 3: Invoke replacer function
    if let JsonReplacer::Fn(rf) = replacer {
        let kv = Value::from_str_id(vm.heap.alloc_str(key_str));
        val = vm.call_value(*rf, holder, &[kv, val])?;
    }
    // Step 4: Unbox primitive wrappers & handle JSON.rawJSON
    if let Some(oid) = val.as_obj_id() {
        if (vm.heap.objects[oid as usize].flags & FLAG_HAS_OWN_META) != 0 {
            if let Some(raw_v) = internal_map_get_u32(vm, STORE_RAW_JSON, oid) {
                if let Some(sid) = raw_v.as_str_id() {
                    out.push_str(vm.heap.str_ref(sid));
                    return Ok(true);
                }
            }
            if let Some(prim) = internal_map_get_u32(vm, STORE_PRIM, oid) {
                if prim.is_number() {
                    val = Value::from_number(to_number_checked(vm, val)?);
                } else if prim.is_str() {
                    let s = to_string_checked(vm, val)?;
                    val = Value::from_str_id(vm.heap.alloc_string(s));
                } else if prim.is_bool() {
                    val = prim;
                }
            }
        }
    }
    if val.is_undefined() || val.is_sym() {
        return Ok(false);
    }
    if val.is_bigint() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Do not know how to serialize a BigInt",
        ));
    }
    if let Some(oid) = val.as_obj_id() {
        let obj = vm.heap.objects[oid as usize];
        match obj.kind {
            ObjKind::Closure | ObjKind::NativeFn | ObjKind::BoundFn => return Ok(false),
            ObjKind::Date => {
                let ms = vm.heap.dates[obj.extra as usize];
                if ms.is_finite() {
                    let iso = format_iso_date(ms);
                    push_json_escaped_str(&iso, out);
                } else {
                    out.push_str("null");
                }
                return Ok(true);
            }
            ObjKind::Array if (obj.flags & FLAG_IS_ITERATOR) == 0 => {
                if ancestors.contains(&oid) {
                    return Err(throw_error_kind(
                        vm,
                        "TypeError",
                        "Converting circular structure to JSON",
                    ));
                }
                ancestors.push(oid);
                let len = vm.heap.array_len_u32(obj.extra as usize) as usize;
                if len == 0 {
                    ancestors.pop();
                    out.push_str("[]");
                    return Ok(true);
                }
                out.push('[');
                for i in 0..len {
                    if i > 0 {
                        out.push(',');
                    }
                    if let Some(ind) = indent {
                        out.push('\n');
                        for _ in 0..=depth {
                            out.push_str(ind);
                        }
                    }
                    let e = get_array_like_elem(vm, val, i as u64)?;
                    let idx_s = i.to_string();
                    let mark = out.len();
                    let ok = stringify_with_hooks(
                        vm,
                        val,
                        &idx_s,
                        e,
                        replacer,
                        indent,
                        depth + 1,
                        ancestors,
                        out,
                    );
                    match ok {
                        Ok(true) => {}
                        Ok(false) => {
                            out.truncate(mark);
                            out.push_str("null");
                        }
                        Err(err) => {
                            ancestors.pop();
                            return Err(err);
                        }
                    }
                }
                if let Some(ind) = indent {
                    out.push('\n');
                    for _ in 0..depth {
                        out.push_str(ind);
                    }
                }
                out.push(']');
                ancestors.pop();
                return Ok(true);
            }
            _ => {
                if ancestors.contains(&oid) {
                    return Err(throw_error_kind(
                        vm,
                        "TypeError",
                        "Converting circular structure to JSON",
                    ));
                }
                ancestors.push(oid);
                let keys: Vec<(String, Atom)> = match replacer {
                    JsonReplacer::List(list) => list
                        .iter()
                        .map(|s| (s.clone(), vm.interner.intern(s)))
                        .collect(),
                    _ => {
                        let ordered = own_property_keys_ordered(vm, oid, false);
                        let mut ks = Vec::with_capacity(ordered.len());
                        for atom in ordered {
                            if !is_own_slot_enumerable(vm, oid, atom) {
                                continue;
                            }
                            ks.push((vm.interner.resolve(atom).to_owned(), atom));
                        }
                        ks
                    }
                };
                out.push('{');
                let mut count = 0usize;
                for (ks, atom) in keys {
                    let v = match get_prop_atom_checked(vm, oid, atom) {
                        Ok(v) => v,
                        Err(e) => {
                            ancestors.pop();
                            return Err(e);
                        }
                    };
                    let mut val_buf = String::new();
                    let ok = stringify_with_hooks(
                        vm,
                        val,
                        &ks,
                        v,
                        replacer,
                        indent,
                        depth + 1,
                        ancestors,
                        &mut val_buf,
                    );
                    match ok {
                        Ok(false) => continue,
                        Err(e) => {
                            ancestors.pop();
                            return Err(e);
                        }
                        Ok(true) => {}
                    }
                    if count > 0 {
                        out.push(',');
                    }
                    if let Some(ind) = indent {
                        out.push('\n');
                        for _ in 0..=depth {
                            out.push_str(ind);
                        }
                    }
                    push_json_escaped_str(&ks, out);
                    if indent.is_some() {
                        out.push_str(": ");
                    } else {
                        out.push(':');
                    }
                    out.push_str(&val_buf);
                    count += 1;
                }
                if count > 0 {
                    if let Some(ind) = indent {
                        out.push('\n');
                        for _ in 0..depth {
                            out.push_str(ind);
                        }
                    }
                }
                out.push('}');
                ancestors.pop();
                return Ok(true);
            }
        }
    }
    if let Some(s) = json_stringify(val, &vm.heap, &vm.interner)
        .map_err(|e| throw_error_kind(vm, "TypeError", e))?
    {
        out.push_str(&s);
        Ok(true)
    } else {
        Ok(false)
    }
}

fn push_json_escaped_str(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\x08' => out.push_str("\\b"),
            '\x0C' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = std::fmt::Write::write_fmt(out, format_args!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

// ---------- Map ----------

#[inline(always)]
fn get_map_id(vm: &mut Vm, this: Value) -> Result<usize, Value> {
    if let Some(oid) = this.as_obj_id() {
        let obj = vm.heap.objects[oid as usize];
        if obj.kind == ObjKind::Map {
            return Ok(obj.extra as usize);
        }
    }
    Err(throw_error_kind(vm, "TypeError", "Map method called on non-Map"))
}

/// Fast direct `Map.prototype.get` helper (shared by builtins and JIT fast-calls).
#[inline(always)]
pub fn fast_map_get(vm: &Vm, mid: usize, key: Value) -> Value {
    let kh = map_key_hash(&vm.heap, key);
    let m = &vm.heap.maps[mid];
    match m.index.get(&kh) {
        Some(&idx) => m.entries[idx].1,
        None => Value::UNDEFINED,
    }
}

/// Fast direct `Map.prototype.has` helper (shared by builtins and JIT fast-calls).
#[inline(always)]
pub fn fast_map_has(vm: &Vm, mid: usize, key: Value) -> bool {
    let kh = map_key_hash(&vm.heap, key);
    vm.heap.maps[mid].index.contains_key(&kh)
}

/// Fast direct `Map.prototype.set` helper using single-lookup `Entry` API.
#[inline(always)]
pub fn fast_map_set(vm: &mut Vm, mid: usize, key: Value, val: Value) {
    let key = canonicalize_zero(key);
    let kh = map_key_hash(&vm.heap, key);
    let m = &mut vm.heap.maps[mid];
    match m.index.entry(kh) {
        Entry::Occupied(e) => {
            m.entries[*e.get()].1 = val;
        }
        Entry::Vacant(e) => {
            let idx = m.entries.len();
            m.entries.push((key, val));
            e.insert(idx);
            m.live_count += 1;
        }
    }
}

/// Fast direct `Set.prototype.has` helper (shared by builtins and JIT fast-calls).
#[inline(always)]
pub fn fast_set_has(vm: &Vm, sid: usize, val: Value) -> bool {
    let kh = map_key_hash(&vm.heap, val);
    vm.heap.sets[sid].index.contains_key(&kh)
}

/// Fast direct `Set.prototype.add` helper using single-lookup `Entry` API.
#[inline(always)]
pub fn fast_set_add(vm: &mut Vm, sid: usize, val: Value) {
    let val = canonicalize_zero(val);
    let kh = map_key_hash(&vm.heap, val);
    let s = &mut vm.heap.sets[sid];
    if let Entry::Vacant(e) = s.index.entry(kh) {
        let idx = s.items.len();
        s.items.push(val);
        e.insert(idx);
        s.live_count += 1;
    }
}

fn map_ctor_fn(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let mut init_data = MapData::default();
    if let Some(&init) = args.first() {
        if let Some(aid) = fast_dense_array_ro(vm, init) {
            let n = vm.heap.arrays[aid].len();
            if n > 0 {
                init_data.entries.reserve(n);
                init_data.index.reserve(n);
            }
        }
    }
    let oid = vm.heap.alloc_map(init_data);
    let map_val = Value::from_obj_id(oid);
    if let Some(&init) = args.first() {
        if !init.is_nullish() {
            let adder = get_prop_atom_checked(vm, oid, atoms::SET_FN)?;
            if !is_callable(vm, adder) {
                return Err(throw_error_kind(vm, "TypeError", "Map.prototype.set is not a function"));
            }
            let a0 = vm.interner.intern("0");
            let a1 = vm.interner.intern("1");
            for_each_iterable_es(vm, init, |vm, pair| {
                let Some(poid) = pair.as_obj_id() else {
                    return Err(throw_error_kind(
                        vm,
                        "TypeError",
                        "Iterator value is not an entry object",
                    ));
                };
                let k = get_prop_atom_checked(vm, poid, a0)?;
                let v = get_prop_atom_checked(vm, poid, a1)?;
                vm.call_value(adder, map_val, &[k, v])?;
                Ok(())
            })?;
        }
    }
    Ok(map_val)
}

fn map_get_or_insert(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let mid = get_map_id(vm, this)?;
    let key = canonicalize_zero(args.first().copied().unwrap_or(Value::UNDEFINED));
    let default_val = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let kh = map_key_hash(&vm.heap, key);
    let m = &mut vm.heap.maps[mid];
    match m.index.entry(kh) {
        Entry::Occupied(e) => Ok(m.entries[*e.get()].1),
        Entry::Vacant(e) => {
            let idx = m.entries.len();
            m.entries.push((key, default_val));
            e.insert(idx);
            m.live_count += 1;
            Ok(default_val)
        }
    }
}

fn map_get_or_insert_computed(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let mid = get_map_id(vm, this)?;
    let cb = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    if !is_callable(vm, cb) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Map.prototype.getOrInsertComputed callback must be a function",
        ));
    }
    let key = canonicalize_zero(args.first().copied().unwrap_or(Value::UNDEFINED));
    let kh = map_key_hash(&vm.heap, key);
    if let Some(&idx) = vm.heap.maps[mid].index.get(&kh) {
        return Ok(vm.heap.maps[mid].entries[idx].1);
    }
    let computed = vm.call_value(cb, Value::UNDEFINED, &[key])?;
    let kh2 = map_key_hash(&vm.heap, key);
    let m = &mut vm.heap.maps[mid];
    match m.index.entry(kh2) {
        Entry::Occupied(e) => {
            m.entries[*e.get()].1 = computed;
        }
        Entry::Vacant(e) => {
            let idx = m.entries.len();
            m.entries.push((key, computed));
            e.insert(idx);
            m.live_count += 1;
        }
    }
    Ok(computed)
}

fn map_group_by(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let iterable = args.first().copied().unwrap_or(Value::UNDEFINED);
    let cb = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    if !is_callable(vm, cb) {
        return Err(throw_error_kind(vm, "TypeError", "Map.groupBy callback must be a function"));
    }
    let map_oid = vm.heap.alloc_map(MapData::default());
    let mid = vm.heap.objects[map_oid as usize].extra as usize;
    let mut k = 0u64;
    for_each_iterable_es(vm, iterable, |vm, item| {
        let key = canonicalize_zero(vm.call_value(cb, Value::UNDEFINED, &[item, Value::from_number(k as f64)])?);
        k += 1;
        let kh = map_key_hash(&vm.heap, key);
        if let Some(&idx) = vm.heap.maps[mid].index.get(&kh) {
            let arr_oid = vm.heap.maps[mid].entries[idx].1.as_obj_id().unwrap();
            let aid = vm.heap.objects[arr_oid as usize].extra as usize;
            vm.heap.arrays[aid].push(item);
            vm.heap.sync_array_header(aid);
        } else {
            let arr_oid = vm.heap.alloc_array(vec![item]);
            let m = &mut vm.heap.maps[mid];
            let idx = m.entries.len();
            m.entries.push((key, Value::from_obj_id(arr_oid)));
            m.index.insert(kh, idx);
            m.live_count += 1;
        }
        Ok(())
    })?;
    Ok(Value::from_obj_id(map_oid))
}

#[inline(always)]
fn canonicalize_zero(v: Value) -> Value {
    if (v.bits() & 0x7fff_ffff_ffff_ffff) == 0 {
        Value::from_int(0)
    } else {
        v
    }
}

fn map_size_getter(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let mid = get_map_id(vm, this)?;
    Ok(Value::from_int(vm.heap.maps[mid].live_count as i32))
}

fn map_set(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let mid = get_map_id(vm, this)?;
    let key = args.first().copied().unwrap_or(Value::UNDEFINED);
    let val = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    fast_map_set(vm, mid, key, val);
    Ok(this)
}

fn map_get(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let mid = get_map_id(vm, this)?;
    let key = args.first().copied().unwrap_or(Value::UNDEFINED);
    Ok(fast_map_get(vm, mid, key))
}

fn map_has(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let mid = get_map_id(vm, this)?;
    let key = args.first().copied().unwrap_or(Value::UNDEFINED);
    Ok(Value::from_bool(fast_map_has(vm, mid, key)))
}

fn map_delete(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let mid = get_map_id(vm, this)?;
    let key = args.first().copied().unwrap_or(Value::UNDEFINED);
    let kh = map_key_hash(&vm.heap, key);
    let m = &mut vm.heap.maps[mid];
    if let Some(idx) = m.index.remove(&kh) {
        m.entries[idx] = (Value::EMPTY, Value::UNDEFINED);
        m.live_count -= 1;
        Ok(Value::TRUE)
    } else {
        Ok(Value::FALSE)
    }
}

fn map_clear(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let mid = get_map_id(vm, this)?;
    let m = &mut vm.heap.maps[mid];
    m.entries.clear();
    m.index.clear();
    m.live_count = 0;
    Ok(Value::UNDEFINED)
}

fn map_for_each(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let mid = get_map_id(vm, this)?;
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    let this_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let entries = vm.heap.maps[mid].entries.clone();
    for (k, v) in entries {
        if k != Value::EMPTY {
            vm.call_value(cb, this_arg, &[v, k, this])?;
        }
    }
    Ok(Value::UNDEFINED)
}

fn map_keys(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let mid = get_map_id(vm, this)?;
    let snapshot = if vm.heap.maps[mid].live_count <= 65_536 {
        let keys: Vec<Value> = vm.heap.maps[mid]
            .entries
            .iter()
            .filter(|&&(k, _)| k != Value::EMPTY)
            .map(|&(k, _)| k)
            .collect();
        Some(keys)
    } else {
        None
    };
    Ok(alloc_builtin_iterator(
        vm,
        "\x01map_iter_proto",
        this,
        ITER_MODE_MAP_KEYS,
        snapshot,
    ))
}

fn map_values(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let mid = get_map_id(vm, this)?;
    let snapshot = if vm.heap.maps[mid].live_count <= 65_536 {
        let vals: Vec<Value> = vm.heap.maps[mid]
            .entries
            .iter()
            .filter(|&&(k, _)| k != Value::EMPTY)
            .map(|&(_, v)| v)
            .collect();
        Some(vals)
    } else {
        None
    };
    Ok(alloc_builtin_iterator(
        vm,
        "\x01map_iter_proto",
        this,
        ITER_MODE_MAP_VALUES,
        snapshot,
    ))
}

fn map_entries(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let mid = get_map_id(vm, this)?;
    let snapshot = if vm.heap.maps[mid].live_count <= 65_536 {
        let pairs: Vec<(Value, Value)> = vm.heap.maps[mid]
            .entries
            .iter()
            .copied()
            .filter(|&(k, _)| k != Value::EMPTY)
            .collect();
        let mut out = Vec::with_capacity(pairs.len());
        for (k, v) in pairs {
            out.push(Value::from_obj_id(vm.heap.alloc_array(vec![k, v])));
        }
        Some(out)
    } else {
        None
    };
    Ok(alloc_builtin_iterator(
        vm,
        "\x01map_iter_proto",
        this,
        ITER_MODE_MAP_ENTRIES,
        snapshot,
    ))
}

// ---------- Set ----------

#[inline(always)]
fn get_set_id(vm: &mut Vm, this: Value) -> Result<usize, Value> {
    if let Some(oid) = this.as_obj_id() {
        let obj = vm.heap.objects[oid as usize];
        if obj.kind == ObjKind::Set {
            return Ok(obj.extra as usize);
        }
    }
    Err(throw_error_kind(vm, "TypeError", "Set method called on non-Set"))
}

fn set_ctor_fn(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let mut init_data = SetData::default();
    if let Some(&init) = args.first() {
        if let Some(aid) = fast_dense_array_ro(vm, init) {
            let n = vm.heap.arrays[aid].len();
            if n > 0 {
                init_data.items.reserve(n);
                init_data.index.reserve(n);
            }
        }
    }
    let oid = vm.heap.alloc_set(init_data);
    let set_val = Value::from_obj_id(oid);
    if let Some(&init) = args.first() {
        if !init.is_nullish() {
            let adder = get_prop_atom_checked(vm, oid, atoms::ADD)?;
            if !is_callable(vm, adder) {
                return Err(throw_error_kind(vm, "TypeError", "Set.prototype.add is not a function"));
            }
            for_each_iterable_es(vm, init, |vm, item| {
                vm.call_value(adder, set_val, &[item])?;
                Ok(())
            })?;
        }
    }
    Ok(set_val)
}

fn set_size_getter(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let sid = get_set_id(vm, this)?;
    Ok(Value::from_int(vm.heap.sets[sid].live_count as i32))
}

fn set_add(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let sid = get_set_id(vm, this)?;
    let val = args.first().copied().unwrap_or(Value::UNDEFINED);
    fast_set_add(vm, sid, val);
    Ok(this)
}

fn set_has(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let sid = get_set_id(vm, this)?;
    let val = args.first().copied().unwrap_or(Value::UNDEFINED);
    Ok(Value::from_bool(fast_set_has(vm, sid, val)))
}

fn set_delete(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let sid = get_set_id(vm, this)?;
    let val = args.first().copied().unwrap_or(Value::UNDEFINED);
    let kh = map_key_hash(&vm.heap, val);
    let s = &mut vm.heap.sets[sid];
    if let Some(idx) = s.index.remove(&kh) {
        s.items[idx] = Value::EMPTY;
        s.live_count -= 1;
        Ok(Value::TRUE)
    } else {
        Ok(Value::FALSE)
    }
}

fn set_clear(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let sid = get_set_id(vm, this)?;
    let s = &mut vm.heap.sets[sid];
    s.items.clear();
    s.index.clear();
    s.live_count = 0;
    Ok(Value::UNDEFINED)
}

fn set_for_each(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let sid = get_set_id(vm, this)?;
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    let this_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let items = vm.heap.sets[sid].items.clone();
    for v in items {
        if v != Value::EMPTY {
            vm.call_value(cb, this_arg, &[v, v, this])?;
        }
    }
    Ok(Value::UNDEFINED)
}

fn set_values(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let sid = get_set_id(vm, this)?;
    let snapshot = if vm.heap.sets[sid].live_count <= 65_536 {
        let vals: Vec<Value> = vm.heap.sets[sid]
            .items
            .iter()
            .copied()
            .filter(|&v| v != Value::EMPTY)
            .collect();
        Some(vals)
    } else {
        None
    };
    Ok(alloc_builtin_iterator(
        vm,
        "\x01set_iter_proto",
        this,
        ITER_MODE_SET_VALUES,
        snapshot,
    ))
}

fn set_entries(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let sid = get_set_id(vm, this)?;
    let snapshot = if vm.heap.sets[sid].live_count <= 65_536 {
        let items: Vec<Value> = vm.heap.sets[sid]
            .items
            .iter()
            .copied()
            .filter(|&v| v != Value::EMPTY)
            .collect();
        let mut out = Vec::with_capacity(items.len());
        for v in items {
            out.push(Value::from_obj_id(vm.heap.alloc_array(vec![v, v])));
        }
        Some(out)
    } else {
        None
    };
    Ok(alloc_builtin_iterator(
        vm,
        "\x01set_iter_proto",
        this,
        ITER_MODE_SET_ENTRIES,
        snapshot,
    ))
}

/// ECMA-262 ES2025 `GetSetRecord(obj)` -> `(other_size, has_fn, keys_fn)`.
fn get_set_record(vm: &mut Vm, obj: Value) -> Result<(f64, Value, Value), Value> {
    let Some(oid) = obj.as_obj_id() else {
        return Err(throw_error_kind(vm, "TypeError", "Argument must be an object"));
    };
    let raw_size = get_prop_atom_checked(vm, oid, atoms::SIZE)?;
    let num_size = to_number_checked(vm, raw_size)?;
    if num_size.is_nan() {
        return Err(throw_error_kind(vm, "TypeError", "Set record size cannot be NaN"));
    }
    let int_size = if num_size.is_infinite() {
        num_size
    } else {
        num_size.trunc()
    };
    if int_size < 0.0 {
        return Err(throw_error_kind(vm, "RangeError", "Set record size must be non-negative"));
    }
    let has_fn = get_prop_atom_checked(vm, oid, atoms::HAS)?;
    if !is_callable(vm, has_fn) {
        return Err(throw_error_kind(vm, "TypeError", "Set record has property must be callable"));
    }
    let keys_fn = get_prop_atom_checked(vm, oid, atoms::KEYS)?;
    if !is_callable(vm, keys_fn) {
        return Err(throw_error_kind(vm, "TypeError", "Set record keys property must be callable"));
    }
    Ok((int_size, has_fn, keys_fn))
}

fn open_set_keys_iter(vm: &mut Vm, other: Value, keys_fn: Value) -> Result<(Value, Value), Value> {
    let iter = vm.call_value(keys_fn, other, &[])?;
    let Some(iter_oid) = iter.as_obj_id() else {
        return Err(throw_error_kind(vm, "TypeError", "Set keys() must return an object"));
    };
    let next_fn = get_prop_atom_checked(vm, iter_oid, atoms::NEXT)?;
    if !is_callable(vm, next_fn) {
        return Err(throw_error_kind(vm, "TypeError", "Iterator next is not callable"));
    }
    Ok((iter, next_fn))
}

fn step_set_keys_iter(vm: &mut Vm, iter: Value, next_fn: Value) -> Result<Option<Value>, Value> {
    let step = vm.call_value(next_fn, iter, &[])?;
    let Some(soid) = step.as_obj_id() else {
        return Err(throw_error_kind(vm, "TypeError", "Iterator result is not an object"));
    };
    let done = get_prop_atom_checked(vm, soid, atoms::DONE)?;
    if vm.is_truthy(done) {
        return Ok(None);
    }
    let val = get_prop_atom_checked(vm, soid, atoms::VALUE)?;
    Ok(Some(val))
}

fn clone_set_data(vm: &mut Vm, sid: usize) -> u32 {
    let items: Vec<Value> = vm.heap.sets[sid]
        .items
        .iter()
        .copied()
        .filter(|&v| v != Value::EMPTY)
        .collect();
    let mut data = SetData::default();
    data.items.reserve(items.len());
    data.index.reserve(items.len());
    for v in items {
        let c = canonicalize_zero(v);
        let kh = map_key_hash(&vm.heap, c);
        if let Entry::Vacant(e) = data.index.entry(kh) {
            let idx = data.items.len();
            data.items.push(c);
            e.insert(idx);
            data.live_count += 1;
        }
    }
    vm.heap.alloc_set(data)
}

#[inline(always)]
fn set_data_insert(vm: &mut Vm, sid: usize, val: Value) {
    fast_set_add(vm, sid, val);
}

#[inline]
fn set_data_remove(vm: &mut Vm, sid: usize, val: Value) -> bool {
    let kh = map_key_hash(&vm.heap, val);
    let s = &mut vm.heap.sets[sid];
    if let Some(idx) = s.index.remove(&kh) {
        s.items[idx] = Value::EMPTY;
        s.live_count -= 1;
        true
    } else {
        false
    }
}

#[inline]
fn set_data_contains(vm: &Vm, sid: usize, val: Value) -> bool {
    let kh = map_key_hash(&vm.heap, val);
    vm.heap.sets[sid].index.contains_key(&kh)
}

fn set_union(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let sid = get_set_id(vm, this)?;
    let other = args.first().copied().unwrap_or(Value::UNDEFINED);
    let (_, _, keys_fn) = get_set_record(vm, other)?;
    let (iter, next_fn) = open_set_keys_iter(vm, other, keys_fn)?;
    let out_oid = clone_set_data(vm, sid);
    let out_sid = vm.heap.objects[out_oid as usize].extra as usize;
    while let Some(v) = step_set_keys_iter(vm, iter, next_fn)? {
        set_data_insert(vm, out_sid, v);
    }
    Ok(Value::from_obj_id(out_oid))
}

fn set_intersection(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let sid = get_set_id(vm, this)?;
    let other = args.first().copied().unwrap_or(Value::UNDEFINED);
    let (other_size, has_fn, keys_fn) = get_set_record(vm, other)?;
    let out_oid = vm.heap.alloc_set(SetData::default());
    let out_sid = vm.heap.objects[out_oid as usize].extra as usize;
    let this_size = vm.heap.sets[sid].live_count as f64;
    if this_size <= other_size {
        let mut idx = 0usize;
        while idx < vm.heap.sets[sid].items.len() {
            let e = vm.heap.sets[sid].items[idx];
            idx += 1;
            if e == Value::EMPTY {
                continue;
            }
            let in_other = vm.call_value(has_fn, other, &[e])?;
            if vm.is_truthy(in_other) && set_data_contains(vm, sid, e) {
                set_data_insert(vm, out_sid, e);
            }
        }
    } else {
        let (iter, next_fn) = open_set_keys_iter(vm, other, keys_fn)?;
        while let Some(e) = step_set_keys_iter(vm, iter, next_fn)? {
            if set_data_contains(vm, sid, e) {
                set_data_insert(vm, out_sid, e);
            }
        }
    }
    Ok(Value::from_obj_id(out_oid))
}

fn set_difference(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let sid = get_set_id(vm, this)?;
    let other = args.first().copied().unwrap_or(Value::UNDEFINED);
    let (other_size, has_fn, keys_fn) = get_set_record(vm, other)?;
    let out_oid = clone_set_data(vm, sid);
    let out_sid = vm.heap.objects[out_oid as usize].extra as usize;
    let this_size = vm.heap.sets[sid].live_count as f64;
    if this_size <= other_size {
        let mut idx = 0usize;
        while idx < vm.heap.sets[out_sid].items.len() {
            let e = vm.heap.sets[out_sid].items[idx];
            idx += 1;
            if e == Value::EMPTY {
                continue;
            }
            let in_other = vm.call_value(has_fn, other, &[e])?;
            if vm.is_truthy(in_other) {
                set_data_remove(vm, out_sid, e);
            }
        }
    } else {
        let (iter, next_fn) = open_set_keys_iter(vm, other, keys_fn)?;
        while let Some(e) = step_set_keys_iter(vm, iter, next_fn)? {
            set_data_remove(vm, out_sid, e);
        }
    }
    Ok(Value::from_obj_id(out_oid))
}

fn set_symmetric_difference(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let sid = get_set_id(vm, this)?;
    let other = args.first().copied().unwrap_or(Value::UNDEFINED);
    let (_, _, keys_fn) = get_set_record(vm, other)?;
    let (iter, next_fn) = open_set_keys_iter(vm, other, keys_fn)?;
    let out_oid = clone_set_data(vm, sid);
    let out_sid = vm.heap.objects[out_oid as usize].extra as usize;
    while let Some(e) = step_set_keys_iter(vm, iter, next_fn)? {
        let in_result = set_data_contains(vm, out_sid, e);
        if set_data_contains(vm, sid, e) {
            if in_result {
                set_data_remove(vm, out_sid, e);
            }
        } else if !in_result {
            set_data_insert(vm, out_sid, e);
        }
    }
    Ok(Value::from_obj_id(out_oid))
}

fn set_is_subset_of(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let sid = get_set_id(vm, this)?;
    let other = args.first().copied().unwrap_or(Value::UNDEFINED);
    let (other_size, has_fn, _) = get_set_record(vm, other)?;
    let this_size = vm.heap.sets[sid].live_count as f64;
    if this_size > other_size {
        return Ok(Value::FALSE);
    }
    let mut idx = 0usize;
    while idx < vm.heap.sets[sid].items.len() {
        let e = vm.heap.sets[sid].items[idx];
        idx += 1;
        if e == Value::EMPTY {
            continue;
        }
        let in_other = vm.call_value(has_fn, other, &[e])?;
        if !vm.is_truthy(in_other) {
            return Ok(Value::FALSE);
        }
    }
    Ok(Value::TRUE)
}

fn set_is_superset_of(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let sid = get_set_id(vm, this)?;
    let other = args.first().copied().unwrap_or(Value::UNDEFINED);
    let (other_size, _, keys_fn) = get_set_record(vm, other)?;
    let this_size = vm.heap.sets[sid].live_count as f64;
    if this_size < other_size {
        return Ok(Value::FALSE);
    }
    let (iter, next_fn) = open_set_keys_iter(vm, other, keys_fn)?;
    while let Some(e) = step_set_keys_iter(vm, iter, next_fn)? {
        if !set_data_contains(vm, sid, e) {
            iterator_close_es(vm, iter, false)?;
            return Ok(Value::FALSE);
        }
    }
    Ok(Value::TRUE)
}

fn set_is_disjoint_from(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let sid = get_set_id(vm, this)?;
    let other = args.first().copied().unwrap_or(Value::UNDEFINED);
    let (other_size, has_fn, keys_fn) = get_set_record(vm, other)?;
    let this_size = vm.heap.sets[sid].live_count as f64;
    if this_size <= other_size {
        let mut idx = 0usize;
        while idx < vm.heap.sets[sid].items.len() {
            let e = vm.heap.sets[sid].items[idx];
            idx += 1;
            if e == Value::EMPTY {
                continue;
            }
            let in_other = vm.call_value(has_fn, other, &[e])?;
            if vm.is_truthy(in_other) {
                return Ok(Value::FALSE);
            }
        }
    } else {
        let (iter, next_fn) = open_set_keys_iter(vm, other, keys_fn)?;
        while let Some(e) = step_set_keys_iter(vm, iter, next_fn)? {
            if set_data_contains(vm, sid, e) {
                iterator_close_es(vm, iter, false)?;
                return Ok(Value::FALSE);
            }
        }
    }
    Ok(Value::TRUE)
}

// ---------- Date ----------

fn current_epoch_ms() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as f64)
        .unwrap_or(0.0)
}

const MAX_DATE_MS: f64 = 8_640_000_000_000_000.0;
const MS_PER_DAY: f64 = 86_400_000.0;
const DAY_NAMES: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
const MONTH_NAMES: [&str; 12] = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
];

/// ECMA-262 §21.4.1.15 `TimeClip(time)`.
#[inline]
fn date_time_clip(time: f64) -> f64 {
    if !time.is_finite() || time.abs() > MAX_DATE_MS {
        return f64::NAN;
    }
    let clipped = time.trunc();
    if clipped == 0.0 { 0.0 } else { clipped }
}

/// ECMA-262 §21.4.1.3 `DayFromYear(y)`.
#[inline]
fn date_day_from_year(y: f64) -> f64 {
    365.0 * (y - 1970.0)
        + ((y - 1969.0) / 4.0).floor()
        - ((y - 1901.0) / 100.0).floor()
        + ((y - 1601.0) / 400.0).floor()
}

#[inline]
fn date_is_leap_year(y: f64) -> bool {
    y.rem_euclid(4.0) == 0.0 && (y.rem_euclid(100.0) != 0.0 || y.rem_euclid(400.0) == 0.0)
}

/// ECMA-262 §21.4.1.12 `MakeTime(hour, min, sec, ms)`.
#[inline]
fn date_make_time(hour: f64, min: f64, sec: f64, ms: f64) -> f64 {
    if !hour.is_finite() || !min.is_finite() || !sec.is_finite() || !ms.is_finite() {
        return f64::NAN;
    }
    let h = hour.trunc();
    let m = min.trunc();
    let s = sec.trunc();
    let milli = ms.trunc();
    h * 3_600_000.0 + m * 60_000.0 + s * 1_000.0 + milli
}

/// ECMA-262 §21.4.1.13 `MakeDay(year, month, date)`.
#[inline]
fn date_make_day(year: f64, month: f64, date: f64) -> f64 {
    if !year.is_finite() || !month.is_finite() || !date.is_finite() {
        return f64::NAN;
    }
    let y = year.trunc();
    let m = month.trunc();
    let dt = date.trunc();
    let ym = y + (m / 12.0).floor();
    if !ym.is_finite() || ym.abs() > 1e8 {
        return f64::NAN;
    }
    let mut mn = m.rem_euclid(12.0) as usize;
    if mn >= 12 {
        mn = 0;
    }
    const CUM_NON_LEAP: [f64; 12] = [0.0, 31.0, 59.0, 90.0, 120.0, 151.0, 181.0, 212.0, 243.0, 273.0, 304.0, 334.0];
    const CUM_LEAP: [f64; 12] = [0.0, 31.0, 60.0, 91.0, 121.0, 152.0, 182.0, 213.0, 244.0, 274.0, 305.0, 335.0];
    let day_start = date_day_from_year(ym)
        + if date_is_leap_year(ym) { CUM_LEAP[mn] } else { CUM_NON_LEAP[mn] };
    if !day_start.is_finite() {
        return f64::NAN;
    }
    day_start + dt - 1.0
}

/// ECMA-262 §21.4.1.14 `MakeDate(day, time)`.
#[inline]
fn date_make_date(day: f64, time: f64) -> f64 {
    if !day.is_finite() || !time.is_finite() {
        return f64::NAN;
    }
    let tv = day * MS_PER_DAY + time;
    if !tv.is_finite() { f64::NAN } else { tv }
}

/// ECMA-262 year normalization for 2-digit years `0 <= trunc(y) <= 99` -> `1900 + trunc(y)`.
#[inline]
fn date_adjust_two_digit_year(y: f64) -> f64 {
    if y.is_finite() {
        let yi = y.trunc();
        if (0.0..=99.0).contains(&yi) {
            return 1900.0 + yi;
        }
    }
    y
}

fn date_now(_vm: &mut Vm, _this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_f64(current_epoch_ms()))
}

fn parse_exact_digits(s: &str, expected_len: usize) -> Option<i64> {
    if s.len() != expected_len || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.parse::<i64>().ok()
}

fn parse_month_name(s: &str) -> Option<i64> {
    if s.len() < 3 {
        return None;
    }
    let prefix = &s[..3];
    for (idx, &m) in MONTH_NAMES.iter().enumerate() {
        if prefix.eq_ignore_ascii_case(m) {
            return Some((idx + 1) as i64);
        }
    }
    None
}

fn parse_iso_date_strict(s: &str) -> Option<f64> {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    // Year: `YYYY` or `±YYYYYY` (reject `-000000` per ECMA-262 §21.4.1.18)
    let (year, mut rest) = if bytes[0] == b'+' || bytes[0] == b'-' {
        if s.len() < 7 {
            return None;
        }
        let mag = parse_exact_digits(&s[1..7], 6)?;
        if bytes[0] == b'-' && mag == 0 {
            return None;
        }
        let y = if bytes[0] == b'-' { -mag } else { mag };
        (y, &s[7..])
    } else {
        if s.len() < 4 {
            return None;
        }
        let y = parse_exact_digits(&s[..4], 4)?;
        (y, &s[4..])
    };

    let mut month: i64 = 1;
    let mut day: i64 = 1;
    if let Some(after_m) = rest.strip_prefix('-') {
        if after_m.len() < 2 {
            return None;
        }
        let m = parse_exact_digits(&after_m[..2], 2)?;
        if !(1..=12).contains(&m) {
            return None;
        }
        month = m;
        rest = &after_m[2..];
        if let Some(after_d) = rest.strip_prefix('-') {
            if after_d.len() < 2 {
                return None;
            }
            let d = parse_exact_digits(&after_d[..2], 2)?;
            if !(1..=31).contains(&d) {
                return None;
            }
            day = d;
            rest = &after_d[2..];
        }
    }

    let mut hour = 0i64;
    let mut min = 0i64;
    let mut sec = 0i64;
    let mut ms = 0i64;
    let mut tz_offset_ms = 0i64;

    if !rest.is_empty() {
        let tp = rest.strip_prefix('T')?;
        // Split optional timezone suffix `Z` or `±HH:MM`
        let (time_core, tz_str) = if let Some(core) = tp.strip_suffix('Z') {
            (core, Some("Z"))
        } else if let Some(sign_pos) = tp.rfind('+').or_else(|| tp.rfind('-')) {
            (&tp[..sign_pos], Some(&tp[sign_pos..]))
        } else {
            (tp, None)
        };
        if let Some(tz) = tz_str {
            if tz != "Z" {
                let tb = tz.as_bytes();
                if tb.len() != 6 || tb[3] != b':' {
                    return None;
                }
                let sign = if tb[0] == b'+' { 1i64 } else { -1i64 };
                let th = parse_exact_digits(&tz[1..3], 2)?;
                let tm = parse_exact_digits(&tz[4..6], 2)?;
                if !(0..=23).contains(&th) || !(0..=59).contains(&tm) {
                    return None;
                }
                tz_offset_ms = sign * (th * 3_600_000 + tm * 60_000);
            }
        }
        let (hms, frac) = match time_core.split_once('.') {
            Some((a, b)) => (a, Some(b)),
            None => (time_core, None),
        };
        let t_parts: Vec<&str> = hms.split(':').collect();
        if t_parts.len() < 2 || t_parts.len() > 3 {
            return None;
        }
        hour = parse_exact_digits(t_parts[0], 2)?;
        min = parse_exact_digits(t_parts[1], 2)?;
        if t_parts.len() == 3 {
            sec = parse_exact_digits(t_parts[2], 2)?;
        }
        if let Some(f) = frac {
            if f.is_empty() || !f.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            let fb = f.as_bytes();
            let d0 = (fb[0] - b'0') as i64;
            let d1 = if fb.len() > 1 { (fb[1] - b'0') as i64 } else { 0 };
            let d2 = if fb.len() > 2 { (fb[2] - b'0') as i64 } else { 0 };
            ms = d0 * 100 + d1 * 10 + d2;
        }
        if hour == 24 {
            if min != 0 || sec != 0 || ms != 0 {
                return None;
            }
        } else if !(0..=23).contains(&hour) || !(0..=59).contains(&min) || !(0..=59).contains(&sec) {
            return None;
        }
    }

    let d = date_make_day(year as f64, (month - 1) as f64, day as f64);
    let t = date_make_time(hour as f64, min as f64, sec as f64, ms as f64);
    let total = date_make_date(d, t) - (tz_offset_ms as f64);
    Some(date_time_clip(total))
}

/// Parse `Date.prototype.toString()`, `toUTCString()`, `toDateString()`, and RFC 2822 strings.
fn parse_rfc_date_str(s: &str) -> Option<f64> {
    // Strip trailing parenthesized timezone description e.g. `(Coordinated Universal Time)`
    let cleaned = match s.find('(') {
        Some(idx) => s[..idx].trim(),
        None => s.trim(),
    };
    let tokens: Vec<&str> = cleaned
        .split(|c: char| c.is_ascii_whitespace() || c == ',')
        .filter(|t| !t.is_empty())
        .collect();
    if tokens.len() < 3 {
        return None;
    }

    // Skip optional weekday token ("Sun".."Sat")
    let mut pos = 0usize;
    if DAY_NAMES.iter().any(|&d| tokens[0].len() >= 3 && tokens[0][..3].eq_ignore_ascii_case(d)) {
        pos = 1;
    }
    if tokens.len() < pos + 3 {
        return None;
    }

    // Either `Mon DD YYYY ...` (`toString`/`toDateString`) or `DD Mon YYYY ...` (`toUTCString`/RFC 2822)
    let (year, month, day) = if let Some(m) = parse_month_name(tokens[pos]) {
        let d = tokens[pos + 1].parse::<i64>().ok()?;
        let y = tokens[pos + 2].parse::<i64>().ok()?;
        (y, m, d)
    } else if let Some(m) = parse_month_name(tokens[pos + 1]) {
        let d = tokens[pos].parse::<i64>().ok()?;
        let y = tokens[pos + 2].parse::<i64>().ok()?;
        (y, m, d)
    } else {
        return None;
    };
    if !(1..=31).contains(&day) {
        return None;
    }

    let mut hour = 0i64;
    let mut min = 0i64;
    let mut sec = 0i64;
    let mut tz_offset_ms = 0i64;
    let mut idx = pos + 3;

    if idx < tokens.len() && tokens[idx].contains(':') {
        let tp: Vec<&str> = tokens[idx].split(':').collect();
        if tp.len() < 2 || tp.len() > 3 {
            return None;
        }
        hour = tp[0].parse::<i64>().ok()?;
        min = tp[1].parse::<i64>().ok()?;
        if tp.len() == 3 {
            sec = tp[2].parse::<i64>().ok()?;
        }
        if !(0..=23).contains(&hour) || !(0..=59).contains(&min) || !(0..=59).contains(&sec) {
            return None;
        }
        idx += 1;
    }

    if idx < tokens.len() {
        let tz_tok = tokens[idx];
        let tz_rest = tz_tok
            .strip_prefix("GMT")
            .or_else(|| tz_tok.strip_prefix("UTC"))
            .or_else(|| tz_tok.strip_prefix("gmt"))
            .or_else(|| tz_tok.strip_prefix("utc"))
            .unwrap_or(tz_tok);
        if !tz_rest.is_empty() && tz_rest != "Z" && tz_rest != "z" {
            let b = tz_rest.as_bytes();
            if (b[0] == b'+' || b[0] == b'-') && (b.len() == 5 || (b.len() == 6 && b[3] == b':')) {
                let sign = if b[0] == b'+' { 1i64 } else { -1i64 };
                let th = parse_exact_digits(&tz_rest[1..3], 2)?;
                let tm = if b.len() == 6 {
                    parse_exact_digits(&tz_rest[4..6], 2)?
                } else {
                    parse_exact_digits(&tz_rest[3..5], 2)?
                };
                if th <= 23 && tm <= 59 {
                    tz_offset_ms = sign * (th * 3_600_000 + tm * 60_000);
                }
            }
        }
    }

    let d = date_make_day(year as f64, (month - 1) as f64, day as f64);
    let t = date_make_time(hour as f64, min as f64, sec as f64, 0.0);
    Some(date_time_clip(date_make_date(d, t) - (tz_offset_ms as f64)))
}

fn parse_iso_date_str(s: &str) -> f64 {
    let s = s.trim();
    if let Some(ms) = parse_iso_date_strict(s) {
        return ms;
    }
    if let Some(ms) = parse_rfc_date_str(s) {
        return ms;
    }
    // Fallback `YYYY/MM/DD` or `MM/DD/YYYY`
    if let Some(slash_parts) = s.split_whitespace().next().map(|d| d.split('/').collect::<Vec<_>>()) {
        if slash_parts.len() == 3 {
            if let (Ok(a), Ok(b), Ok(c)) = (
                slash_parts[0].parse::<i64>(),
                slash_parts[1].parse::<i64>(),
                slash_parts[2].parse::<i64>(),
            ) {
                let (y, m, d) = if slash_parts[0].len() == 4 { (a, b, c) } else { (c, a, b) };
                if (1..=12).contains(&m) && (1..=31).contains(&d) {
                    let day = date_make_day(y as f64, (m - 1) as f64, d as f64);
                    return date_time_clip(date_make_date(day, 0.0));
                }
            }
        }
    }
    f64::NAN
}

fn date_parse_fn(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let s = to_string_checked(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    Ok(Value::from_f64(parse_iso_date_str(&s)))
}

fn date_utc_fn(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    if args.is_empty() {
        return Ok(Value::NAN);
    }
    let y = to_number_checked(vm, args[0])?;
    let m = if args.len() >= 2 { to_number_checked(vm, args[1])? } else { 0.0 };
    let dt = if args.len() >= 3 { to_number_checked(vm, args[2])? } else { 1.0 };
    let h = if args.len() >= 4 { to_number_checked(vm, args[3])? } else { 0.0 };
    let min = if args.len() >= 5 { to_number_checked(vm, args[4])? } else { 0.0 };
    let s = if args.len() >= 6 { to_number_checked(vm, args[5])? } else { 0.0 };
    let milli = if args.len() >= 7 { to_number_checked(vm, args[6])? } else { 0.0 };
    let yr = date_adjust_two_digit_year(y);
    let tv = date_time_clip(date_make_date(date_make_day(yr, m, dt), date_make_time(h, min, s, milli)));
    Ok(Value::from_f64(tv))
}

fn date_ctor_fn(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let ms = if args.is_empty() {
        current_epoch_ms()
    } else if args.len() == 1 {
        let arg = args[0];
        if let Some(oid) = arg.as_obj_id() {
            let o = vm.heap.objects[oid as usize];
            if o.kind == ObjKind::Date {
                date_time_clip(vm.heap.dates[o.extra as usize])
            } else {
                let prim = to_primitive_hint(vm, arg, PrimHint::Default)?;
                if let Some(sid) = prim.as_str_id() {
                    let s = vm.heap.str_ref(sid).to_owned();
                    parse_iso_date_str(&s)
                } else {
                    date_time_clip(to_number_checked(vm, prim)?)
                }
            }
        } else if let Some(sid) = arg.as_str_id() {
            let s = vm.heap.str_ref(sid).to_owned();
            parse_iso_date_str(&s)
        } else {
            date_time_clip(to_number_checked(vm, arg)?)
        }
    } else {
        let y = to_number_checked(vm, args[0])?;
        let m = to_number_checked(vm, args[1])?;
        let dt = if args.len() >= 3 { to_number_checked(vm, args[2])? } else { 1.0 };
        let h = if args.len() >= 4 { to_number_checked(vm, args[3])? } else { 0.0 };
        let min = if args.len() >= 5 { to_number_checked(vm, args[4])? } else { 0.0 };
        let s = if args.len() >= 6 { to_number_checked(vm, args[5])? } else { 0.0 };
        let milli = if args.len() >= 7 { to_number_checked(vm, args[6])? } else { 0.0 };
        let yr = date_adjust_two_digit_year(y);
        date_time_clip(date_make_date(date_make_day(yr, m, dt), date_make_time(h, min, s, milli)))
    };
    let oid = vm.heap.alloc_date(ms);
    Ok(Value::from_obj_id(oid))
}

#[inline]
fn get_date_slot(vm: &mut Vm, this: Value) -> Result<(usize, f64), Value> {
    if let Some(oid) = this.as_obj_id() {
        let obj = vm.heap.objects[oid as usize];
        if obj.kind == ObjKind::Date {
            let did = obj.extra as usize;
            return Ok((did, vm.heap.dates[did]));
        }
    }
    Err(throw_error_kind(vm, "TypeError", "this is not a Date object"))
}

fn get_date_ms(vm: &mut Vm, this: Value) -> Result<f64, Value> {
    get_date_slot(vm, this).map(|(_, ms)| ms)
}

fn decompose_utc(ms: f64) -> Option<(i64, i64, i64, i64, i64, i64, i64, i64)> {
    if !ms.is_finite() {
        return None;
    }
    let total_ms = ms.trunc() as i64;
    let days = total_ms.div_euclid(86_400_000);
    let rem_ms = total_ms.rem_euclid(86_400_000);
    let hour = rem_ms / 3_600_000;
    let min = (rem_ms % 3_600_000) / 60_000;
    let sec = (rem_ms % 60_000) / 1000;
    let millis = rem_ms % 1000;
    let dow = (days + 4).rem_euclid(7); // 1970-01-01 was Thursday (4)

    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as i64;
    let m = (if mp < 10 { mp + 3 } else { mp - 9 }) as i64;
    let year = if m <= 2 { y + 1 } else { y };
    Some((year, m - 1, d, hour, min, sec, millis, dow))
}

fn date_get_time(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_f64(get_date_ms(vm, this)?))
}

fn date_value_of(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_f64(get_date_ms(vm, this)?))
}

fn date_get_timezone_offset(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let ms = get_date_ms(vm, this)?;
    if !ms.is_finite() {
        return Ok(Value::NAN);
    }
    Ok(Value::from_int(0))
}

fn date_get_utc_full_year(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(decompose_utc(get_date_ms(vm, this)?).map(|p| Value::from_int(p.0 as i32)).unwrap_or(Value::NAN))
}
fn date_get_year(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(decompose_utc(get_date_ms(vm, this)?).map(|p| Value::from_int((p.0 - 1900) as i32)).unwrap_or(Value::NAN))
}
fn date_get_utc_month(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(decompose_utc(get_date_ms(vm, this)?).map(|p| Value::from_int(p.1 as i32)).unwrap_or(Value::NAN))
}
fn date_get_utc_date(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(decompose_utc(get_date_ms(vm, this)?).map(|p| Value::from_int(p.2 as i32)).unwrap_or(Value::NAN))
}
fn date_get_utc_hours(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(decompose_utc(get_date_ms(vm, this)?).map(|p| Value::from_int(p.3 as i32)).unwrap_or(Value::NAN))
}
fn date_get_utc_minutes(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(decompose_utc(get_date_ms(vm, this)?).map(|p| Value::from_int(p.4 as i32)).unwrap_or(Value::NAN))
}
fn date_get_utc_seconds(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(decompose_utc(get_date_ms(vm, this)?).map(|p| Value::from_int(p.5 as i32)).unwrap_or(Value::NAN))
}
fn date_get_utc_milliseconds(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(decompose_utc(get_date_ms(vm, this)?).map(|p| Value::from_int(p.6 as i32)).unwrap_or(Value::NAN))
}
fn date_get_utc_day(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(decompose_utc(get_date_ms(vm, this)?).map(|p| Value::from_int(p.7 as i32)).unwrap_or(Value::NAN))
}

fn date_set_time(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (did, _) = get_date_slot(vm, this)?;
    let v = date_time_clip(to_number_checked(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?);
    vm.heap.dates[did] = v;
    Ok(Value::from_f64(v))
}

fn date_set_utc_milliseconds(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (did, t) = get_date_slot(vm, this)?;
    let ms = to_number_checked(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    let Some((y, m, d, h, min, s, _, _)) = decompose_utc(t) else {
        return Ok(Value::NAN);
    };
    let u = date_time_clip(date_make_date(
        date_make_day(y as f64, m as f64, d as f64),
        date_make_time(h as f64, min as f64, s as f64, ms),
    ));
    vm.heap.dates[did] = u;
    Ok(Value::from_f64(u))
}

fn date_set_utc_seconds(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (did, t) = get_date_slot(vm, this)?;
    let s = to_number_checked(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    let ms_arg = if args.len() >= 2 { Some(to_number_checked(vm, args[1])?) } else { None };
    let Some((y, m, d, h, min, _, cur_ms, _)) = decompose_utc(t) else {
        return Ok(Value::NAN);
    };
    let milli = ms_arg.unwrap_or(cur_ms as f64);
    let u = date_time_clip(date_make_date(
        date_make_day(y as f64, m as f64, d as f64),
        date_make_time(h as f64, min as f64, s, milli),
    ));
    vm.heap.dates[did] = u;
    Ok(Value::from_f64(u))
}

fn date_set_utc_minutes(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (did, t) = get_date_slot(vm, this)?;
    let min = to_number_checked(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    let s_arg = if args.len() >= 2 { Some(to_number_checked(vm, args[1])?) } else { None };
    let ms_arg = if args.len() >= 3 { Some(to_number_checked(vm, args[2])?) } else { None };
    let Some((y, m, d, h, _, cur_s, cur_ms, _)) = decompose_utc(t) else {
        return Ok(Value::NAN);
    };
    let s = s_arg.unwrap_or(cur_s as f64);
    let milli = ms_arg.unwrap_or(cur_ms as f64);
    let u = date_time_clip(date_make_date(
        date_make_day(y as f64, m as f64, d as f64),
        date_make_time(h as f64, min, s, milli),
    ));
    vm.heap.dates[did] = u;
    Ok(Value::from_f64(u))
}

fn date_set_utc_hours(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (did, t) = get_date_slot(vm, this)?;
    let h = to_number_checked(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    let min_arg = if args.len() >= 2 { Some(to_number_checked(vm, args[1])?) } else { None };
    let s_arg = if args.len() >= 3 { Some(to_number_checked(vm, args[2])?) } else { None };
    let ms_arg = if args.len() >= 4 { Some(to_number_checked(vm, args[3])?) } else { None };
    let Some((y, m, d, _, cur_min, cur_s, cur_ms, _)) = decompose_utc(t) else {
        return Ok(Value::NAN);
    };
    let min = min_arg.unwrap_or(cur_min as f64);
    let s = s_arg.unwrap_or(cur_s as f64);
    let milli = ms_arg.unwrap_or(cur_ms as f64);
    let u = date_time_clip(date_make_date(
        date_make_day(y as f64, m as f64, d as f64),
        date_make_time(h, min, s, milli),
    ));
    vm.heap.dates[did] = u;
    Ok(Value::from_f64(u))
}

fn date_set_utc_date(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (did, t) = get_date_slot(vm, this)?;
    let dt = to_number_checked(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    let Some((y, m, _, h, min, s, ms, _)) = decompose_utc(t) else {
        return Ok(Value::NAN);
    };
    let u = date_time_clip(date_make_date(
        date_make_day(y as f64, m as f64, dt),
        date_make_time(h as f64, min as f64, s as f64, ms as f64),
    ));
    vm.heap.dates[did] = u;
    Ok(Value::from_f64(u))
}

fn date_set_utc_month(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (did, t) = get_date_slot(vm, this)?;
    let m = to_number_checked(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    let dt_arg = if args.len() >= 2 { Some(to_number_checked(vm, args[1])?) } else { None };
    let Some((y, _, cur_d, h, min, s, ms, _)) = decompose_utc(t) else {
        return Ok(Value::NAN);
    };
    let dt = dt_arg.unwrap_or(cur_d as f64);
    let u = date_time_clip(date_make_date(
        date_make_day(y as f64, m, dt),
        date_make_time(h as f64, min as f64, s as f64, ms as f64),
    ));
    vm.heap.dates[did] = u;
    Ok(Value::from_f64(u))
}

fn date_set_utc_full_year(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (did, cur) = get_date_slot(vm, this)?;
    let t = if cur.is_nan() { 0.0 } else { cur };
    let y = to_number_checked(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    let m_arg = if args.len() >= 2 { Some(to_number_checked(vm, args[1])?) } else { None };
    let dt_arg = if args.len() >= 3 { Some(to_number_checked(vm, args[2])?) } else { None };
    let (_, cur_m, cur_d, h, min, s, ms, _) = decompose_utc(t).unwrap();
    let m = m_arg.unwrap_or(cur_m as f64);
    let dt = dt_arg.unwrap_or(cur_d as f64);
    let u = date_time_clip(date_make_date(
        date_make_day(y, m, dt),
        date_make_time(h as f64, min as f64, s as f64, ms as f64),
    ));
    vm.heap.dates[did] = u;
    Ok(Value::from_f64(u))
}

fn date_set_year(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (did, cur) = get_date_slot(vm, this)?;
    let t = if cur.is_nan() { 0.0 } else { cur };
    let y = to_number_checked(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    if y.is_nan() {
        vm.heap.dates[did] = f64::NAN;
        return Ok(Value::NAN);
    }
    let yr = date_adjust_two_digit_year(y);
    let (_, cur_m, cur_d, h, min, s, ms, _) = decompose_utc(t).unwrap();
    let u = date_time_clip(date_make_date(
        date_make_day(yr, cur_m as f64, cur_d as f64),
        date_make_time(h as f64, min as f64, s as f64, ms as f64),
    ));
    vm.heap.dates[did] = u;
    Ok(Value::from_f64(u))
}

fn format_date_year_4(year: i64) -> String {
    if year < 0 {
        format!("-{:04}", -year)
    } else {
        format!("{year:04}")
    }
}

fn format_date_only_str(ms: f64) -> String {
    let Some((year, month, day, _, _, _, _, dow)) = decompose_utc(ms) else {
        return "Invalid Date".to_owned();
    };
    let wd = DAY_NAMES[dow as usize];
    let mn = MONTH_NAMES[month as usize];
    let ys = format_date_year_4(year);
    format!("{wd} {mn} {day:02} {ys}")
}

fn format_time_only_str(ms: f64) -> String {
    let Some((_, _, _, hour, min, sec, _, _)) = decompose_utc(ms) else {
        return "Invalid Date".to_owned();
    };
    format!("{hour:02}:{min:02}:{sec:02} GMT+0000 (Coordinated Universal Time)")
}

fn date_to_date_string(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let ms = get_date_ms(vm, this)?;
    let out = format_date_only_str(ms);
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn date_to_time_string(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let ms = get_date_ms(vm, this)?;
    let out = format_time_only_str(ms);
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn date_to_string(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let ms = get_date_ms(vm, this)?;
    if !ms.is_finite() {
        return Ok(Value::from_str_id(vm.heap.alloc_str("Invalid Date")));
    }
    let out = format!("{} {}", format_date_only_str(ms), format_time_only_str(ms));
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn date_to_utc_string(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let ms = get_date_ms(vm, this)?;
    let Some((year, month, day, hour, min, sec, _, dow)) = decompose_utc(ms) else {
        return Ok(Value::from_str_id(vm.heap.alloc_str("Invalid Date")));
    };
    let wd = DAY_NAMES[dow as usize];
    let mn = MONTH_NAMES[month as usize];
    let ys = format_date_year_4(year);
    let out = format!("{wd}, {day:02} {mn} {ys} {hour:02}:{min:02}:{sec:02} GMT");
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn date_to_iso_string(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let ms = get_date_ms(vm, this)?;
    if !ms.is_finite() {
        return Err(throw_error_kind(vm, "RangeError", "Invalid time value"));
    }
    let iso = format_iso_date(ms);
    Ok(Value::from_str_id(vm.heap.alloc_string(iso)))
}

/// ECMA-262 §21.4.4.37 `Date.prototype.toJSON(key)` — generic!
fn date_to_json(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let o = box_primitive_obj(vm, this)?;
    let tv = to_primitive_hint(vm, o, PrimHint::Number)?;
    if let Some(n) = tv.as_number() {
        if !n.is_finite() {
            return Ok(Value::NULL);
        }
    }
    let oid = o.as_obj_id().unwrap();
    let to_iso = get_prop_atom_checked(vm, oid, atoms::TO_ISO_STRING)?;
    if !is_callable(vm, to_iso) {
        return Err(throw_error_kind(vm, "TypeError", "toISOString is not a function"));
    }
    vm.call_value(to_iso, o, &[])
}

/// ECMA-262 §21.4.4.45 `Date.prototype[Symbol.toPrimitive](hint)`.
fn date_sym_to_primitive(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if !this.is_obj() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Date.prototype[Symbol.toPrimitive] requires that 'this' be an Object",
        ));
    }
    let hint = args.first().copied().unwrap_or(Value::UNDEFINED);
    let Some(sid) = hint.as_str_id() else {
        return Err(throw_error_kind(vm, "TypeError", "Invalid hint"));
    };
    let try_number = match vm.heap.str_ref(sid) {
        "string" | "default" => false,
        "number" => true,
        _ => return Err(throw_error_kind(vm, "TypeError", "Invalid hint")),
    };
    ordinary_to_primitive(vm, this, try_number)
}

/// Civil calendar conversion from Unix epoch ms (Howard Hinnant algorithm) with ISO-8601 extended years.
pub fn format_iso_date(ms: f64) -> String {
    let Some((year, month0, day, hour, min, sec, millis, _)) = decompose_utc(ms) else {
        return "Invalid Date".to_owned();
    };
    let m = month0 + 1;
    let year_str = if year < 0 {
        format!("-{:06}", -year)
    } else if year > 9999 {
        format!("+{year:06}")
    } else {
        format!("{year:04}")
    };
    format!("{year_str}-{m:02}-{day:02}T{hour:02}:{min:02}:{sec:02}.{millis:03}Z")
}

// ---------- Promise (ES2025/ES2026 Spec Engine) ----------

const STORE_DUMMY_PROMISE: &str = "\x01store:dummy_promise";
const STORE_PROM_THEN_FN: &str = "\x01store:prom_then_fn";
const STORE_PROM_ALL_FUL_FN: &str = "\x01store:prom_all_ful_fn";
const STORE_PROM_ALL_REJ_FN: &str = "\x01store:prom_all_rej_fn";

#[inline]
fn get_dummy_settled_pid(vm: &mut Vm) -> u32 {
    let vm_key = vm as *const Vm as usize;
    let (cached_vm, cached_oid, cached_pid) = DUMMY_PID_CACHE.with(|c| c.get());
    if cached_vm == vm_key
        && (cached_oid as usize) < vm.heap.objects.len()
        && vm.heap.objects[cached_oid as usize].kind == ObjKind::Promise
        && vm.heap.objects[cached_oid as usize].extra == cached_pid
        && vm.heap.promises.get(cached_pid as usize).is_some_and(|p| p.state == PromiseState::Fulfilled)
    {
        return cached_pid;
    }
    let atom = vm.interner.intern(STORE_DUMMY_PROMISE);
    if let Some(oid) = vm.get_global(atom).and_then(Value::as_obj_id) {
        let o = vm.heap.objects[oid as usize];
        if o.kind == ObjKind::Promise {
            DUMMY_PID_CACHE.with(|c| c.set((vm_key, oid, o.extra)));
            return o.extra;
        }
    }
    let p = vm.alloc_resolved_promise(Value::UNDEFINED);
    vm.set_global(atom, p);
    let oid = p.as_obj_id().unwrap();
    let pid = vm.heap.objects[oid as usize].extra;
    DUMMY_PID_CACHE.with(|c| c.set((vm_key, oid, pid)));
    pid
}

#[inline]
fn get_cached_internal_native_fn(vm: &mut Vm, store_name: &str, func: NativeFnPtr) -> u32 {
    let atom = vm.interner.intern(store_name);
    if let Some(oid) = vm.get_global(atom).and_then(Value::as_obj_id) {
        let o = vm.heap.objects[oid as usize];
        if o.kind == ObjKind::NativeFn {
            return oid;
        }
    }
    let oid = vm.heap.alloc_native_fn(atoms::EMPTY, func);
    vm.set_global(atom, Value::from_obj_id(oid));
    oid
}

/// O(1) `proto_epoch`-cached check that `ctor` is the unmodified built-in `Promise`
/// with intact `Promise.resolve`, `Promise.prototype.then`, `Promise.prototype.constructor`,
/// and `Promise[Symbol.species]`.
#[inline]
fn is_default_promise_env(vm: &mut Vm, ctor: Value) -> bool {
    if vm.get_global(atoms::PROMISE) != Some(ctor) {
        return false;
    }
    let cache_key = (
        vm as *const Vm as usize,
        vm.proto_epoch,
        ctor.bits(),
        vm.heap.promise_proto,
    );
    if PROMISE_ENV_CACHE.with(|c| c.get() == cache_key) {
        return true;
    }
    let Some(ctor_oid) = ctor.as_obj_id() else {
        return false;
    };
    let prom_proto = vm.heap.promise_proto;
    if vm.heap.get_own_prop(prom_proto, atoms::CONSTRUCTOR) != Some(ctor)
        || vm.heap.accessors.contains_key(&(prom_proto, atoms::CONSTRUCTOR))
    {
        return false;
    }
    let then_ok = vm
        .heap
        .get_own_prop(prom_proto, atoms::THEN)
        .and_then(Value::as_obj_id)
        .is_some_and(|toid| {
            let tobj = vm.heap.objects[toid as usize];
            tobj.kind == ObjKind::NativeFn
                && std::ptr::fn_addr_eq(
                    vm.heap.native_fns[tobj.extra as usize].func,
                    promise_then as NativeFnPtr,
                )
        })
        && !vm.heap.accessors.contains_key(&(prom_proto, atoms::THEN));
    if !then_ok {
        return false;
    }
    let resolve_ok = vm
        .heap
        .get_own_prop(ctor_oid, atoms::RESOLVE)
        .and_then(Value::as_obj_id)
        .is_some_and(|roid| {
            let robj = vm.heap.objects[roid as usize];
            robj.kind == ObjKind::NativeFn
                && std::ptr::fn_addr_eq(
                    vm.heap.native_fns[robj.extra as usize].func,
                    promise_resolve as NativeFnPtr,
                )
        })
        && !vm.heap.accessors.contains_key(&(ctor_oid, atoms::RESOLVE));
    if !resolve_ok {
        return false;
    }
    let k_species = sym_key_atom(vm, SYM_SPECIES);
    if vm.heap.get_own_prop(ctor_oid, k_species).is_some() {
        return false;
    }
    let species_ok = vm
        .heap
        .accessors
        .get(&(ctor_oid, k_species))
        .and_then(|acc| acc.getter)
        .and_then(Value::as_obj_id)
        .is_some_and(|goid| {
            let gobj = vm.heap.objects[goid as usize];
            gobj.kind == ObjKind::NativeFn
                && std::ptr::fn_addr_eq(
                    vm.heap.native_fns[gobj.extra as usize].func,
                    species_this_getter as NativeFnPtr,
                )
        });
    if species_ok {
        PROMISE_ENV_CACHE.with(|c| c.set(cache_key));
    }
    species_ok
}

#[inline]
fn is_default_array_iter(vm: &mut Vm, val: Value) -> Option<usize> {
    let oid = val.as_obj_id()?;
    let obj = vm.heap.objects[oid as usize];
    if obj.kind != ObjKind::Array
        || obj.shape != vm.heap.array_root_shape
        || (obj.flags & (FLAG_IS_ITERATOR | FLAG_HAS_OWN_META)) != 0
        || (!vm.heap.array_sparse_lengths.is_empty()
            && vm.heap.array_sparse_lengths.contains_key(&obj.extra))
    {
        return None;
    }
    let cache_key = (vm as *const Vm as usize, vm.proto_epoch, vm.heap.array_proto);
    if ARR_ITER_CACHE.with(|c| c.get() == cache_key) {
        return Some(obj.extra as usize);
    }
    let sym_atom = sym_key_atom(vm, SYM_ITERATOR);
    let ok = vm
        .heap
        .get_own_prop(vm.heap.array_proto, sym_atom)
        .and_then(Value::as_obj_id)
        .is_some_and(|ioid| {
            let iobj = vm.heap.objects[ioid as usize];
            iobj.kind == ObjKind::NativeFn
                && std::ptr::fn_addr_eq(
                    vm.heap.native_fns[iobj.extra as usize].func,
                    arr_values as NativeFnPtr,
                )
        })
        && !vm.heap.accessors.contains_key(&(vm.heap.array_proto, sym_atom))
        && vm.heap.get_own_prop(vm.heap.array_proto, atoms::THEN).is_none()
        && vm.heap.get_own_prop(vm.heap.object_proto, atoms::THEN).is_none()
        && !vm.heap.accessors.contains_key(&(vm.heap.array_proto, atoms::THEN))
        && !vm.heap.accessors.contains_key(&(vm.heap.object_proto, atoms::THEN));
    if ok {
        ARR_ITER_CACHE.with(|c| c.set(cache_key));
        Some(obj.extra as usize)
    } else {
        None
    }
}

fn make_bound_native(
    vm: &mut Vm,
    name: Atom,
    func: NativeFnPtr,
    bound_this: Value,
    bound_args: &[Value],
) -> Value {
    let target = vm.heap.alloc_native_fn(name, func);
    let boid = vm.heap.alloc_bound_fn(BoundFnData {
        target,
        bound_this,
        bound_args: bound_args.to_vec(),
    });
    def_fn_meta(vm, boid, "", 1);
    Value::from_obj_id(boid)
}

#[derive(Clone, Copy)]
struct PromiseCapability {
    promise: Value,
    resolve: Value,
    reject: Value,
}

fn make_resolving_functions(vm: &mut Vm, promise_oid: u32) -> (Value, Value) {
    let st = vm.heap.alloc_plain_obj();
    vm.heap.set_own_prop(st, atoms::VALUE, Value::from_obj_id(promise_oid));
    vm.heap.set_own_prop(st, atoms::DONE, Value::FALSE);
    let st_val = Value::from_obj_id(st);
    let res = make_bound_native(vm, atoms::RESOLVE, promise_resolve_fn_impl, st_val, &[]);
    let rej = make_bound_native(vm, atoms::REJECT, promise_reject_fn_impl, st_val, &[]);
    (res, rej)
}

fn promise_resolve_fn_impl(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(st) = this.as_obj_id() else {
        return Ok(Value::UNDEFINED);
    };
    if vm.heap.get_own_prop(st, atoms::DONE) == Some(Value::TRUE) {
        return Ok(Value::UNDEFINED);
    }
    vm.heap.set_own_prop(st, atoms::DONE, Value::TRUE);
    let Some(p_oid) = vm.heap.get_own_prop(st, atoms::VALUE).and_then(Value::as_obj_id) else {
        return Ok(Value::UNDEFINED);
    };
    let val = args.first().copied().unwrap_or(Value::UNDEFINED);
    resolve_promise_inner(vm, p_oid, val);
    Ok(Value::UNDEFINED)
}

fn promise_reject_fn_impl(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(st) = this.as_obj_id() else {
        return Ok(Value::UNDEFINED);
    };
    if vm.heap.get_own_prop(st, atoms::DONE) == Some(Value::TRUE) {
        return Ok(Value::UNDEFINED);
    }
    vm.heap.set_own_prop(st, atoms::DONE, Value::TRUE);
    let Some(p_oid) = vm.heap.get_own_prop(st, atoms::VALUE).and_then(Value::as_obj_id) else {
        return Ok(Value::UNDEFINED);
    };
    let pid = vm.heap.objects[p_oid as usize].extra;
    let reason = args.first().copied().unwrap_or(Value::UNDEFINED);
    vm.settle_promise(pid, PromiseState::Rejected, reason);
    Ok(Value::UNDEFINED)
}

fn promise_resolve_thenable_job(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(st) = this.as_obj_id() else {
        return Ok(Value::UNDEFINED);
    };
    let a_p = vm.interner.intern("p");
    let a_thenable = vm.interner.intern("t");
    let a_fn = vm.interner.intern("f");
    let Some(p_oid) = vm.heap.get_own_prop(st, a_p).and_then(Value::as_obj_id) else {
        return Ok(Value::UNDEFINED);
    };
    let thenable = vm.heap.get_own_prop(st, a_thenable).unwrap_or(Value::UNDEFINED);
    let then_fn = vm.heap.get_own_prop(st, a_fn).unwrap_or(Value::UNDEFINED);
    let (res, rej) = make_resolving_functions(vm, p_oid);
    if let Err(e) = vm.call_value(then_fn, thenable, &[res, rej]) {
        let _ = vm.call_value(rej, Value::UNDEFINED, &[e]);
    }
    Ok(Value::UNDEFINED)
}

/// ECMA-262 §27.2.1.3.2 Promise Resolve Function body (self-resolution check + thenable unwrapping).
fn resolve_promise_inner(vm: &mut Vm, p_oid: u32, val: Value) {
    let pid = vm.heap.objects[p_oid as usize].extra;
    if val == Value::from_obj_id(p_oid) {
        let err = throw_error_kind(vm, "TypeError", "Chaining cycle detected for promise");
        vm.settle_promise(pid, PromiseState::Rejected, err);
        return;
    }
    let Some(val_oid) = val.as_obj_id() else {
        vm.settle_promise(pid, PromiseState::Fulfilled, val);
        return;
    };
    let then_action = match get_prop_atom_checked(vm, val_oid, atoms::THEN) {
        Ok(t) => t,
        Err(e) => {
            vm.settle_promise(pid, PromiseState::Rejected, e);
            return;
        }
    };
    if !is_callable(vm, then_action) {
        vm.settle_promise(pid, PromiseState::Fulfilled, val);
        return;
    }
    let st = vm.heap.alloc_plain_obj();
    let a_p = vm.interner.intern("p");
    let a_thenable = vm.interner.intern("t");
    let a_fn = vm.interner.intern("f");
    vm.heap.set_own_prop(st, a_p, Value::from_obj_id(p_oid));
    vm.heap.set_own_prop(st, a_thenable, val);
    vm.heap.set_own_prop(st, a_fn, then_action);
    let job_cb = make_bound_native(
        vm,
        atoms::EMPTY,
        promise_resolve_thenable_job,
        Value::from_obj_id(st),
        &[],
    );
    let dummy = get_dummy_settled_pid(vm);
    vm.enqueue_microtask(job_cb, Value::UNDEFINED, dummy);
}

fn cap_executor_fn(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(st) = this.as_obj_id() else {
        return Err(throw_error_kind(vm, "TypeError", "Invalid capability state"));
    };
    let cur_res = vm.heap.get_own_prop(st, atoms::RESOLVE).unwrap_or(Value::UNDEFINED);
    let cur_rej = vm.heap.get_own_prop(st, atoms::REJECT).unwrap_or(Value::UNDEFINED);
    if !cur_res.is_undefined() || !cur_rej.is_undefined() {
        return Err(throw_error_kind(vm, "TypeError", "Promise executor already called"));
    }
    vm.heap.set_own_prop(st, atoms::RESOLVE, args.first().copied().unwrap_or(Value::UNDEFINED));
    vm.heap.set_own_prop(st, atoms::REJECT, args.get(1).copied().unwrap_or(Value::UNDEFINED));
    Ok(Value::UNDEFINED)
}

/// ECMA-262 §27.2.1.5 `NewPromiseCapability(C)`.
fn new_promise_capability(vm: &mut Vm, ctor: Value) -> Result<PromiseCapability, Value> {
    if !is_callable(vm, ctor) {
        return Err(throw_error_kind(vm, "TypeError", "Promise constructor is not a function"));
    }
    if vm.get_global(atoms::PROMISE) == Some(ctor) {
        let (oid, _) = vm.alloc_pending_promise();
        let (resolve, reject) = make_resolving_functions(vm, oid);
        return Ok(PromiseCapability {
            promise: Value::from_obj_id(oid),
            resolve,
            reject,
        });
    }
    // Synthesized empty default subclass constructor (`class Sub extends Promise {}`) lacks implicit `super(...args)`
    // forwarding in bytecode: construct a real Promise instance inheriting from `Sub.prototype`!
    if let (Some(coid), Some(promise_oid)) = (
        ctor.as_obj_id(),
        vm.get_global(atoms::PROMISE).and_then(Value::as_obj_id),
    ) {
        let co = vm.heap.objects[coid as usize];
        if co.kind == ObjKind::Closure {
            let chunk = &vm.program.chunks[vm.heap.closures[co.extra as usize].chunk_idx as usize];
            let is_empty_default = chunk.param_count == 0
                && chunk.code.len() <= 2
                && chunk.code.iter().all(|ins| {
                    matches!(
                        ins.op,
                        kodra_bytecode::Op::ReturnUndefined
                            | kodra_bytecode::Op::LoadUndefined
                            | kodra_bytecode::Op::Return
                    )
                });
            if is_empty_default {
                let mut cur = vm.heap.get_proto(coid);
                let mut depth = 0;
                let mut inherits_promise = false;
                while cur != INVALID_OBJ && depth < 64 {
                    if cur == promise_oid {
                        inherits_promise = true;
                        break;
                    }
                    cur = vm.heap.get_proto(cur);
                    depth += 1;
                }
                if inherits_promise {
                    let (oid, _) = vm.alloc_pending_promise();
                    if let Some(sub_proto) = vm
                        .heap
                        .get_own_prop(coid, atoms::PROTOTYPE)
                        .and_then(Value::as_obj_id)
                    {
                        vm.heap.mark_as_proto(sub_proto);
                        vm.heap.set_proto(oid, sub_proto);
                    }
                    let (resolve, reject) = make_resolving_functions(vm, oid);
                    return Ok(PromiseCapability {
                        promise: Value::from_obj_id(oid),
                        resolve,
                        reject,
                    });
                }
            }
        }
    }
    let st = vm.heap.alloc_plain_obj();
    vm.heap.set_own_prop(st, atoms::RESOLVE, Value::UNDEFINED);
    vm.heap.set_own_prop(st, atoms::REJECT, Value::UNDEFINED);
    let exec = make_bound_native(vm, atoms::EMPTY, cap_executor_fn, Value::from_obj_id(st), &[]);
    let exec_oid = exec.as_obj_id().unwrap();
    def_fn_meta(vm, exec_oid, "", 2);
    let promise = vm.construct_value(ctor, &[exec])?;
    let resolve = vm.heap.get_own_prop(st, atoms::RESOLVE).unwrap_or(Value::UNDEFINED);
    let reject = vm.heap.get_own_prop(st, atoms::REJECT).unwrap_or(Value::UNDEFINED);
    if !is_callable(vm, resolve) || !is_callable(vm, reject) {
        return Err(throw_error_kind(vm, "TypeError", "Promise resolve or reject function is not callable"));
    }
    Ok(PromiseCapability {
        promise,
        resolve,
        reject,
    })
}

/// ECMA-262 §27.2.4.7.1 `PromiseResolve(C, x)`.
fn promise_resolve_es(vm: &mut Vm, ctor: Value, x: Value) -> Result<Value, Value> {
    if !ctor.is_obj() {
        return Err(throw_error_kind(vm, "TypeError", "Promise.resolve called on non-object"));
    }
    let is_builtin = vm.get_global(atoms::PROMISE) == Some(ctor);
    if let Some(xoid) = x.as_obj_id() {
        let xobj = vm.heap.objects[xoid as usize];
        if xobj.kind == ObjKind::Promise {
            if is_builtin
                && xobj.shape == vm.heap.promise_root_shape
                && (xobj.flags & FLAG_HAS_OWN_META) == 0
                && is_default_promise_env(vm, ctor)
            {
                return Ok(x);
            }
            let x_ctor = get_prop_atom_checked(vm, xoid, atoms::CONSTRUCTOR)?;
            if vm.strict_eq(x_ctor, ctor) {
                return Ok(x);
            }
        } else if is_builtin {
            // Fast path for plain non-thenable objects (avoids capability + BoundFn allocations).
            if xobj.kind == ObjKind::Plain
                && (xobj.flags & FLAG_HAS_OWN_META) == 0
                && vm.heap.get_proto(xoid) == vm.heap.object_proto
                && vm.heap.get_own_prop(xoid, atoms::THEN).is_none()
                && vm.heap.get_own_prop(vm.heap.object_proto, atoms::THEN).is_none()
                && (vm.heap.accessors.is_empty()
                    || (!vm.heap.accessors.contains_key(&(xoid, atoms::THEN))
                        && !vm.heap.accessors.contains_key(&(vm.heap.object_proto, atoms::THEN))))
            {
                return Ok(vm.alloc_resolved_promise(x));
            }
            let (p_oid, _) = vm.alloc_pending_promise();
            resolve_promise_inner(vm, p_oid, x);
            return Ok(Value::from_obj_id(p_oid));
        }
    } else if is_builtin {
        // Primitive values can never be Promises or thenables.
        return Ok(vm.alloc_resolved_promise(x));
    }
    let cap = new_promise_capability(vm, ctor)?;
    vm.call_value(cap.resolve, Value::UNDEFINED, &[x])?;
    Ok(cap.promise)
}

/// Helper: await any JS value/Promise/thenable and call `on_fulfilled(v)` or `on_rejected(e)` asynchronously.
fn await_value_with_callbacks(
    vm: &mut Vm,
    val: Value,
    on_fulfilled: Value,
    on_rejected: Value,
) -> Result<(), Value> {
    let promise_ctor = vm.get_global(atoms::PROMISE).unwrap_or(Value::UNDEFINED);
    let p = promise_resolve_es(vm, promise_ctor, val)?;
    let _ = invoke_then_val(vm, p, on_fulfilled, on_rejected)?;
    Ok(())
}

/// Invoke `target.then(on_fulfilled, on_rejected)` per ECMA-262 `Invoke(target, "then", ...)`.
fn invoke_then_val(
    vm: &mut Vm,
    target: Value,
    on_fulfilled: Value,
    on_rejected: Value,
) -> Result<Value, Value> {
    let then_fn = get_val_prop_atom(vm, target, atoms::THEN)?;
    if !is_callable(vm, then_fn) {
        return Err(throw_error_kind(vm, "TypeError", "then is not a function"));
    }
    vm.call_value(then_fn, target, &[on_fulfilled, on_rejected])
}

/// ECMA-262 §7.3.22 `SpeciesConstructor(O, defaultConstructor)` for Promise.
fn promise_species_ctor(vm: &mut Vm, oid: u32) -> Result<Value, Value> {
    let default_ctor = vm.get_global(atoms::PROMISE).unwrap_or(Value::UNDEFINED);
    let c = get_prop_atom_checked(vm, oid, atoms::CONSTRUCTOR)?;
    if c.is_undefined() {
        return Ok(default_ctor);
    }
    if !c.is_obj() {
        return Err(throw_error_kind(vm, "TypeError", "Promise constructor property is not an object"));
    }
    let s = get_sym_prop_val(vm, c, SYM_SPECIES)?;
    if s.is_nullish() {
        return Ok(default_ctor);
    }
    if !is_callable(vm, s) {
        return Err(throw_error_kind(vm, "TypeError", "Symbol.species is not a constructor"));
    }
    Ok(s)
}

fn promise_ctor_fn(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let exec = args.first().copied().unwrap_or(Value::UNDEFINED);
    if !is_callable(vm, exec) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Promise resolver is not a function",
        ));
    }
    let (oid, _) = vm.alloc_pending_promise();
    let (resolve_fn, reject_fn) = make_resolving_functions(vm, oid);
    if let Err(err) = vm.call_value(exec, Value::UNDEFINED, &[resolve_fn, reject_fn]) {
        let _ = vm.call_value(reject_fn, Value::UNDEFINED, &[err]);
    }
    Ok(Value::from_obj_id(oid))
}

fn promise_resolve(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let x = args.first().copied().unwrap_or(Value::UNDEFINED);
    promise_resolve_es(vm, this, x)
}

fn promise_reject(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if !this.is_obj() {
        return Err(throw_error_kind(vm, "TypeError", "Promise.reject called on non-object"));
    }
    let r = args.first().copied().unwrap_or(Value::UNDEFINED);
    let cap = new_promise_capability(vm, this)?;
    vm.call_value(cap.reject, Value::UNDEFINED, &[r])?;
    Ok(cap.promise)
}

fn promise_with_resolvers(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    if !this.is_obj() {
        return Err(throw_error_kind(vm, "TypeError", "Promise.withResolvers called on non-object"));
    }
    let cap = new_promise_capability(vm, this)?;
    let out = vm.heap.alloc_plain_obj();
    let a_promise = vm.interner.intern("promise");
    vm.heap.set_own_prop(out, a_promise, cap.promise);
    vm.heap.set_own_prop(out, atoms::RESOLVE, cap.resolve);
    vm.heap.set_own_prop(out, atoms::REJECT, cap.reject);
    Ok(Value::from_obj_id(out))
}

fn promise_try(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if !this.is_obj() {
        return Err(throw_error_kind(vm, "TypeError", "Promise.try called on non-object"));
    }
    let cap = new_promise_capability(vm, this)?;
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    let call_args = if args.len() > 1 { &args[1..] } else { &[] };
    match vm.call_value(cb, Value::UNDEFINED, call_args) {
        Ok(val) => {
            vm.call_value(cap.resolve, Value::UNDEFINED, &[val])?;
        }
        Err(err) => {
            vm.call_value(cap.reject, Value::UNDEFINED, &[err])?;
        }
    }
    Ok(cap.promise)
}

fn promise_get_resolve(vm: &mut Vm, ctor: Value) -> Result<Value, Value> {
    let Some(coid) = ctor.as_obj_id() else {
        return Err(throw_error_kind(vm, "TypeError", "Promise combinator called on non-object"));
    };
    let res_fn = get_prop_atom_checked(vm, coid, atoms::RESOLVE)?;
    if !is_callable(vm, res_fn) {
        return Err(throw_error_kind(vm, "TypeError", "Promise.resolve is not a function"));
    }
    Ok(res_fn)
}

fn alloc_aggregate_error_with_vec(vm: &mut Vm, errors: Vec<Value>, msg: Option<String>) -> Value {
    let proto_key = vm.interner.intern("\x01agg_err_proto");
    let agg_proto = vm
        .get_global(proto_key)
        .and_then(Value::as_obj_id)
        .unwrap_or(vm.heap.error_proto);
    let shape = vm.heap.shapes.root_for_proto(agg_proto);
    let (frames, frames_truncated, omitted_frames) = vm.capture_raw_stack();
    let data = ErrorData {
        name: "AggregateError".into(),
        message: msg.as_deref().unwrap_or("").into(),
        frames,
        frames_truncated,
        omitted_frames,
        code: Some(kodra_diag::codes::E3007_UNCAUGHT_ERROR),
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
    if let Some(m) = msg {
        let m_val = Value::from_str_id(vm.heap.alloc_string(m));
        vm.heap.set_own_prop(oid, atoms::MESSAGE, m_val);
        set_prop_attrs(vm, oid, atoms::MESSAGE, true, false, true);
    }
    let a_errors = vm.interner.intern("errors");
    let errs_arr = Value::from_obj_id(vm.heap.alloc_array(errors));
    vm.heap.set_own_prop(oid, a_errors, errs_arr);
    set_prop_attrs(vm, oid, a_errors, true, false, true);
    Value::from_obj_id(oid)
}

/// Shared iterator loop for `Promise.all`, `Promise.race`, `Promise.allSettled`, `Promise.any`.
/// Handles exact `IteratorStep` vs `IteratorClose` boundary per ECMA-262!
fn promise_iterate_es<F>(vm: &mut Vm, iterable: Value, mut body: F) -> Result<(), Value>
where
    F: FnMut(&mut Vm, Value) -> Result<(), Value>,
{
    if iterable.is_nullish() {
        return Err(throw_error_kind(vm, "TypeError", "Value is not iterable"));
    }
    let iter_method = get_sym_prop_val(vm, iterable, SYM_ITERATOR)?;
    if iter_method.is_nullish() || !is_callable(vm, iter_method) {
        return Err(throw_error_kind(vm, "TypeError", "Value is not iterable"));
    }
    let iter = vm.call_value(iter_method, iterable, &[])?;
    let Some(iter_oid) = iter.as_obj_id() else {
        return Err(throw_error_kind(vm, "TypeError", "Iterator is not an object"));
    };
    let next_fn = get_prop_atom_checked(vm, iter_oid, atoms::NEXT)?;
    loop {
        // Step errors (`next()`, non-object result, `.done`, `.value`) do NOT close the iterator!
        let step = vm.call_value(next_fn, iter, &[])?;
        let Some(step_oid) = step.as_obj_id() else {
            return Err(throw_error_kind(vm, "TypeError", "Iterator result is not an object"));
        };
        let done_val = get_prop_atom_checked(vm, step_oid, atoms::DONE)?;
        if vm.is_truthy(done_val) {
            return Ok(());
        }
        let next_val = get_prop_atom_checked(vm, step_oid, atoms::VALUE)?;
        if let Err(e) = body(vm, next_val) {
            let _ = iterator_close_es(vm, iter, true);
            return Err(e);
        }
    }
}

fn promise_all_elem_fulfilled(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(elem_st) = this.as_obj_id() else {
        return Ok(Value::UNDEFINED);
    };
    if vm.heap.get_own_prop(elem_st, atoms::DONE) == Some(Value::TRUE) {
        return Ok(Value::UNDEFINED);
    }
    vm.heap.set_own_prop(elem_st, atoms::DONE, Value::TRUE);
    let a_shared = vm.interner.intern("s");
    let a_idx = vm.interner.intern("i");
    let a_rem = vm.interner.intern("r");
    let a_vals = vm.interner.intern("v");
    let a_res = vm.interner.intern("res");
    let Some(shared) = vm.heap.get_own_prop(elem_st, a_shared).and_then(Value::as_obj_id) else {
        return Ok(Value::UNDEFINED);
    };
    let idx = vm.heap.get_own_prop(elem_st, a_idx).and_then(Value::as_int).unwrap_or(0) as usize;
    let val = args.first().copied().unwrap_or(Value::UNDEFINED);
    if let Some(vals_oid) = vm.heap.get_own_prop(shared, a_vals).and_then(Value::as_obj_id) {
        let aid = vm.heap.objects[vals_oid as usize].extra as usize;
        if idx >= vm.heap.arrays[aid].len() {
            vm.heap.arrays[aid].resize(idx + 1, Value::UNDEFINED);
            vm.heap.sync_array_header(aid);
        }
        vm.heap.arrays[aid][idx] = val;
    }
    let rem = vm.heap.get_own_prop(shared, a_rem).and_then(Value::as_int).unwrap_or(1) - 1;
    vm.heap.set_own_prop(shared, a_rem, Value::from_int(rem));
    if rem == 0 {
        let vals_arr = vm.heap.get_own_prop(shared, a_vals).unwrap_or(Value::UNDEFINED);
        let resolve = vm.heap.get_own_prop(shared, a_res).unwrap_or(Value::UNDEFINED);
        vm.call_value(resolve, Value::UNDEFINED, &[vals_arr])?;
    }
    Ok(Value::UNDEFINED)
}

fn promise_all_fast_elem_cb(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    // `bound_args = [idx]`, microtask argument is `args[1]`
    let Some(shared) = this.as_obj_id() else {
        return Ok(Value::UNDEFINED);
    };
    let idx = args.first().and_then(|v| v.as_int()).unwrap_or(0) as usize;
    let val = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let obj = &mut vm.heap.objects[shared as usize];
    let rem = obj.inline_slots[0].as_int().unwrap_or(1) - 1;
    obj.inline_slots[0] = Value::from_int(rem);
    let vals_val = obj.inline_slots[1];
    let out_oid_val = obj.inline_slots[2];
    if let Some(vals_oid) = vals_val.as_obj_id() {
        let aid = vm.heap.objects[vals_oid as usize].extra as usize;
        if idx < vm.heap.arrays[aid].len() {
            vm.heap.arrays[aid][idx] = val;
        }
    }
    if rem == 0 {
        if let Some(out_oid) = out_oid_val.as_obj_id() {
            if is_default_array_iter(vm, vals_val).is_some() {
                let out_pid = vm.heap.objects[out_oid as usize].extra;
                vm.settle_promise(out_pid, PromiseState::Fulfilled, vals_val);
            } else {
                resolve_promise_inner(vm, out_oid, vals_val);
            }
        }
    }
    Ok(Value::UNDEFINED)
}

fn promise_all_fast_reject_cb(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if let Some(out_oid) = this.as_obj_id() {
        let out_pid = vm.heap.objects[out_oid as usize].extra;
        let reason = args.first().copied().unwrap_or(Value::UNDEFINED);
        vm.settle_promise(out_pid, PromiseState::Rejected, reason);
    }
    Ok(Value::UNDEFINED)
}

fn promise_all(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if !this.is_obj() {
        return Err(throw_error_kind(vm, "TypeError", "Promise.all called on non-object"));
    }
    let iterable = args.first().copied().unwrap_or(Value::UNDEFINED);

    // Fast path: unmodified built-in `Promise` + standard dense `Array` of native Promises/primitives.
    // Preserves exact ECMA-262 microtask ordering while skipping iterator `{value, done}` objects,
    // `PromiseCapability` wrappers, and discarded `.then()` promises (~15x fewer allocations!).
    if is_default_promise_env(vm, this) {
        if let Some(aid) = is_default_array_iter(vm, iterable) {
            let len = vm.heap.arrays[aid].len();
            if len == 0 {
                let empty_arr = Value::from_obj_id(vm.heap.alloc_array(Vec::new()));
                return Ok(vm.alloc_resolved_promise(empty_arr));
            }
            let prom_shape = vm.heap.promise_root_shape;
            let all_fast = vm.heap.arrays[aid].iter().all(|&v| {
                if let Some(poid) = v.as_obj_id() {
                    let po = vm.heap.objects[poid as usize];
                    po.kind == ObjKind::Promise
                        && po.shape == prom_shape
                        && (po.flags & FLAG_HAS_OWN_META) == 0
                } else {
                    true
                }
            });
            if all_fast {
                let (out_oid, _) = vm.alloc_pending_promise();
                let vals_oid = vm.heap.alloc_array(vec![Value::UNDEFINED; len]);
                let shared = vm.heap.alloc_plain_obj();
                {
                    let sobj = &mut vm.heap.objects[shared as usize];
                    sobj.slot_len = 3;
                    sobj.inline_slots[0] = Value::from_int(len as i32);
                    sobj.inline_slots[1] = Value::from_obj_id(vals_oid);
                    sobj.inline_slots[2] = Value::from_obj_id(out_oid);
                }
                let elem_fn_oid =
                    get_cached_internal_native_fn(vm, STORE_PROM_ALL_FUL_FN, promise_all_fast_elem_cb);
                let rej_fn_oid =
                    get_cached_internal_native_fn(vm, STORE_PROM_ALL_REJ_FN, promise_all_fast_reject_cb);
                let on_rej = Value::from_obj_id(vm.heap.alloc_bound_fn(BoundFnData {
                    target: rej_fn_oid,
                    bound_this: Value::from_obj_id(out_oid),
                    bound_args: Vec::new(),
                }));
                let dummy = get_dummy_settled_pid(vm);
                let shared_val = Value::from_obj_id(shared);
                for idx in 0..len {
                    let raw = vm.heap.arrays[aid][idx];
                    let item = if raw == Value::EMPTY { Value::UNDEFINED } else { raw };
                    let on_ful = Value::from_obj_id(vm.heap.alloc_bound_fn(BoundFnData {
                        target: elem_fn_oid,
                        bound_this: shared_val,
                        bound_args: vec![Value::from_int(idx as i32)],
                    }));
                    if let Some(poid) = item.as_obj_id() {
                        let item_pid = vm.heap.objects[poid as usize].extra as usize;
                        let st = vm.heap.promises[item_pid].state;
                        let res = vm.heap.promises[item_pid].result;
                        match st {
                            PromiseState::Pending => {
                                vm.heap.promises[item_pid].reactions.push(PromiseReaction {
                                    on_fulfilled: Some(on_ful),
                                    on_rejected: Some(on_rej),
                                    target_promise: dummy,
                                });
                            }
                            PromiseState::Fulfilled => {
                                vm.enqueue_microtask(on_ful, res, dummy);
                            }
                            PromiseState::Rejected => {
                                vm.enqueue_microtask(on_rej, res, dummy);
                            }
                        }
                    } else {
                        vm.enqueue_microtask(on_ful, item, dummy);
                    }
                }
                return Ok(Value::from_obj_id(out_oid));
            }
        }
    }

    let cap = new_promise_capability(vm, this)?;
    let resolve_fn = match promise_get_resolve(vm, this) {
        Ok(f) => f,
        Err(e) => {
            let _ = vm.call_value(cap.reject, Value::UNDEFINED, &[e]);
            return Ok(cap.promise);
        }
    };

    let vals_oid = vm.heap.alloc_array(Vec::new());
    let shared = vm.heap.alloc_plain_obj();
    let a_rem = vm.interner.intern("r");
    let a_vals = vm.interner.intern("v");
    let a_res = vm.interner.intern("res");
    let a_shared = vm.interner.intern("s");
    let a_idx = vm.interner.intern("i");
    vm.heap.set_own_prop(shared, a_rem, Value::from_int(1));
    vm.heap.set_own_prop(shared, a_vals, Value::from_obj_id(vals_oid));
    vm.heap.set_own_prop(shared, a_res, cap.resolve);

    let mut index = 0i32;
    let iter_res = promise_iterate_es(vm, iterable, |vm, item| {
        let next_p = vm.call_value(resolve_fn, this, &[item])?;
        let aid = vm.heap.objects[vals_oid as usize].extra as usize;
        vm.heap.arrays[aid].push(Value::UNDEFINED);
        vm.heap.sync_array_header(aid);

        let cur_rem = vm.heap.get_own_prop(shared, a_rem).and_then(Value::as_int).unwrap_or(0);
        vm.heap.set_own_prop(shared, a_rem, Value::from_int(cur_rem + 1));

        let elem_st = vm.heap.alloc_plain_obj();
        vm.heap.set_own_prop(elem_st, atoms::DONE, Value::FALSE);
        vm.heap.set_own_prop(elem_st, a_shared, Value::from_obj_id(shared));
        vm.heap.set_own_prop(elem_st, a_idx, Value::from_int(index));
        let on_ful = make_bound_native(
            vm,
            atoms::EMPTY,
            promise_all_elem_fulfilled,
            Value::from_obj_id(elem_st),
            &[],
        );
        index += 1;
        let _ = invoke_then_val(vm, next_p, on_ful, cap.reject)?;
        Ok(())
    });

    if let Err(e) = iter_res {
        let _ = vm.call_value(cap.reject, Value::UNDEFINED, &[e]);
        return Ok(cap.promise);
    }
    let rem = vm.heap.get_own_prop(shared, a_rem).and_then(Value::as_int).unwrap_or(1) - 1;
    vm.heap.set_own_prop(shared, a_rem, Value::from_int(rem));
    if rem == 0 {
        if let Err(e) = vm.call_value(cap.resolve, Value::UNDEFINED, &[Value::from_obj_id(vals_oid)]) {
            let _ = vm.call_value(cap.reject, Value::UNDEFINED, &[e]);
        }
    }
    Ok(cap.promise)
}

fn promise_race(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if !this.is_obj() {
        return Err(throw_error_kind(vm, "TypeError", "Promise.race called on non-object"));
    }
    let cap = new_promise_capability(vm, this)?;
    let resolve_fn = match promise_get_resolve(vm, this) {
        Ok(f) => f,
        Err(e) => {
            let _ = vm.call_value(cap.reject, Value::UNDEFINED, &[e]);
            return Ok(cap.promise);
        }
    };
    let iterable = args.first().copied().unwrap_or(Value::UNDEFINED);
    let iter_res = promise_iterate_es(vm, iterable, |vm, item| {
        let next_p = vm.call_value(resolve_fn, this, &[item])?;
        let _ = invoke_then_val(vm, next_p, cap.resolve, cap.reject)?;
        Ok(())
    });
    if let Err(e) = iter_res {
        let _ = vm.call_value(cap.reject, Value::UNDEFINED, &[e]);
    }
    Ok(cap.promise)
}

fn promise_all_settled_elem_cb(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(elem_st) = this.as_obj_id() else {
        return Ok(Value::UNDEFINED);
    };
    if vm.heap.get_own_prop(elem_st, atoms::DONE) == Some(Value::TRUE) {
        return Ok(Value::UNDEFINED);
    }
    vm.heap.set_own_prop(elem_st, atoms::DONE, Value::TRUE);
    let is_rej = args.first().copied() == Some(Value::TRUE);
    let val = args.get(1).copied().unwrap_or(Value::UNDEFINED);

    let a_shared = vm.interner.intern("s");
    let a_idx = vm.interner.intern("i");
    let a_rem = vm.interner.intern("r");
    let a_vals = vm.interner.intern("v");
    let a_res = vm.interner.intern("res");
    let a_status = vm.interner.intern("status");
    let a_reason = vm.interner.intern("reason");
    let Some(shared) = vm.heap.get_own_prop(elem_st, a_shared).and_then(Value::as_obj_id) else {
        return Ok(Value::UNDEFINED);
    };
    let idx = vm.heap.get_own_prop(elem_st, a_idx).and_then(Value::as_int).unwrap_or(0) as usize;
    let entry = vm.heap.alloc_plain_obj();
    if is_rej {
        let s_rej = Value::from_str_id(vm.heap.alloc_str("rejected"));
        vm.heap.set_own_prop(entry, a_status, s_rej);
        vm.heap.set_own_prop(entry, a_reason, val);
    } else {
        let s_ful = Value::from_str_id(vm.heap.alloc_str("fulfilled"));
        vm.heap.set_own_prop(entry, a_status, s_ful);
        vm.heap.set_own_prop(entry, atoms::VALUE, val);
    }
    if let Some(vals_oid) = vm.heap.get_own_prop(shared, a_vals).and_then(Value::as_obj_id) {
        let aid = vm.heap.objects[vals_oid as usize].extra as usize;
        if idx >= vm.heap.arrays[aid].len() {
            vm.heap.arrays[aid].resize(idx + 1, Value::UNDEFINED);
            vm.heap.sync_array_header(aid);
        }
        vm.heap.arrays[aid][idx] = Value::from_obj_id(entry);
    }
    let rem = vm.heap.get_own_prop(shared, a_rem).and_then(Value::as_int).unwrap_or(1) - 1;
    vm.heap.set_own_prop(shared, a_rem, Value::from_int(rem));
    if rem == 0 {
        let vals_arr = vm.heap.get_own_prop(shared, a_vals).unwrap_or(Value::UNDEFINED);
        let resolve = vm.heap.get_own_prop(shared, a_res).unwrap_or(Value::UNDEFINED);
        vm.call_value(resolve, Value::UNDEFINED, &[vals_arr])?;
    }
    Ok(Value::UNDEFINED)
}

fn promise_all_settled(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if !this.is_obj() {
        return Err(throw_error_kind(vm, "TypeError", "Promise.allSettled called on non-object"));
    }
    let cap = new_promise_capability(vm, this)?;
    let resolve_fn = match promise_get_resolve(vm, this) {
        Ok(f) => f,
        Err(e) => {
            let _ = vm.call_value(cap.reject, Value::UNDEFINED, &[e]);
            return Ok(cap.promise);
        }
    };
    let iterable = args.first().copied().unwrap_or(Value::UNDEFINED);

    let vals_oid = vm.heap.alloc_array(Vec::new());
    let shared = vm.heap.alloc_plain_obj();
    let a_rem = vm.interner.intern("r");
    let a_vals = vm.interner.intern("v");
    let a_res = vm.interner.intern("res");
    let a_shared = vm.interner.intern("s");
    let a_idx = vm.interner.intern("i");
    vm.heap.set_own_prop(shared, a_rem, Value::from_int(1));
    vm.heap.set_own_prop(shared, a_vals, Value::from_obj_id(vals_oid));
    vm.heap.set_own_prop(shared, a_res, cap.resolve);

    let mut index = 0i32;
    let iter_res = promise_iterate_es(vm, iterable, |vm, item| {
        let next_p = vm.call_value(resolve_fn, this, &[item])?;
        let aid = vm.heap.objects[vals_oid as usize].extra as usize;
        vm.heap.arrays[aid].push(Value::UNDEFINED);
        vm.heap.sync_array_header(aid);

        let cur_rem = vm.heap.get_own_prop(shared, a_rem).and_then(Value::as_int).unwrap_or(0);
        vm.heap.set_own_prop(shared, a_rem, Value::from_int(cur_rem + 1));

        let elem_st = vm.heap.alloc_plain_obj();
        vm.heap.set_own_prop(elem_st, atoms::DONE, Value::FALSE);
        vm.heap.set_own_prop(elem_st, a_shared, Value::from_obj_id(shared));
        vm.heap.set_own_prop(elem_st, a_idx, Value::from_int(index));
        let on_ful = make_bound_native(
            vm,
            atoms::EMPTY,
            promise_all_settled_elem_cb,
            Value::from_obj_id(elem_st),
            &[Value::FALSE],
        );
        let on_rej = make_bound_native(
            vm,
            atoms::EMPTY,
            promise_all_settled_elem_cb,
            Value::from_obj_id(elem_st),
            &[Value::TRUE],
        );
        index += 1;
        let _ = invoke_then_val(vm, next_p, on_ful, on_rej)?;
        Ok(())
    });

    if let Err(e) = iter_res {
        let _ = vm.call_value(cap.reject, Value::UNDEFINED, &[e]);
        return Ok(cap.promise);
    }
    let rem = vm.heap.get_own_prop(shared, a_rem).and_then(Value::as_int).unwrap_or(1) - 1;
    vm.heap.set_own_prop(shared, a_rem, Value::from_int(rem));
    if rem == 0 {
        if let Err(e) = vm.call_value(cap.resolve, Value::UNDEFINED, &[Value::from_obj_id(vals_oid)]) {
            let _ = vm.call_value(cap.reject, Value::UNDEFINED, &[e]);
        }
    }
    Ok(cap.promise)
}

fn promise_any_elem_rejected(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(elem_st) = this.as_obj_id() else {
        return Ok(Value::UNDEFINED);
    };
    if vm.heap.get_own_prop(elem_st, atoms::DONE) == Some(Value::TRUE) {
        return Ok(Value::UNDEFINED);
    }
    vm.heap.set_own_prop(elem_st, atoms::DONE, Value::TRUE);
    let reason = args.first().copied().unwrap_or(Value::UNDEFINED);
    let a_shared = vm.interner.intern("s");
    let a_idx = vm.interner.intern("i");
    let a_rem = vm.interner.intern("r");
    let a_errs = vm.interner.intern("e");
    let a_rej = vm.interner.intern("rej");
    let Some(shared) = vm.heap.get_own_prop(elem_st, a_shared).and_then(Value::as_obj_id) else {
        return Ok(Value::UNDEFINED);
    };
    let idx = vm.heap.get_own_prop(elem_st, a_idx).and_then(Value::as_int).unwrap_or(0) as usize;
    if let Some(errs_oid) = vm.heap.get_own_prop(shared, a_errs).and_then(Value::as_obj_id) {
        let aid = vm.heap.objects[errs_oid as usize].extra as usize;
        if idx >= vm.heap.arrays[aid].len() {
            vm.heap.arrays[aid].resize(idx + 1, Value::UNDEFINED);
            vm.heap.sync_array_header(aid);
        }
        vm.heap.arrays[aid][idx] = reason;
    }
    let rem = vm.heap.get_own_prop(shared, a_rem).and_then(Value::as_int).unwrap_or(1) - 1;
    vm.heap.set_own_prop(shared, a_rem, Value::from_int(rem));
    if rem == 0 {
        let errs_vec = vm
            .heap
            .get_own_prop(shared, a_errs)
            .and_then(Value::as_obj_id)
            .map(|o| vm.heap.arrays[vm.heap.objects[o as usize].extra as usize].clone())
            .unwrap_or_default();
        let agg = alloc_aggregate_error_with_vec(vm, errs_vec, Some("All promises were rejected".into()));
        let reject = vm.heap.get_own_prop(shared, a_rej).unwrap_or(Value::UNDEFINED);
        vm.call_value(reject, Value::UNDEFINED, &[agg])?;
    }
    Ok(Value::UNDEFINED)
}

fn promise_any(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if !this.is_obj() {
        return Err(throw_error_kind(vm, "TypeError", "Promise.any called on non-object"));
    }
    let cap = new_promise_capability(vm, this)?;
    let resolve_fn = match promise_get_resolve(vm, this) {
        Ok(f) => f,
        Err(e) => {
            let _ = vm.call_value(cap.reject, Value::UNDEFINED, &[e]);
            return Ok(cap.promise);
        }
    };
    let iterable = args.first().copied().unwrap_or(Value::UNDEFINED);

    let errs_oid = vm.heap.alloc_array(Vec::new());
    let shared = vm.heap.alloc_plain_obj();
    let a_rem = vm.interner.intern("r");
    let a_errs = vm.interner.intern("e");
    let a_rej = vm.interner.intern("rej");
    let a_shared = vm.interner.intern("s");
    let a_idx = vm.interner.intern("i");
    vm.heap.set_own_prop(shared, a_rem, Value::from_int(1));
    vm.heap.set_own_prop(shared, a_errs, Value::from_obj_id(errs_oid));
    vm.heap.set_own_prop(shared, a_rej, cap.reject);

    let mut index = 0i32;
    let iter_res = promise_iterate_es(vm, iterable, |vm, item| {
        let next_p = vm.call_value(resolve_fn, this, &[item])?;
        let aid = vm.heap.objects[errs_oid as usize].extra as usize;
        vm.heap.arrays[aid].push(Value::UNDEFINED);
        vm.heap.sync_array_header(aid);

        let cur_rem = vm.heap.get_own_prop(shared, a_rem).and_then(Value::as_int).unwrap_or(0);
        vm.heap.set_own_prop(shared, a_rem, Value::from_int(cur_rem + 1));

        let elem_st = vm.heap.alloc_plain_obj();
        vm.heap.set_own_prop(elem_st, atoms::DONE, Value::FALSE);
        vm.heap.set_own_prop(elem_st, a_shared, Value::from_obj_id(shared));
        vm.heap.set_own_prop(elem_st, a_idx, Value::from_int(index));
        let on_rej = make_bound_native(
            vm,
            atoms::EMPTY,
            promise_any_elem_rejected,
            Value::from_obj_id(elem_st),
            &[],
        );
        index += 1;
        let _ = invoke_then_val(vm, next_p, cap.resolve, on_rej)?;
        Ok(())
    });

    if let Err(e) = iter_res {
        let _ = vm.call_value(cap.reject, Value::UNDEFINED, &[e]);
        return Ok(cap.promise);
    }
    let rem = vm.heap.get_own_prop(shared, a_rem).and_then(Value::as_int).unwrap_or(1) - 1;
    vm.heap.set_own_prop(shared, a_rem, Value::from_int(rem));
    if rem == 0 {
        let errs_vec = vm.heap.arrays[vm.heap.objects[errs_oid as usize].extra as usize].clone();
        let agg = alloc_aggregate_error_with_vec(vm, errs_vec, Some("All promises were rejected".into()));
        let _ = vm.call_value(cap.reject, Value::UNDEFINED, &[agg]);
    }
    Ok(cap.promise)
}

// ---------- Promise.allKeyed & Promise.allSettledKeyed (await-dictionary) ----------

fn promise_all_keyed_elem_cb(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(elem_st) = this.as_obj_id() else {
        return Ok(Value::UNDEFINED);
    };
    if vm.heap.get_own_prop(elem_st, atoms::DONE) == Some(Value::TRUE) {
        return Ok(Value::UNDEFINED);
    }
    vm.heap.set_own_prop(elem_st, atoms::DONE, Value::TRUE);
    let mode = args.first().copied().and_then(Value::as_int).unwrap_or(0); // 0=allKeyed, 1=settledFul, 2=settledRej
    let val = args.get(1).copied().unwrap_or(Value::UNDEFINED);

    let a_shared = vm.interner.intern("s");
    let a_key_idx = vm.interner.intern("k");
    let a_rem = vm.interner.intern("r");
    let a_keys = vm.interner.intern("ks");
    let a_vals = vm.interner.intern("vs");
    let a_res = vm.interner.intern("res");
    let a_status = vm.interner.intern("status");
    let a_reason = vm.interner.intern("reason");
    let Some(shared) = vm.heap.get_own_prop(elem_st, a_shared).and_then(Value::as_obj_id) else {
        return Ok(Value::UNDEFINED);
    };
    let idx = vm.heap.get_own_prop(elem_st, a_key_idx).and_then(Value::as_int).unwrap_or(0) as usize;
    let stored = if mode == 0 {
        val
    } else {
        let entry = vm.heap.alloc_plain_obj();
        if mode == 2 {
            let s_rej = Value::from_str_id(vm.heap.alloc_str("rejected"));
            vm.heap.set_own_prop(entry, a_status, s_rej);
            vm.heap.set_own_prop(entry, a_reason, val);
        } else {
            let s_ful = Value::from_str_id(vm.heap.alloc_str("fulfilled"));
            vm.heap.set_own_prop(entry, a_status, s_ful);
            vm.heap.set_own_prop(entry, atoms::VALUE, val);
        }
        Value::from_obj_id(entry)
    };
    if let Some(vals_oid) = vm.heap.get_own_prop(shared, a_vals).and_then(Value::as_obj_id) {
        let aid = vm.heap.objects[vals_oid as usize].extra as usize;
        if idx >= vm.heap.arrays[aid].len() {
            vm.heap.arrays[aid].resize(idx + 1, Value::UNDEFINED);
            vm.heap.sync_array_header(aid);
        }
        vm.heap.arrays[aid][idx] = stored;
    }
    let rem = vm.heap.get_own_prop(shared, a_rem).and_then(Value::as_int).unwrap_or(1) - 1;
    vm.heap.set_own_prop(shared, a_rem, Value::from_int(rem));
    if rem == 0 {
        let null_shape = vm.heap.shapes.root_for_proto(INVALID_OBJ);
        let out_oid = vm.heap.alloc_obj(null_shape, ObjKind::Plain, NO_EXTRA);
        let keys_vec = vm
            .heap
            .get_own_prop(shared, a_keys)
            .and_then(Value::as_obj_id)
            .map(|o| vm.heap.arrays[vm.heap.objects[o as usize].extra as usize].clone())
            .unwrap_or_default();
        let vals_vec = vm
            .heap
            .get_own_prop(shared, a_vals)
            .and_then(Value::as_obj_id)
            .map(|o| vm.heap.arrays[vm.heap.objects[o as usize].extra as usize].clone())
            .unwrap_or_default();
        for (kv, vv) in keys_vec.into_iter().zip(vals_vec.into_iter()) {
            let atom = val_to_prop_key_atom(vm, kv)?;
            vm.heap.set_own_prop(out_oid, atom, vv);
            set_prop_attrs(vm, out_oid, atom, true, true, true);
        }
        let resolve = vm.heap.get_own_prop(shared, a_res).unwrap_or(Value::UNDEFINED);
        vm.call_value(resolve, Value::UNDEFINED, &[Value::from_obj_id(out_oid)])?;
    }
    Ok(Value::UNDEFINED)
}

fn promise_keyed_impl(vm: &mut Vm, this: Value, args: &[Value], settled: bool) -> Result<Value, Value> {
    if !this.is_obj() {
        return Err(throw_error_kind(vm, "TypeError", "Promise keyed combinator called on non-object"));
    }
    let cap = new_promise_capability(vm, this)?;
    let resolve_fn = match promise_get_resolve(vm, this) {
        Ok(f) => f,
        Err(e) => {
            let _ = vm.call_value(cap.reject, Value::UNDEFINED, &[e]);
            return Ok(cap.promise);
        }
    };
    let promises_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let Some(poid) = promises_arg.as_obj_id() else {
        let err = throw_error_kind(vm, "TypeError", "Promise keyed argument must be an object");
        let _ = vm.call_value(cap.reject, Value::UNDEFINED, &[err]);
        return Ok(cap.promise);
    };

    let own_keys = own_property_keys_ordered(vm, poid, true);
    let mut entries: Vec<(Value, Value)> = Vec::new();
    for atom in own_keys {
        if !is_own_prop_present_and_enumerable(vm, poid, atom) {
            continue;
        }
        let val = match get_prop_atom_checked(vm, poid, atom) {
            Ok(v) => v,
            Err(e) => {
                let _ = vm.call_value(cap.reject, Value::UNDEFINED, &[e]);
                return Ok(cap.promise);
            }
        };
        let key_s = vm.interner.resolve(atom).to_owned();
        let key_val = if let Some(sym_id) = parse_sym_key(&key_s) {
            Value::from_sym_id(sym_id)
        } else {
            Value::from_str_id(vm.heap.alloc_str(&key_s))
        };
        entries.push((key_val, val));
    }

    let key_vals: Vec<Value> = entries.iter().map(|&(k, _)| k).collect();
    let keys_oid = vm.heap.alloc_array(key_vals);
    let vals_oid = vm.heap.alloc_array(vec![Value::UNDEFINED; entries.len()]);

    let shared = vm.heap.alloc_plain_obj();
    let a_rem = vm.interner.intern("r");
    let a_keys = vm.interner.intern("ks");
    let a_vals = vm.interner.intern("vs");
    let a_res = vm.interner.intern("res");
    let a_shared = vm.interner.intern("s");
    let a_key_idx = vm.interner.intern("k");
    vm.heap.set_own_prop(shared, a_rem, Value::from_int(1));
    vm.heap.set_own_prop(shared, a_keys, Value::from_obj_id(keys_oid));
    vm.heap.set_own_prop(shared, a_vals, Value::from_obj_id(vals_oid));
    vm.heap.set_own_prop(shared, a_res, cap.resolve);

    for (idx, (_, item)) in entries.into_iter().enumerate() {
        let next_p = match vm.call_value(resolve_fn, this, &[item]) {
            Ok(p) => p,
            Err(e) => {
                let _ = vm.call_value(cap.reject, Value::UNDEFINED, &[e]);
                return Ok(cap.promise);
            }
        };
        let cur_rem = vm.heap.get_own_prop(shared, a_rem).and_then(Value::as_int).unwrap_or(0);
        vm.heap.set_own_prop(shared, a_rem, Value::from_int(cur_rem + 1));

        let elem_st = vm.heap.alloc_plain_obj();
        vm.heap.set_own_prop(elem_st, atoms::DONE, Value::FALSE);
        vm.heap.set_own_prop(elem_st, a_shared, Value::from_obj_id(shared));
        vm.heap.set_own_prop(elem_st, a_key_idx, Value::from_int(idx as i32));

        let res = if settled {
            let on_ful = make_bound_native(
                vm,
                atoms::EMPTY,
                promise_all_keyed_elem_cb,
                Value::from_obj_id(elem_st),
                &[Value::from_int(1)],
            );
            let on_rej = make_bound_native(
                vm,
                atoms::EMPTY,
                promise_all_keyed_elem_cb,
                Value::from_obj_id(elem_st),
                &[Value::from_int(2)],
            );
            invoke_then_val(vm, next_p, on_ful, on_rej)
        } else {
            let on_ful = make_bound_native(
                vm,
                atoms::EMPTY,
                promise_all_keyed_elem_cb,
                Value::from_obj_id(elem_st),
                &[Value::from_int(0)],
            );
            invoke_then_val(vm, next_p, on_ful, cap.reject)
        };
        if let Err(e) = res {
            let _ = vm.call_value(cap.reject, Value::UNDEFINED, &[e]);
            return Ok(cap.promise);
        }
    }

    let rem = vm.heap.get_own_prop(shared, a_rem).and_then(Value::as_int).unwrap_or(1) - 1;
    vm.heap.set_own_prop(shared, a_rem, Value::from_int(rem));
    if rem == 0 {
        let null_shape = vm.heap.shapes.root_for_proto(INVALID_OBJ);
        let out_oid = vm.heap.alloc_obj(null_shape, ObjKind::Plain, NO_EXTRA);
        let keys_vec = vm.heap.arrays[vm.heap.objects[keys_oid as usize].extra as usize].clone();
        let vals_vec = vm.heap.arrays[vm.heap.objects[vals_oid as usize].extra as usize].clone();
        for (kv, vv) in keys_vec.into_iter().zip(vals_vec.into_iter()) {
            let atom = val_to_prop_key_atom(vm, kv)?;
            vm.heap.set_own_prop(out_oid, atom, vv);
            set_prop_attrs(vm, out_oid, atom, true, true, true);
        }
        if let Err(e) = vm.call_value(cap.resolve, Value::UNDEFINED, &[Value::from_obj_id(out_oid)]) {
            let _ = vm.call_value(cap.reject, Value::UNDEFINED, &[e]);
        }
    }
    Ok(cap.promise)
}

fn promise_all_keyed(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    promise_keyed_impl(vm, this, args, false)
}

fn promise_all_settled_keyed(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    promise_keyed_impl(vm, this, args, true)
}

/// Reaction wrapper invoked as a microtask for `Promise.prototype.then` so both thenable returns
/// AND custom `PromiseCapability` targets resolve/reject accurately!
fn promise_then_reaction_cb(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(st) = this.as_obj_id() else {
        return Ok(Value::UNDEFINED);
    };
    let arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let a_cb = vm.interner.intern("cb");
    let a_is_rej = vm.interner.intern("rj");
    let a_res = vm.interner.intern("rs");
    let a_rej = vm.interner.intern("re");
    let cb = vm.heap.get_own_prop(st, a_cb).unwrap_or(Value::UNDEFINED);
    let is_rej = vm.heap.get_own_prop(st, a_is_rej) == Some(Value::TRUE);
    let cap_res = vm.heap.get_own_prop(st, a_res).unwrap_or(Value::UNDEFINED);
    let cap_rej = vm.heap.get_own_prop(st, a_rej).unwrap_or(Value::UNDEFINED);

    if is_callable(vm, cb) {
        match vm.call_value(cb, Value::UNDEFINED, &[arg]) {
            Ok(ret) => {
                let _ = vm.call_value(cap_res, Value::UNDEFINED, &[ret]);
            }
            Err(err) => {
                let _ = vm.call_value(cap_rej, Value::UNDEFINED, &[err]);
            }
        }
    } else if is_rej {
        let _ = vm.call_value(cap_rej, Value::UNDEFINED, &[arg]);
    } else {
        let _ = vm.call_value(cap_res, Value::UNDEFINED, &[arg]);
    }
    Ok(Value::UNDEFINED)
}

fn make_then_reaction_wrapper(
    vm: &mut Vm,
    cb: Value,
    is_rej: bool,
    cap: PromiseCapability,
) -> Value {
    let st = vm.heap.alloc_plain_obj();
    let a_cb = vm.interner.intern("cb");
    let a_is_rej = vm.interner.intern("rj");
    let a_res = vm.interner.intern("rs");
    let a_rej = vm.interner.intern("re");
    vm.heap.set_own_prop(st, a_cb, cb);
    vm.heap.set_own_prop(st, a_is_rej, Value::from_bool(is_rej));
    vm.heap.set_own_prop(st, a_res, cap.resolve);
    vm.heap.set_own_prop(st, a_rej, cap.reject);
    make_bound_native(
        vm,
        atoms::EMPTY,
        promise_then_reaction_cb,
        Value::from_obj_id(st),
        &[],
    )
}

fn promise_then_fast_cb(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    // `bound_args = [cb, is_rej]`, microtask argument is `args[2]`
    let Some(target_oid) = this.as_obj_id() else {
        return Ok(Value::UNDEFINED);
    };
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    let is_rej = args.get(1).copied() == Some(Value::TRUE);
    let arg = args.get(2).copied().unwrap_or(Value::UNDEFINED);
    if !cb.is_undefined() {
        match vm.call_value(cb, Value::UNDEFINED, &[arg]) {
            Ok(ret) => resolve_promise_inner(vm, target_oid, ret),
            Err(err) => {
                let pid = vm.heap.objects[target_oid as usize].extra;
                vm.settle_promise(pid, PromiseState::Rejected, err);
            }
        }
    } else if is_rej {
        let pid = vm.heap.objects[target_oid as usize].extra;
        vm.settle_promise(pid, PromiseState::Rejected, arg);
    } else {
        resolve_promise_inner(vm, target_oid, arg);
    }
    Ok(Value::UNDEFINED)
}

fn promise_then(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(oid) = this.as_obj_id() else {
        return Err(throw_error_kind(vm, "TypeError", "Promise.prototype.then called on non-Promise"));
    };
    let obj = vm.heap.objects[oid as usize];
    if obj.kind != ObjKind::Promise {
        return Err(throw_error_kind(vm, "TypeError", "Promise.prototype.then called on non-Promise"));
    }
    let pid = obj.extra as usize;
    let on_ful_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let on_rej_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let on_ful_cb = if is_callable(vm, on_ful_arg) { on_ful_arg } else { Value::UNDEFINED };
    let on_rej_cb = if is_callable(vm, on_rej_arg) { on_rej_arg } else { Value::UNDEFINED };

    // Fast path: standard unmodified Promise without subclass species override.
    let default_ctor = vm.get_global(atoms::PROMISE).unwrap_or(Value::UNDEFINED);
    let ctor = if obj.shape == vm.heap.promise_root_shape
        && (obj.flags & FLAG_HAS_OWN_META) == 0
        && is_default_promise_env(vm, default_ctor)
    {
        default_ctor
    } else {
        promise_species_ctor(vm, oid)?
    };
    if ctor == default_ctor && !default_ctor.is_undefined() {
        let (target_oid, _) = vm.alloc_pending_promise();
        let dummy = get_dummy_settled_pid(vm);
        let fn_oid = get_cached_internal_native_fn(vm, STORE_PROM_THEN_FN, promise_then_fast_cb);
        let target_val = Value::from_obj_id(target_oid);
        let state = vm.heap.promises[pid].state;
        let result = vm.heap.promises[pid].result;
        match state {
            PromiseState::Pending => {
                let ful_wrap = Value::from_obj_id(vm.heap.alloc_bound_fn(BoundFnData {
                    target: fn_oid,
                    bound_this: target_val,
                    bound_args: vec![on_ful_cb, Value::FALSE],
                }));
                let rej_wrap = Value::from_obj_id(vm.heap.alloc_bound_fn(BoundFnData {
                    target: fn_oid,
                    bound_this: target_val,
                    bound_args: vec![on_rej_cb, Value::TRUE],
                }));
                vm.heap.promises[pid].reactions.push(PromiseReaction {
                    on_fulfilled: Some(ful_wrap),
                    on_rejected: Some(rej_wrap),
                    target_promise: dummy,
                });
            }
            PromiseState::Fulfilled => {
                let ful_wrap = Value::from_obj_id(vm.heap.alloc_bound_fn(BoundFnData {
                    target: fn_oid,
                    bound_this: target_val,
                    bound_args: vec![on_ful_cb, Value::FALSE],
                }));
                vm.enqueue_microtask(ful_wrap, result, dummy);
            }
            PromiseState::Rejected => {
                let rej_wrap = Value::from_obj_id(vm.heap.alloc_bound_fn(BoundFnData {
                    target: fn_oid,
                    bound_this: target_val,
                    bound_args: vec![on_rej_cb, Value::TRUE],
                }));
                vm.enqueue_microtask(rej_wrap, result, dummy);
            }
        }
        return Ok(target_val);
    }

    let cap = new_promise_capability(vm, ctor)?;
    let dummy = get_dummy_settled_pid(vm);

    let state = vm.heap.promises[pid].state;
    let result = vm.heap.promises[pid].result;
    match state {
        PromiseState::Pending => {
            let ful_wrap = make_then_reaction_wrapper(vm, on_ful_cb, false, cap);
            let rej_wrap = make_then_reaction_wrapper(vm, on_rej_cb, true, cap);
            vm.heap.promises[pid].reactions.push(PromiseReaction {
                on_fulfilled: Some(ful_wrap),
                on_rejected: Some(rej_wrap),
                target_promise: dummy,
            });
        }
        PromiseState::Fulfilled => {
            let ful_wrap = make_then_reaction_wrapper(vm, on_ful_cb, false, cap);
            vm.enqueue_microtask(ful_wrap, result, dummy);
        }
        PromiseState::Rejected => {
            let rej_wrap = make_then_reaction_wrapper(vm, on_rej_cb, true, cap);
            vm.enqueue_microtask(rej_wrap, result, dummy);
        }
    }
    Ok(cap.promise)
}

fn promise_catch(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let on_rejected = args.first().copied().unwrap_or(Value::UNDEFINED);
    invoke_then_val(vm, this, Value::UNDEFINED, on_rejected)
}

fn promise_finally_value_thunk(_vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(this)
}

fn promise_finally_thrower(_vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    Err(this)
}

fn promise_finally_handler(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(st) = this.as_obj_id() else {
        return Ok(Value::UNDEFINED);
    };
    let a_cb = vm.interner.intern("cb");
    let a_ctor = vm.interner.intern("c");
    let a_is_rej = vm.interner.intern("rj");
    let cb = vm.heap.get_own_prop(st, a_cb).unwrap_or(Value::UNDEFINED);
    let ctor = vm.heap.get_own_prop(st, a_ctor).unwrap_or(Value::UNDEFINED);
    let is_rej = vm.heap.get_own_prop(st, a_is_rej) == Some(Value::TRUE);
    let val_or_reason = args.first().copied().unwrap_or(Value::UNDEFINED);

    let res = vm.call_value(cb, Value::UNDEFINED, &[])?;
    let p = promise_resolve_es(vm, ctor, res)?;
    let thunk = if is_rej {
        let t = make_bound_native(vm, atoms::EMPTY, promise_finally_thrower, val_or_reason, &[]);
        def_fn_meta(vm, t.as_obj_id().unwrap(), "", 0);
        t
    } else {
        let t = make_bound_native(vm, atoms::EMPTY, promise_finally_value_thunk, val_or_reason, &[]);
        def_fn_meta(vm, t.as_obj_id().unwrap(), "", 0);
        t
    };
    // ECMA-262 §27.2.5.3.1 / §27.2.5.3.2: Invoke(promise, "then", « valueThunk / thrower ») with 1 arg!
    let then_fn = get_val_prop_atom(vm, p, atoms::THEN)?;
    if !is_callable(vm, then_fn) {
        return Err(throw_error_kind(vm, "TypeError", "then is not a function"));
    }
    vm.call_value(then_fn, p, &[thunk])
}

fn promise_finally(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(oid) = this.as_obj_id() else {
        return Err(throw_error_kind(vm, "TypeError", "Promise.prototype.finally called on non-object"));
    };
    let ctor = promise_species_ctor(vm, oid)?;
    let on_finally = args.first().copied().unwrap_or(Value::UNDEFINED);
    let (then_finally, catch_finally) = if !is_callable(vm, on_finally) {
        (on_finally, on_finally)
    } else {
        let a_cb = vm.interner.intern("cb");
        let a_ctor = vm.interner.intern("c");
        let a_is_rej = vm.interner.intern("rj");
        let st_t = vm.heap.alloc_plain_obj();
        vm.heap.set_own_prop(st_t, a_cb, on_finally);
        vm.heap.set_own_prop(st_t, a_ctor, ctor);
        vm.heap.set_own_prop(st_t, a_is_rej, Value::FALSE);
        let tf = make_bound_native(vm, atoms::EMPTY, promise_finally_handler, Value::from_obj_id(st_t), &[]);

        let st_c = vm.heap.alloc_plain_obj();
        vm.heap.set_own_prop(st_c, a_cb, on_finally);
        vm.heap.set_own_prop(st_c, a_ctor, ctor);
        vm.heap.set_own_prop(st_c, a_is_rej, Value::TRUE);
        let cf = make_bound_native(vm, atoms::EMPTY, promise_finally_handler, Value::from_obj_id(st_c), &[]);
        (tf, cf)
    };
    invoke_then_val(vm, this, then_finally, catch_finally)
}

// ---------- Errors, RegExp, Symbol ----------

fn make_error(vm: &mut Vm, name: &str, args: &[Value]) -> Result<Value, Value> {
    let msg = match args.first().copied() {
        Some(v) if !v.is_undefined() => Some(to_string_checked(vm, v)?),
        _ => None,
    };
    let oid = alloc_error_typed(vm, name, msg);
    // ECMA-262 §20.5.8.1 InstallErrorCause(O, options)
    if let Some(opts) = args.get(1).copied() {
        if let Some(opt_oid) = opts.as_obj_id() {
            let a_cause = vm.interner.intern("cause");
            let mut has_cause = false;
            let mut cur = opt_oid;
            let mut depth = 0;
            while cur != INVALID_OBJ && depth < 64 {
                if vm.heap.get_own_prop(cur, a_cause).is_some()
                    || vm.heap.accessors.contains_key(&(cur, a_cause))
                {
                    has_cause = true;
                    break;
                }
                cur = vm.heap.get_proto(cur);
                depth += 1;
            }
            if has_cause {
                let cause_val = get_prop_atom_checked(vm, opt_oid, a_cause)?;
                vm.heap.set_own_prop(oid, a_cause, cause_val);
                set_prop_attrs(vm, oid, a_cause, true, false, true);
            }
        }
    }
    Ok(Value::from_obj_id(oid))
}

fn error_is_error(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let ok = args
        .first()
        .and_then(|v| v.as_obj_id())
        .is_some_and(|oid| vm.heap.objects[oid as usize].kind == ObjKind::Error);
    Ok(Value::from_bool(ok))
}

fn error_stack_getter(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(oid) = this.as_obj_id() else {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Error.prototype.stack getter requires that 'this' be an Object",
        ));
    };
    let obj = vm.heap.objects[oid as usize];
    if obj.kind != ObjKind::Error {
        return Ok(Value::UNDEFINED);
    }
    let (name, message, frames, truncated, omitted) = {
        let ed = &vm.heap.errors[obj.extra as usize];
        (
            ed.name.clone(),
            ed.message.clone(),
            ed.frames.clone(),
            ed.frames_truncated,
            ed.omitted_frames,
        )
    };
    let stack = vm.format_v8_stack(&name, &message, &frames, truncated, omitted);
    Ok(Value::from_str_id(vm.heap.alloc_string(stack)))
}

fn error_stack_setter(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(oid) = this.as_obj_id() else {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Error.prototype.stack setter requires that 'this' be an Object",
        ));
    };
    let val = args.first().copied().unwrap_or(Value::UNDEFINED);
    if !val.is_str() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Error.prototype.stack value must be a string",
        ));
    }
    // ECMA-262 SetterThatIgnoresPrototypeProperties(this, %Error.prototype%, "stack", val)
    if oid == vm.heap.error_proto {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Cannot set stack on Error.prototype",
        ));
    }
    let a_stack = vm.interner.intern("stack");
    if let Some(acc) = vm.heap.accessors.get(&(oid, a_stack)).cloned() {
        if let Some(setter) = acc.setter {
            vm.call_value(setter, this, &[val])?;
            return Ok(Value::UNDEFINED);
        }
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Cannot set property stack which has only a getter",
        ));
    }
    let has_own_data = vm.heap.get_own_prop(oid, a_stack).is_some();
    if !has_own_data {
        let flags = vm.heap.objects[oid as usize].flags;
        if (flags & (FLAG_NON_EXTENSIBLE | FLAG_SEALED | FLAG_FROZEN)) != 0 {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                "Cannot add property stack, object is not extensible",
            ));
        }
        vm.heap.set_own_prop(oid, a_stack, val);
        set_prop_attrs(vm, oid, a_stack, true, true, true);
        vm.note_proto_mutation(oid);
    } else {
        let flags = vm.heap.objects[oid as usize].flags;
        if (flags & FLAG_FROZEN) != 0
            || get_prop_attrs(vm, oid, a_stack).is_some_and(|(w, _, _)| !w)
        {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                "Cannot assign to read only property 'stack'",
            ));
        }
        vm.heap.set_own_prop(oid, a_stack, val);
        vm.note_proto_mutation(oid);
    }
    Ok(Value::UNDEFINED)
}

fn error_to_string(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(oid) = this.as_obj_id() else {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Error.prototype.toString requires that 'this' be an Object",
        ));
    };
    let name_v = get_prop_atom_checked(vm, oid, atoms::NAME)?;
    let name = if name_v.is_undefined() {
        "Error".to_owned()
    } else {
        to_string_checked(vm, name_v)?
    };
    let msg_v = get_prop_atom_checked(vm, oid, atoms::MESSAGE)?;
    let msg = if msg_v.is_undefined() {
        String::new()
    } else {
        to_string_checked(vm, msg_v)?
    };
    let out = if name.is_empty() {
        msg
    } else if msg.is_empty() {
        name
    } else {
        format!("{name}: {msg}")
    };
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn error_ctor(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    make_error(vm, "Error", args)
}
fn type_error_ctor(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    make_error(vm, "TypeError", args)
}
fn range_error_ctor(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    make_error(vm, "RangeError", args)
}
fn reference_error_ctor(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    make_error(vm, "ReferenceError", args)
}
fn syntax_error_ctor(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    make_error(vm, "SyntaxError", args)
}
fn uri_error_ctor(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    make_error(vm, "URIError", args)
}
fn eval_error_ctor(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    make_error(vm, "EvalError", args)
}
fn aggregate_error_ctor(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let errors_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let msg = match args.get(1).copied() {
        Some(v) if !v.is_undefined() => Some(to_string_checked(vm, v)?),
        _ => None,
    };
    let errs_list = collect_iterable_es(vm, errors_arg)?;
    let err_val = alloc_aggregate_error_with_vec(vm, errs_list, msg);
    if let Some(opts) = args.get(2).copied() {
        if let Some(opt_oid) = opts.as_obj_id() {
            let oid = err_val.as_obj_id().unwrap();
            let a_cause = vm.interner.intern("cause");
            if desc_has_prop(vm, opt_oid, a_cause) {
                let cause_val = get_prop_atom_checked(vm, opt_oid, a_cause)?;
                vm.heap.set_own_prop(oid, a_cause, cause_val);
                set_prop_attrs(vm, oid, a_cause, true, false, true);
            }
        }
    }
    Ok(err_val)
}

// ---------- Backtracking NFA RegExp Engine (Zero External Dependencies) ----------

mod regexp_engine {
    const MAX_BACKTRACK_STEPS: usize = 20_000_000;
    const MAX_BACKTRACK_POPS: usize = 500_000;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum UnicodeProp {
        // Binary properties
        Ascii,
        AsciiHexDigit,
        Alphabetic,
        Any,
        Assigned,
        BidiControl,
        BidiMirrored,
        CaseIgnorable,
        Cased,
        ChangesWhenCasefolded,
        ChangesWhenCasemapped,
        ChangesWhenLowercased,
        ChangesWhenNfkcCasefolded,
        ChangesWhenTitlecased,
        ChangesWhenUppercased,
        Dash,
        DefaultIgnorable,
        Deprecated,
        Diacritic,
        Emoji,
        EmojiComponent,
        EmojiModifier,
        EmojiModifierBase,
        EmojiPresentation,
        ExtendedPictographic,
        Extender,
        GraphemeBase,
        GraphemeExtend,
        HexDigit,
        IdsBinaryOperator,
        IdsTrinaryOperator,
        IdContinue,
        IdStart,
        Ideographic,
        JoinControl,
        LogicalOrderException,
        Lowercase,
        Math,
        NoncharacterCodePoint,
        PatternSyntax,
        PatternWhiteSpace,
        QuotationMark,
        Radical,
        RegionalIndicator,
        SentenceTerminal,
        SoftDotted,
        TerminalPunctuation,
        UnifiedIdeograph,
        Uppercase,
        VariationSelector,
        WhiteSpace,
        XidContinue,
        XidStart,
        // General_Category values
        GcLetter,
        GcCasedLetter,
        GcUppercaseLetter,
        GcLowercaseLetter,
        GcTitlecaseLetter,
        GcModifierLetter,
        GcOtherLetter,
        GcMark,
        GcNonspacingMark,
        GcSpacingMark,
        GcEnclosingMark,
        GcNumber,
        GcDecimalNumber,
        GcLetterNumber,
        GcOtherNumber,
        GcPunctuation,
        GcConnectorPunctuation,
        GcDashPunctuation,
        GcOpenPunctuation,
        GcClosePunctuation,
        GcInitialPunctuation,
        GcFinalPunctuation,
        GcOtherPunctuation,
        GcSymbol,
        GcMathSymbol,
        GcCurrencySymbol,
        GcModifierSymbol,
        GcOtherSymbol,
        GcSeparator,
        GcSpaceSeparator,
        GcLineSeparator,
        GcParagraphSeparator,
        GcOther,
        GcControl,
        GcFormat,
        GcSurrogate,
        GcPrivateUse,
        GcUnassigned,
        // Core Scripts
        ScriptCommon,
        ScriptLatin,
        ScriptGreek,
        ScriptCyrillic,
        ScriptArabic,
        ScriptHebrew,
        ScriptHan,
        ScriptHiragana,
        ScriptKatakana,
        ScriptHangul,
        ScriptDevanagari,
        ScriptThai,
        ScriptArmenian,
        ScriptGeorgian,
        ScriptInherited,
        ScriptUnknown,
    }

    fn parse_gc_value(val: &str) -> Option<UnicodeProp> {
        match val {
            "L" | "Letter" => Some(UnicodeProp::GcLetter),
            "LC" | "Cased_Letter" => Some(UnicodeProp::GcCasedLetter),
            "Lu" | "Uppercase_Letter" => Some(UnicodeProp::GcUppercaseLetter),
            "Ll" | "Lowercase_Letter" => Some(UnicodeProp::GcLowercaseLetter),
            "Lt" | "Titlecase_Letter" => Some(UnicodeProp::GcTitlecaseLetter),
            "Lm" | "Modifier_Letter" => Some(UnicodeProp::GcModifierLetter),
            "Lo" | "Other_Letter" => Some(UnicodeProp::GcOtherLetter),
            "M" | "Mark" | "Combining_Mark" => Some(UnicodeProp::GcMark),
            "Mn" | "Nonspacing_Mark" => Some(UnicodeProp::GcNonspacingMark),
            "Mc" | "Spacing_Mark" => Some(UnicodeProp::GcSpacingMark),
            "Me" | "Enclosing_Mark" => Some(UnicodeProp::GcEnclosingMark),
            "N" | "Number" => Some(UnicodeProp::GcNumber),
            "Nd" | "Decimal_Number" | "digit" => Some(UnicodeProp::GcDecimalNumber),
            "Nl" | "Letter_Number" => Some(UnicodeProp::GcLetterNumber),
            "No" | "Other_Number" => Some(UnicodeProp::GcOtherNumber),
            "P" | "Punctuation" | "punct" => Some(UnicodeProp::GcPunctuation),
            "Pc" | "Connector_Punctuation" => Some(UnicodeProp::GcConnectorPunctuation),
            "Pd" | "Dash_Punctuation" => Some(UnicodeProp::GcDashPunctuation),
            "Ps" | "Open_Punctuation" => Some(UnicodeProp::GcOpenPunctuation),
            "Pe" | "Close_Punctuation" => Some(UnicodeProp::GcClosePunctuation),
            "Pi" | "Initial_Punctuation" => Some(UnicodeProp::GcInitialPunctuation),
            "Pf" | "Final_Punctuation" => Some(UnicodeProp::GcFinalPunctuation),
            "Po" | "Other_Punctuation" => Some(UnicodeProp::GcOtherPunctuation),
            "S" | "Symbol" => Some(UnicodeProp::GcSymbol),
            "Sm" | "Math_Symbol" => Some(UnicodeProp::GcMathSymbol),
            "Sc" | "Currency_Symbol" => Some(UnicodeProp::GcCurrencySymbol),
            "Sk" | "Modifier_Symbol" => Some(UnicodeProp::GcModifierSymbol),
            "So" | "Other_Symbol" => Some(UnicodeProp::GcOtherSymbol),
            "Z" | "Separator" => Some(UnicodeProp::GcSeparator),
            "Zs" | "Space_Separator" => Some(UnicodeProp::GcSpaceSeparator),
            "Zl" | "Line_Separator" => Some(UnicodeProp::GcLineSeparator),
            "Zp" | "Paragraph_Separator" => Some(UnicodeProp::GcParagraphSeparator),
            "C" | "Other" => Some(UnicodeProp::GcOther),
            "Cc" | "Control" | "cntrl" => Some(UnicodeProp::GcControl),
            "Cf" | "Format" => Some(UnicodeProp::GcFormat),
            "Cs" | "Surrogate" => Some(UnicodeProp::GcSurrogate),
            "Co" | "Private_Use" => Some(UnicodeProp::GcPrivateUse),
            "Cn" | "Unassigned" => Some(UnicodeProp::GcUnassigned),
            _ => None,
        }
    }

    fn parse_binary_prop(name: &str) -> Option<UnicodeProp> {
        match name {
            "ASCII" => Some(UnicodeProp::Ascii),
            "ASCII_Hex_Digit" | "AHex" => Some(UnicodeProp::AsciiHexDigit),
            "Alphabetic" | "Alpha" => Some(UnicodeProp::Alphabetic),
            "Any" => Some(UnicodeProp::Any),
            "Assigned" => Some(UnicodeProp::Assigned),
            "Bidi_Control" | "Bidi_C" => Some(UnicodeProp::BidiControl),
            "Bidi_Mirrored" | "Bidi_M" => Some(UnicodeProp::BidiMirrored),
            "Case_Ignorable" | "CI" => Some(UnicodeProp::CaseIgnorable),
            "Cased" => Some(UnicodeProp::Cased),
            "Changes_When_Casefolded" | "CWCF" => Some(UnicodeProp::ChangesWhenCasefolded),
            "Changes_When_Casemapped" | "CWCM" => Some(UnicodeProp::ChangesWhenCasemapped),
            "Changes_When_Lowercased" | "CWL" => Some(UnicodeProp::ChangesWhenLowercased),
            "Changes_When_NFKC_Casefolded" | "CWKCF" => Some(UnicodeProp::ChangesWhenNfkcCasefolded),
            "Changes_When_Titlecased" | "CWT" => Some(UnicodeProp::ChangesWhenTitlecased),
            "Changes_When_Uppercased" | "CWU" => Some(UnicodeProp::ChangesWhenUppercased),
            "Dash" => Some(UnicodeProp::Dash),
            "Default_Ignorable_Code_Point" | "DI" => Some(UnicodeProp::DefaultIgnorable),
            "Deprecated" | "Dep" => Some(UnicodeProp::Deprecated),
            "Diacritic" | "Dia" => Some(UnicodeProp::Diacritic),
            "Emoji" => Some(UnicodeProp::Emoji),
            "Emoji_Component" | "EComp" => Some(UnicodeProp::EmojiComponent),
            "Emoji_Modifier" | "EMod" => Some(UnicodeProp::EmojiModifier),
            "Emoji_Modifier_Base" | "EBase" => Some(UnicodeProp::EmojiModifierBase),
            "Emoji_Presentation" | "EPres" => Some(UnicodeProp::EmojiPresentation),
            "Extended_Pictographic" | "ExtPict" => Some(UnicodeProp::ExtendedPictographic),
            "Extender" | "Ext" => Some(UnicodeProp::Extender),
            "Grapheme_Base" | "Gr_Base" => Some(UnicodeProp::GraphemeBase),
            "Grapheme_Extend" | "Gr_Ext" => Some(UnicodeProp::GraphemeExtend),
            "Hex_Digit" | "Hex" => Some(UnicodeProp::HexDigit),
            "IDS_Binary_Operator" | "IDSB" => Some(UnicodeProp::IdsBinaryOperator),
            "IDS_Trinary_Operator" | "IDST" => Some(UnicodeProp::IdsTrinaryOperator),
            "ID_Continue" | "IDC" => Some(UnicodeProp::IdContinue),
            "ID_Start" | "IDS" => Some(UnicodeProp::IdStart),
            "Ideographic" | "Ideo" => Some(UnicodeProp::Ideographic),
            "Join_Control" | "Join_C" => Some(UnicodeProp::JoinControl),
            "Logical_Order_Exception" | "LOE" => Some(UnicodeProp::LogicalOrderException),
            "Lowercase" | "Lower" => Some(UnicodeProp::Lowercase),
            "Math" => Some(UnicodeProp::Math),
            "Noncharacter_Code_Point" | "NChar" => Some(UnicodeProp::NoncharacterCodePoint),
            "Pattern_Syntax" | "Pat_Syn" => Some(UnicodeProp::PatternSyntax),
            "Pattern_White_Space" | "Pat_WS" => Some(UnicodeProp::PatternWhiteSpace),
            "Quotation_Mark" | "QMark" => Some(UnicodeProp::QuotationMark),
            "Radical" => Some(UnicodeProp::Radical),
            "Regional_Indicator" | "RI" => Some(UnicodeProp::RegionalIndicator),
            "Sentence_Terminal" | "STerm" => Some(UnicodeProp::SentenceTerminal),
            "Soft_Dotted" | "SD" => Some(UnicodeProp::SoftDotted),
            "Terminal_Punctuation" | "Term" => Some(UnicodeProp::TerminalPunctuation),
            "Unified_Ideograph" | "UIdeo" => Some(UnicodeProp::UnifiedIdeograph),
            "Uppercase" | "Upper" => Some(UnicodeProp::Uppercase),
            "Variation_Selector" | "VS" => Some(UnicodeProp::VariationSelector),
            "White_Space" | "space" => Some(UnicodeProp::WhiteSpace),
            "XID_Continue" | "XIDC" => Some(UnicodeProp::XidContinue),
            "XID_Start" | "XIDS" => Some(UnicodeProp::XidStart),
            _ => None,
        }
    }

    fn parse_script_value(val: &str) -> Option<UnicodeProp> {
        match val {
            "Common" | "Zyyy" => Some(UnicodeProp::ScriptCommon),
            "Latin" | "Latn" => Some(UnicodeProp::ScriptLatin),
            "Greek" | "Grek" => Some(UnicodeProp::ScriptGreek),
            "Cyrillic" | "Cyrl" => Some(UnicodeProp::ScriptCyrillic),
            "Arabic" | "Arab" => Some(UnicodeProp::ScriptArabic),
            "Hebrew" | "Hebr" => Some(UnicodeProp::ScriptHebrew),
            "Han" | "Hani" => Some(UnicodeProp::ScriptHan),
            "Hiragana" | "Hira" => Some(UnicodeProp::ScriptHiragana),
            "Katakana" | "Kana" => Some(UnicodeProp::ScriptKatakana),
            "Hangul" | "Hang" => Some(UnicodeProp::ScriptHangul),
            "Devanagari" | "Deva" => Some(UnicodeProp::ScriptDevanagari),
            "Thai" => Some(UnicodeProp::ScriptThai),
            "Armenian" | "Armn" => Some(UnicodeProp::ScriptArmenian),
            "Georgian" | "Geor" => Some(UnicodeProp::ScriptGeorgian),
            "Inherited" | "Zinh" | "Qaai" => Some(UnicodeProp::ScriptInherited),
            "Unknown" | "Zzzz" => Some(UnicodeProp::ScriptUnknown),
            _ => None,
        }
    }

    fn parse_unicode_property_expr(expr: &str) -> Result<UnicodeProp, String> {
        if expr.is_empty()
            || !expr
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'=')
        {
            return Err(format!("Invalid Unicode property expression '{expr}'"));
        }
        if let Some((prop, val)) = expr.split_once('=') {
            if prop.is_empty() || val.is_empty() || val.contains('=') {
                return Err(format!("Invalid Unicode property expression '{expr}'"));
            }
            match prop {
                "General_Category" | "gc" => parse_gc_value(val)
                    .ok_or_else(|| format!("Invalid General_Category value '{val}'")),
                "Script" | "sc" | "Script_Extensions" | "scx" => parse_script_value(val)
                    .ok_or_else(|| format!("Invalid Script value '{val}'")),
                // Binary properties with `=value` (e.g. `ASCII=F`, `ASCII=True`) MUST be rejected!
                _ => Err(format!("Invalid Unicode property name '{prop}'")),
            }
        } else {
            parse_binary_prop(expr)
                .or_else(|| parse_gc_value(expr))
                .ok_or_else(|| format!("Unknown Unicode property '{expr}'"))
        }
    }

    #[inline]
    fn is_unicode_white_space(ch: char) -> bool {
        matches!(
            ch,
            '\u{0009}'..='\u{000D}'
                | '\u{0020}'
                | '\u{0085}'
                | '\u{00A0}'
                | '\u{1680}'
                | '\u{2000}'..='\u{200A}'
                | '\u{2028}'
                | '\u{2029}'
                | '\u{202F}'
                | '\u{205F}'
                | '\u{3000}'
        )
    }

    #[inline]
    fn is_space_separator(ch: char) -> bool {
        matches!(
            ch,
            '\u{0020}'
                | '\u{00A0}'
                | '\u{1680}'
                | '\u{2000}'..='\u{200A}'
                | '\u{202F}'
                | '\u{205F}'
                | '\u{3000}'
        )
    }

    #[inline]
    fn is_noncharacter(cp: u32) -> bool {
        (0xFDD0..=0xFDEF).contains(&cp) || (cp & 0xFFFE) == 0xFFFE
    }

    #[inline]
    fn is_private_use(cp: u32) -> bool {
        (0xE000..=0xF8FF).contains(&cp)
            || (0xF0000..=0xFFFFD).contains(&cp)
            || (0x100000..=0x10FFFD).contains(&cp)
    }

    #[inline]
    fn match_unicode_prop_single(prop: UnicodeProp, ch: char) -> bool {
        let cp = ch as u32;
        match prop {
            UnicodeProp::Ascii => cp <= 0x7F,
            UnicodeProp::AsciiHexDigit => ch.is_ascii_hexdigit(),
            UnicodeProp::HexDigit => {
                ch.is_ascii_hexdigit()
                    || matches!(
                        cp,
                        0xFF10..=0xFF19 | 0xFF21..=0xFF26 | 0xFF41..=0xFF46
                    )
            }
            UnicodeProp::Any => true,
            UnicodeProp::WhiteSpace => is_unicode_white_space(ch),
            UnicodeProp::PatternWhiteSpace => matches!(
                cp,
                0x0009..=0x000D | 0x0020 | 0x0085 | 0x200E | 0x200F | 0x2028 | 0x2029
            ),
            UnicodeProp::BidiControl => matches!(
                cp,
                0x061C | 0x200E | 0x200F | 0x202A..=0x202E | 0x2066..=0x2069
            ),
            UnicodeProp::JoinControl => cp == 0x200C || cp == 0x200D,
            UnicodeProp::RegionalIndicator => (0x1F1E6..=0x1F1FF).contains(&cp),
            UnicodeProp::IdsBinaryOperator => {
                (0x2FF0..=0x2FF1).contains(&cp) || (0x2FF4..=0x2FFB).contains(&cp) || cp == 0x2FFC || cp == 0x2FFD
            }
            UnicodeProp::IdsTrinaryOperator => cp == 0x2FF2 || cp == 0x2FF3,
            UnicodeProp::NoncharacterCodePoint => is_noncharacter(cp),
            UnicodeProp::EmojiModifier => (0x1F3FB..=0x1F3FF).contains(&cp),
            UnicodeProp::VariationSelector => {
                cp == 0x180B
                    || cp == 0x180C
                    || cp == 0x180D
                    || cp == 0x180F
                    || (0xFE00..=0xFE0F).contains(&cp)
                    || (0xE0100..=0xE01EF).contains(&cp)
            }
            UnicodeProp::Alphabetic => ch.is_alphabetic(),
            UnicodeProp::Lowercase => ch.is_lowercase(),
            UnicodeProp::Uppercase => ch.is_uppercase(),
            UnicodeProp::Cased => ch.is_lowercase() || ch.is_uppercase(),
            UnicodeProp::ChangesWhenLowercased => ch.to_lowercase().ne(std::iter::once(ch)),
            UnicodeProp::ChangesWhenUppercased => ch.to_uppercase().ne(std::iter::once(ch)),
            UnicodeProp::ChangesWhenCasefolded | UnicodeProp::ChangesWhenCasemapped => {
                ch.to_lowercase().ne(std::iter::once(ch))
                    || ch.to_uppercase().ne(std::iter::once(ch))
            }
            UnicodeProp::ChangesWhenTitlecased => ch.to_uppercase().ne(std::iter::once(ch)),
            UnicodeProp::ChangesWhenNfkcCasefolded => ch.to_lowercase().ne(std::iter::once(ch)),
            UnicodeProp::IdStart | UnicodeProp::XidStart => ch.is_alphabetic(),
            UnicodeProp::IdContinue | UnicodeProp::XidContinue => {
                ch.is_alphanumeric() || ch == '_'
            }
            UnicodeProp::Dash => matches!(
                cp,
                0x002D | 0x058A | 0x05BE | 0x1400 | 0x1806 | 0x2010..=0x2015 | 0x2053 | 0x207B
                    | 0x208B | 0x2212 | 0x2E17 | 0x2E1A | 0x2E3A | 0x2E3B | 0x2E40 | 0x301C | 0x3030
                    | 0x30A0 | 0xFE31 | 0xFE32 | 0xFE58 | 0xFE63 | 0xFF0D | 0x10EAD
            ),
            UnicodeProp::GcControl => ch.is_control(),
            UnicodeProp::GcLineSeparator => cp == 0x2028,
            UnicodeProp::GcParagraphSeparator => cp == 0x2029,
            UnicodeProp::GcSpaceSeparator => is_space_separator(ch),
            UnicodeProp::GcSeparator => cp == 0x2028 || cp == 0x2029 || is_space_separator(ch),
            UnicodeProp::GcPrivateUse => is_private_use(cp),
            UnicodeProp::GcSurrogate => (0xD800..=0xDFFF).contains(&cp),
            UnicodeProp::GcUppercaseLetter => ch.is_uppercase(),
            UnicodeProp::GcLowercaseLetter => ch.is_lowercase(),
            UnicodeProp::GcCasedLetter => ch.is_lowercase() || ch.is_uppercase(),
            UnicodeProp::GcLetter | UnicodeProp::GcOtherLetter => ch.is_alphabetic(),
            UnicodeProp::GcTitlecaseLetter => {
                matches!(
                    cp,
                    0x01C5 | 0x01C8 | 0x01CB | 0x01F2 | 0x1F88..=0x1F8F | 0x1F98..=0x1F9F
                        | 0x1FA8..=0x1FAF | 0x1FBC | 0x1FCC | 0x1FFC
                )
            }
            UnicodeProp::GcModifierLetter => (0x02B0..=0x02C1).contains(&cp) || (0x02C6..=0x02D1).contains(&cp),
            UnicodeProp::GcDecimalNumber => ch.is_numeric() && ch.is_ascii_digit() || matches!(cp, 0x0660..=0x0669 | 0x06F0..=0x06F9 | 0x0966..=0x096F | 0xFF10..=0xFF19),
            UnicodeProp::GcNumber | UnicodeProp::GcLetterNumber | UnicodeProp::GcOtherNumber => ch.is_numeric(),
            UnicodeProp::GcPunctuation => ch.is_ascii_punctuation() || matches!(cp, 0x2010..=0x2027 | 0x2030..=0x205E | 0x3001..=0x3003 | 0x3008..=0x3011),
            UnicodeProp::GcConnectorPunctuation => matches!(cp, 0x005F | 0x203F | 0x2040 | 0x2054 | 0xFE33 | 0xFE34 | 0xFE4D..=0xFE4F | 0xFF3F),
            UnicodeProp::GcDashPunctuation => matches!(cp, 0x002D | 0x2010..=0x2015 | 0xFE58 | 0xFE63 | 0xFF0D),
            UnicodeProp::GcOpenPunctuation => matches!(cp, 0x0028 | 0x005B | 0x007B | 0x3008 | 0x300A | 0x300C | 0x300E | 0x3010 | 0xFF08 | 0xFF3B | 0xFF5B),
            UnicodeProp::GcClosePunctuation => matches!(cp, 0x0029 | 0x005D | 0x007D | 0x3009 | 0x300B | 0x300D | 0x300F | 0x3011 | 0xFF09 | 0xFF3D | 0xFF5D),
            UnicodeProp::GcInitialPunctuation => matches!(cp, 0x00AB | 0x2018 | 0x201B | 0x201C | 0x201F | 0x2039),
            UnicodeProp::GcFinalPunctuation => matches!(cp, 0x00BB | 0x2019 | 0x201D | 0x203A),
            UnicodeProp::GcOtherPunctuation => ch.is_ascii_punctuation() && !matches!(ch, '_' | '-' | '(' | ')' | '[' | ']' | '{' | '}' | '+' | '<' | '=' | '>' | '^' | '`' | '|' | '~' | '$'),
            UnicodeProp::GcCurrencySymbol => matches!(cp, 0x0024 | 0x00A2..=0x00A5 | 0x20A0..=0x20CF | 0xFF04 | 0xFFE0 | 0xFFE1 | 0xFFE5 | 0xFFE6),
            UnicodeProp::GcMathSymbol => matches!(cp, 0x002B | 0x003C..=0x003E | 0x007C | 0x007E | 0x00AC | 0x00B1 | 0x00D7 | 0x00F7 | 0x2200..=0x22FF),
            UnicodeProp::GcModifierSymbol => matches!(cp, 0x005E | 0x0060 | 0x00A8 | 0x00AF | 0x00B4 | 0x00B8 | 0x02C2..=0x02C5 | 0x02D2..=0x02DF),
            UnicodeProp::GcSymbol | UnicodeProp::GcOtherSymbol => {
                matches!(cp, 0x0024 | 0x002B | 0x003C..=0x003E | 0x005E | 0x0060 | 0x007C | 0x007E | 0x20A0..=0x2BFF | 0x1F000..=0x1FAFF)
            }
            UnicodeProp::GcMark | UnicodeProp::GcNonspacingMark | UnicodeProp::GcSpacingMark | UnicodeProp::GcEnclosingMark => {
                (0x0300..=0x036F).contains(&cp) || (0x1AB0..=0x1AFF).contains(&cp) || (0x20D0..=0x20FF).contains(&cp) || (0xFE20..=0xFE2F).contains(&cp)
            }
            UnicodeProp::GcFormat => matches!(cp, 0x00AD | 0x061C | 0x200B..=0x200F | 0x202A..=0x202E | 0x2060..=0x206F | 0xFEFF),
            UnicodeProp::GcUnassigned => is_noncharacter(cp) || cp >= 0xE01F0,
            UnicodeProp::GcOther => ch.is_control() || is_private_use(cp) || is_noncharacter(cp) || matches!(cp, 0x00AD | 0x200B..=0x200F | 0xFEFF),
            UnicodeProp::Assigned => !is_noncharacter(cp) && cp < 0xE01F0,
            UnicodeProp::Math => matches!(cp, 0x002B | 0x003C..=0x003E | 0x005E | 0x007C | 0x007E | 0x00AC | 0x00B1 | 0x00D7 | 0x00F7 | 0x2200..=0x22FF),
            UnicodeProp::QuotationMark => matches!(cp, 0x0022 | 0x0027 | 0x00AB | 0x00BB | 0x2018..=0x201F | 0x2039 | 0x203A | 0x300C..=0x300F | 0xFF02 | 0xFF07),
            UnicodeProp::TerminalPunctuation => matches!(cp, 0x0021 | 0x002C | 0x002E | 0x003A | 0x003B | 0x003F | 0x203C | 0x203D | 0x2047..=0x2049 | 0x3001 | 0x3002),
            UnicodeProp::SentenceTerminal => matches!(cp, 0x0021 | 0x002E | 0x003F | 0x203C | 0x203D | 0x2047..=0x2049 | 0x3002 | 0xFF01 | 0xFF0E | 0xFF1F),
            UnicodeProp::Emoji | UnicodeProp::EmojiPresentation | UnicodeProp::ExtendedPictographic | UnicodeProp::EmojiModifierBase | UnicodeProp::EmojiComponent => {
                (0x1F300..=0x1FAFF).contains(&cp) || (0x2600..=0x27BF).contains(&cp)
            }
            UnicodeProp::ScriptLatin => ch.is_ascii_alphabetic() || (0x00C0..=0x024F).contains(&cp) || (0x1E00..=0x1EFF).contains(&cp),
            UnicodeProp::ScriptGreek => (0x0370..=0x03FF).contains(&cp) || (0x1F00..=0x1FFF).contains(&cp),
            UnicodeProp::ScriptCyrillic => (0x0400..=0x052F).contains(&cp),
            UnicodeProp::ScriptArabic => (0x0600..=0x06FF).contains(&cp) || (0x0750..=0x077F).contains(&cp),
            UnicodeProp::ScriptHebrew => (0x0590..=0x05FF).contains(&cp),
            UnicodeProp::ScriptHan => (0x4E00..=0x9FFF).contains(&cp) || (0x3400..=0x4DBF).contains(&cp) || (0x20000..=0x2A6DF).contains(&cp),
            UnicodeProp::ScriptHiragana => (0x3040..=0x309F).contains(&cp),
            UnicodeProp::ScriptKatakana => (0x30A0..=0x30FF).contains(&cp),
            UnicodeProp::ScriptHangul => (0xAC00..=0xD7AF).contains(&cp) || (0x1100..=0x11FF).contains(&cp),
            UnicodeProp::ScriptDevanagari => (0x0900..=0x097F).contains(&cp),
            UnicodeProp::ScriptThai => (0x0E00..=0x0E7F).contains(&cp),
            UnicodeProp::ScriptArmenian => (0x0530..=0x058F).contains(&cp),
            UnicodeProp::ScriptGeorgian => (0x10A0..=0x10FF).contains(&cp),
            UnicodeProp::ScriptInherited => (0x0300..=0x036F).contains(&cp) || (0x200C..=0x200D).contains(&cp),
            UnicodeProp::ScriptCommon => cp <= 0x40 || (0x5B..=0x60).contains(&cp) || (0x7B..=0xBF).contains(&cp) || (0x2000..=0x206F).contains(&cp),
            UnicodeProp::ScriptUnknown => is_noncharacter(cp) || is_private_use(cp),
            UnicodeProp::Ideographic | UnicodeProp::UnifiedIdeograph => {
                (0x4E00..=0x9FFF).contains(&cp) || (0x3400..=0x4DBF).contains(&cp)
            }
            UnicodeProp::BidiMirrored => matches!(ch, '(' | ')' | '[' | ']' | '{' | '}' | '<' | '>' | '«' | '»'),
            UnicodeProp::CaseIgnorable => matches!(ch, '\'' | '.' | ':' | '-') || (0x0300..=0x036F).contains(&cp),
            UnicodeProp::DefaultIgnorable => matches!(cp, 0x00AD | 0x034F | 0x061C | 0x115F | 0x1160 | 0x17B4 | 0x17B5 | 0x180B..=0x180F | 0x200B..=0x200F | 0x202A..=0x202E | 0x2060..=0x206F | 0x3164 | 0xFE00..=0xFE0F | 0xFEFF | 0xFFA0),
            UnicodeProp::Deprecated => matches!(cp, 0x0149 | 0x0673 | 0x0F77 | 0x0F79 | 0x17A3 | 0x17A4 | 0x206A..=0x206F | 0x2329 | 0x232A),
            UnicodeProp::Diacritic => (0x0300..=0x036F).contains(&cp) || matches!(cp, 0x005E | 0x0060 | 0x00A8 | 0x00AF | 0x00B4 | 0x00B8),
            UnicodeProp::Extender => matches!(cp, 0x00B7 | 0x02D0 | 0x02D1 | 0x0640 | 0x3005 | 0x3031..=0x3035 | 0x309D | 0x309E | 0x30FC..=0x30FE),
            UnicodeProp::GraphemeBase => !ch.is_control() && !(0x0300..=0x036F).contains(&cp),
            UnicodeProp::GraphemeExtend => (0x0300..=0x036F).contains(&cp) || (0xFE00..=0xFE0F).contains(&cp),
            UnicodeProp::LogicalOrderException => matches!(cp, 0x0E40..=0x0E44 | 0x0EC0..=0x0EC4),
            UnicodeProp::PatternSyntax => ch.is_ascii_punctuation(),
            UnicodeProp::Radical => (0x2E80..=0x2FD5).contains(&cp),
            UnicodeProp::SoftDotted => matches!(ch, 'i' | 'j' | 'į' | 'ї' | 'ј'),
        }
    }

    #[inline]
    fn match_unicode_prop(prop: UnicodeProp, pos: bool, ch: char, ignore_case: bool) -> bool {
        let mut hit = match_unicode_prop_single(prop, ch);
        if !hit && ignore_case {
            if let Some(lc) = ch.to_lowercase().next() {
                if lc != ch && match_unicode_prop_single(prop, lc) {
                    hit = true;
                }
            }
            if !hit {
                if let Some(uc) = ch.to_uppercase().next() {
                    if uc != ch && match_unicode_prop_single(prop, uc) {
                        hit = true;
                    }
                }
            }
        }
        hit == pos
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct RegExpFlags {
        pub has_indices: bool, // d
        pub global: bool,      // g
        pub ignore_case: bool, // i
        pub multiline: bool,   // m
        pub dot_all: bool,     // s
        pub unicode: bool,     // u
        pub unicode_sets: bool,// v
        pub sticky: bool,      // y
    }

    impl RegExpFlags {
        pub fn parse(s: &str) -> Result<Self, String> {
            let mut f = Self::default();
            for ch in s.chars() {
                match ch {
                    'd' => {
                        if f.has_indices {
                            return Err(format!("Duplicate regular expression flag '{ch}'"));
                        }
                        f.has_indices = true;
                    }
                    'g' => {
                        if f.global {
                            return Err(format!("Duplicate regular expression flag '{ch}'"));
                        }
                        f.global = true;
                    }
                    'i' => {
                        if f.ignore_case {
                            return Err(format!("Duplicate regular expression flag '{ch}'"));
                        }
                        f.ignore_case = true;
                    }
                    'm' => {
                        if f.multiline {
                            return Err(format!("Duplicate regular expression flag '{ch}'"));
                        }
                        f.multiline = true;
                    }
                    's' => {
                        if f.dot_all {
                            return Err(format!("Duplicate regular expression flag '{ch}'"));
                        }
                        f.dot_all = true;
                    }
                    'u' => {
                        if f.unicode {
                            return Err(format!("Duplicate regular expression flag '{ch}'"));
                        }
                        f.unicode = true;
                    }
                    'v' => {
                        if f.unicode_sets {
                            return Err(format!("Duplicate regular expression flag '{ch}'"));
                        }
                        f.unicode_sets = true;
                    }
                    'y' => {
                        if f.sticky {
                            return Err(format!("Duplicate regular expression flag '{ch}'"));
                        }
                        f.sticky = true;
                    }
                    _ => return Err(format!("Invalid regular expression flag '{ch}'")),
                }
            }
            if f.unicode && f.unicode_sets {
                return Err("Invalid regular expression flags: cannot combine 'u' and 'v'".into());
            }
            Ok(f)
        }

        pub fn canonical(&self) -> String {
            let mut s = String::with_capacity(8);
            if self.has_indices { s.push('d'); }
            if self.global { s.push('g'); }
            if self.ignore_case { s.push('i'); }
            if self.multiline { s.push('m'); }
            if self.dot_all { s.push('s'); }
            if self.unicode { s.push('u'); }
            if self.unicode_sets { s.push('v'); }
            if self.sticky { s.push('y'); }
            s
        }
    }

    pub fn escape_regexp_pattern(pat: &str) -> String {
        if pat.is_empty() {
            return "(?:)".to_owned();
        }
        let mut out = String::with_capacity(pat.len() + 4);
        let mut in_class = false;
        let mut escaped = false;
        for ch in pat.chars() {
            if escaped {
                match ch {
                    '\n' => out.push('n'),
                    '\r' => out.push('r'),
                    '\u{2028}' => out.push_str("u2028"),
                    '\u{2029}' => out.push_str("u2029"),
                    _ => out.push(ch),
                }
                escaped = false;
                continue;
            }
            match ch {
                '\\' => {
                    out.push('\\');
                    escaped = true;
                }
                '[' => {
                    in_class = true;
                    out.push('[');
                }
                ']' => {
                    in_class = false;
                    out.push(']');
                }
                '/' if !in_class => {
                    out.push_str("\\/");
                }
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\u{2028}' => out.push_str("\\u2028"),
                '\u{2029}' => out.push_str("\\u2029"),
                _ => out.push(ch),
            }
        }
        out
    }

    pub struct InputText<'a> {
        pub src: &'a str,
        pub chars: Vec<char>,
        pub byte_offsets: Vec<usize>,
        pub utf16_offsets: Vec<usize>,
    }

    impl<'a> InputText<'a> {
        pub fn new(src: &'a str) -> Self {
            let cap = src.len();
            let mut chars = Vec::with_capacity(cap);
            let mut byte_offsets = Vec::with_capacity(cap + 1);
            let mut utf16_offsets = Vec::with_capacity(cap + 1);
            let mut u16_pos = 0usize;
            for (b_idx, ch) in src.char_indices() {
                chars.push(ch);
                byte_offsets.push(b_idx);
                utf16_offsets.push(u16_pos);
                u16_pos += ch.len_utf16();
            }
            byte_offsets.push(src.len());
            utf16_offsets.push(u16_pos);
            Self {
                src,
                chars,
                byte_offsets,
                utf16_offsets,
            }
        }

        #[inline]
        pub fn utf16_len(&self) -> usize {
            *self.utf16_offsets.last().unwrap()
        }

        #[inline]
        pub fn utf16_to_char_pos(&self, u16_pos: usize) -> Option<usize> {
            let total = self.utf16_len();
            if u16_pos > total {
                return None;
            }
            if self.src.is_ascii() {
                return Some(u16_pos);
            }
            match self.utf16_offsets.binary_search(&u16_pos) {
                Ok(idx) => Some(idx),
                Err(idx) => Some(idx.min(self.chars.len())),
            }
        }

        #[inline]
        pub fn slice(&self, c_start: usize, c_end: usize) -> &'a str {
            &self.src[self.byte_offsets[c_start]..self.byte_offsets[c_end]]
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum ClassItem {
        Single(char),
        Range(char, char),
        Digit(bool), // true = \d, false = \D
        Word(bool),  // true = \w, false = \W
        Space(bool), // true = \s, false = \S
        UnicodeProp(UnicodeProp, bool), // true = \p, false = \P
    }

    #[derive(Clone, Debug)]
    struct CharClassData {
        negated: bool,
        items: Vec<ClassItem>,
    }

    #[derive(Clone, Debug)]
    enum Node {
        Empty,
        Seq(Vec<Node>),
        Alt(Vec<Node>),
        Char(char),
        Dot,
        AnchorStart,
        AnchorEnd,
        WordBoundary(bool), // true = \B (negated), false = \b
        CharClass(CharClassData),
        BuiltinClass(ClassItem),
        Group {
            index: Option<usize>, // 1-based capturing group index
            body: Box<Node>,
        },
        ModifierGroup {
            set_ic: Option<bool>,
            set_ml: Option<bool>,
            set_dot_all: Option<bool>,
            body: Box<Node>,
        },
        DecimalEscape(u32, String),
        NamedBackref(String),
        Backref(usize), // 1-based capture group index
        Lookaround {
            positive: bool,
            lookbehind: bool,
            body: Box<Node>,
        },
        Repeat {
            body: Box<Node>,
            min: usize,
            max: Option<usize>,
            greedy: bool,
            first_cap: usize, // 0-based inclusive
            last_cap: usize,  // 0-based exclusive
        },
    }

    #[inline]
    fn is_line_terminator(c: char) -> bool {
        matches!(c, '\n' | '\r' | '\u{2028}' | '\u{2029}')
    }

    #[inline]
    fn is_word_char(c: char) -> bool {
        c.is_ascii_alphanumeric() || c == '_'
    }

    #[inline]
    fn is_js_whitespace(c: char) -> bool {
        matches!(
            c,
            '\t' | '\n' | '\x0B' | '\x0C' | '\r' | ' ' | '\u{00A0}' | '\u{FEFF}' | '\u{2028}' | '\u{2029}'
        ) || c.is_whitespace()
    }

    #[inline]
    fn chars_eq(a: char, b: char, ignore_case: bool) -> bool {
        if !ignore_case {
            return a == b;
        }
        if a.is_ascii() && b.is_ascii() {
            return a.eq_ignore_ascii_case(&b);
        }
        a == b || a.to_lowercase().eq(b.to_lowercase()) || a.to_uppercase().eq(b.to_uppercase())
    }

    #[inline]
    fn match_class_item(item: ClassItem, ch: char, ignore_case: bool) -> bool {
        match item {
            ClassItem::Single(c) => chars_eq(ch, c, ignore_case),
            ClassItem::Range(lo, hi) => {
                if ch >= lo && ch <= hi {
                    return true;
                }
                if ignore_case {
                    if ch.is_ascii() {
                        let l = ch.to_ascii_lowercase();
                        let u = ch.to_ascii_uppercase();
                        return (l >= lo && l <= hi) || (u >= lo && u <= hi);
                    }
                    let l = ch.to_lowercase().next().unwrap_or(ch);
                    let u = ch.to_uppercase().next().unwrap_or(ch);
                    return (l >= lo && l <= hi) || (u >= lo && u <= hi);
                }
                false
            }
            ClassItem::Digit(pos) => ch.is_ascii_digit() == pos,
            ClassItem::Word(pos) => is_word_char(ch) == pos,
            ClassItem::Space(pos) => is_js_whitespace(ch) == pos,
            ClassItem::UnicodeProp(prop, pos) => match_unicode_prop(prop, pos, ch, ignore_case),
        }
    }

    impl CharClassData {
        #[inline]
        fn matches(&self, ch: char, ignore_case: bool) -> bool {
            let mut hit = false;
            for &it in &self.items {
                if match_class_item(it, ch, ignore_case) {
                    hit = true;
                    break;
                }
            }
            if self.negated { !hit } else { hit }
        }
    }

    struct RxParser {
        chars: Vec<char>,
        pos: usize,
        flags: RegExpFlags,
        capture_count: usize,
        group_names: Vec<Option<String>>,
    }

    impl RxParser {
        fn new(pattern: &str, flags: RegExpFlags) -> Self {
            Self {
                chars: pattern.chars().collect(),
                pos: 0,
                flags,
                capture_count: 0,
                group_names: Vec::new(),
            }
        }

        #[inline]
        fn is_unicode(&self) -> bool {
            self.flags.unicode || self.flags.unicode_sets
        }

        #[inline]
        fn peek(&self) -> Option<char> {
            self.chars.get(self.pos).copied()
        }

        #[inline]
        fn bump(&mut self) -> Option<char> {
            let c = self.chars.get(self.pos).copied()?;
            self.pos += 1;
            Some(c)
        }

        fn parse(mut self) -> Result<(Node, usize, Vec<Option<String>>), String> {
            let ast = self.parse_disjunction()?;
            if let Some(ch) = self.peek() {
                return Err(format!("Unexpected character '{ch}' in regular expression"));
            }
            let total_caps = self.capture_count;
            let names = self.group_names;
            let finalized = finalize_node(ast, total_caps, &names, self.flags)?;
            Ok((finalized, total_caps, names))
        }

        fn parse_disjunction(&mut self) -> Result<Node, String> {
            let first = self.parse_alternative()?;
            if self.peek() != Some('|') {
                return Ok(first);
            }
            let mut alts = vec![first];
            while self.peek() == Some('|') {
                self.pos += 1;
                alts.push(self.parse_alternative()?);
            }
            Ok(Node::Alt(alts))
        }

        fn parse_alternative(&mut self) -> Result<Node, String> {
            let mut items = Vec::new();
            while let Some(ch) = self.peek() {
                if ch == '|' || ch == ')' {
                    break;
                }
                items.push(self.parse_term()?);
            }
            match items.len() {
                0 => Ok(Node::Empty),
                1 => Ok(items.pop().unwrap()),
                _ => Ok(Node::Seq(items)),
            }
        }

        fn parse_term(&mut self) -> Result<Node, String> {
            let first_cap = self.capture_count;
            let (node, quantifiable) = self.parse_atom_or_assertion()?;
            let last_cap = self.capture_count;
            if let Some((min, max, greedy)) = self.try_parse_quantifier()? {
                if !quantifiable {
                    return Err("Nothing to repeat in regular expression".into());
                }
                return Ok(Node::Repeat {
                    body: Box::new(node),
                    min,
                    max,
                    greedy,
                    first_cap,
                    last_cap,
                });
            }
            Ok(node)
        }

        fn parse_atom_or_assertion(&mut self) -> Result<(Node, bool), String> {
            let ch = self.bump().ok_or_else(|| "Unexpected end of regular expression".to_owned())?;
            match ch {
                '^' => Ok((Node::AnchorStart, false)),
                '$' => Ok((Node::AnchorEnd, false)),
                '.' => Ok((Node::Dot, true)),
                '*' | '+' | '?' => Err(format!("Nothing to repeat before '{ch}'")),
                '{' => {
                    // Check if lone `{n,m}` at start of term -> error; otherwise literal `{` in non-u mode
                    self.pos -= 1;
                    if self.try_parse_quantifier()?.is_some() {
                        return Err("Nothing to repeat before '{'".into());
                    }
                    self.pos += 1;
                    if self.is_unicode() {
                        return Err("Lone quantifier bracket '{'".into());
                    }
                    Ok((Node::Char('{'), true))
                }
                '}' | ']' => {
                    if self.is_unicode() {
                        return Err(format!("Lone bracket '{ch}' in unicode RegExp"));
                    }
                    Ok((Node::Char(ch), true))
                }
                '[' => {
                    let cc = self.parse_char_class()?;
                    Ok((Node::CharClass(cc), true))
                }
                '(' => self.parse_group(),
                '\\' => self.parse_escape(),
                _ => Ok((Node::Char(ch), true)),
            }
        }

        fn parse_group(&mut self) -> Result<(Node, bool), String> {
            let (node, quantifiable) = if self.peek() == Some('?') {
                self.pos += 1;
                match self.bump() {
                    Some(':') => {
                        let body = self.parse_disjunction()?;
                        (Node::Group { index: None, body: Box::new(body) }, true)
                    }
                    Some('=') => {
                        let body = self.parse_disjunction()?;
                        (
                            Node::Lookaround {
                                positive: true,
                                lookbehind: false,
                                body: Box::new(body),
                            },
                            !self.is_unicode(),
                        )
                    }
                    Some('!') => {
                        let body = self.parse_disjunction()?;
                        (
                            Node::Lookaround {
                                positive: false,
                                lookbehind: false,
                                body: Box::new(body),
                            },
                            !self.is_unicode(),
                        )
                    }
                    Some('<') => match self.peek() {
                        Some('=') => {
                            self.pos += 1;
                            let body = self.parse_disjunction()?;
                            (
                                Node::Lookaround {
                                    positive: true,
                                    lookbehind: true,
                                    body: Box::new(body),
                                },
                                false,
                            )
                        }
                        Some('!') => {
                            self.pos += 1;
                            let body = self.parse_disjunction()?;
                            (
                                Node::Lookaround {
                                    positive: false,
                                    lookbehind: true,
                                    body: Box::new(body),
                                },
                                false,
                            )
                        }
                        _ => {
                            // Named capturing group `(?<name>...)`
                            let mut name = String::new();
                            while let Some(c) = self.bump() {
                                if c == '>' {
                                    break;
                                }
                                name.push(c);
                            }
                            if name.is_empty() {
                                return Err("Invalid capture group name".into());
                            }
                            if self.group_names.iter().any(|n| n.as_deref() == Some(name.as_str())) {
                                return Err(format!("Duplicate capture group name '{name}'"));
                            }
                            self.capture_count += 1;
                            let idx = self.capture_count;
                            self.group_names.push(Some(name));
                            let body = self.parse_disjunction()?;
                            (Node::Group { index: Some(idx), body: Box::new(body) }, true)
                        }
                    },
                    Some(first_mod @ ('i' | 'm' | 's' | '-')) => {
                        // ES2025 RegExp modifiers: `(?ims-ims:...)`
                        let mut add_ic = false;
                        let mut add_ml = false;
                        let mut add_s = false;
                        let mut rem_ic = false;
                        let mut rem_ml = false;
                        let mut rem_s = false;
                        let mut in_remove = false;
                        let mut count = 0usize;
                        let mut cur = Some(first_mod);
                        let mut saw_colon = false;
                        while let Some(mc) = cur {
                            match mc {
                                ':' => {
                                    saw_colon = true;
                                    break;
                                }
                                '-' => {
                                    if in_remove {
                                        return Err("Duplicate '-' in RegExp modifier group".into());
                                    }
                                    in_remove = true;
                                }
                                'i' => {
                                    if add_ic || rem_ic {
                                        return Err("Duplicate 'i' modifier in RegExp group".into());
                                    }
                                    if in_remove {
                                        rem_ic = true;
                                    } else {
                                        add_ic = true;
                                    }
                                    count += 1;
                                }
                                'm' => {
                                    if add_ml || rem_ml {
                                        return Err("Duplicate 'm' modifier in RegExp group".into());
                                    }
                                    if in_remove {
                                        rem_ml = true;
                                    } else {
                                        add_ml = true;
                                    }
                                    count += 1;
                                }
                                's' => {
                                    if add_s || rem_s {
                                        return Err("Duplicate 's' modifier in RegExp group".into());
                                    }
                                    if in_remove {
                                        rem_s = true;
                                    } else {
                                        add_s = true;
                                    }
                                    count += 1;
                                }
                                _ => {
                                    return Err(format!(
                                        "Invalid modifier '{mc}' in RegExp group"
                                    ));
                                }
                            }
                            cur = self.bump();
                        }
                        if !saw_colon || count == 0 {
                            return Err("Invalid RegExp modifier group".into());
                        }
                        let set_ic = if add_ic {
                            Some(true)
                        } else if rem_ic {
                            Some(false)
                        } else {
                            None
                        };
                        let set_ml = if add_ml {
                            Some(true)
                        } else if rem_ml {
                            Some(false)
                        } else {
                            None
                        };
                        let set_dot_all = if add_s {
                            Some(true)
                        } else if rem_s {
                            Some(false)
                        } else {
                            None
                        };
                        let body = self.parse_disjunction()?;
                        (
                            Node::ModifierGroup {
                                set_ic,
                                set_ml,
                                set_dot_all,
                                body: Box::new(body),
                            },
                            true,
                        )
                    }
                    _ => return Err("Invalid group in regular expression".into()),
                }
            } else {
                self.capture_count += 1;
                let idx = self.capture_count;
                self.group_names.push(None);
                let body = self.parse_disjunction()?;
                (Node::Group { index: Some(idx), body: Box::new(body) }, true)
            };
            if self.bump() != Some(')') {
                return Err("Unterminated group in regular expression".into());
            }
            Ok((node, quantifiable))
        }

        fn try_parse_quantifier(&mut self) -> Result<Option<(usize, Option<usize>, bool)>, String> {
            let Some(ch) = self.peek() else {
                return Ok(None);
            };
            let (min, max) = match ch {
                '*' => {
                    self.pos += 1;
                    (0usize, None)
                }
                '+' => {
                    self.pos += 1;
                    (1usize, None)
                }
                '?' => {
                    self.pos += 1;
                    (0usize, Some(1))
                }
                '{' => {
                    let saved = self.pos;
                    self.pos += 1;
                    let n_start = self.pos;
                    while self.peek().is_some_and(|c| c.is_ascii_digit()) {
                        self.pos += 1;
                    }
                    if self.pos == n_start {
                        self.pos = saved;
                        return Ok(None);
                    }
                    let n_str: String = self.chars[n_start..self.pos].iter().collect();
                    let min_val = n_str.parse::<usize>().unwrap_or(usize::MAX);
                    match self.peek() {
                        Some('}') => {
                            self.pos += 1;
                            (min_val, Some(min_val))
                        }
                        Some(',') => {
                            self.pos += 1;
                            if self.peek() == Some('}') {
                                self.pos += 1;
                                (min_val, None)
                            } else {
                                let m_start = self.pos;
                                while self.peek().is_some_and(|c| c.is_ascii_digit()) {
                                    self.pos += 1;
                                }
                                if self.pos == m_start || self.peek() != Some('}') {
                                    self.pos = saved;
                                    return Ok(None);
                                }
                                let m_str: String = self.chars[m_start..self.pos].iter().collect();
                                let max_val = m_str.parse::<usize>().unwrap_or(usize::MAX);
                                self.pos += 1; // consume '}'
                                if max_val < min_val {
                                    return Err("Numbers out of order in {} quantifier".into());
                                }
                                (min_val, Some(max_val))
                            }
                        }
                        _ => {
                            self.pos = saved;
                            return Ok(None);
                        }
                    }
                }
                _ => return Ok(None),
            };
            let greedy = if self.peek() == Some('?') {
                self.pos += 1;
                false
            } else {
                true
            };
            Ok(Some((min, max, greedy)))
        }

        fn parse_hex(&mut self, count: usize) -> Option<u32> {
            if self.pos + count > self.chars.len() {
                return None;
            }
            let mut v = 0u32;
            for i in 0..count {
                let d = self.chars[self.pos + i].to_digit(16)?;
                v = (v << 4) | d;
            }
            self.pos += count;
            Some(v)
        }

        fn parse_unicode_prop(&mut self, positive: bool) -> Result<ClassItem, String> {
            if self.bump() != Some('{') {
                return Err("Invalid Unicode property escape: expected '{'".into());
            }
            let start = self.pos;
            while let Some(c) = self.peek() {
                if c == '}' {
                    let expr: String = self.chars[start..self.pos].iter().collect();
                    self.pos += 1; // consume '}'
                    let prop = parse_unicode_property_expr(&expr)?;
                    return Ok(ClassItem::UnicodeProp(prop, positive));
                }
                self.pos += 1;
            }
            Err("Unterminated Unicode property escape".into())
        }

        fn parse_unicode_escape(&mut self) -> Result<Option<char>, String> {
            if self.peek() == Some('{') && self.is_unicode() {
                let saved = self.pos;
                self.pos += 1;
                let h_start = self.pos;
                while self.peek().is_some_and(|c| c != '}') {
                    self.pos += 1;
                }
                if self.peek() != Some('}') || self.pos == h_start {
                    return Err("Invalid unicode escape in regular expression".into());
                }
                let hex: String = self.chars[h_start..self.pos].iter().collect();
                self.pos += 1;
                match u32::from_str_radix(&hex, 16) {
                    Ok(cp) if cp <= 0x10_FFFF => {
                        Ok(Some(char::from_u32(cp).unwrap_or('\u{FFFD}')))
                    }
                    _ => {
                        self.pos = saved;
                        Err("Invalid unicode escape in regular expression".into())
                    }
                }
            } else {
                let saved = self.pos;
                if let Some(code) = self.parse_hex(4) {
                    // Handle surrogate pair `\uD800..\uDBFF\uDC00..\uDFFF`
                    if (0xD800..=0xDBFF).contains(&code)
                        && self.pos + 2 <= self.chars.len()
                        && self.chars[self.pos] == '\\'
                        && self.chars[self.pos + 1] == 'u'
                    {
                        let s2 = self.pos;
                        self.pos += 2;
                        if let Some(low) = self.parse_hex(4) {
                            if (0xDC00..=0xDFFF).contains(&low) {
                                let cp = 0x10000 + (((code - 0xD800) << 10) | (low - 0xDC00));
                                return Ok(Some(char::from_u32(cp).unwrap_or('\u{FFFD}')));
                            }
                        }
                        self.pos = s2;
                    }
                    Ok(Some(char::from_u32(code).unwrap_or('\u{FFFD}')))
                } else {
                    self.pos = saved;
                    if self.is_unicode() {
                        Err("Invalid unicode escape in regular expression".into())
                    } else {
                        Ok(None)
                    }
                }
            }
        }

        fn parse_escape(&mut self) -> Result<(Node, bool), String> {
            let ch = self.bump().ok_or_else(|| "\\ at end of pattern".to_owned())?;
            match ch {
                'b' => Ok((Node::WordBoundary(false), false)),
                'B' => Ok((Node::WordBoundary(true), false)),
                'd' => Ok((Node::BuiltinClass(ClassItem::Digit(true)), true)),
                'D' => Ok((Node::BuiltinClass(ClassItem::Digit(false)), true)),
                'w' => Ok((Node::BuiltinClass(ClassItem::Word(true)), true)),
                'W' => Ok((Node::BuiltinClass(ClassItem::Word(false)), true)),
                's' => Ok((Node::BuiltinClass(ClassItem::Space(true)), true)),
                'S' => Ok((Node::BuiltinClass(ClassItem::Space(false)), true)),
                'n' => Ok((Node::Char('\n'), true)),
                'r' => Ok((Node::Char('\r'), true)),
                't' => Ok((Node::Char('\t'), true)),
                'f' => Ok((Node::Char('\x0C'), true)),
                'v' => Ok((Node::Char('\x0B'), true)),
                '0' => {
                    if self.peek().is_some_and(|c| c.is_ascii_digit()) {
                        if self.is_unicode() {
                            return Err("Invalid decimal escape in unicode RegExp".into());
                        }
                        // Legacy octal escape starting with \0
                        let mut val = 0u32;
                        for _ in 0..2 {
                            if let Some(d) = self.peek().and_then(|c| c.to_digit(8)) {
                                val = val * 8 + d;
                                self.pos += 1;
                            } else {
                                break;
                            }
                        }
                        Ok((Node::Char(char::from_u32(val).unwrap_or('\0')), true))
                    } else {
                        Ok((Node::Char('\0'), true))
                    }
                }
                '1'..='9' => {
                    let mut digits = String::new();
                    digits.push(ch);
                    while self.peek().is_some_and(|c| c.is_ascii_digit()) {
                        digits.push(self.bump().unwrap());
                    }
                    let n = digits.parse::<u32>().unwrap_or(u32::MAX);
                    Ok((Node::DecimalEscape(n, digits), true))
                }
                'k' if self.peek() == Some('<') => {
                    let saved = self.pos;
                    self.pos += 1;
                    let mut name = String::new();
                    let mut closed = false;
                    while let Some(c) = self.bump() {
                        if c == '>' {
                            closed = true;
                            break;
                        }
                        name.push(c);
                    }
                    if closed && !name.is_empty() {
                        Ok((Node::NamedBackref(name), true))
                    } else {
                        self.pos = saved;
                        if self.is_unicode() {
                            Err("Invalid named backreference".into())
                        } else {
                            Ok((Node::Char('k'), true))
                        }
                    }
                }
                'p' | 'P' if self.is_unicode() => {
                    let item = self.parse_unicode_prop(ch == 'p')?;
                    Ok((Node::BuiltinClass(item), true))
                }
                'c' => {
                    if let Some(c) = self.peek().filter(|c| c.is_ascii_alphabetic()) {
                        self.pos += 1;
                        let code = (c as u32) % 32;
                        Ok((Node::Char(char::from_u32(code).unwrap_or('\0')), true))
                    } else if self.is_unicode() {
                        Err("Invalid control escape".into())
                    } else {
                        Ok((Node::Char('c'), true))
                    }
                }
                'x' => {
                    if let Some(code) = self.parse_hex(2) {
                        Ok((Node::Char(char::from_u32(code).unwrap_or('\u{FFFD}')), true))
                    } else if self.is_unicode() {
                        Err("Invalid hex escape in regular expression".into())
                    } else {
                        Ok((Node::Char('x'), true))
                    }
                }
                'u' => {
                    if let Some(c) = self.parse_unicode_escape()? {
                        Ok((Node::Char(c), true))
                    } else {
                        Ok((Node::Char('u'), true))
                    }
                }
                other => {
                    if self.is_unicode()
                        && !matches!(
                            other,
                            '^' | '$' | '\\' | '.' | '*' | '+' | '?' | '(' | ')' | '[' | ']' | '{' | '}' | '|' | '/'
                        )
                    {
                        return Err(format!("Invalid escape '\\{other}' in unicode RegExp"));
                    }
                    Ok((Node::Char(other), true))
                }
            }
        }

        fn parse_class_atom(&mut self) -> Result<ClassItem, String> {
            let ch = self.bump().ok_or_else(|| "Unterminated character class".to_owned())?;
            if ch != '\\' {
                return Ok(ClassItem::Single(ch));
            }
            let esc = self.bump().ok_or_else(|| "Unterminated character class".to_owned())?;
            match esc {
                'd' => Ok(ClassItem::Digit(true)),
                'D' => Ok(ClassItem::Digit(false)),
                'w' => Ok(ClassItem::Word(true)),
                'W' => Ok(ClassItem::Word(false)),
                's' => Ok(ClassItem::Space(true)),
                'S' => Ok(ClassItem::Space(false)),
                'b' => Ok(ClassItem::Single('\x08')), // Backspace inside [...]!
                'n' => Ok(ClassItem::Single('\n')),
                'r' => Ok(ClassItem::Single('\r')),
                't' => Ok(ClassItem::Single('\t')),
                'f' => Ok(ClassItem::Single('\x0C')),
                'v' => Ok(ClassItem::Single('\x0B')),
                '0' => {
                    if self.peek().is_some_and(|c| c.is_ascii_digit()) {
                        if self.is_unicode() {
                            return Err("Invalid escape in character class".into());
                        }
                        let mut val = 0u32;
                        for _ in 0..2 {
                            if let Some(d) = self.peek().and_then(|c| c.to_digit(8)) {
                                val = val * 8 + d;
                                self.pos += 1;
                            } else {
                                break;
                            }
                        }
                        Ok(ClassItem::Single(char::from_u32(val).unwrap_or('\0')))
                    } else {
                        Ok(ClassItem::Single('\0'))
                    }
                }
                'p' | 'P' if self.is_unicode() => self.parse_unicode_prop(esc == 'p'),
                'c' => {
                    if let Some(c) = self.peek().filter(|c| c.is_ascii_alphabetic()) {
                        self.pos += 1;
                        Ok(ClassItem::Single(char::from_u32((c as u32) % 32).unwrap_or('\0')))
                    } else if self.is_unicode() {
                        Err("Invalid control escape in character class".into())
                    } else {
                        Ok(ClassItem::Single('c'))
                    }
                }
                'x' => {
                    if let Some(code) = self.parse_hex(2) {
                        Ok(ClassItem::Single(char::from_u32(code).unwrap_or('\u{FFFD}')))
                    } else if self.is_unicode() {
                        Err("Invalid hex escape in character class".into())
                    } else {
                        Ok(ClassItem::Single('x'))
                    }
                }
                'u' => {
                    if let Some(c) = self.parse_unicode_escape()? {
                        Ok(ClassItem::Single(c))
                    } else {
                        Ok(ClassItem::Single('u'))
                    }
                }
                other => {
                    if self.is_unicode()
                        && !matches!(
                            other,
                            '^' | '$' | '\\' | '.' | '*' | '+' | '?' | '(' | ')' | '[' | ']' | '{' | '}' | '|' | '/' | '-'
                        )
                    {
                        return Err(format!("Invalid escape '\\{other}' in unicode character class"));
                    }
                    Ok(ClassItem::Single(other))
                }
            }
        }

        fn parse_char_class(&mut self) -> Result<CharClassData, String> {
            let negated = if self.peek() == Some('^') {
                self.pos += 1;
                true
            } else {
                false
            };
            let mut items = Vec::new();
            while let Some(ch) = self.peek() {
                if ch == ']' {
                    self.pos += 1;
                    return Ok(CharClassData { negated, items });
                }
                let first = self.parse_class_atom()?;
                if self.peek() == Some('-') && self.chars.get(self.pos + 1).copied() != Some(']') {
                    self.pos += 1; // consume '-'
                    let second = self.parse_class_atom()?;
                    match (first, second) {
                        (ClassItem::Single(lo), ClassItem::Single(hi)) => {
                            if lo > hi {
                                return Err("Range out of order in character class".into());
                            }
                            items.push(ClassItem::Range(lo, hi));
                        }
                        _ => {
                            if self.is_unicode() {
                                return Err("Invalid character class range".into());
                            }
                            items.push(first);
                            items.push(ClassItem::Single('-'));
                            items.push(second);
                        }
                    }
                } else {
                    items.push(first);
                }
            }
            Err("Unterminated character class".into())
        }
    }

    fn finalize_node(
        node: Node,
        total_caps: usize,
        group_names: &[Option<String>],
        flags: RegExpFlags,
    ) -> Result<Node, String> {
        match node {
            Node::Seq(xs) => {
                let mut out = Vec::with_capacity(xs.len());
                for x in xs {
                    out.push(finalize_node(x, total_caps, group_names, flags)?);
                }
                Ok(Node::Seq(out))
            }
            Node::Alt(xs) => {
                let mut out = Vec::with_capacity(xs.len());
                for x in xs {
                    out.push(finalize_node(x, total_caps, group_names, flags)?);
                }
                Ok(Node::Alt(out))
            }
            Node::Group { index, body } => Ok(Node::Group {
                index,
                body: Box::new(finalize_node(*body, total_caps, group_names, flags)?),
            }),
            Node::ModifierGroup {
                set_ic,
                set_ml,
                set_dot_all,
                body,
            } => Ok(Node::ModifierGroup {
                set_ic,
                set_ml,
                set_dot_all,
                body: Box::new(finalize_node(*body, total_caps, group_names, flags)?),
            }),
            Node::Lookaround {
                positive,
                lookbehind,
                body,
            } => Ok(Node::Lookaround {
                positive,
                lookbehind,
                body: Box::new(finalize_node(*body, total_caps, group_names, flags)?),
            }),
            Node::Repeat {
                body,
                min,
                max,
                greedy,
                first_cap,
                last_cap,
            } => Ok(Node::Repeat {
                body: Box::new(finalize_node(*body, total_caps, group_names, flags)?),
                min,
                max,
                greedy,
                first_cap,
                last_cap,
            }),
            Node::DecimalEscape(n, digits) => {
                if n >= 1 && (n as usize) <= total_caps {
                    Ok(Node::Backref(n as usize))
                } else if flags.unicode || flags.unicode_sets {
                    Err(format!("Invalid decimal escape '\\{digits}'"))
                } else {
                    // Legacy octal fallback in non-unicode mode
                    let bytes = digits.as_bytes();
                    let mut val = 0u32;
                    let mut consumed = 0usize;
                    for &b in bytes {
                        if (b'0'..=b'7').contains(&b) && val * 8 + (b - b'0') as u32 <= 255 {
                            val = val * 8 + (b - b'0') as u32;
                            consumed += 1;
                        } else {
                            break;
                        }
                    }
                    if consumed == 0 {
                        let mut seq: Vec<Node> = digits.chars().map(Node::Char).collect();
                        return Ok(if seq.len() == 1 { seq.pop().unwrap() } else { Node::Seq(seq) });
                    }
                    let mut seq = vec![Node::Char(char::from_u32(val).unwrap_or('\0'))];
                    for ch in digits[consumed..].chars() {
                        seq.push(Node::Char(ch));
                    }
                    Ok(if seq.len() == 1 { seq.pop().unwrap() } else { Node::Seq(seq) })
                }
            }
            Node::NamedBackref(name) => {
                if let Some(pos) = group_names.iter().position(|n| n.as_deref() == Some(name.as_str())) {
                    Ok(Node::Backref(pos + 1))
                } else {
                    Err(format!("Invalid named capture referenced '\\k<{name}>'"))
                }
            }
            other => Ok(other),
        }
    }

    #[derive(Clone, Debug)]
    enum RxInst {
        Char(char),
        Dot,
        Class(usize),
        BuiltinClass(ClassItem),
        AnchorStart,
        AnchorEnd,
        WordBoundary(bool),
        Backref(usize),
        SaveStart(usize),
        SaveEnd(usize),
        Split(usize, usize),
        Jump(usize),
        LoopInit(usize),
        LoopHead {
            slot: usize,
            min: usize,
            max: Option<usize>,
            greedy: bool,
            body_pc: usize,
            after_pc: usize,
        },
        LoopEnter {
            slot: usize,
            min: usize,
            first_cap: usize,
            last_cap: usize,
        },
        LoopTail {
            slot: usize,
            head_pc: usize,
        },
        Lookahead {
            positive: bool,
            sub_pc: usize,
            after_pc: usize,
        },
        Lookbehind {
            positive: bool,
            sub_pc: usize,
            after_pc: usize,
        },
        SetFlags {
            ic: bool,
            ml: bool,
            dot_all: bool,
        },
        Match,
    }

    #[derive(Clone, Copy, Debug)]
    enum FastPath {
        None,
        AnchoredPlusBuiltin(ClassItem),
        AnchoredPlusClass(usize),
    }

    #[derive(Clone, Copy, Debug)]
    struct LoopState {
        count: usize,
        start_pos: usize,
    }

    pub struct RxMatch {
        pub start: usize,
        pub end: usize,
        pub captures: Vec<Option<(usize, usize)>>,
    }

    pub struct CompiledRegex {
        pub flags: RegExpFlags,
        pub num_captures: usize,
        pub group_names: Vec<Option<String>>,
        code: Vec<RxInst>,
        classes: Vec<CharClassData>,
        num_loops: usize,
        fast_path: FastPath,
    }

    impl CompiledRegex {
        pub fn compile(pattern: &str, flags_str: &str) -> Result<Self, String> {
            let flags = RegExpFlags::parse(flags_str)?;
            let (ast, num_captures, group_names) = RxParser::new(pattern, flags).parse()?;
            let mut compiler = RxCompiler {
                code: Vec::new(),
                classes: Vec::new(),
                num_loops: 0,
            };
            let init_flags = (flags.ignore_case, flags.multiline, flags.dot_all);
            compiler.emit_node(&ast, init_flags);
            compiler.code.push(RxInst::Match);
            let fast_path = if num_captures == 0 && !flags.multiline {
                if let Node::Seq(ref xs) = ast {
                    if xs.len() == 3
                        && matches!(xs[0], Node::AnchorStart)
                        && matches!(xs[2], Node::AnchorEnd)
                    {
                        if let Node::Repeat {
                            min: 1,
                            max: None,
                            ref body,
                            ..
                        } = xs[1]
                        {
                            match body.as_ref() {
                                Node::BuiltinClass(item) => FastPath::AnchoredPlusBuiltin(*item),
                                Node::CharClass(_) if compiler.classes.len() == 1 => {
                                    FastPath::AnchoredPlusClass(0)
                                }
                                _ => FastPath::None,
                            }
                        } else {
                            FastPath::None
                        }
                    } else {
                        FastPath::None
                    }
                } else {
                    FastPath::None
                }
            } else {
                FastPath::None
            };
            Ok(Self {
                flags,
                num_captures,
                group_names,
                code: compiler.code,
                classes: compiler.classes,
                num_loops: compiler.num_loops,
                fast_path,
            })
        }

        pub fn has_named_groups(&self) -> bool {
            self.group_names.iter().any(|n| n.is_some())
        }

        pub fn find_from(
            &self,
            input: &InputText<'_>,
            start_pos: usize,
            sticky: bool,
        ) -> Option<RxMatch> {
            match self.fast_path {
                FastPath::AnchoredPlusBuiltin(item) => {
                    if start_pos != 0 || input.chars.is_empty() {
                        return None;
                    }
                    let ic = self.flags.ignore_case;
                    if input.chars.iter().all(|&c| match_class_item(item, c, ic)) {
                        return Some(RxMatch {
                            start: 0,
                            end: input.chars.len(),
                            captures: Vec::new(),
                        });
                    }
                    return None;
                }
                FastPath::AnchoredPlusClass(cid) => {
                    if start_pos != 0 || input.chars.is_empty() {
                        return None;
                    }
                    let ic = self.flags.ignore_case;
                    let cls = &self.classes[cid];
                    if input.chars.iter().all(|&c| cls.matches(c, ic)) {
                        return Some(RxMatch {
                            start: 0,
                            end: input.chars.len(),
                            captures: Vec::new(),
                        });
                    }
                    return None;
                }
                FastPath::None => {}
            }
            let mut steps = 0usize;
            let mut backtracks = 0usize;
            if sticky {
                return self.exec_at_with_steps(input, start_pos, &mut steps, &mut backtracks);
            }
            let len = input.chars.len();
            for pos in start_pos..=len {
                if steps >= MAX_BACKTRACK_STEPS || backtracks >= MAX_BACKTRACK_POPS {
                    return None;
                }
                if let Some(m) = self.exec_at_with_steps(input, pos, &mut steps, &mut backtracks) {
                    return Some(m);
                }
            }
            None
        }

        fn exec_at_with_steps(
            &self,
            input: &InputText<'_>,
            start_pos: usize,
            steps: &mut usize,
            backtracks: &mut usize,
        ) -> Option<RxMatch> {
            let init_caps = vec![None; self.num_captures];
            let init_flags = (
                self.flags.ignore_case,
                self.flags.multiline,
                self.flags.dot_all,
            );
            let (end_pos, caps) = self.run_vm(
                input,
                0,
                start_pos,
                None,
                init_caps,
                init_flags,
                steps,
                backtracks,
            )?;
            Some(RxMatch {
                start: start_pos,
                end: end_pos,
                captures: caps,
            })
        }

        fn run_vm(
            &self,
            input: &InputText<'_>,
            start_pc: usize,
            start_pos: usize,
            required_end: Option<usize>,
            mut caps: Vec<Option<(usize, usize)>>,
            init_flags: (bool, bool, bool),
            steps: &mut usize,
            backtracks: &mut usize,
        ) -> Option<(usize, Vec<Option<(usize, usize)>>)> {
            struct Frame {
                pc: usize,
                pos: usize,
                caps: Vec<Option<(usize, usize)>>,
                loops: Vec<LoopState>,
                ic: bool,
                ml: bool,
                dot_all: bool,
            }

            let chars = &input.chars;
            let len = chars.len();
            let mut ic = init_flags.0;
            let mut ml = init_flags.1;
            let mut dot_all = init_flags.2;

            let mut pc = start_pc;
            let mut pos = start_pos;
            let mut loops = vec![
                LoopState {
                    count: 0,
                    start_pos: usize::MAX,
                };
                self.num_loops
            ];
            let mut stack: Vec<Frame> = Vec::new();

            loop {
                *steps += 1;
                if *steps > MAX_BACKTRACK_STEPS {
                    return None;
                }

                let failed = match &self.code[pc] {
                    RxInst::Char(c) => {
                        if pos < len && chars_eq(chars[pos], *c, ic) {
                            pos += 1;
                            pc += 1;
                            false
                        } else {
                            true
                        }
                    }
                    RxInst::Dot => {
                        if pos < len && (dot_all || !is_line_terminator(chars[pos])) {
                            pos += 1;
                            pc += 1;
                            false
                        } else {
                            true
                        }
                    }
                    RxInst::Class(cid) => {
                        if pos < len && self.classes[*cid].matches(chars[pos], ic) {
                            pos += 1;
                            pc += 1;
                            false
                        } else {
                            true
                        }
                    }
                    RxInst::BuiltinClass(item) => {
                        if pos < len && match_class_item(*item, chars[pos], ic) {
                            pos += 1;
                            pc += 1;
                            false
                        } else {
                            true
                        }
                    }
                    RxInst::AnchorStart => {
                        if pos == 0 || (ml && pos > 0 && is_line_terminator(chars[pos - 1])) {
                            pc += 1;
                            false
                        } else {
                            true
                        }
                    }
                    RxInst::AnchorEnd => {
                        if pos == len || (ml && pos < len && is_line_terminator(chars[pos])) {
                            pc += 1;
                            false
                        } else {
                            true
                        }
                    }
                    RxInst::WordBoundary(negated) => {
                        let prev_w = pos > 0 && is_word_char(chars[pos - 1]);
                        let next_w = pos < len && is_word_char(chars[pos]);
                        let is_b = prev_w != next_w;
                        if is_b != *negated {
                            pc += 1;
                            false
                        } else {
                            true
                        }
                    }
                    RxInst::Backref(group_1based) => {
                        if let Some((cs, ce)) = caps[*group_1based - 1] {
                            let blen = ce - cs;
                            if pos + blen <= len {
                                let mut ok = true;
                                for i in 0..blen {
                                    if !chars_eq(chars[pos + i], chars[cs + i], ic) {
                                        ok = false;
                                        break;
                                    }
                                }
                                if ok {
                                    pos += blen;
                                    pc += 1;
                                    false
                                } else {
                                    true
                                }
                            } else {
                                true
                            }
                        } else {
                            // Unmatched capture matches empty string in JS!
                            pc += 1;
                            false
                        }
                    }
                    RxInst::SaveStart(g) => {
                        caps[*g] = Some((pos, pos));
                        pc += 1;
                        false
                    }
                    RxInst::SaveEnd(g) => {
                        if let Some((s, _)) = caps[*g] {
                            caps[*g] = Some((s, pos));
                        }
                        pc += 1;
                        false
                    }
                    RxInst::Split(first, second) => {
                        stack.push(Frame {
                            pc: *second,
                            pos,
                            caps: caps.clone(),
                            loops: loops.clone(),
                            ic,
                            ml,
                            dot_all,
                        });
                        pc = *first;
                        false
                    }
                    RxInst::Jump(target) => {
                        pc = *target;
                        false
                    }
                    RxInst::LoopInit(slot) => {
                        loops[*slot] = LoopState {
                            count: 0,
                            start_pos: usize::MAX,
                        };
                        pc += 1;
                        false
                    }
                    RxInst::LoopHead {
                        slot,
                        min,
                        max,
                        greedy,
                        body_pc,
                        after_pc,
                    } => {
                        let c = loops[*slot].count;
                        if c < *min {
                            pc = *body_pc;
                        } else if max.is_some_and(|m| c >= m) {
                            pc = *after_pc;
                        } else if *greedy {
                            stack.push(Frame {
                                pc: *after_pc,
                                pos,
                                caps: caps.clone(),
                                loops: loops.clone(),
                                ic,
                                ml,
                                dot_all,
                            });
                            pc = *body_pc;
                        } else {
                            stack.push(Frame {
                                pc: *body_pc,
                                pos,
                                caps: caps.clone(),
                                loops: loops.clone(),
                                ic,
                                ml,
                                dot_all,
                            });
                            pc = *after_pc;
                        }
                        false
                    }
                    RxInst::LoopEnter {
                        slot,
                        min,
                        first_cap,
                        last_cap,
                    } => {
                        let c = loops[*slot].count;
                        loops[*slot].count = c + 1;
                        loops[*slot].start_pos = if c < *min { usize::MAX } else { pos };
                        for slot_cap in &mut caps[*first_cap..*last_cap] {
                            *slot_cap = None;
                        }
                        pc += 1;
                        false
                    }
                    RxInst::LoopTail { slot, head_pc } => {
                        if loops[*slot].start_pos != usize::MAX && pos == loops[*slot].start_pos {
                            true
                        } else {
                            pc = *head_pc;
                            false
                        }
                    }
                    RxInst::Lookahead {
                        positive,
                        sub_pc,
                        after_pc,
                    } => {
                        let sub = self.run_vm(
                            input,
                            *sub_pc,
                            pos,
                            None,
                            caps.clone(),
                            (ic, ml, dot_all),
                            steps,
                            backtracks,
                        );
                        match (*positive, sub) {
                            (true, Some((_, new_caps))) => {
                                caps = new_caps;
                                pc = *after_pc;
                                false
                            }
                            (false, None) => {
                                pc = *after_pc;
                                false
                            }
                            _ => true,
                        }
                    }
                    RxInst::Lookbehind {
                        positive,
                        sub_pc,
                        after_pc,
                    } => {
                        let mut matched_caps = None;
                        for s_pos in 0..=pos {
                            if *steps >= MAX_BACKTRACK_STEPS || *backtracks >= MAX_BACKTRACK_POPS {
                                return None;
                            }
                            if let Some((_, new_caps)) = self.run_vm(
                                input,
                                *sub_pc,
                                s_pos,
                                Some(pos),
                                caps.clone(),
                                (ic, ml, dot_all),
                                steps,
                                backtracks,
                            ) {
                                matched_caps = Some(new_caps);
                                break;
                            }
                        }
                        match (*positive, matched_caps) {
                            (true, Some(new_caps)) => {
                                caps = new_caps;
                                pc = *after_pc;
                                false
                            }
                            (false, None) => {
                                pc = *after_pc;
                                false
                            }
                            _ => true,
                        }
                    }
                    RxInst::SetFlags {
                        ic: nic,
                        ml: nml,
                        dot_all: nda,
                    } => {
                        ic = *nic;
                        ml = *nml;
                        dot_all = *nda;
                        pc += 1;
                        false
                    }
                    RxInst::Match => {
                        if let Some(req) = required_end {
                            if pos != req {
                                true
                            } else {
                                return Some((pos, caps));
                            }
                        } else {
                            return Some((pos, caps));
                        }
                    }
                };

                if failed {
                    if let Some(frame) = stack.pop() {
                        *backtracks += 1;
                        if *backtracks > MAX_BACKTRACK_POPS {
                            return None;
                        }
                        pc = frame.pc;
                        pos = frame.pos;
                        caps = frame.caps;
                        loops = frame.loops;
                        ic = frame.ic;
                        ml = frame.ml;
                        dot_all = frame.dot_all;
                    } else {
                        return None;
                    }
                }
            }
        }
    }

    struct RxCompiler {
        code: Vec<RxInst>,
        classes: Vec<CharClassData>,
        num_loops: usize,
    }

    impl RxCompiler {
        fn emit_node(&mut self, node: &Node, cur_flags: (bool, bool, bool)) {
            match node {
                Node::Empty => {}
                Node::Seq(xs) => {
                    for x in xs {
                        self.emit_node(x, cur_flags);
                    }
                }
                Node::Alt(xs) => {
                    if xs.is_empty() {
                        return;
                    }
                    let mut end_jumps = Vec::with_capacity(xs.len());
                    for (i, branch) in xs.iter().enumerate() {
                        let is_last = i + 1 == xs.len();
                        if !is_last {
                            let split_idx = self.code.len();
                            self.code.push(RxInst::Split(split_idx + 1, 0));
                            self.emit_node(branch, cur_flags);
                            let j_end = self.code.len();
                            self.code.push(RxInst::Jump(0));
                            end_jumps.push(j_end);
                            let next_branch = self.code.len();
                            if let RxInst::Split(_, ref mut second) = self.code[split_idx] {
                                *second = next_branch;
                            }
                        } else {
                            self.emit_node(branch, cur_flags);
                        }
                    }
                    let after_pc = self.code.len();
                    for j in end_jumps {
                        self.code[j] = RxInst::Jump(after_pc);
                    }
                }
                Node::Char(c) => self.code.push(RxInst::Char(*c)),
                Node::Dot => self.code.push(RxInst::Dot),
                Node::AnchorStart => self.code.push(RxInst::AnchorStart),
                Node::AnchorEnd => self.code.push(RxInst::AnchorEnd),
                Node::WordBoundary(neg) => self.code.push(RxInst::WordBoundary(*neg)),
                Node::CharClass(cc) => {
                    let cid = self.classes.len();
                    self.classes.push(cc.clone());
                    self.code.push(RxInst::Class(cid));
                }
                Node::BuiltinClass(item) => self.code.push(RxInst::BuiltinClass(*item)),
                Node::Group { index, body } => {
                    if let Some(idx) = index {
                        let g = *idx - 1;
                        self.code.push(RxInst::SaveStart(g));
                        self.emit_node(body, cur_flags);
                        self.code.push(RxInst::SaveEnd(g));
                    } else {
                        self.emit_node(body, cur_flags);
                    }
                }
                Node::ModifierGroup {
                    set_ic,
                    set_ml,
                    set_dot_all,
                    body,
                } => {
                    let next_flags = (
                        set_ic.unwrap_or(cur_flags.0),
                        set_ml.unwrap_or(cur_flags.1),
                        set_dot_all.unwrap_or(cur_flags.2),
                    );
                    if next_flags != cur_flags {
                        self.code.push(RxInst::SetFlags {
                            ic: next_flags.0,
                            ml: next_flags.1,
                            dot_all: next_flags.2,
                        });
                        self.emit_node(body, next_flags);
                        self.code.push(RxInst::SetFlags {
                            ic: cur_flags.0,
                            ml: cur_flags.1,
                            dot_all: cur_flags.2,
                        });
                    } else {
                        self.emit_node(body, cur_flags);
                    }
                }
                Node::Backref(idx) => self.code.push(RxInst::Backref(*idx)),
                Node::Lookaround {
                    positive,
                    lookbehind,
                    body,
                } => {
                    let la_idx = self.code.len();
                    let sub_pc = la_idx + 1;
                    self.code.push(if *lookbehind {
                        RxInst::Lookbehind {
                            positive: *positive,
                            sub_pc,
                            after_pc: 0,
                        }
                    } else {
                        RxInst::Lookahead {
                            positive: *positive,
                            sub_pc,
                            after_pc: 0,
                        }
                    });
                    self.emit_node(body, cur_flags);
                    self.code.push(RxInst::Match);
                    let after_pc = self.code.len();
                    match &mut self.code[la_idx] {
                        RxInst::Lookahead { after_pc: ap, .. }
                        | RxInst::Lookbehind { after_pc: ap, .. } => *ap = after_pc,
                        _ => unreachable!(),
                    }
                }
                Node::Repeat {
                    body,
                    min,
                    max,
                    greedy,
                    first_cap,
                    last_cap,
                } => {
                    let slot = self.num_loops;
                    self.num_loops += 1;
                    self.code.push(RxInst::LoopInit(slot));
                    let head_pc = self.code.len();
                    let body_pc = head_pc + 1;
                    self.code.push(RxInst::LoopHead {
                        slot,
                        min: *min,
                        max: *max,
                        greedy: *greedy,
                        body_pc,
                        after_pc: 0,
                    });
                    self.code.push(RxInst::LoopEnter {
                        slot,
                        min: *min,
                        first_cap: *first_cap,
                        last_cap: *last_cap,
                    });
                    self.emit_node(body, cur_flags);
                    self.code.push(RxInst::LoopTail { slot, head_pc });
                    let after_pc = self.code.len();
                    if let RxInst::LoopHead {
                        after_pc: ref mut ap,
                        ..
                    } = self.code[head_pc]
                    {
                        *ap = after_pc;
                    }
                }
                Node::DecimalEscape(_, _) | Node::NamedBackref(_) => unreachable!(),
            }
        }
    }

    pub fn expand_substitution(
        repl: &str,
        input: &InputText<'_>,
        m_start: usize,
        m_end: usize,
        captures: &[Option<(usize, usize)>],
        group_names: &[Option<String>],
    ) -> String {
        if !repl.contains('$') {
            return repl.to_owned();
        }
        let matched = input.slice(m_start, m_end);
        let before = input.slice(0, m_start);
        let after = input.slice(m_end, input.chars.len());
        let has_named = group_names.iter().any(|n| n.is_some());
        let bytes = repl.as_bytes();
        let mut out = String::with_capacity(repl.len() + matched.len());
        let mut i = 0usize;
        while i < bytes.len() {
            if bytes[i] == b'$' && i + 1 < bytes.len() {
                match bytes[i + 1] {
                    b'$' => {
                        out.push('$');
                        i += 2;
                        continue;
                    }
                    b'&' => {
                        out.push_str(matched);
                        i += 2;
                        continue;
                    }
                    b'`' => {
                        out.push_str(before);
                        i += 2;
                        continue;
                    }
                    b'\'' => {
                        out.push_str(after);
                        i += 2;
                        continue;
                    }
                    b'0'..=b'9' if !captures.is_empty() => {
                        let d1 = (bytes[i + 1] - b'0') as usize;
                        if i + 2 < bytes.len() && bytes[i + 2].is_ascii_digit() {
                            let d2 = (bytes[i + 2] - b'0') as usize;
                            let nn = d1 * 10 + d2;
                            if nn >= 1 && nn <= captures.len() {
                                if let Some((cs, ce)) = captures[nn - 1] {
                                    out.push_str(input.slice(cs, ce));
                                }
                                i += 3;
                                continue;
                            }
                        }
                        if d1 >= 1 && d1 <= captures.len() {
                            if let Some((cs, ce)) = captures[d1 - 1] {
                                out.push_str(input.slice(cs, ce));
                            }
                            i += 2;
                            continue;
                        }
                    }
                    b'<' if has_named => {
                        if let Some(close_rel) = repl[i + 2..].find('>') {
                            let name = &repl[i + 2..i + 2 + close_rel];
                            if let Some(idx) =
                                group_names.iter().position(|n| n.as_deref() == Some(name))
                            {
                                if let Some((cs, ce)) = captures[idx] {
                                    out.push_str(input.slice(cs, ce));
                                }
                            }
                            i = i + 2 + close_rel + 1;
                            continue;
                        }
                    }
                    _ => {}
                }
            }
            let ch = repl[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
        out
    }
}

fn get_regexp_extra(vm: &mut Vm, this: Value, method: &str) -> Result<usize, Value> {
    if let Some(oid) = this.as_obj_id() {
        let obj = vm.heap.objects[oid as usize];
        if obj.kind == ObjKind::RegExp {
            return Ok(obj.extra as usize);
        }
    }
    Err(throw_error_kind(
        vm,
        "TypeError",
        format!("Method RegExp.prototype.{method} called on incompatible receiver"),
    ))
}

fn regexp_ctor_fn(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let first = args.first().copied().unwrap_or(Value::UNDEFINED);
    let second = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let (pat, flags_raw) = if let Some(oid) = first.as_obj_id() {
        let obj = vm.heap.objects[oid as usize];
        if obj.kind == ObjKind::RegExp {
            let p = vm.heap.regexps[obj.extra as usize].pattern.to_string();
            let f = if second.is_undefined() {
                vm.heap.regexps[obj.extra as usize].flags.to_string()
            } else {
                to_string_checked(vm, second)?
            };
            (p, f)
        } else {
            let p = to_string_checked(vm, first)?;
            let f = if second.is_undefined() {
                String::new()
            } else {
                to_string_checked(vm, second)?
            };
            (p, f)
        }
    } else {
        let p = if first.is_undefined() {
            String::new()
        } else {
            to_string_checked(vm, first)?
        };
        let f = if second.is_undefined() {
            String::new()
        } else {
            to_string_checked(vm, second)?
        };
        (p, f)
    };
    let compiled = regexp_engine::CompiledRegex::compile(&pat, &flags_raw)
        .map_err(|e| throw_error_kind(vm, "SyntaxError", e))?;
    let canonical_flags = compiled.flags.canonical();
    let rid = vm.heap.regexps.len() as u32;
    vm.heap.regexps.push(crate::heap::RegExpData {
        pattern: pat.into_boxed_str(),
        flags: canonical_flags.into_boxed_str(),
        last_index: 0,
    });
    Ok(Value::from_obj_id(vm.heap.alloc_obj(
        vm.heap.regexp_root_shape,
        ObjKind::RegExp,
        rid,
    )))
}

fn regexp_source_getter(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    if this.as_obj_id() == Some(vm.heap.regexp_proto) {
        return Ok(Value::from_str_id(vm.heap.alloc_str("(?:)")));
    }
    let ex = get_regexp_extra(vm, this, "source")?;
    let pat = vm.heap.regexps[ex].pattern.clone();
    let escaped = regexp_engine::escape_regexp_pattern(&pat);
    Ok(Value::from_str_id(vm.heap.alloc_string(escaped)))
}

fn regexp_flags_getter(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    if this.as_obj_id() == Some(vm.heap.regexp_proto) {
        return Ok(Value::from_str_id(0));
    }
    let ex = get_regexp_extra(vm, this, "flags")?;
    let raw = vm.heap.regexps[ex].flags.clone();
    let canonical = regexp_engine::RegExpFlags::parse(&raw)
        .map(|f| f.canonical())
        .unwrap_or_else(|_| raw.into_string());
    Ok(Value::from_str_id(vm.heap.alloc_string(canonical)))
}

fn regexp_flag_bool_getter(
    vm: &mut Vm,
    this: Value,
    flag: char,
    name: &str,
) -> Result<Value, Value> {
    if this.as_obj_id() == Some(vm.heap.regexp_proto) {
        return Ok(Value::UNDEFINED);
    }
    let ex = get_regexp_extra(vm, this, name)?;
    Ok(Value::from_bool(vm.heap.regexps[ex].flags.contains(flag)))
}

fn regexp_global_getter(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    regexp_flag_bool_getter(vm, this, 'g', "global")
}
fn regexp_ignore_case_getter(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    regexp_flag_bool_getter(vm, this, 'i', "ignoreCase")
}
fn regexp_multiline_getter(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    regexp_flag_bool_getter(vm, this, 'm', "multiline")
}
fn regexp_dot_all_getter(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    regexp_flag_bool_getter(vm, this, 's', "dotAll")
}
fn regexp_unicode_getter(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    regexp_flag_bool_getter(vm, this, 'u', "unicode")
}
fn regexp_unicode_sets_getter(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    regexp_flag_bool_getter(vm, this, 'v', "unicodeSets")
}
fn regexp_sticky_getter(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    regexp_flag_bool_getter(vm, this, 'y', "sticky")
}
fn regexp_has_indices_getter(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    regexp_flag_bool_getter(vm, this, 'd', "hasIndices")
}

fn regexp_last_index_getter(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(oid) = this.as_obj_id() else {
        return Ok(Value::UNDEFINED);
    };
    let obj = vm.heap.objects[oid as usize];
    if obj.kind != ObjKind::RegExp {
        return Ok(Value::UNDEFINED);
    }
    Ok(Value::from_number(vm.heap.regexps[obj.extra as usize].last_index as f64))
}

fn regexp_last_index_setter(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(oid) = this.as_obj_id() else {
        return Ok(Value::UNDEFINED);
    };
    let obj = vm.heap.objects[oid as usize];
    if obj.kind != ObjKind::RegExp {
        return Ok(Value::UNDEFINED);
    }
    let val = args.first().copied().unwrap_or(Value::UNDEFINED);
    let n = vm.to_number(val);
    let li = if n.is_nan() || n <= 0.0 {
        0usize
    } else if n.is_infinite() {
        usize::MAX
    } else {
        n.trunc() as usize
    };
    vm.heap.regexps[obj.extra as usize].last_index = li;
    Ok(Value::UNDEFINED)
}

fn regexp_to_string(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(oid) = this.as_obj_id() else {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "RegExp.prototype.toString requires that 'this' be an Object",
        ));
    };
    let obj = vm.heap.objects[oid as usize];
    if obj.kind == ObjKind::RegExp {
        let pat = vm.heap.regexps[obj.extra as usize].pattern.clone();
        let raw_flags = vm.heap.regexps[obj.extra as usize].flags.clone();
        let src = regexp_engine::escape_regexp_pattern(&pat);
        let flags = regexp_engine::RegExpFlags::parse(&raw_flags)
            .map(|f| f.canonical())
            .unwrap_or_else(|_| raw_flags.into_string());
        let out = format!("/{src}/{flags}");
        return Ok(Value::from_str_id(vm.heap.alloc_string(out)));
    }
    let src_v = get_prop_atom_checked(vm, oid, atoms::SOURCE)?;
    let src_s = to_string_checked(vm, src_v)?;
    let flg_v = get_prop_atom_checked(vm, oid, atoms::FLAGS)?;
    let flg_s = to_string_checked(vm, flg_v)?;
    let out = format!("/{src_s}/{flg_s}");
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn build_regexp_groups_obj(
    vm: &mut Vm,
    input: &regexp_engine::InputText<'_>,
    compiled: &regexp_engine::CompiledRegex,
    captures: &[Option<(usize, usize)>],
) -> Value {
    let null_shape = vm.heap.shapes.root_for_proto(INVALID_OBJ);
    let g_oid = vm.heap.alloc_obj(null_shape, ObjKind::Plain, NO_EXTRA);
    for (i, name_opt) in compiled.group_names.iter().enumerate() {
        if let Some(name) = name_opt {
            let atom = vm.interner.intern(name);
            let val = match captures[i] {
                Some((cs, ce)) => Value::from_str_id(vm.heap.alloc_str(input.slice(cs, ce))),
                None => Value::UNDEFINED,
            };
            vm.heap.set_own_prop(g_oid, atom, val);
        }
    }
    Value::from_obj_id(g_oid)
}

fn build_regexp_match_array(
    vm: &mut Vm,
    input: &regexp_engine::InputText<'_>,
    compiled: &regexp_engine::CompiledRegex,
    m: &regexp_engine::RxMatch,
) -> Value {
    let mut elems = Vec::with_capacity(1 + m.captures.len());
    elems.push(Value::from_str_id(vm.heap.alloc_str(input.slice(m.start, m.end))));
    for cap in &m.captures {
        match cap {
            Some((cs, ce)) => {
                elems.push(Value::from_str_id(vm.heap.alloc_str(input.slice(*cs, *ce))));
            }
            None => elems.push(Value::UNDEFINED),
        }
    }
    let arr_oid = vm.heap.alloc_array(elems);
    let a_index = vm.interner.intern("index");
    let a_input = vm.interner.intern("input");
    let a_groups = vm.interner.intern("groups");
    let input_val = Value::from_str_id(vm.heap.alloc_str(input.src));
    let groups_val = if compiled.has_named_groups() {
        build_regexp_groups_obj(vm, input, compiled, &m.captures)
    } else {
        Value::UNDEFINED
    };
    vm.heap.set_own_prop(arr_oid, a_index, Value::from_int(input.utf16_offsets[m.start] as i32));
    vm.heap.set_own_prop(arr_oid, a_input, input_val);
    vm.heap.set_own_prop(arr_oid, a_groups, groups_val);
    Value::from_obj_id(arr_oid)
}

fn regexp_exec_inner(
    vm: &mut Vm,
    ex: usize,
    input_str: &str,
) -> Result<Option<(regexp_engine::CompiledRegex, regexp_engine::RxMatch, usize)>, Value> {
    let pat = vm.heap.regexps[ex].pattern.clone();
    let flags_raw = vm.heap.regexps[ex].flags.clone();
    let compiled = regexp_engine::CompiledRegex::compile(&pat, &flags_raw)
        .map_err(|e| throw_error_kind(vm, "SyntaxError", e))?;
    let global = compiled.flags.global;
    let sticky = compiled.flags.sticky;
    let last_index = if global || sticky {
        vm.heap.regexps[ex].last_index
    } else {
        0
    };
    let input = regexp_engine::InputText::new(input_str);
    let Some(start_char_pos) = input.utf16_to_char_pos(last_index) else {
        if global || sticky {
            vm.heap.regexps[ex].last_index = 0;
        }
        return Ok(None);
    };
    match compiled.find_from(&input, start_char_pos, sticky) {
        Some(m) => {
            let end_u16 = input.utf16_offsets[m.end];
            if global || sticky {
                vm.heap.regexps[ex].last_index = end_u16;
            }
            Ok(Some((compiled, m, end_u16)))
        }
        None => {
            if global || sticky {
                vm.heap.regexps[ex].last_index = 0;
            }
            Ok(None)
        }
    }
}

fn regexp_exec(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let ex = get_regexp_extra(vm, this, "exec")?;
    let input_str = vm.val_to_rust_string(args.first().copied().unwrap_or(Value::UNDEFINED));
    match regexp_exec_inner(vm, ex, &input_str)? {
        Some((compiled, m, _)) => {
            let input = regexp_engine::InputText::new(&input_str);
            Ok(build_regexp_match_array(vm, &input, &compiled, &m))
        }
        None => Ok(Value::NULL),
    }
}

fn regexp_test(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let ex = get_regexp_extra(vm, this, "test")?;
    let input_str = to_string_checked(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    let matched = regexp_exec_inner(vm, ex, &input_str)?.is_some();
    Ok(Value::from_bool(matched))
}

fn regexp_sym_match(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if !this.is_obj() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "RegExp.prototype[Symbol.match] called on non-object",
        ));
    }
    let s = to_string_checked(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    let s_val = Value::from_str_id(vm.heap.alloc_string(s));
    str_match_inner(vm, s_val, &[this], false)
}

fn regexp_sym_match_all(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if !this.is_obj() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "RegExp.prototype[Symbol.matchAll] called on non-object",
        ));
    }
    let s = to_string_checked(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    let s_val = Value::from_str_id(vm.heap.alloc_string(s));
    str_match_all_inner(vm, s_val, &[this], false)
}

fn regexp_sym_replace(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if !this.is_obj() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "RegExp.prototype[Symbol.replace] called on non-object",
        ));
    }
    let s = to_string_checked(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    let s_val = Value::from_str_id(vm.heap.alloc_string(s));
    let repl = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    str_replace_impl(vm, s_val, &[this, repl], false, false)
}

fn regexp_sym_search(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if !this.is_obj() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "RegExp.prototype[Symbol.search] called on non-object",
        ));
    }
    let s = to_string_checked(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    let s_val = Value::from_str_id(vm.heap.alloc_string(s));
    str_search_inner(vm, s_val, &[this], false)
}

fn regexp_sym_split(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if !this.is_obj() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "RegExp.prototype[Symbol.split] called on non-object",
        ));
    }
    let s = to_string_checked(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    let s_val = Value::from_str_id(vm.heap.alloc_string(s));
    let limit = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    str_split_inner(vm, s_val, &[this, limit], false)
}

fn unwrap_symbol_this(vm: &mut Vm, this: Value, method: &str) -> Result<u32, Value> {
    if let Some(sid) = this.as_sym_id() {
        return Ok(sid);
    }
    if let Some(p) = unbox_primitive(vm, this) {
        if let Some(sid) = p.as_sym_id() {
            return Ok(sid);
        }
    }
    Err(throw_error_kind(
        vm,
        "TypeError",
        format!("Symbol.prototype.{method} requires that 'this' be a Symbol"),
    ))
}

fn symbol_ctor_fn(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    // Reject `new Symbol()` if caller passed a constructed instance inheriting `Symbol.prototype`
    if let Some(oid) = this.as_obj_id() {
        if vm.heap.get_proto(oid) == vm.heap.symbol_proto {
            return Err(throw_error_kind(vm, "TypeError", "Symbol is not a constructor"));
        }
    }
    let desc = match args.first().copied() {
        Some(v) if !v.is_undefined() => Some(to_string_checked(vm, v)?.into_boxed_str()),
        _ => None,
    };
    let id = vm.heap.symbols.len() as u32;
    vm.heap.symbols.push(desc);
    Ok(Value::from_sym_id(id))
}

fn symbol_for(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let key_str = to_string_checked(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    let key_val = Value::from_str_id(vm.heap.alloc_string(key_str.clone()));
    let reg_mid = get_or_init_internal_map(vm, STORE_SYM_REG);
    let rev_mid = get_or_init_internal_map(vm, STORE_SYM_REV);

    let kh = map_key_hash(&vm.heap, key_val);
    if let Some(&idx) = vm.heap.maps[reg_mid].index.get(&kh) {
        return Ok(vm.heap.maps[reg_mid].entries[idx].1);
    }
    let id = vm.heap.symbols.len() as u32;
    vm.heap.symbols.push(Some(key_str.into_boxed_str()));
    let sym_val = Value::from_sym_id(id);

    let r_idx = vm.heap.maps[reg_mid].entries.len();
    vm.heap.maps[reg_mid].entries.push((key_val, sym_val));
    vm.heap.maps[reg_mid].index.insert(kh, r_idx);
    vm.heap.maps[reg_mid].live_count += 1;

    let skh = map_key_hash(&vm.heap, sym_val);
    let rev_idx = vm.heap.maps[rev_mid].entries.len();
    vm.heap.maps[rev_mid].entries.push((sym_val, key_val));
    vm.heap.maps[rev_mid].index.insert(skh, rev_idx);
    vm.heap.maps[rev_mid].live_count += 1;

    Ok(sym_val)
}

fn symbol_key_for(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let sym = args.first().copied().unwrap_or(Value::UNDEFINED);
    if !sym.is_sym() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Symbol.keyFor requires a Symbol argument",
        ));
    }
    let rev_mid = get_or_init_internal_map(vm, STORE_SYM_REV);
    let skh = map_key_hash(&vm.heap, sym);
    if let Some(&idx) = vm.heap.maps[rev_mid].index.get(&skh) {
        return Ok(vm.heap.maps[rev_mid].entries[idx].1);
    }
    Ok(Value::UNDEFINED)
}

fn symbol_to_string(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let sid = unwrap_symbol_this(vm, this, "toString")?;
    let desc = vm.heap.symbols[sid as usize].as_deref().unwrap_or("");
    let out = format!("Symbol({desc})");
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn symbol_value_of(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let sid = unwrap_symbol_this(vm, this, "valueOf")?;
    Ok(Value::from_sym_id(sid))
}

fn symbol_description_getter(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let sid = unwrap_symbol_this(vm, this, "description")?;
    match vm.heap.symbols[sid as usize].as_deref() {
        Some(d) => {
            let owned = d.to_owned();
            Ok(Value::from_str_id(vm.heap.alloc_string(owned)))
        }
        None => Ok(Value::UNDEFINED),
    }
}

// ---------- Global Web / Convex Builtins (atob, btoa, URI, structuredClone) ----------

fn global_btoa(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    const B64_ENC: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let s = val_as_cow_str(vm, args.first().copied().unwrap_or(Value::UNDEFINED));
    let owned_bytes: Vec<u8>;
    let bytes: &[u8] = if s.is_ascii() {
        s.as_bytes()
    } else {
        let mut tmp = Vec::with_capacity(s.len());
        for ch in s.chars() {
            let cp = ch as u32;
            if cp > 0xFF {
                drop(s);
                let err = vm.heap.alloc_error(
                    "InvalidCharacterError",
                    "The string to be encoded contains characters outside of the Latin1 range.".into(),
                );
                return Err(Value::from_obj_id(err));
            }
            tmp.push(cp as u8);
        }
        owned_bytes = tmp;
        &owned_bytes
    };
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    let mut i = 0usize;
    while i + 3 <= bytes.len() {
        let n = ((bytes[i] as u32) << 16) | ((bytes[i + 1] as u32) << 8) | (bytes[i + 2] as u32);
        out.push(B64_ENC[((n >> 18) & 63) as usize] as char);
        out.push(B64_ENC[((n >> 12) & 63) as usize] as char);
        out.push(B64_ENC[((n >> 6) & 63) as usize] as char);
        out.push(B64_ENC[(n & 63) as usize] as char);
        i += 3;
    }
    match bytes.len() - i {
        1 => {
            let n = (bytes[i] as u32) << 16;
            out.push(B64_ENC[((n >> 18) & 63) as usize] as char);
            out.push(B64_ENC[((n >> 12) & 63) as usize] as char);
            out.push('=');
            out.push('=');
        }
        2 => {
            let n = ((bytes[i] as u32) << 16) | ((bytes[i + 1] as u32) << 8);
            out.push(B64_ENC[((n >> 18) & 63) as usize] as char);
            out.push(B64_ENC[((n >> 12) & 63) as usize] as char);
            out.push(B64_ENC[((n >> 6) & 63) as usize] as char);
            out.push('=');
        }
        _ => {}
    }
    drop(s);
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn global_atob(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    #[inline]
    fn b64_val(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }

    let s = val_as_cow_str(vm, args.first().copied().unwrap_or(Value::UNDEFINED));
    let mut clean: Vec<u8> = Vec::with_capacity(s.len());
    for b in s.bytes() {
        if matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0C) {
            continue;
        }
        clean.push(b);
    }
    drop(s);

    if clean.len() % 4 == 0 {
        if clean.ends_with(b"==") {
            clean.truncate(clean.len() - 2);
        } else if clean.ends_with(b"=") {
            clean.truncate(clean.len() - 1);
        }
    }
    if clean.len() % 4 == 1 {
        let err = vm.heap.alloc_error(
            "InvalidCharacterError",
            "The string to be decoded is not correctly encoded.".into(),
        );
        return Err(Value::from_obj_id(err));
    }

    let mut decoded: Vec<u8> = Vec::with_capacity((clean.len() * 3) / 4);
    let mut all_ascii = true;
    let mut i = 0usize;
    while i + 4 <= clean.len() {
        let (Some(a), Some(b), Some(c), Some(d)) = (
            b64_val(clean[i]),
            b64_val(clean[i + 1]),
            b64_val(clean[i + 2]),
            b64_val(clean[i + 3]),
        ) else {
            let err = vm.heap.alloc_error(
                "InvalidCharacterError",
                "The string to be decoded is not correctly encoded.".into(),
            );
            return Err(Value::from_obj_id(err));
        };
        let b0 = (a << 2) | (b >> 4);
        let b1 = (b << 4) | (c >> 2);
        let b2 = (c << 6) | d;
        if (b0 | b1 | b2) >= 0x80 {
            all_ascii = false;
        }
        decoded.push(b0);
        decoded.push(b1);
        decoded.push(b2);
        i += 4;
    }
    match clean.len() - i {
        2 => {
            let (Some(a), Some(b)) = (b64_val(clean[i]), b64_val(clean[i + 1])) else {
                let err = vm.heap.alloc_error(
                    "InvalidCharacterError",
                    "The string to be decoded is not correctly encoded.".into(),
                );
                return Err(Value::from_obj_id(err));
            };
            let b0 = (a << 2) | (b >> 4);
            if b0 >= 0x80 {
                all_ascii = false;
            }
            decoded.push(b0);
        }
        3 => {
            let (Some(a), Some(b), Some(c)) = (
                b64_val(clean[i]),
                b64_val(clean[i + 1]),
                b64_val(clean[i + 2]),
            ) else {
                let err = vm.heap.alloc_error(
                    "InvalidCharacterError",
                    "The string to be decoded is not correctly encoded.".into(),
                );
                return Err(Value::from_obj_id(err));
            };
            let b0 = (a << 2) | (b >> 4);
            let b1 = (b << 4) | (c >> 2);
            if (b0 | b1) >= 0x80 {
                all_ascii = false;
            }
            decoded.push(b0);
            decoded.push(b1);
        }
        _ => {}
    }

    let out = if all_ascii {
        // SAFETY: every byte is `< 0x80` (valid ASCII / UTF-8).
        unsafe { String::from_utf8_unchecked(decoded) }
    } else {
        let mut s_out = String::with_capacity(decoded.len() * 2);
        for b in decoded {
            s_out.push(char::from(b));
        }
        s_out
    };
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

#[inline]
fn is_uri_reserved_or_hash(b: u8) -> bool {
    matches!(b, b';' | b',' | b'/' | b'?' | b':' | b'@' | b'&' | b'=' | b'+' | b'$' | b'#')
}

fn global_encode_uri(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let s = val_as_cow_str(vm, args.first().copied().unwrap_or(Value::UNDEFINED));
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        let unescaped = b.is_ascii_alphanumeric()
            || matches!(b, b'-' | b'_' | b'.' | b'!' | b'~' | b'*' | b'\'' | b'(' | b')')
            || is_uri_reserved_or_hash(b);
        if unescaped {
            out.push(b as char);
        } else {
            out.push('%');
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0F) as usize] as char);
        }
    }
    drop(s);
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn decode_uri_impl(vm: &mut Vm, arg: Value, preserve_reserved: bool) -> Result<Value, Value> {
    #[inline]
    fn hex_val(b: u8) -> Option<u8> {
        match b {
            b'0'..=b'9' => Some(b - b'0'),
            b'a'..=b'f' => Some(b - b'a' + 10),
            b'A'..=b'F' => Some(b - b'A' + 10),
            _ => None,
        }
    }

    let s = val_as_cow_str(vm, arg);
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(bytes.len());
    let mut pending_utf8: Vec<u8> = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                drop(s);
                return Err(throw_error_kind(vm, "URIError", "URI malformed"));
            }
            let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) else {
                drop(s);
                return Err(throw_error_kind(vm, "URIError", "URI malformed"));
            };
            let byte = (hi << 4) | lo;
            if byte < 0x80 {
                if !pending_utf8.is_empty() {
                    match std::str::from_utf8(&pending_utf8) {
                        Ok(valid) => out.push_str(valid),
                        Err(_) => {
                            drop(s);
                            return Err(throw_error_kind(vm, "URIError", "URI malformed"));
                        }
                    }
                    pending_utf8.clear();
                }
                if preserve_reserved && is_uri_reserved_or_hash(byte) {
                    out.push('%');
                    out.push(bytes[i + 1] as char);
                    out.push(bytes[i + 2] as char);
                } else {
                    out.push(byte as char);
                }
            } else {
                pending_utf8.push(byte);
            }
            i += 3;
        } else {
            if !pending_utf8.is_empty() {
                match std::str::from_utf8(&pending_utf8) {
                    Ok(valid) => out.push_str(valid),
                    Err(_) => {
                        drop(s);
                        return Err(throw_error_kind(vm, "URIError", "URI malformed"));
                    }
                }
                pending_utf8.clear();
            }
            let ch = s[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    if !pending_utf8.is_empty() {
        match std::str::from_utf8(&pending_utf8) {
            Ok(valid) => out.push_str(valid),
            Err(_) => {
                drop(s);
                return Err(throw_error_kind(vm, "URIError", "URI malformed"));
            }
        }
    }
    drop(s);
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn global_decode_uri(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    decode_uri_impl(vm, args.first().copied().unwrap_or(Value::UNDEFINED), true)
}

fn global_encode_uri_component(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let s = val_as_cow_str(vm, args.first().copied().unwrap_or(Value::UNDEFINED));
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        let unescaped = b.is_ascii_alphanumeric()
            || matches!(b, b'-' | b'_' | b'.' | b'!' | b'~' | b'*' | b'\'' | b'(' | b')');
        if unescaped {
            out.push(b as char);
        } else {
            out.push('%');
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0F) as usize] as char);
        }
    }
    drop(s);
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn global_decode_uri_component(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    decode_uri_impl(vm, args.first().copied().unwrap_or(Value::UNDEFINED), false)
}

fn global_structured_clone(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let val = args.first().copied().unwrap_or(Value::UNDEFINED);
    let mut seen: FxHashMap<u32, Value> = FxHashMap::default();
    structured_clone_inner(vm, val, &mut seen, 0)
}

fn structured_clone_inner(
    vm: &mut Vm,
    val: Value,
    seen: &mut FxHashMap<u32, Value>,
    depth: usize,
) -> Result<Value, Value> {
    if depth > 256 {
        return Err(throw_error_kind(vm, "RangeError", "Maximum structuredClone depth exceeded"));
    }
    if val.is_sym() {
        let err = vm.heap.alloc_error("DataCloneError", "Symbol cannot be cloned".into());
        return Err(Value::from_obj_id(err));
    }
    let Some(oid) = val.as_obj_id() else {
        // Primitives (undefined, null, bool, int, f64, string) are immutable values.
        return Ok(val);
    };
    if let Some(&cloned) = seen.get(&oid) {
        return Ok(cloned);
    }
    let obj = vm.heap.objects[oid as usize];
    match obj.kind {
        ObjKind::Closure | ObjKind::NativeFn | ObjKind::BoundFn => {
            let err = vm.heap.alloc_error("DataCloneError", "Function could not be cloned".into());
            Err(Value::from_obj_id(err))
        }
        ObjKind::Promise => {
            let err = vm.heap.alloc_error("DataCloneError", "Promise could not be cloned".into());
            Err(Value::from_obj_id(err))
        }
        ObjKind::Date => {
            let ms = vm.heap.dates[obj.extra as usize];
            let did = vm.heap.dates.len() as u32;
            vm.heap.dates.push(ms);
            let new_oid = vm.heap.alloc_obj(vm.heap.date_root_shape, ObjKind::Date, did);
            let new_val = Value::from_obj_id(new_oid);
            seen.insert(oid, new_val);
            Ok(new_val)
        }
        ObjKind::RegExp => {
            let r = vm.heap.regexps[obj.extra as usize].clone();
            let rid = vm.heap.regexps.len() as u32;
            vm.heap.regexps.push(crate::heap::RegExpData {
                pattern: r.pattern,
                flags: r.flags,
                last_index: 0,
            });
            let new_oid = vm.heap.alloc_obj(vm.heap.regexp_root_shape, ObjKind::RegExp, rid);
            let new_val = Value::from_obj_id(new_oid);
            seen.insert(oid, new_val);
            Ok(new_val)
        }
        ObjKind::Error => {
            let e = vm.heap.errors[obj.extra as usize].clone();
            let new_oid = vm.heap.alloc_error_with_data(e, true);
            let new_val = Value::from_obj_id(new_oid);
            seen.insert(oid, new_val);
            Ok(new_val)
        }
        ObjKind::Array => {
            let elems = vm.heap.arrays[obj.extra as usize].clone();
            let prop_order = vm.heap.shapes.get(obj.shape).prop_order.clone();
            let new_oid = vm.heap.alloc_array(Vec::with_capacity(elems.len()));
            let new_aid = vm.heap.objects[new_oid as usize].extra as usize;
            let new_val = Value::from_obj_id(new_oid);
            seen.insert(oid, new_val);
            let mut cloned_elems = Vec::with_capacity(elems.len());
            for e in elems {
                cloned_elems.push(structured_clone_inner(vm, e, seen, depth + 1)?);
            }
            vm.heap.arrays[new_aid] = cloned_elems;
            vm.heap.sync_array_header(new_aid);
            for (slot, atom) in prop_order.into_iter().enumerate() {
                let v = vm.heap.get_slot(oid, slot as u16);
                let cv = structured_clone_inner(vm, v, seen, depth + 1)?;
                vm.heap.set_own_prop(new_oid, atom, cv);
            }
            Ok(new_val)
        }
        ObjKind::Map => {
            let entries: Vec<(Value, Value)> = vm.heap.maps[obj.extra as usize]
                .entries
                .iter()
                .copied()
                .filter(|&(k, _)| k != Value::EMPTY)
                .collect();
            let new_mid = vm.heap.maps.len() as u32;
            vm.heap.maps.push(MapData::default());
            let new_oid = vm.heap.alloc_obj(vm.heap.map_root_shape, ObjKind::Map, new_mid);
            let new_val = Value::from_obj_id(new_oid);
            seen.insert(oid, new_val);
            for (k, v) in entries {
                let ck = structured_clone_inner(vm, k, seen, depth + 1)?;
                let cv = structured_clone_inner(vm, v, seen, depth + 1)?;
                let kh = map_key_hash(&vm.heap, ck);
                let m = &mut vm.heap.maps[new_mid as usize];
                if let Some(&idx) = m.index.get(&kh) {
                    m.entries[idx].1 = cv;
                } else {
                    let idx = m.entries.len();
                    m.entries.push((ck, cv));
                    m.index.insert(kh, idx);
                    m.live_count += 1;
                }
            }
            Ok(new_val)
        }
        ObjKind::Set => {
            let items: Vec<Value> = vm.heap.sets[obj.extra as usize]
                .items
                .iter()
                .copied()
                .filter(|&v| v != Value::EMPTY)
                .collect();
            let new_sid = vm.heap.sets.len() as u32;
            vm.heap.sets.push(SetData::default());
            let new_oid = vm.heap.alloc_obj(vm.heap.set_root_shape, ObjKind::Set, new_sid);
            let new_val = Value::from_obj_id(new_oid);
            seen.insert(oid, new_val);
            for item in items {
                let ci = structured_clone_inner(vm, item, seen, depth + 1)?;
                let kh = map_key_hash(&vm.heap, ci);
                let s = &mut vm.heap.sets[new_sid as usize];
                if !s.index.contains_key(&kh) {
                    let idx = s.items.len();
                    s.items.push(ci);
                    s.index.insert(kh, idx);
                    s.live_count += 1;
                }
            }
            Ok(new_val)
        }
        _ => {
            let prop_order = vm.heap.shapes.get(obj.shape).prop_order.clone();
            let new_oid = vm.heap.alloc_plain_obj();
            let new_val = Value::from_obj_id(new_oid);
            seen.insert(oid, new_val);
            for (slot, atom) in prop_order.into_iter().enumerate() {
                let v = vm.heap.get_slot(oid, slot as u16);
                let cv = structured_clone_inner(vm, v, seen, depth + 1)?;
                vm.heap.set_own_prop(new_oid, atom, cv);
            }
            Ok(new_val)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vm::JitBackend;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn eval_str(src: &str) -> String {
        let mut vm = Vm::new();
        let val = vm.eval(src).unwrap_or_else(|e| panic!("eval failed: {e}"));
        vm.val_to_rust_string(val)
    }

    #[test]
    fn ascii_string_and_number_fast_paths() {
        assert_eq!(
            eval_str(r#"
                const a = (255).toString(16);
                const b = (0).toString(36);
                const c = (-2147483648).toString(2);
                const d = (12).toString(36).padStart(29, "x");
                const e = "ab".padEnd(7, "12");
                const f = "ab".padStart(40, "0");
                const g = "hello world".slice(1, -1);
                const h = "hello world".substring(5, 0);
                const i = "abcdef".charAt(2) + "|" + "abcdef".charCodeAt(2) + "|" + "abcdef".at(-1);
                const j = "banana".indexOf("na", 3) + "|" + "canal".lastIndexOf("a", 2);
                const u = "😀a".padStart(4, "★") + "|" + "😀a".slice(0, 1);
                [a, b, c, d.length, d.startsWith("xxxx"), e, f.length, g, h, i, j, u].join(",")
            "#),
            "ff,0,-10000000000000000000000000000000,29,true,ab12121,40,ello worl,hello,c|99|f,4|1,★★😀a|😀"
        );
    }

    #[test]
    fn es2025_array_object_string_number_math_builtins() {
        assert_eq!(
            eval_str(r#"
                const of1 = Array.of(7).join(":");
                const arr = [10, 20, 30, 20, 5];
                const fl = arr.findLast(x => x > 15);
                const fli = arr.findLastIndex(x => x > 15);
                const ts = arr.toSorted((a, b) => a - b).join("-");
                const tr = arr.toReversed().join("-");
                const w1 = arr.with(-1, 99).join("-");
                const orig = arr.join("-");
                let withErr = false;
                try { arr.with(99, 1); } catch (e) { withErr = e.name === "RangeError"; }
                const ks = [...[10, 20].keys()].join("-");
                const vs = [...[10, 20].values()].join("-");
                const es = [...[10, 20].entries()].map(p => p[0] + "=" + p[1]).join(",");

                const gopnObj = Object.getOwnPropertyNames({ a: 1, b: 2 }).join(",");
                const gopnArr = Object.getOwnPropertyNames([1, 2]).join(",");
                const grp = Object.groupBy([1, 2, 3, 4], x => (x % 2 === 0 ? "even" : "odd"));
                const grpOk = Object.getPrototypeOf(grp) === null
                    && grp.odd.join(",") === "1,3"
                    && grp.even.join(",") === "2,4";

                const cp = "😀A".codePointAt(0) + "|" + "😀A".codePointAt(1) + "|" + "😀A".codePointAt(2);
                const fcp = String.fromCodePoint(0x1F600, 65);

                const numOk = Number.MAX_VALUE > 1e308
                    && Number.MIN_VALUE > 0 && Number.MIN_VALUE < 1e-323
                    && Number.POSITIVE_INFINITY === Infinity
                    && Number.NEGATIVE_INFINITY === -Infinity;

                const mathOk = Math.abs(Math.exp(1) - Math.E) < 1e-12
                    && Math.cbrt(27) === 3
                    && Math.hypot(3, 4) === 5
                    && Math.hypot(Infinity, NaN) === Infinity
                    && Math.abs(Math.tan(0)) === 0
                    && Math.abs(Math.asin(1) - Math.PI / 2) < 1e-12
                    && Math.abs(Math.acos(1)) === 0
                    && Math.abs(Math.atan(1) - Math.PI / 4) < 1e-12
                    && Math.abs(Math.atan2(1, 1) - Math.PI / 4) < 1e-12
                    && Math.fround(1.5) === 1.5
                    && Math.sinh(0) === 0 && Math.cosh(0) === 1 && Math.tanh(0) === 0
                    && Math.abs(Math.LN2 - Math.log(2)) < 1e-12
                    && Math.abs(Math.LN10 - Math.log(10)) < 1e-12
                    && Math.abs(Math.LOG2E - Math.log2(Math.E)) < 1e-12
                    && Math.abs(Math.LOG10E - Math.log10(Math.E)) < 1e-12
                    && Math.abs(Math.SQRT2 - Math.sqrt(2)) < 1e-12
                    && Math.abs(Math.SQRT1_2 - Math.sqrt(0.5)) < 1e-12;

                [of1, fl, fli, ts, tr, w1, orig, withErr, ks, vs, es, gopnObj, gopnArr, grpOk, cp, fcp, numOk, mathOk].join(";")
            "#),
            "7;20;3;5-10-20-20-30;5-20-30-20-10;10-20-30-20-99;10-20-30-20-5;true;0-1;10-20;0=10,1=20;a,b;0,1,length;true;128512|56832|65;😀A;true;true"
        );
    }

    #[test]
    fn web_globals_base64_uri_and_structured_clone() {
        assert_eq!(
            eval_str(r#"
                const b64 = btoa("hello world!");
                const rt = atob("  " + b64 + "\n");
                let btoaErr = false;
                try { btoa("😀"); } catch (e) { btoaErr = e.name === "InvalidCharacterError"; }
                let atobErr = false;
                try { atob("abcde"); } catch (e) { atobErr = e.name === "InvalidCharacterError"; }

                const enc = encodeURIComponent("a b/c?é=😀&!");
                const dec = decodeURIComponent(enc);
                let uriErr = false;
                try { decodeURIComponent("%E0%A4%A"); } catch (e) { uriErr = e.name === "URIError"; }

                const src = {
                    n: 42,
                    arr: [1, { k: "v" }],
                    d: new Date(1700000000000),
                    m: new Map([["x", [1, 2]]]),
                    s: new Set(["p", "q"]),
                };
                src.self = src;
                const copy = structuredClone(src);
                copy.arr[1].k = "changed";
                copy.m.get("x").push(3);
                const cloneOk = copy !== src
                    && copy.self === copy
                    && src.arr[1].k === "v"
                    && copy.arr[1].k === "changed"
                    && copy.d.getTime() === 1700000000000 && copy.d !== src.d
                    && src.m.get("x").length === 2 && copy.m.get("x").length === 3
                    && copy.s.has("p") && copy.s.has("q") && copy.s !== src.s;
                let fnCloneErr = false;
                try { structuredClone(() => 1); } catch (e) { fnCloneErr = e.name === "DataCloneError"; }

                [b64, rt, btoaErr, atobErr, enc, dec, uriErr, cloneOk, fnCloneErr].join("|")
            "#),
            "aGVsbG8gd29ybGQh|hello world!|true|true|a%20b%2Fc%3F%C3%A9%3D%F0%9F%98%80%26!|a b/c?é=😀&!|true|true|true"
        );
    }

    static DIRECT_JIT_CALLS: AtomicUsize = AtomicUsize::new(0);

    extern "C" fn mock_jit_double(
        vm_ptr: *mut Vm,
        _this: u64,
        args: *const u64,
        argc: u32,
    ) -> u64 {
        let vm = unsafe { &*vm_ptr };
        assert!(vm.jit_depth >= 1, "jit_depth must be >= 1 inside direct JIT call");
        DIRECT_JIT_CALLS.fetch_add(1, Ordering::Relaxed);
        if argc == 0 {
            return Value::UNDEFINED.bits();
        }
        let v = Value::from_bits(unsafe { *args });
        Value::from_int(v.as_int().unwrap_or(0) * 2).bits()
    }

    extern "C" fn mock_jit_throw_on_3(
        vm_ptr: *mut Vm,
        _this: u64,
        args: *const u64,
        _argc: u32,
    ) -> u64 {
        let vm = unsafe { &mut *vm_ptr };
        assert!(vm.jit_depth >= 1, "jit_depth must be >= 1 inside direct JIT call");
        let v = Value::from_bits(unsafe { *args }).as_int().unwrap_or(0);
        if v == 3 {
            let err = vm.throw_range_error("boom-at-3");
            vm.pending_exception_bits = err.bits();
            return JIT_EXCEPTION_BITS;
        }
        Value::from_int(v + 10).bits()
    }

    struct MockJit {
        throw_mode: bool,
    }

    impl JitBackend for MockJit {
        fn compile_chunk(&mut self, vm: &Vm, chunk_idx: usize) -> Option<JitFn> {
            // Only compile arrow callbacks (chunk_idx > 0), not top-level script chunk 0.
            if chunk_idx == 0 || !vm.program.chunks[chunk_idx].upvalues.is_empty() {
                return None;
            }
            if self.throw_mode {
                Some(mock_jit_throw_on_3)
            } else {
                Some(mock_jit_double)
            }
        }
    }

    #[test]
    fn direct_jit_fast_path_warmup_and_exception() {
        DIRECT_JIT_CALLS.store(0, Ordering::Relaxed);
        let mut vm = Vm::new();
        vm.set_jit_backend(Box::new(MockJit { throw_mode: false }));
        // 5 elements: elem 0 warms interpreter, elem 1 compiles & runs JIT, elems 2..4 hit tight direct JIT loop!
        // Second call hits direct JIT loop from elem 0!
        let v = vm
            .eval(r#"
                const fn = (x) => x * 2;
                const r1 = [1, 2, 3, 4, 5].map(fn);
                const r2 = [6, 7, 8].map(fn);
                r1.concat(r2).join(",")
            "#)
            .unwrap();
        assert_eq!(vm.val_to_rust_string(v), "2,4,6,8,10,12,14,16");
        // Elem 1 (via call_closure JIT) + elems 2,3,4 (direct) + elems 0,1,2 of r2 (direct) = 7 JIT calls
        assert_eq!(DIRECT_JIT_CALLS.load(Ordering::Relaxed), 7);
        assert_eq!(vm.jit_depth, 0, "jit_depth must return to 0 after normal direct JIT calls");

        // Verify JIT_EXCEPTION_BITS propagates cleanly from the tight JIT loop
        let mut vm2 = Vm::new();
        vm2.set_jit_backend(Box::new(MockJit { throw_mode: true }));
        let v2 = vm2
            .eval(r#"
                let caught = "";
                try {
                    [1, 2, 3, 4].map((x) => x + 10);
                } catch (e) {
                    caught = e.name + ":" + e.message;
                }
                caught
            "#)
            .unwrap();
        assert_eq!(vm2.val_to_rust_string(v2), "RangeError:boom-at-3");
        assert_eq!(vm2.jit_depth, 0, "jit_depth must return to 0 after throwing direct JIT calls");
    }
}

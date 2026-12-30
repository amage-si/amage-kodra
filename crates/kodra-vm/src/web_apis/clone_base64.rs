//! WHATWG HTML `atob` / `btoa` (strict Latin-1 & forgiving-base64 with `DOMException`)
//! and HTML Structured Clone Algorithm (`structuredClone(value, options)` with `{ transfer }`).

use crate::builtins::{get_prop_attrs, set_prop_attrs, to_string_checked};
use crate::heap::{
    ArrayBufferData, DataViewData, MapData, ObjKind, SetData, TypedArrayData,
};
use crate::value::Value;
use crate::vm::Vm;
use crate::web_apis::crypto_api::try_clone_crypto_key;
use crate::web_apis::dom_exception::{
    alloc_dom_exception_with_frames, is_dom_exception, throw_dom_exception,
};
use crate::web_apis::{get_prop_str, replace_global_native_fn};
use kodra_ast::atoms;
use rustc_hash::{FxHashMap, FxHashSet};

/// Swap `atob`, `btoa`, and `structuredClone` function pointers in-place (ZERO new objects!).
pub(crate) fn install_clone_and_base64(vm: &mut Vm) {
    replace_global_native_fn(vm, "btoa", 1, web_btoa);
    replace_global_native_fn(vm, "atob", 1, web_atob);
    replace_global_native_fn(vm, "structuredClone", 1, web_structured_clone);
}

// ============================================================================
// WHATWG `btoa` & `atob`
// ============================================================================

fn web_btoa(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    const B64_ENC: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    if args.is_empty() {
        return Err(vm.throw_type_error("btoa requires 1 argument"));
    }
    let s = to_string_checked(vm, args[0])?;
    let owned_bytes: Vec<u8>;
    let bytes: &[u8] = if s.is_ascii() {
        s.as_bytes()
    } else {
        let mut tmp = Vec::with_capacity(s.len());
        for ch in s.chars() {
            let cp = ch as u32;
            if cp > 0xFF {
                return Err(throw_dom_exception(
                    vm,
                    "InvalidCharacterError",
                    "The string to be encoded contains characters outside of the Latin1 range.",
                ));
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
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn web_atob(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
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

    if args.is_empty() {
        return Err(vm.throw_type_error("atob requires 1 argument"));
    }
    let s = to_string_checked(vm, args[0])?;

    // WHATWG forgiving-base64 decode: remove ONLY ASCII whitespace (`\t`, `\n`, `\x0C`, `\r`, `' '`)
    let mut clean: Vec<u8> = Vec::with_capacity(s.len());
    for ch in s.chars() {
        let cp = ch as u32;
        if cp > 0x7F {
            return Err(throw_dom_exception(
                vm,
                "InvalidCharacterError",
                "The string to be decoded is not correctly encoded.",
            ));
        }
        let b = cp as u8;
        if matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0C) {
            continue;
        }
        clean.push(b);
    }

    if clean.len() % 4 == 0 {
        if clean.ends_with(b"==") {
            clean.truncate(clean.len() - 2);
        } else if clean.ends_with(b"=") {
            clean.truncate(clean.len() - 1);
        }
    }
    if clean.len() % 4 == 1 {
        return Err(throw_dom_exception(
            vm,
            "InvalidCharacterError",
            "The string to be decoded is not correctly encoded.",
        ));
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
            return Err(throw_dom_exception(
                vm,
                "InvalidCharacterError",
                "The string to be decoded is not correctly encoded.",
            ));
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
                return Err(throw_dom_exception(
                    vm,
                    "InvalidCharacterError",
                    "The string to be decoded is not correctly encoded.",
                ));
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
                return Err(throw_dom_exception(
                    vm,
                    "InvalidCharacterError",
                    "The string to be decoded is not correctly encoded.",
                ));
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

// ============================================================================
// HTML `structuredClone(value, options?)`
// ============================================================================

const MAX_CLONE_DEPTH: usize = 512;

fn web_structured_clone(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let val = args.first().copied().unwrap_or(Value::UNDEFINED);

    // 1. Validate optional `{ transfer }` list BEFORE mutating any buffer (atomic on error!)
    let mut transfer_list: Vec<u32> = Vec::new();
    let mut transfer_set: FxHashSet<u32> = FxHashSet::default();
    if let Some(opts) = args.get(1).copied() {
        if !opts.is_undefined() && !opts.is_null() {
            if !opts.is_obj() {
                return Err(vm.throw_type_error("structuredClone options must be an object"));
            }
            let transfer_val = get_prop_str(vm, opts, "transfer")?;
            if !transfer_val.is_undefined() {
                let items = vm.collect_strict_iterable(transfer_val)?;
                for item in items {
                    let Some(oid) = item.as_obj_id() else {
                        return Err(throw_dom_exception(
                            vm,
                            "DataCloneError",
                            "Value in transfer list is not transferable",
                        ));
                    };
                    let obj = vm.heap.objects[oid as usize];
                    if obj.kind != ObjKind::ArrayBuffer {
                        return Err(throw_dom_exception(
                            vm,
                            "DataCloneError",
                            "Only ArrayBuffer objects can be transferred",
                        ));
                    }
                    let ab = &vm.heap.array_buffers[obj.extra as usize];
                    if ab.shared {
                        return Err(throw_dom_exception(
                            vm,
                            "DataCloneError",
                            "SharedArrayBuffer cannot be transferred",
                        ));
                    }
                    if ab.detached {
                        return Err(throw_dom_exception(
                            vm,
                            "DataCloneError",
                            "Cannot transfer a detached ArrayBuffer",
                        ));
                    }
                    if !transfer_set.insert(oid) {
                        return Err(throw_dom_exception(
                            vm,
                            "DataCloneError",
                            "Duplicate object in transfer list",
                        ));
                    }
                    transfer_list.push(oid);
                }
            }
        }
    }

    // 2. Deep clone with cycle/sharing preservation
    let mut seen: FxHashMap<u32, Value> = FxHashMap::default();
    let result = clone_value(vm, val, &mut seen, &transfer_set, 0)?;

    // 3. Atomically detach all transferred ArrayBuffers after cloning succeeded
    for ab_oid in transfer_list {
        let extra = vm.heap.objects[ab_oid as usize].extra as usize;
        let old_len = vm.heap.array_buffers[extra].data.len();
        vm.heap.array_buffers[extra].data.clear();
        vm.heap.array_buffers[extra].data.shrink_to_fit();
        vm.heap.array_buffers[extra].detached = true;
        vm.heap.release_bytes(old_len);
        vm.heap.sync_typed_arrays_for_buffer(ab_oid);
    }

    Ok(result)
}

fn clone_value(
    vm: &mut Vm,
    val: Value,
    seen: &mut FxHashMap<u32, Value>,
    transfer_set: &FxHashSet<u32>,
    depth: usize,
) -> Result<Value, Value> {
    if depth > MAX_CLONE_DEPTH {
        return Err(vm.throw_range_error("Maximum structuredClone depth exceeded"));
    }
    if val == Value::EMPTY {
        return Ok(Value::EMPTY);
    }
    if val.is_sym() {
        return Err(throw_dom_exception(
            vm,
            "DataCloneError",
            "Symbol cannot be cloned",
        ));
    }
    let Some(oid) = val.as_obj_id() else {
        // Primitives (`undefined`, `null`, `boolean`, `number`, `string`, `BigInt`) are immutable.
        return Ok(val);
    };
    if let Some(&cloned) = seen.get(&oid) {
        return Ok(cloned);
    }

    let obj = vm.heap.objects[oid as usize];
    match obj.kind {
        ObjKind::Closure | ObjKind::NativeFn | ObjKind::BoundFn => Err(throw_dom_exception(
            vm,
            "DataCloneError",
            "Function could not be cloned",
        )),
        ObjKind::Promise => Err(throw_dom_exception(
            vm,
            "DataCloneError",
            "Promise could not be cloned",
        )),
        ObjKind::WeakMap => Err(throw_dom_exception(
            vm,
            "DataCloneError",
            "WeakMap could not be cloned",
        )),
        ObjKind::WeakSet => Err(throw_dom_exception(
            vm,
            "DataCloneError",
            "WeakSet could not be cloned",
        )),
        ObjKind::WeakRef => Err(throw_dom_exception(
            vm,
            "DataCloneError",
            "WeakRef could not be cloned",
        )),
        ObjKind::Proxy => Err(throw_dom_exception(
            vm,
            "DataCloneError",
            "Proxy could not be cloned",
        )),
        ObjKind::Generator | ObjKind::Iterator | ObjKind::ModuleNamespace => Err(
            throw_dom_exception(vm, "DataCloneError", "Object could not be cloned"),
        ),

        ObjKind::Date => {
            let ms = vm.heap.dates[obj.extra as usize];
            let new_oid = vm.heap.alloc_date(ms);
            let new_val = Value::from_obj_id(new_oid);
            seen.insert(oid, new_val);
            Ok(new_val)
        }

        ObjKind::RegExp => {
            let r = vm.heap.regexps[obj.extra as usize].clone();
            let new_oid = vm.heap.alloc_regexp(r.pattern, r.flags);
            let new_val = Value::from_obj_id(new_oid);
            seen.insert(oid, new_val);
            Ok(new_val)
        }

        ObjKind::ArrayBuffer => {
            let ab = &vm.heap.array_buffers[obj.extra as usize];
            if ab.detached {
                return Err(throw_dom_exception(
                    vm,
                    "DataCloneError",
                    "Cannot clone a detached ArrayBuffer",
                ));
            }
            let data = ab.data.clone();
            let max_byte_length = ab.max_byte_length;
            let shared = ab.shared;
            let byte_len = data.len();
            if !transfer_set.contains(&oid) {
                if vm.heap.would_exceed_memory_limit(byte_len) {
                    return Err(vm.throw_range_error(
                        "structuredClone ArrayBuffer allocation exceeds sandbox memory limit",
                    ));
                }
            }
            let new_oid = vm.heap.alloc_array_buffer(ArrayBufferData {
                data,
                max_byte_length,
                detached: false,
                shared,
                immutable: false,
            });
            let new_val = Value::from_obj_id(new_oid);
            seen.insert(oid, new_val);
            Ok(new_val)
        }

        ObjKind::TypedArray => {
            let ta = vm.heap.typed_arrays[obj.extra as usize];
            let buf_extra = vm.heap.objects[ta.buffer_oid as usize].extra as usize;
            if vm.heap.array_buffers[buf_extra].detached {
                return Err(throw_dom_exception(
                    vm,
                    "DataCloneError",
                    "Cannot clone a TypedArray backed by a detached ArrayBuffer",
                ));
            }
            let cloned_buf = clone_value(
                vm,
                Value::from_obj_id(ta.buffer_oid),
                seen,
                transfer_set,
                depth + 1,
            )?;
            let cloned_buf_oid = cloned_buf.as_obj_id().unwrap();
            let new_oid = vm.heap.alloc_typed_array(TypedArrayData {
                kind: ta.kind,
                buffer_oid: cloned_buf_oid,
                byte_offset: ta.byte_offset,
                byte_length: ta.byte_length,
            });
            let new_val = Value::from_obj_id(new_oid);
            seen.insert(oid, new_val);
            Ok(new_val)
        }

        ObjKind::DataView => {
            let dv = vm.heap.data_views[obj.extra as usize];
            let buf_extra = vm.heap.objects[dv.buffer_oid as usize].extra as usize;
            if vm.heap.array_buffers[buf_extra].detached {
                return Err(throw_dom_exception(
                    vm,
                    "DataCloneError",
                    "Cannot clone a DataView backed by a detached ArrayBuffer",
                ));
            }
            let cloned_buf = clone_value(
                vm,
                Value::from_obj_id(dv.buffer_oid),
                seen,
                transfer_set,
                depth + 1,
            )?;
            let cloned_buf_oid = cloned_buf.as_obj_id().unwrap();
            let new_oid = vm.heap.alloc_data_view(DataViewData {
                buffer_oid: cloned_buf_oid,
                byte_offset: dv.byte_offset,
                byte_length: dv.byte_length,
            });
            let new_val = Value::from_obj_id(new_oid);
            seen.insert(oid, new_val);
            Ok(new_val)
        }

        ObjKind::Error => clone_error_obj(vm, oid, seen, transfer_set, depth),

        ObjKind::Array => {
            let aid = obj.extra as usize;
            let elems = vm.heap.arrays[aid].clone();
            let sparse_len = vm.heap.array_sparse_lengths.get(&obj.extra).map(|&(l, _)| l);
            let prop_order = vm.heap.shapes.get(obj.shape).prop_order.clone();

            let new_oid = vm.heap.alloc_array(Vec::with_capacity(elems.len()));
            let new_aid = vm.heap.objects[new_oid as usize].extra;
            let new_val = Value::from_obj_id(new_oid);
            seen.insert(oid, new_val);

            let mut cloned_elems = Vec::with_capacity(elems.len());
            for e in elems {
                cloned_elems.push(clone_value(vm, e, seen, transfer_set, depth + 1)?);
            }
            vm.heap.arrays[new_aid as usize] = cloned_elems;
            vm.heap.sync_array_header(new_aid as usize);
            if let Some(slen) = sparse_len {
                vm.heap.array_sparse_lengths.insert(new_aid, (slen, new_oid));
                vm.has_sparse_arrays = 1;
            }
            clone_own_enumerable_props(vm, oid, new_oid, prop_order, seen, transfer_set, depth)?;
            Ok(new_val)
        }

        ObjKind::Map => {
            let entries: Vec<(Value, Value)> = vm.heap.maps[obj.extra as usize]
                .entries
                .iter()
                .copied()
                .filter(|&(k, _)| k != Value::EMPTY)
                .collect();
            let new_oid = vm.heap.alloc_map(MapData::default());
            let new_mid = vm.heap.objects[new_oid as usize].extra as usize;
            let new_val = Value::from_obj_id(new_oid);
            seen.insert(oid, new_val);

            for (k, v) in entries {
                let ck = clone_value(vm, k, seen, transfer_set, depth + 1)?;
                let cv = clone_value(vm, v, seen, transfer_set, depth + 1)?;
                crate::builtins::fast_map_set(vm, new_mid, ck, cv);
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
            let new_oid = vm.heap.alloc_set(SetData::default());
            let new_sid = vm.heap.objects[new_oid as usize].extra as usize;
            let new_val = Value::from_obj_id(new_oid);
            seen.insert(oid, new_val);

            for item in items {
                let ci = clone_value(vm, item, seen, transfer_set, depth + 1)?;
                crate::builtins::fast_set_add(vm, new_sid, ci);
            }
            Ok(new_val)
        }

        ObjKind::Plain => {
            // Support cloning `CryptoKey` per W3C Web Crypto §13
            if let Some(cloned_key) = try_clone_crypto_key(vm, oid) {
                seen.insert(oid, cloned_key);
                return Ok(cloned_key);
            }
            // Support cloning `Blob` / `File` per W3C File API & HTML StructuredSerializeInternal
            if let Some(cloned_blob) = crate::web_streams::try_clone_blob_or_file(vm, oid) {
                seen.insert(oid, cloned_blob);
                return Ok(cloned_blob);
            }
            // Support cloning boxed primitives (`new Boolean`, `new Number`, `new String`, `Object(1n)`)
            if let Some(prim) = crate::builtins::unbox_primitive(vm, Value::from_obj_id(oid)) {
                if prim.is_sym() {
                    return Err(throw_dom_exception(
                        vm,
                        "DataCloneError",
                        "Symbol object could not be cloned",
                    ));
                }
                let boxed = crate::builtins::box_primitive_obj(vm, prim)?;
                seen.insert(oid, boxed);
                return Ok(boxed);
            }
            let prop_order = vm.heap.shapes.get(obj.shape).prop_order.clone();
            let new_oid = vm.heap.alloc_plain_obj();
            let new_val = Value::from_obj_id(new_oid);
            seen.insert(oid, new_val);
            clone_own_enumerable_props(vm, oid, new_oid, prop_order, seen, transfer_set, depth)?;
            Ok(new_val)
        }
    }
}

fn clone_error_obj(
    vm: &mut Vm,
    oid: u32,
    seen: &mut FxHashMap<u32, Value>,
    transfer_set: &FxHashSet<u32>,
    depth: usize,
) -> Result<Value, Value> {
    let extra = vm.heap.objects[oid as usize].extra as usize;
    let ed = vm.heap.errors[extra].clone();

    if is_dom_exception(vm, oid) {
        let name = vm
            .heap
            .get_own_prop(oid, atoms::NAME)
            .and_then(Value::as_str_id)
            .map(|sid| vm.heap.str_ref(sid).to_owned())
            .unwrap_or_else(|| ed.name.to_string());
        let msg = vm
            .heap
            .get_own_prop(oid, atoms::MESSAGE)
            .and_then(Value::as_str_id)
            .map(|sid| vm.heap.str_ref(sid).to_owned())
            .unwrap_or_else(|| ed.message.to_string());
        let cloned = alloc_dom_exception_with_frames(
            vm,
            &name,
            &msg,
            ed.frames,
            ed.frames_truncated,
            ed.omitted_frames,
        );
        seen.insert(oid, cloned);
        return Ok(cloned);
    }

    let orig_proto = vm.heap.get_proto(oid);
    let own_name = vm.heap.get_own_prop(oid, atoms::NAME);
    let own_msg = vm.heap.get_own_prop(oid, atoms::MESSAGE);
    let a_stack = vm.interner.intern("stack");
    let own_stack = vm.heap.get_own_prop(oid, a_stack);
    let a_cause = vm.interner.intern("cause");
    let own_cause = vm.heap.get_own_prop(oid, a_cause);
    let a_errors = vm.interner.intern("errors");
    let own_errors = vm.heap.get_own_prop(oid, a_errors);

    let new_oid = vm.heap.alloc_error_with_data(ed, false);
    // Preserve exact built-in Error subclass prototype (`TypeError`, `AggregateError`, etc.)
    if orig_proto == vm.heap.type_error_proto
        || orig_proto == vm.heap.range_error_proto
        || orig_proto == vm.heap.reference_error_proto
        || orig_proto == vm.heap.syntax_error_proto
        || orig_proto == vm.heap.uri_error_proto
        || orig_proto == vm.heap.eval_error_proto
        || orig_proto == vm.heap.error_proto
        || vm
            .interner
            .lookup("AggregateError")
            .and_then(|a| vm.get_global(a))
            .and_then(Value::as_obj_id)
            .and_then(|c| vm.heap.get_own_prop(c, atoms::PROTOTYPE))
            .and_then(Value::as_obj_id)
            == Some(orig_proto)
    {
        vm.heap.set_proto(new_oid, orig_proto);
    }

    let new_val = Value::from_obj_id(new_oid);
    seen.insert(oid, new_val);

    if let Some(nv) = own_name {
        let s = to_string_checked(vm, nv)?;
        let sv = Value::from_str_id(vm.heap.alloc_string(s));
        vm.heap.set_own_prop(new_oid, atoms::NAME, sv);
        set_prop_attrs(vm, new_oid, atoms::NAME, true, false, true);
    }
    if let Some(mv) = own_msg {
        let s = to_string_checked(vm, mv)?;
        let sv = Value::from_str_id(vm.heap.alloc_string(s));
        vm.heap.set_own_prop(new_oid, atoms::MESSAGE, sv);
        set_prop_attrs(vm, new_oid, atoms::MESSAGE, true, false, true);
    }
    if let Some(sv) = own_stack {
        let s = to_string_checked(vm, sv)?;
        let v = Value::from_str_id(vm.heap.alloc_string(s));
        vm.heap.set_own_prop(new_oid, a_stack, v);
        set_prop_attrs(vm, new_oid, a_stack, true, false, true);
    }
    if let Some(cv) = own_cause {
        let cloned_cause = clone_value(vm, cv, seen, transfer_set, depth + 1)?;
        vm.heap.set_own_prop(new_oid, a_cause, cloned_cause);
        set_prop_attrs(vm, new_oid, a_cause, true, false, true);
    }
    if let Some(ev) = own_errors {
        let cloned_errors = clone_value(vm, ev, seen, transfer_set, depth + 1)?;
        vm.heap.set_own_prop(new_oid, a_errors, cloned_errors);
        set_prop_attrs(vm, new_oid, a_errors, true, false, true);
    }
    Ok(new_val)
}

fn clone_own_enumerable_props(
    vm: &mut Vm,
    src_oid: u32,
    dst_oid: u32,
    prop_order: std::sync::Arc<[kodra_ast::Atom]>,
    seen: &mut FxHashMap<u32, Value>,
    transfer_set: &FxHashSet<u32>,
    depth: usize,
) -> Result<(), Value> {
    let mut visited_atoms: FxHashSet<kodra_ast::Atom> = FxHashSet::default();
    let src_val = Value::from_obj_id(src_oid);

    for (slot, &atom) in prop_order.iter().enumerate() {
        let key_str = vm.interner.resolve(atom);
        if key_str.starts_with('\x01') {
            continue;
        }
        if let Some((_, enumerable, _)) = get_prop_attrs(vm, src_oid, atom) {
            if !enumerable {
                continue;
            }
        }
        visited_atoms.insert(atom);
        let v = if let Some(acc) = vm.heap.accessors.get(&(src_oid, atom)).cloned() {
            if let Some(getter) = acc.getter {
                vm.call_value(getter, src_val, &[])?
            } else {
                Value::UNDEFINED
            }
        } else {
            vm.heap.get_slot(src_oid, slot as u16)
        };
        let cv = clone_value(vm, v, seen, transfer_set, depth + 1)?;
        vm.heap.set_own_prop(dst_oid, atom, cv);
    }

    // Also clone own enumerable accessor-only properties defined via `Object.defineProperty`
    if !vm.heap.accessors.is_empty() {
        let own_accs: Vec<(kodra_ast::Atom, Option<Value>)> = vm
            .heap
            .accessors
            .iter()
            .filter_map(|(&(oid, atom), acc)| {
                if oid == src_oid && !visited_atoms.contains(&atom) {
                    Some((atom, acc.getter))
                } else {
                    None
                }
            })
            .collect();
        for (atom, getter) in own_accs {
            let key_str = vm.interner.resolve(atom);
            if key_str.starts_with('\x01') {
                continue;
            }
            if let Some((_, enumerable, _)) = get_prop_attrs(vm, src_oid, atom) {
                if !enumerable {
                    continue;
                }
            }
            let v = if let Some(g) = getter {
                vm.call_value(g, src_val, &[])?
            } else {
                Value::UNDEFINED
            };
            let cv = clone_value(vm, v, seen, transfer_set, depth + 1)?;
            vm.heap.set_own_prop(dst_oid, atom, cv);
        }
    }
    Ok(())
}

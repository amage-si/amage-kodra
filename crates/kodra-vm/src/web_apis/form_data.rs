//! WHATWG Fetch / XHR `FormData` implementation + multipart/urlencoded interop
//! for `Request` and `Response`.

use crate::builtins::{
    alloc_builtin_fn, def_accessor_atom, def_fn_named_len, is_callable, make_iter_result,
    proto_from_new_target, set_prop_attrs, sym_key_atom, to_string_checked, SYM_ITERATOR,
    SYM_TO_STRING_TAG,
};
use crate::heap::{ObjKind, NO_EXTRA};
use crate::shape::INVALID_OBJ;
use crate::value::Value;
use crate::vm::Vm;
use crate::web_apis::{finalize_lazy_prototype, is_valid_oid, register_global_ctor};
use kodra_ast::atoms;

const PROP_FD_ID: &str = "\x01fd:id";
const PROP_FD_ITER_ID: &str = "\x01fd:iter_id";

#[derive(Clone)]
pub(crate) enum FormDataValue {
    Text(String),
    File(Value),
}

#[derive(Clone, Default)]
pub(crate) struct FormDataStore {
    pub(crate) entries: Vec<(String, FormDataValue)>,
}

#[derive(Clone)]
pub(crate) struct FormDataIter {
    pub(crate) fd_id: usize,
    pub(crate) index: usize,
    pub(crate) mode: u8, // 0 = entries, 1 = keys, 2 = values
}

// ============================================================================
// Startup Installation (Lazy prototype!)
// ============================================================================

pub(crate) fn install_form_data(vm: &mut Vm) {
    let name = vm.interner.intern("FormData");
    let ctor = alloc_builtin_fn(vm, name, 0, form_data_ctor);
    vm.web_apis_state.form_data_ctor = ctor;
    def_accessor_atom(
        vm,
        ctor,
        atoms::PROTOTYPE,
        "prototype",
        Some(form_data_proto_getter),
        None,
    );
    register_global_ctor(vm, "FormData", ctor);
}

fn form_data_proto_getter(vm: &mut Vm, _this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_obj_id(ensure_form_data_proto(vm)))
}

pub(crate) fn ensure_form_data_proto(vm: &mut Vm) -> u32 {
    if is_valid_oid(vm.web_apis_state.form_data_proto) {
        return vm.web_apis_state.form_data_proto;
    }
    let proto = vm.heap.alloc_plain_obj();
    vm.web_apis_state.form_data_proto = proto;

    def_fn_named_len(vm, proto, "append", 2, fd_append);
    def_fn_named_len(vm, proto, "delete", 1, fd_delete);
    def_fn_named_len(vm, proto, "get", 1, fd_get);
    def_fn_named_len(vm, proto, "getAll", 1, fd_get_all);
    def_fn_named_len(vm, proto, "has", 1, fd_has);
    def_fn_named_len(vm, proto, "set", 2, fd_set);
    def_fn_named_len(vm, proto, "forEach", 1, fd_for_each);
    let entries_fn = def_fn_named_len(vm, proto, "entries", 0, fd_entries);
    def_fn_named_len(vm, proto, "keys", 0, fd_keys);
    def_fn_named_len(vm, proto, "values", 0, fd_values);

    let k_iter = sym_key_atom(vm, SYM_ITERATOR);
    vm.heap
        .set_own_prop(proto, k_iter, Value::from_obj_id(entries_fn));
    set_prop_attrs(vm, proto, k_iter, true, false, true);

    let k_tag = sym_key_atom(vm, SYM_TO_STRING_TAG);
    let tag_val = Value::from_str_id(vm.heap.alloc_str("FormData"));
    vm.heap.set_own_prop(proto, k_tag, tag_val);
    set_prop_attrs(vm, proto, k_tag, false, false, true);

    let ctor = vm.web_apis_state.form_data_ctor;
    finalize_lazy_prototype(vm, ctor, proto);
    proto
}

fn ensure_form_data_iter_proto(vm: &mut Vm) -> u32 {
    if is_valid_oid(vm.web_apis_state.form_data_iter_proto) {
        return vm.web_apis_state.form_data_iter_proto;
    }
    let proto = vm.heap.alloc_plain_obj();
    if vm.heap.iterator_proto != INVALID_OBJ {
        vm.heap.set_proto(proto, vm.heap.iterator_proto);
    }
    vm.heap.mark_as_proto(proto);
    vm.web_apis_state.form_data_iter_proto = proto;

    def_fn_named_len(vm, proto, "next", 0, fd_iter_next);
    let k_iter = sym_key_atom(vm, SYM_ITERATOR);
    let self_fn = alloc_builtin_fn(vm, k_iter, 0, fd_iter_self);
    vm.heap
        .set_own_prop(proto, k_iter, Value::from_obj_id(self_fn));
    set_prop_attrs(vm, proto, k_iter, true, false, true);

    let k_tag = sym_key_atom(vm, SYM_TO_STRING_TAG);
    let tag_val = Value::from_str_id(vm.heap.alloc_str("FormData Iterator"));
    vm.heap.set_own_prop(proto, k_tag, tag_val);
    set_prop_attrs(vm, proto, k_tag, false, false, true);
    proto
}

#[inline]
fn get_fd_id(vm: &Vm, val: Value) -> Option<usize> {
    let oid = val.as_obj_id()?;
    let atom = vm.interner.lookup(PROP_FD_ID)?;
    let id = vm.heap.get_own_prop(oid, atom)?.as_int()?;
    if id >= 0 && (id as usize) < vm.web_apis_state.form_datas.len() {
        Some(id as usize)
    } else {
        None
    }
}

pub(crate) fn is_form_data_obj(vm: &Vm, val: Value) -> bool {
    get_fd_id(vm, val).is_some()
}

fn require_fd_id(vm: &mut Vm, this: Value) -> Result<usize, Value> {
    get_fd_id(vm, this)
        .ok_or_else(|| vm.throw_type_error("Illegal invocation: receiver is not a FormData"))
}

fn alloc_form_data_with_entries(vm: &mut Vm, entries: Vec<(String, FormDataValue)>) -> Value {
    let proto = ensure_form_data_proto(vm);
    let shape = vm.heap.shapes.root_for_proto(proto);
    let oid = vm.heap.alloc_obj(shape, ObjKind::Plain, NO_EXTRA);
    let id = vm.web_apis_state.form_datas.len();
    vm.web_apis_state.form_datas.push(FormDataStore { entries });
    let k_id = vm.interner.intern(PROP_FD_ID);
    vm.heap.set_own_prop(oid, k_id, Value::from_int(id as i32));
    Value::from_obj_id(oid)
}

fn form_data_ctor(vm: &mut Vm, _this: Value, _args: &[Value]) -> Result<Value, Value> {
    if vm.current_new_target.is_undefined() {
        return Err(vm.throw_type_error(
            "Failed to construct 'FormData': Please use the 'new' operator",
        ));
    }
    let default_proto = ensure_form_data_proto(vm);
    let proto = proto_from_new_target(vm, default_proto)?;
    let shape = vm.heap.shapes.root_for_proto(proto);
    let oid = vm.heap.alloc_obj(shape, ObjKind::Plain, NO_EXTRA);
    let id = vm.web_apis_state.form_datas.len();
    vm.web_apis_state.form_datas.push(FormDataStore::default());
    let k_id = vm.interner.intern(PROP_FD_ID);
    vm.heap.set_own_prop(oid, k_id, Value::from_int(id as i32));
    Ok(Value::from_obj_id(oid))
}

fn coerce_entry_value(
    vm: &mut Vm,
    val: Value,
    filename_arg: Option<Value>,
) -> Result<FormDataValue, Value> {
    if let Some(file_val) = crate::web_streams::wrap_blob_as_form_data_file(vm, val, filename_arg)? {
        return Ok(FormDataValue::File(file_val));
    }
    if filename_arg.is_some_and(|v| !v.is_undefined()) {
        return Err(vm.throw_type_error(
            "FormData: filename argument is only allowed when value is a Blob or File",
        ));
    }
    Ok(FormDataValue::Text(to_string_checked(vm, val)?))
}

fn entry_value_to_js(vm: &mut Vm, val: &FormDataValue) -> Value {
    match val {
        FormDataValue::Text(s) => Value::from_str_id(vm.heap.alloc_str(s)),
        FormDataValue::File(v) => *v,
    }
}

fn fd_append(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let fd_id = require_fd_id(vm, this)?;
    if args.len() < 2 {
        return Err(vm.throw_type_error(
            "Failed to execute 'append' on 'FormData': 2 arguments required",
        ));
    }
    let name = to_string_checked(vm, args[0])?;
    let entry = coerce_entry_value(vm, args[1], args.get(2).copied())?;
    vm.web_apis_state.form_datas[fd_id]
        .entries
        .push((name, entry));
    Ok(Value::UNDEFINED)
}

fn fd_set(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let fd_id = require_fd_id(vm, this)?;
    if args.len() < 2 {
        return Err(vm.throw_type_error(
            "Failed to execute 'set' on 'FormData': 2 arguments required",
        ));
    }
    let name = to_string_checked(vm, args[0])?;
    let entry = coerce_entry_value(vm, args[1], args.get(2).copied())?;
    let entries = &mut vm.web_apis_state.form_datas[fd_id].entries;
    if let Some(first_idx) = entries.iter().position(|(k, _)| k == &name) {
        entries[first_idx].1 = entry;
        let mut i = first_idx + 1;
        while i < entries.len() {
            if entries[i].0 == name {
                entries.remove(i);
            } else {
                i += 1;
            }
        }
    } else {
        entries.push((name, entry));
    }
    Ok(Value::UNDEFINED)
}

fn fd_delete(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let fd_id = require_fd_id(vm, this)?;
    if args.is_empty() {
        return Err(vm.throw_type_error(
            "Failed to execute 'delete' on 'FormData': 1 argument required",
        ));
    }
    let name = to_string_checked(vm, args[0])?;
    vm.web_apis_state.form_datas[fd_id]
        .entries
        .retain(|(k, _)| k != &name);
    Ok(Value::UNDEFINED)
}

fn fd_get(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let fd_id = require_fd_id(vm, this)?;
    if args.is_empty() {
        return Err(vm.throw_type_error(
            "Failed to execute 'get' on 'FormData': 1 argument required",
        ));
    }
    let name = to_string_checked(vm, args[0])?;
    let found = vm.web_apis_state.form_datas[fd_id]
        .entries
        .iter()
        .find(|(k, _)| k == &name)
        .map(|(_, v)| v.clone());
    Ok(match found {
        Some(v) => entry_value_to_js(vm, &v),
        None => Value::NULL,
    })
}

fn fd_get_all(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let fd_id = require_fd_id(vm, this)?;
    if args.is_empty() {
        return Err(vm.throw_type_error(
            "Failed to execute 'getAll' on 'FormData': 1 argument required",
        ));
    }
    let name = to_string_checked(vm, args[0])?;
    let matches: Vec<FormDataValue> = vm.web_apis_state.form_datas[fd_id]
        .entries
        .iter()
        .filter(|(k, _)| k == &name)
        .map(|(_, v)| v.clone())
        .collect();
    let elems: Vec<Value> = matches.iter().map(|v| entry_value_to_js(vm, v)).collect();
    Ok(Value::from_obj_id(vm.heap.alloc_array(elems)))
}

fn fd_has(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let fd_id = require_fd_id(vm, this)?;
    if args.is_empty() {
        return Err(vm.throw_type_error(
            "Failed to execute 'has' on 'FormData': 1 argument required",
        ));
    }
    let name = to_string_checked(vm, args[0])?;
    let present = vm.web_apis_state.form_datas[fd_id]
        .entries
        .iter()
        .any(|(k, _)| k == &name);
    Ok(Value::from_bool(present))
}

fn fd_for_each(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let fd_id = require_fd_id(vm, this)?;
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    if !is_callable(vm, cb) {
        return Err(vm.throw_type_error("FormData.forEach: callback is not a function"));
    }
    let this_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let mut i = 0usize;
    while i < vm.web_apis_state.form_datas[fd_id].entries.len() {
        let (k, v) = vm.web_apis_state.form_datas[fd_id].entries[i].clone();
        let k_val = Value::from_str_id(vm.heap.alloc_string(k));
        let v_val = entry_value_to_js(vm, &v);
        vm.call_value(cb, this_arg, &[v_val, k_val, this])?;
        i += 1;
    }
    Ok(Value::UNDEFINED)
}

fn alloc_fd_iter(vm: &mut Vm, fd_id: usize, mode: u8) -> Value {
    let proto = ensure_form_data_iter_proto(vm);
    let shape = vm.heap.shapes.root_for_proto(proto);
    let oid = vm.heap.alloc_obj(shape, ObjKind::Plain, NO_EXTRA);
    let iter_id = vm.web_apis_state.form_data_iters.len();
    vm.web_apis_state.form_data_iters.push(FormDataIter {
        fd_id,
        index: 0,
        mode,
    });
    let k_id = vm.interner.intern(PROP_FD_ITER_ID);
    vm.heap
        .set_own_prop(oid, k_id, Value::from_int(iter_id as i32));
    Value::from_obj_id(oid)
}

fn fd_entries(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let fd_id = require_fd_id(vm, this)?;
    Ok(alloc_fd_iter(vm, fd_id, 0))
}

fn fd_keys(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let fd_id = require_fd_id(vm, this)?;
    Ok(alloc_fd_iter(vm, fd_id, 1))
}

fn fd_values(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let fd_id = require_fd_id(vm, this)?;
    Ok(alloc_fd_iter(vm, fd_id, 2))
}

fn fd_iter_self(_vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(this)
}

fn fd_iter_next(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(oid) = this.as_obj_id() else {
        return Err(vm.throw_type_error("Illegal invocation: not a FormData Iterator"));
    };
    let Some(atom) = vm.interner.lookup(PROP_FD_ITER_ID) else {
        return Err(vm.throw_type_error("Illegal invocation: not a FormData Iterator"));
    };
    let Some(iter_id) = vm
        .heap
        .get_own_prop(oid, atom)
        .and_then(Value::as_int)
        .map(|i| i as usize)
    else {
        return Err(vm.throw_type_error("Illegal invocation: not a FormData Iterator"));
    };
    let (fd_id, idx, mode) = {
        let it = &vm.web_apis_state.form_data_iters[iter_id];
        (it.fd_id, it.index, it.mode)
    };
    let item = vm.web_apis_state.form_datas[fd_id]
        .entries
        .get(idx)
        .cloned();
    match item {
        None => Ok(make_iter_result(vm, Value::UNDEFINED, true)),
        Some((k, v)) => {
            vm.web_apis_state.form_data_iters[iter_id].index = idx + 1;
            let res_val = match mode {
                1 => Value::from_str_id(vm.heap.alloc_string(k)),
                2 => entry_value_to_js(vm, &v),
                _ => {
                    let kv = Value::from_str_id(vm.heap.alloc_string(k));
                    let vv = entry_value_to_js(vm, &v);
                    Value::from_obj_id(vm.heap.alloc_array(vec![kv, vv]))
                }
            };
            Ok(make_iter_result(vm, res_val, false))
        }
    }
}

// ============================================================================
// RFC 7578 `multipart/form-data` & `application/x-www-form-urlencoded` Codec
// ============================================================================

fn escape_quoted_param(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\r' => out.push_str("%0D"),
            '\n' => out.push_str("%0A"),
            '"' => out.push_str("%22"),
            _ => out.push(ch),
        }
    }
    out
}

/// Serialize a `FormData` object as `multipart/form-data` for `Request`/`Response` body.
pub(crate) fn serialize_form_data_multipart(
    vm: &mut Vm,
    val: Value,
) -> Result<(Vec<u8>, String), Value> {
    let fd_id = require_fd_id(vm, val)?;
    let mut rnd = [0u8; 16];
    vm.fill_random_bytes(&mut rnd);
    let mut boundary = String::from("----KodraFormBoundary");
    for b in rnd {
        use std::fmt::Write;
        let _ = write!(&mut boundary, "{b:02x}");
    }

    let entries = vm.web_apis_state.form_datas[fd_id].entries.clone();
    let mut out = Vec::new();
    for (name, v) in entries {
        out.extend_from_slice(b"--");
        out.extend_from_slice(boundary.as_bytes());
        out.extend_from_slice(b"\r\nContent-Disposition: form-data; name=\"");
        out.extend_from_slice(escape_quoted_param(&name).as_bytes());
        match v {
            FormDataValue::Text(s) => {
                out.extend_from_slice(b"\"\r\n\r\n");
                out.extend_from_slice(s.as_bytes());
                out.extend_from_slice(b"\r\n");
            }
            FormDataValue::File(file_val) => {
                let (bytes, fname, mime) =
                    crate::web_streams::read_blob_bytes_and_meta(vm, file_val)
                        .unwrap_or_else(|| (Vec::new(), "blob".to_owned(), "application/octet-stream".to_owned()));
                let ct = if mime.is_empty() {
                    "application/octet-stream"
                } else {
                    mime.as_str()
                };
                out.extend_from_slice(b"\"; filename=\"");
                out.extend_from_slice(escape_quoted_param(&fname).as_bytes());
                out.extend_from_slice(b"\"\r\nContent-Type: ");
                out.extend_from_slice(ct.as_bytes());
                out.extend_from_slice(b"\r\n\r\n");
                out.extend_from_slice(&bytes);
                out.extend_from_slice(b"\r\n");
            }
        }
    }
    out.extend_from_slice(b"--");
    out.extend_from_slice(boundary.as_bytes());
    out.extend_from_slice(b"--\r\n");

    let content_type = format!("multipart/form-data; boundary={boundary}");
    Ok((out, content_type))
}

fn percent_decode_form(bytes: &[u8]) -> String {
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                let h = |b: u8| -> Option<u8> {
                    match b {
                        b'0'..=b'9' => Some(b - b'0'),
                        b'a'..=b'f' => Some(b - b'a' + 10),
                        b'A'..=b'F' => Some(b - b'A' + 10),
                        _ => None,
                    }
                };
                if let (Some(hi), Some(lo)) = (h(bytes[i + 1]), h(bytes[i + 2])) {
                    out.push((hi << 4) | lo);
                    i += 3;
                } else {
                    out.push(b'%');
                    i += 1;
                }
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn extract_header_param(header: &str, param_name: &str) -> Option<String> {
    let target = param_name.to_ascii_lowercase();
    for part in header.split(';').skip(1) {
        let p = part.trim();
        let Some((k, v)) = p.split_once('=') else {
            continue;
        };
        if k.trim().to_ascii_lowercase() == target {
            let v = v.trim();
            let unquoted = if v.len() >= 2 && v.starts_with('"') && v.ends_with('"') {
                &v[1..v.len() - 1]
            } else {
                v
            };
            return Some(unquoted.to_owned());
        }
    }
    None
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// Parse a `Request`/`Response` body into a `FormData` object per WHATWG Fetch §5.2.
pub(crate) fn parse_body_to_form_data(
    vm: &mut Vm,
    bytes: &[u8],
    content_type: &str,
) -> Result<Value, Value> {
    let mime = content_type
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();

    if mime == "application/x-www-form-urlencoded" {
        let mut entries = Vec::new();
        for pair in bytes.split(|&b| b == b'&') {
            if pair.is_empty() {
                continue;
            }
            let (k, v) = match pair.iter().position(|&b| b == b'=') {
                Some(eq) => (&pair[..eq], &pair[eq + 1..]),
                None => (pair, &[][..]),
            };
            entries.push((
                percent_decode_form(k),
                FormDataValue::Text(percent_decode_form(v)),
            ));
        }
        return Ok(alloc_form_data_with_entries(vm, entries));
    }

    if mime == "multipart/form-data" {
        let Some(boundary) = extract_header_param(content_type, "boundary") else {
            return Err(vm.throw_type_error("multipart/form-data missing boundary parameter"));
        };
        if boundary.is_empty() {
            return Err(vm.throw_type_error("multipart/form-data has empty boundary"));
        }
        let delim = format!("--{boundary}");
        let delim_b = delim.as_bytes();
        let mut entries = Vec::new();
        let mut pos = match find_subslice(bytes, delim_b) {
            Some(p) => p + delim_b.len(),
            None => return Err(vm.throw_type_error("Invalid multipart/form-data body")),
        };

        loop {
            if pos + 2 <= bytes.len() && &bytes[pos..pos + 2] == b"--" {
                break;
            }
            if pos + 2 <= bytes.len() && &bytes[pos..pos + 2] == b"\r\n" {
                pos += 2;
            } else if pos < bytes.len() && bytes[pos] == b'\n' {
                pos += 1;
            } else {
                break;
            }

            let next_delim_rel = find_subslice(&bytes[pos..], delim_b);
            let part_end = match next_delim_rel {
                Some(rel) => {
                    let mut end = pos + rel;
                    if end >= 2 && &bytes[end - 2..end] == b"\r\n" {
                        end -= 2;
                    } else if end >= 1 && bytes[end - 1] == b'\n' {
                        end -= 1;
                    }
                    end
                }
                None => break,
            };
            let next_pos = pos + next_delim_rel.unwrap() + delim_b.len();
            let part = &bytes[pos..part_end];

            let (hdr_bytes, body_bytes) = if let Some(sep) = find_subslice(part, b"\r\n\r\n") {
                (&part[..sep], &part[sep + 4..])
            } else if let Some(sep) = find_subslice(part, b"\n\n") {
                (&part[..sep], &part[sep + 2..])
            } else {
                pos = next_pos;
                continue;
            };

            let hdr_str = String::from_utf8_lossy(hdr_bytes);
            let mut disp: Option<&str> = None;
            let mut part_ct = String::new();
            for line in hdr_str.lines() {
                if let Some((hk, hv)) = line.split_once(':') {
                    let hkl = hk.trim().to_ascii_lowercase();
                    if hkl == "content-disposition" {
                        disp = Some(hv.trim());
                    } else if hkl == "content-type" {
                        part_ct = hv.trim().to_owned();
                    }
                }
            }
            if let Some(d) = disp {
                if let Some(field_name) = extract_header_param(d, "name") {
                    if let Some(filename) = extract_header_param(d, "filename") {
                        let ct = if part_ct.is_empty() {
                            "text/plain".to_owned()
                        } else {
                            part_ct
                        };
                        let file_val = crate::web_streams::alloc_file_from_bytes(
                            vm,
                            body_bytes.to_vec(),
                            filename,
                            ct,
                        );
                        entries.push((field_name, FormDataValue::File(file_val)));
                    } else {
                        let txt = String::from_utf8_lossy(body_bytes).into_owned();
                        entries.push((field_name, FormDataValue::Text(txt)));
                    }
                }
            }
            pos = next_pos;
        }
        return Ok(alloc_form_data_with_entries(vm, entries));
    }

    Err(vm.throw_type_error(
        "Could not parse content as FormData: unsupported or missing Content-Type",
    ))
}

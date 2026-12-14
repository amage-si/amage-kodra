//! ES2025 `ArrayBuffer`, `SharedArrayBuffer`, `TypedArray` (12 views), `DataView`,
//! `TextEncoder`, and `TextDecoder` runtime & builtins.

use crate::value::Value;
use crate::vm::Vm;

pub(crate) fn install_typed_array_builtins(_vm: &mut Vm) {}

pub(crate) fn typed_array_length(vm: &Vm, ta_oid: u32) -> usize {
    let extra = vm.heap.objects[ta_oid as usize].extra as usize;
    let ta = &vm.heap.typed_arrays[extra];
    let buf_extra = vm.heap.objects[ta.buffer_oid as usize].extra as usize;
    let buf = &vm.heap.array_buffers[buf_extra];
    if buf.detached {
        return 0;
    }
    let elem_size = ta.kind.element_size();
    match ta.byte_length {
        Some(bl) => {
            if ta.byte_offset + bl > buf.data.len() {
                0
            } else {
                bl / elem_size
            }
        }
        None => {
            if ta.byte_offset > buf.data.len() {
                0
            } else {
                (buf.data.len() - ta.byte_offset) / elem_size
            }
        }
    }
}

pub(crate) fn get_typed_array_elem(
    _vm: &mut Vm,
    _ta_oid: u32,
    _key: Value,
) -> Result<Option<Value>, Value> {
    Ok(None)
}

pub(crate) fn set_typed_array_elem(
    _vm: &mut Vm,
    _ta_oid: u32,
    _key: Value,
    _val: Value,
) -> Result<bool, Value> {
    Ok(false)
}

pub(crate) fn has_typed_array_elem(_vm: &Vm, _ta_oid: u32, _key: &str) -> bool {
    false
}

pub(crate) fn typed_array_own_index_keys(vm: &Vm, ta_oid: u32) -> Vec<String> {
    let len = typed_array_length(vm, ta_oid);
    (0..len).map(|i| i.to_string()).collect()
}

//! WHATWG Fetch, Streams & Abort APIs:
//! `AbortController`, `AbortSignal`, `Headers`, `Blob`, `File`, `Request`, `Response`,
//! `fetch` (routed through `HostFetch`), `ReadableStream`, `WritableStream`, `TransformStream`,
//! queuing strategies, and `queueMicrotask`.

use crate::value::Value;
use crate::vm::Vm;

/// Per-VM state for Fetch / Streams / Abort APIs (populated lazily to keep cold startup ~2 ms).
#[derive(Default)]
pub struct WebStreamsState {
    pub abort_controller_proto: u32,
    pub abort_signal_proto: u32,
    pub headers_proto: u32,
    pub blob_proto: u32,
    pub file_proto: u32,
    pub request_proto: u32,
    pub response_proto: u32,
    pub readable_stream_proto: u32,
    pub readable_reader_proto: u32,
    pub writable_stream_proto: u32,
    pub writable_writer_proto: u32,
    pub transform_stream_proto: u32,
}

pub(crate) fn install_web_streams_and_fetch(_vm: &mut Vm) {
    // Populated by Wave 4 Web Streams/Fetch agent (`feat/wave4-web-streams`).
}

pub(crate) fn trace_web_streams_roots(state: &WebStreamsState, mark_obj: &mut dyn FnMut(u32)) {
    for oid in [
        state.abort_controller_proto,
        state.abort_signal_proto,
        state.headers_proto,
        state.blob_proto,
        state.file_proto,
        state.request_proto,
        state.response_proto,
        state.readable_stream_proto,
        state.readable_reader_proto,
        state.writable_stream_proto,
        state.writable_writer_proto,
        state.transform_stream_proto,
    ] {
        if oid != 0 && oid != crate::shape::INVALID_OBJ {
            mark_obj(oid);
        }
    }
}

pub(crate) fn trace_web_streams_values(_state: &WebStreamsState, _mark_val: &mut dyn FnMut(Value)) {}

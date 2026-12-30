//! WHATWG Fetch, Streams & Abort APIs:
//! `AbortController`, `AbortSignal`, `Headers`, `Blob`, `File`, `Request`, `Response`,
//! `fetch` (routed through `HostFetch`), `ReadableStream`, `WritableStream`, `TransformStream`,
//! queuing strategies, and `queueMicrotask`.
//!
//! Designed with strictly lazy prototype initialization (~21 objects at VM startup) so cold
//! startup remains ~2.0 ms while every constructor, static method, `instanceof`, and `.prototype`
//! inspection works seamlessly on first access.

use crate::builtins::{
    self, alloc_builtin_fn, def_accessor, def_fn_named_len, is_callable, make_iter_result,
    set_prop_attrs, sym_key_atom, throw_error_kind, to_number_checked, to_string_checked,
    SYM_ASYNC_ITERATOR, SYM_ITERATOR, SYM_TO_STRING_TAG,
};
use crate::heap::{
    Accessor, ArrayBufferData, BoundFnData, NativeFnPtr, ObjKind, PromiseData, PromiseReaction,
    PromiseState, TypedArrayData, TypedArrayKind,
};
use crate::sandbox::FetchRequest;
use crate::shape::INVALID_OBJ;
use crate::typed_array::{resolve_data_view_raw, resolve_typed_array_raw};
use crate::value::Value;
use crate::vm::Vm;
use kodra_ast::atoms;
use std::collections::VecDeque;
use std::sync::Arc;

// ============================================================================
// Internal Property Keys (skipped by `for..in`, `Object.keys`, `JSON.stringify`)
// ============================================================================

const K_WS_ID: &str = "\x01ws_id";
const K_WS_KIND: &str = "\x01ws_kind";
const K_WS_OWNER: &str = "\x01ws_owner";
const K_AC_SIG: &str = "\x01ac_sig";
const K_REQ_HEADERS: &str = "\x01req_hdrs";
const K_REQ_SIGNAL: &str = "\x01req_sig";
const K_REQ_BODY: &str = "\x01req_body";
const K_RESP_HEADERS: &str = "\x01resp_hdrs";
const K_RESP_BODY: &str = "\x01resp_body";
const K_TS_READABLE: &str = "\x01ts_r";
const K_TS_WRITABLE: &str = "\x01ts_w";

const KIND_ABORT_CONTROLLER: i32 = 1;
const KIND_ABORT_SIGNAL: i32 = 2;
const KIND_HEADERS: i32 = 3;
const KIND_BLOB: i32 = 4;
const KIND_FILE: i32 = 5;
const KIND_REQUEST: i32 = 6;
const KIND_RESPONSE: i32 = 7;
const KIND_READABLE_STREAM: i32 = 8;
const KIND_READABLE_CONTROLLER: i32 = 9;
const KIND_READABLE_READER: i32 = 10;
const KIND_WRITABLE_STREAM: i32 = 11;
const KIND_WRITABLE_CONTROLLER: i32 = 12;
const KIND_WRITABLE_WRITER: i32 = 13;
const KIND_TRANSFORM_STREAM: i32 = 14;
const KIND_TRANSFORM_CONTROLLER: i32 = 15;
const KIND_HEADERS_ITER: i32 = 16;
const KIND_READABLE_ASYNC_ITER: i32 = 17;
const KIND_TEXT_ENCODER_STREAM: i32 = 18;
const KIND_TEXT_DECODER_STREAM: i32 = 19;
const KIND_COMPRESSION_STREAM: i32 = 20;
const KIND_DECOMPRESSION_STREAM: i32 = 21;

// ============================================================================
// Per-VM State & GC Tracing
// ============================================================================

/// Per-VM state for Fetch / Streams / Abort APIs (populated lazily to keep cold startup ~2 ms).
#[derive(Default, Clone)]
pub struct WebStreamsState {
    // Public shared-contract prototype OIDs (0 = not yet lazily initialized)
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
    pub text_encoder_stream_proto: u32,
    pub text_decoder_stream_proto: u32,
    pub compression_stream_proto: u32,
    pub decompression_stream_proto: u32,

    // Constructor OIDs (installed eagerly at startup: 16 ctors + 1 shared lazy getter)
    abort_controller_ctor: u32,
    abort_signal_ctor: u32,
    headers_ctor: u32,
    blob_ctor: u32,
    file_ctor: u32,
    request_ctor: u32,
    response_ctor: u32,
    readable_stream_ctor: u32,
    writable_stream_ctor: u32,
    transform_stream_ctor: u32,
    text_encoder_stream_ctor: u32,
    text_decoder_stream_ctor: u32,
    compression_stream_ctor: u32,
    decompression_stream_ctor: u32,
    byte_length_qs_ctor: u32,
    count_qs_ctor: u32,
    lazy_proto_getter_oid: u32,

    // Secondary lazy prototype & helper OIDs
    byte_length_qs_proto: u32,
    count_qs_proto: u32,
    readable_controller_proto: u32,
    writable_controller_proto: u32,
    transform_controller_proto: u32,
    headers_iter_proto: u32,
    readable_async_iter_proto: u32,
    microtask_runner_oid: u32,
    dummy_promise_oid: u32,
    dummy_promise_pid: u32,

    // Backing side tables (all default-empty -> 0 heap allocations at VM startup!)
    signals: Vec<AbortSignalData>,
    headers: Vec<HeadersData>,
    blobs: Vec<BlobData>,
    requests: Vec<RequestData>,
    responses: Vec<ResponseData>,
    readable_streams: Vec<ReadableStreamData>,
    writable_streams: Vec<WritableStreamData>,
    transform_states: Vec<TransformStateData>,
    tee_states: Vec<TeeStateData>,
    pipe_states: Vec<PipeStateData>,
    drain_states: Vec<DrainBytesState>,
    headers_iters: Vec<HeadersIterData>,
    readable_async_iters: Vec<ReadableAsyncIterData>,
    text_enc_streams: Vec<TextEncoderStreamData>,
    text_dec_streams: Vec<TextDecoderStreamData>,
    codec_streams: Vec<CodecStreamData>,
    next_timer_id: i32,
    cancelled_timers: Vec<i32>,
}

#[derive(Clone)]
struct AbortListener {
    callback: Value,
}

#[derive(Clone)]
struct AbortSignalData {
    self_oid: u32,
    aborted: bool,
    reason: Value,
    onabort: Value,
    listeners: Vec<AbortListener>,
    dependent_signals: Vec<u32>,
    timeout_deadline_ms: Option<f64>,
}

#[derive(Clone, Default)]
struct HeadersData {
    entries: Vec<(String, String)>,
}

#[derive(Clone)]
struct BlobData {
    bytes: Arc<Vec<u8>>,
    start: usize,
    end: usize,
    content_type: String,
    file_name: Option<String>,
    last_modified: Option<f64>,
}

impl BlobData {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        &self.bytes[self.start..self.end]
    }
}

#[derive(Clone)]
enum BodyStorage {
    None,
    Bytes(Arc<Vec<u8>>, usize, usize),
    Stream(Value),
}

#[derive(Clone)]
struct RequestData {
    url: String,
    method: String,
    body: BodyStorage,
    body_used: bool,
}

#[derive(Clone)]
struct ResponseData {
    status: u16,
    status_text: String,
    url: String,
    redirected: bool,
    resp_type: String,
    body: BodyStorage,
    body_used: bool,
}

#[derive(Clone, Copy)]
enum ReadableState {
    Readable,
    Closed,
    Errored(Value),
}

#[derive(Clone)]
struct ReadableStreamData {
    state: ReadableState,
    queue: VecDeque<(Value, f64)>,
    queue_total_size: f64,
    high_water_mark: f64,
    size_fn: Option<Value>,
    source_obj: Value,
    pull_fn: Option<Value>,
    cancel_fn: Option<Value>,
    started: bool,
    pulling: bool,
    pull_again: bool,
    close_requested: bool,
    pending_bytes: Option<(Arc<Vec<u8>>, usize, usize)>,
    locked_reader_oid: Option<u32>,
    reader_closed_promise_oid: Option<u32>,
    pending_reads: VecDeque<u32>,
    controller_oid: u32,
    disturbed: bool,
}

#[derive(Clone, Copy)]
enum WritableState {
    Writable,
    Closing,
    Closed,
    Errored(Value),
}

#[derive(Clone)]
struct WritableStreamData {
    state: WritableState,
    high_water_mark: f64,
    size_fn: Option<Value>,
    queue_total_size: f64,
    sink_obj: Value,
    write_fn: Option<Value>,
    close_fn: Option<Value>,
    abort_fn: Option<Value>,
    started: bool,
    locked_writer_oid: Option<u32>,
    writer_closed_promise_oid: Option<u32>,
    writer_ready_promise_oid: Option<u32>,
    controller_oid: u32,
}

#[derive(Clone)]
struct TransformStateData {
    transformer_obj: Value,
    transform_fn: Option<Value>,
    flush_fn: Option<Value>,
    readable_id: usize,
    writable_id: usize,
    controller_oid: u32,
    terminated: bool,
}

#[derive(Clone)]
struct TeeStateData {
    reader_val: Value,
    branch1_id: usize,
    branch2_id: usize,
    reading: bool,
    read_again: bool,
    canceled1: bool,
    canceled2: bool,
    reason1: Value,
    reason2: Value,
    cancel_promise_oid: u32,
    settled_cancel: bool,
}

#[derive(Clone)]
struct PipeStateData {
    reader_val: Value,
    writer_val: Value,
    prevent_close: bool,
    prevent_abort: bool,
    prevent_cancel: bool,
    signal_id: Option<usize>,
    done: bool,
    result_promise_oid: u32,
}

#[derive(Clone, Copy)]
enum DrainFormat {
    Text,
    Json,
    ArrayBuffer,
    Bytes,
    Blob,
    FormData,
    Fetch,
}

#[derive(Clone)]
struct DrainBytesState {
    reader_val: Value,
    chunks: Vec<u8>,
    format: DrainFormat,
    blob_content_type: String,
    result_promise_oid: u32,
    fetch_req_meta: Option<(String, String, Vec<(String, String)>, Option<usize>)>,
}

#[derive(Clone, Copy)]
enum HeadersIterKind {
    Entries,
    Keys,
    Values,
}

#[derive(Clone)]
struct HeadersIterData {
    items: Vec<(String, String)>,
    index: usize,
    kind: HeadersIterKind,
}

#[derive(Clone)]
struct ReadableAsyncIterData {
    reader_val: Value,
    prevent_cancel: bool,
    finished: bool,
}

#[derive(Clone)]
struct TextEncoderStreamData {
    pending_high_surrogate: Option<u16>,
    readable_id: usize,
}

#[derive(Clone)]
struct TextDecoderStreamData {
    decoder_val: Value,
    encoding: String,
    fatal: bool,
    ignore_bom: bool,
    readable_id: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CompressionFormat {
    Gzip,
    Deflate,
    DeflateRaw,
}

enum CodecHandle {
    EncGzip(flate2::write::GzEncoder<Vec<u8>>),
    EncDeflate(flate2::write::ZlibEncoder<Vec<u8>>),
    EncDeflateRaw(flate2::write::DeflateEncoder<Vec<u8>>),
    DecGzip(flate2::write::GzDecoder<Vec<u8>>),
    DecDeflate(flate2::write::ZlibDecoder<Vec<u8>>),
    DecDeflateRaw(flate2::write::DeflateDecoder<Vec<u8>>),
    Finished,
}

impl CodecHandle {
    fn new(format: CompressionFormat, compress: bool) -> Self {
        match (format, compress) {
            (CompressionFormat::Gzip, true) => {
                Self::EncGzip(flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default()))
            }
            (CompressionFormat::Deflate, true) => {
                Self::EncDeflate(flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default()))
            }
            (CompressionFormat::DeflateRaw, true) => {
                Self::EncDeflateRaw(flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default()))
            }
            (CompressionFormat::Gzip, false) => {
                Self::DecGzip(flate2::write::GzDecoder::new(Vec::new()))
            }
            (CompressionFormat::Deflate, false) => {
                Self::DecDeflate(flate2::write::ZlibDecoder::new(Vec::new()))
            }
            (CompressionFormat::DeflateRaw, false) => {
                Self::DecDeflateRaw(flate2::write::DeflateDecoder::new(Vec::new()))
            }
        }
    }
}

struct CodecStreamData {
    format: CompressionFormat,
    compress: bool,
    handle: CodecHandle,
    readable_id: usize,
}

impl Clone for CodecStreamData {
    fn clone(&self) -> Self {
        Self {
            format: self.format,
            compress: self.compress,
            handle: match self.handle {
                CodecHandle::Finished => CodecHandle::Finished,
                _ => CodecHandle::new(self.format, self.compress),
            },
            readable_id: self.readable_id,
        }
    }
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
        state.text_encoder_stream_proto,
        state.text_decoder_stream_proto,
        state.compression_stream_proto,
        state.decompression_stream_proto,
        state.abort_controller_ctor,
        state.abort_signal_ctor,
        state.headers_ctor,
        state.blob_ctor,
        state.file_ctor,
        state.request_ctor,
        state.response_ctor,
        state.readable_stream_ctor,
        state.writable_stream_ctor,
        state.transform_stream_ctor,
        state.text_encoder_stream_ctor,
        state.text_decoder_stream_ctor,
        state.compression_stream_ctor,
        state.decompression_stream_ctor,
        state.byte_length_qs_ctor,
        state.count_qs_ctor,
        state.lazy_proto_getter_oid,
        state.byte_length_qs_proto,
        state.count_qs_proto,
        state.readable_controller_proto,
        state.writable_controller_proto,
        state.transform_controller_proto,
        state.headers_iter_proto,
        state.readable_async_iter_proto,
        state.microtask_runner_oid,
        state.dummy_promise_oid,
    ] {
        if oid != 0 && oid != INVALID_OBJ {
            mark_obj(oid);
        }
    }
    for sig in &state.signals {
        if !sig.aborted && (!sig.listeners.is_empty() || !sig.dependent_signals.is_empty()) {
            if sig.self_oid != 0 && sig.self_oid != INVALID_OBJ {
                mark_obj(sig.self_oid);
            }
        }
    }
    for rs in &state.readable_streams {
        if !matches!(rs.state, ReadableState::Closed) {
            if rs.controller_oid != 0 && rs.controller_oid != INVALID_OBJ {
                mark_obj(rs.controller_oid);
            }
            if let Some(oid) = rs.locked_reader_oid {
                mark_obj(oid);
            }
            if let Some(oid) = rs.reader_closed_promise_oid {
                mark_obj(oid);
            }
            for &p in &rs.pending_reads {
                mark_obj(p);
            }
        }
    }
    for ws in &state.writable_streams {
        if !matches!(ws.state, WritableState::Closed) {
            if ws.controller_oid != 0 && ws.controller_oid != INVALID_OBJ {
                mark_obj(ws.controller_oid);
            }
            if let Some(oid) = ws.locked_writer_oid {
                mark_obj(oid);
            }
            if let Some(oid) = ws.writer_closed_promise_oid {
                mark_obj(oid);
            }
            if let Some(oid) = ws.writer_ready_promise_oid {
                mark_obj(oid);
            }
        }
    }
    for ts in &state.transform_states {
        if !ts.terminated && ts.controller_oid != 0 && ts.controller_oid != INVALID_OBJ {
            mark_obj(ts.controller_oid);
        }
    }
    for tee in &state.tee_states {
        if !tee.settled_cancel && tee.cancel_promise_oid != 0 {
            mark_obj(tee.cancel_promise_oid);
        }
    }
    for p in &state.pipe_states {
        if !p.done && p.result_promise_oid != 0 {
            mark_obj(p.result_promise_oid);
        }
    }
    for d in &state.drain_states {
        if d.result_promise_oid != 0 {
            mark_obj(d.result_promise_oid);
        }
    }
}

pub(crate) fn trace_web_streams_values(state: &WebStreamsState, mark_val: &mut dyn FnMut(Value)) {
    for sig in &state.signals {
        mark_val(sig.reason);
        mark_val(sig.onabort);
        for l in &sig.listeners {
            mark_val(l.callback);
        }
    }
    for req in &state.requests {
        if let BodyStorage::Stream(v) = req.body {
            mark_val(v);
        }
    }
    for resp in &state.responses {
        if let BodyStorage::Stream(v) = resp.body {
            mark_val(v);
        }
    }
    for rs in &state.readable_streams {
        if let ReadableState::Errored(e) = rs.state {
            mark_val(e);
        }
        for &(chunk, _) in &rs.queue {
            mark_val(chunk);
        }
        if let Some(f) = rs.size_fn {
            mark_val(f);
        }
        mark_val(rs.source_obj);
        if let Some(f) = rs.pull_fn {
            mark_val(f);
        }
        if let Some(f) = rs.cancel_fn {
            mark_val(f);
        }
    }
    for ws in &state.writable_streams {
        if let WritableState::Errored(e) = ws.state {
            mark_val(e);
        }
        if let Some(f) = ws.size_fn {
            mark_val(f);
        }
        mark_val(ws.sink_obj);
        if let Some(f) = ws.write_fn {
            mark_val(f);
        }
        if let Some(f) = ws.close_fn {
            mark_val(f);
        }
        if let Some(f) = ws.abort_fn {
            mark_val(f);
        }
    }
    for ts in &state.transform_states {
        if !ts.terminated {
            mark_val(ts.transformer_obj);
            if let Some(f) = ts.transform_fn {
                mark_val(f);
            }
            if let Some(f) = ts.flush_fn {
                mark_val(f);
            }
        }
    }
    for tee in &state.tee_states {
        if !(tee.canceled1 && tee.canceled2) {
            mark_val(tee.reader_val);
            mark_val(tee.reason1);
            mark_val(tee.reason2);
        }
    }
    for p in &state.pipe_states {
        if !p.done {
            mark_val(p.reader_val);
            mark_val(p.writer_val);
        }
    }
    for d in &state.drain_states {
        if d.result_promise_oid != 0 {
            mark_val(d.reader_val);
        }
    }
    for it in &state.readable_async_iters {
        if !it.finished {
            mark_val(it.reader_val);
        }
    }
    for td in &state.text_dec_streams {
        mark_val(td.decoder_val);
    }
}

// ============================================================================
// Startup Installation (Strictly ~21 objects -> zero cold-startup regression!)
// ============================================================================

fn install_lazy_ctor(
    vm: &mut Vm,
    global_obj: u32,
    lazy_getter: u32,
    name: &str,
    arity: i32,
    ctor: NativeFnPtr,
) -> u32 {
    let atom = vm.interner.intern(name);
    let oid = alloc_builtin_fn(vm, atom, arity, ctor);
    vm.heap.insert_accessor(
        oid,
        atoms::PROTOTYPE,
        Accessor {
            getter: Some(Value::from_obj_id(lazy_getter)),
            setter: None,
        },
    );
    set_prop_attrs(vm, oid, atoms::PROTOTYPE, false, false, false);
    let val = Value::from_obj_id(oid);
    vm.set_global(atom, val);
    vm.heap.set_own_prop(global_obj, atom, val);
    set_prop_attrs(vm, global_obj, atom, true, false, true);
    oid
}

pub(crate) fn install_web_streams_and_fetch(vm: &mut Vm) {
    let global_obj = vm.global_obj;

    // 1. Standalone globals: `queueMicrotask` & `fetch` (2 objects)
    builtins::def_global_fn_named_len(vm, global_obj, "queueMicrotask", 1, global_queue_microtask);
    builtins::def_global_fn_named_len(vm, global_obj, "fetch", 1, global_fetch);

    // 2. Single shared lazy `.prototype` getter reused across all 12 constructors (1 object!)
    let g_atom = vm.interner.intern("get prototype");
    let lazy_getter = alloc_builtin_fn(vm, g_atom, 0, lazy_proto_getter);
    vm.web_streams_state.lazy_proto_getter_oid = lazy_getter;

    // 3. 12 lazy constructors (12 objects)
    let ac = install_lazy_ctor(vm, global_obj, lazy_getter, "AbortController", 0, abort_controller_ctor);
    let asig = install_lazy_ctor(vm, global_obj, lazy_getter, "AbortSignal", 0, abort_signal_ctor);
    let hdrs = install_lazy_ctor(vm, global_obj, lazy_getter, "Headers", 0, headers_ctor);
    let blob = install_lazy_ctor(vm, global_obj, lazy_getter, "Blob", 0, blob_ctor);
    let file = install_lazy_ctor(vm, global_obj, lazy_getter, "File", 2, file_ctor);
    let req = install_lazy_ctor(vm, global_obj, lazy_getter, "Request", 1, request_ctor);
    let resp = install_lazy_ctor(vm, global_obj, lazy_getter, "Response", 0, response_ctor);
    let rs = install_lazy_ctor(vm, global_obj, lazy_getter, "ReadableStream", 0, readable_stream_ctor);
    let ws = install_lazy_ctor(vm, global_obj, lazy_getter, "WritableStream", 0, writable_stream_ctor);
    let ts = install_lazy_ctor(vm, global_obj, lazy_getter, "TransformStream", 0, transform_stream_ctor);
    let tes = install_lazy_ctor(
        vm,
        global_obj,
        lazy_getter,
        "TextEncoderStream",
        0,
        text_encoder_stream_ctor,
    );
    let tds = install_lazy_ctor(
        vm,
        global_obj,
        lazy_getter,
        "TextDecoderStream",
        0,
        text_decoder_stream_ctor,
    );
    let cs = install_lazy_ctor(
        vm,
        global_obj,
        lazy_getter,
        "CompressionStream",
        1,
        compression_stream_ctor,
    );
    let dcs = install_lazy_ctor(
        vm,
        global_obj,
        lazy_getter,
        "DecompressionStream",
        1,
        decompression_stream_ctor,
    );
    let blqs = install_lazy_ctor(
        vm,
        global_obj,
        lazy_getter,
        "ByteLengthQueuingStrategy",
        1,
        byte_length_qs_ctor,
    );
    let cqs = install_lazy_ctor(
        vm,
        global_obj,
        lazy_getter,
        "CountQueuingStrategy",
        1,
        count_qs_ctor,
    );

    vm.web_streams_state.abort_controller_ctor = ac;
    vm.web_streams_state.abort_signal_ctor = asig;
    vm.web_streams_state.headers_ctor = hdrs;
    vm.web_streams_state.blob_ctor = blob;
    vm.web_streams_state.file_ctor = file;
    vm.web_streams_state.request_ctor = req;
    vm.web_streams_state.response_ctor = resp;
    vm.web_streams_state.readable_stream_ctor = rs;
    vm.web_streams_state.writable_stream_ctor = ws;
    vm.web_streams_state.transform_stream_ctor = ts;
    vm.web_streams_state.text_encoder_stream_ctor = tes;
    vm.web_streams_state.text_decoder_stream_ctor = tds;
    vm.web_streams_state.compression_stream_ctor = cs;
    vm.web_streams_state.decompression_stream_ctor = dcs;
    vm.web_streams_state.byte_length_qs_ctor = blqs;
    vm.web_streams_state.count_qs_ctor = cqs;

    // 4. Static methods on `AbortSignal` and `Response` (6 objects -> 21 objects total!)
    def_fn_named_len(vm, asig, "abort", 0, abort_signal_static_abort);
    def_fn_named_len(vm, asig, "any", 1, abort_signal_static_any);
    def_fn_named_len(vm, asig, "timeout", 1, abort_signal_static_timeout);

    def_fn_named_len(vm, resp, "json", 1, response_static_json);
    def_fn_named_len(vm, resp, "redirect", 1, response_static_redirect);
    def_fn_named_len(vm, resp, "error", 0, response_static_error);
}

fn finalize_lazy_proto(vm: &mut Vm, ctor_oid: u32, proto_oid: u32, tag_name: &str) {
    vm.heap.mark_as_proto(proto_oid);
    vm.heap
        .set_own_prop(proto_oid, atoms::CONSTRUCTOR, Value::from_obj_id(ctor_oid));
    set_prop_attrs(vm, proto_oid, atoms::CONSTRUCTOR, true, false, true);
    let k_tag = sym_key_atom(vm, SYM_TO_STRING_TAG);
    let tag_val = Value::from_str_id(vm.heap.alloc_str(tag_name));
    vm.heap.set_own_prop(proto_oid, k_tag, tag_val);
    set_prop_attrs(vm, proto_oid, k_tag, false, false, true);

    if vm.heap.remove_accessor(ctor_oid, atoms::PROTOTYPE).is_some() {
        vm.heap.maybe_clear_obj_accessor(ctor_oid);
    }
    vm.heap
        .set_own_prop(ctor_oid, atoms::PROTOTYPE, Value::from_obj_id(proto_oid));
    set_prop_attrs(vm, ctor_oid, atoms::PROTOTYPE, false, false, false);
    vm.bump_proto_epoch();
}

fn lazy_proto_getter(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(oid) = this.as_obj_id() else {
        return Ok(Value::UNDEFINED);
    };
    let s = &vm.web_streams_state;
    let proto = if oid == s.abort_controller_ctor {
        ensure_abort_controller_proto(vm)
    } else if oid == s.abort_signal_ctor {
        ensure_abort_signal_proto(vm)
    } else if oid == s.headers_ctor {
        ensure_headers_proto(vm)
    } else if oid == s.blob_ctor {
        ensure_blob_proto(vm)
    } else if oid == s.file_ctor {
        ensure_file_proto(vm)
    } else if oid == s.request_ctor {
        ensure_request_proto(vm)
    } else if oid == s.response_ctor {
        ensure_response_proto(vm)
    } else if oid == s.readable_stream_ctor {
        ensure_readable_stream_proto(vm)
    } else if oid == s.writable_stream_ctor {
        ensure_writable_stream_proto(vm)
    } else if oid == s.transform_stream_ctor {
        ensure_transform_stream_proto(vm)
    } else if oid == s.text_encoder_stream_ctor {
        ensure_text_encoder_stream_proto(vm)
    } else if oid == s.text_decoder_stream_ctor {
        ensure_text_decoder_stream_proto(vm)
    } else if oid == s.compression_stream_ctor {
        ensure_compression_stream_proto(vm)
    } else if oid == s.decompression_stream_ctor {
        ensure_decompression_stream_proto(vm)
    } else if oid == s.byte_length_qs_ctor {
        ensure_byte_length_qs_proto(vm)
    } else if oid == s.count_qs_ctor {
        ensure_count_qs_proto(vm)
    } else {
        return Ok(Value::UNDEFINED);
    };
    Ok(Value::from_obj_id(proto))
}

// ============================================================================
// Common Internal Helpers
// ============================================================================

#[inline]
fn set_internal_id(vm: &mut Vm, oid: u32, kind: i32, id: usize) {
    let k_kind = vm.interner.intern(K_WS_KIND);
    let k_id = vm.interner.intern(K_WS_ID);
    vm.heap.set_own_prop(oid, k_kind, Value::from_int(kind));
    vm.heap.set_own_prop(oid, k_id, Value::from_int(id as i32));
}

#[inline]
fn get_internal_id(vm: &mut Vm, val: Value, expected_kind: i32) -> Option<usize> {
    let oid = val.as_obj_id()?;
    let k_kind = vm.interner.lookup(K_WS_KIND)?;
    let kind = vm.heap.get_own_prop(oid, k_kind)?.as_int()?;
    if kind != expected_kind {
        return None;
    }
    let k_id = vm.interner.lookup(K_WS_ID)?;
    let id = vm.heap.get_own_prop(oid, k_id)?.as_int()?;
    if id < 0 {
        return None;
    }
    Some(id as usize)
}

#[inline]
fn get_internal_blob_id(vm: &mut Vm, val: Value) -> Option<usize> {
    let oid = val.as_obj_id()?;
    let k_kind = vm.interner.lookup(K_WS_KIND)?;
    let kind = vm.heap.get_own_prop(oid, k_kind)?.as_int()?;
    if kind != KIND_BLOB && kind != KIND_FILE {
        return None;
    }
    let k_id = vm.interner.lookup(K_WS_ID)?;
    let id = vm.heap.get_own_prop(oid, k_id)?.as_int()?;
    if id < 0 {
        return None;
    }
    Some(id as usize)
}

fn alloc_instance(vm: &mut Vm, proto: u32, kind: i32, id: usize) -> u32 {
    let shape = vm.heap.shapes.root_for_proto(proto);
    let oid = vm.heap.alloc_obj(shape, ObjKind::Plain, crate::heap::NO_EXTRA);
    set_internal_id(vm, oid, kind, id);
    oid
}

fn get_prop_named(vm: &mut Vm, obj: Value, name: &str) -> Result<Value, Value> {
    if obj.is_nullish() {
        return Ok(Value::UNDEFINED);
    }
    let sid = vm.heap.alloc_str(name);
    vm.get_elem(obj, Value::from_str_id(sid))
}

fn make_dom_error(vm: &mut Vm, name: &str, message: &str) -> Value {
    // Interoperate seamlessly with `globalThis.DOMException` (installed by Wave 4 Web Core)
    // when available, falling back cleanly to a named `Error` otherwise.
    if let Some(atom) = vm.interner.lookup("DOMException") {
        if let Some(ctor) = vm.get_global(atom) {
            if is_callable(vm, ctor) {
                let m = Value::from_str_id(vm.heap.alloc_str(message));
                let n = Value::from_str_id(vm.heap.alloc_str(name));
                if let Ok(inst) = vm.construct_value(ctor, &[m, n]) {
                    return inst;
                }
            }
        }
    }
    let err = throw_error_kind(vm, "Error", message.to_owned());
    if let Some(oid) = err.as_obj_id() {
        let name_v = Value::from_str_id(vm.heap.alloc_str(name));
        vm.heap.set_own_prop(oid, atoms::NAME, name_v);
    }
    err
}

fn ensure_dummy_promise_pid(vm: &mut Vm) -> u32 {
    if vm.web_streams_state.dummy_promise_oid != 0 {
        return vm.web_streams_state.dummy_promise_pid;
    }
    let (oid, pid) = vm.heap.alloc_promise_data(PromiseData {
        state: PromiseState::Fulfilled,
        result: Value::UNDEFINED,
        reactions: Vec::new(),
    });
    vm.web_streams_state.dummy_promise_oid = oid;
    vm.web_streams_state.dummy_promise_pid = pid;
    pid
}

fn make_bound_cb(vm: &mut Vm, func: NativeFnPtr, bound_this: Value, bound_args: Vec<Value>) -> Value {
    let target = vm.heap.alloc_native_fn(atoms::EMPTY, func);
    let b_oid = vm.heap.alloc_bound_fn(BoundFnData {
        target,
        bound_this,
        bound_args,
    });
    Value::from_obj_id(b_oid)
}

/// Attach fulfillment / rejection callbacks to any JS value (native Promise, custom thenable, or sync value).
fn attach_promise_callbacks(
    vm: &mut Vm,
    val: Value,
    on_ful: Option<Value>,
    on_rej: Option<Value>,
) {
    let dummy_pid = ensure_dummy_promise_pid(vm);
    if let Some(oid) = val.as_obj_id() {
        if vm.heap.objects[oid as usize].kind == ObjKind::Promise {
            let pid = vm.heap.objects[oid as usize].extra;
            let (st, res) = {
                let pd = &vm.heap.promises[pid as usize];
                (pd.state, pd.result)
            };
            match st {
                PromiseState::Pending => {
                    vm.heap.promises[pid as usize].reactions.push(PromiseReaction {
                        on_fulfilled: on_ful,
                        on_rejected: on_rej,
                        target_promise: dummy_pid,
                    });
                }
                PromiseState::Fulfilled => {
                    if let Some(cb) = on_ful {
                        vm.enqueue_microtask(cb, res, dummy_pid);
                    }
                }
                PromiseState::Rejected => {
                    if let Some(cb) = on_rej {
                        vm.enqueue_microtask(cb, res, dummy_pid);
                    }
                }
            }
            return;
        }
        // Check custom thenable
        if let Ok(then_v) = get_prop_named(vm, val, "then") {
            if is_callable(vm, then_v) {
                let f = on_ful.unwrap_or(Value::UNDEFINED);
                let r = on_rej.unwrap_or(Value::UNDEFINED);
                if let Err(e) = vm.call_value(then_v, val, &[f, r]) {
                    if let Some(cb) = on_rej {
                        vm.enqueue_microtask(cb, e, dummy_pid);
                    }
                }
                return;
            }
        }
    }
    if let Some(cb) = on_ful {
        vm.enqueue_microtask(cb, val, dummy_pid);
    }
}

fn settle_promise_oid(vm: &mut Vm, p_oid: u32, state: PromiseState, val: Value) {
    let pid = vm.heap.objects[p_oid as usize].extra;
    vm.settle_promise(pid, state, val);
}

fn alloc_uint8_array_from_bytes(vm: &mut Vm, bytes: Vec<u8>) -> Value {
    let len = bytes.len();
    let ab_oid = vm.heap.alloc_array_buffer(ArrayBufferData {
        data: bytes,
        max_byte_length: None,
        detached: false,
        shared: false,
        immutable: false,
    });
    let ta_oid = vm.heap.alloc_typed_array(TypedArrayData {
        kind: TypedArrayKind::Uint8,
        buffer_oid: ab_oid,
        byte_offset: 0,
        byte_length: Some(len),
    });
    Value::from_obj_id(ta_oid)
}

fn alloc_array_buffer_from_bytes(vm: &mut Vm, bytes: Vec<u8>) -> Value {
    let ab_oid = vm.heap.alloc_array_buffer(ArrayBufferData {
        data: bytes,
        max_byte_length: None,
        detached: false,
        shared: false,
        immutable: false,
    });
    Value::from_obj_id(ab_oid)
}

fn extract_binary_bytes(vm: &Vm, val: Value) -> Option<Vec<u8>> {
    let oid = val.as_obj_id()?;
    let obj = vm.heap.objects[oid as usize];
    match obj.kind {
        ObjKind::ArrayBuffer => {
            let ab = &vm.heap.array_buffers[obj.extra as usize];
            if ab.detached {
                Some(Vec::new())
            } else {
                Some(ab.data.clone())
            }
        }
        ObjKind::TypedArray => {
            if let Some((ptr, byte_len, _)) = resolve_typed_array_raw(vm, oid) {
                let slice = unsafe { std::slice::from_raw_parts(ptr, byte_len) };
                Some(slice.to_vec())
            } else {
                Some(Vec::new())
            }
        }
        ObjKind::DataView => {
            if let Some((ptr, byte_len)) = resolve_data_view_raw(vm, oid) {
                let slice = unsafe { std::slice::from_raw_parts(ptr, byte_len) };
                Some(slice.to_vec())
            } else {
                Some(Vec::new())
            }
        }
        _ => None,
    }
}

// ============================================================================
// 1. `queueMicrotask(callback)`
// ============================================================================

fn microtask_invoke_zero_arg(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    let _ = vm.call_value(cb, Value::UNDEFINED, &[]);
    Ok(Value::UNDEFINED)
}

fn global_queue_microtask(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    if !is_callable(vm, cb) {
        return Err(vm.throw_type_error(
            "Failed to execute 'queueMicrotask': parameter 1 is not of type 'Function'.",
        ));
    }
    let runner_oid = if vm.web_streams_state.microtask_runner_oid != 0 {
        vm.web_streams_state.microtask_runner_oid
    } else {
        let oid = vm.heap.alloc_native_fn(atoms::EMPTY, microtask_invoke_zero_arg);
        vm.web_streams_state.microtask_runner_oid = oid;
        oid
    };
    let dummy_pid = ensure_dummy_promise_pid(vm);
    vm.enqueue_microtask(Value::from_obj_id(runner_oid), cb, dummy_pid);
    Ok(Value::UNDEFINED)
}

// ============================================================================
// 2. `AbortController` & `AbortSignal` (WHATWG DOM)
// ============================================================================

fn ensure_abort_signal_proto(vm: &mut Vm) -> u32 {
    if vm.web_streams_state.abort_signal_proto != 0 {
        return vm.web_streams_state.abort_signal_proto;
    }
    let et_proto = crate::web_apis::events::ensure_event_target_proto(vm);
    let shape = vm.heap.shapes.root_for_proto(et_proto);
    let proto = vm.heap.alloc_obj(shape, ObjKind::Plain, crate::heap::NO_EXTRA);
    vm.web_streams_state.abort_signal_proto = proto;
    def_accessor(vm, proto, "aborted", Some(abort_signal_get_aborted), None);
    def_accessor(vm, proto, "reason", Some(abort_signal_get_reason), None);
    def_accessor(
        vm,
        proto,
        "onabort",
        Some(abort_signal_get_onabort),
        Some(abort_signal_set_onabort),
    );
    def_fn_named_len(vm, proto, "throwIfAborted", 0, abort_signal_throw_if_aborted);
    def_fn_named_len(
        vm,
        proto,
        "addEventListener",
        2,
        abort_signal_add_event_listener,
    );
    def_fn_named_len(
        vm,
        proto,
        "removeEventListener",
        2,
        abort_signal_remove_event_listener,
    );
    let ctor = vm.web_streams_state.abort_signal_ctor;
    finalize_lazy_proto(vm, ctor, proto, "AbortSignal");
    proto
}

pub(crate) fn is_abort_signal_obj(vm: &Vm, val: Value) -> bool {
    let Some(oid) = val.as_obj_id() else {
        return false;
    };
    let Some(k_kind) = vm.interner.lookup(K_WS_KIND) else {
        return false;
    };
    vm.heap.get_own_prop(oid, k_kind).and_then(Value::as_int) == Some(KIND_ABORT_SIGNAL)
}

pub(crate) fn abort_signal_is_aborted(vm: &mut Vm, val: Value) -> bool {
    let Some(sig_id) = get_internal_id(vm, val, KIND_ABORT_SIGNAL) else {
        return false;
    };
    check_signal_timeout(vm, sig_id);
    vm.web_streams_state.signals[sig_id].aborted
}

pub(crate) fn abort_signal_register_listener(vm: &mut Vm, sig_val: Value, cb: Value) {
    let Some(sig_id) = get_internal_id(vm, sig_val, KIND_ABORT_SIGNAL) else {
        return;
    };
    check_signal_timeout(vm, sig_id);
    let sig = &mut vm.web_streams_state.signals[sig_id];
    if !sig.aborted && !sig.listeners.iter().any(|l| l.callback.bits() == cb.bits()) {
        sig.listeners.push(AbortListener { callback: cb });
    }
}

fn ensure_abort_controller_proto(vm: &mut Vm) -> u32 {
    if vm.web_streams_state.abort_controller_proto != 0 {
        return vm.web_streams_state.abort_controller_proto;
    }
    let proto = vm.heap.alloc_plain_obj();
    vm.web_streams_state.abort_controller_proto = proto;
    def_accessor(vm, proto, "signal", Some(abort_controller_get_signal), None);
    def_fn_named_len(vm, proto, "abort", 0, abort_controller_abort);
    let ctor = vm.web_streams_state.abort_controller_ctor;
    finalize_lazy_proto(vm, ctor, proto, "AbortController");
    proto
}

fn alloc_abort_signal(vm: &mut Vm, aborted: bool, reason: Value, deadline_ms: Option<f64>) -> (u32, usize) {
    let proto = ensure_abort_signal_proto(vm);
    let sig_id = vm.web_streams_state.signals.len();
    vm.web_streams_state.signals.push(AbortSignalData {
        self_oid: 0,
        aborted,
        reason,
        onabort: Value::NULL,
        listeners: Vec::new(),
        dependent_signals: Vec::new(),
        timeout_deadline_ms: deadline_ms,
    });
    let oid = alloc_instance(vm, proto, KIND_ABORT_SIGNAL, sig_id);
    vm.web_streams_state.signals[sig_id].self_oid = oid;
    (oid, sig_id)
}

fn check_signal_timeout(vm: &mut Vm, sig_id: usize) {
    let Some(sig) = vm.web_streams_state.signals.get(sig_id) else {
        return;
    };
    if sig.aborted {
        return;
    }
    if let Some(deadline) = sig.timeout_deadline_ms {
        if vm.current_now_ms() >= deadline {
            let reason = make_dom_error(
                vm,
                "TimeoutError",
                "The operation was aborted due to timeout",
            );
            abort_signal_with_reason(vm, sig_id, reason);
        }
    }
}

fn abort_signal_with_reason(vm: &mut Vm, sig_id: usize, reason_arg: Value) {
    let Some(sig) = vm.web_streams_state.signals.get(sig_id) else {
        return;
    };
    if sig.aborted {
        return;
    }
    let reason = if reason_arg.is_undefined() {
        make_dom_error(vm, "AbortError", "The operation was aborted.")
    } else {
        reason_arg
    };
    let (self_oid, onabort, listeners, dependents) = {
        let sig = &mut vm.web_streams_state.signals[sig_id];
        if sig.aborted {
            return;
        }
        sig.aborted = true;
        sig.reason = reason;
        sig.timeout_deadline_ms = None;
        let onabort = sig.onabort;
        let listeners: Vec<Value> = sig.listeners.drain(..).map(|l| l.callback).collect();
        let dependents = std::mem::take(&mut sig.dependent_signals);
        (sig.self_oid, onabort, listeners, dependents)
    };

    let sig_val = Value::from_obj_id(self_oid);
    let root_mark = vm.temp_roots.len();
    vm.temp_roots.push(sig_val);
    vm.temp_roots.push(reason);
    vm.temp_roots.push(onabort);
    for &cb in &listeners {
        vm.temp_roots.push(cb);
    }

    if is_callable(vm, onabort) || !listeners.is_empty() {
        let ev_val = crate::web_apis::events::alloc_internal_event(vm, "abort", sig_val, false);
        vm.temp_roots.push(ev_val);

        if is_callable(vm, onabort) {
            let _ = vm.call_value(onabort, sig_val, &[ev_val]);
        }
        for cb in listeners {
            let _ = vm.call_value(cb, sig_val, &[ev_val]);
        }
    }

    vm.temp_roots.truncate(root_mark);

    for dep_id in dependents {
        abort_signal_with_reason(vm, dep_id as usize, reason);
    }
}

fn abort_controller_ctor(vm: &mut Vm, _this: Value, _args: &[Value]) -> Result<Value, Value> {
    let proto = ensure_abort_controller_proto(vm);
    let (sig_oid, sig_id) = alloc_abort_signal(vm, false, Value::UNDEFINED, None);
    let oid = alloc_instance(vm, proto, KIND_ABORT_CONTROLLER, sig_id);
    let k_sig = vm.interner.intern(K_AC_SIG);
    vm.heap.set_own_prop(oid, k_sig, Value::from_obj_id(sig_oid));
    Ok(Value::from_obj_id(oid))
}

fn abort_controller_get_signal(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(_) = get_internal_id(vm, this, KIND_ABORT_CONTROLLER) else {
        return Err(vm.throw_type_error("Illegal invocation: not an AbortController"));
    };
    let oid = this.as_obj_id().unwrap();
    let k_sig = vm.interner.intern(K_AC_SIG);
    Ok(vm.heap.get_own_prop(oid, k_sig).unwrap_or(Value::UNDEFINED))
}

fn abort_controller_abort(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(sig_id) = get_internal_id(vm, this, KIND_ABORT_CONTROLLER) else {
        return Err(vm.throw_type_error("Illegal invocation: not an AbortController"));
    };
    let reason = args.first().copied().unwrap_or(Value::UNDEFINED);
    abort_signal_with_reason(vm, sig_id, reason);
    Ok(Value::UNDEFINED)
}

fn abort_signal_ctor(vm: &mut Vm, _this: Value, _args: &[Value]) -> Result<Value, Value> {
    Err(vm.throw_type_error("Illegal constructor: AbortSignal cannot be constructed directly"))
}

fn abort_signal_get_aborted(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(sig_id) = get_internal_id(vm, this, KIND_ABORT_SIGNAL) else {
        return Err(vm.throw_type_error("Illegal invocation: not an AbortSignal"));
    };
    check_signal_timeout(vm, sig_id);
    Ok(Value::from_bool(vm.web_streams_state.signals[sig_id].aborted))
}

fn abort_signal_get_reason(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(sig_id) = get_internal_id(vm, this, KIND_ABORT_SIGNAL) else {
        return Err(vm.throw_type_error("Illegal invocation: not an AbortSignal"));
    };
    check_signal_timeout(vm, sig_id);
    Ok(vm.web_streams_state.signals[sig_id].reason)
}

fn abort_signal_get_onabort(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(sig_id) = get_internal_id(vm, this, KIND_ABORT_SIGNAL) else {
        return Err(vm.throw_type_error("Illegal invocation: not an AbortSignal"));
    };
    Ok(vm.web_streams_state.signals[sig_id].onabort)
}

fn abort_signal_set_onabort(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(sig_id) = get_internal_id(vm, this, KIND_ABORT_SIGNAL) else {
        return Err(vm.throw_type_error("Illegal invocation: not an AbortSignal"));
    };
    let val = args.first().copied().unwrap_or(Value::NULL);
    vm.web_streams_state.signals[sig_id].onabort = if is_callable(vm, val) {
        val
    } else {
        Value::NULL
    };
    Ok(Value::UNDEFINED)
}

fn abort_signal_throw_if_aborted(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(sig_id) = get_internal_id(vm, this, KIND_ABORT_SIGNAL) else {
        return Err(vm.throw_type_error("Illegal invocation: not an AbortSignal"));
    };
    check_signal_timeout(vm, sig_id);
    let sig = &vm.web_streams_state.signals[sig_id];
    if sig.aborted {
        return Err(sig.reason);
    }
    Ok(Value::UNDEFINED)
}

fn abort_signal_add_event_listener(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(sig_id) = get_internal_id(vm, this, KIND_ABORT_SIGNAL) else {
        return Err(vm.throw_type_error("Illegal invocation: not an AbortSignal"));
    };
    let ev_type = to_string_checked(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    if ev_type != "abort" {
        return Ok(Value::UNDEFINED);
    }
    let cb = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    if !is_callable(vm, cb) {
        return Ok(Value::UNDEFINED);
    }
    let _once = if let Some(&opts) = args.get(2) {
        if opts.is_obj() {
            let v = get_prop_named(vm, opts, "once")?;
            vm.is_truthy(v)
        } else {
            false
        }
    } else {
        false
    };
    check_signal_timeout(vm, sig_id);
    let sig = &mut vm.web_streams_state.signals[sig_id];
    if !sig.aborted && !sig.listeners.iter().any(|l| l.callback.bits() == cb.bits()) {
        sig.listeners.push(AbortListener { callback: cb });
    }
    Ok(Value::UNDEFINED)
}

fn abort_signal_remove_event_listener(
    vm: &mut Vm,
    this: Value,
    args: &[Value],
) -> Result<Value, Value> {
    let Some(sig_id) = get_internal_id(vm, this, KIND_ABORT_SIGNAL) else {
        return Err(vm.throw_type_error("Illegal invocation: not an AbortSignal"));
    };
    let ev_type = to_string_checked(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    if ev_type != "abort" {
        return Ok(Value::UNDEFINED);
    }
    let cb = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let sig = &mut vm.web_streams_state.signals[sig_id];
    sig.listeners.retain(|l| l.callback.bits() != cb.bits());
    Ok(Value::UNDEFINED)
}

fn abort_signal_static_abort(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let reason_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let reason = if reason_arg.is_undefined() {
        make_dom_error(vm, "AbortError", "The operation was aborted.")
    } else {
        reason_arg
    };
    let (oid, _) = alloc_abort_signal(vm, true, reason, None);
    Ok(Value::from_obj_id(oid))
}

fn abort_signal_static_any(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let iterable = args.first().copied().unwrap_or(Value::UNDEFINED);
    if iterable.is_nullish() {
        return Err(vm.throw_type_error("AbortSignal.any requires an iterable of AbortSignal objects"));
    }
    let iter = vm.iter_init(iterable)?;
    let mut source_ids: Vec<usize> = Vec::new();
    loop {
        let (item, done) = vm.iter_next(iter)?;
        if done {
            break;
        }
        let Some(sid) = get_internal_id(vm, item, KIND_ABORT_SIGNAL) else {
            return Err(vm.throw_type_error("AbortSignal.any: element is not an AbortSignal"));
        };
        check_signal_timeout(vm, sid);
        source_ids.push(sid);
    }
    for &sid in &source_ids {
        if vm.web_streams_state.signals[sid].aborted {
            let reason = vm.web_streams_state.signals[sid].reason;
            let (oid, _) = alloc_abort_signal(vm, true, reason, None);
            return Ok(Value::from_obj_id(oid));
        }
    }
    let (dep_oid, dep_id) = alloc_abort_signal(vm, false, Value::UNDEFINED, None);
    for sid in source_ids {
        vm.web_streams_state.signals[sid]
            .dependent_signals
            .push(dep_id as u32);
    }
    Ok(Value::from_obj_id(dep_oid))
}

fn abort_signal_timeout_tick(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    if let Some(sig_id) = this.as_int() {
        check_signal_timeout(vm, sig_id as usize);
    }
    Ok(Value::UNDEFINED)
}

fn abort_signal_static_timeout(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let raw = args.first().copied().unwrap_or(Value::UNDEFINED);
    let ms = to_number_checked(vm, raw)?;
    if !ms.is_finite() || ms < 0.0 || ms > (u64::MAX as f64) {
        return Err(vm.throw_type_error(
            "Failed to execute 'timeout' on 'AbortSignal': value is outside the unsigned long long range.",
        ));
    }
    let deadline = vm.current_now_ms() + ms.trunc();
    let (oid, sig_id) = alloc_abort_signal(vm, false, Value::UNDEFINED, Some(deadline));
    if ms.trunc() == 0.0 {
        let cb = make_bound_cb(
            vm,
            abort_signal_timeout_tick,
            Value::from_int(sig_id as i32),
            Vec::new(),
        );
        let dummy_pid = ensure_dummy_promise_pid(vm);
        vm.enqueue_microtask(cb, Value::UNDEFINED, dummy_pid);
    }
    Ok(Value::from_obj_id(oid))
}

// ============================================================================
// 3. `Headers` (WHATWG Fetch)
// ============================================================================

fn is_valid_header_name(name: &str) -> bool {
    if name.is_empty() {
        return false;
    }
    name.bytes().all(|b| {
        b.is_ascii_alphanumeric()
            || matches!(
                b,
                b'!' | b'#'
                    | b'$'
                    | b'%'
                    | b'&'
                    | b'\''
                    | b'*'
                    | b'+'
                    | b'-'
                    | b'.'
                    | b'^'
                    | b'_'
                    | b'`'
                    | b'|'
                    | b'~'
            )
    })
}

fn normalize_header_name(vm: &mut Vm, name: &str) -> Result<String, Value> {
    if !is_valid_header_name(name) {
        return Err(vm.throw_type_error(format!("Invalid header name: '{name}'")));
    }
    Ok(name.to_ascii_lowercase())
}

fn normalize_header_value(vm: &mut Vm, val: &str) -> Result<String, Value> {
    let trimmed = val.trim_matches(|c| matches!(c, ' ' | '\t' | '\r' | '\n'));
    if trimmed.bytes().any(|b| b == 0 || b == b'\r' || b == b'\n') {
        return Err(vm.throw_type_error("Invalid header value"));
    }
    Ok(trimmed.to_owned())
}

fn headers_append_pair(data: &mut HeadersData, lower_name: String, norm_val: String) {
    data.entries.push((lower_name, norm_val));
}

fn headers_set_pair(data: &mut HeadersData, lower_name: String, norm_val: String) {
    let mut updated = false;
    data.entries.retain_mut(|(k, v)| {
        if *k == lower_name {
            if !updated {
                *v = norm_val.clone();
                updated = true;
                true
            } else {
                false
            }
        } else {
            true
        }
    });
    if !updated {
        data.entries.push((lower_name, norm_val));
    }
}

fn headers_get_combined(data: &HeadersData, lower_name: &str) -> Option<String> {
    let mut out: Option<String> = None;
    for (k, v) in &data.entries {
        if k == lower_name {
            match &mut out {
                Some(acc) => {
                    acc.push_str(", ");
                    acc.push_str(v);
                }
                None => {
                    out = Some(v.clone());
                }
            }
        }
    }
    out
}

/// Produce the WHATWG sorted & combined header pair list (lexicographical by name,
/// combining duplicates with `", "` except `set-cookie` which preserves individual entries).
fn headers_sorted_pairs(data: &HeadersData) -> Vec<(String, String)> {
    let mut non_cookie: std::collections::BTreeMap<&str, String> = std::collections::BTreeMap::new();
    let mut set_cookies: Vec<String> = Vec::new();
    for (k, v) in &data.entries {
        if k == "set-cookie" {
            set_cookies.push(v.clone());
        } else {
            non_cookie
                .entry(k.as_str())
                .and_modify(|acc| {
                    acc.push_str(", ");
                    acc.push_str(v);
                })
                .or_insert_with(|| v.clone());
        }
    }
    let mut out: Vec<(String, String)> = Vec::with_capacity(non_cookie.len() + set_cookies.len());
    let mut emitted_sc = false;
    for (k, v) in non_cookie {
        if !emitted_sc && k > "set-cookie" {
            for sc in set_cookies.drain(..) {
                out.push(("set-cookie".to_owned(), sc));
            }
            emitted_sc = true;
        }
        out.push((k.to_owned(), v));
    }
    for sc in set_cookies {
        out.push(("set-cookie".to_owned(), sc));
    }
    out
}

fn ensure_headers_iter_proto(vm: &mut Vm) -> u32 {
    if vm.web_streams_state.headers_iter_proto != 0 {
        return vm.web_streams_state.headers_iter_proto;
    }
    let proto = vm.heap.alloc_plain_obj();
    if vm.heap.iterator_proto != INVALID_OBJ {
        vm.heap.set_proto(proto, vm.heap.iterator_proto);
    }
    vm.heap.mark_as_proto(proto);
    def_fn_named_len(vm, proto, "next", 0, headers_iter_next);
    let k_iter = sym_key_atom(vm, SYM_ITERATOR);
    let self_fn = alloc_builtin_fn(vm, k_iter, 0, iter_return_this);
    vm.heap
        .set_own_prop(proto, k_iter, Value::from_obj_id(self_fn));
    set_prop_attrs(vm, proto, k_iter, true, false, true);
    vm.web_streams_state.headers_iter_proto = proto;
    proto
}

fn iter_return_this(_vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(this)
}

fn ensure_headers_proto(vm: &mut Vm) -> u32 {
    if vm.web_streams_state.headers_proto != 0 {
        return vm.web_streams_state.headers_proto;
    }
    let proto = vm.heap.alloc_plain_obj();
    vm.web_streams_state.headers_proto = proto;
    def_fn_named_len(vm, proto, "append", 2, headers_append);
    def_fn_named_len(vm, proto, "delete", 1, headers_delete);
    def_fn_named_len(vm, proto, "get", 1, headers_get);
    def_fn_named_len(vm, proto, "getSetCookie", 0, headers_get_set_cookie);
    def_fn_named_len(vm, proto, "has", 1, headers_has);
    def_fn_named_len(vm, proto, "set", 2, headers_set);
    def_fn_named_len(vm, proto, "forEach", 1, headers_for_each);
    let entries_fn = def_fn_named_len(vm, proto, "entries", 0, headers_entries);
    def_fn_named_len(vm, proto, "keys", 0, headers_keys);
    def_fn_named_len(vm, proto, "values", 0, headers_values);
    let k_iter = sym_key_atom(vm, SYM_ITERATOR);
    vm.heap
        .set_own_prop(proto, k_iter, Value::from_obj_id(entries_fn));
    set_prop_attrs(vm, proto, k_iter, true, false, true);
    let ctor = vm.web_streams_state.headers_ctor;
    finalize_lazy_proto(vm, ctor, proto, "Headers");
    proto
}

fn alloc_headers_obj(vm: &mut Vm, data: HeadersData) -> (u32, usize) {
    let proto = ensure_headers_proto(vm);
    let hid = vm.web_streams_state.headers.len();
    vm.web_streams_state.headers.push(data);
    let oid = alloc_instance(vm, proto, KIND_HEADERS, hid);
    (oid, hid)
}

fn fill_headers_from_init(vm: &mut Vm, hid: usize, init: Value) -> Result<(), Value> {
    if init.is_undefined() {
        return Ok(());
    }
    if !init.is_obj() {
        return Err(vm.throw_type_error("HeadersInit must be an object or iterable"));
    }
    // 1. Another `Headers` instance
    if let Some(src_hid) = get_internal_id(vm, init, KIND_HEADERS) {
        let cloned = vm.web_streams_state.headers[src_hid].entries.clone();
        vm.web_streams_state.headers[hid].entries.extend(cloned);
        return Ok(());
    }
    // 2. Iterable sequence of [name, value] pairs (Array or custom iterable with [Symbol.iterator])
    let init_oid = init.as_obj_id().unwrap();
    let is_arr = vm.heap.objects[init_oid as usize].kind == ObjKind::Array;
    let has_sym_iter = if is_arr {
        true
    } else {
        let k_iter = sym_key_atom(vm, SYM_ITERATOR);
        vm.heap
            .get_prop_chain(init_oid, k_iter)
            .is_some_and(|(v, _, _)| is_callable(vm, v))
    };
    if has_sym_iter {
        let iter = vm.iter_init(init)?;
        loop {
            let (entry, done) = vm.iter_next(iter)?;
            if done {
                break;
            }
            if !entry.is_obj() {
                return Err(vm.throw_type_error(
                    "Headers sequence entry must be a [name, value] pair",
                ));
            }
            let pair_iter = vm.iter_init(entry)?;
            let mut pair: Vec<Value> = Vec::with_capacity(2);
            loop {
                let (v, d) = vm.iter_next(pair_iter)?;
                if d {
                    break;
                }
                pair.push(v);
                if pair.len() > 2 {
                    break;
                }
            }
            if pair.len() != 2 {
                return Err(vm.throw_type_error(
                    "Headers sequence entry must have exactly 2 elements",
                ));
            }
            let name = to_string_checked(vm, pair[0])?;
            let val = to_string_checked(vm, pair[1])?;
            let ln = normalize_header_name(vm, &name)?;
            let nv = normalize_header_value(vm, &val)?;
            headers_append_pair(&mut vm.web_streams_state.headers[hid], ln, nv);
        }
        return Ok(());
    }
    // 3. Plain record object `{ "Content-Type": "application/json", ... }`
    let shape = vm.heap.objects[init_oid as usize].shape;
    let keys: Vec<kodra_ast::Atom> = vm.heap.shapes.get(shape).prop_order.clone();
    for atom in keys {
        let name = vm.interner.resolve(atom).to_owned();
        if name.starts_with('\x01') {
            continue;
        }
        if let Some((_, enumerable, _)) = builtins::get_prop_attrs(vm, init_oid, atom) {
            if !enumerable {
                continue;
            }
        }
        let val_v = get_prop_named(vm, init, &name)?;
        let val_s = to_string_checked(vm, val_v)?;
        let ln = normalize_header_name(vm, &name)?;
        let nv = normalize_header_value(vm, &val_s)?;
        headers_append_pair(&mut vm.web_streams_state.headers[hid], ln, nv);
    }
    Ok(())
}

fn headers_ctor(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let (oid, hid) = alloc_headers_obj(vm, HeadersData::default());
    if let Some(&init) = args.first() {
        fill_headers_from_init(vm, hid, init)?;
    }
    Ok(Value::from_obj_id(oid))
}

fn headers_append(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(hid) = get_internal_id(vm, this, KIND_HEADERS) else {
        return Err(vm.throw_type_error("Illegal invocation: not a Headers instance"));
    };
    if args.len() < 2 {
        return Err(vm.throw_type_error("Headers.prototype.append requires 2 arguments"));
    }
    let name = to_string_checked(vm, args[0])?;
    let val = to_string_checked(vm, args[1])?;
    let ln = normalize_header_name(vm, &name)?;
    let nv = normalize_header_value(vm, &val)?;
    headers_append_pair(&mut vm.web_streams_state.headers[hid], ln, nv);
    Ok(Value::UNDEFINED)
}

fn headers_set(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(hid) = get_internal_id(vm, this, KIND_HEADERS) else {
        return Err(vm.throw_type_error("Illegal invocation: not a Headers instance"));
    };
    if args.len() < 2 {
        return Err(vm.throw_type_error("Headers.prototype.set requires 2 arguments"));
    }
    let name = to_string_checked(vm, args[0])?;
    let val = to_string_checked(vm, args[1])?;
    let ln = normalize_header_name(vm, &name)?;
    let nv = normalize_header_value(vm, &val)?;
    headers_set_pair(&mut vm.web_streams_state.headers[hid], ln, nv);
    Ok(Value::UNDEFINED)
}

fn headers_get(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(hid) = get_internal_id(vm, this, KIND_HEADERS) else {
        return Err(vm.throw_type_error("Illegal invocation: not a Headers instance"));
    };
    if args.is_empty() {
        return Err(vm.throw_type_error("Headers.prototype.get requires 1 argument"));
    }
    let name = to_string_checked(vm, args[0])?;
    let ln = normalize_header_name(vm, &name)?;
    match headers_get_combined(&vm.web_streams_state.headers[hid], &ln) {
        Some(v) => Ok(Value::from_str_id(vm.heap.alloc_string(v))),
        None => Ok(Value::NULL),
    }
}

fn headers_get_set_cookie(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(hid) = get_internal_id(vm, this, KIND_HEADERS) else {
        return Err(vm.throw_type_error("Illegal invocation: not a Headers instance"));
    };
    let vals: Vec<String> = vm.web_streams_state.headers[hid]
        .entries
        .iter()
        .filter(|(k, _)| k == "set-cookie")
        .map(|(_, v)| v.clone())
        .collect();
    let elems: Vec<Value> = vals
        .into_iter()
        .map(|s| Value::from_str_id(vm.heap.alloc_string(s)))
        .collect();
    Ok(Value::from_obj_id(vm.heap.alloc_array(elems)))
}

fn headers_has(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(hid) = get_internal_id(vm, this, KIND_HEADERS) else {
        return Err(vm.throw_type_error("Illegal invocation: not a Headers instance"));
    };
    if args.is_empty() {
        return Err(vm.throw_type_error("Headers.prototype.has requires 1 argument"));
    }
    let name = to_string_checked(vm, args[0])?;
    let ln = normalize_header_name(vm, &name)?;
    let found = vm.web_streams_state.headers[hid]
        .entries
        .iter()
        .any(|(k, _)| *k == ln);
    Ok(Value::from_bool(found))
}

fn headers_delete(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(hid) = get_internal_id(vm, this, KIND_HEADERS) else {
        return Err(vm.throw_type_error("Illegal invocation: not a Headers instance"));
    };
    if args.is_empty() {
        return Err(vm.throw_type_error("Headers.prototype.delete requires 1 argument"));
    }
    let name = to_string_checked(vm, args[0])?;
    let ln = normalize_header_name(vm, &name)?;
    vm.web_streams_state.headers[hid]
        .entries
        .retain(|(k, _)| *k != ln);
    Ok(Value::UNDEFINED)
}

fn headers_for_each(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(hid) = get_internal_id(vm, this, KIND_HEADERS) else {
        return Err(vm.throw_type_error("Illegal invocation: not a Headers instance"));
    };
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    if !is_callable(vm, cb) {
        return Err(vm.throw_type_error("Headers.prototype.forEach callback is not a function"));
    }
    let this_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let pairs = headers_sorted_pairs(&vm.web_streams_state.headers[hid]);
    for (k, v) in pairs {
        let kv = Value::from_str_id(vm.heap.alloc_string(k));
        let vv = Value::from_str_id(vm.heap.alloc_string(v));
        vm.call_value(cb, this_arg, &[vv, kv, this])?;
    }
    Ok(Value::UNDEFINED)
}

fn alloc_headers_iter(vm: &mut Vm, this: Value, kind: HeadersIterKind) -> Result<Value, Value> {
    let Some(hid) = get_internal_id(vm, this, KIND_HEADERS) else {
        return Err(vm.throw_type_error("Illegal invocation: not a Headers instance"));
    };
    let proto = ensure_headers_iter_proto(vm);
    let items = headers_sorted_pairs(&vm.web_streams_state.headers[hid]);
    let id = vm.web_streams_state.headers_iters.len();
    vm.web_streams_state.headers_iters.push(HeadersIterData {
        items,
        index: 0,
        kind,
    });
    let oid = alloc_instance(vm, proto, KIND_HEADERS_ITER, id);
    Ok(Value::from_obj_id(oid))
}

fn headers_entries(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    alloc_headers_iter(vm, this, HeadersIterKind::Entries)
}

fn headers_keys(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    alloc_headers_iter(vm, this, HeadersIterKind::Keys)
}

fn headers_values(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    alloc_headers_iter(vm, this, HeadersIterKind::Values)
}

fn headers_iter_next(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(id) = get_internal_id(vm, this, KIND_HEADERS_ITER) else {
        return Err(vm.throw_type_error("Illegal invocation: not a Headers iterator"));
    };
    let (item, kind) = {
        let it = &mut vm.web_streams_state.headers_iters[id];
        if it.index >= it.items.len() {
            it.items.clear();
            return Ok(make_iter_result(vm, Value::UNDEFINED, true));
        }
        let item = it.items[it.index].clone();
        it.index += 1;
        (item, it.kind)
    };
    let val = match kind {
        HeadersIterKind::Keys => Value::from_str_id(vm.heap.alloc_string(item.0)),
        HeadersIterKind::Values => Value::from_str_id(vm.heap.alloc_string(item.1)),
        HeadersIterKind::Entries => {
            let k = Value::from_str_id(vm.heap.alloc_string(item.0));
            let v = Value::from_str_id(vm.heap.alloc_string(item.1));
            Value::from_obj_id(vm.heap.alloc_array(vec![k, v]))
        }
    };
    Ok(make_iter_result(vm, val, false))
}

// ============================================================================
// 4. `Blob` & `File` (W3C File API)
// ============================================================================

fn normalize_mime_type(raw: &str) -> String {
    if raw.bytes().any(|b| b < 0x20 || b > 0x7E) {
        String::new()
    } else {
        raw.to_ascii_lowercase()
    }
}

fn collect_blob_parts(vm: &mut Vm, parts_val: Value) -> Result<Vec<u8>, Value> {
    if parts_val.is_undefined() {
        return Ok(Vec::new());
    }
    let iter = vm.iter_init(parts_val)?;
    let mut out = Vec::new();
    loop {
        let (part, done) = vm.iter_next(iter)?;
        if done {
            break;
        }
        if let Some(bid) = get_internal_blob_id(vm, part) {
            out.extend_from_slice(vm.web_streams_state.blobs[bid].as_bytes());
        } else if let Some(bin) = extract_binary_bytes(vm, part) {
            out.extend_from_slice(&bin);
        } else {
            let s = to_string_checked(vm, part)?;
            out.extend_from_slice(s.as_bytes());
        }
    }
    Ok(out)
}

fn ensure_blob_proto(vm: &mut Vm) -> u32 {
    if vm.web_streams_state.blob_proto != 0 {
        return vm.web_streams_state.blob_proto;
    }
    let proto = vm.heap.alloc_plain_obj();
    vm.web_streams_state.blob_proto = proto;
    def_accessor(vm, proto, "size", Some(blob_get_size), None);
    def_accessor(vm, proto, "type", Some(blob_get_type), None);
    def_fn_named_len(vm, proto, "slice", 0, blob_slice);
    def_fn_named_len(vm, proto, "text", 0, blob_text);
    def_fn_named_len(vm, proto, "arrayBuffer", 0, blob_array_buffer);
    def_fn_named_len(vm, proto, "bytes", 0, blob_bytes);
    def_fn_named_len(vm, proto, "stream", 0, blob_stream);
    let ctor = vm.web_streams_state.blob_ctor;
    finalize_lazy_proto(vm, ctor, proto, "Blob");
    proto
}

fn ensure_file_proto(vm: &mut Vm) -> u32 {
    if vm.web_streams_state.file_proto != 0 {
        return vm.web_streams_state.file_proto;
    }
    let blob_proto = ensure_blob_proto(vm);
    let proto = vm.heap.alloc_plain_obj();
    vm.heap.set_proto(proto, blob_proto);
    vm.web_streams_state.file_proto = proto;
    def_accessor(vm, proto, "name", Some(file_get_name), None);
    def_accessor(vm, proto, "lastModified", Some(file_get_last_modified), None);
    let ctor = vm.web_streams_state.file_ctor;
    finalize_lazy_proto(vm, ctor, proto, "File");
    proto
}

fn alloc_blob_obj(vm: &mut Vm, data: BlobData) -> u32 {
    let is_file = data.file_name.is_some();
    let proto = if is_file {
        ensure_file_proto(vm)
    } else {
        ensure_blob_proto(vm)
    };
    let bid = vm.web_streams_state.blobs.len();
    vm.web_streams_state.blobs.push(data);
    alloc_instance(vm, proto, if is_file { KIND_FILE } else { KIND_BLOB }, bid)
}

pub(crate) fn try_clone_blob_or_file(vm: &mut Vm, oid: u32) -> Option<Value> {
    let bid = get_internal_blob_id(vm, Value::from_obj_id(oid))?;
    let data = vm.web_streams_state.blobs[bid].clone();
    let new_oid = alloc_blob_obj(vm, data);
    Some(Value::from_obj_id(new_oid))
}

/// Convert a `Blob` or `File` JS value into a `File` for `FormData.append`/`set`.
pub(crate) fn wrap_blob_as_form_data_file(
    vm: &mut Vm,
    val: Value,
    filename_arg: Option<Value>,
) -> Result<Option<Value>, Value> {
    let Some(bid) = get_internal_blob_id(vm, val) else {
        return Ok(None);
    };
    let explicit_name = match filename_arg {
        Some(v) if !v.is_undefined() => Some(to_string_checked(vm, v)?),
        _ => None,
    };
    let existing = vm.web_streams_state.blobs[bid].clone();
    if existing.file_name.is_some() && explicit_name.is_none() {
        return Ok(Some(val));
    }
    let name = explicit_name
        .or(existing.file_name)
        .unwrap_or_else(|| "blob".to_owned());
    let lm = existing
        .last_modified
        .unwrap_or_else(|| vm.current_now_ms().trunc());
    let oid = alloc_blob_obj(
        vm,
        BlobData {
            bytes: existing.bytes,
            start: existing.start,
            end: existing.end,
            content_type: existing.content_type,
            file_name: Some(name),
            last_modified: Some(lm),
        },
    );
    Ok(Some(Value::from_obj_id(oid)))
}

/// Read raw bytes, file name, and MIME type from a `Blob` or `File` object.
pub(crate) fn read_blob_bytes_and_meta(vm: &Vm, val: Value) -> Option<(Vec<u8>, String, String)> {
    let oid = val.as_obj_id()?;
    let k_kind = vm.interner.lookup(K_WS_KIND)?;
    let kind = vm.heap.get_own_prop(oid, k_kind)?.as_int()?;
    if kind != KIND_BLOB && kind != KIND_FILE {
        return None;
    }
    let k_id = vm.interner.lookup(K_WS_ID)?;
    let bid = vm.heap.get_own_prop(oid, k_id)?.as_int()? as usize;
    let b = vm.web_streams_state.blobs.get(bid)?;
    Some((
        b.as_bytes().to_vec(),
        b.file_name.clone().unwrap_or_else(|| "blob".to_owned()),
        b.content_type.clone(),
    ))
}

/// Allocate a `File` object directly from raw bytes (used by `Request`/`Response.formData()`).
pub(crate) fn alloc_file_from_bytes(
    vm: &mut Vm,
    bytes: Vec<u8>,
    name: String,
    content_type: String,
) -> Value {
    let len = bytes.len();
    let lm = vm.current_now_ms().trunc();
    let oid = alloc_blob_obj(
        vm,
        BlobData {
            bytes: Arc::new(bytes),
            start: 0,
            end: len,
            content_type: normalize_mime_type(&content_type),
            file_name: Some(name),
            last_modified: Some(lm),
        },
    );
    Value::from_obj_id(oid)
}

fn blob_ctor(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let bytes = if let Some(&parts) = args.first() {
        collect_blob_parts(vm, parts)?
    } else {
        Vec::new()
    };
    let mut content_type = String::new();
    if let Some(&opts) = args.get(1) {
        if !opts.is_nullish() {
            if !opts.is_obj() {
                return Err(vm.throw_type_error("Blob options must be an object"));
            }
            let endings_v = get_prop_named(vm, opts, "endings")?;
            if !endings_v.is_undefined() {
                let e = to_string_checked(vm, endings_v)?;
                if e != "transparent" && e != "native" {
                    return Err(vm.throw_type_error(format!(
                        "Invalid Blob endings value: '{e}'"
                    )));
                }
            }
            let type_v = get_prop_named(vm, opts, "type")?;
            if !type_v.is_undefined() {
                let t = to_string_checked(vm, type_v)?;
                content_type = normalize_mime_type(&t);
            }
        }
    }
    let len = bytes.len();
    let oid = alloc_blob_obj(
        vm,
        BlobData {
            bytes: Arc::new(bytes),
            start: 0,
            end: len,
            content_type,
            file_name: None,
            last_modified: None,
        },
    );
    Ok(Value::from_obj_id(oid))
}

fn file_ctor(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    if args.len() < 2 {
        return Err(vm.throw_type_error("File constructor requires at least 2 arguments"));
    }
    let bytes = collect_blob_parts(vm, args[0])?;
    let name = to_string_checked(vm, args[1])?;
    let mut content_type = String::new();
    let mut last_modified = vm.current_now_ms().trunc();
    if let Some(&opts) = args.get(2) {
        if !opts.is_nullish() {
            if !opts.is_obj() {
                return Err(vm.throw_type_error("File options must be an object"));
            }
            let type_v = get_prop_named(vm, opts, "type")?;
            if !type_v.is_undefined() {
                content_type = normalize_mime_type(&to_string_checked(vm, type_v)?);
            }
            let lm_v = get_prop_named(vm, opts, "lastModified")?;
            if !lm_v.is_undefined() {
                let n = to_number_checked(vm, lm_v)?;
                last_modified = if n.is_finite() { n.trunc() } else { 0.0 };
            }
        }
    }
    let len = bytes.len();
    let oid = alloc_blob_obj(
        vm,
        BlobData {
            bytes: Arc::new(bytes),
            start: 0,
            end: len,
            content_type,
            file_name: Some(name),
            last_modified: Some(last_modified),
        },
    );
    Ok(Value::from_obj_id(oid))
}

fn blob_get_size(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(bid) = get_internal_blob_id(vm, this) else {
        return Err(vm.throw_type_error("Illegal invocation: not a Blob"));
    };
    let len = vm.web_streams_state.blobs[bid].as_bytes().len();
    Ok(Value::from_number(len as f64))
}

fn blob_get_type(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(bid) = get_internal_blob_id(vm, this) else {
        return Err(vm.throw_type_error("Illegal invocation: not a Blob"));
    };
    let t = vm.web_streams_state.blobs[bid].content_type.clone();
    Ok(Value::from_str_id(vm.heap.alloc_string(t)))
}

fn file_get_name(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(bid) = get_internal_id(vm, this, KIND_FILE) else {
        return Err(vm.throw_type_error("Illegal invocation: not a File"));
    };
    let n = vm.web_streams_state.blobs[bid]
        .file_name
        .clone()
        .unwrap_or_default();
    Ok(Value::from_str_id(vm.heap.alloc_string(n)))
}

fn file_get_last_modified(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(bid) = get_internal_id(vm, this, KIND_FILE) else {
        return Err(vm.throw_type_error("Illegal invocation: not a File"));
    };
    let lm = vm.web_streams_state.blobs[bid]
        .last_modified
        .unwrap_or(0.0);
    Ok(Value::from_number(lm))
}

fn blob_slice(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(bid) = get_internal_blob_id(vm, this) else {
        return Err(vm.throw_type_error("Illegal invocation: not a Blob"));
    };
    let (arc, orig_start, orig_end) = {
        let b = &vm.web_streams_state.blobs[bid];
        (Arc::clone(&b.bytes), b.start, b.end)
    };
    let size = (orig_end - orig_start) as i64;
    let rel_start = match args.first().copied() {
        None => 0i64,
        Some(v) if v.is_undefined() => 0i64,
        Some(v) => {
            let n = to_number_checked(vm, v)?;
            let i = if n.is_nan() {
                0
            } else if n == f64::INFINITY {
                size
            } else if n == f64::NEG_INFINITY {
                0
            } else {
                n.trunc() as i64
            };
            if i < 0 {
                (size + i).max(0)
            } else {
                i.min(size)
            }
        }
    };
    let rel_end = match args.get(1).copied() {
        None => size,
        Some(v) if v.is_undefined() => size,
        Some(v) => {
            let n = to_number_checked(vm, v)?;
            let i = if n.is_nan() {
                0
            } else if n == f64::INFINITY {
                size
            } else if n == f64::NEG_INFINITY {
                0
            } else {
                n.trunc() as i64
            };
            if i < 0 {
                (size + i).max(0)
            } else {
                i.min(size)
            }
        }
    };
    let span = (rel_end - rel_start).max(0) as usize;
    let new_start = orig_start + (rel_start as usize);
    let new_end = new_start + span;
    let content_type = match args.get(2).copied() {
        Some(v) if !v.is_undefined() => normalize_mime_type(&to_string_checked(vm, v)?),
        _ => String::new(),
    };
    let oid = alloc_blob_obj(
        vm,
        BlobData {
            bytes: arc,
            start: new_start,
            end: new_end,
            content_type,
            file_name: None,
            last_modified: None,
        },
    );
    Ok(Value::from_obj_id(oid))
}

fn blob_text(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(bid) = get_internal_blob_id(vm, this) else {
        let err = vm.throw_type_error("Illegal invocation: not a Blob");
        return Ok(vm.alloc_rejected_promise(err));
    };
    let s = String::from_utf8_lossy(vm.web_streams_state.blobs[bid].as_bytes()).into_owned();
    let v = Value::from_str_id(vm.heap.alloc_string(s));
    Ok(vm.alloc_resolved_promise(v))
}

fn blob_array_buffer(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(bid) = get_internal_blob_id(vm, this) else {
        let err = vm.throw_type_error("Illegal invocation: not a Blob");
        return Ok(vm.alloc_rejected_promise(err));
    };
    let bytes = vm.web_streams_state.blobs[bid].as_bytes().to_vec();
    let ab = alloc_array_buffer_from_bytes(vm, bytes);
    Ok(vm.alloc_resolved_promise(ab))
}

fn blob_bytes(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(bid) = get_internal_blob_id(vm, this) else {
        let err = vm.throw_type_error("Illegal invocation: not a Blob");
        return Ok(vm.alloc_rejected_promise(err));
    };
    let bytes = vm.web_streams_state.blobs[bid].as_bytes().to_vec();
    let ta = alloc_uint8_array_from_bytes(vm, bytes);
    Ok(vm.alloc_resolved_promise(ta))
}

fn blob_stream(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(bid) = get_internal_blob_id(vm, this) else {
        return Err(vm.throw_type_error("Illegal invocation: not a Blob"));
    };
    let (arc, start, end) = {
        let b = &vm.web_streams_state.blobs[bid];
        (Arc::clone(&b.bytes), b.start, b.end)
    };
    Ok(alloc_bytes_readable_stream(vm, arc, start, end))
}

// ============================================================================
// 5. Queuing Strategies (`ByteLengthQueuingStrategy`, `CountQueuingStrategy`)
// ============================================================================

fn ensure_byte_length_qs_proto(vm: &mut Vm) -> u32 {
    if vm.web_streams_state.byte_length_qs_proto != 0 {
        return vm.web_streams_state.byte_length_qs_proto;
    }
    let proto = vm.heap.alloc_plain_obj();
    vm.web_streams_state.byte_length_qs_proto = proto;
    def_fn_named_len(vm, proto, "size", 1, byte_length_qs_size);
    let ctor = vm.web_streams_state.byte_length_qs_ctor;
    finalize_lazy_proto(vm, ctor, proto, "ByteLengthQueuingStrategy");
    proto
}

fn ensure_count_qs_proto(vm: &mut Vm) -> u32 {
    if vm.web_streams_state.count_qs_proto != 0 {
        return vm.web_streams_state.count_qs_proto;
    }
    let proto = vm.heap.alloc_plain_obj();
    vm.web_streams_state.count_qs_proto = proto;
    def_fn_named_len(vm, proto, "size", 0, count_qs_size);
    let ctor = vm.web_streams_state.count_qs_ctor;
    finalize_lazy_proto(vm, ctor, proto, "CountQueuingStrategy");
    proto
}

fn byte_length_qs_ctor(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let init = args.first().copied().unwrap_or(Value::UNDEFINED);
    if !init.is_obj() {
        return Err(vm.throw_type_error("ByteLengthQueuingStrategy requires an init object"));
    }
    let hwm_v = get_prop_named(vm, init, "highWaterMark")?;
    if hwm_v.is_undefined() {
        return Err(vm.throw_type_error("ByteLengthQueuingStrategy requires highWaterMark"));
    }
    let hwm = to_number_checked(vm, hwm_v)?;
    let proto = ensure_byte_length_qs_proto(vm);
    let shape = vm.heap.shapes.root_for_proto(proto);
    let oid = vm.heap.alloc_obj(shape, ObjKind::Plain, crate::heap::NO_EXTRA);
    let k_hwm = vm.interner.intern("highWaterMark");
    vm.heap.set_own_prop(oid, k_hwm, Value::from_number(hwm));
    Ok(Value::from_obj_id(oid))
}

fn byte_length_qs_size(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let chunk = args.first().copied().unwrap_or(Value::UNDEFINED);
    get_prop_named(vm, chunk, "byteLength")
}

fn count_qs_ctor(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let init = args.first().copied().unwrap_or(Value::UNDEFINED);
    if !init.is_obj() {
        return Err(vm.throw_type_error("CountQueuingStrategy requires an init object"));
    }
    let hwm_v = get_prop_named(vm, init, "highWaterMark")?;
    if hwm_v.is_undefined() {
        return Err(vm.throw_type_error("CountQueuingStrategy requires highWaterMark"));
    }
    let hwm = to_number_checked(vm, hwm_v)?;
    let proto = ensure_count_qs_proto(vm);
    let shape = vm.heap.shapes.root_for_proto(proto);
    let oid = vm.heap.alloc_obj(shape, ObjKind::Plain, crate::heap::NO_EXTRA);
    let k_hwm = vm.interner.intern("highWaterMark");
    vm.heap.set_own_prop(oid, k_hwm, Value::from_number(hwm));
    Ok(Value::from_obj_id(oid))
}

fn count_qs_size(_vm: &mut Vm, _this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_int(1))
}

fn extract_strategy(
    vm: &mut Vm,
    strategy_val: Value,
    default_hwm: f64,
) -> Result<(f64, Option<Value>), Value> {
    if strategy_val.is_nullish() {
        return Ok((default_hwm, None));
    }
    if !strategy_val.is_obj() {
        return Err(vm.throw_type_error("Queuing strategy must be an object"));
    }
    let hwm_v = get_prop_named(vm, strategy_val, "highWaterMark")?;
    let hwm = if hwm_v.is_undefined() {
        default_hwm
    } else {
        let n = to_number_checked(vm, hwm_v)?;
        if n.is_nan() || n < 0.0 {
            return Err(vm.throw_range_error("highWaterMark must be a non-negative number"));
        }
        n
    };
    let size_v = get_prop_named(vm, strategy_val, "size")?;
    let size_fn = if size_v.is_undefined() {
        None
    } else if is_callable(vm, size_v) {
        Some(size_v)
    } else {
        return Err(vm.throw_type_error("strategy.size must be a function"));
    };
    Ok((hwm, size_fn))
}

fn compute_chunk_size(vm: &mut Vm, size_fn: Option<Value>, chunk: Value) -> Result<f64, Value> {
    let Some(f) = size_fn else {
        return Ok(1.0);
    };
    let res = vm.call_value(f, Value::UNDEFINED, &[chunk])?;
    let n = to_number_checked(vm, res)?;
    if n.is_nan() || n < 0.0 || !n.is_finite() {
        return Err(vm.throw_range_error("Chunk size must be a finite non-negative number"));
    }
    Ok(n)
}

fn get_optional_method(vm: &mut Vm, obj: Value, name: &str) -> Result<Option<Value>, Value> {
    if obj.is_nullish() {
        return Ok(None);
    }
    let v = get_prop_named(vm, obj, name)?;
    if v.is_undefined() {
        return Ok(None);
    }
    if !is_callable(vm, v) {
        return Err(vm.throw_type_error(format!("'{name}' must be a function")));
    }
    Ok(Some(v))
}

// ============================================================================
// 6. `ReadableStream` & `ReadableStreamDefaultReader` (WHATWG Streams)
// ============================================================================

fn ensure_readable_controller_proto(vm: &mut Vm) -> u32 {
    if vm.web_streams_state.readable_controller_proto != 0 {
        return vm.web_streams_state.readable_controller_proto;
    }
    let proto = vm.heap.alloc_plain_obj();
    vm.heap.mark_as_proto(proto);
    vm.web_streams_state.readable_controller_proto = proto;
    def_accessor(
        vm,
        proto,
        "desiredSize",
        Some(readable_controller_desired_size),
        None,
    );
    def_fn_named_len(vm, proto, "enqueue", 0, readable_controller_enqueue);
    def_fn_named_len(vm, proto, "close", 0, readable_controller_close);
    def_fn_named_len(vm, proto, "error", 0, readable_controller_error);
    let k_tag = sym_key_atom(vm, SYM_TO_STRING_TAG);
    let tv = Value::from_str_id(vm.heap.alloc_str("ReadableStreamDefaultController"));
    vm.heap.set_own_prop(proto, k_tag, tv);
    set_prop_attrs(vm, proto, k_tag, false, false, true);
    proto
}

fn ensure_readable_reader_proto(vm: &mut Vm) -> u32 {
    if vm.web_streams_state.readable_reader_proto != 0 {
        return vm.web_streams_state.readable_reader_proto;
    }
    let proto = vm.heap.alloc_plain_obj();
    vm.heap.mark_as_proto(proto);
    vm.web_streams_state.readable_reader_proto = proto;
    def_accessor(vm, proto, "closed", Some(readable_reader_closed), None);
    def_fn_named_len(vm, proto, "read", 0, readable_reader_read);
    def_fn_named_len(vm, proto, "cancel", 0, readable_reader_cancel);
    def_fn_named_len(vm, proto, "releaseLock", 0, readable_reader_release_lock);
    let k_tag = sym_key_atom(vm, SYM_TO_STRING_TAG);
    let tv = Value::from_str_id(vm.heap.alloc_str("ReadableStreamDefaultReader"));
    vm.heap.set_own_prop(proto, k_tag, tv);
    set_prop_attrs(vm, proto, k_tag, false, false, true);
    proto
}

fn ensure_readable_async_iter_proto(vm: &mut Vm) -> u32 {
    if vm.web_streams_state.readable_async_iter_proto != 0 {
        return vm.web_streams_state.readable_async_iter_proto;
    }
    let proto = vm.heap.alloc_plain_obj();
    if vm.heap.async_iterator_proto != INVALID_OBJ {
        vm.heap.set_proto(proto, vm.heap.async_iterator_proto);
    }
    vm.heap.mark_as_proto(proto);
    vm.web_streams_state.readable_async_iter_proto = proto;
    def_fn_named_len(vm, proto, "next", 0, readable_async_iter_next);
    def_fn_named_len(vm, proto, "return", 0, readable_async_iter_return);
    let k_aiter = sym_key_atom(vm, SYM_ASYNC_ITERATOR);
    let self_fn = alloc_builtin_fn(vm, k_aiter, 0, iter_return_this);
    vm.heap
        .set_own_prop(proto, k_aiter, Value::from_obj_id(self_fn));
    set_prop_attrs(vm, proto, k_aiter, true, false, true);
    proto
}

fn ensure_readable_stream_proto(vm: &mut Vm) -> u32 {
    if vm.web_streams_state.readable_stream_proto != 0 {
        return vm.web_streams_state.readable_stream_proto;
    }
    let proto = vm.heap.alloc_plain_obj();
    vm.web_streams_state.readable_stream_proto = proto;
    def_accessor(vm, proto, "locked", Some(readable_stream_locked), None);
    def_fn_named_len(vm, proto, "getReader", 0, readable_stream_get_reader);
    def_fn_named_len(vm, proto, "cancel", 0, readable_stream_cancel);
    def_fn_named_len(vm, proto, "tee", 0, readable_stream_tee);
    def_fn_named_len(vm, proto, "pipeTo", 1, readable_stream_pipe_to);
    def_fn_named_len(vm, proto, "pipeThrough", 1, readable_stream_pipe_through);
    let values_fn = def_fn_named_len(vm, proto, "values", 0, readable_stream_values);
    let k_aiter = sym_key_atom(vm, SYM_ASYNC_ITERATOR);
    vm.heap
        .set_own_prop(proto, k_aiter, Value::from_obj_id(values_fn));
    set_prop_attrs(vm, proto, k_aiter, true, false, true);
    let ctor = vm.web_streams_state.readable_stream_ctor;
    finalize_lazy_proto(vm, ctor, proto, "ReadableStream");
    proto
}

fn alloc_readable_stream_raw(
    vm: &mut Vm,
    high_water_mark: f64,
    size_fn: Option<Value>,
    source_obj: Value,
    pull_fn: Option<Value>,
    cancel_fn: Option<Value>,
    pending_bytes: Option<(Arc<Vec<u8>>, usize, usize)>,
) -> (u32, usize, u32) {
    let rs_proto = ensure_readable_stream_proto(vm);
    let ctrl_proto = ensure_readable_controller_proto(vm);
    let rs_id = vm.web_streams_state.readable_streams.len();
    let ctrl_oid = alloc_instance(vm, ctrl_proto, KIND_READABLE_CONTROLLER, rs_id);
    vm.web_streams_state
        .readable_streams
        .push(ReadableStreamData {
            state: ReadableState::Readable,
            queue: VecDeque::new(),
            queue_total_size: 0.0,
            high_water_mark,
            size_fn,
            source_obj,
            pull_fn,
            cancel_fn,
            started: false,
            pulling: false,
            pull_again: false,
            close_requested: false,
            pending_bytes,
            locked_reader_oid: None,
            reader_closed_promise_oid: None,
            pending_reads: VecDeque::new(),
            controller_oid: ctrl_oid,
            disturbed: false,
        });
    let rs_oid = alloc_instance(vm, rs_proto, KIND_READABLE_STREAM, rs_id);
    let k_owner = vm.interner.intern(K_WS_OWNER);
    vm.heap
        .set_own_prop(ctrl_oid, k_owner, Value::from_obj_id(rs_oid));
    (rs_oid, rs_id, ctrl_oid)
}

fn alloc_bytes_readable_stream(vm: &mut Vm, arc: Arc<Vec<u8>>, start: usize, end: usize) -> Value {
    let (rs_oid, rs_id, _) = alloc_readable_stream_raw(
        vm,
        1.0,
        None,
        Value::UNDEFINED,
        None,
        None,
        Some((arc, start, end)),
    );
    vm.web_streams_state.readable_streams[rs_id].started = true;
    Value::from_obj_id(rs_oid)
}

fn readable_desired_size(rs: &ReadableStreamData) -> Value {
    match rs.state {
        ReadableState::Errored(_) => Value::NULL,
        ReadableState::Closed => Value::from_int(0),
        ReadableState::Readable => {
            if rs.close_requested {
                Value::from_int(0)
            } else {
                Value::from_number(rs.high_water_mark - rs.queue_total_size)
            }
        }
    }
}

fn readable_finalize_close(vm: &mut Vm, rs_id: usize) {
    let (pending_reads, closed_p) = {
        let rs = &mut vm.web_streams_state.readable_streams[rs_id];
        if !matches!(rs.state, ReadableState::Readable) {
            return;
        }
        rs.state = ReadableState::Closed;
        rs.close_requested = true;
        rs.queue.clear();
        rs.queue_total_size = 0.0;
        rs.pending_bytes = None;
        rs.source_obj = Value::UNDEFINED;
        rs.pull_fn = None;
        rs.cancel_fn = None;
        rs.size_fn = None;
        let pr: Vec<u32> = rs.pending_reads.drain(..).collect();
        (pr, rs.reader_closed_promise_oid)
    };
    for p_oid in pending_reads {
        let res = make_iter_result(vm, Value::UNDEFINED, true);
        settle_promise_oid(vm, p_oid, PromiseState::Fulfilled, res);
    }
    if let Some(cp) = closed_p {
        settle_promise_oid(vm, cp, PromiseState::Fulfilled, Value::UNDEFINED);
    }
}

fn readable_error_internal(vm: &mut Vm, rs_id: usize, err: Value) {
    let (pending_reads, closed_p) = {
        let rs = &mut vm.web_streams_state.readable_streams[rs_id];
        if !matches!(rs.state, ReadableState::Readable) {
            return;
        }
        rs.state = ReadableState::Errored(err);
        rs.queue.clear();
        rs.queue_total_size = 0.0;
        rs.pending_bytes = None;
        rs.source_obj = Value::UNDEFINED;
        rs.pull_fn = None;
        rs.cancel_fn = None;
        rs.size_fn = None;
        let pr: Vec<u32> = rs.pending_reads.drain(..).collect();
        (pr, rs.reader_closed_promise_oid)
    };
    for p_oid in pending_reads {
        settle_promise_oid(vm, p_oid, PromiseState::Rejected, err);
    }
    if let Some(cp) = closed_p {
        settle_promise_oid(vm, cp, PromiseState::Rejected, err);
    }
}

fn readable_enqueue_internal(vm: &mut Vm, rs_id: usize, chunk: Value) -> Result<(), Value> {
    let (is_readable, close_req, has_pending_read, size_fn) = {
        let rs = &vm.web_streams_state.readable_streams[rs_id];
        (
            matches!(rs.state, ReadableState::Readable),
            rs.close_requested,
            !rs.pending_reads.is_empty(),
            rs.size_fn,
        )
    };
    if !is_readable || close_req {
        return Err(vm.throw_type_error("Cannot enqueue into a closed or errored ReadableStream"));
    }
    if has_pending_read {
        let p_oid = vm.web_streams_state.readable_streams[rs_id]
            .pending_reads
            .pop_front()
            .unwrap();
        let res = make_iter_result(vm, chunk, false);
        settle_promise_oid(vm, p_oid, PromiseState::Fulfilled, res);
    } else {
        let sz = match compute_chunk_size(vm, size_fn, chunk) {
            Ok(s) => s,
            Err(e) => {
                readable_error_internal(vm, rs_id, e);
                return Err(e);
            }
        };
        let rs = &mut vm.web_streams_state.readable_streams[rs_id];
        rs.queue.push_back((chunk, sz));
        rs.queue_total_size += sz;
    }
    readable_call_pull_if_needed(vm, rs_id);
    Ok(())
}

fn readable_close_internal(vm: &mut Vm, rs_id: usize) -> Result<(), Value> {
    let (is_readable, close_req, queue_empty) = {
        let rs = &vm.web_streams_state.readable_streams[rs_id];
        (
            matches!(rs.state, ReadableState::Readable),
            rs.close_requested,
            rs.queue.is_empty(),
        )
    };
    if !is_readable || close_req {
        return Err(vm.throw_type_error("Cannot close a ReadableStream that is already closing/closed/errored"));
    }
    vm.web_streams_state.readable_streams[rs_id].close_requested = true;
    if queue_empty {
        readable_finalize_close(vm, rs_id);
    }
    Ok(())
}

fn on_readable_start_settled(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(rs_id) = this.as_int().map(|i| i as usize) else {
        return Ok(Value::UNDEFINED);
    };
    let is_err = args.first().copied().and_then(Value::as_int) == Some(1);
    if is_err {
        let reason = args.get(1).copied().unwrap_or(Value::UNDEFINED);
        readable_error_internal(vm, rs_id, reason);
    } else if rs_id < vm.web_streams_state.readable_streams.len() {
        vm.web_streams_state.readable_streams[rs_id].started = true;
        readable_call_pull_if_needed(vm, rs_id);
    }
    Ok(Value::UNDEFINED)
}

fn on_readable_pull_settled(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(rs_id) = this.as_int().map(|i| i as usize) else {
        return Ok(Value::UNDEFINED);
    };
    let is_err = args.first().copied().and_then(Value::as_int) == Some(1);
    if is_err {
        let reason = args.get(1).copied().unwrap_or(Value::UNDEFINED);
        readable_error_internal(vm, rs_id, reason);
        return Ok(Value::UNDEFINED);
    }
    let again = {
        let rs = &mut vm.web_streams_state.readable_streams[rs_id];
        rs.pulling = false;
        let a = rs.pull_again;
        rs.pull_again = false;
        a
    };
    if again {
        readable_call_pull_if_needed(vm, rs_id);
    }
    Ok(Value::UNDEFINED)
}

fn readable_call_pull_if_needed(vm: &mut Vm, rs_id: usize) {
    loop {
        let should = {
            let rs = &vm.web_streams_state.readable_streams[rs_id];
            if !matches!(rs.state, ReadableState::Readable) || rs.close_requested || !rs.started {
                false
            } else {
                !rs.pending_reads.is_empty() || (rs.high_water_mark - rs.queue_total_size) > 0.0
            }
        };
        if !should {
            return;
        }
        // Built-in zero-closure byte source (Blob / Response)
        let bytes_src = vm.web_streams_state.readable_streams[rs_id]
            .pending_bytes
            .take();
        if let Some((arc, s, e)) = bytes_src {
            if s < e {
                let ta = alloc_uint8_array_from_bytes(vm, arc[s..e].to_vec());
                let _ = readable_enqueue_internal(vm, rs_id, ta);
            }
            let _ = readable_close_internal(vm, rs_id);
            return;
        }

        let (pull_fn, source_obj, ctrl_oid) = {
            let rs = &mut vm.web_streams_state.readable_streams[rs_id];
            let Some(pf) = rs.pull_fn else {
                return;
            };
            if rs.pulling {
                rs.pull_again = true;
                return;
            }
            rs.pulling = true;
            (pf, rs.source_obj, rs.controller_oid)
        };

        let call_res = vm.call_value(pull_fn, source_obj, &[Value::from_obj_id(ctrl_oid)]);
        match call_res {
            Err(e) => {
                vm.web_streams_state.readable_streams[rs_id].pulling = false;
                readable_error_internal(vm, rs_id, e);
                return;
            }
            Ok(ret) => {
                let is_promise_or_thenable = ret.as_obj_id().is_some_and(|oid| {
                    vm.heap.objects[oid as usize].kind == ObjKind::Promise
                        || get_prop_named(vm, ret, "then")
                            .is_ok_and(|t| is_callable(vm, t))
                });
                if is_promise_or_thenable {
                    let on_ful = make_bound_cb(
                        vm,
                        on_readable_pull_settled,
                        Value::from_int(rs_id as i32),
                        vec![Value::from_int(0)],
                    );
                    let on_rej = make_bound_cb(
                        vm,
                        on_readable_pull_settled,
                        Value::from_int(rs_id as i32),
                        vec![Value::from_int(1)],
                    );
                    attach_promise_callbacks(vm, ret, Some(on_ful), Some(on_rej));
                    return;
                }
                let again = {
                    let rs = &mut vm.web_streams_state.readable_streams[rs_id];
                    rs.pulling = false;
                    let a = rs.pull_again;
                    rs.pull_again = false;
                    a
                };
                if !again {
                    return;
                }
            }
        }
    }
}

fn readable_stream_ctor(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let source = args.first().copied().unwrap_or(Value::UNDEFINED);
    let strategy = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let (hwm, size_fn) = extract_strategy(vm, strategy, 1.0)?;

    let start_fn = get_optional_method(vm, source, "start")?;
    let pull_fn = get_optional_method(vm, source, "pull")?;
    let cancel_fn = get_optional_method(vm, source, "cancel")?;

    let (rs_oid, rs_id, ctrl_oid) =
        alloc_readable_stream_raw(vm, hwm, size_fn, source, pull_fn, cancel_fn, None);

    if let Some(sf) = start_fn {
        let start_ret = vm.call_value(sf, source, &[Value::from_obj_id(ctrl_oid)])?;
        let is_promise_or_thenable = start_ret.as_obj_id().is_some_and(|oid| {
            vm.heap.objects[oid as usize].kind == ObjKind::Promise
                || get_prop_named(vm, start_ret, "then").is_ok_and(|t| is_callable(vm, t))
        });
        if is_promise_or_thenable {
            let on_ful = make_bound_cb(
                vm,
                on_readable_start_settled,
                Value::from_int(rs_id as i32),
                vec![Value::from_int(0)],
            );
            let on_rej = make_bound_cb(
                vm,
                on_readable_start_settled,
                Value::from_int(rs_id as i32),
                vec![Value::from_int(1)],
            );
            attach_promise_callbacks(vm, start_ret, Some(on_ful), Some(on_rej));
        } else {
            vm.web_streams_state.readable_streams[rs_id].started = true;
            readable_call_pull_if_needed(vm, rs_id);
        }
    } else {
        vm.web_streams_state.readable_streams[rs_id].started = true;
        readable_call_pull_if_needed(vm, rs_id);
    }

    Ok(Value::from_obj_id(rs_oid))
}

fn readable_controller_desired_size(
    vm: &mut Vm,
    this: Value,
    _args: &[Value],
) -> Result<Value, Value> {
    let Some(rs_id) = get_internal_id(vm, this, KIND_READABLE_CONTROLLER) else {
        return Err(vm.throw_type_error("Illegal invocation: not a ReadableStreamDefaultController"));
    };
    Ok(readable_desired_size(
        &vm.web_streams_state.readable_streams[rs_id],
    ))
}

fn readable_controller_enqueue(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(rs_id) = get_internal_id(vm, this, KIND_READABLE_CONTROLLER) else {
        return Err(vm.throw_type_error("Illegal invocation: not a ReadableStreamDefaultController"));
    };
    let chunk = args.first().copied().unwrap_or(Value::UNDEFINED);
    readable_enqueue_internal(vm, rs_id, chunk)?;
    Ok(Value::UNDEFINED)
}

fn readable_controller_close(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(rs_id) = get_internal_id(vm, this, KIND_READABLE_CONTROLLER) else {
        return Err(vm.throw_type_error("Illegal invocation: not a ReadableStreamDefaultController"));
    };
    readable_close_internal(vm, rs_id)?;
    Ok(Value::UNDEFINED)
}

fn readable_controller_error(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(rs_id) = get_internal_id(vm, this, KIND_READABLE_CONTROLLER) else {
        return Err(vm.throw_type_error("Illegal invocation: not a ReadableStreamDefaultController"));
    };
    let err = args.first().copied().unwrap_or(Value::UNDEFINED);
    readable_error_internal(vm, rs_id, err);
    Ok(Value::UNDEFINED)
}

fn readable_stream_locked(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(rs_id) = get_internal_id(vm, this, KIND_READABLE_STREAM) else {
        return Err(vm.throw_type_error("Illegal invocation: not a ReadableStream"));
    };
    Ok(Value::from_bool(
        vm.web_streams_state.readable_streams[rs_id]
            .locked_reader_oid
            .is_some(),
    ))
}

fn acquire_readable_reader(vm: &mut Vm, rs_oid: u32, rs_id: usize) -> Result<u32, Value> {
    if vm.web_streams_state.readable_streams[rs_id]
        .locked_reader_oid
        .is_some()
    {
        return Err(vm.throw_type_error("ReadableStream is already locked to a reader"));
    }
    let proto = ensure_readable_reader_proto(vm);
    let reader_oid = alloc_instance(vm, proto, KIND_READABLE_READER, rs_id);
    let k_owner = vm.interner.intern(K_WS_OWNER);
    vm.heap
        .set_own_prop(reader_oid, k_owner, Value::from_obj_id(rs_oid));

    let closed_p_oid = match vm.web_streams_state.readable_streams[rs_id].state {
        ReadableState::Readable => vm.alloc_pending_promise().0,
        ReadableState::Closed => vm
            .alloc_resolved_promise(Value::UNDEFINED)
            .as_obj_id()
            .unwrap(),
        ReadableState::Errored(e) => vm.alloc_rejected_promise(e).as_obj_id().unwrap(),
    };
    let k_closed = vm.interner.intern("\x01r_closed");
    vm.heap
        .set_own_prop(reader_oid, k_closed, Value::from_obj_id(closed_p_oid));

    let rs = &mut vm.web_streams_state.readable_streams[rs_id];
    rs.locked_reader_oid = Some(reader_oid);
    rs.reader_closed_promise_oid = Some(closed_p_oid);
    Ok(reader_oid)
}

fn readable_stream_get_reader(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(rs_id) = get_internal_id(vm, this, KIND_READABLE_STREAM) else {
        return Err(vm.throw_type_error("Illegal invocation: not a ReadableStream"));
    };
    let rs_oid = this.as_obj_id().unwrap();
    let reader_oid = acquire_readable_reader(vm, rs_oid, rs_id)?;
    Ok(Value::from_obj_id(reader_oid))
}

fn on_cancel_forward(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let p_oid = this.as_int().unwrap_or(0) as u32;
    let is_err = args.first().copied().and_then(Value::as_int) == Some(1);
    if is_err {
        let err = args.get(1).copied().unwrap_or(Value::UNDEFINED);
        settle_promise_oid(vm, p_oid, PromiseState::Rejected, err);
    } else {
        settle_promise_oid(vm, p_oid, PromiseState::Fulfilled, Value::UNDEFINED);
    }
    Ok(Value::UNDEFINED)
}

fn readable_cancel_internal(vm: &mut Vm, rs_id: usize, reason: Value) -> Value {
    vm.web_streams_state.readable_streams[rs_id].disturbed = true;
    let state = vm.web_streams_state.readable_streams[rs_id].state;
    match state {
        ReadableState::Closed => return vm.alloc_resolved_promise(Value::UNDEFINED),
        ReadableState::Errored(e) => return vm.alloc_rejected_promise(e),
        ReadableState::Readable => {}
    }
    let (cancel_fn, source_obj) = {
        let rs = &mut vm.web_streams_state.readable_streams[rs_id];
        (rs.cancel_fn.take(), rs.source_obj)
    };
    readable_finalize_close(vm, rs_id);
    if let Some(cf) = cancel_fn {
        match vm.call_value(cf, source_obj, &[reason]) {
            Err(e) => vm.alloc_rejected_promise(e),
            Ok(ret) => {
                let (p_oid, _) = vm.alloc_pending_promise();
                let on_ful = make_bound_cb(
                    vm,
                    on_cancel_forward,
                    Value::from_int(p_oid as i32),
                    vec![Value::from_int(0)],
                );
                let on_rej = make_bound_cb(
                    vm,
                    on_cancel_forward,
                    Value::from_int(p_oid as i32),
                    vec![Value::from_int(1)],
                );
                attach_promise_callbacks(vm, ret, Some(on_ful), Some(on_rej));
                Value::from_obj_id(p_oid)
            }
        }
    } else {
        vm.alloc_resolved_promise(Value::UNDEFINED)
    }
}

fn readable_stream_cancel(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(rs_id) = get_internal_id(vm, this, KIND_READABLE_STREAM) else {
        let err = vm.throw_type_error("Illegal invocation: not a ReadableStream");
        return Ok(vm.alloc_rejected_promise(err));
    };
    if vm.web_streams_state.readable_streams[rs_id]
        .locked_reader_oid
        .is_some()
    {
        let err = vm.throw_type_error("Cannot cancel a locked ReadableStream");
        return Ok(vm.alloc_rejected_promise(err));
    }
    let reason = args.first().copied().unwrap_or(Value::UNDEFINED);
    Ok(readable_cancel_internal(vm, rs_id, reason))
}

fn readable_reader_closed(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(_) = get_internal_id(vm, this, KIND_READABLE_READER) else {
        let err = vm.throw_type_error("Illegal invocation: not a ReadableStreamDefaultReader");
        return Ok(vm.alloc_rejected_promise(err));
    };
    let oid = this.as_obj_id().unwrap();
    let k_closed = vm.interner.intern("\x01r_closed");
    Ok(vm.heap.get_own_prop(oid, k_closed).unwrap_or(Value::UNDEFINED))
}

fn readable_reader_read_internal(vm: &mut Vm, reader_oid: u32, rs_id: usize) -> Value {
    if vm.web_streams_state.readable_streams[rs_id].locked_reader_oid != Some(reader_oid) {
        let err = vm.throw_type_error("This reader has released its lock on the ReadableStream");
        return vm.alloc_rejected_promise(err);
    }
    vm.web_streams_state.readable_streams[rs_id].disturbed = true;
    match vm.web_streams_state.readable_streams[rs_id].state {
        ReadableState::Closed => {
            let res = make_iter_result(vm, Value::UNDEFINED, true);
            vm.alloc_resolved_promise(res)
        }
        ReadableState::Errored(e) => vm.alloc_rejected_promise(e),
        ReadableState::Readable => {
            let popped = {
                let rs = &mut vm.web_streams_state.readable_streams[rs_id];
                if let Some((chunk, sz)) = rs.queue.pop_front() {
                    rs.queue_total_size = (rs.queue_total_size - sz).max(0.0);
                    Some((chunk, rs.queue.is_empty() && rs.close_requested))
                } else {
                    None
                }
            };
            if let Some((chunk, should_close)) = popped {
                if should_close {
                    readable_finalize_close(vm, rs_id);
                } else {
                    readable_call_pull_if_needed(vm, rs_id);
                }
                let res = make_iter_result(vm, chunk, false);
                vm.alloc_resolved_promise(res)
            } else {
                let (p_oid, _) = vm.alloc_pending_promise();
                vm.web_streams_state.readable_streams[rs_id]
                    .pending_reads
                    .push_back(p_oid);
                readable_call_pull_if_needed(vm, rs_id);
                Value::from_obj_id(p_oid)
            }
        }
    }
}

fn readable_reader_read(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(rs_id) = get_internal_id(vm, this, KIND_READABLE_READER) else {
        let err = vm.throw_type_error("Illegal invocation: not a ReadableStreamDefaultReader");
        return Ok(vm.alloc_rejected_promise(err));
    };
    let reader_oid = this.as_obj_id().unwrap();
    Ok(readable_reader_read_internal(vm, reader_oid, rs_id))
}

fn readable_reader_cancel(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(rs_id) = get_internal_id(vm, this, KIND_READABLE_READER) else {
        let err = vm.throw_type_error("Illegal invocation: not a ReadableStreamDefaultReader");
        return Ok(vm.alloc_rejected_promise(err));
    };
    let reader_oid = this.as_obj_id().unwrap();
    if vm.web_streams_state.readable_streams[rs_id].locked_reader_oid != Some(reader_oid) {
        let err = vm.throw_type_error("This reader has released its lock on the ReadableStream");
        return Ok(vm.alloc_rejected_promise(err));
    }
    let reason = args.first().copied().unwrap_or(Value::UNDEFINED);
    Ok(readable_cancel_internal(vm, rs_id, reason))
}

fn readable_reader_release_lock_internal(vm: &mut Vm, reader_oid: u32, rs_id: usize) {
    if vm.web_streams_state.readable_streams[rs_id].locked_reader_oid != Some(reader_oid) {
        return;
    }
    let (pending, closed_p) = {
        let rs = &mut vm.web_streams_state.readable_streams[rs_id];
        rs.locked_reader_oid = None;
        let cp = rs.reader_closed_promise_oid.take();
        let pr: Vec<u32> = rs.pending_reads.drain(..).collect();
        (pr, cp)
    };
    let rel_err = vm.throw_type_error("ReadableStreamDefaultReader lock was released");
    for p_oid in pending {
        settle_promise_oid(vm, p_oid, PromiseState::Rejected, rel_err);
    }
    let k_closed = vm.interner.intern("\x01r_closed");
    if let Some(cp) = closed_p {
        let pid = vm.heap.objects[cp as usize].extra;
        if vm.heap.promises[pid as usize].state == PromiseState::Pending {
            vm.settle_promise(pid, PromiseState::Rejected, rel_err);
        } else {
            let new_rej = vm.alloc_rejected_promise(rel_err);
            vm.heap.set_own_prop(reader_oid, k_closed, new_rej);
        }
    }
}

fn readable_reader_release_lock(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(rs_id) = get_internal_id(vm, this, KIND_READABLE_READER) else {
        return Err(vm.throw_type_error("Illegal invocation: not a ReadableStreamDefaultReader"));
    };
    let reader_oid = this.as_obj_id().unwrap();
    readable_reader_release_lock_internal(vm, reader_oid, rs_id);
    Ok(Value::UNDEFINED)
}

// --- ReadableStream.prototype.tee() ---

fn tee_pull_fn(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let tee_id = this.as_int().unwrap_or(0) as usize;
    tee_pull_step(vm, tee_id);
    Ok(Value::UNDEFINED)
}

fn tee_pull_step(vm: &mut Vm, tee_id: usize) {
    let reader_val = {
        let t = &mut vm.web_streams_state.tee_states[tee_id];
        if t.reading {
            t.read_again = true;
            return;
        }
        t.reading = true;
        t.reader_val
    };
    let Some(rs_id) = get_internal_id(vm, reader_val, KIND_READABLE_READER) else {
        return;
    };
    let reader_oid = reader_val.as_obj_id().unwrap();
    let p = readable_reader_read_internal(vm, reader_oid, rs_id);
    let on_ful = make_bound_cb(
        vm,
        tee_on_read_settled,
        Value::from_int(tee_id as i32),
        vec![Value::from_int(0)],
    );
    let on_rej = make_bound_cb(
        vm,
        tee_on_read_settled,
        Value::from_int(tee_id as i32),
        vec![Value::from_int(1)],
    );
    attach_promise_callbacks(vm, p, Some(on_ful), Some(on_rej));
}

fn tee_on_read_settled(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let tee_id = this.as_int().unwrap_or(0) as usize;
    let is_err = args.first().copied().and_then(Value::as_int) == Some(1);
    let val = args.get(1).copied().unwrap_or(Value::UNDEFINED);

    let (b1, b2, c1, c2, read_again) = {
        let t = &mut vm.web_streams_state.tee_states[tee_id];
        t.reading = false;
        let ra = t.read_again;
        t.read_again = false;
        (t.branch1_id, t.branch2_id, t.canceled1, t.canceled2, ra)
    };

    if is_err {
        if !c1 {
            readable_error_internal(vm, b1, val);
        }
        if !c2 {
            readable_error_internal(vm, b2, val);
        }
        return Ok(Value::UNDEFINED);
    }

    let done = get_prop_named(vm, val, "done").map_or(true, |v| vm.is_truthy(v));
    if done {
        if !c1 {
            let _ = readable_close_internal(vm, b1);
        }
        if !c2 {
            let _ = readable_close_internal(vm, b2);
        }
        let cp = {
            let t = &mut vm.web_streams_state.tee_states[tee_id];
            if !t.settled_cancel {
                t.settled_cancel = true;
                Some(t.cancel_promise_oid)
            } else {
                None
            }
        };
        if let Some(p_oid) = cp {
            settle_promise_oid(vm, p_oid, PromiseState::Fulfilled, Value::UNDEFINED);
        }
        return Ok(Value::UNDEFINED);
    }

    let chunk = get_prop_named(vm, val, "value").unwrap_or(Value::UNDEFINED);
    if !c1 {
        let _ = readable_enqueue_internal(vm, b1, chunk);
    }
    if !c2 {
        let _ = readable_enqueue_internal(vm, b2, chunk);
    }
    if read_again {
        tee_pull_step(vm, tee_id);
    }
    Ok(Value::UNDEFINED)
}

fn tee_cancel_fn(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let tee_id = this.as_int().unwrap_or(0) as usize;
    let branch_num = args.first().copied().and_then(Value::as_int).unwrap_or(1);
    let reason = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let (both_canceled, r1, r2, reader_val, cp_oid) = {
        let t = &mut vm.web_streams_state.tee_states[tee_id];
        if branch_num == 1 {
            t.canceled1 = true;
            t.reason1 = reason;
        } else {
            t.canceled2 = true;
            t.reason2 = reason;
        }
        (
            t.canceled1 && t.canceled2,
            t.reason1,
            t.reason2,
            t.reader_val,
            t.cancel_promise_oid,
        )
    };
    if both_canceled {
        let already = vm.web_streams_state.tee_states[tee_id].settled_cancel;
        if !already {
            vm.web_streams_state.tee_states[tee_id].settled_cancel = true;
            let composite = Value::from_obj_id(vm.heap.alloc_array(vec![r1, r2]));
            if let Some(rs_id) = get_internal_id(vm, reader_val, KIND_READABLE_READER) {
                let p = readable_cancel_internal(vm, rs_id, composite);
                let on_ful = make_bound_cb(
                    vm,
                    on_cancel_forward,
                    Value::from_int(cp_oid as i32),
                    vec![Value::from_int(0)],
                );
                let on_rej = make_bound_cb(
                    vm,
                    on_cancel_forward,
                    Value::from_int(cp_oid as i32),
                    vec![Value::from_int(1)],
                );
                attach_promise_callbacks(vm, p, Some(on_ful), Some(on_rej));
            } else {
                settle_promise_oid(vm, cp_oid, PromiseState::Fulfilled, Value::UNDEFINED);
            }
        }
    }
    Ok(Value::from_obj_id(cp_oid))
}

fn readable_stream_tee_internal(vm: &mut Vm, rs_oid: u32, rs_id: usize) -> Result<(u32, u32), Value> {
    let reader_oid = acquire_readable_reader(vm, rs_oid, rs_id)?;
    let (cancel_p_oid, _) = vm.alloc_pending_promise();
    let tee_id = vm.web_streams_state.tee_states.len();
    vm.web_streams_state.tee_states.push(TeeStateData {
        reader_val: Value::from_obj_id(reader_oid),
        branch1_id: 0,
        branch2_id: 0,
        reading: false,
        read_again: false,
        canceled1: false,
        canceled2: false,
        reason1: Value::UNDEFINED,
        reason2: Value::UNDEFINED,
        cancel_promise_oid: cancel_p_oid,
        settled_cancel: false,
    });

    let pull1 = make_bound_cb(vm, tee_pull_fn, Value::from_int(tee_id as i32), Vec::new());
    let cancel1 = make_bound_cb(
        vm,
        tee_cancel_fn,
        Value::from_int(tee_id as i32),
        vec![Value::from_int(1)],
    );
    let pull2 = make_bound_cb(vm, tee_pull_fn, Value::from_int(tee_id as i32), Vec::new());
    let cancel2 = make_bound_cb(
        vm,
        tee_cancel_fn,
        Value::from_int(tee_id as i32),
        vec![Value::from_int(2)],
    );

    let (b1_oid, b1_id, _) = alloc_readable_stream_raw(
        vm,
        1.0,
        None,
        Value::UNDEFINED,
        Some(pull1),
        Some(cancel1),
        None,
    );
    let (b2_oid, b2_id, _) = alloc_readable_stream_raw(
        vm,
        1.0,
        None,
        Value::UNDEFINED,
        Some(pull2),
        Some(cancel2),
        None,
    );
    vm.web_streams_state.tee_states[tee_id].branch1_id = b1_id;
    vm.web_streams_state.tee_states[tee_id].branch2_id = b2_id;
    vm.web_streams_state.readable_streams[b1_id].started = true;
    vm.web_streams_state.readable_streams[b2_id].started = true;
    Ok((b1_oid, b2_oid))
}

fn readable_stream_tee(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(rs_id) = get_internal_id(vm, this, KIND_READABLE_STREAM) else {
        return Err(vm.throw_type_error("Illegal invocation: not a ReadableStream"));
    };
    let rs_oid = this.as_obj_id().unwrap();
    let (b1, b2) = readable_stream_tee_internal(vm, rs_oid, rs_id)?;
    Ok(Value::from_obj_id(
        vm.heap
            .alloc_array(vec![Value::from_obj_id(b1), Value::from_obj_id(b2)]),
    ))
}

// --- ReadableStream Async Iterator (`for await (const chunk of stream)`) ---

fn readable_stream_values(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(rs_id) = get_internal_id(vm, this, KIND_READABLE_STREAM) else {
        return Err(vm.throw_type_error("Illegal invocation: not a ReadableStream"));
    };
    let rs_oid = this.as_obj_id().unwrap();
    let prevent_cancel = if let Some(&opts) = args.first() {
        if opts.is_obj() {
            let v = get_prop_named(vm, opts, "preventCancel")?;
            vm.is_truthy(v)
        } else {
            false
        }
    } else {
        false
    };
    let reader_oid = acquire_readable_reader(vm, rs_oid, rs_id)?;
    let proto = ensure_readable_async_iter_proto(vm);
    let it_id = vm.web_streams_state.readable_async_iters.len();
    vm.web_streams_state
        .readable_async_iters
        .push(ReadableAsyncIterData {
            reader_val: Value::from_obj_id(reader_oid),
            prevent_cancel,
            finished: false,
        });
    let oid = alloc_instance(vm, proto, KIND_READABLE_ASYNC_ITER, it_id);
    Ok(Value::from_obj_id(oid))
}

fn on_async_iter_read_settled(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let it_id = this.as_int().unwrap_or(0) as usize;
    let p_oid = args.first().copied().and_then(Value::as_int).unwrap_or(0) as u32;
    let is_err = args.get(1).copied().and_then(Value::as_int) == Some(1);
    let val = args.get(2).copied().unwrap_or(Value::UNDEFINED);

    if is_err {
        let reader_val = {
            let it = &mut vm.web_streams_state.readable_async_iters[it_id];
            it.finished = true;
            it.reader_val
        };
        if let Some(rs_id) = get_internal_id(vm, reader_val, KIND_READABLE_READER) {
            readable_reader_release_lock_internal(vm, reader_val.as_obj_id().unwrap(), rs_id);
        }
        settle_promise_oid(vm, p_oid, PromiseState::Rejected, val);
        return Ok(Value::UNDEFINED);
    }

    let done = get_prop_named(vm, val, "done").map_or(true, |v| vm.is_truthy(v));
    if done {
        let reader_val = {
            let it = &mut vm.web_streams_state.readable_async_iters[it_id];
            it.finished = true;
            it.reader_val
        };
        if let Some(rs_id) = get_internal_id(vm, reader_val, KIND_READABLE_READER) {
            readable_reader_release_lock_internal(vm, reader_val.as_obj_id().unwrap(), rs_id);
        }
    }
    settle_promise_oid(vm, p_oid, PromiseState::Fulfilled, val);
    Ok(Value::UNDEFINED)
}

fn readable_async_iter_next(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(it_id) = get_internal_id(vm, this, KIND_READABLE_ASYNC_ITER) else {
        let err = vm.throw_type_error("Illegal invocation: not a ReadableStream async iterator");
        return Ok(vm.alloc_rejected_promise(err));
    };
    let (finished, reader_val) = {
        let it = &vm.web_streams_state.readable_async_iters[it_id];
        (it.finished, it.reader_val)
    };
    if finished {
        let res = make_iter_result(vm, Value::UNDEFINED, true);
        return Ok(vm.alloc_resolved_promise(res));
    }
    let Some(rs_id) = get_internal_id(vm, reader_val, KIND_READABLE_READER) else {
        let res = make_iter_result(vm, Value::UNDEFINED, true);
        return Ok(vm.alloc_resolved_promise(res));
    };
    let read_p = readable_reader_read_internal(vm, reader_val.as_obj_id().unwrap(), rs_id);
    let (out_p, _) = vm.alloc_pending_promise();
    let on_ful = make_bound_cb(
        vm,
        on_async_iter_read_settled,
        Value::from_int(it_id as i32),
        vec![Value::from_int(out_p as i32), Value::from_int(0)],
    );
    let on_rej = make_bound_cb(
        vm,
        on_async_iter_read_settled,
        Value::from_int(it_id as i32),
        vec![Value::from_int(out_p as i32), Value::from_int(1)],
    );
    attach_promise_callbacks(vm, read_p, Some(on_ful), Some(on_rej));
    Ok(Value::from_obj_id(out_p))
}

fn readable_async_iter_return(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(it_id) = get_internal_id(vm, this, KIND_READABLE_ASYNC_ITER) else {
        let err = vm.throw_type_error("Illegal invocation: not a ReadableStream async iterator");
        return Ok(vm.alloc_rejected_promise(err));
    };
    let ret_val = args.first().copied().unwrap_or(Value::UNDEFINED);
    let (already_done, prevent_cancel, reader_val) = {
        let it = &mut vm.web_streams_state.readable_async_iters[it_id];
        let a = it.finished;
        it.finished = true;
        (a, it.prevent_cancel, it.reader_val)
    };
    if !already_done {
        if let Some(rs_id) = get_internal_id(vm, reader_val, KIND_READABLE_READER) {
            if !prevent_cancel {
                let _ = readable_cancel_internal(vm, rs_id, ret_val);
            }
            readable_reader_release_lock_internal(vm, reader_val.as_obj_id().unwrap(), rs_id);
        }
    }
    let res = make_iter_result(vm, ret_val, true);
    Ok(vm.alloc_resolved_promise(res))
}

// --- `pipeTo` & `pipeThrough` ---

fn pipe_finish(vm: &mut Vm, pipe_id: usize, err: Option<Value>, cancel_src: bool, abort_dst: bool) {
    let (already_done, reader_val, writer_val, prevent_close, prevent_abort, prevent_cancel, p_oid) = {
        let p = &mut vm.web_streams_state.pipe_states[pipe_id];
        if p.done {
            return;
        }
        p.done = true;
        (
            false,
            p.reader_val,
            p.writer_val,
            p.prevent_close,
            p.prevent_abort,
            p.prevent_cancel,
            p.result_promise_oid,
        )
    };
    if already_done {
        return;
    }

    if let Some(e) = err {
        if abort_dst && !prevent_abort {
            if let Some(ws_id) = get_internal_id(vm, writer_val, KIND_WRITABLE_WRITER) {
                let _ = writable_abort_internal(vm, ws_id, e);
            }
        }
        if cancel_src && !prevent_cancel {
            if let Some(rs_id) = get_internal_id(vm, reader_val, KIND_READABLE_READER) {
                let _ = readable_cancel_internal(vm, rs_id, e);
            }
        }
        if let Some(rs_id) = get_internal_id(vm, reader_val, KIND_READABLE_READER) {
            readable_reader_release_lock_internal(vm, reader_val.as_obj_id().unwrap(), rs_id);
        }
        if let Some(ws_id) = get_internal_id(vm, writer_val, KIND_WRITABLE_WRITER) {
            writable_writer_release_lock_internal(vm, writer_val.as_obj_id().unwrap(), ws_id);
        }
        settle_promise_oid(vm, p_oid, PromiseState::Rejected, e);
        return;
    }

    // Normal close
    if let Some(rs_id) = get_internal_id(vm, reader_val, KIND_READABLE_READER) {
        readable_reader_release_lock_internal(vm, reader_val.as_obj_id().unwrap(), rs_id);
    }
    if !prevent_close {
        if let Some(ws_id) = get_internal_id(vm, writer_val, KIND_WRITABLE_WRITER) {
            let close_p = writable_close_internal(vm, ws_id);
            let on_ful = make_bound_cb(
                vm,
                pipe_on_close_settled,
                Value::from_int(pipe_id as i32),
                vec![Value::from_int(0)],
            );
            let on_rej = make_bound_cb(
                vm,
                pipe_on_close_settled,
                Value::from_int(pipe_id as i32),
                vec![Value::from_int(1)],
            );
            attach_promise_callbacks(vm, close_p, Some(on_ful), Some(on_rej));
            return;
        }
    }
    if let Some(ws_id) = get_internal_id(vm, writer_val, KIND_WRITABLE_WRITER) {
        writable_writer_release_lock_internal(vm, writer_val.as_obj_id().unwrap(), ws_id);
    }
    settle_promise_oid(vm, p_oid, PromiseState::Fulfilled, Value::UNDEFINED);
}

fn pipe_on_close_settled(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let pipe_id = this.as_int().unwrap_or(0) as usize;
    let is_err = args.first().copied().and_then(Value::as_int) == Some(1);
    let val = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let (writer_val, p_oid) = {
        let p = &vm.web_streams_state.pipe_states[pipe_id];
        (p.writer_val, p.result_promise_oid)
    };
    if let Some(ws_id) = get_internal_id(vm, writer_val, KIND_WRITABLE_WRITER) {
        writable_writer_release_lock_internal(vm, writer_val.as_obj_id().unwrap(), ws_id);
    }
    if is_err {
        settle_promise_oid(vm, p_oid, PromiseState::Rejected, val);
    } else {
        settle_promise_oid(vm, p_oid, PromiseState::Fulfilled, Value::UNDEFINED);
    }
    Ok(Value::UNDEFINED)
}

fn pipe_pump_next(vm: &mut Vm, pipe_id: usize) {
    let (done, signal_id, reader_val) = {
        let p = &vm.web_streams_state.pipe_states[pipe_id];
        (p.done, p.signal_id, p.reader_val)
    };
    if done {
        return;
    }
    if let Some(sid) = signal_id {
        check_signal_timeout(vm, sid);
        if vm.web_streams_state.signals[sid].aborted {
            let reason = vm.web_streams_state.signals[sid].reason;
            pipe_finish(vm, pipe_id, Some(reason), true, true);
            return;
        }
    }
    let Some(rs_id) = get_internal_id(vm, reader_val, KIND_READABLE_READER) else {
        pipe_finish(vm, pipe_id, None, false, false);
        return;
    };
    let read_p = readable_reader_read_internal(vm, reader_val.as_obj_id().unwrap(), rs_id);
    let on_ful = make_bound_cb(
        vm,
        pipe_on_read,
        Value::from_int(pipe_id as i32),
        vec![Value::from_int(0)],
    );
    let on_rej = make_bound_cb(
        vm,
        pipe_on_read,
        Value::from_int(pipe_id as i32),
        vec![Value::from_int(1)],
    );
    attach_promise_callbacks(vm, read_p, Some(on_ful), Some(on_rej));
}

fn pipe_on_read(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let pipe_id = this.as_int().unwrap_or(0) as usize;
    let is_err = args.first().copied().and_then(Value::as_int) == Some(1);
    let val = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    if vm.web_streams_state.pipe_states[pipe_id].done {
        return Ok(Value::UNDEFINED);
    }
    if is_err {
        pipe_finish(vm, pipe_id, Some(val), false, true);
        return Ok(Value::UNDEFINED);
    }
    let done = get_prop_named(vm, val, "done").map_or(true, |v| vm.is_truthy(v));
    if done {
        pipe_finish(vm, pipe_id, None, false, false);
        return Ok(Value::UNDEFINED);
    }
    let chunk = get_prop_named(vm, val, "value").unwrap_or(Value::UNDEFINED);
    let writer_val = vm.web_streams_state.pipe_states[pipe_id].writer_val;
    let Some(ws_id) = get_internal_id(vm, writer_val, KIND_WRITABLE_WRITER) else {
        let err = vm.throw_type_error("WritableStream writer unavailable during pipeTo");
        pipe_finish(vm, pipe_id, Some(err), true, false);
        return Ok(Value::UNDEFINED);
    };
    let write_p = writable_writer_write_internal(vm, writer_val.as_obj_id().unwrap(), ws_id, chunk);
    let on_ful = make_bound_cb(
        vm,
        pipe_on_write,
        Value::from_int(pipe_id as i32),
        vec![Value::from_int(0)],
    );
    let on_rej = make_bound_cb(
        vm,
        pipe_on_write,
        Value::from_int(pipe_id as i32),
        vec![Value::from_int(1)],
    );
    attach_promise_callbacks(vm, write_p, Some(on_ful), Some(on_rej));
    Ok(Value::UNDEFINED)
}

fn pipe_on_write(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let pipe_id = this.as_int().unwrap_or(0) as usize;
    let is_err = args.first().copied().and_then(Value::as_int) == Some(1);
    let val = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    if vm.web_streams_state.pipe_states[pipe_id].done {
        return Ok(Value::UNDEFINED);
    }
    if is_err {
        pipe_finish(vm, pipe_id, Some(val), true, false);
        return Ok(Value::UNDEFINED);
    }
    pipe_pump_next(vm, pipe_id);
    Ok(Value::UNDEFINED)
}

fn pipe_on_abort_signal(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let pipe_id = this.as_int().unwrap_or(0) as usize;
    let sig_id = vm.web_streams_state.pipe_states[pipe_id].signal_id;
    let reason = sig_id
        .map(|s| vm.web_streams_state.signals[s].reason)
        .unwrap_or_else(|| make_dom_error(vm, "AbortError", "The operation was aborted."));
    pipe_finish(vm, pipe_id, Some(reason), true, true);
    Ok(Value::UNDEFINED)
}

fn pipe_to_internal(
    vm: &mut Vm,
    rs_oid: u32,
    rs_id: usize,
    dest: Value,
    options: Value,
) -> Value {
    let Some(ws_id) = get_internal_id(vm, dest, KIND_WRITABLE_STREAM) else {
        let err = vm.throw_type_error("pipeTo destination must be a WritableStream");
        return vm.alloc_rejected_promise(err);
    };
    if vm.web_streams_state.readable_streams[rs_id]
        .locked_reader_oid
        .is_some()
    {
        let err = vm.throw_type_error("Cannot pipeTo a locked ReadableStream");
        return vm.alloc_rejected_promise(err);
    }
    if vm.web_streams_state.writable_streams[ws_id]
        .locked_writer_oid
        .is_some()
    {
        let err = vm.throw_type_error("Cannot pipeTo a locked WritableStream");
        return vm.alloc_rejected_promise(err);
    }

    let mut prevent_close = false;
    let mut prevent_abort = false;
    let mut prevent_cancel = false;
    let mut signal_id: Option<usize> = None;

    if !options.is_nullish() {
        if !options.is_obj() {
            let err = vm.throw_type_error("pipeTo options must be an object");
            return vm.alloc_rejected_promise(err);
        }
        if let Ok(v) = get_prop_named(vm, options, "preventClose") {
            prevent_close = vm.is_truthy(v);
        }
        if let Ok(v) = get_prop_named(vm, options, "preventAbort") {
            prevent_abort = vm.is_truthy(v);
        }
        if let Ok(v) = get_prop_named(vm, options, "preventCancel") {
            prevent_cancel = vm.is_truthy(v);
        }
        if let Ok(sv) = get_prop_named(vm, options, "signal") {
            if !sv.is_undefined() {
                if let Some(sid) = get_internal_id(vm, sv, KIND_ABORT_SIGNAL) {
                    signal_id = Some(sid);
                } else {
                    let err = vm.throw_type_error("pipeTo options.signal must be an AbortSignal");
                    return vm.alloc_rejected_promise(err);
                }
            }
        }
    }

    let reader_oid = match acquire_readable_reader(vm, rs_oid, rs_id) {
        Ok(oid) => oid,
        Err(e) => return vm.alloc_rejected_promise(e),
    };
    let ws_oid = dest.as_obj_id().unwrap();
    let writer_oid = match acquire_writable_writer(vm, ws_oid, ws_id) {
        Ok(oid) => oid,
        Err(e) => {
            readable_reader_release_lock_internal(vm, reader_oid, rs_id);
            return vm.alloc_rejected_promise(e);
        }
    };

    let (result_p_oid, _) = vm.alloc_pending_promise();
    let pipe_id = vm.web_streams_state.pipe_states.len();
    vm.web_streams_state.pipe_states.push(PipeStateData {
        reader_val: Value::from_obj_id(reader_oid),
        writer_val: Value::from_obj_id(writer_oid),
        prevent_close,
        prevent_abort,
        prevent_cancel,
        signal_id,
        done: false,
        result_promise_oid: result_p_oid,
    });

    if let Some(sid) = signal_id {
        check_signal_timeout(vm, sid);
        if vm.web_streams_state.signals[sid].aborted {
            let reason = vm.web_streams_state.signals[sid].reason;
            pipe_finish(vm, pipe_id, Some(reason), true, true);
            return Value::from_obj_id(result_p_oid);
        }
        let on_abort = make_bound_cb(
            vm,
            pipe_on_abort_signal,
            Value::from_int(pipe_id as i32),
            Vec::new(),
        );
        vm.web_streams_state.signals[sid]
            .listeners
            .push(AbortListener { callback: on_abort });
    }

    pipe_pump_next(vm, pipe_id);
    Value::from_obj_id(result_p_oid)
}

fn readable_stream_pipe_to(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(rs_id) = get_internal_id(vm, this, KIND_READABLE_STREAM) else {
        let err = vm.throw_type_error("Illegal invocation: not a ReadableStream");
        return Ok(vm.alloc_rejected_promise(err));
    };
    let dest = args.first().copied().unwrap_or(Value::UNDEFINED);
    let opts = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    Ok(pipe_to_internal(vm, this.as_obj_id().unwrap(), rs_id, dest, opts))
}

fn readable_stream_pipe_through(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(rs_id) = get_internal_id(vm, this, KIND_READABLE_STREAM) else {
        return Err(vm.throw_type_error("Illegal invocation: not a ReadableStream"));
    };
    let transform = args.first().copied().unwrap_or(Value::UNDEFINED);
    if !transform.is_obj() {
        return Err(vm.throw_type_error("pipeThrough requires a { readable, writable } object"));
    }
    let readable = get_prop_named(vm, transform, "readable")?;
    let writable = get_prop_named(vm, transform, "writable")?;
    if get_internal_id(vm, readable, KIND_READABLE_STREAM).is_none() {
        return Err(vm.throw_type_error("pipeThrough: transform.readable must be a ReadableStream"));
    }
    if get_internal_id(vm, writable, KIND_WRITABLE_STREAM).is_none() {
        return Err(vm.throw_type_error("pipeThrough: transform.writable must be a WritableStream"));
    }
    if vm.web_streams_state.readable_streams[rs_id]
        .locked_reader_oid
        .is_some()
    {
        return Err(vm.throw_type_error("Cannot pipeThrough a locked ReadableStream"));
    }
    let ws_id = get_internal_id(vm, writable, KIND_WRITABLE_STREAM).unwrap();
    if vm.web_streams_state.writable_streams[ws_id]
        .locked_writer_oid
        .is_some()
    {
        return Err(vm.throw_type_error("pipeThrough: transform.writable is locked"));
    }
    let opts = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let _ = pipe_to_internal(vm, this.as_obj_id().unwrap(), rs_id, writable, opts);
    Ok(readable)
}

// ============================================================================
// 7. `WritableStream` & `WritableStreamDefaultWriter` (WHATWG Streams)
// ============================================================================

fn ensure_writable_controller_proto(vm: &mut Vm) -> u32 {
    if vm.web_streams_state.writable_controller_proto != 0 {
        return vm.web_streams_state.writable_controller_proto;
    }
    let proto = vm.heap.alloc_plain_obj();
    vm.heap.mark_as_proto(proto);
    vm.web_streams_state.writable_controller_proto = proto;
    def_fn_named_len(vm, proto, "error", 0, writable_controller_error);
    let k_tag = sym_key_atom(vm, SYM_TO_STRING_TAG);
    let tv = Value::from_str_id(vm.heap.alloc_str("WritableStreamDefaultController"));
    vm.heap.set_own_prop(proto, k_tag, tv);
    set_prop_attrs(vm, proto, k_tag, false, false, true);
    proto
}

fn ensure_writable_writer_proto(vm: &mut Vm) -> u32 {
    if vm.web_streams_state.writable_writer_proto != 0 {
        return vm.web_streams_state.writable_writer_proto;
    }
    let proto = vm.heap.alloc_plain_obj();
    vm.heap.mark_as_proto(proto);
    vm.web_streams_state.writable_writer_proto = proto;
    def_accessor(vm, proto, "closed", Some(writable_writer_closed), None);
    def_accessor(vm, proto, "ready", Some(writable_writer_ready), None);
    def_accessor(
        vm,
        proto,
        "desiredSize",
        Some(writable_writer_desired_size),
        None,
    );
    def_fn_named_len(vm, proto, "write", 0, writable_writer_write);
    def_fn_named_len(vm, proto, "close", 0, writable_writer_close);
    def_fn_named_len(vm, proto, "abort", 0, writable_writer_abort);
    def_fn_named_len(vm, proto, "releaseLock", 0, writable_writer_release_lock);
    let k_tag = sym_key_atom(vm, SYM_TO_STRING_TAG);
    let tv = Value::from_str_id(vm.heap.alloc_str("WritableStreamDefaultWriter"));
    vm.heap.set_own_prop(proto, k_tag, tv);
    set_prop_attrs(vm, proto, k_tag, false, false, true);
    proto
}

fn ensure_writable_stream_proto(vm: &mut Vm) -> u32 {
    if vm.web_streams_state.writable_stream_proto != 0 {
        return vm.web_streams_state.writable_stream_proto;
    }
    let proto = vm.heap.alloc_plain_obj();
    vm.web_streams_state.writable_stream_proto = proto;
    def_accessor(vm, proto, "locked", Some(writable_stream_locked), None);
    def_fn_named_len(vm, proto, "getWriter", 0, writable_stream_get_writer);
    def_fn_named_len(vm, proto, "abort", 0, writable_stream_abort);
    def_fn_named_len(vm, proto, "close", 0, writable_stream_close);
    let ctor = vm.web_streams_state.writable_stream_ctor;
    finalize_lazy_proto(vm, ctor, proto, "WritableStream");
    proto
}

fn alloc_writable_stream_raw(
    vm: &mut Vm,
    high_water_mark: f64,
    size_fn: Option<Value>,
    sink_obj: Value,
    write_fn: Option<Value>,
    close_fn: Option<Value>,
    abort_fn: Option<Value>,
) -> (u32, usize, u32) {
    let ws_proto = ensure_writable_stream_proto(vm);
    let ctrl_proto = ensure_writable_controller_proto(vm);
    let ws_id = vm.web_streams_state.writable_streams.len();
    let ctrl_oid = alloc_instance(vm, ctrl_proto, KIND_WRITABLE_CONTROLLER, ws_id);
    vm.web_streams_state
        .writable_streams
        .push(WritableStreamData {
            state: WritableState::Writable,
            high_water_mark,
            size_fn,
            queue_total_size: 0.0,
            sink_obj,
            write_fn,
            close_fn,
            abort_fn,
            started: false,
            locked_writer_oid: None,
            writer_closed_promise_oid: None,
            writer_ready_promise_oid: None,
            controller_oid: ctrl_oid,
        });
    let ws_oid = alloc_instance(vm, ws_proto, KIND_WRITABLE_STREAM, ws_id);
    let k_owner = vm.interner.intern(K_WS_OWNER);
    vm.heap
        .set_own_prop(ctrl_oid, k_owner, Value::from_obj_id(ws_oid));
    (ws_oid, ws_id, ctrl_oid)
}

fn writable_error_internal(vm: &mut Vm, ws_id: usize, err: Value) {
    let (closed_p, ready_p) = {
        let ws = &mut vm.web_streams_state.writable_streams[ws_id];
        if matches!(ws.state, WritableState::Closed | WritableState::Errored(_)) {
            return;
        }
        ws.state = WritableState::Errored(err);
        ws.queue_total_size = 0.0;
        ws.sink_obj = Value::UNDEFINED;
        ws.write_fn = None;
        ws.close_fn = None;
        ws.abort_fn = None;
        ws.size_fn = None;
        (ws.writer_closed_promise_oid, ws.writer_ready_promise_oid)
    };
    if let Some(cp) = closed_p {
        settle_promise_oid(vm, cp, PromiseState::Rejected, err);
    }
    if let Some(rp) = ready_p {
        settle_promise_oid(vm, rp, PromiseState::Rejected, err);
    }
}

fn on_writable_start_settled(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let ws_id = this.as_int().unwrap_or(0) as usize;
    let is_err = args.first().copied().and_then(Value::as_int) == Some(1);
    if is_err {
        let err = args.get(1).copied().unwrap_or(Value::UNDEFINED);
        writable_error_internal(vm, ws_id, err);
    } else if ws_id < vm.web_streams_state.writable_streams.len() {
        vm.web_streams_state.writable_streams[ws_id].started = true;
    }
    Ok(Value::UNDEFINED)
}

fn writable_stream_ctor(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let sink = args.first().copied().unwrap_or(Value::UNDEFINED);
    let strategy = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let (hwm, size_fn) = extract_strategy(vm, strategy, 1.0)?;

    let start_fn = get_optional_method(vm, sink, "start")?;
    let write_fn = get_optional_method(vm, sink, "write")?;
    let close_fn = get_optional_method(vm, sink, "close")?;
    let abort_fn = get_optional_method(vm, sink, "abort")?;

    let (ws_oid, ws_id, ctrl_oid) =
        alloc_writable_stream_raw(vm, hwm, size_fn, sink, write_fn, close_fn, abort_fn);

    if let Some(sf) = start_fn {
        let ret = vm.call_value(sf, sink, &[Value::from_obj_id(ctrl_oid)])?;
        let is_promise_or_thenable = ret.as_obj_id().is_some_and(|oid| {
            vm.heap.objects[oid as usize].kind == ObjKind::Promise
                || get_prop_named(vm, ret, "then").is_ok_and(|t| is_callable(vm, t))
        });
        if is_promise_or_thenable {
            let on_ful = make_bound_cb(
                vm,
                on_writable_start_settled,
                Value::from_int(ws_id as i32),
                vec![Value::from_int(0)],
            );
            let on_rej = make_bound_cb(
                vm,
                on_writable_start_settled,
                Value::from_int(ws_id as i32),
                vec![Value::from_int(1)],
            );
            attach_promise_callbacks(vm, ret, Some(on_ful), Some(on_rej));
        } else {
            vm.web_streams_state.writable_streams[ws_id].started = true;
        }
    } else {
        vm.web_streams_state.writable_streams[ws_id].started = true;
    }

    Ok(Value::from_obj_id(ws_oid))
}

fn writable_controller_error(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(ws_id) = get_internal_id(vm, this, KIND_WRITABLE_CONTROLLER) else {
        return Err(vm.throw_type_error("Illegal invocation: not a WritableStreamDefaultController"));
    };
    let err = args.first().copied().unwrap_or(Value::UNDEFINED);
    writable_error_internal(vm, ws_id, err);
    Ok(Value::UNDEFINED)
}

fn writable_stream_locked(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(ws_id) = get_internal_id(vm, this, KIND_WRITABLE_STREAM) else {
        return Err(vm.throw_type_error("Illegal invocation: not a WritableStream"));
    };
    Ok(Value::from_bool(
        vm.web_streams_state.writable_streams[ws_id]
            .locked_writer_oid
            .is_some(),
    ))
}

fn acquire_writable_writer(vm: &mut Vm, ws_oid: u32, ws_id: usize) -> Result<u32, Value> {
    if vm.web_streams_state.writable_streams[ws_id]
        .locked_writer_oid
        .is_some()
    {
        return Err(vm.throw_type_error("WritableStream is already locked to a writer"));
    }
    let proto = ensure_writable_writer_proto(vm);
    let writer_oid = alloc_instance(vm, proto, KIND_WRITABLE_WRITER, ws_id);
    let k_owner = vm.interner.intern(K_WS_OWNER);
    vm.heap
        .set_own_prop(writer_oid, k_owner, Value::from_obj_id(ws_oid));

    let (closed_p_oid, ready_p_oid) = match vm.web_streams_state.writable_streams[ws_id].state {
        WritableState::Writable => {
            let cp = vm.alloc_pending_promise().0;
            let rp = vm
                .alloc_resolved_promise(Value::UNDEFINED)
                .as_obj_id()
                .unwrap();
            (cp, rp)
        }
        WritableState::Closing => {
            let cp = vm.alloc_pending_promise().0;
            let rp = vm.alloc_pending_promise().0;
            (cp, rp)
        }
        WritableState::Closed => {
            let cp = vm
                .alloc_resolved_promise(Value::UNDEFINED)
                .as_obj_id()
                .unwrap();
            let rp = vm
                .alloc_resolved_promise(Value::UNDEFINED)
                .as_obj_id()
                .unwrap();
            (cp, rp)
        }
        WritableState::Errored(e) => {
            let cp = vm.alloc_rejected_promise(e).as_obj_id().unwrap();
            let rp = vm.alloc_rejected_promise(e).as_obj_id().unwrap();
            (cp, rp)
        }
    };
    let k_closed = vm.interner.intern("\x01w_closed");
    let k_ready = vm.interner.intern("\x01w_ready");
    vm.heap
        .set_own_prop(writer_oid, k_closed, Value::from_obj_id(closed_p_oid));
    vm.heap
        .set_own_prop(writer_oid, k_ready, Value::from_obj_id(ready_p_oid));

    let ws = &mut vm.web_streams_state.writable_streams[ws_id];
    ws.locked_writer_oid = Some(writer_oid);
    ws.writer_closed_promise_oid = Some(closed_p_oid);
    ws.writer_ready_promise_oid = Some(ready_p_oid);
    Ok(writer_oid)
}

fn writable_stream_get_writer(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(ws_id) = get_internal_id(vm, this, KIND_WRITABLE_STREAM) else {
        return Err(vm.throw_type_error("Illegal invocation: not a WritableStream"));
    };
    let writer_oid = acquire_writable_writer(vm, this.as_obj_id().unwrap(), ws_id)?;
    Ok(Value::from_obj_id(writer_oid))
}

fn on_writable_write_settled(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let ws_id = this.as_int().unwrap_or(0) as usize;
    let out_p = args.first().copied().and_then(Value::as_int).unwrap_or(0) as u32;
    let chunk_sz = args.get(1).copied().and_then(Value::as_number).unwrap_or(1.0);
    let is_err = args.get(2).copied().and_then(Value::as_int) == Some(1);
    let val = args.get(3).copied().unwrap_or(Value::UNDEFINED);

    if ws_id < vm.web_streams_state.writable_streams.len() {
        let ws = &mut vm.web_streams_state.writable_streams[ws_id];
        ws.queue_total_size = (ws.queue_total_size - chunk_sz).max(0.0);
    }
    if is_err {
        writable_error_internal(vm, ws_id, val);
        settle_promise_oid(vm, out_p, PromiseState::Rejected, val);
    } else {
        settle_promise_oid(vm, out_p, PromiseState::Fulfilled, Value::UNDEFINED);
    }
    Ok(Value::UNDEFINED)
}

fn writable_writer_write_internal(
    vm: &mut Vm,
    writer_oid: u32,
    ws_id: usize,
    chunk: Value,
) -> Value {
    if vm.web_streams_state.writable_streams[ws_id].locked_writer_oid != Some(writer_oid) {
        let err = vm.throw_type_error("This writer has released its lock on the WritableStream");
        return vm.alloc_rejected_promise(err);
    }
    match vm.web_streams_state.writable_streams[ws_id].state {
        WritableState::Closed | WritableState::Closing => {
            let err = vm.throw_type_error("Cannot write to a closed or closing WritableStream");
            return vm.alloc_rejected_promise(err);
        }
        WritableState::Errored(e) => return vm.alloc_rejected_promise(e),
        WritableState::Writable => {}
    }

    let (size_fn, write_fn, sink_obj, ctrl_oid) = {
        let ws = &vm.web_streams_state.writable_streams[ws_id];
        (ws.size_fn, ws.write_fn, ws.sink_obj, ws.controller_oid)
    };
    let sz = match compute_chunk_size(vm, size_fn, chunk) {
        Ok(s) => s,
        Err(e) => {
            writable_error_internal(vm, ws_id, e);
            return vm.alloc_rejected_promise(e);
        }
    };
    vm.web_streams_state.writable_streams[ws_id].queue_total_size += sz;

    let Some(wf) = write_fn else {
        vm.web_streams_state.writable_streams[ws_id].queue_total_size =
            (vm.web_streams_state.writable_streams[ws_id].queue_total_size - sz).max(0.0);
        return vm.alloc_resolved_promise(Value::UNDEFINED);
    };

    match vm.call_value(wf, sink_obj, &[chunk, Value::from_obj_id(ctrl_oid)]) {
        Err(e) => {
            vm.web_streams_state.writable_streams[ws_id].queue_total_size =
                (vm.web_streams_state.writable_streams[ws_id].queue_total_size - sz).max(0.0);
            writable_error_internal(vm, ws_id, e);
            vm.alloc_rejected_promise(e)
        }
        Ok(ret) => {
            let is_promise_or_thenable = ret.as_obj_id().is_some_and(|oid| {
                vm.heap.objects[oid as usize].kind == ObjKind::Promise
                    || get_prop_named(vm, ret, "then").is_ok_and(|t| is_callable(vm, t))
            });
            if is_promise_or_thenable {
                let (out_p, _) = vm.alloc_pending_promise();
                let on_ful = make_bound_cb(
                    vm,
                    on_writable_write_settled,
                    Value::from_int(ws_id as i32),
                    vec![
                        Value::from_int(out_p as i32),
                        Value::from_number(sz),
                        Value::from_int(0),
                    ],
                );
                let on_rej = make_bound_cb(
                    vm,
                    on_writable_write_settled,
                    Value::from_int(ws_id as i32),
                    vec![
                        Value::from_int(out_p as i32),
                        Value::from_number(sz),
                        Value::from_int(1),
                    ],
                );
                attach_promise_callbacks(vm, ret, Some(on_ful), Some(on_rej));
                Value::from_obj_id(out_p)
            } else {
                vm.web_streams_state.writable_streams[ws_id].queue_total_size =
                    (vm.web_streams_state.writable_streams[ws_id].queue_total_size - sz).max(0.0);
                // If `write` called `controller.error(e)` synchronously, reject!
                if let WritableState::Errored(e) =
                    vm.web_streams_state.writable_streams[ws_id].state
                {
                    return vm.alloc_rejected_promise(e);
                }
                vm.alloc_resolved_promise(Value::UNDEFINED)
            }
        }
    }
}

fn on_writable_close_settled(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let ws_id = this.as_int().unwrap_or(0) as usize;
    let out_p = args.first().copied().and_then(Value::as_int).unwrap_or(0) as u32;
    let is_err = args.get(1).copied().and_then(Value::as_int) == Some(1);
    let val = args.get(2).copied().unwrap_or(Value::UNDEFINED);

    if is_err {
        writable_error_internal(vm, ws_id, val);
        settle_promise_oid(vm, out_p, PromiseState::Rejected, val);
    } else {
        let closed_p = {
            let ws = &mut vm.web_streams_state.writable_streams[ws_id];
            ws.state = WritableState::Closed;
            ws.queue_total_size = 0.0;
            ws.sink_obj = Value::UNDEFINED;
            ws.write_fn = None;
            ws.close_fn = None;
            ws.abort_fn = None;
            ws.size_fn = None;
            ws.writer_closed_promise_oid
        };
        if let Some(cp) = closed_p {
            settle_promise_oid(vm, cp, PromiseState::Fulfilled, Value::UNDEFINED);
        }
        settle_promise_oid(vm, out_p, PromiseState::Fulfilled, Value::UNDEFINED);
    }
    Ok(Value::UNDEFINED)
}

fn writable_close_internal(vm: &mut Vm, ws_id: usize) -> Value {
    match vm.web_streams_state.writable_streams[ws_id].state {
        WritableState::Closed => {
            let err = vm.throw_type_error("Cannot close a WritableStream that is already closed");
            return vm.alloc_rejected_promise(err);
        }
        WritableState::Closing => {
            let err = vm.throw_type_error("Cannot close a WritableStream that is already closing");
            return vm.alloc_rejected_promise(err);
        }
        WritableState::Errored(e) => return vm.alloc_rejected_promise(e),
        WritableState::Writable => {}
    }
    let (close_fn, sink_obj) = {
        let ws = &mut vm.web_streams_state.writable_streams[ws_id];
        ws.state = WritableState::Closing;
        (ws.close_fn.take(), ws.sink_obj)
    };
    let (out_p, _) = vm.alloc_pending_promise();
    if let Some(cf) = close_fn {
        match vm.call_value(cf, sink_obj, &[]) {
            Err(e) => {
                writable_error_internal(vm, ws_id, e);
                settle_promise_oid(vm, out_p, PromiseState::Rejected, e);
            }
            Ok(ret) => {
                let on_ful = make_bound_cb(
                    vm,
                    on_writable_close_settled,
                    Value::from_int(ws_id as i32),
                    vec![Value::from_int(out_p as i32), Value::from_int(0)],
                );
                let on_rej = make_bound_cb(
                    vm,
                    on_writable_close_settled,
                    Value::from_int(ws_id as i32),
                    vec![Value::from_int(out_p as i32), Value::from_int(1)],
                );
                attach_promise_callbacks(vm, ret, Some(on_ful), Some(on_rej));
            }
        }
    } else {
        let _ = on_writable_close_settled(
            vm,
            Value::from_int(ws_id as i32),
            &[Value::from_int(out_p as i32), Value::from_int(0)],
        );
    }
    Value::from_obj_id(out_p)
}

fn writable_abort_internal(vm: &mut Vm, ws_id: usize, reason: Value) -> Value {
    match vm.web_streams_state.writable_streams[ws_id].state {
        WritableState::Closed => return vm.alloc_resolved_promise(Value::UNDEFINED),
        WritableState::Errored(e) => return vm.alloc_rejected_promise(e),
        WritableState::Writable | WritableState::Closing => {}
    }
    let (abort_fn, sink_obj) = {
        let ws = &mut vm.web_streams_state.writable_streams[ws_id];
        (ws.abort_fn.take(), ws.sink_obj)
    };
    writable_error_internal(vm, ws_id, reason);
    if let Some(af) = abort_fn {
        match vm.call_value(af, sink_obj, &[reason]) {
            Err(e) => vm.alloc_rejected_promise(e),
            Ok(ret) => {
                let (p_oid, _) = vm.alloc_pending_promise();
                let on_ful = make_bound_cb(
                    vm,
                    on_cancel_forward,
                    Value::from_int(p_oid as i32),
                    vec![Value::from_int(0)],
                );
                let on_rej = make_bound_cb(
                    vm,
                    on_cancel_forward,
                    Value::from_int(p_oid as i32),
                    vec![Value::from_int(1)],
                );
                attach_promise_callbacks(vm, ret, Some(on_ful), Some(on_rej));
                Value::from_obj_id(p_oid)
            }
        }
    } else {
        vm.alloc_resolved_promise(Value::UNDEFINED)
    }
}

fn writable_stream_abort(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(ws_id) = get_internal_id(vm, this, KIND_WRITABLE_STREAM) else {
        let err = vm.throw_type_error("Illegal invocation: not a WritableStream");
        return Ok(vm.alloc_rejected_promise(err));
    };
    if vm.web_streams_state.writable_streams[ws_id]
        .locked_writer_oid
        .is_some()
    {
        let err = vm.throw_type_error("Cannot abort a locked WritableStream");
        return Ok(vm.alloc_rejected_promise(err));
    }
    let reason = args.first().copied().unwrap_or(Value::UNDEFINED);
    Ok(writable_abort_internal(vm, ws_id, reason))
}

fn writable_stream_close(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(ws_id) = get_internal_id(vm, this, KIND_WRITABLE_STREAM) else {
        let err = vm.throw_type_error("Illegal invocation: not a WritableStream");
        return Ok(vm.alloc_rejected_promise(err));
    };
    if vm.web_streams_state.writable_streams[ws_id]
        .locked_writer_oid
        .is_some()
    {
        let err = vm.throw_type_error("Cannot close a locked WritableStream");
        return Ok(vm.alloc_rejected_promise(err));
    }
    Ok(writable_close_internal(vm, ws_id))
}

fn writable_writer_closed(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(_) = get_internal_id(vm, this, KIND_WRITABLE_WRITER) else {
        let err = vm.throw_type_error("Illegal invocation: not a WritableStreamDefaultWriter");
        return Ok(vm.alloc_rejected_promise(err));
    };
    let k_closed = vm.interner.intern("\x01w_closed");
    Ok(vm
        .heap
        .get_own_prop(this.as_obj_id().unwrap(), k_closed)
        .unwrap_or(Value::UNDEFINED))
}

fn writable_writer_ready(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(_) = get_internal_id(vm, this, KIND_WRITABLE_WRITER) else {
        let err = vm.throw_type_error("Illegal invocation: not a WritableStreamDefaultWriter");
        return Ok(vm.alloc_rejected_promise(err));
    };
    let k_ready = vm.interner.intern("\x01w_ready");
    Ok(vm
        .heap
        .get_own_prop(this.as_obj_id().unwrap(), k_ready)
        .unwrap_or(Value::UNDEFINED))
}

fn writable_writer_desired_size(
    vm: &mut Vm,
    this: Value,
    _args: &[Value],
) -> Result<Value, Value> {
    let Some(ws_id) = get_internal_id(vm, this, KIND_WRITABLE_WRITER) else {
        return Err(vm.throw_type_error("Illegal invocation: not a WritableStreamDefaultWriter"));
    };
    let writer_oid = this.as_obj_id().unwrap();
    let ws = &vm.web_streams_state.writable_streams[ws_id];
    if ws.locked_writer_oid != Some(writer_oid) {
        return Err(vm.throw_type_error("This writer has released its lock on the WritableStream"));
    }
    let val = match ws.state {
        WritableState::Errored(_) => Value::NULL,
        WritableState::Closed => Value::from_int(0),
        WritableState::Writable | WritableState::Closing => {
            Value::from_number(ws.high_water_mark - ws.queue_total_size)
        }
    };
    Ok(val)
}

fn writable_writer_write(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(ws_id) = get_internal_id(vm, this, KIND_WRITABLE_WRITER) else {
        let err = vm.throw_type_error("Illegal invocation: not a WritableStreamDefaultWriter");
        return Ok(vm.alloc_rejected_promise(err));
    };
    let chunk = args.first().copied().unwrap_or(Value::UNDEFINED);
    Ok(writable_writer_write_internal(
        vm,
        this.as_obj_id().unwrap(),
        ws_id,
        chunk,
    ))
}

fn writable_writer_close(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(ws_id) = get_internal_id(vm, this, KIND_WRITABLE_WRITER) else {
        let err = vm.throw_type_error("Illegal invocation: not a WritableStreamDefaultWriter");
        return Ok(vm.alloc_rejected_promise(err));
    };
    if vm.web_streams_state.writable_streams[ws_id].locked_writer_oid != Some(this.as_obj_id().unwrap()) {
        let err = vm.throw_type_error("This writer has released its lock on the WritableStream");
        return Ok(vm.alloc_rejected_promise(err));
    }
    Ok(writable_close_internal(vm, ws_id))
}

fn writable_writer_abort(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(ws_id) = get_internal_id(vm, this, KIND_WRITABLE_WRITER) else {
        let err = vm.throw_type_error("Illegal invocation: not a WritableStreamDefaultWriter");
        return Ok(vm.alloc_rejected_promise(err));
    };
    if vm.web_streams_state.writable_streams[ws_id].locked_writer_oid != Some(this.as_obj_id().unwrap()) {
        let err = vm.throw_type_error("This writer has released its lock on the WritableStream");
        return Ok(vm.alloc_rejected_promise(err));
    }
    let reason = args.first().copied().unwrap_or(Value::UNDEFINED);
    Ok(writable_abort_internal(vm, ws_id, reason))
}

fn writable_writer_release_lock_internal(vm: &mut Vm, writer_oid: u32, ws_id: usize) {
    if vm.web_streams_state.writable_streams[ws_id].locked_writer_oid != Some(writer_oid) {
        return;
    }
    let (closed_p, ready_p) = {
        let ws = &mut vm.web_streams_state.writable_streams[ws_id];
        ws.locked_writer_oid = None;
        (
            ws.writer_closed_promise_oid.take(),
            ws.writer_ready_promise_oid.take(),
        )
    };
    let rel_err = vm.throw_type_error("WritableStreamDefaultWriter lock was released");
    let k_closed = vm.interner.intern("\x01w_closed");
    let k_ready = vm.interner.intern("\x01w_ready");
    if let Some(cp) = closed_p {
        let pid = vm.heap.objects[cp as usize].extra;
        if vm.heap.promises[pid as usize].state == PromiseState::Pending {
            vm.settle_promise(pid, PromiseState::Rejected, rel_err);
        } else {
            let new_rej = vm.alloc_rejected_promise(rel_err);
            vm.heap.set_own_prop(writer_oid, k_closed, new_rej);
        }
    }
    if let Some(rp) = ready_p {
        let pid = vm.heap.objects[rp as usize].extra;
        if vm.heap.promises[pid as usize].state == PromiseState::Pending {
            vm.settle_promise(pid, PromiseState::Rejected, rel_err);
        } else {
            let new_rej = vm.alloc_rejected_promise(rel_err);
            vm.heap.set_own_prop(writer_oid, k_ready, new_rej);
        }
    }
}

fn writable_writer_release_lock(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(ws_id) = get_internal_id(vm, this, KIND_WRITABLE_WRITER) else {
        return Err(vm.throw_type_error("Illegal invocation: not a WritableStreamDefaultWriter"));
    };
    writable_writer_release_lock_internal(vm, this.as_obj_id().unwrap(), ws_id);
    Ok(Value::UNDEFINED)
}

// ============================================================================
// 8. `TransformStream` & `TransformStreamDefaultController` (WHATWG Streams)
// ============================================================================

fn ensure_transform_controller_proto(vm: &mut Vm) -> u32 {
    if vm.web_streams_state.transform_controller_proto != 0 {
        return vm.web_streams_state.transform_controller_proto;
    }
    let proto = vm.heap.alloc_plain_obj();
    vm.heap.mark_as_proto(proto);
    vm.web_streams_state.transform_controller_proto = proto;
    def_accessor(
        vm,
        proto,
        "desiredSize",
        Some(transform_controller_desired_size),
        None,
    );
    def_fn_named_len(vm, proto, "enqueue", 0, transform_controller_enqueue);
    def_fn_named_len(vm, proto, "terminate", 0, transform_controller_terminate);
    def_fn_named_len(vm, proto, "error", 0, transform_controller_error);
    let k_tag = sym_key_atom(vm, SYM_TO_STRING_TAG);
    let tv = Value::from_str_id(vm.heap.alloc_str("TransformStreamDefaultController"));
    vm.heap.set_own_prop(proto, k_tag, tv);
    set_prop_attrs(vm, proto, k_tag, false, false, true);
    proto
}

fn ensure_transform_stream_proto(vm: &mut Vm) -> u32 {
    if vm.web_streams_state.transform_stream_proto != 0 {
        return vm.web_streams_state.transform_stream_proto;
    }
    let proto = vm.heap.alloc_plain_obj();
    vm.web_streams_state.transform_stream_proto = proto;
    def_accessor(vm, proto, "readable", Some(transform_stream_get_readable), None);
    def_accessor(vm, proto, "writable", Some(transform_stream_get_writable), None);
    let ctor = vm.web_streams_state.transform_stream_ctor;
    finalize_lazy_proto(vm, ctor, proto, "TransformStream");
    proto
}

fn transform_sink_write(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let ts_id = this.as_int().unwrap_or(0) as usize;
    let chunk = args.first().copied().unwrap_or(Value::UNDEFINED);
    let (tf_fn, tf_obj, ctrl_oid, rs_id) = {
        let ts = &vm.web_streams_state.transform_states[ts_id];
        (ts.transform_fn, ts.transformer_obj, ts.controller_oid, ts.readable_id)
    };
    if let Some(f) = tf_fn {
        match vm.call_value(f, tf_obj, &[chunk, Value::from_obj_id(ctrl_oid)]) {
            Ok(ret) => Ok(ret),
            Err(e) => {
                readable_error_internal(vm, rs_id, e);
                Err(e)
            }
        }
    } else {
        readable_enqueue_internal(vm, rs_id, chunk)?;
        Ok(Value::UNDEFINED)
    }
}

fn on_transform_flush_settled(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let ts_id = this.as_int().unwrap_or(0) as usize;
    let out_p = args.first().copied().and_then(Value::as_int).unwrap_or(0) as u32;
    let is_err = args.get(1).copied().and_then(Value::as_int) == Some(1);
    let val = args.get(2).copied().unwrap_or(Value::UNDEFINED);
    let rs_id = {
        let ts = &mut vm.web_streams_state.transform_states[ts_id];
        ts.terminated = true;
        ts.transformer_obj = Value::UNDEFINED;
        ts.transform_fn = None;
        ts.flush_fn = None;
        ts.readable_id
    };
    if is_err {
        readable_error_internal(vm, rs_id, val);
        settle_promise_oid(vm, out_p, PromiseState::Rejected, val);
    } else {
        let _ = readable_close_internal(vm, rs_id);
        settle_promise_oid(vm, out_p, PromiseState::Fulfilled, Value::UNDEFINED);
    }
    Ok(Value::UNDEFINED)
}

fn transform_sink_close(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let ts_id = this.as_int().unwrap_or(0) as usize;
    let (flush_fn, tf_obj, ctrl_oid, rs_id) = {
        let ts = &vm.web_streams_state.transform_states[ts_id];
        (ts.flush_fn, ts.transformer_obj, ts.controller_oid, ts.readable_id)
    };
    if let Some(ff) = flush_fn {
        let (out_p, _) = vm.alloc_pending_promise();
        match vm.call_value(ff, tf_obj, &[Value::from_obj_id(ctrl_oid)]) {
            Err(e) => {
                readable_error_internal(vm, rs_id, e);
                vm.web_streams_state.transform_states[ts_id].terminated = true;
                settle_promise_oid(vm, out_p, PromiseState::Rejected, e);
            }
            Ok(ret) => {
                let on_ful = make_bound_cb(
                    vm,
                    on_transform_flush_settled,
                    Value::from_int(ts_id as i32),
                    vec![Value::from_int(out_p as i32), Value::from_int(0)],
                );
                let on_rej = make_bound_cb(
                    vm,
                    on_transform_flush_settled,
                    Value::from_int(ts_id as i32),
                    vec![Value::from_int(out_p as i32), Value::from_int(1)],
                );
                attach_promise_callbacks(vm, ret, Some(on_ful), Some(on_rej));
            }
        }
        Ok(Value::from_obj_id(out_p))
    } else {
        let ts = &mut vm.web_streams_state.transform_states[ts_id];
        ts.terminated = true;
        ts.transformer_obj = Value::UNDEFINED;
        ts.transform_fn = None;
        ts.flush_fn = None;
        let _ = readable_close_internal(vm, rs_id);
        Ok(Value::UNDEFINED)
    }
}

fn transform_sink_abort(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let ts_id = this.as_int().unwrap_or(0) as usize;
    let reason = args.first().copied().unwrap_or(Value::UNDEFINED);
    let rs_id = {
        let ts = &mut vm.web_streams_state.transform_states[ts_id];
        ts.terminated = true;
        ts.transformer_obj = Value::UNDEFINED;
        ts.transform_fn = None;
        ts.flush_fn = None;
        ts.readable_id
    };
    readable_error_internal(vm, rs_id, reason);
    Ok(Value::UNDEFINED)
}

fn transform_source_cancel(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let ts_id = this.as_int().unwrap_or(0) as usize;
    let reason = args.first().copied().unwrap_or(Value::UNDEFINED);
    let ws_id = {
        let ts = &mut vm.web_streams_state.transform_states[ts_id];
        ts.terminated = true;
        ts.transformer_obj = Value::UNDEFINED;
        ts.transform_fn = None;
        ts.flush_fn = None;
        ts.writable_id
    };
    writable_error_internal(vm, ws_id, reason);
    Ok(Value::UNDEFINED)
}

fn transform_stream_ctor(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let transformer = args.first().copied().unwrap_or(Value::UNDEFINED);
    let w_strat = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let r_strat = args.get(2).copied().unwrap_or(Value::UNDEFINED);

    let (w_hwm, w_size_fn) = extract_strategy(vm, w_strat, 1.0)?;
    let (r_hwm, r_size_fn) = extract_strategy(vm, r_strat, 0.0)?;

    let start_fn = get_optional_method(vm, transformer, "start")?;
    let transform_fn = get_optional_method(vm, transformer, "transform")?;
    let flush_fn = get_optional_method(vm, transformer, "flush")?;

    let ts_proto = ensure_transform_stream_proto(vm);
    let ctrl_proto = ensure_transform_controller_proto(vm);
    let ts_id = vm.web_streams_state.transform_states.len();
    let ctrl_oid = alloc_instance(vm, ctrl_proto, KIND_TRANSFORM_CONTROLLER, ts_id);

    let src_cancel = make_bound_cb(
        vm,
        transform_source_cancel,
        Value::from_int(ts_id as i32),
        Vec::new(),
    );
    let (rs_oid, rs_id, _) = alloc_readable_stream_raw(
        vm,
        r_hwm,
        r_size_fn,
        Value::UNDEFINED,
        None,
        Some(src_cancel),
        None,
    );
    vm.web_streams_state.readable_streams[rs_id].started = true;

    let sink_write = make_bound_cb(
        vm,
        transform_sink_write,
        Value::from_int(ts_id as i32),
        Vec::new(),
    );
    let sink_close = make_bound_cb(
        vm,
        transform_sink_close,
        Value::from_int(ts_id as i32),
        Vec::new(),
    );
    let sink_abort = make_bound_cb(
        vm,
        transform_sink_abort,
        Value::from_int(ts_id as i32),
        Vec::new(),
    );
    let (ws_oid, ws_id, _) = alloc_writable_stream_raw(
        vm,
        w_hwm,
        w_size_fn,
        Value::UNDEFINED,
        Some(sink_write),
        Some(sink_close),
        Some(sink_abort),
    );
    vm.web_streams_state.writable_streams[ws_id].started = true;

    vm.web_streams_state
        .transform_states
        .push(TransformStateData {
            transformer_obj: transformer,
            transform_fn,
            flush_fn,
            readable_id: rs_id,
            writable_id: ws_id,
            controller_oid: ctrl_oid,
            terminated: false,
        });

    if let Some(sf) = start_fn {
        let _ = vm.call_value(sf, transformer, &[Value::from_obj_id(ctrl_oid)])?;
    }

    let ts_oid = alloc_instance(vm, ts_proto, KIND_TRANSFORM_STREAM, ts_id);
    let k_r = vm.interner.intern(K_TS_READABLE);
    let k_w = vm.interner.intern(K_TS_WRITABLE);
    vm.heap.set_own_prop(ts_oid, k_r, Value::from_obj_id(rs_oid));
    vm.heap.set_own_prop(ts_oid, k_w, Value::from_obj_id(ws_oid));
    Ok(Value::from_obj_id(ts_oid))
}

fn transform_stream_get_readable(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(_) = get_internal_id(vm, this, KIND_TRANSFORM_STREAM) else {
        return Err(vm.throw_type_error("Illegal invocation: not a TransformStream"));
    };
    let k_r = vm.interner.intern(K_TS_READABLE);
    Ok(vm
        .heap
        .get_own_prop(this.as_obj_id().unwrap(), k_r)
        .unwrap_or(Value::UNDEFINED))
}

fn transform_stream_get_writable(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(_) = get_internal_id(vm, this, KIND_TRANSFORM_STREAM) else {
        return Err(vm.throw_type_error("Illegal invocation: not a TransformStream"));
    };
    let k_w = vm.interner.intern(K_TS_WRITABLE);
    Ok(vm
        .heap
        .get_own_prop(this.as_obj_id().unwrap(), k_w)
        .unwrap_or(Value::UNDEFINED))
}

fn transform_controller_desired_size(
    vm: &mut Vm,
    this: Value,
    _args: &[Value],
) -> Result<Value, Value> {
    let Some(ts_id) = get_internal_id(vm, this, KIND_TRANSFORM_CONTROLLER) else {
        return Err(
            vm.throw_type_error("Illegal invocation: not a TransformStreamDefaultController"),
        );
    };
    let rs_id = vm.web_streams_state.transform_states[ts_id].readable_id;
    Ok(readable_desired_size(
        &vm.web_streams_state.readable_streams[rs_id],
    ))
}

fn transform_controller_enqueue(
    vm: &mut Vm,
    this: Value,
    args: &[Value],
) -> Result<Value, Value> {
    let Some(ts_id) = get_internal_id(vm, this, KIND_TRANSFORM_CONTROLLER) else {
        return Err(
            vm.throw_type_error("Illegal invocation: not a TransformStreamDefaultController"),
        );
    };
    let rs_id = vm.web_streams_state.transform_states[ts_id].readable_id;
    let chunk = args.first().copied().unwrap_or(Value::UNDEFINED);
    readable_enqueue_internal(vm, rs_id, chunk)?;
    Ok(Value::UNDEFINED)
}

fn transform_controller_terminate(
    vm: &mut Vm,
    this: Value,
    _args: &[Value],
) -> Result<Value, Value> {
    let Some(ts_id) = get_internal_id(vm, this, KIND_TRANSFORM_CONTROLLER) else {
        return Err(
            vm.throw_type_error("Illegal invocation: not a TransformStreamDefaultController"),
        );
    };
    let (rs_id, ws_id) = {
        let ts = &mut vm.web_streams_state.transform_states[ts_id];
        ts.terminated = true;
        (ts.readable_id, ts.writable_id)
    };
    let _ = readable_close_internal(vm, rs_id);
    let err = vm.throw_type_error("TransformStream has been terminated");
    writable_error_internal(vm, ws_id, err);
    Ok(Value::UNDEFINED)
}

fn transform_controller_error(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(ts_id) = get_internal_id(vm, this, KIND_TRANSFORM_CONTROLLER) else {
        return Err(
            vm.throw_type_error("Illegal invocation: not a TransformStreamDefaultController"),
        );
    };
    let (rs_id, ws_id) = {
        let ts = &mut vm.web_streams_state.transform_states[ts_id];
        ts.terminated = true;
        (ts.readable_id, ts.writable_id)
    };
    let err = args.first().copied().unwrap_or(Value::UNDEFINED);
    readable_error_internal(vm, rs_id, err);
    writable_error_internal(vm, ws_id, err);
    Ok(Value::UNDEFINED)
}


// ============================================================================
// 9. `Request`, `Response` & Sandbox-Safe `fetch()` (WHATWG Fetch)
// ============================================================================

fn parse_json_str(vm: &mut Vm, text: &str) -> Result<Value, Value> {
    let json_atom = vm.interner.intern("JSON");
    let json_obj = vm.get_global(json_atom).unwrap_or(Value::UNDEFINED);
    let parse_fn = get_prop_named(vm, json_obj, "parse")?;
    let s_val = Value::from_str_id(vm.heap.alloc_str(text));
    vm.call_value(parse_fn, json_obj, &[s_val])
}

fn stringify_json_val(vm: &mut Vm, val: Value) -> Result<String, Value> {
    let json_atom = vm.interner.intern("JSON");
    let json_obj = vm.get_global(json_atom).unwrap_or(Value::UNDEFINED);
    let stringify_fn = get_prop_named(vm, json_obj, "stringify")?;
    let res = vm.call_value(stringify_fn, json_obj, &[val])?;
    if res.is_undefined() {
        return Err(vm.throw_type_error("Response.json: value is not JSON serializable"));
    }
    to_string_checked(vm, res)
}

fn extract_url_string(vm: &mut Vm, val: Value) -> Result<String, Value> {
    if val.is_obj() {
        if let Ok(href) = get_prop_named(vm, val, "href") {
            if href.is_str() {
                return to_string_checked(vm, href);
            }
        }
    }
    to_string_checked(vm, val)
}

fn normalize_http_method(vm: &mut Vm, raw: &str) -> Result<String, Value> {
    if !is_valid_header_name(raw) {
        return Err(vm.throw_type_error(format!("Invalid HTTP method: '{raw}'")));
    }
    let upper = raw.to_ascii_uppercase();
    if matches!(upper.as_str(), "CONNECT" | "TRACE" | "TRACK") {
        return Err(vm.throw_type_error(format!("Forbidden HTTP method: '{raw}'")));
    }
    Ok(upper)
}

fn is_body_disturbed_or_locked(vm: &Vm, body_used: bool, body: &BodyStorage) -> bool {
    if body_used {
        return true;
    }
    if let BodyStorage::Stream(rs_val) = body {
        if let Some(oid) = rs_val.as_obj_id() {
            if let Some(k_id) = vm.interner.lookup(K_WS_ID) {
                if let Some(id) = vm.heap.get_own_prop(oid, k_id).and_then(Value::as_int) {
                    if let Some(rs) = vm.web_streams_state.readable_streams.get(id as usize) {
                        return rs.disturbed || rs.locked_reader_oid.is_some();
                    }
                }
            }
        }
    }
    false
}

fn extract_body_and_content_type(
    vm: &mut Vm,
    body_val: Value,
) -> Result<(BodyStorage, Option<String>), Value> {
    if body_val.is_nullish() {
        return Ok((BodyStorage::None, None));
    }
    if get_internal_id(vm, body_val, KIND_READABLE_STREAM).is_some() {
        return Ok((BodyStorage::Stream(body_val), None));
    }
    if let Some(bid) = get_internal_blob_id(vm, body_val) {
        let (arc, s, e, ct) = {
            let b = &vm.web_streams_state.blobs[bid];
            (
                Arc::clone(&b.bytes),
                b.start,
                b.end,
                if b.content_type.is_empty() {
                    None
                } else {
                    Some(b.content_type.clone())
                },
            )
        };
        return Ok((BodyStorage::Bytes(arc, s, e), ct));
    }
    if let Some(bin) = extract_binary_bytes(vm, body_val) {
        let n = bin.len();
        return Ok((BodyStorage::Bytes(Arc::new(bin), 0, n), None));
    }
    // Interop with `FormData` (RFC 7578 multipart/form-data)
    if crate::web_apis::form_data::is_form_data_obj(vm, body_val) {
        let (bytes, ct) = crate::web_apis::form_data::serialize_form_data_multipart(vm, body_val)?;
        let n = bytes.len();
        return Ok((BodyStorage::Bytes(Arc::new(bytes), 0, n), Some(ct)));
    }
    // Interop with `URLSearchParams` (installed by Wave 4 Web Core)
    let is_url_search_params = if let Some(oid) = body_val.as_obj_id() {
        let k_tag = sym_key_atom(vm, SYM_TO_STRING_TAG);
        vm.heap
            .get_prop_chain(oid, k_tag)
            .and_then(|(v, _, _)| v.as_str_id())
            .is_some_and(|sid| vm.heap.str_ref(sid) == "URLSearchParams")
    } else {
        false
    };
    let s = to_string_checked(vm, body_val)?;
    let bytes = s.into_bytes();
    let n = bytes.len();
    let ct = if is_url_search_params {
        "application/x-www-form-urlencoded;charset=UTF-8".to_owned()
    } else {
        "text/plain;charset=UTF-8".to_owned()
    };
    Ok((BodyStorage::Bytes(Arc::new(bytes), 0, n), Some(ct)))
}

fn finalize_body_bytes(
    vm: &mut Vm,
    bytes: Vec<u8>,
    format: DrainFormat,
    blob_content_type: String,
) -> Result<Value, Value> {
    match format {
        DrainFormat::Text => {
            let s = String::from_utf8_lossy(&bytes).into_owned();
            Ok(Value::from_str_id(vm.heap.alloc_string(s)))
        }
        DrainFormat::Json => {
            let s = String::from_utf8_lossy(&bytes);
            parse_json_str(vm, &s)
        }
        DrainFormat::ArrayBuffer => Ok(alloc_array_buffer_from_bytes(vm, bytes)),
        DrainFormat::Bytes => Ok(alloc_uint8_array_from_bytes(vm, bytes)),
        DrainFormat::Blob => {
            let n = bytes.len();
            let oid = alloc_blob_obj(
                vm,
                BlobData {
                    bytes: Arc::new(bytes),
                    start: 0,
                    end: n,
                    content_type: blob_content_type,
                    file_name: None,
                    last_modified: None,
                },
            );
            Ok(Value::from_obj_id(oid))
        }
        DrainFormat::FormData => {
            crate::web_apis::form_data::parse_body_to_form_data(vm, &bytes, &blob_content_type)
        }
        DrainFormat::Fetch => Ok(Value::UNDEFINED),
    }
}

fn drain_release_and_clear(vm: &mut Vm, drain_id: usize) -> (Vec<u8>, DrainFormat, String, u32, Option<(String, String, Vec<(String, String)>, Option<usize>)>) {
    let (reader_val, chunks, format, ct, out_p, meta) = {
        let d = &mut vm.web_streams_state.drain_states[drain_id];
        let rv = d.reader_val;
        d.reader_val = Value::UNDEFINED;
        (
            rv,
            std::mem::take(&mut d.chunks),
            d.format,
            std::mem::take(&mut d.blob_content_type),
            d.result_promise_oid,
            d.fetch_req_meta.take(),
        )
    };
    if let Some(rs_id) = get_internal_id(vm, reader_val, KIND_READABLE_READER) {
        readable_reader_release_lock_internal(vm, reader_val.as_obj_id().unwrap(), rs_id);
    }
    (chunks, format, ct, out_p, meta)
}

fn on_drain_read_settled(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let drain_id = this.as_int().unwrap_or(0) as usize;
    let is_err = args.first().copied().and_then(Value::as_int) == Some(1);
    let val = args.get(1).copied().unwrap_or(Value::UNDEFINED);

    if is_err {
        let (_, _, _, out_p, _) = drain_release_and_clear(vm, drain_id);
        settle_promise_oid(vm, out_p, PromiseState::Rejected, val);
        return Ok(Value::UNDEFINED);
    }

    let done = get_prop_named(vm, val, "done").map_or(true, |v| vm.is_truthy(v));
    if done {
        let (chunks, format, ct, out_p, meta) = drain_release_and_clear(vm, drain_id);
        if matches!(format, DrainFormat::Fetch) {
            if let Some((url, method, headers, sig_id)) = meta {
                execute_host_fetch(vm, url, method, headers, Some(chunks), sig_id, out_p);
            } else {
                let err = vm.throw_type_error("Internal fetch state missing");
                settle_promise_oid(vm, out_p, PromiseState::Rejected, err);
            }
        } else {
            match finalize_body_bytes(vm, chunks, format, ct) {
                Ok(res) => settle_promise_oid(vm, out_p, PromiseState::Fulfilled, res),
                Err(e) => settle_promise_oid(vm, out_p, PromiseState::Rejected, e),
            }
        }
        return Ok(Value::UNDEFINED);
    }

    let chunk = get_prop_named(vm, val, "value").unwrap_or(Value::UNDEFINED);
    let append_res: Result<(), Value> = if let Some(bin) = extract_binary_bytes(vm, chunk) {
        vm.web_streams_state.drain_states[drain_id]
            .chunks
            .extend_from_slice(&bin);
        Ok(())
    } else if let Some(bid) = get_internal_blob_id(vm, chunk) {
        let bytes = vm.web_streams_state.blobs[bid].as_bytes().to_vec();
        vm.web_streams_state.drain_states[drain_id]
            .chunks
            .extend_from_slice(&bytes);
        Ok(())
    } else if let Some(sid) = chunk.as_str_id() {
        let bytes = vm.heap.str_ref(sid).as_bytes().to_vec();
        vm.web_streams_state.drain_states[drain_id]
            .chunks
            .extend_from_slice(&bytes);
        Ok(())
    } else {
        Err(vm.throw_type_error(
            "Stream body chunk must be a Uint8Array, ArrayBuffer, DataView, Blob, or string",
        ))
    };

    if let Err(e) = append_res {
        let (_, _, _, out_p, _) = drain_release_and_clear(vm, drain_id);
        settle_promise_oid(vm, out_p, PromiseState::Rejected, e);
        return Ok(Value::UNDEFINED);
    }

    drain_bytes_step(vm, drain_id);
    Ok(Value::UNDEFINED)
}

fn drain_bytes_step(vm: &mut Vm, drain_id: usize) {
    let reader_val = vm.web_streams_state.drain_states[drain_id].reader_val;
    let Some(rs_id) = get_internal_id(vm, reader_val, KIND_READABLE_READER) else {
        let (_, _, _, out_p, _) = drain_release_and_clear(vm, drain_id);
        let err = vm.throw_type_error("Body stream reader lost lock");
        settle_promise_oid(vm, out_p, PromiseState::Rejected, err);
        return;
    };
    let read_p = readable_reader_read_internal(vm, reader_val.as_obj_id().unwrap(), rs_id);
    let on_ful = make_bound_cb(
        vm,
        on_drain_read_settled,
        Value::from_int(drain_id as i32),
        vec![Value::from_int(0)],
    );
    let on_rej = make_bound_cb(
        vm,
        on_drain_read_settled,
        Value::from_int(drain_id as i32),
        vec![Value::from_int(1)],
    );
    attach_promise_callbacks(vm, read_p, Some(on_ful), Some(on_rej));
}

fn start_drain_stream(
    vm: &mut Vm,
    rs_val: Value,
    format: DrainFormat,
    blob_content_type: String,
    fetch_req_meta: Option<(String, String, Vec<(String, String)>, Option<usize>)>,
) -> Value {
    let Some(rs_id) = get_internal_id(vm, rs_val, KIND_READABLE_STREAM) else {
        let err = vm.throw_type_error("Invalid body ReadableStream");
        return vm.alloc_rejected_promise(err);
    };
    let reader_oid = match acquire_readable_reader(vm, rs_val.as_obj_id().unwrap(), rs_id) {
        Ok(oid) => oid,
        Err(e) => return vm.alloc_rejected_promise(e),
    };
    let (out_p, _) = vm.alloc_pending_promise();
    let drain_id = vm.web_streams_state.drain_states.len();
    vm.web_streams_state.drain_states.push(DrainBytesState {
        reader_val: Value::from_obj_id(reader_oid),
        chunks: Vec::new(),
        format,
        blob_content_type,
        result_promise_oid: out_p,
        fetch_req_meta,
    });
    drain_bytes_step(vm, drain_id);
    Value::from_obj_id(out_p)
}

fn consume_body_storage(
    vm: &mut Vm,
    body_clone: BodyStorage,
    format: DrainFormat,
    blob_content_type: String,
) -> Value {
    match body_clone {
        BodyStorage::None => match finalize_body_bytes(vm, Vec::new(), format, blob_content_type) {
            Ok(v) => vm.alloc_resolved_promise(v),
            Err(e) => vm.alloc_rejected_promise(e),
        },
        BodyStorage::Bytes(arc, s, e) => {
            match finalize_body_bytes(vm, arc[s..e].to_vec(), format, blob_content_type) {
                Ok(v) => vm.alloc_resolved_promise(v),
                Err(err) => vm.alloc_rejected_promise(err),
            }
        }
        BodyStorage::Stream(rs_val) => {
            start_drain_stream(vm, rs_val, format, blob_content_type, None)
        }
    }
}

fn header_content_type_for_owner(vm: &mut Vm, owner_oid: u32, key: &str) -> String {
    let k_hdr = vm.interner.intern(key);
    let hdr_val = vm
        .heap
        .get_own_prop(owner_oid, k_hdr)
        .unwrap_or(Value::UNDEFINED);
    if let Some(hid) = get_internal_id(vm, hdr_val, KIND_HEADERS) {
        if let Some(ct) = headers_get_combined(&vm.web_streams_state.headers[hid], "content-type") {
            return normalize_mime_type(&ct);
        }
    }
    String::new()
}

fn header_raw_content_type_for_owner(vm: &mut Vm, owner_oid: u32, key: &str) -> String {
    let k_hdr = vm.interner.intern(key);
    let hdr_val = vm
        .heap
        .get_own_prop(owner_oid, k_hdr)
        .unwrap_or(Value::UNDEFINED);
    if let Some(hid) = get_internal_id(vm, hdr_val, KIND_HEADERS) {
        if let Some(ct) = headers_get_combined(&vm.web_streams_state.headers[hid], "content-type") {
            return ct;
        }
    }
    String::new()
}

// --- `Request` ---

fn ensure_request_proto(vm: &mut Vm) -> u32 {
    if vm.web_streams_state.request_proto != 0 {
        return vm.web_streams_state.request_proto;
    }
    let proto = vm.heap.alloc_plain_obj();
    vm.web_streams_state.request_proto = proto;
    def_accessor(vm, proto, "url", Some(request_get_url), None);
    def_accessor(vm, proto, "method", Some(request_get_method), None);
    def_accessor(vm, proto, "headers", Some(request_get_headers), None);
    def_accessor(vm, proto, "signal", Some(request_get_signal), None);
    def_accessor(vm, proto, "body", Some(request_get_body), None);
    def_accessor(vm, proto, "bodyUsed", Some(request_get_body_used), None);
    def_fn_named_len(vm, proto, "clone", 0, request_clone);
    def_fn_named_len(vm, proto, "text", 0, request_text);
    def_fn_named_len(vm, proto, "json", 0, request_json);
    def_fn_named_len(vm, proto, "arrayBuffer", 0, request_array_buffer);
    def_fn_named_len(vm, proto, "bytes", 0, request_bytes);
    def_fn_named_len(vm, proto, "blob", 0, request_blob);
    def_fn_named_len(vm, proto, "formData", 0, request_form_data);
    let ctor = vm.web_streams_state.request_ctor;
    finalize_lazy_proto(vm, ctor, proto, "Request");
    proto
}

fn alloc_request_obj(
    vm: &mut Vm,
    data: RequestData,
    headers_oid: u32,
    signal_oid: u32,
) -> (u32, usize) {
    let proto = ensure_request_proto(vm);
    let body_stream = match &data.body {
        BodyStorage::Stream(v) => Some(*v),
        _ => None,
    };
    let req_id = vm.web_streams_state.requests.len();
    vm.web_streams_state.requests.push(data);
    let oid = alloc_instance(vm, proto, KIND_REQUEST, req_id);
    let k_hdr = vm.interner.intern(K_REQ_HEADERS);
    let k_sig = vm.interner.intern(K_REQ_SIGNAL);
    vm.heap
        .set_own_prop(oid, k_hdr, Value::from_obj_id(headers_oid));
    vm.heap
        .set_own_prop(oid, k_sig, Value::from_obj_id(signal_oid));
    if let Some(sv) = body_stream {
        let k_body = vm.interner.intern(K_REQ_BODY);
        vm.heap.set_own_prop(oid, k_body, sv);
    }
    (oid, req_id)
}

fn build_request_from_args(vm: &mut Vm, args: &[Value]) -> Result<(u32, usize), Value> {
    if args.is_empty() {
        return Err(vm.throw_type_error("Request constructor requires at least 1 argument"));
    }
    let input = args[0];
    let init = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    if !init.is_nullish() && !init.is_obj() {
        return Err(vm.throw_type_error("RequestInit must be an object"));
    }

    let url: String;
    let mut method = "GET".to_owned();
    let mut headers_data = HeadersData::default();
    let mut body = BodyStorage::None;
    let mut signal_oid: Option<u32> = None;

    let init_has_body = if init.is_obj() {
        !get_prop_named(vm, init, "body")?.is_undefined()
    } else {
        false
    };

    if let Some(src_req_id) = get_internal_id(vm, input, KIND_REQUEST) {
        let src_oid = input.as_obj_id().unwrap();
        url = vm.web_streams_state.requests[src_req_id].url.clone();
        method = vm.web_streams_state.requests[src_req_id].method.clone();
        let k_hdr = vm.interner.intern(K_REQ_HEADERS);
        if let Some(hdr_v) = vm.heap.get_own_prop(src_oid, k_hdr) {
            if let Some(src_hid) = get_internal_id(vm, hdr_v, KIND_HEADERS) {
                headers_data = vm.web_streams_state.headers[src_hid].clone();
            }
        }
        let k_sig = vm.interner.intern(K_REQ_SIGNAL);
        if let Some(sig_v) = vm.heap.get_own_prop(src_oid, k_sig) {
            signal_oid = sig_v.as_obj_id();
        }
        if !init_has_body {
            let src_used = is_body_disturbed_or_locked(
                vm,
                vm.web_streams_state.requests[src_req_id].body_used,
                &vm.web_streams_state.requests[src_req_id].body,
            );
            if src_used {
                return Err(vm.throw_type_error(
                    "Cannot construct a Request with a Request object that has already been used",
                ));
            }
            let src_body = vm.web_streams_state.requests[src_req_id].body.clone();
            if !matches!(src_body, BodyStorage::None) {
                vm.web_streams_state.requests[src_req_id].body_used = true;
            }
            body = src_body;
        }
    } else {
        url = extract_url_string(vm, input)?;
    }

    let (hdr_oid, hid) = alloc_headers_obj(vm, headers_data);

    if init.is_obj() {
        let m_v = get_prop_named(vm, init, "method")?;
        if !m_v.is_undefined() {
            let m_s = to_string_checked(vm, m_v)?;
            method = normalize_http_method(vm, &m_s)?;
        }

        let h_v = get_prop_named(vm, init, "headers")?;
        if !h_v.is_undefined() {
            vm.web_streams_state.headers[hid].entries.clear();
            fill_headers_from_init(vm, hid, h_v)?;
        }

        let s_v = get_prop_named(vm, init, "signal")?;
        if !s_v.is_undefined() {
            if s_v.is_null() {
                signal_oid = None;
            } else if get_internal_id(vm, s_v, KIND_ABORT_SIGNAL).is_some() {
                signal_oid = s_v.as_obj_id();
            } else {
                return Err(vm.throw_type_error(
                    "Failed to construct 'Request': member signal is not of type AbortSignal.",
                ));
            }
        }

        let b_v = get_prop_named(vm, init, "body")?;
        if !b_v.is_undefined() {
            let (extracted, default_ct) = extract_body_and_content_type(vm, b_v)?;
            body = extracted;
            if let Some(ct) = default_ct {
                let has_ct = vm.web_streams_state.headers[hid]
                    .entries
                    .iter()
                    .any(|(k, _)| k == "content-type");
                if !has_ct {
                    headers_set_pair(
                        &mut vm.web_streams_state.headers[hid],
                        "content-type".to_owned(),
                        ct,
                    );
                }
            }
        }
    }

    if !matches!(body, BodyStorage::None) && matches!(method.as_str(), "GET" | "HEAD") {
        return Err(vm.throw_type_error("Request with GET/HEAD method cannot have body"));
    }

    let final_sig_oid = match signal_oid {
        Some(oid) => oid,
        None => alloc_abort_signal(vm, false, Value::UNDEFINED, None).0,
    };

    Ok(alloc_request_obj(
        vm,
        RequestData {
            url,
            method,
            body,
            body_used: false,
        },
        hdr_oid,
        final_sig_oid,
    ))
}

fn request_ctor(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let (oid, _) = build_request_from_args(vm, args)?;
    Ok(Value::from_obj_id(oid))
}

fn request_get_url(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(req_id) = get_internal_id(vm, this, KIND_REQUEST) else {
        return Err(vm.throw_type_error("Illegal invocation: not a Request"));
    };
    let u = vm.web_streams_state.requests[req_id].url.clone();
    Ok(Value::from_str_id(vm.heap.alloc_string(u)))
}

fn request_get_method(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(req_id) = get_internal_id(vm, this, KIND_REQUEST) else {
        return Err(vm.throw_type_error("Illegal invocation: not a Request"));
    };
    let m = vm.web_streams_state.requests[req_id].method.clone();
    Ok(Value::from_str_id(vm.heap.alloc_string(m)))
}

fn request_get_headers(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(_) = get_internal_id(vm, this, KIND_REQUEST) else {
        return Err(vm.throw_type_error("Illegal invocation: not a Request"));
    };
    let k_hdr = vm.interner.intern(K_REQ_HEADERS);
    Ok(vm
        .heap
        .get_own_prop(this.as_obj_id().unwrap(), k_hdr)
        .unwrap_or(Value::UNDEFINED))
}

fn request_get_signal(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(_) = get_internal_id(vm, this, KIND_REQUEST) else {
        return Err(vm.throw_type_error("Illegal invocation: not a Request"));
    };
    let k_sig = vm.interner.intern(K_REQ_SIGNAL);
    Ok(vm
        .heap
        .get_own_prop(this.as_obj_id().unwrap(), k_sig)
        .unwrap_or(Value::UNDEFINED))
}

fn request_get_body(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(req_id) = get_internal_id(vm, this, KIND_REQUEST) else {
        return Err(vm.throw_type_error("Illegal invocation: not a Request"));
    };
    let req_oid = this.as_obj_id().unwrap();
    let body = vm.web_streams_state.requests[req_id].body.clone();
    match body {
        BodyStorage::None => Ok(Value::NULL),
        BodyStorage::Stream(sv) => Ok(sv),
        BodyStorage::Bytes(arc, s, e) => {
            let rs_val = alloc_bytes_readable_stream(vm, arc, s, e);
            vm.web_streams_state.requests[req_id].body = BodyStorage::Stream(rs_val);
            let k_body = vm.interner.intern(K_REQ_BODY);
            vm.heap.set_own_prop(req_oid, k_body, rs_val);
            Ok(rs_val)
        }
    }
}

fn request_get_body_used(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(req_id) = get_internal_id(vm, this, KIND_REQUEST) else {
        return Err(vm.throw_type_error("Illegal invocation: not a Request"));
    };
    let used = is_body_disturbed_or_locked(
        vm,
        vm.web_streams_state.requests[req_id].body_used,
        &vm.web_streams_state.requests[req_id].body,
    );
    Ok(Value::from_bool(used))
}

fn request_clone(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(req_id) = get_internal_id(vm, this, KIND_REQUEST) else {
        return Err(vm.throw_type_error("Illegal invocation: not a Request"));
    };
    let req_oid = this.as_obj_id().unwrap();
    let used = is_body_disturbed_or_locked(
        vm,
        vm.web_streams_state.requests[req_id].body_used,
        &vm.web_streams_state.requests[req_id].body,
    );
    if used {
        return Err(vm.throw_type_error("Request body is already used and cannot be cloned"));
    }
    let (url, method, body) = {
        let r = &vm.web_streams_state.requests[req_id];
        (r.url.clone(), r.method.clone(), r.body.clone())
    };
    let cloned_body = match body {
        BodyStorage::None => BodyStorage::None,
        BodyStorage::Bytes(arc, s, e) => BodyStorage::Bytes(Arc::clone(&arc), s, e),
        BodyStorage::Stream(rs_val) => {
            let Some(rs_id) = get_internal_id(vm, rs_val, KIND_READABLE_STREAM) else {
                return Err(vm.throw_type_error("Invalid Request body stream"));
            };
            let (b1, b2) = readable_stream_tee_internal(vm, rs_val.as_obj_id().unwrap(), rs_id)?;
            let b1_v = Value::from_obj_id(b1);
            vm.web_streams_state.requests[req_id].body = BodyStorage::Stream(b1_v);
            let k_body = vm.interner.intern(K_REQ_BODY);
            vm.heap.set_own_prop(req_oid, k_body, b1_v);
            BodyStorage::Stream(Value::from_obj_id(b2))
        }
    };
    let k_hdr = vm.interner.intern(K_REQ_HEADERS);
    let hdr_data = vm
        .heap
        .get_own_prop(req_oid, k_hdr)
        .and_then(|v| get_internal_id(vm, v, KIND_HEADERS))
        .map(|hid| vm.web_streams_state.headers[hid].clone())
        .unwrap_or_default();
    let (new_hdr_oid, _) = alloc_headers_obj(vm, hdr_data);

    let k_sig = vm.interner.intern(K_REQ_SIGNAL);
    let sig_oid = vm
        .heap
        .get_own_prop(req_oid, k_sig)
        .and_then(Value::as_obj_id)
        .unwrap_or_else(|| alloc_abort_signal(vm, false, Value::UNDEFINED, None).0);

    let (new_oid, _) = alloc_request_obj(
        vm,
        RequestData {
            url,
            method,
            body: cloned_body,
            body_used: false,
        },
        new_hdr_oid,
        sig_oid,
    );
    Ok(Value::from_obj_id(new_oid))
}

fn request_consume(vm: &mut Vm, this: Value, format: DrainFormat) -> Value {
    let Some(req_id) = get_internal_id(vm, this, KIND_REQUEST) else {
        let err = vm.throw_type_error("Illegal invocation: not a Request");
        return vm.alloc_rejected_promise(err);
    };
    let used = is_body_disturbed_or_locked(
        vm,
        vm.web_streams_state.requests[req_id].body_used,
        &vm.web_streams_state.requests[req_id].body,
    );
    if used {
        let err = vm.throw_type_error("Body has already been consumed");
        return vm.alloc_rejected_promise(err);
    }
    let body_clone = vm.web_streams_state.requests[req_id].body.clone();
    if !matches!(body_clone, BodyStorage::None) {
        vm.web_streams_state.requests[req_id].body_used = true;
    }
    let ct = match format {
        DrainFormat::Blob => {
            header_content_type_for_owner(vm, this.as_obj_id().unwrap(), K_REQ_HEADERS)
        }
        DrainFormat::FormData => {
            header_raw_content_type_for_owner(vm, this.as_obj_id().unwrap(), K_REQ_HEADERS)
        }
        _ => String::new(),
    };
    consume_body_storage(vm, body_clone, format, ct)
}

fn request_text(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(request_consume(vm, this, DrainFormat::Text))
}

fn request_json(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(request_consume(vm, this, DrainFormat::Json))
}

fn request_array_buffer(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(request_consume(vm, this, DrainFormat::ArrayBuffer))
}

fn request_bytes(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(request_consume(vm, this, DrainFormat::Bytes))
}

fn request_blob(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(request_consume(vm, this, DrainFormat::Blob))
}

fn request_form_data(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(request_consume(vm, this, DrainFormat::FormData))
}

// --- `Response` ---

fn ensure_response_proto(vm: &mut Vm) -> u32 {
    if vm.web_streams_state.response_proto != 0 {
        return vm.web_streams_state.response_proto;
    }
    let proto = vm.heap.alloc_plain_obj();
    vm.web_streams_state.response_proto = proto;
    def_accessor(vm, proto, "status", Some(response_get_status), None);
    def_accessor(vm, proto, "statusText", Some(response_get_status_text), None);
    def_accessor(vm, proto, "ok", Some(response_get_ok), None);
    def_accessor(vm, proto, "headers", Some(response_get_headers), None);
    def_accessor(vm, proto, "url", Some(response_get_url), None);
    def_accessor(vm, proto, "redirected", Some(response_get_redirected), None);
    def_accessor(vm, proto, "type", Some(response_get_type), None);
    def_accessor(vm, proto, "body", Some(response_get_body), None);
    def_accessor(vm, proto, "bodyUsed", Some(response_get_body_used), None);
    def_fn_named_len(vm, proto, "clone", 0, response_clone);
    def_fn_named_len(vm, proto, "text", 0, response_text);
    def_fn_named_len(vm, proto, "json", 0, response_json);
    def_fn_named_len(vm, proto, "arrayBuffer", 0, response_array_buffer);
    def_fn_named_len(vm, proto, "bytes", 0, response_bytes);
    def_fn_named_len(vm, proto, "blob", 0, response_blob);
    def_fn_named_len(vm, proto, "formData", 0, response_form_data);
    let ctor = vm.web_streams_state.response_ctor;
    finalize_lazy_proto(vm, ctor, proto, "Response");
    proto
}

fn alloc_response_obj(vm: &mut Vm, data: ResponseData, headers_oid: u32) -> (u32, usize) {
    let proto = ensure_response_proto(vm);
    let body_stream = match &data.body {
        BodyStorage::Stream(v) => Some(*v),
        _ => None,
    };
    let resp_id = vm.web_streams_state.responses.len();
    vm.web_streams_state.responses.push(data);
    let oid = alloc_instance(vm, proto, KIND_RESPONSE, resp_id);
    let k_hdr = vm.interner.intern(K_RESP_HEADERS);
    vm.heap
        .set_own_prop(oid, k_hdr, Value::from_obj_id(headers_oid));
    if let Some(sv) = body_stream {
        let k_body = vm.interner.intern(K_RESP_BODY);
        vm.heap.set_own_prop(oid, k_body, sv);
    }
    (oid, resp_id)
}

fn parse_response_init(
    vm: &mut Vm,
    init: Value,
) -> Result<(u16, String, u32, usize), Value> {
    let mut status: u16 = 200;
    let mut status_text = String::new();
    let (hdr_oid, hid) = alloc_headers_obj(vm, HeadersData::default());

    if !init.is_nullish() {
        if !init.is_obj() {
            return Err(vm.throw_type_error("ResponseInit must be an object"));
        }
        let st_v = get_prop_named(vm, init, "status")?;
        if !st_v.is_undefined() {
            let n = to_number_checked(vm, st_v)?;
            if !n.is_finite() || n < 200.0 || n > 599.0 {
                return Err(vm.throw_range_error(format!(
                    "Response status {n} is outside the valid range [200, 599]"
                )));
            }
            status = n.trunc() as u16;
        }
        let stx_v = get_prop_named(vm, init, "statusText")?;
        if !stx_v.is_undefined() {
            status_text = to_string_checked(vm, stx_v)?;
        }
        let h_v = get_prop_named(vm, init, "headers")?;
        if !h_v.is_undefined() {
            fill_headers_from_init(vm, hid, h_v)?;
        }
    }
    Ok((status, status_text, hdr_oid, hid))
}

fn response_ctor(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let body_v = args.first().copied().unwrap_or(Value::NULL);
    let init = args.get(1).copied().unwrap_or(Value::UNDEFINED);

    let (status, status_text, hdr_oid, hid) = parse_response_init(vm, init)?;
    let (body, default_ct) = extract_body_and_content_type(vm, body_v)?;

    if !matches!(body, BodyStorage::None) && matches!(status, 101 | 204 | 205 | 304) {
        return Err(vm.throw_type_error(format!(
            "Response with null body status {status} cannot have a body"
        )));
    }
    if let Some(ct) = default_ct {
        let has_ct = vm.web_streams_state.headers[hid]
            .entries
            .iter()
            .any(|(k, _)| k == "content-type");
        if !has_ct {
            headers_set_pair(
                &mut vm.web_streams_state.headers[hid],
                "content-type".to_owned(),
                ct,
            );
        }
    }

    let (oid, _) = alloc_response_obj(
        vm,
        ResponseData {
            status,
            status_text,
            url: String::new(),
            redirected: false,
            resp_type: "default".to_owned(),
            body,
            body_used: false,
        },
        hdr_oid,
    );
    Ok(Value::from_obj_id(oid))
}

fn response_static_json(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let data = args.first().copied().unwrap_or(Value::UNDEFINED);
    let init = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let json_str = stringify_json_val(vm, data)?;
    let (status, status_text, hdr_oid, hid) = parse_response_init(vm, init)?;
    if matches!(status, 101 | 204 | 205 | 304) {
        return Err(vm.throw_type_error(format!(
            "Response with null body status {status} cannot have a body"
        )));
    }
    let has_ct = vm.web_streams_state.headers[hid]
        .entries
        .iter()
        .any(|(k, _)| k == "content-type");
    if !has_ct {
        headers_set_pair(
            &mut vm.web_streams_state.headers[hid],
            "content-type".to_owned(),
            "application/json".to_owned(),
        );
    }
    let bytes = json_str.into_bytes();
    let n = bytes.len();
    let (oid, _) = alloc_response_obj(
        vm,
        ResponseData {
            status,
            status_text,
            url: String::new(),
            redirected: false,
            resp_type: "default".to_owned(),
            body: BodyStorage::Bytes(Arc::new(bytes), 0, n),
            body_used: false,
        },
        hdr_oid,
    );
    Ok(Value::from_obj_id(oid))
}

fn response_static_redirect(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    if args.is_empty() {
        return Err(vm.throw_type_error("Response.redirect requires at least 1 argument"));
    }
    let url = extract_url_string(vm, args[0])?;
    if url.is_empty() {
        return Err(vm.throw_type_error("Response.redirect: invalid empty URL"));
    }
    let status: u16 = match args.get(1).copied() {
        None => 302,
        Some(v) if v.is_undefined() => 302,
        Some(v) => {
            let n = to_number_checked(vm, v)?;
            let code = if n.is_finite() { n.trunc() as i64 } else { -1 };
            if !matches!(code, 301 | 302 | 303 | 307 | 308) {
                return Err(vm.throw_range_error(format!(
                    "Response.redirect: invalid redirect status {code}"
                )));
            }
            code as u16
        }
    };
    let mut hdrs = HeadersData::default();
    headers_set_pair(&mut hdrs, "location".to_owned(), url);
    let (hdr_oid, _) = alloc_headers_obj(vm, hdrs);
    let (oid, _) = alloc_response_obj(
        vm,
        ResponseData {
            status,
            status_text: String::new(),
            url: String::new(),
            redirected: false,
            resp_type: "default".to_owned(),
            body: BodyStorage::None,
            body_used: false,
        },
        hdr_oid,
    );
    Ok(Value::from_obj_id(oid))
}

fn response_static_error(vm: &mut Vm, _this: Value, _args: &[Value]) -> Result<Value, Value> {
    let (hdr_oid, _) = alloc_headers_obj(vm, HeadersData::default());
    let (oid, _) = alloc_response_obj(
        vm,
        ResponseData {
            status: 0,
            status_text: String::new(),
            url: String::new(),
            redirected: false,
            resp_type: "error".to_owned(),
            body: BodyStorage::None,
            body_used: false,
        },
        hdr_oid,
    );
    Ok(Value::from_obj_id(oid))
}

fn response_get_status(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(resp_id) = get_internal_id(vm, this, KIND_RESPONSE) else {
        return Err(vm.throw_type_error("Illegal invocation: not a Response"));
    };
    Ok(Value::from_int(vm.web_streams_state.responses[resp_id].status as i32))
}

fn response_get_status_text(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(resp_id) = get_internal_id(vm, this, KIND_RESPONSE) else {
        return Err(vm.throw_type_error("Illegal invocation: not a Response"));
    };
    let st = vm.web_streams_state.responses[resp_id].status_text.clone();
    Ok(Value::from_str_id(vm.heap.alloc_string(st)))
}

fn response_get_ok(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(resp_id) = get_internal_id(vm, this, KIND_RESPONSE) else {
        return Err(vm.throw_type_error("Illegal invocation: not a Response"));
    };
    let status = vm.web_streams_state.responses[resp_id].status;
    Ok(Value::from_bool((200..=299).contains(&status)))
}

fn response_get_headers(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(_) = get_internal_id(vm, this, KIND_RESPONSE) else {
        return Err(vm.throw_type_error("Illegal invocation: not a Response"));
    };
    let k_hdr = vm.interner.intern(K_RESP_HEADERS);
    Ok(vm
        .heap
        .get_own_prop(this.as_obj_id().unwrap(), k_hdr)
        .unwrap_or(Value::UNDEFINED))
}

fn response_get_url(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(resp_id) = get_internal_id(vm, this, KIND_RESPONSE) else {
        return Err(vm.throw_type_error("Illegal invocation: not a Response"));
    };
    let u = vm.web_streams_state.responses[resp_id].url.clone();
    Ok(Value::from_str_id(vm.heap.alloc_string(u)))
}

fn response_get_redirected(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(resp_id) = get_internal_id(vm, this, KIND_RESPONSE) else {
        return Err(vm.throw_type_error("Illegal invocation: not a Response"));
    };
    Ok(Value::from_bool(vm.web_streams_state.responses[resp_id].redirected))
}

fn response_get_type(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(resp_id) = get_internal_id(vm, this, KIND_RESPONSE) else {
        return Err(vm.throw_type_error("Illegal invocation: not a Response"));
    };
    let t = vm.web_streams_state.responses[resp_id].resp_type.clone();
    Ok(Value::from_str_id(vm.heap.alloc_string(t)))
}

fn response_get_body(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(resp_id) = get_internal_id(vm, this, KIND_RESPONSE) else {
        return Err(vm.throw_type_error("Illegal invocation: not a Response"));
    };
    let resp_oid = this.as_obj_id().unwrap();
    let body = vm.web_streams_state.responses[resp_id].body.clone();
    match body {
        BodyStorage::None => Ok(Value::NULL),
        BodyStorage::Stream(sv) => Ok(sv),
        BodyStorage::Bytes(arc, s, e) => {
            let rs_val = alloc_bytes_readable_stream(vm, arc, s, e);
            vm.web_streams_state.responses[resp_id].body = BodyStorage::Stream(rs_val);
            let k_body = vm.interner.intern(K_RESP_BODY);
            vm.heap.set_own_prop(resp_oid, k_body, rs_val);
            Ok(rs_val)
        }
    }
}

fn response_get_body_used(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(resp_id) = get_internal_id(vm, this, KIND_RESPONSE) else {
        return Err(vm.throw_type_error("Illegal invocation: not a Response"));
    };
    let used = is_body_disturbed_or_locked(
        vm,
        vm.web_streams_state.responses[resp_id].body_used,
        &vm.web_streams_state.responses[resp_id].body,
    );
    Ok(Value::from_bool(used))
}

fn response_clone(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(resp_id) = get_internal_id(vm, this, KIND_RESPONSE) else {
        return Err(vm.throw_type_error("Illegal invocation: not a Response"));
    };
    let resp_oid = this.as_obj_id().unwrap();
    let used = is_body_disturbed_or_locked(
        vm,
        vm.web_streams_state.responses[resp_id].body_used,
        &vm.web_streams_state.responses[resp_id].body,
    );
    if used {
        return Err(vm.throw_type_error("Response body is already used and cannot be cloned"));
    }
    let (status, status_text, url, redirected, resp_type, body) = {
        let r = &vm.web_streams_state.responses[resp_id];
        (
            r.status,
            r.status_text.clone(),
            r.url.clone(),
            r.redirected,
            r.resp_type.clone(),
            r.body.clone(),
        )
    };
    let cloned_body = match body {
        BodyStorage::None => BodyStorage::None,
        BodyStorage::Bytes(arc, s, e) => BodyStorage::Bytes(Arc::clone(&arc), s, e),
        BodyStorage::Stream(rs_val) => {
            let Some(rs_id) = get_internal_id(vm, rs_val, KIND_READABLE_STREAM) else {
                return Err(vm.throw_type_error("Invalid Response body stream"));
            };
            let (b1, b2) = readable_stream_tee_internal(vm, rs_val.as_obj_id().unwrap(), rs_id)?;
            let b1_v = Value::from_obj_id(b1);
            vm.web_streams_state.responses[resp_id].body = BodyStorage::Stream(b1_v);
            let k_body = vm.interner.intern(K_RESP_BODY);
            vm.heap.set_own_prop(resp_oid, k_body, b1_v);
            BodyStorage::Stream(Value::from_obj_id(b2))
        }
    };
    let k_hdr = vm.interner.intern(K_RESP_HEADERS);
    let hdr_data = vm
        .heap
        .get_own_prop(resp_oid, k_hdr)
        .and_then(|v| get_internal_id(vm, v, KIND_HEADERS))
        .map(|hid| vm.web_streams_state.headers[hid].clone())
        .unwrap_or_default();
    let (new_hdr_oid, _) = alloc_headers_obj(vm, hdr_data);
    let (new_oid, _) = alloc_response_obj(
        vm,
        ResponseData {
            status,
            status_text,
            url,
            redirected,
            resp_type,
            body: cloned_body,
            body_used: false,
        },
        new_hdr_oid,
    );
    Ok(Value::from_obj_id(new_oid))
}

fn response_consume(vm: &mut Vm, this: Value, format: DrainFormat) -> Value {
    let Some(resp_id) = get_internal_id(vm, this, KIND_RESPONSE) else {
        let err = vm.throw_type_error("Illegal invocation: not a Response");
        return vm.alloc_rejected_promise(err);
    };
    let used = is_body_disturbed_or_locked(
        vm,
        vm.web_streams_state.responses[resp_id].body_used,
        &vm.web_streams_state.responses[resp_id].body,
    );
    if used {
        let err = vm.throw_type_error("Body has already been consumed");
        return vm.alloc_rejected_promise(err);
    }
    let body_clone = vm.web_streams_state.responses[resp_id].body.clone();
    if !matches!(body_clone, BodyStorage::None) {
        vm.web_streams_state.responses[resp_id].body_used = true;
    }
    let ct = match format {
        DrainFormat::Blob => {
            header_content_type_for_owner(vm, this.as_obj_id().unwrap(), K_RESP_HEADERS)
        }
        DrainFormat::FormData => {
            header_raw_content_type_for_owner(vm, this.as_obj_id().unwrap(), K_RESP_HEADERS)
        }
        _ => String::new(),
    };
    consume_body_storage(vm, body_clone, format, ct)
}

fn response_text(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(response_consume(vm, this, DrainFormat::Text))
}

fn response_json(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(response_consume(vm, this, DrainFormat::Json))
}

fn response_array_buffer(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(response_consume(vm, this, DrainFormat::ArrayBuffer))
}

fn response_bytes(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(response_consume(vm, this, DrainFormat::Bytes))
}

fn response_blob(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(response_consume(vm, this, DrainFormat::Blob))
}

fn response_form_data(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(response_consume(vm, this, DrainFormat::FormData))
}

// --- `fetch(input, init?)` (100% Sandbox-Safe via `HostFetch`) ---

fn execute_host_fetch(
    vm: &mut Vm,
    url: String,
    method: String,
    headers: Vec<(String, String)>,
    body: Option<Vec<u8>>,
    signal_id: Option<usize>,
    out_p: u32,
) {
    if let Some(sid) = signal_id {
        check_signal_timeout(vm, sid);
        if vm.web_streams_state.signals[sid].aborted {
            let reason = vm.web_streams_state.signals[sid].reason;
            settle_promise_oid(vm, out_p, PromiseState::Rejected, reason);
            return;
        }
    }

    let Some(mut transport) = vm.sandbox.fetch.take() else {
        let err = vm.throw_type_error(
            "fetch() is disabled in this sandbox: no HostFetch transport is configured",
        );
        settle_promise_oid(vm, out_p, PromiseState::Rejected, err);
        return;
    };

    vm.pause_cpu_timer();
    let res = transport.fetch(FetchRequest {
        url: url.clone(),
        method,
        headers,
        body,
    });
    vm.resume_cpu_timer();
    vm.sandbox.fetch = Some(transport);

    if let Some(sid) = signal_id {
        check_signal_timeout(vm, sid);
        if vm.web_streams_state.signals[sid].aborted {
            let reason = vm.web_streams_state.signals[sid].reason;
            settle_promise_oid(vm, out_p, PromiseState::Rejected, reason);
            return;
        }
    }

    match res {
        Ok(fresp) => {
            let mut hdr_data = HeadersData::default();
            for (k, v) in fresp.headers {
                let lk = k.to_ascii_lowercase();
                if is_valid_header_name(&lk) {
                    let nv = v.trim_matches(|c| matches!(c, ' ' | '\t' | '\r' | '\n')).to_owned();
                    hdr_data.entries.push((lk, nv));
                }
            }
            let (hdr_oid, _) = alloc_headers_obj(vm, hdr_data);
            let resp_url = if fresp.url.is_empty() { url } else { fresp.url };
            let body_storage = if fresp.body.is_empty() && matches!(fresp.status, 101 | 204 | 205 | 304)
            {
                BodyStorage::None
            } else {
                let n = fresp.body.len();
                BodyStorage::Bytes(Arc::new(fresp.body), 0, n)
            };
            let (resp_oid, _) = alloc_response_obj(
                vm,
                ResponseData {
                    status: fresp.status,
                    status_text: fresp.status_text,
                    url: resp_url,
                    redirected: false,
                    resp_type: "basic".to_owned(),
                    body: body_storage,
                    body_used: false,
                },
                hdr_oid,
            );
            settle_promise_oid(vm, out_p, PromiseState::Fulfilled, Value::from_obj_id(resp_oid));
        }
        Err(msg) => {
            let err = vm.throw_type_error(format!("fetch failed: {msg}"));
            settle_promise_oid(vm, out_p, PromiseState::Rejected, err);
        }
    }
}

fn global_fetch(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    // Per WHATWG Fetch, `fetch()` ALWAYS returns a Promise (never throws synchronously).
    let (req_oid, req_id) = match build_request_from_args(vm, args) {
        Ok(r) => r,
        Err(e) => return Ok(vm.alloc_rejected_promise(e)),
    };

    let k_sig = vm.interner.intern(K_REQ_SIGNAL);
    let signal_id = vm
        .heap
        .get_own_prop(req_oid, k_sig)
        .and_then(|v| get_internal_id(vm, v, KIND_ABORT_SIGNAL));

    if let Some(sid) = signal_id {
        check_signal_timeout(vm, sid);
        if vm.web_streams_state.signals[sid].aborted {
            let reason = vm.web_streams_state.signals[sid].reason;
            return Ok(vm.alloc_rejected_promise(reason));
        }
    }

    // Fail fast with zero ambient network access when no `HostFetch` is registered.
    if vm.sandbox.fetch.is_none() {
        let err = vm.throw_type_error(
            "fetch() is disabled in this sandbox: no HostFetch transport is configured",
        );
        return Ok(vm.alloc_rejected_promise(err));
    }

    let k_hdr = vm.interner.intern(K_REQ_HEADERS);
    let headers = vm
        .heap
        .get_own_prop(req_oid, k_hdr)
        .and_then(|v| get_internal_id(vm, v, KIND_HEADERS))
        .map(|hid| headers_sorted_pairs(&vm.web_streams_state.headers[hid]))
        .unwrap_or_default();

    let (url, method, body) = {
        let r = &vm.web_streams_state.requests[req_id];
        (r.url.clone(), r.method.clone(), r.body.clone())
    };

    match body {
        BodyStorage::None => {
            let (out_p, _) = vm.alloc_pending_promise();
            execute_host_fetch(vm, url, method, headers, None, signal_id, out_p);
            Ok(Value::from_obj_id(out_p))
        }
        BodyStorage::Bytes(arc, s, e) => {
            vm.web_streams_state.requests[req_id].body_used = true;
            let (out_p, _) = vm.alloc_pending_promise();
            execute_host_fetch(
                vm,
                url,
                method,
                headers,
                Some(arc[s..e].to_vec()),
                signal_id,
                out_p,
            );
            Ok(Value::from_obj_id(out_p))
        }
        BodyStorage::Stream(rs_val) => {
            if is_body_disturbed_or_locked(vm, false, &BodyStorage::Stream(rs_val)) {
                let err = vm.throw_type_error("Request body stream is locked or already disturbed");
                return Ok(vm.alloc_rejected_promise(err));
            }
            vm.web_streams_state.requests[req_id].body_used = true;
            Ok(start_drain_stream(
                vm,
                rs_val,
                DrainFormat::Fetch,
                String::new(),
                Some((url, method, headers, signal_id)),
            ))
        }
    }
}

// ============================================================================
// 10. `TextEncoderStream`, `TextDecoderStream`, `CompressionStream`,
//     `DecompressionStream` (WHATWG Encoding & Compression Streams)
// ============================================================================

fn ensure_text_encoder_stream_proto(vm: &mut Vm) -> u32 {
    if vm.web_streams_state.text_encoder_stream_proto != 0 {
        return vm.web_streams_state.text_encoder_stream_proto;
    }
    let proto = vm.heap.alloc_plain_obj();
    vm.web_streams_state.text_encoder_stream_proto = proto;
    def_accessor(vm, proto, "encoding", Some(tes_get_encoding), None);
    def_accessor(vm, proto, "readable", Some(tes_get_readable), None);
    def_accessor(vm, proto, "writable", Some(tes_get_writable), None);
    let ctor = vm.web_streams_state.text_encoder_stream_ctor;
    finalize_lazy_proto(vm, ctor, proto, "TextEncoderStream");
    proto
}

fn ensure_text_decoder_stream_proto(vm: &mut Vm) -> u32 {
    if vm.web_streams_state.text_decoder_stream_proto != 0 {
        return vm.web_streams_state.text_decoder_stream_proto;
    }
    let proto = vm.heap.alloc_plain_obj();
    vm.web_streams_state.text_decoder_stream_proto = proto;
    def_accessor(vm, proto, "encoding", Some(tds_get_encoding), None);
    def_accessor(vm, proto, "fatal", Some(tds_get_fatal), None);
    def_accessor(vm, proto, "ignoreBOM", Some(tds_get_ignore_bom), None);
    def_accessor(vm, proto, "readable", Some(tds_get_readable), None);
    def_accessor(vm, proto, "writable", Some(tds_get_writable), None);
    let ctor = vm.web_streams_state.text_decoder_stream_ctor;
    finalize_lazy_proto(vm, ctor, proto, "TextDecoderStream");
    proto
}

fn ensure_compression_stream_proto(vm: &mut Vm) -> u32 {
    if vm.web_streams_state.compression_stream_proto != 0 {
        return vm.web_streams_state.compression_stream_proto;
    }
    let proto = vm.heap.alloc_plain_obj();
    vm.web_streams_state.compression_stream_proto = proto;
    def_accessor(vm, proto, "readable", Some(cs_get_readable), None);
    def_accessor(vm, proto, "writable", Some(cs_get_writable), None);
    let ctor = vm.web_streams_state.compression_stream_ctor;
    finalize_lazy_proto(vm, ctor, proto, "CompressionStream");
    proto
}

fn ensure_decompression_stream_proto(vm: &mut Vm) -> u32 {
    if vm.web_streams_state.decompression_stream_proto != 0 {
        return vm.web_streams_state.decompression_stream_proto;
    }
    let proto = vm.heap.alloc_plain_obj();
    vm.web_streams_state.decompression_stream_proto = proto;
    def_accessor(vm, proto, "readable", Some(dcs_get_readable), None);
    def_accessor(vm, proto, "writable", Some(dcs_get_writable), None);
    let ctor = vm.web_streams_state.decompression_stream_ctor;
    finalize_lazy_proto(vm, ctor, proto, "DecompressionStream");
    proto
}

fn make_native_transform_pair(
    vm: &mut Vm,
    write_cb: NativeFnPtr,
    close_cb: NativeFnPtr,
    state_id: usize,
) -> (u32, usize, u32, usize) {
    let id_val = Value::from_int(state_id as i32);
    let (rs_oid, rs_id, _) =
        alloc_readable_stream_raw(vm, 0.0, None, Value::UNDEFINED, None, None, None);
    vm.web_streams_state.readable_streams[rs_id].started = true;

    let sink_write = make_bound_cb(vm, write_cb, id_val, Vec::new());
    let sink_close = make_bound_cb(vm, close_cb, id_val, Vec::new());
    let sink_abort = make_bound_cb(
        vm,
        native_transform_abort,
        Value::from_int(rs_id as i32),
        Vec::new(),
    );
    let (ws_oid, ws_id, _) = alloc_writable_stream_raw(
        vm,
        1.0,
        None,
        Value::UNDEFINED,
        Some(sink_write),
        Some(sink_close),
        Some(sink_abort),
    );
    vm.web_streams_state.writable_streams[ws_id].started = true;
    (rs_oid, rs_id, ws_oid, ws_id)
}

fn native_transform_abort(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let rs_id = this.as_int().unwrap_or(0) as usize;
    let reason = args.first().copied().unwrap_or(Value::UNDEFINED);
    readable_error_internal(vm, rs_id, reason);
    Ok(Value::UNDEFINED)
}

// --- `TextEncoderStream` ---

fn tes_sink_write(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let id = this.as_int().unwrap_or(0) as usize;
    let chunk = args.first().copied().unwrap_or(Value::UNDEFINED);
    let s = to_string_checked(vm, chunk)?;
    let (mut pending_hi, rs_id) = {
        let st = &mut vm.web_streams_state.text_enc_streams[id];
        (st.pending_high_surrogate.take(), st.readable_id)
    };
    let mut out = Vec::with_capacity(s.len() + 4);
    let mut units = kodra_ast::wtf16::utf16_units(&s).peekable();
    let mut utf8_buf = [0u8; 4];

    while let Some(u) = units.next() {
        if let Some(hi) = pending_hi.take() {
            if (0xDC00..=0xDFFF).contains(&u) {
                let cp = 0x10000 + ((((hi as u32) - 0xD800) << 10) | ((u as u32) - 0xDC00));
                let ch = char::from_u32(cp).unwrap_or('\u{FFFD}');
                out.extend_from_slice(ch.encode_utf8(&mut utf8_buf).as_bytes());
                continue;
            } else {
                out.extend_from_slice("\u{FFFD}".as_bytes());
            }
        }
        if (0xD800..=0xDBFF).contains(&u) {
            if let Some(&next_u) = units.peek() {
                if (0xDC00..=0xDFFF).contains(&next_u) {
                    units.next();
                    let cp =
                        0x10000 + ((((u as u32) - 0xD800) << 10) | ((next_u as u32) - 0xDC00));
                    let ch = char::from_u32(cp).unwrap_or('\u{FFFD}');
                    out.extend_from_slice(ch.encode_utf8(&mut utf8_buf).as_bytes());
                } else {
                    out.extend_from_slice("\u{FFFD}".as_bytes());
                }
            } else {
                pending_hi = Some(u);
            }
        } else if (0xDC00..=0xDFFF).contains(&u) {
            out.extend_from_slice("\u{FFFD}".as_bytes());
        } else if let Some(ch) = char::from_u32(u as u32) {
            out.extend_from_slice(ch.encode_utf8(&mut utf8_buf).as_bytes());
        }
    }

    vm.web_streams_state.text_enc_streams[id].pending_high_surrogate = pending_hi;
    if !out.is_empty() {
        let ta = alloc_uint8_array_from_bytes(vm, out);
        readable_enqueue_internal(vm, rs_id, ta)?;
    }
    Ok(Value::UNDEFINED)
}

fn tes_sink_close(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let id = this.as_int().unwrap_or(0) as usize;
    let (pending_hi, rs_id) = {
        let st = &mut vm.web_streams_state.text_enc_streams[id];
        (st.pending_high_surrogate.take(), st.readable_id)
    };
    if pending_hi.is_some() {
        let ta = alloc_uint8_array_from_bytes(vm, vec![0xEF, 0xBF, 0xBD]);
        let _ = readable_enqueue_internal(vm, rs_id, ta);
    }
    let _ = readable_close_internal(vm, rs_id);
    Ok(Value::UNDEFINED)
}

fn text_encoder_stream_ctor(vm: &mut Vm, _this: Value, _args: &[Value]) -> Result<Value, Value> {
    let proto = ensure_text_encoder_stream_proto(vm);
    let id = vm.web_streams_state.text_enc_streams.len();
    let (rs_oid, rs_id, ws_oid, _) =
        make_native_transform_pair(vm, tes_sink_write, tes_sink_close, id);
    vm.web_streams_state
        .text_enc_streams
        .push(TextEncoderStreamData {
            pending_high_surrogate: None,
            readable_id: rs_id,
        });
    let oid = alloc_instance(vm, proto, KIND_TEXT_ENCODER_STREAM, id);
    let k_r = vm.interner.intern(K_TS_READABLE);
    let k_w = vm.interner.intern(K_TS_WRITABLE);
    vm.heap.set_own_prop(oid, k_r, Value::from_obj_id(rs_oid));
    vm.heap.set_own_prop(oid, k_w, Value::from_obj_id(ws_oid));
    Ok(Value::from_obj_id(oid))
}

fn tes_get_encoding(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(_) = get_internal_id(vm, this, KIND_TEXT_ENCODER_STREAM) else {
        return Err(vm.throw_type_error("Illegal invocation: not a TextEncoderStream"));
    };
    Ok(Value::from_str_id(vm.heap.alloc_str("utf-8")))
}

fn tes_get_readable(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(_) = get_internal_id(vm, this, KIND_TEXT_ENCODER_STREAM) else {
        return Err(vm.throw_type_error("Illegal invocation: not a TextEncoderStream"));
    };
    let k_r = vm.interner.intern(K_TS_READABLE);
    Ok(vm
        .heap
        .get_own_prop(this.as_obj_id().unwrap(), k_r)
        .unwrap_or(Value::UNDEFINED))
}

fn tes_get_writable(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(_) = get_internal_id(vm, this, KIND_TEXT_ENCODER_STREAM) else {
        return Err(vm.throw_type_error("Illegal invocation: not a TextEncoderStream"));
    };
    let k_w = vm.interner.intern(K_TS_WRITABLE);
    Ok(vm
        .heap
        .get_own_prop(this.as_obj_id().unwrap(), k_w)
        .unwrap_or(Value::UNDEFINED))
}

// --- `TextDecoderStream` ---

fn tds_sink_write(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let id = this.as_int().unwrap_or(0) as usize;
    let chunk = args.first().copied().unwrap_or(Value::UNDEFINED);
    let (decoder_val, rs_id) = {
        let st = &vm.web_streams_state.text_dec_streams[id];
        (st.decoder_val, st.readable_id)
    };
    let decode_fn = get_prop_named(vm, decoder_val, "decode")?;
    let opts_oid = vm.heap.alloc_plain_obj();
    let k_stream = vm.interner.intern("stream");
    vm.heap.set_own_prop(opts_oid, k_stream, Value::TRUE);
    match vm.call_value(decode_fn, decoder_val, &[chunk, Value::from_obj_id(opts_oid)]) {
        Ok(res) => {
            let non_empty = res
                .as_str_id()
                .is_some_and(|sid| !vm.heap.str_ref(sid).is_empty());
            if non_empty {
                readable_enqueue_internal(vm, rs_id, res)?;
            }
            Ok(Value::UNDEFINED)
        }
        Err(e) => {
            readable_error_internal(vm, rs_id, e);
            Err(e)
        }
    }
}

fn tds_sink_close(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let id = this.as_int().unwrap_or(0) as usize;
    let (decoder_val, rs_id) = {
        let st = &vm.web_streams_state.text_dec_streams[id];
        (st.decoder_val, st.readable_id)
    };
    let decode_fn = get_prop_named(vm, decoder_val, "decode")?;
    match vm.call_value(decode_fn, decoder_val, &[]) {
        Ok(res) => {
            let non_empty = res
                .as_str_id()
                .is_some_and(|sid| !vm.heap.str_ref(sid).is_empty());
            if non_empty {
                let _ = readable_enqueue_internal(vm, rs_id, res);
            }
            let _ = readable_close_internal(vm, rs_id);
            Ok(Value::UNDEFINED)
        }
        Err(e) => {
            readable_error_internal(vm, rs_id, e);
            Err(e)
        }
    }
}

fn text_decoder_stream_ctor(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let td_atom = vm.interner.intern("TextDecoder");
    let Some(td_ctor) = vm.get_global(td_atom) else {
        return Err(vm.throw_type_error("TextDecoder is not available"));
    };
    let decoder_val = vm.construct_value(td_ctor, args)?;
    let enc_v = get_prop_named(vm, decoder_val, "encoding")?;
    let encoding = to_string_checked(vm, enc_v)?;
    let fatal_v = get_prop_named(vm, decoder_val, "fatal")?;
    let ibom_v = get_prop_named(vm, decoder_val, "ignoreBOM")?;
    let fatal = vm.is_truthy(fatal_v);
    let ignore_bom = vm.is_truthy(ibom_v);

    let proto = ensure_text_decoder_stream_proto(vm);
    let id = vm.web_streams_state.text_dec_streams.len();
    let (rs_oid, rs_id, ws_oid, _) =
        make_native_transform_pair(vm, tds_sink_write, tds_sink_close, id);
    vm.web_streams_state
        .text_dec_streams
        .push(TextDecoderStreamData {
            decoder_val,
            encoding,
            fatal,
            ignore_bom,
            readable_id: rs_id,
        });
    let oid = alloc_instance(vm, proto, KIND_TEXT_DECODER_STREAM, id);
    let k_r = vm.interner.intern(K_TS_READABLE);
    let k_w = vm.interner.intern(K_TS_WRITABLE);
    vm.heap.set_own_prop(oid, k_r, Value::from_obj_id(rs_oid));
    vm.heap.set_own_prop(oid, k_w, Value::from_obj_id(ws_oid));
    Ok(Value::from_obj_id(oid))
}

fn tds_get_encoding(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(id) = get_internal_id(vm, this, KIND_TEXT_DECODER_STREAM) else {
        return Err(vm.throw_type_error("Illegal invocation: not a TextDecoderStream"));
    };
    let s = vm.web_streams_state.text_dec_streams[id].encoding.clone();
    Ok(Value::from_str_id(vm.heap.alloc_string(s)))
}

fn tds_get_fatal(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(id) = get_internal_id(vm, this, KIND_TEXT_DECODER_STREAM) else {
        return Err(vm.throw_type_error("Illegal invocation: not a TextDecoderStream"));
    };
    Ok(Value::from_bool(
        vm.web_streams_state.text_dec_streams[id].fatal,
    ))
}

fn tds_get_ignore_bom(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(id) = get_internal_id(vm, this, KIND_TEXT_DECODER_STREAM) else {
        return Err(vm.throw_type_error("Illegal invocation: not a TextDecoderStream"));
    };
    Ok(Value::from_bool(
        vm.web_streams_state.text_dec_streams[id].ignore_bom,
    ))
}

fn tds_get_readable(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(_) = get_internal_id(vm, this, KIND_TEXT_DECODER_STREAM) else {
        return Err(vm.throw_type_error("Illegal invocation: not a TextDecoderStream"));
    };
    let k_r = vm.interner.intern(K_TS_READABLE);
    Ok(vm
        .heap
        .get_own_prop(this.as_obj_id().unwrap(), k_r)
        .unwrap_or(Value::UNDEFINED))
}

fn tds_get_writable(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(_) = get_internal_id(vm, this, KIND_TEXT_DECODER_STREAM) else {
        return Err(vm.throw_type_error("Illegal invocation: not a TextDecoderStream"));
    };
    let k_w = vm.interner.intern(K_TS_WRITABLE);
    Ok(vm
        .heap
        .get_own_prop(this.as_obj_id().unwrap(), k_w)
        .unwrap_or(Value::UNDEFINED))
}

// --- `CompressionStream` & `DecompressionStream` (`gzip`, `deflate`, `deflate-raw`) ---

fn parse_compression_format(vm: &mut Vm, args: &[Value]) -> Result<CompressionFormat, Value> {
    let Some(&arg) = args.first() else {
        return Err(vm.throw_type_error(
            "Compression format argument required ('gzip', 'deflate', or 'deflate-raw')",
        ));
    };
    let s = to_string_checked(vm, arg)?;
    match s.as_str() {
        "gzip" => Ok(CompressionFormat::Gzip),
        "deflate" => Ok(CompressionFormat::Deflate),
        "deflate-raw" => Ok(CompressionFormat::DeflateRaw),
        _ => Err(vm.throw_type_error(format!(
            "Unsupported compression format '{s}': expected 'gzip', 'deflate', or 'deflate-raw'"
        ))),
    }
}

fn codec_sink_write(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    use std::io::Write;
    let id = this.as_int().unwrap_or(0) as usize;
    let chunk = args.first().copied().unwrap_or(Value::UNDEFINED);
    let rs_id = vm.web_streams_state.codec_streams[id].readable_id;
    let input = match crate::web_apis::read_buffer_source(vm, chunk) {
        Ok(b) => b,
        Err(e) => {
            readable_error_internal(vm, rs_id, e);
            return Err(e);
        }
    };

    let produced: Result<Vec<u8>, String> = match &mut vm.web_streams_state.codec_streams[id].handle
    {
        CodecHandle::EncGzip(w) => w
            .write_all(&input)
            .map(|()| std::mem::take(w.get_mut()))
            .map_err(|e| e.to_string()),
        CodecHandle::EncDeflate(w) => w
            .write_all(&input)
            .map(|()| std::mem::take(w.get_mut()))
            .map_err(|e| e.to_string()),
        CodecHandle::EncDeflateRaw(w) => w
            .write_all(&input)
            .map(|()| std::mem::take(w.get_mut()))
            .map_err(|e| e.to_string()),
        CodecHandle::DecGzip(w) => w
            .write_all(&input)
            .and_then(|()| w.flush())
            .map(|()| std::mem::take(w.get_mut()))
            .map_err(|e| e.to_string()),
        CodecHandle::DecDeflate(w) => w
            .write_all(&input)
            .and_then(|()| w.flush())
            .map(|()| std::mem::take(w.get_mut()))
            .map_err(|e| e.to_string()),
        CodecHandle::DecDeflateRaw(w) => w
            .write_all(&input)
            .and_then(|()| w.flush())
            .map(|()| std::mem::take(w.get_mut()))
            .map_err(|e| e.to_string()),
        CodecHandle::Finished => Err("Stream codec is already finished".to_owned()),
    };

    match produced {
        Ok(out) => {
            if !out.is_empty() {
                if vm.heap.would_exceed_memory_limit(out.len()) {
                    let err = vm.throw_range_error(
                        "CompressionStream output exceeds sandbox memory limit",
                    );
                    readable_error_internal(vm, rs_id, err);
                    return Err(err);
                }
                let ta = alloc_uint8_array_from_bytes(vm, out);
                readable_enqueue_internal(vm, rs_id, ta)?;
            }
            Ok(Value::UNDEFINED)
        }
        Err(msg) => {
            let err = vm.throw_type_error(format!("Compression/Decompression failed: {msg}"));
            readable_error_internal(vm, rs_id, err);
            Err(err)
        }
    }
}

fn codec_sink_close(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let id = this.as_int().unwrap_or(0) as usize;
    let rs_id = vm.web_streams_state.codec_streams[id].readable_id;
    let handle = std::mem::replace(
        &mut vm.web_streams_state.codec_streams[id].handle,
        CodecHandle::Finished,
    );
    let final_bytes: Result<Vec<u8>, String> = match handle {
        CodecHandle::EncGzip(w) => w.finish().map_err(|e| e.to_string()),
        CodecHandle::EncDeflate(w) => w.finish().map_err(|e| e.to_string()),
        CodecHandle::EncDeflateRaw(w) => w.finish().map_err(|e| e.to_string()),
        CodecHandle::DecGzip(w) => w.finish().map_err(|e| e.to_string()),
        CodecHandle::DecDeflate(w) => w.finish().map_err(|e| e.to_string()),
        CodecHandle::DecDeflateRaw(w) => w.finish().map_err(|e| e.to_string()),
        CodecHandle::Finished => Ok(Vec::new()),
    };

    match final_bytes {
        Ok(out) => {
            if !out.is_empty() {
                if vm.heap.would_exceed_memory_limit(out.len()) {
                    let err = vm.throw_range_error(
                        "CompressionStream output exceeds sandbox memory limit",
                    );
                    readable_error_internal(vm, rs_id, err);
                    return Err(err);
                }
                let ta = alloc_uint8_array_from_bytes(vm, out);
                let _ = readable_enqueue_internal(vm, rs_id, ta);
            }
            let _ = readable_close_internal(vm, rs_id);
            Ok(Value::UNDEFINED)
        }
        Err(msg) => {
            let err = vm.throw_type_error(format!("Corrupt or truncated compressed data: {msg}"));
            readable_error_internal(vm, rs_id, err);
            Err(err)
        }
    }
}

fn compression_stream_ctor(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let format = parse_compression_format(vm, args)?;
    let proto = ensure_compression_stream_proto(vm);
    let id = vm.web_streams_state.codec_streams.len();
    let (rs_oid, rs_id, ws_oid, _) =
        make_native_transform_pair(vm, codec_sink_write, codec_sink_close, id);
    vm.web_streams_state.codec_streams.push(CodecStreamData {
        format,
        compress: true,
        handle: CodecHandle::new(format, true),
        readable_id: rs_id,
    });
    let oid = alloc_instance(vm, proto, KIND_COMPRESSION_STREAM, id);
    let k_r = vm.interner.intern(K_TS_READABLE);
    let k_w = vm.interner.intern(K_TS_WRITABLE);
    vm.heap.set_own_prop(oid, k_r, Value::from_obj_id(rs_oid));
    vm.heap.set_own_prop(oid, k_w, Value::from_obj_id(ws_oid));
    Ok(Value::from_obj_id(oid))
}

fn decompression_stream_ctor(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let format = parse_compression_format(vm, args)?;
    let proto = ensure_decompression_stream_proto(vm);
    let id = vm.web_streams_state.codec_streams.len();
    let (rs_oid, rs_id, ws_oid, _) =
        make_native_transform_pair(vm, codec_sink_write, codec_sink_close, id);
    vm.web_streams_state.codec_streams.push(CodecStreamData {
        format,
        compress: false,
        handle: CodecHandle::new(format, false),
        readable_id: rs_id,
    });
    let oid = alloc_instance(vm, proto, KIND_DECOMPRESSION_STREAM, id);
    let k_r = vm.interner.intern(K_TS_READABLE);
    let k_w = vm.interner.intern(K_TS_WRITABLE);
    vm.heap.set_own_prop(oid, k_r, Value::from_obj_id(rs_oid));
    vm.heap.set_own_prop(oid, k_w, Value::from_obj_id(ws_oid));
    Ok(Value::from_obj_id(oid))
}

fn cs_get_readable(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(_) = get_internal_id(vm, this, KIND_COMPRESSION_STREAM) else {
        return Err(vm.throw_type_error("Illegal invocation: not a CompressionStream"));
    };
    let k_r = vm.interner.intern(K_TS_READABLE);
    Ok(vm
        .heap
        .get_own_prop(this.as_obj_id().unwrap(), k_r)
        .unwrap_or(Value::UNDEFINED))
}

fn cs_get_writable(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(_) = get_internal_id(vm, this, KIND_COMPRESSION_STREAM) else {
        return Err(vm.throw_type_error("Illegal invocation: not a CompressionStream"));
    };
    let k_w = vm.interner.intern(K_TS_WRITABLE);
    Ok(vm
        .heap
        .get_own_prop(this.as_obj_id().unwrap(), k_w)
        .unwrap_or(Value::UNDEFINED))
}

fn dcs_get_readable(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(_) = get_internal_id(vm, this, KIND_DECOMPRESSION_STREAM) else {
        return Err(vm.throw_type_error("Illegal invocation: not a DecompressionStream"));
    };
    let k_r = vm.interner.intern(K_TS_READABLE);
    Ok(vm
        .heap
        .get_own_prop(this.as_obj_id().unwrap(), k_r)
        .unwrap_or(Value::UNDEFINED))
}

fn dcs_get_writable(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(_) = get_internal_id(vm, this, KIND_DECOMPRESSION_STREAM) else {
        return Err(vm.throw_type_error("Illegal invocation: not a DecompressionStream"));
    };
    let k_w = vm.interner.intern(K_TS_WRITABLE);
    Ok(vm
        .heap
        .get_own_prop(this.as_obj_id().unwrap(), k_w)
        .unwrap_or(Value::UNDEFINED))
}

// ============================================================================
// 11. Optional Standalone CLI Cooperative Timers (`setTimeout` / `clearTimeout`)
// ============================================================================
// Installed ONLY by `kodra-cli` outside `--sandbox` mode (NOT by `Vm::new()`),
// keeping embedded / Convex / sandboxed VMs 100% deterministic and untouched.

fn cli_timer_fire(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let id = this.as_int().unwrap_or(0);
    if let Some(pos) = vm
        .web_streams_state
        .cancelled_timers
        .iter()
        .position(|&c| c == id)
    {
        vm.web_streams_state.cancelled_timers.swap_remove(pos);
        return Ok(Value::UNDEFINED);
    }
    let Some(&cb) = args.first() else {
        return Ok(Value::UNDEFINED);
    };
    // `enqueue_microtask` appends one trailing resolution arg; strip it so user callback gets exact `extra_args`.
    let call_args = if args.len() > 2 {
        &args[1..args.len() - 1]
    } else {
        &[]
    };
    let _ = vm.call_value(cb, Value::UNDEFINED, call_args);
    Ok(Value::UNDEFINED)
}

fn cli_set_timeout(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let id = vm.web_streams_state.next_timer_id.max(1);
    vm.web_streams_state.next_timer_id = id.wrapping_add(1).max(1);
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    if !is_callable(vm, cb) {
        return Ok(Value::from_int(id));
    }
    let mut bound_args = Vec::with_capacity(args.len());
    bound_args.push(cb);
    if args.len() > 2 {
        bound_args.extend_from_slice(&args[2..]);
    }
    let runner = make_bound_cb(vm, cli_timer_fire, Value::from_int(id), bound_args);
    let dummy_pid = ensure_dummy_promise_pid(vm);
    vm.enqueue_microtask(runner, Value::UNDEFINED, dummy_pid);
    Ok(Value::from_int(id))
}

fn cli_clear_timeout(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(&arg) = args.first() else {
        return Ok(Value::UNDEFINED);
    };
    if arg.is_nullish() {
        return Ok(Value::UNDEFINED);
    }
    let n = to_number_checked(vm, arg)?;
    if n.is_finite() {
        let id = n.trunc() as i32;
        if id > 0 && !vm.web_streams_state.cancelled_timers.contains(&id) {
            vm.web_streams_state.cancelled_timers.push(id);
        }
    }
    Ok(Value::UNDEFINED)
}

pub(crate) fn install_cli_timers_on_vm(vm: &mut Vm) {
    let global_obj = vm.global_obj;
    builtins::def_global_fn_named_len(vm, global_obj, "setTimeout", 1, cli_set_timeout);
    builtins::def_global_fn_named_len(vm, global_obj, "clearTimeout", 0, cli_clear_timeout);
}

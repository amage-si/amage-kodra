use crate::heap::{Heap, ObjKind, FLAG_HAS_OWN_META, INLINE_SLOTS};
use crate::shape::ShapeId;
use crate::value::Value;
use kodra_ast::{Atom, Interner};
use std::cell::{Cell, RefCell};
use std::mem::MaybeUninit;

/// Bit 6 of `JsObject.flags`: object is a JS Iterator (must match `builtins::FLAG_IS_ITERATOR`).
const FLAG_IS_ITERATOR: u8 = 1 << 6;

const INVALID_ATOM: Atom = Atom(u32::MAX);
const INVALID_STR: u32 = u32::MAX;
const KEY_CACHE_SIZE: usize = 64;
const STR_CACHE_SMALL: usize = 64;
const STR_CACHE_MEDIUM: usize = 256;
const JSON_STR_L1_MASK: usize = 4095; // 4096 4-way buckets = 16384 canonical short-string entries (128 KB)
const TEMPLATE_MAX_PROPS: usize = 16;
const TEMPLATE_MAX_DEPTH: usize = 4;
const PERSIST_TPL_WAYS: usize = 4;
const PERSIST_TPL_MAX_KC_LEN: usize = 32;
const ARR_INLINE_CAP: usize = 16;
const ARR_HINT_MAX_DEPTH: usize = 8;
const MAX_PARSE_DEPTH: usize = 512;
const MAX_STRINGIFY_DEPTH: usize = 256;
const MAX_STRINGIFY_CAP: usize = 4 << 20;
const DEFAULT_MAX_STRINGIFY_BYTES: usize = 256 * 1024 * 1024;
const STRINGIFY_KEY_CACHE_SIZE: usize = 256;
const STRINGIFY_CLEAN_SHAPES_SIZE: usize = 64;

const SWAR_LO: u64 = 0x0101_0101_0101_0101;
const SWAR_HI: u64 = 0x8080_8080_8080_8080;
const SWAR_CTRL: u64 = 0x2020_2020_2020_2020;
const SWAR_QUOTE: u64 = 0x2222_2222_2222_2222;
const SWAR_BSLASH: u64 = 0x5C5C_5C5C_5C5C_5C5C;

/// Exact IEEE-754 powers of ten `10^0 ..= 10^22` (all representable with 0 rounding error in `f64`).
const POW10: [f64; 23] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
    1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
];

const DIGIT_PAIRS: &[u8; 200] = b"\
0001020304050607080910111213141516171819\
2021222324252627282930313233343536373839\
4041424344454647484950515253545556575859\
6061626364656667686970717273747576777879\
8081828384858687888990919293949596979899";

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

/// Returns a non-zero mask with bit 7 set in the lowest byte of `w` (little-endian)
/// that is `< 0x20` (control character), `b'"'`, or `b'\\'`. Returns `0` if all 8 bytes are clean.
#[inline(always)]
fn swar_special_mask(w: u64) -> u64 {
    let q = w ^ SWAR_QUOTE;
    let b = w ^ SWAR_BSLASH;
    let has_q = q.wrapping_sub(SWAR_LO) & !q;
    let has_b = b.wrapping_sub(SWAR_LO) & !b;
    let has_c = w.wrapping_sub(SWAR_CTRL) & !w;
    (has_q | has_b | has_c) & SWAR_HI
}

/// Find the index of the first byte in `bytes` that is `< 0x20`, `b'"'`, or `b'\\'`,
/// or `bytes.len()` if the entire slice is clean.
/// Uses SSE2 16B/32B SIMD on x86_64 (`_mm_subs_epu8` + `_mm_cmpeq_epi8`) with 8B SWAR fallback.
#[inline(always)]
fn find_first_special(bytes: &[u8]) -> usize {
    let len = bytes.len();
    let mut i = 0usize;
    #[cfg(target_arch = "x86_64")]
    {
        if len >= 16 {
            use std::arch::x86_64::*;
            // SAFETY: SSE2 is baseline on every x86_64 CPU.
            // `_mm_subs_epu8(v, 0x1F) == 0` iff unsigned byte `v <= 0x1F` (`v < 0x20`),
            // completely exact across all 256 byte values including UTF-8 `0x80..=0xFF`!
            unsafe {
                let ptr = bytes.as_ptr();
                let v1f = _mm_set1_epi8(0x1F);
                let vzero = _mm_setzero_si128();
                let vq = _mm_set1_epi8(b'"' as i8);
                let vb = _mm_set1_epi8(b'\\' as i8);

                // First 16B immediate check: handles short/medium JSON keys & values in 1 load!
                let c0 = _mm_loadu_si128(ptr as *const __m128i);
                let sp0 = _mm_or_si128(
                    _mm_or_si128(_mm_cmpeq_epi8(c0, vq), _mm_cmpeq_epi8(c0, vb)),
                    _mm_cmpeq_epi8(_mm_subs_epu8(c0, v1f), vzero),
                );
                let m0 = _mm_movemask_epi8(sp0) as u32;
                if m0 != 0 {
                    return m0.trailing_zeros() as usize;
                }
                i = 16;

                while i + 32 <= len {
                    let c1 = _mm_loadu_si128(ptr.add(i) as *const __m128i);
                    let sp1 = _mm_or_si128(
                        _mm_or_si128(_mm_cmpeq_epi8(c1, vq), _mm_cmpeq_epi8(c1, vb)),
                        _mm_cmpeq_epi8(_mm_subs_epu8(c1, v1f), vzero),
                    );
                    let m1 = _mm_movemask_epi8(sp1) as u32;
                    if m1 != 0 {
                        return i + m1.trailing_zeros() as usize;
                    }
                    let c2 = _mm_loadu_si128(ptr.add(i + 16) as *const __m128i);
                    let sp2 = _mm_or_si128(
                        _mm_or_si128(_mm_cmpeq_epi8(c2, vq), _mm_cmpeq_epi8(c2, vb)),
                        _mm_cmpeq_epi8(_mm_subs_epu8(c2, v1f), vzero),
                    );
                    let m2 = _mm_movemask_epi8(sp2) as u32;
                    if m2 != 0 {
                        return i + 16 + m2.trailing_zeros() as usize;
                    }
                    i += 32;
                }
                if i + 16 <= len {
                    let c = _mm_loadu_si128(ptr.add(i) as *const __m128i);
                    let sp = _mm_or_si128(
                        _mm_or_si128(_mm_cmpeq_epi8(c, vq), _mm_cmpeq_epi8(c, vb)),
                        _mm_cmpeq_epi8(_mm_subs_epu8(c, v1f), vzero),
                    );
                    let m = _mm_movemask_epi8(sp) as u32;
                    if m != 0 {
                        return i + m.trailing_zeros() as usize;
                    }
                    i += 16;
                }
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        if len >= 8 {
            let w0 = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
            let m0 = swar_special_mask(w0);
            if m0 != 0 {
                return (m0.trailing_zeros() >> 3) as usize;
            }
            i = 8;
        }
        while i + 32 <= len {
            let w0 = u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
            let m0 = swar_special_mask(w0);
            if m0 != 0 {
                return i + (m0.trailing_zeros() >> 3) as usize;
            }
            let w1 = u64::from_le_bytes(bytes[i + 8..i + 16].try_into().unwrap());
            let m1 = swar_special_mask(w1);
            if m1 != 0 {
                return i + 8 + (m1.trailing_zeros() >> 3) as usize;
            }
            let w2 = u64::from_le_bytes(bytes[i + 16..i + 24].try_into().unwrap());
            let m2 = swar_special_mask(w2);
            if m2 != 0 {
                return i + 16 + (m2.trailing_zeros() >> 3) as usize;
            }
            let w3 = u64::from_le_bytes(bytes[i + 24..i + 32].try_into().unwrap());
            let m3 = swar_special_mask(w3);
            if m3 != 0 {
                return i + 24 + (m3.trailing_zeros() >> 3) as usize;
            }
            i += 32;
        }
    }
    while i + 8 <= len {
        let w = u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
        let mask = swar_special_mask(w);
        if mask != 0 {
            return i + (mask.trailing_zeros() >> 3) as usize;
        }
        i += 8;
    }
    while i < len {
        let b = bytes[i];
        if b < 0x20 || b == b'"' || b == b'\\' {
            return i;
        }
        i += 1;
    }
    len
}

/// Branch-light inline byte-slice equality optimized for short JSON `"key":` headers and
/// `<= 32B` string values without calling `bcmp`/`memcmp`.
#[inline(always)]
fn eq_short_bytes(a: &[u8], b: &[u8]) -> bool {
    let len = b.len();
    if a.len() != len {
        return false;
    }
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    unsafe {
        if len >= 8 {
            if len <= 16 {
                let a0 = (pa as *const u64).read_unaligned();
                let b0 = (pb as *const u64).read_unaligned();
                let a1 = (pa.add(len - 8) as *const u64).read_unaligned();
                let b1 = (pb.add(len - 8) as *const u64).read_unaligned();
                return ((a0 ^ b0) | (a1 ^ b1)) == 0;
            }
            if len <= 32 {
                let a0 = (pa as *const u64).read_unaligned();
                let b0 = (pb as *const u64).read_unaligned();
                let a1 = (pa.add(8) as *const u64).read_unaligned();
                let b1 = (pb.add(8) as *const u64).read_unaligned();
                let a2 = (pa.add(len - 16) as *const u64).read_unaligned();
                let b2 = (pb.add(len - 16) as *const u64).read_unaligned();
                let a3 = (pa.add(len - 8) as *const u64).read_unaligned();
                let b3 = (pb.add(len - 8) as *const u64).read_unaligned();
                return ((a0 ^ b0) | (a1 ^ b1) | (a2 ^ b2) | (a3 ^ b3)) == 0;
            }
            return a == b;
        }
        if len >= 4 {
            let a0 = (pa as *const u32).read_unaligned();
            let b0 = (pb as *const u32).read_unaligned();
            let a1 = (pa.add(len - 4) as *const u32).read_unaligned();
            let b1 = (pb.add(len - 4) as *const u32).read_unaligned();
            return ((a0 ^ b0) | (a1 ^ b1)) == 0;
        }
        if len >= 2 {
            let a0 = (pa as *const u16).read_unaligned();
            let b0 = (pb as *const u16).read_unaligned();
            return a0 == b0 && *pa.add(len - 1) == *pb.add(len - 1);
        }
        len == 0 || *pa == *pb
    }
}

/// Fast O(1) 64-bit hash for short/medium byte slices (zero panic branches via unaligned loads).
#[inline(always)]
fn hash_bytes_u64(b: &[u8]) -> u64 {
    let len = b.len();
    let ptr = b.as_ptr();
    let mut h = (len as u64).wrapping_mul(0x517cc1b727220a95);
    unsafe {
        if len >= 8 {
            let first = (ptr as *const u64).read_unaligned();
            let last = (ptr.add(len - 8) as *const u64).read_unaligned();
            h = (h ^ first).wrapping_mul(0x517cc1b727220a95);
            if len > 16 {
                let mid_start = (len >> 1) - 4;
                let mid = (ptr.add(mid_start) as *const u64).read_unaligned();
                h = (h ^ mid).wrapping_mul(0x517cc1b727220a95);
            }
            h ^= last;
        } else if len >= 4 {
            let first = (ptr as *const u32).read_unaligned() as u64;
            let last = (ptr.add(len - 4) as *const u32).read_unaligned() as u64;
            h ^= first | (last << 32);
        } else if len > 0 {
            let v = (*ptr as u64)
                | ((*ptr.add(len >> 1) as u64) << 8)
                | ((*ptr.add(len - 1) as u64) << 16);
            h ^= v;
        }
    }
    (h ^ (h >> 32)).wrapping_mul(0x9e3779b97f4a7c15)
}

#[inline(always)]
fn hash_bytes_64(b: &[u8]) -> usize {
    (hash_bytes_u64(b) >> 58) as usize
}

/// Compact 16-byte string deduplication slot referencing the input buffer directly (for `> 32B`
/// strings or tiny JSON inputs).
#[derive(Clone, Copy)]
struct StrCacheEntry {
    start: u32,
    len: u32,
    id: u32,
}

impl StrCacheEntry {
    const EMPTY: Self = Self {
        start: 0,
        len: 0,
        id: INVALID_STR,
    };
}

/// Owned cross-call template for speculative `JSON.parse` object creation (zero `Interner::get`,
/// zero `try_transition_add` across repeated `JSON.parse` calls on the same `Heap`).
#[derive(Clone, Copy)]
struct OwnedObjTemplate {
    len: u8,
    kc_lens: [u8; TEMPLATE_MAX_PROPS],
    key_colons: [[u8; PERSIST_TPL_MAX_KC_LEN]; TEMPLATE_MAX_PROPS],
    shapes_after: [ShapeId; TEMPLATE_MAX_PROPS],
}

impl OwnedObjTemplate {
    const EMPTY: Self = Self {
        len: 0,
        kc_lens: [0; TEMPLATE_MAX_PROPS],
        key_colons: [[0; PERSIST_TPL_MAX_KC_LEN]; TEMPLATE_MAX_PROPS],
        shapes_after: [0; TEMPLATE_MAX_PROPS],
    };
}

type PersistTemplatesTable = [[OwnedObjTemplate; PERSIST_TPL_WAYS]; TEMPLATE_MAX_DEPTH];

struct JsonParsePool {
    /// Cross-call 4-way tagged L1 cache of canonical `5..=32B` interned `str_id`s (128 KB).
    /// Every hit validates `(id as usize) < heap.strings.len() && eq_short_bytes(strings[id], sb)`
    /// against the live table (`gc.rs` clears swept slots to `""`), where a string of up to
    /// `STR_INTERN_MAX_LEN` bytes has a single ID, so the table is never cleared: an entry left by
    /// a GC, a restored checkpoint or another heap either misses or names the right string.
    short_l1: Vec<[u64; 4]>,
    escaped_buf: Vec<u8>,
    /// Cross-call 4-way per-depth object templates keyed by `(templates_heap_id, shapes_len)`.
    persist_templates: Option<Box<PersistTemplatesTable>>,
    templates_heap_id: u64,
    templates_shapes_len: usize,
}

impl JsonParsePool {
    const fn new() -> Self {
        Self {
            short_l1: Vec::new(),
            escaped_buf: Vec::new(),
            persist_templates: None,
            templates_heap_id: 0,
            templates_shapes_len: 0,
        }
    }
}

struct JsonStringifyPool {
    heap_id: u64,
    to_json_atom: u32,
    shapes_len: usize,
    keys: Option<Box<StringifyKeyCache>>,
    clean_shapes: [ShapeId; STRINGIFY_CLEAN_SHAPES_SIZE],
    last_out_len: usize,
}

impl JsonStringifyPool {
    const fn new() -> Self {
        Self {
            heap_id: 0,
            to_json_atom: u32::MAX,
            shapes_len: 0,
            keys: None,
            clean_shapes: [u32::MAX; STRINGIFY_CLEAN_SHAPES_SIZE],
            last_out_len: 0,
        }
    }
}

thread_local! {
    static JSON_PARSE_POOL: RefCell<JsonParsePool> = const { RefCell::new(JsonParsePool::new()) };
    static JSON_STRINGIFY_POOL: RefCell<JsonStringifyPool> = const { RefCell::new(JsonStringifyPool::new()) };
    /// Records `(used_bytes, limit_bytes)` if the most recent `json_parse` or `json_stringify`
    /// aborted due to a sandbox memory limit (`max_heap_bytes != 0`).
    static JSON_OOM_EXCEEDED: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
}

/// Consume and return `(used_bytes, limit_bytes)` if the last JSON operation aborted due to
/// `heap.max_heap_bytes`, allowing the VM to escalate it to uncatchable `TerminationReason::OutOfMemory`.
#[inline]
pub fn take_json_oom_exceeded() -> Option<(usize, usize)> {
    JSON_OOM_EXCEEDED.with(|c| c.take())
}

#[inline]
fn stringify_output_limit(heap: &Heap) -> (usize, bool) {
    let mut limit = DEFAULT_MAX_STRINGIFY_BYTES;
    let mut is_heap_oom = false;
    if heap.max_string_bytes != 0 && heap.max_string_bytes < limit {
        limit = heap.max_string_bytes;
    }
    if heap.max_heap_bytes != 0 {
        let remaining = heap.max_heap_bytes.saturating_sub(heap.allocated_bytes);
        if remaining <= limit {
            limit = remaining;
            is_heap_oom = true;
        }
    }
    (limit, is_heap_oom)
}

#[cold]
#[inline(never)]
fn json_oom_err(heap: &mut Heap, pending_bytes: usize) -> String {
    heap.oom_triggered = true;
    let used = heap.allocated_bytes.saturating_add(pending_bytes);
    let limit = heap.max_heap_bytes;
    JSON_OOM_EXCEEDED.with(|c| c.set(Some((used, limit))));
    format!("Sandbox memory limit exceeded ({used} bytes > {limit} bytes limit)")
}

#[cold]
#[inline(never)]
fn stringify_limit_err_msg(heap: &Heap, projected_out: usize, is_heap_oom: bool) -> String {
    if is_heap_oom && heap.max_heap_bytes != 0 {
        let used = heap.allocated_bytes.saturating_add(projected_out);
        let limit = heap.max_heap_bytes;
        JSON_OOM_EXCEEDED.with(|c| c.set(Some((used, limit))));
        format!("Sandbox memory limit exceeded ({used} bytes > {limit} bytes limit)")
    } else {
        "Invalid string length".into()
    }
}

enum StrCache {
    Small([StrCacheEntry; STR_CACHE_SMALL]),
    Medium([StrCacheEntry; STR_CACHE_MEDIUM]),
}

impl StrCache {
    #[inline]
    fn for_input_len(len: usize) -> Self {
        if len < 4096 {
            Self::Small([StrCacheEntry::EMPTY; STR_CACHE_SMALL])
        } else {
            Self::Medium([StrCacheEntry::EMPTY; STR_CACHE_MEDIUM])
        }
    }

    #[inline(always)]
    fn as_mut_slice(&mut self) -> &mut [StrCacheEntry] {
        match self {
            Self::Small(a) => a,
            Self::Medium(a) => a,
        }
    }
}

#[inline(always)]
fn lookup_json_short_l1<S: AsRef<str>>(
    l1: &[[u64; 4]],
    strings: &[S],
    strings_len: usize,
    slot: usize,
    tag: u32,
    sb: &[u8],
) -> Option<u32> {
    let bucket = unsafe { *l1.get_unchecked(slot) };
    let e0 = bucket[0];
    if e0 == 0 {
        return None;
    }
    if (e0 >> 32) as u32 == tag {
        let id = e0 as u32;
        if (id as usize) < strings_len
            && eq_short_bytes(unsafe { strings.get_unchecked(id as usize) }.as_ref().as_bytes(), sb)
        {
            return Some(id);
        }
    }
    let e1 = bucket[1];
    if e1 == 0 {
        return None;
    }
    if (e1 >> 32) as u32 == tag {
        let id = e1 as u32;
        if (id as usize) < strings_len
            && eq_short_bytes(unsafe { strings.get_unchecked(id as usize) }.as_ref().as_bytes(), sb)
        {
            return Some(id);
        }
    }
    let e2 = bucket[2];
    if e2 == 0 {
        return None;
    }
    if (e2 >> 32) as u32 == tag {
        let id = e2 as u32;
        if (id as usize) < strings_len
            && eq_short_bytes(unsafe { strings.get_unchecked(id as usize) }.as_ref().as_bytes(), sb)
        {
            return Some(id);
        }
    }
    let e3 = bucket[3];
    if (e3 >> 32) as u32 == tag {
        let id = e3 as u32;
        if (id as usize) < strings_len
            && eq_short_bytes(unsafe { strings.get_unchecked(id as usize) }.as_ref().as_bytes(), sb)
        {
            return Some(id);
        }
    }
    None
}

#[inline(always)]
fn insert_json_short_l1(l1: &mut [[u64; 4]], slot: usize, tag: u32, id: u32) {
    let entry = ((tag as u64) << 32) | (id as u64);
    let b = unsafe { l1.get_unchecked_mut(slot) };
    b[3] = b[2];
    b[2] = b[1];
    b[1] = b[0];
    b[0] = entry;
}

/// Cached shape + unescaped raw key sequence (and compact `"key":` bytes) for speculative homogeneous object parsing.
#[derive(Clone, Copy)]
struct ObjTemplate<'a> {
    len: usize,
    keys: [&'a [u8]; TEMPLATE_MAX_PROPS],
    key_colons: [&'a [u8]; TEMPLATE_MAX_PROPS],
    shapes_after: [ShapeId; TEMPLATE_MAX_PROPS],
}

impl<'a> ObjTemplate<'a> {
    const EMPTY: Self = Self {
        len: 0,
        keys: [&[]; TEMPLATE_MAX_PROPS],
        key_colons: [&[]; TEMPLATE_MAX_PROPS],
        shapes_after: [0; TEMPLATE_MAX_PROPS],
    };
}

/// Fast direct byte-slice JSON.parse writing straight into Kodra's arena heap and Shape tree.
pub fn json_parse(src: &str, heap: &mut Heap, interner: &mut Interner) -> Result<Value, String> {
    let mem_limited = heap.max_heap_bytes != 0;
    let max_str_bytes = heap.max_string_bytes;
    if mem_limited {
        JSON_OOM_EXCEEDED.with(|c| c.set(None));
        if heap.oom_triggered || heap.allocated_bytes > heap.max_heap_bytes {
            heap.oom_triggered = true;
            let used = heap.allocated_bytes;
            let limit = heap.max_heap_bytes;
            JSON_OOM_EXCEEDED.with(|c| c.set(Some((used, limit))));
            return Err(format!(
                "Sandbox memory limit exceeded ({used} bytes > {limit} bytes limit)"
            ));
        }
    }
    let use_short_l1 = src.len() >= 32;
    let cur_heap_id = heap.heap_id;
    let cur_shapes_len = heap.shapes.shapes.len();
    let (short_l1, escaped_buf, persist_templates) = JSON_PARSE_POOL.with(|cell| {
        let mut pool = cell.borrow_mut();
        let l1 = if use_short_l1 {
            let mut v = std::mem::take(&mut pool.short_l1);
            if v.len() != JSON_STR_L1_MASK + 1 {
                v = vec![[0u64; 4]; JSON_STR_L1_MASK + 1];
            }
            v
        } else {
            Vec::new()
        };
        let eb = std::mem::take(&mut pool.escaped_buf);
        let mut pt = pool.persist_templates.take().unwrap_or_else(|| {
            Box::new([[OwnedObjTemplate::EMPTY; PERSIST_TPL_WAYS]; TEMPLATE_MAX_DEPTH])
        });
        if pool.templates_heap_id != cur_heap_id || cur_shapes_len < pool.templates_shapes_len {
            for depth_row in pt.iter_mut() {
                for tpl in depth_row.iter_mut() {
                    tpl.len = 0;
                }
            }
        }
        (l1, eb, pt)
    });
    let mut p = JsonParser {
        src,
        bytes: src.as_bytes(),
        pos: 0,
        heap,
        interner,
        key_cache: None,
        short_l1,
        str_cache: None,
        templates: None,
        persist_templates,
        arr_len_hints: [0; ARR_HINT_MAX_DEPTH],
        escaped_buf,
        mem_limited,
        max_str_bytes,
    };
    p.skip_ws();
    let res = match p.parse_value(0, 0) {
        Ok(val) => {
            p.skip_ws();
            if p.pos != p.bytes.len() {
                Err(format!("Unexpected token in JSON at position {}", p.pos))
            } else {
                Ok(val)
            }
        }
        Err(e) => Err(e),
    };
    let final_shapes_len = p.heap.shapes.shapes.len();
    // Return pooled buffers (preserves warm `short_l1` and 4-way object templates across `JSON.parse` calls!)
    let JsonParser {
        short_l1,
        mut escaped_buf,
        persist_templates,
        ..
    } = p;
    JSON_PARSE_POOL.with(|cell| {
        let mut pool = cell.borrow_mut();
        if short_l1.len() == JSON_STR_L1_MASK + 1 && pool.short_l1.is_empty() {
            pool.short_l1 = short_l1;
        }
        if escaped_buf.capacity() <= 65536 && escaped_buf.capacity() > pool.escaped_buf.capacity() {
            escaped_buf.clear();
            pool.escaped_buf = escaped_buf;
        }
        pool.persist_templates = Some(persist_templates);
        pool.templates_heap_id = cur_heap_id;
        pool.templates_shapes_len = final_shapes_len;
    });
    res
}

struct JsonParser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    heap: &'a mut Heap,
    interner: &'a mut Interner,
    key_cache: Option<Box<[(&'a str, Atom); KEY_CACHE_SIZE]>>,
    short_l1: Vec<[u64; 4]>,
    str_cache: Option<StrCache>,
    templates: Option<Box<[ObjTemplate<'a>; TEMPLATE_MAX_DEPTH]>>,
    persist_templates: Box<PersistTemplatesTable>,
    arr_len_hints: [usize; ARR_HINT_MAX_DEPTH],
    escaped_buf: Vec<u8>,
    mem_limited: bool,
    max_str_bytes: usize,
}

#[inline(always)]
fn push_obj_val(
    inline_vals: &mut [MaybeUninit<Value>; TEMPLATE_MAX_PROPS],
    overflow_vals: &mut Option<Vec<Value>>,
    count: &mut usize,
    val: Value,
) {
    if let Some(ov) = overflow_vals {
        ov.push(val);
    } else if *count < TEMPLATE_MAX_PROPS {
        inline_vals[*count].write(val);
    } else {
        let mut v = Vec::with_capacity(TEMPLATE_MAX_PROPS * 2);
        // SAFETY: all `TEMPLATE_MAX_PROPS` elements were initialized before overflowing.
        let init = unsafe {
            std::slice::from_raw_parts(inline_vals.as_ptr() as *const Value, TEMPLATE_MAX_PROPS)
        };
        v.extend_from_slice(init);
        v.push(val);
        *overflow_vals = Some(v);
    }
    *count += 1;
}

impl<'a> JsonParser<'a> {
    #[inline(always)]
    fn check_mem(&mut self, pending_bytes: usize) -> Result<(), String> {
        if !self.mem_limited {
            return Ok(());
        }
        self.check_mem_cold(pending_bytes)
    }

    #[cold]
    #[inline(never)]
    fn check_mem_cold(&mut self, pending_bytes: usize) -> Result<(), String> {
        if self.heap.oom_triggered || self.heap.would_exceed_memory_limit(pending_bytes) {
            self.heap.oom_triggered = true;
            let used = self.heap.allocated_bytes.saturating_add(pending_bytes);
            let limit = self.heap.max_heap_bytes;
            JSON_OOM_EXCEEDED.with(|c| c.set(Some((used, limit))));
            return Err(format!(
                "Sandbox memory limit exceeded ({used} bytes > {limit} bytes limit)"
            ));
        }
        Ok(())
    }

    #[inline(always)]
    fn skip_ws(&mut self) {
        if let Some(&b) = self.bytes.get(self.pos) {
            if b > b' ' {
                return;
            }
        }
        self.skip_ws_slow();
    }

    #[cold]
    fn skip_ws_slow(&mut self) {
        let bytes = self.bytes;
        let len = bytes.len();
        while self.pos < len {
            match bytes[self.pos] {
                b' ' | b'\t' | b'\n' | b'\r' => self.pos += 1,
                _ => break,
            }
        }
    }

    #[inline(always)]
    fn intern_key_cached(&mut self, s: &'a str) -> Atom {
        let kc = self
            .key_cache
            .get_or_insert_with(|| Box::new([("", INVALID_ATOM); KEY_CACHE_SIZE]));
        let slot = hash_bytes_64(s.as_bytes());
        let entry = kc[slot];
        if entry.1 != INVALID_ATOM && entry.0 == s {
            return entry.1;
        }
        let atom = self.interner.intern(s);
        kc[slot] = (s, atom);
        atom
    }

    #[inline(always)]
    fn alloc_borrowed_str(&mut self, start: usize, end: usize) -> u32 {
        let len = end - start;
        if len == 0 {
            return 0;
        }
        if len == 1 {
            let b = unsafe { *self.bytes.get_unchecked(start) };
            if b < 128 {
                return self.heap.ascii_char_sids[b as usize];
            }
        }
        let s = &self.src[start..end];
        let s_bytes = &self.bytes[start..end];
        // Cross-call 4-way tagged L1 cache for `1..=24B` canonical strings (IDs, SKUs, names, enums):
        // hits across repeated `JSON.parse` calls with ZERO `FxHashMap` probe, ZERO `bcmp`,
        // and ZERO per-call stack `memset`!
        if len <= crate::heap::STR_INTERN_MAX_LEN && !self.short_l1.is_empty() {
            let h = hash_bytes_u64(s_bytes);
            let slot = (h as usize) & JSON_STR_L1_MASK;
            let tag = (((h >> 32) as u32) & 0xFFFF_FF00) | (len as u32);
            let strings = &self.heap.strings;
            if let Some(id) = lookup_json_short_l1(
                &self.short_l1,
                strings,
                strings.len(),
                slot,
                tag,
                s_bytes,
            ) {
                return id;
            }
            let id = self.heap.alloc_str(s);
            insert_json_short_l1(&mut self.short_l1, slot, tag, id);
            return id;
        }
        if end > u32::MAX as usize {
            return self.heap.alloc_str(s);
        }
        let h = hash_bytes_u64(s_bytes);
        let src_len = self.src.len();
        let cache = self
            .str_cache
            .get_or_insert_with(|| StrCache::for_input_len(src_len))
            .as_mut_slice();
        let slot = ((h >> 48) as usize) & (cache.len() - 1);
        let entry = unsafe { *cache.get_unchecked(slot) };
        if entry.id != INVALID_STR && entry.len == len as u32 {
            let es = entry.start as usize;
            if &self.bytes[es..es + len] == s_bytes {
                return entry.id;
            }
        }
        let id = self.heap.alloc_str(s);
        unsafe {
            *cache.get_unchecked_mut(slot) = StrCacheEntry {
                start: start as u32,
                len: len as u32,
                id,
            };
        }
        id
    }

    #[inline(always)]
    fn parse_value(&mut self, depth: usize, obj_depth: usize) -> Result<Value, String> {
        let b = match self.bytes.get(self.pos) {
            Some(&b) if b > b' ' => b,
            _ => {
                self.skip_ws_slow();
                let Some(&b) = self.bytes.get(self.pos) else {
                    return Err("Unexpected end of JSON input".into());
                };
                b
            }
        };
        match b {
            b'"' => self.parse_string_val(),
            b'0'..=b'9' | b'-' => self.parse_number(),
            b'{' => self.parse_object(depth, obj_depth),
            b'[' => self.parse_array(depth, obj_depth),
            b't' => {
                if self.bytes.get(self.pos..self.pos + 4) == Some(b"true") {
                    self.pos += 4;
                    Ok(Value::TRUE)
                } else {
                    Err(format!("Invalid token at {}", self.pos))
                }
            }
            b'f' => {
                if self.bytes.get(self.pos..self.pos + 5) == Some(b"false") {
                    self.pos += 5;
                    Ok(Value::FALSE)
                } else {
                    Err(format!("Invalid token at {}", self.pos))
                }
            }
            b'n' => {
                if self.bytes.get(self.pos..self.pos + 4) == Some(b"null") {
                    self.pos += 4;
                    Ok(Value::NULL)
                } else {
                    Err(format!("Invalid token at {}", self.pos))
                }
            }
            _ => Err(format!("Unexpected character '{}' at {}", b as char, self.pos)),
        }
    }

    #[inline(never)]
    fn parse_array(&mut self, depth: usize, obj_depth: usize) -> Result<Value, String> {
        if depth > MAX_PARSE_DEPTH {
            return Err("JSON nesting too deep".into());
        }
        self.check_mem(64)?;
        self.pos += 1; // '['
        if self.bytes.get(self.pos).is_some_and(|&b| b <= b' ') {
            self.skip_ws_slow();
        }
        if self.bytes.get(self.pos) == Some(&b']') {
            self.pos += 1;
            let oid = self.heap.alloc_empty_array();
            if self.mem_limited && self.heap.oom_triggered {
                self.check_mem_cold(0)?;
            }
            return Ok(Value::from_obj_id(oid));
        }
        let hint = if depth < ARR_HINT_MAX_DEPTH {
            self.arr_len_hints[depth]
        } else {
            0
        };
        // Stack-buffered fast path for small arrays (`len <= 16`, e.g. tags/tuples/small lists):
        // ZERO intermediate `Vec` malloc/free via `Heap::alloc_array_from_slice`!
        if hint <= ARR_INLINE_CAP {
            let mut stack: [MaybeUninit<Value>; ARR_INLINE_CAP] =
                [MaybeUninit::uninit(); ARR_INLINE_CAP];
            let mut count = 0usize;
            loop {
                let v = self.parse_value(depth + 1, obj_depth)?;
                if count < ARR_INLINE_CAP {
                    stack[count].write(v);
                    count += 1;
                } else {
                    self.check_mem(ARR_INLINE_CAP * 2 * std::mem::size_of::<Value>())?;
                    let mut elems = Vec::with_capacity(ARR_INLINE_CAP * 2);
                    // SAFETY: all `ARR_INLINE_CAP` elements were initialized sequentially above.
                    let init = unsafe {
                        std::slice::from_raw_parts(stack.as_ptr() as *const Value, ARR_INLINE_CAP)
                    };
                    elems.extend_from_slice(init);
                    elems.push(v);
                    loop {
                        let delim = match self.bytes.get(self.pos) {
                            Some(&b) if b > b' ' => Some(b),
                            _ => {
                                self.skip_ws_slow();
                                self.bytes.get(self.pos).copied()
                            }
                        };
                        match delim {
                            Some(b',') => {
                                self.pos += 1;
                                let nv = self.parse_value(depth + 1, obj_depth)?;
                                elems.push(nv);
                                if self.mem_limited && (elems.len() & 255) == 0 {
                                    self.check_mem_cold(
                                        elems.capacity().saturating_mul(std::mem::size_of::<Value>()),
                                    )?;
                                }
                            }
                            Some(b']') => {
                                self.pos += 1;
                                break;
                            }
                            _ => {
                                return Err(format!(
                                    "Expected ',' or ']' in JSON array at {}",
                                    self.pos
                                ))
                            }
                        }
                    }
                    if depth < ARR_HINT_MAX_DEPTH {
                        self.arr_len_hints[depth] = elems.len();
                    }
                    let oid = self.heap.alloc_array(elems);
                    if self.mem_limited && self.heap.oom_triggered {
                        self.check_mem_cold(0)?;
                    }
                    return Ok(Value::from_obj_id(oid));
                }
                let delim = match self.bytes.get(self.pos) {
                    Some(&b) if b > b' ' => Some(b),
                    _ => {
                        self.skip_ws_slow();
                        self.bytes.get(self.pos).copied()
                    }
                };
                match delim {
                    Some(b',') => {
                        self.pos += 1;
                    }
                    Some(b']') => {
                        self.pos += 1;
                        break;
                    }
                    _ => return Err(format!("Expected ',' or ']' in JSON array at {}", self.pos)),
                }
            }
            if depth < ARR_HINT_MAX_DEPTH {
                self.arr_len_hints[depth] = count;
            }
            // SAFETY: slots `0..count` were initialized sequentially in this loop.
            let slice = unsafe { std::slice::from_raw_parts(stack.as_ptr() as *const Value, count) };
            let oid = self.heap.alloc_array_from_slice(slice);
            if self.mem_limited && self.heap.oom_triggered {
                self.check_mem_cold(0)?;
            }
            return Ok(Value::from_obj_id(oid));
        }
        let init_cap = hint.min(4096);
        self.check_mem(init_cap.saturating_mul(std::mem::size_of::<Value>()))?;
        let mut elems = Vec::with_capacity(init_cap);
        loop {
            let v = self.parse_value(depth + 1, obj_depth)?;
            elems.push(v);
            if self.mem_limited && (elems.len() & 255) == 0 {
                self.check_mem_cold(
                    elems.capacity().saturating_mul(std::mem::size_of::<Value>()),
                )?;
            }
            let delim = match self.bytes.get(self.pos) {
                Some(&b) if b > b' ' => Some(b),
                _ => {
                    self.skip_ws_slow();
                    self.bytes.get(self.pos).copied()
                }
            };
            match delim {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(format!("Expected ',' or ']' in JSON array at {}", self.pos)),
            }
        }
        if depth < ARR_HINT_MAX_DEPTH {
            self.arr_len_hints[depth] = elems.len();
        }
        let oid = self.heap.alloc_array(elems);
        if self.mem_limited && self.heap.oom_triggered {
            self.check_mem_cold(0)?;
        }
        Ok(Value::from_obj_id(oid))
    }

    #[inline(never)]
    fn parse_object(&mut self, depth: usize, obj_depth: usize) -> Result<Value, String> {
        if depth > MAX_PARSE_DEPTH {
            return Err("JSON nesting too deep".into());
        }
        self.check_mem(64)?;
        self.pos += 1; // '{'
        if self.bytes.get(self.pos).is_some_and(|&b| b <= b' ') {
            self.skip_ws_slow();
        }
        if self.bytes.get(self.pos) == Some(&b'}') {
            self.pos += 1;
            let oid = self.heap.alloc_plain_obj();
            if self.mem_limited && self.heap.oom_triggered {
                self.check_mem_cold(0)?;
            }
            return Ok(Value::from_obj_id(oid));
        }

        let mut inline_vals: [MaybeUninit<Value>; TEMPLATE_MAX_PROPS] =
            [MaybeUninit::uninit(); TEMPLATE_MAX_PROPS];
        let mut overflow_vals: Option<Vec<Value>> = None;
        let mut count = 0usize;
        let mut cur_shape = self.heap.plain_root_shape;

        // Speculative template fast path:
        // 1) Cross-call 4-way persistent `persist_templates[obj_depth]` (hits on EVERY `JSON.parse`
        //    call from call #2 onward with ZERO `Interner::get` and ZERO `try_transition_add`!).
        // 2) Per-call `templates[obj_depth]` fallback for pretty-printed JSON or keys > 32B.
        if obj_depth < TEMPLATE_MAX_DEPTH {
            let shapes_len = self.heap.shapes.shapes.len() as u32;
            let p0 = self.pos;
            let mut hit_way: Option<usize> = None;
            {
                let ways = &self.persist_templates[obj_depth];
                for (w, tpl) in ways.iter().enumerate() {
                    let tlen = tpl.len as usize;
                    if tlen == 0 || tpl.shapes_after[tlen - 1] >= shapes_len {
                        continue;
                    }
                    let kc0_len = tpl.kc_lens[0] as usize;
                    if p0 + kc0_len <= self.bytes.len()
                        && eq_short_bytes(&self.bytes[p0..p0 + kc0_len], &tpl.key_colons[0][..kc0_len])
                    {
                        hit_way = Some(w);
                        break;
                    }
                }
            }
            if let Some(mut w) = hit_way {
                if w > 0 {
                    let row = &mut self.persist_templates[obj_depth];
                    let picked = row[w];
                    for k in (1..=w).rev() {
                        row[k] = row[k - 1];
                    }
                    row[0] = picked;
                    w = 0;
                }
                let tlen = self.persist_templates[obj_depth][w].len as usize;
                let mut matched_all_prefix = true;
                for idx in 0..tlen {
                    let p = self.pos;
                    let kc_len = self.persist_templates[obj_depth][w].kc_lens[idx] as usize;
                    let ok = if idx == 0 {
                        true
                    } else if p + kc_len <= self.bytes.len()
                        && eq_short_bytes(
                            &self.bytes[p..p + kc_len],
                            &self.persist_templates[obj_depth][w].key_colons[idx][..kc_len],
                        )
                    {
                        true
                    } else {
                        false
                    };
                    if !ok {
                        matched_all_prefix = false;
                        break;
                    }
                    self.pos = p + kc_len;
                    let val = self.parse_value(depth + 1, obj_depth + 1)?;
                    inline_vals[idx].write(val);
                    count = idx + 1;

                    let delim = match self.bytes.get(self.pos) {
                        Some(&b) if b > b' ' => Some(b),
                        _ => {
                            self.skip_ws_slow();
                            self.bytes.get(self.pos).copied()
                        }
                    };
                    match delim {
                        Some(b',') => {
                            self.pos += 1;
                            if self.bytes.get(self.pos).is_some_and(|&b| b <= b' ') {
                                self.skip_ws_slow();
                            }
                        }
                        Some(b'}') => {
                            self.pos += 1;
                            let final_shape =
                                self.persist_templates[obj_depth][w].shapes_after[idx];
                            if (final_shape as usize) < self.heap.shapes.shapes.len()
                                && self.heap.shapes.get(final_shape).proto == self.heap.object_proto
                            {
                                // SAFETY: slots `0..count` were all written sequentially in this loop.
                                let vals = unsafe {
                                    std::slice::from_raw_parts(
                                        inline_vals.as_ptr() as *const Value,
                                        count,
                                    )
                                };
                                let obj = self.heap.alloc_literal_obj(final_shape, vals);
                                if self.mem_limited && self.heap.oom_triggered {
                                    self.check_mem_cold(0)?;
                                }
                                return Ok(Value::from_obj_id(obj));
                            }
                            matched_all_prefix = false;
                            break;
                        }
                        _ => {
                            return Err(format!(
                                "Expected ',' or '}}' in JSON object at {}",
                                self.pos
                            ));
                        }
                    }
                }
                if count > 0 {
                    cur_shape = self.persist_templates[obj_depth][w].shapes_after[count - 1];
                    // If we consumed a prefix of the persistent template, copy matched keys to per-call
                    // fallback storage? No: just skip per-call template loop and finish via general loop!
                    let _ = matched_all_prefix;
                }
            } else if let Some(ref tpls) = self.templates {
                let tpl_len = tpls[obj_depth].len;
                if tpl_len > 0 {
                    for idx in 0..tpl_len {
                        let exp_kc = self.templates.as_ref().unwrap()[obj_depth].key_colons[idx];
                        let p = self.pos;
                        if !exp_kc.is_empty()
                            && p + exp_kc.len() <= self.bytes.len()
                            && eq_short_bytes(&self.bytes[p..p + exp_kc.len()], exp_kc)
                        {
                            self.pos = p + exp_kc.len();
                        } else {
                            let exp_key = self.templates.as_ref().unwrap()[obj_depth].keys[idx];
                            if !self.match_template_key_slow(exp_key)? {
                                break;
                            }
                        }
                        let val = self.parse_value(depth + 1, obj_depth + 1)?;
                        inline_vals[idx].write(val);
                        count = idx + 1;

                        let delim = match self.bytes.get(self.pos) {
                            Some(&b) if b > b' ' => Some(b),
                            _ => {
                                self.skip_ws_slow();
                                self.bytes.get(self.pos).copied()
                            }
                        };
                        match delim {
                            Some(b',') => {
                                self.pos += 1;
                            }
                            Some(b'}') => {
                                self.pos += 1;
                                let final_shape =
                                    self.templates.as_ref().unwrap()[obj_depth].shapes_after[idx];
                                // SAFETY: slots `0..count` were all written sequentially in this loop.
                                let vals = unsafe {
                                    std::slice::from_raw_parts(
                                        inline_vals.as_ptr() as *const Value,
                                        count,
                                    )
                                };
                                let obj = self.heap.alloc_literal_obj(final_shape, vals);
                                if self.mem_limited && self.heap.oom_triggered {
                                    self.check_mem_cold(0)?;
                                }
                                return Ok(Value::from_obj_id(obj));
                            }
                            _ => {
                                return Err(format!(
                                    "Expected ',' or '}}' in JSON object at {}",
                                    self.pos
                                ));
                            }
                        }
                    }
                    if count > 0 {
                        cur_shape =
                            self.templates.as_ref().unwrap()[obj_depth].shapes_after[count - 1];
                    }
                }
            }
        }

        // General shape-guided object parse (used on first object, schema changes,
        // escaped/duplicate keys, or > TEMPLATE_MAX_PROPS properties).
        let mut can_template = obj_depth < TEMPLATE_MAX_DEPTH && count == 0;
        let mut new_tpl_keys: [&'a [u8]; TEMPLATE_MAX_PROPS] = [&[]; TEMPLATE_MAX_PROPS];
        let mut new_tpl_key_colons: [&'a [u8]; TEMPLATE_MAX_PROPS] = [&[]; TEMPLATE_MAX_PROPS];
        let mut new_tpl_shapes: [ShapeId; TEMPLATE_MAX_PROPS] = [0; TEMPLATE_MAX_PROPS];

        loop {
            self.skip_ws();
            if self.bytes.get(self.pos) != Some(&b'"') {
                return Err(format!("Expected string key in JSON object at {}", self.pos));
            }
            let key_quote_start = self.pos;
            let (atom, raw_key) = self.parse_key_atom()?;
            let raw_key_colon = if self.bytes.get(self.pos) == Some(&b':') {
                self.pos += 1;
                if raw_key.is_some() {
                    &self.bytes[key_quote_start..self.pos]
                } else {
                    &[]
                }
            } else {
                self.skip_ws();
                if self.bytes.get(self.pos) != Some(&b':') {
                    return Err(format!("Expected ':' in JSON object at {}", self.pos));
                }
                self.pos += 1;
                &[]
            };
            let val = self.parse_value(depth + 1, obj_depth + 1)?;

            let (next_shape, slot) = self.heap.shapes.transition_add(cur_shape, atom);
            if slot == u16::MAX {
                return Err("JSON object exceeded maximum property count (65534)".into());
            }
            if next_shape == cur_shape {
                // Duplicate key: overwrite existing slot, keep shape and property order.
                can_template = false;
                let s = slot as usize;
                if let Some(ref mut ov) = overflow_vals {
                    ov[s] = val;
                } else {
                    inline_vals[s].write(val);
                }
            } else {
                cur_shape = next_shape;
                if can_template {
                    if let (Some(kb), true) = (raw_key, count < TEMPLATE_MAX_PROPS) {
                        new_tpl_keys[count] = kb;
                        new_tpl_key_colons[count] = raw_key_colon;
                        new_tpl_shapes[count] = cur_shape;
                    } else {
                        can_template = false;
                    }
                }
                push_obj_val(&mut inline_vals, &mut overflow_vals, &mut count, val);
                if self.mem_limited && (count & 63) == 0 {
                    self.check_mem_cold(count.saturating_mul(std::mem::size_of::<Value>()))?;
                }
            }

            let delim = match self.bytes.get(self.pos) {
                Some(&b) if b > b' ' => Some(b),
                _ => {
                    self.skip_ws_slow();
                    self.bytes.get(self.pos).copied()
                }
            };
            match delim {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(format!("Expected ',' or '}}' in JSON object at {}", self.pos)),
            }
        }

        let obj = if let Some(ref ov) = overflow_vals {
            self.heap.alloc_literal_obj(cur_shape, ov)
        } else {
            // SAFETY: slots `0..count` were initialized before reaching here.
            let vals = unsafe {
                std::slice::from_raw_parts(inline_vals.as_ptr() as *const Value, count)
            };
            self.heap.alloc_literal_obj(cur_shape, vals)
        };
        if self.mem_limited && self.heap.oom_triggered {
            self.check_mem_cold(0)?;
        }

        if can_template && count > 0 {
            // Promote compact unescaped templates (every `"key":` <= 32B) into the
            // cross-call 4-way `persist_templates[obj_depth]` cache; fall back to per-call
            // `self.templates` only for pretty-printed JSON or keys > 32B!
            let all_compact = (0..count).all(|i| {
                let l = new_tpl_key_colons[i].len();
                l > 0 && l <= PERSIST_TPL_MAX_KC_LEN
            });
            if all_compact {
                let mut owned = OwnedObjTemplate::EMPTY;
                owned.len = count as u8;
                for i in 0..count {
                    let kc = new_tpl_key_colons[i];
                    owned.kc_lens[i] = kc.len() as u8;
                    owned.key_colons[i][..kc.len()].copy_from_slice(kc);
                    owned.shapes_after[i] = new_tpl_shapes[i];
                }
                let final_sh = new_tpl_shapes[count - 1];
                let row = &mut self.persist_templates[obj_depth];
                // Replace existing identical final shape or insert at slot 0 (LRU evict slot 3)
                let existing = row
                    .iter()
                    .position(|t| t.len == owned.len && t.shapes_after[count - 1] == final_sh);
                let shift_from = existing.unwrap_or(PERSIST_TPL_WAYS - 1);
                for k in (1..=shift_from).rev() {
                    row[k] = row[k - 1];
                }
                row[0] = owned;
            } else {
                let tpls = self
                    .templates
                    .get_or_insert_with(|| Box::new([ObjTemplate::EMPTY; TEMPLATE_MAX_DEPTH]));
                tpls[obj_depth] = ObjTemplate {
                    len: count,
                    keys: new_tpl_keys,
                    key_colons: new_tpl_key_colons,
                    shapes_after: new_tpl_shapes,
                };
            }
        }

        Ok(Value::from_obj_id(obj))
    }

    #[cold]
    fn match_template_key_slow(&mut self, exp: &[u8]) -> Result<bool, String> {
        self.skip_ws();
        let p2 = self.pos;
        if self.bytes.len() - p2 < exp.len() + 2 {
            return Ok(false);
        }
        let end_quote = p2 + 1 + exp.len();
        if self.bytes[p2] != b'"'
            || self.bytes[end_quote] != b'"'
            || &self.bytes[p2 + 1..end_quote] != exp
        {
            return Ok(false);
        }
        self.pos = end_quote + 1;
        if self.bytes.get(self.pos) == Some(&b':') {
            self.pos += 1;
        } else {
            self.skip_ws();
            if self.bytes.get(self.pos) != Some(&b':') {
                return Err(format!("Expected ':' in JSON object at {}", self.pos));
            }
            self.pos += 1;
        }
        Ok(true)
    }

    #[inline(always)]
    fn parse_string_val(&mut self) -> Result<Value, String> {
        self.pos += 1; // opening '"'
        let start = self.pos;
        let rest = &self.bytes[start..];
        let offset = find_first_special(rest);
        if offset == rest.len() {
            return Err("Unterminated JSON string".into());
        }
        let i = start + offset;
        let b = self.bytes[i];
        if b == b'"' {
            self.pos = i + 1;
            let slen = i - start;
            if self.max_str_bytes != 0 && slen > self.max_str_bytes {
                return Err("Invalid string length".into());
            }
            if self.mem_limited && slen > 24 {
                self.check_mem_cold(slen.saturating_add(24))?;
            }
            let id = self.alloc_borrowed_str(start, i);
            if self.mem_limited && self.heap.oom_triggered {
                self.check_mem_cold(0)?;
            }
            return Ok(Value::from_str_id(id));
        }
        if b == b'\\' {
            self.pos = i;
            return self.parse_string_escaped_val(start);
        }
        Err(format!("Unescaped control character in JSON string at {i}"))
    }

    /// Fast escaped string decoder:
    /// - `prefix_len < 24`: stack `[u8; 64]` buffer -> `alloc_str` (zero malloc for `<= 24B` inline `JsStr`!)
    /// - `prefix_len >= 24`: writes directly into exact-ish `Vec<u8>` -> `alloc_string` (steals Vec, ZERO double copy!)
    fn parse_string_escaped_val(&mut self, start: usize) -> Result<Value, String> {
        let bytes = self.bytes;
        let len = bytes.len();
        let mut pos = self.pos;
        let prefix_len = pos - start;
        if prefix_len < 24 {
            let mut stack = MaybeUninit::<[u8; 64]>::uninit();
            let dst = stack.as_mut_ptr() as *mut u8;
            let mut wp = prefix_len;
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr().add(start), dst, prefix_len);
            }
            loop {
                if pos >= len {
                    self.pos = pos;
                    return Err("Unterminated JSON string".into());
                }
                let b = bytes[pos];
                if b == b'"' {
                    self.pos = pos + 1;
                    // SAFETY: `dst[..wp]` holds valid UTF-8 copied from `self.src` + ASCII escapes.
                    let s = unsafe {
                        std::str::from_utf8_unchecked(std::slice::from_raw_parts(dst, wp))
                    };
                    return Ok(Value::from_str_id(self.heap.alloc_str(s)));
                }
                if b == b'\\' {
                    if pos + 1 >= len {
                        self.pos = len;
                        return Err("Unterminated escape in JSON string".into());
                    }
                    let e = bytes[pos + 1];
                    let unesc = match e {
                        b'"' => b'"',
                        b'\\' => b'\\',
                        b'/' => b'/',
                        b'n' => b'\n',
                        b'r' => b'\r',
                        b't' => b'\t',
                        b'b' => 0x08,
                        b'f' => 0x0C,
                        _ => break, // `\u` or invalid escape -> fall back to general decoder
                    };
                    if wp >= 64 {
                        break;
                    }
                    unsafe {
                        *dst.add(wp) = unesc;
                    }
                    wp += 1;
                    pos += 2;
                    if pos < len {
                        let nb = bytes[pos];
                        if nb == b'"' {
                            self.pos = pos + 1;
                            let s = unsafe {
                                std::str::from_utf8_unchecked(std::slice::from_raw_parts(dst, wp))
                            };
                            return Ok(Value::from_str_id(self.heap.alloc_str(s)));
                        }
                        if nb >= 0x20 && nb != b'\\' {
                            let span = find_first_special(&bytes[pos..]);
                            if wp + span > 64 {
                                break;
                            }
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    bytes.as_ptr().add(pos),
                                    dst.add(wp),
                                    span,
                                );
                            }
                            wp += span;
                            pos += span;
                        }
                    }
                } else if b < 0x20 {
                    self.pos = pos;
                    return Err(format!("Unescaped control character in JSON string at {pos}"));
                } else {
                    let span = find_first_special(&bytes[pos..]);
                    if wp + span > 64 {
                        break;
                    }
                    unsafe {
                        std::ptr::copy_nonoverlapping(bytes.as_ptr().add(pos), dst.add(wp), span);
                    }
                    wp += span;
                    pos += span;
                }
            }
        } else {
            // `prefix_len >= 24`: final string is guaranteed > 24B (heap `JsStr`), so build directly
            // into an owned `Vec<u8>` and steal it into `heap.alloc_string` with ZERO double copy!
            if self.max_str_bytes != 0 && prefix_len > self.max_str_bytes {
                return Err("Invalid string length".into());
            }
            self.check_mem(prefix_len.saturating_add(64))?;
            let mut out = Vec::<u8>::with_capacity(prefix_len + 32);
            out.extend_from_slice(&bytes[start..pos]);
            loop {
                if pos >= len {
                    self.pos = pos;
                    return Err("Unterminated JSON string".into());
                }
                let b = bytes[pos];
                if b == b'"' {
                    self.pos = pos + 1;
                    if self.max_str_bytes != 0 && out.len() > self.max_str_bytes {
                        return Err("Invalid string length".into());
                    }
                    self.check_mem(out.capacity().saturating_add(24))?;
                    let s = unsafe { String::from_utf8_unchecked(out) };
                    let id = self.heap.alloc_string(s);
                    if self.mem_limited && self.heap.oom_triggered {
                        self.check_mem_cold(0)?;
                    }
                    return Ok(Value::from_str_id(id));
                }
                if b == b'\\' {
                    if pos + 1 >= len {
                        self.pos = len;
                        return Err("Unterminated escape in JSON string".into());
                    }
                    let e = bytes[pos + 1];
                    let unesc = match e {
                        b'"' => b'"',
                        b'\\' => b'\\',
                        b'/' => b'/',
                        b'n' => b'\n',
                        b'r' => b'\r',
                        b't' => b'\t',
                        b'b' => 0x08,
                        b'f' => 0x0C,
                        _ => break,
                    };
                    out.push(unesc);
                    pos += 2;
                    if pos < len {
                        let nb = bytes[pos];
                        if nb == b'"' {
                            self.pos = pos + 1;
                            if self.max_str_bytes != 0 && out.len() > self.max_str_bytes {
                                return Err("Invalid string length".into());
                            }
                            self.check_mem(out.capacity().saturating_add(24))?;
                            let s = unsafe { String::from_utf8_unchecked(out) };
                            let id = self.heap.alloc_string(s);
                            if self.mem_limited && self.heap.oom_triggered {
                                self.check_mem_cold(0)?;
                            }
                            return Ok(Value::from_str_id(id));
                        }
                        if nb >= 0x20 && nb != b'\\' {
                            let span = find_first_special(&bytes[pos..]);
                            let next_len = out.len().saturating_add(span);
                            if self.max_str_bytes != 0 && next_len > self.max_str_bytes {
                                return Err("Invalid string length".into());
                            }
                            if self.mem_limited && span > 4096 {
                                self.check_mem_cold(next_len.saturating_add(24))?;
                            }
                            out.extend_from_slice(&bytes[pos..pos + span]);
                            pos += span;
                        }
                    }
                } else if b < 0x20 {
                    self.pos = pos;
                    return Err(format!("Unescaped control character in JSON string at {pos}"));
                } else {
                    let span = find_first_special(&bytes[pos..]);
                    let next_len = out.len().saturating_add(span);
                    if self.max_str_bytes != 0 && next_len > self.max_str_bytes {
                        return Err("Invalid string length".into());
                    }
                    if self.mem_limited && span > 4096 {
                        self.check_mem_cold(next_len.saturating_add(24))?;
                    }
                    out.extend_from_slice(&bytes[pos..pos + span]);
                    pos += span;
                }
                if self.mem_limited && out.len() > 4096 {
                    self.check_mem_cold(out.capacity().saturating_add(24))?;
                }
            }
        }
        self.decode_escaped_into_buf(start)?;
        if self.max_str_bytes != 0 && self.escaped_buf.len() > self.max_str_bytes {
            return Err("Invalid string length".into());
        }
        if self.mem_limited && self.escaped_buf.len() > 24 {
            let need = self.escaped_buf.len().saturating_add(24);
            self.check_mem_cold(need)?;
        }
        let s = unsafe { std::str::from_utf8_unchecked(&self.escaped_buf) };
        let id = self.heap.alloc_str(s);
        if self.mem_limited && self.heap.oom_triggered {
            self.check_mem_cold(0)?;
        }
        Ok(Value::from_str_id(id))
    }

    #[inline]
    fn parse_key_atom(&mut self) -> Result<(Atom, Option<&'a [u8]>), String> {
        self.pos += 1; // opening '"'
        let start = self.pos;
        let rest = &self.bytes[start..];
        let offset = find_first_special(rest);
        if offset == rest.len() {
            return Err("Unterminated JSON string".into());
        }
        let i = start + offset;
        let b = self.bytes[i];
        if b == b'"' {
            let slice = &self.src[start..i];
            self.pos = i + 1;
            return Ok((self.intern_key_cached(slice), Some(slice.as_bytes())));
        }
        if b == b'\\' {
            self.pos = i;
            self.decode_escaped_into_buf(start)?;
            let s = unsafe { std::str::from_utf8_unchecked(&self.escaped_buf) };
            return Ok((self.interner.intern(s), None));
        }
        Err(format!("Unescaped control character in JSON string at {i}"))
    }

    /// Decode an escaped JSON string into reusable `self.escaped_buf` (zero intermediate String allocs!).
    /// Uses local `pos` and `buf` bindings so LLVM keeps cursor and buffer pointers in CPU registers.
    fn decode_escaped_into_buf(&mut self, start: usize) -> Result<(), String> {
        let bytes = self.bytes;
        let len = bytes.len();
        let mut pos = self.pos;
        let prefix_len = pos - start;
        if self.max_str_bytes != 0 && prefix_len > self.max_str_bytes {
            return Err("Invalid string length".into());
        }
        self.check_mem(prefix_len.saturating_add(64))?;
        let hard_buf_limit = if self.mem_limited {
            let rem = self
                .heap
                .max_heap_bytes
                .saturating_sub(self.heap.allocated_bytes);
            if self.max_str_bytes != 0 {
                rem.min(self.max_str_bytes)
            } else {
                rem
            }
        } else if self.max_str_bytes != 0 {
            self.max_str_bytes
        } else {
            usize::MAX
        };
        let max_str_bytes = self.max_str_bytes;
        let heap = &mut *self.heap;
        let buf = &mut self.escaped_buf;
        buf.clear();
        if buf.capacity() < prefix_len + 64 {
            buf.reserve(prefix_len + 64);
        }
        buf.extend_from_slice(&bytes[start..pos]);
        while pos < len {
            let b = bytes[pos];
            if b == b'"' {
                self.pos = pos + 1;
                return Ok(());
            }
            if b == b'\\' {
                pos += 1;
                if pos >= len {
                    self.pos = pos;
                    return Err("Unterminated escape in JSON string".into());
                }
                let e = bytes[pos];
                pos += 1;
                let unesc = match e {
                    b'"' => b'"',
                    b'\\' => b'\\',
                    b'/' => b'/',
                    b'n' => b'\n',
                    b'r' => b'\r',
                    b't' => b'\t',
                    b'b' => 0x08,
                    b'f' => 0x0C,
                    b'u' => {
                        pos = decode_unicode_escape_slow(bytes, pos, buf)?;
                        if buf.len() > hard_buf_limit {
                            let need = buf.len();
                            self.pos = pos;
                            if max_str_bytes != 0 && need > max_str_bytes {
                                return Err("Invalid string length".into());
                            }
                            return Err(json_oom_err(heap, need));
                        }
                        continue;
                    }
                    _ => {
                        self.pos = pos;
                        return Err(format!("Invalid escape '\\{}' in JSON", e as char));
                    }
                };
                buf.push(unesc);
                // Fast scan immediately after an escape (most escapes are followed by plain text or closing `"`)
                if pos < len {
                    let nb = bytes[pos];
                    if nb == b'"' {
                        self.pos = pos + 1;
                        return Ok(());
                    }
                    if nb >= 0x20 && nb != b'\\' {
                        let span_len = find_first_special(&bytes[pos..]);
                        if buf.len().saturating_add(span_len) > hard_buf_limit {
                            let need = buf.len().saturating_add(span_len);
                            self.pos = pos;
                            if max_str_bytes != 0 && need > max_str_bytes {
                                return Err("Invalid string length".into());
                            }
                            return Err(json_oom_err(heap, need));
                        }
                        buf.extend_from_slice(&bytes[pos..pos + span_len]);
                        pos += span_len;
                    }
                }
            } else if b < 0x20 {
                self.pos = pos;
                return Err(format!("Unescaped control character in JSON string at {pos}"));
            } else {
                let span_len = find_first_special(&bytes[pos..]);
                if buf.len().saturating_add(span_len) > hard_buf_limit {
                    let need = buf.len().saturating_add(span_len);
                    self.pos = pos;
                    if max_str_bytes != 0 && need > max_str_bytes {
                        return Err("Invalid string length".into());
                    }
                    return Err(json_oom_err(heap, need));
                }
                buf.extend_from_slice(&bytes[pos..pos + span_len]);
                pos += span_len;
            }
            if buf.len() > hard_buf_limit {
                let need = buf.len();
                self.pos = pos;
                if max_str_bytes != 0 && need > max_str_bytes {
                    return Err("Invalid string length".into());
                }
                return Err(json_oom_err(heap, need));
            }
        }
        self.pos = pos;
        Err("Unterminated JSON string".into())
    }

    #[inline(always)]
    fn parse_number(&mut self) -> Result<Value, String> {
        let bytes = self.bytes;
        let len = bytes.len();
        let start = self.pos;
        // Fast path for non-negative 1..=9 digit integers (99% of JSON numbers: ids, counts, prices, scores).
        let b0 = bytes[start];
        if (b'1'..=b'9').contains(&b0) {
            let mut v = (b0 - b'0') as u32;
            let mut p = start + 1;
            let limit = len.min(start + 9);
            while p < limit {
                let d = bytes[p].wrapping_sub(b'0');
                if d <= 9 {
                    v = v * 10 + d as u32;
                    p += 1;
                } else {
                    let nb = bytes[p];
                    if nb != b'.' && nb != b'e' && nb != b'E' {
                        self.pos = p;
                        return Ok(Value::from_int(v as i32));
                    }
                    return self.parse_number_slow(start);
                }
            }
            if p == len {
                self.pos = p;
                return Ok(Value::from_int(v as i32));
            }
            let nb = bytes[p];
            if !nb.is_ascii_digit() && nb != b'.' && nb != b'e' && nb != b'E' {
                self.pos = p;
                return Ok(Value::from_int(v as i32));
            }
        } else if b0 == b'0' {
            let p = start + 1;
            if p == len {
                self.pos = p;
                return Ok(Value::from_int(0));
            }
            let nb = bytes[p];
            if !nb.is_ascii_digit() && nb != b'.' && nb != b'e' && nb != b'E' {
                self.pos = p;
                return Ok(Value::from_int(0));
            }
        } else if b0 == b'-' && start + 1 < len {
            let b1 = bytes[start + 1];
            if (b'1'..=b'9').contains(&b1) {
                let mut v = (b1 - b'0') as u32;
                let mut p = start + 2;
                let limit = len.min(start + 10);
                while p < limit {
                    let d = bytes[p].wrapping_sub(b'0');
                    if d <= 9 {
                        v = v * 10 + d as u32;
                        p += 1;
                    } else {
                        let nb = bytes[p];
                        if nb != b'.' && nb != b'e' && nb != b'E' {
                            self.pos = p;
                            return Ok(Value::from_int(-(v as i32)));
                        }
                        return self.parse_number_slow(start);
                    }
                }
                if p == len {
                    self.pos = p;
                    return Ok(Value::from_int(-(v as i32)));
                }
                let nb = bytes[p];
                if !nb.is_ascii_digit() && nb != b'.' && nb != b'e' && nb != b'E' {
                    self.pos = p;
                    return Ok(Value::from_int(-(v as i32)));
                }
            }
        }
        self.parse_number_slow(start)
    }

    fn parse_number_slow(&mut self, start: usize) -> Result<Value, String> {
        let bytes = self.bytes;
        let len = bytes.len();
        let neg = if bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
            true
        } else {
            false
        };
        let Some(&first_digit) = bytes.get(self.pos) else {
            return Err(format!("Invalid number at {start}"));
        };
        if !first_digit.is_ascii_digit() {
            return Err(format!("Invalid number at {start}"));
        }
        let mut mantissa: u64 = (first_digit - b'0') as u64;
        self.pos += 1;
        let mut overflow = false;
        if first_digit == b'0' {
            if self.pos < len && bytes[self.pos].is_ascii_digit() {
                return Err(format!("Invalid number with leading zero at {start}"));
            }
        } else {
            while self.pos < len {
                let d = bytes[self.pos].wrapping_sub(b'0');
                if d <= 9 {
                    if !overflow {
                        mantissa = mantissa * 10 + d as u64;
                        if mantissa > (1u64 << 53) {
                            overflow = true;
                        }
                    }
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }

        let next = bytes.get(self.pos).copied();
        if !matches!(next, Some(b'.' | b'e' | b'E')) {
            if !overflow {
                if !neg {
                    if mantissa <= i32::MAX as u64 {
                        return Ok(Value::from_int(mantissa as i32));
                    }
                    return Ok(Value::from_f64(mantissa as f64));
                }
                if mantissa == 0 {
                    return Ok(Value::from_f64(-0.0));
                }
                if mantissa <= i32::MAX as u64 {
                    return Ok(Value::from_int(-(mantissa as i32)));
                }
                if mantissa == (i32::MAX as u64) + 1 {
                    return Ok(Value::from_int(i32::MIN));
                }
                return Ok(Value::from_f64(-(mantissa as f64)));
            }
            let s = &self.src[start..self.pos];
            let f = s.parse::<f64>().map_err(|_| format!("Invalid number '{s}'"))?;
            return Ok(Value::from_f64(f));
        }

        let mut frac_digits: usize = 0;
        if next == Some(b'.') {
            self.pos += 1;
            let frac_start = self.pos;
            while self.pos < len {
                let d = bytes[self.pos].wrapping_sub(b'0');
                if d <= 9 {
                    if !overflow {
                        mantissa = mantissa * 10 + d as u64;
                        if mantissa > (1u64 << 53) {
                            overflow = true;
                        }
                    }
                    self.pos += 1;
                } else {
                    break;
                }
            }
            frac_digits = self.pos - frac_start;
            if frac_digits == 0 {
                return Err(format!("Invalid number at {start}"));
            }
        }

        let has_exp = matches!(bytes.get(self.pos), Some(b'e' | b'E'));
        if has_exp {
            self.pos += 1;
            if matches!(bytes.get(self.pos), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while self.pos < len && bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
            if self.pos == exp_start {
                return Err(format!("Invalid exponent in number at {start}"));
            }
        }

        // Clinger's theorem: both `mantissa <= 2^53` and `10^frac_digits` (`<= 10^22`) are exact
        // in IEEE-754 f64, so a single IEEE-754 division is guaranteed 100% bit-exact.
        if !has_exp && !overflow && frac_digits <= 22 {
            let mut f = (mantissa as f64) / POW10[frac_digits];
            if neg {
                f = -f;
            }
            return Ok(Value::from_f64(f));
        }

        let s = &self.src[start..self.pos];
        let f = s.parse::<f64>().map_err(|_| format!("Invalid number '{s}'"))?;
        Ok(Value::from_f64(f))
    }
}

#[cold]
fn decode_unicode_escape_slow(
    bytes: &[u8],
    mut pos: usize,
    buf: &mut Vec<u8>,
) -> Result<usize, String> {
    let len = bytes.len();
    if pos + 4 > len {
        return Err("Incomplete \\u escape in JSON".into());
    }
    let Some(code) = parse_hex4(&bytes[pos..pos + 4]) else {
        return Err(format!("Invalid \\u escape at {pos}"));
    };
    pos += 4;
    if (0xD800..=0xDBFF).contains(&code)
        && pos + 6 <= len
        && bytes[pos] == b'\\'
        && bytes[pos + 1] == b'u'
    {
        if let Some(low) = parse_hex4(&bytes[pos + 2..pos + 6]) {
            if (0xDC00..=0xDFFF).contains(&low) {
                pos += 6;
                let cp = 0x10000 + (((code - 0xD800) << 10) | (low - 0xDC00));
                let ch = char::from_u32(cp).unwrap_or('\u{FFFD}');
                let mut utf8_tmp = [0u8; 4];
                let encoded = ch.encode_utf8(&mut utf8_tmp);
                buf.extend_from_slice(encoded.as_bytes());
                return Ok(pos);
            }
        }
    }
    kodra_ast::wtf16::push_utf16_unit_bytes(buf, code as u16);
    Ok(pos)
}

#[inline]
fn parse_hex4(b: &[u8]) -> Option<u32> {
    let mut v = 0u32;
    for &c in b {
        let d = match c {
            b'0'..=b'9' => (c - b'0') as u32,
            b'a'..=b'f' => (c - b'a' + 10) as u32,
            b'A'..=b'F' => (c - b'A' + 10) as u32,
            _ => return None,
        };
        v = (v << 4) | d;
    }
    Some(v)
}

struct StringifyKeyCache {
    entries: [(Atom, u32, u16); STRINGIFY_KEY_CACHE_SIZE],
    buf: Vec<u8>,
}

impl StringifyKeyCache {
    #[inline]
    fn new() -> Self {
        Self {
            entries: [(INVALID_ATOM, 0, 0); STRINGIFY_KEY_CACHE_SIZE],
            buf: Vec::new(),
        }
    }

    /// Write `"key":` (or `,"key":` when `!first`), caching the pre-escaped bytes per `Atom`.
    #[inline(always)]
    fn write_key(&mut self, atom: Atom, interner: &Interner, out: &mut Vec<u8>, first: bool) {
        let slot = (atom.0 as usize) & (STRINGIFY_KEY_CACHE_SIZE - 1);
        let (cached_atom, off, len) = self.entries[slot];
        if cached_atom == atom {
            let start = off as usize + usize::from(first);
            let end = off as usize + len as usize;
            out.extend_from_slice(&self.buf[start..end]);
            return;
        }
        self.write_key_miss(slot, atom, interner, out, first);
    }

    #[cold]
    fn write_key_miss(
        &mut self,
        slot: usize,
        atom: Atom,
        interner: &Interner,
        out: &mut Vec<u8>,
        first: bool,
    ) {
        let s = interner.resolve(atom);
        let off = self.buf.len();
        if off < 32768 && s.len() <= 256 {
            self.buf.push(b',');
            write_json_key_colon(s, &mut self.buf);
            let total_len = self.buf.len() - off;
            if total_len <= u16::MAX as usize {
                self.entries[slot] = (atom, off as u32, total_len as u16);
                let start = off + usize::from(first);
                out.extend_from_slice(&self.buf[start..off + total_len]);
                return;
            }
            self.buf.truncate(off);
        }
        if !first {
            out.push(b',');
        }
        write_json_key_colon(s, out);
    }
}

/// O(1) shallow size estimator (up to 3 levels) for pre-sizing the `JSON.stringify` output buffer.
/// Handles `{ wrapper: [ { fields... }, ... ] }` without reallocations.
#[inline]
fn estimate_json_capacity(val: Value, heap: &Heap, interner: &Interner, depth: usize) -> usize {
    if let Some(sid) = val.as_str_id() {
        return heap.str_ref(sid).len() + 2;
    }
    if val.is_number() {
        return 14;
    }
    if let Some(oid) = val.as_obj_id() {
        let obj = &heap.objects[oid as usize];
        match obj.kind {
            ObjKind::Array => {
                let arr = &heap.arrays[obj.extra as usize];
                if arr.is_empty() {
                    return 2;
                }
                let per_elem = if depth < 3 {
                    let s0 = estimate_json_capacity(arr[0], heap, interner, depth + 1);
                    let s = if arr.len() > 1 {
                        s0.max(estimate_json_capacity(arr[1], heap, interner, depth + 1))
                    } else {
                        s0
                    };
                    s + 1
                } else {
                    16
                };
                return (arr.len().saturating_mul(per_elem) + 2).min(MAX_STRINGIFY_CAP);
            }
            ObjKind::Date => return 26,
            ObjKind::Closure | ObjKind::NativeFn | ObjKind::BoundFn => return 4,
            _ => {
                if depth >= 3 {
                    return 32;
                }
                let prop_order = &heap.shapes.get(obj.shape).prop_order;
                let n = prop_order.len();
                if n > 32 {
                    return (n.saturating_mul(32)).min(MAX_STRINGIFY_CAP);
                }
                let mut sum = 2usize;
                let inline_n = n.min(INLINE_SLOTS);
                for (idx, &atom) in prop_order[..inline_n].iter().enumerate() {
                    sum = sum.saturating_add(interner.resolve(atom).len() + 4);
                    sum = sum.saturating_add(estimate_json_capacity(
                        obj.inline_slots[idx],
                        heap,
                        interner,
                        depth + 1,
                    ));
                }
                if n > INLINE_SLOTS {
                    let ov = &heap.overflow_slots[obj.overflow as usize];
                    for (idx, &atom) in prop_order[INLINE_SLOTS..].iter().enumerate() {
                        sum = sum.saturating_add(interner.resolve(atom).len() + 4);
                        sum = sum.saturating_add(estimate_json_capacity(
                            ov[idx],
                            heap,
                            interner,
                            depth + 1,
                        ));
                    }
                }
                return sum.min(MAX_STRINGIFY_CAP);
            }
        }
    }
    6
}

/// Bailout reason for checked fast-path `JSON.stringify` (`json_stringify_checked`).
pub enum JsonStringifyFastErr {
    /// Value requires general ECMA-262 path (custom `.toJSON()`, BigInt, Proxy, TypedArray,
    /// non-default descriptors/accessors, sparse array, or custom prototype).
    Fallback,
    /// Circular reference exceeded `MAX_STRINGIFY_DEPTH`.
    Circular(String),
}

struct FastCheckCtx<'a> {
    to_json_atom: Atom,
    date_proto_default_to_json: bool,
    clean_shapes: [ShapeId; STRINGIFY_CLEAN_SHAPES_SIZE],
    interner: &'a Interner,
    out_limit: usize,
    is_heap_oom: bool,
}

impl<'a> FastCheckCtx<'a> {
    #[inline]
    fn with_clean_shapes(
        to_json_atom: Atom,
        date_proto_default_to_json: bool,
        clean_shapes: [ShapeId; STRINGIFY_CLEAN_SHAPES_SIZE],
        interner: &'a Interner,
        out_limit: usize,
        is_heap_oom: bool,
    ) -> Self {
        Self {
            to_json_atom,
            date_proto_default_to_json,
            clean_shapes,
            interner,
            out_limit,
            is_heap_oom,
        }
    }

    #[inline(always)]
    fn verify_plain_shape(&mut self, heap: &Heap, shape_id: ShapeId) -> bool {
        let slot = (shape_id as usize) & (STRINGIFY_CLEAN_SHAPES_SIZE - 1);
        if unsafe { *self.clean_shapes.get_unchecked(slot) } == shape_id {
            return true;
        }
        self.verify_plain_shape_miss(heap, shape_id, slot)
    }

    #[cold]
    fn verify_plain_shape_miss(&mut self, heap: &Heap, shape_id: ShapeId, slot: usize) -> bool {
        let shape = heap.shapes.get(shape_id);
        if shape.proto != heap.object_proto || shape.has_non_enumerable() {
            return false;
        }
        if shape.lookup(self.to_json_atom).is_some() {
            return false;
        }
        let mut seen_non_index = false;
        let mut prev_index: Option<u32> = None;
        for &atom in shape.prop_order.iter() {
            let k = self.interner.resolve(atom);
            if k.starts_with('\x01') {
                return false;
            }
            if let Some(idx) = crate::vm::parse_canonical_array_index(k) {
                if seen_non_index || prev_index.is_some_and(|p| idx <= p) {
                    return false;
                }
                prev_index = Some(idx);
            } else {
                seen_non_index = true;
            }
        }
        unsafe { *self.clean_shapes.get_unchecked_mut(slot) = shape_id };
        true
    }
}

/// Single-pass spec-checked `JSON.stringify`: eliminates the separate `has_custom_to_json`
/// pre-pass completely by validating `ShapeId`s (16-entry cache) and object flags inline!
pub fn json_stringify_checked(
    val: Value,
    heap: &Heap,
    interner: &Interner,
    to_json_atom: Atom,
    date_proto_default_to_json: bool,
) -> Result<Option<String>, JsonStringifyFastErr> {
    if val.is_bigint() {
        return Err(JsonStringifyFastErr::Fallback);
    }
    if val.is_undefined() || val.is_sym() {
        return Ok(None);
    }
    if let Some(oid) = val.as_obj_id() {
        let obj = heap.objects[oid as usize];
        if (obj.flags & (FLAG_HAS_OWN_META | FLAG_IS_ITERATOR)) != 0
            || heap.shapes.get(obj.shape).has_non_enumerable()
        {
            return Err(JsonStringifyFastErr::Fallback);
        }
        match obj.kind {
            ObjKind::Proxy | ObjKind::TypedArray => return Err(JsonStringifyFastErr::Fallback),
            ObjKind::Closure | ObjKind::NativeFn | ObjKind::BoundFn => {
                // Check if function has own `.toJSON()`
                if heap.shapes.get(obj.shape).lookup(to_json_atom).is_some() {
                    return Err(JsonStringifyFastErr::Fallback);
                }
                return Ok(None);
            }
            _ => {}
        }
    }
    let (out_limit, is_heap_oom) = stringify_output_limit(heap);
    if is_heap_oom {
        JSON_OOM_EXCEEDED.with(|c| c.set(None));
    }
    let cur_heap_id = heap.heap_id;
    let cur_shapes_len = heap.shapes.shapes.len();
    let (mut keys, clean_shapes, last_out_len) = JSON_STRINGIFY_POOL.with(|cell| {
        let mut pool = cell.borrow_mut();
        let valid = pool.heap_id == cur_heap_id
            && pool.to_json_atom == to_json_atom.0
            && cur_shapes_len >= pool.shapes_len;
        if valid {
            let k = pool
                .keys
                .take()
                .unwrap_or_else(|| Box::new(StringifyKeyCache::new()));
            (k, pool.clean_shapes, pool.last_out_len)
        } else {
            let mut k = pool
                .keys
                .take()
                .unwrap_or_else(|| Box::new(StringifyKeyCache::new()));
            k.entries.fill((INVALID_ATOM, 0, 0));
            k.buf.clear();
            (k, [u32::MAX; STRINGIFY_CLEAN_SHAPES_SIZE], 0)
        }
    });
    let is_large_top_array = val.as_obj_id().is_some_and(|oid| {
        let o = &heap.objects[oid as usize];
        o.kind == ObjKind::Array && heap.arrays[o.extra as usize].len() > 64
    });
    let cap = if !is_heap_oom && last_out_len > 0 && !is_large_top_array {
        last_out_len
            .saturating_add(last_out_len >> 3)
            .saturating_add(32)
            .clamp(256, 65_536)
            .min(out_limit.saturating_add(64))
    } else {
        let est = estimate_json_capacity(val, heap, interner, 0);
        est.saturating_add(est >> 5)
            .saturating_add(32)
            .clamp(256, MAX_STRINGIFY_CAP)
            .min(out_limit.saturating_add(64))
    };
    let mut out = Vec::with_capacity(cap);
    let mut ctx = FastCheckCtx::with_clean_shapes(
        to_json_atom,
        date_proto_default_to_json,
        clean_shapes,
        interner,
        out_limit,
        is_heap_oom,
    );
    let write_res = write_json_value_checked(val, heap, interner, &mut keys, &mut ctx, &mut out, 0);
    let updated_len = if write_res.is_ok() {
        let n = out.len();
        if last_out_len == 0 {
            n
        } else {
            (last_out_len * 3 + n) >> 2
        }
    } else {
        last_out_len
    };
    let saved_clean_shapes = ctx.clean_shapes;
    JSON_STRINGIFY_POOL.with(|cell| {
        let mut pool = cell.borrow_mut();
        pool.heap_id = cur_heap_id;
        pool.to_json_atom = to_json_atom.0;
        pool.shapes_len = cur_shapes_len;
        pool.clean_shapes = saved_clean_shapes;
        pool.last_out_len = updated_len;
        pool.keys = Some(keys);
    });
    write_res?;
    if out.len() > out_limit {
        return Err(JsonStringifyFastErr::Circular(stringify_limit_err_msg(
            heap,
            out.len(),
            is_heap_oom,
        )));
    }
    Ok(Some(unsafe { String::from_utf8_unchecked(out) }))
}

#[inline(always)]
fn write_json_value_checked(
    val: Value,
    heap: &Heap,
    interner: &Interner,
    keys: &mut StringifyKeyCache,
    ctx: &mut FastCheckCtx<'_>,
    out: &mut Vec<u8>,
    depth: usize,
) -> Result<(), JsonStringifyFastErr> {
    if let Some(sid) = val.as_str_id() {
        let s = heap.str_ref(sid);
        if s.len() > 1024 && out.len().saturating_add(s.len()).saturating_add(2) > ctx.out_limit {
            return Err(JsonStringifyFastErr::Circular(stringify_limit_err_msg(
                heap,
                out.len().saturating_add(s.len() + 2),
                ctx.is_heap_oom,
            )));
        }
        write_json_string(s, out);
        if s.len() > 1024 && out.len() > ctx.out_limit {
            return Err(JsonStringifyFastErr::Circular(stringify_limit_err_msg(
                heap,
                out.len(),
                ctx.is_heap_oom,
            )));
        }
        return Ok(());
    }
    if let Some(i) = val.as_int() {
        write_i32(out, i);
        return Ok(());
    }
    if let Some(f) = val.as_f64() {
        write_js_f64(out, f);
        return Ok(());
    }
    if let Some(oid) = val.as_obj_id() {
        return write_json_obj_checked(oid, heap, interner, keys, ctx, out, depth);
    }
    if let Some(b) = val.as_bool() {
        out.extend_from_slice(if b { b"true" } else { b"false" });
        return Ok(());
    }
    if val.is_bigint() {
        return Err(JsonStringifyFastErr::Fallback);
    }
    out.extend_from_slice(b"null");
    Ok(())
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn write_json_object_prop_checked(
    atom: Atom,
    v: Value,
    heap: &Heap,
    interner: &Interner,
    keys: &mut StringifyKeyCache,
    ctx: &mut FastCheckCtx<'_>,
    out: &mut Vec<u8>,
    depth: usize,
    first: &mut bool,
) -> Result<(), JsonStringifyFastErr> {
    if v.is_undefined() || v.is_sym() {
        return Ok(());
    }
    if let Some(void) = v.as_obj_id() {
        let vo = heap.objects[void as usize];
        if matches!(vo.kind, ObjKind::Closure | ObjKind::NativeFn | ObjKind::BoundFn) {
            if (vo.flags & FLAG_HAS_OWN_META) != 0
                || heap.shapes.get(vo.shape).lookup(ctx.to_json_atom).is_some()
            {
                return Err(JsonStringifyFastErr::Fallback);
            }
            return Ok(());
        }
    }
    keys.write_key(atom, interner, out, *first);
    *first = false;
    write_json_value_checked(v, heap, interner, keys, ctx, out, depth + 1)
}

fn write_json_obj_checked(
    oid: u32,
    heap: &Heap,
    interner: &Interner,
    keys: &mut StringifyKeyCache,
    ctx: &mut FastCheckCtx<'_>,
    out: &mut Vec<u8>,
    depth: usize,
) -> Result<(), JsonStringifyFastErr> {
    if depth > MAX_STRINGIFY_DEPTH {
        // Delegate deep graphs (>256) to the general `stringify_with_hooks` path which
        // tracks exact ancestor cycles (`TypeError`) vs legitimate deep trees (`RangeError` only on stack limit).
        return Err(JsonStringifyFastErr::Fallback);
    }
    if out.len() > ctx.out_limit {
        return Err(JsonStringifyFastErr::Circular(stringify_limit_err_msg(
            heap,
            out.len(),
            ctx.is_heap_oom,
        )));
    }
    let obj = &heap.objects[oid as usize];
    if (obj.flags & (FLAG_HAS_OWN_META | FLAG_IS_ITERATOR)) != 0
        || heap.shapes.get(obj.shape).has_non_enumerable()
    {
        return Err(JsonStringifyFastErr::Fallback);
    }
    match obj.kind {
        ObjKind::Array => {
            if obj.shape != heap.array_root_shape {
                return Err(JsonStringifyFastErr::Fallback);
            }
            if !heap.array_sparse_lengths.is_empty()
                && heap.array_sparse_lengths.contains_key(&obj.extra)
            {
                return Err(JsonStringifyFastErr::Fallback);
            }
            let arr = &heap.arrays[obj.extra as usize];
            if arr.is_empty() {
                out.extend_from_slice(b"[]");
                return Ok(());
            }
            if arr[0] == Value::EMPTY {
                return Err(JsonStringifyFastErr::Fallback);
            }
            out.push(b'[');
            write_json_value_checked(arr[0], heap, interner, keys, ctx, out, depth + 1)?;
            for (idx, &elem) in arr[1..].iter().enumerate() {
                if elem == Value::EMPTY {
                    return Err(JsonStringifyFastErr::Fallback);
                }
                if (idx & 255) == 255 && out.len() > ctx.out_limit {
                    return Err(JsonStringifyFastErr::Circular(stringify_limit_err_msg(
                        heap,
                        out.len(),
                        ctx.is_heap_oom,
                    )));
                }
                out.push(b',');
                write_json_value_checked(elem, heap, interner, keys, ctx, out, depth + 1)?;
            }
            out.push(b']');
            Ok(())
        }
        ObjKind::Date => {
            if !ctx.date_proto_default_to_json || obj.shape != heap.date_root_shape {
                return Err(JsonStringifyFastErr::Fallback);
            }
            let ms = heap.dates[obj.extra as usize];
            let mut iso_buf = [0u8; 32];
            if let Some(iso) = crate::builtins::format_iso_date_into(ms, &mut iso_buf) {
                write_clean_quoted(out, iso.as_bytes(), false);
            } else {
                out.extend_from_slice(b"null");
            }
            Ok(())
        }
        ObjKind::Proxy | ObjKind::TypedArray => Err(JsonStringifyFastErr::Fallback),
        ObjKind::Closure | ObjKind::NativeFn | ObjKind::BoundFn => {
            if heap.shapes.get(obj.shape).lookup(ctx.to_json_atom).is_some() {
                return Err(JsonStringifyFastErr::Fallback);
            }
            out.extend_from_slice(b"null");
            Ok(())
        }
        ObjKind::Plain => {
            if !ctx.verify_plain_shape(heap, obj.shape) {
                return Err(JsonStringifyFastErr::Fallback);
            }
            let prop_order = &heap.shapes.get(obj.shape).prop_order;
            let n = prop_order.len();
            if n == 0 {
                out.extend_from_slice(b"{}");
                return Ok(());
            }
            out.push(b'{');
            let mut first = true;
            let inline_n = n.min(INLINE_SLOTS);
            for (slot_idx, &atom) in prop_order[..inline_n].iter().enumerate() {
                let v = obj.inline_slots[slot_idx];
                write_json_object_prop_checked(atom, v, heap, interner, keys, ctx, out, depth, &mut first)?;
            }
            if n > INLINE_SLOTS {
                let ov = &heap.overflow_slots[obj.overflow as usize];
                for (ov_idx, &atom) in prop_order[INLINE_SLOTS..].iter().enumerate() {
                    if (ov_idx & 63) == 63 && out.len() > ctx.out_limit {
                        return Err(JsonStringifyFastErr::Circular(stringify_limit_err_msg(
                            heap,
                            out.len(),
                            ctx.is_heap_oom,
                        )));
                    }
                    let v = ov[ov_idx];
                    write_json_object_prop_checked(atom, v, heap, interner, keys, ctx, out, depth, &mut first)?;
                }
            }
            out.push(b'}');
            Ok(())
        }
        _ => Err(JsonStringifyFastErr::Fallback),
    }
}

/// Fast direct `JSON.stringify` into a single pre-sized `String` buffer.
pub fn json_stringify(val: Value, heap: &Heap, interner: &Interner) -> Result<Option<String>, String> {
    if val.is_undefined() || val.is_sym() {
        return Ok(None);
    }
    if let Some(oid) = val.as_obj_id() {
        if matches!(
            heap.objects[oid as usize].kind,
            ObjKind::Closure | ObjKind::NativeFn | ObjKind::BoundFn
        ) {
            return Ok(None);
        }
    }
    let (out_limit, is_heap_oom) = stringify_output_limit(heap);
    if is_heap_oom {
        JSON_OOM_EXCEEDED.with(|c| c.set(None));
    }
    let est = estimate_json_capacity(val, heap, interner, 0);
    let cap = est
        .saturating_add(est >> 5)
        .saturating_add(32)
        .clamp(256, MAX_STRINGIFY_CAP)
        .min(out_limit.saturating_add(64));
    let mut out = Vec::with_capacity(cap);
    let mut keys = StringifyKeyCache::new();
    write_json_value(
        val,
        heap,
        interner,
        &mut keys,
        &mut out,
        0,
        out_limit,
        is_heap_oom,
    )?;
    if out.len() > out_limit {
        return Err(stringify_limit_err_msg(heap, out.len(), is_heap_oom));
    }
    // SAFETY: every byte appended to `out` is either ASCII JSON syntax/numbers/escapes
    // or copied verbatim from valid UTF-8 `&str` values.
    Ok(Some(unsafe { String::from_utf8_unchecked(out) }))
}

#[inline]
fn write_i32(out: &mut Vec<u8>, i: i32) {
    if (0..10).contains(&i) {
        out.push(b'0' + i as u8);
        return;
    }
    if (10..100).contains(&i) {
        let rem = (i as usize) * 2;
        out.extend_from_slice(&DIGIT_PAIRS[rem..rem + 2]);
        return;
    }
    let mut buf = [0u8; 12];
    let mut pos = buf.len();
    let neg = i < 0;
    let mut v = i.unsigned_abs();
    while v >= 100 {
        let rem = ((v % 100) as usize) * 2;
        v /= 100;
        pos -= 2;
        buf[pos] = DIGIT_PAIRS[rem];
        buf[pos + 1] = DIGIT_PAIRS[rem + 1];
    }
    if v >= 10 {
        let rem = (v as usize) * 2;
        pos -= 2;
        buf[pos] = DIGIT_PAIRS[rem];
        buf[pos + 1] = DIGIT_PAIRS[rem + 1];
    } else {
        pos -= 1;
        buf[pos] = b'0' + (v as u8);
    }
    if neg {
        pos -= 1;
        buf[pos] = b'-';
    }
    out.extend_from_slice(&buf[pos..]);
}

#[inline]
fn write_i64(out: &mut Vec<u8>, n: i64) {
    let mut buf = [0u8; 24];
    let mut pos = buf.len();
    let neg = n < 0;
    let mut v = n.unsigned_abs();
    while v >= 100 {
        let rem = ((v % 100) as usize) * 2;
        v /= 100;
        pos -= 2;
        buf[pos] = DIGIT_PAIRS[rem];
        buf[pos + 1] = DIGIT_PAIRS[rem + 1];
    }
    if v >= 10 {
        let rem = (v as usize) * 2;
        pos -= 2;
        buf[pos] = DIGIT_PAIRS[rem];
        buf[pos + 1] = DIGIT_PAIRS[rem + 1];
    } else {
        pos -= 1;
        buf[pos] = b'0' + (v as u8);
    }
    if neg {
        pos -= 1;
        buf[pos] = b'-';
    }
    out.extend_from_slice(&buf[pos..]);
}

#[inline]
fn write_js_f64(out: &mut Vec<u8>, f: f64) {
    if !f.is_finite() {
        out.extend_from_slice(b"null");
        return;
    }
    if f == 0.0 {
        out.push(b'0');
        return;
    }
    // Fast zero-allocation exact integer formatting for all IEEE-754 safe integers (|f| < 2^53).
    // `(f as i64 as f64) == f` compiles to 2 SSE2 instructions (eliminates `libm::trunc()` call!).
    if f.abs() < 9007199254740992.0 {
        let i = f as i64;
        if (i as f64) == f {
            write_i64(out, i);
            return;
        }
    }
    write_js_f64_ryu(out, f);
}

#[inline(never)]
fn write_js_f64_ryu(out: &mut Vec<u8>, f: f64) {
    let mut buf = ryu::Buffer::new();
    let s = buf.format_finite(f);
    if let Some(stripped) = s.strip_suffix(".0") {
        out.extend_from_slice(stripped.as_bytes());
        return;
    }
    if let Some(e_pos) = s.find('e') {
        let (mant, exp_str) = s.split_at(e_pos);
        let exp = parse_small_i32(&exp_str.as_bytes()[1..]);
        let mant_clean = mant.strip_suffix(".0").unwrap_or(mant);
        if (-6..21).contains(&exp) {
            write_expanded_decimal(out, mant_clean, exp);
            return;
        }
        out.extend_from_slice(mant_clean.as_bytes());
        if exp >= 0 {
            out.extend_from_slice(b"e+");
        } else {
            out.push(b'e');
        }
        write_i32(out, exp);
        return;
    }
    out.extend_from_slice(s.as_bytes());
}

#[inline]
fn parse_small_i32(bytes: &[u8]) -> i32 {
    let (neg, rest) = match bytes.first() {
        Some(&b'-') => (true, &bytes[1..]),
        Some(&b'+') => (false, &bytes[1..]),
        _ => (false, bytes),
    };
    let mut v = 0i32;
    for &b in rest {
        let d = b.wrapping_sub(b'0');
        if d <= 9 {
            v = v * 10 + d as i32;
        }
    }
    if neg { -v } else { v }
}

fn write_expanded_decimal(out: &mut Vec<u8>, mant: &str, exp: i32) {
    let bytes = mant.as_bytes();
    let neg = bytes.first() == Some(&b'-');
    let body = if neg { &bytes[1..] } else { bytes };
    let mut digits = [0u8; 32];
    let mut dlen = 0usize;
    let mut frac_len = 0i32;
    let mut seen_dot = false;
    for &b in body {
        if b == b'.' {
            seen_dot = true;
        } else {
            digits[dlen] = b;
            dlen += 1;
            if seen_dot {
                frac_len += 1;
            }
        }
    }
    let point = (dlen as i32) - frac_len + exp;
    if neg {
        out.push(b'-');
    }
    let dslice = &digits[..dlen];
    if point <= 0 {
        out.extend_from_slice(b"0.");
        for _ in 0..(-point) {
            out.push(b'0');
        }
        out.extend_from_slice(dslice);
    } else if (point as usize) >= dlen {
        out.extend_from_slice(dslice);
        for _ in 0..((point as usize) - dlen) {
            out.push(b'0');
        }
    } else {
        let p = point as usize;
        out.extend_from_slice(&dslice[..p]);
        out.push(b'.');
        out.extend_from_slice(&dslice[p..]);
    }
}

/// Inline leaf dispatcher: strings, ints, floats, bools, and null serialize without recursive calls.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn write_json_value(
    val: Value,
    heap: &Heap,
    interner: &Interner,
    keys: &mut StringifyKeyCache,
    out: &mut Vec<u8>,
    depth: usize,
    out_limit: usize,
    is_heap_oom: bool,
) -> Result<(), String> {
    if let Some(sid) = val.as_str_id() {
        let s = heap.str_ref(sid);
        if s.len() > 1024 && out.len().saturating_add(s.len()).saturating_add(2) > out_limit {
            return Err(stringify_limit_err_msg(
                heap,
                out.len().saturating_add(s.len() + 2),
                is_heap_oom,
            ));
        }
        write_json_string(s, out);
        if s.len() > 1024 && out.len() > out_limit {
            return Err(stringify_limit_err_msg(heap, out.len(), is_heap_oom));
        }
        return Ok(());
    }
    if let Some(i) = val.as_int() {
        write_i32(out, i);
        return Ok(());
    }
    if let Some(f) = val.as_f64() {
        write_js_f64(out, f);
        return Ok(());
    }
    if let Some(oid) = val.as_obj_id() {
        return write_json_obj(oid, heap, interner, keys, out, depth, out_limit, is_heap_oom);
    }
    if let Some(b) = val.as_bool() {
        out.extend_from_slice(if b { b"true" } else { b"false" });
        return Ok(());
    }
    out.extend_from_slice(b"null");
    Ok(())
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn write_json_object_prop(
    atom: Atom,
    v: Value,
    heap: &Heap,
    interner: &Interner,
    keys: &mut StringifyKeyCache,
    out: &mut Vec<u8>,
    depth: usize,
    first: &mut bool,
    out_limit: usize,
    is_heap_oom: bool,
) -> Result<(), String> {
    if v.is_undefined() || v.is_sym() {
        return Ok(());
    }
    if let Some(void) = v.as_obj_id() {
        if matches!(
            heap.objects[void as usize].kind,
            ObjKind::Closure | ObjKind::NativeFn | ObjKind::BoundFn
        ) {
            return Ok(());
        }
    }
    keys.write_key(atom, interner, out, *first);
    *first = false;
    write_json_value(v, heap, interner, keys, out, depth + 1, out_limit, is_heap_oom)
}

#[allow(clippy::too_many_arguments)]
fn write_json_obj(
    oid: u32,
    heap: &Heap,
    interner: &Interner,
    keys: &mut StringifyKeyCache,
    out: &mut Vec<u8>,
    depth: usize,
    out_limit: usize,
    is_heap_oom: bool,
) -> Result<(), String> {
    if depth > MAX_STRINGIFY_DEPTH {
        return Err("Converting circular structure to JSON".into());
    }
    if out.len() > out_limit {
        return Err(stringify_limit_err_msg(heap, out.len(), is_heap_oom));
    }
    let obj = &heap.objects[oid as usize];
    match obj.kind {
        ObjKind::Array => {
            let arr = &heap.arrays[obj.extra as usize];
            if arr.is_empty() {
                out.extend_from_slice(b"[]");
                return Ok(());
            }
            out.push(b'[');
            write_json_value(arr[0], heap, interner, keys, out, depth + 1, out_limit, is_heap_oom)?;
            for (idx, &elem) in arr[1..].iter().enumerate() {
                if (idx & 255) == 255 && out.len() > out_limit {
                    return Err(stringify_limit_err_msg(heap, out.len(), is_heap_oom));
                }
                out.push(b',');
                write_json_value(elem, heap, interner, keys, out, depth + 1, out_limit, is_heap_oom)?;
            }
            out.push(b']');
            Ok(())
        }
        ObjKind::Date => {
            let ms = heap.dates[obj.extra as usize];
            let mut iso_buf = [0u8; 32];
            if let Some(iso) = crate::builtins::format_iso_date_into(ms, &mut iso_buf) {
                write_clean_quoted(out, iso.as_bytes(), false);
            } else {
                out.extend_from_slice(b"null");
            }
            Ok(())
        }
        ObjKind::Closure | ObjKind::NativeFn | ObjKind::BoundFn => {
            out.extend_from_slice(b"null");
            Ok(())
        }
        _ => {
            let shape = heap.shapes.get(obj.shape);
            let prop_order = &shape.prop_order;
            let n = prop_order.len();
            if n == 0 {
                out.extend_from_slice(b"{}");
                return Ok(());
            }
            // Check ECMA-262 `[[OwnPropertyKeys]]` order: canonical array indices `0..=4294967294`
            // ascending first, then other string keys in insertion order.
            let mut needs_reorder = false;
            let mut seen_non_index = false;
            let mut prev_index: Option<u32> = None;
            for (slot_idx, &atom) in prop_order.iter().enumerate() {
                if !shape.is_enumerable(slot_idx as u16) {
                    continue;
                }
                let k = interner.resolve(atom);
                if let Some(idx) = crate::vm::parse_canonical_array_index(k) {
                    if seen_non_index || prev_index.is_some_and(|p| idx <= p) {
                        needs_reorder = true;
                        break;
                    }
                    prev_index = Some(idx);
                } else {
                    seen_non_index = true;
                }
            }
            out.push(b'{');
            let mut first = true;
            if needs_reorder {
                let mut indices: Vec<(u32, usize, Atom)> = Vec::new();
                let mut strings: Vec<(usize, Atom)> = Vec::with_capacity(n);
                for (slot_idx, &atom) in prop_order.iter().enumerate() {
                    if !shape.is_enumerable(slot_idx as u16) {
                        continue;
                    }
                    let k = interner.resolve(atom);
                    if let Some(idx) = crate::vm::parse_canonical_array_index(k) {
                        indices.push((idx, slot_idx, atom));
                    } else {
                        strings.push((slot_idx, atom));
                    }
                }
                if indices.len() > 1 {
                    indices.sort_unstable_by_key(|&(idx, _, _)| idx);
                }
                let ov = if n > INLINE_SLOTS {
                    Some(&heap.overflow_slots[obj.overflow as usize])
                } else {
                    None
                };
                for (ord_idx, (_, slot_idx, atom)) in indices.into_iter().enumerate() {
                    if (ord_idx & 63) == 63 && out.len() > out_limit {
                        return Err(stringify_limit_err_msg(heap, out.len(), is_heap_oom));
                    }
                    let v = if slot_idx < INLINE_SLOTS {
                        obj.inline_slots[slot_idx]
                    } else {
                        ov.unwrap()[slot_idx - INLINE_SLOTS]
                    };
                    write_json_object_prop(
                        atom,
                        v,
                        heap,
                        interner,
                        keys,
                        out,
                        depth,
                        &mut first,
                        out_limit,
                        is_heap_oom,
                    )?;
                }
                for (ord_idx, (slot_idx, atom)) in strings.into_iter().enumerate() {
                    if (ord_idx & 63) == 63 && out.len() > out_limit {
                        return Err(stringify_limit_err_msg(heap, out.len(), is_heap_oom));
                    }
                    let v = if slot_idx < INLINE_SLOTS {
                        obj.inline_slots[slot_idx]
                    } else {
                        ov.unwrap()[slot_idx - INLINE_SLOTS]
                    };
                    write_json_object_prop(
                        atom,
                        v,
                        heap,
                        interner,
                        keys,
                        out,
                        depth,
                        &mut first,
                        out_limit,
                        is_heap_oom,
                    )?;
                }
            } else {
                let inline_n = n.min(INLINE_SLOTS);
                for (slot_idx, &atom) in prop_order[..inline_n].iter().enumerate() {
                    if !shape.is_enumerable(slot_idx as u16) {
                        continue;
                    }
                    let v = obj.inline_slots[slot_idx];
                    write_json_object_prop(
                        atom,
                        v,
                        heap,
                        interner,
                        keys,
                        out,
                        depth,
                        &mut first,
                        out_limit,
                        is_heap_oom,
                    )?;
                }
                if n > INLINE_SLOTS {
                    let ov = &heap.overflow_slots[obj.overflow as usize];
                    for (ov_idx, &atom) in prop_order[INLINE_SLOTS..].iter().enumerate() {
                        if !shape.is_enumerable((INLINE_SLOTS + ov_idx) as u16) {
                            continue;
                        }
                        if (ov_idx & 63) == 63 && out.len() > out_limit {
                            return Err(stringify_limit_err_msg(heap, out.len(), is_heap_oom));
                        }
                        let v = ov[ov_idx];
                        write_json_object_prop(
                            atom,
                            v,
                            heap,
                            interner,
                            keys,
                            out,
                            depth,
                            &mut first,
                            out_limit,
                            is_heap_oom,
                        )?;
                    }
                }
            }
            out.push(b'}');
            Ok(())
        }
    }
}

#[inline(always)]
fn write_clean_quoted(out: &mut Vec<u8>, bytes: &[u8], with_colon: bool) {
    let len = bytes.len();
    let extra = if with_colon { 3 } else { 2 };
    out.reserve(len + extra);
    let cur = out.len();
    // SAFETY: `out.reserve(len + extra)` guarantees sufficient spare capacity,
    // `bytes` cannot alias `out`, and every byte in `cur..cur + len + extra` is initialized.
    unsafe {
        let dst = out.as_mut_ptr().add(cur);
        *dst = b'"';
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst.add(1), len);
        *dst.add(1 + len) = b'"';
        if with_colon {
            *dst.add(2 + len) = b':';
        }
        out.set_len(cur + len + extra);
    }
}

#[inline]
fn write_json_string(s: &str, out: &mut Vec<u8>) {
    let bytes = s.as_bytes();
    if kodra_ast::wtf16::has_sentinel(bytes) {
        kodra_ast::wtf16::write_json_escaped_bytes(s, out, false);
        return;
    }
    let first = find_first_special(bytes);
    if first == bytes.len() {
        write_clean_quoted(out, bytes, false);
    } else {
        write_escaped_quoted(out, bytes, first, false);
    }
}

#[inline]
fn write_json_key_colon(s: &str, out: &mut Vec<u8>) {
    let bytes = s.as_bytes();
    if kodra_ast::wtf16::has_sentinel(bytes) {
        kodra_ast::wtf16::write_json_escaped_bytes(s, out, true);
        return;
    }
    let first = find_first_special(bytes);
    if first == bytes.len() {
        write_clean_quoted(out, bytes, true);
    } else {
        write_escaped_quoted(out, bytes, first, true);
    }
}

#[cold]
fn write_escaped_quoted(out: &mut Vec<u8>, bytes: &[u8], first: usize, with_colon: bool) {
    out.reserve(bytes.len() + 8);
    out.push(b'"');
    if first > 0 {
        out.extend_from_slice(&bytes[..first]);
    }
    write_json_escape(bytes[first], out);
    let mut pos = first + 1;
    while pos < bytes.len() {
        let span = find_first_special(&bytes[pos..]);
        if span > 0 {
            out.extend_from_slice(&bytes[pos..pos + span]);
            pos += span;
        }
        if pos < bytes.len() {
            write_json_escape(bytes[pos], out);
            pos += 1;
        }
    }
    if with_colon {
        out.extend_from_slice(b"\":");
    } else {
        out.push(b'"');
    }
}

#[cold]
fn write_json_escape(b: u8, out: &mut Vec<u8>) {
    match b {
        b'"' => out.extend_from_slice(b"\\\""),
        b'\\' => out.extend_from_slice(b"\\\\"),
        b'\n' => out.extend_from_slice(b"\\n"),
        b'\r' => out.extend_from_slice(b"\\r"),
        b'\t' => out.extend_from_slice(b"\\t"),
        0x08 => out.extend_from_slice(b"\\b"),
        0x0C => out.extend_from_slice(b"\\f"),
        _ => {
            let esc = [
                b'\\',
                b'u',
                b'0',
                b'0',
                HEX_LOWER[(b >> 4) as usize],
                HEX_LOWER[(b & 0x0F) as usize],
            ];
            out.extend_from_slice(&esc);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::value::format_js_number;

    fn test_heap_interner() -> (Heap, Interner) {
        let mut heap = Heap::new();
        let obj_proto = heap.alloc_plain_obj();
        heap.object_proto = obj_proto;
        heap.plain_root_shape = heap.shapes.root_for_proto(obj_proto);
        let arr_proto = heap.alloc_plain_obj();
        heap.array_proto = arr_proto;
        heap.array_root_shape = heap.shapes.root_for_proto(arr_proto);
        let date_proto = heap.alloc_plain_obj();
        heap.date_proto = date_proto;
        heap.date_root_shape = heap.shapes.root_for_proto(date_proto);
        let fn_proto = heap.alloc_plain_obj();
        heap.function_proto = fn_proto;
        heap.fn_root_shape = heap.shapes.root_for_proto(fn_proto);
        (heap, Interner::new())
    }

    #[test]
    fn swar_special_mask_exhaustive() {
        for lane in 0..8usize {
            for b in 0u8..=255u8 {
                let mut buf = [b'a'; 8];
                buf[lane] = b;
                let mask = swar_special_mask(u64::from_le_bytes(buf));
                let expected = b < 0x20 || b == b'"' || b == b'\\';
                if expected {
                    assert_ne!(mask, 0, "missed special byte 0x{b:02x} at lane {lane}");
                    assert_eq!(
                        (mask.trailing_zeros() >> 3) as usize,
                        lane,
                        "wrong lane for byte 0x{b:02x} at lane {lane}"
                    );
                } else {
                    assert_eq!(mask, 0, "false positive for byte 0x{b:02x} at lane {lane}");
                }
            }
        }
        // Verify 32-byte unrolled scan at every offset 0..70
        for pos in 0..70usize {
            let mut buf = vec![b'x'; 70];
            buf[pos] = b'"';
            assert_eq!(find_first_special(&buf), pos);
            buf[pos] = b'\\';
            assert_eq!(find_first_special(&buf), pos);
            buf[pos] = 0x1F;
            assert_eq!(find_first_special(&buf), pos);
        }
        assert_eq!(find_first_special(&vec![b'z'; 100]), 100);
    }

    #[test]
    fn integer_and_float_formatting_exact() {
        for i in [0, 1, -1, 9, 10, -10, 99, 100, -999, 123456789, i32::MAX, i32::MIN] {
            let mut out = Vec::new();
            write_i32(&mut out, i);
            assert_eq!(String::from_utf8(out).unwrap(), i.to_string());
        }
        for n in [
            0i64,
            1,
            -1,
            1700000000000,
            -1700000000000,
            9007199254740991,
            -9007199254740991,
            i64::MAX,
            i64::MIN,
        ] {
            let mut out = Vec::new();
            write_i64(&mut out, n);
            assert_eq!(String::from_utf8(out).unwrap(), n.to_string());
        }
        for f in [
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.5,
            0.1,
            0.2,
            0.3,
            -0.000001,
            1e-6,
            1e-7,
            -1e-7,
            1e20,
            1e21,
            -1e21,
            1700000000000.0,
            1700000000001.5,
            9007199254740991.0,
            9007199254740992.0,
            -9007199254740992.0,
            3.141592653589793,
            f64::MIN_POSITIVE,
            f64::MAX,
            5e-324,
        ] {
            let mut out = Vec::new();
            write_js_f64(&mut out, f);
            assert_eq!(
                String::from_utf8(out).unwrap(),
                format_js_number(f),
                "mismatch for f={f:?}"
            );
        }
        for non_fin in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut out = Vec::new();
            write_js_f64(&mut out, non_fin);
            assert_eq!(String::from_utf8(out).unwrap(), "null");
        }
    }

    #[test]
    fn parse_number_bit_exact() {
        let cases = [
            "0",
            "-0",
            "-0.0",
            "1",
            "-1",
            "42",
            "-2147483648",
            "2147483647",
            "2147483648",
            "1700000000000",
            "1700000000001.5",
            "-1700000000001.5",
            "9007199254740991",
            "9007199254740992",
            "9007199254740993",
            "9007199254740994",
            "0.1",
            "0.2",
            "0.3",
            "3.14159265358979",
            "3.141592653589793",
            "0.0000000000000000000001",
            "0.00000000000000000000001",
            "1.7976931348623157e308",
            "5e-324",
            "1e-7",
            "1e+21",
        ];
        let (mut heap, mut interner) = test_heap_interner();
        for s in cases {
            let v = json_parse(s, &mut heap, &mut interner).unwrap();
            let got = v.as_number().unwrap();
            let expected: f64 = s.parse().unwrap();
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "bit mismatch for {s}: got {got:?} vs expected {expected:?}"
            );
        }
        for bad in ["01", "-01", "1.", "1e", "1e+", "-", ".5"] {
            assert!(
                json_parse(bad, &mut heap, &mut interner).is_err(),
                "expected error for invalid JSON number '{bad}'"
            );
        }
    }

    #[test]
    fn parse_and_stringify_semantics_and_templates() {
        let (mut heap, mut interner) = test_heap_interner();

        // 1. Homogeneous array exercising ObjTemplate hits, prefix, extension, mismatch, and nested objects
        let src = r#"[
            {"_id":"a1","_creationTime":1700000000000,"author":"cliente","body":"lorem ipsum dolor sit amet lorem ipsum dolor sit amet ","createdAt":1700000000000,"meta":{"ok":true,"n":1}},
            {"_id":"a2","_creationTime":1700000000001.5,"author":"atendente","body":"lorem ipsum dolor sit amet lorem ipsum dolor sit amet ","createdAt":1700000000001,"meta":{"ok":false,"n":2}},
            {"_id":"a3","_creationTime":1700000000003},
            {"_id":"a4","_creationTime":1700000000004.5,"author":"cliente","body":"x","createdAt":1700000000003,"meta":{"ok":true,"n":3},"extra":"more"},
            {"diff":1,"other":"two"},
            {}
        ]"#;
        let val = json_parse(src, &mut heap, &mut interner).unwrap();
        let out = json_stringify(val, &heap, &interner).unwrap().unwrap();
        let val2 = json_parse(&out, &mut heap, &mut interner).unwrap();
        let out2 = json_stringify(val2, &heap, &interner).unwrap().unwrap();
        assert_eq!(out, out2);

        // 2. Duplicate keys (both inline, after template match, and > 16 overflow keys)
        let dup = r#"[{"a":1,"b":2},{"a":10,"b":20,"a":30}]"#;
        let dv = json_parse(dup, &mut heap, &mut interner).unwrap();
        assert_eq!(
            json_stringify(dv, &heap, &interner).unwrap().unwrap(),
            r#"[{"a":1,"b":2},{"a":30,"b":20}]"#
        );

        let mut big = String::from("{");
        for i in 0..20 {
            if i > 0 {
                big.push(',');
            }
            big.push_str(&format!("\"k{i}\":{i}"));
        }
        big.push_str(",\"k0\":999,\"k19\":888}");
        let bv = json_parse(&big, &mut heap, &mut interner).unwrap();
        let bs = json_stringify(bv, &heap, &interner).unwrap().unwrap();
        assert!(bs.starts_with(r#"{"k0":999,"k1":1,"#));
        assert!(bs.ends_with(r#","k19":888}"#));

        // 3. String escapes, control chars, UTF-8, surrogate pairs, long escaped strings
        let esc = r#"{"s":"hi \"world\" \\ \/\b\f\n\r\t\u0001\u001f\u0041\uD83D\uDE00 café 日本語","\"k\"":1}"#;
        let ev = json_parse(esc, &mut heap, &mut interner).unwrap();
        let es = json_stringify(ev, &heap, &interner).unwrap().unwrap();
        assert_eq!(
            es,
            r#"{"s":"hi \"world\" \\ /\b\f\n\r\t\u0001\u001fA😀 café 日本語","\"k\"":1}"#
        );

        // Unescaped control char must fail (both before and after escapes)
        assert!(json_parse("\"a\nb\"", &mut heap, &mut interner).is_err());
        assert!(json_parse("\"a\\nb\x01c\"", &mut heap, &mut interner).is_err());

        // 4. Special stringify rules: undefined/symbol/fn omitted in obj, null in array, None at top-level
        assert_eq!(json_stringify(Value::UNDEFINED, &heap, &interner).unwrap(), None);
        let sym = Value::from_sym_id(0);
        assert_eq!(json_stringify(sym, &heap, &interner).unwrap(), None);
        let obj = heap.alloc_plain_obj();
        let a_atom = interner.intern("a");
        let b_atom = interner.intern("b");
        let c_atom = interner.intern("c");
        heap.set_own_prop(obj, a_atom, Value::UNDEFINED);
        heap.set_own_prop(obj, b_atom, sym);
        heap.set_own_prop(obj, c_atom, Value::from_int(7));
        assert_eq!(
            json_stringify(Value::from_obj_id(obj), &heap, &interner)
                .unwrap()
                .unwrap(),
            r#"{"c":7}"#
        );
        let arr = heap.alloc_array(vec![Value::UNDEFINED, sym, Value::from_int(1)]);
        assert_eq!(
            json_stringify(Value::from_obj_id(arr), &heap, &interner)
                .unwrap()
                .unwrap(),
            "[null,null,1]"
        );

        // 5. Circular object detection
        let cyc = heap.alloc_plain_obj();
        let self_atom = interner.intern("self");
        heap.set_own_prop(cyc, self_atom, Value::from_obj_id(cyc));
        assert!(json_stringify(Value::from_obj_id(cyc), &heap, &interner).is_err());
    }

    #[test]
    fn wave3_sse2_find_first_special_exhaustive_bytes_and_offsets() {
        // Test every byte 0..=255 at every offset 0..=70 (covers SSE2 16B/32B, SWAR 8B, and scalar tail)
        for offset in 0..=70usize {
            let mut buf = vec![b'A'; offset + 19];
            for b in 0u8..=255u8 {
                buf[offset] = b;
                let expected = if b < 0x20 || b == b'"' || b == b'\\' {
                    offset
                } else {
                    buf.len()
                };
                assert_eq!(
                    find_first_special(&buf),
                    expected,
                    "find_first_special failed for byte 0x{b:02x} at offset {offset}"
                );
            }
            buf[offset] = b'A';
        }
    }

    #[test]
    fn wave3_json_negative_ints_utf8_escapes_and_cross_call_short_l1() {
        let mut heap = Heap::new();
        let mut interner = Interner::new();
        // Negative integer fast-path edge cases + floats + large payload exercising `short_l1` (>= 1024B)
        let mut items = Vec::new();
        for i in 0..40 {
            items.push(format!(
                r#"{{"id":"ord_{i}_long","neg":{neg},"zero":-0,"big":-2147483648,"f":-12.5,"note":"São Paulo — \"rápida\" \\ linha\n{i}"}}"#,
                neg = -(i + 1)
            ));
        }
        let payload = format!("[{}]", items.join(","));
        assert!(payload.len() >= 1024);

        let v1 = json_parse(&payload, &mut heap, &mut interner).unwrap();
        let v2 = json_parse(&payload, &mut heap, &mut interner).unwrap();
        let s1 = json_stringify(v1, &heap, &interner).unwrap().unwrap();
        let s2 = json_stringify(v2, &heap, &interner).unwrap().unwrap();
        assert_eq!(s1, s2);
        assert!(s1.contains(r#""neg":-1,"zero":0,"big":-2147483648,"f":-12.5"#));
        assert!(s1.contains(r#"São Paulo — \"rápida\" \\ linha\n0"#));
    }
}

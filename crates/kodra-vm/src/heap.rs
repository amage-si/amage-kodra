use crate::bigint::BigIntVal;
use crate::shape::{ShapeId, ShapeTable, INVALID_OBJ};
use crate::value::Value;
use kodra_ast::Atom;
use rustc_hash::{FxHashMap, FxHashSet};
use std::borrow::Borrow;
use std::cmp::Ordering;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::mem::ManuallyDrop;
use std::ops::{Deref, DerefMut, Index, IndexMut};
use std::slice::SliceIndex;

pub const INLINE_SLOTS: usize = 6;
/// Maximum UTF-8 byte length guaranteed to stay inline for ANY UTF-8 string (including multi-byte tails).
/// Same 24-byte size as `String` and fits 2 entries per 64B cache line in `str_intern: FxHashMap<JsStr, u32>`!
pub const JS_STR_INLINE_CAP: usize = 23;
/// Maximum UTF-8 byte length stored inline when the 24th byte is ASCII (`< 0x80`),
/// e.g. ISO-8601 timestamps (`"2026-01-15T10:30:00.000Z"`), 24-hex ObjectIds, Convex/DB IDs.
pub const JS_STR_INLINE_ASCII_CAP: usize = 24;
/// Maximum UTF-8 byte length canonically interned in `Heap::str_intern`.
/// Aligned to `24B` (`JS_STR_INLINE_ASCII_CAP`): all `0..=23B` and `24B` ASCII-ending strings
/// stay 100% inline (ZERO `malloc`/`free` in `str_intern`); strings `>= 25B` use zero-copy
/// `0xFE` slices, `0xFD` `StringBumpArena`, or `0xFF` heap strings with content-hashed `Map`/`Set` keys.
pub const STR_INTERN_MAX_LEN: usize = 24;
/// Maximum byte length automatically routed into `StringBumpArena` (`0xFD`) on transient
/// `alloc_str` / `concat_str_*` / `alloc_replace_3part_pooled` paths (zero `malloc`, zero per-string `free`).
const STRING_ARENA_AUTO_MAX_LEN: usize = 512;
/// Number of size-classed recycled heap `String` buffer buckets on `Heap`.
/// Buckets hold buffers with capacity floor `[32, 64, 128, 256, 512]` (max cap `768B`)
/// so recycled strings `25..=512B` avoid `malloc`/`free` churn during GC & steady-state execution.
pub(crate) const STR_POOL_BUCKETS: usize = 5;
const STR_POOL_CAPS: [usize; STR_POOL_BUCKETS] = [32, 64, 128, 256, 512];
const STR_POOL_LIMITS: [usize; STR_POOL_BUCKETS] = [4096, 8192, 6144, 4096, 2048];
const STR_POOL_MAX_CAP: usize = 768;

#[inline(always)]
fn str_pool_bucket_for_len(len: usize) -> Option<usize> {
    if len <= 64 {
        Some(if len <= 32 { 0 } else { 1 })
    } else if len <= 256 {
        Some(if len <= 128 { 2 } else { 3 })
    } else if len <= 512 {
        Some(4)
    } else {
        None
    }
}

#[inline(always)]
fn str_pool_bucket_for_cap(cap: usize) -> Option<usize> {
    if cap < 32 || cap > STR_POOL_MAX_CAP {
        return None;
    }
    if cap >= 256 {
        Some(if cap >= 512 { 4 } else { 3 })
    } else if cap >= 64 {
        Some(if cap >= 128 { 2 } else { 1 })
    } else {
        Some(0)
    }
}

/// Fast single-pass SSE2 check for pure ASCII (`0x00..=0x7F`, 64 bytes/iter on x86_64).
#[inline(always)]
pub(crate) fn is_ascii_simd(bytes: &[u8]) -> bool {
    let len = bytes.len();
    #[cfg(target_arch = "x86_64")]
    {
        if len >= 16 {
            use std::arch::x86_64::*;
            unsafe {
                let ptr = bytes.as_ptr();
                let mut i = 0usize;
                while i + 64 <= len {
                    let c0 = _mm_loadu_si128(ptr.add(i) as *const __m128i);
                    let c1 = _mm_loadu_si128(ptr.add(i + 16) as *const __m128i);
                    let c2 = _mm_loadu_si128(ptr.add(i + 32) as *const __m128i);
                    let c3 = _mm_loadu_si128(ptr.add(i + 48) as *const __m128i);
                    let or_all = _mm_or_si128(_mm_or_si128(c0, c1), _mm_or_si128(c2, c3));
                    if _mm_movemask_epi8(or_all) != 0 {
                        return false;
                    }
                    i += 64;
                }
                while i + 16 <= len {
                    let c = _mm_loadu_si128(ptr.add(i) as *const __m128i);
                    if _mm_movemask_epi8(c) != 0 {
                        return false;
                    }
                    i += 16;
                }
                return bytes[i..].is_ascii();
            }
        }
    }
    bytes.is_ascii()
}

/// Tag byte at offset 23:
/// - `0xFF`: HEAP-allocated `(ptr, len, cap)` (`JsStrHeapRepr`).
/// - `0xFE`: ZERO-COPY SLICE `(ptr, len, owner_sid)` borrowing from a `0xFF` or `0xFD` root (`JsStrSliceRepr`).
/// - `0xFD`: BUMP-ARENA string `(ptr, len, chunk_idx)` allocated in `StringBumpArena` (`JsStrArenaRepr`).
/// - `0x80..=0x97`: INLINE `0..=23` bytes (`len = tag & 0x7F`, unused bytes zeroed).
/// - `0x00..=0x7F`: INLINE exact `24` bytes ending in ASCII (`len = 24`, `&bytes[0..24]`).
const JS_STR_HEAP_TAG: u8 = 0xFF;
const JS_STR_SLICE_TAG: u8 = 0xFE;
const JS_STR_ARENA_TAG: u8 = 0xFD;
const JS_STR_INLINE_LEN_BASE: u8 = 0x80;
/// Minimum UTF-8 byte length eligible for zero-copy `JsStrSliceRepr` (`0xFE`), closing the `25..=47B` dead zone.
pub const JS_STR_SLICE_MIN_LEN: usize = 25;
/// Root strings `<= 64 KiB` may be pinned unconditionally by `>= 25B` slices; larger roots require
/// `slice_len * 4 >= root_len` so a tiny slice never pins a multi-megabyte buffer in memory.
const JS_STR_SLICE_MAX_UNCOND_ROOT: usize = 65_536;

#[repr(C)]
#[derive(Clone, Copy)]
struct JsStrInlineRepr {
    buf: [u8; JS_STR_INLINE_CAP],
    tag: u8, // 0x80 | len (for len 0..=23), or ASCII byte 23 (0x00..=0x7F) for len == 24
}

#[repr(C)]
#[derive(Clone, Copy)]
struct JsStrHeapRepr {
    ptr: *mut u8,
    len: u32,
    cap: u32,
    /// Cached ASCII status (`0` = unknown, `1` = pure ASCII, `2` = contains non-ASCII).
    ascii_flag: u8,
    /// `1` iff this `0xFF` buffer was promoted into a geometric prefix-sharing append buffer
    /// (normal one-shot heap strings stay `0` so 3-part concats like `a + b + c` produce a `0xFF` root).
    appendable: u8,
    /// Native-endian `u32` tracking initialized bytes in `ptr[0..filled_len]` for O(1) prefix-sharing
    /// append buffers (`len <= filled_len <= cap`). Stored as `[u8; 4]` to keep `size_of::<JsStr>() == 24`.
    filled_len: [u8; 4],
    _pad1: u8,
    tag: u8, // == JS_STR_HEAP_TAG (0xFF)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct JsStrSliceRepr {
    ptr: *const u8,
    len: u32,
    /// Arena `str_id` of the depth-1 `0xFF` root `JsStr` owning the backing buffer.
    owner_sid: u32,
    /// Cached ASCII status (`0` = unknown, `1` = pure ASCII, `2` = contains non-ASCII).
    /// Must reside at the exact same offset (`16`) as `JsStrHeapRepr::ascii_flag`.
    ascii_flag: u8,
    _pad: [u8; 6],
    tag: u8, // == JS_STR_SLICE_TAG (0xFE)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct JsStrArenaRepr {
    ptr: *const u8,
    len: u32,
    /// Arena chunk index inside `StringBumpArena`.
    chunk_idx: u32,
    /// Cached ASCII status (`1` = pure ASCII, `2` = contains non-ASCII).
    /// Must reside at the exact same offset (`16`) as `JsStrHeapRepr` and `JsStrSliceRepr`.
    ascii_flag: u8,
    _pad: [u8; 6],
    tag: u8, // == JS_STR_ARENA_TAG (0xFD)
}

#[repr(C)]
union JsStrInner {
    inline: JsStrInlineRepr,
    bytes: [u8; 24],
    heap: JsStrHeapRepr,
    slice: JsStrSliceRepr,
    arena: JsStrArenaRepr,
    words: [u64; 3],
}

/// Compact 24-byte JavaScript string with 23-byte general + 24-byte ASCII-ending Small String Optimization (SSO),
/// bump-pointer nursery allocation (`0xFD`), and depth-1 GC-tracked zero-copy slicing (`0xFE`).
///
/// - `0..=23` UTF-8 bytes (`b[23] = 0x80 | len`): stored inline with zero `malloc`, zero `free`,
///   zero pointer chase, zero-padded tail bytes for 3-word register equality and 24-byte bitwise `Clone`.
/// - `24` UTF-8 bytes ending in ASCII (`b[23] <= 0x7F`, e.g. `Date.prototype.toISOString()`):
///   stored inline across all 24 bytes with zero `malloc` and exact 3-word register equality!
/// - `24` UTF-8 bytes ending in multi-byte (`>= 0x80`) or `>= 25` bytes (`b[23] == 0xFF`):
///   steals `(ptr, len, cap)` directly from `String` with zero `realloc`.
/// - `>= 25` UTF-8 byte bump-arena string (`b[23] == 0xFD`):
///   allocated via 3-instruction bump pointer inside `StringBumpArena` (zero `malloc`, zero per-string `free`;
///   surviving strings promote to owned `0xFF` on GC so arena chunks reset in O(1)).
/// - `>= 25` UTF-8 byte subslice of a `0xFF`/`0xFD` root (`b[23] == 0xFE`):
///   borrows `(ptr, len)` directly with `owner_sid` pinned by GC and zero backing `malloc`/`memcpy`.
/// - 100% drop-in compatible with `&str` / `Box<str>` via `Deref<Target = str>`, `AsRef<str>`,
///   `Borrow<str>`, `From<&str>`, `From<String>`, and `From<Box<str>>`.
#[repr(transparent)]
pub struct JsStr(JsStrInner);

const _: () = assert!(std::mem::size_of::<JsStr>() == 24);
const _: () = assert!(std::mem::align_of::<JsStr>() == 8);
const _: () = assert!(std::mem::size_of::<JsStrSliceRepr>() == 24);
const _: () = assert!(std::mem::size_of::<JsStrArenaRepr>() == 24);
const _: () = assert!(std::mem::offset_of!(JsStrInlineRepr, tag) == 23);
const _: () = assert!(std::mem::offset_of!(JsStrHeapRepr, tag) == 23);
const _: () = assert!(std::mem::offset_of!(JsStrSliceRepr, tag) == 23);
const _: () = assert!(std::mem::offset_of!(JsStrArenaRepr, tag) == 23);
const _: () = assert!(std::mem::offset_of!(JsStrHeapRepr, ptr) == 0);
const _: () = assert!(std::mem::offset_of!(JsStrSliceRepr, ptr) == 0);
const _: () = assert!(std::mem::offset_of!(JsStrArenaRepr, ptr) == 0);
const _: () = assert!(std::mem::offset_of!(JsStrHeapRepr, len) == 8);
const _: () = assert!(std::mem::offset_of!(JsStrSliceRepr, len) == 8);
const _: () = assert!(std::mem::offset_of!(JsStrArenaRepr, len) == 8);
const _: () = assert!(std::mem::offset_of!(JsStrSliceRepr, owner_sid) == 12);
const _: () = assert!(std::mem::offset_of!(JsStrHeapRepr, ascii_flag) == 16);
const _: () = assert!(std::mem::offset_of!(JsStrSliceRepr, ascii_flag) == 16);
const _: () = assert!(std::mem::offset_of!(JsStrArenaRepr, ascii_flag) == 16);

// SAFETY: `JsStr` exclusively owns its heap buffer (identical ownership semantics to `String`).
unsafe impl Send for JsStr {}
unsafe impl Sync for JsStr {}

const EMPTY_INLINE_REPR: JsStrInlineRepr = JsStrInlineRepr {
    buf: [0u8; JS_STR_INLINE_CAP],
    tag: JS_STR_INLINE_LEN_BASE,
};

impl JsStr {
    pub const EMPTY: Self = Self(JsStrInner {
        inline: EMPTY_INLINE_REPR,
    });

    /// Returns `true` iff `bytes` can be stored inline inside 24 bytes without heap allocation.
    #[inline(always)]
    pub const fn fits_inline(bytes: &[u8]) -> bool {
        let len = bytes.len();
        len <= JS_STR_INLINE_CAP || (len == JS_STR_INLINE_ASCII_CAP && bytes[23] < 0x80)
    }

    #[inline(always)]
    pub fn is_heap(&self) -> bool {
        // SAFETY: `tag` resides at byte offset 23 in all union variants (`0xFF` iff owned heap buffer).
        unsafe { self.0.bytes[23] == JS_STR_HEAP_TAG }
    }

    #[inline(always)]
    pub fn is_slice(&self) -> bool {
        // SAFETY: `tag` resides at byte offset 23 in all union variants (`0xFE` iff zero-copy slice).
        unsafe { self.0.bytes[23] == JS_STR_SLICE_TAG }
    }

    #[inline(always)]
    pub fn is_arena(&self) -> bool {
        // SAFETY: `tag` resides at byte offset 23 in all union variants (`0xFD` iff bump-arena string).
        unsafe { self.0.bytes[23] == JS_STR_ARENA_TAG }
    }

    #[inline(always)]
    pub fn is_inline(&self) -> bool {
        // SAFETY: inline tags are `0x00..=0x7F` (24B ASCII) and `0x80..=0x97` (0..=23B);
        // non-inline tags are `0xFD` (arena), `0xFE` (slice), and `0xFF` (heap).
        unsafe { self.0.bytes[23] < JS_STR_ARENA_TAG }
    }

    /// Returns `Some(owner_sid)` iff this string is a depth-1 zero-copy `0xFE` slice.
    #[inline(always)]
    pub fn slice_owner_sid(&self) -> Option<u32> {
        unsafe {
            if self.0.bytes[23] == JS_STR_SLICE_TAG {
                Some(self.0.slice.owner_sid)
            } else {
                None
            }
        }
    }

    /// Update the raw pointer of a `0xFE` slice after its `0xFD` arena owner promotes to `0xFF` on GC.
    #[inline(always)]
    pub(crate) unsafe fn set_slice_ptr(&mut self, new_ptr: *const u8) {
        debug_assert!(self.is_slice());
        self.0.slice.ptr = new_ptr;
    }

    /// Returns cached ASCII flag (`0` = unknown, `1` = pure ASCII, `2` = non-ASCII) for `0xFF`/`0xFE`/`0xFD`,
    /// or `0` for inline strings.
    #[inline(always)]
    pub(crate) fn ascii_flag_raw(&self) -> u8 {
        unsafe {
            if self.0.bytes[23] >= JS_STR_ARENA_TAG {
                self.0.bytes[16]
            } else {
                0
            }
        }
    }

    #[inline(always)]
    unsafe fn from_arena_raw(ptr: *const u8, len: u32, chunk_idx: u32, ascii_flag: u8) -> Self {
        debug_assert!(ascii_flag == 1 || ascii_flag == 2);
        Self(JsStrInner {
            arena: JsStrArenaRepr {
                ptr,
                len,
                chunk_idx,
                ascii_flag,
                _pad: [0; 6],
                tag: JS_STR_ARENA_TAG,
            },
        })
    }

    /// Promote a surviving `0xFD` arena string in-place to an owned `0xFF` heap `JsStr`
    /// so its backing arena chunk can be reset in O(1) without dangling pointers.
    #[inline]
    pub(crate) fn promote_arena_to_heap(&mut self) {
        debug_assert!(self.is_arena());
        let ascii_flag = unsafe { self.0.arena.ascii_flag };
        let owned = String::from(self.as_str());
        let promoted = Self::steal_heap_string_with_ascii(owned, ascii_flag);
        // SAFETY: `self` is `0xFD` (Drop is a no-op for non-heap tags); replace directly with `0xFF`.
        *self = promoted;
    }

    #[inline(always)]
    unsafe fn from_slice_raw(ptr: *const u8, len: u32, owner_sid: u32, ascii_flag: u8) -> Self {
        debug_assert!((len as usize) >= JS_STR_SLICE_MIN_LEN);
        let flag = if ascii_flag != 0 {
            ascii_flag
        } else if is_ascii_simd(unsafe { std::slice::from_raw_parts(ptr, len as usize) }) {
            1
        } else {
            2
        };
        Self(JsStrInner {
            slice: JsStrSliceRepr {
                ptr,
                len,
                owner_sid,
                ascii_flag: flag,
                _pad: [0; 6],
                tag: JS_STR_SLICE_TAG,
            },
        })
    }

    /// Returns total initialized bytes (`filled_len`) of a `0xFF` heap string buffer.
    #[inline(always)]
    pub(crate) fn heap_filled_len(&self) -> usize {
        debug_assert!(self.is_heap());
        unsafe { u32::from_ne_bytes(self.0.heap.filled_len) as usize }
    }

    /// Returns backing capacity of a `0xFF` heap string buffer.
    #[inline(always)]
    pub(crate) fn heap_cap(&self) -> usize {
        debug_assert!(self.is_heap());
        unsafe { self.0.heap.cap as usize }
    }

    /// Returns `true` iff this `0xFF` heap string was promoted into a prefix-sharing append buffer.
    #[inline(always)]
    pub(crate) fn heap_is_appendable(&self) -> bool {
        debug_assert!(self.is_heap());
        unsafe { self.0.heap.appendable != 0 }
    }

    /// Construct a `0xFF` heap `JsStr` from an owned `String` WITHOUT shrinking spare capacity.
    /// Set `appendable = true` when promoting into a geometric prefix-sharing append buffer.
    #[inline(always)]
    fn from_append_buf(mut s: String, ascii_flag: u8, appendable: bool) -> Self {
        debug_assert!(!Self::fits_inline(s.as_bytes()));
        assert!(s.len() <= u32::MAX as usize, "JS string exceeds 4 GiB limit");
        if s.capacity() > u32::MAX as usize {
            s.shrink_to_fit();
        }
        let resolved_ascii = if ascii_flag != 0 {
            ascii_flag
        } else if is_ascii_simd(s.as_bytes()) {
            1
        } else {
            2
        };
        let len_u32 = s.len() as u32;
        let cap_u32 = s.capacity() as u32;
        let mut s = ManuallyDrop::new(s);
        Self(JsStrInner {
            heap: JsStrHeapRepr {
                ptr: s.as_mut_ptr(),
                len: len_u32,
                cap: cap_u32,
                ascii_flag: resolved_ascii,
                appendable: appendable as u8,
                filled_len: len_u32.to_ne_bytes(),
                _pad1: 0,
                tag: JS_STR_HEAP_TAG,
            },
        })
    }

    /// Heap backing buffer size in bytes (`cap` for `0xFF`, `len` for `0xFD` bump-arena strings,
    /// `0` for 0..=24B inline strings AND `0xFE` zero-copy slices whose backing memory is accounted
    /// on `owner_sid` to avoid double-counting under `max_heap_bytes`).
    #[inline(always)]
    pub fn heap_bytes(&self) -> usize {
        unsafe {
            let tag = self.0.bytes[23];
            if tag == JS_STR_HEAP_TAG {
                self.0.heap.cap as usize
            } else if tag == JS_STR_ARENA_TAG {
                self.0.arena.len as usize
            } else {
                0
            }
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        unsafe {
            let tag = self.0.bytes[23];
            if tag < JS_STR_ARENA_TAG {
                if (tag as i8) >= 0 {
                    24
                } else {
                    (tag & 0x7F) as usize
                }
            } else {
                // `0xFF` (`heap`), `0xFE` (`slice`), and `0xFD` (`arena`) all store `len: u32` at byte offset 8.
                self.0.slice.len as usize
            }
        }
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        // Only `len == 0` has byte 23 == `0x80` (`JS_STR_INLINE_LEN_BASE | 0`).
        // 24B inline strings have `b[23] <= 0x7F`, 1..=23B have `0x81..=0x97`, arena `0xFD`, slice `0xFE`, heap `0xFF`.
        unsafe { self.0.bytes[23] == JS_STR_INLINE_LEN_BASE }
    }

    #[inline(always)]
    pub fn as_bytes(&self) -> &[u8] {
        unsafe {
            let tag = self.0.bytes[23];
            if tag < JS_STR_ARENA_TAG {
                let len = if (tag as i8) >= 0 {
                    24
                } else {
                    (tag & 0x7F) as usize
                };
                std::slice::from_raw_parts(self.0.bytes.as_ptr(), len)
            } else {
                // `0xFF` (`heap`), `0xFE` (`slice`), and `0xFD` (`arena`) all store `(ptr, len)` at byte offsets 0 and 8.
                std::slice::from_raw_parts(self.0.slice.ptr, self.0.slice.len as usize)
            }
        }
    }

    #[inline(always)]
    pub fn as_str(&self) -> &str {
        // SAFETY: Every `JsStr` constructor only accepts valid UTF-8 (`&str`, `String`, `Box<str>`, or char-boundary subslice).
        unsafe { std::str::from_utf8_unchecked(self.as_bytes()) }
    }

    /// Zero-TLS O(1) pure-ASCII check (`&self`, zero `&mut` needed!):
    /// - Inline strings (`0..=24B`): branchless 3-word SWAR mask (4 cycles).
    /// - Heap (`0xFF`), slice (`0xFE`), and arena (`0xFD`) strings: single byte load (`bytes[16] == 1`,
    ///   always populated on construction so `ascii_flag` is strictly `1` or `2`).
    #[inline(always)]
    pub fn is_ascii_fast(&self) -> bool {
        unsafe {
            if self.0.bytes[23] < JS_STR_ARENA_TAG {
                #[cfg(target_endian = "little")]
                {
                    let w = self.0.words;
                    ((w[0] | w[1] | (w[2] & 0x00FF_FFFF_FFFF_FFFF)) & 0x8080_8080_8080_8080) == 0
                }
                #[cfg(not(target_endian = "little"))]
                {
                    self.as_bytes().is_ascii()
                }
            } else {
                debug_assert!(self.0.bytes[16] == 1 || self.0.bytes[16] == 2);
                self.0.bytes[16] == 1
            }
        }
    }

    /// O(1) ASCII check (delegates directly to zero-TLS `is_ascii_fast()`).
    #[inline(always)]
    pub fn is_ascii_cached(&mut self) -> bool {
        self.is_ascii_fast()
    }

    #[inline(always)]
    fn from_str_inline(s: &str) -> Self {
        let len = s.len();
        debug_assert!(Self::fits_inline(s.as_bytes()));
        if len == JS_STR_INLINE_ASCII_CAP {
            let mut bytes = [0u8; 24];
            unsafe {
                std::ptr::copy_nonoverlapping(s.as_ptr(), bytes.as_mut_ptr(), 24);
            }
            Self(JsStrInner { bytes })
        } else {
            let mut inner = JsStrInner { words: [0u64; 3] };
            unsafe {
                if len > 0 {
                    std::ptr::copy_nonoverlapping(s.as_ptr(), inner.bytes.as_mut_ptr(), len);
                }
                inner.bytes[23] = JS_STR_INLINE_LEN_BASE | (len as u8);
            }
            Self(inner)
        }
    }

    #[inline(never)]
    fn from_str_heap(s: &str) -> Self {
        debug_assert!(!Self::fits_inline(s.as_bytes()));
        Self::steal_heap_string(String::from(s))
    }

    #[inline(always)]
    fn steal_heap_string(s: String) -> Self {
        Self::steal_heap_string_with_ascii(s, 0)
    }

    #[inline(always)]
    fn steal_heap_string_with_ascii(mut s: String, ascii_flag: u8) -> Self {
        debug_assert!(!Self::fits_inline(s.as_bytes()));
        assert!(s.len() <= u32::MAX as usize, "JS string exceeds 4 GiB limit");
        let resolved_ascii = if ascii_flag != 0 {
            ascii_flag
        } else if is_ascii_simd(s.as_bytes()) {
            1
        } else {
            2
        };
        if (s.capacity() > 4096 && s.capacity() > s.len().saturating_mul(2))
            || s.capacity() > u32::MAX as usize
        {
            s.shrink_to_fit();
        }
        let len_u32 = s.len() as u32;
        let mut s = ManuallyDrop::new(s);
        Self(JsStrInner {
            heap: JsStrHeapRepr {
                ptr: s.as_mut_ptr(),
                len: len_u32,
                cap: s.capacity() as u32,
                ascii_flag: resolved_ascii,
                appendable: 0,
                filled_len: len_u32.to_ne_bytes(),
                _pad1: 0,
                tag: JS_STR_HEAP_TAG,
            },
        })
    }

    #[inline(always)]
    pub fn from_str_val(s: &str) -> Self {
        if Self::fits_inline(s.as_bytes()) {
            Self::from_str_inline(s)
        } else {
            Self::from_str_heap(s)
        }
    }

    /// Reclaim heap buffer (if any) and reset slot to `JsStr::EMPTY` (`len == 0`) during GC sweep.
    #[inline(always)]
    pub fn clear_for_gc(&mut self) {
        if self.is_heap() {
            unsafe { self.drop_heap() };
        }
        self.0.inline = EMPTY_INLINE_REPR;
    }

    /// Reclaim dead slot to `JsStr::EMPTY` during GC sweep, recycling reusable heap buffers
    /// (`32..=768B`) into `pool` ONLY for size classes demanded by `alloc_str*` (`demand_mask`),
    /// avoiding hoarding dead buffers when a workload only allocates via `alloc_string(String)`.
    ///
    /// Returns `true` iff the swept string had `len <= STR_INTERN_MAX_LEN` (possibly in `str_intern`).
    #[inline(always)]
    pub(crate) fn recycle_for_gc(
        &mut self,
        pool: &mut [Vec<String>; STR_POOL_BUCKETS],
        demand_mask: u8,
    ) -> bool {
        let tag = unsafe { self.0.bytes[23] };
        if tag < JS_STR_ARENA_TAG {
            // Every inline string (`0..=24B`) is <= `STR_INTERN_MAX_LEN` and incurs ZERO `free()`.
            self.0.inline = EMPTY_INLINE_REPR;
            return true;
        }
        if tag == JS_STR_SLICE_TAG || tag == JS_STR_ARENA_TAG {
            // Zero-copy slice (`0xFE`) or bump-arena string (`0xFD`): NEVER individually freed,
            // NEVER interned (`len >= 25 > STR_INTERN_MAX_LEN`), and NEVER dereferenced on sweep!
            self.0.inline = EMPTY_INLINE_REPR;
            return false;
        }
        self.recycle_heap_for_gc(pool, demand_mask)
    }

    #[inline(always)]
    fn recycle_heap_for_gc(
        &mut self,
        pool: &mut [Vec<String>; STR_POOL_BUCKETS],
        demand_mask: u8,
    ) -> bool {
        unsafe {
            let h = self.0.heap;
            debug_assert_eq!(h.tag, JS_STR_HEAP_TAG);
            debug_assert!(h.cap > 0);
            let internable = (h.len as usize) <= STR_INTERN_MAX_LEN;
            self.0.inline = EMPTY_INLINE_REPR;
            let cap = h.cap as usize;
            // SAFETY: `h.ptr` and `cap` came from a valid `String`; `len = 0` is valid UTF-8.
            let buf = String::from_raw_parts(h.ptr, 0, cap);
            if demand_mask != 0 {
                if let Some(b) = str_pool_bucket_for_cap(cap) {
                    if (demand_mask & (1u8 << b)) != 0 {
                        let bucket = &mut pool[b];
                        if bucket.len() < STR_POOL_LIMITS[b] {
                            bucket.push(buf);
                            return internable;
                        }
                    }
                }
            }
            drop(buf);
            internable
        }
    }

    #[inline(always)]
    fn from_str_heap_pooled(
        pool: &mut [Vec<String>; STR_POOL_BUCKETS],
        demand_mask: &mut u8,
        s: &str,
    ) -> Self {
        Self::from_str_heap_pooled_with_ascii(pool, demand_mask, s, 0)
    }

    #[inline]
    fn from_str_heap_pooled_with_ascii(
        pool: &mut [Vec<String>; STR_POOL_BUCKETS],
        demand_mask: &mut u8,
        s: &str,
        ascii_flag: u8,
    ) -> Self {
        debug_assert!(!Self::fits_inline(s.as_bytes()));
        let len = s.len();
        if let Some(b) = str_pool_bucket_for_len(len) {
            *demand_mask |= 1u8 << b;
            let mut buf = match pool[b].pop() {
                Some(mut recycled) => {
                    debug_assert!(recycled.capacity() >= len);
                    recycled.clear();
                    recycled
                }
                None => String::with_capacity(STR_POOL_CAPS[b]),
            };
            unsafe {
                let v = buf.as_mut_vec();
                std::ptr::copy_nonoverlapping(s.as_ptr(), v.as_mut_ptr(), len);
                v.set_len(len);
            }
            Self::steal_heap_string_with_ascii(buf, ascii_flag)
        } else {
            Self::steal_heap_string_with_ascii(String::from(s), ascii_flag)
        }
    }

    #[inline(always)]
    fn from_str_val_pooled(
        pool: &mut [Vec<String>; STR_POOL_BUCKETS],
        demand_mask: &mut u8,
        s: &str,
    ) -> Self {
        if Self::fits_inline(s.as_bytes()) {
            Self::from_str_inline(s)
        } else {
            Self::from_str_heap_pooled(pool, demand_mask, s)
        }
    }

    #[cold]
    #[inline(never)]
    unsafe fn drop_heap(&mut self) {
        unsafe {
            let h = self.0.heap;
            debug_assert_eq!(h.tag, JS_STR_HEAP_TAG);
            debug_assert!(h.cap > 0);
            drop(String::from_raw_parts(h.ptr, h.len as usize, h.cap as usize));
        }
    }
}

impl Drop for JsStr {
    #[inline(always)]
    fn drop(&mut self) {
        if self.is_heap() {
            unsafe { self.drop_heap() };
        }
    }
}

impl Default for JsStr {
    #[inline(always)]
    fn default() -> Self {
        Self::EMPTY
    }
}

impl Clone for JsStr {
    #[inline(always)]
    fn clone(&self) -> Self {
        if self.is_inline() {
            // Inline: 24-byte bitwise copy, ZERO malloc!
            Self(JsStrInner {
                words: unsafe { self.0.words },
            })
        } else {
            // Both `0xFF` (heap) and `0xFE` (slice) materialize an owned `0xFF` `JsStr`
            // so cloned values outside `Heap` never dangle!
            Self::from_str_heap(self.as_str())
        }
    }
}

impl Deref for JsStr {
    type Target = str;

    #[inline(always)]
    fn deref(&self) -> &str {
        self.as_str()
    }
}

impl AsRef<str> for JsStr {
    #[inline(always)]
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl AsRef<[u8]> for JsStr {
    #[inline(always)]
    fn as_ref(&self) -> &[u8] {
        self.as_bytes()
    }
}

impl Borrow<str> for JsStr {
    #[inline(always)]
    fn borrow(&self) -> &str {
        self.as_str()
    }
}

impl PartialEq for JsStr {
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        unsafe {
            let t1 = self.0.bytes[23];
            let t2 = other.0.bytes[23];
            if t1.min(t2) < JS_STR_ARENA_TAG {
                // At least one side is inline (`0x00..=0x7F` for 24B ASCII-ending or `0x80..=0x97` for 0..=23B).
                // Because `fits_inline` is deterministic and `0xFD`/`0xFE`/`0xFF` are disjoint from inline tags,
                // 3-word register equality is exact whenever either side is inline.
                let a = self.0.words;
                let b = other.0.words;
                ((a[0] ^ b[0]) | (a[1] ^ b[1]) | (a[2] ^ b[2])) == 0
            } else {
                // Both sides are non-inline (`0xFF` heap, `0xFE` slice, or `0xFD` arena): `(ptr, len)` live at offsets 0 and 8.
                let s1 = self.0.slice;
                let s2 = other.0.slice;
                s1.len == s2.len
                    && std::slice::from_raw_parts(s1.ptr, s1.len as usize)
                        == std::slice::from_raw_parts(s2.ptr, s2.len as usize)
            }
        }
    }
}

impl Eq for JsStr {}

impl PartialEq<str> for JsStr {
    #[inline(always)]
    fn eq(&self, other: &str) -> bool {
        self.as_str() == other
    }
}

impl PartialEq<&str> for JsStr {
    #[inline(always)]
    fn eq(&self, other: &&str) -> bool {
        self.as_str() == *other
    }
}

impl PartialEq<String> for JsStr {
    #[inline(always)]
    fn eq(&self, other: &String) -> bool {
        self.as_str() == other.as_str()
    }
}

impl PartialOrd for JsStr {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for JsStr {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.as_str().cmp(other.as_str())
    }
}

impl Hash for JsStr {
    #[inline(always)]
    fn hash<H: Hasher>(&self, state: &mut H) {
        // Must match `str::hash` byte-for-byte to uphold `Borrow<str>` contract in `FxHashMap`.
        self.as_str().hash(state);
    }
}

impl From<&str> for JsStr {
    #[inline(always)]
    fn from(s: &str) -> Self {
        Self::from_str_val(s)
    }
}

impl From<String> for JsStr {
    #[inline(always)]
    fn from(s: String) -> Self {
        if Self::fits_inline(s.as_bytes()) {
            Self::from_str_inline(s.as_str())
        } else {
            Self::steal_heap_string(s)
        }
    }
}

impl From<Box<str>> for JsStr {
    #[inline(always)]
    fn from(b: Box<str>) -> Self {
        if Self::fits_inline(b.as_bytes()) {
            Self::from_str_inline(&b)
        } else {
            Self::steal_heap_string(String::from(b))
        }
    }
}

impl fmt::Debug for JsStr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.as_str(), f)
    }
}

impl fmt::Display for JsStr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self.as_str(), f)
    }
}

/// Move-stable raw backing chunk for [`StringBumpArena`] (`0xFD` `JsStrArenaRepr`).
/// Uninitialized capacity avoids zero-filling 2 MiB upfront; moving this struct inside
/// `Vec<StringArenaChunk>` never invalidates pointers handed out from `self.ptr`.
pub(crate) struct StringArenaChunk {
    ptr: *mut u8,
    cap: usize,
    used: usize,
}

// SAFETY: `StringArenaChunk` exclusively owns its heap buffer; `JsStr` references never outlive `Heap`.
unsafe impl Send for StringArenaChunk {}
unsafe impl Sync for StringArenaChunk {}

impl StringArenaChunk {
    fn try_new(cap: usize) -> Option<Self> {
        let mut v: Vec<u8> = Vec::new();
        if v.try_reserve_exact(cap).is_err() {
            return None;
        }
        let actual_cap = v.capacity();
        let mut v = ManuallyDrop::new(v);
        Some(Self {
            ptr: v.as_mut_ptr(),
            cap: actual_cap,
            used: 0,
        })
    }
}

impl Drop for StringArenaChunk {
    fn drop(&mut self) {
        if self.cap > 0 {
            unsafe {
                drop(Vec::from_raw_parts(self.ptr, 0, self.cap));
            }
        }
    }
}

/// Bump-pointer string nursery (`0xFD` `JsStrArenaRepr`) closing the `25..=512B` `malloc`/`free` churn.
///
/// - Zero startup bytes (`chunks` starts empty on `Heap::new()` / `BaseRuntimeImage`).
/// - Geometric chunk sizing: `64 KiB -> 256 KiB -> 1 MiB -> 2 MiB` (capped under tight `max_heap_bytes`).
/// - On every GC (Minor or Major), surviving `0xFD` strings promote in-place to owned `0xFF` `JsStr`s
///   (and any live `0xFE` slices pointing into them are re-pointed), then all chunks reset in O(1)
///   with ZERO per-string `free()`!
pub(crate) struct StringBumpArena {
    chunks: Vec<StringArenaChunk>,
    active_idx: usize,
    pub(crate) alloc_count: usize,
    pub(crate) total_bytes_used: usize,
    pub(crate) min_sid: usize,
    pub(crate) max_sid: usize,
}

impl Default for StringBumpArena {
    #[inline]
    fn default() -> Self {
        Self {
            chunks: Vec::new(),
            active_idx: 0,
            alloc_count: 0,
            total_bytes_used: 0,
            min_sid: usize::MAX,
            max_sid: 0,
        }
    }
}

impl StringBumpArena {
    #[inline(always)]
    fn chunk_cap_limit(max_heap_bytes: usize) -> usize {
        if max_heap_bytes != 0 {
            (max_heap_bytes / 8).clamp(4096, 256 * 1024)
        } else {
            2 * 1024 * 1024
        }
    }

    #[inline(always)]
    pub(crate) fn record_sid(&mut self, sid: usize) {
        if sid < self.min_sid {
            self.min_sid = sid;
        }
        if sid > self.max_sid {
            self.max_sid = sid;
        }
    }

    #[inline(always)]
    fn reserve_raw(&mut self, len: usize, max_heap_bytes: usize) -> Option<(*mut u8, u32)> {
        let cap_limit = Self::chunk_cap_limit(max_heap_bytes);
        if len == 0 || len > cap_limit {
            return None;
        }
        // Fast path: bump inside active chunk (3 instructions!)
        if self.active_idx < self.chunks.len() {
            let c = unsafe { self.chunks.get_unchecked_mut(self.active_idx) };
            if c.cap - c.used >= len {
                let dst = unsafe { c.ptr.add(c.used) };
                c.used += len;
                self.alloc_count += 1;
                self.total_bytes_used += len;
                return Some((dst, self.active_idx as u32));
            }
        }
        self.reserve_raw_cold(len, cap_limit)
    }

    #[cold]
    #[inline(never)]
    fn reserve_raw_cold(&mut self, len: usize, cap_limit: usize) -> Option<(*mut u8, u32)> {
        // Check if a subsequent pre-allocated chunk already has space
        while self.active_idx + 1 < self.chunks.len() {
            self.active_idx += 1;
            let c = &mut self.chunks[self.active_idx];
            if c.cap - c.used >= len {
                let dst = unsafe { c.ptr.add(c.used) };
                c.used += len;
                self.alloc_count += 1;
                self.total_bytes_used += len;
                return Some((dst, self.active_idx as u32));
            }
        }
        let geom = match self.chunks.len() {
            0 => 65_536,
            1 => 262_144,
            2 => 1_048_576,
            _ => 2 * 1024 * 1024,
        };
        let chunk_cap = geom.min(cap_limit).max(len.next_power_of_two().min(cap_limit)).max(len);
        let mut chunk = StringArenaChunk::try_new(chunk_cap)?;
        let dst = chunk.ptr;
        chunk.used = len;
        let idx = self.chunks.len();
        self.chunks.push(chunk);
        self.active_idx = idx;
        self.alloc_count += 1;
        self.total_bytes_used += len;
        Some((dst, idx as u32))
    }

    #[inline(always)]
    pub(crate) fn alloc_bytes(&mut self, bytes: &[u8], max_heap_bytes: usize) -> Option<(*const u8, u32)> {
        let (dst, idx) = self.reserve_raw(bytes.len(), max_heap_bytes)?;
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
        }
        Some((dst as *const u8, idx))
    }

    #[inline(always)]
    pub(crate) fn alloc_2part_bytes(
        &mut self,
        a: &[u8],
        b: &[u8],
        max_heap_bytes: usize,
    ) -> Option<(*const u8, u32)> {
        let total = a.len().checked_add(b.len())?;
        let (dst, idx) = self.reserve_raw(total, max_heap_bytes)?;
        unsafe {
            std::ptr::copy_nonoverlapping(a.as_ptr(), dst, a.len());
            std::ptr::copy_nonoverlapping(b.as_ptr(), dst.add(a.len()), b.len());
        }
        Some((dst as *const u8, idx))
    }

    #[inline(always)]
    pub(crate) fn alloc_3part_bytes(
        &mut self,
        a: &[u8],
        b: &[u8],
        c: &[u8],
        max_heap_bytes: usize,
    ) -> Option<(*const u8, u32)> {
        let total = a.len().checked_add(b.len())?.checked_add(c.len())?;
        let (dst, idx) = self.reserve_raw(total, max_heap_bytes)?;
        unsafe {
            std::ptr::copy_nonoverlapping(a.as_ptr(), dst, a.len());
            std::ptr::copy_nonoverlapping(b.as_ptr(), dst.add(a.len()), b.len());
            std::ptr::copy_nonoverlapping(c.as_ptr(), dst.add(a.len() + b.len()), c.len());
        }
        Some((dst as *const u8, idx))
    }

    /// Reset all arena chunks in O(1) after GC promoted surviving `0xFD` strings to `0xFF`.
    /// Drops all chunks under OOM pressure, or retains at most 1 warm chunk `<= 64 KiB` so
    /// multi-isolate fleets never pin 256 KiB..2 MiB spike chunks per idle VM.
    #[inline]
    pub(crate) fn reset_after_gc(&mut self, drop_all: bool) {
        const MAX_RETAINED_WARM_CHUNK_CAP: usize = 64 * 1024;
        if drop_all {
            self.chunks.clear();
        } else if !self.chunks.is_empty() {
            let keep = self
                .chunks
                .iter()
                .rposition(|c| c.cap <= MAX_RETAINED_WARM_CHUNK_CAP);
            if let Some(idx) = keep {
                let warm = self.chunks.swap_remove(idx);
                self.chunks.clear();
                self.chunks.push(warm);
            } else {
                self.chunks.clear();
            }
        }
        for c in &mut self.chunks {
            c.used = 0;
        }
        self.active_idx = 0;
        self.alloc_count = 0;
        self.total_bytes_used = 0;
        self.min_sid = usize::MAX;
        self.max_sid = 0;
    }

    /// Total backing capacity currently held by arena chunks (for diagnostics/tests).
    #[inline]
    pub(crate) fn capacity_bytes(&self) -> usize {
        self.chunks.iter().map(|c| c.cap).sum()
    }
}
pub const NO_EXTRA: u32 = u32::MAX;
pub const NO_OVERFLOW: u32 = u32::MAX;
/// Permanently reserved immutable Copy-on-Write empty array index in `Heap::arrays` & `Heap::array_headers`.
pub const EMPTY_ARRAY_HEADER_ID: u32 = 0;
/// `JsObject.flags` bit 0: object is used as a prototype (mutations bump `Vm::proto_epoch`).
pub const FLAG_IS_PROTO: u8 = 1 << 0;
/// `JsObject.flags` bit 1: mark bit used by the arena mark-sweep GC.
pub const FLAG_GC_MARK: u8 = 1 << 1;
/// `JsObject.flags` bit 2: slot is currently on the GC free list.
pub const FLAG_GC_FREE: u8 = 1 << 2;
/// `JsObject.flags` bit 3: object is non-extensible (`Object.preventExtensions`).
pub const FLAG_NON_EXTENSIBLE: u8 = 1 << 3;
/// `JsObject.flags` bit 4: object is sealed (`Object.seal`).
pub const FLAG_SEALED: u8 = 1 << 4;
/// `JsObject.flags` bit 5: object is frozen (`Object.freeze`).
pub const FLAG_FROZEN: u8 = 1 << 5;
/// `JsObject.flags` bit 6: object is a function `arguments` object (iterable fallback when `Symbol.iterator` is absent).
pub const FLAG_ARGUMENTS: u8 = 1 << 6;
/// `JsObject.flags` bit 7: object has non-default property descriptor metadata in `\x01store:pmeta`.
pub const FLAG_HAS_OWN_META: u8 = 1 << 7;
/// Maximum dense backing `Vec<Value>` length (~32 MB). Indices `>= MAX_DENSE_ARRAY_LEN`
/// (up to `u32::MAX - 1`) are stored sparsely as own properties + `array_sparse_lengths`.
pub const MAX_DENSE_ARRAY_LEN: usize = 4_194_304;

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObjKind {
    Plain = 0,
    Array = 1,
    Closure = 2,
    NativeFn = 3,
    BoundFn = 4,
    Map = 5,
    Set = 6,
    Date = 7,
    RegExp = 8,
    Error = 9,
    Promise = 10,
    Iterator = 11,
    Generator = 12,
    ArrayBuffer = 13,
    TypedArray = 14,
    DataView = 15,
    Proxy = 16,
    WeakMap = 17,
    WeakSet = 18,
    WeakRef = 19,
    ModuleNamespace = 20,
}

/// Cache-line-aligned (64-byte) JS Object.
///
/// Layout (guaranteed by `#[repr(C)]` for direct Cranelift JIT inline loads):
/// - offset  0: `shape: u32`
/// - offset  4: `kind: ObjKind (u8)`, `flags: u8`, `slot_len: u16`
/// - offset  8: `extra: u32` (handle into side table for Array/Closure/Map/etc.)
/// - offset 12: `overflow: u32` (`u32::MAX` when <= 6 properties)
/// - offset 16: `inline_slots: [Value; 6]` (48 bytes)
#[repr(C)]
#[derive(Clone, Copy)]
pub struct JsObject {
    pub shape: ShapeId,
    pub kind: ObjKind,
    pub flags: u8,
    pub slot_len: u16,
    pub extra: u32,
    pub overflow: u32,
    pub inline_slots: [Value; INLINE_SLOTS],
}

const _: () = assert!(std::mem::size_of::<JsObject>() == 64);
const _: () = assert!(std::mem::offset_of!(JsObject, flags) == 5);
const _: () = assert!(!std::mem::needs_drop::<JsObject>());

/// Default 8-word template for [`PackedObjects`]:
/// word 0 = 0 (`shape=0, kind=Plain, flags=0, slot_len=0`),
/// word 1 = `u64::MAX` (`extra=NO_EXTRA, overflow=u32::MAX` — matches 99% of Plain objects),
/// words 2..8 = `Value::UNDEFINED` (exact value initialized by `JsObject::new` for all unused inline slots).
const PACKED_OBJ_DEFAULT_WORDS: [u64; 8] = [
    0,
    u64::MAX,
    Value::UNDEFINED.bits(),
    Value::UNDEFINED.bits(),
    Value::UNDEFINED.bits(),
    Value::UNDEFINED.bits(),
    Value::UNDEFINED.bits(),
    Value::UNDEFINED.bits(),
];

/// Zero-dependency, 100% bit-exact lossless bitmask-packed snapshot of `JsObject`s for
/// [`RequestCheckpoint`]. Elides repeated `Value::EMPTY` inline slots and `NO_EXTRA`/`NO_OVERFLOW`
/// words (~3–5× smaller than raw `Box<[JsObject]>`, unpacking at multi-GB/s via `tzcnt`/`blsr`).
#[derive(Clone)]
pub struct PackedObjects {
    masks: Box<[u8]>,
    words: Box<[u64]>,
}

impl PackedObjects {
    pub fn pack(objs: &[JsObject]) -> Self {
        let mut masks = Vec::with_capacity(objs.len());
        let mut words = Vec::with_capacity(objs.len() * 2);
        for obj in objs {
            // SAFETY: `JsObject` is `#[repr(C)]`, 64 bytes, `!needs_drop`, and every field is
            // initialized POD (`ShapeId`, `ObjKind(u8)`, `u8`, `u16`, `u32`, `u32`, `[Value; 6]`).
            let raw: [u64; 8] = unsafe { std::mem::transmute_copy(obj) };
            let mut mask = 0u8;
            for k in 0..8usize {
                if raw[k] != PACKED_OBJ_DEFAULT_WORDS[k] {
                    mask |= 1u8 << k;
                    words.push(raw[k]);
                }
            }
            masks.push(mask);
        }
        Self {
            masks: masks.into_boxed_slice(),
            words: words.into_boxed_slice(),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.masks.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.masks.is_empty()
    }

    #[inline]
    pub fn approx_bytes(&self) -> usize {
        self.masks.len() + self.words.len() * std::mem::size_of::<u64>()
    }

    #[inline]
    pub fn unpack_into_slice(&self, dst: &mut [JsObject]) {
        debug_assert_eq!(dst.len(), self.masks.len());
        let words = &self.words;
        let mut wi = 0usize;
        for (slot, &mask) in dst.iter_mut().zip(self.masks.iter()) {
            let mut w = PACKED_OBJ_DEFAULT_WORDS;
            let mut m = mask;
            while m != 0 {
                let k = m.trailing_zeros() as usize;
                // SAFETY: `pack()` pushed exactly `mask.count_ones()` words per object in order.
                w[k] = unsafe { *words.get_unchecked(wi) };
                wi += 1;
                m &= m - 1;
            }
            // SAFETY: `w` reproduces the exact 64 bytes captured from a valid `JsObject`.
            *slot = unsafe { std::mem::transmute::<[u64; 8], JsObject>(w) };
        }
    }

    pub fn unpack_to_vec(&self) -> Vec<JsObject> {
        let mut out = vec![
            JsObject {
                shape: 0,
                kind: ObjKind::Plain,
                flags: 0,
                slot_len: 0,
                extra: NO_EXTRA,
                overflow: u32::MAX,
                inline_slots: [Value::EMPTY; INLINE_SLOTS],
            };
            self.masks.len()
        ];
        self.unpack_into_slice(&mut out);
        out
    }
}

/// Default fixed virtual reservation for [`ObjectsArena`]: 4,194,304 `JsObject`s (`256 MiB` VA,
/// `0 B` physical RSS until touched thanks to `MAP_ANONYMOUS | MAP_NORESERVE` demand paging).
pub const OBJECTS_ARENA_FIXED_CAP: usize = 4_194_304;

#[cfg(all(unix, target_pointer_width = "64"))]
mod os_mmap {
    use std::ffi::c_void;

    pub(super) const PROT_READ: i32 = 1;
    pub(super) const PROT_WRITE: i32 = 2;
    pub(super) const MAP_PRIVATE: i32 = 0x02;

    #[cfg(target_os = "macos")]
    pub(super) const MAP_ANONYMOUS: i32 = 0x1000;
    #[cfg(not(target_os = "macos"))]
    pub(super) const MAP_ANONYMOUS: i32 = 0x20;

    #[cfg(target_os = "macos")]
    pub(super) const MAP_NORESERVE: i32 = 0x0040;
    #[cfg(any(target_os = "linux", target_os = "android"))]
    pub(super) const MAP_NORESERVE: i32 = 0x4000;
    #[cfg(not(any(target_os = "linux", target_os = "android", target_os = "macos")))]
    pub(super) const MAP_NORESERVE: i32 = 0;

    #[cfg(target_os = "macos")]
    pub(super) const MADV_RECLAIM: i32 = 5; // MADV_FREE
    #[cfg(not(target_os = "macos"))]
    pub(super) const MADV_RECLAIM: i32 = 4; // MADV_DONTNEED
    #[cfg(target_os = "linux")]
    pub(super) const MADV_NOHUGEPAGE: i32 = 15;

    pub(super) const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

    unsafe extern "C" {
        pub(super) fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: isize,
        ) -> *mut c_void;
        pub(super) fn munmap(addr: *mut c_void, length: usize) -> i32;
        pub(super) fn madvise(addr: *mut c_void, length: usize, advice: i32) -> i32;
    }
}

/// Contiguous `JsObject` arena backed on 64-bit Unix by a fixed `mmap` virtual reservation
/// (`OBJECTS_ARENA_FIXED_CAP` = 4,194,304 objects = 256 MiB VA, 0 B physical RSS until touched)
/// so `as_ptr()` stays completely invariant during normal execution.
///
/// Falls back seamlessly to a standard heap `Vec<JsObject>` if running on non-64-bit-Unix,
/// if `mmap` fails (e.g. strict `RLIMIT_AS`), or if `len` ever exceeds the fixed reservation
/// (migrating existing elements into `Vec`, unmapping the fixed VA region, and flipping
/// `is_fixed_mmap()` to `false`).
pub struct ObjectsArena {
    ptr: *mut JsObject,
    len: usize,
    cap: usize,
    high_water_len: usize,
    is_mmap: bool,
}

// SAFETY: `ObjectsArena` exclusively owns its backing memory and `JsObject: Copy + Send + Sync`.
unsafe impl Send for ObjectsArena {}
unsafe impl Sync for ObjectsArena {}

impl ObjectsArena {
    /// Create a new arena backed by the default 4M-object (`256 MiB` VA) fixed `mmap` reservation.
    #[inline]
    pub fn new() -> Self {
        Self::with_fixed_cap(OBJECTS_ARENA_FIXED_CAP)
    }

    /// Create a new arena with a custom fixed `mmap` reservation of `fixed_cap` objects
    /// (falling back seamlessly to `Vec<JsObject>` if `fixed_cap == 0`, on non-64-bit-Unix,
    /// or if `mmap` fails).
    pub fn with_fixed_cap(fixed_cap: usize) -> Self {
        if fixed_cap == 0 {
            return Self::from_vec(Vec::new());
        }
        #[cfg(all(unix, target_pointer_width = "64"))]
        {
            if let Some(bytes) = fixed_cap.checked_mul(std::mem::size_of::<JsObject>()) {
                let raw = unsafe {
                    os_mmap::mmap(
                        std::ptr::null_mut(),
                        bytes,
                        os_mmap::PROT_READ | os_mmap::PROT_WRITE,
                        os_mmap::MAP_PRIVATE | os_mmap::MAP_ANONYMOUS | os_mmap::MAP_NORESERVE,
                        -1,
                        0,
                    )
                };
                if raw != os_mmap::MAP_FAILED
                    && !raw.is_null()
                    && (raw as usize).is_multiple_of(std::mem::align_of::<JsObject>())
                {
                    #[cfg(target_os = "linux")]
                    unsafe {
                        // Prevent Linux THP=always from rounding small VM object arenas
                        // up to 2 MiB huge-page multiples across pooled VMs, and allow
                        // exact 4 KiB MADV_DONTNEED reclamation.
                        let _ = os_mmap::madvise(raw, bytes, os_mmap::MADV_NOHUGEPAGE);
                    }
                    return Self {
                        ptr: raw as *mut JsObject,
                        len: 0,
                        cap: fixed_cap,
                        high_water_len: 0,
                        is_mmap: true,
                    };
                }
            }
        }
        Self::from_vec(Vec::with_capacity(fixed_cap.min(1536)))
    }

    /// Construct an arena backed directly by an existing `Vec<JsObject>` (non-mmap fallback mode).
    #[inline]
    pub fn from_vec(v: Vec<JsObject>) -> Self {
        let mut v = ManuallyDrop::new(v);
        Self {
            ptr: v.as_mut_ptr(),
            len: v.len(),
            cap: v.capacity(),
            high_water_len: v.len(),
            is_mmap: false,
        }
    }

    /// Construct a live fixed-`mmap` arena initialized by copying `src` (falls back to `Vec` if
    /// `src.len() > OBJECTS_ARENA_FIXED_CAP` or `mmap` fails).
    #[inline]
    pub fn from_slice(src: &[JsObject]) -> Self {
        if src.len() > OBJECTS_ARENA_FIXED_CAP {
            return Self::from_vec(src.to_vec());
        }
        let mut arena = Self::new();
        arena.extend_from_slice(src);
        arena
    }

    /// Alias for [`Self::from_slice`] used when hydrating a live `Heap` from a snapshot slice/`Vec`.
    #[inline]
    pub fn clone_from_slice_or_vec(src: &[JsObject]) -> Self {
        Self::from_slice(src)
    }

    /// Restore the arena contents in-place from `src`, preserving the fixed `mmap` base pointer
    /// whenever `src.len() <= self.capacity()`.
    #[inline]
    pub fn reset_from_slice(&mut self, src: &[JsObject]) {
        if self.len > self.high_water_len {
            self.high_water_len = self.len;
        }
        if src.len() > self.cap {
            self.len = 0;
            self.reserve(src.len());
        }
        if !src.is_empty() {
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), self.ptr, src.len());
            }
        }
        self.len = src.len();
    }

    /// Restore the arena contents in-place from a compact bitmask-packed [`PackedObjects`]
    /// snapshot, preserving the fixed `mmap` base pointer whenever `packed.len() <= self.capacity()`.
    #[inline]
    pub fn reset_from_packed(&mut self, packed: &PackedObjects) {
        if self.len > self.high_water_len {
            self.high_water_len = self.len;
        }
        let n = packed.len();
        if n > self.cap {
            self.len = 0;
            self.reserve(n);
        }
        if n > 0 {
            let dst = unsafe { std::slice::from_raw_parts_mut(self.ptr, n) };
            packed.unpack_into_slice(dst);
        }
        self.len = n;
    }

    /// Tightly return unused physical pages strictly past `self.len` (rounded up to 4 KiB)
    /// back to the OS via `madvise(MADV_DONTNEED)`. Called once at `capture_request_checkpoint`
    /// right after post-import GC so transient module-loading objects never linger in RSS.
    pub fn release_tail_pages_tight(&mut self) -> usize {
        if self.len > self.high_water_len {
            self.high_water_len = self.len;
        }
        if !self.is_mmap {
            return 0;
        }
        #[cfg(all(unix, target_pointer_width = "64"))]
        {
            let obj_sz = std::mem::size_of::<JsObject>();
            let page = 4096usize;
            let keep_objs = self.len.min(self.cap);
            let high = self.high_water_len.min(self.cap);
            let start_off = ((keep_objs * obj_sz) + (page - 1)) & !(page - 1);
            let end_off = (((high * obj_sz) + (page - 1)) & !(page - 1)).min(self.cap * obj_sz);
            if end_off > start_off {
                let reclaim_bytes = end_off - start_off;
                unsafe {
                    let _ = os_mmap::madvise(
                        (self.ptr as *mut u8).add(start_off) as *mut std::ffi::c_void,
                        reclaim_bytes,
                        os_mmap::MADV_RECLAIM,
                    );
                }
                self.high_water_len = start_off / obj_sz;
                return reclaim_bytes;
            }
        }
        0
    }

    /// Return unused physical pages above `self.len` (+ 64 KiB warm headroom) back to the OS via
    /// `madvise(MADV_DONTNEED)` while keeping the fixed `mmap` virtual base pointer 100% invariant.
    /// In `Vec` fallback mode, shrinks severely bloated backing capacity with 2× hysteresis.
    /// Returns the number of bytes advised/reclaimed (`0` for normal requests with no spike).
    pub fn release_unused_pages(&mut self) -> usize {
        if self.len > self.high_water_len {
            self.high_water_len = self.len;
        }
        if self.is_mmap {
            #[cfg(all(unix, target_pointer_width = "64"))]
            {
                const KEEP_HEADROOM_OBJS: usize = 1024; // 64 KiB warm headroom
                const MIN_RECLAIM_OBJS: usize = 4096; // 256 KiB minimum growth -> tight multi-VM RSS without tiny-req shootdowns
                let keep_objs = self.len.saturating_add(KEEP_HEADROOM_OBJS).min(self.cap);
                let high = self.high_water_len.min(self.cap);
                if high > keep_objs.saturating_add(MIN_RECLAIM_OBJS) {
                    let obj_sz = std::mem::size_of::<JsObject>();
                    let page = 4096usize;
                    let start_off = ((keep_objs * obj_sz) + (page - 1)) & !(page - 1);
                    let end_off = (((high * obj_sz) + (page - 1)) & !(page - 1))
                        .min(self.cap * obj_sz);
                    if end_off > start_off {
                        let reclaim_bytes = end_off - start_off;
                        unsafe {
                            let _ = os_mmap::madvise(
                                (self.ptr as *mut u8).add(start_off) as *mut std::ffi::c_void,
                                reclaim_bytes,
                                os_mmap::MADV_RECLAIM,
                            );
                        }
                        self.high_water_len = start_off / obj_sz;
                        return reclaim_bytes;
                    }
                }
            }
            return 0;
        }
        // Non-mmap Vec fallback: shrink if capacity spiked > 4× above active watermark
        let target = (self.len.saturating_mul(2)).max(4096);
        if self.cap > target.saturating_mul(2) {
            let old_cap = self.cap;
            let old_ptr = self.ptr;
            let old_len = self.len;
            self.ptr = std::ptr::NonNull::dangling().as_ptr();
            self.len = 0;
            self.cap = 0;
            let mut v = unsafe { Vec::from_raw_parts(old_ptr, old_len, old_cap) };
            v.shrink_to(target);
            let new_cap = v.capacity();
            let mut v = ManuallyDrop::new(v);
            self.ptr = v.as_mut_ptr();
            self.len = v.len();
            self.cap = new_cap;
            self.high_water_len = self.len;
            return old_cap.saturating_sub(new_cap) * std::mem::size_of::<JsObject>();
        }
        0
    }

    /// Returns `true` iff this arena is currently backed by a fixed virtual `mmap` reservation
    /// whose base pointer will not move while `len <= capacity`.
    #[inline(always)]
    pub fn is_fixed_mmap(&self) -> bool {
        self.is_mmap
    }

    #[inline(always)]
    pub fn as_ptr(&self) -> *const JsObject {
        self.ptr as *const JsObject
    }

    #[inline(always)]
    pub fn as_mut_ptr(&mut self) -> *mut JsObject {
        self.ptr
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[JsObject] {
        // SAFETY: `self.ptr` is always valid for `self.len` initialized `JsObject`s.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline(always)]
    pub fn as_mut_slice(&mut self) -> &mut [JsObject] {
        // SAFETY: `self.ptr` is always valid for `self.len` initialized `JsObject`s.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    pub fn capacity(&self) -> usize {
        self.cap
    }

    /// Highest `len` ever reached since the last `release_unused_pages` / reset.
    /// Pages at indices `>= high_water_len()` in a fixed `mmap` arena are guaranteed OS-zeroed.
    #[inline(always)]
    pub fn high_water_len(&self) -> usize {
        self.high_water_len.max(self.len)
    }

    /// # Safety
    /// Caller must ensure `new_len <= self.capacity()` and all elements `0..new_len` are initialized.
    #[inline(always)]
    pub unsafe fn set_len(&mut self, new_len: usize) {
        debug_assert!(new_len <= self.cap);
        if new_len > self.high_water_len {
            self.high_water_len = new_len;
        }
        self.len = new_len;
    }

    #[inline(always)]
    pub fn push(&mut self, obj: JsObject) {
        if self.len == self.cap {
            self.grow_to_vec(self.len.checked_add(1).expect("ObjectsArena capacity overflow"));
        }
        unsafe {
            std::ptr::write(self.ptr.add(self.len), obj);
        }
        self.len += 1;
    }

    #[inline(always)]
    pub fn pop(&mut self) -> Option<JsObject> {
        if self.len == 0 {
            None
        } else {
            self.len -= 1;
            Some(unsafe { std::ptr::read(self.ptr.add(self.len)) })
        }
    }

    #[inline(always)]
    pub fn reserve(&mut self, additional: usize) {
        let needed = self
            .len
            .checked_add(additional)
            .expect("ObjectsArena capacity overflow");
        if needed <= self.cap {
            return;
        }
        self.grow_to_vec(needed);
    }

    #[inline(always)]
    pub fn truncate(&mut self, new_len: usize) {
        if new_len < self.len {
            if self.len > self.high_water_len {
                self.high_water_len = self.len;
            }
            self.len = new_len;
        }
    }

    #[inline(always)]
    pub fn clear(&mut self) {
        if self.len > self.high_water_len {
            self.high_water_len = self.len;
        }
        self.len = 0;
    }

    #[inline]
    pub fn extend_from_slice(&mut self, src: &[JsObject]) {
        if src.is_empty() {
            return;
        }
        self.reserve(src.len());
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), self.ptr.add(self.len), src.len());
        }
        self.len += src.len();
    }

    #[inline]
    pub fn copy_from_slice(&mut self, src: &[JsObject]) {
        self.as_mut_slice().copy_from_slice(src);
    }

    #[inline]
    pub fn to_vec(&self) -> Vec<JsObject> {
        self.as_slice().to_vec()
    }

    #[cold]
    #[inline(never)]
    fn grow_to_vec(&mut self, min_cap: usize) {
        if self.is_mmap {
            let new_cap = min_cap.max(self.cap.saturating_mul(2)).max(1536);
            let mut v: Vec<JsObject> = Vec::with_capacity(new_cap);
            unsafe {
                if self.len > 0 {
                    std::ptr::copy_nonoverlapping(self.ptr, v.as_mut_ptr(), self.len);
                }
                v.set_len(self.len);
            }
            #[cfg(all(unix, target_pointer_width = "64"))]
            let old_ptr = self.ptr;
            #[cfg(all(unix, target_pointer_width = "64"))]
            let old_bytes = self.cap * std::mem::size_of::<JsObject>();
            let mut v = ManuallyDrop::new(v);
            self.ptr = v.as_mut_ptr();
            self.len = v.len();
            self.cap = v.capacity();
            self.high_water_len = self.len;
            self.is_mmap = false;
            #[cfg(all(unix, target_pointer_width = "64"))]
            unsafe {
                os_mmap::munmap(old_ptr as *mut std::ffi::c_void, old_bytes);
            }
        } else {
            let old_ptr = self.ptr;
            let old_len = self.len;
            let old_cap = self.cap;
            // Reset before allocation so Drop never double-frees if Vec::reserve panics on OOM.
            self.ptr = std::ptr::NonNull::dangling().as_ptr();
            self.len = 0;
            self.cap = 0;
            let mut v = if old_cap > 0 {
                unsafe { Vec::from_raw_parts(old_ptr, old_len, old_cap) }
            } else {
                Vec::new()
            };
            v.reserve(min_cap - old_len);
            let mut v = ManuallyDrop::new(v);
            self.ptr = v.as_mut_ptr();
            self.len = v.len();
            self.cap = v.capacity();
        }
    }
}

impl Default for ObjectsArena {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for ObjectsArena {
    fn drop(&mut self) {
        if self.is_mmap {
            #[cfg(all(unix, target_pointer_width = "64"))]
            if self.cap > 0 {
                let bytes = self.cap * std::mem::size_of::<JsObject>();
                unsafe {
                    os_mmap::munmap(self.ptr as *mut std::ffi::c_void, bytes);
                }
            }
        } else if self.cap > 0 {
            unsafe {
                drop(Vec::from_raw_parts(self.ptr, self.len, self.cap));
            }
        }
    }
}

impl Clone for ObjectsArena {
    fn clone(&self) -> Self {
        let mut out = if self.is_mmap {
            Self::with_fixed_cap(self.cap)
        } else {
            Self::from_vec(Vec::with_capacity(self.len))
        };
        out.extend_from_slice(self.as_slice());
        out
    }
}

impl Deref for ObjectsArena {
    type Target = [JsObject];

    #[inline(always)]
    fn deref(&self) -> &[JsObject] {
        self.as_slice()
    }
}

impl DerefMut for ObjectsArena {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [JsObject] {
        self.as_mut_slice()
    }
}

impl AsRef<[JsObject]> for ObjectsArena {
    #[inline(always)]
    fn as_ref(&self) -> &[JsObject] {
        self.as_slice()
    }
}

impl AsMut<[JsObject]> for ObjectsArena {
    #[inline(always)]
    fn as_mut(&mut self) -> &mut [JsObject] {
        self.as_mut_slice()
    }
}

impl<I: SliceIndex<[JsObject]>> Index<I> for ObjectsArena {
    type Output = I::Output;

    #[inline(always)]
    fn index(&self, index: I) -> &Self::Output {
        Index::index(self.as_slice(), index)
    }
}

impl<I: SliceIndex<[JsObject]>> IndexMut<I> for ObjectsArena {
    #[inline(always)]
    fn index_mut(&mut self, index: I) -> &mut Self::Output {
        IndexMut::index_mut(self.as_mut_slice(), index)
    }
}

impl<'a> IntoIterator for &'a ObjectsArena {
    type Item = &'a JsObject;
    type IntoIter = std::slice::Iter<'a, JsObject>;

    #[inline(always)]
    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

impl<'a> IntoIterator for &'a mut ObjectsArena {
    type Item = &'a mut JsObject;
    type IntoIter = std::slice::IterMut<'a, JsObject>;

    #[inline(always)]
    fn into_iter(self) -> Self::IntoIter {
        self.as_mut_slice().iter_mut()
    }
}

impl fmt::Debug for ObjectsArena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ObjectsArena")
            .field("len", &self.len)
            .field("cap", &self.cap)
            .field("is_mmap", &self.is_mmap)
            .finish()
    }
}

impl JsObject {
    #[inline]
    pub const fn new(shape: ShapeId, kind: ObjKind, extra: u32) -> Self {
        Self {
            shape,
            kind,
            flags: 0,
            slot_len: 0,
            extra,
            overflow: NO_OVERFLOW,
            inline_slots: [Value::UNDEFINED; INLINE_SLOTS],
        }
    }
}

#[derive(Debug, Clone)]
pub struct ClosureData {
    pub chunk_idx: u32,
    pub upvalues: Vec<u32>,
    /// Home prototype (for class methods `super.m()`) or superclass ctor (for `super(...)`).
    pub home_proto: u32,
}

#[repr(C, u8)]
#[derive(Debug, Clone, Copy)]
pub enum UpvalueState {
    /// Open: points directly to `vm.regs[stack_idx]`.
    Open(usize) = 0,
    /// Closed: owns the captured value after the defining frame returns.
    Closed(Value) = 1,
}

const _: () = assert!(std::mem::size_of::<UpvalueState>() == 16);

/// `#[repr(C)]` flat closure metadata header for direct Cranelift JIT closure & upvalue dispatch.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ClosureHeader {
    pub chunk_idx: u32,
    pub uv_len: u32,
    pub uv_ptr: *const u32,
}

const _: () = assert!(std::mem::size_of::<ClosureHeader>() == 16);

pub type NativeFnPtr = fn(&mut crate::vm::Vm, Value, &[Value]) -> Result<Value, Value>;

#[derive(Clone, Copy)]
pub struct NativeFnData {
    pub name: Atom,
    pub func: NativeFnPtr,
}

#[derive(Debug, Clone)]
pub struct BoundFnData {
    pub target: u32,
    pub bound_this: Value,
    pub bound_args: Vec<Value>,
}

/// Maximum entry count for linear SameValueZero scan in `MapData`/`SetData` before promoting
/// to the `FxHashMap` `index` (avoids `HashMap` malloc/free/rehash on small Maps/Sets).
pub const SMALL_COLLECTION_LINEAR_LIMIT: usize = 16;

/// Insertion-ordered JS `Map` backing store (using NaN-boxed `Value` key bits with `SameValueZero`).
///
/// `entries_base` is the cumulative logical offset of `entries[0]`, advanced whenever `clear()`
/// (or empty compaction) truncates `entries`. Live iterators store logical indices `>= 0` and
/// map to physical indices via `logical.saturating_sub(entries_base)`, retaining zero tombstones
/// across repeated `clear()` calls while preserving exact ECMA-262 iteration semantics.
#[derive(Debug, Clone, Default)]
pub struct MapData {
    pub entries: Vec<(Value, Value)>,
    pub index: FxHashMap<u64, usize>,
    pub live_count: usize,
    pub entries_base: usize,
}

#[derive(Debug, Clone, Default)]
pub struct SetData {
    pub items: Vec<Value>,
    pub index: FxHashMap<u64, usize>,
    pub live_count: usize,
    pub items_base: usize,
}

impl MapData {
    /// Bytes owned by the entry vector and the hash index (what the sandbox memory limit charges).
    #[inline(always)]
    pub fn backing_bytes(&self) -> usize {
        self.entries
            .capacity()
            .saturating_mul(std::mem::size_of::<(Value, Value)>())
            .saturating_add(self.index.capacity().saturating_mul(16))
    }

    /// Linear SameValueZero lookup over `entries` (used when `index.is_empty()` on small Maps `<= 16`).
    #[inline]
    pub fn find_linear(&self, heap: &Heap, key: Value) -> Option<usize> {
        for (i, &(k, _)) in self.entries.iter().enumerate() {
            if k != Value::EMPTY && same_value_zero(heap, k, key) {
                return Some(i);
            }
        }
        None
    }

    /// Lookup entry index supporting BOTH lazy-linear small maps (`index.is_empty()`) and hashed maps.
    #[inline]
    pub fn get_entry_index(&self, heap: &Heap, key: Value) -> Option<usize> {
        if self.live_count == 0 {
            return None;
        }
        if self.index.is_empty() {
            return self.find_linear(heap, key);
        }
        let kh = map_key_hash(heap, key);
        self.index.get(&kh).copied()
    }

    /// Lookup value supporting BOTH lazy-linear small maps (`index.is_empty()`) and hashed maps.
    #[inline]
    pub fn get_val(&self, heap: &Heap, key: Value) -> Option<Value> {
        self.get_entry_index(heap, key).map(|idx| self.entries[idx].1)
    }

    /// Membership check supporting BOTH lazy-linear small maps and hashed maps.
    #[inline]
    pub fn has_val(&self, heap: &Heap, key: Value) -> bool {
        self.get_entry_index(heap, key).is_some()
    }

    /// Materialize `self.index` from `self.entries` (called when crossing `SMALL_COLLECTION_LINEAR_LIMIT`).
    #[cold]
    #[inline(never)]
    pub fn promote_index(&mut self, heap: &Heap) {
        if !self.index.is_empty() || self.live_count == 0 {
            return;
        }
        self.index.reserve(self.live_count.max(SMALL_COLLECTION_LINEAR_LIMIT));
        for (i, &(k, _)) in self.entries.iter().enumerate() {
            if k != Value::EMPTY {
                let kh = map_key_hash(heap, k);
                self.index.insert(kh, i);
            }
        }
    }

    /// Insert or update `(key, val)`. When `lazy_small` is `true` and `entries.len() < SMALL_COLLECTION_LINEAR_LIMIT`
    /// with `index.is_empty()`, stays 100% hash-map-free; otherwise maintains `self.index`.
    #[inline]
    pub fn set_val(&mut self, heap: &Heap, key: Value, val: Value, lazy_small: bool) -> bool {
        let norm_key = if key.as_f64() == Some(0.0) {
            Value::from_int(0)
        } else {
            key
        };
        if self.index.is_empty() && lazy_small {
            if let Some(idx) = self.find_linear(heap, norm_key) {
                self.entries[idx].1 = val;
                return false;
            }
            if self.entries.len() < SMALL_COLLECTION_LINEAR_LIMIT {
                self.entries.push((norm_key, val));
                self.live_count += 1;
                return true;
            }
            self.promote_index(heap);
        } else if self.index.is_empty() && self.live_count > 0 {
            self.promote_index(heap);
        }
        let kh = map_key_hash(heap, norm_key);
        match self.index.entry(kh) {
            std::collections::hash_map::Entry::Occupied(e) => {
                self.entries[*e.get()].1 = val;
                false
            }
            std::collections::hash_map::Entry::Vacant(e) => {
                let idx = self.entries.len();
                self.entries.push((norm_key, val));
                e.insert(idx);
                self.live_count += 1;
                true
            }
        }
    }

    /// Delete `key` supporting BOTH lazy-linear small maps and hashed maps.
    #[inline]
    pub fn delete_val(&mut self, heap: &Heap, key: Value) -> bool {
        if self.live_count == 0 {
            return false;
        }
        if self.index.is_empty() {
            if let Some(idx) = self.find_linear(heap, key) {
                self.entries[idx] = (Value::EMPTY, Value::EMPTY);
                self.live_count -= 1;
                return true;
            }
            return false;
        }
        let kh = map_key_hash(heap, key);
        if let Some(idx) = self.index.remove(&kh) {
            self.entries[idx] = (Value::EMPTY, Value::EMPTY);
            self.live_count -= 1;
            true
        } else {
            false
        }
    }
}

impl SetData {
    /// Bytes owned by the item vector and the hash index (what the sandbox memory limit charges).
    #[inline(always)]
    pub fn backing_bytes(&self) -> usize {
        self.items
            .capacity()
            .saturating_mul(std::mem::size_of::<Value>())
            .saturating_add(self.index.capacity().saturating_mul(16))
    }

    /// Linear SameValueZero lookup over `items` (used when `index.is_empty()` on small Sets `<= 16`).
    #[inline]
    pub fn find_linear(&self, heap: &Heap, key: Value) -> Option<usize> {
        for (i, &k) in self.items.iter().enumerate() {
            if k != Value::EMPTY && same_value_zero(heap, k, key) {
                return Some(i);
            }
        }
        None
    }

    /// Membership check supporting BOTH lazy-linear small sets (`index.is_empty()`) and hashed sets.
    #[inline]
    pub fn has_val(&self, heap: &Heap, key: Value) -> bool {
        if self.live_count == 0 {
            return false;
        }
        if self.index.is_empty() {
            return self.find_linear(heap, key).is_some();
        }
        let kh = map_key_hash(heap, key);
        self.index.contains_key(&kh)
    }

    /// Materialize `self.index` from `self.items` (called when crossing `SMALL_COLLECTION_LINEAR_LIMIT`).
    #[cold]
    #[inline(never)]
    pub fn promote_index(&mut self, heap: &Heap) {
        if !self.index.is_empty() || self.live_count == 0 {
            return;
        }
        self.index.reserve(self.live_count.max(SMALL_COLLECTION_LINEAR_LIMIT));
        for (i, &k) in self.items.iter().enumerate() {
            if k != Value::EMPTY {
                let kh = map_key_hash(heap, k);
                self.index.insert(kh, i);
            }
        }
    }

    /// Add `val` to the set. Returns `true` iff newly inserted.
    #[inline]
    pub fn add_val(&mut self, heap: &Heap, val: Value, lazy_small: bool) -> bool {
        let norm_val = if val.as_f64() == Some(0.0) {
            Value::from_int(0)
        } else {
            val
        };
        if self.index.is_empty() && lazy_small {
            if self.find_linear(heap, norm_val).is_some() {
                return false;
            }
            if self.items.len() < SMALL_COLLECTION_LINEAR_LIMIT {
                self.items.push(norm_val);
                self.live_count += 1;
                return true;
            }
            self.promote_index(heap);
        } else if self.index.is_empty() && self.live_count > 0 {
            self.promote_index(heap);
        }
        let kh = map_key_hash(heap, norm_val);
        if let std::collections::hash_map::Entry::Vacant(e) = self.index.entry(kh) {
            let idx = self.items.len();
            self.items.push(norm_val);
            e.insert(idx);
            self.live_count += 1;
            true
        } else {
            false
        }
    }

    /// Delete `val` supporting BOTH lazy-linear small sets and hashed sets.
    #[inline]
    pub fn delete_val(&mut self, heap: &Heap, val: Value) -> bool {
        if self.live_count == 0 {
            return false;
        }
        if self.index.is_empty() {
            if let Some(idx) = self.find_linear(heap, val) {
                self.items[idx] = Value::EMPTY;
                self.live_count -= 1;
                return true;
            }
            return false;
        }
        let kh = map_key_hash(heap, val);
        if let Some(idx) = self.index.remove(&kh) {
            self.items[idx] = Value::EMPTY;
            self.live_count -= 1;
            true
        } else {
            false
        }
    }
}

#[derive(Debug, Clone)]
pub struct RegExpData {
    pub pattern: Box<str>,
    pub flags: Box<str>,
    pub last_index: usize,
}

pub const RAW_FRAME_JIT: u8 = 1 << 0;
pub const RAW_FRAME_CONSTRUCT: u8 = 1 << 1;
pub const RAW_FRAME_NATIVE: u8 = 1 << 2;
pub const RAW_FRAME_MODULE: u8 = 1 << 3;
pub const RAW_FRAME_ASYNC: u8 = 1 << 4;

/// Compact scalar-only stack frame captured at error creation time (16 bytes, zero heap roots!).
///
/// Never stores closures or `this` object references so retained `Error` objects can never
/// keep arbitrary JS object graphs alive across GC cycles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RawStackFrame {
    pub chunk_idx: u32,
    pub pc: u32,
    pub native_name: Atom,
    pub flags: u8,
}

#[derive(Debug, Clone, Default)]
pub struct ErrorData {
    pub name: Box<str>,
    pub message: Box<str>,
    pub frames: Vec<RawStackFrame>,
    pub frames_truncated: bool,
    pub omitted_frames: u32,
    pub code: Option<&'static str>,
    pub hint: Option<Box<str>>,
    pub suggestion_replacement: Option<Box<str>>,
    pub explicit_span: Option<kodra_diag::SourceSpan>,
}

impl ErrorData {
    pub fn simple(name: &str, message: String) -> Self {
        Self {
            name: name.into(),
            message: message.into_boxed_str(),
            ..Self::default()
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromiseState {
    Pending,
    Fulfilled,
    Rejected,
}

#[derive(Debug, Clone)]
pub struct PromiseReaction {
    pub on_fulfilled: Option<Value>,
    pub on_rejected: Option<Value>,
    pub target_promise: u32,
}

#[derive(Debug, Clone)]
pub struct PromiseData {
    pub state: PromiseState,
    pub result: Value,
    pub reactions: Vec<PromiseReaction>,
}

#[derive(Debug, Clone)]
pub enum IterKind {
    Array { aid: u32, oid: u32 },
    String(u32),
    Map(u32),
    Set(u32),
    Builtin { target: Value, mode: u8, done: bool },
    Custom { target: u32, next_fn: Value },
    Empty,
}

#[derive(Debug, Clone)]
pub struct IterData {
    pub kind: IterKind,
    pub index: usize,
}

const _: () = assert!(std::mem::size_of::<IterData>() <= 24);

/// Active pending abrupt completion (`throw` or generator `.return()`) saved while executing a `finally` block.
#[derive(Debug, Clone, Copy)]
pub struct PendingFinally {
    pub frame_depth: usize,
    pub finally_pc: u32,
    pub end_pc: u32,
    pub err: Option<Value>,
    pub ret: Option<Value>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeneratorState {
    SuspendedStart,
    SuspendedYield,
    Executing,
    Completed,
}

#[derive(Debug, Clone, Copy)]
pub struct AsyncGenQueueItem {
    pub kind: u8,
    pub arg: Value,
    pub out_prom_oid: u32,
}

#[derive(Debug, Clone)]
pub struct GeneratorData {
    pub closure_obj: u32,
    pub chunk_idx: u32,
    pub this_val: Value,
    pub pc: usize,
    pub yield_dst: u16,
    pub saved_regs: Vec<Value>,
    pub saved_handlers: Vec<(u16, u32, u32)>,
    pub saved_upvalues: Vec<(usize, u32)>,
    pub args_obj: Option<u32>,
    pub saved_args: Vec<Value>,
    pub yield_star_iter: Option<Value>,
    pub yield_star_next: Option<Value>,
    pub yield_star_async: bool,
    pub yield_star_sync_wrap: bool,
    pub pending_finally_stack: Vec<PendingFinally>,
    pub is_async: bool,
    pub state: GeneratorState,
    /// `true` iff no handlers, upvalues, args_obj, saved_args, yield*, or pending finally state exist.
    pub is_simple: bool,
    /// Cached shape & `proto_epoch` verifying unmodified `%GeneratorPrototype%.next` in 3 compares.
    pub cached_clean_shape: ShapeId,
    pub cached_clean_epoch: u64,
    /// When an `async function` suspends inside `for await` (`Op::IterNext` / `Op::IterClose`),
    /// holds the `done` register index (`0xFFFF` = plain `Op::Await`, `0xFFFE` = `Op::IterClose` discard).
    pub async_iter_done_reg: u16,
    /// `true` while an `async function*` is awaiting an internal Promise (ECMA-262 §27.6.3).
    pub async_gen_busy: bool,
    /// FIFO `[[AsyncGeneratorQueue]]` of queued `.next()`/`.return()`/`.throw()` requests.
    pub async_gen_queue: Vec<AsyncGenQueueItem>,
}

impl GeneratorData {
    pub fn empty_completed() -> Self {
        Self {
            closure_obj: INVALID_OBJ,
            chunk_idx: 0,
            this_val: Value::UNDEFINED,
            pc: 0,
            yield_dst: 0,
            saved_regs: Vec::new(),
            saved_handlers: Vec::new(),
            saved_upvalues: Vec::new(),
            args_obj: None,
            saved_args: Vec::new(),
            yield_star_iter: None,
            yield_star_next: None,
            yield_star_async: false,
            yield_star_sync_wrap: false,
            pending_finally_stack: Vec::new(),
            is_async: false,
            state: GeneratorState::Completed,
            is_simple: false,
            cached_clean_shape: u32::MAX,
            cached_clean_epoch: 0,
            async_iter_done_reg: u16::MAX,
            async_gen_busy: false,
            async_gen_queue: Vec::new(),
        }
    }

    pub fn clear_state(&mut self) {
        self.saved_regs.clear();
        self.saved_handlers.clear();
        self.saved_upvalues.clear();
        self.async_iter_done_reg = u16::MAX;
        self.args_obj = None;
        self.saved_args.clear();
        self.yield_star_iter = None;
        self.yield_star_next = None;
        self.yield_star_async = false;
        self.yield_star_sync_wrap = false;
        self.pending_finally_stack.clear();
        self.state = GeneratorState::Completed;
        self.is_simple = false;
    }
}

#[derive(Debug, Clone)]
pub struct Accessor {
    pub getter: Option<Value>,
    pub setter: Option<Value>,
}

/// Result of a single-pass prototype-chain lookup for either a data property or an accessor.
pub(crate) enum PropChainLookup {
    Value(Value),
    Accessor(Accessor),
    Proxy(u32),
    Missing,
}

#[derive(Debug, Clone, Default)]
pub struct ArrayBufferData {
    pub data: Vec<u8>,
    pub max_byte_length: Option<usize>,
    pub detached: bool,
    pub shared: bool,
    pub immutable: bool,
}

/// `TypedArrayHeader.kind_flags` bit 8: backing `ArrayBuffer` is ES2026 immutable (read-only).
pub const TA_FLAG_IMMUTABLE: u32 = 1 << 8;
/// `TypedArrayHeader.kind_flags` bit 9: backing `ArrayBuffer` is detached, resizable/growable, or view is OOB.
/// Inline JIT TypedArray paths fall back to slow path whenever this bit is set.
pub const TA_FLAG_DETACHED_OR_RESIZABLE: u32 = 1 << 9;

/// `#[repr(C)]` flat 16-byte TypedArray header for single-load JIT bounds + pointer access.
///
/// - `ptr`: direct element data pointer (`buf.data + byte_offset`), or null when detached/empty/OOB.
/// - `len`: element count (`0` when detached/empty/OOB).
/// - `kind_flags`: low 8 bits = `TypedArrayKind as u8`, bit 8 = `TA_FLAG_IMMUTABLE`,
///   bit 9 = `TA_FLAG_DETACHED_OR_RESIZABLE`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TypedArrayHeader {
    pub ptr: *mut u8,
    pub len: u32,
    pub kind_flags: u32,
}

const _: () = assert!(std::mem::size_of::<TypedArrayHeader>() == 16);

/// `DataViewHeader.flags` bit 0: backing `ArrayBuffer` is ES2026 immutable (read-only).
pub const DV_FLAG_IMMUTABLE: u32 = 1 << 0;
/// `DataViewHeader.flags` bit 1: backing `ArrayBuffer` is detached, resizable/growable, or view is OOB.
pub const DV_FLAG_DETACHED_OR_RESIZABLE: u32 = 1 << 1;

/// `#[repr(C)]` flat 16-byte `DataView` header for single-load inline x86-64 bounds + pointer access.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DataViewHeader {
    pub ptr: *mut u8,
    pub byte_len: u32,
    pub flags: u32,
}

const _: () = assert!(std::mem::size_of::<DataViewHeader>() == 16);

impl DataViewHeader {
    pub const DETACHED: Self = Self {
        ptr: std::ptr::null_mut(),
        byte_len: 0,
        flags: DV_FLAG_DETACHED_OR_RESIZABLE,
    };
}

impl TypedArrayHeader {
    pub const DETACHED: Self = Self {
        ptr: std::ptr::null_mut(),
        len: 0,
        kind_flags: TA_FLAG_DETACHED_OR_RESIZABLE,
    };
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypedArrayKind {
    Int8 = 0,
    Uint8 = 1,
    Uint8Clamped = 2,
    Int16 = 3,
    Uint16 = 4,
    Int32 = 5,
    Uint32 = 6,
    Float16 = 7,
    Float32 = 8,
    Float64 = 9,
    BigInt64 = 10,
    BigUint64 = 11,
}

impl TypedArrayKind {
    pub const COUNT: usize = 12;

    #[inline]
    pub const fn element_size(self) -> usize {
        match self {
            Self::Int8 | Self::Uint8 | Self::Uint8Clamped => 1,
            Self::Int16 | Self::Uint16 | Self::Float16 => 2,
            Self::Int32 | Self::Uint32 | Self::Float32 => 4,
            Self::Float64 | Self::BigInt64 | Self::BigUint64 => 8,
        }
    }

    #[inline]
    pub const fn is_bigint(self) -> bool {
        matches!(self, Self::BigInt64 | Self::BigUint64)
    }

    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Int8 => "Int8Array",
            Self::Uint8 => "Uint8Array",
            Self::Uint8Clamped => "Uint8ClampedArray",
            Self::Int16 => "Int16Array",
            Self::Uint16 => "Uint16Array",
            Self::Int32 => "Int32Array",
            Self::Uint32 => "Uint32Array",
            Self::Float16 => "Float16Array",
            Self::Float32 => "Float32Array",
            Self::Float64 => "Float64Array",
            Self::BigInt64 => "BigInt64Array",
            Self::BigUint64 => "BigUint64Array",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct TypedArrayData {
    pub kind: TypedArrayKind,
    pub buffer_oid: u32,
    pub byte_offset: usize,
    /// `None` means auto-length tracking a resizable `ArrayBuffer` (ECMA-262 §23.2).
    pub byte_length: Option<usize>,
}

#[derive(Debug, Clone, Copy)]
pub struct DataViewData {
    pub buffer_oid: u32,
    pub byte_offset: usize,
    pub byte_length: Option<usize>,
}

#[derive(Debug, Clone, Copy)]
pub struct ProxyData {
    pub target: u32,
    pub handler: u32,
    pub revoked: bool,
}

#[derive(Debug, Clone)]
pub struct WeakMapData {
    /// Keyed by raw `Value::bits()` (object or non-registered symbol).
    pub entries: FxHashMap<u64, Value>,
    /// Fast 1-entry inline storage (used alone when `entries.is_empty()`) and MRU cache when non-empty.
    /// `0` means empty/invalid (all valid weak key `Value::bits()` have high tag bits `>= 0xfffc`).
    pub inline_key: u64,
    pub inline_val: Value,
}

impl Default for WeakMapData {
    #[inline]
    fn default() -> Self {
        Self {
            entries: FxHashMap::default(),
            inline_key: 0,
            inline_val: Value::UNDEFINED,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct WeakSetData {
    /// Keyed by raw `Value::bits()` (object or non-registered symbol).
    pub items: FxHashSet<u64>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct WeakRefData {
    /// Raw `Value::bits()` of weakly held object/symbol, cleared to `None` when collected.
    pub target: Option<u64>,
}

#[derive(Debug, Clone, Copy)]
pub struct FinalizationRegistryEntry {
    /// Raw `Value::bits()` of weakly held target (object or unregistered symbol).
    pub target_bits: u64,
    /// Strongly held value passed to cleanup callback when target is collected.
    pub held_value: Value,
    /// Raw `Value::bits()` of optional weak unregister token (`0` if omitted or collected).
    pub unregister_token_bits: u64,
}

#[derive(Debug, Clone)]
pub struct FinalizationRegistryData {
    pub callback: Value,
    pub entries: Vec<FinalizationRegistryEntry>,
}

#[derive(Debug, Clone, Copy)]
pub struct DisposableEntry {
    /// Resource value (`Value::EMPTY` for `defer`, `Value::UNDEFINED` for null/undefined async).
    pub value: Value,
    /// Dispose callback (`Value::UNDEFINED` for null/undefined async).
    pub method: Value,
    /// `0` = `use` (method.call(value)), `1` = `adopt` (method(value)), `2` = `defer` (method()).
    pub call_kind: u8,
    pub is_async: bool,
}

#[derive(Debug, Clone)]
pub struct DisposableStackData {
    pub disposed: bool,
    pub is_async: bool,
    pub entries: Vec<DisposableEntry>,
}

#[derive(Debug, Clone, Default)]
pub struct ModuleNamespaceData {
    /// Sorted live export bindings `(export_name, module_env_oid, local_atom)`.
    pub live_bindings: Vec<(Atom, u32, Atom)>,
}

/// `#[repr(C)]` flat array data header for zero-overhead JIT `GetElem` / `SetElem` fast paths.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ArrayHeader {
    pub ptr: *mut Value,
    pub len: usize,
}

const _: () = assert!(std::mem::size_of::<ArrayHeader>() == 16);

/// Data-oriented contiguous arena heap.
///
/// Zero `Rc`, zero `RefCell`, zero per-object `malloc` for objects <= 6 properties.
/// Cached enumerable own-key layout for shapes containing `enumerable: false` properties
/// (e.g. Zod `_zod` descriptors), enabling O(1) `Object.keys`/`values`/`entries`, `for..in`,
/// `ObjectSpread`, and `Object.assign` without falling back to the slow path.
#[derive(Debug, Clone)]
pub struct ShapeEnumKeys {
    pub atoms: Vec<Atom>,
    pub sids: Vec<u32>,
    /// Physical property slot index in `JsObject` for each enumerable key (`slots.len() == sids.len()`).
    pub slots: Vec<u16>,
    /// Cached clean `Object.prototype` target `ShapeId` for `{ ...src }` / `Object.assign({}, src)` (`0` = unset).
    pub clean_spread_shape: ShapeId,
}

static NEXT_HEAP_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Allocate a globally unique monotonic `Heap` instance identifier for ABA-safe TLS caches.
#[inline]
pub fn next_heap_id() -> u64 {
    NEXT_HEAP_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// Out-of-band ES2022 private class element (field, method, or getter/setter accessor)
/// stored separately from JS properties so it is invisible to `Reflect.ownKeys`, `for..in`,
/// `Object.keys`, `Proxy`, and prototype lookup.
#[derive(Clone, Copy, Debug)]
pub enum PrivateEntry {
    Field(Value),
    Method(Value),
    Accessor {
        getter: Option<Value>,
        setter: Option<Value>,
    },
}

pub struct Heap {
    /// Globally unique monotonic identifier for this heap (bumped on checkpoint structural invalidation)
    /// so TLS caches (`JSON.parse` templates, `JSON.stringify` key/shape caches) never suffer ABA.
    pub heap_id: u64,
    pub objects: ObjectsArena,
    pub overflow_slots: Vec<Vec<Value>>,
    pub overflow_headers: Vec<ArrayHeader>,
    pub strings: Vec<JsStr>,
    pub str_intern: FxHashMap<JsStr, u32>,
    pub arrays: Vec<Vec<Value>>,
    pub array_headers: Vec<ArrayHeader>,
    /// Logical `(length, oid)` overrides for sparse arrays whose length exceeds their dense backing `Vec`.
    pub array_sparse_lengths: FxHashMap<u32, (u32, u32)>,
    /// Per-callsite cached frozen template objects keyed by `(chunk_idx, site_idx)`.
    pub template_cache: FxHashMap<(usize, u16), u32>,
    /// Mapped sloppy-mode `arguments` parameter aliases: `arguments_oid -> Vec<Option<uv_id>>`.
    pub arguments_map: FxHashMap<u32, Vec<Option<u32>>>,
    /// Out-of-band ES2022 private elements keyed by `(owner_oid, brand_id, slot_idx)`.
    pub private_elements: FxHashMap<(u32, u64, u16), PrivateEntry>,
    pub closures: Vec<ClosureData>,
    pub closure_headers: Vec<ClosureHeader>,
    pub upvalues: Vec<UpvalueState>,
    pub native_fns: Vec<NativeFnData>,
    pub bound_fns: Vec<BoundFnData>,
    pub maps: Vec<MapData>,
    pub sets: Vec<SetData>,
    pub dates: Vec<f64>,
    pub regexps: Vec<RegExpData>,
    /// Per-RegExp compiled cache parallel to `regexps` (niche-optimized 8B `Option<CompiledRegex>`).
    /// Eliminates per-call `REGEX_CACHE` string hashing & comparison on clean built-in RegExp objects.
    pub regexp_compiled: Vec<Option<crate::regexp::CompiledRegex>>,
    /// Distinct charged `CompiledRegexInner::compiled_id` values (`compiled_id -> max approx_bytes()
    /// charged`) while `max_heap_bytes != 0`. Using the monotonic 64-bit `compiled_id` makes
    /// pointer-reuse ABA impossible without pinning `Weak` allocations, while avoiding charging
    /// shared cached engines (`REGEX_CACHE` / `vm.const_regexp_cache`) once per `RegExp` wrapper.
    pub(crate) charged_regexp_inners: FxHashMap<u64, usize>,
    /// Monotonic generation bumped whenever `charged_regexp_inners` changes, enabling an O(1)
    /// no-op check in `restore_request_checkpoint` when a request did not alter regex accounting.
    pub(crate) regexp_accounting_gen: u64,
    /// Cached `ShapeId` for RegExp match result arrays (`[index, input, groups]` on `array_proto`).
    pub regexp_match_shape: ShapeId,
    pub errors: Vec<ErrorData>,
    /// Cached lazy `.stack` / `Error.prepareStackTrace` results keyed by `ErrorData` index (`eid`).
    pub prepared_error_stacks: FxHashMap<u32, Value>,
    pub promises: Vec<PromiseData>,
    pub iters: Vec<IterData>,
    pub generators: Vec<GeneratorData>,
    pub bigints: Vec<BigIntVal>,
    pub array_buffers: Vec<ArrayBufferData>,
    pub typed_arrays: Vec<TypedArrayData>,
    pub typed_array_headers: Vec<TypedArrayHeader>,
    pub data_views: Vec<DataViewData>,
    pub data_view_headers: Vec<DataViewHeader>,
    pub proxies: Vec<ProxyData>,
    pub weak_maps: Vec<WeakMapData>,
    pub weak_sets: Vec<WeakSetData>,
    pub weak_refs: Vec<WeakRefData>,
    pub module_namespaces: Vec<ModuleNamespaceData>,
    pub symbols: Vec<Option<Box<str>>>,
    pub accessors: FxHashMap<(u32, Atom), Accessor>,
    /// 64-bit bloom filter of `Atom`s currently present in `self.accessors` (`1u64 << (atom.0 & 63)`).
    /// Enables 1-cycle rejection in `Vm::find_accessor` when no object in the heap defines an accessor for `atom`.
    pub accessor_atoms_bloom: u64,
    /// Last `self.accessors.len()` observed by `insert_accessor`/`remove_accessor`/`sync_accessor_tracking`.
    /// Guards against external crates inserting directly into `heap.accessors` without updating the bloom filter.
    pub(crate) accessors_tracked_len: usize,
    /// Monotonic counter bumped on every mutation to `self.accessors` (lets `restore_request_checkpoint`
    /// skip cloning `accessors` in O(1) when untouched during a request).
    pub(crate) accessors_gen: u64,
    pub shapes: ShapeTable,

    // Built-in prototype object IDs (initialized on VM startup)
    pub object_proto: u32,
    pub array_proto: u32,
    pub function_proto: u32,
    pub string_proto: u32,
    pub number_proto: u32,
    pub map_proto: u32,
    pub set_proto: u32,
    pub date_proto: u32,
    pub regexp_proto: u32,
    pub error_proto: u32,
    pub type_error_proto: u32,
    pub reference_error_proto: u32,
    pub range_error_proto: u32,
    pub syntax_error_proto: u32,
    pub uri_error_proto: u32,
    pub eval_error_proto: u32,
    pub promise_proto: u32,
    pub iterator_proto: u32,
    pub async_iterator_proto: u32,
    pub generator_proto: u32,
    pub generator_fn_proto: u32,
    pub async_fn_proto: u32,
    pub async_generator_proto: u32,
    pub async_generator_fn_proto: u32,
    pub boolean_proto: u32,
    pub symbol_proto: u32,
    pub bigint_proto: u32,
    pub array_buffer_proto: u32,
    pub shared_array_buffer_proto: u32,
    pub typed_array_proto: u32,
    pub typed_array_protos: [u32; TypedArrayKind::COUNT],
    pub data_view_proto: u32,
    pub weak_map_proto: u32,
    pub weak_set_proto: u32,
    pub weak_ref_proto: u32,
    pub finalization_registry_proto: u32,
    pub suppressed_error_proto: u32,
    pub disposable_stack_proto: u32,
    pub async_disposable_stack_proto: u32,
    pub finalization_registries: Vec<FinalizationRegistryData>,
    pub finalization_registry_by_oid: FxHashMap<u32, usize>,
    pub pending_finalizers: Vec<(Value, Value)>,
    pub disposable_stacks: Vec<DisposableStackData>,
    pub disposable_stack_by_oid: FxHashMap<u32, usize>,

    // Cached root shapes for zero-lookup allocation in hot paths
    pub plain_root_shape: ShapeId,
    pub array_root_shape: ShapeId,
    pub fn_root_shape: ShapeId,
    pub map_root_shape: ShapeId,
    pub set_root_shape: ShapeId,
    pub date_root_shape: ShapeId,
    pub regexp_root_shape: ShapeId,
    pub error_root_shape: ShapeId,
    pub type_error_root_shape: ShapeId,
    pub reference_error_root_shape: ShapeId,
    pub range_error_root_shape: ShapeId,
    pub syntax_error_root_shape: ShapeId,
    pub uri_error_root_shape: ShapeId,
    pub eval_error_root_shape: ShapeId,
    pub promise_root_shape: ShapeId,
    pub iterator_root_shape: ShapeId,
    pub arr_iter_root_shape: ShapeId,
    pub generator_root_shape: ShapeId,
    pub generator_fn_root_shape: ShapeId,
    pub async_generator_root_shape: ShapeId,
    pub async_generator_fn_root_shape: ShapeId,
    pub array_buffer_root_shape: ShapeId,
    pub shared_array_buffer_root_shape: ShapeId,
    pub typed_array_root_shapes: [ShapeId; TypedArrayKind::COUNT],
    pub data_view_root_shape: ShapeId,
    pub weak_map_root_shape: ShapeId,
    pub weak_set_root_shape: ShapeId,
    pub weak_ref_root_shape: ShapeId,
    /// Cached `{ value, done }` shape for zero-transition iterator result allocation.
    pub iter_result_shape: ShapeId,
    /// Permanently pinned `0n` and `1n` BigInt IDs (always marked as GC roots).
    pub bigint_zero_id: u32,
    pub bigint_one_id: u32,
    /// `true` iff any `BigIntVal` in `self.bigints` may hold a heap-allocated `InlineLimbs::Heap`.
    /// When `false`, GC sweeps `bigints` purely via the compact mark BitSet without touching `self.bigints`!
    pub has_heap_bigints: bool,

    // GC free lists for O(1) slot reuse across all arena tables
    pub free_objects: Vec<u32>,
    pub free_arrays: Vec<u32>,
    pub free_overflow: Vec<u32>,
    pub free_strings: Vec<u32>,
    pub free_closures: Vec<u32>,
    pub free_upvalues: Vec<u32>,
    pub free_maps: Vec<u32>,
    pub free_sets: Vec<u32>,
    pub free_dates: Vec<u32>,
    pub free_regexps: Vec<u32>,
    pub free_errors: Vec<u32>,
    pub free_promises: Vec<u32>,
    pub free_iters: Vec<u32>,
    pub free_generators: Vec<u32>,
    pub free_bigints: Vec<u32>,
    pub free_array_buffers: Vec<u32>,
    pub free_typed_arrays: Vec<u32>,
    pub free_data_views: Vec<u32>,
    pub free_proxies: Vec<u32>,
    pub free_weak_maps: Vec<u32>,
    pub free_weak_sets: Vec<u32>,
    pub free_weak_refs: Vec<u32>,
    pub free_module_namespaces: Vec<u32>,
    pub free_bound_fns: Vec<u32>,
    pub free_native_fns: Vec<u32>,
    /// Object IDs flagged with `FLAG_IS_PROTO` (kept in sync by `mark_as_proto` & rebuilt on
    /// `!sticky_valid` so GC Step 3a tracks `freed_proto` in O(|protos|) without scanning dead objects).
    pub proto_oids: Vec<u32>,

    // GC allocation & collection telemetry (hot cache line shared with `max_heap_bytes`!)
    pub alloc_since_gc: usize,
    // Wave 4 sandbox memory & anti-DoS limits (`0` = unlimited -> zero hot-path overhead)
    pub max_heap_bytes: usize,
    pub max_string_bytes: usize,
    pub max_regexp_steps: u64,
    pub max_bigint_bits: usize,
    pub allocated_bytes: usize,
    pub peak_allocated_bytes: usize,
    pub oom_triggered: bool,
    /// Bytes charged since last GC cycle (used for proactive GC watermark under `max_heap_bytes`).
    pub(crate) bytes_since_gc: usize,
    /// Byte budget before triggering proactive GC when `max_heap_bytes != 0`.
    pub(crate) gc_byte_budget: usize,
    /// Last observed backing bytes of dynamic collections (`maps`, `sets`, `weak_maps`, `weak_sets`, `accessors`).
    pub(crate) tracked_collection_bytes: usize,
    /// Running backing-byte total of every `maps` / `sets` slot, maintained at each site that can
    /// resize one while `max_heap_bytes != 0`, so the per-native-call sandbox check stays O(1) in
    /// the number of live collections. Recounted after every GC, snapshot restore and limit change.
    pub(crate) strong_collection_bytes: usize,
    /// Baseline & last-charged `ShapeTable` bytes (enables exact O(N^2) shape OOM accounting
    /// under `max_heap_bytes` without penalizing pre-configured bootstrap shapes).
    pub(crate) base_shape_bytes: usize,
    pub(crate) tracked_shape_bytes: usize,
    /// Baseline & last-charged `Interner` bytes (enables exact unique-key OOM accounting).
    pub(crate) base_interner_bytes: usize,
    pub(crate) tracked_interner_bytes: usize,
    /// Latched `true` when an infallible `set_own_prop` / `set_slot` hit `MAX_SHAPE_SLOTS`,
    /// letting VM/native post-checks throw a clean `RangeError` without corrupting slot 0.
    pub shape_slot_overflow: bool,
    /// Latched `true` when any `ObjKind::Proxy` has been installed as a prototype (0 ns overhead when false).
    pub has_proxy_proto: bool,
    pub total_gc_runs: usize,
    pub total_freed_objects: usize,
    pub total_freed_strings: usize,

    /// 2-way set-associative tagged L1 intern cache for short strings `1..=32B` (256 sets × 2 ways = 512 entries, 4 KiB).
    /// Each entry packs `((tag32 << 32) | sid)` where `tag32` mixes 24 hash bits + 8-bit length (never 0),
    /// rejecting unique strings in L1 WITHOUT dereferencing `heap.strings` and covering all 32 bytes (incl. ISO-8601 dates!).
    /// 4-way 1024-set L1 short-string interning cache (`(tag32 << 32) | str_id`, 32 KiB boxed;
    /// 32B/bucket = all 4 ways fit in 1 L1 cache line, cutting `str_intern` conflict misses 4x!).
    /// Backed by `Box<[[u64; 4]]>` so parked VMs can move this 32 KiB buffer into `WorkerVmScratch`.
    pub(crate) str_l1: Box<[[u64; 4]]>,
    /// Size-classed recycled heap `String` buffer pool (32..=512B, empty on `Heap::new()` -> 0 startup cost).
    pub(crate) str_buf_pool: [Vec<String>; STR_POOL_BUCKETS],
    /// Bitmask of `str_buf_pool` size classes actually demanded by `alloc_str*` callers.
    pub(crate) str_pool_demand_mask: u8,
    /// `true` iff any `JsStr` in `self.strings` may currently be a zero-copy `0xFE` slice.
    /// Avoids scanning `marked_strings` during GC when no slices exist.
    pub(crate) has_str_slices: bool,
    /// String watermark captured by `RequestCheckpoint`: prefix-sharing append buffers NEVER mutate
    /// any `0xFF` root with `root_sid < checkpoint_strings_len`, preserving pre-checkpoint immutability.
    pub(crate) checkpoint_strings_len: std::sync::atomic::AtomicUsize,
    /// Shape-indexed cache of enumerable own string key `str_id`s for fast `Object.keys` on clean
    /// plain objects (preserved across GC by marking cached `str_id`s; evicted above 4096 entries or OOM pressure).
    pub shape_keys_cache: FxHashMap<ShapeId, Vec<u32>>,
    /// Shape-indexed cache of `(Vec<Atom>, Vec<u32>)` own property keys for clean `ObjKind::Plain`
    /// objects (`Reflect.ownKeys`, `own_property_keys_ordered`, and all-enumerable `Object.values`/`entries`/`for..in`).
    /// Preserved across GC by marking cached `str_id`s; evicted above 4096 entries or OOM pressure.
    pub shape_own_keys_cache: FxHashMap<ShapeId, (Vec<Atom>, Vec<u32>)>,
    /// Shape-indexed cache of filtered enumerable `(atoms, sids, slots, clean_spread_shape)` for
    /// shapes where `shape.has_non_enumerable()` is `true` (e.g. Zod `_zod` non-enumerable slots).
    pub shape_enum_keys_cache: FxHashMap<ShapeId, ShapeEnumKeys>,
    /// Permanently GC-rooted single-byte ASCII string IDs (`0..128`) for O(1) zero-alloc `str[i]`/`charAt`.
    pub ascii_char_sids: [u32; 128],
    /// Shapes verified safe for O(1) direct-copy `{ ...src }` spread (`proto == object_proto`,
    /// `!has_own_accessor`, no internal `\x01` keys other than `\x01sym:`). Shapes are immutable so this never stales.
    pub clean_spread_shapes: FxHashSet<ShapeId>,
    /// Reusable mark-sweep scratch buffers (empty on `Heap::new()` -> zero cold startup cost).
    pub(crate) gc_scratch: crate::gc::GcScratch,
    /// Object watermark of the active `RequestCheckpoint` (`0` = none).
    pub(crate) ckpt_obj_wm: usize,
    /// Objects below `ckpt_obj_wm` that received `FLAG_IS_PROTO` since the last capture/restore.
    /// The restore copies the checkpoint's object headers back, which would silently drop the flag
    /// while caches that rely on it (mutation bumps `Vm::proto_epoch`) stay warm.
    pub(crate) ckpt_proto_journal: Vec<u32>,
}

impl Default for Heap {
    fn default() -> Self {
        Self::new()
    }
}

impl Heap {
    pub fn new() -> Self {
        let mut heap = Self {
            heap_id: next_heap_id(),
            // Fixed 4M-object (`256 MiB` VA, 0 B physical RSS until touched) mmap arena on 64-bit Unix;
            // base pointer stays invariant for JIT inline paths without per-call reloads.
            objects: ObjectsArena::new(),
            overflow_slots: Vec::with_capacity(64),
            overflow_headers: Vec::with_capacity(64),
            // Startup interns ~392 strings + 128 pinned ASCII chars: 768 avoids startup reallocs.
            strings: Vec::with_capacity(768),
            str_intern: FxHashMap::with_capacity_and_hasher(768, Default::default()),
            arrays: Vec::with_capacity(32),
            array_headers: Vec::with_capacity(32),
            array_sparse_lengths: FxHashMap::default(),
            template_cache: FxHashMap::default(),
            arguments_map: FxHashMap::default(),
            private_elements: FxHashMap::default(),
            closures: Vec::new(),
            closure_headers: Vec::new(),
            upvalues: Vec::new(),
            // Startup installs ~450 built-in native functions: 512 avoids 1 startup realloc.
            native_fns: Vec::with_capacity(512),
            bound_fns: Vec::new(),
            maps: Vec::with_capacity(4),
            sets: Vec::new(),
            dates: Vec::new(),
            regexps: Vec::new(),
            regexp_compiled: Vec::new(),
            charged_regexp_inners: FxHashMap::default(),
            regexp_accounting_gen: 0,
            regexp_match_shape: 0,
            errors: Vec::new(),
            prepared_error_stacks: FxHashMap::default(),
            promises: Vec::new(),
            iters: Vec::new(),
            generators: Vec::new(),
            bigints: Vec::with_capacity(4),
            array_buffers: Vec::new(),
            typed_arrays: Vec::new(),
            typed_array_headers: Vec::new(),
            data_views: Vec::new(),
            data_view_headers: Vec::new(),
            proxies: Vec::new(),
            weak_maps: Vec::new(),
            weak_sets: Vec::new(),
            weak_refs: Vec::new(),
            module_namespaces: Vec::new(),
            symbols: Vec::with_capacity(16),
            accessors: FxHashMap::default(),
            accessor_atoms_bloom: 0,
            accessors_tracked_len: 0,
            accessors_gen: 0,
            shapes: ShapeTable::new(),
            object_proto: INVALID_OBJ,
            array_proto: INVALID_OBJ,
            function_proto: INVALID_OBJ,
            string_proto: INVALID_OBJ,
            number_proto: INVALID_OBJ,
            map_proto: INVALID_OBJ,
            set_proto: INVALID_OBJ,
            date_proto: INVALID_OBJ,
            regexp_proto: INVALID_OBJ,
            error_proto: INVALID_OBJ,
            type_error_proto: INVALID_OBJ,
            reference_error_proto: INVALID_OBJ,
            range_error_proto: INVALID_OBJ,
            syntax_error_proto: INVALID_OBJ,
            uri_error_proto: INVALID_OBJ,
            eval_error_proto: INVALID_OBJ,
            promise_proto: INVALID_OBJ,
            iterator_proto: INVALID_OBJ,
            async_iterator_proto: INVALID_OBJ,
            generator_proto: INVALID_OBJ,
            generator_fn_proto: INVALID_OBJ,
            async_fn_proto: INVALID_OBJ,
            async_generator_proto: INVALID_OBJ,
            async_generator_fn_proto: INVALID_OBJ,
            boolean_proto: INVALID_OBJ,
            symbol_proto: INVALID_OBJ,
            bigint_proto: INVALID_OBJ,
            array_buffer_proto: INVALID_OBJ,
            shared_array_buffer_proto: INVALID_OBJ,
            typed_array_proto: INVALID_OBJ,
            typed_array_protos: [INVALID_OBJ; TypedArrayKind::COUNT],
            data_view_proto: INVALID_OBJ,
            weak_map_proto: INVALID_OBJ,
            weak_set_proto: INVALID_OBJ,
            weak_ref_proto: INVALID_OBJ,
            finalization_registry_proto: INVALID_OBJ,
            suppressed_error_proto: INVALID_OBJ,
            disposable_stack_proto: INVALID_OBJ,
            async_disposable_stack_proto: INVALID_OBJ,
            finalization_registries: Vec::new(),
            finalization_registry_by_oid: FxHashMap::default(),
            pending_finalizers: Vec::new(),
            disposable_stacks: Vec::new(),
            disposable_stack_by_oid: FxHashMap::default(),
            plain_root_shape: 0,
            array_root_shape: 0,
            fn_root_shape: 0,
            map_root_shape: 0,
            set_root_shape: 0,
            date_root_shape: 0,
            regexp_root_shape: 0,
            error_root_shape: 0,
            type_error_root_shape: 0,
            reference_error_root_shape: 0,
            range_error_root_shape: 0,
            syntax_error_root_shape: 0,
            uri_error_root_shape: 0,
            eval_error_root_shape: 0,
            promise_root_shape: 0,
            iterator_root_shape: 0,
            arr_iter_root_shape: 0,
            generator_root_shape: 0,
            generator_fn_root_shape: 0,
            async_generator_root_shape: 0,
            async_generator_fn_root_shape: 0,
            array_buffer_root_shape: 0,
            shared_array_buffer_root_shape: 0,
            typed_array_root_shapes: [0; TypedArrayKind::COUNT],
            data_view_root_shape: 0,
            weak_map_root_shape: 0,
            weak_set_root_shape: 0,
            weak_ref_root_shape: 0,
            iter_result_shape: 0,
            bigint_zero_id: 0,
            bigint_one_id: 1,
            has_heap_bigints: false,
            free_objects: Vec::new(),
            free_arrays: Vec::new(),
            free_overflow: Vec::new(),
            free_strings: Vec::new(),
            free_closures: Vec::new(),
            free_upvalues: Vec::new(),
            free_maps: Vec::new(),
            free_sets: Vec::new(),
            free_dates: Vec::new(),
            free_regexps: Vec::new(),
            free_errors: Vec::new(),
            free_promises: Vec::new(),
            free_iters: Vec::new(),
            free_generators: Vec::new(),
            free_bigints: Vec::new(),
            free_array_buffers: Vec::new(),
            free_typed_arrays: Vec::new(),
            free_data_views: Vec::new(),
            free_proxies: Vec::new(),
            free_weak_maps: Vec::new(),
            free_weak_sets: Vec::new(),
            free_weak_refs: Vec::new(),
            free_module_namespaces: Vec::new(),
            free_bound_fns: Vec::new(),
            free_native_fns: Vec::new(),
            proto_oids: Vec::new(),
            alloc_since_gc: 0,
            max_heap_bytes: 0,
            max_string_bytes: 0,
            max_regexp_steps: 0,
            max_bigint_bits: 0,
            allocated_bytes: 0,
            peak_allocated_bytes: 0,
            oom_triggered: false,
            bytes_since_gc: 0,
            gc_byte_budget: 0,
            tracked_collection_bytes: 0,
            strong_collection_bytes: 0,
            base_shape_bytes: 0,
            tracked_shape_bytes: 0,
            base_interner_bytes: 0,
            tracked_interner_bytes: 0,
            shape_slot_overflow: false,
            has_proxy_proto: false,
            total_gc_runs: 0,
            total_freed_objects: 0,
            total_freed_strings: 0,
            str_l1: alloc_str_l1(),
            str_buf_pool: [Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            str_pool_demand_mask: 0,
            has_str_slices: false,
            checkpoint_strings_len: std::sync::atomic::AtomicUsize::new(0),
            shape_keys_cache: FxHashMap::default(),
            shape_own_keys_cache: FxHashMap::default(),
            shape_enum_keys_cache: FxHashMap::default(),
            ascii_char_sids: [0u32; 128],
            clean_spread_shapes: FxHashSet::default(),
            gc_scratch: crate::gc::GcScratch::default(),
            ckpt_obj_wm: 0,
            ckpt_proto_journal: Vec::new(),
        };
        // String 0 is always empty string ""
        heap.strings.push(JsStr::EMPTY);
        heap.str_intern.insert(JsStr::EMPTY, 0);
        // Array 0 is the permanently reserved immutable Copy-on-Write shared empty array header.
        heap.arrays.push(Vec::new());
        heap.array_headers.push(ArrayHeader {
            ptr: std::ptr::NonNull::dangling().as_ptr(),
            len: 0,
        });
        // Strings 1..=128 are the permanently GC-rooted single-byte ASCII table (0x00..=0x7F).
        for b in 0u8..128u8 {
            let buf = [b];
            let s = unsafe { std::str::from_utf8_unchecked(&buf) };
            let js = JsStr::from_str_inline(s);
            let sid = heap.strings.len() as u32;
            heap.strings.push(js.clone());
            heap.str_intern.insert(js, sid);
            heap.ascii_char_sids[b as usize] = sid;
        }
        // BigInt 0 is always `0n` and BigInt 1 is always `1n` (pinned GC roots)
        heap.bigint_zero_id = heap.alloc_bigint(BigIntVal::zero());
        heap.bigint_one_id = heap.alloc_bigint(BigIntVal::from_u64(1));
        heap.gc_scratch.accessor_bloom_ext_gen = 0;
        heap.alloc_since_gc = 0;
        heap
    }

    /// Fast check whether adding `extra_bytes` would exceed `max_heap_bytes` (`0` = unlimited).
    #[inline(always)]
    pub fn would_exceed_memory_limit(&self, extra_bytes: usize) -> bool {
        self.max_heap_bytes != 0
            && self.allocated_bytes.saturating_add(extra_bytes) > self.max_heap_bytes
    }

    /// Record `bytes` allocated when a sandbox memory limit is active (`max_heap_bytes != 0`).
    #[inline(always)]
    pub fn charge_bytes(&mut self, bytes: usize) {
        if self.max_heap_bytes != 0 {
            self.charge_bytes_cold(bytes);
        }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn charge_bytes_cold(&mut self, bytes: usize) {
        let next = self.allocated_bytes.saturating_add(bytes);
        self.allocated_bytes = next;
        if next > self.peak_allocated_bytes {
            self.peak_allocated_bytes = next;
        }
        self.bytes_since_gc = self.bytes_since_gc.saturating_add(bytes);
        let limit = self.max_heap_bytes;
        if next > limit {
            if !self.oom_triggered {
                self.oom_triggered = true;
                if self.alloc_since_gc < (usize::MAX / 2) {
                    self.alloc_since_gc = usize::MAX / 2;
                }
            }
        } else {
            let budget = if self.gc_byte_budget != 0 {
                self.gc_byte_budget
            } else {
                (limit / 4).max(65_536)
            };
            if self.bytes_since_gc >= budget && self.alloc_since_gc < (usize::MAX / 2) {
                self.alloc_since_gc = usize::MAX / 2;
            }
        }
    }

    /// Release `bytes` reclaimed during GC sweep or buffer drop.
    #[inline(always)]
    pub fn release_bytes(&mut self, bytes: usize) {
        if self.max_heap_bytes != 0 {
            self.allocated_bytes = self.allocated_bytes.saturating_sub(bytes);
        }
    }

    /// Current backing bytes of dynamic collections (`maps`, `sets`, `weak_maps`, `weak_sets`, `accessors`).
    /// `strong_collection_bytes` already holds the `maps` + `sets` share; weak collections are few
    /// and still walked.
    pub fn live_collection_bytes(&self) -> usize {
        let mut total = self.strong_collection_bytes;
        for wm in &self.weak_maps {
            total = total.saturating_add(wm.entries.capacity().saturating_mul(24));
        }
        for ws in &self.weak_sets {
            total = total.saturating_add(ws.items.capacity().saturating_mul(16));
        }
        total = total.saturating_add(self.accessors.capacity().saturating_mul(32));
        total
    }

    /// Walk every `maps` / `sets` slot (free slots included: they keep recycled capacity).
    pub(crate) fn count_strong_collection_bytes(&self) -> usize {
        let maps = self
            .maps
            .iter()
            .fold(0usize, |sum, m| sum.saturating_add(m.backing_bytes()));
        self.sets
            .iter()
            .fold(maps, |sum, s| sum.saturating_add(s.backing_bytes()))
    }

    /// Whether the running Map/Set byte total equals a full recount (test hook).
    #[doc(hidden)]
    pub fn collection_accounting_is_exact(&self) -> bool {
        self.strong_collection_bytes == self.count_strong_collection_bytes()
    }

    /// Resynchronize `strong_collection_bytes` after `maps` / `sets` changed wholesale.
    #[cold]
    #[inline(never)]
    pub(crate) fn recount_strong_collection_bytes(&mut self) {
        if self.max_heap_bytes != 0 {
            self.strong_collection_bytes = self.count_strong_collection_bytes();
        }
    }

    /// Run `f`, which may resize `maps[mid]`, and account for the size difference.
    #[inline(always)]
    pub(crate) fn track_map_resize<R>(
        vm: &mut crate::vm::Vm,
        mid: usize,
        f: impl FnOnce(&mut crate::vm::Vm) -> R,
    ) -> R {
        if vm.heap.max_heap_bytes == 0 {
            return f(vm);
        }
        let before = vm.heap.maps[mid].backing_bytes();
        let out = f(vm);
        let after = vm.heap.maps[mid].backing_bytes();
        vm.heap.collection_resized(before, after);
        out
    }

    /// Run `f`, which may resize `sets[sid]`, and account for the size difference.
    #[inline(always)]
    pub(crate) fn track_set_resize<R>(
        vm: &mut crate::vm::Vm,
        sid: usize,
        f: impl FnOnce(&mut crate::vm::Vm) -> R,
    ) -> R {
        if vm.heap.max_heap_bytes == 0 {
            return f(vm);
        }
        let before = vm.heap.sets[sid].backing_bytes();
        let out = f(vm);
        let after = vm.heap.sets[sid].backing_bytes();
        vm.heap.collection_resized(before, after);
        out
    }

    #[inline(always)]
    fn collection_resized(&mut self, before: usize, after: usize) {
        self.strong_collection_bytes = self
            .strong_collection_bytes
            .saturating_add(after)
            .saturating_sub(before);
    }

    /// Reconcile dynamic collection growth (`Map.set`, `Set.add`, `WeakMap.set`, `WeakSet.add`)
    /// into `allocated_bytes` when a sandbox memory limit is active. Returns `true` if OOM triggered.
    #[inline(always)]
    pub fn sync_dynamic_collection_bytes(&mut self) -> bool {
        if self.max_heap_bytes == 0 {
            return false;
        }
        self.sync_dynamic_collection_bytes_cold()
    }

    #[cold]
    #[inline(never)]
    fn sync_dynamic_collection_bytes_cold(&mut self) -> bool {
        let cur = self.live_collection_bytes();
        let prev = self.tracked_collection_bytes;
        self.tracked_collection_bytes = cur;
        if cur > prev {
            self.charge_bytes_cold(cur - prev);
        } else if prev > cur {
            self.release_bytes(prev - cur);
        }
        self.oom_triggered
    }

    #[cold]
    #[inline(never)]
    pub fn grow_objects(&mut self) {
        let cap = self.objects.capacity();
        let additional = if self.objects.is_fixed_mmap() {
            // Exceeded fixed mmap reservation: migrate to Vec fallback with bounded step.
            cap.min(1_048_576).max(1)
        } else if cap >= 4096 {
            cap.saturating_mul(3)
        } else {
            (cap.saturating_mul(3)).max(4608)
        };
        self.objects.reserve(additional);
    }

    #[cold]
    #[inline(never)]
    fn grow_strings(&mut self) {
        let cap = self.strings.capacity();
        let additional = if cap >= 4096 {
            cap.saturating_mul(3)
        } else {
            cap.max(2048)
        };
        self.strings.reserve(additional);
    }

    #[cold]
    #[inline(never)]
    fn grow_arrays(&mut self) {
        let cap = self.arrays.capacity();
        let additional = if cap >= 2048 {
            cap.saturating_mul(3)
        } else {
            cap.max(1024)
        };
        self.arrays.reserve(additional);
        self.array_headers.reserve(additional);
    }

    #[inline(always)]
    fn alloc_string_slot(&mut self, js: JsStr) -> u32 {
        self.alloc_since_gc += 1;
        if self.max_heap_bytes != 0 {
            self.charge_bytes_cold(std::mem::size_of::<JsStr>() + js.heap_bytes());
        }
        if let Some(id) = self.free_strings.pop() {
            // SAFETY: every id pushed to `free_strings` came from `0..self.strings.len()`.
            unsafe {
                *self.strings.get_unchecked_mut(id as usize) = js;
            }
            id
        } else {
            let id = self.strings.len();
            if id == self.strings.capacity() {
                self.grow_strings();
            }
            unsafe {
                std::ptr::write(self.strings.as_mut_ptr().add(id), js);
                self.strings.set_len(id + 1);
            }
            id as u32
        }
    }

    /// Returns `(set_index_0_1023, non_zero_tag32)` hashing ALL bytes of `1..=32B` strings
    /// (covering middle bytes `8..16` and `16..24` so ISO-8601 dates `"2026-MM-DDT10:30:00.000Z"`
    /// and similar fixed-prefix/suffix strings distribute uniformly without collisions).
    /// Branch-light inline equality for `1..=24B` byte slices (eliminates `libc::bcmp` call on `str_l1` hits).
    #[inline(always)]
    fn eq_short_str_bytes(a: &[u8], b: &[u8]) -> bool {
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
                let a0 = (pa as *const u64).read_unaligned();
                let b0 = (pb as *const u64).read_unaligned();
                let a1 = (pa.add(8) as *const u64).read_unaligned();
                let b1 = (pb.add(8) as *const u64).read_unaligned();
                let a2 = (pa.add(len - 8) as *const u64).read_unaligned();
                let b2 = (pb.add(len - 8) as *const u64).read_unaligned();
                return ((a0 ^ b0) | (a1 ^ b1) | (a2 ^ b2)) == 0;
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

    #[inline(always)]
    fn str_l1_slot_tag(b: &[u8]) -> (usize, u32) {
        let len = b.len();
        debug_assert!(len > 0 && len <= STR_INTERN_MAX_LEN);
        let mut x = if len >= 8 {
            // SAFETY: `len >= 8` guarantees `[0..8]` and `[len-8..len]` are in-bounds.
            let a = u64::from_ne_bytes(unsafe { *(b.as_ptr() as *const [u8; 8]) });
            let c = u64::from_ne_bytes(unsafe { *(b.as_ptr().add(len - 8) as *const [u8; 8]) });
            let mut v = a.wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ c.rotate_left(19) ^ (len as u64);
            if len > 16 {
                let m1 = u64::from_ne_bytes(unsafe { *(b.as_ptr().add(8) as *const [u8; 8]) });
                v = v.wrapping_mul(0x94D0_49BB_1331_11EB) ^ m1;
            }
            v
        } else if len >= 4 {
            // SAFETY: `len >= 4` guarantees `[0..4]` and `[len-4..len]` are in-bounds.
            let a = u32::from_ne_bytes(unsafe { *(b.as_ptr() as *const [u8; 4]) }) as u64;
            let c = u32::from_ne_bytes(unsafe { *(b.as_ptr().add(len - 4) as *const [u8; 4]) }) as u64;
            ((a << 32) | c) ^ ((len as u64) << 16)
        } else {
            ((b[0] as u64) << 16)
                | ((b[len >> 1] as u64) << 8)
                | (b[len - 1] as u64)
                | ((len as u64) << 24)
        };
        x = (x ^ (x >> 30)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        x ^= x >> 27;
        let slot = ((x >> 22) as usize) & 1023;
        let tag = (((x >> 32) as u32) & 0xFFFF_FF00) | (len as u32);
        (slot, tag)
    }

    #[inline(always)]
    fn insert_str_l1(&mut self, slot: usize, tag: u32, id: u32) {
        let entry = ((tag as u64) << 32) | (id as u64);
        let b = &mut self.str_l1[slot];
        b[3] = b[2];
        b[2] = b[1];
        b[1] = b[0];
        b[0] = entry;
    }

    #[inline(always)]
    fn lookup_str_l1(&mut self, sb: &[u8], slot: usize, tag: u32) -> Option<u32> {
        let bucket = self.str_l1[slot];
        let e0 = bucket[0];
        if (e0 >> 32) as u32 == tag {
            let id = e0 as u32;
            if Self::eq_short_str_bytes(
                unsafe { self.strings.get_unchecked(id as usize) }.as_bytes(),
                sb,
            ) {
                return Some(id);
            }
        }
        let e1 = bucket[1];
        if (e1 >> 32) as u32 == tag {
            let id = e1 as u32;
            if Self::eq_short_str_bytes(
                unsafe { self.strings.get_unchecked(id as usize) }.as_bytes(),
                sb,
            ) {
                self.str_l1[slot] = [e1, e0, bucket[2], bucket[3]];
                return Some(id);
            }
        }
        let e2 = bucket[2];
        if (e2 >> 32) as u32 == tag {
            let id = e2 as u32;
            if Self::eq_short_str_bytes(
                unsafe { self.strings.get_unchecked(id as usize) }.as_bytes(),
                sb,
            ) {
                self.str_l1[slot] = [e2, e0, e1, bucket[3]];
                return Some(id);
            }
        }
        let e3 = bucket[3];
        if (e3 >> 32) as u32 == tag {
            let id = e3 as u32;
            if Self::eq_short_str_bytes(
                unsafe { self.strings.get_unchecked(id as usize) }.as_bytes(),
                sb,
            ) {
                self.str_l1[slot] = [e3, e0, e1, e2];
                return Some(id);
            }
        }
        None
    }

    #[inline(never)]
    fn alloc_str_intern_miss(&mut self, s: &str, l1_slot: usize, l1_tag: u32) -> u32 {
        if JsStr::fits_inline(s.as_bytes()) {
            let key_js = JsStr::from_str_inline(s);
            let id = match self.str_intern.entry(key_js) {
                std::collections::hash_map::Entry::Occupied(e) => *e.get(),
                std::collections::hash_map::Entry::Vacant(v) => {
                    let slot_js = v.key().clone();
                    self.alloc_since_gc += 1;
                    let id = if let Some(fid) = self.free_strings.pop() {
                        unsafe {
                            *self.strings.get_unchecked_mut(fid as usize) = slot_js;
                        }
                        fid
                    } else {
                        let idx = self.strings.len();
                        if idx == self.strings.capacity() {
                            let additional = self.strings.capacity().max(2048);
                            self.strings.reserve(additional);
                        }
                        unsafe {
                            std::ptr::write(self.strings.as_mut_ptr().add(idx), slot_js);
                            self.strings.set_len(idx + 1);
                        }
                        idx as u32
                    };
                    v.insert(id);
                    if self.max_heap_bytes != 0 {
                        self.charge_bytes_cold(std::mem::size_of::<JsStr>() + 40);
                    }
                    id
                }
            };
            self.insert_str_l1(l1_slot, l1_tag, id);
            return id;
        }
        if let Some(&id) = self.str_intern.get(s) {
            self.insert_str_l1(l1_slot, l1_tag, id);
            return id;
        }
        let slot_js = JsStr::from_str_heap_pooled(
            &mut self.str_buf_pool,
            &mut self.str_pool_demand_mask,
            s,
        );
        let key_js = JsStr::from_str_heap_pooled(
            &mut self.str_buf_pool,
            &mut self.str_pool_demand_mask,
            s,
        );
        let id = self.alloc_string_slot(slot_js);
        if self.max_heap_bytes != 0 {
            self.charge_bytes_cold(40 + key_js.heap_bytes());
        }
        self.str_intern.insert(key_js, id);
        self.insert_str_l1(l1_slot, l1_tag, id);
        id
    }

    /// Direct canonical interning for a known-ASCII `1..=24B` subslice of `self.strings[input_sid]`
    /// (and safe zero-copy `0xFE` / `0xFD` fallback for `25..=32B` legacy callers),
    /// called after a caller-side L1 cache miss.
    #[inline(never)]
    pub fn alloc_short_ascii_slice_interned(
        &mut self,
        input_sid: u32,
        start: usize,
        end: usize,
    ) -> u32 {
        let slen = end - start;
        debug_assert!(slen > 0);
        if slen <= JS_STR_INLINE_ASCII_CAP {
            // SAFETY: caller guarantees `input_sid` is ASCII (`<= 24B` ASCII ALWAYS fits inline!).
            let key_js = unsafe {
                let ptr = self
                    .strings
                    .get_unchecked(input_sid as usize)
                    .as_bytes()
                    .as_ptr()
                    .add(start);
                let seg = std::str::from_utf8_unchecked(std::slice::from_raw_parts(ptr, slen));
                JsStr::from_str_inline(seg)
            };
            return match self.str_intern.entry(key_js) {
                std::collections::hash_map::Entry::Occupied(e) => *e.get(),
                std::collections::hash_map::Entry::Vacant(v) => {
                    let slot_js = v.key().clone();
                    self.alloc_since_gc += 1;
                    let id = if let Some(fid) = self.free_strings.pop() {
                        unsafe {
                            *self.strings.get_unchecked_mut(fid as usize) = slot_js;
                        }
                        fid
                    } else {
                        let idx = self.strings.len();
                        if idx == self.strings.capacity() {
                            let additional = self.strings.capacity().max(2048);
                            self.strings.reserve(additional);
                        }
                        unsafe {
                            std::ptr::write(self.strings.as_mut_ptr().add(idx), slot_js);
                            self.strings.set_len(idx + 1);
                        }
                        idx as u32
                    };
                    v.insert(id);
                    if self.max_heap_bytes != 0 {
                        self.charge_bytes_cold(std::mem::size_of::<JsStr>() + 40);
                    }
                    id
                }
            };
        }
        // `slen > 24` (`25..=32B` from legacy `<= 32` L1 callers): zero-copy `0xFE` slice or `0xFD` arena!
        self.alloc_str_slice_from_parent(input_sid, start, end)
    }

    #[inline(never)]
    fn alloc_string_intern_miss(&mut self, s: String, l1_slot: usize, l1_tag: u32) -> u32 {
        if let Some(&id) = self.str_intern.get(s.as_str()) {
            self.insert_str_l1(l1_slot, l1_tag, id);
            return id;
        }
        let (slot_js, key_js) = if JsStr::fits_inline(s.as_bytes()) {
            let js = JsStr::from_str_inline(s.as_str());
            let copy = js.clone();
            (js, copy)
        } else {
            let key_js = JsStr::from_str_heap_pooled(
                &mut self.str_buf_pool,
                &mut self.str_pool_demand_mask,
                s.as_str(),
            );
            // Steal the caller's owned `String` directly for `heap.strings` (saves 1 malloc + 1 free)!
            let slot_js = JsStr::steal_heap_string(s);
            (slot_js, key_js)
        };
        let id = self.alloc_string_slot(slot_js);
        if self.max_heap_bytes != 0 {
            self.charge_bytes_cold(40 + key_js.heap_bytes());
        }
        self.str_intern.insert(key_js, id);
        self.insert_str_l1(l1_slot, l1_tag, id);
        id
    }

    /// Allocate a `> 24B` UTF-8 string directly inside `StringBumpArena` (`0xFD` `JsStrArenaRepr`)
    /// via a 3-instruction bump pointer (ZERO `libc::malloc`, ZERO per-string `free()`).
    /// Strings `<= 24B` delegate to canonical inline interning (`alloc_str`) to preserve `Map`/`Set`
    /// raw-`sid` fast-path invariants; oversized strings exceeding the arena chunk cap fall back to `0xFF`.
    #[inline]
    pub fn alloc_str_arena(&mut self, bytes: &[u8], is_ascii: bool) -> u32 {
        debug_assert!(std::str::from_utf8(bytes).is_ok());
        let len = bytes.len();
        if len == 0 {
            return 0;
        }
        if len == 1 && bytes[0] < 128 {
            return self.ascii_char_sids[bytes[0] as usize];
        }
        if len <= STR_INTERN_MAX_LEN {
            let s = unsafe { std::str::from_utf8_unchecked(bytes) };
            return self.alloc_str(s);
        }
        let ascii_flag = if is_ascii || is_ascii_simd(bytes) { 1 } else { 2 };
        if let Some((ptr, chunk_idx)) = self
            .gc_scratch
            .str_arena
            .alloc_bytes(bytes, self.max_heap_bytes)
        {
            let js = unsafe { JsStr::from_arena_raw(ptr, len as u32, chunk_idx, ascii_flag) };
            let sid = self.alloc_string_slot(js);
            self.gc_scratch.str_arena.record_sid(sid as usize);
            return sid;
        }
        let s = unsafe { std::str::from_utf8_unchecked(bytes) };
        let js = JsStr::from_str_heap_pooled_with_ascii(
            &mut self.str_buf_pool,
            &mut self.str_pool_demand_mask,
            s,
            ascii_flag,
        );
        self.alloc_string_slot(js)
    }

    /// Current `StringBumpArena` telemetry: `(alloc_count, total_bytes_used, capacity_bytes)`.
    #[inline]
    pub fn string_arena_stats(&self) -> (usize, usize, usize) {
        (
            self.gc_scratch.str_arena.alloc_count,
            self.gc_scratch.str_arena.total_bytes_used,
            self.gc_scratch.str_arena.capacity_bytes(),
        )
    }

    #[inline]
    pub fn alloc_str(&mut self, s: &str) -> u32 {
        let len = s.len();
        if len == 0 {
            return 0;
        }
        if len == 1 {
            let b = unsafe { *s.as_bytes().get_unchecked(0) };
            if b < 128 {
                return self.ascii_char_sids[b as usize];
            }
        }
        if len <= STR_INTERN_MAX_LEN {
            let sb = s.as_bytes();
            let (slot, tag) = Self::str_l1_slot_tag(sb);
            if let Some(id) = self.lookup_str_l1(sb, slot, tag) {
                return id;
            }
            return self.alloc_str_intern_miss(s, slot, tag);
        }
        if len <= STRING_ARENA_AUTO_MAX_LEN {
            return self.alloc_str_arena(s.as_bytes(), false);
        }
        let js = JsStr::from_str_heap_pooled(
            &mut self.str_buf_pool,
            &mut self.str_pool_demand_mask,
            s,
        );
        self.alloc_string_slot(js)
    }

    #[inline]
    pub fn alloc_string(&mut self, s: String) -> u32 {
        let len = s.len();
        if len == 0 {
            return 0;
        }
        if len == 1 {
            let b = unsafe { *s.as_bytes().get_unchecked(0) };
            if b < 128 {
                return self.ascii_char_sids[b as usize];
            }
        }
        if len <= STR_INTERN_MAX_LEN {
            let sb = s.as_bytes();
            let (slot, tag) = Self::str_l1_slot_tag(sb);
            if let Some(id) = self.lookup_str_l1(sb, slot, tag) {
                return id;
            }
            return self.alloc_string_intern_miss(s, slot, tag);
        }
        self.alloc_string_slot(JsStr::steal_heap_string(s))
    }

    /// Allocate a string directly into `heap.strings` without probing or inserting into `str_intern`.
    /// Strings `<= 23` UTF-8 bytes (and `24` bytes ending in ASCII) are stored inline with ZERO `malloc`;
    /// `25..=512B` strings use `StringBumpArena` (`0xFD`) with ZERO `malloc`.
    ///
    /// A string of up to `STR_INTERN_MAX_LEN` bytes that JS can see must go through
    /// [`Self::alloc_str`] instead: `Map`/`Set` keys and the short-string caches rely on it having
    /// a single ID.
    #[inline]
    pub fn alloc_str_uninterned(&mut self, s: &str) -> u32 {
        if s.is_empty() {
            return 0;
        }
        let bytes = s.as_bytes();
        if JsStr::fits_inline(bytes) {
            return self.alloc_string_slot(JsStr::from_str_inline(s));
        }
        if bytes.len() > STR_INTERN_MAX_LEN && bytes.len() <= STRING_ARENA_AUTO_MAX_LEN {
            return self.alloc_str_arena(bytes, false);
        }
        let js = JsStr::from_str_heap_pooled(
            &mut self.str_buf_pool,
            &mut self.str_pool_demand_mask,
            s,
        );
        self.alloc_string_slot(js)
    }

    /// Zero-copy-capable slice allocator for `self.strings[input_sid][start..end]`:
    /// - Empty -> `0`
    /// - 1-byte ASCII -> pinned `ascii_char_sids[b]` (zero alloc, zero hash!)
    /// - Full string -> `input_sid`
    /// - `>= 48B` -> depth-1 zero-copy `0xFE` slice (`alloc_str_slice_from_parent`)
    /// - `<= 32B` -> canonical interned inline/short string
    #[inline]
    pub fn alloc_str_slice(&mut self, input_sid: u32, start: usize, end: usize) -> u32 {
        let slice_len = end - start;
        if slice_len == 0 {
            return 0;
        }
        if slice_len == 1 {
            let b = unsafe {
                *self
                    .strings
                    .get_unchecked(input_sid as usize)
                    .as_bytes()
                    .get_unchecked(start)
            };
            if b < 128 {
                return self.ascii_char_sids[b as usize];
            }
        }
        self.alloc_str_slice_from_parent(input_sid, start, end)
    }

    /// Allocate a depth-1 zero-copy `0xFE` slice of `self.strings[parent_sid][byte_start..byte_end]`
    /// when eligible (`slice_len >= 48`, `0xFF`/`0xFE` parent resolving to a `0xFF` root with
    /// `root_len <= 65_536 || slice_len * 4 >= root_len`), or fall back to canonical interning (`<= 32B`)
    /// / pooled heap copy (`33..=47B` or giant-root tiny slices).
    ///
    /// Caller must ensure `byte_start <= byte_end <= parent.len()` on valid UTF-8 char boundaries.
    #[inline]
    pub fn alloc_str_slice_from_parent(
        &mut self,
        parent_sid: u32,
        byte_start: usize,
        byte_end: usize,
    ) -> u32 {
        let slice_len = byte_end - byte_start;
        if slice_len == 0 {
            return 0;
        }
        let parent = &self.strings[parent_sid as usize];
        let parent_len = parent.len();
        debug_assert!(byte_start <= byte_end && byte_end <= parent_len);
        debug_assert!(
            parent.as_str().is_char_boundary(byte_start)
                && parent.as_str().is_char_boundary(byte_end)
        );
        if slice_len == parent_len {
            return parent_sid;
        }
        if slice_len <= STR_INTERN_MAX_LEN {
            let mut stack = std::mem::MaybeUninit::<[u8; STR_INTERN_MAX_LEN]>::uninit();
            let seg = unsafe {
                let dst = stack.as_mut_ptr() as *mut u8;
                let src = parent.as_bytes().as_ptr().add(byte_start);
                std::ptr::copy_nonoverlapping(src, dst, slice_len);
                std::str::from_utf8_unchecked(std::slice::from_raw_parts(dst, slice_len))
            };
            return self.alloc_str(seg);
        }
        let parent_ascii = parent.ascii_flag_raw();
        if slice_len >= JS_STR_SLICE_MIN_LEN && !parent.is_inline() {
            let root_sid = parent.slice_owner_sid().unwrap_or(parent_sid);
            let root = &self.strings[root_sid as usize];
            if root.is_heap() || root.is_arena() {
                let root_len = if root.is_heap() {
                    root.heap_filled_len().max(root.len())
                } else {
                    root.len()
                };
                if root_len <= JS_STR_SLICE_MAX_UNCOND_ROOT
                    || slice_len.saturating_mul(4) >= root_len
                {
                    let ascii_flag = if parent_ascii == 1 || root.ascii_flag_raw() == 1 {
                        1
                    } else {
                        0
                    };
                    let ptr = unsafe {
                        self.strings
                            .get_unchecked(parent_sid as usize)
                            .as_bytes()
                            .as_ptr()
                            .add(byte_start)
                    };
                    let js =
                        unsafe { JsStr::from_slice_raw(ptr, slice_len as u32, root_sid, ascii_flag) };
                    self.has_str_slices = true;
                    return self.alloc_string_slot(js);
                }
            }
        }
        let ascii_flag = if parent_ascii == 1 { 1 } else { 0 };
        let sub = &self.strings[parent_sid as usize].as_str()[byte_start..byte_end];
        let js = JsStr::from_str_heap_pooled_with_ascii(
            &mut self.str_buf_pool,
            &mut self.str_pool_demand_mask,
            sub,
            ascii_flag,
        );
        self.alloc_string_slot(js)
    }

    /// Allocate a substring slice `heap.strings[src_sid][start..end]` directly without `str_intern`
    /// or any intermediate `Box<str>`/`String` for inline-eligible slices (using depth-1 zero-copy
    /// `0xFE` slices for `>= 48B` substrings when root pinning criteria are met).
    #[inline]
    pub fn alloc_str_slice_uninterned(&mut self, src_sid: u32, start: usize, end: usize) -> u32 {
        let slen = end - start;
        if slen == 0 {
            return 0;
        }
        debug_assert!(slen > STR_INTERN_MAX_LEN);
        let src = &self.strings[src_sid as usize];
        if slen == src.len() {
            return src_sid;
        }
        if slen >= JS_STR_SLICE_MIN_LEN {
            return self.alloc_str_slice_from_parent(src_sid, start, end);
        }
        let js = JsStr::from_str_val_pooled(
            &mut self.str_buf_pool,
            &mut self.str_pool_demand_mask,
            &src.as_str()[start..end],
        );
        self.alloc_string_slot(js)
    }

    /// Allocate `strings[s_sid][..prefix_len] + strings[r_sid] + strings[s_sid][tail_start..]`
    /// directly into a pooled buffer (`str_buf_pool`) with ZERO intermediate heap allocation!
    #[inline]
    pub fn alloc_replace_3part_pooled(
        &mut self,
        s_sid: u32,
        prefix_len: usize,
        r_sid: u32,
        tail_start: usize,
        known_ascii: bool,
    ) -> u32 {
        let s_len = self.strings[s_sid as usize].len();
        let r_len = self.strings[r_sid as usize].len();
        let tail_len = s_len - tail_start;
        let exact_len = prefix_len + r_len + tail_len;
        if exact_len == 0 {
            return 0;
        }
        // Zero-copy slice fast path when stripping a prefix or suffix (`r_len == 0`):
        // avoids allocating & copying multi-KB buffers for `s.replace(/^ +/, '')` / `s.replace(/\n+$/, '')`!
        if r_len == 0 {
            if prefix_len == 0 {
                return self.alloc_str_slice(s_sid, tail_start, s_len);
            }
            if tail_len == 0 {
                return self.alloc_str_slice(s_sid, 0, prefix_len);
            }
        }
        if exact_len <= STR_INTERN_MAX_LEN {
            let mut stack = std::mem::MaybeUninit::<[u8; STR_INTERN_MAX_LEN]>::uninit();
            unsafe {
                let dst = stack.as_mut_ptr() as *mut u8;
                let sb = self.strings.get_unchecked(s_sid as usize).as_bytes().as_ptr();
                let rb = self.strings.get_unchecked(r_sid as usize).as_bytes().as_ptr();
                std::ptr::copy_nonoverlapping(sb, dst, prefix_len);
                std::ptr::copy_nonoverlapping(rb, dst.add(prefix_len), r_len);
                std::ptr::copy_nonoverlapping(
                    sb.add(tail_start),
                    dst.add(prefix_len + r_len),
                    tail_len,
                );
                let out_s =
                    std::str::from_utf8_unchecked(std::slice::from_raw_parts(dst, exact_len));
                return self.alloc_str(out_s);
            }
        }
        if exact_len <= STRING_ARENA_AUTO_MAX_LEN {
            let arena_alloc = {
                let s_bytes = unsafe { self.strings.get_unchecked(s_sid as usize).as_bytes() };
                let r_bytes = unsafe { self.strings.get_unchecked(r_sid as usize).as_bytes() };
                self.gc_scratch.str_arena.alloc_3part_bytes(
                    &s_bytes[..prefix_len],
                    r_bytes,
                    &s_bytes[tail_start..],
                    self.max_heap_bytes,
                )
            };
            if let Some((ptr, chunk_idx)) = arena_alloc {
                let ascii_flag = if known_ascii
                    || is_ascii_simd(unsafe { std::slice::from_raw_parts(ptr, exact_len) })
                {
                    1
                } else {
                    2
                };
                let js = unsafe { JsStr::from_arena_raw(ptr, exact_len as u32, chunk_idx, ascii_flag) };
                let sid = self.alloc_string_slot(js);
                self.gc_scratch.str_arena.record_sid(sid as usize);
                return sid;
            }
        }
        let mut buf = if let Some(b) = str_pool_bucket_for_len(exact_len) {
            self.str_pool_demand_mask |= 1u8 << b;
            match self.str_buf_pool[b].pop() {
                Some(mut recycled) => {
                    debug_assert!(recycled.capacity() >= exact_len);
                    recycled.clear();
                    recycled
                }
                None => String::with_capacity(STR_POOL_CAPS[b]),
            }
        } else {
            String::with_capacity(exact_len)
        };
        unsafe {
            let sb = self.strings.get_unchecked(s_sid as usize).as_bytes().as_ptr();
            let rb = self.strings.get_unchecked(r_sid as usize).as_bytes().as_ptr();
            let v = buf.as_mut_vec();
            let dst = v.as_mut_ptr();
            std::ptr::copy_nonoverlapping(sb, dst, prefix_len);
            std::ptr::copy_nonoverlapping(rb, dst.add(prefix_len), r_len);
            std::ptr::copy_nonoverlapping(
                sb.add(tail_start),
                dst.add(prefix_len + r_len),
                tail_len,
            );
            v.set_len(exact_len);
        }
        let js = JsStr::steal_heap_string_with_ascii(buf, if known_ascii { 1 } else { 0 });
        self.alloc_string_slot(js)
    }

    /// Pop a recycled `String` buffer from `str_buf_pool` when `new_cap <= 512`, avoiding
    /// `libc::malloc`/`free` churn on promoted `0xFF` append buffers.
    #[inline]
    fn alloc_append_string_buf(&mut self, new_cap: usize) -> String {
        if let Some(b) = str_pool_bucket_for_len(new_cap) {
            self.str_pool_demand_mask |= 1u8 << b;
            if let Some(mut recycled) = self.str_buf_pool[b].pop() {
                debug_assert!(recycled.capacity() >= new_cap);
                recycled.clear();
                return recycled;
            }
            return String::with_capacity(STR_POOL_CAPS[b]);
        }
        String::with_capacity(new_cap)
    }

    /// Compute geometric `2×` capacity for a new prefix-sharing append buffer, respecting
    /// `max_heap_bytes` headroom so tight sandboxes never OOM prematurely from over-allocation.
    #[inline]
    fn append_grow_cap(&self, total: usize) -> usize {
        let doubled = total.saturating_mul(2).max(256).min(u32::MAX as usize);
        if self.max_heap_bytes == 0 {
            return doubled;
        }
        let rem = self.max_heap_bytes.saturating_sub(self.allocated_bytes);
        if doubled <= rem / 2 {
            doubled
        } else {
            total
        }
    }

    /// O(1)-amortized prefix-sharing concatenation of `self.strings[ida]` + `self.strings[idb]`:
    /// - `< 48B`: stack buffer + canonical interning (`<= 32B`) / pooled heap (`33..=47B`).
    /// - `>= 48B`: if `lhs` sits at the live tail (`offset == 0 && len == root.filled_len`) of a
    ///   post-checkpoint `0xFF` root buffer with spare capacity, appends `rhs` in place (0 malloc,
    ///   0 copy of `lhs`) and returns a 24B `0xFE` slice; on overflow freezes the old buffer and
    ///   allocates a new `2×` `0xFF` buffer so all existing aliases/snapshots stay 100% immutable!
    #[inline]
    pub fn concat_str_ids(&mut self, ida: u32, idb: u32) -> u32 {
        let lhs = unsafe { self.strings.get_unchecked(ida as usize) };
        let lhs_len = lhs.len();
        if lhs_len == 0 {
            return idb;
        }
        let rhs = unsafe { self.strings.get_unchecked(idb as usize) };
        let rhs_len = rhs.len();
        if rhs_len == 0 {
            return ida;
        }
        let lhs_is_ascii = lhs.is_ascii_fast();
        let rhs_is_ascii = rhs.is_ascii_fast();
        if !lhs_is_ascii && !rhs_is_ascii && kodra_ast::wtf16::can_fuse_boundary(lhs.as_bytes(), rhs.as_bytes()) {
            let fused = kodra_ast::wtf16::concat_fused(lhs.as_str(), rhs.as_str());
            return self.alloc_string(fused);
        }
        let total = lhs_len.checked_add(rhs_len).expect("JS string length overflow");
        if total < JS_STR_SLICE_MIN_LEN {
            let mut buf = [std::mem::MaybeUninit::<u8>::uninit(); JS_STR_SLICE_MIN_LEN];
            unsafe {
                let dst = buf.as_mut_ptr() as *mut u8;
                std::ptr::copy_nonoverlapping(lhs.as_bytes().as_ptr(), dst, lhs_len);
                std::ptr::copy_nonoverlapping(rhs.as_bytes().as_ptr(), dst.add(lhs_len), rhs_len);
                let s = std::str::from_utf8_unchecked(std::slice::from_raw_parts(dst, total));
                return self.alloc_str(s);
            }
        }
        let lhs_ptr = lhs.as_bytes().as_ptr();
        let rhs_ptr = rhs.as_bytes().as_ptr();
        let lhs_tag = unsafe { lhs.0.bytes[23] };
        let root_sid_opt = if lhs_tag == JS_STR_HEAP_TAG {
            Some(ida)
        } else if lhs_tag == JS_STR_SLICE_TAG {
            let owner = unsafe { lhs.0.slice.owner_sid };
            let owner_js = unsafe { self.strings.get_unchecked(owner as usize) };
            if owner_js.is_heap()
                && (unsafe { owner_js.0.heap.ptr } as *const u8) == lhs_ptr
            {
                Some(owner)
            } else {
                None
            }
        } else {
            None
        };
        let ckpt_wm = self
            .checkpoint_strings_len
            .load(std::sync::atomic::Ordering::Relaxed);
        let new_ascii_flag: u8 = if lhs_is_ascii && rhs_is_ascii { 1 } else { 2 };
        if let Some(root_sid) = root_sid_opt {
            if (root_sid as usize) >= ckpt_wm {
                let (root_filled, root_cap, root_appendable) = {
                    let r = unsafe { self.strings.get_unchecked(root_sid as usize) };
                    (r.heap_filled_len(), r.heap_cap(), r.heap_is_appendable())
                };
                if lhs_len == root_filled {
                    if root_appendable && total <= root_cap {
                        // O(1) in-place append into spare tail capacity -> 0 malloc, 0 lhs copy!
                        let slice_js = unsafe {
                            let root_mut = self.strings.get_unchecked_mut(root_sid as usize);
                            let dst = root_mut.0.heap.ptr.add(lhs_len);
                            std::ptr::copy_nonoverlapping(rhs_ptr, dst, rhs_len);
                            root_mut.0.heap.filled_len = (total as u32).to_ne_bytes();
                            if !rhs_is_ascii {
                                root_mut.0.heap.ascii_flag = 2;
                            }
                            JsStr::from_slice_raw(
                                root_mut.0.heap.ptr as *const u8,
                                total as u32,
                                root_sid,
                                new_ascii_flag,
                            )
                        };
                        self.has_str_slices = true;
                        return self.alloc_string_slot(slice_js);
                    }
                    // Either promoting a regular `0xFF` string into an append chain or old capacity
                    // exhausted: freeze old buffer (existing slices stay valid forever!) and allocate
                    // a fresh 2x geometric `0xFF` append buffer (reusing `str_buf_pool` when <= 512B).
                    let new_cap = self.append_grow_cap(total);
                    let mut out = self.alloc_append_string_buf(new_cap);
                    unsafe {
                        let v = out.as_mut_vec();
                        let dst = v.as_mut_ptr();
                        std::ptr::copy_nonoverlapping(lhs_ptr, dst, lhs_len);
                        std::ptr::copy_nonoverlapping(rhs_ptr, dst.add(lhs_len), rhs_len);
                        v.set_len(total);
                    }
                    return self.alloc_string_slot(JsStr::from_append_buf(
                        out,
                        new_ascii_flag,
                        true,
                    ));
                }
            }
        }
        // On a `0xFD` arena string: keep short multi-part concats (`<= 128B`, e.g. HTML tags,
        // SuperJSON/YAML paths) inside `StringBumpArena` with ZERO `malloc`/`free`, and promote
        // to a pooled 2x geometric `0xFF` prefix-sharing append buffer once `total > 128` so
        // long loop concatenation stays O(N)!
        if lhs_tag == JS_STR_ARENA_TAG && total > 128 {
            let new_cap = self.append_grow_cap(total);
            let mut out = self.alloc_append_string_buf(new_cap);
            unsafe {
                let v = out.as_mut_vec();
                let dst = v.as_mut_ptr();
                std::ptr::copy_nonoverlapping(lhs_ptr, dst, lhs_len);
                std::ptr::copy_nonoverlapping(rhs_ptr, dst.add(lhs_len), rhs_len);
                v.set_len(total);
            }
            return self.alloc_string_slot(JsStr::from_append_buf(out, new_ascii_flag, true));
        }
        // First concat reaching 25..=512B (transient dates, keys, HTML tags, paths):
        // allocate directly into `StringBumpArena` (`0xFD`) with ZERO `malloc` and ZERO `str_intern` pollution!
        if total <= STRING_ARENA_AUTO_MAX_LEN {
            let arena_alloc = unsafe {
                self.gc_scratch.str_arena.alloc_2part_bytes(
                    std::slice::from_raw_parts(lhs_ptr, lhs_len),
                    std::slice::from_raw_parts(rhs_ptr, rhs_len),
                    self.max_heap_bytes,
                )
            };
            if let Some((ptr, chunk_idx)) = arena_alloc {
                let js = unsafe { JsStr::from_arena_raw(ptr, total as u32, chunk_idx, new_ascii_flag) };
                let sid = self.alloc_string_slot(js);
                self.gc_scratch.str_arena.record_sid(sid as usize);
                return sid;
            }
        }
        // Larger one-shot concat (`> 512B`): exact-capacity `0xFF` buffer with `appendable=false`
        // (next tail append promotes to 2x geometric!).
        let mut out = String::with_capacity(total);
        unsafe {
            let v = out.as_mut_vec();
            let dst = v.as_mut_ptr();
            std::ptr::copy_nonoverlapping(lhs_ptr, dst, lhs_len);
            std::ptr::copy_nonoverlapping(rhs_ptr, dst.add(lhs_len), rhs_len);
            v.set_len(total);
        }
        self.alloc_string_slot(JsStr::from_append_buf(out, new_ascii_flag, false))
    }

    /// O(1)-amortized prefix-sharing concatenation of `self.strings[ida]` + borrowed `rhs: &str`.
    #[inline]
    pub fn concat_str_id_and_str(&mut self, ida: u32, rhs: &str, rhs_is_ascii: bool) -> u32 {
        let rhs_len = rhs.len();
        if rhs_len == 0 {
            return ida;
        }
        let lhs = unsafe { self.strings.get_unchecked(ida as usize) };
        let lhs_len = lhs.len();
        if lhs_len == 0 {
            return self.alloc_str(rhs);
        }
        let lhs_is_ascii = lhs.is_ascii_fast();
        if !lhs_is_ascii && !rhs_is_ascii && kodra_ast::wtf16::can_fuse_boundary(lhs.as_bytes(), rhs.as_bytes()) {
            let fused = kodra_ast::wtf16::concat_fused(lhs.as_str(), rhs);
            return self.alloc_string(fused);
        }
        let total = lhs_len.checked_add(rhs_len).expect("JS string length overflow");
        if total < JS_STR_SLICE_MIN_LEN {
            let mut buf = [std::mem::MaybeUninit::<u8>::uninit(); JS_STR_SLICE_MIN_LEN];
            unsafe {
                let dst = buf.as_mut_ptr() as *mut u8;
                std::ptr::copy_nonoverlapping(lhs.as_bytes().as_ptr(), dst, lhs_len);
                std::ptr::copy_nonoverlapping(rhs.as_ptr(), dst.add(lhs_len), rhs_len);
                let s = std::str::from_utf8_unchecked(std::slice::from_raw_parts(dst, total));
                return self.alloc_str(s);
            }
        }
        let lhs_ptr = lhs.as_bytes().as_ptr();
        let rhs_ptr = rhs.as_ptr();
        let lhs_tag = unsafe { lhs.0.bytes[23] };
        let root_sid_opt = if lhs_tag == JS_STR_HEAP_TAG {
            Some(ida)
        } else if lhs_tag == JS_STR_SLICE_TAG {
            let owner = unsafe { lhs.0.slice.owner_sid };
            let owner_js = unsafe { self.strings.get_unchecked(owner as usize) };
            if owner_js.is_heap()
                && (unsafe { owner_js.0.heap.ptr } as *const u8) == lhs_ptr
            {
                Some(owner)
            } else {
                None
            }
        } else {
            None
        };
        let ckpt_wm = self
            .checkpoint_strings_len
            .load(std::sync::atomic::Ordering::Relaxed);
        let new_ascii_flag: u8 = if lhs_is_ascii && rhs_is_ascii { 1 } else { 2 };
        if let Some(root_sid) = root_sid_opt {
            if (root_sid as usize) >= ckpt_wm {
                let (root_filled, root_cap, root_appendable) = {
                    let r = unsafe { self.strings.get_unchecked(root_sid as usize) };
                    (r.heap_filled_len(), r.heap_cap(), r.heap_is_appendable())
                };
                if lhs_len == root_filled {
                    if root_appendable && total <= root_cap {
                        let slice_js = unsafe {
                            let root_mut = self.strings.get_unchecked_mut(root_sid as usize);
                            let dst = root_mut.0.heap.ptr.add(lhs_len);
                            std::ptr::copy_nonoverlapping(rhs_ptr, dst, rhs_len);
                            root_mut.0.heap.filled_len = (total as u32).to_ne_bytes();
                            if !rhs_is_ascii {
                                root_mut.0.heap.ascii_flag = 2;
                            }
                            JsStr::from_slice_raw(
                                root_mut.0.heap.ptr as *const u8,
                                total as u32,
                                root_sid,
                                new_ascii_flag,
                            )
                        };
                        self.has_str_slices = true;
                        return self.alloc_string_slot(slice_js);
                    }
                    let new_cap = self.append_grow_cap(total);
                    let mut out = self.alloc_append_string_buf(new_cap);
                    unsafe {
                        let v = out.as_mut_vec();
                        let dst = v.as_mut_ptr();
                        std::ptr::copy_nonoverlapping(lhs_ptr, dst, lhs_len);
                        std::ptr::copy_nonoverlapping(rhs_ptr, dst.add(lhs_len), rhs_len);
                        v.set_len(total);
                    }
                    return self.alloc_string_slot(JsStr::from_append_buf(
                        out,
                        new_ascii_flag,
                        true,
                    ));
                }
            }
        }
        if lhs_tag == JS_STR_ARENA_TAG && total > 128 {
            let new_cap = self.append_grow_cap(total);
            let mut out = self.alloc_append_string_buf(new_cap);
            unsafe {
                let v = out.as_mut_vec();
                let dst = v.as_mut_ptr();
                std::ptr::copy_nonoverlapping(lhs_ptr, dst, lhs_len);
                std::ptr::copy_nonoverlapping(rhs_ptr, dst.add(lhs_len), rhs_len);
                v.set_len(total);
            }
            return self.alloc_string_slot(JsStr::from_append_buf(out, new_ascii_flag, true));
        }
        if total <= STRING_ARENA_AUTO_MAX_LEN {
            let arena_alloc = unsafe {
                self.gc_scratch.str_arena.alloc_2part_bytes(
                    std::slice::from_raw_parts(lhs_ptr, lhs_len),
                    std::slice::from_raw_parts(rhs_ptr, rhs_len),
                    self.max_heap_bytes,
                )
            };
            if let Some((ptr, chunk_idx)) = arena_alloc {
                let js = unsafe { JsStr::from_arena_raw(ptr, total as u32, chunk_idx, new_ascii_flag) };
                let sid = self.alloc_string_slot(js);
                self.gc_scratch.str_arena.record_sid(sid as usize);
                return sid;
            }
        }
        let mut out = String::with_capacity(total);
        unsafe {
            let v = out.as_mut_vec();
            let dst = v.as_mut_ptr();
            std::ptr::copy_nonoverlapping(lhs_ptr, dst, lhs_len);
            std::ptr::copy_nonoverlapping(rhs_ptr, dst.add(lhs_len), rhs_len);
            v.set_len(total);
        }
        self.alloc_string_slot(JsStr::from_append_buf(out, new_ascii_flag, false))
    }

    #[inline(always)]
    pub fn str_ref(&self, id: u32) -> &str {
        self.strings[id as usize].as_str()
    }

    /// Contiguous half-open `[start, end)` free object intervals coalesced by Immix GC sweep.
    #[inline(always)]
    pub fn free_spans(&self) -> &[(u32, u32)] {
        &self.gc_scratch.free_spans
    }

    /// Mutable access to contiguous Immix free object intervals.
    #[inline(always)]
    pub fn free_spans_mut(&mut self) -> &mut Vec<(u32, u32)> {
        &mut self.gc_scratch.free_spans
    }

    /// Total number of free object slots currently stored inside `free_spans`.
    #[inline]
    pub fn free_spans_total_objs(&self) -> usize {
        self.gc_scratch
            .free_spans
            .iter()
            .map(|&(s, e)| (e - s) as usize)
            .sum()
    }

    /// Total number of free object slots across both `free_objects` and `free_spans`.
    #[inline]
    pub fn total_free_objects(&self) -> usize {
        self.free_objects.len() + self.free_spans_total_objs()
    }

    /// Return a contiguous `[start, end)` range of `FLAG_GC_FREE` object IDs to the Immix free pool.
    #[inline]
    pub fn push_free_span(&mut self, start: u32, end: u32) {
        if start >= end {
            return;
        }
        let len = end - start;
        if len < 16 {
            for id in (start..end).rev() {
                self.free_objects.push(id);
            }
            return;
        }
        if let Some(last) = self.gc_scratch.free_spans.last_mut() {
            if last.1 == start {
                last.1 = end;
                return;
            }
            if end == last.0 {
                last.0 = start;
                return;
            }
        }
        self.gc_scratch.free_spans.push((start, end));
    }

    /// Enable or disable JIT L1 card-table write-barrier completeness (called by Wave 2 JIT backends
    /// once every JIT heap-reference store emits a barrier into `Vm::dirty_cards_ptr`).
    #[inline(always)]
    pub fn set_jit_write_barriers_active(&mut self, active: bool) {
        self.gc_scratch.jit_write_barriers_active = active;
    }

    /// Returns `true` iff JIT write barriers into `Vm::dirty_cards_ptr` are active and complete.
    #[inline(always)]
    pub fn jit_write_barriers_active(&self) -> bool {
        self.gc_scratch.jit_write_barriers_active
    }

    /// Pop a contiguous nursery bump-pointer span `(start, end, is_tail)` of length `1..=max_len`.
    ///
    /// 1. Prefers already-mapped warm L2 cache-line spans from `free_spans` (`is_tail = false`).
    /// 2. Otherwise opens a fresh tail span `[old_len, old_len + span_len)` on `self.objects`
    ///    (`is_tail = true`), capped at `4096` objects (and sandbox `max_heap_bytes` headroom /
    ///    fixed `mmap` capacity), with ZERO double-touch writes on untouched OS-zeroed `mmap` pages!
    #[inline]
    pub fn pop_nursery_span(&mut self, max_len: u32) -> (u32, u32, bool) {
        let req = max_len.clamp(1, 4096);
        // 1. Prefer warm recycled contiguous span from `free_spans` (lowest `oid` first -> L2 locality)
        if let Some(last) = self.gc_scratch.free_spans.last_mut() {
            let s = last.0;
            let e = last.1;
            debug_assert!(s < e);
            if e - s <= req {
                self.gc_scratch.free_spans.pop();
                return (s, e, false);
            } else {
                let end = s + req;
                last.0 = end;
                return (s, end, false);
            }
        }
        // 2. Open fresh tail span on `self.objects`
        let old_len = self.objects.len();
        let mut span_len = req as usize;
        if self.max_heap_bytes != 0 {
            let rem_bytes = self.max_heap_bytes.saturating_sub(self.allocated_bytes);
            let rem_objs = rem_bytes / std::mem::size_of::<JsObject>();
            // Cap tail reservation to available sandbox headroom (at least 16 so caller still triggers OOM cleanly)
            span_len = span_len.min(rem_objs.max(16));
        }
        let cap = self.objects.capacity();
        if self.objects.is_fixed_mmap() && old_len < cap {
            // Stay inside fixed mmap reservation without triggering Vec migration until truly exhausted
            span_len = span_len.min(cap - old_len);
        }
        let new_end = old_len.checked_add(span_len).expect("ObjectsArena overflow");
        if new_end > self.objects.capacity() {
            self.objects.reserve(new_end - old_len);
        }
        let is_mmap = self.objects.is_fixed_mmap();
        let hw = self.objects.high_water_len();
        // SAFETY:
        // - For untouched virgin mmap pages (`idx >= hw`), Linux/macOS `MAP_ANONYMOUS` guarantees
        //   all-zero bytes (valid `JsObject` with `ObjKind::Plain == 0`) with ZERO page faults until
        //   the bump allocator actually writes object `idx`, and `flush_nursery_bump()` truncates
        //   unused tail slots BEFORE GC or snapshots ever read them!
        // - For non-mmap `Vec` fallback or previously-used-and-truncated slots (`old_len..hw`),
        //   initialize a clean `FLAG_GC_FREE` header so Rust never observes uninitialized memory.
        let init_end = if is_mmap { new_end.min(hw) } else { new_end };
        if old_len < init_end {
            let ptr = self.objects.as_mut_ptr();
            if is_mmap {
                // On `mmap` arenas, slots in `old_len..hw` are already initialized memory: writing
                // only the 16-byte `FLAG_GC_FREE` header cuts refill write traffic 4x (inline_slots
                // are overwritten on bump pop, or scrubbed by `flush_nursery_bump` if unused).
                for idx in old_len..init_end {
                    unsafe {
                        let slot = ptr.add(idx);
                        std::ptr::addr_of_mut!((*slot).shape).write(0);
                        std::ptr::addr_of_mut!((*slot).kind).write(ObjKind::Plain);
                        std::ptr::addr_of_mut!((*slot).flags).write(FLAG_GC_FREE);
                        std::ptr::addr_of_mut!((*slot).slot_len).write(0);
                        std::ptr::addr_of_mut!((*slot).extra).write(NO_EXTRA);
                        std::ptr::addr_of_mut!((*slot).overflow).write(NO_OVERFLOW);
                    }
                }
            } else {
                for idx in old_len..init_end {
                    unsafe {
                        let slot = ptr.add(idx);
                        std::ptr::addr_of_mut!((*slot).shape).write(0);
                        std::ptr::addr_of_mut!((*slot).kind).write(ObjKind::Plain);
                        std::ptr::addr_of_mut!((*slot).flags).write(FLAG_GC_FREE);
                        std::ptr::addr_of_mut!((*slot).slot_len).write(0);
                        std::ptr::addr_of_mut!((*slot).extra).write(NO_EXTRA);
                        std::ptr::addr_of_mut!((*slot).overflow).write(NO_OVERFLOW);
                        std::ptr::addr_of_mut!((*slot).inline_slots)
                            .write([Value::UNDEFINED; INLINE_SLOTS]);
                    }
                }
            }
        }
        unsafe {
            self.objects.set_len(new_end);
        }
        (old_len as u32, new_end as u32, true)
    }

    #[inline(always)]
    pub(crate) fn pop_free_object_id(&mut self) -> Option<u32> {
        if let Some(id) = self.free_objects.pop() {
            return Some(id);
        }
        if let Some(last) = self.gc_scratch.free_spans.last_mut() {
            let id = last.0;
            last.0 += 1;
            if last.0 >= last.1 {
                self.gc_scratch.free_spans.pop();
            }
            return Some(id);
        }
        None
    }

    #[inline(always)]
    pub fn alloc_obj(&mut self, shape: ShapeId, kind: ObjKind, extra: u32) -> u32 {
        self.alloc_since_gc += 1;
        if self.max_heap_bytes != 0 {
            self.charge_bytes_cold(std::mem::size_of::<JsObject>());
        }
        let obj = JsObject::new(shape, kind, extra);
        if let Some(id) = self.pop_free_object_id() {
            if self.gc_scratch.card_table_active {
                self.gc_scratch.clear_old_object(id);
            }
            // SAFETY: every id in `free_objects`/`free_spans` came from `0..self.objects.len()`.
            unsafe {
                *self.objects.get_unchecked_mut(id as usize) = obj;
            }
            id
        } else {
            let id = self.objects.len();
            if id == self.objects.capacity() {
                self.grow_objects();
            }
            unsafe {
                std::ptr::write(self.objects.as_mut_ptr().add(id), obj);
                self.objects.set_len(id + 1);
            }
            id as u32
        }
    }

    #[inline]
    pub fn alloc_plain_obj(&mut self) -> u32 {
        self.alloc_obj(self.plain_root_shape, ObjKind::Plain, NO_EXTRA)
    }

    #[inline]
    pub fn alloc_overflow(&mut self, mut ov: Vec<Value>) -> u32 {
        if self.max_heap_bytes != 0 {
            self.charge_bytes_cold(40 + ov.capacity().saturating_mul(std::mem::size_of::<Value>()));
        }
        if let Some(ov_id) = self.free_overflow.pop() {
            let idx = ov_id as usize;
            if ov.is_empty() && ov.capacity() == 0 {
                let slot = &mut self.overflow_slots[idx];
                slot.clear();
                self.overflow_headers[idx] = ArrayHeader {
                    ptr: slot.as_mut_ptr(),
                    len: 0,
                };
            } else {
                let hdr = ArrayHeader {
                    ptr: ov.as_mut_ptr(),
                    len: ov.len(),
                };
                let old = std::mem::replace(&mut self.overflow_slots[idx], ov);
                if old.capacity() >= 4
                    && old.capacity() <= 64
                    && self.gc_scratch.pooled_overflow_vecs.len() < 512
                    && !(self.max_heap_bytes != 0 && self.oom_triggered)
                {
                    let mut recycled = old;
                    recycled.clear();
                    self.gc_scratch.pooled_overflow_vecs.push(recycled);
                }
                self.overflow_headers[idx] = hdr;
            }
            ov_id
        } else {
            let hdr = ArrayHeader {
                ptr: ov.as_mut_ptr(),
                len: ov.len(),
            };
            let ov_id = self.overflow_slots.len() as u32;
            self.overflow_slots.push(ov);
            self.overflow_headers.push(hdr);
            ov_id
        }
    }

    /// Allocate an overflow property slot vector from a slice, reusing pooled `Vec` capacity with ZERO `malloc`!
    #[inline]
    pub fn alloc_overflow_from_slice(&mut self, elems: &[Value]) -> u32 {
        let n = elems.len();
        if self.max_heap_bytes != 0 {
            self.charge_bytes_cold(40 + n.saturating_mul(std::mem::size_of::<Value>()));
        }
        if let Some(ov_id) = self.free_overflow.pop() {
            let idx = ov_id as usize;
            let slot = unsafe { self.overflow_slots.get_unchecked_mut(idx) };
            if slot.capacity() >= n {
                unsafe {
                    std::ptr::copy_nonoverlapping(elems.as_ptr(), slot.as_mut_ptr(), n);
                    slot.set_len(n);
                }
            } else {
                slot.clear();
                slot.reserve(n.max(8));
                slot.extend_from_slice(elems);
            }
            unsafe {
                *self.overflow_headers.get_unchecked_mut(idx) = ArrayHeader {
                    ptr: slot.as_mut_ptr(),
                    len: n,
                };
            }
            ov_id
        } else {
            let mut ov = if let Some(mut pooled) = self.gc_scratch.pooled_overflow_vecs.pop() {
                pooled.clear();
                if pooled.capacity() < n {
                    pooled.reserve(n.max(8));
                }
                unsafe {
                    if n > 0 {
                        std::ptr::copy_nonoverlapping(elems.as_ptr(), pooled.as_mut_ptr(), n);
                    }
                    pooled.set_len(n);
                }
                pooled
            } else {
                let mut v = Vec::with_capacity(n.max(8));
                unsafe {
                    if n > 0 {
                        std::ptr::copy_nonoverlapping(elems.as_ptr(), v.as_mut_ptr(), n);
                    }
                    v.set_len(n);
                }
                v
            };
            let hdr = ArrayHeader {
                ptr: ov.as_mut_ptr(),
                len: ov.len(),
            };
            let ov_id = self.overflow_slots.len() as u32;
            self.overflow_slots.push(ov);
            self.overflow_headers.push(hdr);
            ov_id
        }
    }

    /// Clone an existing live overflow slot vector directly into a pooled `free_overflow` slot
    /// (ZERO intermediate `Vec`, ZERO `malloc` when pooled buffer has capacity).
    #[inline]
    pub fn clone_overflow_slot(&mut self, src_ov_id: u32) -> u32 {
        let src_idx = src_ov_id as usize;
        let len = self.overflow_slots[src_idx].len();
        if self.max_heap_bytes != 0 {
            self.charge_bytes_cold(40 + len.saturating_mul(std::mem::size_of::<Value>()));
        }
        if let Some(dst_ov_id) = self.free_overflow.pop() {
            let dst_idx = dst_ov_id as usize;
            debug_assert_ne!(src_idx, dst_idx);
            let dst_cap = self.overflow_slots[dst_idx].capacity();
            if dst_cap < len {
                self.overflow_slots[dst_idx].clear();
                self.overflow_slots[dst_idx].reserve(len.max(8));
            }
            unsafe {
                let base = self.overflow_slots.as_mut_ptr();
                let src_ptr = (*base.add(src_idx)).as_ptr();
                let dst_vec = &mut *base.add(dst_idx);
                if len > 0 {
                    std::ptr::copy_nonoverlapping(src_ptr, dst_vec.as_mut_ptr(), len);
                }
                dst_vec.set_len(len);
                *self.overflow_headers.get_unchecked_mut(dst_idx) = ArrayHeader {
                    ptr: dst_vec.as_mut_ptr(),
                    len,
                };
            }
            dst_ov_id
        } else {
            let mut ov = if let Some(mut pooled) = self.gc_scratch.pooled_overflow_vecs.pop() {
                pooled.clear();
                if pooled.capacity() < len {
                    pooled.reserve(len.max(8));
                }
                if len > 0 {
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            self.overflow_slots[src_idx].as_ptr(),
                            pooled.as_mut_ptr(),
                            len,
                        );
                        pooled.set_len(len);
                    }
                }
                pooled
            } else {
                let mut v = Vec::with_capacity(len.max(8));
                if len > 0 {
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            self.overflow_slots[src_idx].as_ptr(),
                            v.as_mut_ptr(),
                            len,
                        );
                        v.set_len(len);
                    }
                }
                v
            };
            let hdr = ArrayHeader {
                ptr: ov.as_mut_ptr(),
                len: ov.len(),
            };
            let ov_id = self.overflow_slots.len() as u32;
            self.overflow_slots.push(ov);
            self.overflow_headers.push(hdr);
            ov_id
        }
    }

    #[inline]
    fn alloc_overflow_with_cap(&mut self, cap: usize) -> u32 {
        let cap = cap.max(8);
        if self.max_heap_bytes != 0 {
            self.charge_bytes_cold(40 + cap.saturating_mul(std::mem::size_of::<Value>()));
        }
        if let Some(ov_id) = self.free_overflow.pop() {
            let idx = ov_id as usize;
            let slot = &mut self.overflow_slots[idx];
            slot.clear();
            if slot.capacity() < cap {
                slot.reserve(cap);
            }
            self.overflow_headers[idx] = ArrayHeader {
                ptr: slot.as_mut_ptr(),
                len: 0,
            };
            ov_id
        } else {
            let mut ov = if let Some(mut pooled) = self.gc_scratch.pooled_overflow_vecs.pop() {
                pooled.clear();
                if pooled.capacity() < cap {
                    pooled.reserve(cap);
                }
                pooled
            } else {
                Vec::with_capacity(cap)
            };
            let hdr = ArrayHeader {
                ptr: ov.as_mut_ptr(),
                len: 0,
            };
            let ov_id = self.overflow_slots.len() as u32;
            self.overflow_slots.push(ov);
            self.overflow_headers.push(hdr);
            ov_id
        }
    }

    /// Allocate a plain object directly in a cached final `ShapeId` with its initial slot values!
    #[inline(always)]
    pub fn alloc_literal_obj(&mut self, shape: ShapeId, vals: &[Value]) -> u32 {
        self.alloc_since_gc += 1;
        if self.max_heap_bytes != 0 {
            self.charge_bytes_cold(std::mem::size_of::<JsObject>());
        }
        let len = vals.len();
        if len <= INLINE_SLOTS {
            return self.alloc_literal_obj_inline(shape, vals);
        }
        self.alloc_literal_obj_overflow(shape, vals)
    }

    #[inline(always)]
    fn alloc_literal_obj_inline(&mut self, shape: ShapeId, vals: &[Value]) -> u32 {
        let len = vals.len();
        debug_assert!(len <= INLINE_SLOTS);
        let p = vals.as_ptr();
        // Unrolled register construction (ZERO `memcpy`, ZERO double-init, single 64-byte SIMD store!)
        let inline_slots = unsafe {
            match len {
                0 => [Value::UNDEFINED; INLINE_SLOTS],
                1 => [
                    *p,
                    Value::UNDEFINED,
                    Value::UNDEFINED,
                    Value::UNDEFINED,
                    Value::UNDEFINED,
                    Value::UNDEFINED,
                ],
                2 => [
                    *p,
                    *p.add(1),
                    Value::UNDEFINED,
                    Value::UNDEFINED,
                    Value::UNDEFINED,
                    Value::UNDEFINED,
                ],
                3 => [
                    *p,
                    *p.add(1),
                    *p.add(2),
                    Value::UNDEFINED,
                    Value::UNDEFINED,
                    Value::UNDEFINED,
                ],
                4 => [*p, *p.add(1), *p.add(2), *p.add(3), Value::UNDEFINED, Value::UNDEFINED],
                5 => [*p, *p.add(1), *p.add(2), *p.add(3), *p.add(4), Value::UNDEFINED],
                _ => [*p, *p.add(1), *p.add(2), *p.add(3), *p.add(4), *p.add(5)],
            }
        };
        let obj = JsObject {
            shape,
            kind: ObjKind::Plain,
            flags: 0,
            slot_len: len as u16,
            extra: NO_EXTRA,
            overflow: NO_OVERFLOW,
            inline_slots,
        };
        if let Some(id) = self.pop_free_object_id() {
            if self.gc_scratch.card_table_active {
                self.gc_scratch.clear_old_object(id);
            }
            // SAFETY: every id in `free_objects`/`free_spans` came from `0..self.objects.len()`.
            unsafe {
                *self.objects.get_unchecked_mut(id as usize) = obj;
            }
            return id;
        }
        let id = self.objects.len();
        if id == self.objects.capacity() {
            self.grow_objects();
        }
        unsafe {
            std::ptr::write(self.objects.as_mut_ptr().add(id), obj);
            self.objects.set_len(id + 1);
        }
        id as u32
    }

    #[inline(never)]
    fn alloc_literal_obj_overflow(&mut self, shape: ShapeId, vals: &[Value]) -> u32 {
        let len = vals.len();
        let overflow = self.alloc_overflow_from_slice(&vals[INLINE_SLOTS..]);
        let inline_slots = [vals[0], vals[1], vals[2], vals[3], vals[4], vals[5]];
        let obj = JsObject {
            shape,
            kind: ObjKind::Plain,
            flags: 0,
            slot_len: len as u16,
            extra: NO_EXTRA,
            overflow,
            inline_slots,
        };
        if let Some(id) = self.pop_free_object_id() {
            if self.gc_scratch.card_table_active {
                self.gc_scratch.clear_old_object(id);
            }
            unsafe {
                *self.objects.get_unchecked_mut(id as usize) = obj;
            }
            id
        } else {
            let id = self.objects.len();
            if id == self.objects.capacity() {
                self.grow_objects();
            }
            unsafe {
                std::ptr::write(self.objects.as_mut_ptr().add(id), obj);
                self.objects.set_len(id + 1);
            }
            id as u32
        }
    }

    /// Fast direct allocation of a 2-field plain object (e.g. `{ value, done }` iterator results, AST leaves).
    #[inline(always)]
    pub fn alloc_literal_obj_2(&mut self, shape: ShapeId, v0: Value, v1: Value) -> u32 {
        self.alloc_since_gc += 1;
        if self.max_heap_bytes != 0 {
            self.charge_bytes_cold(std::mem::size_of::<JsObject>());
        }
        let obj = JsObject {
            shape,
            kind: ObjKind::Plain,
            flags: 0,
            slot_len: 2,
            extra: NO_EXTRA,
            overflow: NO_OVERFLOW,
            inline_slots: [
                v0,
                v1,
                Value::UNDEFINED,
                Value::UNDEFINED,
                Value::UNDEFINED,
                Value::UNDEFINED,
            ],
        };
        if let Some(id) = self.pop_free_object_id() {
            if self.gc_scratch.card_table_active {
                self.gc_scratch.clear_old_object(id);
            }
            unsafe {
                *self.objects.get_unchecked_mut(id as usize) = obj;
            }
            id
        } else {
            let id = self.objects.len();
            if id == self.objects.capacity() {
                self.grow_objects();
            }
            unsafe {
                std::ptr::write(self.objects.as_mut_ptr().add(id), obj);
                self.objects.set_len(id + 1);
            }
            id as u32
        }
    }

    /// Fast direct allocation of a 4-field plain object (e.g. AST internal nodes).
    #[inline(always)]
    pub fn alloc_literal_obj_4(
        &mut self,
        shape: ShapeId,
        v0: Value,
        v1: Value,
        v2: Value,
        v3: Value,
    ) -> u32 {
        self.alloc_since_gc += 1;
        if self.max_heap_bytes != 0 {
            self.charge_bytes_cold(std::mem::size_of::<JsObject>());
        }
        let obj = JsObject {
            shape,
            kind: ObjKind::Plain,
            flags: 0,
            slot_len: 4,
            extra: NO_EXTRA,
            overflow: NO_OVERFLOW,
            inline_slots: [v0, v1, v2, v3, Value::UNDEFINED, Value::UNDEFINED],
        };
        if let Some(id) = self.pop_free_object_id() {
            if self.gc_scratch.card_table_active {
                self.gc_scratch.clear_old_object(id);
            }
            unsafe {
                *self.objects.get_unchecked_mut(id as usize) = obj;
            }
            id
        } else {
            let id = self.objects.len();
            if id == self.objects.capacity() {
                self.grow_objects();
            }
            unsafe {
                std::ptr::write(self.objects.as_mut_ptr().add(id), obj);
                self.objects.set_len(id + 1);
            }
            id as u32
        }
    }

    #[inline]
    pub fn sync_overflow_header(&mut self, ov_id: usize) {
        let old_len = self.overflow_headers[ov_id].len;
        let ov = &mut self.overflow_slots[ov_id];
        let new_len = ov.len();
        self.overflow_headers[ov_id] = ArrayHeader {
            ptr: ov.as_mut_ptr(),
            len: new_len,
        };
        if self.max_heap_bytes != 0 && new_len != old_len {
            if new_len > old_len {
                self.charge_bytes_cold((new_len - old_len).saturating_mul(std::mem::size_of::<Value>()));
            } else {
                self.release_bytes((old_len - new_len).saturating_mul(std::mem::size_of::<Value>()));
            }
        }
    }

    #[inline]
    pub fn mark_as_proto(&mut self, obj_id: u32) {
        if obj_id != INVALID_OBJ && (obj_id as usize) < self.objects.len() {
            let obj = &mut self.objects[obj_id as usize];
            if obj.kind == ObjKind::Proxy {
                self.has_proxy_proto = true;
            }
            if (obj.flags & FLAG_IS_PROTO) == 0 {
                obj.flags |= FLAG_IS_PROTO;
                self.proto_oids.push(obj_id);
                if (obj_id as usize) < self.ckpt_obj_wm {
                    self.ckpt_proto_journal.push(obj_id);
                }
            }
        }
    }

    #[inline]
    pub fn is_proto(&self, obj_id: u32) -> bool {
        (obj_id as usize) < self.objects.len()
            && (self.objects[obj_id as usize].flags & FLAG_IS_PROTO) != 0
    }

    /// Compute the two `(word_idx, bit_mask)` probes into the 2048-bit (`[u64; 32]`) accessor bloom filter.
    #[inline(always)]
    pub(crate) fn accessor_bloom_ext_bits(atom: Atom) -> (usize, u64, usize, u64) {
        let b1 = (atom.0 & 2047) as usize;
        let b2 = ((atom.0.wrapping_mul(0x9E37_79B1) >> 21) & 2047) as usize;
        (b1 >> 6, 1u64 << (b1 & 63), b2 >> 6, 1u64 << (b2 & 63))
    }

    #[inline(always)]
    fn set_accessor_bloom_ext_atom(&mut self, atom: Atom) {
        let (w1, m1, w2, m2) = Self::accessor_bloom_ext_bits(atom);
        self.gc_scratch.accessor_atoms_bloom_ext[w1] |= m1;
        self.gc_scratch.accessor_atoms_bloom_ext[w2] |= m2;
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn rebuild_accessor_bloom_ext(&mut self) {
        let mut ext = [0u64; 32];
        for &(_, atom) in self.accessors.keys() {
            let (w1, m1, w2, m2) = Self::accessor_bloom_ext_bits(atom);
            ext[w1] |= m1;
            ext[w2] |= m2;
        }
        self.gc_scratch.accessor_atoms_bloom_ext = ext;
        self.gc_scratch.accessor_bloom_ext_gen = self.accessors_gen;
    }

    /// 2048-bit (`[u64; 32]`) extended accessor-atom bloom filter synchronized in lockstep with
    /// `accessor_atoms_bloom` (eliminating false positives when > 40 distinct accessor atoms exist).
    #[inline(always)]
    pub fn accessor_atoms_bloom_ext(&self) -> &[u64; 32] {
        &self.gc_scratch.accessor_atoms_bloom_ext
    }

    /// Fast 2-level bloom rejection (`64-bit` L0 + `2048-bit` 2-hash L1): returns `false` iff
    /// NO object in `self.accessors` defines an accessor for `atom`.
    /// 100% sound across `BaseRuntimeImage`, `RequestCheckpoint`, and external direct inserts.
    #[inline(always)]
    pub fn may_have_accessor_atom(&self, atom: Atom) -> bool {
        if self.accessors.is_empty() {
            return false;
        }
        if self.accessors.len() != self.accessors_tracked_len {
            return true;
        }
        if (self.accessor_atoms_bloom & (1u64 << (atom.0 & 63))) == 0 {
            return false;
        }
        if self.gc_scratch.accessor_bloom_ext_gen == self.accessors_gen {
            let (w1, m1, w2, m2) = Self::accessor_bloom_ext_bits(atom);
            let ext = &self.gc_scratch.accessor_atoms_bloom_ext;
            return (ext[w1] & m1) != 0 && (ext[w2] & m2) != 0;
        }
        true
    }

    /// Transition `obj_id`'s shape to its `has_own_accessor = true` variant with conservative
    /// `own_accessor_bloom = u64::MAX` (for atom-less callers).
    #[inline]
    pub fn mark_obj_accessor(&mut self, obj_id: u32) {
        if obj_id != INVALID_OBJ && (obj_id as usize) < self.objects.len() {
            let cur = self.objects[obj_id as usize].shape;
            if !self.shapes.get(cur).has_own_accessor
                || self.shapes.get(cur).own_accessor_bloom() != u64::MAX
            {
                self.objects[obj_id as usize].shape = self.shapes.mark_accessor_shape(cur);
            }
        }
    }

    /// Transition `obj_id`'s shape to record own accessor `atom` in `ShapeRare::own_accessor_bloom`
    /// without mutating shared shapes in place.
    #[inline]
    pub fn mark_obj_accessor_atom(&mut self, obj_id: u32, atom: Atom) {
        if obj_id != INVALID_OBJ && (obj_id as usize) < self.objects.len() {
            let cur = self.objects[obj_id as usize].shape;
            let sh = self.shapes.get(cur);
            if !sh.has_own_accessor || !sh.may_have_own_accessor(atom) {
                self.objects[obj_id as usize].shape =
                    self.shapes.transition_add_own_accessor(cur, atom);
            }
        }
    }

    /// If `obj_id` currently has a `has_own_accessor = true` shape and no longer has ANY entry in
    /// `self.accessors`, restore its clean shape so subsequent reads hit full-speed `GetProp` ICs.
    #[inline]
    pub fn maybe_clear_obj_accessor(&mut self, obj_id: u32) {
        if obj_id != INVALID_OBJ && (obj_id as usize) < self.objects.len() {
            let cur = self.objects[obj_id as usize].shape;
            if self.shapes.get(cur).has_own_accessor
                && !self.accessors.keys().any(|&(o, _)| o == obj_id)
            {
                self.objects[obj_id as usize].shape = self.shapes.clear_accessor_shape(cur);
            }
        }
    }

    /// Record an accessor on `(oid, atom)`, updating `accessor_atoms_bloom`, 2048-bit
    /// `accessor_atoms_bloom_ext`, `ShapeRare::own_accessor_bloom`, and `accessors_tracked_len`.
    #[inline]
    pub fn insert_accessor(&mut self, oid: u32, atom: Atom, acc: Accessor) {
        if self.gc_scratch.accessor_bloom_ext_gen != self.accessors_gen {
            self.rebuild_accessor_bloom_ext();
        }
        self.accessors.insert((oid, atom), acc);
        self.accessor_atoms_bloom |= 1u64 << (atom.0 & 63);
        self.set_accessor_bloom_ext_atom(atom);
        self.mark_obj_accessor_atom(oid, atom);
        self.accessors_tracked_len = self.accessors.len();
        self.accessors_gen = self.accessors_gen.wrapping_add(1);
        self.gc_scratch.accessor_bloom_ext_gen = self.accessors_gen;
        self.gc_scratch.record_recent_accessor(oid, atom);
    }

    /// Batch-insert own accessors on `oid` whose `Shape` already encodes the combined
    /// `has_own_accessor = true` and `own_accessor_bloom` (skips K intermediate bloom shapes!).
    pub fn insert_accessors_batch_no_shape(&mut self, oid: u32, entries: &[(Atom, Accessor)]) {
        if entries.is_empty() {
            return;
        }
        if self.gc_scratch.accessor_bloom_ext_gen != self.accessors_gen {
            self.rebuild_accessor_bloom_ext();
        }
        self.accessors.reserve(entries.len());
        for (atom, acc) in entries {
            let atom = *atom;
            self.accessors.insert((oid, atom), acc.clone());
            self.accessor_atoms_bloom |= 1u64 << (atom.0 & 63);
            self.set_accessor_bloom_ext_atom(atom);
            self.gc_scratch.record_recent_accessor(oid, atom);
        }
        self.accessors_tracked_len = self.accessors.len();
        self.accessors_gen = self.accessors_gen.wrapping_add(1);
        self.gc_scratch.accessor_bloom_ext_gen = self.accessors_gen;
    }

    /// Initialize an empty object `obj_id` with a pre-built terminal `shape_id` and exact `vals`
    /// slice (1 shape, exact-capacity overflow, zero intermediate transitions).
    pub fn init_obj_with_batch_shape(&mut self, obj_id: u32, shape_id: ShapeId, vals: &[Value]) {
        debug_assert!(vals.len() <= crate::shape::MAX_SHAPE_SLOTS);
        let n = vals.len();
        {
            let obj = &mut self.objects[obj_id as usize];
            obj.shape = shape_id;
            obj.slot_len = n as u16;
            let inline_n = n.min(INLINE_SLOTS);
            obj.inline_slots[..inline_n].copy_from_slice(&vals[..inline_n]);
            if inline_n < INLINE_SLOTS {
                obj.inline_slots[inline_n..INLINE_SLOTS].fill(Value::UNDEFINED);
            }
        }
        if n > INLINE_SLOTS {
            let ov_id = self.alloc_overflow_from_slice(&vals[INLINE_SLOTS..]);
            self.objects[obj_id as usize].overflow = ov_id;
            self.mark_card_dirty(obj_id);
        }
        if self.gc_scratch.card_table_active
            && vals.iter().any(|v| v.bits() >= crate::value::TAG_STR)
        {
            self.gc_scratch.mark_card_dirty(obj_id);
        }
        if self.max_heap_bytes != 0 {
            self.sync_shape_bytes_cold();
        }
    }

    /// Set or update the getter on `(oid, atom)`, updating both bloom filters and `own_accessor_bloom`.
    #[inline]
    pub fn set_accessor_getter(&mut self, oid: u32, atom: Atom, getter: Value) {
        if self.gc_scratch.accessor_bloom_ext_gen != self.accessors_gen {
            self.rebuild_accessor_bloom_ext();
        }
        let entry = self.accessors.entry((oid, atom)).or_insert(Accessor {
            getter: None,
            setter: None,
        });
        entry.getter = Some(getter);
        self.accessor_atoms_bloom |= 1u64 << (atom.0 & 63);
        self.set_accessor_bloom_ext_atom(atom);
        self.mark_obj_accessor_atom(oid, atom);
        self.accessors_tracked_len = self.accessors.len();
        self.accessors_gen = self.accessors_gen.wrapping_add(1);
        self.gc_scratch.accessor_bloom_ext_gen = self.accessors_gen;
        self.gc_scratch.record_recent_accessor(oid, atom);
    }

    /// Set or update the setter on `(oid, atom)`, updating both bloom filters and `own_accessor_bloom`.
    #[inline]
    pub fn set_accessor_setter(&mut self, oid: u32, atom: Atom, setter: Value) {
        if self.gc_scratch.accessor_bloom_ext_gen != self.accessors_gen {
            self.rebuild_accessor_bloom_ext();
        }
        let entry = self.accessors.entry((oid, atom)).or_insert(Accessor {
            getter: None,
            setter: None,
        });
        entry.setter = Some(setter);
        self.accessor_atoms_bloom |= 1u64 << (atom.0 & 63);
        self.set_accessor_bloom_ext_atom(atom);
        self.mark_obj_accessor_atom(oid, atom);
        self.accessors_tracked_len = self.accessors.len();
        self.accessors_gen = self.accessors_gen.wrapping_add(1);
        self.gc_scratch.accessor_bloom_ext_gen = self.accessors_gen;
        self.gc_scratch.record_recent_accessor(oid, atom);
    }

    /// Remove `(oid, atom)` from `self.accessors` and keep `accessors_tracked_len` & bloom state synced.
    #[inline]
    pub fn remove_accessor(&mut self, oid: u32, atom: Atom) -> Option<Accessor> {
        if self.accessors.is_empty()
            || !self.may_have_accessor_atom(atom)
            || !self
                .shapes
                .get(self.objects[oid as usize].shape)
                .may_have_own_accessor(atom)
        {
            return None;
        }
        let ext_was_synced = self.gc_scratch.accessor_bloom_ext_gen == self.accessors_gen;
        let prev = self.accessors.remove(&(oid, atom));
        if prev.is_some() {
            self.accessors_tracked_len = self.accessors.len();
            self.accessors_gen = self.accessors_gen.wrapping_add(1);
            if self.accessors.is_empty() {
                self.accessor_atoms_bloom = 0;
                self.gc_scratch.accessor_atoms_bloom_ext = [0u64; 32];
                self.gc_scratch.accessor_bloom_ext_gen = self.accessors_gen;
            } else if ext_was_synced {
                // Superset bloom remains 100% sound until next GC / `sync_accessor_tracking` rebuild.
                self.gc_scratch.accessor_bloom_ext_gen = self.accessors_gen;
            }
        }
        prev
    }

    /// Rebuild `accessor_atoms_bloom` + 2048-bit `accessor_atoms_bloom_ext`, ensure every owner in
    /// `self.accessors` carries its exact `own_accessor_bloom` bit, and synchronize `accessors_tracked_len`.
    pub fn sync_accessor_tracking(&mut self) {
        let mut bloom = 0u64;
        let mut ext = [0u64; 32];
        let mut unmarked: Vec<(u32, Atom)> = Vec::new();
        for &(oid, atom) in self.accessors.keys() {
            bloom |= 1u64 << (atom.0 & 63);
            let (w1, m1, w2, m2) = Self::accessor_bloom_ext_bits(atom);
            ext[w1] |= m1;
            ext[w2] |= m2;
            if oid != INVALID_OBJ && (oid as usize) < self.objects.len() {
                let sh = self.objects[oid as usize].shape;
                if !self.shapes.get(sh).may_have_own_accessor(atom) {
                    unmarked.push((oid, atom));
                }
            }
        }
        for (oid, atom) in unmarked {
            self.mark_obj_accessor_atom(oid, atom);
        }
        self.accessor_atoms_bloom = bloom;
        self.gc_scratch.accessor_atoms_bloom_ext = ext;
        self.accessors_tracked_len = self.accessors.len();
        self.accessors_gen = self.accessors_gen.wrapping_add(1);
        self.gc_scratch.accessor_bloom_ext_gen = self.accessors_gen;
    }

    /// Allocate an empty JS Array (`[]`) sharing the immutable Copy-on-Write `EMPTY_ARRAY_HEADER_ID = 0`.
    /// Allocates ONLY a 64-byte `JsObject` — ZERO push to `heap.arrays`, ZERO push to `heap.array_headers`,
    /// ZERO `Vec` until first mutation (`ensure_owned_array_id` / `ensure_owned_array_mut`).
    #[inline(always)]
    pub fn alloc_empty_array(&mut self) -> u32 {
        self.alloc_obj(self.array_root_shape, ObjKind::Array, EMPTY_ARRAY_HEADER_ID)
    }

    /// Allocate a dedicated mutable array backing slot (`aid >= 1`), reusing `free_arrays` if available.
    #[inline]
    pub fn alloc_array_slot(&mut self, cap: usize) -> u32 {
        if self.max_heap_bytes != 0 {
            self.charge_bytes_cold(40 + cap.saturating_mul(std::mem::size_of::<Value>()));
        }
        if let Some(id) = self.free_arrays.pop() {
            debug_assert_ne!(id, EMPTY_ARRAY_HEADER_ID);
            let idx = id as usize;
            if !self.array_sparse_lengths.is_empty() {
                self.array_sparse_lengths.remove(&id);
            }
            let slot = &mut self.arrays[idx];
            slot.clear();
            if slot.capacity() < cap {
                slot.reserve(cap);
            }
            self.array_headers[idx] = ArrayHeader {
                ptr: slot.as_mut_ptr(),
                len: 0,
            };
            id
        } else {
            let mut v = if cap == 0 {
                if let Some(mut pooled) = self.gc_scratch.pooled_array_vecs.pop() {
                    pooled.clear();
                    pooled
                } else {
                    Vec::new()
                }
            } else {
                let min_c = cap.max(4);
                if let Some(mut pooled) = self.gc_scratch.pooled_array_vecs.pop() {
                    pooled.clear();
                    if pooled.capacity() < min_c {
                        pooled.reserve(min_c);
                    }
                    pooled
                } else {
                    Vec::with_capacity(min_c)
                }
            };
            let hdr = ArrayHeader {
                ptr: v.as_mut_ptr(),
                len: 0,
            };
            let id = self.arrays.len();
            debug_assert_ne!(id, EMPTY_ARRAY_HEADER_ID as usize);
            if id == self.arrays.capacity() || id == self.array_headers.capacity() {
                self.grow_arrays();
            }
            unsafe {
                std::ptr::write(self.arrays.as_mut_ptr().add(id), v);
                self.arrays.set_len(id + 1);
                std::ptr::write(self.array_headers.as_mut_ptr().add(id), hdr);
                self.array_headers.set_len(id + 1);
            }
            id as u32
        }
    }

    /// Ensure array object `oid` owns a dedicated mutable `heap.arrays[aid]` (`aid >= 1`).
    /// If `objects[oid].extra == EMPTY_ARRAY_HEADER_ID`, lazily allocates a real array slot,
    /// updates `objects[oid].extra`, and dirties the GC card table if active.
    #[inline(always)]
    pub fn ensure_owned_array_id(&mut self, oid: u32) -> u32 {
        let extra = self.objects[oid as usize].extra;
        if extra != EMPTY_ARRAY_HEADER_ID {
            return extra;
        }
        self.materialize_empty_array_cold(oid, 0)
    }

    /// Like [`Self::ensure_owned_array_id`], reserving at least `min_cap` elements on materialization.
    #[inline(always)]
    pub fn ensure_owned_array_id_with_cap(&mut self, oid: u32, min_cap: usize) -> u32 {
        let extra = self.objects[oid as usize].extra;
        if extra != EMPTY_ARRAY_HEADER_ID {
            return extra;
        }
        self.materialize_empty_array_cold(oid, min_cap)
    }

    #[cold]
    #[inline(never)]
    fn materialize_empty_array_cold(&mut self, oid: u32, min_cap: usize) -> u32 {
        let new_aid = self.alloc_array_slot(min_cap);
        self.objects[oid as usize].extra = new_aid;
        // Dirty card in case an old-gen empty array (`extra == 0`) is mutated for the first time
        // so Minor GC traces the newly attached `new_aid`.
        self.mark_card_dirty(oid);
        new_aid
    }

    /// Single-step materialization of a CoW empty array (`objects[oid].extra == EMPTY_ARRAY_HEADER_ID`)
    /// directly storing `first_val` at index 0 with capacity >= `min_cap`, writing `ArrayHeader` ONCE.
    #[inline]
    pub fn materialize_empty_array_with_first(
        &mut self,
        oid: u32,
        first_val: Value,
        min_cap: usize,
    ) -> u32 {
        let cap = min_cap.max(4);
        if self.max_heap_bytes != 0 {
            self.charge_bytes_cold(40 + cap.saturating_mul(std::mem::size_of::<Value>()));
        }
        let new_aid = if let Some(id) = self.free_arrays.pop() {
            debug_assert_ne!(id, EMPTY_ARRAY_HEADER_ID);
            let idx = id as usize;
            if !self.array_sparse_lengths.is_empty() {
                self.array_sparse_lengths.remove(&id);
            }
            let slot = unsafe { self.arrays.get_unchecked_mut(idx) };
            slot.clear();
            if slot.capacity() < cap {
                slot.reserve(cap);
            }
            unsafe {
                slot.as_mut_ptr().write(first_val);
                slot.set_len(1);
                *self.array_headers.get_unchecked_mut(idx) = ArrayHeader {
                    ptr: slot.as_mut_ptr(),
                    len: 1,
                };
            }
            id
        } else {
            let mut v: Vec<Value> = if let Some(mut pooled) = self.gc_scratch.pooled_array_vecs.pop()
            {
                pooled.clear();
                if pooled.capacity() < cap {
                    pooled.reserve(cap);
                }
                pooled
            } else {
                Vec::with_capacity(cap)
            };
            unsafe {
                v.as_mut_ptr().write(first_val);
                v.set_len(1);
            }
            let hdr = ArrayHeader {
                ptr: v.as_mut_ptr(),
                len: 1,
            };
            let id = self.arrays.len();
            debug_assert_ne!(id, EMPTY_ARRAY_HEADER_ID as usize);
            if id == self.arrays.capacity() || id == self.array_headers.capacity() {
                self.grow_arrays();
            }
            unsafe {
                std::ptr::write(self.arrays.as_mut_ptr().add(id), v);
                self.arrays.set_len(id + 1);
                std::ptr::write(self.array_headers.as_mut_ptr().add(id), hdr);
                self.array_headers.set_len(id + 1);
            }
            id as u32
        };
        unsafe {
            self.objects.get_unchecked_mut(oid as usize).extra = new_aid;
        }
        self.mark_card_dirty(oid);
        new_aid
    }

    /// Ensure array object `oid` owns a dedicated mutable `Vec<Value>` (`aid >= 1`) and return it.
    #[inline(always)]
    pub fn ensure_owned_array_mut(&mut self, oid: u32) -> &mut Vec<Value> {
        let aid = self.ensure_owned_array_id(oid) as usize;
        &mut self.arrays[aid]
    }

    #[inline]
    pub fn alloc_array(&mut self, mut elems: Vec<Value>) -> u32 {
        if self.max_heap_bytes != 0 {
            self.charge_bytes_cold(40 + elems.capacity().saturating_mul(std::mem::size_of::<Value>()));
        }
        let arr_id = if let Some(id) = self.free_arrays.pop() {
            debug_assert_ne!(id, EMPTY_ARRAY_HEADER_ID);
            let idx = id as usize;
            if !self.array_sparse_lengths.is_empty() {
                self.array_sparse_lengths.remove(&id);
            }
            if elems.is_empty() && elems.capacity() == 0 {
                // Keep recycled Vec capacity from `free_arrays` -> ZERO malloc on subsequent `.push()`!
                let slot = &mut self.arrays[idx];
                slot.clear();
                self.array_headers[idx] = ArrayHeader {
                    ptr: slot.as_mut_ptr(),
                    len: 0,
                };
            } else {
                let hdr = ArrayHeader {
                    ptr: elems.as_mut_ptr(),
                    len: elems.len(),
                };
                let old = std::mem::replace(&mut self.arrays[idx], elems);
                if old.capacity() >= 4
                    && old.capacity() <= 64
                    && self.gc_scratch.pooled_array_vecs.len() < 1024
                    && !(self.max_heap_bytes != 0 && self.oom_triggered)
                {
                    let mut recycled = old;
                    recycled.clear();
                    self.gc_scratch.pooled_array_vecs.push(recycled);
                }
                self.array_headers[idx] = hdr;
            }
            id
        } else {
            let hdr = ArrayHeader {
                ptr: elems.as_mut_ptr(),
                len: elems.len(),
            };
            let id = self.arrays.len() as u32;
            debug_assert_ne!(id, EMPTY_ARRAY_HEADER_ID);
            self.arrays.push(elems);
            self.array_headers.push(hdr);
            id
        };
        self.alloc_obj(self.array_root_shape, ObjKind::Array, arr_id)
    }

    /// Allocate a dense array copying from `elems`, reusing pooled `Vec` buffers in `free_arrays` with ZERO `malloc`!
    #[inline]
    pub fn alloc_array_from_slice(&mut self, elems: &[Value]) -> u32 {
        self.alloc_array_with_shape_from_slice(self.array_root_shape, elems)
    }

    /// Allocate a dense array with a custom `ShapeId` (e.g. RegExp match array `[index, input, groups]`),
    /// reusing pooled `Vec` buffers in `free_arrays` with ZERO `malloc`!
    /// Empty slices share the immutable Copy-on-Write `EMPTY_ARRAY_HEADER_ID = 0` header.
    #[inline]
    pub fn alloc_array_with_shape_from_slice(&mut self, shape: ShapeId, elems: &[Value]) -> u32 {
        let n = elems.len();
        if n == 0 {
            return self.alloc_obj(shape, ObjKind::Array, EMPTY_ARRAY_HEADER_ID);
        }
        if self.max_heap_bytes != 0 {
            self.charge_bytes_cold(40 + n.saturating_mul(std::mem::size_of::<Value>()));
        }
        let arr_id = if let Some(id) = self.free_arrays.pop() {
            debug_assert_ne!(id, EMPTY_ARRAY_HEADER_ID);
            let idx = id as usize;
            if !self.array_sparse_lengths.is_empty() {
                self.array_sparse_lengths.remove(&id);
            }
            let slot = unsafe { self.arrays.get_unchecked_mut(idx) };
            if slot.capacity() >= n {
                unsafe {
                    std::ptr::copy_nonoverlapping(elems.as_ptr(), slot.as_mut_ptr(), n);
                    slot.set_len(n);
                }
            } else {
                slot.clear();
                slot.reserve(n.max(4));
                slot.extend_from_slice(elems);
            }
            unsafe {
                *self.array_headers.get_unchecked_mut(idx) = ArrayHeader {
                    ptr: slot.as_mut_ptr(),
                    len: n,
                };
            }
            id
        } else {
            let mut v = if let Some(mut pooled) = self.gc_scratch.pooled_array_vecs.pop() {
                pooled.clear();
                if pooled.capacity() < n {
                    pooled.reserve(n.max(4));
                }
                pooled.extend_from_slice(elems);
                pooled
            } else {
                let mut v = Vec::with_capacity(n.max(4));
                unsafe {
                    std::ptr::copy_nonoverlapping(elems.as_ptr(), v.as_mut_ptr(), n);
                    v.set_len(n);
                }
                v
            };
            let hdr = ArrayHeader {
                ptr: v.as_mut_ptr(),
                len: n,
            };
            let id = self.arrays.len();
            debug_assert_ne!(id, EMPTY_ARRAY_HEADER_ID as usize);
            if id == self.arrays.capacity() || id == self.array_headers.capacity() {
                self.grow_arrays();
            }
            unsafe {
                std::ptr::write(self.arrays.as_mut_ptr().add(id), v);
                self.arrays.set_len(id + 1);
                std::ptr::write(self.array_headers.as_mut_ptr().add(id), hdr);
                self.array_headers.set_len(id + 1);
            }
            id as u32
        };
        self.alloc_obj(shape, ObjKind::Array, arr_id)
    }

    /// Allocate a RegExp match array `[elems...]` with cached `shape` and inline properties
    /// `(index, input, groups)` in a single 64-byte `JsObject` write using `free_arrays` + pre-warmed `MatchArrayPool`!
    #[inline(always)]
    pub fn alloc_regexp_match_array(
        &mut self,
        shape: ShapeId,
        elems: &[Value],
        index: i32,
        input_sid: u32,
        groups_val: Value,
    ) -> Value {
        if self.max_heap_bytes != 0 {
            self.charge_bytes_cold(40 + elems.len().saturating_mul(std::mem::size_of::<Value>()));
        }
        let n = elems.len();
        let arr_id = if let Some(id) = self.free_arrays.pop() {
            let idx = id as usize;
            if !self.array_sparse_lengths.is_empty() {
                self.array_sparse_lengths.remove(&id);
            }
            let slot = unsafe { self.arrays.get_unchecked_mut(idx) };
            if slot.capacity() >= n {
                unsafe {
                    std::ptr::copy_nonoverlapping(elems.as_ptr(), slot.as_mut_ptr(), n);
                    slot.set_len(n);
                }
            } else {
                slot.clear();
                slot.extend_from_slice(elems);
            }
            unsafe {
                *self.array_headers.get_unchecked_mut(idx) = ArrayHeader {
                    ptr: slot.as_mut_ptr(),
                    len: n,
                };
            }
            id
        } else {
            let mut v = if n <= 10 && !(self.max_heap_bytes != 0 && self.oom_triggered) {
                if self.gc_scratch.match_array_pool.is_empty()
                    && !self.gc_scratch.match_array_pool_warmed
                {
                    self.gc_scratch.match_array_pool_warmed = true;
                    self.gc_scratch.match_array_pool.reserve(64);
                    for _ in 0..64 {
                        self.gc_scratch.match_array_pool.push(Vec::with_capacity(10));
                    }
                }
                if let Some(mut pooled) = self.gc_scratch.match_array_pool.pop() {
                    debug_assert!(pooled.capacity() >= n);
                    unsafe {
                        std::ptr::copy_nonoverlapping(elems.as_ptr(), pooled.as_mut_ptr(), n);
                        pooled.set_len(n);
                    }
                    pooled
                } else {
                    let mut fresh = Vec::with_capacity(10);
                    unsafe {
                        std::ptr::copy_nonoverlapping(elems.as_ptr(), fresh.as_mut_ptr(), n);
                        fresh.set_len(n);
                    }
                    fresh
                }
            } else {
                elems.to_vec()
            };
            let hdr = ArrayHeader {
                ptr: v.as_mut_ptr(),
                len: n,
            };
            let id = self.arrays.len();
            if id == self.arrays.capacity() || id == self.array_headers.capacity() {
                self.grow_arrays();
            }
            unsafe {
                std::ptr::write(self.arrays.as_mut_ptr().add(id), v);
                self.arrays.set_len(id + 1);
                std::ptr::write(self.array_headers.as_mut_ptr().add(id), hdr);
                self.array_headers.set_len(id + 1);
            }
            id as u32
        };
        self.alloc_since_gc += 1;
        if self.max_heap_bytes != 0 {
            self.charge_bytes_cold(std::mem::size_of::<JsObject>());
        }
        let obj = JsObject {
            shape,
            kind: ObjKind::Array,
            flags: 0,
            slot_len: 3,
            extra: arr_id,
            overflow: NO_OVERFLOW,
            inline_slots: [
                Value::from_int(index),
                Value::from_str_id(input_sid),
                groups_val,
                Value::UNDEFINED,
                Value::UNDEFINED,
                Value::UNDEFINED,
            ],
        };
        let oid = if let Some(id) = self.pop_free_object_id() {
            if self.gc_scratch.card_table_active {
                self.gc_scratch.clear_old_object(id);
            }
            unsafe {
                *self.objects.get_unchecked_mut(id as usize) = obj;
            }
            id
        } else {
            let id = self.objects.len();
            if id == self.objects.capacity() {
                self.grow_objects();
            }
            unsafe {
                std::ptr::write(self.objects.as_mut_ptr().add(id), obj);
                self.objects.set_len(id + 1);
            }
            id as u32
        };
        Value::from_obj_id(oid)
    }

    /// Allocate a dense array of `len` copies of `fill`, reusing pooled `Vec` buffers in `free_arrays`.
    #[inline]
    pub fn alloc_array_with_len(&mut self, len: usize, fill: Value) -> u32 {
        if self.max_heap_bytes != 0 {
            self.charge_bytes_cold(40 + len.saturating_mul(std::mem::size_of::<Value>()));
        }
        let arr_id = if let Some(id) = self.free_arrays.pop() {
            let idx = id as usize;
            if !self.array_sparse_lengths.is_empty() {
                self.array_sparse_lengths.remove(&id);
            }
            let slot = &mut self.arrays[idx];
            slot.clear();
            slot.resize(len, fill);
            self.array_headers[idx] = ArrayHeader {
                ptr: slot.as_mut_ptr(),
                len: slot.len(),
            };
            id
        } else {
            let mut v = if let Some(mut pooled) = self.gc_scratch.pooled_array_vecs.pop() {
                pooled.clear();
                pooled.resize(len, fill);
                pooled
            } else {
                vec![fill; len]
            };
            let hdr = ArrayHeader {
                ptr: v.as_mut_ptr(),
                len: v.len(),
            };
            let id = self.arrays.len() as u32;
            self.arrays.push(v);
            self.array_headers.push(hdr);
            id
        };
        self.alloc_obj(self.array_root_shape, ObjKind::Array, arr_id)
    }

    /// Allocate an empty dense array with at least `cap` reserved capacity, reusing pooled `Vec` buffers.
    #[inline]
    pub fn alloc_array_with_capacity(&mut self, cap: usize) -> u32 {
        if self.max_heap_bytes != 0 {
            self.charge_bytes_cold(40 + cap.saturating_mul(std::mem::size_of::<Value>()));
        }
        let arr_id = if let Some(id) = self.free_arrays.pop() {
            let idx = id as usize;
            if !self.array_sparse_lengths.is_empty() {
                self.array_sparse_lengths.remove(&id);
            }
            let slot = &mut self.arrays[idx];
            slot.clear();
            if slot.capacity() < cap {
                slot.reserve(cap);
            }
            self.array_headers[idx] = ArrayHeader {
                ptr: slot.as_mut_ptr(),
                len: 0,
            };
            id
        } else {
            let mut v = if let Some(mut pooled) = self.gc_scratch.pooled_array_vecs.pop() {
                pooled.clear();
                if pooled.capacity() < cap {
                    pooled.reserve(cap);
                }
                pooled
            } else {
                Vec::with_capacity(cap)
            };
            let hdr = ArrayHeader {
                ptr: v.as_mut_ptr(),
                len: 0,
            };
            let id = self.arrays.len() as u32;
            self.arrays.push(v);
            self.array_headers.push(hdr);
            id
        };
        self.alloc_obj(self.array_root_shape, ObjKind::Array, arr_id)
    }

    #[inline]
    pub fn array_len_u32(&self, arr_id: usize) -> u32 {
        let dense = self.arrays[arr_id].len() as u32;
        if !self.array_sparse_lengths.is_empty() {
            if let Some(&(sparse_len, _)) = self.array_sparse_lengths.get(&(arr_id as u32)) {
                return sparse_len.max(dense);
            }
        }
        dense
    }

    #[inline]
    pub fn array_len_value(&self, arr_id: usize) -> Value {
        let len = self.array_len_u32(arr_id);
        if len <= i32::MAX as u32 {
            Value::from_int(len as i32)
        } else {
            Value::from_f64(len as f64)
        }
    }

    #[inline]
    pub fn sync_array_header(&mut self, arr_id: usize) {
        debug_assert!(
            arr_id != EMPTY_ARRAY_HEADER_ID as usize || self.arrays[0].is_empty(),
            "shared EMPTY_ARRAY_HEADER_ID=0 was mutated!"
        );
        let old_len = self.array_headers[arr_id].len;
        let arr = &mut self.arrays[arr_id];
        let new_len = arr.len();
        self.array_headers[arr_id] = ArrayHeader {
            ptr: arr.as_mut_ptr(),
            len: new_len,
        };
        if self.max_heap_bytes != 0 && new_len != old_len {
            if new_len > old_len {
                self.charge_bytes_cold((new_len - old_len).saturating_mul(std::mem::size_of::<Value>()));
            } else {
                self.release_bytes((old_len - new_len).saturating_mul(std::mem::size_of::<Value>()));
            }
        }
    }

    pub fn sync_all_array_headers(&mut self) {
        debug_assert!(self.arrays.is_empty() || self.arrays[0].is_empty());
        self.array_headers.clear();
        self.array_headers.reserve(self.arrays.len());
        for (idx, arr) in self.arrays.iter_mut().enumerate() {
            if idx == EMPTY_ARRAY_HEADER_ID as usize {
                self.array_headers.push(ArrayHeader {
                    ptr: std::ptr::NonNull::dangling().as_ptr(),
                    len: 0,
                });
            } else {
                self.array_headers.push(ArrayHeader {
                    ptr: arr.as_mut_ptr(),
                    len: arr.len(),
                });
            }
        }
    }

    pub fn sync_all_overflow_headers(&mut self) {
        self.overflow_headers.clear();
        self.overflow_headers.reserve(self.overflow_slots.len());
        for ov in &mut self.overflow_slots {
            self.overflow_headers.push(ArrayHeader {
                ptr: ov.as_mut_ptr(),
                len: ov.len(),
            });
        }
    }

    pub fn sync_all_closure_headers(&mut self) {
        self.closure_headers.clear();
        self.closure_headers.reserve(self.closures.len());
        for cl in &self.closures {
            self.closure_headers.push(ClosureHeader {
                chunk_idx: cl.chunk_idx,
                uv_len: cl.upvalues.len() as u32,
                uv_ptr: cl.upvalues.as_ptr(),
            });
        }
    }

    #[inline]
    pub fn alloc_closure_from_slice(&mut self, chunk_idx: u32, uvs: &[u32]) -> u32 {
        let cid = if let Some(id) = self.free_closures.pop() {
            let idx = id as usize;
            let mut recycled_uv = std::mem::take(&mut self.closures[idx].upvalues);
            recycled_uv.clear();
            if !uvs.is_empty() {
                if recycled_uv.capacity() < uvs.len() {
                    recycled_uv.reserve(uvs.len().max(4));
                }
                recycled_uv.extend_from_slice(uvs);
            }
            if self.max_heap_bytes != 0 {
                self.charge_bytes_cold(
                    std::mem::size_of::<ClosureData>()
                        + std::mem::size_of::<ClosureHeader>()
                        + recycled_uv.capacity().saturating_mul(std::mem::size_of::<u32>()),
                );
            }
            let uv_ptr = recycled_uv.as_ptr();
            self.closures[idx] = ClosureData {
                chunk_idx,
                upvalues: recycled_uv,
                home_proto: INVALID_OBJ,
            };
            self.closure_headers[idx] = ClosureHeader {
                chunk_idx,
                uv_len: uvs.len() as u32,
                uv_ptr,
            };
            id
        } else {
            let upvalues = if !uvs.is_empty() {
                if let Some(mut pooled) = self.gc_scratch.pooled_uv_vecs.pop() {
                    pooled.clear();
                    if pooled.capacity() < uvs.len() {
                        pooled.reserve(uvs.len().max(4));
                    }
                    pooled.extend_from_slice(uvs);
                    pooled
                } else {
                    let mut v = Vec::with_capacity(uvs.len().max(4));
                    v.extend_from_slice(uvs);
                    v
                }
            } else {
                Vec::new()
            };
            if self.max_heap_bytes != 0 {
                self.charge_bytes_cold(
                    std::mem::size_of::<ClosureData>()
                        + std::mem::size_of::<ClosureHeader>()
                        + upvalues.capacity().saturating_mul(std::mem::size_of::<u32>()),
                );
            }
            let hdr = ClosureHeader {
                chunk_idx,
                uv_len: uvs.len() as u32,
                uv_ptr: upvalues.as_ptr(),
            };
            let data = ClosureData {
                chunk_idx,
                upvalues,
                home_proto: INVALID_OBJ,
            };
            let id = self.closures.len() as u32;
            self.closures.push(data);
            self.closure_headers.push(hdr);
            id
        };
        self.alloc_obj(self.fn_root_shape, ObjKind::Closure, cid)
    }

    #[inline]
    pub fn alloc_closure(&mut self, chunk_idx: u32, upvalues: Vec<u32>) -> u32 {
        if upvalues.capacity() == 0 {
            return self.alloc_closure_from_slice(chunk_idx, &[]);
        }
        if self.max_heap_bytes != 0 {
            self.charge_bytes_cold(
                std::mem::size_of::<ClosureData>()
                    + std::mem::size_of::<ClosureHeader>()
                    + upvalues.capacity().saturating_mul(std::mem::size_of::<u32>()),
            );
        }
        let hdr = ClosureHeader {
            chunk_idx,
            uv_len: upvalues.len() as u32,
            uv_ptr: upvalues.as_ptr(),
        };
        let data = ClosureData {
            chunk_idx,
            upvalues,
            home_proto: INVALID_OBJ,
        };
        let cid = if let Some(id) = self.free_closures.pop() {
            let idx = id as usize;
            let old = std::mem::replace(&mut self.closures[idx], data);
            if !old.upvalues.is_empty() || old.upvalues.capacity() > 0 {
                if old.upvalues.capacity() <= 16
                    && self.gc_scratch.pooled_uv_vecs.len() < 128
                    && !(self.max_heap_bytes != 0 && self.oom_triggered)
                {
                    let mut recycled = old.upvalues;
                    recycled.clear();
                    self.gc_scratch.pooled_uv_vecs.push(recycled);
                }
            }
            self.closure_headers[idx] = hdr;
            id
        } else {
            let id = self.closures.len() as u32;
            self.closures.push(data);
            self.closure_headers.push(hdr);
            id
        };
        self.alloc_obj(self.fn_root_shape, ObjKind::Closure, cid)
    }

    #[inline]
    pub fn alloc_upvalue(&mut self, state: UpvalueState) -> u32 {
        if self.max_heap_bytes != 0 {
            self.charge_bytes_cold(std::mem::size_of::<UpvalueState>());
        }
        if let Some(id) = self.free_upvalues.pop() {
            self.upvalues[id as usize] = state;
            id
        } else {
            let id = self.upvalues.len() as u32;
            self.upvalues.push(state);
            id
        }
    }

    #[inline]
    pub fn alloc_native_fn(&mut self, name: Atom, func: NativeFnPtr) -> u32 {
        if self.max_heap_bytes != 0 {
            self.charge_bytes_cold(std::mem::size_of::<NativeFnData>());
        }
        let data = NativeFnData { name, func };
        let nid = if let Some(id) = self.free_native_fns.pop() {
            self.native_fns[id as usize] = data;
            id
        } else {
            let id = self.native_fns.len() as u32;
            self.native_fns.push(data);
            id
        };
        self.alloc_obj(self.fn_root_shape, ObjKind::NativeFn, nid)
    }

    #[inline]
    pub fn alloc_bound_fn(&mut self, data: BoundFnData) -> u32 {
        if self.max_heap_bytes != 0 {
            self.charge_bytes_cold(
                std::mem::size_of::<BoundFnData>()
                    + data
                        .bound_args
                        .capacity()
                        .saturating_mul(std::mem::size_of::<Value>()),
            );
        }
        let bid = if let Some(id) = self.free_bound_fns.pop() {
            self.bound_fns[id as usize] = data;
            id
        } else {
            let id = self.bound_fns.len() as u32;
            self.bound_fns.push(data);
            id
        };
        self.alloc_obj(self.fn_root_shape, ObjKind::BoundFn, bid)
    }

    #[inline]
    pub fn alloc_map(&mut self, data: MapData) -> u32 {
        if self.max_heap_bytes != 0 {
            let dyn_b = data.backing_bytes();
            self.tracked_collection_bytes = self.tracked_collection_bytes.saturating_add(dyn_b);
            self.charge_bytes_cold(std::mem::size_of::<MapData>().saturating_add(dyn_b));
        }
        let mid = if let Some(id) = self.free_maps.pop() {
            let idx = id as usize;
            if data.entries.is_empty()
                && data.entries.capacity() == 0
                && data.index.is_empty()
                && data.index.capacity() == 0
            {
                // Preserve recycled small capacity (<= 64) saved by GC sweep -> ZERO malloc/rehash!
                let slot = &mut self.maps[idx];
                slot.entries.clear();
                slot.index.clear();
                slot.live_count = 0;
                slot.entries_base = 0;
            } else {
                let (before, after) = (self.maps[idx].backing_bytes(), data.backing_bytes());
                self.maps[idx] = data;
                self.collection_resized(before, after);
            }
            id
        } else {
            let id = self.maps.len() as u32;
            self.collection_resized(0, data.backing_bytes());
            self.maps.push(data);
            id
        };
        self.alloc_obj(self.map_root_shape, ObjKind::Map, mid)
    }

    #[inline]
    pub fn alloc_set(&mut self, data: SetData) -> u32 {
        if self.max_heap_bytes != 0 {
            let dyn_b = data.backing_bytes();
            self.tracked_collection_bytes = self.tracked_collection_bytes.saturating_add(dyn_b);
            self.charge_bytes_cold(std::mem::size_of::<SetData>().saturating_add(dyn_b));
        }
        let sid = if let Some(id) = self.free_sets.pop() {
            let idx = id as usize;
            if data.items.is_empty()
                && data.items.capacity() == 0
                && data.index.is_empty()
                && data.index.capacity() == 0
            {
                // Preserve recycled small capacity (<= 64) saved by GC sweep -> ZERO malloc/rehash!
                let slot = &mut self.sets[idx];
                slot.items.clear();
                slot.index.clear();
                slot.live_count = 0;
                slot.items_base = 0;
            } else {
                let (before, after) = (self.sets[idx].backing_bytes(), data.backing_bytes());
                self.sets[idx] = data;
                self.collection_resized(before, after);
            }
            id
        } else {
            let id = self.sets.len() as u32;
            self.collection_resized(0, data.backing_bytes());
            self.sets.push(data);
            id
        };
        self.alloc_obj(self.set_root_shape, ObjKind::Set, sid)
    }

    #[inline]
    pub fn alloc_date(&mut self, ms: f64) -> u32 {
        if self.max_heap_bytes != 0 {
            self.charge_bytes_cold(std::mem::size_of::<f64>());
        }
        let did = if let Some(id) = self.free_dates.pop() {
            self.dates[id as usize] = ms;
            id
        } else {
            let id = self.dates.len() as u32;
            self.dates.push(ms);
            id
        };
        self.alloc_obj(self.date_root_shape, ObjKind::Date, did)
    }

    #[inline]
    pub fn alloc_regexp(&mut self, pattern: Box<str>, flags: Box<str>) -> u32 {
        self.alloc_regexp_with_compiled(pattern, flags, None, self.regexp_root_shape)
    }

    #[inline]
    pub fn alloc_regexp_with_compiled(
        &mut self,
        pattern: Box<str>,
        flags: Box<str>,
        compiled: Option<crate::regexp::CompiledRegex>,
        shape: ShapeId,
    ) -> u32 {
        // Keep thread-local anti-ReDoS step limit synchronized without clobbering an active
        // `timeout_ms` fallback step cap when `self.max_regexp_steps == 0`.
        if self.max_regexp_steps != 0 {
            crate::regexp::set_active_regexp_step_limit(self.max_regexp_steps);
        }
        if self.max_heap_bytes != 0 {
            let compiled_bytes = compiled
                .as_ref()
                .map_or(0, |c| self.charge_compiled_regex_delta(c));
            self.charge_bytes_cold(
                std::mem::size_of::<RegExpData>()
                    .saturating_add(pattern.len())
                    .saturating_add(flags.len())
                    .saturating_add(compiled_bytes),
            );
        }
        let data = RegExpData {
            pattern,
            flags,
            last_index: 0,
        };
        let rid = if let Some(id) = self.free_regexps.pop() {
            let idx = id as usize;
            self.regexps[idx] = data;
            if idx < self.regexp_compiled.len() {
                self.regexp_compiled[idx] = compiled;
            } else if compiled.is_some() {
                self.regexp_compiled.resize(idx + 1, None);
                self.regexp_compiled[idx] = compiled;
            }
            id
        } else {
            let id = self.regexps.len() as u32;
            let idx = id as usize;
            self.regexps.push(data);
            if idx < self.regexp_compiled.len() {
                self.regexp_compiled[idx] = compiled;
            } else if idx == self.regexp_compiled.len() {
                self.regexp_compiled.push(compiled);
            } else {
                self.regexp_compiled.resize(idx, None);
                self.regexp_compiled.push(compiled);
            }
            id
        };
        self.alloc_obj(shape, ObjKind::RegExp, rid)
    }

    #[inline(always)]
    pub fn has_regexp_compiled(&self, ex: usize) -> bool {
        ex < self.regexp_compiled.len() && unsafe { self.regexp_compiled.get_unchecked(ex).is_some() }
    }

    #[inline(always)]
    pub fn invalidate_regexp_compiled(&mut self, ex: usize) {
        if ex < self.regexp_compiled.len() && self.regexp_compiled[ex].take().is_some() {
            // O(1): `allocated_bytes` stays conservative until GC reconciles, and any newly
            // compiled replacement gets a fresh monotonic `compiled_id` (zero ABA / undercount).
            if self.max_heap_bytes != 0 {
                self.regexp_accounting_gen = self.regexp_accounting_gen.wrapping_add(1);
            }
        }
    }

    /// Return the uncharged delta of `compiled.approx_bytes()` for this shared
    /// `Rc<CompiledRegexInner>` (keyed by process-unique monotonic `compiled_id: u64`).
    /// Charges full `approx_bytes()` on first sight and only the positive growth delta if lazy
    /// `OnceCell` fields (`unicode_compiled`, `jit_compiled`) later populate.
    #[cold]
    #[inline(never)]
    pub(crate) fn charge_compiled_regex_delta(
        &mut self,
        compiled: &crate::regexp::CompiledRegex,
    ) -> usize {
        let cid = compiled.compiled_id;
        let cur = compiled.approx_bytes();
        let prev = self.charged_regexp_inners.entry(cid).or_insert(0);
        if cur > *prev {
            let delta = cur - *prev;
            *prev = cur;
            self.regexp_accounting_gen = self.regexp_accounting_gen.wrapping_add(1);
            delta
        } else {
            0
        }
    }

    /// Charge any lazy `CompiledRegexInner` `OnceCell` growth (`unicode_compiled`, `jit_compiled`)
    /// recorded since the last poll so distinct live regexes that grow without cloning are still
    /// accounted immediately. Fast path is a single predicted-not-taken branch.
    #[inline(always)]
    pub(crate) fn sync_lazy_regexp_growth(&mut self) {
        if self.max_heap_bytes != 0 && crate::regexp::has_pending_lazy_regex_growth() {
            self.sync_lazy_regexp_growth_cold();
        }
    }

    #[cold]
    #[inline(never)]
    fn sync_lazy_regexp_growth_cold(&mut self) {
        let mut total_delta = 0usize;
        crate::regexp::drain_lazy_regex_growth(|cid, new_bytes, growth_delta| {
            if let Some(prev) = self.charged_regexp_inners.get_mut(&cid) {
                if new_bytes > *prev {
                    total_delta = total_delta.saturating_add(new_bytes - *prev);
                    *prev = new_bytes;
                }
            } else {
                // Pre-sandbox compiled regex that lazily populated Unicode/JIT during this
                // sandboxed execution: charge the growth delta immediately so it never escapes.
                total_delta = total_delta.saturating_add(growth_delta);
            }
        });
        if total_delta != 0 {
            self.regexp_accounting_gen = self.regexp_accounting_gen.wrapping_add(1);
            self.charge_bytes_cold(total_delta);
        }
    }

    /// Deduplicated bytes already accounted in `charged_regexp_inners` for the distinct
    /// `CompiledRegexInner` instances currently retained in `self.regexp_compiled`.
    #[cold]
    #[inline(never)]
    pub(crate) fn charged_retained_regexp_bytes(&self) -> usize {
        if self.charged_regexp_inners.is_empty() || self.regexp_compiled.is_empty() {
            return 0;
        }
        let mut seen = FxHashSet::default();
        let mut total = 0usize;
        for compiled in self.regexp_compiled.iter().flatten() {
            let cid = compiled.compiled_id;
            if seen.insert(cid) {
                if let Some(&charged) = self.charged_regexp_inners.get(&cid) {
                    total = total.saturating_add(charged);
                }
            }
        }
        total
    }

    /// Rebuild `charged_regexp_inners` from currently retained `regexp_compiled` slots
    /// (called only on `restore_request_checkpoint` when regex accounting actually changed)
    /// and return the total deduplicated `approx_bytes()` of all retained engines.
    #[cold]
    #[inline(never)]
    pub(crate) fn rebuild_charged_regexp_inners(&mut self) -> usize {
        self.charged_regexp_inners.clear();
        if self.max_heap_bytes == 0 {
            return 0;
        }
        let mut total = 0usize;
        for compiled in self.regexp_compiled.iter().flatten() {
            let cid = compiled.compiled_id;
            let cur = compiled.approx_bytes();
            let prev = self.charged_regexp_inners.entry(cid).or_insert(0);
            if cur > *prev {
                total = total.saturating_add(cur - *prev);
                *prev = cur;
            }
        }
        total
    }

    #[cold]
    #[inline(never)]
    pub fn populate_regexp_compiled(&mut self, ex: usize) -> Result<(), String> {
        let compiled = {
            let r = &self.regexps[ex];
            crate::regexp::CompiledRegex::compile(&r.pattern, &r.flags)?
        };
        if self.max_heap_bytes != 0 {
            let compiled_bytes = self.charge_compiled_regex_delta(&compiled);
            if compiled_bytes != 0 {
                self.charge_bytes_cold(compiled_bytes);
            }
        }
        if ex >= self.regexp_compiled.len() {
            self.regexp_compiled.resize(ex + 1, None);
        }
        self.regexp_compiled[ex] = Some(compiled);
        Ok(())
    }

    #[inline(always)]
    pub fn get_or_compile_regexp_ref(
        &mut self,
        ex: usize,
    ) -> Result<&crate::regexp::CompiledRegex, String> {
        if !self.has_regexp_compiled(ex) {
            self.populate_regexp_compiled(ex)?;
        }
        // SAFETY: `has_regexp_compiled(ex)` is guaranteed true above.
        Ok(unsafe { self.regexp_compiled.get_unchecked(ex).as_ref().unwrap_unchecked() })
    }

    #[inline]
    pub fn alloc_promise_data(&mut self, data: PromiseData) -> (u32, u32) {
        if self.max_heap_bytes != 0 {
            self.charge_bytes_cold(
                std::mem::size_of::<PromiseData>()
                    + data
                        .reactions
                        .capacity()
                        .saturating_mul(std::mem::size_of::<PromiseReaction>()),
            );
        }
        let pid = if let Some(id) = self.free_promises.pop() {
            self.promises[id as usize] = data;
            id
        } else {
            let id = self.promises.len() as u32;
            self.promises.push(data);
            id
        };
        let oid = self.alloc_obj(self.promise_root_shape, ObjKind::Promise, pid);
        (oid, pid)
    }

    #[inline]
    pub fn alloc_iter(&mut self, kind: IterKind) -> u32 {
        if self.max_heap_bytes != 0 {
            self.charge_bytes_cold(std::mem::size_of::<IterData>());
        }
        let is_arr_iter = matches!(kind, IterKind::Array { .. });
        let data = IterData { kind, index: 0 };
        let iid = if let Some(id) = self.free_iters.pop() {
            self.iters[id as usize] = data;
            id
        } else {
            let id = self.iters.len() as u32;
            self.iters.push(data);
            id
        };
        let shape = if is_arr_iter && self.arr_iter_root_shape != 0 {
            self.arr_iter_root_shape
        } else if self.iterator_proto != INVALID_OBJ && self.iterator_root_shape != 0 {
            self.iterator_root_shape
        } else {
            self.plain_root_shape
        };
        self.alloc_obj(shape, ObjKind::Iterator, iid)
    }

    #[inline]
    pub fn alloc_generator(&mut self, proto: u32, data: GeneratorData) -> u32 {
        if self.max_heap_bytes != 0 {
            self.charge_bytes_cold(
                std::mem::size_of::<GeneratorData>()
                    .saturating_add(
                        data.saved_regs
                            .capacity()
                            .saturating_mul(std::mem::size_of::<Value>()),
                    )
                    .saturating_add(
                        data.saved_args
                            .capacity()
                            .saturating_mul(std::mem::size_of::<Value>()),
                    )
                    .saturating_add(data.saved_handlers.capacity().saturating_mul(6))
                    .saturating_add(data.saved_upvalues.capacity().saturating_mul(16)),
            );
        }
        let gid = if let Some(id) = self.free_generators.pop() {
            let idx = id as usize;
            if data.saved_regs.is_empty() && data.saved_regs.capacity() == 0 {
                let mut recycled_regs = std::mem::take(&mut self.generators[idx].saved_regs);
                recycled_regs.clear();
                self.generators[idx] = data;
                self.generators[idx].saved_regs = recycled_regs;
            } else {
                self.generators[idx] = data;
            }
            id
        } else {
            let id = self.generators.len() as u32;
            self.generators.push(data);
            id
        };
        let shape = if proto == self.generator_proto && self.generator_root_shape != 0 {
            self.generator_root_shape
        } else if proto == self.async_generator_proto && self.async_generator_root_shape != 0 {
            self.async_generator_root_shape
        } else if proto != INVALID_OBJ {
            self.mark_as_proto(proto);
            self.shapes.root_for_proto(proto)
        } else if self.generator_root_shape != 0 {
            self.generator_root_shape
        } else {
            self.plain_root_shape
        };
        self.alloc_obj(shape, ObjKind::Generator, gid)
    }

    /// Allocate a `GeneratorData` copying `regs_slice` directly into a pooled `free_generators`
    /// slot's `saved_regs` buffer (ZERO `malloc`/`free` on steady-state generator & async churn!).
    #[inline]
    pub fn alloc_generator_with_regs_slice(
        &mut self,
        proto: u32,
        mut data: GeneratorData,
        regs_slice: &[Value],
    ) -> u32 {
        if self.max_heap_bytes != 0 {
            self.charge_bytes_cold(
                std::mem::size_of::<GeneratorData>()
                    .saturating_add(regs_slice.len().saturating_mul(std::mem::size_of::<Value>()))
                    .saturating_add(
                        data.saved_args
                            .capacity()
                            .saturating_mul(std::mem::size_of::<Value>()),
                    )
                    .saturating_add(data.saved_handlers.capacity().saturating_mul(6))
                    .saturating_add(data.saved_upvalues.capacity().saturating_mul(16)),
            );
        }
        let gid = if let Some(id) = self.free_generators.pop() {
            let idx = id as usize;
            let mut recycled_regs = std::mem::take(&mut self.generators[idx].saved_regs);
            recycled_regs.clear();
            recycled_regs.extend_from_slice(regs_slice);
            data.saved_regs = recycled_regs;
            self.generators[idx] = data;
            id
        } else {
            data.saved_regs = regs_slice.to_vec();
            let id = self.generators.len() as u32;
            self.generators.push(data);
            id
        };
        let shape = if proto == self.generator_proto && self.generator_root_shape != 0 {
            self.generator_root_shape
        } else if proto == self.async_generator_proto && self.async_generator_root_shape != 0 {
            self.async_generator_root_shape
        } else if proto != INVALID_OBJ {
            self.mark_as_proto(proto);
            self.shapes.root_for_proto(proto)
        } else if self.generator_root_shape != 0 {
            self.generator_root_shape
        } else {
            self.plain_root_shape
        };
        self.alloc_obj(shape, ObjKind::Generator, gid)
    }

    #[inline]
    pub fn alloc_bigint(&mut self, bi: BigIntVal) -> u32 {
        self.alloc_since_gc += 1;
        if self.max_heap_bytes != 0 {
            self.charge_bytes_cold(std::mem::size_of::<BigIntVal>().saturating_add(bi.heap_bytes()));
        }
        if bi.is_heap_allocated() {
            self.has_heap_bigints = true;
        }
        if let Some(id) = self.free_bigints.pop() {
            self.bigints[id as usize] = bi;
            id
        } else {
            let id = self.bigints.len() as u32;
            self.bigints.push(bi);
            id
        }
    }

    /// Reserve a `BigIntVal` slot in-place (avoids 72-byte stack-to-heap copy on recycled slots!).
    #[inline(always)]
    pub fn alloc_bigint_slot(&mut self) -> (u32, &mut BigIntVal) {
        self.alloc_since_gc += 1;
        if self.max_heap_bytes != 0 {
            self.charge_bytes_cold(std::mem::size_of::<BigIntVal>());
        }
        if let Some(id) = self.free_bigints.pop() {
            (id, &mut self.bigints[id as usize])
        } else {
            let id = self.bigints.len() as u32;
            self.bigints.push(BigIntVal::zero());
            (id, &mut self.bigints[id as usize])
        }
    }

    #[inline]
    pub fn alloc_array_buffer(&mut self, data: ArrayBufferData) -> u32 {
        if self.max_heap_bytes != 0 {
            self.charge_bytes_cold(
                std::mem::size_of::<ArrayBufferData>().saturating_add(data.data.capacity()),
            );
        }
        let shared = data.shared;
        let id = if let Some(fid) = self.free_array_buffers.pop() {
            self.array_buffers[fid as usize] = data;
            fid
        } else {
            let nid = self.array_buffers.len() as u32;
            self.array_buffers.push(data);
            nid
        };
        let shape = if shared && self.shared_array_buffer_proto != INVALID_OBJ {
            self.shared_array_buffer_root_shape
        } else if self.array_buffer_proto != INVALID_OBJ {
            self.array_buffer_root_shape
        } else {
            self.plain_root_shape
        };
        self.alloc_obj(shape, ObjKind::ArrayBuffer, id)
    }

    /// Compute the flat 16-byte [`TypedArrayHeader`] for `data` against its backing `ArrayBuffer`.
    #[inline]
    pub fn compute_typed_array_header(&mut self, data: TypedArrayData) -> TypedArrayHeader {
        let kind_bits = data.kind as u32;
        let buf_oid = data.buffer_oid;
        if buf_oid == INVALID_OBJ || (buf_oid as usize) >= self.objects.len() {
            return TypedArrayHeader {
                ptr: std::ptr::null_mut(),
                len: 0,
                kind_flags: kind_bits | TA_FLAG_DETACHED_OR_RESIZABLE,
            };
        }
        let buf_obj = self.objects[buf_oid as usize];
        if buf_obj.kind != ObjKind::ArrayBuffer || (buf_obj.extra as usize) >= self.array_buffers.len() {
            return TypedArrayHeader {
                ptr: std::ptr::null_mut(),
                len: 0,
                kind_flags: kind_bits | TA_FLAG_DETACHED_OR_RESIZABLE,
            };
        }
        let buf = &mut self.array_buffers[buf_obj.extra as usize];
        let imm_flag = if buf.immutable { TA_FLAG_IMMUTABLE } else { 0 };
        if buf.detached {
            return TypedArrayHeader {
                ptr: std::ptr::null_mut(),
                len: 0,
                kind_flags: kind_bits | imm_flag | TA_FLAG_DETACHED_OR_RESIZABLE,
            };
        }
        let resiz_flag = if buf.max_byte_length.is_some() {
            TA_FLAG_DETACHED_OR_RESIZABLE
        } else {
            0
        };
        let buf_len = buf.data.len();
        let es = data.kind.element_size();
        if data.byte_offset > buf_len {
            return TypedArrayHeader {
                ptr: std::ptr::null_mut(),
                len: 0,
                kind_flags: kind_bits | imm_flag | TA_FLAG_DETACHED_OR_RESIZABLE,
            };
        }
        let eff_bytes = match data.byte_length {
            Some(bl) => {
                if data.byte_offset.checked_add(bl).is_none_or(|e| e > buf_len) {
                    return TypedArrayHeader {
                        ptr: std::ptr::null_mut(),
                        len: 0,
                        kind_flags: kind_bits | imm_flag | TA_FLAG_DETACHED_OR_RESIZABLE,
                    };
                }
                bl
            }
            None => buf_len - data.byte_offset,
        };
        let elem_len = eff_bytes / es;
        let Ok(len_u32) = u32::try_from(elem_len) else {
            return TypedArrayHeader {
                ptr: std::ptr::null_mut(),
                len: 0,
                kind_flags: kind_bits | imm_flag | TA_FLAG_DETACHED_OR_RESIZABLE,
            };
        };
        let ptr = if len_u32 == 0 {
            std::ptr::null_mut()
        } else {
            unsafe { buf.data.as_mut_ptr().add(data.byte_offset) }
        };
        TypedArrayHeader {
            ptr,
            len: len_u32,
            kind_flags: kind_bits | imm_flag | resiz_flag,
        }
    }

    /// Allocate a `TypedArrayData` slot while keeping `typed_array_headers` in 1:1 lockstep.
    #[inline]
    pub fn alloc_typed_array_slot(&mut self, data: TypedArrayData) -> u32 {
        if self.max_heap_bytes != 0 {
            self.charge_bytes_cold(std::mem::size_of::<TypedArrayData>());
        }
        let hdr = self.compute_typed_array_header(data);
        if let Some(fid) = self.free_typed_arrays.pop() {
            let idx = fid as usize;
            self.typed_arrays[idx] = data;
            self.typed_array_headers[idx] = hdr;
            fid
        } else {
            let nid = self.typed_arrays.len() as u32;
            self.typed_arrays.push(data);
            self.typed_array_headers.push(hdr);
            nid
        }
    }

    #[inline]
    pub fn alloc_typed_array(&mut self, data: TypedArrayData) -> u32 {
        let kidx = data.kind as usize;
        let id = self.alloc_typed_array_slot(data);
        let shape = if self.typed_array_protos[kidx] != INVALID_OBJ {
            self.typed_array_root_shapes[kidx]
        } else {
            self.plain_root_shape
        };
        self.alloc_obj(shape, ObjKind::TypedArray, id)
    }

    /// Re-synchronize every `TypedArrayHeader` viewing `buf_oid` after detach, transfer, resize,
    /// grow, or immutable transition.
    #[inline]
    pub fn sync_typed_arrays_for_buffer(&mut self, buf_oid: u32) {
        let n = self.typed_arrays.len();
        for i in 0..n {
            let ta = self.typed_arrays[i];
            if ta.buffer_oid == buf_oid {
                self.typed_array_headers[i] = self.compute_typed_array_header(ta);
            }
        }
    }

    /// Rebuild `typed_array_headers` in 1:1 lockstep with `typed_arrays` (used on snapshot hydrate / restore / shrink).
    /// Also keeps `data_view_headers` in 1:1 lockstep when `data_views` is populated (e.g. `BaseRuntimeImage` hydration).
    pub fn sync_all_typed_array_headers(&mut self) {
        let n = self.typed_arrays.len();
        self.typed_array_headers.clear();
        self.typed_array_headers.reserve(n);
        for i in 0..n {
            let ta = self.typed_arrays[i];
            let hdr = self.compute_typed_array_header(ta);
            self.typed_array_headers.push(hdr);
        }
        if !self.data_views.is_empty() || !self.data_view_headers.is_empty() {
            self.sync_all_data_view_headers();
        }
    }

    /// Compute the flat 16-byte [`DataViewHeader`] for `data` against its backing `ArrayBuffer`.
    #[inline]
    pub fn compute_data_view_header(&mut self, data: DataViewData) -> DataViewHeader {
        let buf_oid = data.buffer_oid;
        if buf_oid == INVALID_OBJ || (buf_oid as usize) >= self.objects.len() {
            return DataViewHeader::DETACHED;
        }
        let buf_obj = self.objects[buf_oid as usize];
        if buf_obj.kind != ObjKind::ArrayBuffer
            || (buf_obj.extra as usize) >= self.array_buffers.len()
        {
            return DataViewHeader::DETACHED;
        }
        let buf = &mut self.array_buffers[buf_obj.extra as usize];
        let imm_flag = if buf.immutable { DV_FLAG_IMMUTABLE } else { 0 };
        if buf.detached {
            return DataViewHeader {
                ptr: std::ptr::null_mut(),
                byte_len: 0,
                flags: imm_flag | DV_FLAG_DETACHED_OR_RESIZABLE,
            };
        }
        let resiz_flag = if buf.max_byte_length.is_some() {
            DV_FLAG_DETACHED_OR_RESIZABLE
        } else {
            0
        };
        let buf_len = buf.data.len();
        if data.byte_offset > buf_len {
            return DataViewHeader {
                ptr: std::ptr::null_mut(),
                byte_len: 0,
                flags: imm_flag | DV_FLAG_DETACHED_OR_RESIZABLE,
            };
        }
        let eff_bytes = match data.byte_length {
            Some(bl) => {
                if data.byte_offset.checked_add(bl).is_none_or(|e| e > buf_len) {
                    return DataViewHeader {
                        ptr: std::ptr::null_mut(),
                        byte_len: 0,
                        flags: imm_flag | DV_FLAG_DETACHED_OR_RESIZABLE,
                    };
                }
                bl
            }
            None => buf_len - data.byte_offset,
        };
        let Ok(byte_len_u32) = u32::try_from(eff_bytes) else {
            return DataViewHeader {
                ptr: std::ptr::null_mut(),
                byte_len: 0,
                flags: imm_flag | DV_FLAG_DETACHED_OR_RESIZABLE,
            };
        };
        let ptr = if byte_len_u32 == 0 {
            std::ptr::null_mut()
        } else {
            unsafe { buf.data.as_mut_ptr().add(data.byte_offset) }
        };
        DataViewHeader {
            ptr,
            byte_len: byte_len_u32,
            flags: imm_flag | resiz_flag,
        }
    }

    /// Allocate a `DataViewData` slot while keeping `data_view_headers` in 1:1 lockstep.
    #[inline]
    pub fn alloc_data_view_slot(&mut self, data: DataViewData) -> u32 {
        if self.max_heap_bytes != 0 {
            self.charge_bytes_cold(std::mem::size_of::<DataViewData>());
        }
        if self.data_view_headers.len() != self.data_views.len() {
            self.sync_all_data_view_headers();
        }
        let hdr = self.compute_data_view_header(data);
        if let Some(fid) = self.free_data_views.pop() {
            let idx = fid as usize;
            self.data_views[idx] = data;
            self.data_view_headers[idx] = hdr;
            fid
        } else {
            let nid = self.data_views.len() as u32;
            self.data_views.push(data);
            self.data_view_headers.push(hdr);
            nid
        }
    }

    #[inline]
    pub fn alloc_data_view(&mut self, data: DataViewData) -> u32 {
        let id = self.alloc_data_view_slot(data);
        let shape = if self.data_view_proto != INVALID_OBJ {
            self.data_view_root_shape
        } else {
            self.plain_root_shape
        };
        self.alloc_obj(shape, ObjKind::DataView, id)
    }

    /// Re-synchronize every `DataViewHeader` viewing `buf_oid` after detach, transfer, resize,
    /// grow, or immutable transition.
    #[inline]
    pub fn sync_data_views_for_buffer(&mut self, buf_oid: u32) {
        if self.data_view_headers.len() != self.data_views.len() {
            self.sync_all_data_view_headers();
            return;
        }
        let n = self.data_views.len();
        for i in 0..n {
            let dv = self.data_views[i];
            if dv.buffer_oid == buf_oid {
                self.data_view_headers[i] = self.compute_data_view_header(dv);
            }
        }
    }

    /// Rebuild `data_view_headers` in 1:1 lockstep with `data_views` (used on snapshot hydrate / restore / shrink).
    pub fn sync_all_data_view_headers(&mut self) {
        let n = self.data_views.len();
        self.data_view_headers.clear();
        self.data_view_headers.reserve(n);
        for i in 0..n {
            let dv = self.data_views[i];
            let hdr = self.compute_data_view_header(dv);
            self.data_view_headers.push(hdr);
        }
    }

    #[inline]
    pub fn alloc_proxy(&mut self, target: u32, handler: u32) -> u32 {
        if self.max_heap_bytes != 0 {
            self.charge_bytes_cold(std::mem::size_of::<ProxyData>());
        }
        let data = ProxyData {
            target,
            handler,
            revoked: false,
        };
        let id = if let Some(fid) = self.free_proxies.pop() {
            self.proxies[fid as usize] = data;
            fid
        } else {
            let nid = self.proxies.len() as u32;
            self.proxies.push(data);
            nid
        };
        let null_shape = self.shapes.root_for_proto(INVALID_OBJ);
        self.alloc_obj(null_shape, ObjKind::Proxy, id)
    }

    #[inline]
    pub fn alloc_weak_map(&mut self) -> u32 {
        if self.max_heap_bytes != 0 {
            self.charge_bytes_cold(std::mem::size_of::<WeakMapData>());
        }
        let id = if let Some(fid) = self.free_weak_maps.pop() {
            self.weak_maps[fid as usize] = WeakMapData::default();
            fid
        } else {
            let nid = self.weak_maps.len() as u32;
            self.weak_maps.push(WeakMapData::default());
            nid
        };
        let shape = if self.weak_map_proto != INVALID_OBJ {
            self.weak_map_root_shape
        } else {
            self.plain_root_shape
        };
        self.alloc_obj(shape, ObjKind::WeakMap, id)
    }

    #[inline]
    pub fn alloc_weak_set(&mut self) -> u32 {
        if self.max_heap_bytes != 0 {
            self.charge_bytes_cold(std::mem::size_of::<WeakSetData>());
        }
        let id = if let Some(fid) = self.free_weak_sets.pop() {
            self.weak_sets[fid as usize] = WeakSetData::default();
            fid
        } else {
            let nid = self.weak_sets.len() as u32;
            self.weak_sets.push(WeakSetData::default());
            nid
        };
        let shape = if self.weak_set_proto != INVALID_OBJ {
            self.weak_set_root_shape
        } else {
            self.plain_root_shape
        };
        self.alloc_obj(shape, ObjKind::WeakSet, id)
    }

    #[inline]
    pub fn alloc_weak_ref(&mut self, target_bits: u64) -> u32 {
        if self.max_heap_bytes != 0 {
            self.charge_bytes_cold(std::mem::size_of::<WeakRefData>());
        }
        let data = WeakRefData {
            target: Some(target_bits),
        };
        let id = if let Some(fid) = self.free_weak_refs.pop() {
            self.weak_refs[fid as usize] = data;
            fid
        } else {
            let nid = self.weak_refs.len() as u32;
            self.weak_refs.push(data);
            nid
        };
        let shape = if self.weak_ref_proto != INVALID_OBJ {
            self.weak_ref_root_shape
        } else {
            self.plain_root_shape
        };
        self.alloc_obj(shape, ObjKind::WeakRef, id)
    }

    #[inline]
    pub fn alloc_module_namespace(&mut self, data: ModuleNamespaceData) -> u32 {
        if self.max_heap_bytes != 0 {
            self.charge_bytes_cold(
                std::mem::size_of::<ModuleNamespaceData>()
                    .saturating_add(data.live_bindings.capacity().saturating_mul(12)),
            );
        }
        let id = if let Some(fid) = self.free_module_namespaces.pop() {
            self.module_namespaces[fid as usize] = data;
            fid
        } else {
            let nid = self.module_namespaces.len() as u32;
            self.module_namespaces.push(data);
            nid
        };
        let null_shape = self.shapes.root_for_proto(INVALID_OBJ);
        self.alloc_obj(null_shape, ObjKind::ModuleNamespace, id)
    }

    #[inline]
    pub fn alloc_error(&mut self, name: &str, message: String) -> u32 {
        let data = ErrorData::simple(name, message);
        self.alloc_error_with_data(data, true)
    }

    #[inline]
    pub fn alloc_error_with_data(&mut self, data: ErrorData, define_own_name_msg: bool) -> u32 {
        if self.max_heap_bytes != 0 {
            self.charge_bytes_cold(
                std::mem::size_of::<ErrorData>()
                    .saturating_add(data.name.len())
                    .saturating_add(data.message.len())
                    .saturating_add(
                        data.frames
                            .capacity()
                            .saturating_mul(std::mem::size_of::<RawStackFrame>()),
                    ),
            );
        }
        let name_copy: Box<str> = data.name.clone();
        let msg_copy: Box<str> = data.message.clone();
        let shape = match &*name_copy {
            "TypeError" if self.type_error_proto != INVALID_OBJ => self.type_error_root_shape,
            "ReferenceError" if self.reference_error_proto != INVALID_OBJ => {
                self.reference_error_root_shape
            }
            "RangeError" if self.range_error_proto != INVALID_OBJ => self.range_error_root_shape,
            "SyntaxError" if self.syntax_error_proto != INVALID_OBJ => self.syntax_error_root_shape,
            "URIError" if self.uri_error_proto != INVALID_OBJ => self.uri_error_root_shape,
            "EvalError" if self.eval_error_proto != INVALID_OBJ => self.eval_error_root_shape,
            _ => self.error_root_shape,
        };
        let eid = if let Some(id) = self.free_errors.pop() {
            self.errors[id as usize] = data;
            if !self.prepared_error_stacks.is_empty() {
                self.prepared_error_stacks.remove(&id);
            }
            id
        } else {
            let id = self.errors.len() as u32;
            self.errors.push(data);
            id
        };
        let obj = self.alloc_obj(shape, ObjKind::Error, eid);
        if define_own_name_msg {
            let name_val = Value::from_str_id(self.alloc_str(&name_copy));
            let msg_val = Value::from_str_id(self.alloc_str(&msg_copy));
            self.set_own_prop(obj, kodra_ast::atoms::NAME, name_val);
            self.set_own_prop(obj, kodra_ast::atoms::MESSAGE, msg_val);
        }
        obj
    }

    #[inline]
    pub fn get_slot(&self, obj_id: u32, slot: u16) -> Value {
        let obj = &self.objects[obj_id as usize];
        let idx = slot as usize;
        if idx < INLINE_SLOTS {
            obj.inline_slots[idx]
        } else {
            self.overflow_slots[obj.overflow as usize][idx - INLINE_SLOTS]
        }
    }

    /// Record a 512-object card table write barrier hit when `val` is a heap-tagged reference
    /// (`TAG_STR..=TAG_BIGINT`, single unsigned compare `>= TAG_STR`).
    /// Zero overhead when `card_table_active == false` (single predicted not-taken branch).
    #[inline(always)]
    pub fn write_barrier_obj(&mut self, obj_id: u32, val: Value) {
        if self.gc_scratch.card_table_active && val.bits() >= crate::value::TAG_STR {
            self.gc_scratch.mark_card_dirty(obj_id);
        }
    }

    /// Mark the 64-object word containing `obj_id` dirty (for direct mutations such as `set_proto`
    /// or future JIT/VM write-barrier integration).
    #[inline(always)]
    pub fn mark_card_dirty(&mut self, obj_id: u32) {
        if self.gc_scratch.card_table_active {
            self.gc_scratch.mark_card_dirty(obj_id);
        }
    }

    /// Record a Map remembered-set hit when `key` or `val` is a heap-tagged reference.
    #[inline(always)]
    pub fn write_barrier_map(&mut self, mid: u32, key: Value, val: Value) {
        if self.gc_scratch.card_table_active
            && (val.bits() >= crate::value::TAG_STR || key.bits() >= crate::value::TAG_STR)
        {
            self.gc_scratch.mark_map_dirty(mid);
        }
    }

    #[inline(always)]
    pub fn mark_map_dirty(&mut self, mid: u32) {
        if self.gc_scratch.card_table_active {
            self.gc_scratch.mark_map_dirty(mid);
        }
    }

    /// Record a Set remembered-set hit when `val` is a heap-tagged reference.
    #[inline(always)]
    pub fn write_barrier_set(&mut self, sid: u32, val: Value) {
        if self.gc_scratch.card_table_active && val.bits() >= crate::value::TAG_STR {
            self.gc_scratch.mark_set_dirty(sid);
        }
    }

    /// Reconcile `ShapeTable` growth into `allocated_bytes` when `max_heap_bytes != 0`.
    #[cold]
    #[inline(never)]
    pub(crate) fn sync_shape_bytes_cold(&mut self) {
        let cur = self.shapes.total_bytes();
        let prev = self.tracked_shape_bytes;
        if cur > prev {
            self.tracked_shape_bytes = cur;
            self.charge_bytes_cold(cur - prev);
        }
    }

    #[inline]
    pub fn set_slot(&mut self, obj_id: u32, slot: u16, val: Value) {
        let Some(next_slot_len) = slot.checked_add(1) else {
            self.shape_slot_overflow = true;
            return;
        };
        let idx = slot as usize;
        if idx >= crate::shape::MAX_SHAPE_SLOTS {
            self.shape_slot_overflow = true;
            return;
        }
        if idx < INLINE_SLOTS {
            let obj = &mut self.objects[obj_id as usize];
            obj.inline_slots[idx] = val;
            if next_slot_len > obj.slot_len {
                obj.slot_len = next_slot_len;
            }
        } else {
            let ov_idx = idx - INLINE_SLOTS;
            let mut ov_id = self.objects[obj_id as usize].overflow;
            if ov_id == NO_OVERFLOW {
                ov_id = self.alloc_overflow_with_cap(8);
                self.objects[obj_id as usize].overflow = ov_id;
                // Newly attached young overflow vector on an existing object must dirty its card
                // even when `val` is a primitive so Minor GC marks `ov_id`!
                self.mark_card_dirty(obj_id);
            }
            let ov = &mut self.overflow_slots[ov_id as usize];
            let mut grow_bytes = 0usize;
            if ov_idx >= ov.len() {
                let old_len = ov.len();
                let new_len = ov_idx + 1;
                if ov.capacity() < new_len {
                    ov.reserve(new_len.max(8) - old_len);
                }
                ov.resize(new_len, Value::UNDEFINED);
                self.overflow_headers[ov_id as usize] = ArrayHeader {
                    ptr: ov.as_mut_ptr(),
                    len: new_len,
                };
                if self.max_heap_bytes != 0 {
                    grow_bytes = (new_len - old_len).saturating_mul(std::mem::size_of::<Value>());
                }
            }
            ov[ov_idx] = val;
            if grow_bytes != 0 {
                self.charge_bytes_cold(grow_bytes);
            }
            if next_slot_len > self.objects[obj_id as usize].slot_len {
                self.objects[obj_id as usize].slot_len = next_slot_len;
            }
        }
        self.write_barrier_obj(obj_id, val);
    }

    #[inline]
    pub fn get_own_prop(&self, obj_id: u32, key: Atom) -> Option<Value> {
        let shape = self.objects[obj_id as usize].shape;
        let slot = self.shapes.get(shape).lookup(key)?;
        Some(self.get_slot(obj_id, slot))
    }

    /// Fallible version of [`Self::set_own_prop`]: returns `Err(())` instead of wrapping `u16`
    /// when `obj_id`'s shape already reached [`crate::shape::MAX_SHAPE_SLOTS`] properties.
    #[inline]
    pub fn try_set_own_prop(
        &mut self,
        obj_id: u32,
        key: Atom,
        val: Value,
    ) -> Result<(ShapeId, ShapeId, u16), ()> {
        let old_shape = self.objects[obj_id as usize].shape;
        let Some((new_shape, slot)) = self.shapes.try_transition_add(old_shape, key) else {
            return Err(());
        };
        if new_shape != old_shape {
            self.objects[obj_id as usize].shape = new_shape;
            if self.max_heap_bytes != 0 {
                self.sync_shape_bytes_cold();
            }
        }
        self.set_slot(obj_id, slot, val);
        Ok((old_shape, new_shape, slot))
    }

    /// Set own property, transitioning shape if new, returning `(old_shape, new_shape, slot)`.
    /// Calls `try_transition_add` directly (eliminates double `Shape::lookup` on new property adds!).
    /// On `MAX_SHAPE_SLOTS` overflow, latches `self.shape_slot_overflow = true` and leaves slot 0 untouched.
    #[inline]
    pub fn set_own_prop(&mut self, obj_id: u32, key: Atom, val: Value) -> (ShapeId, ShapeId, u16) {
        match self.try_set_own_prop(obj_id, key, val) {
            Ok(res) => res,
            Err(()) => {
                self.shape_slot_overflow = true;
                let old_shape = self.objects[obj_id as usize].shape;
                (old_shape, old_shape, u16::MAX)
            }
        }
    }

    /// Fallible version of [`Self::set_own_prop_with_attrs`].
    #[inline]
    pub fn try_set_own_prop_with_attrs(
        &mut self,
        obj_id: u32,
        key: Atom,
        val: Value,
        attrs: u8,
    ) -> Result<(ShapeId, ShapeId, u16), ()> {
        let old_shape = self.objects[obj_id as usize].shape;
        let Some((new_shape, slot)) =
            self.shapes.try_transition_add_with_attrs(old_shape, key, attrs)
        else {
            return Err(());
        };
        if new_shape != old_shape {
            self.objects[obj_id as usize].shape = new_shape;
            if self.max_heap_bytes != 0 {
                self.sync_shape_bytes_cold();
            }
        }
        self.set_slot(obj_id, slot, val);
        Ok((old_shape, new_shape, slot))
    }

    /// Set own property with explicit 3-bit data property attributes stored directly on `Shape`.
    #[inline]
    pub fn set_own_prop_with_attrs(
        &mut self,
        obj_id: u32,
        key: Atom,
        val: Value,
        attrs: u8,
    ) -> (ShapeId, ShapeId, u16) {
        match self.try_set_own_prop_with_attrs(obj_id, key, val, attrs) {
            Ok(res) => res,
            Err(()) => {
                self.shape_slot_overflow = true;
                let old_shape = self.objects[obj_id as usize].shape;
                (old_shape, old_shape, u16::MAX)
            }
        }
    }

    pub fn delete_own_prop(&mut self, obj_id: u32, key: Atom) -> bool {
        let old_shape = self.objects[obj_id as usize].shape;
        if (self.objects[obj_id as usize].flags & (FLAG_SEALED | FLAG_FROZEN)) != 0 {
            return self.shapes.get(old_shape).lookup(key).is_none();
        }
        let (new_shape, removed) = self.shapes.without_key(old_shape, key);
        let Some(rem_slot) = removed else {
            return true;
        };
        let old_len = self.objects[obj_id as usize].slot_len as usize;
        let mut vals = Vec::with_capacity(old_len.saturating_sub(1));
        for s in 0..old_len {
            if s != rem_slot as usize {
                vals.push(self.get_slot(obj_id, s as u16));
            }
        }
        self.objects[obj_id as usize].shape = new_shape;
        self.objects[obj_id as usize].slot_len = vals.len() as u16;
        let inline_n = vals.len().min(INLINE_SLOTS);
        self.objects[obj_id as usize].inline_slots[..inline_n].copy_from_slice(&vals[..inline_n]);
        if inline_n < INLINE_SLOTS {
            self.objects[obj_id as usize].inline_slots[inline_n..INLINE_SLOTS]
                .fill(Value::UNDEFINED);
        }
        if vals.len() > INLINE_SLOTS {
            let ov_id = self.objects[obj_id as usize].overflow;
            if ov_id != NO_OVERFLOW {
                let slot = &mut self.overflow_slots[ov_id as usize];
                slot.clear();
                slot.extend_from_slice(&vals[INLINE_SLOTS..]);
                self.sync_overflow_header(ov_id as usize);
            } else {
                let id = self.alloc_overflow_from_slice(&vals[INLINE_SLOTS..]);
                self.objects[obj_id as usize].overflow = id;
                self.mark_card_dirty(obj_id);
            }
        } else {
            self.objects[obj_id as usize].overflow = NO_OVERFLOW;
        }
        true
    }

    /// Lookup property walking the prototype chain. Returns `(value, owner_obj_id, slot_if_found)`.
    #[inline]
    pub fn get_prop_chain(&self, obj_id: u32, key: Atom) -> Option<(Value, u32, u16)> {
        let mut cur = obj_id;
        let mut depth = 0;
        while cur != INVALID_OBJ && depth < 64 {
            let shape_id = self.objects[cur as usize].shape;
            let shape = self.shapes.get(shape_id);
            if let Some(slot) = shape.lookup(key) {
                return Some((self.get_slot(cur, slot), cur, slot));
            }
            cur = shape.proto;
            depth += 1;
        }
        None
    }

    /// Single-pass prototype-chain lookup returning the first matching own accessor or data slot.
    /// Eliminates double prototype walks (`find_accessor_slow` + `get_prop_chain`) in `Vm::get_elem`
    /// when a global accessor bloom bit matches a prototype elsewhere in the heap (e.g. `Symbol.toStringTag`).
    #[inline]
    pub(crate) fn get_prop_or_accessor_chain(
        &self,
        obj_id: u32,
        key: Atom,
        check_accessors: bool,
        check_all_accessors: bool,
    ) -> PropChainLookup {
        let mut cur = obj_id;
        let mut depth = 0;
        while cur != INVALID_OBJ && depth < 64 {
            let cur_obj = self.objects[cur as usize];
            if cur_obj.kind == ObjKind::Proxy {
                return PropChainLookup::Proxy(cur);
            }
            let shape_id = cur_obj.shape;
            let shape = self.shapes.get(shape_id);
            if check_accessors && (check_all_accessors || shape.may_have_own_accessor(key)) {
                if let Some(acc) = self.accessors.get(&(cur, key)) {
                    return PropChainLookup::Accessor(acc.clone());
                }
            }
            if let Some(slot) = shape.lookup(key) {
                return PropChainLookup::Value(self.get_slot(cur, slot));
            }
            if cur != obj_id
                && cur_obj.kind == ObjKind::Array
                && (cur_obj.flags & crate::builtins::FLAG_IS_ITERATOR) == 0
                && key == kodra_ast::atoms::LENGTH
            {
                return PropChainLookup::Value(self.array_len_value(cur_obj.extra as usize));
            }
            cur = shape.proto;
            depth += 1;
        }
        PropChainLookup::Missing
    }

    #[inline]
    pub fn set_proto(&mut self, obj_id: u32, new_proto: u32) {
        self.mark_as_proto(new_proto);
        let old_shape = self.objects[obj_id as usize].shape;
        let new_shape = self.shapes.with_proto(old_shape, new_proto);
        self.objects[obj_id as usize].shape = new_shape;
        if new_proto != INVALID_OBJ {
            self.mark_card_dirty(obj_id);
        }
    }

    #[inline]
    pub fn get_proto(&self, obj_id: u32) -> u32 {
        let shape = self.objects[obj_id as usize].shape;
        self.shapes.get(shape).proto
    }

    /// Reclaim excess physical pages & bloated `Vec`/`FxHashMap` capacities after
    /// `Vm::restore_request_checkpoint` while keeping 2× warm headroom (0 reallocs on normal requests).
    /// Returns approximate physical `ObjectsArena` bytes advised via `madvise(MADV_DONTNEED)`.
    pub fn shrink_after_checkpoint_restore(&mut self) -> usize {
        #[inline]
        fn shrink_vec<T>(v: &mut Vec<T>, min_keep: usize) -> bool {
            let target = v.len().saturating_mul(2).max(min_keep);
            if v.capacity() > target.saturating_mul(2) {
                v.shrink_to(target);
                true
            } else {
                false
            }
        }
        #[inline]
        fn shrink_map<K, V, S>(m: &mut std::collections::HashMap<K, V, S>, min_keep: usize)
        where
            K: Eq + Hash,
            S: std::hash::BuildHasher,
        {
            let target = m.len().saturating_mul(2).max(min_keep);
            if m.capacity() > target.saturating_mul(2) {
                m.shrink_to(target);
            }
        }

        let advised_bytes = self.objects.release_unused_pages();

        // Safely promote any pre-checkpoint `0xFD` arena strings still surviving in `0..strings.len()`
        // (and re-point any `0xFE` slices referencing them) before resetting arena chunks in O(1)!
        if self.gc_scratch.str_arena.alloc_count > 0
            || self.gc_scratch.str_arena.capacity_bytes() > 64 * 1024
        {
            let str_len = self.strings.len();
            if self.gc_scratch.str_arena.alloc_count > 0
                && self.gc_scratch.str_arena.min_sid < str_len
            {
                let mut fixups: Vec<(usize, usize, usize)> = Vec::new();
                if self.has_str_slices {
                    for sid in 0..str_len {
                        if let Some(owner_sid) = self.strings[sid].slice_owner_sid() {
                            let oidx = owner_sid as usize;
                            if oidx < str_len && self.strings[oidx].is_arena() {
                                let off = (self.strings[sid].as_bytes().as_ptr() as usize)
                                    - (self.strings[oidx].as_bytes().as_ptr() as usize);
                                fixups.push((sid, oidx, off));
                            }
                        }
                    }
                }
                let lo = self.gc_scratch.str_arena.min_sid;
                let hi = self.gc_scratch.str_arena.max_sid.min(str_len - 1);
                for sid in lo..=hi {
                    if self.strings[sid].is_arena() {
                        self.strings[sid].promote_arena_to_heap();
                    }
                }
                for (sid, oidx, off) in fixups {
                    let base = self.strings[oidx].as_bytes().as_ptr();
                    unsafe {
                        self.strings[sid].set_slice_ptr(base.add(off));
                    }
                }
            }
            self.gc_scratch.str_arena.reset_after_gc(false);
        }

        // Reclaim bloated GC mark bitsets & worklists left behind by spike requests
        self.gc_scratch
            .shrink_after_checkpoint(self.objects.len(), self.strings.len());

        // Cap idle recycled heap String buffer pool (~3.5 MiB/VM worst case -> ~40 KiB warm cache)
        const CHECKPOINT_POOL_CAPS: [usize; STR_POOL_BUCKETS] = [32, 32, 16, 8, 4];
        for (bucket, &cap_lim) in self.str_buf_pool.iter_mut().zip(CHECKPOINT_POOL_CAPS.iter()) {
            if bucket.len() > cap_lim {
                bucket.truncate(cap_lim);
            }
            shrink_vec(bucket, cap_lim);
        }
        if self.gc_scratch.match_array_pool.len() > 32 {
            self.gc_scratch.match_array_pool.truncate(32);
        }
        shrink_vec(&mut self.gc_scratch.match_array_pool, 32);
        if self.gc_scratch.pooled_array_vecs.len() > 128 {
            self.gc_scratch.pooled_array_vecs.truncate(128);
        }
        shrink_vec(&mut self.gc_scratch.pooled_array_vecs, 128);
        if self.gc_scratch.pooled_overflow_vecs.len() > 64 {
            self.gc_scratch.pooled_overflow_vecs.truncate(64);
        }
        shrink_vec(&mut self.gc_scratch.pooled_overflow_vecs, 64);
        if self.gc_scratch.pooled_uv_vecs.len() > 32 {
            self.gc_scratch.pooled_uv_vecs.truncate(32);
        }
        shrink_vec(&mut self.gc_scratch.pooled_uv_vecs, 32);
        self.gc_scratch.free_spans.clear();
        shrink_vec(&mut self.gc_scratch.free_spans, 32);

        shrink_vec(&mut self.strings, 1024);
        shrink_map(&mut self.str_intern, 1024);
        let shrank_arrays = shrink_vec(&mut self.arrays, 512);
        shrink_vec(&mut self.array_headers, 512);
        let shrank_overflow = shrink_vec(&mut self.overflow_slots, 512);
        shrink_vec(&mut self.overflow_headers, 512);
        let shrank_closures = shrink_vec(&mut self.closures, 512);
        shrink_vec(&mut self.closure_headers, 512);
        shrink_vec(&mut self.upvalues, 512);
        shrink_vec(&mut self.native_fns, 256);
        shrink_vec(&mut self.bound_fns, 128);
        shrink_vec(&mut self.maps, 128);
        shrink_vec(&mut self.sets, 128);
        shrink_vec(&mut self.dates, 64);
        shrink_vec(&mut self.regexps, 64);
        shrink_vec(&mut self.regexp_compiled, 64);
        shrink_vec(&mut self.errors, 64);
        shrink_vec(&mut self.promises, 256);
        shrink_vec(&mut self.iters, 128);
        shrink_vec(&mut self.generators, 128);
        shrink_vec(&mut self.bigints, 64);
        let shrank_array_buffers = shrink_vec(&mut self.array_buffers, 32);
        let shrank_typed_arrays = shrink_vec(&mut self.typed_arrays, 32);
        shrink_vec(&mut self.typed_array_headers, 32);
        let shrank_data_views = shrink_vec(&mut self.data_views, 32);
        shrink_vec(&mut self.data_view_headers, 32);
        shrink_vec(&mut self.proxies, 32);
        shrink_vec(&mut self.weak_maps, 16);
        shrink_vec(&mut self.weak_sets, 16);
        shrink_vec(&mut self.weak_refs, 16);
        shrink_vec(&mut self.module_namespaces, 32);

        shrink_vec(&mut self.free_objects, 128);
        shrink_vec(&mut self.free_arrays, 128);
        shrink_vec(&mut self.free_overflow, 128);
        shrink_vec(&mut self.free_strings, 128);
        shrink_vec(&mut self.free_closures, 128);
        shrink_vec(&mut self.free_upvalues, 128);
        shrink_vec(&mut self.free_maps, 64);
        shrink_vec(&mut self.free_sets, 64);
        shrink_vec(&mut self.free_dates, 64);
        shrink_vec(&mut self.free_regexps, 64);
        shrink_vec(&mut self.free_errors, 64);
        shrink_vec(&mut self.free_promises, 128);
        shrink_vec(&mut self.free_iters, 64);
        shrink_vec(&mut self.free_generators, 64);
        shrink_vec(&mut self.free_bigints, 32);
        shrink_vec(&mut self.free_array_buffers, 32);
        shrink_vec(&mut self.free_typed_arrays, 32);
        shrink_vec(&mut self.free_data_views, 32);
        shrink_vec(&mut self.free_proxies, 32);
        shrink_vec(&mut self.free_bound_fns, 64);
        shrink_vec(&mut self.free_native_fns, 64);

        shrink_map(&mut self.array_sparse_lengths, 32);
        shrink_map(&mut self.template_cache, 32);
        shrink_map(&mut self.arguments_map, 32);
        shrink_map(&mut self.prepared_error_stacks, 32);
        shrink_map(&mut self.charged_regexp_inners, 32);
        shrink_map(&mut self.shape_keys_cache, 64);
        shrink_map(&mut self.shape_own_keys_cache, 64);
        shrink_map(&mut self.shape_enum_keys_cache, 64);

        // Re-sync side header tables ONLY when the backing Vec actually shrank/reallocated
        if shrank_arrays {
            self.sync_all_array_headers();
        }
        if shrank_overflow {
            self.sync_all_overflow_headers();
        }
        if shrank_closures {
            self.sync_all_closure_headers();
        }
        if shrank_array_buffers || shrank_typed_arrays {
            self.sync_all_typed_array_headers();
        } else if shrank_data_views || self.data_view_headers.len() != self.data_views.len() {
            self.sync_all_data_view_headers();
        }
        advised_bytes
    }

    /// Rebuild `str_intern` from `self.strings` (used by `restore_request_checkpoint` on the cold
    /// `!prefix_intact` / delta-mismatch path so `RequestCheckpoint` does not duplicate `str_intern`).
    #[cold]
    #[inline(never)]
    pub(crate) fn rebuild_str_intern_from_strings(&mut self) {
        self.str_intern.clear();
        for (idx, js) in self.strings.iter().enumerate() {
            if idx == 0 || (!js.is_empty() && !js.is_slice() && js.len() <= STR_INTERN_MAX_LEN) {
                self.str_intern.entry(js.clone()).or_insert(idx as u32);
            }
        }
    }

    /// Approximate private heap bytes owned by this `Heap` (for process-wide pool byte capping).
    pub fn approx_memory_bytes(&self) -> usize {
        let mut total = self.objects.len().saturating_mul(std::mem::size_of::<JsObject>());
        total = total.saturating_add(
            self.overflow_slots
                .capacity()
                .saturating_mul(std::mem::size_of::<Vec<Value>>()),
        );
        for v in &self.overflow_slots {
            total = total.saturating_add(v.capacity().saturating_mul(std::mem::size_of::<Value>()));
        }
        total = total.saturating_add(
            self.arrays
                .capacity()
                .saturating_mul(std::mem::size_of::<Vec<Value>>()),
        );
        for v in &self.arrays {
            total = total.saturating_add(v.capacity().saturating_mul(std::mem::size_of::<Value>()));
        }
        total = total.saturating_add(
            self.strings
                .capacity()
                .saturating_mul(std::mem::size_of::<JsStr>()),
        );
        for s in &self.strings {
            total = total.saturating_add(s.heap_bytes());
        }
        total = total.saturating_add(self.str_intern.capacity().saturating_mul(48));
        total = total.saturating_add(
            self.closures
                .capacity()
                .saturating_mul(std::mem::size_of::<ClosureData>()),
        );
        for c in &self.closures {
            total = total.saturating_add(c.upvalues.capacity().saturating_mul(4));
        }
        total = total.saturating_add(
            self.upvalues
                .capacity()
                .saturating_mul(std::mem::size_of::<UpvalueState>()),
        );
        total = total.saturating_add(
            self.native_fns
                .capacity()
                .saturating_mul(std::mem::size_of::<NativeFnData>()),
        );
        total = total.saturating_add(
            self.bound_fns
                .capacity()
                .saturating_mul(std::mem::size_of::<BoundFnData>()),
        );
        total = total.saturating_add(
            self.module_namespaces
                .capacity()
                .saturating_mul(std::mem::size_of::<ModuleNamespaceData>()),
        );
        for ns in &self.module_namespaces {
            total = total.saturating_add(ns.live_bindings.capacity().saturating_mul(12));
        }
        total = total.saturating_add(self.shapes.total_bytes());
        total = total.saturating_add(self.count_strong_collection_bytes());
        total = total.saturating_add(self.accessors.capacity().saturating_mul(32));
        total = total.saturating_add(self.str_l1.len().saturating_mul(32));
        total
    }
}

pub(crate) const STR_L1_LEN: usize = 1024;

#[inline]
pub(crate) fn alloc_str_l1() -> Box<[[u64; 4]]> {
    vec![[0u64; 4]; STR_L1_LEN].into_boxed_slice()
}

/// ECMA-262 §7.2.11 `SameValueZero(x, y)` for JS `Map`/`Set` keys (handling `-0 === +0`,
/// `NaN === NaN`, interned/non-interned strings, and BigInt numeric equality).
#[inline]
pub fn same_value_zero(heap: &Heap, a: Value, b: Value) -> bool {
    if a.bits() == b.bits() {
        return true;
    }
    if let (Some(fa), Some(fb)) = (a.as_number(), b.as_number()) {
        return fa == fb || (fa.is_nan() && fb.is_nan());
    }
    if let (Some(sa), Some(sb)) = (a.as_str_id(), b.as_str_id()) {
        return heap.str_ref(sa) == heap.str_ref(sb);
    }
    if let (Some(ba), Some(bb)) = (a.as_bigint_id(), b.as_bigint_id()) {
        return heap.bigints[ba as usize] == heap.bigints[bb as usize];
    }
    false
}

pub fn map_key_hash(heap: &Heap, v: Value) -> u64 {
    if v.is_int() {
        return if v.as_int_unchecked() == 0 { 0u64 } else { v.bits() };
    }
    if let Some(f) = v.as_f64() {
        if f == 0.0 {
            return 0u64;
        }
        if f.is_nan() {
            return Value::NAN.bits();
        }
        let i = f as i32;
        if (i as f64) == f {
            return Value::from_int(i).bits();
        }
        return f.to_bits();
    }
    if let Some(sid) = v.as_str_id() {
        let js = &heap.strings[sid as usize];
        // Fast path: 0..=24B inline strings (and rare 24B UTF-8-tail interned strings) use raw tag bits!
        // All >= 25B strings (0xFD arena, 0xFE slice, 0xFF heap) use content hash `0xFFF8_...` (0 mismatches!).
        if js.is_inline() || js.len() <= STR_INTERN_MAX_LEN {
            return v.bits();
        }
        // Hash non-interned strings (>24 bytes) into the reserved `0xFFF8_...` tag space
        // (strictly disjoint from all finite/Inf `f64`, canonical `NaN`, and `TAG_INT..=TAG_BIGINT`).
        let mut h = rustc_hash::FxHasher::default();
        0x517cc1b727220a95u64.hash(&mut h);
        js.as_str().hash(&mut h);
        return (h.finish() & 0x0000_FFFF_FFFF_FFFF) | 0xFFF8_0000_0000_0001;
    }
    if let Some(bid) = v.as_bigint_id() {
        return crate::bigint::bigint_hash_key(heap, bid);
    }
    v.bits()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn js_str_inline_and_heap_invariants() {
        assert_eq!(std::mem::size_of::<JsStr>(), 24);
        assert_eq!(std::mem::align_of::<JsStr>(), 8);

        let empty = JsStr::EMPTY;
        assert!(!empty.is_heap());
        assert_eq!(empty.len(), 0);
        assert!(empty.is_empty());
        assert_eq!(empty.as_str(), "");

        // All lengths 0..=23 must stay inline with zero heap allocation
        for n in 0..=JS_STR_INLINE_CAP {
            let src = "x".repeat(n);
            let s = JsStr::from(src.as_str());
            assert!(!s.is_heap(), "len {n} should be inline");
            assert_eq!(s.len(), n);
            assert_eq!(s.as_str(), src.as_str());
            assert_eq!(s.clone(), s);
            let from_string = JsStr::from(src.clone());
            assert!(!from_string.is_heap());
            assert_eq!(from_string, s);
            let from_box = JsStr::from(src.clone().into_boxed_str());
            assert!(!from_box.is_heap());
            assert_eq!(from_box, s);
        }

        // UTF-8 multi-byte string fitting in 23 bytes ("Cliente 319 São Paulo" = 22 bytes)
        let utf8 = "Cliente 319 São Paulo";
        assert_eq!(utf8.len(), 22);
        let u = JsStr::from(utf8);
        assert!(!u.is_heap());
        assert_eq!(&*u, utf8);

        // 24-byte ASCII-ending strings MUST stay inline (ZERO malloc!):
        // ISO-8601 Date.toISOString(), 24-hex ObjectId, all-NUL 24B, 0x7F tail, UTF-8 prefix + ASCII tail!
        let iso = "2026-01-15T10:30:00.000Z";
        assert_eq!(iso.len(), 24);
        let js_iso = JsStr::from(iso);
        assert!(!js_iso.is_heap(), "24B ISO-8601 must be inline");
        assert_eq!(js_iso.len(), 24);
        assert!(!js_iso.is_empty());
        assert_eq!(js_iso.as_str(), iso);
        assert_eq!(js_iso.clone(), js_iso);
        assert_eq!(JsStr::from(iso.to_string()), js_iso);
        assert!(!JsStr::from(iso.to_string()).is_heap());
        assert_eq!(JsStr::from(iso.to_string().into_boxed_str()), js_iso);
        assert!(!JsStr::from(iso.to_string().into_boxed_str()).is_heap());

        let oid24 = "507f1f77bcf86cd799439011";
        assert_eq!(oid24.len(), 24);
        let js_oid = JsStr::from(oid24);
        assert!(!js_oid.is_heap());
        assert_eq!(js_oid.len(), 24);
        assert_ne!(js_oid, js_iso);

        // Edge case: 24 NUL bytes (b[23] == 0x00) must NOT collide with EMPTY (b[23] == 0x80)!
        let nul24_str = "\0".repeat(24);
        let js_nul24 = JsStr::from(nul24_str.as_str());
        assert!(!js_nul24.is_heap());
        assert!(!js_nul24.is_empty());
        assert_eq!(js_nul24.len(), 24);
        assert_eq!(js_nul24.as_str(), nul24_str.as_str());
        assert_ne!(js_nul24, JsStr::EMPTY);
        assert_ne!(JsStr::EMPTY, js_nul24);
        let nul23_str = "\0".repeat(23);
        let js_nul23 = JsStr::from(nul23_str.as_str());
        assert!(!js_nul23.is_heap());
        assert_eq!(js_nul23.len(), 23);
        assert_ne!(js_nul24, js_nul23);

        // Edge case: 24B ending in 0x7F (max ASCII byte) stays inline
        let del24_str = format!("{}\x7f", "a".repeat(23));
        assert_eq!(del24_str.len(), 24);
        let js_del24 = JsStr::from(del24_str.as_str());
        assert!(!js_del24.is_heap());
        assert_eq!(js_del24.len(), 24);
        assert_eq!(js_del24.as_str(), del24_str.as_str());

        // Edge case: 24B containing multi-byte UTF-8 earlier, ending in ASCII stays inline
        let mixed24 = "São Paulo 2026-01-15!ok"; // "ã" is 2 bytes -> 23 chars = 24 UTF-8 bytes
        assert_eq!(mixed24.len(), 24);
        let js_mixed24 = JsStr::from(mixed24);
        assert!(!js_mixed24.is_heap());
        assert_eq!(js_mixed24.len(), 24);
        assert_eq!(js_mixed24.as_str(), mixed24);

        // Edge case: 24B ending in multi-byte UTF-8 (`b[23] >= 0x80`) MUST go to heap!
        let utf8_tail_24 = format!("{}é", "0".repeat(22)); // 22 + 2 = 24 bytes, ends in 0xA9
        assert_eq!(utf8_tail_24.len(), 24);
        assert!(utf8_tail_24.as_bytes()[23] >= 0x80);
        let mut js_u24 = JsStr::from(utf8_tail_24.as_str());
        assert!(js_u24.is_heap(), "24B ending in non-ASCII byte must use heap");
        assert_eq!(js_u24.len(), 24);
        assert_eq!(js_u24.as_str(), utf8_tail_24.as_str());
        assert_eq!(js_u24.clone(), js_u24);
        assert_eq!(JsStr::from(utf8_tail_24.clone()), js_u24);
        assert!(JsStr::from(utf8_tail_24.clone()).is_heap());
        assert_ne!(js_u24, js_iso);
        assert_ne!(js_iso, js_u24);
        assert_ne!(js_u24, JsStr::EMPTY);
        js_u24.clear_for_gc();
        assert!(!js_u24.is_heap());
        assert!(js_u24.is_empty());
        assert_eq!(js_u24, JsStr::EMPTY);

        // Hash & Borrow<str> parity across inline (0..=23, 24 ASCII) and heap (24 UTF-8 tail, 25, 1000)
        for sample in [
            "",
            "a",
            "x".repeat(23).as_str(),
            iso,
            nul24_str.as_str(),
            del24_str.as_str(),
            mixed24,
            utf8_tail_24.as_str(),
            "y".repeat(25).as_str(),
            "z".repeat(1000).as_str(),
        ] {
            let js = JsStr::from(sample);
            let mut h1 = rustc_hash::FxHasher::default();
            let mut h2 = rustc_hash::FxHasher::default();
            js.hash(&mut h1);
            sample.hash(&mut h2);
            assert_eq!(h1.finish(), h2.finish(), "Hash mismatch for len={}", sample.len());
            let borrowed: &str = js.borrow();
            assert_eq!(borrowed, sample);
            let mut map: FxHashMap<JsStr, usize> = FxHashMap::default();
            map.insert(js.clone(), sample.len());
            assert_eq!(map.get(sample), Some(&sample.len()));
        }

        // 25+ bytes go to heap and preserve content across clone/eq/drop/clear_for_gc
        for n in [25usize, 32, 64, 278, 1000] {
            let src = "a".repeat(n);
            let mut s = JsStr::from(src.as_str());
            assert!(s.is_heap(), "len {n} must be heap");
            assert_eq!(s.len(), src.len());
            assert_eq!(s.as_str(), src.as_str());
            assert_ne!(s, js_iso);
            assert_ne!(js_iso, s);
            let cloned = s.clone();
            assert_eq!(cloned, s);
            let mut big = String::with_capacity(n + 8192);
            big.push_str(&src);
            let stolen = JsStr::from(big);
            assert!(stolen.is_heap());
            assert_eq!(stolen, s);
            s.clear_for_gc();
            assert!(!s.is_heap());
            assert!(s.is_empty());
            assert_eq!(s.len(), 0);
            assert_eq!(s, JsStr::EMPTY);
        }
    }

    #[test]
    fn js_str_intern_borrow_and_map_key_hash_parity() {
        let mut heap = Heap::new();
        let id1 = heap.alloc_str("GET");
        let id2 = heap.alloc_str("GET");
        assert_eq!(id1, id2);
        let id_uninterned = heap.alloc_str_uninterned("GET");
        assert_ne!(id1, id_uninterned);
        assert_eq!(heap.str_ref(id1), heap.str_ref(id_uninterned));

        // 24-byte ASCII-ending ISO-8601 strings are inline (zero malloc!) AND canonically interned
        let iso1 = heap.alloc_str("2026-01-15T10:30:00.000Z");
        let iso2 = heap.alloc_string("2026-01-15T10:30:00.000Z".to_string());
        assert_eq!(iso1, iso2);
        assert!(!heap.strings[iso1 as usize].is_heap());
        assert_eq!(
            map_key_hash(&heap, Value::from_str_id(iso1)),
            map_key_hash(&heap, Value::from_str_id(iso2))
        );

        // 24-byte UTF-8 multi-byte tail goes to heap and is still canonically interned
        let u24_src = format!("{}é", "0".repeat(22));
        let u24_a = heap.alloc_str(&u24_src);
        let u24_b = heap.alloc_string(u24_src.clone());
        assert_eq!(u24_a, u24_b);
        assert!(heap.strings[u24_a as usize].is_heap());

        // 25..=32 byte strings are NOT pushed into `str_intern` (zero malloc/intern pollution;
        // `alloc_str` routes 25..=512B to `0xFD` StringBumpArena, `alloc_string` steals `0xFF`)
        // while `map_key_hash` matches identically by content hash (`0xFFF8_...`)!
        let mid1 = heap.alloc_str("/api/v1/orders/checkout?tenant=");
        let mid2 = heap.alloc_string("/api/v1/orders/checkout?tenant=".to_string());
        assert_ne!(mid1, mid2);
        assert!(heap.strings[mid1 as usize].is_arena());
        assert!(heap.strings[mid2 as usize].is_heap());
        assert_eq!(heap.strings[mid1 as usize], heap.strings[mid2 as usize]);
        assert_eq!(
            map_key_hash(&heap, Value::from_str_id(mid1)),
            map_key_hash(&heap, Value::from_str_id(mid2))
        );

        // 1-byte ASCII cache hit
        let a1 = heap.alloc_str("a");
        let a2 = heap.alloc_string("a".to_string());
        assert_eq!(a1, a2);
        assert_eq!(heap.str_ref(a1), "a");

        // Long string (>32B) map_key_hash parity
        let long_a = heap.alloc_str("this_string_is_definitely_longer_than_32_bytes");
        let long_b = heap.alloc_string("this_string_is_definitely_longer_than_32_bytes".to_string());
        assert_ne!(long_a, long_b);
        assert_eq!(
            map_key_hash(&heap, Value::from_str_id(long_a)),
            map_key_hash(&heap, Value::from_str_id(long_b))
        );
    }

    #[test]
    fn array_and_overflow_pool_reuse_preserves_capacity() {
        let mut heap = Heap::new();
        let oid = heap.alloc_array_from_slice(&[Value::from_int(1), Value::from_int(2), Value::from_int(3)]);
        let aid = heap.objects[oid as usize].extra;
        let orig_ptr = heap.arrays[aid as usize].as_ptr();
        // Simulate GC recycling slot with capacity preserved
        heap.arrays[aid as usize].clear();
        heap.free_arrays.push(aid);
        let oid2 = heap.alloc_array_from_slice(&[Value::from_int(10), Value::from_int(20)]);
        assert_eq!(heap.objects[oid2 as usize].extra, aid);
        assert_eq!(heap.arrays[aid as usize].as_ptr(), orig_ptr, "must reuse Vec buffer without malloc");
        assert_eq!(heap.array_headers[aid as usize].len, 2);

        // Empty `alloc_array(Vec::new())` must also preserve pooled capacity!
        heap.arrays[aid as usize].clear();
        heap.free_arrays.push(aid);
        let oid3 = heap.alloc_array(Vec::new());
        assert_eq!(heap.objects[oid3 as usize].extra, aid);
        assert_eq!(heap.arrays[aid as usize].as_ptr(), orig_ptr);
        assert!(heap.arrays[aid as usize].capacity() >= 3);
        assert_eq!(heap.array_headers[aid as usize].len, 0);
    }
}

//! Bounded per-VM UTF-16 index cache for non-ASCII `JsStr` values.
//!
//! Eliminates `O(N²)` UTF-8 → UTF-16 scans and full-string `String` clones on non-ASCII documents
//! (e.g. `L4_marked` HTML with em-dash `—` or emoji) while staying 100% surrogate-exact per
//! ECMA-262 §6.1.4.
//!
//! Soundness invariant:
//! - `Heap::strings[sid]` is immutable for its entire lifetime (even when an `0xFF` root grows
//!   its prefix-sharing append buffer via `filled_len`, its own `len` and `as_bytes()` NEVER change).
//! - A `sid` is ONLY recycled during mark-sweep GC (which calls `Utf16StrCache::retain_marked` to
//!   prune strictly the freed `sid`s while preserving every surviving string's checkpoint table!)
//!   or `Vm::restore_request_checkpoint` (which prunes/clears post-watermark entries).
//! - Therefore live entries stay 100% sound and hot across Minor & Major GC cycles with zero
//!   GC root pinning overhead and zero stale-entry risk.

use crate::heap::Heap;
use rustc_hash::FxHashMap;
use std::cell::UnsafeCell;

/// Checkpoint every 64 UTF-16 code units (worst-case random seek <= 64 UTF-16 units).
const CHECKPOINT_SHIFT: u32 = 6;
const CHECKPOINT_STRIDE: usize = 1 << CHECKPOINT_SHIFT;

/// High bit in a checkpoint word indicates that UTF-16 index `k * 64` lands on the LOW surrogate
/// of a 4-byte UTF-8 supplementary character whose lead byte sits at `cp & BYTE_OFF_MASK`.
const LOW_SURROGATE_BIT: u32 = 0x8000_0000;
const BYTE_OFF_MASK: u32 = 0x7FFF_FFFF;

/// Hard cap on cached non-ASCII strings so memory remains strictly bounded (~few KiB typical).
const MAX_CACHED_STRINGS: usize = 256;

#[inline(always)]
fn decode_utf8_at(bytes: &[u8], b: usize) -> (u32, usize) {
    let b0 = unsafe { *bytes.get_unchecked(b) };
    if b0 < 0x80 {
        (b0 as u32, 1)
    } else if b0 < 0xE0 {
        let b1 = unsafe { *bytes.get_unchecked(b + 1) };
        ((((b0 & 0x1F) as u32) << 6) | ((b1 & 0x3F) as u32), 2)
    } else if b0 < 0xF0 {
        let b1 = unsafe { *bytes.get_unchecked(b + 1) };
        let b2 = unsafe { *bytes.get_unchecked(b + 2) };
        (
            (((b0 & 0x0F) as u32) << 12) | (((b1 & 0x3F) as u32) << 6) | ((b2 & 0x3F) as u32),
            3,
        )
    } else {
        let b1 = unsafe { *bytes.get_unchecked(b + 1) };
        let b2 = unsafe { *bytes.get_unchecked(b + 2) };
        let b3 = unsafe { *bytes.get_unchecked(b + 3) };
        (
            (((b0 & 0x07) as u32) << 18)
                | (((b1 & 0x3F) as u32) << 12)
                | (((b2 & 0x3F) as u32) << 6)
                | ((b3 & 0x3F) as u32),
            4,
        )
    }
}

/// Count UTF-16 code units in a valid UTF-8 byte subslice (fast SWAR ASCII run skip).
#[inline]
fn count_utf16_slice(bytes: &[u8]) -> usize {
    let n = bytes.len();
    let mut i = 0usize;
    let mut cont = 0usize;
    let mut extra_u16 = 0usize;
    while i + 8 <= n {
        let w = u64::from_ne_bytes(unsafe { *(bytes.as_ptr().add(i) as *const [u8; 8]) });
        if (w & 0x8080_8080_8080_8080) != 0 {
            for k in 0..8 {
                let b = unsafe { *bytes.get_unchecked(i + k) };
                if (b & 0xC0) == 0x80 {
                    cont += 1;
                } else if b >= 0xF0 {
                    extra_u16 += 1;
                }
            }
        }
        i += 8;
    }
    while i < n {
        let b = unsafe { *bytes.get_unchecked(i) };
        if (b & 0xC0) == 0x80 {
            cont += 1;
        } else if b >= 0xF0 {
            extra_u16 += 1;
        }
        i += 1;
    }
    n - cont + extra_u16
}

struct Utf16StrIndex {
    sid: u32,
    byte_len: u32,
    utf16_len: u32,
    has_sentinel: bool,
    checkpoints: Box<[u32]>,
    /// 1-entry sequential cursor (ALWAYS on a valid UTF-8 char boundary).
    cursor_u16: u32,
    cursor_byte: u32,
}

impl Utf16StrIndex {
    fn build(sid: u32, bytes: &[u8]) -> Self {
        let n = bytes.len();
        debug_assert!(n < (LOW_SURROGATE_BIT as usize));
        if kodra_ast::wtf16::has_sentinel(bytes) {
            let s = unsafe { std::str::from_utf8_unchecked(bytes) };
            return Self {
                sid,
                byte_len: n as u32,
                utf16_len: kodra_ast::wtf16::utf16_len(s) as u32,
                has_sentinel: true,
                checkpoints: Box::new([]),
                cursor_u16: 0,
                cursor_byte: 0,
            };
        }
        let want_cps = n >= CHECKPOINT_STRIDE;
        let mut cps: Vec<u32> = if want_cps {
            Vec::with_capacity((n >> CHECKPOINT_SHIFT) + 1)
        } else {
            Vec::new()
        };
        let mut b = 0usize;
        let mut u16_pos = 0usize;
        let mut next_cp = 0usize;
        while b < n {
            let lead = unsafe { *bytes.get_unchecked(b) };
            if lead < 0x80 {
                if u16_pos == next_cp {
                    if want_cps {
                        cps.push(b as u32);
                    }
                    next_cp += CHECKPOINT_STRIDE;
                }
                let max_ascii = (next_cp - u16_pos).min(n - b);
                let mut adv = 1usize;
                while adv + 8 <= max_ascii {
                    let w = u64::from_ne_bytes(unsafe {
                        *(bytes.as_ptr().add(b + adv) as *const [u8; 8])
                    });
                    if (w & 0x8080_8080_8080_8080) != 0 {
                        break;
                    }
                    adv += 8;
                }
                while adv < max_ascii && unsafe { *bytes.get_unchecked(b + adv) } < 0x80 {
                    adv += 1;
                }
                b += adv;
                u16_pos += adv;
            } else {
                let (char_bytes, char_u16) = if lead < 0xE0 {
                    (2usize, 1usize)
                } else if lead < 0xF0 {
                    (3usize, 1usize)
                } else {
                    (4usize, 2usize)
                };
                if u16_pos == next_cp {
                    if want_cps {
                        cps.push(b as u32);
                    }
                    next_cp += CHECKPOINT_STRIDE;
                } else if char_u16 == 2 && u16_pos + 1 == next_cp {
                    if want_cps {
                        cps.push((b as u32) | LOW_SURROGATE_BIT);
                    }
                    next_cp += CHECKPOINT_STRIDE;
                }
                b += char_bytes;
                u16_pos += char_u16;
            }
        }
        Self {
            sid,
            byte_len: n as u32,
            utf16_len: u16_pos as u32,
            has_sentinel: false,
            checkpoints: cps.into_boxed_slice(),
            cursor_u16: 0,
            cursor_byte: 0,
        }
    }

    /// Locate the UTF-8 character covering `target_u16` (`< self.utf16_len`).
    /// Returns `(char_byte_offset, is_low_surrogate)`.
    #[inline]
    fn locate_u16(&mut self, bytes: &[u8], target_u16: usize) -> (usize, bool) {
        let c_u16 = self.cursor_u16 as usize;
        let (mut cur_u16, mut byte_pos) =
            if c_u16 <= target_u16 && target_u16 - c_u16 < CHECKPOINT_STRIDE {
                (c_u16, self.cursor_byte as usize)
            } else if !self.checkpoints.is_empty() {
                let cp_idx = (target_u16 >> CHECKPOINT_SHIFT).min(self.checkpoints.len() - 1);
                let raw = unsafe { *self.checkpoints.get_unchecked(cp_idx) };
                if (raw & LOW_SURROGATE_BIT) != 0 {
                    ((cp_idx << CHECKPOINT_SHIFT) - 1, (raw & BYTE_OFF_MASK) as usize)
                } else {
                    (cp_idx << CHECKPOINT_SHIFT, raw as usize)
                }
            } else {
                (0usize, 0usize)
            };

        let n = bytes.len();
        while cur_u16 < target_u16 {
            let b0 = unsafe { *bytes.get_unchecked(byte_pos) };
            if b0 < 0x80 {
                let remain = target_u16 - cur_u16;
                let max_adv = remain.min(n - byte_pos);
                let mut adv = 1usize;
                while adv + 8 <= max_adv {
                    let w = u64::from_ne_bytes(unsafe {
                        *(bytes.as_ptr().add(byte_pos + adv) as *const [u8; 8])
                    });
                    if (w & 0x8080_8080_8080_8080) != 0 {
                        break;
                    }
                    adv += 8;
                }
                while adv < max_adv && unsafe { *bytes.get_unchecked(byte_pos + adv) } < 0x80 {
                    adv += 1;
                }
                byte_pos += adv;
                cur_u16 += adv;
            } else if b0 < 0xE0 {
                byte_pos += 2;
                cur_u16 += 1;
            } else if b0 < 0xF0 {
                byte_pos += 3;
                cur_u16 += 1;
            } else {
                if cur_u16 + 1 == target_u16 {
                    self.cursor_u16 = cur_u16 as u32;
                    self.cursor_byte = byte_pos as u32;
                    return (byte_pos, true);
                }
                byte_pos += 4;
                cur_u16 += 2;
            }
        }
        self.cursor_u16 = cur_u16 as u32;
        self.cursor_byte = byte_pos as u32;
        (byte_pos, false)
    }

    #[inline(always)]
    fn char_code_at(&mut self, bytes: &[u8], u16_idx: usize) -> Option<u16> {
        if u16_idx >= self.utf16_len as usize {
            return None;
        }
        let c_u16 = self.cursor_u16 as usize;
        let c_byte = self.cursor_byte as usize;
        // Super-hot sequential fast path (`for (let i = 0; i < s.length; i++) s.charCodeAt(i)`)
        if u16_idx == c_u16 && c_byte < bytes.len() {
            let b0 = unsafe { *bytes.get_unchecked(c_byte) };
            if b0 < 0x80 {
                self.cursor_u16 = (c_u16 + 1) as u32;
                self.cursor_byte = (c_byte + 1) as u32;
                return Some(b0 as u16);
            }
            let (cp, clen) = decode_utf8_at(bytes, c_byte);
            if clen < 4 {
                self.cursor_u16 = (c_u16 + 1) as u32;
                self.cursor_byte = (c_byte + clen) as u32;
                return Some(cp as u16);
            }
            // High surrogate: leave cursor at this 4-byte char so `u16_idx + 1` hits directly!
            let hi = 0xD800 + ((cp - 0x10000) >> 10);
            return Some(hi as u16);
        }
        if u16_idx == c_u16 + 1
            && c_byte < bytes.len()
            && unsafe { *bytes.get_unchecked(c_byte) } >= 0xF0
        {
            let (cp, _) = decode_utf8_at(bytes, c_byte);
            self.cursor_u16 = (c_u16 + 2) as u32;
            self.cursor_byte = (c_byte + 4) as u32;
            let lo = 0xDC00 + ((cp - 0x10000) & 0x3FF);
            return Some(lo as u16);
        }

        let (byte_pos, is_low) = self.locate_u16(bytes, u16_idx);
        let (cp, clen) = decode_utf8_at(bytes, byte_pos);
        if is_low {
            self.cursor_u16 = (u16_idx + 1) as u32;
            self.cursor_byte = (byte_pos + 4) as u32;
            let lo = 0xDC00 + ((cp - 0x10000) & 0x3FF);
            Some(lo as u16)
        } else if clen < 4 {
            self.cursor_u16 = (u16_idx + 1) as u32;
            self.cursor_byte = (byte_pos + clen) as u32;
            Some(cp as u16)
        } else {
            let hi = 0xD800 + ((cp - 0x10000) >> 10);
            Some(hi as u16)
        }
    }

    #[inline]
    fn code_point_at(&mut self, bytes: &[u8], u16_idx: usize) -> Option<u32> {
        if u16_idx >= self.utf16_len as usize {
            return None;
        }
        let (byte_pos, is_low) = self.locate_u16(bytes, u16_idx);
        let (cp, clen) = decode_utf8_at(bytes, byte_pos);
        if is_low {
            self.cursor_u16 = (u16_idx + 1) as u32;
            self.cursor_byte = (byte_pos + 4) as u32;
            Some(0xDC00 + ((cp - 0x10000) & 0x3FF))
        } else {
            let u16_step = if clen == 4 { 2 } else { 1 };
            self.cursor_u16 = (u16_idx + u16_step) as u32;
            self.cursor_byte = (byte_pos + clen) as u32;
            Some(cp)
        }
    }

    #[inline]
    fn byte_to_utf16(&mut self, bytes: &[u8], byte_off: usize) -> usize {
        if byte_off == 0 {
            return 0;
        }
        if byte_off >= bytes.len() {
            return self.utf16_len as usize;
        }
        if self.cursor_byte as usize == byte_off {
            return self.cursor_u16 as usize;
        }
        let (base_u16, base_byte) = if !self.checkpoints.is_empty() {
            let pos = self
                .checkpoints
                .partition_point(|&cp| (cp & BYTE_OFF_MASK) as usize <= byte_off);
            let cp_idx = pos.saturating_sub(1);
            let raw = unsafe { *self.checkpoints.get_unchecked(cp_idx) };
            if (raw & LOW_SURROGATE_BIT) != 0 {
                ((cp_idx << CHECKPOINT_SHIFT) - 1, (raw & BYTE_OFF_MASK) as usize)
            } else {
                (cp_idx << CHECKPOINT_SHIFT, raw as usize)
            }
        } else {
            (0usize, 0usize)
        };
        let u16_off = base_u16 + count_utf16_slice(&bytes[base_byte..byte_off]);
        self.cursor_u16 = u16_off as u32;
        self.cursor_byte = byte_off as u32;
        u16_off
    }
}

struct Utf16StrCacheInner {
    last_sid: u32,
    last_slot: usize,
    next_evict: usize,
    entries: Vec<Utf16StrIndex>,
    by_sid: FxHashMap<u32, u16>,
}

impl Utf16StrCacheInner {
    fn new() -> Self {
        Self {
            last_sid: u32::MAX,
            last_slot: 0,
            next_evict: 0,
            entries: Vec::new(),
            by_sid: FxHashMap::default(),
        }
    }

    #[inline(always)]
    fn clear(&mut self) {
        self.last_sid = u32::MAX;
        self.last_slot = 0;
        self.next_evict = 0;
        self.entries.clear();
        self.by_sid.clear();
    }

    #[inline(always)]
    fn get_or_build<'a>(&'a mut self, sid: u32, bytes: &[u8]) -> &'a mut Utf16StrIndex {
        if self.last_sid == sid
            && unsafe { self.entries.get_unchecked(self.last_slot).byte_len as usize } == bytes.len()
        {
            return unsafe { self.entries.get_unchecked_mut(self.last_slot) };
        }
        self.get_or_build_cold(sid, bytes)
    }

    #[cold]
    #[inline(never)]
    fn get_or_build_cold<'a>(
        &'a mut self,
        sid: u32,
        bytes: &[u8],
    ) -> &'a mut Utf16StrIndex {
        if let Some(&slot_u16) = self.by_sid.get(&sid) {
            let slot = slot_u16 as usize;
            if self.entries[slot].byte_len as usize == bytes.len() {
                self.last_sid = sid;
                self.last_slot = slot;
                return &mut self.entries[slot];
            }
            // Defensive rebuild if length ever mismatched
            self.entries[slot] = Utf16StrIndex::build(sid, bytes);
            self.last_sid = sid;
            self.last_slot = slot;
            return &mut self.entries[slot];
        }

        let built = Utf16StrIndex::build(sid, bytes);
        let slot = if self.entries.len() < MAX_CACHED_STRINGS {
            let s = self.entries.len();
            self.entries.push(built);
            s
        } else {
            let s = self.next_evict;
            self.next_evict = (s + 1) % MAX_CACHED_STRINGS;
            let old_sid = self.entries[s].sid;
            self.by_sid.remove(&old_sid);
            self.entries[s] = built;
            s
        };
        self.by_sid.insert(sid, slot as u16);
        self.last_sid = sid;
        self.last_slot = slot;
        &mut self.entries[slot]
    }
}

/// Single-threaded per-VM non-ASCII UTF-16 index cache (uses `UnsafeCell` so `*const Vm` C-ABI
/// JIT helpers can probe/populate without altering `kodra-jit`/`kodra-baseline` signatures).
pub(crate) struct Utf16StrCache(UnsafeCell<Utf16StrCacheInner>);

impl Default for Utf16StrCache {
    fn default() -> Self {
        Self::new()
    }
}

impl Utf16StrCache {
    pub(crate) fn new() -> Self {
        Self(UnsafeCell::new(Utf16StrCacheInner::new()))
    }

    #[inline]
    pub(crate) fn clear(&self) {
        // SAFETY: `Vm` is single-threaded (`!Sync`) and `Utf16StrCache` methods never re-enter.
        unsafe { (*self.0.get()).clear() };
    }

    /// Selectively prune ONLY dead `sid`s (`!is_live(sid)`), keeping every surviving non-ASCII
    /// string's checkpoint table & sequential cursor 100% hot across Minor & Major GC cycles.
    #[inline]
    pub(crate) fn retain_marked(&self, mut is_live: impl FnMut(u32) -> bool) {
        // SAFETY: `Vm` is single-threaded (`!Sync`) and `retain_marked` is invoked exclusively
        // from GC / checkpoint restore with no concurrent cache access.
        let inner = unsafe { &mut *self.0.get() };
        if inner.entries.is_empty() {
            return;
        }
        let mut i = 0usize;
        let mut removed_any = false;
        while i < inner.entries.len() {
            let sid = inner.entries[i].sid;
            if is_live(sid) {
                i += 1;
            } else {
                inner.by_sid.remove(&sid);
                inner.entries.swap_remove(i);
                if i < inner.entries.len() {
                    let moved_sid = inner.entries[i].sid;
                    inner.by_sid.insert(moved_sid, i as u16);
                }
                removed_any = true;
            }
        }
        if removed_any {
            inner.last_sid = u32::MAX;
            inner.last_slot = 0;
            if inner.next_evict >= inner.entries.len() {
                inner.next_evict = 0;
            }
        }
    }

    /// O(1) cached check whether `heap.strings[sid]` contains any WTF-16 sentinel.
    #[inline(always)]
    pub(crate) fn has_sentinel(&self, heap: &Heap, sid: u32) -> bool {
        if sid == 0 {
            return false;
        }
        let js = unsafe { heap.strings.get_unchecked(sid as usize) };
        if js.is_ascii_fast() {
            return false;
        }
        let bytes = js.as_bytes();
        // SAFETY: single-threaded VM, leaf helper never calls back into VM or cache.
        let inner = unsafe { &mut *self.0.get() };
        inner.get_or_build(sid, bytes).has_sentinel
    }

    /// Exact ECMA-262 UTF-16 code unit length of `heap.strings[sid]`.
    #[inline(always)]
    pub(crate) fn utf16_len(&self, heap: &Heap, sid: u32) -> usize {
        if sid == 0 {
            return 0;
        }
        let js = unsafe { heap.strings.get_unchecked(sid as usize) };
        if js.is_ascii_fast() {
            return js.len();
        }
        let bytes = js.as_bytes();
        // SAFETY: single-threaded VM, leaf helper never calls back into VM or cache.
        let inner = unsafe { &mut *self.0.get() };
        inner.get_or_build(sid, bytes).utf16_len as usize
    }

    /// Exact ECMA-262 `String.prototype.charCodeAt(u16_idx)` code unit (`None` iff out of bounds).
    #[inline(always)]
    pub(crate) fn char_code_at(&self, heap: &Heap, sid: u32, u16_idx: usize) -> Option<u16> {
        if sid == 0 {
            return None;
        }
        let js = unsafe { heap.strings.get_unchecked(sid as usize) };
        let bytes = js.as_bytes();
        if js.is_ascii_fast() {
            return bytes.get(u16_idx).map(|&b| b as u16);
        }
        // SAFETY: single-threaded VM, leaf helper never calls back into VM or cache.
        let inner = unsafe { &mut *self.0.get() };
        let entry = inner.get_or_build(sid, bytes);
        if entry.has_sentinel {
            return kodra_ast::wtf16::char_code_at(js.as_str(), u16_idx);
        }
        entry.char_code_at(bytes, u16_idx)
    }

    /// Exact ECMA-262 `String.prototype.codePointAt(u16_idx)` (`None` iff out of bounds).
    #[inline]
    pub(crate) fn code_point_at(&self, heap: &Heap, sid: u32, u16_idx: usize) -> Option<u32> {
        if sid == 0 {
            return None;
        }
        let js = unsafe { heap.strings.get_unchecked(sid as usize) };
        let bytes = js.as_bytes();
        if js.is_ascii_fast() {
            return bytes.get(u16_idx).map(|&b| b as u32);
        }
        // SAFETY: single-threaded VM, leaf helper never calls back into VM or cache.
        let inner = unsafe { &mut *self.0.get() };
        let entry = inner.get_or_build(sid, bytes);
        if entry.has_sentinel {
            return kodra_ast::wtf16::code_point_at(js.as_str(), u16_idx);
        }
        entry.code_point_at(bytes, u16_idx)
    }

    /// Convert UTF-16 code unit offset `u16_idx` into `(utf8_byte_offset, is_low_surrogate)`.
    ///
    /// - If `u16_idx >= utf16_len`, returns `(bytes.len(), false)`.
    /// - If `is_low_surrogate == false`, `utf8_byte_offset` is a valid UTF-8 character boundary.
    /// - If `is_low_surrogate == true`, `utf8_byte_offset` is the lead byte of the 4-byte UTF-8
    ///   character whose LOW surrogate occupies `u16_idx` (so `utf8_byte_offset + 4` starts `u16_idx + 1`).
    #[inline]
    pub(crate) fn utf16_to_byte_offset(
        &self,
        heap: &Heap,
        sid: u32,
        u16_idx: usize,
    ) -> (usize, bool) {
        if sid == 0 || u16_idx == 0 {
            return (0, false);
        }
        let js = unsafe { heap.strings.get_unchecked(sid as usize) };
        let bytes = js.as_bytes();
        if js.is_ascii_fast() {
            return (u16_idx.min(bytes.len()), false);
        }
        // SAFETY: single-threaded VM, leaf helper never calls back into VM or cache.
        let inner = unsafe { &mut *self.0.get() };
        let entry = inner.get_or_build(sid, bytes);
        if entry.has_sentinel {
            return kodra_ast::wtf16::utf16_to_byte_offset(js.as_str(), u16_idx);
        }
        if u16_idx >= entry.utf16_len as usize {
            return (bytes.len(), false);
        }
        entry.locate_u16(bytes, u16_idx)
    }

    /// Convert a valid UTF-8 character-boundary byte offset into its exact UTF-16 code unit index.
    #[inline]
    pub(crate) fn byte_to_utf16_offset(&self, heap: &Heap, sid: u32, byte_off: usize) -> usize {
        if sid == 0 || byte_off == 0 {
            return 0;
        }
        let js = unsafe { heap.strings.get_unchecked(sid as usize) };
        let bytes = js.as_bytes();
        if js.is_ascii_fast() {
            return byte_off.min(bytes.len());
        }
        // SAFETY: single-threaded VM, leaf helper never calls back into VM or cache.
        let inner = unsafe { &mut *self.0.get() };
        let entry = inner.get_or_build(sid, bytes);
        if entry.has_sentinel {
            return kodra_ast::wtf16::byte_to_utf16_offset(js.as_str(), byte_off);
        }
        entry.byte_to_utf16(bytes, byte_off)
    }

    /// Current number of cached entries (for unit tests verifying bounded eviction & GC clearing).
    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn len(&self) -> usize {
        unsafe { (*self.0.get()).entries.len() }
    }
}

//! Native x86-64 RegExp JIT (`kodra-x64` + SSE2/SSSE3 SIMD) for `amage-kodra` v1.0.
//!
//! Compiles `CompiledRegexInner`'s `AsciiInst` bytecode directly into native x86-64 machine code
//! using `kodra-x64` (`Assembler` + shared global `ExecMem`).
//!
//! Key architectural properties:
//! - **Zero-allocation C ABI (`JitRegexFn`)**: takes `(hay, len, start, caps_out, bt_buf, step_budget)`
//!   in the 6 System V AMD64 GPRs and writes `[start0, end0, start1, end1, ...]` directly into
//!   caller-owned `caps_out` (`-1` = unmatched).
//! - **Dual Compilation Modes**:
//!   - **Leaf Mode** (pure deterministic patterns without helper calls — e.g. `LINE_RE`, `zod`,
//!     `marked` headings): 0 callee-saved pushes, 0 stack frame, 1-instruction prologue, 4-instruction
//!     match epilogue.
//!   - **Full NFA Mode** (backtracking patterns — e.g. `marked` `inline.text`, `emStrong`, `codespan`,
//!     `fences`, `lheading`): callee-saved VM state (`R12..R15, RBX, RBP`), double-ended fixed
//!     64 KiB thread-local `bt_buf` (`bt_ptr` grows up, `undo_ptr` grows down -> 1-cmp overflow check),
//!     direct-threaded `fail_lbl`, 8-byte capture undo records, 24-byte loop undo records, inline
//!     deterministic & backtracking lookaheads, backrefs, and anti-ReDoS `step_budget` returning `-1`
//!     to fall back seamlessly to `run_ascii_nfa` with failed-state memoization.
//! - **Native x86-64 SIMD (SSE2 / SSSE3)**: emits 16-byte `movdqu` + `pcmpeqb` / `pshufb` nibble-LUT
//!   + `pmovmskb` + `tzcnt` scan loops inline for class repetitions and lazy stop-guard skips, plus
//!   8-byte `u64` / 4-byte `u32` / 2-byte `u16` unrolled literal & SWAR template matching.

use std::cell::{Cell, UnsafeCell};
use std::sync::Arc;

use crate::regexp::{
    AsciiInst, AsciiSet, CompiledRegexInner, LazyStopGuard, LiteralAltData,
    TPL_ANY, TPL_CLASS_BASE, TPL_DIGIT, TPL_DOT_NO_NL, TPL_ICASE_BASE, TPL_SPACE, TPL_WORD,
};

/// Fixed thread-local backtracking + undo scratch buffer size (`8192 * 8 = 64 KiB`).
pub const JIT_BT_BUF_WORDS: usize = 8192;

/// Default step budget passed to `JitRegexFn` when no sandbox step limit is active.
/// If a pathological input exhausts this budget, `JitRegexFn` returns `-1` and `regexp.rs`
/// falls back seamlessly to `run_ascii_nfa` with full `failed_memo` anti-ReDoS protection.
pub const DEFAULT_JIT_STEP_BUDGET: usize = 65_536;

/// Native x86-64 compiled ASCII RegExp function (System V AMD64 C ABI).
///
/// Arguments:
/// - `hay` (`rdi`): pointer to ASCII haystack bytes
/// - `len` (`rsi`): byte length of haystack
/// - `start` (`rdx`): starting byte offset (`0 <= start <= len`)
/// - `caps_out` (`rcx`): pointer to `[start0, end0, start1, end1, ...]` (`i32`, pre-filled with `-1`)
/// - `bt_buf` (`r8`): pointer to scratch `[u64; JIT_BT_BUF_WORDS]` (may be null in leaf mode)
/// - `step_budget` (`r9`): maximum backtracking / loop steps before returning `-1`
///
/// Returns (`eax`):
/// - `1`  => match found (`caps_out` populated)
/// - `0`  => proven no match starting at `start`
/// - `-1` => step budget or `bt_buf` exceeded -> caller MUST fall back to `run_ascii_nfa`
pub type JitRegexFn = unsafe extern "C" fn(
    hay: *const u8,
    len: usize,
    start: usize,
    caps_out: *mut i32,
    bt_buf: *mut u64,
    step_budget: usize,
) -> i32;

/// Default per-VM RegExp JIT code budget for sandboxed isolates (`256 KiB`), preventing any
/// single tenant from exhausting the 32 MiB process-global `REGEXP_JIT_MEM` pool.
pub const DEFAULT_SANDBOX_REGEXP_JIT_BUDGET: usize = 256 * 1024;
/// Default per-VM RegExp JIT code budget for unrestricted VMs (`4 MiB`).
pub const DEFAULT_UNRESTRICTED_REGEXP_JIT_BUDGET: usize = 4 * 1024 * 1024;

thread_local! {
    /// Const-initialized raw pointer to the thread-local backtracking buffer (`%fs:` single load,
    /// zero `LocalKey::with` lazy-init wrapper on hot path!).
    static JIT_BT_PTR: Cell<*mut u64> = const { Cell::new(std::ptr::null_mut()) };
    static JIT_BT_IN_USE: Cell<bool> = const { Cell::new(false) };
    static JIT_BT_OWNER: UnsafeCell<Option<Box<[u64; JIT_BT_BUF_WORDS]>>> =
        const { UnsafeCell::new(None) };
    /// Remaining RegExp JIT machine-code byte budget for the active VM on this thread
    /// (`usize::MAX` when called directly outside a `Vm` guard).
    static ACTIVE_REGEXP_JIT_BUDGET: Cell<usize> = const { Cell::new(usize::MAX) };
}

#[cold]
#[inline(never)]
fn init_jit_bt_ptr() -> *mut u64 {
    JIT_BT_OWNER.with(|owner| {
        let ptr = unsafe {
            (*owner.get())
                .get_or_insert_with(|| Box::new([0u64; JIT_BT_BUF_WORDS]))
                .as_mut_ptr()
        };
        JIT_BT_PTR.set(ptr);
        ptr
    })
}

#[inline(always)]
fn get_jit_bt_ptr() -> *mut u64 {
    let p = JIT_BT_PTR.get();
    if !p.is_null() {
        p
    } else {
        init_jit_bt_ptr()
    }
}

/// Swap the active thread-local RegExp JIT compilation byte budget, returning the previous value.
#[inline]
pub fn set_active_regexp_jit_budget(budget_bytes: usize) -> usize {
    ACTIVE_REGEXP_JIT_BUDGET.with(|c| {
        let prev = c.get();
        c.set(budget_bytes);
        prev
    })
}

/// Read the active thread-local remaining RegExp JIT compilation byte budget.
#[inline]
pub fn active_regexp_jit_budget() -> usize {
    ACTIVE_REGEXP_JIT_BUDGET.with(|c| c.get())
}

#[inline]
fn try_consume_regexp_jit_budget(bytes: usize) -> bool {
    ACTIVE_REGEXP_JIT_BUDGET.with(|c| {
        let rem = c.get();
        if rem == usize::MAX {
            return true;
        }
        if bytes > rem {
            return false;
        }
        c.set(rem - bytes);
        true
    })
}

/// Pinned argument block for `RepeatClassLazyExt` helper callbacks.
#[repr(C)]
struct JitLazyExtArg {
    guard: LazyStopGuard,
    set: AsciiSet,
}

/// Pinned argument block for general `LiteralAlt` helper callbacks.
struct JitLitAltArg {
    alt: LiteralAltData,
    literals: Box<[u8]>,
}

/// Compiled native x86-64 ASCII RegExp artifact (`Send + Sync`, O(1) `Arc::clone`).
pub struct CompiledJitRegex {
    entry: JitRegexFn,
    /// True iff deterministic and every capture slot `0..num_captures` is guaranteed overwritten
    /// on match (so callers can skip pre-filling `caps_out[2..]` with `-1`).
    pub all_caps_written: bool,
    /// True iff leaf mode (zero backtracking / zero `bt_buf` usage).
    pub is_leaf: bool,
    /// True iff bytecode contains any `AsciiInst::Backref` instruction reading `caps_out[2..]`.
    pub has_backrefs: bool,
    pub num_captures: usize,
    pub code_bytes: usize,
    _const_pool: Box<[u8]>,
    _lazy_ext_args: Vec<Box<JitLazyExtArg>>,
    _lit_alt_args: Vec<Box<JitLitAltArg>>,
}

// SAFETY: `entry` points into the permanent process-lifetime global `ExecMem` slab, and
// `_const_pool` / `_lazy_ext_args` / `_lit_alt_args` are immutable owned heap allocations
// kept alive for the entire lifetime of `CompiledJitRegex`.
unsafe impl Send for CompiledJitRegex {}
unsafe impl Sync for CompiledJitRegex {}

impl CompiledJitRegex {
    /// Raw function pointer for direct testing & benchmarking.
    #[inline(always)]
    pub fn entry_fn(&self) -> JitRegexFn {
        self.entry
    }

    /// Fast unrolled `u64` `-1` fill for capture slots `2..slots` (`slots = (1 + num_captures) * 2`).
    /// Straight-line stores for `1..=4` captures prevent LLVM from emitting PLT `libc::memset` calls!
    #[inline(always)]
    unsafe fn fill_unmatched_caps_ptr(caps_ptr: *mut i32, num_captures: usize) {
        let p = unsafe { caps_ptr.add(2) as *mut u64 };
        unsafe {
            match num_captures {
                0 => {}
                1 => {
                    std::ptr::write_unaligned(p, u64::MAX);
                }
                2 => {
                    std::ptr::write_unaligned(p, u64::MAX);
                    std::ptr::write_unaligned(p.add(1), u64::MAX);
                }
                3 => {
                    std::ptr::write_unaligned(p, u64::MAX);
                    std::ptr::write_unaligned(p.add(1), u64::MAX);
                    std::ptr::write_unaligned(p.add(2), u64::MAX);
                }
                4 => {
                    std::ptr::write_unaligned(p, u64::MAX);
                    std::ptr::write_unaligned(p.add(1), u64::MAX);
                    std::ptr::write_unaligned(p.add(2), u64::MAX);
                    std::ptr::write_unaligned(p.add(3), u64::MAX);
                }
                n => {
                    for k in 0..n {
                        std::ptr::write_unaligned(p.add(k), u64::MAX);
                    }
                }
            }
        }
    }

    /// Execute `f` with the thread-local backtracking buffer acquired ONCE across an entire
    /// prefilter candidate search loop (or `null_mut()` directly with ZERO TLS access for leaf JITs).
    /// Returns `None` only on reentrancy (`in_use == true`), signaling caller to fall back cleanly.
    #[inline(always)]
    pub fn with_bt_slot<R>(&self, f: impl FnOnce(*mut u64) -> R) -> Option<R> {
        if self.is_leaf {
            return Some(f(std::ptr::null_mut()));
        }
        if JIT_BT_IN_USE.get() {
            return None;
        }
        JIT_BT_IN_USE.set(true);
        let bt_ptr = get_jit_bt_ptr();
        let res = f(bt_ptr);
        JIT_BT_IN_USE.set(false);
        Some(res)
    }

    /// Low-overhead anchored execution using a caller-held `bt_ptr` from [`Self::with_bt_slot`].
    ///
    /// # Safety
    /// `caps_ptr` must point to at least `(1 + self.num_captures) * 2` writable `i32` slots,
    /// `start <= hay.len()`, and `bt_ptr` must be valid when `!self.is_leaf`.
    #[inline(always)]
    pub unsafe fn exec_at_with_bt_ptr(
        &self,
        hay: &[u8],
        start: usize,
        caps_ptr: *mut i32,
        bt_ptr: *mut u64,
        step_budget: usize,
        pre_fill_caps: bool,
    ) -> i32 {
        debug_assert!(start <= hay.len());
        if pre_fill_caps && !self.all_caps_written && self.num_captures > 0 {
            unsafe {
                Self::fill_unmatched_caps_ptr(caps_ptr, self.num_captures);
            }
        }
        let budget = step_budget.min(i64::MAX as usize);
        unsafe { (self.entry)(hay.as_ptr(), hay.len(), start, caps_ptr, bt_ptr, budget) }
    }

    /// Execute the JIT regex anchored at `start` writing into `caps_out` (`[start0, end0, ...]`).
    ///
    /// Caller must ensure `caps_out.len() >= (1 + self.num_captures) * 2` and `start <= hay.len()`
    /// and `hay.len() <= i32::MAX as usize`.
    /// When `pre_fill_caps` is true and `!self.all_caps_written`, `caps_out[2..slots]` is filled
    /// with `-1` before invoking native code.
    #[inline(always)]
    pub fn exec_at(
        &self,
        hay: &[u8],
        start: usize,
        caps_out: &mut [i32],
        step_budget: usize,
        pre_fill_caps: bool,
    ) -> i32 {
        let slots = (1 + self.num_captures) * 2;
        debug_assert!(caps_out.len() >= slots);
        debug_assert!(start <= hay.len());
        let caps_ptr = caps_out.as_mut_ptr();
        if pre_fill_caps && !self.all_caps_written && self.num_captures > 0 {
            unsafe {
                Self::fill_unmatched_caps_ptr(caps_ptr, self.num_captures);
            }
        }
        // Clamp `step_budget` to `i64::MAX` so signed `add_m64_i(-1); jle` never falsely triggers
        // if a caller passes `usize::MAX`.
        let budget = step_budget.min(i64::MAX as usize);
        if self.is_leaf {
            // SAFETY: leaf JIT never dereferences `bt_buf`; `caps_out` has >= `slots` entries.
            return unsafe {
                (self.entry)(
                    hay.as_ptr(),
                    hay.len(),
                    start,
                    caps_ptr,
                    std::ptr::null_mut(),
                    budget,
                )
            };
        }
        if JIT_BT_IN_USE.get() {
            return -1;
        }
        JIT_BT_IN_USE.set(true);
        let bt_ptr = get_jit_bt_ptr();
        let rc = unsafe { (self.entry)(hay.as_ptr(), hay.len(), start, caps_ptr, bt_ptr, budget) };
        JIT_BT_IN_USE.set(false);
        rc
    }

    /// Zero-init variant of [`Self::exec_at`] operating directly on `MaybeUninit<[i32; 64]>`.
    ///
    /// When `self.num_captures == 0` or `self.all_caps_written`, ZERO `-1` pre-fill writes occur
    /// (not even on matches!). Otherwise writes `-1` to `caps_buf[2..slots]` once when
    /// `pre_fill_caps` is true. On return `rc > 0`, `caps_buf[0..slots]` is fully initialized.
    #[inline(always)]
    pub fn exec_at_uninit(
        &self,
        hay: &[u8],
        start: usize,
        caps_buf: &mut std::mem::MaybeUninit<[i32; 64]>,
        step_budget: usize,
        pre_fill_caps: bool,
    ) -> i32 {
        let slots = (1 + self.num_captures) * 2;
        debug_assert!(slots <= 64);
        debug_assert!(start <= hay.len());
        let caps_ptr = caps_buf.as_mut_ptr() as *mut i32;
        if pre_fill_caps && !self.all_caps_written && self.num_captures > 0 {
            // SAFETY: `slots <= 64`, writing `-1` initializes slots `2..slots`.
            unsafe {
                Self::fill_unmatched_caps_ptr(caps_ptr, self.num_captures);
            }
        }
        let budget = step_budget.min(i64::MAX as usize);
        if self.is_leaf {
            // SAFETY: leaf JIT never dereferences `bt_buf`; `caps_ptr` has 64 `i32` slots.
            return unsafe {
                (self.entry)(
                    hay.as_ptr(),
                    hay.len(),
                    start,
                    caps_ptr,
                    std::ptr::null_mut(),
                    budget,
                )
            };
        }
        if JIT_BT_IN_USE.get() {
            return -1;
        }
        JIT_BT_IN_USE.set(true);
        let bt_ptr = get_jit_bt_ptr();
        let rc = unsafe { (self.entry)(hay.as_ptr(), hay.len(), start, caps_ptr, bt_ptr, budget) };
        JIT_BT_IN_USE.set(false);
        rc
    }

    /// Execute with caller-supplied explicit `bt_buf` and `step_budget` (for direct unit tests).
    #[inline]
    pub fn exec_raw(
        &self,
        hay: &[u8],
        start: usize,
        caps_out: &mut [i32],
        bt_buf: &mut [u64; JIT_BT_BUF_WORDS],
        step_budget: usize,
    ) -> i32 {
        let slots = (1 + self.num_captures) * 2;
        assert!(caps_out.len() >= slots);
        assert!(start <= hay.len());
        if !self.all_caps_written && slots > 2 {
            caps_out[2..slots].fill(-1);
        }
        let budget = step_budget.min(i64::MAX as usize);
        // SAFETY: `caps_out` has >= `slots` entries and `bt_buf` has `JIT_BT_BUF_WORDS` words.
        unsafe {
            (self.entry)(
                hay.as_ptr(),
                hay.len(),
                start,
                caps_out.as_mut_ptr(),
                bt_buf.as_mut_ptr(),
                budget,
            )
        }
    }
}

/// Compile `CompiledRegexInner`'s ASCII bytecode into an `Arc<CompiledJitRegex>` (or `None` if
/// unsupported, per-VM/global RegExp JIT budget is exhausted, or on non-x86_64/non-Unix targets).
pub fn compile_ascii_jit(re: &CompiledRegexInner) -> Option<Arc<CompiledJitRegex>> {
    #[cfg(all(target_arch = "x86_64", unix))]
    {
        x64_backend::compile_ascii_jit_x64(re)
    }
    #[cfg(not(all(target_arch = "x86_64", unix)))]
    {
        let _ = re;
        None
    }
}

/// Current total bytes allocated in the process-global RegExp JIT executable pool (for telemetry/tests).
pub fn global_regexp_jit_exec_bytes() -> usize {
    #[cfg(all(target_arch = "x86_64", unix))]
    {
        x64_backend::global_exec_bytes()
    }
    #[cfg(not(all(target_arch = "x86_64", unix)))]
    {
        0
    }
}

// ============================================================================
// x86-64 Native RegExp JIT Compiler (`kodra-x64`)
// ============================================================================

#[cfg(all(target_arch = "x86_64", unix))]
mod x64_backend {
    use std::sync::{Mutex, OnceLock};

    use kodra_x64::exec_mem::ExecMem;
    use kodra_x64::x64::{Assembler, Cc, Label, Reg, Xmm};

    use crate::regexp::SwarBlock;

    use super::*;

    const MAX_JIT_INSTS: usize = 2048;
    const MAX_JIT_LOOPS: usize = 16;
    const MAX_LA_DEPTH: usize = 4;
    const MAX_CAP_LA_CAPTURES: usize = 16;
    const MAX_GLOBAL_EXEC_BYTES: usize = 32 * 1024 * 1024;
    const MAX_GLOBAL_JIT_CACHE_ENTRIES: usize = 4096;

    // NFA stack frame fixed header offsets (relative to `RSP`):
    const OFF_BT_BASE: i32 = 0;
    const OFF_BUDGET: i32 = 8;
    const OFF_START: i32 = 16;
    const OFF_MISS_RIP: i32 = 24;
    const OFF_LOOPS: i32 = 32;

    // Lookahead frame layout:
    // Without cap lookaheads: [saved_pos, saved_bt_base, saved_miss_rip, saved_undo_ptr] = 32 B
    // With cap lookaheads:    + [saved_caps_ptr] (8 B) + [sub_caps: 34 * 4 = 136 B]     = 176 B
    const LA_FRAME_NO_CAPS: i32 = 32;
    const LA_FRAME_WITH_CAPS: i32 = 176;
    const LA_OFF_POS: i32 = 0;
    const LA_OFF_BT_BASE: i32 = 8;
    const LA_OFF_MISS_RIP: i32 = 16;
    const LA_OFF_UNDO_PTR: i32 = 24;
    const LA_OFF_CAPS_PTR: i32 = 32;
    const LA_OFF_SUB_CAPS: i32 = 40;

    struct GlobalExecMem {
        mem: ExecMem,
        cache: rustc_hash::FxHashMap<(Box<str>, u8), Arc<CompiledJitRegex>>,
    }
    // SAFETY: Protected by `Mutex`; slabs are only bump-allocated and live for `'static`,
    // and `CompiledJitRegex` is `Send + Sync`.
    unsafe impl Send for GlobalExecMem {}

    static REGEXP_JIT_MEM: OnceLock<Mutex<GlobalExecMem>> = OnceLock::new();

    fn global_state() -> &'static Mutex<GlobalExecMem> {
        REGEXP_JIT_MEM.get_or_init(|| {
            Mutex::new(GlobalExecMem {
                mem: ExecMem::new(),
                cache: rustc_hash::FxHashMap::default(),
            })
        })
    }

    pub(super) fn global_exec_bytes() -> usize {
        REGEXP_JIT_MEM
            .get()
            .and_then(|m| m.lock().ok())
            .map_or(0, |g| g.mem.total_bytes())
    }

    fn lookup_cached_jit(key: &(Box<str>, u8)) -> Option<Arc<CompiledJitRegex>> {
        let guard = REGEXP_JIT_MEM.get()?.lock().ok()?;
        guard.cache.get(key).map(Arc::clone)
    }

    fn emit_and_cache_global_jit(
        code: &[u8],
        cache_key: Option<&(Box<str>, u8)>,
        build: impl FnOnce(*const u8) -> CompiledJitRegex,
    ) -> Option<Arc<CompiledJitRegex>> {
        let mut guard = global_state().lock().ok()?;
        if let Some(key) = cache_key {
            if let Some(existing) = guard.cache.get(key) {
                return Some(Arc::clone(existing));
            }
        }
        if !try_consume_regexp_jit_budget(code.len()) {
            return None;
        }
        if guard.mem.total_bytes().saturating_add(code.len()) > MAX_GLOBAL_EXEC_BYTES {
            return None;
        }
        let entry_ptr = guard.mem.emit_code(code).ok()?;
        let compiled = Arc::new(build(entry_ptr));
        if let Some(key) = cache_key {
            if guard.cache.len() < MAX_GLOBAL_JIT_CACHE_ENTRIES {
                guard.cache.insert(key.clone(), Arc::clone(&compiled));
            }
        }
        Some(compiled)
    }

    // ---- Helper callbacks invoked from native NFA code ----

    unsafe extern "C" fn jit_lazy_guard_skip(
        arg: *const JitLazyExtArg,
        hay: *const u8,
        len: usize,
        pos: usize,
        rem_limit: usize,
    ) -> usize {
        // SAFETY: `arg` is pinned inside `CompiledJitRegex`; `hay..hay+len` is valid ASCII slice.
        let arg = unsafe { &*arg };
        let bytes = unsafe { std::slice::from_raw_parts(hay, len) };
        // O(1) immediate hit check: avoids SSSE3 vector setup when caller's inline x86-64 scan
        // already stopped on a matching narrow multi-byte stop clause!
        if pos < len && arg.guard.matches_stop_at(bytes, pos) {
            return (pos << 1) | 1;
        }
        let cur = arg.guard.skip_to_stop(bytes, pos, rem_limit, arg.set);
        let can_match = if cur < len {
            arg.guard.matches_stop_at(bytes, cur)
        } else {
            arg.guard.allow_eof
        };
        (cur << 1) | (can_match as usize)
    }

    unsafe extern "C" fn jit_literal_alt_next(
        arg: *const JitLitAltArg,
        hay: *const u8,
        len: usize,
        pos: usize,
        start_branch: usize,
    ) -> u64 {
        // SAFETY: `arg` is pinned inside `CompiledJitRegex`; `hay..hay+len` is valid ASCII slice.
        let arg = unsafe { &*arg };
        if pos >= len {
            return 0;
        }
        let bytes = unsafe { std::slice::from_raw_parts(hay, len) };
        let alt = &arg.alt;
        let literals = &arg.literals;
        let fb = bytes[pos];
        if start_branch == 0 && !alt.first_bytes.contains(fb) {
            return 0;
        }
        let fb_l = if alt.ic { fb.to_ascii_lowercase() } else { fb };
        for bi in start_branch..alt.branches.len() {
            let (off, llen) = alt.branches[bi];
            let l = llen as usize;
            let o = off as usize;
            if literals[o] != fb_l || pos + l > len {
                continue;
            }
            let ok = if !alt.ic {
                &bytes[pos..pos + l] == &literals[o..o + l]
            } else {
                bytes[pos..pos + l]
                    .iter()
                    .zip(&literals[o..o + l])
                    .all(|(&a, &b)| a.to_ascii_lowercase() == b)
            };
            if ok {
                let next_br = if !alt.prefix_free && bi + 1 < alt.branches.len() {
                    (bi + 1) as u64
                } else {
                    0u64
                };
                return (next_br << 32) | (l as u64);
            }
        }
        0
    }

    // ---- Constant pool builder (allocated & pinned BEFORE x64 emission) ----

    struct ConstPoolBuilder {
        data: Vec<u8>,
        /// Offset of `[0x0F; 16]` mask in `data`, if needed.
        mask_0f_off: Option<usize>,
        /// Offset of 64-byte SIMD digit-check constants
        /// (`[0x30; 16] || [0xF0; 16] || [0x0F; 16] || [0; 10, 0xFF; 6]`).
        digit_simd_off: Option<usize>,
        /// Deduplicated 80-byte SIMD digit+delim constant blocks keyed by `delim`.
        digit_delim_blocks: Vec<(u8, usize)>,
        /// Deduplicated 16-byte SIMD `SwarTemplate` chunk tables keyed by `(blk_off, blk_len, byte_len)`.
        swar_simd_chunks: Vec<((u16, u16, u16), usize)>,
        /// Deduplicated 16-byte splat constants `(byte, offset)`.
        splats: Vec<(u8, usize)>,
        /// Deduplicated 32/48-byte SSE2 `NonSpace` / `NonSpaceExclude1` constant blocks
        /// (`[0xE0; 16] || [0x20; 16] (|| [ex_or_mask; 16])`).
        non_space_blocks: Vec<(Option<u8>, usize)>,
        /// Deduplicated 32-byte `(lo_lut, hi_lut)` pairs keyed by `AsciiSet`.
        nibble_luts: Vec<(AsciiSet, usize)>,
        /// Offsets of long literals (> 64 bytes) copied into the pool.
        long_lits: Vec<(u32, u16, usize)>,
    }

    impl ConstPoolBuilder {
        fn new() -> Self {
            Self {
                data: Vec::new(),
                mask_0f_off: None,
                digit_simd_off: None,
                digit_delim_blocks: Vec::new(),
                swar_simd_chunks: Vec::new(),
                splats: Vec::new(),
                non_space_blocks: Vec::new(),
                nibble_luts: Vec::new(),
                long_lits: Vec::new(),
            }
        }

        fn push_aligned16(&mut self, bytes: &[u8]) -> usize {
            while (self.data.len() & 15) != 0 {
                self.data.push(0);
            }
            let off = self.data.len();
            self.data.extend_from_slice(bytes);
            off
        }

        fn intern_mask_0f(&mut self) -> usize {
            if let Some(off) = self.mask_0f_off {
                return off;
            }
            let off = self.push_aligned16(&[0x0Fu8; 16]);
            self.mask_0f_off = Some(off);
            off
        }

        fn intern_digit_simd_consts(&mut self) -> usize {
            if let Some(off) = self.digit_simd_off {
                return off;
            }
            let mut buf = [0u8; 64];
            buf[0..16].fill(0x30);
            buf[16..32].fill(0xF0);
            buf[32..48].fill(0x0F);
            buf[58..64].fill(0xFF);
            let off = self.push_aligned16(&buf);
            self.digit_simd_off = Some(off);
            off
        }

        fn intern_digit_delim_consts(&mut self, delim: u8) -> usize {
            if let Some(&(_, off)) = self.digit_delim_blocks.iter().find(|&&(d, _)| d == delim) {
                return off;
            }
            let mut buf = [0u8; 80];
            buf[0..16].fill(0x30);
            buf[16..32].fill(0xF0);
            buf[32..48].fill(0x0F);
            // ok_lo_lut: 0x80 for nibbles 0..=9, 0x00 for nibbles 10..=15 (bit 7 = pmovmskb)
            buf[48..58].fill(0x80);
            buf[64..80].fill(delim);
            let off = self.push_aligned16(&buf);
            self.digit_delim_blocks.push((delim, off));
            off
        }

        fn intern_swar_simd_chunks(
            &mut self,
            blk_off: u16,
            blk_len: u16,
            byte_len: u16,
            blocks: &[SwarBlock],
        ) -> usize {
            let key = (blk_off, blk_len, byte_len);
            if let Some(&(_, off)) = self.swar_simd_chunks.iter().find(|&&(k, _)| k == key) {
                return off;
            }
            let bl = byte_len as usize;
            let mut exact_val = vec![0u8; bl];
            let mut exact_mask = vec![0u8; bl];
            let mut digit_mask = vec![0u8; bl];
            for blk in blocks {
                for k in 0..8 {
                    let idx = blk.offset as usize + k;
                    if idx < bl {
                        let em = ((blk.exact_mask >> (k * 8)) & 0xFF) as u8;
                        let ev = ((blk.exact_val >> (k * 8)) & 0xFF) as u8;
                        let dm = ((blk.digit_mask >> (k * 8)) & 0xFF) as u8;
                        if em != 0 {
                            exact_mask[idx] = em;
                            exact_val[idx] = ev;
                        }
                        if dm != 0 {
                            digit_mask[idx] = dm;
                        }
                    }
                }
            }
            let mut chunk_offs = Vec::new();
            let mut o = 0usize;
            while o + 16 <= bl {
                chunk_offs.push(o);
                o += 16;
            }
            if o < bl {
                chunk_offs.push(bl - 16);
            }
            let mut buf = Vec::with_capacity(chunk_offs.len() * 48);
            for co in chunk_offs {
                buf.extend_from_slice(&exact_val[co..co + 16]);
                buf.extend_from_slice(&exact_mask[co..co + 16]);
                buf.extend_from_slice(&digit_mask[co..co + 16]);
            }
            let off = self.push_aligned16(&buf);
            self.swar_simd_chunks.push((key, off));
            off
        }

        fn intern_splat(&mut self, b: u8) -> usize {
            if let Some(&(_, off)) = self.splats.iter().find(|&&(x, _)| x == b) {
                return off;
            }
            let off = self.push_aligned16(&[b; 16]);
            self.splats.push((b, off));
            off
        }

        fn intern_non_space(&mut self, excl: Option<u8>) -> usize {
            if let Some(&(_, off)) = self.non_space_blocks.iter().find(|&&(e, _)| e == excl) {
                return off;
            }
            let off = if let Some(ex) = excl {
                let diff = ex ^ 0x20;
                let mut buf = [0u8; 48];
                buf[0..16].fill(0xE0);
                buf[16..32].fill(0x20);
                // When `ex ^ 0x20` is a single bit (e.g. `'"'` = 0x22 -> mask `0xFD`),
                // `(b & mask) == 0x20` matches BOTH `' '` and `ex` in ONE `pand + pcmpeqb`!
                buf[32..48].fill(if diff.is_power_of_two() { !diff } else { ex });
                self.push_aligned16(&buf)
            } else {
                let mut buf = [0u8; 32];
                buf[0..16].fill(0xE0);
                buf[16..32].fill(0x20);
                self.push_aligned16(&buf)
            };
            self.non_space_blocks.push((excl, off));
            off
        }

        fn intern_nibble_lut(&mut self, set: AsciiSet) -> usize {
            if let Some(&(_, off)) = self.nibble_luts.iter().find(|&&(s, _)| s == set) {
                return off;
            }
            let (lo, hi) = build_nibble_luts_jit(set);
            let mut buf = [0u8; 32];
            buf[..16].copy_from_slice(&lo);
            buf[16..].copy_from_slice(&hi);
            let off = self.push_aligned16(&buf);
            self.nibble_luts.push((set, off));
            off
        }

        fn intern_long_lit(&mut self, off_in_re: u32, len: u16, slice: &[u8]) -> usize {
            if let Some(&(_, _, off)) = self
                .long_lits
                .iter()
                .find(|&&(o, l, _)| o == off_in_re && l == len)
            {
                return off;
            }
            let off = self.push_aligned16(slice);
            self.long_lits.push((off_in_re, len, off));
            off
        }
    }

    fn build_nibble_luts_jit(set: AsciiSet) -> ([u8; 16], [u8; 16]) {
        let mut lo_lut = [0u8; 16];
        for hi in 0u8..8 {
            let bit = 1u8 << hi;
            for lo in 0u8..16 {
                let b = (hi << 4) | lo;
                if set.contains(b) {
                    lo_lut[lo as usize] |= bit;
                }
            }
        }
        let mut hi_lut = [0u8; 16];
        for hi in 0u8..8 {
            hi_lut[hi as usize] = 1u8 << hi;
        }
        (lo_lut, hi_lut)
    }

    #[derive(Clone, Copy, Debug)]
    enum ScanStrategy {
        Empty,
        All,
        Single(u8),
        Exclude1(u8),
        Exclude2(u8, u8),
        NonSpace,
        NonSpaceExclude1(u8),
        Range(u8, u8),
        Nibble,
        Scalar,
    }

    fn classify_scan(set: AsciiSet, has_ssse3: bool) -> ScanStrategy {
        if set.is_empty() {
            return ScanStrategy::Empty;
        }
        if set.is_all() {
            return ScanStrategy::All;
        }
        if let Some(b) = set.singleton() {
            return ScanStrategy::Single(b);
        }
        let comp = set.complement();
        let inv_cnt = comp.count();
        if inv_cnt == 1 {
            return ScanStrategy::Exclude1(comp.singleton().unwrap());
        }
        if inv_cnt == 2 {
            let mut vals = [0u8; 2];
            let mut k = 0;
            for b in 0u8..128 {
                if comp.contains(b) {
                    vals[k] = b;
                    k += 1;
                }
            }
            return ScanStrategy::Exclude2(vals[0], vals[1]);
        }
        if let Some(excl_opt) = detect_non_space_kind(set) {
            return match excl_opt {
                None => ScanStrategy::NonSpace,
                Some(ex) => ScanStrategy::NonSpaceExclude1(ex),
            };
        }
        let cnt = set.count();
        let lo = if set.0[0] != 0 {
            set.0[0].trailing_zeros() as u8
        } else {
            64 + set.0[1].trailing_zeros() as u8
        };
        let hi = if set.0[1] != 0 {
            127 - set.0[1].leading_zeros() as u8
        } else {
            63 - set.0[0].leading_zeros() as u8
        };
        if (hi - lo) as u32 + 1 == cnt {
            // Short contiguous ranges like `\d` (`0..=9`, cnt == 10) run faster and 10x smaller
            // as a tight 5-instruction scalar loop than setting up a 250B SSSE3 `pshufb` loop.
            if has_ssse3 && cnt > 10 {
                return ScanStrategy::Nibble;
            }
            return ScanStrategy::Range(lo, hi);
        }
        if has_ssse3 {
            ScanStrategy::Nibble
        } else {
            ScanStrategy::Scalar
        }
    }

    /// Detect `AsciiSet::NOT_SPACE` (`Some(None)`) or `AsciiSet::NOT_SPACE \ {ex}` with `ex > 0x20`
    /// (`Some(Some(ex))`) for a 5-instruction exact printable-ASCII scalar tail!
    fn detect_non_space_kind(set: AsciiSet) -> Option<Option<u8>> {
        let not_sp = AsciiSet::SPACE.complement();
        if set == not_sp {
            return Some(None);
        }
        // `set` must be a subset of `not_sp` differing by exactly 1 byte `ex > 0x20`.
        if !set.diff(not_sp).is_empty() {
            return None;
        }
        let missing = not_sp.diff(set);
        if let Some(ex) = missing.singleton() {
            if ex > 0x20 {
                return Some(Some(ex));
            }
        }
        None
    }

    /// Returns true iff `LiteralAltData` can be emitted completely inline in native x86-64
    /// (zero helper call, zero backtracking).
    fn can_inline_lit_alt(alt: &LiteralAltData) -> bool {
        alt.prefix_free && !alt.ic && !alt.fast_u64.is_empty() && alt.branches.len() <= 8
    }

    struct LaRegion {
        after_pc: usize,
        hit_lbl: Label,
        fail_lbl: Label,
    }

    struct JitEmitter<'a> {
        re: &'a CompiledRegexInner,
        a: Assembler,
        has_ssse3: bool,
        is_leaf: bool,
        r_hay: Reg,
        r_len: Reg,
        r_pos: Reg,
        r_caps: Reg,
        /// Primary 4 scratch GPRs (identical in both Leaf & NFA modes!).
        t0: Reg,
        t1: Reg,
        t2: Reg,
        t3: Reg,
        const_base: u64,
        pool: ConstPoolBuilder,
        lazy_ext_ptrs: Vec<u64>,
        lit_alt_ptrs: Vec<u64>,
        pc_labels: Vec<Label>,
        return_match_lbl: Label,
        return_miss_lbl: Label,
        return_overflow_lbl: Label,
        global_fail_lbl: Label,
        common_jump_stub: Label,
        la_frame_base: i32,
        la_frame_stride: i32,
        la_stack: Vec<LaRegion>,
        in_cold: bool,
    }

    impl<'a> JitEmitter<'a> {
        #[inline(always)]
        fn cur_fail_lbl(&self) -> Label {
            if let Some(top) = self.la_stack.last() {
                top.fail_lbl
            } else if self.is_leaf {
                self.return_miss_lbl
            } else {
                self.global_fail_lbl
            }
        }

        #[inline(always)]
        fn cur_match_lbl(&self) -> Label {
            if let Some(top) = self.la_stack.last() {
                top.hit_lbl
            } else {
                self.return_match_lbl
            }
        }

        #[inline(always)]
        fn const_addr(&self, off: usize) -> u64 {
            self.const_base + off as u64
        }

        /// Pre-scan `re.ascii_code` to populate `pool` with every constant that codegen will need,
        /// so we can finalize `Box<[u8]>` and lock in its stable heap address before emitting x64.
        fn prescan_constants(re: &CompiledRegexInner, has_ssse3: bool) -> ConstPoolBuilder {
            let mut pool = ConstPoolBuilder::new();
            let register_scan = |set: AsciiSet, pool: &mut ConstPoolBuilder| {
                match classify_scan(set, has_ssse3) {
                    ScanStrategy::Single(b) => {
                        pool.intern_splat(b);
                    }
                    ScanStrategy::Exclude1(e) => {
                        pool.intern_splat(e);
                    }
                    ScanStrategy::Exclude2(e1, e2) => {
                        pool.intern_splat(e1);
                        pool.intern_splat(e2);
                    }
                    ScanStrategy::NonSpace => {
                        pool.intern_non_space(None);
                    }
                    ScanStrategy::NonSpaceExclude1(ex) => {
                        pool.intern_non_space(Some(ex));
                    }
                    ScanStrategy::Nibble => {
                        pool.intern_mask_0f();
                        pool.intern_nibble_lut(set);
                    }
                    _ => {}
                }
            };
            let register_long_lit = |off: u32, len: u16, pool: &mut ConstPoolBuilder| {
                if len > 64 {
                    let slice = &re.ascii_literals[off as usize..off as usize + len as usize];
                    pool.intern_long_lit(off, len, slice);
                }
            };
            for &inst in &re.ascii_code {
                match inst {
                    AsciiInst::RepeatClassPossessive { cid, .. }
                    | AsciiInst::RepeatClassUntilByte { cid, .. }
                    | AsciiInst::RepeatClassGreedy { cid, .. }
                    | AsciiInst::ByteThenClassPossessive { cid, .. }
                    | AsciiInst::CapByteThenClassPossessive { cid, .. }
                    | AsciiInst::OptCapByteThenClassPossessive { cid, .. } => {
                        register_scan(re.ascii_classes[cid as usize], &mut pool);
                    }
                    AsciiInst::RepeatClassLazy { cid, stop_code, .. } => {
                        if stop_code != u16::MAX {
                            let set = re.ascii_classes[cid as usize];
                            let stop_set = re.ascii_classes[(stop_code & 0x7FFF) as usize];
                            register_scan(set.diff(stop_set), &mut pool);
                        }
                    }
                    AsciiInst::RepeatClassLazyExt { cid, guard_idx, .. } => {
                        let set = re.ascii_classes[cid as usize];
                        let guard = &re.ascii_lazy_guards[guard_idx as usize];
                        if let Some(fast_skip) = guard.fast_inline_skip_set(set) {
                            register_scan(fast_skip, &mut pool);
                        } else if let Some((fast_skip, ..)) = guard.fast_wide3_inline_sets(set) {
                            register_scan(fast_skip, &mut pool);
                        }
                    }
                    AsciiInst::RepeatDigitPossessive { .. }
                    | AsciiInst::CapRepeatDigitPossessive { .. }
                    | AsciiInst::RepeatDigitUntilByte { .. } => {
                        register_scan(AsciiSet::DIGITS, &mut pool);
                    }
                    AsciiInst::LiteralThenDigits { off, len, .. }
                    | AsciiInst::CapLiteralThenDigits { off, len, .. }
                    | AsciiInst::CapDigitsThenLiteral { off, len, .. } => {
                        register_scan(AsciiSet::DIGITS, &mut pool);
                        register_long_lit(off, len, &mut pool);
                    }
                    AsciiInst::RepeatSpacePossessive { .. }
                    | AsciiInst::RepeatSpaceUntilByte { .. } => {
                        register_scan(AsciiSet::SPACE, &mut pool);
                    }
                    AsciiInst::RepeatSpaceThenLiteral { off, len, .. } => {
                        register_scan(AsciiSet::SPACE, &mut pool);
                        register_long_lit(off, len, &mut pool);
                    }
                    AsciiInst::RepeatBytePlusOrEof(b) => {
                        register_scan(AsciiSet::from_char(b as u32, false, false), &mut pool);
                    }
                    AsciiInst::Literal { off, len } | AsciiInst::LiteralIcase { off, len } => {
                        register_long_lit(off, len, &mut pool);
                    }
                    AsciiInst::SwarTemplate {
                        blk_off,
                        blk_len,
                        byte_len,
                    }
                    | AsciiInst::CapSwarTemplate {
                        blk_off,
                        blk_len,
                        byte_len,
                        ..
                    } => {
                        if has_ssse3 && byte_len >= 16 {
                            let blocks = &re.ascii_swar_blocks
                                [blk_off as usize..blk_off as usize + blk_len as usize];
                            if blocks.iter().any(|b| b.digit_mask != 0) {
                                pool.intern_digit_simd_consts();
                            }
                            pool.intern_swar_simd_chunks(blk_off, blk_len, byte_len, blocks);
                        }
                    }
                    AsciiInst::CapRepeatDigitDelimited { parts, delim, .. } => {
                        if has_ssse3 && (2..=8).contains(&parts) && !delim.is_ascii_digit() {
                            pool.intern_digit_delim_consts(delim);
                        }
                    }
                    _ => {}
                }
            }
            pool
        }

        // ---- Primitives: single-byte class test, literals, SIMD scan, capture write ----

        /// Test whether zero-extended byte in `byte_reg` belongs to `set`.
        /// Clobbers `t1` and `t2` (preserves `byte_reg` unless `byte_reg` == `t1`/`t2`).
        /// Jumps to `on_miss` if NOT in set (when `jump_on_hit == false`), or to `on_miss` if IN set
        /// (when `jump_on_hit == true`).
        fn emit_test_set_byte(
            &mut self,
            byte_reg: Reg,
            set: AsciiSet,
            target: Label,
            jump_on_hit: bool,
        ) {
            if set.is_empty() {
                if !jump_on_hit {
                    self.a.jmp(target);
                }
                return;
            }
            if set.is_all() {
                if jump_on_hit {
                    self.a.jmp(target);
                }
                return;
            }
            if let Some(b) = set.singleton() {
                self.a.cmp32_ri(byte_reg, b as i32);
                self.a.jcc(if jump_on_hit { Cc::E } else { Cc::Ne }, target);
                return;
            }
            let comp = set.complement();
            let inv_cnt = comp.count();
            if inv_cnt == 1 {
                let ex = comp.singleton().unwrap();
                self.a.cmp32_ri(byte_reg, ex as i32);
                self.a.jcc(if jump_on_hit { Cc::Ne } else { Cc::E }, target);
                return;
            }
            if inv_cnt == 2 {
                let mut vals = [0u8; 2];
                let mut k = 0;
                for b in 0u8..128 {
                    if comp.contains(b) {
                        vals[k] = b;
                        k += 1;
                    }
                }
                if jump_on_hit {
                    let skip = self.a.create_label();
                    self.a.cmp32_ri(byte_reg, vals[0] as i32);
                    self.a.jcc(Cc::E, skip);
                    self.a.cmp32_ri(byte_reg, vals[1] as i32);
                    self.a.jcc(Cc::Ne, target);
                    self.a.bind_label(skip);
                } else {
                    self.a.cmp32_ri(byte_reg, vals[0] as i32);
                    self.a.jcc(Cc::E, target);
                    self.a.cmp32_ri(byte_reg, vals[1] as i32);
                    self.a.jcc(Cc::E, target);
                }
                return;
            }
            // Contiguous range `[lo..=hi]` (e.g. `\d`, `[a-z]`, `[A-Z]`): 2 instructions!
            let cnt = set.count();
            let lo = if set.0[0] != 0 {
                set.0[0].trailing_zeros() as u8
            } else {
                64 + set.0[1].trailing_zeros() as u8
            };
            let hi = if set.0[1] != 0 {
                127 - set.0[1].leading_zeros() as u8
            } else {
                63 - set.0[0].leading_zeros() as u8
            };
            if (hi - lo) as u32 + 1 == cnt {
                self.a.mov32_rr(self.t1, byte_reg);
                if lo != 0 {
                    self.a.sub32_ri(self.t1, lo as i32);
                }
                self.a.cmp32_ri(self.t1, (hi - lo) as i32);
                self.a
                    .jcc(if jump_on_hit { Cc::Be } else { Cc::A }, target);
                return;
            }
            // Fast `NOT_SPACE` / `NOT_SPACE \ {ex}` (`[^\s?]`, `[^\s"]`, `\S`): 2 compares on printable ASCII!
            if let Some(excl_opt) = detect_non_space_kind(set) {
                let is_hit = self.a.create_label();
                let is_miss = self.a.create_label();
                if let Some(ex) = excl_opt {
                    self.a.cmp32_ri(byte_reg, ex as i32);
                    self.a.jcc(Cc::E, is_miss);
                }
                self.a.cmp32_ri(byte_reg, 0x20);
                self.a.jcc(Cc::A, is_hit);
                self.a.jcc(Cc::E, is_miss);
                // 0..31: miss iff 9..=13 (\t..\r)
                self.a.mov32_rr(self.t1, byte_reg);
                self.a.sub32_ri(self.t1, 9);
                self.a.cmp32_ri(self.t1, 4);
                self.a.jcc(Cc::Be, is_miss);
                self.a.bind_label(is_hit);
                if jump_on_hit {
                    self.a.jmp(target);
                    self.a.bind_label(is_miss);
                } else {
                    let done = self.a.create_label();
                    self.a.jmp(done);
                    self.a.bind_label(is_miss);
                    self.a.jmp(target);
                    self.a.bind_label(done);
                }
                return;
            }
            // Fast 64-bit half-word test when `set` lives solely in `0..64` or `64..128`
            if set.0[1] == 0 {
                let done_lbl = self.a.create_label();
                self.a.cmp32_ri(byte_reg, 64);
                self.a.jcc(Cc::Ae, if jump_on_hit { done_lbl } else { target });
                self.a.mov_r_imm64(self.t1, set.0[0]);
                self.a.bt_r64_r64(self.t1, byte_reg);
                self.a
                    .jcc(if jump_on_hit { Cc::B } else { Cc::Ae }, target);
                if jump_on_hit {
                    self.a.bind_label(done_lbl);
                }
                return;
            }
            if set.0[0] == 0 {
                let done_lbl = self.a.create_label();
                self.a.cmp32_ri(byte_reg, 64);
                self.a.jcc(Cc::B, if jump_on_hit { done_lbl } else { target });
                self.a.mov_r_imm64(self.t1, set.0[1]);
                self.a.bt_r64_r64(self.t1, byte_reg);
                self.a
                    .jcc(if jump_on_hit { Cc::B } else { Cc::Ae }, target);
                if jump_on_hit {
                    self.a.bind_label(done_lbl);
                }
                return;
            }
            // General 128-bit branchless bitset test: 5 instructions!
            self.a.mov_r_imm64(self.t1, set.0[0]);
            self.a.mov_r_imm64(self.t2, set.0[1]);
            self.a.cmp32_ri(byte_reg, 64);
            self.a.cmovcc(Cc::Ae, self.t1, self.t2);
            self.a.bt_r64_r64(self.t1, byte_reg);
            self.a
                .jcc(if jump_on_hit { Cc::B } else { Cc::Ae }, target);
        }

        /// Advance `pos_reg` while `pos_reg < limit_reg && set.contains(hay[pos_reg])`.
        /// Uses 16-byte SSE2/SSSE3 SIMD vector loops when `limit - pos >= 16`!
        /// `limit_reg` MUST NOT alias `t0`, `t2`, `t3`, or `pos_reg` (pass `r_len` or `t1`!).
        fn emit_scan_class_while(&mut self, pos_reg: Reg, limit_reg: Reg, set: AsciiSet) {
            debug_assert!(limit_reg != self.t0 && limit_reg != self.t2 && limit_reg != self.t3);
            let strat = classify_scan(set, self.has_ssse3);
            match strat {
                ScanStrategy::Empty => {}
                ScanStrategy::All => {
                    self.a.mov_rr(pos_reg, limit_reg);
                }
                ScanStrategy::Single(b) => {
                    let splat_off = self.pool.intern_splat(b);
                    let simd_loop = self.a.create_label();
                    let scalar_loop = self.a.create_label();
                    let done = self.a.create_label();

                    self.a.lea(self.t3, pos_reg, 16);
                    self.a.cmp_rr(self.t3, limit_reg);
                    self.a.jcc(Cc::A, scalar_loop);

                    self.a.mov_r_imm64(self.t2, self.const_addr(splat_off));
                    self.a.movdqu_xmm_m(Xmm::Xmm1, self.t2, 0);

                    self.a.bind_label(simd_loop);
                    self.a.movdqu_xmm_sib(Xmm::Xmm0, self.r_hay, pos_reg, 1, 0);
                    self.a.pcmpeqb(Xmm::Xmm0, Xmm::Xmm1);
                    self.a.pmovmskb(self.t0, Xmm::Xmm0);
                    self.a.xor32_ri(self.t0, 0xFFFF);
                    let found_miss = self.a.create_label();
                    self.a.jcc(Cc::Ne, found_miss);
                    self.a.add_ri(pos_reg, 16);
                    self.a.lea(self.t3, pos_reg, 16);
                    self.a.cmp_rr(self.t3, limit_reg);
                    self.a.jcc(Cc::Be, simd_loop);
                    self.a.jmp(scalar_loop);

                    self.a.bind_label(found_miss);
                    self.a.tzcnt_r32_r32(self.t0, self.t0);
                    self.a.add_rr(pos_reg, self.t0);
                    self.a.jmp(done);

                    self.a.bind_label(scalar_loop);
                    self.a.cmp_rr(pos_reg, limit_reg);
                    self.a.jcc(Cc::Ae, done);
                    self.a.movzx_rm8_sib(self.t0, self.r_hay, pos_reg, 1, 0);
                    self.a.cmp32_ri(self.t0, b as i32);
                    self.a.jcc(Cc::Ne, done);
                    self.a.add_ri(pos_reg, 1);
                    self.a.jmp(scalar_loop);

                    self.a.bind_label(done);
                }
                ScanStrategy::Exclude1(ex) => {
                    let splat_off = self.pool.intern_splat(ex);
                    let simd_loop = self.a.create_label();
                    let found_miss = self.a.create_label();
                    let scalar_loop = self.a.create_label();
                    let done = self.a.create_label();

                    self.a.lea(self.t3, pos_reg, 16);
                    self.a.cmp_rr(self.t3, limit_reg);
                    self.a.jcc(Cc::A, scalar_loop);

                    self.a.mov_r_imm64(self.t2, self.const_addr(splat_off));
                    self.a.movdqu_xmm_m(Xmm::Xmm1, self.t2, 0);

                    self.a.bind_label(simd_loop);
                    self.a.movdqu_xmm_sib(Xmm::Xmm0, self.r_hay, pos_reg, 1, 0);
                    self.a.pcmpeqb(Xmm::Xmm0, Xmm::Xmm1);
                    self.a.pmovmskb(self.t0, Xmm::Xmm0);
                    self.a.test32_rr(self.t0, self.t0);
                    self.a.jcc(Cc::Ne, found_miss);
                    self.a.add_ri(pos_reg, 16);
                    self.a.lea(self.t3, pos_reg, 16);
                    self.a.cmp_rr(self.t3, limit_reg);
                    self.a.jcc(Cc::Be, simd_loop);
                    self.a.jmp(scalar_loop);

                    self.a.bind_label(found_miss);
                    self.a.tzcnt_r32_r32(self.t0, self.t0);
                    self.a.add_rr(pos_reg, self.t0);
                    self.a.jmp(done);

                    self.a.bind_label(scalar_loop);
                    self.a.cmp_rr(pos_reg, limit_reg);
                    self.a.jcc(Cc::Ae, done);
                    self.a.movzx_rm8_sib(self.t0, self.r_hay, pos_reg, 1, 0);
                    self.a.cmp32_ri(self.t0, ex as i32);
                    self.a.jcc(Cc::E, done);
                    self.a.add_ri(pos_reg, 1);
                    self.a.jmp(scalar_loop);

                    self.a.bind_label(done);
                }
                ScanStrategy::Exclude2(e1, e2) => {
                    let s1_off = self.pool.intern_splat(e1);
                    let s2_off = self.pool.intern_splat(e2);
                    let simd_loop = self.a.create_label();
                    let found_miss = self.a.create_label();
                    let scalar_loop = self.a.create_label();
                    let done = self.a.create_label();

                    self.a.lea(self.t3, pos_reg, 16);
                    self.a.cmp_rr(self.t3, limit_reg);
                    self.a.jcc(Cc::A, scalar_loop);

                    self.a.mov_r_imm64(self.t2, self.const_addr(s1_off));
                    self.a.movdqu_xmm_m(Xmm::Xmm1, self.t2, 0);
                    self.a.mov_r_imm64(self.t2, self.const_addr(s2_off));
                    self.a.movdqu_xmm_m(Xmm::Xmm2, self.t2, 0);

                    self.a.bind_label(simd_loop);
                    self.a.movdqu_xmm_sib(Xmm::Xmm0, self.r_hay, pos_reg, 1, 0);
                    self.a.movdqu_xmm_sib(Xmm::Xmm3, self.r_hay, pos_reg, 1, 0);
                    self.a.pcmpeqb(Xmm::Xmm0, Xmm::Xmm1);
                    self.a.pcmpeqb(Xmm::Xmm3, Xmm::Xmm2);
                    self.a.por_xmm(Xmm::Xmm0, Xmm::Xmm3);
                    self.a.pmovmskb(self.t0, Xmm::Xmm0);
                    self.a.test32_rr(self.t0, self.t0);
                    self.a.jcc(Cc::Ne, found_miss);
                    self.a.add_ri(pos_reg, 16);
                    self.a.lea(self.t3, pos_reg, 16);
                    self.a.cmp_rr(self.t3, limit_reg);
                    self.a.jcc(Cc::Be, simd_loop);
                    self.a.jmp(scalar_loop);

                    self.a.bind_label(found_miss);
                    self.a.tzcnt_r32_r32(self.t0, self.t0);
                    self.a.add_rr(pos_reg, self.t0);
                    self.a.jmp(done);

                    self.a.bind_label(scalar_loop);
                    self.a.cmp_rr(pos_reg, limit_reg);
                    self.a.jcc(Cc::Ae, done);
                    self.a.movzx_rm8_sib(self.t0, self.r_hay, pos_reg, 1, 0);
                    self.a.cmp32_ri(self.t0, e1 as i32);
                    self.a.jcc(Cc::E, done);
                    self.a.cmp32_ri(self.t0, e2 as i32);
                    self.a.jcc(Cc::E, done);
                    self.a.add_ri(pos_reg, 1);
                    self.a.jmp(scalar_loop);

                    self.a.bind_label(done);
                }
                ScanStrategy::NonSpace | ScanStrategy::NonSpaceExclude1(_) => {
                    let excl_opt = match strat {
                        ScanStrategy::NonSpaceExclude1(ex) => Some(ex),
                        _ => None,
                    };
                    let single_bit_excl = excl_opt.is_some_and(|ex| (ex ^ 0x20).is_power_of_two());
                    let blk_off = self.pool.intern_non_space(excl_opt);
                    let simd_loop = self.a.create_label();
                    let found_stop = self.a.create_label();
                    let cold_simd_ctrl = self.a.create_label();
                    let scalar_loop = self.a.create_label();
                    let tail_keep = self.a.create_label();
                    let cold_ctrl = self.a.create_label();
                    let done = self.a.create_label();

                    self.a.lea(self.t3, pos_reg, 16);
                    self.a.cmp_rr(self.t3, limit_reg);
                    self.a.jcc(Cc::A, scalar_loop);

                    self.a.mov_r_imm64(self.t2, self.const_addr(blk_off));
                    self.a.movdqu_xmm_m(Xmm::Xmm1, self.t2, 0); // [0xE0; 16]
                    self.a.movdqu_xmm_m(Xmm::Xmm2, self.t2, 16); // [0x20; 16] (' ')
                    if excl_opt.is_some() {
                        self.a.movdqu_xmm_m(Xmm::Xmm3, self.t2, 32); // [ex or !diff; 16]
                    }
                    self.a.pxor_xmm(Xmm::Xmm4, Xmm::Xmm4); // zero

                    // Compact 16-byte SSE2 loop (speculates cleanly across 16B iterations without
                    // adding `shl + or` to the `tzcnt` critical path!).
                    self.a.bind_label(simd_loop);
                    self.a.movdqu_xmm_sib(Xmm::Xmm0, self.r_hay, pos_reg, 1, 0);
                    self.a.movdqu_xmm_sib(Xmm::Xmm5, self.r_hay, pos_reg, 1, 0);
                    if excl_opt.is_some() && !single_bit_excl {
                        self.a.movdqu_xmm_sib(Xmm::Xmm6, self.r_hay, pos_reg, 1, 0);
                    }
                    self.a.pand_xmm(Xmm::Xmm0, Xmm::Xmm1); // b & 0xE0
                    self.a.pcmpeqb(Xmm::Xmm0, Xmm::Xmm4); // b < 0x20
                    if single_bit_excl {
                        // Single-bit fused `' ' | ex` (e.g. `[^\s"]`: `(b & 0xFD) == 0x20`!)
                        self.a.pand_xmm(Xmm::Xmm5, Xmm::Xmm3);
                        self.a.pcmpeqb(Xmm::Xmm5, Xmm::Xmm2);
                    } else if excl_opt.is_some() {
                        self.a.pcmpeqb(Xmm::Xmm5, Xmm::Xmm2); // b == ' '
                        self.a.pcmpeqb(Xmm::Xmm6, Xmm::Xmm3); // b == ex
                        self.a.por_xmm(Xmm::Xmm5, Xmm::Xmm6);
                    } else {
                        self.a.pcmpeqb(Xmm::Xmm5, Xmm::Xmm2); // b == ' '
                    }
                    self.a.por_xmm(Xmm::Xmm0, Xmm::Xmm5);
                    self.a.pmovmskb(self.t0, Xmm::Xmm0);
                    self.a.test32_rr(self.t0, self.t0);
                    self.a.jcc(Cc::Ne, found_stop);
                    self.a.add_ri(pos_reg, 16);
                    self.a.lea(self.t3, pos_reg, 16);
                    self.a.cmp_rr(self.t3, limit_reg);
                    self.a.jcc(Cc::Be, simd_loop);
                    self.a.jmp(scalar_loop);

                    self.a.bind_label(found_stop);
                    self.a.tzcnt_r32_r32(self.t0, self.t0);
                    self.a.add_rr(pos_reg, self.t0);
                    self.a.movzx_rm8_sib(self.t0, self.r_hay, pos_reg, 1, 0);
                    self.a.cmp32_ri(self.t0, 0x20);
                    self.a.jcc(Cc::B, cold_simd_ctrl); // rare control byte < 0x20 -> cold!
                    // Fall straight through to `done` on the 99.99% printable stop byte (`' '` or `ex`)!

                    let entered_cold = !self.in_cold;
                    if entered_cold {
                        self.a.enter_cold();
                        self.in_cold = true;
                    } else {
                        self.a.jmp(done);
                    }
                    // Cold control-byte recovery for SIMD hit (`< 0x20`): stop iff `\t..\r` (9..=13)
                    self.a.bind_label(cold_simd_ctrl);
                    self.a.sub32_ri(self.t0, 9);
                    self.a.cmp32_ri(self.t0, 4);
                    self.a.jcc(Cc::Be, done);
                    self.a.add_ri(pos_reg, 1);
                    self.a.lea(self.t3, pos_reg, 16);
                    self.a.cmp_rr(self.t3, limit_reg);
                    self.a.jcc(Cc::Be, simd_loop);

                    // 5-instruction printable-ASCII scalar tail (kept out of hot i-cache!)
                    self.a.bind_label(scalar_loop);
                    self.a.cmp_rr(pos_reg, limit_reg);
                    self.a.jcc(Cc::Ae, done);
                    self.a.movzx_rm8_sib(self.t0, self.r_hay, pos_reg, 1, 0);
                    if let Some(ex) = excl_opt {
                        self.a.cmp32_ri(self.t0, ex as i32);
                        self.a.jcc(Cc::E, done);
                    }
                    self.a.cmp32_ri(self.t0, 0x20);
                    self.a.jcc(Cc::Be, cold_ctrl);
                    self.a.bind_label(tail_keep);
                    self.a.add_ri(pos_reg, 1);
                    self.a.jmp(scalar_loop);

                    self.a.bind_label(cold_ctrl);
                    self.a.jcc(Cc::E, done);
                    self.a.sub32_ri(self.t0, 9);
                    self.a.cmp32_ri(self.t0, 4);
                    self.a.jcc(Cc::Be, done);
                    self.a.jmp(tail_keep);

                    if entered_cold {
                        self.in_cold = false;
                        self.a.leave_cold();
                    }

                    self.a.bind_label(done);
                }
                ScanStrategy::Nibble => {
                    let m0f_off = self.pool.intern_mask_0f();
                    let lut_off = self.pool.intern_nibble_lut(set);
                    let simd_loop = self.a.create_label();
                    let found_miss = self.a.create_label();
                    let scalar_loop = self.a.create_label();
                    let done = self.a.create_label();

                    self.a.lea(self.t3, pos_reg, 16);
                    self.a.cmp_rr(self.t3, limit_reg);
                    self.a.jcc(Cc::A, scalar_loop);

                    self.a.mov_r_imm64(self.t2, self.const_addr(m0f_off));
                    self.a.movdqu_xmm_m(Xmm::Xmm3, self.t2, 0); // mask_0f
                    self.a.pxor_xmm(Xmm::Xmm4, Xmm::Xmm4); // zero
                    self.a.mov_r_imm64(self.t2, self.const_addr(lut_off));

                    self.a.bind_label(simd_loop);
                    self.a.lea(self.t3, pos_reg, 16);
                    self.a.cmp_rr(self.t3, limit_reg);
                    self.a.jcc(Cc::A, scalar_loop);
                    self.a.movdqu_xmm_sib(Xmm::Xmm0, self.r_hay, pos_reg, 1, 0);
                    self.a.movdqu_xmm_sib(Xmm::Xmm5, self.r_hay, pos_reg, 1, 0);
                    self.a.pand_xmm(Xmm::Xmm0, Xmm::Xmm3); // lo = chunk & 0x0F
                    self.a.psrlw_imm8(Xmm::Xmm5, 4);
                    self.a.pand_xmm(Xmm::Xmm5, Xmm::Xmm3); // hi = (chunk >> 4) & 0x0F
                    self.a.movdqu_xmm_m(Xmm::Xmm1, self.t2, 0); // lo_lut
                    self.a.movdqu_xmm_m(Xmm::Xmm2, self.t2, 16); // hi_lut
                    self.a.pshufb(Xmm::Xmm1, Xmm::Xmm0);
                    self.a.pshufb(Xmm::Xmm2, Xmm::Xmm5);
                    self.a.pand_xmm(Xmm::Xmm1, Xmm::Xmm2);
                    self.a.pcmpeqb(Xmm::Xmm1, Xmm::Xmm4); // 0xFF where hit == 0 (mismatch!)
                    self.a.pmovmskb(self.t0, Xmm::Xmm1);
                    self.a.test32_rr(self.t0, self.t0);
                    self.a.jcc(Cc::Ne, found_miss);
                    self.a.add_ri(pos_reg, 16);
                    self.a.jmp(simd_loop);

                    self.a.bind_label(found_miss);
                    self.a.tzcnt_r32_r32(self.t0, self.t0);
                    self.a.add_rr(pos_reg, self.t0);
                    self.a.jmp(done);

                    // Scalar tail: specialize `NOT_SPACE` / `NOT_SPACE \ {ex}` (e.g. `[^\s?]`, `[^\s"]`)
                    // into a 5-instruction printable-ASCII loop with exact cold control-byte check!
                    self.a.bind_label(scalar_loop);
                    if let Some(excl_opt) = detect_non_space_kind(set) {
                        let tail_lp = self.a.create_label();
                        let tail_keep = self.a.create_label();
                        let cold_ctrl = self.a.create_label();
                        self.a.bind_label(tail_lp);
                        self.a.cmp_rr(pos_reg, limit_reg);
                        self.a.jcc(Cc::Ae, done);
                        self.a.movzx_rm8_sib(self.t0, self.r_hay, pos_reg, 1, 0);
                        if let Some(ex) = excl_opt {
                            self.a.cmp32_ri(self.t0, ex as i32);
                            self.a.jcc(Cc::E, done);
                        }
                        self.a.cmp32_ri(self.t0, 0x20);
                        self.a.jcc(Cc::Be, cold_ctrl);
                        self.a.bind_label(tail_keep);
                        self.a.add_ri(pos_reg, 1);
                        self.a.jmp(tail_lp);

                        if !self.in_cold {
                            self.a.enter_cold();
                            self.a.bind_label(cold_ctrl);
                            // ZF is still set from `cmp t0, 0x20` (`' '` -> done!).
                            self.a.jcc(Cc::E, done);
                            self.a.sub32_ri(self.t0, 9);
                            self.a.cmp32_ri(self.t0, 4);
                            self.a.jcc(Cc::Be, done); // 9..=13 (\t\n\v\f\r) -> done!
                            self.a.jmp(tail_keep); // 0..8, 14..31 -> non-space, keep scanning!
                            self.a.leave_cold();
                        } else {
                            self.a.bind_label(cold_ctrl);
                            self.a.jcc(Cc::E, done);
                            self.a.sub32_ri(self.t0, 9);
                            self.a.cmp32_ri(self.t0, 4);
                            self.a.jcc(Cc::Be, done);
                            self.a.jmp(tail_keep);
                        }
                    } else if limit_reg == self.t1 {
                        self.a.mov_rr(self.t3, self.t1);
                        let tail_lp = self.a.create_label();
                        self.a.bind_label(tail_lp);
                        self.a.cmp_rr(pos_reg, self.t3);
                        self.a.jcc(Cc::Ae, done);
                        self.a.movzx_rm8_sib(self.t0, self.r_hay, pos_reg, 1, 0);
                        self.emit_test_set_byte(self.t0, set, done, false);
                        self.a.add_ri(pos_reg, 1);
                        self.a.jmp(tail_lp);
                    } else {
                        self.a.cmp_rr(pos_reg, limit_reg);
                        self.a.jcc(Cc::Ae, done);
                        self.a.movzx_rm8_sib(self.t0, self.r_hay, pos_reg, 1, 0);
                        self.emit_test_set_byte(self.t0, set, done, false);
                        self.a.add_ri(pos_reg, 1);
                        self.a.jmp(scalar_loop);
                    }

                    self.a.bind_label(done);
                }
                ScanStrategy::Range(lo, hi) => {
                    let lp = self.a.create_label();
                    let done = self.a.create_label();
                    self.a.bind_label(lp);
                    self.a.cmp_rr(pos_reg, limit_reg);
                    self.a.jcc(Cc::Ae, done);
                    self.a.movzx_rm8_sib(self.t0, self.r_hay, pos_reg, 1, 0);
                    if lo != 0 {
                        self.a.sub32_ri(self.t0, lo as i32);
                    }
                    self.a.cmp32_ri(self.t0, (hi - lo) as i32);
                    self.a.jcc(Cc::A, done);
                    self.a.add_ri(pos_reg, 1);
                    self.a.jmp(lp);
                    self.a.bind_label(done);
                }
                ScanStrategy::Scalar => {
                    let lp = self.a.create_label();
                    let done = self.a.create_label();
                    let eff_lim = if limit_reg == self.t1 {
                        self.a.mov_rr(self.t3, self.t1);
                        self.t3
                    } else {
                        limit_reg
                    };
                    self.a.bind_label(lp);
                    self.a.cmp_rr(pos_reg, eff_lim);
                    self.a.jcc(Cc::Ae, done);
                    self.a.movzx_rm8_sib(self.t0, self.r_hay, pos_reg, 1, 0);
                    self.emit_test_set_byte(self.t0, set, done, false);
                    self.a.add_ri(pos_reg, 1);
                    self.a.jmp(lp);
                    self.a.bind_label(done);
                }
            }
        }

        /// Emit inline 8/4/2/1-byte overlapping word comparison for `slice` (`len <= 64`) at `r_pos`.
        /// Caller must ensure `r_pos + slice.len() <= r_len`. Does NOT advance `r_pos`.
        fn emit_match_slice_inline(&mut self, slice: &[u8], ic: bool, fail: Label) {
            let l = slice.len();
            let mut i = 0usize;
            while i + 8 <= l {
                let mut expected = [0u8; 8];
                let mut or_mask = [0u8; 8];
                for k in 0..8 {
                    let b = slice[i + k];
                    expected[k] = b;
                    if ic && b.is_ascii_alphabetic() {
                        or_mask[k] = 0x20;
                    }
                }
                let exp64 = u64::from_ne_bytes(expected);
                let mask64 = u64::from_ne_bytes(or_mask);
                self.a
                    .mov_rm64_sib(self.t0, self.r_hay, self.r_pos, 1, i as i32);
                if mask64 != 0 {
                    self.a.mov_r_imm64(self.t1, mask64);
                    self.a.or_rr(self.t0, self.t1);
                }
                self.a.mov_r_imm64(self.t1, exp64);
                self.a.cmp_rr(self.t0, self.t1);
                self.a.jcc(Cc::Ne, fail);
                i += 8;
            }
            if i < l && l >= 8 {
                let tail_off = l - 8;
                let mut expected = [0u8; 8];
                let mut or_mask = [0u8; 8];
                for k in 0..8 {
                    let b = slice[tail_off + k];
                    expected[k] = b;
                    if ic && b.is_ascii_alphabetic() {
                        or_mask[k] = 0x20;
                    }
                }
                let exp64 = u64::from_ne_bytes(expected);
                let mask64 = u64::from_ne_bytes(or_mask);
                self.a
                    .mov_rm64_sib(self.t0, self.r_hay, self.r_pos, 1, tail_off as i32);
                if mask64 != 0 {
                    self.a.mov_r_imm64(self.t1, mask64);
                    self.a.or_rr(self.t0, self.t1);
                }
                self.a.mov_r_imm64(self.t1, exp64);
                self.a.cmp_rr(self.t0, self.t1);
                self.a.jcc(Cc::Ne, fail);
                i = l;
            }
            while i + 4 <= l {
                let mut expected = [0u8; 4];
                let mut or_mask = [0u8; 4];
                for k in 0..4 {
                    let b = slice[i + k];
                    expected[k] = b;
                    if ic && b.is_ascii_alphabetic() {
                        or_mask[k] = 0x20;
                    }
                }
                let exp32 = u32::from_ne_bytes(expected);
                let mask32 = u32::from_ne_bytes(or_mask);
                self.a
                    .mov_rm32_sib(self.t0, self.r_hay, self.r_pos, 1, i as i32);
                if mask32 != 0 {
                    self.a.mov_r_imm32(self.t1, mask32);
                    self.a.or32_rr(self.t0, self.t1);
                }
                self.a.cmp32_ri(self.t0, exp32 as i32);
                self.a.jcc(Cc::Ne, fail);
                i += 4;
            }
            if i < l && l >= 4 {
                let tail_off = l - 4;
                let mut expected = [0u8; 4];
                let mut or_mask = [0u8; 4];
                for k in 0..4 {
                    let b = slice[tail_off + k];
                    expected[k] = b;
                    if ic && b.is_ascii_alphabetic() {
                        or_mask[k] = 0x20;
                    }
                }
                let exp32 = u32::from_ne_bytes(expected);
                let mask32 = u32::from_ne_bytes(or_mask);
                self.a
                    .mov_rm32_sib(self.t0, self.r_hay, self.r_pos, 1, tail_off as i32);
                if mask32 != 0 {
                    self.a.mov_r_imm32(self.t1, mask32);
                    self.a.or32_rr(self.t0, self.t1);
                }
                self.a.cmp32_ri(self.t0, exp32 as i32);
                self.a.jcc(Cc::Ne, fail);
                i = l;
            }
            while i + 2 <= l {
                let mut expected = [0u8; 2];
                let mut or_mask = [0u8; 2];
                for k in 0..2 {
                    let b = slice[i + k];
                    expected[k] = b;
                    if ic && b.is_ascii_alphabetic() {
                        or_mask[k] = 0x20;
                    }
                }
                let exp16 = u16::from_ne_bytes(expected);
                let mask16 = u16::from_ne_bytes(or_mask);
                self.a
                    .movzx_rm16_sib(self.t0, self.r_hay, self.r_pos, 1, i as i32);
                if mask16 != 0 {
                    self.a.mov_r_imm32(self.t1, mask16 as u32);
                    self.a.or32_rr(self.t0, self.t1);
                }
                self.a.cmp32_ri(self.t0, exp16 as i32);
                self.a.jcc(Cc::Ne, fail);
                i += 2;
            }
            if i < l {
                let b = slice[i];
                self.a
                    .movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, i as i32);
                if ic && b.is_ascii_alphabetic() {
                    self.a.mov_r_imm32(self.t1, 0x20);
                    self.a.or32_rr(self.t0, self.t1);
                }
                self.a.cmp32_ri(self.t0, b as i32);
                self.a.jcc(Cc::Ne, fail);
            }
        }

        /// Emit fast exact or ASCII case-insensitive literal match at `r_pos` using 8/4/2/1-byte
        /// unaligned loads. Advances `r_pos` by `llen` on match; jumps to `fail` on mismatch.
        fn emit_match_literal(&mut self, off: u32, llen: u16, ic: bool, fail: Label) {
            let l = llen as usize;
            if l == 0 {
                return;
            }
            self.a.lea(self.t0, self.r_pos, l as i32);
            self.a.cmp_rr(self.t0, self.r_len);
            self.a.jcc(Cc::A, fail);

            let slice = &self.re.ascii_literals[off as usize..off as usize + l];
            if l <= 64 {
                self.emit_match_slice_inline(slice, ic, fail);
            } else {
                unreachable!("long literal > 64 always uses emit_match_literal_long");
            }
            self.a.add_ri(self.r_pos, l as i32);
        }

        /// Emit long literal (> 64 bytes) comparison when `needs_frame == true` (has extra regs
        /// `Reg::Rdi`, `Reg::Rsi`, `Reg::Rdx` free!).
        fn emit_match_literal_long(&mut self, off: u32, llen: u16, ic: bool, fail: Label) {
            debug_assert!(!self.is_leaf);
            let l = llen as usize;
            self.a.lea(self.t0, self.r_pos, l as i32);
            self.a.cmp_rr(self.t0, self.r_len);
            self.a.jcc(Cc::A, fail);

            let slice = &self.re.ascii_literals[off as usize..off as usize + l];
            let pool_off = self.pool.intern_long_lit(off, llen, slice);
            self.a.mov_r_imm64(Reg::Rdi, self.const_addr(pool_off));
            self.a.lea_sib(Reg::Rsi, self.r_hay, self.r_pos, 1, 0);
            self.a.mov_r_imm32(Reg::Rdx, 0);
            let lp = self.a.create_label();
            let done = self.a.create_label();
            self.a.bind_label(lp);
            self.a.cmp32_ri(Reg::Rdx, l as i32);
            self.a.jcc(Cc::Ae, done);
            self.a.movzx_rm8_sib(self.t0, Reg::Rsi, Reg::Rdx, 1, 0);
            self.a.movzx_rm8_sib(self.t1, Reg::Rdi, Reg::Rdx, 1, 0);
            if !ic {
                self.a.cmp32_rr(self.t0, self.t1);
                self.a.jcc(Cc::Ne, fail);
            } else {
                let ok = self.a.create_label();
                self.a.cmp32_rr(self.t0, self.t1);
                self.a.jcc(Cc::E, ok);
                // `t1` is already lowercased; must be `'a'..='z'` and `(t0 | 0x20) == t1`
                self.a.mov_r_imm32(self.t2, 0x20);
                self.a.or32_rr(self.t0, self.t2);
                self.a.cmp32_rr(self.t0, self.t1);
                self.a.jcc(Cc::Ne, fail);
                self.a.sub32_ri(self.t1, b'a' as i32);
                self.a.cmp32_ri(self.t1, 26);
                self.a.jcc(Cc::Ae, fail);
                self.a.bind_label(ok);
            }
            self.a.add_ri(Reg::Rdx, 1);
            self.a.jmp(lp);
            self.a.bind_label(done);
            self.a.add_ri(self.r_pos, l as i32);
        }

        /// Emit `match_swar_template` directly in native x86-64.
        /// Uses 16-byte SSE2/SSSE3 parallel exact+digit verification with hoisted constants and
        /// ONE SINGLE BRANCH when `byte_len >= 16 && has_ssse3` (empirically 0.7ms faster on
        /// 20-byte ISO-8601 timestamps than 64-bit GPR SWAR!), else non-overlapping 8/4/1-byte SWAR.
        /// Does NOT advance `r_pos` (caller advances after saving capture if needed).
        fn emit_check_swar_template(
            &mut self,
            blk_off: u16,
            blk_len: u16,
            byte_len: u16,
            fail: Label,
        ) {
            self.a.lea(self.t0, self.r_pos, byte_len as i32);
            self.a.cmp_rr(self.t0, self.r_len);
            self.a.jcc(Cc::A, fail);

            let blocks =
                &self.re.ascii_swar_blocks[blk_off as usize..blk_off as usize + blk_len as usize];
            let has_any_digits = blocks.iter().any(|b| b.digit_mask != 0);

            if self.has_ssse3 && byte_len >= 16 {
                let chunks_off = self
                    .pool
                    .intern_swar_simd_chunks(blk_off, blk_len, byte_len, blocks);
                let digit_off = if has_any_digits {
                    Some(self.pool.intern_digit_simd_consts())
                } else {
                    None
                };

                let bl = byte_len as usize;
                let mut chunk_offs = Vec::new();
                let mut o = 0usize;
                while o + 16 <= bl {
                    chunk_offs.push(o);
                    o += 16;
                }
                if o < bl {
                    chunk_offs.push(bl - 16);
                }

                self.a.mov_r_imm64(self.t2, self.const_addr(chunks_off));
                if let Some(doff) = digit_off {
                    self.a.mov_r_imm64(self.t1, self.const_addr(doff));
                    // Hoist `[0x30; 16]`, `[0xF0; 16]`, `[0x0F; 16]` into read-only XMMs ONCE!
                    self.a.movdqu_xmm_m(Xmm::Xmm9, self.t1, 0);
                    self.a.movdqu_xmm_m(Xmm::Xmm10, self.t1, 16);
                    self.a.movdqu_xmm_m(Xmm::Xmm11, self.t1, 32);
                }

                for (ci, &co) in chunk_offs.iter().enumerate() {
                    let base = (ci * 48) as i32;
                    let chunk_dst = if ci == 0 { Xmm::Xmm8 } else { Xmm::Xmm1 };
                    self.a
                        .movdqu_xmm_sib(Xmm::Xmm0, self.r_hay, self.r_pos, 1, co as i32);
                    if has_any_digits {
                        self.a
                            .movdqu_xmm_sib(Xmm::Xmm5, self.r_hay, self.r_pos, 1, co as i32);
                    }
                    // Exact error: `(raw ^ exact_val) & exact_mask`
                    self.a.movdqu_xmm_m(chunk_dst, self.t2, base);
                    self.a.pxor_xmm(chunk_dst, Xmm::Xmm0);
                    self.a.movdqu_xmm_m(Xmm::Xmm2, self.t2, base + 16);
                    self.a.pand_xmm(chunk_dst, Xmm::Xmm2);
                    if has_any_digits {
                        // High-nibble error in Xmm0 & low-nibble error in Xmm5 (parallel!)
                        self.a.pxor_xmm(Xmm::Xmm0, Xmm::Xmm9);
                        self.a.pand_xmm(Xmm::Xmm0, Xmm::Xmm10);
                        self.a.pand_xmm(Xmm::Xmm5, Xmm::Xmm11);
                        self.a.movdqu_xmm_m(Xmm::Xmm4, self.t1, 48); // bad_lo_lut
                        self.a.pshufb(Xmm::Xmm4, Xmm::Xmm5);
                        self.a.por_xmm(Xmm::Xmm0, Xmm::Xmm4);
                        self.a.movdqu_xmm_m(Xmm::Xmm3, self.t2, base + 32); // digit_mask
                        self.a.pand_xmm(Xmm::Xmm0, Xmm::Xmm3);
                        self.a.por_xmm(chunk_dst, Xmm::Xmm0);
                    }
                    if ci > 0 {
                        self.a.por_xmm(Xmm::Xmm8, Xmm::Xmm1);
                    }
                }
                self.a.pxor_xmm(Xmm::Xmm0, Xmm::Xmm0);
                self.a.pcmpeqb(Xmm::Xmm8, Xmm::Xmm0);
                self.a.pmovmskb(self.t0, Xmm::Xmm8);
                self.a.cmp32_ri(self.t0, 0xFFFF);
                self.a.jcc(Cc::Ne, fail);
                return;
            }

            let bl = byte_len as usize;
            let mut exact_val = vec![0u8; bl];
            let mut exact_mask = vec![0u8; bl];
            let mut digit_mask = vec![0u8; bl];
            for blk in blocks {
                for k in 0..8 {
                    let idx = blk.offset as usize + k;
                    if idx < bl {
                        let em = ((blk.exact_mask >> (k * 8)) & 0xFF) as u8;
                        let ev = ((blk.exact_val >> (k * 8)) & 0xFF) as u8;
                        let dm = ((blk.digit_mask >> (k * 8)) & 0xFF) as u8;
                        if em != 0 {
                            exact_mask[idx] = em;
                            exact_val[idx] = ev;
                        }
                        if dm != 0 {
                            digit_mask[idx] = dm;
                        }
                    }
                }
            }

            let has_64_digits = (0..(bl & !7)).any(|idx| digit_mask[idx] != 0);
            if has_64_digits {
                // Hoist `0xF0F0...` ONCE in `t2` across all 64-bit SWAR blocks!
                self.a.mov_r_imm64(self.t2, 0xF0F0_F0F0_F0F0_F0F0u64);
            }

            let mut i = 0usize;
            while i + 8 <= bl {
                let em = u64::from_ne_bytes(exact_mask[i..i + 8].try_into().unwrap());
                let ev = u64::from_ne_bytes(exact_val[i..i + 8].try_into().unwrap());
                let dm = u64::from_ne_bytes(digit_mask[i..i + 8].try_into().unwrap());
                if em != 0 || dm != 0 {
                    self.a
                        .mov_rm64_sib(self.t0, self.r_hay, self.r_pos, 1, i as i32);
                    if em != 0 {
                        self.a.mov_r_imm64(self.t1, em);
                        self.a.and_rr(self.t1, self.t0);
                        self.a.mov_r_imm64(self.t3, ev);
                        self.a.cmp_rr(self.t1, self.t3);
                        self.a.jcc(Cc::Ne, fail);
                    }
                    if dm != 0 {
                        let exp = 0x3030_3030_3030_3030u64 & dm;
                        let add6 = 0x0606_0606_0606_0606u64 & dm;
                        self.a.mov_r_imm64(self.t1, dm);
                        self.a.and_rr(self.t1, self.t0);
                        self.a.mov_rr(self.t3, self.t1);
                        self.a.and_rr(self.t3, self.t2);
                        self.a.mov_r_imm64(self.t0, add6);
                        self.a.add_rr(self.t1, self.t0);
                        self.a.and_rr(self.t1, self.t2);
                        self.a.xor_rr(self.t3, self.t1);
                        self.a.mov_r_imm64(self.t0, exp);
                        self.a.xor_rr(self.t1, self.t0);
                        self.a.or_rr(self.t3, self.t1);
                        self.a.jcc(Cc::Ne, fail);
                    }
                }
                i += 8;
            }
            // Compact 32-bit SWAR tail (ZERO 10-byte `imm64` instructions — e.g. `:01Z` in ISO-8601!)
            while i + 4 <= bl {
                let em = u32::from_ne_bytes(exact_mask[i..i + 4].try_into().unwrap());
                let ev = u32::from_ne_bytes(exact_val[i..i + 4].try_into().unwrap());
                let dm = u32::from_ne_bytes(digit_mask[i..i + 4].try_into().unwrap());
                if em != 0 || dm != 0 {
                    self.a
                        .mov_rm32_sib(self.t0, self.r_hay, self.r_pos, 1, i as i32);
                    if em != 0 {
                        self.a.mov32_rr(self.t1, self.t0);
                        self.a.and32_ri(self.t1, em as i32);
                        self.a.cmp32_ri(self.t1, ev as i32);
                        self.a.jcc(Cc::Ne, fail);
                    }
                    if dm != 0 {
                        let exp = 0x3030_3030u32 & dm;
                        let add6 = 0x0606_0606u32 & dm;
                        let f0 = 0xF0F0_F0F0u32 & dm;
                        self.a.and32_ri(self.t0, dm as i32);
                        self.a.mov32_rr(self.t1, self.t0);
                        self.a.and32_ri(self.t1, f0 as i32);
                        self.a.xor32_ri(self.t1, exp as i32);
                        self.a.add32_ri(self.t0, add6 as i32);
                        self.a.and32_ri(self.t0, f0 as i32);
                        self.a.xor32_ri(self.t0, exp as i32);
                        self.a.or32_rr(self.t0, self.t1);
                        self.a.jcc(Cc::Ne, fail);
                    }
                }
                i += 4;
            }
            while i < bl {
                let em = exact_mask[i];
                let ev = exact_val[i];
                let dm = digit_mask[i];
                if em != 0 || dm != 0 {
                    self.a
                        .movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, i as i32);
                    if em != 0 {
                        if em != 0xFF {
                            self.a.and32_ri(self.t0, em as i32);
                        }
                        self.a.cmp32_ri(self.t0, ev as i32);
                        self.a.jcc(Cc::Ne, fail);
                    } else if dm != 0 {
                        self.a.sub32_ri(self.t0, b'0' as i32);
                        self.a.cmp32_ri(self.t0, 9);
                        self.a.jcc(Cc::A, fail);
                    }
                }
                i += 1;
            }
        }

        /// Check `match_template` at `r_hay[base_pos .. base_pos + tlen]` (`offset` relative to `r_pos`,
        /// e.g. `0` for forward template/lookahead or `-(tlen as i32)` for lookbehind!).
        fn emit_check_template_at(&mut self, off: u32, tlen: u16, rel_disp: i32, fail: Label) {
            let l = tlen as usize;
            let tpl = &self.re.ascii_templates[off as usize..off as usize + l];
            let mut i = 0usize;
            while i < l {
                // Coalesce consecutive exact bytes into 8/4/2-byte loads!
                if tpl[i] < 128 {
                    let start_i = i;
                    while i < l && tpl[i] < 128 {
                        i += 1;
                    }
                    let mut j = start_i;
                    while j + 8 <= i {
                        let v = u64::from_ne_bytes(tpl[j..j + 8].try_into().unwrap());
                        self.a
                            .mov_rm64_sib(self.t0, self.r_hay, self.r_pos, 1, rel_disp + j as i32);
                        self.a.mov_r_imm64(self.t1, v);
                        self.a.cmp_rr(self.t0, self.t1);
                        self.a.jcc(Cc::Ne, fail);
                        j += 8;
                    }
                    while j + 4 <= i {
                        let v = u32::from_ne_bytes(tpl[j..j + 4].try_into().unwrap());
                        self.a
                            .mov_rm32_sib(self.t0, self.r_hay, self.r_pos, 1, rel_disp + j as i32);
                        self.a.cmp32_ri(self.t0, v as i32);
                        self.a.jcc(Cc::Ne, fail);
                        j += 4;
                    }
                    while j + 2 <= i {
                        let v = u16::from_ne_bytes(tpl[j..j + 2].try_into().unwrap());
                        self.a.movzx_rm16_sib(
                            self.t0,
                            self.r_hay,
                            self.r_pos,
                            1,
                            rel_disp + j as i32,
                        );
                        self.a.cmp32_ri(self.t0, v as i32);
                        self.a.jcc(Cc::Ne, fail);
                        j += 2;
                    }
                    if j < i {
                        self.a.movzx_rm8_sib(
                            self.t0,
                            self.r_hay,
                            self.r_pos,
                            1,
                            rel_disp + j as i32,
                        );
                        self.a.cmp32_ri(self.t0, tpl[j] as i32);
                        self.a.jcc(Cc::Ne, fail);
                    }
                    continue;
                }
                let t = tpl[i];
                if t == TPL_ANY {
                    i += 1;
                    continue;
                }
                self.a
                    .movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, rel_disp + i as i32);
                if t == TPL_DIGIT {
                    self.a.sub32_ri(self.t0, b'0' as i32);
                    self.a.cmp32_ri(self.t0, 9);
                    self.a.jcc(Cc::A, fail);
                } else if t == TPL_SPACE {
                    self.emit_test_set_byte(self.t0, AsciiSet::SPACE, fail, false);
                } else if t == TPL_WORD {
                    self.emit_test_set_byte(self.t0, AsciiSet::WORD, fail, false);
                } else if t == TPL_DOT_NO_NL {
                    self.a.cmp32_ri(self.t0, b'\n' as i32);
                    self.a.jcc(Cc::E, fail);
                    self.a.cmp32_ri(self.t0, b'\r' as i32);
                    self.a.jcc(Cc::E, fail);
                } else if t < TPL_CLASS_BASE {
                    let lb = b'a' + (t - TPL_ICASE_BASE);
                    self.a.mov_r_imm32(self.t1, 0x20);
                    self.a.or32_rr(self.t0, self.t1);
                    self.a.cmp32_ri(self.t0, lb as i32);
                    self.a.jcc(Cc::Ne, fail);
                } else {
                    let set = self.re.ascii_classes[(t - TPL_CLASS_BASE) as usize];
                    self.emit_test_set_byte(self.t0, set, fail, false);
                }
                i += 1;
            }
        }

        /// Emit fast `\s{min,}` skip (specializes the super-common `min == 1 && bytes[pos] == ' '`
        /// case with a single bounds check + parallel byte loads and ALL slow paths in cold!).
        fn emit_skip_space_possessive(&mut self, min: u32, max: u32, fail: Label) {
            if min == 1 && max == u32::MAX {
                let slow_eof = self.a.create_label();
                let eof_ok = self.a.create_label();
                let slow_first = self.a.create_label();
                let slow_more = self.a.create_label();
                let done = self.a.create_label();

                // 1 bounds check + 2 parallel byte loads -> 1-cycle critical path on `r_pos`!
                self.a.lea(self.t0, self.r_pos, 2);
                self.a.cmp_rr(self.t0, self.r_len);
                self.a.jcc(Cc::A, slow_eof);
                self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                self.a.movzx_rm8_sib(self.t1, self.r_hay, self.r_pos, 1, 1);
                self.a.cmp32_ri(self.t0, b' ' as i32);
                self.a.jcc(Cc::Ne, slow_first);
                self.a.add_ri(self.r_pos, 1);
                self.a.cmp32_ri(self.t1, 0x20);
                self.a.jcc(Cc::Be, slow_more);

                let entered_cold = !self.in_cold;
                if entered_cold {
                    self.a.enter_cold();
                    self.in_cold = true;
                } else {
                    self.a.jmp(done);
                }
                // `len - pos < 2` (0 or 1 byte remaining)
                self.a.bind_label(slow_eof);
                self.a.cmp_rr(self.r_pos, self.r_len);
                self.a.jcc(Cc::Ae, fail);
                self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                self.a.cmp32_ri(self.t0, b' ' as i32);
                self.a.jcc(Cc::E, eof_ok);
                self.a.sub32_ri(self.t0, 9);
                self.a.cmp32_ri(self.t0, 4);
                self.a.jcc(Cc::A, fail);
                self.a.bind_label(eof_ok);
                self.a.add_ri(self.r_pos, 1);
                self.a.jmp(done);

                // First byte wasn't `' '` -> must be `\t..\r` (9..=13)
                self.a.bind_label(slow_first);
                self.a.sub32_ri(self.t0, 9);
                self.a.cmp32_ri(self.t0, 4);
                self.a.jcc(Cc::A, fail);
                self.a.add_ri(self.r_pos, 1);
                let ws_lp = self.a.create_label();
                self.a.bind_label(ws_lp);
                self.a.cmp_rr(self.r_pos, self.r_len);
                self.a.jcc(Cc::Ae, done);
                self.a.movzx_rm8_sib(self.t1, self.r_hay, self.r_pos, 1, 0);
                self.a.bind_label(slow_more);
                let ws_ok = self.a.create_label();
                self.a.cmp32_ri(self.t1, b' ' as i32);
                self.a.jcc(Cc::E, ws_ok);
                self.a.sub32_ri(self.t1, 9);
                self.a.cmp32_ri(self.t1, 4);
                self.a.jcc(Cc::A, done);
                self.a.bind_label(ws_ok);
                self.a.add_ri(self.r_pos, 1);
                self.a.jmp(ws_lp);
                if entered_cold {
                    self.in_cold = false;
                    self.a.leave_cold();
                }

                self.a.bind_label(done);
                return;
            }
            self.emit_repeat_class_possessive(AsciiSet::SPACE, min, max, fail);
        }

        /// Emit possessive class repeat `set{min, max}` advancing `r_pos`.
        fn emit_repeat_class_possessive(&mut self, set: AsciiSet, min: u32, max: u32, fail: Label) {
            if min == 0 && max == u32::MAX {
                self.emit_scan_class_while(self.r_pos, self.r_len, set);
                return;
            }
            // Compute `min_end` check or `limit`
            if max == u32::MAX {
                // Fast path: match `min` bytes or record start = pos, scan to `r_len`, verify `pos - start >= min`
                if min == 1 {
                    self.a.cmp_rr(self.r_pos, self.r_len);
                    self.a.jcc(Cc::Ae, fail);
                    self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                    self.emit_test_set_byte(self.t0, set, fail, false);
                    self.a.add_ri(self.r_pos, 1);
                    self.emit_scan_class_while(self.r_pos, self.r_len, set);
                } else {
                    // Save `min_end = pos + min` in `t1` (preserved across `emit_scan_class_while(..., r_len)`?
                    // NO! `emit_scan_class_while` clobbers `t1` in scalar tail! So match `min` bytes upfront!)
                    self.emit_match_exact_class(set, min, fail);
                    self.emit_scan_class_while(self.r_pos, self.r_len, set);
                }
            } else {
                // Bounded `max != u32::MAX`: match `min` bytes upfront, then scan up to `rem = max - min`!
                if min > 0 {
                    self.emit_match_exact_class(set, min, fail);
                }
                let rem = max - min;
                if rem > 0 {
                    // limit = min(r_len, r_pos + rem) in `t1`
                    self.a.mov_r_imm64(self.t1, rem as u64);
                    self.a.add_rr(self.t1, self.r_pos);
                    self.a.cmp_rr(self.t1, self.r_len);
                    self.a.cmovcc(Cc::A, self.t1, self.r_len);
                    self.emit_scan_class_while(self.r_pos, self.t1, set);
                }
            }
        }

        /// Match exactly `count` bytes in `set`, advancing `r_pos` by `count` (jumps to `fail` on miss).
        fn emit_match_exact_class(&mut self, set: AsciiSet, count: u32, fail: Label) {
            if count == 0 {
                return;
            }
            self.a.mov_r_imm64(self.t0, count as u64);
            self.a.add_rr(self.t0, self.r_pos);
            self.a.cmp_rr(self.t0, self.r_len);
            self.a.jcc(Cc::A, fail);

            if count <= 6 {
                for k in 0..count {
                    self.a
                        .movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, k as i32);
                    self.emit_test_set_byte(self.t0, set, fail, false);
                }
                self.a.add_ri(self.r_pos, count as i32);
            } else {
                // Loop `count` times using `t3` as counter (`t3` is NOT clobbered by `emit_test_set_byte`!)
                // Wait: advance `r_pos` inside loop? Careful: in NFA mode `r_pos` is restored on fail anyway;
                // in Leaf mode failure returns 0 immediately! So advancing `r_pos` directly is 100% safe!
                self.a.mov_r_imm32(self.t3, count);
                let lp = self.a.create_label();
                self.a.bind_label(lp);
                self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                self.emit_test_set_byte(self.t0, set, fail, false);
                self.a.add_ri(self.r_pos, 1);
                self.a.sub32_ri(self.t3, 1);
                self.a.jcc(Cc::Ne, lp);
            }
        }

        /// Write `val_reg` (32-bit `i32`) into `caps_out[slot_idx]` (with 8-byte undo log in NFA mode).
        /// Preserves `val_reg`, `t0`, `t1` (clobbers `t2`, `t3`).
        fn emit_write_cap_slot(&mut self, slot_idx: usize, val_reg: Reg) {
            debug_assert!(val_reg != self.t2 && val_reg != self.t3);
            let disp = (slot_idx * 4) as i32;
            if self.is_leaf {
                self.a.mov_mr32(self.r_caps, disp, val_reg);
                return;
            }
            let done = self.a.create_label();
            self.a.mov_rm32(self.t2, self.r_caps, disp); // zero-extended old u32
            self.a.cmp32_rr(self.t2, val_reg);
            self.a.jcc(Cc::E, done);
            self.a.mov_mr32(self.r_caps, disp, val_reg);
            // Only record undo if `bt_ptr != [rsp + OFF_BT_BASE]`
            self.a.cmp_rm64(Reg::Rbx, Reg::Rsp, OFF_BT_BASE);
            self.a.jcc(Cc::E, done);
            // Overflow check: `rbx + 64 >= rbp`
            self.a.lea(self.t3, Reg::Rbx, 64);
            self.a.cmp_rr(self.t3, Reg::Rbp);
            self.a.jcc(Cc::Ae, self.return_overflow_lbl);
            // Pack `(slot_idx << 32) | old_u32` (bit 63 == 0 => Capture Undo!)
            self.a.mov_r_imm64(self.t3, (slot_idx as u64) << 32);
            self.a.or_rr(self.t3, self.t2);
            self.a.sub_ri(Reg::Rbp, 8);
            self.a.mov_mr64(Reg::Rbp, 0, self.t3);
            self.a.bind_label(done);
        }

        /// Push a 24-byte Loop Undo record for `loops[slot]` onto undo stack (if `bt_ptr != bt_base`).
        /// Clobbers `t2`, `t3`.
        fn emit_record_loop_undo(&mut self, slot: u16) {
            debug_assert!(!self.is_leaf);
            let done = self.a.create_label();
            self.a.cmp_rm64(Reg::Rbx, Reg::Rsp, OFF_BT_BASE);
            self.a.jcc(Cc::E, done);
            self.a.lea(self.t3, Reg::Rbx, 64);
            self.a.cmp_rr(self.t3, Reg::Rbp);
            self.a.jcc(Cc::Ae, self.return_overflow_lbl);
            let loff = OFF_LOOPS + (slot as i32) * 16;
            self.a.sub_ri(Reg::Rbp, 24);
            self.a.mov_rm64(self.t2, Reg::Rsp, loff); // old_count
            self.a.mov_mr64(Reg::Rbp, 8, self.t2);
            self.a.mov_rm64(self.t2, Reg::Rsp, loff + 8); // old_start_pos
            self.a.mov_mr64(Reg::Rbp, 16, self.t2);
            self.a
                .mov_r_imm64(self.t3, (1u64 << 63) | (slot as u64));
            self.a.mov_mr64(Reg::Rbp, 0, self.t3);
            self.a.bind_label(done);
        }

        /// Push a 4-word `Jump` backtrack frame `[alt_rip, pos, undo_ptr, common_jump_stub]`.
        /// Clobbers `t0`.
        fn emit_push_bt_jump(&mut self, alt_lbl: Label) {
            debug_assert!(!self.is_leaf);
            self.a.lea(self.t0, Reg::Rbx, 64);
            self.a.cmp_rr(self.t0, Reg::Rbp);
            self.a.jcc(Cc::Ae, self.return_overflow_lbl);
            self.a.lea_rip_label(self.t0, alt_lbl);
            self.a.mov_mr64(Reg::Rbx, 0, self.t0);
            self.a.mov_mr64(Reg::Rbx, 8, self.r_pos);
            self.a.mov_mr64(Reg::Rbx, 16, Reg::Rbp);
            self.a.lea_rip_label(self.t0, self.common_jump_stub);
            self.a.mov_mr64(Reg::Rbx, 24, self.t0);
            self.a.add_ri(Reg::Rbx, 32);
        }

        /// Emit inline prefix-free `!ic` `LiteralAlt` (for `<= 8` branches all `len <= 8`).
        /// On match, advances `r_pos` by matched length; on miss jumps to `fail`.
        fn emit_inline_lit_alt(&mut self, alt_idx: u16, fail: Label) {
            let alt = &self.re.ascii_literal_alts[alt_idx as usize];
            let lits = &self.re.ascii_literals;
            let done = self.a.create_label();
            let short_tail = self.a.create_label();

            // Fast 8-byte word path when `pos + 8 <= len` (1 load for ALL branches!)
            self.a.lea(self.t0, self.r_pos, 8);
            self.a.cmp_rr(self.t0, self.r_len);
            self.a.jcc(Cc::A, short_tail);

            self.a.mov_rm64_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
            for &(mask, val, blen) in &alt.fast_u64 {
                let next_br = self.a.create_label();
                if blen == 4 {
                    self.a.cmp32_ri(self.t0, val as u32 as i32);
                } else if blen <= 3 {
                    self.a.mov32_rr(self.t1, self.t0);
                    self.a.and32_ri(self.t1, mask as u32 as i32);
                    self.a.cmp32_ri(self.t1, val as u32 as i32);
                } else {
                    self.a.mov_r_imm64(self.t1, mask);
                    self.a.and_rr(self.t1, self.t0);
                    self.a.mov_r_imm64(self.t2, val);
                    self.a.cmp_rr(self.t1, self.t2);
                }
                self.a.jcc(Cc::Ne, next_br);
                self.a.add_ri(self.r_pos, blen as i32);
                self.a.jmp(done);
                self.a.bind_label(next_br);
            }
            self.a.jmp(fail);

            // Short tail path (`len - pos < 8`) in cold section so hot path stays compact!
            self.a.enter_cold();
            self.a.bind_label(short_tail);
            for &(off, llen) in &alt.branches {
                let next_br = self.a.create_label();
                let l = llen as usize;
                self.a.lea(self.t0, self.r_pos, l as i32);
                self.a.cmp_rr(self.t0, self.r_len);
                self.a.jcc(Cc::A, next_br);
                let sl = &lits[off as usize..off as usize + l];
                for (k, &b) in sl.iter().enumerate() {
                    self.a
                        .movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, k as i32);
                    self.a.cmp32_ri(self.t0, b as i32);
                    self.a.jcc(Cc::Ne, next_br);
                }
                self.a.add_ri(self.r_pos, l as i32);
                self.a.jmp(done);
                self.a.bind_label(next_br);
            }
            self.a.jmp(fail);
            self.a.leave_cold();

            self.a.bind_label(done);
        }

        /// Emit `Backref { group, ic }`: matches previously captured `group` (1-indexed).
        fn emit_backref(&mut self, group: u16, ic: bool, fail: Label) {
            let slot = 2 + ((group - 1) as usize) * 2;
            let done = self.a.create_label();
            let lp = self.a.create_label();
            // Load `cs = caps[slot]` (i32); if `< 0` (unmatched), match empty!
            self.a.mov_rm32(self.t0, self.r_caps, (slot * 4) as i32);
            self.a.test32_rr(self.t0, self.t0);
            self.a.jcc(Cc::S, done);
            // Load `ce = caps[slot + 1]`; if `< 0` (unfinished self-referencing capture like `/(a\1)/`),
            // ECMA-262 treats the capture as `undefined` -> match empty string!
            self.a.mov_rm32(self.t1, self.r_caps, ((slot + 1) * 4) as i32);
            self.a.test32_rr(self.t1, self.t1);
            self.a.jcc(Cc::S, done);
            self.a.sub32_rr(self.t1, self.t0); // t1 = blen = ce - cs
            self.a.jcc(Cc::Le, done);
            // Bounds check: `pos + blen <= len`
            self.a.lea_sib(self.t2, self.r_pos, self.t1, 1, 0);
            self.a.cmp_rr(self.t2, self.r_len);
            self.a.jcc(Cc::A, fail);
            // Loop while `t1 > 0`: compare `hay[pos]` vs `hay[t0]`
            self.a.bind_label(lp);
            self.a.movzx_rm8_sib(self.t2, self.r_hay, self.r_pos, 1, 0);
            self.a.movzx_rm8_sib(self.t3, self.r_hay, self.t0, 1, 0);
            if !ic {
                self.a.cmp32_rr(self.t2, self.t3);
                self.a.jcc(Cc::Ne, fail);
            } else {
                let byte_ok = self.a.create_label();
                self.a.cmp32_rr(self.t2, self.t3);
                self.a.jcc(Cc::E, byte_ok);
                // Different bytes: equal under ASCII case-folding iff `(a|0x20)==(b|0x20) && (a|0x20) in 'a'..='z'`
                // Use `t2` and `t3` directly! Wait: we need `0x20` without clobbering `t0`/`t1`!
                // Check: `(a ^ b) == 0x20` AND `(a | 0x20)` in `'a'..='z'` -> ZERO extra register!!
                // WAIT A SECOND! VERIFY THAT!
                // If `a != b`: `a.to_ascii_lowercase() == b.to_ascii_lowercase()` IFF:
                // 1) `(a ^ b) == 0x20` (they differ ONLY in bit 5!)
                // 2) `(a | 0x20)` is in `'a'..='z'` (i.e. `(a | 0x20) - 'a' < 26`)!
                // Wait: we don't even need `or 0x20` to test #2!
                // If `(a ^ b) == 0x20`, then `min(a, b)` is the uppercase one (bit 5 == 0) and `max(a, b)` is lowercase (bit 5 == 1)!
                // So `(a & !0x20)` is `'A'..='Z'` IFF `((a & 0xDF) - b'A') < 26`!
                // And `and32_ri(t2, !0x20)` IS an immediate instruction in `kodra-x64` (`and32_ri`)!!
                self.a.xor32_rr(self.t3, self.t2); // t3 = a ^ b
                self.a.cmp32_ri(self.t3, 0x20);
                self.a.jcc(Cc::Ne, fail);
                self.a.and32_ri(self.t2, !0x20i32); // t2 = a & 0xDF
                self.a.sub32_ri(self.t2, b'A' as i32);
                self.a.cmp32_ri(self.t2, 26);
                self.a.jcc(Cc::Ae, fail);
                self.a.bind_label(byte_ok);
            }
            self.a.add_ri(self.r_pos, 1);
            self.a.add_ri(self.t0, 1);
            self.a.sub32_ri(self.t1, 1);
            self.a.jcc(Cc::Ne, lp);
            self.a.bind_label(done);
        }

        /// Emit `WordBoundary(neg)` using 5-instruction branchless `AsciiSet::WORD` tests.
        fn emit_word_boundary(&mut self, neg: bool, fail: Label) {
            // t3 = prev_w (0 or 1)
            self.a.mov_r_imm32(self.t3, 0);
            let prev_done = self.a.create_label();
            self.a.test_rr(self.r_pos, self.r_pos);
            self.a.jcc(Cc::E, prev_done);
            self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, -1);
            self.emit_test_set_byte(self.t0, AsciiSet::WORD, prev_done, false);
            self.a.mov_r_imm32(self.t3, 1);
            self.a.bind_label(prev_done);

            // t0 = next_w (0 or 1)
            let next_is_word = self.a.create_label();
            let next_done = self.a.create_label();
            self.a.cmp_rr(self.r_pos, self.r_len);
            self.a.jcc(Cc::Ae, next_done); // if EOF, leave next_w = 0 (we'll set below)
            self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
            self.emit_test_set_byte(self.t0, AsciiSet::WORD, next_is_word, true);
            self.a.jmp(next_done);

            self.a.bind_label(next_is_word);
            self.a.xor32_ri(self.t3, 1); // t3 = prev_w ^ 1
            self.a.bind_label(next_done);
            // Now t3 == (prev_w != next_w) as u32!
            self.a.test32_rr(self.t3, self.t3);
            self.a.jcc(if neg { Cc::Ne } else { Cc::E }, fail);
        }

        // ---- Main instruction emitter ----

        fn emit_inst(&mut self, pc: usize, inst: AsciiInst) {
            let fail = self.cur_fail_lbl();
            let match_lbl = self.cur_match_lbl();
            match inst {
                AsciiInst::Byte(b) => {
                    self.a.cmp_rr(self.r_pos, self.r_len);
                    self.a.jcc(Cc::Ae, fail);
                    self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                    self.a.cmp32_ri(self.t0, b as i32);
                    self.a.jcc(Cc::Ne, fail);
                    self.a.add_ri(self.r_pos, 1);
                }
                AsciiInst::ByteIcase(lb) => {
                    self.a.cmp_rr(self.r_pos, self.r_len);
                    self.a.jcc(Cc::Ae, fail);
                    self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                    self.a.mov_r_imm32(self.t1, 0x20);
                    self.a.or32_rr(self.t0, self.t1);
                    self.a.cmp32_ri(self.t0, lb as i32);
                    self.a.jcc(Cc::Ne, fail);
                    self.a.add_ri(self.r_pos, 1);
                }
                AsciiInst::Literal { off, len } => {
                    if len > 64 {
                        self.emit_match_literal_long(off, len, false, fail);
                    } else {
                        self.emit_match_literal(off, len, false, fail);
                    }
                }
                AsciiInst::LiteralIcase { off, len } => {
                    if len > 64 {
                        self.emit_match_literal_long(off, len, true, fail);
                    } else {
                        self.emit_match_literal(off, len, true, fail);
                    }
                }
                AsciiInst::FixedTemplate { off, len } => {
                    self.a.lea(self.t0, self.r_pos, len as i32);
                    self.a.cmp_rr(self.t0, self.r_len);
                    self.a.jcc(Cc::A, fail);
                    self.emit_check_template_at(off, len, 0, fail);
                    self.a.add_ri(self.r_pos, len as i32);
                }
                AsciiInst::SwarTemplate {
                    blk_off,
                    blk_len,
                    byte_len,
                } => {
                    self.emit_check_swar_template(blk_off, blk_len, byte_len, fail);
                    self.a.add_ri(self.r_pos, byte_len as i32);
                }
                AsciiInst::CapSwarTemplate {
                    cap,
                    blk_off,
                    blk_len,
                    byte_len,
                } => {
                    self.emit_check_swar_template(blk_off, blk_len, byte_len, fail);
                    let s0 = 2 + (cap as usize) * 2;
                    self.a.mov_mr32(self.r_caps, (s0 * 4) as i32, self.r_pos);
                    self.a.add_ri(self.r_pos, byte_len as i32);
                    self.a
                        .mov_mr32(self.r_caps, ((s0 + 1) * 4) as i32, self.r_pos);
                }
                AsciiInst::LiteralThenDigits { off, len, min } => {
                    if len > 64 {
                        self.emit_match_literal_long(off, len, false, fail);
                    } else {
                        self.emit_match_literal(off, len, false, fail);
                    }
                    self.emit_repeat_class_possessive(AsciiSet::DIGITS, min, u32::MAX, fail);
                }
                AsciiInst::CapLiteralThenDigits { cap, off, len, min } => {
                    let s0 = 2 + (cap as usize) * 2;
                    self.a.mov_mr32(self.r_caps, (s0 * 4) as i32, self.r_pos);
                    if len > 64 {
                        self.emit_match_literal_long(off, len, false, fail);
                    } else {
                        self.emit_match_literal(off, len, false, fail);
                    }
                    self.emit_repeat_class_possessive(AsciiSet::DIGITS, min, u32::MAX, fail);
                    self.a
                        .mov_mr32(self.r_caps, ((s0 + 1) * 4) as i32, self.r_pos);
                }
                AsciiInst::ByteThenClassPossessive { byte, cid, min } => {
                    self.a.cmp_rr(self.r_pos, self.r_len);
                    self.a.jcc(Cc::Ae, fail);
                    self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                    self.a.cmp32_ri(self.t0, byte as i32);
                    self.a.jcc(Cc::Ne, fail);
                    self.a.add_ri(self.r_pos, 1);
                    let set = self.re.ascii_classes[cid as usize];
                    self.emit_repeat_class_possessive(set, min, u32::MAX, fail);
                }
                AsciiInst::CapByteThenClassPossessive {
                    cap,
                    byte,
                    cid,
                    min,
                } => {
                    self.a.cmp_rr(self.r_pos, self.r_len);
                    self.a.jcc(Cc::Ae, fail);
                    self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                    self.a.cmp32_ri(self.t0, byte as i32);
                    self.a.jcc(Cc::Ne, fail);
                    let s0 = 2 + (cap as usize) * 2;
                    self.a.mov_mr32(self.r_caps, (s0 * 4) as i32, self.r_pos);
                    self.a.add_ri(self.r_pos, 1);
                    let set = self.re.ascii_classes[cid as usize];
                    if min == 1 {
                        // Scan directly with SIMD (skipping separate byte-0 pre-check!), then verify
                        // `pos > cap_start + 1` in 2 instructions using the already-stored `cap_start`!
                        self.emit_scan_class_while(self.r_pos, self.r_len, set);
                        self.a.lea(self.t0, self.r_pos, -1);
                        self.a.cmp_rm32(self.t0, self.r_caps, (s0 * 4) as i32);
                        self.a.jcc(Cc::Be, fail);
                    } else {
                        self.emit_repeat_class_possessive(set, min, u32::MAX, fail);
                    }
                    self.a
                        .mov_mr32(self.r_caps, ((s0 + 1) * 4) as i32, self.r_pos);
                }
                AsciiInst::OptCapByteThenClassPossessive {
                    cap,
                    byte,
                    cid,
                    min,
                } => {
                    let s0 = 2 + (cap as usize) * 2;
                    let absent = self.a.create_label();
                    let done = self.a.create_label();
                    self.a.cmp_rr(self.r_pos, self.r_len);
                    self.a.jcc(Cc::Ae, absent);
                    self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                    self.a.cmp32_ri(self.t0, byte as i32);
                    self.a.jcc(Cc::Ne, absent);
                    self.a.mov_mr32(self.r_caps, (s0 * 4) as i32, self.r_pos);
                    self.a.add_ri(self.r_pos, 1);
                    let set = self.re.ascii_classes[cid as usize];
                    if min == 1 {
                        self.emit_scan_class_while(self.r_pos, self.r_len, set);
                        self.a.lea(self.t0, self.r_pos, -1);
                        self.a.cmp_rm32(self.t0, self.r_caps, (s0 * 4) as i32);
                        self.a.jcc(Cc::Be, fail);
                    } else {
                        self.emit_repeat_class_possessive(set, min, u32::MAX, fail);
                    }
                    self.a
                        .mov_mr32(self.r_caps, ((s0 + 1) * 4) as i32, self.r_pos);
                    self.a.jmp(done);
                    self.a.bind_label(absent);
                    // Explicitly clear optional capture slot so `all_caps_written` stays 100% sound!
                    self.a.mov_mi32(self.r_caps, (s0 * 4) as i32, -1);
                    self.a.mov_mi32(self.r_caps, ((s0 + 1) * 4) as i32, -1);
                    self.a.bind_label(done);
                }
                AsciiInst::RepeatSpaceThenLiteral { min, off, len } => {
                    let l = len as usize;
                    let slice = &self.re.ascii_literals[off as usize..off as usize + l];
                    if min == 1 && l >= 1 && l <= 63 && slice[0] > 0x20 && !self.in_cold {
                        // Fused single-space + non-whitespace literal fast path (e.g. `" \""` in
                        // 1 u16 load, `" HTTP/2\""` in 1 u64 load, `" uid="` in 2 u32 loads!).
                        // Since `slice[0] > 0x20` is guaranteed non-whitespace, matching `' ' + lit`
                        // is mathematically identical to `\s+` + `lit`!
                        let total = l + 1;
                        let slow_ws_lit = self.a.create_label();
                        let done = self.a.create_label();
                        self.a.lea(self.t0, self.r_pos, total as i32);
                        self.a.cmp_rr(self.t0, self.r_len);
                        self.a.jcc(Cc::A, fail);

                        let mut fused = [0u8; 64];
                        fused[0] = b' ';
                        fused[1..total].copy_from_slice(slice);
                        self.emit_match_slice_inline(&fused[..total], false, slow_ws_lit);
                        self.a.add_ri(self.r_pos, total as i32);

                        self.a.enter_cold();
                        self.in_cold = true;
                        self.a.bind_label(slow_ws_lit);
                        self.emit_skip_space_possessive(1, u32::MAX, fail);
                        self.emit_match_literal(off, len, false, fail);
                        self.a.jmp(done);
                        self.in_cold = false;
                        self.a.leave_cold();

                        self.a.bind_label(done);
                    } else {
                        self.emit_skip_space_possessive(min, u32::MAX, fail);
                        if len > 64 {
                            self.emit_match_literal_long(off, len, false, fail);
                        } else {
                            self.emit_match_literal(off, len, false, fail);
                        }
                    }
                }
                AsciiInst::CapLiteralAlt { cap, alt_idx } => {
                    let s0 = 2 + (cap as usize) * 2;
                    self.a.mov_mr32(self.r_caps, (s0 * 4) as i32, self.r_pos);
                    let alt = &self.re.ascii_literal_alts[alt_idx as usize];
                    if can_inline_lit_alt(alt) {
                        self.emit_inline_lit_alt(alt_idx, fail);
                    } else {
                        self.emit_helper_lit_alt(pc, alt_idx, fail);
                    }
                    self.a
                        .mov_mr32(self.r_caps, ((s0 + 1) * 4) as i32, self.r_pos);
                }
                AsciiInst::CapRepeatDigitExact { cap, count } => {
                    let s0 = 2 + (cap as usize) * 2;
                    self.a.mov_mr32(self.r_caps, (s0 * 4) as i32, self.r_pos);
                    self.emit_match_exact_class(AsciiSet::DIGITS, count, fail);
                    self.a
                        .mov_mr32(self.r_caps, ((s0 + 1) * 4) as i32, self.r_pos);
                }
                AsciiInst::CapRepeatDigitPossessive { cap, min, max } => {
                    let s0 = 2 + (cap as usize) * 2;
                    self.a.mov_mr32(self.r_caps, (s0 * 4) as i32, self.r_pos);
                    self.emit_repeat_class_possessive(AsciiSet::DIGITS, min, max, fail);
                    self.a
                        .mov_mr32(self.r_caps, ((s0 + 1) * 4) as i32, self.r_pos);
                }
                AsciiInst::CapRepeatDigitDelimited { cap, parts, delim } => {
                    let s0 = 2 + (cap as usize) * 2;
                    self.a.mov_mr32(self.r_caps, (s0 * 4) as i32, self.r_pos);
                    if self.has_ssse3 && (2..=8).contains(&parts) && !delim.is_ascii_digit() {
                        // Single-load 16-byte SSE2/SSSE3 + branchless bitmask IPv4/delimited-digit
                        // parser: classifies all 16 bytes into `digit_mask` & `delim_mask` in 1 load,
                        // strips lowest `parts - 1` non-digit bits (`m = t0 ^ t1`), verifies ALL
                        // delimiters (`(delim & m) == m`) and ALL non-empty parts (`((2*m+1) & t0) == 0`),
                        // and advances `r_pos += tzcnt(t1)` with ZERO unpredictable branches!
                        let dd_off = self.pool.intern_digit_delim_consts(delim);
                        let cold_scalar = self.a.create_label();
                        let fast_done = self.a.create_label();

                        self.a.lea(self.t0, self.r_pos, 16);
                        self.a.cmp_rr(self.t0, self.r_len);
                        self.a.jcc(Cc::A, cold_scalar);

                        self.a.mov_r_imm64(self.t2, self.const_addr(dd_off));
                        self.a.movdqu_xmm_sib(Xmm::Xmm0, self.r_hay, self.r_pos, 1, 0);
                        // Start critical path (`digit_mask`) FIRST so `pmovmskb` finishes earlier!
                        self.a.movdqu_xmm_m(Xmm::Xmm2, self.t2, 16); // [0xF0; 16]
                        self.a.pand_xmm(Xmm::Xmm2, Xmm::Xmm0);
                        self.a.movdqu_xmm_m(Xmm::Xmm3, self.t2, 0); // [0x30; 16]
                        self.a.pcmpeqb(Xmm::Xmm2, Xmm::Xmm3);
                        self.a.movdqu_xmm_m(Xmm::Xmm3, self.t2, 32); // [0x0F; 16]
                        self.a.pand_xmm(Xmm::Xmm3, Xmm::Xmm0);
                        self.a.movdqu_xmm_m(Xmm::Xmm1, self.t2, 48); // ok_lo_lut
                        self.a.pshufb(Xmm::Xmm1, Xmm::Xmm3);
                        self.a.pand_xmm(Xmm::Xmm1, Xmm::Xmm2);
                        self.a.pmovmskb(self.t0, Xmm::Xmm1);
                        // t3 = delim_mask (16 bits, overlaps in parallel with GPR bit clearing!)
                        self.a.movdqu_xmm_m(Xmm::Xmm4, self.t2, 64); // [delim; 16]
                        self.a.pcmpeqb(Xmm::Xmm4, Xmm::Xmm0);
                        self.a.pmovmskb(self.t3, Xmm::Xmm4);
                        // t0 = (!digit_mask & 0xFFFF) | 0x10000 (bit 16 = sentinel)
                        self.a.xor32_ri(self.t0, 0x1_FFFF);

                        // CRITICAL-PATH BREAKER: `end_mask = t0 ^ t3` has 1s at bytes that are
                        // NEITHER digit NOR `delim`! Its lowest set bit `L = tzcnt(end_mask)` IS
                        // the exact total length — ready 5 cycles EARLIER (zero serial bit-clear
                        // chain on `r_pos`!) while delimiter-count & non-empty validation run in
                        // parallel off the critical path!
                        self.a.mov32_rr(self.t1, self.t0);
                        self.a.xor32_rr(self.t1, self.t3); // end_mask = t0 ^ delim_mask
                        self.a.cmp32_ri(self.t1, 0x1_0000);
                        self.a.jcc(Cc::Be, cold_scalar); // extends past byte 15 -> cold scalar

                        // prefix_mask = (1 << L) - 1 = ((end_mask - 1) ^ end_mask) >> 1
                        self.a.lea(self.t2, self.t1, -1);
                        self.a.xor32_rr(self.t2, self.t1);
                        self.a.shr_ri(self.t2, 1);
                        self.a.and32_rr(self.t3, self.t2); // t3 = dots = delim_mask & prefix_mask

                        // Start `tzcnt(end_mask)` IMMEDIATELY so `L` is ready ASAP!
                        self.a.tzcnt_r32_r32(self.t1, self.t1);

                        // Compute empty-part violation mask `((dots << 1) | 1) & t0` into `t0`
                        // BEFORE checking `popcount(dots)` so `>= parts` dots (e.g. `"1.2.3.4. "`)
                        // cleanly falls back to `cold_scalar` instead of falsely failing!
                        self.a.lea_sib(self.t2, self.t3, self.t3, 1, 1);
                        self.a.and32_rr(self.t0, self.t2);

                        // Verify `popcount(dots) == parts - 1` (off the `tzcnt` critical path!):
                        // Clear `parts - 2` bits -> must stay non-zero (else `< parts - 1` dots -> fail);
                        // Clear 1 more bit -> must become zero (else `>= parts` dots -> cold_scalar!).
                        for _ in 0..(parts - 2) {
                            self.a.lea(self.t2, self.t3, -1);
                            self.a.and32_rr(self.t3, self.t2);
                        }
                        self.a.test32_rr(self.t3, self.t3);
                        self.a.jcc(Cc::E, fail);
                        self.a.lea(self.t2, self.t3, -1);
                        self.a.and32_rr(self.t3, self.t2);
                        self.a.jcc(Cc::Ne, cold_scalar);

                        // Now `popcount(dots) == parts - 1`: verify ALL `parts` digit runs non-empty!
                        self.a.test32_rr(self.t0, self.t0);
                        self.a.jcc(Cc::Ne, fail);

                        // Advance `r_pos += L` (speculated immediately after `tzcnt`!)
                        self.a.add_rr(self.r_pos, self.t1);

                        let entered_cold = !self.in_cold;
                        if entered_cold {
                            self.a.enter_cold();
                            self.in_cold = true;
                        } else {
                            self.a.jmp(fast_done);
                        }
                        self.a.bind_label(cold_scalar);
                        for p_idx in 0..parts {
                            let has_delim = p_idx + 1 < parts;
                            self.emit_repeat_class_possessive(
                                AsciiSet::DIGITS,
                                1,
                                u32::MAX,
                                fail,
                            );
                            if has_delim {
                                self.a.cmp_rr(self.r_pos, self.r_len);
                                self.a.jcc(Cc::Ae, fail);
                                self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                                self.a.cmp32_ri(self.t0, delim as i32);
                                self.a.jcc(Cc::Ne, fail);
                                self.a.add_ri(self.r_pos, 1);
                            }
                        }
                        self.a.jmp(fast_done);
                        if entered_cold {
                            self.in_cold = false;
                            self.a.leave_cold();
                        }
                        self.a.bind_label(fast_done);
                    } else {
                        for p_idx in 0..parts {
                            let has_delim = p_idx + 1 < parts;
                            self.emit_repeat_class_possessive(
                                AsciiSet::DIGITS,
                                1,
                                u32::MAX,
                                fail,
                            );
                            if has_delim {
                                self.a.cmp_rr(self.r_pos, self.r_len);
                                self.a.jcc(Cc::Ae, fail);
                                self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                                self.a.cmp32_ri(self.t0, delim as i32);
                                self.a.jcc(Cc::Ne, fail);
                                self.a.add_ri(self.r_pos, 1);
                            }
                        }
                    }
                    self.a
                        .mov_mr32(self.r_caps, ((s0 + 1) * 4) as i32, self.r_pos);
                }
                AsciiInst::CapDigitsThenLiteral { cap, min, off, len } => {
                    let s0 = 2 + (cap as usize) * 2;
                    self.a.mov_mr32(self.r_caps, (s0 * 4) as i32, self.r_pos);
                    self.emit_repeat_class_possessive(AsciiSet::DIGITS, min, u32::MAX, fail);
                    self.a
                        .mov_mr32(self.r_caps, ((s0 + 1) * 4) as i32, self.r_pos);
                    if len > 64 {
                        self.emit_match_literal_long(off, len, false, fail);
                    } else {
                        self.emit_match_literal(off, len, false, fail);
                    }
                }
                AsciiInst::MatchAtEnd => {
                    self.a.cmp_rr(self.r_pos, self.r_len);
                    self.a.jcc(Cc::Ne, fail);
                    self.a.jmp(match_lbl);
                }
                AsciiInst::AnyByte => {
                    self.a.cmp_rr(self.r_pos, self.r_len);
                    self.a.jcc(Cc::Ae, fail);
                    self.a.add_ri(self.r_pos, 1);
                }
                AsciiInst::DotNoNl => {
                    self.a.cmp_rr(self.r_pos, self.r_len);
                    self.a.jcc(Cc::Ae, fail);
                    self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                    self.a.cmp32_ri(self.t0, b'\n' as i32);
                    self.a.jcc(Cc::E, fail);
                    self.a.cmp32_ri(self.t0, b'\r' as i32);
                    self.a.jcc(Cc::E, fail);
                    self.a.add_ri(self.r_pos, 1);
                }
                AsciiInst::Class(cid) => {
                    let set = self.re.ascii_classes[cid as usize];
                    self.a.cmp_rr(self.r_pos, self.r_len);
                    self.a.jcc(Cc::Ae, fail);
                    self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                    self.emit_test_set_byte(self.t0, set, fail, false);
                    self.a.add_ri(self.r_pos, 1);
                }
                AsciiInst::Digit => {
                    self.a.cmp_rr(self.r_pos, self.r_len);
                    self.a.jcc(Cc::Ae, fail);
                    self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                    self.a.sub32_ri(self.t0, b'0' as i32);
                    self.a.cmp32_ri(self.t0, 9);
                    self.a.jcc(Cc::A, fail);
                    self.a.add_ri(self.r_pos, 1);
                }
                AsciiInst::Space => {
                    self.a.cmp_rr(self.r_pos, self.r_len);
                    self.a.jcc(Cc::Ae, fail);
                    self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                    self.emit_test_set_byte(self.t0, AsciiSet::SPACE, fail, false);
                    self.a.add_ri(self.r_pos, 1);
                }
                AsciiInst::Word => {
                    self.a.cmp_rr(self.r_pos, self.r_len);
                    self.a.jcc(Cc::Ae, fail);
                    self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                    self.emit_test_set_byte(self.t0, AsciiSet::WORD, fail, false);
                    self.a.add_ri(self.r_pos, 1);
                }
                AsciiInst::RepeatClassExact { cid, count } => {
                    let set = self.re.ascii_classes[cid as usize];
                    self.emit_match_exact_class(set, count, fail);
                }
                AsciiInst::RepeatDigitExact(count) => {
                    self.emit_match_exact_class(AsciiSet::DIGITS, count, fail);
                }
                AsciiInst::RepeatClassPossessive { cid, min, max } => {
                    let set = self.re.ascii_classes[cid as usize];
                    self.emit_repeat_class_possessive(set, min, max, fail);
                }
                AsciiInst::RepeatDigitPossessive { min, max } => {
                    self.emit_repeat_class_possessive(AsciiSet::DIGITS, min, max, fail);
                }
                AsciiInst::RepeatSpacePossessive { min, max } => {
                    self.emit_skip_space_possessive(min, max, fail);
                }
                AsciiInst::RepeatDigitUntilByte { min, byte } => {
                    self.emit_repeat_class_possessive(AsciiSet::DIGITS, min, u32::MAX, fail);
                    self.a.cmp_rr(self.r_pos, self.r_len);
                    self.a.jcc(Cc::Ae, fail);
                    self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                    self.a.cmp32_ri(self.t0, byte as i32);
                    self.a.jcc(Cc::Ne, fail);
                    self.a.add_ri(self.r_pos, 1);
                }
                AsciiInst::RepeatSpaceUntilByte { min, byte } => {
                    self.emit_skip_space_possessive(min, u32::MAX, fail);
                    self.a.cmp_rr(self.r_pos, self.r_len);
                    self.a.jcc(Cc::Ae, fail);
                    self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                    self.a.cmp32_ri(self.t0, byte as i32);
                    self.a.jcc(Cc::Ne, fail);
                    self.a.add_ri(self.r_pos, 1);
                }
                AsciiInst::RepeatClassUntilByte { cid, min, byte } => {
                    let set = self.re.ascii_classes[cid as usize];
                    self.emit_repeat_class_possessive(set, min, u32::MAX, fail);
                    self.a.cmp_rr(self.r_pos, self.r_len);
                    self.a.jcc(Cc::Ae, fail);
                    self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                    self.a.cmp32_ri(self.t0, byte as i32);
                    self.a.jcc(Cc::Ne, fail);
                    self.a.add_ri(self.r_pos, 1);
                }
                AsciiInst::RepeatClassGreedy { cid, min, max } => {
                    debug_assert!(!self.is_leaf);
                    let set = self.re.ascii_classes[cid as usize];
                    // Match `min` required bytes first!
                    if min > 0 {
                        self.emit_match_exact_class(set, min, fail);
                    }
                    // Save `min_pos = r_pos` in `Reg::Rdi` (free in NFA mode, untouched by scan!)
                    self.a.mov_rr(Reg::Rdi, self.r_pos);
                    let scan_rem = max.saturating_sub(min);
                    if scan_rem > 0 {
                        if max == u32::MAX {
                            self.emit_scan_class_while(self.r_pos, self.r_len, set);
                        } else {
                            self.a.mov_r_imm64(self.t1, scan_rem as u64);
                            self.a.add_rr(self.t1, self.r_pos);
                            self.a.cmp_rr(self.t1, self.r_len);
                            self.a.cmovcc(Cc::A, self.t1, self.r_len);
                            self.emit_scan_class_while(self.r_pos, self.t1, set);
                        }
                        // If `r_pos > min_pos` (`Reg::Rdi`), push RepeatGreedy backtrack frame!
                        let no_bt = self.a.create_label();
                        let greedy_stub = self.a.create_label();
                        let next_lbl = self.pc_labels[pc + 1];
                        self.a.cmp_rr(self.r_pos, Reg::Rdi);
                        self.a.jcc(Cc::Be, no_bt);

                        self.a.lea(self.t0, Reg::Rbx, 64);
                        self.a.cmp_rr(self.t0, Reg::Rbp);
                        self.a.jcc(Cc::Ae, self.return_overflow_lbl);
                        self.a.mov_mr64(Reg::Rbx, 0, Reg::Rdi); // min_pos
                        self.a.lea(self.t0, self.r_pos, -1);
                        self.a.mov_mr64(Reg::Rbx, 8, self.t0); // next_pos = p - 1
                        self.a.mov_mr64(Reg::Rbx, 16, Reg::Rbp); // saved_undo_ptr
                        self.a.lea_rip_label(self.t0, greedy_stub);
                        self.a.mov_mr64(Reg::Rbx, 24, self.t0);
                        self.a.add_ri(Reg::Rbx, 32);

                        // Cold resume stub: pop/decrement `next_pos` in-place!
                        self.a.enter_cold();
                        self.a.bind_label(greedy_stub);
                        self.a.mov_rm64(self.r_pos, Reg::Rbx, -8); // try_pos = next_pos
                        self.a.cmp_rm64(self.r_pos, Reg::Rbx, -16); // try_pos > min_pos?
                        let exhausted = self.a.create_label();
                        self.a.jcc(Cc::Be, exhausted);
                        self.a.lea(self.t0, self.r_pos, -1);
                        self.a.mov_mr64(Reg::Rbx, -8, self.t0);
                        self.a.add_ri(Reg::Rbx, 16); // keep frame header `[undo, greedy_stub]` intact!
                        self.a.jmp(next_lbl);
                        self.a.bind_label(exhausted);
                        self.a.sub_ri(Reg::Rbx, 16); // pop `[min_pos, next_pos]`
                        self.a.jmp(next_lbl);
                        self.a.leave_cold();

                        self.a.bind_label(no_bt);
                    }
                }
                AsciiInst::RepeatClassLazy {
                    cid,
                    min,
                    max,
                    stop_code,
                } => {
                    debug_assert!(!self.is_leaf);
                    let set = self.re.ascii_classes[cid as usize];
                    // Save original `start` in `Reg::Rdi` before matching `min`
                    self.a.mov_rr(Reg::Rdi, self.r_pos);
                    if min > 0 {
                        self.emit_match_exact_class(set, min, fail);
                    }
                    // Compute `rem_limit` in `Reg::Rsi` (untouched by scan!)
                    if max == u32::MAX {
                        self.a.mov_rr(Reg::Rsi, self.r_len);
                    } else {
                        self.a.mov_r_imm64(Reg::Rsi, max as u64);
                        self.a.add_rr(Reg::Rsi, Reg::Rdi);
                        self.a.cmp_rr(Reg::Rsi, self.r_len);
                        self.a.cmovcc(Cc::A, Reg::Rsi, self.r_len);
                    }
                    let has_stop = stop_code != u16::MAX;
                    let (stop_set, allow_eof) = if has_stop {
                        (
                            self.re.ascii_classes[(stop_code & 0x7FFF) as usize],
                            (stop_code & 0x8000) != 0,
                        )
                    } else {
                        (AsciiSet::EMPTY, true)
                    };
                    if has_stop {
                        // Scan forward while `b ∈ (set \ stop_set)` up to `rem_limit` (`Reg::Rsi`)!
                        self.emit_scan_class_while(self.r_pos, Reg::Rsi, set.diff(stop_set));
                        // Verify `can_match_here`
                        let at_eof = self.a.create_label();
                        let ok_here = self.a.create_label();
                        self.a.cmp_rr(self.r_pos, self.r_len);
                        self.a.jcc(Cc::Ae, at_eof);
                        self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                        self.emit_test_set_byte(self.t0, stop_set, fail, false);
                        self.a.jmp(ok_here);
                        self.a.bind_label(at_eof);
                        if !allow_eof {
                            self.a.jmp(fail);
                        }
                        self.a.bind_label(ok_here);
                    }

                    // If `r_pos < rem_limit && set.contains(hay[r_pos])`, push RepeatLazy frame!
                    let no_bt = self.a.create_label();
                    let lazy_stub = self.a.create_label();
                    let next_lbl = self.pc_labels[pc + 1];
                    self.a.cmp_rr(self.r_pos, Reg::Rsi);
                    self.a.jcc(Cc::Ae, no_bt);
                    self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                    self.emit_test_set_byte(self.t0, set, no_bt, false);

                    self.a.lea(self.t0, Reg::Rbx, 64);
                    self.a.cmp_rr(self.t0, Reg::Rbp);
                    self.a.jcc(Cc::Ae, self.return_overflow_lbl);
                    self.a.mov_mr64(Reg::Rbx, 0, Reg::Rsi); // rem_limit
                    self.a.mov_mr64(Reg::Rbx, 8, self.r_pos); // cur_pos
                    self.a.mov_mr64(Reg::Rbx, 16, Reg::Rbp); // saved_undo_ptr
                    self.a.lea_rip_label(self.t0, lazy_stub);
                    self.a.mov_mr64(Reg::Rbx, 24, self.t0);
                    self.a.add_ri(Reg::Rbx, 32);

                    // Cold resume stub for `RepeatClassLazy`
                    self.in_cold = true;
                    self.a.enter_cold();
                    self.a.bind_label(lazy_stub);
                    self.a.mov_rm64(Reg::Rsi, Reg::Rbx, -16); // rem_limit
                    self.a.mov_rm64(self.r_pos, Reg::Rbx, -8); // cur_pos
                    self.a.add_ri(self.r_pos, 1); // consume 1 byte in `set`
                    if has_stop {
                        self.emit_scan_class_while(self.r_pos, Reg::Rsi, set.diff(stop_set));
                        let stub_eof = self.a.create_label();
                        let stub_ok = self.a.create_label();
                        let stub_fail = self.a.create_label();
                        self.a.cmp_rr(self.r_pos, self.r_len);
                        self.a.jcc(Cc::Ae, stub_eof);
                        self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                        self.emit_test_set_byte(self.t0, stop_set, stub_fail, false);
                        self.a.jmp(stub_ok);
                        self.a.bind_label(stub_eof);
                        if !allow_eof {
                            self.a.jmp(stub_fail);
                        }
                        self.a.jmp(stub_ok);
                        self.a.bind_label(stub_fail);
                        self.a.sub_ri(Reg::Rbx, 16);
                        self.a.jmp(self.global_fail_lbl);
                        self.a.bind_label(stub_ok);
                    }
                    let stub_pop = self.a.create_label();
                    self.a.cmp_rr(self.r_pos, Reg::Rsi);
                    self.a.jcc(Cc::Ae, stub_pop);
                    self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                    self.emit_test_set_byte(self.t0, set, stub_pop, false);
                    // Re-arm in-place!
                    self.a.mov_mr64(Reg::Rbx, -8, self.r_pos);
                    self.a.add_ri(Reg::Rbx, 16);
                    self.a.jmp(next_lbl);
                    self.a.bind_label(stub_pop);
                    self.a.sub_ri(Reg::Rbx, 16);
                    self.a.jmp(next_lbl);
                    self.a.leave_cold();
                    self.in_cold = false;

                    self.a.bind_label(no_bt);
                }
                AsciiInst::RepeatClassLazyExt {
                    cid,
                    min,
                    max,
                    guard_idx,
                } => {
                    debug_assert!(!self.is_leaf);
                    let set = self.re.ascii_classes[cid as usize];
                    let guard = &self.re.ascii_lazy_guards[guard_idx as usize];
                    let arg_ptr = self.lazy_ext_ptrs[guard_idx as usize];
                    // Save original `start` in `Reg::Rdi`
                    self.a.mov_rr(Reg::Rdi, self.r_pos);
                    if min > 0 {
                        self.emit_match_exact_class(set, min, fail);
                    }
                    if let Some(fast_skip_set) = guard.fast_inline_skip_set(set) {
                        // Zero-wide-clause inline x86-64 fast scan: scans `fast_skip_set` via
                        // native SSE2/SSSE3/scalar loop and handles EOF, `stop_single`, and
                        // non-body exit with ZERO C-ABI calls! Invokes `jit_lazy_guard_skip`
                        // ONLY on rare `narrow_b0_union` candidate bytes.
                        let stop_single = guard.stop_single_set();
                        let narrow_b0 = guard.narrow_b0_set();
                        let allow_eof = guard.allow_eof;

                        // Compute `rem_limit` into `Reg::Rsi`
                        if max == u32::MAX {
                            self.a.mov_rr(Reg::Rsi, self.r_len);
                        } else {
                            self.a.mov_r_imm64(Reg::Rsi, max as u64);
                            self.a.add_rr(Reg::Rsi, Reg::Rdi);
                            self.a.cmp_rr(Reg::Rsi, self.r_len);
                            self.a.cmovcc(Cc::A, Reg::Rsi, self.r_len);
                        }
                        self.a.lea(self.t0, Reg::Rbx, 64);
                        self.a.cmp_rr(self.t0, Reg::Rbp);
                        self.a.jcc(Cc::Ae, self.return_overflow_lbl);
                        self.a.mov_mr64(Reg::Rbx, 0, Reg::Rsi); // stash `rem_limit` at `[rbx + 0]`

                        let no_bt = self.a.create_label();
                        let matched_with_b = self.a.create_label();
                        let matched_check_set = self.a.create_label();
                        let call_helper_cold = self.a.create_label();
                        let ext_stub = self.a.create_label();
                        let ext_matched_b = self.a.create_label();
                        let ext_check_set = self.a.create_label();
                        let ext_call_helper = self.a.create_label();
                        let ext_pop = self.a.create_label();
                        let ext_fail = self.a.create_label();
                        let next_lbl = self.pc_labels[pc + 1];

                        // Hot inline scan!
                        self.emit_scan_class_while(self.r_pos, Reg::Rsi, fast_skip_set);
                        self.a.cmp_rr(self.r_pos, self.r_len);
                        self.a.jcc(Cc::Ae, if allow_eof { no_bt } else { fail });
                        self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                        self.emit_test_set_byte(self.t0, stop_single, matched_with_b, true);
                        self.emit_test_set_byte(self.t0, narrow_b0, call_helper_cold, true);
                        self.a.jmp(fail);

                        self.a.bind_label(matched_with_b);
                        self.a.cmp_rr(self.r_pos, Reg::Rsi);
                        self.a.jcc(Cc::Ae, no_bt);
                        self.a.bind_label(matched_check_set);
                        self.emit_test_set_byte(self.t0, set, no_bt, false);
                        // `[rbx + 0]` ALREADY holds `rem_limit`!
                        self.a.mov_mr64(Reg::Rbx, 8, self.r_pos); // cur_pos
                        self.a.mov_mr64(Reg::Rbx, 16, Reg::Rbp); // saved_undo_ptr
                        self.a.lea_rip_label(self.t0, ext_stub);
                        self.a.mov_mr64(Reg::Rbx, 24, self.t0);
                        self.a.add_ri(Reg::Rbx, 32);

                        self.a.enter_cold();
                        self.in_cold = true;

                        // Cold C-ABI fallback ONLY for `narrow_b0` candidate bytes on main path
                        self.a.bind_label(call_helper_cold);
                        self.a.mov_rr(Reg::R8, Reg::Rsi); // rem_limit (5th arg)
                        self.a.mov_r_imm64(Reg::Rdi, arg_ptr);
                        self.a.mov_rr(Reg::Rsi, self.r_hay);
                        self.a.mov_rr(Reg::Rdx, self.r_len);
                        self.a.mov_rr(Reg::Rcx, self.r_pos);
                        self.a.call_abs(jit_lazy_guard_skip as *const () as usize);
                        self.a.test32_ri(Reg::Rax, 1);
                        self.a.jcc(Cc::E, fail);
                        self.a.shr_ri(Reg::Rax, 1);
                        self.a.mov_rr(self.r_pos, Reg::Rax);
                        self.a.mov_rm64(Reg::Rsi, Reg::Rbx, 0); // restore `rem_limit`
                        self.a.cmp_rr(self.r_pos, Reg::Rsi);
                        self.a.jcc(Cc::Ae, no_bt);
                        self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                        self.a.jmp(matched_check_set);

                        // Cold backtrack resume stub (inline scan + cold narrow_b0 fallback!)
                        self.a.bind_label(ext_stub);
                        self.a.mov_rm64(Reg::Rsi, Reg::Rbx, -16); // rem_limit
                        self.a.mov_rm64(self.r_pos, Reg::Rbx, -8); // cur_pos
                        self.a.add_ri(self.r_pos, 1); // start_skip = cur_pos + 1
                        self.emit_scan_class_while(self.r_pos, Reg::Rsi, fast_skip_set);
                        self.a.cmp_rr(self.r_pos, self.r_len);
                        self.a.jcc(Cc::Ae, if allow_eof { ext_pop } else { ext_fail });
                        self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                        self.emit_test_set_byte(self.t0, stop_single, ext_matched_b, true);
                        self.emit_test_set_byte(self.t0, narrow_b0, ext_call_helper, true);
                        self.a.jmp(ext_fail);

                        self.a.bind_label(ext_call_helper);
                        self.a.mov_rr(Reg::R8, Reg::Rsi); // rem_limit
                        self.a.mov_r_imm64(Reg::Rdi, arg_ptr);
                        self.a.mov_rr(Reg::Rsi, self.r_hay);
                        self.a.mov_rr(Reg::Rdx, self.r_len);
                        self.a.mov_rr(Reg::Rcx, self.r_pos);
                        self.a.call_abs(jit_lazy_guard_skip as *const () as usize);
                        self.a.test32_ri(Reg::Rax, 1);
                        self.a.jcc(Cc::E, ext_fail);
                        self.a.shr_ri(Reg::Rax, 1);
                        self.a.mov_rr(self.r_pos, Reg::Rax);
                        self.a.mov_rm64(Reg::Rsi, Reg::Rbx, -16); // reload rem_limit
                        self.a.cmp_rr(self.r_pos, Reg::Rsi);
                        self.a.jcc(Cc::Ae, ext_pop);
                        self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                        self.a.jmp(ext_check_set);

                        self.a.bind_label(ext_matched_b);
                        self.a.cmp_rr(self.r_pos, Reg::Rsi);
                        self.a.jcc(Cc::Ae, ext_pop);
                        self.a.bind_label(ext_check_set);
                        self.emit_test_set_byte(self.t0, set, ext_pop, false);
                        self.a.mov_mr64(Reg::Rbx, -8, self.r_pos);
                        self.a.add_ri(Reg::Rbx, 16);
                        self.a.jmp(next_lbl);

                        self.a.bind_label(ext_pop);
                        self.a.sub_ri(Reg::Rbx, 16);
                        self.a.jmp(next_lbl);

                        self.a.bind_label(ext_fail);
                        self.a.sub_ri(Reg::Rbx, 16);
                        self.a.jmp(self.global_fail_lbl);

                        self.a.leave_cold();
                        self.in_cold = false;

                        self.a.bind_label(no_bt);
                    } else if let Some((
                        fast_skip_set,
                        stop_single,
                        narrow_b0,
                        wide_b1,
                        wide_b2,
                    )) = guard.fast_wide3_inline_sets(set)
                    {
                        // Wide-clause (3-byte `s0, s1, s2`) inline x86-64 fast scan:
                        // scans `body \ (stop_single ∪ narrow_b0 ∪ wide_b1)` via SIMD/scalar,
                        // checks `wide_b1 && wide_b2` inline in 5 instructions (skipping 99.9% of
                        // single-space non-stops like Marked `inline.text`'s `[^ ](?= {2,}\n)`!),
                        // and invokes `jit_lazy_guard_skip` ONLY on rare `narrow_b0` or `wide_b1+wide_b2`!
                        let allow_eof = guard.allow_eof;
                        if max == u32::MAX {
                            self.a.mov_rr(Reg::Rsi, self.r_len);
                        } else {
                            self.a.mov_r_imm64(Reg::Rsi, max as u64);
                            self.a.add_rr(Reg::Rsi, Reg::Rdi);
                            self.a.cmp_rr(Reg::Rsi, self.r_len);
                            self.a.cmovcc(Cc::A, Reg::Rsi, self.r_len);
                        }
                        self.a.lea(self.t0, Reg::Rbx, 64);
                        self.a.cmp_rr(self.t0, Reg::Rbp);
                        self.a.jcc(Cc::Ae, self.return_overflow_lbl);
                        self.a.mov_mr64(Reg::Rbx, 0, Reg::Rsi); // stash `rem_limit`

                        let no_bt = self.a.create_label();
                        let scan_loop = self.a.create_label();
                        let check_cur = self.a.create_label();
                        let cur_not_wide = self.a.create_label();
                        let matched_with_b = self.a.create_label();
                        let matched_check_set = self.a.create_label();
                        let call_helper_cold = self.a.create_label();
                        let ext_stub = self.a.create_label();
                        let ext_scan_loop = self.a.create_label();
                        let ext_check_cur = self.a.create_label();
                        let ext_cur_not_wide = self.a.create_label();
                        let ext_matched_b = self.a.create_label();
                        let ext_check_set = self.a.create_label();
                        let ext_call_helper = self.a.create_label();
                        let ext_pop = self.a.create_label();
                        let ext_fail = self.a.create_label();
                        let next_lbl = self.pc_labels[pc + 1];

                        // Hot inline wide3 scan loop
                        self.a.bind_label(scan_loop);
                        self.a.mov_rr(Reg::Rdx, self.r_pos); // prev_pos = r_pos
                        self.emit_scan_class_while(self.r_pos, Reg::Rsi, fast_skip_set);
                        self.a.cmp_rr(self.r_pos, self.r_len);
                        self.a.jcc(Cc::Ae, if allow_eof { no_bt } else { fail });
                        self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);

                        // Check if `r_pos - 1` (only if `r_pos > prev_pos`) starts a wide3 stop
                        self.a.cmp_rr(self.r_pos, Reg::Rdx);
                        self.a.jcc(Cc::Be, check_cur);
                        self.emit_test_set_byte(self.t0, wide_b1, check_cur, false);
                        self.a.lea(self.t3, self.r_pos, 1);
                        self.a.cmp_rr(self.t3, self.r_len);
                        self.a.jcc(Cc::Ae, check_cur);
                        self.a.movzx_rm8_sib(self.t3, self.r_hay, self.r_pos, 1, 1);
                        self.emit_test_set_byte(self.t3, wide_b2, check_cur, false);
                        self.a.sub_ri(self.r_pos, 1);
                        self.a.jmp(call_helper_cold);

                        self.a.bind_label(check_cur);
                        self.emit_test_set_byte(self.t0, stop_single, matched_with_b, true);
                        self.emit_test_set_byte(self.t0, narrow_b0, call_helper_cold, true);
                        self.a.lea(self.t3, self.r_pos, 2);
                        self.a.cmp_rr(self.t3, self.r_len);
                        self.a.jcc(Cc::Ae, cur_not_wide);
                        self.a.movzx_rm8_sib(self.t3, self.r_hay, self.r_pos, 1, 1);
                        self.emit_test_set_byte(self.t3, wide_b1, cur_not_wide, false);
                        self.a.movzx_rm8_sib(self.t3, self.r_hay, self.r_pos, 1, 2);
                        self.emit_test_set_byte(self.t3, wide_b2, call_helper_cold, true);

                        self.a.bind_label(cur_not_wide);
                        self.a.cmp_rr(self.r_pos, Reg::Rsi);
                        self.a.jcc(Cc::Ae, fail);
                        self.emit_test_set_byte(self.t0, set, fail, false);
                        self.a.add_ri(self.r_pos, 1);
                        self.a.jmp(scan_loop);

                        self.a.bind_label(matched_with_b);
                        self.a.cmp_rr(self.r_pos, Reg::Rsi);
                        self.a.jcc(Cc::Ae, no_bt);
                        self.a.bind_label(matched_check_set);
                        self.emit_test_set_byte(self.t0, set, no_bt, false);
                        self.a.mov_mr64(Reg::Rbx, 8, self.r_pos); // cur_pos
                        self.a.mov_mr64(Reg::Rbx, 16, Reg::Rbp); // saved_undo_ptr
                        self.a.lea_rip_label(self.t0, ext_stub);
                        self.a.mov_mr64(Reg::Rbx, 24, self.t0);
                        self.a.add_ri(Reg::Rbx, 32);

                        self.a.enter_cold();
                        self.in_cold = true;

                        self.a.bind_label(call_helper_cold);
                        self.a.mov_rr(Reg::R8, Reg::Rsi);
                        self.a.mov_r_imm64(Reg::Rdi, arg_ptr);
                        self.a.mov_rr(Reg::Rsi, self.r_hay);
                        self.a.mov_rr(Reg::Rdx, self.r_len);
                        self.a.mov_rr(Reg::Rcx, self.r_pos);
                        self.a.call_abs(jit_lazy_guard_skip as *const () as usize);
                        self.a.test32_ri(Reg::Rax, 1);
                        self.a.jcc(Cc::E, fail);
                        self.a.shr_ri(Reg::Rax, 1);
                        self.a.mov_rr(self.r_pos, Reg::Rax);
                        self.a.mov_rm64(Reg::Rsi, Reg::Rbx, 0);
                        self.a.cmp_rr(self.r_pos, Reg::Rsi);
                        self.a.jcc(Cc::Ae, no_bt);
                        self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                        self.a.jmp(matched_check_set);

                        // Cold backtrack resume stub (also inline wide3!)
                        self.a.bind_label(ext_stub);
                        self.a.mov_rm64(Reg::Rsi, Reg::Rbx, -16); // rem_limit
                        self.a.mov_rm64(self.r_pos, Reg::Rbx, -8); // cur_pos
                        self.a.add_ri(self.r_pos, 1); // start_skip = cur_pos + 1

                        self.a.bind_label(ext_scan_loop);
                        self.a.mov_rr(Reg::Rdx, self.r_pos);
                        self.emit_scan_class_while(self.r_pos, Reg::Rsi, fast_skip_set);
                        self.a.cmp_rr(self.r_pos, self.r_len);
                        self.a.jcc(Cc::Ae, if allow_eof { ext_pop } else { ext_fail });
                        self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);

                        self.a.cmp_rr(self.r_pos, Reg::Rdx);
                        self.a.jcc(Cc::Be, ext_check_cur);
                        self.emit_test_set_byte(self.t0, wide_b1, ext_check_cur, false);
                        self.a.lea(self.t3, self.r_pos, 1);
                        self.a.cmp_rr(self.t3, self.r_len);
                        self.a.jcc(Cc::Ae, ext_check_cur);
                        self.a.movzx_rm8_sib(self.t3, self.r_hay, self.r_pos, 1, 1);
                        self.emit_test_set_byte(self.t3, wide_b2, ext_check_cur, false);
                        self.a.sub_ri(self.r_pos, 1);
                        self.a.jmp(ext_call_helper);

                        self.a.bind_label(ext_check_cur);
                        self.emit_test_set_byte(self.t0, stop_single, ext_matched_b, true);
                        self.emit_test_set_byte(self.t0, narrow_b0, ext_call_helper, true);
                        self.a.lea(self.t3, self.r_pos, 2);
                        self.a.cmp_rr(self.t3, self.r_len);
                        self.a.jcc(Cc::Ae, ext_cur_not_wide);
                        self.a.movzx_rm8_sib(self.t3, self.r_hay, self.r_pos, 1, 1);
                        self.emit_test_set_byte(self.t3, wide_b1, ext_cur_not_wide, false);
                        self.a.movzx_rm8_sib(self.t3, self.r_hay, self.r_pos, 1, 2);
                        self.emit_test_set_byte(self.t3, wide_b2, ext_call_helper, true);

                        self.a.bind_label(ext_cur_not_wide);
                        self.a.cmp_rr(self.r_pos, Reg::Rsi);
                        self.a.jcc(Cc::Ae, ext_fail);
                        self.emit_test_set_byte(self.t0, set, ext_fail, false);
                        self.a.add_ri(self.r_pos, 1);
                        self.a.jmp(ext_scan_loop);

                        self.a.bind_label(ext_call_helper);
                        self.a.mov_rr(Reg::R8, Reg::Rsi);
                        self.a.mov_r_imm64(Reg::Rdi, arg_ptr);
                        self.a.mov_rr(Reg::Rsi, self.r_hay);
                        self.a.mov_rr(Reg::Rdx, self.r_len);
                        self.a.mov_rr(Reg::Rcx, self.r_pos);
                        self.a.call_abs(jit_lazy_guard_skip as *const () as usize);
                        self.a.test32_ri(Reg::Rax, 1);
                        self.a.jcc(Cc::E, ext_fail);
                        self.a.shr_ri(Reg::Rax, 1);
                        self.a.mov_rr(self.r_pos, Reg::Rax);
                        self.a.mov_rm64(Reg::Rsi, Reg::Rbx, -16);
                        self.a.cmp_rr(self.r_pos, Reg::Rsi);
                        self.a.jcc(Cc::Ae, ext_pop);
                        self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                        self.a.jmp(ext_check_set);

                        self.a.bind_label(ext_matched_b);
                        self.a.cmp_rr(self.r_pos, Reg::Rsi);
                        self.a.jcc(Cc::Ae, ext_pop);
                        self.a.bind_label(ext_check_set);
                        self.emit_test_set_byte(self.t0, set, ext_pop, false);
                        self.a.mov_mr64(Reg::Rbx, -8, self.r_pos);
                        self.a.add_ri(Reg::Rbx, 16);
                        self.a.jmp(next_lbl);

                        self.a.bind_label(ext_pop);
                        self.a.sub_ri(Reg::Rbx, 16);
                        self.a.jmp(next_lbl);

                        self.a.bind_label(ext_fail);
                        self.a.sub_ri(Reg::Rbx, 16);
                        self.a.jmp(self.global_fail_lbl);

                        self.a.leave_cold();
                        self.in_cold = false;

                        self.a.bind_label(no_bt);
                    } else if let Some((fast_skip_set, stop_single, narrow_b0, wide_b1)) =
                        guard.fast_wide2_inline_sets(set)
                    {
                        // Wide-clause (2+ byte `s0, s1[, s2]`) inline x86-64 fast scan:
                        // scans `body \ (stop_single ∪ narrow_b0 ∪ wide_b1)` via native SIMD/scalar,
                        // checks `wide_b1` inline in 3 instructions, and invokes `jit_lazy_guard_skip`
                        // ONLY on rare `narrow_b0` or `wide_b1` boundary bytes!
                        let allow_eof = guard.allow_eof;
                        if max == u32::MAX {
                            self.a.mov_rr(Reg::Rsi, self.r_len);
                        } else {
                            self.a.mov_r_imm64(Reg::Rsi, max as u64);
                            self.a.add_rr(Reg::Rsi, Reg::Rdi);
                            self.a.cmp_rr(Reg::Rsi, self.r_len);
                            self.a.cmovcc(Cc::A, Reg::Rsi, self.r_len);
                        }
                        self.a.lea(self.t0, Reg::Rbx, 64);
                        self.a.cmp_rr(self.t0, Reg::Rbp);
                        self.a.jcc(Cc::Ae, self.return_overflow_lbl);
                        self.a.mov_mr64(Reg::Rbx, 0, Reg::Rsi); // stash `rem_limit`

                        let no_bt = self.a.create_label();
                        let scan_loop = self.a.create_label();
                        let check_cur = self.a.create_label();
                        let cur_not_wide = self.a.create_label();
                        let matched_with_b = self.a.create_label();
                        let matched_check_set = self.a.create_label();
                        let call_helper_cold = self.a.create_label();
                        let ext_stub = self.a.create_label();
                        let ext_scan_loop = self.a.create_label();
                        let ext_check_cur = self.a.create_label();
                        let ext_cur_not_wide = self.a.create_label();
                        let ext_matched_b = self.a.create_label();
                        let ext_check_set = self.a.create_label();
                        let ext_call_helper = self.a.create_label();
                        let ext_pop = self.a.create_label();
                        let ext_fail = self.a.create_label();
                        let next_lbl = self.pc_labels[pc + 1];

                        // Hot inline wide2 scan loop
                        self.a.bind_label(scan_loop);
                        self.a.mov_rr(Reg::Rdx, self.r_pos); // prev_pos = r_pos
                        self.emit_scan_class_while(self.r_pos, Reg::Rsi, fast_skip_set);
                        self.a.cmp_rr(self.r_pos, self.r_len);
                        self.a.jcc(Cc::Ae, if allow_eof { no_bt } else { fail });
                        self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);

                        // Check if `r_pos - 1` (only if `r_pos > prev_pos`) starts a wide2 stop
                        self.a.cmp_rr(self.r_pos, Reg::Rdx);
                        self.a.jcc(Cc::Be, check_cur);
                        self.emit_test_set_byte(self.t0, wide_b1, check_cur, false);
                        self.a.sub_ri(self.r_pos, 1);
                        self.a.jmp(call_helper_cold);

                        self.a.bind_label(check_cur);
                        self.emit_test_set_byte(self.t0, stop_single, matched_with_b, true);
                        self.emit_test_set_byte(self.t0, narrow_b0, call_helper_cold, true);
                        self.a.lea(self.t3, self.r_pos, 1);
                        self.a.cmp_rr(self.t3, self.r_len);
                        self.a.jcc(Cc::Ae, cur_not_wide);
                        self.a.movzx_rm8_sib(self.t3, self.r_hay, self.r_pos, 1, 1);
                        self.emit_test_set_byte(self.t3, wide_b1, call_helper_cold, true);

                        self.a.bind_label(cur_not_wide);
                        self.a.cmp_rr(self.r_pos, Reg::Rsi);
                        self.a.jcc(Cc::Ae, fail);
                        self.emit_test_set_byte(self.t0, set, fail, false);
                        self.a.add_ri(self.r_pos, 1);
                        self.a.jmp(scan_loop);

                        self.a.bind_label(matched_with_b);
                        self.a.cmp_rr(self.r_pos, Reg::Rsi);
                        self.a.jcc(Cc::Ae, no_bt);
                        self.a.bind_label(matched_check_set);
                        self.emit_test_set_byte(self.t0, set, no_bt, false);
                        self.a.mov_mr64(Reg::Rbx, 8, self.r_pos); // cur_pos
                        self.a.mov_mr64(Reg::Rbx, 16, Reg::Rbp); // saved_undo_ptr
                        self.a.lea_rip_label(self.t0, ext_stub);
                        self.a.mov_mr64(Reg::Rbx, 24, self.t0);
                        self.a.add_ri(Reg::Rbx, 32);

                        self.a.enter_cold();
                        self.in_cold = true;

                        self.a.bind_label(call_helper_cold);
                        self.a.mov_rr(Reg::R8, Reg::Rsi);
                        self.a.mov_r_imm64(Reg::Rdi, arg_ptr);
                        self.a.mov_rr(Reg::Rsi, self.r_hay);
                        self.a.mov_rr(Reg::Rdx, self.r_len);
                        self.a.mov_rr(Reg::Rcx, self.r_pos);
                        self.a.call_abs(jit_lazy_guard_skip as *const () as usize);
                        self.a.test32_ri(Reg::Rax, 1);
                        self.a.jcc(Cc::E, fail);
                        self.a.shr_ri(Reg::Rax, 1);
                        self.a.mov_rr(self.r_pos, Reg::Rax);
                        self.a.mov_rm64(Reg::Rsi, Reg::Rbx, 0);
                        self.a.cmp_rr(self.r_pos, Reg::Rsi);
                        self.a.jcc(Cc::Ae, no_bt);
                        self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                        self.a.jmp(matched_check_set);

                        // Cold backtrack resume stub (also inline wide2!)
                        self.a.bind_label(ext_stub);
                        self.a.mov_rm64(Reg::Rsi, Reg::Rbx, -16); // rem_limit
                        self.a.mov_rm64(self.r_pos, Reg::Rbx, -8); // cur_pos
                        self.a.add_ri(self.r_pos, 1); // start_skip = cur_pos + 1

                        self.a.bind_label(ext_scan_loop);
                        self.a.mov_rr(Reg::Rdx, self.r_pos);
                        self.emit_scan_class_while(self.r_pos, Reg::Rsi, fast_skip_set);
                        self.a.cmp_rr(self.r_pos, self.r_len);
                        self.a.jcc(Cc::Ae, if allow_eof { ext_pop } else { ext_fail });
                        self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);

                        self.a.cmp_rr(self.r_pos, Reg::Rdx);
                        self.a.jcc(Cc::Be, ext_check_cur);
                        self.emit_test_set_byte(self.t0, wide_b1, ext_check_cur, false);
                        self.a.sub_ri(self.r_pos, 1);
                        self.a.jmp(ext_call_helper);

                        self.a.bind_label(ext_check_cur);
                        self.emit_test_set_byte(self.t0, stop_single, ext_matched_b, true);
                        self.emit_test_set_byte(self.t0, narrow_b0, ext_call_helper, true);
                        self.a.lea(self.t3, self.r_pos, 1);
                        self.a.cmp_rr(self.t3, self.r_len);
                        self.a.jcc(Cc::Ae, ext_cur_not_wide);
                        self.a.movzx_rm8_sib(self.t3, self.r_hay, self.r_pos, 1, 1);
                        self.emit_test_set_byte(self.t3, wide_b1, ext_call_helper, true);

                        self.a.bind_label(ext_cur_not_wide);
                        self.a.cmp_rr(self.r_pos, Reg::Rsi);
                        self.a.jcc(Cc::Ae, ext_fail);
                        self.emit_test_set_byte(self.t0, set, ext_fail, false);
                        self.a.add_ri(self.r_pos, 1);
                        self.a.jmp(ext_scan_loop);

                        self.a.bind_label(ext_call_helper);
                        self.a.mov_rr(Reg::R8, Reg::Rsi);
                        self.a.mov_r_imm64(Reg::Rdi, arg_ptr);
                        self.a.mov_rr(Reg::Rsi, self.r_hay);
                        self.a.mov_rr(Reg::Rdx, self.r_len);
                        self.a.mov_rr(Reg::Rcx, self.r_pos);
                        self.a.call_abs(jit_lazy_guard_skip as *const () as usize);
                        self.a.test32_ri(Reg::Rax, 1);
                        self.a.jcc(Cc::E, ext_fail);
                        self.a.shr_ri(Reg::Rax, 1);
                        self.a.mov_rr(self.r_pos, Reg::Rax);
                        self.a.mov_rm64(Reg::Rsi, Reg::Rbx, -16);
                        self.a.cmp_rr(self.r_pos, Reg::Rsi);
                        self.a.jcc(Cc::Ae, ext_pop);
                        self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                        self.a.jmp(ext_check_set);

                        self.a.bind_label(ext_matched_b);
                        self.a.cmp_rr(self.r_pos, Reg::Rsi);
                        self.a.jcc(Cc::Ae, ext_pop);
                        self.a.bind_label(ext_check_set);
                        self.emit_test_set_byte(self.t0, set, ext_pop, false);
                        self.a.mov_mr64(Reg::Rbx, -8, self.r_pos);
                        self.a.add_ri(Reg::Rbx, 16);
                        self.a.jmp(next_lbl);

                        self.a.bind_label(ext_pop);
                        self.a.sub_ri(Reg::Rbx, 16);
                        self.a.jmp(next_lbl);

                        self.a.bind_label(ext_fail);
                        self.a.sub_ri(Reg::Rbx, 16);
                        self.a.jmp(self.global_fail_lbl);

                        self.a.leave_cold();
                        self.in_cold = false;

                        self.a.bind_label(no_bt);
                    } else {
                        // Wide multi-byte clauses present: delegate directly to SSSE3 `jit_lazy_guard_skip`.
                        if max == u32::MAX {
                            self.a.mov_rr(Reg::R8, self.r_len);
                        } else {
                            self.a.mov_r_imm64(Reg::R8, max as u64);
                            self.a.add_rr(Reg::R8, Reg::Rdi);
                            self.a.cmp_rr(Reg::R8, self.r_len);
                            self.a.cmovcc(Cc::A, Reg::R8, self.r_len);
                        }
                        self.a.lea(self.t0, Reg::Rbx, 64);
                        self.a.cmp_rr(self.t0, Reg::Rbp);
                        self.a.jcc(Cc::Ae, self.return_overflow_lbl);
                        self.a.mov_mr64(Reg::Rbx, 0, Reg::R8); // stash `rem_limit` in `[rbx + 0]`

                        self.a.mov_r_imm64(Reg::Rdi, arg_ptr);
                        self.a.mov_rr(Reg::Rsi, self.r_hay);
                        self.a.mov_rr(Reg::Rdx, self.r_len);
                        self.a.mov_rr(Reg::Rcx, self.r_pos);
                        self.a.call_abs(jit_lazy_guard_skip as *const () as usize);

                        self.a.test32_ri(Reg::Rax, 1);
                        self.a.jcc(Cc::E, fail);
                        self.a.shr_ri(Reg::Rax, 1);
                        self.a.mov_rr(self.r_pos, Reg::Rax);
                        self.a.mov_rm64(Reg::Rsi, Reg::Rbx, 0); // restore `rem_limit`

                        let no_bt = self.a.create_label();
                        let ext_stub = self.a.create_label();
                        let next_lbl = self.pc_labels[pc + 1];
                        self.a.cmp_rr(self.r_pos, Reg::Rsi);
                        self.a.jcc(Cc::Ae, no_bt);
                        self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                        self.emit_test_set_byte(self.t0, set, no_bt, false);

                        self.a.mov_mr64(Reg::Rbx, 8, self.r_pos); // cur_pos
                        self.a.mov_mr64(Reg::Rbx, 16, Reg::Rbp); // saved_undo_ptr
                        self.a.lea_rip_label(self.t0, ext_stub);
                        self.a.mov_mr64(Reg::Rbx, 24, self.t0);
                        self.a.add_ri(Reg::Rbx, 32);

                        self.a.enter_cold();
                        self.a.bind_label(ext_stub);
                        self.a.mov_rm64(Reg::R8, Reg::Rbx, -16); // rem_limit
                        self.a.mov_rm64(Reg::Rcx, Reg::Rbx, -8); // cur_pos
                        self.a.add_ri(Reg::Rcx, 1); // start_skip = cur_pos + 1
                        self.a.mov_r_imm64(Reg::Rdi, arg_ptr);
                        self.a.mov_rr(Reg::Rsi, self.r_hay);
                        self.a.mov_rr(Reg::Rdx, self.r_len);
                        self.a.call_abs(jit_lazy_guard_skip as *const () as usize);

                        let ext_fail = self.a.create_label();
                        self.a.test32_ri(Reg::Rax, 1);
                        self.a.jcc(Cc::E, ext_fail);
                        self.a.shr_ri(Reg::Rax, 1);
                        self.a.mov_rr(self.r_pos, Reg::Rax);
                        self.a.mov_rm64(Reg::Rsi, Reg::Rbx, -16); // reload rem_limit
                        let ext_pop = self.a.create_label();
                        self.a.cmp_rr(self.r_pos, Reg::Rsi);
                        self.a.jcc(Cc::Ae, ext_pop);
                        self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                        self.emit_test_set_byte(self.t0, set, ext_pop, false);
                        self.a.mov_mr64(Reg::Rbx, -8, self.r_pos);
                        self.a.add_ri(Reg::Rbx, 16);
                        self.a.jmp(next_lbl);
                        self.a.bind_label(ext_pop);
                        self.a.sub_ri(Reg::Rbx, 16);
                        self.a.jmp(next_lbl);
                        self.a.bind_label(ext_fail);
                        self.a.sub_ri(Reg::Rbx, 16);
                        self.a.jmp(self.global_fail_lbl);
                        self.a.leave_cold();

                        self.a.bind_label(no_bt);
                    }
                }
                AsciiInst::ByteOrEof(b) => {
                    let done = self.a.create_label();
                    self.a.cmp_rr(self.r_pos, self.r_len);
                    self.a.jcc(Cc::Ae, done);
                    self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                    self.a.cmp32_ri(self.t0, b as i32);
                    self.a.jcc(Cc::Ne, fail);
                    self.a.add_ri(self.r_pos, 1);
                    self.a.bind_label(done);
                }
                AsciiInst::ClassOrEof(cid) => {
                    let set = self.re.ascii_classes[cid as usize];
                    let done = self.a.create_label();
                    self.a.cmp_rr(self.r_pos, self.r_len);
                    self.a.jcc(Cc::Ae, done);
                    self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                    self.emit_test_set_byte(self.t0, set, fail, false);
                    self.a.add_ri(self.r_pos, 1);
                    self.a.bind_label(done);
                }
                AsciiInst::RepeatBytePlusOrEof(b) => {
                    let done = self.a.create_label();
                    self.a.cmp_rr(self.r_pos, self.r_len);
                    self.a.jcc(Cc::Ae, done);
                    self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                    self.a.cmp32_ri(self.t0, b as i32);
                    self.a.jcc(Cc::Ne, fail);
                    self.a.add_ri(self.r_pos, 1);
                    let set = AsciiSet::from_char(b as u32, false, false);
                    self.emit_scan_class_while(self.r_pos, self.r_len, set);
                    self.a.bind_label(done);
                }
                AsciiInst::LiteralAlt(alt_idx) => {
                    let alt = &self.re.ascii_literal_alts[alt_idx as usize];
                    if can_inline_lit_alt(alt) {
                        self.emit_inline_lit_alt(alt_idx, fail);
                    } else {
                        self.emit_helper_lit_alt(pc, alt_idx, fail);
                    }
                }
                AsciiInst::JumpUnlessByte { byte, skip_pc } => {
                    let skip_lbl = self.pc_labels[skip_pc as usize];
                    self.a.cmp_rr(self.r_pos, self.r_len);
                    self.a.jcc(Cc::Ae, skip_lbl);
                    self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                    self.a.cmp32_ri(self.t0, byte as i32);
                    self.a.jcc(Cc::Ne, skip_lbl);
                }
                AsciiInst::JumpUnlessClass { cid, skip_pc } => {
                    let skip_lbl = self.pc_labels[skip_pc as usize];
                    let set = self.re.ascii_classes[cid as usize];
                    self.a.cmp_rr(self.r_pos, self.r_len);
                    self.a.jcc(Cc::Ae, skip_lbl);
                    self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                    self.emit_test_set_byte(self.t0, set, skip_lbl, false);
                }
                AsciiInst::JumpUnlessEof { skip_pc } => {
                    let skip_lbl = self.pc_labels[skip_pc as usize];
                    self.a.cmp_rr(self.r_pos, self.r_len);
                    self.a.jcc(Cc::Ne, skip_lbl);
                }
                AsciiInst::JumpUnlessClassOrEof { cid, skip_pc } => {
                    let skip_lbl = self.pc_labels[skip_pc as usize];
                    let set = self.re.ascii_classes[cid as usize];
                    let ok = self.a.create_label();
                    self.a.cmp_rr(self.r_pos, self.r_len);
                    self.a.jcc(Cc::Ae, ok);
                    self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                    self.emit_test_set_byte(self.t0, set, skip_lbl, false);
                    self.a.bind_label(ok);
                }
                AsciiInst::AnchorStart => {
                    self.a.test_rr(self.r_pos, self.r_pos);
                    self.a.jcc(Cc::Ne, fail);
                }
                AsciiInst::AnchorStartMl => {
                    let ok = self.a.create_label();
                    self.a.test_rr(self.r_pos, self.r_pos);
                    self.a.jcc(Cc::E, ok);
                    self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, -1);
                    self.a.cmp32_ri(self.t0, b'\n' as i32);
                    self.a.jcc(Cc::E, ok);
                    self.a.cmp32_ri(self.t0, b'\r' as i32);
                    self.a.jcc(Cc::Ne, fail);
                    self.a.bind_label(ok);
                }
                AsciiInst::AnchorEnd => {
                    self.a.cmp_rr(self.r_pos, self.r_len);
                    self.a.jcc(Cc::Ne, fail);
                }
                AsciiInst::AnchorEndMl => {
                    let ok = self.a.create_label();
                    self.a.cmp_rr(self.r_pos, self.r_len);
                    self.a.jcc(Cc::Ae, ok);
                    self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                    self.a.cmp32_ri(self.t0, b'\n' as i32);
                    self.a.jcc(Cc::E, ok);
                    self.a.cmp32_ri(self.t0, b'\r' as i32);
                    self.a.jcc(Cc::Ne, fail);
                    self.a.bind_label(ok);
                }
                AsciiInst::WordBoundary(neg) => {
                    self.emit_word_boundary(neg, fail);
                }
                AsciiInst::Fail => {
                    self.a.jmp(fail);
                }
                AsciiInst::SaveStart(g) => {
                    let slot = 2 + (g as usize) * 2;
                    self.emit_write_cap_slot(slot, self.r_pos);
                    self.emit_write_cap_slot(slot + 1, self.r_pos);
                }
                AsciiInst::SaveEnd(g) => {
                    let slot = 2 + (g as usize) * 2;
                    let skip = self.a.create_label();
                    self.a.cmp_m32_i(self.r_caps, (slot * 4) as i32, 0);
                    self.a.jcc(Cc::L, skip);
                    self.emit_write_cap_slot(slot + 1, self.r_pos);
                    self.a.bind_label(skip);
                }
                AsciiInst::Backref { group, ic } => {
                    self.emit_backref(group, ic, fail);
                }
                AsciiInst::Split {
                    first,
                    second,
                    first_cid,
                    second_cid,
                    allow_eof,
                    anchor_start,
                } => {
                    debug_assert!(!self.is_leaf);
                    let first_lbl = self.pc_labels[first as usize];
                    let second_lbl = self.pc_labels[second as usize];
                    // Inline guards: if first branch cannot match, jump straight to `second` with ZERO push!
                    if anchor_start {
                        self.a.test_rr(self.r_pos, self.r_pos);
                        self.a.jcc(Cc::Ne, second_lbl);
                    }
                    if first_cid != u16::MAX {
                        let set = self.re.ascii_classes[first_cid as usize];
                        let at_eof = self.a.create_label();
                        let g1_ok = self.a.create_label();
                        self.a.cmp_rr(self.r_pos, self.r_len);
                        self.a.jcc(Cc::Ae, at_eof);
                        self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                        self.emit_test_set_byte(self.t0, set, second_lbl, false);
                        self.a.jmp(g1_ok);
                        self.a.bind_label(at_eof);
                        if !allow_eof {
                            self.a.jmp(second_lbl);
                        }
                        self.a.bind_label(g1_ok);
                    }
                    if second_cid != u16::MAX {
                        let set2 = self.re.ascii_classes[second_cid as usize];
                        self.a.lea(self.t0, self.r_pos, 1);
                        self.a.cmp_rr(self.t0, self.r_len);
                        self.a.jcc(Cc::Ae, second_lbl);
                        self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 1);
                        self.emit_test_set_byte(self.t0, set2, second_lbl, false);
                    }
                    self.emit_push_bt_jump(second_lbl);
                    if first as usize != pc + 1 {
                        self.a.jmp(first_lbl);
                    }
                }
                AsciiInst::Jump(target) => {
                    if target as usize != pc + 1 {
                        let lbl = self.pc_labels[target as usize];
                        self.a.jmp(lbl);
                    }
                }
                AsciiInst::LoopInit(slot) => {
                    debug_assert!(!self.is_leaf);
                    self.emit_record_loop_undo(slot);
                    let loff = OFF_LOOPS + (slot as i32) * 16;
                    self.a.mov_mi64_sext(Reg::Rsp, loff, 0); // count = 0
                    self.a.mov_mi64_sext(Reg::Rsp, loff + 8, -1); // start_pos = usize::MAX
                }
                AsciiInst::LoopHead {
                    slot,
                    min,
                    max,
                    greedy,
                    body_pc,
                    after_pc,
                } => {
                    debug_assert!(!self.is_leaf);
                    let loff = OFF_LOOPS + (slot as i32) * 16;
                    let body_lbl = self.pc_labels[body_pc as usize];
                    let after_lbl = self.pc_labels[after_pc as usize];
                    self.a.mov_rm64(self.t0, Reg::Rsp, loff); // c = loops[slot].count
                    if min > 0 {
                        self.a.mov_r_imm64(self.t1, min as u64);
                        self.a.cmp_rr(self.t0, self.t1);
                        self.a.jcc(Cc::B, body_lbl);
                    }
                    if max != u32::MAX {
                        self.a.mov_r_imm64(self.t1, max as u64);
                        self.a.cmp_rr(self.t0, self.t1);
                        self.a.jcc(Cc::Ae, after_lbl);
                    }
                    if greedy {
                        self.emit_push_bt_jump(after_lbl);
                        if body_pc as usize != pc + 1 {
                            self.a.jmp(body_lbl);
                        }
                    } else {
                        self.emit_push_bt_jump(body_lbl);
                        if after_pc as usize != pc + 1 {
                            self.a.jmp(after_lbl);
                        }
                    }
                }
                AsciiInst::LoopEnter {
                    slot,
                    min,
                    first_cap,
                    last_cap,
                } => {
                    debug_assert!(!self.is_leaf);
                    // Charge 1 step against `step_budget` to bound any loop cleanly!
                    self.a.add_m64_i(Reg::Rsp, OFF_BUDGET, -1);
                    self.a.jcc(Cc::Le, self.return_overflow_lbl);

                    self.emit_record_loop_undo(slot);
                    let loff = OFF_LOOPS + (slot as i32) * 16;
                    self.a.mov_rm64(self.t0, Reg::Rsp, loff); // old_count
                    self.a.lea(self.t1, self.t0, 1);
                    self.a.mov_mr64(Reg::Rsp, loff, self.t1); // count = old_count + 1
                    if min == 0 {
                        self.a.mov_mr64(Reg::Rsp, loff + 8, self.r_pos);
                    } else {
                        // start_pos = if old_count < min { usize::MAX } else { pos }
                        self.a.mov_r_imm64(self.t1, min as u64);
                        self.a.mov_r_imm64(self.t2, u64::MAX);
                        self.a.cmp_rr(self.t0, self.t1);
                        self.a.cmovcc(Cc::Ae, self.t2, self.r_pos);
                        self.a.mov_mr64(Reg::Rsp, loff + 8, self.t2);
                    }
                    // Clear inner capture groups `first_cap..last_cap` to `-1` (ECMA-262 22.2.2.5.1)!
                    if first_cap < last_cap {
                        self.a.mov_r_imm32(self.t1, u32::MAX);
                        for g in first_cap..last_cap {
                            let s0 = 2 + (g as usize) * 2;
                            self.emit_write_cap_slot(s0, self.t1);
                            self.emit_write_cap_slot(s0 + 1, self.t1);
                        }
                    }
                }
                AsciiInst::LoopTail { slot, head_pc } => {
                    debug_assert!(!self.is_leaf);
                    let loff = OFF_LOOPS + (slot as i32) * 16;
                    let head_lbl = self.pc_labels[head_pc as usize];
                    // If `start_pos != usize::MAX && pos == start_pos` -> zero-width loop exit (fail)!
                    self.a.mov_rm64(self.t0, Reg::Rsp, loff + 8);
                    self.a.cmp_ri(self.t0, -1);
                    self.a.jcc(Cc::E, head_lbl);
                    self.a.cmp_rr(self.t0, self.r_pos);
                    self.a.jcc(Cc::E, fail);
                    self.a.jmp(head_lbl);
                }
                AsciiInst::LookaheadByte { positive, byte } => {
                    if positive {
                        self.a.cmp_rr(self.r_pos, self.r_len);
                        self.a.jcc(Cc::Ae, fail);
                        self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                        self.a.cmp32_ri(self.t0, byte as i32);
                        self.a.jcc(Cc::Ne, fail);
                    } else {
                        let ok = self.a.create_label();
                        self.a.cmp_rr(self.r_pos, self.r_len);
                        self.a.jcc(Cc::Ae, ok);
                        self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                        self.a.cmp32_ri(self.t0, byte as i32);
                        self.a.jcc(Cc::E, fail);
                        self.a.bind_label(ok);
                    }
                }
                AsciiInst::LookaheadClass { positive, cid } => {
                    let set = self.re.ascii_classes[cid as usize];
                    if positive {
                        self.a.cmp_rr(self.r_pos, self.r_len);
                        self.a.jcc(Cc::Ae, fail);
                        self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                        self.emit_test_set_byte(self.t0, set, fail, false);
                    } else {
                        let ok = self.a.create_label();
                        self.a.cmp_rr(self.r_pos, self.r_len);
                        self.a.jcc(Cc::Ae, ok);
                        self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                        self.emit_test_set_byte(self.t0, set, fail, true);
                        self.a.bind_label(ok);
                    }
                }
                AsciiInst::LookaheadClassOrEof { positive, cid } => {
                    let set = self.re.ascii_classes[cid as usize];
                    if positive {
                        let ok = self.a.create_label();
                        self.a.cmp_rr(self.r_pos, self.r_len);
                        self.a.jcc(Cc::Ae, ok);
                        self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                        self.emit_test_set_byte(self.t0, set, fail, false);
                        self.a.bind_label(ok);
                    } else {
                        // Negative `(?![set]|$)`: fails at EOF AND fails if byte ∈ set!
                        self.a.cmp_rr(self.r_pos, self.r_len);
                        self.a.jcc(Cc::Ae, fail);
                        self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                        self.emit_test_set_byte(self.t0, set, fail, true);
                    }
                }
                AsciiInst::LookaheadTemplate { positive, off, len } => {
                    if positive {
                        self.a.lea(self.t0, self.r_pos, len as i32);
                        self.a.cmp_rr(self.t0, self.r_len);
                        self.a.jcc(Cc::A, fail);
                        self.emit_check_template_at(off, len, 0, fail);
                    } else {
                        let ok = self.a.create_label();
                        self.a.lea(self.t0, self.r_pos, len as i32);
                        self.a.cmp_rr(self.t0, self.r_len);
                        self.a.jcc(Cc::A, ok);
                        self.emit_check_template_at(off, len, 0, ok);
                        self.a.jmp(fail);
                        self.a.bind_label(ok);
                    }
                }
                AsciiInst::LookbehindByte { positive, byte } => {
                    if positive {
                        self.a.test_rr(self.r_pos, self.r_pos);
                        self.a.jcc(Cc::E, fail);
                        self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, -1);
                        self.a.cmp32_ri(self.t0, byte as i32);
                        self.a.jcc(Cc::Ne, fail);
                    } else {
                        let ok = self.a.create_label();
                        self.a.test_rr(self.r_pos, self.r_pos);
                        self.a.jcc(Cc::E, ok);
                        self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, -1);
                        self.a.cmp32_ri(self.t0, byte as i32);
                        self.a.jcc(Cc::E, fail);
                        self.a.bind_label(ok);
                    }
                }
                AsciiInst::LookbehindClass { positive, cid } => {
                    let set = self.re.ascii_classes[cid as usize];
                    if positive {
                        self.a.test_rr(self.r_pos, self.r_pos);
                        self.a.jcc(Cc::E, fail);
                        self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, -1);
                        self.emit_test_set_byte(self.t0, set, fail, false);
                    } else {
                        let ok = self.a.create_label();
                        self.a.test_rr(self.r_pos, self.r_pos);
                        self.a.jcc(Cc::E, ok);
                        self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, -1);
                        self.emit_test_set_byte(self.t0, set, fail, true);
                        self.a.bind_label(ok);
                    }
                }
                AsciiInst::LookbehindTemplate { positive, off, len } => {
                    if positive {
                        self.a.cmp_ri(self.r_pos, len as i32);
                        self.a.jcc(Cc::B, fail);
                        self.emit_check_template_at(off, len, -(len as i32), fail);
                    } else {
                        let ok = self.a.create_label();
                        self.a.cmp_ri(self.r_pos, len as i32);
                        self.a.jcc(Cc::B, ok);
                        self.emit_check_template_at(off, len, -(len as i32), ok);
                        self.a.jmp(fail);
                        self.a.bind_label(ok);
                    }
                }
                AsciiInst::Lookahead {
                    positive,
                    sub_det_no_caps,
                    sub_has_caps,
                    allow_eof,
                    first_cid,
                    sub_pc,
                    after_pc,
                    fail_pc,
                } => {
                    debug_assert!(!self.is_leaf);
                    debug_assert_eq!(sub_pc as usize, pc + 1);
                    let depth = self.la_stack.len();
                    let fbase = self.la_frame_base + (depth as i32) * self.la_frame_stride;
                    let after_lbl = self.pc_labels[after_pc as usize];
                    let on_la_fail = if fail_pc != u32::MAX {
                        self.pc_labels[fail_pc as usize]
                    } else {
                        fail
                    };

                    // 1. Optional first-byte StartGuard check
                    if first_cid != u16::MAX {
                        let set = self.re.ascii_classes[first_cid as usize];
                        let guard_rej = if positive { on_la_fail } else { after_lbl };
                        let at_eof = self.a.create_label();
                        let g_ok = self.a.create_label();
                        self.a.cmp_rr(self.r_pos, self.r_len);
                        self.a.jcc(Cc::Ae, at_eof);
                        self.a.movzx_rm8_sib(self.t0, self.r_hay, self.r_pos, 1, 0);
                        self.emit_test_set_byte(self.t0, set, guard_rej, false);
                        self.a.jmp(g_ok);
                        self.a.bind_label(at_eof);
                        if !allow_eof {
                            self.a.jmp(guard_rej);
                        }
                        self.a.bind_label(g_ok);
                    }

                    let hit_lbl = self.a.create_label();
                    let miss_lbl = self.a.create_label();

                    if sub_det_no_caps {
                        // Ultra-fast inline deterministic lookahead: ONLY save `r_pos`!
                        self.a.mov_mr64(Reg::Rsp, fbase + LA_OFF_POS, self.r_pos);

                        // Cold hit/miss exit handlers
                        self.a.enter_cold();
                        self.a.bind_label(hit_lbl);
                        self.a.mov_rm64(self.r_pos, Reg::Rsp, fbase + LA_OFF_POS);
                        self.a.jmp(if positive { after_lbl } else { on_la_fail });

                        self.a.bind_label(miss_lbl);
                        self.a.mov_rm64(self.r_pos, Reg::Rsp, fbase + LA_OFF_POS);
                        self.a.jmp(if positive { on_la_fail } else { after_lbl });
                        self.a.leave_cold();

                        self.la_stack.push(LaRegion {
                            after_pc: after_pc as usize,
                            hit_lbl,
                            fail_lbl: miss_lbl,
                        });
                    } else {
                        // Full backtracking lookahead (with or without captures!)
                        self.a.mov_mr64(Reg::Rsp, fbase + LA_OFF_POS, self.r_pos);
                        self.a.mov_rm64(self.t0, Reg::Rsp, OFF_BT_BASE);
                        self.a.mov_mr64(Reg::Rsp, fbase + LA_OFF_BT_BASE, self.t0);
                        self.a.mov_rm64(self.t0, Reg::Rsp, OFF_MISS_RIP);
                        self.a.mov_mr64(Reg::Rsp, fbase + LA_OFF_MISS_RIP, self.t0);
                        self.a.mov_mr64(Reg::Rsp, fbase + LA_OFF_UNDO_PTR, Reg::Rbp);

                        let num_caps = self.re.num_captures;
                        if sub_has_caps && num_caps > 0 {
                            self.a.mov_mr64(Reg::Rsp, fbase + LA_OFF_CAPS_PTR, self.r_caps);
                            let u64_cnt = 1 + num_caps; // (2 + num_caps*2) i32s = (1 + num_caps) u64s
                            for w in 0..u64_cnt {
                                self.a.mov_rm64(self.t0, self.r_caps, (w * 8) as i32);
                                self.a
                                    .mov_mr64(Reg::Rsp, fbase + LA_OFF_SUB_CAPS + (w * 8) as i32, self.t0);
                            }
                            self.a.lea(self.r_caps, Reg::Rsp, fbase + LA_OFF_SUB_CAPS);
                        }

                        self.a.mov_mr64(Reg::Rsp, OFF_BT_BASE, Reg::Rbx);
                        self.a.lea_rip_label(self.t0, miss_lbl);
                        self.a.mov_mr64(Reg::Rsp, OFF_MISS_RIP, self.t0);

                        // Cold hit/miss exit handlers
                        self.a.enter_cold();
                        self.a.bind_label(hit_lbl);
                        // Discard sub-backtrack frames & sub-undo records
                        self.a.mov_rm64(Reg::Rbx, Reg::Rsp, OFF_BT_BASE);
                        self.a.mov_rm64(Reg::Rbp, Reg::Rsp, fbase + LA_OFF_UNDO_PTR);
                        self.a.mov_rm64(self.r_pos, Reg::Rsp, fbase + LA_OFF_POS);
                        self.a.mov_rm64(self.t0, Reg::Rsp, fbase + LA_OFF_BT_BASE);
                        self.a.mov_mr64(Reg::Rsp, OFF_BT_BASE, self.t0);
                        self.a.mov_rm64(self.t0, Reg::Rsp, fbase + LA_OFF_MISS_RIP);
                        self.a.mov_mr64(Reg::Rsp, OFF_MISS_RIP, self.t0);
                        if sub_has_caps && num_caps > 0 {
                            self.a.mov_rm64(self.r_caps, Reg::Rsp, fbase + LA_OFF_CAPS_PTR);
                            if positive {
                                // Commit `sub_caps[2..]` into outer `caps_out` WITH outer undo logging!
                                let total_slots = 2 + num_caps * 2;
                                for sl in 2..total_slots {
                                    self.a.mov_rm32(
                                        self.t1,
                                        Reg::Rsp,
                                        fbase + LA_OFF_SUB_CAPS + (sl * 4) as i32,
                                    );
                                    self.emit_write_cap_slot(sl, self.t1);
                                }
                            }
                        }
                        self.a.jmp(if positive { after_lbl } else { on_la_fail });

                        self.a.bind_label(miss_lbl);
                        self.a.mov_rm64(Reg::Rbp, Reg::Rsp, fbase + LA_OFF_UNDO_PTR);
                        self.a.mov_rm64(self.r_pos, Reg::Rsp, fbase + LA_OFF_POS);
                        self.a.mov_rm64(self.t0, Reg::Rsp, fbase + LA_OFF_BT_BASE);
                        self.a.mov_mr64(Reg::Rsp, OFF_BT_BASE, self.t0);
                        self.a.mov_rm64(self.t0, Reg::Rsp, fbase + LA_OFF_MISS_RIP);
                        self.a.mov_mr64(Reg::Rsp, OFF_MISS_RIP, self.t0);
                        if sub_has_caps && num_caps > 0 {
                            self.a.mov_rm64(self.r_caps, Reg::Rsp, fbase + LA_OFF_CAPS_PTR);
                        }
                        self.a.jmp(if positive { on_la_fail } else { after_lbl });
                        self.a.leave_cold();

                        self.la_stack.push(LaRegion {
                            after_pc: after_pc as usize,
                            hit_lbl,
                            fail_lbl: self.global_fail_lbl,
                        });
                    }
                }
                AsciiInst::Lookbehind { .. } => {
                    unreachable!("variable-width Lookbehind excluded in pre-check");
                }
                AsciiInst::Match => {
                    self.a.jmp(match_lbl);
                }
            }
        }

        /// Emit helper-backed `LiteralAlt` (supports arbitrary branch count, `/i`, and non-prefix-free backtracking).
        fn emit_helper_lit_alt(&mut self, pc: usize, alt_idx: u16, fail: Label) {
            debug_assert!(!self.is_leaf);
            let arg_ptr = self.lit_alt_ptrs[alt_idx as usize];
            let alt = &self.re.ascii_literal_alts[alt_idx as usize];

            self.a.mov_r_imm64(Reg::Rdi, arg_ptr);
            self.a.mov_rr(Reg::Rsi, self.r_hay);
            self.a.mov_rr(Reg::Rdx, self.r_len);
            self.a.mov_rr(Reg::Rcx, self.r_pos);
            self.a.mov_r_imm32(Reg::R8, 0);
            self.a.call_abs(jit_literal_alt_next as *const () as usize);

            self.a.test_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::E, fail);

            if !alt.prefix_free {
                let no_bt = self.a.create_label();
                let alt_stub = self.a.create_label();
                let next_lbl = self.pc_labels[pc + 1];
                self.a.mov_rr(self.t1, Reg::Rax);
                self.a.shr_ri(self.t1, 32); // next_branch_idx
                self.a.mov32_rr(Reg::Rax, Reg::Rax); // matched_len (zero-extended)
                self.a.test32_rr(self.t1, self.t1);
                self.a.jcc(Cc::E, no_bt);

                self.a.lea(self.t2, Reg::Rbx, 64);
                self.a.cmp_rr(self.t2, Reg::Rbp);
                self.a.jcc(Cc::Ae, self.return_overflow_lbl);
                self.a.mov_mr64(Reg::Rbx, 0, self.r_pos); // orig_pos
                self.a.mov_mr64(Reg::Rbx, 8, self.t1); // next_branch
                self.a.mov_mr64(Reg::Rbx, 16, Reg::Rbp); // saved_undo_ptr
                self.a.lea_rip_label(self.t2, alt_stub);
                self.a.mov_mr64(Reg::Rbx, 24, self.t2);
                self.a.add_ri(Reg::Rbx, 32);

                self.a.enter_cold();
                self.a.bind_label(alt_stub);
                self.a.mov_r_imm64(Reg::Rdi, arg_ptr);
                self.a.mov_rr(Reg::Rsi, self.r_hay);
                self.a.mov_rr(Reg::Rdx, self.r_len);
                self.a.mov_rm64(Reg::Rcx, Reg::Rbx, -16); // orig_pos
                self.a.mov_rm64(Reg::R8, Reg::Rbx, -8); // start_branch
                self.a.call_abs(jit_literal_alt_next as *const () as usize);

                let alt_fail = self.a.create_label();
                self.a.test_rr(Reg::Rax, Reg::Rax);
                self.a.jcc(Cc::E, alt_fail);
                self.a.mov_rr(self.t1, Reg::Rax);
                self.a.shr_ri(self.t1, 32);
                self.a.mov32_rr(Reg::Rax, Reg::Rax);
                self.a.mov_rm64(self.r_pos, Reg::Rbx, -16);
                self.a.add_rr(self.r_pos, Reg::Rax);
                let alt_pop = self.a.create_label();
                self.a.test32_rr(self.t1, self.t1);
                self.a.jcc(Cc::E, alt_pop);
                self.a.mov_mr64(Reg::Rbx, -8, self.t1);
                self.a.add_ri(Reg::Rbx, 16);
                self.a.jmp(next_lbl);
                self.a.bind_label(alt_pop);
                self.a.sub_ri(Reg::Rbx, 16);
                self.a.jmp(next_lbl);
                self.a.bind_label(alt_fail);
                self.a.sub_ri(Reg::Rbx, 16);
                self.a.jmp(self.global_fail_lbl);
                self.a.leave_cold();

                self.a.bind_label(no_bt);
                self.a.add_rr(self.r_pos, Reg::Rax);
            } else {
                self.a.mov32_rr(Reg::Rax, Reg::Rax);
                self.a.add_rr(self.r_pos, Reg::Rax);
            }
        }
    }

    pub(super) fn compile_ascii_jit_x64(re: &CompiledRegexInner) -> Option<Arc<CompiledJitRegex>> {
        if let Some(ref key) = re.source_key {
            if let Some(cached) = lookup_cached_jit(key) {
                return Some(cached);
            }
        }
        // Fast reject before assembling x86-64 when this VM's per-isolate RegExp JIT budget is 0.
        if active_regexp_jit_budget() == 0 {
            return None;
        }
        if re.force_unicode_engine
            || re.ascii_code.is_empty()
            || re.ascii_code.len() > MAX_JIT_INSTS
            || re.ascii_num_loops > MAX_JIT_LOOPS
        {
            return None;
        }

        // Pre-validate all opcodes, lookahead nesting depth, and determine Leaf vs NFA mode.
        let mut needs_frame = !re.ascii_deterministic || re.ascii_num_loops > 0;
        let mut max_la_depth = 0usize;
        let mut has_cap_la = false;
        let mut la_ends: Vec<usize> = Vec::new();
        for (pc, &inst) in re.ascii_code.iter().enumerate() {
            while la_ends.last().is_some_and(|&end_pc| pc >= end_pc) {
                la_ends.pop();
            }
            match inst {
                AsciiInst::Lookbehind { .. } => return None,
                AsciiInst::Lookahead {
                    sub_pc,
                    after_pc,
                    sub_has_caps,
                    ..
                } => {
                    if sub_pc as usize != pc + 1 || (after_pc as usize) > re.ascii_code.len() {
                        return None;
                    }
                    needs_frame = true;
                    if sub_has_caps {
                        if re.num_captures > MAX_CAP_LA_CAPTURES {
                            return None;
                        }
                        has_cap_la = true;
                    }
                    la_ends.push(after_pc as usize);
                    max_la_depth = max_la_depth.max(la_ends.len());
                    if max_la_depth > MAX_LA_DEPTH {
                        return None;
                    }
                }
                AsciiInst::Split { .. }
                | AsciiInst::RepeatClassGreedy { .. }
                | AsciiInst::RepeatClassLazy { .. }
                | AsciiInst::RepeatClassLazyExt { .. }
                | AsciiInst::LoopInit(_)
                | AsciiInst::LoopHead { .. }
                | AsciiInst::LoopEnter { .. }
                | AsciiInst::LoopTail { .. } => {
                    needs_frame = true;
                }
                AsciiInst::LiteralAlt(idx) | AsciiInst::CapLiteralAlt { alt_idx: idx, .. } => {
                    if !can_inline_lit_alt(&re.ascii_literal_alts[idx as usize]) {
                        needs_frame = true;
                    }
                }
                AsciiInst::Literal { len, .. }
                | AsciiInst::LiteralIcase { len, .. }
                | AsciiInst::LiteralThenDigits { len, .. }
                | AsciiInst::CapLiteralThenDigits { len, .. }
                | AsciiInst::RepeatSpaceThenLiteral { len, .. }
                | AsciiInst::CapDigitsThenLiteral { len, .. } => {
                    if len > 64 {
                        needs_frame = true;
                    }
                }
                _ => {}
            }
        }

        let has_ssse3 = std::arch::is_x86_feature_detected!("ssse3");
        let is_leaf = !needs_frame;

        // 1. Pre-allocate pinned constant pool & helper argument boxes BEFORE emitting code!
        let pool = JitEmitter::prescan_constants(re, has_ssse3);
        let const_pool: Box<[u8]> = pool.data.clone().into_boxed_slice();
        let const_base = const_pool.as_ptr() as u64;

        let mut lazy_ext_args: Vec<Box<JitLazyExtArg>> = Vec::new();
        let mut lazy_ext_ptrs: Vec<u64> = vec![0u64; re.ascii_lazy_guards.len()];
        for &inst in &re.ascii_code {
            if let AsciiInst::RepeatClassLazyExt { cid, guard_idx, .. } = inst {
                let gi = guard_idx as usize;
                if lazy_ext_ptrs[gi] == 0 {
                    let b = Box::new(JitLazyExtArg {
                        guard: re.ascii_lazy_guards[gi].clone(),
                        set: re.ascii_classes[cid as usize],
                    });
                    lazy_ext_ptrs[gi] = (&*b as *const JitLazyExtArg) as u64;
                    lazy_ext_args.push(b);
                }
            }
        }

        let mut lit_alt_args: Vec<Box<JitLitAltArg>> = Vec::new();
        let mut lit_alt_ptrs: Vec<u64> = vec![0u64; re.ascii_literal_alts.len()];
        for &inst in &re.ascii_code {
            let idx_opt = match inst {
                AsciiInst::LiteralAlt(i) | AsciiInst::CapLiteralAlt { alt_idx: i, .. } => Some(i),
                _ => None,
            };
            if let Some(idx) = idx_opt {
                let ai = idx as usize;
                if !can_inline_lit_alt(&re.ascii_literal_alts[ai]) && lit_alt_ptrs[ai] == 0 {
                    let b = Box::new(JitLitAltArg {
                        alt: re.ascii_literal_alts[ai].clone(),
                        literals: re.ascii_literals.clone().into_boxed_slice(),
                    });
                    lit_alt_ptrs[ai] = (&*b as *const JitLitAltArg) as u64;
                    lit_alt_args.push(b);
                }
            }
        }

        // 2. Compute aligned NFA stack frame size (`frame_size % 16 == 8` so `rsp % 16 == 0`!)
        let la_frame_base = OFF_LOOPS + (re.ascii_num_loops as i32) * 16;
        let la_frame_stride = if has_cap_la {
            LA_FRAME_WITH_CAPS
        } else {
            LA_FRAME_NO_CAPS
        };
        let raw_frame = la_frame_base + (max_la_depth as i32) * la_frame_stride;
        let frame_size = ((raw_frame + 7 + 15) & !15) + 8; // guarantees `frame_size % 16 == 8`!
        debug_assert_eq!(frame_size % 16, 8);

        let mut a = Assembler::with_capacity(re.ascii_code.len() * 48 + 512);
        let mut pc_labels = Vec::with_capacity(re.ascii_code.len() + 1);
        for _ in 0..=re.ascii_code.len() {
            pc_labels.push(a.create_label());
        }
        let return_match_lbl = a.create_label();
        let return_miss_lbl = a.create_label();
        let return_overflow_lbl = a.create_label();
        let global_fail_lbl = a.create_label();
        let common_jump_stub = a.create_label();

        let (r_hay, r_len, r_pos, r_caps) = if is_leaf {
            (Reg::Rdi, Reg::Rsi, Reg::Rdx, Reg::Rcx)
        } else {
            (Reg::R12, Reg::R13, Reg::R15, Reg::R14)
        };

        let mut em = JitEmitter {
            re,
            a,
            has_ssse3,
            is_leaf,
            r_hay,
            r_len,
            r_pos,
            r_caps,
            t0: Reg::Rax,
            t1: Reg::R9,
            t2: Reg::R10,
            t3: Reg::R11,
            const_base,
            pool,
            lazy_ext_ptrs,
            lit_alt_ptrs,
            pc_labels,
            return_match_lbl,
            return_miss_lbl,
            return_overflow_lbl,
            global_fail_lbl,
            common_jump_stub,
            la_frame_base,
            la_frame_stride,
            la_stack: Vec::new(),
            in_cold: false,
        };

        // ---- Prologue ----
        if is_leaf {
            // Leaf Mode: ZERO pushes, ZERO stack frame! Save initial `start` (`rdx`) into `r8`.
            em.a.mov_rr(Reg::R8, Reg::Rdx);
        } else {
            em.a.push(Reg::Rbx);
            em.a.push(Reg::Rbp);
            em.a.push(Reg::R12);
            em.a.push(Reg::R13);
            em.a.push(Reg::R14);
            em.a.push(Reg::R15);
            em.a.sub_ri(Reg::Rsp, frame_size);

            em.a.mov_rr(Reg::R12, Reg::Rdi); // hay
            em.a.mov_rr(Reg::R13, Reg::Rsi); // len
            em.a.mov_rr(Reg::R15, Reg::Rdx); // pos = start
            em.a.mov_rr(Reg::R14, Reg::Rcx); // caps_out
            em.a.mov_rr(Reg::Rbx, Reg::R8); // bt_ptr = bt_buf
            em.a.lea(Reg::Rbp, Reg::R8, (JIT_BT_BUF_WORDS * 8) as i32); // undo_ptr = bt_buf_end

            em.a.mov_mr64(Reg::Rsp, OFF_BT_BASE, Reg::R8);
            em.a.mov_mr64(Reg::Rsp, OFF_START, Reg::Rdx);
            // Clamp negative (high-bit-set `usize`) `step_budget` to `i64::MAX` so raw FFI callers
            // passing `usize::MAX` never trip signed `jle` overflow!
            let budget_ok = em.a.create_label();
            em.a.test_rr(Reg::R9, Reg::R9);
            em.a.jcc(Cc::Ns, budget_ok);
            em.a.mov_r_imm64(Reg::R9, i64::MAX as u64);
            em.a.bind_label(budget_ok);
            em.a.mov_mr64(Reg::Rsp, OFF_BUDGET, Reg::R9);
            em.a.lea_rip_label(Reg::Rax, em.return_miss_lbl);
            em.a.mov_mr64(Reg::Rsp, OFF_MISS_RIP, Reg::Rax);

            // Initialize loop slots to `(0, usize::MAX)`
            for s in 0..re.ascii_num_loops {
                let loff = OFF_LOOPS + (s as i32) * 16;
                em.a.mov_mi64_sext(Reg::Rsp, loff, 0);
                em.a.mov_mi64_sext(Reg::Rsp, loff + 8, -1);
            }
        }

        // ---- Emit instructions `0..code.len()` (with straight-line Leaf Mode peepholes!) ----
        let n_insts = re.ascii_code.len();
        let mut pc = 0usize;
        while pc < n_insts {
            while em.la_stack.last().is_some_and(|top| pc >= top.after_pc) {
                em.la_stack.pop();
            }
            let lbl = em.pc_labels[pc];
            em.a.bind_label(lbl);
            let inst = re.ascii_code[pc];

            // Leaf-mode peephole 0: `\s+` + `CapRepeatDigitExact(3)` + `\s+` (e.g. `" 200 "`):
            // fuse 38 instructions & 10 branches into ONE 32-bit SWAR check (`' ' + 3 digits`)
            // + trailing `' ' + >0x20` check + `add pos, 5` (with cold fallback for tabs/multi-space)!
            if is_leaf && pc + 2 < n_insts {
                if let (
                    AsciiInst::RepeatSpacePossessive {
                        min: 1,
                        max: u32::MAX,
                    },
                    AsciiInst::CapRepeatDigitExact { cap, count: 3 },
                    AsciiInst::RepeatSpacePossessive {
                        min: 1,
                        max: u32::MAX,
                    },
                ) = (inst, re.ascii_code[pc + 1], re.ascii_code[pc + 2])
                {
                    let lbl1 = em.pc_labels[pc + 1];
                    let lbl2 = em.pc_labels[pc + 2];
                    em.a.bind_label(lbl1);
                    em.a.bind_label(lbl2);
                    let fail = em.cur_fail_lbl();
                    let s0 = 2 + (cap as usize) * 2;
                    let slow = em.a.create_label();
                    let done = em.a.create_label();

                    em.a.lea(em.t0, em.r_pos, 6);
                    em.a.cmp_rr(em.t0, em.r_len);
                    em.a.jcc(Cc::A, slow);

                    // 32-bit SWAR check: byte 0 == ' ' AND bytes 1..=3 are ASCII digits '0'..='9'
                    em.a.mov_rm32_sib(em.t0, em.r_hay, em.r_pos, 1, 0);
                    em.a.mov32_rr(em.t1, em.t0);
                    em.a.and32_ri(em.t1, 0xF0F0_F0FFu32 as i32);
                    em.a.xor32_ri(em.t1, 0x3030_3020i32);
                    em.a.add32_ri(em.t0, 0x0606_0600i32);
                    em.a.and32_ri(em.t0, 0xF0F0_F000u32 as i32);
                    em.a.xor32_ri(em.t0, 0x3030_3000i32);
                    em.a.or32_rr(em.t0, em.t1);
                    em.a.jcc(Cc::Ne, slow);

                    // Check trailing single `' '` followed by printable non-space (`> 0x20`)
                    em.a.movzx_rm8_sib(em.t0, em.r_hay, em.r_pos, 1, 4);
                    em.a.movzx_rm8_sib(em.t1, em.r_hay, em.r_pos, 1, 5);
                    em.a.cmp32_ri(em.t0, b' ' as i32);
                    em.a.jcc(Cc::Ne, slow);
                    em.a.cmp32_ri(em.t1, 0x20);
                    em.a.jcc(Cc::Be, slow);

                    em.a.lea(em.t0, em.r_pos, 1);
                    em.a.mov_mr32(em.r_caps, (s0 * 4) as i32, em.t0);
                    em.a.lea(em.t1, em.r_pos, 4);
                    em.a.mov_mr32(em.r_caps, ((s0 + 1) * 4) as i32, em.t1);
                    em.a.add_ri(em.r_pos, 5);

                    em.a.enter_cold();
                    em.in_cold = true;
                    em.a.bind_label(slow);
                    em.emit_skip_space_possessive(1, u32::MAX, fail);
                    em.a.mov_mr32(em.r_caps, (s0 * 4) as i32, em.r_pos);
                    em.emit_match_exact_class(AsciiSet::DIGITS, 3, fail);
                    em.a.mov_mr32(em.r_caps, ((s0 + 1) * 4) as i32, em.r_pos);
                    em.emit_skip_space_possessive(1, u32::MAX, fail);
                    em.a.jmp(done);
                    em.in_cold = false;
                    em.a.leave_cold();

                    em.a.bind_label(done);
                    pc += 3;
                    continue;
                }
            }

            // Leaf-mode peephole 1: `\s+` immediately followed by `CapByteThenClassPossessive`
            // with `byte > 0x20 && min == 1` (e.g. `\s+(\/[^\s?]+)`): fuse `' ' + byte` into
            // a single 16-bit load + compare with cold fallback!
            if is_leaf && pc + 1 < n_insts {
                if let (
                    AsciiInst::RepeatSpacePossessive {
                        min: 1,
                        max: u32::MAX,
                    },
                    AsciiInst::CapByteThenClassPossessive {
                        cap,
                        byte,
                        cid,
                        min: 1,
                    },
                ) = (inst, re.ascii_code[pc + 1])
                {
                    if byte > 0x20 {
                        let next_lbl = em.pc_labels[pc + 1];
                        em.a.bind_label(next_lbl);
                        let fail = em.cur_fail_lbl();
                        let s0 = 2 + (cap as usize) * 2;
                        let slow_prefix = em.a.create_label();
                        let after_prefix = em.a.create_label();

                        // Need at least 3 bytes (`' ' + byte + 1 class byte`).
                        em.a.lea(em.t0, em.r_pos, 3);
                        em.a.cmp_rr(em.t0, em.r_len);
                        em.a.jcc(Cc::A, fail);

                        let exp16 = u16::from_ne_bytes([b' ', byte]) as i32;
                        em.a.movzx_rm16_sib(em.t0, em.r_hay, em.r_pos, 1, 0);
                        em.a.cmp32_ri(em.t0, exp16);
                        em.a.jcc(Cc::Ne, slow_prefix);
                        em.a.add_ri(em.r_pos, 1);
                        em.a.mov_mr32(em.r_caps, (s0 * 4) as i32, em.r_pos);
                        em.a.add_ri(em.r_pos, 1);

                        em.a.enter_cold();
                        em.in_cold = true;
                        em.a.bind_label(slow_prefix);
                        em.emit_skip_space_possessive(1, u32::MAX, fail);
                        em.a.cmp_rr(em.r_pos, em.r_len);
                        em.a.jcc(Cc::Ae, fail);
                        em.a.movzx_rm8_sib(em.t0, em.r_hay, em.r_pos, 1, 0);
                        em.a.cmp32_ri(em.t0, byte as i32);
                        em.a.jcc(Cc::Ne, fail);
                        em.a.mov_mr32(em.r_caps, (s0 * 4) as i32, em.r_pos);
                        em.a.add_ri(em.r_pos, 1);
                        em.a.jmp(after_prefix);
                        em.in_cold = false;
                        em.a.leave_cold();

                        em.a.bind_label(after_prefix);
                        let set = re.ascii_classes[cid as usize];
                        em.emit_scan_class_while(em.r_pos, em.r_len, set);
                        em.a.lea(em.t0, em.r_pos, -1);
                        em.a.cmp_rm32(em.t0, em.r_caps, (s0 * 4) as i32);
                        em.a.jcc(Cc::Be, fail);
                        em.a.mov_mr32(em.r_caps, ((s0 + 1) * 4) as i32, em.r_pos);

                        pc += 2;
                        continue;
                    }
                }
                // Leaf-mode peephole 2: `CapLiteralThenDigits` immediately followed by `MatchAtEnd`
                // (e.g. `(u_\d+)$`): verify `pos + len + min <= r_len`, match literal, verify ALL
                // remaining bytes up to `r_len` are digits, and jump straight to `return_match_lbl`!
                if let (
                    AsciiInst::CapLiteralThenDigits { cap, off, len, min },
                    AsciiInst::MatchAtEnd,
                ) = (inst, re.ascii_code[pc + 1])
                {
                    if len <= 64 {
                        let next_lbl = em.pc_labels[pc + 1];
                        em.a.bind_label(next_lbl);
                        let fail = em.cur_fail_lbl();
                        let s0 = 2 + (cap as usize) * 2;
                        let l = len as usize;
                        em.a.lea(em.t0, em.r_pos, (l + min as usize) as i32);
                        em.a.cmp_rr(em.t0, em.r_len);
                        em.a.jcc(Cc::A, fail);
                        em.a.mov_mr32(em.r_caps, (s0 * 4) as i32, em.r_pos);
                        let slice = &re.ascii_literals[off as usize..off as usize + l];
                        em.emit_match_slice_inline(slice, false, fail);
                        em.a.add_ri(em.r_pos, l as i32);
                        let dig_lp = em.a.create_label();
                        let dig_done = em.a.create_label();
                        em.a.bind_label(dig_lp);
                        em.a.cmp_rr(em.r_pos, em.r_len);
                        em.a.jcc(Cc::Ae, dig_done);
                        em.a.movzx_rm8_sib(em.t0, em.r_hay, em.r_pos, 1, 0);
                        em.a.sub32_ri(em.t0, b'0' as i32);
                        em.a.cmp32_ri(em.t0, 9);
                        em.a.jcc(Cc::A, fail);
                        em.a.add_ri(em.r_pos, 1);
                        em.a.jmp(dig_lp);
                        em.a.bind_label(dig_done);
                        em.a.mov_mr32(em.r_caps, ((s0 + 1) * 4) as i32, em.r_pos);
                        em.a.jmp(em.return_match_lbl);

                        pc += 2;
                        continue;
                    }
                }
            }

            em.emit_inst(pc, inst);
            pc += 1;
        }
        let end_lbl = em.pc_labels[n_insts];
        em.a.bind_label(end_lbl);

        // Safety invariant: every constant referenced during emission MUST have been pre-allocated
        // in `const_pool` so `const_base + off` is strictly in-bounds.
        if em.pool.data.len() != const_pool.len() {
            debug_assert_eq!(em.pool.data.len(), const_pool.len());
            return None;
        }

        // ---- Epilogues & Shared Backtracking Dispatcher ----
        if is_leaf {
            em.a.bind_label(em.return_match_lbl);
            em.a.mov_mr32(Reg::Rcx, 0, Reg::R8); // caps_out[0] = start
            em.a.mov_mr32(Reg::Rcx, 4, Reg::Rdx); // caps_out[1] = pos (end)
            em.a.mov_r_imm32(Reg::Rax, 1);
            em.a.ret();

            em.a.bind_label(em.return_miss_lbl);
            em.a.xor32_rr(Reg::Rax, Reg::Rax);
            em.a.ret();

            // Bind unused NFA labels cleanly so `finish()` succeeds
            em.a.enter_cold();
            em.a.bind_label(em.return_overflow_lbl);
            em.a.bind_label(em.global_fail_lbl);
            em.a.bind_label(em.common_jump_stub);
            em.a.leave_cold();
        } else {
            em.a.bind_label(em.return_match_lbl);
            em.a.mov_rm32(Reg::Rax, Reg::Rsp, OFF_START);
            em.a.mov_mr32(Reg::R14, 0, Reg::Rax); // caps_out[0] = start
            em.a.mov_mr32(Reg::R14, 4, Reg::R15); // caps_out[1] = pos (end)
            em.a.mov_r_imm32(Reg::Rax, 1);
            em.a.add_ri(Reg::Rsp, frame_size);
            em.a.pop(Reg::R15);
            em.a.pop(Reg::R14);
            em.a.pop(Reg::R13);
            em.a.pop(Reg::R12);
            em.a.pop(Reg::Rbp);
            em.a.pop(Reg::Rbx);
            em.a.ret();

            em.a.bind_label(em.return_miss_lbl);
            em.a.xor32_rr(Reg::Rax, Reg::Rax);
            em.a.add_ri(Reg::Rsp, frame_size);
            em.a.pop(Reg::R15);
            em.a.pop(Reg::R14);
            em.a.pop(Reg::R13);
            em.a.pop(Reg::R12);
            em.a.pop(Reg::Rbp);
            em.a.pop(Reg::Rbx);
            em.a.ret();

            em.a.enter_cold();

            em.a.bind_label(em.return_overflow_lbl);
            em.a.mov_r_imm32(Reg::Rax, (-1i32) as u32);
            em.a.add_ri(Reg::Rsp, frame_size);
            em.a.pop(Reg::R15);
            em.a.pop(Reg::R14);
            em.a.pop(Reg::R13);
            em.a.pop(Reg::R12);
            em.a.pop(Reg::Rbp);
            em.a.pop(Reg::Rbx);
            em.a.ret();

            // Shared direct-threaded backtrack dispatcher!
            em.a.bind_label(em.global_fail_lbl);
            let do_pop = em.a.create_label();
            em.a.cmp_rm64(Reg::Rbx, Reg::Rsp, OFF_BT_BASE);
            em.a.jcc(Cc::Ne, do_pop);
            em.a.mov_rm64(Reg::Rax, Reg::Rsp, OFF_MISS_RIP);
            em.a.jmp_r(Reg::Rax);

            em.a.bind_label(do_pop);
            em.a.add_m64_i(Reg::Rsp, OFF_BUDGET, -1);
            em.a.jcc(Cc::Le, em.return_overflow_lbl);

            em.a.sub_ri(Reg::Rbx, 16);
            em.a.mov_rm64(Reg::Rax, Reg::Rbx, 8); // resume_rip
            em.a.mov_rm64(Reg::Rcx, Reg::Rbx, 0); // target saved_undo_ptr

            // Unwind undo records while `rbp < rcx`
            let unwind_loop = em.a.create_label();
            let unwind_done = em.a.create_label();
            let undo_loop_rec = em.a.create_label();
            em.a.cmp_rr(Reg::Rbp, Reg::Rcx);
            em.a.jcc(Cc::Ae, unwind_done);

            em.a.bind_label(unwind_loop);
            em.a.mov_rm64(Reg::Rdx, Reg::Rbp, 0);
            em.a.add_ri(Reg::Rbp, 8);
            em.a.test_rr(Reg::Rdx, Reg::Rdx);
            em.a.jcc(Cc::S, undo_loop_rec); // bit 63 == 1 => Loop Undo!
            // Capture Undo: high 32 = slot_idx, low 32 = old i32
            em.a.mov_rr(Reg::R8, Reg::Rdx);
            em.a.shr_ri(Reg::R8, 32);
            em.a.mov_mr32_sib(Reg::R14, Reg::R8, 4, 0, Reg::Rdx);
            em.a.cmp_rr(Reg::Rbp, Reg::Rcx);
            em.a.jcc(Cc::B, unwind_loop);
            em.a.jmp(unwind_done);

            // Loop Undo: `rdx & 0xFFFF` = loop slot, `[rbp]` = old_count, `[rbp+8]` = old_start_pos
            em.a.bind_label(undo_loop_rec);
            em.a.and32_ri(Reg::Rdx, 0xFFFF);
            em.a.shl_ri(Reg::Rdx, 4); // slot * 16
            em.a.lea(Reg::Rdi, Reg::Rsp, OFF_LOOPS);
            em.a.mov_rm64(Reg::R8, Reg::Rbp, 0);
            em.a.mov_mr64_sib(Reg::Rdi, Reg::Rdx, 1, 0, Reg::R8);
            em.a.mov_rm64(Reg::R8, Reg::Rbp, 8);
            em.a.mov_mr64_sib(Reg::Rdi, Reg::Rdx, 1, 8, Reg::R8);
            em.a.add_ri(Reg::Rbp, 16);
            em.a.cmp_rr(Reg::Rbp, Reg::Rcx);
            em.a.jcc(Cc::B, unwind_loop);

            em.a.bind_label(unwind_done);
            em.a.jmp_r(Reg::Rax);

            // Common `Jump` backtrack frame resume stub (`[alt_rip, saved_pos]`)
            em.a.bind_label(em.common_jump_stub);
            em.a.sub_ri(Reg::Rbx, 16);
            em.a.mov_rm64(Reg::R15, Reg::Rbx, 8); // restore pos
            em.a.mov_rm64(Reg::Rax, Reg::Rbx, 0); // alt_rip
            em.a.jmp_r(Reg::Rax);

            em.a.leave_cold();
        }

        let code = em.a.finish().ok()?;
        let code_bytes = code.len();
        let has_backrefs = re
            .ascii_code
            .iter()
            .any(|i| matches!(i, AsciiInst::Backref { .. }));
        emit_and_cache_global_jit(&code, re.source_key.as_ref(), |entry_ptr| {
            // SAFETY: `entry_ptr` points to 16-byte aligned `PROT_READ|PROT_WRITE|PROT_EXEC` memory
            // containing our valid SysV AMD64 function.
            let entry: JitRegexFn = unsafe { std::mem::transmute(entry_ptr) };
            CompiledJitRegex {
                entry,
                all_caps_written: is_leaf && re.ascii_linear_all_caps_written,
                is_leaf,
                has_backrefs,
                num_captures: re.num_captures,
                code_bytes,
                _const_pool: const_pool,
                _lazy_ext_args: lazy_ext_args,
                _lit_alt_args: lit_alt_args,
            }
        })
    }
}

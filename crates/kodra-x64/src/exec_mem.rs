//! Pure-Rust executable memory slab allocator for x86-64 Unix targets (zero external deps).
//!
//! Allocates 64 KiB `PROT_READ | PROT_WRITE | PROT_EXEC` anonymous mappings via libc `mmap`,
//! bump-allocates 16-byte aligned functions, and cleanly `munmap`s every slab on `Drop`.

use std::ptr;

const SLAB_SIZE: usize = 2 * 1024 * 1024;
const PAGE_SIZE: usize = 4096;
const FN_ALIGN: usize = 16;

/// Hard per-VM cap on mapped executable memory (32 MiB) preventing unbounded RWX slab growth
/// under repeated `eval` / `new Function` or polymorphic compilation.
pub const MAX_EXEC_MEM_BYTES: usize = 32 * 1024 * 1024;

const PROT_READ: i32 = 1;
const PROT_WRITE: i32 = 2;
const PROT_EXEC: i32 = 4;

const MAP_PRIVATE: i32 = 0x02;

#[cfg(target_os = "linux")]
const MAP_ANONYMOUS: i32 = 0x20;
#[cfg(target_os = "linux")]
const MADV_NOHUGEPAGE: i32 = 15;
#[cfg(not(target_os = "linux"))]
const MAP_ANONYMOUS: i32 = 0x1000;

unsafe extern "C" {
    fn mmap(
        addr: *mut u8,
        length: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: isize,
    ) -> *mut u8;
    fn munmap(addr: *mut u8, length: usize) -> i32;
    #[cfg(target_os = "linux")]
    fn madvise(addr: *mut u8, length: usize, advice: i32) -> i32;
}

struct Slab {
    ptr: *mut u8,
    len: usize,
    used: usize,
}

/// Bump-allocating executable code buffer backed by `mmap` slabs.
pub struct ExecMem {
    slabs: Vec<Slab>,
    initial_slab_bytes: usize,
    max_bytes: usize,
}

// SAFETY: `ExecMem` exclusively owns its anonymous `PROT_READ|PROT_WRITE|PROT_EXEC` `mmap` slabs.
// Moving it across threads (or sharing it behind a `Mutex` in a process-wide `SharedJitCodePool`)
// is sound because slabs are append-only while live and only `munmap`ped when `ExecMem` drops.
unsafe impl Send for ExecMem {}

impl Default for ExecMem {
    fn default() -> Self {
        Self::new()
    }
}

impl ExecMem {
    pub fn new() -> Self {
        Self::with_max_bytes(MAX_EXEC_MEM_BYTES)
    }

    /// Create an `ExecMem` allocator with a custom hard byte cap (rounded down to page multiples).
    pub fn with_max_bytes(max_bytes: usize) -> Self {
        Self::with_progressive_slabs(SLAB_SIZE, max_bytes)
    }

    /// Create an `ExecMem` allocator whose first slab starts at `initial_slab_bytes` (aligned to
    /// `PAGE_SIZE`, capped at `SLAB_SIZE`) and grows progressively (`4x` per slab up to `SLAB_SIZE`)
    /// up to `max_bytes`. Ideal for private per-VM fallback allocators when a shared pool handles
    /// normal code emission so rare trampolines map 64 KiB instead of 2 MiB per VM.
    pub fn with_progressive_slabs(initial_slab_bytes: usize, max_bytes: usize) -> Self {
        let init = align_up(initial_slab_bytes.max(PAGE_SIZE), PAGE_SIZE).min(SLAB_SIZE);
        Self {
            slabs: Vec::new(),
            initial_slab_bytes: init,
            max_bytes,
        }
    }

    /// Total mapped executable bytes across all slabs.
    #[inline]
    pub fn mapped_bytes(&self) -> usize {
        self.slabs.iter().map(|s| s.len).sum()
    }

    /// Returns `(base_ptr, remaining_bytes)` of the active executable slab, if any.
    #[inline]
    pub fn current_slab_info(&self) -> Option<(*const u8, usize)> {
        self.slabs.last().map(|s| {
            let aligned = align_up(s.used, FN_ALIGN);
            (s.ptr as *const u8, s.len.saturating_sub(aligned))
        })
    }

    /// Copy `code` into 16-byte aligned executable memory and return its entry pointer.
    pub fn emit_code(&mut self, code: &[u8]) -> Result<*const u8, String> {
        self.emit_two_slices(code, &[])
    }

    /// Copy `hot` followed immediately by `cold` into a single 16-byte aligned executable region
    /// without allocating or merging an intermediate `Vec<u8>`.
    pub fn emit_two_slices(&mut self, hot: &[u8], cold: &[u8]) -> Result<*const u8, String> {
        let total = hot.len().checked_add(cold.len()).ok_or_else(|| {
            "ExecMem slice length overflow".to_string()
        })?;
        let len = total.max(1);
        if let Some(last) = self.slabs.last_mut() {
            let aligned = align_up(last.used, FN_ALIGN);
            if aligned.checked_add(len).is_some_and(|end| end <= last.len) {
                let dst = unsafe { last.ptr.add(aligned) };
                unsafe {
                    if !hot.is_empty() {
                        ptr::copy_nonoverlapping(hot.as_ptr(), dst, hot.len());
                    }
                    if !cold.is_empty() {
                        ptr::copy_nonoverlapping(cold.as_ptr(), dst.add(hot.len()), cold.len());
                    }
                }
                last.used = aligned + len;
                return Ok(dst as *const u8);
            }
        }

        let mapped_now = self.mapped_bytes();
        let remaining_pages = self.max_bytes.saturating_sub(mapped_now) & !(PAGE_SIZE - 1);
        let min_slab = align_up(len, PAGE_SIZE);
        if min_slab > remaining_pages {
            return Err(format!(
                "ExecMem hard byte cap exceeded ({mapped_now} + {min_slab} > {})",
                self.max_bytes
            ));
        }
        let target_slab = match self.slabs.len() {
            0 => self.initial_slab_bytes,
            1 => self.initial_slab_bytes.saturating_mul(4).min(SLAB_SIZE),
            2 => self.initial_slab_bytes.saturating_mul(16).min(SLAB_SIZE),
            _ => SLAB_SIZE,
        };
        let slab_len = target_slab.min(remaining_pages).max(min_slab);
        let mapped = unsafe {
            mmap(
                ptr::null_mut(),
                slab_len,
                PROT_READ | PROT_WRITE | PROT_EXEC,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if mapped.is_null() || (mapped as usize) == usize::MAX {
            return Err(format!("mmap({slab_len}) failed for baseline JIT code"));
        }
        #[cfg(target_os = "linux")]
        unsafe {
            // Prevent Linux THP=always from backing a ~16 KiB JIT slab with a
            // 2 MiB resident huge page (saves ~94 MiB RSS across 48 pooled VMs
            // while keeping the 2 MiB contiguous VA intact for rel32 jumps).
            let _ = madvise(mapped, slab_len, MADV_NOHUGEPAGE);
        }
        unsafe {
            if !hot.is_empty() {
                ptr::copy_nonoverlapping(hot.as_ptr(), mapped, hot.len());
            }
            if !cold.is_empty() {
                ptr::copy_nonoverlapping(cold.as_ptr(), mapped.add(hot.len()), cold.len());
            }
        }
        self.slabs.push(Slab {
            ptr: mapped,
            len: slab_len,
            used: len,
        });
        Ok(mapped as *const u8)
    }

    /// Total bytes currently allocated across all executable slabs.
    pub fn total_bytes(&self) -> usize {
        self.slabs.iter().map(|s| s.used).sum()
    }
}

impl Drop for ExecMem {
    fn drop(&mut self) {
        for slab in self.slabs.drain(..) {
            unsafe {
                munmap(slab.ptr, slab.len);
            }
        }
    }
}

#[inline(always)]
const fn align_up(v: usize, align: usize) -> usize {
    (v + (align - 1)) & !(align - 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exec_mem_enforces_hard_byte_cap_cleanly() {
        let mut mem = ExecMem::with_max_bytes(16 * 1024);
        let chunk = vec![0x90u8; 4096];
        // Four 4 KiB chunks fit within 16 KiB cap (first slab maps 16 KiB directly).
        for _ in 0..4 {
            assert!(mem.emit_code(&chunk).is_ok());
        }
        assert_eq!(mem.mapped_bytes(), 16 * 1024);
        // Next allocation must fail cleanly with Err rather than panicking or growing unbounded.
        let err = mem.emit_code(&chunk).expect_err("cap must reject overflow");
        assert!(err.contains("cap exceeded"), "unexpected err: {err}");
    }

    #[test]
    fn exec_mem_progressive_slabs_start_small_and_grow() {
        let mut mem = ExecMem::with_progressive_slabs(64 * 1024, MAX_EXEC_MEM_BYTES);
        let tiny = [0xC3u8; 64];
        assert!(mem.emit_code(&tiny).is_ok());
        assert_eq!(mem.mapped_bytes(), 64 * 1024);
        // Overflow first 64 KiB slab -> second slab maps 256 KiB (total 320 KiB).
        let big = vec![0x90u8; 64 * 1024];
        assert!(mem.emit_code(&big).is_ok());
        assert_eq!(mem.mapped_bytes(), (64 + 256) * 1024);
    }
}

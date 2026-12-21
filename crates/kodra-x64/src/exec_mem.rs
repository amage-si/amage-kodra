//! Pure-Rust executable memory slab allocator for x86-64 Unix targets (zero external deps).
//!
//! Allocates 64 KiB `PROT_READ | PROT_WRITE | PROT_EXEC` anonymous mappings via libc `mmap`,
//! bump-allocates 16-byte aligned functions, and cleanly `munmap`s every slab on `Drop`.

use std::ptr;

const SLAB_SIZE: usize = 2 * 1024 * 1024;
const PAGE_SIZE: usize = 4096;
const FN_ALIGN: usize = 16;

const PROT_READ: i32 = 1;
const PROT_WRITE: i32 = 2;
const PROT_EXEC: i32 = 4;

const MAP_PRIVATE: i32 = 0x02;

#[cfg(target_os = "linux")]
const MAP_ANONYMOUS: i32 = 0x20;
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
}

struct Slab {
    ptr: *mut u8,
    len: usize,
    used: usize,
}

/// Bump-allocating executable code buffer backed by `mmap` slabs.
pub struct ExecMem {
    slabs: Vec<Slab>,
}

impl Default for ExecMem {
    fn default() -> Self {
        Self::new()
    }
}

impl ExecMem {
    pub fn new() -> Self {
        Self { slabs: Vec::new() }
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
        let len = code.len().max(1);
        if let Some(last) = self.slabs.last_mut() {
            let aligned = align_up(last.used, FN_ALIGN);
            if aligned.checked_add(len).is_some_and(|end| end <= last.len) {
                let dst = unsafe { last.ptr.add(aligned) };
                unsafe {
                    ptr::copy_nonoverlapping(code.as_ptr(), dst, code.len());
                }
                last.used = aligned + len;
                return Ok(dst as *const u8);
            }
        }

        let slab_len = if len <= SLAB_SIZE {
            SLAB_SIZE
        } else {
            align_up(len, PAGE_SIZE)
        };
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
        unsafe {
            ptr::copy_nonoverlapping(code.as_ptr(), mapped, code.len());
        }
        self.slabs.push(Slab {
            ptr: mapped,
            len: slab_len,
            used: len,
        });
        Ok(mapped as *const u8)
    }

    /// Total bytes currently allocated across all executable slabs.
    #[allow(dead_code)]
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

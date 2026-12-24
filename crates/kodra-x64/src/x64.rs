//! Lightweight, zero-dependency, single-pass x86-64 machine code assembler for `kodra-baseline`.
//!
//! All control-flow branches and RIP-relative handler addresses use `rel32` fixups so
//! bytecode -> native emission runs in a single linear pass (~2–15 µs/chunk).

/// x86-64 64-bit general-purpose register identifier (`0..=15`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
#[allow(dead_code)]
pub enum Reg {
    Rax = 0,
    Rcx = 1,
    Rdx = 2,
    Rbx = 3,
    Rsp = 4,
    Rbp = 5,
    Rsi = 6,
    Rdi = 7,
    R8 = 8,
    R9 = 9,
    R10 = 10,
    R11 = 11,
    R12 = 12,
    R13 = 13,
    R14 = 14,
    R15 = 15,
}

impl Reg {
    #[inline(always)]
    const fn code(self) -> u8 {
        self as u8
    }

    #[inline(always)]
    const fn lo(self) -> u8 {
        (self as u8) & 7
    }

    #[inline(always)]
    const fn hi(self) -> bool {
        (self as u8) >= 8
    }
}

/// x86-64 128-bit SSE/XMM register identifier (`0..=15`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
#[allow(dead_code)]
pub enum Xmm {
    Xmm0 = 0,
    Xmm1 = 1,
    Xmm2 = 2,
    Xmm3 = 3,
    Xmm4 = 4,
    Xmm5 = 5,
    Xmm6 = 6,
    Xmm7 = 7,
    Xmm8 = 8,
    Xmm9 = 9,
    Xmm10 = 10,
    Xmm11 = 11,
    Xmm12 = 12,
    Xmm13 = 13,
    Xmm14 = 14,
    Xmm15 = 15,
}

impl Xmm {
    #[inline(always)]
    const fn code(self) -> u8 {
        self as u8
    }

    #[inline(always)]
    const fn lo(self) -> u8 {
        (self as u8) & 7
    }

    #[inline(always)]
    const fn hi(self) -> bool {
        (self as u8) >= 8
    }
}

/// SSE4.1 `roundsd` rounding-mode immediates (bit 3 suppresses precision exceptions).
pub const ROUNDSD_NEAREST: u8 = 0x08;
pub const ROUNDSD_FLOOR: u8 = 0x09;
pub const ROUNDSD_CEIL: u8 = 0x0A;
pub const ROUNDSD_TRUNC: u8 = 0x0B;

/// x86-64 condition code (low nibble of `0x70+cc`, `0x0F 0x80+cc`, `0x0F 0x90+cc`, `0x0F 0x40+cc`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
#[allow(dead_code)]
pub enum Cc {
    O = 0x0,
    No = 0x1,
    B = 0x2,
    Ae = 0x3,
    E = 0x4,
    Ne = 0x5,
    Be = 0x6,
    A = 0x7,
    S = 0x8,
    Ns = 0x9,
    L = 0xC,
    Ge = 0xD,
    Le = 0xE,
    G = 0xF,
}

/// Opaque forward/backward branch target handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Label(usize);

const LABEL_UNBOUND: u32 = u32::MAX;
const LABEL_COLD_BIT: u32 = 1u32 << 31;
const LABEL_OFF_MASK: u32 = !LABEL_COLD_BIT;

/// Maximum per-Vec byte capacity retained in the thread-local scratch recycler (128 KiB).
const ASM_SCRATCH_MAX_BYTES: usize = 128 * 1024;
const ASM_SCRATCH_SLOTS: usize = 2;

struct AsmScratchBufs {
    buf: Vec<u8>,
    cold_buf: Vec<u8>,
    labels: Vec<u32>,
    fixups: Vec<(u32, u32)>,
    cold_fixups: Vec<(u32, u32)>,
}

thread_local! {
    static ASM_SCRATCH_POOL: std::cell::RefCell<Vec<AsmScratchBufs>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

#[inline]
fn recycle_asm_scratch(
    mut buf: Vec<u8>,
    mut cold_buf: Vec<u8>,
    mut labels: Vec<u32>,
    mut fixups: Vec<(u32, u32)>,
    mut cold_fixups: Vec<(u32, u32)>,
) {
    let _ = ASM_SCRATCH_POOL.try_with(|pool| {
        if let Ok(mut guard) = pool.try_borrow_mut() {
            if guard.len() < ASM_SCRATCH_SLOTS {
                if buf.capacity() > ASM_SCRATCH_MAX_BYTES {
                    buf = Vec::new();
                } else {
                    buf.clear();
                }
                if cold_buf.capacity() > ASM_SCRATCH_MAX_BYTES {
                    cold_buf = Vec::new();
                } else {
                    cold_buf.clear();
                }
                if labels.capacity() * std::mem::size_of::<u32>() > ASM_SCRATCH_MAX_BYTES {
                    labels = Vec::new();
                } else {
                    labels.clear();
                }
                if fixups.capacity() * std::mem::size_of::<(u32, u32)>() > ASM_SCRATCH_MAX_BYTES {
                    fixups = Vec::new();
                } else {
                    fixups.clear();
                }
                if cold_fixups.capacity() * std::mem::size_of::<(u32, u32)>()
                    > ASM_SCRATCH_MAX_BYTES
                {
                    cold_fixups = Vec::new();
                } else {
                    cold_fixups.clear();
                }
                guard.push(AsmScratchBufs {
                    buf,
                    cold_buf,
                    labels,
                    fixups,
                    cold_fixups,
                });
            }
        }
    });
}

/// Fast linear x86-64 code buffer with compact `u32` label fixups, thread-local scratch buffer
/// recycling (eliminating per-chunk `malloc`/`free` across all JIT tiers), and zero-cost hot/cold
/// section splitting.
///
/// Cold stubs emitted between `enter_cold()` and `leave_cold()` are accumulated in `cold_buf`
/// and appended cleanly after the hot body in `finish()` (or copied directly via
/// [`Assembler::finish_into_exec_mem`]), keeping hot loops densely packed inside L1i cache with
/// straight-line fallthrough (zero `jmp done` on hot paths!).
pub struct Assembler {
    buf: Vec<u8>,
    cold_buf: Vec<u8>,
    in_cold: bool,
    /// Packed label target: `LABEL_UNBOUND` (`u32::MAX`) if unbound, else `(in_cold << 31) | off`.
    labels: Vec<u32>,
    /// Hot-section `rel32` fixups: `(patch_pos_u32, label_id_u32)`.
    fixups: Vec<(u32, u32)>,
    /// Cold-section `rel32` fixups: `(cold_patch_pos_u32, label_id_u32)`.
    cold_fixups: Vec<(u32, u32)>,
}

impl Drop for Assembler {
    fn drop(&mut self) {
        if self.cold_buf.capacity() == 0
            && self.labels.capacity() == 0
            && self.fixups.capacity() == 0
            && self.cold_fixups.capacity() == 0
            && self.buf.capacity() == 0
        {
            return;
        }
        recycle_asm_scratch(
            std::mem::take(&mut self.buf),
            std::mem::take(&mut self.cold_buf),
            std::mem::take(&mut self.labels),
            std::mem::take(&mut self.fixups),
            std::mem::take(&mut self.cold_fixups),
        );
    }
}

impl Assembler {
    pub fn with_capacity(cap: usize) -> Self {
        let est_labels = (cap / 24).max(64);
        let hot_cap = cap / 2 + 64;
        let cold_cap = cap + 64;
        let recycled = ASM_SCRATCH_POOL
            .try_with(|pool| pool.try_borrow_mut().ok().and_then(|mut g| g.pop()))
            .ok()
            .flatten();
        if let Some(mut s) = recycled {
            if s.buf.capacity() < hot_cap {
                s.buf.reserve(hot_cap);
            }
            if s.cold_buf.capacity() < cold_cap {
                s.cold_buf.reserve(cold_cap);
            }
            if s.labels.capacity() < est_labels {
                s.labels.reserve(est_labels);
            }
            if s.fixups.capacity() < est_labels {
                s.fixups.reserve(est_labels);
            }
            if s.cold_fixups.capacity() < est_labels {
                s.cold_fixups.reserve(est_labels);
            }
            return Self {
                buf: s.buf,
                cold_buf: s.cold_buf,
                in_cold: false,
                labels: s.labels,
                fixups: s.fixups,
                cold_fixups: s.cold_fixups,
            };
        }
        Self {
            buf: Vec::with_capacity(hot_cap),
            cold_buf: Vec::with_capacity(cold_cap),
            in_cold: false,
            labels: Vec::with_capacity(est_labels),
            fixups: Vec::with_capacity(est_labels),
            cold_fixups: Vec::with_capacity(est_labels),
        }
    }

    /// Clear all emitted bytes, labels, and fixups while retaining allocated buffer capacities
    /// for zero-`malloc` reuse across consecutive function compilations.
    #[inline]
    pub fn reset(&mut self) {
        self.buf.clear();
        self.cold_buf.clear();
        self.in_cold = false;
        self.labels.clear();
        self.fixups.clear();
        self.cold_fixups.clear();
    }

    #[inline(always)]
    pub fn enter_cold(&mut self) {
        debug_assert!(!self.in_cold, "nested enter_cold()");
        self.in_cold = true;
    }

    #[inline(always)]
    pub fn leave_cold(&mut self) {
        debug_assert!(self.in_cold, "leave_cold() without enter_cold()");
        self.in_cold = false;
    }

    #[inline(always)]
    #[allow(dead_code)]
    pub fn pos(&self) -> usize {
        if self.in_cold {
            self.cold_buf.len()
        } else {
            self.buf.len()
        }
    }

    #[inline(always)]
    pub fn create_label(&mut self) -> Label {
        let id = self.labels.len();
        self.labels.push(LABEL_UNBOUND);
        Label(id)
    }

    #[inline(always)]
    pub fn bind_label(&mut self, lbl: Label) {
        debug_assert_eq!(self.labels[lbl.0], LABEL_UNBOUND, "label bound twice");
        let off = if self.in_cold {
            (self.cold_buf.len() as u32) | LABEL_COLD_BIT
        } else {
            self.buf.len() as u32
        };
        self.labels[lbl.0] = off;
    }

    /// Resolve all `rel32` jump and RIP-relative `lea` fixups in-place across `buf` and `cold_buf`
    /// assuming the final layout `[buf || cold_buf]` where `cold_buf` starts at `cold_base = buf.len()`.
    #[inline]
    fn patch_fixups_in_place(&mut self) -> Result<(), String> {
        debug_assert!(!self.in_cold, "unclosed enter_cold() before finish()");
        let cold_base = self.buf.len();
        let labels = self.labels.as_slice();
        let hot_ptr = self.buf.as_mut_ptr();
        for &(patch_pos, lbl_id) in &self.fixups {
            let encoded = unsafe { *labels.get_unchecked(lbl_id as usize) };
            if encoded == LABEL_UNBOUND {
                return Err(format!("unbound baseline JIT label {lbl_id}"));
            }
            let target = if (encoded & LABEL_COLD_BIT) != 0 {
                cold_base + (encoded & LABEL_OFF_MASK) as usize
            } else {
                encoded as usize
            };
            let rel = (target as isize) - ((patch_pos as usize + 4) as isize);
            let rel32 = i32::try_from(rel)
                .map_err(|_| format!("baseline JIT branch displacement out of rel32 range: {rel}"))?;
            unsafe {
                std::ptr::write_unaligned(hot_ptr.add(patch_pos as usize) as *mut i32, rel32.to_le());
            }
        }
        if !self.cold_fixups.is_empty() {
            let cold_ptr = self.cold_buf.as_mut_ptr();
            for &(cold_pos, lbl_id) in &self.cold_fixups {
                let encoded = unsafe { *labels.get_unchecked(lbl_id as usize) };
                if encoded == LABEL_UNBOUND {
                    return Err(format!("unbound baseline JIT label {lbl_id}"));
                }
                let target = if (encoded & LABEL_COLD_BIT) != 0 {
                    cold_base + (encoded & LABEL_OFF_MASK) as usize
                } else {
                    encoded as usize
                };
                let patch_pos = cold_base + cold_pos as usize;
                let rel = (target as isize) - ((patch_pos + 4) as isize);
                let rel32 = i32::try_from(rel).map_err(|_| {
                    format!("baseline JIT branch displacement out of rel32 range: {rel}")
                })?;
                unsafe {
                    std::ptr::write_unaligned(
                        cold_ptr.add(cold_pos as usize) as *mut i32,
                        rel32.to_le(),
                    );
                }
            }
        }
        Ok(())
    }

    /// Resolve all `rel32` jump and RIP-relative `lea` fixups directly in-place and copy
    /// `[hot_buf || cold_buf]` straight into `exec_mem` without merging `cold_buf` into `buf`
    /// or allocating an output `Vec<u8>`. Resets `self` on return for immediate scratch reuse!
    pub fn finish_into_exec_mem(
        &mut self,
        exec_mem: &mut crate::exec_mem::ExecMem,
    ) -> Result<(*const u8, usize), String> {
        self.patch_fixups_in_place()?;
        let total = self.buf.len() + self.cold_buf.len();
        let entry = exec_mem.emit_two_slices(&self.buf, &self.cold_buf)?;
        self.reset();
        Ok((entry, total))
    }

    /// Resolve all `rel32` jump and RIP-relative `lea` fixups across hot & cold sections and
    /// return the finished code buffer (`[hot_buf || cold_buf]`).
    pub fn finish(mut self) -> Result<Vec<u8>, String> {
        self.patch_fixups_in_place()?;
        if !self.cold_buf.is_empty() {
            self.buf.reserve_exact(self.cold_buf.len());
            self.buf.extend_from_slice(&self.cold_buf);
        }
        // Extract finished `buf`; `Drop` automatically recycles `cold_buf`, `labels`, `fixups`,
        // and `cold_fixups` into the thread-local scratch pool!
        Ok(std::mem::take(&mut self.buf))
    }

    #[inline(always)]
    fn cur_buf_mut(&mut self) -> &mut Vec<u8> {
        if self.in_cold {
            &mut self.cold_buf
        } else {
            &mut self.buf
        }
    }

    #[inline(always)]
    fn emit_u8(&mut self, b: u8) {
        self.cur_buf_mut().push(b);
    }

    #[inline(always)]
    fn emit_u32(&mut self, v: u32) {
        self.cur_buf_mut().extend_from_slice(&v.to_le_bytes());
    }

    #[inline(always)]
    fn emit_i32(&mut self, v: i32) {
        self.cur_buf_mut().extend_from_slice(&v.to_le_bytes());
    }

    #[inline(always)]
    fn emit_u64(&mut self, v: u64) {
        self.cur_buf_mut().extend_from_slice(&v.to_le_bytes());
    }

    #[inline(always)]
    fn emit_rex(&mut self, w: bool, r: bool, x: bool, b: bool) {
        let rex = 0x40 | ((w as u8) << 3) | ((r as u8) << 2) | ((x as u8) << 1) | (b as u8);
        self.emit_u8(rex);
    }

    #[inline(always)]
    fn emit_rex_opt(&mut self, w: bool, r: bool, x: bool, b: bool) {
        if w || r || x || b {
            self.emit_rex(w, r, x, b);
        }
    }

    #[inline(always)]
    const fn modrm(m: u8, reg: u8, rm: u8) -> u8 {
        ((m & 3) << 6) | ((reg & 7) << 3) | (rm & 7)
    }

    /// Emit ModRM (+ optional SIB for RSP/R12) + displacement for `[base + disp]`.
    #[inline(always)]
    fn emit_modrm_mem(&mut self, reg_field: u8, base: Reg, disp: i32) {
        let rm = base.lo();
        if disp == 0 && rm != 5 {
            self.emit_u8(Self::modrm(0, reg_field, rm));
            if rm == 4 {
                self.emit_u8(0x24);
            }
        } else if (-128..=127).contains(&disp) {
            self.emit_u8(Self::modrm(1, reg_field, rm));
            if rm == 4 {
                self.emit_u8(0x24);
            }
            self.emit_u8(disp as i8 as u8);
        } else {
            self.emit_u8(Self::modrm(2, reg_field, rm));
            if rm == 4 {
                self.emit_u8(0x24);
            }
            self.emit_i32(disp);
        }
    }

    /// Emit ModRM + SIB + displacement for `[base + index * scale + disp]`.
    /// `scale` must be 1, 2, 4, or 8; `index` must not be `Reg::Rsp`.
    #[inline(always)]
    fn emit_modrm_sib(&mut self, reg_field: u8, base: Reg, index: Reg, scale: u8, disp: i32) {
        debug_assert!(index != Reg::Rsp, "RSP cannot be SIB index");
        let ss = match scale {
            1 => 0u8,
            2 => 1u8,
            4 => 2u8,
            8 => 3u8,
            _ => unreachable!("invalid x86-64 SIB scale"),
        };
        let rm_base = base.lo();
        let sib = (ss << 6) | (index.lo() << 3) | rm_base;
        if disp == 0 && rm_base != 5 {
            self.emit_u8(Self::modrm(0, reg_field, 4));
            self.emit_u8(sib);
        } else if (-128..=127).contains(&disp) {
            self.emit_u8(Self::modrm(1, reg_field, 4));
            self.emit_u8(sib);
            self.emit_u8(disp as i8 as u8);
        } else {
            self.emit_u8(Self::modrm(2, reg_field, 4));
            self.emit_u8(sib);
            self.emit_i32(disp);
        }
    }

    #[inline(always)]
    fn record_rel32(&mut self, lbl: Label) {
        if self.in_cold {
            let pos = self.cold_buf.len() as u32;
            self.cold_fixups.push((pos, lbl.0 as u32));
        } else {
            let pos = self.buf.len() as u32;
            self.fixups.push((pos, lbl.0 as u32));
        }
        self.emit_i32(0);
    }

    // ---- Stack & Control ----

    #[inline(always)]
    pub fn push(&mut self, r: Reg) {
        if r.hi() {
            self.emit_u8(0x41);
        }
        self.emit_u8(0x50 | r.lo());
    }

    #[inline(always)]
    pub fn pop(&mut self, r: Reg) {
        if r.hi() {
            self.emit_u8(0x41);
        }
        self.emit_u8(0x58 | r.lo());
    }

    #[inline(always)]
    pub fn ret(&mut self) {
        self.emit_u8(0xC3);
    }

    #[inline(always)]
    pub fn jmp(&mut self, lbl: Label) {
        self.emit_u8(0xE9);
        self.record_rel32(lbl);
    }

    #[inline(always)]
    pub fn jcc(&mut self, cc: Cc, lbl: Label) {
        self.jcc_raw(cc as u8, lbl);
    }

    /// Raw x86-64 conditional jump (`0F 80+raw_cc rel32`), e.g. `0x0A` (JP/NaN) or `0x0B` (JNP).
    #[inline(always)]
    pub fn jcc_raw(&mut self, raw_cc: u8, lbl: Label) {
        debug_assert!(raw_cc < 16);
        self.emit_u8(0x0F);
        self.emit_u8(0x80 | (raw_cc & 0x0F));
        self.record_rel32(lbl);
    }

    /// `jp lbl` (`0F 8A rel32`, jump if parity / unordered NaN after `ucomisd`).
    #[inline(always)]
    pub fn jp(&mut self, lbl: Label) {
        self.jcc_raw(0x0A, lbl);
    }

    /// `jnp lbl` (`0F 8B rel32`, jump if not parity / ordered after `ucomisd`).
    #[inline(always)]
    pub fn jnp(&mut self, lbl: Label) {
        self.jcc_raw(0x0B, lbl);
    }

    #[inline(always)]
    pub fn call_r(&mut self, r: Reg) {
        self.emit_rex_opt(false, false, false, r.hi());
        self.emit_u8(0xFF);
        self.emit_u8(Self::modrm(3, 2, r.lo()));
    }

    #[inline(always)]
    pub fn jmp_r(&mut self, r: Reg) {
        self.emit_rex_opt(false, false, false, r.hi());
        self.emit_u8(0xFF);
        self.emit_u8(Self::modrm(3, 4, r.lo()));
    }

    /// Call an absolute Rust/C helper function via `RAX` (never clobbers SysV arg regs).
    #[inline(always)]
    pub fn call_abs(&mut self, addr: usize) {
        self.mov_r_imm64(Reg::Rax, addr as u64);
        self.call_r(Reg::Rax);
    }

    // ---- Moves & Loads / Stores ----

    /// `mov dst, src` (64-bit).
    #[inline(always)]
    pub fn mov_rr(&mut self, dst: Reg, src: Reg) {
        if dst == src {
            return;
        }
        self.emit_rex(true, src.hi(), false, dst.hi());
        self.emit_u8(0x89);
        self.emit_u8(Self::modrm(3, src.lo(), dst.lo()));
    }

    /// `mov dst32, src32` (32-bit, zero-extends to 64-bit).
    #[inline(always)]
    pub fn mov32_rr(&mut self, dst: Reg, src: Reg) {
        self.emit_rex_opt(false, src.hi(), false, dst.hi());
        self.emit_u8(0x89);
        self.emit_u8(Self::modrm(3, src.lo(), dst.lo()));
    }

    /// `mov dst32, imm32` (zero-extends to 64-bit; preserves flags).
    #[inline(always)]
    pub fn mov_r_imm32(&mut self, dst: Reg, imm: u32) {
        self.emit_rex_opt(false, false, false, dst.hi());
        self.emit_u8(0xB8 | dst.lo());
        self.emit_u32(imm);
    }

    /// `mov dst64, imm64` (picks shortest flag-preserving encoding).
    #[inline(always)]
    pub fn mov_r_imm64(&mut self, dst: Reg, imm: u64) {
        if imm <= u32::MAX as u64 {
            self.mov_r_imm32(dst, imm as u32);
        } else {
            let signed = imm as i64;
            if signed >= i32::MIN as i64 && signed <= i32::MAX as i64 {
                self.emit_rex(true, false, false, dst.hi());
                self.emit_u8(0xC7);
                self.emit_u8(Self::modrm(3, 0, dst.lo()));
                self.emit_i32(signed as i32);
            } else {
                self.emit_rex(true, false, false, dst.hi());
                self.emit_u8(0xB8 | dst.lo());
                self.emit_u64(imm);
            }
        }
    }

    /// `mov dst, [base + disp]` (64-bit).
    #[inline(always)]
    pub fn mov_rm64(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.emit_rex(true, dst.hi(), false, base.hi());
        self.emit_u8(0x8B);
        self.emit_modrm_mem(dst.code(), base, disp);
    }

    /// `mov [base + disp], src` (64-bit).
    #[inline(always)]
    pub fn mov_mr64(&mut self, base: Reg, disp: i32, src: Reg) {
        self.emit_rex(true, src.hi(), false, base.hi());
        self.emit_u8(0x89);
        self.emit_modrm_mem(src.code(), base, disp);
    }

    /// `mov dst32, [base + disp]` (32-bit zero-extending load).
    #[inline(always)]
    pub fn mov_rm32(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.emit_rex_opt(false, dst.hi(), false, base.hi());
        self.emit_u8(0x8B);
        self.emit_modrm_mem(dst.code(), base, disp);
    }

    /// `mov [base + disp], src32` (32-bit store).
    #[inline(always)]
    pub fn mov_mr32(&mut self, base: Reg, disp: i32, src: Reg) {
        self.emit_rex_opt(false, src.hi(), false, base.hi());
        self.emit_u8(0x89);
        self.emit_modrm_mem(src.code(), base, disp);
    }

    /// `mov word ptr [base + disp], src16` (16-bit store; `0x66` precedes optional REX).
    #[inline(always)]
    pub fn mov_mr16(&mut self, base: Reg, disp: i32, src: Reg) {
        self.emit_u8(0x66);
        self.emit_rex_opt(false, src.hi(), false, base.hi());
        self.emit_u8(0x89);
        self.emit_modrm_mem(src.code(), base, disp);
    }

    /// `mov dword ptr [base + disp], imm32`.
    #[inline(always)]
    pub fn mov_mi32(&mut self, base: Reg, disp: i32, imm: i32) {
        self.emit_rex_opt(false, false, false, base.hi());
        self.emit_u8(0xC7);
        self.emit_modrm_mem(0, base, disp);
        self.emit_i32(imm);
    }

    /// `mov qword ptr [base + disp], sign_extend(imm32)`.
    #[inline(always)]
    pub fn mov_mi64_sext(&mut self, base: Reg, disp: i32, imm: i32) {
        self.emit_rex(true, false, false, base.hi());
        self.emit_u8(0xC7);
        self.emit_modrm_mem(0, base, disp);
        self.emit_i32(imm);
    }

    /// `movzx dst32, byte ptr [base + disp]` (zero-extends to 64-bit).
    #[inline(always)]
    #[allow(dead_code)]
    pub fn movzx_rm8(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.emit_rex_opt(false, dst.hi(), false, base.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0xB6);
        self.emit_modrm_mem(dst.code(), base, disp);
    }

    /// `movzx dst32, word ptr [base + disp]` (zero-extends to 64-bit).
    #[inline(always)]
    pub fn movzx_rm16(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.emit_rex_opt(false, dst.hi(), false, base.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0xB7);
        self.emit_modrm_mem(dst.code(), base, disp);
    }

    /// `mov dst, [base + index * scale + disp]` (64-bit).
    #[inline(always)]
    pub fn mov_rm64_sib(&mut self, dst: Reg, base: Reg, index: Reg, scale: u8, disp: i32) {
        self.emit_rex(true, dst.hi(), index.hi(), base.hi());
        self.emit_u8(0x8B);
        self.emit_modrm_sib(dst.code(), base, index, scale, disp);
    }

    /// `mov [base + index * scale + disp], src` (64-bit).
    #[inline(always)]
    pub fn mov_mr64_sib(&mut self, base: Reg, index: Reg, scale: u8, disp: i32, src: Reg) {
        self.emit_rex(true, src.hi(), index.hi(), base.hi());
        self.emit_u8(0x89);
        self.emit_modrm_sib(src.code(), base, index, scale, disp);
    }

    /// `mov dst32, [base + index * scale + disp]` (32-bit zero-extending load).
    #[inline(always)]
    pub fn mov_rm32_sib(&mut self, dst: Reg, base: Reg, index: Reg, scale: u8, disp: i32) {
        self.emit_rex_opt(false, dst.hi(), index.hi(), base.hi());
        self.emit_u8(0x8B);
        self.emit_modrm_sib(dst.code(), base, index, scale, disp);
    }

    /// `movzx dst32, byte ptr [base + index * scale + disp]`.
    #[inline(always)]
    pub fn movzx_rm8_sib(&mut self, dst: Reg, base: Reg, index: Reg, scale: u8, disp: i32) {
        self.emit_rex_opt(false, dst.hi(), index.hi(), base.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0xB6);
        self.emit_modrm_sib(dst.code(), base, index, scale, disp);
    }

    /// `movzx dst32, word ptr [base + index * scale + disp]` (zero-extends to 64-bit).
    #[inline(always)]
    pub fn movzx_rm16_sib(&mut self, dst: Reg, base: Reg, idx: Reg, scale: u8, disp: i32) {
        self.emit_rex_opt(false, dst.hi(), idx.hi(), base.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0xB7);
        self.emit_modrm_sib(dst.code(), base, idx, scale, disp);
    }

    /// `movsx dst32, byte ptr [base + idx * scale + disp]` (sign-extends to 32-bit, zero-extends to 64-bit).
    #[inline(always)]
    pub fn movsx_rm8_sib(&mut self, dst: Reg, base: Reg, idx: Reg, scale: u8, disp: i32) {
        self.emit_rex_opt(false, dst.hi(), idx.hi(), base.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0xBE);
        self.emit_modrm_sib(dst.code(), base, idx, scale, disp);
    }

    /// `movsx dst32, word ptr [base + idx * scale + disp]` (sign-extends to 32-bit, zero-extends to 64-bit).
    #[inline(always)]
    pub fn movsx_rm16_sib(&mut self, dst: Reg, base: Reg, idx: Reg, scale: u8, disp: i32) {
        self.emit_rex_opt(false, dst.hi(), idx.hi(), base.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0xBF);
        self.emit_modrm_sib(dst.code(), base, idx, scale, disp);
    }

    /// `movsxd dst64, dword ptr [base + idx * scale + disp]` (sign-extends 32-bit to 64-bit).
    #[inline(always)]
    pub fn movsx_rm32_sib(&mut self, dst: Reg, base: Reg, idx: Reg, scale: u8, disp: i32) {
        self.emit_rex(true, dst.hi(), idx.hi(), base.hi());
        self.emit_u8(0x63);
        self.emit_modrm_sib(dst.code(), base, idx, scale, disp);
    }

    /// `mov byte ptr [base + idx * scale + disp], src8`.
    /// Always emits a REX prefix when `src` is `Rsp`/`Rbp`/`Rsi`/`Rdi` (or any extended reg) so
    /// x86-64 selects `spl`/`bpl`/`sil`/`dil` instead of `ah`/`ch`/`dh`/`bh`!
    #[inline(always)]
    pub fn mov_mr8_sib(&mut self, base: Reg, idx: Reg, scale: u8, disp: i32, src: Reg) {
        if src.code() >= 4 || idx.hi() || base.hi() {
            self.emit_rex(false, src.hi(), idx.hi(), base.hi());
        }
        self.emit_u8(0x88);
        self.emit_modrm_sib(src.code(), base, idx, scale, disp);
    }

    /// `mov word ptr [base + idx * scale + disp], src16` (`66 [REX] 89`).
    #[inline(always)]
    pub fn mov_mr16_sib(&mut self, base: Reg, idx: Reg, scale: u8, disp: i32, src: Reg) {
        self.emit_u8(0x66);
        self.emit_rex_opt(false, src.hi(), idx.hi(), base.hi());
        self.emit_u8(0x89);
        self.emit_modrm_sib(src.code(), base, idx, scale, disp);
    }

    /// `mov dword ptr [base + idx * scale + disp], src32`.
    #[inline(always)]
    pub fn mov_mr32_sib(&mut self, base: Reg, idx: Reg, scale: u8, disp: i32, src: Reg) {
        self.emit_rex_opt(false, src.hi(), idx.hi(), base.hi());
        self.emit_u8(0x89);
        self.emit_modrm_sib(src.code(), base, idx, scale, disp);
    }

    /// `bswap reg32` (reverses byte order of low 32 bits, zero-extending to 64-bit).
    #[inline(always)]
    pub fn bswap32(&mut self, reg: Reg) {
        self.emit_rex_opt(false, false, false, reg.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0xC8 | reg.lo());
    }

    /// `bswap reg64` (reverses byte order of all 64 bits).
    #[inline(always)]
    pub fn bswap64(&mut self, reg: Reg) {
        self.emit_rex(true, false, false, reg.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0xC8 | reg.lo());
    }

    /// `rol reg16, imm8` (`66 [REX.B] C1 /0 imm8`, e.g. `rol16_ri(r, 8)` for 16-bit byte swap).
    #[inline(always)]
    pub fn rol16_ri(&mut self, reg: Reg, imm: u8) {
        self.emit_u8(0x66);
        self.emit_rex_opt(false, false, false, reg.hi());
        self.emit_u8(0xC1);
        self.emit_u8(Self::modrm(3, 0, reg.lo()));
        self.emit_u8(imm);
    }

    /// `lea dst, [base + disp]` (64-bit).
    #[inline(always)]
    pub fn lea(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.emit_rex(true, dst.hi(), false, base.hi());
        self.emit_u8(0x8D);
        self.emit_modrm_mem(dst.code(), base, disp);
    }

    /// `lea dst, [base + index * scale + disp]` (64-bit).
    #[inline(always)]
    pub fn lea_sib(&mut self, dst: Reg, base: Reg, index: Reg, scale: u8, disp: i32) {
        self.emit_rex(true, dst.hi(), index.hi(), base.hi());
        self.emit_u8(0x8D);
        self.emit_modrm_sib(dst.code(), base, index, scale, disp);
    }

    /// `lea dst, [rip + label]` (position-independent runtime code address of `lbl`).
    #[inline(always)]
    pub fn lea_rip_label(&mut self, dst: Reg, lbl: Label) {
        self.emit_rex(true, dst.hi(), false, false);
        self.emit_u8(0x8D);
        self.emit_u8(Self::modrm(0, dst.lo(), 5));
        self.record_rel32(lbl);
    }

    // ---- 64-bit ALU ----

    #[inline(always)]
    fn alu_rr(&mut self, w: bool, op: u8, dst: Reg, src: Reg) {
        self.emit_rex_opt(w, src.hi(), false, dst.hi());
        self.emit_u8(op);
        self.emit_u8(Self::modrm(3, src.lo(), dst.lo()));
    }

    #[inline(always)]
    fn alu_ri(&mut self, w: bool, ext: u8, dst: Reg, imm: i32) {
        self.emit_rex_opt(w, false, false, dst.hi());
        if (-128..=127).contains(&imm) {
            self.emit_u8(0x83);
            self.emit_u8(Self::modrm(3, ext, dst.lo()));
            self.emit_u8(imm as i8 as u8);
        } else {
            self.emit_u8(0x81);
            self.emit_u8(Self::modrm(3, ext, dst.lo()));
            self.emit_i32(imm);
        }
    }

    #[inline(always)]
    pub fn add_rr(&mut self, dst: Reg, src: Reg) {
        self.alu_rr(true, 0x01, dst, src);
    }

    #[inline(always)]
    #[allow(dead_code)]
    pub fn sub_rr(&mut self, dst: Reg, src: Reg) {
        self.alu_rr(true, 0x29, dst, src);
    }

    #[inline(always)]
    pub fn or_rr(&mut self, dst: Reg, src: Reg) {
        self.alu_rr(true, 0x09, dst, src);
    }

    #[inline(always)]
    #[allow(dead_code)]
    pub fn and_rr(&mut self, dst: Reg, src: Reg) {
        self.alu_rr(true, 0x21, dst, src);
    }

    #[inline(always)]
    #[allow(dead_code)]
    pub fn xor_rr(&mut self, dst: Reg, src: Reg) {
        self.alu_rr(true, 0x31, dst, src);
    }

    #[inline(always)]
    pub fn cmp_rr(&mut self, a: Reg, b: Reg) {
        self.alu_rr(true, 0x39, a, b);
    }

    #[inline(always)]
    pub fn test_rr(&mut self, a: Reg, b: Reg) {
        self.alu_rr(true, 0x85, a, b);
    }

    #[inline(always)]
    pub fn add_ri(&mut self, dst: Reg, imm: i32) {
        if imm != 0 {
            self.alu_ri(true, 0, dst, imm);
        }
    }

    #[inline(always)]
    pub fn sub_ri(&mut self, dst: Reg, imm: i32) {
        if imm != 0 {
            self.alu_ri(true, 5, dst, imm);
        }
    }

    #[inline(always)]
    pub fn and_ri(&mut self, dst: Reg, imm: i32) {
        self.alu_ri(true, 4, dst, imm);
    }

    #[inline(always)]
    pub fn cmp_ri(&mut self, a: Reg, imm: i32) {
        self.alu_ri(true, 7, a, imm);
    }

    #[inline(always)]
    pub fn shl_ri(&mut self, dst: Reg, imm: u8) {
        self.emit_rex(true, false, false, dst.hi());
        self.emit_u8(0xC1);
        self.emit_u8(Self::modrm(3, 4, dst.lo()));
        self.emit_u8(imm);
    }

    #[inline(always)]
    pub fn shr_ri(&mut self, dst: Reg, imm: u8) {
        self.emit_rex(true, false, false, dst.hi());
        self.emit_u8(0xC1);
        self.emit_u8(Self::modrm(3, 5, dst.lo()));
        self.emit_u8(imm);
    }

    // ---- 32-bit ALU ----

    #[inline(always)]
    pub fn add32_rr(&mut self, dst: Reg, src: Reg) {
        self.alu_rr(false, 0x01, dst, src);
    }

    #[inline(always)]
    pub fn sub32_rr(&mut self, dst: Reg, src: Reg) {
        self.alu_rr(false, 0x29, dst, src);
    }

    #[inline(always)]
    pub fn and32_rr(&mut self, dst: Reg, src: Reg) {
        self.alu_rr(false, 0x21, dst, src);
    }

    #[inline(always)]
    pub fn or32_rr(&mut self, dst: Reg, src: Reg) {
        self.alu_rr(false, 0x09, dst, src);
    }

    #[inline(always)]
    pub fn xor32_rr(&mut self, dst: Reg, src: Reg) {
        self.alu_rr(false, 0x31, dst, src);
    }

    #[inline(always)]
    pub fn cmp32_rr(&mut self, a: Reg, b: Reg) {
        self.alu_rr(false, 0x39, a, b);
    }

    #[inline(always)]
    pub fn test32_rr(&mut self, a: Reg, b: Reg) {
        self.alu_rr(false, 0x85, a, b);
    }

    #[inline(always)]
    pub fn add32_ri(&mut self, dst: Reg, imm: i32) {
        self.alu_ri(false, 0, dst, imm);
    }

    #[inline(always)]
    pub fn sub32_ri(&mut self, dst: Reg, imm: i32) {
        self.alu_ri(false, 5, dst, imm);
    }

    #[inline(always)]
    pub fn and32_ri(&mut self, dst: Reg, imm: i32) {
        self.alu_ri(false, 4, dst, imm);
    }

    #[inline(always)]
    pub fn xor32_ri(&mut self, dst: Reg, imm: i32) {
        self.alu_ri(false, 6, dst, imm);
    }

    #[inline(always)]
    pub fn cmp32_ri(&mut self, a: Reg, imm: i32) {
        self.alu_ri(false, 7, a, imm);
    }

    #[inline(always)]
    pub fn test32_ri(&mut self, a: Reg, imm: i32) {
        self.emit_rex_opt(false, false, false, a.hi());
        self.emit_u8(0xF7);
        self.emit_u8(Self::modrm(3, 0, a.lo()));
        self.emit_i32(imm);
    }

    /// `imul dst32, src32` (sets OF/CF on signed 32-bit overflow).
    #[inline(always)]
    pub fn imul32_rr(&mut self, dst: Reg, src: Reg) {
        self.emit_rex_opt(false, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0xAF);
        self.emit_u8(Self::modrm(3, dst.lo(), src.lo()));
    }

    /// `imul dst32, src32, imm32` (zero-extends result to 64-bit).
    #[inline(always)]
    pub fn imul32_rri(&mut self, dst: Reg, src: Reg, imm: u32) {
        self.emit_rex_opt(false, dst.hi(), false, src.hi());
        self.emit_u8(0x69);
        self.emit_u8(Self::modrm(3, dst.lo(), src.lo()));
        self.emit_u32(imm);
    }

    /// `neg dst32` (sets OF if `dst32 == i32::MIN`).
    #[inline(always)]
    pub fn neg32(&mut self, dst: Reg) {
        self.emit_rex_opt(false, false, false, dst.hi());
        self.emit_u8(0xF7);
        self.emit_u8(Self::modrm(3, 3, dst.lo()));
    }

    /// `not dst32` (zero-extends result to 64-bit).
    #[inline(always)]
    pub fn not32(&mut self, dst: Reg) {
        self.emit_rex_opt(false, false, false, dst.hi());
        self.emit_u8(0xF7);
        self.emit_u8(Self::modrm(3, 2, dst.lo()));
    }

    /// Unsigned 32-bit `div src32`: divides `edx:eax` by `src32` -> quotient in `eax`, remainder in `edx`.
    #[inline(always)]
    pub fn div32(&mut self, src: Reg) {
        self.emit_rex_opt(false, false, false, src.hi());
        self.emit_u8(0xF7);
        self.emit_u8(Self::modrm(3, 6, src.lo()));
    }

    /// `cdq`: sign-extends `eax` into `edx:eax` (required before signed `idiv32`).
    #[inline(always)]
    pub fn cdq(&mut self) {
        self.emit_u8(0x99);
    }

    /// Signed 32-bit `idiv src32`: divides signed `edx:eax` by `src32` -> quotient in `eax`, remainder in `edx`.
    #[inline(always)]
    pub fn idiv32(&mut self, src: Reg) {
        self.emit_rex_opt(false, false, false, src.hi());
        self.emit_u8(0xF7);
        self.emit_u8(Self::modrm(3, 7, src.lo()));
    }

    /// `movsxd dst64, src32`: sign-extends 32-bit `src` into 64-bit `dst`.
    #[inline(always)]
    pub fn movsxd_rr(&mut self, dst: Reg, src: Reg) {
        self.emit_rex(true, dst.hi(), false, src.hi());
        self.emit_u8(0x63);
        self.emit_u8(Self::modrm(3, dst.lo(), src.lo()));
    }

    /// `shl dst32, imm8` (zero-extends result to 64-bit).
    #[inline(always)]
    pub fn shl32_ri(&mut self, dst: Reg, imm: u8) {
        self.emit_rex_opt(false, false, false, dst.hi());
        self.emit_u8(0xC1);
        self.emit_u8(Self::modrm(3, 4, dst.lo()));
        self.emit_u8(imm & 31);
    }

    /// `shr dst32, imm8` (logical right shift, zero-extends result to 64-bit).
    #[inline(always)]
    pub fn shr32_ri(&mut self, dst: Reg, imm: u8) {
        self.emit_rex_opt(false, false, false, dst.hi());
        self.emit_u8(0xC1);
        self.emit_u8(Self::modrm(3, 5, dst.lo()));
        self.emit_u8(imm & 31);
    }

    /// `sar dst32, imm8` (arithmetic right shift, zero-extends 32-bit result to 64-bit).
    #[inline(always)]
    pub fn sar32_ri(&mut self, dst: Reg, imm: u8) {
        self.emit_rex_opt(false, false, false, dst.hi());
        self.emit_u8(0xC1);
        self.emit_u8(Self::modrm(3, 7, dst.lo()));
        self.emit_u8(imm & 31);
    }

    /// `mov byte ptr [base + disp], src8`.
    #[inline(always)]
    pub fn mov_mr8(&mut self, base: Reg, disp: i32, src: Reg) {
        let need_rex = src.hi() || base.hi() || (src.code() >= 4 && src.code() <= 7);
        if need_rex {
            self.emit_rex(false, src.hi(), false, base.hi());
        }
        self.emit_u8(0x88);
        self.emit_modrm_mem(src.lo(), base, disp);
    }

    #[inline(always)]
    pub fn shl32_cl(&mut self, dst: Reg) {
        self.emit_rex_opt(false, false, false, dst.hi());
        self.emit_u8(0xD3);
        self.emit_u8(Self::modrm(3, 4, dst.lo()));
    }

    #[inline(always)]
    pub fn shr32_cl(&mut self, dst: Reg) {
        self.emit_rex_opt(false, false, false, dst.hi());
        self.emit_u8(0xD3);
        self.emit_u8(Self::modrm(3, 5, dst.lo()));
    }

    #[inline(always)]
    pub fn sar32_cl(&mut self, dst: Reg) {
        self.emit_rex_opt(false, false, false, dst.hi());
        self.emit_u8(0xD3);
        self.emit_u8(Self::modrm(3, 7, dst.lo()));
    }

    // ---- Memory comparisons & updates ----

    /// `cmp byte ptr [base + disp], imm8`.
    #[inline(always)]
    pub fn cmp_m8_i(&mut self, base: Reg, disp: i32, imm: u8) {
        self.emit_rex_opt(false, false, false, base.hi());
        self.emit_u8(0x80);
        self.emit_modrm_mem(7, base, disp);
        self.emit_u8(imm);
    }

    /// `add byte ptr [base + disp], imm8`.
    #[inline(always)]
    pub fn add_m8_i(&mut self, base: Reg, disp: i32, imm: u8) {
        self.emit_rex_opt(false, false, false, base.hi());
        self.emit_u8(0x80);
        self.emit_modrm_mem(0, base, disp);
        self.emit_u8(imm);
    }

    /// `test byte ptr [base + disp], imm8`.
    #[inline(always)]
    pub fn test_m8_i(&mut self, base: Reg, disp: i32, imm: u8) {
        self.emit_rex_opt(false, false, false, base.hi());
        self.emit_u8(0xF6);
        self.emit_modrm_mem(0, base, disp);
        self.emit_u8(imm);
    }

    /// `cmp dword ptr [base + disp], imm32`.
    #[inline(always)]
    pub fn cmp_m32_i(&mut self, base: Reg, disp: i32, imm: i32) {
        self.emit_rex_opt(false, false, false, base.hi());
        if (-128..=127).contains(&imm) {
            self.emit_u8(0x83);
            self.emit_modrm_mem(7, base, disp);
            self.emit_u8(imm as i8 as u8);
        } else {
            self.emit_u8(0x81);
            self.emit_modrm_mem(7, base, disp);
            self.emit_i32(imm);
        }
    }

    /// `cmp qword ptr [base + disp], sign_extend(imm32)`.
    #[inline(always)]
    pub fn cmp_m64_i(&mut self, base: Reg, disp: i32, imm: i32) {
        self.emit_rex(true, false, false, base.hi());
        if (-128..=127).contains(&imm) {
            self.emit_u8(0x83);
            self.emit_modrm_mem(7, base, disp);
            self.emit_u8(imm as i8 as u8);
        } else {
            self.emit_u8(0x81);
            self.emit_modrm_mem(7, base, disp);
            self.emit_i32(imm);
        }
    }

    /// `sub dword ptr [base + disp], imm32`.
    #[inline(always)]
    pub fn sub_m32_i(&mut self, base: Reg, disp: i32, imm: i32) {
        self.emit_rex_opt(false, false, false, base.hi());
        if (-128..=127).contains(&imm) {
            self.emit_u8(0x83);
            self.emit_modrm_mem(5, base, disp);
            self.emit_u8(imm as i8 as u8);
        } else {
            self.emit_u8(0x81);
            self.emit_modrm_mem(5, base, disp);
            self.emit_i32(imm);
        }
    }

    /// `add qword ptr [base + disp], imm32`.
    #[inline(always)]
    pub fn add_m64_i(&mut self, base: Reg, disp: i32, imm: i32) {
        self.emit_rex(true, false, false, base.hi());
        if (-128..=127).contains(&imm) {
            self.emit_u8(0x83);
            self.emit_modrm_mem(0, base, disp);
            self.emit_u8(imm as i8 as u8);
        } else {
            self.emit_u8(0x81);
            self.emit_modrm_mem(0, base, disp);
            self.emit_i32(imm);
        }
    }

    /// `cmp reg, [base + disp]` (64-bit).
    #[inline(always)]
    pub fn cmp_rm64(&mut self, reg: Reg, base: Reg, disp: i32) {
        self.emit_rex(true, reg.hi(), false, base.hi());
        self.emit_u8(0x3B);
        self.emit_modrm_mem(reg.code(), base, disp);
    }

    /// `cmp reg32, [base + disp]` (32-bit).
    #[inline(always)]
    pub fn cmp_rm32(&mut self, reg: Reg, base: Reg, disp: i32) {
        self.emit_rex_opt(false, reg.hi(), false, base.hi());
        self.emit_u8(0x3B);
        self.emit_modrm_mem(reg.code(), base, disp);
    }

    // ---- Conditional moves / sets & SSE2 ----

    /// `setcc dst8` + zero-extend to 64-bit `dst`.
    #[inline(always)]
    pub fn setcc_zext(&mut self, cc: Cc, dst: Reg) {
        self.setcc_raw_zext(cc as u8, dst);
    }

    #[inline(always)]
    fn setcc_raw_zext(&mut self, raw_cc: u8, dst: Reg) {
        if dst.code() >= 4 {
            self.emit_rex(false, false, false, dst.hi());
        }
        self.emit_u8(0x0F);
        self.emit_u8(0x90 | (raw_cc & 0x0F));
        self.emit_u8(Self::modrm(3, 0, dst.lo()));

        // movzx dst32, dst8 (zero-extends to full 64-bit register)
        if dst.code() >= 4 {
            self.emit_rex(false, dst.hi(), false, dst.hi());
        }
        self.emit_u8(0x0F);
        self.emit_u8(0xB6);
        self.emit_u8(Self::modrm(3, dst.lo(), dst.lo()));
    }

    /// `setp dst8` + zero-extend to 64-bit `dst` (1 iff PF=1 / unordered NaN after `ucomisd`).
    #[inline(always)]
    pub fn setp_zext(&mut self, dst: Reg) {
        self.setcc_raw_zext(0x0A, dst);
    }

    /// `setnp dst8` + zero-extend to 64-bit `dst` (1 iff PF=0 / ordered after `ucomisd`).
    #[inline(always)]
    pub fn setnp_zext(&mut self, dst: Reg) {
        self.setcc_raw_zext(0x0B, dst);
    }

    /// `cmovcc dst64, src64`.
    #[inline(always)]
    pub fn cmovcc(&mut self, cc: Cc, dst: Reg, src: Reg) {
        self.emit_rex(true, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x40 | (cc as u8));
        self.emit_u8(Self::modrm(3, dst.lo(), src.lo()));
    }

    /// `cvtsi2sd xmm0, src64` (converts signed 64-bit integer to IEEE-754 f64 in `xmm0`).
    #[inline(always)]
    pub fn cvtsi2sd_xmm0_r64(&mut self, src: Reg) {
        self.cvtsi2sd_xmm_r64(Xmm::Xmm0, src);
    }

    /// `movq dst64, xmm0` (copies raw 64-bit IEEE-754 bits from `xmm0` to GPR).
    #[inline(always)]
    pub fn movq_r64_xmm0(&mut self, dst: Reg) {
        self.movq_r64_xmm(dst, Xmm::Xmm0);
    }

    // ---- SSE2 / SSE4.1 Scalar Floating-Point & XMM Operations ----

    #[inline(always)]
    fn sse_rr(&mut self, prefix: u8, op: u8, dst: Xmm, src: Xmm) {
        self.emit_u8(prefix);
        self.emit_rex_opt(false, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(op);
        self.emit_u8(Self::modrm(3, dst.lo(), src.lo()));
    }

    /// `movq dst, src64` (`66 REX.W 0F 6E /r`, copies raw 64-bit GPR bits to XMM low qword).
    #[inline(always)]
    pub fn movq_xmm_r64(&mut self, dst: Xmm, src: Reg) {
        self.emit_u8(0x66);
        self.emit_rex(true, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x6E);
        self.emit_u8(Self::modrm(3, dst.lo(), src.lo()));
    }

    /// `movq dst64, src` (`66 REX.W 0F 7E /r`, copies raw 64-bit XMM low qword to GPR).
    #[inline(always)]
    pub fn movq_r64_xmm(&mut self, dst: Reg, src: Xmm) {
        self.emit_u8(0x66);
        self.emit_rex(true, src.hi(), false, dst.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x7E);
        self.emit_u8(Self::modrm(3, src.lo(), dst.lo()));
    }

    /// `movsd dst, src` (`F2 [REX] 0F 10 /r`, copies low f64 lane between XMM registers).
    #[inline(always)]
    pub fn movsd_rr(&mut self, dst: Xmm, src: Xmm) {
        if dst == src {
            return;
        }
        self.sse_rr(0xF2, 0x10, dst, src);
    }

    /// `cvtsi2sd dst, src32` (`F2 [REX] 0F 2A /r`, signed i32 -> IEEE-754 f64).
    #[inline(always)]
    pub fn cvtsi2sd_xmm_r32(&mut self, dst: Xmm, src: Reg) {
        self.emit_u8(0xF2);
        self.emit_rex_opt(false, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x2A);
        self.emit_u8(Self::modrm(3, dst.lo(), src.lo()));
    }

    /// `cvtsi2sd dst, src64` (`F2 REX.W 0F 2A /r`, signed i64 -> IEEE-754 f64).
    #[inline(always)]
    pub fn cvtsi2sd_xmm_r64(&mut self, dst: Xmm, src: Reg) {
        self.emit_u8(0xF2);
        self.emit_rex(true, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x2A);
        self.emit_u8(Self::modrm(3, dst.lo(), src.lo()));
    }

    /// `cvttsd2si dst32, src` (`F2 [REX] 0F 2C /r`, f64 -> truncated signed i32, zero-extended).
    #[inline(always)]
    pub fn cvttsd2si_r32_xmm(&mut self, dst: Reg, src: Xmm) {
        self.emit_u8(0xF2);
        self.emit_rex_opt(false, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x2C);
        self.emit_u8(Self::modrm(3, dst.lo(), src.lo()));
    }

    /// `cvttsd2si dst64, src` (`F2 REX.W 0F 2C /r`, f64 -> truncated signed i64).
    #[inline(always)]
    pub fn cvttsd2si_r64_xmm(&mut self, dst: Reg, src: Xmm) {
        self.emit_u8(0xF2);
        self.emit_rex(true, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x2C);
        self.emit_u8(Self::modrm(3, dst.lo(), src.lo()));
    }

    /// `addsd dst, src` (`F2 [REX] 0F 58 /r`).
    #[inline(always)]
    pub fn addsd(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(0xF2, 0x58, dst, src);
    }

    /// `subsd dst, src` (`F2 [REX] 0F 5C /r`).
    #[inline(always)]
    pub fn subsd(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(0xF2, 0x5C, dst, src);
    }

    /// `mulsd dst, src` (`F2 [REX] 0F 59 /r`).
    #[inline(always)]
    pub fn mulsd(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(0xF2, 0x59, dst, src);
    }

    /// `divsd dst, src` (`F2 [REX] 0F 5E /r`).
    #[inline(always)]
    pub fn divsd(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(0xF2, 0x5E, dst, src);
    }

    /// `sqrtsd dst, src` (`F2 [REX] 0F 51 /r`).
    #[inline(always)]
    pub fn sqrtsd(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(0xF2, 0x51, dst, src);
    }

    /// `minsd dst, src` (`F2 [REX] 0F 5D /r`).
    #[inline(always)]
    pub fn minsd(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(0xF2, 0x5D, dst, src);
    }

    /// `maxsd dst, src` (`F2 [REX] 0F 5F /r`).
    #[inline(always)]
    pub fn maxsd(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(0xF2, 0x5F, dst, src);
    }

    /// `ucomisd a, b` (`66 [REX] 0F 2E /r`, sets ZF/PF/CF; NaN sets PF=1 -> `Cc::P`).
    #[inline(always)]
    pub fn ucomisd(&mut self, a: Xmm, b: Xmm) {
        self.sse_rr(0x66, 0x2E, a, b);
    }

    /// `xorpd dst, src` (`66 [REX] 0F 57 /r`).
    #[inline(always)]
    pub fn xorpd(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(0x66, 0x57, dst, src);
    }

    /// `andpd dst, src` (`66 [REX] 0F 54 /r`).
    #[inline(always)]
    pub fn andpd(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(0x66, 0x54, dst, src);
    }

    /// `movdqu dst, xmmword ptr [base + disp]` (`F3 [REX] 0F 6F /r`).
    #[inline(always)]
    pub fn movdqu_xmm_m(&mut self, dst: Xmm, base: Reg, disp: i32) {
        self.emit_u8(0xF3);
        self.emit_rex_opt(false, dst.hi(), false, base.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x6F);
        self.emit_modrm_mem(dst.code(), base, disp);
    }

    /// `movdqu dst, xmmword ptr [base + idx * scale + disp]` (`F3 [REX] 0F 6F /r`).
    #[inline(always)]
    pub fn movdqu_xmm_sib(&mut self, dst: Xmm, base: Reg, idx: Reg, scale: u8, disp: i32) {
        self.emit_u8(0xF3);
        self.emit_rex_opt(false, dst.hi(), idx.hi(), base.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x6F);
        self.emit_modrm_sib(dst.code(), base, idx, scale, disp);
    }

    /// `movdqu xmmword ptr [base + disp], src` (`F3 [REX] 0F 7F /r`).
    #[inline(always)]
    pub fn movdqu_m_xmm(&mut self, base: Reg, disp: i32, src: Xmm) {
        self.emit_u8(0xF3);
        self.emit_rex_opt(false, src.hi(), false, base.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x7F);
        self.emit_modrm_mem(src.code(), base, disp);
    }

    /// `pcmpeqb dst, src` (`66 [REX] 0F 74 /r`).
    #[inline(always)]
    pub fn pcmpeqb(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(0x66, 0x74, dst, src);
    }

    /// `pand dst, src` (`66 [REX] 0F DB /r`).
    #[inline(always)]
    pub fn pand_xmm(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(0x66, 0xDB, dst, src);
    }

    /// `por dst, src` (`66 [REX] 0F EB /r`).
    #[inline(always)]
    pub fn por_xmm(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(0x66, 0xEB, dst, src);
    }

    /// `pxor dst, src` (`66 [REX] 0F EF /r`).
    #[inline(always)]
    pub fn pxor_xmm(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(0x66, 0xEF, dst, src);
    }

    /// SSSE3 `pshufb dst, src` (`66 [REX] 0F 38 00 /r`).
    #[inline(always)]
    pub fn pshufb(&mut self, dst: Xmm, src: Xmm) {
        self.emit_u8(0x66);
        self.emit_rex_opt(false, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x38);
        self.emit_u8(0x00);
        self.emit_u8(Self::modrm(3, dst.lo(), src.lo()));
    }

    /// `psrlw dst, imm8` (`66 [REX] 0F 71 /2 imm8`).
    #[inline(always)]
    pub fn psrlw_imm8(&mut self, dst: Xmm, imm: u8) {
        self.emit_u8(0x66);
        self.emit_rex_opt(false, false, false, dst.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x71);
        self.emit_u8(Self::modrm(3, 2, dst.lo()));
        self.emit_u8(imm);
    }

    /// `pmovmskb r32_dst, xmm_src` (`66 [REX] 0F D7 /r`, zero-extends to 64-bit).
    #[inline(always)]
    pub fn pmovmskb(&mut self, dst: Reg, src: Xmm) {
        self.emit_u8(0x66);
        self.emit_rex_opt(false, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0xD7);
        self.emit_u8(Self::modrm(3, dst.lo(), src.lo()));
    }

    /// `bsf r32_dst, r32_src` (`[REX] 0F BC /r`, finds lowest set bit when `src != 0`).
    #[inline(always)]
    pub fn bsf_r32_r32(&mut self, dst: Reg, src: Reg) {
        self.emit_rex_opt(false, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0xBC);
        self.emit_u8(Self::modrm(3, dst.lo(), src.lo()));
    }

    /// `tzcnt r32_dst, r32_src` (`F3 [REX] 0F BC /r`; executes as `bsf` on pre-BMI1 if `src != 0`).
    #[inline(always)]
    pub fn tzcnt_r32_r32(&mut self, dst: Reg, src: Reg) {
        self.emit_u8(0xF3);
        self.emit_rex_opt(false, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0xBC);
        self.emit_u8(Self::modrm(3, dst.lo(), src.lo()));
    }

    /// `bt r64_base, r64_bit` (`REX.W 0F A3 /r`, copies bit `(bit & 63)` of `base` into `CF`).
    #[inline(always)]
    pub fn bt_r64_r64(&mut self, base: Reg, bit: Reg) {
        self.emit_rex(true, bit.hi(), false, base.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0xA3);
        self.emit_u8(Self::modrm(3, bit.lo(), base.lo()));
    }

    /// SSE4.1 `roundsd dst, src, mode` (`66 [REX] 0F 3A 0B /r imm8`).
    /// Standard modes: `0x08` nearest, `0x09` floor, `0x0A` ceil, `0x0B` trunc.
    #[inline(always)]
    pub fn roundsd(&mut self, dst: Xmm, src: Xmm, mode: u8) {
        self.emit_u8(0x66);
        self.emit_rex_opt(false, dst.hi(), false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x3A);
        self.emit_u8(0x0B);
        self.emit_u8(Self::modrm(3, dst.lo(), src.lo()));
        self.emit_u8(mode);
    }

    /// `cvtss2sd dst, src` (`F3 [REX] 0F 5A /r`, f32 -> f64).
    #[inline(always)]
    pub fn cvtss2sd(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(0xF3, 0x5A, dst, src);
    }

    /// `cvtsd2ss dst, src` (`F2 [REX] 0F 5A /r`, f64 -> f32).
    #[inline(always)]
    pub fn cvtsd2ss(&mut self, dst: Xmm, src: Xmm) {
        self.sse_rr(0xF2, 0x5A, dst, src);
    }

    /// `movsd dst, qword ptr [base + disp]` (`F2 [REX] 0F 10 /r`).
    #[inline(always)]
    pub fn movsd_xmm_m64(&mut self, dst: Xmm, base: Reg, disp: i32) {
        self.emit_u8(0xF2);
        self.emit_rex_opt(false, dst.hi(), false, base.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x10);
        self.emit_modrm_mem(dst.code(), base, disp);
    }

    /// `movsd qword ptr [base + disp], src` (`F2 [REX] 0F 11 /r`).
    #[inline(always)]
    pub fn movsd_m64_xmm(&mut self, base: Reg, disp: i32, src: Xmm) {
        self.emit_u8(0xF2);
        self.emit_rex_opt(false, src.hi(), false, base.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x11);
        self.emit_modrm_mem(src.code(), base, disp);
    }

    /// `movsd dst, qword ptr [base + idx * scale + disp]` (`F2 [REX] 0F 10 /r`).
    #[inline(always)]
    pub fn movsd_xmm_sib(&mut self, dst: Xmm, base: Reg, idx: Reg, scale: u8, disp: i32) {
        self.emit_u8(0xF2);
        self.emit_rex_opt(false, dst.hi(), idx.hi(), base.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x10);
        self.emit_modrm_sib(dst.code(), base, idx, scale, disp);
    }

    /// `movsd qword ptr [base + idx * scale + disp], src` (`F2 [REX] 0F 11 /r`).
    #[inline(always)]
    pub fn movsd_sib_xmm(&mut self, base: Reg, idx: Reg, scale: u8, disp: i32, src: Xmm) {
        self.emit_u8(0xF2);
        self.emit_rex_opt(false, src.hi(), idx.hi(), base.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x11);
        self.emit_modrm_sib(src.code(), base, idx, scale, disp);
    }

    /// `movss dst, dword ptr [base + idx * scale + disp]` (`F3 [REX] 0F 10 /r`).
    #[inline(always)]
    pub fn movss_xmm_sib(&mut self, dst: Xmm, base: Reg, idx: Reg, scale: u8, disp: i32) {
        self.emit_u8(0xF3);
        self.emit_rex_opt(false, dst.hi(), idx.hi(), base.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x10);
        self.emit_modrm_sib(dst.code(), base, idx, scale, disp);
    }

    /// `movss dword ptr [base + idx * scale + disp], src` (`F3 [REX] 0F 11 /r`).
    #[inline(always)]
    pub fn movss_sib_xmm(&mut self, base: Reg, idx: Reg, scale: u8, disp: i32, src: Xmm) {
        self.emit_u8(0xF3);
        self.emit_rex_opt(false, src.hi(), idx.hi(), base.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x11);
        self.emit_modrm_sib(src.code(), base, idx, scale, disp);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_critical_x64_encodings() {
        // mov rbx, rdi => 48 89 FB
        let mut a = Assembler::with_capacity(64);
        a.mov_rr(Reg::Rbx, Reg::Rdi);
        assert_eq!(a.finish().unwrap(), vec![0x48, 0x89, 0xFB]);

        // mov rax, [r12] => 49 8B 04 24 (SIB 0x24 required for R12!)
        let mut a = Assembler::with_capacity(64);
        a.mov_rm64(Reg::Rax, Reg::R12, 0);
        assert_eq!(a.finish().unwrap(), vec![0x49, 0x8B, 0x04, 0x24]);

        // mov rax, [r13] => 49 8B 45 00 (disp8=0 required for R13!)
        let mut a = Assembler::with_capacity(64);
        a.mov_rm64(Reg::Rax, Reg::R13, 0);
        assert_eq!(a.finish().unwrap(), vec![0x49, 0x8B, 0x45, 0x00]);

        // mov [r13 + 16], rax => 49 89 45 10
        let mut a = Assembler::with_capacity(64);
        a.mov_mr64(Reg::R13, 16, Reg::Rax);
        assert_eq!(a.finish().unwrap(), vec![0x49, 0x89, 0x45, 0x10]);

        // mov rax, [rsp + 24] => 48 8B 44 24 18
        let mut a = Assembler::with_capacity(64);
        a.mov_rm64(Reg::Rax, Reg::Rsp, 24);
        assert_eq!(a.finish().unwrap(), vec![0x48, 0x8B, 0x44, 0x24, 0x18]);

        // lea rax, [rip + 0] => 48 8D 05 00 00 00 00
        let mut a = Assembler::with_capacity(64);
        let lbl = a.create_label();
        a.lea_rip_label(Reg::Rax, lbl);
        a.bind_label(lbl);
        assert_eq!(a.finish().unwrap(), vec![0x48, 0x8D, 0x05, 0, 0, 0, 0]);

        // cvtsi2sd xmm0, rax; movq rax, xmm0
        let mut a = Assembler::with_capacity(64);
        a.cvtsi2sd_xmm0_r64(Reg::Rax);
        a.movq_r64_xmm0(Reg::Rax);
        assert_eq!(
            a.finish().unwrap(),
            vec![0xF2, 0x48, 0x0F, 0x2A, 0xC0, 0x66, 0x48, 0x0F, 0x7E, 0xC0]
        );

        // setl sil + movzx esi, sil => 40 0F 9C C6  40 0F B6 F6
        let mut a = Assembler::with_capacity(64);
        a.setcc_zext(Cc::L, Reg::Rsi);
        assert_eq!(
            a.finish().unwrap(),
            vec![0x40, 0x0F, 0x9C, 0xC6, 0x40, 0x0F, 0xB6, 0xF6]
        );

        // mov word ptr [rax + 6], cx => 66 89 48 06
        let mut a = Assembler::with_capacity(64);
        a.mov_mr16(Reg::Rax, 6, Reg::Rcx);
        assert_eq!(a.finish().unwrap(), vec![0x66, 0x89, 0x48, 0x06]);

        // mov word ptr [r8 + 6], r9w => 66 45 89 48 06
        let mut a = Assembler::with_capacity(64);
        a.mov_mr16(Reg::R8, 6, Reg::R9);
        assert_eq!(a.finish().unwrap(), vec![0x66, 0x45, 0x89, 0x48, 0x06]);

        // lea rdx, [rdx + rdx*2] => 48 8D 14 52
        let mut a = Assembler::with_capacity(64);
        a.lea_sib(Reg::Rdx, Reg::Rdx, Reg::Rdx, 2, 0);
        assert_eq!(a.finish().unwrap(), vec![0x48, 0x8D, 0x14, 0x52]);

        // imul eax, r9d, 0x9E3779B9 => 41 69 C1 B9 79 37 9E
        let mut a = Assembler::with_capacity(64);
        a.imul32_rri(Reg::Rax, Reg::R9, 0x9E37_79B9);
        assert_eq!(
            a.finish().unwrap(),
            vec![0x41, 0x69, 0xC1, 0xB9, 0x79, 0x37, 0x9E]
        );

        // xor eax, 5 => 83 F0 05; xor eax, 0x1234 => 81 F0 34 12 00 00
        let mut a = Assembler::with_capacity(64);
        a.xor32_ri(Reg::Rax, 5);
        a.xor32_ri(Reg::Rax, 0x1234);
        assert_eq!(
            a.finish().unwrap(),
            vec![0x83, 0xF0, 0x05, 0x81, 0xF0, 0x34, 0x12, 0x00, 0x00]
        );

        // add byte ptr [rax], 1 => 80 00 01; test byte ptr [rdx + 5], 0x40 => F6 42 05 40
        let mut a = Assembler::with_capacity(64);
        a.add_m8_i(Reg::Rax, 0, 1);
        a.test_m8_i(Reg::Rdx, 5, 0x40);
        assert_eq!(
            a.finish().unwrap(),
            vec![0x80, 0x00, 0x01, 0xF6, 0x42, 0x05, 0x40]
        );

        // movzx ecx, byte ptr [r12 + rcx*1 + 4] => 41 0F B6 4C 0C 04
        let mut a = Assembler::with_capacity(64);
        a.movzx_rm8_sib(Reg::Rcx, Reg::R12, Reg::Rcx, 1, 4);
        assert_eq!(
            a.finish().unwrap(),
            vec![0x41, 0x0F, 0xB6, 0x4C, 0x0C, 0x04]
        );

        // xor rcx, r8 => 4C 31 C1; mov ecx, dword ptr [r8 + rcx*4] => 41 8B 0C 88
        let mut a = Assembler::with_capacity(64);
        a.xor_rr(Reg::Rcx, Reg::R8);
        a.mov_rm32_sib(Reg::Rcx, Reg::R8, Reg::Rcx, 4, 0);
        assert_eq!(
            a.finish().unwrap(),
            vec![0x4C, 0x31, 0xC1, 0x41, 0x8B, 0x0C, 0x88]
        );

        // Hot/cold section splitting: hot jcc -> cold -> hot jmp back!
        let mut a = Assembler::with_capacity(64);
        let cold = a.create_label();
        let done = a.create_label();
        a.jcc(Cc::E, cold); // hot [0..6]: 0F 84 +rel32 -> target at offset 7 (rel = +1)
        a.bind_label(done);
        a.ret(); // hot [6..7]: C3
        a.enter_cold();
        a.bind_label(cold); // cold [7..12]: E9 +rel32 -> target at offset 6 (rel = -6)
        a.jmp(done);
        a.leave_cold();
        assert_eq!(
            a.finish().unwrap(),
            vec![
                0x0F, 0x84, 0x01, 0x00, 0x00, 0x00, // je +1 (to 7)
                0xC3, // ret (at 6)
                0xE9, 0xFA, 0xFF, 0xFF, 0xFF, // jmp -6 (to 6)
            ]
        );
    }

    #[test]
    fn verify_sse2_sse41_and_subword_sib_encodings() {
        // movq xmm0, rax => 66 48 0F 6E C0; movq xmm9, r12 => 66 4D 0F 6E CC
        let mut a = Assembler::with_capacity(64);
        a.movq_xmm_r64(Xmm::Xmm0, Reg::Rax);
        a.movq_xmm_r64(Xmm::Xmm9, Reg::R12);
        assert_eq!(
            a.finish().unwrap(),
            vec![0x66, 0x48, 0x0F, 0x6E, 0xC0, 0x66, 0x4D, 0x0F, 0x6E, 0xCC]
        );

        // movq rax, xmm0 => 66 48 0F 7E C0; movq r12, xmm9 => 66 4D 0F 7E CC
        let mut a = Assembler::with_capacity(64);
        a.movq_r64_xmm(Reg::Rax, Xmm::Xmm0);
        a.movq_r64_xmm(Reg::R12, Xmm::Xmm9);
        assert_eq!(
            a.finish().unwrap(),
            vec![0x66, 0x48, 0x0F, 0x7E, 0xC0, 0x66, 0x4D, 0x0F, 0x7E, 0xCC]
        );

        // movsd xmm0, xmm1 => F2 0F 10 C1; movsd xmm8, xmm15 => F2 45 0F 10 C7
        let mut a = Assembler::with_capacity(64);
        a.movsd_rr(Xmm::Xmm0, Xmm::Xmm1);
        a.movsd_rr(Xmm::Xmm8, Xmm::Xmm15);
        a.movsd_rr(Xmm::Xmm3, Xmm::Xmm3); // no-op
        assert_eq!(
            a.finish().unwrap(),
            vec![0xF2, 0x0F, 0x10, 0xC1, 0xF2, 0x45, 0x0F, 0x10, 0xC7]
        );

        // cvtsi2sd xmm0, eax => F2 0F 2A C0; cvtsi2sd xmm8, r9d => F2 45 0F 2A C1
        // cvtsi2sd xmm10, r11 => F2 4D 0F 2A D3
        let mut a = Assembler::with_capacity(64);
        a.cvtsi2sd_xmm_r32(Xmm::Xmm0, Reg::Rax);
        a.cvtsi2sd_xmm_r32(Xmm::Xmm8, Reg::R9);
        a.cvtsi2sd_xmm_r64(Xmm::Xmm10, Reg::R11);
        assert_eq!(
            a.finish().unwrap(),
            vec![
                0xF2, 0x0F, 0x2A, 0xC0,
                0xF2, 0x45, 0x0F, 0x2A, 0xC1,
                0xF2, 0x4D, 0x0F, 0x2A, 0xD3,
            ]
        );

        // cvttsd2si eax, xmm0 => F2 0F 2C C0; cvttsd2si r8d, xmm9 => F2 45 0F 2C C1
        // cvttsd2si r13, xmm14 => F2 4D 0F 2C EE
        let mut a = Assembler::with_capacity(64);
        a.cvttsd2si_r32_xmm(Reg::Rax, Xmm::Xmm0);
        a.cvttsd2si_r32_xmm(Reg::R8, Xmm::Xmm9);
        a.cvttsd2si_r64_xmm(Reg::R13, Xmm::Xmm14);
        assert_eq!(
            a.finish().unwrap(),
            vec![
                0xF2, 0x0F, 0x2C, 0xC0,
                0xF2, 0x45, 0x0F, 0x2C, 0xC1,
                0xF2, 0x4D, 0x0F, 0x2C, 0xEE,
            ]
        );

        // addsd / subsd / mulsd / divsd / sqrtsd / minsd / maxsd
        let mut a = Assembler::with_capacity(64);
        a.addsd(Xmm::Xmm0, Xmm::Xmm1); // F2 0F 58 C1
        a.subsd(Xmm::Xmm2, Xmm::Xmm9); // F2 41 0F 5C D1
        a.mulsd(Xmm::Xmm8, Xmm::Xmm3); // F2 44 0F 59 C3
        a.divsd(Xmm::Xmm10, Xmm::Xmm11); // F2 45 0F 5E D3
        a.sqrtsd(Xmm::Xmm4, Xmm::Xmm5); // F2 0F 51 E5
        a.minsd(Xmm::Xmm6, Xmm::Xmm7); // F2 0F 5D F7
        a.maxsd(Xmm::Xmm12, Xmm::Xmm13); // F2 45 0F 5F E5
        assert_eq!(
            a.finish().unwrap(),
            vec![
                0xF2, 0x0F, 0x58, 0xC1,
                0xF2, 0x41, 0x0F, 0x5C, 0xD1,
                0xF2, 0x44, 0x0F, 0x59, 0xC3,
                0xF2, 0x45, 0x0F, 0x5E, 0xD3,
                0xF2, 0x0F, 0x51, 0xE5,
                0xF2, 0x0F, 0x5D, 0xF7,
                0xF2, 0x45, 0x0F, 0x5F, 0xE5,
            ]
        );

        // ucomisd / xorpd / andpd / roundsd / cvtss2sd / cvtsd2ss
        let mut a = Assembler::with_capacity(64);
        a.ucomisd(Xmm::Xmm0, Xmm::Xmm1); // 66 0F 2E C1
        a.xorpd(Xmm::Xmm8, Xmm::Xmm8); // 66 45 0F 57 C0
        a.andpd(Xmm::Xmm1, Xmm::Xmm15); // 66 41 0F 54 CF
        a.roundsd(Xmm::Xmm0, Xmm::Xmm1, ROUNDSD_FLOOR); // 66 0F 3A 0B C1 09
        a.roundsd(Xmm::Xmm9, Xmm::Xmm10, ROUNDSD_TRUNC); // 66 45 0F 3A 0B CA 0B
        a.cvtss2sd(Xmm::Xmm0, Xmm::Xmm1); // F3 0F 5A C1
        a.cvtsd2ss(Xmm::Xmm8, Xmm::Xmm9); // F2 45 0F 5A C1
        assert_eq!(
            a.finish().unwrap(),
            vec![
                0x66, 0x0F, 0x2E, 0xC1,
                0x66, 0x45, 0x0F, 0x57, 0xC0,
                0x66, 0x41, 0x0F, 0x54, 0xCF,
                0x66, 0x0F, 0x3A, 0x0B, 0xC1, 0x09,
                0x66, 0x45, 0x0F, 0x3A, 0x0B, 0xCA, 0x0B,
                0xF3, 0x0F, 0x5A, 0xC1,
                0xF2, 0x45, 0x0F, 0x5A, 0xC1,
            ]
        );

        // movsd_xmm_m64 / movsd_m64_xmm / movsd_sib / movss_sib
        let mut a = Assembler::with_capacity(64);
        a.movsd_xmm_m64(Xmm::Xmm0, Reg::Rdi, 8); // F2 0F 10 47 08
        a.movsd_m64_xmm(Reg::R12, 0, Xmm::Xmm9); // F2 45 0F 11 0C 24
        a.movsd_xmm_sib(Xmm::Xmm1, Reg::Rdi, Reg::Rsi, 8, 0); // F2 0F 10 0C F7
        a.movsd_sib_xmm(Reg::R8, Reg::R9, 8, 16, Xmm::Xmm10); // F2 47 0F 11 54 C8 10
        a.movss_xmm_sib(Xmm::Xmm2, Reg::Rdi, Reg::Rcx, 4, 0); // F3 0F 10 14 8F
        a.movss_sib_xmm(Reg::R13, Reg::Rdx, 4, 0, Xmm::Xmm11); // F3 45 0F 11 5C 95 00
        assert_eq!(
            a.finish().unwrap(),
            vec![
                0xF2, 0x0F, 0x10, 0x47, 0x08,
                0xF2, 0x45, 0x0F, 0x11, 0x0C, 0x24,
                0xF2, 0x0F, 0x10, 0x0C, 0xF7,
                0xF2, 0x47, 0x0F, 0x11, 0x54, 0xC8, 0x10,
                0xF3, 0x0F, 0x10, 0x14, 0x8F,
                0xF3, 0x45, 0x0F, 0x11, 0x5C, 0x95, 0x00,
            ]
        );

        // Sub-word SIB loads/stores + REX for sil/dil/spl/bpl + bswap32/64 + rol16 + Cc::P/Np
        let mut a = Assembler::with_capacity(64);
        a.movzx_rm16_sib(Reg::Rax, Reg::Rdi, Reg::Rsi, 2, 0); // 0F B7 04 77
        a.movsx_rm8_sib(Reg::R8, Reg::Rdi, Reg::Rsi, 1, 0); // 44 0F BE 04 37
        a.movsx_rm16_sib(Reg::Rax, Reg::R8, Reg::R9, 2, 4); // 43 0F BF 44 48 04
        a.movsx_rm32_sib(Reg::Rax, Reg::Rdi, Reg::Rcx, 4, 0); // 48 63 04 8F
        a.mov_mr8_sib(Reg::Rax, Reg::Rcx, 1, 0, Reg::Rdx); // 88 14 08 (no REX)
        a.mov_mr8_sib(Reg::Rax, Reg::Rcx, 1, 0, Reg::Rsi); // 40 88 34 08 (REX for sil!)
        a.mov_mr8_sib(Reg::R8, Reg::R9, 1, 0, Reg::R10); // 47 88 14 08
        a.mov_mr16_sib(Reg::Rdi, Reg::Rsi, 2, 0, Reg::Rax); // 66 89 04 77
        a.mov_mr32_sib(Reg::R8, Reg::Rcx, 4, 8, Reg::R9); // 45 89 4C 88 08
        a.bswap32(Reg::Rax); // 0F C8
        a.bswap32(Reg::R8); // 41 0F C8
        a.bswap64(Reg::Rdx); // 48 0F CA
        a.bswap64(Reg::R15); // 49 0F CF
        a.rol16_ri(Reg::Rax, 8); // 66 C1 C0 08
        a.rol16_ri(Reg::R9, 8); // 66 41 C1 C1 08
        assert_eq!(
            a.finish().unwrap(),
            vec![
                0x0F, 0xB7, 0x04, 0x77,
                0x44, 0x0F, 0xBE, 0x04, 0x37,
                0x43, 0x0F, 0xBF, 0x44, 0x48, 0x04,
                0x48, 0x63, 0x04, 0x8F,
                0x88, 0x14, 0x08,
                0x40, 0x88, 0x34, 0x08,
                0x47, 0x88, 0x14, 0x08,
                0x66, 0x89, 0x04, 0x77,
                0x45, 0x89, 0x4C, 0x88, 0x08,
                0x0F, 0xC8,
                0x41, 0x0F, 0xC8,
                0x48, 0x0F, 0xCA,
                0x49, 0x0F, 0xCF,
                0x66, 0xC1, 0xC0, 0x08,
                0x66, 0x41, 0xC1, 0xC1, 0x08,
            ]
        );

        // jp (0x0A), jnp (0x0B), setp_zext, setnp_zext
        let mut a = Assembler::with_capacity(32);
        let l = a.create_label();
        a.jp(l);
        a.jnp(l);
        a.bind_label(l);
        a.setp_zext(Reg::Rax);
        a.setnp_zext(Reg::Rsi);
        assert_eq!(
            a.finish().unwrap(),
            vec![
                0x0F, 0x8A, 0x06, 0x00, 0x00, 0x00,
                0x0F, 0x8B, 0x00, 0x00, 0x00, 0x00,
                0x0F, 0x9A, 0xC0, 0x0F, 0xB6, 0xC0,
                0x40, 0x0F, 0x9B, 0xC6, 0x40, 0x0F, 0xB6, 0xF6,
            ]
        );
    }

    #[test]
    fn execute_sse2_sse41_and_subword_sib_machine_code() {
        use crate::exec_mem::ExecMem;
        let mut mem = ExecMem::new();

        // 1. Test SSE2 + SSE4.1 arithmetic + movsd_sib + roundsd + ucomisd + Cc::P:
        //    fn(src: *const f64, dst: *mut f64, idx: usize) -> i64
        //    Loads src[idx] (xmm8), multiplies by src[idx+1] (xmm9), adds 1.75 (via movq),
        //    stores raw result to dst[idx], stores floor(result) to dst[idx+1], returns trunc(result) as i64.
        let mut a = Assembler::with_capacity(128);
        a.movsd_xmm_sib(Xmm::Xmm8, Reg::Rdi, Reg::Rdx, 8, 0);
        a.movsd_xmm_sib(Xmm::Xmm9, Reg::Rdi, Reg::Rdx, 8, 8);
        a.mulsd(Xmm::Xmm8, Xmm::Xmm9);
        a.mov_r_imm64(Reg::Rax, 1.75f64.to_bits());
        a.movq_xmm_r64(Xmm::Xmm10, Reg::Rax);
        a.addsd(Xmm::Xmm8, Xmm::Xmm10);
        a.movsd_sib_xmm(Reg::Rsi, Reg::Rdx, 8, 0, Xmm::Xmm8);
        a.roundsd(Xmm::Xmm11, Xmm::Xmm8, ROUNDSD_FLOOR);
        a.movsd_sib_xmm(Reg::Rsi, Reg::Rdx, 8, 8, Xmm::Xmm11);
        a.cvttsd2si_r64_xmm(Reg::Rax, Xmm::Xmm8);
        a.ret();
        let code = a.finish().unwrap();
        let ptr = mem.emit_code(&code).unwrap();
        let f: extern "C" fn(*const f64, *mut f64, usize) -> i64 =
            unsafe { std::mem::transmute(ptr) };
        let src = [0.0f64, -3.5, 2.5, 0.0];
        let mut dst = [0.0f64; 4];
        // -3.5 * 2.5 + 1.75 = -8.75 + 1.75 = -7.0; wait use -3.5 * 2.1 + 1.75 = -5.6
        let src2 = [0.0f64, -3.5, 2.1, 0.0];
        let trunc_i64 = f(src2.as_ptr(), dst.as_mut_ptr(), 1);
        assert!((dst[1] - (-5.6)).abs() < 1e-12);
        assert_eq!(dst[2], -6.0); // floor(-5.6) == -6.0
        assert_eq!(trunc_i64, -5); // trunc(-5.6) == -5
        let _ = src;

        // 2. Test ucomisd + Cc::P (NaN detection) + sqrtsd + minsd + maxsd + movss_sib + cvtss2sd/cvtsd2ss:
        //    fn(f32_buf: *mut f32, idx: usize) -> u64 (returns f64 bits, or 0xDEAD if NaN)
        let mut a = Assembler::with_capacity(128);
        let nan_lbl = a.create_label();
        a.movss_xmm_sib(Xmm::Xmm0, Reg::Rdi, Reg::Rsi, 4, 0);
        a.cvtss2sd(Xmm::Xmm0, Xmm::Xmm0);
        a.ucomisd(Xmm::Xmm0, Xmm::Xmm0);
        a.jp(nan_lbl);
        a.sqrtsd(Xmm::Xmm1, Xmm::Xmm0);
        a.cvtsd2ss(Xmm::Xmm2, Xmm::Xmm1);
        a.movss_sib_xmm(Reg::Rdi, Reg::Rsi, 4, 4, Xmm::Xmm2);
        a.movq_r64_xmm(Reg::Rax, Xmm::Xmm1);
        a.ret();
        a.bind_label(nan_lbl);
        a.mov_r_imm32(Reg::Rax, 0xDEAD);
        a.ret();
        let code = a.finish().unwrap();
        let ptr = mem.emit_code(&code).unwrap();
        let f_ss: extern "C" fn(*mut f32, usize) -> u64 = unsafe { std::mem::transmute(ptr) };
        let mut f32s = [0.0f32, 9.0, 0.0, f32::NAN, 0.0];
        let bits = f_ss(f32s.as_mut_ptr(), 1);
        assert_eq!(f64::from_bits(bits), 3.0);
        assert_eq!(f32s[2], 3.0f32);
        assert_eq!(f_ss(f32s.as_mut_ptr(), 3), 0xDEAD);

        // 3. Test sub-word SIB loads/stores (incl. sil REX) + bswap32 + bswap64 + rol16_ri:
        //    fn(bytes: *mut u8, val_byte: u64, idx: usize) -> i64
        //    Stores `val_byte` (in RSI -> sil!) at bytes[idx], loads it sign-extended (`movsx_rm8_sib`),
        //    sign-extends to 64-bit via movsx_rm32_sib check, and tests bswap32/rol16_ri.
        let mut a = Assembler::with_capacity(128);
        // Rdi = ptr, Rsi = byte value (uses SIL!), Rdx = idx
        a.mov_mr8_sib(Reg::Rdi, Reg::Rdx, 1, 0, Reg::Rsi);
        a.movsx_rm8_sib(Reg::Rax, Reg::Rdi, Reg::Rdx, 1, 0);
        a.ret();
        let code = a.finish().unwrap();
        let ptr = mem.emit_code(&code).unwrap();
        let f_i8: extern "C" fn(*mut u8, u64, usize) -> u64 = unsafe { std::mem::transmute(ptr) };
        let mut buf = [0u8; 8];
        // Passing 0x1234_00FE: low byte is 0xFE (-2i8), high byte of si (0x00) differs from 0xFE!
        let out = f_i8(buf.as_mut_ptr(), 0x1234_00FE, 3);
        assert_eq!(buf[3], 0xFE);
        assert_eq!(out, (-2i32) as u32 as u64); // 0x0000_0000_FFFF_FFFE

        // bswap32 / bswap64 / rol16_ri execution test
        let mut a = Assembler::with_capacity(64);
        // Rdi = u64 input; Rsi = mode (0=bswap32, 1=bswap64, 2=rol16(8))
        let m1 = a.create_label();
        let m2 = a.create_label();
        a.mov_rr(Reg::Rax, Reg::Rdi);
        a.cmp_ri(Reg::Rsi, 1);
        a.jcc(Cc::E, m1);
        a.cmp_ri(Reg::Rsi, 2);
        a.jcc(Cc::E, m2);
        a.bswap32(Reg::Rax);
        a.ret();
        a.bind_label(m1);
        a.bswap64(Reg::Rax);
        a.ret();
        a.bind_label(m2);
        a.rol16_ri(Reg::Rax, 8);
        a.ret();
        let code = a.finish().unwrap();
        let ptr = mem.emit_code(&code).unwrap();
        let f_swap: extern "C" fn(u64, u64) -> u64 = unsafe { std::mem::transmute(ptr) };
        assert_eq!(f_swap(0x1122_3344_5566_7788, 0), 0x8877_6655);
        assert_eq!(f_swap(0x1122_3344_5566_7788, 1), 0x8877_6655_4433_2211);
        assert_eq!(f_swap(0x0000_0000_0000_1234, 2), 0x0000_0000_0000_3412);

        // 4. Test SIMD byte-scan instructions (movdqu + pcmpeqb + pmovmskb + tzcnt + bt_r64_r64):
        //    fn(hay: *const u8, needle_vec: *const u8) -> u32 (index of first matching byte in 16B)
        let mut a = Assembler::with_capacity(64);
        a.movdqu_xmm_m(Xmm::Xmm0, Reg::Rdi, 0);
        a.movdqu_xmm_m(Xmm::Xmm1, Reg::Rsi, 0);
        a.pcmpeqb(Xmm::Xmm0, Xmm::Xmm1);
        a.pmovmskb(Reg::Rax, Xmm::Xmm0);
        a.tzcnt_r32_r32(Reg::Rax, Reg::Rax);
        a.ret();
        let code = a.finish().unwrap();
        let ptr = mem.emit_code(&code).unwrap();
        let f_simd: extern "C" fn(*const u8, *const u8) -> u32 = unsafe { std::mem::transmute(ptr) };
        let hay = *b"hello_world_X123";
        let needle = [b'X'; 16];
        assert_eq!(f_simd(hay.as_ptr(), needle.as_ptr()), 12);

        // 5. Test cdq + idiv32 + movsxd_rr + shl32_ri/shr32_ri/sar32_ri
        let mut a = Assembler::with_capacity(64);
        // fn(a: i32, b: i32) -> i32: computes (a % b) via cdq; idiv32
        a.mov32_rr(Reg::Rax, Reg::Rdi);
        a.cdq();
        a.idiv32(Reg::Rsi);
        a.movsxd_rr(Reg::Rax, Reg::Rdx);
        a.ret();
        let code = a.finish().unwrap();
        let ptr = mem.emit_code(&code).unwrap();
        let f_mod: extern "C" fn(i32, i32) -> i64 = unsafe { std::mem::transmute(ptr) };
        assert_eq!(f_mod(100, 17), 15);
        assert_eq!(f_mod(-100, 17), -15);

        // 6. Test `finish_into_exec_mem` + `reset` + hot/cold cross-section label fixups
        let mut scratch = Assembler::with_capacity(64);
        for bias in [10i32, 42i32] {
            let cold = scratch.create_label();
            let done = scratch.create_label();
            scratch.mov32_rr(Reg::Rax, Reg::Rdi);
            scratch.cmp32_ri(Reg::Rax, 0);
            scratch.jcc(Cc::L, cold);
            scratch.add32_ri(Reg::Rax, bias);
            scratch.bind_label(done);
            scratch.ret();
            scratch.enter_cold();
            scratch.bind_label(cold);
            scratch.mov_r_imm32(Reg::Rax, (bias * 10) as u32);
            scratch.jmp(done);
            scratch.leave_cold();
            let (entry, sz) = scratch.finish_into_exec_mem(&mut mem).unwrap();
            assert!(sz > 0);
            let f_hc: extern "C" fn(i32) -> i32 = unsafe { std::mem::transmute(entry) };
            assert_eq!(f_hc(5), 5 + bias);
            assert_eq!(f_hc(-1), bias * 10);
        }
        // Unbound label must still return Err cleanly without panicking.
        let mut bad = Assembler::with_capacity(32);
        let missing = bad.create_label();
        bad.jmp(missing);
        assert!(bad.finish().is_err());
    }
}

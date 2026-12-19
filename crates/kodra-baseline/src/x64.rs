//! Lightweight, zero-dependency, single-pass x86-64 machine code assembler for `kodra-baseline`.
//!
//! All control-flow branches and RIP-relative handler addresses use `rel32` fixups so
//! bytecode -> native emission runs in a single linear pass (~2–15 µs/chunk).

/// x86-64 64-bit general-purpose register identifier (`0..=15`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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

/// Fast linear x86-64 code buffer with label fixups and zero-cost hot/cold section splitting.
///
/// Cold stubs emitted between `enter_cold()` and `leave_cold()` are accumulated in `cold_buf`
/// and appended cleanly after the hot body in `finish()`, keeping hot loops densely packed inside
/// L1i cache with straight-line fallthrough (zero `jmp done` on hot paths!).
pub struct Assembler {
    buf: Vec<u8>,
    cold_buf: Vec<u8>,
    in_cold: bool,
    labels: Vec<Option<(bool, usize)>>,
    fixups: Vec<(usize, Label)>,
    cold_fixups: Vec<(usize, Label)>,
}

impl Assembler {
    pub fn with_capacity(cap: usize) -> Self {
        let est_labels = (cap / 24).max(64);
        Self {
            buf: Vec::with_capacity(cap / 2 + 64),
            cold_buf: Vec::with_capacity(cap + 64),
            in_cold: false,
            labels: Vec::with_capacity(est_labels),
            fixups: Vec::with_capacity(est_labels),
            cold_fixups: Vec::with_capacity(est_labels),
        }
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
        self.labels.push(None);
        Label(id)
    }

    #[inline(always)]
    pub fn bind_label(&mut self, lbl: Label) {
        debug_assert!(self.labels[lbl.0].is_none(), "label bound twice");
        let off = if self.in_cold {
            self.cold_buf.len()
        } else {
            self.buf.len()
        };
        self.labels[lbl.0] = Some((self.in_cold, off));
    }

    /// Resolve all `rel32` jump and RIP-relative `lea` fixups across hot & cold sections and
    /// return the finished code buffer (`[hot_buf || cold_buf]`).
    pub fn finish(mut self) -> Result<Vec<u8>, String> {
        debug_assert!(!self.in_cold, "unclosed enter_cold() before finish()");
        let cold_base = self.buf.len();
        self.buf.extend_from_slice(&self.cold_buf);

        let resolve = |lbl: Label, labels: &[Option<(bool, usize)>]| -> Result<usize, String> {
            match labels[lbl.0] {
                Some((false, off)) => Ok(off),
                Some((true, off)) => Ok(cold_base + off),
                None => Err(format!("unbound baseline JIT label {}", lbl.0)),
            }
        };

        for (patch_pos, lbl) in self.fixups {
            let target = resolve(lbl, &self.labels)?;
            let rel = (target as isize) - ((patch_pos + 4) as isize);
            let rel32 = i32::try_from(rel)
                .map_err(|_| format!("baseline JIT branch displacement out of rel32 range: {rel}"))?;
            self.buf[patch_pos..patch_pos + 4].copy_from_slice(&rel32.to_le_bytes());
        }
        for (cold_pos, lbl) in self.cold_fixups {
            let patch_pos = cold_base + cold_pos;
            let target = resolve(lbl, &self.labels)?;
            let rel = (target as isize) - ((patch_pos + 4) as isize);
            let rel32 = i32::try_from(rel)
                .map_err(|_| format!("baseline JIT branch displacement out of rel32 range: {rel}"))?;
            self.buf[patch_pos..patch_pos + 4].copy_from_slice(&rel32.to_le_bytes());
        }
        Ok(self.buf)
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
            let pos = self.cold_buf.len();
            self.cold_fixups.push((pos, lbl));
        } else {
            let pos = self.buf.len();
            self.fixups.push((pos, lbl));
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
        self.emit_u8(0x0F);
        self.emit_u8(0x80 | (cc as u8));
        self.record_rel32(lbl);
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
        if dst.code() >= 4 {
            self.emit_rex(false, false, false, dst.hi());
        }
        self.emit_u8(0x0F);
        self.emit_u8(0x90 | (cc as u8));
        self.emit_u8(Self::modrm(3, 0, dst.lo()));

        // movzx dst32, dst8 (zero-extends to full 64-bit register)
        if dst.code() >= 4 {
            self.emit_rex(false, dst.hi(), false, dst.hi());
        }
        self.emit_u8(0x0F);
        self.emit_u8(0xB6);
        self.emit_u8(Self::modrm(3, dst.lo(), dst.lo()));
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
        self.emit_u8(0xF2);
        self.emit_rex(true, false, false, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x2A);
        self.emit_u8(Self::modrm(3, 0, src.lo()));
    }

    /// `movq dst64, xmm0` (copies raw 64-bit IEEE-754 bits from `xmm0` to GPR).
    #[inline(always)]
    pub fn movq_r64_xmm0(&mut self, dst: Reg) {
        self.emit_u8(0x66);
        self.emit_rex(true, false, false, dst.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x7E);
        self.emit_u8(Self::modrm(3, 0, dst.lo()));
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
}

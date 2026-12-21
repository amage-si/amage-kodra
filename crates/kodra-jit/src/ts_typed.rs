//! Wave 6B: TypeScript `Chunk::type_hints` Guarded Numeric Specialization &
//! GC-Sound 3-Way Runtime String-Key `GetElem` Inline Cache (`StrElemIcCell`).
//!
//! 1. **GC-Sound 3-Way String-Key `GetElem` IC (`StrElemIcCell`):**
//!    Eliminates Rust `jit_get_elem` calls on hot plain-object dynamic string indexing
//!    (e.g. `out[cfg.plan]` in `20_typescript_real_service.ts`, `zod`, `yaml`, `superjson`).
//!    Persists across invocations in a heap-pinned 56-byte cell guarded by
//!    `vm.heap.total_gc_runs == cell.gc_gen`, so GC string-slot reuse is 100% sound.
//!
//! 2. **TypeScript `Chunk::type_hints` Guarded Numeric Kernel (`TsNumericKernelPlan`):**
//!    When `chunk.type_hints` marks all parameters as `TsTypeHint::Number | Int32` on a pure
//!    numeric function (including `Math.floor`/`trunc`/`round`/`abs`/`ceil`/`sqrt`/`min`/`max`/
//!    `imul`, control flow, and loops), emits ONE entry tag guard and runs an unboxed `f64`
//!    Cranelift kernel with zero per-op type dispatch — falling back cleanly to the boxed body
//!    if a dynamic JS caller passes a string, object, BigInt, or non-number argument.

use crate::intrinsics::{classify_builtin, emit_box_f64_or_int, KnownBuiltin};
use crate::pic::{self, emit_is_tag, emit_load_slot, find_fused_method_calls};
use crate::collect_block_leaders;
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{
    types, AbiParam, Block, FuncRef, InstBuilder, MemFlagsData, Value as ClVal,
};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_jit::JITModule;
use cranelift_module::{FuncId, Module};
use kodra_ast::atoms;
use kodra_bytecode::{Chunk, Constant, Op, TsTypeHint};
use kodra_vm::heap::{Heap, NO_OVERFLOW};
use kodra_vm::{
    jit_helpers, ObjKind, Value, Vm, INLINE_SLOTS, JIT_EXCEPTION_BITS, TAG_INT, TAG_PRIM,
};
use rustc_hash::{FxHashMap, FxHashSet};

// ============================================================================
// 1. GC-Sound 3-Way Runtime String-Key `GetElem` Inline Cache
// ============================================================================

/// Byte offset of `vm.heap.total_gc_runs` inside `Vm` (verified at compile time).
pub const VM_TOTAL_GC_RUNS_OFFSET: i32 =
    (std::mem::offset_of!(Vm, heap) + std::mem::offset_of!(Heap, total_gc_runs)) as i32;

/// Byte offset of `vm.proto_epoch` inside `Vm` (verified at compile time).
pub const VM_PROTO_EPOCH_OFFSET: i32 = std::mem::offset_of!(Vm, proto_epoch) as i32;

/// Single way in a 3-way plain-object string-key `GetElem` inline cache.
///
/// Encoding of `byte_off`:
/// - `bit 31 == 0`: inline own slot byte offset (`16..=56`).
/// - `bit 31 == 1`: overflow own slot byte offset = `0x8000_0000 | (((slot - INLINE_SLOTS) as u32) * 8)`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct StrElemIcEntry {
    pub shape_id: u32,
    pub str_id: u32,
    pub byte_off: u32,
    pub _pad: u32,
}

/// Pinned 56-byte 3-way runtime `(shape_id, str_id, gc_gen) -> slot_enc` IC cell supporting
/// BOTH inline (`< 6`) AND overflow (`>= 6`) own slots on `ObjKind::Plain` objects.
/// Owned by `CraneliftJit` (declared AFTER `JITModule`s for drop-order safety).
#[repr(C)]
pub struct StrElemIcCell {
    pub gc_gen: u64,
    pub entries: [StrElemIcEntry; 3],
}

const _: () = assert!(std::mem::size_of::<StrElemIcEntry>() == 16);
const _: () = assert!(std::mem::offset_of!(StrElemIcEntry, shape_id) == 0);
const _: () = assert!(std::mem::offset_of!(StrElemIcEntry, str_id) == 4);
const _: () = assert!(std::mem::offset_of!(StrElemIcEntry, byte_off) == 8);
const _: () = assert!(std::mem::size_of::<StrElemIcCell>() == 56);
const _: () = assert!(std::mem::offset_of!(StrElemIcCell, gc_gen) == 0);
const _: () = assert!(std::mem::offset_of!(StrElemIcCell, entries) == 8);
const _: () = assert!(ObjKind::Plain as u8 == 0);

impl StrElemIcCell {
    pub const EMPTY_ENTRY: StrElemIcEntry = StrElemIcEntry {
        shape_id: u32::MAX,
        str_id: u32::MAX,
        byte_off: 0,
        _pad: 0,
    };

    pub const EMPTY: Self = Self {
        gc_gen: u64::MAX,
        entries: [Self::EMPTY_ENTRY; 3],
    };

    #[inline(always)]
    fn insert_mru(&mut self, cur_gc: u64, shape_id: u32, str_id: u32, enc: u32) {
        if self.gc_gen != cur_gc {
            self.entries = [Self::EMPTY_ENTRY; 3];
            self.gc_gen = cur_gc;
        }
        let pos = if self.entries[0].shape_id == shape_id && self.entries[0].str_id == str_id {
            0
        } else if self.entries[1].shape_id == shape_id && self.entries[1].str_id == str_id {
            1
        } else {
            2
        };
        for i in (1..=pos).rev() {
            self.entries[i] = self.entries[i - 1];
        }
        self.entries[0] = StrElemIcEntry {
            shape_id,
            str_id,
            byte_off: enc,
            _pad: 0,
        };
    }
}

/// Local `extern "C"` miss-fill helper for `StrElemIcCell`.
///
/// Verifies `ObjKind::Plain && !shape.has_own_accessor`, checks `accessors`,
/// resolves own data slot (inline `< 6` OR overflow `>= 6`), fills MRU way (wiping stale entries
/// when `gc_gen` changes), and returns the property `Value::bits()`. Returns `Value::EMPTY.bits()`
/// on prototype/missing/accessor/non-plain so caller falls back cleanly to `h.get_elem`.
/// Never allocates, never throws, never invalidates JIT object pointers.
pub extern "C" fn jit_get_str_elem_fill_ic(
    vm: *const Vm,
    obj_bits: u64,
    key_bits: u64,
    cell_ptr: *mut StrElemIcCell,
) -> u64 {
    let vm_ref = unsafe { &*vm };
    let Some(oid) = Value::from_bits(obj_bits).as_obj_id() else {
        return Value::EMPTY.bits();
    };
    let Some(sid) = Value::from_bits(key_bits).as_str_id() else {
        return Value::EMPTY.bits();
    };
    let obj = vm_ref.heap.objects[oid as usize];
    if obj.kind != ObjKind::Plain || vm_ref.heap.shapes.get(obj.shape).has_own_accessor {
        return Value::EMPTY.bits();
    }
    let s = vm_ref.heap.str_ref(sid);
    let Some(atom) = vm_ref.interner.lookup(s) else {
        return Value::EMPTY.bits();
    };
    if !vm_ref.heap.accessors.is_empty() && vm_ref.heap.accessors.contains_key(&(oid, atom)) {
        return Value::EMPTY.bits();
    }
    let Some(slot) = vm_ref.heap.shapes.get(obj.shape).lookup(atom) else {
        return Value::EMPTY.bits();
    };
    let cur_gc = vm_ref.heap.total_gc_runs as u64;
    if (slot as usize) < INLINE_SLOTS {
        let cell = unsafe { &mut *cell_ptr };
        cell.insert_mru(cur_gc, obj.shape, sid, 16u32 + (slot as u32) * 8);
        return obj.inline_slots[slot as usize].bits();
    }
    let ov_idx = (slot as usize) - INLINE_SLOTS;
    if obj.overflow != NO_OVERFLOW {
        if let Some(ov) = vm_ref.heap.overflow_slots.get(obj.overflow as usize) {
            if let Some(&v) = ov.get(ov_idx) {
                let ov_byte_off = ov_idx * 8;
                if ov_byte_off <= 0x7FFF_FFFF {
                    let cell = unsafe { &mut *cell_ptr };
                    cell.insert_mru(
                        cur_gc,
                        obj.shape,
                        sid,
                        0x8000_0000u32 | (ov_byte_off as u32),
                    );
                }
                return v.bits();
            }
        }
    }
    Value::EMPTY.bits()
}

/// Emits the inline 3-way GC-sound plain-object string-key `GetElem` lookup supporting BOTH
/// inline (`< 6`) AND overflow (`>= 6`) own slots.
/// Assumes caller has ALREADY verified `is_obj(obj) && is_str(key)`.
/// Jumps to `done(val)` on hit or filled miss, or `slow` for prototype/accessor/non-plain.
#[allow(clippy::too_many_arguments)]
pub fn emit_str_elem_ic_lookup(
    b: &mut FunctionBuilder,
    ptr_ty: types::Type,
    mem_trusted: MemFlagsData,
    vm_ptr: ClVal,
    objs_ptr: ClVal,
    obj: ClVal,
    key: ClVal,
    cell_ptr_u: usize,
    f_fill_ic: FuncRef,
    slow: Block,
    done: Block,
) {
    let oid32 = b.ins().ireduce(types::I32, obj);
    let oid = b.ins().uextend(ptr_ty, oid32);
    let obj_off = b.ins().ishl_imm_u(oid, 6);
    let obj_addr = b.ins().iadd(objs_ptr, obj_off);

    // Check `obj.kind == Plain (0)` (own accessors are excluded via Shape::has_own_accessor).
    let kind = b.ins().uload8(types::I32, mem_trusted, obj_addr, 4);
    let plain_ok = b.ins().icmp_imm_s(IntCC::Equal, kind, 0);
    let chk_gc = b.create_block();
    b.ins().brif(plain_ok, chk_gc, &[], slow, &[]);

    b.switch_to_block(chk_gc);
    let cptr = b.ins().iconst(ptr_ty, cell_ptr_u as i64);
    let cur_gc = b
        .ins()
        .load(types::I64, mem_trusted, vm_ptr, VM_TOTAL_GC_RUNS_OFFSET);
    let cell_gc = b.ins().load(types::I64, mem_trusted, cptr, 0);
    let gc_ok = b.ins().icmp(IntCC::Equal, cur_gc, cell_gc);
    let chk0 = b.create_block();
    let ic_miss = b.create_block();
    b.set_cold_block(ic_miss);
    b.ins().brif(gc_ok, chk0, &[], ic_miss, &[]);

    b.switch_to_block(chk0);
    let shape32 = b.ins().load(types::I32, mem_trusted, obj_addr, 0);
    let sid32 = b.ins().ireduce(types::I32, key);
    let hit_blk = b.create_block();
    b.append_block_param(hit_blk, types::I32);
    let chk1 = b.create_block();
    let chk2 = b.create_block();

    #[cfg(target_endian = "little")]
    {
        let shape64 = b.ins().uextend(types::I64, shape32);
        let sid64 = b.ins().uextend(types::I64, sid32);
        let sid_hi = b.ins().ishl_imm_u(sid64, 32);
        let pair = b.ins().bor(sid_hi, shape64);

        let p0 = b.ins().load(types::I64, mem_trusted, cptr, 8);
        let o0 = b.ins().load(types::I32, mem_trusted, cptr, 16);
        let m0 = b.ins().icmp(IntCC::Equal, pair, p0);
        b.ins().brif(m0, hit_blk, &[o0.into()], chk1, &[]);

        b.switch_to_block(chk1);
        let p1 = b.ins().load(types::I64, mem_trusted, cptr, 24);
        let o1 = b.ins().load(types::I32, mem_trusted, cptr, 32);
        let m1 = b.ins().icmp(IntCC::Equal, pair, p1);
        b.ins().brif(m1, hit_blk, &[o1.into()], chk2, &[]);

        b.switch_to_block(chk2);
        let p2 = b.ins().load(types::I64, mem_trusted, cptr, 40);
        let o2 = b.ins().load(types::I32, mem_trusted, cptr, 48);
        let m2 = b.ins().icmp(IntCC::Equal, pair, p2);
        b.ins().brif(m2, hit_blk, &[o2.into()], ic_miss, &[]);
    }

    #[cfg(not(target_endian = "little"))]
    {
        let s0 = b.ins().load(types::I32, mem_trusted, cptr, 8);
        let k0 = b.ins().load(types::I32, mem_trusted, cptr, 12);
        let o0 = b.ins().load(types::I32, mem_trusted, cptr, 16);
        let ms0 = b.ins().icmp(IntCC::Equal, shape32, s0);
        let mk0 = b.ins().icmp(IntCC::Equal, sid32, k0);
        let m0 = b.ins().band(ms0, mk0);
        b.ins().brif(m0, hit_blk, &[o0.into()], chk1, &[]);

        b.switch_to_block(chk1);
        let s1 = b.ins().load(types::I32, mem_trusted, cptr, 24);
        let k1 = b.ins().load(types::I32, mem_trusted, cptr, 28);
        let o1 = b.ins().load(types::I32, mem_trusted, cptr, 32);
        let ms1 = b.ins().icmp(IntCC::Equal, shape32, s1);
        let mk1 = b.ins().icmp(IntCC::Equal, sid32, k1);
        let m1 = b.ins().band(ms1, mk1);
        b.ins().brif(m1, hit_blk, &[o1.into()], chk2, &[]);

        b.switch_to_block(chk2);
        let s2 = b.ins().load(types::I32, mem_trusted, cptr, 40);
        let k2 = b.ins().load(types::I32, mem_trusted, cptr, 44);
        let o2 = b.ins().load(types::I32, mem_trusted, cptr, 48);
        let ms2 = b.ins().icmp(IntCC::Equal, shape32, s2);
        let mk2 = b.ins().icmp(IntCC::Equal, sid32, k2);
        let m2 = b.ins().band(ms2, mk2);
        b.ins().brif(m2, hit_blk, &[o2.into()], ic_miss, &[]);
    }

    b.switch_to_block(hit_blk);
    let enc32 = b.block_params(hit_blk)[0];
    let is_ov = b.ins().icmp_imm_s(IntCC::SignedLessThan, enc32, 0);
    let inline_blk = b.create_block();
    let ov_blk = b.create_block();
    b.set_cold_block(ov_blk);
    b.ins().brif(is_ov, ov_blk, &[], inline_blk, &[]);

    b.switch_to_block(inline_blk);
    let byte_off = b.ins().uextend(ptr_ty, enc32);
    let prop_ptr = b.ins().iadd(obj_addr, byte_off);
    let val = b.ins().load(types::I64, mem_trusted, prop_ptr, 0);
    b.ins().jump(done, &[val.into()]);

    b.switch_to_block(ov_blk);
    let ov_id32 = b.ins().load(types::I32, mem_trusted, obj_addr, 12);
    let is_no_ov = b.ins().icmp_imm_s(IntCC::Equal, ov_id32, -1);
    let chk_ov_len = b.create_block();
    b.set_cold_block(chk_ov_len);
    b.ins().brif(is_no_ov, slow, &[], chk_ov_len, &[]);

    b.switch_to_block(chk_ov_len);
    let ov_hdrs_ptr = b.ins().load(ptr_ty, mem_trusted, vm_ptr, 48);
    let ov_id = b.ins().uextend(ptr_ty, ov_id32);
    let hdr_off = b.ins().ishl_imm_u(ov_id, 4);
    let hdr_addr = b.ins().iadd(ov_hdrs_ptr, hdr_off);
    let ov_len = b.ins().load(ptr_ty, mem_trusted, hdr_addr, 8);
    let ov_len_bytes = b.ins().ishl_imm_u(ov_len, 3);
    let ov_byte_off32 = b.ins().band_imm_u(enc32, 0x7FFF_FFFF);
    let ov_byte_off = b.ins().uextend(ptr_ty, ov_byte_off32);
    let in_bounds = b.ins().icmp(IntCC::UnsignedLessThan, ov_byte_off, ov_len_bytes);
    let do_ov_load = b.create_block();
    b.set_cold_block(do_ov_load);
    b.ins().brif(in_bounds, do_ov_load, &[], slow, &[]);

    b.switch_to_block(do_ov_load);
    let ov_ptr = b.ins().load(ptr_ty, mem_trusted, hdr_addr, 0);
    let ov_elem_addr = b.ins().iadd(ov_ptr, ov_byte_off);
    let ov_val = b.ins().load(types::I64, mem_trusted, ov_elem_addr, 0);
    b.ins().jump(done, &[ov_val.into()]);

    b.switch_to_block(ic_miss);
    let call = b.ins().call(f_fill_ic, &[vm_ptr, obj, key, cptr]);
    let res = b.inst_results(call)[0];
    let empty_c = b.ins().iconst(types::I64, Value::EMPTY.bits() as i64);
    let hit_fill = b.ins().icmp(IntCC::NotEqual, res, empty_c);
    b.ins().brif(hit_fill, done, &[res.into()], slow, &[]);
}

/// Entry in a 3-way GC- and proto-epoch-sound plain-object string-key `SetElem` inline cache.
///
/// Encoding of `byte_off`:
/// - `bit 31 == 0 && bit 30 == 0`: existing writable own inline slot byte offset (`16..=56`).
/// - `bit 31 == 1`: existing writable own overflow slot byte offset = `0x8000_0000 | ((slot - 6) * 8)`.
/// - `bit 30 == 1`: inline own shape transition (`byte_off = enc & 0x3FFF_FFFF`, `obj.shape = new_shape`,
///   `obj.slot_len = ((byte_off - 8) >> 3)`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SetStrElemIcEntry {
    pub shape_id: u32,
    pub str_id: u32,
    pub byte_off: u32,
    pub new_shape: u32,
}

/// Pinned 56-byte 3-way runtime `(shape_id, str_id, ic_valid_epoch)` IC cell for `Op::SetElem`
/// on `Plain[str] = val` (inline overwrite, overflow overwrite, and inline shape transition).
#[repr(C)]
pub struct SetStrElemIcCell {
    pub valid_epoch: u64,
    pub entries: [SetStrElemIcEntry; 3],
}

const _: () = assert!(std::mem::size_of::<SetStrElemIcEntry>() == 16);
const _: () = assert!(std::mem::offset_of!(SetStrElemIcEntry, shape_id) == 0);
const _: () = assert!(std::mem::offset_of!(SetStrElemIcEntry, str_id) == 4);
const _: () = assert!(std::mem::offset_of!(SetStrElemIcEntry, byte_off) == 8);
const _: () = assert!(std::mem::offset_of!(SetStrElemIcEntry, new_shape) == 12);
const _: () = assert!(std::mem::size_of::<SetStrElemIcCell>() == 56);
const _: () = assert!(std::mem::offset_of!(SetStrElemIcCell, valid_epoch) == 0);
const _: () = assert!(std::mem::offset_of!(SetStrElemIcCell, entries) == 8);

impl SetStrElemIcCell {
    pub const EMPTY_ENTRY: SetStrElemIcEntry = SetStrElemIcEntry {
        shape_id: u32::MAX,
        str_id: u32::MAX,
        byte_off: 0,
        new_shape: u32::MAX,
    };

    pub const EMPTY: Self = Self {
        valid_epoch: u64::MAX,
        entries: [Self::EMPTY_ENTRY; 3],
    };

    #[inline(always)]
    fn insert_mru(
        &mut self,
        valid_epoch: u64,
        shape_id: u32,
        str_id: u32,
        byte_off: u32,
        new_shape: u32,
    ) {
        if self.valid_epoch != valid_epoch {
            self.entries = [Self::EMPTY_ENTRY; 3];
            self.valid_epoch = valid_epoch;
        }
        let pos = if self.entries[0].shape_id == shape_id && self.entries[0].str_id == str_id {
            0
        } else if self.entries[1].shape_id == shape_id && self.entries[1].str_id == str_id {
            1
        } else {
            2
        };
        for i in (1..=pos).rev() {
            self.entries[i] = self.entries[i - 1];
        }
        self.entries[0] = SetStrElemIcEntry {
            shape_id,
            str_id,
            byte_off,
            new_shape,
        };
    }
}

/// Slow-path `SetElem` miss-fill helper for `Plain[str] = val`, populating a 3-way GC- and
/// proto-epoch-sound `SetStrElemIcCell` for writable own inline/overflow slots AND inline
/// shape transitions (with Bug C2 prototype-chain soundness checks).
pub extern "C" fn jit_set_str_elem_fill_ic(
    vm: *mut Vm,
    obj_bits: u64,
    key_bits: u64,
    val_bits: u64,
    cell_ptr: *mut SetStrElemIcCell,
) -> u64 {
    // Once the 3-way inline IC is saturated for the active epoch (e.g. polymorphic object-builder
    // loops `out[k] = v` with 15+ keys), skip per-call MRU thrashing & proto-chain re-walks and
    // dispatch straight to `jit_set_elem` (backed by VM's 1024-entry `set_elem_trans_cache`).
    {
        let vm_ref = unsafe { &*vm };
        let cell = unsafe { &*cell_ptr };
        let cur_ep = vm_ref
            .proto_epoch
            .wrapping_add((vm_ref.heap.total_gc_runs as u64).wrapping_shl(32));
        if cell.valid_epoch == cur_ep && cell.entries[2].shape_id != u32::MAX {
            return jit_helpers::jit_set_elem(vm, obj_bits, key_bits, val_bits);
        }
    }
    let pre_info = {
        let vm_ref = unsafe { &*vm };
        Value::from_bits(obj_bits).as_obj_id().and_then(|oid| {
            if oid == vm_ref.global_obj {
                return None;
            }
            let sid = Value::from_bits(key_bits).as_str_id()?;
            let hdr = vm_ref.heap.objects.get(oid as usize)?;
            (hdr.kind == ObjKind::Plain
                && (hdr.flags & pic::SET_PROP_FORBIDDEN_FLAGS) == 0
                && !vm_ref.heap.shapes.get(hdr.shape).has_own_accessor)
                .then_some((oid, hdr.shape, sid))
        })
    };
    let res = jit_helpers::jit_set_elem(vm, obj_bits, key_bits, val_bits);
    if res == JIT_EXCEPTION_BITS {
        return res;
    }
    let vm_ref = unsafe { &*vm };
    let Some((oid, old_shape, sid)) = pre_info else {
        return res;
    };
    let hdr = vm_ref.heap.objects[oid as usize];
    if hdr.kind != ObjKind::Plain
        || (hdr.flags & pic::SET_PROP_FORBIDDEN_FLAGS) != 0
        || vm_ref.heap.shapes.get(hdr.shape).has_own_accessor
    {
        return res;
    }
    let s = vm_ref.heap.str_ref(sid);
    if s == "__proto__"
        || s.starts_with("__kodra_priv_")
        || s.as_bytes().first().is_some_and(u8::is_ascii_digit)
    {
        return res;
    }
    let Some(atom) = vm_ref.interner.lookup(s) else {
        return res;
    };
    if !vm_ref.heap.accessors.is_empty() && vm_ref.heap.accessors.contains_key(&(oid, atom)) {
        return res;
    }
    let cell = unsafe { &mut *cell_ptr };
    let cur_ep = vm_ref
        .proto_epoch
        .wrapping_add((vm_ref.heap.total_gc_runs as u64).wrapping_shl(32));
    if hdr.shape == old_shape {
        if let Some(slot) = vm_ref.heap.shapes.get(hdr.shape).lookup(atom) {
            let enc = if (slot as usize) < INLINE_SLOTS {
                16u32 + (slot as u32) * 8
            } else {
                let ov_byte_off = ((slot as usize) - INLINE_SLOTS) * 8;
                if ov_byte_off <= 0x7FFF_FFFF {
                    0x8000_0000u32 | (ov_byte_off as u32)
                } else {
                    return res;
                }
            };
            cell.insert_mru(cur_ep, old_shape, sid, enc, old_shape);
        }
    } else {
        let old_sh = vm_ref.heap.shapes.get(old_shape);
        let new_sh = vm_ref.heap.shapes.get(hdr.shape);
        if !old_sh.has_own_accessor
            && !new_sh.has_own_accessor
            && old_sh.proto == new_sh.proto
            && old_sh.lookup(atom).is_none()
            && old_sh.prop_order.len() + 1 == new_sh.prop_order.len()
        {
            if let Some(slot) = new_sh.lookup(atom) {
                if (slot as usize) < INLINE_SLOTS
                    && (slot as usize) == old_sh.prop_order.len()
                    && hdr.slot_len == (slot as u16) + 1
                    && pic::proto_chain_clean_for_transition(vm_ref, old_shape, atom)
                {
                    let enc = 0x4000_0000u32 | (16u32 + (slot as u32) * 8);
                    cell.insert_mru(cur_ep, old_shape, sid, enc, hdr.shape);
                }
            }
        }
    }
    res
}

/// Emits the inline 3-way `SetStrElemIcCell` store for `Plain[str] = val` (inline overwrite,
/// overflow overwrite, and inline shape transition with GC-sound `slot_len` update).
/// Assumes caller has ALREADY verified `is_obj(obj) && is_str(key)`.
/// Jumps to `hit_overwrite` on overwrite, `hit_transition` on shape transition, `miss_fill`
/// on IC miss/epoch mismatch (to call `jit_set_str_elem_fill_ic`), or `slow` on non-plain/restricted.
#[allow(clippy::too_many_arguments)]
pub fn emit_set_str_elem_ic_store(
    b: &mut FunctionBuilder,
    ptr_ty: types::Type,
    mem_trusted: MemFlagsData,
    vm_ptr: ClVal,
    objs_ptr: ClVal,
    obj: ClVal,
    key: ClVal,
    val: ClVal,
    cell_ptr_u: usize,
    slow: Block,
    miss_fill: Block,
    hit_overwrite: Block,
    hit_transition: Block,
) {
    let oid32 = b.ins().ireduce(types::I32, obj);
    let oid = b.ins().uextend(ptr_ty, oid32);
    let obj_off = b.ins().ishl_imm_u(oid, 6);
    let obj_addr = b.ins().iadd(objs_ptr, obj_off);

    let chk_ep = b.create_block();
    #[cfg(target_endian = "little")]
    {
        let kf16 = b.ins().uload16(types::I32, mem_trusted, obj_addr, 4);
        let masked = b.ins().band_imm_u(kf16, pic::SET_PROP_KIND_FLAGS_MASK as i64);
        let ok = b.ins().icmp_imm_s(IntCC::Equal, masked, 0);
        b.ins().brif(ok, chk_ep, &[], slow, &[]);
    }
    #[cfg(not(target_endian = "little"))]
    {
        let kind = b.ins().uload8(types::I32, mem_trusted, obj_addr, 4);
        let flags = b.ins().uload8(types::I32, mem_trusted, obj_addr, 5);
        let is_plain = b.ins().icmp_imm_s(IntCC::Equal, kind, 0);
        let restr = b.ins().band_imm_u(flags, pic::SET_PROP_FORBIDDEN_FLAGS as i64);
        let ok_flags = b.ins().icmp_imm_s(IntCC::Equal, restr, 0);
        let ok = b.ins().band(is_plain, ok_flags);
        b.ins().brif(ok, chk_ep, &[], slow, &[]);
    }

    b.switch_to_block(chk_ep);
    let cptr = b.ins().iconst(ptr_ty, cell_ptr_u as i64);
    let gc_runs = b
        .ins()
        .load(types::I64, mem_trusted, vm_ptr, VM_TOTAL_GC_RUNS_OFFSET);
    let gc_hi = b.ins().ishl_imm_u(gc_runs, 32);
    let proto_ep = b
        .ins()
        .load(types::I64, mem_trusted, vm_ptr, VM_PROTO_EPOCH_OFFSET);
    let cur_ep = b.ins().iadd(proto_ep, gc_hi);
    let cell_ep = b.ins().load(types::I64, mem_trusted, cptr, 0);
    let ep_ok = b.ins().icmp(IntCC::Equal, cur_ep, cell_ep);
    let chk0 = b.create_block();
    b.ins().brif(ep_ok, chk0, &[], miss_fill, &[]);

    b.switch_to_block(chk0);
    let shape32 = b.ins().load(types::I32, mem_trusted, obj_addr, 0);
    let sid32 = b.ins().ireduce(types::I32, key);
    let hit_blk = b.create_block();
    b.append_block_param(hit_blk, types::I32); // enc
    b.append_block_param(hit_blk, types::I32); // new_shape
    let chk1 = b.create_block();
    let chk2 = b.create_block();

    #[cfg(target_endian = "little")]
    {
        let shape64 = b.ins().uextend(types::I64, shape32);
        let sid64 = b.ins().uextend(types::I64, sid32);
        let sid_hi = b.ins().ishl_imm_u(sid64, 32);
        let pair = b.ins().bor(sid_hi, shape64);

        let p0 = b.ins().load(types::I64, mem_trusted, cptr, 8);
        let o0 = b.ins().load(types::I32, mem_trusted, cptr, 16);
        let n0 = b.ins().load(types::I32, mem_trusted, cptr, 20);
        let m0 = b.ins().icmp(IntCC::Equal, pair, p0);
        b.ins().brif(m0, hit_blk, &[o0.into(), n0.into()], chk1, &[]);

        b.switch_to_block(chk1);
        let p1 = b.ins().load(types::I64, mem_trusted, cptr, 24);
        let o1 = b.ins().load(types::I32, mem_trusted, cptr, 32);
        let n1 = b.ins().load(types::I32, mem_trusted, cptr, 36);
        let m1 = b.ins().icmp(IntCC::Equal, pair, p1);
        b.ins().brif(m1, hit_blk, &[o1.into(), n1.into()], chk2, &[]);

        b.switch_to_block(chk2);
        let p2 = b.ins().load(types::I64, mem_trusted, cptr, 40);
        let o2 = b.ins().load(types::I32, mem_trusted, cptr, 48);
        let n2 = b.ins().load(types::I32, mem_trusted, cptr, 52);
        let m2 = b.ins().icmp(IntCC::Equal, pair, p2);
        b.ins()
            .brif(m2, hit_blk, &[o2.into(), n2.into()], miss_fill, &[]);
    }

    #[cfg(not(target_endian = "little"))]
    {
        let s0 = b.ins().load(types::I32, mem_trusted, cptr, 8);
        let k0 = b.ins().load(types::I32, mem_trusted, cptr, 12);
        let o0 = b.ins().load(types::I32, mem_trusted, cptr, 16);
        let n0 = b.ins().load(types::I32, mem_trusted, cptr, 20);
        let ms0 = b.ins().icmp(IntCC::Equal, shape32, s0);
        let mk0 = b.ins().icmp(IntCC::Equal, sid32, k0);
        let m0 = b.ins().band(ms0, mk0);
        b.ins().brif(m0, hit_blk, &[o0.into(), n0.into()], chk1, &[]);

        b.switch_to_block(chk1);
        let s1 = b.ins().load(types::I32, mem_trusted, cptr, 24);
        let k1 = b.ins().load(types::I32, mem_trusted, cptr, 28);
        let o1 = b.ins().load(types::I32, mem_trusted, cptr, 32);
        let n1 = b.ins().load(types::I32, mem_trusted, cptr, 36);
        let ms1 = b.ins().icmp(IntCC::Equal, shape32, s1);
        let mk1 = b.ins().icmp(IntCC::Equal, sid32, k1);
        let m1 = b.ins().band(ms1, mk1);
        b.ins().brif(m1, hit_blk, &[o1.into(), n1.into()], chk2, &[]);

        b.switch_to_block(chk2);
        let s2 = b.ins().load(types::I32, mem_trusted, cptr, 40);
        let k2 = b.ins().load(types::I32, mem_trusted, cptr, 44);
        let o2 = b.ins().load(types::I32, mem_trusted, cptr, 48);
        let n2 = b.ins().load(types::I32, mem_trusted, cptr, 52);
        let ms2 = b.ins().icmp(IntCC::Equal, shape32, s2);
        let mk2 = b.ins().icmp(IntCC::Equal, sid32, k2);
        let m2 = b.ins().band(ms2, mk2);
        b.ins()
            .brif(m2, hit_blk, &[o2.into(), n2.into()], miss_fill, &[]);
    }

    b.switch_to_block(hit_blk);
    let enc32 = b.block_params(hit_blk)[0];
    let new_shape = b.block_params(hit_blk)[1];
    let is_ov = b.ins().icmp_imm_s(IntCC::SignedLessThan, enc32, 0);
    let non_ov_blk = b.create_block();
    let ov_blk = b.create_block();
    b.set_cold_block(ov_blk);
    b.ins().brif(is_ov, ov_blk, &[], non_ov_blk, &[]);

    b.switch_to_block(non_ov_blk);
    let trans_bit = b.ins().band_imm_u(enc32, 0x4000_0000);
    let is_trans = b.ins().icmp_imm_s(IntCC::NotEqual, trans_bit, 0);
    let inline_ow_blk = b.create_block();
    let trans_blk = b.create_block();
    b.ins().brif(is_trans, trans_blk, &[], inline_ow_blk, &[]);

    b.switch_to_block(inline_ow_blk);
    let byte_off = b.ins().uextend(ptr_ty, enc32);
    let prop_ptr = b.ins().iadd(obj_addr, byte_off);
    b.ins().store(mem_trusted, val, prop_ptr, 0);
    b.ins().jump(hit_overwrite, &[]);

    b.switch_to_block(trans_blk);
    let t_off32 = b.ins().band_imm_u(enc32, 0x3FFF_FFFF);
    let t_off = b.ins().uextend(ptr_ty, t_off32);
    let t_ptr = b.ins().iadd(obj_addr, t_off);
    b.ins().store(mem_trusted, val, t_ptr, 0);
    b.ins().store(mem_trusted, new_shape, obj_addr, 0);
    let sl_sub = b.ins().iadd_imm_s(t_off32, -8);
    let sl_32 = b.ins().ushr_imm_u(sl_sub, 3);
    let sl_16 = b.ins().ireduce(types::I16, sl_32);
    b.ins().store(mem_trusted, sl_16, obj_addr, 6);
    b.ins().jump(hit_transition, &[]);

    b.switch_to_block(ov_blk);
    let ov_id32 = b.ins().load(types::I32, mem_trusted, obj_addr, 12);
    let is_no_ov = b.ins().icmp_imm_s(IntCC::Equal, ov_id32, -1);
    let chk_ov_len = b.create_block();
    b.set_cold_block(chk_ov_len);
    b.ins().brif(is_no_ov, slow, &[], chk_ov_len, &[]);

    b.switch_to_block(chk_ov_len);
    let ov_hdrs_ptr = b.ins().load(ptr_ty, mem_trusted, vm_ptr, 48);
    let ov_id = b.ins().uextend(ptr_ty, ov_id32);
    let hdr_off = b.ins().ishl_imm_u(ov_id, 4);
    let hdr_addr = b.ins().iadd(ov_hdrs_ptr, hdr_off);
    let ov_len = b.ins().load(ptr_ty, mem_trusted, hdr_addr, 8);
    let ov_len_bytes = b.ins().ishl_imm_u(ov_len, 3);
    let ov_byte_off32 = b.ins().band_imm_u(enc32, 0x7FFF_FFFF);
    let ov_byte_off = b.ins().uextend(ptr_ty, ov_byte_off32);
    let in_bounds = b.ins().icmp(IntCC::UnsignedLessThan, ov_byte_off, ov_len_bytes);
    let do_ov_store = b.create_block();
    b.set_cold_block(do_ov_store);
    b.ins().brif(in_bounds, do_ov_store, &[], slow, &[]);

    b.switch_to_block(do_ov_store);
    let ov_ptr = b.ins().load(ptr_ty, mem_trusted, hdr_addr, 0);
    let ov_elem_addr = b.ins().iadd(ov_ptr, ov_byte_off);
    b.ins().store(mem_trusted, val, ov_elem_addr, 0);
    b.ins().jump(hit_overwrite, &[]);
}

// ============================================================================
// 2. TypeScript `Chunk::type_hints` Guarded Unboxed Numeric Kernel
// ============================================================================

#[derive(Clone, Copy)]
pub struct TsMathSite {
    pub builtin: KnownBuiltin,
    pub math_oid: u32,
    pub math_shape: u32,
    pub fn_slot: u16,
    pub expected_fn_bits: u64,
}

/// Analyzed plan for a guarded unboxed `f64` TypeScript numeric function.
pub struct TsNumericKernelPlan {
    pub param_hints: Vec<TsTypeHint>,
    pub math_global_bits: Option<u64>,
    pub math_calls: FxHashMap<usize, TsMathSite>,
    pub fused_get_pcs: FxHashSet<usize>,
    pub bool_regs: Vec<bool>,
    pub has_backedge: bool,
}

/// Analyzes whether `chunk` (which must have `chunk.type_hints`) is eligible for a
/// single-entry-guarded unboxed `f64` TypeScript numeric specialization kernel.
pub fn analyze_ts_numeric_kernel(vm: &Vm, chunk: &Chunk) -> Option<TsNumericKernelPlan> {
    let hints = chunk.type_hints.as_ref()?;
    let param_count = chunk.param_count as usize;
    if param_count == 0
        || param_count > 4
        || hints.param_types.len() < param_count
        || chunk.has_rest_param
        || chunk.is_async
        || chunk.is_generator
        || chunk.uses_arguments
        || !chunk.upvalues.is_empty()
        || chunk.code.is_empty()
        || chunk.code.len() > 96
        || chunk.max_regs > 32
    {
        return None;
    }

    let param_hints: Vec<TsTypeHint> = hints.param_types[..param_count].to_vec();
    if !param_hints
        .iter()
        .all(|t| matches!(t, TsTypeHint::Number | TsTypeHint::Int32))
    {
        return None;
    }

    let leaders = collect_block_leaders(chunk);
    let fused = find_fused_method_calls(chunk, &leaders);
    let max_regs = chunk.max_regs as usize;
    let code_len = chunk.code.len();

    let mut is_math = vec![false; max_regs];
    let mut bool_regs = vec![false; max_regs];
    let mut num_regs = vec![false; max_regs];
    for r in 0..param_count {
        num_regs[r] = true;
    }

    let mut math_global_bits: Option<u64> = None;
    let mut math_calls: FxHashMap<usize, TsMathSite> = FxHashMap::default();
    let mut fused_get_pcs: FxHashSet<usize> = FxHashSet::default();
    let mut has_backedge = false;

    for (pc, &ins) in chunk.code.iter().enumerate() {
        if leaders.contains(&pc) {
            is_math.fill(false);
        }
        if let Some(info) = fused.by_get.get(&pc) {
            if is_math[info.recv_reg as usize] {
                let ic = chunk.prop_ics.get(info.ic_idx)?;
                let math_oid = vm.get_global(atoms::MATH)?.as_obj_id()?;
                let math_shape = vm.heap.objects[math_oid as usize].shape;
                let slot = vm.heap.shapes.get(math_shape).lookup(ic.atom)?;
                let fn_val = vm.heap.get_slot(math_oid, slot);
                let kb = classify_builtin(vm, fn_val)?;
                if matches!(
                    kb,
                    KnownBuiltin::MathFloor
                        | KnownBuiltin::MathCeil
                        | KnownBuiltin::MathTrunc
                        | KnownBuiltin::MathRound
                        | KnownBuiltin::MathAbs
                        | KnownBuiltin::MathSqrt
                        | KnownBuiltin::MathMin
                        | KnownBuiltin::MathMax
                        | KnownBuiltin::MathImul
                ) {
                    fused_get_pcs.insert(pc);
                    is_math[ins.dst as usize] = false;
                    continue;
                }
            }
            return None;
        }

        match ins.op {
            Op::GetGlobal => {
                if kodra_ast::Atom(ins.get_u32()) != atoms::MATH {
                    return None;
                }
                let mv = vm.get_global(atoms::MATH)?;
                mv.as_obj_id()?;
                math_global_bits = Some(mv.bits());
                is_math[ins.dst as usize] = true;
            }
            Op::LoadUndefined => {
                // Allowed only as dead `let`-slot pre-initialization; the must-init CFG pass
                // below rejects the kernel if this register is ever read before a numeric/bool write.
                is_math[ins.dst as usize] = false;
            }
            Op::LoadInt => {
                is_math[ins.dst as usize] = false;
                num_regs[ins.dst as usize] = true;
            }
            Op::LoadConst => {
                let ci = ins.get_u32() as usize;
                if !matches!(chunk.consts.get(ci), Some(Constant::Float(_))) {
                    return None;
                }
                is_math[ins.dst as usize] = false;
                num_regs[ins.dst as usize] = true;
            }
            Op::LoadBool => {
                is_math[ins.dst as usize] = false;
                bool_regs[ins.dst as usize] = true;
            }
            Op::Move => {
                if is_math[ins.a as usize] {
                    return None;
                }
                is_math[ins.dst as usize] = false;
                bool_regs[ins.dst as usize] |= bool_regs[ins.a as usize];
                num_regs[ins.dst as usize] |= num_regs[ins.a as usize];
            }
            Op::Add
            | Op::Sub
            | Op::Mul
            | Op::Div
            | Op::Mod
            | Op::BitAnd
            | Op::BitOr
            | Op::BitXor
            | Op::Shl
            | Op::Shr
            | Op::Ushr => {
                if is_math[ins.a as usize] || is_math[ins.b as usize] {
                    return None;
                }
                if bool_regs[ins.a as usize] || bool_regs[ins.b as usize] {
                    return None;
                }
                is_math[ins.dst as usize] = false;
                num_regs[ins.dst as usize] = true;
            }
            Op::AddIntImm | Op::Neg | Op::BitNot => {
                if is_math[ins.a as usize] || bool_regs[ins.a as usize] {
                    return None;
                }
                is_math[ins.dst as usize] = false;
                num_regs[ins.dst as usize] = true;
            }
            Op::Inc | Op::Dec => {
                if is_math[ins.dst as usize] || bool_regs[ins.dst as usize] {
                    return None;
                }
                is_math[ins.dst as usize] = false;
                num_regs[ins.dst as usize] = true;
            }
            Op::Lt | Op::Lte | Op::Gt | Op::Gte | Op::StrictEq | Op::StrictNeq => {
                if is_math[ins.a as usize]
                    || is_math[ins.b as usize]
                    || bool_regs[ins.a as usize]
                    || bool_regs[ins.b as usize]
                {
                    return None;
                }
                is_math[ins.dst as usize] = false;
                bool_regs[ins.dst as usize] = true;
            }
            Op::CallThis => {
                let info = fused.by_call.get(&pc)?;
                if !fused_get_pcs.contains(&info.get_pc) || !is_math[info.recv_reg as usize] {
                    return None;
                }
                let ic = chunk.prop_ics.get(info.ic_idx)?;
                let math_oid = vm.get_global(atoms::MATH)?.as_obj_id()?;
                let math_shape = vm.heap.objects[math_oid as usize].shape;
                let fn_slot = vm.heap.shapes.get(math_shape).lookup(ic.atom)?;
                let fn_val = vm.heap.get_slot(math_oid, fn_slot);
                let builtin = classify_builtin(vm, fn_val)?;
                let argc = ins.flags as usize;
                let arg_base = ins.b as usize + 1;
                let expected_argc = match builtin {
                    KnownBuiltin::MathFloor
                    | KnownBuiltin::MathCeil
                    | KnownBuiltin::MathTrunc
                    | KnownBuiltin::MathRound
                    | KnownBuiltin::MathAbs
                    | KnownBuiltin::MathSqrt => 1,
                    KnownBuiltin::MathMin | KnownBuiltin::MathMax | KnownBuiltin::MathImul => 2,
                    _ => return None,
                };
                if argc != expected_argc {
                    return None;
                }
                for i in 0..argc {
                    let ar = arg_base + i;
                    if ar >= max_regs || is_math[ar] || bool_regs[ar] {
                        return None;
                    }
                }
                math_calls.insert(
                    pc,
                    TsMathSite {
                        builtin,
                        math_oid,
                        math_shape,
                        fn_slot,
                        expected_fn_bits: fn_val.bits(),
                    },
                );
                is_math[ins.dst as usize] = false;
                num_regs[ins.dst as usize] = true;
            }
            Op::Jump => {
                let tgt = ins.get_u32() as usize;
                if tgt >= code_len {
                    return None;
                }
                if tgt <= pc {
                    has_backedge = true;
                }
            }
            Op::JumpIfFalse | Op::JumpIfTrue => {
                let tgt = ins.get_u32() as usize;
                if tgt >= code_len {
                    return None;
                }
                if tgt <= pc {
                    has_backedge = true;
                }
                if is_math[ins.dst as usize] {
                    return None;
                }
            }
            Op::LtJumpFalse
            | Op::LteJumpFalse
            | Op::GtJumpFalse
            | Op::GteJumpFalse
            | Op::StrictEqJumpFalse
            | Op::StrictNeqJumpFalse => {
                let tgt = ins.b as usize;
                if tgt >= code_len {
                    return None;
                }
                if tgt <= pc {
                    has_backedge = true;
                }
                if is_math[ins.dst as usize]
                    || is_math[ins.a as usize]
                    || bool_regs[ins.dst as usize]
                    || bool_regs[ins.a as usize]
                {
                    return None;
                }
            }
            Op::Return => {
                if is_math[ins.a as usize] || (bool_regs[ins.a as usize] && num_regs[ins.a as usize])
                {
                    return None;
                }
            }
            Op::ReturnUndefined => {}
            _ => return None,
        }
    }

    // Verify no register is read uninitialized (must-init forward fixed-point across CFG).
    let mut init_in: Vec<Option<Vec<bool>>> = vec![None; code_len];
    let mut entry_init = vec![false; max_regs];
    for r in 0..param_count {
        entry_init[r] = true;
    }
    init_in[0] = Some(entry_init);
    let mut changed = true;
    while changed {
        changed = false;
        for pc in 0..code_len {
            let Some(mut cur) = init_in[pc].clone() else {
                continue;
            };
            let ins = chunk.code[pc];
            if ins.op == Op::LoadUndefined {
                if (ins.dst as usize) < max_regs {
                    cur[ins.dst as usize] = false;
                }
            } else if let Some(w) = pic::instr_writes_reg(ins) {
                if (w as usize) < max_regs {
                    cur[w as usize] = true;
                }
            }
            let mut push = |tgt: usize| {
                if tgt >= code_len {
                    return;
                }
                match &mut init_in[tgt] {
                    None => {
                        init_in[tgt] = Some(cur.clone());
                        changed = true;
                    }
                    Some(prev) => {
                        for r in 0..max_regs {
                            let n = prev[r] && cur[r];
                            if n != prev[r] {
                                prev[r] = n;
                                changed = true;
                            }
                        }
                    }
                }
            };
            match ins.op {
                Op::Jump => push(ins.get_u32() as usize),
                Op::JumpIfFalse | Op::JumpIfTrue => {
                    push(ins.get_u32() as usize);
                    push(pc + 1);
                }
                Op::LtJumpFalse
                | Op::LteJumpFalse
                | Op::GtJumpFalse
                | Op::GteJumpFalse
                | Op::StrictEqJumpFalse
                | Op::StrictNeqJumpFalse => {
                    push(ins.b as usize);
                    push(pc + 1);
                }
                Op::Return | Op::ReturnUndefined => {}
                _ => push(pc + 1),
            }
        }
    }
    for (pc, &ins) in chunk.code.iter().enumerate() {
        let Some(ref cur) = init_in[pc] else {
            continue;
        };
        if fused_get_pcs.contains(&pc) {
            continue;
        }
        if ins.op == Op::CallThis {
            let arg_base = ins.b as usize + 1;
            let argc = ins.flags as usize;
            for i in 0..argc {
                if !cur[arg_base + i] {
                    return None;
                }
            }
            continue;
        }
        for r in 0..max_regs {
            if pic::instr_reads_reg(ins, r as u16) && !cur[r] {
                return None;
            }
        }
    }

    // Disallow registers that mix numeric & boolean roles (keeps SSA clean and 100% sound).
    for r in 0..max_regs {
        if bool_regs[r] && num_regs[r] {
            return None;
        }
    }

    Some(TsNumericKernelPlan {
        param_hints,
        math_global_bits,
        math_calls,
        fused_get_pcs,
        bool_regs,
        has_backedge,
    })
}

/// Compiles a standalone guarded unboxed `f64` kernel:
/// `fn(vm: *mut Vm, p0: u64, ..., pN: u64) -> u64`
/// Returns `Value::EMPTY.bits()` on guard failure or numeric bailout (caller falls back to boxed body),
/// `JIT_EXCEPTION_BITS` on sandbox interrupt, or the exact boxed JS `Value::bits()` on success.
#[allow(clippy::too_many_arguments)]
pub fn compile_ts_numeric_kernel(
    module: &mut JITModule,
    builder_ctx: &mut FunctionBuilderContext,
    ctx: &mut cranelift_codegen::Context,
    func_id: FuncId,
    check_interrupt_id: FuncId,
    chunk: &Chunk,
    plan: &TsNumericKernelPlan,
) -> Option<()> {
    let ptr_ty = module.target_config().pointer_type();
    let param_count = plan.param_hints.len();
    let mem_trusted = MemFlagsData::trusted();
    let mem_plain = MemFlagsData::new();

    let mut sig = module.make_signature();
    sig.params.push(AbiParam::new(ptr_ty)); // vm_ptr
    for _ in 0..param_count {
        sig.params.push(AbiParam::new(types::I64)); // boxed JS arg
    }
    sig.returns.push(AbiParam::new(types::I64)); // boxed result | EMPTY (bail) | EXCEPTION

    module.clear_context(ctx);
    ctx.func.signature = sig;

    let f_check_int = module.declare_func_in_func(check_interrupt_id, &mut ctx.func);
    let leaders = collect_block_leaders(chunk);

    {
        let mut b = FunctionBuilder::new(&mut ctx.func, builder_ctx);
        let entry_blk = b.create_block();
        b.append_block_params_for_function_params(entry_blk);

        let bail_blk = b.create_block();
        b.set_cold_block(bail_blk);
        let exc_blk = b.create_block();
        b.set_cold_block(exc_blk);

        let mut pc_blocks: FxHashMap<usize, Block> = FxHashMap::default();
        for &lpc in &leaders {
            if lpc < chunk.code.len() {
                pc_blocks.insert(lpc, b.create_block());
            }
        }

        b.switch_to_block(entry_blk);
        let vm_ptr = b.block_params(entry_blk)[0];
        let mut raw_params = Vec::with_capacity(param_count);
        for i in 0..param_count {
            raw_params.push(b.block_params(entry_blk)[1 + i]);
        }

        // 1. Single combined entry tag guard across ALL typed numeric parameters!
        let mut num_max: Option<ClVal> = None;
        let mut int_guard: Option<ClVal> = None;
        for (i, &hint) in plan.param_hints.iter().enumerate() {
            let pv = raw_params[i];
            match hint {
                TsTypeHint::Int32 => {
                    let is_i = emit_is_tag(&mut b, pv, TAG_INT);
                    int_guard = Some(match int_guard {
                        None => is_i,
                        Some(prev) => b.ins().band(prev, is_i),
                    });
                }
                TsTypeHint::Number => {
                    num_max = Some(match num_max {
                        None => pv,
                        Some(prev) => b.ins().umax(prev, pv),
                    });
                }
                _ => unreachable!(),
            }
        }
        let mut entry_ok = if let Some(mx) = num_max {
            let prim_c = b.ins().iconst(types::I64, TAG_PRIM as i64);
            Some(b.ins().icmp(IntCC::UnsignedLessThan, mx, prim_c))
        } else {
            None
        };
        if let Some(ig) = int_guard {
            entry_ok = Some(match entry_ok {
                None => ig,
                Some(prev) => b.ins().band(prev, ig),
            });
        }
        if let Some(ok_cond) = entry_ok {
            let after_param_guard = b.create_block();
            b.ins()
                .brif(ok_cond, after_param_guard, &[], bail_blk, &[]);
            b.switch_to_block(after_param_guard);
        }

        // 2. Single entry guard for `Math` global & `Math.*` method slots if used!
        if let Some(exp_math_bits) = plan.math_global_bits {
            let g_len = b.ins().load(ptr_ty, mem_trusted, vm_ptr, 40);
            let idx_c = b.ins().iconst(ptr_ty, atoms::MATH.0 as i64);
            let in_b = b.ins().icmp(IntCC::UnsignedLessThan, idx_c, g_len);
            let chk_gval = b.create_block();
            b.ins().brif(in_b, chk_gval, &[], bail_blk, &[]);

            b.switch_to_block(chk_gval);
            let g_ptr = b.ins().load(ptr_ty, mem_trusted, vm_ptr, 24);
            let g_val = b
                .ins()
                .load(types::I64, mem_trusted, g_ptr, (atoms::MATH.0 as i32) * 8);
            let exp_c = b.ins().iconst(types::I64, exp_math_bits as i64);
            let g_ok = b.ins().icmp(IntCC::Equal, g_val, exp_c);
            let chk_slots = b.create_block();
            b.ins().brif(g_ok, chk_slots, &[], bail_blk, &[]);

            b.switch_to_block(chk_slots);
            let objs_ptr = b.ins().load(ptr_ty, mem_trusted, vm_ptr, 0);
            let ov_hdrs_ptr = b.ins().load(ptr_ty, mem_trusted, vm_ptr, 48);
            // Deduplicate `(math_oid, math_shape, fn_slot, expected_fn_bits)` guards
            let mut checked_math_shape = false;
            let mut checked_slots: Vec<(u16, u64)> = Vec::new();
            for mc in plan.math_calls.values() {
                let math_off = b.ins().iconst(ptr_ty, (mc.math_oid as i64) << 6);
                let math_addr = b.ins().iadd(objs_ptr, math_off);
                if !checked_math_shape {
                    let cur_shape = b.ins().load(types::I32, mem_trusted, math_addr, 0);
                    let sh_ok =
                        b.ins()
                            .icmp_imm_s(IntCC::Equal, cur_shape, mc.math_shape as i64);
                    let next_chk = b.create_block();
                    b.ins().brif(sh_ok, next_chk, &[], bail_blk, &[]);
                    b.switch_to_block(next_chk);
                    checked_math_shape = true;
                }
                if !checked_slots.contains(&(mc.fn_slot, mc.expected_fn_bits)) {
                    checked_slots.push((mc.fn_slot, mc.expected_fn_bits));
                    let cur_fn = emit_load_slot(
                        &mut b,
                        ptr_ty,
                        mem_trusted,
                        math_addr,
                        ov_hdrs_ptr,
                        mc.fn_slot,
                        bail_blk,
                    );
                    let exp_fn = b.ins().iconst(types::I64, mc.expected_fn_bits as i64);
                    let fn_ok = b.ins().icmp(IntCC::Equal, cur_fn, exp_fn);
                    let next_chk = b.create_block();
                    b.ins().brif(fn_ok, next_chk, &[], bail_blk, &[]);
                    b.switch_to_block(next_chk);
                }
            }
        }

        let int_word_ptr = if plan.has_backedge {
            Some(b.ins().load(
                ptr_ty,
                mem_trusted,
                vm_ptr,
                crate::VM_INTERRUPT_WORD_PTR_OFFSET,
            ))
        } else {
            None
        };

        // 3. Declare unboxed `F64` (numeric) and `I8` (boolean) SSA variables; unbox params ONCE!
        let max_regs = chunk.max_regs as usize;
        let zero_f = b.ins().f64const(0.0);
        let zero_b = b.ins().iconst(types::I8, 0);
        let mut f_vars: Vec<Variable> = Vec::with_capacity(max_regs);
        let mut b_vars: Vec<Variable> = Vec::with_capacity(max_regs);
        for r in 0..max_regs {
            let fv = b.declare_var(types::F64);
            let bv = b.declare_var(types::I8);
            if r < param_count {
                let pv = raw_params[r];
                let unboxed = if plan.param_hints[r] == TsTypeHint::Int32 {
                    let iv = b.ins().ireduce(types::I32, pv);
                    b.ins().fcvt_from_sint(types::F64, iv)
                } else {
                    crate::inline_method::emit_unchecked_num_to_f64(&mut b, pv, mem_plain)
                };
                b.def_var(fv, unboxed);
            } else {
                b.def_var(fv, zero_f);
            }
            b.def_var(bv, zero_b);
            f_vars.push(fv);
            b_vars.push(bv);
        }

        b.ins().jump(pc_blocks[&0], &[]);

        let emit_f64_to_exact_i32 = |b: &mut FunctionBuilder, fv: ClVal| -> ClVal {
            let iv = b.ins().fcvt_to_sint_sat(types::I32, fv);
            let back = b.ins().fcvt_from_sint(types::F64, iv);
            let eq = b.ins().fcmp(FloatCC::Equal, back, fv);
            let ok_blk = b.create_block();
            b.ins().brif(eq, ok_blk, &[], bail_blk, &[]);
            b.switch_to_block(ok_blk);
            iv
        };

        let mut terminated = true;
        for (pc, &ins) in chunk.code.iter().enumerate() {
            if let Some(&blk) = pc_blocks.get(&pc) {
                if !terminated {
                    b.ins().jump(blk, &[]);
                }
                b.switch_to_block(blk);
                terminated = false;
            }
            if terminated {
                continue;
            }
            if plan.fused_get_pcs.contains(&pc) {
                continue;
            }

            match ins.op {
                Op::GetGlobal | Op::LoadUndefined => {} // Guarded at entry / dead pre-init!
                Op::LoadInt => {
                    let c = b.ins().f64const(ins.get_i32() as f64);
                    b.def_var(f_vars[ins.dst as usize], c);
                }
                Op::LoadConst => {
                    if let Constant::Float(f) = chunk.consts[ins.get_u32() as usize] {
                        let c = b.ins().f64const(f);
                        b.def_var(f_vars[ins.dst as usize], c);
                    }
                }
                Op::LoadBool => {
                    let c = b.ins().iconst(types::I8, i64::from(ins.flags != 0));
                    b.def_var(b_vars[ins.dst as usize], c);
                }
                Op::Move => {
                    if plan.bool_regs[ins.a as usize] {
                        let v = b.use_var(b_vars[ins.a as usize]);
                        b.def_var(b_vars[ins.dst as usize], v);
                    } else {
                        let v = b.use_var(f_vars[ins.a as usize]);
                        b.def_var(f_vars[ins.dst as usize], v);
                    }
                }
                Op::Add => {
                    let l = b.use_var(f_vars[ins.a as usize]);
                    let r = b.use_var(f_vars[ins.b as usize]);
                    let v = b.ins().fadd(l, r);
                    b.def_var(f_vars[ins.dst as usize], v);
                }
                Op::Sub => {
                    let l = b.use_var(f_vars[ins.a as usize]);
                    let r = b.use_var(f_vars[ins.b as usize]);
                    let v = b.ins().fsub(l, r);
                    b.def_var(f_vars[ins.dst as usize], v);
                }
                Op::Mul => {
                    let l = b.use_var(f_vars[ins.a as usize]);
                    let r = b.use_var(f_vars[ins.b as usize]);
                    let v = b.ins().fmul(l, r);
                    b.def_var(f_vars[ins.dst as usize], v);
                }
                Op::Div => {
                    let l = b.use_var(f_vars[ins.a as usize]);
                    let r = b.use_var(f_vars[ins.b as usize]);
                    let v = b.ins().fdiv(l, r);
                    b.def_var(f_vars[ins.dst as usize], v);
                }
                Op::Mod => {
                    let l = b.use_var(f_vars[ins.a as usize]);
                    let r = b.use_var(f_vars[ins.b as usize]);
                    let l_bits = b.ins().bitcast(types::I64, mem_plain, l);
                    let nz_bits = b.ins().iconst(types::I64, (-0.0f64).to_bits() as i64);
                    let not_neg_zero = b.ins().icmp(IntCC::NotEqual, l_bits, nz_bits);
                    let li = emit_f64_to_exact_i32(&mut b, l);
                    let ri = emit_f64_to_exact_i32(&mut b, r);
                    let l_ok = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, li, 0);
                    let r_ok = b.ins().icmp_imm_s(IntCC::SignedGreaterThan, ri, 0);
                    let lr_ok = b.ins().band(l_ok, r_ok);
                    let both_ok = b.ins().band(lr_ok, not_neg_zero);
                    let mod_ok = b.create_block();
                    b.ins().brif(both_ok, mod_ok, &[], bail_blk, &[]);
                    b.switch_to_block(mod_ok);
                    let rem = b.ins().srem(li, ri);
                    let rf = b.ins().fcvt_from_sint(types::F64, rem);
                    b.def_var(f_vars[ins.dst as usize], rf);
                }
                Op::AddIntImm => {
                    let l = b.use_var(f_vars[ins.a as usize]);
                    let r = b.ins().f64const((ins.b as i16 as i32) as f64);
                    let v = b.ins().fadd(l, r);
                    b.def_var(f_vars[ins.dst as usize], v);
                }
                Op::Inc | Op::Dec => {
                    let cur = b.use_var(f_vars[ins.dst as usize]);
                    let delta = b
                        .ins()
                        .f64const(if ins.op == Op::Inc { 1.0 } else { -1.0 });
                    let next = b.ins().fadd(cur, delta);
                    b.def_var(f_vars[ins.dst as usize], next);
                }
                Op::Neg => {
                    let v = b.use_var(f_vars[ins.a as usize]);
                    let nv = b.ins().fneg(v);
                    b.def_var(f_vars[ins.dst as usize], nv);
                }
                Op::BitAnd | Op::BitOr | Op::BitXor | Op::Shl | Op::Shr | Op::Ushr => {
                    let l = b.use_var(f_vars[ins.a as usize]);
                    let r = b.use_var(f_vars[ins.b as usize]);
                    let li = emit_f64_to_exact_i32(&mut b, l);
                    let ri = emit_f64_to_exact_i32(&mut b, r);
                    let rf = match ins.op {
                        Op::BitAnd => {
                            let v = b.ins().band(li, ri);
                            b.ins().fcvt_from_sint(types::F64, v)
                        }
                        Op::BitOr => {
                            let v = b.ins().bor(li, ri);
                            b.ins().fcvt_from_sint(types::F64, v)
                        }
                        Op::BitXor => {
                            let v = b.ins().bxor(li, ri);
                            b.ins().fcvt_from_sint(types::F64, v)
                        }
                        Op::Shl => {
                            let m = b.ins().band_imm_u(ri, 31);
                            let v = b.ins().ishl(li, m);
                            b.ins().fcvt_from_sint(types::F64, v)
                        }
                        Op::Shr => {
                            let m = b.ins().band_imm_u(ri, 31);
                            let v = b.ins().sshr(li, m);
                            b.ins().fcvt_from_sint(types::F64, v)
                        }
                        Op::Ushr => {
                            let m = b.ins().band_imm_u(ri, 31);
                            let v = b.ins().ushr(li, m);
                            b.ins().fcvt_from_uint(types::F64, v)
                        }
                        _ => unreachable!(),
                    };
                    b.def_var(f_vars[ins.dst as usize], rf);
                }
                Op::BitNot => {
                    let l = b.use_var(f_vars[ins.a as usize]);
                    let li = emit_f64_to_exact_i32(&mut b, l);
                    let nv = b.ins().bnot(li);
                    let rf = b.ins().fcvt_from_sint(types::F64, nv);
                    b.def_var(f_vars[ins.dst as usize], rf);
                }
                Op::Lt | Op::Lte | Op::Gt | Op::Gte | Op::StrictEq | Op::StrictNeq => {
                    let l = b.use_var(f_vars[ins.a as usize]);
                    let r = b.use_var(f_vars[ins.b as usize]);
                    let cc = match ins.op {
                        Op::Lt => FloatCC::LessThan,
                        Op::Lte => FloatCC::LessThanOrEqual,
                        Op::Gt => FloatCC::GreaterThan,
                        Op::Gte => FloatCC::GreaterThanOrEqual,
                        Op::StrictEq => FloatCC::Equal,
                        Op::StrictNeq => FloatCC::NotEqual,
                        _ => unreachable!(),
                    };
                    let flag = b.ins().fcmp(cc, l, r);
                    b.def_var(b_vars[ins.dst as usize], flag);
                }
                Op::CallThis => {
                    let mc = plan.math_calls[&pc];
                    let arg_base = ins.b as usize + 1;
                    let rf = match mc.builtin {
                        KnownBuiltin::MathFloor => {
                            let a = b.use_var(f_vars[arg_base]);
                            b.ins().floor(a)
                        }
                        KnownBuiltin::MathCeil => {
                            let a = b.use_var(f_vars[arg_base]);
                            b.ins().ceil(a)
                        }
                        KnownBuiltin::MathTrunc => {
                            let a = b.use_var(f_vars[arg_base]);
                            b.ins().trunc(a)
                        }
                        KnownBuiltin::MathAbs => {
                            let a = b.use_var(f_vars[arg_base]);
                            b.ins().fabs(a)
                        }
                        KnownBuiltin::MathSqrt => {
                            let a = b.use_var(f_vars[arg_base]);
                            b.ins().sqrt(a)
                        }
                        KnownBuiltin::MathRound => {
                            let fv = b.use_var(f_vars[arg_base]);
                            let z = b.ins().f64const(0.0);
                            let max_c = b.ins().f64const(4503599627370496.0);
                            let gt_z = b.ins().fcmp(FloatCC::GreaterThan, fv, z);
                            let lt_max = b.ins().fcmp(FloatCC::LessThan, fv, max_c);
                            let ok = b.ins().band(gt_z, lt_max);
                            let pos_blk = b.create_block();
                            b.ins().brif(ok, pos_blk, &[], bail_blk, &[]);
                            b.switch_to_block(pos_blk);
                            let fl = b.ins().floor(fv);
                            let frac = b.ins().fsub(fv, fl);
                            let half = b.ins().f64const(0.5);
                            let one = b.ins().f64const(1.0);
                            let up = b.ins().fcmp(FloatCC::GreaterThanOrEqual, frac, half);
                            let fl_p1 = b.ins().fadd(fl, one);
                            b.ins().select(up, fl_p1, fl)
                        }
                        KnownBuiltin::MathImul => {
                            let a = b.use_var(f_vars[arg_base]);
                            let c = b.use_var(f_vars[arg_base + 1]);
                            let ai = emit_f64_to_exact_i32(&mut b, a);
                            let ci = emit_f64_to_exact_i32(&mut b, c);
                            let p = b.ins().imul(ai, ci);
                            b.ins().fcvt_from_sint(types::F64, p)
                        }
                        KnownBuiltin::MathMin | KnownBuiltin::MathMax => {
                            let a = b.use_var(f_vars[arg_base]);
                            let c = b.use_var(f_vars[arg_base + 1]);
                            // Bail on NaN or `a == c` (preserves `-0.0` vs `+0.0` exactness!)
                            let a_ok = b.ins().fcmp(FloatCC::Equal, a, a);
                            let c_ok = b.ins().fcmp(FloatCC::Equal, c, c);
                            let neq = b.ins().fcmp(FloatCC::NotEqual, a, c);
                            let ac = b.ins().band(a_ok, c_ok);
                            let fast = b.ins().band(ac, neq);
                            let ok_blk = b.create_block();
                            b.ins().brif(fast, ok_blk, &[], bail_blk, &[]);
                            b.switch_to_block(ok_blk);
                            let cc = if mc.builtin == KnownBuiltin::MathMin {
                                FloatCC::LessThan
                            } else {
                                FloatCC::GreaterThan
                            };
                            let pick_a = b.ins().fcmp(cc, a, c);
                            b.ins().select(pick_a, a, c)
                        }
                        _ => unreachable!(),
                    };
                    b.def_var(f_vars[ins.dst as usize], rf);
                }
                Op::Jump => {
                    let tgt = ins.get_u32() as usize;
                    let tblk = pc_blocks[&tgt];
                    if tgt <= pc {
                        pic::emit_interrupt_poll_to_block(
                            &mut b,
                            vm_ptr,
                            int_word_ptr.unwrap(),
                            f_check_int,
                            1,
                            exc_blk,
                            tblk,
                        );
                    } else {
                        b.ins().jump(tblk, &[]);
                    }
                    terminated = true;
                }
                Op::JumpIfFalse | Op::JumpIfTrue => {
                    let tgt = ins.get_u32() as usize;
                    let fall = pc_blocks[&(pc + 1)];
                    let truthy = if plan.bool_regs[ins.dst as usize] {
                        b.use_var(b_vars[ins.dst as usize])
                    } else {
                        let fv = b.use_var(f_vars[ins.dst as usize]);
                        let z = b.ins().f64const(0.0);
                        let not_nan = b.ins().fcmp(FloatCC::Equal, fv, fv);
                        let not_zero = b.ins().fcmp(FloatCC::NotEqual, fv, z);
                        b.ins().band(not_nan, not_zero)
                    };
                    let tblk = if tgt <= pc {
                        let poll = b.create_block();
                        if ins.op == Op::JumpIfFalse {
                            b.ins().brif(truthy, fall, &[], poll, &[]);
                        } else {
                            b.ins().brif(truthy, poll, &[], fall, &[]);
                        }
                        b.switch_to_block(poll);
                        pic::emit_interrupt_poll_to_block(
                            &mut b,
                            vm_ptr,
                            int_word_ptr.unwrap(),
                            f_check_int,
                            1,
                            exc_blk,
                            pc_blocks[&tgt],
                        );
                        None
                    } else {
                        Some(pc_blocks[&tgt])
                    };
                    if let Some(t) = tblk {
                        if ins.op == Op::JumpIfFalse {
                            b.ins().brif(truthy, fall, &[], t, &[]);
                        } else {
                            b.ins().brif(truthy, t, &[], fall, &[]);
                        }
                    }
                    terminated = true;
                }
                Op::LtJumpFalse
                | Op::LteJumpFalse
                | Op::GtJumpFalse
                | Op::GteJumpFalse
                | Op::StrictEqJumpFalse
                | Op::StrictNeqJumpFalse => {
                    let l = b.use_var(f_vars[ins.dst as usize]);
                    let r = b.use_var(f_vars[ins.a as usize]);
                    let tgt = ins.b as usize;
                    let fall = pc_blocks[&(pc + 1)];
                    let cc = match ins.op {
                        Op::LtJumpFalse => FloatCC::LessThan,
                        Op::LteJumpFalse => FloatCC::LessThanOrEqual,
                        Op::GtJumpFalse => FloatCC::GreaterThan,
                        Op::GteJumpFalse => FloatCC::GreaterThanOrEqual,
                        Op::StrictEqJumpFalse | Op::StrictNeqJumpFalse => FloatCC::Equal,
                        _ => unreachable!(),
                    };
                    let c = b.ins().fcmp(cc, l, r);
                    let jump_on_true = ins.op == Op::StrictNeqJumpFalse;
                    if tgt <= pc {
                        let poll = b.create_block();
                        if jump_on_true {
                            b.ins().brif(c, poll, &[], fall, &[]);
                        } else {
                            b.ins().brif(c, fall, &[], poll, &[]);
                        }
                        b.switch_to_block(poll);
                        pic::emit_interrupt_poll_to_block(
                            &mut b,
                            vm_ptr,
                            int_word_ptr.unwrap(),
                            f_check_int,
                            1,
                            exc_blk,
                            pc_blocks[&tgt],
                        );
                    } else if jump_on_true {
                        b.ins().brif(c, pc_blocks[&tgt], &[], fall, &[]);
                    } else {
                        b.ins().brif(c, fall, &[], pc_blocks[&tgt], &[]);
                    }
                    terminated = true;
                }
                Op::Return => {
                    let boxed = if plan.bool_regs[ins.a as usize] {
                        let bv = b.use_var(b_vars[ins.a as usize]);
                        let t = b.ins().iconst(types::I64, Value::TRUE.bits() as i64);
                        let f = b.ins().iconst(types::I64, Value::FALSE.bits() as i64);
                        b.ins().select(bv, t, f)
                    } else {
                        let fv = b.use_var(f_vars[ins.a as usize]);
                        emit_box_f64_or_int(&mut b, fv, mem_plain)
                    };
                    b.ins().return_(&[boxed]);
                    terminated = true;
                }
                Op::ReturnUndefined => {
                    let u = b.ins().iconst(types::I64, Value::UNDEFINED.bits() as i64);
                    b.ins().return_(&[u]);
                    terminated = true;
                }
                _ => unreachable!("unsupported op in TsNumericKernelPlan"),
            }
        }
        if !terminated {
            let u = b.ins().iconst(types::I64, Value::UNDEFINED.bits() as i64);
            b.ins().return_(&[u]);
        }

        b.switch_to_block(bail_blk);
        let empty_c = b.ins().iconst(types::I64, Value::EMPTY.bits() as i64);
        b.ins().return_(&[empty_c]);

        b.switch_to_block(exc_blk);
        let exc_c = b.ins().iconst(types::I64, JIT_EXCEPTION_BITS as i64);
        b.ins().return_(&[exc_c]);

        b.seal_all_blocks();
        b.finalize(module.target_config());
    }

    module.define_function(func_id, ctx).ok()?;
    module.clear_context(ctx);
    Some(())
}

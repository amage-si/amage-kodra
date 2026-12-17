use crate::pic;
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{
    types, AbiParam, Block, FuncRef, InstBuilder, MemFlagsData, StackSlot, StackSlotData,
    StackSlotKind, Value as ClVal,
};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_jit::JITModule;
use cranelift_module::{FuncId, Module};
use kodra_ast::Atom;
use kodra_bytecode::{Chunk, Constant, Op};
use kodra_vm::value::CANONICAL_NAN;
use kodra_vm::{TypedArrayKind, Value, Vm, JIT_EXCEPTION_BITS, TAG_INT, TAG_PRIM};
use rustc_hash::{FxHashMap, FxHashSet};

const VM_INTERRUPT_WORD_PTR_OFFSET: i32 = std::mem::offset_of!(Vm, interrupt_word_ptr) as i32;

/// Flat C-ABI descriptor filled by `jit_resolve_ta_view` on a cache miss.
#[repr(C)]
pub struct JitTaView {
    pub ptr: *mut u8,
    pub len: usize,
    pub kind: u32,
}

/// Flat C-ABI descriptor filled by `jit_resolve_dv_view` on a cache miss.
#[repr(C)]
pub struct JitDvView {
    pub ptr: *mut u8,
    pub len: usize,
}

/// Read-only fast view resolver for numeric `TypedArray`s (called ONCE per cache miss/loop).
/// Returns `1` if `obj_bits` is an attached, in-bounds numeric `TypedArray` supported inline
/// (all 9 integer/float32/float64 views; excludes `Float16`/`BigInt64`/`BigUint64`).
pub extern "C" fn jit_resolve_ta_view(vm: *const Vm, obj_bits: u64, out: *mut JitTaView) -> u32 {
    let vm = unsafe { &*vm };
    let Some(oid) = Value::from_bits(obj_bits).as_obj_id() else {
        return 0;
    };
    let Some((ptr, len, kind)) = kodra_vm::typed_array::resolve_typed_array_raw(vm, oid) else {
        return 0;
    };
    if kind.is_bigint() || kind == TypedArrayKind::Float16 {
        return 0;
    }
    unsafe {
        (*out).ptr = ptr;
        (*out).len = len;
        (*out).kind = kind as u32;
    }
    1
}

/// Read-only fast view resolver for `DataView`s (called ONCE per cache miss/loop).
/// Returns `1` if `obj_bits` is an attached, in-bounds `DataView`.
pub extern "C" fn jit_resolve_dv_view(vm: *const Vm, obj_bits: u64, out: *mut JitDvView) -> u32 {
    let vm = unsafe { &*vm };
    let Some(oid) = Value::from_bits(obj_bits).as_obj_id() else {
        return 0;
    };
    let Some((ptr, len)) = kodra_vm::typed_array::resolve_data_view_raw(vm, oid) else {
        return 0;
    };
    unsafe {
        (*out).ptr = ptr;
        (*out).len = len;
    }
    1
}

#[inline]
pub fn mem_unaligned_notrap() -> MemFlagsData {
    MemFlagsData::new().with_notrap()
}

#[inline]
fn emit_box_i32(b: &mut FunctionBuilder, i32v: ClVal) -> ClVal {
    let ext = b.ins().uextend(types::I64, i32v);
    let tag = b.ins().iconst(types::I64, TAG_INT as i64);
    b.ins().bor(ext, tag)
}

#[inline]
pub fn emit_box_u32(b: &mut FunctionBuilder, u32v: ClVal, mem_plain: MemFlagsData, bitwise_only: bool) -> ClVal {
    if bitwise_only {
        return emit_box_i32(b, u32v);
    }
    let is_neg = b.ins().icmp_imm_s(IntCC::SignedLessThan, u32v, 0);
    let i_bits = emit_box_i32(b, u32v);
    let fv = b.ins().fcvt_from_uint(types::F64, u32v);
    let f_bits = b.ins().bitcast(types::I64, mem_plain, fv);
    b.ins().select(is_neg, f_bits, i_bits)
}

#[inline]
fn emit_box_f64_canon(b: &mut FunctionBuilder, fv: ClVal, mem_plain: MemFlagsData) -> ClVal {
    let is_nan = b.ins().fcmp(FloatCC::NotEqual, fv, fv);
    let raw = b.ins().bitcast(types::I64, mem_plain, fv);
    let canon = b.ins().iconst(types::I64, CANONICAL_NAN as i64);
    b.ins().select(is_nan, canon, raw)
}

#[inline]
fn emit_unbox_num_to_f64_inline(b: &mut FunctionBuilder, v: ClVal, mem_plain: MemFlagsData) -> ClVal {
    let tag_c = b.ins().iconst(types::I64, TAG_INT as i64);
    let is_i = b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, v, tag_c);
    let i32v = b.ins().ireduce(types::I32, v);
    let fi = b.ins().fcvt_from_sint(types::F64, i32v);
    let ff = b.ins().bitcast(types::F64, mem_plain, v);
    b.ins().select(is_i, fi, ff)
}

/// Converts a verified JS numeric `Value` (`v < TAG_PRIM`) to a wrapping 32-bit integer
/// matching ECMA-262 `ToInt32` / `ToUint32` for all `i32` values and all `f64` values in
/// `[-2^31, 2^32)`. Jumps to `slow_blk` for NaN/Inf/out-of-range floats.
/// Fast-paths `TAG_INT` values directly via `ireduce(I32, val)` with zero float roundtrip!
pub fn emit_num_to_wrap_i32(
    b: &mut FunctionBuilder,
    val: ClVal,
    val_is_i32: bool,
    mem_plain: MemFlagsData,
    slow_blk: Block,
) -> ClVal {
    if val_is_i32 {
        return b.ins().ireduce(types::I32, val);
    }
    let is_i = pic::emit_is_tag(b, val, TAG_INT);
    let int_blk = b.create_block();
    let flt_blk = b.create_block();
    let conv_blk = b.create_block();
    let done = b.create_block();
    b.append_block_param(done, types::I32);
    b.ins().brif(is_i, int_blk, &[], flt_blk, &[]);

    b.switch_to_block(int_blk);
    let iv = b.ins().ireduce(types::I32, val);
    b.ins().jump(done, &[iv.into()]);

    b.switch_to_block(flt_blk);
    let fv = b.ins().bitcast(types::F64, mem_plain, val);
    let lo_c = b.ins().f64const(-2147483648.0);
    let hi_c = b.ins().f64const(4294967296.0);
    let ge_lo = b.ins().fcmp(FloatCC::GreaterThanOrEqual, fv, lo_c);
    let lt_hi = b.ins().fcmp(FloatCC::LessThan, fv, hi_c);
    let in_range = b.ins().band(ge_lo, lt_hi);
    b.ins().brif(in_range, conv_blk, &[], slow_blk, &[]);

    b.switch_to_block(conv_blk);
    let i64v = b.ins().fcvt_to_sint_sat(types::I64, fv);
    let fiv = b.ins().ireduce(types::I32, i64v);
    b.ins().jump(done, &[fiv.into()]);

    b.switch_to_block(done);
    b.block_params(done)[0]
}

/// Emits an inline typed load from `(ta_ptr, idx_u, ta_kind)` (caller guarantees `idx_u < len`
/// and `ta_kind` is one of the 9 supported numeric kinds), jumping to `done_blk` with the
/// boxed `I64` `Value`.
#[allow(clippy::too_many_arguments)]
pub fn emit_ta_load(
    b: &mut FunctionBuilder,
    mem_plain: MemFlagsData,
    ta_ptr: ClVal,
    idx_u: ClVal,
    ta_kind: ClVal,
    bitwise_only: bool,
    slow_blk: Block,
    done_blk: Block,
) {
    let mem = mem_unaligned_notrap();

    // Top 4 hot numeric kinds inline (Float64, Uint8, Uint32, Int32); rarer kinds fall back to `slow_blk`.
    let b_f64 = b.create_block();
    let chk_u8 = b.create_block();
    let b_u8 = b.create_block();
    let chk_u32 = b.create_block();
    let b_u32 = b.create_block();
    let chk_i32 = b.create_block();
    let b_i32 = b.create_block();

    let is_f64 = b
        .ins()
        .icmp_imm_s(IntCC::Equal, ta_kind, TypedArrayKind::Float64 as i64);
    b.ins().brif(is_f64, b_f64, &[], chk_u8, &[]);

    b.switch_to_block(b_f64);
    let off = b.ins().ishl_imm_u(idx_u, 3);
    let addr = b.ins().iadd(ta_ptr, off);
    let fv = b.ins().load(types::F64, mem, addr, 0);
    let boxed = emit_box_f64_canon(b, fv, mem_plain);
    b.ins().jump(done_blk, &[boxed.into()]);

    b.switch_to_block(chk_u8);
    let is_u8 = b
        .ins()
        .icmp_imm_s(IntCC::Equal, ta_kind, TypedArrayKind::Uint8 as i64);
    b.ins().brif(is_u8, b_u8, &[], chk_u32, &[]);

    b.switch_to_block(b_u8);
    let addr = b.ins().iadd(ta_ptr, idx_u);
    let v = b.ins().uload8(types::I32, mem, addr, 0);
    let boxed = emit_box_i32(b, v);
    b.ins().jump(done_blk, &[boxed.into()]);

    b.switch_to_block(chk_u32);
    let is_u32 = b
        .ins()
        .icmp_imm_s(IntCC::Equal, ta_kind, TypedArrayKind::Uint32 as i64);
    b.ins().brif(is_u32, b_u32, &[], chk_i32, &[]);

    b.switch_to_block(b_u32);
    let off = b.ins().ishl_imm_u(idx_u, 2);
    let addr = b.ins().iadd(ta_ptr, off);
    let u32v = b.ins().load(types::I32, mem, addr, 0);
    let boxed = emit_box_u32(b, u32v, mem_plain, bitwise_only);
    b.ins().jump(done_blk, &[boxed.into()]);

    b.switch_to_block(chk_i32);
    let is_i32 = b
        .ins()
        .icmp_imm_s(IntCC::Equal, ta_kind, TypedArrayKind::Int32 as i64);
    b.ins().brif(is_i32, b_i32, &[], slow_blk, &[]);

    b.switch_to_block(b_i32);
    let off = b.ins().ishl_imm_u(idx_u, 2);
    let addr = b.ins().iadd(ta_ptr, off);
    let i32v = b.ins().load(types::I32, mem, addr, 0);
    let boxed = emit_box_i32(b, i32v);
    b.ins().jump(done_blk, &[boxed.into()]);
}

/// Emits an inline typed store to `(ta_ptr, idx_u, ta_kind)` from NaN-boxed `val`,
/// falling back to `slow_blk` for non-numeric values or out-of-fast-range float-to-int conversions.
#[allow(clippy::too_many_arguments)]
pub fn emit_ta_store(
    b: &mut FunctionBuilder,
    mem_plain: MemFlagsData,
    ta_ptr: ClVal,
    idx_u: ClVal,
    ta_kind: ClVal,
    val: ClVal,
    slow_blk: Block,
    done_blk: Block,
) {
    let mem = mem_unaligned_notrap();

    let prim_c = b.ins().iconst(types::I64, TAG_PRIM as i64);
    let is_num = b.ins().icmp(IntCC::UnsignedLessThan, val, prim_c);
    let num_blk = b.create_block();
    b.ins().brif(is_num, num_blk, &[], slow_blk, &[]);
    b.switch_to_block(num_blk);

    let b_f64 = b.create_block();
    let chk_u8 = b.create_block();
    let b_u8 = b.create_block();
    let chk_u32 = b.create_block();
    let b_u32 = b.create_block();

    // Float64 (9)
    let is_f64 = b
        .ins()
        .icmp_imm_s(IntCC::Equal, ta_kind, TypedArrayKind::Float64 as i64);
    b.ins().brif(is_f64, b_f64, &[], chk_u8, &[]);

    b.switch_to_block(b_f64);
    let fv = emit_unbox_num_to_f64_inline(b, val, mem_plain);
    let off = b.ins().ishl_imm_u(idx_u, 3);
    let addr = b.ins().iadd(ta_ptr, off);
    b.ins().store(mem, fv, addr, 0);
    b.ins().jump(done_blk, &[]);

    // Uint8 (1) | Int8 (0) — fast TAG_INT store (compact 1-block IR!)
    b.switch_to_block(chk_u8);
    let is_i_val = pic::emit_is_tag(b, val, TAG_INT);
    let is_u8 = b
        .ins()
        .icmp_imm_s(IntCC::Equal, ta_kind, TypedArrayKind::Uint8 as i64);
    let is_i8 = b
        .ins()
        .icmp_imm_s(IntCC::Equal, ta_kind, TypedArrayKind::Int8 as i64);
    let is_byte = b.ins().bor(is_u8, is_i8);
    let byte_ok = b.ins().band(is_byte, is_i_val);
    b.ins().brif(byte_ok, b_u8, &[], chk_u32, &[]);

    b.switch_to_block(b_u8);
    let iv = b.ins().ireduce(types::I32, val);
    let addr = b.ins().iadd(ta_ptr, idx_u);
    b.ins().istore8(mem, iv, addr, 0);
    b.ins().jump(done_blk, &[]);

    // Uint32 (6) | Int32 (5) — fast TAG_INT store; floats & rarer kinds fall back to `slow_blk`
    b.switch_to_block(chk_u32);
    let is_u32 = b
        .ins()
        .icmp_imm_s(IntCC::Equal, ta_kind, TypedArrayKind::Uint32 as i64);
    let is_i32 = b
        .ins()
        .icmp_imm_s(IntCC::Equal, ta_kind, TypedArrayKind::Int32 as i64);
    let is_32 = b.ins().bor(is_u32, is_i32);
    let i32_ok = b.ins().band(is_32, is_i_val);
    b.ins().brif(i32_ok, b_u32, &[], slow_blk, &[]);

    b.switch_to_block(b_u32);
    let iv = b.ins().ireduce(types::I32, val);
    let off = b.ins().ishl_imm_u(idx_u, 2);
    let addr = b.ins().iadd(ta_ptr, off);
    b.ins().store(mem, iv, addr, 0);
    b.ins().jump(done_blk, &[]);
}

/// Emits a specialized single-kind inline typed load (ZERO runtime kind dispatch!),
/// used when the TypedArray cache already verified `ta_kind == exact_kind` at cache-fill time.
#[allow(clippy::too_many_arguments)]
pub fn emit_ta_load_exact(
    b: &mut FunctionBuilder,
    mem_plain: MemFlagsData,
    ta_ptr: ClVal,
    idx_u: ClVal,
    exact_kind: TypedArrayKind,
    bitwise_only: bool,
    done_blk: Block,
) {
    let mem = mem_unaligned_notrap();
    let boxed = match exact_kind {
        TypedArrayKind::Float64 => {
            let off = b.ins().ishl_imm_u(idx_u, 3);
            let addr = b.ins().iadd(ta_ptr, off);
            let fv = b.ins().load(types::F64, mem, addr, 0);
            emit_box_f64_canon(b, fv, mem_plain)
        }
        TypedArrayKind::Float32 => {
            let off = b.ins().ishl_imm_u(idx_u, 2);
            let addr = b.ins().iadd(ta_ptr, off);
            let f32v = b.ins().load(types::F32, mem, addr, 0);
            let fv = b.ins().fpromote(types::F64, f32v);
            emit_box_f64_canon(b, fv, mem_plain)
        }
        TypedArrayKind::Uint8 => {
            let addr = b.ins().iadd(ta_ptr, idx_u);
            let v = b.ins().uload8(types::I32, mem, addr, 0);
            emit_box_i32(b, v)
        }
        TypedArrayKind::Int8 => {
            let addr = b.ins().iadd(ta_ptr, idx_u);
            let v = b.ins().sload8(types::I32, mem, addr, 0);
            emit_box_i32(b, v)
        }
        TypedArrayKind::Uint16 => {
            let off = b.ins().ishl_imm_u(idx_u, 1);
            let addr = b.ins().iadd(ta_ptr, off);
            let v = b.ins().uload16(types::I32, mem, addr, 0);
            emit_box_i32(b, v)
        }
        TypedArrayKind::Int16 => {
            let off = b.ins().ishl_imm_u(idx_u, 1);
            let addr = b.ins().iadd(ta_ptr, off);
            let v = b.ins().sload16(types::I32, mem, addr, 0);
            emit_box_i32(b, v)
        }
        TypedArrayKind::Uint32 => {
            let off = b.ins().ishl_imm_u(idx_u, 2);
            let addr = b.ins().iadd(ta_ptr, off);
            let u32v = b.ins().load(types::I32, mem, addr, 0);
            emit_box_u32(b, u32v, mem_plain, bitwise_only)
        }
        TypedArrayKind::Int32 => {
            let off = b.ins().ishl_imm_u(idx_u, 2);
            let addr = b.ins().iadd(ta_ptr, off);
            let i32v = b.ins().load(types::I32, mem, addr, 0);
            emit_box_i32(b, i32v)
        }
        _ => unreachable!("unsupported exact TypedArrayKind"),
    };
    b.ins().jump(done_blk, &[boxed.into()]);
}

/// Emits a specialized single-kind inline typed store (ZERO runtime kind dispatch!),
/// falling back to `slow_blk` only for non-numeric / non-fast-path values.
#[allow(clippy::too_many_arguments)]
pub fn emit_ta_store_exact(
    b: &mut FunctionBuilder,
    mem_plain: MemFlagsData,
    ta_ptr: ClVal,
    idx_u: ClVal,
    exact_kind: TypedArrayKind,
    val: ClVal,
    val_is_f64: bool,
    slow_blk: Block,
    done_blk: Block,
) {
    let mem = mem_unaligned_notrap();
    match exact_kind {
        TypedArrayKind::Float64 | TypedArrayKind::Float32 => {
            let fv = if val_is_f64 {
                b.ins().bitcast(types::F64, mem_plain, val)
            } else {
                let prim_c = b.ins().iconst(types::I64, TAG_PRIM as i64);
                let is_num = b.ins().icmp(IntCC::UnsignedLessThan, val, prim_c);
                let ok_blk = b.create_block();
                b.ins().brif(is_num, ok_blk, &[], slow_blk, &[]);
                b.switch_to_block(ok_blk);
                emit_unbox_num_to_f64_inline(b, val, mem_plain)
            };
            if exact_kind == TypedArrayKind::Float64 {
                let off = b.ins().ishl_imm_u(idx_u, 3);
                let addr = b.ins().iadd(ta_ptr, off);
                b.ins().store(mem, fv, addr, 0);
            } else {
                let f32v = b.ins().fdemote(types::F32, fv);
                let off = b.ins().ishl_imm_u(idx_u, 2);
                let addr = b.ins().iadd(ta_ptr, off);
                b.ins().store(mem, f32v, addr, 0);
            }
            b.ins().jump(done_blk, &[]);
        }
        TypedArrayKind::Uint8
        | TypedArrayKind::Int8
        | TypedArrayKind::Uint16
        | TypedArrayKind::Int16
        | TypedArrayKind::Uint32
        | TypedArrayKind::Int32 => {
            let is_i = pic::emit_is_tag(b, val, TAG_INT);
            let ok_blk = b.create_block();
            b.ins().brif(is_i, ok_blk, &[], slow_blk, &[]);
            b.switch_to_block(ok_blk);
            let iv = b.ins().ireduce(types::I32, val);
            match exact_kind {
                TypedArrayKind::Uint8 | TypedArrayKind::Int8 => {
                    let addr = b.ins().iadd(ta_ptr, idx_u);
                    b.ins().istore8(mem, iv, addr, 0);
                }
                TypedArrayKind::Uint16 | TypedArrayKind::Int16 => {
                    let off = b.ins().ishl_imm_u(idx_u, 1);
                    let addr = b.ins().iadd(ta_ptr, off);
                    b.ins().istore16(mem, iv, addr, 0);
                }
                TypedArrayKind::Uint32 | TypedArrayKind::Int32 => {
                    let off = b.ins().ishl_imm_u(idx_u, 2);
                    let addr = b.ins().iadd(ta_ptr, off);
                    b.ins().store(mem, iv, addr, 0);
                }
                _ => unreachable!(),
            }
            b.ins().jump(done_blk, &[]);
        }
        _ => {
            b.ins().jump(slow_blk, &[]);
        }
    }
}

/// Checks `off_val` is a non-negative `TAG_INT` with `off + elem_size <= dv_len` and returns
/// `dv_ptr + off` (branching to `slow_blk` on any failure) using a single merged branch!
fn emit_dv_checked_addr(
    b: &mut FunctionBuilder,
    ptr_ty: types::Type,
    dv_ptr: ClVal,
    dv_len: ClVal,
    off_val: ClVal,
    elem_size: usize,
    slow_blk: Block,
) -> ClVal {
    let is_i = pic::emit_is_tag(b, off_val, TAG_INT);
    let es_c = b.ins().iconst(ptr_ty, elem_size as i64);
    let has_room = b
        .ins()
        .icmp(IntCC::UnsignedGreaterThanOrEqual, dv_len, es_c);
    let off32 = b.ins().ireduce(types::I32, off_val);
    let off_u = b.ins().uextend(ptr_ty, off32);
    let max_off = b.ins().isub(dv_len, es_c);
    // Negative `off32` becomes `>= 0x8000_0000` > `max_off` (since `MAX_BUFFER_BYTES = 128 MiB`).
    let in_b = b
        .ins()
        .icmp(IntCC::UnsignedLessThanOrEqual, off_u, max_off);
    let ok1 = b.ins().band(is_i, has_room);
    let ok_all = b.ins().band(ok1, in_b);
    let ok = b.create_block();
    b.ins().brif(ok_all, ok, &[], slow_blk, &[]);

    b.switch_to_block(ok);
    b.ins().iadd(dv_ptr, off_u)
}

/// Decodes an optional `littleEndian` JS boolean argument into an `I8` (`1 = LE, 0 = BE`),
/// branching to `slow_blk` only for unusual non-boolean truthy/falsy values.
fn emit_decode_le_flag(
    b: &mut FunctionBuilder,
    le_val_opt: Option<ClVal>,
    slow_blk: Block,
) -> ClVal {
    let Some(le_val) = le_val_opt else {
        return b.ins().iconst(types::I8, 0);
    };
    let true_c = b.ins().iconst(types::I64, Value::TRUE.bits() as i64);
    let false_c = b.ins().iconst(types::I64, Value::FALSE.bits() as i64);
    let undef_c = b.ins().iconst(types::I64, Value::UNDEFINED.bits() as i64);
    let is_t = b.ins().icmp(IntCC::Equal, le_val, true_c);
    let is_f = b.ins().icmp(IntCC::Equal, le_val, false_c);
    let is_u = b.ins().icmp(IntCC::Equal, le_val, undef_c);
    let is_be = b.ins().bor(is_f, is_u);
    let is_known = b.ins().bor(is_t, is_be);
    let ok = b.create_block();
    b.ins().brif(is_known, ok, &[], slow_blk, &[]);
    b.switch_to_block(ok);
    is_t
}

/// Emits an inline `DataView.prototype.get*` load, returning the boxed `I64` result.
#[allow(clippy::too_many_arguments)]
pub fn emit_dv_get(
    b: &mut FunctionBuilder,
    ptr_ty: types::Type,
    mem_plain: MemFlagsData,
    dv_ptr: ClVal,
    dv_len: ClVal,
    off_val: ClVal,
    le_val_opt: Option<ClVal>,
    const_le: Option<bool>,
    kind: TypedArrayKind,
    bitwise_only: bool,
    slow_blk: Block,
) -> ClVal {
    let mem = mem_unaligned_notrap();
    let es = kind.element_size();
    let static_le = if le_val_opt.is_none() {
        Some(false)
    } else {
        const_le
    };
    let is_le = if es > 1 && static_le.is_none() {
        Some(emit_decode_le_flag(b, le_val_opt, slow_blk))
    } else {
        None
    };
    let addr = emit_dv_checked_addr(b, ptr_ty, dv_ptr, dv_len, off_val, es, slow_blk);

    let maybe_swap = |b: &mut FunctionBuilder, v: ClVal| -> ClVal {
        match static_le {
            Some(true) => {
                #[cfg(target_endian = "little")]
                {
                    v
                }
                #[cfg(target_endian = "big")]
                {
                    b.ins().bswap(v)
                }
            }
            Some(false) => {
                #[cfg(target_endian = "little")]
                {
                    b.ins().bswap(v)
                }
                #[cfg(target_endian = "big")]
                {
                    v
                }
            }
            None => {
                let le = is_le.unwrap();
                let swapped = b.ins().bswap(v);
                #[cfg(target_endian = "little")]
                {
                    b.ins().select(le, v, swapped)
                }
                #[cfg(target_endian = "big")]
                {
                    b.ins().select(le, swapped, v)
                }
            }
        }
    };

    match kind {
        TypedArrayKind::Int8 => {
            let v = b.ins().sload8(types::I32, mem, addr, 0);
            emit_box_i32(b, v)
        }
        TypedArrayKind::Uint8 | TypedArrayKind::Uint8Clamped => {
            let v = b.ins().uload8(types::I32, mem, addr, 0);
            emit_box_i32(b, v)
        }
        TypedArrayKind::Int16 => {
            let raw = b.ins().load(types::I16, mem, addr, 0);
            let ordered = maybe_swap(b, raw);
            let ext = b.ins().sextend(types::I32, ordered);
            emit_box_i32(b, ext)
        }
        TypedArrayKind::Uint16 => {
            let raw = b.ins().load(types::I16, mem, addr, 0);
            let ordered = maybe_swap(b, raw);
            let ext = b.ins().uextend(types::I32, ordered);
            emit_box_i32(b, ext)
        }
        TypedArrayKind::Int32 => {
            let raw = b.ins().load(types::I32, mem, addr, 0);
            let ordered = maybe_swap(b, raw);
            emit_box_i32(b, ordered)
        }
        TypedArrayKind::Uint32 => {
            let raw = b.ins().load(types::I32, mem, addr, 0);
            let ordered = maybe_swap(b, raw);
            emit_box_u32(b, ordered, mem_plain, bitwise_only)
        }
        TypedArrayKind::Float32 => {
            let raw = b.ins().load(types::I32, mem, addr, 0);
            let ordered = maybe_swap(b, raw);
            let f32v = b.ins().bitcast(types::F32, mem_plain, ordered);
            let fv = b.ins().fpromote(types::F64, f32v);
            emit_box_f64_canon(b, fv, mem_plain)
        }
        TypedArrayKind::Float64 => {
            let raw = b.ins().load(types::I64, mem, addr, 0);
            let ordered = maybe_swap(b, raw);
            let fv = b.ins().bitcast(types::F64, mem_plain, ordered);
            emit_box_f64_canon(b, fv, mem_plain)
        }
        _ => unreachable!("unsupported DataView kind for inline JIT"),
    }
}

/// Emits an inline `DataView.prototype.set*` store, returning `Value::UNDEFINED`.
#[allow(clippy::too_many_arguments)]
pub fn emit_dv_set(
    b: &mut FunctionBuilder,
    ptr_ty: types::Type,
    mem_plain: MemFlagsData,
    dv_ptr: ClVal,
    dv_len: ClVal,
    off_val: ClVal,
    val: ClVal,
    val_is_i32: bool,
    le_val_opt: Option<ClVal>,
    const_le: Option<bool>,
    kind: TypedArrayKind,
    slow_blk: Block,
) -> ClVal {
    let mem = mem_unaligned_notrap();
    let es = kind.element_size();

    // Verify `val` is a JS number BEFORE any bounds check (exact ECMA-262 conversion-first order).
    if !val_is_i32 {
        let prim_c = b.ins().iconst(types::I64, TAG_PRIM as i64);
        let is_num = b.ins().icmp(IntCC::UnsignedLessThan, val, prim_c);
        let num_ok = b.create_block();
        b.ins().brif(is_num, num_ok, &[], slow_blk, &[]);
        b.switch_to_block(num_ok);
    }

    let static_le = if le_val_opt.is_none() {
        Some(false)
    } else {
        const_le
    };
    let is_le = if es > 1 && static_le.is_none() {
        Some(emit_decode_le_flag(b, le_val_opt, slow_blk))
    } else {
        None
    };

    let maybe_swap = |b: &mut FunctionBuilder, v: ClVal| -> ClVal {
        match static_le {
            Some(true) => {
                #[cfg(target_endian = "little")]
                {
                    v
                }
                #[cfg(target_endian = "big")]
                {
                    b.ins().bswap(v)
                }
            }
            Some(false) => {
                #[cfg(target_endian = "little")]
                {
                    b.ins().bswap(v)
                }
                #[cfg(target_endian = "big")]
                {
                    v
                }
            }
            None => {
                let le = is_le.unwrap();
                let swapped = b.ins().bswap(v);
                #[cfg(target_endian = "little")]
                {
                    b.ins().select(le, v, swapped)
                }
                #[cfg(target_endian = "big")]
                {
                    b.ins().select(le, swapped, v)
                }
            }
        }
    };

    match kind {
        TypedArrayKind::Int8 | TypedArrayKind::Uint8 => {
            let iv = emit_num_to_wrap_i32(b, val, val_is_i32, mem_plain, slow_blk);
            let addr = emit_dv_checked_addr(b, ptr_ty, dv_ptr, dv_len, off_val, es, slow_blk);
            b.ins().istore8(mem, iv, addr, 0);
        }
        TypedArrayKind::Int16 | TypedArrayKind::Uint16 => {
            let iv = emit_num_to_wrap_i32(b, val, val_is_i32, mem_plain, slow_blk);
            let addr = emit_dv_checked_addr(b, ptr_ty, dv_ptr, dv_len, off_val, es, slow_blk);
            let v16 = b.ins().ireduce(types::I16, iv);
            let ordered = maybe_swap(b, v16);
            b.ins().store(mem, ordered, addr, 0);
        }
        TypedArrayKind::Int32 | TypedArrayKind::Uint32 => {
            let iv = emit_num_to_wrap_i32(b, val, val_is_i32, mem_plain, slow_blk);
            let addr = emit_dv_checked_addr(b, ptr_ty, dv_ptr, dv_len, off_val, es, slow_blk);
            let ordered = maybe_swap(b, iv);
            b.ins().store(mem, ordered, addr, 0);
        }
        TypedArrayKind::Float32 => {
            let fv = emit_unbox_num_to_f64_inline(b, val, mem_plain);
            let addr = emit_dv_checked_addr(b, ptr_ty, dv_ptr, dv_len, off_val, es, slow_blk);
            let f32v = b.ins().fdemote(types::F32, fv);
            let raw = b.ins().bitcast(types::I32, mem_plain, f32v);
            let ordered = maybe_swap(b, raw);
            b.ins().store(mem, ordered, addr, 0);
        }
        TypedArrayKind::Float64 => {
            let fv = emit_unbox_num_to_f64_inline(b, val, mem_plain);
            let addr = emit_dv_checked_addr(b, ptr_ty, dv_ptr, dv_len, off_val, es, slow_blk);
            let raw = b.ins().bitcast(types::I64, mem_plain, fv);
            let ordered = maybe_swap(b, raw);
            b.ins().store(mem, ordered, addr, 0);
        }
        _ => unreachable!("unsupported DataView kind for inline JIT"),
    }

    b.ins().iconst(types::I64, Value::UNDEFINED.bits() as i64)
}

// ============================================================================
// General Unboxed Read-Only TypedArray Integer Loop Kernel (`ta_i32` tier)
// ============================================================================
// Compiles read-only hot loops over integer `TypedArray`s (e.g. CRC32, hashes,
// byte scanners, int checksums) completely unboxed in native `i32` registers
// with entry-hoisted `(data_ptr, len)`, entry-verified read-only `GetGlobal`
// TypedArrays, and zero-side-effect bailout (`Value::EMPTY.bits()`) back to
// boxed execution on any unexpected type/detachment/overflow.

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum TaRegTy {
    Uninit,
    Conflict,
    Int,
    U32,
    TaParam(u16),
    TaGlobal(usize),
}

impl TaRegTy {
    fn join(self, other: Self) -> Self {
        if self == other {
            self
        } else {
            TaRegTy::Conflict
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct TaGlobalSpec {
    pub atom_id: u32,
    pub expected_bits: u64,
    pub kind: TypedArrayKind,
    /// Minimum required element count hoisted to entry if any masked index proves `idx <= min_len - 1`.
    pub required_min_len: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct TaCountedLoop {
    pub hdr_pc: usize,
    pub back_pc: usize,
    pub exit_pc: usize,
    pub idx_reg: u16,
    pub lim_reg: u16,
    pub inc_pc: usize,
}

pub struct TaI32KernelPlan {
    pub param_count: usize,
    /// Parameter indices (`< param_count`) that are TypedArray inputs; all others are unboxed `i32`.
    pub ta_params: Vec<u16>,
    pub globals: Vec<TaGlobalSpec>,
    entry_states: Vec<Option<Vec<TaRegTy>>>,
    /// Per-PC: if `GetElem` reads a `TaGlobal` with statically bounded masked index `0..=m`,
    /// the global's `required_min_len >= m + 1` is hoisted to entry so the inner bounds check is elided!
    elided_bounds_pcs: FxHashSet<usize>,
    /// Per-PC: `Op::Inc` of a counted loop index proven `< limit <= i32::MAX` (no overflow check needed).
    safe_inc_pcs: FxHashSet<usize>,
    /// Single-block counted byte loop eligible for 4x unrolling with `[ptr + idx + k]` addressing.
    unroll_loop: Option<TaCountedLoop>,
}

fn is_supported_ta_kernel_global_kind(kind: TypedArrayKind) -> bool {
    matches!(
        kind,
        TypedArrayKind::Int8
            | TypedArrayKind::Uint8
            | TypedArrayKind::Uint8Clamped
            | TypedArrayKind::Int16
            | TypedArrayKind::Uint16
            | TypedArrayKind::Int32
            | TypedArrayKind::Uint32
    )
}

/// Analyzes `chunk` to see if it can run as a zero-side-effect unboxed integer `TypedArray` kernel.
pub fn analyze_ta_i32_kernel(
    vm: &Vm,
    chunk: &Chunk,
    bitwise_only_regs: &[bool],
) -> Option<TaI32KernelPlan> {
    if chunk.has_rest_param
        || !chunk.upvalues.is_empty()
        || !chunk.prop_ics.is_empty()
        || chunk.param_count > 4
        || chunk.code.is_empty()
        || chunk.code.len() > 256
    {
        return None;
    }
    let has_loop = chunk
        .code
        .iter()
        .enumerate()
        .any(|(i, ins)| ins.op == Op::Jump && (ins.get_u32() as usize) < i);
    if !has_loop {
        return None;
    }

    let param_count = chunk.param_count as usize;
    let max_regs = chunk.max_regs as usize;
    let code_len = chunk.code.len();

    // Identify which parameter registers are used as TypedArray containers (`GetLength`/`GetElem`).
    let mut is_ta_param = [false; 4];
    for ins in &chunk.code {
        match ins.op {
            Op::GetLength | Op::GetElem => {
                if (ins.a as usize) < param_count {
                    is_ta_param[ins.a as usize] = true;
                }
            }
            _ => {}
        }
    }
    let mut ta_params: Vec<u16> = Vec::new();
    for (p, &flag) in is_ta_param.iter().enumerate().take(param_count) {
        if flag {
            ta_params.push(p as u16);
        }
    }

    let mut globals: Vec<TaGlobalSpec> = Vec::new();
    let mut entry_states: Vec<Option<Vec<TaRegTy>>> = vec![None; code_len];
    let mut init = vec![TaRegTy::Uninit; max_regs];
    for p in 0..param_count {
        init[p] = if is_ta_param[p] {
            TaRegTy::TaParam(p as u16)
        } else {
            TaRegTy::Int
        };
    }
    entry_states[0] = Some(init);

    let mut worklist = vec![0usize];
    let mut in_wl = vec![false; code_len];
    in_wl[0] = true;
    let mut has_ta_elem_load = false;

    while let Some(pc) = worklist.pop() {
        in_wl[pc] = false;
        let Some(mut state) = entry_states[pc].clone() else {
            continue;
        };
        let ins = chunk.code[pc];
        let mut succs: [Option<usize>; 2] = [None, None];
        let mut succ_n = 0usize;

        let req_int = |s: &[TaRegTy], r: u16| -> Option<()> {
            if matches!(s.get(r as usize), Some(TaRegTy::Int)) {
                Some(())
            } else {
                None
            }
        };
        let req_bits32 = |s: &[TaRegTy], r: u16| -> Option<()> {
            if matches!(s.get(r as usize), Some(TaRegTy::Int | TaRegTy::U32)) {
                Some(())
            } else {
                None
            }
        };

        match ins.op {
            Op::LoadUndefined => {
                state[ins.dst as usize] = TaRegTy::Uninit;
                if pc + 1 < code_len {
                    succs[0] = Some(pc + 1);
                    succ_n = 1;
                }
            }
            Op::LoadInt => {
                state[ins.dst as usize] = TaRegTy::Int;
                if pc + 1 < code_len {
                    succs[0] = Some(pc + 1);
                    succ_n = 1;
                }
            }
            Op::LoadConst => {
                let ci = ins.get_u32() as usize;
                let Constant::Float(f) = *chunk.consts.get(ci)? else {
                    return None;
                };
                if !f.is_finite()
                    || f.fract() != 0.0
                    || (f == 0.0 && f.is_sign_negative())
                    || !(-2147483648.0..=4294967295.0).contains(&f)
                {
                    return None;
                }
                state[ins.dst as usize] =
                    if f > 2147483647.0 && !bitwise_only_regs[ins.dst as usize] {
                        TaRegTy::U32
                    } else {
                        TaRegTy::Int
                    };
                if pc + 1 < code_len {
                    succs[0] = Some(pc + 1);
                    succ_n = 1;
                }
            }
            Op::Move => {
                let src_t = *state.get(ins.a as usize)?;
                if matches!(src_t, TaRegTy::Uninit | TaRegTy::Conflict) {
                    return None;
                }
                state[ins.dst as usize] = src_t;
                if pc + 1 < code_len {
                    succs[0] = Some(pc + 1);
                    succ_n = 1;
                }
            }
            Op::GetGlobal => {
                let atom_id = ins.get_u32();
                let gv = vm.get_global(Atom(atom_id))?;
                let oid = gv.as_obj_id()?;
                let (_, _, kind) = kodra_vm::typed_array::resolve_typed_array_raw(vm, oid)?;
                if !is_supported_ta_kernel_global_kind(kind) {
                    return None;
                }
                let gidx = if let Some(idx) = globals.iter().position(|g| g.atom_id == atom_id) {
                    idx
                } else {
                    if globals.len() >= 4 {
                        return None;
                    }
                    let idx = globals.len();
                    globals.push(TaGlobalSpec {
                        atom_id,
                        expected_bits: gv.bits(),
                        kind,
                        required_min_len: 0,
                    });
                    idx
                };
                state[ins.dst as usize] = TaRegTy::TaGlobal(gidx);
                if pc + 1 < code_len {
                    succs[0] = Some(pc + 1);
                    succ_n = 1;
                }
            }
            Op::GetLength => {
                match state.get(ins.a as usize).copied()? {
                    TaRegTy::TaParam(_) | TaRegTy::TaGlobal(_) => {}
                    _ => return None,
                }
                state[ins.dst as usize] = TaRegTy::Int;
                if pc + 1 < code_len {
                    succs[0] = Some(pc + 1);
                    succ_n = 1;
                }
            }
            Op::GetElem => {
                req_int(&state, ins.b)?;
                match state.get(ins.a as usize).copied()? {
                    TaRegTy::TaParam(_) => {}
                    TaRegTy::TaGlobal(gidx) => {
                        if globals[gidx].kind == TypedArrayKind::Uint32
                            && !bitwise_only_regs[ins.dst as usize]
                        {
                            return None;
                        }
                    }
                    _ => return None,
                }
                has_ta_elem_load = true;
                state[ins.dst as usize] = TaRegTy::Int;
                if pc + 1 < code_len {
                    succs[0] = Some(pc + 1);
                    succ_n = 1;
                }
            }
            Op::Add | Op::Sub | Op::Mul | Op::Mod => {
                req_int(&state, ins.a)?;
                req_int(&state, ins.b)?;
                state[ins.dst as usize] = TaRegTy::Int;
                if pc + 1 < code_len {
                    succs[0] = Some(pc + 1);
                    succ_n = 1;
                }
            }
            Op::AddIntImm | Op::Neg => {
                req_int(&state, ins.a)?;
                state[ins.dst as usize] = TaRegTy::Int;
                if pc + 1 < code_len {
                    succs[0] = Some(pc + 1);
                    succ_n = 1;
                }
            }
            Op::Inc | Op::Dec => {
                req_int(&state, ins.dst)?;
                state[ins.dst as usize] = TaRegTy::Int;
                if pc + 1 < code_len {
                    succs[0] = Some(pc + 1);
                    succ_n = 1;
                }
            }
            Op::BitAnd | Op::BitOr | Op::BitXor | Op::Shl | Op::Shr => {
                req_bits32(&state, ins.a)?;
                req_bits32(&state, ins.b)?;
                state[ins.dst as usize] = TaRegTy::Int;
                if pc + 1 < code_len {
                    succs[0] = Some(pc + 1);
                    succ_n = 1;
                }
            }
            Op::Ushr => {
                req_bits32(&state, ins.a)?;
                req_bits32(&state, ins.b)?;
                state[ins.dst as usize] = if bitwise_only_regs[ins.dst as usize] {
                    TaRegTy::Int
                } else {
                    TaRegTy::U32
                };
                if pc + 1 < code_len {
                    succs[0] = Some(pc + 1);
                    succ_n = 1;
                }
            }
            Op::BitNot => {
                req_bits32(&state, ins.a)?;
                state[ins.dst as usize] = TaRegTy::Int;
                if pc + 1 < code_len {
                    succs[0] = Some(pc + 1);
                    succ_n = 1;
                }
            }
            Op::Jump => {
                let tgt = ins.get_u32() as usize;
                if tgt >= code_len {
                    return None;
                }
                succs[0] = Some(tgt);
                succ_n = 1;
            }
            Op::JumpIfFalse | Op::JumpIfTrue => {
                req_int(&state, ins.dst)?;
                let tgt = ins.get_u32() as usize;
                if tgt >= code_len || pc + 1 >= code_len {
                    return None;
                }
                succs[0] = Some(tgt);
                succs[1] = Some(pc + 1);
                succ_n = 2;
            }
            Op::LtJumpFalse
            | Op::LteJumpFalse
            | Op::GtJumpFalse
            | Op::GteJumpFalse
            | Op::StrictEqJumpFalse
            | Op::StrictNeqJumpFalse => {
                req_int(&state, ins.dst)?;
                req_int(&state, ins.a)?;
                let tgt = ins.b as usize;
                if tgt >= code_len || pc + 1 >= code_len {
                    return None;
                }
                succs[0] = Some(tgt);
                succs[1] = Some(pc + 1);
                succ_n = 2;
            }
            Op::Return => {
                req_bits32(&state, ins.a)?;
            }
            Op::ReturnUndefined => {}
            _ => return None,
        }

        for next_pc in succs.iter().take(succ_n).flatten().copied() {
            let mut changed = false;
            match &mut entry_states[next_pc] {
                None => {
                    entry_states[next_pc] = Some(state.clone());
                    changed = true;
                }
                Some(existing) => {
                    for r in 0..max_regs {
                        let joined = existing[r].join(state[r]);
                        if joined != existing[r] {
                            existing[r] = joined;
                            changed = true;
                        }
                    }
                }
            }
            if changed && !in_wl[next_pc] {
                in_wl[next_pc] = true;
                worklist.push(next_pc);
            }
        }
    }

    if !has_ta_elem_load {
        return None;
    }

    // Bounds-check & overflow-check elimination pass (100% sound):
    // 1. Masked indices `(x & mask)` with `0 <= mask <= 65535` on a `TaGlobal`: hoist
    //    `tbl_len >= mask + 1` to entry and elide the per-iteration bounds check.
    // 2. Simple counted `for (let i = 0; i < ta.length; i++)` loops: prove `0 <= i < ta_len`
    //    for `GetElem(ta, i)` and `i < i32::MAX` for `Inc i`.
    let mut elided_bounds_pcs: FxHashSet<usize> = FxHashSet::default();
    let mut safe_inc_pcs: FxHashSet<usize> = FxHashSet::default();
    let mut unroll_loop: Option<TaCountedLoop> = None;

    let leaders = collect_ta_leaders(chunk);
    // Pass 1: intra-block masked index upper bounds for `TaGlobal`
    let mut const_i32: Vec<Option<i32>> = vec![None; max_regs];
    let mut upper_bound: Vec<Option<u32>> = vec![None; max_regs];
    for (pc, &ins) in chunk.code.iter().enumerate() {
        if leaders.contains(&pc) {
            const_i32.fill(None);
            upper_bound.fill(None);
        }
        if entry_states[pc].is_none() {
            continue;
        }
        match ins.op {
            Op::LoadInt => {
                let v = ins.get_i32();
                const_i32[ins.dst as usize] = Some(v);
                upper_bound[ins.dst as usize] = if v >= 0 { Some(v as u32) } else { None };
            }
            Op::BitAnd => {
                let mb = const_i32[ins.b as usize]
                    .filter(|&v| v >= 0)
                    .or_else(|| const_i32[ins.a as usize].filter(|&v| v >= 0));
                const_i32[ins.dst as usize] = None;
                upper_bound[ins.dst as usize] = mb.map(|v| v as u32);
            }
            Op::GetElem => {
                if let Some(st) = &entry_states[pc] {
                    if let TaRegTy::TaGlobal(gidx) = st[ins.a as usize] {
                        if let Some(ub) = upper_bound[ins.b as usize] {
                            let need = (ub as usize).saturating_add(1);
                            if need <= 65536 {
                                if globals[gidx].required_min_len < need {
                                    globals[gidx].required_min_len = need;
                                }
                                elided_bounds_pcs.insert(pc);
                            }
                        }
                    }
                }
                const_i32[ins.dst as usize] = None;
                upper_bound[ins.dst as usize] = None;
            }
            Op::Move => {
                const_i32[ins.dst as usize] = const_i32[ins.a as usize];
                upper_bound[ins.dst as usize] = upper_bound[ins.a as usize];
            }
            _ => {
                if let Some(w) = pic::instr_writes_reg(ins) {
                    const_i32[w as usize] = None;
                    upper_bound[w as usize] = None;
                }
            }
        }
    }

    // Pass 2: simple single-block counted loops `for (let i = 0; i < len; i++)` where
    // `len = GetLength(ta_param)` before the loop header!
    for (back_pc, &back_ins) in chunk.code.iter().enumerate() {
        if back_ins.op != Op::Jump {
            continue;
        }
        let hdr = back_ins.get_u32() as usize;
        if hdr >= back_pc {
            continue;
        }
        let hdr_ins = chunk.code[hdr];
        if hdr_ins.op != Op::LtJumpFalse {
            continue;
        }
        let idx_reg = hdr_ins.dst;
        let lim_reg = hdr_ins.a;
        let exit_pc = hdr_ins.b as usize;
        if exit_pc <= back_pc {
            continue;
        }
        // Must have no internal jumps or external jumps into the loop body
        let mut simple = true;
        let mut inc_pc = None;
        for (p, &ins) in chunk.code.iter().enumerate().take(back_pc).skip(hdr + 1) {
            if matches!(
                ins.op,
                Op::Jump
                    | Op::JumpIfFalse
                    | Op::JumpIfTrue
                    | Op::LtJumpFalse
                    | Op::LteJumpFalse
                    | Op::GtJumpFalse
                    | Op::GteJumpFalse
                    | Op::StrictEqJumpFalse
                    | Op::StrictNeqJumpFalse
                    | Op::Return
                    | Op::ReturnUndefined
            ) {
                simple = false;
                break;
            }
            if pic::instr_writes_reg(ins) == Some(lim_reg) {
                simple = false;
                break;
            }
            if ins.op == Op::Inc && ins.dst == idx_reg {
                if inc_pc.is_some() {
                    simple = false;
                    break;
                }
                inc_pc = Some(p);
            } else if pic::instr_writes_reg(ins) == Some(idx_reg) {
                simple = false;
                break;
            }
        }
        let Some(ipc) = inc_pc else { continue };
        if !simple {
            continue;
        }
        // No jump outside `hdr..=back_pc` may jump into `hdr + 1..=back_pc`
        let mut bad_entry = false;
        for (p, &ins) in chunk.code.iter().enumerate() {
            if p >= hdr && p <= back_pc {
                continue;
            }
            let tgt = match ins.op {
                Op::Jump | Op::JumpIfFalse | Op::JumpIfTrue => Some(ins.get_u32() as usize),
                Op::LtJumpFalse
                | Op::LteJumpFalse
                | Op::GtJumpFalse
                | Op::GteJumpFalse
                | Op::StrictEqJumpFalse
                | Op::StrictNeqJumpFalse => Some(ins.b as usize),
                _ => None,
            };
            if let Some(t) = tgt {
                if t > hdr && t <= back_pc {
                    bad_entry = true;
                    break;
                }
            }
        }
        if bad_entry {
            continue;
        }
        // `idx < lim <= i32::MAX` guarantees `Inc idx` cannot overflow signed i32!
        safe_inc_pcs.insert(ipc);

        // Check straight-line prefix before `hdr` to prove `idx_reg >= 0` and `lim_reg == ta_param.length`
        let mut init_nonneg = false;
        let mut lim_ta_param: Option<u16> = None;
        let mut ok_prefix = true;
        for p in 0..hdr {
            let ins = chunk.code[p];
            if matches!(
                ins.op,
                Op::Jump
                    | Op::JumpIfFalse
                    | Op::JumpIfTrue
                    | Op::LtJumpFalse
                    | Op::LteJumpFalse
                    | Op::GtJumpFalse
                    | Op::GteJumpFalse
                    | Op::StrictEqJumpFalse
                    | Op::StrictNeqJumpFalse
            ) {
                ok_prefix = false;
                break;
            }
            if ins.op == Op::LoadInt && ins.dst == idx_reg {
                init_nonneg = ins.get_i32() >= 0;
            } else if pic::instr_writes_reg(ins) == Some(idx_reg) {
                init_nonneg = false;
            }
            if ins.op == Op::GetLength && ins.dst == lim_reg {
                if let Some(st) = &entry_states[p] {
                    if let TaRegTy::TaParam(tp) = st[ins.a as usize] {
                        lim_ta_param = Some(tp);
                    } else {
                        lim_ta_param = None;
                    }
                }
            } else if pic::instr_writes_reg(ins) == Some(lim_reg) {
                lim_ta_param = None;
            }
        }
        if ok_prefix && init_nonneg {
            if let Some(tp) = lim_ta_param {
                for p in (hdr + 1)..ipc {
                    let ins = chunk.code[p];
                    if ins.op == Op::GetElem && ins.b == idx_reg {
                        if let Some(st) = &entry_states[p] {
                            if st[ins.a as usize] == TaRegTy::TaParam(tp) {
                                elided_bounds_pcs.insert(p);
                            }
                        }
                    }
                }
                // Check eligibility for 4x unrolling: compact body, no reads of `idx_reg` after
                // `inc_pc`, and every `GetElem` in the loop has elided bounds (zero bailout in body).
                if unroll_loop.is_none()
                    && (back_pc - hdr) <= 24
                    && ((ipc + 1)..back_pc)
                        .all(|p| !pic::instr_reads_reg(chunk.code[p], idx_reg))
                    && ((hdr + 1)..back_pc).all(|p| {
                        let ins = chunk.code[p];
                        ins.op != Op::GetElem || elided_bounds_pcs.contains(&p)
                    })
                {
                    unroll_loop = Some(TaCountedLoop {
                        hdr_pc: hdr,
                        back_pc,
                        exit_pc,
                        idx_reg,
                        lim_reg,
                        inc_pc: ipc,
                    });
                }
            }
        }
    }

    Some(TaI32KernelPlan {
        param_count,
        ta_params,
        globals,
        entry_states,
        elided_bounds_pcs,
        safe_inc_pcs,
        unroll_loop,
    })
}

fn collect_ta_leaders(chunk: &Chunk) -> FxHashSet<usize> {
    let mut leaders = FxHashSet::default();
    leaders.insert(0);
    for (pc, ins) in chunk.code.iter().enumerate() {
        match ins.op {
            Op::Jump => {
                leaders.insert(ins.get_u32() as usize);
                if pc + 1 < chunk.code.len() {
                    leaders.insert(pc + 1);
                }
            }
            Op::JumpIfFalse | Op::JumpIfTrue => {
                leaders.insert(ins.get_u32() as usize);
                if pc + 1 < chunk.code.len() {
                    leaders.insert(pc + 1);
                }
            }
            Op::LtJumpFalse
            | Op::LteJumpFalse
            | Op::GtJumpFalse
            | Op::GteJumpFalse
            | Op::StrictEqJumpFalse
            | Op::StrictNeqJumpFalse => {
                leaders.insert(ins.b as usize);
                if pc + 1 < chunk.code.len() {
                    leaders.insert(pc + 1);
                }
            }
            Op::Return | Op::ReturnUndefined => {
                if pc + 1 < chunk.code.len() {
                    leaders.insert(pc + 1);
                }
            }
            _ => {}
        }
    }
    leaders
}

/// Compiles `TaI32KernelPlan` to an internal function:
/// `fn(vm_ptr: ptr, p0: i64, ..., p_{k-1}: i64) -> i64`
/// Returns the final NaN-boxed `Value` bits on success, or `Value::EMPTY.bits()` on bailout.
#[allow(clippy::too_many_arguments)]
pub fn compile_ta_i32_kernel(
    module: &mut JITModule,
    builder_ctx: &mut FunctionBuilderContext,
    ctx: &mut cranelift_codegen::Context,
    func_id: FuncId,
    resolve_ta_view_id: FuncId,
    check_interrupt_id: FuncId,
    chunk: &Chunk,
    plan: &TaI32KernelPlan,
    bitwise_only_regs: &[bool],
) -> Option<()> {
    let ptr_ty = module.target_config().pointer_type();
    let mem_trusted = MemFlagsData::trusted();
    let mem_plain = MemFlagsData::new();
    let mem_ta = mem_unaligned_notrap();

    let mut sig = module.make_signature();
    sig.params.push(AbiParam::new(ptr_ty)); // vm_ptr
    for _ in 0..plan.param_count {
        sig.params.push(AbiParam::new(types::I64)); // boxed param
    }
    sig.returns.push(AbiParam::new(types::I64)); // boxed Value, Value::EMPTY.bits(), or JIT_EXCEPTION_BITS

    module.clear_context(ctx);
    ctx.func.signature = sig;
    let resolve_ta_fref: FuncRef = module.declare_func_in_func(resolve_ta_view_id, &mut ctx.func);
    let check_int_fref: FuncRef = module.declare_func_in_func(check_interrupt_id, &mut ctx.func);

    {
        let mut b = FunctionBuilder::new(&mut ctx.func, builder_ctx);
        let leaders = collect_ta_leaders(chunk);
        let entry_block = b.create_block();
        b.append_block_params_for_function_params(entry_block);
        let bail_block = b.create_block();
        let exc_block = b.create_block();
        b.set_cold_block(exc_block);

        let mut pc_blocks: FxHashMap<usize, Block> = FxHashMap::default();
        for &pc in &leaders {
            if pc < chunk.code.len() && plan.entry_states[pc].is_some() {
                pc_blocks.insert(pc, b.create_block());
            }
        }

        let view_slot = b.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            std::mem::size_of::<JitTaView>() as u32,
            3,
        ));

        // Entry block MUST be switched to FIRST so Cranelift lays it out as the function entry!
        b.switch_to_block(entry_block);
        let vm_ptr = b.block_params(entry_block)[0];
        let int_word_ptr =
            b.ins()
                .load(ptr_ty, mem_trusted, vm_ptr, VM_INTERRUPT_WORD_PTR_OFFSET);
        let zero_i32 = b.ins().iconst(types::I32, 0);
        let max_i32_ptr = b.ins().iconst(ptr_ty, i32::MAX as i64);
        let view_addr = b.ins().stack_addr(ptr_ty, view_slot, 0);

        let mut i32_vars: Vec<Variable> = Vec::with_capacity(chunk.max_regs as usize);
        for _ in 0..chunk.max_regs {
            let v = b.declare_var(types::I32);
            b.def_var(v, zero_i32);
            i32_vars.push(v);
        }

        // Per-`ta_param`: `(data_ptr, len_ptr, len_i32)` resolved ONCE at entry!
        let mut tp_ptrs: Vec<ClVal> = Vec::with_capacity(plan.ta_params.len());
        let mut tp_lens: Vec<ClVal> = Vec::with_capacity(plan.ta_params.len());
        let mut tp_len32s: Vec<ClVal> = Vec::with_capacity(plan.ta_params.len());

        for p in 0..plan.param_count {
            let pval = b.block_params(entry_block)[1 + p];
            if plan.ta_params.iter().any(|&tp| tp as usize == p) {
                let rcall = b.ins().call(resolve_ta_fref, &[vm_ptr, pval, view_addr]);
                let rok = b.inst_results(rcall)[0];
                let ok1 = b.ins().icmp_imm_s(IntCC::NotEqual, rok, 0);
                let after_res = b.create_block();
                b.ins().brif(ok1, after_res, &[], bail_block, &[]);

                b.switch_to_block(after_res);
                let tptr = b.ins().load(ptr_ty, mem_trusted, view_addr, 0);
                let tlen = b.ins().load(ptr_ty, mem_trusted, view_addr, 8);
                let tkind = b.ins().load(types::I32, mem_trusted, view_addr, 16);

                let fits = b
                    .ins()
                    .icmp(IntCC::UnsignedLessThanOrEqual, tlen, max_i32_ptr);
                let is_u8 = b
                    .ins()
                    .icmp_imm_s(IntCC::Equal, tkind, TypedArrayKind::Uint8 as i64);
                let is_u8c =
                    b.ins()
                        .icmp_imm_s(IntCC::Equal, tkind, TypedArrayKind::Uint8Clamped as i64);
                let any_u8 = b.ins().bor(is_u8, is_u8c);
                // Specialize entry directly on Uint8/Uint8Clamped (zero per-element kind branch
                // inside hot byte loops like CRC32/scanners!); Int32/Uint32 fall back cleanly to boxed_opt.
                let all_ok = b.ins().band(fits, any_u8);
                let after_chk = b.create_block();
                b.ins().brif(all_ok, after_chk, &[], bail_block, &[]);

                b.switch_to_block(after_chk);
                let tlen32 = b.ins().ireduce(types::I32, tlen);
                tp_ptrs.push(tptr);
                tp_lens.push(tlen);
                tp_len32s.push(tlen32);
            } else {
                let is_i = pic::emit_is_tag(&mut b, pval, TAG_INT);
                let after_p = b.create_block();
                b.ins().brif(is_i, after_p, &[], bail_block, &[]);
                b.switch_to_block(after_p);
                let iv = b.ins().ireduce(types::I32, pval);
                b.def_var(i32_vars[p], iv);
            }
        }

        // Verify & resolve every guarded `TaGlobal` ONCE at entry!
        let mut g_ptrs: Vec<ClVal> = Vec::with_capacity(plan.globals.len());
        let mut g_lens: Vec<ClVal> = Vec::with_capacity(plan.globals.len());
        let mut g_len32s: Vec<ClVal> = Vec::with_capacity(plan.globals.len());
        if !plan.globals.is_empty() {
            let g_len_slots = b.ins().load(ptr_ty, mem_trusted, vm_ptr, 40);
            let g_slots_ptr = b.ins().load(ptr_ty, mem_trusted, vm_ptr, 24);
            for g in &plan.globals {
                let idx_c = b.ins().iconst(ptr_ty, g.atom_id as i64);
                let in_b = b.ins().icmp(IntCC::UnsignedLessThan, idx_c, g_len_slots);
                let load_g = b.create_block();
                b.ins().brif(in_b, load_g, &[], bail_block, &[]);

                b.switch_to_block(load_g);
                let cur_val =
                    b.ins()
                        .load(types::I64, mem_trusted, g_slots_ptr, (g.atom_id as i32) * 8);
                let exp_c = b.ins().iconst(types::I64, g.expected_bits as i64);
                let same_g = b.ins().icmp(IntCC::Equal, cur_val, exp_c);
                let res_g = b.create_block();
                b.ins().brif(same_g, res_g, &[], bail_block, &[]);

                b.switch_to_block(res_g);
                let rcall = b.ins().call(resolve_ta_fref, &[vm_ptr, cur_val, view_addr]);
                let rok = b.inst_results(rcall)[0];
                let ok1 = b.ins().icmp_imm_s(IntCC::NotEqual, rok, 0);
                let chk_g = b.create_block();
                b.ins().brif(ok1, chk_g, &[], bail_block, &[]);

                b.switch_to_block(chk_g);
                let tptr = b.ins().load(ptr_ty, mem_trusted, view_addr, 0);
                let tlen = b.ins().load(ptr_ty, mem_trusted, view_addr, 8);
                let tkind = b.ins().load(types::I32, mem_trusted, view_addr, 16);
                let kind_ok = b.ins().icmp_imm_s(IntCC::Equal, tkind, g.kind as i64);
                let fits = b
                    .ins()
                    .icmp(IntCC::UnsignedLessThanOrEqual, tlen, max_i32_ptr);
                let mut ok = b.ins().band(kind_ok, fits);
                if g.required_min_len > 0 {
                    let min_c = b.ins().iconst(ptr_ty, g.required_min_len as i64);
                    let len_ok = b
                        .ins()
                        .icmp(IntCC::UnsignedGreaterThanOrEqual, tlen, min_c);
                    ok = b.ins().band(ok, len_ok);
                }
                let after_g = b.create_block();
                b.ins().brif(ok, after_g, &[], bail_block, &[]);
                b.switch_to_block(after_g);

                let tlen32 = b.ins().ireduce(types::I32, tlen);
                g_ptrs.push(tptr);
                g_lens.push(tlen);
                g_len32s.push(tlen32);
            }
        }

        b.ins().jump(pc_blocks[&0], &[]);

        // Emit unboxed body instructions (with 4x unrolling for eligible counted byte loops!)
        let emit_body_op = |b: &mut FunctionBuilder,
                                pc: usize,
                                ins: kodra_bytecode::Instr,
                                st: &[TaRegTy],
                                unroll_lane: Option<(u16, i32, ClVal)>| {
            let read_i32 = |b: &mut FunctionBuilder, r: u16| -> ClVal {
                if let Some((idx_r, k, base_idx)) = unroll_lane {
                    if r == idx_r {
                        return if k == 0 {
                            base_idx
                        } else {
                            b.ins().iadd_imm_s(base_idx, k as i64)
                        };
                    }
                }
                b.use_var(i32_vars[r as usize])
            };
            match ins.op {
                Op::LoadUndefined | Op::GetGlobal => {}
                Op::LoadInt => {
                    let v = b.ins().iconst(types::I32, ins.get_i32() as i64);
                    b.def_var(i32_vars[ins.dst as usize], v);
                }
                Op::LoadConst => {
                    let Constant::Float(f) = chunk.consts[ins.get_u32() as usize] else {
                        unreachable!();
                    };
                    let iv = (f as i64) as i32;
                    let v = b.ins().iconst(types::I32, iv as i64);
                    b.def_var(i32_vars[ins.dst as usize], v);
                }
                Op::Move => {
                    if matches!(st[ins.a as usize], TaRegTy::Int | TaRegTy::U32) {
                        let v = read_i32(b, ins.a);
                        b.def_var(i32_vars[ins.dst as usize], v);
                    }
                }
                Op::GetLength => {
                    let len32 = match st[ins.a as usize] {
                        TaRegTy::TaParam(p) => {
                            let pidx = plan.ta_params.iter().position(|&tp| tp == p).unwrap();
                            tp_len32s[pidx]
                        }
                        TaRegTy::TaGlobal(gidx) => g_len32s[gidx],
                        _ => unreachable!(),
                    };
                    b.def_var(i32_vars[ins.dst as usize], len32);
                }
                Op::GetElem => {
                    let elided = plan.elided_bounds_pcs.contains(&pc);
                    let loaded = match st[ins.a as usize] {
                        TaRegTy::TaParam(p) => {
                            let pidx = plan.ta_params.iter().position(|&tp| tp == p).unwrap();
                            let tptr = tp_ptrs[pidx];
                            if let Some((idx_r, k, base_idx)) = unroll_lane {
                                if ins.b == idx_r && elided {
                                    let idx_u = b.ins().uextend(ptr_ty, base_idx);
                                    let addr8 = b.ins().iadd(tptr, idx_u);
                                    b.ins().uload8(types::I32, mem_ta, addr8, k)
                                } else {
                                    let idx32 = read_i32(b, ins.b);
                                    let idx_u = b.ins().uextend(ptr_ty, idx32);
                                    if !elided {
                                        let in_b = b.ins().icmp(
                                            IntCC::UnsignedLessThan,
                                            idx_u,
                                            tp_lens[pidx],
                                        );
                                        let ok = b.create_block();
                                        b.ins().brif(in_b, ok, &[], bail_block, &[]);
                                        b.switch_to_block(ok);
                                    }
                                    let addr8 = b.ins().iadd(tptr, idx_u);
                                    b.ins().uload8(types::I32, mem_ta, addr8, 0)
                                }
                            } else {
                                let idx32 = read_i32(b, ins.b);
                                let idx_u = b.ins().uextend(ptr_ty, idx32);
                                if !elided {
                                    let in_b = b.ins().icmp(
                                        IntCC::UnsignedLessThan,
                                        idx_u,
                                        tp_lens[pidx],
                                    );
                                    let ok = b.create_block();
                                    b.ins().brif(in_b, ok, &[], bail_block, &[]);
                                    b.switch_to_block(ok);
                                }
                                let addr8 = b.ins().iadd(tptr, idx_u);
                                b.ins().uload8(types::I32, mem_ta, addr8, 0)
                            }
                        }
                        TaRegTy::TaGlobal(gidx) => {
                            let g = plan.globals[gidx];
                            let tptr = g_ptrs[gidx];
                            let idx32 = read_i32(b, ins.b);
                            let idx_u = b.ins().uextend(ptr_ty, idx32);
                            if !elided {
                                let in_b = b.ins().icmp(
                                    IntCC::UnsignedLessThan,
                                    idx_u,
                                    g_lens[gidx],
                                );
                                let ok = b.create_block();
                                b.ins().brif(in_b, ok, &[], bail_block, &[]);
                                b.switch_to_block(ok);
                            }
                            match g.kind {
                                TypedArrayKind::Uint8 | TypedArrayKind::Uint8Clamped => {
                                    let addr = b.ins().iadd(tptr, idx_u);
                                    b.ins().uload8(types::I32, mem_ta, addr, 0)
                                }
                                TypedArrayKind::Int8 => {
                                    let addr = b.ins().iadd(tptr, idx_u);
                                    b.ins().sload8(types::I32, mem_ta, addr, 0)
                                }
                                TypedArrayKind::Uint16 => {
                                    let off = b.ins().ishl_imm_u(idx_u, 1);
                                    let addr = b.ins().iadd(tptr, off);
                                    b.ins().uload16(types::I32, mem_ta, addr, 0)
                                }
                                TypedArrayKind::Int16 => {
                                    let off = b.ins().ishl_imm_u(idx_u, 1);
                                    let addr = b.ins().iadd(tptr, off);
                                    b.ins().sload16(types::I32, mem_ta, addr, 0)
                                }
                                TypedArrayKind::Int32 | TypedArrayKind::Uint32 => {
                                    let off = b.ins().ishl_imm_u(idx_u, 2);
                                    let addr = b.ins().iadd(tptr, off);
                                    b.ins().load(types::I32, mem_ta, addr, 0)
                                }
                                _ => unreachable!(),
                            }
                        }
                        _ => unreachable!(),
                    };
                    b.def_var(i32_vars[ins.dst as usize], loaded);
                }
                Op::Add => {
                    let lhs = read_i32(b, ins.a);
                    let rhs = read_i32(b, ins.b);
                    if bitwise_only_regs[ins.dst as usize] {
                        let s = b.ins().iadd(lhs, rhs);
                        b.def_var(i32_vars[ins.dst as usize], s);
                    } else {
                        let (s, ovf) = b.ins().sadd_overflow(lhs, rhs);
                        let ok = b.create_block();
                        b.ins().brif(ovf, bail_block, &[], ok, &[]);
                        b.switch_to_block(ok);
                        b.def_var(i32_vars[ins.dst as usize], s);
                    }
                }
                Op::Sub => {
                    let lhs = read_i32(b, ins.a);
                    let rhs = read_i32(b, ins.b);
                    if bitwise_only_regs[ins.dst as usize] {
                        let d = b.ins().isub(lhs, rhs);
                        b.def_var(i32_vars[ins.dst as usize], d);
                    } else {
                        let (d, ovf) = b.ins().ssub_overflow(lhs, rhs);
                        let ok = b.create_block();
                        b.ins().brif(ovf, bail_block, &[], ok, &[]);
                        b.switch_to_block(ok);
                        b.def_var(i32_vars[ins.dst as usize], d);
                    }
                }
                Op::Mul => {
                    let lhs = read_i32(b, ins.a);
                    let rhs = read_i32(b, ins.b);
                    if bitwise_only_regs[ins.dst as usize] {
                        let p = b.ins().imul(lhs, rhs);
                        b.def_var(i32_vars[ins.dst as usize], p);
                    } else {
                        let (p, ovf) = b.ins().smul_overflow(lhs, rhs);
                        let ok = b.create_block();
                        b.ins().brif(ovf, bail_block, &[], ok, &[]);
                        b.switch_to_block(ok);
                        b.def_var(i32_vars[ins.dst as usize], p);
                    }
                }
                Op::Mod => {
                    let lhs = read_i32(b, ins.a);
                    let rhs = read_i32(b, ins.b);
                    let l_ok = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, lhs, 0);
                    let r_ok = b.ins().icmp_imm_s(IntCC::SignedGreaterThan, rhs, 0);
                    let both_ok = b.ins().band(l_ok, r_ok);
                    let ok = b.create_block();
                    b.ins().brif(both_ok, ok, &[], bail_block, &[]);
                    b.switch_to_block(ok);
                    let rem = b.ins().srem(lhs, rhs);
                    b.def_var(i32_vars[ins.dst as usize], rem);
                }
                Op::AddIntImm => {
                    let lhs = read_i32(b, ins.a);
                    let ri = b.ins().iconst(types::I32, ins.b as i16 as i64);
                    if bitwise_only_regs[ins.dst as usize] {
                        let s = b.ins().iadd(lhs, ri);
                        b.def_var(i32_vars[ins.dst as usize], s);
                    } else {
                        let (s, ovf) = b.ins().sadd_overflow(lhs, ri);
                        let ok = b.create_block();
                        b.ins().brif(ovf, bail_block, &[], ok, &[]);
                        b.switch_to_block(ok);
                        b.def_var(i32_vars[ins.dst as usize], s);
                    }
                }
                Op::Inc | Op::Dec => {
                    if unroll_lane.is_some()
                        && ins.op == Op::Inc
                        && Some(ins.dst) == unroll_lane.map(|u| u.0)
                    {
                        return;
                    }
                    let cur = read_i32(b, ins.dst);
                    if ins.op == Op::Inc && plan.safe_inc_pcs.contains(&pc) {
                        let next = b.ins().iadd_imm_s(cur, 1);
                        b.def_var(i32_vars[ins.dst as usize], next);
                    } else {
                        let d = b.ins().iconst(
                            types::I32,
                            if ins.op == Op::Inc { 1 } else { -1 },
                        );
                        let (next, ovf) = b.ins().sadd_overflow(cur, d);
                        let ok = b.create_block();
                        b.ins().brif(ovf, bail_block, &[], ok, &[]);
                        b.switch_to_block(ok);
                        b.def_var(i32_vars[ins.dst as usize], next);
                    }
                }
                Op::Neg => {
                    let v = read_i32(b, ins.a);
                    let z = b.ins().iconst(types::I32, 0);
                    let (nv, ovf) = b.ins().ssub_overflow(z, v);
                    let is_z = b.ins().icmp_imm_s(IntCC::Equal, v, 0);
                    let need_bail = b.ins().bor(ovf, is_z);
                    let ok = b.create_block();
                    b.ins().brif(need_bail, bail_block, &[], ok, &[]);
                    b.switch_to_block(ok);
                    b.def_var(i32_vars[ins.dst as usize], nv);
                }
                Op::BitAnd => {
                    let lhs = read_i32(b, ins.a);
                    let rhs = read_i32(b, ins.b);
                    let v = b.ins().band(lhs, rhs);
                    b.def_var(i32_vars[ins.dst as usize], v);
                }
                Op::BitOr => {
                    let lhs = read_i32(b, ins.a);
                    let rhs = read_i32(b, ins.b);
                    let v = b.ins().bor(lhs, rhs);
                    b.def_var(i32_vars[ins.dst as usize], v);
                }
                Op::BitXor => {
                    let lhs = read_i32(b, ins.a);
                    let rhs = read_i32(b, ins.b);
                    let v = b.ins().bxor(lhs, rhs);
                    b.def_var(i32_vars[ins.dst as usize], v);
                }
                Op::Shl => {
                    let lhs = read_i32(b, ins.a);
                    let rhs = read_i32(b, ins.b);
                    let mask = b.ins().band_imm_u(rhs, 31);
                    let v = b.ins().ishl(lhs, mask);
                    b.def_var(i32_vars[ins.dst as usize], v);
                }
                Op::Shr => {
                    let lhs = read_i32(b, ins.a);
                    let rhs = read_i32(b, ins.b);
                    let mask = b.ins().band_imm_u(rhs, 31);
                    let v = b.ins().sshr(lhs, mask);
                    b.def_var(i32_vars[ins.dst as usize], v);
                }
                Op::Ushr => {
                    let lhs = read_i32(b, ins.a);
                    let rhs = read_i32(b, ins.b);
                    let mask = b.ins().band_imm_u(rhs, 31);
                    let v = b.ins().ushr(lhs, mask);
                    b.def_var(i32_vars[ins.dst as usize], v);
                }
                Op::BitNot => {
                    let v = read_i32(b, ins.a);
                    let nv = b.ins().bnot(v);
                    b.def_var(i32_vars[ins.dst as usize], nv);
                }
                _ => unreachable!("non-body op in emit_body_op"),
            }
        };

        let mut terminated = true;
        let mut pc = 0usize;
        while pc < chunk.code.len() {
            let Some(st) = &plan.entry_states[pc] else {
                pc += 1;
                continue;
            };
            if let Some(&blk) = pc_blocks.get(&pc) {
                if !terminated {
                    b.ins().jump(blk, &[]);
                }
                b.switch_to_block(blk);
                terminated = false;
            } else if terminated {
                pc += 1;
                continue;
            }

            if let Some(lp) = plan.unroll_loop.filter(|lp| lp.hdr_pc == pc) {
                let lim_v = b.use_var(i32_vars[lp.lim_reg as usize]);
                let lim4 = b.ins().iadd_imm_s(lim_v, -3);
                let outer_hdr = b.create_block();
                let outer_setup = b.create_block();
                let main_hdr = b.create_block();
                let main_body = b.create_block();
                let outer_check = b.create_block();
                let tail_hdr = b.create_block();
                let tail_body = b.create_block();
                let exit_blk = pc_blocks[&lp.exit_pc];

                b.ins().jump(outer_hdr, &[]);

                // 2-level strip-mining (4096 iterations per strip) -> ZERO added instructions inside `main_body`!
                b.switch_to_block(outer_hdr);
                let chunk_start = b.use_var(i32_vars[lp.idx_reg as usize]);
                let has_outer = b.ins().icmp(IntCC::SignedLessThan, chunk_start, lim4);
                b.ins().brif(has_outer, outer_setup, &[], tail_hdr, &[]);

                b.switch_to_block(outer_setup);
                let rem_u = b.ins().isub(lim4, chunk_start);
                let max_step = b.ins().iconst(types::I32, 4096);
                let step = b.ins().umin(rem_u, max_step);
                let chunk_end = b.ins().iadd(chunk_start, step);
                b.ins().jump(main_hdr, &[]);

                b.switch_to_block(main_hdr);
                let cur_i = b.use_var(i32_vars[lp.idx_reg as usize]);
                let has4 = b.ins().icmp(IntCC::SignedLessThan, cur_i, chunk_end);
                b.ins().brif(has4, main_body, &[], outer_check, &[]);

                b.switch_to_block(main_body);
                for lane in 0..4i32 {
                    for bp in (lp.hdr_pc + 1)..lp.back_pc {
                        if bp == lp.inc_pc {
                            continue;
                        }
                        let b_ins = chunk.code[bp];
                        let b_st = plan.entry_states[bp].as_ref().unwrap();
                        emit_body_op(&mut b, bp, b_ins, b_st, Some((lp.idx_reg, lane, cur_i)));
                    }
                }
                let next_i4 = b.ins().iadd_imm_s(cur_i, 4);
                b.def_var(i32_vars[lp.idx_reg as usize], next_i4);
                b.ins().jump(main_hdr, &[]);

                b.switch_to_block(outer_check);
                let chunk_done_i = b.use_var(i32_vars[lp.idx_reg as usize]);
                pic::emit_chunk_interrupt_poll_from_vm(
                    &mut b,
                    ptr_ty,
                    vm_ptr,
                    std::mem::offset_of!(Vm, interrupt_word_ptr) as i32,
                    check_int_fref,
                    exc_block,
                    |b| {
                        let done32 = b.ins().isub(chunk_done_i, chunk_start);
                        b.ins().uextend(types::I64, done32)
                    },
                );
                b.ins().jump(outer_hdr, &[]);

                b.switch_to_block(tail_hdr);
                let tail_i = b.use_var(i32_vars[lp.idx_reg as usize]);
                let has1 = b.ins().icmp(IntCC::SignedLessThan, tail_i, lim_v);
                b.ins().brif(has1, tail_body, &[], exit_blk, &[]);

                b.switch_to_block(tail_body);
                for bp in (lp.hdr_pc + 1)..lp.back_pc {
                    let b_ins = chunk.code[bp];
                    let b_st = plan.entry_states[bp].as_ref().unwrap();
                    emit_body_op(&mut b, bp, b_ins, b_st, None);
                }
                b.ins().jump(tail_hdr, &[]);

                terminated = true;
                pc = lp.back_pc + 1;
                continue;
            }

            let ins = chunk.code[pc];
            match ins.op {
                Op::Jump => {
                    let tgt_pc = ins.get_u32() as usize;
                    let tgt = pc_blocks[&tgt_pc];
                    if tgt_pc <= pc {
                        pic::emit_interrupt_poll_to_block(
                            &mut b,
                            vm_ptr,
                            int_word_ptr,
                            check_int_fref,
                            1,
                            exc_block,
                            tgt,
                        );
                    } else {
                        b.ins().jump(tgt, &[]);
                    }
                    terminated = true;
                }
                Op::JumpIfFalse | Op::JumpIfTrue => {
                    let v = b.use_var(i32_vars[ins.dst as usize]);
                    let nz = b.ins().icmp_imm_s(IntCC::NotEqual, v, 0);
                    let tgt_pc = ins.get_u32() as usize;
                    let raw_tgt = pc_blocks[&tgt_pc];
                    let tgt = if tgt_pc <= pc {
                        b.create_block()
                    } else {
                        raw_tgt
                    };
                    let fall = pc_blocks[&(pc + 1)];
                    if ins.op == Op::JumpIfFalse {
                        b.ins().brif(nz, fall, &[], tgt, &[]);
                    } else {
                        b.ins().brif(nz, tgt, &[], fall, &[]);
                    }
                    if tgt_pc <= pc {
                        b.switch_to_block(tgt);
                        pic::emit_interrupt_poll_to_block(
                            &mut b,
                            vm_ptr,
                            int_word_ptr,
                            check_int_fref,
                            1,
                            exc_block,
                            raw_tgt,
                        );
                    }
                    terminated = true;
                }
                Op::LtJumpFalse
                | Op::LteJumpFalse
                | Op::GtJumpFalse
                | Op::GteJumpFalse
                | Op::StrictEqJumpFalse
                | Op::StrictNeqJumpFalse => {
                    let lhs = b.use_var(i32_vars[ins.dst as usize]);
                    let rhs = b.use_var(i32_vars[ins.a as usize]);
                    let cc = match ins.op {
                        Op::LtJumpFalse => IntCC::SignedLessThan,
                        Op::LteJumpFalse => IntCC::SignedLessThanOrEqual,
                        Op::GtJumpFalse => IntCC::SignedGreaterThan,
                        Op::GteJumpFalse => IntCC::SignedGreaterThanOrEqual,
                        Op::StrictEqJumpFalse => IntCC::Equal,
                        Op::StrictNeqJumpFalse => IntCC::NotEqual,
                        _ => unreachable!(),
                    };
                    let cond = b.ins().icmp(cc, lhs, rhs);
                    let tgt_pc = ins.b as usize;
                    let raw_tgt = pc_blocks[&tgt_pc];
                    let tgt = if tgt_pc <= pc {
                        b.create_block()
                    } else {
                        raw_tgt
                    };
                    let fall = pc_blocks[&(pc + 1)];
                    b.ins().brif(cond, fall, &[], tgt, &[]);
                    if tgt_pc <= pc {
                        b.switch_to_block(tgt);
                        pic::emit_interrupt_poll_to_block(
                            &mut b,
                            vm_ptr,
                            int_word_ptr,
                            check_int_fref,
                            1,
                            exc_block,
                            raw_tgt,
                        );
                    }
                    terminated = true;
                }
                Op::Return => {
                    let v = b.use_var(i32_vars[ins.a as usize]);
                    let boxed = if st[ins.a as usize] == TaRegTy::U32 {
                        emit_box_u32(&mut b, v, mem_plain, false)
                    } else {
                        emit_box_i32(&mut b, v)
                    };
                    b.ins().return_(&[boxed]);
                    terminated = true;
                }
                Op::ReturnUndefined => {
                    let u = b.ins().iconst(types::I64, Value::UNDEFINED.bits() as i64);
                    b.ins().return_(&[u]);
                    terminated = true;
                }
                _ => {
                    emit_body_op(&mut b, pc, ins, st, None);
                }
            }
            pc += 1;
        }

        if !terminated {
            let u = b.ins().iconst(types::I64, Value::UNDEFINED.bits() as i64);
            b.ins().return_(&[u]);
        }

        // Bailout block at the end of layout: return Value::EMPTY.bits()
        b.switch_to_block(bail_block);
        let empty_ret = b.ins().iconst(types::I64, Value::EMPTY.bits() as i64);
        b.ins().return_(&[empty_ret]);

        // Exception / sandbox-termination block: return JIT_EXCEPTION_BITS
        b.switch_to_block(exc_block);
        let exc_ret = b.ins().iconst(types::I64, JIT_EXCEPTION_BITS as i64);
        b.ins().return_(&[exc_ret]);

        b.seal_all_blocks();
        b.finalize(module.target_config());
    }

    module.define_function(func_id, ctx).ok()?;
    Some(())
}

// ============================================================================
// General Unboxed Counted Float64Array Loop Kernel (inside boxed JIT chunks)
// ============================================================================
// Detects single-block counted loops over `Float64Array`s (convolutions, SAXPY,
// dot products, elementwise math) inside arbitrary boxed functions and emits a
// guarded preheader + rotated do-while unboxed XMM loop using `[ta_ptr + off + delta*8]`,
// falling back cleanly to the boxed loop on any guard failure with zero side effects.

#[derive(Clone, Copy, Debug)]
pub enum F64LoopLimKind {
    Reg(u16),
    TaLenSub { ta_idx: usize, sub_k: i32 },
}

#[derive(Clone, Debug)]
pub struct CountedF64TaLoop {
    pub hdr_pc: usize,
    pub cond_pc: usize,
    pub back_pc: usize,
    pub exit_pc: usize,
    pub idx_reg: u16,
    pub inc_pc: usize,
    pub lim: F64LoopLimKind,
    pub ta_regs: Vec<u16>,
    pub ta_delta_bounds: Vec<Option<(i32, i32)>>,
    pub f64_accs: Vec<u16>,
    pub f64_invs: Vec<u16>,
    pub f64_live_outs: Vec<u16>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum F64BodyVal {
    Unknown,
    IdxOff(i32),
    IntConst(i32),
    F64,
    Ta(usize),
}

pub fn detect_counted_f64_ta_loops(
    chunk: &Chunk,
    leaders: &FxHashSet<usize>,
    reg_ta_hints: &[Option<TypedArrayKind>],
    captured_locals: &[bool],
    osr_pc_opt: Option<usize>,
) -> Vec<CountedF64TaLoop> {
    let mut out: Vec<CountedF64TaLoop> = Vec::new();
    let code_len = chunk.code.len();
    let max_regs = chunk.max_regs as usize;

    let is_f64_ta_hint = |r: u16| -> bool {
        reg_ta_hints.get(r as usize).copied().flatten() == Some(TypedArrayKind::Float64)
    };
    let is_cap = |r: u16| -> bool { captured_locals.get(r as usize).copied().unwrap_or(false) };

    for (back_pc, &back_ins) in chunk.code.iter().enumerate() {
        if back_ins.op != Op::Jump {
            continue;
        }
        let hdr_pc = back_ins.get_u32() as usize;
        if hdr_pc >= back_pc || back_pc - hdr_pc > 48 {
            continue;
        }
        if out
            .iter()
            .any(|prev| !(back_pc < prev.hdr_pc || hdr_pc > prev.back_pc))
        {
            continue;
        }
        if let Some(osr_pc) = osr_pc_opt {
            if osr_pc > hdr_pc && osr_pc <= back_pc {
                continue;
            }
        }

        // Recognize loop header Forms A, B, C2, C:
        enum RawLim {
            Reg(u16),
            TaSub(u16, i32),
        }
        let mut hdr_temps: Vec<u16> = Vec::new();
        let parsed_hdr: Option<(usize, u16, usize, RawLim)> = (|| {
            let i0 = chunk.code[hdr_pc];
            // Form A: `LtJumpFalse idx, lim -> exit`
            if i0.op == Op::LtJumpFalse {
                return Some((hdr_pc, i0.dst, i0.b as usize, RawLim::Reg(i0.a)));
            }
            if i0.op == Op::GetLength && is_f64_ta_hint(i0.a) && i0.dst != i0.a {
                let lim_ta = i0.a;
                let len_reg = i0.dst;
                // Form B: `GetLength len, ta; LtJumpFalse idx, len -> exit`
                if hdr_pc + 1 < back_pc {
                    let i1 = chunk.code[hdr_pc + 1];
                    if i1.op == Op::LtJumpFalse && i1.a == len_reg {
                        hdr_temps.push(len_reg);
                        return Some((hdr_pc + 1, i1.dst, i1.b as usize, RawLim::TaSub(lim_ta, 0)));
                    }
                    // Form C2: `GetLength len, ta; AddIntImm lim, len, -k; LtJumpFalse idx, lim -> exit`
                    if i1.op == Op::AddIntImm && i1.a == len_reg && hdr_pc + 2 < back_pc {
                        let delta = i1.b as i16 as i32;
                        let i2 = chunk.code[hdr_pc + 2];
                        if (-16..=0).contains(&delta)
                            && i2.op == Op::LtJumpFalse
                            && i2.a == i1.dst
                        {
                            hdr_temps.push(len_reg);
                            if i1.dst != len_reg {
                                hdr_temps.push(i1.dst);
                            }
                            return Some((
                                hdr_pc + 2,
                                i2.dst,
                                i2.b as usize,
                                RawLim::TaSub(lim_ta, -delta),
                            ));
                        }
                    }
                    // Form C: `GetLength len, ta; LoadInt tk, k; Sub lim, len, tk; LtJumpFalse idx, lim -> exit`
                    if i1.op == Op::LoadInt && i1.dst != len_reg && hdr_pc + 3 < back_pc {
                        let k = i1.get_i32();
                        let i2 = chunk.code[hdr_pc + 2];
                        let i3 = chunk.code[hdr_pc + 3];
                        if (0..=16).contains(&k)
                            && i2.op == Op::Sub
                            && i2.a == len_reg
                            && i2.b == i1.dst
                            && i3.op == Op::LtJumpFalse
                            && i3.a == i2.dst
                        {
                            hdr_temps.push(len_reg);
                            hdr_temps.push(i1.dst);
                            if i2.dst != len_reg && i2.dst != i1.dst {
                                hdr_temps.push(i2.dst);
                            }
                            return Some((
                                hdr_pc + 3,
                                i3.dst,
                                i3.b as usize,
                                RawLim::TaSub(lim_ta, k),
                            ));
                        }
                    }
                }
            }
            None
        })();

        let Some((cond_pc, idx_reg, exit_pc, raw_lim)) = parsed_hdr else {
            continue;
        };
        if cond_pc + 1 >= back_pc || exit_pc <= back_pc || exit_pc >= code_len {
            continue;
        }
        if is_cap(idx_reg) || hdr_temps.contains(&idx_reg) {
            continue;
        }
        if hdr_temps
            .iter()
            .any(|&t| is_cap(t) || !pic::is_reg_dead_after(chunk, exit_pc - 1, t))
        {
            continue;
        }
        match raw_lim {
            RawLim::Reg(lr) => {
                if lr == idx_reg || is_cap(lr) {
                    continue;
                }
            }
            RawLim::TaSub(ta_r, _) => {
                if ta_r == idx_reg || is_cap(ta_r) || hdr_temps.contains(&ta_r) {
                    continue;
                }
            }
        }

        // Single-block check: no leaders inside `(hdr_pc + 1)..=back_pc` other than `cond_pc + 1`,
        // and no jump anywhere outside `hdr_pc..=back_pc` may target `(hdr_pc + 1)..=back_pc`.
        if ((hdr_pc + 1)..=back_pc).any(|p| p != cond_pc + 1 && leaders.contains(&p)) {
            continue;
        }
        let mut bad_ext_jump = false;
        for (p, &ins) in chunk.code.iter().enumerate() {
            if p >= hdr_pc && p <= back_pc {
                continue;
            }
            let tgt = match ins.op {
                Op::Jump
                | Op::JumpIfFalse
                | Op::JumpIfTrue
                | Op::JumpIfNullish
                | Op::JumpIfNotNullish => Some(ins.get_u32() as usize),
                Op::LtJumpFalse
                | Op::LteJumpFalse
                | Op::GtJumpFalse
                | Op::GteJumpFalse
                | Op::StrictEqJumpFalse
                | Op::StrictNeqJumpFalse => Some(ins.b as usize),
                _ => None,
            };
            if let Some(t) = tgt {
                if t > hdr_pc && t <= back_pc {
                    bad_ext_jump = true;
                    break;
                }
            }
        }
        if bad_ext_jump {
            continue;
        }

        // First body pass: verify straight-line, single `Inc idx_reg`, no reads of `idx_reg`
        // after `inc_pc`, no captured locals, and collect `written_in_body`.
        let mut inc_pc_opt: Option<usize> = None;
        let mut written_in_body: FxHashSet<u16> = FxHashSet::default();
        let mut body_ok = true;
        for p in (cond_pc + 1)..back_pc {
            let ins = chunk.code[p];
            if matches!(
                ins.op,
                Op::Jump
                    | Op::JumpIfFalse
                    | Op::JumpIfTrue
                    | Op::JumpIfNullish
                    | Op::JumpIfNotNullish
                    | Op::LtJumpFalse
                    | Op::LteJumpFalse
                    | Op::GtJumpFalse
                    | Op::GteJumpFalse
                    | Op::StrictEqJumpFalse
                    | Op::StrictNeqJumpFalse
                    | Op::Return
                    | Op::ReturnUndefined
                    | Op::Throw
            ) {
                body_ok = false;
                break;
            }
            if ins.op == Op::Inc && ins.dst == idx_reg {
                if inc_pc_opt.is_some() {
                    body_ok = false;
                    break;
                }
                inc_pc_opt = Some(p);
                continue;
            }
            if inc_pc_opt.is_some() && pic::instr_reads_reg(ins, idx_reg) {
                body_ok = false;
                break;
            }
            if let Some(w) = pic::instr_writes_reg(ins) {
                if w == idx_reg || is_cap(w) {
                    body_ok = false;
                    break;
                }
                written_in_body.insert(w);
            }
        }
        let Some(inc_pc) = inc_pc_opt else {
            continue;
        };
        if !body_ok {
            continue;
        }
        match raw_lim {
            RawLim::Reg(lr) if written_in_body.contains(&lr) => continue,
            RawLim::TaSub(ta_r, _) if written_in_body.contains(&ta_r) => continue,
            _ => {}
        }

        // Symbolic typing pass over `(cond_pc + 1)..back_pc`
        let mut vals = vec![F64BodyVal::Unknown; max_regs];
        vals[idx_reg as usize] = F64BodyVal::IdxOff(0);
        let mut ta_regs: Vec<u16> = Vec::new();
        let mut ta_delta_bounds: Vec<Option<(i32, i32)>> = Vec::new();
        let lim = match raw_lim {
            RawLim::Reg(lr) => F64LoopLimKind::Reg(lr),
            RawLim::TaSub(ta_r, sub_k) => {
                ta_regs.push(ta_r);
                ta_delta_bounds.push(None);
                vals[ta_r as usize] = F64BodyVal::Ta(0);
                F64LoopLimKind::TaLenSub { ta_idx: 0, sub_k }
            }
        };

        let mut read_before_write_f64: Vec<u16> = Vec::new();
        let mut has_f64_ta_access = false;

        let ensure_ta = |r: u16,
                         ta_regs: &mut Vec<u16>,
                         ta_delta_bounds: &mut Vec<Option<(i32, i32)>>,
                         vals: &mut [F64BodyVal],
                         rbw: &[u16]|
         -> Option<usize> {
            if let F64BodyVal::Ta(idx) = vals[r as usize] {
                return Some(idx);
            }
            if vals[r as usize] != F64BodyVal::Unknown
                || r == idx_reg
                || is_cap(r)
                || written_in_body.contains(&r)
                || !is_f64_ta_hint(r)
                || hdr_temps.contains(&r)
                || rbw.contains(&r)
            {
                return None;
            }
            if let Some(pos) = ta_regs.iter().position(|&x| x == r) {
                vals[r as usize] = F64BodyVal::Ta(pos);
                return Some(pos);
            }
            if ta_regs.len() >= 8 {
                return None;
            }
            let pos = ta_regs.len();
            ta_regs.push(r);
            ta_delta_bounds.push(None);
            vals[r as usize] = F64BodyVal::Ta(pos);
            Some(pos)
        };

        let mut sym_ok = true;
        for p in (cond_pc + 1)..back_pc {
            if p == inc_pc {
                continue;
            }
            let ins = chunk.code[p];
            let ensure_f64_src = |r: u16,
                                  vals: &mut [F64BodyVal],
                                  rbw: &mut Vec<u16>,
                                  ta_regs: &[u16]|
             -> bool {
                if is_cap(r) {
                    return false;
                }
                match vals[r as usize] {
                    F64BodyVal::F64 | F64BodyVal::IntConst(_) | F64BodyVal::IdxOff(0) => true,
                    F64BodyVal::Unknown => {
                        if r == idx_reg || hdr_temps.contains(&r) || ta_regs.contains(&r) {
                            return false;
                        }
                        if !rbw.contains(&r) {
                            rbw.push(r);
                        }
                        vals[r as usize] = F64BodyVal::F64;
                        true
                    }
                    F64BodyVal::IdxOff(_) | F64BodyVal::Ta(_) => false,
                }
            };

            match ins.op {
                Op::LoadInt => {
                    vals[ins.dst as usize] = F64BodyVal::IntConst(ins.get_i32());
                }
                Op::LoadConst => {
                    let ci = ins.get_u32() as usize;
                    if matches!(chunk.consts.get(ci), Some(Constant::Float(_))) {
                        vals[ins.dst as usize] = F64BodyVal::F64;
                    } else {
                        sym_ok = false;
                        break;
                    }
                }
                Op::Move => {
                    if vals[ins.a as usize] == F64BodyVal::Unknown {
                        if is_f64_ta_hint(ins.a) && !written_in_body.contains(&ins.a) {
                            let Some(ti) = ensure_ta(
                                ins.a,
                                &mut ta_regs,
                                &mut ta_delta_bounds,
                                &mut vals,
                                &read_before_write_f64,
                            ) else {
                                sym_ok = false;
                                break;
                            };
                            vals[ins.dst as usize] = F64BodyVal::Ta(ti);
                        } else if ensure_f64_src(
                            ins.a,
                            &mut vals,
                            &mut read_before_write_f64,
                            &ta_regs,
                        ) {
                            vals[ins.dst as usize] = F64BodyVal::F64;
                        } else {
                            sym_ok = false;
                            break;
                        }
                    } else {
                        vals[ins.dst as usize] = vals[ins.a as usize];
                    }
                }
                Op::AddIntImm => {
                    let d_imm = ins.b as i16 as i32;
                    if let F64BodyVal::IdxOff(d) = vals[ins.a as usize] {
                        let nd = d.saturating_add(d_imm);
                        if (-8..=8).contains(&nd) {
                            vals[ins.dst as usize] = F64BodyVal::IdxOff(nd);
                        } else {
                            sym_ok = false;
                            break;
                        }
                    } else if ensure_f64_src(
                        ins.a,
                        &mut vals,
                        &mut read_before_write_f64,
                        &ta_regs,
                    ) {
                        vals[ins.dst as usize] = F64BodyVal::F64;
                    } else {
                        sym_ok = false;
                        break;
                    }
                }
                Op::Add => match (vals[ins.a as usize], vals[ins.b as usize]) {
                    (F64BodyVal::IdxOff(d), F64BodyVal::IntConst(k))
                    | (F64BodyVal::IntConst(k), F64BodyVal::IdxOff(d))
                        if (-8..=8).contains(&d.saturating_add(k)) =>
                    {
                        vals[ins.dst as usize] = F64BodyVal::IdxOff(d + k);
                    }
                    _ => {
                        if ensure_f64_src(ins.a, &mut vals, &mut read_before_write_f64, &ta_regs)
                            && ensure_f64_src(
                                ins.b,
                                &mut vals,
                                &mut read_before_write_f64,
                                &ta_regs,
                            )
                        {
                            vals[ins.dst as usize] = F64BodyVal::F64;
                        } else {
                            sym_ok = false;
                            break;
                        }
                    }
                },
                Op::Sub => match (vals[ins.a as usize], vals[ins.b as usize]) {
                    (F64BodyVal::IdxOff(d), F64BodyVal::IntConst(k))
                        if (-8..=8).contains(&d.saturating_sub(k)) =>
                    {
                        vals[ins.dst as usize] = F64BodyVal::IdxOff(d - k);
                    }
                    _ => {
                        if ensure_f64_src(ins.a, &mut vals, &mut read_before_write_f64, &ta_regs)
                            && ensure_f64_src(
                                ins.b,
                                &mut vals,
                                &mut read_before_write_f64,
                                &ta_regs,
                            )
                        {
                            vals[ins.dst as usize] = F64BodyVal::F64;
                        } else {
                            sym_ok = false;
                            break;
                        }
                    }
                },
                Op::Mul | Op::Div => {
                    if ensure_f64_src(ins.a, &mut vals, &mut read_before_write_f64, &ta_regs)
                        && ensure_f64_src(ins.b, &mut vals, &mut read_before_write_f64, &ta_regs)
                    {
                        vals[ins.dst as usize] = F64BodyVal::F64;
                    } else {
                        sym_ok = false;
                        break;
                    }
                }
                Op::Neg => {
                    if ensure_f64_src(ins.a, &mut vals, &mut read_before_write_f64, &ta_regs) {
                        vals[ins.dst as usize] = F64BodyVal::F64;
                    } else {
                        sym_ok = false;
                        break;
                    }
                }
                Op::GetElem => {
                    let Some(tidx) = ensure_ta(
                        ins.a,
                        &mut ta_regs,
                        &mut ta_delta_bounds,
                        &mut vals,
                        &read_before_write_f64,
                    ) else {
                        sym_ok = false;
                        break;
                    };
                    let F64BodyVal::IdxOff(delta) = vals[ins.b as usize] else {
                        sym_ok = false;
                        break;
                    };
                    ta_delta_bounds[tidx] = Some(match ta_delta_bounds[tidx] {
                        None => (delta, delta),
                        Some((lo, hi)) => (lo.min(delta), hi.max(delta)),
                    });
                    has_f64_ta_access = true;
                    vals[ins.dst as usize] = F64BodyVal::F64;
                }
                Op::SetElem => {
                    let Some(tidx) = ensure_ta(
                        ins.dst,
                        &mut ta_regs,
                        &mut ta_delta_bounds,
                        &mut vals,
                        &read_before_write_f64,
                    ) else {
                        sym_ok = false;
                        break;
                    };
                    let F64BodyVal::IdxOff(delta) = vals[ins.a as usize] else {
                        sym_ok = false;
                        break;
                    };
                    if !ensure_f64_src(ins.b, &mut vals, &mut read_before_write_f64, &ta_regs) {
                        sym_ok = false;
                        break;
                    }
                    ta_delta_bounds[tidx] = Some(match ta_delta_bounds[tidx] {
                        None => (delta, delta),
                        Some((lo, hi)) => (lo.min(delta), hi.max(delta)),
                    });
                    has_f64_ta_access = true;
                }
                _ => {
                    sym_ok = false;
                    break;
                }
            }
        }
        if !sym_ok || !has_f64_ta_access || ta_regs.is_empty() {
            continue;
        }

        let mut f64_accs: Vec<u16> = Vec::new();
        let mut f64_invs: Vec<u16> = Vec::new();
        let mut accs_ok = true;
        for &r in &read_before_write_f64 {
            if written_in_body.contains(&r) {
                if vals[r as usize] != F64BodyVal::F64 {
                    accs_ok = false;
                    break;
                }
                f64_accs.push(r);
            } else {
                f64_invs.push(r);
            }
        }
        if !accs_ok {
            continue;
        }

        let mut f64_live_outs: Vec<u16> = Vec::new();
        let mut live_ok = true;
        let mut written_sorted: Vec<u16> = written_in_body.iter().copied().collect();
        written_sorted.sort_unstable();
        for r in written_sorted {
            if r == idx_reg || f64_accs.contains(&r) {
                continue;
            }
            if !pic::is_reg_dead_after(chunk, exit_pc - 1, r) {
                if vals[r as usize] == F64BodyVal::F64 {
                    f64_live_outs.push(r);
                } else {
                    live_ok = false;
                    break;
                }
            }
        }
        if !live_ok {
            continue;
        }

        out.push(CountedF64TaLoop {
            hdr_pc,
            cond_pc,
            back_pc,
            exit_pc,
            idx_reg,
            inc_pc,
            lim,
            ta_regs,
            ta_delta_bounds,
            f64_accs,
            f64_invs,
            f64_live_outs,
        });
    }

    out
}

/// Emits a guarded preheader + rotated do-while unboxed XMM loop for `lp` inside the
/// current block (`pc_blocks[&lp.hdr_pc]`). On any guard failure, branches to `boxed_hdr`
/// with zero side effects; on completion (including 0 iterations), jumps to `exit_blk`.
#[allow(clippy::too_many_arguments)]
pub fn emit_counted_f64_ta_loop(
    b: &mut FunctionBuilder,
    ptr_ty: types::Type,
    mem_trusted: MemFlagsData,
    mem_plain: MemFlagsData,
    vm_ptr: ClVal,
    check_int_fref: FuncRef,
    resolve_ta_fref: FuncRef,
    ta_view_slot: StackSlot,
    chunk: &Chunk,
    lp: &CountedF64TaLoop,
    reg_vars: &[Variable],
    f64_ta_cache: &[(u16, Variable, Variable, Variable)],
    boxed_hdr: Block,
    exit_blk: Block,
    exc_block: Block,
    invalidate_reg: &impl Fn(&mut FunctionBuilder, u16),
) {
    let mem_ta = mem_unaligned_notrap();
    let zero_i64 = b.ins().iconst(types::I64, 0);
    let max_i32_ptr = b.ins().iconst(ptr_ty, i32::MAX as i64);

    // 1. Resolve every `Float64Array` in `lp.ta_regs` (reusing hoisted SSA `ta_cache` on hit!).
    let mut ta_ptrs: Vec<ClVal> = Vec::with_capacity(lp.ta_regs.len());
    let mut ta_lens: Vec<ClVal> = Vec::with_capacity(lp.ta_regs.len());
    for &ta_r in &lp.ta_regs {
        let obj = b.use_var(reg_vars[ta_r as usize]);
        let got_ta = b.create_block();
        b.append_block_param(got_ta, ptr_ty);
        b.append_block_param(got_ta, ptr_ty);
        let miss_blk = b.create_block();
        b.set_cold_block(miss_blk);

        if let Some(&(_, obj_v, ptr_v, len_v)) = f64_ta_cache.iter().find(|x| x.0 == ta_r) {
            let cobj = b.use_var(obj_v);
            let hit = b.ins().icmp(IntCC::Equal, obj, cobj);
            let hit_blk = b.create_block();
            b.ins().brif(hit, hit_blk, &[], miss_blk, &[]);

            b.switch_to_block(hit_blk);
            let tp = b.use_var(ptr_v);
            let tl = b.use_var(len_v);
            b.ins().jump(got_ta, &[tp.into(), tl.into()]);
        } else {
            b.ins().jump(miss_blk, &[]);
        }

        b.switch_to_block(miss_blk);
        let view_addr = b.ins().stack_addr(ptr_ty, ta_view_slot, 0);
        let rcall = b.ins().call(resolve_ta_fref, &[vm_ptr, obj, view_addr]);
        let rok = b.inst_results(rcall)[0];
        let rok_ok = b.ins().icmp_imm_s(IntCC::NotEqual, rok, 0);
        let chk_res = b.create_block();
        b.ins().brif(rok_ok, chk_res, &[], boxed_hdr, &[]);

        b.switch_to_block(chk_res);
        let tp2 = b.ins().load(ptr_ty, mem_trusted, view_addr, 0);
        let tl2 = b.ins().load(ptr_ty, mem_trusted, view_addr, 8);
        let tk2 = b.ins().load(types::I32, mem_trusted, view_addr, 16);
        let is_f64 = b
            .ins()
            .icmp_imm_s(IntCC::Equal, tk2, TypedArrayKind::Float64 as i64);
        let len_fits = b
            .ins()
            .icmp(IntCC::UnsignedLessThanOrEqual, tl2, max_i32_ptr);
        let ok = b.ins().band(is_f64, len_fits);
        if let Some(&(_, obj_v, ptr_v, len_v)) = f64_ta_cache.iter().find(|x| x.0 == ta_r) {
            let new_cobj = b.ins().select(ok, obj, zero_i64);
            b.def_var(obj_v, new_cobj);
            b.def_var(ptr_v, tp2);
            b.def_var(len_v, tl2);
        }
        b.ins()
            .brif(ok, got_ta, &[tp2.into(), tl2.into()], boxed_hdr, &[]);

        b.switch_to_block(got_ta);
        ta_ptrs.push(b.block_params(got_ta)[0]);
        ta_lens.push(b.block_params(got_ta)[1]);
    }

    // 2. Guard `idx_reg` and compute signed `i64` bounds `start64`, `lim64`.
    let idx_val = b.use_var(reg_vars[lp.idx_reg as usize]);
    let idx_is_int = pic::emit_is_tag(b, idx_val, TAG_INT);
    let idx_ok_blk = b.create_block();
    b.ins().brif(idx_is_int, idx_ok_blk, &[], boxed_hdr, &[]);
    b.switch_to_block(idx_ok_blk);
    let start32 = b.ins().ireduce(types::I32, idx_val);
    let start64 = b.ins().sextend(types::I64, start32);

    let (lim64, lim32) = match lp.lim {
        F64LoopLimKind::Reg(lr) => {
            let lv = b.use_var(reg_vars[lr as usize]);
            let l_is_i = pic::emit_is_tag(b, lv, TAG_INT);
            let l_ok = b.create_block();
            b.ins().brif(l_is_i, l_ok, &[], boxed_hdr, &[]);
            b.switch_to_block(l_ok);
            let l32 = b.ins().ireduce(types::I32, lv);
            let l64 = b.ins().sextend(types::I64, l32);
            (l64, l32)
        }
        F64LoopLimKind::TaLenSub { ta_idx, sub_k } => {
            let raw_len = ta_lens[ta_idx];
            let l64 = if sub_k == 0 {
                raw_len
            } else {
                b.ins().iadd_imm_s(raw_len, -(sub_k as i64))
            };
            let l32 = b.ins().ireduce(types::I32, l64);
            (l64, l32)
        }
    };

    // 3. Zero-iteration fast exit: if `start >= lim`, jump directly to `exit_blk` untouched!
    let has_iters = b.ins().icmp(IntCC::SignedLessThan, start64, lim64);
    let run_guard_blk = b.create_block();
    b.ins()
        .brif(has_iters, run_guard_blk, &[], exit_blk, &[]);
    b.switch_to_block(run_guard_blk);

    // 4. Hoisted range bounds check for every accessed `Float64Array` + numeric guards for inputs.
    let mut all_ok = b.ins().iconst(types::I8, 1);
    for (ti, bounds_opt) in lp.ta_delta_bounds.iter().enumerate() {
        if let Some((min_d, max_d)) = *bounds_opt {
            let lo = if min_d == 0 {
                start64
            } else {
                b.ins().iadd_imm_s(start64, min_d as i64)
            };
            let lo_ok = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, lo, 0);
            let hi = if max_d == 0 {
                lim64
            } else {
                b.ins().iadd_imm_s(lim64, max_d as i64)
            };
            let hi_ok = b.ins().icmp(IntCC::SignedLessThanOrEqual, hi, ta_lens[ti]);
            let b_ok = b.ins().band(lo_ok, hi_ok);
            all_ok = b.ins().band(all_ok, b_ok);
        }
    }
    let prim_c = b.ins().iconst(types::I64, TAG_PRIM as i64);
    for &r in lp.f64_accs.iter().chain(lp.f64_invs.iter()) {
        let rv = b.use_var(reg_vars[r as usize]);
        let is_num = b.ins().icmp(IntCC::UnsignedLessThan, rv, prim_c);
        all_ok = b.ins().band(all_ok, is_num);
    }

    let init_unboxed = b.create_block();
    b.ins().brif(all_ok, init_unboxed, &[], boxed_hdr, &[]);
    b.switch_to_block(init_unboxed);

    // 5. Unbox invariant/accumulator inputs and launch rotated do-while XMM loop!
    let mut inv_vals: Vec<(u16, ClVal)> = Vec::with_capacity(lp.f64_invs.len());
    for &r in &lp.f64_invs {
        let rv = b.use_var(reg_vars[r as usize]);
        inv_vals.push((r, emit_unbox_num_to_f64_inline(b, rv, mem_plain)));
    }
    let mut acc_vars: Vec<(u16, Variable)> = Vec::with_capacity(lp.f64_accs.len());
    for &r in &lp.f64_accs {
        let rv = b.use_var(reg_vars[r as usize]);
        let v = b.declare_var(types::F64);
        let fv = emit_unbox_num_to_f64_inline(b, rv, mem_plain);
        b.def_var(v, fv);
        acc_vars.push((r, v));
    }
    let zero_f64 = b.ins().f64const(0.0);
    let mut live_out_vars: Vec<(u16, Variable)> = Vec::with_capacity(lp.f64_live_outs.len());
    for &r in &lp.f64_live_outs {
        let v = b.declare_var(types::F64);
        b.def_var(v, zero_f64);
        live_out_vars.push((r, v));
    }

    let byte_off_var = b.declare_var(types::I64);
    let init_off = b.ins().ishl_imm_u(start64, 3);
    let lim_bytes = b.ins().ishl_imm_u(lim64, 3);
    b.def_var(byte_off_var, init_off);

    let outer_chunk = b.create_block();
    let unboxed_body = b.create_block();
    let outer_check = b.create_block();
    let unboxed_exit = b.create_block();
    b.ins().jump(outer_chunk, &[]);

    // 2-level strip-mining (4096 elements = 32768 = 0x8000 bytes per strip) ->
    // ZERO sandbox instructions inside `unboxed_body`!
    b.switch_to_block(outer_chunk);
    let chunk_start = b.use_var(byte_off_var);
    let chunk_cap = b.ins().iadd_imm_s(chunk_start, 0x8000);
    let chunk_end = b.ins().smin(chunk_cap, lim_bytes);
    b.ins().jump(unboxed_body, &[]);

    b.switch_to_block(unboxed_body);
    let cur_off = b.use_var(byte_off_var);

    #[derive(Clone, Copy)]
    enum EmitVal {
        F64(ClVal),
        IdxOff(i32),
        IntConst(i32),
        Ta(usize),
    }
    let mut evals: Vec<Option<EmitVal>> = vec![None; chunk.max_regs as usize];
    evals[lp.idx_reg as usize] = Some(EmitVal::IdxOff(0));
    for (ti, &tr) in lp.ta_regs.iter().enumerate() {
        evals[tr as usize] = Some(EmitVal::Ta(ti));
    }
    for &(r, fv) in &inv_vals {
        evals[r as usize] = Some(EmitVal::F64(fv));
    }
    for &(r, var) in &acc_vars {
        evals[r as usize] = Some(EmitVal::F64(b.use_var(var)));
    }

    let get_f64 = |b: &mut FunctionBuilder, evals: &[Option<EmitVal>], r: u16| -> ClVal {
        match evals[r as usize].expect("analyzed f64 operand") {
            EmitVal::F64(fv) => fv,
            EmitVal::IntConst(k) => b.ins().f64const(k as f64),
            EmitVal::IdxOff(0) => {
                let c3 = b.ins().iconst(types::I64, 3);
                let i64v = b.ins().sshr(cur_off, c3);
                b.ins().fcvt_from_sint(types::F64, i64v)
            }
            _ => unreachable!("invalid f64 operand in CountedF64TaLoop"),
        }
    };

    for p in (lp.cond_pc + 1)..lp.back_pc {
        if p == lp.inc_pc {
            continue;
        }
        let ins = chunk.code[p];
        match ins.op {
            Op::LoadInt => {
                evals[ins.dst as usize] = Some(EmitVal::IntConst(ins.get_i32()));
            }
            Op::LoadConst => {
                let Constant::Float(f) = chunk.consts[ins.get_u32() as usize] else {
                    unreachable!();
                };
                evals[ins.dst as usize] = Some(EmitVal::F64(b.ins().f64const(f)));
            }
            Op::Move => {
                evals[ins.dst as usize] = evals[ins.a as usize];
            }
            Op::AddIntImm => {
                let d_imm = ins.b as i16 as i32;
                if let Some(EmitVal::IdxOff(d)) = evals[ins.a as usize] {
                    evals[ins.dst as usize] = Some(EmitVal::IdxOff(d + d_imm));
                } else {
                    let lv = get_f64(b, &evals, ins.a);
                    let rv = b.ins().f64const(d_imm as f64);
                    evals[ins.dst as usize] = Some(EmitVal::F64(b.ins().fadd(lv, rv)));
                }
            }
            Op::Add => match (evals[ins.a as usize], evals[ins.b as usize]) {
                (Some(EmitVal::IdxOff(d)), Some(EmitVal::IntConst(k)))
                | (Some(EmitVal::IntConst(k)), Some(EmitVal::IdxOff(d)))
                    if (-8..=8).contains(&d.saturating_add(k)) =>
                {
                    evals[ins.dst as usize] = Some(EmitVal::IdxOff(d + k));
                }
                _ => {
                    let lv = get_f64(b, &evals, ins.a);
                    let rv = get_f64(b, &evals, ins.b);
                    evals[ins.dst as usize] = Some(EmitVal::F64(b.ins().fadd(lv, rv)));
                }
            },
            Op::Sub => match (evals[ins.a as usize], evals[ins.b as usize]) {
                (Some(EmitVal::IdxOff(d)), Some(EmitVal::IntConst(k)))
                    if (-8..=8).contains(&d.saturating_sub(k)) =>
                {
                    evals[ins.dst as usize] = Some(EmitVal::IdxOff(d - k));
                }
                _ => {
                    let lv = get_f64(b, &evals, ins.a);
                    let rv = get_f64(b, &evals, ins.b);
                    evals[ins.dst as usize] = Some(EmitVal::F64(b.ins().fsub(lv, rv)));
                }
            },
            Op::Mul => {
                let lv = get_f64(b, &evals, ins.a);
                let rv = get_f64(b, &evals, ins.b);
                evals[ins.dst as usize] = Some(EmitVal::F64(b.ins().fmul(lv, rv)));
            }
            Op::Div => {
                let lv = get_f64(b, &evals, ins.a);
                let rv = get_f64(b, &evals, ins.b);
                evals[ins.dst as usize] = Some(EmitVal::F64(b.ins().fdiv(lv, rv)));
            }
            Op::Neg => {
                let lv = get_f64(b, &evals, ins.a);
                evals[ins.dst as usize] = Some(EmitVal::F64(b.ins().fneg(lv)));
            }
            Op::GetElem => {
                let Some(EmitVal::Ta(ti)) = evals[ins.a as usize] else {
                    unreachable!();
                };
                let Some(EmitVal::IdxOff(delta)) = evals[ins.b as usize] else {
                    unreachable!();
                };
                let addr = b.ins().iadd(ta_ptrs[ti], cur_off);
                let fv = b.ins().load(types::F64, mem_ta, addr, delta * 8);
                evals[ins.dst as usize] = Some(EmitVal::F64(fv));
            }
            Op::SetElem => {
                let Some(EmitVal::Ta(ti)) = evals[ins.dst as usize] else {
                    unreachable!();
                };
                let Some(EmitVal::IdxOff(delta)) = evals[ins.a as usize] else {
                    unreachable!();
                };
                let fv = get_f64(b, &evals, ins.b);
                let addr = b.ins().iadd(ta_ptrs[ti], cur_off);
                b.ins().store(mem_ta, fv, addr, delta * 8);
            }
            _ => unreachable!("unexpected op in CountedF64TaLoop"),
        }
    }

    for &(r, var) in acc_vars.iter().chain(live_out_vars.iter()) {
        let fv = get_f64(b, &evals, r);
        b.def_var(var, fv);
    }

    let next_off = b.ins().iadd_imm_s(cur_off, 8);
    b.def_var(byte_off_var, next_off);
    let inner_more = b.ins().icmp(IntCC::SignedLessThan, next_off, chunk_end);
    b.ins()
        .brif(inner_more, unboxed_body, &[], outer_check, &[]);

    b.switch_to_block(outer_check);
    pic::emit_chunk_interrupt_poll_from_vm(
        b,
        ptr_ty,
        vm_ptr,
        std::mem::offset_of!(Vm, interrupt_word_ptr) as i32,
        check_int_fref,
        exc_block,
        |b| {
            let diff_bytes = b.ins().isub(chunk_end, chunk_start);
            b.ins().ushr_imm_u(diff_bytes, 3)
        },
    );
    let outer_more = b.ins().icmp(IntCC::SignedLessThan, chunk_end, lim_bytes);
    b.ins()
        .brif(outer_more, outer_chunk, &[], unboxed_exit, &[]);

    // 6. Box final `idx_reg`, `f64_accs`, and `f64_live_outs`, then jump to `exit_blk`.
    b.switch_to_block(unboxed_exit);
    let boxed_lim = emit_box_i32(b, lim32);
    b.def_var(reg_vars[lp.idx_reg as usize], boxed_lim);
    invalidate_reg(b, lp.idx_reg);
    for &(r, var) in acc_vars.iter().chain(live_out_vars.iter()) {
        let fv = b.use_var(var);
        let boxed = emit_box_f64_canon(b, fv, mem_plain);
        b.def_var(reg_vars[r as usize], boxed);
        invalidate_reg(b, r);
    }
    b.ins().jump(exit_blk, &[]);
}

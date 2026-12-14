use crate::pic;
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{
    types, AbiParam, Block, FuncRef, InstBuilder, MemFlagsData, StackSlotData, StackSlotKind,
    Value as ClVal,
};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_jit::JITModule;
use cranelift_module::{FuncId, Module};
use kodra_ast::Atom;
use kodra_bytecode::{Chunk, Constant, Op};
use kodra_vm::value::CANONICAL_NAN;
use kodra_vm::{TypedArrayKind, Value, Vm, TAG_INT, TAG_PRIM};
use rustc_hash::{FxHashMap, FxHashSet};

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
/// Compact 1-block IR (down from 4 blocks) using branchless int/f64 unboxing.
pub fn emit_num_to_wrap_i32(
    b: &mut FunctionBuilder,
    val: ClVal,
    mem_plain: MemFlagsData,
    slow_blk: Block,
) -> ClVal {
    let fv = emit_unbox_num_to_f64_inline(b, val, mem_plain);
    let lo_c = b.ins().f64const(-2147483648.0);
    let hi_c = b.ins().f64const(4294967296.0);
    let ge_lo = b.ins().fcmp(FloatCC::GreaterThanOrEqual, fv, lo_c);
    let lt_hi = b.ins().fcmp(FloatCC::LessThan, fv, hi_c);
    let in_range = b.ins().band(ge_lo, lt_hi);
    let conv_blk = b.create_block();
    b.ins().brif(in_range, conv_blk, &[], slow_blk, &[]);

    b.switch_to_block(conv_blk);
    let i64v = b.ins().fcvt_to_sint_sat(types::I64, fv);
    b.ins().ireduce(types::I32, i64v)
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
    le_val_opt: Option<ClVal>,
    const_le: Option<bool>,
    kind: TypedArrayKind,
    slow_blk: Block,
) -> ClVal {
    let mem = mem_unaligned_notrap();
    let es = kind.element_size();

    // Verify `val` is a JS number BEFORE any bounds check (exact ECMA-262 conversion-first order).
    let prim_c = b.ins().iconst(types::I64, TAG_PRIM as i64);
    let is_num = b.ins().icmp(IntCC::UnsignedLessThan, val, prim_c);
    let num_ok = b.create_block();
    b.ins().brif(is_num, num_ok, &[], slow_blk, &[]);
    b.switch_to_block(num_ok);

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
            let iv = emit_num_to_wrap_i32(b, val, mem_plain, slow_blk);
            let addr = emit_dv_checked_addr(b, ptr_ty, dv_ptr, dv_len, off_val, es, slow_blk);
            b.ins().istore8(mem, iv, addr, 0);
        }
        TypedArrayKind::Int16 | TypedArrayKind::Uint16 => {
            let iv = emit_num_to_wrap_i32(b, val, mem_plain, slow_blk);
            let addr = emit_dv_checked_addr(b, ptr_ty, dv_ptr, dv_len, off_val, es, slow_blk);
            let v16 = b.ins().ireduce(types::I16, iv);
            let ordered = maybe_swap(b, v16);
            b.ins().store(mem, ordered, addr, 0);
        }
        TypedArrayKind::Int32 | TypedArrayKind::Uint32 => {
            let iv = emit_num_to_wrap_i32(b, val, mem_plain, slow_blk);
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
    if !chunk.upvalues.is_empty()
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
                if !bitwise_only_regs[ins.dst as usize]
                    || !f.is_finite()
                    || f.fract() != 0.0
                    || !(-2147483648.0..=4294967295.0).contains(&f)
                {
                    return None;
                }
                state[ins.dst as usize] = TaRegTy::Int;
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
    sig.returns.push(AbiParam::new(types::I64)); // boxed Value or Value::EMPTY.bits()

    module.clear_context(ctx);
    ctx.func.signature = sig;
    let resolve_ta_fref: FuncRef = module.declare_func_in_func(resolve_ta_view_id, &mut ctx.func);

    {
        let mut b = FunctionBuilder::new(&mut ctx.func, builder_ctx);
        let leaders = collect_ta_leaders(chunk);
        let entry_block = b.create_block();
        b.append_block_params_for_function_params(entry_block);
        let bail_block = b.create_block();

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

        // Emit unboxed body instructions
        let mut terminated = true;
        for (pc, &ins) in chunk.code.iter().enumerate() {
            let Some(st) = &plan.entry_states[pc] else {
                continue;
            };
            if let Some(&blk) = pc_blocks.get(&pc) {
                if !terminated {
                    b.ins().jump(blk, &[]);
                }
                b.switch_to_block(blk);
                terminated = false;
            } else if terminated {
                continue;
            }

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
                        let v = b.use_var(i32_vars[ins.a as usize]);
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
                    let idx32 = b.use_var(i32_vars[ins.b as usize]);
                    let idx_u = b.ins().uextend(ptr_ty, idx32);
                    let elided = plan.elided_bounds_pcs.contains(&pc);
                    let loaded = match st[ins.a as usize] {
                        TaRegTy::TaParam(p) => {
                            let pidx = plan.ta_params.iter().position(|&tp| tp == p).unwrap();
                            let tptr = tp_ptrs[pidx];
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
                        TaRegTy::TaGlobal(gidx) => {
                            let g = plan.globals[gidx];
                            let tptr = g_ptrs[gidx];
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
                    let lhs = b.use_var(i32_vars[ins.a as usize]);
                    let rhs = b.use_var(i32_vars[ins.b as usize]);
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
                    let lhs = b.use_var(i32_vars[ins.a as usize]);
                    let rhs = b.use_var(i32_vars[ins.b as usize]);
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
                    let lhs = b.use_var(i32_vars[ins.a as usize]);
                    let rhs = b.use_var(i32_vars[ins.b as usize]);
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
                    let lhs = b.use_var(i32_vars[ins.a as usize]);
                    let rhs = b.use_var(i32_vars[ins.b as usize]);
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
                    let lhs = b.use_var(i32_vars[ins.a as usize]);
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
                    let cur = b.use_var(i32_vars[ins.dst as usize]);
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
                    let v = b.use_var(i32_vars[ins.a as usize]);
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
                    let lhs = b.use_var(i32_vars[ins.a as usize]);
                    let rhs = b.use_var(i32_vars[ins.b as usize]);
                    let v = b.ins().band(lhs, rhs);
                    b.def_var(i32_vars[ins.dst as usize], v);
                }
                Op::BitOr => {
                    let lhs = b.use_var(i32_vars[ins.a as usize]);
                    let rhs = b.use_var(i32_vars[ins.b as usize]);
                    let v = b.ins().bor(lhs, rhs);
                    b.def_var(i32_vars[ins.dst as usize], v);
                }
                Op::BitXor => {
                    let lhs = b.use_var(i32_vars[ins.a as usize]);
                    let rhs = b.use_var(i32_vars[ins.b as usize]);
                    let v = b.ins().bxor(lhs, rhs);
                    b.def_var(i32_vars[ins.dst as usize], v);
                }
                Op::Shl => {
                    let lhs = b.use_var(i32_vars[ins.a as usize]);
                    let rhs = b.use_var(i32_vars[ins.b as usize]);
                    let mask = b.ins().band_imm_u(rhs, 31);
                    let v = b.ins().ishl(lhs, mask);
                    b.def_var(i32_vars[ins.dst as usize], v);
                }
                Op::Shr => {
                    let lhs = b.use_var(i32_vars[ins.a as usize]);
                    let rhs = b.use_var(i32_vars[ins.b as usize]);
                    let mask = b.ins().band_imm_u(rhs, 31);
                    let v = b.ins().sshr(lhs, mask);
                    b.def_var(i32_vars[ins.dst as usize], v);
                }
                Op::Ushr => {
                    let lhs = b.use_var(i32_vars[ins.a as usize]);
                    let rhs = b.use_var(i32_vars[ins.b as usize]);
                    let mask = b.ins().band_imm_u(rhs, 31);
                    let v = b.ins().ushr(lhs, mask);
                    b.def_var(i32_vars[ins.dst as usize], v);
                }
                Op::BitNot => {
                    let v = b.use_var(i32_vars[ins.a as usize]);
                    let nv = b.ins().bnot(v);
                    b.def_var(i32_vars[ins.dst as usize], nv);
                }
                Op::Jump => {
                    let tgt = pc_blocks[&(ins.get_u32() as usize)];
                    b.ins().jump(tgt, &[]);
                    terminated = true;
                }
                Op::JumpIfFalse | Op::JumpIfTrue => {
                    let v = b.use_var(i32_vars[ins.dst as usize]);
                    let nz = b.ins().icmp_imm_s(IntCC::NotEqual, v, 0);
                    let tgt = pc_blocks[&(ins.get_u32() as usize)];
                    let fall = pc_blocks[&(pc + 1)];
                    if ins.op == Op::JumpIfFalse {
                        b.ins().brif(nz, fall, &[], tgt, &[]);
                    } else {
                        b.ins().brif(nz, tgt, &[], fall, &[]);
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
                    let tgt = pc_blocks[&(ins.b as usize)];
                    let fall = pc_blocks[&(pc + 1)];
                    b.ins().brif(cond, fall, &[], tgt, &[]);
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
                _ => unreachable!(),
            }
        }

        if !terminated {
            let u = b.ins().iconst(types::I64, Value::UNDEFINED.bits() as i64);
            b.ins().return_(&[u]);
        }

        // Bailout block at the end of layout: return Value::EMPTY.bits()
        b.switch_to_block(bail_block);
        let empty_ret = b.ins().iconst(types::I64, Value::EMPTY.bits() as i64);
        b.ins().return_(&[empty_ret]);

        b.seal_all_blocks();
        b.finalize(module.target_config());
    }

    module.define_function(func_id, ctx).ok()?;
    Some(())
}

mod closure_inline;
mod escape;
mod i32_loop;
mod inline_method;
mod intrinsics;
mod pic;
mod ts_typed;
mod typed_array;

use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{
    types, AbiParam, Block, FuncRef, InstBuilder, MemFlagsData, StackSlot, StackSlotData,
    StackSlotKind, Value as ClVal,
};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{FuncId, Linkage, Module};
use kodra_bytecode::{Chunk, Op};
use kodra_diag::JitTier;
use kodra_vm::heap::{ClosureHeader, UpvalueState};
use kodra_vm::{
    jit_helpers, jit_v06_helpers, ConstructIcCell, InstanceofIcCell, JitBackend,
    JitCompileOutcome, JitFn, PropStubEntry, Value, Vm, INLINE_SLOTS, JIT_BAILOUT_BITS,
    JIT_ENTRY_FLAG_ASYNC_OR_GEN, JIT_ENTRY_FLAG_CLASS_CTOR, JIT_ENTRY_FLAG_SAFE_SLOPPY_CALL,
    JIT_ENTRY_FLAG_STRICT_OR_ARROW, JIT_EXCEPTION_BITS, PROP_STUB_CACHE_MASK, PROP_STUB_HASH_MULT,
    PROP_STUB_MISSING, TAG_BIGINT, TAG_INT, TAG_OBJ, TAG_PRIM, TAG_STR, TAG_SYM,
    VM_ARRAY_ITER_CLEAN_EPOCH_OFF, VM_ASCII_CHAR_SIDS_PTR_OFF,
};
use rustc_hash::{FxHashMap, FxHashSet};

/// Native x86-64 / ARM64 Cranelift JIT backend for Kodra register bytecode.
///
/// Compiles hot Kodra functions directly to native machine code:
/// - Pure-`i32` unboxed fast kernel for integer loops & self-recursion (with zero-side-effect
///   overflow bailout back to boxed execution).
/// - Direct register-passing `fast_self` self-recursion (zero stack arg buffers, zero `argc` checks).
/// - All JS registers live in Cranelift SSA variables (physical CPU registers).
/// - Inline NaN-boxed `i32` + direct SSE/NEON `both_f64` fast paths (zero redundant unboxing).
/// - Inline `Mod`, `Neg`, `Inc`, `Dec`, `AddIntImm`, `ToNumber`, `BitNot`, `StrictEq`, truthiness.
/// - Direct inline-cached own-property (`state == 1`) & prototype-method (`state == 3`) loads/stores,
///   with SSA shape-guard reuse (`verified_addr`), cached `objects_ptr`, and cached dense array
///   `(data_ptr, len)` headers across loop iterations.
pub struct CraneliftJit {
    opt: Option<(JITModule, HelperIds)>,
    mid: Option<(JITModule, HelperIds)>,
    fast: Option<(JITModule, HelperIds)>,
    builder_ctx: FunctionBuilderContext,
    ctx: cranelift_codegen::Context,
    next_fn_id: usize,
    last_fn1: Option<kodra_vm::JitFn1>,
    last_cmp2: Option<kodra_vm::JitCmp2Fn>,
    // Declared AFTER JITModules so executable code drops before pinned runtime cells.
    site_shape_cells: Vec<Box<u32>>,
    ic_cells: Vec<Box<[u32; 4]>>,
    set_prop_ic_cells: Vec<Box<JitSetPropIcCell>>,
    get_prop_ic_cells: Vec<Box<JitPropIcCell>>,
    str_elem_ic_cells: Vec<Box<ts_typed::StrElemIcCell>>,
    set_str_elem_ic_cells: Vec<Box<ts_typed::SetStrElemIcCell>>,
    instanceof_ic_cells: Vec<Box<InstanceofIcCell>>,
    construct_ic_cells: Vec<Box<ConstructIcCell>>,
}

/// Pinned 40-byte 2-way MRU Tier-2 runtime `SetProp` IC cell (matching Tier-1 Baseline's
/// `SetPropIcCell`) supporting ALL THREE cases inline on writable `ObjKind::Plain` objects:
/// 1. Own inline overwrite (`bit 31 == 0 && bit 30 == 0`: `off = 16..=56`).
/// 2. Own overflow overwrite (`bit 31 == 1`: `off = 0x8000_0000 | ((slot - 6) * 8)`).
/// 3. Inline shape transition `shape -> new_shape` (`bit 30 == 1`: `off = 0x4000_0000 | (16..=56)`,
///    guarded by `vm.proto_epoch == epoch`, updating `inline_slots[slot]`, `obj.shape = new_shape`,
///    AND `obj.slot_len = slot + 1` for GC soundness!).
#[repr(C)]
struct JitSetPropIcCell {
    shape0: u32,
    new_shape0: u32,
    off0: u32,
    shape1: u32,
    new_shape1: u32,
    off1: u32,
    epoch0: u64,
    epoch1: u64,
}

const _: () = assert!(std::mem::size_of::<JitSetPropIcCell>() == 40);
const _: () = assert!(std::mem::offset_of!(JitSetPropIcCell, shape0) == 0);
const _: () = assert!(std::mem::offset_of!(JitSetPropIcCell, new_shape0) == 4);
const _: () = assert!(std::mem::offset_of!(JitSetPropIcCell, off0) == 8);
const _: () = assert!(std::mem::offset_of!(JitSetPropIcCell, shape1) == 12);
const _: () = assert!(std::mem::offset_of!(JitSetPropIcCell, new_shape1) == 16);
const _: () = assert!(std::mem::offset_of!(JitSetPropIcCell, off1) == 20);
const _: () = assert!(std::mem::offset_of!(JitSetPropIcCell, epoch0) == 24);
const _: () = assert!(std::mem::offset_of!(JitSetPropIcCell, epoch1) == 32);

impl JitSetPropIcCell {
    const EMPTY: Self = Self {
        shape0: u32::MAX,
        new_shape0: u32::MAX,
        off0: 0,
        shape1: u32::MAX,
        new_shape1: u32::MAX,
        off1: 0,
        epoch0: 0,
        epoch1: 0,
    };

    #[inline(always)]
    fn insert_mru(&mut self, shape: u32, new_shape: u32, off: u32, epoch: u64) {
        if self.shape0 == shape {
            self.new_shape0 = new_shape;
            self.off0 = off;
            self.epoch0 = epoch;
        } else {
            self.shape1 = self.shape0;
            self.new_shape1 = self.new_shape0;
            self.off1 = self.off0;
            self.epoch1 = self.epoch0;
            self.shape0 = shape;
            self.new_shape0 = new_shape;
            self.off0 = off;
            self.epoch0 = epoch;
        }
    }
}

/// Pinned 32-byte 2-way MRU Tier-2 runtime `GetProp` IC cell supporting
/// own inline slots, own overflow slots, clean prototype slots, and clean negative (`undefined`)
/// lookups (`proto_oid == PROP_STUB_MISSING`), guarded by `vm.ic_valid_epoch`.
#[repr(C)]
struct JitPropIcCell {
    shapes: [u32; 2],
    encs: [u32; 2],
    proto_oids: [u32; 2],
    epoch: u64,
}

const _: () = assert!(std::mem::size_of::<JitPropIcCell>() == 32);
const _: () = assert!(std::mem::offset_of!(JitPropIcCell, shapes) == 0);
const _: () = assert!(std::mem::offset_of!(JitPropIcCell, encs) == 8);
const _: () = assert!(std::mem::offset_of!(JitPropIcCell, proto_oids) == 16);
const _: () = assert!(std::mem::offset_of!(JitPropIcCell, epoch) == 24);

impl JitPropIcCell {
    const EMPTY: Self = Self {
        shapes: [u32::MAX; 2],
        encs: [0; 2],
        proto_oids: [u32::MAX; 2],
        epoch: 0,
    };

    #[inline]
    fn insert(&mut self, shape: u32, enc: u32, proto_oid: u32, ic_valid_epoch: u64) {
        if proto_oid != u32::MAX && self.epoch != ic_valid_epoch {
            for i in 0..2 {
                if self.proto_oids[i] != u32::MAX {
                    self.shapes[i] = u32::MAX;
                    self.encs[i] = 0;
                    self.proto_oids[i] = u32::MAX;
                }
            }
            self.epoch = ic_valid_epoch;
        }
        if self.shapes[0] == shape {
            self.encs[0] = enc;
            self.proto_oids[0] = proto_oid;
            return;
        }
        if self.shapes[1] == shape {
            self.shapes[1] = self.shapes[0];
            self.encs[1] = self.encs[0];
            self.proto_oids[1] = self.proto_oids[0];
            self.shapes[0] = shape;
            self.encs[0] = enc;
            self.proto_oids[0] = proto_oid;
            return;
        }
        self.shapes[1] = self.shapes[0];
        self.encs[1] = self.encs[0];
        self.proto_oids[1] = self.proto_oids[0];
        self.shapes[0] = shape;
        self.encs[0] = enc;
        self.proto_oids[0] = proto_oid;
    }
}

#[derive(Clone, Copy)]
struct HelperIds {
    add: FuncId,
    sub: FuncId,
    mul: FuncId,
    div: FuncId,
    rem: FuncId,
    lt: FuncId,
    lte: FuncId,
    strict_eq: FuncId,
    abstract_eq: FuncId,
    is_truthy: FuncId,
    to_i32: FuncId,
    to_f64: FuncId,
    inc_dec: FuncId,
    neg_slow: FuncId,
    get_global: FuncId,
    set_global: FuncId,
    get_prop: FuncId,
    set_prop: FuncId,
    define_prop: FuncId,
    get_elem: FuncId,
    set_elem: FuncId,
    get_length: FuncId,
    load_const: FuncId,
    load_str_const: FuncId,
    new_object_literal: FuncId,
    new_array: FuncId,
    call: FuncId,
    construct_fill_ic: FuncId,
    concat_str: FuncId,
    js_typeof: FuncId,
    create_closure: FuncId,
    deopt_interp: FuncId,
    deopt_interp2: FuncId,
    throw_stack_overflow: FuncId,
    resolve_ta_view: FuncId,
    resolve_dv_view: FuncId,
    map_get_fast: FuncId,
    map_has_fast: FuncId,
    map_set_fast: FuncId,
    set_has_fast: FuncId,
    set_add_fast: FuncId,
    weak_map_get_fast: FuncId,
    weak_map_has_fast: FuncId,
    weak_map_set_fast: FuncId,
    get_own_str_prop_slot: FuncId,
    get_str_elem_fill_ic: FuncId,
    set_str_elem_fill_ic: FuncId,
    set_own_str_prop: FuncId,
    refill_obj_slab: FuncId,
    resolve_obj_lit_shape: FuncId,
    get_prop_fill_ic: FuncId,
    set_prop_fill_ic: FuncId,
    get_prop_fill_proto_cell: FuncId,
    iter_init: FuncId,
    iter_next: FuncId,
    iter_close: FuncId,
    create_closure_with_cells: FuncId,
    check_interrupt: FuncId,
    str_length_fast: FuncId,
    str_char_code_at_fast: FuncId,
    str_code_point_at_fast: FuncId,
    str_char_at_fast: FuncId,
    str_slice_fast: FuncId,
    str_substring_fast: FuncId,
    str_trim_fast: FuncId,
    str_to_lower_fast: FuncId,
    str_starts_with_fast: FuncId,
    str_starts_with_const_fast: FuncId,
    str_ends_with_fast: FuncId,
    str_ends_with_const_fast: FuncId,
    str_eq_const_fast: FuncId,
    str_index_of_fast: FuncId,
    str_replace_all_fast: FuncId,
    str_replace_all3_fast: FuncId,
    arr_join_fast: FuncId,
    arr_push1_fast: FuncId,
    arr_pop_fast: FuncId,
    arr_is_array_fast: FuncId,
    regexp_test_fast: FuncId,
    regexp_exec_fast: FuncId,
    object_keys_fast: FuncId,
    reflect_own_keys_fast: FuncId,
    materialize_array_iter: FuncId,
    str_cmp_fast: FuncId,
    arr_filter_map_reduce_fast: FuncId,
    gc_safepoint_prepare: FuncId,
    // v0.6 full-opcode & try/catch helpers
    throw: FuncId,
    typeof_global: FuncId,
    pow: FuncId,
    op_in: FuncId,
    instanceof_fill_ic: FuncId,
    array_push: FuncId,
    array_spread: FuncId,
    object_spread: FuncId,
    delete_prop: FuncId,
    delete_elem: FuncId,
    call_spread: FuncId,
    construct_spread: FuncId,
    for_in_keys: FuncId,
    require_object_coercible: FuncId,
    create_class: FuncId,
    define_method: FuncId,
    define_computed_prop: FuncId,
    pack_rest_args: FuncId,
    take_pending_exception: FuncId,
    is_sandbox_terminated: FuncId,
}

#[derive(Clone, Copy)]
struct HelperRefs {
    add: FuncRef,
    sub: FuncRef,
    mul: FuncRef,
    div: FuncRef,
    rem: FuncRef,
    lt: FuncRef,
    lte: FuncRef,
    strict_eq: FuncRef,
    abstract_eq: FuncRef,
    is_truthy: FuncRef,
    to_i32: FuncRef,
    to_f64: FuncRef,
    inc_dec: FuncRef,
    neg_slow: FuncRef,
    get_global: FuncRef,
    set_global: FuncRef,
    get_prop: FuncRef,
    set_prop: FuncRef,
    define_prop: FuncRef,
    get_elem: FuncRef,
    set_elem: FuncRef,
    get_length: FuncRef,
    load_const: FuncRef,
    load_str_const: FuncRef,
    new_object_literal: FuncRef,
    new_array: FuncRef,
    call: FuncRef,
    construct_fill_ic: FuncRef,
    concat_str: FuncRef,
    js_typeof: FuncRef,
    create_closure: FuncRef,
    #[allow(dead_code)]
    deopt_interp: FuncRef,
    throw_stack_overflow: FuncRef,
    resolve_ta_view: FuncRef,
    resolve_dv_view: FuncRef,
    map_get_fast: FuncRef,
    map_has_fast: FuncRef,
    map_set_fast: FuncRef,
    set_has_fast: FuncRef,
    set_add_fast: FuncRef,
    weak_map_get_fast: FuncRef,
    weak_map_has_fast: FuncRef,
    weak_map_set_fast: FuncRef,
    #[allow(dead_code)]
    get_own_str_prop_slot: FuncRef,
    get_str_elem_fill_ic: FuncRef,
    set_str_elem_fill_ic: FuncRef,
    #[allow(dead_code)]
    set_own_str_prop: FuncRef,
    refill_obj_slab: FuncRef,
    resolve_obj_lit_shape: FuncRef,
    get_prop_fill_ic: FuncRef,
    set_prop_fill_ic: FuncRef,
    get_prop_fill_proto_cell: FuncRef,
    iter_init: FuncRef,
    iter_next: FuncRef,
    iter_close: FuncRef,
    create_closure_with_cells: FuncRef,
    check_interrupt: FuncRef,
    str_length_fast: FuncRef,
    str_char_code_at_fast: FuncRef,
    str_code_point_at_fast: FuncRef,
    str_char_at_fast: FuncRef,
    str_slice_fast: FuncRef,
    str_substring_fast: FuncRef,
    str_trim_fast: FuncRef,
    str_to_lower_fast: FuncRef,
    str_starts_with_fast: FuncRef,
    str_starts_with_const_fast: FuncRef,
    str_ends_with_fast: FuncRef,
    str_ends_with_const_fast: FuncRef,
    str_eq_const_fast: FuncRef,
    str_index_of_fast: FuncRef,
    str_replace_all_fast: FuncRef,
    str_replace_all3_fast: FuncRef,
    arr_join_fast: FuncRef,
    arr_push1_fast: FuncRef,
    arr_pop_fast: FuncRef,
    arr_is_array_fast: FuncRef,
    regexp_test_fast: FuncRef,
    regexp_exec_fast: FuncRef,
    object_keys_fast: FuncRef,
    reflect_own_keys_fast: FuncRef,
    materialize_array_iter: FuncRef,
    str_cmp_fast: FuncRef,
    arr_filter_map_reduce_fast: FuncRef,
    gc_safepoint_prepare: FuncRef,
    // v0.6 full-opcode & try/catch helpers
    throw: FuncRef,
    typeof_global: FuncRef,
    pow: FuncRef,
    op_in: FuncRef,
    instanceof_fill_ic: FuncRef,
    array_push: FuncRef,
    array_spread: FuncRef,
    object_spread: FuncRef,
    delete_prop: FuncRef,
    delete_elem: FuncRef,
    call_spread: FuncRef,
    construct_spread: FuncRef,
    for_in_keys: FuncRef,
    require_object_coercible: FuncRef,
    create_class: FuncRef,
    define_method: FuncRef,
    define_computed_prop: FuncRef,
    pack_rest_args: FuncRef,
    take_pending_exception: FuncRef,
    is_sandbox_terminated: FuncRef,
}

impl HelperIds {
    fn import_into(&self, module: &mut JITModule, func: &mut cranelift_codegen::ir::Function) -> HelperRefs {
        HelperRefs {
            add: module.declare_func_in_func(self.add, func),
            sub: module.declare_func_in_func(self.sub, func),
            mul: module.declare_func_in_func(self.mul, func),
            div: module.declare_func_in_func(self.div, func),
            rem: module.declare_func_in_func(self.rem, func),
            lt: module.declare_func_in_func(self.lt, func),
            lte: module.declare_func_in_func(self.lte, func),
            strict_eq: module.declare_func_in_func(self.strict_eq, func),
            abstract_eq: module.declare_func_in_func(self.abstract_eq, func),
            is_truthy: module.declare_func_in_func(self.is_truthy, func),
            to_i32: module.declare_func_in_func(self.to_i32, func),
            to_f64: module.declare_func_in_func(self.to_f64, func),
            inc_dec: module.declare_func_in_func(self.inc_dec, func),
            neg_slow: module.declare_func_in_func(self.neg_slow, func),
            get_global: module.declare_func_in_func(self.get_global, func),
            set_global: module.declare_func_in_func(self.set_global, func),
            get_prop: module.declare_func_in_func(self.get_prop, func),
            set_prop: module.declare_func_in_func(self.set_prop, func),
            define_prop: module.declare_func_in_func(self.define_prop, func),
            get_elem: module.declare_func_in_func(self.get_elem, func),
            set_elem: module.declare_func_in_func(self.set_elem, func),
            get_length: module.declare_func_in_func(self.get_length, func),
            load_const: module.declare_func_in_func(self.load_const, func),
            load_str_const: module.declare_func_in_func(self.load_str_const, func),
            new_object_literal: module.declare_func_in_func(self.new_object_literal, func),
            new_array: module.declare_func_in_func(self.new_array, func),
            call: module.declare_func_in_func(self.call, func),
            construct_fill_ic: module.declare_func_in_func(self.construct_fill_ic, func),
            concat_str: module.declare_func_in_func(self.concat_str, func),
            js_typeof: module.declare_func_in_func(self.js_typeof, func),
            create_closure: module.declare_func_in_func(self.create_closure, func),
            deopt_interp: module.declare_func_in_func(self.deopt_interp, func),
            throw_stack_overflow: module.declare_func_in_func(self.throw_stack_overflow, func),
            resolve_ta_view: module.declare_func_in_func(self.resolve_ta_view, func),
            resolve_dv_view: module.declare_func_in_func(self.resolve_dv_view, func),
            map_get_fast: module.declare_func_in_func(self.map_get_fast, func),
            map_has_fast: module.declare_func_in_func(self.map_has_fast, func),
            map_set_fast: module.declare_func_in_func(self.map_set_fast, func),
            set_has_fast: module.declare_func_in_func(self.set_has_fast, func),
            set_add_fast: module.declare_func_in_func(self.set_add_fast, func),
            weak_map_get_fast: module.declare_func_in_func(self.weak_map_get_fast, func),
            weak_map_has_fast: module.declare_func_in_func(self.weak_map_has_fast, func),
            weak_map_set_fast: module.declare_func_in_func(self.weak_map_set_fast, func),
            get_own_str_prop_slot: module.declare_func_in_func(self.get_own_str_prop_slot, func),
            get_str_elem_fill_ic: module.declare_func_in_func(self.get_str_elem_fill_ic, func),
            set_str_elem_fill_ic: module.declare_func_in_func(self.set_str_elem_fill_ic, func),
            set_own_str_prop: module.declare_func_in_func(self.set_own_str_prop, func),
            refill_obj_slab: module.declare_func_in_func(self.refill_obj_slab, func),
            resolve_obj_lit_shape: module.declare_func_in_func(self.resolve_obj_lit_shape, func),
            get_prop_fill_ic: module.declare_func_in_func(self.get_prop_fill_ic, func),
            set_prop_fill_ic: module.declare_func_in_func(self.set_prop_fill_ic, func),
            get_prop_fill_proto_cell: module
                .declare_func_in_func(self.get_prop_fill_proto_cell, func),
            iter_init: module.declare_func_in_func(self.iter_init, func),
            iter_next: module.declare_func_in_func(self.iter_next, func),
            iter_close: module.declare_func_in_func(self.iter_close, func),
            create_closure_with_cells: module
                .declare_func_in_func(self.create_closure_with_cells, func),
            check_interrupt: module.declare_func_in_func(self.check_interrupt, func),
            str_length_fast: module.declare_func_in_func(self.str_length_fast, func),
            str_char_code_at_fast: module.declare_func_in_func(self.str_char_code_at_fast, func),
            str_code_point_at_fast: module.declare_func_in_func(self.str_code_point_at_fast, func),
            str_char_at_fast: module.declare_func_in_func(self.str_char_at_fast, func),
            str_slice_fast: module.declare_func_in_func(self.str_slice_fast, func),
            str_substring_fast: module.declare_func_in_func(self.str_substring_fast, func),
            str_trim_fast: module.declare_func_in_func(self.str_trim_fast, func),
            str_to_lower_fast: module.declare_func_in_func(self.str_to_lower_fast, func),
            str_starts_with_fast: module.declare_func_in_func(self.str_starts_with_fast, func),
            str_starts_with_const_fast: module
                .declare_func_in_func(self.str_starts_with_const_fast, func),
            str_ends_with_fast: module.declare_func_in_func(self.str_ends_with_fast, func),
            str_ends_with_const_fast: module
                .declare_func_in_func(self.str_ends_with_const_fast, func),
            str_eq_const_fast: module.declare_func_in_func(self.str_eq_const_fast, func),
            str_index_of_fast: module.declare_func_in_func(self.str_index_of_fast, func),
            str_replace_all_fast: module.declare_func_in_func(self.str_replace_all_fast, func),
            str_replace_all3_fast: module.declare_func_in_func(self.str_replace_all3_fast, func),
            arr_join_fast: module.declare_func_in_func(self.arr_join_fast, func),
            arr_push1_fast: module.declare_func_in_func(self.arr_push1_fast, func),
            arr_pop_fast: module.declare_func_in_func(self.arr_pop_fast, func),
            arr_is_array_fast: module.declare_func_in_func(self.arr_is_array_fast, func),
            regexp_test_fast: module.declare_func_in_func(self.regexp_test_fast, func),
            regexp_exec_fast: module.declare_func_in_func(self.regexp_exec_fast, func),
            object_keys_fast: module.declare_func_in_func(self.object_keys_fast, func),
            reflect_own_keys_fast: module.declare_func_in_func(self.reflect_own_keys_fast, func),
            materialize_array_iter: module.declare_func_in_func(self.materialize_array_iter, func),
            str_cmp_fast: module.declare_func_in_func(self.str_cmp_fast, func),
            arr_filter_map_reduce_fast: module
                .declare_func_in_func(self.arr_filter_map_reduce_fast, func),
            gc_safepoint_prepare: module.declare_func_in_func(self.gc_safepoint_prepare, func),
            throw: module.declare_func_in_func(self.throw, func),
            typeof_global: module.declare_func_in_func(self.typeof_global, func),
            pow: module.declare_func_in_func(self.pow, func),
            op_in: module.declare_func_in_func(self.op_in, func),
            instanceof_fill_ic: module.declare_func_in_func(self.instanceof_fill_ic, func),
            array_push: module.declare_func_in_func(self.array_push, func),
            array_spread: module.declare_func_in_func(self.array_spread, func),
            object_spread: module.declare_func_in_func(self.object_spread, func),
            delete_prop: module.declare_func_in_func(self.delete_prop, func),
            delete_elem: module.declare_func_in_func(self.delete_elem, func),
            call_spread: module.declare_func_in_func(self.call_spread, func),
            construct_spread: module.declare_func_in_func(self.construct_spread, func),
            for_in_keys: module.declare_func_in_func(self.for_in_keys, func),
            require_object_coercible: module
                .declare_func_in_func(self.require_object_coercible, func),
            create_class: module.declare_func_in_func(self.create_class, func),
            define_method: module.declare_func_in_func(self.define_method, func),
            define_computed_prop: module.declare_func_in_func(self.define_computed_prop, func),
            pack_rest_args: module.declare_func_in_func(self.pack_rest_args, func),
            take_pending_exception: module
                .declare_func_in_func(self.take_pending_exception, func),
            is_sandbox_terminated: module.declare_func_in_func(self.is_sandbox_terminated, func),
        }
    }
}

/// Hard upper bound on direct JIT recursion depth (matching interpreter `MAX_CALL_DEPTH`).
const MAX_JIT_CALL_DEPTH: usize = 4096;

/// Native stack budget for recursive JIT frames so deep recursion cleanly throws `RangeError`
/// even on 2 MiB Rust worker/test threads without ever hitting the OS stack guard page.
const JIT_STACK_BUDGET_BYTES: usize = 768 * 1024;

/// Compile-time exact byte offsets of JIT-accessed `Vm` fields (`#[repr(C)]`).
const VM_JIT_DEPTH_OFFSET: i32 = std::mem::offset_of!(Vm, jit_depth) as i32;
const VM_JIT_CLOSURE_OBJ_OFFSET: i32 = std::mem::offset_of!(Vm, jit_closure_obj) as i32;
const VM_JIT_CLOSURE_UV_PTR_OFFSET: i32 = std::mem::offset_of!(Vm, jit_closure_uv_ptr) as i32;
const VM_UPVALUES_PTR_OFFSET: i32 = std::mem::offset_of!(Vm, upvalues_ptr) as i32;
const VM_CLOSURE_HEADERS_PTR_OFFSET: i32 = std::mem::offset_of!(Vm, closure_headers_ptr) as i32;
const VM_REGS_PTR_OFFSET: i32 = std::mem::offset_of!(Vm, regs_ptr) as i32;
const VM_JIT_FREE_BUF_PTR_OFFSET: i32 = std::mem::offset_of!(Vm, jit_free_buf_ptr) as i32;
const VM_JIT_FREE_BUF_LEN_OFFSET: i32 = std::mem::offset_of!(Vm, jit_free_buf_len) as i32;
const VM_INTERRUPT_WORD_PTR_OFFSET: i32 = std::mem::offset_of!(Vm, interrupt_word_ptr) as i32;
const VM_EFFECTIVE_MAX_CALL_DEPTH_OFFSET: i32 =
    std::mem::offset_of!(Vm, effective_max_call_depth) as i32;
const VM_GC_REQUESTED_OFFSET: i32 = std::mem::offset_of!(Vm, gc_requested) as i32;
const VM_JIT_ENTRY_FLAGS_PTR_OFFSET: i32 =
    std::mem::offset_of!(Vm, jit_entry_flags_ptr) as i32;
const VM_TYPEOF_STR_BITS_OFFSET: i32 = std::mem::offset_of!(Vm, typeof_str_bits) as i32;
const VM_HAS_SPARSE_ARRAYS_OFFSET: i32 = std::mem::offset_of!(Vm, has_sparse_arrays) as i32;
const VM_IC_VALID_EPOCH_OFFSET: i32 = std::mem::offset_of!(Vm, ic_valid_epoch) as i32;
const VM_PROP_STUB_CACHE_PTR_OFFSET: i32 = std::mem::offset_of!(Vm, prop_stub_cache_ptr) as i32;
const VM_PROP_STUB_EPOCH_OFFSET: i32 = std::mem::offset_of!(Vm, prop_stub_epoch) as i32;
const VM_CURRENT_NEW_TARGET_OFFSET: i32 = std::mem::offset_of!(Vm, current_new_target) as i32;
const VM_STRINGS_PTR_OFFSET: i32 = std::mem::offset_of!(Vm, strings_ptr) as i32;
const VM_ASCII_CHAR_SIDS_PTR_OFFSET: i32 = VM_ASCII_CHAR_SIDS_PTR_OFF as i32;
const VM_ARRAY_ITER_CLEAN_EPOCH_OFFSET: i32 = VM_ARRAY_ITER_CLEAN_EPOCH_OFF as i32;
/// Bit 6 of `JsObject.flags`: object is a JS Iterator (must match `kodra_vm::builtins::FLAG_IS_ITERATOR`).
const FLAG_IS_ITERATOR: u8 = 1 << 6;

/// Conservative depth limit for generic indirect JIT-to-JIT closure calls (falls back to `h.call`
/// above this threshold so deep recursion still hits the exact `MAX_REENTRANT_JIT_DEPTH` check).
const MAX_GENERIC_JIT_CALL_DEPTH: usize = 512;

const _: () = assert!(std::mem::size_of::<UpvalueState>() == 16);
const _: () = assert!(std::mem::size_of::<ClosureHeader>() == 16);
const _: () = assert!(std::mem::offset_of!(ClosureHeader, chunk_idx) == 0);
const _: () = assert!(std::mem::offset_of!(ClosureHeader, uv_ptr) == 8);
const _: () = assert!(std::mem::size_of::<kodra_vm::heap::JsObject>() == 64);
const _: () = assert!(std::mem::offset_of!(kodra_vm::heap::JsObject, shape) == 0);
const _: () = assert!(std::mem::offset_of!(kodra_vm::heap::JsObject, kind) == 4);
const _: () = assert!(std::mem::offset_of!(kodra_vm::heap::JsObject, flags) == 5);
const _: () = assert!(std::mem::offset_of!(kodra_vm::heap::JsObject, slot_len) == 6);
const _: () = assert!(std::mem::offset_of!(kodra_vm::heap::JsObject, extra) == 8);
const _: () = assert!(std::mem::offset_of!(kodra_vm::heap::JsObject, overflow) == 12);
const _: () = assert!(std::mem::offset_of!(kodra_vm::heap::JsObject, inline_slots) == 16);
const _: () = assert!(kodra_vm::ObjKind::Plain as u8 == 0);
const _: () = assert!(kodra_vm::ObjKind::Closure as u8 == 2);
const _: () = assert!(kodra_vm::ObjKind::NativeFn as u8 == 3);
const _: () = assert!(kodra_vm::ObjKind::BoundFn as u8 == 4);
const _: () = assert!(kodra_vm::ObjKind::Proxy as u8 == 16);
const _: () = assert!(kodra_vm::FLAG_HAS_OWN_META == 0x80);
const _: () = assert!(std::mem::size_of::<PropStubEntry>() == 16);
const _: () = assert!(std::mem::offset_of!(PropStubEntry, shape_id) == 0);
const _: () = assert!(std::mem::offset_of!(PropStubEntry, atom_id) == 4);
const _: () = assert!(std::mem::offset_of!(PropStubEntry, enc) == 8);
const _: () = assert!(std::mem::offset_of!(PropStubEntry, proto_oid) == 12);
const _: () = assert!(std::mem::size_of::<InstanceofIcCell>() == 24);
const _: () = assert!(std::mem::offset_of!(InstanceofIcCell, lhs_shape) == 0);
const _: () = assert!(std::mem::offset_of!(InstanceofIcCell, rhs_oid) == 4);
const _: () = assert!(std::mem::offset_of!(InstanceofIcCell, target_proto) == 8);
const _: () = assert!(std::mem::offset_of!(InstanceofIcCell, result) == 12);
const _: () = assert!(std::mem::offset_of!(InstanceofIcCell, epoch) == 16);
const _: () = assert!(std::mem::size_of::<ConstructIcCell>() == 24);
const _: () = assert!(std::mem::offset_of!(ConstructIcCell, ctor_oid) == 0);
const _: () = assert!(std::mem::offset_of!(ConstructIcCell, instance_shape) == 4);
const _: () = assert!(std::mem::offset_of!(ConstructIcCell, ctor_chunk_idx) == 8);
const _: () = assert!(std::mem::offset_of!(ConstructIcCell, direct_ok) == 12);
const _: () = assert!(std::mem::offset_of!(ConstructIcCell, epoch) == 16);

fn max_jit_depth_for_frame(est_frame_bytes: usize) -> usize {
    (JIT_STACK_BUDGET_BYTES / est_frame_bytes.max(64)).clamp(128, MAX_JIT_CALL_DEPTH)
}

fn max_jit_depth_for_boxed_chunk(chunk: &Chunk) -> usize {
    let mut max_buf_vals = 8usize;
    for ins in &chunk.code {
        match ins.op {
            Op::Call | Op::CallThis | Op::Construct | Op::NewObjectLiteral => {
                max_buf_vals = max_buf_vals.max(ins.flags as usize);
            }
            Op::NewArray | Op::ConcatStr => {
                max_buf_vals = max_buf_vals.max(ins.b as usize);
            }
            _ => {}
        }
    }
    let est_frame_bytes = 128 + (chunk.max_regs as usize) * 8 + max_buf_vals * 8;
    max_jit_depth_for_frame(est_frame_bytes)
}

fn max_jit_depth_for_i32_chunk(chunk: &Chunk) -> usize {
    let est_frame_bytes = 64 + (chunk.max_regs as usize) * 4;
    max_jit_depth_for_frame(est_frame_bytes)
}

/// Throws `RangeError: Maximum call stack size exceeded` cleanly from JIT code when direct
/// native recursion reaches the safe depth limit.
extern "C" fn jit_throw_stack_overflow(vm: *mut Vm) -> u64 {
    let vm = unsafe { &mut *vm };
    let err = vm.throw_range_error("Maximum call stack size exceeded");
    vm.sync_jit_ptrs();
    vm.pending_exception_bits = err.bits();
    JIT_EXCEPTION_BITS
}

/// Zero-clone, non-mutating-to-objects string constant loader for JIT code.
/// Delegates to `jit_helpers::jit_load_const` so `vm.const_cache` is hit in O(1) with zero
/// repeated string allocations on hot loop-free functions (never mutates `objects`/`arrays`).
extern "C" fn jit_load_str_const(vm: *mut Vm, chunk_idx: u32, const_idx: u32) -> u64 {
    jit_helpers::jit_load_const(vm, chunk_idx, const_idx)
}

/// Resolves a cold `ObjectLiteralSite`'s target shape once at runtime and caches it in the
/// site's pinned `site_shape_cell` so all subsequent allocations run through the inline slab.
/// Never reallocates `vm.heap.objects` or invalidates JIT caches.
extern "C" fn jit_resolve_obj_lit_shape(
    vm: *mut Vm,
    chunk_idx: u32,
    site_idx: u32,
    cell_ptr: *mut u32,
) -> u32 {
    let vm = unsafe { &mut *vm };
    let mut shape =
        vm.program.chunks[chunk_idx as usize].obj_sites[site_idx as usize].cached_shape_id;
    if shape == u32::MAX {
        let keys = vm.program.chunks[chunk_idx as usize].obj_sites[site_idx as usize]
            .keys
            .clone();
        shape = vm.heap.shapes.shape_for_keys(vm.heap.object_proto, &keys);
        vm.program.chunks[chunk_idx as usize].obj_sites[site_idx as usize].cached_shape_id = shape;
    }
    unsafe {
        *cell_ptr = shape;
    }
    shape
}

/// Slow-path `GetProp` helper that populates a pinned 2-way MRU `JitPropIcCell` AND the
/// VM-wide `PropStubCache` for ALL FOUR clean cases on any non-Proxy/ModuleNamespace object:
/// 1. Own inline slot (`enc = 16 + slot*8`, `proto_oid = u32::MAX`)
/// 2. Own overflow slot (`enc = 0x8000_0000 | ov_idx`, `proto_oid = u32::MAX`)
/// 3. Clean prototype inline/overflow slot (`enc` bit 30 = 1, `proto_oid = owner_oid`, guarded by `vm.ic_valid_epoch`)
/// 4. Clean negative lookup -> `undefined` (`enc = 0x4000_0000`, `proto_oid = PROP_STUB_MISSING`, guarded by `vm.ic_valid_epoch`).
extern "C" fn jit_get_prop_fill_ic(
    vm: *mut Vm,
    obj: u64,
    ic_idx: u32,
    site: u64,
    cell_ptr: *mut JitPropIcCell,
) -> u64 {
    let res = jit_helpers::jit_get_prop_at(vm, obj, ic_idx, site);
    if res == JIT_EXCEPTION_BITS {
        return res;
    }
    let vm_ref = unsafe { &mut *vm };
    if let Some(oid) = Value::from_bits(obj).as_obj_id() {
        let hdr = vm_ref.heap.objects[oid as usize];
        if (hdr.kind as u8) < (kodra_vm::ObjKind::Proxy as u8)
            && !vm_ref.heap.shapes.get(hdr.shape).has_own_accessor
        {
            let chunk_idx = (site >> 32) as usize;
            let atom = vm_ref.program.chunks[chunk_idx].prop_ics[ic_idx as usize].atom;
            let is_virtual = matches!(
                atom,
                kodra_ast::atoms::LENGTH
                    | kodra_ast::atoms::NAME
                    | kodra_ast::atoms::SIZE
                    | kodra_ast::atoms::LAST_INDEX
            );
            if is_virtual && hdr.kind != kodra_vm::ObjKind::Plain {
                return res;
            }
            let (is_priv, starts_digit) = {
                let s = vm_ref.interner.resolve(atom);
                (
                    s.starts_with("__kodra_priv_"),
                    s.as_bytes().first().is_some_and(u8::is_ascii_digit),
                )
            };
            if is_priv || starts_digit {
                return res;
            }
            let cell = unsafe { &mut *cell_ptr };
            let ic_epoch = vm_ref.ic_valid_epoch;
            if let Some(slot) = vm_ref.heap.shapes.get(hdr.shape).lookup(atom) {
                let enc = if (slot as usize) < INLINE_SLOTS {
                    16u32 + (slot as u32) * 8
                } else {
                    let ov_idx = (slot as usize) - INLINE_SLOTS;
                    if ov_idx <= 0x3FFF_FFFF {
                        0x8000_0000u32 | (ov_idx as u32)
                    } else {
                        return res;
                    }
                };
                cell.insert(hdr.shape, enc, u32::MAX, ic_epoch);
                vm_ref.record_prop_stub(hdr.kind, hdr.shape, atom, slot, oid, oid);
                return res;
            }
            if !is_virtual {
                let mut cur = vm_ref.heap.shapes.get(hdr.shape).proto;
                let mut depth = 0usize;
                while cur != u32::MAX && depth < 64 {
                    let co = vm_ref.heap.objects[cur as usize];
                    if matches!(
                        co.kind,
                        kodra_vm::ObjKind::Proxy
                            | kodra_vm::ObjKind::ModuleNamespace
                            | kodra_vm::ObjKind::TypedArray
                    ) {
                        return res;
                    }
                    if !vm_ref.heap.accessors.is_empty()
                        && vm_ref.heap.accessors.contains_key(&(cur, atom))
                    {
                        return res;
                    }
                    vm_ref.heap.mark_as_proto(cur);
                    if let Some(slot) = vm_ref.heap.shapes.get(co.shape).lookup(atom) {
                        let enc = if (slot as usize) < INLINE_SLOTS {
                            0x4000_0000u32 | (16u32 + (slot as u32) * 8)
                        } else {
                            let ov_idx = (slot as usize) - INLINE_SLOTS;
                            if ov_idx <= 0x3FFF_FFFF {
                                0xC000_0000u32 | (ov_idx as u32)
                            } else {
                                return res;
                            }
                        };
                        cell.insert(hdr.shape, enc, cur, vm_ref.ic_valid_epoch);
                        vm_ref.record_prop_stub(hdr.kind, hdr.shape, atom, slot, cur, oid);
                        return res;
                    }
                    cur = vm_ref.heap.shapes.get(co.shape).proto;
                    depth += 1;
                }
                if cur == u32::MAX
                    && hdr.kind != kodra_vm::ObjKind::TypedArray
                    && res == Value::UNDEFINED.bits()
                    && vm_ref.proto_chain_is_clean_missing(oid, atom)
                {
                    cell.insert(
                        hdr.shape,
                        0x4000_0000u32,
                        PROP_STUB_MISSING,
                        vm_ref.ic_valid_epoch,
                    );
                    if vm_ref.missing_stub_enabled {
                        vm_ref.record_prop_stub_missing(hdr.kind, hdr.shape, atom);
                    }
                }
            }
        }
    }
    res
}

/// Slow-path `SetProp` helper that populates a pinned 40-byte 2-way MRU `JitSetPropIcCell`
/// supporting ALL THREE cases inline on writable `ObjKind::Plain` objects:
/// 1. Own inline overwrite (`bit 31 == 0 && bit 30 == 0`: `off = 16 + slot * 8`)
/// 2. Own overflow overwrite (`bit 31 == 1`: `off = 0x8000_0000 | ((slot - 6) * 8)`)
/// 3. Inline shape transition `old_shape -> new_shape` (`bit 30 == 1`, guarded by `vm.proto_epoch`,
///    strictly verified with Bug C2 `proto_chain_clean_for_transition` and `hdr.slot_len == slot + 1`).
extern "C" fn jit_set_prop_fill_ic(
    vm: *mut Vm,
    obj: u64,
    val: u64,
    ic_idx: u32,
    site: u64,
    cell_ptr: *mut JitSetPropIcCell,
) -> u64 {
    let pre_info = {
        let vm_ref = unsafe { &*vm };
        Value::from_bits(obj).as_obj_id().and_then(|oid| {
            if oid == vm_ref.global_obj {
                return None;
            }
            let hdr = vm_ref.heap.objects.get(oid as usize)?;
            (hdr.kind == kodra_vm::ObjKind::Plain
                && (hdr.flags & pic::SET_PROP_FORBIDDEN_FLAGS) == 0)
                .then_some((oid, hdr.shape))
        })
    };
    let res = jit_helpers::jit_set_prop_at(vm, obj, val, ic_idx, site);
    if res == JIT_EXCEPTION_BITS {
        return res;
    }
    let vm_ref = unsafe { &*vm };
    let Some((oid, old_shape)) = pre_info else {
        return res;
    };
    let hdr = vm_ref.heap.objects[oid as usize];
    if hdr.kind != kodra_vm::ObjKind::Plain || (hdr.flags & pic::SET_PROP_FORBIDDEN_FLAGS) != 0 {
        return res;
    }
    let chunk_idx = (site >> 32) as usize;
    let atom = vm_ref.program.chunks[chunk_idx].prop_ics[ic_idx as usize].atom;
    if vm_ref.interner.resolve(atom) == "__proto__" {
        return res;
    }
    if !vm_ref.heap.accessors.is_empty() && vm_ref.heap.accessors.contains_key(&(oid, atom)) {
        return res;
    }
    let cell = unsafe { &mut *cell_ptr };
    if hdr.shape == old_shape {
        let sh = vm_ref.heap.shapes.get(hdr.shape);
        if !sh.has_own_accessor {
            if let Some(slot) = sh.lookup(atom) {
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
                cell.insert_mru(old_shape, old_shape, enc, 0);
            }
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
                    cell.insert_mru(old_shape, hdr.shape, enc, vm_ref.proto_epoch);
                }
            }
        }
    }
    res
}

/// Slow-path `GetProp` helper for monomorphic `BoxedFusedCallKind::Proto` sites: populates a
/// 4-slot self-healing MRU runtime shape cache (`[u32; 4]`) whenever a new receiver shape resolves
/// cleanly along the unmodified prototype chain to the exact `expected_fn_bits` method closure.
extern "C" fn jit_get_prop_fill_proto_cell(
    vm: *mut Vm,
    obj: u64,
    ic_idx: u32,
    site: u64,
    expected_fn_bits: u64,
    expected_proto_epoch: u64,
    cell_ptr: *mut u32,
) -> u64 {
    let res = jit_helpers::jit_get_prop_at(vm, obj, ic_idx, site);
    if res == JIT_EXCEPTION_BITS || res != expected_fn_bits {
        return res;
    }
    let vm_ref = unsafe { &*vm };
    if vm_ref.proto_epoch != expected_proto_epoch {
        return res;
    }
    if let Some(oid) = Value::from_bits(obj).as_obj_id() {
        let hdr = vm_ref.heap.objects[oid as usize];
        if hdr.kind != kodra_vm::ObjKind::Proxy
            && hdr.kind != kodra_vm::ObjKind::ModuleNamespace
            && hdr.shape != u32::MAX
        {
            let chunk_idx = (site >> 32) as usize;
            let atom = vm_ref.program.chunks[chunk_idx].prop_ics[ic_idx as usize].atom;
            if let Some((_, _, fn_val)) = pic::resolve_proto_prop_for_shape(vm_ref, hdr.shape, atom)
            {
                if fn_val.bits() == expected_fn_bits {
                    let cell = unsafe { &mut *(cell_ptr as *mut [u32; 4]) };
                    if !cell.contains(&hdr.shape) {
                        cell[3] = cell[2];
                        cell[2] = cell[1];
                        cell[1] = cell[0];
                        cell[0] = hdr.shape;
                    }
                }
            }
        }
    }
    res
}

/// Exact `Op::DefineProp` semantics: defines an own property directly without invoking setters.
extern "C" fn jit_define_prop(
    vm: *mut Vm,
    obj: u64,
    val: u64,
    chunk_idx: u32,
    ic_idx: u32,
) {
    let vm = unsafe { &mut *vm };
    let atom = vm.program.chunks[chunk_idx as usize].prop_ics[ic_idx as usize].atom;
    if let Some(oid) = Value::from_bits(obj).as_obj_id() {
        vm.heap.set_own_prop(oid, atom, Value::from_bits(val));
        vm.note_proto_mutation(oid);
        vm.sync_jit_ptrs();
    }
}

/// Pure, non-throwing, non-mutating JS string lexicographical comparison (`-1` / `0` / `1`),
/// matching `Vm::try_lt_values` / `Vm::try_lte_values` (`str::cmp` / byte-slice `cmp`).
extern "C" fn jit_str_cmp_fast(vm: *const Vm, a: u64, b: u64) -> i32 {
    if a == b {
        return 0;
    }
    let (Some(sa), Some(sb)) = (Value::from_bits(a).as_str_id(), Value::from_bits(b).as_str_id())
    else {
        return 0;
    };
    let vm_ref = unsafe { &*vm };
    let js_a = unsafe { vm_ref.heap.strings.get_unchecked(sa as usize) };
    let js_b = unsafe { vm_ref.heap.strings.get_unchecked(sb as usize) };
    match js_a.as_bytes().cmp(js_b.as_bytes()) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
}

/// Checked relational comparison helpers (`<`, `<=`) that propagate ECMA-262 exceptions
/// (e.g. `Symbol` comparison or throwing `valueOf`/`toString`) back to Cranelift `exc_block`
/// via `-1` while keeping the fast unboxed `i32`/`f64` and string byte-slice paths untouched.
extern "C" fn jit_lt_checked(vm: *mut Vm, a: u64, b: u64) -> i32 {
    let va = Value::from_bits(a);
    let vb = Value::from_bits(b);
    if let (Some(sa), Some(sb)) = (va.as_str_id(), vb.as_str_id()) {
        if sa == sb {
            return 0;
        }
        let vm_ref = unsafe { &*vm };
        let js_a = unsafe { vm_ref.heap.strings.get_unchecked(sa as usize) };
        let js_b = unsafe { vm_ref.heap.strings.get_unchecked(sb as usize) };
        return i32::from(js_a.as_bytes() < js_b.as_bytes());
    }
    let vm = unsafe { &mut *vm };
    match vm.try_lt_values(va, vb) {
        Ok(flag) => {
            vm.sync_jit_ptrs();
            i32::from(flag)
        }
        Err(e) => {
            vm.sync_jit_ptrs();
            vm.pending_exception_bits = e.bits();
            -1
        }
    }
}

extern "C" fn jit_lte_checked(vm: *mut Vm, a: u64, b: u64) -> i32 {
    let va = Value::from_bits(a);
    let vb = Value::from_bits(b);
    if let (Some(sa), Some(sb)) = (va.as_str_id(), vb.as_str_id()) {
        if sa == sb {
            return 1;
        }
        let vm_ref = unsafe { &*vm };
        let js_a = unsafe { vm_ref.heap.strings.get_unchecked(sa as usize) };
        let js_b = unsafe { vm_ref.heap.strings.get_unchecked(sb as usize) };
        return i32::from(js_a.as_bytes() <= js_b.as_bytes());
    }
    let vm = unsafe { &mut *vm };
    match vm.try_lte_values(va, vb) {
        Ok(flag) => {
            vm.sync_jit_ptrs();
            i32::from(flag)
        }
        Err(e) => {
            vm.sync_jit_ptrs();
            vm.pending_exception_bits = e.bits();
            -1
        }
    }
}

/// Safe deoptimization trampoline for speculative side-effect-free kernels:
/// temporarily bypasses the chunk's JIT entry and re-executes cleanly in the interpreter
/// without producing duplicate stack frames.
extern "C" fn jit_deopt_interp(
    vm: *mut Vm,
    chunk_idx: u32,
    this_bits: u64,
    args_ptr: *const u64,
    argc: u32,
) -> u64 {
    let vm = unsafe { &mut *vm };
    let idx = chunk_idx as usize;
    let saved = vm.jit_entries[idx].take();
    let saved_fn1 = vm.jit_fn1_entries.get_mut(idx).and_then(Option::take);
    let saved_cmp2 = vm.jit_cmp2_entries.get_mut(idx).and_then(Option::take);
    let saved_osr = vm.jit_osr_entries.get_mut(idx).and_then(Option::take);
    let closure = vm.heap.alloc_closure(chunk_idx, Vec::new());
    let args = if argc == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(args_ptr as *const Value, argc as usize) }
    };
    let res = vm.deopt_run_closure(
        closure,
        idx,
        Value::from_bits(this_bits),
        args,
        "speculative_guard",
    );
    vm.jit_entries[idx] = saved;
    let retire_mono_fast = if saved.is_some() && (saved_fn1.is_some() || saved_cmp2.is_some()) {
        if vm.jit_deopt_counts.len() <= idx {
            vm.jit_deopt_counts.resize(idx + 1, 0);
        }
        vm.jit_deopt_counts[idx] = vm.jit_deopt_counts[idx].saturating_add(1);
        vm.jit_deopt_counts[idx] >= 4
    } else {
        false
    };
    if !retire_mono_fast {
        if let Some(slot) = vm.jit_fn1_entries.get_mut(idx) {
            *slot = saved_fn1;
        }
        if let Some(slot) = vm.jit_cmp2_entries.get_mut(idx) {
            *slot = saved_cmp2;
        }
    }
    if let Some(slot) = vm.jit_osr_entries.get_mut(idx) {
        *slot = saved_osr;
    }
    vm.sync_jit_ptrs();
    match res {
        Ok(v) => v.bits(),
        Err(e) => {
            vm.pending_exception_bits = e.bits();
            JIT_EXCEPTION_BITS
        }
    }
}

/// Zero-stack-slot 2-arg deopt trampoline for leaf `JitCmp2Fn` comparators (`compile_pure_obj_cmp2`).
extern "C" fn jit_deopt_interp2(vm: *mut Vm, chunk_idx: u32, a_bits: u64, b_bits: u64) -> u64 {
    let args = [a_bits, b_bits];
    jit_deopt_interp(vm, chunk_idx, Value::UNDEFINED.bits(), args.as_ptr(), 2)
}

fn build_jit_module(opt_level: &str, single_pass: bool) -> Result<(JITModule, HelperIds), String> {
    let mut flag_builder = settings::builder();
    flag_builder
        .set("opt_level", opt_level)
        .map_err(|e| e.to_string())?;
    if opt_level == "none" {
        flag_builder
            .set("enable_alias_analysis", "false")
            .map_err(|e| e.to_string())?;
        flag_builder
            .set("enable_licm", "false")
            .map_err(|e| e.to_string())?;
    }
    if single_pass {
        flag_builder
            .set("regalloc_algorithm", "single_pass")
            .map_err(|e| e.to_string())?;
    }
    flag_builder
        .set("use_colocated_libcalls", "false")
        .map_err(|e| e.to_string())?;
    flag_builder.set("is_pic", "false").map_err(|e| e.to_string())?;
    #[cfg(not(debug_assertions))]
    flag_builder
        .set("enable_verifier", "false")
        .map_err(|e| e.to_string())?;
    flag_builder
        .set("unwind_info", "false")
        .map_err(|e| e.to_string())?;
    flag_builder
        .set("enable_heap_access_spectre_mitigation", "false")
        .map_err(|e| e.to_string())?;
    flag_builder
        .set("enable_table_access_spectre_mitigation", "false")
        .map_err(|e| e.to_string())?;

    let isa_builder = cranelift_native::builder().map_err(|e| e.to_string())?;
    let isa = isa_builder
        .finish(settings::Flags::new(flag_builder))
        .map_err(|e| e.to_string())?;

    let mut jb = JITBuilder::with_isa(isa, cranelift_module::default_libcall_names());
    jb.symbol("kodra_jit_add", jit_helpers::jit_add as *const u8);
    jb.symbol("kodra_jit_sub", jit_helpers::jit_sub as *const u8);
    jb.symbol("kodra_jit_mul", jit_helpers::jit_mul as *const u8);
    jb.symbol("kodra_jit_div", jit_helpers::jit_div as *const u8);
    jb.symbol("kodra_jit_mod", jit_helpers::jit_mod as *const u8);
    jb.symbol("kodra_jit_lt", jit_lt_checked as *const u8);
    jb.symbol("kodra_jit_lte", jit_lte_checked as *const u8);
    jb.symbol("kodra_jit_strict_eq", jit_helpers::jit_strict_eq as *const u8);
    jb.symbol("kodra_jit_abstract_eq", jit_helpers::jit_abstract_eq as *const u8);
    jb.symbol("kodra_jit_is_truthy", jit_helpers::jit_is_truthy as *const u8);
    jb.symbol("kodra_jit_to_i32", jit_helpers::jit_to_i32 as *const u8);
    jb.symbol("kodra_jit_to_f64", jit_helpers::jit_to_f64 as *const u8);
    jb.symbol("kodra_jit_inc_dec", jit_helpers::jit_inc_dec as *const u8);
    jb.symbol("kodra_jit_neg_slow", jit_helpers::jit_neg_slow as *const u8);
    jb.symbol("kodra_jit_get_global", jit_helpers::jit_get_global_at as *const u8);
    jb.symbol("kodra_jit_set_global", jit_helpers::jit_set_global as *const u8);
    jb.symbol("kodra_jit_get_prop", jit_helpers::jit_get_prop_at as *const u8);
    jb.symbol("kodra_jit_set_prop", jit_helpers::jit_set_prop_at as *const u8);
    jb.symbol("kodra_jit_define_prop", jit_define_prop as *const u8);
    jb.symbol("kodra_jit_get_elem", jit_helpers::jit_get_elem as *const u8);
    jb.symbol("kodra_jit_set_elem", jit_helpers::jit_set_elem as *const u8);
    jb.symbol("kodra_jit_get_length", jit_helpers::jit_get_length as *const u8);
    jb.symbol("kodra_jit_load_const", jit_helpers::jit_load_const as *const u8);
    jb.symbol("kodra_jit_load_str_const", jit_load_str_const as *const u8);
    jb.symbol(
        "kodra_jit_new_object_literal",
        jit_helpers::jit_new_object_literal as *const u8,
    );
    jb.symbol(
        "kodra_jit_new_array",
        kodra_vm::jit_fastpaths::jit_new_array_fast as *const u8,
    );
    jb.symbol("kodra_jit_call", jit_helpers::jit_call_at as *const u8);
    jb.symbol(
        "kodra_jit_construct_fill_ic",
        kodra_vm::jit_fastpaths::jit_construct_fill_ic as *const u8,
    );
    jb.symbol("kodra_jit_concat_str", jit_helpers::jit_concat_str as *const u8);
    jb.symbol("kodra_jit_typeof", jit_helpers::jit_typeof as *const u8);
    jb.symbol(
        "kodra_jit_create_closure",
        jit_helpers::jit_create_closure as *const u8,
    );
    jb.symbol("kodra_jit_deopt_interp", jit_deopt_interp as *const u8);
    jb.symbol("kodra_jit_deopt_interp2", jit_deopt_interp2 as *const u8);
    jb.symbol(
        "kodra_jit_throw_stack_overflow",
        jit_throw_stack_overflow as *const u8,
    );
    jb.symbol(
        "kodra_jit_resolve_ta_view",
        typed_array::jit_resolve_ta_view as *const u8,
    );
    jb.symbol(
        "kodra_jit_resolve_dv_view",
        typed_array::jit_resolve_dv_view as *const u8,
    );
    jb.symbol(
        "kodra_jit_map_get_fast",
        kodra_vm::jit_fastpaths::jit_map_get_fast as *const u8,
    );
    jb.symbol(
        "kodra_jit_map_has_fast",
        kodra_vm::jit_fastpaths::jit_map_has_fast as *const u8,
    );
    jb.symbol(
        "kodra_jit_map_set_fast",
        kodra_vm::jit_fastpaths::jit_map_set_fast as *const u8,
    );
    jb.symbol(
        "kodra_jit_set_has_fast",
        kodra_vm::jit_fastpaths::jit_set_has_fast as *const u8,
    );
    jb.symbol(
        "kodra_jit_set_add_fast",
        kodra_vm::jit_fastpaths::jit_set_add_fast as *const u8,
    );
    jb.symbol(
        "kodra_jit_weak_map_get_fast",
        intrinsics::jit_weak_map_get_fast as *const u8,
    );
    jb.symbol(
        "kodra_jit_weak_map_has_fast",
        intrinsics::jit_weak_map_has_fast as *const u8,
    );
    jb.symbol(
        "kodra_jit_weak_map_set_fast",
        intrinsics::jit_weak_map_set_fast as *const u8,
    );
    jb.symbol(
        "kodra_jit_get_own_str_prop_slot",
        intrinsics::jit_get_own_str_prop_slot as *const u8,
    );
    jb.symbol(
        "kodra_jit_get_str_elem_fill_ic",
        ts_typed::jit_get_str_elem_fill_ic as *const u8,
    );
    jb.symbol(
        "kodra_jit_set_str_elem_fill_ic",
        ts_typed::jit_set_str_elem_fill_ic as *const u8,
    );
    jb.symbol(
        "kodra_jit_set_own_str_prop",
        intrinsics::jit_set_own_str_prop as *const u8,
    );
    jb.symbol(
        "kodra_jit_refill_obj_slab",
        jit_helpers::jit_refill_obj_slab as *const u8,
    );
    jb.symbol(
        "kodra_jit_resolve_obj_lit_shape",
        jit_resolve_obj_lit_shape as *const u8,
    );
    jb.symbol(
        "kodra_jit_get_prop_fill_ic",
        jit_get_prop_fill_ic as *const u8,
    );
    jb.symbol(
        "kodra_jit_set_prop_fill_ic",
        jit_set_prop_fill_ic as *const u8,
    );
    jb.symbol(
        "kodra_jit_get_prop_fill_proto_cell",
        jit_get_prop_fill_proto_cell as *const u8,
    );
    jb.symbol("kodra_jit_iter_init", intrinsics::jit_iter_init as *const u8);
    jb.symbol("kodra_jit_iter_next", intrinsics::jit_iter_next as *const u8);
    jb.symbol(
        "kodra_jit_iter_close",
        intrinsics::jit_iter_close as *const u8,
    );
    jb.symbol(
        "kodra_jit_create_closure_with_cells",
        intrinsics::jit_create_closure_with_cells as *const u8,
    );
    jb.symbol(
        "kodra_jit_check_interrupt",
        jit_helpers::jit_check_interrupt as *const u8,
    );
    jb.symbol(
        "kodra_jit_str_length_fast",
        kodra_vm::jit_fastpaths::jit_str_length_fast as *const u8,
    );
    jb.symbol(
        "kodra_jit_str_char_code_at_fast",
        kodra_vm::jit_fastpaths::jit_str_char_code_at_method_fast as *const u8,
    );
    jb.symbol(
        "kodra_jit_str_code_point_at_fast",
        kodra_vm::jit_fastpaths::jit_str_code_point_at_fast as *const u8,
    );
    jb.symbol(
        "kodra_jit_str_char_at_fast",
        kodra_vm::jit_fastpaths::jit_str_char_at_fast as *const u8,
    );
    jb.symbol(
        "kodra_jit_str_slice_fast",
        kodra_vm::jit_fastpaths::jit_str_slice2_fast as *const u8,
    );
    jb.symbol(
        "kodra_jit_str_substring_fast",
        kodra_vm::jit_fastpaths::jit_str_substring_fast as *const u8,
    );
    jb.symbol(
        "kodra_jit_str_trim_fast",
        kodra_vm::jit_fastpaths::jit_str_trim_fast as *const u8,
    );
    jb.symbol(
        "kodra_jit_str_to_lower_fast",
        kodra_vm::jit_fastpaths::jit_str_to_lower_fast as *const u8,
    );
    jb.symbol(
        "kodra_jit_str_starts_with_fast",
        kodra_vm::jit_fastpaths::jit_str_starts_with_pos_fast as *const u8,
    );
    jb.symbol(
        "kodra_jit_str_starts_with_const_fast",
        kodra_vm::jit_fastpaths::jit_str_starts_with_const_fast as *const u8,
    );
    jb.symbol(
        "kodra_jit_str_ends_with_fast",
        kodra_vm::jit_fastpaths::jit_str_ends_with_fast as *const u8,
    );
    jb.symbol(
        "kodra_jit_str_ends_with_const_fast",
        kodra_vm::jit_fastpaths::jit_str_ends_with_const_fast as *const u8,
    );
    jb.symbol(
        "kodra_jit_str_eq_const_fast",
        kodra_vm::jit_fastpaths::jit_str_eq_const_fast as *const u8,
    );
    jb.symbol(
        "kodra_jit_str_index_of_fast",
        kodra_vm::jit_fastpaths::jit_str_index_of_from_fast as *const u8,
    );
    jb.symbol(
        "kodra_jit_str_replace_all_fast",
        kodra_vm::jit_fastpaths::jit_str_replace_all_fast as *const u8,
    );
    jb.symbol(
        "kodra_jit_str_replace_all3_fast",
        kodra_vm::jit_fastpaths::jit_str_replace_all3_fast as *const u8,
    );
    jb.symbol(
        "kodra_jit_arr_join_fast",
        kodra_vm::jit_fastpaths::jit_arr_join_fast as *const u8,
    );
    jb.symbol(
        "kodra_jit_arr_push1_fast",
        kodra_vm::jit_fastpaths::jit_array_push1_fast as *const u8,
    );
    jb.symbol(
        "kodra_jit_arr_pop_fast",
        kodra_vm::jit_fastpaths::jit_array_pop_fast as *const u8,
    );
    jb.symbol(
        "kodra_jit_arr_is_array_fast",
        kodra_vm::jit_fastpaths::jit_array_is_array_fast as *const u8,
    );
    jb.symbol(
        "kodra_jit_regexp_test_fast",
        kodra_vm::jit_fastpaths::jit_regexp_test_fast as *const u8,
    );
    jb.symbol(
        "kodra_jit_regexp_exec_fast",
        kodra_vm::jit_fastpaths::jit_regexp_exec_fast as *const u8,
    );
    jb.symbol(
        "kodra_jit_object_keys_fast",
        kodra_vm::jit_fastpaths::jit_object_keys_fast as *const u8,
    );
    jb.symbol(
        "kodra_jit_reflect_own_keys_fast",
        kodra_vm::jit_fastpaths::jit_reflect_own_keys_fast as *const u8,
    );
    jb.symbol(
        "kodra_jit_materialize_array_iter",
        kodra_vm::jit_fastpaths::jit_materialize_array_iter as *const u8,
    );
    jb.symbol("kodra_jit_str_cmp_fast", jit_str_cmp_fast as *const u8);
    jb.symbol(
        "kodra_jit_arr_filter_map_reduce_fast",
        kodra_vm::jit_fastpaths::jit_arr_filter_map_reduce_fast as *const u8,
    );
    jb.symbol(
        "kodra_jit_gc_safepoint_prepare",
        kodra_vm::jit_fastpaths::jit_gc_safepoint_prepare as *const u8,
    );
    jb.symbol("kodra_jit_throw", jit_v06_helpers::jit_throw as *const u8);
    jb.symbol(
        "kodra_jit_typeof_global",
        jit_v06_helpers::jit_typeof_global as *const u8,
    );
    jb.symbol("kodra_jit_pow", jit_v06_helpers::jit_pow as *const u8);
    jb.symbol("kodra_jit_in", jit_v06_helpers::jit_in as *const u8);
    jb.symbol(
        "kodra_jit_instanceof_fill_ic",
        kodra_vm::jit_fastpaths::jit_instanceof_fill_ic as *const u8,
    );
    jb.symbol(
        "kodra_jit_array_push",
        jit_v06_helpers::jit_array_push as *const u8,
    );
    jb.symbol(
        "kodra_jit_array_spread",
        jit_v06_helpers::jit_array_spread as *const u8,
    );
    jb.symbol(
        "kodra_jit_object_spread",
        kodra_vm::jit_fastpaths::jit_object_spread_fast as *const u8,
    );
    jb.symbol(
        "kodra_jit_delete_prop",
        jit_v06_helpers::jit_delete_prop as *const u8,
    );
    jb.symbol(
        "kodra_jit_delete_elem",
        jit_v06_helpers::jit_delete_elem as *const u8,
    );
    jb.symbol(
        "kodra_jit_call_spread",
        jit_v06_helpers::jit_call_spread as *const u8,
    );
    jb.symbol(
        "kodra_jit_construct_spread",
        jit_v06_helpers::jit_construct_spread as *const u8,
    );
    jb.symbol(
        "kodra_jit_for_in_keys",
        jit_v06_helpers::jit_for_in_keys as *const u8,
    );
    jb.symbol(
        "kodra_jit_require_object_coercible",
        jit_v06_helpers::jit_require_object_coercible as *const u8,
    );
    jb.symbol(
        "kodra_jit_create_class",
        jit_v06_helpers::jit_create_class as *const u8,
    );
    jb.symbol(
        "kodra_jit_define_method",
        jit_v06_helpers::jit_define_method as *const u8,
    );
    jb.symbol(
        "kodra_jit_define_computed_prop",
        jit_v06_helpers::jit_define_computed_prop as *const u8,
    );
    jb.symbol(
        "kodra_jit_pack_rest_args",
        jit_v06_helpers::jit_pack_rest_args as *const u8,
    );
    jb.symbol(
        "kodra_jit_take_pending_exception",
        jit_v06_helpers::jit_take_pending_exception as *const u8,
    );
    jb.symbol(
        "kodra_jit_is_sandbox_terminated",
        jit_v06_helpers::jit_is_sandbox_terminated as *const u8,
    );

    let mut module = JITModule::new(jb);
    let ptr_ty = module.target_config().pointer_type();

    let decl = |m: &mut JITModule,
                name: &str,
                params: &[types::Type],
                ret: Option<types::Type>|
     -> Result<FuncId, String> {
        let mut sig = m.make_signature();
        for &p in params {
            sig.params.push(AbiParam::new(p));
        }
        if let Some(r) = ret {
            sig.returns.push(AbiParam::new(r));
        }
        m.declare_function(name, Linkage::Import, &sig)
            .map_err(|e| e.to_string())
    };

    let helpers = HelperIds {
        add: decl(&mut module, "kodra_jit_add", &[ptr_ty, types::I64, types::I64], Some(types::I64))?,
        sub: decl(&mut module, "kodra_jit_sub", &[ptr_ty, types::I64, types::I64], Some(types::I64))?,
        mul: decl(&mut module, "kodra_jit_mul", &[ptr_ty, types::I64, types::I64], Some(types::I64))?,
        div: decl(&mut module, "kodra_jit_div", &[ptr_ty, types::I64, types::I64], Some(types::I64))?,
        rem: decl(&mut module, "kodra_jit_mod", &[ptr_ty, types::I64, types::I64], Some(types::I64))?,
        lt: decl(&mut module, "kodra_jit_lt", &[ptr_ty, types::I64, types::I64], Some(types::I32))?,
        lte: decl(&mut module, "kodra_jit_lte", &[ptr_ty, types::I64, types::I64], Some(types::I32))?,
        strict_eq: decl(&mut module, "kodra_jit_strict_eq", &[ptr_ty, types::I64, types::I64], Some(types::I32))?,
        abstract_eq: decl(&mut module, "kodra_jit_abstract_eq", &[ptr_ty, types::I64, types::I64], Some(types::I32))?,
        is_truthy: decl(&mut module, "kodra_jit_is_truthy", &[ptr_ty, types::I64], Some(types::I32))?,
        to_i32: decl(&mut module, "kodra_jit_to_i32", &[ptr_ty, types::I64], Some(types::I32))?,
        to_f64: decl(&mut module, "kodra_jit_to_f64", &[ptr_ty, types::I64], Some(types::F64))?,
        inc_dec: decl(&mut module, "kodra_jit_inc_dec", &[ptr_ty, types::I64, types::I32], Some(types::I64))?,
        neg_slow: decl(&mut module, "kodra_jit_neg_slow", &[ptr_ty, types::I64], Some(types::I64))?,
        get_global: decl(&mut module, "kodra_jit_get_global", &[ptr_ty, types::I32, types::I64], Some(types::I64))?,
        set_global: decl(&mut module, "kodra_jit_set_global", &[ptr_ty, types::I32, types::I64], None)?,
        get_prop: decl(&mut module, "kodra_jit_get_prop", &[ptr_ty, types::I64, types::I32, types::I64], Some(types::I64))?,
        set_prop: decl(&mut module, "kodra_jit_set_prop", &[ptr_ty, types::I64, types::I64, types::I32, types::I64], Some(types::I64))?,
        define_prop: decl(&mut module, "kodra_jit_define_prop", &[ptr_ty, types::I64, types::I64, types::I32, types::I32], None)?,
        get_elem: decl(&mut module, "kodra_jit_get_elem", &[ptr_ty, types::I64, types::I64], Some(types::I64))?,
        set_elem: decl(&mut module, "kodra_jit_set_elem", &[ptr_ty, types::I64, types::I64, types::I64], Some(types::I64))?,
        get_length: decl(&mut module, "kodra_jit_get_length", &[ptr_ty, types::I64], Some(types::I64))?,
        load_const: decl(&mut module, "kodra_jit_load_const", &[ptr_ty, types::I32, types::I32], Some(types::I64))?,
        load_str_const: decl(&mut module, "kodra_jit_load_str_const", &[ptr_ty, types::I32, types::I32], Some(types::I64))?,
        new_object_literal: decl(&mut module, "kodra_jit_new_object_literal", &[ptr_ty, types::I32, types::I32, ptr_ty, types::I32], Some(types::I64))?,
        new_array: decl(&mut module, "kodra_jit_new_array", &[ptr_ty, ptr_ty, types::I32], Some(types::I64))?,
        call: decl(&mut module, "kodra_jit_call", &[ptr_ty, types::I64, types::I64, ptr_ty, types::I32, types::I64], Some(types::I64))?,
        construct_fill_ic: decl(&mut module, "kodra_jit_construct_fill_ic", &[ptr_ty, ptr_ty, types::I64, ptr_ty, types::I32, types::I64], Some(types::I64))?,
        concat_str: decl(&mut module, "kodra_jit_concat_str", &[ptr_ty, ptr_ty, types::I32], Some(types::I64))?,
        js_typeof: decl(&mut module, "kodra_jit_typeof", &[ptr_ty, types::I64], Some(types::I64))?,
        create_closure: decl(&mut module, "kodra_jit_create_closure", &[ptr_ty, types::I32], Some(types::I64))?,
        deopt_interp: decl(
            &mut module,
            "kodra_jit_deopt_interp",
            &[ptr_ty, types::I32, types::I64, ptr_ty, types::I32],
            Some(types::I64),
        )?,
        deopt_interp2: decl(
            &mut module,
            "kodra_jit_deopt_interp2",
            &[ptr_ty, types::I32, types::I64, types::I64],
            Some(types::I64),
        )?,
        throw_stack_overflow: decl(
            &mut module,
            "kodra_jit_throw_stack_overflow",
            &[ptr_ty],
            Some(types::I64),
        )?,
        resolve_ta_view: decl(
            &mut module,
            "kodra_jit_resolve_ta_view",
            &[ptr_ty, types::I64, ptr_ty],
            Some(types::I32),
        )?,
        resolve_dv_view: decl(
            &mut module,
            "kodra_jit_resolve_dv_view",
            &[ptr_ty, types::I64, ptr_ty],
            Some(types::I32),
        )?,
        map_get_fast: decl(
            &mut module,
            "kodra_jit_map_get_fast",
            &[ptr_ty, types::I64, types::I64],
            Some(types::I64),
        )?,
        map_has_fast: decl(
            &mut module,
            "kodra_jit_map_has_fast",
            &[ptr_ty, types::I64, types::I64],
            Some(types::I64),
        )?,
        map_set_fast: decl(
            &mut module,
            "kodra_jit_map_set_fast",
            &[ptr_ty, types::I64, types::I64, types::I64],
            Some(types::I64),
        )?,
        set_has_fast: decl(
            &mut module,
            "kodra_jit_set_has_fast",
            &[ptr_ty, types::I64, types::I64],
            Some(types::I64),
        )?,
        set_add_fast: decl(
            &mut module,
            "kodra_jit_set_add_fast",
            &[ptr_ty, types::I64, types::I64],
            Some(types::I64),
        )?,
        weak_map_get_fast: decl(
            &mut module,
            "kodra_jit_weak_map_get_fast",
            &[ptr_ty, types::I64, types::I64],
            Some(types::I64),
        )?,
        weak_map_has_fast: decl(
            &mut module,
            "kodra_jit_weak_map_has_fast",
            &[ptr_ty, types::I64, types::I64],
            Some(types::I64),
        )?,
        weak_map_set_fast: decl(
            &mut module,
            "kodra_jit_weak_map_set_fast",
            &[ptr_ty, types::I64, types::I64, types::I64],
            Some(types::I64),
        )?,
        get_own_str_prop_slot: decl(
            &mut module,
            "kodra_jit_get_own_str_prop_slot",
            &[ptr_ty, types::I64, types::I64, ptr_ty],
            Some(types::I64),
        )?,
        get_str_elem_fill_ic: decl(
            &mut module,
            "kodra_jit_get_str_elem_fill_ic",
            &[ptr_ty, types::I64, types::I64, ptr_ty],
            Some(types::I64),
        )?,
        set_str_elem_fill_ic: decl(
            &mut module,
            "kodra_jit_set_str_elem_fill_ic",
            &[ptr_ty, types::I64, types::I64, types::I64, ptr_ty],
            Some(types::I64),
        )?,
        set_own_str_prop: decl(
            &mut module,
            "kodra_jit_set_own_str_prop",
            &[ptr_ty, types::I64, types::I64, types::I64],
            Some(types::I32),
        )?,
        refill_obj_slab: decl(
            &mut module,
            "kodra_jit_refill_obj_slab",
            &[ptr_ty],
            Some(types::I32),
        )?,
        resolve_obj_lit_shape: decl(
            &mut module,
            "kodra_jit_resolve_obj_lit_shape",
            &[ptr_ty, types::I32, types::I32, ptr_ty],
            Some(types::I32),
        )?,
        get_prop_fill_ic: decl(
            &mut module,
            "kodra_jit_get_prop_fill_ic",
            &[ptr_ty, types::I64, types::I32, types::I64, ptr_ty],
            Some(types::I64),
        )?,
        set_prop_fill_ic: decl(
            &mut module,
            "kodra_jit_set_prop_fill_ic",
            &[ptr_ty, types::I64, types::I64, types::I32, types::I64, ptr_ty],
            Some(types::I64),
        )?,
        get_prop_fill_proto_cell: decl(
            &mut module,
            "kodra_jit_get_prop_fill_proto_cell",
            &[
                ptr_ty,
                types::I64,
                types::I32,
                types::I64,
                types::I64,
                types::I64,
                ptr_ty,
            ],
            Some(types::I64),
        )?,
        iter_init: decl(
            &mut module,
            "kodra_jit_iter_init",
            &[ptr_ty, types::I64],
            Some(types::I64),
        )?,
        iter_next: decl(
            &mut module,
            "kodra_jit_iter_next",
            &[ptr_ty, types::I64, ptr_ty],
            Some(types::I64),
        )?,
        iter_close: decl(
            &mut module,
            "kodra_jit_iter_close",
            &[ptr_ty, types::I64, types::I64, types::I32],
            Some(types::I64),
        )?,
        create_closure_with_cells: decl(
            &mut module,
            "kodra_jit_create_closure_with_cells",
            &[ptr_ty, types::I32, ptr_ty, ptr_ty, types::I32],
            Some(types::I64),
        )?,
        check_interrupt: decl(
            &mut module,
            "kodra_jit_check_interrupt",
            &[ptr_ty, types::I64],
            Some(types::I32),
        )?,
        str_length_fast: decl(
            &mut module,
            "kodra_jit_str_length_fast",
            &[ptr_ty, types::I64],
            Some(types::I64),
        )?,
        str_char_code_at_fast: decl(
            &mut module,
            "kodra_jit_str_char_code_at_fast",
            &[ptr_ty, types::I64, types::I64],
            Some(types::I64),
        )?,
        str_code_point_at_fast: decl(
            &mut module,
            "kodra_jit_str_code_point_at_fast",
            &[ptr_ty, types::I64, types::I64],
            Some(types::I64),
        )?,
        str_char_at_fast: decl(
            &mut module,
            "kodra_jit_str_char_at_fast",
            &[ptr_ty, types::I64, types::I64],
            Some(types::I64),
        )?,
        str_slice_fast: decl(
            &mut module,
            "kodra_jit_str_slice_fast",
            &[ptr_ty, types::I64, types::I64, types::I64],
            Some(types::I64),
        )?,
        str_substring_fast: decl(
            &mut module,
            "kodra_jit_str_substring_fast",
            &[ptr_ty, types::I64, types::I64, types::I64],
            Some(types::I64),
        )?,
        str_trim_fast: decl(
            &mut module,
            "kodra_jit_str_trim_fast",
            &[ptr_ty, types::I64],
            Some(types::I64),
        )?,
        str_to_lower_fast: decl(
            &mut module,
            "kodra_jit_str_to_lower_fast",
            &[ptr_ty, types::I64],
            Some(types::I64),
        )?,
        str_starts_with_fast: decl(
            &mut module,
            "kodra_jit_str_starts_with_fast",
            &[ptr_ty, types::I64, types::I64, types::I64],
            Some(types::I64),
        )?,
        str_starts_with_const_fast: decl(
            &mut module,
            "kodra_jit_str_starts_with_const_fast",
            &[ptr_ty, types::I64, types::I32, types::I32],
            Some(types::I64),
        )?,
        str_ends_with_fast: decl(
            &mut module,
            "kodra_jit_str_ends_with_fast",
            &[ptr_ty, types::I64, types::I64],
            Some(types::I64),
        )?,
        str_ends_with_const_fast: decl(
            &mut module,
            "kodra_jit_str_ends_with_const_fast",
            &[ptr_ty, types::I64, types::I32, types::I32],
            Some(types::I64),
        )?,
        str_eq_const_fast: decl(
            &mut module,
            "kodra_jit_str_eq_const_fast",
            &[ptr_ty, types::I64, types::I32, types::I32],
            Some(types::I32),
        )?,
        str_index_of_fast: decl(
            &mut module,
            "kodra_jit_str_index_of_fast",
            &[ptr_ty, types::I64, types::I64, types::I64],
            Some(types::I64),
        )?,
        str_replace_all_fast: decl(
            &mut module,
            "kodra_jit_str_replace_all_fast",
            &[ptr_ty, types::I64, types::I64, types::I64],
            Some(types::I64),
        )?,
        str_replace_all3_fast: decl(
            &mut module,
            "kodra_jit_str_replace_all3_fast",
            &[
                ptr_ty,
                types::I64,
                types::I32,
                types::I32,
                types::I32,
                types::I32,
                types::I32,
            ],
            Some(types::I64),
        )?,
        arr_join_fast: decl(
            &mut module,
            "kodra_jit_arr_join_fast",
            &[ptr_ty, types::I64, types::I64],
            Some(types::I64),
        )?,
        arr_push1_fast: decl(
            &mut module,
            "kodra_jit_arr_push1_fast",
            &[ptr_ty, types::I64, types::I64],
            Some(types::I64),
        )?,
        arr_pop_fast: decl(
            &mut module,
            "kodra_jit_arr_pop_fast",
            &[ptr_ty, types::I64],
            Some(types::I64),
        )?,
        arr_is_array_fast: decl(
            &mut module,
            "kodra_jit_arr_is_array_fast",
            &[ptr_ty, types::I64],
            Some(types::I64),
        )?,
        regexp_test_fast: decl(
            &mut module,
            "kodra_jit_regexp_test_fast",
            &[ptr_ty, types::I64, types::I64],
            Some(types::I64),
        )?,
        regexp_exec_fast: decl(
            &mut module,
            "kodra_jit_regexp_exec_fast",
            &[ptr_ty, types::I64, types::I64],
            Some(types::I64),
        )?,
        object_keys_fast: decl(
            &mut module,
            "kodra_jit_object_keys_fast",
            &[ptr_ty, types::I64],
            Some(types::I64),
        )?,
        reflect_own_keys_fast: decl(
            &mut module,
            "kodra_jit_reflect_own_keys_fast",
            &[ptr_ty, types::I64],
            Some(types::I64),
        )?,
        materialize_array_iter: decl(
            &mut module,
            "kodra_jit_materialize_array_iter",
            &[ptr_ty, types::I64, types::I64],
            Some(types::I64),
        )?,
        str_cmp_fast: decl(
            &mut module,
            "kodra_jit_str_cmp_fast",
            &[ptr_ty, types::I64, types::I64],
            Some(types::I32),
        )?,
        arr_filter_map_reduce_fast: decl(
            &mut module,
            "kodra_jit_arr_filter_map_reduce_fast",
            &[
                ptr_ty,
                types::I64,
                types::I64,
                types::I64,
                types::I64,
                types::I64,
            ],
            Some(types::I64),
        )?,
        gc_safepoint_prepare: decl(
            &mut module,
            "kodra_jit_gc_safepoint_prepare",
            &[ptr_ty, types::I32, types::I32],
            Some(ptr_ty),
        )?,
        throw: decl(
            &mut module,
            "kodra_jit_throw",
            &[ptr_ty, types::I64],
            Some(types::I64),
        )?,
        typeof_global: decl(
            &mut module,
            "kodra_jit_typeof_global",
            &[ptr_ty, types::I32],
            Some(types::I64),
        )?,
        pow: decl(
            &mut module,
            "kodra_jit_pow",
            &[ptr_ty, types::I64, types::I64],
            Some(types::I64),
        )?,
        op_in: decl(
            &mut module,
            "kodra_jit_in",
            &[ptr_ty, types::I64, types::I64],
            Some(types::I64),
        )?,
        instanceof_fill_ic: decl(
            &mut module,
            "kodra_jit_instanceof_fill_ic",
            &[ptr_ty, ptr_ty, types::I64, types::I64],
            Some(types::I64),
        )?,
        array_push: decl(
            &mut module,
            "kodra_jit_array_push",
            &[ptr_ty, types::I64, types::I64],
            Some(types::I64),
        )?,
        array_spread: decl(
            &mut module,
            "kodra_jit_array_spread",
            &[ptr_ty, types::I64, types::I64],
            Some(types::I64),
        )?,
        object_spread: decl(
            &mut module,
            "kodra_jit_object_spread",
            &[ptr_ty, types::I64, types::I64],
            Some(types::I64),
        )?,
        delete_prop: decl(
            &mut module,
            "kodra_jit_delete_prop",
            &[ptr_ty, types::I64, types::I32, types::I32],
            Some(types::I64),
        )?,
        delete_elem: decl(
            &mut module,
            "kodra_jit_delete_elem",
            &[ptr_ty, types::I64, types::I64, types::I32],
            Some(types::I64),
        )?,
        call_spread: decl(
            &mut module,
            "kodra_jit_call_spread",
            &[ptr_ty, types::I64, types::I64, types::I64, types::I32, types::I64],
            Some(types::I64),
        )?,
        construct_spread: decl(
            &mut module,
            "kodra_jit_construct_spread",
            &[ptr_ty, types::I64, types::I64, types::I32],
            Some(types::I64),
        )?,
        for_in_keys: decl(
            &mut module,
            "kodra_jit_for_in_keys",
            &[ptr_ty, types::I64],
            Some(types::I64),
        )?,
        require_object_coercible: decl(
            &mut module,
            "kodra_jit_require_object_coercible",
            &[ptr_ty, types::I64],
            Some(types::I64),
        )?,
        create_class: decl(
            &mut module,
            "kodra_jit_create_class",
            &[ptr_ty, types::I64, types::I64, types::I32],
            Some(types::I64),
        )?,
        define_method: decl(
            &mut module,
            "kodra_jit_define_method",
            &[ptr_ty, types::I64, types::I64, types::I32, types::I32, types::I32],
            Some(types::I64),
        )?,
        define_computed_prop: decl(
            &mut module,
            "kodra_jit_define_computed_prop",
            &[ptr_ty, types::I64, types::I64, types::I64, types::I32],
            Some(types::I64),
        )?,
        pack_rest_args: decl(
            &mut module,
            "kodra_jit_pack_rest_args",
            &[ptr_ty, ptr_ty, types::I32, types::I32],
            Some(types::I64),
        )?,
        take_pending_exception: decl(
            &mut module,
            "kodra_jit_take_pending_exception",
            &[ptr_ty],
            Some(types::I64),
        )?,
        is_sandbox_terminated: decl(
            &mut module,
            "kodra_jit_is_sandbox_terminated",
            &[ptr_ty],
            Some(types::I32),
        )?,
    };

    Ok((module, helpers))
}

impl CraneliftJit {
    pub fn new() -> Result<Self, String> {
        Ok(Self {
            opt: None,
            mid: None,
            fast: None,
            builder_ctx: FunctionBuilderContext::new(),
            ctx: cranelift_codegen::Context::new(),
            next_fn_id: 0,
            last_fn1: None,
            last_cmp2: None,
            site_shape_cells: Vec::new(),
            ic_cells: Vec::new(),
            set_prop_ic_cells: Vec::new(),
            get_prop_ic_cells: Vec::new(),
            str_elem_ic_cells: Vec::new(),
            set_str_elem_ic_cells: Vec::new(),
            instanceof_ic_cells: Vec::new(),
            construct_ic_cells: Vec::new(),
        })
    }
}

const MAX_JIT_TRY_HANDLERS: usize = 16;

/// Returns `true` iff `chunk` is one of the 3 internal `$262.createRealm()` wrapper closures
/// created by `ensure_realm_wrap_factories` (which inspect `FRAME_CONSTRUCT` on `vm.active_frames`,
/// a flag only pushed by `run_interpreter`).
fn is_realm_dispatch_wrapper(vm: &Vm, chunk: &Chunk) -> bool {
    if !chunk.has_rest_param || chunk.param_count != 0 || chunk.upvalues.len() != 3 {
        return false;
    }
    let chunk_ptr = chunk as *const Chunk;
    for gname in ["\x01realm:wrap_ctor", "\x01realm:wrap_method"] {
        if let Some(atom) = vm.interner.lookup(gname) {
            if let Some(oid) = vm.get_global(atom).and_then(Value::as_obj_id) {
                let obj = vm.heap.objects[oid as usize];
                if obj.kind == kodra_vm::ObjKind::Closure {
                    let fc_idx = vm.heap.closures[obj.extra as usize].chunk_idx as usize;
                    for ins in &vm.program.chunks[fc_idx].code {
                        if ins.op == Op::CreateClosure {
                            let target = ins.get_u32() as usize;
                            if std::ptr::eq(&vm.program.chunks[target], chunk_ptr) {
                                return true;
                            }
                        }
                    }
                }
            }
        }
    }
    false
}

fn jittable_reason(vm: &Vm, chunk: &Chunk) -> Result<(), &'static str> {
    if is_realm_dispatch_wrapper(vm, chunk) {
        return Err("realm_construct_wrapper");
    }
    if chunk.is_async {
        return Err("async_function");
    }
    if chunk.is_generator {
        return Err("generator");
    }
    if chunk.uses_arguments {
        return Err("uses_arguments");
    }
    if chunk.code.is_empty() {
        return Err("empty_chunk");
    }
    let mut push_handler_count = 0usize;
    for ins in &chunk.code {
        match ins.op {
            Op::LoadArguments => return Err("uses_arguments"),
            Op::DynamicImport | Op::LoadImportMeta => return Err("module_op"),
            Op::LoadConst => {
                let ci = ins.get_u32() as usize;
                if matches!(chunk.consts.get(ci), Some(kodra_bytecode::Constant::BigInt(_))) {
                    return Err("bigint_const");
                }
            }
            Op::CreateClosure => {
                let target = ins.get_u32() as usize;
                if vm.program.chunks[target].upvalues.iter().any(|u| {
                    if u.is_local {
                        u.index >= chunk.max_regs
                    } else {
                        (u.index as usize) >= chunk.upvalues.len()
                    }
                }) {
                    return Err("nested_closure_upvalues");
                }
            }
            Op::GetUpvalue => {
                if (ins.a as usize) >= chunk.upvalues.len() {
                    return Err("bad_upvalue_idx");
                }
            }
            Op::SetUpvalue => {
                if (ins.dst as usize) >= chunk.upvalues.len() {
                    return Err("bad_upvalue_idx");
                }
            }
            Op::PushHandler => {
                if ins.b != 0xFFFF || ins.a == 0xFFFF {
                    return Err("try_finally");
                }
                if (ins.a as usize) >= chunk.code.len()
                    || (ins.dst as usize) >= chunk.max_regs as usize
                {
                    return Err("bad_handler");
                }
                push_handler_count += 1;
                if push_handler_count > MAX_JIT_TRY_HANDLERS {
                    return Err("too_many_try_handlers");
                }
            }
            Op::PopHandler => {}
            Op::EndFinally => return Err("try_finally"),
            Op::CloseUpvalues => {}
            Op::Move
            | Op::LoadUndefined
            | Op::LoadNull
            | Op::LoadBool
            | Op::LoadInt
            | Op::LoadThis
            | Op::GetGlobal
            | Op::SetGlobal
            | Op::DefineGlobal
            | Op::TypeofGlobal
            | Op::Add
            | Op::Sub
            | Op::Mul
            | Op::Div
            | Op::Mod
            | Op::Pow
            | Op::AddIntImm
            | Op::Inc
            | Op::Dec
            | Op::BitAnd
            | Op::BitOr
            | Op::BitXor
            | Op::Shl
            | Op::Shr
            | Op::Ushr
            | Op::Neg
            | Op::ToNumber
            | Op::Not
            | Op::BitNot
            | Op::Typeof
            | Op::Eq
            | Op::Neq
            | Op::StrictEq
            | Op::StrictNeq
            | Op::Lt
            | Op::Lte
            | Op::Gt
            | Op::Gte
            | Op::In
            | Op::Instanceof
            | Op::Jump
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
            | Op::NewObject
            | Op::NewObjectLiteral
            | Op::NewArray
            | Op::ArrayPush
            | Op::ArraySpread
            | Op::ObjectSpread
            | Op::GetProp
            | Op::SetProp
            | Op::DefineProp
            | Op::DeleteProp
            | Op::GetElem
            | Op::SetElem
            | Op::DeleteElem
            | Op::GetLength
            | Op::Call
            | Op::CallThis
            | Op::CallSpread
            | Op::Construct
            | Op::ConstructSpread
            | Op::Throw
            | Op::ForInKeys
            | Op::RequireObjectCoercible
            | Op::CreateClass
            | Op::DefineMethod
            | Op::DefineComputedProp
            | Op::ConcatStr
            | Op::Return
            | Op::ReturnUndefined => {}
            Op::IterInit | Op::IterNext if ins.flags == 0 => {}
            Op::IterClose if (ins.flags & 2) == 0 => {}
            _ => return Err("unsupported_opcode"),
        }
    }
    Ok(())
}

/// Identifies registers that are ONLY ever read by `ToInt32`-truncating bitwise ops
/// (`BitAnd`, `BitOr`, `BitXor`, `Shl`, `Shr`, `BitNot`).
///
/// For any `Add` / `Sub` / `AddIntImm` writing such a register with two `i32` inputs `a, b`,
/// since `|a ± b| <= 2^32 < 2^53`, `ToInt32(f64(a) ± f64(b)) == a.wrapping_add/sub(b)`.
pub(crate) fn compute_bitwise_only_regs(chunk: &Chunk) -> Vec<bool> {
    let n = chunk.max_regs as usize;
    let mut read_bitwise = vec![false; n];
    let mut read_other = vec![false; n];

    let mark_other = |r: usize, read_other: &mut [bool]| {
        if r < read_other.len() {
            read_other[r] = true;
        }
    };
    let mark_bw = |r: usize, read_bitwise: &mut [bool]| {
        if r < read_bitwise.len() {
            read_bitwise[r] = true;
        }
    };

    let leaders = collect_block_leaders(chunk);
    let has_push_handler = chunk.code.iter().any(|ins| ins.op == Op::PushHandler);
    let mut tmp_reads: Vec<u16> = Vec::new();
    let mut tmp_writes: Vec<u16> = Vec::new();

    for (pc, &ins) in chunk.code.iter().enumerate() {
        match ins.op {
            Op::BitAnd | Op::BitOr | Op::BitXor | Op::Shl | Op::Shr | Op::Ushr => {
                mark_bw(ins.a as usize, &mut read_bitwise);
                mark_bw(ins.b as usize, &mut read_bitwise);
            }
            Op::BitNot => {
                mark_bw(ins.a as usize, &mut read_bitwise);
            }
            Op::LoadUndefined
            | Op::LoadNull
            | Op::LoadBool
            | Op::LoadInt
            | Op::LoadConst
            | Op::LoadThis
            | Op::LoadArguments
            | Op::GetGlobal
            | Op::TypeofGlobal
            | Op::GetUpvalue
            | Op::NewObject
            | Op::CreateClosure
            | Op::CloseUpvalues
            | Op::PushHandler
            | Op::PopHandler
            | Op::Jump
            | Op::ReturnUndefined => {}
            Op::Move => {
                // Ignore provably dead intra-block expression-statement moves (`Move r_tmp, r_acc`
                // immediately followed by an overwrite of `r_tmp` before any read or branch).
                let mut is_dead = false;
                let mut k = pc + 1;
                while !has_push_handler && k < chunk.code.len() && !leaders.contains(&k) {
                    let next = chunk.code[k];
                    tmp_reads.clear();
                    collect_instr_read_regs(next, &mut tmp_reads);
                    if tmp_reads.contains(&ins.dst) {
                        break;
                    }
                    tmp_writes.clear();
                    collect_instr_written_regs(next, &mut tmp_writes);
                    if tmp_writes.contains(&ins.dst) {
                        is_dead = true;
                        break;
                    }
                    if matches!(
                        next.op,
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
                        break;
                    }
                    k += 1;
                }
                if !is_dead {
                    mark_other(ins.a as usize, &mut read_other);
                }
            }
            Op::AddIntImm
            | Op::Neg
            | Op::ToNumber
            | Op::Not
            | Op::Typeof
            | Op::GetLength
            | Op::GetProp
            | Op::DeleteProp
            | Op::ForInKeys
            | Op::RequireObjectCoercible
            | Op::Throw
            | Op::IterInit
            | Op::IterNext
            | Op::SetUpvalue
            | Op::Return => {
                mark_other(ins.a as usize, &mut read_other);
            }
            Op::SetGlobal
            | Op::DefineGlobal
            | Op::Inc
            | Op::Dec
            | Op::JumpIfFalse
            | Op::JumpIfTrue
            | Op::JumpIfNullish
            | Op::JumpIfNotNullish => {
                mark_other(ins.dst as usize, &mut read_other);
            }
            Op::Add
            | Op::Sub
            | Op::Mul
            | Op::Div
            | Op::Mod
            | Op::Pow
            | Op::Eq
            | Op::Neq
            | Op::StrictEq
            | Op::StrictNeq
            | Op::Lt
            | Op::Lte
            | Op::Gt
            | Op::Gte
            | Op::In
            | Op::Instanceof
            | Op::GetElem
            | Op::DeleteElem
            | Op::ConstructSpread
            | Op::IterClose => {
                mark_other(ins.a as usize, &mut read_other);
                mark_other(ins.b as usize, &mut read_other);
            }
            Op::LtJumpFalse
            | Op::LteJumpFalse
            | Op::GtJumpFalse
            | Op::GteJumpFalse
            | Op::StrictEqJumpFalse
            | Op::StrictNeqJumpFalse
            | Op::SetProp
            | Op::DefineProp
            | Op::ArrayPush
            | Op::ArraySpread
            | Op::ObjectSpread
            | Op::DefineMethod => {
                mark_other(ins.dst as usize, &mut read_other);
                mark_other(ins.a as usize, &mut read_other);
            }
            Op::SetElem | Op::DefineComputedProp => {
                mark_other(ins.dst as usize, &mut read_other);
                mark_other(ins.a as usize, &mut read_other);
                mark_other(ins.b as usize, &mut read_other);
            }
            Op::CallSpread => {
                mark_other(ins.a as usize, &mut read_other);
                mark_other(ins.b as usize, &mut read_other);
                if ins.flags != 0 {
                    mark_other(ins.dst as usize, &mut read_other);
                }
            }
            Op::CreateClass => {
                mark_other(ins.a as usize, &mut read_other);
                if ins.b != 0xFFFF {
                    mark_other(ins.b as usize, &mut read_other);
                }
            }
            Op::NewObjectLiteral => {
                let base = ins.b as usize;
                for i in 0..ins.flags as usize {
                    mark_other(base + i, &mut read_other);
                }
            }
            Op::NewArray | Op::ConcatStr => {
                let base = ins.a as usize;
                for i in 0..ins.b as usize {
                    mark_other(base + i, &mut read_other);
                }
            }
            Op::Call | Op::Construct => {
                mark_other(ins.a as usize, &mut read_other);
                let base = ins.b as usize;
                for i in 0..ins.flags as usize {
                    mark_other(base + i, &mut read_other);
                }
            }
            Op::CallThis => {
                mark_other(ins.a as usize, &mut read_other);
                let base = ins.b as usize;
                for i in 0..(1 + ins.flags as usize) {
                    mark_other(base + i, &mut read_other);
                }
            }
            _ => {
                read_other.fill(true);
            }
        }
    }

    (0..n).map(|r| read_bitwise[r] && !read_other[r]).collect()
}

pub(crate) fn collect_block_leaders(chunk: &Chunk) -> FxHashSet<usize> {
    let mut leaders = FxHashSet::default();
    leaders.insert(0usize);
    for (pc, ins) in chunk.code.iter().enumerate() {
        match ins.op {
            Op::Jump
            | Op::JumpIfFalse
            | Op::JumpIfTrue
            | Op::JumpIfNullish
            | Op::JumpIfNotNullish => {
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
            Op::Return | Op::ReturnUndefined | Op::Throw => {
                if pc + 1 < chunk.code.len() {
                    leaders.insert(pc + 1);
                }
            }
            Op::PushHandler => {
                if ins.a != 0xFFFF {
                    leaders.insert(ins.a as usize);
                }
                if ins.b != 0xFFFF {
                    leaders.insert(ins.b as usize);
                }
            }
            _ => {}
        }
    }
    leaders
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum I32RegState {
    Uninit,
    Int,
    SelfFn,
}

struct PureI32Plan {
    entry_states: Vec<Option<Vec<I32RegState>>>,
    uses_self_global: bool,
    is_recursive: bool,
}

#[derive(Clone, Copy)]
struct I32KernelInfo {
    func_id: FuncId,
    uses_self_global: bool,
    is_recursive: bool,
    max_depth: usize,
}

/// Statically proves whether `chunk` can execute in a side-effect-free unboxed `i32` kernel
/// (returning `i64`: `0..=0xFFFF_FFFF` for a valid `i32` result, `-1` on arithmetic/speculative
/// bailout, or `-2` on stack-depth overflow).
///
/// Soundness guarantees:
/// - Zero heap mutations, zero global writes, zero external calls, zero observable side effects.
/// - Forward dataflow guarantees every read of an `i32` register is definitely initialized as `i32`,
///   and every `Call` invokes only `self` loaded via `GetGlobal(self_atom)` (guarded once at entry).
/// - Every `i32` overflow, `-0`, non-positive `Mod`, `Ushr >= 2^31`, or `ReturnUndefined` bails out
///   with `-1`, causing the wrapper to cleanly re-run the general boxed JIT function from scratch.
/// - Recursive calls decrement an unboxed `rem_depth: i32` register counter and return `-2` when
///   exhausted, causing the wrapper to throw `RangeError: Maximum call stack size exceeded`.
fn analyze_pure_i32(chunk: &Chunk, self_global: Option<(u32, u64)>) -> Option<PureI32Plan> {
    if chunk.has_rest_param
        || chunk.is_generator
        || chunk.uses_arguments
        || !chunk.upvalues.is_empty()
        || chunk.param_count > 4
        || chunk.max_regs > 64
        || chunk.code.is_empty()
    {
        return None;
    }

    let mut has_loop_or_self_call = false;
    for (pc, ins) in chunk.code.iter().enumerate() {
        match ins.op {
            Op::Jump if (ins.get_u32() as usize) <= pc => has_loop_or_self_call = true,
            Op::Call => has_loop_or_self_call = true,
            _ => {}
        }
    }
    if !has_loop_or_self_call {
        return None;
    }

    let max_regs = chunk.max_regs as usize;
    let code_len = chunk.code.len();
    let mut entry_states: Vec<Option<Vec<I32RegState>>> = vec![None; code_len];
    let mut init = vec![I32RegState::Uninit; max_regs];
    for slot in init.iter_mut().take(chunk.param_count as usize) {
        *slot = I32RegState::Int;
    }
    entry_states[0] = Some(init);

    let mut worklist = vec![0usize];
    let mut in_worklist = vec![false; code_len];
    in_worklist[0] = true;
    let mut uses_self_global = false;
    let mut is_recursive = false;

    while let Some(pc) = worklist.pop() {
        in_worklist[pc] = false;
        let mut state = match &entry_states[pc] {
            Some(s) => s.clone(),
            None => continue,
        };
        let ins = chunk.code[pc];
        let mut succs: [Option<usize>; 2] = [None, None];
        let mut succ_n = 0usize;

        let req_int = |s: &[I32RegState], r: u16| -> Option<()> {
            if (r as usize) < s.len() && s[r as usize] == I32RegState::Int {
                Some(())
            } else {
                None
            }
        };

        match ins.op {
            Op::LoadUndefined => {
                // Dead initialization (e.g. `let s = 0;` emits `LoadUndefined s; LoadInt s, 0;`):
                // leaves register `Uninit` so any read before overwrite cleanly rejects `pure_i32`.
                state[ins.dst as usize] = I32RegState::Uninit;
                if pc + 1 < code_len {
                    succs[0] = Some(pc + 1);
                    succ_n = 1;
                }
            }
            Op::LoadInt => {
                state[ins.dst as usize] = I32RegState::Int;
                if pc + 1 < code_len {
                    succs[0] = Some(pc + 1);
                    succ_n = 1;
                }
            }
            Op::Move => {
                let src = state[ins.a as usize];
                if src == I32RegState::Uninit {
                    return None;
                }
                state[ins.dst as usize] = src;
                if pc + 1 < code_len {
                    succs[0] = Some(pc + 1);
                    succ_n = 1;
                }
            }
            Op::Add
            | Op::Sub
            | Op::Mul
            | Op::Mod
            | Op::BitAnd
            | Op::BitOr
            | Op::BitXor
            | Op::Shl
            | Op::Shr
            | Op::Ushr => {
                req_int(&state, ins.a)?;
                req_int(&state, ins.b)?;
                state[ins.dst as usize] = I32RegState::Int;
                if pc + 1 < code_len {
                    succs[0] = Some(pc + 1);
                    succ_n = 1;
                }
            }
            Op::AddIntImm | Op::Neg | Op::BitNot => {
                req_int(&state, ins.a)?;
                state[ins.dst as usize] = I32RegState::Int;
                if pc + 1 < code_len {
                    succs[0] = Some(pc + 1);
                    succ_n = 1;
                }
            }
            Op::Inc | Op::Dec => {
                req_int(&state, ins.dst)?;
                state[ins.dst as usize] = I32RegState::Int;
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
            Op::GetGlobal => {
                let (self_atom, _) = self_global?;
                if ins.get_u32() != self_atom {
                    return None;
                }
                uses_self_global = true;
                state[ins.dst as usize] = I32RegState::SelfFn;
                if pc + 1 < code_len {
                    succs[0] = Some(pc + 1);
                    succ_n = 1;
                }
            }
            Op::Call => {
                self_global?;
                if ins.flags as u16 != chunk.param_count {
                    return None;
                }
                if state[ins.a as usize] != I32RegState::SelfFn {
                    return None;
                }
                let arg_base = ins.b as usize;
                for i in 0..ins.flags as usize {
                    req_int(&state, (arg_base + i) as u16)?;
                }
                is_recursive = true;
                state[ins.dst as usize] = I32RegState::Int;
                if pc + 1 < code_len {
                    succs[0] = Some(pc + 1);
                    succ_n = 1;
                }
            }
            Op::Return => {
                req_int(&state, ins.a)?;
            }
            Op::ReturnUndefined => {
                // Allowed: if reached at runtime, kernel bails out with `-1`.
            }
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
                        let a = existing[r];
                        let b = state[r];
                        if a != b {
                            let joined = match (a, b) {
                                (I32RegState::Uninit, _) | (_, I32RegState::Uninit) => {
                                    I32RegState::Uninit
                                }
                                // Conflicting Int vs SelfFn on join: drop to Uninit so any read rejects.
                                _ => I32RegState::Uninit,
                            };
                            if joined != a {
                                existing[r] = joined;
                                changed = true;
                            }
                        }
                    }
                }
            }
            if changed && !in_worklist[next_pc] {
                in_worklist[next_pc] = true;
                worklist.push(next_pc);
            }
        }
    }

    Some(PureI32Plan {
        entry_states,
        uses_self_global,
        is_recursive,
    })
}

#[allow(clippy::too_many_arguments)]
fn compile_pure_i32_kernel(
    module: &mut JITModule,
    builder_ctx: &mut FunctionBuilderContext,
    ctx: &mut cranelift_codegen::Context,
    func_id: FuncId,
    check_interrupt_id: FuncId,
    interrupt_word_addr: usize,
    chunk: &Chunk,
    plan: &PureI32Plan,
    bitwise_only_regs: &[bool],
) -> Option<()> {
    let target_config = module.target_config();
    let ptr_ty = target_config.pointer_type();
    let mem_trusted = MemFlagsData::trusted();
    let param_count = chunk.param_count as usize;
    let mut sig = module.make_signature();
    // Non-recursive pure_i32 kernels receive `vm_ptr` as arg 0 (zero recursion spill cost!) so
    // counted/general loops can call `jit_check_interrupt(vm, ticks)` directly on cold polls.
    // Recursive pure_i32 kernels (`fib(36)`) keep their compact `(p0.., rem_depth)` signature
    // and poll the pinned `Arc<AtomicU32>` address on `(rem_depth & 31) == 0`, returning `-3` on hit!
    if !plan.is_recursive {
        sig.params.push(AbiParam::new(ptr_ty));
    }
    for _ in 0..param_count {
        sig.params.push(AbiParam::new(types::I32));
    }
    if plan.is_recursive {
        sig.params.push(AbiParam::new(types::I64)); // rem_depth (0..=MAX_JIT_CALL_DEPTH)
    }
    sig.returns.push(AbiParam::new(types::I64));

    module.clear_context(ctx);
    ctx.func.signature = sig;
    let self_fref = module.declare_func_in_func(func_id, &mut ctx.func);
    let f_check_int = if !plan.is_recursive {
        Some(module.declare_func_in_func(check_interrupt_id, &mut ctx.func))
    } else {
        None
    };

    {
        let mut b = FunctionBuilder::new(&mut ctx.func, builder_ctx);
        let leaders = collect_block_leaders(chunk);

        let entry_block = b.create_block();
        b.append_block_params_for_function_params(entry_block);

        let mut pc_blocks: FxHashMap<usize, Block> = FxHashMap::default();
        for &pc in &leaders {
            if pc < chunk.code.len() && plan.entry_states[pc].is_some() {
                pc_blocks.insert(pc, b.create_block());
            }
        }
        let bail_block = b.create_block();
        let interrupt_block = b.create_block();
        b.set_cold_block(interrupt_block);
        let stack_ovf_block = if plan.is_recursive {
            Some(b.create_block())
        } else {
            None
        };
        let propagate_bail_block = if plan.is_recursive {
            let blk = b.create_block();
            b.append_block_param(blk, types::I64);
            Some(blk)
        } else {
            None
        };

        b.switch_to_block(entry_block);
        let (vm_ptr_opt, param_base) = if !plan.is_recursive {
            let vp = b.block_params(entry_block)[0];
            (Some(vp), 1usize)
        } else {
            (None, 0usize)
        };
        let depth_var = if plan.is_recursive {
            let v = b.declare_var(types::I64);
            let p = b.block_params(entry_block)[param_base + param_count];
            b.def_var(v, p);
            Some(v)
        } else {
            None
        };
        let zero_i32 = b.ins().iconst(types::I32, 0);
        let mut i32_vars = Vec::with_capacity(chunk.max_regs as usize);
        for _ in 0..chunk.max_regs {
            let var = b.declare_var(types::I32);
            b.def_var(var, zero_i32);
            i32_vars.push(var);
        }
        for i in 0..param_count {
            let p = b.block_params(entry_block)[param_base + i];
            b.def_var(i32_vars[i], p);
        }
        b.ins().jump(pc_blocks[&0], &[]);

        b.switch_to_block(bail_block);
        let neg1 = b.ins().iconst(types::I64, -1);
        b.ins().return_(&[neg1]);

        b.switch_to_block(interrupt_block);
        let neg3 = b.ins().iconst(types::I64, -3);
        b.ins().return_(&[neg3]);

        if let Some(stk_blk) = stack_ovf_block {
            b.switch_to_block(stk_blk);
            let neg2 = b.ins().iconst(types::I64, -2);
            b.ins().return_(&[neg2]);
        }
        if let Some(prop_blk) = propagate_bail_block {
            b.switch_to_block(prop_blk);
            let code = b.block_params(prop_blk)[0];
            b.ins().return_(&[code]);
        }

        let mut counted_loops: FxHashMap<usize, i32_loop::CountedI32Loop> = FxHashMap::default();
        let mut skip_loop_pcs = vec![false; chunk.code.len()];
        if !plan.is_recursive {
            for pc in 0..chunk.code.len() {
                if skip_loop_pcs[pc] || plan.entry_states[pc].is_none() {
                    continue;
                }
                if let Some(lp) =
                    i32_loop::detect_counted_i32_loop(chunk, &leaders, bitwise_only_regs, pc)
                {
                    for p in (lp.hdr_pc + 1)..=lp.back_pc {
                        skip_loop_pcs[p] = true;
                    }
                    counted_loops.insert(pc, lp);
                }
            }
        }

        let emit_i32_backedge_poll = |b: &mut FunctionBuilder, target_blk: Block| {
            if let (Some(vp), Some(fc)) = (vm_ptr_opt, f_check_int) {
                let iwp = b
                    .ins()
                    .load(ptr_ty, mem_trusted, vp, VM_INTERRUPT_WORD_PTR_OFFSET);
                pic::emit_interrupt_poll_to_block(b, vp, iwp, fc, 1, interrupt_block, target_blk);
            } else {
                let iptr = b.ins().iconst(ptr_ty, interrupt_word_addr as i64);
                let w = b
                    .ins()
                    .load(types::I32, pic::mem_interrupt_volatile(), iptr, 0);
                let nz = b.ins().icmp_imm_s(IntCC::NotEqual, w, 0);
                b.ins().brif(nz, interrupt_block, &[], target_blk, &[]);
            }
        };

        let mut terminated = true;
        // Within a basic block, once `depth_var > 0` has been verified and a recursive call
        // returns `next_depth = rem_depth - 1` in the upper 32 bits of `res64`, reuse it directly
        // for subsequent calls in the same block (zero extra callee-saved registers across calls!).
        let mut cached_next_depth: Option<ClVal> = None;
        for (pc, &ins) in chunk.code.iter().enumerate() {
            if skip_loop_pcs[pc] {
                continue;
            }
            let Some(ref state) = plan.entry_states[pc] else {
                continue;
            };
            if let Some(&blk) = pc_blocks.get(&pc) {
                if !terminated {
                    b.ins().jump(blk, &[]);
                }
                b.switch_to_block(blk);
                terminated = false;
                cached_next_depth = None;
            }
            if terminated {
                continue;
            }

            if let Some(lp) = counted_loops.get(&pc) {
                let exit_blk = pc_blocks[&lp.exit_pc];
                i32_loop::emit_counted_i32_loop_unrolled4(
                    &mut b,
                    chunk,
                    &i32_vars,
                    bitwise_only_regs,
                    bail_block,
                    exit_blk,
                    lp,
                    ptr_ty,
                    vm_ptr_opt.unwrap(),
                    VM_INTERRUPT_WORD_PTR_OFFSET,
                    f_check_int.unwrap(),
                    interrupt_block,
                );
                terminated = true;
                continue;
            }

            match ins.op {
                Op::LoadUndefined => {
                    // Guaranteed unread unless overwritten before any read (verified by `analyze_pure_i32`).
                }
                Op::LoadInt => {
                    let c = b.ins().iconst(types::I32, ins.get_i32() as i64);
                    b.def_var(i32_vars[ins.dst as usize], c);
                }
                Op::Move => {
                    if state[ins.a as usize] == I32RegState::Int {
                        let v = b.use_var(i32_vars[ins.a as usize]);
                        b.def_var(i32_vars[ins.dst as usize], v);
                    }
                }
                Op::GetGlobal => {
                    // Self global slot already verified once at wrapper entry; pure kernel cannot mutate globals.
                }
                Op::Add => {
                    let lhs = b.use_var(i32_vars[ins.a as usize]);
                    let rhs = b.use_var(i32_vars[ins.b as usize]);
                    if bitwise_only_regs[ins.dst as usize] {
                        let sum = b.ins().iadd(lhs, rhs);
                        b.def_var(i32_vars[ins.dst as usize], sum);
                    } else {
                        let (sum, ovf) = b.ins().sadd_overflow(lhs, rhs);
                        let ok = b.create_block();
                        b.ins().brif(ovf, bail_block, &[], ok, &[]);
                        b.switch_to_block(ok);
                        b.def_var(i32_vars[ins.dst as usize], sum);
                    }
                }
                Op::Sub => {
                    let lhs = b.use_var(i32_vars[ins.a as usize]);
                    let rhs = b.use_var(i32_vars[ins.b as usize]);
                    if bitwise_only_regs[ins.dst as usize] {
                        let diff = b.ins().isub(lhs, rhs);
                        b.def_var(i32_vars[ins.dst as usize], diff);
                    } else {
                        let (diff, ovf) = b.ins().ssub_overflow(lhs, rhs);
                        let ok = b.create_block();
                        b.ins().brif(ovf, bail_block, &[], ok, &[]);
                        b.switch_to_block(ok);
                        b.def_var(i32_vars[ins.dst as usize], diff);
                    }
                }
                Op::AddIntImm => {
                    let lhs = b.use_var(i32_vars[ins.a as usize]);
                    let imm = ins.b as i16 as i32;
                    let ri = b.ins().iconst(types::I32, imm as i64);
                    if bitwise_only_regs[ins.dst as usize] {
                        let sum = b.ins().iadd(lhs, ri);
                        b.def_var(i32_vars[ins.dst as usize], sum);
                    } else {
                        let (sum, ovf) = b.ins().sadd_overflow(lhs, ri);
                        let ok = b.create_block();
                        b.ins().brif(ovf, bail_block, &[], ok, &[]);
                        b.switch_to_block(ok);
                        b.def_var(i32_vars[ins.dst as usize], sum);
                    }
                }
                Op::Inc | Op::Dec => {
                    let delta = if ins.op == Op::Inc { 1i64 } else { -1i64 };
                    let cur = b.use_var(i32_vars[ins.dst as usize]);
                    let dc = b.ins().iconst(types::I32, delta);
                    let (next_i, ovf) = b.ins().sadd_overflow(cur, dc);
                    let ok = b.create_block();
                    b.ins().brif(ovf, bail_block, &[], ok, &[]);
                    b.switch_to_block(ok);
                    b.def_var(i32_vars[ins.dst as usize], next_i);
                }
                Op::Mul => {
                    let lhs = b.use_var(i32_vars[ins.a as usize]);
                    let rhs = b.use_var(i32_vars[ins.b as usize]);
                    let (prod, ovf) = b.ins().smul_overflow(lhs, rhs);
                    let chk_nz = b.create_block();
                    let ok = b.create_block();
                    b.ins().brif(ovf, bail_block, &[], chk_nz, &[]);

                    b.switch_to_block(chk_nz);
                    let is_z = b.ins().icmp_imm_s(IntCC::Equal, prod, 0);
                    let ored = b.ins().bor(lhs, rhs);
                    let any_neg = b.ins().icmp_imm_s(IntCC::SignedLessThan, ored, 0);
                    let neg_zero = b.ins().band(is_z, any_neg);
                    b.ins().brif(neg_zero, bail_block, &[], ok, &[]);

                    b.switch_to_block(ok);
                    b.def_var(i32_vars[ins.dst as usize], prod);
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
                    let u = b.ins().ushr(lhs, mask);
                    let non_neg = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, u, 0);
                    let ok = b.create_block();
                    b.ins().brif(non_neg, ok, &[], bail_block, &[]);
                    b.switch_to_block(ok);
                    b.def_var(i32_vars[ins.dst as usize], u);
                }
                Op::BitNot => {
                    let v = b.use_var(i32_vars[ins.a as usize]);
                    let nv = b.ins().bnot(v);
                    b.def_var(i32_vars[ins.dst as usize], nv);
                }
                Op::Jump => {
                    let tgt_pc = ins.get_u32() as usize;
                    let tgt = pc_blocks[&tgt_pc];
                    if tgt_pc <= pc {
                        emit_i32_backedge_poll(&mut b, tgt);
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
                        emit_i32_backedge_poll(&mut b, raw_tgt);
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
                        emit_i32_backedge_poll(&mut b, raw_tgt);
                    }
                    terminated = true;
                }
                Op::Call => {
                    let dvar = depth_var.unwrap();
                    let next_depth = if let Some(nd) = cached_next_depth {
                        nd
                    } else {
                        let rem_depth = b.use_var(dvar);
                        let depth_exhausted =
                            b.ins().icmp_imm_s(IntCC::SignedLessThanOrEqual, rem_depth, 0);
                        let do_call_blk = b.create_block();
                        b.ins().brif(
                            depth_exhausted,
                            stack_ovf_block.unwrap(),
                            &[],
                            do_call_blk,
                            &[],
                        );
                        b.switch_to_block(do_call_blk);
                        // Periodic zero-spill cross-thread interrupt poll on every 32nd recursion level.
                        let rem_mask = b.ins().band_imm_u(rem_depth, 31);
                        let do_poll = b.ins().icmp_imm_s(IntCC::Equal, rem_mask, 0);
                        let poll_blk = b.create_block();
                        b.set_cold_block(poll_blk);
                        let after_poll = b.create_block();
                        b.ins().brif(do_poll, poll_blk, &[], after_poll, &[]);
                        b.switch_to_block(poll_blk);
                        let iptr = b.ins().iconst(ptr_ty, interrupt_word_addr as i64);
                        let w = b
                            .ins()
                            .load(types::I32, pic::mem_interrupt_volatile(), iptr, 0);
                        let nz = b.ins().icmp_imm_s(IntCC::NotEqual, w, 0);
                        b.ins().brif(nz, interrupt_block, &[], after_poll, &[]);
                        b.switch_to_block(after_poll);
                        b.ins().iadd_imm_s(rem_depth, -1)
                    };

                    let arg_base = ins.b as usize;
                    let mut args = Vec::with_capacity(param_count + 1);
                    for i in 0..param_count {
                        args.push(b.use_var(i32_vars[arg_base + i]));
                    }
                    args.push(next_depth);
                    let call = b.ins().call(self_fref, &args);
                    let res64 = b.inst_results(call)[0];
                    let is_bail = b.ins().icmp_imm_s(IntCC::SignedLessThan, res64, 0);
                    let ok = b.create_block();
                    b.ins().brif(
                        is_bail,
                        propagate_bail_block.unwrap(),
                        &[res64.into()],
                        ok,
                        &[],
                    );
                    b.switch_to_block(ok);
                    let res32 = b.ins().ireduce(types::I32, res64);
                    b.def_var(i32_vars[ins.dst as usize], res32);
                    // Recover `next_depth` from upper 32 bits of `res64` so `depth_var` is
                    // NEVER live across `call` (zero extra callee-saved register spills!).
                    let ret_next_d = b.ins().ushr_imm_u(res64, 32);
                    let restored_d = b.ins().iadd_imm_s(ret_next_d, 1);
                    b.def_var(dvar, restored_d);
                    cached_next_depth = Some(ret_next_d);
                }
                Op::Return => {
                    let v = b.use_var(i32_vars[ins.a as usize]);
                    let lo = b.ins().uextend(types::I64, v);
                    let res64 = if let Some(dvar) = depth_var {
                        let d = b.use_var(dvar);
                        let hi = b.ins().ishl_imm_u(d, 32);
                        b.ins().bor(lo, hi)
                    } else {
                        lo
                    };
                    b.ins().return_(&[res64]);
                    terminated = true;
                }
                Op::ReturnUndefined => {
                    b.ins().jump(bail_block, &[]);
                    terminated = true;
                }
                _ => return None,
            }
        }
        if !terminated {
            b.ins().jump(bail_block, &[]);
        }

        b.seal_all_blocks();
        b.finalize(target_config);
    }

    module.define_function(func_id, ctx).ok()?;
    module.clear_context(ctx);
    Some(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SpecType {
    Uninit,
    Int,
    Float,
    Dyn,
}

impl SpecType {
    pub(crate) fn join(self, other: Self) -> Self {
        if self == other {
            return self;
        }
        match (self, other) {
            (Self::Uninit, _) | (_, Self::Uninit) => Self::Uninit,
            (Self::Int, Self::Float) | (Self::Float, Self::Int) => Self::Float,
            _ => Self::Dyn,
        }
    }
}

struct SpecInlinedCallSite {
    targets: Vec<(u32, inline_method::InlinedSpecMethodPlan)>,
    ret_type: SpecType,
}

/// General single-loop polymorphic receiver shape specialization plan:
/// dispatches ONCE on `recv_reg`'s hidden class after `def_pc`, then emits specialized
/// constant-slot, hoisted-overflow, value-cached bodies for each of the 2..=4 hot shapes,
/// reconverging at the shared loop latch `split_end_pc`.
struct LoopShapeSpec {
    def_pc: usize,
    split_end_pc: usize,
    recv_reg: u16,
    shapes: Vec<u32>,
    max_ov_idx: Vec<Option<usize>>,
    /// Per specialized shape: maps own `slot -> child_shape_id` for slots consistently holding
    /// an object of a single child shape (e.g. `ev.meta` in polymorphic event records).
    child_known_shape: Vec<FxHashMap<u16, u32>>,
    /// Indexed by `pc - (def_pc + 1)`: registers guaranteed to alias `recv_reg`.
    is_recv_alias: Vec<Vec<bool>>,
}

struct SpecLoopPlan {
    entry_states: Vec<Option<Vec<SpecType>>>,
    out_states: Vec<Option<Vec<SpecType>>>,
    prop_spec_kinds: Vec<pic::SlotSpecKind>,
    hot_arrs: Vec<u16>,
    verified_arrs: Vec<u8>,
    hot_shapes: Vec<(u16, u32)>,
    verified_shapes: Vec<u8>,
    hot_objs: Vec<u16>,
    verified_objs: Vec<u8>,
    fused_get_pcs: FxHashSet<usize>,
    inlined_calls: FxHashMap<usize, SpecInlinedCallSite>,
    cse_prop_src: FxHashMap<usize, u16>,
    loop_spec: Option<LoopShapeSpec>,
    uses_proto_guard: bool,
    expected_proto_epoch: u64,
}

/// Statically analyzes whether a read-only aggregation loop (monomorphic like `resumoCobranca` OR
/// 4-way polymorphic with overflow slots & 2-level inlined prototype methods like `aggregatePolymorphic`)
/// can be compiled as a compact unboxed `i32`/`f64` speculative kernel with a single shared
/// zero-side-effect bailout trampoline (`jit_deopt_interp`).
///
/// Guarantees:
/// - Zero mutations, zero arbitrary calls, zero allocations before any bailout point (`NewObjectLiteral`
///   is only permitted when no bailout or backward jump is reachable after it).
/// - Unboxed `i32` loop counters & integer accumulators, unboxed `f64` float accumulators in XMM
///   registers, hoisted dense array `(data_ptr, len)`, hoisted `objects_ptr` & `overflow_headers_ptr`,
///   single `proto_epoch` entry guard, branchless cmov PICs, and 2-level small-method inlining.
fn analyze_spec_loop_kernel(vm: &Vm, chunk: &Chunk, chunk_idx: usize) -> Option<SpecLoopPlan> {
    if chunk.has_rest_param
        || chunk.is_generator
        || chunk.uses_arguments
        || !chunk.upvalues.is_empty()
        || chunk.max_regs > 64
        || chunk.code.is_empty()
    {
        return None;
    }
    let has_backedge = chunk
        .code
        .iter()
        .enumerate()
        .any(|(pc, ins)| ins.op == Op::Jump && (ins.get_u32() as usize) <= pc);
    if !has_backedge {
        return None;
    }

    let leaders = collect_block_leaders(chunk);
    let fused_map = pic::find_fused_method_calls(chunk, &leaders);
    let mut fused_targets: FxHashMap<usize, Vec<pic::ResolvedMethodTarget>> = FxHashMap::default();
    let mut fused_get_pcs: FxHashSet<usize> = FxHashSet::default();
    for (&call_pc, &info) in &fused_map.by_call {
        let ic = chunk.prop_ics[info.ic_idx];
        if let Some(targets) = pic::resolve_ic_proto_methods(vm, ic) {
            fused_targets.insert(call_pc, targets);
            fused_get_pcs.insert(info.get_pc);
        }
    }

    let max_regs = chunk.max_regs as usize;
    let code_len = chunk.code.len();
    let mut prop_spec_kinds: Vec<pic::SlotSpecKind> = vec![pic::SlotSpecKind::Any; code_len];
    for (pc, ins) in chunk.code.iter().enumerate() {
        if ins.op == Op::GetProp && !fused_get_pcs.contains(&pc) {
            let ic = chunk.prop_ics[ins.b as usize];
            prop_spec_kinds[pc] = pic::sample_ic_num_kind(vm, ic);
        }
    }
    let mut entry_states: Vec<Option<Vec<SpecType>>> = vec![None; code_len];
    let mut out_states: Vec<Option<Vec<SpecType>>> = vec![None; code_len];
    let mut alloc_state: Vec<Option<bool>> = vec![None; code_len];
    let mut inlined_calls: FxHashMap<usize, SpecInlinedCallSite> = FxHashMap::default();
    let mut uses_proto_guard = false;

    let mut init = vec![SpecType::Uninit; max_regs];
    for slot in init.iter_mut().take(chunk.param_count as usize) {
        *slot = SpecType::Dyn;
    }
    entry_states[0] = Some(init);
    alloc_state[0] = Some(false);

    let mut worklist = vec![0usize];
    let mut in_wl = vec![false; code_len];
    in_wl[0] = true;

    while let Some(pc) = worklist.pop() {
        in_wl[pc] = false;
        let Some(mut state) = entry_states[pc].clone() else {
            continue;
        };
        let mut allocated = alloc_state[pc].unwrap_or(false);
        let ins = chunk.code[pc];
        let mut succs: [Option<usize>; 2] = [None, None];
        let mut succ_n = 0usize;

        let req_init = |s: &[SpecType], r: u16| -> Option<SpecType> {
            let t = *s.get(r as usize)?;
            if t == SpecType::Uninit {
                None
            } else {
                Some(t)
            }
        };

        if allocated {
            match ins.op {
                Op::Move => {
                    let t = req_init(&state, ins.a)?;
                    state[ins.dst as usize] = t;
                    if pc + 1 < code_len {
                        succs[0] = Some(pc + 1);
                        succ_n = 1;
                    }
                }
                Op::Return => {
                    req_init(&state, ins.a)?;
                }
                Op::ReturnUndefined => {}
                _ => return None,
            }
        } else {
            match ins.op {
                Op::LoadInt => {
                    state[ins.dst as usize] = SpecType::Int;
                    if pc + 1 < code_len {
                        succs[0] = Some(pc + 1);
                        succ_n = 1;
                    }
                }
                Op::LoadConst => {
                    let ci = ins.get_u32() as usize;
                    match chunk.consts.get(ci)? {
                        kodra_bytecode::Constant::Float(_) => {
                            state[ins.dst as usize] = SpecType::Float;
                        }
                        _ => return None,
                    }
                    if pc + 1 < code_len {
                        succs[0] = Some(pc + 1);
                        succ_n = 1;
                    }
                }
                Op::LoadUndefined | Op::LoadNull | Op::LoadBool | Op::LoadThis => {
                    state[ins.dst as usize] = SpecType::Dyn;
                    if pc + 1 < code_len {
                        succs[0] = Some(pc + 1);
                        succ_n = 1;
                    }
                }
                Op::Move => {
                    let t = req_init(&state, ins.a)?;
                    state[ins.dst as usize] = t;
                    if pc + 1 < code_len {
                        succs[0] = Some(pc + 1);
                        succ_n = 1;
                    }
                }
                Op::GetLength => {
                    if req_init(&state, ins.a)? != SpecType::Dyn {
                        return None;
                    }
                    state[ins.dst as usize] = SpecType::Int;
                    if pc + 1 < code_len {
                        succs[0] = Some(pc + 1);
                        succ_n = 1;
                    }
                }
                Op::GetElem => {
                    if req_init(&state, ins.a)? != SpecType::Dyn {
                        return None;
                    }
                    let kt = req_init(&state, ins.b)?;
                    if kt == SpecType::Float {
                        return None;
                    }
                    state[ins.dst as usize] = SpecType::Dyn;
                    if pc + 1 < code_len {
                        succs[0] = Some(pc + 1);
                        succ_n = 1;
                    }
                }
                Op::GetProp => {
                    if fused_get_pcs.contains(&pc) {
                        if req_init(&state, ins.a)? != SpecType::Dyn {
                            return None;
                        }
                        if pc + 1 < code_len {
                            succs[0] = Some(pc + 1);
                            succ_n = 1;
                        }
                    } else {
                        if req_init(&state, ins.a)? != SpecType::Dyn {
                            return None;
                        }
                        let ic = chunk.prop_ics[ins.b as usize];
                        let uses_proto = pic::validate_get_prop_ic_for_inline(vm, ic)?;
                        if uses_proto {
                            uses_proto_guard = true;
                        }
                        state[ins.dst as usize] = match prop_spec_kinds[pc] {
                            pic::SlotSpecKind::AlwaysInt => SpecType::Int,
                            pic::SlotSpecKind::AlwaysF64 => SpecType::Float,
                            _ => SpecType::Dyn,
                        };
                        if pc + 1 < code_len {
                            succs[0] = Some(pc + 1);
                            succ_n = 1;
                        }
                    }
                }
                Op::CallThis => {
                    let targets = fused_targets.get(&pc)?;
                    if req_init(&state, ins.b)? != SpecType::Dyn {
                        return None;
                    }
                    let argc = ins.flags as usize;
                    let arg_base = ins.b as usize + 1;
                    let mut arg_types = Vec::with_capacity(argc);
                    for i in 0..argc {
                        arg_types.push(req_init(&state, (arg_base + i) as u16)?);
                    }
                    let mut plans = Vec::with_capacity(targets.len());
                    let mut merged_ret: Option<SpecType> = None;
                    for t in targets {
                        let mplan = inline_method::analyze_inlined_spec_method(
                            vm,
                            t.callee_chunk_idx,
                            t.shape_id,
                            &arg_types,
                            0,
                            &[chunk_idx],
                        )?;
                        merged_ret = Some(match merged_ret {
                            None => mplan.ret_type,
                            Some(prev) => prev.join(mplan.ret_type),
                        });
                        plans.push((t.shape_id, mplan));
                    }
                    let ret_type = merged_ret?;
                    uses_proto_guard = true;
                    inlined_calls.insert(
                        pc,
                        SpecInlinedCallSite {
                            targets: plans,
                            ret_type,
                        },
                    );
                    state[ins.dst as usize] = ret_type;
                    if pc + 1 < code_len {
                        succs[0] = Some(pc + 1);
                        succ_n = 1;
                    }
                }
                Op::Add | Op::Sub | Op::Mul => {
                    let ta = req_init(&state, ins.a)?;
                    let tb = req_init(&state, ins.b)?;
                    state[ins.dst as usize] = if ta == SpecType::Int && tb == SpecType::Int {
                        SpecType::Int
                    } else {
                        SpecType::Float
                    };
                    if pc + 1 < code_len {
                        succs[0] = Some(pc + 1);
                        succ_n = 1;
                    }
                }
                Op::Div => {
                    req_init(&state, ins.a)?;
                    req_init(&state, ins.b)?;
                    state[ins.dst as usize] = SpecType::Float;
                    if pc + 1 < code_len {
                        succs[0] = Some(pc + 1);
                        succ_n = 1;
                    }
                }
                Op::Mod => {
                    let ta = req_init(&state, ins.a)?;
                    let tb = req_init(&state, ins.b)?;
                    if !matches!(ta, SpecType::Int | SpecType::Dyn)
                        || !matches!(tb, SpecType::Int | SpecType::Dyn)
                    {
                        return None;
                    }
                    state[ins.dst as usize] = SpecType::Int;
                    if pc + 1 < code_len {
                        succs[0] = Some(pc + 1);
                        succ_n = 1;
                    }
                }
                Op::AddIntImm => {
                    let ta = req_init(&state, ins.a)?;
                    state[ins.dst as usize] = if ta == SpecType::Int {
                        SpecType::Int
                    } else {
                        SpecType::Float
                    };
                    if pc + 1 < code_len {
                        succs[0] = Some(pc + 1);
                        succ_n = 1;
                    }
                }
                Op::Inc | Op::Dec => {
                    let td = req_init(&state, ins.dst)?;
                    state[ins.dst as usize] = if td == SpecType::Int {
                        SpecType::Int
                    } else {
                        SpecType::Float
                    };
                    if pc + 1 < code_len {
                        succs[0] = Some(pc + 1);
                        succ_n = 1;
                    }
                }
                Op::Neg => {
                    req_init(&state, ins.a)?;
                    state[ins.dst as usize] = SpecType::Float;
                    if pc + 1 < code_len {
                        succs[0] = Some(pc + 1);
                        succ_n = 1;
                    }
                }
                Op::BitAnd | Op::BitOr | Op::BitXor | Op::Shl | Op::Shr => {
                    let ta = req_init(&state, ins.a)?;
                    let tb = req_init(&state, ins.b)?;
                    if !matches!(ta, SpecType::Int | SpecType::Dyn)
                        || !matches!(tb, SpecType::Int | SpecType::Dyn)
                    {
                        return None;
                    }
                    state[ins.dst as usize] = SpecType::Int;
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
                Op::LtJumpFalse
                | Op::LteJumpFalse
                | Op::GtJumpFalse
                | Op::GteJumpFalse
                | Op::StrictEqJumpFalse
                | Op::StrictNeqJumpFalse => {
                    req_init(&state, ins.dst)?;
                    req_init(&state, ins.a)?;
                    let tgt = ins.b as usize;
                    if tgt >= code_len || pc + 1 >= code_len {
                        return None;
                    }
                    succs[0] = Some(tgt);
                    succs[1] = Some(pc + 1);
                    succ_n = 2;
                }
                Op::NewObjectLiteral => {
                    let base_r = ins.b as usize;
                    for i in 0..ins.flags as usize {
                        req_init(&state, (base_r + i) as u16)?;
                    }
                    state[ins.dst as usize] = SpecType::Dyn;
                    allocated = true;
                    if pc + 1 < code_len {
                        succs[0] = Some(pc + 1);
                        succ_n = 1;
                    }
                }
                Op::Return => {
                    req_init(&state, ins.a)?;
                }
                Op::ReturnUndefined => {}
                _ => return None,
            }
        }

        out_states[pc] = Some(state.clone());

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
            match alloc_state[next_pc] {
                None => {
                    alloc_state[next_pc] = Some(allocated);
                    changed = true;
                }
                Some(old_a) => {
                    let new_a = old_a || allocated;
                    if new_a != old_a {
                        alloc_state[next_pc] = Some(new_a);
                        changed = true;
                    }
                }
            }
            if changed && !in_wl[next_pc] {
                in_wl[next_pc] = true;
                worklist.push(next_pc);
            }
        }
    }

    // Local basic-block pure-property CSE (e.g., `ev.meta.priority + ev.meta.source` reuses `ev.meta`!)
    let mut cse_prop_src: FxHashMap<usize, u16> = FxHashMap::default();
    let mut known_props: FxHashMap<(u16, kodra_ast::Atom), u16> = FxHashMap::default();
    for (pc, &ins) in chunk.code.iter().enumerate() {
        if leaders.contains(&pc) {
            known_props.clear();
        }
        if entry_states[pc].is_none() || alloc_state[pc].unwrap_or(false) {
            known_props.clear();
            continue;
        }
        match ins.op {
            Op::GetProp if !fused_get_pcs.contains(&pc) => {
                let atom = chunk.prop_ics[ins.b as usize].atom;
                let key = (ins.a, atom);
                if let Some(&prev_reg) = known_props.get(&key) {
                    let src_ty = entry_states[pc].as_ref().unwrap()[prev_reg as usize];
                    let dst_ty = out_states[pc].as_ref().unwrap()[ins.dst as usize];
                    if src_ty == dst_ty {
                        cse_prop_src.insert(pc, prev_reg);
                        known_props.retain(|&(o, _), &mut v| o != ins.dst && v != ins.dst);
                        if ins.dst != ins.a {
                            known_props.insert(key, prev_reg);
                        }
                    } else {
                        known_props.retain(|&(o, _), &mut v| o != ins.dst && v != ins.dst);
                        if ins.dst != ins.a {
                            known_props.insert(key, ins.dst);
                        }
                    }
                } else {
                    known_props.retain(|&(o, _), &mut v| o != ins.dst && v != ins.dst);
                    if ins.dst != ins.a {
                        known_props.insert(key, ins.dst);
                    }
                }
            }
            Op::GetProp => {}
            _ => {
                if let Some(w) = pic::instr_writes_reg(ins) {
                    known_props.retain(|&(o, _), &mut v| o != w && v != w);
                }
            }
        }
    }

    // Collect hot arrays, monomorphic shapes, and polymorphic/general object registers
    let mut arr_counts: FxHashMap<u16, usize> = FxHashMap::default();
    let mut shape_counts: FxHashMap<(u16, u32), usize> = FxHashMap::default();
    let mut obj_counts: FxHashMap<u16, usize> = FxHashMap::default();
    for (pc, ins) in chunk.code.iter().enumerate() {
        if entry_states[pc].is_none() {
            continue;
        }
        match ins.op {
            Op::GetElem => *arr_counts.entry(ins.a).or_insert(0) += 1,
            Op::GetProp if !fused_get_pcs.contains(&pc) => {
                if let Some(&src_r) = cse_prop_src.get(&pc) {
                    *obj_counts.entry(src_r).or_insert(0) += 1;
                    *obj_counts.entry(ins.dst).or_insert(0) += 1;
                } else {
                    let ic = chunk.prop_ics[ins.b as usize];
                    if ic.state == 1 {
                        *shape_counts.entry((ins.a, ic.shape_id)).or_insert(0) += 1;
                    }
                    *obj_counts.entry(ins.a).or_insert(0) += 2;
                }
            }
            Op::CallThis => {
                *obj_counts.entry(ins.b).or_insert(0) += 2;
            }
            _ => {}
        }
    }
    // Include `Move` aliases whose dst or src is already an active object register
    for (pc, ins) in chunk.code.iter().enumerate() {
        if entry_states[pc].is_none() {
            continue;
        }
        if ins.op == Op::Move && obj_counts.contains_key(&ins.dst) {
            *obj_counts.entry(ins.a).or_insert(0) += 1;
        }
    }

    let mut arr_vec: Vec<(u16, usize)> = arr_counts.into_iter().collect();
    arr_vec.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    arr_vec.truncate(4);
    let hot_arrs: Vec<u16> = arr_vec.into_iter().map(|(r, _)| r).collect();

    let mut shape_vec: Vec<((u16, u32), usize)> = shape_counts
        .into_iter()
        .filter(|&(_, c)| c >= 2)
        .collect();
    shape_vec.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    shape_vec.truncate(8);
    let hot_shapes: Vec<(u16, u32)> = shape_vec.into_iter().map(|(k, _)| k).collect();

    let mut obj_vec: Vec<(u16, usize)> = obj_counts
        .into_iter()
        .filter(|&(_, c)| c >= 2)
        .collect();
    obj_vec.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    obj_vec.truncate(8);
    let hot_objs: Vec<u16> = obj_vec.into_iter().map(|(r, _)| r).collect();

    // Forward dataflow for definitely-verified arrays, mono shapes, and `(obj_addr, obj_shape)` pairs
    let mut arr_mask_in: Vec<Option<u8>> = vec![None; code_len];
    let mut shape_mask_in: Vec<Option<u8>> = vec![None; code_len];
    let mut obj_mask_in: Vec<Option<u8>> = vec![None; code_len];
    arr_mask_in[0] = Some(0);
    shape_mask_in[0] = Some(0);
    obj_mask_in[0] = Some(0);
    let mut wl2 = vec![0usize];
    let mut in_wl2 = vec![false; code_len];
    in_wl2[0] = true;

    while let Some(pc) = wl2.pop() {
        in_wl2[pc] = false;
        let (Some(mut am), Some(mut sm), Some(mut om)) =
            (arr_mask_in[pc], shape_mask_in[pc], obj_mask_in[pc])
        else {
            continue;
        };
        let ins = chunk.code[pc];
        let mut succs: [Option<usize>; 2] = [None, None];
        let mut succ_n = 0usize;

        match ins.op {
            Op::Jump => {
                succs[0] = Some(ins.get_u32() as usize);
                succ_n = 1;
            }
            Op::LtJumpFalse
            | Op::LteJumpFalse
            | Op::GtJumpFalse
            | Op::GteJumpFalse
            | Op::StrictEqJumpFalse
            | Op::StrictNeqJumpFalse => {
                succs[0] = Some(ins.b as usize);
                succs[1] = Some(pc + 1);
                succ_n = 2;
            }
            Op::Return | Op::ReturnUndefined | Op::Throw => {}
            Op::GetProp if fused_get_pcs.contains(&pc) => {
                if pc + 1 < code_len {
                    succs[0] = Some(pc + 1);
                    succ_n = 1;
                }
            }
            Op::Move => {
                let src_ok = hot_objs
                    .iter()
                    .position(|&r| r == ins.a)
                    .is_some_and(|si| (om & (1u8 << si)) != 0);
                if let Some(di) = hot_objs.iter().position(|&r| r == ins.dst) {
                    if src_ok {
                        om |= 1u8 << di;
                    } else {
                        om &= !(1u8 << di);
                    }
                }
                if let Some(idx) = hot_arrs.iter().position(|&r| r == ins.dst) {
                    am &= !(1u8 << idx);
                }
                for (idx, &(r, _)) in hot_shapes.iter().enumerate() {
                    if r == ins.dst {
                        sm &= !(1u8 << idx);
                    }
                }
                if pc + 1 < code_len {
                    succs[0] = Some(pc + 1);
                    succ_n = 1;
                }
            }
            Op::GetProp => {
                if let Some(&src_r) = cse_prop_src.get(&pc) {
                    let src_ok = hot_objs
                        .iter()
                        .position(|&r| r == src_r)
                        .is_some_and(|si| (om & (1u8 << si)) != 0);
                    if let Some(di) = hot_objs.iter().position(|&r| r == ins.dst) {
                        if src_ok {
                            om |= 1u8 << di;
                        } else {
                            om &= !(1u8 << di);
                        }
                    }
                } else {
                    let ic = chunk.prop_ics[ins.b as usize];
                    if ic.state == 1 {
                        if let Some(idx) = hot_shapes
                            .iter()
                            .position(|&(r, sid)| r == ins.a && sid == ic.shape_id)
                        {
                            sm |= 1u8 << idx;
                        }
                    }
                    if let Some(oi) = hot_objs.iter().position(|&r| r == ins.a) {
                        om |= 1u8 << oi;
                    }
                    if let Some(di) = hot_objs.iter().position(|&r| r == ins.dst) {
                        om &= !(1u8 << di);
                    }
                }
                if let Some(idx) = hot_arrs.iter().position(|&r| r == ins.dst) {
                    am &= !(1u8 << idx);
                }
                for (idx, &(r, _)) in hot_shapes.iter().enumerate() {
                    if r == ins.dst {
                        sm &= !(1u8 << idx);
                    }
                }
                if pc + 1 < code_len {
                    succs[0] = Some(pc + 1);
                    succ_n = 1;
                }
            }
            Op::CallThis => {
                if let Some(oi) = hot_objs.iter().position(|&r| r == ins.b) {
                    om |= 1u8 << oi;
                }
                if let Some(di) = hot_objs.iter().position(|&r| r == ins.dst) {
                    om &= !(1u8 << di);
                }
                if let Some(idx) = hot_arrs.iter().position(|&r| r == ins.dst) {
                    am &= !(1u8 << idx);
                }
                for (idx, &(r, _)) in hot_shapes.iter().enumerate() {
                    if r == ins.dst {
                        sm &= !(1u8 << idx);
                    }
                }
                if pc + 1 < code_len {
                    succs[0] = Some(pc + 1);
                    succ_n = 1;
                }
            }
            _ => {
                match ins.op {
                    Op::GetLength | Op::GetElem => {
                        if let Some(idx) = hot_arrs.iter().position(|&r| r == ins.a) {
                            am |= 1u8 << idx;
                        }
                    }
                    _ => {}
                }
                if let Some(idx) = hot_arrs.iter().position(|&r| r == ins.dst) {
                    am &= !(1u8 << idx);
                }
                for (idx, &(r, _)) in hot_shapes.iter().enumerate() {
                    if r == ins.dst {
                        sm &= !(1u8 << idx);
                    }
                }
                if let Some(di) = hot_objs.iter().position(|&r| r == ins.dst) {
                    om &= !(1u8 << di);
                }
                if pc + 1 < code_len {
                    succs[0] = Some(pc + 1);
                    succ_n = 1;
                }
            }
        }

        for next_pc in succs.iter().take(succ_n).flatten().copied() {
            if entry_states[next_pc].is_none() {
                continue;
            }
            let mut changed = false;
            match arr_mask_in[next_pc] {
                None => {
                    arr_mask_in[next_pc] = Some(am);
                    changed = true;
                }
                Some(old) => {
                    let j = old & am;
                    if j != old {
                        arr_mask_in[next_pc] = Some(j);
                        changed = true;
                    }
                }
            }
            match shape_mask_in[next_pc] {
                None => {
                    shape_mask_in[next_pc] = Some(sm);
                    changed = true;
                }
                Some(old) => {
                    let j = old & sm;
                    if j != old {
                        shape_mask_in[next_pc] = Some(j);
                        changed = true;
                    }
                }
            }
            match obj_mask_in[next_pc] {
                None => {
                    obj_mask_in[next_pc] = Some(om);
                    changed = true;
                }
                Some(old) => {
                    let j = old & om;
                    if j != old {
                        obj_mask_in[next_pc] = Some(j);
                        changed = true;
                    }
                }
            }
            if changed && !in_wl2[next_pc] {
                in_wl2[next_pc] = true;
                wl2.push(next_pc);
            }
        }
    }

    let loop_spec = analyze_loop_shape_spec(
        vm,
        chunk,
        &leaders,
        &entry_states,
        &fused_get_pcs,
        &inlined_calls,
        &cse_prop_src,
    );

    Some(SpecLoopPlan {
        entry_states,
        out_states,
        prop_spec_kinds,
        hot_arrs,
        verified_arrs: arr_mask_in.into_iter().map(|m| m.unwrap_or(0)).collect(),
        hot_shapes,
        verified_shapes: shape_mask_in.into_iter().map(|m| m.unwrap_or(0)).collect(),
        hot_objs,
        verified_objs: obj_mask_in.into_iter().map(|m| m.unwrap_or(0)).collect(),
        fused_get_pcs,
        inlined_calls,
        cse_prop_src,
        loop_spec,
        uses_proto_guard,
        expected_proto_epoch: vm.proto_epoch,
    })
}

fn analyze_loop_shape_spec(
    vm: &Vm,
    chunk: &Chunk,
    leaders: &FxHashSet<usize>,
    entry_states: &[Option<Vec<SpecType>>],
    fused_get_pcs: &FxHashSet<usize>,
    inlined_calls: &FxHashMap<usize, SpecInlinedCallSite>,
    cse_prop_src: &FxHashMap<usize, u16>,
) -> Option<LoopShapeSpec> {
    // Find unique natural single-backedge loop
    let mut backedges = Vec::new();
    for (pc, ins) in chunk.code.iter().enumerate() {
        if entry_states[pc].is_some() && ins.op == Op::Jump {
            let tgt = ins.get_u32() as usize;
            if tgt <= pc {
                backedges.push((tgt, pc));
            }
        }
    }
    if backedges.len() != 1 {
        return None;
    }
    let (header_pc, latch_pc) = backedges[0];
    if header_pc >= latch_pc {
        return None;
    }
    let hdr_ins = chunk.code[header_pc];
    if !matches!(
        hdr_ins.op,
        Op::LtJumpFalse | Op::LteJumpFalse | Op::GtJumpFalse | Op::GteJumpFalse
    ) {
        return None;
    }
    let exit_pc = hdr_ins.b as usize;
    if exit_pc <= latch_pc {
        return None;
    }

    // Verify single-entry loop: no external jumps into `(header_pc + 1)..=latch_pc`
    for (pc, ins) in chunk.code.iter().enumerate() {
        if entry_states[pc].is_none() || (pc >= header_pc && pc <= latch_pc) {
            continue;
        }
        let tgt = match ins.op {
            Op::Jump => Some(ins.get_u32() as usize),
            Op::LtJumpFalse
            | Op::LteJumpFalse
            | Op::GtJumpFalse
            | Op::GteJumpFalse
            | Op::StrictEqJumpFalse
            | Op::StrictNeqJumpFalse => Some(ins.b as usize),
            _ => None,
        };
        if let Some(t) = tgt {
            if t > header_pc && t <= latch_pc {
                return None;
            }
        }
    }

    // Find first `GetElem` defining a loop-variant object in the straight-line prefix after header
    let mut def_pc_opt = None;
    for pc in (header_pc + 1)..latch_pc {
        if leaders.contains(&pc) && pc != header_pc + 1 {
            break;
        }
        let ins = chunk.code[pc];
        if ins.op == Op::GetElem {
            def_pc_opt = Some((pc, ins.dst));
            break;
        }
        if matches!(
            ins.op,
            Op::Jump
                | Op::LtJumpFalse
                | Op::LteJumpFalse
                | Op::GtJumpFalse
                | Op::GteJumpFalse
                | Op::StrictEqJumpFalse
                | Op::StrictNeqJumpFalse
                | Op::Return
                | Op::ReturnUndefined
        ) {
            break;
        }
    }
    let (def_pc, recv_reg) = def_pc_opt?;

    // Find earliest PC in `(def_pc + 1)..=latch_pc` where `recv_reg` is overwritten (or `latch_pc`)
    let mut split_end_pc = latch_pc;
    for pc in (def_pc + 1)..latch_pc {
        if entry_states[pc].is_none() {
            continue;
        }
        if pic::instr_writes_reg(chunk.code[pc]) == Some(recv_reg) {
            split_end_pc = pc;
            break;
        }
    }
    if split_end_pc <= def_pc + 1 {
        return None;
    }

    // Verify all jumps inside `(def_pc + 1)..split_end_pc` stay strictly within `(def_pc + 1)..=split_end_pc`
    // and are forward-only (acyclic), and nothing in `split_end_pc..=latch_pc` jumps back inside it.
    for pc in (def_pc + 1)..split_end_pc {
        if entry_states[pc].is_none() {
            continue;
        }
        let ins = chunk.code[pc];
        let tgt = match ins.op {
            Op::Jump => Some(ins.get_u32() as usize),
            Op::LtJumpFalse
            | Op::LteJumpFalse
            | Op::GtJumpFalse
            | Op::GteJumpFalse
            | Op::StrictEqJumpFalse
            | Op::StrictNeqJumpFalse => Some(ins.b as usize),
            Op::Return | Op::ReturnUndefined | Op::NewObjectLiteral => return None,
            _ => None,
        };
        if let Some(t) = tgt {
            if t <= pc || t > split_end_pc {
                return None;
            }
        }
    }
    for pc in split_end_pc..=latch_pc {
        if entry_states[pc].is_none() {
            continue;
        }
        let ins = chunk.code[pc];
        let tgt = match ins.op {
            Op::Jump => Some(ins.get_u32() as usize),
            Op::LtJumpFalse
            | Op::LteJumpFalse
            | Op::GtJumpFalse
            | Op::GteJumpFalse
            | Op::StrictEqJumpFalse
            | Op::StrictNeqJumpFalse => Some(ins.b as usize),
            _ => None,
        };
        if let Some(t) = tgt {
            if t > def_pc && t < split_end_pc {
                return None;
            }
        }
    }

    // Forward DAG pass to track registers guaranteed to alias `recv_reg` across `(def_pc + 1)..split_end_pc`
    let base_pc = def_pc + 1;
    let span = split_end_pc - base_pc;
    let max_regs = chunk.max_regs as usize;
    let mut alias_in: Vec<Option<Vec<bool>>> = vec![None; span];
    let mut init_alias = vec![false; max_regs];
    init_alias[recv_reg as usize] = true;
    alias_in[0] = Some(init_alias);

    for off in 0..span {
        let pc = base_pc + off;
        let Some(mut cur) = alias_in[off].clone() else {
            continue;
        };
        let ins = chunk.code[pc];
        let mut succs: [Option<usize>; 2] = [None, None];
        let sn;
        match ins.op {
            Op::Jump => {
                succs[0] = Some(ins.get_u32() as usize);
                sn = 1;
            }
            Op::LtJumpFalse
            | Op::LteJumpFalse
            | Op::GtJumpFalse
            | Op::GteJumpFalse
            | Op::StrictEqJumpFalse
            | Op::StrictNeqJumpFalse => {
                succs[0] = Some(ins.b as usize);
                succs[1] = Some(pc + 1);
                sn = 2;
            }
            Op::GetProp if fused_get_pcs.contains(&pc) => {
                succs[0] = Some(pc + 1);
                sn = 1;
            }
            Op::Move => {
                cur[ins.dst as usize] = cur[ins.a as usize];
                succs[0] = Some(pc + 1);
                sn = 1;
            }
            _ => {
                if let Some(w) = pic::instr_writes_reg(ins) {
                    cur[w as usize] = false;
                }
                succs[0] = Some(pc + 1);
                sn = 1;
            }
        }
        for nxt in succs.iter().take(sn).flatten().copied() {
            if nxt >= base_pc && nxt < split_end_pc {
                let noff = nxt - base_pc;
                match &mut alias_in[noff] {
                    None => alias_in[noff] = Some(cur.clone()),
                    Some(existing) => {
                        for r in 0..max_regs {
                            existing[r] = existing[r] && cur[r];
                        }
                    }
                }
            }
        }
    }

    let is_recv_alias: Vec<Vec<bool>> = alias_in
        .into_iter()
        .map(|opt| opt.unwrap_or_else(|| vec![false; max_regs]))
        .collect();

    // Narrow `split_end_pc` to right after the LAST use of `recv_reg` (or its aliases) if safe,
    // so post-receiver code (e.g. `if k === 1 ... else if k === 2 ...`) is NOT duplicated K times!
    let mut last_recv_use_pc = def_pc;
    for off in 0..span {
        let pc = base_pc + off;
        if entry_states[pc].is_none() || fused_get_pcs.contains(&pc) {
            continue;
        }
        let ins = chunk.code[pc];
        let reads_alias = match ins.op {
            Op::GetProp => is_recv_alias[off][ins.a as usize],
            Op::CallThis => is_recv_alias[off][ins.b as usize],
            _ => (0..max_regs).any(|r| is_recv_alias[off][r] && pic::instr_reads_reg(ins, r as u16)),
        };
        if reads_alias {
            last_recv_use_pc = pc;
        }
    }
    let narrowed_end = last_recv_use_pc + 1;
    if narrowed_end > base_pc && narrowed_end < split_end_pc {
        // Safe to narrow iff no jump inside `base_pc..narrowed_end` jumps past `narrowed_end`
        // and no jump inside `narrowed_end..=latch_pc` jumps into `base_pc..narrowed_end`.
        let mut can_narrow = true;
        for pc in base_pc..narrowed_end {
            let ins = chunk.code[pc];
            let tgt = match ins.op {
                Op::Jump => Some(ins.get_u32() as usize),
                Op::LtJumpFalse
                | Op::LteJumpFalse
                | Op::GtJumpFalse
                | Op::GteJumpFalse
                | Op::StrictEqJumpFalse
                | Op::StrictNeqJumpFalse => Some(ins.b as usize),
                _ => None,
            };
            if let Some(t) = tgt {
                if t > narrowed_end {
                    can_narrow = false;
                    break;
                }
            }
        }
        if can_narrow {
            split_end_pc = narrowed_end;
        }
    }
    let span = split_end_pc - base_pc;
    let is_recv_alias: Vec<Vec<bool>> = is_recv_alias.into_iter().take(span).collect();

    // Collect polymorphic shapes from all `GetProp` / `CallThis` sites on `recv_reg` (or aliases)
    let mut shapes: Option<Vec<u32>> = None;
    let mut poly_sites = 0usize;
    let mut has_poly_call = false;

    for off in 0..span {
        let pc = base_pc + off;
        if entry_states[pc].is_none() || fused_get_pcs.contains(&pc) || cse_prop_src.contains_key(&pc)
        {
            continue;
        }
        let ins = chunk.code[pc];
        match ins.op {
            Op::GetProp if is_recv_alias[off][ins.a as usize] => {
                let ic = chunk.prop_ics[ins.b as usize];
                if ic.state == 4 && ic.pic_len >= 2 {
                    poly_sites += 1;
                    let s_list: Vec<u32> = ic.entries[..(ic.pic_len as usize)]
                        .iter()
                        .map(|e| e.shape_id)
                        .collect();
                    match &shapes {
                        None => shapes = Some(s_list),
                        Some(existing) => {
                            if !existing.iter().all(|s| s_list.contains(s)) {
                                return None;
                            }
                        }
                    }
                } else {
                    return None;
                }
            }
            Op::CallThis if is_recv_alias[off][ins.b as usize] => {
                let site = inlined_calls.get(&pc)?;
                if site.targets.len() >= 2 {
                    poly_sites += 1;
                    has_poly_call = true;
                    let s_list: Vec<u32> = site.targets.iter().map(|(sid, _)| *sid).collect();
                    match &shapes {
                        None => shapes = Some(s_list),
                        Some(existing) => {
                            if !existing.iter().all(|s| s_list.contains(s)) {
                                return None;
                            }
                        }
                    }
                } else {
                    return None;
                }
            }
            _ => {}
        }
    }

    let shapes = shapes?;
    if shapes.len() < 2 || shapes.len() > 4 || !(poly_sites >= 3 || (has_poly_call && poly_sites >= 2))
    {
        return None;
    }

    // Compute max overflow index AND known child-object shapes accessed on `recv_reg` for each specialized shape
    let mut max_ov_idx: Vec<Option<usize>> = vec![None; shapes.len()];
    let mut child_known_shape: Vec<FxHashMap<u16, u32>> = vec![FxHashMap::default(); shapes.len()];
    for (si, &sid) in shapes.iter().enumerate() {
        let mut best: Option<usize> = None;
        for off in 0..span {
            let pc = base_pc + off;
            if entry_states[pc].is_none()
                || fused_get_pcs.contains(&pc)
                || cse_prop_src.contains_key(&pc)
            {
                continue;
            }
            let ins = chunk.code[pc];
            match ins.op {
                Op::GetProp if is_recv_alias[off][ins.a as usize] => {
                    let ic = chunk.prop_ics[ins.b as usize];
                    if let Some(e) = ic.entries[..(ic.pic_len as usize)]
                        .iter()
                        .find(|e| e.shape_id == sid)
                    {
                        if e.kind == 1 {
                            if (e.slot as usize) >= INLINE_SLOTS {
                                let ov = (e.slot as usize) - INLINE_SLOTS;
                                best = Some(best.map_or(ov, |b| b.max(ov)));
                            }
                            if let pic::SlotSpecKind::AlwaysObjShape(cs) =
                                pic::sample_shape_slot_kind(vm, sid, e.slot)
                            {
                                child_known_shape[si].insert(e.slot, cs);
                            }
                        }
                    }
                }
                Op::CallThis if is_recv_alias[off][ins.b as usize] => {
                    if let Some(site) = inlined_calls.get(&pc) {
                        if let Some((_, mplan)) = site.targets.iter().find(|(s, _)| *s == sid) {
                            if let Some(ov) = mplan.max_this_ov_idx() {
                                best = Some(best.map_or(ov, |b| b.max(ov)));
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        max_ov_idx[si] = best;
    }

    Some(LoopShapeSpec {
        def_pc,
        split_end_pc,
        recv_reg,
        shapes,
        max_ov_idx,
        child_known_shape,
        is_recv_alias,
    })
}

pub(crate) fn needs_spec_coercion(from: &[SpecType], to: &[SpecType]) -> bool {
    for r in 0..from.len() {
        if to[r] != SpecType::Uninit && from[r] != to[r] {
            return true;
        }
    }
    false
}

struct KnownRecvSpec<'a> {
    shape_id: u32,
    obj_addr: ClVal,
    ov_ptr: Option<ClVal>,
    child_known_shape: &'a FxHashMap<u16, u32>,
    is_recv_alias: &'a [Vec<bool>],
    base_pc: usize,
}

struct SpecEmitCtx<'a> {
    vm: &'a Vm,
    chunk: &'a Chunk,
    chunk_idx: usize,
    plan: &'a SpecLoopPlan,
    bitwise_only_regs: &'a [bool],
    ptr_ty: types::Type,
    mem_trusted: MemFlagsData,
    mem_plain: MemFlagsData,
    vm_ptr: ClVal,
    int_word_ptr: ClVal,
    this_val: ClVal,
    objs_ptr: ClVal,
    ov_hdrs_ptr: ClVal,
    bail_block: Block,
    exc_block: Block,
    scratch_slot: cranelift_codegen::ir::StackSlot,
    f_new_obj_lit: FuncRef,
    f_check_int: FuncRef,
    i32_vars: &'a [Option<Variable>],
    f64_vars: &'a [Option<Variable>],
    dyn_vars: &'a [Option<Variable>],
    arr_data_vars: &'a [Variable],
    arr_len_vars: &'a [Variable],
    shape_addr_vars: &'a [Variable],
    obj_addr_vars: &'a [Variable],
    obj_shape_vars: &'a [Variable],
}

fn emit_spec_range(
    b: &mut FunctionBuilder,
    ec: &SpecEmitCtx<'_>,
    start_pc: usize,
    end_pc: usize,
    pc_blocks: &FxHashMap<usize, Block>,
    known: Option<&KnownRecvSpec<'_>>,
    init_terminated: bool,
    init_prev_out: Option<&[SpecType]>,
) -> bool {
    let max_regs = ec.chunk.max_regs as usize;
    let mut terminated = init_terminated;
    let mut prev_out_state = init_prev_out;

    // Straight-line dominating facts for `known` receiver (cleared/frozen at first branch)
    let mut in_dom_prefix = known.is_some();
    let mut dom_slot_val: FxHashMap<u16, ClVal> = FxHashMap::default();
    let mut dom_slot_i32: FxHashMap<u16, ClVal> = FxHashMap::default();
    let mut dom_slot_f64: FxHashMap<u16, ClVal> = FxHashMap::default();
    let mut dom_child_verified: FxHashMap<u16, (ClVal, u32)> = FxHashMap::default();
    let mut reg_from_recv_slot: Vec<Option<u16>> = vec![None; max_regs];
    // Basic-block local tracking for expected/verified child-object shape & i32 constants
    let mut reg_expected_shape: Vec<Option<u32>> = vec![None; max_regs];
    let mut reg_verified_const_shape: Vec<Option<(ClVal, u32)>> = vec![None; max_regs];
    let mut const_i32: Vec<Option<i32>> = vec![None; max_regs];
    // Basic-block local PIC shape-set verification for skipping duplicate `any` bail branches
    let mut verified_pic_shapes: Vec<Option<Vec<u32>>> = vec![None; max_regs];
    // Deferred pure bailout flag (`1 = bail`), flushed once before branches, returns, or `srem`.
    let mut deferred_bail: Option<ClVal> = None;

    let emit_spec_as_f64 = |b: &mut FunctionBuilder,
                            reg: usize,
                            ty: SpecType,
                            reg_slots: &[Option<u16>],
                            dom_f64: &mut FxHashMap<u16, ClVal>,
                            record_dom: bool,
                            def_bail: &mut Option<ClVal>|
     -> ClVal {
        match ty {
            SpecType::Int => {
                let iv = b.use_var(ec.i32_vars[reg].unwrap());
                b.ins().fcvt_from_sint(types::F64, iv)
            }
            SpecType::Float => b.use_var(ec.f64_vars[reg].unwrap()),
            SpecType::Dyn => {
                if let Some(slot) = reg_slots[reg] {
                    if let Some(&fv) = dom_f64.get(&slot) {
                        return fv;
                    }
                }
                let v = b.use_var(ec.dyn_vars[reg].unwrap());
                let bad = pic::emit_is_not_num(b, v);
                pic::record_deferred_bail(b, def_bail, bad);
                let fv = inline_method::emit_unchecked_num_to_f64(b, v, ec.mem_plain);
                if record_dom {
                    if let Some(slot) = reg_slots[reg] {
                        dom_f64.insert(slot, fv);
                    }
                }
                fv
            }
            SpecType::Uninit => unreachable!(),
        }
    };

    let emit_pair_as_f64 = |b: &mut FunctionBuilder,
                            ra: usize,
                            ta: SpecType,
                            rb: usize,
                            tb: SpecType,
                            reg_slots: &[Option<u16>],
                            dom_f64: &mut FxHashMap<u16, ClVal>,
                            record_dom: bool,
                            def_bail: &mut Option<ClVal>|
     -> (ClVal, ClVal) {
        if ta == SpecType::Dyn && tb == SpecType::Dyn {
            let ca = reg_slots[ra].and_then(|s| dom_f64.get(&s).copied());
            let cb = reg_slots[rb].and_then(|s| dom_f64.get(&s).copied());
            if ca.is_none() && cb.is_none() {
                let va = b.use_var(ec.dyn_vars[ra].unwrap());
                let vb = b.use_var(ec.dyn_vars[rb].unwrap());
                let max_v = b.ins().umax(va, vb);
                let bad = pic::emit_is_not_num(b, max_v);
                pic::record_deferred_bail(b, def_bail, bad);
                let fa = inline_method::emit_unchecked_num_to_f64(b, va, ec.mem_plain);
                let fb = inline_method::emit_unchecked_num_to_f64(b, vb, ec.mem_plain);
                if record_dom {
                    if let Some(sa) = reg_slots[ra] {
                        dom_f64.insert(sa, fa);
                    }
                    if let Some(sb) = reg_slots[rb] {
                        dom_f64.insert(sb, fb);
                    }
                }
                return (fa, fb);
            }
        }
        let fa = emit_spec_as_f64(b, ra, ta, reg_slots, dom_f64, record_dom, def_bail);
        let fb = emit_spec_as_f64(b, rb, tb, reg_slots, dom_f64, record_dom, def_bail);
        (fa, fb)
    };

    let emit_spec_as_i32 = |b: &mut FunctionBuilder,
                            reg: usize,
                            ty: SpecType,
                            def_bail: &mut Option<ClVal>|
     -> ClVal {
        match ty {
            SpecType::Int => b.use_var(ec.i32_vars[reg].unwrap()),
            SpecType::Dyn => {
                let v = b.use_var(ec.dyn_vars[reg].unwrap());
                let bad = pic::emit_is_not_tag(b, v, TAG_INT);
                pic::record_deferred_bail(b, def_bail, bad);
                b.ins().ireduce(types::I32, v)
            }
            _ => unreachable!(),
        }
    };

    let emit_box_reg = |b: &mut FunctionBuilder, reg: usize, ty: SpecType| -> ClVal {
        match ty {
            SpecType::Int => {
                let iv = b.use_var(ec.i32_vars[reg].unwrap());
                let ext = b.ins().uextend(types::I64, iv);
                let tag_c = b.ins().iconst(types::I64, TAG_INT as i64);
                b.ins().bor(ext, tag_c)
            }
            SpecType::Float => {
                let fv = b.use_var(ec.f64_vars[reg].unwrap());
                b.ins().bitcast(types::I64, ec.mem_plain, fv)
            }
            SpecType::Dyn => b.use_var(ec.dyn_vars[reg].unwrap()),
            SpecType::Uninit => b.ins().iconst(types::I64, Value::UNDEFINED.bits() as i64),
        }
    };

    let emit_spec_jump = |b: &mut FunctionBuilder, cur_pc: usize, tgt_pc: usize| {
        let raw_tgt = pc_blocks[&tgt_pc];
        if tgt_pc <= cur_pc {
            pic::emit_interrupt_poll_to_block(
                b,
                ec.vm_ptr,
                ec.int_word_ptr,
                ec.f_check_int,
                1,
                ec.exc_block,
                raw_tgt,
            );
        } else {
            b.ins().jump(raw_tgt, &[]);
        }
    };

    let emit_branch_with_coercion = |b: &mut FunctionBuilder,
                                     cur_pc: usize,
                                     cond: ClVal,
                                     out_s: &[SpecType],
                                     t_pc: usize,
                                     f_pc: usize| {
        let t_in = ec.plan.entry_states[t_pc].as_ref().unwrap();
        let f_in = ec.plan.entry_states[f_pc].as_ref().unwrap();
        let nt = needs_spec_coercion(out_s, t_in) || t_pc <= cur_pc;
        let nf = needs_spec_coercion(out_s, f_in) || f_pc <= cur_pc;
        let t_blk = if nt { b.create_block() } else { pc_blocks[&t_pc] };
        let f_blk = if nf { b.create_block() } else { pc_blocks[&f_pc] };
        b.ins().brif(cond, t_blk, &[], f_blk, &[]);
        if nt {
            b.switch_to_block(t_blk);
            if needs_spec_coercion(out_s, t_in) {
                inline_method::emit_opt_spec_coercions(
                    b,
                    out_s,
                    t_in,
                    ec.i32_vars,
                    ec.f64_vars,
                    ec.dyn_vars,
                    ec.mem_plain,
                );
            }
            emit_spec_jump(b, cur_pc, t_pc);
        }
        if nf {
            b.switch_to_block(f_blk);
            if needs_spec_coercion(out_s, f_in) {
                inline_method::emit_opt_spec_coercions(
                    b,
                    out_s,
                    f_in,
                    ec.i32_vars,
                    ec.f64_vars,
                    ec.dyn_vars,
                    ec.mem_plain,
                );
            }
            emit_spec_jump(b, cur_pc, f_pc);
        }
    };

    for pc in start_pc..end_pc {
        let ins = ec.chunk.code[pc];
        let Some(ref in_s) = ec.plan.entry_states[pc] else {
            continue;
        };
        let out_s = ec.plan.out_states[pc].as_ref().unwrap();
        if let Some(&blk) = pc_blocks.get(&pc) {
            if !terminated {
                pic::flush_deferred_bail(b, &mut deferred_bail, ec.bail_block);
                if let Some(prev_s) = prev_out_state {
                    inline_method::emit_opt_spec_coercions(
                        b,
                        prev_s,
                        in_s,
                        ec.i32_vars,
                        ec.f64_vars,
                        ec.dyn_vars,
                        ec.mem_plain,
                    );
                }
                b.ins().jump(blk, &[]);
            }
            b.switch_to_block(blk);
            terminated = false;
            deferred_bail = None;
            if pc > start_pc {
                in_dom_prefix = false;
            }
            reg_from_recv_slot.fill(None);
            reg_expected_shape.fill(None);
            reg_verified_const_shape.fill(None);
            const_i32.fill(None);
            verified_pic_shapes.fill(None);
        }
        if terminated {
            continue;
        }

        match ins.op {
            Op::LoadInt => {
                let imm = ins.get_i32();
                let c = b.ins().iconst(types::I32, imm as i64);
                b.def_var(ec.i32_vars[ins.dst as usize].unwrap(), c);
                reg_from_recv_slot[ins.dst as usize] = None;
                reg_expected_shape[ins.dst as usize] = None;
                reg_verified_const_shape[ins.dst as usize] = None;
                const_i32[ins.dst as usize] = Some(imm);
                verified_pic_shapes[ins.dst as usize] = None;
            }
            Op::LoadConst => {
                if let kodra_bytecode::Constant::Float(f) = ec.chunk.consts[ins.get_u32() as usize]
                {
                    let c = b.ins().f64const(f);
                    b.def_var(ec.f64_vars[ins.dst as usize].unwrap(), c);
                    reg_from_recv_slot[ins.dst as usize] = None;
                    reg_expected_shape[ins.dst as usize] = None;
                    reg_verified_const_shape[ins.dst as usize] = None;
                    const_i32[ins.dst as usize] = None;
                    verified_pic_shapes[ins.dst as usize] = None;
                }
            }
            Op::LoadUndefined => {
                let c = b.ins().iconst(types::I64, Value::UNDEFINED.bits() as i64);
                b.def_var(ec.dyn_vars[ins.dst as usize].unwrap(), c);
                reg_from_recv_slot[ins.dst as usize] = None;
                reg_expected_shape[ins.dst as usize] = None;
                reg_verified_const_shape[ins.dst as usize] = None;
                const_i32[ins.dst as usize] = None;
                verified_pic_shapes[ins.dst as usize] = None;
            }
            Op::LoadNull => {
                let c = b.ins().iconst(types::I64, Value::NULL.bits() as i64);
                b.def_var(ec.dyn_vars[ins.dst as usize].unwrap(), c);
                reg_from_recv_slot[ins.dst as usize] = None;
                reg_expected_shape[ins.dst as usize] = None;
                reg_verified_const_shape[ins.dst as usize] = None;
                const_i32[ins.dst as usize] = None;
                verified_pic_shapes[ins.dst as usize] = None;
            }
            Op::LoadBool => {
                let c = b
                    .ins()
                    .iconst(types::I64, Value::from_bool(ins.flags != 0).bits() as i64);
                b.def_var(ec.dyn_vars[ins.dst as usize].unwrap(), c);
                reg_from_recv_slot[ins.dst as usize] = None;
                reg_expected_shape[ins.dst as usize] = None;
                reg_verified_const_shape[ins.dst as usize] = None;
                const_i32[ins.dst as usize] = None;
                verified_pic_shapes[ins.dst as usize] = None;
            }
            Op::LoadThis => {
                b.def_var(ec.dyn_vars[ins.dst as usize].unwrap(), ec.this_val);
                reg_from_recv_slot[ins.dst as usize] = None;
                reg_expected_shape[ins.dst as usize] = None;
                reg_verified_const_shape[ins.dst as usize] = None;
                const_i32[ins.dst as usize] = None;
                verified_pic_shapes[ins.dst as usize] = None;
            }
            Op::Move => {
                if pic::is_reg_dead_after(ec.chunk, pc, ins.dst) {
                    prev_out_state = Some(out_s);
                    continue;
                }
                let src = ins.a as usize;
                let dst = ins.dst as usize;
                match in_s[src] {
                    SpecType::Int => {
                        let v = b.use_var(ec.i32_vars[src].unwrap());
                        b.def_var(ec.i32_vars[dst].unwrap(), v);
                    }
                    SpecType::Float => {
                        let v = b.use_var(ec.f64_vars[src].unwrap());
                        b.def_var(ec.f64_vars[dst].unwrap(), v);
                    }
                    SpecType::Dyn => {
                        let v = b.use_var(ec.dyn_vars[src].unwrap());
                        b.def_var(ec.dyn_vars[dst].unwrap(), v);
                        if let (Some(si), Some(di)) = (
                            ec.plan.hot_objs.iter().position(|&r| r == ins.a),
                            ec.plan.hot_objs.iter().position(|&r| r == ins.dst),
                        ) {
                            if (ec.plan.verified_objs[pc] & (1u8 << si)) != 0 {
                                let a = b.use_var(ec.obj_addr_vars[si]);
                                let s = b.use_var(ec.obj_shape_vars[si]);
                                b.def_var(ec.obj_addr_vars[di], a);
                                b.def_var(ec.obj_shape_vars[di], s);
                            }
                        }
                    }
                    SpecType::Uninit => unreachable!(),
                }
                reg_from_recv_slot[dst] = reg_from_recv_slot[src];
                reg_expected_shape[dst] = reg_expected_shape[src];
                reg_verified_const_shape[dst] = reg_verified_const_shape[src];
                const_i32[dst] = const_i32[src];
                verified_pic_shapes[dst] = verified_pic_shapes[src].clone();
            }
            Op::GetLength => {
                let obj = b.use_var(ec.dyn_vars[ins.a as usize].unwrap());
                let is_obj = pic::emit_is_tag(b, obj, TAG_OBJ);
                let chk_arr = b.create_block();
                b.ins().brif(is_obj, chk_arr, &[], ec.bail_block, &[]);

                b.switch_to_block(chk_arr);
                let obj_id32 = b.ins().ireduce(types::I32, obj);
                let obj_id = b.ins().uextend(ec.ptr_ty, obj_id32);
                let obj_off = b.ins().ishl_imm_u(obj_id, 6);
                let obj_addr = b.ins().iadd(ec.objs_ptr, obj_off);
                let kind = b.ins().load(types::I8, ec.mem_trusted, obj_addr, 4);
                let is_arr =
                    b.ins()
                        .icmp_imm_s(IntCC::Equal, kind, kodra_vm::ObjKind::Array as i64);
                let flags = b.ins().load(types::I8, ec.mem_trusted, obj_addr, 5);
                let iter_bit = b.ins().band_imm_u(flags, FLAG_IS_ITERATOR as i64);
                let not_iter = b.ins().icmp_imm_s(IntCC::Equal, iter_bit, 0);
                let has_sparse = b.ins().load(
                    types::I8,
                    ec.mem_trusted,
                    ec.vm_ptr,
                    VM_HAS_SPARSE_ARRAYS_OFFSET,
                );
                let no_sparse = b.ins().icmp_imm_s(IntCC::Equal, has_sparse, 0);
                let arr_ok1 = b.ins().band(is_arr, not_iter);
                let arr_ok = b.ins().band(arr_ok1, no_sparse);
                let load_hdr = b.create_block();
                b.ins().brif(arr_ok, load_hdr, &[], ec.bail_block, &[]);

                b.switch_to_block(load_hdr);
                let extra32 = b.ins().load(types::I32, ec.mem_trusted, obj_addr, 8);
                let extra = b.ins().uextend(ec.ptr_ty, extra32);
                let hdrs_ptr = b.ins().load(ec.ptr_ty, ec.mem_trusted, ec.vm_ptr, 32);
                let hdr_off = b.ins().ishl_imm_u(extra, 4);
                let hdr_addr = b.ins().iadd(hdrs_ptr, hdr_off);
                let data_ptr = b.ins().load(ec.ptr_ty, ec.mem_trusted, hdr_addr, 0);
                let arr_len_u = b.ins().load(ec.ptr_ty, ec.mem_trusted, hdr_addr, 8);
                let max_i32 = b.ins().iconst(ec.ptr_ty, i32::MAX as i64);
                let fits_i32 = b.ins().icmp(IntCC::UnsignedLessThanOrEqual, arr_len_u, max_i32);
                let ok = b.create_block();
                b.ins().brif(fits_i32, ok, &[], ec.bail_block, &[]);

                b.switch_to_block(ok);
                if let Some(idx) = ec.plan.hot_arrs.iter().position(|&r| r == ins.a) {
                    b.def_var(ec.arr_data_vars[idx], data_ptr);
                    b.def_var(ec.arr_len_vars[idx], arr_len_u);
                }
                let len32 = b.ins().ireduce(types::I32, arr_len_u);
                b.def_var(ec.i32_vars[ins.dst as usize].unwrap(), len32);
                reg_from_recv_slot[ins.dst as usize] = None;
                reg_expected_shape[ins.dst as usize] = None;
                reg_verified_const_shape[ins.dst as usize] = None;
                const_i32[ins.dst as usize] = None;
                verified_pic_shapes[ins.dst as usize] = None;
            }
            Op::GetElem => {
                let (data_ptr, arr_len_u) =
                    if let Some(idx) = ec.plan.hot_arrs.iter().position(|&r| r == ins.a) {
                        if (ec.plan.verified_arrs[pc] & (1u8 << idx)) != 0 {
                            (
                                b.use_var(ec.arr_data_vars[idx]),
                                b.use_var(ec.arr_len_vars[idx]),
                            )
                        } else {
                            let obj = b.use_var(ec.dyn_vars[ins.a as usize].unwrap());
                            let is_obj = pic::emit_is_tag(b, obj, TAG_OBJ);
                            let chk_arr = b.create_block();
                            b.ins().brif(is_obj, chk_arr, &[], ec.bail_block, &[]);

                            b.switch_to_block(chk_arr);
                            let obj_id32 = b.ins().ireduce(types::I32, obj);
                            let obj_id = b.ins().uextend(ec.ptr_ty, obj_id32);
                            let obj_off = b.ins().ishl_imm_u(obj_id, 6);
                            let obj_addr = b.ins().iadd(ec.objs_ptr, obj_off);
                            let kind = b.ins().load(types::I8, ec.mem_trusted, obj_addr, 4);
                            let is_arr = b.ins().icmp_imm_s(
                                IntCC::Equal,
                                kind,
                                kodra_vm::ObjKind::Array as i64,
                            );
                            let load_hdr = b.create_block();
                            b.ins().brif(is_arr, load_hdr, &[], ec.bail_block, &[]);

                            b.switch_to_block(load_hdr);
                            let extra32 = b.ins().load(types::I32, ec.mem_trusted, obj_addr, 8);
                            let extra = b.ins().uextend(ec.ptr_ty, extra32);
                            let hdrs_ptr = b.ins().load(ec.ptr_ty, ec.mem_trusted, ec.vm_ptr, 32);
                            let hdr_off = b.ins().ishl_imm_u(extra, 4);
                            let hdr_addr = b.ins().iadd(hdrs_ptr, hdr_off);
                            let dp = b.ins().load(ec.ptr_ty, ec.mem_trusted, hdr_addr, 0);
                            let al = b.ins().load(ec.ptr_ty, ec.mem_trusted, hdr_addr, 8);
                            b.def_var(ec.arr_data_vars[idx], dp);
                            b.def_var(ec.arr_len_vars[idx], al);
                            (dp, al)
                        }
                    } else {
                        let obj = b.use_var(ec.dyn_vars[ins.a as usize].unwrap());
                        let is_obj = pic::emit_is_tag(b, obj, TAG_OBJ);
                        let chk_arr = b.create_block();
                        b.ins().brif(is_obj, chk_arr, &[], ec.bail_block, &[]);

                        b.switch_to_block(chk_arr);
                        let obj_id32 = b.ins().ireduce(types::I32, obj);
                        let obj_id = b.ins().uextend(ec.ptr_ty, obj_id32);
                        let obj_off = b.ins().ishl_imm_u(obj_id, 6);
                        let obj_addr = b.ins().iadd(ec.objs_ptr, obj_off);
                        let kind = b.ins().load(types::I8, ec.mem_trusted, obj_addr, 4);
                        let is_arr = b.ins().icmp_imm_s(
                            IntCC::Equal,
                            kind,
                            kodra_vm::ObjKind::Array as i64,
                        );
                        let load_hdr = b.create_block();
                        b.ins().brif(is_arr, load_hdr, &[], ec.bail_block, &[]);

                        b.switch_to_block(load_hdr);
                        let extra32 = b.ins().load(types::I32, ec.mem_trusted, obj_addr, 8);
                        let extra = b.ins().uextend(ec.ptr_ty, extra32);
                        let hdrs_ptr = b.ins().load(ec.ptr_ty, ec.mem_trusted, ec.vm_ptr, 32);
                        let hdr_off = b.ins().ishl_imm_u(extra, 4);
                        let hdr_addr = b.ins().iadd(hdrs_ptr, hdr_off);
                        let dp = b.ins().load(ec.ptr_ty, ec.mem_trusted, hdr_addr, 0);
                        let al = b.ins().load(ec.ptr_ty, ec.mem_trusted, hdr_addr, 8);
                        (dp, al)
                    };

                let idx32 = emit_spec_as_i32(
                    b,
                    ins.b as usize,
                    in_s[ins.b as usize],
                    &mut deferred_bail,
                );
                let idx_u = b.ins().uextend(ec.ptr_ty, idx32);
                let in_bounds = b.ins().icmp(IntCC::UnsignedLessThan, idx_u, arr_len_u);
                let load_blk = b.create_block();
                b.ins().brif(in_bounds, load_blk, &[], ec.bail_block, &[]);

                b.switch_to_block(load_blk);
                let elem_off = b.ins().ishl_imm_u(idx_u, 3);
                let elem_addr = b.ins().iadd(data_ptr, elem_off);
                let val = b.ins().load(types::I64, ec.mem_trusted, elem_addr, 0);
                // Sparse hole guard: never leak `Value::EMPTY` out of inline array loads.
                let empty_c = b.ins().iconst(types::I64, Value::EMPTY.bits() as i64);
                let is_hole = b.ins().icmp(IntCC::Equal, val, empty_c);
                let not_hole_blk = b.create_block();
                b.ins()
                    .brif(is_hole, ec.bail_block, &[], not_hole_blk, &[]);
                b.switch_to_block(not_hole_blk);
                b.def_var(ec.dyn_vars[ins.dst as usize].unwrap(), val);
                reg_from_recv_slot[ins.dst as usize] = None;
                reg_expected_shape[ins.dst as usize] = None;
                reg_verified_const_shape[ins.dst as usize] = None;
                const_i32[ins.dst as usize] = None;
                verified_pic_shapes[ins.dst as usize] = None;
            }
            Op::GetProp => {
                if ec.plan.fused_get_pcs.contains(&pc) {
                    prev_out_state = Some(out_s);
                    continue;
                }
                let dst = ins.dst as usize;
                if let Some(&src_r) = ec.plan.cse_prop_src.get(&pc) {
                    let src = src_r as usize;
                    match in_s[src] {
                        SpecType::Int => {
                            let v = b.use_var(ec.i32_vars[src].unwrap());
                            b.def_var(ec.i32_vars[dst].unwrap(), v);
                        }
                        SpecType::Float => {
                            let v = b.use_var(ec.f64_vars[src].unwrap());
                            b.def_var(ec.f64_vars[dst].unwrap(), v);
                        }
                        SpecType::Dyn => {
                            let v = b.use_var(ec.dyn_vars[src].unwrap());
                            b.def_var(ec.dyn_vars[dst].unwrap(), v);
                            if let (Some(si), Some(di)) = (
                                ec.plan.hot_objs.iter().position(|&r| r == src_r),
                                ec.plan.hot_objs.iter().position(|&r| r == ins.dst),
                            ) {
                                if (ec.plan.verified_objs[pc] & (1u8 << si)) != 0 {
                                    let a = b.use_var(ec.obj_addr_vars[si]);
                                    let s = b.use_var(ec.obj_shape_vars[si]);
                                    b.def_var(ec.obj_addr_vars[di], a);
                                    b.def_var(ec.obj_shape_vars[di], s);
                                }
                            }
                        }
                        SpecType::Uninit => unreachable!(),
                    }
                    reg_from_recv_slot[dst] = reg_from_recv_slot[src];
                    reg_expected_shape[dst] = reg_expected_shape[src];
                    reg_verified_const_shape[dst] = reg_verified_const_shape[src];
                    const_i32[dst] = const_i32[src];
                    verified_pic_shapes[dst] = verified_pic_shapes[src].clone();
                    prev_out_state = Some(out_s);
                    continue;
                }

                let ic = ec.chunk.prop_ics[ins.b as usize];
                let spec_kind = ec.plan.prop_spec_kinds[pc];

                // Specialized receiver fast path: constant slot, ZERO shape checks, hoisted ov_ptr!
                let specialized_hit = known.and_then(|k| {
                    if pc >= k.base_pc && k.is_recv_alias[pc - k.base_pc][ins.a as usize] {
                        let e = ic.entries[..(ic.pic_len as usize)]
                            .iter()
                            .find(|e| e.shape_id == k.shape_id)?;
                        Some((k, *e))
                    } else {
                        None
                    }
                });

                let mut loaded_slot: Option<u16> = None;
                let mut child_exp_shape: Option<u32> = None;
                let mut child_ver_shape: Option<(ClVal, u32)> = None;
                let mut already_unboxed = false;

                if let Some((k, e)) = specialized_hit {
                    if e.kind == 1 {
                        loaded_slot = Some(e.slot);
                        if spec_kind == pic::SlotSpecKind::AlwaysInt {
                            if let Some(&iv) = dom_slot_i32.get(&e.slot) {
                                b.def_var(ec.i32_vars[dst].unwrap(), iv);
                                already_unboxed = true;
                            }
                        } else if spec_kind == pic::SlotSpecKind::AlwaysF64 {
                            if let Some(&fv) = dom_slot_f64.get(&e.slot) {
                                b.def_var(ec.f64_vars[dst].unwrap(), fv);
                                already_unboxed = true;
                            }
                        }
                        if !already_unboxed {
                            let raw = if let Some(&cv) = dom_slot_val.get(&e.slot) {
                                cv
                            } else if (e.slot as usize) < INLINE_SLOTS {
                                let off = 16 + (e.slot as i32) * 8;
                                let loaded =
                                    b.ins().load(types::I64, ec.mem_trusted, k.obj_addr, off);
                                if in_dom_prefix {
                                    dom_slot_val.insert(e.slot, loaded);
                                }
                                loaded
                            } else if let Some(ov_ptr) = k.ov_ptr {
                                let off = ((e.slot as usize - INLINE_SLOTS) * 8) as i32;
                                let loaded =
                                    b.ins().load(types::I64, ec.mem_trusted, ov_ptr, off);
                                if in_dom_prefix {
                                    dom_slot_val.insert(e.slot, loaded);
                                }
                                loaded
                            } else {
                                pic::emit_load_slot(
                                    b,
                                    ec.ptr_ty,
                                    ec.mem_trusted,
                                    k.obj_addr,
                                    ec.ov_hdrs_ptr,
                                    e.slot,
                                    ec.bail_block,
                                )
                            };
                            match spec_kind {
                                pic::SlotSpecKind::AlwaysInt => {
                                    let bad = pic::emit_is_not_tag(b, raw, TAG_INT);
                                    pic::record_deferred_bail(b, &mut deferred_bail, bad);
                                    let iv = b.ins().ireduce(types::I32, raw);
                                    if in_dom_prefix {
                                        dom_slot_i32.insert(e.slot, iv);
                                    }
                                    b.def_var(ec.i32_vars[dst].unwrap(), iv);
                                }
                                pic::SlotSpecKind::AlwaysF64 => {
                                    let bad = pic::emit_is_not_f64(b, raw);
                                    pic::record_deferred_bail(b, &mut deferred_bail, bad);
                                    let fv = b.ins().bitcast(types::F64, ec.mem_plain, raw);
                                    if in_dom_prefix {
                                        dom_slot_f64.insert(e.slot, fv);
                                    }
                                    b.def_var(ec.f64_vars[dst].unwrap(), fv);
                                }
                                _ => {
                                    b.def_var(ec.dyn_vars[dst].unwrap(), raw);
                                    if let Some(&cs) = k.child_known_shape.get(&e.slot) {
                                        child_exp_shape = Some(cs);
                                        if let Some(&(ca, vcs)) = dom_child_verified.get(&e.slot) {
                                            if vcs == cs {
                                                child_ver_shape = Some((ca, cs));
                                            }
                                        }
                                    }
                                }
                            }
                            already_unboxed = true;
                        }
                    } else if e.kind == 2 {
                        let raw = b.ins().iconst(types::I64, Value::UNDEFINED.bits() as i64);
                        match spec_kind {
                            pic::SlotSpecKind::AlwaysInt => {
                                let bad = pic::emit_is_not_tag(b, raw, TAG_INT);
                                pic::record_deferred_bail(b, &mut deferred_bail, bad);
                                let iv = b.ins().ireduce(types::I32, raw);
                                b.def_var(ec.i32_vars[dst].unwrap(), iv);
                            }
                            pic::SlotSpecKind::AlwaysF64 => {
                                let bad = pic::emit_is_not_f64(b, raw);
                                pic::record_deferred_bail(b, &mut deferred_bail, bad);
                                let fv = b.ins().bitcast(types::F64, ec.mem_plain, raw);
                                b.def_var(ec.f64_vars[dst].unwrap(), fv);
                            }
                            _ => {
                                b.def_var(ec.dyn_vars[dst].unwrap(), raw);
                            }
                        }
                        already_unboxed = true;
                    } else {
                        let proto_off = b.ins().iconst(ec.ptr_ty, (e.proto_obj as i64) << 6);
                        let proto_addr = b.ins().iadd(ec.objs_ptr, proto_off);
                        let raw = pic::emit_load_slot(
                            b,
                            ec.ptr_ty,
                            ec.mem_trusted,
                            proto_addr,
                            ec.ov_hdrs_ptr,
                            e.slot,
                            ec.bail_block,
                        );
                        match spec_kind {
                            pic::SlotSpecKind::AlwaysInt => {
                                let bad = pic::emit_is_not_tag(b, raw, TAG_INT);
                                pic::record_deferred_bail(b, &mut deferred_bail, bad);
                                let iv = b.ins().ireduce(types::I32, raw);
                                b.def_var(ec.i32_vars[dst].unwrap(), iv);
                            }
                            pic::SlotSpecKind::AlwaysF64 => {
                                let bad = pic::emit_is_not_f64(b, raw);
                                pic::record_deferred_bail(b, &mut deferred_bail, bad);
                                let fv = b.ins().bitcast(types::F64, ec.mem_plain, raw);
                                b.def_var(ec.f64_vars[dst].unwrap(), fv);
                            }
                            _ => {
                                b.def_var(ec.dyn_vars[dst].unwrap(), raw);
                            }
                        }
                        already_unboxed = true;
                    }
                }

                if !already_unboxed {
                    // Check if `ins.a` is a child object with a known expected shape (e.g. `ev.meta`)
                    let child_const_slot: Option<(u32, u16)> =
                        reg_expected_shape[ins.a as usize].and_then(|cs| match ic.state {
                            1 if ic.shape_id == cs => Some((cs, ic.slot)),
                            4 => ic.entries[..(ic.pic_len as usize)]
                                .iter()
                                .find(|e| e.shape_id == cs && e.kind == 1)
                                .map(|e| (cs, e.slot)),
                            _ => None,
                        });

                    let raw = if let Some((cs, slot)) = child_const_slot {
                        let child_addr = if let Some((ca, vcs)) =
                            reg_verified_const_shape[ins.a as usize]
                        {
                            if vcs == cs {
                                if let Some(oi) = ec.plan.hot_objs.iter().position(|&r| r == ins.a)
                                {
                                    if (ec.plan.verified_objs[pc] & (1u8 << oi)) == 0 {
                                        let cs_v = b.ins().iconst(types::I32, cs as i64);
                                        b.def_var(ec.obj_addr_vars[oi], ca);
                                        b.def_var(ec.obj_shape_vars[oi], cs_v);
                                    }
                                }
                                if ic.state == 1 {
                                    if let Some(idx) = ec
                                        .plan
                                        .hot_shapes
                                        .iter()
                                        .position(|&(r, sid)| r == ins.a && sid == ic.shape_id)
                                    {
                                        b.def_var(ec.shape_addr_vars[idx], ca);
                                    }
                                }
                                ca
                            } else {
                                let obj_idx = ec.plan.hot_objs.iter().position(|&r| r == ins.a);
                                let (addr, shape) = if let Some(oi) = obj_idx {
                                    if (ec.plan.verified_objs[pc] & (1u8 << oi)) != 0 {
                                        (
                                            b.use_var(ec.obj_addr_vars[oi]),
                                            b.use_var(ec.obj_shape_vars[oi]),
                                        )
                                    } else {
                                        let obj = b.use_var(ec.dyn_vars[ins.a as usize].unwrap());
                                        let (a, s) = pic::emit_unbox_obj_addr_and_shape(
                                            b,
                                            ec.ptr_ty,
                                            ec.mem_trusted,
                                            obj,
                                            ec.objs_ptr,
                                            ec.bail_block,
                                        );
                                        b.def_var(ec.obj_addr_vars[oi], a);
                                        b.def_var(ec.obj_shape_vars[oi], s);
                                        (a, s)
                                    }
                                } else {
                                    let obj = b.use_var(ec.dyn_vars[ins.a as usize].unwrap());
                                    pic::emit_unbox_obj_addr_and_shape(
                                        b,
                                        ec.ptr_ty,
                                        ec.mem_trusted,
                                        obj,
                                        ec.objs_ptr,
                                        ec.bail_block,
                                    )
                                };
                                let ok_s = b.ins().icmp_imm_s(IntCC::Equal, shape, cs as i64);
                                let hit = b.create_block();
                                b.ins().brif(ok_s, hit, &[], ec.bail_block, &[]);
                                b.switch_to_block(hit);
                                reg_verified_const_shape[ins.a as usize] = Some((addr, cs));
                                if in_dom_prefix {
                                    if let Some(pslot) = reg_from_recv_slot[ins.a as usize] {
                                        dom_child_verified.insert(pslot, (addr, cs));
                                    }
                                }
                                if ic.state == 1 {
                                    if let Some(idx) = ec
                                        .plan
                                        .hot_shapes
                                        .iter()
                                        .position(|&(r, sid)| r == ins.a && sid == ic.shape_id)
                                    {
                                        b.def_var(ec.shape_addr_vars[idx], addr);
                                    }
                                }
                                addr
                            }
                        } else {
                            let obj_idx = ec.plan.hot_objs.iter().position(|&r| r == ins.a);
                            let (addr, shape) = if let Some(oi) = obj_idx {
                                if (ec.plan.verified_objs[pc] & (1u8 << oi)) != 0 {
                                    (
                                        b.use_var(ec.obj_addr_vars[oi]),
                                        b.use_var(ec.obj_shape_vars[oi]),
                                    )
                                } else {
                                    let obj = b.use_var(ec.dyn_vars[ins.a as usize].unwrap());
                                    let (a, s) = pic::emit_unbox_obj_addr_and_shape(
                                        b,
                                        ec.ptr_ty,
                                        ec.mem_trusted,
                                        obj,
                                        ec.objs_ptr,
                                        ec.bail_block,
                                    );
                                    b.def_var(ec.obj_addr_vars[oi], a);
                                    b.def_var(ec.obj_shape_vars[oi], s);
                                    (a, s)
                                }
                            } else {
                                let obj = b.use_var(ec.dyn_vars[ins.a as usize].unwrap());
                                pic::emit_unbox_obj_addr_and_shape(
                                    b,
                                    ec.ptr_ty,
                                    ec.mem_trusted,
                                    obj,
                                    ec.objs_ptr,
                                    ec.bail_block,
                                )
                            };
                            let ok_s = b.ins().icmp_imm_s(IntCC::Equal, shape, cs as i64);
                            let hit = b.create_block();
                            b.ins().brif(ok_s, hit, &[], ec.bail_block, &[]);
                            b.switch_to_block(hit);
                            reg_verified_const_shape[ins.a as usize] = Some((addr, cs));
                            if in_dom_prefix {
                                if let Some(pslot) = reg_from_recv_slot[ins.a as usize] {
                                    dom_child_verified.insert(pslot, (addr, cs));
                                }
                            }
                            if ic.state == 1 {
                                if let Some(idx) = ec
                                    .plan
                                    .hot_shapes
                                    .iter()
                                    .position(|&(r, sid)| r == ins.a && sid == ic.shape_id)
                                {
                                    b.def_var(ec.shape_addr_vars[idx], addr);
                                }
                            }
                            addr
                        };
                        pic::emit_load_slot(
                            b,
                            ec.ptr_ty,
                            ec.mem_trusted,
                            child_addr,
                            ec.ov_hdrs_ptr,
                            slot,
                            ec.bail_block,
                        )
                    } else {
                        let shape_idx = if ic.state == 1 {
                            ec.plan
                                .hot_shapes
                                .iter()
                                .position(|&(r, sid)| r == ins.a && sid == ic.shape_id)
                        } else {
                            None
                        };
                        if let Some(idx) = shape_idx {
                            if (ec.plan.verified_shapes[pc] & (1u8 << idx)) != 0 {
                                let obj_addr = b.use_var(ec.shape_addr_vars[idx]);
                                pic::emit_load_slot(
                                    b,
                                    ec.ptr_ty,
                                    ec.mem_trusted,
                                    obj_addr,
                                    ec.ov_hdrs_ptr,
                                    ic.slot,
                                    ec.bail_block,
                                )
                            } else {
                                let obj_idx = ec.plan.hot_objs.iter().position(|&r| r == ins.a);
                                let (addr, shape) = if let Some(oi) = obj_idx {
                                    if (ec.plan.verified_objs[pc] & (1u8 << oi)) != 0 {
                                        (
                                            b.use_var(ec.obj_addr_vars[oi]),
                                            b.use_var(ec.obj_shape_vars[oi]),
                                        )
                                    } else {
                                        let obj = b.use_var(ec.dyn_vars[ins.a as usize].unwrap());
                                        let (a, s) = pic::emit_unbox_obj_addr_and_shape(
                                            b,
                                            ec.ptr_ty,
                                            ec.mem_trusted,
                                            obj,
                                            ec.objs_ptr,
                                            ec.bail_block,
                                        );
                                        b.def_var(ec.obj_addr_vars[oi], a);
                                        b.def_var(ec.obj_shape_vars[oi], s);
                                        (a, s)
                                    }
                                } else {
                                    let obj = b.use_var(ec.dyn_vars[ins.a as usize].unwrap());
                                    pic::emit_unbox_obj_addr_and_shape(
                                        b,
                                        ec.ptr_ty,
                                        ec.mem_trusted,
                                        obj,
                                        ec.objs_ptr,
                                        ec.bail_block,
                                    )
                                };
                                let ok_s =
                                    b.ins().icmp_imm_s(IntCC::Equal, shape, ic.shape_id as i64);
                                let load_blk = b.create_block();
                                b.ins().brif(ok_s, load_blk, &[], ec.bail_block, &[]);
                                b.switch_to_block(load_blk);
                                b.def_var(ec.shape_addr_vars[idx], addr);
                                pic::emit_load_slot(
                                    b,
                                    ec.ptr_ty,
                                    ec.mem_trusted,
                                    addr,
                                    ec.ov_hdrs_ptr,
                                    ic.slot,
                                    ec.bail_block,
                                )
                            }
                        } else {
                            let obj_idx = ec.plan.hot_objs.iter().position(|&r| r == ins.a);
                            let (obj_addr, obj_shape) = if let Some(oi) = obj_idx {
                                if (ec.plan.verified_objs[pc] & (1u8 << oi)) != 0 {
                                    (
                                        b.use_var(ec.obj_addr_vars[oi]),
                                        b.use_var(ec.obj_shape_vars[oi]),
                                    )
                                } else {
                                    let obj = b.use_var(ec.dyn_vars[ins.a as usize].unwrap());
                                    let (a, s) = pic::emit_unbox_obj_addr_and_shape(
                                        b,
                                        ec.ptr_ty,
                                        ec.mem_trusted,
                                        obj,
                                        ec.objs_ptr,
                                        ec.bail_block,
                                    );
                                    b.def_var(ec.obj_addr_vars[oi], a);
                                    b.def_var(ec.obj_shape_vars[oi], s);
                                    (a, s)
                                }
                            } else {
                                let obj = b.use_var(ec.dyn_vars[ins.a as usize].unwrap());
                                pic::emit_unbox_obj_addr_and_shape(
                                    b,
                                    ec.ptr_ty,
                                    ec.mem_trusted,
                                    obj,
                                    ec.objs_ptr,
                                    ec.bail_block,
                                )
                            };

                            let ic_shapes: Vec<u32> = match ic.state {
                                1 | 3 | 5 => vec![ic.shape_id],
                                4 => ic.entries[..(ic.pic_len as usize)]
                                    .iter()
                                    .map(|e| e.shape_id)
                                    .collect(),
                                _ => Vec::new(),
                            };
                            let skip_guard = verified_pic_shapes[ins.a as usize]
                                .as_ref()
                                .is_some_and(|prev| {
                                    !prev.is_empty() && prev.iter().all(|s| ic_shapes.contains(s))
                                });
                            let loaded = pic::emit_load_ic_given_obj(
                                b,
                                ec.ptr_ty,
                                ec.mem_trusted,
                                obj_addr,
                                obj_shape,
                                ec.objs_ptr,
                                ec.ov_hdrs_ptr,
                                ic,
                                skip_guard,
                                ec.bail_block,
                            );
                            if !skip_guard && !ic_shapes.is_empty() {
                                verified_pic_shapes[ins.a as usize] = Some(ic_shapes);
                            }
                            loaded
                        }
                    };

                    match spec_kind {
                        pic::SlotSpecKind::AlwaysInt => {
                            let bad = pic::emit_is_not_tag(b, raw, TAG_INT);
                            pic::record_deferred_bail(b, &mut deferred_bail, bad);
                            let iv = b.ins().ireduce(types::I32, raw);
                            b.def_var(ec.i32_vars[dst].unwrap(), iv);
                        }
                        pic::SlotSpecKind::AlwaysF64 => {
                            let bad = pic::emit_is_not_f64(b, raw);
                            pic::record_deferred_bail(b, &mut deferred_bail, bad);
                            let fv = b.ins().bitcast(types::F64, ec.mem_plain, raw);
                            b.def_var(ec.f64_vars[dst].unwrap(), fv);
                        }
                        _ => {
                            b.def_var(ec.dyn_vars[dst].unwrap(), raw);
                        }
                    }
                }

                reg_from_recv_slot[dst] = loaded_slot;
                reg_expected_shape[dst] = child_exp_shape;
                reg_verified_const_shape[dst] = child_ver_shape;
                const_i32[dst] = None;
                verified_pic_shapes[dst] = None;
            }
            Op::CallThis => {
                let site = &ec.plan.inlined_calls[&pc];
                let recv_reg = ins.b;
                let recv_val = b.use_var(ec.dyn_vars[recv_reg as usize].unwrap());
                let argc = ins.flags as usize;
                let arg_base = ins.b as usize + 1;
                let mut args = Vec::with_capacity(argc);
                for i in 0..argc {
                    let r = arg_base + i;
                    let ty = in_s[r];
                    let v = match ty {
                        SpecType::Int => b.use_var(ec.i32_vars[r].unwrap()),
                        SpecType::Float => b.use_var(ec.f64_vars[r].unwrap()),
                        SpecType::Dyn => b.use_var(ec.dyn_vars[r].unwrap()),
                        SpecType::Uninit => unreachable!(),
                    };
                    args.push((ty, v));
                }

                let specialized_call = known.and_then(|k| {
                    if pc >= k.base_pc && k.is_recv_alias[pc - k.base_pc][recv_reg as usize] {
                        let (_, mplan) = site.targets.iter().find(|(sid, _)| *sid == k.shape_id)?;
                        Some((k, mplan))
                    } else {
                        None
                    }
                });

                let res = if let Some((k, mplan)) = specialized_call {
                    // Direct single-shape inlining: ZERO dispatch, ZERO ov bounds checks, cached dom slots!
                    let facts = inline_method::InlinedThisFacts {
                        ov_ptr: k.ov_ptr,
                        dom_slot_val: &dom_slot_val,
                        dom_slot_i32: &dom_slot_i32,
                        dom_slot_f64: &dom_slot_f64,
                    };
                    let raw_ret = inline_method::emit_inlined_spec_method(
                        b,
                        ec.vm,
                        ec.ptr_ty,
                        ec.mem_trusted,
                        ec.mem_plain,
                        ec.vm_ptr,
                        ec.objs_ptr,
                        ec.ov_hdrs_ptr,
                        ec.bail_block,
                        &mut deferred_bail,
                        recv_val,
                        k.obj_addr,
                        Some(&facts),
                        &args,
                        mplan,
                    );
                    inline_method::emit_coerce_clval(
                        b,
                        mplan.ret_type,
                        site.ret_type,
                        raw_ret,
                        ec.mem_plain,
                    )
                } else {
                    pic::flush_deferred_bail(b, &mut deferred_bail, ec.bail_block);
                    let obj_idx = ec.plan.hot_objs.iter().position(|&r| r == recv_reg);
                    let (recv_addr, recv_shape) = if let Some(oi) = obj_idx {
                        if (ec.plan.verified_objs[pc] & (1u8 << oi)) != 0 {
                            (
                                b.use_var(ec.obj_addr_vars[oi]),
                                b.use_var(ec.obj_shape_vars[oi]),
                            )
                        } else {
                            let (a, s) = pic::emit_unbox_obj_addr_and_shape(
                                b,
                                ec.ptr_ty,
                                ec.mem_trusted,
                                recv_val,
                                ec.objs_ptr,
                                ec.bail_block,
                            );
                            b.def_var(ec.obj_addr_vars[oi], a);
                            b.def_var(ec.obj_shape_vars[oi], s);
                            (a, s)
                        }
                    } else {
                        pic::emit_unbox_obj_addr_and_shape(
                            b,
                            ec.ptr_ty,
                            ec.mem_trusted,
                            recv_val,
                            ec.objs_ptr,
                            ec.bail_block,
                        )
                    };

                    let done_call = b.create_block();
                    b.append_block_param(done_call, inline_method::spec_cl_type(site.ret_type));

                    for (ti, (shape_id, mplan)) in site.targets.iter().enumerate() {
                        let is_last = ti + 1 == site.targets.len();
                        let m = b
                            .ins()
                            .icmp_imm_s(IntCC::Equal, recv_shape, *shape_id as i64);
                        let hit = b.create_block();
                        let next = if is_last {
                            ec.bail_block
                        } else {
                            b.create_block()
                        };
                        b.ins().brif(m, hit, &[], next, &[]);

                        b.switch_to_block(hit);
                        let mut sub_bail: Option<ClVal> = None;
                        let raw_ret = inline_method::emit_inlined_spec_method(
                            b,
                            ec.vm,
                            ec.ptr_ty,
                            ec.mem_trusted,
                            ec.mem_plain,
                            ec.vm_ptr,
                            ec.objs_ptr,
                            ec.ov_hdrs_ptr,
                            ec.bail_block,
                            &mut sub_bail,
                            recv_val,
                            recv_addr,
                            None,
                            &args,
                            mplan,
                        );
                        let coerced = inline_method::emit_coerce_clval(
                            b,
                            mplan.ret_type,
                            site.ret_type,
                            raw_ret,
                            ec.mem_plain,
                        );
                        b.ins().jump(done_call, &[coerced.into()]);

                        if !is_last {
                            b.switch_to_block(next);
                        }
                    }

                    b.switch_to_block(done_call);
                    b.block_params(done_call)[0]
                };

                match site.ret_type {
                    SpecType::Int => b.def_var(ec.i32_vars[ins.dst as usize].unwrap(), res),
                    SpecType::Float => b.def_var(ec.f64_vars[ins.dst as usize].unwrap(), res),
                    SpecType::Dyn => b.def_var(ec.dyn_vars[ins.dst as usize].unwrap(), res),
                    SpecType::Uninit => unreachable!(),
                }
                reg_from_recv_slot[ins.dst as usize] = None;
                reg_expected_shape[ins.dst as usize] = None;
                reg_verified_const_shape[ins.dst as usize] = None;
                const_i32[ins.dst as usize] = None;
                verified_pic_shapes[ins.dst as usize] = None;
            }
            Op::Add | Op::Sub | Op::Mul => {
                let ta = in_s[ins.a as usize];
                let tb = in_s[ins.b as usize];
                if ta == SpecType::Int && tb == SpecType::Int {
                    let li = b.use_var(ec.i32_vars[ins.a as usize].unwrap());
                    let ri = b.use_var(ec.i32_vars[ins.b as usize].unwrap());
                    match ins.op {
                        Op::Add => {
                            if ec.bitwise_only_regs[ins.dst as usize] {
                                let s = b.ins().iadd(li, ri);
                                b.def_var(ec.i32_vars[ins.dst as usize].unwrap(), s);
                            } else {
                                let (s, ovf) = b.ins().sadd_overflow(li, ri);
                                pic::record_deferred_bail(b, &mut deferred_bail, ovf);
                                b.def_var(ec.i32_vars[ins.dst as usize].unwrap(), s);
                            }
                        }
                        Op::Sub => {
                            if ec.bitwise_only_regs[ins.dst as usize] {
                                let d = b.ins().isub(li, ri);
                                b.def_var(ec.i32_vars[ins.dst as usize].unwrap(), d);
                            } else {
                                let (d, ovf) = b.ins().ssub_overflow(li, ri);
                                pic::record_deferred_bail(b, &mut deferred_bail, ovf);
                                b.def_var(ec.i32_vars[ins.dst as usize].unwrap(), d);
                            }
                        }
                        Op::Mul => {
                            let (p, ovf) = b.ins().smul_overflow(li, ri);
                            let is_z = b.ins().icmp_imm_s(IntCC::Equal, p, 0);
                            let ored = b.ins().bor(li, ri);
                            let any_neg = b.ins().icmp_imm_s(IntCC::SignedLessThan, ored, 0);
                            let neg_z = b.ins().band(is_z, any_neg);
                            let bad = b.ins().bor(ovf, neg_z);
                            pic::record_deferred_bail(b, &mut deferred_bail, bad);
                            b.def_var(ec.i32_vars[ins.dst as usize].unwrap(), p);
                        }
                        _ => unreachable!(),
                    }
                } else {
                    let (lf, rf) = emit_pair_as_f64(
                        b,
                        ins.a as usize,
                        ta,
                        ins.b as usize,
                        tb,
                        &reg_from_recv_slot,
                        &mut dom_slot_f64,
                        in_dom_prefix,
                        &mut deferred_bail,
                    );
                    let res = match ins.op {
                        Op::Add => b.ins().fadd(lf, rf),
                        Op::Sub => b.ins().fsub(lf, rf),
                        Op::Mul => b.ins().fmul(lf, rf),
                        _ => unreachable!(),
                    };
                    b.def_var(ec.f64_vars[ins.dst as usize].unwrap(), res);
                }
                reg_from_recv_slot[ins.dst as usize] = None;
                reg_expected_shape[ins.dst as usize] = None;
                reg_verified_const_shape[ins.dst as usize] = None;
                const_i32[ins.dst as usize] = None;
                verified_pic_shapes[ins.dst as usize] = None;
            }
            Op::Div => {
                let (lf, rf) = emit_pair_as_f64(
                    b,
                    ins.a as usize,
                    in_s[ins.a as usize],
                    ins.b as usize,
                    in_s[ins.b as usize],
                    &reg_from_recv_slot,
                    &mut dom_slot_f64,
                    in_dom_prefix,
                    &mut deferred_bail,
                );
                let qf = b.ins().fdiv(lf, rf);
                b.def_var(ec.f64_vars[ins.dst as usize].unwrap(), qf);
                reg_from_recv_slot[ins.dst as usize] = None;
                reg_expected_shape[ins.dst as usize] = None;
                reg_verified_const_shape[ins.dst as usize] = None;
                const_i32[ins.dst as usize] = None;
                verified_pic_shapes[ins.dst as usize] = None;
            }
            Op::Mod => {
                let li = emit_spec_as_i32(
                    b,
                    ins.a as usize,
                    in_s[ins.a as usize],
                    &mut deferred_bail,
                );
                let rem = if let Some(d) = const_i32[ins.b as usize].filter(|&d| d > 0) {
                    let bad_l = b.ins().icmp_imm_s(IntCC::SignedLessThan, li, 0);
                    pic::record_deferred_bail(b, &mut deferred_bail, bad_l);
                    pic::emit_fast_pos_mod_const(b, li, d)
                } else {
                    let ri = emit_spec_as_i32(
                        b,
                        ins.b as usize,
                        in_s[ins.b as usize],
                        &mut deferred_bail,
                    );
                    let l_bad = b.ins().icmp_imm_s(IntCC::SignedLessThan, li, 0);
                    let r_bad = b.ins().icmp_imm_s(IntCC::SignedLessThanOrEqual, ri, 0);
                    let bad_both = b.ins().bor(l_bad, r_bad);
                    pic::record_deferred_bail(b, &mut deferred_bail, bad_both);
                    pic::flush_deferred_bail(b, &mut deferred_bail, ec.bail_block);
                    b.ins().srem(li, ri)
                };
                b.def_var(ec.i32_vars[ins.dst as usize].unwrap(), rem);
                reg_from_recv_slot[ins.dst as usize] = None;
                reg_expected_shape[ins.dst as usize] = None;
                reg_verified_const_shape[ins.dst as usize] = None;
                const_i32[ins.dst as usize] = None;
                verified_pic_shapes[ins.dst as usize] = None;
            }
            Op::AddIntImm => {
                let imm = ins.b as i16 as i32;
                if in_s[ins.a as usize] == SpecType::Int {
                    let li = b.use_var(ec.i32_vars[ins.a as usize].unwrap());
                    let ri = b.ins().iconst(types::I32, imm as i64);
                    if ec.bitwise_only_regs[ins.dst as usize] {
                        let s = b.ins().iadd(li, ri);
                        b.def_var(ec.i32_vars[ins.dst as usize].unwrap(), s);
                    } else {
                        let (s, ovf) = b.ins().sadd_overflow(li, ri);
                        pic::record_deferred_bail(b, &mut deferred_bail, ovf);
                        b.def_var(ec.i32_vars[ins.dst as usize].unwrap(), s);
                    }
                } else {
                    let lf = emit_spec_as_f64(
                        b,
                        ins.a as usize,
                        in_s[ins.a as usize],
                        &reg_from_recv_slot,
                        &mut dom_slot_f64,
                        in_dom_prefix,
                        &mut deferred_bail,
                    );
                    let rf = b.ins().f64const(imm as f64);
                    let sf = b.ins().fadd(lf, rf);
                    b.def_var(ec.f64_vars[ins.dst as usize].unwrap(), sf);
                }
                reg_from_recv_slot[ins.dst as usize] = None;
                reg_expected_shape[ins.dst as usize] = None;
                reg_verified_const_shape[ins.dst as usize] = None;
                const_i32[ins.dst as usize] = None;
                verified_pic_shapes[ins.dst as usize] = None;
            }
            Op::Inc | Op::Dec => {
                let delta = if ins.op == Op::Inc { 1i64 } else { -1i64 };
                if in_s[ins.dst as usize] == SpecType::Int {
                    let cur = b.use_var(ec.i32_vars[ins.dst as usize].unwrap());
                    let dc = b.ins().iconst(types::I32, delta);
                    let (next_i, ovf) = b.ins().sadd_overflow(cur, dc);
                    pic::record_deferred_bail(b, &mut deferred_bail, ovf);
                    b.def_var(ec.i32_vars[ins.dst as usize].unwrap(), next_i);
                } else {
                    let cf = emit_spec_as_f64(
                        b,
                        ins.dst as usize,
                        in_s[ins.dst as usize],
                        &reg_from_recv_slot,
                        &mut dom_slot_f64,
                        in_dom_prefix,
                        &mut deferred_bail,
                    );
                    let df = b.ins().f64const(delta as f64);
                    let nf = b.ins().fadd(cf, df);
                    b.def_var(ec.f64_vars[ins.dst as usize].unwrap(), nf);
                }
                reg_from_recv_slot[ins.dst as usize] = None;
                reg_expected_shape[ins.dst as usize] = None;
                reg_verified_const_shape[ins.dst as usize] = None;
                const_i32[ins.dst as usize] = None;
                verified_pic_shapes[ins.dst as usize] = None;
            }
            Op::Neg => {
                let fv = emit_spec_as_f64(
                    b,
                    ins.a as usize,
                    in_s[ins.a as usize],
                    &reg_from_recv_slot,
                    &mut dom_slot_f64,
                    in_dom_prefix,
                    &mut deferred_bail,
                );
                let nf = b.ins().fneg(fv);
                b.def_var(ec.f64_vars[ins.dst as usize].unwrap(), nf);
                reg_from_recv_slot[ins.dst as usize] = None;
                reg_expected_shape[ins.dst as usize] = None;
                reg_verified_const_shape[ins.dst as usize] = None;
                const_i32[ins.dst as usize] = None;
                verified_pic_shapes[ins.dst as usize] = None;
            }
            Op::BitAnd | Op::BitOr | Op::BitXor | Op::Shl | Op::Shr => {
                let li = emit_spec_as_i32(
                    b,
                    ins.a as usize,
                    in_s[ins.a as usize],
                    &mut deferred_bail,
                );
                let ri = emit_spec_as_i32(
                    b,
                    ins.b as usize,
                    in_s[ins.b as usize],
                    &mut deferred_bail,
                );
                let v = match ins.op {
                    Op::BitAnd => b.ins().band(li, ri),
                    Op::BitOr => b.ins().bor(li, ri),
                    Op::BitXor => b.ins().bxor(li, ri),
                    Op::Shl => {
                        let mask = b.ins().band_imm_u(ri, 31);
                        b.ins().ishl(li, mask)
                    }
                    Op::Shr => {
                        let mask = b.ins().band_imm_u(ri, 31);
                        b.ins().sshr(li, mask)
                    }
                    _ => unreachable!(),
                };
                b.def_var(ec.i32_vars[ins.dst as usize].unwrap(), v);
                reg_from_recv_slot[ins.dst as usize] = None;
                reg_expected_shape[ins.dst as usize] = None;
                reg_verified_const_shape[ins.dst as usize] = None;
                const_i32[ins.dst as usize] = None;
                verified_pic_shapes[ins.dst as usize] = None;
            }
            Op::Jump => {
                pic::flush_deferred_bail(b, &mut deferred_bail, ec.bail_block);
                let tgt = ins.get_u32() as usize;
                let tgt_in = ec.plan.entry_states[tgt].as_ref().unwrap();
                inline_method::emit_opt_spec_coercions(
                    b,
                    out_s,
                    tgt_in,
                    ec.i32_vars,
                    ec.f64_vars,
                    ec.dyn_vars,
                    ec.mem_plain,
                );
                emit_spec_jump(b, pc, tgt);
                terminated = true;
                in_dom_prefix = false;
            }
            Op::LtJumpFalse | Op::LteJumpFalse | Op::GtJumpFalse | Op::GteJumpFalse => {
                let tl = in_s[ins.dst as usize];
                let tr = in_s[ins.a as usize];
                let cond = if tl == SpecType::Int && tr == SpecType::Int {
                    let li = b.use_var(ec.i32_vars[ins.dst as usize].unwrap());
                    let ri = b.use_var(ec.i32_vars[ins.a as usize].unwrap());
                    let cc = match ins.op {
                        Op::LtJumpFalse => IntCC::SignedLessThan,
                        Op::LteJumpFalse => IntCC::SignedLessThanOrEqual,
                        Op::GtJumpFalse => IntCC::SignedGreaterThan,
                        Op::GteJumpFalse => IntCC::SignedGreaterThanOrEqual,
                        _ => unreachable!(),
                    };
                    b.ins().icmp(cc, li, ri)
                } else {
                    let (lf, rf) = emit_pair_as_f64(
                        b,
                        ins.dst as usize,
                        tl,
                        ins.a as usize,
                        tr,
                        &reg_from_recv_slot,
                        &mut dom_slot_f64,
                        in_dom_prefix,
                        &mut deferred_bail,
                    );
                    let fcc = match ins.op {
                        Op::LtJumpFalse => FloatCC::LessThan,
                        Op::LteJumpFalse => FloatCC::LessThanOrEqual,
                        Op::GtJumpFalse => FloatCC::GreaterThan,
                        Op::GteJumpFalse => FloatCC::GreaterThanOrEqual,
                        _ => unreachable!(),
                    };
                    b.ins().fcmp(fcc, lf, rf)
                };
                pic::flush_deferred_bail(b, &mut deferred_bail, ec.bail_block);
                emit_branch_with_coercion(b, pc, cond, out_s, pc + 1, ins.b as usize);
                terminated = true;
                in_dom_prefix = false;
            }
            Op::StrictEqJumpFalse | Op::StrictNeqJumpFalse => {
                let tl = in_s[ins.dst as usize];
                let tr = in_s[ins.a as usize];
                let (eq_pc, neq_pc) = if ins.op == Op::StrictEqJumpFalse {
                    (pc + 1, ins.b as usize)
                } else {
                    (ins.b as usize, pc + 1)
                };
                match (tl, tr) {
                    (SpecType::Int, SpecType::Int) => {
                        pic::flush_deferred_bail(b, &mut deferred_bail, ec.bail_block);
                        let li = b.use_var(ec.i32_vars[ins.dst as usize].unwrap());
                        let ri = b.use_var(ec.i32_vars[ins.a as usize].unwrap());
                        let eq = b.ins().icmp(IntCC::Equal, li, ri);
                        emit_branch_with_coercion(b, pc, eq, out_s, eq_pc, neq_pc);
                    }
                    (SpecType::Dyn, SpecType::Int) | (SpecType::Int, SpecType::Dyn) => {
                        pic::flush_deferred_bail(b, &mut deferred_bail, ec.bail_block);
                        let (dyn_r, int_r) = if tl == SpecType::Dyn {
                            (ins.dst as usize, ins.a as usize)
                        } else {
                            (ins.a as usize, ins.dst as usize)
                        };
                        let dv = b.use_var(ec.dyn_vars[dyn_r].unwrap());
                        let iv = b.use_var(ec.i32_vars[int_r].unwrap());
                        let ext = b.ins().uextend(types::I64, iv);
                        let tag_c = b.ins().iconst(types::I64, TAG_INT as i64);
                        let boxed_i = b.ins().bor(ext, tag_c);

                        let eq_in = ec.plan.entry_states[eq_pc].as_ref().unwrap();
                        let neq_in = ec.plan.entry_states[neq_pc].as_ref().unwrap();
                        let need_eq = needs_spec_coercion(out_s, eq_in) || eq_pc <= pc;
                        let need_neq = needs_spec_coercion(out_s, neq_in) || neq_pc <= pc;
                        let eq_blk = if need_eq {
                            b.create_block()
                        } else {
                            pc_blocks[&eq_pc]
                        };
                        let neq_blk = if need_neq {
                            b.create_block()
                        } else {
                            pc_blocks[&neq_pc]
                        };

                        let is_eq = b.ins().icmp(IntCC::Equal, dv, boxed_i);
                        let not_eq = b.create_block();
                        b.ins().brif(is_eq, eq_blk, &[], not_eq, &[]);

                        b.switch_to_block(not_eq);
                        let is_tagged = b
                            .ins()
                            .icmp(IntCC::UnsignedGreaterThanOrEqual, dv, tag_c);
                        let cmp_f = b.create_block();
                        b.ins().brif(is_tagged, neq_blk, &[], cmp_f, &[]);

                        b.switch_to_block(cmp_f);
                        let df = b.ins().bitcast(types::F64, ec.mem_plain, dv);
                        let rf = b.ins().fcvt_from_sint(types::F64, iv);
                        let feq = b.ins().fcmp(FloatCC::Equal, df, rf);
                        b.ins().brif(feq, eq_blk, &[], neq_blk, &[]);

                        if need_eq {
                            b.switch_to_block(eq_blk);
                            if needs_spec_coercion(out_s, eq_in) {
                                inline_method::emit_opt_spec_coercions(
                                    b,
                                    out_s,
                                    eq_in,
                                    ec.i32_vars,
                                    ec.f64_vars,
                                    ec.dyn_vars,
                                    ec.mem_plain,
                                );
                            }
                            emit_spec_jump(b, pc, eq_pc);
                        }
                        if need_neq {
                            b.switch_to_block(neq_blk);
                            if needs_spec_coercion(out_s, neq_in) {
                                inline_method::emit_opt_spec_coercions(
                                    b,
                                    out_s,
                                    neq_in,
                                    ec.i32_vars,
                                    ec.f64_vars,
                                    ec.dyn_vars,
                                    ec.mem_plain,
                                );
                            }
                            emit_spec_jump(b, pc, neq_pc);
                        }
                    }
                    (SpecType::Float, _) | (_, SpecType::Float) => {
                        let (lf, rf) = emit_pair_as_f64(
                            b,
                            ins.dst as usize,
                            tl,
                            ins.a as usize,
                            tr,
                            &reg_from_recv_slot,
                            &mut dom_slot_f64,
                            in_dom_prefix,
                            &mut deferred_bail,
                        );
                        pic::flush_deferred_bail(b, &mut deferred_bail, ec.bail_block);
                        let feq = b.ins().fcmp(FloatCC::Equal, lf, rf);
                        emit_branch_with_coercion(b, pc, feq, out_s, eq_pc, neq_pc);
                    }
                    (SpecType::Dyn, SpecType::Dyn) => {
                        pic::flush_deferred_bail(b, &mut deferred_bail, ec.bail_block);
                        let lv = b.use_var(ec.dyn_vars[ins.dst as usize].unwrap());
                        let rv = b.use_var(ec.dyn_vars[ins.a as usize].unwrap());
                        let tag_c = b.ins().iconst(types::I64, TAG_INT as i64);
                        let eq_b = b.ins().icmp(IntCC::Equal, lv, rv);
                        let is_t = b
                            .ins()
                            .icmp(IntCC::UnsignedGreaterThanOrEqual, rv, tag_c);
                        let same_t = b.ins().band(eq_b, is_t);
                        let not_same = b.create_block();
                        let eq_in = ec.plan.entry_states[eq_pc].as_ref().unwrap();
                        let neq_in = ec.plan.entry_states[neq_pc].as_ref().unwrap();
                        let need_eq = needs_spec_coercion(out_s, eq_in) || eq_pc <= pc;
                        let need_neq = needs_spec_coercion(out_s, neq_in) || neq_pc <= pc;
                        let eq_blk = if need_eq {
                            b.create_block()
                        } else {
                            pc_blocks[&eq_pc]
                        };
                        let neq_blk = if need_neq {
                            b.create_block()
                        } else {
                            pc_blocks[&neq_pc]
                        };
                        b.ins().brif(same_t, eq_blk, &[], not_same, &[]);

                        b.switch_to_block(not_same);
                        let xa = b.ins().bxor(lv, tag_c);
                        let xc = b.ins().bxor(rv, tag_c);
                        let ored = b.ins().bor(xa, xc);
                        let sh = b.ins().ushr_imm_u(ored, 48);
                        let both_i = b.ins().icmp_imm_s(IntCC::Equal, sh, 0);
                        b.ins().brif(both_i, neq_blk, &[], ec.bail_block, &[]);

                        if need_eq {
                            b.switch_to_block(eq_blk);
                            if needs_spec_coercion(out_s, eq_in) {
                                inline_method::emit_opt_spec_coercions(
                                    b,
                                    out_s,
                                    eq_in,
                                    ec.i32_vars,
                                    ec.f64_vars,
                                    ec.dyn_vars,
                                    ec.mem_plain,
                                );
                            }
                            emit_spec_jump(b, pc, eq_pc);
                        }
                        if need_neq {
                            b.switch_to_block(neq_blk);
                            if needs_spec_coercion(out_s, neq_in) {
                                inline_method::emit_opt_spec_coercions(
                                    b,
                                    out_s,
                                    neq_in,
                                    ec.i32_vars,
                                    ec.f64_vars,
                                    ec.dyn_vars,
                                    ec.mem_plain,
                                );
                            }
                            emit_spec_jump(b, pc, neq_pc);
                        }
                    }
                    _ => unreachable!(),
                }
                terminated = true;
                in_dom_prefix = false;
            }
            Op::NewObjectLiteral => {
                pic::flush_deferred_bail(b, &mut deferred_bail, ec.bail_block);
                let count = ins.flags as usize;
                let base_r = ins.b as usize;
                let buf_ptr = b.ins().stack_addr(ec.ptr_ty, ec.scratch_slot, 0);
                for i in 0..count {
                    let v = emit_box_reg(b, base_r + i, in_s[base_r + i]);
                    b.ins().store(ec.mem_trusted, v, buf_ptr, (i * 8) as i32);
                }
                let ch_c = b.ins().iconst(types::I32, ec.chunk_idx as i64);
                let site_c = b.ins().iconst(types::I32, ins.a as i64);
                let cnt_c = b.ins().iconst(types::I32, count as i64);
                let call = b.ins().call(
                    ec.f_new_obj_lit,
                    &[ec.vm_ptr, ch_c, site_c, buf_ptr, cnt_c],
                );
                let res = b.inst_results(call)[0];
                b.def_var(ec.dyn_vars[ins.dst as usize].unwrap(), res);
                reg_from_recv_slot[ins.dst as usize] = None;
                reg_expected_shape[ins.dst as usize] = None;
                reg_verified_const_shape[ins.dst as usize] = None;
                const_i32[ins.dst as usize] = None;
                verified_pic_shapes[ins.dst as usize] = None;
            }
            Op::Return => {
                pic::flush_deferred_bail(b, &mut deferred_bail, ec.bail_block);
                let v = emit_box_reg(b, ins.a as usize, in_s[ins.a as usize]);
                b.ins().return_(&[v]);
                terminated = true;
            }
            Op::ReturnUndefined => {
                pic::flush_deferred_bail(b, &mut deferred_bail, ec.bail_block);
                let u = b.ins().iconst(types::I64, Value::UNDEFINED.bits() as i64);
                b.ins().return_(&[u]);
                terminated = true;
            }
            _ => unreachable!(),
        }

        prev_out_state = Some(out_s);
    }

    if !terminated {
        pic::flush_deferred_bail(b, &mut deferred_bail, ec.bail_block);
        if known.is_some() {
            if let (Some(prev_s), Some(end_in)) =
                (prev_out_state, ec.plan.entry_states[end_pc].as_ref())
            {
                inline_method::emit_opt_spec_coercions(
                    b,
                    prev_s,
                    end_in,
                    ec.i32_vars,
                    ec.f64_vars,
                    ec.dyn_vars,
                    ec.mem_plain,
                );
            }
            b.ins().jump(pc_blocks[&end_pc], &[]);
            terminated = true;
        }
    }

    terminated
}

#[allow(clippy::too_many_arguments)]
fn compile_spec_loop_kernel(
    module: &mut JITModule,
    builder_ctx: &mut FunctionBuilderContext,
    ctx: &mut cranelift_codegen::Context,
    helpers: HelperIds,
    func_id: FuncId,
    vm: &Vm,
    chunk: &Chunk,
    chunk_idx: usize,
    plan: &SpecLoopPlan,
    bitwise_only_regs: &[bool],
) -> Option<()> {
    let target_config = module.target_config();
    let ptr_ty = target_config.pointer_type();
    let param_count = chunk.param_count as usize;
    let mem_trusted = MemFlagsData::trusted();
    let mem_plain = MemFlagsData::new();

    let mut sig = module.make_signature();
    sig.params.push(AbiParam::new(ptr_ty));
    sig.params.push(AbiParam::new(types::I64));
    sig.params.push(AbiParam::new(ptr_ty));
    sig.params.push(AbiParam::new(types::I32));
    sig.returns.push(AbiParam::new(types::I64));

    module.clear_context(ctx);
    ctx.func.signature = sig;

    let f_deopt = module.declare_func_in_func(helpers.deopt_interp, &mut ctx.func);
    let f_new_obj_lit = module.declare_func_in_func(helpers.new_object_literal, &mut ctx.func);
    let f_check_int = module.declare_func_in_func(helpers.check_interrupt, &mut ctx.func);

    {
        let mut b = FunctionBuilder::new(&mut ctx.func, builder_ctx);
        let leaders = collect_block_leaders(chunk);

        let entry_block = b.create_block();
        b.append_block_params_for_function_params(entry_block);

        let mut pc_blocks: FxHashMap<usize, Block> = FxHashMap::default();
        for &pc in &leaders {
            if pc < chunk.code.len() && plan.entry_states[pc].is_some() {
                pc_blocks.insert(pc, b.create_block());
            }
        }
        if let Some(ref lspec) = plan.loop_spec {
            pc_blocks
                .entry(lspec.split_end_pc)
                .or_insert_with(|| b.create_block());
        }
        let bail_block = b.create_block();
        let exc_block = b.create_block();
        b.set_cold_block(exc_block);

        let mut max_buf_vals = 1usize;
        for ins in &chunk.code {
            if ins.op == Op::NewObjectLiteral {
                max_buf_vals = max_buf_vals.max(ins.flags as usize);
            }
        }
        let scratch_slot = b.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            (max_buf_vals * 8) as u32,
            3,
        ));

        // Entry block: unpack parameters & hoist `vm.objects_ptr` + `vm.overflow_headers_ptr` ONCE!
        b.switch_to_block(entry_block);
        let vm_ptr = b.block_params(entry_block)[0];
        let this_val = b.block_params(entry_block)[1];
        let args_ptr = b.block_params(entry_block)[2];
        let argc_val = b.block_params(entry_block)[3];

        let undef_c = b.ins().iconst(types::I64, Value::UNDEFINED.bits() as i64);
        let zero_i32 = b.ins().iconst(types::I32, 0);
        let zero_f64 = b.ins().f64const(0.0);
        let zero_ptr = b.ins().iconst(ptr_ty, 0);

        if plan.uses_proto_guard {
            let cur_epoch = b.ins().load(types::I64, mem_trusted, vm_ptr, 56);
            let exp_epoch = b.ins().iconst(types::I64, plan.expected_proto_epoch as i64);
            let epoch_ok = b.ins().icmp(IntCC::Equal, cur_epoch, exp_epoch);
            let after_epoch = b.create_block();
            b.ins().brif(epoch_ok, after_epoch, &[], bail_block, &[]);
            b.switch_to_block(after_epoch);
        }

        let objs_ptr = b.ins().load(ptr_ty, mem_trusted, vm_ptr, 0);
        let ov_hdrs_ptr = b.ins().load(ptr_ty, mem_trusted, vm_ptr, 48);
        let int_word_ptr =
            b.ins()
                .load(ptr_ty, mem_trusted, vm_ptr, VM_INTERRUPT_WORD_PTR_OFFSET);

        let max_regs = chunk.max_regs as usize;
        let (use_i, use_f, use_d) =
            inline_method::compute_used_spec_vars(max_regs, &plan.entry_states, &plan.out_states);
        let mut i32_vars: Vec<Option<Variable>> = vec![None; max_regs];
        let mut f64_vars: Vec<Option<Variable>> = vec![None; max_regs];
        let mut dyn_vars: Vec<Option<Variable>> = vec![None; max_regs];
        for r in 0..max_regs {
            if use_i[r] {
                let vi = b.declare_var(types::I32);
                b.def_var(vi, zero_i32);
                i32_vars[r] = Some(vi);
            }
            if use_f[r] {
                let vf = b.declare_var(types::F64);
                b.def_var(vf, zero_f64);
                f64_vars[r] = Some(vf);
            }
            if use_d[r] || r < param_count {
                let vd = b.declare_var(types::I64);
                b.def_var(vd, undef_c);
                dyn_vars[r] = Some(vd);
            }
        }

        let mut arr_data_vars = Vec::with_capacity(plan.hot_arrs.len());
        let mut arr_len_vars = Vec::with_capacity(plan.hot_arrs.len());
        for _ in 0..plan.hot_arrs.len() {
            let dv = b.declare_var(ptr_ty);
            let lv = b.declare_var(ptr_ty);
            b.def_var(dv, zero_ptr);
            b.def_var(lv, zero_ptr);
            arr_data_vars.push(dv);
            arr_len_vars.push(lv);
        }

        let mut shape_addr_vars = Vec::with_capacity(plan.hot_shapes.len());
        for _ in 0..plan.hot_shapes.len() {
            let sv = b.declare_var(ptr_ty);
            b.def_var(sv, zero_ptr);
            shape_addr_vars.push(sv);
        }

        let mut obj_addr_vars = Vec::with_capacity(plan.hot_objs.len());
        let mut obj_shape_vars = Vec::with_capacity(plan.hot_objs.len());
        for _ in 0..plan.hot_objs.len() {
            let av = b.declare_var(ptr_ty);
            let sv = b.declare_var(types::I32);
            b.def_var(av, zero_ptr);
            b.def_var(sv, zero_i32);
            obj_addr_vars.push(av);
            obj_shape_vars.push(sv);
        }

        for i in 0..param_count {
            let idx_c = b.ins().iconst(types::I32, i as i64);
            let has_arg = b.ins().icmp(IntCC::UnsignedLessThan, idx_c, argc_val);
            let load_blk = b.create_block();
            let next_blk = b.create_block();
            b.append_block_param(next_blk, types::I64);
            b.ins().brif(has_arg, load_blk, &[], next_blk, &[undef_c.into()]);
            b.switch_to_block(load_blk);
            let val = b.ins().load(types::I64, mem_trusted, args_ptr, (i * 8) as i32);
            b.ins().jump(next_blk, &[val.into()]);
            b.switch_to_block(next_blk);
            let pval = b.block_params(next_blk)[0];
            b.def_var(dyn_vars[i].unwrap(), pval);
        }
        b.ins().jump(pc_blocks[&0], &[]);

        // Single shared zero-side-effect bailout block!
        b.switch_to_block(bail_block);
        let ch_c = b.ins().iconst(types::I32, chunk_idx as i64);
        let dcall = b
            .ins()
            .call(f_deopt, &[vm_ptr, ch_c, this_val, args_ptr, argc_val]);
        let dres = b.inst_results(dcall)[0];
        b.ins().return_(&[dres]);

        // Uncatchable sandbox-termination exit block!
        b.switch_to_block(exc_block);
        let exc_ret = b.ins().iconst(types::I64, JIT_EXCEPTION_BITS as i64);
        b.ins().return_(&[exc_ret]);

        let ec = SpecEmitCtx {
            vm,
            chunk,
            chunk_idx,
            plan,
            bitwise_only_regs,
            ptr_ty,
            mem_trusted,
            mem_plain,
            vm_ptr,
            int_word_ptr,
            this_val,
            objs_ptr,
            ov_hdrs_ptr,
            bail_block,
            exc_block,
            scratch_slot,
            f_new_obj_lit,
            f_check_int,
            i32_vars: &i32_vars,
            f64_vars: &f64_vars,
            dyn_vars: &dyn_vars,
            arr_data_vars: &arr_data_vars,
            arr_len_vars: &arr_len_vars,
            shape_addr_vars: &shape_addr_vars,
            obj_addr_vars: &obj_addr_vars,
            obj_shape_vars: &obj_shape_vars,
        };

        let terminated = if let Some(ref lspec) = plan.loop_spec {
            // 1. Emit prefix up through `def_pc` (loop header + `GetElem` loading `recv_reg`)
            let _ = emit_spec_range(&mut b, &ec, 0, lspec.def_pc + 1, &pc_blocks, None, true, None);

            // 2. Dispatch ONCE on `recv_reg`'s shape, then emit specialized constant-slot bodies!
            let recv_val = b.use_var(dyn_vars[lspec.recv_reg as usize].unwrap());
            let (recv_addr, recv_shape) = pic::emit_unbox_obj_addr_and_shape(
                &mut b,
                ptr_ty,
                mem_trusted,
                recv_val,
                objs_ptr,
                bail_block,
            );
            if let Some(oi) = plan.hot_objs.iter().position(|&r| r == lspec.recv_reg) {
                b.def_var(obj_addr_vars[oi], recv_addr);
                b.def_var(obj_shape_vars[oi], recv_shape);
            }

            for (si, &shape_id) in lspec.shapes.iter().enumerate() {
                let is_last = si + 1 == lspec.shapes.len();
                let m = b
                    .ins()
                    .icmp_imm_s(IntCC::Equal, recv_shape, shape_id as i64);
                let branch_entry = b.create_block();
                let next_chk = if is_last {
                    bail_block
                } else {
                    b.create_block()
                };
                b.ins().brif(m, branch_entry, &[], next_chk, &[]);

                b.switch_to_block(branch_entry);
                let ov_ptr = lspec.max_ov_idx[si].map(|max_ov| {
                    pic::emit_load_ov_ptr_guarded(
                        &mut b,
                        ptr_ty,
                        mem_trusted,
                        recv_addr,
                        ov_hdrs_ptr,
                        max_ov,
                        bail_block,
                    )
                });

                let mut branch_blocks: FxHashMap<usize, Block> = FxHashMap::default();
                for &lpc in &leaders {
                    if lpc > lspec.def_pc
                        && lpc < lspec.split_end_pc
                        && plan.entry_states[lpc].is_some()
                    {
                        branch_blocks.insert(lpc, b.create_block());
                    }
                }
                branch_blocks.insert(lspec.split_end_pc, pc_blocks[&lspec.split_end_pc]);

                let known = KnownRecvSpec {
                    shape_id,
                    obj_addr: recv_addr,
                    ov_ptr,
                    child_known_shape: &lspec.child_known_shape[si],
                    is_recv_alias: &lspec.is_recv_alias,
                    base_pc: lspec.def_pc + 1,
                };
                let _ = emit_spec_range(
                    &mut b,
                    &ec,
                    lspec.def_pc + 1,
                    lspec.split_end_pc,
                    &branch_blocks,
                    Some(&known),
                    false,
                    plan.out_states[lspec.def_pc].as_deref(),
                );

                if !is_last {
                    b.switch_to_block(next_chk);
                }
            }

            // 3. Emit shared loop latch & post-loop code (`split_end_pc..code_len`)
            emit_spec_range(
                &mut b,
                &ec,
                lspec.split_end_pc,
                chunk.code.len(),
                &pc_blocks,
                None,
                true,
                None,
            )
        } else {
            emit_spec_range(&mut b, &ec, 0, chunk.code.len(), &pc_blocks, None, true, None)
        };

        if !terminated {
            let u = b.ins().iconst(types::I64, Value::UNDEFINED.bits() as i64);
            b.ins().return_(&[u]);
        }

        b.seal_all_blocks();
        b.finalize(target_config);
    }

    module.define_function(func_id, ctx).ok()?;
    module.clear_context(ctx);
    Some(())
}

/// Entry convention for `compile_boxed_body`.
enum BoxedEntryMode {
    /// Internal `fast_self(vm, [this,] p0, ..., p_{k-1}, rem_depth) -> I64` with register-passed parameters.
    FastSelf {
        self_bits: u64,
        fast_self_id: FuncId,
        has_this: bool,
    },
    /// Directly exported `JitFn(vm, this, args_ptr, argc) -> I64`.
    JitFnDirect {
        self_global: Option<(u32, u64)>,
        self_func_id: FuncId,
        i32_kernel: Option<I32KernelInfo>,
        ta_kernel: Option<FuncId>,
        ts_num_kernel: Option<FuncId>,
    },
    /// Direct 1-arg register-passed `JitFn1(vm, arg0) -> I64` (`!has_load_this && param_count <= 1`).
    DirectReg1 {
        self_global: Option<(u32, u64)>,
        self_func_id: FuncId,
    },
    /// Direct 2-arg register-passed `JitCmp2Fn(vm, arg0, arg1) -> I64` (`!has_load_this && param_count == 2`).
    DirectReg2 {
        self_global: Option<(u32, u64)>,
        self_func_id: FuncId,
    },
    /// Dual-entry OSR `JitOsrFn(vm, regs_ptr, entry_pc) -> I64`.
    /// Accepts `entry_pc == osr_pc` (loads `regs_ptr[0..max_regs]`) and `entry_pc == 0`
    /// (loads `regs_ptr[0..param_count]`), reading `this_val = regs_ptr[max_regs]` when `has_this`.
    Osr {
        osr_pc: usize,
        has_this: bool,
    },
}

struct ShapeCacheEntry {
    reg: u16,
    shape_id: u32,
    var: Variable,
}

struct RegObjCacheEntry {
    reg: u16,
    addr_var: Variable,
    shape_var: Variable,
}

struct ArrCacheEntry {
    reg: u16,
    data_var: Variable,
    len_var: Variable,
}

struct TaCacheEntry {
    reg: u16,
    obj_var: Variable,
    ptr_var: Variable,
    len_var: Variable,
    kind_var: Option<Variable>,
    hint_kind: Option<kodra_vm::TypedArrayKind>,
}

/// Lightweight, 100%-sound container hint inference for fast-path selection in `compile_boxed_body`:
/// - `ta_hint[r] = Some(kind)` when every non-`LoadUndefined` write to `r` is `new <TypedArray>(...)`
///   (or a `Move` from such a register) for the same numeric TypedArray constructor name.
/// - `arr_hint[r] = true` when every non-`LoadUndefined` write to `r` is `Op::NewArray` (or `Move`).
/// This is strictly an optimization hint: runtime cache fill STILL verifies `jit_resolve_ta_view`
/// and `tkind == hint_kind`, falling back to `h.get_elem`/`h.set_elem` on any monkey-patch or mismatch!
fn infer_reg_container_hints(
    vm: &Vm,
    chunk: &Chunk,
) -> (Vec<Option<kodra_vm::TypedArrayKind>>, Vec<bool>, Vec<bool>) {
    let max_regs = chunk.max_regs as usize;
    let mut ta_hint: Vec<Option<kodra_vm::TypedArrayKind>> = vec![None; max_regs];
    let mut ta_poisoned = vec![false; max_regs];
    let mut arr_hint = vec![false; max_regs];
    let mut arr_poisoned = vec![false; max_regs];
    let mut plain_hint = vec![false; max_regs];
    let mut plain_poisoned = vec![false; max_regs];
    let mut last_global: Vec<Option<kodra_ast::Atom>> = vec![None; max_regs];

    for p in 0..(chunk.param_count as usize).min(max_regs) {
        ta_poisoned[p] = true;
        arr_poisoned[p] = true;
        plain_poisoned[p] = true;
    }

    let classify_ta_ctor_name = |name: &str| -> Option<kodra_vm::TypedArrayKind> {
        use kodra_vm::TypedArrayKind as K;
        match name {
            "Int8Array" => Some(K::Int8),
            "Uint8Array" => Some(K::Uint8),
            "Int16Array" => Some(K::Int16),
            "Uint16Array" => Some(K::Uint16),
            "Int32Array" => Some(K::Int32),
            "Uint32Array" => Some(K::Uint32),
            "Float32Array" => Some(K::Float32),
            "Float64Array" => Some(K::Float64),
            _ => None,
        }
    };

    for ins in &chunk.code {
        let dst = ins.dst as usize;
        match ins.op {
            Op::GetGlobal => {
                if dst < max_regs {
                    last_global[dst] = Some(kodra_ast::Atom(ins.get_u32()));
                    ta_poisoned[dst] = true;
                    ta_hint[dst] = None;
                    arr_poisoned[dst] = true;
                    arr_hint[dst] = false;
                    plain_poisoned[dst] = true;
                    plain_hint[dst] = false;
                }
            }
            Op::Construct => {
                let callee = ins.a as usize;
                let kind = last_global
                    .get(callee)
                    .copied()
                    .flatten()
                    .and_then(|atom| classify_ta_ctor_name(vm.interner.resolve(atom)));
                if dst < max_regs {
                    last_global[dst] = None;
                    arr_poisoned[dst] = true;
                    arr_hint[dst] = false;
                    plain_poisoned[dst] = true;
                    plain_hint[dst] = false;
                    if let Some(k) = kind {
                        if !ta_poisoned[dst] {
                            match ta_hint[dst] {
                                None => ta_hint[dst] = Some(k),
                                Some(prev) if prev == k => {}
                                Some(_) => {
                                    ta_poisoned[dst] = true;
                                    ta_hint[dst] = None;
                                }
                            }
                        }
                    } else {
                        ta_poisoned[dst] = true;
                        ta_hint[dst] = None;
                    }
                }
            }
            Op::NewArray => {
                if dst < max_regs {
                    last_global[dst] = None;
                    ta_poisoned[dst] = true;
                    ta_hint[dst] = None;
                    plain_poisoned[dst] = true;
                    plain_hint[dst] = false;
                    if !arr_poisoned[dst] {
                        arr_hint[dst] = true;
                    }
                }
            }
            Op::NewObject | Op::NewObjectLiteral => {
                if dst < max_regs {
                    last_global[dst] = None;
                    ta_poisoned[dst] = true;
                    ta_hint[dst] = None;
                    arr_poisoned[dst] = true;
                    arr_hint[dst] = false;
                    if !plain_poisoned[dst] {
                        plain_hint[dst] = true;
                    }
                }
            }
            Op::LoadUndefined => {
                if dst < max_regs {
                    last_global[dst] = None;
                }
            }
            Op::Move => {
                if dst < max_regs {
                    let src = ins.a as usize;
                    last_global[dst] = last_global.get(src).copied().flatten();
                    if let Some(Some(k)) = ta_hint.get(src).copied() {
                        if !ta_poisoned[dst] {
                            match ta_hint[dst] {
                                None => ta_hint[dst] = Some(k),
                                Some(prev) if prev == k => {}
                                Some(_) => {
                                    ta_poisoned[dst] = true;
                                    ta_hint[dst] = None;
                                }
                            }
                        }
                    } else {
                        ta_poisoned[dst] = true;
                        ta_hint[dst] = None;
                    }
                    if arr_hint.get(src).copied().unwrap_or(false) && !arr_poisoned[dst] {
                        arr_hint[dst] = true;
                    } else {
                        arr_poisoned[dst] = true;
                        arr_hint[dst] = false;
                    }
                    if plain_hint.get(src).copied().unwrap_or(false) && !plain_poisoned[dst] {
                        plain_hint[dst] = true;
                    } else {
                        plain_poisoned[dst] = true;
                        plain_hint[dst] = false;
                    }
                }
            }
            Op::SetGlobal
            | Op::SetProp
            | Op::SetElem
            | Op::DefineProp
            | Op::Jump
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
            | Op::CloseUpvalues
            | Op::IterClose
            | Op::SetUpvalue => {}
            _ => {
                if dst < max_regs {
                    last_global[dst] = None;
                    ta_poisoned[dst] = true;
                    ta_hint[dst] = None;
                    arr_poisoned[dst] = true;
                    arr_hint[dst] = false;
                    plain_poisoned[dst] = true;
                    plain_hint[dst] = false;
                }
            }
        }
    }
    (ta_hint, arr_hint, plain_hint)
}

enum BoxedMethodTarget {
    Inlined(inline_method::InlinedSpecMethodPlan),
    BoxedInlined {
        plan: inline_method::BoxedInlinePlan,
        proto_closure_cid: Option<u32>,
    },
    DirectJit {
        callee_chunk_idx: usize,
        /// Exact closure `Value::bits()` at compile time (used by self-healing shape cell).
        expected_fn_bits: u64,
        /// `Some((fn_oid, cid))` when callee closure captures upvalues.
        closure_ctx: Option<(u32, u32)>,
    },
    Builtin(intrinsics::KnownBuiltin),
}

/// Polymorphic `vm.call_feedback`-guided target for non-fused `Op::CallThis` sites.
enum PolyFeedbackCallTarget {
    Inlined {
        expected_fn_bits: u64,
        recv_shape: u32,
        needs_recv_shape_guard: bool,
        plan: inline_method::InlinedSpecMethodPlan,
    },
    BoxedInlined {
        expected_fn_bits: u64,
        recv_shape: u32,
        proto_closure_cid: Option<u32>,
        plan: inline_method::BoxedInlinePlan,
    },
    DirectJit {
        expected_fn_bits: u64,
        recv_shape: u32,
        callee_chunk_idx: usize,
        closure_ctx: Option<(u32, u32)>,
    },
}

/// Guarded 1- or 2-way `BoxedInlinePlan` target for plain `Op::Call` sites
/// (guided by `vm.call_feedback` `state in 1..=2`, `GetUpvalue`, or `GetGlobal`).
struct BoxedCallInlineTarget {
    expected_chunk_idx: usize,
    plan: inline_method::BoxedInlinePlan,
}

enum BoxedFusedCallKind {
    Proto {
        targets: Vec<(u32, BoxedMethodTarget)>,
    },
    OwnBuiltin {
        expected_recv_bits: u64,
        recv_oid: u32,
        expected_shape_id: u32,
        slot: u16,
        expected_fn_bits: u64,
        builtin: intrinsics::KnownBuiltin,
    },
    StringProto {
        builtin: intrinsics::KnownBuiltin,
    },
}

struct BoxedFusedCallSite {
    ic_idx: usize,
    kind: BoxedFusedCallKind,
}

struct PropValCacheEntry {
    reg: u16,
    shape_id: u32,
    slot: u16,
    var: Variable,
}

struct VerifiedPropInfo {
    verified_shapes: Vec<u8>,
    verified_writable: Vec<u8>,
    verified_reg_objs: Vec<u8>,
    verified_prop_vals: Vec<u8>,
}

/// Resolves an `ObjectLiteralSite`'s target shape read-only when `cached_shape_id` is already
/// populated OR when an identical plain shape (`proto == object_proto && prop_order == keys`)
/// already exists in `vm.heap.shapes`.
fn resolve_obj_lit_shape_readonly(vm: &Vm, chunk: &Chunk, site_idx: usize) -> Option<u32> {
    let site = chunk.obj_sites.get(site_idx)?;
    if site.cached_shape_id != u32::MAX {
        return Some(site.cached_shape_id);
    }
    let proto = vm.heap.object_proto;
    let keys = site.keys.as_slice();
    if keys.is_empty() || keys.len() > INLINE_SLOTS {
        return None;
    }
    for (idx, sh) in vm.heap.shapes.shapes.iter().enumerate().rev() {
        if sh.proto == proto && sh.prop_order.as_slice() == keys {
            return Some(idx as u32);
        }
    }
    None
}

enum ShapeIdArg {
    Static(u32),
    DynamicCell {
        cell_ptr: usize,
        chunk_idx: u32,
        site_idx: u32,
    },
}

/// Emits ~10-instruction inline bump-allocation from `vm.jit_free_buf` for a plain `JsObject`
/// with known or self-healing `shape_id` and `0..=INLINE_SLOTS` inline slots, calling
/// `refill_obj_slab` ONLY in a cold 1-in-256 block! Zero C call and zero register spills on
/// 255/256 allocations.
#[allow(clippy::too_many_arguments)]
fn emit_inline_alloc_plain_obj(
    b: &mut FunctionBuilder,
    ptr_ty: types::Type,
    mem_trusted: MemFlagsData,
    vm_ptr: ClVal,
    objs_ptr_var: Variable,
    refill_obj_slab: FuncRef,
    resolve_obj_lit_shape: FuncRef,
    shape_arg: ShapeIdArg,
    slot_vals: &[ClVal],
    on_objs_moved: &impl Fn(&mut FunctionBuilder),
) -> ClVal {
    debug_assert!(slot_vals.len() <= INLINE_SLOTS);
    let dyn_shape_cl: Option<ClVal> = match shape_arg {
        ShapeIdArg::Static(_) => None,
        ShapeIdArg::DynamicCell {
            cell_ptr,
            chunk_idx,
            site_idx,
        } => {
            let cptr = b.ins().iconst(ptr_ty, cell_ptr as i64);
            let cached = b.ins().load(types::I32, mem_trusted, cptr, 0);
            let is_init = b.ins().icmp_imm_s(IntCC::NotEqual, cached, -1i64);
            let init_blk = b.create_block();
            b.set_cold_block(init_blk);
            let got_shape = b.create_block();
            b.append_block_param(got_shape, types::I32);
            b.ins()
                .brif(is_init, got_shape, &[cached.into()], init_blk, &[]);

            b.switch_to_block(init_blk);
            let ch_c = b.ins().iconst(types::I32, chunk_idx as i64);
            let site_c = b.ins().iconst(types::I32, site_idx as i64);
            let call = b
                .ins()
                .call(resolve_obj_lit_shape, &[vm_ptr, ch_c, site_c, cptr]);
            let resolved = b.inst_results(call)[0];
            b.ins().jump(got_shape, &[resolved.into()]);

            b.switch_to_block(got_shape);
            Some(b.block_params(got_shape)[0])
        }
    };

    let len32 = b
        .ins()
        .load(types::I32, mem_trusted, vm_ptr, VM_JIT_FREE_BUF_LEN_OFFSET);
    let has_free = b.ins().icmp_imm_s(IntCC::NotEqual, len32, 0);
    let refill_blk = b.create_block();
    b.set_cold_block(refill_blk);
    let fast_blk = b.create_block();
    b.append_block_param(fast_blk, types::I32);
    b.ins()
        .brif(has_free, fast_blk, &[len32.into()], refill_blk, &[]);

    b.switch_to_block(refill_blk);
    let old_objs = b.use_var(objs_ptr_var);
    let rcall = b.ins().call(refill_obj_slab, &[vm_ptr]);
    let new_len = b.inst_results(rcall)[0];
    let fresh_objs = b.ins().load(ptr_ty, mem_trusted, vm_ptr, 0);
    let moved = b.ins().icmp(IntCC::NotEqual, fresh_objs, old_objs);
    let moved_blk = b.create_block();
    b.set_cold_block(moved_blk);
    b.ins()
        .brif(moved, moved_blk, &[], fast_blk, &[new_len.into()]);

    b.switch_to_block(moved_blk);
    b.def_var(objs_ptr_var, fresh_objs);
    on_objs_moved(b);
    b.ins().jump(fast_blk, &[new_len.into()]);

    b.switch_to_block(fast_blk);
    let cur_len = b.block_params(fast_blk)[0];
    let next_len = b.ins().iadd_imm_s(cur_len, -1);
    b.ins()
        .store(mem_trusted, next_len, vm_ptr, VM_JIT_FREE_BUF_LEN_OFFSET);
    let free_buf_ptr = b
        .ins()
        .load(ptr_ty, mem_trusted, vm_ptr, VM_JIT_FREE_BUF_PTR_OFFSET);
    let idx_p = b.ins().uextend(ptr_ty, next_len);
    let id_off = b.ins().ishl_imm_u(idx_p, 2);
    let id_ptr = b.ins().iadd(free_buf_ptr, id_off);
    let obj_id32 = b.ins().load(types::I32, mem_trusted, id_ptr, 0);
    let obj_id_p = b.ins().uextend(ptr_ty, obj_id32);
    let objs_ptr = b.use_var(objs_ptr_var);
    let obj_off = b.ins().ishl_imm_u(obj_id_p, 6);
    let obj_addr = b.ins().iadd(objs_ptr, obj_off);

    #[cfg(target_endian = "little")]
    {
        let hdr0_v = match (shape_arg, dyn_shape_cl) {
            (ShapeIdArg::Static(shape_id), _) => {
                let hdr0 = (shape_id as u64)
                    | ((kodra_vm::ObjKind::Plain as u64) << 32)
                    | ((slot_vals.len() as u64) << 48);
                b.ins().iconst(types::I64, hdr0 as i64)
            }
            (_, Some(sid32)) => {
                let sid64 = b.ins().uextend(types::I64, sid32);
                let hi = ((kodra_vm::ObjKind::Plain as u64) << 32)
                    | ((slot_vals.len() as u64) << 48);
                let hi_c = b.ins().iconst(types::I64, hi as i64);
                b.ins().bor(sid64, hi_c)
            }
            _ => unreachable!(),
        };
        let hdr1_c = b.ins().iconst(types::I64, -1i64);
        b.ins().store(mem_trusted, hdr0_v, obj_addr, 0);
        b.ins().store(mem_trusted, hdr1_c, obj_addr, 8);
    }
    #[cfg(target_endian = "big")]
    {
        let sc = match (shape_arg, dyn_shape_cl) {
            (ShapeIdArg::Static(shape_id), _) => b.ins().iconst(types::I32, shape_id as i64),
            (_, Some(sid32)) => sid32,
            _ => unreachable!(),
        };
        let kc = b.ins().iconst(types::I8, kodra_vm::ObjKind::Plain as i64);
        let fc = b.ins().iconst(types::I8, 0);
        let slc = b.ins().iconst(types::I16, slot_vals.len() as i64);
        let neg1 = b.ins().iconst(types::I32, -1i64);
        b.ins().store(mem_trusted, sc, obj_addr, 0);
        b.ins().store(mem_trusted, kc, obj_addr, 4);
        b.ins().store(mem_trusted, fc, obj_addr, 5);
        b.ins().store(mem_trusted, slc, obj_addr, 6);
        b.ins().store(mem_trusted, neg1, obj_addr, 8);
        b.ins().store(mem_trusted, neg1, obj_addr, 12);
    }
    for (i, &val) in slot_vals.iter().enumerate() {
        b.ins()
            .store(mem_trusted, val, obj_addr, (16 + i * 8) as i32);
    }
    if slot_vals.len() < INLINE_SLOTS {
        let undef_c = b.ins().iconst(types::I64, Value::UNDEFINED.bits() as i64);
        for i in slot_vals.len()..INLINE_SLOTS {
            b.ins()
                .store(mem_trusted, undef_c, obj_addr, (16 + i * 8) as i32);
        }
    }
    let id64 = b.ins().uextend(types::I64, obj_id32);
    let tag_c = b.ins().iconst(types::I64, TAG_OBJ as i64);
    b.ins().bor(id64, tag_c)
}

/// Returns `true` if `atom` requires `obj.kind == ObjKind::Plain` in runtime `GetProp` caches
/// (virtual properties `length`/`name`/`size`/`lastIndex` or numeric keys that can alias array indices).
#[inline]
fn atom_requires_plain_for_prop_ic(vm: &Vm, atom: kodra_ast::Atom) -> bool {
    matches!(
        atom,
        kodra_ast::atoms::LENGTH
            | kodra_ast::atoms::NAME
            | kodra_ast::atoms::SIZE
            | kodra_ast::atoms::LAST_INDEX
    ) || vm
        .interner
        .resolve(atom)
        .as_bytes()
        .first()
        .is_some_and(u8::is_ascii_digit)
}

/// Emits a self-healing 4-way MRU runtime inline cache lookup given already-unboxed
/// `(obj_addr, shape)` backed by a pinned 56-byte `JitPropIcCell` at `cell_ptr`.
/// Supports ALL FOUR cases inline:
/// 1. Own inline slot (`proto_oid == u32::MAX`, `enc >= 0`)
/// 2. Own overflow slot (`proto_oid == u32::MAX`, `enc < 0`)
/// 3. Clean prototype inline/overflow slot (`proto_oid != u32::MAX && != PROP_STUB_MISSING`, guarded by `vm.ic_valid_epoch`)
/// 4. Clean missing lookup -> `Value::UNDEFINED` (`proto_oid == PROP_STUB_MISSING`, guarded by `vm.ic_valid_epoch`).
/// Jumps to `done` with the loaded `Value` on hit, or `slow_call` on miss.
#[allow(clippy::too_many_arguments)]
fn emit_runtime_prop_ic_given_obj(
    b: &mut FunctionBuilder,
    ptr_ty: types::Type,
    mem_trusted: MemFlagsData,
    vm_ptr: ClVal,
    objs_ptr: ClVal,
    obj_addr: ClVal,
    shape: ClVal,
    require_plain: bool,
    cell_ptr: usize,
    slow_call: Block,
    done: Block,
) {
    let chk_s0 = b.create_block();
    let kind = b.ins().uload8(types::I32, mem_trusted, obj_addr, 4);
    let kind_ok = if require_plain {
        b.ins()
            .icmp_imm_s(IntCC::Equal, kind, kodra_vm::ObjKind::Plain as i64)
    } else {
        b.ins()
            .icmp_imm_s(IntCC::UnsignedLessThan, kind, kodra_vm::ObjKind::Proxy as i64)
    };
    b.ins().brif(kind_ok, chk_s0, &[], slow_call, &[]);

    b.switch_to_block(chk_s0);
    let cptr = b.ins().iconst(ptr_ty, cell_ptr as i64);
    // Compact branchless 2-way MRU probe (32B cell, single cache line, minimal CFG blocks!)
    let s0 = b.ins().load(types::I32, mem_trusted, cptr, 0);
    let s1 = b.ins().load(types::I32, mem_trusted, cptr, 4);
    let m0 = b.ins().icmp(IntCC::Equal, shape, s0);
    let m1 = b.ins().icmp(IntCC::Equal, shape, s1);
    let any = b.ins().bor(m0, m1);
    let hit_load = b.create_block();
    b.ins().brif(any, hit_load, &[], slow_call, &[]);

    b.switch_to_block(hit_load);
    let enc0 = b.ins().load(types::I32, mem_trusted, cptr, 8);
    let enc1 = b.ins().load(types::I32, mem_trusted, cptr, 12);
    let enc = b.ins().select(m0, enc0, enc1);
    let p0 = b.ins().load(types::I32, mem_trusted, cptr, 16);
    let p1 = b.ins().load(types::I32, mem_trusted, cptr, 20);
    let poid32 = b.ins().select(m0, p0, p1);
    let is_own = b.ins().icmp_imm_s(IntCC::Equal, poid32, -1i64);
    let proto_or_missing = b.create_block();
    let load_slot_blk = b.create_block();
    b.append_block_param(load_slot_blk, ptr_ty); // target_addr
    b.append_block_param(load_slot_blk, types::I32); // slot_enc (bit 31 = ov, low 30 bits = off/idx)
    b.ins().brif(
        is_own,
        load_slot_blk,
        &[obj_addr.into(), enc.into()],
        proto_or_missing,
        &[],
    );

    b.switch_to_block(proto_or_missing);
    let cell_ep = b.ins().load(types::I64, mem_trusted, cptr, 24);
    let cur_ep = b
        .ins()
        .load(types::I64, mem_trusted, vm_ptr, VM_IC_VALID_EPOCH_OFFSET);
    let ep_ok = b.ins().icmp(IntCC::Equal, cell_ep, cur_ep);
    let ep_ok_blk = b.create_block();
    b.ins().brif(ep_ok, ep_ok_blk, &[], slow_call, &[]);

    b.switch_to_block(ep_ok_blk);
    let is_missing = b
        .ins()
        .icmp_imm_s(IntCC::Equal, poid32, (PROP_STUB_MISSING as i32) as i64);
    let undef_c = b.ins().iconst(types::I64, Value::UNDEFINED.bits() as i64);
    let proto_load_blk = b.create_block();
    b.ins()
        .brif(is_missing, done, &[undef_c.into()], proto_load_blk, &[]);

    b.switch_to_block(proto_load_blk);
    let poid_p = b.ins().uextend(ptr_ty, poid32);
    let p_off = b.ins().ishl_imm_u(poid_p, 6);
    let proto_addr = b.ins().iadd(objs_ptr, p_off);
    let slot_enc = b.ins().band_imm_u(enc, (!0x4000_0000u32) as i64);
    b.ins()
        .jump(load_slot_blk, &[proto_addr.into(), slot_enc.into()]);

    b.switch_to_block(load_slot_blk);
    let target_addr = b.block_params(load_slot_blk)[0];
    let s_enc = b.block_params(load_slot_blk)[1];
    let is_ov = b.ins().icmp_imm_s(IntCC::SignedLessThan, s_enc, 0);
    let inline_blk = b.create_block();
    let ov_blk = b.create_block();
    b.set_cold_block(ov_blk);
    b.ins().brif(is_ov, ov_blk, &[], inline_blk, &[]);

    b.switch_to_block(inline_blk);
    let off_p = b.ins().uextend(ptr_ty, s_enc);
    let addr = b.ins().iadd(target_addr, off_p);
    let val_in = b.ins().load(types::I64, mem_trusted, addr, 0);
    b.ins().jump(done, &[val_in.into()]);

    b.switch_to_block(ov_blk);
    let ov_id32 = b.ins().load(types::I32, mem_trusted, target_addr, 12);
    let no_ov_c = b.ins().iconst(types::I32, -1);
    let is_no_ov = b.ins().icmp(IntCC::Equal, ov_id32, no_ov_c);
    let chk_len = b.create_block();
    b.set_cold_block(chk_len);
    b.ins().brif(is_no_ov, slow_call, &[], chk_len, &[]);

    b.switch_to_block(chk_len);
    let ov_hdrs_ptr = b.ins().load(ptr_ty, mem_trusted, vm_ptr, 48);
    let ov_id = b.ins().uextend(ptr_ty, ov_id32);
    let hdr_off = b.ins().ishl_imm_u(ov_id, 4);
    let hdr_addr = b.ins().iadd(ov_hdrs_ptr, hdr_off);
    let ov_len = b.ins().load(ptr_ty, mem_trusted, hdr_addr, 8);
    let ov_idx32 = b.ins().band_imm_u(s_enc, 0x3FFF_FFFF);
    let ov_idx = b.ins().uextend(ptr_ty, ov_idx32);
    let in_bounds = b.ins().icmp(IntCC::UnsignedLessThan, ov_idx, ov_len);
    let do_ov_load = b.create_block();
    b.set_cold_block(do_ov_load);
    b.ins().brif(in_bounds, do_ov_load, &[], slow_call, &[]);

    b.switch_to_block(do_ov_load);
    let ov_ptr = b.ins().load(ptr_ty, mem_trusted, hdr_addr, 0);
    let ov_off = b.ins().ishl_imm_u(ov_idx, 3);
    let ov_elem_addr = b.ins().iadd(ov_ptr, ov_off);
    let val_ov = b.ins().load(types::I64, mem_trusted, ov_elem_addr, 0);
    b.ins().jump(done, &[val_ov.into()]);
}

/// Emits an inline VM-wide `PropStubCache` (2048 × 16B direct-mapped) probe given already-unboxed
/// `(obj_addr, shape)` for megamorphic or cold `Op::GetProp` sites (own inline, own overflow,
/// epoch-guarded prototype properties, AND epoch-guarded negative `PROP_STUB_MISSING` lookups!).
/// Never checks `FLAG_HAS_OWN_META`; own accessors are excluded by `Shape::has_own_accessor`
/// inside `Vm::record_prop_stub` / `Vm::record_prop_stub_missing`.
/// Jumps to `done(val)` on cache hit, or `slow_call` on miss.
#[allow(clippy::too_many_arguments)]
fn emit_prop_stub_cache_probe(
    b: &mut FunctionBuilder,
    ptr_ty: types::Type,
    mem_trusted: MemFlagsData,
    vm_ptr: ClVal,
    objs_ptr: ClVal,
    obj_addr: ClVal,
    shape: ClVal,
    atom: kodra_ast::Atom,
    require_plain: bool,
    slow_call: Block,
    done: Block,
) {
    // Guard `obj.kind < Proxy (16)` (and `obj.kind == Plain` for virtual/numeric atoms).
    let kind = b.ins().uload8(types::I32, mem_trusted, obj_addr, 4);
    let kind_ok = if require_plain {
        b.ins()
            .icmp_imm_s(IntCC::Equal, kind, kodra_vm::ObjKind::Plain as i64)
    } else {
        b.ins()
            .icmp_imm_s(IntCC::UnsignedLessThan, kind, kodra_vm::ObjKind::Proxy as i64)
    };
    let probe_blk = b.create_block();
    b.ins().brif(kind_ok, probe_blk, &[], slow_call, &[]);

    b.switch_to_block(probe_blk);
    let mult_c = b
        .ins()
        .iconst(types::I32, (PROP_STUB_HASH_MULT as i32) as i64);
    let prod = b.ins().imul(shape, mult_c);
    let atom_c = b.ins().iconst(types::I32, (atom.0 as i32) as i64);
    let xored = b.ins().bxor(prod, atom_c);
    let idx32 = b.ins().band_imm_u(xored, PROP_STUB_CACHE_MASK as i64);
    let idx_p = b.ins().uextend(ptr_ty, idx32);
    let entry_off = b.ins().ishl_imm_u(idx_p, 4);
    let cache_ptr = b
        .ins()
        .load(ptr_ty, mem_trusted, vm_ptr, VM_PROP_STUB_CACHE_PTR_OFFSET);
    let entry_ptr = b.ins().iadd(cache_ptr, entry_off);

    let pair_ok = {
        #[cfg(target_endian = "little")]
        {
            let shape64 = b.ins().uextend(types::I64, shape);
            let atom_hi = b.ins().iconst(types::I64, ((atom.0 as u64) << 32) as i64);
            let exp_pair = b.ins().bor(shape64, atom_hi);
            let act_pair = b.ins().load(types::I64, mem_trusted, entry_ptr, 0);
            b.ins().icmp(IntCC::Equal, act_pair, exp_pair)
        }
        #[cfg(not(target_endian = "little"))]
        {
            let es = b.ins().load(types::I32, mem_trusted, entry_ptr, 0);
            let ea = b.ins().load(types::I32, mem_trusted, entry_ptr, 4);
            let ms = b.ins().icmp(IntCC::Equal, es, shape);
            let ma = b.ins().icmp(IntCC::Equal, ea, atom_c);
            b.ins().band(ms, ma)
        }
    };
    let hit_entry = b.create_block();
    b.ins().brif(pair_ok, hit_entry, &[], slow_call, &[]);

    b.switch_to_block(hit_entry);
    let enc32 = b.ins().load(types::I32, mem_trusted, entry_ptr, 8);
    let proto_oid32 = b.ins().load(types::I32, mem_trusted, entry_ptr, 12);
    let is_own = b.ins().icmp_imm_s(IntCC::Equal, proto_oid32, -1i64);
    let proto_blk = b.create_block();
    let read_slot_blk = b.create_block();
    b.append_block_param(read_slot_blk, ptr_ty);
    b.ins()
        .brif(is_own, read_slot_blk, &[obj_addr.into()], proto_blk, &[]);

    b.switch_to_block(proto_blk);
    let stub_ep = b
        .ins()
        .load(types::I64, mem_trusted, vm_ptr, VM_PROP_STUB_EPOCH_OFFSET);
    let cur_ep = b.ins().load(types::I64, mem_trusted, vm_ptr, 56);
    let ep_ok = b.ins().icmp(IntCC::Equal, stub_ep, cur_ep);
    let proto_ok_blk = b.create_block();
    b.ins().brif(ep_ok, proto_ok_blk, &[], slow_call, &[]);

    b.switch_to_block(proto_ok_blk);
    let is_missing = b
        .ins()
        .icmp_imm_s(IntCC::Equal, proto_oid32, (PROP_STUB_MISSING as i32) as i64);
    let undef_c = b.ins().iconst(types::I64, Value::UNDEFINED.bits() as i64);
    let proto_slot_blk = b.create_block();
    b.ins()
        .brif(is_missing, done, &[undef_c.into()], proto_slot_blk, &[]);

    b.switch_to_block(proto_slot_blk);
    let poid_p = b.ins().uextend(ptr_ty, proto_oid32);
    let p_off = b.ins().ishl_imm_u(poid_p, 6);
    let proto_addr = b.ins().iadd(objs_ptr, p_off);
    b.ins().jump(read_slot_blk, &[proto_addr.into()]);

    b.switch_to_block(read_slot_blk);
    let target_addr = b.block_params(read_slot_blk)[0];
    let is_inline = b
        .ins()
        .icmp_imm_s(IntCC::UnsignedLessThan, enc32, INLINE_SLOTS as i64);
    let inline_blk = b.create_block();
    let ov_blk = b.create_block();
    b.ins().brif(is_inline, inline_blk, &[], ov_blk, &[]);

    b.switch_to_block(inline_blk);
    let enc_p = b.ins().uextend(ptr_ty, enc32);
    let byte_off = b.ins().ishl_imm_u(enc_p, 3);
    let slot_base = b.ins().iadd(target_addr, byte_off);
    let val_in = b.ins().load(types::I64, mem_trusted, slot_base, 16);
    b.ins().jump(done, &[val_in.into()]);

    b.switch_to_block(ov_blk);
    let ov_id32 = b.ins().load(types::I32, mem_trusted, target_addr, 12);
    let no_ov_c = b.ins().iconst(types::I32, -1);
    let is_no_ov = b.ins().icmp(IntCC::Equal, ov_id32, no_ov_c);
    let chk_len = b.create_block();
    b.ins().brif(is_no_ov, slow_call, &[], chk_len, &[]);

    b.switch_to_block(chk_len);
    let ov_hdrs_ptr = b.ins().load(ptr_ty, mem_trusted, vm_ptr, 48);
    let ov_id = b.ins().uextend(ptr_ty, ov_id32);
    let hdr_off = b.ins().ishl_imm_u(ov_id, 4);
    let hdr_addr = b.ins().iadd(ov_hdrs_ptr, hdr_off);
    let ov_len = b.ins().load(ptr_ty, mem_trusted, hdr_addr, 8);
    let ov_idx32 = b.ins().iadd_imm_s(enc32, -(INLINE_SLOTS as i64));
    let ov_idx = b.ins().uextend(ptr_ty, ov_idx32);
    let in_bounds = b.ins().icmp(IntCC::UnsignedLessThan, ov_idx, ov_len);
    let do_ov_load = b.create_block();
    b.ins().brif(in_bounds, do_ov_load, &[], slow_call, &[]);

    b.switch_to_block(do_ov_load);
    let ov_ptr = b.ins().load(ptr_ty, mem_trusted, hdr_addr, 0);
    let ov_off = b.ins().ishl_imm_u(ov_idx, 3);
    let ov_elem_addr = b.ins().iadd(ov_ptr, ov_off);
    let val_ov = b.ins().load(types::I64, mem_trusted, ov_elem_addr, 0);
    b.ins().jump(done, &[val_ov.into()]);
}

/// Identifies synchronous `Op::IterInit` (`flags == 0`) iterator registers eligible for zero-alloc
/// stack Array iteration: defined ONLY by sync `Op::IterInit`, read ONLY by sync `Op::IterNext`
/// (`ins.a == r`, `ins.dst != r`, `ins.b != r`) and sync `Op::IterClose` (`ins.a == r`,
/// `ins.b != r`), and never captured by nested closures.
fn analyze_stack_array_iters(chunk: &Chunk, captured_locals: &[bool]) -> FxHashSet<u16> {
    let mut cands: FxHashSet<u16> = FxHashSet::default();
    for ins in &chunk.code {
        if ins.op == Op::IterInit && ins.flags == 0 {
            let r = ins.dst;
            if (r as usize) < captured_locals.len() && !captured_locals[r as usize] {
                cands.insert(r);
            }
        }
    }
    if cands.is_empty() {
        return cands;
    }
    let mut wbuf: Vec<u16> = Vec::new();
    let mut disqualified: FxHashSet<u16> = FxHashSet::default();
    for &ins in &chunk.code {
        wbuf.clear();
        collect_instr_written_regs(ins, &mut wbuf);
        for &wr in &wbuf {
            if cands.contains(&wr) && !(ins.op == Op::IterInit && ins.flags == 0 && ins.dst == wr) {
                disqualified.insert(wr);
            }
        }
        for &r in &cands {
            if disqualified.contains(&r) {
                continue;
            }
            if pic::instr_reads_reg(ins, r) {
                let allowed_read = (ins.op == Op::IterNext
                    && ins.flags == 0
                    && ins.a == r
                    && ins.dst != r
                    && ins.b != r)
                    || (ins.op == Op::IterClose
                        && (ins.flags & 2) == 0
                        && ins.a == r
                        && ins.b != r);
                if !allowed_read {
                    disqualified.insert(r);
                }
            }
        }
    }
    for r in disqualified {
        cands.remove(&r);
    }
    cands
}

/// Verifies at compile time that `%ArrayIteratorPrototype%`, `%IteratorPrototype%`, and
/// `Object.prototype` all carry `FLAG_IS_PROTO` and define NO `.return` property or accessor
/// (so any later addition bumps `vm.proto_epoch` and invalidates inline `Op::IterClose`).
fn array_iter_close_clean_at_compile_time(vm: &Vm) -> bool {
    let Some(arr_iter_proto) = vm
        .interner
        .lookup("\x01arr_iter_proto")
        .and_then(|a| vm.get_global(a))
        .and_then(Value::as_obj_id)
    else {
        return false;
    };
    let ret_atom = vm.interner.lookup("return");
    for proto_oid in [
        arr_iter_proto,
        vm.heap.iterator_proto,
        vm.heap.object_proto,
    ] {
        if proto_oid == u32::MAX {
            continue;
        }
        if !vm.heap.is_proto(proto_oid) {
            return false;
        }
        if let Some(ra) = ret_atom {
            if !vm.heap.accessors.is_empty() && vm.heap.accessors.contains_key(&(proto_oid, ra)) {
                return false;
            }
            if vm.heap.get_own_prop(proto_oid, ra).is_some() {
                return false;
            }
        }
    }
    true
}

/// Inline strict string equality for two `TAG_STR` values known to have distinct `str_id`s:
/// - Both inline (`0..=24B`, `max(tag_a, tag_b) <= 0x97`): 3 `u64` XOR+OR (0 loops, 0 C calls!)
/// - One inline / one long (`min(tag_a, tag_b) <= 0x97`): immediate `on_neq`!
/// - Both heap/slice (`>= 0xFE`) with differing `len`: immediate `on_neq`!
/// - Otherwise calls cold `f_strict_eq`.
#[allow(clippy::too_many_arguments)]
fn emit_inline_str_eq_branch(
    b: &mut FunctionBuilder,
    ptr_ty: types::Type,
    mem_trusted: MemFlagsData,
    vm_ptr: ClVal,
    lhs: ClVal,
    rhs: ClVal,
    f_strict_eq: FuncRef,
    on_eq: Block,
    on_neq: Block,
) {
    let strings_ptr = b
        .ins()
        .load(ptr_ty, mem_trusted, vm_ptr, VM_STRINGS_PTR_OFFSET);
    let sid_a32 = b.ins().ireduce(types::I32, lhs);
    let sid_b32 = b.ins().ireduce(types::I32, rhs);
    let sid_a = b.ins().uextend(ptr_ty, sid_a32);
    let sid_b = b.ins().uextend(ptr_ty, sid_b32);
    let a_x2 = b.ins().ishl_imm_u(sid_a, 1);
    let a_x3 = b.ins().iadd(a_x2, sid_a);
    let off_a = b.ins().ishl_imm_u(a_x3, 3);
    let ptr_a = b.ins().iadd(strings_ptr, off_a);
    let b_x2 = b.ins().ishl_imm_u(sid_b, 1);
    let b_x3 = b.ins().iadd(b_x2, sid_b);
    let off_b = b.ins().ishl_imm_u(b_x3, 3);
    let ptr_b = b.ins().iadd(strings_ptr, off_b);

    let tag_a = b.ins().uload8(types::I32, mem_trusted, ptr_a, 23);
    let tag_b = b.ins().uload8(types::I32, mem_trusted, ptr_b, 23);
    let max_tag = b.ins().umax(tag_a, tag_b);
    let both_inline = b
        .ins()
        .icmp_imm_s(IntCC::UnsignedLessThanOrEqual, max_tag, 0x97);
    let inline_blk = b.create_block();
    let non_inline_blk = b.create_block();
    b.set_cold_block(non_inline_blk);
    b.ins()
        .brif(both_inline, inline_blk, &[], non_inline_blk, &[]);

    b.switch_to_block(inline_blk);
    let a0 = b.ins().load(types::I64, mem_trusted, ptr_a, 0);
    let b0 = b.ins().load(types::I64, mem_trusted, ptr_b, 0);
    let d0 = b.ins().bxor(a0, b0);
    let a1 = b.ins().load(types::I64, mem_trusted, ptr_a, 8);
    let b1 = b.ins().load(types::I64, mem_trusted, ptr_b, 8);
    let d1 = b.ins().bxor(a1, b1);
    let a2 = b.ins().load(types::I64, mem_trusted, ptr_a, 16);
    let b2 = b.ins().load(types::I64, mem_trusted, ptr_b, 16);
    let d2 = b.ins().bxor(a2, b2);
    let d01 = b.ins().bor(d0, d1);
    let diff = b.ins().bor(d01, d2);
    let is_eq = b.ins().icmp_imm_s(IntCC::Equal, diff, 0);
    b.ins().brif(is_eq, on_eq, &[], on_neq, &[]);

    b.switch_to_block(non_inline_blk);
    // `JsStr` is always 24 bytes so offset 8 (`len: u32` for heap/slice) is always safely readable.
    let min_tag = b.ins().umin(tag_a, tag_b);
    let both_long = b
        .ins()
        .icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, min_tag, 0xFE);
    let len_a = b.ins().load(types::I32, mem_trusted, ptr_a, 8);
    let len_b = b.ins().load(types::I32, mem_trusted, ptr_b, 8);
    let same_len = b.ins().icmp(IntCC::Equal, len_a, len_b);
    let need_cmp = b.ins().band(both_long, same_len);
    let slow_str = b.create_block();
    b.set_cold_block(slow_str);
    b.ins().brif(need_cmp, slow_str, &[], on_neq, &[]);

    b.switch_to_block(slow_str);
    let call = b.ins().call(f_strict_eq, &[vm_ptr, lhs, rhs]);
    let flag = b.inst_results(call)[0];
    let eq_s = b.ins().icmp_imm_s(IntCC::NotEqual, flag, 0);
    b.ins().brif(eq_s, on_eq, &[], on_neq, &[]);
}

/// Inline pure-ASCII byte extraction for `str_val` (`TAG_STR`) at signed `idx32: I32`.
/// - On in-bounds pure-ASCII hit (`0 <= idx32 < len`): jumps to `hit_byte(byte: ptr_ty)`.
/// - On out-of-bounds pure-ASCII (`idx32 < 0 || idx32 >= len`): jumps to `oob_blk`.
/// - On non-ASCII (or big-endian inline): jumps to `non_ascii_blk`.
#[allow(clippy::too_many_arguments)]
fn emit_inline_str_ascii_byte(
    b: &mut FunctionBuilder,
    ptr_ty: types::Type,
    mem_trusted: MemFlagsData,
    vm_ptr: ClVal,
    str_val: ClVal,
    idx32: ClVal,
    hit_byte: Block,
    oob_blk: Block,
    non_ascii_blk: Block,
) {
    let strings_ptr = b
        .ins()
        .load(ptr_ty, mem_trusted, vm_ptr, VM_STRINGS_PTR_OFFSET);
    let sid32 = b.ins().ireduce(types::I32, str_val);
    let sid = b.ins().uextend(ptr_ty, sid32);
    let x2 = b.ins().ishl_imm_u(sid, 1);
    let x3 = b.ins().iadd(x2, sid);
    let off = b.ins().ishl_imm_u(x3, 3);
    let str_ptr = b.ins().iadd(strings_ptr, off);

    let tag = b.ins().uload8(types::I32, mem_trusted, str_ptr, 23);
    let is_inline = b.ins().icmp_imm_s(IntCC::UnsignedLessThan, tag, 0xFE);
    let inline_blk = b.create_block();
    let heap_blk = b.create_block();
    b.ins().brif(is_inline, inline_blk, &[], heap_blk, &[]);

    b.switch_to_block(inline_blk);
    #[cfg(target_endian = "little")]
    {
        let w0 = b.ins().load(types::I64, mem_trusted, str_ptr, 0);
        let w1 = b.ins().load(types::I64, mem_trusted, str_ptr, 8);
        let w2 = b.ins().load(types::I64, mem_trusted, str_ptr, 16);
        let mask_low7 = b.ins().iconst(types::I64, 0x00FF_FFFF_FFFF_FFFFu64 as i64);
        let w2_data = b.ins().band(w2, mask_low7);
        let w01 = b.ins().bor(w0, w1);
        let all_w = b.ins().bor(w01, w2_data);
        let hi_mask = b.ins().iconst(types::I64, 0x8080_8080_8080_8080u64 as i64);
        let hi_bits = b.ins().band(all_w, hi_mask);
        let is_ascii = b.ins().icmp_imm_s(IntCC::Equal, hi_bits, 0);
        let in_ascii_blk = b.create_block();
        b.ins()
            .brif(is_ascii, in_ascii_blk, &[], non_ascii_blk, &[]);

        b.switch_to_block(in_ascii_blk);
        let is_24 = b.ins().icmp_imm_s(IntCC::UnsignedLessThan, tag, 0x80);
        let c24 = b.ins().iconst(types::I32, 24);
        let low_len = b.ins().band_imm_u(tag, 0x7F);
        let len32 = b.ins().select(is_24, c24, low_len);
        // Unsigned `<` rejects both `idx32 < 0` (bit 31 set -> >= 2^31 > 24) and `idx32 >= len32`!
        let in_b = b.ins().icmp(IntCC::UnsignedLessThan, idx32, len32);
        let do_in_load = b.create_block();
        b.ins().brif(in_b, do_in_load, &[], oob_blk, &[]);

        b.switch_to_block(do_in_load);
        let idx_p = b.ins().uextend(ptr_ty, idx32);
        let ch_addr = b.ins().iadd(str_ptr, idx_p);
        let ch = b.ins().uload8(ptr_ty, mem_trusted, ch_addr, 0);
        b.ins().jump(hit_byte, &[ch.into()]);
    }
    #[cfg(not(target_endian = "little"))]
    {
        b.ins().jump(non_ascii_blk, &[]);
    }

    b.switch_to_block(heap_blk);
    let af = b.ins().uload8(types::I32, mem_trusted, str_ptr, 16);
    let is_ascii_h = b.ins().icmp_imm_s(IntCC::Equal, af, 1);
    let h_ascii_blk = b.create_block();
    b.ins()
        .brif(is_ascii_h, h_ascii_blk, &[], non_ascii_blk, &[]);

    b.switch_to_block(h_ascii_blk);
    let len32_h = b.ins().load(types::I32, mem_trusted, str_ptr, 8);
    let ge0 = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, idx32, 0);
    let lt_len = b.ins().icmp(IntCC::UnsignedLessThan, idx32, len32_h);
    let in_b_h = b.ins().band(ge0, lt_len);
    let do_h_load = b.create_block();
    b.ins().brif(in_b_h, do_h_load, &[], oob_blk, &[]);

    b.switch_to_block(do_h_load);
    let data_ptr = b.ins().load(ptr_ty, mem_trusted, str_ptr, 0);
    let idx_p = b.ins().uextend(ptr_ty, idx32);
    let ch_addr = b.ins().iadd(data_ptr, idx_p);
    let ch = b.ins().uload8(ptr_ty, mem_trusted, ch_addr, 0);
    b.ins().jump(hit_byte, &[ch.into()]);
}

/// Emits a self-healing 2-way MRU runtime `SetProp` inline cache given already-unboxed
/// `(obj_addr, shape)` backed by a pinned 40-byte `JitSetPropIcCell` at `cell_ptr`.
/// Supports ALL THREE cases inline on writable `ObjKind::Plain` objects:
/// 1. Own inline overwrite (`bit 31 == 0 && bit 30 == 0`) -> jumps to `hit_overwrite`.
/// 2. Own overflow overwrite (`bit 31 == 1`) -> jumps to `hit_overwrite`.
/// 3. Inline shape transition `old_shape -> new_shape` (`bit 30 == 1`, guarded by `vm.proto_epoch`,
///    updating `inline_slots[slot]`, `obj.shape = new_shape`, and `obj.slot_len = slot + 1`)
///    -> jumps to `hit_transition(new_shape: I32)`.
/// Jumps to `slow_call` on miss, epoch mismatch, or restricted/non-plain object.
#[allow(clippy::too_many_arguments)]
fn emit_runtime_2way_set_ic_given_obj(
    b: &mut FunctionBuilder,
    ptr_ty: types::Type,
    mem_trusted: MemFlagsData,
    vm_ptr: ClVal,
    obj_addr: ClVal,
    shape: ClVal,
    val: ClVal,
    cell_ptr: usize,
    slow_call: Block,
    hit_overwrite: Block,
    hit_transition: Block,
) {
    let chk_cell = b.create_block();
    #[cfg(target_endian = "little")]
    {
        let kf16 = b.ins().uload16(types::I32, mem_trusted, obj_addr, 4);
        let masked = b.ins().band_imm_u(kf16, pic::SET_PROP_KIND_FLAGS_MASK as i64);
        let plain_ok = b.ins().icmp_imm_s(IntCC::Equal, masked, 0);
        b.ins().brif(plain_ok, chk_cell, &[], slow_call, &[]);
    }
    #[cfg(not(target_endian = "little"))]
    {
        let kind = b.ins().uload8(types::I32, mem_trusted, obj_addr, 4);
        let flags = b.ins().uload8(types::I32, mem_trusted, obj_addr, 5);
        let is_plain = b.ins().icmp_imm_s(IntCC::Equal, kind, 0);
        let restr = b.ins().band_imm_u(flags, pic::SET_PROP_FORBIDDEN_FLAGS as i64);
        let ok_flags = b.ins().icmp_imm_s(IntCC::Equal, restr, 0);
        let plain_ok = b.ins().band(is_plain, ok_flags);
        b.ins().brif(plain_ok, chk_cell, &[], slow_call, &[]);
    }

    b.switch_to_block(chk_cell);
    let cptr = b.ins().iconst(ptr_ty, cell_ptr as i64);
    let s0 = b.ins().load(types::I32, mem_trusted, cptr, 0);
    let s1 = b.ins().load(types::I32, mem_trusted, cptr, 12);
    let m0 = b.ins().icmp(IntCC::Equal, shape, s0);
    let m1 = b.ins().icmp(IntCC::Equal, shape, s1);
    let any = b.ins().bor(m0, m1);
    let hit_store = b.create_block();
    b.ins().brif(any, hit_store, &[], slow_call, &[]);

    b.switch_to_block(hit_store);
    let off0 = b.ins().load(types::I32, mem_trusted, cptr, 8);
    let off1 = b.ins().load(types::I32, mem_trusted, cptr, 20);
    let enc = b.ins().select(m0, off0, off1);
    let is_ov = b.ins().icmp_imm_s(IntCC::SignedLessThan, enc, 0);
    let non_ov_blk = b.create_block();
    let ov_blk = b.create_block();
    b.set_cold_block(ov_blk);
    b.ins().brif(is_ov, ov_blk, &[], non_ov_blk, &[]);

    b.switch_to_block(non_ov_blk);
    let trans_bit = b.ins().band_imm_u(enc, 0x4000_0000);
    let is_trans = b.ins().icmp_imm_s(IntCC::NotEqual, trans_bit, 0);
    let inline_ow_blk = b.create_block();
    let trans_blk = b.create_block();
    b.ins().brif(is_trans, trans_blk, &[], inline_ow_blk, &[]);

    b.switch_to_block(inline_ow_blk);
    let off_p = b.ins().uextend(ptr_ty, enc);
    let addr = b.ins().iadd(obj_addr, off_p);
    b.ins().store(mem_trusted, val, addr, 0);
    b.ins().jump(hit_overwrite, &[]);

    b.switch_to_block(trans_blk);
    let ep0 = b.ins().load(types::I64, mem_trusted, cptr, 24);
    let ep1 = b.ins().load(types::I64, mem_trusted, cptr, 32);
    let exp_ep = b.ins().select(m0, ep0, ep1);
    let cur_ep = b.ins().load(types::I64, mem_trusted, vm_ptr, 56);
    let ep_ok = b.ins().icmp(IntCC::Equal, cur_ep, exp_ep);
    let do_trans = b.create_block();
    b.ins().brif(ep_ok, do_trans, &[], slow_call, &[]);

    b.switch_to_block(do_trans);
    let ns0 = b.ins().load(types::I32, mem_trusted, cptr, 4);
    let ns1 = b.ins().load(types::I32, mem_trusted, cptr, 16);
    let new_shape = b.ins().select(m0, ns0, ns1);
    let byte_off32 = b.ins().band_imm_u(enc, 0x3FFF_FFFF);
    let byte_off_p = b.ins().uextend(ptr_ty, byte_off32);
    let slot_addr = b.ins().iadd(obj_addr, byte_off_p);
    b.ins().store(mem_trusted, val, slot_addr, 0);
    b.ins().store(mem_trusted, new_shape, obj_addr, 0);
    // CRITICAL FOR GC: `slot_len = slot + 1 = (byte_off - 8) >> 3`.
    let sl_sub = b.ins().iadd_imm_s(byte_off32, -8);
    let sl_32 = b.ins().ushr_imm_u(sl_sub, 3);
    let sl_16 = b.ins().ireduce(types::I16, sl_32);
    b.ins().store(mem_trusted, sl_16, obj_addr, 6);
    b.ins().jump(hit_transition, &[new_shape.into()]);

    b.switch_to_block(ov_blk);
    let ov_id32 = b.ins().load(types::I32, mem_trusted, obj_addr, 12);
    let no_ov_c = b.ins().iconst(types::I32, -1);
    let is_no_ov = b.ins().icmp(IntCC::Equal, ov_id32, no_ov_c);
    let chk_len = b.create_block();
    b.set_cold_block(chk_len);
    b.ins().brif(is_no_ov, slow_call, &[], chk_len, &[]);

    b.switch_to_block(chk_len);
    let ov_hdrs_ptr = b.ins().load(ptr_ty, mem_trusted, vm_ptr, 48);
    let ov_id = b.ins().uextend(ptr_ty, ov_id32);
    let hdr_off = b.ins().ishl_imm_u(ov_id, 4);
    let hdr_addr = b.ins().iadd(ov_hdrs_ptr, hdr_off);
    let ov_len = b.ins().load(ptr_ty, mem_trusted, hdr_addr, 8);
    let ov_len_bytes = b.ins().ishl_imm_u(ov_len, 3);
    let ov_byte_off32 = b.ins().band_imm_u(enc, 0x7FFF_FFFF);
    let ov_byte_off = b.ins().uextend(ptr_ty, ov_byte_off32);
    let in_bounds = b.ins().icmp(IntCC::UnsignedLessThan, ov_byte_off, ov_len_bytes);
    let do_ov_store = b.create_block();
    b.set_cold_block(do_ov_store);
    b.ins().brif(in_bounds, do_ov_store, &[], slow_call, &[]);

    b.switch_to_block(do_ov_store);
    let ov_ptr = b.ins().load(ptr_ty, mem_trusted, hdr_addr, 0);
    let ov_elem_addr = b.ins().iadd(ov_ptr, ov_byte_off);
    b.ins().store(mem_trusted, val, ov_elem_addr, 0);
    b.ins().jump(hit_overwrite, &[]);
}

/// Forward must-analysis computing per-PC bitmasks of:
/// - `verified_shapes`: `hot_shapes` entries checked on EVERY incoming path
/// - `verified_writable`: `hot_shapes` entries verified non-proto/non-frozen/no-meta by a dominating `SetProp`
/// - `verified_reg_objs`: `hot_reg_objs` entries whose `(obj_addr, obj_shape)` was populated on EVERY path
/// - `verified_prop_vals`: `hot_prop_vals` entries whose inline slot value is still live & unmodified
#[allow(clippy::too_many_arguments)]
fn compute_verified_prop_info(
    vm: &Vm,
    chunk: &Chunk,
    prop_ics: &[kodra_bytecode::PropIc],
    boxed_fused_get_pcs: &FxHashSet<usize>,
    boxed_fused_calls: &FxHashMap<usize, BoxedFusedCallSite>,
    hot_shapes: &[((u16, u32), usize)],
    hot_reg_objs: &[(u16, usize)],
    hot_prop_vals: &[((u16, u32, u16), usize)],
    non_mutating_calls: &FxHashSet<usize>,
    this_only_regs: &[bool],
    reg_arr_hints: &[bool],
    reg_ta_hints: &[Option<kodra_vm::TypedArrayKind>],
    osr_entries: &[usize],
) -> VerifiedPropInfo {
    let code_len = chunk.code.len();
    if code_len == 0
        || (hot_shapes.is_empty() && hot_reg_objs.is_empty() && hot_prop_vals.is_empty())
    {
        return VerifiedPropInfo {
            verified_shapes: vec![0; code_len],
            verified_writable: vec![0; code_len],
            verified_reg_objs: vec![0; code_len],
            verified_prop_vals: vec![0; code_len],
        };
    }

    type State = (u8, u8, u8, u8);
    let mut entry: Vec<Option<State>> = vec![None; code_len];
    let mut worklist = Vec::with_capacity(code_len.min(64));
    let mut in_wl = vec![false; code_len];
    entry[0] = Some((0, 0, 0, 0));
    worklist.push(0);
    in_wl[0] = true;
    for &opc in osr_entries {
        if opc < code_len && opc != 0 && !in_wl[opc] {
            entry[opc] = Some((0, 0, 0, 0));
            worklist.push(opc);
            in_wl[opc] = true;
        }
    }
    // Catch landing pads can be entered from `exc_block` after any mutating/throwing op,
    // so clear verified shape/prop caches conservatively at every `catch_pc`.
    for ins in &chunk.code {
        if ins.op == Op::PushHandler && ins.a != 0xFFFF {
            let cpc = ins.a as usize;
            if cpc < code_len && cpc != 0 && !in_wl[cpc] {
                entry[cpc] = Some((0, 0, 0, 0));
                worklist.push(cpc);
                in_wl[cpc] = true;
            }
        }
    }

    let clear_reg = |mut st: State, reg: u16| -> State {
        for (idx, &((r, _), _)) in hot_shapes.iter().enumerate() {
            if r == reg {
                st.0 &= !(1u8 << idx);
                st.1 &= !(1u8 << idx);
            }
        }
        for (idx, &(r, _)) in hot_reg_objs.iter().enumerate() {
            if r == reg {
                st.2 &= !(1u8 << idx);
            }
        }
        for (idx, &((r, _, _), _)) in hot_prop_vals.iter().enumerate() {
            if r == reg {
                st.3 &= !(1u8 << idx);
            }
        }
        st
    };

    while let Some(pc) = worklist.pop() {
        in_wl[pc] = false;
        let Some(mut st) = entry[pc] else {
            continue;
        };
        let ins = chunk.code[pc];
        let mut succs: [Option<usize>; 2] = [None, None];
        let mut succ_n = 0usize;

        match ins.op {
            Op::Jump => {
                let tgt = ins.get_u32() as usize;
                if tgt < code_len {
                    succs[0] = Some(tgt);
                    succ_n = 1;
                }
            }
            Op::JumpIfFalse
            | Op::JumpIfTrue
            | Op::JumpIfNullish
            | Op::JumpIfNotNullish => {
                let tgt = ins.get_u32() as usize;
                if tgt < code_len {
                    succs[succ_n] = Some(tgt);
                    succ_n += 1;
                }
                if pc + 1 < code_len {
                    succs[succ_n] = Some(pc + 1);
                    succ_n += 1;
                }
            }
            Op::LtJumpFalse
            | Op::LteJumpFalse
            | Op::GtJumpFalse
            | Op::GteJumpFalse
            | Op::StrictEqJumpFalse
            | Op::StrictNeqJumpFalse => {
                let tgt = ins.b as usize;
                if tgt < code_len {
                    succs[succ_n] = Some(tgt);
                    succ_n += 1;
                }
                if pc + 1 < code_len {
                    succs[succ_n] = Some(pc + 1);
                    succ_n += 1;
                }
            }
            Op::Return | Op::ReturnUndefined | Op::Throw => {}
            Op::GetProp if boxed_fused_get_pcs.contains(&pc) => {
                if pc + 1 < code_len {
                    succs[0] = Some(pc + 1);
                    succ_n = 1;
                }
            }
            Op::GetProp => {
                let ic = prop_ics[ins.b as usize];
                if ic.state == 1 && !pic::has_accessor_on_shape_chain(vm, ic.shape_id, ic.atom) {
                    let mut in_hot_shape = false;
                    for (idx, &((r, sid), _)) in hot_shapes.iter().enumerate() {
                        if r == ins.a && sid == ic.shape_id {
                            st.0 |= 1u8 << idx;
                            in_hot_shape = true;
                        }
                    }
                    if in_hot_shape {
                        for (pidx, &((r, sid, slot), _)) in hot_prop_vals.iter().enumerate() {
                            if r == ins.a && sid == ic.shape_id && slot == ic.slot {
                                st.3 |= 1u8 << pidx;
                            }
                        }
                    }
                    for (ridx, &(r, _)) in hot_reg_objs.iter().enumerate() {
                        if r == ins.a {
                            st.2 |= 1u8 << ridx;
                        }
                    }
                } else if ic.state == 0
                    || ic.state == 255
                    || pic::validate_get_prop_ic_for_inline(vm, ic).is_some()
                {
                    for (ridx, &(r, _)) in hot_reg_objs.iter().enumerate() {
                        if r == ins.a {
                            st.2 |= 1u8 << ridx;
                        }
                    }
                } else {
                    st = (0, 0, 0, 0);
                }
                st = clear_reg(st, ins.dst);
                if pc + 1 < code_len {
                    succs[0] = Some(pc + 1);
                    succ_n = 1;
                }
            }
            Op::SetProp => {
                let ic = prop_ics[ins.b as usize];
                if ic.state == 1
                    && pic::validate_set_prop_overwrite_for_inline(vm, ic.shape_id, ic.slot, ic.atom)
                {
                    for (idx, &((r, sid), _)) in hot_shapes.iter().enumerate() {
                        if r == ins.dst && sid == ic.shape_id {
                            st.0 |= 1u8 << idx;
                            st.1 |= 1u8 << idx;
                        }
                    }
                    // Clear any cached property value that could alias `(shape_id, slot)`.
                    for (pidx, &((_, sid, slot), _)) in hot_prop_vals.iter().enumerate() {
                        if sid == ic.shape_id && slot == ic.slot {
                            st.3 &= !(1u8 << pidx);
                        }
                    }
                } else if ic.state == 2
                    && pic::validate_set_prop_transition_for_inline(
                        vm,
                        ic.shape_id,
                        ic.target_shape_id,
                        ic.slot,
                        ic.atom,
                    )
                {
                    // Clear all aliased registers, then propagate the freshly transitioned
                    // writable `(ins.dst, target_shape_id)` so chained AST/constructor stores
                    // skip redundant tag/shape/flags guards!
                    st = (0, 0, 0, 0);
                    for (idx, &((r, sid), _)) in hot_shapes.iter().enumerate() {
                        if r == ins.dst && sid == ic.target_shape_id {
                            st.0 |= 1u8 << idx;
                            st.1 |= 1u8 << idx;
                        }
                    }
                } else {
                    st = (0, 0, 0, 0);
                }
                if pc + 1 < code_len {
                    succs[0] = Some(pc + 1);
                    succ_n = 1;
                }
            }
            Op::Call | Op::CallThis => {
                if non_mutating_calls.contains(&pc) {
                    if ins.op == Op::CallThis
                        && matches!(
                            boxed_fused_calls.get(&pc),
                            Some(BoxedFusedCallSite {
                                kind: BoxedFusedCallKind::Proto { .. },
                                ..
                            })
                        )
                    {
                        for (ridx, &(r, _)) in hot_reg_objs.iter().enumerate() {
                            if r == ins.b {
                                st.2 |= 1u8 << ridx;
                            }
                        }
                    }
                    st = clear_reg(st, ins.dst);
                } else {
                    st = (0, 0, 0, 0);
                }
                if pc + 1 < code_len {
                    succs[0] = Some(pc + 1);
                    succ_n = 1;
                }
            }
            Op::DefineProp
            | Op::Construct
            | Op::ConstructSpread
            | Op::CallSpread
            | Op::NewObject
            | Op::NewObjectLiteral
            | Op::NewArray
            | Op::ArrayPush
            | Op::ArraySpread
            | Op::ObjectSpread
            | Op::DeleteProp
            | Op::DeleteElem
            | Op::CreateClosure
            | Op::CreateClass
            | Op::DefineMethod
            | Op::DefineComputedProp
            | Op::CloseUpvalues
            | Op::ConcatStr
            | Op::TypeofGlobal
            | Op::Pow
            | Op::In
            | Op::ForInKeys
            | Op::IterInit
            | Op::IterNext
            | Op::IterClose => {
                st = (0, 0, 0, 0);
                if pc + 1 < code_len {
                    succs[0] = Some(pc + 1);
                    succ_n = 1;
                }
            }
            Op::LoadConst => {
                let ci = ins.get_u32() as usize;
                if !matches!(
                    chunk.consts[ci],
                    kodra_bytecode::Constant::Float(_) | kodra_bytecode::Constant::Str(_)
                ) {
                    st = (0, 0, 0, 0);
                } else {
                    st = clear_reg(st, ins.dst);
                }
                if pc + 1 < code_len {
                    succs[0] = Some(pc + 1);
                    succ_n = 1;
                }
            }
            Op::LoadThis => {
                if !this_only_regs.get(ins.dst as usize).copied().unwrap_or(false) {
                    st = clear_reg(st, ins.dst);
                }
                if pc + 1 < code_len {
                    succs[0] = Some(pc + 1);
                    succ_n = 1;
                }
            }
            Op::SetElem => {
                let is_known_arr_or_ta = reg_arr_hints.get(ins.dst as usize).copied().unwrap_or(false)
                    || reg_ta_hints
                        .get(ins.dst as usize)
                        .copied()
                        .flatten()
                        .is_some();
                if is_known_arr_or_ta {
                    st.3 = 0;
                } else {
                    // Plain-object string-key SetElem (`SetStrElemIcCell`) can transition shapes!
                    st = (0, 0, 0, 0);
                }
                if pc + 1 < code_len {
                    succs[0] = Some(pc + 1);
                    succ_n = 1;
                }
            }
            Op::SetGlobal
            | Op::DefineGlobal
            | Op::SetUpvalue
            | Op::PushHandler
            | Op::PopHandler
            | Op::RequireObjectCoercible => {
                if pc + 1 < code_len {
                    succs[0] = Some(pc + 1);
                    succ_n = 1;
                }
            }
            _ => {
                st = clear_reg(st, ins.dst);
                if pc + 1 < code_len {
                    succs[0] = Some(pc + 1);
                    succ_n = 1;
                }
            }
        }

        for next_pc in succs.iter().take(succ_n).flatten().copied() {
            let changed = match entry[next_pc] {
                None => {
                    entry[next_pc] = Some(st);
                    true
                }
                Some(old) => {
                    let joined = (old.0 & st.0, old.1 & st.1, old.2 & st.2, old.3 & st.3);
                    if joined != old {
                        entry[next_pc] = Some(joined);
                        true
                    } else {
                        false
                    }
                }
            };
            if changed && !in_wl[next_pc] {
                in_wl[next_pc] = true;
                worklist.push(next_pc);
            }
        }
    }

    let mut verified_shapes = Vec::with_capacity(code_len);
    let mut verified_writable = Vec::with_capacity(code_len);
    let mut verified_reg_objs = Vec::with_capacity(code_len);
    let mut verified_prop_vals = Vec::with_capacity(code_len);
    for st in entry {
        let (s, w, r, p) = st.unwrap_or((0, 0, 0, 0));
        verified_shapes.push(s);
        verified_writable.push(w);
        verified_reg_objs.push(r);
        verified_prop_vals.push(p);
    }
    VerifiedPropInfo {
        verified_shapes,
        verified_writable,
        verified_reg_objs,
        verified_prop_vals,
    }
}

/// Proves whether a small, side-effect-free `DirectReg1`/`DirectReg2` function (e.g. sort
/// comparators like `cmpRecord(a, b)` or field predicates like `(x) => x.active`) can verify
/// its parameter shapes ONCE at function entry (bailing to `jit_deopt_interp` before any side
/// effect), turning every `GetProp` on guarded parameters into a single unchecked `mov`!
fn analyze_pure_entry_guard(
    vm: &Vm,
    chunk: &Chunk,
    prop_ics: &[kodra_bytecode::PropIc],
    param_count: usize,
) -> Option<[Option<u32>; 2]> {
    if !chunk.upvalues.is_empty()
        || chunk.code.is_empty()
        || chunk.code.len() > 32
        || param_count == 0
        || param_count > 2
    {
        return None;
    }

    let mut param_shapes: [Option<u32>; 2] = [None; 2];
    let mut param_gp_counts: [usize; 2] = [0; 2];
    let mut wbuf: Vec<u16> = Vec::new();
    let code_len = chunk.code.len();
    let mut may_mutate_at = vec![false; code_len];

    for (pc, &ins) in chunk.code.iter().enumerate() {
        wbuf.clear();
        collect_instr_written_regs(ins, &mut wbuf);
        for &r in &wbuf {
            if (r as usize) < param_count {
                return None;
            }
        }
        match ins.op {
            Op::GetProp => {
                let r = ins.a as usize;
                let ic = prop_ics[ins.b as usize];
                if r >= param_count
                    || ic.state != 1
                    || (ic.slot as usize) >= INLINE_SLOTS
                    || pic::has_accessor_on_shape_chain(vm, ic.shape_id, ic.atom)
                {
                    return None;
                }
                match param_shapes[r] {
                    None => param_shapes[r] = Some(ic.shape_id),
                    Some(prev) if prev == ic.shape_id => {}
                    Some(_) => return None,
                }
                param_gp_counts[r] += 1;
            }
            Op::LoadUndefined
            | Op::LoadNull
            | Op::LoadBool
            | Op::LoadInt
            | Op::Move
            | Op::StrictEq
            | Op::StrictNeq
            | Op::StrictEqJumpFalse
            | Op::StrictNeqJumpFalse
            | Op::Not
            | Op::Jump
            | Op::JumpIfFalse
            | Op::JumpIfTrue
            | Op::JumpIfNullish
            | Op::JumpIfNotNullish
            | Op::Return
            | Op::ReturnUndefined => {}
            Op::LoadConst => {
                let ci = ins.get_u32() as usize;
                if !matches!(
                    chunk.consts.get(ci),
                    Some(kodra_bytecode::Constant::Float(_) | kodra_bytecode::Constant::Str(_))
                ) {
                    return None;
                }
            }
            Op::Add
            | Op::Sub
            | Op::Mul
            | Op::Div
            | Op::Mod
            | Op::AddIntImm
            | Op::Inc
            | Op::Dec
            | Op::BitAnd
            | Op::BitOr
            | Op::BitXor
            | Op::Shl
            | Op::Shr
            | Op::Ushr
            | Op::Neg
            | Op::ToNumber
            | Op::BitNot
            | Op::Eq
            | Op::Neq
            | Op::Lt
            | Op::Lte
            | Op::Gt
            | Op::Gte
            | Op::LtJumpFalse
            | Op::LteJumpFalse
            | Op::GtJumpFalse
            | Op::GteJumpFalse => {
                may_mutate_at[pc] = true;
            }
            _ => return None,
        }
    }

    if param_gp_counts[0] < 2 && param_gp_counts[1] < 2 {
        return None;
    }

    // Verify no `GetProp` is reachable after any `may_mutate_at` op whose slow path could
    // invoke `valueOf`/`toString` and mutate shapes!
    let mut gp_reachable = vec![false; code_len];
    let mut changed = true;
    while changed {
        changed = false;
        for pc in (0..code_len).rev() {
            let ins = chunk.code[pc];
            let mut r = ins.op == Op::GetProp;
            match ins.op {
                Op::Jump => {
                    let t = ins.get_u32() as usize;
                    if t < code_len {
                        r |= gp_reachable[t];
                    }
                }
                Op::JumpIfFalse
                | Op::JumpIfTrue
                | Op::JumpIfNullish
                | Op::JumpIfNotNullish => {
                    let t = ins.get_u32() as usize;
                    if t < code_len {
                        r |= gp_reachable[t];
                    }
                    if pc + 1 < code_len {
                        r |= gp_reachable[pc + 1];
                    }
                }
                Op::LtJumpFalse
                | Op::LteJumpFalse
                | Op::GtJumpFalse
                | Op::GteJumpFalse
                | Op::StrictEqJumpFalse
                | Op::StrictNeqJumpFalse => {
                    let t = ins.b as usize;
                    if t < code_len {
                        r |= gp_reachable[t];
                    }
                    if pc + 1 < code_len {
                        r |= gp_reachable[pc + 1];
                    }
                }
                Op::Return | Op::ReturnUndefined | Op::Throw => {}
                _ => {
                    if pc + 1 < code_len {
                        r |= gp_reachable[pc + 1];
                    }
                }
            }
            if r && !gp_reachable[pc] {
                gp_reachable[pc] = true;
                changed = true;
            }
        }
    }
    for pc in 0..code_len {
        if may_mutate_at[pc] {
            let ins = chunk.code[pc];
            let mut after = false;
            match ins.op {
                Op::LtJumpFalse | Op::LteJumpFalse | Op::GtJumpFalse | Op::GteJumpFalse => {
                    let t = ins.b as usize;
                    if t < code_len {
                        after |= gp_reachable[t];
                    }
                    if pc + 1 < code_len {
                        after |= gp_reachable[pc + 1];
                    }
                }
                _ => {
                    if pc + 1 < code_len {
                        after |= gp_reachable[pc + 1];
                    }
                }
            }
            if after {
                return None;
            }
        }
    }

    Some(param_shapes)
}

#[allow(clippy::too_many_arguments)]
fn compile_boxed_body(
    module: &mut JITModule,
    builder_ctx: &mut FunctionBuilderContext,
    ctx: &mut cranelift_codegen::Context,
    helpers: HelperIds,
    target_func_id: FuncId,
    vm: &Vm,
    chunk: &Chunk,
    chunk_idx: usize,
    bitwise_only_regs: &[bool],
    entry_mode: BoxedEntryMode,
    site_shape_cells: &mut Vec<Box<u32>>,
    ic_cells: &mut Vec<Box<[u32; 4]>>,
    set_prop_ic_cells: &mut Vec<Box<JitSetPropIcCell>>,
    get_prop_ic_cells: &mut Vec<Box<JitPropIcCell>>,
    str_elem_ic_cells: &mut Vec<Box<ts_typed::StrElemIcCell>>,
    set_str_elem_ic_cells: &mut Vec<Box<ts_typed::SetStrElemIcCell>>,
    instanceof_ic_cells: &mut Vec<Box<InstanceofIcCell>>,
    construct_ic_cells: &mut Vec<Box<ConstructIcCell>>,
) -> Option<()> {
    let target_config = module.target_config();
    let ptr_ty = target_config.pointer_type();
    let param_count = chunk.param_count as usize;
    let mem_trusted = MemFlagsData::trusted();
    let mem_plain = MemFlagsData::new();

    let mut sig = module.make_signature();
    sig.params.push(AbiParam::new(ptr_ty)); // vm: *mut Vm
    match entry_mode {
        BoxedEntryMode::FastSelf { has_this, .. } => {
            if has_this {
                sig.params.push(AbiParam::new(types::I64)); // this_bits: u64
            }
            for _ in 0..param_count {
                sig.params.push(AbiParam::new(types::I64));
            }
            sig.params.push(AbiParam::new(types::I32)); // rem_depth: remaining native recursion depth
        }
        BoxedEntryMode::JitFnDirect { .. } => {
            sig.params.push(AbiParam::new(types::I64)); // this_bits: u64
            sig.params.push(AbiParam::new(ptr_ty)); // args_ptr: *const u64
            sig.params.push(AbiParam::new(types::I32)); // argc: u32
        }
        BoxedEntryMode::DirectReg1 { .. } => {
            sig.params.push(AbiParam::new(types::I64)); // arg0: u64
        }
        BoxedEntryMode::DirectReg2 { .. } => {
            sig.params.push(AbiParam::new(types::I64)); // arg0: u64
            sig.params.push(AbiParam::new(types::I64)); // arg1: u64
        }
        BoxedEntryMode::Osr { .. } => {
            sig.params.push(AbiParam::new(ptr_ty)); // regs_ptr: *mut u64
            sig.params.push(AbiParam::new(types::I32)); // entry_pc: u32
        }
    }
    sig.returns.push(AbiParam::new(types::I64));

    module.clear_context(ctx);
    ctx.func.signature = sig;

    let h = helpers.import_into(module, &mut ctx.func);
    let self_fref = match entry_mode {
        BoxedEntryMode::FastSelf { fast_self_id, .. } => {
            Some(module.declare_func_in_func(fast_self_id, &mut ctx.func))
        }
        BoxedEntryMode::JitFnDirect {
            self_global,
            self_func_id,
            ..
        }
        | BoxedEntryMode::DirectReg1 {
            self_global,
            self_func_id,
        }
        | BoxedEntryMode::DirectReg2 {
            self_global,
            self_func_id,
        } => self_global.map(|_| module.declare_func_in_func(self_func_id, &mut ctx.func)),
        BoxedEntryMode::Osr { .. } => None,
    };
    let i32_direct_fref = match entry_mode {
        BoxedEntryMode::JitFnDirect {
            i32_kernel: Some(info),
            ..
        } => Some((module.declare_func_in_func(info.func_id, &mut ctx.func), info)),
        _ => None,
    };
    let ta_direct_fref = match entry_mode {
        BoxedEntryMode::JitFnDirect {
            ta_kernel: Some(kid),
            ..
        } => Some(module.declare_func_in_func(kid, &mut ctx.func)),
        _ => None,
    };
    let ts_num_direct_fref = match entry_mode {
        BoxedEntryMode::JitFnDirect {
            ts_num_kernel: Some(kid),
            ..
        } => Some(module.declare_func_in_func(kid, &mut ctx.func)),
        _ => None,
    };
    let self_bits_opt = match entry_mode {
        BoxedEntryMode::FastSelf { self_bits, .. } => Some(self_bits),
        BoxedEntryMode::JitFnDirect { self_global, .. }
        | BoxedEntryMode::DirectReg1 { self_global, .. }
        | BoxedEntryMode::DirectReg2 { self_global, .. } => self_global.map(|(_, b)| b),
        BoxedEntryMode::Osr { .. } => None,
    };

    // Synthesize cold (`state == 0`) GetProp/SetProp ICs from observed shapes on the same register
    // (warms cold `if`/`else` branches when a function compiles early at `hot=2`, e.g. comparators!).
    let prop_ics = intrinsics::synthesize_cold_prop_ics(vm, chunk);

    // Pre-scan fused `GetProp` + `CallThis` method call sites for guarded inlining / direct JIT dispatch
    let leaders_pre = collect_block_leaders(chunk);
    let fused_map = pic::find_fused_method_calls(chunk, &leaders_pre);
    let expected_proto_epoch = vm.proto_epoch;
    let mut boxed_fused_calls: FxHashMap<usize, BoxedFusedCallSite> = FxHashMap::default();
    let mut boxed_fused_get_pcs: FxHashSet<usize> = FxHashSet::default();
    let mut needs_indirect_jit_sig = false;
    // Per-caller inline expansion budget so large parser/orchestrator functions never blow up IR!
    let mut caller_inline_budget: usize = if chunk.code.len() <= 128 {
        144
    } else if chunk.code.len() <= 256 {
        84
    } else {
        0
    };

    // Index polymorphic call-site feedback (`state in 1..=4`) collected for this chunk (if any).
    let mut call_fb_by_pc: FxHashMap<usize, &kodra_bytecode::CallSiteFeedback> =
        FxHashMap::default();
    if let Some(sites) = vm.call_feedback.get(chunk_idx) {
        for fb in sites {
            if (1..=4).contains(&fb.state) && fb.len > 0 {
                call_fb_by_pc.insert(fb.pc as usize, fb);
            }
        }
    }

    for (&call_pc, &info) in &fused_map.by_call {
        let ic = prop_ics[info.ic_idx];
        let argc = chunk.code[call_pc].flags as usize;
        let mut resolved_targets: Vec<(u32, pic::ResolvedDirectClosure)> =
            pic::resolve_ic_proto_methods_any(vm, ic).unwrap_or_default();
        // Enrich fused `GetProp + CallThis` sites with polymorphic `vm.call_feedback` entries
        // (covers cold/mixed/megamorphic PropIcs when `call_feedback` has `1..=4` hot JS targets).
        if let Some(fb) = call_fb_by_pc.get(&call_pc) {
            let n = (fb.len as usize).min(fb.entries.len());
            for e in &fb.entries[..n] {
                if resolved_targets.len() >= 4 {
                    break;
                }
                if e.callee_chunk == u32::MAX || e.recv_shape == u32::MAX {
                    continue;
                }
                if resolved_targets.iter().any(|(s, _)| *s == e.recv_shape) {
                    continue;
                }
                if let Some((_, _, fn_val)) =
                    pic::resolve_proto_prop_for_shape(vm, e.recv_shape, ic.atom)
                {
                    if let Some(dc) = pic::extract_direct_jit_closure(vm, fn_val) {
                        if dc.callee_chunk_idx == e.callee_chunk as usize {
                            resolved_targets.push((e.recv_shape, dc));
                        }
                    }
                }
            }
        }
        if !resolved_targets.is_empty() {
            let dyn_arg_types = vec![SpecType::Dyn; argc];
            let mut targets = Vec::with_capacity(resolved_targets.len());
            for (shape_id, dc) in resolved_targets {
                if dc.can_inline_method {
                    if let Some(mplan) = inline_method::analyze_inlined_spec_method(
                        vm,
                        dc.callee_chunk_idx,
                        shape_id,
                        &dyn_arg_types,
                        0,
                        &[chunk_idx],
                    ) {
                        targets.push((shape_id, BoxedMethodTarget::Inlined(mplan)));
                        continue;
                    }
                }
                if caller_inline_budget > 0 {
                    if let Some(bplan) = inline_method::analyze_boxed_inline_plan(
                        vm,
                        dc.callee_chunk_idx,
                        Some(shape_id),
                        true,
                        argc,
                        0,
                        &[chunk_idx],
                        0,
                    ) {
                        if bplan.total_ops <= caller_inline_budget {
                            caller_inline_budget -= bplan.total_ops;
                            targets.push((
                                shape_id,
                                BoxedMethodTarget::BoxedInlined {
                                    plan: bplan,
                                    proto_closure_cid: dc.has_upvalues.then_some(dc.cid),
                                },
                            ));
                            continue;
                        }
                    }
                }
                needs_indirect_jit_sig = true;
                targets.push((
                    shape_id,
                    BoxedMethodTarget::DirectJit {
                        callee_chunk_idx: dc.callee_chunk_idx,
                        expected_fn_bits: Value::from_obj_id(dc.fn_oid).bits(),
                        closure_ctx: dc.has_upvalues.then_some((dc.fn_oid, dc.cid)),
                    },
                ));
            }
            boxed_fused_get_pcs.insert(info.get_pc);
            boxed_fused_calls.insert(
                call_pc,
                BoxedFusedCallSite {
                    ic_idx: info.ic_idx,
                    kind: BoxedFusedCallKind::Proto { targets },
                },
            );
        } else if ic.state == 3 {
            if let Some((proto_obj, slot, fn_val)) =
                pic::resolve_proto_prop_for_shape(vm, ic.shape_id, ic.atom)
            {
                if proto_obj == ic.proto_obj && slot == ic.slot {
                    if let Some(kb) = intrinsics::classify_builtin(vm, fn_val) {
                        if intrinsics::is_proto_builtin_arity_ok(kb, argc) {
                            boxed_fused_get_pcs.insert(info.get_pc);
                            boxed_fused_calls.insert(
                                call_pc,
                                BoxedFusedCallSite {
                                    ic_idx: info.ic_idx,
                                    kind: BoxedFusedCallKind::Proto {
                                        targets: vec![(
                                            ic.shape_id,
                                            BoxedMethodTarget::Builtin(kb),
                                        )],
                                    },
                                },
                            );
                        }
                    }
                }
            }
        } else if ic.state == 0 || ic.state == 1 {
            if let Some((
                expected_recv_bits,
                recv_oid,
                expected_shape_id,
                slot,
                expected_fn_bits,
                builtin,
            )) = intrinsics::resolve_fused_math_own_builtin(
                vm,
                chunk,
                &leaders_pre,
                info.get_pc,
                ic.atom,
                argc,
            ) {
                boxed_fused_get_pcs.insert(info.get_pc);
                boxed_fused_calls.insert(
                    call_pc,
                    BoxedFusedCallSite {
                        ic_idx: info.ic_idx,
                        kind: BoxedFusedCallKind::OwnBuiltin {
                            expected_recv_bits,
                            recv_oid,
                            expected_shape_id,
                            slot,
                            expected_fn_bits,
                            builtin,
                        },
                    },
                );
            } else if ic.state == 0 {
                if let Some(kb) =
                    intrinsics::resolve_fused_string_proto_builtin(vm, ic.atom, argc)
                {
                    boxed_fused_get_pcs.insert(info.get_pc);
                    boxed_fused_calls.insert(
                        call_pc,
                        BoxedFusedCallSite {
                            ic_idx: info.ic_idx,
                            kind: BoxedFusedCallKind::StringProto { builtin: kb },
                        },
                    );
                }
            }
        }
    }

    // Multi-op guarded peephole fusion:
    // - 3-step disjoint literal `.replaceAll(c0, r0).replaceAll(c1, r1).replaceAll(c2, r2)` (`escapeHtml`)
    // - Pure `arr.filter(f).map(g).reduce(h, init)` (`11_closures_higher_order`)
    let chained_replace_all3 =
        intrinsics::scan_chained_replace_all3(vm, chunk, &prop_ics, &leaders_pre);
    let fused_fmr =
        intrinsics::scan_fused_filter_map_reduce(vm, chunk, chunk_idx, &prop_ics, &leaders_pre);

    // 3-op bypass: `GetLength r_len, r_s; LoadInt r_z, 0; Gt r_dst, r_len, r_z` -> for `TAG_STR`,
    // empty string is canonically `str_id == 0`, so `s.length > 0` is `s != Value::from_str_id(0)`!
    let mut str_len_gt0: FxHashMap<usize, (u16, u16)> = FxHashMap::default();
    if chunk.code.len() >= 3 {
        for pc in 0..chunk.code.len() - 2 {
            if leaders_pre.contains(&(pc + 1)) || leaders_pre.contains(&(pc + 2)) {
                continue;
            }
            let i0 = chunk.code[pc];
            let i1 = chunk.code[pc + 1];
            let i2 = chunk.code[pc + 2];
            if i0.op == Op::GetLength
                && i1.op == Op::LoadInt
                && i1.get_i32() == 0
                && i2.op == Op::Gt
                && i1.dst != i0.dst
                && i1.dst != i0.a
                && i2.a == i0.dst
                && i2.b == i1.dst
                && (i0.dst == i2.dst || pic::is_reg_dead_after(chunk, pc + 2, i0.dst))
                && (i1.dst == i2.dst || pic::is_reg_dead_after(chunk, pc + 2, i1.dst))
            {
                str_len_gt0.insert(pc, (i0.a, i2.dst));
            }
        }
    }

    // Pre-scan callee-guarded calls (`DataView.*`, `Math.*`, `Map.*`, `Set.*`, inlined methods
    // with GetProp/GetElem argument expressions, and direct JIT sibling closure calls).
    let fused_call_pcs: FxHashSet<usize> = boxed_fused_calls.keys().copied().collect();
    let guarded_calls = intrinsics::scan_callee_guarded_calls(
        vm,
        chunk,
        chunk_idx,
        &prop_ics,
        &leaders_pre,
        &fused_call_pcs,
    );
    let mut skip_inlined_closures = fused_call_pcs.clone();
    skip_inlined_closures.extend(guarded_calls.keys().copied());
    let inlined_closures = if self_bits_opt.is_none() {
        closure_inline::scan_inlined_closure_calls(
            vm,
            chunk,
            chunk_idx,
            &leaders_pre,
            &skip_inlined_closures,
        )
    } else {
        FxHashMap::default()
    };
    let pure_entry_guard = match entry_mode {
        BoxedEntryMode::DirectReg1 { .. } | BoxedEntryMode::DirectReg2 { .. } => {
            analyze_pure_entry_guard(vm, chunk, &prop_ics, param_count)
        }
        _ => None,
    };

    // Build polymorphic `vm.call_feedback`-guided dispatch plans for non-fused `Op::CallThis` sites
    // (e.g. `this.outer(this.inner())` where argument evaluation prevents `GetProp` fusion).
    let mut poly_feedback_calls: FxHashMap<usize, Vec<PolyFeedbackCallTarget>> =
        FxHashMap::default();
    if !call_fb_by_pc.is_empty() {
        for (&call_pc, &fb) in &call_fb_by_pc {
            if call_pc >= chunk.code.len()
                || boxed_fused_calls.contains_key(&call_pc)
                || guarded_calls.contains_key(&call_pc)
            {
                continue;
            }
            let cins = chunk.code[call_pc];
            if cins.op != Op::CallThis {
                continue;
            }
            let fn_reg = cins.a;
            let argc = cins.flags as usize;
            // Find defining `GetProp` in same basic block so we can validate each feedback shape.
            let mut k = call_pc;
            let mut prop_atom = None;
            while k > 0 && !leaders_pre.contains(&k) {
                k -= 1;
                if pic::instr_writes_reg(chunk.code[k]) == Some(fn_reg) {
                    let def = chunk.code[k];
                    if def.op == Op::GetProp {
                        prop_atom = Some(prop_ics[def.b as usize].atom);
                    }
                    break;
                }
            }
            let Some(atom) = prop_atom else {
                continue;
            };
            let n = (fb.len as usize).min(fb.entries.len());
            let dyn_arg_types = vec![SpecType::Dyn; argc];
            let mut targets = Vec::new();
            let mut seen_shapes: Vec<u32> = Vec::new();
            for e in &fb.entries[..n] {
                if e.callee_chunk == u32::MAX
                    || e.recv_shape == u32::MAX
                    || seen_shapes.contains(&e.recv_shape)
                {
                    continue;
                }
                let Some((_, _, fn_val)) =
                    pic::resolve_proto_prop_for_shape(vm, e.recv_shape, atom)
                else {
                    continue;
                };
                let Some(dc) = pic::extract_direct_jit_closure(vm, fn_val) else {
                    continue;
                };
                if dc.callee_chunk_idx != e.callee_chunk as usize {
                    continue;
                }
                seen_shapes.push(e.recv_shape);
                if dc.can_inline_method {
                    if let Some(mplan) = inline_method::analyze_inlined_spec_method(
                        vm,
                        dc.callee_chunk_idx,
                        e.recv_shape,
                        &dyn_arg_types,
                        0,
                        &[chunk_idx],
                    ) {
                        let needs_recv_shape_guard =
                            mplan.this_prop_slots.iter().any(|s| s.is_some())
                                || !mplan.subcalls.is_empty();
                        targets.push(PolyFeedbackCallTarget::Inlined {
                            expected_fn_bits: fn_val.bits(),
                            recv_shape: e.recv_shape,
                            needs_recv_shape_guard,
                            plan: mplan,
                        });
                        continue;
                    }
                }
                if caller_inline_budget > 0 {
                    if let Some(bplan) = inline_method::analyze_boxed_inline_plan(
                        vm,
                        dc.callee_chunk_idx,
                        Some(e.recv_shape),
                        true,
                        argc,
                        0,
                        &[chunk_idx],
                        0,
                    ) {
                        if bplan.total_ops <= caller_inline_budget {
                            caller_inline_budget -= bplan.total_ops;
                            targets.push(PolyFeedbackCallTarget::BoxedInlined {
                                expected_fn_bits: fn_val.bits(),
                                recv_shape: e.recv_shape,
                                proto_closure_cid: dc.has_upvalues.then_some(dc.cid),
                                plan: bplan,
                            });
                            continue;
                        }
                    }
                }
                needs_indirect_jit_sig = true;
                targets.push(PolyFeedbackCallTarget::DirectJit {
                    expected_fn_bits: fn_val.bits(),
                    recv_shape: e.recv_shape,
                    callee_chunk_idx: dc.callee_chunk_idx,
                    closure_ctx: dc.has_upvalues.then_some((dc.fn_oid, dc.cid)),
                });
            }
            if !targets.is_empty() {
                poly_feedback_calls.insert(call_pc, targets);
            }
        }
    }

    // Wave 6B: Multi-level `BoxedInlinePlan` for plain `Op::Call` sites guided by
    // `vm.call_feedback` (`state in 1..=2`), `GetUpvalue`, or `GetGlobal` (when not already
    // handled by `inlined_closures` or `guarded_calls`).
    let mut boxed_call_inlines: FxHashMap<usize, Vec<BoxedCallInlineTarget>> = FxHashMap::default();
    if self_bits_opt.is_none() && caller_inline_budget > 0 {
        for (call_pc, &cins) in chunk.code.iter().enumerate() {
            if cins.op != Op::Call
                || inlined_closures.contains_key(&call_pc)
                || guarded_calls.contains_key(&call_pc)
            {
                continue;
            }
            let argc = cins.flags as usize;
            let mut cand_chunks: Vec<usize> = Vec::new();
            if let Some(&fb) = call_fb_by_pc.get(&call_pc) {
                if (1..=2).contains(&fb.state) {
                    let n = (fb.len as usize).min(2);
                    for e in &fb.entries[..n] {
                        if e.callee_chunk != u32::MAX {
                            let c = e.callee_chunk as usize;
                            if !cand_chunks.contains(&c) {
                                cand_chunks.push(c);
                            }
                        }
                    }
                }
            }
            if cand_chunks.is_empty() {
                // Discover from `GetGlobal` or `GetUpvalue` in same BB!
                let mut k = call_pc;
                let mut cur_reg = cins.a;
                while k > 0 && !leaders_pre.contains(&k) {
                    k -= 1;
                    let prev = chunk.code[k];
                    if pic::instr_writes_reg(prev) == Some(cur_reg) {
                        match prev.op {
                            Op::Move => cur_reg = prev.a,
                            Op::GetGlobal => {
                                if let Some(gv) = vm.get_global(kodra_ast::Atom(prev.get_u32())) {
                                    if let Some(dc) = pic::extract_direct_jit_closure(vm, gv) {
                                        cand_chunks.push(dc.callee_chunk_idx);
                                    }
                                }
                                break;
                            }
                            Op::GetUpvalue => {
                                let uv_idx = prev.a as usize;
                                let mut found: Option<usize> = None;
                                let start = vm.heap.closures.len().saturating_sub(256);
                                for cl in &vm.heap.closures[start..] {
                                    if cl.chunk_idx as usize != chunk_idx
                                        || uv_idx >= cl.upvalues.len()
                                    {
                                        continue;
                                    }
                                    let uv_id = cl.upvalues[uv_idx] as usize;
                                    let Some(uv_val) = vm.heap.upvalues.get(uv_id).and_then(|u| {
                                        match u {
                                            UpvalueState::Closed(v) => Some(*v),
                                            UpvalueState::Open(sl) => vm.regs.get(*sl).copied(),
                                        }
                                    }) else {
                                        found = None;
                                        break;
                                    };
                                    let Some(dc) = pic::extract_direct_jit_closure(vm, uv_val)
                                    else {
                                        found = None;
                                        break;
                                    };
                                    match found {
                                        None => found = Some(dc.callee_chunk_idx),
                                        Some(p) if p == dc.callee_chunk_idx => {}
                                        Some(_) => {
                                            found = None;
                                            break;
                                        }
                                    }
                                }
                                if let Some(c) = found {
                                    cand_chunks.push(c);
                                }
                                break;
                            }
                            _ => break,
                        }
                    }
                }
            }
            if cand_chunks.is_empty() {
                continue;
            }
            let mut targets = Vec::with_capacity(cand_chunks.len());
            for cidx in cand_chunks {
                if caller_inline_budget == 0 {
                    break;
                }
                if let Some(bplan) = inline_method::analyze_boxed_inline_plan(
                    vm,
                    cidx,
                    None,
                    false,
                    argc,
                    0,
                    &[chunk_idx],
                    0,
                ) {
                    if bplan.total_ops <= caller_inline_budget {
                        caller_inline_budget -= bplan.total_ops;
                        targets.push(BoxedCallInlineTarget {
                            expected_chunk_idx: cidx,
                            plan: bplan,
                        });
                    }
                }
            }
            if !targets.is_empty() {
                boxed_call_inlines.insert(call_pc, targets);
            }
        }
    }

    // Also upgrade `guarded_calls` `DirectJitClosure` sites to `boxed_call_inlines` when the
    // callee is small enough for `BoxedInlinePlan` (e.g. `GetGlobal` helper returning a literal!).
    if self_bits_opt.is_none() && caller_inline_budget > 0 {
        let mut upgrade_pcs: Vec<(usize, usize)> = guarded_calls
            .iter()
            .filter_map(|(&cpc, t)| {
                if chunk.code[cpc].op == Op::Call {
                    if let intrinsics::CalleeGuardedTarget::DirectJitClosure {
                        callee_chunk_idx,
                        ..
                    } = t
                    {
                        return Some((cpc, *callee_chunk_idx));
                    }
                }
                None
            })
            .collect();
        upgrade_pcs.sort_unstable_by_key(|&(cpc, _)| cpc);
        for (cpc, callee_cidx) in upgrade_pcs {
            if caller_inline_budget == 0 {
                break;
            }
            let argc = chunk.code[cpc].flags as usize;
            if let Some(bplan) = inline_method::analyze_boxed_inline_plan(
                vm,
                callee_cidx,
                None,
                false,
                argc,
                0,
                &[chunk_idx],
                0,
            ) {
                if bplan.total_ops <= caller_inline_budget {
                    caller_inline_budget -= bplan.total_ops;
                    boxed_call_inlines.insert(
                        cpc,
                        vec![BoxedCallInlineTarget {
                            expected_chunk_idx: callee_cidx,
                            plan: bplan,
                        }],
                    );
                }
            }
        }
    }

    // Collect monomorphic inlined call return-literal keys for Bonus Return-Literal SROA!
    let mut inlined_ret_literals: FxHashMap<usize, Vec<kodra_ast::Atom>> = FxHashMap::default();
    for (&cpc, site) in &boxed_fused_calls {
        if let BoxedFusedCallKind::Proto { targets } = &site.kind {
            if targets.len() == 1 {
                if let BoxedMethodTarget::BoxedInlined { plan, .. } = &targets[0].1 {
                    if let Some(ref keys) = plan.ret_literal_keys {
                        inlined_ret_literals.insert(cpc, keys.clone());
                    }
                }
            }
        }
    }
    for (&cpc, targets) in &poly_feedback_calls {
        if targets.len() == 1 {
            if let PolyFeedbackCallTarget::BoxedInlined { plan, .. } = &targets[0] {
                if let Some(ref keys) = plan.ret_literal_keys {
                    inlined_ret_literals.insert(cpc, keys.clone());
                }
            }
        }
    }
    for (&cpc, targets) in &boxed_call_inlines {
        if targets.len() == 1 {
            if let Some(ref keys) = targets[0].plan.ret_literal_keys {
                inlined_ret_literals.insert(cpc, keys.clone());
            }
        }
    }

    if chunk
        .code
        .iter()
        .any(|ins| matches!(ins.op, Op::Call | Op::CallThis | Op::Construct))
    {
        needs_indirect_jit_sig = true;
    }

    let jit_fn_sig_ref = if needs_indirect_jit_sig {
        let mut jsig = module.make_signature();
        jsig.params.push(AbiParam::new(ptr_ty));
        jsig.params.push(AbiParam::new(types::I64));
        jsig.params.push(AbiParam::new(ptr_ty));
        jsig.params.push(AbiParam::new(types::I32));
        jsig.returns.push(AbiParam::new(types::I64));
        Some(ctx.func.import_signature(jsig))
    } else {
        None
    };

    // Pre-scan hot repeated `(reg, shape_id)` pairs, general object regs, arrays, and TypedArrays
    let (reg_ta_hints, reg_arr_hints, reg_plain_hints) = infer_reg_container_hints(vm, chunk);
    let max_regs = chunk.max_regs as usize;
    let mut captured_locals = vec![false; max_regs];
    let mut has_captured_locals = false;
    for ins in &chunk.code {
        if ins.op == Op::CreateClosure {
            let target = ins.get_u32() as usize;
            for uv in &vm.program.chunks[target].upvalues {
                if uv.is_local && (uv.index as usize) < max_regs {
                    captured_locals[uv.index as usize] = true;
                    has_captured_locals = true;
                }
            }
        }
    }
    // Collect catch-only `Op::PushHandler` sites (`1..=N`) for native JIT `try/catch` dispatch.
    let mut try_handlers: Vec<(u16, u16)> = Vec::new();
    let mut push_handler_id_by_pc: FxHashMap<usize, u32> = FxHashMap::default();
    for (pc, &ins) in chunk.code.iter().enumerate() {
        if ins.op == Op::PushHandler {
            let hid = (try_handlers.len() + 1) as u32;
            try_handlers.push((ins.dst, ins.a));
            push_handler_id_by_pc.insert(pc, hid);
        }
    }
    let has_try_handlers = !try_handlers.is_empty();

    let mut has_load_this = vec![false; max_regs];
    let mut other_reg_write = vec![false; max_regs];
    for r in 0..param_count.min(max_regs) {
        other_reg_write[r] = true;
    }
    if chunk.has_rest_param && param_count < max_regs {
        other_reg_write[param_count] = true;
    }
    for (r, &is_cap) in captured_locals.iter().enumerate() {
        if is_cap {
            other_reg_write[r] = true;
        }
    }
    let mut wbuf_scan: Vec<u16> = Vec::new();
    for &ins in &chunk.code {
        if ins.op == Op::LoadThis {
            if (ins.dst as usize) < max_regs {
                has_load_this[ins.dst as usize] = true;
            }
        } else if ins.op == Op::PushHandler {
            if (ins.dst as usize) < max_regs {
                other_reg_write[ins.dst as usize] = true;
            }
        } else {
            wbuf_scan.clear();
            collect_instr_written_regs(ins, &mut wbuf_scan);
            for &r in &wbuf_scan {
                if (r as usize) < max_regs {
                    other_reg_write[r as usize] = true;
                }
            }
        }
    }
    let this_only_regs: Vec<bool> = (0..max_regs)
        .map(|r| has_load_this[r] && !other_reg_write[r])
        .collect();

    let osr_pc_opt = match entry_mode {
        BoxedEntryMode::Osr { osr_pc, .. } => Some(osr_pc),
        _ => None,
    };
    let mut osr_entries: Vec<usize> = Vec::new();
    if let BoxedEntryMode::Osr { osr_pc, .. } = entry_mode {
        osr_entries.push(osr_pc);
        if !has_captured_locals && !has_try_handlers {
            for (pc, &ins) in chunk.code.iter().enumerate() {
                let back_tgt = match ins.op {
                    Op::Jump
                    | Op::JumpIfFalse
                    | Op::JumpIfTrue
                    | Op::JumpIfNullish
                    | Op::JumpIfNotNullish => {
                        let t = ins.get_u32() as usize;
                        (t <= pc).then_some(t)
                    }
                    Op::LtJumpFalse
                    | Op::LteJumpFalse
                    | Op::GtJumpFalse
                    | Op::GteJumpFalse
                    | Op::StrictEqJumpFalse
                    | Op::StrictNeqJumpFalse => {
                        let t = ins.b as usize;
                        (t <= pc).then_some(t)
                    }
                    _ => None,
                };
                if let Some(t) = back_tgt {
                    if t != 0 && leaders_pre.contains(&t) && !osr_entries.contains(&t) {
                        osr_entries.push(t);
                    }
                }
            }
            osr_entries.sort_unstable();
        }
    }

    // Wave 6B: Escape Analysis & Scalar Replacement of Aggregates (SROA)
    let sroa_plan = escape::analyze_sroa(
        vm,
        chunk,
        &prop_ics,
        &captured_locals,
        &osr_entries,
        &inlined_ret_literals,
    );

    // Compute exact `non_mutating_calls` AFTER all inliners + SROA so pure inlined methods/
    // closures (including SROA'd return-literal calls!) keep `objs_ptr` & `shape_cache` live!
    let mut non_mutating_calls: FxHashSet<usize> = FxHashSet::default();
    for &cpc in inlined_closures.keys() {
        non_mutating_calls.insert(cpc);
    }
    let mut has_any_dv_call = false;
    let mut any_boxed_inline_uses_upvalues = false;
    for (&cpc, site) in &boxed_fused_calls {
        match &site.kind {
            BoxedFusedCallKind::Proto { targets } => {
                let sroa_active = sroa_plan.call_ret_by_pc.contains_key(&cpc);
                if targets.iter().all(|(_, t)| match t {
                    BoxedMethodTarget::Inlined(_) => true,
                    BoxedMethodTarget::Builtin(kb) => !kb.allocates_objects(),
                    BoxedMethodTarget::BoxedInlined { plan, .. } => {
                        plan.is_vm_non_mutating(sroa_active)
                    }
                    BoxedMethodTarget::DirectJit { .. } => false,
                }) {
                    non_mutating_calls.insert(cpc);
                }
                for (_, t) in targets {
                    match t {
                        BoxedMethodTarget::Builtin(
                            intrinsics::KnownBuiltin::DataViewGet(_)
                                | intrinsics::KnownBuiltin::DataViewSet(_),
                        ) => {
                            has_any_dv_call = true;
                        }
                        BoxedMethodTarget::BoxedInlined { plan, .. } if plan.uses_upvalues => {
                            any_boxed_inline_uses_upvalues = true;
                        }
                        _ => {}
                    }
                }
            }
            BoxedFusedCallKind::OwnBuiltin { builtin, .. } => {
                if !builtin.allocates_objects() {
                    non_mutating_calls.insert(cpc);
                }
            }
            BoxedFusedCallKind::StringProto { .. } => {
                non_mutating_calls.insert(cpc);
            }
        }
    }
    for (&cpc, target) in &guarded_calls {
        if boxed_call_inlines.contains_key(&cpc) {
            continue;
        }
        match target {
            intrinsics::CalleeGuardedTarget::Builtin { builtin, .. } => {
                if !builtin.allocates_objects() {
                    non_mutating_calls.insert(cpc);
                }
                if matches!(
                    builtin,
                    intrinsics::KnownBuiltin::DataViewGet(_)
                        | intrinsics::KnownBuiltin::DataViewSet(_)
                ) {
                    has_any_dv_call = true;
                }
            }
            intrinsics::CalleeGuardedTarget::InlinedMethod { .. } => {
                non_mutating_calls.insert(cpc);
            }
            intrinsics::CalleeGuardedTarget::DirectJitClosure { .. } => {}
        }
    }
    for (&cpc, targets) in &poly_feedback_calls {
        let sroa_active = sroa_plan.call_ret_by_pc.contains_key(&cpc);
        if targets.iter().all(|t| match t {
            PolyFeedbackCallTarget::Inlined { .. } => true,
            PolyFeedbackCallTarget::BoxedInlined { plan, .. } => {
                plan.is_vm_non_mutating(sroa_active)
            }
            PolyFeedbackCallTarget::DirectJit { .. } => false,
        }) {
            non_mutating_calls.insert(cpc);
        }
        for t in targets {
            if let PolyFeedbackCallTarget::BoxedInlined { plan, .. } = t {
                if plan.uses_upvalues {
                    any_boxed_inline_uses_upvalues = true;
                }
            }
        }
    }
    for (&cpc, targets) in &boxed_call_inlines {
        let sroa_active = sroa_plan.call_ret_by_pc.contains_key(&cpc);
        if targets
            .iter()
            .all(|t| t.plan.is_vm_non_mutating(sroa_active))
        {
            non_mutating_calls.insert(cpc);
        }
        for t in targets {
            if t.plan.uses_upvalues {
                any_boxed_inline_uses_upvalues = true;
            }
        }
    }

    let mut shape_counts: FxHashMap<(u16, u32), usize> = FxHashMap::default();
    let mut prop_val_counts: FxHashMap<(u16, u32, u16), usize> = FxHashMap::default();
    let mut reg_obj_counts: FxHashMap<u16, usize> = FxHashMap::default();
    let mut reg_obj_has_poly: FxHashSet<u16> = FxHashSet::default();
    let mut arr_counts: FxHashMap<u16, usize> = FxHashMap::default();
    let mut ta_counts: FxHashMap<u16, usize> = FxHashMap::default();
    for (pc, ins) in chunk.code.iter().enumerate() {
        match ins.op {
            Op::GetProp
                if !boxed_fused_get_pcs.contains(&pc)
                    && !sroa_plan.get_prop_at.contains_key(&pc) =>
            {
                let ic = prop_ics[ins.b as usize];
                if ic.state == 1 && !pic::has_accessor_on_shape_chain(vm, ic.shape_id, ic.atom) {
                    *shape_counts.entry((ins.a, ic.shape_id)).or_insert(0) += 1;
                    if (ic.slot as usize) < INLINE_SLOTS {
                        *prop_val_counts
                            .entry((ins.a, ic.shape_id, ic.slot))
                            .or_insert(0) += 1;
                    }
                    *reg_obj_counts.entry(ins.a).or_insert(0) += 1;
                } else if matches!(ic.state, 0 | 3 | 4 | 5 | 255) {
                    *reg_obj_counts.entry(ins.a).or_insert(0) += if ic.state == 0 { 1 } else { 2 };
                    reg_obj_has_poly.insert(ins.a);
                }
            }
            Op::SetProp if !sroa_plan.set_prop_at.contains_key(&pc) => {
                let ic = prop_ics[ins.b as usize];
                if ic.state == 1
                    && pic::validate_set_prop_overwrite_for_inline(vm, ic.shape_id, ic.slot, ic.atom)
                {
                    *shape_counts.entry((ins.dst, ic.shape_id)).or_insert(0) += 1;
                } else if ic.state == 2
                    && pic::validate_set_prop_transition_for_inline(
                        vm,
                        ic.shape_id,
                        ic.target_shape_id,
                        ic.slot,
                        ic.atom,
                    )
                {
                    *shape_counts.entry((ins.dst, ic.shape_id)).or_insert(0) += 1;
                    *shape_counts
                        .entry((ins.dst, ic.target_shape_id))
                        .or_insert(0) += 1;
                } else if ic.state == 4 {
                    *reg_obj_counts.entry(ins.dst).or_insert(0) += 2;
                    reg_obj_has_poly.insert(ins.dst);
                }
            }
            Op::CallThis
                if matches!(
                    boxed_fused_calls.get(&pc),
                    Some(BoxedFusedCallSite {
                        kind: BoxedFusedCallKind::Proto { .. },
                        ..
                    })
                ) =>
            {
                *reg_obj_counts.entry(ins.b).or_insert(0) += 2;
                reg_obj_has_poly.insert(ins.b);
            }
            Op::GetElem => {
                let r = ins.a;
                let is_ta_only = reg_ta_hints.get(r as usize).copied().flatten().is_some();
                let is_arr_only = reg_arr_hints.get(r as usize).copied().unwrap_or(false);
                let is_plain_only = reg_plain_hints.get(r as usize).copied().unwrap_or(false);
                if !is_ta_only && !is_plain_only {
                    *arr_counts.entry(r).or_insert(0) += 1;
                }
                if !is_arr_only && !is_plain_only {
                    *ta_counts.entry(r).or_insert(0) += 1;
                }
            }
            Op::SetElem => {
                let r = ins.dst;
                let is_ta_only = reg_ta_hints.get(r as usize).copied().flatten().is_some();
                let is_arr_only = reg_arr_hints.get(r as usize).copied().unwrap_or(false);
                let is_plain_only = reg_plain_hints.get(r as usize).copied().unwrap_or(false);
                if !is_ta_only && !is_plain_only {
                    *arr_counts.entry(r).or_insert(0) += 1;
                }
                if !is_arr_only && !is_plain_only {
                    *ta_counts.entry(r).or_insert(0) += 1;
                }
            }
            Op::GetLength => {
                let r = ins.a;
                let is_arr_only = reg_arr_hints.get(r as usize).copied().unwrap_or(false);
                let is_plain_only = reg_plain_hints.get(r as usize).copied().unwrap_or(false);
                if !is_arr_only && !is_plain_only {
                    *ta_counts.entry(r).or_insert(0) += 1;
                }
            }
            _ => {}
        }
    }
    for ins in &chunk.code {
        if ins.op == Op::Move && reg_obj_counts.contains_key(&ins.dst) {
            *reg_obj_counts.entry(ins.a).or_insert(0) += 1;
        }
    }
    let mut hot_shapes: Vec<((u16, u32), usize)> = if pure_entry_guard.is_some() {
        Vec::new()
    } else {
        let mut v: Vec<((u16, u32), usize)> = shape_counts
            .into_iter()
            .filter(|&(_, cnt)| cnt >= 2)
            .collect();
        v.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        v.truncate(8);
        v
    };
    let _ = &mut hot_shapes;

    let mut hot_prop_vals: Vec<((u16, u32, u16), usize)> = prop_val_counts
        .into_iter()
        .filter(|&((r, sid, _), cnt)| {
            cnt >= 2 && hot_shapes.iter().any(|&((hr, hsid), _)| hr == r && hsid == sid)
        })
        .collect();
    hot_prop_vals.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    hot_prop_vals.truncate(8);

    let mut hot_reg_objs: Vec<(u16, usize)> = reg_obj_counts
        .into_iter()
        .filter(|&(r, cnt)| cnt >= 3 && reg_obj_has_poly.contains(&r))
        .collect();
    hot_reg_objs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    hot_reg_objs.truncate(8);

    let mut hot_arrs: Vec<(u16, usize)> = arr_counts.into_iter().collect();
    hot_arrs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    hot_arrs.truncate(3);

    let mut hot_tas: Vec<(u16, usize)> = ta_counts.into_iter().collect();
    hot_tas.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    hot_tas.truncate(3);

    let has_overflow_ic = prop_ics.iter().any(|ic| {
        (matches!(ic.state, 1 | 3) && (ic.slot as usize) >= INLINE_SLOTS)
            || (ic.state == 4
                && ic.entries[..(ic.pic_len as usize).min(ic.entries.len())]
                    .iter()
                    .any(|e| (e.slot as usize) >= INLINE_SLOTS))
    }) || boxed_fused_calls.values().any(|s| match &s.kind {
        BoxedFusedCallKind::Proto { targets } => targets.iter().any(|(_, t)| {
            matches!(
                t,
                BoxedMethodTarget::Inlined(_) | BoxedMethodTarget::BoxedInlined { .. }
            )
        }),
        BoxedFusedCallKind::OwnBuiltin { slot, .. } => (*slot as usize) >= INLINE_SLOTS,
        BoxedFusedCallKind::StringProto { .. } => false,
    }) || guarded_calls
        .values()
        .any(|t| matches!(t, intrinsics::CalleeGuardedTarget::InlinedMethod { .. }))
        || poly_feedback_calls.values().any(|ts| {
            ts.iter().any(|t| {
                matches!(
                    t,
                    PolyFeedbackCallTarget::Inlined { .. }
                        | PolyFeedbackCallTarget::BoxedInlined { .. }
                )
            })
        })
        || !boxed_call_inlines.is_empty();

    let chunk_may_alloc = chunk.code.iter().enumerate().any(|(pc, ins)| match ins.op {
        Op::NewObjectLiteral => !sroa_plan.alloc_by_pc.contains_key(&pc),
        Op::Call | Op::CallThis => !non_mutating_calls.contains(&pc),
        Op::NewObject
        | Op::NewArray
        | Op::ArrayPush
        | Op::ArraySpread
        | Op::ObjectSpread
        | Op::ConcatStr
        | Op::CreateClosure
        | Op::CreateClass
        | Op::DefineMethod
        | Op::DefineComputedProp
        | Op::CallSpread
        | Op::Construct
        | Op::ConstructSpread
        | Op::IterInit
        | Op::IterNext
        | Op::ForInKeys
        | Op::Add => true,
        _ => false,
    });
    let enable_gc_safepoint = !has_captured_locals
        && !has_try_handlers
        && chunk_may_alloc
        && !matches!(entry_mode, BoxedEntryMode::FastSelf { .. });
    let verified_info = compute_verified_prop_info(
        vm,
        chunk,
        &prop_ics,
        &boxed_fused_get_pcs,
        &boxed_fused_calls,
        &hot_shapes,
        &hot_reg_objs,
        &hot_prop_vals,
        &non_mutating_calls,
        &this_only_regs,
        &reg_arr_hints,
        &reg_ta_hints,
        &osr_entries,
    );
    let verified_shapes_at_pc = verified_info.verified_shapes;
    let verified_writable_at_pc = verified_info.verified_writable;
    let verified_reg_objs_at_pc = verified_info.verified_reg_objs;
    // Prune write-only `hot_prop_vals` entries never read by any dominated `GetProp`,
    // eliminating dead SSA variables and PHI webs in Cranelift's register allocator.
    let used_pv_mask: u8 = verified_info
        .verified_prop_vals
        .iter()
        .copied()
        .fold(0u8, |a, b| a | b);
    let mut remapped_hot_prop_vals = Vec::with_capacity(hot_prop_vals.len());
    let mut old_to_new_pv: [Option<u8>; 8] = [None; 8];
    for (old_i, entry) in hot_prop_vals.into_iter().enumerate() {
        if (used_pv_mask & (1u8 << old_i)) != 0 {
            old_to_new_pv[old_i] = Some(remapped_hot_prop_vals.len() as u8);
            remapped_hot_prop_vals.push(entry);
        }
    }
    let hot_prop_vals = remapped_hot_prop_vals;
    let verified_prop_vals_at_pc: Vec<u8> = if used_pv_mask == 0 {
        vec![0u8; chunk.code.len()]
    } else {
        verified_info
            .verified_prop_vals
            .into_iter()
            .map(|m| {
                let mut nm = 0u8;
                for (old_i, new_opt) in old_to_new_pv.iter().enumerate() {
                    if (m & (1u8 << old_i)) != 0 {
                        if let Some(new_i) = *new_opt {
                            nm |= 1u8 << new_i;
                        }
                    }
                }
                nm
            })
            .collect()
    };

    {
        let mut b = FunctionBuilder::new(&mut ctx.func, builder_ctx);
        let leaders = collect_block_leaders(chunk);
        let f64_ta_loops = typed_array::detect_counted_f64_ta_loops(
            chunk,
            &leaders,
            &reg_ta_hints,
            &captured_locals,
            osr_pc_opt,
        );
        let mut f64_loop_by_hdr: FxHashMap<usize, usize> = FxHashMap::default();
        for (li, lp) in f64_ta_loops.iter().enumerate() {
            f64_loop_by_hdr.insert(lp.hdr_pc, li);
        }
        let mut f64_boxed_hdrs: FxHashMap<usize, Block> = FxHashMap::default();

        let entry_block = b.create_block();
        b.append_block_params_for_function_params(entry_block);
        let mut pc_blocks: FxHashMap<usize, Block> = FxHashMap::default();
        for &pc in &leaders {
            if pc < chunk.code.len() {
                pc_blocks.insert(pc, b.create_block());
            }
        }
        for plan in chained_replace_all3.values() {
            if plan.end_pc + 1 < chunk.code.len() {
                pc_blocks
                    .entry(plan.end_pc + 1)
                    .or_insert_with(|| b.create_block());
            }
        }
        for plan in fused_fmr.values() {
            if plan.end_pc + 1 < chunk.code.len() {
                pc_blocks
                    .entry(plan.end_pc + 1)
                    .or_insert_with(|| b.create_block());
            }
        }
        for &pc in str_len_gt0.keys() {
            if pc + 3 < chunk.code.len() {
                pc_blocks
                    .entry(pc + 3)
                    .or_insert_with(|| b.create_block());
            }
        }
        let exc_block = b.create_block();
        b.set_cold_block(exc_block);

        let mut max_buf_vals = 8usize;
        for ins in &chunk.code {
            match ins.op {
                Op::Call | Op::CallThis | Op::Construct | Op::NewObjectLiteral => {
                    max_buf_vals = max_buf_vals.max(ins.flags as usize);
                }
                Op::NewArray | Op::ConcatStr => {
                    max_buf_vals = max_buf_vals.max(ins.b as usize);
                }
                _ => {}
            }
        }
        let scratch_slot = b.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            (max_buf_vals * 8) as u32,
            3,
        ));
        let ta_view_slot = b.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            std::mem::size_of::<typed_array::JitTaView>() as u32,
            3,
        ));
        let dv_view_slot = b.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            std::mem::size_of::<typed_array::JitDvView>() as u32,
            3,
        ));
        let iter_done_slot = b.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            8,
            3,
        ));
        let dv_cache_slot = if has_any_dv_call {
            Some(b.create_sized_stack_slot(StackSlotData::new(
                StackSlotKind::ExplicitSlot,
                24,
                3,
            )))
        } else {
            None
        };

        // Step 4A: stack slots for locals captured by nested `CreateClosure` instructions
        let uv_cells_slot = if has_captured_locals {
            Some(b.create_sized_stack_slot(StackSlotData::new(
                StackSlotKind::ExplicitSlot,
                (max_regs * 4).max(4) as u32,
                2,
            )))
        } else {
            None
        };
        let uv_vals_slot = if has_captured_locals {
            Some(b.create_sized_stack_slot(StackSlotData::new(
                StackSlotKind::ExplicitSlot,
                (max_regs * 8).max(8) as u32,
                3,
            )))
        } else {
            None
        };
        let handler_stack_slot = if has_try_handlers {
            Some(b.create_sized_stack_slot(StackSlotData::new(
                StackSlotKind::ExplicitSlot,
                (MAX_JIT_TRY_HANDLERS * 4) as u32,
                2,
            )))
        } else {
            None
        };
        let self_max_depth = max_jit_depth_for_boxed_chunk(chunk);

        // Entry block
        b.switch_to_block(entry_block);
        let (vm_ptr, this_val, osr_ctx): (ClVal, ClVal, Option<(ClVal, ClVal, ClVal)>) =
            match entry_mode {
                BoxedEntryMode::Osr { has_this, .. } => {
                    let vm_p = b.block_params(entry_block)[0];
                    let regs_p = b.block_params(entry_block)[1];
                    let entry_pc_p = b.block_params(entry_block)[2];
                    let is_zero = b.ins().icmp_imm_s(IntCC::Equal, entry_pc_p, 0);
                    let mut is_any_osr =
                        b.ins()
                            .icmp_imm_s(IntCC::Equal, entry_pc_p, osr_entries[0] as i64);
                    for &epc in &osr_entries[1..] {
                        let m = b.ins().icmp_imm_s(IntCC::Equal, entry_pc_p, epc as i64);
                        is_any_osr = b.ins().bor(is_any_osr, m);
                    }
                    let valid = b.ins().bor(is_any_osr, is_zero);
                    let init_blk = b.create_block();
                    let bail_osr_blk = b.create_block();
                    b.set_cold_block(bail_osr_blk);
                    b.ins().brif(valid, init_blk, &[], bail_osr_blk, &[]);

                    b.switch_to_block(bail_osr_blk);
                    let bail_c = b.ins().iconst(types::I64, JIT_BAILOUT_BITS as i64);
                    b.ins().return_(&[bail_c]);

                    b.switch_to_block(init_blk);
                    let tv = if has_this {
                        b.ins()
                            .load(types::I64, mem_trusted, regs_p, (max_regs * 8) as i32)
                    } else {
                        b.ins().iconst(types::I64, Value::UNDEFINED.bits() as i64)
                    };
                    (vm_p, tv, Some((regs_p, entry_pc_p, is_zero)))
                }
                BoxedEntryMode::FastSelf { has_this: false, .. }
                | BoxedEntryMode::DirectReg1 { .. }
                | BoxedEntryMode::DirectReg2 { .. } => {
                    let vm_p = b.block_params(entry_block)[0];
                    let tv = b.ins().iconst(types::I64, Value::UNDEFINED.bits() as i64);
                    (vm_p, tv, None)
                }
                BoxedEntryMode::FastSelf { has_this: true, .. }
                | BoxedEntryMode::JitFnDirect { .. } => (
                    b.block_params(entry_block)[0],
                    b.block_params(entry_block)[1],
                    None,
                ),
            };
        let undef_c = b.ins().iconst(types::I64, Value::UNDEFINED.bits() as i64);
        let zero_ptr = b.ins().iconst(ptr_ty, 0);
        let zero_i32 = b.ins().iconst(types::I32, 0);
        let zero_i64 = b.ins().iconst(types::I64, 0);

        let handler_sp_var: Option<Variable> = if has_try_handlers {
            let v = b.declare_var(types::I32);
            b.def_var(v, zero_i32);
            Some(v)
        } else {
            None
        };

        let objs_ptr_var = b.declare_var(ptr_ty);
        let init_objs_ptr = b.ins().load(ptr_ty, mem_trusted, vm_ptr, 0);
        b.def_var(objs_ptr_var, init_objs_ptr);
        // Only hoist `int_word_ptr` in the prologue when the chunk has loop backedges;
        // loopless functions (especially FastSelf recursive trees like `14_tree_ast_eval`)
        // load `int_word_ptr` strictly on demand / inside cold poll blocks to avoid extra
        // prologue loads and callee-saved register spills across recursive calls!
        let has_backedge_jump = chunk.code.iter().enumerate().any(|(pc, ins)| match ins.op {
            Op::Jump
            | Op::JumpIfFalse
            | Op::JumpIfTrue
            | Op::JumpIfNullish
            | Op::JumpIfNotNullish => (ins.get_u32() as usize) <= pc,
            Op::LtJumpFalse
            | Op::LteJumpFalse
            | Op::GtJumpFalse
            | Op::GteJumpFalse
            | Op::StrictEqJumpFalse
            | Op::StrictNeqJumpFalse => (ins.b as usize) <= pc,
            _ => false,
        });
        let eager_int_word_ptr: Option<ClVal> = if has_backedge_jump {
            Some(
                b.ins()
                    .load(ptr_ty, mem_trusted, vm_ptr, VM_INTERRUPT_WORD_PTR_OFFSET),
            )
        } else {
            None
        };
        let load_int_word_ptr = |b: &mut FunctionBuilder| -> ClVal {
            eager_int_word_ptr.unwrap_or_else(|| {
                b.ins()
                    .load(ptr_ty, mem_trusted, vm_ptr, VM_INTERRUPT_WORD_PTR_OFFSET)
            })
        };
        let ov_hdrs_ptr_var: Option<Variable> = if has_overflow_ic {
            let v = b.declare_var(ptr_ty);
            let init_ov_hdrs_ptr = b.ins().load(ptr_ty, mem_trusted, vm_ptr, 48);
            b.def_var(v, init_ov_hdrs_ptr);
            Some(v)
        } else {
            None
        };

        // Step 4B: preload own closure upvalue byte offsets (`uv_id * 16`) & cached `upvalues_ptr`
        let has_own_upvalues = !chunk.upvalues.is_empty();
        let has_upvalue_ops = has_own_upvalues
            || has_captured_locals
            || !inlined_closures.is_empty()
            || any_boxed_inline_uses_upvalues;
        let upvalues_ptr_var: Option<Variable> = if has_upvalue_ops {
            let v = b.declare_var(ptr_ty);
            let init_uvp = b.ins().load(ptr_ty, mem_trusted, vm_ptr, VM_UPVALUES_PTR_OFFSET);
            b.def_var(v, init_uvp);
            Some(v)
        } else {
            None
        };
        let closure_uv_ptr_val: Option<ClVal> = if has_own_upvalues {
            Some(b.ins().load(ptr_ty, mem_trusted, vm_ptr, VM_JIT_CLOSURE_UV_PTR_OFFSET))
        } else {
            None
        };
        let mut preloaded_uv_offs: Vec<ClVal> = Vec::new();
        if let Some(cuv_ptr) = closure_uv_ptr_val {
            let preload_n = chunk.upvalues.len().min(16);
            preloaded_uv_offs.reserve(preload_n);
            for i in 0..preload_n {
                let uv_id = b.ins().load(types::I32, mem_trusted, cuv_ptr, (i * 4) as i32);
                let uv_id_p = b.ins().uextend(ptr_ty, uv_id);
                let uv_off = b.ins().ishl_imm_u(uv_id_p, 4);
                preloaded_uv_offs.push(uv_off);
            }
        }

        // Pre-intern distinct `Constant::Str` literals used inside loops ONCE at entry
        // (up to 16 literals). Skip entry preloading for loop-free callbacks so fused string
        // intrinsics (`replaceAll3`, `startsWith(const)`, `val === const`) incur ZERO `load_str_const` calls!
        let mut str_const_vars: FxHashMap<u32, Variable> = FxHashMap::default();
        if has_backedge_jump {
            for ins in &chunk.code {
                if ins.op == Op::LoadConst {
                    let ci = ins.get_u32();
                    if matches!(
                        chunk.consts.get(ci as usize),
                        Some(kodra_bytecode::Constant::Str(_))
                    ) && !str_const_vars.contains_key(&ci)
                        && str_const_vars.len() < 16
                    {
                        let ch_c = b.ins().iconst(types::I32, chunk_idx as i64);
                        let ci_c = b.ins().iconst(types::I32, ci as i64);
                        let call = b.ins().call(h.load_str_const, &[vm_ptr, ch_c, ci_c]);
                        let sv = b.inst_results(call)[0];
                        let var = b.declare_var(types::I64);
                        b.def_var(var, sv);
                        str_const_vars.insert(ci, var);
                    }
                }
            }
        }

        // For loop-free chunks, defer `LoadConst Str` directly into immediately following
        // `StringProto(StartsWith|EndsWith)` or `StrictEq|StrictNeq` so `chunk.consts` is
        // compared in-place with ZERO `alloc_str`/`str_l1` calls!
        let mut deferred_str_load_pcs: FxHashSet<usize> = FxHashSet::default();
        let mut deferred_str_call_ci: FxHashMap<usize, u32> = FxHashMap::default();
        let mut deferred_str_eq_ci: FxHashMap<usize, (u16, u32)> = FxHashMap::default();
        if !has_backedge_jump {
            for pc in 0..chunk.code.len().saturating_sub(1) {
                let i0 = chunk.code[pc];
                if i0.op != Op::LoadConst || leaders.contains(&(pc + 1)) {
                    continue;
                }
                let ci = i0.get_u32();
                if !matches!(
                    chunk.consts.get(ci as usize),
                    Some(kodra_bytecode::Constant::Str(_))
                ) {
                    continue;
                }
                let i1 = chunk.code[pc + 1];
                let reg = i0.dst;
                if i1.op == Op::CallThis
                    && i1.flags == 1
                    && i1.b.wrapping_add(1) == reg
                    && matches!(
                        boxed_fused_calls.get(&(pc + 1)),
                        Some(BoxedFusedCallSite {
                            kind: BoxedFusedCallKind::StringProto {
                                builtin: intrinsics::KnownBuiltin::StrStartsWith
                                    | intrinsics::KnownBuiltin::StrEndsWith,
                            },
                            ..
                        })
                    )
                    && (reg == i1.dst || pic::is_reg_dead_after(chunk, pc + 1, reg))
                {
                    deferred_str_load_pcs.insert(pc);
                    deferred_str_call_ci.insert(pc + 1, ci);
                } else if matches!(i1.op, Op::StrictEq | Op::StrictNeq)
                    && (i1.a == reg || i1.b == reg)
                    && i1.a != i1.b
                    && (reg == i1.dst || pic::is_reg_dead_after(chunk, pc + 1, reg))
                {
                    let other = if i1.a == reg { i1.b } else { i1.a };
                    deferred_str_load_pcs.insert(pc);
                    deferred_str_eq_ci.insert(pc + 1, (other, ci));
                }
            }
        }

        let mut reg_vars = Vec::with_capacity(chunk.max_regs as usize);
        for _ in 0..chunk.max_regs {
            let var = b.declare_var(types::I64);
            b.def_var(var, undef_c);
            reg_vars.push(var);
        }

        // Wave 2B: Zero-alloc stack Array `for (let x of arr)` state `(fast_arr_bits, fast_idx)`
        // per eligible sync `Op::IterInit` register (`fast_arr_bits == 0` => heap iterator in `reg_vars[r]`).
        let stack_iter_regs = analyze_stack_array_iters(chunk, &captured_locals);
        let iter_close_clean = !stack_iter_regs.is_empty() && array_iter_close_clean_at_compile_time(vm);
        let mut stack_iter_vars: FxHashMap<u16, (Variable, Variable)> = FxHashMap::default();
        for &r in &stack_iter_regs {
            let arr_v = b.declare_var(types::I64);
            let idx_v = b.declare_var(types::I64);
            b.def_var(arr_v, zero_i64);
            b.def_var(idx_v, zero_i64);
            stack_iter_vars.insert(r, (arr_v, idx_v));
        }

        // Wave 6B SROA: scalar SSA variables per non-escaping virtual object literal (+ optional
        // `fallback_obj_var` initialized to `Value::EMPTY` for monomorphic inlined call returns).
        let empty_val_c = b.ins().iconst(types::I64, Value::EMPTY.bits() as i64);
        let mut sroa_field_vars: Vec<Vec<Variable>> = Vec::with_capacity(sroa_plan.sites.len());
        let mut sroa_fallback_vars: Vec<Option<Variable>> =
            Vec::with_capacity(sroa_plan.sites.len());
        for site in &sroa_plan.sites {
            let mut fvs = Vec::with_capacity(site.keys.len());
            for _ in 0..site.keys.len() {
                let fv = b.declare_var(types::I64);
                b.def_var(fv, undef_c);
                fvs.push(fv);
            }
            sroa_field_vars.push(fvs);
            let fb_var = if site.is_call_return {
                let v = b.declare_var(types::I64);
                b.def_var(v, empty_val_c);
                Some(v)
            } else {
                None
            };
            sroa_fallback_vars.push(fb_var);
        }

        // SSA verified object address cache for repeated monomorphic property reads/writes
        let mut shape_cache: Vec<ShapeCacheEntry> = Vec::with_capacity(hot_shapes.len());
        for &((reg, shape_id), _) in &hot_shapes {
            let var = b.declare_var(ptr_ty);
            b.def_var(var, zero_ptr);
            shape_cache.push(ShapeCacheEntry { reg, shape_id, var });
        }

        // SSA inline property value cache for dominated redundant `GetProp` elimination (CSE).
        // Initialized/invalidated with `Value::EMPTY` (which no valid JS value can ever equal).
        let mut prop_val_cache: Vec<PropValCacheEntry> = Vec::with_capacity(hot_prop_vals.len());
        for &((reg, shape_id, slot), _) in &hot_prop_vals {
            let var = b.declare_var(types::I64);
            b.def_var(var, empty_val_c);
            prop_val_cache.push(PropValCacheEntry {
                reg,
                shape_id,
                slot,
                var,
            });
        }

        // SSA `(obj_addr, obj_shape)` cache for repeated polymorphic/general property reads & calls
        let mut reg_obj_cache: Vec<RegObjCacheEntry> = Vec::with_capacity(hot_reg_objs.len());
        for &(reg, _) in &hot_reg_objs {
            let addr_var = b.declare_var(ptr_ty);
            let shape_var = b.declare_var(types::I32);
            b.def_var(addr_var, zero_ptr);
            b.def_var(shape_var, zero_i32);
            reg_obj_cache.push(RegObjCacheEntry {
                reg,
                addr_var,
                shape_var,
            });
        }

        // SSA dense array `(data_ptr, len)` cache for hot array indexing
        let mut arr_cache: Vec<ArrCacheEntry> = Vec::with_capacity(hot_arrs.len());
        for &(reg, _) in &hot_arrs {
            let data_var = b.declare_var(ptr_ty);
            let len_var = b.declare_var(ptr_ty);
            b.def_var(data_var, zero_ptr);
            b.def_var(len_var, zero_ptr);
            arr_cache.push(ArrCacheEntry {
                reg,
                data_var,
                len_var,
            });
        }

        // SSA TypedArray `(obj_bits, data_ptr, elem_len[, kind])` cache — keyed by `obj_bits` so
        // even global-reloaded TypedArrays (`CRC_TABLE`) stay cached across loop iterations!
        let zero_i64 = b.ins().iconst(types::I64, 0);
        let mut ta_cache: Vec<TaCacheEntry> = Vec::with_capacity(hot_tas.len());
        for &(reg, _) in &hot_tas {
            let hint_kind = reg_ta_hints.get(reg as usize).copied().flatten();
            let obj_var = b.declare_var(types::I64);
            let ptr_var = b.declare_var(ptr_ty);
            let len_var = b.declare_var(ptr_ty);
            b.def_var(obj_var, zero_i64);
            b.def_var(ptr_var, zero_ptr);
            b.def_var(len_var, zero_ptr);
            let kind_var = if hint_kind.is_none() {
                let kv = b.declare_var(types::I32);
                b.def_var(kv, zero_i32);
                Some(kv)
            } else {
                None
            };
            ta_cache.push(TaCacheEntry {
                reg,
                obj_var,
                ptr_var,
                len_var,
                kind_var,
                hint_kind,
            });
        }

        // Initialize shared MRU DataView cache stack slot (`obj_bits = 0` means empty)
        if let Some(dslot) = dv_cache_slot {
            let dbase = b.ins().stack_addr(ptr_ty, dslot, 0);
            b.ins().store(mem_trusted, zero_i64, dbase, 0);
        }

        // Per-site 2-entry negative equality cache (`neq0@0, neq1@8`, init to 0) for `StrictEq*`
        // comparing against a pre-interned constant string. While `jit_depth > 0`, GC never runs
        // and JS strings are immutable, so cached non-equal `Value` bits stay valid for the entire
        // invocation without invalidation (100% sound even for non-interned RegExp strings!).
        let mut str_eq_neg_slots: FxHashMap<usize, StackSlot> = FxHashMap::default();
        if !str_const_vars.is_empty() {
            let mut scan_str_ci: Vec<Option<u32>> = vec![None; max_regs];
            let mut scan_wbuf: Vec<u16> = Vec::new();
            for (pc, &ins) in chunk.code.iter().enumerate() {
                if leaders.contains(&pc) {
                    scan_str_ci.fill(None);
                }
                match ins.op {
                    Op::StrictEq | Op::StrictNeq => {
                        let a_is = scan_str_ci[ins.a as usize].is_some();
                        let b_is = scan_str_ci[ins.b as usize].is_some();
                        if (a_is ^ b_is) && str_eq_neg_slots.len() < 16 {
                            let sl = b.create_sized_stack_slot(StackSlotData::new(
                                StackSlotKind::ExplicitSlot,
                                16,
                                3,
                            ));
                            let sptr = b.ins().stack_addr(ptr_ty, sl, 0);
                            b.ins().store(mem_trusted, zero_i64, sptr, 0);
                            b.ins().store(mem_trusted, zero_i64, sptr, 8);
                            str_eq_neg_slots.insert(pc, sl);
                        }
                    }
                    Op::StrictEqJumpFalse | Op::StrictNeqJumpFalse => {
                        let a_is = scan_str_ci[ins.dst as usize].is_some();
                        let b_is = scan_str_ci[ins.a as usize].is_some();
                        if (a_is ^ b_is) && str_eq_neg_slots.len() < 16 {
                            let sl = b.create_sized_stack_slot(StackSlotData::new(
                                StackSlotKind::ExplicitSlot,
                                16,
                                3,
                            ));
                            let sptr = b.ins().stack_addr(ptr_ty, sl, 0);
                            b.ins().store(mem_trusted, zero_i64, sptr, 0);
                            b.ins().store(mem_trusted, zero_i64, sptr, 8);
                            str_eq_neg_slots.insert(pc, sl);
                        }
                    }
                    _ => {}
                }
                match ins.op {
                    Op::LoadConst => {
                        let ci = ins.get_u32();
                        let dst = ins.dst as usize;
                        if dst < max_regs {
                            scan_str_ci[dst] = if !captured_locals[dst]
                                && str_const_vars.contains_key(&ci)
                            {
                                Some(ci)
                            } else {
                                None
                            };
                        }
                    }
                    Op::Move => {
                        let dst = ins.dst as usize;
                        let src = ins.a as usize;
                        if dst < max_regs && src < max_regs {
                            scan_str_ci[dst] = if !captured_locals[dst] {
                                scan_str_ci[src]
                            } else {
                                None
                            };
                        }
                    }
                    _ => {
                        scan_wbuf.clear();
                        collect_instr_written_regs(ins, &mut scan_wbuf);
                        for &r in &scan_wbuf {
                            if (r as usize) < max_regs {
                                scan_str_ci[r as usize] = None;
                            }
                        }
                    }
                }
            }
        }

        // Initialize captured-local upvalue cell IDs to `u32::MAX` (`-1` = not yet boxed)
        if let Some(cslot) = uv_cells_slot {
            let cptr = b.ins().stack_addr(ptr_ty, cslot, 0);
            let invalid_uv = b.ins().iconst(types::I32, -1i64);
            for (r, &is_cap) in captured_locals.iter().enumerate() {
                if is_cap {
                    b.ins()
                        .store(mem_trusted, invalid_uv, cptr, (r * 4) as i32);
                }
            }
        }

        let mut entry_guarded_addrs: [Option<(u32, ClVal)>; 2] = [None; 2];
        let (fast_self_rem_depth, fast_self_has_this): (Option<ClVal>, bool) = match entry_mode {
            BoxedEntryMode::FastSelf { has_this, .. } => {
                let p_base = 1 + usize::from(has_this);
                for i in 0..param_count {
                    let p = b.block_params(entry_block)[p_base + i];
                    b.def_var(reg_vars[i], p);
                }
                let rem_d = b.block_params(entry_block)[p_base + param_count];
                b.ins().jump(pc_blocks[&0], &[]);
                (Some(rem_d), has_this)
            }
            BoxedEntryMode::DirectReg1 { .. } | BoxedEntryMode::DirectReg2 { .. } => {
                let n_reg_args = if matches!(entry_mode, BoxedEntryMode::DirectReg2 { .. }) {
                    2usize
                } else {
                    1usize
                };
                let mut reg_arg_vals = [undef_c; 2];
                for i in 0..n_reg_args {
                    let p = b.block_params(entry_block)[1 + i];
                    reg_arg_vals[i] = p;
                    if i < param_count {
                        b.def_var(reg_vars[i], p);
                    }
                }
                if let Some(guard_shapes) = pure_entry_guard {
                    let deopt_blk = b.create_block();
                    b.set_cold_block(deopt_blk);
                    let tag_obj_c = b.ins().iconst(types::I64, TAG_OBJ as i64);
                    match (guard_shapes[0], guard_shapes[1]) {
                        (Some(s0), Some(s1)) => {
                            let x0 = b.ins().bxor(reg_arg_vals[0], tag_obj_c);
                            let x1 = b.ins().bxor(reg_arg_vals[1], tag_obj_c);
                            let both = b.ins().bor(x0, x1);
                            let sh = b.ins().ushr_imm_u(both, 48);
                            let ok_tags = b.ins().icmp_imm_s(IntCC::Equal, sh, 0);
                            let chk_shapes = b.create_block();
                            b.ins().brif(ok_tags, chk_shapes, &[], deopt_blk, &[]);

                            b.switch_to_block(chk_shapes);
                            let id0 = b.ins().ireduce(types::I32, reg_arg_vals[0]);
                            let id0_p = b.ins().uextend(ptr_ty, id0);
                            let off0 = b.ins().ishl_imm_u(id0_p, 6);
                            let addr0 = b.ins().iadd(init_objs_ptr, off0);
                            let sh0 = b.ins().load(types::I32, mem_trusted, addr0, 0);
                            let id1 = b.ins().ireduce(types::I32, reg_arg_vals[1]);
                            let id1_p = b.ins().uextend(ptr_ty, id1);
                            let off1 = b.ins().ishl_imm_u(id1_p, 6);
                            let addr1 = b.ins().iadd(init_objs_ptr, off1);
                            let sh1 = b.ins().load(types::I32, mem_trusted, addr1, 0);
                            let m0 = b.ins().icmp_imm_s(IntCC::Equal, sh0, s0 as i64);
                            let m1 = b.ins().icmp_imm_s(IntCC::Equal, sh1, s1 as i64);
                            let both_m = b.ins().band(m0, m1);
                            b.ins().brif(both_m, pc_blocks[&0], &[], deopt_blk, &[]);
                            entry_guarded_addrs[0] = Some((s0, addr0));
                            entry_guarded_addrs[1] = Some((s1, addr1));
                        }
                        _ => {
                            for p in 0..n_reg_args {
                                if let Some(sp) = guard_shapes[p] {
                                    let xp = b.ins().bxor(reg_arg_vals[p], tag_obj_c);
                                    let sh = b.ins().ushr_imm_u(xp, 48);
                                    let ok_tag = b.ins().icmp_imm_s(IntCC::Equal, sh, 0);
                                    let chk_sh = b.create_block();
                                    b.ins().brif(ok_tag, chk_sh, &[], deopt_blk, &[]);

                                    b.switch_to_block(chk_sh);
                                    let id = b.ins().ireduce(types::I32, reg_arg_vals[p]);
                                    let id_p = b.ins().uextend(ptr_ty, id);
                                    let off = b.ins().ishl_imm_u(id_p, 6);
                                    let addr = b.ins().iadd(init_objs_ptr, off);
                                    let shape = b.ins().load(types::I32, mem_trusted, addr, 0);
                                    let m = b.ins().icmp_imm_s(IntCC::Equal, shape, sp as i64);
                                    let next_ok = b.create_block();
                                    b.ins().brif(m, next_ok, &[], deopt_blk, &[]);
                                    b.switch_to_block(next_ok);
                                    entry_guarded_addrs[p] = Some((sp, addr));
                                }
                            }
                            b.ins().jump(pc_blocks[&0], &[]);
                        }
                    }

                    b.switch_to_block(deopt_blk);
                    let buf_ptr = b.ins().stack_addr(ptr_ty, scratch_slot, 0);
                    for i in 0..param_count {
                        b.ins()
                            .store(mem_trusted, reg_arg_vals[i], buf_ptr, (i * 8) as i32);
                    }
                    let cidx_c = b.ins().iconst(types::I32, chunk_idx as i64);
                    let argc_c = b.ins().iconst(types::I32, param_count as i64);
                    let dcall = b.ins().call(
                        h.deopt_interp,
                        &[vm_ptr, cidx_c, undef_c, buf_ptr, argc_c],
                    );
                    let dres = b.inst_results(dcall)[0];
                    b.ins().return_(&[dres]);
                } else {
                    b.ins().jump(pc_blocks[&0], &[]);
                }
                (None, false)
            }
            BoxedEntryMode::Osr { .. } => {
                let (regs_p, entry_pc_p, is_zero) = osr_ctx.unwrap();
                let load_osr_blk = b.create_block();
                let load_zero_blk = b.create_block();
                b.ins().brif(is_zero, load_zero_blk, &[], load_osr_blk, &[]);

                b.switch_to_block(load_osr_blk);
                for r in 0..max_regs {
                    let v = b.ins().load(types::I64, mem_trusted, regs_p, (r * 8) as i32);
                    b.def_var(reg_vars[r], v);
                }
                if osr_entries.len() == 1 {
                    b.ins().jump(pc_blocks[&osr_entries[0]], &[]);
                } else {
                    for (idx, &epc) in osr_entries.iter().enumerate() {
                        if idx + 1 == osr_entries.len() {
                            b.ins().jump(pc_blocks[&epc], &[]);
                        } else {
                            let m = b.ins().icmp_imm_s(IntCC::Equal, entry_pc_p, epc as i64);
                            let next_chk = b.create_block();
                            b.ins().brif(m, pc_blocks[&epc], &[], next_chk, &[]);
                            b.switch_to_block(next_chk);
                        }
                    }
                }

                b.switch_to_block(load_zero_blk);
                let init_n = (param_count + usize::from(chunk.has_rest_param)).min(max_regs);
                for r in 0..init_n {
                    let v = b.ins().load(types::I64, mem_trusted, regs_p, (r * 8) as i32);
                    b.def_var(reg_vars[r], v);
                }
                b.ins().jump(pc_blocks[&0], &[]);
                (None, true)
            }
            BoxedEntryMode::JitFnDirect { self_global, .. } => {
                let args_ptr = b.block_params(entry_block)[2];
                let argc_val = b.block_params(entry_block)[3];
                let mut unpacked = Vec::with_capacity(param_count);
                for i in 0..param_count {
                    let idx_c = b.ins().iconst(types::I32, i as i64);
                    let has_arg = b.ins().icmp(IntCC::UnsignedLessThan, idx_c, argc_val);
                    let load_blk = b.create_block();
                    let next_blk = b.create_block();
                    b.append_block_param(next_blk, types::I64);
                    b.ins().brif(has_arg, load_blk, &[], next_blk, &[undef_c.into()]);
                    b.switch_to_block(load_blk);
                    let val = b.ins().load(types::I64, mem_trusted, args_ptr, (i * 8) as i32);
                    b.ins().jump(next_blk, &[val.into()]);
                    b.switch_to_block(next_blk);
                    let pval = b.block_params(next_blk)[0];
                    b.def_var(reg_vars[i], pval);
                    unpacked.push(pval);
                }
                if chunk.has_rest_param && param_count < max_regs {
                    let fixed_c = b.ins().iconst(types::I32, param_count as i64);
                    let rcall = b.ins().call(
                        h.pack_rest_args,
                        &[vm_ptr, args_ptr, argc_val, fixed_c],
                    );
                    let rest_arr = b.inst_results(rcall)[0];
                    let fresh_objs = b.ins().load(ptr_ty, mem_trusted, vm_ptr, 0);
                    b.def_var(objs_ptr_var, fresh_objs);
                    if let Some(ov_var) = ov_hdrs_ptr_var {
                        let fresh_ov = b.ins().load(ptr_ty, mem_trusted, vm_ptr, 48);
                        b.def_var(ov_var, fresh_ov);
                    }
                    if let Some(uvp_var) = upvalues_ptr_var {
                        let fresh_uvp =
                            b.ins()
                                .load(ptr_ty, mem_trusted, vm_ptr, VM_UPVALUES_PTR_OFFSET);
                        b.def_var(uvp_var, fresh_uvp);
                    }
                    b.def_var(reg_vars[param_count], rest_arr);
                }

                if let Some((k_fref, kinfo)) = i32_direct_fref {
                    let fallback_blk = pc_blocks[&0];
                    let guard_fail_blk = if !kinfo.is_recursive {
                        b.create_block()
                    } else {
                        fallback_blk
                    };
                    let run_k_blk = b.create_block();
                    emit_i32_kernel_guard(
                        &mut b,
                        ptr_ty,
                        mem_trusted,
                        vm_ptr,
                        &unpacked,
                        if kinfo.uses_self_global {
                            self_global
                        } else {
                            None
                        },
                        run_k_blk,
                        guard_fail_blk,
                    );
                    if !kinfo.is_recursive {
                        b.switch_to_block(guard_fail_blk);
                        let cidx_c = b.ins().iconst(types::I32, chunk_idx as i64);
                        let dcall = b.ins().call(
                            h.deopt_interp,
                            &[vm_ptr, cidx_c, this_val, args_ptr, argc_val],
                        );
                        let dres = b.inst_results(dcall)[0];
                        b.ins().return_(&[dres]);
                    }
                    b.switch_to_block(run_k_blk);
                    if kinfo.is_recursive {
                        // When sandbox fuel/timeout/OOM watch is active, route recursive pure_i32
                        // through boxed execution (`vm_ptr` inline budget accounting) while
                        // unrestricted execution stays 100% in the zero-spill pure_i32 kernel!
                        let iwp = load_int_word_ptr(&mut b);
                        let w = b
                            .ins()
                            .load(types::I32, pic::mem_interrupt_volatile(), iwp, 0);
                        let nz = b.ins().icmp_imm_s(IntCC::NotEqual, w, 0);
                        let proceed_k = b.create_block();
                        b.ins().brif(nz, fallback_blk, &[], proceed_k, &[]);
                        b.switch_to_block(proceed_k);
                    }
                    let mut i32_args = Vec::with_capacity(param_count + 1);
                    if !kinfo.is_recursive {
                        i32_args.push(vm_ptr);
                    }
                    for &pv in &unpacked {
                        i32_args.push(b.ins().ireduce(types::I32, pv));
                    }
                    if kinfo.is_recursive {
                        let cur_depth =
                            b.ins().load(ptr_ty, mem_trusted, vm_ptr, VM_JIT_DEPTH_OFFSET);
                        let max_d_const = b.ins().iconst(ptr_ty, kinfo.max_depth as i64);
                        let vm_max_d = b.ins().load(
                            ptr_ty,
                            mem_trusted,
                            vm_ptr,
                            VM_EFFECTIVE_MAX_CALL_DEPTH_OFFSET,
                        );
                        let max_d = b.ins().umin(max_d_const, vm_max_d);
                        let has_room = b.ins().icmp(IntCC::UnsignedLessThan, cur_depth, max_d);
                        let diff = b.ins().isub(max_d, cur_depth);
                        let rem_ptr = b.ins().select(has_room, diff, zero_ptr);
                        let rem64 = if ptr_ty == types::I64 {
                            rem_ptr
                        } else {
                            b.ins().uextend(types::I64, rem_ptr)
                        };
                        i32_args.push(rem64);
                    }
                    let kcall = b.ins().call(k_fref, &i32_args);
                    let kres = b.inst_results(kcall)[0];
                    let is_bail = b.ins().icmp_imm_s(IntCC::SignedLessThan, kres, 0);
                    let ok_ret = b.create_block();
                    let bail_chk = b.create_block();
                    b.set_cold_block(bail_chk);
                    b.ins().brif(is_bail, bail_chk, &[], ok_ret, &[]);

                    b.switch_to_block(bail_chk);
                    let is_int = b.ins().icmp_imm_s(IntCC::Equal, kres, -3);
                    if kinfo.is_recursive {
                        let int_chk_blk = b.create_block();
                        b.set_cold_block(int_chk_blk);
                        let non_int_blk = b.create_block();
                        let stk_ovf_blk = b.create_block();
                        b.ins().brif(is_int, int_chk_blk, &[], non_int_blk, &[]);

                        b.switch_to_block(int_chk_blk);
                        let zero_t = b.ins().iconst(types::I64, 0);
                        let icall = b.ins().call(h.check_interrupt, &[vm_ptr, zero_t]);
                        let istop = b.inst_results(icall)[0];
                        let is_term = b.ins().icmp_imm_s(IntCC::NotEqual, istop, 0);
                        b.ins().brif(is_term, exc_block, &[], fallback_blk, &[]);

                        b.switch_to_block(non_int_blk);
                        let is_stk = b.ins().icmp_imm_s(IntCC::Equal, kres, -2);
                        b.ins().brif(is_stk, stk_ovf_blk, &[], fallback_blk, &[]);

                        b.switch_to_block(stk_ovf_blk);
                        let ovf_call = b.ins().call(h.throw_stack_overflow, &[vm_ptr]);
                        let ovf_ret = b.inst_results(ovf_call)[0];
                        b.ins().return_(&[ovf_ret]);
                    } else {
                        // Non-recursive pure_i32 already called `jit_check_interrupt` and set
                        // `vm.pending_exception_bits` before returning `-3`.
                        b.ins().brif(is_int, exc_block, &[], fallback_blk, &[]);
                    }
                    b.switch_to_block(ok_ret);
                    let payload = if kinfo.is_recursive {
                        let lo32 = b.ins().ireduce(types::I32, kres);
                        b.ins().uextend(types::I64, lo32)
                    } else {
                        kres
                    };
                    let tag_c = b.ins().iconst(types::I64, TAG_INT as i64);
                    let boxed = b.ins().bor(payload, tag_c);
                    b.ins().return_(&[boxed]);
                } else if let Some(ta_fref) = ta_direct_fref {
                    let fallback_blk = pc_blocks[&0];
                    let mut ta_args = Vec::with_capacity(1 + param_count);
                    ta_args.push(vm_ptr);
                    ta_args.extend_from_slice(&unpacked);
                    let tcall = b.ins().call(ta_fref, &ta_args);
                    let tres = b.inst_results(tcall)[0];
                    let exc_c = b.ins().iconst(types::I64, JIT_EXCEPTION_BITS as i64);
                    let is_exc = b.ins().icmp(IntCC::Equal, tres, exc_c);
                    let not_exc = b.create_block();
                    b.ins().brif(is_exc, exc_block, &[], not_exc, &[]);
                    b.switch_to_block(not_exc);
                    let empty_c = b.ins().iconst(types::I64, Value::EMPTY.bits() as i64);
                    let is_bail = b.ins().icmp(IntCC::Equal, tres, empty_c);
                    let ok_ret = b.create_block();
                    b.ins().brif(is_bail, fallback_blk, &[], ok_ret, &[]);
                    b.switch_to_block(ok_ret);
                    b.ins().return_(&[tres]);
                } else if let Some(ts_fref) = ts_num_direct_fref {
                    let fallback_blk = pc_blocks[&0];
                    let mut ts_args = Vec::with_capacity(1 + param_count);
                    ts_args.push(vm_ptr);
                    ts_args.extend_from_slice(&unpacked);
                    let tcall = b.ins().call(ts_fref, &ts_args);
                    let tres = b.inst_results(tcall)[0];
                    let exc_c = b.ins().iconst(types::I64, JIT_EXCEPTION_BITS as i64);
                    let is_exc = b.ins().icmp(IntCC::Equal, tres, exc_c);
                    let not_exc = b.create_block();
                    b.ins().brif(is_exc, exc_block, &[], not_exc, &[]);
                    b.switch_to_block(not_exc);
                    let empty_c = b.ins().iconst(types::I64, Value::EMPTY.bits() as i64);
                    let is_bail = b.ins().icmp(IntCC::Equal, tres, empty_c);
                    let ok_ret = b.create_block();
                    b.ins().brif(is_bail, fallback_blk, &[], ok_ret, &[]);
                    b.switch_to_block(ok_ret);
                    b.ins().return_(&[tres]);
                } else {
                    b.ins().jump(pc_blocks[&0], &[]);
                }
                (None, true)
            }
        };

        // Precompute exact backward register liveness only for allocating loops eligible for
        // transient GC-safepoint OSR-exits so cold spill blocks never extend dead-reg lifetimes.
        let gc_live_in: Option<Vec<Vec<u64>>> = if enable_gc_safepoint && has_backedge_jump {
            Some(compute_live_in_regs(chunk))
        } else {
            None
        };
        let emit_backedge_poll =
            |b: &mut FunctionBuilder, tgt_pc: usize, target_blk: Block, allow_gc: bool| {
                let iwp = load_int_word_ptr(b);
                if allow_gc {
                    if let Some(ref live_in) = gc_live_in {
                        let post_int_blk = b.create_block();
                        pic::emit_interrupt_poll_to_block(
                            b,
                            vm_ptr,
                            iwp,
                            h.check_interrupt,
                            1,
                            exc_block,
                            post_int_blk,
                        );
                        b.switch_to_block(post_int_blk);
                        let gc_req =
                            b.ins()
                                .load(types::I8, mem_trusted, vm_ptr, VM_GC_REQUESTED_OFFSET);
                        let want_gc = b.ins().icmp_imm_s(IntCC::NotEqual, gc_req, 0);
                        let gc_chk_blk = b.create_block();
                        b.set_cold_block(gc_chk_blk);
                        b.ins().brif(want_gc, gc_chk_blk, &[], target_blk, &[]);

                        b.switch_to_block(gc_chk_blk);
                        let cur_d =
                            b.ins()
                                .load(ptr_ty, mem_trusted, vm_ptr, VM_JIT_DEPTH_OFFSET);
                        let is_outer = b.ins().icmp_imm_s(IntCC::Equal, cur_d, 1);
                        let gc_call_blk = b.create_block();
                        b.set_cold_block(gc_call_blk);
                        b.ins().brif(is_outer, gc_call_blk, &[], target_blk, &[]);

                        b.switch_to_block(gc_call_blk);
                        let mr_c = b.ins().iconst(types::I32, max_regs as i64);
                        let rpc_c = b.ins().iconst(types::I32, tgt_pc as i64);
                        let prep = b.ins().call(h.gc_safepoint_prepare, &[vm_ptr, mr_c, rpc_c]);
                        let spill_ptr = b.inst_results(prep)[0];
                        let do_spill = b.ins().icmp_imm_s(IntCC::NotEqual, spill_ptr, 0);
                        let gc_spill_blk = b.create_block();
                        b.set_cold_block(gc_spill_blk);
                        b.ins().brif(do_spill, gc_spill_blk, &[], target_blk, &[]);

                        b.switch_to_block(gc_spill_blk);
                        let live_bits = &live_in[tgt_pc];
                        // Materialize any live local-literal SROA objects ONCE per site before spilling!
                        let mut materialized_sroa: FxHashMap<usize, ClVal> = FxHashMap::default();
                        let mut reg_to_sroa: FxHashMap<usize, usize> = FxHashMap::default();
                        if let Some(live_list) = sroa_plan.live_at_backedge.get(&tgt_pc) {
                            let buf_ptr = b.ins().stack_addr(ptr_ty, scratch_slot, 0);
                            for &(r, sid) in live_list {
                                reg_to_sroa.insert(r, sid);
                                if !materialized_sroa.contains_key(&sid) {
                                    let site = &sroa_plan.sites[sid];
                                    let fvs = &sroa_field_vars[sid];
                                    for (fi, &fv) in fvs.iter().enumerate() {
                                        let v = b.use_var(fv);
                                        b.ins().store(mem_trusted, v, buf_ptr, (fi * 8) as i32);
                                    }
                                    let ch_c = b.ins().iconst(types::I32, chunk_idx as i64);
                                    let site_c = b
                                        .ins()
                                        .iconst(types::I32, site.obj_site_idx.unwrap() as i64);
                                    let cnt_c = b.ins().iconst(types::I32, fvs.len() as i64);
                                    let mcall = b.ins().call(
                                        h.new_object_literal,
                                        &[vm_ptr, ch_c, site_c, buf_ptr, cnt_c],
                                    );
                                    let mobj = b.inst_results(mcall)[0];
                                    materialized_sroa.insert(sid, mobj);
                                }
                            }
                        }
                        for r in 0..max_regs {
                            if (live_bits[r / 64] & (1u64 << (r % 64))) != 0 {
                                let rv = if let Some(&sid) = reg_to_sroa.get(&r) {
                                    materialized_sroa[&sid]
                                } else if let Some(&(arr_var, idx_var)) =
                                    stack_iter_vars.get(&(r as u16))
                                {
                                    let arr_b = b.use_var(arr_var);
                                    let is_fast = b.ins().icmp_imm_s(IntCC::NotEqual, arr_b, 0);
                                    let mat_blk = b.create_block();
                                    let use_orig = b.create_block();
                                    let merged = b.create_block();
                                    b.append_block_param(merged, types::I64);
                                    b.ins().brif(is_fast, mat_blk, &[], use_orig, &[]);

                                    b.switch_to_block(mat_blk);
                                    let idx_v = b.use_var(idx_var);
                                    let mcall = b.ins().call(
                                        h.materialize_array_iter,
                                        &[vm_ptr, arr_b, idx_v],
                                    );
                                    let miter = b.inst_results(mcall)[0];
                                    b.ins().jump(merged, &[miter.into()]);

                                    b.switch_to_block(use_orig);
                                    let orig_v = b.use_var(reg_vars[r]);
                                    b.ins().jump(merged, &[orig_v.into()]);

                                    b.switch_to_block(merged);
                                    b.block_params(merged)[0]
                                } else {
                                    b.use_var(reg_vars[r])
                                };
                                b.ins().store(mem_trusted, rv, spill_ptr, (r * 8) as i32);
                            }
                        }
                        let gc_ret = b.ins().iconst(
                            types::I64,
                            kodra_vm::jit_fastpaths::JIT_GC_SAFEPOINT_BITS as i64,
                        );
                        b.ins().return_(&[gc_ret]);
                        return;
                    }
                }
                pic::emit_interrupt_poll_to_block(
                    b,
                    vm_ptr,
                    iwp,
                    h.check_interrupt,
                    1,
                    exc_block,
                    target_blk,
                );
            };

        // Helper closures for cache invalidation & inline fast paths
        let invalidate_reg = |b: &mut FunctionBuilder, reg: u16| {
            let z = b.ins().iconst(ptr_ty, 0);
            for sc in &shape_cache {
                if sc.reg == reg {
                    b.def_var(sc.var, z);
                }
            }
            if !prop_val_cache.is_empty() {
                let emp = b.ins().iconst(types::I64, Value::EMPTY.bits() as i64);
                for pv in &prop_val_cache {
                    if pv.reg == reg {
                        b.def_var(pv.var, emp);
                    }
                }
            }
            for rc in &reg_obj_cache {
                if rc.reg == reg {
                    b.def_var(rc.addr_var, z);
                }
            }
            for ac in &arr_cache {
                if ac.reg == reg {
                    b.def_var(ac.data_var, z);
                }
            }
        };

        let invalidate_all_shapes = |b: &mut FunctionBuilder| {
            if !shape_cache.is_empty() || !reg_obj_cache.is_empty() {
                let z = b.ins().iconst(ptr_ty, 0);
                for sc in &shape_cache {
                    b.def_var(sc.var, z);
                }
                for rc in &reg_obj_cache {
                    b.def_var(rc.addr_var, z);
                }
            }
            if !prop_val_cache.is_empty() {
                let emp = b.ins().iconst(types::I64, Value::EMPTY.bits() as i64);
                for pv in &prop_val_cache {
                    b.def_var(pv.var, emp);
                }
            }
        };

        let on_inline_shape_transition = |b: &mut FunctionBuilder,
                                          reg: u16,
                                          obj_addr: ClVal,
                                          new_shape_val: ClVal,
                                          new_shape_const: Option<u32>| {
            invalidate_all_shapes(b);
            if let Some(new_sid) = new_shape_const {
                for sc in &shape_cache {
                    if sc.reg == reg && sc.shape_id == new_sid {
                        b.def_var(sc.var, obj_addr);
                    }
                }
            }
            for rc in &reg_obj_cache {
                if rc.reg == reg {
                    b.def_var(rc.addr_var, obj_addr);
                    b.def_var(rc.shape_var, new_shape_val);
                }
            }
        };

        let on_vm_mutating_call = |b: &mut FunctionBuilder| {
            let fresh_objs = b.ins().load(ptr_ty, mem_trusted, vm_ptr, 0);
            b.def_var(objs_ptr_var, fresh_objs);
            if let Some(ov_var) = ov_hdrs_ptr_var {
                let fresh_ov = b.ins().load(ptr_ty, mem_trusted, vm_ptr, 48);
                b.def_var(ov_var, fresh_ov);
            }
            if let Some(uvp_var) = upvalues_ptr_var {
                let fresh_uvp = b.ins().load(ptr_ty, mem_trusted, vm_ptr, VM_UPVALUES_PTR_OFFSET);
                b.def_var(uvp_var, fresh_uvp);
            }
            if !shape_cache.is_empty()
                || !arr_cache.is_empty()
                || !reg_obj_cache.is_empty()
                || !ta_cache.is_empty()
            {
                let z = b.ins().iconst(ptr_ty, 0);
                let z64 = b.ins().iconst(types::I64, 0);
                for sc in &shape_cache {
                    b.def_var(sc.var, z);
                }
                for rc in &reg_obj_cache {
                    b.def_var(rc.addr_var, z);
                }
                for ac in &arr_cache {
                    b.def_var(ac.data_var, z);
                }
                for tc in &ta_cache {
                    b.def_var(tc.obj_var, z64);
                }
            }
            if !prop_val_cache.is_empty() {
                let emp = b.ins().iconst(types::I64, Value::EMPTY.bits() as i64);
                for pv in &prop_val_cache {
                    b.def_var(pv.var, emp);
                }
            }
            if let Some(dslot) = dv_cache_slot {
                let dbase = b.ins().stack_addr(ptr_ty, dslot, 0);
                let z64 = b.ins().iconst(types::I64, 0);
                b.ins().store(mem_trusted, z64, dbase, 0);
            }
        };

        // Exception dispatch / return block (supports native JIT `try { ... } catch (e) { ... }`
        // while guaranteeing uncatchable sandbox terminations ALWAYS escape to caller).
        b.switch_to_block(exc_block);
        if let (Some(hsp_var), Some(hslot)) = (handler_sp_var, handler_stack_slot) {
            let uncaught_blk = b.create_block();
            b.set_cold_block(uncaught_blk);
            let chk_term_blk = b.create_block();
            let sp = b.use_var(hsp_var);
            let has_handler = b.ins().icmp_imm_s(IntCC::SignedGreaterThan, sp, 0);
            b.ins().brif(has_handler, chk_term_blk, &[], uncaught_blk, &[]);

            b.switch_to_block(chk_term_blk);
            let term_call = b.ins().call(h.is_sandbox_terminated, &[vm_ptr]);
            let is_term = b.inst_results(term_call)[0];
            let term_nz = b.ins().icmp_imm_s(IntCC::NotEqual, is_term, 0);
            let dispatch_blk = b.create_block();
            b.ins().brif(term_nz, uncaught_blk, &[], dispatch_blk, &[]);

            b.switch_to_block(dispatch_blk);
            let new_sp = b.ins().iadd_imm_s(sp, -1);
            b.def_var(hsp_var, new_sp);
            let hbase = b.ins().stack_addr(ptr_ty, hslot, 0);
            let sp_p = b.ins().uextend(ptr_ty, new_sp);
            let sp_off = b.ins().ishl_imm_u(sp_p, 2);
            let haddr = b.ins().iadd(hbase, sp_off);
            let hid = b.ins().load(types::I32, mem_trusted, haddr, 0);
            let take_call = b.ins().call(h.take_pending_exception, &[vm_ptr]);
            let err_val = b.inst_results(take_call)[0];
            on_vm_mutating_call(&mut b);

            for (idx, &(err_reg, catch_pc)) in try_handlers.iter().enumerate() {
                let target_hid = (idx + 1) as i64;
                let is_last = idx + 1 == try_handlers.len();
                let m = b.ins().icmp_imm_s(IntCC::Equal, hid, target_hid);
                let hit_blk = b.create_block();
                let miss_blk = if is_last {
                    uncaught_blk
                } else {
                    b.create_block()
                };
                b.ins().brif(m, hit_blk, &[], miss_blk, &[]);

                b.switch_to_block(hit_blk);
                b.def_var(reg_vars[err_reg as usize], err_val);
                invalidate_reg(&mut b, err_reg);
                if let Some(cslot) = uv_cells_slot {
                    let ru = err_reg as usize;
                    if ru < max_regs && captured_locals[ru] {
                        let cptr = b.ins().stack_addr(ptr_ty, cslot, 0);
                        let uv_id =
                            b.ins()
                                .load(types::I32, mem_trusted, cptr, (ru * 4) as i32);
                        let has_cell = b.ins().icmp_imm_s(IntCC::NotEqual, uv_id, -1);
                        let store_uv = b.create_block();
                        let after_uv = b.create_block();
                        b.ins().brif(has_cell, store_uv, &[], after_uv, &[]);
                        b.switch_to_block(store_uv);
                        let uvp = b.use_var(upvalues_ptr_var.unwrap());
                        let uv_id_p = b.ins().uextend(ptr_ty, uv_id);
                        let uv_off = b.ins().ishl_imm_u(uv_id_p, 4);
                        let uv_addr = b.ins().iadd(uvp, uv_off);
                        b.ins().store(mem_trusted, err_val, uv_addr, 8);
                        b.ins().jump(after_uv, &[]);
                        b.switch_to_block(after_uv);
                    }
                }
                b.ins().jump(pc_blocks[&(catch_pc as usize)], &[]);

                if !is_last {
                    b.switch_to_block(miss_blk);
                }
            }

            b.switch_to_block(uncaught_blk);
            let exc_ret = b.ins().iconst(types::I64, JIT_EXCEPTION_BITS as i64);
            b.ins().return_(&[exc_ret]);
        } else {
            let exc_ret = b.ins().iconst(types::I64, JIT_EXCEPTION_BITS as i64);
            b.ins().return_(&[exc_ret]);
        }

        let stack_ovf_block = b.create_block();
        b.set_cold_block(stack_ovf_block);
        b.switch_to_block(stack_ovf_block);
        b.ins().call(h.throw_stack_overflow, &[vm_ptr]);
        b.ins().jump(exc_block, &[]);

        let emit_check_exc = |b: &mut FunctionBuilder, val: ClVal| {
            let exc_c = b.ins().iconst(types::I64, JIT_EXCEPTION_BITS as i64);
            let is_exc = b.ins().icmp(IntCC::Equal, val, exc_c);
            let ok_blk = b.create_block();
            b.ins().brif(is_exc, exc_block, &[], ok_blk, &[]);
            b.switch_to_block(ok_blk);
        };

        let emit_is_tag = |b: &mut FunctionBuilder, v: ClVal, tag: u64| -> ClVal {
            let tag_c = b.ins().iconst(types::I64, tag as i64);
            let xored = b.ins().bxor(v, tag_c);
            let shifted = b.ins().ushr_imm_u(xored, 48);
            b.ins().icmp_imm_s(IntCC::Equal, shifted, 0)
        };

        // Compact 6-block native JIT-to-JIT closure dispatch (with shared `stack_ovf_block`),
        // checking `jit_entry_flags_ptr` for 100% ECMA-262 strict/sloppy/class-ctor soundness
        // and falling back to `h.call` only for builtins, class ctors, sloppy primitive `this`,
        // uncompiled targets, or recursion depth >= MAX_GENERIC_JIT_CALL_DEPTH.
        let emit_compact_direct_jit_call = |b: &mut FunctionBuilder,
                                            callee: ClVal,
                                            recv: ClVal,
                                            is_call_this: bool,
                                            buf_ptr: ClVal,
                                            argc_c: ClVal,
                                            site_c: ClVal,
                                            done_blk: Block| {
            let chk_cl = b.create_block();
            let chk_target = b.create_block();
            let chk_exec = b.create_block();
            let do_direct = b.create_block();
            let chk_ovf_or_slow = b.create_block();
            b.set_cold_block(chk_ovf_or_slow);
            let fallback_call = b.create_block();
            b.set_cold_block(fallback_call);

            let is_obj = emit_is_tag(b, callee, TAG_OBJ);
            b.ins().brif(is_obj, chk_cl, &[], fallback_call, &[]);

            b.switch_to_block(chk_cl);
            let oid32 = b.ins().ireduce(types::I32, callee);
            let oid = b.ins().uextend(ptr_ty, oid32);
            let objs_ptr = b.use_var(objs_ptr_var);
            let obj_off = b.ins().ishl_imm_u(oid, 6);
            let obj_addr = b.ins().iadd(objs_ptr, obj_off);
            let kind = b.ins().load(types::I8, mem_trusted, obj_addr, 4);
            let cid32 = b.ins().load(types::I32, mem_trusted, obj_addr, 8);
            let is_cl = b
                .ins()
                .icmp_imm_s(IntCC::Equal, kind, kodra_vm::ObjKind::Closure as i64);
            b.ins().brif(is_cl, chk_target, &[], fallback_call, &[]);

            b.switch_to_block(chk_target);
            let cid = b.ins().uextend(ptr_ty, cid32);
            let chdrs_ptr = b.ins().load(
                ptr_ty,
                mem_trusted,
                vm_ptr,
                VM_CLOSURE_HEADERS_PTR_OFFSET,
            );
            let hdr_off = b.ins().ishl_imm_u(cid, 4);
            let hdr_addr = b.ins().iadd(chdrs_ptr, hdr_off);
            let c_chunk32 = b.ins().load(types::I32, mem_trusted, hdr_addr, 0);
            let c_chunk = b.ins().uextend(ptr_ty, c_chunk32);
            let jit_len = b.ins().load(ptr_ty, mem_trusted, vm_ptr, 72);
            let in_b = b.ins().icmp(IntCC::UnsignedLessThan, c_chunk, jit_len);
            b.ins().brif(in_b, chk_exec, &[], fallback_call, &[]);

            b.switch_to_block(chk_exec);
            let flags_ptr = b.ins().load(
                ptr_ty,
                mem_trusted,
                vm_ptr,
                VM_JIT_ENTRY_FLAGS_PTR_OFFSET,
            );
            let fl_addr = b.ins().iadd(flags_ptr, c_chunk);
            let c_flags = b.ins().load(types::I8, mem_trusted, fl_addr, 0);
            let bad_mask = (JIT_ENTRY_FLAG_CLASS_CTOR | JIT_ENTRY_FLAG_ASYNC_OR_GEN) as i64;
            let bad_bits = b.ins().band_imm_u(c_flags, bad_mask);
            let not_bad = b.ins().icmp_imm_s(IntCC::Equal, bad_bits, 0);
            let safe_mask =
                (JIT_ENTRY_FLAG_STRICT_OR_ARROW | JIT_ENTRY_FLAG_SAFE_SLOPPY_CALL) as i64;
            let safe_bits = b.ins().band_imm_u(c_flags, safe_mask);
            let is_safe = b.ins().icmp_imm_s(IntCC::NotEqual, safe_bits, 0);
            let flags_ok = if is_call_this {
                let recv_is_obj = emit_is_tag(b, recv, TAG_OBJ);
                let this_ok = b.ins().bor(is_safe, recv_is_obj);
                b.ins().band(not_bad, this_ok)
            } else {
                b.ins().band(not_bad, is_safe)
            };
            let jit_ptr = b.ins().load(ptr_ty, mem_trusted, vm_ptr, 64);
            let fn_off = b.ins().ishl_imm_u(c_chunk, 3);
            let fn_slot = b.ins().iadd(jit_ptr, fn_off);
            let fn_ptr = b.ins().load(ptr_ty, mem_trusted, fn_slot, 0);
            let has_fn = b.ins().icmp_imm_s(IntCC::NotEqual, fn_ptr, 0);
            let cur_depth = b.ins().load(ptr_ty, mem_trusted, vm_ptr, VM_JIT_DEPTH_OFFSET);
            let eff_depth = if let Some(rem_d) = fast_self_rem_depth {
                let rem_p = b.ins().uextend(ptr_ty, rem_d);
                let max_p = b.ins().iconst(ptr_ty, self_max_depth as i64);
                let d = b.ins().isub(max_p, rem_p);
                b.ins().umax(cur_depth, d)
            } else {
                cur_depth
            };
            let max_d_const = b.ins().iconst(ptr_ty, MAX_GENERIC_JIT_CALL_DEPTH as i64);
            let vm_max_d = b.ins().load(
                ptr_ty,
                mem_trusted,
                vm_ptr,
                VM_EFFECTIVE_MAX_CALL_DEPTH_OFFSET,
            );
            let max_d = b.ins().umin(max_d_const, vm_max_d);
            let depth_ok = b.ins().icmp(IntCC::UnsignedLessThan, eff_depth, max_d);
            let target_ok = b.ins().band(flags_ok, has_fn);
            let all_ok = b.ins().band(target_ok, depth_ok);
            b.ins()
                .brif(all_ok, do_direct, &[], chk_ovf_or_slow, &[]);

            b.switch_to_block(chk_ovf_or_slow);
            let hit_vm_max = b
                .ins()
                .icmp(IntCC::UnsignedGreaterThanOrEqual, eff_depth, vm_max_d);
            let need_ovf = b.ins().band(target_ok, hit_vm_max);
            b.ins()
                .brif(need_ovf, stack_ovf_block, &[], fallback_call, &[]);

            b.switch_to_block(do_direct);
            let do_direct_go = b.create_block();
            let iwp = load_int_word_ptr(b);
            pic::emit_interrupt_poll_to_block(
                b,
                vm_ptr,
                iwp,
                h.check_interrupt,
                1,
                exc_block,
                do_direct_go,
            );
            b.switch_to_block(do_direct_go);
            let prev_cobj = b
                .ins()
                .load(types::I32, mem_trusted, vm_ptr, VM_JIT_CLOSURE_OBJ_OFFSET);
            let prev_uvp = b.ins().load(
                ptr_ty,
                mem_trusted,
                vm_ptr,
                VM_JIT_CLOSURE_UV_PTR_OFFSET,
            );
            let callee_uvp = b.ins().load(ptr_ty, mem_trusted, hdr_addr, 8);
            b.ins()
                .store(mem_trusted, oid32, vm_ptr, VM_JIT_CLOSURE_OBJ_OFFSET);
            b.ins().store(
                mem_trusted,
                callee_uvp,
                vm_ptr,
                VM_JIT_CLOSURE_UV_PTR_OFFSET,
            );
            let next_depth = b.ins().iadd_imm_s(eff_depth, 1);
            b.ins()
                .store(mem_trusted, next_depth, vm_ptr, VM_JIT_DEPTH_OFFSET);
            let sig_ref = jit_fn_sig_ref.unwrap();
            let dcall = b
                .ins()
                .call_indirect(sig_ref, fn_ptr, &[vm_ptr, recv, buf_ptr, argc_c]);
            let dres = b.inst_results(dcall)[0];
            b.ins()
                .store(mem_trusted, cur_depth, vm_ptr, VM_JIT_DEPTH_OFFSET);
            b.ins()
                .store(mem_trusted, prev_cobj, vm_ptr, VM_JIT_CLOSURE_OBJ_OFFSET);
            b.ins().store(
                mem_trusted,
                prev_uvp,
                vm_ptr,
                VM_JIT_CLOSURE_UV_PTR_OFFSET,
            );
            emit_check_exc(b, dres);
            on_vm_mutating_call(b);
            b.ins().jump(done_blk, &[dres.into()]);

            b.switch_to_block(fallback_call);
            let call = b
                .ins()
                .call(h.call, &[vm_ptr, callee, recv, buf_ptr, argc_c, site_c]);
            let sres = b.inst_results(call)[0];
            emit_check_exc(b, sres);
            on_vm_mutating_call(b);
            b.ins().jump(done_blk, &[sres.into()]);
        };

        let emit_both_tag = |b: &mut FunctionBuilder, a: ClVal, c: ClVal, tag: u64| -> ClVal {
            let tag_c = b.ins().iconst(types::I64, tag as i64);
            let xa = b.ins().bxor(a, tag_c);
            let xc = b.ins().bxor(c, tag_c);
            let ored = b.ins().bor(xa, xc);
            let shifted = b.ins().ushr_imm_u(ored, 48);
            b.ins().icmp_imm_s(IntCC::Equal, shifted, 0)
        };

        let emit_both_int = |b: &mut FunctionBuilder, a: ClVal, c: ClVal| -> ClVal {
            emit_both_tag(b, a, c, TAG_INT)
        };

        let emit_both_num = |b: &mut FunctionBuilder, a: ClVal, c: ClVal| -> ClVal {
            let prim_c = b.ins().iconst(types::I64, TAG_PRIM as i64);
            let max_v = b.ins().umax(a, c);
            b.ins().icmp(IntCC::UnsignedLessThan, max_v, prim_c)
        };

        let emit_box_int = |b: &mut FunctionBuilder, i: ClVal| -> ClVal {
            let ext = b.ins().uextend(types::I64, i);
            let tag_c = b.ins().iconst(types::I64, TAG_INT as i64);
            b.ins().bor(ext, tag_c)
        };

        let emit_unbox_num_to_f64 = |b: &mut FunctionBuilder, v: ClVal| -> ClVal {
            // Branchless (0 basic blocks!): converts Int or raw f64 to F64 via SSE select.
            let tag_c = b.ins().iconst(types::I64, TAG_INT as i64);
            let is_i = b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, v, tag_c);
            let i32v = b.ins().ireduce(types::I32, v);
            let fi = b.ins().fcvt_from_sint(types::F64, i32v);
            let ff = b.ins().bitcast(types::F64, mem_plain, v);
            b.ins().select(is_i, fi, ff)
        };

        let emit_truthy_cond = |b: &mut FunctionBuilder, v: ClVal| -> ClVal {
            // Fast inline truthiness for Int, Bool, Null, Undefined, Obj, f64!
            let is_i = emit_is_tag(b, v, TAG_INT);
            let int_blk = b.create_block();
            let chk_prim = b.create_block();
            let chk_f64 = b.create_block();
            let chk_obj = b.create_block();
            let slow_blk = b.create_block();
            let merge_blk = b.create_block();
            b.append_block_param(merge_blk, types::I8);
            b.ins().brif(is_i, int_blk, &[], chk_prim, &[]);

            b.switch_to_block(int_blk);
            let i32v = b.ins().ireduce(types::I32, v);
            let nz = b.ins().icmp_imm_s(IntCC::NotEqual, i32v, 0);
            b.ins().jump(merge_blk, &[nz.into()]);

            b.switch_to_block(chk_prim);
            let true_c = b.ins().iconst(types::I64, Value::TRUE.bits() as i64);
            let is_true = b.ins().icmp(IntCC::Equal, v, true_c);
            let one8 = b.ins().iconst(types::I8, 1);
            let zero8 = b.ins().iconst(types::I8, 0);
            let chk_falsy_prim = b.create_block();
            b.ins()
                .brif(is_true, merge_blk, &[one8.into()], chk_falsy_prim, &[]);

            b.switch_to_block(chk_falsy_prim);
            // FALSE = TAG_PRIM|2, NULL = TAG_PRIM|1, UNDEFINED = TAG_PRIM|0 -> all in TAG_PRIM..=TAG_PRIM|2
            let prim_lo = b.ins().iconst(types::I64, TAG_PRIM as i64);
            let false_hi = b.ins().iconst(types::I64, Value::FALSE.bits() as i64);
            let ge_lo = b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, v, prim_lo);
            let le_hi = b.ins().icmp(IntCC::UnsignedLessThanOrEqual, v, false_hi);
            let is_falsy_prim = b.ins().band(ge_lo, le_hi);
            b.ins()
                .brif(is_falsy_prim, merge_blk, &[zero8.into()], chk_f64, &[]);

            b.switch_to_block(chk_f64);
            let tag_int_c = b.ins().iconst(types::I64, TAG_INT as i64);
            let is_f = b.ins().icmp(IntCC::UnsignedLessThan, v, tag_int_c);
            let f64_blk = b.create_block();
            b.ins().brif(is_f, f64_blk, &[], chk_obj, &[]);

            b.switch_to_block(f64_blk);
            let fv = b.ins().bitcast(types::F64, mem_plain, v);
            let zf = b.ins().f64const(0.0);
            let not_nan = b.ins().fcmp(FloatCC::Equal, fv, fv);
            let not_zero = b.ins().fcmp(FloatCC::NotEqual, fv, zf);
            let f_truthy = b.ins().band(not_nan, not_zero);
            b.ins().jump(merge_blk, &[f_truthy.into()]);

            b.switch_to_block(chk_obj);
            let is_obj = emit_is_tag(b, v, TAG_OBJ);
            b.ins()
                .brif(is_obj, merge_blk, &[one8.into()], slow_blk, &[]);

            b.switch_to_block(slow_blk);
            let call = b.ins().call(h.is_truthy, &[vm_ptr, v]);
            let res = b.inst_results(call)[0];
            let flag = b.ins().icmp_imm_s(IntCC::NotEqual, res, 0);
            b.ins().jump(merge_blk, &[flag.into()]);

            b.switch_to_block(merge_blk);
            b.block_params(merge_blk)[0]
        };

        let emit_strict_eq_branch = |b: &mut FunctionBuilder,
                                     lhs: ClVal,
                                     rhs: ClVal,
                                     const_prim: bool,
                                     const_i32: Option<(i32, bool)>,
                                     const_str_other: Option<(ClVal, ClVal)>,
                                     neg_slot: Option<StackSlot>,
                                     on_eq: Block,
                                     on_neq: Block| {
            if const_prim {
                let eq = b.ins().icmp(IntCC::Equal, lhs, rhs);
                b.ins().brif(eq, on_eq, &[], on_neq, &[]);
                return;
            }
            if let Some((iv, lhs_is_const)) = const_i32 {
                let (cv, other) = if lhs_is_const { (lhs, rhs) } else { (rhs, lhs) };
                let eq_bits = b.ins().icmp(IntCC::Equal, other, cv);
                let not_same = b.create_block();
                b.ins().brif(eq_bits, on_eq, &[], not_same, &[]);

                b.switch_to_block(not_same);
                let tag_int_c = b.ins().iconst(types::I64, TAG_INT as i64);
                let is_f64 = b.ins().icmp(IntCC::UnsignedLessThan, other, tag_int_c);
                let chk_f = b.create_block();
                b.ins().brif(is_f64, chk_f, &[], on_neq, &[]);

                b.switch_to_block(chk_f);
                let of = b.ins().bitcast(types::F64, mem_plain, other);
                let cf = b.ins().f64const(iv as f64);
                let feq = b.ins().fcmp(FloatCC::Equal, of, cf);
                b.ins().brif(feq, on_eq, &[], on_neq, &[]);
                return;
            }
            if let (Some((const_v, other)), Some(nslot)) = (const_str_other, neg_slot) {
                let eq_bits = b.ins().icmp(IntCC::Equal, other, const_v);
                let chk_neg = b.create_block();
                b.ins().brif(eq_bits, on_eq, &[], chk_neg, &[]);

                b.switch_to_block(chk_neg);
                let nptr = b.ins().stack_addr(ptr_ty, nslot, 0);
                let n0 = b.ins().load(types::I64, mem_trusted, nptr, 0);
                let n1 = b.ins().load(types::I64, mem_trusted, nptr, 8);
                let h0 = b.ins().icmp(IntCC::Equal, other, n0);
                let h1 = b.ins().icmp(IntCC::Equal, other, n1);
                let hit_neg = b.ins().bor(h0, h1);
                let chk_str_tag = b.create_block();
                b.ins().brif(hit_neg, on_neq, &[], chk_str_tag, &[]);

                b.switch_to_block(chk_str_tag);
                let is_str = emit_is_tag(b, other, TAG_STR);
                let slow_str = b.create_block();
                b.ins().brif(is_str, slow_str, &[], on_neq, &[]);

                b.switch_to_block(slow_str);
                let cache_neg = b.create_block();
                emit_inline_str_eq_branch(
                    b,
                    ptr_ty,
                    mem_trusted,
                    vm_ptr,
                    other,
                    const_v,
                    h.strict_eq,
                    on_eq,
                    cache_neg,
                );

                b.switch_to_block(cache_neg);
                b.ins().store(mem_trusted, n0, nptr, 8);
                b.ins().store(mem_trusted, other, nptr, 0);
                b.ins().jump(on_neq, &[]);
                return;
            }

            // General path: identical tagged non-float bits -> ALWAYS equal!
            let eq_bits = b.ins().icmp(IntCC::Equal, lhs, rhs);
            let tag_int_c = b.ins().iconst(types::I64, TAG_INT as i64);
            let is_tagged = b
                .ins()
                .icmp(IntCC::UnsignedGreaterThanOrEqual, rhs, tag_int_c);
            let same_tagged = b.ins().band(eq_bits, is_tagged);
            let not_same_tagged = b.create_block();
            b.ins().brif(same_tagged, on_eq, &[], not_same_tagged, &[]);

            b.switch_to_block(not_same_tagged);
            let both_i = emit_both_int(b, lhs, rhs);
            let chk_num = b.create_block();
            b.ins().brif(both_i, on_neq, &[], chk_num, &[]);

            b.switch_to_block(chk_num);
            let both_n = emit_both_num(b, lhs, rhs);
            let num_blk = b.create_block();
            let chk_str = b.create_block();
            b.ins().brif(both_n, num_blk, &[], chk_str, &[]);

            b.switch_to_block(num_blk);
            let lf = emit_unbox_num_to_f64(b, lhs);
            let rf = emit_unbox_num_to_f64(b, rhs);
            let meq = b.ins().fcmp(FloatCC::Equal, lf, rf);
            b.ins().brif(meq, on_eq, &[], on_neq, &[]);

            b.switch_to_block(chk_str);
            // At least one operand has tag >= TAG_PRIM (> TAG_INT_HI):
            // different tags immediately yield false; only same-tag TAG_STR or TAG_BIGINT can match!
            let both_s = emit_both_tag(b, lhs, rhs, TAG_STR);
            let str_eq_blk = b.create_block();
            let chk_bi = b.create_block();
            b.ins().brif(both_s, str_eq_blk, &[], chk_bi, &[]);

            b.switch_to_block(str_eq_blk);
            emit_inline_str_eq_branch(
                b,
                ptr_ty,
                mem_trusted,
                vm_ptr,
                lhs,
                rhs,
                h.strict_eq,
                on_eq,
                on_neq,
            );

            b.switch_to_block(chk_bi);
            let both_bi = emit_both_tag(b, lhs, rhs, TAG_BIGINT);
            let slow_bi = b.create_block();
            b.set_cold_block(slow_bi);
            b.ins().brif(both_bi, slow_bi, &[], on_neq, &[]);

            b.switch_to_block(slow_bi);
            let call = b.ins().call(h.strict_eq, &[vm_ptr, lhs, rhs]);
            let flag = b.inst_results(call)[0];
            let eq_s = b.ins().icmp_imm_s(IntCC::NotEqual, flag, 0);
            b.ins().brif(eq_s, on_eq, &[], on_neq, &[]);
        };

        let emit_known_builtin_call_this = |b: &mut FunctionBuilder,
                                            builtin: intrinsics::KnownBuiltin,
                                            recv: ClVal,
                                            arg_base: usize,
                                            argc: usize,
                                            arg_vals: &[ClVal],
                                            dst_bw_only: bool,
                                            bb_const_bool: &[Option<bool>],
                                            bb_known_i32: &[bool],
                                            slow_call: Block,
                                            done_blk: Block| {
            match builtin {
                intrinsics::KnownBuiltin::DataViewGet(kind)
                | intrinsics::KnownBuiltin::DataViewSet(kind) => {
                    let is_set = matches!(builtin, intrinsics::KnownBuiltin::DataViewSet(_));
                    let got_dv = b.create_block();
                    b.append_block_param(got_dv, ptr_ty);
                    b.append_block_param(got_dv, ptr_ty);
                    let resolve_dv = b.create_block();
                    b.set_cold_block(resolve_dv);

                    if let Some(dslot) = dv_cache_slot {
                        let dbase = b.ins().stack_addr(ptr_ty, dslot, 0);
                        let cobj = b.ins().load(types::I64, mem_trusted, dbase, 0);
                        let hit = b.ins().icmp(IntCC::Equal, recv, cobj);
                        let dv_hit = b.create_block();
                        b.ins().brif(hit, dv_hit, &[], resolve_dv, &[]);

                        b.switch_to_block(dv_hit);
                        let dp = b.ins().load(ptr_ty, mem_trusted, dbase, 8);
                        let dl = b.ins().load(ptr_ty, mem_trusted, dbase, 16);
                        b.ins().jump(got_dv, &[dp.into(), dl.into()]);
                    } else {
                        b.ins().jump(resolve_dv, &[]);
                    }

                    b.switch_to_block(resolve_dv);
                    let dv_addr = b.ins().stack_addr(ptr_ty, dv_view_slot, 0);
                    let rcall = b.ins().call(h.resolve_dv_view, &[vm_ptr, recv, dv_addr]);
                    let rok = b.inst_results(rcall)[0];
                    let ok_flag = b.ins().icmp_imm_s(IntCC::NotEqual, rok, 0);
                    let dv_ok = b.create_block();
                    b.ins().brif(ok_flag, dv_ok, &[], slow_call, &[]);

                    b.switch_to_block(dv_ok);
                    let dp = b.ins().load(ptr_ty, mem_trusted, dv_addr, 0);
                    let dl = b.ins().load(ptr_ty, mem_trusted, dv_addr, 8);
                    if let Some(dslot) = dv_cache_slot {
                        let dbase = b.ins().stack_addr(ptr_ty, dslot, 0);
                        b.ins().store(mem_trusted, recv, dbase, 0);
                        b.ins().store(mem_trusted, dp, dbase, 8);
                        b.ins().store(mem_trusted, dl, dbase, 16);
                    }
                    b.ins().jump(got_dv, &[dp.into(), dl.into()]);

                    b.switch_to_block(got_dv);
                    let dv_ptr = b.block_params(got_dv)[0];
                    let dv_len = b.block_params(got_dv)[1];
                    let res = if is_set {
                        let const_le = if argc >= 3 {
                            bb_const_bool[arg_base + 2]
                        } else {
                            None
                        };
                        typed_array::emit_dv_set(
                            b,
                            ptr_ty,
                            mem_plain,
                            dv_ptr,
                            dv_len,
                            arg_vals[0],
                            arg_vals[1],
                            bb_known_i32[arg_base + 1],
                            arg_vals.get(2).copied(),
                            const_le,
                            kind,
                            slow_call,
                        )
                    } else {
                        let const_le = if argc >= 2 {
                            bb_const_bool[arg_base + 1]
                        } else {
                            None
                        };
                        typed_array::emit_dv_get(
                            b,
                            ptr_ty,
                            mem_plain,
                            dv_ptr,
                            dv_len,
                            arg_vals[0],
                            arg_vals.get(1).copied(),
                            const_le,
                            kind,
                            dst_bw_only,
                            slow_call,
                        )
                    };
                    b.ins().jump(done_blk, &[res.into()]);
                }
                intrinsics::KnownBuiltin::MapGet
                | intrinsics::KnownBuiltin::MapHas
                | intrinsics::KnownBuiltin::SetHas
                | intrinsics::KnownBuiltin::SetAdd
                | intrinsics::KnownBuiltin::WeakMapGet
                | intrinsics::KnownBuiltin::WeakMapHas => {
                    let fref = match builtin {
                        intrinsics::KnownBuiltin::MapGet => h.map_get_fast,
                        intrinsics::KnownBuiltin::MapHas => h.map_has_fast,
                        intrinsics::KnownBuiltin::SetHas => h.set_has_fast,
                        intrinsics::KnownBuiltin::SetAdd => h.set_add_fast,
                        intrinsics::KnownBuiltin::WeakMapGet => h.weak_map_get_fast,
                        intrinsics::KnownBuiltin::WeakMapHas => h.weak_map_has_fast,
                        _ => unreachable!(),
                    };
                    let call = b.ins().call(fref, &[vm_ptr, recv, arg_vals[0]]);
                    let r = b.inst_results(call)[0];
                    let empty_c = b.ins().iconst(types::I64, Value::EMPTY.bits() as i64);
                    let ok = b.ins().icmp(IntCC::NotEqual, r, empty_c);
                    b.ins().brif(ok, done_blk, &[r.into()], slow_call, &[]);
                }
                intrinsics::KnownBuiltin::MapSet | intrinsics::KnownBuiltin::WeakMapSet => {
                    let fref = match builtin {
                        intrinsics::KnownBuiltin::MapSet => h.map_set_fast,
                        intrinsics::KnownBuiltin::WeakMapSet => h.weak_map_set_fast,
                        _ => unreachable!(),
                    };
                    let call = b.ins().call(fref, &[vm_ptr, recv, arg_vals[0], arg_vals[1]]);
                    let r = b.inst_results(call)[0];
                    let empty_c = b.ins().iconst(types::I64, Value::EMPTY.bits() as i64);
                    let ok = b.ins().icmp(IntCC::NotEqual, r, empty_c);
                    b.ins().brif(ok, done_blk, &[r.into()], slow_call, &[]);
                }
                intrinsics::KnownBuiltin::StrTrim | intrinsics::KnownBuiltin::StrToLower => {
                    let fref = match builtin {
                        intrinsics::KnownBuiltin::StrTrim => h.str_trim_fast,
                        intrinsics::KnownBuiltin::StrToLower => h.str_to_lower_fast,
                        _ => unreachable!(),
                    };
                    let call = b.ins().call(fref, &[vm_ptr, recv]);
                    let r = b.inst_results(call)[0];
                    let empty_c = b.ins().iconst(types::I64, Value::EMPTY.bits() as i64);
                    let ok = b.ins().icmp(IntCC::NotEqual, r, empty_c);
                    b.ins().brif(ok, done_blk, &[r.into()], slow_call, &[]);
                }
                intrinsics::KnownBuiltin::StrEndsWith => {
                    let call = b
                        .ins()
                        .call(h.str_ends_with_fast, &[vm_ptr, recv, arg_vals[0]]);
                    let r = b.inst_results(call)[0];
                    let empty_c = b.ins().iconst(types::I64, Value::EMPTY.bits() as i64);
                    let ok = b.ins().icmp(IntCC::NotEqual, r, empty_c);
                    b.ins().brif(ok, done_blk, &[r.into()], slow_call, &[]);
                }
                intrinsics::KnownBuiltin::StrStartsWith | intrinsics::KnownBuiltin::StrIndexOf => {
                    let fref = match builtin {
                        intrinsics::KnownBuiltin::StrStartsWith => h.str_starts_with_fast,
                        intrinsics::KnownBuiltin::StrIndexOf => h.str_index_of_fast,
                        _ => unreachable!(),
                    };
                    let a1 = arg_vals.get(1).copied().unwrap_or(undef_c);
                    let call = b.ins().call(fref, &[vm_ptr, recv, arg_vals[0], a1]);
                    let r = b.inst_results(call)[0];
                    let empty_c = b.ins().iconst(types::I64, Value::EMPTY.bits() as i64);
                    let ok = b.ins().icmp(IntCC::NotEqual, r, empty_c);
                    b.ins().brif(ok, done_blk, &[r.into()], slow_call, &[]);
                }
                intrinsics::KnownBuiltin::StrCharCodeAt => {
                    // Pure inline O(1) ASCII `str.charCodeAt(idx)` (0 C calls for ASCII strings!),
                    // falling back to `jit_str_char_code_at_method_fast` -> `slow_call` on non-ASCII/non-int.
                    let a0 = arg_vals.first().copied().unwrap_or(undef_c);
                    let fallback_cca = b.create_block();
                    b.set_cold_block(fallback_cca);
                    let hit_byte = b.create_block();
                    b.append_block_param(hit_byte, ptr_ty);
                    let oob_blk = b.create_block();

                    let is_str = emit_is_tag(b, recv, TAG_STR);
                    let chk_idx = b.create_block();
                    b.ins().brif(is_str, chk_idx, &[], fallback_cca, &[]);

                    b.switch_to_block(chk_idx);
                    if argc == 0 {
                        emit_inline_str_ascii_byte(
                            b,
                            ptr_ty,
                            mem_trusted,
                            vm_ptr,
                            recv,
                            zero_i32,
                            hit_byte,
                            oob_blk,
                            fallback_cca,
                        );
                    } else {
                        let is_int = emit_is_tag(b, a0, TAG_INT);
                        let is_undef = b.ins().icmp(IntCC::Equal, a0, undef_c);
                        let idx_ok = b.ins().bor(is_int, is_undef);
                        let do_extract = b.create_block();
                        b.ins().brif(idx_ok, do_extract, &[], fallback_cca, &[]);

                        b.switch_to_block(do_extract);
                        let raw_i = b.ins().ireduce(types::I32, a0);
                        let idx32 = b.ins().select(is_int, raw_i, zero_i32);
                        emit_inline_str_ascii_byte(
                            b,
                            ptr_ty,
                            mem_trusted,
                            vm_ptr,
                            recv,
                            idx32,
                            hit_byte,
                            oob_blk,
                            fallback_cca,
                        );
                    }

                    b.switch_to_block(hit_byte);
                    let ch_p = b.block_params(hit_byte)[0];
                    let ch64 = if ptr_ty == types::I64 {
                        ch_p
                    } else {
                        b.ins().uextend(types::I64, ch_p)
                    };
                    let tag_int_c = b.ins().iconst(types::I64, TAG_INT as i64);
                    let boxed_ch = b.ins().bor(ch64, tag_int_c);
                    b.ins().jump(done_blk, &[boxed_ch.into()]);

                    b.switch_to_block(oob_blk);
                    let nan_c = b.ins().iconst(types::I64, Value::NAN.bits() as i64);
                    b.ins().jump(done_blk, &[nan_c.into()]);

                    b.switch_to_block(fallback_cca);
                    let call = b
                        .ins()
                        .call(h.str_char_code_at_fast, &[vm_ptr, recv, a0]);
                    let r = b.inst_results(call)[0];
                    let empty_c = b.ins().iconst(types::I64, Value::EMPTY.bits() as i64);
                    let ok = b.ins().icmp(IntCC::NotEqual, r, empty_c);
                    b.ins().brif(ok, done_blk, &[r.into()], slow_call, &[]);
                }
                intrinsics::KnownBuiltin::StrCodePointAt
                | intrinsics::KnownBuiltin::StrCharAt
                | intrinsics::KnownBuiltin::ArrJoin => {
                    let fref = match builtin {
                        intrinsics::KnownBuiltin::StrCodePointAt => h.str_code_point_at_fast,
                        intrinsics::KnownBuiltin::StrCharAt => h.str_char_at_fast,
                        intrinsics::KnownBuiltin::ArrJoin => h.arr_join_fast,
                        _ => unreachable!(),
                    };
                    let a0 = arg_vals.first().copied().unwrap_or(undef_c);
                    let call = b.ins().call(fref, &[vm_ptr, recv, a0]);
                    let r = b.inst_results(call)[0];
                    let empty_c = b.ins().iconst(types::I64, Value::EMPTY.bits() as i64);
                    let ok = b.ins().icmp(IntCC::NotEqual, r, empty_c);
                    b.ins().brif(ok, done_blk, &[r.into()], slow_call, &[]);
                }
                intrinsics::KnownBuiltin::StrSlice | intrinsics::KnownBuiltin::StrSubstring => {
                    let fref = match builtin {
                        intrinsics::KnownBuiltin::StrSlice => h.str_slice_fast,
                        intrinsics::KnownBuiltin::StrSubstring => h.str_substring_fast,
                        _ => unreachable!(),
                    };
                    let a0 = arg_vals.first().copied().unwrap_or(undef_c);
                    let a1 = arg_vals.get(1).copied().unwrap_or(undef_c);
                    let call = b.ins().call(fref, &[vm_ptr, recv, a0, a1]);
                    let r = b.inst_results(call)[0];
                    let empty_c = b.ins().iconst(types::I64, Value::EMPTY.bits() as i64);
                    let ok = b.ins().icmp(IntCC::NotEqual, r, empty_c);
                    b.ins().brif(ok, done_blk, &[r.into()], slow_call, &[]);
                }
                intrinsics::KnownBuiltin::StrReplaceAll => {
                    let call = b.ins().call(
                        h.str_replace_all_fast,
                        &[vm_ptr, recv, arg_vals[0], arg_vals[1]],
                    );
                    let r = b.inst_results(call)[0];
                    let empty_c = b.ins().iconst(types::I64, Value::EMPTY.bits() as i64);
                    let ok = b.ins().icmp(IntCC::NotEqual, r, empty_c);
                    b.ins().brif(ok, done_blk, &[r.into()], slow_call, &[]);
                }
                intrinsics::KnownBuiltin::RegExpTest => {
                    let call = b
                        .ins()
                        .call(h.regexp_test_fast, &[vm_ptr, recv, arg_vals[0]]);
                    let r = b.inst_results(call)[0];
                    let empty_c = b.ins().iconst(types::I64, Value::EMPTY.bits() as i64);
                    let ok = b.ins().icmp(IntCC::NotEqual, r, empty_c);
                    b.ins().brif(ok, done_blk, &[r.into()], slow_call, &[]);
                }
                intrinsics::KnownBuiltin::RegExpExec => {
                    let call = b
                        .ins()
                        .call(h.regexp_exec_fast, &[vm_ptr, recv, arg_vals[0]]);
                    let r = b.inst_results(call)[0];
                    let empty_c = b.ins().iconst(types::I64, Value::EMPTY.bits() as i64);
                    let ok = b.ins().icmp(IntCC::NotEqual, r, empty_c);
                    let ok_blk = b.create_block();
                    b.ins().brif(ok, ok_blk, &[], slow_call, &[]);
                    b.switch_to_block(ok_blk);
                    on_vm_mutating_call(b);
                    b.ins().jump(done_blk, &[r.into()]);
                }
                intrinsics::KnownBuiltin::ArrPush => {
                    let call = b
                        .ins()
                        .call(h.arr_push1_fast, &[vm_ptr, recv, arg_vals[0]]);
                    let r = b.inst_results(call)[0];
                    let empty_c = b.ins().iconst(types::I64, Value::EMPTY.bits() as i64);
                    let ok = b.ins().icmp(IntCC::NotEqual, r, empty_c);
                    let ok_blk = b.create_block();
                    b.ins().brif(ok, ok_blk, &[], slow_call, &[]);
                    b.switch_to_block(ok_blk);
                    if !arr_cache.is_empty() {
                        let z = b.ins().iconst(ptr_ty, 0);
                        for ac in &arr_cache {
                            b.def_var(ac.data_var, z);
                        }
                    }
                    b.ins().jump(done_blk, &[r.into()]);
                }
                intrinsics::KnownBuiltin::ArrPop => {
                    let call = b.ins().call(h.arr_pop_fast, &[vm_ptr, recv]);
                    let r = b.inst_results(call)[0];
                    let empty_c = b.ins().iconst(types::I64, Value::EMPTY.bits() as i64);
                    let ok = b.ins().icmp(IntCC::NotEqual, r, empty_c);
                    let ok_blk = b.create_block();
                    b.ins().brif(ok, ok_blk, &[], slow_call, &[]);
                    b.switch_to_block(ok_blk);
                    if !arr_cache.is_empty() {
                        let z = b.ins().iconst(ptr_ty, 0);
                        for ac in &arr_cache {
                            b.def_var(ac.data_var, z);
                        }
                    }
                    b.ins().jump(done_blk, &[r.into()]);
                }
                intrinsics::KnownBuiltin::ArrIsArray => {
                    let call = b
                        .ins()
                        .call(h.arr_is_array_fast, &[vm_ptr, arg_vals[0]]);
                    let r = b.inst_results(call)[0];
                    emit_check_exc(b, r);
                    b.ins().jump(done_blk, &[r.into()]);
                }
                intrinsics::KnownBuiltin::ObjectKeys | intrinsics::KnownBuiltin::ReflectOwnKeys => {
                    let fref = if builtin == intrinsics::KnownBuiltin::ObjectKeys {
                        h.object_keys_fast
                    } else {
                        h.reflect_own_keys_fast
                    };
                    let call = b.ins().call(fref, &[vm_ptr, arg_vals[0]]);
                    let r = b.inst_results(call)[0];
                    let empty_c = b.ins().iconst(types::I64, Value::EMPTY.bits() as i64);
                    let ok = b.ins().icmp(IntCC::NotEqual, r, empty_c);
                    let ok_blk = b.create_block();
                    b.ins().brif(ok, ok_blk, &[], slow_call, &[]);
                    b.switch_to_block(ok_blk);
                    on_vm_mutating_call(b);
                    b.ins().jump(done_blk, &[r.into()]);
                }
                _ => {
                    let res = intrinsics::emit_math_intrinsic_boxed(
                        b, mem_plain, builtin, arg_vals, slow_call,
                    );
                    b.ins().jump(done_blk, &[res.into()]);
                }
            }
        };

        // 2. Lower every bytecode instruction to Cranelift SSA IR
        let mut terminated = true;
        let mut polled_fast_self_in_block = false;
        let mut bb_const_i32: Vec<Option<i32>> = vec![None; max_regs];
        let mut bb_const_f64: Vec<Option<f64>> = vec![None; max_regs];
        let mut bb_const_bool: Vec<Option<bool>> = vec![None; max_regs];
        let mut bb_const_prim: Vec<Option<u64>> = vec![None; max_regs];
        let mut bb_const_str_ci: Vec<Option<u32>> = vec![None; max_regs];
        let mut bb_known_i32: Vec<bool> = vec![false; max_regs];
        let mut bb_known_f64: Vec<bool> = vec![false; max_regs];
        let mut cap_read_buf: Vec<u16> = Vec::new();
        let mut cap_write_buf: Vec<u16> = Vec::new();
        let f64_ta_cache_lookup: Vec<(u16, Variable, Variable, Variable)> = ta_cache
            .iter()
            .filter(|tc| tc.hint_kind == Some(kodra_vm::TypedArrayKind::Float64))
            .map(|tc| (tc.reg, tc.obj_var, tc.ptr_var, tc.len_var))
            .collect();
        for (pc, &ins) in chunk.code.iter().enumerate() {
            if let Some(&blk) = pc_blocks.get(&pc) {
                if !terminated {
                    b.ins().jump(blk, &[]);
                }
                b.switch_to_block(blk);
                terminated = false;
                polled_fast_self_in_block = false;
                bb_const_i32.fill(None);
                bb_const_f64.fill(None);
                bb_const_bool.fill(None);
                bb_const_prim.fill(None);
                bb_const_str_ci.fill(None);
                bb_known_i32.fill(false);
                bb_known_f64.fill(false);
                if let Some(&lidx) = f64_loop_by_hdr.get(&pc) {
                    let lp = &f64_ta_loops[lidx];
                    let boxed_hdr = b.create_block();
                    b.set_cold_block(boxed_hdr);
                    f64_boxed_hdrs.insert(lp.back_pc, boxed_hdr);
                    typed_array::emit_counted_f64_ta_loop(
                        &mut b,
                        ptr_ty,
                        mem_trusted,
                        mem_plain,
                        vm_ptr,
                        h.check_interrupt,
                        h.resolve_ta_view,
                        ta_view_slot,
                        chunk,
                        lp,
                        &reg_vars,
                        &f64_ta_cache_lookup,
                        boxed_hdr,
                        pc_blocks[&lp.exit_pc],
                        exc_block,
                        &invalidate_reg,
                    );
                    b.switch_to_block(boxed_hdr);
                }
            }
            if terminated {
                continue;
            }

            // Guarded multi-op bypass: 3-step disjoint literal `.replaceAll` chain (`escapeHtml`)
            if let Some(&ra3) = chained_replace_all3.get(&pc) {
                if let Some(&after_blk) = pc_blocks.get(&(ra3.end_pc + 1)) {
                    let recv = b.use_var(reg_vars[ra3.recv_reg as usize]);
                    let fallback_blk = b.create_block();
                    b.set_cold_block(fallback_blk);
                    let run_ra3 = b.create_block();
                    let cur_ep = b.ins().load(types::I64, mem_trusted, vm_ptr, 56);
                    let exp_ep = b.ins().iconst(types::I64, expected_proto_epoch as i64);
                    let ep_ok = b.ins().icmp(IntCC::Equal, cur_ep, exp_ep);
                    let is_s = emit_is_tag(&mut b, recv, TAG_STR);
                    let fast_ok = b.ins().band(ep_ok, is_s);
                    b.ins().brif(fast_ok, run_ra3, &[], fallback_blk, &[]);

                    b.switch_to_block(run_ra3);
                    let ch_c = b.ins().iconst(types::I32, chunk_idx as i64);
                    let pk_c = b.ins().iconst(types::I32, ra3.packed_bytes as i64);
                    let r0_c = b.ins().iconst(types::I32, ra3.r0_ci as i64);
                    let r1_c = b.ins().iconst(types::I32, ra3.r1_ci as i64);
                    let r2_c = b.ins().iconst(types::I32, ra3.r2_ci as i64);
                    let call = b.ins().call(
                        h.str_replace_all3_fast,
                        &[vm_ptr, recv, ch_c, pk_c, r0_c, r1_c, r2_c],
                    );
                    let res = b.inst_results(call)[0];
                    let empty_c = b.ins().iconst(types::I64, Value::EMPTY.bits() as i64);
                    let hit = b.ins().icmp(IntCC::NotEqual, res, empty_c);
                    let hit_blk = b.create_block();
                    b.ins().brif(hit, hit_blk, &[], fallback_blk, &[]);

                    b.switch_to_block(hit_blk);
                    b.def_var(reg_vars[ra3.dst_reg as usize], res);
                    invalidate_reg(&mut b, ra3.dst_reg);
                    b.ins().jump(after_blk, &[]);

                    b.switch_to_block(fallback_blk);
                }
            }

            // Guarded multi-op bypass: pure `arr.filter(f).map(g).reduce(h, init)` (`11_closures`)
            // Calls specialized zero-intermediate-array helper (inline prop filter + inline numeric
            // add + Cranelift `"speed"` `JitFn1` map callback + Wave 4 sandbox fuel polling!).
            if let Some(&fmr) = fused_fmr.get(&pc) {
                if let Some(&after_blk) = pc_blocks.get(&(fmr.end_pc + 1)) {
                    let arr_v = b.use_var(reg_vars[fmr.arr_reg as usize]);
                    let fallback_blk = b.create_block();
                    b.set_cold_block(fallback_blk);
                    let run_fmr = b.create_block();
                    let cur_ep = b.ins().load(types::I64, mem_trusted, vm_ptr, 56);
                    let exp_ep = b.ins().iconst(types::I64, expected_proto_epoch as i64);
                    let ep_ok = b.ins().icmp(IntCC::Equal, cur_ep, exp_ep);
                    let is_o = emit_is_tag(&mut b, arr_v, TAG_OBJ);
                    let fast_ok = b.ins().band(ep_ok, is_o);
                    b.ins().brif(fast_ok, run_fmr, &[], fallback_blk, &[]);

                    b.switch_to_block(run_fmr);
                    let emit_make_cl = |b: &mut FunctionBuilder, target_idx: usize| -> ClVal {
                        let target = b.ins().iconst(types::I32, target_idx as i64);
                        if !vm.program.chunks[target_idx].upvalues.is_empty() {
                            let (cptr, vptr, max_c) = if let (Some(cslot), Some(vslot)) =
                                (uv_cells_slot, uv_vals_slot)
                            {
                                let cp = b.ins().stack_addr(ptr_ty, cslot, 0);
                                let vp = b.ins().stack_addr(ptr_ty, vslot, 0);
                                for uv in &vm.program.chunks[target_idx].upvalues {
                                    if uv.is_local {
                                        let r = uv.index as usize;
                                        let rv = b.use_var(reg_vars[r]);
                                        b.ins().store(mem_trusted, rv, vp, (r * 8) as i32);
                                    }
                                }
                                (cp, vp, b.ins().iconst(types::I32, max_regs as i64))
                            } else {
                                (zero_ptr, zero_ptr, zero_i32)
                            };
                            let c = b.ins().call(
                                h.create_closure_with_cells,
                                &[vm_ptr, target, cptr, vptr, max_c],
                            );
                            b.inst_results(c)[0]
                        } else {
                            let c = b.ins().call(h.create_closure, &[vm_ptr, target]);
                            b.inst_results(c)[0]
                        }
                    };
                    let f_v = emit_make_cl(&mut b, fmr.f_chunk as usize);
                    let g_v = emit_make_cl(&mut b, fmr.g_chunk as usize);
                    let h_v = emit_make_cl(&mut b, fmr.h_chunk as usize);
                    let init_v = match fmr.init_expr {
                        intrinsics::PureInitExpr::Int(iv) => {
                            b.ins().iconst(types::I64, Value::from_int(iv).bits() as i64)
                        }
                        intrinsics::PureInitExpr::Float(fv) => {
                            b.ins().iconst(types::I64, Value::from_f64(fv).bits() as i64)
                        }
                        intrinsics::PureInitExpr::Reg(r) => b.use_var(reg_vars[r as usize]),
                    };
                    let call = b.ins().call(
                        h.arr_filter_map_reduce_fast,
                        &[vm_ptr, arr_v, f_v, g_v, h_v, init_v],
                    );
                    let res = b.inst_results(call)[0];
                    let empty_c = b.ins().iconst(types::I64, Value::EMPTY.bits() as i64);
                    let hit = b.ins().icmp(IntCC::NotEqual, res, empty_c);
                    let hit_blk = b.create_block();
                    b.ins().brif(hit, hit_blk, &[], fallback_blk, &[]);

                    b.switch_to_block(hit_blk);
                    emit_check_exc(&mut b, res);
                    on_vm_mutating_call(&mut b);
                    b.def_var(reg_vars[fmr.dst_reg as usize], res);
                    invalidate_reg(&mut b, fmr.dst_reg);
                    b.ins().jump(after_blk, &[]);

                    b.switch_to_block(fallback_blk);
                    on_vm_mutating_call(&mut b);
                }
            }

            // Guarded 3-op bypass: `s.length > 0` on `TAG_STR` -> `s != Value::from_str_id(0)` (2 insns!)
            if let Some(&(s_reg, dst_reg)) = str_len_gt0.get(&pc) {
                if let Some(&after_blk) = pc_blocks.get(&(pc + 3)) {
                    let s_val = b.use_var(reg_vars[s_reg as usize]);
                    let is_s = emit_is_tag(&mut b, s_val, TAG_STR);
                    let fast_blk = b.create_block();
                    let fallback_blk = b.create_block();
                    b.set_cold_block(fallback_blk);
                    b.ins().brif(is_s, fast_blk, &[], fallback_blk, &[]);

                    b.switch_to_block(fast_blk);
                    let emp_c = b.ins().iconst(types::I64, Value::from_str_id(0).bits() as i64);
                    let ne = b.ins().icmp(IntCC::NotEqual, s_val, emp_c);
                    let t_c = b.ins().iconst(types::I64, Value::TRUE.bits() as i64);
                    let f_c = b.ins().iconst(types::I64, Value::FALSE.bits() as i64);
                    let res = b.ins().select(ne, t_c, f_c);
                    b.def_var(reg_vars[dst_reg as usize], res);
                    invalidate_reg(&mut b, dst_reg);
                    b.ins().jump(after_blk, &[]);

                    b.switch_to_block(fallback_blk);
                }
            }

            // Step 4A pre-read sync: reload any captured local register that already has a heap cell
            // directly from `upvalues_ptr[uv_id].Closed(val)` (zero Rust helper call!).
            if let Some(cslot) = uv_cells_slot {
                cap_read_buf.clear();
                collect_instr_read_regs(ins, &mut cap_read_buf);
                let cptr = b.ins().stack_addr(ptr_ty, cslot, 0);
                for &r in &cap_read_buf {
                    let ru = r as usize;
                    if ru < max_regs && captured_locals[ru] {
                        let uv_id = b.ins().load(types::I32, mem_trusted, cptr, (ru * 4) as i32);
                        let has_cell = b.ins().icmp_imm_s(IntCC::NotEqual, uv_id, -1);
                        let load_uv = b.create_block();
                        let after_uv = b.create_block();
                        b.ins().brif(has_cell, load_uv, &[], after_uv, &[]);
                        b.switch_to_block(load_uv);
                        let uvp = b.use_var(upvalues_ptr_var.unwrap());
                        let uv_id_p = b.ins().uextend(ptr_ty, uv_id);
                        let uv_off = b.ins().ishl_imm_u(uv_id_p, 4);
                        let uv_addr = b.ins().iadd(uvp, uv_off);
                        let fresh = b.ins().load(types::I64, mem_trusted, uv_addr, 8);
                        b.def_var(reg_vars[ru], fresh);
                        invalidate_reg(&mut b, r);
                        b.ins().jump(after_uv, &[]);
                        b.switch_to_block(after_uv);
                    }
                }
            }

            match ins.op {
                Op::Move => {
                    let v = b.use_var(reg_vars[ins.a as usize]);
                    b.def_var(reg_vars[ins.dst as usize], v);
                    invalidate_reg(&mut b, ins.dst);
                    if let (Some(src_rc), Some(dst_rc)) = (
                        reg_obj_cache.iter().find(|rc| rc.reg == ins.a),
                        reg_obj_cache.iter().find(|rc| rc.reg == ins.dst),
                    ) {
                        let a = b.use_var(src_rc.addr_var);
                        let s = b.use_var(src_rc.shape_var);
                        b.def_var(dst_rc.addr_var, a);
                        b.def_var(dst_rc.shape_var, s);
                    }
                }
                Op::LoadUndefined => {
                    let c = b.ins().iconst(types::I64, Value::UNDEFINED.bits() as i64);
                    b.def_var(reg_vars[ins.dst as usize], c);
                    invalidate_reg(&mut b, ins.dst);
                }
                Op::LoadNull => {
                    let c = b.ins().iconst(types::I64, Value::NULL.bits() as i64);
                    b.def_var(reg_vars[ins.dst as usize], c);
                    invalidate_reg(&mut b, ins.dst);
                }
                Op::LoadBool => {
                    let v = Value::from_bool(ins.flags != 0).bits();
                    let c = b.ins().iconst(types::I64, v as i64);
                    b.def_var(reg_vars[ins.dst as usize], c);
                    invalidate_reg(&mut b, ins.dst);
                }
                Op::LoadInt => {
                    let v = Value::from_int(ins.get_i32()).bits();
                    let c = b.ins().iconst(types::I64, v as i64);
                    b.def_var(reg_vars[ins.dst as usize], c);
                    invalidate_reg(&mut b, ins.dst);
                }
                Op::LoadConst => {
                    if !deferred_str_load_pcs.contains(&pc) {
                        let ci = ins.get_u32();
                        let val = match &chunk.consts[ci as usize] {
                            kodra_bytecode::Constant::Float(f) => {
                                b.ins().iconst(types::I64, Value::from_f64(*f).bits() as i64)
                            }
                            kodra_bytecode::Constant::Str(_) => {
                                if let Some(&sv) = str_const_vars.get(&ci) {
                                    b.use_var(sv)
                                } else {
                                    let ch_c = b.ins().iconst(types::I32, chunk_idx as i64);
                                    let ci_c = b.ins().iconst(types::I32, ci as i64);
                                    let call =
                                        b.ins().call(h.load_str_const, &[vm_ptr, ch_c, ci_c]);
                                    b.inst_results(call)[0]
                                }
                            }
                            _ => {
                                let ch_c = b.ins().iconst(types::I32, chunk_idx as i64);
                                let ci_c = b.ins().iconst(types::I32, ci as i64);
                                let call = b.ins().call(h.load_const, &[vm_ptr, ch_c, ci_c]);
                                let r = b.inst_results(call)[0];
                                on_vm_mutating_call(&mut b);
                                r
                            }
                        };
                        b.def_var(reg_vars[ins.dst as usize], val);
                        invalidate_reg(&mut b, ins.dst);
                    }
                }
                Op::LoadThis => {
                    b.def_var(reg_vars[ins.dst as usize], this_val);
                    if !this_only_regs[ins.dst as usize] {
                        invalidate_reg(&mut b, ins.dst);
                    }
                }
                Op::GetGlobal => {
                    // Direct O(1) global slot load (`global_slots_ptr` at offset 24, `global_slots_len` at offset 40)
                    let atom_id = ins.get_u32();
                    let g_len = b.ins().load(ptr_ty, mem_trusted, vm_ptr, 40);
                    let idx_c = b.ins().iconst(ptr_ty, atom_id as i64);
                    let in_bounds = b.ins().icmp(IntCC::UnsignedLessThan, idx_c, g_len);
                    let load_slot = b.create_block();
                    let slow_g = b.create_block();
                    let done_g = b.create_block();
                    b.append_block_param(done_g, types::I64);
                    b.ins().brif(in_bounds, load_slot, &[], slow_g, &[]);

                    b.switch_to_block(load_slot);
                    let g_ptr = b.ins().load(ptr_ty, mem_trusted, vm_ptr, 24);
                    let g_val = b
                        .ins()
                        .load(types::I64, mem_trusted, g_ptr, (atom_id as i32) * 8);
                    let empty_c = b.ins().iconst(types::I64, Value::EMPTY.bits() as i64);
                    let is_empty = b.ins().icmp(IntCC::Equal, g_val, empty_c);
                    b.ins().brif(is_empty, slow_g, &[], done_g, &[g_val.into()]);

                    b.switch_to_block(slow_g);
                    let atom = b.ins().iconst(types::I32, atom_id as i64);
                    let site_c = b.ins().iconst(types::I64, (((chunk_idx as u64) << 32) | (pc as u64)) as i64);
                    let call = b.ins().call(h.get_global, &[vm_ptr, atom, site_c]);
                    let sres = b.inst_results(call)[0];
                    emit_check_exc(&mut b, sres);
                    on_vm_mutating_call(&mut b);
                    b.ins().jump(done_g, &[sres.into()]);

                    b.switch_to_block(done_g);
                    let res = b.block_params(done_g)[0];
                    b.def_var(reg_vars[ins.dst as usize], res);
                    invalidate_reg(&mut b, ins.dst);
                }
                Op::SetGlobal | Op::DefineGlobal => {
                    let atom = b.ins().iconst(types::I32, ins.get_u32() as i64);
                    let val = b.use_var(reg_vars[ins.dst as usize]);
                    b.ins().call(h.set_global, &[vm_ptr, atom, val]);
                }
                Op::Add => {
                    let lhs = b.use_var(reg_vars[ins.a as usize]);
                    let rhs = b.use_var(reg_vars[ins.b as usize]);
                    let const_f_rhs = bb_const_f64[ins.b as usize].filter(|f| !f.is_nan());
                    let const_f_lhs = bb_const_f64[ins.a as usize].filter(|f| !f.is_nan());
                    let lhs_f64 = bb_known_f64[ins.a as usize];
                    let rhs_f64 = bb_known_f64[ins.b as usize];
                    let both_known_i32 =
                        bb_known_i32[ins.a as usize] && bb_known_i32[ins.b as usize];
                    if lhs_f64 && rhs_f64 {
                        let lf = b.ins().bitcast(types::F64, mem_plain, lhs);
                        let rf = b.ins().bitcast(types::F64, mem_plain, rhs);
                        let sf = b.ins().fadd(lf, rf);
                        let bits = b.ins().bitcast(types::I64, mem_plain, sf);
                        b.def_var(reg_vars[ins.dst as usize], bits);
                        invalidate_reg(&mut b, ins.dst);
                    } else if const_f_rhs.is_some() || const_f_lhs.is_some() || lhs_f64 || rhs_f64 {
                        let (other, known_f_val, known_const_f) = if let Some(f) = const_f_rhs {
                            (lhs, None, Some(f))
                        } else if let Some(f) = const_f_lhs {
                            (rhs, None, Some(f))
                        } else if rhs_f64 {
                            (lhs, Some(rhs), None)
                        } else {
                            (rhs, Some(lhs), None)
                        };
                        let prim_c = b.ins().iconst(types::I64, TAG_PRIM as i64);
                        let is_num = b.ins().icmp(IntCC::UnsignedLessThan, other, prim_c);
                        let fast_f = b.create_block();
                        let slow = b.create_block();
                        let done = b.create_block();
                        b.append_block_param(done, types::I64);
                        b.ins().brif(is_num, fast_f, &[], slow, &[]);

                        b.switch_to_block(fast_f);
                        let of = emit_unbox_num_to_f64(&mut b, other);
                        let kf = if let Some(cf) = known_const_f {
                            b.ins().f64const(cf)
                        } else {
                            b.ins().bitcast(types::F64, mem_plain, known_f_val.unwrap())
                        };
                        let sf = b.ins().fadd(of, kf);
                        let bits = b.ins().bitcast(types::I64, mem_plain, sf);
                        b.ins().jump(done, &[bits.into()]);

                        b.switch_to_block(slow);
                        let call = b.ins().call(h.add, &[vm_ptr, lhs, rhs]);
                        let sres = b.inst_results(call)[0];
                        emit_check_exc(&mut b, sres);
                        on_vm_mutating_call(&mut b);
                        b.ins().jump(done, &[sres.into()]);

                        b.switch_to_block(done);
                        let res = b.block_params(done)[0];
                        b.def_var(reg_vars[ins.dst as usize], res);
                        invalidate_reg(&mut b, ins.dst);
                    } else if both_known_i32 {
                        let li = b.ins().ireduce(types::I32, lhs);
                        let ri = b.ins().ireduce(types::I32, rhs);
                        if bitwise_only_regs[ins.dst as usize] {
                            let sum = b.ins().iadd(li, ri);
                            let boxed = emit_box_int(&mut b, sum);
                            b.def_var(reg_vars[ins.dst as usize], boxed);
                            invalidate_reg(&mut b, ins.dst);
                        } else {
                            let ovf_f = b.create_block();
                            let done = b.create_block();
                            b.append_block_param(done, types::I64);
                            let (sum, ovf) = b.ins().sadd_overflow(li, ri);
                            let boxed = emit_box_int(&mut b, sum);
                            b.ins().brif(ovf, ovf_f, &[], done, &[boxed.into()]);

                            b.switch_to_block(ovf_f);
                            let lf = b.ins().fcvt_from_sint(types::F64, li);
                            let rf = b.ins().fcvt_from_sint(types::F64, ri);
                            let sf = b.ins().fadd(lf, rf);
                            let bits = b.ins().bitcast(types::I64, mem_plain, sf);
                            b.ins().jump(done, &[bits.into()]);

                            b.switch_to_block(done);
                            let res = b.block_params(done)[0];
                            b.def_var(reg_vars[ins.dst as usize], res);
                            invalidate_reg(&mut b, ins.dst);
                        }
                    } else {
                        let both_i = emit_both_int(&mut b, lhs, rhs);
                        let fast_i = b.create_block();
                        let chk_num = b.create_block();
                        let fast_f = b.create_block();
                        let slow = b.create_block();
                        let done = b.create_block();
                        b.append_block_param(done, types::I64);
                        b.ins().brif(both_i, fast_i, &[], chk_num, &[]);

                        b.switch_to_block(fast_i);
                        let li = b.ins().ireduce(types::I32, lhs);
                        let ri = b.ins().ireduce(types::I32, rhs);
                        if bitwise_only_regs[ins.dst as usize] {
                            let sum = b.ins().iadd(li, ri);
                            let boxed = emit_box_int(&mut b, sum);
                            b.ins().jump(done, &[boxed.into()]);
                        } else {
                            let (sum, ovf) = b.ins().sadd_overflow(li, ri);
                            let boxed = emit_box_int(&mut b, sum);
                            b.ins().brif(ovf, fast_f, &[], done, &[boxed.into()]);
                        }

                        b.switch_to_block(chk_num);
                        let both_n = emit_both_num(&mut b, lhs, rhs);
                        b.ins().brif(both_n, fast_f, &[], slow, &[]);

                        b.switch_to_block(fast_f);
                        let lf = emit_unbox_num_to_f64(&mut b, lhs);
                        let rf = emit_unbox_num_to_f64(&mut b, rhs);
                        let sf = b.ins().fadd(lf, rf);
                        let bits = b.ins().bitcast(types::I64, mem_plain, sf);
                        b.ins().jump(done, &[bits.into()]);

                        b.switch_to_block(slow);
                        let call = b.ins().call(h.add, &[vm_ptr, lhs, rhs]);
                        let sres = b.inst_results(call)[0];
                        emit_check_exc(&mut b, sres);
                        on_vm_mutating_call(&mut b);
                        b.ins().jump(done, &[sres.into()]);

                        b.switch_to_block(done);
                        let res = b.block_params(done)[0];
                        b.def_var(reg_vars[ins.dst as usize], res);
                        invalidate_reg(&mut b, ins.dst);
                    }
                }
                Op::AddIntImm => {
                    let lhs = b.use_var(reg_vars[ins.a as usize]);
                    let imm = ins.b as i16 as i32;
                    if bb_known_i32[ins.a as usize] {
                        let li = b.ins().ireduce(types::I32, lhs);
                        let ri = b.ins().iconst(types::I32, imm as i64);
                        if bitwise_only_regs[ins.dst as usize] {
                            let sum = b.ins().iadd(li, ri);
                            let boxed = emit_box_int(&mut b, sum);
                            b.def_var(reg_vars[ins.dst as usize], boxed);
                            invalidate_reg(&mut b, ins.dst);
                        } else {
                            let ovf_f = b.create_block();
                            let done = b.create_block();
                            b.append_block_param(done, types::I64);
                            let (sum, ovf) = b.ins().sadd_overflow(li, ri);
                            let boxed = emit_box_int(&mut b, sum);
                            b.ins().brif(ovf, ovf_f, &[], done, &[boxed.into()]);

                            b.switch_to_block(ovf_f);
                            let lf = b.ins().fcvt_from_sint(types::F64, li);
                            let rf = b.ins().f64const(imm as f64);
                            let sf = b.ins().fadd(lf, rf);
                            let bits = b.ins().bitcast(types::I64, mem_plain, sf);
                            b.ins().jump(done, &[bits.into()]);

                            b.switch_to_block(done);
                            let res = b.block_params(done)[0];
                            b.def_var(reg_vars[ins.dst as usize], res);
                            invalidate_reg(&mut b, ins.dst);
                        }
                    } else {
                        let is_i = emit_is_tag(&mut b, lhs, TAG_INT);
                        let fast_i = b.create_block();
                        let chk_f = b.create_block();
                        let fast_f = b.create_block();
                        let slow = b.create_block();
                        let done = b.create_block();
                        b.append_block_param(done, types::I64);
                        b.ins().brif(is_i, fast_i, &[], chk_f, &[]);

                        b.switch_to_block(fast_i);
                        let li = b.ins().ireduce(types::I32, lhs);
                        let ri = b.ins().iconst(types::I32, imm as i64);
                        if bitwise_only_regs[ins.dst as usize] {
                            let sum = b.ins().iadd(li, ri);
                            let boxed = emit_box_int(&mut b, sum);
                            b.ins().jump(done, &[boxed.into()]);
                        } else {
                            let (sum, ovf) = b.ins().sadd_overflow(li, ri);
                            let boxed = emit_box_int(&mut b, sum);
                            b.ins().brif(ovf, fast_f, &[], done, &[boxed.into()]);
                        }

                        b.switch_to_block(chk_f);
                        let tag_c = b.ins().iconst(types::I64, TAG_INT as i64);
                        let is_f = b.ins().icmp(IntCC::UnsignedLessThan, lhs, tag_c);
                        b.ins().brif(is_f, fast_f, &[], slow, &[]);

                        b.switch_to_block(fast_f);
                        let lf = emit_unbox_num_to_f64(&mut b, lhs);
                        let rf = b.ins().f64const(imm as f64);
                        let sf = b.ins().fadd(lf, rf);
                        let bits = b.ins().bitcast(types::I64, mem_plain, sf);
                        b.ins().jump(done, &[bits.into()]);

                        b.switch_to_block(slow);
                        let imm_val = b
                            .ins()
                            .iconst(types::I64, Value::from_int(imm).bits() as i64);
                        let call = b.ins().call(h.add, &[vm_ptr, lhs, imm_val]);
                        let sres = b.inst_results(call)[0];
                        emit_check_exc(&mut b, sres);
                        on_vm_mutating_call(&mut b);
                        b.ins().jump(done, &[sres.into()]);

                        b.switch_to_block(done);
                        let res = b.block_params(done)[0];
                        b.def_var(reg_vars[ins.dst as usize], res);
                        invalidate_reg(&mut b, ins.dst);
                    }
                }
                Op::Inc | Op::Dec => {
                    let delta = if ins.op == Op::Inc { 1i64 } else { -1i64 };
                    let cur = b.use_var(reg_vars[ins.dst as usize]);
                    let is_i = emit_is_tag(&mut b, cur, TAG_INT);
                    let fast_i = b.create_block();
                    let chk_f = b.create_block();
                    let fast_f = b.create_block();
                    let slow = b.create_block();
                    let done = b.create_block();
                    b.append_block_param(done, types::I64);
                    b.ins().brif(is_i, fast_i, &[], chk_f, &[]);

                    b.switch_to_block(fast_i);
                    let ci = b.ins().ireduce(types::I32, cur);
                    let dc = b.ins().iconst(types::I32, delta);
                    let (next_i, ovf) = b.ins().sadd_overflow(ci, dc);
                    let boxed = emit_box_int(&mut b, next_i);
                    b.ins().brif(ovf, fast_f, &[], done, &[boxed.into()]);

                    b.switch_to_block(chk_f);
                    let tag_c = b.ins().iconst(types::I64, TAG_INT as i64);
                    let is_f = b.ins().icmp(IntCC::UnsignedLessThan, cur, tag_c);
                    b.ins().brif(is_f, fast_f, &[], slow, &[]);

                    b.switch_to_block(fast_f);
                    let cf = emit_unbox_num_to_f64(&mut b, cur);
                    let df = b.ins().f64const(delta as f64);
                    let nf = b.ins().fadd(cf, df);
                    let nbits = b.ins().bitcast(types::I64, mem_plain, nf);
                    b.ins().jump(done, &[nbits.into()]);

                    b.switch_to_block(slow);
                    b.set_cold_block(slow);
                    let dc = b.ins().iconst(types::I32, delta);
                    let call = b.ins().call(h.inc_dec, &[vm_ptr, cur, dc]);
                    let sres = b.inst_results(call)[0];
                    emit_check_exc(&mut b, sres);
                    on_vm_mutating_call(&mut b);
                    b.ins().jump(done, &[sres.into()]);

                    b.switch_to_block(done);
                    let res = b.block_params(done)[0];
                    b.def_var(reg_vars[ins.dst as usize], res);
                    invalidate_reg(&mut b, ins.dst);
                }
                Op::Sub => {
                    let lhs = b.use_var(reg_vars[ins.a as usize]);
                    let rhs = b.use_var(reg_vars[ins.b as usize]);
                    let const_f_rhs = bb_const_f64[ins.b as usize].filter(|f| !f.is_nan());
                    let const_f_lhs = bb_const_f64[ins.a as usize].filter(|f| !f.is_nan());
                    let lhs_f64 = bb_known_f64[ins.a as usize];
                    let rhs_f64 = bb_known_f64[ins.b as usize];
                    let both_known_i32 =
                        bb_known_i32[ins.a as usize] && bb_known_i32[ins.b as usize];
                    if lhs_f64 && rhs_f64 {
                        let lf = b.ins().bitcast(types::F64, mem_plain, lhs);
                        let rf = b.ins().bitcast(types::F64, mem_plain, rhs);
                        let df = b.ins().fsub(lf, rf);
                        let bits = b.ins().bitcast(types::I64, mem_plain, df);
                        b.def_var(reg_vars[ins.dst as usize], bits);
                        invalidate_reg(&mut b, ins.dst);
                    } else if const_f_rhs.is_some() || const_f_lhs.is_some() || lhs_f64 || rhs_f64 {
                        let (other, known_f_val, known_const_f, const_is_lhs) =
                            if let Some(f) = const_f_rhs {
                                (lhs, None, Some(f), false)
                            } else if let Some(f) = const_f_lhs {
                                (rhs, None, Some(f), true)
                            } else if rhs_f64 {
                                (lhs, Some(rhs), None, false)
                            } else {
                                (rhs, Some(lhs), None, true)
                            };
                        let prim_c = b.ins().iconst(types::I64, TAG_PRIM as i64);
                        let is_num = b.ins().icmp(IntCC::UnsignedLessThan, other, prim_c);
                        let fast_f = b.create_block();
                        let slow = b.create_block();
                        let done = b.create_block();
                        b.append_block_param(done, types::I64);
                        b.ins().brif(is_num, fast_f, &[], slow, &[]);

                        b.switch_to_block(fast_f);
                        let of = emit_unbox_num_to_f64(&mut b, other);
                        let kf = if let Some(cf) = known_const_f {
                            b.ins().f64const(cf)
                        } else {
                            b.ins().bitcast(types::F64, mem_plain, known_f_val.unwrap())
                        };
                        let df = if const_is_lhs {
                            b.ins().fsub(kf, of)
                        } else {
                            b.ins().fsub(of, kf)
                        };
                        let bits = b.ins().bitcast(types::I64, mem_plain, df);
                        b.ins().jump(done, &[bits.into()]);

                        b.switch_to_block(slow);
                        let call = b.ins().call(h.sub, &[vm_ptr, lhs, rhs]);
                        let sres = b.inst_results(call)[0];
                        emit_check_exc(&mut b, sres);
                        on_vm_mutating_call(&mut b);
                        let sf = emit_unbox_num_to_f64(&mut b, sres);
                        let sbits = b.ins().bitcast(types::I64, mem_plain, sf);
                        b.ins().jump(done, &[sbits.into()]);

                        b.switch_to_block(done);
                        let res = b.block_params(done)[0];
                        b.def_var(reg_vars[ins.dst as usize], res);
                        invalidate_reg(&mut b, ins.dst);
                    } else if both_known_i32 {
                        let li = b.ins().ireduce(types::I32, lhs);
                        let ri = b.ins().ireduce(types::I32, rhs);
                        if bitwise_only_regs[ins.dst as usize] {
                            let diff = b.ins().isub(li, ri);
                            let boxed = emit_box_int(&mut b, diff);
                            b.def_var(reg_vars[ins.dst as usize], boxed);
                            invalidate_reg(&mut b, ins.dst);
                        } else {
                            let ovf_f = b.create_block();
                            let done = b.create_block();
                            b.append_block_param(done, types::I64);
                            let (diff, ovf) = b.ins().ssub_overflow(li, ri);
                            let boxed = emit_box_int(&mut b, diff);
                            b.ins().brif(ovf, ovf_f, &[], done, &[boxed.into()]);

                            b.switch_to_block(ovf_f);
                            let lf = b.ins().fcvt_from_sint(types::F64, li);
                            let rf = b.ins().fcvt_from_sint(types::F64, ri);
                            let df = b.ins().fsub(lf, rf);
                            let bits = b.ins().bitcast(types::I64, mem_plain, df);
                            b.ins().jump(done, &[bits.into()]);

                            b.switch_to_block(done);
                            let res = b.block_params(done)[0];
                            b.def_var(reg_vars[ins.dst as usize], res);
                            invalidate_reg(&mut b, ins.dst);
                        }
                    } else {
                        let both_i = emit_both_int(&mut b, lhs, rhs);
                        let fast_i = b.create_block();
                        let chk_num = b.create_block();
                        let fast_f = b.create_block();
                        let slow = b.create_block();
                        let done = b.create_block();
                        b.append_block_param(done, types::I64);
                        b.ins().brif(both_i, fast_i, &[], chk_num, &[]);

                        b.switch_to_block(fast_i);
                        let li = b.ins().ireduce(types::I32, lhs);
                        let ri = b.ins().ireduce(types::I32, rhs);
                        if bitwise_only_regs[ins.dst as usize] {
                            let diff = b.ins().isub(li, ri);
                            let boxed = emit_box_int(&mut b, diff);
                            b.ins().jump(done, &[boxed.into()]);
                        } else {
                            let (diff, ovf) = b.ins().ssub_overflow(li, ri);
                            let boxed = emit_box_int(&mut b, diff);
                            b.ins().brif(ovf, fast_f, &[], done, &[boxed.into()]);
                        }

                        b.switch_to_block(chk_num);
                        let both_n = emit_both_num(&mut b, lhs, rhs);
                        b.ins().brif(both_n, fast_f, &[], slow, &[]);

                        b.switch_to_block(fast_f);
                        let lf = emit_unbox_num_to_f64(&mut b, lhs);
                        let rf = emit_unbox_num_to_f64(&mut b, rhs);
                        let df = b.ins().fsub(lf, rf);
                        let bits = b.ins().bitcast(types::I64, mem_plain, df);
                        b.ins().jump(done, &[bits.into()]);

                        b.switch_to_block(slow);
                        let call = b.ins().call(h.sub, &[vm_ptr, lhs, rhs]);
                        let sres = b.inst_results(call)[0];
                        emit_check_exc(&mut b, sres);
                        on_vm_mutating_call(&mut b);
                        b.ins().jump(done, &[sres.into()]);

                        b.switch_to_block(done);
                        let res = b.block_params(done)[0];
                        b.def_var(reg_vars[ins.dst as usize], res);
                        invalidate_reg(&mut b, ins.dst);
                    }
                }
                Op::Mul => {
                    let lhs = b.use_var(reg_vars[ins.a as usize]);
                    let rhs = b.use_var(reg_vars[ins.b as usize]);
                    let const_f_rhs = bb_const_f64[ins.b as usize].filter(|f| !f.is_nan());
                    let const_f_lhs = bb_const_f64[ins.a as usize].filter(|f| !f.is_nan());
                    let lhs_f64 = bb_known_f64[ins.a as usize];
                    let rhs_f64 = bb_known_f64[ins.b as usize];
                    let both_known_i32 =
                        bb_known_i32[ins.a as usize] && bb_known_i32[ins.b as usize];
                    if lhs_f64 && rhs_f64 {
                        let lf = b.ins().bitcast(types::F64, mem_plain, lhs);
                        let rf = b.ins().bitcast(types::F64, mem_plain, rhs);
                        let pf = b.ins().fmul(lf, rf);
                        let bits = b.ins().bitcast(types::I64, mem_plain, pf);
                        b.def_var(reg_vars[ins.dst as usize], bits);
                        invalidate_reg(&mut b, ins.dst);
                    } else if const_f_rhs.is_some() || const_f_lhs.is_some() || lhs_f64 || rhs_f64 {
                        let (other, known_f_val, known_const_f) = if let Some(f) = const_f_rhs {
                            (lhs, None, Some(f))
                        } else if let Some(f) = const_f_lhs {
                            (rhs, None, Some(f))
                        } else if rhs_f64 {
                            (lhs, Some(rhs), None)
                        } else {
                            (rhs, Some(lhs), None)
                        };
                        let prim_c = b.ins().iconst(types::I64, TAG_PRIM as i64);
                        let is_num = b.ins().icmp(IntCC::UnsignedLessThan, other, prim_c);
                        let fast_f = b.create_block();
                        let slow = b.create_block();
                        let done = b.create_block();
                        b.append_block_param(done, types::I64);
                        b.ins().brif(is_num, fast_f, &[], slow, &[]);

                        b.switch_to_block(fast_f);
                        let of = emit_unbox_num_to_f64(&mut b, other);
                        let kf = if let Some(cf) = known_const_f {
                            b.ins().f64const(cf)
                        } else {
                            b.ins().bitcast(types::F64, mem_plain, known_f_val.unwrap())
                        };
                        let pf = b.ins().fmul(of, kf);
                        let bits = b.ins().bitcast(types::I64, mem_plain, pf);
                        b.ins().jump(done, &[bits.into()]);

                        b.switch_to_block(slow);
                        let call = b.ins().call(h.mul, &[vm_ptr, lhs, rhs]);
                        let sres = b.inst_results(call)[0];
                        emit_check_exc(&mut b, sres);
                        on_vm_mutating_call(&mut b);
                        let sf = emit_unbox_num_to_f64(&mut b, sres);
                        let sbits = b.ins().bitcast(types::I64, mem_plain, sf);
                        b.ins().jump(done, &[sbits.into()]);

                        b.switch_to_block(done);
                        let res = b.block_params(done)[0];
                        b.def_var(reg_vars[ins.dst as usize], res);
                        invalidate_reg(&mut b, ins.dst);
                    } else if both_known_i32 {
                        let li = b.ins().ireduce(types::I32, lhs);
                        let ri = b.ins().ireduce(types::I32, rhs);
                        let ovf_f = b.create_block();
                        let done = b.create_block();
                        b.append_block_param(done, types::I64);
                        let (prod, ovf) = b.ins().smul_overflow(li, ri);
                        let is_z = b.ins().icmp_imm_s(IntCC::Equal, prod, 0);
                        let ored_i = b.ins().bor(li, ri);
                        let any_neg = b.ins().icmp_imm_s(IntCC::SignedLessThan, ored_i, 0);
                        let neg_zero = b.ins().band(is_z, any_neg);
                        let need_f = b.ins().bor(ovf, neg_zero);
                        let boxed = emit_box_int(&mut b, prod);
                        b.ins().brif(need_f, ovf_f, &[], done, &[boxed.into()]);

                        b.switch_to_block(ovf_f);
                        let lf = b.ins().fcvt_from_sint(types::F64, li);
                        let rf = b.ins().fcvt_from_sint(types::F64, ri);
                        let pf = b.ins().fmul(lf, rf);
                        let bits = b.ins().bitcast(types::I64, mem_plain, pf);
                        b.ins().jump(done, &[bits.into()]);

                        b.switch_to_block(done);
                        let res = b.block_params(done)[0];
                        b.def_var(reg_vars[ins.dst as usize], res);
                        invalidate_reg(&mut b, ins.dst);
                    } else {
                        let both_i = emit_both_int(&mut b, lhs, rhs);
                        let fast_i = b.create_block();
                        let chk_num = b.create_block();
                        let fast_f = b.create_block();
                        let slow = b.create_block();
                        let done = b.create_block();
                        b.append_block_param(done, types::I64);
                        b.ins().brif(both_i, fast_i, &[], chk_num, &[]);

                        b.switch_to_block(fast_i);
                        let li = b.ins().ireduce(types::I32, lhs);
                        let ri = b.ins().ireduce(types::I32, rhs);
                        let (prod, ovf) = b.ins().smul_overflow(li, ri);
                        let is_z = b.ins().icmp_imm_s(IntCC::Equal, prod, 0);
                        let ored_i = b.ins().bor(li, ri);
                        let any_neg = b.ins().icmp_imm_s(IntCC::SignedLessThan, ored_i, 0);
                        let neg_zero = b.ins().band(is_z, any_neg);
                        let need_f = b.ins().bor(ovf, neg_zero);
                        let boxed = emit_box_int(&mut b, prod);
                        b.ins().brif(need_f, fast_f, &[], done, &[boxed.into()]);

                        b.switch_to_block(chk_num);
                        let both_n = emit_both_num(&mut b, lhs, rhs);
                        b.ins().brif(both_n, fast_f, &[], slow, &[]);

                        b.switch_to_block(fast_f);
                        let lf = emit_unbox_num_to_f64(&mut b, lhs);
                        let rf = emit_unbox_num_to_f64(&mut b, rhs);
                        let pf = b.ins().fmul(lf, rf);
                        let bits = b.ins().bitcast(types::I64, mem_plain, pf);
                        b.ins().jump(done, &[bits.into()]);

                        b.switch_to_block(slow);
                        let call = b.ins().call(h.mul, &[vm_ptr, lhs, rhs]);
                        let sres = b.inst_results(call)[0];
                        emit_check_exc(&mut b, sres);
                        on_vm_mutating_call(&mut b);
                        b.ins().jump(done, &[sres.into()]);

                        b.switch_to_block(done);
                        let res = b.block_params(done)[0];
                        b.def_var(reg_vars[ins.dst as usize], res);
                        invalidate_reg(&mut b, ins.dst);
                    }
                }
                Op::Div => {
                    let lhs = b.use_var(reg_vars[ins.a as usize]);
                    let rhs = b.use_var(reg_vars[ins.b as usize]);
                    let both_n = emit_both_num(&mut b, lhs, rhs);
                    let fast_f = b.create_block();
                    let slow = b.create_block();
                    let done = b.create_block();
                    b.append_block_param(done, types::I64);
                    b.ins().brif(both_n, fast_f, &[], slow, &[]);

                    b.switch_to_block(fast_f);
                    let lf = emit_unbox_num_to_f64(&mut b, lhs);
                    let rf = emit_unbox_num_to_f64(&mut b, rhs);
                    let qf = b.ins().fdiv(lf, rf);
                    let bits = b.ins().bitcast(types::I64, mem_plain, qf);
                    b.ins().jump(done, &[bits.into()]);

                    b.switch_to_block(slow);
                    let call = b.ins().call(h.div, &[vm_ptr, lhs, rhs]);
                    let sres = b.inst_results(call)[0];
                    emit_check_exc(&mut b, sres);
                    on_vm_mutating_call(&mut b);
                    b.ins().jump(done, &[sres.into()]);

                    b.switch_to_block(done);
                    let res = b.block_params(done)[0];
                    b.def_var(reg_vars[ins.dst as usize], res);
                    invalidate_reg(&mut b, ins.dst);
                }
                Op::Mod => {
                    // Inline `srem` / magic-multiply fast path for non-negative `i32` dividend & positive `i32` divisor!
                    let lhs = b.use_var(reg_vars[ins.a as usize]);
                    let rhs = b.use_var(reg_vars[ins.b as usize]);
                    let const_div = bb_const_i32[ins.b as usize].filter(|&d| d > 0);
                    let fast_mod = b.create_block();
                    let slow = b.create_block();
                    let done = b.create_block();
                    b.append_block_param(done, types::I64);

                    if let Some(d) = const_div {
                        let is_i = emit_is_tag(&mut b, lhs, TAG_INT);
                        let chk_pos = b.create_block();
                        b.ins().brif(is_i, chk_pos, &[], slow, &[]);

                        b.switch_to_block(chk_pos);
                        let li = b.ins().ireduce(types::I32, lhs);
                        let l_ok = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, li, 0);
                        b.ins().brif(l_ok, fast_mod, &[], slow, &[]);

                        b.switch_to_block(fast_mod);
                        let rem = pic::emit_fast_pos_mod_const(&mut b, li, d);
                        let boxed = emit_box_int(&mut b, rem);
                        b.ins().jump(done, &[boxed.into()]);
                    } else {
                        let both_i = emit_both_int(&mut b, lhs, rhs);
                        let chk_pos = b.create_block();
                        b.ins().brif(both_i, chk_pos, &[], slow, &[]);

                        b.switch_to_block(chk_pos);
                        let li = b.ins().ireduce(types::I32, lhs);
                        let ri = b.ins().ireduce(types::I32, rhs);
                        let l_ok = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, li, 0);
                        let r_ok = b.ins().icmp_imm_s(IntCC::SignedGreaterThan, ri, 0);
                        let ok = b.ins().band(l_ok, r_ok);
                        b.ins().brif(ok, fast_mod, &[], slow, &[]);

                        b.switch_to_block(fast_mod);
                        let rem = b.ins().srem(li, ri);
                        let boxed = emit_box_int(&mut b, rem);
                        b.ins().jump(done, &[boxed.into()]);
                    }

                    b.switch_to_block(slow);
                    let call = b.ins().call(h.rem, &[vm_ptr, lhs, rhs]);
                    let sres = b.inst_results(call)[0];
                    emit_check_exc(&mut b, sres);
                    on_vm_mutating_call(&mut b);
                    b.ins().jump(done, &[sres.into()]);

                    b.switch_to_block(done);
                    let res = b.block_params(done)[0];
                    b.def_var(reg_vars[ins.dst as usize], res);
                    invalidate_reg(&mut b, ins.dst);
                }
                Op::BitAnd | Op::BitOr | Op::BitXor | Op::Shl | Op::Shr | Op::Ushr => {
                    let lhs = b.use_var(reg_vars[ins.a as usize]);
                    let rhs = b.use_var(reg_vars[ins.b as usize]);
                    let dst_bw_only = bitwise_only_regs[ins.dst as usize];
                    let emit_bitop = |b: &mut FunctionBuilder, li: ClVal, ri: ClVal| -> ClVal {
                        let mask = b.ins().band_imm_u(ri, 31);
                        match ins.op {
                            Op::BitAnd => {
                                let v = b.ins().band(li, ri);
                                emit_box_int(b, v)
                            }
                            Op::BitOr => {
                                let v = b.ins().bor(li, ri);
                                emit_box_int(b, v)
                            }
                            Op::BitXor => {
                                let v = b.ins().bxor(li, ri);
                                emit_box_int(b, v)
                            }
                            Op::Shl => {
                                let v = b.ins().ishl(li, mask);
                                emit_box_int(b, v)
                            }
                            Op::Shr => {
                                let v = b.ins().sshr(li, mask);
                                emit_box_int(b, v)
                            }
                            Op::Ushr => {
                                let u = b.ins().ushr(li, mask);
                                typed_array::emit_box_u32(b, u, mem_plain, dst_bw_only)
                            }
                            _ => unreachable!(),
                        }
                    };

                    if bb_known_i32[ins.a as usize] && bb_known_i32[ins.b as usize] {
                        let li = b.ins().ireduce(types::I32, lhs);
                        let ri = b.ins().ireduce(types::I32, rhs);
                        let r_fast = emit_bitop(&mut b, li, ri);
                        b.def_var(reg_vars[ins.dst as usize], r_fast);
                        invalidate_reg(&mut b, ins.dst);
                    } else {
                        let both_i = emit_both_int(&mut b, lhs, rhs);
                        let fast_i = b.create_block();
                        let chk_num = b.create_block();
                        let fast_num = b.create_block();
                        let slow = b.create_block();
                        b.set_cold_block(slow);
                        let done = b.create_block();
                        b.append_block_param(done, types::I64);
                        b.ins().brif(both_i, fast_i, &[], chk_num, &[]);

                        b.switch_to_block(fast_i);
                        let li = b.ins().ireduce(types::I32, lhs);
                        let ri = b.ins().ireduce(types::I32, rhs);
                        let r_fast = emit_bitop(&mut b, li, ri);
                        b.ins().jump(done, &[r_fast.into()]);

                        b.switch_to_block(chk_num);
                        let both_n = emit_both_num(&mut b, lhs, rhs);
                        b.ins().brif(both_n, fast_num, &[], slow, &[]);

                        b.switch_to_block(fast_num);
                        let li_n = typed_array::emit_num_to_wrap_i32(
                            &mut b,
                            lhs,
                            bb_known_i32[ins.a as usize],
                            mem_plain,
                            slow,
                        );
                        let ri_n = typed_array::emit_num_to_wrap_i32(
                            &mut b,
                            rhs,
                            bb_known_i32[ins.b as usize],
                            mem_plain,
                            slow,
                        );
                        let r_num = emit_bitop(&mut b, li_n, ri_n);
                        b.ins().jump(done, &[r_num.into()]);

                        b.switch_to_block(slow);
                        let c1 = b.ins().call(h.to_i32, &[vm_ptr, lhs]);
                        let li2 = b.inst_results(c1)[0];
                        let c2 = b.ins().call(h.to_i32, &[vm_ptr, rhs]);
                        let ri2 = b.inst_results(c2)[0];
                        let r_slow = emit_bitop(&mut b, li2, ri2);
                        b.ins().jump(done, &[r_slow.into()]);

                        b.switch_to_block(done);
                        let res = b.block_params(done)[0];
                        b.def_var(reg_vars[ins.dst as usize], res);
                        invalidate_reg(&mut b, ins.dst);
                    }
                }
                Op::Neg => {
                    // Inline f64 & i32 negation (preserving `-0.0` and `-i32::MIN` as `f64`!)
                    let v = b.use_var(reg_vars[ins.a as usize]);
                    let tag_c = b.ins().iconst(types::I64, TAG_INT as i64);
                    let is_f = b.ins().icmp(IntCC::UnsignedLessThan, v, tag_c);
                    let fast_f = b.create_block();
                    let chk_i = b.create_block();
                    let fast_i = b.create_block();
                    let slow = b.create_block();
                    let done = b.create_block();
                    b.append_block_param(done, types::I64);
                    b.ins().brif(is_f, fast_f, &[], chk_i, &[]);

                    b.switch_to_block(fast_f);
                    let fv = b.ins().bitcast(types::F64, mem_plain, v);
                    let nf = b.ins().fneg(fv);
                    let bits = b.ins().bitcast(types::I64, mem_plain, nf);
                    b.ins().jump(done, &[bits.into()]);

                    b.switch_to_block(chk_i);
                    let is_i = emit_is_tag(&mut b, v, TAG_INT);
                    b.ins().brif(is_i, fast_i, &[], slow, &[]);

                    b.switch_to_block(fast_i);
                    let vi = b.ins().ireduce(types::I32, v);
                    let z = b.ins().iconst(types::I32, 0);
                    let (ni, ovf) = b.ins().ssub_overflow(z, vi);
                    let is_z = b.ins().icmp_imm_s(IntCC::Equal, vi, 0);
                    let need_f = b.ins().bor(ovf, is_z);
                    let boxed = emit_box_int(&mut b, ni);
                    let int_to_f = b.create_block();
                    b.ins().brif(need_f, int_to_f, &[], done, &[boxed.into()]);

                    b.switch_to_block(int_to_f);
                    let fv = b.ins().fcvt_from_sint(types::F64, vi);
                    let nf = b.ins().fneg(fv);
                    let bits = b.ins().bitcast(types::I64, mem_plain, nf);
                    b.ins().jump(done, &[bits.into()]);

                    b.switch_to_block(slow);
                    b.set_cold_block(slow);
                    let call = b.ins().call(h.neg_slow, &[vm_ptr, v]);
                    let sres = b.inst_results(call)[0];
                    emit_check_exc(&mut b, sres);
                    on_vm_mutating_call(&mut b);
                    b.ins().jump(done, &[sres.into()]);

                    b.switch_to_block(done);
                    let res = b.block_params(done)[0];
                    b.def_var(reg_vars[ins.dst as usize], res);
                    invalidate_reg(&mut b, ins.dst);
                }
                Op::ToNumber => {
                    let v = b.use_var(reg_vars[ins.a as usize]);
                    let prim_c = b.ins().iconst(types::I64, TAG_PRIM as i64);
                    let is_num = b.ins().icmp(IntCC::UnsignedLessThan, v, prim_c);
                    let slow = b.create_block();
                    let done = b.create_block();
                    b.append_block_param(done, types::I64);
                    b.ins().brif(is_num, done, &[v.into()], slow, &[]);

                    b.switch_to_block(slow);
                    let call = b.ins().call(h.to_f64, &[vm_ptr, v]);
                    let fv = b.inst_results(call)[0];
                    let bits = b.ins().bitcast(types::I64, mem_plain, fv);
                    b.ins().jump(done, &[bits.into()]);

                    b.switch_to_block(done);
                    let res = b.block_params(done)[0];
                    b.def_var(reg_vars[ins.dst as usize], res);
                    invalidate_reg(&mut b, ins.dst);
                }
                Op::Not => {
                    if let Some(&sid) = sroa_plan.truthy_or_coercible_at.get(&pc) {
                        let f_c = b.ins().iconst(types::I64, Value::FALSE.bits() as i64);
                        if let Some(fb_var) = sroa_fallback_vars[sid] {
                            let fb_v = b.use_var(fb_var);
                            let is_virt = b.ins().icmp(IntCC::Equal, fb_v, empty_val_c);
                            let cold = b.create_block();
                            b.set_cold_block(cold);
                            let done = b.create_block();
                            b.append_block_param(done, types::I64);
                            b.ins().brif(is_virt, done, &[f_c.into()], cold, &[]);
                            b.switch_to_block(cold);
                            let cond = emit_truthy_cond(&mut b, fb_v);
                            let t_c = b.ins().iconst(types::I64, Value::TRUE.bits() as i64);
                            let sres = b.ins().select(cond, f_c, t_c);
                            b.ins().jump(done, &[sres.into()]);
                            b.switch_to_block(done);
                            let res = b.block_params(done)[0];
                            b.def_var(reg_vars[ins.dst as usize], res);
                        } else {
                            b.def_var(reg_vars[ins.dst as usize], f_c);
                        }
                        invalidate_reg(&mut b, ins.dst);
                        continue;
                    }
                    let v = b.use_var(reg_vars[ins.a as usize]);
                    let cond = emit_truthy_cond(&mut b, v);
                    let f_c = b.ins().iconst(types::I64, Value::FALSE.bits() as i64);
                    let t_c = b.ins().iconst(types::I64, Value::TRUE.bits() as i64);
                    let res = b.ins().select(cond, f_c, t_c);
                    b.def_var(reg_vars[ins.dst as usize], res);
                    invalidate_reg(&mut b, ins.dst);
                }
                Op::BitNot => {
                    let v = b.use_var(reg_vars[ins.a as usize]);
                    let is_i = emit_is_tag(&mut b, v, TAG_INT);
                    let fast_i = b.create_block();
                    let slow = b.create_block();
                    let done = b.create_block();
                    b.append_block_param(done, types::I64);
                    b.ins().brif(is_i, fast_i, &[], slow, &[]);

                    b.switch_to_block(fast_i);
                    let i = b.ins().ireduce(types::I32, v);
                    let ni = b.ins().bnot(i);
                    let boxed = emit_box_int(&mut b, ni);
                    b.ins().jump(done, &[boxed.into()]);

                    b.switch_to_block(slow);
                    let call = b.ins().call(h.to_i32, &[vm_ptr, v]);
                    let i = b.inst_results(call)[0];
                    let ni = b.ins().bnot(i);
                    let boxed = emit_box_int(&mut b, ni);
                    b.ins().jump(done, &[boxed.into()]);

                    b.switch_to_block(done);
                    let res = b.block_params(done)[0];
                    b.def_var(reg_vars[ins.dst as usize], res);
                    invalidate_reg(&mut b, ins.dst);
                }
                Op::Typeof => {
                    // Pure inline `typeof` reading GC-rooted `vm.typeof_str_bits[0..8]` —
                    // ZERO `on_vm_mutating_call()` (keeps all loop-invariant SSA caches live!),
                    // calling `h.js_typeof` ONLY for `ObjKind::Proxy` (still non-mutating!).
                    let v = b.use_var(reg_vars[ins.a as usize]);
                    let load_idx_blk = b.create_block();
                    b.append_block_param(load_idx_blk, ptr_ty);
                    let done = b.create_block();
                    b.append_block_param(done, types::I64);

                    let prim_c = b.ins().iconst(types::I64, TAG_PRIM as i64);
                    let is_num = b.ins().icmp(IntCC::UnsignedLessThan, v, prim_c);
                    let idx_num = b.ins().iconst(ptr_ty, 3);
                    let chk_tag = b.create_block();
                    b.ins()
                        .brif(is_num, load_idx_blk, &[idx_num.into()], chk_tag, &[]);

                    b.switch_to_block(chk_tag);
                    let hi = b.ins().ushr_imm_u(v, 48);
                    let is_obj = b.ins().icmp_imm_s(IntCC::Equal, hi, (TAG_OBJ >> 48) as i64);
                    let obj_blk = b.create_block();
                    let chk_str = b.create_block();
                    b.ins().brif(is_obj, obj_blk, &[], chk_str, &[]);

                    b.switch_to_block(obj_blk);
                    let objs_ptr = b.use_var(objs_ptr_var);
                    let oid32 = b.ins().ireduce(types::I32, v);
                    let oid = b.ins().uextend(ptr_ty, oid32);
                    let off = b.ins().ishl_imm_u(oid, 6);
                    let addr = b.ins().iadd(objs_ptr, off);
                    let kind = b.ins().uload8(types::I32, mem_trusted, addr, 4);
                    let is_proxy = b
                        .ins()
                        .icmp_imm_s(IntCC::Equal, kind, kodra_vm::ObjKind::Proxy as i64);
                    let proxy_blk = b.create_block();
                    b.set_cold_block(proxy_blk);
                    let obj_non_proxy = b.create_block();
                    b.ins().brif(is_proxy, proxy_blk, &[], obj_non_proxy, &[]);

                    b.switch_to_block(obj_non_proxy);
                    let k_sub = b
                        .ins()
                        .iadd_imm_s(kind, -(kodra_vm::ObjKind::Closure as i64));
                    let is_fn = b
                        .ins()
                        .icmp_imm_s(IntCC::UnsignedLessThanOrEqual, k_sub, 2);
                    let idx_fn = b.ins().iconst(ptr_ty, 7);
                    let idx_obj = b.ins().iconst(ptr_ty, 1);
                    let oidx = b.ins().select(is_fn, idx_fn, idx_obj);
                    b.ins().jump(load_idx_blk, &[oidx.into()]);

                    b.switch_to_block(proxy_blk);
                    let pcall = b.ins().call(h.js_typeof, &[vm_ptr, v]);
                    let pres = b.inst_results(pcall)[0];
                    b.ins().jump(done, &[pres.into()]);

                    b.switch_to_block(chk_str);
                    let is_str = b.ins().icmp_imm_s(IntCC::Equal, hi, (TAG_STR >> 48) as i64);
                    let idx_str = b.ins().iconst(ptr_ty, 4);
                    let chk_prim = b.create_block();
                    b.ins()
                        .brif(is_str, load_idx_blk, &[idx_str.into()], chk_prim, &[]);

                    b.switch_to_block(chk_prim);
                    let is_prim = b
                        .ins()
                        .icmp_imm_s(IntCC::Equal, hi, (TAG_PRIM >> 48) as i64);
                    let prim_blk = b.create_block();
                    let other_blk = b.create_block();
                    b.set_cold_block(other_blk);
                    b.ins().brif(is_prim, prim_blk, &[], other_blk, &[]);

                    b.switch_to_block(prim_blk);
                    let lo = b.ins().ireduce(types::I32, v);
                    let is_null = b.ins().icmp_imm_s(IntCC::Equal, lo, 1);
                    let lo_m2 = b.ins().iadd_imm_s(lo, -2);
                    let is_bool = b
                        .ins()
                        .icmp_imm_s(IntCC::UnsignedLessThanOrEqual, lo_m2, 1);
                    let idx_undef = b.ins().iconst(ptr_ty, 0);
                    let idx_null = b.ins().iconst(ptr_ty, 1);
                    let idx_bool = b.ins().iconst(ptr_ty, 2);
                    let p0 = b.ins().select(is_null, idx_null, idx_undef);
                    let pidx = b.ins().select(is_bool, idx_bool, p0);
                    b.ins().jump(load_idx_blk, &[pidx.into()]);

                    b.switch_to_block(other_blk);
                    let is_sym = b.ins().icmp_imm_s(IntCC::Equal, hi, (TAG_SYM >> 48) as i64);
                    let is_bi = b
                        .ins()
                        .icmp_imm_s(IntCC::Equal, hi, (TAG_BIGINT >> 48) as i64);
                    let idx_sym = b.ins().iconst(ptr_ty, 5);
                    let idx_bi = b.ins().iconst(ptr_ty, 6);
                    let idx_u2 = b.ins().iconst(ptr_ty, 0);
                    let o0 = b.ins().select(is_bi, idx_bi, idx_u2);
                    let o1 = b.ins().select(is_sym, idx_sym, o0);
                    b.ins().jump(load_idx_blk, &[o1.into()]);

                    b.switch_to_block(load_idx_blk);
                    let tidx = b.block_params(load_idx_blk)[0];
                    let tbl_base = b.ins().iadd_imm_s(vm_ptr, VM_TYPEOF_STR_BITS_OFFSET as i64);
                    let toff = b.ins().ishl_imm_u(tidx, 3);
                    let taddr = b.ins().iadd(tbl_base, toff);
                    let tres = b.ins().load(types::I64, mem_trusted, taddr, 0);
                    b.ins().jump(done, &[tres.into()]);

                    b.switch_to_block(done);
                    let res = b.block_params(done)[0];
                    b.def_var(reg_vars[ins.dst as usize], res);
                    invalidate_reg(&mut b, ins.dst);
                }
                Op::Eq | Op::Neq => {
                    let lhs = b.use_var(reg_vars[ins.a as usize]);
                    let rhs = b.use_var(reg_vars[ins.b as usize]);
                    let call = b.ins().call(h.abstract_eq, &[vm_ptr, lhs, rhs]);
                    let flag = b.inst_results(call)[0];
                    let cond = if ins.op == Op::Neq {
                        b.ins().icmp_imm_s(IntCC::Equal, flag, 0)
                    } else {
                        b.ins().icmp_imm_s(IntCC::NotEqual, flag, 0)
                    };
                    let t_c = b.ins().iconst(types::I64, Value::TRUE.bits() as i64);
                    let f_c = b.ins().iconst(types::I64, Value::FALSE.bits() as i64);
                    let res = b.ins().select(cond, t_c, f_c);
                    b.def_var(reg_vars[ins.dst as usize], res);
                    invalidate_reg(&mut b, ins.dst);
                }
                Op::StrictEq | Op::StrictNeq => {
                    let t_c = b.ins().iconst(types::I64, Value::TRUE.bits() as i64);
                    let f_c = b.ins().iconst(types::I64, Value::FALSE.bits() as i64);
                    if let Some(&(other_reg, ci)) = deferred_str_eq_ci.get(&pc) {
                        let other_v = b.use_var(reg_vars[other_reg as usize]);
                        let ch_c = b.ins().iconst(types::I32, chunk_idx as i64);
                        let ci_c = b.ins().iconst(types::I32, ci as i64);
                        let call = b
                            .ins()
                            .call(h.str_eq_const_fast, &[vm_ptr, other_v, ch_c, ci_c]);
                        let flag = b.inst_results(call)[0];
                        let is_eq = b.ins().icmp_imm_s(IntCC::NotEqual, flag, 0);
                        let res = if ins.op == Op::StrictEq {
                            b.ins().select(is_eq, t_c, f_c)
                        } else {
                            b.ins().select(is_eq, f_c, t_c)
                        };
                        b.def_var(reg_vars[ins.dst as usize], res);
                        invalidate_reg(&mut b, ins.dst);
                    } else {
                    let lhs = b.use_var(reg_vars[ins.a as usize]);
                    let rhs = b.use_var(reg_vars[ins.b as usize]);
                    let const_prim =
                        bb_const_prim[ins.a as usize].is_some() || bb_const_prim[ins.b as usize].is_some();
                    let const_i32 = bb_const_i32[ins.b as usize]
                        .map(|iv| (iv, false))
                        .or_else(|| bb_const_i32[ins.a as usize].map(|iv| (iv, true)));
                    let const_str_other = match (
                        bb_const_str_ci[ins.a as usize],
                        bb_const_str_ci[ins.b as usize],
                    ) {
                        (None, Some(_)) => Some((rhs, lhs)),
                        (Some(_), None) => Some((lhs, rhs)),
                        _ => None,
                    };
                    let neg_slot = str_eq_neg_slots.get(&pc).copied();

                    let res = if const_prim {
                        let is_eq = b.ins().icmp(IntCC::Equal, lhs, rhs);
                        if ins.op == Op::StrictEq {
                            b.ins().select(is_eq, t_c, f_c)
                        } else {
                            b.ins().select(is_eq, f_c, t_c)
                        }
                    } else if const_i32.is_some()
                        || (const_str_other.is_some() && neg_slot.is_some())
                    {
                        let eq_blk = b.create_block();
                        let neq_blk = b.create_block();
                        let done_eq = b.create_block();
                        b.append_block_param(done_eq, types::I64);
                        emit_strict_eq_branch(
                            &mut b,
                            lhs,
                            rhs,
                            false,
                            const_i32,
                            const_str_other,
                            neg_slot,
                            eq_blk,
                            neq_blk,
                        );
                        b.switch_to_block(eq_blk);
                        let eq_v = if ins.op == Op::StrictEq { t_c } else { f_c };
                        b.ins().jump(done_eq, &[eq_v.into()]);
                        b.switch_to_block(neq_blk);
                        let neq_v = if ins.op == Op::StrictEq { f_c } else { t_c };
                        b.ins().jump(done_eq, &[neq_v.into()]);
                        b.switch_to_block(done_eq);
                        b.block_params(done_eq)[0]
                    } else {
                        let is_eq = emit_strict_eq_cond(
                            &mut b,
                            ptr_ty,
                            mem_trusted,
                            vm_ptr,
                            lhs,
                            rhs,
                            h.strict_eq,
                            &emit_both_int,
                            &emit_both_num,
                            &emit_both_tag,
                            &emit_unbox_num_to_f64,
                        );
                        if ins.op == Op::StrictEq {
                            b.ins().select(is_eq, t_c, f_c)
                        } else {
                            b.ins().select(is_eq, f_c, t_c)
                        }
                    };
                    b.def_var(reg_vars[ins.dst as usize], res);
                    invalidate_reg(&mut b, ins.dst);
                    }
                }
                Op::Lt | Op::Lte | Op::Gt | Op::Gte => {
                    let (lhs, rhs) = match ins.op {
                        Op::Gt | Op::Gte => (
                            b.use_var(reg_vars[ins.b as usize]),
                            b.use_var(reg_vars[ins.a as usize]),
                        ),
                        _ => (
                            b.use_var(reg_vars[ins.a as usize]),
                            b.use_var(reg_vars[ins.b as usize]),
                        ),
                    };
                    let is_lte = matches!(ins.op, Op::Lte | Op::Gte);
                    let cond = emit_cmp_cond(
                        &mut b,
                        ptr_ty,
                        mem_trusted,
                        vm_ptr,
                        lhs,
                        rhs,
                        is_lte,
                        h.lt,
                        h.lte,
                        h.str_cmp_fast,
                        exc_block,
                        &on_vm_mutating_call,
                        &emit_both_int,
                        &emit_both_num,
                        &emit_both_tag,
                        &emit_unbox_num_to_f64,
                    );
                    let t_c = b.ins().iconst(types::I64, Value::TRUE.bits() as i64);
                    let f_c = b.ins().iconst(types::I64, Value::FALSE.bits() as i64);
                    let res = b.ins().select(cond, t_c, f_c);
                    b.def_var(reg_vars[ins.dst as usize], res);
                    invalidate_reg(&mut b, ins.dst);
                }
                Op::Jump => {
                    let tgt_pc = ins.get_u32() as usize;
                    let is_f64_loop_back = f64_boxed_hdrs.contains_key(&pc);
                    let target = f64_boxed_hdrs
                        .get(&pc)
                        .copied()
                        .unwrap_or_else(|| pc_blocks[&tgt_pc]);
                    if tgt_pc <= pc {
                        emit_backedge_poll(&mut b, tgt_pc, target, !is_f64_loop_back);
                    } else {
                        b.ins().jump(target, &[]);
                    }
                    terminated = true;
                }
                Op::JumpIfFalse | Op::JumpIfTrue => {
                    let tgt_pc = ins.get_u32() as usize;
                    let raw_target = pc_blocks[&tgt_pc];
                    let fall = pc_blocks[&(pc + 1)];
                    if let Some(&sid) = sroa_plan.truthy_or_coercible_at.get(&pc) {
                        if let Some(fb_var) = sroa_fallback_vars[sid] {
                            let fb_v = b.use_var(fb_var);
                            let is_virt = b.ins().icmp(IntCC::Equal, fb_v, empty_val_c);
                            let cold = b.create_block();
                            b.set_cold_block(cold);
                            let target = if tgt_pc <= pc {
                                b.create_block()
                            } else {
                                raw_target
                            };
                            if ins.op == Op::JumpIfFalse {
                                b.ins().brif(is_virt, fall, &[], cold, &[]);
                            } else {
                                b.ins().brif(is_virt, target, &[], cold, &[]);
                            }
                            b.switch_to_block(cold);
                            let cond = emit_truthy_cond(&mut b, fb_v);
                            if ins.op == Op::JumpIfFalse {
                                b.ins().brif(cond, fall, &[], target, &[]);
                            } else {
                                b.ins().brif(cond, target, &[], fall, &[]);
                            }
                            if tgt_pc <= pc {
                                b.switch_to_block(target);
                                emit_backedge_poll(&mut b, tgt_pc, raw_target, true);
                            }
                        } else if ins.op == Op::JumpIfFalse {
                            b.ins().jump(fall, &[]);
                        } else if tgt_pc <= pc {
                            emit_backedge_poll(&mut b, tgt_pc, raw_target, true);
                        } else {
                            b.ins().jump(raw_target, &[]);
                        }
                        terminated = true;
                        continue;
                    }
                    let v = b.use_var(reg_vars[ins.dst as usize]);
                    let cond = emit_truthy_cond(&mut b, v);
                    let target = if tgt_pc <= pc {
                        b.create_block()
                    } else {
                        raw_target
                    };
                    if ins.op == Op::JumpIfFalse {
                        b.ins().brif(cond, fall, &[], target, &[]);
                    } else {
                        b.ins().brif(cond, target, &[], fall, &[]);
                    }
                    if tgt_pc <= pc {
                        b.switch_to_block(target);
                        emit_backedge_poll(&mut b, tgt_pc, raw_target, true);
                    }
                    terminated = true;
                }
                Op::JumpIfNullish | Op::JumpIfNotNullish => {
                    let tgt_pc = ins.get_u32() as usize;
                    let raw_target = pc_blocks[&tgt_pc];
                    let fall = pc_blocks[&(pc + 1)];
                    if let Some(&sid) = sroa_plan.truthy_or_coercible_at.get(&pc) {
                        if let Some(fb_var) = sroa_fallback_vars[sid] {
                            let fb_v = b.use_var(fb_var);
                            let is_virt = b.ins().icmp(IntCC::Equal, fb_v, empty_val_c);
                            let cold = b.create_block();
                            b.set_cold_block(cold);
                            let target = if tgt_pc <= pc {
                                b.create_block()
                            } else {
                                raw_target
                            };
                            if ins.op == Op::JumpIfNullish {
                                b.ins().brif(is_virt, fall, &[], cold, &[]);
                            } else {
                                b.ins().brif(is_virt, target, &[], cold, &[]);
                            }
                            b.switch_to_block(cold);
                            let u_c = b.ins().iconst(types::I64, Value::UNDEFINED.bits() as i64);
                            let n_c = b.ins().iconst(types::I64, Value::NULL.bits() as i64);
                            let is_u = b.ins().icmp(IntCC::Equal, fb_v, u_c);
                            let is_n = b.ins().icmp(IntCC::Equal, fb_v, n_c);
                            let is_nullish = b.ins().bor(is_u, is_n);
                            if ins.op == Op::JumpIfNullish {
                                b.ins().brif(is_nullish, target, &[], fall, &[]);
                            } else {
                                b.ins().brif(is_nullish, fall, &[], target, &[]);
                            }
                            if tgt_pc <= pc {
                                b.switch_to_block(target);
                                emit_backedge_poll(&mut b, tgt_pc, raw_target, true);
                            }
                        } else if ins.op == Op::JumpIfNullish {
                            b.ins().jump(fall, &[]);
                        } else if tgt_pc <= pc {
                            emit_backedge_poll(&mut b, tgt_pc, raw_target, true);
                        } else {
                            b.ins().jump(raw_target, &[]);
                        }
                        terminated = true;
                        continue;
                    }
                    let v = b.use_var(reg_vars[ins.dst as usize]);
                    let u_c = b.ins().iconst(types::I64, Value::UNDEFINED.bits() as i64);
                    let n_c = b.ins().iconst(types::I64, Value::NULL.bits() as i64);
                    let is_u = b.ins().icmp(IntCC::Equal, v, u_c);
                    let is_n = b.ins().icmp(IntCC::Equal, v, n_c);
                    let is_nullish = b.ins().bor(is_u, is_n);
                    let target = if tgt_pc <= pc {
                        b.create_block()
                    } else {
                        raw_target
                    };
                    if ins.op == Op::JumpIfNullish {
                        b.ins().brif(is_nullish, target, &[], fall, &[]);
                    } else {
                        b.ins().brif(is_nullish, fall, &[], target, &[]);
                    }
                    if tgt_pc <= pc {
                        b.switch_to_block(target);
                        emit_backedge_poll(&mut b, tgt_pc, raw_target, true);
                    }
                    terminated = true;
                }
                Op::LtJumpFalse | Op::LteJumpFalse | Op::GtJumpFalse | Op::GteJumpFalse => {
                    let (lhs, rhs) = match ins.op {
                        Op::GtJumpFalse | Op::GteJumpFalse => (
                            b.use_var(reg_vars[ins.a as usize]),
                            b.use_var(reg_vars[ins.dst as usize]),
                        ),
                        _ => (
                            b.use_var(reg_vars[ins.dst as usize]),
                            b.use_var(reg_vars[ins.a as usize]),
                        ),
                    };
                    let is_lte = matches!(ins.op, Op::LteJumpFalse | Op::GteJumpFalse);
                    let cond = emit_cmp_cond(
                        &mut b,
                        ptr_ty,
                        mem_trusted,
                        vm_ptr,
                        lhs,
                        rhs,
                        is_lte,
                        h.lt,
                        h.lte,
                        h.str_cmp_fast,
                        exc_block,
                        &on_vm_mutating_call,
                        &emit_both_int,
                        &emit_both_num,
                        &emit_both_tag,
                        &emit_unbox_num_to_f64,
                    );
                    let tgt_pc = ins.b as usize;
                    let raw_target = pc_blocks[&tgt_pc];
                    let target = if tgt_pc <= pc {
                        b.create_block()
                    } else {
                        raw_target
                    };
                    let fall = pc_blocks[&(pc + 1)];
                    b.ins().brif(cond, fall, &[], target, &[]);
                    if tgt_pc <= pc {
                        b.switch_to_block(target);
                        emit_backedge_poll(&mut b, tgt_pc, raw_target, true);
                    }
                    terminated = true;
                }
                Op::StrictEqJumpFalse | Op::StrictNeqJumpFalse => {
                    let lhs = b.use_var(reg_vars[ins.dst as usize]);
                    let rhs = b.use_var(reg_vars[ins.a as usize]);
                    let tgt_pc = ins.b as usize;
                    let raw_target = pc_blocks[&tgt_pc];
                    let target = if tgt_pc <= pc {
                        b.create_block()
                    } else {
                        raw_target
                    };
                    let fall = pc_blocks[&(pc + 1)];
                    let (on_eq, on_neq) = if ins.op == Op::StrictEqJumpFalse {
                        (fall, target)
                    } else {
                        (target, fall)
                    };
                    let const_prim = bb_const_prim[ins.dst as usize].is_some()
                        || bb_const_prim[ins.a as usize].is_some();
                    let const_i32 = bb_const_i32[ins.a as usize]
                        .map(|iv| (iv, false))
                        .or_else(|| bb_const_i32[ins.dst as usize].map(|iv| (iv, true)));
                    let const_str_other = match (
                        bb_const_str_ci[ins.dst as usize],
                        bb_const_str_ci[ins.a as usize],
                    ) {
                        (None, Some(_)) => Some((rhs, lhs)),
                        (Some(_), None) => Some((lhs, rhs)),
                        _ => None,
                    };
                    let neg_slot = str_eq_neg_slots.get(&pc).copied();
                    emit_strict_eq_branch(
                        &mut b,
                        lhs,
                        rhs,
                        const_prim,
                        const_i32,
                        const_str_other,
                        neg_slot,
                        on_eq,
                        on_neq,
                    );
                    if tgt_pc <= pc {
                        b.switch_to_block(target);
                        emit_backedge_poll(&mut b, tgt_pc, raw_target, true);
                    }
                    terminated = true;
                }
                Op::NewObject => {
                    let res = emit_inline_alloc_plain_obj(
                        &mut b,
                        ptr_ty,
                        mem_trusted,
                        vm_ptr,
                        objs_ptr_var,
                        h.refill_obj_slab,
                        h.resolve_obj_lit_shape,
                        ShapeIdArg::Static(vm.heap.plain_root_shape),
                        &[],
                        &invalidate_all_shapes,
                    );
                    b.def_var(reg_vars[ins.dst as usize], res);
                    invalidate_reg(&mut b, ins.dst);
                }
                Op::NewObjectLiteral => {
                    let count = ins.flags as usize;
                    let base_r = ins.b as usize;
                    let site_idx = ins.a as usize;
                    if let Some(&sid) = sroa_plan.alloc_by_pc.get(&pc) {
                        for i in 0..count {
                            let fv = b.use_var(reg_vars[base_r + i]);
                            b.def_var(sroa_field_vars[sid][i], fv);
                        }
                        b.def_var(reg_vars[ins.dst as usize], undef_c);
                        invalidate_reg(&mut b, ins.dst);
                        continue;
                    }
                    let site_inline_ok = count <= INLINE_SLOTS
                        && chunk
                            .obj_sites
                            .get(site_idx)
                            .is_some_and(|s| s.keys.len() == count);
                    if site_inline_ok {
                        let shape_arg =
                            if let Some(sid) = resolve_obj_lit_shape_readonly(vm, chunk, site_idx) {
                                ShapeIdArg::Static(sid)
                            } else {
                                let mut cell = Box::new(u32::MAX);
                                let cell_ptr = (&mut *cell as *mut u32) as usize;
                                site_shape_cells.push(cell);
                                ShapeIdArg::DynamicCell {
                                    cell_ptr,
                                    chunk_idx: chunk_idx as u32,
                                    site_idx: site_idx as u32,
                                }
                            };
                        let mut slot_vals = Vec::with_capacity(count);
                        for i in 0..count {
                            slot_vals.push(b.use_var(reg_vars[base_r + i]));
                        }
                        let res = emit_inline_alloc_plain_obj(
                            &mut b,
                            ptr_ty,
                            mem_trusted,
                            vm_ptr,
                            objs_ptr_var,
                            h.refill_obj_slab,
                            h.resolve_obj_lit_shape,
                            shape_arg,
                            &slot_vals,
                            &invalidate_all_shapes,
                        );
                        b.def_var(reg_vars[ins.dst as usize], res);
                        invalidate_reg(&mut b, ins.dst);
                    } else {
                        let buf_ptr = b.ins().stack_addr(ptr_ty, scratch_slot, 0);
                        for i in 0..count {
                            let v = b.use_var(reg_vars[base_r + i]);
                            b.ins().store(mem_trusted, v, buf_ptr, (i * 8) as i32);
                        }
                        let ch_c = b.ins().iconst(types::I32, chunk_idx as i64);
                        let site_c = b.ins().iconst(types::I32, ins.a as i64);
                        let cnt_c = b.ins().iconst(types::I32, count as i64);
                        let call = b.ins().call(
                            h.new_object_literal,
                            &[vm_ptr, ch_c, site_c, buf_ptr, cnt_c],
                        );
                        let res = b.inst_results(call)[0];
                        on_vm_mutating_call(&mut b);
                        b.def_var(reg_vars[ins.dst as usize], res);
                        invalidate_reg(&mut b, ins.dst);
                    }
                }
                Op::NewArray => {
                    let len = ins.b as usize;
                    let base_r = ins.a as usize;
                    let buf_ptr = b.ins().stack_addr(ptr_ty, scratch_slot, 0);
                    for i in 0..len {
                        let v = b.use_var(reg_vars[base_r + i]);
                        b.ins().store(mem_trusted, v, buf_ptr, (i * 8) as i32);
                    }
                    let len_c = b.ins().iconst(types::I32, len as i64);
                    let call = b.ins().call(h.new_array, &[vm_ptr, buf_ptr, len_c]);
                    let res = b.inst_results(call)[0];
                    on_vm_mutating_call(&mut b);
                    b.def_var(reg_vars[ins.dst as usize], res);
                    invalidate_reg(&mut b, ins.dst);
                }
                Op::GetProp => {
                    if boxed_fused_get_pcs.contains(&pc) {
                        continue;
                    }
                    if let Some(&(sid, fidx)) = sroa_plan.get_prop_at.get(&pc) {
                        let fval = b.use_var(sroa_field_vars[sid][fidx]);
                        if let Some(fb_var) = sroa_fallback_vars[sid] {
                            let fb_v = b.use_var(fb_var);
                            let is_virt = b.ins().icmp(IntCC::Equal, fb_v, empty_val_c);
                            let cold = b.create_block();
                            b.set_cold_block(cold);
                            let done = b.create_block();
                            b.append_block_param(done, types::I64);
                            b.ins().brif(is_virt, done, &[fval.into()], cold, &[]);

                            b.switch_to_block(cold);
                            let ic_c = b.ins().iconst(types::I32, ins.b as i64);
                            let site_c = b.ins().iconst(
                                types::I64,
                                (((chunk_idx as u64) << 32) | (pc as u64)) as i64,
                            );
                            let call = b.ins().call(h.get_prop, &[vm_ptr, fb_v, ic_c, site_c]);
                            let sres = b.inst_results(call)[0];
                            emit_check_exc(&mut b, sres);
                            on_vm_mutating_call(&mut b);
                            b.ins().jump(done, &[sres.into()]);

                            b.switch_to_block(done);
                            let res = b.block_params(done)[0];
                            b.def_var(reg_vars[ins.dst as usize], res);
                        } else {
                            b.def_var(reg_vars[ins.dst as usize], fval);
                        }
                        invalidate_reg(&mut b, ins.dst);
                        continue;
                    }
                    let ic_idx = ins.b as usize;
                    let ic = prop_ics[ic_idx];
                    if (ins.a as usize) < 2 {
                        if let Some((guarded_sid, guarded_addr)) =
                            entry_guarded_addrs[ins.a as usize]
                        {
                            if ic.state == 1
                                && ic.shape_id == guarded_sid
                                && (ic.slot as usize) < INLINE_SLOTS
                            {
                                let val = b.ins().load(
                                    types::I64,
                                    mem_trusted,
                                    guarded_addr,
                                    16 + (ic.slot as i32) * 8,
                                );
                                b.def_var(reg_vars[ins.dst as usize], val);
                                invalidate_reg(&mut b, ins.dst);
                                continue;
                            }
                        }
                    }
                    let obj = b.use_var(reg_vars[ins.a as usize]);
                    let cached_shape_entry =
                        if ic.state == 1 && !pic::has_accessor_on_shape_chain(vm, ic.shape_id, ic.atom)
                        {
                            shape_cache
                                .iter()
                                .enumerate()
                                .find(|(_, sc)| sc.reg == ins.a && sc.shape_id == ic.shape_id)
                                .map(|(idx, sc)| (idx, sc.var))
                        } else {
                            None
                        };

                    if let Some((idx, v)) = cached_shape_entry {
                        let objs_ptr = b.use_var(objs_ptr_var);
                        let ov_hdrs_ptr = ov_hdrs_ptr_var.map_or(zero_ptr, |v| b.use_var(v));
                        let prop_val_entry = prop_val_cache
                            .iter()
                            .enumerate()
                            .find(|(_, pv)| {
                                pv.reg == ins.a && pv.shape_id == ic.shape_id && pv.slot == ic.slot
                            })
                            .map(|(pidx, pv)| (pidx, pv.var));
                        let reg_obj_entry = reg_obj_cache
                            .iter()
                            .enumerate()
                            .find(|(_, rc)| rc.reg == ins.a)
                            .map(|(ridx, rc)| (ridx, rc.addr_var, rc.shape_var));
                        let slow = b.create_block();
                        b.set_cold_block(slow);
                        let done = b.create_block();
                        b.append_block_param(done, types::I64);

                        let mut sec_cell_ptr: Option<usize> = None;
                        if (verified_shapes_at_pc[pc] & (1u8 << idx)) != 0 {
                            let verified_ro = reg_obj_entry.filter(|&(ridx, _, _)| {
                                (verified_reg_objs_at_pc[pc] & (1u8 << ridx)) != 0
                            });
                            let miss_v_blk = if verified_ro.is_some() {
                                let mb = b.create_block();
                                b.set_cold_block(mb);
                                mb
                            } else {
                                slow
                            };
                            if let Some((_, pv_var)) = prop_val_entry
                                .filter(|&(pidx, _)| (verified_prop_vals_at_pc[pc] & (1u8 << pidx)) != 0)
                            {
                                let cached_val = b.use_var(pv_var);
                                let emp = b.ins().iconst(types::I64, Value::EMPTY.bits() as i64);
                                let has_pv = b.ins().icmp(IntCC::NotEqual, cached_val, emp);
                                let chk_v = b.create_block();
                                b.ins().brif(has_pv, done, &[cached_val.into()], chk_v, &[]);

                                b.switch_to_block(chk_v);
                                let v_addr = b.use_var(v);
                                let has_v = b.ins().icmp_imm_s(IntCC::NotEqual, v_addr, 0);
                                let fast_load = b.create_block();
                                b.ins().brif(has_v, fast_load, &[], miss_v_blk, &[]);

                                b.switch_to_block(fast_load);
                                let val = pic::emit_load_slot(
                                    &mut b,
                                    ptr_ty,
                                    mem_trusted,
                                    v_addr,
                                    ov_hdrs_ptr,
                                    ic.slot,
                                    slow,
                                );
                                b.def_var(pv_var, val);
                                b.ins().jump(done, &[val.into()]);
                            } else {
                                let v_addr = b.use_var(v);
                                let has_v = b.ins().icmp_imm_s(IntCC::NotEqual, v_addr, 0);
                                let fast_load = b.create_block();
                                b.ins().brif(has_v, fast_load, &[], miss_v_blk, &[]);

                                b.switch_to_block(fast_load);
                                let val = pic::emit_load_slot(
                                    &mut b,
                                    ptr_ty,
                                    mem_trusted,
                                    v_addr,
                                    ov_hdrs_ptr,
                                    ic.slot,
                                    slow,
                                );
                                if let Some((_, pv_var)) = prop_val_entry {
                                    b.def_var(pv_var, val);
                                }
                                b.ins().jump(done, &[val.into()]);
                            }
                            if let Some((_, r_addr_var, r_shape_var)) = verified_ro {
                                let mut cell = Box::new(JitPropIcCell::EMPTY);
                                let cell_ptr = (&mut *cell as *mut JitPropIcCell) as usize;
                                get_prop_ic_cells.push(cell);
                                sec_cell_ptr = Some(cell_ptr);
                                let req_plain = atom_requires_plain_for_prop_ic(vm, ic.atom);
                                b.switch_to_block(miss_v_blk);
                                let ca = b.use_var(r_addr_var);
                                let cs = b.use_var(r_shape_var);
                                let has_c = b.ins().icmp_imm_s(IntCC::NotEqual, ca, 0);
                                let sec_ic = b.create_block();
                                b.ins().brif(has_c, sec_ic, &[], slow, &[]);
                                b.switch_to_block(sec_ic);
                                emit_runtime_prop_ic_given_obj(
                                    &mut b,
                                    ptr_ty,
                                    mem_trusted,
                                    vm_ptr,
                                    objs_ptr,
                                    ca,
                                    cs,
                                    req_plain,
                                    cell_ptr,
                                    slow,
                                    done,
                                );
                            }
                        } else if let Some((_, r_addr_var, r_shape_var)) = reg_obj_entry.filter(
                            |&(ridx, _, _)| (verified_reg_objs_at_pc[pc] & (1u8 << ridx)) != 0,
                        ) {
                            // `reg_obj_cache` already unboxed `(obj_addr, obj_shape)` on EVERY path!
                            let mut cell = Box::new(JitPropIcCell::EMPTY);
                            let cell_ptr = (&mut *cell as *mut JitPropIcCell) as usize;
                            get_prop_ic_cells.push(cell);
                            sec_cell_ptr = Some(cell_ptr);
                            let req_plain = atom_requires_plain_for_prop_ic(vm, ic.atom);
                            let sec_ic = b.create_block();

                            let ca = b.use_var(r_addr_var);
                            let cs = b.use_var(r_shape_var);
                            let has_c = b.ins().icmp_imm_s(IntCC::NotEqual, ca, 0);
                            let chk_s = b.create_block();
                            let fast_load = b.create_block();
                            b.ins().brif(has_c, chk_s, &[], slow, &[]);

                            b.switch_to_block(chk_s);
                            let shape_match =
                                b.ins().icmp_imm_s(IntCC::Equal, cs, ic.shape_id as i64);
                            b.ins().brif(shape_match, fast_load, &[], sec_ic, &[]);

                            b.switch_to_block(fast_load);
                            b.def_var(v, ca);
                            let val = pic::emit_load_slot(
                                &mut b,
                                ptr_ty,
                                mem_trusted,
                                ca,
                                ov_hdrs_ptr,
                                ic.slot,
                                slow,
                            );
                            if let Some((_, pv_var)) = prop_val_entry {
                                b.def_var(pv_var, val);
                            }
                            b.ins().jump(done, &[val.into()]);

                            b.switch_to_block(sec_ic);
                            emit_runtime_prop_ic_given_obj(
                                &mut b,
                                ptr_ty,
                                mem_trusted,
                                vm_ptr,
                                objs_ptr,
                                ca,
                                cs,
                                req_plain,
                                cell_ptr,
                                slow,
                                done,
                            );
                        } else {
                            let mut cell = Box::new(JitPropIcCell::EMPTY);
                            let cell_ptr = (&mut *cell as *mut JitPropIcCell) as usize;
                            get_prop_ic_cells.push(cell);
                            sec_cell_ptr = Some(cell_ptr);
                            let req_plain = atom_requires_plain_for_prop_ic(vm, ic.atom);
                            let check_shape = b.create_block();
                            let fast_load = b.create_block();
                            let sec_ic = b.create_block();
                            let is_obj = emit_is_tag(&mut b, obj, TAG_OBJ);
                            b.ins().brif(is_obj, check_shape, &[], slow, &[]);

                            b.switch_to_block(check_shape);
                            let obj_id32 = b.ins().ireduce(types::I32, obj);
                            let obj_id = b.ins().uextend(ptr_ty, obj_id32);
                            let offset = b.ins().ishl_imm_u(obj_id, 6);
                            let obj_addr = b.ins().iadd(objs_ptr, offset);
                            let shape = b.ins().load(types::I32, mem_trusted, obj_addr, 0);
                            if let Some((_, r_addr_var, r_shape_var)) = reg_obj_entry {
                                b.def_var(r_addr_var, obj_addr);
                                b.def_var(r_shape_var, shape);
                            }
                            let shape_match =
                                b.ins().icmp_imm_s(IntCC::Equal, shape, ic.shape_id as i64);
                            b.ins().brif(shape_match, fast_load, &[], sec_ic, &[]);

                            b.switch_to_block(fast_load);
                            b.def_var(v, obj_addr);
                            let val = pic::emit_load_slot(
                                &mut b,
                                ptr_ty,
                                mem_trusted,
                                obj_addr,
                                ov_hdrs_ptr,
                                ic.slot,
                                slow,
                            );
                            if let Some((_, pv_var)) = prop_val_entry {
                                b.def_var(pv_var, val);
                            }
                            b.ins().jump(done, &[val.into()]);

                            b.switch_to_block(sec_ic);
                            emit_runtime_prop_ic_given_obj(
                                &mut b,
                                ptr_ty,
                                mem_trusted,
                                vm_ptr,
                                objs_ptr,
                                obj_addr,
                                shape,
                                req_plain,
                                cell_ptr,
                                slow,
                                done,
                            );
                        }

                        b.switch_to_block(slow);
                        b.set_cold_block(slow);
                        let ic_c = b.ins().iconst(types::I32, ic_idx as i64);
                        let site_c = b.ins().iconst(types::I64, (((chunk_idx as u64) << 32) | (pc as u64)) as i64);
                        let sres = if let Some(cptr_u) = sec_cell_ptr {
                            let cptr_c = b.ins().iconst(ptr_ty, cptr_u as i64);
                            let call = b.ins().call(
                                h.get_prop_fill_ic,
                                &[vm_ptr, obj, ic_c, site_c, cptr_c],
                            );
                            b.inst_results(call)[0]
                        } else {
                            let call = b.ins().call(h.get_prop, &[vm_ptr, obj, ic_c, site_c]);
                            b.inst_results(call)[0]
                        };
                        emit_check_exc(&mut b, sres);
                        on_vm_mutating_call(&mut b);
                        b.ins().jump(done, &[sres.into()]);

                        b.switch_to_block(done);
                        let res = b.block_params(done)[0];
                        b.def_var(reg_vars[ins.dst as usize], res);
                        invalidate_reg(&mut b, ins.dst);
                    } else if let Some(uses_proto) = pic::validate_get_prop_ic_for_inline(vm, ic) {
                        let objs_ptr = b.use_var(objs_ptr_var);
                        let ov_hdrs_ptr = ov_hdrs_ptr_var.map_or(zero_ptr, |v| b.use_var(v));
                        let slow = b.create_block();
                        b.set_cold_block(slow);
                        let done = b.create_block();
                        b.append_block_param(done, types::I64);

                        let req_plain = atom_requires_plain_for_prop_ic(vm, ic.atom);
                        if uses_proto {
                            let cur_ep = b.ins().load(types::I64, mem_trusted, vm_ptr, 56);
                            let exp_ep = b.ins().iconst(types::I64, expected_proto_epoch as i64);
                            let ep_ok = b.ins().icmp(IntCC::Equal, cur_ep, exp_ep);
                            let after_ep = b.create_block();
                            b.ins().brif(ep_ok, after_ep, &[], slow, &[]);
                            b.switch_to_block(after_ep);
                        }

                        let (obj_addr, obj_shape) =
                            if let Some((ridx, rc)) = reg_obj_cache
                                .iter()
                                .enumerate()
                                .find(|(_, rc)| rc.reg == ins.a)
                            {
                                let ca = b.use_var(rc.addr_var);
                                let cs = b.use_var(rc.shape_var);
                                let has_c = b.ins().icmp_imm_s(IntCC::NotEqual, ca, 0);
                                if (verified_reg_objs_at_pc[pc] & (1u8 << ridx)) != 0 {
                                    let got = b.create_block();
                                    b.ins().brif(has_c, got, &[], slow, &[]);
                                    b.switch_to_block(got);
                                    (ca, cs)
                                } else {
                                    let cold = b.create_block();
                                    let got = b.create_block();
                                    b.append_block_param(got, ptr_ty);
                                    b.append_block_param(got, types::I32);
                                    b.ins()
                                        .brif(has_c, got, &[ca.into(), cs.into()], cold, &[]);

                                    b.switch_to_block(cold);
                                    let (a, s) = pic::emit_unbox_obj_addr_and_shape(
                                        &mut b, ptr_ty, mem_trusted, obj, objs_ptr, slow,
                                    );
                                    b.def_var(rc.addr_var, a);
                                    b.def_var(rc.shape_var, s);
                                    b.ins().jump(got, &[a.into(), s.into()]);

                                    b.switch_to_block(got);
                                    (b.block_params(got)[0], b.block_params(got)[1])
                                }
                            } else {
                                pic::emit_unbox_obj_addr_and_shape(
                                    &mut b, ptr_ty, mem_trusted, obj, objs_ptr, slow,
                                )
                            };

                        let sec_cell_ptr = if ic.state == 1 {
                            let mut cell = Box::new(JitPropIcCell::EMPTY);
                            let cell_ptr = (&mut *cell as *mut JitPropIcCell) as usize;
                            get_prop_ic_cells.push(cell);
                            let hit = b.create_block();
                            let sec_ic = b.create_block();
                            let shape_match =
                                b.ins().icmp_imm_s(IntCC::Equal, obj_shape, ic.shape_id as i64);
                            b.ins().brif(shape_match, hit, &[], sec_ic, &[]);

                            b.switch_to_block(hit);
                            let val = pic::emit_load_slot(
                                &mut b,
                                ptr_ty,
                                mem_trusted,
                                obj_addr,
                                ov_hdrs_ptr,
                                ic.slot,
                                slow,
                            );
                            b.ins().jump(done, &[val.into()]);

                            b.switch_to_block(sec_ic);
                            emit_runtime_prop_ic_given_obj(
                                &mut b,
                                ptr_ty,
                                mem_trusted,
                                vm_ptr,
                                objs_ptr,
                                obj_addr,
                                obj_shape,
                                req_plain,
                                cell_ptr,
                                slow,
                                done,
                            );
                            Some(cell_ptr)
                        } else if ic.state == 3 {
                            let ok_s = b
                                .ins()
                                .icmp_imm_s(IntCC::Equal, obj_shape, ic.shape_id as i64);
                            let hit = b.create_block();
                            b.ins().brif(ok_s, hit, &[], slow, &[]);
                            b.switch_to_block(hit);
                            let val = if let Some((_, _, fv)) =
                                pic::resolve_proto_prop_for_shape(vm, ic.shape_id, ic.atom)
                                    .filter(|&(po, sl, _)| po == ic.proto_obj && sl == ic.slot)
                            {
                                // `vm.proto_epoch == expected_proto_epoch` guarantees the prototype
                                // slot holds `fv` unchanged -> constant-fold for callee-guarded CallThis!
                                b.ins().iconst(types::I64, fv.bits() as i64)
                            } else {
                                let proto_off =
                                    b.ins().iconst(ptr_ty, (ic.proto_obj as i64) << 6);
                                let proto_addr = b.ins().iadd(objs_ptr, proto_off);
                                pic::emit_load_slot(
                                    &mut b,
                                    ptr_ty,
                                    mem_trusted,
                                    proto_addr,
                                    ov_hdrs_ptr,
                                    ic.slot,
                                    slow,
                                )
                            };
                            b.ins().jump(done, &[val.into()]);
                            None
                        } else if ic.pic_len as usize >= kodra_bytecode::PIC_MAX {
                            let stub_probe = b.create_block();
                            b.set_cold_block(stub_probe);
                            let val = pic::emit_load_ic_given_obj(
                                &mut b,
                                ptr_ty,
                                mem_trusted,
                                obj_addr,
                                obj_shape,
                                objs_ptr,
                                ov_hdrs_ptr,
                                ic,
                                false,
                                stub_probe,
                            );
                            b.ins().jump(done, &[val.into()]);

                            b.switch_to_block(stub_probe);
                            emit_prop_stub_cache_probe(
                                &mut b,
                                ptr_ty,
                                mem_trusted,
                                vm_ptr,
                                objs_ptr,
                                obj_addr,
                                obj_shape,
                                ic.atom,
                                req_plain,
                                slow,
                                done,
                            );
                            None
                        } else {
                            let val = pic::emit_load_ic_given_obj(
                                &mut b,
                                ptr_ty,
                                mem_trusted,
                                obj_addr,
                                obj_shape,
                                objs_ptr,
                                ov_hdrs_ptr,
                                ic,
                                false,
                                slow,
                            );
                            b.ins().jump(done, &[val.into()]);
                            None
                        };

                        b.switch_to_block(slow);
                        let ic_c = b.ins().iconst(types::I32, ic_idx as i64);
                        let site_c = b.ins().iconst(types::I64, (((chunk_idx as u64) << 32) | (pc as u64)) as i64);
                        let sres = if let Some(cptr_u) = sec_cell_ptr {
                            let cptr_c = b.ins().iconst(ptr_ty, cptr_u as i64);
                            let call = b.ins().call(
                                h.get_prop_fill_ic,
                                &[vm_ptr, obj, ic_c, site_c, cptr_c],
                            );
                            b.inst_results(call)[0]
                        } else {
                            let call = b.ins().call(h.get_prop, &[vm_ptr, obj, ic_c, site_c]);
                            b.inst_results(call)[0]
                        };
                        emit_check_exc(&mut b, sres);
                        on_vm_mutating_call(&mut b);
                        b.ins().jump(done, &[sres.into()]);

                        b.switch_to_block(done);
                        let res = b.block_params(done)[0];
                        b.def_var(reg_vars[ins.dst as usize], res);
                        invalidate_reg(&mut b, ins.dst);
                    } else if ic.state == 0 {
                        // Self-healing 4-way runtime inline cache for cold (`ic.state == 0`) sites
                        // (own inline, own overflow, clean prototype, and clean missing lookups!).
                        let mut cell = Box::new(JitPropIcCell::EMPTY);
                        let cell_ptr = (&mut *cell as *mut JitPropIcCell) as usize;
                        get_prop_ic_cells.push(cell);
                        let req_plain = atom_requires_plain_for_prop_ic(vm, ic.atom);
                        let objs_ptr = b.use_var(objs_ptr_var);
                        let slow = b.create_block();
                        b.set_cold_block(slow);
                        let done = b.create_block();
                        b.append_block_param(done, types::I64);

                        if let Some((fn_val, _)) =
                            intrinsics::resolve_string_proto_builtin_fn(vm, ic.atom)
                        {
                            let cur_ep = b.ins().load(types::I64, mem_trusted, vm_ptr, 56);
                            let exp_ep = b.ins().iconst(types::I64, expected_proto_epoch as i64);
                            let ep_ok = b.ins().icmp(IntCC::Equal, cur_ep, exp_ep);
                            let is_s = emit_is_tag(&mut b, obj, TAG_STR);
                            let str_hit = b.ins().band(ep_ok, is_s);
                            let fn_c = b.ins().iconst(types::I64, fn_val.bits() as i64);
                            let not_str = b.create_block();
                            b.ins().brif(str_hit, done, &[fn_c.into()], not_str, &[]);
                            b.switch_to_block(not_str);
                        }

                        let (obj_addr, obj_shape) =
                            if let Some((ridx, rc)) = reg_obj_cache
                                .iter()
                                .enumerate()
                                .find(|(_, rc)| rc.reg == ins.a)
                            {
                                let ca = b.use_var(rc.addr_var);
                                let cs = b.use_var(rc.shape_var);
                                let has_c = b.ins().icmp_imm_s(IntCC::NotEqual, ca, 0);
                                if (verified_reg_objs_at_pc[pc] & (1u8 << ridx)) != 0 {
                                    let got = b.create_block();
                                    b.ins().brif(has_c, got, &[], slow, &[]);
                                    b.switch_to_block(got);
                                    (ca, cs)
                                } else {
                                    let cold = b.create_block();
                                    let got = b.create_block();
                                    b.append_block_param(got, ptr_ty);
                                    b.append_block_param(got, types::I32);
                                    b.ins()
                                        .brif(has_c, got, &[ca.into(), cs.into()], cold, &[]);

                                    b.switch_to_block(cold);
                                    let (a, s) = pic::emit_unbox_obj_addr_and_shape(
                                        &mut b, ptr_ty, mem_trusted, obj, objs_ptr, slow,
                                    );
                                    b.def_var(rc.addr_var, a);
                                    b.def_var(rc.shape_var, s);
                                    b.ins().jump(got, &[a.into(), s.into()]);

                                    b.switch_to_block(got);
                                    (b.block_params(got)[0], b.block_params(got)[1])
                                }
                            } else {
                                pic::emit_unbox_obj_addr_and_shape(
                                    &mut b, ptr_ty, mem_trusted, obj, objs_ptr, slow,
                                )
                            };
                        emit_runtime_prop_ic_given_obj(
                            &mut b,
                            ptr_ty,
                            mem_trusted,
                            vm_ptr,
                            objs_ptr,
                            obj_addr,
                            obj_shape,
                            req_plain,
                            cell_ptr,
                            slow,
                            done,
                        );

                        b.switch_to_block(slow);
                        let ic_c = b.ins().iconst(types::I32, ic_idx as i64);
                        let site_c = b.ins().iconst(types::I64, (((chunk_idx as u64) << 32) | (pc as u64)) as i64);
                        let cptr_c = b.ins().iconst(ptr_ty, cell_ptr as i64);
                        let call = b.ins().call(
                            h.get_prop_fill_ic,
                            &[vm_ptr, obj, ic_c, site_c, cptr_c],
                        );
                        let sres = b.inst_results(call)[0];
                        emit_check_exc(&mut b, sres);
                        on_vm_mutating_call(&mut b);
                        b.ins().jump(done, &[sres.into()]);

                        b.switch_to_block(done);
                        let res = b.block_params(done)[0];
                        b.def_var(reg_vars[ins.dst as usize], res);
                        invalidate_reg(&mut b, ins.dst);
                    } else {
                        // Megamorphic (`ic.state == 255`) or unspecialized `GetProp`:
                        // probe the VM-wide 2048-entry `PropStubCache` inline (own inline, own
                        // overflow, and epoch-guarded prototype properties) before falling back
                        // to cold `h.get_prop` + `on_vm_mutating_call()`!
                        let objs_ptr = b.use_var(objs_ptr_var);
                        let slow = b.create_block();
                        b.set_cold_block(slow);
                        let done = b.create_block();
                        b.append_block_param(done, types::I64);

                        let (obj_addr, obj_shape) =
                            if let Some((ridx, rc)) = reg_obj_cache
                                .iter()
                                .enumerate()
                                .find(|(_, rc)| rc.reg == ins.a)
                            {
                                let ca = b.use_var(rc.addr_var);
                                let cs = b.use_var(rc.shape_var);
                                let has_c = b.ins().icmp_imm_s(IntCC::NotEqual, ca, 0);
                                if (verified_reg_objs_at_pc[pc] & (1u8 << ridx)) != 0 {
                                    let got = b.create_block();
                                    b.ins().brif(has_c, got, &[], slow, &[]);
                                    b.switch_to_block(got);
                                    (ca, cs)
                                } else {
                                    let cold = b.create_block();
                                    let got = b.create_block();
                                    b.append_block_param(got, ptr_ty);
                                    b.append_block_param(got, types::I32);
                                    b.ins()
                                        .brif(has_c, got, &[ca.into(), cs.into()], cold, &[]);

                                    b.switch_to_block(cold);
                                    let (a, s) = pic::emit_unbox_obj_addr_and_shape(
                                        &mut b, ptr_ty, mem_trusted, obj, objs_ptr, slow,
                                    );
                                    b.def_var(rc.addr_var, a);
                                    b.def_var(rc.shape_var, s);
                                    b.ins().jump(got, &[a.into(), s.into()]);

                                    b.switch_to_block(got);
                                    (b.block_params(got)[0], b.block_params(got)[1])
                                }
                            } else {
                                pic::emit_unbox_obj_addr_and_shape(
                                    &mut b, ptr_ty, mem_trusted, obj, objs_ptr, slow,
                                )
                            };

                        let req_plain = atom_requires_plain_for_prop_ic(vm, ic.atom);
                        emit_prop_stub_cache_probe(
                            &mut b,
                            ptr_ty,
                            mem_trusted,
                            vm_ptr,
                            objs_ptr,
                            obj_addr,
                            obj_shape,
                            ic.atom,
                            req_plain,
                            slow,
                            done,
                        );

                        b.switch_to_block(slow);
                        let ic_c = b.ins().iconst(types::I32, ic_idx as i64);
                        let site_c = b.ins().iconst(
                            types::I64,
                            (((chunk_idx as u64) << 32) | (pc as u64)) as i64,
                        );
                        let call = b.ins().call(h.get_prop, &[vm_ptr, obj, ic_c, site_c]);
                        let sres = b.inst_results(call)[0];
                        emit_check_exc(&mut b, sres);
                        on_vm_mutating_call(&mut b);
                        b.ins().jump(done, &[sres.into()]);

                        b.switch_to_block(done);
                        let res = b.block_params(done)[0];
                        b.def_var(reg_vars[ins.dst as usize], res);
                        invalidate_reg(&mut b, ins.dst);
                    }
                }
                Op::DefineProp => {
                    let obj = b.use_var(reg_vars[ins.dst as usize]);
                    let val = b.use_var(reg_vars[ins.a as usize]);
                    let ch_c = b.ins().iconst(types::I32, chunk_idx as i64);
                    let ic_c = b.ins().iconst(types::I32, ins.b as i64);
                    b.ins().call(h.define_prop, &[vm_ptr, obj, val, ch_c, ic_c]);
                    on_vm_mutating_call(&mut b);
                }
                Op::SetProp => {
                    if let Some(&(sid, fidx)) = sroa_plan.set_prop_at.get(&pc) {
                        let val = b.use_var(reg_vars[ins.a as usize]);
                        if let Some(fb_var) = sroa_fallback_vars[sid] {
                            let fb_v = b.use_var(fb_var);
                            let is_virt = b.ins().icmp(IntCC::Equal, fb_v, empty_val_c);
                            let virt_blk = b.create_block();
                            let cold = b.create_block();
                            b.set_cold_block(cold);
                            let done = b.create_block();
                            b.ins().brif(is_virt, virt_blk, &[], cold, &[]);

                            b.switch_to_block(virt_blk);
                            b.def_var(sroa_field_vars[sid][fidx], val);
                            b.ins().jump(done, &[]);

                            b.switch_to_block(cold);
                            let ic_c = b.ins().iconst(types::I32, ins.b as i64);
                            let site_c = b.ins().iconst(
                                types::I64,
                                (((chunk_idx as u64) << 32) | (pc as u64)) as i64,
                            );
                            let call = b
                                .ins()
                                .call(h.set_prop, &[vm_ptr, fb_v, val, ic_c, site_c]);
                            let status = b.inst_results(call)[0];
                            emit_check_exc(&mut b, status);
                            on_vm_mutating_call(&mut b);
                            b.ins().jump(done, &[]);

                            b.switch_to_block(done);
                        } else {
                            b.def_var(sroa_field_vars[sid][fidx], val);
                        }
                        continue;
                    }
                    let obj = b.use_var(reg_vars[ins.dst as usize]);
                    let val = b.use_var(reg_vars[ins.a as usize]);
                    let ic_idx = ins.b as usize;
                    let ic = prop_ics[ic_idx];
                    if ins.op == Op::SetProp
                        && ic.state == 1
                        && pic::validate_set_prop_overwrite_for_inline(
                            vm,
                            ic.shape_id,
                            ic.slot,
                            ic.atom,
                        )
                    {
                        let objs_ptr = b.use_var(objs_ptr_var);
                        let ov_hdrs_ptr = ov_hdrs_ptr_var.map_or(zero_ptr, |v| b.use_var(v));
                        let cached_entry = shape_cache
                            .iter()
                            .enumerate()
                            .find(|(_, sc)| sc.reg == ins.dst && sc.shape_id == ic.shape_id)
                            .map(|(idx, sc)| (idx, sc.var));
                        let reg_obj_entry = reg_obj_cache
                            .iter()
                            .enumerate()
                            .find(|(_, rc)| rc.reg == ins.dst)
                            .map(|(ridx, rc)| (ridx, rc.addr_var, rc.shape_var));

                        let slow = b.create_block();
                        b.set_cold_block(slow);
                        let done = b.create_block();
                        let mut sec_cell_ptr: Option<usize> = None;

                        if let Some((idx, v)) = cached_entry {
                            if (verified_shapes_at_pc[pc] & (1u8 << idx)) != 0 {
                                let verified_ro = reg_obj_entry.filter(|&(ridx, _, _)| {
                                    (verified_reg_objs_at_pc[pc] & (1u8 << ridx)) != 0
                                });
                                let miss_v_blk = if verified_ro.is_some() {
                                    let mb = b.create_block();
                                    b.set_cold_block(mb);
                                    mb
                                } else {
                                    slow
                                };
                                let fast_store = b.create_block();
                                let v_addr = b.use_var(v);
                                let has_v = b.ins().icmp_imm_s(IntCC::NotEqual, v_addr, 0);
                                b.ins().brif(has_v, fast_store, &[], miss_v_blk, &[]);

                                b.switch_to_block(fast_store);
                                if (verified_writable_at_pc[pc] & (1u8 << idx)) != 0 {
                                    pic::emit_store_slot_unchecked(
                                        &mut b,
                                        ptr_ty,
                                        mem_trusted,
                                        v_addr,
                                        ov_hdrs_ptr,
                                        ic.slot,
                                        val,
                                        None,
                                        slow,
                                    );
                                } else {
                                    pic::emit_store_slot_guarded(
                                        &mut b,
                                        ptr_ty,
                                        mem_trusted,
                                        v_addr,
                                        ov_hdrs_ptr,
                                        ic.slot,
                                        val,
                                        None,
                                        slow,
                                    );
                                }
                                b.ins().jump(done, &[]);

                                if let Some((_, r_addr_var, r_shape_var)) = verified_ro {
                                    let mut cell = Box::new(JitSetPropIcCell::EMPTY);
                                    let cell_ptr = (&mut *cell as *mut JitSetPropIcCell) as usize;
                                    set_prop_ic_cells.push(cell);
                                    sec_cell_ptr = Some(cell_ptr);
                                    b.switch_to_block(miss_v_blk);
                                    let ca = b.use_var(r_addr_var);
                                    let cs = b.use_var(r_shape_var);
                                    let has_c = b.ins().icmp_imm_s(IntCC::NotEqual, ca, 0);
                                    let sec_ic = b.create_block();
                                    let sec_ow = b.create_block();
                                    let sec_tr = b.create_block();
                                    b.append_block_param(sec_tr, types::I32);
                                    b.ins().brif(has_c, sec_ic, &[], slow, &[]);
                                    b.switch_to_block(sec_ic);
                                    emit_runtime_2way_set_ic_given_obj(
                                        &mut b,
                                        ptr_ty,
                                        mem_trusted,
                                        vm_ptr,
                                        ca,
                                        cs,
                                        val,
                                        cell_ptr,
                                        slow,
                                        sec_ow,
                                        sec_tr,
                                    );
                                    b.switch_to_block(sec_ow);
                                    if !prop_val_cache.is_empty() {
                                        let emp =
                                            b.ins().iconst(types::I64, Value::EMPTY.bits() as i64);
                                        for pv in &prop_val_cache {
                                            b.def_var(pv.var, emp);
                                        }
                                    }
                                    b.ins().jump(done, &[]);
                                    b.switch_to_block(sec_tr);
                                    let new_sh = b.block_params(sec_tr)[0];
                                    on_inline_shape_transition(&mut b, ins.dst, ca, new_sh, None);
                                    b.ins().jump(done, &[]);
                                }
                            } else {
                                let mut cell = Box::new(JitSetPropIcCell::EMPTY);
                                let cell_ptr = (&mut *cell as *mut JitSetPropIcCell) as usize;
                                set_prop_ic_cells.push(cell);
                                sec_cell_ptr = Some(cell_ptr);
                                let (obj_addr, shape) = pic::emit_unbox_obj_addr_and_shape(
                                    &mut b, ptr_ty, mem_trusted, obj, objs_ptr, slow,
                                );
                                if let Some((_, r_addr_var, r_shape_var)) = reg_obj_entry {
                                    b.def_var(r_addr_var, obj_addr);
                                    b.def_var(r_shape_var, shape);
                                }
                                let fast_store = b.create_block();
                                let sec_ic = b.create_block();
                                let sec_ow = b.create_block();
                                let sec_tr = b.create_block();
                                b.append_block_param(sec_tr, types::I32);
                                let shape_match =
                                    b.ins().icmp_imm_s(IntCC::Equal, shape, ic.shape_id as i64);
                                b.ins().brif(shape_match, fast_store, &[], sec_ic, &[]);

                                b.switch_to_block(fast_store);
                                b.def_var(v, obj_addr);
                                pic::emit_store_slot_guarded(
                                    &mut b,
                                    ptr_ty,
                                    mem_trusted,
                                    obj_addr,
                                    ov_hdrs_ptr,
                                    ic.slot,
                                    val,
                                    None,
                                    slow,
                                );
                                b.ins().jump(done, &[]);

                                b.switch_to_block(sec_ic);
                                emit_runtime_2way_set_ic_given_obj(
                                    &mut b,
                                    ptr_ty,
                                    mem_trusted,
                                    vm_ptr,
                                    obj_addr,
                                    shape,
                                    val,
                                    cell_ptr,
                                    slow,
                                    sec_ow,
                                    sec_tr,
                                );
                                b.switch_to_block(sec_ow);
                                if !prop_val_cache.is_empty() {
                                    let emp =
                                        b.ins().iconst(types::I64, Value::EMPTY.bits() as i64);
                                    for pv in &prop_val_cache {
                                        b.def_var(pv.var, emp);
                                    }
                                }
                                b.ins().jump(done, &[]);
                                b.switch_to_block(sec_tr);
                                let new_sh = b.block_params(sec_tr)[0];
                                on_inline_shape_transition(&mut b, ins.dst, obj_addr, new_sh, None);
                                b.ins().jump(done, &[]);
                            }
                        } else {
                            let mut cell = Box::new(JitSetPropIcCell::EMPTY);
                            let cell_ptr = (&mut *cell as *mut JitSetPropIcCell) as usize;
                            set_prop_ic_cells.push(cell);
                            sec_cell_ptr = Some(cell_ptr);
                            let (obj_addr, shape) = pic::emit_unbox_obj_addr_and_shape(
                                &mut b, ptr_ty, mem_trusted, obj, objs_ptr, slow,
                            );
                            if let Some((_, r_addr_var, r_shape_var)) = reg_obj_entry {
                                b.def_var(r_addr_var, obj_addr);
                                b.def_var(r_shape_var, shape);
                            }
                            let fast_store = b.create_block();
                            let sec_ic = b.create_block();
                            let sec_ow = b.create_block();
                            let sec_tr = b.create_block();
                            b.append_block_param(sec_tr, types::I32);
                            let shape_match =
                                b.ins().icmp_imm_s(IntCC::Equal, shape, ic.shape_id as i64);
                            b.ins().brif(shape_match, fast_store, &[], sec_ic, &[]);

                            b.switch_to_block(fast_store);
                            pic::emit_store_slot_guarded(
                                &mut b,
                                ptr_ty,
                                mem_trusted,
                                obj_addr,
                                ov_hdrs_ptr,
                                ic.slot,
                                val,
                                None,
                                slow,
                            );
                            b.ins().jump(done, &[]);

                            b.switch_to_block(sec_ic);
                            emit_runtime_2way_set_ic_given_obj(
                                &mut b,
                                ptr_ty,
                                mem_trusted,
                                vm_ptr,
                                obj_addr,
                                shape,
                                val,
                                cell_ptr,
                                slow,
                                sec_ow,
                                sec_tr,
                            );
                            b.switch_to_block(sec_ow);
                            if !prop_val_cache.is_empty() {
                                let emp = b.ins().iconst(types::I64, Value::EMPTY.bits() as i64);
                                for pv in &prop_val_cache {
                                    b.def_var(pv.var, emp);
                                }
                            }
                            b.ins().jump(done, &[]);
                            b.switch_to_block(sec_tr);
                            let new_sh = b.block_params(sec_tr)[0];
                            on_inline_shape_transition(&mut b, ins.dst, obj_addr, new_sh, None);
                            b.ins().jump(done, &[]);
                        }

                        b.switch_to_block(slow);
                        let ic_c = b.ins().iconst(types::I32, ic_idx as i64);
                        let site_c = b.ins().iconst(types::I64, (((chunk_idx as u64) << 32) | (pc as u64)) as i64);
                        let status = if let Some(cptr_u) = sec_cell_ptr {
                            let cptr_c = b.ins().iconst(ptr_ty, cptr_u as i64);
                            let call = b.ins().call(
                                h.set_prop_fill_ic,
                                &[vm_ptr, obj, val, ic_c, site_c, cptr_c],
                            );
                            b.inst_results(call)[0]
                        } else {
                            let call = b.ins().call(h.set_prop, &[vm_ptr, obj, val, ic_c, site_c]);
                            b.inst_results(call)[0]
                        };
                        emit_check_exc(&mut b, status);
                        on_vm_mutating_call(&mut b);
                        b.ins().jump(done, &[]);

                        b.switch_to_block(done);
                        if !prop_val_cache.is_empty() {
                            let emp = b.ins().iconst(types::I64, Value::EMPTY.bits() as i64);
                            for pv in &prop_val_cache {
                                if pv.shape_id == ic.shape_id && pv.slot == ic.slot {
                                    b.def_var(pv.var, emp);
                                }
                            }
                        }
                    } else if ins.op == Op::SetProp
                        && ic.state == 2
                        && pic::validate_set_prop_transition_for_inline(
                            vm,
                            ic.shape_id,
                            ic.target_shape_id,
                            ic.slot,
                            ic.atom,
                        )
                    {
                        // Ultra-compact 4-block monomorphic inline shape-transition store (AST node
                        // builders, class constructors): single fused `(shape, kind/flags, proto_epoch)`
                        // guard, updates `inline_slots[slot]`, `obj.shape = target_shape_id`, AND
                        // `obj.slot_len = slot + 1` (GC-sound!), propagating SSA `shape_cache`
                        // WITHOUT `on_vm_mutating_call()`!
                        let objs_ptr = b.use_var(objs_ptr_var);
                        let ov_hdrs_ptr = ov_hdrs_ptr_var.map_or(zero_ptr, |v| b.use_var(v));
                        let cached_entry = shape_cache
                            .iter()
                            .enumerate()
                            .find(|(_, sc)| sc.reg == ins.dst && sc.shape_id == ic.shape_id)
                            .map(|(idx, sc)| (idx, sc.var));

                        let slow = b.create_block();
                        b.set_cold_block(slow);
                        let done = b.create_block();

                        if let Some((idx, v)) = cached_entry.filter(|&(idx, _)| {
                            (verified_shapes_at_pc[pc] & (1u8 << idx)) != 0
                        }) {
                            let fast_store = b.create_block();
                            let v_addr = b.use_var(v);
                            let has_v = b.ins().icmp_imm_s(IntCC::NotEqual, v_addr, 0);
                            let cur_ep = b.ins().load(types::I64, mem_trusted, vm_ptr, 56);
                            let exp_ep =
                                b.ins().iconst(types::I64, expected_proto_epoch as i64);
                            let ep_ok = b.ins().icmp(IntCC::Equal, cur_ep, exp_ep);
                            let fast_ok = b.ins().band(has_v, ep_ok);
                            b.ins().brif(fast_ok, fast_store, &[], slow, &[]);

                            b.switch_to_block(fast_store);
                            if (verified_writable_at_pc[pc] & (1u8 << idx)) != 0 {
                                pic::emit_store_slot_unchecked(
                                    &mut b,
                                    ptr_ty,
                                    mem_trusted,
                                    v_addr,
                                    ov_hdrs_ptr,
                                    ic.slot,
                                    val,
                                    Some(ic.target_shape_id),
                                    slow,
                                );
                            } else {
                                pic::emit_store_slot_guarded(
                                    &mut b,
                                    ptr_ty,
                                    mem_trusted,
                                    v_addr,
                                    ov_hdrs_ptr,
                                    ic.slot,
                                    val,
                                    Some(ic.target_shape_id),
                                    slow,
                                );
                            }
                            let new_sh_c =
                                b.ins().iconst(types::I32, ic.target_shape_id as i64);
                            on_inline_shape_transition(
                                &mut b,
                                ins.dst,
                                v_addr,
                                new_sh_c,
                                Some(ic.target_shape_id),
                            );
                            b.ins().jump(done, &[]);
                        } else {
                            let (obj_addr, shape) = pic::emit_unbox_obj_addr_and_shape(
                                &mut b, ptr_ty, mem_trusted, obj, objs_ptr, slow,
                            );
                            let shape_ok =
                                b.ins().icmp_imm_s(IntCC::Equal, shape, ic.shape_id as i64);
                            let kf_ok = {
                                #[cfg(target_endian = "little")]
                                {
                                    let kf16 =
                                        b.ins().uload16(types::I32, mem_trusted, obj_addr, 4);
                                    let masked = b.ins().band_imm_u(
                                        kf16,
                                        pic::SET_PROP_KIND_FLAGS_MASK as i64,
                                    );
                                    b.ins().icmp_imm_s(IntCC::Equal, masked, 0)
                                }
                                #[cfg(not(target_endian = "little"))]
                                {
                                    let kind =
                                        b.ins().uload8(types::I32, mem_trusted, obj_addr, 4);
                                    let flags =
                                        b.ins().uload8(types::I32, mem_trusted, obj_addr, 5);
                                    let is_plain = b.ins().icmp_imm_s(IntCC::Equal, kind, 0);
                                    let restr = b.ins().band_imm_u(
                                        flags,
                                        pic::SET_PROP_FORBIDDEN_FLAGS as i64,
                                    );
                                    let ok_flags = b.ins().icmp_imm_s(IntCC::Equal, restr, 0);
                                    b.ins().band(is_plain, ok_flags)
                                }
                            };
                            let cur_ep = b.ins().load(types::I64, mem_trusted, vm_ptr, 56);
                            let exp_ep =
                                b.ins().iconst(types::I64, expected_proto_epoch as i64);
                            let ep_ok = b.ins().icmp(IntCC::Equal, cur_ep, exp_ep);
                            let s_kf = b.ins().band(shape_ok, kf_ok);
                            let all_ok = b.ins().band(s_kf, ep_ok);
                            let hit = b.create_block();
                            b.ins().brif(all_ok, hit, &[], slow, &[]);

                            b.switch_to_block(hit);
                            pic::emit_store_slot_unchecked(
                                &mut b,
                                ptr_ty,
                                mem_trusted,
                                obj_addr,
                                ov_hdrs_ptr,
                                ic.slot,
                                val,
                                Some(ic.target_shape_id),
                                slow,
                            );
                            let new_sh_c =
                                b.ins().iconst(types::I32, ic.target_shape_id as i64);
                            on_inline_shape_transition(
                                &mut b,
                                ins.dst,
                                obj_addr,
                                new_sh_c,
                                Some(ic.target_shape_id),
                            );
                            b.ins().jump(done, &[]);
                        }

                        b.switch_to_block(slow);
                        let ic_c = b.ins().iconst(types::I32, ic_idx as i64);
                        let site_c = b.ins().iconst(types::I64, (((chunk_idx as u64) << 32) | (pc as u64)) as i64);
                        let call = b.ins().call(h.set_prop, &[vm_ptr, obj, val, ic_c, site_c]);
                        let status = b.inst_results(call)[0];
                        emit_check_exc(&mut b, status);
                        on_vm_mutating_call(&mut b);
                        b.ins().jump(done, &[]);

                        b.switch_to_block(done);
                    } else if ins.op == Op::SetProp
                        && ic.state == 4
                        && ic.pic_len >= 1
                        && (ic.pic_len as usize) <= ic.entries.len()
                        && ic.entries[..(ic.pic_len as usize)].iter().all(|e| {
                            (e.kind == 1
                                && pic::validate_set_prop_overwrite_for_inline(
                                    vm, e.shape_id, e.slot, ic.atom,
                                ))
                                || (e.kind == 2
                                    && pic::validate_set_prop_transition_for_inline(
                                        vm,
                                        e.shape_id,
                                        e.target_shape_id,
                                        e.slot,
                                        ic.atom,
                                    ))
                        })
                    {
                        // 4-way polymorphic SetProp (validated overwrites + epoch-guarded inline transitions)
                        let objs_ptr = b.use_var(objs_ptr_var);
                        let ov_hdrs_ptr = ov_hdrs_ptr_var.map_or(zero_ptr, |v| b.use_var(v));
                        let slow = b.create_block();
                        b.set_cold_block(slow);
                        let done = b.create_block();

                        let entries = &ic.entries[..(ic.pic_len as usize)];
                        if entries.iter().any(|e| e.kind == 2) {
                            let cur_ep = b.ins().load(types::I64, mem_trusted, vm_ptr, 56);
                            let exp_ep =
                                b.ins().iconst(types::I64, expected_proto_epoch as i64);
                            let ep_ok = b.ins().icmp(IntCC::Equal, cur_ep, exp_ep);
                            let after_ep = b.create_block();
                            b.ins().brif(ep_ok, after_ep, &[], slow, &[]);
                            b.switch_to_block(after_ep);
                        }

                        let (obj_addr, obj_shape) =
                            if let Some(rc) = reg_obj_cache.iter().find(|rc| rc.reg == ins.dst) {
                                let ca = b.use_var(rc.addr_var);
                                let cs = b.use_var(rc.shape_var);
                                let has_c = b.ins().icmp_imm_s(IntCC::NotEqual, ca, 0);
                                let cold = b.create_block();
                                let got = b.create_block();
                                b.append_block_param(got, ptr_ty);
                                b.append_block_param(got, types::I32);
                                b.ins()
                                    .brif(has_c, got, &[ca.into(), cs.into()], cold, &[]);

                                b.switch_to_block(cold);
                                let (a, s) = pic::emit_unbox_obj_addr_and_shape(
                                    &mut b, ptr_ty, mem_trusted, obj, objs_ptr, slow,
                                );
                                b.def_var(rc.addr_var, a);
                                b.def_var(rc.shape_var, s);
                                b.ins().jump(got, &[a.into(), s.into()]);

                                b.switch_to_block(got);
                                (b.block_params(got)[0], b.block_params(got)[1])
                            } else {
                                pic::emit_unbox_obj_addr_and_shape(
                                    &mut b, ptr_ty, mem_trusted, obj, objs_ptr, slow,
                                )
                            };

                        for (ei, e) in entries.iter().enumerate() {
                            let is_last = ei + 1 == entries.len();
                            let m = b
                                .ins()
                                .icmp_imm_s(IntCC::Equal, obj_shape, e.shape_id as i64);
                            let hit = b.create_block();
                            let next = if is_last { slow } else { b.create_block() };
                            b.ins().brif(m, hit, &[], next, &[]);

                            b.switch_to_block(hit);
                            let target_opt = if e.kind == 2 {
                                Some(e.target_shape_id)
                            } else {
                                None
                            };
                            pic::emit_store_slot_guarded(
                                &mut b,
                                ptr_ty,
                                mem_trusted,
                                obj_addr,
                                ov_hdrs_ptr,
                                e.slot,
                                val,
                                target_opt,
                                slow,
                            );
                            if e.kind == 2 {
                                let new_sh_c =
                                    b.ins().iconst(types::I32, e.target_shape_id as i64);
                                on_inline_shape_transition(
                                    &mut b,
                                    ins.dst,
                                    obj_addr,
                                    new_sh_c,
                                    Some(e.target_shape_id),
                                );
                            } else if !prop_val_cache.is_empty() {
                                let emp = b.ins().iconst(types::I64, Value::EMPTY.bits() as i64);
                                for pv in &prop_val_cache {
                                    if pv.shape_id == e.shape_id && pv.slot == e.slot {
                                        b.def_var(pv.var, emp);
                                    }
                                }
                            }
                            b.ins().jump(done, &[]);

                            if !is_last {
                                b.switch_to_block(next);
                            }
                        }

                        b.switch_to_block(slow);
                        let ic_c = b.ins().iconst(types::I32, ic_idx as i64);
                        let site_c = b.ins().iconst(types::I64, (((chunk_idx as u64) << 32) | (pc as u64)) as i64);
                        let call = b.ins().call(h.set_prop, &[vm_ptr, obj, val, ic_c, site_c]);
                        let status = b.inst_results(call)[0];
                        emit_check_exc(&mut b, status);
                        on_vm_mutating_call(&mut b);
                        b.ins().jump(done, &[]);

                        b.switch_to_block(done);
                    } else if ins.op == Op::SetProp && vm.interner.resolve(ic.atom) != "__proto__"
                    {
                        // Self-healing 2-way MRU runtime `JitSetPropIcCell` for cold (`ic.state == 0`),
                        // megamorphic (`ic.state == 255`), and unspecialized `SetProp` sites:
                        // supports inline overwrite, overflow overwrite, AND inline shape transitions!
                        let mut cell = Box::new(JitSetPropIcCell::EMPTY);
                        let cell_ptr = (&mut *cell as *mut JitSetPropIcCell) as usize;
                        set_prop_ic_cells.push(cell);
                        let objs_ptr = b.use_var(objs_ptr_var);
                        let slow = b.create_block();
                        b.set_cold_block(slow);
                        let hit_ow = b.create_block();
                        let hit_tr = b.create_block();
                        b.append_block_param(hit_tr, types::I32);
                        let done = b.create_block();

                        let (obj_addr, obj_shape) =
                            if let Some((ridx, rc)) = reg_obj_cache
                                .iter()
                                .enumerate()
                                .find(|(_, rc)| rc.reg == ins.dst)
                            {
                                let ca = b.use_var(rc.addr_var);
                                let cs = b.use_var(rc.shape_var);
                                let has_c = b.ins().icmp_imm_s(IntCC::NotEqual, ca, 0);
                                if (verified_reg_objs_at_pc[pc] & (1u8 << ridx)) != 0 {
                                    let got = b.create_block();
                                    b.ins().brif(has_c, got, &[], slow, &[]);
                                    b.switch_to_block(got);
                                    (ca, cs)
                                } else {
                                    let cold = b.create_block();
                                    let got = b.create_block();
                                    b.append_block_param(got, ptr_ty);
                                    b.append_block_param(got, types::I32);
                                    b.ins()
                                        .brif(has_c, got, &[ca.into(), cs.into()], cold, &[]);

                                    b.switch_to_block(cold);
                                    let (a, s) = pic::emit_unbox_obj_addr_and_shape(
                                        &mut b, ptr_ty, mem_trusted, obj, objs_ptr, slow,
                                    );
                                    b.def_var(rc.addr_var, a);
                                    b.def_var(rc.shape_var, s);
                                    b.ins().jump(got, &[a.into(), s.into()]);

                                    b.switch_to_block(got);
                                    (b.block_params(got)[0], b.block_params(got)[1])
                                }
                            } else {
                                pic::emit_unbox_obj_addr_and_shape(
                                    &mut b, ptr_ty, mem_trusted, obj, objs_ptr, slow,
                                )
                            };
                        emit_runtime_2way_set_ic_given_obj(
                            &mut b,
                            ptr_ty,
                            mem_trusted,
                            vm_ptr,
                            obj_addr,
                            obj_shape,
                            val,
                            cell_ptr,
                            slow,
                            hit_ow,
                            hit_tr,
                        );

                        b.switch_to_block(hit_ow);
                        if !prop_val_cache.is_empty() {
                            let emp = b.ins().iconst(types::I64, Value::EMPTY.bits() as i64);
                            for pv in &prop_val_cache {
                                b.def_var(pv.var, emp);
                            }
                        }
                        b.ins().jump(done, &[]);

                        b.switch_to_block(hit_tr);
                        let new_sh = b.block_params(hit_tr)[0];
                        on_inline_shape_transition(&mut b, ins.dst, obj_addr, new_sh, None);
                        b.ins().jump(done, &[]);

                        b.switch_to_block(slow);
                        let ic_c = b.ins().iconst(types::I32, ic_idx as i64);
                        let site_c = b.ins().iconst(types::I64, (((chunk_idx as u64) << 32) | (pc as u64)) as i64);
                        let cptr_c = b.ins().iconst(ptr_ty, cell_ptr as i64);
                        let call = b.ins().call(
                            h.set_prop_fill_ic,
                            &[vm_ptr, obj, val, ic_c, site_c, cptr_c],
                        );
                        let status = b.inst_results(call)[0];
                        emit_check_exc(&mut b, status);
                        on_vm_mutating_call(&mut b);
                        b.ins().jump(done, &[]);

                        b.switch_to_block(done);
                    } else {
                        let ic_c = b.ins().iconst(types::I32, ic_idx as i64);
                        let site_c = b.ins().iconst(types::I64, (((chunk_idx as u64) << 32) | (pc as u64)) as i64);
                        let call = b.ins().call(h.set_prop, &[vm_ptr, obj, val, ic_c, site_c]);
                        let status = b.inst_results(call)[0];
                        emit_check_exc(&mut b, status);
                        on_vm_mutating_call(&mut b);
                    }
                }
                Op::GetElem => {
                    let obj = b.use_var(reg_vars[ins.a as usize]);
                    let key = b.use_var(reg_vars[ins.b as usize]);
                    let cached_ta_entry = ta_cache.iter().find(|tc| tc.reg == ins.a);

                    // Ultra-compact specialized TypedArray load (6 blocks, ZERO dense-array /
                    // string-prop / 4-way-kind overhead!) when `ins.a` has a verified `hint_kind`.
                    if let Some(tc) = cached_ta_entry.filter(|tc| tc.hint_kind.is_some()) {
                        let hk = tc.hint_kind.unwrap();
                        let ta_hit_blk = b.create_block();
                        let ta_miss_blk = b.create_block();
                        b.set_cold_block(ta_miss_blk);
                        let ta_resolved_blk = b.create_block();
                        let ta_load_blk = b.create_block();
                        b.append_block_param(ta_load_blk, ptr_ty);
                        b.append_block_param(ta_load_blk, ptr_ty);
                        let slow = b.create_block();
                        b.set_cold_block(slow);
                        let done = b.create_block();
                        b.append_block_param(done, types::I64);

                        let cached_obj = b.use_var(tc.obj_var);
                        let is_same_ta = b.ins().icmp(IntCC::Equal, obj, cached_obj);
                        b.ins().brif(is_same_ta, ta_hit_blk, &[], ta_miss_blk, &[]);

                        b.switch_to_block(ta_hit_blk);
                        let key_is_int = emit_is_tag(&mut b, key, TAG_INT);
                        let idx32 = b.ins().ireduce(types::I32, key);
                        let idx_u = b.ins().uextend(ptr_ty, idx32);
                        let tlen = b.use_var(tc.len_var);
                        let in_b = b.ins().icmp(IntCC::UnsignedLessThan, idx_u, tlen);
                        let ta_ok = b.ins().band(key_is_int, in_b);
                        let tptr = b.use_var(tc.ptr_var);
                        b.ins().brif(
                            ta_ok,
                            ta_load_blk,
                            &[tptr.into(), idx_u.into()],
                            slow,
                            &[],
                        );

                        b.switch_to_block(ta_miss_blk);
                        let view_addr = b.ins().stack_addr(ptr_ty, ta_view_slot, 0);
                        let rcall = b.ins().call(h.resolve_ta_view, &[vm_ptr, obj, view_addr]);
                        let rok = b.inst_results(rcall)[0];
                        let is_ok = b.ins().icmp_imm_s(IntCC::NotEqual, rok, 0);
                        b.ins().brif(is_ok, ta_resolved_blk, &[], slow, &[]);

                        b.switch_to_block(ta_resolved_blk);
                        let tptr2 = b.ins().load(ptr_ty, mem_trusted, view_addr, 0);
                        let tlen2 = b.ins().load(ptr_ty, mem_trusted, view_addr, 8);
                        let tkind2 = b.ins().load(types::I32, mem_trusted, view_addr, 16);
                        let kind_ok = b.ins().icmp_imm_s(IntCC::Equal, tkind2, hk as i64);
                        let new_cobj = b.ins().select(kind_ok, obj, zero_i64);
                        b.def_var(tc.obj_var, new_cobj);
                        b.def_var(tc.ptr_var, tptr2);
                        b.def_var(tc.len_var, tlen2);
                        let key_is_int2 = emit_is_tag(&mut b, key, TAG_INT);
                        let idx32_2 = b.ins().ireduce(types::I32, key);
                        let idx_u2 = b.ins().uextend(ptr_ty, idx32_2);
                        let in_b2 = b.ins().icmp(IntCC::UnsignedLessThan, idx_u2, tlen2);
                        let k_and_b = b.ins().band(key_is_int2, in_b2);
                        let all_ok = b.ins().band(kind_ok, k_and_b);
                        b.ins().brif(
                            all_ok,
                            ta_load_blk,
                            &[tptr2.into(), idx_u2.into()],
                            slow,
                            &[],
                        );

                        b.switch_to_block(ta_load_blk);
                        let lp = b.block_params(ta_load_blk)[0];
                        let li = b.block_params(ta_load_blk)[1];
                        typed_array::emit_ta_load_exact(
                            &mut b,
                            mem_plain,
                            lp,
                            li,
                            hk,
                            bitwise_only_regs[ins.dst as usize],
                            done,
                        );

                        b.switch_to_block(slow);
                        let call = b.ins().call(h.get_elem, &[vm_ptr, obj, key]);
                        let sres = b.inst_results(call)[0];
                        emit_check_exc(&mut b, sres);
                        on_vm_mutating_call(&mut b);
                        b.ins().jump(done, &[sres.into()]);

                        b.switch_to_block(done);
                        let res = b.block_params(done)[0];
                        b.def_var(reg_vars[ins.dst as usize], res);
                        invalidate_reg(&mut b, ins.dst);
                    } else if reg_plain_hints.get(ins.a as usize).copied().unwrap_or(false) {
                        // Ultra-compact specialized plain-object string-key load (`out[cfg.plan]`)
                        // backed by a GC-sound 3-way runtime `(shape_id, str_id, gc_gen) -> byte_off` IC!
                        let mut cell = Box::new(ts_typed::StrElemIcCell::EMPTY);
                        let cell_ptr_u = (&mut *cell as *mut ts_typed::StrElemIcCell) as usize;
                        str_elem_ic_cells.push(cell);

                        let slow = b.create_block();
                        b.set_cold_block(slow);
                        let done = b.create_block();
                        b.append_block_param(done, types::I64);

                        let obj_tag = b.ins().iconst(types::I64, TAG_OBJ as i64);
                        let str_tag = b.ins().iconst(types::I64, TAG_STR as i64);
                        let x_obj = b.ins().bxor(obj, obj_tag);
                        let x_skey = b.ins().bxor(key, str_tag);
                        let os_ok = b.ins().bor(x_obj, x_skey);
                        let os_sh = b.ins().ushr_imm_u(os_ok, 48);
                        let is_obj_str = b.ins().icmp_imm_s(IntCC::Equal, os_sh, 0);
                        let fast_str_prop = b.create_block();
                        b.ins().brif(is_obj_str, fast_str_prop, &[], slow, &[]);

                        b.switch_to_block(fast_str_prop);
                        let sp_objs = b.use_var(objs_ptr_var);
                        ts_typed::emit_str_elem_ic_lookup(
                            &mut b,
                            ptr_ty,
                            mem_trusted,
                            vm_ptr,
                            sp_objs,
                            obj,
                            key,
                            cell_ptr_u,
                            h.get_str_elem_fill_ic,
                            slow,
                            done,
                        );

                        b.switch_to_block(slow);
                        let call = b.ins().call(h.get_elem, &[vm_ptr, obj, key]);
                        let sres = b.inst_results(call)[0];
                        emit_check_exc(&mut b, sres);
                        on_vm_mutating_call(&mut b);
                        b.ins().jump(done, &[sres.into()]);

                        b.switch_to_block(done);
                        let res = b.block_params(done)[0];
                        b.def_var(reg_vars[ins.dst as usize], res);
                        invalidate_reg(&mut b, ins.dst);
                    } else if reg_arr_hints.get(ins.a as usize).copied().unwrap_or(false)
                        && arr_cache.iter().any(|ac| ac.reg == ins.a)
                    {
                        // Ultra-compact specialized dense-array load (6 blocks, ZERO TypedArray /
                        // string-prop IR overhead when `ins.a` is a local `NewArray`!).
                        let (data_var, len_var) = arr_cache
                            .iter()
                            .find(|ac| ac.reg == ins.a)
                            .map(|ac| (ac.data_var, ac.len_var))
                            .unwrap();
                        let cached_key = b.create_block();
                        let miss_arr = b.create_block();
                        b.set_cold_block(miss_arr);
                        let chk_arr = b.create_block();
                        let chk_bounds = b.create_block();
                        let fast_load = b.create_block();
                        b.append_block_param(fast_load, ptr_ty);
                        b.append_block_param(fast_load, ptr_ty);
                        let slow = b.create_block();
                        b.set_cold_block(slow);
                        let done = b.create_block();
                        b.append_block_param(done, types::I64);

                        let dptr = b.use_var(data_var);
                        let has_dptr = b.ins().icmp_imm_s(IntCC::NotEqual, dptr, 0);
                        b.ins().brif(has_dptr, cached_key, &[], miss_arr, &[]);

                        b.switch_to_block(cached_key);
                        let key_is_int = emit_is_tag(&mut b, key, TAG_INT);
                        let idx32 = b.ins().ireduce(types::I32, key);
                        let idx_u = b.ins().uextend(ptr_ty, idx32);
                        let alen = b.use_var(len_var);
                        let in_bounds = b.ins().icmp(IntCC::UnsignedLessThan, idx_u, alen);
                        let fast_ok = b.ins().band(key_is_int, in_bounds);
                        b.ins().brif(
                            fast_ok,
                            fast_load,
                            &[dptr.into(), idx_u.into()],
                            slow,
                            &[],
                        );

                        b.switch_to_block(miss_arr);
                        let obj_tag = b.ins().iconst(types::I64, TAG_OBJ as i64);
                        let int_tag = b.ins().iconst(types::I64, TAG_INT as i64);
                        let x_obj = b.ins().bxor(obj, obj_tag);
                        let x_key = b.ins().bxor(key, int_tag);
                        let both_ok = b.ins().bor(x_obj, x_key);
                        let shifted = b.ins().ushr_imm_u(both_ok, 48);
                        let tags_ok = b.ins().icmp_imm_s(IntCC::Equal, shifted, 0);
                        b.ins().brif(tags_ok, chk_arr, &[], slow, &[]);

                        b.switch_to_block(chk_arr);
                        let obj_id32 = b.ins().ireduce(types::I32, obj);
                        let obj_id = b.ins().uextend(ptr_ty, obj_id32);
                        let objs_ptr = b.use_var(objs_ptr_var);
                        let obj_off = b.ins().ishl_imm_u(obj_id, 6);
                        let obj_addr = b.ins().iadd(objs_ptr, obj_off);
                        let kind = b.ins().load(types::I8, mem_trusted, obj_addr, 4);
                        let is_arr = b.ins().icmp_imm_s(
                            IntCC::Equal,
                            kind,
                            kodra_vm::ObjKind::Array as i64,
                        );
                        b.ins().brif(is_arr, chk_bounds, &[], slow, &[]);

                        b.switch_to_block(chk_bounds);
                        let extra32 = b.ins().load(types::I32, mem_trusted, obj_addr, 8);
                        let extra = b.ins().uextend(ptr_ty, extra32);
                        let hdrs_ptr = b.ins().load(ptr_ty, mem_trusted, vm_ptr, 32);
                        let hdr_off = b.ins().ishl_imm_u(extra, 4);
                        let hdr_addr = b.ins().iadd(hdrs_ptr, hdr_off);
                        let data_ptr = b.ins().load(ptr_ty, mem_trusted, hdr_addr, 0);
                        let arr_len = b.ins().load(ptr_ty, mem_trusted, hdr_addr, 8);
                        b.def_var(data_var, data_ptr);
                        b.def_var(len_var, arr_len);
                        let idx32 = b.ins().ireduce(types::I32, key);
                        let idx_u = b.ins().uextend(ptr_ty, idx32);
                        let in_bounds = b.ins().icmp(IntCC::UnsignedLessThan, idx_u, arr_len);
                        b.ins().brif(
                            in_bounds,
                            fast_load,
                            &[data_ptr.into(), idx_u.into()],
                            slow,
                            &[],
                        );

                        b.switch_to_block(fast_load);
                        let dptr = b.block_params(fast_load)[0];
                        let idx_u = b.block_params(fast_load)[1];
                        let elem_off = b.ins().ishl_imm_u(idx_u, 3);
                        let elem_addr = b.ins().iadd(dptr, elem_off);
                        let val = b.ins().load(types::I64, mem_trusted, elem_addr, 0);
                        // Sparse hole guard: branch to `slow` if slot holds `Value::EMPTY`.
                        let empty_c = b.ins().iconst(types::I64, Value::EMPTY.bits() as i64);
                        let is_hole = b.ins().icmp(IntCC::Equal, val, empty_c);
                        b.ins().brif(is_hole, slow, &[], done, &[val.into()]);

                        b.switch_to_block(slow);
                        let call = b.ins().call(h.get_elem, &[vm_ptr, obj, key]);
                        let sres = b.inst_results(call)[0];
                        emit_check_exc(&mut b, sres);
                        on_vm_mutating_call(&mut b);
                        b.ins().jump(done, &[sres.into()]);

                        b.switch_to_block(done);
                        let res = b.block_params(done)[0];
                        b.def_var(reg_vars[ins.dst as usize], res);
                        invalidate_reg(&mut b, ins.dst);
                    } else {
                        let cached_arr = arr_cache
                        .iter()
                        .find(|ac| ac.reg == ins.a)
                        .map(|ac| (ac.data_var, ac.len_var));
                    let cached_ta = cached_ta_entry.and_then(|tc| {
                        tc.kind_var
                            .map(|kv| (tc.obj_var, tc.ptr_var, tc.len_var, kv))
                    });

                    let try_ta_cache = b.create_block();
                    let cold_tags = b.create_block();
                    let chk_arr = b.create_block();
                    let chk_bounds = b.create_block();
                    let chk_ta_kind = b.create_block();
                    let chk_str_key = b.create_block();
                    let fast_load = b.create_block();
                    b.append_block_param(fast_load, ptr_ty);
                    b.append_block_param(fast_load, ptr_ty);
                    let ta_fast_load = b.create_block();
                    b.append_block_param(ta_fast_load, ptr_ty);
                    b.append_block_param(ta_fast_load, ptr_ty);
                    b.append_block_param(ta_fast_load, types::I32);
                    let slow = b.create_block();
                    let done = b.create_block();
                    b.append_block_param(done, types::I64);

                    if let Some((data_var, len_var)) = cached_arr {
                        let dptr = b.use_var(data_var);
                        let has_dptr = b.ins().icmp_imm_s(IntCC::NotEqual, dptr, 0);
                        let cached_key = b.create_block();
                        b.ins().brif(has_dptr, cached_key, &[], try_ta_cache, &[]);

                        b.switch_to_block(cached_key);
                        let key_is_int = emit_is_tag(&mut b, key, TAG_INT);
                        let idx32 = b.ins().ireduce(types::I32, key);
                        let idx_u = b.ins().uextend(ptr_ty, idx32);
                        let alen = b.use_var(len_var);
                        let in_bounds = b.ins().icmp(IntCC::UnsignedLessThan, idx_u, alen);
                        let fast_ok = b.ins().band(key_is_int, in_bounds);
                        b.ins().brif(
                            fast_ok,
                            fast_load,
                            &[dptr.into(), idx_u.into()],
                            slow,
                            &[],
                        );
                    } else {
                        b.ins().jump(try_ta_cache, &[]);
                    }

                    // Fast path 2: hoisted SSA TypedArray cache (`obj == ta_obj_var`)
                    b.switch_to_block(try_ta_cache);
                    if let Some((ta_obj_var, ta_ptr_var, ta_len_var, ta_kind_var)) = cached_ta {
                        let cached_obj = b.use_var(ta_obj_var);
                        let is_same_ta = b.ins().icmp(IntCC::Equal, obj, cached_obj);
                        let ta_key_chk = b.create_block();
                        b.ins().brif(is_same_ta, ta_key_chk, &[], cold_tags, &[]);

                        b.switch_to_block(ta_key_chk);
                        let key_is_int = emit_is_tag(&mut b, key, TAG_INT);
                        let idx32 = b.ins().ireduce(types::I32, key);
                        let idx_u = b.ins().uextend(ptr_ty, idx32);
                        let tlen = b.use_var(ta_len_var);
                        let in_b = b.ins().icmp(IntCC::UnsignedLessThan, idx_u, tlen);
                        let ta_ok = b.ins().band(key_is_int, in_b);
                        let tptr = b.use_var(ta_ptr_var);
                        let tkind = b.use_var(ta_kind_var);
                        b.ins().brif(
                            ta_ok,
                            ta_fast_load,
                            &[tptr.into(), idx_u.into(), tkind.into()],
                            slow,
                            &[],
                        );
                    } else {
                        b.ins().jump(cold_tags, &[]);
                    }

                    b.switch_to_block(cold_tags);
                    let obj_tag = b.ins().iconst(types::I64, TAG_OBJ as i64);
                    let int_tag = b.ins().iconst(types::I64, TAG_INT as i64);
                    let x_obj = b.ins().bxor(obj, obj_tag);
                    let x_key = b.ins().bxor(key, int_tag);
                    let both_ok = b.ins().bor(x_obj, x_key);
                    let shifted = b.ins().ushr_imm_u(both_ok, 48);
                    let tags_ok = b.ins().icmp_imm_s(IntCC::Equal, shifted, 0);
                    b.ins().brif(tags_ok, chk_arr, &[], chk_str_key, &[]);

                    b.switch_to_block(chk_arr);
                    let obj_id32 = b.ins().ireduce(types::I32, obj);
                    let obj_id = b.ins().uextend(ptr_ty, obj_id32);
                    let objs_ptr = b.use_var(objs_ptr_var);
                    let obj_off = b.ins().ishl_imm_u(obj_id, 6);
                    let obj_addr = b.ins().iadd(objs_ptr, obj_off);
                    let kind = b.ins().load(types::I8, mem_trusted, obj_addr, 4);
                    let is_arr =
                        b.ins()
                            .icmp_imm_s(IntCC::Equal, kind, kodra_vm::ObjKind::Array as i64);
                    b.ins().brif(is_arr, chk_bounds, &[], chk_ta_kind, &[]);

                    b.switch_to_block(chk_bounds);
                    let extra32 = b.ins().load(types::I32, mem_trusted, obj_addr, 8);
                    let extra = b.ins().uextend(ptr_ty, extra32);
                    let hdrs_ptr = b.ins().load(ptr_ty, mem_trusted, vm_ptr, 32);
                    let hdr_off = b.ins().ishl_imm_u(extra, 4);
                    let hdr_addr = b.ins().iadd(hdrs_ptr, hdr_off);
                    let data_ptr = b.ins().load(ptr_ty, mem_trusted, hdr_addr, 0);
                    let arr_len = b.ins().load(ptr_ty, mem_trusted, hdr_addr, 8);
                    if let Some((data_var, len_var)) = cached_arr {
                        b.def_var(data_var, data_ptr);
                        b.def_var(len_var, arr_len);
                    }
                    let idx32 = b.ins().ireduce(types::I32, key);
                    let idx_u = b.ins().uextend(ptr_ty, idx32);
                    let in_bounds = b.ins().icmp(IntCC::UnsignedLessThan, idx_u, arr_len);
                    b.ins().brif(
                        in_bounds,
                        fast_load,
                        &[data_ptr.into(), idx_u.into()],
                        slow,
                        &[],
                    );

                    // Cold TypedArray resolve (runs ONCE per loop!)
                    b.switch_to_block(chk_ta_kind);
                    let is_ta = b.ins().icmp_imm_s(
                        IntCC::Equal,
                        kind,
                        kodra_vm::ObjKind::TypedArray as i64,
                    );
                    let resolve_ta_blk = b.create_block();
                    b.ins().brif(is_ta, resolve_ta_blk, &[], slow, &[]);

                    b.switch_to_block(resolve_ta_blk);
                    let view_addr = b.ins().stack_addr(ptr_ty, ta_view_slot, 0);
                    let rcall = b.ins().call(h.resolve_ta_view, &[vm_ptr, obj, view_addr]);
                    let rok = b.inst_results(rcall)[0];
                    let is_ok = b.ins().icmp_imm_s(IntCC::NotEqual, rok, 0);
                    let ta_resolved_blk = b.create_block();
                    b.ins().brif(is_ok, ta_resolved_blk, &[], slow, &[]);

                    b.switch_to_block(ta_resolved_blk);
                    let tptr = b.ins().load(ptr_ty, mem_trusted, view_addr, 0);
                    let tlen = b.ins().load(ptr_ty, mem_trusted, view_addr, 8);
                    let tkind = b.ins().load(types::I32, mem_trusted, view_addr, 16);
                    if let Some((ta_obj_var, ta_ptr_var, ta_len_var, ta_kind_var)) = cached_ta {
                        b.def_var(ta_obj_var, obj);
                        b.def_var(ta_ptr_var, tptr);
                        b.def_var(ta_len_var, tlen);
                        b.def_var(ta_kind_var, tkind);
                    }
                    let idx32 = b.ins().ireduce(types::I32, key);
                    let idx_u = b.ins().uextend(ptr_ty, idx32);
                    let in_b = b.ins().icmp(IntCC::UnsignedLessThan, idx_u, tlen);
                    b.ins().brif(
                        in_b,
                        ta_fast_load,
                        &[tptr.into(), idx_u.into(), tkind.into()],
                        slow,
                        &[],
                    );

                    // Non-mutating plain-object string-key lookup (`obj[k]`) backed by a
                    // GC-sound 3-way runtime `(shape_id, str_id, gc_gen) -> byte_off` IC,
                    // plus O(1) inline ASCII `str[i]` lookup via `vm.ascii_char_sids_ptr`!
                    b.switch_to_block(chk_str_key);
                    let str_tag = b.ins().iconst(types::I64, TAG_STR as i64);
                    let x_skey = b.ins().bxor(key, str_tag);
                    let os_ok = b.ins().bor(x_obj, x_skey);
                    let os_sh = b.ins().ushr_imm_u(os_ok, 48);
                    let is_obj_str = b.ins().icmp_imm_s(IntCC::Equal, os_sh, 0);
                    let fast_str_prop = b.create_block();
                    let chk_str_idx = b.create_block();
                    b.ins()
                        .brif(is_obj_str, fast_str_prop, &[], chk_str_idx, &[]);

                    b.switch_to_block(chk_str_idx);
                    let x_sobj = b.ins().bxor(obj, str_tag);
                    let si_ok = b.ins().bor(x_sobj, x_key);
                    let si_sh = b.ins().ushr_imm_u(si_ok, 48);
                    let is_str_int = b.ins().icmp_imm_s(IntCC::Equal, si_sh, 0);
                    let fast_str_idx = b.create_block();
                    b.ins().brif(is_str_int, fast_str_idx, &[], slow, &[]);

                    b.switch_to_block(fast_str_idx);
                    let sidx32 = b.ins().ireduce(types::I32, key);
                    let str_hit_byte = b.create_block();
                    b.append_block_param(str_hit_byte, ptr_ty);
                    emit_inline_str_ascii_byte(
                        &mut b,
                        ptr_ty,
                        mem_trusted,
                        vm_ptr,
                        obj,
                        sidx32,
                        str_hit_byte,
                        slow,
                        slow,
                    );

                    b.switch_to_block(str_hit_byte);
                    let ch_b = b.block_params(str_hit_byte)[0];
                    let ascii_ptr = b.ins().load(
                        ptr_ty,
                        mem_trusted,
                        vm_ptr,
                        VM_ASCII_CHAR_SIDS_PTR_OFFSET,
                    );
                    let ch_off = b.ins().ishl_imm_u(ch_b, 2);
                    let sid_addr = b.ins().iadd(ascii_ptr, ch_off);
                    let ch_sid32 = b.ins().load(types::I32, mem_trusted, sid_addr, 0);
                    let ch_sid64 = b.ins().uextend(types::I64, ch_sid32);
                    let ch_val = b.ins().bor(ch_sid64, str_tag);
                    b.ins().jump(done, &[ch_val.into()]);

                    b.switch_to_block(fast_str_prop);
                    let mut cell = Box::new(ts_typed::StrElemIcCell::EMPTY);
                    let cell_ptr_u = (&mut *cell as *mut ts_typed::StrElemIcCell) as usize;
                    str_elem_ic_cells.push(cell);
                    let sp_objs = b.use_var(objs_ptr_var);
                    ts_typed::emit_str_elem_ic_lookup(
                        &mut b,
                        ptr_ty,
                        mem_trusted,
                        vm_ptr,
                        sp_objs,
                        obj,
                        key,
                        cell_ptr_u,
                        h.get_str_elem_fill_ic,
                        slow,
                        done,
                    );

                    b.switch_to_block(fast_load);
                    let dptr = b.block_params(fast_load)[0];
                    let idx_u = b.block_params(fast_load)[1];
                    let elem_off = b.ins().ishl_imm_u(idx_u, 3);
                    let elem_addr = b.ins().iadd(dptr, elem_off);
                    let val = b.ins().load(types::I64, mem_trusted, elem_addr, 0);
                    // Sparse hole guard: branch to `slow` if slot holds `Value::EMPTY`.
                    let empty_c = b.ins().iconst(types::I64, Value::EMPTY.bits() as i64);
                    let is_hole = b.ins().icmp(IntCC::Equal, val, empty_c);
                    b.ins().brif(is_hole, slow, &[], done, &[val.into()]);

                    b.switch_to_block(ta_fast_load);
                    let tptr = b.block_params(ta_fast_load)[0];
                    let idx_u = b.block_params(ta_fast_load)[1];
                    let tkind = b.block_params(ta_fast_load)[2];
                    typed_array::emit_ta_load(
                        &mut b,
                        mem_plain,
                        tptr,
                        idx_u,
                        tkind,
                        bitwise_only_regs[ins.dst as usize],
                        slow,
                        done,
                    );

                    b.switch_to_block(slow);
                    let call = b.ins().call(h.get_elem, &[vm_ptr, obj, key]);
                    let sres = b.inst_results(call)[0];
                    emit_check_exc(&mut b, sres);
                    on_vm_mutating_call(&mut b);
                    b.ins().jump(done, &[sres.into()]);

                    b.switch_to_block(done);
                    let res = b.block_params(done)[0];
                    b.def_var(reg_vars[ins.dst as usize], res);
                    invalidate_reg(&mut b, ins.dst);
                    }
                }
                Op::SetElem => {
                    let obj = b.use_var(reg_vars[ins.dst as usize]);
                    let key = b.use_var(reg_vars[ins.a as usize]);
                    let val = b.use_var(reg_vars[ins.b as usize]);
                    let cached_ta_entry = ta_cache.iter().find(|tc| tc.reg == ins.dst);

                    // Ultra-compact specialized TypedArray store (6 blocks, ZERO dense-array /
                    // string-prop / 4-way-kind overhead!) when `ins.dst` has a verified `hint_kind`.
                    if let Some(tc) = cached_ta_entry.filter(|tc| tc.hint_kind.is_some()) {
                        let hk = tc.hint_kind.unwrap();
                        let ta_hit_blk = b.create_block();
                        let ta_miss_blk = b.create_block();
                        b.set_cold_block(ta_miss_blk);
                        let ta_resolved_blk = b.create_block();
                        let ta_store_blk = b.create_block();
                        b.append_block_param(ta_store_blk, ptr_ty);
                        b.append_block_param(ta_store_blk, ptr_ty);
                        let slow = b.create_block();
                        b.set_cold_block(slow);
                        let done = b.create_block();

                        let cached_obj = b.use_var(tc.obj_var);
                        let is_same_ta = b.ins().icmp(IntCC::Equal, obj, cached_obj);
                        b.ins().brif(is_same_ta, ta_hit_blk, &[], ta_miss_blk, &[]);

                        b.switch_to_block(ta_hit_blk);
                        let key_is_int = emit_is_tag(&mut b, key, TAG_INT);
                        let idx32 = b.ins().ireduce(types::I32, key);
                        let idx_u = b.ins().uextend(ptr_ty, idx32);
                        let tlen = b.use_var(tc.len_var);
                        let in_b = b.ins().icmp(IntCC::UnsignedLessThan, idx_u, tlen);
                        let ta_ok = b.ins().band(key_is_int, in_b);
                        let tptr = b.use_var(tc.ptr_var);
                        b.ins().brif(
                            ta_ok,
                            ta_store_blk,
                            &[tptr.into(), idx_u.into()],
                            slow,
                            &[],
                        );

                        b.switch_to_block(ta_miss_blk);
                        let view_addr = b.ins().stack_addr(ptr_ty, ta_view_slot, 0);
                        let rcall = b.ins().call(h.resolve_ta_view, &[vm_ptr, obj, view_addr]);
                        let rok = b.inst_results(rcall)[0];
                        let is_ok = b.ins().icmp_imm_s(IntCC::NotEqual, rok, 0);
                        b.ins().brif(is_ok, ta_resolved_blk, &[], slow, &[]);

                        b.switch_to_block(ta_resolved_blk);
                        let tptr2 = b.ins().load(ptr_ty, mem_trusted, view_addr, 0);
                        let tlen2 = b.ins().load(ptr_ty, mem_trusted, view_addr, 8);
                        let tkind2 = b.ins().load(types::I32, mem_trusted, view_addr, 16);
                        let kind_ok = b.ins().icmp_imm_s(IntCC::Equal, tkind2, hk as i64);
                        let new_cobj = b.ins().select(kind_ok, obj, zero_i64);
                        b.def_var(tc.obj_var, new_cobj);
                        b.def_var(tc.ptr_var, tptr2);
                        b.def_var(tc.len_var, tlen2);
                        let key_is_int2 = emit_is_tag(&mut b, key, TAG_INT);
                        let idx32_2 = b.ins().ireduce(types::I32, key);
                        let idx_u2 = b.ins().uextend(ptr_ty, idx32_2);
                        let in_b2 = b.ins().icmp(IntCC::UnsignedLessThan, idx_u2, tlen2);
                        let k_and_b = b.ins().band(key_is_int2, in_b2);
                        let all_ok = b.ins().band(kind_ok, k_and_b);
                        b.ins().brif(
                            all_ok,
                            ta_store_blk,
                            &[tptr2.into(), idx_u2.into()],
                            slow,
                            &[],
                        );

                        b.switch_to_block(ta_store_blk);
                        let sp = b.block_params(ta_store_blk)[0];
                        let si = b.block_params(ta_store_blk)[1];
                        typed_array::emit_ta_store_exact(
                            &mut b,
                            mem_plain,
                            sp,
                            si,
                            hk,
                            val,
                            bb_known_f64[ins.b as usize],
                            slow,
                            done,
                        );

                        b.switch_to_block(slow);
                        let call = b.ins().call(h.set_elem, &[vm_ptr, obj, key, val]);
                        let status = b.inst_results(call)[0];
                        emit_check_exc(&mut b, status);
                        on_vm_mutating_call(&mut b);
                        b.ins().jump(done, &[]);

                        b.switch_to_block(done);
                        continue;
                    }

                    let cached_arr = arr_cache
                        .iter()
                        .find(|ac| ac.reg == ins.dst)
                        .map(|ac| (ac.data_var, ac.len_var));
                    if reg_plain_hints.get(ins.dst as usize).copied().unwrap_or(false) {
                        // Ultra-compact specialized plain-object string-key store (`out[k] = v`)
                        // backed by a GC- & proto-epoch-sound 3-way `SetStrElemIcCell`!
                        let mut cell = Box::new(ts_typed::SetStrElemIcCell::EMPTY);
                        let cell_ptr_u = (&mut *cell as *mut ts_typed::SetStrElemIcCell) as usize;
                        set_str_elem_ic_cells.push(cell);

                        let slow = b.create_block();
                        b.set_cold_block(slow);
                        let miss_fill = b.create_block();
                        b.set_cold_block(miss_fill);
                        let hit_ow = b.create_block();
                        let hit_tr = b.create_block();
                        let done = b.create_block();

                        let obj_tag = b.ins().iconst(types::I64, TAG_OBJ as i64);
                        let str_tag = b.ins().iconst(types::I64, TAG_STR as i64);
                        let x_obj = b.ins().bxor(obj, obj_tag);
                        let x_skey = b.ins().bxor(key, str_tag);
                        let os_ok = b.ins().bor(x_obj, x_skey);
                        let os_sh = b.ins().ushr_imm_u(os_ok, 48);
                        let is_obj_str = b.ins().icmp_imm_s(IntCC::Equal, os_sh, 0);
                        let fast_set_str = b.create_block();
                        b.ins().brif(is_obj_str, fast_set_str, &[], slow, &[]);

                        b.switch_to_block(fast_set_str);
                        let sp_objs = b.use_var(objs_ptr_var);
                        ts_typed::emit_set_str_elem_ic_store(
                            &mut b,
                            ptr_ty,
                            mem_trusted,
                            vm_ptr,
                            sp_objs,
                            obj,
                            key,
                            val,
                            cell_ptr_u,
                            slow,
                            miss_fill,
                            hit_ow,
                            hit_tr,
                        );

                        b.switch_to_block(hit_ow);
                        if !prop_val_cache.is_empty() {
                            let emp = b.ins().iconst(types::I64, Value::EMPTY.bits() as i64);
                            for pv in &prop_val_cache {
                                b.def_var(pv.var, emp);
                            }
                        }
                        b.ins().jump(done, &[]);

                        b.switch_to_block(hit_tr);
                        invalidate_all_shapes(&mut b);
                        b.ins().jump(done, &[]);

                        b.switch_to_block(miss_fill);
                        let cptr_c = b.ins().iconst(ptr_ty, cell_ptr_u as i64);
                        let call = b.ins().call(
                            h.set_str_elem_fill_ic,
                            &[vm_ptr, obj, key, val, cptr_c],
                        );
                        let status = b.inst_results(call)[0];
                        emit_check_exc(&mut b, status);
                        on_vm_mutating_call(&mut b);
                        b.ins().jump(done, &[]);

                        b.switch_to_block(slow);
                        let call = b.ins().call(h.set_elem, &[vm_ptr, obj, key, val]);
                        let status = b.inst_results(call)[0];
                        emit_check_exc(&mut b, status);
                        on_vm_mutating_call(&mut b);
                        b.ins().jump(done, &[]);

                        b.switch_to_block(done);
                        continue;
                    }
                    if reg_arr_hints.get(ins.dst as usize).copied().unwrap_or(false)
                        && cached_arr.is_some()
                    {
                        // Ultra-compact specialized dense-array store (6 blocks, ZERO TypedArray /
                        // string-prop IR overhead when `ins.dst` is a local `NewArray`!).
                        let (data_var, len_var) = cached_arr.unwrap();
                        let cached_key = b.create_block();
                        let miss_arr = b.create_block();
                        b.set_cold_block(miss_arr);
                        let chk_arr = b.create_block();
                        let chk_bounds = b.create_block();
                        let fast_store = b.create_block();
                        b.append_block_param(fast_store, ptr_ty);
                        b.append_block_param(fast_store, ptr_ty);
                        let slow = b.create_block();
                        b.set_cold_block(slow);
                        let done = b.create_block();

                        let dptr = b.use_var(data_var);
                        let has_dptr = b.ins().icmp_imm_s(IntCC::NotEqual, dptr, 0);
                        b.ins().brif(has_dptr, cached_key, &[], miss_arr, &[]);

                        b.switch_to_block(cached_key);
                        let key_is_int = emit_is_tag(&mut b, key, TAG_INT);
                        let idx32 = b.ins().ireduce(types::I32, key);
                        let idx_u = b.ins().uextend(ptr_ty, idx32);
                        let alen = b.use_var(len_var);
                        let in_bounds = b.ins().icmp(IntCC::UnsignedLessThan, idx_u, alen);
                        let fast_ok = b.ins().band(key_is_int, in_bounds);
                        b.ins().brif(
                            fast_ok,
                            fast_store,
                            &[dptr.into(), idx_u.into()],
                            slow,
                            &[],
                        );

                        b.switch_to_block(miss_arr);
                        let obj_tag = b.ins().iconst(types::I64, TAG_OBJ as i64);
                        let int_tag = b.ins().iconst(types::I64, TAG_INT as i64);
                        let x_obj = b.ins().bxor(obj, obj_tag);
                        let x_key = b.ins().bxor(key, int_tag);
                        let both_ok = b.ins().bor(x_obj, x_key);
                        let shifted = b.ins().ushr_imm_u(both_ok, 48);
                        let tags_ok = b.ins().icmp_imm_s(IntCC::Equal, shifted, 0);
                        b.ins().brif(tags_ok, chk_arr, &[], slow, &[]);

                        b.switch_to_block(chk_arr);
                        let obj_id32 = b.ins().ireduce(types::I32, obj);
                        let obj_id = b.ins().uextend(ptr_ty, obj_id32);
                        let objs_ptr = b.use_var(objs_ptr_var);
                        let obj_off = b.ins().ishl_imm_u(obj_id, 6);
                        let obj_addr = b.ins().iadd(objs_ptr, obj_off);
                        let kind = b.ins().load(types::I8, mem_trusted, obj_addr, 4);
                        let is_arr = b.ins().icmp_imm_s(
                            IntCC::Equal,
                            kind,
                            kodra_vm::ObjKind::Array as i64,
                        );
                        b.ins().brif(is_arr, chk_bounds, &[], slow, &[]);

                        b.switch_to_block(chk_bounds);
                        let extra32 = b.ins().load(types::I32, mem_trusted, obj_addr, 8);
                        let extra = b.ins().uextend(ptr_ty, extra32);
                        let hdrs_ptr = b.ins().load(ptr_ty, mem_trusted, vm_ptr, 32);
                        let hdr_off = b.ins().ishl_imm_u(extra, 4);
                        let hdr_addr = b.ins().iadd(hdrs_ptr, hdr_off);
                        let data_ptr = b.ins().load(ptr_ty, mem_trusted, hdr_addr, 0);
                        let arr_len = b.ins().load(ptr_ty, mem_trusted, hdr_addr, 8);
                        b.def_var(data_var, data_ptr);
                        b.def_var(len_var, arr_len);
                        let idx32 = b.ins().ireduce(types::I32, key);
                        let idx_u = b.ins().uextend(ptr_ty, idx32);
                        let in_bounds = b.ins().icmp(IntCC::UnsignedLessThan, idx_u, arr_len);
                        b.ins().brif(
                            in_bounds,
                            fast_store,
                            &[data_ptr.into(), idx_u.into()],
                            slow,
                            &[],
                        );

                        b.switch_to_block(fast_store);
                        let dptr = b.block_params(fast_store)[0];
                        let idx_u = b.block_params(fast_store)[1];
                        let elem_off = b.ins().ishl_imm_u(idx_u, 3);
                        let elem_addr = b.ins().iadd(dptr, elem_off);
                        b.ins().store(mem_trusted, val, elem_addr, 0);
                        b.ins().jump(done, &[]);

                        b.switch_to_block(slow);
                        let call = b.ins().call(h.set_elem, &[vm_ptr, obj, key, val]);
                        let status = b.inst_results(call)[0];
                        emit_check_exc(&mut b, status);
                        on_vm_mutating_call(&mut b);
                        b.ins().jump(done, &[]);

                        b.switch_to_block(done);
                        continue;
                    }
                    let cached_ta = cached_ta_entry.and_then(|tc| {
                        tc.kind_var
                            .map(|kv| (tc.obj_var, tc.ptr_var, tc.len_var, kv))
                    });

                    let try_ta_cache = b.create_block();
                    let cold_tags = b.create_block();
                    let chk_arr = b.create_block();
                    let chk_bounds = b.create_block();
                    let chk_ta_kind = b.create_block();
                    let fast_store = b.create_block();
                    b.append_block_param(fast_store, ptr_ty);
                    b.append_block_param(fast_store, ptr_ty);
                    let ta_fast_store = b.create_block();
                    b.append_block_param(ta_fast_store, ptr_ty);
                    b.append_block_param(ta_fast_store, ptr_ty);
                    b.append_block_param(ta_fast_store, types::I32);
                    let slow = b.create_block();
                    let done = b.create_block();

                    if let Some((data_var, len_var)) = cached_arr {
                        let dptr = b.use_var(data_var);
                        let has_dptr = b.ins().icmp_imm_s(IntCC::NotEqual, dptr, 0);
                        let cached_key = b.create_block();
                        b.ins().brif(has_dptr, cached_key, &[], try_ta_cache, &[]);

                        b.switch_to_block(cached_key);
                        let key_is_int = emit_is_tag(&mut b, key, TAG_INT);
                        let idx32 = b.ins().ireduce(types::I32, key);
                        let idx_u = b.ins().uextend(ptr_ty, idx32);
                        let alen = b.use_var(len_var);
                        let in_bounds = b.ins().icmp(IntCC::UnsignedLessThan, idx_u, alen);
                        let fast_ok = b.ins().band(key_is_int, in_bounds);
                        b.ins().brif(
                            fast_ok,
                            fast_store,
                            &[dptr.into(), idx_u.into()],
                            slow,
                            &[],
                        );
                    } else {
                        b.ins().jump(try_ta_cache, &[]);
                    }

                    b.switch_to_block(try_ta_cache);
                    if let Some((ta_obj_var, ta_ptr_var, ta_len_var, ta_kind_var)) = cached_ta {
                        let cached_obj = b.use_var(ta_obj_var);
                        let is_same_ta = b.ins().icmp(IntCC::Equal, obj, cached_obj);
                        let ta_key_chk = b.create_block();
                        b.ins().brif(is_same_ta, ta_key_chk, &[], cold_tags, &[]);

                        b.switch_to_block(ta_key_chk);
                        let key_is_int = emit_is_tag(&mut b, key, TAG_INT);
                        let idx32 = b.ins().ireduce(types::I32, key);
                        let idx_u = b.ins().uextend(ptr_ty, idx32);
                        let tlen = b.use_var(ta_len_var);
                        let in_b = b.ins().icmp(IntCC::UnsignedLessThan, idx_u, tlen);
                        let ta_ok = b.ins().band(key_is_int, in_b);
                        let tptr = b.use_var(ta_ptr_var);
                        let tkind = b.use_var(ta_kind_var);
                        b.ins().brif(
                            ta_ok,
                            ta_fast_store,
                            &[tptr.into(), idx_u.into(), tkind.into()],
                            slow,
                            &[],
                        );
                    } else {
                        b.ins().jump(cold_tags, &[]);
                    }

                    b.switch_to_block(cold_tags);
                    let obj_tag = b.ins().iconst(types::I64, TAG_OBJ as i64);
                    let int_tag = b.ins().iconst(types::I64, TAG_INT as i64);
                    let x_obj = b.ins().bxor(obj, obj_tag);
                    let x_key = b.ins().bxor(key, int_tag);
                    let both_ok = b.ins().bor(x_obj, x_key);
                    let shifted = b.ins().ushr_imm_u(both_ok, 48);
                    let tags_ok = b.ins().icmp_imm_s(IntCC::Equal, shifted, 0);
                    let chk_set_str = b.create_block();
                    b.ins().brif(tags_ok, chk_arr, &[], chk_set_str, &[]);

                    b.switch_to_block(chk_set_str);
                    let str_tag = b.ins().iconst(types::I64, TAG_STR as i64);
                    let x_skey = b.ins().bxor(key, str_tag);
                    let os_ok = b.ins().bor(x_obj, x_skey);
                    let os_sh = b.ins().ushr_imm_u(os_ok, 48);
                    let is_obj_str = b.ins().icmp_imm_s(IntCC::Equal, os_sh, 0);
                    let fast_set_str = b.create_block();
                    b.ins().brif(is_obj_str, fast_set_str, &[], slow, &[]);

                    b.switch_to_block(fast_set_str);
                    let mut set_str_cell = Box::new(ts_typed::SetStrElemIcCell::EMPTY);
                    let set_str_cell_ptr =
                        (&mut *set_str_cell as *mut ts_typed::SetStrElemIcCell) as usize;
                    set_str_elem_ic_cells.push(set_str_cell);
                    let ss_miss = b.create_block();
                    b.set_cold_block(ss_miss);
                    let ss_hit_ow = b.create_block();
                    let ss_hit_tr = b.create_block();
                    let ss_objs = b.use_var(objs_ptr_var);
                    ts_typed::emit_set_str_elem_ic_store(
                        &mut b,
                        ptr_ty,
                        mem_trusted,
                        vm_ptr,
                        ss_objs,
                        obj,
                        key,
                        val,
                        set_str_cell_ptr,
                        slow,
                        ss_miss,
                        ss_hit_ow,
                        ss_hit_tr,
                    );

                    b.switch_to_block(ss_hit_ow);
                    if !prop_val_cache.is_empty() {
                        let emp = b.ins().iconst(types::I64, Value::EMPTY.bits() as i64);
                        for pv in &prop_val_cache {
                            b.def_var(pv.var, emp);
                        }
                    }
                    b.ins().jump(done, &[]);

                    b.switch_to_block(ss_hit_tr);
                    invalidate_all_shapes(&mut b);
                    b.ins().jump(done, &[]);

                    b.switch_to_block(ss_miss);
                    let ss_cptr = b.ins().iconst(ptr_ty, set_str_cell_ptr as i64);
                    let ss_call = b.ins().call(
                        h.set_str_elem_fill_ic,
                        &[vm_ptr, obj, key, val, ss_cptr],
                    );
                    let ss_status = b.inst_results(ss_call)[0];
                    emit_check_exc(&mut b, ss_status);
                    on_vm_mutating_call(&mut b);
                    b.ins().jump(done, &[]);

                    b.switch_to_block(chk_arr);
                    let obj_id32 = b.ins().ireduce(types::I32, obj);
                    let obj_id = b.ins().uextend(ptr_ty, obj_id32);
                    let objs_ptr = b.use_var(objs_ptr_var);
                    let obj_off = b.ins().ishl_imm_u(obj_id, 6);
                    let obj_addr = b.ins().iadd(objs_ptr, obj_off);
                    let kind = b.ins().load(types::I8, mem_trusted, obj_addr, 4);
                    let is_arr =
                        b.ins()
                            .icmp_imm_s(IntCC::Equal, kind, kodra_vm::ObjKind::Array as i64);
                    b.ins().brif(is_arr, chk_bounds, &[], chk_ta_kind, &[]);

                    b.switch_to_block(chk_bounds);
                    let extra32 = b.ins().load(types::I32, mem_trusted, obj_addr, 8);
                    let extra = b.ins().uextend(ptr_ty, extra32);
                    let hdrs_ptr = b.ins().load(ptr_ty, mem_trusted, vm_ptr, 32);
                    let hdr_off = b.ins().ishl_imm_u(extra, 4);
                    let hdr_addr = b.ins().iadd(hdrs_ptr, hdr_off);
                    let data_ptr = b.ins().load(ptr_ty, mem_trusted, hdr_addr, 0);
                    let arr_len = b.ins().load(ptr_ty, mem_trusted, hdr_addr, 8);
                    if let Some((data_var, len_var)) = cached_arr {
                        b.def_var(data_var, data_ptr);
                        b.def_var(len_var, arr_len);
                    }
                    let idx32 = b.ins().ireduce(types::I32, key);
                    let idx_u = b.ins().uextend(ptr_ty, idx32);
                    let in_bounds = b.ins().icmp(IntCC::UnsignedLessThan, idx_u, arr_len);
                    b.ins().brif(
                        in_bounds,
                        fast_store,
                        &[data_ptr.into(), idx_u.into()],
                        slow,
                        &[],
                    );

                    b.switch_to_block(chk_ta_kind);
                    let is_ta = b.ins().icmp_imm_s(
                        IntCC::Equal,
                        kind,
                        kodra_vm::ObjKind::TypedArray as i64,
                    );
                    let resolve_ta_blk = b.create_block();
                    b.ins().brif(is_ta, resolve_ta_blk, &[], slow, &[]);

                    b.switch_to_block(resolve_ta_blk);
                    let view_addr = b.ins().stack_addr(ptr_ty, ta_view_slot, 0);
                    let rcall = b.ins().call(h.resolve_ta_view, &[vm_ptr, obj, view_addr]);
                    let rok = b.inst_results(rcall)[0];
                    let is_ok = b.ins().icmp_imm_s(IntCC::NotEqual, rok, 0);
                    let ta_resolved_blk = b.create_block();
                    b.ins().brif(is_ok, ta_resolved_blk, &[], slow, &[]);

                    b.switch_to_block(ta_resolved_blk);
                    let tptr = b.ins().load(ptr_ty, mem_trusted, view_addr, 0);
                    let tlen = b.ins().load(ptr_ty, mem_trusted, view_addr, 8);
                    let tkind = b.ins().load(types::I32, mem_trusted, view_addr, 16);
                    if let Some((ta_obj_var, ta_ptr_var, ta_len_var, ta_kind_var)) = cached_ta {
                        b.def_var(ta_obj_var, obj);
                        b.def_var(ta_ptr_var, tptr);
                        b.def_var(ta_len_var, tlen);
                        b.def_var(ta_kind_var, tkind);
                    }
                    let idx32 = b.ins().ireduce(types::I32, key);
                    let idx_u = b.ins().uextend(ptr_ty, idx32);
                    let in_b = b.ins().icmp(IntCC::UnsignedLessThan, idx_u, tlen);
                    b.ins().brif(
                        in_b,
                        ta_fast_store,
                        &[tptr.into(), idx_u.into(), tkind.into()],
                        slow,
                        &[],
                    );

                    b.switch_to_block(fast_store);
                    let dptr = b.block_params(fast_store)[0];
                    let idx_u = b.block_params(fast_store)[1];
                    let elem_off = b.ins().ishl_imm_u(idx_u, 3);
                    let elem_addr = b.ins().iadd(dptr, elem_off);
                    b.ins().store(mem_trusted, val, elem_addr, 0);
                    b.ins().jump(done, &[]);

                    b.switch_to_block(ta_fast_store);
                    let tptr = b.block_params(ta_fast_store)[0];
                    let idx_u = b.block_params(ta_fast_store)[1];
                    let tkind = b.block_params(ta_fast_store)[2];
                    typed_array::emit_ta_store(
                        &mut b,
                        mem_plain,
                        tptr,
                        idx_u,
                        tkind,
                        val,
                        slow,
                        done,
                    );

                    b.switch_to_block(slow);
                    let call = b.ins().call(h.set_elem, &[vm_ptr, obj, key, val]);
                    let status = b.inst_results(call)[0];
                    emit_check_exc(&mut b, status);
                    on_vm_mutating_call(&mut b);
                    b.ins().jump(done, &[]);

                    b.switch_to_block(done);
                }
                Op::GetLength => {
                    let obj = b.use_var(reg_vars[ins.a as usize]);
                    let cached_arr = arr_cache
                        .iter()
                        .find(|ac| ac.reg == ins.a)
                        .map(|ac| (ac.data_var, ac.len_var));
                    let cached_ta = ta_cache
                        .iter()
                        .find(|tc| tc.reg == ins.a)
                        .map(|tc| (tc.obj_var, tc.ptr_var, tc.len_var, tc.kind_var, tc.hint_kind));

                    if let Some((ta_obj_var, ta_ptr_var, ta_len_var, _, Some(hk))) = cached_ta {
                        // Ultra-compact TypedArray `.length` (5 blocks, skips Array dispatch!)
                        let ta_hit = b.create_block();
                        let ta_miss = b.create_block();
                        let ta_ok_blk = b.create_block();
                        let box_len = b.create_block();
                        b.append_block_param(box_len, ptr_ty);
                        let slow = b.create_block();
                        let done = b.create_block();
                        b.append_block_param(done, types::I64);

                        let cobj = b.use_var(ta_obj_var);
                        let hit_ta = b.ins().icmp(IntCC::Equal, obj, cobj);
                        b.ins().brif(hit_ta, ta_hit, &[], ta_miss, &[]);

                        b.switch_to_block(ta_hit);
                        let tlen = b.use_var(ta_len_var);
                        b.ins().jump(box_len, &[tlen.into()]);

                        b.switch_to_block(ta_miss);
                        let view_addr = b.ins().stack_addr(ptr_ty, ta_view_slot, 0);
                        let rcall = b.ins().call(h.resolve_ta_view, &[vm_ptr, obj, view_addr]);
                        let rok = b.inst_results(rcall)[0];
                        let is_ok = b.ins().icmp_imm_s(IntCC::NotEqual, rok, 0);
                        b.ins().brif(is_ok, ta_ok_blk, &[], slow, &[]);

                        b.switch_to_block(ta_ok_blk);
                        let tptr = b.ins().load(ptr_ty, mem_trusted, view_addr, 0);
                        let tlen2 = b.ins().load(ptr_ty, mem_trusted, view_addr, 8);
                        let tkind = b.ins().load(types::I32, mem_trusted, view_addr, 16);
                        let kind_ok = b.ins().icmp_imm_s(IntCC::Equal, tkind, hk as i64);
                        let new_cobj = b.ins().select(kind_ok, obj, zero_i64);
                        b.def_var(ta_obj_var, new_cobj);
                        b.def_var(ta_ptr_var, tptr);
                        b.def_var(ta_len_var, tlen2);
                        b.ins().jump(box_len, &[tlen2.into()]);

                        b.switch_to_block(box_len);
                        let len_v = b.block_params(box_len)[0];
                        let max_i32 = b.ins().iconst(ptr_ty, i32::MAX as i64);
                        let fits = b.ins().icmp(IntCC::UnsignedLessThanOrEqual, len_v, max_i32);
                        let ok_b = b.create_block();
                        b.ins().brif(fits, ok_b, &[], slow, &[]);

                        b.switch_to_block(ok_b);
                        let len32 = b.ins().ireduce(types::I32, len_v);
                        let boxed = emit_box_int(&mut b, len32);
                        b.ins().jump(done, &[boxed.into()]);

                        b.switch_to_block(slow);
                        let call = b.ins().call(h.get_length, &[vm_ptr, obj]);
                        let sres = b.inst_results(call)[0];
                        emit_check_exc(&mut b, sres);
                        on_vm_mutating_call(&mut b);
                        b.ins().jump(done, &[sres.into()]);

                        b.switch_to_block(done);
                        let res = b.block_params(done)[0];
                        b.def_var(reg_vars[ins.dst as usize], res);
                        invalidate_reg(&mut b, ins.dst);
                    } else {
                    let try_cold = b.create_block();
                    let chk_arr = b.create_block();
                    let fast_len = b.create_block();
                    let chk_ta = b.create_block();
                    let slow = b.create_block();
                    let done = b.create_block();
                    b.append_block_param(done, types::I64);

                    if let Some((ta_obj_var, _, ta_len_var, _, _)) = cached_ta {
                        let cobj = b.use_var(ta_obj_var);
                        let hit_ta = b.ins().icmp(IntCC::Equal, obj, cobj);
                        let ta_cached_len = b.create_block();
                        b.ins().brif(hit_ta, ta_cached_len, &[], try_cold, &[]);
                        b.switch_to_block(ta_cached_len);
                        let tlen = b.use_var(ta_len_var);
                        let max_i32 = b.ins().iconst(ptr_ty, i32::MAX as i64);
                        let fits = b.ins().icmp(IntCC::UnsignedLessThanOrEqual, tlen, max_i32);
                        let box_ta_len = b.create_block();
                        b.ins().brif(fits, box_ta_len, &[], slow, &[]);
                        b.switch_to_block(box_ta_len);
                        let tlen32 = b.ins().ireduce(types::I32, tlen);
                        let boxed = emit_box_int(&mut b, tlen32);
                        b.ins().jump(done, &[boxed.into()]);
                    } else {
                        b.ins().jump(try_cold, &[]);
                    }

                    b.switch_to_block(try_cold);
                    let is_obj = emit_is_tag(&mut b, obj, TAG_OBJ);
                    let chk_str = b.create_block();
                    b.ins().brif(is_obj, chk_arr, &[], chk_str, &[]);

                    b.switch_to_block(chk_str);
                    let is_str = emit_is_tag(&mut b, obj, TAG_STR);
                    let fast_str = b.create_block();
                    b.ins().brif(is_str, fast_str, &[], slow, &[]);

                    b.switch_to_block(fast_str);
                    let empty_str_c =
                        b.ins().iconst(types::I64, Value::from_str_id(0).bits() as i64);
                    let is_empty_str = b.ins().icmp(IntCC::Equal, obj, empty_str_c);
                    let zero_int_c = b.ins().iconst(types::I64, Value::from_int(0).bits() as i64);
                    let call_str_len = b.create_block();
                    b.ins()
                        .brif(is_empty_str, done, &[zero_int_c.into()], call_str_len, &[]);

                    b.switch_to_block(call_str_len);
                    let sl_call = b.ins().call(h.str_length_fast, &[vm_ptr, obj]);
                    let sl_res = b.inst_results(sl_call)[0];
                    let sl_emp = b.ins().iconst(types::I64, Value::EMPTY.bits() as i64);
                    let sl_ok = b.ins().icmp(IntCC::NotEqual, sl_res, sl_emp);
                    b.ins().brif(sl_ok, done, &[sl_res.into()], slow, &[]);

                    b.switch_to_block(chk_arr);
                    let obj_id32 = b.ins().ireduce(types::I32, obj);
                    let obj_id = b.ins().uextend(ptr_ty, obj_id32);
                    let objs_ptr = b.use_var(objs_ptr_var);
                    let obj_off = b.ins().ishl_imm_u(obj_id, 6);
                    let obj_addr = b.ins().iadd(objs_ptr, obj_off);
                    let kind = b.ins().load(types::I8, mem_trusted, obj_addr, 4);
                    let is_arr =
                        b.ins()
                            .icmp_imm_s(IntCC::Equal, kind, kodra_vm::ObjKind::Array as i64);
                    let chk_arr_dense = b.create_block();
                    b.ins().brif(is_arr, chk_arr_dense, &[], chk_ta, &[]);

                    b.switch_to_block(chk_arr_dense);
                    let flags = b.ins().load(types::I8, mem_trusted, obj_addr, 5);
                    let iter_bit = b.ins().band_imm_u(flags, FLAG_IS_ITERATOR as i64);
                    let not_iter = b.ins().icmp_imm_s(IntCC::Equal, iter_bit, 0);
                    let has_sparse = b.ins().load(
                        types::I8,
                        mem_trusted,
                        vm_ptr,
                        VM_HAS_SPARSE_ARRAYS_OFFSET,
                    );
                    let no_sparse = b.ins().icmp_imm_s(IntCC::Equal, has_sparse, 0);
                    let arr_dense_ok = b.ins().band(not_iter, no_sparse);
                    b.ins().brif(arr_dense_ok, fast_len, &[], slow, &[]);

                    b.switch_to_block(fast_len);
                    let extra32 = b.ins().load(types::I32, mem_trusted, obj_addr, 8);
                    let extra = b.ins().uextend(ptr_ty, extra32);
                    let hdrs_ptr = b.ins().load(ptr_ty, mem_trusted, vm_ptr, 32);
                    let hdr_off = b.ins().ishl_imm_u(extra, 4);
                    let hdr_addr = b.ins().iadd(hdrs_ptr, hdr_off);
                    let arr_len_u = b.ins().load(ptr_ty, mem_trusted, hdr_addr, 8);
                    if let Some((data_var, len_var)) = cached_arr {
                        let data_ptr = b.ins().load(ptr_ty, mem_trusted, hdr_addr, 0);
                        b.def_var(data_var, data_ptr);
                        b.def_var(len_var, arr_len_u);
                    }
                    let arr_len32 = b.ins().ireduce(types::I32, arr_len_u);
                    let boxed = emit_box_int(&mut b, arr_len32);
                    b.ins().jump(done, &[boxed.into()]);

                    b.switch_to_block(chk_ta);
                    let is_ta = b.ins().icmp_imm_s(
                        IntCC::Equal,
                        kind,
                        kodra_vm::ObjKind::TypedArray as i64,
                    );
                    let resolve_ta_blk = b.create_block();
                    b.ins().brif(is_ta, resolve_ta_blk, &[], slow, &[]);

                    b.switch_to_block(resolve_ta_blk);
                    let view_addr = b.ins().stack_addr(ptr_ty, ta_view_slot, 0);
                    let rcall = b.ins().call(h.resolve_ta_view, &[vm_ptr, obj, view_addr]);
                    let rok = b.inst_results(rcall)[0];
                    let is_ok = b.ins().icmp_imm_s(IntCC::NotEqual, rok, 0);
                    let ta_ok_blk = b.create_block();
                    b.ins().brif(is_ok, ta_ok_blk, &[], slow, &[]);

                    b.switch_to_block(ta_ok_blk);
                    let tptr = b.ins().load(ptr_ty, mem_trusted, view_addr, 0);
                    let tlen = b.ins().load(ptr_ty, mem_trusted, view_addr, 8);
                    let tkind = b.ins().load(types::I32, mem_trusted, view_addr, 16);
                    if let Some((ta_obj_var, ta_ptr_var, ta_len_var, ta_kind_var, hint_kind)) =
                        cached_ta
                    {
                        if let Some(hk) = hint_kind {
                            let kind_ok = b.ins().icmp_imm_s(IntCC::Equal, tkind, hk as i64);
                            let new_cobj = b.ins().select(kind_ok, obj, zero_i64);
                            b.def_var(ta_obj_var, new_cobj);
                        } else {
                            b.def_var(ta_obj_var, obj);
                        }
                        b.def_var(ta_ptr_var, tptr);
                        b.def_var(ta_len_var, tlen);
                        if let Some(kv) = ta_kind_var {
                            b.def_var(kv, tkind);
                        }
                    }
                    let max_i32 = b.ins().iconst(ptr_ty, i32::MAX as i64);
                    let fits = b.ins().icmp(IntCC::UnsignedLessThanOrEqual, tlen, max_i32);
                    let box_ta_len2 = b.create_block();
                    b.ins().brif(fits, box_ta_len2, &[], slow, &[]);
                    b.switch_to_block(box_ta_len2);
                    let tlen32 = b.ins().ireduce(types::I32, tlen);
                    let boxed = emit_box_int(&mut b, tlen32);
                    b.ins().jump(done, &[boxed.into()]);

                    b.switch_to_block(slow);
                    let call = b.ins().call(h.get_length, &[vm_ptr, obj]);
                    let sres = b.inst_results(call)[0];
                    emit_check_exc(&mut b, sres);
                    on_vm_mutating_call(&mut b);
                    b.ins().jump(done, &[sres.into()]);

                    b.switch_to_block(done);
                    let res = b.block_params(done)[0];
                    b.def_var(reg_vars[ins.dst as usize], res);
                    invalidate_reg(&mut b, ins.dst);
                    }
                }
                Op::GetUpvalue => {
                    let uv_idx = ins.a as usize;
                    let uv_off = if uv_idx < preloaded_uv_offs.len() {
                        preloaded_uv_offs[uv_idx]
                    } else {
                        let cuv_ptr = closure_uv_ptr_val.unwrap();
                        let uv_id = b.ins().load(types::I32, mem_trusted, cuv_ptr, (uv_idx * 4) as i32);
                        let uv_id_p = b.ins().uextend(ptr_ty, uv_id);
                        b.ins().ishl_imm_u(uv_id_p, 4)
                    };
                    let uvp = b.use_var(upvalues_ptr_var.unwrap());
                    let uv_addr = b.ins().iadd(uvp, uv_off);
                    let tag = b.ins().uload8(types::I32, mem_trusted, uv_addr, 0);
                    let payload = b.ins().load(types::I64, mem_trusted, uv_addr, 8);
                    let is_closed = b.ins().icmp_imm_s(IntCC::NotEqual, tag, 0);
                    let open_blk = b.create_block();
                    let done_blk = b.create_block();
                    b.append_block_param(done_blk, types::I64);
                    b.ins()
                        .brif(is_closed, done_blk, &[payload.into()], open_blk, &[]);

                    b.switch_to_block(open_blk);
                    let regs_ptr = b.ins().load(ptr_ty, mem_trusted, vm_ptr, VM_REGS_PTR_OFFSET);
                    let slot_p = if ptr_ty == types::I64 {
                        payload
                    } else {
                        b.ins().ireduce(ptr_ty, payload)
                    };
                    let reg_off = b.ins().ishl_imm_u(slot_p, 3);
                    let reg_addr = b.ins().iadd(regs_ptr, reg_off);
                    let open_val = b.ins().load(types::I64, mem_trusted, reg_addr, 0);
                    b.ins().jump(done_blk, &[open_val.into()]);

                    b.switch_to_block(done_blk);
                    let res = b.block_params(done_blk)[0];
                    b.def_var(reg_vars[ins.dst as usize], res);
                    invalidate_reg(&mut b, ins.dst);
                }
                Op::SetUpvalue => {
                    let uv_idx = ins.dst as usize;
                    let val = b.use_var(reg_vars[ins.a as usize]);
                    let uv_off = if uv_idx < preloaded_uv_offs.len() {
                        preloaded_uv_offs[uv_idx]
                    } else {
                        let cuv_ptr = closure_uv_ptr_val.unwrap();
                        let uv_id = b.ins().load(types::I32, mem_trusted, cuv_ptr, (uv_idx * 4) as i32);
                        let uv_id_p = b.ins().uextend(ptr_ty, uv_id);
                        b.ins().ishl_imm_u(uv_id_p, 4)
                    };
                    let uvp = b.use_var(upvalues_ptr_var.unwrap());
                    let uv_addr = b.ins().iadd(uvp, uv_off);
                    let tag = b.ins().uload8(types::I32, mem_trusted, uv_addr, 0);
                    let is_closed = b.ins().icmp_imm_s(IntCC::NotEqual, tag, 0);
                    let closed_blk = b.create_block();
                    let open_blk = b.create_block();
                    let done_blk = b.create_block();
                    b.ins().brif(is_closed, closed_blk, &[], open_blk, &[]);

                    b.switch_to_block(closed_blk);
                    b.ins().store(mem_trusted, val, uv_addr, 8);
                    b.ins().jump(done_blk, &[]);

                    b.switch_to_block(open_blk);
                    let slot = b.ins().load(ptr_ty, mem_trusted, uv_addr, 8);
                    let regs_ptr = b.ins().load(ptr_ty, mem_trusted, vm_ptr, VM_REGS_PTR_OFFSET);
                    let reg_off = b.ins().ishl_imm_u(slot, 3);
                    let reg_addr = b.ins().iadd(regs_ptr, reg_off);
                    b.ins().store(mem_trusted, val, reg_addr, 0);
                    b.ins().jump(done_blk, &[]);

                    b.switch_to_block(done_blk);
                }
                Op::CreateClosure => {
                    let target_idx = ins.get_u32() as usize;
                    let target = b.ins().iconst(types::I32, target_idx as i64);
                    let res = if !vm.program.chunks[target_idx].upvalues.is_empty() {
                        let (cptr, vptr, max_c) = if let (Some(cslot), Some(vslot)) =
                            (uv_cells_slot, uv_vals_slot)
                        {
                            let cp = b.ins().stack_addr(ptr_ty, cslot, 0);
                            let vp = b.ins().stack_addr(ptr_ty, vslot, 0);
                            for uv in &vm.program.chunks[target_idx].upvalues {
                                if uv.is_local {
                                    let r = uv.index as usize;
                                    let rv = b.use_var(reg_vars[r]);
                                    b.ins().store(mem_trusted, rv, vp, (r * 8) as i32);
                                }
                            }
                            (cp, vp, b.ins().iconst(types::I32, max_regs as i64))
                        } else {
                            (zero_ptr, zero_ptr, zero_i32)
                        };
                        let call = b.ins().call(
                            h.create_closure_with_cells,
                            &[vm_ptr, target, cptr, vptr, max_c],
                        );
                        b.inst_results(call)[0]
                    } else {
                        let call = b.ins().call(h.create_closure, &[vm_ptr, target]);
                        b.inst_results(call)[0]
                    };
                    on_vm_mutating_call(&mut b);
                    b.def_var(reg_vars[ins.dst as usize], res);
                    invalidate_reg(&mut b, ins.dst);
                }
                Op::CloseUpvalues => {
                    if let Some(cslot) = uv_cells_slot {
                        let from = ins.a as usize;
                        let cptr = b.ins().stack_addr(ptr_ty, cslot, 0);
                        let invalid_uv = b.ins().iconst(types::I32, -1i64);
                        for (r, &is_cap) in captured_locals.iter().enumerate().skip(from) {
                            if is_cap {
                                let uv_id =
                                    b.ins().load(types::I32, mem_trusted, cptr, (r * 4) as i32);
                                let has_cell = b.ins().icmp_imm_s(IntCC::NotEqual, uv_id, -1);
                                let close_blk = b.create_block();
                                let after_close = b.create_block();
                                b.ins().brif(has_cell, close_blk, &[], after_close, &[]);
                                b.switch_to_block(close_blk);
                                let uvp = b.use_var(upvalues_ptr_var.unwrap());
                                let uv_id_p = b.ins().uextend(ptr_ty, uv_id);
                                let uv_off = b.ins().ishl_imm_u(uv_id_p, 4);
                                let uv_addr = b.ins().iadd(uvp, uv_off);
                                let latest = b.ins().load(types::I64, mem_trusted, uv_addr, 8);
                                b.def_var(reg_vars[r], latest);
                                invalidate_reg(&mut b, r as u16);
                                b.ins()
                                    .store(mem_trusted, invalid_uv, cptr, (r * 4) as i32);
                                b.ins().jump(after_close, &[]);
                                b.switch_to_block(after_close);
                            }
                        }
                    }
                }
                Op::Call => {
                    let callee = b.use_var(reg_vars[ins.a as usize]);
                    let argc = ins.flags as usize;
                    let arg_base = ins.b as usize;
                    let undef_this = b.ins().iconst(types::I64, Value::UNDEFINED.bits() as i64);

                    if let (Some(self_bits), Some(sfref)) = (self_bits_opt, self_fref) {
                        let self_c = b.ins().iconst(types::I64, self_bits as i64);
                        let is_self = b.ins().icmp(IntCC::Equal, callee, self_c);
                        let direct_blk = b.create_block();
                        let indirect_blk = b.create_block();
                        let done_blk = b.create_block();
                        b.append_block_param(done_blk, types::I64);
                        b.ins().brif(is_self, direct_blk, &[], indirect_blk, &[]);

                        b.switch_to_block(direct_blk);
                        if let Some(rem_d) = fast_self_rem_depth {
                            // Zero-memory-traffic register recursion depth check!
                            let depth_ok =
                                b.ins().icmp_imm_s(IntCC::UnsignedGreaterThan, rem_d, 1);
                            let call_self_blk = b.create_block();
                            let ovf_blk = b.create_block();
                            b.ins().brif(depth_ok, call_self_blk, &[], ovf_blk, &[]);

                            b.switch_to_block(ovf_blk);
                            b.ins().call(h.throw_stack_overflow, &[vm_ptr]);
                            b.ins().jump(exc_block, &[]);

                            b.switch_to_block(call_self_blk);
                            // Strided sandbox poll ONCE per basic block on every 16th depth level:
                            // `int_word_ptr` is loaded strictly inside the cold block (0 prologue
                            // load, 0 callee-saved reg pressure, 0 double-check in binary trees!).
                            if !polled_fast_self_in_block {
                                pic::emit_strided_interrupt_poll_from_vm(
                                    &mut b,
                                    ptr_ty,
                                    vm_ptr,
                                    VM_INTERRUPT_WORD_PTR_OFFSET,
                                    h.check_interrupt,
                                    rem_d,
                                    15,
                                    exc_block,
                                    |b| b.ins().iconst(types::I64, 16),
                                );
                                polled_fast_self_in_block = true;
                            }
                            let next_rem = b.ins().iadd_imm_s(rem_d, -1);
                            let mut direct_args = Vec::with_capacity(3 + param_count);
                            direct_args.push(vm_ptr);
                            if fast_self_has_this {
                                direct_args.push(undef_this);
                            }
                            for i in 0..param_count {
                                if i < argc {
                                    direct_args.push(b.use_var(reg_vars[arg_base + i]));
                                } else {
                                    direct_args.push(undef_this);
                                }
                            }
                            direct_args.push(next_rem);
                            let dcall = b.ins().call(sfref, &direct_args);
                            let dres = b.inst_results(dcall)[0];
                            b.ins().jump(done_blk, &[dres.into()]);
                        } else {
                            let cur_depth = b
                                .ins()
                                .load(ptr_ty, mem_trusted, vm_ptr, VM_JIT_DEPTH_OFFSET);
                            let max_d_const = b.ins().iconst(ptr_ty, self_max_depth as i64);
                            let vm_max_d = b.ins().load(
                                ptr_ty,
                                mem_trusted,
                                vm_ptr,
                                VM_EFFECTIVE_MAX_CALL_DEPTH_OFFSET,
                            );
                            let max_d = b.ins().umin(max_d_const, vm_max_d);
                            let depth_ok = b.ins().icmp(IntCC::UnsignedLessThan, cur_depth, max_d);
                            let call_self_blk = b.create_block();
                            let ovf_blk = b.create_block();
                            b.ins().brif(depth_ok, call_self_blk, &[], ovf_blk, &[]);

                            b.switch_to_block(ovf_blk);
                            b.ins().call(h.throw_stack_overflow, &[vm_ptr]);
                            b.ins().jump(exc_block, &[]);

                            b.switch_to_block(call_self_blk);
                            let do_self_call = b.create_block();
                            let iwp = load_int_word_ptr(&mut b);
                            pic::emit_interrupt_poll_to_block(
                                &mut b,
                                vm_ptr,
                                iwp,
                                h.check_interrupt,
                                1,
                                exc_block,
                                do_self_call,
                            );
                            b.switch_to_block(do_self_call);
                            let next_depth = b.ins().iadd_imm_s(cur_depth, 1);
                            b.ins()
                                .store(mem_trusted, next_depth, vm_ptr, VM_JIT_DEPTH_OFFSET);
                            let buf_ptr = b.ins().stack_addr(ptr_ty, scratch_slot, 0);
                            for i in 0..argc {
                                let av = b.use_var(reg_vars[arg_base + i]);
                                b.ins().store(mem_trusted, av, buf_ptr, (i * 8) as i32);
                            }
                            let argc_c = b.ins().iconst(types::I32, argc as i64);
                            let dcall =
                                b.ins().call(sfref, &[vm_ptr, undef_this, buf_ptr, argc_c]);
                            let dres = b.inst_results(dcall)[0];
                            b.ins()
                                .store(mem_trusted, cur_depth, vm_ptr, VM_JIT_DEPTH_OFFSET);
                            b.ins().jump(done_blk, &[dres.into()]);
                        }

                        b.switch_to_block(indirect_blk);
                        let saved_vm_depth = if let Some(rem_d) = fast_self_rem_depth {
                            let cur_d = b
                                .ins()
                                .load(ptr_ty, mem_trusted, vm_ptr, VM_JIT_DEPTH_OFFSET);
                            let rem_p = b.ins().uextend(ptr_ty, rem_d);
                            let max_p = b.ins().iconst(ptr_ty, self_max_depth as i64);
                            let eff_d = b.ins().isub(max_p, rem_p);
                            let eff_d1 = b.ins().iadd_imm_s(eff_d, 1);
                            b.ins()
                                .store(mem_trusted, eff_d1, vm_ptr, VM_JIT_DEPTH_OFFSET);
                            Some(cur_d)
                        } else {
                            None
                        };
                        let buf_ptr = b.ins().stack_addr(ptr_ty, scratch_slot, 0);
                        for i in 0..argc {
                            let av = b.use_var(reg_vars[arg_base + i]);
                            b.ins().store(mem_trusted, av, buf_ptr, (i * 8) as i32);
                        }
                        let argc_c = b.ins().iconst(types::I32, argc as i64);
                        let site_c = b.ins().iconst(
                            types::I64,
                            (((chunk_idx as u64) << 32) | (pc as u64)) as i64,
                        );
                        let icall = b
                            .ins()
                            .call(h.call, &[vm_ptr, callee, undef_this, buf_ptr, argc_c, site_c]);
                        let ires = b.inst_results(icall)[0];
                        if let Some(cur_d) = saved_vm_depth {
                            b.ins()
                                .store(mem_trusted, cur_d, vm_ptr, VM_JIT_DEPTH_OFFSET);
                        }
                        b.ins().jump(done_blk, &[ires.into()]);

                        b.switch_to_block(done_blk);
                        let res = b.block_params(done_blk)[0];
                        emit_check_exc(&mut b, res);
                        on_vm_mutating_call(&mut b);
                        b.def_var(reg_vars[ins.dst as usize], res);
                        invalidate_reg(&mut b, ins.dst);
                    } else if let Some(cplan) = inlined_closures.get(&pc) {
                        let mut arg_vals = Vec::with_capacity(argc);
                        for i in 0..argc {
                            arg_vals.push(b.use_var(reg_vars[arg_base + i]));
                        }
                        let slow_call = b.create_block();
                        b.set_cold_block(slow_call);
                        let done_blk = b.create_block();
                        b.append_block_param(done_blk, types::I64);
                        let objs_ptr = b.use_var(objs_ptr_var);
                        let uvp = b.use_var(upvalues_ptr_var.unwrap());
                        let inl_res = closure_inline::emit_inlined_closure(
                            &mut b,
                            vm,
                            ptr_ty,
                            mem_trusted,
                            mem_plain,
                            vm_ptr,
                            objs_ptr,
                            uvp,
                            callee,
                            &arg_vals,
                            cplan,
                            slow_call,
                        );
                        b.ins().jump(done_blk, &[inl_res.into()]);

                        b.switch_to_block(slow_call);
                        let buf_ptr = b.ins().stack_addr(ptr_ty, scratch_slot, 0);
                        for (ai, &av) in arg_vals.iter().enumerate() {
                            b.ins().store(mem_trusted, av, buf_ptr, (ai * 8) as i32);
                        }
                        let argc_c = b.ins().iconst(types::I32, argc as i64);
                        let site_c = b.ins().iconst(
                            types::I64,
                            (((chunk_idx as u64) << 32) | (pc as u64)) as i64,
                        );
                        let call = b.ins().call(
                            h.call,
                            &[vm_ptr, callee, undef_this, buf_ptr, argc_c, site_c],
                        );
                        let sres = b.inst_results(call)[0];
                        emit_check_exc(&mut b, sres);
                        on_vm_mutating_call(&mut b);
                        b.ins().jump(done_blk, &[sres.into()]);

                        b.switch_to_block(done_blk);
                        let res = b.block_params(done_blk)[0];
                        b.def_var(reg_vars[ins.dst as usize], res);
                        invalidate_reg(&mut b, ins.dst);
                    } else if let Some(inline_targets) = boxed_call_inlines.get(&pc) {
                        let mut arg_vals = Vec::with_capacity(argc);
                        for i in 0..argc {
                            arg_vals.push(b.use_var(reg_vars[arg_base + i]));
                        }
                        let call_sroa_sid = sroa_plan.call_ret_by_pc.get(&pc).copied();
                        let slow_call = b.create_block();
                        b.set_cold_block(slow_call);
                        let done_blk = b.create_block();
                        b.append_block_param(done_blk, types::I64);

                        let is_obj = emit_is_tag(&mut b, callee, TAG_OBJ);
                        let chk_cl = b.create_block();
                        b.ins().brif(is_obj, chk_cl, &[], slow_call, &[]);

                        b.switch_to_block(chk_cl);
                        let objs_ptr = b.use_var(objs_ptr_var);
                        let oid32 = b.ins().ireduce(types::I32, callee);
                        let oid = b.ins().uextend(ptr_ty, oid32);
                        let obj_off = b.ins().ishl_imm_u(oid, 6);
                        let obj_addr = b.ins().iadd(objs_ptr, obj_off);
                        let kind = b.ins().load(types::I8, mem_trusted, obj_addr, 4);
                        let cid32 = b.ins().load(types::I32, mem_trusted, obj_addr, 8);
                        let is_cl = b.ins().icmp_imm_s(
                            IntCC::Equal,
                            kind,
                            kodra_vm::ObjKind::Closure as i64,
                        );
                        let chk_hdr = b.create_block();
                        b.ins().brif(is_cl, chk_hdr, &[], slow_call, &[]);

                        b.switch_to_block(chk_hdr);
                        let cid = b.ins().uextend(ptr_ty, cid32);
                        let chdrs_ptr = b.ins().load(
                            ptr_ty,
                            mem_trusted,
                            vm_ptr,
                            VM_CLOSURE_HEADERS_PTR_OFFSET,
                        );
                        let hdr_off = b.ins().ishl_imm_u(cid, 4);
                        let hdr_addr = b.ins().iadd(chdrs_ptr, hdr_off);
                        let c_chunk32 = b.ins().load(types::I32, mem_trusted, hdr_addr, 0);

                        for (ti, tgt) in inline_targets.iter().enumerate() {
                            let is_last = ti + 1 == inline_targets.len();
                            let next_blk = if is_last {
                                slow_call
                            } else {
                                b.create_block()
                            };
                            let hit_blk = b.create_block();
                            let cm = b.ins().icmp_imm_s(
                                IntCC::Equal,
                                c_chunk32,
                                tgt.expected_chunk_idx as i64,
                            );
                            b.ins().brif(cm, hit_blk, &[], next_blk, &[]);

                            b.switch_to_block(hit_blk);
                            let callee_uv_ptr = if tgt.plan.uses_upvalues {
                                Some(b.ins().load(ptr_ty, mem_trusted, hdr_addr, 8))
                            } else {
                                None
                            };
                            let sroa_vars =
                                call_sroa_sid.map(|sid| sroa_field_vars[sid].as_slice());
                            let mut bi_ctx = inline_method::BoxedInlineEmitCtx {
                                vm,
                                ptr_ty,
                                mem_trusted,
                                mem_plain,
                                vm_ptr,
                                objs_ptr_var,
                                ov_hdrs_ptr_var,
                                upvalues_ptr_var,
                                scratch_slot,
                                exc_block,
                                expected_proto_epoch,
                                f_add: h.add,
                                f_sub: h.sub,
                                f_mul: h.mul,
                                f_div: h.div,
                                f_rem: h.rem,
                                f_inc_dec: h.inc_dec,
                                f_neg_slow: h.neg_slow,
                                f_lt: h.lt,
                                f_lte: h.lte,
                                f_strict_eq: h.strict_eq,
                                f_is_truthy: h.is_truthy,
                                f_js_typeof: h.js_typeof,
                                f_get_global: h.get_global,
                                f_get_prop: h.get_prop,
                                f_set_prop: h.set_prop,
                                f_load_str_const: h.load_str_const,
                                f_call: h.call,
                                f_refill_obj_slab: h.refill_obj_slab,
                                f_resolve_obj_lit_shape: h.resolve_obj_lit_shape,
                                site_shape_cells,
                            };
                            let res = inline_method::emit_boxed_inline_plan(
                                &mut b,
                                &mut bi_ctx,
                                undef_this,
                                None,
                                callee_uv_ptr,
                                &arg_vals,
                                &tgt.plan,
                                slow_call,
                                sroa_vars,
                            );
                            if !tgt.plan.is_vm_non_mutating(sroa_vars.is_some()) {
                                on_vm_mutating_call(&mut b);
                            }
                            b.ins().jump(done_blk, &[res.into()]);

                            if !is_last {
                                b.switch_to_block(next_blk);
                            }
                        }

                        b.switch_to_block(slow_call);
                        let buf_ptr = b.ins().stack_addr(ptr_ty, scratch_slot, 0);
                        for (ai, &av) in arg_vals.iter().enumerate() {
                            b.ins().store(mem_trusted, av, buf_ptr, (ai * 8) as i32);
                        }
                        let argc_c = b.ins().iconst(types::I32, argc as i64);
                        let site_c = b.ins().iconst(
                            types::I64,
                            (((chunk_idx as u64) << 32) | (pc as u64)) as i64,
                        );
                        emit_compact_direct_jit_call(
                            &mut b,
                            callee,
                            undef_this,
                            false,
                            buf_ptr,
                            argc_c,
                            site_c,
                            done_blk,
                        );

                        b.switch_to_block(done_blk);
                        let res = b.block_params(done_blk)[0];
                        if let Some(sid) = call_sroa_sid {
                            if let Some(fb_var) = sroa_fallback_vars[sid] {
                                b.def_var(fb_var, res);
                            }
                        }
                        b.def_var(reg_vars[ins.dst as usize], res);
                        invalidate_reg(&mut b, ins.dst);
                    } else if let Some(target) = guarded_calls.get(&pc) {
                        let mut arg_vals = Vec::with_capacity(argc);
                        for i in 0..argc {
                            arg_vals.push(b.use_var(reg_vars[arg_base + i]));
                        }
                        let slow_call = b.create_block();
                        let done_blk = b.create_block();
                        b.append_block_param(done_blk, types::I64);
                        match target {
                            intrinsics::CalleeGuardedTarget::Builtin {
                                expected_bits,
                                builtin,
                            } => {
                                let exp_c = b.ins().iconst(types::I64, *expected_bits as i64);
                                let matched = b.ins().icmp(IntCC::Equal, callee, exp_c);
                                let fast_blk = b.create_block();
                                b.ins().brif(matched, fast_blk, &[], slow_call, &[]);
                                b.switch_to_block(fast_blk);
                                if *builtin == intrinsics::KnownBuiltin::ArrIsArray {
                                    let call = b
                                        .ins()
                                        .call(h.arr_is_array_fast, &[vm_ptr, arg_vals[0]]);
                                    let r = b.inst_results(call)[0];
                                    emit_check_exc(&mut b, r);
                                    b.ins().jump(done_blk, &[r.into()]);
                                } else if matches!(
                                    *builtin,
                                    intrinsics::KnownBuiltin::ObjectKeys
                                        | intrinsics::KnownBuiltin::ReflectOwnKeys
                                ) {
                                    let fref = if *builtin == intrinsics::KnownBuiltin::ObjectKeys {
                                        h.object_keys_fast
                                    } else {
                                        h.reflect_own_keys_fast
                                    };
                                    let call = b.ins().call(fref, &[vm_ptr, arg_vals[0]]);
                                    let r = b.inst_results(call)[0];
                                    let is_bail = b.ins().icmp(IntCC::Equal, r, empty_val_c);
                                    let ok_blk = b.create_block();
                                    b.ins().brif(is_bail, slow_call, &[], ok_blk, &[]);
                                    b.switch_to_block(ok_blk);
                                    emit_check_exc(&mut b, r);
                                    on_vm_mutating_call(&mut b);
                                    b.ins().jump(done_blk, &[r.into()]);
                                } else {
                                    let res = intrinsics::emit_math_intrinsic_boxed(
                                        &mut b, mem_plain, *builtin, &arg_vals, slow_call,
                                    );
                                    b.ins().jump(done_blk, &[res.into()]);
                                }
                            }
                            intrinsics::CalleeGuardedTarget::DirectJitClosure {
                                expected_bits,
                                callee_chunk_idx,
                            } => {
                                let exp_c = b.ins().iconst(types::I64, *expected_bits as i64);
                                let matched = b.ins().icmp(IntCC::Equal, callee, exp_c);
                                let chk_jit = b.create_block();
                                b.ins().brif(matched, chk_jit, &[], slow_call, &[]);

                                b.switch_to_block(chk_jit);
                                let jit_len = b.ins().load(ptr_ty, mem_trusted, vm_ptr, 72);
                                let idx_c = b.ins().iconst(ptr_ty, *callee_chunk_idx as i64);
                                let in_b = b.ins().icmp(IntCC::UnsignedLessThan, idx_c, jit_len);
                                let load_fn = b.create_block();
                                b.ins().brif(in_b, load_fn, &[], slow_call, &[]);

                                b.switch_to_block(load_fn);
                                let jit_ptr = b.ins().load(ptr_ty, mem_trusted, vm_ptr, 64);
                                let fn_ptr = b.ins().load(
                                    ptr_ty,
                                    mem_trusted,
                                    jit_ptr,
                                    (*callee_chunk_idx as i32) * 8,
                                );
                                let has_fn = b.ins().icmp_imm_s(IntCC::NotEqual, fn_ptr, 0);
                                let do_call = b.create_block();
                                b.ins().brif(has_fn, do_call, &[], slow_call, &[]);

                                b.switch_to_block(do_call);
                                let cur_depth = b.ins().load(
                                    ptr_ty,
                                    mem_trusted,
                                    vm_ptr,
                                    VM_JIT_DEPTH_OFFSET,
                                );
                                let callee_max = max_jit_depth_for_boxed_chunk(
                                    &vm.program.chunks[*callee_chunk_idx],
                                );
                                let eff_max = self_max_depth.min(callee_max);
                                let max_d_const = b.ins().iconst(ptr_ty, eff_max as i64);
                                let vm_max_d = b.ins().load(
                                    ptr_ty,
                                    mem_trusted,
                                    vm_ptr,
                                    VM_EFFECTIVE_MAX_CALL_DEPTH_OFFSET,
                                );
                                let max_d = b.ins().umin(max_d_const, vm_max_d);
                                let depth_ok =
                                    b.ins().icmp(IntCC::UnsignedLessThan, cur_depth, max_d);
                                let call_ok_blk = b.create_block();
                                let ovf_blk = b.create_block();
                                b.ins().brif(depth_ok, call_ok_blk, &[], ovf_blk, &[]);

                                b.switch_to_block(ovf_blk);
                                b.ins().call(h.throw_stack_overflow, &[vm_ptr]);
                                b.ins().jump(exc_block, &[]);

                                b.switch_to_block(call_ok_blk);
                                let proceed_blk = b.create_block();
                                let iwp = load_int_word_ptr(&mut b);
                                pic::emit_interrupt_poll_to_block(
                                    &mut b,
                                    vm_ptr,
                                    iwp,
                                    h.check_interrupt,
                                    1,
                                    exc_block,
                                    proceed_blk,
                                );
                                b.switch_to_block(proceed_blk);
                                let next_depth = b.ins().iadd_imm_s(cur_depth, 1);
                                b.ins().store(
                                    mem_trusted,
                                    next_depth,
                                    vm_ptr,
                                    VM_JIT_DEPTH_OFFSET,
                                );
                                let buf_ptr = b.ins().stack_addr(ptr_ty, scratch_slot, 0);
                                for (ai, &av) in arg_vals.iter().enumerate() {
                                    b.ins().store(mem_trusted, av, buf_ptr, (ai * 8) as i32);
                                }
                                let argc_c = b.ins().iconst(types::I32, argc as i64);
                                let sig_ref = jit_fn_sig_ref.unwrap();
                                let dcall = b.ins().call_indirect(
                                    sig_ref,
                                    fn_ptr,
                                    &[vm_ptr, undef_this, buf_ptr, argc_c],
                                );
                                let dres = b.inst_results(dcall)[0];
                                b.ins().store(
                                    mem_trusted,
                                    cur_depth,
                                    vm_ptr,
                                    VM_JIT_DEPTH_OFFSET,
                                );
                                emit_check_exc(&mut b, dres);
                                on_vm_mutating_call(&mut b);
                                b.ins().jump(done_blk, &[dres.into()]);
                            }
                            intrinsics::CalleeGuardedTarget::InlinedMethod { .. } => {
                                b.ins().jump(slow_call, &[]);
                            }
                        }

                        b.switch_to_block(slow_call);
                        let buf_ptr = b.ins().stack_addr(ptr_ty, scratch_slot, 0);
                        for (ai, &av) in arg_vals.iter().enumerate() {
                            b.ins().store(mem_trusted, av, buf_ptr, (ai * 8) as i32);
                        }
                        let argc_c = b.ins().iconst(types::I32, argc as i64);
                        let site_c = b.ins().iconst(
                            types::I64,
                            (((chunk_idx as u64) << 32) | (pc as u64)) as i64,
                        );
                        emit_compact_direct_jit_call(
                            &mut b,
                            callee,
                            undef_this,
                            false,
                            buf_ptr,
                            argc_c,
                            site_c,
                            done_blk,
                        );

                        b.switch_to_block(done_blk);
                        let res = b.block_params(done_blk)[0];
                        b.def_var(reg_vars[ins.dst as usize], res);
                        invalidate_reg(&mut b, ins.dst);
                    } else {
                        // Compact generic direct JIT-to-JIT dispatch for ANY compiled JS closure
                        // (including closures with upvalues!), avoiding `jit_call_at` round-trip.
                        let buf_ptr = b.ins().stack_addr(ptr_ty, scratch_slot, 0);
                        for i in 0..argc {
                            let av = b.use_var(reg_vars[arg_base + i]);
                            b.ins().store(mem_trusted, av, buf_ptr, (i * 8) as i32);
                        }
                        let argc_c = b.ins().iconst(types::I32, argc as i64);
                        let site_c = b.ins().iconst(
                            types::I64,
                            (((chunk_idx as u64) << 32) | (pc as u64)) as i64,
                        );
                        let done_blk = b.create_block();
                        b.append_block_param(done_blk, types::I64);
                        emit_compact_direct_jit_call(
                            &mut b,
                            callee,
                            undef_this,
                            false,
                            buf_ptr,
                            argc_c,
                            site_c,
                            done_blk,
                        );

                        b.switch_to_block(done_blk);
                        let res = b.block_params(done_blk)[0];
                        b.def_var(reg_vars[ins.dst as usize], res);
                        invalidate_reg(&mut b, ins.dst);
                    }
                }
                Op::CallThis => {
                    let argc = ins.flags as usize;
                    let recv = b.use_var(reg_vars[ins.b as usize]);
                    let arg_base = ins.b as usize + 1;
                    if let Some(fused_plan) = boxed_fused_calls.get(&pc) {
                        let call_sroa_sid = sroa_plan.call_ret_by_pc.get(&pc).copied();
                        let deferred_ci = deferred_str_call_ci.get(&pc).copied();
                        let mut arg_vals = Vec::with_capacity(argc);
                        for i in 0..argc {
                            if i == 0 && deferred_ci.is_some() {
                                arg_vals.push(undef_c);
                            } else {
                                arg_vals.push(b.use_var(reg_vars[arg_base + i]));
                            }
                        }
                        let objs_ptr = b.use_var(objs_ptr_var);
                        let ov_hdrs_ptr = ov_hdrs_ptr_var.map_or(zero_ptr, |v| b.use_var(v));
                        let slow_call = b.create_block();
                        b.set_cold_block(slow_call);
                        let done_blk = b.create_block();
                        b.append_block_param(done_blk, types::I64);

                        let mut proto_self_heal_cell: Option<(u64, usize)> = None;
                        match &fused_plan.kind {
                            BoxedFusedCallKind::OwnBuiltin {
                                expected_recv_bits,
                                recv_oid,
                                expected_shape_id,
                                slot,
                                expected_fn_bits,
                                builtin,
                            } => {
                                if *builtin == intrinsics::KnownBuiltin::ArrIsArray {
                                    // `Array` carries `FLAG_IS_PROTO`, so any mutation to
                                    // `Array.isArray` (including replacing with a getter) bumps `proto_epoch`.
                                    let exp_recv =
                                        b.ins().iconst(types::I64, *expected_recv_bits as i64);
                                    let recv_ok = b.ins().icmp(IntCC::Equal, recv, exp_recv);
                                    let cur_ep = b.ins().load(types::I64, mem_trusted, vm_ptr, 56);
                                    let exp_ep = b
                                        .ins()
                                        .iconst(types::I64, expected_proto_epoch as i64);
                                    let ep_ok = b.ins().icmp(IntCC::Equal, cur_ep, exp_ep);
                                    let fast_ok = b.ins().band(recv_ok, ep_ok);
                                    let run_blk = b.create_block();
                                    b.ins().brif(fast_ok, run_blk, &[], slow_call, &[]);

                                    b.switch_to_block(run_blk);
                                    let call = b
                                        .ins()
                                        .call(h.arr_is_array_fast, &[vm_ptr, arg_vals[0]]);
                                    let r = b.inst_results(call)[0];
                                    emit_check_exc(&mut b, r);
                                    b.ins().jump(done_blk, &[r.into()]);
                                } else {
                                    let exp_recv =
                                        b.ins().iconst(types::I64, *expected_recv_bits as i64);
                                    let recv_ok = b.ins().icmp(IntCC::Equal, recv, exp_recv);
                                    let chk_shape = b.create_block();
                                    b.ins().brif(recv_ok, chk_shape, &[], slow_call, &[]);

                                    b.switch_to_block(chk_shape);
                                    let math_off = b
                                        .ins()
                                        .iconst(ptr_ty, ((*recv_oid as usize) * 64) as i64);
                                    let math_addr = b.ins().iadd(objs_ptr, math_off);
                                    let shape = b.ins().load(types::I32, mem_trusted, math_addr, 0);
                                    let shape_ok = b.ins().icmp_imm_s(
                                        IntCC::Equal,
                                        shape,
                                        *expected_shape_id as i64,
                                    );
                                    let chk_fn = b.create_block();
                                    b.ins().brif(shape_ok, chk_fn, &[], slow_call, &[]);

                                    b.switch_to_block(chk_fn);
                                    let cur_fn = pic::emit_load_slot(
                                        &mut b,
                                        ptr_ty,
                                        mem_trusted,
                                        math_addr,
                                        ov_hdrs_ptr,
                                        *slot,
                                        slow_call,
                                    );
                                    let exp_fn =
                                        b.ins().iconst(types::I64, *expected_fn_bits as i64);
                                    let fn_ok = b.ins().icmp(IntCC::Equal, cur_fn, exp_fn);
                                    let run_blk = b.create_block();
                                    b.ins().brif(fn_ok, run_blk, &[], slow_call, &[]);

                                    b.switch_to_block(run_blk);
                                    if matches!(
                                        *builtin,
                                        intrinsics::KnownBuiltin::ObjectKeys
                                            | intrinsics::KnownBuiltin::ReflectOwnKeys
                                    ) {
                                        let fref =
                                            if *builtin == intrinsics::KnownBuiltin::ObjectKeys {
                                                h.object_keys_fast
                                            } else {
                                                h.reflect_own_keys_fast
                                            };
                                        let call = b.ins().call(fref, &[vm_ptr, arg_vals[0]]);
                                        let r = b.inst_results(call)[0];
                                        let is_bail = b.ins().icmp(IntCC::Equal, r, empty_val_c);
                                        let ok_blk = b.create_block();
                                        b.ins().brif(is_bail, slow_call, &[], ok_blk, &[]);
                                        b.switch_to_block(ok_blk);
                                        emit_check_exc(&mut b, r);
                                        on_vm_mutating_call(&mut b);
                                        b.ins().jump(done_blk, &[r.into()]);
                                    } else {
                                        let res = intrinsics::emit_math_intrinsic_boxed(
                                            &mut b, mem_plain, *builtin, &arg_vals, slow_call,
                                        );
                                        b.ins().jump(done_blk, &[res.into()]);
                                    }
                                }
                            }
                            BoxedFusedCallKind::Proto { targets } => {
                                // Guard: prototype epoch unchanged since compile time!
                                let cur_ep = b.ins().load(types::I64, mem_trusted, vm_ptr, 56);
                                let exp_ep =
                                    b.ins().iconst(types::I64, expected_proto_epoch as i64);
                                let ep_ok = b.ins().icmp(IntCC::Equal, cur_ep, exp_ep);
                                let after_ep = b.create_block();
                                b.ins().brif(ep_ok, after_ep, &[], slow_call, &[]);
                                b.switch_to_block(after_ep);

                                let (recv_addr, recv_shape) =
                                    if let Some(rc) = reg_obj_cache.iter().find(|rc| rc.reg == ins.b)
                                    {
                                        let ca = b.use_var(rc.addr_var);
                                        let cs = b.use_var(rc.shape_var);
                                        let has_c = b.ins().icmp_imm_s(IntCC::NotEqual, ca, 0);
                                        let cold = b.create_block();
                                        let got = b.create_block();
                                        b.append_block_param(got, ptr_ty);
                                        b.append_block_param(got, types::I32);
                                        b.ins().brif(
                                            has_c,
                                            got,
                                            &[ca.into(), cs.into()],
                                            cold,
                                            &[],
                                        );

                                        b.switch_to_block(cold);
                                        let (a, s) = pic::emit_unbox_obj_addr_and_shape(
                                            &mut b, ptr_ty, mem_trusted, recv, objs_ptr, slow_call,
                                        );
                                        b.def_var(rc.addr_var, a);
                                        b.def_var(rc.shape_var, s);
                                        b.ins().jump(got, &[a.into(), s.into()]);

                                        b.switch_to_block(got);
                                        (b.block_params(got)[0], b.block_params(got)[1])
                                    } else {
                                        pic::emit_unbox_obj_addr_and_shape(
                                            &mut b, ptr_ty, mem_trusted, recv, objs_ptr, slow_call,
                                        )
                                    };

                                if targets.len() == 1 {
                                    if let BoxedMethodTarget::DirectJit {
                                        expected_fn_bits, ..
                                    } = targets[0].1
                                    {
                                        let mut cell = Box::new([u32::MAX; 4]);
                                        let ptr = cell.as_mut_ptr() as usize;
                                        ic_cells.push(cell);
                                        proto_self_heal_cell = Some((expected_fn_bits, ptr));
                                    }
                                }

                                for (ti, (shape_id, target)) in targets.iter().enumerate() {
                                    let is_last = ti + 1 == targets.len();
                                    let m = b
                                        .ins()
                                        .icmp_imm_s(IntCC::Equal, recv_shape, *shape_id as i64);
                                    let hit = b.create_block();
                                    let next = if is_last {
                                        slow_call
                                    } else {
                                        b.create_block()
                                    };
                                    if ti == 0 {
                                        if let Some((_, cell_ptr_u)) = proto_self_heal_cell {
                                            let chk_cell = b.create_block();
                                            b.ins().brif(m, hit, &[], chk_cell, &[]);
                                            b.switch_to_block(chk_cell);
                                            let cptr = b.ins().iconst(ptr_ty, cell_ptr_u as i64);
                                            let c0 = b.ins().load(types::I32, mem_trusted, cptr, 0);
                                            let c1 = b.ins().load(types::I32, mem_trusted, cptr, 4);
                                            let c2 = b.ins().load(types::I32, mem_trusted, cptr, 8);
                                            let c3 =
                                                b.ins().load(types::I32, mem_trusted, cptr, 12);
                                            let mc0 = b.ins().icmp(IntCC::Equal, recv_shape, c0);
                                            let mc1 = b.ins().icmp(IntCC::Equal, recv_shape, c1);
                                            let mc2 = b.ins().icmp(IntCC::Equal, recv_shape, c2);
                                            let mc3 = b.ins().icmp(IntCC::Equal, recv_shape, c3);
                                            let m01 = b.ins().bor(mc0, mc1);
                                            let m23 = b.ins().bor(mc2, mc3);
                                            let m_any = b.ins().bor(m01, m23);
                                            b.ins().brif(m_any, hit, &[], slow_call, &[]);
                                        } else {
                                            b.ins().brif(m, hit, &[], next, &[]);
                                        }
                                    } else {
                                        b.ins().brif(m, hit, &[], next, &[]);
                                    }

                                    b.switch_to_block(hit);
                                    match target {
                                        BoxedMethodTarget::Inlined(mplan) => {
                                            let res = inline_method::emit_inlined_boxed_method(
                                                &mut b,
                                                vm,
                                                ptr_ty,
                                                mem_trusted,
                                                mem_plain,
                                                vm_ptr,
                                                objs_ptr,
                                                ov_hdrs_ptr,
                                                slow_call,
                                                recv,
                                                recv_addr,
                                                &arg_vals,
                                                mplan,
                                            );
                                            b.ins().jump(done_blk, &[res.into()]);
                                        }
                                        BoxedMethodTarget::BoxedInlined {
                                            plan,
                                            proto_closure_cid,
                                        } => {
                                            let callee_uv_ptr = proto_closure_cid.map(|cid| {
                                                let chdrs_ptr = b.ins().load(
                                                    ptr_ty,
                                                    mem_trusted,
                                                    vm_ptr,
                                                    VM_CLOSURE_HEADERS_PTR_OFFSET,
                                                );
                                                let hdr_off = b
                                                    .ins()
                                                    .iconst(ptr_ty, ((cid as u64) * 16) as i64);
                                                let hdr_addr = b.ins().iadd(chdrs_ptr, hdr_off);
                                                b.ins().load(ptr_ty, mem_trusted, hdr_addr, 8)
                                            });
                                            let sroa_vars = call_sroa_sid
                                                .map(|sid| sroa_field_vars[sid].as_slice());
                                            let mut bi_ctx = inline_method::BoxedInlineEmitCtx {
                                                vm,
                                                ptr_ty,
                                                mem_trusted,
                                                mem_plain,
                                                vm_ptr,
                                                objs_ptr_var,
                                                ov_hdrs_ptr_var,
                                                upvalues_ptr_var,
                                                scratch_slot,
                                                exc_block,
                                                expected_proto_epoch,
                                                f_add: h.add,
                                                f_sub: h.sub,
                                                f_mul: h.mul,
                                                f_div: h.div,
                                                f_rem: h.rem,
                                                f_inc_dec: h.inc_dec,
                                                f_neg_slow: h.neg_slow,
                                                f_lt: h.lt,
                                                f_lte: h.lte,
                                                f_strict_eq: h.strict_eq,
                                                f_is_truthy: h.is_truthy,
                                                f_js_typeof: h.js_typeof,
                                                f_get_global: h.get_global,
                                                f_get_prop: h.get_prop,
                                                f_set_prop: h.set_prop,
                                                f_load_str_const: h.load_str_const,
                                                f_call: h.call,
                                                f_refill_obj_slab: h.refill_obj_slab,
                                                f_resolve_obj_lit_shape: h.resolve_obj_lit_shape,
                                                site_shape_cells,
                                            };
                                            let res = inline_method::emit_boxed_inline_plan(
                                                &mut b,
                                                &mut bi_ctx,
                                                recv,
                                                Some(recv_addr),
                                                callee_uv_ptr,
                                                &arg_vals,
                                                plan,
                                                slow_call,
                                                sroa_vars,
                                            );
                                            if !plan.is_vm_non_mutating(sroa_vars.is_some()) {
                                                on_vm_mutating_call(&mut b);
                                            }
                                            b.ins().jump(done_blk, &[res.into()]);
                                        }
                                        BoxedMethodTarget::Builtin(kb) => {
                                            emit_known_builtin_call_this(
                                                &mut b,
                                                *kb,
                                                recv,
                                                arg_base,
                                                argc,
                                                &arg_vals,
                                                bitwise_only_regs[ins.dst as usize],
                                                &bb_const_bool,
                                                &bb_known_i32,
                                                slow_call,
                                                done_blk,
                                            );
                                        }
                                        BoxedMethodTarget::DirectJit {
                                            callee_chunk_idx,
                                            closure_ctx,
                                            ..
                                        } => {
                                            let jit_len =
                                                b.ins().load(ptr_ty, mem_trusted, vm_ptr, 72);
                                            let idx_c = b
                                                .ins()
                                                .iconst(ptr_ty, *callee_chunk_idx as i64);
                                            let in_b = b
                                                .ins()
                                                .icmp(IntCC::UnsignedLessThan, idx_c, jit_len);
                                            let chk_exec = b.create_block();
                                            b.ins().brif(in_b, chk_exec, &[], slow_call, &[]);

                                            b.switch_to_block(chk_exec);
                                            let jit_ptr =
                                                b.ins().load(ptr_ty, mem_trusted, vm_ptr, 64);
                                            let fn_ptr = b.ins().load(
                                                ptr_ty,
                                                mem_trusted,
                                                jit_ptr,
                                                (*callee_chunk_idx as i32) * 8,
                                            );
                                            let has_fn =
                                                b.ins().icmp_imm_s(IntCC::NotEqual, fn_ptr, 0);
                                            let cur_depth = b.ins().load(
                                                ptr_ty,
                                                mem_trusted,
                                                vm_ptr,
                                                VM_JIT_DEPTH_OFFSET,
                                            );
                                            let eff_depth = if let Some(rem_d) = fast_self_rem_depth
                                            {
                                                let rem_p = b.ins().uextend(ptr_ty, rem_d);
                                                let max_p = b
                                                    .ins()
                                                    .iconst(ptr_ty, self_max_depth as i64);
                                                let d = b.ins().isub(max_p, rem_p);
                                                b.ins().umax(cur_depth, d)
                                            } else {
                                                cur_depth
                                            };
                                            let callee_max = max_jit_depth_for_boxed_chunk(
                                                &vm.program.chunks[*callee_chunk_idx],
                                            );
                                            let eff_max = self_max_depth
                                                .min(callee_max)
                                                .min(MAX_GENERIC_JIT_CALL_DEPTH);
                                            let max_d_const =
                                                b.ins().iconst(ptr_ty, eff_max as i64);
                                            let vm_max_d = b.ins().load(
                                                ptr_ty,
                                                mem_trusted,
                                                vm_ptr,
                                                VM_EFFECTIVE_MAX_CALL_DEPTH_OFFSET,
                                            );
                                            let max_d = b.ins().umin(max_d_const, vm_max_d);
                                            let depth_ok = b.ins().icmp(
                                                IntCC::UnsignedLessThan,
                                                eff_depth,
                                                max_d,
                                            );
                                            let can_call = b.ins().band(has_fn, depth_ok);
                                            let call_ok_blk = b.create_block();
                                            let depth_fail_blk = b.create_block();
                                            b.set_cold_block(depth_fail_blk);
                                            b.ins().brif(
                                                can_call,
                                                call_ok_blk,
                                                &[],
                                                depth_fail_blk,
                                                &[],
                                            );

                                            b.switch_to_block(depth_fail_blk);
                                            let hit_vm_max = b.ins().icmp(
                                                IntCC::UnsignedGreaterThanOrEqual,
                                                eff_depth,
                                                vm_max_d,
                                            );
                                            let need_ovf = b.ins().band(has_fn, hit_vm_max);
                                            b.ins().brif(
                                                need_ovf,
                                                stack_ovf_block,
                                                &[],
                                                slow_call,
                                                &[],
                                            );

                                            b.switch_to_block(call_ok_blk);
                                            let m_proceed_blk = b.create_block();
                                            let iwp = load_int_word_ptr(&mut b);
                                            pic::emit_interrupt_poll_to_block(
                                                &mut b,
                                                vm_ptr,
                                                iwp,
                                                h.check_interrupt,
                                                1,
                                                exc_block,
                                                m_proceed_blk,
                                            );
                                            b.switch_to_block(m_proceed_blk);
                                            let saved_uv_ctx =
                                                if let Some((fn_oid, cid)) = *closure_ctx {
                                                    let prev_cobj = b.ins().load(
                                                        types::I32,
                                                        mem_trusted,
                                                        vm_ptr,
                                                        VM_JIT_CLOSURE_OBJ_OFFSET,
                                                    );
                                                    let prev_uvp = b.ins().load(
                                                        ptr_ty,
                                                        mem_trusted,
                                                        vm_ptr,
                                                        VM_JIT_CLOSURE_UV_PTR_OFFSET,
                                                    );
                                                    let chdrs_ptr = b.ins().load(
                                                        ptr_ty,
                                                        mem_trusted,
                                                        vm_ptr,
                                                        VM_CLOSURE_HEADERS_PTR_OFFSET,
                                                    );
                                                    let hdr_off = b
                                                        .ins()
                                                        .iconst(ptr_ty, ((cid as u64) * 16) as i64);
                                                    let hdr_addr = b.ins().iadd(chdrs_ptr, hdr_off);
                                                    let callee_uvp = b
                                                        .ins()
                                                        .load(ptr_ty, mem_trusted, hdr_addr, 8);
                                                    let fn_oid_c =
                                                        b.ins().iconst(types::I32, fn_oid as i64);
                                                    b.ins().store(
                                                        mem_trusted,
                                                        fn_oid_c,
                                                        vm_ptr,
                                                        VM_JIT_CLOSURE_OBJ_OFFSET,
                                                    );
                                                    b.ins().store(
                                                        mem_trusted,
                                                        callee_uvp,
                                                        vm_ptr,
                                                        VM_JIT_CLOSURE_UV_PTR_OFFSET,
                                                    );
                                                    Some((prev_cobj, prev_uvp))
                                                } else {
                                                    None
                                                };
                                            let next_depth = b.ins().iadd_imm_s(eff_depth, 1);
                                            b.ins().store(
                                                mem_trusted,
                                                next_depth,
                                                vm_ptr,
                                                VM_JIT_DEPTH_OFFSET,
                                            );
                                            let buf_ptr =
                                                b.ins().stack_addr(ptr_ty, scratch_slot, 0);
                                            for (ai, &av) in arg_vals.iter().enumerate() {
                                                b.ins().store(
                                                    mem_trusted,
                                                    av,
                                                    buf_ptr,
                                                    (ai * 8) as i32,
                                                );
                                            }
                                            let argc_c = b.ins().iconst(types::I32, argc as i64);
                                            let sig_ref = jit_fn_sig_ref.unwrap();
                                            let dcall = b.ins().call_indirect(
                                                sig_ref,
                                                fn_ptr,
                                                &[vm_ptr, recv, buf_ptr, argc_c],
                                            );
                                            let dres = b.inst_results(dcall)[0];
                                            b.ins().store(
                                                mem_trusted,
                                                cur_depth,
                                                vm_ptr,
                                                VM_JIT_DEPTH_OFFSET,
                                            );
                                            if let Some((prev_cobj, prev_uvp)) = saved_uv_ctx {
                                                b.ins().store(
                                                    mem_trusted,
                                                    prev_cobj,
                                                    vm_ptr,
                                                    VM_JIT_CLOSURE_OBJ_OFFSET,
                                                );
                                                b.ins().store(
                                                    mem_trusted,
                                                    prev_uvp,
                                                    vm_ptr,
                                                    VM_JIT_CLOSURE_UV_PTR_OFFSET,
                                                );
                                            }
                                            emit_check_exc(&mut b, dres);
                                            on_vm_mutating_call(&mut b);
                                            b.ins().jump(done_blk, &[dres.into()]);
                                        }
                                    }

                                    if !is_last {
                                        b.switch_to_block(next);
                                    }
                                }
                            }
                            BoxedFusedCallKind::StringProto { builtin } => {
                                let cur_ep = b.ins().load(types::I64, mem_trusted, vm_ptr, 56);
                                let exp_ep =
                                    b.ins().iconst(types::I64, expected_proto_epoch as i64);
                                let ep_ok = b.ins().icmp(IntCC::Equal, cur_ep, exp_ep);
                                let is_s = emit_is_tag(&mut b, recv, TAG_STR);
                                let fast_ok = b.ins().band(ep_ok, is_s);
                                let run_str = b.create_block();
                                b.ins().brif(fast_ok, run_str, &[], slow_call, &[]);

                                b.switch_to_block(run_str);
                                if let Some(ci) = deferred_ci {
                                    let ch_c = b.ins().iconst(types::I32, chunk_idx as i64);
                                    let ci_c = b.ins().iconst(types::I32, ci as i64);
                                    let helper = match builtin {
                                        intrinsics::KnownBuiltin::StrStartsWith => {
                                            h.str_starts_with_const_fast
                                        }
                                        intrinsics::KnownBuiltin::StrEndsWith => {
                                            h.str_ends_with_const_fast
                                        }
                                        _ => unreachable!(),
                                    };
                                    let call = b.ins().call(helper, &[vm_ptr, recv, ch_c, ci_c]);
                                    let res = b.inst_results(call)[0];
                                    let empty_c =
                                        b.ins().iconst(types::I64, Value::EMPTY.bits() as i64);
                                    let hit = b.ins().icmp(IntCC::NotEqual, res, empty_c);
                                    b.ins().brif(hit, done_blk, &[res.into()], slow_call, &[]);
                                } else {
                                    emit_known_builtin_call_this(
                                        &mut b,
                                        *builtin,
                                        recv,
                                        arg_base,
                                        argc,
                                        &arg_vals,
                                        bitwise_only_regs[ins.dst as usize],
                                        &bb_const_bool,
                                        &bb_known_i32,
                                        slow_call,
                                        done_blk,
                                    );
                                }
                            }
                        }

                        b.switch_to_block(slow_call);
                        let ic_c = b.ins().iconst(types::I32, fused_plan.ic_idx as i64);
                        let site_c = b.ins().iconst(types::I64, (((chunk_idx as u64) << 32) | (pc as u64)) as i64);
                        let gp = if let Some((exp_fn_bits, cell_ptr_u)) = proto_self_heal_cell {
                            let exp_fn_c = b.ins().iconst(types::I64, exp_fn_bits as i64);
                            let exp_ep_c =
                                b.ins().iconst(types::I64, expected_proto_epoch as i64);
                            let cptr_c = b.ins().iconst(ptr_ty, cell_ptr_u as i64);
                            b.ins().call(
                                h.get_prop_fill_proto_cell,
                                &[vm_ptr, recv, ic_c, site_c, exp_fn_c, exp_ep_c, cptr_c],
                            )
                        } else {
                            b.ins().call(h.get_prop, &[vm_ptr, recv, ic_c, site_c])
                        };
                        let fn_val = b.inst_results(gp)[0];
                        emit_check_exc(&mut b, fn_val);
                        on_vm_mutating_call(&mut b);
                        let buf_ptr = b.ins().stack_addr(ptr_ty, scratch_slot, 0);
                        for (ai, &av) in arg_vals.iter().enumerate() {
                            let v = if ai == 0 {
                                if let Some(ci) = deferred_ci {
                                    let ch_c = b.ins().iconst(types::I32, chunk_idx as i64);
                                    let ci_c = b.ins().iconst(types::I32, ci as i64);
                                    let lcall =
                                        b.ins().call(h.load_str_const, &[vm_ptr, ch_c, ci_c]);
                                    b.inst_results(lcall)[0]
                                } else {
                                    av
                                }
                            } else {
                                av
                            };
                            b.ins().store(mem_trusted, v, buf_ptr, (ai * 8) as i32);
                        }
                        let argc_c = b.ins().iconst(types::I32, argc as i64);
                        // Even when a fused Proto site misses shape/epoch/fn_ptr, keep JS closure
                        // calls native JIT-to-JIT instead of paying a Rust `jit_call_at` round-trip!
                        emit_compact_direct_jit_call(
                            &mut b,
                            fn_val,
                            recv,
                            true,
                            buf_ptr,
                            argc_c,
                            site_c,
                            done_blk,
                        );

                        b.switch_to_block(done_blk);
                        let res = b.block_params(done_blk)[0];
                        if let Some(sid) = call_sroa_sid {
                            if let Some(fb_var) = sroa_fallback_vars[sid] {
                                b.def_var(fb_var, res);
                            }
                        }
                        b.def_var(reg_vars[ins.dst as usize], res);
                        invalidate_reg(&mut b, ins.dst);
                    } else if let Some(target) = guarded_calls.get(&pc) {
                        let callee = b.use_var(reg_vars[ins.a as usize]);
                        let mut arg_vals = Vec::with_capacity(argc);
                        for i in 0..argc {
                            arg_vals.push(b.use_var(reg_vars[arg_base + i]));
                        }
                        let slow_call = b.create_block();
                        let done_blk = b.create_block();
                        b.append_block_param(done_blk, types::I64);

                        match target {
                            intrinsics::CalleeGuardedTarget::Builtin {
                                expected_bits,
                                builtin,
                            } => {
                                let exp_c = b.ins().iconst(types::I64, *expected_bits as i64);
                                let matched = b.ins().icmp(IntCC::Equal, callee, exp_c);
                                let fast_blk = b.create_block();
                                b.ins().brif(matched, fast_blk, &[], slow_call, &[]);
                                b.switch_to_block(fast_blk);

                                emit_known_builtin_call_this(
                                    &mut b,
                                    *builtin,
                                    recv,
                                    arg_base,
                                    argc,
                                    &arg_vals,
                                    bitwise_only_regs[ins.dst as usize],
                                    &bb_const_bool,
                                    &bb_known_i32,
                                    slow_call,
                                    done_blk,
                                );
                            }
                            intrinsics::CalleeGuardedTarget::InlinedMethod {
                                expected_bits,
                                recv_shape,
                                needs_recv_shape_guard,
                                plan,
                            } => {
                                let exp_c = b.ins().iconst(types::I64, *expected_bits as i64);
                                let matched = b.ins().icmp(IntCC::Equal, callee, exp_c);
                                let fast_blk = b.create_block();
                                b.ins().brif(matched, fast_blk, &[], slow_call, &[]);
                                b.switch_to_block(fast_blk);

                                let objs_ptr = b.use_var(objs_ptr_var);
                                let ov_hdrs_ptr = ov_hdrs_ptr_var.map_or(zero_ptr, |v| b.use_var(v));
                                let recv_addr = if *needs_recv_shape_guard {
                                    let cur_ep = b.ins().load(types::I64, mem_trusted, vm_ptr, 56);
                                    let exp_ep =
                                        b.ins().iconst(types::I64, expected_proto_epoch as i64);
                                    let ep_ok = b.ins().icmp(IntCC::Equal, cur_ep, exp_ep);
                                    let after_ep = b.create_block();
                                    b.ins().brif(ep_ok, after_ep, &[], slow_call, &[]);
                                    b.switch_to_block(after_ep);
                                    let (a, s) = pic::emit_unbox_obj_addr_and_shape(
                                        &mut b, ptr_ty, mem_trusted, recv, objs_ptr, slow_call,
                                    );
                                    let sm =
                                        b.ins().icmp_imm_s(IntCC::Equal, s, *recv_shape as i64);
                                    let ok = b.create_block();
                                    b.ins().brif(sm, ok, &[], slow_call, &[]);
                                    b.switch_to_block(ok);
                                    a
                                } else {
                                    zero_ptr
                                };
                                let res = inline_method::emit_inlined_boxed_method(
                                    &mut b,
                                    vm,
                                    ptr_ty,
                                    mem_trusted,
                                    mem_plain,
                                    vm_ptr,
                                    objs_ptr,
                                    ov_hdrs_ptr,
                                    slow_call,
                                    recv,
                                    recv_addr,
                                    &arg_vals,
                                    plan,
                                );
                                b.ins().jump(done_blk, &[res.into()]);
                            }
                            intrinsics::CalleeGuardedTarget::DirectJitClosure {
                                expected_bits,
                                callee_chunk_idx,
                            } => {
                                let exp_c = b.ins().iconst(types::I64, *expected_bits as i64);
                                let matched = b.ins().icmp(IntCC::Equal, callee, exp_c);
                                let callee_ch = &vm.program.chunks[*callee_chunk_idx];
                                let ok_cond = if callee_ch.is_strict || callee_ch.is_arrow {
                                    matched
                                } else {
                                    let recv_obj = emit_is_tag(&mut b, recv, TAG_OBJ);
                                    b.ins().band(matched, recv_obj)
                                };
                                let chk_jit = b.create_block();
                                b.ins().brif(ok_cond, chk_jit, &[], slow_call, &[]);

                                b.switch_to_block(chk_jit);
                                let jit_len = b.ins().load(ptr_ty, mem_trusted, vm_ptr, 72);
                                let idx_c = b.ins().iconst(ptr_ty, *callee_chunk_idx as i64);
                                let in_b = b.ins().icmp(IntCC::UnsignedLessThan, idx_c, jit_len);
                                let load_fn = b.create_block();
                                b.ins().brif(in_b, load_fn, &[], slow_call, &[]);

                                b.switch_to_block(load_fn);
                                let jit_ptr = b.ins().load(ptr_ty, mem_trusted, vm_ptr, 64);
                                let fn_ptr = b.ins().load(
                                    ptr_ty,
                                    mem_trusted,
                                    jit_ptr,
                                    (*callee_chunk_idx as i32) * 8,
                                );
                                let has_fn = b.ins().icmp_imm_s(IntCC::NotEqual, fn_ptr, 0);
                                let do_call = b.create_block();
                                b.ins().brif(has_fn, do_call, &[], slow_call, &[]);

                                b.switch_to_block(do_call);
                                let cur_depth = b.ins().load(
                                    ptr_ty,
                                    mem_trusted,
                                    vm_ptr,
                                    VM_JIT_DEPTH_OFFSET,
                                );
                                let callee_max = max_jit_depth_for_boxed_chunk(
                                    &vm.program.chunks[*callee_chunk_idx],
                                );
                                let eff_max = self_max_depth.min(callee_max);
                                let max_d_const = b.ins().iconst(ptr_ty, eff_max as i64);
                                let vm_max_d = b.ins().load(
                                    ptr_ty,
                                    mem_trusted,
                                    vm_ptr,
                                    VM_EFFECTIVE_MAX_CALL_DEPTH_OFFSET,
                                );
                                let max_d = b.ins().umin(max_d_const, vm_max_d);
                                let depth_ok =
                                    b.ins().icmp(IntCC::UnsignedLessThan, cur_depth, max_d);
                                let call_ok_blk = b.create_block();
                                let ovf_blk = b.create_block();
                                b.ins().brif(depth_ok, call_ok_blk, &[], ovf_blk, &[]);

                                b.switch_to_block(ovf_blk);
                                b.ins().call(h.throw_stack_overflow, &[vm_ptr]);
                                b.ins().jump(exc_block, &[]);

                                b.switch_to_block(call_ok_blk);
                                let proceed_blk = b.create_block();
                                let iwp = load_int_word_ptr(&mut b);
                                pic::emit_interrupt_poll_to_block(
                                    &mut b,
                                    vm_ptr,
                                    iwp,
                                    h.check_interrupt,
                                    1,
                                    exc_block,
                                    proceed_blk,
                                );
                                b.switch_to_block(proceed_blk);
                                let next_depth = b.ins().iadd_imm_s(cur_depth, 1);
                                b.ins().store(
                                    mem_trusted,
                                    next_depth,
                                    vm_ptr,
                                    VM_JIT_DEPTH_OFFSET,
                                );
                                let buf_ptr = b.ins().stack_addr(ptr_ty, scratch_slot, 0);
                                for (ai, &av) in arg_vals.iter().enumerate() {
                                    b.ins().store(mem_trusted, av, buf_ptr, (ai * 8) as i32);
                                }
                                let argc_c = b.ins().iconst(types::I32, argc as i64);
                                let sig_ref = jit_fn_sig_ref.unwrap();
                                let dcall = b.ins().call_indirect(
                                    sig_ref,
                                    fn_ptr,
                                    &[vm_ptr, recv, buf_ptr, argc_c],
                                );
                                let dres = b.inst_results(dcall)[0];
                                b.ins().store(
                                    mem_trusted,
                                    cur_depth,
                                    vm_ptr,
                                    VM_JIT_DEPTH_OFFSET,
                                );
                                emit_check_exc(&mut b, dres);
                                on_vm_mutating_call(&mut b);
                                b.ins().jump(done_blk, &[dres.into()]);
                            }
                        }

                        b.switch_to_block(slow_call);
                        let buf_ptr = b.ins().stack_addr(ptr_ty, scratch_slot, 0);
                        for (ai, &av) in arg_vals.iter().enumerate() {
                            b.ins().store(mem_trusted, av, buf_ptr, (ai * 8) as i32);
                        }
                        let argc_c = b.ins().iconst(types::I32, argc as i64);
                        let site_c = b.ins().iconst(
                            types::I64,
                            (((chunk_idx as u64) << 32) | (pc as u64)) as i64,
                        );
                        emit_compact_direct_jit_call(
                            &mut b,
                            callee,
                            recv,
                            true,
                            buf_ptr,
                            argc_c,
                            site_c,
                            done_blk,
                        );

                        b.switch_to_block(done_blk);
                        let res = b.block_params(done_blk)[0];
                        b.def_var(reg_vars[ins.dst as usize], res);
                        invalidate_reg(&mut b, ins.dst);
                    } else {
                        // v0.6: Polymorphic `call_feedback` specialization + compact generic direct
                        // native JIT-to-JIT dispatch for ANY compiled JS closure (strict, arrow, or
                        // sloppy-with-object-`this`, WITH or WITHOUT upvalues!).
                        let callee = b.use_var(reg_vars[ins.a as usize]);
                        let mut arg_vals = Vec::with_capacity(argc);
                        for i in 0..argc {
                            arg_vals.push(b.use_var(reg_vars[arg_base + i]));
                        }
                        let done_blk = b.create_block();
                        b.append_block_param(done_blk, types::I64);
                        let call_sroa_sid = sroa_plan.call_ret_by_pc.get(&pc).copied();

                        if let Some(poly_targets) = poly_feedback_calls.get(&pc) {
                            let generic_blk = b.create_block();
                            let objs_ptr = b.use_var(objs_ptr_var);
                            let ov_hdrs_ptr = ov_hdrs_ptr_var.map_or(zero_ptr, |v| b.use_var(v));
                            let cur_ep = b.ins().load(types::I64, mem_trusted, vm_ptr, 56);
                            let exp_ep = b.ins().iconst(types::I64, expected_proto_epoch as i64);
                            let ep_ok = b.ins().icmp(IntCC::Equal, cur_ep, exp_ep);
                            let after_ep = b.create_block();
                            b.ins().brif(ep_ok, after_ep, &[], generic_blk, &[]);
                            b.switch_to_block(after_ep);

                            let (recv_addr, recv_shape) = pic::emit_unbox_obj_addr_and_shape(
                                &mut b,
                                ptr_ty,
                                mem_trusted,
                                recv,
                                objs_ptr,
                                generic_blk,
                            );

                            for (ti, target) in poly_targets.iter().enumerate() {
                                let is_last = ti + 1 == poly_targets.len();
                                let next_blk = if is_last {
                                    generic_blk
                                } else {
                                    b.create_block()
                                };
                                let (t_shape, t_fn_bits) = match target {
                                    PolyFeedbackCallTarget::Inlined {
                                        recv_shape,
                                        expected_fn_bits,
                                        ..
                                    }
                                    | PolyFeedbackCallTarget::BoxedInlined {
                                        recv_shape,
                                        expected_fn_bits,
                                        ..
                                    }
                                    | PolyFeedbackCallTarget::DirectJit {
                                        recv_shape,
                                        expected_fn_bits,
                                        ..
                                    } => (*recv_shape, *expected_fn_bits),
                                };
                                let sm = b.ins().icmp_imm_s(IntCC::Equal, recv_shape, t_shape as i64);
                                let exp_fn = b.ins().iconst(types::I64, t_fn_bits as i64);
                                let fm = b.ins().icmp(IntCC::Equal, callee, exp_fn);
                                let both_m = b.ins().band(sm, fm);
                                let hit_blk = b.create_block();
                                b.ins().brif(both_m, hit_blk, &[], next_blk, &[]);

                                b.switch_to_block(hit_blk);
                                match target {
                                    PolyFeedbackCallTarget::Inlined {
                                        needs_recv_shape_guard,
                                        plan,
                                        ..
                                    } => {
                                        let r_addr = if *needs_recv_shape_guard {
                                            recv_addr
                                        } else {
                                            zero_ptr
                                        };
                                        let res = inline_method::emit_inlined_boxed_method(
                                            &mut b,
                                            vm,
                                            ptr_ty,
                                            mem_trusted,
                                            mem_plain,
                                            vm_ptr,
                                            objs_ptr,
                                            ov_hdrs_ptr,
                                            generic_blk,
                                            recv,
                                            r_addr,
                                            &arg_vals,
                                            plan,
                                        );
                                        b.ins().jump(done_blk, &[res.into()]);
                                    }
                                    PolyFeedbackCallTarget::BoxedInlined {
                                        proto_closure_cid,
                                        plan,
                                        ..
                                    } => {
                                        let callee_uv_ptr = proto_closure_cid.map(|cid| {
                                            let chdrs_ptr = b.ins().load(
                                                ptr_ty,
                                                mem_trusted,
                                                vm_ptr,
                                                VM_CLOSURE_HEADERS_PTR_OFFSET,
                                            );
                                            let hdr_off = b
                                                .ins()
                                                .iconst(ptr_ty, ((cid as u64) * 16) as i64);
                                            let hdr_addr = b.ins().iadd(chdrs_ptr, hdr_off);
                                            b.ins().load(ptr_ty, mem_trusted, hdr_addr, 8)
                                        });
                                        let sroa_vars = call_sroa_sid
                                            .map(|sid| sroa_field_vars[sid].as_slice());
                                        let mut bi_ctx = inline_method::BoxedInlineEmitCtx {
                                            vm,
                                            ptr_ty,
                                            mem_trusted,
                                            mem_plain,
                                            vm_ptr,
                                            objs_ptr_var,
                                            ov_hdrs_ptr_var,
                                            upvalues_ptr_var,
                                            scratch_slot,
                                            exc_block,
                                            expected_proto_epoch,
                                            f_add: h.add,
                                            f_sub: h.sub,
                                            f_mul: h.mul,
                                            f_div: h.div,
                                            f_rem: h.rem,
                                            f_inc_dec: h.inc_dec,
                                            f_neg_slow: h.neg_slow,
                                            f_lt: h.lt,
                                            f_lte: h.lte,
                                            f_strict_eq: h.strict_eq,
                                            f_is_truthy: h.is_truthy,
                                            f_js_typeof: h.js_typeof,
                                            f_get_global: h.get_global,
                                            f_get_prop: h.get_prop,
                                            f_set_prop: h.set_prop,
                                            f_load_str_const: h.load_str_const,
                                            f_call: h.call,
                                            f_refill_obj_slab: h.refill_obj_slab,
                                            f_resolve_obj_lit_shape: h.resolve_obj_lit_shape,
                                            site_shape_cells,
                                        };
                                        let res = inline_method::emit_boxed_inline_plan(
                                            &mut b,
                                            &mut bi_ctx,
                                            recv,
                                            Some(recv_addr),
                                            callee_uv_ptr,
                                            &arg_vals,
                                            plan,
                                            generic_blk,
                                            sroa_vars,
                                        );
                                        if !plan.is_vm_non_mutating(sroa_vars.is_some()) {
                                            on_vm_mutating_call(&mut b);
                                        }
                                        b.ins().jump(done_blk, &[res.into()]);
                                    }
                                    PolyFeedbackCallTarget::DirectJit {
                                        callee_chunk_idx,
                                        closure_ctx,
                                        ..
                                    } => {
                                        let jit_len =
                                            b.ins().load(ptr_ty, mem_trusted, vm_ptr, 72);
                                        let idx_c =
                                            b.ins().iconst(ptr_ty, *callee_chunk_idx as i64);
                                        let in_b =
                                            b.ins().icmp(IntCC::UnsignedLessThan, idx_c, jit_len);
                                        let chk_exec = b.create_block();
                                        b.ins().brif(in_b, chk_exec, &[], generic_blk, &[]);

                                        b.switch_to_block(chk_exec);
                                        let jit_ptr =
                                            b.ins().load(ptr_ty, mem_trusted, vm_ptr, 64);
                                        let fn_ptr = b.ins().load(
                                            ptr_ty,
                                            mem_trusted,
                                            jit_ptr,
                                            (*callee_chunk_idx as i32) * 8,
                                        );
                                        let has_fn =
                                            b.ins().icmp_imm_s(IntCC::NotEqual, fn_ptr, 0);
                                        let cur_depth = b.ins().load(
                                            ptr_ty,
                                            mem_trusted,
                                            vm_ptr,
                                            VM_JIT_DEPTH_OFFSET,
                                        );
                                        let eff_depth = if let Some(rem_d) = fast_self_rem_depth {
                                            let rem_p = b.ins().uextend(ptr_ty, rem_d);
                                            let max_p =
                                                b.ins().iconst(ptr_ty, self_max_depth as i64);
                                            let d = b.ins().isub(max_p, rem_p);
                                            b.ins().umax(cur_depth, d)
                                        } else {
                                            cur_depth
                                        };
                                        let max_d_const = b
                                            .ins()
                                            .iconst(ptr_ty, MAX_GENERIC_JIT_CALL_DEPTH as i64);
                                        let vm_max_d = b.ins().load(
                                            ptr_ty,
                                            mem_trusted,
                                            vm_ptr,
                                            VM_EFFECTIVE_MAX_CALL_DEPTH_OFFSET,
                                        );
                                        let max_d = b.ins().umin(max_d_const, vm_max_d);
                                        let depth_ok = b.ins().icmp(
                                            IntCC::UnsignedLessThan,
                                            eff_depth,
                                            max_d,
                                        );
                                        let can_call = b.ins().band(has_fn, depth_ok);
                                        let do_call = b.create_block();
                                        b.ins().brif(can_call, do_call, &[], generic_blk, &[]);

                                        b.switch_to_block(do_call);
                                        let go_blk = b.create_block();
                                        let iwp = load_int_word_ptr(&mut b);
                                        pic::emit_interrupt_poll_to_block(
                                            &mut b,
                                            vm_ptr,
                                            iwp,
                                            h.check_interrupt,
                                            1,
                                            exc_block,
                                            go_blk,
                                        );
                                        b.switch_to_block(go_blk);
                                        let saved_uv = if let Some((fn_oid, cid)) = *closure_ctx {
                                            let prev_cobj = b.ins().load(
                                                types::I32,
                                                mem_trusted,
                                                vm_ptr,
                                                VM_JIT_CLOSURE_OBJ_OFFSET,
                                            );
                                            let prev_uvp = b.ins().load(
                                                ptr_ty,
                                                mem_trusted,
                                                vm_ptr,
                                                VM_JIT_CLOSURE_UV_PTR_OFFSET,
                                            );
                                            let chdrs_ptr = b.ins().load(
                                                ptr_ty,
                                                mem_trusted,
                                                vm_ptr,
                                                VM_CLOSURE_HEADERS_PTR_OFFSET,
                                            );
                                            let hdr_off = b
                                                .ins()
                                                .iconst(ptr_ty, ((cid as u64) * 16) as i64);
                                            let hdr_addr = b.ins().iadd(chdrs_ptr, hdr_off);
                                            let callee_uvp =
                                                b.ins().load(ptr_ty, mem_trusted, hdr_addr, 8);
                                            let fn_oid_c =
                                                b.ins().iconst(types::I32, fn_oid as i64);
                                            b.ins().store(
                                                mem_trusted,
                                                fn_oid_c,
                                                vm_ptr,
                                                VM_JIT_CLOSURE_OBJ_OFFSET,
                                            );
                                            b.ins().store(
                                                mem_trusted,
                                                callee_uvp,
                                                vm_ptr,
                                                VM_JIT_CLOSURE_UV_PTR_OFFSET,
                                            );
                                            Some((prev_cobj, prev_uvp))
                                        } else {
                                            None
                                        };
                                        let next_depth = b.ins().iadd_imm_s(eff_depth, 1);
                                        b.ins().store(
                                            mem_trusted,
                                            next_depth,
                                            vm_ptr,
                                            VM_JIT_DEPTH_OFFSET,
                                        );
                                        let buf_ptr =
                                            b.ins().stack_addr(ptr_ty, scratch_slot, 0);
                                        for (ai, &av) in arg_vals.iter().enumerate() {
                                            b.ins().store(
                                                mem_trusted,
                                                av,
                                                buf_ptr,
                                                (ai * 8) as i32,
                                            );
                                        }
                                        let argc_c = b.ins().iconst(types::I32, argc as i64);
                                        let sig_ref = jit_fn_sig_ref.unwrap();
                                        let dcall = b.ins().call_indirect(
                                            sig_ref,
                                            fn_ptr,
                                            &[vm_ptr, recv, buf_ptr, argc_c],
                                        );
                                        let dres = b.inst_results(dcall)[0];
                                        b.ins().store(
                                            mem_trusted,
                                            cur_depth,
                                            vm_ptr,
                                            VM_JIT_DEPTH_OFFSET,
                                        );
                                        if let Some((prev_cobj, prev_uvp)) = saved_uv {
                                            b.ins().store(
                                                mem_trusted,
                                                prev_cobj,
                                                vm_ptr,
                                                VM_JIT_CLOSURE_OBJ_OFFSET,
                                            );
                                            b.ins().store(
                                                mem_trusted,
                                                prev_uvp,
                                                vm_ptr,
                                                VM_JIT_CLOSURE_UV_PTR_OFFSET,
                                            );
                                        }
                                        emit_check_exc(&mut b, dres);
                                        on_vm_mutating_call(&mut b);
                                        b.ins().jump(done_blk, &[dres.into()]);
                                    }
                                }
                                if !is_last {
                                    b.switch_to_block(next_blk);
                                }
                            }
                            b.switch_to_block(generic_blk);
                        }

                        let buf_ptr = b.ins().stack_addr(ptr_ty, scratch_slot, 0);
                        for (ai, &av) in arg_vals.iter().enumerate() {
                            b.ins().store(mem_trusted, av, buf_ptr, (ai * 8) as i32);
                        }
                        let argc_c = b.ins().iconst(types::I32, argc as i64);
                        let site_c = b.ins().iconst(
                            types::I64,
                            (((chunk_idx as u64) << 32) | (pc as u64)) as i64,
                        );
                        emit_compact_direct_jit_call(
                            &mut b,
                            callee,
                            recv,
                            true,
                            buf_ptr,
                            argc_c,
                            site_c,
                            done_blk,
                        );

                        b.switch_to_block(done_blk);
                        let res = b.block_params(done_blk)[0];
                        if let Some(sid) = call_sroa_sid {
                            if let Some(fb_var) = sroa_fallback_vars[sid] {
                                b.def_var(fb_var, res);
                            }
                        }
                        b.def_var(reg_vars[ins.dst as usize], res);
                        invalidate_reg(&mut b, ins.dst);
                    }
                }
                Op::Construct => {
                    let callee = b.use_var(reg_vars[ins.a as usize]);
                    let argc = ins.flags as usize;
                    let arg_base = ins.b as usize;
                    let buf_ptr = b.ins().stack_addr(ptr_ty, scratch_slot, 0);
                    for i in 0..argc {
                        let av = b.use_var(reg_vars[arg_base + i]);
                        b.ins().store(mem_trusted, av, buf_ptr, (i * 8) as i32);
                    }
                    let argc_c = b.ins().iconst(types::I32, argc as i64);
                    let site_c = b.ins().iconst(
                        types::I64,
                        (((chunk_idx as u64) << 32) | (pc as u64)) as i64,
                    );
                    let mut cell = Box::new(ConstructIcCell::EMPTY);
                    let cell_ptr_u = (&mut *cell as *mut ConstructIcCell) as usize;
                    construct_ic_cells.push(cell);
                    let cptr = b.ins().iconst(ptr_ty, cell_ptr_u as i64);

                    let slow = b.create_block();
                    b.set_cold_block(slow);
                    let done = b.create_block();
                    b.append_block_param(done, types::I64);

                    // Guard 1: `callee == TAG_OBJ | cell.ctor_oid && vm.ic_valid_epoch == cell.epoch && cell.direct_ok != 0`
                    let cached_coid = b.ins().load(types::I32, mem_trusted, cptr, 0);
                    let cached_coid64 = b.ins().uextend(types::I64, cached_coid);
                    let tag_obj_c = b.ins().iconst(types::I64, TAG_OBJ as i64);
                    let exp_callee = b.ins().bor(cached_coid64, tag_obj_c);
                    let callee_ok = b.ins().icmp(IntCC::Equal, callee, exp_callee);

                    let cur_ep = b
                        .ins()
                        .load(types::I64, mem_trusted, vm_ptr, VM_IC_VALID_EPOCH_OFFSET);
                    let cell_ep = b.ins().load(types::I64, mem_trusted, cptr, 16);
                    let ep_ok = b.ins().icmp(IntCC::Equal, cur_ep, cell_ep);

                    let direct_ok32 = b.ins().load(types::I32, mem_trusted, cptr, 12);
                    let direct_ok = b.ins().icmp_imm_s(IntCC::NotEqual, direct_ok32, 0);

                    let g1 = b.ins().band(callee_ok, ep_ok);
                    let g12 = b.ins().band(g1, direct_ok);
                    let chk_jit = b.create_block();
                    b.ins().brif(g12, chk_jit, &[], slow, &[]);

                    // Guard 2: `ctor_chunk_idx < jit_entries_len && jit_entries[ctor_chunk_idx] != 0 && eff_depth < max_d`
                    b.switch_to_block(chk_jit);
                    let c_chunk32 = b.ins().load(types::I32, mem_trusted, cptr, 8);
                    let c_chunk = b.ins().uextend(ptr_ty, c_chunk32);
                    let jit_len = b.ins().load(ptr_ty, mem_trusted, vm_ptr, 72);
                    let in_b = b.ins().icmp(IntCC::UnsignedLessThan, c_chunk, jit_len);
                    let chk_fn = b.create_block();
                    b.ins().brif(in_b, chk_fn, &[], slow, &[]);

                    b.switch_to_block(chk_fn);
                    let jit_ptr = b.ins().load(ptr_ty, mem_trusted, vm_ptr, 64);
                    let fn_off = b.ins().ishl_imm_u(c_chunk, 3);
                    let fn_slot = b.ins().iadd(jit_ptr, fn_off);
                    let fn_ptr = b.ins().load(ptr_ty, mem_trusted, fn_slot, 0);
                    let has_fn = b.ins().icmp_imm_s(IntCC::NotEqual, fn_ptr, 0);

                    let cur_depth = b
                        .ins()
                        .load(ptr_ty, mem_trusted, vm_ptr, VM_JIT_DEPTH_OFFSET);
                    let eff_depth = if let Some(rem_d) = fast_self_rem_depth {
                        let rem_p = b.ins().uextend(ptr_ty, rem_d);
                        let max_p = b.ins().iconst(ptr_ty, self_max_depth as i64);
                        let d = b.ins().isub(max_p, rem_p);
                        b.ins().umax(cur_depth, d)
                    } else {
                        cur_depth
                    };
                    let max_d_const = b
                        .ins()
                        .iconst(ptr_ty, MAX_GENERIC_JIT_CALL_DEPTH as i64);
                    let vm_max_d = b.ins().load(
                        ptr_ty,
                        mem_trusted,
                        vm_ptr,
                        VM_EFFECTIVE_MAX_CALL_DEPTH_OFFSET,
                    );
                    let max_d = b.ins().umin(max_d_const, vm_max_d);
                    let depth_ok = b.ins().icmp(IntCC::UnsignedLessThan, eff_depth, max_d);
                    let can_direct = b.ins().band(has_fn, depth_ok);
                    let poll_blk = b.create_block();
                    b.ins().brif(can_direct, poll_blk, &[], slow, &[]);

                    b.switch_to_block(poll_blk);
                    let chk_slab = b.create_block();
                    let iwp = load_int_word_ptr(&mut b);
                    pic::emit_interrupt_poll_to_block(
                        &mut b,
                        vm_ptr,
                        iwp,
                        h.check_interrupt,
                        1,
                        exc_block,
                        chk_slab,
                    );

                    // Guard 3: inline bump-alloc from `vm.jit_free_buf` (cold refill if empty)
                    b.switch_to_block(chk_slab);
                    let f_len32 = b.ins().load(
                        types::I32,
                        mem_trusted,
                        vm_ptr,
                        VM_JIT_FREE_BUF_LEN_OFFSET,
                    );
                    let has_free = b.ins().icmp_imm_s(IntCC::NotEqual, f_len32, 0);
                    let refill_blk = b.create_block();
                    b.set_cold_block(refill_blk);
                    let pop_blk = b.create_block();
                    b.append_block_param(pop_blk, types::I32);
                    b.append_block_param(pop_blk, ptr_ty);
                    let cur_objs = b.use_var(objs_ptr_var);
                    b.ins().brif(
                        has_free,
                        pop_blk,
                        &[f_len32.into(), cur_objs.into()],
                        refill_blk,
                        &[],
                    );

                    b.switch_to_block(refill_blk);
                    let rcall = b.ins().call(h.refill_obj_slab, &[vm_ptr]);
                    let new_flen = b.inst_results(rcall)[0];
                    let fresh_objs = b.ins().load(ptr_ty, mem_trusted, vm_ptr, 0);
                    b.ins().jump(pop_blk, &[new_flen.into(), fresh_objs.into()]);

                    b.switch_to_block(pop_blk);
                    let flen = b.block_params(pop_blk)[0];
                    let objs_p = b.block_params(pop_blk)[1];
                    let next_flen = b.ins().iadd_imm_s(flen, -1);
                    b.ins().store(
                        mem_trusted,
                        next_flen,
                        vm_ptr,
                        VM_JIT_FREE_BUF_LEN_OFFSET,
                    );
                    let free_buf_ptr = b.ins().load(
                        ptr_ty,
                        mem_trusted,
                        vm_ptr,
                        VM_JIT_FREE_BUF_PTR_OFFSET,
                    );
                    let fidx_p = b.ins().uextend(ptr_ty, next_flen);
                    let foff = b.ins().ishl_imm_u(fidx_p, 2);
                    let fid_ptr = b.ins().iadd(free_buf_ptr, foff);
                    let inst_oid32 = b.ins().load(types::I32, mem_trusted, fid_ptr, 0);
                    let inst_oid_p = b.ins().uextend(ptr_ty, inst_oid32);
                    let inst_off = b.ins().ishl_imm_u(inst_oid_p, 6);
                    let inst_addr = b.ins().iadd(objs_p, inst_off);

                    let inst_shape32 = b.ins().load(types::I32, mem_trusted, cptr, 4);
                    #[cfg(target_endian = "little")]
                    {
                        let hdr0 = b.ins().uextend(types::I64, inst_shape32);
                        let hdr1 = b.ins().iconst(types::I64, -1i64);
                        b.ins().store(mem_trusted, hdr0, inst_addr, 0);
                        b.ins().store(mem_trusted, hdr1, inst_addr, 8);
                    }
                    #[cfg(target_endian = "big")]
                    {
                        let z8 = b.ins().iconst(types::I8, 0);
                        let z16 = b.ins().iconst(types::I16, 0);
                        let neg1 = b.ins().iconst(types::I32, -1i64);
                        b.ins().store(mem_trusted, inst_shape32, inst_addr, 0);
                        b.ins().store(mem_trusted, z8, inst_addr, 4);
                        b.ins().store(mem_trusted, z8, inst_addr, 5);
                        b.ins().store(mem_trusted, z16, inst_addr, 6);
                        b.ins().store(mem_trusted, neg1, inst_addr, 8);
                        b.ins().store(mem_trusted, neg1, inst_addr, 12);
                    }
                    for i in 0..INLINE_SLOTS {
                        b.ins()
                            .store(mem_trusted, undef_c, inst_addr, (16 + i * 8) as i32);
                    }

                    let inst_oid64 = b.ins().uextend(types::I64, inst_oid32);
                    let inst_val = b.ins().bor(inst_oid64, tag_obj_c);

                    let prev_cobj = b.ins().load(
                        types::I32,
                        mem_trusted,
                        vm_ptr,
                        VM_JIT_CLOSURE_OBJ_OFFSET,
                    );
                    let prev_nt = b.ins().load(
                        types::I64,
                        mem_trusted,
                        vm_ptr,
                        VM_CURRENT_NEW_TARGET_OFFSET,
                    );
                    b.ins().store(
                        mem_trusted,
                        cached_coid,
                        vm_ptr,
                        VM_JIT_CLOSURE_OBJ_OFFSET,
                    );
                    b.ins().store(
                        mem_trusted,
                        undef_c,
                        vm_ptr,
                        VM_CURRENT_NEW_TARGET_OFFSET,
                    );
                    let next_depth = b.ins().iadd_imm_s(eff_depth, 1);
                    b.ins().store(
                        mem_trusted,
                        next_depth,
                        vm_ptr,
                        VM_JIT_DEPTH_OFFSET,
                    );
                    let sig_ref = jit_fn_sig_ref.unwrap();
                    let dcall = b.ins().call_indirect(
                        sig_ref,
                        fn_ptr,
                        &[vm_ptr, inst_val, buf_ptr, argc_c],
                    );
                    let dres = b.inst_results(dcall)[0];
                    b.ins().store(
                        mem_trusted,
                        cur_depth,
                        vm_ptr,
                        VM_JIT_DEPTH_OFFSET,
                    );
                    b.ins().store(
                        mem_trusted,
                        prev_nt,
                        vm_ptr,
                        VM_CURRENT_NEW_TARGET_OFFSET,
                    );
                    b.ins().store(
                        mem_trusted,
                        prev_cobj,
                        vm_ptr,
                        VM_JIT_CLOSURE_OBJ_OFFSET,
                    );
                    emit_check_exc(&mut b, dres);
                    on_vm_mutating_call(&mut b);
                    let ret_is_obj = emit_is_tag(&mut b, dres, TAG_OBJ);
                    let final_res = b.ins().select(ret_is_obj, dres, inst_val);
                    b.ins().jump(done, &[final_res.into()]);

                    b.switch_to_block(slow);
                    let call = b.ins().call(
                        h.construct_fill_ic,
                        &[vm_ptr, cptr, callee, buf_ptr, argc_c, site_c],
                    );
                    let sres = b.inst_results(call)[0];
                    emit_check_exc(&mut b, sres);
                    on_vm_mutating_call(&mut b);
                    b.ins().jump(done, &[sres.into()]);

                    b.switch_to_block(done);
                    let res = b.block_params(done)[0];
                    b.def_var(reg_vars[ins.dst as usize], res);
                    invalidate_reg(&mut b, ins.dst);
                }
                Op::ConcatStr => {
                    let base_r = ins.a as usize;
                    let count = ins.b as usize;
                    let buf_ptr = b.ins().stack_addr(ptr_ty, scratch_slot, 0);
                    for i in 0..count {
                        let v = b.use_var(reg_vars[base_r + i]);
                        b.ins().store(mem_trusted, v, buf_ptr, (i * 8) as i32);
                    }
                    let cnt_c = b.ins().iconst(types::I32, count as i64);
                    let call = b.ins().call(h.concat_str, &[vm_ptr, buf_ptr, cnt_c]);
                    let res = b.inst_results(call)[0];
                    on_vm_mutating_call(&mut b);
                    b.def_var(reg_vars[ins.dst as usize], res);
                    invalidate_reg(&mut b, ins.dst);
                }
                Op::IterInit => {
                    let iterable = b.use_var(reg_vars[ins.a as usize]);
                    if ins.flags == 0 {
                        if let Some(&(arr_var, idx_var)) = stack_iter_vars.get(&ins.dst) {
                            let is_obj = emit_is_tag(&mut b, iterable, TAG_OBJ);
                            let cur_ep = b.ins().load(types::I64, mem_trusted, vm_ptr, 56);
                            let clean_ep = b.ins().load(
                                types::I64,
                                mem_trusted,
                                vm_ptr,
                                VM_ARRAY_ITER_CLEAN_EPOCH_OFFSET,
                            );
                            let ep_ok = b.ins().icmp(IntCC::Equal, cur_ep, clean_ep);
                            let has_sp = b.ins().uload8(
                                types::I32,
                                mem_trusted,
                                vm_ptr,
                                VM_HAS_SPARSE_ARRAYS_OFFSET,
                            );
                            let no_sp = b.ins().icmp_imm_s(IntCC::Equal, has_sp, 0);
                            let g0 = b.ins().band(is_obj, ep_ok);
                            let g1 = b.ins().band(g0, no_sp);
                            let chk_obj = b.create_block();
                            let fast_init = b.create_block();
                            let slow_init = b.create_block();
                            b.set_cold_block(slow_init);
                            let done_init = b.create_block();
                            b.ins().brif(g1, chk_obj, &[], slow_init, &[]);

                            b.switch_to_block(chk_obj);
                            let objs_ptr = b.use_var(objs_ptr_var);
                            let oid32 = b.ins().ireduce(types::I32, iterable);
                            let oid = b.ins().uextend(ptr_ty, oid32);
                            let o_off = b.ins().ishl_imm_u(oid, 6);
                            let o_addr = b.ins().iadd(objs_ptr, o_off);
                            let shape = b.ins().load(types::I32, mem_trusted, o_addr, 0);
                            let shape_ok = b.ins().icmp_imm_s(
                                IntCC::Equal,
                                shape,
                                vm.heap.array_root_shape as i64,
                            );
                            let kind = b.ins().uload8(types::I32, mem_trusted, o_addr, 4);
                            let kind_ok = b.ins().icmp_imm_s(
                                IntCC::Equal,
                                kind,
                                kodra_vm::ObjKind::Array as i64,
                            );
                            let flags = b.ins().uload8(types::I32, mem_trusted, o_addr, 5);
                            let bad_flags = b.ins().band_imm_u(
                                flags,
                                (FLAG_IS_ITERATOR | kodra_vm::FLAG_HAS_OWN_META) as i64,
                            );
                            let flags_ok = b.ins().icmp_imm_s(IntCC::Equal, bad_flags, 0);
                            let ok0 = b.ins().band(shape_ok, kind_ok);
                            let all_ok = b.ins().band(ok0, flags_ok);
                            b.ins().brif(all_ok, fast_init, &[], slow_init, &[]);

                            b.switch_to_block(fast_init);
                            b.def_var(arr_var, iterable);
                            b.def_var(idx_var, zero_i64);
                            b.def_var(reg_vars[ins.dst as usize], iterable);
                            b.ins().jump(done_init, &[]);

                            b.switch_to_block(slow_init);
                            b.def_var(arr_var, zero_i64);
                            b.def_var(idx_var, zero_i64);
                            let call = b.ins().call(h.iter_init, &[vm_ptr, iterable]);
                            let res = b.inst_results(call)[0];
                            emit_check_exc(&mut b, res);
                            on_vm_mutating_call(&mut b);
                            b.def_var(reg_vars[ins.dst as usize], res);
                            b.ins().jump(done_init, &[]);

                            b.switch_to_block(done_init);
                            invalidate_reg(&mut b, ins.dst);
                            continue;
                        }
                    }
                    let call = b.ins().call(h.iter_init, &[vm_ptr, iterable]);
                    let res = b.inst_results(call)[0];
                    emit_check_exc(&mut b, res);
                    on_vm_mutating_call(&mut b);
                    b.def_var(reg_vars[ins.dst as usize], res);
                    invalidate_reg(&mut b, ins.dst);
                }
                Op::IterNext => {
                    if ins.flags == 0 {
                        if let Some(&(arr_var, idx_var)) = stack_iter_vars.get(&ins.a) {
                            let arr_b = b.use_var(arr_var);
                            let is_fast = b.ins().icmp_imm_s(IntCC::NotEqual, arr_b, 0);
                            let fast_chk = b.create_block();
                            let mat_slow = b.create_block();
                            b.set_cold_block(mat_slow);
                            let slow_next = b.create_block();
                            b.set_cold_block(slow_next);
                            b.append_block_param(slow_next, types::I64);
                            let done_next = b.create_block();
                            b.append_block_param(done_next, types::I64);
                            b.append_block_param(done_next, types::I64);
                            let orig_iter = b.use_var(reg_vars[ins.a as usize]);
                            b.ins()
                                .brif(is_fast, fast_chk, &[], slow_next, &[orig_iter.into()]);

                            b.switch_to_block(fast_chk);
                            let cur_ep = b.ins().load(types::I64, mem_trusted, vm_ptr, 56);
                            let clean_ep = b.ins().load(
                                types::I64,
                                mem_trusted,
                                vm_ptr,
                                VM_ARRAY_ITER_CLEAN_EPOCH_OFFSET,
                            );
                            let ep_ok = b.ins().icmp(IntCC::Equal, cur_ep, clean_ep);
                            let has_sp = b.ins().uload8(
                                types::I32,
                                mem_trusted,
                                vm_ptr,
                                VM_HAS_SPARSE_ARRAYS_OFFSET,
                            );
                            let no_sp = b.ins().icmp_imm_s(IntCC::Equal, has_sp, 0);
                            let objs_ptr = b.use_var(objs_ptr_var);
                            let oid32 = b.ins().ireduce(types::I32, arr_b);
                            let oid = b.ins().uextend(ptr_ty, oid32);
                            let o_off = b.ins().ishl_imm_u(oid, 6);
                            let o_addr = b.ins().iadd(objs_ptr, o_off);
                            let flags = b.ins().uload8(types::I32, mem_trusted, o_addr, 5);
                            let meta_bits =
                                b.ins().band_imm_u(flags, kodra_vm::FLAG_HAS_OWN_META as i64);
                            let no_meta = b.ins().icmp_imm_s(IntCC::Equal, meta_bits, 0);
                            let g0 = b.ins().band(ep_ok, no_sp);
                            let fast_ok = b.ins().band(g0, no_meta);
                            let step_blk = b.create_block();
                            b.ins().brif(fast_ok, step_blk, &[], mat_slow, &[]);

                            b.switch_to_block(step_blk);
                            let aid32 = b.ins().load(types::I32, mem_trusted, o_addr, 8);
                            let aid = b.ins().uextend(ptr_ty, aid32);
                            let hdr_off = b.ins().ishl_imm_u(aid, 4);
                            let hdrs_ptr = b.ins().load(ptr_ty, mem_trusted, vm_ptr, 32);
                            let hdr_addr = b.ins().iadd(hdrs_ptr, hdr_off);
                            let arr_len = b.ins().load(ptr_ty, mem_trusted, hdr_addr, 8);
                            let idx_v = b.use_var(idx_var);
                            let idx_p = if ptr_ty == types::I64 {
                                idx_v
                            } else {
                                b.ins().ireduce(ptr_ty, idx_v)
                            };
                            let in_bounds = b.ins().icmp(IntCC::UnsignedLessThan, idx_p, arr_len);
                            let load_elem_blk = b.create_block();
                            let finish_blk = b.create_block();
                            b.ins().brif(in_bounds, load_elem_blk, &[], finish_blk, &[]);

                            b.switch_to_block(finish_blk);
                            b.def_var(arr_var, zero_i64);
                            b.def_var(idx_var, zero_i64);
                            let true_c = b.ins().iconst(types::I64, Value::TRUE.bits() as i64);
                            b.ins().jump(done_next, &[undef_c.into(), true_c.into()]);

                            b.switch_to_block(load_elem_blk);
                            let data_ptr = b.ins().load(ptr_ty, mem_trusted, hdr_addr, 0);
                            let elem_off = b.ins().ishl_imm_u(idx_p, 3);
                            let elem_addr = b.ins().iadd(data_ptr, elem_off);
                            let elem_val = b.ins().load(types::I64, mem_trusted, elem_addr, 0);
                            let is_hole = b.ins().icmp(IntCC::Equal, elem_val, empty_val_c);
                            let yield_blk = b.create_block();
                            b.ins().brif(is_hole, mat_slow, &[], yield_blk, &[]);

                            b.switch_to_block(yield_blk);
                            let next_idx = b.ins().iadd_imm_s(idx_v, 1);
                            b.def_var(idx_var, next_idx);
                            let false_c = b.ins().iconst(types::I64, Value::FALSE.bits() as i64);
                            b.ins().jump(done_next, &[elem_val.into(), false_c.into()]);

                            b.switch_to_block(mat_slow);
                            let idx_m = b.use_var(idx_var);
                            let mcall = b
                                .ins()
                                .call(h.materialize_array_iter, &[vm_ptr, arr_b, idx_m]);
                            let miter = b.inst_results(mcall)[0];
                            b.def_var(reg_vars[ins.a as usize], miter);
                            b.def_var(arr_var, zero_i64);
                            b.def_var(idx_var, zero_i64);
                            b.ins().jump(slow_next, &[miter.into()]);

                            b.switch_to_block(slow_next);
                            let iter_v = b.block_params(slow_next)[0];
                            let done_addr = b.ins().stack_addr(ptr_ty, iter_done_slot, 0);
                            let call = b.ins().call(h.iter_next, &[vm_ptr, iter_v, done_addr]);
                            let res = b.inst_results(call)[0];
                            emit_check_exc(&mut b, res);
                            on_vm_mutating_call(&mut b);
                            let done_v = b.ins().load(types::I64, mem_trusted, done_addr, 0);
                            b.ins().jump(done_next, &[res.into(), done_v.into()]);

                            b.switch_to_block(done_next);
                            let val_out = b.block_params(done_next)[0];
                            let done_out = b.block_params(done_next)[1];
                            b.def_var(reg_vars[ins.dst as usize], val_out);
                            b.def_var(reg_vars[ins.b as usize], done_out);
                            invalidate_reg(&mut b, ins.dst);
                            invalidate_reg(&mut b, ins.b);
                            continue;
                        }
                    }
                    let iter_v = b.use_var(reg_vars[ins.a as usize]);
                    let done_addr = b.ins().stack_addr(ptr_ty, iter_done_slot, 0);
                    let call = b.ins().call(h.iter_next, &[vm_ptr, iter_v, done_addr]);
                    let res = b.inst_results(call)[0];
                    emit_check_exc(&mut b, res);
                    on_vm_mutating_call(&mut b);
                    let done_v = b.ins().load(types::I64, mem_trusted, done_addr, 0);
                    b.def_var(reg_vars[ins.dst as usize], res);
                    b.def_var(reg_vars[ins.b as usize], done_v);
                    invalidate_reg(&mut b, ins.dst);
                    invalidate_reg(&mut b, ins.b);
                }
                Op::IterClose => {
                    if (ins.flags & 2) == 0 {
                        if let Some(&(arr_var, idx_var)) = stack_iter_vars.get(&ins.a) {
                            let done_v = b.use_var(reg_vars[ins.b as usize]);
                            let true_c = b.ins().iconst(types::I64, Value::TRUE.bits() as i64);
                            let already_done = b.ins().icmp(IntCC::Equal, done_v, true_c);
                            let chk_fast = b.create_block();
                            let done_close = b.create_block();
                            b.ins().brif(already_done, done_close, &[], chk_fast, &[]);

                            b.switch_to_block(chk_fast);
                            let arr_b = b.use_var(arr_var);
                            let is_fast = b.ins().icmp_imm_s(IntCC::NotEqual, arr_b, 0);
                            let fast_close_chk = b.create_block();
                            let slow_close = b.create_block();
                            b.set_cold_block(slow_close);
                            b.append_block_param(slow_close, types::I64);
                            let orig_iter = b.use_var(reg_vars[ins.a as usize]);
                            b.ins().brif(
                                is_fast,
                                fast_close_chk,
                                &[],
                                slow_close,
                                &[orig_iter.into()],
                            );

                            b.switch_to_block(fast_close_chk);
                            let mat_close = b.create_block();
                            b.set_cold_block(mat_close);
                            if iter_close_clean {
                                let cur_ep = b.ins().load(types::I64, mem_trusted, vm_ptr, 56);
                                let exp_ep = b
                                    .ins()
                                    .iconst(types::I64, expected_proto_epoch as i64);
                                let ep_ok = b.ins().icmp(IntCC::Equal, cur_ep, exp_ep);
                                b.ins().brif(ep_ok, done_close, &[], mat_close, &[]);
                            } else {
                                b.ins().jump(mat_close, &[]);
                            }

                            b.switch_to_block(mat_close);
                            let idx_m = b.use_var(idx_var);
                            let mcall = b
                                .ins()
                                .call(h.materialize_array_iter, &[vm_ptr, arr_b, idx_m]);
                            let miter = b.inst_results(mcall)[0];
                            b.def_var(reg_vars[ins.a as usize], miter);
                            b.ins().jump(slow_close, &[miter.into()]);

                            b.switch_to_block(slow_close);
                            let iter_v = b.block_params(slow_close)[0];
                            let fl_c = b.ins().iconst(types::I32, ins.flags as i64);
                            let call = b.ins().call(h.iter_close, &[vm_ptr, iter_v, done_v, fl_c]);
                            let status = b.inst_results(call)[0];
                            emit_check_exc(&mut b, status);
                            on_vm_mutating_call(&mut b);
                            b.ins().jump(done_close, &[]);

                            b.switch_to_block(done_close);
                            b.def_var(arr_var, zero_i64);
                            b.def_var(idx_var, zero_i64);
                            b.def_var(reg_vars[ins.b as usize], true_c);
                            invalidate_reg(&mut b, ins.b);
                            continue;
                        }
                    }
                    let iter_v = b.use_var(reg_vars[ins.a as usize]);
                    let done_v = b.use_var(reg_vars[ins.b as usize]);
                    let fl_c = b.ins().iconst(types::I32, ins.flags as i64);
                    let call = b.ins().call(h.iter_close, &[vm_ptr, iter_v, done_v, fl_c]);
                    let status = b.inst_results(call)[0];
                    emit_check_exc(&mut b, status);
                    on_vm_mutating_call(&mut b);
                    let true_c = b.ins().iconst(types::I64, Value::TRUE.bits() as i64);
                    b.def_var(reg_vars[ins.b as usize], true_c);
                    invalidate_reg(&mut b, ins.b);
                }
                Op::Return => {
                    let v = b.use_var(reg_vars[ins.a as usize]);
                    b.ins().return_(&[v]);
                    terminated = true;
                }
                Op::ReturnUndefined => {
                    let u = b.ins().iconst(types::I64, Value::UNDEFINED.bits() as i64);
                    b.ins().return_(&[u]);
                    terminated = true;
                }
                Op::Throw => {
                    let err_v = b.use_var(reg_vars[ins.a as usize]);
                    b.ins().call(h.throw, &[vm_ptr, err_v]);
                    b.ins().jump(exc_block, &[]);
                    terminated = true;
                }
                Op::PushHandler => {
                    if let (Some(hsp_var), Some(hslot)) = (handler_sp_var, handler_stack_slot) {
                        let hid = push_handler_id_by_pc[&pc];
                        let sp = b.use_var(hsp_var);
                        let can_push = b.ins().icmp_imm_s(
                            IntCC::SignedLessThan,
                            sp,
                            MAX_JIT_TRY_HANDLERS as i64,
                        );
                        let do_push = b.create_block();
                        let after_push = b.create_block();
                        b.ins().brif(can_push, do_push, &[], after_push, &[]);
                        b.switch_to_block(do_push);
                        let hbase = b.ins().stack_addr(ptr_ty, hslot, 0);
                        let sp_p = b.ins().uextend(ptr_ty, sp);
                        let sp_off = b.ins().ishl_imm_u(sp_p, 2);
                        let haddr = b.ins().iadd(hbase, sp_off);
                        let hid_c = b.ins().iconst(types::I32, hid as i64);
                        b.ins().store(mem_trusted, hid_c, haddr, 0);
                        let next_sp = b.ins().iadd_imm_s(sp, 1);
                        b.def_var(hsp_var, next_sp);
                        b.ins().jump(after_push, &[]);
                        b.switch_to_block(after_push);
                    }
                }
                Op::PopHandler => {
                    if let Some(hsp_var) = handler_sp_var {
                        let sp = b.use_var(hsp_var);
                        let gt0 = b.ins().icmp_imm_s(IntCC::SignedGreaterThan, sp, 0);
                        let sp_m1 = b.ins().iadd_imm_s(sp, -1);
                        let new_sp = b.ins().select(gt0, sp_m1, zero_i32);
                        b.def_var(hsp_var, new_sp);
                    }
                }
                Op::TypeofGlobal => {
                    let atom_c = b.ins().iconst(types::I32, ins.get_u32() as i64);
                    let call = b.ins().call(h.typeof_global, &[vm_ptr, atom_c]);
                    let res = b.inst_results(call)[0];
                    emit_check_exc(&mut b, res);
                    on_vm_mutating_call(&mut b);
                    b.def_var(reg_vars[ins.dst as usize], res);
                    invalidate_reg(&mut b, ins.dst);
                }
                Op::Pow => {
                    let av = b.use_var(reg_vars[ins.a as usize]);
                    let bv = b.use_var(reg_vars[ins.b as usize]);
                    let call = b.ins().call(h.pow, &[vm_ptr, av, bv]);
                    let res = b.inst_results(call)[0];
                    emit_check_exc(&mut b, res);
                    on_vm_mutating_call(&mut b);
                    b.def_var(reg_vars[ins.dst as usize], res);
                    invalidate_reg(&mut b, ins.dst);
                }
                Op::In => {
                    let kv = b.use_var(reg_vars[ins.a as usize]);
                    let ov = b.use_var(reg_vars[ins.b as usize]);
                    let call = b.ins().call(h.op_in, &[vm_ptr, kv, ov]);
                    let res = b.inst_results(call)[0];
                    emit_check_exc(&mut b, res);
                    on_vm_mutating_call(&mut b);
                    b.def_var(reg_vars[ins.dst as usize], res);
                    invalidate_reg(&mut b, ins.dst);
                }
                Op::Instanceof => {
                    let lv = b.use_var(reg_vars[ins.a as usize]);
                    let rv = b.use_var(reg_vars[ins.b as usize]);
                    let mut cell = Box::new(InstanceofIcCell::EMPTY);
                    let cell_ptr_u = (&mut *cell as *mut InstanceofIcCell) as usize;
                    instanceof_ic_cells.push(cell);
                    let cptr = b.ins().iconst(ptr_ty, cell_ptr_u as i64);

                    let slow = b.create_block();
                    b.set_cold_block(slow);
                    let done = b.create_block();
                    b.append_block_param(done, types::I64);

                    // Guard 1: `rhs == TAG_OBJ | cell.rhs_oid && vm.ic_valid_epoch == cell.epoch`
                    let cached_roid = b.ins().load(types::I32, mem_trusted, cptr, 4);
                    let cached_roid64 = b.ins().uextend(types::I64, cached_roid);
                    let tag_obj_c = b.ins().iconst(types::I64, TAG_OBJ as i64);
                    let exp_rhs = b.ins().bor(cached_roid64, tag_obj_c);
                    let rhs_ok = b.ins().icmp(IntCC::Equal, rv, exp_rhs);

                    let cur_ep = b
                        .ins()
                        .load(types::I64, mem_trusted, vm_ptr, VM_IC_VALID_EPOCH_OFFSET);
                    let cell_ep = b.ins().load(types::I64, mem_trusted, cptr, 16);
                    let ep_ok = b.ins().icmp(IntCC::Equal, cur_ep, cell_ep);
                    let rhs_ep_ok = b.ins().band(rhs_ok, ep_ok);
                    let chk_lhs = b.create_block();
                    b.ins().brif(rhs_ep_ok, chk_lhs, &[], slow, &[]);

                    // Guard 2: if `lhs` is not `TAG_OBJ` -> `FALSE` (default `OrdinaryHasInstance`)
                    b.switch_to_block(chk_lhs);
                    let lhs_is_obj = emit_is_tag(&mut b, lv, TAG_OBJ);
                    let false_c = b.ins().iconst(types::I64, Value::FALSE.bits() as i64);
                    let chk_lobj = b.create_block();
                    b.ins()
                        .brif(lhs_is_obj, chk_lobj, &[], done, &[false_c.into()]);

                    // Guard 3: `lhs_obj.kind != Proxy (16) && lhs_obj.shape == cell.lhs_shape`
                    b.switch_to_block(chk_lobj);
                    let objs_ptr = b.use_var(objs_ptr_var);
                    let loid32 = b.ins().ireduce(types::I32, lv);
                    let loid = b.ins().uextend(ptr_ty, loid32);
                    let loff = b.ins().ishl_imm_u(loid, 6);
                    let laddr = b.ins().iadd(objs_ptr, loff);
                    let lkind = b.ins().uload8(types::I32, mem_trusted, laddr, 4);
                    let not_proxy = b.ins().icmp_imm_s(
                        IntCC::NotEqual,
                        lkind,
                        kodra_vm::ObjKind::Proxy as i64,
                    );
                    let lshape = b.ins().load(types::I32, mem_trusted, laddr, 0);
                    let cshape = b.ins().load(types::I32, mem_trusted, cptr, 0);
                    let shape_ok = b.ins().icmp(IntCC::Equal, lshape, cshape);
                    let hit = b.ins().band(not_proxy, shape_ok);
                    let ret_hit = b.create_block();
                    b.ins().brif(hit, ret_hit, &[], slow, &[]);

                    b.switch_to_block(ret_hit);
                    let res32 = b.ins().load(types::I32, mem_trusted, cptr, 12);
                    let is_true = b.ins().icmp_imm_s(IntCC::NotEqual, res32, 0);
                    let true_c = b.ins().iconst(types::I64, Value::TRUE.bits() as i64);
                    let bool_val = b.ins().select(is_true, true_c, false_c);
                    b.ins().jump(done, &[bool_val.into()]);

                    b.switch_to_block(slow);
                    let call = b
                        .ins()
                        .call(h.instanceof_fill_ic, &[vm_ptr, cptr, lv, rv]);
                    let sres = b.inst_results(call)[0];
                    emit_check_exc(&mut b, sres);
                    on_vm_mutating_call(&mut b);
                    b.ins().jump(done, &[sres.into()]);

                    b.switch_to_block(done);
                    let res = b.block_params(done)[0];
                    b.def_var(reg_vars[ins.dst as usize], res);
                    invalidate_reg(&mut b, ins.dst);
                }
                Op::ArrayPush => {
                    let arr_v = b.use_var(reg_vars[ins.dst as usize]);
                    let val_v = b.use_var(reg_vars[ins.a as usize]);
                    let _ = b.ins().call(h.array_push, &[vm_ptr, arr_v, val_v]);
                    on_vm_mutating_call(&mut b);
                }
                Op::ArraySpread => {
                    let arr_v = b.use_var(reg_vars[ins.dst as usize]);
                    let src_v = b.use_var(reg_vars[ins.a as usize]);
                    let call = b.ins().call(h.array_spread, &[vm_ptr, arr_v, src_v]);
                    let res = b.inst_results(call)[0];
                    emit_check_exc(&mut b, res);
                    on_vm_mutating_call(&mut b);
                }
                Op::ObjectSpread => {
                    let dst_v = b.use_var(reg_vars[ins.dst as usize]);
                    let src_v = b.use_var(reg_vars[ins.a as usize]);
                    let call = b.ins().call(h.object_spread, &[vm_ptr, dst_v, src_v]);
                    let res = b.inst_results(call)[0];
                    emit_check_exc(&mut b, res);
                    on_vm_mutating_call(&mut b);
                }
                Op::DeleteProp => {
                    let obj_v = b.use_var(reg_vars[ins.a as usize]);
                    let ch_c = b.ins().iconst(types::I32, chunk_idx as i64);
                    let ic_c = b.ins().iconst(types::I32, ins.b as i64);
                    let call = b.ins().call(h.delete_prop, &[vm_ptr, obj_v, ch_c, ic_c]);
                    let res = b.inst_results(call)[0];
                    emit_check_exc(&mut b, res);
                    on_vm_mutating_call(&mut b);
                    b.def_var(reg_vars[ins.dst as usize], res);
                    invalidate_reg(&mut b, ins.dst);
                }
                Op::DeleteElem => {
                    let obj_v = b.use_var(reg_vars[ins.a as usize]);
                    let key_v = b.use_var(reg_vars[ins.b as usize]);
                    let strict_c = b.ins().iconst(types::I32, i64::from(chunk.is_strict));
                    let call = b
                        .ins()
                        .call(h.delete_elem, &[vm_ptr, obj_v, key_v, strict_c]);
                    let res = b.inst_results(call)[0];
                    emit_check_exc(&mut b, res);
                    on_vm_mutating_call(&mut b);
                    b.def_var(reg_vars[ins.dst as usize], res);
                    invalidate_reg(&mut b, ins.dst);
                }
                Op::CallSpread => {
                    let callee = b.use_var(reg_vars[ins.a as usize]);
                    let is_method = ins.flags != 0;
                    let recv = if is_method {
                        b.use_var(reg_vars[ins.dst as usize])
                    } else {
                        undef_c
                    };
                    let args_v = b.use_var(reg_vars[ins.b as usize]);
                    let is_method_c = b.ins().iconst(types::I32, i64::from(is_method));
                    let site_c = b.ins().iconst(
                        types::I64,
                        (((chunk_idx as u64) << 32) | (pc as u64)) as i64,
                    );
                    let call = b.ins().call(
                        h.call_spread,
                        &[vm_ptr, callee, recv, args_v, is_method_c, site_c],
                    );
                    let res = b.inst_results(call)[0];
                    emit_check_exc(&mut b, res);
                    on_vm_mutating_call(&mut b);
                    b.def_var(reg_vars[ins.dst as usize], res);
                    invalidate_reg(&mut b, ins.dst);
                }
                Op::ConstructSpread => {
                    let callee = b.use_var(reg_vars[ins.a as usize]);
                    let args_v = b.use_var(reg_vars[ins.b as usize]);
                    let fl_c = b.ins().iconst(types::I32, ins.flags as i64);
                    let call = b
                        .ins()
                        .call(h.construct_spread, &[vm_ptr, callee, args_v, fl_c]);
                    let res = b.inst_results(call)[0];
                    emit_check_exc(&mut b, res);
                    on_vm_mutating_call(&mut b);
                    b.def_var(reg_vars[ins.dst as usize], res);
                    invalidate_reg(&mut b, ins.dst);
                }
                Op::ForInKeys => {
                    let obj_v = b.use_var(reg_vars[ins.a as usize]);
                    let call = b.ins().call(h.for_in_keys, &[vm_ptr, obj_v]);
                    let res = b.inst_results(call)[0];
                    emit_check_exc(&mut b, res);
                    on_vm_mutating_call(&mut b);
                    b.def_var(reg_vars[ins.dst as usize], res);
                    invalidate_reg(&mut b, ins.dst);
                }
                Op::RequireObjectCoercible => {
                    if let Some(&sid) = sroa_plan.truthy_or_coercible_at.get(&pc) {
                        if let Some(fb_var) = sroa_fallback_vars[sid] {
                            let fb_v = b.use_var(fb_var);
                            let is_virt = b.ins().icmp(IntCC::Equal, fb_v, empty_val_c);
                            let chk_blk = b.create_block();
                            b.set_cold_block(chk_blk);
                            let ok_blk = b.create_block();
                            b.ins().brif(is_virt, ok_blk, &[], chk_blk, &[]);
                            b.switch_to_block(chk_blk);
                            let null_c = b.ins().iconst(types::I64, Value::NULL.bits() as i64);
                            let is_null = b.ins().icmp(IntCC::Equal, fb_v, null_c);
                            let is_undef = b.ins().icmp(IntCC::Equal, fb_v, undef_c);
                            let is_nullish = b.ins().bor(is_null, is_undef);
                            let throw_blk = b.create_block();
                            b.set_cold_block(throw_blk);
                            b.ins().brif(is_nullish, throw_blk, &[], ok_blk, &[]);
                            b.switch_to_block(throw_blk);
                            let _ = b.ins().call(h.require_object_coercible, &[vm_ptr, fb_v]);
                            b.ins().jump(exc_block, &[]);
                            b.switch_to_block(ok_blk);
                        }
                        continue;
                    }
                    let val_v = b.use_var(reg_vars[ins.a as usize]);
                    let null_c = b.ins().iconst(types::I64, Value::NULL.bits() as i64);
                    let is_null = b.ins().icmp(IntCC::Equal, val_v, null_c);
                    let is_undef = b.ins().icmp(IntCC::Equal, val_v, undef_c);
                    let is_nullish = b.ins().bor(is_null, is_undef);
                    let throw_blk = b.create_block();
                    b.set_cold_block(throw_blk);
                    let ok_blk = b.create_block();
                    b.ins().brif(is_nullish, throw_blk, &[], ok_blk, &[]);
                    b.switch_to_block(throw_blk);
                    let _ = b
                        .ins()
                        .call(h.require_object_coercible, &[vm_ptr, val_v]);
                    b.ins().jump(exc_block, &[]);
                    b.switch_to_block(ok_blk);
                }
                Op::CreateClass => {
                    let ctor_v = b.use_var(reg_vars[ins.a as usize]);
                    let has_super = ins.b != 0xFFFF;
                    let super_v = if has_super {
                        b.use_var(reg_vars[ins.b as usize])
                    } else {
                        undef_c
                    };
                    let has_super_c = b.ins().iconst(types::I32, i64::from(has_super));
                    let call = b
                        .ins()
                        .call(h.create_class, &[vm_ptr, ctor_v, super_v, has_super_c]);
                    let res = b.inst_results(call)[0];
                    emit_check_exc(&mut b, res);
                    on_vm_mutating_call(&mut b);
                    b.def_var(reg_vars[ins.dst as usize], res);
                    invalidate_reg(&mut b, ins.dst);
                }
                Op::DefineMethod => {
                    let target_v = b.use_var(reg_vars[ins.dst as usize]);
                    let fn_v = b.use_var(reg_vars[ins.a as usize]);
                    let ch_c = b.ins().iconst(types::I32, chunk_idx as i64);
                    let ic_c = b.ins().iconst(types::I32, ins.b as i64);
                    let fl_c = b.ins().iconst(types::I32, ins.flags as i64);
                    let call = b
                        .ins()
                        .call(h.define_method, &[vm_ptr, target_v, fn_v, ch_c, ic_c, fl_c]);
                    let res = b.inst_results(call)[0];
                    emit_check_exc(&mut b, res);
                    on_vm_mutating_call(&mut b);
                }
                Op::DefineComputedProp => {
                    let obj_v = b.use_var(reg_vars[ins.dst as usize]);
                    let key_v = b.use_var(reg_vars[ins.a as usize]);
                    let val_v = b.use_var(reg_vars[ins.b as usize]);
                    let fl_c = b.ins().iconst(types::I32, ins.flags as i64);
                    let call = b.ins().call(
                        h.define_computed_prop,
                        &[vm_ptr, obj_v, key_v, val_v, fl_c],
                    );
                    let res = b.inst_results(call)[0];
                    emit_check_exc(&mut b, res);
                    on_vm_mutating_call(&mut b);
                }
                _ => return None,
            }

            // Track intra-block constant & exact-type registers (never track captured locals!).
            if !terminated {
                let clear_bb_const = |r: usize,
                                      ci32: &mut [Option<i32>],
                                      cf64: &mut [Option<f64>],
                                      cbool: &mut [Option<bool>],
                                      cprim: &mut [Option<u64>],
                                      cstr: &mut [Option<u32>],
                                      ki32: &mut [bool],
                                      kf64: &mut [bool]| {
                    ci32[r] = None;
                    cf64[r] = None;
                    cbool[r] = None;
                    cprim[r] = None;
                    cstr[r] = None;
                    ki32[r] = false;
                    kf64[r] = false;
                };
                match ins.op {
                    Op::LoadInt => {
                        let d = ins.dst as usize;
                        clear_bb_const(
                            d,
                            &mut bb_const_i32,
                            &mut bb_const_f64,
                            &mut bb_const_bool,
                            &mut bb_const_prim,
                            &mut bb_const_str_ci,
                            &mut bb_known_i32,
                            &mut bb_known_f64,
                        );
                        if !captured_locals[d] {
                            bb_const_i32[d] = Some(ins.get_i32());
                            bb_known_i32[d] = true;
                        }
                    }
                    Op::LoadBool => {
                        let d = ins.dst as usize;
                        clear_bb_const(
                            d,
                            &mut bb_const_i32,
                            &mut bb_const_f64,
                            &mut bb_const_bool,
                            &mut bb_const_prim,
                            &mut bb_const_str_ci,
                            &mut bb_known_i32,
                            &mut bb_known_f64,
                        );
                        if !captured_locals[d] {
                            let bv = ins.flags != 0;
                            bb_const_bool[d] = Some(bv);
                            bb_const_prim[d] = Some(Value::from_bool(bv).bits());
                        }
                    }
                    Op::LoadUndefined => {
                        let d = ins.dst as usize;
                        clear_bb_const(
                            d,
                            &mut bb_const_i32,
                            &mut bb_const_f64,
                            &mut bb_const_bool,
                            &mut bb_const_prim,
                            &mut bb_const_str_ci,
                            &mut bb_known_i32,
                            &mut bb_known_f64,
                        );
                        if !captured_locals[d] {
                            bb_const_prim[d] = Some(Value::UNDEFINED.bits());
                        }
                    }
                    Op::LoadNull => {
                        let d = ins.dst as usize;
                        clear_bb_const(
                            d,
                            &mut bb_const_i32,
                            &mut bb_const_f64,
                            &mut bb_const_bool,
                            &mut bb_const_prim,
                            &mut bb_const_str_ci,
                            &mut bb_known_i32,
                            &mut bb_known_f64,
                        );
                        if !captured_locals[d] {
                            bb_const_prim[d] = Some(Value::NULL.bits());
                        }
                    }
                    Op::LoadConst => {
                        let d = ins.dst as usize;
                        clear_bb_const(
                            d,
                            &mut bb_const_i32,
                            &mut bb_const_f64,
                            &mut bb_const_bool,
                            &mut bb_const_prim,
                            &mut bb_const_str_ci,
                            &mut bb_known_i32,
                            &mut bb_known_f64,
                        );
                        if !captured_locals[d] {
                            let ci = ins.get_u32();
                            match &chunk.consts[ci as usize] {
                                kodra_bytecode::Constant::Float(f) => {
                                    bb_const_f64[d] = Some(*f);
                                    bb_known_f64[d] = true;
                                }
                                kodra_bytecode::Constant::Str(_) => {
                                    if str_const_vars.contains_key(&ci) {
                                        bb_const_str_ci[d] = Some(ci);
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    Op::Move => {
                        let d = ins.dst as usize;
                        let s = ins.a as usize;
                        if !captured_locals[d] {
                            bb_const_i32[d] = bb_const_i32[s];
                            bb_const_f64[d] = bb_const_f64[s];
                            bb_const_bool[d] = bb_const_bool[s];
                            bb_const_prim[d] = bb_const_prim[s];
                            bb_const_str_ci[d] = bb_const_str_ci[s];
                            bb_known_i32[d] = bb_known_i32[s];
                            bb_known_f64[d] = bb_known_f64[s];
                        } else {
                            clear_bb_const(
                                d,
                                &mut bb_const_i32,
                                &mut bb_const_f64,
                                &mut bb_const_bool,
                                &mut bb_const_prim,
                                &mut bb_const_str_ci,
                                &mut bb_known_i32,
                                &mut bb_known_f64,
                            );
                        }
                    }
                    Op::BitAnd | Op::BitOr | Op::BitXor | Op::Shl | Op::Shr | Op::BitNot => {
                        let d = ins.dst as usize;
                        clear_bb_const(
                            d,
                            &mut bb_const_i32,
                            &mut bb_const_f64,
                            &mut bb_const_bool,
                            &mut bb_const_prim,
                            &mut bb_const_str_ci,
                            &mut bb_known_i32,
                            &mut bb_known_f64,
                        );
                        if !captured_locals[d] {
                            bb_known_i32[d] = true;
                        }
                    }
                    Op::Ushr => {
                        let d = ins.dst as usize;
                        clear_bb_const(
                            d,
                            &mut bb_const_i32,
                            &mut bb_const_f64,
                            &mut bb_const_bool,
                            &mut bb_const_prim,
                            &mut bb_const_str_ci,
                            &mut bb_known_i32,
                            &mut bb_known_f64,
                        );
                        if !captured_locals[d] && bitwise_only_regs[d] {
                            bb_known_i32[d] = true;
                        }
                    }
                    Op::Add => {
                        let d = ins.dst as usize;
                        let out_f64 = bb_known_f64[ins.a as usize] && bb_known_f64[ins.b as usize];
                        let out_i32 = bb_known_i32[ins.a as usize]
                            && bb_known_i32[ins.b as usize]
                            && bitwise_only_regs[d];
                        clear_bb_const(
                            d,
                            &mut bb_const_i32,
                            &mut bb_const_f64,
                            &mut bb_const_bool,
                            &mut bb_const_prim,
                            &mut bb_const_str_ci,
                            &mut bb_known_i32,
                            &mut bb_known_f64,
                        );
                        if !captured_locals[d] {
                            bb_known_f64[d] = out_f64;
                            bb_known_i32[d] = out_i32;
                        }
                    }
                    Op::Sub | Op::Mul => {
                        let d = ins.dst as usize;
                        let has_f = bb_known_f64[ins.a as usize]
                            || bb_known_f64[ins.b as usize]
                            || bb_const_f64[ins.a as usize].is_some_and(|f| !f.is_nan())
                            || bb_const_f64[ins.b as usize].is_some_and(|f| !f.is_nan());
                        let out_i32 = ins.op == Op::Sub
                            && bb_known_i32[ins.a as usize]
                            && bb_known_i32[ins.b as usize]
                            && bitwise_only_regs[d];
                        clear_bb_const(
                            d,
                            &mut bb_const_i32,
                            &mut bb_const_f64,
                            &mut bb_const_bool,
                            &mut bb_const_prim,
                            &mut bb_const_str_ci,
                            &mut bb_known_i32,
                            &mut bb_known_f64,
                        );
                        if !captured_locals[d] {
                            bb_known_f64[d] = has_f;
                            bb_known_i32[d] = out_i32;
                        }
                    }
                    Op::AddIntImm => {
                        let d = ins.dst as usize;
                        let out_i32 = bb_known_i32[ins.a as usize] && bitwise_only_regs[d];
                        clear_bb_const(
                            d,
                            &mut bb_const_i32,
                            &mut bb_const_f64,
                            &mut bb_const_bool,
                            &mut bb_const_prim,
                            &mut bb_const_str_ci,
                            &mut bb_known_i32,
                            &mut bb_known_f64,
                        );
                        if !captured_locals[d] {
                            bb_known_i32[d] = out_i32;
                        }
                    }
                    _ => {
                        cap_write_buf.clear();
                        collect_instr_written_regs(ins, &mut cap_write_buf);
                        for &r in &cap_write_buf {
                            if (r as usize) < max_regs {
                                clear_bb_const(
                                    r as usize,
                                    &mut bb_const_i32,
                                    &mut bb_const_f64,
                                    &mut bb_const_bool,
                                    &mut bb_const_prim,
                                    &mut bb_const_str_ci,
                                    &mut bb_known_i32,
                                    &mut bb_known_f64,
                                );
                            }
                        }
                    }
                }

                // Step 4A post-write sync: mirror writes to captured local registers directly into
                // their `UpvalueState::Closed(val)` heap cells (zero Rust call!).
                if let Some(cslot) = uv_cells_slot {
                    cap_write_buf.clear();
                    collect_instr_written_regs(ins, &mut cap_write_buf);
                    let cptr = b.ins().stack_addr(ptr_ty, cslot, 0);
                    for &r in &cap_write_buf {
                        let ru = r as usize;
                        if ru < max_regs && captured_locals[ru] {
                            let uv_id =
                                b.ins().load(types::I32, mem_trusted, cptr, (ru * 4) as i32);
                            let has_cell = b.ins().icmp_imm_s(IntCC::NotEqual, uv_id, -1);
                            let store_uv = b.create_block();
                            let after_uv = b.create_block();
                            b.ins().brif(has_cell, store_uv, &[], after_uv, &[]);
                            b.switch_to_block(store_uv);
                            let cur_v = b.use_var(reg_vars[ru]);
                            let uvp = b.use_var(upvalues_ptr_var.unwrap());
                            let uv_id_p = b.ins().uextend(ptr_ty, uv_id);
                            let uv_off = b.ins().ishl_imm_u(uv_id_p, 4);
                            let uv_addr = b.ins().iadd(uvp, uv_off);
                            b.ins().store(mem_trusted, cur_v, uv_addr, 8);
                            b.ins().jump(after_uv, &[]);
                            b.switch_to_block(after_uv);
                        }
                    }
                }
            }
        }
        if !terminated {
            let u = b.ins().iconst(types::I64, Value::UNDEFINED.bits() as i64);
            b.ins().return_(&[u]);
        }

        b.seal_all_blocks();
        b.finalize(target_config);
    }

    module.define_function(target_func_id, ctx).ok()?;
    module.clear_context(ctx);
    Some(())
}

/// Collects every bytecode register read by `ins` (used for Step 4A captured-local cell sync).
fn collect_instr_read_regs(ins: kodra_bytecode::Instr, out: &mut Vec<u16>) {
    match ins.op {
        Op::Move
        | Op::AddIntImm
        | Op::Neg
        | Op::ToNumber
        | Op::Not
        | Op::BitNot
        | Op::Typeof
        | Op::GetLength
        | Op::GetProp
        | Op::DeleteProp
        | Op::ForInKeys
        | Op::RequireObjectCoercible
        | Op::Throw
        | Op::Return
        | Op::SetUpvalue
        | Op::IterInit
        | Op::IterNext => {
            out.push(ins.a);
        }
        Op::Add
        | Op::Sub
        | Op::Mul
        | Op::Div
        | Op::Mod
        | Op::Pow
        | Op::BitAnd
        | Op::BitOr
        | Op::BitXor
        | Op::Shl
        | Op::Shr
        | Op::Ushr
        | Op::Eq
        | Op::Neq
        | Op::StrictEq
        | Op::StrictNeq
        | Op::Lt
        | Op::Lte
        | Op::Gt
        | Op::Gte
        | Op::In
        | Op::Instanceof
        | Op::GetElem
        | Op::DeleteElem
        | Op::ConstructSpread
        | Op::IterClose => {
            out.push(ins.a);
            if ins.b != ins.a {
                out.push(ins.b);
            }
        }
        Op::SetProp
        | Op::DefineProp
        | Op::ArrayPush
        | Op::ArraySpread
        | Op::ObjectSpread
        | Op::DefineMethod
        | Op::LtJumpFalse
        | Op::LteJumpFalse
        | Op::GtJumpFalse
        | Op::GteJumpFalse
        | Op::StrictEqJumpFalse
        | Op::StrictNeqJumpFalse => {
            out.push(ins.dst);
            if ins.a != ins.dst {
                out.push(ins.a);
            }
        }
        Op::SetElem | Op::DefineComputedProp => {
            out.push(ins.dst);
            if ins.a != ins.dst {
                out.push(ins.a);
            }
            if ins.b != ins.dst && ins.b != ins.a {
                out.push(ins.b);
            }
        }
        Op::CallSpread => {
            out.push(ins.a);
            if ins.b != ins.a {
                out.push(ins.b);
            }
            if ins.flags != 0 && ins.dst != ins.a && ins.dst != ins.b {
                out.push(ins.dst);
            }
        }
        Op::CreateClass => {
            out.push(ins.a);
            if ins.b != 0xFFFF && ins.b != ins.a {
                out.push(ins.b);
            }
        }
        Op::SetGlobal
        | Op::DefineGlobal
        | Op::Inc
        | Op::Dec
        | Op::JumpIfFalse
        | Op::JumpIfTrue
        | Op::JumpIfNullish
        | Op::JumpIfNotNullish => {
            out.push(ins.dst);
        }
        Op::Call | Op::Construct => {
            out.push(ins.a);
            for i in 0..ins.flags as u16 {
                let r = ins.b + i;
                if !out.contains(&r) {
                    out.push(r);
                }
            }
        }
        Op::CallThis => {
            out.push(ins.a);
            if !out.contains(&ins.b) {
                out.push(ins.b);
            }
            for i in 0..ins.flags as u16 {
                let r = ins.b + 1 + i;
                if !out.contains(&r) {
                    out.push(r);
                }
            }
        }
        Op::NewObjectLiteral => {
            for i in 0..ins.flags as u16 {
                out.push(ins.b + i);
            }
        }
        Op::NewArray | Op::ConcatStr => {
            for i in 0..ins.b {
                out.push(ins.a + i);
            }
        }
        Op::LoadUndefined
        | Op::LoadNull
        | Op::LoadBool
        | Op::LoadInt
        | Op::LoadConst
        | Op::LoadThis
        | Op::GetGlobal
        | Op::TypeofGlobal
        | Op::GetUpvalue
        | Op::NewObject
        | Op::CreateClosure
        | Op::CloseUpvalues
        | Op::PushHandler
        | Op::PopHandler
        | Op::Jump
        | Op::ReturnUndefined => {}
        _ => {}
    }
}

/// Collects every bytecode register written by `ins`.
fn collect_instr_written_regs(ins: kodra_bytecode::Instr, out: &mut Vec<u16>) {
    match ins.op {
        Op::IterNext => {
            out.push(ins.dst);
            if ins.b != ins.dst {
                out.push(ins.b);
            }
        }
        Op::IterClose => {
            out.push(ins.b);
        }
        Op::SetGlobal
        | Op::DefineGlobal
        | Op::SetProp
        | Op::DefineProp
        | Op::DefineMethod
        | Op::DefineComputedProp
        | Op::SetElem
        | Op::ArrayPush
        | Op::ArraySpread
        | Op::ObjectSpread
        | Op::RequireObjectCoercible
        | Op::PushHandler
        | Op::PopHandler
        | Op::Throw
        | Op::EndFinally
        | Op::Jump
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
        | Op::SetUpvalue
        | Op::CloseUpvalues
        | Op::Return
        | Op::ReturnUndefined => {}
        _ => {
            out.push(ins.dst);
        }
    }
}

/// Conservative backward register liveness (`live_in[pc]` bitset over `0..chunk.max_regs`).
/// Guarantees that every register possibly read along ANY path starting at `pc` has its bit set,
/// so JIT GC-safepoint spills only touch live registers (zero dead-register pressure and zero
/// retention of dead garbage across mark-sweep GC).
fn compute_live_in_regs(chunk: &Chunk) -> Vec<Vec<u64>> {
    let n = chunk.code.len();
    let max_regs = chunk.max_regs as usize;
    let words = max_regs.div_ceil(64);
    if n == 0 || words == 0 {
        return vec![Vec::new(); n];
    }
    let mut use_sets = vec![vec![0u64; words]; n];
    let mut def_sets = vec![vec![0u64; words]; n];
    let mut rbuf = Vec::with_capacity(8);
    let mut wbuf = Vec::with_capacity(4);
    for (pc, &ins) in chunk.code.iter().enumerate() {
        rbuf.clear();
        wbuf.clear();
        collect_instr_read_regs(ins, &mut rbuf);
        collect_instr_written_regs(ins, &mut wbuf);
        for &r in &rbuf {
            let ru = r as usize;
            if ru < max_regs {
                use_sets[pc][ru / 64] |= 1u64 << (ru % 64);
            }
        }
        for &r in &wbuf {
            let ru = r as usize;
            if ru < max_regs {
                def_sets[pc][ru / 64] |= 1u64 << (ru % 64);
            }
        }
    }
    let mut live_in = vec![vec![0u64; words]; n];
    let mut changed = true;
    while changed {
        changed = false;
        for pc in (0..n).rev() {
            let ins = chunk.code[pc];
            let mut succs = [usize::MAX; 2];
            let mut nsucc = 0usize;
            match ins.op {
                Op::Return | Op::ReturnUndefined | Op::Throw => {}
                Op::Jump => {
                    let t = ins.get_u32() as usize;
                    if t < n {
                        succs[0] = t;
                        nsucc = 1;
                    }
                }
                Op::JumpIfFalse
                | Op::JumpIfTrue
                | Op::JumpIfNullish
                | Op::JumpIfNotNullish => {
                    let t = ins.get_u32() as usize;
                    if t < n {
                        succs[nsucc] = t;
                        nsucc += 1;
                    }
                    if pc + 1 < n {
                        succs[nsucc] = pc + 1;
                        nsucc += 1;
                    }
                }
                Op::LtJumpFalse
                | Op::LteJumpFalse
                | Op::GtJumpFalse
                | Op::GteJumpFalse
                | Op::StrictEqJumpFalse
                | Op::StrictNeqJumpFalse => {
                    let t = ins.b as usize;
                    if t < n {
                        succs[nsucc] = t;
                        nsucc += 1;
                    }
                    if pc + 1 < n {
                        succs[nsucc] = pc + 1;
                        nsucc += 1;
                    }
                }
                _ => {
                    if pc + 1 < n {
                        succs[0] = pc + 1;
                        nsucc = 1;
                    }
                }
            }
            for w in 0..words {
                let mut out_w = 0u64;
                for &s in &succs[..nsucc] {
                    out_w |= live_in[s][w];
                }
                let new_in = use_sets[pc][w] | (out_w & !def_sets[pc][w]);
                if new_in != live_in[pc][w] {
                    live_in[pc][w] = new_in;
                    changed = true;
                }
            }
        }
    }
    live_in
}

/// Emits the entry guard checking all unpacked parameters are `i32` (and if `self_global` is
/// `Some`, that `vm.global_slots[self_atom] == self_bits`) before invoking `i32_kernel`.
#[allow(clippy::too_many_arguments)]
fn emit_i32_kernel_guard(
    b: &mut FunctionBuilder,
    ptr_ty: types::Type,
    mem_trusted: MemFlagsData,
    vm_ptr: ClVal,
    params: &[ClVal],
    self_global_guard: Option<(u32, u64)>,
    pass_blk: Block,
    fail_blk: Block,
) {
    if !params.is_empty() {
        let tag_c = b.ins().iconst(types::I64, TAG_INT as i64);
        let mut acc = b.ins().bxor(params[0], tag_c);
        for &p in &params[1..] {
            let xp = b.ins().bxor(p, tag_c);
            acc = b.ins().bor(acc, xp);
        }
        let shifted = b.ins().ushr_imm_u(acc, 48);
        let all_int = b.ins().icmp_imm_s(IntCC::Equal, shifted, 0);
        if self_global_guard.is_some() {
            let chk_g = b.create_block();
            b.ins().brif(all_int, chk_g, &[], fail_blk, &[]);
            b.switch_to_block(chk_g);
        } else {
            b.ins().brif(all_int, pass_blk, &[], fail_blk, &[]);
            return;
        }
    }

    if let Some((self_atom, self_bits)) = self_global_guard {
        let g_len = b.ins().load(ptr_ty, mem_trusted, vm_ptr, 40);
        let idx_c = b.ins().iconst(ptr_ty, self_atom as i64);
        let in_bounds = b.ins().icmp(IntCC::UnsignedLessThan, idx_c, g_len);
        let chk_val = b.create_block();
        b.ins().brif(in_bounds, chk_val, &[], fail_blk, &[]);

        b.switch_to_block(chk_val);
        let g_ptr = b.ins().load(ptr_ty, mem_trusted, vm_ptr, 24);
        let g_val = b
            .ins()
            .load(types::I64, mem_trusted, g_ptr, (self_atom as i32) * 8);
        let self_c = b.ins().iconst(types::I64, self_bits as i64);
        let matches = b.ins().icmp(IntCC::Equal, g_val, self_c);
        b.ins().brif(matches, pass_blk, &[], fail_blk, &[]);
    } else {
        b.ins().jump(pass_blk, &[]);
    }
}

/// Compiles the exported `JitFn` wrapper when `fast_self` (and optionally `i32_kernel`) is used.
#[allow(clippy::too_many_arguments)]
fn compile_fast_self_wrapper(
    module: &mut JITModule,
    builder_ctx: &mut FunctionBuilderContext,
    ctx: &mut cranelift_codegen::Context,
    wrapper_id: FuncId,
    fast_self_id: FuncId,
    throw_stack_overflow_id: FuncId,
    check_interrupt_id: FuncId,
    i32_kernel: Option<I32KernelInfo>,
    self_global: (u32, u64),
    param_count: usize,
    self_max_depth: usize,
    fast_self_has_this: bool,
) -> Option<()> {
    let target_config = module.target_config();
    let ptr_ty = target_config.pointer_type();
    let mem_trusted = MemFlagsData::trusted();

    let mut sig = module.make_signature();
    sig.params.push(AbiParam::new(ptr_ty));
    sig.params.push(AbiParam::new(types::I64));
    sig.params.push(AbiParam::new(ptr_ty));
    sig.params.push(AbiParam::new(types::I32));
    sig.returns.push(AbiParam::new(types::I64));

    module.clear_context(ctx);
    ctx.func.signature = sig;

    let fast_self_fref = module.declare_func_in_func(fast_self_id, &mut ctx.func);
    let i32_fref = i32_kernel.map(|info| {
        (
            module.declare_func_in_func(info.func_id, &mut ctx.func),
            info,
        )
    });
    let f_throw_stk = i32_kernel
        .filter(|info| info.is_recursive)
        .map(|_| module.declare_func_in_func(throw_stack_overflow_id, &mut ctx.func));
    let f_check_int = i32_kernel
        .filter(|info| info.is_recursive)
        .map(|_| module.declare_func_in_func(check_interrupt_id, &mut ctx.func));

    {
        let mut b = FunctionBuilder::new(&mut ctx.func, builder_ctx);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);

        let vm_ptr = b.block_params(entry)[0];
        let this_val = b.block_params(entry)[1];
        let args_ptr = b.block_params(entry)[2];
        let argc_val = b.block_params(entry)[3];
        let undef_c = b.ins().iconst(types::I64, Value::UNDEFINED.bits() as i64);

        let mut unpacked = Vec::with_capacity(param_count);
        for i in 0..param_count {
            let idx_c = b.ins().iconst(types::I32, i as i64);
            let has_arg = b.ins().icmp(IntCC::UnsignedLessThan, idx_c, argc_val);
            let load_blk = b.create_block();
            let next_blk = b.create_block();
            b.append_block_param(next_blk, types::I64);
            b.ins().brif(has_arg, load_blk, &[], next_blk, &[undef_c.into()]);
            b.switch_to_block(load_blk);
            let val = b.ins().load(types::I64, mem_trusted, args_ptr, (i * 8) as i32);
            b.ins().jump(next_blk, &[val.into()]);
            b.switch_to_block(next_blk);
            unpacked.push(b.block_params(next_blk)[0]);
        }

        let fallback_blk = b.create_block();
        if let Some((k_fref, kinfo)) = i32_fref {
            let run_k_blk = b.create_block();
            let exc_ret_blk = b.create_block();
            b.set_cold_block(exc_ret_blk);
            emit_i32_kernel_guard(
                &mut b,
                ptr_ty,
                mem_trusted,
                vm_ptr,
                &unpacked,
                if kinfo.uses_self_global {
                    Some(self_global)
                } else {
                    None
                },
                run_k_blk,
                fallback_blk,
            );
            b.switch_to_block(exc_ret_blk);
            let exc_bits = b.ins().iconst(types::I64, JIT_EXCEPTION_BITS as i64);
            b.ins().return_(&[exc_bits]);

            b.switch_to_block(run_k_blk);
            if kinfo.is_recursive {
                // When sandbox budget watch is active, route recursive pure_i32 into `fast_self`
                // (which carries `vm_ptr` for inline timeout/fuel accounting) while unrestricted
                // calls stay in the zero-spill pure_i32 kernel!
                let iwp =
                    b.ins()
                        .load(ptr_ty, mem_trusted, vm_ptr, VM_INTERRUPT_WORD_PTR_OFFSET);
                let w = b
                    .ins()
                    .load(types::I32, pic::mem_interrupt_volatile(), iwp, 0);
                let nz = b.ins().icmp_imm_s(IntCC::NotEqual, w, 0);
                let proceed_k = b.create_block();
                b.ins().brif(nz, fallback_blk, &[], proceed_k, &[]);
                b.switch_to_block(proceed_k);
            }
            let mut i32_args = Vec::with_capacity(param_count + 1);
            if !kinfo.is_recursive {
                i32_args.push(vm_ptr);
            }
            for &pv in &unpacked {
                i32_args.push(b.ins().ireduce(types::I32, pv));
            }
            if kinfo.is_recursive {
                let cur_depth = b.ins().load(ptr_ty, mem_trusted, vm_ptr, VM_JIT_DEPTH_OFFSET);
                let max_d_const = b.ins().iconst(ptr_ty, kinfo.max_depth as i64);
                let vm_max_d = b.ins().load(
                    ptr_ty,
                    mem_trusted,
                    vm_ptr,
                    VM_EFFECTIVE_MAX_CALL_DEPTH_OFFSET,
                );
                let max_d = b.ins().umin(max_d_const, vm_max_d);
                let has_room = b.ins().icmp(IntCC::UnsignedLessThan, cur_depth, max_d);
                let diff = b.ins().isub(max_d, cur_depth);
                let zero_ptr = b.ins().iconst(ptr_ty, 0);
                let rem_ptr = b.ins().select(has_room, diff, zero_ptr);
                let rem64 = if ptr_ty == types::I64 {
                    rem_ptr
                } else {
                    b.ins().uextend(types::I64, rem_ptr)
                };
                i32_args.push(rem64);
            }
            let kcall = b.ins().call(k_fref, &i32_args);
            let kres = b.inst_results(kcall)[0];
            let is_bail = b.ins().icmp_imm_s(IntCC::SignedLessThan, kres, 0);
            let ok_ret = b.create_block();
            let bail_chk = b.create_block();
            b.set_cold_block(bail_chk);
            b.ins().brif(is_bail, bail_chk, &[], ok_ret, &[]);

            b.switch_to_block(bail_chk);
            let is_int = b.ins().icmp_imm_s(IntCC::Equal, kres, -3);
            if kinfo.is_recursive {
                let int_chk_blk = b.create_block();
                b.set_cold_block(int_chk_blk);
                let non_int_blk = b.create_block();
                let stk_ovf_blk = b.create_block();
                b.ins().brif(is_int, int_chk_blk, &[], non_int_blk, &[]);

                b.switch_to_block(int_chk_blk);
                let zero_t = b.ins().iconst(types::I64, 0);
                let icall = b.ins().call(f_check_int.unwrap(), &[vm_ptr, zero_t]);
                let istop = b.inst_results(icall)[0];
                let is_term = b.ins().icmp_imm_s(IntCC::NotEqual, istop, 0);
                b.ins().brif(is_term, exc_ret_blk, &[], fallback_blk, &[]);

                b.switch_to_block(non_int_blk);
                let is_stk = b.ins().icmp_imm_s(IntCC::Equal, kres, -2);
                b.ins().brif(is_stk, stk_ovf_blk, &[], fallback_blk, &[]);

                b.switch_to_block(stk_ovf_blk);
                let ovf_call = b.ins().call(f_throw_stk.unwrap(), &[vm_ptr]);
                let ovf_ret = b.inst_results(ovf_call)[0];
                b.ins().return_(&[ovf_ret]);
            } else {
                b.ins().brif(is_int, exc_ret_blk, &[], fallback_blk, &[]);
            }
            b.switch_to_block(ok_ret);
            let payload = if kinfo.is_recursive {
                let lo32 = b.ins().ireduce(types::I32, kres);
                b.ins().uextend(types::I64, lo32)
            } else {
                kres
            };
            let tag_c = b.ins().iconst(types::I64, TAG_INT as i64);
            let boxed = b.ins().bor(payload, tag_c);
            b.ins().return_(&[boxed]);
        } else {
            b.ins().jump(fallback_blk, &[]);
        }

        b.switch_to_block(fallback_blk);
        let cur_depth = b.ins().load(ptr_ty, mem_trusted, vm_ptr, VM_JIT_DEPTH_OFFSET);
        let max_d_const = b.ins().iconst(ptr_ty, self_max_depth as i64);
        let vm_max_d = b.ins().load(
            ptr_ty,
            mem_trusted,
            vm_ptr,
            VM_EFFECTIVE_MAX_CALL_DEPTH_OFFSET,
        );
        let max_d = b.ins().umin(max_d_const, vm_max_d);
        let has_room = b.ins().icmp(IntCC::UnsignedLessThan, cur_depth, max_d);
        let diff = b.ins().isub(max_d, cur_depth);
        let zero_p = b.ins().iconst(ptr_ty, 0);
        let rem_p = b.ins().select(has_room, diff, zero_p);
        let rem32 = b.ins().ireduce(types::I32, rem_p);
        let mut call_args = Vec::with_capacity(3 + param_count);
        call_args.push(vm_ptr);
        if fast_self_has_this {
            call_args.push(this_val);
        }
        call_args.extend_from_slice(&unpacked);
        call_args.push(rem32);
        let call = b.ins().call(fast_self_fref, &call_args);
        let res = b.inst_results(call)[0];
        b.ins().return_(&[res]);

        b.seal_all_blocks();
        b.finalize(target_config);
    }

    module.define_function(wrapper_id, ctx).ok()?;
    module.clear_context(ctx);
    Some(())
}

/// Plan for a pure multi-field object comparator `JitCmp2Fn(vm, a, b) -> I64`:
/// `if (a.k0 !== b.k0) return a.k0 - b.k0; ... return a.kn - b.kn;` (ascending or descending).
struct PureObjCmp2Step {
    slot0: u16,
    slot1: u16,
    descending: bool,
}

struct PureObjCmp2Plan {
    shape0: u32,
    shape1: u32,
    steps: Vec<PureObjCmp2Step>,
}

fn analyze_pure_obj_cmp2(vm: &Vm, chunk: &Chunk) -> Option<PureObjCmp2Plan> {
    if chunk.param_count != 2
        || !chunk.upvalues.is_empty()
        || chunk.has_rest_param
        || chunk.uses_arguments
        || chunk.is_async
        || chunk.is_generator
        || chunk.code.len() < 4
        || chunk.code.len() > 64
    {
        return None;
    }
    let prop_ics = intrinsics::synthesize_cold_prop_ics(vm, chunk);
    let code = &chunk.code;
    let mut shape0: Option<u32> = None;
    let mut shape1: Option<u32> = None;
    let mut steps: Vec<PureObjCmp2Step> = Vec::new();
    let mut pc = 0usize;

    let check_param_gp = |ins: kodra_bytecode::Instr| -> Option<(u16, u32, u16, kodra_ast::Atom)> {
        if ins.op != Op::GetProp || ins.a > 1 {
            return None;
        }
        let ic = prop_ics.get(ins.b as usize)?;
        if ic.state != 1
            || (ic.slot as usize) >= INLINE_SLOTS
            || pic::has_accessor_on_shape_chain(vm, ic.shape_id, ic.atom)
        {
            return None;
        }
        Some((ins.a, ic.shape_id, ic.slot, ic.atom))
    };

    // Match 0..=7 prefix tie-breaker blocks:
    //   GetProp r2, a/b, .k
    //   GetProp r3, b/a, .k
    //   StrictNeqJumpFalse r2, r3 -> pc + 7
    //   GetProp r4, a/b, .k
    //   GetProp r5, b/a, .k
    //   Sub r6, r4, r5
    //   Return r6
    while pc + 7 < code.len() && steps.len() < 7 {
        if code[pc + 2].op != Op::StrictNeqJumpFalse {
            break;
        }
        let (p0, s0, sl0, atom0) = check_param_gp(code[pc])?;
        let (p1, s1, sl1, atom1) = check_param_gp(code[pc + 1])?;
        if p1 != 1 - p0 || atom1 != atom0 {
            return None;
        }
        let br = code[pc + 2];
        let g0_dst = code[pc].dst;
        let g1_dst = code[pc + 1].dst;
        if g0_dst <= 1 || g1_dst <= 1 || g0_dst == g1_dst {
            return None;
        }
        let cmp_ok = (br.dst == g0_dst && br.a == g1_dst) || (br.dst == g1_dst && br.a == g0_dst);
        if !cmp_ok || br.b as usize != pc + 7 {
            return None;
        }
        let (p2, s2, sl2, atom2) = check_param_gp(code[pc + 3])?;
        let (p3, s3, sl3, atom3) = check_param_gp(code[pc + 4])?;
        if p3 != 1 - p2 || atom2 != atom0 || atom3 != atom0 {
            return None;
        }
        let g2_dst = code[pc + 3].dst;
        let g3_dst = code[pc + 4].dst;
        if g2_dst <= 1 || g3_dst <= 1 || g2_dst == g3_dst {
            return None;
        }
        let sub = code[pc + 5];
        let ret = code[pc + 6];
        if sub.op != Op::Sub
            || sub.a != g2_dst
            || sub.b != g3_dst
            || ret.op != Op::Return
            || ret.a != sub.dst
        {
            return None;
        }
        let (sa, sla) = if p0 == 0 { (s0, sl0) } else { (s1, sl1) };
        let (sb, slb) = if p0 == 0 { (s1, sl1) } else { (s0, sl0) };
        let (sa2, sla2) = if p2 == 0 { (s2, sl2) } else { (s3, sl3) };
        let (sb2, slb2) = if p2 == 0 { (s3, sl3) } else { (s2, sl2) };
        if sa != sa2 || sb != sb2 || sla != sla2 || slb != slb2 {
            return None;
        }
        if *shape0.get_or_insert(sa) != sa || *shape1.get_or_insert(sb) != sb {
            return None;
        }
        steps.push(PureObjCmp2Step {
            slot0: sla,
            slot1: slb,
            descending: p2 == 1,
        });
        pc += 7;
    }

    // Match final 4-op subtraction return:
    //   GetProp r2, a/b, .last
    //   GetProp r3, b/a, .last
    //   Sub r4, r2, r3
    //   Return r4
    //   [optional ReturnUndefined]
    if pc + 4 > code.len() {
        return None;
    }
    let tail_ok = pc + 4 == code.len()
        || (pc + 5 == code.len() && code[pc + 4].op == Op::ReturnUndefined);
    if !tail_ok {
        return None;
    }
    let (p2, s2, sl2, _) = check_param_gp(code[pc])?;
    let (p3, s3, sl3, _) = check_param_gp(code[pc + 1])?;
    if p3 != 1 - p2 {
        return None;
    }
    let g2_dst = code[pc].dst;
    let g3_dst = code[pc + 1].dst;
    if g2_dst <= 1 || g3_dst <= 1 || g2_dst == g3_dst {
        return None;
    }
    let sub = code[pc + 2];
    let ret = code[pc + 3];
    if sub.op != Op::Sub
        || sub.a != g2_dst
        || sub.b != g3_dst
        || ret.op != Op::Return
        || ret.a != sub.dst
    {
        return None;
    }
    let (sa, sla) = if p2 == 0 { (s2, sl2) } else { (s3, sl3) };
    let (sb, slb) = if p2 == 0 { (s3, sl3) } else { (s2, sl2) };
    if *shape0.get_or_insert(sa) != sa || *shape1.get_or_insert(sb) != sb {
        return None;
    }
    steps.push(PureObjCmp2Step {
        slot0: sla,
        slot1: slb,
        descending: p2 == 1,
    });

    Some(PureObjCmp2Plan {
        shape0: shape0?,
        shape1: shape1?,
        steps,
    })
}

/// Compiles a zero-spill, zero-reload leaf `JitCmp2Fn(vm, a, b) -> I64` for multi-field
/// object comparators (`cmpRecord`), with full IEEE-754 `f64` fallback and exact `deopt_interp`
/// on shape/type mismatch.
fn compile_pure_obj_cmp2(
    module: &mut JITModule,
    builder_ctx: &mut FunctionBuilderContext,
    ctx: &mut cranelift_codegen::Context,
    helpers: HelperIds,
    direct_id: FuncId,
    chunk_idx: usize,
    plan: &PureObjCmp2Plan,
) -> Option<()> {
    let target_config = module.target_config();
    let ptr_ty = target_config.pointer_type();
    let mem_trusted = MemFlagsData::trusted();
    let mem_plain = MemFlagsData::new();

    let mut sig = module.make_signature();
    sig.params.push(AbiParam::new(ptr_ty));
    sig.params.push(AbiParam::new(types::I64));
    sig.params.push(AbiParam::new(types::I64));
    sig.returns.push(AbiParam::new(types::I64));

    module.clear_context(ctx);
    ctx.func.signature = sig;
    let deopt2_fref = module.declare_func_in_func(helpers.deopt_interp2, &mut ctx.func);

    {
        let mut b = FunctionBuilder::new(&mut ctx.func, builder_ctx);

        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        let deopt_blk = b.create_block();
        b.set_cold_block(deopt_blk);
        let mut step_blks = Vec::with_capacity(plan.steps.len());
        for _ in 0..plan.steps.len() {
            step_blks.push(b.create_block());
        }

        b.switch_to_block(entry);
        let vm_ptr = b.block_params(entry)[0];
        let a_val = b.block_params(entry)[1];
        let b_val = b.block_params(entry)[2];

        let tag_obj_c = b.ins().iconst(types::I64, TAG_OBJ as i64);
        let tag_int_c = b.ins().iconst(types::I64, TAG_INT as i64);
        let tag_prim_c = b.ins().iconst(types::I64, TAG_PRIM as i64);
        let canon_nan_c = b
            .ins()
            .iconst(types::I64, kodra_vm::value::CANONICAL_NAN as i64);

        // 1. Check both arguments are TAG_OBJ
        let xa = b.ins().bxor(a_val, tag_obj_c);
        let xb = b.ins().bxor(b_val, tag_obj_c);
        let xab = b.ins().bor(xa, xb);
        let xsh = b.ins().ushr_imm_u(xab, 48);
        let both_obj = b.ins().icmp_imm_s(IntCC::Equal, xsh, 0);
        let chk_shapes = b.create_block();
        b.ins().brif(both_obj, chk_shapes, &[], deopt_blk, &[]);

        // 2. Compute `addr0`/`addr1` and check shapes ONCE
        b.switch_to_block(chk_shapes);
        let objs_ptr = b.ins().load(ptr_ty, mem_trusted, vm_ptr, 0);
        let id0 = b.ins().ireduce(types::I32, a_val);
        let id0_p = b.ins().uextend(ptr_ty, id0);
        let off0 = b.ins().ishl_imm_u(id0_p, 6);
        let addr0 = b.ins().iadd(objs_ptr, off0);
        let sh0 = b.ins().load(types::I32, mem_trusted, addr0, 0);

        let id1 = b.ins().ireduce(types::I32, b_val);
        let id1_p = b.ins().uextend(ptr_ty, id1);
        let off1 = b.ins().ishl_imm_u(id1_p, 6);
        let addr1 = b.ins().iadd(objs_ptr, off1);
        let sh1 = b.ins().load(types::I32, mem_trusted, addr1, 0);

        let both_sh = if plan.shape0 == plan.shape1 {
            let s_c = b.ins().iconst(types::I32, plan.shape0 as i64);
            let d0 = b.ins().bxor(sh0, s_c);
            let d1 = b.ins().bxor(sh1, s_c);
            let dd = b.ins().bor(d0, d1);
            b.ins().icmp_imm_s(IntCC::Equal, dd, 0)
        } else {
            let m0 = b.ins().icmp_imm_s(IntCC::Equal, sh0, plan.shape0 as i64);
            let m1 = b.ins().icmp_imm_s(IntCC::Equal, sh1, plan.shape1 as i64);
            b.ins().band(m0, m1)
        };

        b.ins().brif(both_sh, step_blks[0], &[], deopt_blk, &[]);

        // Helper: unbox known-number (`TAG_INT` or `f64`) to `f64`
        let emit_unbox_num = |b: &mut FunctionBuilder, v: ClVal| -> ClVal {
            let is_i = b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, v, tag_int_c);
            let i_blk = b.create_block();
            let f_blk = b.create_block();
            let m_blk = b.create_block();
            b.append_block_param(m_blk, types::F64);
            b.ins().brif(is_i, i_blk, &[], f_blk, &[]);
            b.switch_to_block(i_blk);
            let iv = b.ins().ireduce(types::I32, v);
            let fv = b.ins().fcvt_from_sint(types::F64, iv);
            b.ins().jump(m_blk, &[fv.into()]);
            b.switch_to_block(f_blk);
            let fv2 = b.ins().bitcast(types::F64, mem_plain, v);
            b.ins().jump(m_blk, &[fv2.into()]);
            b.switch_to_block(m_blk);
            b.block_params(m_blk)[0]
        };

        // 3. Emit each comparison step (zero duplicate loads, zero redundant tag checks!)
        for (idx, step) in plan.steps.iter().enumerate() {
            let is_last = idx + 1 == plan.steps.len();
            b.switch_to_block(step_blks[idx]);
            let va = b.ins().load(
                types::I64,
                mem_trusted,
                addr0,
                16 + (step.slot0 as i32) * 8,
            );
            let vb = b.ins().load(
                types::I64,
                mem_trusted,
                addr1,
                16 + (step.slot1 as i32) * 8,
            );
            let xi0 = b.ins().bxor(va, tag_int_c);
            let xi1 = b.ins().bxor(vb, tag_int_c);
            let xi = b.ins().bor(xi0, xi1);
            let xish = b.ins().ushr_imm_u(xi, 48);
            let both_int = b.ins().icmp_imm_s(IntCC::Equal, xish, 0);

            let int_blk = b.create_block();
            let f64_blk = b.create_block();
            b.set_cold_block(f64_blk);
            b.ins().brif(both_int, int_blk, &[], f64_blk, &[]);

            b.switch_to_block(int_blk);
            if !is_last {
                let eq = b.ins().icmp(IntCC::Equal, va, vb);
                let sub_blk = b.create_block();
                b.ins().brif(eq, step_blks[idx + 1], &[], sub_blk, &[]);
                b.switch_to_block(sub_blk);
            }
            let ia = b.ins().ireduce(types::I32, va);
            let ib = b.ins().ireduce(types::I32, vb);
            let (diff, ovf) = if step.descending {
                b.ins().ssub_overflow(ib, ia)
            } else {
                b.ins().ssub_overflow(ia, ib)
            };
            let ovf_blk = b.create_block();
            b.set_cold_block(ovf_blk);
            let ret_int_blk = b.create_block();
            b.ins().brif(ovf, ovf_blk, &[], ret_int_blk, &[]);

            b.switch_to_block(ret_int_blk);
            let ext = b.ins().uextend(types::I64, diff);
            let boxed = b.ins().bor(ext, tag_int_c);
            b.ins().return_(&[boxed]);

            b.switch_to_block(ovf_blk);
            let fa_o = b.ins().fcvt_from_sint(types::F64, ia);
            let fb_o = b.ins().fcvt_from_sint(types::F64, ib);
            let df_o = if step.descending {
                b.ins().fsub(fb_o, fa_o)
            } else {
                b.ins().fsub(fa_o, fb_o)
            };
            let bits_o = b.ins().bitcast(types::I64, mem_plain, df_o);
            b.ins().return_(&[bits_o]);

            b.switch_to_block(f64_blk);
            let na = b.ins().icmp(IntCC::UnsignedLessThan, va, tag_prim_c);
            let nb = b.ins().icmp(IntCC::UnsignedLessThan, vb, tag_prim_c);
            let both_num = b.ins().band(na, nb);
            let f64_run = b.create_block();
            b.set_cold_block(f64_run);
            b.ins().brif(both_num, f64_run, &[], deopt_blk, &[]);

            b.switch_to_block(f64_run);
            let fa = emit_unbox_num(&mut b, va);
            let fb = emit_unbox_num(&mut b, vb);
            if !is_last {
                let feq = b.ins().fcmp(FloatCC::Equal, fa, fb);
                let fsub_blk = b.create_block();
                b.set_cold_block(fsub_blk);
                b.ins().brif(feq, step_blks[idx + 1], &[], fsub_blk, &[]);
                b.switch_to_block(fsub_blk);
            }
            let df = if step.descending {
                b.ins().fsub(fb, fa)
            } else {
                b.ins().fsub(fa, fb)
            };
            let is_nan = b.ins().fcmp(FloatCC::NotEqual, df, df);
            let raw = b.ins().bitcast(types::I64, mem_plain, df);
            let fbits = b.ins().select(is_nan, canon_nan_c, raw);
            b.ins().return_(&[fbits]);
        }

        // 4. Cold deopt to exact interpreter on shape/type mismatch (ZERO stack slots!)
        b.switch_to_block(deopt_blk);
        let cidx_c = b.ins().iconst(types::I32, chunk_idx as i64);
        let dcall = b.ins().call(deopt2_fref, &[vm_ptr, cidx_c, a_val, b_val]);
        let dres = b.inst_results(dcall)[0];
        b.ins().return_(&[dres]);

        b.seal_all_blocks();
        b.finalize(target_config);
    }

    module.define_function(direct_id, ctx).ok()?;
    module.clear_context(ctx);
    Some(())
}

/// Compiles a thin exported `JitFn(vm, this, args_ptr, argc) -> i64` wrapper around a direct
/// register-passed `JitFn1(vm, arg0)` (`n_reg_args == 1`) or `JitCmp2Fn(vm, arg0, arg1)`
/// (`n_reg_args == 2`).
fn compile_direct_reg_wrapper(
    module: &mut JITModule,
    builder_ctx: &mut FunctionBuilderContext,
    ctx: &mut cranelift_codegen::Context,
    wrapper_id: FuncId,
    direct_id: FuncId,
    n_reg_args: usize,
) -> Option<()> {
    let target_config = module.target_config();
    let ptr_ty = target_config.pointer_type();
    let mem_trusted = MemFlagsData::trusted();

    let mut sig = module.make_signature();
    sig.params.push(AbiParam::new(ptr_ty));
    sig.params.push(AbiParam::new(types::I64));
    sig.params.push(AbiParam::new(ptr_ty));
    sig.params.push(AbiParam::new(types::I32));
    sig.returns.push(AbiParam::new(types::I64));

    module.clear_context(ctx);
    ctx.func.signature = sig;
    let direct_fref = module.declare_func_in_func(direct_id, &mut ctx.func);

    {
        let mut b = FunctionBuilder::new(&mut ctx.func, builder_ctx);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);

        let vm_ptr = b.block_params(entry)[0];
        let args_ptr = b.block_params(entry)[2];
        let argc_val = b.block_params(entry)[3];
        let undef_c = b.ins().iconst(types::I64, Value::UNDEFINED.bits() as i64);

        let mut call_args = Vec::with_capacity(1 + n_reg_args);
        call_args.push(vm_ptr);
        for i in 0..n_reg_args {
            let idx_c = b.ins().iconst(types::I32, i as i64);
            let has_arg = b.ins().icmp(IntCC::UnsignedLessThan, idx_c, argc_val);
            let load_blk = b.create_block();
            let next_blk = b.create_block();
            b.append_block_param(next_blk, types::I64);
            b.ins()
                .brif(has_arg, load_blk, &[], next_blk, &[undef_c.into()]);
            b.switch_to_block(load_blk);
            let val = b
                .ins()
                .load(types::I64, mem_trusted, args_ptr, (i * 8) as i32);
            b.ins().jump(next_blk, &[val.into()]);
            b.switch_to_block(next_blk);
            call_args.push(b.block_params(next_blk)[0]);
        }

        let call = b.ins().call(direct_fref, &call_args);
        let res = b.inst_results(call)[0];
        b.ins().return_(&[res]);

        b.seal_all_blocks();
        b.finalize(target_config);
    }

    module.define_function(wrapper_id, ctx).ok()?;
    module.clear_context(ctx);
    Some(())
}

/// Compiles a thin register-passed `JitFn1(vm, arg0)` or `JitCmp2Fn(vm, arg0, arg1)` adapter
/// into an already-compiled `FastSelf(vm, p0[, p1], rem_depth)` function (`!has_this`).
fn compile_fast_self_reg_entry(
    module: &mut JITModule,
    builder_ctx: &mut FunctionBuilderContext,
    ctx: &mut cranelift_codegen::Context,
    entry_id: FuncId,
    fast_self_id: FuncId,
    param_count: usize,
    n_reg_args: usize,
    self_max_depth: usize,
) -> Option<()> {
    let target_config = module.target_config();
    let ptr_ty = target_config.pointer_type();
    let mem_trusted = MemFlagsData::trusted();

    let mut sig = module.make_signature();
    sig.params.push(AbiParam::new(ptr_ty));
    for _ in 0..n_reg_args {
        sig.params.push(AbiParam::new(types::I64));
    }
    sig.returns.push(AbiParam::new(types::I64));

    module.clear_context(ctx);
    ctx.func.signature = sig;
    let fast_self_fref = module.declare_func_in_func(fast_self_id, &mut ctx.func);

    {
        let mut b = FunctionBuilder::new(&mut ctx.func, builder_ctx);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);

        let vm_ptr = b.block_params(entry)[0];
        let cur_depth = b
            .ins()
            .load(ptr_ty, mem_trusted, vm_ptr, VM_JIT_DEPTH_OFFSET);
        let max_d_const = b.ins().iconst(ptr_ty, self_max_depth as i64);
        let vm_max_d = b.ins().load(
            ptr_ty,
            mem_trusted,
            vm_ptr,
            VM_EFFECTIVE_MAX_CALL_DEPTH_OFFSET,
        );
        let max_d = b.ins().umin(max_d_const, vm_max_d);
        let has_room = b.ins().icmp(IntCC::UnsignedLessThan, cur_depth, max_d);
        let diff = b.ins().isub(max_d, cur_depth);
        let zero_p = b.ins().iconst(ptr_ty, 0);
        let rem_p = b.ins().select(has_room, diff, zero_p);
        let rem32 = b.ins().ireduce(types::I32, rem_p);

        let mut call_args = Vec::with_capacity(2 + param_count);
        call_args.push(vm_ptr);
        for i in 0..param_count {
            call_args.push(b.block_params(entry)[1 + i]);
        }
        call_args.push(rem32);
        let call = b.ins().call(fast_self_fref, &call_args);
        let res = b.inst_results(call)[0];
        b.ins().return_(&[res]);

        b.seal_all_blocks();
        b.finalize(target_config);
    }

    module.define_function(entry_id, ctx).ok()?;
    module.clear_context(ctx);
    Some(())
}

/// Lazy wrapper around [`CraneliftJit`] that defers Cranelift module initialization until the
/// very first hot chunk requests compilation — eliminating JIT startup overhead for short scripts!
#[derive(Default)]
pub struct LazyCraneliftJit {
    baseline: kodra_baseline::BaselineJit,
    inner: Option<CraneliftJit>,
    failed: Option<String>,
    deferred_once: FxHashSet<usize>,
}

impl LazyCraneliftJit {
    pub fn new() -> Self {
        Self::default()
    }

    fn ensure_init(&mut self) -> Result<&mut CraneliftJit, String> {
        if let Some(ref msg) = self.failed {
            return Err(msg.clone());
        }
        if self.inner.is_none() {
            match CraneliftJit::new() {
                Ok(jit) => self.inner = Some(jit),
                Err(e) => {
                    self.failed = Some(e.clone());
                    return Err(e);
                }
            }
        }
        Ok(self.inner.as_mut().unwrap())
    }
}

impl JitBackend for LazyCraneliftJit {
    fn compile_chunk(&mut self, vm: &Vm, chunk_idx: usize) -> Option<JitFn> {
        self.ensure_init().ok()?.compile_chunk(vm, chunk_idx)
    }

    fn compile_chunk_detailed(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
        match self.ensure_init() {
            Ok(jit) => jit.compile_chunk_detailed(vm, chunk_idx),
            Err(e) => JitCompileOutcome::Failed(e),
        }
    }

    fn supports_baseline(&self) -> bool {
        self.baseline.is_supported()
    }

    fn compile_chunk_baseline(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
        // Small tight compute loops that already qualify for an unboxed Tier-2 kernel
        // (`PureI32`, `SpecLoop`, `TaI32`) skip Tier-1 Baseline so their first compiled call
        // executes directly at full unboxed speed instead of running an entire loop pass in Tier-1.
        if let Some(chunk) = vm.program.chunks.get(chunk_idx) {
            if chunk.code.len() <= 80 && jittable_reason(vm, chunk).is_ok() {
                let has_backedge = chunk.code.iter().enumerate().any(|(pc, ins)| match ins.op {
                    Op::Jump
                    | Op::JumpIfFalse
                    | Op::JumpIfTrue
                    | Op::JumpIfNullish
                    | Op::JumpIfNotNullish => (ins.get_u32() as usize) <= pc,
                    Op::LtJumpFalse
                    | Op::LteJumpFalse
                    | Op::GtJumpFalse
                    | Op::GteJumpFalse
                    | Op::StrictEqJumpFalse
                    | Op::StrictNeqJumpFalse => (ins.b as usize) <= pc,
                    _ => false,
                });
                if has_backedge {
                    let self_global = detect_self_global(vm, chunk, chunk_idx);
                    let bitwise_only_regs = compute_bitwise_only_regs(chunk);
                    if analyze_pure_i32(chunk, self_global).is_some()
                        || analyze_spec_loop_kernel(vm, chunk, chunk_idx).is_some()
                        || typed_array::analyze_ta_i32_kernel(vm, chunk, &bitwise_only_regs)
                            .is_some()
                    {
                        return JitCompileOutcome::Ineligible("prefer_tier2_kernel");
                    }
                }
            }
        }
        self.baseline.compile_chunk(vm, chunk_idx)
    }

    fn compile_chunk_opt(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
        let Some(chunk) = vm.program.chunks.get(chunk_idx) else {
            return JitCompileOutcome::Ineligible("chunk_oob");
        };
        if let Err(reason) = jittable_reason(vm, chunk) {
            return JitCompileOutcome::Ineligible(reason);
        }
        // Second-stage steady-state promotion for chunks deferred once on their first trigger:
        // compile directly with `force_opt = true` (`opt_level = "speed"` + Ion)!
        if self.deferred_once.contains(&chunk_idx) {
            return match self.ensure_init() {
                Ok(jit) => jit.compile_chunk_detailed_with_force_opt(vm, chunk_idx, true),
                Err(e) => JitCompileOutcome::Failed(e),
            };
        }
        if vm.jit_tiers.get(chunk_idx) == Some(&kodra_vm::JIT_TIER_BASELINE) {
            let has_backedge = chunk.code.iter().enumerate().any(|(pc, ins)| match ins.op {
                Op::Jump
                | Op::JumpIfFalse
                | Op::JumpIfTrue
                | Op::JumpIfNullish
                | Op::JumpIfNotNullish => (ins.get_u32() as usize) <= pc,
                Op::LtJumpFalse
                | Op::LteJumpFalse
                | Op::GtJumpFalse
                | Op::GteJumpFalse
                | Op::StrictEqJumpFalse
                | Op::StrictNeqJumpFalse => (ins.b as usize) <= pc,
                _ => false,
            });
            if !has_backedge && chunk.type_hints.is_none() {
                let self_global = detect_self_global(vm, chunk, chunk_idx);
                let (use_opt, use_single_pass) =
                    CraneliftJit::select_boxed_tier(vm, chunk, self_global.is_some());
                if !use_opt && use_single_pass {
                    let bitwise_only_regs = compute_bitwise_only_regs(chunk);
                    let has_feedback_inline = chunk.code.len() <= 140
                        && inline_method::has_actionable_call_feedback_inline(vm, chunk_idx);
                    let has_real_upgrade = analyze_pure_i32(chunk, self_global).is_some()
                        || analyze_spec_loop_kernel(vm, chunk, chunk_idx).is_some()
                        || typed_array::analyze_ta_i32_kernel(vm, chunk, &bitwise_only_regs)
                            .is_some()
                        || (chunk.param_count == 2 && analyze_pure_obj_cmp2(vm, chunk).is_some())
                        || has_feedback_inline
                        || escape::has_sroa_candidate(vm, chunk);
                    if !has_real_upgrade {
                        if chunk.code.len() > 96 {
                            self.deferred_once.insert(chunk_idx);
                            return JitCompileOutcome::Ineligible("defer_tier2");
                        }
                        return JitCompileOutcome::Ineligible("stay_baseline");
                    }
                }
            }
        }
        self.compile_chunk_detailed(vm, chunk_idx)
    }

    fn take_last_fast_entries(&mut self) -> (Option<kodra_vm::JitFn1>, Option<kodra_vm::JitCmp2Fn>) {
        match self.inner.as_mut() {
            Some(jit) => jit.take_last_fast_entries(),
            None => (None, None),
        }
    }

    fn compile_chunk_osr(
        &mut self,
        vm: &Vm,
        chunk_idx: usize,
        osr_pc: usize,
    ) -> Option<kodra_vm::JitOsrFn> {
        self.ensure_init().ok()?.compile_chunk_osr(vm, chunk_idx, osr_pc)
    }
}

impl JitBackend for CraneliftJit {
    fn compile_chunk(&mut self, vm: &Vm, chunk_idx: usize) -> Option<JitFn> {
        match self.compile_chunk_detailed(vm, chunk_idx) {
            JitCompileOutcome::Compiled { func, .. } => Some(func),
            _ => None,
        }
    }

    fn compile_chunk_detailed(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
        self.compile_chunk_detailed_with_force_opt(vm, chunk_idx, false)
    }

    fn take_last_fast_entries(&mut self) -> (Option<kodra_vm::JitFn1>, Option<kodra_vm::JitCmp2Fn>) {
        (self.last_fn1.take(), self.last_cmp2.take())
    }

    fn compile_chunk_osr(
        &mut self,
        vm: &Vm,
        chunk_idx: usize,
        osr_pc: usize,
    ) -> Option<kodra_vm::JitOsrFn> {
        self.compile_chunk_osr_inner(vm, chunk_idx, osr_pc)
    }
}

impl CraneliftJit {
    pub fn compile_chunk_detailed_with_force_opt(
        &mut self,
        vm: &Vm,
        chunk_idx: usize,
        extra_force_opt: bool,
    ) -> JitCompileOutcome {
        self.last_fn1 = None;
        self.last_cmp2 = None;
        let chunk = &vm.program.chunks[chunk_idx];
        if let Err(reason) = jittable_reason(vm, chunk) {
            return JitCompileOutcome::Ineligible(reason);
        }
        match self.compile_chunk_inner(vm, chunk_idx, extra_force_opt) {
            Some((func, tier)) => JitCompileOutcome::Compiled { func, tier },
            None => JitCompileOutcome::Failed("cranelift_compile_failed".to_owned()),
        }
    }

    fn select_boxed_tier(
        vm: &Vm,
        chunk: &Chunk,
        force_opt: bool,
    ) -> (bool /*use_opt*/, bool /*use_single_pass*/) {
        let has_sync_iter = chunk
            .code
            .iter()
            .any(|ins| matches!(ins.op, Op::IterInit | Op::IterNext) && ins.flags == 0);
        let has_heavy_runtime_ops = chunk.code.iter().any(|ins| {
            matches!(
                ins.op,
                Op::CreateClass
                    | Op::DefineMethod
                    | Op::ForInKeys
                    | Op::PushHandler
                    | Op::ObjectSpread
                    | Op::ArraySpread
                    | Op::CallSpread
                    | Op::ConstructSpread
            ) || (matches!(ins.op, Op::IterInit | Op::IterNext) && ins.flags != 0)
        });
        let has_ta_or_dv_global = chunk.code.iter().any(|ins| {
            ins.op == Op::GetGlobal
                && matches!(
                    vm.interner.resolve(kodra_ast::Atom(ins.get_u32())),
                    "Map"
                        | "Set"
                        | "WeakMap"
                        | "WeakSet"
                        | "DataView"
                        | "Int8Array"
                        | "Uint8Array"
                        | "Int16Array"
                        | "Uint16Array"
                        | "Int32Array"
                        | "Uint32Array"
                        | "Float32Array"
                        | "Float64Array"
                )
        });
        let has_fast_collection_ic = chunk.prop_ics.iter().any(|ic| {
            ic.state == 3
                && pic::resolve_proto_prop_for_shape(vm, ic.shape_id, ic.atom)
                    .and_then(|(po, sl, fv)| {
                        (po == ic.proto_obj && sl == ic.slot)
                            .then(|| intrinsics::classify_builtin(vm, fv))
                            .flatten()
                    })
                    .is_some_and(|kb| {
                        matches!(
                            kb,
                            intrinsics::KnownBuiltin::DataViewGet(_)
                                | intrinsics::KnownBuiltin::DataViewSet(_)
                                | intrinsics::KnownBuiltin::MapGet
                                | intrinsics::KnownBuiltin::MapSet
                                | intrinsics::KnownBuiltin::MapHas
                                | intrinsics::KnownBuiltin::SetHas
                                | intrinsics::KnownBuiltin::SetAdd
                                | intrinsics::KnownBuiltin::WeakMapGet
                                | intrinsics::KnownBuiltin::WeakMapSet
                                | intrinsics::KnownBuiltin::WeakMapHas
                        )
                    })
        });
        let has_fast_scanner_ic = chunk.prop_ics.iter().any(|ic| {
            ic.state == 3
                && pic::resolve_proto_prop_for_shape(vm, ic.shape_id, ic.atom)
                    .and_then(|(po, sl, fv)| {
                        (po == ic.proto_obj && sl == ic.slot)
                            .then(|| intrinsics::classify_builtin(vm, fv))
                            .flatten()
                    })
                    .is_some_and(|kb| {
                        matches!(
                            kb,
                            intrinsics::KnownBuiltin::StrCharCodeAt
                                | intrinsics::KnownBuiltin::StrSlice
                                | intrinsics::KnownBuiltin::ArrPush
                                | intrinsics::KnownBuiltin::ArrPop
                                | intrinsics::KnownBuiltin::RegExpTest
                                | intrinsics::KnownBuiltin::RegExpExec
                        )
                    })
        });
        let has_backedge = chunk.code.iter().enumerate().any(|(pc, ins)| match ins.op {
            Op::Jump
            | Op::JumpIfFalse
            | Op::JumpIfTrue
            | Op::JumpIfNullish
            | Op::JumpIfNotNullish => (ins.get_u32() as usize) <= pc,
            Op::LtJumpFalse
            | Op::LteJumpFalse
            | Op::GtJumpFalse
            | Op::GteJumpFalse
            | Op::StrictEqJumpFalse
            | Op::StrictNeqJumpFalse => (ins.b as usize) <= pc,
            _ => false,
        });
        let call_count = chunk
            .code
            .iter()
            .filter(|ins| {
                matches!(
                    ins.op,
                    Op::CreateClosure
                        | Op::Call
                        | Op::CallThis
                        | Op::CallSpread
                        | Op::Construct
                        | Op::ConstructSpread
                )
            })
            .count();
        let has_calls = call_count > 0;
        let has_ts_hints = chunk.type_hints.is_some() && chunk.code.len() <= 128;
        let has_chained_replace = !has_backedge
            && !has_heavy_runtime_ops
            && chunk.code.len() <= 64
            && call_count >= 3
            && {
                let leaders = collect_block_leaders(chunk);
                let prop_ics = intrinsics::synthesize_cold_prop_ics(vm, chunk);
                !intrinsics::scan_chained_replace_all3(vm, chunk, &prop_ics, &leaders).is_empty()
            };
        let has_concat = chunk.code.iter().any(|ins| ins.op == Op::ConcatStr);
        let heavy_for_opt = has_heavy_runtime_ops || (has_concat && chunk.code.len() > 28);
        let use_opt = force_opt
            || has_ts_hints
            || has_chained_replace
            || (has_backedge
                && chunk.code.len() <= 64
                && call_count <= 2
                && !heavy_for_opt)
            || (has_sync_iter
                && has_backedge
                && chunk.code.len() <= 112
                && !heavy_for_opt)
            || (!has_backedge
                && chunk.code.len() <= 28
                && call_count <= 2
                && !heavy_for_opt)
            || (chunk.prop_ics.is_empty()
                && chunk.code.len() <= 64
                && call_count <= 2
                && !heavy_for_opt)
            || ((has_ta_or_dv_global || has_fast_collection_ic)
                && (has_backedge || chunk.code.len() <= 48)
                && chunk.code.len() <= 256)
            || (has_fast_scanner_ic
                && has_backedge
                && chunk.code.len() <= 160
                && !heavy_for_opt);
        let use_single_pass = if use_opt {
            false
        } else if has_ta_or_dv_global || has_fast_collection_ic {
            !has_backedge && has_calls
        } else if chunk.code.len() > 128 {
            true
        } else {
            heavy_for_opt || has_calls
        };
        (use_opt, use_single_pass)
    }

    fn compile_chunk_osr_inner(
        &mut self,
        vm: &Vm,
        chunk_idx: usize,
        osr_pc: usize,
    ) -> Option<kodra_vm::JitOsrFn> {
        let chunk = vm.program.chunks.get(chunk_idx)?;
        if jittable_reason(vm, chunk).is_err() || osr_pc >= chunk.code.len() {
            return None;
        }
        let leaders = collect_block_leaders(chunk);
        if !leaders.contains(&osr_pc) {
            return None;
        }
        // Reject OSR when locals are captured by nested closures (prevents open-upvalue desync)
        // or when `try/catch` handlers exist (interpreter `vm.handlers` wouldn't populate JIT stack).
        for ins in &chunk.code {
            if ins.op == Op::PushHandler {
                return None;
            }
            if ins.op == Op::CreateClosure {
                let target = ins.get_u32() as usize;
                if vm.program.chunks[target].upvalues.iter().any(|u| u.is_local) {
                    return None;
                }
            }
        }
        // Defer Tier-2 unboxed kernel candidates (`PureI32` / `SpecLoop` / `TaI32` / `TsNum`) so
        // the VM compiles them into their unboxed kernels on call #2 instead of locking them in OSR.
        let bitwise_only_regs = compute_bitwise_only_regs(chunk);
        if analyze_pure_i32(chunk, None).is_some()
            || analyze_spec_loop_kernel(vm, chunk, chunk_idx).is_some()
            || typed_array::analyze_ta_i32_kernel(vm, chunk, &bitwise_only_regs).is_some()
            || ts_typed::analyze_ts_numeric_kernel(vm, chunk).is_some()
        {
            return None;
        }

        let (use_opt, use_single_pass) = Self::select_boxed_tier(vm, chunk, false);
        if use_opt {
            if self.opt.is_none() {
                self.opt = Some(build_jit_module("speed", false).ok()?);
            }
        } else if use_single_pass {
            if self.fast.is_none() {
                self.fast = Some(build_jit_module("none", true).ok()?);
            }
        } else if self.mid.is_none() {
            self.mid = Some(build_jit_module("none", false).ok()?);
        }
        let (module, helpers) = if use_opt {
            let (m, h) = self.opt.as_mut().unwrap();
            (m, *h)
        } else if use_single_pass {
            let (m, h) = self.fast.as_mut().unwrap();
            (m, *h)
        } else {
            let (m, h) = self.mid.as_mut().unwrap();
            (m, *h)
        };
        let ptr_ty = module.target_config().pointer_type();
        let base_id = self.next_fn_id;
        self.next_fn_id += 1;

        let mut osr_sig = module.make_signature();
        osr_sig.params.push(AbiParam::new(ptr_ty)); // vm: *mut Vm
        osr_sig.params.push(AbiParam::new(ptr_ty)); // regs_ptr: *mut u64
        osr_sig.params.push(AbiParam::new(types::I32)); // entry_pc: u32
        osr_sig.returns.push(AbiParam::new(types::I64));
        let osr_name = format!("kodra_osr_{chunk_idx}_{osr_pc}_{base_id}");
        let osr_id = module
            .declare_function(&osr_name, Linkage::Local, &osr_sig)
            .ok()?;
        let has_this = chunk.code.iter().any(|ins| ins.op == Op::LoadThis);

        compile_boxed_body(
            module,
            &mut self.builder_ctx,
            &mut self.ctx,
            helpers,
            osr_id,
            vm,
            chunk,
            chunk_idx,
            &bitwise_only_regs,
            BoxedEntryMode::Osr { osr_pc, has_this },
            &mut self.site_shape_cells,
            &mut self.ic_cells,
            &mut self.set_prop_ic_cells,
            &mut self.get_prop_ic_cells,
            &mut self.str_elem_ic_cells,
            &mut self.set_str_elem_ic_cells,
            &mut self.instanceof_ic_cells,
            &mut self.construct_ic_cells,
        )?;
        module.finalize_definitions().ok()?;
        let ptr = module.get_finalized_function(osr_id);
        let osr_fn: kodra_vm::JitOsrFn = unsafe { std::mem::transmute(ptr) };
        Some(osr_fn)
    }

    fn compile_chunk_inner(
        &mut self,
        vm: &Vm,
        chunk_idx: usize,
        extra_force_opt: bool,
    ) -> Option<(JitFn, JitTier)> {
        let chunk = &vm.program.chunks[chunk_idx];
        let param_count = chunk.param_count as usize;

        // Check if chunk has a known global self-closure for direct native self-recursion!
        // Only enable `self_global` / `FastSelf` when the chunk actually loads its own global name
        // (avoids compiling a redundant FastSelf wrapper and blocking direct/guarded calls in
        // non-recursive global functions like `runClosures`, `runBinaryWorkload`, `parseLogs`!).
        let self_global: Option<(u32, u64)> = detect_self_global(vm, chunk, chunk_idx);

        let bitwise_only_regs = compute_bitwise_only_regs(chunk);
        let pure_i32_plan = analyze_pure_i32(chunk, self_global);

        // Fast-path speculative unboxed `i32`/`f64` kernel for pure object/array loops
        // (both monomorphic like `resumoCobranca` & 4-way polymorphic with inlined methods like `aggregatePolymorphic`)!
        if pure_i32_plan.is_none() {
            if let Some(spec_plan) = analyze_spec_loop_kernel(vm, chunk, chunk_idx) {
                let base_id = self.next_fn_id;
                self.next_fn_id += 1;
                // Shape-specialized polymorphic kernels are already fully lowered, unboxed, hoisted,
                // and CSE'd in IR — compiling them with the low-latency tier cuts both compile time
                // and register pressure (avoiding LICM spills across the 3-way specialized body)!
                let use_spec_opt = spec_plan.loop_spec.is_none();
                if use_spec_opt {
                    if self.opt.is_none() {
                        self.opt = Some(build_jit_module("speed", false).ok()?);
                    }
                } else if self.mid.is_none() {
                    self.mid = Some(build_jit_module("none", false).ok()?);
                }
                let (spec_mod, spec_helpers) = if use_spec_opt {
                    let (m, h) = self.opt.as_mut().unwrap();
                    (m, *h)
                } else {
                    let (m, h) = self.mid.as_mut().unwrap();
                    (m, *h)
                };
                let ptr_ty = spec_mod.target_config().pointer_type();
                let mut sig = spec_mod.make_signature();
                sig.params.push(AbiParam::new(ptr_ty));
                sig.params.push(AbiParam::new(types::I64));
                sig.params.push(AbiParam::new(ptr_ty));
                sig.params.push(AbiParam::new(types::I32));
                sig.returns.push(AbiParam::new(types::I64));
                let fn_name = format!("kodra_spec_{chunk_idx}_{base_id}");
                let func_id = spec_mod
                    .declare_function(&fn_name, Linkage::Local, &sig)
                    .ok()?;
                compile_spec_loop_kernel(
                    spec_mod,
                    &mut self.builder_ctx,
                    &mut self.ctx,
                    spec_helpers,
                    func_id,
                    vm,
                    chunk,
                    chunk_idx,
                    &spec_plan,
                    &bitwise_only_regs,
                )?;
                spec_mod.finalize_definitions().ok()?;
                let ptr = spec_mod.get_finalized_function(func_id);
                let jit_fn: JitFn = unsafe { std::mem::transmute(ptr) };
                return Some((jit_fn, JitTier::SpecLoop));
            }
        }

        // Pre-analyze read-only integer TypedArray kernel before selecting Cranelift opt tier.
        let ta_plan = if pure_i32_plan.is_none() {
            typed_array::analyze_ta_i32_kernel(vm, chunk, &bitwise_only_regs)
        } else {
            None
        };

        // Pre-analyze TypeScript `ChunkTypeHints` guarded unboxed numeric kernel.
        let ts_num_plan = if pure_i32_plan.is_none() && ta_plan.is_none() {
            ts_typed::analyze_ts_numeric_kernel(vm, chunk)
        } else {
            None
        };

        // 3-tier Cranelift selection (shared with OSR):
        // - `opt` (`speed` + Ion): unboxed kernels (`pure_i32` / `ta_i32` / `ts_num`), recursive
        //   functions, TS-typed chunks (`<= 128` ops), and compact hot helpers/callbacks/comparators.
        // - `mid` (`none` + Ion): register-heavy numeric/TypedArray/Map/Set inner loops.
        // - `fast` (`none` + single_pass Fastalloc): native/iterator/RegExp/String orchestrators.
        let force_opt = extra_force_opt
            || pure_i32_plan.is_some()
            || ta_plan.is_some()
            || ts_num_plan.is_some()
            || self_global.is_some();
        let (use_opt, use_single_pass) = Self::select_boxed_tier(vm, chunk, force_opt);
        if use_opt {
            if self.opt.is_none() {
                self.opt = Some(build_jit_module("speed", false).ok()?);
            }
        } else if use_single_pass {
            if self.fast.is_none() {
                self.fast = Some(build_jit_module("none", true).ok()?);
            }
        } else if self.mid.is_none() {
            self.mid = Some(build_jit_module("none", false).ok()?);
        }
        let (module, helpers) = if use_opt {
            let (m, h) = self.opt.as_mut().unwrap();
            (m, *h)
        } else if use_single_pass {
            let (m, h) = self.fast.as_mut().unwrap();
            (m, *h)
        } else {
            let (m, h) = self.mid.as_mut().unwrap();
            (m, *h)
        };
        let ptr_ty = module.target_config().pointer_type();

        let base_id = self.next_fn_id;
        self.next_fn_id += 1;

        // 1. Optional unboxed `i32` kernel `([vm_ptr,] i32, ...[, rem_depth]) -> i64`
        let i32_kernel_info: Option<I32KernelInfo> = if let Some(ref plan) = pure_i32_plan {
            let mut ksig = module.make_signature();
            if !plan.is_recursive {
                ksig.params.push(AbiParam::new(ptr_ty));
            }
            for _ in 0..param_count {
                ksig.params.push(AbiParam::new(types::I32));
            }
            if plan.is_recursive {
                ksig.params.push(AbiParam::new(types::I64));
            }
            ksig.returns.push(AbiParam::new(types::I64));
            let kname = format!("kodra_i32_{chunk_idx}_{base_id}");
            let kid = module
                .declare_function(&kname, Linkage::Local, &ksig)
                .ok()?;
            compile_pure_i32_kernel(
                module,
                &mut self.builder_ctx,
                &mut self.ctx,
                kid,
                helpers.check_interrupt,
                vm.interrupt_word_ptr as usize,
                chunk,
                plan,
                &bitwise_only_regs,
            )?;
            Some(I32KernelInfo {
                func_id: kid,
                uses_self_global: plan.uses_self_global,
                is_recursive: plan.is_recursive,
                max_depth: max_jit_depth_for_i32_chunk(chunk),
            })
        } else {
            None
        };

        let has_i32_kernel = i32_kernel_info.is_some();

        // 1b. Optional unboxed read-only integer TypedArray loop kernel (`crc32`, byte scanners, etc.)
        let ta_kernel_id: Option<FuncId> = if let Some(ref ta_plan) = ta_plan {
            let mut tsig = module.make_signature();
            tsig.params.push(AbiParam::new(ptr_ty));
            for _ in 0..param_count {
                tsig.params.push(AbiParam::new(types::I64));
            }
            tsig.returns.push(AbiParam::new(types::I64));
            let tname = format!("kodra_ta_{chunk_idx}_{base_id}");
            let tid = module
                .declare_function(&tname, Linkage::Local, &tsig)
                .ok()?;
            typed_array::compile_ta_i32_kernel(
                module,
                &mut self.builder_ctx,
                &mut self.ctx,
                tid,
                helpers.resolve_ta_view,
                helpers.check_interrupt,
                chunk,
                ta_plan,
                &bitwise_only_regs,
            )?;
            Some(tid)
        } else {
            None
        };

        // 1c. Optional TypeScript `ChunkTypeHints` unboxed numeric `f64` kernel
        let ts_num_kernel_id: Option<FuncId> = if let Some(ref ts_plan) = ts_num_plan {
            let mut nsig = module.make_signature();
            nsig.params.push(AbiParam::new(ptr_ty));
            for _ in 0..param_count {
                nsig.params.push(AbiParam::new(types::I64));
            }
            nsig.returns.push(AbiParam::new(types::I64));
            let nname = format!("kodra_tsnum_{chunk_idx}_{base_id}");
            let nid = module
                .declare_function(&nname, Linkage::Local, &nsig)
                .ok()?;
            ts_typed::compile_ts_numeric_kernel(
                module,
                &mut self.builder_ctx,
                &mut self.ctx,
                nid,
                helpers.check_interrupt,
                chunk,
                ts_plan,
            )?;
            Some(nid)
        } else {
            None
        };

        // 2. Declare exported `JitFn(vm, this, args_ptr, argc) -> i64`
        let mut wrapper_sig = module.make_signature();
        wrapper_sig.params.push(AbiParam::new(ptr_ty));
        wrapper_sig.params.push(AbiParam::new(types::I64));
        wrapper_sig.params.push(AbiParam::new(ptr_ty));
        wrapper_sig.params.push(AbiParam::new(types::I32));
        wrapper_sig.returns.push(AbiParam::new(types::I64));
        let fn_name = format!("kodra_fn_{chunk_idx}_{base_id}");
        let func_id = module
            .declare_function(&fn_name, Linkage::Local, &wrapper_sig)
            .ok()?;

        // 3. Emit direct register-passed entries (`FastSelf`, `JitFn1`, `JitCmp2Fn`) when eligible!
        let has_call = chunk.code.iter().any(|ins| ins.op == Op::Call);
        let chunk_uses_load_this = chunk.code.iter().any(|ins| ins.op == Op::LoadThis);
        let self_max_depth = max_jit_depth_for_boxed_chunk(chunk);
        let mut fn1_id_opt: Option<FuncId> = None;
        let mut cmp2_id_opt: Option<FuncId> = None;
        if let (Some(sg), true) = (
            self_global,
            has_call
                && !chunk.has_rest_param
                && param_count <= 4
                && ta_kernel_id.is_none()
                && ts_num_kernel_id.is_none(),
        ) {
            let mut fast_sig = module.make_signature();
            fast_sig.params.push(AbiParam::new(ptr_ty));
            if chunk_uses_load_this {
                fast_sig.params.push(AbiParam::new(types::I64));
            }
            for _ in 0..param_count {
                fast_sig.params.push(AbiParam::new(types::I64));
            }
            fast_sig.params.push(AbiParam::new(types::I32)); // rem_depth
            fast_sig.returns.push(AbiParam::new(types::I64));
            let fast_name = format!("kodra_fast_{chunk_idx}_{base_id}");
            let fast_self_id = module
                .declare_function(&fast_name, Linkage::Local, &fast_sig)
                .ok()?;

            compile_boxed_body(
                module,
                &mut self.builder_ctx,
                &mut self.ctx,
                helpers,
                fast_self_id,
                vm,
                chunk,
                chunk_idx,
                &bitwise_only_regs,
                BoxedEntryMode::FastSelf {
                    self_bits: sg.1,
                    fast_self_id,
                    has_this: chunk_uses_load_this,
                },
                &mut self.site_shape_cells,
                &mut self.ic_cells,
                &mut self.set_prop_ic_cells,
                &mut self.get_prop_ic_cells,
                &mut self.str_elem_ic_cells,
                &mut self.set_str_elem_ic_cells,
                &mut self.instanceof_ic_cells,
                &mut self.construct_ic_cells,
            )?;
            compile_fast_self_wrapper(
                module,
                &mut self.builder_ctx,
                &mut self.ctx,
                func_id,
                fast_self_id,
                helpers.throw_stack_overflow,
                helpers.check_interrupt,
                i32_kernel_info,
                sg,
                param_count,
                self_max_depth,
                chunk_uses_load_this,
            )?;
            if !chunk_uses_load_this
                && !chunk.has_rest_param
                && i32_kernel_info.is_none()
                && param_count <= 2
            {
                let n_reg = if param_count == 2 { 2 } else { 1 };
                let mut rsig = module.make_signature();
                rsig.params.push(AbiParam::new(ptr_ty));
                for _ in 0..n_reg {
                    rsig.params.push(AbiParam::new(types::I64));
                }
                rsig.returns.push(AbiParam::new(types::I64));
                let rname = format!("kodra_fastreg{n_reg}_{chunk_idx}_{base_id}");
                let rid = module
                    .declare_function(&rname, Linkage::Local, &rsig)
                    .ok()?;
                compile_fast_self_reg_entry(
                    module,
                    &mut self.builder_ctx,
                    &mut self.ctx,
                    rid,
                    fast_self_id,
                    param_count,
                    n_reg,
                    self_max_depth,
                )?;
                if n_reg == 1 {
                    fn1_id_opt = Some(rid);
                } else {
                    cmp2_id_opt = Some(rid);
                }
            }
        } else if !chunk_uses_load_this
            && !chunk.has_rest_param
            && i32_kernel_info.is_none()
            && ta_kernel_id.is_none()
            && ts_num_kernel_id.is_none()
            && param_count <= 2
        {
            let n_reg = if param_count == 2 { 2 } else { 1 };
            let mut rsig = module.make_signature();
            rsig.params.push(AbiParam::new(ptr_ty));
            for _ in 0..n_reg {
                rsig.params.push(AbiParam::new(types::I64));
            }
            rsig.returns.push(AbiParam::new(types::I64));
            let rname = format!("kodra_reg{n_reg}_{chunk_idx}_{base_id}");
            let direct_id = module
                .declare_function(&rname, Linkage::Local, &rsig)
                .ok()?;
            let mode = if n_reg == 1 {
                BoxedEntryMode::DirectReg1 {
                    self_global,
                    self_func_id: func_id,
                }
            } else {
                BoxedEntryMode::DirectReg2 {
                    self_global,
                    self_func_id: func_id,
                }
            };
            if n_reg == 2 {
                if let Some(cmp_plan) = analyze_pure_obj_cmp2(vm, chunk) {
                    compile_pure_obj_cmp2(
                        module,
                        &mut self.builder_ctx,
                        &mut self.ctx,
                        helpers,
                        direct_id,
                        chunk_idx,
                        &cmp_plan,
                    )?;
                } else {
                    compile_boxed_body(
                        module,
                        &mut self.builder_ctx,
                        &mut self.ctx,
                        helpers,
                        direct_id,
                        vm,
                        chunk,
                        chunk_idx,
                        &bitwise_only_regs,
                        mode,
                        &mut self.site_shape_cells,
                        &mut self.ic_cells,
                        &mut self.set_prop_ic_cells,
                        &mut self.get_prop_ic_cells,
                        &mut self.str_elem_ic_cells,
                        &mut self.set_str_elem_ic_cells,
                        &mut self.instanceof_ic_cells,
                        &mut self.construct_ic_cells,
                    )?;
                }
            } else {
                compile_boxed_body(
                    module,
                    &mut self.builder_ctx,
                    &mut self.ctx,
                    helpers,
                    direct_id,
                    vm,
                    chunk,
                    chunk_idx,
                    &bitwise_only_regs,
                    mode,
                    &mut self.site_shape_cells,
                    &mut self.ic_cells,
                    &mut self.set_prop_ic_cells,
                    &mut self.get_prop_ic_cells,
                    &mut self.str_elem_ic_cells,
                    &mut self.set_str_elem_ic_cells,
                    &mut self.instanceof_ic_cells,
                    &mut self.construct_ic_cells,
                )?;
            }
            compile_direct_reg_wrapper(
                module,
                &mut self.builder_ctx,
                &mut self.ctx,
                func_id,
                direct_id,
                n_reg,
            )?;
            if n_reg == 1 {
                fn1_id_opt = Some(direct_id);
            } else {
                cmp2_id_opt = Some(direct_id);
            }
        } else {
            compile_boxed_body(
                module,
                &mut self.builder_ctx,
                &mut self.ctx,
                helpers,
                func_id,
                vm,
                chunk,
                chunk_idx,
                &bitwise_only_regs,
                BoxedEntryMode::JitFnDirect {
                    self_global,
                    self_func_id: func_id,
                    i32_kernel: i32_kernel_info,
                    ta_kernel: ta_kernel_id,
                    ts_num_kernel: ts_num_kernel_id,
                },
                &mut self.site_shape_cells,
                &mut self.ic_cells,
                &mut self.set_prop_ic_cells,
                &mut self.get_prop_ic_cells,
                &mut self.str_elem_ic_cells,
                &mut self.set_str_elem_ic_cells,
                &mut self.instanceof_ic_cells,
                &mut self.construct_ic_cells,
            )?;
        }

        module.finalize_definitions().ok()?;
        let ptr = module.get_finalized_function(func_id);
        let jit_fn: JitFn = unsafe { std::mem::transmute(ptr) };
        if let Some(fid) = fn1_id_opt {
            let p1 = module.get_finalized_function(fid);
            self.last_fn1 = Some(unsafe { std::mem::transmute(p1) });
        }
        if let Some(cid) = cmp2_id_opt {
            let p2 = module.get_finalized_function(cid);
            self.last_cmp2 = Some(unsafe { std::mem::transmute(p2) });
        }
        let tier = if has_i32_kernel {
            JitTier::PureI32
        } else if ta_kernel_id.is_some() {
            JitTier::SpecLoop
        } else if use_opt || ts_num_kernel_id.is_some() {
            JitTier::BoxedOpt
        } else {
            JitTier::BoxedFast
        };
        Some((jit_fn, tier))
    }
}

fn detect_self_global(vm: &Vm, chunk: &Chunk, chunk_idx: usize) -> Option<(u32, u64)> {
    if !chunk.upvalues.is_empty() {
        return None;
    }
    chunk.name.and_then(|name| {
        if !chunk
            .code
            .iter()
            .any(|ins| ins.op == Op::GetGlobal && ins.get_u32() == name.0)
        {
            return None;
        }
        let v = vm.get_global(name)?;
        let oid = v.as_obj_id()?;
        let obj = vm.heap.objects[oid as usize];
        if obj.kind == kodra_vm::ObjKind::Closure
            && vm.heap.closures[obj.extra as usize].chunk_idx as usize == chunk_idx
        {
            Some((name.0, v.bits()))
        } else {
            None
        }
    })
}

#[allow(clippy::too_many_arguments)]
fn emit_strict_eq_cond(
    b: &mut FunctionBuilder,
    ptr_ty: types::Type,
    mem_trusted: MemFlagsData,
    vm_ptr: ClVal,
    lhs: ClVal,
    rhs: ClVal,
    f_strict_eq: FuncRef,
    emit_both_int: &impl Fn(&mut FunctionBuilder, ClVal, ClVal) -> ClVal,
    emit_both_num: &impl Fn(&mut FunctionBuilder, ClVal, ClVal) -> ClVal,
    emit_both_tag: &impl Fn(&mut FunctionBuilder, ClVal, ClVal, u64) -> ClVal,
    emit_unbox_num_to_f64: &impl Fn(&mut FunctionBuilder, ClVal) -> ClVal,
) -> ClVal {
    let done = b.create_block();
    b.append_block_param(done, types::I8);
    let one8 = b.ins().iconst(types::I8, 1);
    let zero8 = b.ins().iconst(types::I8, 0);

    let eq_bits = b.ins().icmp(IntCC::Equal, lhs, rhs);
    let tag_int_c = b.ins().iconst(types::I64, TAG_INT as i64);
    let is_tagged = b
        .ins()
        .icmp(IntCC::UnsignedGreaterThanOrEqual, rhs, tag_int_c);
    let same_tagged = b.ins().band(eq_bits, is_tagged);
    let not_same_tagged = b.create_block();
    b.ins()
        .brif(same_tagged, done, &[one8.into()], not_same_tagged, &[]);

    b.switch_to_block(not_same_tagged);
    let both_i = emit_both_int(b, lhs, rhs);
    let chk_num = b.create_block();
    b.ins()
        .brif(both_i, done, &[zero8.into()], chk_num, &[]);

    b.switch_to_block(chk_num);
    let both_n = emit_both_num(b, lhs, rhs);
    let num_blk = b.create_block();
    let chk_str = b.create_block();
    b.ins().brif(both_n, num_blk, &[], chk_str, &[]);

    b.switch_to_block(num_blk);
    let lf = emit_unbox_num_to_f64(b, lhs);
    let rf = emit_unbox_num_to_f64(b, rhs);
    let meq = b.ins().fcmp(FloatCC::Equal, lf, rf);
    b.ins().jump(done, &[meq.into()]);

    b.switch_to_block(chk_str);
    let both_s = emit_both_tag(b, lhs, rhs, TAG_STR);
    let str_blk = b.create_block();
    let chk_bi = b.create_block();
    b.ins().brif(both_s, str_blk, &[], chk_bi, &[]);

    b.switch_to_block(str_blk);
    let str_eq_blk = b.create_block();
    let str_neq_blk = b.create_block();
    emit_inline_str_eq_branch(
        b,
        ptr_ty,
        mem_trusted,
        vm_ptr,
        lhs,
        rhs,
        f_strict_eq,
        str_eq_blk,
        str_neq_blk,
    );
    b.switch_to_block(str_eq_blk);
    b.ins().jump(done, &[one8.into()]);
    b.switch_to_block(str_neq_blk);
    b.ins().jump(done, &[zero8.into()]);

    b.switch_to_block(chk_bi);
    let both_bi = emit_both_tag(b, lhs, rhs, TAG_BIGINT);
    let slow_bi = b.create_block();
    b.set_cold_block(slow_bi);
    b.ins()
        .brif(both_bi, slow_bi, &[], done, &[zero8.into()]);

    b.switch_to_block(slow_bi);
    let call = b.ins().call(f_strict_eq, &[vm_ptr, lhs, rhs]);
    let flag = b.inst_results(call)[0];
    let eq_bi = b.ins().icmp_imm_s(IntCC::NotEqual, flag, 0);
    b.ins().jump(done, &[eq_bi.into()]);

    b.switch_to_block(done);
    b.block_params(done)[0]
}

#[allow(clippy::too_many_arguments)]
fn emit_cmp_cond(
    b: &mut FunctionBuilder,
    ptr_ty: types::Type,
    mem_trusted: MemFlagsData,
    vm_ptr: ClVal,
    lhs: ClVal,
    rhs: ClVal,
    is_lte: bool,
    f_lt: FuncRef,
    f_lte: FuncRef,
    f_str_cmp: FuncRef,
    exc_block: Block,
    on_vm_mutating_call: &impl Fn(&mut FunctionBuilder),
    emit_both_int: &impl Fn(&mut FunctionBuilder, ClVal, ClVal) -> ClVal,
    emit_both_num: &impl Fn(&mut FunctionBuilder, ClVal, ClVal) -> ClVal,
    emit_both_tag: &impl Fn(&mut FunctionBuilder, ClVal, ClVal, u64) -> ClVal,
    emit_unbox_num_to_f64: &impl Fn(&mut FunctionBuilder, ClVal) -> ClVal,
) -> ClVal {
    let both_i = emit_both_int(b, lhs, rhs);
    let fast_i = b.create_block();
    let chk_num = b.create_block();
    let fast_f = b.create_block();
    let chk_str = b.create_block();
    let fast_s = b.create_block();
    let slow = b.create_block();
    b.set_cold_block(slow);
    let slow_ok = b.create_block();
    let done = b.create_block();
    b.append_block_param(done, types::I8);
    b.ins().brif(both_i, fast_i, &[], chk_num, &[]);

    b.switch_to_block(fast_i);
    let li = b.ins().ireduce(types::I32, lhs);
    let ri = b.ins().ireduce(types::I32, rhs);
    let cc = if is_lte {
        IntCC::SignedLessThanOrEqual
    } else {
        IntCC::SignedLessThan
    };
    let ci = b.ins().icmp(cc, li, ri);
    b.ins().jump(done, &[ci.into()]);

    b.switch_to_block(chk_num);
    let both_n = emit_both_num(b, lhs, rhs);
    b.ins().brif(both_n, fast_f, &[], chk_str, &[]);

    b.switch_to_block(fast_f);
    let lf = emit_unbox_num_to_f64(b, lhs);
    let rf = emit_unbox_num_to_f64(b, rhs);
    let fcc = if is_lte {
        FloatCC::LessThanOrEqual
    } else {
        FloatCC::LessThan
    };
    let cf = b.ins().fcmp(fcc, lf, rf);
    b.ins().jump(done, &[cf.into()]);

    b.switch_to_block(chk_str);
    let both_s = emit_both_tag(b, lhs, rhs, TAG_STR);
    b.ins().brif(both_s, fast_s, &[], slow, &[]);

    b.switch_to_block(fast_s);
    b.set_cold_block(fast_s);
    let _ = (ptr_ty, mem_trusted);
    let same_s = b.ins().icmp(IntCC::Equal, lhs, rhs);
    let eq_res = b.ins().iconst(types::I8, i64::from(is_lte));
    let slow_str_cmp = b.create_block();
    b.set_cold_block(slow_str_cmp);
    b.ins().brif(same_s, done, &[eq_res.into()], slow_str_cmp, &[]);

    b.switch_to_block(slow_str_cmp);
    let sc = b.ins().call(f_str_cmp, &[vm_ptr, lhs, rhs]);
    let ord = b.inst_results(sc)[0];
    let ord_cc = if is_lte {
        IntCC::SignedLessThanOrEqual
    } else {
        IntCC::SignedLessThan
    };
    let cs_fast = b.ins().icmp_imm_s(ord_cc, ord, 0);
    b.ins().jump(done, &[cs_fast.into()]);

    b.switch_to_block(slow);
    let call = b.ins().call(if is_lte { f_lte } else { f_lt }, &[vm_ptr, lhs, rhs]);
    let sflag = b.inst_results(call)[0];
    let is_exc = b.ins().icmp_imm_s(IntCC::SignedLessThan, sflag, 0);
    b.ins().brif(is_exc, exc_block, &[], slow_ok, &[]);

    b.switch_to_block(slow_ok);
    on_vm_mutating_call(b);
    let cs = b.ins().icmp_imm_s(IntCC::NotEqual, sflag, 0);
    b.ins().jump(done, &[cs.into()]);

    b.switch_to_block(done);
    b.block_params(done)[0]
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn detect_f64_conv_loop() {
        let src = r#"
            function conv(rounds) {
              const f64In = new Float64Array(4096);
              const f64Out = new Float64Array(4096);
              for (let i = 0; i < f64In.length; i++) f64In[i] = (i % 97) * 0.125 + 1.0;
              let acc = 0;
              for (let r = 0; r < rounds; r++) {
                let fsum = 0;
                for (let i = 1; i < f64In.length - 1; i++) {
                  const v = f64In[i - 1] * 0.25 + f64In[i] * 0.5 + f64In[i + 1] * 0.25;
                  f64Out[i] = v;
                  fsum += v;
                }
                acc = (acc + Math.round(fsum)) | 0;
              }
              return acc;
            }
            conv(2);
        "#;
        let mut vm = Vm::new();
        vm.eval(src).expect("eval");
        let chunk = &vm.program.chunks[1];
        let (ta_hints, _, _) = infer_reg_container_hints(&vm, chunk);
        let leaders = collect_block_leaders(chunk);
        let cap = vec![false; chunk.max_regs as usize];
        let loops = typed_array::detect_counted_f64_ta_loops(chunk, &leaders, &ta_hints, &cap, None);
        assert!(
            !loops.is_empty(),
            "expected CountedF64TaLoop on conv; ta_hints={ta_hints:?}, leaders={leaders:?}"
        );
    }
}

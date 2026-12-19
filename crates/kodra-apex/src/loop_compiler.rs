//! First-Principles 2-Pass O(N) Register-Pinned Direct x86-64 Loop & Method Compiler (Zero Cranelift!).
//!
//! Compiles general loop-heavy and OO JS chunks (`acorn`, `marked`, `zod`, `superjson`,
//! `searchGiantTable`, `exploreSpotlight`, tight numeric/array/bitwise loops) directly into
//! native System V AMD64 machine code in `< 80 µs/chunk` (50×–100× faster than Cranelift!)
//! over `kodra_baseline::x64::Assembler` + `ExecMem`.
//!
//! ### Architecture
//! 1. **Pass 1 (`O(N)` Static Eligibility, Loop-Weighted Pinning & `Int32` Inference, `< 10 µs`)**:
//!    - Computes exact loop nesting depth via difference array over all backward jumps.
//!    - Ranks virtual registers by loop-weighted access frequency (`1×` / `16×` / `64×`) and pins
//!      the top 3 hottest registers directly into callee-saved `Rbp`, `R14`, `R15` (zero spills
//!      across C-ABI helpers and JS calls, zero Phi moves at control-flow merges!).
//!    - Proves `UnboxedI32` for sound bitwise / bounded-counter registers (1-instruction 32-bit
//!      ALU, zero untagging/retagging, zero tag checks on dense array/string indexing!).
//!    - Tracks internal `TAG_U48` (`0xFFFF_xxxx_xxxx_xxxx`, exact unsigned 48-bit integers up to
//!      `281_474_976_710_655`, 100% lossless in IEEE-754 `f64`) for loop accumulators/counters
//!      that overflow `i32` (such as `sum(1_000_000) = 499_999_500_000` or `i32::MAX + 1`),
//!      canonicalizing to IEEE-754 `f64` via hardware `cvtsi2sd` before any value escapes!
//! 2. **Pass 2 (`O(N)` Single-Pass Direct x86-64 Emission with Hot/Cold Splitting)**:
//!    - Warm monomorphic `GetProp`/`SetProp` direct 3-instruction inline fast paths + pinned
//!      4-way `LoopPropIcCell` (inline own, overflow own, prototype, negative, `TAG_STR` methods)
//!      + global `PropStubCache` + 2-way `LoopSetPropIcCell` (with GC `slot_len` transition).
//!    - Inline dense `Array` & ASCII `String` `GetElem`, `SetElem`, `GetLength` + 3-way object ICs.
//!    - Inline 2-way `LoopCallIcCell` for direct JS-to-JS calls + 15 direct native built-ins.
//!    - Full sandbox interrupt polling and transient GC safepoints (`JIT_GC_SAFEPOINT_BITS`) on
//!      every loop backedge with complete pinned-register flush & `TAG_U48` canonicalization.

#[cfg(all(target_arch = "x86_64", unix))]
use kodra_ast::{atoms, Atom};
use kodra_baseline::exec_mem::ExecMem;
#[cfg(all(target_arch = "x86_64", unix))]
use kodra_baseline::x64::{Assembler, Cc, Label, Reg};
#[cfg(all(target_arch = "x86_64", unix))]
use kodra_bytecode::{Chunk, Constant, Instr, Op};
#[cfg(all(target_arch = "x86_64", unix))]
use kodra_diag::JitTier;
#[cfg(all(target_arch = "x86_64", unix))]
use kodra_vm::heap::{
    ArrayHeader, ClosureHeader, Heap, JsObject, JsStr, ObjKind, UpvalueState, NO_OVERFLOW,
};
#[cfg(all(target_arch = "x86_64", unix))]
use kodra_vm::jit_fastpaths::{
    jit_array_is_array_fast, jit_array_pop_fast, jit_array_push1_fast, jit_construct_fill_ic,
    jit_gc_safepoint_prepare, jit_instanceof_fill_ic, jit_map_get_fast, jit_map_has_fast,
    jit_map_set_fast, jit_new_array_fast, jit_object_entries_fast, jit_object_keys_fast,
    jit_reflect_own_keys_fast, jit_regexp_exec_fast, jit_regexp_test_fast, jit_set_add_fast,
    jit_set_has_fast, jit_str_char_code_at_method_fast, jit_str_index_of_from_fast,
    jit_str_slice2_fast, jit_str_starts_with_pos_fast, JIT_GC_SAFEPOINT_BITS,
};
#[cfg(all(target_arch = "x86_64", unix))]
use kodra_vm::jit_v06_helpers;
#[cfg(all(target_arch = "x86_64", unix))]
use kodra_vm::{
    jit_helpers, ConstructIcCell, InstanceofIcCell, JitFn, PropStubEntry, Value, FLAG_ARGUMENTS,
    FLAG_FROZEN, FLAG_HAS_OWN_META, FLAG_IS_PROTO, FLAG_NON_EXTENSIBLE, FLAG_SEALED, INLINE_SLOTS,
    JIT_ENTRY_FLAG_ASYNC_OR_GEN, JIT_ENTRY_FLAG_CLASS_CTOR, JIT_ENTRY_FLAG_SAFE_SLOPPY_CALL,
    JIT_ENTRY_FLAG_STRICT_OR_ARROW, JIT_EXCEPTION_BITS, PROP_STUB_CACHE_MASK, PROP_STUB_HASH_MULT,
    PROP_STUB_MISSING, TAG_INT, TAG_OBJ, TAG_PRIM, TAG_STR, VM_ASCII_CHAR_SIDS_PTR_OFF,
};
use kodra_vm::{JitCompileOutcome, Vm};

// ============================================================================
// Owned Runtime IC State (MUST be dropped AFTER `ExecMem`!)
// ============================================================================

/// Owned runtime inline-cache cell pools for functions compiled by the Loop Compiler.
///
/// Field/drop order invariant: the caller's `ExecMem` must be dropped BEFORE `LoopCompilerState`
/// so no executable code can dereference pinned IC cells after they are freed.
#[derive(Default)]
pub struct LoopCompilerState {
    #[cfg(all(target_arch = "x86_64", unix))]
    prop_ics: Vec<Box<[LoopPropIcCell]>>,
    #[cfg(all(target_arch = "x86_64", unix))]
    set_ics: Vec<Box<[LoopSetPropIcCell]>>,
    #[cfg(all(target_arch = "x86_64", unix))]
    call_ics: Vec<Box<[LoopCallIcCell]>>,
    #[cfg(all(target_arch = "x86_64", unix))]
    str_const_cells: Vec<Box<LoopStrConstCell>>,
    #[cfg(all(target_arch = "x86_64", unix))]
    str_elem_ics: Vec<Box<LoopStrElemIcCell>>,
    #[cfg(all(target_arch = "x86_64", unix))]
    set_str_elem_ics: Vec<Box<LoopSetStrElemIcCell>>,
    #[cfg(all(target_arch = "x86_64", unix))]
    obj_lit_ics: Vec<Box<LoopObjLitIcCell>>,
    #[cfg(all(target_arch = "x86_64", unix))]
    instanceof_ics: Vec<Box<InstanceofIcCell>>,
    #[cfg(all(target_arch = "x86_64", unix))]
    construct_ics: Vec<Box<ConstructIcCell>>,
}

impl LoopCompilerState {
    pub fn new() -> Self {
        Self::default()
    }

    /// Compile `chunk_idx` using the 2-pass O(N) register-pinned direct x86-64 compiler.
    pub fn compile_chunk(
        &mut self,
        exec_mem: &mut ExecMem,
        vm: &Vm,
        chunk_idx: usize,
    ) -> JitCompileOutcome {
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            let _ = (exec_mem, vm, chunk_idx);
            JitCompileOutcome::Ineligible("unsupported_arch")
        }
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            self.compile_chunk_x64(exec_mem, vm, chunk_idx)
        }
    }

    /// Scrub any IC entries referencing objects `>= obj_wm` or strings `>= str_wm` after
    /// `Vm::restore_request_checkpoint`, keeping all compiled x86-64 code and pre-checkpoint
    /// ICs 100% hot across requests.
    pub fn evict_above_watermarks(&mut self, obj_wm: usize, str_wm: usize) {
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            let _ = (obj_wm, str_wm);
        }
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            for pool in &mut self.prop_ics {
                for cell in pool.iter_mut() {
                    for i in 0..4 {
                        if cell.proto_oids[i] != u32::MAX && (cell.proto_oids[i] as usize) >= obj_wm
                        {
                            cell.shapes[i] = u32::MAX;
                            cell.offs[i] = 0;
                            cell.proto_oids[i] = u32::MAX;
                        }
                    }
                    let sv = Value::from_bits(cell.str_val);
                    if sv.as_obj_id().is_some_and(|o| (o as usize) >= obj_wm)
                        || sv.as_str_id().is_some_and(|s| (s as usize) >= str_wm)
                    {
                        cell.str_val = Value::EMPTY.bits();
                        cell.str_epoch = u64::MAX;
                    }
                }
            }
            for pool in &mut self.call_ics {
                for cell in pool.iter_mut() {
                    let bad = [cell.callee0, cell.callee1, cell.callee2, cell.callee3]
                        .iter()
                        .any(|&c| {
                            Value::from_bits(c)
                                .as_obj_id()
                                .is_some_and(|o| (o as usize) >= obj_wm)
                        });
                    if bad {
                        *cell = LoopCallIcCell::EMPTY;
                    }
                }
            }
            for cell in &mut self.str_const_cells {
                if Value::from_bits(cell.val_bits)
                    .as_str_id()
                    .is_some_and(|s| (s as usize) >= str_wm)
                {
                    cell.val_bits = 0;
                    cell.gc_gen = u64::MAX;
                }
            }
            for cell in &mut self.str_elem_ics {
                if cell
                    .entries
                    .iter()
                    .any(|e| e.str_id != u32::MAX && (e.str_id as usize) >= str_wm)
                {
                    cell.gc_gen = u64::MAX;
                    for e in &mut cell.entries {
                        e.shape_id = u32::MAX;
                        e.str_id = u32::MAX;
                    }
                }
            }
            for cell in &mut self.set_str_elem_ics {
                if cell
                    .entries
                    .iter()
                    .any(|e| e.str_id != u32::MAX && (e.str_id as usize) >= str_wm)
                {
                    cell.valid_epoch = u64::MAX;
                    for e in &mut cell.entries {
                        e.shape_id = u32::MAX;
                        e.str_id = u32::MAX;
                    }
                }
            }
            for cell in &mut self.instanceof_ics {
                if (cell.rhs_oid != u32::MAX && (cell.rhs_oid as usize) >= obj_wm)
                    || (cell.target_proto != u32::MAX && (cell.target_proto as usize) >= obj_wm)
                {
                    *cell.as_mut() = InstanceofIcCell::EMPTY;
                }
            }
            for cell in &mut self.construct_ics {
                if cell.ctor_oid != u32::MAX && (cell.ctor_oid as usize) >= obj_wm {
                    *cell.as_mut() = ConstructIcCell::EMPTY;
                }
            }
        }
    }
}

// ============================================================================
// x86-64 Implementation
// ============================================================================

#[cfg(all(target_arch = "x86_64", unix))]
mod x64_impl {
    use super::*;

    // ---- Compile-time ABI layout verification ----

    const VM_OBJECTS_PTR_OFF: i32 = std::mem::offset_of!(Vm, objects_ptr) as i32;
    const VM_GLOBAL_SLOTS_PTR_OFF: i32 = std::mem::offset_of!(Vm, global_slots_ptr) as i32;
    const VM_ARRAY_HEADERS_PTR_OFF: i32 = std::mem::offset_of!(Vm, array_headers_ptr) as i32;
    const VM_GLOBAL_SLOTS_LEN_OFF: i32 = std::mem::offset_of!(Vm, global_slots_len) as i32;
    const VM_OVERFLOW_HEADERS_PTR_OFF: i32 = std::mem::offset_of!(Vm, overflow_headers_ptr) as i32;
    const VM_PROTO_EPOCH_OFF: i32 = std::mem::offset_of!(Vm, proto_epoch) as i32;
    const VM_JIT_ENTRIES_PTR_OFF: i32 = std::mem::offset_of!(Vm, jit_entries_ptr) as i32;
    const VM_JIT_ENTRIES_LEN_OFF: i32 = std::mem::offset_of!(Vm, jit_entries_len) as i32;
    const VM_JIT_CLOSURE_OBJ_OFF: i32 = std::mem::offset_of!(Vm, jit_closure_obj) as i32;
    const VM_JIT_CLOSURE_UV_PTR_OFF: i32 = std::mem::offset_of!(Vm, jit_closure_uv_ptr) as i32;
    const VM_UPVALUES_PTR_OFF: i32 = std::mem::offset_of!(Vm, upvalues_ptr) as i32;
    const VM_CLOSURE_HEADERS_PTR_OFF: i32 = std::mem::offset_of!(Vm, closure_headers_ptr) as i32;
    const VM_REGS_PTR_OFF: i32 = std::mem::offset_of!(Vm, regs_ptr) as i32;
    const VM_JIT_DEPTH_OFF: i32 = std::mem::offset_of!(Vm, jit_depth) as i32;
    const VM_EFFECTIVE_MAX_CALL_DEPTH_OFF: i32 =
        std::mem::offset_of!(Vm, effective_max_call_depth) as i32;
    const VM_INTERRUPT_WORD_PTR_OFF: i32 = std::mem::offset_of!(Vm, interrupt_word_ptr) as i32;
    const VM_GC_REQUESTED_OFF: i32 = std::mem::offset_of!(Vm, gc_requested) as i32;
    const VM_JIT_ENTRY_FLAGS_PTR_OFF: i32 = std::mem::offset_of!(Vm, jit_entry_flags_ptr) as i32;
    const VM_TOTAL_GC_RUNS_OFF: i32 =
        (std::mem::offset_of!(Vm, heap) + std::mem::offset_of!(Heap, total_gc_runs)) as i32;
    const VM_JIT_FREE_BUF_PTR_OFF: i32 = std::mem::offset_of!(Vm, jit_free_buf_ptr) as i32;
    const VM_JIT_FREE_BUF_LEN_OFF: i32 = std::mem::offset_of!(Vm, jit_free_buf_len) as i32;
    const VM_CURRENT_NEW_TARGET_OFF: i32 = std::mem::offset_of!(Vm, current_new_target) as i32;
    const VM_TYPEOF_STR_BITS_OFF: i32 = std::mem::offset_of!(Vm, typeof_str_bits) as i32;
    const VM_STRINGS_PTR_OFF: i32 = std::mem::offset_of!(Vm, strings_ptr) as i32;
    const VM_HAS_SPARSE_ARRAYS_OFF: i32 = std::mem::offset_of!(Vm, has_sparse_arrays) as i32;
    const VM_IC_VALID_EPOCH_OFF: i32 = std::mem::offset_of!(Vm, ic_valid_epoch) as i32;
    const VM_PROP_STUB_CACHE_PTR_OFF: i32 = std::mem::offset_of!(Vm, prop_stub_cache_ptr) as i32;
    const VM_PROP_STUB_EPOCH_OFF: i32 = std::mem::offset_of!(Vm, prop_stub_epoch) as i32;
    const VM_PLAIN_ROOT_SHAPE_OFF: i32 =
        (std::mem::offset_of!(Vm, heap) + std::mem::offset_of!(Heap, plain_root_shape)) as i32;

    const _: () = assert!(VM_OBJECTS_PTR_OFF == 0);
    const _: () = assert!(std::mem::offset_of!(Vm, objects_len) == 8);
    const _: () = assert!(std::mem::offset_of!(Vm, pending_exception_bits) == 16);
    const _: () = assert!(VM_GLOBAL_SLOTS_PTR_OFF == 24);
    const _: () = assert!(VM_ARRAY_HEADERS_PTR_OFF == 32);
    const _: () = assert!(VM_GLOBAL_SLOTS_LEN_OFF == 40);
    const _: () = assert!(VM_OVERFLOW_HEADERS_PTR_OFF == 48);
    const _: () = assert!(VM_PROTO_EPOCH_OFF == 56);
    const _: () = assert!(VM_JIT_ENTRIES_PTR_OFF == 64);
    const _: () = assert!(VM_JIT_ENTRIES_LEN_OFF == 72);

    const _: () = assert!(std::mem::size_of::<JsObject>() == 64);
    const _: () = assert!(std::mem::offset_of!(JsObject, shape) == 0);
    const _: () = assert!(std::mem::offset_of!(JsObject, kind) == 4);
    const _: () = assert!(std::mem::offset_of!(JsObject, flags) == 5);
    const _: () = assert!(std::mem::offset_of!(JsObject, slot_len) == 6);
    const _: () = assert!(std::mem::offset_of!(JsObject, extra) == 8);
    const _: () = assert!(std::mem::offset_of!(JsObject, overflow) == 12);
    const _: () = assert!(std::mem::offset_of!(JsObject, inline_slots) == 16);
    const _: () = assert!(ObjKind::Plain as u8 == 0);
    const _: () = assert!(ObjKind::Array as u8 == 1);
    const _: () = assert!(ObjKind::Closure as u8 == 2);
    const _: () = assert!(ObjKind::NativeFn as u8 == 3);
    const _: () = assert!(ObjKind::BoundFn as u8 == 4);
    const _: () = assert!(ObjKind::Proxy as u8 == 16);
    const _: () = assert!(ObjKind::ModuleNamespace as u8 == 20);

    const _: () = assert!(std::mem::size_of::<ClosureHeader>() == 16);
    const _: () = assert!(std::mem::offset_of!(ClosureHeader, chunk_idx) == 0);
    const _: () = assert!(std::mem::offset_of!(ClosureHeader, uv_ptr) == 8);

    const _: () = assert!(std::mem::size_of::<ArrayHeader>() == 16);
    const _: () = assert!(std::mem::offset_of!(ArrayHeader, ptr) == 0);
    const _: () = assert!(std::mem::offset_of!(ArrayHeader, len) == 8);

    const _: () = assert!(std::mem::size_of::<UpvalueState>() == 16);
    const _: () = assert!(std::mem::size_of::<JsStr>() == 24);

    const _: () = assert!(std::mem::size_of::<PropStubEntry>() == 16);
    const _: () = assert!(std::mem::offset_of!(PropStubEntry, shape_id) == 0);
    const _: () = assert!(std::mem::offset_of!(PropStubEntry, atom_id) == 4);
    const _: () = assert!(std::mem::offset_of!(PropStubEntry, enc) == 8);
    const _: () = assert!(std::mem::offset_of!(PropStubEntry, proto_oid) == 12);

    const _: () = assert!(std::mem::size_of::<InstanceofIcCell>() == 24);
    const _: () = assert!(std::mem::size_of::<ConstructIcCell>() == 24);

    const INVALID_OBJ: u32 = u32::MAX;
    const FLAG_IS_ITERATOR: u8 = 1 << 6;

    const TAG_INT_HI: i32 = 0xfff9;
    const TAG_PRIM_HI: i32 = 0xfffa;
    const TAG_STR_HI: i32 = 0xfffb;
    const TAG_OBJ_HI: i32 = 0xfffc;
    const TAG_SYM_HI: i32 = 0xfffd;
    const TAG_BIGINT_HI: i32 = 0xfffe;
    /// Internal-only tag for exact unsigned 48-bit integers (`2^31 .. 2^48 - 1`) kept in-frame so
    /// loops accumulating past `i32::MAX` (e.g. `sum(1_000_000)` or `i32::MAX + 1`) stay 100%
    /// register-native with zero C-ABI calls and canonicalize to exact `f64` via `cvtsi2sd` before
    /// any value escapes. Never collides with any valid JS `Value` (`<= 0xFFFE_...`).
    const TAG_U48_HI: i32 = 0xffff;
    const TAG_U48: u64 = 0xffff_0000_0000_0000;

    const SET_PROP_FORBIDDEN_FLAGS: u8 = FLAG_IS_PROTO
        | FLAG_NON_EXTENSIBLE
        | FLAG_SEALED
        | FLAG_FROZEN
        | FLAG_ARGUMENTS
        | FLAG_HAS_OWN_META;
    const SET_PROP_KIND_FLAGS_MASK: u32 = ((SET_PROP_FORBIDDEN_FLAGS as u32) << 8) | 0x00FF;
    const GET_PROP_KIND_FLAGS_MASK: u32 = ((FLAG_HAS_OWN_META as u32) << 8) | 0x00FF;
    const SET_ELEM_FORBIDDEN_FLAGS: u8 =
        FLAG_FROZEN | FLAG_SEALED | FLAG_NON_EXTENSIBLE | FLAG_HAS_OWN_META;

    const CALL_IC_FLAG_JS_SAFE_THIS: u32 = 0;
    const CALL_IC_FLAG_NATIVE: u32 = 0x8000_0000;

    // Fixed stack spill slots (relative to RSP, which is 16-byte aligned throughout the body):
    const SAVE_THIS_OFF: i32 = 0;
    const SAVE_COBJ_OFF: i32 = 8;
    const SAVE_UVP_OFF: i32 = 16;
    const SAVE_DEPTH_OFF: i32 = 24;
    const SAVE_NT_OFF: i32 = 32;
    const TMP_SLOT_OFF: i32 = 40;
    const TMP_SLOT2_OFF: i32 = 48;
    const TMP_SLOT3_OFF: i32 = 56;
    const FIXED_SPILL_BYTES: usize = 64;

    const MAX_CODE_LEN: usize = 1024;
    const MAX_LOOP_REGS: usize = 192;
    const JIT_STACK_BUDGET_BYTES: usize = 768 * 1024;
    const PINNED_HW_REGS: [Reg; 3] = [Reg::Rbp, Reg::R14, Reg::R15];

    // ========================================================================
    // Runtime Inline-Cache Cell Definitions
    // ========================================================================

    /// 4-way runtime `GetProp` IC cell (inline own, overflow own, prototype, negative, + `TAG_STR`
    /// prototype method cache guarded by `vm.ic_valid_epoch`).
    #[derive(Clone, Copy)]
    #[repr(C)]
    pub(super) struct LoopPropIcCell {
        pub shapes: [u32; 4],
        pub offs: [u32; 4],
        pub proto_oids: [u32; 4],
        pub epoch: u64,
        pub str_val: u64,
        pub str_epoch: u64,
    }

    const _: () = assert!(std::mem::size_of::<LoopPropIcCell>() == 72);
    const _: () = assert!(std::mem::offset_of!(LoopPropIcCell, shapes) == 0);
    const _: () = assert!(std::mem::offset_of!(LoopPropIcCell, offs) == 16);
    const _: () = assert!(std::mem::offset_of!(LoopPropIcCell, proto_oids) == 32);
    const _: () = assert!(std::mem::offset_of!(LoopPropIcCell, epoch) == 48);
    const _: () = assert!(std::mem::offset_of!(LoopPropIcCell, str_val) == 56);
    const _: () = assert!(std::mem::offset_of!(LoopPropIcCell, str_epoch) == 64);

    impl LoopPropIcCell {
        const EMPTY: Self = Self {
            shapes: [u32::MAX; 4],
            offs: [0; 4],
            proto_oids: [u32::MAX; 4],
            epoch: 0,
            str_val: Value::EMPTY.bits(),
            str_epoch: u64::MAX,
        };

        #[inline(always)]
        fn insert_mru(&mut self, shape: u32, off: u32, proto_oid: u32, epoch: u64) {
            if (off & 0x4000_0000) != 0 && self.epoch != epoch {
                for i in 0..4 {
                    if (self.offs[i] & 0x4000_0000) != 0 {
                        self.shapes[i] = u32::MAX;
                        self.offs[i] = 0;
                        self.proto_oids[i] = u32::MAX;
                    }
                }
                self.epoch = epoch;
            }
            let pos = if self.shapes[0] == shape {
                0
            } else if self.shapes[1] == shape {
                1
            } else if self.shapes[2] == shape {
                2
            } else {
                3
            };
            for i in (1..=pos).rev() {
                self.shapes[i] = self.shapes[i - 1];
                self.offs[i] = self.offs[i - 1];
                self.proto_oids[i] = self.proto_oids[i - 1];
            }
            self.shapes[0] = shape;
            self.offs[0] = off;
            self.proto_oids[0] = proto_oid;
        }
    }

    /// 2-way runtime `SetProp` IC cell (inline own, overflow own, & inline shape transitions).
    #[derive(Clone, Copy)]
    #[repr(C)]
    pub(super) struct LoopSetPropIcCell {
        pub shape0: u32,
        pub new_shape0: u32,
        pub off0: u32,
        pub shape1: u32,
        pub new_shape1: u32,
        pub off1: u32,
        pub epoch0: u64,
        pub epoch1: u64,
    }

    const _: () = assert!(std::mem::size_of::<LoopSetPropIcCell>() == 40);
    const _: () = assert!(std::mem::offset_of!(LoopSetPropIcCell, shape0) == 0);
    const _: () = assert!(std::mem::offset_of!(LoopSetPropIcCell, new_shape0) == 4);
    const _: () = assert!(std::mem::offset_of!(LoopSetPropIcCell, off0) == 8);
    const _: () = assert!(std::mem::offset_of!(LoopSetPropIcCell, shape1) == 12);
    const _: () = assert!(std::mem::offset_of!(LoopSetPropIcCell, new_shape1) == 16);
    const _: () = assert!(std::mem::offset_of!(LoopSetPropIcCell, off1) == 20);
    const _: () = assert!(std::mem::offset_of!(LoopSetPropIcCell, epoch0) == 24);
    const _: () = assert!(std::mem::offset_of!(LoopSetPropIcCell, epoch1) == 32);

    impl LoopSetPropIcCell {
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

    /// 4-way GC-sound `Call` / `CallThis` IC cell (112 bytes: Way 0 hot inline, Ways 1..3 cold).
    #[derive(Clone, Copy)]
    #[repr(C)]
    pub(super) struct LoopCallIcCell {
        pub gc_gen: u64,
        pub callee0: u64,
        pub target0: u64,
        pub chunk0: u32,
        pub flags0: u32,
        pub callee1: u64,
        pub target1: u64,
        pub chunk1: u32,
        pub flags1: u32,
        pub callee2: u64,
        pub target2: u64,
        pub chunk2: u32,
        pub flags2: u32,
        pub callee3: u64,
        pub target3: u64,
        pub chunk3: u32,
        pub flags3: u32,
        pub fb_count: u8,
        pub mega: u8,
        pub _pad: [u8; 2],
        pub miss_count: u32,
    }

    const _: () = assert!(std::mem::size_of::<LoopCallIcCell>() == 112);
    const _: () = assert!(std::mem::offset_of!(LoopCallIcCell, gc_gen) == 0);
    const _: () = assert!(std::mem::offset_of!(LoopCallIcCell, callee0) == 8);
    const _: () = assert!(std::mem::offset_of!(LoopCallIcCell, target0) == 16);
    const _: () = assert!(std::mem::offset_of!(LoopCallIcCell, chunk0) == 24);
    const _: () = assert!(std::mem::offset_of!(LoopCallIcCell, flags0) == 28);
    const _: () = assert!(std::mem::offset_of!(LoopCallIcCell, callee1) == 32);
    const _: () = assert!(std::mem::offset_of!(LoopCallIcCell, target1) == 40);
    const _: () = assert!(std::mem::offset_of!(LoopCallIcCell, chunk1) == 48);
    const _: () = assert!(std::mem::offset_of!(LoopCallIcCell, flags1) == 52);
    const _: () = assert!(std::mem::offset_of!(LoopCallIcCell, callee2) == 56);
    const _: () = assert!(std::mem::offset_of!(LoopCallIcCell, target2) == 64);
    const _: () = assert!(std::mem::offset_of!(LoopCallIcCell, chunk2) == 72);
    const _: () = assert!(std::mem::offset_of!(LoopCallIcCell, flags2) == 76);
    const _: () = assert!(std::mem::offset_of!(LoopCallIcCell, callee3) == 80);
    const _: () = assert!(std::mem::offset_of!(LoopCallIcCell, target3) == 88);
    const _: () = assert!(std::mem::offset_of!(LoopCallIcCell, chunk3) == 96);
    const _: () = assert!(std::mem::offset_of!(LoopCallIcCell, flags3) == 100);
    const _: () = assert!(std::mem::offset_of!(LoopCallIcCell, fb_count) == 104);
    const _: () = assert!(std::mem::offset_of!(LoopCallIcCell, mega) == 105);
    const _: () = assert!(std::mem::offset_of!(LoopCallIcCell, miss_count) == 108);

    impl LoopCallIcCell {
        pub(super) const EMPTY: Self = Self {
            gc_gen: u64::MAX,
            callee0: Value::EMPTY.bits(),
            target0: 0,
            chunk0: u32::MAX,
            flags0: 0,
            callee1: Value::EMPTY.bits(),
            target1: 0,
            chunk1: u32::MAX,
            flags1: 0,
            callee2: Value::EMPTY.bits(),
            target2: 0,
            chunk2: u32::MAX,
            flags2: 0,
            callee3: Value::EMPTY.bits(),
            target3: 0,
            chunk3: u32::MAX,
            flags3: 0,
            fb_count: 0,
            mega: 0,
            _pad: [0; 2],
            miss_count: 0,
        };

        #[inline(always)]
        fn insert_mru(&mut self, gc_gen: u64, callee: u64, target: u64, chunk: u32, flags: u32) {
            if self.gc_gen != gc_gen {
                self.gc_gen = gc_gen;
                self.miss_count = 1;
                self.callee1 = Value::EMPTY.bits();
                self.target1 = 0;
                self.chunk1 = u32::MAX;
                self.flags1 = 0;
                self.callee2 = Value::EMPTY.bits();
                self.target2 = 0;
                self.chunk2 = u32::MAX;
                self.flags2 = 0;
                self.callee3 = Value::EMPTY.bits();
                self.target3 = 0;
                self.chunk3 = u32::MAX;
                self.flags3 = 0;
            } else if self.callee0 != callee {
                self.miss_count = self.miss_count.saturating_add(1);
                self.callee3 = self.callee2;
                self.target3 = self.target2;
                self.chunk3 = self.chunk2;
                self.flags3 = self.flags2;
                self.callee2 = self.callee1;
                self.target2 = self.target1;
                self.chunk2 = self.chunk1;
                self.flags2 = self.flags1;
                self.callee1 = self.callee0;
                self.target1 = self.target0;
                self.chunk1 = self.chunk0;
                self.flags1 = self.flags0;
            }
            self.callee0 = callee;
            self.target0 = target;
            self.chunk0 = chunk;
            self.flags0 = flags;
        }
    }

    #[repr(C)]
    pub(super) struct LoopStrConstCell {
        pub val_bits: u64,
        pub gc_gen: u64,
    }

    const _: () = assert!(std::mem::size_of::<LoopStrConstCell>() == 16);

    impl LoopStrConstCell {
        const EMPTY: Self = Self {
            val_bits: 0,
            gc_gen: u64::MAX,
        };
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct LoopStrElemIcEntry {
        pub shape_id: u32,
        pub str_id: u32,
        pub byte_off: u32,
        pub _pad: u32,
    }

    #[repr(C)]
    pub(super) struct LoopStrElemIcCell {
        pub gc_gen: u64,
        pub entries: [LoopStrElemIcEntry; 3],
    }

    const _: () = assert!(std::mem::size_of::<LoopStrElemIcCell>() == 56);

    impl LoopStrElemIcCell {
        const EMPTY_ENTRY: LoopStrElemIcEntry = LoopStrElemIcEntry {
            shape_id: u32::MAX,
            str_id: u32::MAX,
            byte_off: 0,
            _pad: 0,
        };
        const EMPTY: Self = Self {
            gc_gen: u64::MAX,
            entries: [Self::EMPTY_ENTRY; 3],
        };
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct LoopSetStrElemIcEntry {
        pub shape_id: u32,
        pub str_id: u32,
        pub byte_off: u32,
        pub new_shape: u32,
    }

    #[repr(C)]
    pub(super) struct LoopSetStrElemIcCell {
        pub valid_epoch: u64,
        pub entries: [LoopSetStrElemIcEntry; 3],
    }

    const _: () = assert!(std::mem::size_of::<LoopSetStrElemIcCell>() == 56);

    impl LoopSetStrElemIcCell {
        const EMPTY_ENTRY: LoopSetStrElemIcEntry = LoopSetStrElemIcEntry {
            shape_id: u32::MAX,
            str_id: u32::MAX,
            byte_off: 0,
            new_shape: u32::MAX,
        };
        const EMPTY: Self = Self {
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
            self.entries[0] = LoopSetStrElemIcEntry {
                shape_id,
                str_id,
                byte_off,
                new_shape,
            };
        }
    }

    #[repr(C)]
    pub(super) struct LoopObjLitIcCell {
        pub shape: u32,
        pub _pad: u32,
    }

    const _: () = assert!(std::mem::size_of::<LoopObjLitIcCell>() == 8);

    impl LoopObjLitIcCell {
        const fn new(shape: u32) -> Self {
            Self { shape, _pad: 0 }
        }
    }

    // ========================================================================
    // Self-Contained C-ABI Cold / IC-Fill Runtime Helpers
    // ========================================================================

    #[inline(always)]
    fn fail(vm: &mut Vm, err: Value) -> u64 {
        vm.pending_exception_bits = err.bits();
        JIT_EXCEPTION_BITS
    }

    #[inline]
    fn resolve_proto_slot_clean(vm_ref: &Vm, shape_id: u32, atom: Atom) -> Option<(u32, u16)> {
        let mut cur = vm_ref.heap.shapes.get(shape_id).proto;
        let mut depth = 0u32;
        while cur != INVALID_OBJ && depth < 64 {
            let pobj = vm_ref.heap.objects.get(cur as usize)?;
            if matches!(pobj.kind, ObjKind::Proxy | ObjKind::ModuleNamespace) {
                return None;
            }
            if (pobj.flags & FLAG_IS_PROTO) == 0 {
                return None;
            }
            if !vm_ref.heap.accessors.is_empty() && vm_ref.heap.accessors.contains_key(&(cur, atom))
            {
                return None;
            }
            if let Some(slot) = vm_ref.heap.shapes.get(pobj.shape).lookup(atom) {
                return Some((cur, slot));
            }
            cur = vm_ref.heap.shapes.get(pobj.shape).proto;
            depth += 1;
        }
        None
    }

    #[inline]
    fn resolve_str_proto_clean(vm_ref: &Vm, atom: Atom) -> bool {
        let mut cur = vm_ref.heap.string_proto;
        let mut depth = 0u32;
        while cur != INVALID_OBJ && depth < 64 {
            let Some(pobj) = vm_ref.heap.objects.get(cur as usize) else {
                return false;
            };
            if matches!(pobj.kind, ObjKind::Proxy | ObjKind::ModuleNamespace) {
                return false;
            }
            if (pobj.flags & FLAG_IS_PROTO) == 0 {
                return false;
            }
            if !vm_ref.heap.accessors.is_empty() && vm_ref.heap.accessors.contains_key(&(cur, atom))
            {
                return false;
            }
            if vm_ref.heap.shapes.get(pobj.shape).lookup(atom).is_some() {
                return true;
            }
            cur = vm_ref.heap.shapes.get(pobj.shape).proto;
            depth += 1;
        }
        false
    }

    #[inline]
    fn proto_chain_clean_for_transition(vm_ref: &Vm, shape_id: u32, atom: Atom) -> bool {
        let mut cur = vm_ref.heap.shapes.get(shape_id).proto;
        let mut depth = 0u32;
        while cur != INVALID_OBJ && depth < 64 {
            let Some(pobj) = vm_ref.heap.objects.get(cur as usize) else {
                return false;
            };
            if matches!(
                pobj.kind,
                ObjKind::Proxy | ObjKind::ModuleNamespace | ObjKind::TypedArray
            ) {
                return false;
            }
            if (pobj.flags & FLAG_IS_PROTO) == 0 {
                return false;
            }
            if !vm_ref.heap.accessors.is_empty() && vm_ref.heap.accessors.contains_key(&(cur, atom))
            {
                return false;
            }
            if vm_ref.heap.shapes.get(pobj.shape).lookup(atom).is_some() {
                return false;
            }
            cur = vm_ref.heap.shapes.get(pobj.shape).proto;
            depth += 1;
        }
        depth < 64
    }

    extern "C" fn loop_get_prop_fill_ic(
        vm: *mut Vm,
        obj: u64,
        ic_idx: u32,
        site: u64,
        cell_ptr: *mut LoopPropIcCell,
    ) -> u64 {
        let res = jit_helpers::jit_get_prop_at(vm, obj, ic_idx, site);
        if res == JIT_EXCEPTION_BITS {
            return res;
        }
        let vm_ref = unsafe { &mut *vm };
        vm_ref.strings_ptr = vm_ref.heap.strings.as_ptr();
        let val = Value::from_bits(obj);
        let chunk_idx = (site >> 32) as usize;
        let atom = vm_ref.program.chunks[chunk_idx].prop_ics[ic_idx as usize].atom;
        let is_special = matches!(atom, atoms::LENGTH | atoms::NAME | atoms::SIZE);
        let cell = unsafe { &mut *cell_ptr };

        if val.is_str() {
            if atom != atoms::LENGTH && resolve_str_proto_clean(vm_ref, atom) {
                cell.str_val = res;
                cell.str_epoch = vm_ref.ic_valid_epoch;
            }
            return res;
        }

        if let Some(oid) = val.as_obj_id() {
            let hdr = vm_ref.heap.objects[oid as usize];
            if (hdr.kind as u8) < (ObjKind::Proxy as u8)
                && !vm_ref.heap.shapes.get(hdr.shape).has_own_accessor
            {
                if !vm_ref.heap.accessors.is_empty()
                    && vm_ref.heap.accessors.contains_key(&(oid, atom))
                {
                    return res;
                }
                if let Some(slot) = vm_ref.heap.shapes.get(hdr.shape).lookup(atom) {
                    if !is_special || hdr.kind == ObjKind::Plain {
                        let enc = if (slot as usize) < INLINE_SLOTS {
                            16u32 + (slot as u32) * 8
                        } else {
                            0x8000_0000 | (((slot as usize) - INLINE_SLOTS) as u32 * 8)
                        };
                        cell.insert_mru(hdr.shape, enc, u32::MAX, 0);
                        vm_ref.record_prop_stub(hdr.kind, hdr.shape, atom, slot, oid, oid);
                    }
                } else if !is_special {
                    if let Some((proto_oid, slot)) =
                        resolve_proto_slot_clean(vm_ref, hdr.shape, atom)
                    {
                        let enc = 0x4000_0000 | (slot as u32);
                        let epoch = vm_ref.proto_epoch;
                        cell.insert_mru(hdr.shape, enc, proto_oid, epoch);
                        vm_ref.record_prop_stub(hdr.kind, hdr.shape, atom, slot, proto_oid, oid);
                    } else if res == Value::UNDEFINED.bits()
                        && !vm_ref.interner.resolve(atom).starts_with("__kodra_priv_")
                        && vm_ref.proto_chain_is_clean_missing(oid, atom)
                    {
                        let epoch = vm_ref.proto_epoch;
                        cell.insert_mru(hdr.shape, 0x4000_0000, PROP_STUB_MISSING, epoch);
                        if vm_ref.missing_stub_enabled {
                            vm_ref.record_prop_stub_missing(hdr.kind, hdr.shape, atom);
                        }
                    }
                }
            }
        }
        res
    }

    extern "C" fn loop_set_prop_fill_ic(
        vm: *mut Vm,
        obj: u64,
        val: u64,
        ic_idx: u32,
        site: u64,
        cell_ptr: *mut LoopSetPropIcCell,
    ) -> u64 {
        let pre_info = {
            let vm_ref = unsafe { &*vm };
            Value::from_bits(obj).as_obj_id().and_then(|oid| {
                let hdr = vm_ref.heap.objects.get(oid as usize)?;
                (hdr.kind == ObjKind::Plain && (hdr.flags & SET_PROP_FORBIDDEN_FLAGS) == 0)
                    .then_some((oid, hdr.shape))
            })
        };
        let res = jit_helpers::jit_set_prop_at(vm, obj, val, ic_idx, site);
        if res == JIT_EXCEPTION_BITS {
            return res;
        }
        let vm_ref = unsafe { &mut *vm };
        vm_ref.strings_ptr = vm_ref.heap.strings.as_ptr();
        let Some((oid, old_shape)) = pre_info else {
            return res;
        };
        let hdr = vm_ref.heap.objects[oid as usize];
        if hdr.kind != ObjKind::Plain || (hdr.flags & SET_PROP_FORBIDDEN_FLAGS) != 0 {
            return res;
        }
        let chunk_idx = (site >> 32) as usize;
        let atom = vm_ref.program.chunks[chunk_idx].prop_ics[ic_idx as usize].atom;
        if !vm_ref.heap.accessors.is_empty() && vm_ref.heap.accessors.contains_key(&(oid, atom)) {
            return res;
        }
        let cell = unsafe { &mut *cell_ptr };
        if hdr.shape == old_shape {
            if let Some(slot) = vm_ref.heap.shapes.get(hdr.shape).lookup(atom) {
                let enc = if (slot as usize) < INLINE_SLOTS {
                    16u32 + (slot as u32) * 8
                } else {
                    0x8000_0000 | (((slot as usize) - INLINE_SLOTS) as u32 * 8)
                };
                cell.insert_mru(old_shape, old_shape, enc, 0);
            }
        } else {
            let old_sh = vm_ref.heap.shapes.get(old_shape);
            let new_sh = vm_ref.heap.shapes.get(hdr.shape);
            if old_sh.proto == new_sh.proto
                && old_sh.lookup(atom).is_none()
                && old_sh.prop_order.len() + 1 == new_sh.prop_order.len()
            {
                if let Some(slot) = new_sh.lookup(atom) {
                    if (slot as usize) < INLINE_SLOTS
                        && (slot as usize) == old_sh.prop_order.len()
                        && hdr.slot_len == (slot as u16) + 1
                        && proto_chain_clean_for_transition(vm_ref, old_shape, atom)
                    {
                        let enc = 0x4000_0000 | (16u32 + (slot as u32) * 8);
                        cell.insert_mru(old_shape, hdr.shape, enc, vm_ref.proto_epoch);
                    }
                }
            }
        }
        res
    }

    extern "C" fn loop_array_is_array_method(vm: *mut Vm, _this: u64, arg0: u64) -> u64 {
        jit_array_is_array_fast(vm, arg0)
    }

    extern "C" fn loop_object_keys_method(vm: *mut Vm, _this: u64, arg0: u64) -> u64 {
        jit_object_keys_fast(vm, arg0)
    }

    extern "C" fn loop_object_entries_method(vm: *mut Vm, _this: u64, arg0: u64) -> u64 {
        jit_object_entries_fast(vm, arg0)
    }

    extern "C" fn loop_reflect_own_keys_method(vm: *mut Vm, _this: u64, arg0: u64) -> u64 {
        jit_reflect_own_keys_fast(vm, arg0)
    }

    #[cold]
    extern "C" fn loop_call_ic_resolve_native(
        vm: *const Vm,
        cell_ptr: *mut LoopCallIcCell,
        callee_bits: u64,
        packed_meta: u32,
    ) -> u32 {
        let cell = unsafe { &mut *cell_ptr };
        if cell.mega != 0 {
            return 0;
        }
        let Some(oid) = Value::from_bits(callee_bits).as_obj_id() else {
            return 0;
        };
        let vm_ref = unsafe { &*vm };
        let hdr = unsafe { *vm_ref.heap.objects.get_unchecked(oid as usize) };
        if hdr.kind != ObjKind::NativeFn {
            return 0;
        }
        let is_method = (packed_meta >> 8) != 0;
        let argc = (packed_meta & 0xFF) as u8;
        let hit: Option<usize> = if is_method {
            match argc {
                0 => {
                    if oid == vm_ref.orig_array_pop_oid {
                        Some(jit_array_pop_fast as *const () as usize)
                    } else if oid == vm_ref.orig_str_char_code_at_oid {
                        Some(jit_str_char_code_at_method_fast as *const () as usize)
                    } else if oid == vm_ref.orig_str_slice_oid {
                        Some(jit_str_slice2_fast as *const () as usize)
                    } else {
                        None
                    }
                }
                1 => {
                    if oid == vm_ref.orig_array_push_oid {
                        Some(jit_array_push1_fast as *const () as usize)
                    } else if oid == vm_ref.orig_regexp_test_oid {
                        Some(jit_regexp_test_fast as *const () as usize)
                    } else if oid == vm_ref.orig_regexp_exec_oid {
                        Some(jit_regexp_exec_fast as *const () as usize)
                    } else if oid == vm_ref.orig_str_char_code_at_oid {
                        Some(jit_str_char_code_at_method_fast as *const () as usize)
                    } else if oid == vm_ref.orig_map_get_oid {
                        Some(jit_map_get_fast as *const () as usize)
                    } else if oid == vm_ref.orig_map_has_oid {
                        Some(jit_map_has_fast as *const () as usize)
                    } else if oid == vm_ref.orig_set_has_oid {
                        Some(jit_set_has_fast as *const () as usize)
                    } else if oid == vm_ref.orig_set_add_oid {
                        Some(jit_set_add_fast as *const () as usize)
                    } else if oid == vm_ref.orig_str_slice_oid {
                        Some(jit_str_slice2_fast as *const () as usize)
                    } else if oid == vm_ref.orig_str_index_of_oid {
                        Some(jit_str_index_of_from_fast as *const () as usize)
                    } else if oid == vm_ref.orig_str_starts_with_oid {
                        Some(jit_str_starts_with_pos_fast as *const () as usize)
                    } else if oid == vm_ref.orig_array_is_array_oid {
                        Some(loop_array_is_array_method as *const () as usize)
                    } else if oid == vm_ref.orig_object_keys_oid {
                        Some(loop_object_keys_method as *const () as usize)
                    } else if oid == vm_ref.orig_object_entries_oid {
                        Some(loop_object_entries_method as *const () as usize)
                    } else if oid == vm_ref.orig_reflect_own_keys_oid {
                        Some(loop_reflect_own_keys_method as *const () as usize)
                    } else {
                        None
                    }
                }
                2 => {
                    if oid == vm_ref.orig_map_set_oid {
                        Some(jit_map_set_fast as *const () as usize)
                    } else if oid == vm_ref.orig_str_slice_oid {
                        Some(jit_str_slice2_fast as *const () as usize)
                    } else if oid == vm_ref.orig_str_index_of_oid {
                        Some(jit_str_index_of_from_fast as *const () as usize)
                    } else if oid == vm_ref.orig_str_starts_with_oid {
                        Some(jit_str_starts_with_pos_fast as *const () as usize)
                    } else {
                        None
                    }
                }
                _ => None,
            }
        } else if argc == 1 {
            if oid == vm_ref.orig_array_is_array_oid {
                Some(jit_array_is_array_fast as *const () as usize)
            } else if oid == vm_ref.orig_object_keys_oid {
                Some(jit_object_keys_fast as *const () as usize)
            } else if oid == vm_ref.orig_object_entries_oid {
                Some(jit_object_entries_fast as *const () as usize)
            } else if oid == vm_ref.orig_reflect_own_keys_oid {
                Some(jit_reflect_own_keys_fast as *const () as usize)
            } else {
                None
            }
        } else {
            None
        };

        if let Some(fn_addr) = hit {
            cell.insert_mru(
                vm_ref.heap.total_gc_runs as u64,
                callee_bits,
                fn_addr as u64,
                u32::MAX,
                CALL_IC_FLAG_NATIVE,
            );
            return 1;
        }
        0
    }

    extern "C" fn loop_load_str_const_cached(
        vm: *mut Vm,
        chunk_idx: u32,
        const_idx: u32,
        cell_ptr: *mut LoopStrConstCell,
    ) -> u64 {
        let bits = jit_helpers::jit_load_const(vm, chunk_idx, const_idx);
        let vm_ref = unsafe { &*vm };
        let cell = unsafe { &mut *cell_ptr };
        cell.val_bits = bits;
        cell.gc_gen = vm_ref.heap.total_gc_runs as u64;
        bits
    }

    extern "C" fn loop_get_str_elem_fill_ic(
        vm: *const Vm,
        obj_bits: u64,
        key_bits: u64,
        cell_ptr: *mut LoopStrElemIcCell,
    ) -> u64 {
        let vm_ref = unsafe { &*vm };
        let Some(oid) = Value::from_bits(obj_bits).as_obj_id() else {
            return Value::EMPTY.bits();
        };
        let Some(sid) = Value::from_bits(key_bits).as_str_id() else {
            return Value::EMPTY.bits();
        };
        let hdr = vm_ref.heap.objects[oid as usize];
        if hdr.kind != ObjKind::Plain
            || (hdr.flags & FLAG_HAS_OWN_META) != 0
            || vm_ref.heap.shapes.get(hdr.shape).has_own_accessor
        {
            return Value::EMPTY.bits();
        }
        let s = vm_ref.heap.str_ref(sid);
        let Some(atom) = vm_ref.interner.lookup(s) else {
            return Value::EMPTY.bits();
        };
        if !vm_ref.heap.accessors.is_empty() && vm_ref.heap.accessors.contains_key(&(oid, atom)) {
            return Value::EMPTY.bits();
        }
        let Some(slot) = vm_ref.heap.shapes.get(hdr.shape).lookup(atom) else {
            return Value::EMPTY.bits();
        };
        if (slot as usize) < INLINE_SLOTS {
            let cell = unsafe { &mut *cell_ptr };
            let cur_gc = vm_ref.heap.total_gc_runs as u64;
            if cell.gc_gen != cur_gc {
                cell.entries = [LoopStrElemIcCell::EMPTY_ENTRY; 3];
                cell.gc_gen = cur_gc;
            }
            cell.entries[2] = cell.entries[1];
            cell.entries[1] = cell.entries[0];
            cell.entries[0] = LoopStrElemIcEntry {
                shape_id: hdr.shape,
                str_id: sid,
                byte_off: 16u32 + (slot as u32) * 8,
                _pad: 0,
            };
            return hdr.inline_slots[slot as usize].bits();
        }
        let ov_idx = (slot as usize) - INLINE_SLOTS;
        if hdr.overflow != NO_OVERFLOW {
            if let Some(ov) = vm_ref.heap.overflow_slots.get(hdr.overflow as usize) {
                if let Some(&v) = ov.get(ov_idx) {
                    let cell = unsafe { &mut *cell_ptr };
                    let cur_gc = vm_ref.heap.total_gc_runs as u64;
                    if cell.gc_gen != cur_gc {
                        cell.entries = [LoopStrElemIcCell::EMPTY_ENTRY; 3];
                        cell.gc_gen = cur_gc;
                    }
                    cell.entries[2] = cell.entries[1];
                    cell.entries[1] = cell.entries[0];
                    cell.entries[0] = LoopStrElemIcEntry {
                        shape_id: hdr.shape,
                        str_id: sid,
                        byte_off: 0x8000_0000 | ((ov_idx as u32) * 8),
                        _pad: 0,
                    };
                    return v.bits();
                }
            }
        }
        Value::EMPTY.bits()
    }

    extern "C" fn loop_set_str_elem_fill_ic(
        vm: *mut Vm,
        obj_bits: u64,
        key_bits: u64,
        val_bits: u64,
        cell_ptr: *mut LoopSetStrElemIcCell,
    ) -> u64 {
        {
            let vm_ref = unsafe { &*vm };
            let cell = unsafe { &*cell_ptr };
            if cell.valid_epoch == vm_ref.ic_valid_epoch && cell.entries[2].shape_id != u32::MAX {
                let res = jit_helpers::jit_set_elem(vm, obj_bits, key_bits, val_bits);
                let vm_mut = unsafe { &mut *vm };
                vm_mut.strings_ptr = vm_mut.heap.strings.as_ptr();
                return res;
            }
        }
        let pre_info = {
            let vm_ref = unsafe { &*vm };
            Value::from_bits(obj_bits).as_obj_id().and_then(|oid| {
                let sid = Value::from_bits(key_bits).as_str_id()?;
                let hdr = vm_ref.heap.objects.get(oid as usize)?;
                (hdr.kind == ObjKind::Plain
                    && (hdr.flags & SET_PROP_FORBIDDEN_FLAGS) == 0
                    && !vm_ref.heap.shapes.get(hdr.shape).has_own_accessor)
                    .then_some((oid, hdr.shape, sid))
            })
        };
        let res = jit_helpers::jit_set_elem(vm, obj_bits, key_bits, val_bits);
        if res == JIT_EXCEPTION_BITS {
            return res;
        }
        let vm_ref = unsafe { &mut *vm };
        vm_ref.strings_ptr = vm_ref.heap.strings.as_ptr();
        let Some((oid, old_shape, sid)) = pre_info else {
            return res;
        };
        let hdr = vm_ref.heap.objects[oid as usize];
        if hdr.kind != ObjKind::Plain
            || (hdr.flags & SET_PROP_FORBIDDEN_FLAGS) != 0
            || vm_ref.heap.shapes.get(hdr.shape).has_own_accessor
        {
            return res;
        }
        let s = vm_ref.heap.str_ref(sid);
        if s == "__proto__" {
            return res;
        }
        let Some(atom) = vm_ref.interner.lookup(s) else {
            return res;
        };
        if !vm_ref.heap.accessors.is_empty() && vm_ref.heap.accessors.contains_key(&(oid, atom)) {
            return res;
        }
        let cell = unsafe { &mut *cell_ptr };
        if hdr.shape == old_shape {
            if let Some(slot) = vm_ref.heap.shapes.get(hdr.shape).lookup(atom) {
                let enc = if (slot as usize) < INLINE_SLOTS {
                    16u32 + (slot as u32) * 8
                } else {
                    0x8000_0000 | (((slot as usize) - INLINE_SLOTS) as u32 * 8)
                };
                cell.insert_mru(vm_ref.ic_valid_epoch, old_shape, sid, enc, old_shape);
            }
        } else {
            let old_sh = vm_ref.heap.shapes.get(old_shape);
            let new_sh = vm_ref.heap.shapes.get(hdr.shape);
            if old_sh.proto == new_sh.proto
                && old_sh.lookup(atom).is_none()
                && old_sh.prop_order.len() + 1 == new_sh.prop_order.len()
            {
                if let Some(slot) = new_sh.lookup(atom) {
                    if (slot as usize) < INLINE_SLOTS
                        && (slot as usize) == old_sh.prop_order.len()
                        && hdr.slot_len == (slot as u16) + 1
                        && proto_chain_clean_for_transition(vm_ref, old_shape, atom)
                    {
                        let enc = 0x4000_0000 | (16u32 + (slot as u32) * 8);
                        cell.insert_mru(vm_ref.ic_valid_epoch, old_shape, sid, enc, hdr.shape);
                    }
                }
            }
        }
        res
    }

    #[cold]
    extern "C" fn loop_resolve_obj_lit_shape(
        vm: *mut Vm,
        chunk_idx: u32,
        site_idx: u32,
        count: u32,
        cell_ptr: *mut LoopObjLitIcCell,
    ) -> u32 {
        let vm_ref = unsafe { &mut *vm };
        let count_u = count as usize;
        if count_u > INLINE_SLOTS {
            return u32::MAX;
        }
        let Some(site) = vm_ref
            .program
            .chunks
            .get(chunk_idx as usize)
            .and_then(|c| c.obj_sites.get(site_idx as usize))
        else {
            return u32::MAX;
        };
        if site.keys.len() != count_u {
            return u32::MAX;
        }
        let mut shape = site.cached_shape_id;
        if shape == u32::MAX {
            let keys = site.keys.clone();
            shape = vm_ref
                .heap
                .shapes
                .shape_for_keys(vm_ref.heap.object_proto, &keys);
            vm_ref.program.chunks[chunk_idx as usize].obj_sites[site_idx as usize].cached_shape_id =
                shape;
        }
        let sh = vm_ref.heap.shapes.get(shape);
        let keys = &vm_ref.program.chunks[chunk_idx as usize].obj_sites[site_idx as usize].keys;
        if sh.has_own_accessor
            || sh.proto != vm_ref.heap.object_proto
            || sh.prop_order.len() != count_u
        {
            return u32::MAX;
        }
        for (i, &k) in keys.iter().enumerate() {
            if sh.lookup(k) != Some(i as u16) {
                return u32::MAX;
            }
        }
        unsafe {
            (*cell_ptr).shape = shape;
        }
        shape
    }

    extern "C" fn loop_create_closure_arrow_no_uv(vm: *mut Vm, target_chunk: u32) -> u64 {
        let vm_ref = unsafe { &mut *vm };
        let oid = vm_ref.heap.alloc_closure(target_chunk, Vec::new());
        vm_ref.objects_ptr = vm_ref.heap.objects.as_ptr();
        vm_ref.objects_len = vm_ref.heap.objects.len();
        vm_ref.closure_headers_ptr = vm_ref.heap.closure_headers.as_ptr();
        vm_ref.poll_jit_gc_request();
        Value::from_obj_id(oid).bits()
    }

    extern "C" fn loop_create_closure_outer_uv(vm: *mut Vm, target_chunk: u32) -> u64 {
        let vm_ref = unsafe { &mut *vm };
        let tch = &vm_ref.program.chunks[target_chunk as usize];
        let no_proto_init = (tch.is_arrow || tch.is_method)
            && !tch.is_generator
            && !tch.is_async
            && tch.fn_length == tch.param_count;
        let mut uvs = Vec::with_capacity(tch.upvalues.len());
        for &d in &tch.upvalues {
            debug_assert!(!d.is_local && !vm_ref.jit_closure_uv_ptr.is_null());
            uvs.push(unsafe { *vm_ref.jit_closure_uv_ptr.add(d.index as usize) });
        }
        let oid = vm_ref.heap.alloc_closure(target_chunk, uvs);
        if no_proto_init {
            vm_ref.objects_ptr = vm_ref.heap.objects.as_ptr();
            vm_ref.objects_len = vm_ref.heap.objects.len();
            vm_ref.closure_headers_ptr = vm_ref.heap.closure_headers.as_ptr();
            vm_ref.poll_jit_gc_request();
        } else {
            vm_ref.init_closure_proto(oid, target_chunk as usize);
            vm_ref.sync_jit_ptrs();
        }
        Value::from_obj_id(oid).bits()
    }

    extern "C" fn loop_define_prop(
        vm: *mut Vm,
        obj: u64,
        val: u64,
        chunk_idx: u32,
        ic_idx: u32,
        flags: u32,
    ) -> u64 {
        let vm = unsafe { &mut *vm };
        let atom = vm.program.chunks[chunk_idx as usize].prop_ics[ic_idx as usize].atom;
        if let Some(oid) = Value::from_bits(obj).as_obj_id() {
            if flags == 1
                && vm.interner.resolve(atom).starts_with("__kodra_priv_")
                && (vm.heap.get_own_prop(oid, atom).is_some()
                    || vm.heap.accessors.contains_key(&(oid, atom)))
            {
                let err = vm
                    .throw_type_error("Cannot initialize private field twice on the same object");
                vm.sync_jit_ptrs();
                return fail(vm, err);
            }
            if !vm.heap.accessors.is_empty() && vm.heap.remove_accessor(oid, atom).is_some() {
                vm.heap.maybe_clear_obj_accessor(oid);
            }
            vm.heap.set_own_prop(oid, atom, Value::from_bits(val));
            vm.note_proto_mutation(oid);
            vm.sync_jit_ptrs();
        }
        0
    }

    extern "C" fn loop_set_global(
        vm: *mut Vm,
        atom_raw: u32,
        val_bits: u64,
        is_strict: u32,
    ) -> u64 {
        let vm_ref = unsafe { &mut *vm };
        let atom = Atom(atom_raw);
        let val = Value::from_bits(val_bits);
        let g = vm_ref.global_obj;
        if g != INVALID_OBJ && !vm_ref.heap.accessors.is_empty() {
            if let Some(acc) = vm_ref.heap.accessors.get(&(g, atom)).cloned() {
                if let Some(setter) = acc.setter {
                    let r = vm_ref.call_value(setter, Value::from_obj_id(g), &[val]);
                    vm_ref.sync_jit_ptrs();
                    return match r {
                        Ok(_) => 0,
                        Err(e) => fail(vm_ref, e),
                    };
                }
                if acc.getter.is_some() {
                    if is_strict != 0 {
                        let name = vm_ref.interner.resolve(atom).to_owned();
                        let err = vm_ref.throw_type_error(format!(
                            "Cannot set property '{name}' which has only a getter"
                        ));
                        vm_ref.sync_jit_ptrs();
                        return fail(vm_ref, err);
                    }
                    return 0;
                }
            }
        }
        if is_strict != 0 {
            let exists = vm_ref.get_global(atom).is_some()
                || (g != INVALID_OBJ && vm_ref.heap.get_prop_chain(g, atom).is_some());
            if !exists {
                let name = vm_ref.interner.resolve(atom).to_owned();
                let err = vm_ref.throw_reference_error(format!("{name} is not defined"));
                vm_ref.sync_jit_ptrs();
                return fail(vm_ref, err);
            }
        }
        jit_helpers::jit_set_global(vm, atom_raw, val_bits);
        vm_ref.sync_jit_ptrs();
        0
    }

    extern "C" fn loop_define_global_hoist(vm: *mut Vm, atom_raw: u32) {
        let vm_ref = unsafe { &mut *vm };
        let atom = Atom(atom_raw);
        let g = vm_ref.global_obj;
        let has_on_obj = g != INVALID_OBJ
            && (vm_ref.heap.get_own_prop(g, atom).is_some()
                || vm_ref.heap.accessors.contains_key(&(g, atom)));
        if vm_ref.get_global(atom).is_none() && !has_on_obj {
            jit_helpers::jit_set_global(vm, atom_raw, Value::UNDEFINED.bits());
            vm_ref.sync_jit_ptrs();
        }
    }

    extern "C" fn loop_lt_checked(vm: *mut Vm, a: u64, b: u64) -> i32 {
        let vm = unsafe { &mut *vm };
        match vm.try_lt_values(Value::from_bits(a), Value::from_bits(b)) {
            Ok(f) => {
                vm.sync_jit_ptrs();
                i32::from(f)
            }
            Err(e) => {
                vm.sync_jit_ptrs();
                vm.pending_exception_bits = e.bits();
                -1
            }
        }
    }

    extern "C" fn loop_lte_checked(vm: *mut Vm, a: u64, b: u64) -> i32 {
        let vm = unsafe { &mut *vm };
        match vm.try_lte_values(Value::from_bits(a), Value::from_bits(b)) {
            Ok(f) => {
                vm.sync_jit_ptrs();
                i32::from(f)
            }
            Err(e) => {
                vm.sync_jit_ptrs();
                vm.pending_exception_bits = e.bits();
                -1
            }
        }
    }

    extern "C" fn loop_gt_checked(vm: *mut Vm, a: u64, b: u64) -> i32 {
        let vm = unsafe { &mut *vm };
        match vm.try_gt_values(Value::from_bits(a), Value::from_bits(b)) {
            Ok(f) => {
                vm.sync_jit_ptrs();
                i32::from(f)
            }
            Err(e) => {
                vm.sync_jit_ptrs();
                vm.pending_exception_bits = e.bits();
                -1
            }
        }
    }

    extern "C" fn loop_gte_checked(vm: *mut Vm, a: u64, b: u64) -> i32 {
        let vm = unsafe { &mut *vm };
        match vm.try_gte_values(Value::from_bits(a), Value::from_bits(b)) {
            Ok(f) => {
                vm.sync_jit_ptrs();
                i32::from(f)
            }
            Err(e) => {
                vm.sync_jit_ptrs();
                vm.pending_exception_bits = e.bits();
                -1
            }
        }
    }

    extern "C" fn loop_eq_checked(vm: *mut Vm, a: u64, b: u64) -> i32 {
        let vm = unsafe { &mut *vm };
        let av = Value::from_bits(a);
        let bv = Value::from_bits(b);
        if av.is_obj() ^ bv.is_obj() {
            match vm.try_abstract_eq(av, bv) {
                Ok(f) => {
                    vm.sync_jit_ptrs();
                    i32::from(f)
                }
                Err(e) => {
                    vm.sync_jit_ptrs();
                    vm.pending_exception_bits = e.bits();
                    -1
                }
            }
        } else {
            i32::from(vm.abstract_eq(av, bv))
        }
    }

    extern "C" fn loop_bit_op(vm: *mut Vm, op: u32, a_bits: u64, b_bits: u64) -> u64 {
        let vm = unsafe { &mut *vm };
        let av = Value::from_bits(a_bits);
        let bv = Value::from_bits(b_bits);

        if op == 6 {
            if let Some(aid) = av.as_bigint_id() {
                let ba = vm.heap.bigints[aid as usize].clone();
                let res = if vm.heap.max_bigint_bits != 0 {
                    ba.bitnot_limit(vm.heap.max_bigint_bits)
                        .map_err(|_| "Maximum BigInt size exceeded")
                } else {
                    ba.bitnot()
                };
                let out = match res {
                    Ok(bi) => Value::from_bigint_id(vm.heap.alloc_bigint(bi)).bits(),
                    Err(msg) => {
                        let err = vm.throw_range_error(msg);
                        fail(vm, err)
                    }
                };
                vm.sync_jit_ptrs();
                return out;
            }
            let res = vm.try_to_i32(av);
            vm.sync_jit_ptrs();
            return match res {
                Ok(i) => Value::from_int(!i).bits(),
                Err(e) => fail(vm, e),
            };
        }

        if av.is_bigint() || bv.is_bigint() {
            let (Some(aid), Some(bid)) = (av.as_bigint_id(), bv.as_bigint_id()) else {
                let err = vm
                    .throw_type_error("Cannot mix BigInt and other types, use explicit conversions");
                vm.sync_jit_ptrs();
                return fail(vm, err);
            };
            if op == 5 {
                let err =
                    vm.throw_type_error("BigInts have no unsigned right shift, use >> instead");
                vm.sync_jit_ptrs();
                return fail(vm, err);
            }
            let ba = vm.heap.bigints[aid as usize].clone();
            let bb = vm.heap.bigints[bid as usize].clone();
            let lim = vm.heap.max_bigint_bits;
            let res = match op {
                0 => {
                    if lim != 0 {
                        ba.bitand_limit(&bb, lim)
                            .map_err(|_| "Maximum BigInt size exceeded")
                    } else {
                        ba.bitand(&bb)
                    }
                }
                1 => {
                    if lim != 0 {
                        ba.bitor_limit(&bb, lim)
                            .map_err(|_| "Maximum BigInt size exceeded")
                    } else {
                        ba.bitor(&bb)
                    }
                }
                2 => {
                    if lim != 0 {
                        ba.bitxor_limit(&bb, lim)
                            .map_err(|_| "Maximum BigInt size exceeded")
                    } else {
                        ba.bitxor(&bb)
                    }
                }
                3 => {
                    if lim != 0 {
                        ba.shl_checked_limit(&bb, lim)
                            .map_err(|_| "Maximum BigInt size exceeded")
                    } else {
                        ba.shl_checked(&bb)
                    }
                }
                4 => {
                    if lim != 0 {
                        ba.shr_checked_limit(&bb, lim)
                            .map_err(|_| "Maximum BigInt size exceeded")
                    } else {
                        ba.shr_checked(&bb)
                    }
                }
                _ => unreachable!(),
            };
            let out = match res {
                Ok(bi) => Value::from_bigint_id(vm.heap.alloc_bigint(bi)).bits(),
                Err(msg) => {
                    let err = vm.throw_range_error(msg);
                    fail(vm, err)
                }
            };
            vm.sync_jit_ptrs();
            return out;
        }

        let a_i32 = match vm.try_to_i32(av) {
            Ok(i) => i,
            Err(e) => {
                vm.sync_jit_ptrs();
                return fail(vm, e);
            }
        };
        let b_i32 = match vm.try_to_i32(bv) {
            Ok(i) => i,
            Err(e) => {
                vm.sync_jit_ptrs();
                return fail(vm, e);
            }
        };
        vm.sync_jit_ptrs();
        let out = match op {
            0 => Value::from_int(a_i32 & b_i32),
            1 => Value::from_int(a_i32 | b_i32),
            2 => Value::from_int(a_i32 ^ b_i32),
            3 => Value::from_int(a_i32.wrapping_shl((b_i32 as u32) & 0x1F)),
            4 => Value::from_int(a_i32.wrapping_shr((b_i32 as u32) & 0x1F)),
            5 => {
                let r = (a_i32 as u32).wrapping_shr((b_i32 as u32) & 0x1F);
                if r <= i32::MAX as u32 {
                    Value::from_int(r as i32)
                } else {
                    Value::from_f64(r as f64)
                }
            }
            _ => unreachable!(),
        };
        out.bits()
    }

    extern "C" fn loop_to_number(vm: *mut Vm, val_bits: u64, is_numeric: u32) -> u64 {
        let vm = unsafe { &mut *vm };
        let v = Value::from_bits(val_bits);
        if is_numeric != 0 && (v.is_number() || v.is_bigint()) {
            return val_bits;
        }
        let res = vm.try_to_number(v);
        vm.sync_jit_ptrs();
        match res {
            Ok(n) => Value::from_number(n).bits(),
            Err(e) => fail(vm, e),
        }
    }

    extern "C" fn loop_add_slow(vm: *mut Vm, a: u64, b: u64) -> u64 {
        let res = jit_helpers::jit_add(vm, a, b);
        let vm_ref = unsafe { &mut *vm };
        vm_ref.strings_ptr = vm_ref.heap.strings.as_ptr();
        res
    }

    extern "C" fn loop_concat_str(vm: *mut Vm, vals_ptr: *const u64, count: u32) -> u64 {
        let res = jit_helpers::jit_concat_str(vm, vals_ptr, count);
        let vm_ref = unsafe { &mut *vm };
        vm_ref.strings_ptr = vm_ref.heap.strings.as_ptr();
        res
    }

    #[cold]
    extern "C" fn loop_throw_stack_overflow(vm: *mut Vm) -> u64 {
        let vm = unsafe { &mut *vm };
        let err = vm.throw_range_error("Maximum call stack size exceeded");
        vm.sync_jit_ptrs();
        fail(vm, err)
    }

    #[cold]
    extern "C" fn loop_throw_const_assign(vm: *mut Vm) -> u64 {
        let vm = unsafe { &mut *vm };
        let err = vm.throw_type_error("Assignment to constant variable.");
        vm.sync_jit_ptrs();
        fail(vm, err)
    }

    #[cold]
    extern "C" fn loop_throw_tdz(vm: *mut Vm) -> u64 {
        let vm = unsafe { &mut *vm };
        let err = vm.throw_reference_error("Cannot access variable before initialization");
        vm.sync_jit_ptrs();
        fail(vm, err)
    }

    #[cold]
    extern "C" fn loop_record_call_feedback(
        vm: *mut Vm,
        caller_chunk: u32,
        pc: u32,
        callee_chunk: u32,
        recv_val: u64,
    ) {
        let vm_ref = unsafe { &mut *vm };
        let recv_shape = Value::from_bits(recv_val)
            .as_obj_id()
            .and_then(|oid| vm_ref.heap.objects.get(oid as usize))
            .map(|o| o.shape)
            .unwrap_or(u32::MAX);
        vm_ref.record_call_feedback(caller_chunk as usize, pc, callee_chunk, recv_shape);
    }

    // ========================================================================
    // Pass 1: O(N) Eligibility, Loop-Weighted Pinning, Int32 & TAG_U48 Analysis
    // ========================================================================

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum PinRepr {
        /// Holds full 64-bit NaN-boxed `Value` (or `TAG_U48` if `may_be_u48[vreg]`).
        Boxed,
        /// Holds raw 32-bit signed `i32` zero-extended in low 32 bits (`upper 32 bits == 0`).
        /// Proven 100% sound: never overflows `i32`, never undefined/float/BigInt.
        UnboxedI32,
    }

    #[derive(Clone, Copy, Debug)]
    struct PinnedSlot {
        vreg: u16,
        hw: Reg,
        repr: PinRepr,
    }

    struct LoopPlan {
        frame_regs: usize,
        pinned: [Option<PinnedSlot>; 3],
        pinned_len: usize,
        /// O(1) lookup `vreg -> Option<(Reg, PinRepr)>`
        pin_map: Vec<Option<(Reg, PinRepr)>>,
        /// Registers that may hold internal `TAG_U48` values (must canonicalize on escape/slow paths).
        may_be_u48: Vec<bool>,
        any_u48: bool,
        /// Per-PC proven intra-block constant `i32` for `ins.b` on bitwise ops (zero tag check!).
        rhs_const_i32: Vec<Option<i32>>,
    }

    #[inline(always)]
    fn jump_target(ins: Instr) -> Option<usize> {
        match ins.op {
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
        }
    }

    fn analyze_chunk(vm: &Vm, chunk: &Chunk) -> Result<LoopPlan, &'static str> {
        if chunk.is_async {
            return Err("async_function");
        }
        if chunk.is_generator {
            return Err("generator");
        }
        if chunk.is_class_ctor {
            return Err("class_ctor");
        }
        if chunk.is_derived_ctor {
            return Err("derived_ctor");
        }
        if chunk.has_rest_param {
            return Err("rest_param");
        }
        if chunk.uses_arguments {
            return Err("uses_arguments");
        }
        if chunk.code.is_empty() {
            return Err("empty_chunk");
        }
        let code_len = chunk.code.len();
        if code_len > MAX_CODE_LEN {
            return Err("chunk_too_large");
        }
        let frame_regs = (chunk.max_regs as usize).max(chunk.param_count as usize);
        if frame_regs > MAX_LOOP_REGS {
            return Err("too_many_regs");
        }

        // ---- Eligibility + loop-span difference array (single O(N) scan) ----
        let mut loop_diff = vec![0i32; code_len + 1];
        let mut is_jump_target = vec![false; code_len];
        let mut loop_spans: Vec<(usize, usize)> = Vec::new();
        let mut first_target = code_len;
        let mut first_branch = code_len;

        for (pc, &ins) in chunk.code.iter().enumerate() {
            match ins.op {
                Op::PushHandler | Op::PopHandler | Op::EndFinally => {
                    return Err("exception_handler");
                }
                Op::Yield | Op::YieldStar => return Err("generator_op"),
                Op::Await | Op::WrapPromise => return Err("async_op"),
                Op::DynamicImport | Op::LoadImportMeta => return Err("module_op"),
                Op::LoadSuperProto => return Err("super_proto"),
                Op::LoadSuperCtor => {
                    // Allow pure let/const TDZ & named-fn-expr scalar sub-ops (`2|5|6|9|13|20`);
                    // reject actual `super()` / `with` sub-ops.
                    if !matches!(ins.flags, 2 | 5 | 6 | 9 | 13 | 20) {
                        return Err("super_or_with_op");
                    }
                }
                Op::CreateClass | Op::DefineMethod => return Err("class_op"),
                Op::LoadArguments => return Err("uses_arguments"),
                Op::CloseUpvalues => return Err("close_upvalues"),
                Op::ForInKeys | Op::IterInit | Op::IterNext | Op::IterClose => {
                    return Err("iter_op");
                }
                Op::ArraySpread | Op::ObjectSpread | Op::CallSpread | Op::ConstructSpread => {
                    return Err("spread_op");
                }
                Op::LoadConst => {
                    if (ins.get_u32() as usize) >= chunk.consts.len() {
                        return Err("bad_const_idx");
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
                Op::GetProp | Op::SetProp | Op::DefineProp | Op::DeleteProp => {
                    if (ins.b as usize) >= chunk.prop_ics.len() {
                        return Err("bad_prop_ic");
                    }
                }
                Op::NewObjectLiteral => {
                    if (ins.a as usize) >= chunk.obj_sites.len() {
                        return Err("bad_obj_site");
                    }
                }
                Op::CreateClosure => {
                    let target = ins.get_u32() as usize;
                    let Some(tch) = vm.program.chunks.get(target) else {
                        return Err("bad_closure_chunk");
                    };
                    for u in &tch.upvalues {
                        if u.is_local {
                            return Err("captures_local");
                        }
                        if (u.index as usize) >= chunk.upvalues.len() {
                            return Err("bad_closure_upvalue");
                        }
                    }
                }
                Op::Return | Op::ReturnUndefined | Op::Throw => {
                    if first_branch == code_len {
                        first_branch = pc;
                    }
                }
                _ => {}
            }

            if let Some(target) = jump_target(ins) {
                if target >= code_len {
                    return Err("bad_jump_target");
                }
                is_jump_target[target] = true;
                if target < first_target {
                    first_target = target;
                }
                if first_branch == code_len {
                    first_branch = pc;
                }
                if target <= pc {
                    loop_diff[target] += 1;
                    loop_diff[pc + 1] -= 1;
                    loop_spans.push((target, pc));
                }
            }
        }

        let has_loops = !loop_spans.is_empty();
        let mut loop_depth = vec![0u32; code_len];
        let mut cur_depth = 0i32;
        for pc in 0..code_len {
            cur_depth += loop_diff[pc];
            loop_depth[pc] = cur_depth.max(0) as u32;
        }

        // ---- Loop-weighted register access frequency + def/use & write-kind stats ----
        let n_regs = frame_regs.max(1);
        let mut weights = vec![0u32; n_regs];
        let mut write_count = vec![0u32; n_regs];
        let mut single_load_int: Vec<Option<i32>> = vec![None; n_regs];
        let mut load_int_all_nonneg = vec![true; n_regs];
        let mut inc_count = vec![0u32; n_regs];
        let mut inc_pc_slot = vec![0usize; n_regs];
        let mut has_unsafe_write = vec![false; n_regs];
        let mut has_super_tdz_use = vec![false; n_regs];

        // Entry straight-line def-before-use + intra-block constant & def-before-use tracking:
        let entry_end = first_target.min(first_branch.saturating_add(1)).min(code_len);
        let mut entry_def_before_use = vec![false; n_regs];
        let mut entry_read_before_def = vec![false; n_regs];
        let mut def_in_block = vec![false; n_regs];
        let mut may_read_undef = vec![false; n_regs];
        let mut cur_const_i32: Vec<Option<i32>> = vec![None; n_regs];
        let mut lhs_const_i32: Vec<Option<i32>> = vec![None; code_len];
        let mut rhs_const_i32: Vec<Option<i32>> = vec![None; code_len];

        #[inline(always)]
        fn touch_read(
            r: u16,
            w: u32,
            in_entry: bool,
            weights: &mut [u32],
            entry_def: &[bool],
            entry_read: &mut [bool],
            def_in_block: &[bool],
            may_read_undef: &mut [bool],
        ) {
            let idx = r as usize;
            if idx < weights.len() {
                weights[idx] = weights[idx].saturating_add(w);
                if in_entry && !entry_def[idx] {
                    entry_read[idx] = true;
                }
                if !def_in_block[idx] && !entry_def[idx] {
                    may_read_undef[idx] = true;
                }
            }
        }

        #[inline(always)]
        fn touch_write(
            r: u16,
            w: u32,
            in_entry: bool,
            weights: &mut [u32],
            write_count: &mut [u32],
            entry_def: &mut [bool],
            entry_read: &[bool],
            def_in_block: &mut [bool],
        ) {
            let idx = r as usize;
            if idx < weights.len() {
                weights[idx] = weights[idx].saturating_add(w);
                write_count[idx] = write_count[idx].saturating_add(1);
                if in_entry && !entry_read[idx] {
                    entry_def[idx] = true;
                }
                def_in_block[idx] = true;
            }
        }

        for (pc, &ins) in chunk.code.iter().enumerate() {
            if is_jump_target[pc] {
                cur_const_i32.fill(None);
                def_in_block.fill(false);
            }
            if matches!(
                ins.op,
                Op::BitAnd | Op::BitOr | Op::BitXor | Op::Shl | Op::Shr | Op::Ushr
            ) {
                if (ins.a as usize) < n_regs {
                    lhs_const_i32[pc] = cur_const_i32[ins.a as usize];
                }
                if (ins.b as usize) < n_regs {
                    rhs_const_i32[pc] = cur_const_i32[ins.b as usize];
                }
            }
            let w: u32 = match loop_depth[pc] {
                0 => 1,
                1 => 16,
                _ => 64,
            };
            let in_entry = pc < entry_end;

            // Check reads FIRST (before writes in same instruction, e.g. `Add r, r, i` or `Inc r`)
            match ins.op {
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
                | Op::Jump
                | Op::ReturnUndefined => {}
                Op::LoadSuperCtor => match ins.flags {
                    2 | 5 => {}
                    6 => {}
                    9 | 13 | 20 => {
                        touch_read(
                            ins.a,
                            w,
                            in_entry,
                            &mut weights,
                            &entry_def_before_use,
                            &mut entry_read_before_def,
                            &def_in_block,
                            &mut may_read_undef,
                        );
                        if (ins.a as usize) < n_regs {
                            has_super_tdz_use[ins.a as usize] = true;
                        }
                    }
                    _ => {}
                },
                Op::Move
                | Op::AddIntImm
                | Op::Neg
                | Op::ToNumber
                | Op::Not
                | Op::BitNot
                | Op::Typeof
                | Op::GetProp
                | Op::DeleteProp
                | Op::GetLength
                | Op::SetUpvalue
                | Op::RequireObjectCoercible
                | Op::Return
                | Op::Throw => {
                    touch_read(
                        ins.a,
                        w,
                        in_entry,
                        &mut weights,
                        &entry_def_before_use,
                        &mut entry_read_before_def,
                        &def_in_block,
                        &mut may_read_undef,
                    );
                }
                Op::SetGlobal
                | Op::DefineGlobal
                | Op::JumpIfFalse
                | Op::JumpIfTrue
                | Op::JumpIfNullish
                | Op::JumpIfNotNullish => {
                    touch_read(
                        ins.dst,
                        w,
                        in_entry,
                        &mut weights,
                        &entry_def_before_use,
                        &mut entry_read_before_def,
                        &def_in_block,
                        &mut may_read_undef,
                    );
                }
                Op::Inc | Op::Dec => {
                    touch_read(
                        ins.dst,
                        w,
                        in_entry,
                        &mut weights,
                        &entry_def_before_use,
                        &mut entry_read_before_def,
                        &def_in_block,
                        &mut may_read_undef,
                    );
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
                | Op::DeleteElem => {
                    touch_read(
                        ins.a,
                        w,
                        in_entry,
                        &mut weights,
                        &entry_def_before_use,
                        &mut entry_read_before_def,
                        &def_in_block,
                        &mut may_read_undef,
                    );
                    touch_read(
                        ins.b,
                        w,
                        in_entry,
                        &mut weights,
                        &entry_def_before_use,
                        &mut entry_read_before_def,
                        &def_in_block,
                        &mut may_read_undef,
                    );
                }
                Op::LtJumpFalse
                | Op::LteJumpFalse
                | Op::GtJumpFalse
                | Op::GteJumpFalse
                | Op::StrictEqJumpFalse
                | Op::StrictNeqJumpFalse
                | Op::SetProp
                | Op::DefineProp
                | Op::ArrayPush => {
                    touch_read(
                        ins.dst,
                        w,
                        in_entry,
                        &mut weights,
                        &entry_def_before_use,
                        &mut entry_read_before_def,
                        &def_in_block,
                        &mut may_read_undef,
                    );
                    touch_read(
                        ins.a,
                        w,
                        in_entry,
                        &mut weights,
                        &entry_def_before_use,
                        &mut entry_read_before_def,
                        &def_in_block,
                        &mut may_read_undef,
                    );
                }
                Op::SetElem | Op::DefineComputedProp => {
                    touch_read(
                        ins.dst,
                        w,
                        in_entry,
                        &mut weights,
                        &entry_def_before_use,
                        &mut entry_read_before_def,
                        &def_in_block,
                        &mut may_read_undef,
                    );
                    touch_read(
                        ins.a,
                        w,
                        in_entry,
                        &mut weights,
                        &entry_def_before_use,
                        &mut entry_read_before_def,
                        &def_in_block,
                        &mut may_read_undef,
                    );
                    touch_read(
                        ins.b,
                        w,
                        in_entry,
                        &mut weights,
                        &entry_def_before_use,
                        &mut entry_read_before_def,
                        &def_in_block,
                        &mut may_read_undef,
                    );
                }
                Op::NewObjectLiteral => {
                    for i in 0..ins.flags as u16 {
                        touch_read(
                            ins.b + i,
                            w,
                            in_entry,
                            &mut weights,
                            &entry_def_before_use,
                            &mut entry_read_before_def,
                            &def_in_block,
                            &mut may_read_undef,
                        );
                    }
                }
                Op::NewArray | Op::ConcatStr => {
                    for i in 0..ins.b {
                        touch_read(
                            ins.a + i,
                            w,
                            in_entry,
                            &mut weights,
                            &entry_def_before_use,
                            &mut entry_read_before_def,
                            &def_in_block,
                            &mut may_read_undef,
                        );
                    }
                }
                Op::Call | Op::Construct => {
                    touch_read(
                        ins.a,
                        w,
                        in_entry,
                        &mut weights,
                        &entry_def_before_use,
                        &mut entry_read_before_def,
                        &def_in_block,
                        &mut may_read_undef,
                    );
                    for i in 0..ins.flags as u16 {
                        touch_read(
                            ins.b + i,
                            w,
                            in_entry,
                            &mut weights,
                            &entry_def_before_use,
                            &mut entry_read_before_def,
                            &def_in_block,
                            &mut may_read_undef,
                        );
                    }
                }
                Op::CallThis => {
                    touch_read(
                        ins.a,
                        w,
                        in_entry,
                        &mut weights,
                        &entry_def_before_use,
                        &mut entry_read_before_def,
                        &def_in_block,
                        &mut may_read_undef,
                    );
                    touch_read(
                        ins.b,
                        w,
                        in_entry,
                        &mut weights,
                        &entry_def_before_use,
                        &mut entry_read_before_def,
                        &def_in_block,
                        &mut may_read_undef,
                    );
                    for i in 0..ins.flags as u16 {
                        touch_read(
                            ins.b + 1 + i,
                            w,
                            in_entry,
                            &mut weights,
                            &entry_def_before_use,
                            &mut entry_read_before_def,
                            &def_in_block,
                            &mut may_read_undef,
                        );
                    }
                }
                _ => {}
            }

            // Record writes & classify `i32` safety
            let written_reg: Option<u16> = match ins.op {
                Op::Move
                | Op::LoadUndefined
                | Op::LoadNull
                | Op::LoadBool
                | Op::LoadInt
                | Op::LoadConst
                | Op::LoadThis
                | Op::GetGlobal
                | Op::TypeofGlobal
                | Op::GetUpvalue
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
                | Op::NewObject
                | Op::NewObjectLiteral
                | Op::NewArray
                | Op::GetProp
                | Op::DeleteProp
                | Op::GetElem
                | Op::DeleteElem
                | Op::GetLength
                | Op::CreateClosure
                | Op::Call
                | Op::CallThis
                | Op::Construct
                | Op::ConcatStr => Some(ins.dst),
                Op::LoadSuperCtor if matches!(ins.flags, 2 | 5 | 9 | 13 | 20) => Some(ins.dst),
                _ => None,
            };

            if let Some(d) = written_reg {
                let di = d as usize;
                if di >= n_regs {
                    return Err("reg_out_of_bounds");
                }
                // `LoadSuperCtor(flags=5)` (`LoadEmpty`) is a TDZ init emitted right before `LoadInt`
                // for `let`/`const`: do NOT mark `entry_def_before_use` on `LoadEmpty`, and ignore it
                // as an unsafe write ONLY if `d` is never inspected by TDZ checks and is defined by a
                // real write in the entry block!
                if ins.op == Op::LoadSuperCtor && ins.flags == 5 {
                    weights[di] = weights[di].saturating_add(w);
                    cur_const_i32[di] = None;
                    if !in_entry {
                        has_unsafe_write[di] = true;
                    }
                    continue;
                }
                touch_write(
                    d,
                    w,
                    in_entry,
                    &mut weights,
                    &mut write_count,
                    &mut entry_def_before_use,
                    &entry_read_before_def,
                    &mut def_in_block,
                );
                match ins.op {
                    Op::LoadInt => {
                        let imm = ins.get_i32();
                        cur_const_i32[di] = Some(imm);
                        if write_count[di] == 1 {
                            single_load_int[di] = Some(imm);
                        } else {
                            single_load_int[di] = None;
                        }
                        if imm < 0 || imm == i32::MAX {
                            load_int_all_nonneg[di] = false;
                        }
                    }
                    Op::Move
                    | Op::BitAnd
                    | Op::BitOr
                    | Op::BitXor
                    | Op::Shl
                    | Op::Shr
                    | Op::Ushr
                    | Op::BitNot => {
                        cur_const_i32[di] = None;
                        single_load_int[di] = None;
                    }
                    Op::Inc => {
                        cur_const_i32[di] = None;
                        single_load_int[di] = None;
                        inc_count[di] += 1;
                        inc_pc_slot[di] = pc;
                    }
                    _ => {
                        cur_const_i32[di] = None;
                        single_load_int[di] = None;
                        has_unsafe_write[di] = true;
                    }
                }
            }
            if matches!(
                ins.op,
                Op::Jump | Op::Return | Op::ReturnUndefined | Op::Throw
            ) {
                cur_const_i32.fill(None);
                def_in_block.fill(false);
            }
        }

        // ---- Sound `always_i32` fixed-point inference (<= 4 passes, < 2 µs) ----
        let param_cnt = chunk.param_count as usize;
        let mut const_i32: Vec<Option<i32>> = vec![None; n_regs];
        let mut always_i32 = vec![false; n_regs];
        for r in param_cnt..n_regs {
            if write_count[r] == 1 {
                if let Some(imm) = single_load_int[r] {
                    const_i32[r] = Some(imm);
                }
            }
            if write_count[r] > 0
                && !has_unsafe_write[r]
                && !has_super_tdz_use[r]
                && !may_read_undef[r]
            {
                always_i32[r] = true;
            }
        }
        // Single-def `LoadInt` temps inside loops (not in entry block, e.g. `13`, `17`, `5` in PRNG)
        // are always written by `LoadInt` right before their use: mark them `always_i32` for
        // RHS operand proofs (never pinned as UnboxedI32 unless `entry_def_before_use`!).
        let mut is_pure_i32_src = always_i32.clone();
        for r in param_cnt..n_regs {
            if const_i32[r].is_some() && !has_unsafe_write[r] && !has_super_tdz_use[r] {
                is_pure_i32_src[r] = true;
            }
        }

        // Check bounded `Inc` eligibility for any candidate `r`:
        // `r` may use `Inc` ONLY if `inc_count[r] == 1`, `load_int_all_nonneg[r]`, NO other ops
        // besides `LoadInt` + `Inc`, and the `Inc` lives inside a loop `[hdr..=back]` headed by
        // `LtJumpFalse { dst: r, a: bound, b: exit }` with `exit > back` and `is_pure_i32_src[bound]`!
        let mut inc_bound_reg: Vec<Option<u16>> = vec![None; n_regs];
        for r in param_cnt..n_regs {
            if !always_i32[r] || inc_count[r] == 0 {
                continue;
            }
            if inc_count[r] != 1 || !load_int_all_nonneg[r] {
                always_i32[r] = false;
                continue;
            }
            let ipc = inc_pc_slot[r];
            let mut found_bound: Option<u16> = None;
            // Verify every write to `r` is ONLY `LoadInt` or that single `Inc`
            let mut only_init_and_inc = true;
            for (pc, &ins) in chunk.code.iter().enumerate() {
                if ins.op == Op::LoadSuperCtor && ins.flags == 5 && ins.dst as usize == r {
                    continue;
                }
                let is_w = match ins.op {
                    Op::LoadInt | Op::Inc => ins.dst as usize == r,
                    Op::Move
                    | Op::BitAnd
                    | Op::BitOr
                    | Op::BitXor
                    | Op::Shl
                    | Op::Shr
                    | Op::Ushr
                    | Op::BitNot => {
                        if ins.dst as usize == r {
                            only_init_and_inc = false;
                        }
                        false
                    }
                    _ => false,
                };
                if is_w && ins.op == Op::Inc && pc != ipc {
                    only_init_and_inc = false;
                }
            }
            if only_init_and_inc {
                // Find the innermost loop containing `ipc` and verify a dominating `LtJumpFalse r, bound -> exit`
                // directly between `hdr` and `ipc` with no intervening jumps into `(hdr..=ipc)`.
                for &(hdr, back) in &loop_spans {
                    if hdr <= ipc && ipc <= back {
                        // Scan straight-line header `[hdr..ipc]` for `LtJumpFalse r, bound -> exit > back`
                        for hpc in hdr..ipc {
                            let hins = chunk.code[hpc];
                            if hins.op == Op::LtJumpFalse
                                && hins.dst as usize == r
                                && (hins.b as usize) > back
                            {
                                found_bound = Some(hins.a);
                                break;
                            }
                            if jump_target(hins).is_some() {
                                break;
                            }
                        }
                    }
                }
            }
            if let Some(breg) = found_bound {
                inc_bound_reg[r] = Some(breg);
            } else {
                always_i32[r] = false;
            }
        }

        // Fixed-point refinement for `always_i32` & `is_pure_i32_src`
        for _ in 0..4 {
            let mut changed = false;
            for (pc, &ins) in chunk.code.iter().enumerate() {
                let d = ins.dst as usize;
                if d >= n_regs || !always_i32[d] {
                    continue;
                }
                let ok = match ins.op {
                    Op::LoadInt => true,
                    Op::LoadSuperCtor if ins.flags == 5 => true,
                    Op::Move => (ins.a as usize) < n_regs && is_pure_i32_src[ins.a as usize],
                    Op::BitAnd | Op::BitOr | Op::BitXor | Op::Shl | Op::Shr => {
                        // ECMA-262 theorem: if AT LEAST ONE operand is non-BigInt `i32`, result
                        // can NEVER be BigInt — always `i32` or throws TypeError!
                        let a_ok = ((ins.a as usize) < n_regs && is_pure_i32_src[ins.a as usize])
                            || lhs_const_i32[pc].is_some();
                        let b_ok = ((ins.b as usize) < n_regs && is_pure_i32_src[ins.b as usize])
                            || rhs_const_i32[pc].is_some();
                        a_ok || b_ok
                    }
                    Op::BitNot => (ins.a as usize) < n_regs && is_pure_i32_src[ins.a as usize],
                    Op::Ushr => {
                        let a_ok = ((ins.a as usize) < n_regs && is_pure_i32_src[ins.a as usize])
                            || lhs_const_i32[pc].is_some();
                        let b_shift_pos = rhs_const_i32[pc].is_some_and(|k| (k & 31) >= 1)
                            || ((ins.b as usize) < n_regs
                                && const_i32[ins.b as usize].is_some_and(|k| (k & 31) >= 1));
                        a_ok && b_shift_pos
                    }
                    Op::Inc => inc_bound_reg[d]
                        .is_some_and(|br| (br as usize) < n_regs && is_pure_i32_src[br as usize]),
                    _ => false,
                };
                if !ok {
                    always_i32[d] = false;
                    is_pure_i32_src[d] = const_i32[d].is_some();
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        // ---- Pick top 3 hottest registers to pin into `Rbp`, `R14`, `R15` ----
        let mut ranked: Vec<(u32, u16)> = weights
            .iter()
            .enumerate()
            .filter_map(|(r, &w)| (w > 0 && r < frame_regs).then_some((w, r as u16)))
            .collect();
        // Sort descending by weight, deterministic tie-break by lower virtual reg index
        ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        let mut pinned: [Option<PinnedSlot>; 3] = [None; 3];
        let mut pin_map: Vec<Option<(Reg, PinRepr)>> = vec![None; n_regs];
        let pinned_len = ranked.len().min(3);
        for slot_idx in 0..pinned_len {
            let vreg = ranked[slot_idx].1;
            let hw = PINNED_HW_REGS[slot_idx];
            let repr = if always_i32[vreg as usize] {
                PinRepr::UnboxedI32
            } else {
                PinRepr::Boxed
            };
            pinned[slot_idx] = Some(PinnedSlot { vreg, hw, repr });
            pin_map[vreg as usize] = Some((hw, repr));
        }

        // ---- Sound `may_be_u48` propagation (only enabled when loops exist!) ----
        let mut may_be_u48 = vec![false; n_regs];
        if has_loops {
            for &ins in &chunk.code {
                if matches!(ins.op, Op::Add | Op::Inc | Op::AddIntImm) {
                    let d = ins.dst as usize;
                    if d < n_regs && pin_map[d].is_none_or(|(_, r)| r != PinRepr::UnboxedI32) {
                        may_be_u48[d] = true;
                    }
                }
            }
            for _ in 0..4 {
                let mut changed = false;
                for &ins in &chunk.code {
                    let propagates = matches!(ins.op, Op::Move | Op::ToNumber)
                        || (ins.op == Op::LoadSuperCtor && matches!(ins.flags, 9 | 20));
                    if propagates {
                        let d = ins.dst as usize;
                        let a = ins.a as usize;
                        if d < n_regs
                            && a < n_regs
                            && may_be_u48[a]
                            && !may_be_u48[d]
                            && pin_map[d].is_none_or(|(_, r)| r != PinRepr::UnboxedI32)
                        {
                            may_be_u48[d] = true;
                            changed = true;
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
        }
        let any_u48 = may_be_u48.iter().any(|&b| b);

        Ok(LoopPlan {
            frame_regs,
            pinned,
            pinned_len,
            pin_map,
            may_be_u48,
            any_u48,
            rhs_const_i32,
        })
    }

    // ========================================================================
    // Pass 2: Single-Pass Direct x86-64 Machine Code Emitter
    // ========================================================================

    #[inline(always)]
    const fn align_up(v: usize, align: usize) -> usize {
        (v + (align - 1)) & !(align - 1)
    }

    /// Returns the smallest `n >= min_bytes` with `n % 16 == 8` so that after pushing 6
    /// callee-saved registers (`Rsp % 16 == 8`) and subtracting `n`, `Rsp % 16 == 0`!
    #[inline(always)]
    const fn align_frame_8mod16(min_bytes: usize) -> usize {
        let a = (min_bytes + 7) & !15;
        if a + 8 >= min_bytes {
            a + 8
        } else {
            a + 24
        }
    }

    #[inline(always)]
    const fn invert_cc(cc: Cc) -> Cc {
        match cc {
            Cc::O => Cc::No,
            Cc::No => Cc::O,
            Cc::B => Cc::Ae,
            Cc::Ae => Cc::B,
            Cc::E => Cc::Ne,
            Cc::Ne => Cc::E,
            Cc::Be => Cc::A,
            Cc::A => Cc::Be,
            Cc::S => Cc::Ns,
            Cc::Ns => Cc::S,
            Cc::L => Cc::Ge,
            Cc::Ge => Cc::L,
            Cc::Le => Cc::G,
            Cc::G => Cc::Le,
        }
    }

    struct LoopEmitter<'a> {
        a: Assembler,
        chunk_idx: usize,
        chunk: &'a Chunk,
        plan: LoopPlan,
        regs_off: i32,
        frame_bytes: i32,
        max_direct_depth: usize,
        epilogue_lbl: Label,
        exc_lbl: Label,
        stack_ovf_lbl: Label,
        pc_labels: Vec<Label>,
        prop_arena_ptr: *mut LoopPropIcCell,
        prop_arena_idx: usize,
        prop_arena_len: usize,
        set_arena_ptr: *mut LoopSetPropIcCell,
        set_arena_idx: usize,
        set_arena_len: usize,
        call_arena_ptr: *mut LoopCallIcCell,
        call_arena_idx: usize,
        call_arena_len: usize,
        str_const_cells: &'a mut Vec<Box<LoopStrConstCell>>,
        str_elem_ics: &'a mut Vec<Box<LoopStrElemIcCell>>,
        set_str_elem_ics: &'a mut Vec<Box<LoopSetStrElemIcCell>>,
        obj_lit_ics: &'a mut Vec<Box<LoopObjLitIcCell>>,
        instanceof_ics: &'a mut Vec<Box<InstanceofIcCell>>,
        construct_ics: &'a mut Vec<Box<ConstructIcCell>>,
        vm: &'a Vm,
    }

    impl<'a> LoopEmitter<'a> {
        #[inline(always)]
        fn site_val(&self, pc: usize) -> u64 {
            ((self.chunk_idx as u64) << 32) | (pc as u64)
        }

        #[inline(always)]
        fn pin_of(&self, reg: u16) -> Option<(Reg, PinRepr)> {
            self.plan.pin_map.get(reg as usize).copied().flatten()
        }

        #[inline(always)]
        fn is_unboxed_i32(&self, reg: u16) -> Option<Reg> {
            match self.pin_of(reg) {
                Some((hw, PinRepr::UnboxedI32)) => Some(hw),
                _ => None,
            }
        }

        #[inline(always)]
        fn is_pinned_boxed(&self, reg: u16) -> Option<Reg> {
            match self.pin_of(reg) {
                Some((hw, PinRepr::Boxed)) => Some(hw),
                _ => None,
            }
        }

        #[inline(always)]
        fn may_be_u48(&self, reg: u16) -> bool {
            self.plan
                .may_be_u48
                .get(reg as usize)
                .copied()
                .unwrap_or(false)
        }

        #[inline(always)]
        fn reload_objs_ptr(&mut self) {
            self.a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
        }

        #[inline(always)]
        fn check_exc(&mut self, reg: Reg) {
            debug_assert!(reg != Reg::Rcx);
            self.a.mov_r_imm64(Reg::Rcx, JIT_EXCEPTION_BITS);
            self.a.cmp_rr(reg, Reg::Rcx);
            self.a.jcc(Cc::E, self.exc_lbl);
        }

        /// Box zero-extended 32-bit int in `src` into `dst` (`dst = TAG_INT | src`).
        #[inline(always)]
        fn box_int_zext(&mut self, dst: Reg, src: Reg) {
            debug_assert!(dst != src);
            self.a.mov_r_imm64(dst, TAG_INT);
            self.a.or_rr(dst, src);
        }

        /// Convert `reg` from internal `TAG_U48` (`>= 0xFFFF_0000_0000_0000`) to exact IEEE-754
        /// `f64` NaN-boxed `Value` in-place via out-of-line cold conversion (when called from hot
        /// code) or inline (when already in cold code).
        fn emit_canon_u48_hot(&mut self, reg: Reg, scratch: Reg) {
            debug_assert!(reg != scratch);
            let fix = self.a.create_label();
            let ok = self.a.create_label();
            self.a.mov_r_imm64(scratch, TAG_U48);
            self.a.cmp_rr(reg, scratch);
            self.a.jcc(Cc::Ae, fix);
            self.a.bind_label(ok);

            self.a.enter_cold();
            self.a.bind_label(fix);
            self.a.shl_ri(reg, 16);
            self.a.shr_ri(reg, 16);
            self.a.cvtsi2sd_xmm0_r64(reg);
            self.a.movq_r64_xmm0(reg);
            self.a.jmp(ok);
            self.a.leave_cold();
        }

        /// Inline `TAG_U48` canonicalization (safe to call inside `enter_cold()`!).
        fn emit_canon_u48_inline(&mut self, reg: Reg, scratch: Reg) {
            debug_assert!(reg != scratch);
            let ok = self.a.create_label();
            self.a.mov_r_imm64(scratch, TAG_U48);
            self.a.cmp_rr(reg, scratch);
            self.a.jcc(Cc::B, ok);
            self.a.shl_ri(reg, 16);
            self.a.shr_ri(reg, 16);
            self.a.cvtsi2sd_xmm0_r64(reg);
            self.a.movq_r64_xmm0(reg);
            self.a.bind_label(ok);
        }

        /// Load virtual register `reg` into scratch `dst` (boxed `Value`, possibly `TAG_U48`).
        fn load_reg_raw(&mut self, dst: Reg, reg: u16) {
            match self.pin_of(reg) {
                Some((hw, PinRepr::Boxed)) => self.a.mov_rr(dst, hw),
                Some((hw, PinRepr::UnboxedI32)) => {
                    self.a.mov_r_imm64(dst, TAG_INT);
                    self.a.or_rr(dst, hw);
                }
                None => self.a.mov_rm64(dst, Reg::R13, (reg as i32) * 8),
            }
        }

        /// Load virtual register `reg` into `dst`, guaranteed canonical JS `Value` (never `TAG_U48`).
        /// Safe in hot code (uses cold stub for `TAG_U48`).
        fn load_reg_canon(&mut self, dst: Reg, reg: u16, scratch: Reg) {
            self.load_reg_raw(dst, reg);
            if self.may_be_u48(reg) {
                self.emit_canon_u48_hot(dst, scratch);
            }
        }

        /// Store boxed `src` into virtual register `reg` (for non-`UnboxedI32` destinations).
        fn store_reg_raw(&mut self, reg: u16, src: Reg) {
            match self.pin_of(reg) {
                Some((hw, PinRepr::Boxed)) => self.a.mov_rr(hw, src),
                Some((hw, PinRepr::UnboxedI32)) => self.a.mov32_rr(hw, src),
                None => self.a.mov_mr64(Reg::R13, (reg as i32) * 8, src),
            }
        }

        /// Sync & canonicalize contiguous virtual register range `[base .. base + count]` into
        /// `[R13 + base*8 ..]` so it can be passed zero-copy as `*const u64` to calls/arrays/objects!
        /// Clobbers `RAX` and `RCX`.
        fn prepare_contiguous_range(&mut self, base: u16, count: usize) {
            for i in 0..count {
                let r = base + i as u16;
                match self.pin_of(r) {
                    Some((hw, PinRepr::Boxed)) => {
                        if self.may_be_u48(r) {
                            self.a.mov_rr(Reg::Rax, hw);
                            self.emit_canon_u48_hot(Reg::Rax, Reg::Rcx);
                            self.a.mov_mr64(Reg::R13, (r as i32) * 8, Reg::Rax);
                        } else {
                            self.a.mov_mr64(Reg::R13, (r as i32) * 8, hw);
                        }
                    }
                    Some((hw, PinRepr::UnboxedI32)) => {
                        self.a.mov_r_imm64(Reg::Rax, TAG_INT);
                        self.a.or_rr(Reg::Rax, hw);
                        self.a.mov_mr64(Reg::R13, (r as i32) * 8, Reg::Rax);
                    }
                    None => {
                        if self.may_be_u48(r) {
                            self.a.mov_rm64(Reg::Rax, Reg::R13, (r as i32) * 8);
                            self.emit_canon_u48_hot(Reg::Rax, Reg::Rcx);
                            self.a.mov_mr64(Reg::R13, (r as i32) * 8, Reg::Rax);
                        }
                    }
                }
            }
        }

        /// Flush all pinned registers (`Rbp`, `R14`, `R15`) into their shadow slots in `[R13]`
        /// (boxing `UnboxedI32` with `TAG_INT`). Clobbers `RCX` & `RDX`.
        fn flush_all_pinned_to_stack(&mut self) {
            for slot_opt in self.plan.pinned.iter().take(self.plan.pinned_len) {
                if let Some(slot) = *slot_opt {
                    let disp = (slot.vreg as i32) * 8;
                    match slot.repr {
                        PinRepr::Boxed => self.a.mov_mr64(Reg::R13, disp, slot.hw),
                        PinRepr::UnboxedI32 => {
                            self.a.mov_r_imm64(Reg::Rdx, TAG_INT);
                            self.a.or_rr(Reg::Rdx, slot.hw);
                            self.a.mov_mr64(Reg::R13, disp, Reg::Rdx);
                        }
                    }
                }
            }
        }

        // ---- Prologue & Epilogue ----

        fn emit_prologue(&mut self) {
            // SysV AMD64 entry: Rsp % 16 == 8.
            // Push 6 callee-saved regs (48B) -> Rsp % 16 == 8.
            // Subtract `frame_bytes` (frame_bytes % 16 == 8) -> Rsp % 16 == 0!
            self.a.push(Reg::Rbx);
            self.a.push(Reg::Rbp);
            self.a.push(Reg::R12);
            self.a.push(Reg::R13);
            self.a.push(Reg::R14);
            self.a.push(Reg::R15);
            self.a.sub_ri(Reg::Rsp, self.frame_bytes);

            self.a.mov_rr(Reg::Rbx, Reg::Rdi); // vm_ptr
            self.a.mov_mr64(Reg::Rsp, SAVE_THIS_OFF, Reg::Rsi); // this_val
            self.a.lea(Reg::R13, Reg::Rsp, self.regs_off); // local_regs base
            // RDX = args_ptr, ECX = argc stay live until arg copy completes.

            // Initialize local_regs[0..frame_regs] = Value::UNDEFINED
            let n_regs = self.plan.frame_regs;
            self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
            if n_regs <= 8 {
                for i in 0..n_regs {
                    self.a.mov_mr64(Reg::R13, (i * 8) as i32, Reg::Rax);
                }
            } else {
                self.a.xor32_rr(Reg::R8, Reg::R8);
                let fill_lbl = self.a.create_label();
                self.a.bind_label(fill_lbl);
                self.a.mov_mr64_sib(Reg::R13, Reg::R8, 8, 0, Reg::Rax);
                self.a.add_ri(Reg::R8, 1);
                self.a.cmp_ri(Reg::R8, n_regs as i32);
                self.a.jcc(Cc::B, fill_lbl);
            }

            // Copy arguments 0..min(argc, param_count) into local_regs[0..param_count]
            let pc_count = self.chunk.param_count as usize;
            if pc_count > 0 {
                let args_done = self.a.create_label();
                let copy_loop = self.a.create_label();
                self.a.mov32_rr(Reg::R8, Reg::Rcx); // argc (u64)
                self.a.mov_r_imm32(Reg::R9, pc_count as u32);
                self.a.cmp_rr(Reg::R8, Reg::R9);
                self.a.cmovcc(Cc::A, Reg::R8, Reg::R9);
                self.a.test_rr(Reg::R8, Reg::R8);
                self.a.jcc(Cc::E, args_done);
                self.a.xor32_rr(Reg::R9, Reg::R9);
                self.a.bind_label(copy_loop);
                self.a.mov_rm64_sib(Reg::Rax, Reg::Rdx, Reg::R9, 8, 0);
                self.a.mov_mr64_sib(Reg::R13, Reg::R9, 8, 0, Reg::Rax);
                self.a.add_ri(Reg::R9, 1);
                self.a.cmp_rr(Reg::R9, Reg::R8);
                self.a.jcc(Cc::B, copy_loop);
                self.a.bind_label(args_done);
            }

            // Hydrate pinned registers (`Rbp`, `R14`, `R15`) from their initial values
            for slot_opt in self.plan.pinned.iter().take(self.plan.pinned_len) {
                if let Some(slot) = *slot_opt {
                    match slot.repr {
                        PinRepr::Boxed => {
                            if (slot.vreg as usize) < pc_count {
                                self.a
                                    .mov_rm64(slot.hw, Reg::R13, (slot.vreg as i32) * 8);
                            } else {
                                self.a.mov_r_imm64(slot.hw, Value::UNDEFINED.bits());
                            }
                        }
                        PinRepr::UnboxedI32 => {
                            // Guaranteed defined before use in entry block; zero-init cleanly.
                            self.a.xor32_rr(slot.hw, slot.hw);
                        }
                    }
                }
            }

            // Load cached vm.objects_ptr into R12
            self.reload_objs_ptr();
        }

        fn emit_tails(&mut self) {
            self.a.bind_label(self.stack_ovf_lbl);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a
                .call_abs(loop_throw_stack_overflow as *const () as usize);
            self.reload_objs_ptr();
            self.a.jmp(self.exc_lbl);

            self.a.bind_label(self.exc_lbl);
            self.a.mov_r_imm64(Reg::Rax, JIT_EXCEPTION_BITS);

            self.a.bind_label(self.epilogue_lbl);
            self.a.add_ri(Reg::Rsp, self.frame_bytes);
            self.a.pop(Reg::R15);
            self.a.pop(Reg::R14);
            self.a.pop(Reg::R13);
            self.a.pop(Reg::R12);
            self.a.pop(Reg::Rbp);
            self.a.pop(Reg::Rbx);
            self.a.ret();
        }

        // ---- Backedge Interrupt & GC Safepoint Checks ----

        fn emit_backedge_checks(&mut self, target_pc: usize) {
            // 1. Sandbox interrupt / fuel / timeout poll (cold stub out-of-line!)
            let do_int = self.a.create_label();
            let no_int = self.a.create_label();
            self.a
                .mov_rm64(Reg::Rax, Reg::Rbx, VM_INTERRUPT_WORD_PTR_OFF);
            self.a.cmp_m32_i(Reg::Rax, 0, 0);
            self.a.jcc(Cc::Ne, do_int);
            self.a.bind_label(no_int);

            self.a.enter_cold();
            self.a.bind_label(do_int);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_r_imm32(Reg::Rsi, 1);
            self.a
                .call_abs(jit_helpers::jit_check_interrupt as *const () as usize);
            self.reload_objs_ptr();
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::Ne, self.exc_lbl);
            self.a.jmp(no_int);
            self.a.leave_cold();

            // 2. Transient GC safepoint exit (cold stub out-of-line!)
            let do_gc = self.a.create_label();
            let no_gc = self.a.create_label();
            self.a.cmp_m8_i(Reg::Rbx, VM_GC_REQUESTED_OFF, 0);
            self.a.jcc(Cc::Ne, do_gc);
            self.a.bind_label(no_gc);

            self.a.enter_cold();
            self.a.bind_label(do_gc);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_r_imm32(Reg::Rsi, self.plan.frame_regs as u32);
            self.a.mov_r_imm32(Reg::Rdx, target_pc as u32);
            self.a
                .call_abs(jit_gc_safepoint_prepare as *const () as usize);
            self.a.test_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::E, no_gc);

            // Flush all pinned registers (`Rbp`/`R14`/`R15`) to `[R13]` before spilling!
            self.flush_all_pinned_to_stack();

            // Copy `frame_regs` boxed, canonicalized registers from `[R13]` -> `[RAX]`
            let n = self.plan.frame_regs;
            if n > 0 {
                self.a.xor32_rr(Reg::Rcx, Reg::Rcx);
                let spill_loop = self.a.create_label();
                self.a.bind_label(spill_loop);
                self.a.mov_rm64_sib(Reg::Rdx, Reg::R13, Reg::Rcx, 8, 0);
                if self.plan.any_u48 {
                    self.emit_canon_u48_inline(Reg::Rdx, Reg::R8);
                }
                self.a.mov_mr64_sib(Reg::Rax, Reg::Rcx, 8, 0, Reg::Rdx);
                self.a.add_ri(Reg::Rcx, 1);
                self.a.cmp_ri(Reg::Rcx, n as i32);
                self.a.jcc(Cc::B, spill_loop);
            }
            self.a.mov_r_imm64(Reg::Rax, JIT_GC_SAFEPOINT_BITS);
            self.a.jmp(self.epilogue_lbl);
            self.a.leave_cold();
        }

        fn emit_jump_to(&mut self, cur_pc: usize, target_pc: usize) {
            if target_pc <= cur_pc {
                self.emit_backedge_checks(target_pc);
            }
            self.a.jmp(self.pc_labels[target_pc]);
        }

        fn emit_jcc_to(&mut self, cc: Cc, cur_pc: usize, target_pc: usize) {
            if target_pc > cur_pc {
                self.a.jcc(cc, self.pc_labels[target_pc]);
            } else {
                let not_taken = self.a.create_label();
                self.a.jcc(invert_cc(cc), not_taken);
                self.emit_backedge_checks(target_pc);
                self.a.jmp(self.pc_labels[target_pc]);
                self.a.bind_label(not_taken);
            }
        }

        // ---- Shared Branch Helpers ----

        /// Evaluates truthiness of `RAX` (handles `TAG_U48` as truthy!) and jumps to
        /// `truthy_lbl` or `falsy_lbl`.
        fn emit_truthy_branch(&mut self, truthy_lbl: Label, falsy_lbl: Label) {
            let check_nz = self.a.create_label();
            let check_prim = self.a.create_label();
            let slow = self.a.create_label();

            self.a.mov_rr(Reg::Rcx, Reg::Rax);
            self.a.shr_ri(Reg::Rcx, 48);
            self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
            self.a.jcc(Cc::E, truthy_lbl);
            self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
            self.a.jcc(Cc::E, check_nz);
            self.a.cmp32_ri(Reg::Rcx, TAG_PRIM_HI);
            self.a.jcc(Cc::E, check_prim);
            self.a.cmp32_ri(Reg::Rcx, TAG_STR_HI);
            self.a.jcc(Cc::E, check_nz);
            self.a.cmp32_ri(Reg::Rcx, TAG_SYM_HI);
            self.a.jcc(Cc::E, truthy_lbl);
            if self.plan.any_u48 {
                // `TAG_U48` is always `> i32::MAX > 0`, so unconditionally truthy!
                self.a.cmp32_ri(Reg::Rcx, TAG_U48_HI);
                self.a.jcc(Cc::E, truthy_lbl);
            }
            self.a.jmp(slow);

            self.a.bind_label(check_nz);
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::Ne, truthy_lbl);
            self.a.jmp(falsy_lbl);

            self.a.bind_label(check_prim);
            self.a.cmp32_ri(Reg::Rax, 3);
            self.a.jcc(Cc::E, truthy_lbl);
            self.a.jmp(falsy_lbl);

            self.a.enter_cold();
            self.a.bind_label(slow);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_rr(Reg::Rsi, Reg::Rax);
            self.a
                .call_abs(jit_helpers::jit_is_truthy as *const () as usize);
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::Ne, truthy_lbl);
            self.a.jmp(falsy_lbl);
            self.a.leave_cold();
        }

        /// Evaluates `RAX === RDX` (`TAG_U48`-safe!), jumping to `eq_lbl` or `neq_lbl`.
        fn emit_strict_eq_branch(&mut self, eq_lbl: Label, neq_lbl: Label) {
            let not_same_bits = self.a.create_label();
            let diff_tags = self.a.create_label();
            let check_str = self.a.create_label();
            let slow = self.a.create_label();

            self.a.mov_rr(Reg::R8, Reg::Rax);
            self.a.shr_ri(Reg::R8, 48);
            self.a.mov_rr(Reg::R9, Reg::Rdx);
            self.a.shr_ri(Reg::R9, 48);

            self.a.cmp_rr(Reg::Rax, Reg::Rdx);
            self.a.jcc(Cc::Ne, not_same_bits);
            // Same bits: if tag >= TAG_INT_HI (incl. TAG_U48!), never NaN -> strictly equal!
            self.a.cmp32_ri(Reg::R8, TAG_INT_HI);
            self.a.jcc(Cc::Ae, eq_lbl);
            self.a.jmp(slow);

            self.a.bind_label(not_same_bits);
            self.a.cmp32_rr(Reg::R8, Reg::R9);
            self.a.jcc(Cc::Ne, diff_tags);

            // Same tag, different bits
            self.a.cmp32_ri(Reg::R8, TAG_STR_HI);
            self.a.jcc(Cc::E, check_str);
            self.a.cmp32_ri(Reg::R8, TAG_INT_HI);
            self.a.jcc(Cc::E, neq_lbl);
            self.a.cmp32_ri(Reg::R8, TAG_PRIM_HI);
            self.a.jcc(Cc::E, neq_lbl);
            self.a.cmp32_ri(Reg::R8, TAG_OBJ_HI);
            self.a.jcc(Cc::E, neq_lbl);
            self.a.cmp32_ri(Reg::R8, TAG_SYM_HI);
            self.a.jcc(Cc::E, neq_lbl);
            if self.plan.any_u48 {
                // Two distinct TAG_U48 values have distinct integer payloads -> strictly not equal!
                self.a.cmp32_ri(Reg::R8, TAG_U48_HI);
                self.a.jcc(Cc::E, neq_lbl);
            }
            self.a.jmp(slow);

            // Different tags: f64 / TAG_INT / TAG_U48 can equal each other across tags!
            self.a.bind_label(diff_tags);
            if self.plan.any_u48 {
                self.a.cmp32_ri(Reg::R8, TAG_U48_HI);
                self.a.jcc(Cc::E, slow);
                self.a.cmp32_ri(Reg::R9, TAG_U48_HI);
                self.a.jcc(Cc::E, slow);
            }
            self.a.cmp32_ri(Reg::R8, TAG_INT_HI);
            self.a.jcc(Cc::A, neq_lbl);
            self.a.cmp32_ri(Reg::R9, TAG_INT_HI);
            self.a.jcc(Cc::A, neq_lbl);
            self.a.jmp(slow);

            // Same tag == TAG_STR_HI, different sids: branchless 3-word inline JsStr compare!
            self.a.bind_label(check_str);
            let a_non_inline = self.a.create_label();
            self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_STRINGS_PTR_OFF);
            self.a.mov32_rr(Reg::R10, Reg::Rax);
            self.a.lea_sib(Reg::R10, Reg::R10, Reg::R10, 2, 0);
            self.a.shl_ri(Reg::R10, 3);
            self.a.add_rr(Reg::R10, Reg::Rcx);
            self.a.mov32_rr(Reg::R11, Reg::Rdx);
            self.a.lea_sib(Reg::R11, Reg::R11, Reg::R11, 2, 0);
            self.a.shl_ri(Reg::R11, 3);
            self.a.add_rr(Reg::R11, Reg::Rcx);

            self.a.movzx_rm8(Reg::R8, Reg::R10, 23);
            self.a.movzx_rm8(Reg::R9, Reg::R11, 23);
            self.a.cmp32_ri(Reg::R8, 0x97);
            self.a.jcc(Cc::A, a_non_inline);
            self.a.cmp32_ri(Reg::R9, 0x97);
            self.a.jcc(Cc::A, neq_lbl);

            self.a.mov_rm64(Reg::Rcx, Reg::R10, 0);
            self.a.mov_rm64(Reg::R8, Reg::R11, 0);
            self.a.xor_rr(Reg::Rcx, Reg::R8);
            self.a.mov_rm64(Reg::Rax, Reg::R10, 8);
            self.a.mov_rm64(Reg::R8, Reg::R11, 8);
            self.a.xor_rr(Reg::Rax, Reg::R8);
            self.a.or_rr(Reg::Rcx, Reg::Rax);
            self.a.mov_rm64(Reg::Rdx, Reg::R10, 16);
            self.a.mov_rm64(Reg::R8, Reg::R11, 16);
            self.a.xor_rr(Reg::Rdx, Reg::R8);
            self.a.or_rr(Reg::Rcx, Reg::Rdx);
            self.a.jcc(Cc::E, eq_lbl);
            self.a.jmp(neq_lbl);

            self.a.enter_cold();
            self.a.bind_label(a_non_inline);
            self.a.cmp32_ri(Reg::R9, 0x97);
            self.a.jcc(Cc::Be, neq_lbl);

            self.a.bind_label(slow);
            if self.plan.any_u48 {
                self.emit_canon_u48_inline(Reg::Rax, Reg::Rcx);
                self.emit_canon_u48_inline(Reg::Rdx, Reg::Rcx);
            }
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_rr(Reg::Rsi, Reg::Rax);
            self.a
                .call_abs(jit_helpers::jit_strict_eq as *const () as usize);
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::Ne, eq_lbl);
            self.a.jmp(neq_lbl);
            self.a.leave_cold();
        }

        // ---- Direct 2-Way CallIcCell Dispatch (JS-to-JS + 15 Native Built-ins!) ----

        fn emit_call(&mut self, pc: usize, is_method: bool, dst: u16, fn_reg: u16, b: u16, argc: u8) {
            let argc_u = argc as usize;
            let first_arg = if is_method { b + 1 } else { b };
            if argc_u > 0 {
                self.prepare_contiguous_range(first_arg, argc_u);
            }
            let args_disp = (first_arg as i32) * 8;

            if is_method {
                self.load_reg_canon(Reg::Rsi, b, Reg::Rcx);
                self.a.mov_mr64(Reg::Rsp, TMP_SLOT2_OFF, Reg::Rsi);
            } else {
                self.a.mov_r_imm64(Reg::Rsi, Value::UNDEFINED.bits());
            }
            self.load_reg_canon(Reg::Rax, fn_reg, Reg::Rcx);
            self.a.mov_mr64(Reg::Rsp, TMP_SLOT_OFF, Reg::Rax);

            debug_assert!(self.call_arena_idx < self.call_arena_len);
            let cell_ptr = unsafe { self.call_arena_ptr.add(self.call_arena_idx) } as usize;
            self.call_arena_idx += 1;

            let has_native = (is_method && argc <= 2) || (!is_method && argc == 1);
            let need_flag_check = is_method || has_native;

            let try_way1 = self.a.create_label();
            let try_way2 = self.a.create_label();
            let try_way3 = self.a.create_label();
            let ic_miss = self.a.create_label();
            let js_dispatch = self.a.create_label();
            let js_dispatch_have_fn = self.a.create_label();
            let slow_call = self.a.create_label();
            let after_call = self.a.create_label();
            let check_special_flag = if need_flag_check {
                Some(self.a.create_label())
            } else {
                None
            };
            let native_dispatch = if has_native {
                Some(self.a.create_label())
            } else {
                None
            };

            // Guard GC gen
            self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
            self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_TOTAL_GC_RUNS_OFF);
            self.a.cmp_rm64(Reg::Rcx, Reg::R8, 0);
            self.a.jcc(Cc::Ne, ic_miss);

            // Way 0 (MRU)
            self.a.cmp_rm64(Reg::Rax, Reg::R8, 8);
            self.a.jcc(Cc::Ne, try_way1);
            self.a.mov_rm32(Reg::R9, Reg::R8, 24);
            self.a.mov_rm64(Reg::R11, Reg::R8, 16);
            if let Some(spec_lbl) = check_special_flag {
                self.a.mov_rm32(Reg::Rdx, Reg::R8, 28);
                self.a.test32_rr(Reg::Rdx, Reg::Rdx);
                self.a.jcc(Cc::Ne, spec_lbl);
            }

            // Direct JS Closure dispatch
            self.a.bind_label(js_dispatch);
            self.a.mov_rm64(Reg::R10, Reg::Rbx, VM_JIT_ENTRIES_PTR_OFF);
            self.a.mov_rm64_sib(Reg::R10, Reg::R10, Reg::R9, 8, 0);
            self.a.test_rr(Reg::R10, Reg::R10);
            self.a.jcc(Cc::E, slow_call);

            self.a.bind_label(js_dispatch_have_fn);
            self.a
                .mov_rm64(Reg::Rcx, Reg::Rbx, VM_INTERRUPT_WORD_PTR_OFF);
            self.a.cmp_m32_i(Reg::Rcx, 0, 0);
            self.a.jcc(Cc::Ne, slow_call);

            self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_JIT_DEPTH_OFF);
            self.a
                .cmp_rm64(Reg::Rcx, Reg::Rbx, VM_EFFECTIVE_MAX_CALL_DEPTH_OFF);
            self.a.jcc(Cc::Ae, self.stack_ovf_lbl);
            self.a.cmp_ri(Reg::Rcx, self.max_direct_depth as i32);
            self.a.jcc(Cc::Ae, self.stack_ovf_lbl);

            self.a.mov_rm32(Reg::Rdx, Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF);
            self.a.mov_mr32(Reg::Rsp, SAVE_COBJ_OFF, Reg::Rdx);
            self.a
                .mov_rm64(Reg::Rdx, Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF);
            self.a.mov_mr64(Reg::Rsp, SAVE_UVP_OFF, Reg::Rdx);
            self.a.mov_mr64(Reg::Rsp, SAVE_DEPTH_OFF, Reg::Rcx);

            self.a.mov_mr32(Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF, Reg::Rax);
            self.a
                .mov_mr64(Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF, Reg::R11);
            self.a.add_ri(Reg::Rcx, 1);
            self.a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, Reg::Rcx);

            let record_fb = self.a.create_label();
            let do_js_call = self.a.create_label();
            self.a.cmp_m8_i(Reg::R8, 104, 4);
            self.a.jcc(Cc::B, record_fb);
            self.a.bind_label(do_js_call);

            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            // RSI already holds this_val!
            if args_disp == 0 {
                self.a.mov_rr(Reg::Rdx, Reg::R13);
            } else {
                self.a.lea(Reg::Rdx, Reg::R13, args_disp);
            }
            self.a.mov_r_imm32(Reg::Rcx, argc as u32);
            self.a.call_r(Reg::R10);

            self.a.mov_rm64(Reg::Rcx, Reg::Rsp, SAVE_DEPTH_OFF);
            self.a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, Reg::Rcx);
            self.a.mov_rm32(Reg::Rdx, Reg::Rsp, SAVE_COBJ_OFF);
            self.a.mov_mr32(Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF, Reg::Rdx);
            self.a.mov_rm64(Reg::Rcx, Reg::Rsp, SAVE_UVP_OFF);
            self.a
                .mov_mr64(Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF, Reg::Rcx);

            self.a.bind_label(after_call);
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);
            self.store_reg_raw(dst, Reg::Rax);

            // ---- Cold section ----
            self.a.enter_cold();

            self.a.bind_label(record_fb);
            self.a.add_m8_i(Reg::R8, 104, 1);
            self.a.mov_mr64(Reg::Rsp, TMP_SLOT3_OFF, Reg::R10);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_r_imm32(Reg::Rsi, self.chunk_idx as u32);
            self.a.mov_r_imm32(Reg::Rdx, pc as u32);
            self.a.mov32_rr(Reg::Rcx, Reg::R9);
            if is_method {
                self.a.mov_rm64(Reg::R8, Reg::Rsp, TMP_SLOT2_OFF);
            } else {
                self.a.mov_r_imm64(Reg::R8, Value::UNDEFINED.bits());
            }
            self.a
                .call_abs(loop_record_call_feedback as *const () as usize);
            self.a.mov_rm64(Reg::R10, Reg::Rsp, TMP_SLOT3_OFF);
            if is_method {
                self.a.mov_rm64(Reg::Rsi, Reg::Rsp, TMP_SLOT2_OFF);
            } else {
                self.a.mov_r_imm64(Reg::Rsi, Value::UNDEFINED.bits());
            }
            self.a.jmp(do_js_call);

            // Way 1
            self.a.bind_label(try_way1);
            self.a.cmp_rm64(Reg::Rax, Reg::R8, 32);
            self.a.jcc(Cc::Ne, try_way2);
            self.a.mov_rm32(Reg::R9, Reg::R8, 48);
            self.a.mov_rm64(Reg::R11, Reg::R8, 40);
            if let Some(spec_lbl) = check_special_flag {
                self.a.mov_rm32(Reg::Rdx, Reg::R8, 52);
                self.a.test32_rr(Reg::Rdx, Reg::Rdx);
                self.a.jcc(Cc::Ne, spec_lbl);
            }
            self.a.jmp(js_dispatch);

            // Way 2
            self.a.bind_label(try_way2);
            self.a.cmp_rm64(Reg::Rax, Reg::R8, 56);
            self.a.jcc(Cc::Ne, try_way3);
            self.a.mov_rm32(Reg::R9, Reg::R8, 72);
            self.a.mov_rm64(Reg::R11, Reg::R8, 64);
            if let Some(spec_lbl) = check_special_flag {
                self.a.mov_rm32(Reg::Rdx, Reg::R8, 76);
                self.a.test32_rr(Reg::Rdx, Reg::Rdx);
                self.a.jcc(Cc::Ne, spec_lbl);
            }
            self.a.jmp(js_dispatch);

            // Way 3
            self.a.bind_label(try_way3);
            self.a.cmp_rm64(Reg::Rax, Reg::R8, 80);
            self.a.jcc(Cc::Ne, ic_miss);
            self.a.mov_rm32(Reg::R9, Reg::R8, 96);
            self.a.mov_rm64(Reg::R11, Reg::R8, 88);
            if let Some(spec_lbl) = check_special_flag {
                self.a.mov_rm32(Reg::Rdx, Reg::R8, 100);
                self.a.test32_rr(Reg::Rdx, Reg::Rdx);
                self.a.jcc(Cc::Ne, spec_lbl);
            }
            self.a.jmp(js_dispatch);

            if let Some(spec_lbl) = check_special_flag {
                self.a.bind_label(spec_lbl);
                let sloppy_lbl = if is_method && has_native {
                    let l = self.a.create_label();
                    self.a.jcc(Cc::Ns, l);
                    Some(l)
                } else {
                    None
                };

                if let Some(nat_lbl) = native_dispatch {
                    self.a.bind_label(nat_lbl);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    if is_method && argc == 0 {
                        self.a.mov_r_imm64(Reg::Rdx, Value::EMPTY.bits());
                        self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                    } else if is_method && argc == 1 {
                        self.a.mov_rm64(Reg::Rdx, Reg::R13, args_disp);
                        self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                    } else if is_method && argc == 2 {
                        self.a.mov_rm64(Reg::Rdx, Reg::R13, args_disp);
                        self.a.mov_rm64(Reg::Rcx, Reg::R13, args_disp + 8);
                    } else {
                        self.a.mov_rm64(Reg::Rsi, Reg::R13, args_disp);
                    }
                    self.a.call_r(Reg::R11);
                    self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::Ne, after_call);
                    self.a.jmp(slow_call);
                }

                if is_method {
                    if let Some(sl_lbl) = sloppy_lbl {
                        self.a.bind_label(sl_lbl);
                    }
                    self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                    self.a.shr_ri(Reg::Rcx, 48);
                    self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                    self.a.jcc(Cc::E, js_dispatch);
                    self.a.jmp(slow_call);
                }
            }

            let try_native_miss = if has_native {
                Some(self.a.create_label())
            } else {
                None
            };
            self.a.bind_label(ic_miss);
            self.a.mov_rr(Reg::Rcx, Reg::Rax);
            self.a.shr_ri(Reg::Rcx, 48);
            self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
            self.a.jcc(Cc::Ne, slow_call);

            self.a.mov32_rr(Reg::R10, Reg::Rax);
            self.a.shl_ri(Reg::R10, 6);
            self.a.add_rr(Reg::R10, Reg::R12);
            self.a.cmp_m8_i(Reg::R10, 4, ObjKind::Closure as u8);
            self.a.jcc(Cc::Ne, try_native_miss.unwrap_or(slow_call));

            self.a.mov_rm32(Reg::Rcx, Reg::R10, 8);
            self.a
                .mov_rm64(Reg::R10, Reg::Rbx, VM_CLOSURE_HEADERS_PTR_OFF);
            self.a.shl_ri(Reg::Rcx, 4);
            self.a.add_rr(Reg::R10, Reg::Rcx);
            self.a.mov_rm32(Reg::R9, Reg::R10, 0);
            self.a.mov_rm64(Reg::R11, Reg::R10, 8);

            self.a.cmp_rm64(Reg::R9, Reg::Rbx, VM_JIT_ENTRIES_LEN_OFF);
            self.a.jcc(Cc::Ae, slow_call);

            self.a
                .mov_rm64(Reg::R10, Reg::Rbx, VM_JIT_ENTRY_FLAGS_PTR_OFF);
            self.a.movzx_rm8_sib(Reg::Rdx, Reg::R10, Reg::R9, 1, 0);
            self.a.test32_ri(
                Reg::Rdx,
                (JIT_ENTRY_FLAG_CLASS_CTOR | JIT_ENTRY_FLAG_ASYNC_OR_GEN) as i32,
            );
            self.a.jcc(Cc::Ne, slow_call);
            if is_method {
                let miss_recv_ok = self.a.create_label();
                self.a.test32_ri(
                    Reg::Rdx,
                    (JIT_ENTRY_FLAG_STRICT_OR_ARROW | JIT_ENTRY_FLAG_SAFE_SLOPPY_CALL) as i32,
                );
                self.a.setcc_zext(Cc::E, Reg::Rdx);
                self.a.test32_rr(Reg::Rdx, Reg::Rdx);
                self.a.jcc(Cc::E, miss_recv_ok);
                self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                self.a.jcc(Cc::Ne, slow_call);
                self.a.bind_label(miss_recv_ok);
            } else {
                self.a.test32_ri(
                    Reg::Rdx,
                    (JIT_ENTRY_FLAG_STRICT_OR_ARROW | JIT_ENTRY_FLAG_SAFE_SLOPPY_CALL) as i32,
                );
                self.a.jcc(Cc::E, slow_call);
            }

            self.a.mov_rm64(Reg::R10, Reg::Rbx, VM_JIT_ENTRIES_PTR_OFF);
            self.a.mov_rm64_sib(Reg::R10, Reg::R10, Reg::R9, 8, 0);
            self.a.test_rr(Reg::R10, Reg::R10);
            self.a.jcc(Cc::E, slow_call);

            let reset_cell = self.a.create_label();
            let latch_mega = self.a.create_label();
            let write_way0 = self.a.create_label();
            let skip_late_fb = self.a.create_label();

            self.a.cmp_m8_i(Reg::R8, 105, 0);
            self.a.jcc(Cc::Ne, js_dispatch_have_fn);

            self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_TOTAL_GC_RUNS_OFF);
            self.a.cmp_rm64(Reg::Rcx, Reg::R8, 0);
            self.a.jcc(Cc::Ne, reset_cell);

            self.a.cmp_m32_i(Reg::R8, 108, 12);
            self.a.jcc(Cc::Ae, latch_mega);
            self.a.add_m8_i(Reg::R8, 108, 1);

            self.a.cmp_m32_i(Reg::R8, 108, 5);
            self.a.jcc(Cc::Ae, skip_late_fb);
            self.a.cmp_m8_i(Reg::R8, 104, 4);
            self.a.jcc(Cc::Ne, skip_late_fb);
            self.a.add_m8_i(Reg::R8, 104, 0xFF);
            self.a.bind_label(skip_late_fb);

            // Shift 2 -> 3, 1 -> 2, 0 -> 1
            self.a.mov_rm64(Reg::Rcx, Reg::R8, 56);
            self.a.mov_mr64(Reg::R8, 80, Reg::Rcx);
            self.a.mov_rm64(Reg::Rcx, Reg::R8, 64);
            self.a.mov_mr64(Reg::R8, 88, Reg::Rcx);
            self.a.mov_rm64(Reg::Rcx, Reg::R8, 72);
            self.a.mov_mr64(Reg::R8, 96, Reg::Rcx);

            self.a.mov_rm64(Reg::Rcx, Reg::R8, 32);
            self.a.mov_mr64(Reg::R8, 56, Reg::Rcx);
            self.a.mov_rm64(Reg::Rcx, Reg::R8, 40);
            self.a.mov_mr64(Reg::R8, 64, Reg::Rcx);
            self.a.mov_rm64(Reg::Rcx, Reg::R8, 48);
            self.a.mov_mr64(Reg::R8, 72, Reg::Rcx);

            self.a.mov_rm64(Reg::Rcx, Reg::R8, 8);
            self.a.mov_mr64(Reg::R8, 32, Reg::Rcx);
            self.a.mov_rm64(Reg::Rcx, Reg::R8, 16);
            self.a.mov_mr64(Reg::R8, 40, Reg::Rcx);
            self.a.mov_rm64(Reg::Rcx, Reg::R8, 24);
            self.a.mov_mr64(Reg::R8, 48, Reg::Rcx);
            self.a.jmp(write_way0);

            self.a.bind_label(latch_mega);
            self.a.mov_mi64_sext(Reg::R8, 0, -1);
            self.a.add_m8_i(Reg::R8, 105, 1);
            self.a.jmp(js_dispatch_have_fn);

            self.a.bind_label(reset_cell);
            self.a.mov_mr64(Reg::R8, 0, Reg::Rcx);
            self.a.mov_mi32(Reg::R8, 108, 1);
            self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
            self.a.mov_mr64(Reg::R8, 32, Reg::Rcx);
            self.a.mov_mr64(Reg::R8, 56, Reg::Rcx);
            self.a.mov_mr64(Reg::R8, 80, Reg::Rcx);

            self.a.bind_label(write_way0);
            self.a.mov_mr64(Reg::R8, 8, Reg::Rax);
            self.a.mov_mr64(Reg::R8, 16, Reg::R11);
            self.a.mov_mr32(Reg::R8, 24, Reg::R9);
            if is_method {
                self.a.mov_mr32(Reg::R8, 28, Reg::Rdx);
            } else {
                self.a
                    .mov_mi32(Reg::R8, 28, CALL_IC_FLAG_JS_SAFE_THIS as i32);
            }
            self.a.jmp(js_dispatch_have_fn);

            if let Some(try_nat_lbl) = try_native_miss {
                self.a.bind_label(try_nat_lbl);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_rr(Reg::Rsi, Reg::R8);
                self.a.mov_rr(Reg::Rdx, Reg::Rax);
                let packed_meta = ((u32::from(is_method)) << 8) | (argc as u32);
                self.a.mov_r_imm32(Reg::Rcx, packed_meta);
                self.a
                    .call_abs(loop_call_ic_resolve_native as *const () as usize);
                self.a.test32_rr(Reg::Rax, Reg::Rax);
                self.a.jcc(Cc::E, slow_call);

                self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
                if is_method {
                    self.a.mov_rm64(Reg::Rsi, Reg::Rsp, TMP_SLOT2_OFF);
                }
                self.a.mov_rm64(Reg::R11, Reg::R8, 16);
                self.a.jmp(native_dispatch.unwrap());
            }

            self.a.bind_label(slow_call);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_rm64(Reg::Rsi, Reg::Rsp, TMP_SLOT_OFF);
            if is_method {
                self.a.mov_rm64(Reg::Rdx, Reg::Rsp, TMP_SLOT2_OFF);
            } else {
                self.a.mov_r_imm64(Reg::Rdx, Value::UNDEFINED.bits());
            }
            if args_disp == 0 {
                self.a.mov_rr(Reg::Rcx, Reg::R13);
            } else {
                self.a.lea(Reg::Rcx, Reg::R13, args_disp);
            }
            self.a.mov_r_imm32(Reg::R8, argc as u32);
            self.a.mov_r_imm64(Reg::R9, self.site_val(pc));
            self.a
                .call_abs(jit_helpers::jit_call_at as *const () as usize);
            self.a.jmp(after_call);

            self.a.leave_cold();
        }

        // ---- Body & Per-Opcode Direct x86-64 Emission ----

        fn emit_body(&mut self) {
            let code_len = self.chunk.code.len();
            for pc in 0..code_len {
                let lbl = self.pc_labels[pc];
                self.a.bind_label(lbl);
                let ins = self.chunk.code[pc];
                self.emit_instr(pc, ins);
            }
            self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
            self.a.jmp(self.epilogue_lbl);
        }

        fn emit_instr(&mut self, pc: usize, ins: Instr) {
            match ins.op {
                Op::Move => {
                    if let Some(pdst) = self.is_unboxed_i32(ins.dst) {
                        if let Some(pa) = self.is_unboxed_i32(ins.a) {
                            self.a.mov32_rr(pdst, pa);
                        } else {
                            self.load_reg_raw(Reg::Rax, ins.a);
                            self.a.mov32_rr(pdst, Reg::Rax);
                        }
                    } else if let Some(pdst) = self.is_pinned_boxed(ins.dst) {
                        self.load_reg_raw(pdst, ins.a);
                    } else {
                        self.load_reg_raw(Reg::Rax, ins.a);
                        self.store_reg_raw(ins.dst, Reg::Rax);
                    }
                }
                Op::LoadUndefined => {
                    if let Some(pdst) = self.is_pinned_boxed(ins.dst) {
                        self.a.mov_r_imm64(pdst, Value::UNDEFINED.bits());
                    } else {
                        self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                        self.store_reg_raw(ins.dst, Reg::Rax);
                    }
                }
                Op::LoadNull => {
                    if let Some(pdst) = self.is_pinned_boxed(ins.dst) {
                        self.a.mov_r_imm64(pdst, Value::NULL.bits());
                    } else {
                        self.a.mov_r_imm64(Reg::Rax, Value::NULL.bits());
                        self.store_reg_raw(ins.dst, Reg::Rax);
                    }
                }
                Op::LoadBool => {
                    let bits = if ins.flags != 0 {
                        Value::TRUE.bits()
                    } else {
                        Value::FALSE.bits()
                    };
                    if let Some(pdst) = self.is_pinned_boxed(ins.dst) {
                        self.a.mov_r_imm64(pdst, bits);
                    } else {
                        self.a.mov_r_imm64(Reg::Rax, bits);
                        self.store_reg_raw(ins.dst, Reg::Rax);
                    }
                }
                Op::LoadInt => {
                    let imm = ins.get_i32();
                    if let Some(pdst) = self.is_unboxed_i32(ins.dst) {
                        if imm == 0 {
                            self.a.xor32_rr(pdst, pdst);
                        } else {
                            self.a.mov_r_imm32(pdst, imm as u32);
                        }
                    } else if let Some(pdst) = self.is_pinned_boxed(ins.dst) {
                        self.a.mov_r_imm64(pdst, Value::from_int(imm).bits());
                    } else {
                        self.a.mov_r_imm64(Reg::Rax, Value::from_int(imm).bits());
                        self.store_reg_raw(ins.dst, Reg::Rax);
                    }
                }
                Op::LoadConst => {
                    let ci = ins.get_u32() as usize;
                    match &self.chunk.consts[ci] {
                        Constant::Float(f) => {
                            self.a.mov_r_imm64(Reg::Rax, Value::from_f64(*f).bits());
                        }
                        Constant::Func(fidx) => {
                            self.a
                                .mov_r_imm64(Reg::Rax, Value::from_int(*fidx as i32).bits());
                        }
                        Constant::Str(_) => {
                            let mut cell = Box::new(LoopStrConstCell::EMPTY);
                            let cell_ptr = (&mut *cell as *mut LoopStrConstCell) as usize;
                            self.str_const_cells.push(cell);
                            let slow = self.a.create_label();
                            let done = self.a.create_label();
                            self.a.mov_r_imm64(Reg::Rcx, cell_ptr as u64);
                            self.a.mov_rm64(Reg::Rdx, Reg::Rbx, VM_TOTAL_GC_RUNS_OFF);
                            self.a.cmp_rm64(Reg::Rdx, Reg::Rcx, 8);
                            self.a.jcc(Cc::Ne, slow);
                            self.a.mov_rm64(Reg::Rax, Reg::Rcx, 0);
                            self.a.bind_label(done);

                            self.a.enter_cold();
                            self.a.bind_label(slow);
                            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                            self.a.mov_r_imm32(Reg::Rsi, self.chunk_idx as u32);
                            self.a.mov_r_imm32(Reg::Rdx, ci as u32);
                            self.a
                                .call_abs(loop_load_str_const_cached as *const () as usize);
                            self.a.jmp(done);
                            self.a.leave_cold();
                        }
                        Constant::BigInt(_) | Constant::RegExp(_, _) => {
                            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                            self.a.mov_r_imm32(Reg::Rsi, self.chunk_idx as u32);
                            self.a.mov_r_imm32(Reg::Rdx, ci as u32);
                            self.a
                                .call_abs(jit_helpers::jit_load_const as *const () as usize);
                            self.reload_objs_ptr();
                        }
                    }
                    self.store_reg_raw(ins.dst, Reg::Rax);
                }
                Op::LoadThis => {
                    if let Some(pdst) = self.is_pinned_boxed(ins.dst) {
                        self.a.mov_rm64(pdst, Reg::Rsp, SAVE_THIS_OFF);
                    } else {
                        self.a.mov_rm64(Reg::Rax, Reg::Rsp, SAVE_THIS_OFF);
                        self.store_reg_raw(ins.dst, Reg::Rax);
                    }
                }
                Op::LoadSuperCtor => match ins.flags {
                    2 => {
                        let is_undef = self.a.create_label();
                        let done = self.a.create_label();
                        self.a.mov_rm32(Reg::Rcx, Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF);
                        self.a.cmp32_ri(Reg::Rcx, -1);
                        self.a.jcc(Cc::E, is_undef);
                        self.a.mov_r_imm64(Reg::Rax, TAG_OBJ);
                        self.a.or_rr(Reg::Rax, Reg::Rcx);
                        self.a.jmp(done);
                        self.a.bind_label(is_undef);
                        self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                        self.a.bind_label(done);
                        self.store_reg_raw(ins.dst, Reg::Rax);
                    }
                    5 => {
                        // LoadEmpty: dead TDZ init if dst is proven `UnboxedI32` (never read before LoadInt)
                        if self.is_unboxed_i32(ins.dst).is_none() {
                            self.a.mov_r_imm64(Reg::Rax, Value::EMPTY.bits());
                            self.store_reg_raw(ins.dst, Reg::Rax);
                        }
                    }
                    6 => {
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a
                            .call_abs(loop_throw_const_assign as *const () as usize);
                        self.reload_objs_ptr();
                        self.a.jmp(self.exc_lbl);
                    }
                    9 => {
                        let tdz_slow = self.a.create_label();
                        self.load_reg_raw(Reg::Rax, ins.a);
                        self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                        self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                        self.a.jcc(Cc::E, tdz_slow);
                        self.store_reg_raw(ins.dst, Reg::Rax);

                        self.a.enter_cold();
                        self.a.bind_label(tdz_slow);
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a.call_abs(loop_throw_tdz as *const () as usize);
                        self.reload_objs_ptr();
                        self.a.jmp(self.exc_lbl);
                        self.a.leave_cold();
                    }
                    13 => {
                        self.load_reg_raw(Reg::Rax, ins.a);
                        self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                        self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                        self.a.setcc_zext(Cc::Ne, Reg::Rcx);
                        self.a.mov_r_imm64(Reg::Rax, Value::FALSE.bits());
                        self.a.or_rr(Reg::Rax, Reg::Rcx);
                        self.store_reg_raw(ins.dst, Reg::Rax);
                    }
                    20 => {
                        self.load_reg_raw(Reg::Rax, ins.a);
                        self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                        self.a.mov_r_imm64(Reg::Rdx, Value::UNDEFINED.bits());
                        self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                        self.a.cmovcc(Cc::E, Reg::Rax, Reg::Rdx);
                        self.store_reg_raw(ins.dst, Reg::Rax);
                    }
                    _ => unreachable!("filtered in analyze_chunk"),
                },

                // ---- Globals & Upvalues ----
                Op::GetGlobal => {
                    let atom = ins.get_u32();
                    let slow = self.a.create_label();
                    let done = self.a.create_label();
                    self.a.mov_r_imm32(Reg::Rcx, atom);
                    self.a.cmp_rm64(Reg::Rcx, Reg::Rbx, VM_GLOBAL_SLOTS_LEN_OFF);
                    self.a.jcc(Cc::Ae, slow);
                    self.a.mov_rm64(Reg::Rdx, Reg::Rbx, VM_GLOBAL_SLOTS_PTR_OFF);
                    self.a.mov_rm64_sib(Reg::Rax, Reg::Rdx, Reg::Rcx, 8, 0);
                    self.a.mov_r_imm64(Reg::Rdx, Value::EMPTY.bits());
                    self.a.cmp_rr(Reg::Rax, Reg::Rdx);
                    self.a.jcc(Cc::E, slow);

                    self.a.bind_label(done);
                    self.store_reg_raw(ins.dst, Reg::Rax);

                    self.a.enter_cold();
                    self.a.bind_label(slow);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rsi, atom);
                    self.a.mov_r_imm64(Reg::Rdx, self.site_val(pc));
                    self.a
                        .call_abs(jit_helpers::jit_get_global_at as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.a.jmp(done);
                    self.a.leave_cold();
                }
                Op::SetGlobal => {
                    let atom = ins.get_u32();
                    self.load_reg_canon(Reg::Rdx, ins.dst, Reg::Rcx);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rsi, atom);
                    self.a
                        .mov_r_imm32(Reg::Rcx, u32::from(self.chunk.is_strict));
                    self.a.call_abs(loop_set_global as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                }
                Op::DefineGlobal => {
                    let atom = ins.get_u32();
                    if ins.flags == 1 {
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a.mov_r_imm32(Reg::Rsi, atom);
                        self.a
                            .call_abs(loop_define_global_hoist as *const () as usize);
                        self.reload_objs_ptr();
                    } else {
                        self.load_reg_canon(Reg::Rdx, ins.dst, Reg::Rcx);
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a.mov_r_imm32(Reg::Rsi, atom);
                        self.a
                            .call_abs(jit_helpers::jit_set_global as *const () as usize);
                        self.reload_objs_ptr();
                    }
                }
                Op::TypeofGlobal => {
                    let atom = ins.get_u32();
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rsi, atom);
                    self.a
                        .call_abs(jit_v06_helpers::jit_typeof_global as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.store_reg_raw(ins.dst, Reg::Rax);
                }
                Op::GetUpvalue => {
                    let uv_idx = ins.a as i32;
                    let done = self.a.create_label();
                    self.a
                        .mov_rm64(Reg::Rax, Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF);
                    self.a.mov_rm32(Reg::Rax, Reg::Rax, uv_idx * 4);
                    self.a.shl_ri(Reg::Rax, 4);
                    self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_UPVALUES_PTR_OFF);
                    self.a.add_rr(Reg::Rax, Reg::Rcx);
                    self.a.mov_rm64(Reg::Rdx, Reg::Rax, 8);
                    self.a.cmp_m8_i(Reg::Rax, 0, 0);
                    self.a.jcc(Cc::Ne, done);
                    self.a.mov_rm64(Reg::Rax, Reg::Rbx, VM_REGS_PTR_OFF);
                    self.a.mov_rm64_sib(Reg::Rdx, Reg::Rax, Reg::Rdx, 8, 0);
                    self.a.bind_label(done);
                    self.store_reg_raw(ins.dst, Reg::Rdx);
                }
                Op::SetUpvalue => {
                    let uv_idx = ins.dst as i32;
                    let open_lbl = self.a.create_label();
                    let done = self.a.create_label();
                    self.load_reg_canon(Reg::Rdx, ins.a, Reg::Rcx);
                    self.a
                        .mov_rm64(Reg::Rax, Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF);
                    self.a.mov_rm32(Reg::Rax, Reg::Rax, uv_idx * 4);
                    self.a.shl_ri(Reg::Rax, 4);
                    self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_UPVALUES_PTR_OFF);
                    self.a.add_rr(Reg::Rax, Reg::Rcx);
                    self.a.cmp_m8_i(Reg::Rax, 0, 0);
                    self.a.jcc(Cc::E, open_lbl);
                    self.a.mov_mr64(Reg::Rax, 8, Reg::Rdx);
                    self.a.jmp(done);
                    self.a.bind_label(open_lbl);
                    self.a.mov_rm64(Reg::Rcx, Reg::Rax, 8);
                    self.a.mov_rm64(Reg::Rax, Reg::Rbx, VM_REGS_PTR_OFF);
                    self.a.mov_mr64_sib(Reg::Rax, Reg::Rcx, 8, 0, Reg::Rdx);
                    self.a.bind_label(done);
                }

                // ---- Arithmetic & Bitwise ----
                Op::Add => self.emit_add(ins.dst, ins.a, ins.b),
                Op::Sub | Op::Mul => self.emit_sub_mul(ins.op, ins.dst, ins.a, ins.b),
                Op::Div => {
                    self.load_reg_canon(Reg::Rsi, ins.a, Reg::Rcx);
                    self.load_reg_canon(Reg::Rdx, ins.b, Reg::Rcx);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .call_abs(jit_helpers::jit_div as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.store_reg_raw(ins.dst, Reg::Rax);
                }
                Op::Mod => {
                    let slow = self.a.create_label();
                    let done = self.a.create_label();
                    let pa = self.is_unboxed_i32(ins.a);
                    let pb = self.is_unboxed_i32(ins.b);

                    if let Some(ra) = pa {
                        self.a.mov32_rr(Reg::Rax, ra);
                    } else {
                        self.load_reg_raw(Reg::Rax, ins.a);
                        self.a.mov_rr(Reg::Rcx, Reg::Rax);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                        self.a.jcc(Cc::Ne, slow);
                    }
                    if let Some(rb) = pb {
                        self.a.mov32_rr(Reg::R8, rb);
                    } else {
                        self.load_reg_raw(Reg::R8, ins.b);
                        self.a.mov_rr(Reg::Rcx, Reg::R8);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                        self.a.jcc(Cc::Ne, slow);
                    }

                    self.a.test32_rr(Reg::Rax, Reg::Rax);
                    self.a.jcc(Cc::S, slow);
                    self.a.test32_rr(Reg::R8, Reg::R8);
                    self.a.jcc(Cc::Le, slow);

                    self.a.xor32_rr(Reg::Rdx, Reg::Rdx);
                    self.a.div32(Reg::R8);
                    self.box_int_zext(Reg::Rax, Reg::Rdx);

                    self.a.bind_label(done);
                    self.store_reg_raw(ins.dst, Reg::Rax);

                    self.a.enter_cold();
                    self.a.bind_label(slow);
                    self.load_reg_raw(Reg::Rsi, ins.a);
                    self.load_reg_raw(Reg::Rdx, ins.b);
                    if self.may_be_u48(ins.a) {
                        self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
                    }
                    if self.may_be_u48(ins.b) {
                        self.emit_canon_u48_inline(Reg::Rdx, Reg::Rcx);
                    }
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .call_abs(jit_helpers::jit_mod as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.a.jmp(done);
                    self.a.leave_cold();
                }
                Op::Pow => {
                    self.load_reg_canon(Reg::Rsi, ins.a, Reg::Rcx);
                    self.load_reg_canon(Reg::Rdx, ins.b, Reg::Rcx);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .call_abs(jit_v06_helpers::jit_pow as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.store_reg_raw(ins.dst, Reg::Rax);
                }
                Op::AddIntImm => self.emit_add_int_imm(ins.dst, ins.a, ins.b as i16 as i32),
                Op::Inc | Op::Dec => self.emit_inc_dec(ins.op == Op::Inc, ins.dst),
                Op::BitAnd | Op::BitOr | Op::BitXor | Op::Shl | Op::Shr | Op::Ushr => {
                    self.emit_bit_binop(pc, ins.op, ins.dst, ins.a, ins.b);
                }
                Op::BitNot => {
                    if let Some(pdst) = self.is_unboxed_i32(ins.dst) {
                        if let Some(pa) = self.is_unboxed_i32(ins.a) {
                            self.a.mov32_rr(pdst, pa);
                            self.a.not32(pdst);
                        } else {
                            let slow = self.a.create_label();
                            let done = self.a.create_label();
                            self.load_reg_raw(Reg::Rax, ins.a);
                            self.a.mov_rr(Reg::Rcx, Reg::Rax);
                            self.a.shr_ri(Reg::Rcx, 48);
                            self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                            self.a.jcc(Cc::Ne, slow);
                            self.a.mov32_rr(pdst, Reg::Rax);
                            self.a.not32(pdst);
                            self.a.bind_label(done);

                            self.a.enter_cold();
                            self.a.bind_label(slow);
                            if self.may_be_u48(ins.a) {
                                self.emit_canon_u48_inline(Reg::Rax, Reg::Rcx);
                            }
                            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                            self.a.mov_r_imm32(Reg::Rsi, 6);
                            self.a.mov_rr(Reg::Rdx, Reg::Rax);
                            self.a.xor32_rr(Reg::Rcx, Reg::Rcx);
                            self.a.call_abs(loop_bit_op as *const () as usize);
                            self.reload_objs_ptr();
                            self.check_exc(Reg::Rax);
                            self.a.mov32_rr(pdst, Reg::Rax);
                            self.a.jmp(done);
                            self.a.leave_cold();
                        }
                    } else if let Some(pa) = self.is_unboxed_i32(ins.a) {
                        self.a.mov32_rr(Reg::Rcx, pa);
                        self.a.not32(Reg::Rcx);
                        self.box_int_zext(Reg::Rax, Reg::Rcx);
                        self.store_reg_raw(ins.dst, Reg::Rax);
                    } else {
                        let slow = self.a.create_label();
                        let done = self.a.create_label();
                        self.load_reg_raw(Reg::Rax, ins.a);
                        self.a.mov_rr(Reg::Rcx, Reg::Rax);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                        self.a.jcc(Cc::Ne, slow);
                        self.a.mov32_rr(Reg::Rcx, Reg::Rax);
                        self.a.not32(Reg::Rcx);
                        self.box_int_zext(Reg::Rax, Reg::Rcx);
                        self.a.bind_label(done);
                        self.store_reg_raw(ins.dst, Reg::Rax);

                        self.a.enter_cold();
                        self.a.bind_label(slow);
                        if self.may_be_u48(ins.a) {
                            self.emit_canon_u48_inline(Reg::Rax, Reg::Rcx);
                        }
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a.mov_r_imm32(Reg::Rsi, 6);
                        self.a.mov_rr(Reg::Rdx, Reg::Rax);
                        self.a.xor32_rr(Reg::Rcx, Reg::Rcx);
                        self.a.call_abs(loop_bit_op as *const () as usize);
                        self.reload_objs_ptr();
                        self.check_exc(Reg::Rax);
                        self.a.jmp(done);
                        self.a.leave_cold();
                    }
                }
                Op::Neg => {
                    let slow = self.a.create_label();
                    let done = self.a.create_label();
                    if let Some(pa) = self.is_unboxed_i32(ins.a) {
                        self.a.mov32_rr(Reg::Rcx, pa);
                        self.a.test32_rr(Reg::Rcx, Reg::Rcx);
                        self.a.jcc(Cc::E, slow);
                        self.a.neg32(Reg::Rcx);
                        self.a.jcc(Cc::O, slow);
                        self.box_int_zext(Reg::Rax, Reg::Rcx);
                    } else {
                        self.load_reg_raw(Reg::Rax, ins.a);
                        self.a.mov_rr(Reg::Rcx, Reg::Rax);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                        self.a.jcc(Cc::Ne, slow);
                        self.a.mov32_rr(Reg::Rcx, Reg::Rax);
                        self.a.test32_rr(Reg::Rcx, Reg::Rcx);
                        self.a.jcc(Cc::E, slow);
                        self.a.neg32(Reg::Rcx);
                        self.a.jcc(Cc::O, slow);
                        self.box_int_zext(Reg::Rax, Reg::Rcx);
                    }
                    self.a.bind_label(done);
                    self.store_reg_raw(ins.dst, Reg::Rax);

                    self.a.enter_cold();
                    self.a.bind_label(slow);
                    self.load_reg_raw(Reg::Rsi, ins.a);
                    if self.may_be_u48(ins.a) {
                        self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
                    }
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .call_abs(jit_helpers::jit_neg_slow as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.a.jmp(done);
                    self.a.leave_cold();
                }
                Op::ToNumber => {
                    let slow = self.a.create_label();
                    let done = self.a.create_label();
                    self.load_reg_raw(Reg::Rax, ins.a);
                    self.a.mov_r_imm64(Reg::Rcx, TAG_PRIM);
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::B, done);
                    if self.may_be_u48(ins.a) {
                        self.a.mov_r_imm64(Reg::Rcx, TAG_U48);
                        self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                        self.a.jcc(Cc::Ae, done);
                    }
                    if ins.flags == 1 {
                        self.a.mov_rr(Reg::Rcx, Reg::Rax);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_BIGINT_HI);
                        self.a.jcc(Cc::E, done);
                    }
                    self.a.jmp(slow);
                    self.a.bind_label(done);
                    self.store_reg_raw(ins.dst, Reg::Rax);

                    self.a.enter_cold();
                    self.a.bind_label(slow);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_rr(Reg::Rsi, Reg::Rax);
                    self.a.mov_r_imm32(Reg::Rdx, ins.flags as u32);
                    self.a.call_abs(loop_to_number as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.a.jmp(done);
                    self.a.leave_cold();
                }
                Op::Not => {
                    let truthy = self.a.create_label();
                    let falsy = self.a.create_label();
                    let done = self.a.create_label();
                    self.load_reg_raw(Reg::Rax, ins.a);
                    self.emit_truthy_branch(truthy, falsy);

                    self.a.bind_label(truthy);
                    self.a.mov_r_imm64(Reg::Rax, Value::FALSE.bits());
                    self.a.jmp(done);

                    self.a.bind_label(falsy);
                    self.a.mov_r_imm64(Reg::Rax, Value::TRUE.bits());

                    self.a.bind_label(done);
                    self.store_reg_raw(ins.dst, Reg::Rax);
                }
                Op::Typeof => {
                    let is_obj = self.a.create_label();
                    let is_str = self.a.create_label();
                    let is_num = self.a.create_label();
                    let is_prim = self.a.create_label();
                    let is_sym = self.a.create_label();
                    let is_bigint = self.a.create_label();
                    let proxy_slow = self.a.create_label();
                    let load_tbl = self.a.create_label();
                    let done = self.a.create_label();

                    self.load_reg_raw(Reg::Rsi, ins.a);
                    self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                    self.a.shr_ri(Reg::Rcx, 48);

                    self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                    self.a.jcc(Cc::E, is_obj);
                    self.a.cmp32_ri(Reg::Rcx, TAG_STR_HI);
                    self.a.jcc(Cc::E, is_str);
                    self.a.cmp32_ri(Reg::Rcx, TAG_PRIM_HI);
                    self.a.jcc(Cc::B, is_num);
                    self.a.jcc(Cc::E, is_prim);
                    self.a.cmp32_ri(Reg::Rcx, TAG_SYM_HI);
                    self.a.jcc(Cc::E, is_sym);
                    self.a.cmp32_ri(Reg::Rcx, TAG_BIGINT_HI);
                    self.a.jcc(Cc::E, is_bigint);
                    if self.plan.any_u48 {
                        self.a.cmp32_ri(Reg::Rcx, TAG_U48_HI);
                        self.a.jcc(Cc::E, is_num);
                    }
                    self.a.xor32_rr(Reg::Rdx, Reg::Rdx);
                    self.a.jmp(load_tbl);

                    self.a.bind_label(is_obj);
                    self.a.mov32_rr(Reg::Rcx, Reg::Rsi);
                    self.a.shl_ri(Reg::Rcx, 6);
                    self.a.movzx_rm8_sib(Reg::Rcx, Reg::R12, Reg::Rcx, 1, 4);
                    self.a.cmp32_ri(Reg::Rcx, ObjKind::Proxy as i32);
                    self.a.jcc(Cc::E, proxy_slow);
                    self.a.sub32_ri(Reg::Rcx, ObjKind::Closure as i32);
                    self.a.mov_r_imm32(Reg::Rdx, 1);
                    self.a.mov_r_imm32(Reg::Rax, 7);
                    self.a.cmp32_ri(Reg::Rcx, 2);
                    self.a.cmovcc(Cc::Be, Reg::Rdx, Reg::Rax);
                    self.a.jmp(load_tbl);

                    self.a.bind_label(is_str);
                    self.a.mov_r_imm32(Reg::Rdx, 4);
                    self.a.jmp(load_tbl);

                    self.a.bind_label(is_num);
                    self.a.mov_r_imm32(Reg::Rdx, 3);
                    self.a.jmp(load_tbl);

                    self.a.bind_label(is_prim);
                    self.a.xor32_rr(Reg::Rdx, Reg::Rdx);
                    self.a.mov_r_imm32(Reg::Rax, 1);
                    self.a.cmp32_ri(Reg::Rsi, 1);
                    self.a.cmovcc(Cc::E, Reg::Rdx, Reg::Rax);
                    self.a.mov_r_imm32(Reg::Rax, 2);
                    self.a.cmp32_ri(Reg::Rsi, 2);
                    self.a.cmovcc(Cc::E, Reg::Rdx, Reg::Rax);
                    self.a.cmp32_ri(Reg::Rsi, 3);
                    self.a.cmovcc(Cc::E, Reg::Rdx, Reg::Rax);
                    self.a.jmp(load_tbl);

                    self.a.bind_label(is_sym);
                    self.a.mov_r_imm32(Reg::Rdx, 5);
                    self.a.jmp(load_tbl);

                    self.a.bind_label(is_bigint);
                    self.a.mov_r_imm32(Reg::Rdx, 6);

                    self.a.bind_label(load_tbl);
                    self.a
                        .mov_rm64_sib(Reg::Rax, Reg::Rbx, Reg::Rdx, 8, VM_TYPEOF_STR_BITS_OFF);

                    self.a.bind_label(done);
                    self.store_reg_raw(ins.dst, Reg::Rax);

                    self.a.enter_cold();
                    self.a.bind_label(proxy_slow);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .call_abs(jit_helpers::jit_typeof as *const () as usize);
                    self.reload_objs_ptr();
                    self.a.jmp(done);
                    self.a.leave_cold();
                }

                // ---- Comparisons ----
                Op::Eq | Op::Neq => {
                    let is_neq = ins.op == Op::Neq;
                    let slow = self.a.create_label();
                    let done = self.a.create_label();
                    let pa = self.is_unboxed_i32(ins.a);
                    let pb = self.is_unboxed_i32(ins.b);

                    let lhs_reg = if let Some(ra) = pa {
                        ra
                    } else {
                        self.load_reg_raw(Reg::Rax, ins.a);
                        self.a.mov_rr(Reg::Rcx, Reg::Rax);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                        self.a.jcc(Cc::Ne, slow);
                        Reg::Rax
                    };
                    let rhs_reg = if let Some(rb) = pb {
                        rb
                    } else {
                        self.load_reg_raw(Reg::Rdx, ins.b);
                        self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                        self.a.jcc(Cc::Ne, slow);
                        Reg::Rdx
                    };

                    self.a.cmp32_rr(lhs_reg, rhs_reg);
                    self.a
                        .setcc_zext(if is_neq { Cc::Ne } else { Cc::E }, Reg::Rcx);
                    self.a.mov_r_imm64(Reg::Rax, Value::FALSE.bits());
                    self.a.or_rr(Reg::Rax, Reg::Rcx);

                    self.a.bind_label(done);
                    self.store_reg_raw(ins.dst, Reg::Rax);

                    if pa.is_none() || pb.is_none() {
                        self.a.enter_cold();
                        self.a.bind_label(slow);
                        self.load_reg_raw(Reg::Rsi, ins.a);
                        self.load_reg_raw(Reg::Rdx, ins.b);
                        if self.may_be_u48(ins.a) {
                            self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
                        }
                        if self.may_be_u48(ins.b) {
                            self.emit_canon_u48_inline(Reg::Rdx, Reg::Rcx);
                        }
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a.call_abs(loop_eq_checked as *const () as usize);
                        self.reload_objs_ptr();
                        self.a.test32_rr(Reg::Rax, Reg::Rax);
                        self.a.jcc(Cc::S, self.exc_lbl);
                        if is_neq {
                            self.a.cmp32_ri(Reg::Rax, 0);
                            self.a.setcc_zext(Cc::E, Reg::Rcx);
                        } else {
                            self.a.mov32_rr(Reg::Rcx, Reg::Rax);
                        }
                        self.a.mov_r_imm64(Reg::Rax, Value::FALSE.bits());
                        self.a.or_rr(Reg::Rax, Reg::Rcx);
                        self.a.jmp(done);
                        self.a.leave_cold();
                    }
                }
                Op::StrictEq | Op::StrictNeq => {
                    let is_neq = ins.op == Op::StrictNeq;
                    if let (Some(pa), Some(pb)) =
                        (self.is_unboxed_i32(ins.a), self.is_unboxed_i32(ins.b))
                    {
                        self.a.cmp32_rr(pa, pb);
                        self.a
                            .setcc_zext(if is_neq { Cc::Ne } else { Cc::E }, Reg::Rcx);
                        self.a.mov_r_imm64(Reg::Rax, Value::FALSE.bits());
                        self.a.or_rr(Reg::Rax, Reg::Rcx);
                        self.store_reg_raw(ins.dst, Reg::Rax);
                    } else {
                        let eq_lbl = self.a.create_label();
                        let neq_lbl = self.a.create_label();
                        let done = self.a.create_label();
                        self.load_reg_raw(Reg::Rax, ins.a);
                        self.load_reg_raw(Reg::Rdx, ins.b);
                        self.emit_strict_eq_branch(eq_lbl, neq_lbl);

                        self.a.bind_label(eq_lbl);
                        self.a.mov_r_imm64(
                            Reg::Rax,
                            if is_neq {
                                Value::FALSE.bits()
                            } else {
                                Value::TRUE.bits()
                            },
                        );
                        self.a.jmp(done);

                        self.a.bind_label(neq_lbl);
                        self.a.mov_r_imm64(
                            Reg::Rax,
                            if is_neq {
                                Value::TRUE.bits()
                            } else {
                                Value::FALSE.bits()
                            },
                        );

                        self.a.bind_label(done);
                        self.store_reg_raw(ins.dst, Reg::Rax);
                    }
                }
                Op::Lt | Op::Lte | Op::Gt | Op::Gte => {
                    let (cc, helper) = match ins.op {
                        Op::Lt => (Cc::L, loop_lt_checked as *const () as usize),
                        Op::Lte => (Cc::Le, loop_lte_checked as *const () as usize),
                        Op::Gt => (Cc::G, loop_gt_checked as *const () as usize),
                        Op::Gte => (Cc::Ge, loop_gte_checked as *const () as usize),
                        _ => unreachable!(),
                    };
                    let pa = self.is_unboxed_i32(ins.a);
                    let pb = self.is_unboxed_i32(ins.b);
                    let slow = self.a.create_label();
                    let done = self.a.create_label();

                    let lhs_reg = if let Some(ra) = pa {
                        ra
                    } else {
                        self.load_reg_raw(Reg::Rax, ins.a);
                        self.a.mov_rr(Reg::Rcx, Reg::Rax);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                        self.a.jcc(Cc::Ne, slow);
                        Reg::Rax
                    };
                    let rhs_reg = if let Some(rb) = pb {
                        rb
                    } else {
                        self.load_reg_raw(Reg::Rdx, ins.b);
                        self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                        self.a.jcc(Cc::Ne, slow);
                        Reg::Rdx
                    };

                    self.a.cmp32_rr(lhs_reg, rhs_reg);
                    self.a.setcc_zext(cc, Reg::Rcx);
                    self.a.mov_r_imm64(Reg::Rax, Value::FALSE.bits());
                    self.a.or_rr(Reg::Rax, Reg::Rcx);

                    self.a.bind_label(done);
                    self.store_reg_raw(ins.dst, Reg::Rax);

                    if pa.is_none() || pb.is_none() {
                        self.a.enter_cold();
                        self.a.bind_label(slow);
                        self.load_reg_raw(Reg::Rsi, ins.a);
                        self.load_reg_raw(Reg::Rdx, ins.b);
                        if self.may_be_u48(ins.a) {
                            self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
                        }
                        if self.may_be_u48(ins.b) {
                            self.emit_canon_u48_inline(Reg::Rdx, Reg::Rcx);
                        }
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a.call_abs(helper);
                        self.reload_objs_ptr();
                        self.a.test32_rr(Reg::Rax, Reg::Rax);
                        self.a.jcc(Cc::S, self.exc_lbl);
                        self.a.mov_r_imm64(Reg::Rcx, Value::FALSE.bits());
                        self.a.or_rr(Reg::Rax, Reg::Rcx);
                        self.a.jmp(done);
                        self.a.leave_cold();
                    }
                }
                Op::In => {
                    self.load_reg_canon(Reg::Rsi, ins.a, Reg::Rcx);
                    self.load_reg_canon(Reg::Rdx, ins.b, Reg::Rcx);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .call_abs(jit_v06_helpers::jit_in as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.store_reg_raw(ins.dst, Reg::Rax);
                }
                Op::Instanceof => {
                    let mut cell = Box::new(InstanceofIcCell::EMPTY);
                    let cell_ptr = (&mut *cell as *mut InstanceofIcCell) as usize;
                    self.instanceof_ics.push(cell);

                    let ret_false = self.a.create_label();
                    let slow = self.a.create_label();
                    let done = self.a.create_label();

                    self.load_reg_canon(Reg::Rdx, ins.a, Reg::Rcx);
                    self.load_reg_canon(Reg::Rcx, ins.b, Reg::R8);
                    self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);

                    self.a.mov_rr(Reg::R9, Reg::Rcx);
                    self.a.shr_ri(Reg::R9, 48);
                    self.a.cmp32_ri(Reg::R9, TAG_OBJ_HI);
                    self.a.jcc(Cc::Ne, slow);

                    self.a.mov32_rr(Reg::R9, Reg::Rcx);
                    self.a.cmp_rm32(Reg::R9, Reg::R8, 4);
                    self.a.jcc(Cc::Ne, slow);

                    self.a.mov_rm64(Reg::R9, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
                    self.a.cmp_rm64(Reg::R9, Reg::R8, 16);
                    self.a.jcc(Cc::Ne, slow);

                    self.a.mov_rr(Reg::R9, Reg::Rdx);
                    self.a.shr_ri(Reg::R9, 48);
                    self.a.cmp32_ri(Reg::R9, TAG_OBJ_HI);
                    self.a.jcc(Cc::Ne, ret_false);

                    self.a.mov32_rr(Reg::R9, Reg::Rdx);
                    self.a.shl_ri(Reg::R9, 6);
                    self.a.add_rr(Reg::R9, Reg::R12);
                    self.a.cmp_m8_i(Reg::R9, 4, ObjKind::Proxy as u8);
                    self.a.jcc(Cc::E, slow);

                    self.a.mov_rm32(Reg::R10, Reg::R9, 0);
                    self.a.cmp_rm32(Reg::R10, Reg::R8, 0);
                    self.a.jcc(Cc::Ne, slow);

                    self.a.mov_rm32(Reg::R9, Reg::R8, 12);
                    self.a.mov_r_imm64(Reg::Rax, Value::FALSE.bits());
                    self.a.or_rr(Reg::Rax, Reg::R9);

                    self.a.bind_label(done);
                    self.store_reg_raw(ins.dst, Reg::Rax);

                    self.a.enter_cold();
                    self.a.bind_label(ret_false);
                    self.a.mov_r_imm64(Reg::Rax, Value::FALSE.bits());
                    self.a.jmp(done);

                    self.a.bind_label(slow);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_rr(Reg::Rsi, Reg::R8);
                    self.a
                        .call_abs(jit_instanceof_fill_ic as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.a.jmp(done);
                    self.a.leave_cold();
                }

                // ---- Control Flow & Fused Compare-and-Jump ----
                Op::Jump => {
                    let target = ins.get_u32() as usize;
                    self.emit_jump_to(pc, target);
                }
                Op::JumpIfFalse => {
                    let target = ins.get_u32() as usize;
                    let taken = self.a.create_label();
                    let fall = self.a.create_label();
                    self.load_reg_raw(Reg::Rax, ins.dst);
                    self.emit_truthy_branch(fall, taken);
                    self.a.bind_label(taken);
                    self.emit_jump_to(pc, target);
                    self.a.bind_label(fall);
                }
                Op::JumpIfTrue => {
                    let target = ins.get_u32() as usize;
                    let taken = self.a.create_label();
                    let fall = self.a.create_label();
                    self.load_reg_raw(Reg::Rax, ins.dst);
                    self.emit_truthy_branch(taken, fall);
                    self.a.bind_label(taken);
                    self.emit_jump_to(pc, target);
                    self.a.bind_label(fall);
                }
                Op::JumpIfNullish | Op::JumpIfNotNullish => {
                    let target = ins.get_u32() as usize;
                    self.load_reg_raw(Reg::Rax, ins.dst);
                    self.a.and_ri(Reg::Rax, -2);
                    self.a.mov_r_imm64(Reg::Rcx, Value::UNDEFINED.bits());
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    let cc = if ins.op == Op::JumpIfNullish {
                        Cc::E
                    } else {
                        Cc::Ne
                    };
                    self.emit_jcc_to(cc, pc, target);
                }
                Op::LtJumpFalse | Op::LteJumpFalse | Op::GtJumpFalse | Op::GteJumpFalse => {
                    self.emit_cmp_jump_false(pc, ins);
                }
                Op::StrictEqJumpFalse | Op::StrictNeqJumpFalse => {
                    let target = ins.b as usize;
                    let is_neq = ins.op == Op::StrictNeqJumpFalse;
                    if let (Some(pa), Some(pb)) =
                        (self.is_unboxed_i32(ins.dst), self.is_unboxed_i32(ins.a))
                    {
                        self.a.cmp32_rr(pa, pb);
                        self.emit_jcc_to(if is_neq { Cc::E } else { Cc::Ne }, pc, target);
                    } else {
                        let taken = self.a.create_label();
                        let fall = self.a.create_label();
                        self.load_reg_raw(Reg::Rax, ins.dst);
                        self.load_reg_raw(Reg::Rdx, ins.a);
                        if is_neq {
                            self.emit_strict_eq_branch(taken, fall);
                        } else {
                            self.emit_strict_eq_branch(fall, taken);
                        }
                        self.a.bind_label(taken);
                        self.emit_jump_to(pc, target);
                        self.a.bind_label(fall);
                    }
                }

                // ---- Objects, Arrays & Inline Caches ----
                Op::NewObject => self.emit_new_object(ins.dst),
                Op::NewObjectLiteral => {
                    self.emit_new_object_literal(ins.dst, ins.a, ins.b, ins.flags);
                }
                Op::NewArray => {
                    let len = ins.b as usize;
                    if len == 0 {
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a.xor32_rr(Reg::Rsi, Reg::Rsi);
                        self.a.xor32_rr(Reg::Rdx, Reg::Rdx);
                        self.a.call_abs(jit_new_array_fast as *const () as usize);
                    } else {
                        self.prepare_contiguous_range(ins.a, len);
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a.lea(Reg::Rsi, Reg::R13, (ins.a as i32) * 8);
                        self.a.mov_r_imm32(Reg::Rdx, len as u32);
                        self.a.call_abs(jit_new_array_fast as *const () as usize);
                    }
                    self.reload_objs_ptr();
                    self.store_reg_raw(ins.dst, Reg::Rax);
                }
                Op::ArrayPush => {
                    self.load_reg_canon(Reg::Rsi, ins.dst, Reg::Rcx);
                    self.load_reg_canon(Reg::Rdx, ins.a, Reg::Rcx);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .call_abs(jit_v06_helpers::jit_array_push as *const () as usize);
                }
                Op::GetProp => self.emit_get_prop(pc, ins.dst, ins.a, ins.b),
                Op::SetProp => self.emit_set_prop(pc, ins.dst, ins.a, ins.b),
                Op::DefineProp => {
                    self.load_reg_canon(Reg::Rsi, ins.dst, Reg::Rcx);
                    self.load_reg_canon(Reg::Rdx, ins.a, Reg::Rcx);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rcx, self.chunk_idx as u32);
                    self.a.mov_r_imm32(Reg::R8, ins.b as u32);
                    self.a.mov_r_imm32(Reg::R9, ins.flags as u32);
                    self.a.call_abs(loop_define_prop as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                }
                Op::DeleteProp => {
                    self.load_reg_canon(Reg::Rsi, ins.a, Reg::Rcx);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rdx, self.chunk_idx as u32);
                    self.a.mov_r_imm32(Reg::Rcx, ins.b as u32);
                    self.a
                        .call_abs(jit_v06_helpers::jit_delete_prop as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.store_reg_raw(ins.dst, Reg::Rax);
                }
                Op::DefineComputedProp => {
                    self.load_reg_canon(Reg::Rsi, ins.dst, Reg::Rcx);
                    self.load_reg_canon(Reg::Rdx, ins.a, Reg::Rcx);
                    self.load_reg_canon(Reg::Rcx, ins.b, Reg::R8);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::R8, ins.flags as u32);
                    self.a
                        .call_abs(jit_v06_helpers::jit_define_computed_prop as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                }
                Op::GetElem => self.emit_get_elem(ins.dst, ins.a, ins.b),
                Op::SetElem => self.emit_set_elem(ins.dst, ins.a, ins.b),
                Op::DeleteElem => {
                    self.load_reg_canon(Reg::Rsi, ins.a, Reg::Rcx);
                    self.load_reg_canon(Reg::Rdx, ins.b, Reg::Rcx);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .mov_r_imm32(Reg::Rcx, u32::from(self.chunk.is_strict));
                    self.a
                        .call_abs(jit_v06_helpers::jit_delete_elem as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.store_reg_raw(ins.dst, Reg::Rax);
                }
                Op::GetLength => self.emit_get_length(ins.dst, ins.a),

                // ---- Closures, Calls, Construct, Return, Throw, Strings ----
                Op::CreateClosure => {
                    let target_idx = ins.get_u32();
                    let tch = &self.vm.program.chunks[target_idx as usize];
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rsi, target_idx);
                    if tch.upvalues.is_empty() {
                        let no_proto_init = (tch.is_arrow || tch.is_method)
                            && !tch.is_generator
                            && !tch.is_async
                            && tch.fn_length == tch.param_count;
                        if no_proto_init {
                            self.a
                                .call_abs(loop_create_closure_arrow_no_uv as *const () as usize);
                        } else {
                            self.a
                                .call_abs(jit_helpers::jit_create_closure as *const () as usize);
                        }
                    } else {
                        self.a
                            .call_abs(loop_create_closure_outer_uv as *const () as usize);
                    }
                    self.reload_objs_ptr();
                    self.store_reg_raw(ins.dst, Reg::Rax);
                }
                Op::Call => self.emit_call(pc, false, ins.dst, ins.a, ins.b, ins.flags),
                Op::CallThis => self.emit_call(pc, true, ins.dst, ins.a, ins.b, ins.flags),
                Op::Construct => self.emit_construct(pc, ins.dst, ins.a, ins.b, ins.flags),
                Op::Return => {
                    self.load_reg_canon(Reg::Rax, ins.a, Reg::Rcx);
                    self.a.jmp(self.epilogue_lbl);
                }
                Op::ReturnUndefined => {
                    self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                    self.a.jmp(self.epilogue_lbl);
                }
                Op::Throw => {
                    self.load_reg_canon(Reg::Rsi, ins.a, Reg::Rcx);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .call_abs(jit_v06_helpers::jit_throw as *const () as usize);
                    self.a.jmp(self.exc_lbl);
                }
                Op::RequireObjectCoercible => {
                    let throw_lbl = self.a.create_label();
                    self.load_reg_raw(Reg::Rax, ins.a);
                    self.a.mov_rr(Reg::Rcx, Reg::Rax);
                    self.a.and_ri(Reg::Rcx, -2);
                    self.a.mov_r_imm64(Reg::Rdx, Value::UNDEFINED.bits());
                    self.a.cmp_rr(Reg::Rcx, Reg::Rdx);
                    self.a.jcc(Cc::E, throw_lbl);

                    self.a.enter_cold();
                    self.a.bind_label(throw_lbl);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_rr(Reg::Rsi, Reg::Rax);
                    self.a.call_abs(
                        jit_v06_helpers::jit_require_object_coercible as *const () as usize,
                    );
                    self.reload_objs_ptr();
                    self.a.jmp(self.exc_lbl);
                    self.a.leave_cold();
                }
                Op::ConcatStr => {
                    let count = ins.b as usize;
                    if count > 0 {
                        self.prepare_contiguous_range(ins.a, count);
                    }
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.lea(Reg::Rsi, Reg::R13, (ins.a as i32) * 8);
                    self.a.mov_r_imm32(Reg::Rdx, count as u32);
                    self.a.call_abs(loop_concat_str as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.store_reg_raw(ins.dst, Reg::Rax);
                }

                // Rejected in `analyze_chunk`
                Op::PushHandler
                | Op::PopHandler
                | Op::EndFinally
                | Op::Yield
                | Op::YieldStar
                | Op::Await
                | Op::WrapPromise
                | Op::DynamicImport
                | Op::LoadImportMeta
                | Op::LoadSuperProto
                | Op::CreateClass
                | Op::DefineMethod
                | Op::LoadArguments
                | Op::CloseUpvalues
                | Op::ForInKeys
                | Op::IterInit
                | Op::IterNext
                | Op::IterClose
                | Op::ArraySpread
                | Op::ObjectSpread
                | Op::CallSpread
                | Op::ConstructSpread => {
                    unreachable!("ineligible op {:?} reached loop_compiler emitter", ins.op);
                }
            }
        }

        // ---- Register-Pinned & TAG_U48 Arithmetic Fast Paths ----

        fn emit_add(&mut self, dst: u16, a: u16, b: u16) {
            let can_u48 = self.may_be_u48(dst);
            let pa = self.is_unboxed_i32(a);
            let pb = self.is_unboxed_i32(b);
            let slow = self.a.create_label();
            let check_pos_ovf = self.a.create_label();
            let done = self.a.create_label();

            // Load/check `a` -> `RAX` (or directly use `pa`), `b` -> `RDX` (or directly use `pb`)
            if let Some(ra) = pa {
                self.a.mov32_rr(Reg::Rcx, ra);
            } else {
                self.load_reg_raw(Reg::Rax, a);
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, slow);
                self.a.mov32_rr(Reg::Rcx, Reg::Rax);
            }

            if let Some(rb) = pb {
                self.a.add32_rr(Reg::Rcx, rb);
            } else {
                self.load_reg_raw(Reg::Rdx, b);
                self.a.mov_rr(Reg::R8, Reg::Rdx);
                self.a.shr_ri(Reg::R8, 48);
                self.a.cmp32_ri(Reg::R8, TAG_INT_HI);
                self.a.jcc(Cc::Ne, slow);
                self.a.add32_rr(Reg::Rcx, Reg::Rdx);
            }
            self.a.jcc(Cc::O, if can_u48 { check_pos_ovf } else { slow });
            self.box_int_zext(Reg::Rax, Reg::Rcx);

            self.a.bind_label(done);
            self.store_reg_raw(dst, Reg::Rax);

            // ---- Cold path: positive i32+i32 -> TAG_U48, TAG_U48 + TAG_INT/TAG_U48, & C-ABI ----
            self.a.enter_cold();

            if can_u48 {
                // Positive `i32 + i32` overflow (`a32 >= 0 && b32 >= 0`) -> exact `TAG_U48`!
                self.a.bind_label(check_pos_ovf);
                if let Some(ra) = pa {
                    self.a.mov32_rr(Reg::Rcx, ra);
                } else {
                    self.a.mov32_rr(Reg::Rcx, Reg::Rax);
                }
                if let Some(rb) = pb {
                    self.a.mov32_rr(Reg::R8, rb);
                } else {
                    self.a.mov32_rr(Reg::R8, Reg::Rdx);
                }
                self.a.test32_rr(Reg::Rcx, Reg::Rcx);
                self.a.jcc(Cc::S, slow);
                self.a.test32_rr(Reg::R8, Reg::R8);
                self.a.jcc(Cc::S, slow);
                self.a.add_rr(Reg::Rcx, Reg::R8); // u64 sum in 2^31 .. 2^32 - 2
                self.a.mov_r_imm64(Reg::Rax, TAG_U48);
                self.a.or_rr(Reg::Rax, Reg::Rcx);
                self.a.jmp(done);
            }

            self.a.bind_label(slow);
            // Reload raw `a` -> RAX, `b` -> RDX cleanly (handles any early branch or unboxed reg)
            self.load_reg_raw(Reg::Rax, a);
            self.load_reg_raw(Reg::Rdx, b);

            let slow_c_abi = self.a.create_label();
            if can_u48 {
                let try_b_u48 = self.a.create_label();
                let try_both_u48 = self.a.create_label();

                // Fast `TAG_U48 + non-neg TAG_INT` (and `TAG_U48 + TAG_U48`):
                // `RAX = 0xFFFF_0000_0000_0000 + x`, `add rax, y` checks 48-bit overflow via CF!
                self.a.mov_rr(Reg::R8, Reg::Rax);
                self.a.shr_ri(Reg::R8, 48);
                self.a.mov_rr(Reg::R9, Reg::Rdx);
                self.a.shr_ri(Reg::R9, 48);

                self.a.cmp32_ri(Reg::R8, TAG_U48_HI);
                self.a.jcc(Cc::Ne, try_b_u48);

                self.a.cmp32_ri(Reg::R9, TAG_INT_HI);
                self.a.jcc(Cc::Ne, try_both_u48);
                self.a.test32_rr(Reg::Rdx, Reg::Rdx);
                self.a.jcc(Cc::S, slow_c_abi);
                self.a.mov32_rr(Reg::Rcx, Reg::Rdx);
                self.a.add_rr(Reg::Rax, Reg::Rcx);
                self.a.jcc(Cc::B, slow_c_abi); // CF=1 => exceeded 2^48-1!
                self.a.jmp(done);

                self.a.bind_label(try_both_u48);
                self.a.cmp32_ri(Reg::R9, TAG_U48_HI);
                self.a.jcc(Cc::Ne, slow_c_abi);
                self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                self.a.shl_ri(Reg::Rcx, 16);
                self.a.shr_ri(Reg::Rcx, 16);
                self.a.add_rr(Reg::Rax, Reg::Rcx);
                self.a.jcc(Cc::B, slow_c_abi);
                self.a.jmp(done);

                // Symmetric: `non-neg TAG_INT + TAG_U48`
                self.a.bind_label(try_b_u48);
                self.a.cmp32_ri(Reg::R9, TAG_U48_HI);
                self.a.jcc(Cc::Ne, slow_c_abi);
                self.a.cmp32_ri(Reg::R8, TAG_INT_HI);
                self.a.jcc(Cc::Ne, slow_c_abi);
                self.a.test32_rr(Reg::Rax, Reg::Rax);
                self.a.jcc(Cc::S, slow_c_abi);
                self.a.mov32_rr(Reg::Rcx, Reg::Rax);
                self.a.add_rr(Reg::Rdx, Reg::Rcx);
                self.a.jcc(Cc::B, slow_c_abi);
                self.a.mov_rr(Reg::Rax, Reg::Rdx);
                self.a.jmp(done);
            }

            self.a.bind_label(slow_c_abi);
            // Reload original `a` and `b` in case `TAG_U48` add carried and wrapped `RAX`/`RDX`!
            if can_u48 {
                self.load_reg_raw(Reg::Rax, a);
                self.load_reg_raw(Reg::Rdx, b);
            }
            if self.may_be_u48(a) {
                self.emit_canon_u48_inline(Reg::Rax, Reg::Rcx);
            }
            if self.may_be_u48(b) {
                self.emit_canon_u48_inline(Reg::Rdx, Reg::Rcx);
            }
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_rr(Reg::Rsi, Reg::Rax);
            self.a.call_abs(loop_add_slow as *const () as usize);
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);
            self.a.jmp(done);
            self.a.leave_cold();
        }

        fn emit_sub_mul(&mut self, op: Op, dst: u16, a: u16, b: u16) {
            let slow = self.a.create_label();
            let done = self.a.create_label();
            let pa = self.is_unboxed_i32(a);
            let pb = self.is_unboxed_i32(b);

            if let Some(ra) = pa {
                self.a.mov32_rr(Reg::Rcx, ra);
            } else {
                self.load_reg_raw(Reg::Rax, a);
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, slow);
                self.a.mov32_rr(Reg::Rcx, Reg::Rax);
            }
            let rhs_i32 = if let Some(rb) = pb {
                rb
            } else {
                self.load_reg_raw(Reg::Rdx, b);
                self.a.mov_rr(Reg::R8, Reg::Rdx);
                self.a.shr_ri(Reg::R8, 48);
                self.a.cmp32_ri(Reg::R8, TAG_INT_HI);
                self.a.jcc(Cc::Ne, slow);
                Reg::Rdx
            };

            match op {
                Op::Sub => {
                    self.a.sub32_rr(Reg::Rcx, rhs_i32);
                    self.a.jcc(Cc::O, slow);
                }
                Op::Mul => {
                    self.a.imul32_rr(Reg::Rcx, rhs_i32);
                    self.a.jcc(Cc::O, slow);
                    // Preserve -0.0 when 0 * negative or negative * 0!
                    let non_zero = self.a.create_label();
                    self.a.test32_rr(Reg::Rcx, Reg::Rcx);
                    self.a.jcc(Cc::Ne, non_zero);
                    if let Some(ra) = pa {
                        self.a.mov32_rr(Reg::R8, ra);
                    } else {
                        self.a.mov32_rr(Reg::R8, Reg::Rax);
                    }
                    self.a.or32_rr(Reg::R8, rhs_i32);
                    self.a.test32_rr(Reg::R8, Reg::R8);
                    self.a.jcc(Cc::S, slow);
                    self.a.bind_label(non_zero);
                }
                _ => unreachable!(),
            }
            self.box_int_zext(Reg::Rax, Reg::Rcx);

            self.a.bind_label(done);
            self.store_reg_raw(dst, Reg::Rax);

            self.a.enter_cold();
            self.a.bind_label(slow);
            self.load_reg_raw(Reg::Rsi, a);
            self.load_reg_raw(Reg::Rdx, b);
            if self.may_be_u48(a) {
                self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
            }
            if self.may_be_u48(b) {
                self.emit_canon_u48_inline(Reg::Rdx, Reg::Rcx);
            }
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            let helper = match op {
                Op::Sub => jit_helpers::jit_sub as *const () as usize,
                Op::Mul => jit_helpers::jit_mul as *const () as usize,
                _ => unreachable!(),
            };
            self.a.call_abs(helper);
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);
            self.a.jmp(done);
            self.a.leave_cold();
        }

        fn emit_add_int_imm(&mut self, dst: u16, a: u16, imm: i32) {
            let can_u48 = self.may_be_u48(dst);
            let pa = self.is_unboxed_i32(a);
            let slow = self.a.create_label();
            let check_pos_ovf = self.a.create_label();
            let done = self.a.create_label();

            if let Some(ra) = pa {
                self.a.mov32_rr(Reg::Rcx, ra);
            } else {
                self.load_reg_raw(Reg::Rax, a);
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, slow);
                self.a.mov32_rr(Reg::Rcx, Reg::Rax);
            }
            self.a.add32_ri(Reg::Rcx, imm);
            self.a.jcc(Cc::O, if can_u48 && imm > 0 { check_pos_ovf } else { slow });
            self.box_int_zext(Reg::Rax, Reg::Rcx);

            self.a.bind_label(done);
            self.store_reg_raw(dst, Reg::Rax);

            self.a.enter_cold();
            if can_u48 && imm > 0 {
                self.a.bind_label(check_pos_ovf);
                if let Some(ra) = pa {
                    self.a.mov32_rr(Reg::Rcx, ra);
                } else {
                    self.a.mov32_rr(Reg::Rcx, Reg::Rax);
                }
                self.a.test32_rr(Reg::Rcx, Reg::Rcx);
                self.a.jcc(Cc::S, slow);
                self.a.add_ri(Reg::Rcx, imm);
                self.a.mov_r_imm64(Reg::Rax, TAG_U48);
                self.a.or_rr(Reg::Rax, Reg::Rcx);
                self.a.jmp(done);
            }

            self.a.bind_label(slow);
            self.load_reg_raw(Reg::Rax, a);
            let slow_c_abi = self.a.create_label();
            if can_u48 && imm >= 0 {
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_U48_HI);
                self.a.jcc(Cc::Ne, slow_c_abi);
                self.a.add_ri(Reg::Rax, imm);
                self.a.jcc(Cc::B, slow_c_abi);
                self.a.jmp(done);
            }
            self.a.bind_label(slow_c_abi);
            if can_u48 && imm >= 0 {
                self.load_reg_raw(Reg::Rax, a);
            }
            if self.may_be_u48(a) {
                self.emit_canon_u48_inline(Reg::Rax, Reg::Rcx);
            }
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_rr(Reg::Rsi, Reg::Rax);
            self.a.mov_r_imm64(Reg::Rdx, Value::from_int(imm).bits());
            self.a.call_abs(loop_add_slow as *const () as usize);
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);
            self.a.jmp(done);
            self.a.leave_cold();
        }

        fn emit_inc_dec(&mut self, is_inc: bool, dst: u16) {
            // Fast Case 1: Proven non-overflowing `UnboxedI32` counter -> 1 instruction!
            if is_inc {
                if let Some(pdst) = self.is_unboxed_i32(dst) {
                    self.a.add32_ri(pdst, 1);
                    return;
                }
            }

            // Fast Case 2: Pinned `Boxed` register -> zero memory traffic, in-place `add preg, 1`!
            let can_u48 = is_inc && self.may_be_u48(dst);
            if let Some(pdst) = self.is_pinned_boxed(dst) {
                if is_inc {
                    let slow_tag = self.a.create_label();
                    let slow_edge = self.a.create_label();
                    let slow_c_abi = self.a.create_label();
                    let done = self.a.create_label();

                    self.a.mov_rr(Reg::Rcx, pdst);
                    self.a.shr_ri(Reg::Rcx, 48);
                    self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                    self.a.jcc(Cc::Ne, slow_tag);
                    // Unsigned `< 0x7FFF_FFFF` simultaneously guarantees `0 <= i <= i32::MAX - 1`!
                    self.a.cmp32_ri(pdst, i32::MAX);
                    self.a.jcc(Cc::Ae, slow_edge);
                    self.a.add_ri(pdst, 1); // 1 instruction in-place, ZERO re-boxing!

                    self.a.bind_label(done);

                    self.a.enter_cold();
                    // Handle negative i32 (`add32 + rebox`) AND `i32::MAX -> TAG_U48(2147483648)`!
                    self.a.bind_label(slow_edge);
                    let is_neg_i32 = self.a.create_label();
                    self.a.cmp32_ri(pdst, i32::MAX);
                    self.a.jcc(Cc::Ne, is_neg_i32);
                    if can_u48 {
                        self.a
                            .mov_r_imm64(pdst, TAG_U48 | 0x0000_0000_8000_0000u64);
                        self.a.jmp(done);
                    } else {
                        self.a.jmp(slow_c_abi);
                    }
                    self.a.bind_label(is_neg_i32);
                    self.a.mov32_rr(Reg::Rcx, pdst);
                    self.a.add32_ri(Reg::Rcx, 1);
                    self.box_int_zext(pdst, Reg::Rcx);
                    self.a.jmp(done);

                    // Non-TAG_INT: check `TAG_U48` in-place increment (`add pdst, 1; jc slow`)
                    self.a.bind_label(slow_tag);
                    if can_u48 {
                        self.a.cmp32_ri(Reg::Rcx, TAG_U48_HI);
                        self.a.jcc(Cc::Ne, slow_c_abi);
                        self.a.mov_rr(Reg::Rax, pdst);
                        self.a.add_ri(Reg::Rax, 1);
                        self.a.jcc(Cc::B, slow_c_abi);
                        self.a.mov_rr(pdst, Reg::Rax);
                        self.a.jmp(done);
                    }

                    self.a.bind_label(slow_c_abi);
                    self.a.mov_rr(Reg::Rsi, pdst);
                    if self.may_be_u48(dst) {
                        self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
                    }
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rdx, 1);
                    self.a
                        .call_abs(jit_helpers::jit_inc_dec as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.a.mov_rr(pdst, Reg::Rax);
                    self.a.jmp(done);
                    self.a.leave_cold();
                    return;
                } else {
                    let slow = self.a.create_label();
                    let done = self.a.create_label();
                    self.a.mov_rr(Reg::Rcx, pdst);
                    self.a.shr_ri(Reg::Rcx, 48);
                    self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                    self.a.jcc(Cc::Ne, slow);
                    self.a.mov32_rr(Reg::Rcx, pdst);
                    self.a.sub32_ri(Reg::Rcx, 1);
                    self.a.jcc(Cc::O, slow);
                    self.box_int_zext(pdst, Reg::Rcx);
                    self.a.bind_label(done);

                    self.a.enter_cold();
                    self.a.bind_label(slow);
                    self.a.mov_rr(Reg::Rsi, pdst);
                    if self.may_be_u48(dst) {
                        self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
                    }
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rdx, (-1i32) as u32);
                    self.a
                        .call_abs(jit_helpers::jit_inc_dec as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.a.mov_rr(pdst, Reg::Rax);
                    self.a.jmp(done);
                    self.a.leave_cold();
                    return;
                }
            }

            // General non-pinned `Inc` / `Dec`
            let delta = if is_inc { 1i32 } else { -1i32 };
            let slow = self.a.create_label();
            let done = self.a.create_label();
            self.load_reg_raw(Reg::Rax, dst);
            self.a.mov_rr(Reg::Rcx, Reg::Rax);
            self.a.shr_ri(Reg::Rcx, 48);
            self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
            self.a.jcc(Cc::Ne, slow);

            self.a.mov32_rr(Reg::Rcx, Reg::Rax);
            if is_inc {
                self.a.add32_ri(Reg::Rcx, 1);
            } else {
                self.a.sub32_ri(Reg::Rcx, 1);
            }
            self.a.jcc(Cc::O, slow);
            self.box_int_zext(Reg::Rax, Reg::Rcx);

            self.a.bind_label(done);
            self.store_reg_raw(dst, Reg::Rax);

            self.a.enter_cold();
            self.a.bind_label(slow);
            let slow_c_abi = self.a.create_label();
            if can_u48 {
                let not_max = self.a.create_label();
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, not_max);
                self.a.cmp32_ri(Reg::Rax, i32::MAX);
                self.a.jcc(Cc::Ne, slow_c_abi);
                self.a
                    .mov_r_imm64(Reg::Rax, TAG_U48 | 0x0000_0000_8000_0000u64);
                self.a.jmp(done);

                self.a.bind_label(not_max);
                self.a.cmp32_ri(Reg::Rcx, TAG_U48_HI);
                self.a.jcc(Cc::Ne, slow_c_abi);
                self.a.add_ri(Reg::Rax, 1);
                self.a.jcc(Cc::B, slow_c_abi);
                self.a.jmp(done);
            }
            self.a.bind_label(slow_c_abi);
            if can_u48 {
                self.load_reg_raw(Reg::Rax, dst);
            }
            if self.may_be_u48(dst) {
                self.emit_canon_u48_inline(Reg::Rax, Reg::Rcx);
            }
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_rr(Reg::Rsi, Reg::Rax);
            self.a.mov_r_imm32(Reg::Rdx, delta as u32);
            self.a
                .call_abs(jit_helpers::jit_inc_dec as *const () as usize);
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);
            self.a.jmp(done);
            self.a.leave_cold();
        }

        fn emit_bit_binop(&mut self, pc: usize, op: Op, dst: u16, a: u16, b: u16) {
            let op_id: u32 = match op {
                Op::BitAnd => 0,
                Op::BitOr => 1,
                Op::BitXor => 2,
                Op::Shl => 3,
                Op::Shr => 4,
                Op::Ushr => 5,
                _ => unreachable!(),
            };
            let pa = self.is_unboxed_i32(a);
            let pb = self.is_unboxed_i32(b);
            let pdst = self.is_unboxed_i32(dst);
            let rhs_k = self.plan.rhs_const_i32.get(pc).copied().flatten();

            // Fast Case 1a: `lhs` is `UnboxedI32` AND `rhs` is proven intra-block constant `i32`!
            if let (Some(ra), Some(k)) = (pa, rhs_k) {
                let target = pdst.unwrap_or(Reg::R8);
                if target != ra {
                    self.a.mov32_rr(target, ra);
                }
                match op {
                    Op::BitAnd => self.a.and32_ri(target, k),
                    Op::BitOr => {
                        if k != 0 {
                            self.a.mov_r_imm32(Reg::Rcx, k as u32);
                            self.a.or32_rr(target, Reg::Rcx);
                        }
                    }
                    Op::BitXor => self.a.xor32_ri(target, k),
                    Op::Shl => {
                        let sh = (k as u32) & 31;
                        if sh != 0 {
                            self.a.mov_r_imm32(Reg::Rcx, sh);
                            self.a.shl32_cl(target);
                        }
                    }
                    Op::Shr => {
                        let sh = (k as u32) & 31;
                        if sh != 0 {
                            self.a.mov_r_imm32(Reg::Rcx, sh);
                            self.a.sar32_cl(target);
                        }
                    }
                    Op::Ushr => {
                        let sh = (k as u32) & 31;
                        if sh != 0 {
                            self.a.mov_r_imm32(Reg::Rcx, sh);
                            self.a.shr32_cl(target);
                        } else if pdst.is_none() {
                            let as_f64 = self.a.create_label();
                            let done = self.a.create_label();
                            self.a.test32_rr(target, target);
                            self.a.jcc(Cc::S, as_f64);
                            self.box_int_zext(Reg::Rax, target);
                            self.a.jmp(done);
                            self.a.bind_label(as_f64);
                            self.a.cvtsi2sd_xmm0_r64(target);
                            self.a.movq_r64_xmm0(Reg::Rax);
                            self.a.bind_label(done);
                            self.store_reg_raw(dst, Reg::Rax);
                            return;
                        }
                    }
                    _ => unreachable!(),
                }
                if pdst.is_none() {
                    self.box_int_zext(Reg::Rax, target);
                    self.store_reg_raw(dst, Reg::Rax);
                }
                return;
            }

            // Fast Case 1b: BOTH operands are `UnboxedI32` -> 1-2 raw instructions, ZERO tag checks!
            if let (Some(ra), Some(rb)) = (pa, pb) {
                let target = pdst.unwrap_or(Reg::R8);
                match op {
                    Op::BitAnd => {
                        if target == ra {
                            self.a.and32_rr(target, rb);
                        } else if target == rb {
                            self.a.and32_rr(target, ra);
                        } else {
                            self.a.mov32_rr(target, ra);
                            self.a.and32_rr(target, rb);
                        }
                    }
                    Op::BitOr => {
                        if target == ra {
                            self.a.or32_rr(target, rb);
                        } else if target == rb {
                            self.a.or32_rr(target, ra);
                        } else {
                            self.a.mov32_rr(target, ra);
                            self.a.or32_rr(target, rb);
                        }
                    }
                    Op::BitXor => {
                        if target == ra {
                            self.a.xor32_rr(target, rb);
                        } else if target == rb {
                            self.a.xor32_rr(target, ra);
                        } else {
                            self.a.mov32_rr(target, ra);
                            self.a.xor32_rr(target, rb);
                        }
                    }
                    Op::Shl => {
                        self.a.mov32_rr(Reg::Rcx, rb);
                        if target != ra {
                            self.a.mov32_rr(target, ra);
                        }
                        self.a.shl32_cl(target);
                    }
                    Op::Shr => {
                        self.a.mov32_rr(Reg::Rcx, rb);
                        if target != ra {
                            self.a.mov32_rr(target, ra);
                        }
                        self.a.sar32_cl(target);
                    }
                    Op::Ushr => {
                        self.a.mov32_rr(Reg::Rcx, rb);
                        if target != ra {
                            self.a.mov32_rr(target, ra);
                        }
                        self.a.shr32_cl(target);
                        if pdst.is_none() {
                            let as_f64 = self.a.create_label();
                            let done = self.a.create_label();
                            self.a.test32_rr(target, target);
                            self.a.jcc(Cc::S, as_f64);
                            self.box_int_zext(Reg::Rax, target);
                            self.a.jmp(done);
                            self.a.bind_label(as_f64);
                            self.a.cvtsi2sd_xmm0_r64(target);
                            self.a.movq_r64_xmm0(Reg::Rax);
                            self.a.bind_label(done);
                            self.store_reg_raw(dst, Reg::Rax);
                            return;
                        }
                    }
                    _ => unreachable!(),
                }
                if pdst.is_none() {
                    self.box_int_zext(Reg::Rax, target);
                    self.store_reg_raw(dst, Reg::Rax);
                }
                return;
            }

            // General Case (supports any mix of UnboxedI32, Pinned Boxed, and stack slots!)
            let slow = self.a.create_label();
            let done = self.a.create_label();

            let lhs_reg = if let Some(ra) = pa {
                ra
            } else {
                self.load_reg_raw(Reg::Rax, a);
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                if self.may_be_u48(a) {
                    let lhs_ok = self.a.create_label();
                    self.a.jcc(Cc::E, lhs_ok);
                    self.a.cmp32_ri(Reg::Rcx, TAG_U48_HI);
                    self.a.jcc(Cc::Ne, slow);
                    self.a.bind_label(lhs_ok);
                } else {
                    self.a.jcc(Cc::Ne, slow);
                }
                Reg::Rax
            };
            let rhs_reg = if let Some(rb) = pb {
                rb
            } else if let Some(k) = rhs_k {
                self.a.mov_r_imm32(Reg::Rdx, k as u32);
                Reg::Rdx
            } else {
                self.load_reg_raw(Reg::Rdx, b);
                self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                if self.may_be_u48(b) {
                    let rhs_ok = self.a.create_label();
                    self.a.jcc(Cc::E, rhs_ok);
                    self.a.cmp32_ri(Reg::Rcx, TAG_U48_HI);
                    self.a.jcc(Cc::Ne, slow);
                    self.a.bind_label(rhs_ok);
                } else {
                    self.a.jcc(Cc::Ne, slow);
                }
                Reg::Rdx
            };

            match op {
                Op::BitAnd => {
                    self.a.mov32_rr(Reg::R8, lhs_reg);
                    self.a.and32_rr(Reg::R8, rhs_reg);
                }
                Op::BitOr => {
                    self.a.mov32_rr(Reg::R8, lhs_reg);
                    self.a.or32_rr(Reg::R8, rhs_reg);
                }
                Op::BitXor => {
                    self.a.mov32_rr(Reg::R8, lhs_reg);
                    self.a.xor32_rr(Reg::R8, rhs_reg);
                }
                Op::Shl => {
                    self.a.mov32_rr(Reg::R8, lhs_reg);
                    self.a.mov32_rr(Reg::Rcx, rhs_reg);
                    self.a.shl32_cl(Reg::R8);
                }
                Op::Shr => {
                    self.a.mov32_rr(Reg::R8, lhs_reg);
                    self.a.mov32_rr(Reg::Rcx, rhs_reg);
                    self.a.sar32_cl(Reg::R8);
                }
                Op::Ushr => {
                    self.a.mov32_rr(Reg::R8, lhs_reg);
                    self.a.mov32_rr(Reg::Rcx, rhs_reg);
                    self.a.shr32_cl(Reg::R8);
                }
                _ => unreachable!(),
            }

            if let Some(pd) = pdst {
                self.a.mov32_rr(pd, Reg::R8);
                self.a.bind_label(done);
            } else {
                if op == Op::Ushr {
                    let as_f64 = self.a.create_label();
                    self.a.test32_rr(Reg::R8, Reg::R8);
                    self.a.jcc(Cc::S, as_f64);
                    self.box_int_zext(Reg::Rax, Reg::R8);
                    self.a.jmp(done);
                    self.a.bind_label(as_f64);
                    self.a.cvtsi2sd_xmm0_r64(Reg::R8);
                    self.a.movq_r64_xmm0(Reg::Rax);
                } else {
                    self.box_int_zext(Reg::Rax, Reg::R8);
                }
                self.a.bind_label(done);
                self.store_reg_raw(dst, Reg::Rax);
            }

            self.a.enter_cold();
            self.a.bind_label(slow);
            self.load_reg_raw(Reg::Rdx, a);
            self.load_reg_raw(Reg::Rcx, b);
            if self.may_be_u48(a) {
                self.emit_canon_u48_inline(Reg::Rdx, Reg::R8);
            }
            if self.may_be_u48(b) {
                self.emit_canon_u48_inline(Reg::Rcx, Reg::R8);
            }
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_r_imm32(Reg::Rsi, op_id);
            self.a.call_abs(loop_bit_op as *const () as usize);
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);
            if let Some(pd) = pdst {
                // Proven non-BigInt by Pass 1 theorem -> `RAX` is guaranteed `TAG_INT`!
                self.a.mov32_rr(pd, Reg::Rax);
            }
            self.a.jmp(done);
            self.a.leave_cold();
        }

        fn emit_cmp_jump_false(&mut self, pc: usize, ins: Instr) {
            let target = ins.b as usize;
            let (false_cc, helper) = match ins.op {
                Op::LtJumpFalse => (Cc::Ge, loop_lt_checked as *const () as usize),
                Op::LteJumpFalse => (Cc::G, loop_lte_checked as *const () as usize),
                Op::GtJumpFalse => (Cc::Le, loop_gt_checked as *const () as usize),
                Op::GteJumpFalse => (Cc::L, loop_gte_checked as *const () as usize),
                _ => unreachable!(),
            };
            let pa = self.is_unboxed_i32(ins.dst);
            let pb = self.is_unboxed_i32(ins.a);

            // Fast Case: BOTH `lhs` and `rhs` are `UnboxedI32` -> 2 instructions!
            if let (Some(ra), Some(rb)) = (pa, pb) {
                self.a.cmp32_rr(ra, rb);
                self.emit_jcc_to(false_cc, pc, target);
                return;
            }

            let slow = self.a.create_label();
            let fall = self.a.create_label();

            // Operate directly on pinned `Boxed` or `UnboxedI32` registers with zero memory ops!
            let lhs_reg = if let Some(ra) = pa {
                ra
            } else if let Some(ra) = self.is_pinned_boxed(ins.dst) {
                self.a.mov_rr(Reg::Rcx, ra);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, slow);
                ra
            } else {
                self.load_reg_raw(Reg::Rax, ins.dst);
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, slow);
                Reg::Rax
            };

            let rhs_reg = if let Some(rb) = pb {
                rb
            } else if let Some(rb) = self.is_pinned_boxed(ins.a) {
                self.a.mov_rr(Reg::Rcx, rb);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, slow);
                rb
            } else {
                self.load_reg_raw(Reg::Rdx, ins.a);
                self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, slow);
                Reg::Rdx
            };

            self.a.cmp32_rr(lhs_reg, rhs_reg);
            if target > pc {
                self.a.jcc(false_cc, self.pc_labels[target]);
                self.a.bind_label(fall);

                self.a.enter_cold();
                self.a.bind_label(slow);
                self.load_reg_raw(Reg::Rsi, ins.dst);
                self.load_reg_raw(Reg::Rdx, ins.a);
                if self.may_be_u48(ins.dst) {
                    self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
                }
                if self.may_be_u48(ins.a) {
                    self.emit_canon_u48_inline(Reg::Rdx, Reg::Rcx);
                }
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.call_abs(helper);
                self.reload_objs_ptr();
                self.a.test32_rr(Reg::Rax, Reg::Rax);
                self.a.jcc(Cc::S, self.exc_lbl);
                self.a.jcc(Cc::E, self.pc_labels[target]);
                self.a.jmp(fall);
                self.a.leave_cold();
            } else {
                self.emit_jcc_to(false_cc, pc, target);
                self.a.jmp(fall);

                self.a.bind_label(slow);
                self.load_reg_raw(Reg::Rsi, ins.dst);
                self.load_reg_raw(Reg::Rdx, ins.a);
                if self.may_be_u48(ins.dst) {
                    self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
                }
                if self.may_be_u48(ins.a) {
                    self.emit_canon_u48_inline(Reg::Rdx, Reg::Rcx);
                }
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.call_abs(helper);
                self.reload_objs_ptr();
                self.a.test32_rr(Reg::Rax, Reg::Rax);
                self.a.jcc(Cc::S, self.exc_lbl);
                self.emit_jcc_to(Cc::E, pc, target);

                self.a.bind_label(fall);
            }
        }

        // ---- Object / Property / Element / Length Fast Paths ----

        fn emit_new_object(&mut self, dst: u16) {
            let refill = self.a.create_label();
            let have_free = self.a.create_label();
            let done = self.a.create_label();

            self.a.mov_rm32(Reg::Rax, Reg::Rbx, VM_JIT_FREE_BUF_LEN_OFF);
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::E, refill);

            self.a.bind_label(have_free);
            self.a.sub32_ri(Reg::Rax, 1);
            self.a.mov_mr32(Reg::Rbx, VM_JIT_FREE_BUF_LEN_OFF, Reg::Rax);
            self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_JIT_FREE_BUF_PTR_OFF);
            self.a.mov_rm32_sib(Reg::Rdx, Reg::Rcx, Reg::Rax, 4, 0);

            self.a.mov_rr(Reg::R8, Reg::Rdx);
            self.a.shl_ri(Reg::R8, 6);
            self.a.add_rr(Reg::R8, Reg::R12);
            self.a
                .mov_rm32(Reg::Rax, Reg::Rbx, VM_PLAIN_ROOT_SHAPE_OFF);
            self.a.mov_mr64(Reg::R8, 0, Reg::Rax);
            self.a.mov_mi64_sext(Reg::R8, 8, -1);
            self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
            for slot_i in 0..INLINE_SLOTS {
                self.a
                    .mov_mr64(Reg::R8, (16 + slot_i * 8) as i32, Reg::Rax);
            }
            self.a.mov_r_imm64(Reg::Rax, TAG_OBJ);
            self.a.or_rr(Reg::Rax, Reg::Rdx);

            self.a.bind_label(done);
            self.store_reg_raw(dst, Reg::Rax);

            self.a.enter_cold();
            self.a.bind_label(refill);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a
                .call_abs(jit_helpers::jit_refill_obj_slab as *const () as usize);
            self.reload_objs_ptr();
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::Ne, have_free);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a
                .call_abs(jit_helpers::jit_new_object as *const () as usize);
            self.reload_objs_ptr();
            self.a.jmp(done);
            self.a.leave_cold();
        }

        fn emit_new_object_literal(&mut self, dst: u16, site_raw: u16, base_reg: u16, flags: u8) {
            let count = flags as usize;
            let site_idx = site_raw as usize;
            let site_inline_ok = count <= INLINE_SLOTS
                && self
                    .chunk
                    .obj_sites
                    .get(site_idx)
                    .is_some_and(|s| s.keys.len() == count);
            if site_inline_ok {
                let pre_shape = self
                    .chunk
                    .obj_sites
                    .get(site_idx)
                    .and_then(|site| {
                        let sid = site.cached_shape_id;
                        if sid == u32::MAX {
                            return None;
                        }
                        let sh = self.vm.heap.shapes.get(sid);
                        if sh.has_own_accessor
                            || sh.proto != self.vm.heap.object_proto
                            || sh.prop_order.len() != count
                        {
                            return None;
                        }
                        for (i, &k) in site.keys.iter().enumerate() {
                            if sh.lookup(k) != Some(i as u16) {
                                return None;
                            }
                        }
                        Some(sid)
                    })
                    .unwrap_or(u32::MAX);
                let mut cell = Box::new(LoopObjLitIcCell::new(pre_shape));
                let cell_ptr = (&mut *cell as *mut LoopObjLitIcCell) as usize;
                self.obj_lit_ics.push(cell);

                let resolve_shape = self.a.create_label();
                let have_shape = self.a.create_label();
                let refill = self.a.create_label();
                let have_free = self.a.create_label();
                let slow = self.a.create_label();
                let done = self.a.create_label();

                self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
                self.a.mov_rm32(Reg::R9, Reg::R8, 0);
                self.a.cmp32_ri(Reg::R9, -1);
                self.a.jcc(Cc::E, resolve_shape);

                self.a.bind_label(have_shape);
                self.a.mov_rm32(Reg::Rax, Reg::Rbx, VM_JIT_FREE_BUF_LEN_OFF);
                self.a.test32_rr(Reg::Rax, Reg::Rax);
                self.a.jcc(Cc::E, refill);

                self.a.bind_label(have_free);
                self.a.sub32_ri(Reg::Rax, 1);
                self.a.mov_mr32(Reg::Rbx, VM_JIT_FREE_BUF_LEN_OFF, Reg::Rax);
                self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_JIT_FREE_BUF_PTR_OFF);
                self.a.mov_rm32_sib(Reg::Rdx, Reg::Rcx, Reg::Rax, 4, 0);

                self.a.mov_rr(Reg::R8, Reg::Rdx);
                self.a.shl_ri(Reg::R8, 6);
                self.a.add_rr(Reg::R8, Reg::R12);
                if count > 0 {
                    self.a.mov_r_imm64(Reg::Rax, (count as u64) << 48);
                    self.a.or_rr(Reg::R9, Reg::Rax);
                }
                self.a.mov_mr64(Reg::R8, 0, Reg::R9);
                self.a.mov_mi64_sext(Reg::R8, 8, -1);

                for i in 0..count {
                    self.load_reg_canon(Reg::Rax, base_reg + i as u16, Reg::Rcx);
                    self.a.mov_mr64(Reg::R8, (16 + i * 8) as i32, Reg::Rax);
                }
                if count < INLINE_SLOTS {
                    self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                    for i in count..INLINE_SLOTS {
                        self.a.mov_mr64(Reg::R8, (16 + i * 8) as i32, Reg::Rax);
                    }
                }
                self.a.mov_r_imm64(Reg::Rax, TAG_OBJ);
                self.a.or_rr(Reg::Rax, Reg::Rdx);

                self.a.bind_label(done);
                self.store_reg_raw(dst, Reg::Rax);

                self.a.enter_cold();
                self.a.bind_label(resolve_shape);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_r_imm32(Reg::Rsi, self.chunk_idx as u32);
                self.a.mov_r_imm32(Reg::Rdx, site_raw as u32);
                self.a.mov_r_imm32(Reg::Rcx, count as u32);
                self.a
                    .call_abs(loop_resolve_obj_lit_shape as *const () as usize);
                self.a.cmp32_ri(Reg::Rax, -1);
                self.a.jcc(Cc::E, slow);
                self.a.mov32_rr(Reg::R9, Reg::Rax);
                self.a.jmp(have_shape);

                self.a.bind_label(refill);
                self.a.mov_mr64(Reg::Rsp, TMP_SLOT_OFF, Reg::R9);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a
                    .call_abs(jit_helpers::jit_refill_obj_slab as *const () as usize);
                self.reload_objs_ptr();
                self.a.test32_rr(Reg::Rax, Reg::Rax);
                self.a.jcc(Cc::E, slow);
                self.a.mov_rm64(Reg::R9, Reg::Rsp, TMP_SLOT_OFF);
                self.a.jmp(have_free);

                self.a.bind_label(slow);
                // Sync pinned & canonicalize inline (safe inside cold!)
                for i in 0..count {
                    let r = base_reg + i as u16;
                    self.load_reg_raw(Reg::Rax, r);
                    if self.may_be_u48(r) {
                        self.emit_canon_u48_inline(Reg::Rax, Reg::Rcx);
                    }
                    self.a.mov_mr64(Reg::R13, (r as i32) * 8, Reg::Rax);
                }
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_r_imm32(Reg::Rsi, self.chunk_idx as u32);
                self.a.mov_r_imm32(Reg::Rdx, site_raw as u32);
                self.a.lea(Reg::Rcx, Reg::R13, (base_reg as i32) * 8);
                self.a.mov_r_imm32(Reg::R8, count as u32);
                self.a
                    .call_abs(jit_helpers::jit_new_object_literal as *const () as usize);
                self.reload_objs_ptr();
                self.a.jmp(done);
                self.a.leave_cold();
            } else {
                if count > 0 {
                    self.prepare_contiguous_range(base_reg, count);
                }
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_r_imm32(Reg::Rsi, self.chunk_idx as u32);
                self.a.mov_r_imm32(Reg::Rdx, site_raw as u32);
                self.a.lea(Reg::Rcx, Reg::R13, (base_reg as i32) * 8);
                self.a.mov_r_imm32(Reg::R8, count as u32);
                self.a
                    .call_abs(jit_helpers::jit_new_object_literal as *const () as usize);
                self.reload_objs_ptr();
                self.store_reg_raw(dst, Reg::Rax);
            }
        }

        fn emit_get_prop(&mut self, pc: usize, dst: u16, obj_reg: u16, ic_idx: u16) {
            debug_assert!(self.prop_arena_idx < self.prop_arena_len);
            let cell_ref = unsafe { &mut *self.prop_arena_ptr.add(self.prop_arena_idx) };
            let cell_ptr = (cell_ref as *mut LoopPropIcCell) as usize;
            self.prop_arena_idx += 1;

            let prop_ic = self.chunk.prop_ics[ic_idx as usize];
            let atom = prop_ic.atom;
            let is_special_prop = matches!(atom, atoms::LENGTH | atoms::NAME | atoms::SIZE);

            // Inspect warm `chunk.prop_ics[ic_idx]` snapshot for direct monomorphic fast path AND
            // pre-seed `LoopPropIcCell` so the very first run hits with zero C-ABI calls!
            let mut mono_own_inline: Option<(u32, i32)> = None;
            if prop_ic.state == 1 && prop_ic.shape_id != u32::MAX {
                let sh = self.vm.heap.shapes.get(prop_ic.shape_id);
                if !sh.has_own_accessor && sh.lookup(atom) == Some(prop_ic.slot) {
                    if (prop_ic.slot as usize) < INLINE_SLOTS {
                        let byte_off = 16 + (prop_ic.slot as i32) * 8;
                        mono_own_inline = Some((prop_ic.shape_id, byte_off));
                        cell_ref.insert_mru(prop_ic.shape_id, byte_off as u32, u32::MAX, 0);
                    } else {
                        let enc =
                            0x8000_0000 | (((prop_ic.slot as usize) - INLINE_SLOTS) as u32 * 8);
                        cell_ref.insert_mru(prop_ic.shape_id, enc, u32::MAX, 0);
                    }
                }
            } else if prop_ic.state == 3
                && !is_special_prop
                && prop_ic.shape_id != u32::MAX
                && prop_ic.proto_obj != u32::MAX
            {
                let sh = self.vm.heap.shapes.get(prop_ic.shape_id);
                if !sh.has_own_accessor {
                    if let Some((poid, slot)) =
                        resolve_proto_slot_clean(self.vm, prop_ic.shape_id, atom)
                    {
                        if poid == prop_ic.proto_obj && slot == prop_ic.slot {
                            cell_ref.insert_mru(
                                prop_ic.shape_id,
                                0x4000_0000 | (slot as u32),
                                poid,
                                self.vm.proto_epoch,
                            );
                        }
                    }
                }
            } else if prop_ic.state == 4 {
                let n = (prop_ic.pic_len as usize).min(4);
                for e in prop_ic.entries[..n].iter().rev() {
                    if e.shape_id == u32::MAX {
                        continue;
                    }
                    let sh = self.vm.heap.shapes.get(e.shape_id);
                    if sh.has_own_accessor {
                        continue;
                    }
                    if e.kind == 1 && sh.lookup(atom) == Some(e.slot) {
                        let enc = if (e.slot as usize) < INLINE_SLOTS {
                            16u32 + (e.slot as u32) * 8
                        } else {
                            0x8000_0000 | (((e.slot as usize) - INLINE_SLOTS) as u32 * 8)
                        };
                        cell_ref.insert_mru(e.shape_id, enc, u32::MAX, 0);
                    } else if e.kind == 3 && !is_special_prop && e.proto_obj != u32::MAX {
                        if let Some((poid, slot)) =
                            resolve_proto_slot_clean(self.vm, e.shape_id, atom)
                        {
                            if poid == e.proto_obj && slot == e.slot {
                                cell_ref.insert_mru(
                                    e.shape_id,
                                    0x4000_0000 | (slot as u32),
                                    poid,
                                    self.vm.proto_epoch,
                                );
                            }
                        }
                    }
                }
            }

            let not_obj = self.a.create_label();
            let try_ic0 = self.a.create_label();
            let try1 = self.a.create_label();
            let try2 = self.a.create_label();
            let try3 = self.a.create_label();
            let stub_probe = self.a.create_label();
            let stub_own = self.a.create_label();
            let stub_ov = self.a.create_label();
            let ov_hit = self.a.create_label();
            let proto_hits = [
                self.a.create_label(),
                self.a.create_label(),
                self.a.create_label(),
                self.a.create_label(),
            ];
            let check_proto_epoch = self.a.create_label();
            let proto_ov = self.a.create_label();
            let neg_hit = self.a.create_label();
            let slow = self.a.create_label();
            let done = self.a.create_label();

            // RSI holds `obj` intact all the way to `slow`!
            self.load_reg_canon(Reg::Rsi, obj_reg, Reg::Rcx);
            self.a.mov_rr(Reg::Rcx, Reg::Rsi);
            self.a.shr_ri(Reg::Rcx, 48);
            self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
            self.a.jcc(Cc::Ne, if atom != atoms::LENGTH { not_obj } else { slow });

            self.a.mov32_rr(Reg::Rdx, Reg::Rsi);
            self.a.shl_ri(Reg::Rdx, 6);
            self.a.add_rr(Reg::Rdx, Reg::R12); // RDX = &objects[oid]
            if is_special_prop {
                self.a.cmp_m8_i(Reg::Rdx, 4, ObjKind::Plain as u8);
                self.a.jcc(Cc::Ne, slow);
            } else {
                self.a.cmp_m8_i(Reg::Rdx, 4, ObjKind::Proxy as u8);
                self.a.jcc(Cc::Ae, slow);
            }

            if let Some((exp_shape, byte_off)) = mono_own_inline {
                // Ultra-fast 3-instruction monomorphic inline slot hit (ZERO IC cell memory load!)
                self.a.cmp_m32_i(Reg::Rdx, 0, exp_shape as i32);
                self.a.jcc(Cc::Ne, try_ic0);
                self.a.mov_rm64(Reg::Rax, Reg::Rdx, byte_off);
                self.a.bind_label(done);
                self.store_reg_raw(dst, Reg::Rax);
            } else {
                // Standard 4-way IC Way 0 hot path (straight-line fallthrough!)
                self.a.mov_rm32(Reg::R9, Reg::Rdx, 0);
                self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
                self.a.cmp_rm32(Reg::R9, Reg::R8, 0);
                self.a.jcc(Cc::Ne, try1);
                self.a.mov_rm32(Reg::Rcx, Reg::R8, 16);
                self.a.test32_ri(Reg::Rcx, 0xC000_0000u32 as i32);
                self.a.jcc(Cc::Ne, proto_hits[0]);
                self.a.mov_rm64_sib(Reg::Rax, Reg::Rdx, Reg::Rcx, 1, 0);
                self.a.bind_label(done);
                self.store_reg_raw(dst, Reg::Rax);
            }

            // ---- Cold section ----
            self.a.enter_cold();

            // Inline `TAG_STR` prototype property hit (`str.charCodeAt`, `str.slice`, `str.indexOf`, etc.!)
            if atom != atoms::LENGTH {
                self.a.bind_label(not_obj);
                self.a.cmp32_ri(Reg::Rcx, TAG_STR_HI);
                self.a.jcc(Cc::Ne, slow);
                self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
                self.a.mov_rm64(Reg::R9, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
                self.a.cmp_rm64(Reg::R9, Reg::R8, 64); // cell.str_epoch
                self.a.jcc(Cc::Ne, slow);
                self.a.mov_rm64(Reg::Rax, Reg::R8, 56); // cell.str_val
                self.a.jmp(done);
            }

            if mono_own_inline.is_some() {
                self.a.bind_label(try_ic0);
                self.a.mov_rm32(Reg::R9, Reg::Rdx, 0);
                self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
                self.a.cmp_rm32(Reg::R9, Reg::R8, 0);
                self.a.jcc(Cc::Ne, try1);
                self.a.mov_rm32(Reg::Rcx, Reg::R8, 16);
                self.a.test32_ri(Reg::Rcx, 0xC000_0000u32 as i32);
                self.a.jcc(Cc::Ne, proto_hits[0]);
                self.a.mov_rm64_sib(Reg::Rax, Reg::Rdx, Reg::Rcx, 1, 0);
                self.a.jmp(done);
            }

            let next_lbls = [try1, try2, try3, stub_probe];
            for w in 1..4 {
                if w == 1 {
                    self.a.bind_label(try1);
                } else if w == 2 {
                    self.a.bind_label(try2);
                } else {
                    self.a.bind_label(try3);
                }
                self.a.cmp_rm32(Reg::R9, Reg::R8, (w * 4) as i32);
                self.a.jcc(Cc::Ne, next_lbls[w]);
                self.a.mov_rm32(Reg::Rcx, Reg::R8, (16 + w * 4) as i32);
                self.a.test32_ri(Reg::Rcx, 0xC000_0000u32 as i32);
                self.a.jcc(Cc::Ne, proto_hits[w]);
                self.a.mov_rm64_sib(Reg::Rax, Reg::Rdx, Reg::Rcx, 1, 0);
                self.a.jmp(done);
            }

            // Global PropStubCache probe
            self.a.bind_label(stub_probe);
            self.a.imul32_rri(Reg::Rax, Reg::R9, PROP_STUB_HASH_MULT);
            self.a.xor32_ri(Reg::Rax, atom.0 as i32);
            self.a.and32_ri(Reg::Rax, PROP_STUB_CACHE_MASK as i32);
            self.a.shl_ri(Reg::Rax, 4);
            self.a
                .mov_rm64(Reg::R8, Reg::Rbx, VM_PROP_STUB_CACHE_PTR_OFF);
            self.a.add_rr(Reg::R8, Reg::Rax);
            self.a.mov_r_imm64(Reg::Rcx, (atom.0 as u64) << 32);
            self.a.or_rr(Reg::Rcx, Reg::R9);
            self.a.cmp_rm64(Reg::Rcx, Reg::R8, 0);
            self.a.jcc(Cc::Ne, slow);

            self.a.mov_rm32(Reg::Rcx, Reg::R8, 8);
            self.a.mov_rm32(Reg::Rax, Reg::R8, 12);
            self.a.cmp32_ri(Reg::Rax, -1);
            self.a.jcc(Cc::E, stub_own);

            self.a
                .mov_rm64(Reg::R10, Reg::Rbx, VM_PROP_STUB_EPOCH_OFF);
            self.a.cmp_rm64(Reg::R10, Reg::Rbx, VM_PROTO_EPOCH_OFF);
            self.a.jcc(Cc::Ne, slow);
            self.a.cmp32_ri(Reg::Rax, PROP_STUB_MISSING as i32);
            self.a.jcc(Cc::E, neg_hit);
            self.a.shl_ri(Reg::Rax, 6);
            self.a.add_rr(Reg::Rax, Reg::R12);
            self.a.mov_rr(Reg::Rdx, Reg::Rax);

            self.a.bind_label(stub_own);
            self.a.cmp32_ri(Reg::Rcx, INLINE_SLOTS as i32);
            self.a.jcc(Cc::Ae, stub_ov);
            self.a.mov_rm64_sib(Reg::Rax, Reg::Rdx, Reg::Rcx, 8, 16);
            self.a.jmp(done);

            self.a.bind_label(stub_ov);
            self.a.sub32_ri(Reg::Rcx, INLINE_SLOTS as i32);
            self.a.mov_rm32(Reg::Rax, Reg::Rdx, 12);
            self.a.cmp32_ri(Reg::Rax, -1);
            self.a.jcc(Cc::E, slow);
            self.a.shl_ri(Reg::Rax, 4);
            self.a
                .mov_rm64(Reg::R8, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
            self.a.add_rr(Reg::Rax, Reg::R8);
            self.a.cmp_rm64(Reg::Rcx, Reg::Rax, 8);
            self.a.jcc(Cc::Ae, slow);
            self.a.mov_rm64(Reg::Rax, Reg::Rax, 0);
            self.a.mov_rm64_sib(Reg::Rax, Reg::Rax, Reg::Rcx, 8, 0);
            self.a.jmp(done);

            for (w, &plbl) in proto_hits.iter().enumerate() {
                self.a.bind_label(plbl);
                self.a.jcc(Cc::S, ov_hit);
                self.a.mov_rm32(Reg::Rax, Reg::R8, (32 + w * 4) as i32);
                if w != 3 {
                    self.a.jmp(check_proto_epoch);
                }
            }

            self.a.bind_label(check_proto_epoch);
            self.a.mov_rm64(Reg::R9, Reg::Rbx, VM_PROTO_EPOCH_OFF);
            self.a.cmp_rm64(Reg::R9, Reg::R8, 48);
            self.a.jcc(Cc::Ne, slow);
            self.a.cmp32_ri(Reg::Rax, PROP_STUB_MISSING as i32);
            self.a.jcc(Cc::E, neg_hit);
            self.a.shl_ri(Reg::Rax, 6);
            self.a.add_rr(Reg::Rax, Reg::R12);
            self.a.and32_ri(Reg::Rcx, 0x3FFF_FFFF);
            self.a.cmp32_ri(Reg::Rcx, INLINE_SLOTS as i32);
            self.a.jcc(Cc::Ae, proto_ov);
            self.a.mov_rm64_sib(Reg::Rax, Reg::Rax, Reg::Rcx, 8, 16);
            self.a.jmp(done);

            self.a.bind_label(neg_hit);
            self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
            self.a.jmp(done);

            self.a.bind_label(proto_ov);
            self.a.sub32_ri(Reg::Rcx, INLINE_SLOTS as i32);
            self.a.mov_rm32(Reg::Rdx, Reg::Rax, 12);
            self.a.cmp32_ri(Reg::Rdx, -1);
            self.a.jcc(Cc::E, slow);
            self.a.shl_ri(Reg::Rdx, 4);
            self.a
                .mov_rm64(Reg::Rax, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
            self.a.add_rr(Reg::Rdx, Reg::Rax);
            self.a.cmp_rm64(Reg::Rcx, Reg::Rdx, 8);
            self.a.jcc(Cc::Ae, slow);
            self.a.mov_rm64(Reg::Rdx, Reg::Rdx, 0);
            self.a.mov_rm64_sib(Reg::Rax, Reg::Rdx, Reg::Rcx, 8, 0);
            self.a.jmp(done);

            self.a.bind_label(ov_hit);
            self.a.and32_ri(Reg::Rcx, 0x7FFF_FFFF);
            self.a.mov_rm32(Reg::Rax, Reg::Rdx, 12);
            self.a.cmp32_ri(Reg::Rax, -1);
            self.a.jcc(Cc::E, slow);
            self.a.shl_ri(Reg::Rax, 4);
            self.a
                .mov_rm64(Reg::Rdx, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
            self.a.add_rr(Reg::Rax, Reg::Rdx);
            self.a.mov_rm64(Reg::Rdx, Reg::Rax, 8);
            self.a.shl_ri(Reg::Rdx, 3);
            self.a.cmp_rr(Reg::Rcx, Reg::Rdx);
            self.a.jcc(Cc::Ae, slow);
            self.a.mov_rm64(Reg::Rax, Reg::Rax, 0);
            self.a.mov_rm64_sib(Reg::Rax, Reg::Rax, Reg::Rcx, 1, 0);
            self.a.jmp(done);

            self.a.bind_label(slow);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_r_imm32(Reg::Rdx, ic_idx as u32);
            self.a.mov_r_imm64(Reg::Rcx, self.site_val(pc));
            self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
            self.a
                .call_abs(loop_get_prop_fill_ic as *const () as usize);
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);
            self.a.jmp(done);
            self.a.leave_cold();
        }

        fn emit_set_prop(&mut self, pc: usize, obj_reg: u16, val_reg: u16, ic_idx: u16) {
            debug_assert!(self.set_arena_idx < self.set_arena_len);
            let cell_ref = unsafe { &mut *self.set_arena_ptr.add(self.set_arena_idx) };
            let cell_ptr = (cell_ref as *mut LoopSetPropIcCell) as usize;
            self.set_arena_idx += 1;

            let prop_ic = self.chunk.prop_ics[ic_idx as usize];
            let atom = prop_ic.atom;
            let mut mono_own_inline: Option<(u32, i32)> = None;
            if prop_ic.state == 1 && prop_ic.shape_id != u32::MAX {
                let sh = self.vm.heap.shapes.get(prop_ic.shape_id);
                if !sh.has_own_accessor && sh.lookup(atom) == Some(prop_ic.slot) {
                    if (prop_ic.slot as usize) < INLINE_SLOTS {
                        let byte_off = 16 + (prop_ic.slot as i32) * 8;
                        mono_own_inline = Some((prop_ic.shape_id, byte_off));
                        cell_ref.insert_mru(
                            prop_ic.shape_id,
                            prop_ic.shape_id,
                            byte_off as u32,
                            0,
                        );
                    } else {
                        let enc =
                            0x8000_0000 | (((prop_ic.slot as usize) - INLINE_SLOTS) as u32 * 8);
                        cell_ref.insert_mru(prop_ic.shape_id, prop_ic.shape_id, enc, 0);
                    }
                }
            }

            let try_ic0 = self.a.create_label();
            let try1 = self.a.create_label();
            let ov_store = self.a.create_label();
            let trans0 = self.a.create_label();
            let trans1 = self.a.create_label();
            let do_trans = self.a.create_label();
            let slow = self.a.create_label();
            let done = self.a.create_label();

            self.load_reg_canon(Reg::Rsi, obj_reg, Reg::Rcx);
            self.load_reg_canon(Reg::Rdx, val_reg, Reg::Rcx);

            self.a.mov_rr(Reg::Rcx, Reg::Rsi);
            self.a.shr_ri(Reg::Rcx, 48);
            self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
            self.a.jcc(Cc::Ne, slow);

            self.a.mov32_rr(Reg::Rax, Reg::Rsi);
            self.a.shl_ri(Reg::Rax, 6);
            self.a.add_rr(Reg::Rax, Reg::R12);
            self.a.movzx_rm16(Reg::Rcx, Reg::Rax, 4);
            self.a.test32_ri(Reg::Rcx, SET_PROP_KIND_FLAGS_MASK as i32);
            self.a.jcc(Cc::Ne, slow);

            if let Some((exp_shape, byte_off)) = mono_own_inline {
                self.a.cmp_m32_i(Reg::Rax, 0, exp_shape as i32);
                self.a.jcc(Cc::Ne, try_ic0);
                self.a.mov_mr64(Reg::Rax, byte_off, Reg::Rdx);
                self.a.bind_label(done);
            } else {
                self.a.mov_rm32(Reg::R9, Reg::Rax, 0);
                self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
                self.a.cmp_rm32(Reg::R9, Reg::R8, 0);
                self.a.jcc(Cc::Ne, try1);
                self.a.mov_rm32(Reg::Rcx, Reg::R8, 8);
                self.a.test32_ri(Reg::Rcx, 0xC000_0000u32 as i32);
                self.a.jcc(Cc::Ne, trans0);
                self.a.mov_mr64_sib(Reg::Rax, Reg::Rcx, 1, 0, Reg::Rdx);
                self.a.bind_label(done);
            }

            // ---- Cold section ----
            self.a.enter_cold();
            if mono_own_inline.is_some() {
                self.a.bind_label(try_ic0);
                self.a.mov_rm32(Reg::R9, Reg::Rax, 0);
                self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
                self.a.cmp_rm32(Reg::R9, Reg::R8, 0);
                self.a.jcc(Cc::Ne, try1);
                self.a.mov_rm32(Reg::Rcx, Reg::R8, 8);
                self.a.test32_ri(Reg::Rcx, 0xC000_0000u32 as i32);
                self.a.jcc(Cc::Ne, trans0);
                self.a.mov_mr64_sib(Reg::Rax, Reg::Rcx, 1, 0, Reg::Rdx);
                self.a.jmp(done);
            }

            self.a.bind_label(trans0);
            self.a.jcc(Cc::S, ov_store);
            self.a.mov_rm64(Reg::R10, Reg::Rbx, VM_PROTO_EPOCH_OFF);
            self.a.cmp_rm64(Reg::R10, Reg::R8, 24);
            self.a.jcc(Cc::Ne, slow);
            self.a.mov_rm32(Reg::R10, Reg::R8, 4);
            self.a.jmp(do_trans);

            self.a.bind_label(try1);
            self.a.cmp_rm32(Reg::R9, Reg::R8, 12);
            self.a.jcc(Cc::Ne, slow);
            self.a.mov_rm32(Reg::Rcx, Reg::R8, 20);
            self.a.test32_ri(Reg::Rcx, 0xC000_0000u32 as i32);
            self.a.jcc(Cc::Ne, trans1);
            self.a.mov_mr64_sib(Reg::Rax, Reg::Rcx, 1, 0, Reg::Rdx);
            self.a.jmp(done);

            self.a.bind_label(trans1);
            self.a.jcc(Cc::S, ov_store);
            self.a.mov_rm64(Reg::R10, Reg::Rbx, VM_PROTO_EPOCH_OFF);
            self.a.cmp_rm64(Reg::R10, Reg::R8, 32);
            self.a.jcc(Cc::Ne, slow);
            self.a.mov_rm32(Reg::R10, Reg::R8, 16);

            // Inline shape transition + GC `slot_len` update!
            self.a.bind_label(do_trans);
            self.a.and32_ri(Reg::Rcx, 0x3FFF_FFFF);
            self.a.mov_mr64_sib(Reg::Rax, Reg::Rcx, 1, 0, Reg::Rdx);
            self.a.mov_mr32(Reg::Rax, 0, Reg::R10);
            self.a.sub32_ri(Reg::Rcx, 8);
            self.a.shr_ri(Reg::Rcx, 3);
            self.a.mov_mr16(Reg::Rax, 6, Reg::Rcx);
            self.a.jmp(done);

            self.a.bind_label(ov_store);
            self.a.and32_ri(Reg::Rcx, 0x7FFF_FFFF);
            self.a.mov_rm32(Reg::Rax, Reg::Rax, 12);
            self.a.cmp32_ri(Reg::Rax, -1);
            self.a.jcc(Cc::E, slow);
            self.a.shl_ri(Reg::Rax, 4);
            self.a
                .mov_rm64(Reg::R8, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
            self.a.add_rr(Reg::Rax, Reg::R8);
            self.a.mov_rm64(Reg::R8, Reg::Rax, 8);
            self.a.shl_ri(Reg::R8, 3);
            self.a.cmp_rr(Reg::Rcx, Reg::R8);
            self.a.jcc(Cc::Ae, slow);
            self.a.mov_rm64(Reg::Rax, Reg::Rax, 0);
            self.a.mov_mr64_sib(Reg::Rax, Reg::Rcx, 1, 0, Reg::Rdx);
            self.a.jmp(done);

            self.a.bind_label(slow);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_r_imm32(Reg::Rcx, ic_idx as u32);
            self.a.mov_r_imm64(Reg::R8, self.site_val(pc));
            self.a.mov_r_imm64(Reg::R9, cell_ptr as u64);
            self.a
                .call_abs(loop_set_prop_fill_ic as *const () as usize);
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);
            self.a.jmp(done);
            self.a.leave_cold();
        }

        fn emit_get_elem(&mut self, dst: u16, obj_reg: u16, key_reg: u16) {
            let pkey = self.is_unboxed_i32(key_reg);
            let mut str_cell = Box::new(LoopStrElemIcCell::EMPTY);
            let str_cell_ptr = (&mut *str_cell as *mut LoopStrElemIcCell) as usize;
            if pkey.is_none() {
                self.str_elem_ics.push(str_cell);
            }

            let str_recv = self.a.create_label();
            let str_recv_heap = self.a.create_label();
            let str_recv_load = self.a.create_label();
            let str_recv_oob = self.a.create_label();
            let str_key = self.a.create_label();
            let str_try1 = self.a.create_label();
            let str_try2 = self.a.create_label();
            let str_hit = self.a.create_label();
            let str_ov_hit = self.a.create_label();
            let str_miss = self.a.create_label();
            let slow_reload = self.a.create_label();
            let slow = self.a.create_label();
            let done = self.a.create_label();

            self.load_reg_canon(Reg::Rsi, obj_reg, Reg::Rcx);
            let idx_reg = if let Some(pk) = pkey {
                pk
            } else {
                self.load_reg_canon(Reg::Rdx, key_reg, Reg::Rcx);
                Reg::Rdx
            };

            // Guard obj == TAG_OBJ (otherwise check inline ASCII `str[i]`)
            self.a.mov_rr(Reg::Rcx, Reg::Rsi);
            self.a.shr_ri(Reg::Rcx, 48);
            self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
            self.a.jcc(Cc::Ne, str_recv);

            if pkey.is_none() {
                self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, str_key);
            }

            self.a.test32_rr(idx_reg, idx_reg);
            self.a.jcc(Cc::S, slow);

            self.a.mov32_rr(Reg::Rcx, Reg::Rsi);
            self.a.shl_ri(Reg::Rcx, 6);
            self.a.add_rr(Reg::Rcx, Reg::R12);
            self.a.cmp_m8_i(Reg::Rcx, 4, ObjKind::Array as u8);
            self.a.jcc(Cc::Ne, slow);
            self.a.test_m8_i(Reg::Rcx, 5, FLAG_IS_ITERATOR);
            self.a.jcc(Cc::Ne, slow);

            self.a.mov_rm32(Reg::R8, Reg::Rcx, 8);
            self.a.shl_ri(Reg::R8, 4);
            self.a
                .mov_rm64(Reg::R9, Reg::Rbx, VM_ARRAY_HEADERS_PTR_OFF);
            self.a.add_rr(Reg::R8, Reg::R9);

            let idx_u64 = if let Some(pk) = pkey {
                // `pk` already has upper 32 bits == 0!
                pk
            } else {
                self.a.mov32_rr(Reg::R9, Reg::Rdx);
                Reg::R9
            };
            self.a.cmp_rm64(idx_u64, Reg::R8, 8);
            self.a.jcc(Cc::Ae, slow);

            self.a.mov_rm64(Reg::R8, Reg::R8, 0);
            self.a.mov_rm64_sib(Reg::Rax, Reg::R8, idx_u64, 8, 0);
            self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
            self.a.cmp_rr(Reg::Rax, Reg::Rcx);
            self.a.jcc(Cc::E, slow);
            self.a.jmp(done);

            // Fast path 1b: inline ASCII `str[i]`
            self.a.bind_label(str_recv);
            self.a.cmp32_ri(Reg::Rcx, TAG_STR_HI);
            self.a.jcc(Cc::Ne, slow);
            if pkey.is_none() {
                self.a.mov_rr(Reg::R8, Reg::Rdx);
                self.a.shr_ri(Reg::R8, 48);
                self.a.cmp32_ri(Reg::R8, TAG_INT_HI);
                self.a.jcc(Cc::Ne, slow);
            }
            self.a.test32_rr(idx_reg, idx_reg);
            self.a.jcc(Cc::S, str_recv_oob);

            self.a.mov32_rr(Reg::R8, Reg::Rsi);
            self.a.lea_sib(Reg::R8, Reg::R8, Reg::R8, 2, 0);
            self.a.shl_ri(Reg::R8, 3);
            self.a.mov_rm64(Reg::R9, Reg::Rbx, VM_STRINGS_PTR_OFF);
            self.a.add_rr(Reg::R8, Reg::R9);

            self.a.movzx_rm8(Reg::Rcx, Reg::R8, 23);
            self.a.cmp32_ri(Reg::Rcx, 0xFE);
            self.a.jcc(Cc::Ae, str_recv_heap);
            self.a.cmp32_ri(Reg::Rcx, 0x97);
            self.a.jcc(Cc::A, slow);

            self.a.mov_rm64(Reg::R9, Reg::R8, 0);
            self.a.mov_rm64(Reg::R10, Reg::R8, 8);
            self.a.or_rr(Reg::R9, Reg::R10);
            self.a.mov_rm64(Reg::R10, Reg::R8, 16);
            self.a.mov_r_imm64(Reg::R11, 0x00FF_FFFF_FFFF_FFFF);
            self.a.and_rr(Reg::R10, Reg::R11);
            self.a.or_rr(Reg::R9, Reg::R10);
            self.a.mov_r_imm64(Reg::R11, 0x8080_8080_8080_8080);
            self.a.test_rr(Reg::R9, Reg::R11);
            self.a.jcc(Cc::Ne, slow);

            self.a.mov_r_imm32(Reg::R10, 24);
            self.a.mov32_rr(Reg::R9, Reg::Rcx);
            self.a.and32_ri(Reg::R9, 0x7F);
            self.a.cmp32_ri(Reg::Rcx, 0x80);
            self.a.cmovcc(Cc::B, Reg::R9, Reg::R10);
            self.a.jmp(str_recv_load);

            self.a.bind_label(str_recv_heap);
            self.a.cmp_m8_i(Reg::R8, 16, 1);
            self.a.jcc(Cc::Ne, slow);
            self.a.mov_rm32(Reg::R9, Reg::R8, 8);
            self.a.mov_rm64(Reg::R8, Reg::R8, 0);

            self.a.bind_label(str_recv_load);
            self.a.mov32_rr(Reg::Rcx, idx_reg);
            self.a.cmp_rr(Reg::Rcx, Reg::R9);
            self.a.jcc(Cc::Ae, str_recv_oob);
            self.a.movzx_rm8_sib(Reg::Rcx, Reg::R8, Reg::Rcx, 1, 0);
            self.a
                .mov_rm64(Reg::R8, Reg::Rbx, VM_ASCII_CHAR_SIDS_PTR_OFF as i32);
            self.a.mov_rm32_sib(Reg::Rcx, Reg::R8, Reg::Rcx, 4, 0);
            self.a.mov_r_imm64(Reg::Rax, TAG_STR);
            self.a.or_rr(Reg::Rax, Reg::Rcx);
            self.a.jmp(done);

            self.a.bind_label(str_recv_oob);
            self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
            self.a.jmp(done);

            // Fast path 2: Plain object + TAG_STR -> 3-way GC-sound IC (only if key can be a string!)
            if pkey.is_none() {
                self.a.bind_label(str_key);
                self.a.cmp32_ri(Reg::Rcx, TAG_STR_HI);
                self.a.jcc(Cc::Ne, slow);

                self.a.mov32_rr(Reg::Rcx, Reg::Rsi);
                self.a.shl_ri(Reg::Rcx, 6);
                self.a.add_rr(Reg::Rcx, Reg::R12);
                self.a.movzx_rm16(Reg::Rax, Reg::Rcx, 4);
                self.a.test32_ri(Reg::Rax, GET_PROP_KIND_FLAGS_MASK as i32);
                self.a.jcc(Cc::Ne, slow);

                self.a.mov_r_imm64(Reg::R8, str_cell_ptr as u64);
                self.a.mov_rm64(Reg::Rax, Reg::Rbx, VM_TOTAL_GC_RUNS_OFF);
                self.a.cmp_rm64(Reg::Rax, Reg::R8, 0);
                self.a.jcc(Cc::Ne, str_miss);

                self.a.mov32_rr(Reg::R9, Reg::Rdx);
                self.a.shl_ri(Reg::R9, 32);
                self.a.mov_rm32(Reg::Rax, Reg::Rcx, 0);
                self.a.or_rr(Reg::R9, Reg::Rax);

                self.a.cmp_rm64(Reg::R9, Reg::R8, 8);
                self.a.jcc(Cc::Ne, str_try1);
                self.a.mov_rm32(Reg::Rax, Reg::R8, 16);
                self.a.jmp(str_hit);

                self.a.bind_label(str_try1);
                self.a.cmp_rm64(Reg::R9, Reg::R8, 24);
                self.a.jcc(Cc::Ne, str_try2);
                self.a.mov_rm32(Reg::Rax, Reg::R8, 32);
                self.a.jmp(str_hit);

                self.a.bind_label(str_try2);
                self.a.cmp_rm64(Reg::R9, Reg::R8, 40);
                self.a.jcc(Cc::Ne, str_miss);
                self.a.mov_rm32(Reg::Rax, Reg::R8, 48);

                self.a.bind_label(str_hit);
                self.a.test32_rr(Reg::Rax, Reg::Rax);
                self.a.jcc(Cc::S, str_ov_hit);
                self.a.mov_rm64_sib(Reg::Rax, Reg::Rcx, Reg::Rax, 1, 0);
            }

            self.a.bind_label(done);
            self.store_reg_raw(dst, Reg::Rax);

            // ---- Cold section ----
            self.a.enter_cold();
            if pkey.is_none() {
                self.a.bind_label(str_ov_hit);
                self.a.and32_ri(Reg::Rax, 0x7FFF_FFFF);
                self.a.mov_rm32(Reg::R8, Reg::Rcx, 12);
                self.a.cmp32_ri(Reg::R8, -1);
                self.a.jcc(Cc::E, slow);
                self.a.shl_ri(Reg::R8, 4);
                self.a
                    .mov_rm64(Reg::R9, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                self.a.add_rr(Reg::R8, Reg::R9);
                self.a.mov_rm64(Reg::R9, Reg::R8, 8);
                self.a.shl_ri(Reg::R9, 3);
                self.a.cmp_rr(Reg::Rax, Reg::R9);
                self.a.jcc(Cc::Ae, slow);
                self.a.mov_rm64(Reg::R8, Reg::R8, 0);
                self.a.mov_rm64_sib(Reg::Rax, Reg::R8, Reg::Rax, 1, 0);
                self.a.jmp(done);

                self.a.bind_label(str_miss);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_rr(Reg::Rcx, Reg::R8);
                self.a
                    .call_abs(loop_get_str_elem_fill_ic as *const () as usize);
                self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                self.a.jcc(Cc::Ne, done);

                self.a.bind_label(slow_reload);
                self.load_reg_raw(Reg::Rsi, obj_reg);
                if self.may_be_u48(obj_reg) {
                    self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
                }
                self.load_reg_raw(Reg::Rdx, key_reg);
                if self.may_be_u48(key_reg) {
                    self.emit_canon_u48_inline(Reg::Rdx, Reg::Rcx);
                }
            }

            self.a.bind_label(slow);
            if let Some(pk) = pkey {
                self.box_int_zext(Reg::Rdx, pk);
            }
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a
                .call_abs(jit_helpers::jit_get_elem as *const () as usize);
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);
            self.a.jmp(done);
            self.a.leave_cold();
        }

        fn emit_set_elem(&mut self, obj_reg: u16, key_reg: u16, val_reg: u16) {
            let pkey = self.is_unboxed_i32(key_reg);
            let mut set_str_cell = Box::new(LoopSetStrElemIcCell::EMPTY);
            let set_str_cell_ptr = (&mut *set_str_cell as *mut LoopSetStrElemIcCell) as usize;
            if pkey.is_none() {
                self.set_str_elem_ics.push(set_str_cell);
            }

            let str_key = self.a.create_label();
            let str_try1 = self.a.create_label();
            let str_try2 = self.a.create_label();
            let str_hit = self.a.create_label();
            let str_trans = self.a.create_label();
            let str_ov_store = self.a.create_label();
            let str_miss = self.a.create_label();
            let slow = self.a.create_label();
            let done = self.a.create_label();

            self.load_reg_canon(Reg::Rsi, obj_reg, Reg::R8);
            let idx_reg = if let Some(pk) = pkey {
                pk
            } else {
                self.load_reg_canon(Reg::Rdx, key_reg, Reg::R8);
                Reg::Rdx
            };
            self.load_reg_canon(Reg::Rcx, val_reg, Reg::R8);

            self.a.mov_rr(Reg::R8, Reg::Rsi);
            self.a.shr_ri(Reg::R8, 48);
            self.a.cmp32_ri(Reg::R8, TAG_OBJ_HI);
            self.a.jcc(Cc::Ne, slow);

            if pkey.is_none() {
                self.a.mov_rr(Reg::R8, Reg::Rdx);
                self.a.shr_ri(Reg::R8, 48);
                self.a.cmp32_ri(Reg::R8, TAG_INT_HI);
                self.a.jcc(Cc::Ne, str_key);
            }

            self.a.test32_rr(idx_reg, idx_reg);
            self.a.jcc(Cc::S, slow);

            self.a.mov32_rr(Reg::R8, Reg::Rsi);
            self.a.shl_ri(Reg::R8, 6);
            self.a.add_rr(Reg::R8, Reg::R12);
            self.a.cmp_m8_i(Reg::R8, 4, ObjKind::Array as u8);
            self.a.jcc(Cc::Ne, slow);
            self.a.movzx_rm8(Reg::R9, Reg::R8, 5);
            self.a
                .test32_ri(Reg::R9, (SET_ELEM_FORBIDDEN_FLAGS | FLAG_IS_ITERATOR) as i32);
            self.a.jcc(Cc::Ne, slow);

            self.a.mov_rm32(Reg::R8, Reg::R8, 8);
            self.a.shl_ri(Reg::R8, 4);
            self.a
                .mov_rm64(Reg::R9, Reg::Rbx, VM_ARRAY_HEADERS_PTR_OFF);
            self.a.add_rr(Reg::R8, Reg::R9);

            let idx_u64 = if let Some(pk) = pkey {
                pk
            } else {
                self.a.mov32_rr(Reg::R9, Reg::Rdx);
                Reg::R9
            };
            self.a.cmp_rm64(idx_u64, Reg::R8, 8);
            self.a.jcc(Cc::Ae, slow);

            self.a.mov_rm64(Reg::R8, Reg::R8, 0);
            self.a.mov_mr64_sib(Reg::R8, idx_u64, 8, 0, Reg::Rcx);
            self.a.jmp(done);

            if pkey.is_none() {
                self.a.bind_label(str_key);
                self.a.cmp32_ri(Reg::R8, TAG_STR_HI);
                self.a.jcc(Cc::Ne, slow);

                self.a.mov32_rr(Reg::R8, Reg::Rsi);
                self.a.shl_ri(Reg::R8, 6);
                self.a.add_rr(Reg::R8, Reg::R12);
                self.a.movzx_rm16(Reg::R9, Reg::R8, 4);
                self.a.test32_ri(Reg::R9, SET_PROP_KIND_FLAGS_MASK as i32);
                self.a.jcc(Cc::Ne, slow);

                self.a.mov_r_imm64(Reg::R10, set_str_cell_ptr as u64);
                self.a.mov_rm64(Reg::R9, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
                self.a.cmp_rm64(Reg::R9, Reg::R10, 0);
                self.a.jcc(Cc::Ne, str_miss);

                self.a.mov32_rr(Reg::R9, Reg::Rdx);
                self.a.shl_ri(Reg::R9, 32);
                self.a.mov_rm32(Reg::Rax, Reg::R8, 0);
                self.a.or_rr(Reg::R9, Reg::Rax);

                self.a.cmp_rm64(Reg::R9, Reg::R10, 8);
                self.a.jcc(Cc::Ne, str_try1);
                self.a.mov_rm32(Reg::Rax, Reg::R10, 16);
                self.a.mov_rm32(Reg::R11, Reg::R10, 20);
                self.a.jmp(str_hit);

                self.a.bind_label(str_try1);
                self.a.cmp_rm64(Reg::R9, Reg::R10, 24);
                self.a.jcc(Cc::Ne, str_try2);
                self.a.mov_rm32(Reg::Rax, Reg::R10, 32);
                self.a.mov_rm32(Reg::R11, Reg::R10, 36);
                self.a.jmp(str_hit);

                self.a.bind_label(str_try2);
                self.a.cmp_rm64(Reg::R9, Reg::R10, 40);
                self.a.jcc(Cc::Ne, str_miss);
                self.a.mov_rm32(Reg::Rax, Reg::R10, 48);
                self.a.mov_rm32(Reg::R11, Reg::R10, 52);

                self.a.bind_label(str_hit);
                self.a.test32_ri(Reg::Rax, 0xC000_0000u32 as i32);
                self.a.jcc(Cc::Ne, str_trans);
                self.a.mov_mr64_sib(Reg::R8, Reg::Rax, 1, 0, Reg::Rcx);
            }

            self.a.bind_label(done);

            // ---- Cold section ----
            self.a.enter_cold();
            if pkey.is_none() {
                self.a.bind_label(str_trans);
                self.a.jcc(Cc::S, str_ov_store);
                self.a.and32_ri(Reg::Rax, 0x3FFF_FFFF);
                self.a.mov_mr64_sib(Reg::R8, Reg::Rax, 1, 0, Reg::Rcx);
                self.a.mov_mr32(Reg::R8, 0, Reg::R11);
                self.a.sub32_ri(Reg::Rax, 8);
                self.a.shr_ri(Reg::Rax, 3);
                self.a.mov_mr16(Reg::R8, 6, Reg::Rax);
                self.a.jmp(done);

                self.a.bind_label(str_ov_store);
                self.a.and32_ri(Reg::Rax, 0x7FFF_FFFF);
                self.a.mov_rm32(Reg::R9, Reg::R8, 12);
                self.a.cmp32_ri(Reg::R9, -1);
                self.a.jcc(Cc::E, slow);
                self.a.shl_ri(Reg::R9, 4);
                self.a
                    .mov_rm64(Reg::R10, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                self.a.add_rr(Reg::R9, Reg::R10);
                self.a.mov_rm64(Reg::R10, Reg::R9, 8);
                self.a.shl_ri(Reg::R10, 3);
                self.a.cmp_rr(Reg::Rax, Reg::R10);
                self.a.jcc(Cc::Ae, slow);
                self.a.mov_rm64(Reg::R9, Reg::R9, 0);
                self.a.mov_mr64_sib(Reg::R9, Reg::Rax, 1, 0, Reg::Rcx);
                self.a.jmp(done);

                self.a.bind_label(str_miss);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_rr(Reg::R8, Reg::R10);
                self.a
                    .call_abs(loop_set_str_elem_fill_ic as *const () as usize);
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
                self.a.jmp(done);
            }

            self.a.bind_label(slow);
            if let Some(pk) = pkey {
                self.box_int_zext(Reg::Rdx, pk);
            }
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a
                .call_abs(jit_helpers::jit_set_elem as *const () as usize);
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);
            self.a.jmp(done);
            self.a.leave_cold();
        }

        fn emit_get_length(&mut self, dst: u16, obj_reg: u16) {
            let str_len = self.a.create_label();
            let str_heap = self.a.create_label();
            let slow = self.a.create_label();
            let done = self.a.create_label();

            self.load_reg_canon(Reg::Rsi, obj_reg, Reg::Rcx);

            self.a.mov_rr(Reg::Rcx, Reg::Rsi);
            self.a.shr_ri(Reg::Rcx, 48);
            self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
            self.a.jcc(Cc::Ne, str_len);

            self.a.mov32_rr(Reg::Rdx, Reg::Rsi);
            self.a.shl_ri(Reg::Rdx, 6);
            self.a.add_rr(Reg::Rdx, Reg::R12);
            self.a.cmp_m8_i(Reg::Rdx, 4, ObjKind::Array as u8);
            self.a.jcc(Cc::Ne, slow);
            self.a.test_m8_i(Reg::Rdx, 5, FLAG_IS_ITERATOR);
            self.a.jcc(Cc::Ne, slow);
            self.a.cmp_m8_i(Reg::Rbx, VM_HAS_SPARSE_ARRAYS_OFF, 0);
            self.a.jcc(Cc::Ne, slow);

            self.a.mov_rm32(Reg::R8, Reg::Rdx, 8);
            self.a.shl_ri(Reg::R8, 4);
            self.a
                .mov_rm64(Reg::R9, Reg::Rbx, VM_ARRAY_HEADERS_PTR_OFF);
            self.a.add_rr(Reg::R8, Reg::R9);
            self.a.mov_rm64(Reg::Rcx, Reg::R8, 8);
            self.a.cmp_ri(Reg::Rcx, i32::MAX);
            self.a.jcc(Cc::A, slow);
            self.box_int_zext(Reg::Rax, Reg::Rcx);
            self.a.jmp(done);

            // Inline ASCII string length
            self.a.bind_label(str_len);
            self.a.cmp32_ri(Reg::Rcx, TAG_STR_HI);
            self.a.jcc(Cc::Ne, slow);

            self.a.mov32_rr(Reg::Rdx, Reg::Rsi);
            self.a.lea_sib(Reg::Rdx, Reg::Rdx, Reg::Rdx, 2, 0);
            self.a.shl_ri(Reg::Rdx, 3);
            self.a.mov_rm64(Reg::R8, Reg::Rbx, VM_STRINGS_PTR_OFF);
            self.a.add_rr(Reg::Rdx, Reg::R8);

            self.a.movzx_rm8(Reg::Rcx, Reg::Rdx, 23);
            self.a.cmp32_ri(Reg::Rcx, 0xFE);
            self.a.jcc(Cc::Ae, str_heap);
            self.a.cmp32_ri(Reg::Rcx, 0x97);
            self.a.jcc(Cc::A, slow);

            self.a.mov_rm64(Reg::R8, Reg::Rdx, 0);
            self.a.mov_rm64(Reg::R9, Reg::Rdx, 8);
            self.a.or_rr(Reg::R8, Reg::R9);
            self.a.mov_rm64(Reg::R9, Reg::Rdx, 16);
            self.a.mov_r_imm64(Reg::R10, 0x00FF_FFFF_FFFF_FFFF);
            self.a.and_rr(Reg::R9, Reg::R10);
            self.a.or_rr(Reg::R8, Reg::R9);
            self.a.mov_r_imm64(Reg::R10, 0x8080_8080_8080_8080);
            self.a.test_rr(Reg::R8, Reg::R10);
            self.a.jcc(Cc::Ne, slow);

            self.a.mov_r_imm32(Reg::R8, 24);
            self.a.mov32_rr(Reg::R9, Reg::Rcx);
            self.a.and32_ri(Reg::R9, 0x7F);
            self.a.cmp32_ri(Reg::Rcx, 0x80);
            self.a.cmovcc(Cc::B, Reg::R9, Reg::R8);
            self.box_int_zext(Reg::Rax, Reg::R9);
            self.a.jmp(done);

            self.a.bind_label(str_heap);
            self.a.cmp_m8_i(Reg::Rdx, 16, 1);
            self.a.jcc(Cc::Ne, slow);
            self.a.mov_rm32(Reg::Rcx, Reg::Rdx, 8);
            self.a.cmp_ri(Reg::Rcx, i32::MAX);
            self.a.jcc(Cc::A, slow);
            self.box_int_zext(Reg::Rax, Reg::Rcx);

            self.a.bind_label(done);
            self.store_reg_raw(dst, Reg::Rax);

            self.a.enter_cold();
            self.a.bind_label(slow);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a
                .call_abs(jit_helpers::jit_get_length as *const () as usize);
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);
            self.a.jmp(done);
            self.a.leave_cold();
        }

        fn emit_construct(&mut self, pc: usize, dst: u16, fn_reg: u16, arg_base: u16, argc: u8) {
            let mut cell = Box::new(ConstructIcCell::EMPTY);
            let cell_ptr = (&mut *cell as *mut ConstructIcCell) as usize;
            self.construct_ics.push(cell);

            let argc_u = argc as usize;
            if argc_u > 0 {
                self.prepare_contiguous_range(arg_base, argc_u);
            }
            let cargs_disp = (arg_base as i32) * 8;

            self.load_reg_canon(Reg::Rax, fn_reg, Reg::Rcx);
            self.a.mov_mr64(Reg::Rsp, TMP_SLOT_OFF, Reg::Rax);

            let refill = self.a.create_label();
            let have_free = self.a.create_label();
            let slow = self.a.create_label();
            let done = self.a.create_label();

            self.a.mov_rr(Reg::Rcx, Reg::Rax);
            self.a.shr_ri(Reg::Rcx, 48);
            self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
            self.a.jcc(Cc::Ne, slow);

            self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
            self.a.mov32_rr(Reg::Rdx, Reg::Rax);
            self.a.cmp_rm32(Reg::Rdx, Reg::R8, 0);
            self.a.jcc(Cc::Ne, slow);

            self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
            self.a.cmp_rm64(Reg::Rcx, Reg::R8, 16);
            self.a.jcc(Cc::Ne, slow);

            self.a.cmp_m32_i(Reg::R8, 12, 0);
            self.a.jcc(Cc::E, slow);

            self.a.mov_rm32(Reg::R9, Reg::R8, 8);
            self.a.cmp_rm64(Reg::R9, Reg::Rbx, VM_JIT_ENTRIES_LEN_OFF);
            self.a.jcc(Cc::Ae, slow);
            self.a.mov_rm64(Reg::R10, Reg::Rbx, VM_JIT_ENTRIES_PTR_OFF);
            self.a.mov_rm64_sib(Reg::R10, Reg::R10, Reg::R9, 8, 0);
            self.a.test_rr(Reg::R10, Reg::R10);
            self.a.jcc(Cc::E, slow);

            self.a
                .mov_rm64(Reg::R11, Reg::Rbx, VM_INTERRUPT_WORD_PTR_OFF);
            self.a.cmp_m32_i(Reg::R11, 0, 0);
            self.a.jcc(Cc::Ne, slow);

            self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_JIT_DEPTH_OFF);
            self.a
                .cmp_rm64(Reg::Rcx, Reg::Rbx, VM_EFFECTIVE_MAX_CALL_DEPTH_OFF);
            self.a.jcc(Cc::Ae, self.stack_ovf_lbl);
            self.a.cmp_ri(Reg::Rcx, self.max_direct_depth as i32);
            self.a.jcc(Cc::Ae, self.stack_ovf_lbl);

            self.a.mov_rm32(Reg::Rax, Reg::Rbx, VM_JIT_FREE_BUF_LEN_OFF);
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::E, refill);

            self.a.bind_label(have_free);
            self.a.sub32_ri(Reg::Rax, 1);
            self.a.mov_mr32(Reg::Rbx, VM_JIT_FREE_BUF_LEN_OFF, Reg::Rax);
            self.a.mov_rm64(Reg::R11, Reg::Rbx, VM_JIT_FREE_BUF_PTR_OFF);
            self.a.mov_rm32_sib(Reg::Rsi, Reg::R11, Reg::Rax, 4, 0);

            self.a.mov_rr(Reg::R11, Reg::Rsi);
            self.a.shl_ri(Reg::R11, 6);
            self.a.add_rr(Reg::R11, Reg::R12);
            self.a.mov_rm32(Reg::Rax, Reg::R8, 4);
            self.a.mov_mr64(Reg::R11, 0, Reg::Rax);
            self.a.mov_mi64_sext(Reg::R11, 8, -1);
            self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
            for slot_i in 0..INLINE_SLOTS {
                self.a.mov_mr64(Reg::R11, (16 + slot_i * 8) as i32, Reg::Rax);
            }

            self.a.mov_r_imm64(Reg::R11, TAG_OBJ);
            self.a.or_rr(Reg::Rsi, Reg::R11);
            self.a.mov_mr64(Reg::Rsp, TMP_SLOT3_OFF, Reg::Rsi);

            self.a.mov_mr64(Reg::Rsp, SAVE_DEPTH_OFF, Reg::Rcx);
            self.a.add_ri(Reg::Rcx, 1);
            self.a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, Reg::Rcx);

            self.a.mov_rm32(Reg::R11, Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF);
            self.a.mov_mr32(Reg::Rsp, SAVE_COBJ_OFF, Reg::R11);
            self.a.mov_mr32(Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF, Reg::Rdx);

            self.a
                .mov_rm64(Reg::R11, Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF);
            self.a.mov_mr64(Reg::Rsp, SAVE_UVP_OFF, Reg::R11);
            self.a.mov_mi64_sext(Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF, 0);

            self.a
                .mov_rm64(Reg::R11, Reg::Rbx, VM_CURRENT_NEW_TARGET_OFF);
            self.a.mov_mr64(Reg::Rsp, SAVE_NT_OFF, Reg::R11);
            self.a
                .mov_mr64(Reg::Rbx, VM_CURRENT_NEW_TARGET_OFF, Reg::Rax);

            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            if cargs_disp == 0 {
                self.a.mov_rr(Reg::Rdx, Reg::R13);
            } else {
                self.a.lea(Reg::Rdx, Reg::R13, cargs_disp);
            }
            self.a.mov_r_imm32(Reg::Rcx, argc as u32);
            self.a.call_r(Reg::R10);

            self.a.mov_rm64(Reg::Rcx, Reg::Rsp, SAVE_DEPTH_OFF);
            self.a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, Reg::Rcx);
            self.a.mov_rm32(Reg::Rdx, Reg::Rsp, SAVE_COBJ_OFF);
            self.a.mov_mr32(Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF, Reg::Rdx);
            self.a.mov_rm64(Reg::Rcx, Reg::Rsp, SAVE_UVP_OFF);
            self.a
                .mov_mr64(Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF, Reg::Rcx);
            self.a.mov_rm64(Reg::Rcx, Reg::Rsp, SAVE_NT_OFF);
            self.a
                .mov_mr64(Reg::Rbx, VM_CURRENT_NEW_TARGET_OFF, Reg::Rcx);

            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);

            self.a.mov_rr(Reg::Rcx, Reg::Rax);
            self.a.shr_ri(Reg::Rcx, 48);
            self.a.mov_rm64(Reg::Rdx, Reg::Rsp, TMP_SLOT3_OFF);
            self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
            self.a.cmovcc(Cc::Ne, Reg::Rax, Reg::Rdx);

            self.a.bind_label(done);
            self.store_reg_raw(dst, Reg::Rax);

            self.a.enter_cold();
            self.a.bind_label(refill);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a
                .call_abs(jit_helpers::jit_refill_obj_slab as *const () as usize);
            self.reload_objs_ptr();
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::E, slow);
            self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
            self.a.mov_rm32(Reg::Rdx, Reg::R8, 0);
            self.a.mov_rm32(Reg::R9, Reg::R8, 8);
            self.a.mov_rm64(Reg::R10, Reg::Rbx, VM_JIT_ENTRIES_PTR_OFF);
            self.a.mov_rm64_sib(Reg::R10, Reg::R10, Reg::R9, 8, 0);
            self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_JIT_DEPTH_OFF);
            self.a.jmp(have_free);

            self.a.bind_label(slow);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_r_imm64(Reg::Rsi, cell_ptr as u64);
            self.a.mov_rm64(Reg::Rdx, Reg::Rsp, TMP_SLOT_OFF);
            if cargs_disp == 0 {
                self.a.mov_rr(Reg::Rcx, Reg::R13);
            } else {
                self.a.lea(Reg::Rcx, Reg::R13, cargs_disp);
            }
            self.a.mov_r_imm32(Reg::R8, argc as u32);
            self.a.mov_r_imm64(Reg::R9, self.site_val(pc));
            self.a
                .call_abs(jit_construct_fill_ic as *const () as usize);
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);
            self.a.jmp(done);
            self.a.leave_cold();
        }
    }

    impl LoopCompilerState {
        pub(super) fn compile_chunk_x64(
            &mut self,
            exec_mem: &mut ExecMem,
            vm: &Vm,
            chunk_idx: usize,
        ) -> JitCompileOutcome {
            let Some(chunk) = vm.program.chunks.get(chunk_idx) else {
                return JitCompileOutcome::Ineligible("bad_chunk_idx");
            };
            let plan = match analyze_chunk(vm, chunk) {
                Ok(p) => p,
                Err(reason) => return JitCompileOutcome::Ineligible(reason),
            };

            let regs_off = align_up(FIXED_SPILL_BYTES, 16);
            let min_bytes = regs_off + plan.frame_regs.max(1) * 8;
            let frame_bytes = align_frame_8mod16(min_bytes);
            debug_assert_eq!(frame_bytes % 16, 8);
            let max_direct_depth = (JIT_STACK_BUDGET_BYTES / (frame_bytes + 64)).clamp(128, 1024);

            let mut n_prop = 0usize;
            let mut n_set = 0usize;
            let mut n_call = 0usize;
            for ins in &chunk.code {
                match ins.op {
                    Op::GetProp => n_prop += 1,
                    Op::SetProp => n_set += 1,
                    Op::Call | Op::CallThis => n_call += 1,
                    _ => {}
                }
            }
            let mut prop_arena = vec![LoopPropIcCell::EMPTY; n_prop].into_boxed_slice();
            let mut set_arena = vec![LoopSetPropIcCell::EMPTY; n_set].into_boxed_slice();
            let mut call_arena = vec![LoopCallIcCell::EMPTY; n_call].into_boxed_slice();

            let mut a = Assembler::with_capacity(256 + chunk.code.len() * 48);
            let epilogue_lbl = a.create_label();
            let exc_lbl = a.create_label();
            let stack_ovf_lbl = a.create_label();
            let mut pc_labels = Vec::with_capacity(chunk.code.len());
            for _ in 0..chunk.code.len() {
                pc_labels.push(a.create_label());
            }

            let mut emitter = LoopEmitter {
                a,
                chunk_idx,
                chunk,
                plan,
                regs_off: regs_off as i32,
                frame_bytes: frame_bytes as i32,
                max_direct_depth,
                epilogue_lbl,
                exc_lbl,
                stack_ovf_lbl,
                pc_labels,
                prop_arena_ptr: prop_arena.as_mut_ptr(),
                prop_arena_idx: 0,
                prop_arena_len: n_prop,
                set_arena_ptr: set_arena.as_mut_ptr(),
                set_arena_idx: 0,
                set_arena_len: n_set,
                call_arena_ptr: call_arena.as_mut_ptr(),
                call_arena_idx: 0,
                call_arena_len: n_call,
                str_const_cells: &mut self.str_const_cells,
                str_elem_ics: &mut self.str_elem_ics,
                set_str_elem_ics: &mut self.set_str_elem_ics,
                obj_lit_ics: &mut self.obj_lit_ics,
                instanceof_ics: &mut self.instanceof_ics,
                construct_ics: &mut self.construct_ics,
                vm,
            };

            emitter.emit_prologue();
            emitter.emit_body();
            emitter.emit_tails();

            let code = match emitter.a.finish() {
                Ok(bytes) => bytes,
                Err(msg) => return JitCompileOutcome::Failed(msg),
            };
            let entry_ptr = match exec_mem.emit_code(&code) {
                Ok(p) => p,
                Err(msg) => return JitCompileOutcome::Failed(msg),
            };

            if !prop_arena.is_empty() {
                self.prop_ics.push(prop_arena);
            }
            if !set_arena.is_empty() {
                self.set_ics.push(set_arena);
            }
            if !call_arena.is_empty() {
                self.call_ics.push(call_arena);
            }

            let func: JitFn = unsafe { std::mem::transmute::<*const u8, JitFn>(entry_ptr) };
            JitCompileOutcome::Compiled {
                func,
                tier: JitTier::BoxedOpt,
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", unix))]
use x64_impl::{
    LoopCallIcCell, LoopObjLitIcCell, LoopPropIcCell, LoopSetPropIcCell, LoopSetStrElemIcCell,
    LoopStrConstCell, LoopStrElemIcCell,
};

// ============================================================================
// Tests & Benchmarks
// ============================================================================

#[cfg(all(test, target_arch = "x86_64", unix))]
mod tests {
    use super::*;
    use kodra_vm::{JitBackend, JitFn, SandboxConfig, TerminationReason, Value};
    use std::time::Instant;

    /// Minimal self-contained `JitBackend` backed exclusively by `LoopCompilerState` (zero Cranelift,
    /// zero Baseline!) so tests exercise the exact VM JIT entry, direct JS-to-JS calls, sandbox
    /// interrupt polling, and transient GC safepoint paths end-to-end!
    ///
    /// Drop order invariant: `exec_mem` declared BEFORE `state`!
    struct LoopOnlyBackend {
        exec_mem: ExecMem,
        state: LoopCompilerState,
    }

    impl LoopOnlyBackend {
        fn new() -> Self {
            Self {
                exec_mem: ExecMem::new(),
                state: LoopCompilerState::new(),
            }
        }
    }

    impl JitBackend for LoopOnlyBackend {
        fn supports_baseline(&self) -> bool {
            true
        }

        fn compile_chunk(&mut self, vm: &Vm, chunk_idx: usize) -> Option<JitFn> {
            match self.compile_chunk_detailed(vm, chunk_idx) {
                JitCompileOutcome::Compiled { func, .. } => Some(func),
                _ => None,
            }
        }

        fn compile_chunk_baseline(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
            self.state.compile_chunk(&mut self.exec_mem, vm, chunk_idx)
        }

        fn compile_chunk_detailed(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
            self.state.compile_chunk(&mut self.exec_mem, vm, chunk_idx)
        }

        fn compile_chunk_opt(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
            self.state.compile_chunk(&mut self.exec_mem, vm, chunk_idx)
        }
    }

    fn find_chunk(vm: &Vm, name: &str) -> usize {
        vm.program
            .chunks
            .iter()
            .position(|c| c.name.is_some_and(|a| vm.interner.resolve(a) == name))
            .unwrap_or_else(|| panic!("chunk '{name}' not found"))
    }

    fn val_to_str(vm: &Vm, v: Value) -> String {
        if let Some(sid) = v.as_str_id() {
            vm.heap.str_ref(sid).to_owned()
        } else if let Some(n) = v.as_number() {
            kodra_vm::format_js_number(n)
        } else if let Some(b) = v.as_bool() {
            b.to_string()
        } else if v.is_null() {
            "null".to_owned()
        } else if v.is_undefined() {
            "undefined".to_owned()
        } else {
            format!("{v:?}")
        }
    }

    fn run_interp_str(src: &str) -> String {
        let mut vm = Vm::new();
        vm.jit_enabled = false;
        let v = vm.eval(src).expect("interpreter eval failed");
        val_to_str(&vm, v)
    }

    fn run_loop_jit(src: &str) -> (Vm, Value) {
        let mut vm = Vm::new();
        vm.set_jit_backend(Box::new(LoopOnlyBackend::new()));
        let v = vm.eval(src).expect("loop_compiler eval failed");
        (vm, v)
    }

    fn call_jit_direct(vm: &mut Vm, func: JitFn, this: Value, args: &[Value]) -> Value {
        let raw_args: Vec<u64> = args.iter().map(|v| v.bits()).collect();
        vm.sync_jit_ptrs();
        vm.jit_depth += 1;
        let bits = func(
            vm as *mut Vm,
            this.bits(),
            raw_args.as_ptr(),
            raw_args.len() as u32,
        );
        vm.jit_depth -= 1;
        assert_ne!(bits, JIT_EXCEPTION_BITS, "unexpected JIT exception");
        Value::from_bits(bits)
    }

    #[test]
    fn loop_compiler_integer_and_array_sum_parity_and_speed() {
        let src = r#"
            function sumN(n) {
                let s = 0;
                for (let i = 0; i < n; i++) {
                    s = s + i;
                }
                return s;
            }
            function xorshiftPrng(seed, iters) {
                let x = seed | 0;
                for (let i = 0; i < iters; i++) {
                    x = x ^ (x << 13);
                    x = x ^ (x >>> 17);
                    x = x ^ (x << 5);
                }
                return x;
            }
            function arrayAccum(arr) {
                let s = 0;
                const len = arr.length;
                for (let i = 0; i < len; i++) {
                    s = s + arr[i];
                }
                return s;
            }
            function overflowEdge() {
                let a = 2147483647;
                a++;
                let b = 2147483647 + 1;
                let c = 2147483647;
                for (let i = 0; i < 4; i++) {
                    c = c + 1;
                }
                let negZero = 0 * -1;
                let inv = 1 / negZero; // -Infinity iff -0.0 was preserved!
                let loopOvf = 0;
                for (let k = 2147483646; k < 2147483650; k++) {
                    loopOvf = k;
                }
                let ushrNeg = (-1) >>> 0;
                return a + "|" + b + "|" + c + "|" + (inv === -Infinity) + "|" + loopOvf + "|" + ushrNeg;
            }
            const dense = [];
            for (let i = 0; i < 10000; i++) dense.push((i * 7 + 3) | 0);
            [
                sumN(1000000),
                xorshiftPrng(246353424, 200000),
                arrayAccum(dense),
                overflowEdge()
            ].join(",")
        "#;

        // 1. Exact Interpreter parity check (full suite including i32::MAX + 1 & -0.0!)
        let expected = run_interp_str(src);
        let (mut jit_vm, jit_res) = run_loop_jit(src);
        let formatted = val_to_str(&jit_vm, jit_res);
        assert_eq!(
            formatted, expected,
            "loop_compiler must match interpreter 100% bit-for-bit"
        );
        assert!(
            formatted.starts_with("499999500000,"),
            "sumN(1_000_000) must equal 499999500000, got: {formatted}"
        );
        assert!(
            formatted.ends_with("2147483648|2147483648|2147483651|true|2147483649|4294967295"),
            "i32::MAX+1 overflow, loop counter overflow, ushr(-1,0), and -0.0 must be exact, got: {formatted}"
        );

        // 2. Measure standalone compile time (< 200 µs!) and native execution speed (< 2 ms!)
        let mut exec_mem = ExecMem::new();
        let mut state = LoopCompilerState::new();
        let sum_idx = find_chunk(&jit_vm, "sumN");
        let prng_idx = find_chunk(&jit_vm, "xorshiftPrng");
        let arr_idx = find_chunk(&jit_vm, "arrayAccum");

        let t_comp = Instant::now();
        let sum_fn = match state.compile_chunk(&mut exec_mem, &jit_vm, sum_idx) {
            JitCompileOutcome::Compiled { func, tier } => {
                assert_eq!(tier, JitTier::BoxedOpt);
                func
            }
            other => panic!("sumN compile failed: {other:?}"),
        };
        let sum_comp_us = t_comp.elapsed().as_micros();

        let t_prng_c = Instant::now();
        let prng_fn = match state.compile_chunk(&mut exec_mem, &jit_vm, prng_idx) {
            JitCompileOutcome::Compiled { func, .. } => func,
            other => panic!("xorshiftPrng compile failed: {other:?}"),
        };
        let prng_comp_us = t_prng_c.elapsed().as_micros();

        let t_arr_c = Instant::now();
        let arr_fn = match state.compile_chunk(&mut exec_mem, &jit_vm, arr_idx) {
            JitCompileOutcome::Compiled { func, .. } => func,
            other => panic!("arrayAccum compile failed: {other:?}"),
        };
        let arr_comp_us = t_arr_c.elapsed().as_micros();

        // Warmup + best-of-5 timing for sum(1_000_000)
        let _ = call_jit_direct(&mut jit_vm, sum_fn, Value::UNDEFINED, &[Value::from_int(1_000_000)]);
        let mut best_sum_us = u128::MAX;
        for _ in 0..5 {
            let t0 = Instant::now();
            let r = call_jit_direct(
                &mut jit_vm,
                sum_fn,
                Value::UNDEFINED,
                &[Value::from_int(1_000_000)],
            );
            best_sum_us = best_sum_us.min(t0.elapsed().as_micros());
            assert_eq!(r.as_number(), Some(499_999_500_000.0));
        }

        let t_prng = Instant::now();
        let prng_r = call_jit_direct(
            &mut jit_vm,
            prng_fn,
            Value::UNDEFINED,
            &[Value::from_int(246353424), Value::from_int(1_000_000)],
        );
        let prng_us = t_prng.elapsed().as_micros();
        assert!(prng_r.is_int());

        let dense_val = jit_vm
            .get_global(jit_vm.interner.lookup("dense").unwrap())
            .unwrap();
        let t_arr = Instant::now();
        let arr_r = call_jit_direct(&mut jit_vm, arr_fn, Value::UNDEFINED, &[dense_val]);
        let arr_us = t_arr.elapsed().as_micros();
        assert_eq!(arr_r.as_number(), Some(349_995_000.0));

        eprintln!(
            "[LOOP_COMPILER TEST 1] compile: sumN={sum_comp_us}us prng={prng_comp_us}us arr={arr_comp_us}us | exec: sum(1M)={:.3}ms prng(1M)={:.3}ms arr(10k)={:.3}ms",
            best_sum_us as f64 / 1000.0,
            prng_us as f64 / 1000.0,
            arr_us as f64 / 1000.0,
        );

        assert!(
            sum_comp_us < 200,
            "sumN compile time must be < 200 µs, got {sum_comp_us} µs"
        );
        assert!(
            best_sum_us < 2000,
            "sum(1_000_000) must run in < 2 ms, got {:.3} ms",
            best_sum_us as f64 / 1000.0
        );
    }

    #[test]
    fn loop_compiler_oo_parser_loop_with_props_strings_and_calls() {
        let src = r#"
            function makeLexer(input) {
                return {
                    input: input,
                    len: input.length,
                    pos: 0,
                    tokens: [],
                    isIdentStart(ch) {
                        return (ch >= 65 && ch <= 90) || (ch >= 97 && ch <= 122) || ch === 95;
                    },
                    isIdentChar(ch) {
                        return (ch >= 65 && ch <= 90)
                            || (ch >= 97 && ch <= 122)
                            || (ch >= 48 && ch <= 57)
                            || ch === 95;
                    },
                    readWord() {
                        const start = this.pos;
                        const s = this.input;
                        const len = this.len;
                        while (this.pos < len) {
                            const ch = s.charCodeAt(this.pos);
                            if (!this.isIdentChar(ch)) break;
                            this.pos = this.pos + 1;
                        }
                        return { type: "ident", start: start, end: this.pos };
                    },
                    readNumber() {
                        const start = this.pos;
                        const s = this.input;
                        const len = this.len;
                        while (this.pos < len) {
                            const ch = s.charCodeAt(this.pos);
                            if (ch < 48 || ch > 57) break;
                            this.pos = this.pos + 1;
                        }
                        return { type: "num", start: start, end: this.pos };
                    },
                    tokenize() {
                        const s = this.input;
                        const len = this.len;
                        const out = this.tokens;
                        let hash = 0;
                        while (this.pos < len) {
                            const ch = s.charCodeAt(this.pos);
                            if (ch === 32 || ch === 10 || ch === 9) {
                                this.pos = this.pos + 1;
                            } else if (this.isIdentStart(ch)) {
                                const node = this.readWord();
                                out.push(node);
                                hash = (hash * 31 + (node.end - node.start)) | 0;
                            } else if (ch >= 48 && ch <= 57) {
                                const node = this.readNumber();
                                out.push(node);
                                hash = (hash * 31 + (node.end - node.start) + 7) | 0;
                            } else {
                                out.push({ type: "punct", start: this.pos, end: this.pos + 1 });
                                hash = (hash * 31 + ch) | 0;
                                this.pos = this.pos + 1;
                            }
                        }
                        return out.length + ":" + hash;
                    }
                };
            }

            const chunk = "function parseExpr(a, b, c) { let total_1 = a + b * 42; return total_1 - c; }\n";
            let source = "";
            for (let i = 0; i < 40; i++) source = source + chunk;

            function runBench() {
                const lex = makeLexer(source);
                return lex.tokenize();
            }
            runBench()
        "#;

        // 1. Exact Interpreter parity
        let expected = run_interp_str(src);

        let (mut jvm, jv) = run_loop_jit(src);
        let got = val_to_str(&jvm, jv);
        assert_eq!(got, expected, "OO parser/lexer loop must match interpreter 100%");

        // 2. Compile time & hot steady-state execution timing
        let mut exec_mem = ExecMem::new();
        let mut state = LoopCompilerState::new();
        let tok_idx = find_chunk(&jvm, "tokenize");
        let word_idx = find_chunk(&jvm, "readWord");
        let num_idx = find_chunk(&jvm, "readNumber");

        let t0 = Instant::now();
        let tok_out = state.compile_chunk(&mut exec_mem, &jvm, tok_idx);
        let word_out = state.compile_chunk(&mut exec_mem, &jvm, word_idx);
        let num_out = state.compile_chunk(&mut exec_mem, &jvm, num_idx);
        let comp_us = t0.elapsed().as_micros();
        assert!(matches!(tok_out, JitCompileOutcome::Compiled { .. }));
        assert!(matches!(word_out, JitCompileOutcome::Compiled { .. }));
        assert!(matches!(num_out, JitCompileOutcome::Compiled { .. }));

        // Run 20 iterations under LoopOnlyBackend to measure real steady-state speed
        let t_exec = Instant::now();
        for _ in 0..20 {
            let v = jvm.eval("runBench()").expect("loop_compiler runBench failed");
            assert_eq!(val_to_str(&jvm, v), expected);
        }
        let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;

        eprintln!(
            "[LOOP_COMPILER TEST 2] OO parser/lexer: 3 methods compiled in {comp_us}us | 20x tokenize(3.1KB) = {exec_ms:.3}ms | result={got}"
        );
        assert!(
            comp_us < 600,
            "compiling 3 OO parser methods must be < 600 µs, got {comp_us} µs"
        );
    }

    #[test]
    fn loop_compiler_sandbox_interrupt_and_gc_safepoint_safety() {
        // Part A: Infinite loop must terminate cleanly on deterministic fuel limit!
        {
            let mut vm = Vm::new();
            vm.set_jit_backend(Box::new(LoopOnlyBackend::new()));
            vm.configure_sandbox(SandboxConfig {
                max_fuel: Some(50_000),
                ..SandboxConfig::default()
            });
            let res = vm.eval(
                r#"
                function spinForever() {
                    let x = 0;
                    while (true) {
                        x = x + 1;
                    }
                    return x;
                }
                spinForever();
                "#,
            );
            assert!(res.is_err(), "infinite loop must terminate under max_fuel");
            assert!(
                matches!(
                    vm.sandbox.termination,
                    Some(TerminationReason::FuelExhausted { .. })
                ),
                "expected FuelExhausted, got {:?}",
                vm.sandbox.termination
            );
        }

        // Part B: Infinite loop must terminate cleanly on external INTERRUPT_CANCELLED!
        {
            let mut vm = Vm::new();
            vm.set_jit_backend(Box::new(LoopOnlyBackend::new()));
            let handle = vm.interrupt_handle();
            let cancel_thread = std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(20));
                handle.interrupt();
            });
            let res = vm.eval(
                r#"
                function spinCancel() {
                    let x = 0;
                    while (true) {
                        x = (x + 1) | 0;
                    }
                    return x;
                }
                spinCancel();
                "#,
            );
            cancel_thread.join().unwrap();
            assert!(res.is_err(), "infinite loop must terminate on INTERRUPT_CANCELLED");
            assert_eq!(
                vm.sandbox.termination,
                Some(TerminationReason::Interrupted),
                "expected TerminationReason::Interrupted"
            );
        }

        // Part C: 8+ MiB disposable object churn inside a tight compiled loop under a tight
        // 8 MiB heap cap must trigger transient GC safepoints (`JIT_GC_SAFEPOINT_BITS`) cleanly
        // and finish with the exact result & ZERO false OOM!
        {
            let mut vm = Vm::new();
            vm.set_jit_backend(Box::new(LoopOnlyBackend::new()));
            vm.configure_sandbox(SandboxConfig {
                max_heap_bytes: Some(8 * 1024 * 1024),
                ..SandboxConfig::default()
            });
            let gc_before = vm.heap.total_gc_runs;
            let res = vm
                .eval(
                    r#"
                    function churnGarbage(n) {
                        let acc = 0;
                        for (let i = 0; i < n; i++) {
                            const tmp = { a: i, b: i + 1, c: i + 2, d: i + 3 };
                            acc = acc + tmp.a;
                        }
                        return acc;
                    }
                    churnGarbage(200000);
                    "#,
                )
                .expect("8 MiB disposable loop churn must survive via GC safepoints without OOM!");
            let gc_after = vm.heap.total_gc_runs;
            // 200,000 * 64B = 12.8 MiB (> 8 MiB limit!) so GC MUST have run via safepoint!
            assert_eq!(
                res.as_number(),
                Some(19_999_900_000.0),
                "churnGarbage(200000) exact sum across GC safepoints!"
            );
            assert!(
                gc_after > gc_before,
                "GC safepoint must have collected garbage during 12.8 MiB loop churn (gc runs: {gc_before} -> {gc_after})"
            );
            eprintln!(
                "[LOOP_COMPILER TEST 3] Sandbox fuel + cancel OK | GC safepoint churn(200k objs = 12.8 MiB under 8 MiB cap): gc_runs={} -> {}, sum={}",
                gc_before,
                gc_after,
                val_to_str(&vm, res)
            );
        }
    }
}
